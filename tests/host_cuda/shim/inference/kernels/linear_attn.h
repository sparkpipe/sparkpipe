#pragma once
#include_next "inference/kernels/linear_attn.h"
#include <math.h>
#include <vector>

template<uint32_t THREADS, uint32_t KEY_DIM>
static inline void LmBoundedDecayKernel(
	const uint16_t *decay_logit_bf16, const float *channel_bias, const float *head_log_scale,
	float *retention, uint32_t heads, float min_log_decay, uint32_t rows = 1u)
{
	(void)THREADS;
	if ( blockIdx.x >= rows || blockIdx.y >= heads || threadIdx.x != 0u )
		return;
	const uint32_t row = blockIdx.x, head = blockIdx.y;
	const uint64_t base = ((uint64_t)row * heads + head) * KEY_DIM;
	for (uint32_t i = 0u; i < KEY_DIM; ++i)
		retention[base + i] = SparkMathBoundedDecay(
			LmBf16ToFloat(decay_logit_bf16[base + i]),
			channel_bias[(uint64_t)head * KEY_DIM + i],
			head_log_scale[head], min_log_decay);
}

template<uint32_t THREADS, uint32_t HEAD_DIM>
static inline void LmL2NormalisePerHeadKernel(
	uint16_t *rows_bf16, uint32_t heads, uint32_t rows, float epsilon)
{
	(void)THREADS;
	if ( blockIdx.x >= rows || blockIdx.y >= heads || threadIdx.x != 0u )
		return;
	const uint64_t base = ((uint64_t)blockIdx.x * heads + blockIdx.y) * HEAD_DIM;
	float total = 0.0f;
	for (uint32_t i = 0u; i < HEAD_DIM; ++i)
	{
		const float v = LmBf16ToFloat(rows_bf16[base + i]);
		total += v * v;
	}
	const float inv = 1.0f / sqrtf(total + epsilon);
	for (uint32_t i = 0u; i < HEAD_DIM; ++i)
		rows_bf16[base + i] = LmFloatToBf16(LmBf16ToFloat(rows_bf16[base + i]) * inv);
}

struct LmReplayStep
{
	const uint16_t *key_bf16;
	const uint16_t *value_bf16;
	const float *retention;
	const float *write_gate;
};

template<uint32_t THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline void LmReplayFoldKernel(
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const LmReplayStep *steps, const uint32_t *accepted_length,
	uint32_t key_heads, uint32_t value_heads_per_key, uint32_t rows)
{
	(void)THREADS;
	if ( blockIdx.x >= rows || blockIdx.y >= key_heads || threadIdx.x != 0u )
		return;
	const uint32_t row = blockIdx.x, head = blockIdx.y;
	State *state = (State *)(state_pool + (uint64_t)state_index[row] * slot_bytes) + (uint64_t)head * KEY_DIM * VALUE_DIM;
	for (uint32_t step = 0u; step < accepted_length[row]; ++step)
	{
		const LmReplayStep *in = &steps[step];
		const uint64_t hk = ((uint64_t)row * key_heads + head) * KEY_DIM;
		const uint64_t hv = ((uint64_t)row * key_heads * value_heads_per_key + head * value_heads_per_key) * VALUE_DIM;
		const float beta = in->write_gate[(uint64_t)row * key_heads + head];
		std::vector<float> k(KEY_DIM);
		float ks = 0.0f;
		for (uint32_t i = 0u; i < KEY_DIM; ++i) { k[i] = LmBf16ToFloat(in->key_bf16[hk + i]); ks += k[i] * k[i]; }
		const float ki = 1.0f / sqrtf(ks + 1.0e-6f);
		for (uint32_t i = 0u; i < KEY_DIM; ++i) k[i] *= ki;
		for (uint32_t c = 0u; c < VALUE_DIM; ++c)
		{
			float pred = 0.0f;
			for (uint32_t r = 0u; r < KEY_DIM; ++r)
			{
				const float sv = sizeof(State) == 2u ? LmBf16ToFloat((uint16_t)state[r * VALUE_DIM + c]) : (float)state[r * VALUE_DIM + c];
				pred += sv * in->retention[hk + r] * k[r];
			}
			const float coeff = beta * (LmBf16ToFloat(in->value_bf16[hv + c]) - pred);
			for (uint32_t r = 0u; r < KEY_DIM; ++r)
			{
				const float sv = sizeof(State) == 2u ? LmBf16ToFloat((uint16_t)state[r * VALUE_DIM + c]) : (float)state[r * VALUE_DIM + c];
				const float nv = in->retention[hk + r] * sv + coeff * k[r];
				state[r * VALUE_DIM + c] = (State)(sizeof(State) == 2u ? (float)LmFloatToBf16(nv) : nv);
			}
		}
	}
}

template<uint32_t THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float, uint32_t COLUMNS = VALUE_DIM>
static inline void LmDeltaRuleKernel(
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16,
	const float *forget_gate, const float *write_gate, uint16_t *output_bf16,
	uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit,
	const uint32_t *sequence_row_indices = 0)
{
	(void)THREADS;
	if ( blockIdx.x >= sequences || blockIdx.y >= key_heads || threadIdx.x != 0u )
		return;
	const uint32_t seq = blockIdx.x, head = blockIdx.y, col_base = blockIdx.z * COLUMNS;
	const uint32_t beg = sequence_row_begin != 0 ? sequence_row_begin[seq] : seq;
	uint32_t end = sequence_row_begin != 0 ? sequence_row_begin[seq + 1u] : (seq + 1u);
	if ( sequence_row_count != 0 )
		end = beg + sequence_row_count[seq];
	State *state = (State *)(state_pool + (uint64_t)state_index[seq] * slot_bytes) + (uint64_t)head * KEY_DIM * VALUE_DIM;
	std::vector<float> cur(KEY_DIM * COLUMNS, 0.0f);
	for (uint32_t r = 0u; r < KEY_DIM; ++r)
		for (uint32_t c = 0u; c < COLUMNS && col_base + c < VALUE_DIM; ++c)
			cur[r * COLUMNS + c] = sizeof(State) == 2u ? LmBf16ToFloat((uint16_t)state[r * VALUE_DIM + col_base + c]) : (float)state[r * VALUE_DIM + col_base + c];
	const float q_scale = 1.0f / sqrtf((float)KEY_DIM);
	for (uint32_t ord = beg; ord < end; ++ord)
	{
		const uint32_t row = sequence_row_indices != 0 ? sequence_row_indices[ord] : ord;
		const uint64_t rh = (uint64_t)row * key_heads + head;
		std::vector<float> k(KEY_DIM), q(KEY_DIM);
		float ks = 0.0f, qs = 0.0f;
		for (uint32_t i = 0u; i < KEY_DIM; ++i)
		{
			k[i] = LmBf16ToFloat(key_bf16[rh * KEY_DIM + i]); ks += k[i] * k[i];
			q[i] = LmBf16ToFloat(query_bf16[rh * KEY_DIM + i]); qs += q[i] * q[i];
		}
		const float ki = 1.0f / sqrtf(ks + 1.0e-6f), qi = q_scale / sqrtf(qs + 1.0e-6f);
		for (uint32_t i = 0u; i < KEY_DIM; ++i) { k[i] *= ki; q[i] *= qi; }
		const float beta = write_gate[rh];
		const float *fg = forget_gate + rh * KEY_DIM;
		const uint16_t *val = value_bf16 + rh * value_heads_per_key * VALUE_DIM;
		uint16_t *out = output_bf16 + rh * VALUE_DIM;
		for (uint32_t c = 0u; c < COLUMNS && col_base + c < VALUE_DIM; ++c)
		{
			float pred = 0.0f;
			for (uint32_t r = 0u; r < KEY_DIM; ++r) pred += cur[r * COLUMNS + c] * fg[r] * k[r];
			const float coeff = beta * (LmBf16ToFloat(val[col_base + c]) - pred);
			float tot = 0.0f;
			for (uint32_t r = 0u; r < KEY_DIM; ++r)
			{
				cur[r * COLUMNS + c] = fg[r] * cur[r * COLUMNS + c] + coeff * k[r];
				tot += cur[r * COLUMNS + c] * q[r];
			}
			out[col_base + c] = LmFloatToBf16(tot);
		}
	}
	if ( commit != 0u )
		for (uint32_t r = 0u; r < KEY_DIM; ++r)
			for (uint32_t c = 0u; c < COLUMNS && col_base + c < VALUE_DIM; ++c)
				state[r * VALUE_DIM + col_base + c] = (State)(sizeof(State) == 2u ? (float)LmFloatToBf16(cur[r * COLUMNS + c]) : cur[r * COLUMNS + c]);
}

template<uint32_t THREADS, uint32_t KERNEL, uint32_t ACTIVATION, class Weight, uint32_t DILATION = 1u>
static inline void LmCausalConvKernel(
	uint16_t *window, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *input_bf16, const Weight *weight, uint16_t *output_bf16, uint32_t channels, uint32_t sequences,
	uint32_t commit, const uint32_t *sequence_row_indices = 0, const uint32_t *parent_rows = 0)
{
	if ( blockIdx.x != 0u || blockIdx.y != 0u || threadIdx.x != 0u )
		return;
	const uint32_t span = (KERNEL - 1u) * DILATION + 1u;
	for (uint32_t seq = 0u; seq < sequences; ++seq)
	{
		const uint32_t beg = sequence_row_begin != 0 ? sequence_row_begin[seq] : seq;
		uint32_t end = sequence_row_begin != 0 ? sequence_row_begin[seq + 1u] : (seq + 1u);
		if ( sequence_row_count != 0 ) end = beg + sequence_row_count[seq];
		uint16_t *slot = window + (uint64_t)state_index[seq] * channels * span;
		for (uint32_t ch = 0u; ch < channels; ++ch)
		{
			std::vector<float> tw(KERNEL);
			for (uint32_t t = 0u; t < KERNEL; ++t)
				tw[t] = sizeof(Weight) == 2u ? LmBf16ToFloat((uint16_t)weight[(uint64_t)ch * KERNEL + t]) : (float)weight[(uint64_t)ch * KERNEL + t];
			std::vector<uint16_t> taps(span);
			for (uint32_t t = 0u; t < span; ++t) taps[t] = slot[(uint64_t)ch * span + t];
			for (uint32_t ord = beg; ord < end; ++ord)
			{
				const uint32_t row = sequence_row_indices != 0 ? sequence_row_indices[ord] : ord;
				if ( parent_rows != 0 )
				{
					uint32_t anc = row, miss = span;
					for (uint32_t k = 0u; k < span; ++k)
					{
						if ( anc != 0xffffffffu )
						{
							taps[span - 1u - k] = input_bf16[(uint64_t)anc * channels + ch];
							if ( k + 1u < span ) anc = parent_rows[anc];
						}
						else
						{
							if ( miss == span ) miss = k;
							taps[span - 1u - k] = slot[(uint64_t)ch * span + (span - 1u - k) + miss];
						}
					}
				}
				else
				{
					for (uint32_t k = 0u; k + 1u < span; ++k) taps[k] = taps[k + 1u];
					taps[span - 1u] = input_bf16[(uint64_t)row * channels + ch];
				}
				float tot = 0.0f;
				for (uint32_t t = 0u; t < KERNEL; ++t) tot += LmBf16ToFloat(taps[t * DILATION]) * tw[t];
				if ( ACTIVATION == LM_CONV_SWISH )
				{
					if ( sizeof(Weight) == 2u ) tot = LmBf16ToFloat(LmFloatToBf16(tot));
					tot = SparkMathSwishFast(tot);
				}
				else if ( ACTIVATION == LM_CONV_SWISH_ONCE )
					tot = SparkMathSwishFast(tot);
				output_bf16[(uint64_t)row * channels + ch] = LmFloatToBf16(tot);
			}
			if ( commit != 0u && parent_rows == 0 )
				for (uint32_t t = 0u; t < span; ++t) slot[(uint64_t)ch * span + t] = taps[t];
		}
	}
}

#ifndef LM_CAUSAL_CONV_STREAMS_TPL_DEFINED
#define LM_CAUSAL_CONV_STREAMS_TPL_DEFINED 1
template<class Weight>
struct LmCausalConvStreams
{
	uint16_t *window[LM_CAUSAL_CONV_STREAMS];
	const uint16_t *input_bf16[LM_CAUSAL_CONV_STREAMS];
	const Weight *weight[LM_CAUSAL_CONV_STREAMS];
	uint16_t *output_bf16[LM_CAUSAL_CONV_STREAMS];
	uint32_t channels[LM_CAUSAL_CONV_STREAMS];
};
#endif

template<uint32_t THREADS, uint32_t KERNEL, uint32_t ACTIVATION, class Weight, uint32_t DILATION = 1u>
static inline void LmCausalConvStreamsKernel(
	LmCausalConvStreams<Weight> streams, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices = 0,
	const uint32_t *parent_rows = 0)
{
	if ( blockIdx.x != 0u || blockIdx.y != 0u || blockIdx.z >= LM_CAUSAL_CONV_STREAMS || threadIdx.x != 0u )
		return;
	const uint32_t s = blockIdx.z;
	LmCausalConvKernel<THREADS, KERNEL, ACTIVATION, Weight, DILATION>(
		streams.window[s], state_index, sequence_row_begin, sequence_row_count,
		streams.input_bf16[s], streams.weight[s], streams.output_bf16[s],
		streams.channels[s], sequences, commit, sequence_row_indices, parent_rows);
}
