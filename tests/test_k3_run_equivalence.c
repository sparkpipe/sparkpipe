#include "tests/host_c/lm_host_c.h"
#include "inference/kernels/linear_attn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K_KEY_DIM 128u
#define K_VALUE_DIM 128u
#define K_KEY_HEADS 2u
#define K_VPK 2u
#define K_CHANNELS 6u
#define K_KERNEL 4u
#define K_ROWS 12u
#define K_SLOTS 8u
#define K_SLOT_BYTES (K_KEY_HEADS * K_KEY_DIM * K_VALUE_DIM * (uint32_t)sizeof(float))

#define P_HEADS 2u
#define P_KEY_DIM 4u
#define P_VALUE_DIM 4u
#define P_ELEMENTS (P_HEADS * P_KEY_DIM * P_VALUE_DIM)
#define P_SLOT_F32 (P_ELEMENTS * (uint32_t)sizeof(float))
#define P_SLOT_BF16 (P_ELEMENTS * (uint32_t)sizeof(uint16_t))

static uint32_t lcg_state = 0x12345678u;

static float lcg_float(void)
{
	lcg_state = lcg_state * 1664525u + 1013904223u;
	return ((float)((lcg_state >> 8u) & 0xffffu) - 32768.0f) / 32768.0f;
}

static uint16_t lcg_bf16(void)
{
	return LmFloatToBf16(lcg_float());
}

static void *xmalloc(size_t bytes)
{
	void *block = malloc(bytes != 0u ? bytes : 1u);
	if ( block == 0 )
	{
		fprintf(stderr, "oom\n");
		exit(2);
	}
	return block;
}

static void delta_rule_eval(
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16,
	const float *forget_gate, const float *write_gate, uint16_t *output_bf16,
	uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit,
	const uint32_t *sequence_row_indices, const uint32_t *state_loads,
	const uint32_t *state_saves, float *snapshots,
	uint32_t key_dim, uint32_t value_dim, int state_is_bf16)
{
	float *cur = (float *)xmalloc((size_t)key_dim * value_dim * sizeof(float));
	float *k_vec = (float *)xmalloc((size_t)key_dim * sizeof(float));
	float *q_vec = (float *)xmalloc((size_t)key_dim * sizeof(float));
	const float q_scale = 1.0f / sqrtf((float)key_dim);
	uint32_t seq, head;

	for ( seq = 0u; seq < sequences; ++seq )
	{
		const uint32_t beg = sequence_row_begin != 0 ? sequence_row_begin[seq] : seq;
		uint32_t end = sequence_row_begin != 0 ? sequence_row_begin[seq + 1u] : (seq + 1u);
		if ( sequence_row_count != 0 )
			end = beg + sequence_row_count[seq];
		for ( head = 0u; head < key_heads; ++head )
		{
			uint8_t *slot_base = state_pool + (uint64_t)state_index[seq] * slot_bytes;
			float *state_f32 = (float *)slot_base + (uint64_t)head * key_dim * value_dim;
			uint16_t *state_bf16 = (uint16_t *)slot_base + (uint64_t)head * key_dim * value_dim;
			uint32_t r, c, ord;
			for ( r = 0u; r < key_dim; ++r )
				for ( c = 0u; c < value_dim; ++c )
					cur[(size_t)r * value_dim + c] = state_is_bf16
						? LmBf16ToFloat(state_bf16[(size_t)r * value_dim + c])
						: state_f32[(size_t)r * value_dim + c];
			for ( ord = beg; ord < end; ++ord )
			{
				const uint32_t row = sequence_row_indices != 0 ? sequence_row_indices[ord] : ord;
				const uint64_t rh = (uint64_t)row * key_heads + head;
				float ks = 0.0f, qs = 0.0f, ki, qi, beta;
				const float *fg;
				const uint16_t *val;
				uint16_t *out;
				uint32_t i;

				if ( state_loads != 0 && snapshots != 0 && state_loads[row] != 0u )
				{
					const float *snap = snapshots
						+ ((uint64_t)(state_loads[row] - 1u) * key_heads + head) * key_dim * value_dim;
					memcpy(cur, snap, (size_t)key_dim * value_dim * sizeof(float));
				}

				for ( i = 0u; i < key_dim; ++i )
				{
					k_vec[i] = LmBf16ToFloat(key_bf16[rh * key_dim + i]);
					ks += k_vec[i] * k_vec[i];
					q_vec[i] = LmBf16ToFloat(query_bf16[rh * key_dim + i]);
					qs += q_vec[i] * q_vec[i];
				}
				ki = 1.0f / sqrtf(ks + 1.0e-6f);
				qi = q_scale / sqrtf(qs + 1.0e-6f);
				for ( i = 0u; i < key_dim; ++i )
				{
					k_vec[i] *= ki;
					q_vec[i] *= qi;
				}
				beta = write_gate[rh];
				fg = forget_gate + rh * key_dim;
				val = value_bf16 + rh * value_heads_per_key * value_dim;
				out = output_bf16 + rh * value_dim;
				for ( c = 0u; c < value_dim; ++c )
				{
					float pred = 0.0f, coeff, tot = 0.0f;
					for ( r = 0u; r < key_dim; ++r )
						pred += cur[(size_t)r * value_dim + c] * fg[r] * k_vec[r];
					coeff = beta * (LmBf16ToFloat(val[c]) - pred);
					for ( r = 0u; r < key_dim; ++r )
					{
						cur[(size_t)r * value_dim + c] = fg[r] * cur[(size_t)r * value_dim + c] + coeff * k_vec[r];
						tot += cur[(size_t)r * value_dim + c] * q_vec[r];
					}
					out[c] = LmFloatToBf16(tot);
				}

				if ( state_saves != 0 && snapshots != 0 && state_saves[row] != 0u )
				{
					uint32_t br;
					for ( br = 0u; br < LM_DELTA_SNAPSHOT_MAX; ++br )
						if ( ((state_saves[row] >> br) & 1u) != 0u )
						{
							float *snap = snapshots
								+ ((uint64_t)br * key_heads + head) * key_dim * value_dim;
							memcpy(snap, cur, (size_t)key_dim * value_dim * sizeof(float));
						}
				}
			}
			if ( commit != 0u )
			{
				for ( r = 0u; r < key_dim; ++r )
					for ( c = 0u; c < value_dim; ++c )
					{
						if ( state_is_bf16 )
							state_bf16[(size_t)r * value_dim + c] = LmFloatToBf16(cur[(size_t)r * value_dim + c]);
						else
							state_f32[(size_t)r * value_dim + c] = cur[(size_t)r * value_dim + c];
					}
			}
		}
	}

	free(q_vec);
	free(k_vec);
	free(cur);
}

static void causal_conv_eval(
	uint16_t *window, const uint32_t *state_index, const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_count, const uint16_t *input_bf16, const void *weight,
	uint16_t *output_bf16, uint32_t channels, uint32_t sequences, uint32_t commit,
	const uint32_t *sequence_row_indices, const uint32_t *parent_rows,
	uint32_t kernel, uint32_t dilation, int weight_is_f32)
{
	const uint32_t span = (kernel - 1u) * dilation + 1u;
	float *tw = (float *)xmalloc((size_t)kernel * sizeof(float));
	uint16_t *taps = (uint16_t *)xmalloc((size_t)span * sizeof(uint16_t));
	uint32_t seq, ch;

	for ( seq = 0u; seq < sequences; ++seq )
	{
		const uint32_t beg = sequence_row_begin != 0 ? sequence_row_begin[seq] : seq;
		uint32_t end = sequence_row_begin != 0 ? sequence_row_begin[seq + 1u] : (seq + 1u);
		uint16_t *slot = window + (uint64_t)state_index[seq] * channels * span;
		if ( sequence_row_count != 0 )
			end = beg + sequence_row_count[seq];
		for ( ch = 0u; ch < channels; ++ch )
		{
			uint32_t t, ord;
			for ( t = 0u; t < kernel; ++t )
				tw[t] = weight_is_f32
					? ((const float *)weight)[(uint64_t)ch * kernel + t]
					: LmBf16ToFloat(((const uint16_t *)weight)[(uint64_t)ch * kernel + t]);
			for ( t = 0u; t < span; ++t )
				taps[t] = slot[(uint64_t)ch * span + t];
			for ( ord = beg; ord < end; ++ord )
			{
				const uint32_t row = sequence_row_indices != 0 ? sequence_row_indices[ord] : ord;
				float tot = 0.0f;
				uint32_t k;
				if ( parent_rows != 0 )
				{
					uint32_t anc = row;
					uint32_t miss = span;
					for ( k = 0u; k < span; ++k )
					{
						if ( anc != 0xffffffffu )
						{
							taps[span - 1u - k] = input_bf16[(uint64_t)anc * channels + ch];
							if ( k + 1u < span )
								anc = parent_rows[anc];
						}
						else
						{
							if ( miss == span )
								miss = k;
							taps[span - 1u - k] = slot[(uint64_t)ch * span + (span - 1u - k) + miss];
						}
					}
				}
				else
				{
					for ( k = 0u; k + 1u < span; ++k )
						taps[k] = taps[k + 1u];
					taps[span - 1u] = input_bf16[(uint64_t)row * channels + ch];
				}
				for ( t = 0u; t < kernel; ++t )
					tot += LmBf16ToFloat(taps[t * dilation]) * tw[t];
				if ( !weight_is_f32 )
					tot = LmBf16ToFloat(LmFloatToBf16(tot));
				tot = SparkMathSwishFast(tot);
				output_bf16[(uint64_t)row * channels + ch] = LmFloatToBf16(tot);
			}
			if ( commit != 0u && parent_rows == 0 )
				for ( t = 0u; t < span; ++t )
					slot[(uint64_t)ch * span + t] = taps[t];
		}
	}

	free(taps);
	free(tw);
}

static int k3_launch_hook(
	const char *name, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t bx, uint32_t by, uint32_t bz, size_t shared_bytes,
	const SparkGpuArg *a, uint32_t arg_count, SparkGpuError *out_err)
{
	(void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)shared_bytes;
	if ( strcmp(name, "sh_delta_rule_column_128") == 0 && arg_count == 19u )
	{
		delta_rule_eval(
			(uint8_t *)a[0].v.p, a[1].v.u32, (const uint32_t *)a[2].v.p,
			(const uint32_t *)a[3].v.p, (const uint32_t *)a[4].v.p,
			(const uint16_t *)a[5].v.p, (const uint16_t *)a[6].v.p,
			(const uint16_t *)a[7].v.p, (const float *)a[8].v.p,
			(const float *)a[9].v.p, (uint16_t *)a[10].v.p,
			a[11].v.u32, a[12].v.u32, a[13].v.u32, a[14].v.u32,
			(const uint32_t *)a[15].v.p, (const uint32_t *)a[16].v.p,
			(const uint32_t *)a[17].v.p, (float *)a[18].v.p,
			K_KEY_DIM, K_VALUE_DIM, 0);
		*out_err = SPARK_GPU_SUCCESS;
		return 1;
	}
	if ( strncmp(name, "sh_delta_rule_chunk_", 20u) == 0 && arg_count == 16u )
	{
		delta_rule_eval(
			(uint8_t *)a[0].v.p, a[1].v.u32, (const uint32_t *)a[2].v.p,
			(const uint32_t *)a[3].v.p, (const uint32_t *)a[4].v.p,
			(const uint16_t *)a[5].v.p, (const uint16_t *)a[6].v.p,
			(const uint16_t *)a[7].v.p, (const float *)a[8].v.p,
			(const float *)a[9].v.p, (uint16_t *)a[10].v.p,
			a[11].v.u32, a[12].v.u32, a[13].v.u32, a[14].v.u32,
			(const uint32_t *)a[15].v.p, 0, 0, 0,
			K_KEY_DIM, K_VALUE_DIM, 0);
		*out_err = SPARK_GPU_SUCCESS;
		return 1;
	}
	if ( strcmp(name, "delta_rule_decode1_256_128_128_4_pdl") == 0 && arg_count == 15u )
	{
		delta_rule_eval(
			(uint8_t *)a[0].v.p, a[1].v.u32, (const uint32_t *)a[2].v.p,
			(const uint32_t *)a[3].v.p, 0,
			(const uint16_t *)a[4].v.p, (const uint16_t *)a[5].v.p,
			(const uint16_t *)a[6].v.p, (const float *)a[7].v.p,
			(const float *)a[8].v.p, (uint16_t *)a[9].v.p,
			a[10].v.u32, a[11].v.u32, a[12].v.u32, a[13].v.u32,
			(const uint32_t *)a[14].v.p, 0, 0, 0,
			K_KEY_DIM, K_VALUE_DIM, 0);
		*out_err = SPARK_GPU_SUCCESS;
		return 1;
	}
	if ( strstr(name, "causal_conv_") != 0 && (arg_count == 11u || arg_count == 12u) )
	{
		const int w_f32 = strstr(name, "_f32") != 0;
		const uint32_t dil = strstr(name, "_d3_") != 0 ? 3u : 1u;
		const uint32_t *parent_rows = arg_count == 12u ? (const uint32_t *)a[11].v.p : 0;
		causal_conv_eval(
			(uint16_t *)a[0].v.p, (const uint32_t *)a[1].v.p,
			(const uint32_t *)a[2].v.p, (const uint32_t *)a[3].v.p,
			(const uint16_t *)a[4].v.p, a[5].v.p, (uint16_t *)a[6].v.p,
			a[7].v.u32, a[8].v.u32, a[9].v.u32,
			(const uint32_t *)a[10].v.p, parent_rows,
			K_KERNEL, dil, w_f32);
		*out_err = SPARK_GPU_SUCCESS;
		return 1;
	}
	return 0;
}

static void init_state_pool(uint8_t *pool_a, uint8_t *pool_b, uint32_t slots)
{
	const size_t floats = (size_t)slots * K_KEY_HEADS * K_KEY_DIM * K_VALUE_DIM;
	float *fa = (float *)pool_a;
	float *fb = (float *)pool_b;
	size_t i;
	for ( i = 0u; i < floats; ++i )
	{
		float val = lcg_float() * 0.25f;
		fa[i] = val;
		fb[i] = val;
	}
}

static void init_inputs(uint32_t rows, uint16_t *q, uint16_t *k, uint16_t *v,
	float *forget, float *beta, uint16_t *conv_in)
{
	uint32_t i;
	lcg_state = 0x12345678u;
	for ( i = 0u; i < rows * K_KEY_HEADS * K_KEY_DIM; ++i )
	{
		q[i] = lcg_bf16();
		k[i] = lcg_bf16();
	}
	for ( i = 0u; i < rows * K_KEY_HEADS * K_VPK * K_VALUE_DIM; ++i )
		v[i] = lcg_bf16();
	for ( i = 0u; i < rows * K_KEY_HEADS * K_KEY_DIM; ++i )
		forget[i] = 0.75f + 0.25f * lcg_float();
	for ( i = 0u; i < rows * K_KEY_HEADS; ++i )
		beta[i] = 0.5f + 0.25f * lcg_float();
	if ( conv_in != 0 )
		for ( i = 0u; i < rows * K_CHANNELS; ++i )
			conv_in[i] = lcg_bf16();
}

static int delta_wave(uint8_t *pool, const uint32_t *seqslots,
	const uint32_t *prefix, const uint16_t *q, const uint16_t *k,
	const uint16_t *v, const float *forget, const float *beta,
	uint16_t *out, uint32_t sequences, uint32_t rows, uint32_t commit,
	const uint32_t *indices)
{
	SparkGpuError err = LmDeltaRuleLaunchC(
		K_VALUE_DIM, rows, pool, K_SLOT_BYTES, seqslots, prefix, 0,
		q, k, v, forget, beta, out, K_KEY_HEADS, K_VPK, sequences,
		commit, indices, 0, 0, 0, 0);
	return err == SPARK_GPU_SUCCESS ? 0 : 1;
}

static int delta_sequential(uint8_t *pool, const uint32_t *row_slot,
	const uint16_t *q, const uint16_t *k, const uint16_t *v,
	const float *forget, const float *beta, uint16_t *out, uint32_t rows)
{
	uint32_t i;
	uint32_t slots[1];
	int failures = 0;
	for ( i = 0u; i < rows; ++i )
	{
		slots[0] = row_slot[i];
		failures += delta_wave(pool, slots, 0,
			q + (size_t)i * K_KEY_HEADS * K_KEY_DIM,
			k + (size_t)i * K_KEY_HEADS * K_KEY_DIM,
			v + (size_t)i * K_KEY_HEADS * K_VPK * K_VALUE_DIM,
			forget + (size_t)i * K_KEY_HEADS * K_KEY_DIM,
			beta + (size_t)i * K_KEY_HEADS,
			out + (size_t)i * K_KEY_HEADS * K_VALUE_DIM, 1u, 1u, 1u, 0);
	}
	return failures;
}

static int compare_outputs(const uint16_t *a, const uint16_t *b, size_t count,
	const char *label)
{
	size_t i;
	for ( i = 0u; i < count; ++i )
		if ( a[i] != b[i] )
		{
			printf("  %s MISMATCH at word %zu: %04x vs %04x\n",
				label, i, a[i], b[i]);
			return 1;
		}
	return 0;
}

static int compare_pool(const uint8_t *a, const uint8_t *b, size_t bytes,
	const char *label)
{
	size_t i;
	for ( i = 0u; i < bytes; ++i )
		if ( a[i] != b[i] )
		{
			printf("  %s MISMATCH at state byte %zu: %02x vs %02x\n",
				label, i, a[i], b[i]);
			return 1;
		}
	return 0;
}

static int scenario_delta_run8(void)
{
	uint16_t *q = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_KEY_DIM * 2u);
	uint16_t *k = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_KEY_DIM * 2u);
	uint16_t *v = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_VPK * K_VALUE_DIM * 2u);
	float *forget = (float *)xmalloc((size_t)8u * K_KEY_HEADS * K_KEY_DIM * sizeof(float));
	float *beta = (float *)xmalloc((size_t)8u * K_KEY_HEADS * sizeof(float));
	uint16_t *out_a = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_VALUE_DIM * 2u);
	uint16_t *out_b = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_VALUE_DIM * 2u);
	uint8_t *pool_a = (uint8_t *)xmalloc(K_SLOT_BYTES);
	uint8_t *pool_b = (uint8_t *)xmalloc(K_SLOT_BYTES);
	const uint32_t prefix[2] = { 0u, 8u };
	const uint32_t slots[1] = { 0u };
	uint32_t row_slot[8];
	int failures = 0;
	uint32_t i;

	init_inputs(8u, q, k, v, forget, beta, 0);
	init_state_pool(pool_a, pool_b, 1u);
	memset(out_a, 0, (size_t)8u * K_KEY_HEADS * K_VALUE_DIM * 2u);
	memset(out_b, 0, (size_t)8u * K_KEY_HEADS * K_VALUE_DIM * 2u);
	for ( i = 0u; i < 8u; ++i )
		row_slot[i] = 0u;
	failures += delta_wave(pool_a, slots, prefix, q, k, v, forget, beta, out_a, 1u, 8u, 1u, 0);
	failures += delta_sequential(pool_b, row_slot, q, k, v, forget, beta, out_b, 8u);
	failures += compare_outputs(out_a, out_b, (size_t)8u * K_KEY_HEADS * K_VALUE_DIM, "S1 outputs");
	failures += compare_pool(pool_a, pool_b, K_SLOT_BYTES, "S1 state");
	free(q); free(k); free(v); free(forget); free(beta);
	free(out_a); free(out_b); free(pool_a); free(pool_b);
	return failures;
}

static int scenario_delta_runs_of_one(void)
{
	uint16_t *q = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_KEY_DIM * 2u);
	uint16_t *k = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_KEY_DIM * 2u);
	uint16_t *v = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_VPK * K_VALUE_DIM * 2u);
	float *forget = (float *)xmalloc((size_t)8u * K_KEY_HEADS * K_KEY_DIM * sizeof(float));
	float *beta = (float *)xmalloc((size_t)8u * K_KEY_HEADS * sizeof(float));
	uint16_t *out_a = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_VALUE_DIM * 2u);
	uint16_t *out_b = (uint16_t *)xmalloc((size_t)8u * K_KEY_HEADS * K_VALUE_DIM * 2u);
	uint8_t *pool_a = (uint8_t *)xmalloc((size_t)8u * K_SLOT_BYTES);
	uint8_t *pool_b = (uint8_t *)xmalloc((size_t)8u * K_SLOT_BYTES);
	uint32_t prefix[9];
	uint32_t slots[8];
	int failures = 0;
	uint32_t i;

	init_inputs(8u, q, k, v, forget, beta, 0);
	init_state_pool(pool_a, pool_b, 8u);
	memset(out_a, 0, (size_t)8u * K_KEY_HEADS * K_VALUE_DIM * 2u);
	memset(out_b, 0, (size_t)8u * K_KEY_HEADS * K_VALUE_DIM * 2u);
	for ( i = 0u; i < 8u; ++i )
	{
		prefix[i] = i;
		slots[i] = i;
	}
	prefix[8] = 8u;
	failures += delta_wave(pool_a, slots, prefix, q, k, v, forget, beta, out_a, 8u, 8u, 1u, 0);
	failures += delta_wave(pool_b, slots, 0, q, k, v, forget, beta, out_b, 8u, 8u, 1u, 0);
	failures += compare_outputs(out_a, out_b, (size_t)8u * K_KEY_HEADS * K_VALUE_DIM, "S2 outputs");
	failures += compare_pool(pool_a, pool_b, (size_t)8u * K_SLOT_BYTES, "S2 state");
	free(q); free(k); free(v); free(forget); free(beta);
	free(out_a); free(out_b); free(pool_a); free(pool_b);
	return failures;
}

static int scenario_delta_mixed(void)
{
	uint16_t *q = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_KEY_DIM * 2u);
	uint16_t *k = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_KEY_DIM * 2u);
	uint16_t *v = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_VPK * K_VALUE_DIM * 2u);
	float *forget = (float *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_KEY_DIM * sizeof(float));
	float *beta = (float *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * sizeof(float));
	uint16_t *out_a = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM * 2u);
	uint16_t *out_b = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM * 2u);
	uint8_t *pool_a = (uint8_t *)xmalloc((size_t)K_SLOTS * K_SLOT_BYTES);
	uint8_t *pool_b = (uint8_t *)xmalloc((size_t)K_SLOTS * K_SLOT_BYTES);
	const uint32_t prefix[4] = { 0u, 5u, 6u, 12u };
	const uint32_t slots[3] = { 3u, 1u, 0u };
	const uint32_t row_slot[K_ROWS] = { 3u, 3u, 3u, 3u, 3u, 1u, 0u, 0u, 0u, 0u, 0u, 0u };
	int failures = 0;

	init_inputs(K_ROWS, q, k, v, forget, beta, 0);
	init_state_pool(pool_a, pool_b, K_SLOTS);
	memset(out_a, 0, (size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM * 2u);
	memset(out_b, 0, (size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM * 2u);
	failures += delta_wave(pool_a, slots, prefix, q, k, v, forget, beta, out_a, 3u, K_ROWS, 1u, 0);
	failures += delta_sequential(pool_b, row_slot, q, k, v, forget, beta, out_b, K_ROWS);
	failures += compare_outputs(out_a, out_b, (size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM, "S3 outputs");
	failures += compare_pool(pool_a, pool_b, (size_t)K_SLOTS * K_SLOT_BYTES, "S3 state");
	free(q); free(k); free(v); free(forget); free(beta);
	free(out_a); free(out_b); free(pool_a); free(pool_b);
	return failures;
}

static int scenario_conv_run8(void)
{
	uint16_t *conv_in = (uint16_t *)xmalloc((size_t)8u * K_CHANNELS * 2u);
	uint16_t *out_a = (uint16_t *)xmalloc((size_t)8u * K_CHANNELS * 2u);
	uint16_t *out_b = (uint16_t *)xmalloc((size_t)8u * K_CHANNELS * 2u);
	uint16_t *window_a = (uint16_t *)xmalloc((size_t)K_CHANNELS * K_KERNEL * 2u);
	uint16_t *window_b = (uint16_t *)xmalloc((size_t)K_CHANNELS * K_KERNEL * 2u);
	float *weight_f32 = (float *)xmalloc((size_t)K_CHANNELS * K_KERNEL * sizeof(float));
	uint16_t *weight_bf16 = (uint16_t *)xmalloc((size_t)K_CHANNELS * K_KERNEL * sizeof(uint16_t));
	const uint32_t prefix[2] = { 0u, 8u };
	const uint32_t slots[1] = { 0u };
	uint32_t i, mode;
	int failures = 0;

	lcg_state = 0xdeadbeefu;
	for ( i = 0u; i < 8u * K_CHANNELS; ++i )
		conv_in[i] = lcg_bf16();
	for ( i = 0u; i < K_CHANNELS * K_KERNEL; ++i )
	{
		weight_f32[i] = lcg_float();
		weight_bf16[i] = LmFloatToBf16(weight_f32[i]);
	}
	for ( mode = 0u; mode < 2u; ++mode )
	{
		const uint32_t wf32 = mode == 0u ? 1u : 0u;
		const void *w = wf32 != 0u ? (const void *)weight_f32 : (const void *)weight_bf16;
		for ( i = 0u; i < K_CHANNELS * K_KERNEL; ++i )
		{
			window_a[i] = (uint16_t)(i * 3u + 1u);
			window_b[i] = (uint16_t)(i * 3u + 1u);
		}
		memset(out_a, 0, (size_t)8u * K_CHANNELS * 2u);
		memset(out_b, 0, (size_t)8u * K_CHANNELS * 2u);
		if ( LmCausalConvLaunchC(K_KERNEL, LM_CONV_SWISH, wf32, 1u, window_a, slots, prefix, 0,
			conv_in, w, out_a, K_CHANNELS, 1u, 1u, 0, 8u, 0, 0) != SPARK_GPU_SUCCESS )
			failures++;
		for ( i = 0u; i < 8u; ++i )
			if ( LmCausalConvLaunchC(K_KERNEL, LM_CONV_SWISH, wf32, 1u, window_b, slots, 0, 0,
				conv_in + (size_t)i * K_CHANNELS, w, out_b + (size_t)i * K_CHANNELS,
				K_CHANNELS, 1u, 1u, 0, 1u, 0, 0) != SPARK_GPU_SUCCESS )
				failures++;
		failures += compare_outputs(out_a, out_b, (size_t)8u * K_CHANNELS,
			wf32 != 0u ? "S4 f32 outputs" : "S4 bf16 outputs");
		failures += compare_pool((const uint8_t *)window_a, (const uint8_t *)window_b,
			(size_t)K_CHANNELS * K_KERNEL * 2u,
			wf32 != 0u ? "S4 f32 window" : "S4 bf16 window");
	}
	free(conv_in); free(out_a); free(out_b); free(window_a);
	free(window_b); free(weight_f32); free(weight_bf16);
	return failures;
}

static int scenario_indexed(uint32_t lanes)
{
	uint16_t *q = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_KEY_DIM * sizeof(uint16_t));
	uint16_t *k = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_KEY_DIM * sizeof(uint16_t));
	uint16_t *v = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_VPK * K_VALUE_DIM * sizeof(uint16_t));
	uint16_t *a = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM * sizeof(uint16_t));
	uint16_t *b = (uint16_t *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM * sizeof(uint16_t));
	uint16_t input[K_ROWS * K_CHANNELS], ca[K_ROWS * K_CHANNELS], cb[K_ROWS * K_CHANNELS];
	uint16_t wa[K_SLOTS * K_CHANNELS * K_KERNEL], wb[K_SLOTS * K_CHANNELS * K_KERNEL];
	float *forget = (float *)xmalloc((size_t)K_ROWS * K_KEY_HEADS * K_KEY_DIM * sizeof(float));
	float beta[K_ROWS * K_KEY_HEADS], weights[K_CHANNELS * K_KERNEL];
	uint8_t *pa = (uint8_t *)xmalloc((size_t)K_SLOTS * K_SLOT_BYTES);
	uint8_t *pb = (uint8_t *)xmalloc((size_t)K_SLOTS * K_SLOT_BYTES);
	uint32_t counts[5] = { 4u, 1u, 3u, 2u, 2u };
	const uint32_t slots[5] = { 7u, 2u, 4u, 1u, 6u };
	uint32_t row_slots[K_ROWS], begin[6], indices[K_ROWS];
	uint32_t row = 0u, lane, step, index = 0u, nonzero = 0u;
	int failures = 0;

	memset(wa, 0, sizeof(wa));
	memset(wb, 0, sizeof(wb));
	memset(pa, 0, (size_t)K_SLOTS * K_SLOT_BYTES);
	memset(pb, 0, (size_t)K_SLOTS * K_SLOT_BYTES);
	memset(begin, 0, sizeof(begin));
	memset(a, 0, (size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM * sizeof(uint16_t));
	memset(b, 0, (size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM * sizeof(uint16_t));
	memset(ca, 0, sizeof(ca));
	memset(cb, 0, sizeof(cb));

	if ( lanes == 1u )
		counts[0] = 12u;
	if ( lanes == 3u )
	{
		counts[0] = 5u;
		counts[1] = 1u;
		counts[2] = 6u;
	}
	for ( step = 0u; step < K_ROWS; ++step )
		for ( lane = 0u; lane < lanes; ++lane )
			if ( step < counts[lane] )
				row_slots[row++] = slots[lane];
	if ( row != K_ROWS )
	{
		free(q); free(k); free(v); free(a); free(b);
		free(forget); free(pa); free(pb);
		return 1;
	}
	for ( lane = 0u; lane < lanes; ++lane )
	{
		for ( row = 0u; row < K_ROWS; ++row )
			if ( row_slots[row] == slots[lane] )
				indices[index++] = row;
		begin[lane + 1u] = index;
	}
	init_inputs(K_ROWS, q, k, v, forget, beta, input);
	for ( index = 0u; index < K_CHANNELS * K_KERNEL; ++index )
		weights[index] = lcg_float();

	failures += delta_wave(pa, slots, begin, q, k, v, forget, beta, a, lanes, K_ROWS, 0u, indices);
	failures += compare_pool(pa, pb, (size_t)K_SLOTS * K_SLOT_BYTES, "indexed uncommitted state");
	failures += delta_wave(pa, slots, begin, q, k, v, forget, beta, a, lanes, K_ROWS, 1u, indices);
	failures += delta_sequential(pb, row_slots, q, k, v, forget, beta, b, K_ROWS);
	for ( index = 0u; index < K_ROWS * K_KEY_HEADS * K_VALUE_DIM; ++index )
		nonzero += (b[index] != 0u);
	if ( nonzero == 0u )
		failures++;
	failures += compare_outputs(a, b, (size_t)K_ROWS * K_KEY_HEADS * K_VALUE_DIM, "indexed delta outputs");
	failures += compare_pool(pa, pb, (size_t)K_SLOTS * K_SLOT_BYTES, "indexed delta state");

	if ( LmCausalConvLaunchC(K_KERNEL, LM_CONV_SWISH, 1u, 1u, wa, slots, begin, 0,
		input, weights, ca, K_CHANNELS, lanes, 0u, indices, K_ROWS, 0, 0) != SPARK_GPU_SUCCESS )
		failures++;
	failures += compare_pool((const uint8_t *)wa, (const uint8_t *)wb, sizeof(wa), "indexed uncommitted window");
	if ( LmCausalConvLaunchC(K_KERNEL, LM_CONV_SWISH, 1u, 1u, wa, slots, begin, 0,
		input, weights, ca, K_CHANNELS, lanes, 1u, indices, K_ROWS, 0, 0) != SPARK_GPU_SUCCESS )
		failures++;
	for ( row = 0u; row < K_ROWS; ++row )
		if ( LmCausalConvLaunchC(K_KERNEL, LM_CONV_SWISH, 1u, 1u, wb, row_slots + row, 0, 0,
			input + (size_t)row * K_CHANNELS, weights, cb + (size_t)row * K_CHANNELS,
			K_CHANNELS, 1u, 1u, 0, 1u, 0, 0) != SPARK_GPU_SUCCESS )
			failures++;
	failures += compare_outputs(ca, cb, (size_t)K_ROWS * K_CHANNELS, "indexed conv outputs");
	failures += compare_pool((const uint8_t *)wa, (const uint8_t *)wb, sizeof(wa), "indexed conv windows");

	printf("indexed B%u unequal round-major rows: %s\n", lanes, failures == 0 ? "PASS" : "FAIL");
	free(q); free(k); free(v); free(a); free(b);
	free(forget); free(pa); free(pb);
	return failures;
}

static int scenario_conv_streams_tree(void)
{
	enum { T_ROWS = 8u };
	const uint32_t parent[T_ROWS] = { 0xffffffffu, 0u, 1u, 2u, 0u, 4u, 2u, 6u };
	const uint32_t paths[3][6] = {
		{ 4u, 0u, 1u, 2u, 3u, 0u },
		{ 3u, 0u, 4u, 5u, 0u, 0u },
		{ 5u, 0u, 1u, 2u, 6u, 7u }
	};
	uint16_t in[LM_CAUSAL_CONV_STREAMS][T_ROWS * K_CHANNELS];
	uint16_t out_tree[LM_CAUSAL_CONV_STREAMS][T_ROWS * K_CHANNELS];
	uint16_t win_tree[LM_CAUSAL_CONV_STREAMS][K_CHANNELS * K_KERNEL];
	uint16_t win_init[LM_CAUSAL_CONV_STREAMS][K_CHANNELS * K_KERNEL];
	float weight[LM_CAUSAL_CONV_STREAMS][K_CHANNELS * K_KERNEL];
	const uint32_t slots[1] = { 0u };
	const uint32_t begin[2] = { 0u, T_ROWS };
	LmCausalConvStreamsC streams;
	uint32_t s, i, p, step;
	int failures = 0;

	lcg_state = 0x51a7beefu;
	for ( s = 0u; s < LM_CAUSAL_CONV_STREAMS; ++s )
	{
		for ( i = 0u; i < T_ROWS * K_CHANNELS; ++i )
			in[s][i] = lcg_bf16();
		for ( i = 0u; i < K_CHANNELS * K_KERNEL; ++i )
		{
			weight[s][i] = lcg_float();
			win_init[s][i] = lcg_bf16();
			win_tree[s][i] = win_init[s][i];
		}
		memset(out_tree[s], 0, sizeof(out_tree[s]));
		streams.window[s] = win_tree[s];
		streams.input_bf16[s] = in[s];
		streams.weight[s] = weight[s];
		streams.output_bf16[s] = out_tree[s];
		streams.channels[s] = K_CHANNELS;
	}
	if ( LmCausalConvStreamsLaunchC(K_KERNEL, LM_CONV_SWISH, 1u, &streams,
		slots, begin, 0, 1u, 0u, 0, T_ROWS, 0, parent) != SPARK_GPU_SUCCESS )
		failures++;
	for ( s = 0u; s < LM_CAUSAL_CONV_STREAMS; ++s )
		failures += compare_pool((const uint8_t *)win_tree[s], (const uint8_t *)win_init[s],
			sizeof(win_init[s]), "S5 uncommitted tree window");
	for ( p = 0u; p < 3u; ++p )
	{
		const uint32_t len = paths[p][0];
		for ( s = 0u; s < LM_CAUSAL_CONV_STREAMS; ++s )
		{
			uint16_t win_seq[K_CHANNELS * K_KERNEL], out_seq[K_CHANNELS];
			memcpy(win_seq, win_init[s], sizeof(win_seq));
			for ( step = 0u; step < len; ++step )
			{
				const uint32_t row = paths[p][1u + step];
				if ( LmCausalConvLaunchC(K_KERNEL, LM_CONV_SWISH, 1u, 1u,
					win_seq, slots, 0, 0, in[s] + (size_t)row * K_CHANNELS,
					weight[s], out_seq, K_CHANNELS, 1u, 1u, 0, 1u, 0, 0) != SPARK_GPU_SUCCESS )
					failures++;
				failures += compare_outputs(out_tree[s] + (size_t)row * K_CHANNELS, out_seq,
					K_CHANNELS, "S5 tree conv stream output");
			}
		}
	}
	return failures;
}

static float bf16_ulps_at_scale(float scale, float reference, float rounded)
{
	int exponent = 0;
	if ( reference == rounded || !(scale > 0.0f) )
		return 0.0f;
	(void)frexpf(scale, &exponent);
	return fabsf(reference - rounded) / ldexpf(1.0f, exponent - 8);
}

static int scenario_delta_f32_bf16_parity(void)
{
	uint8_t pool_f32[P_SLOT_F32], pool_bf16[P_SLOT_BF16];
	uint8_t pool_f32_saved[P_SLOT_F32], pool_bf16_saved[P_SLOT_BF16];
	uint8_t pool_bf16_wave[P_SLOT_BF16], pool_bf16_seq[P_SLOT_BF16];
	uint16_t q[8u * P_HEADS * P_KEY_DIM], k[8u * P_HEADS * P_KEY_DIM], v[8u * P_HEADS * P_VALUE_DIM];
	uint16_t out_f32[P_HEADS * P_VALUE_DIM], out_bf16[P_HEADS * P_VALUE_DIM];
	uint16_t out_wave[8u * P_HEADS * P_VALUE_DIM], out_seq[8u * P_HEADS * P_VALUE_DIM];
	float forget[8u * P_HEADS * P_KEY_DIM], beta[8u * P_HEADS];
	const uint32_t slot0[1] = { 0u };
	const uint32_t prefix8[2] = { 0u, 8u };
	uint32_t i, trial, step;
	float alpha_max = 0.0f, worst_ulp = 0.0f, envelope;
	int failures = 0;

	lcg_state = 0x77712345u;
	for ( trial = 0u; trial < 32u; ++trial )
	{
		for ( i = 0u; i < P_ELEMENTS; ++i )
		{
			float exact = LmBf16ToFloat(lcg_bf16());
			((float *)pool_f32)[i] = exact;
			((uint16_t *)pool_bf16)[i] = LmFloatToBf16(exact);
		}
		memcpy(pool_f32_saved, pool_f32, sizeof(pool_f32));
		memcpy(pool_bf16_saved, pool_bf16, sizeof(pool_bf16));
		for ( i = 0u; i < P_HEADS * P_KEY_DIM; ++i )
		{
			q[i] = lcg_bf16();
			k[i] = lcg_bf16();
			forget[i] = 0.5f + 0.25f * (lcg_float() + 1.0f);
		}
		for ( i = 0u; i < P_HEADS * P_VALUE_DIM; ++i )
			v[i] = lcg_bf16();
		for ( i = 0u; i < P_HEADS; ++i )
			beta[i] = 0.25f + 0.25f * (lcg_float() + 1.0f);

		delta_rule_eval(pool_f32, P_SLOT_F32, slot0, 0, 0, q, k, v, forget, beta, out_f32,
			P_HEADS, 1u, 1u, 0u, 0, 0, 0, 0, P_KEY_DIM, P_VALUE_DIM, 0);
		delta_rule_eval(pool_bf16, P_SLOT_BF16, slot0, 0, 0, q, k, v, forget, beta, out_bf16,
			P_HEADS, 1u, 1u, 0u, 0, 0, 0, 0, P_KEY_DIM, P_VALUE_DIM, 1);
		failures += compare_pool(pool_f32, pool_f32_saved, sizeof(pool_f32), "S6 uncommitted f32");
		failures += compare_pool(pool_bf16, pool_bf16_saved, sizeof(pool_bf16), "S6 uncommitted bf16");
		failures += compare_outputs(out_f32, out_bf16, P_HEADS * P_VALUE_DIM, "S6 single-step parity");

		delta_rule_eval(pool_f32, P_SLOT_F32, slot0, 0, 0, q, k, v, forget, beta, out_f32,
			P_HEADS, 1u, 1u, 1u, 0, 0, 0, 0, P_KEY_DIM, P_VALUE_DIM, 0);
		delta_rule_eval(pool_bf16, P_SLOT_BF16, slot0, 0, 0, q, k, v, forget, beta, out_bf16,
			P_HEADS, 1u, 1u, 1u, 0, 0, 0, 0, P_KEY_DIM, P_VALUE_DIM, 1);
		failures += compare_outputs(out_f32, out_bf16, P_HEADS * P_VALUE_DIM, "S6 committed single-step output");
		for ( i = 0u; i < P_ELEMENTS; ++i )
			if ( ((uint16_t *)pool_bf16)[i] != LmFloatToBf16(((float *)pool_f32)[i]) )
				failures++;
	}

	for ( i = 0u; i < P_ELEMENTS; ++i )
	{
		float raw = lcg_float();
		((float *)pool_f32)[i] = raw;
		((uint16_t *)pool_bf16)[i] = LmFloatToBf16(raw);
	}
	for ( step = 0u; step < 32u; ++step )
	{
		float scale = 0.0f;
		for ( i = 0u; i < P_HEADS * P_KEY_DIM; ++i )
		{
			q[i] = lcg_bf16();
			k[i] = lcg_bf16();
			forget[i] = 0.5f + 0.225f * (lcg_float() + 1.0f);
			if ( forget[i] > alpha_max )
				alpha_max = forget[i];
		}
		for ( i = 0u; i < P_HEADS * P_VALUE_DIM; ++i )
			v[i] = lcg_bf16();
		for ( i = 0u; i < P_HEADS; ++i )
			beta[i] = 0.25f + 0.25f * (lcg_float() + 1.0f);
		delta_rule_eval(pool_f32, P_SLOT_F32, slot0, 0, 0, q, k, v, forget, beta, out_f32,
			P_HEADS, 1u, 1u, 1u, 0, 0, 0, 0, P_KEY_DIM, P_VALUE_DIM, 0);
		delta_rule_eval(pool_bf16, P_SLOT_BF16, slot0, 0, 0, q, k, v, forget, beta, out_bf16,
			P_HEADS, 1u, 1u, 1u, 0, 0, 0, 0, P_KEY_DIM, P_VALUE_DIM, 1);
		for ( i = 0u; i < P_ELEMENTS; ++i )
		{
			float a = fabsf(((float *)pool_f32)[i]);
			if ( a > scale )
				scale = a;
		}
		for ( i = 0u; i < P_ELEMENTS; ++i )
		{
			float ulp = bf16_ulps_at_scale(scale, ((float *)pool_f32)[i], LmBf16ToFloat(((uint16_t *)pool_bf16)[i]));
			if ( ulp > worst_ulp )
				worst_ulp = ulp;
		}
	}
	envelope = (0.5f / (1.0f - alpha_max)) + 1.0f;
	if ( worst_ulp > envelope )
	{
		printf("  S6 bf16 state ULP exceeded envelope: %.4f > %.4f\n", (double)worst_ulp, (double)envelope);
		failures++;
	}

	for ( i = 0u; i < P_ELEMENTS; ++i )
	{
		uint16_t init_val = lcg_bf16();
		((uint16_t *)pool_bf16_wave)[i] = init_val;
		((uint16_t *)pool_bf16_seq)[i] = init_val;
	}
	for ( i = 0u; i < 8u * P_HEADS * P_KEY_DIM; ++i )
	{
		q[i] = lcg_bf16();
		k[i] = 0u;
		forget[i] = 0.5f;
	}
	for ( i = 0u; i < 8u * P_HEADS * P_VALUE_DIM; ++i )
		v[i] = lcg_bf16();
	for ( i = 0u; i < 8u * P_HEADS; ++i )
		beta[i] = 1.0f;
	delta_rule_eval(pool_bf16_wave, P_SLOT_BF16, slot0, prefix8, 0, q, k, v, forget, beta, out_wave,
		P_HEADS, 1u, 1u, 1u, 0, 0, 0, 0, P_KEY_DIM, P_VALUE_DIM, 1);
	for ( step = 0u; step < 8u; ++step )
		delta_rule_eval(pool_bf16_seq, P_SLOT_BF16, slot0, 0, 0,
			q + (size_t)step * P_HEADS * P_KEY_DIM,
			k + (size_t)step * P_HEADS * P_KEY_DIM,
			v + (size_t)step * P_HEADS * P_VALUE_DIM,
			forget + (size_t)step * P_HEADS * P_KEY_DIM,
			beta + (size_t)step * P_HEADS,
			out_seq + (size_t)step * P_HEADS * P_VALUE_DIM,
			P_HEADS, 1u, 1u, 1u, 0, 0, 0, 0, P_KEY_DIM, P_VALUE_DIM, 1);
	failures += compare_outputs(out_wave, out_seq, (size_t)8u * P_HEADS * P_VALUE_DIM, "S6 bf16 exact decay wave");
	failures += compare_pool(pool_bf16_wave, pool_bf16_seq, sizeof(pool_bf16_wave), "S6 bf16 exact decay state");
	return failures;
}

int main(void)
{
	int failures = 0;

	LmHostResetLaunchCount();
	LmHostSetLaunchHook(k3_launch_hook);

	failures += scenario_indexed(1u);
	failures += scenario_indexed(3u);
	failures += scenario_indexed(5u);
	{
		int before = failures;
		failures += scenario_delta_run8();
		printf("S1 delta run-of-8 vs sequential: %s\n", failures == before ? "PASS" : "FAIL");
	}
	{
		int before = failures;
		failures += scenario_delta_runs_of_one();
		printf("S2 delta runs-of-one vs NULL prefix: %s\n", failures == before ? "PASS" : "FAIL");
	}
	{
		int before = failures;
		failures += scenario_delta_mixed();
		printf("S3 delta mixed 3-run wave vs sequential: %s\n", failures == before ? "PASS" : "FAIL");
	}
	{
		int before = failures;
		failures += scenario_conv_run8();
		printf("S4 conv run-of-8 vs sequential: %s\n", failures == before ? "PASS" : "FAIL");
	}
	{
		int before = failures;
		failures += scenario_conv_streams_tree();
		printf("S5 conv streams tree vs sequential: %s\n", failures == before ? "PASS" : "FAIL");
	}
	{
		int before = failures;
		failures += scenario_delta_f32_bf16_parity();
		printf("S6 delta f32 & bf16 state parity: %s\n", failures == before ? "PASS" : "FAIL");
	}
	if ( LmHostLaunchCount() == 0u )
	{
		printf("FAIL no skl2 launches recorded\n");
		failures++;
	}
	LmHostSetLaunchHook(0);
	printf("skl2 launches verified: %llu\n", (unsigned long long)LmHostLaunchCount());
	return failures != 0;
}
