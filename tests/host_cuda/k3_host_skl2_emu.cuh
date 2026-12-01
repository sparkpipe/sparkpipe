#pragma once

#include <cmath>
#include <stdint.h>
#include "inference/kernels/dtype.cuh"
#include "inference/kernels/kernel_math.h"
#include "sparkpipe/spark_gpu.h"
#include "tests/cuda/legacy_cpp_shims.cuh"

#define K3_EXPANDED_PREFILL_HEADS 2u
#define K3_EXPANDED_PREFILL_TILE 16u
#define K3_ATTNRES_PERSISTENT_BLOCKS 256u

enum K3HostSkl2Ids
{
	K3SKL2_k3_split_fused_proj_256 = 1u,
	K3SKL2_k3_kda_prep_finish_128 = 2u,
	K3SKL2_k3_kda_norm_gate_128 = 3u,
	K3SKL2_k3_rms_norm_slice_256 = 4u,
	K3SKL2_k3_fold_l2_norm_128 = 5u,
	K3SKL2_k3_rms_norm_kv_shard_store_64 = 6u,
	K3SKL2_k3_layer_norm_kv_shard_store_32 = 7u,
	K3SKL2_k3_l2_load_256 = 8u,
	K3SKL2_k3_attnres_score_add_256 = 9u,
	K3SKL2_k3_attnres_mix_norm_256 = 10u,
	K3SKL2_k3_partial_add_attnres_norm_256 = 11u
};

static inline SparkGpuError K3LatentValueExpandLaunch(
	const uint8_t *, uint64_t, uint32_t, uint32_t, const uint16_t *, uint32_t, uint8_t *, uint64_t, SparkGpuStream)
{ return SPARK_GPU_SUCCESS; }

static inline SparkGpuError K3LatentExpandPitchedLaunch(
	const uint8_t *, uint32_t, const uint16_t *, uint32_t, uint8_t *, uint64_t, uint64_t, SparkGpuStream)
{ return SPARK_GPU_SUCCESS; }

static inline SparkGpuError K3LatentRopeBroadcastLaunch(
	const uint8_t *, uint32_t, uint32_t, uint8_t *, uint64_t, uint64_t, uint64_t, SparkGpuStream)
{ return SPARK_GPU_SUCCESS; }

template<class Geometry>
static inline SparkGpuError K3ExpandedGatherPrefillSourcesLaunch(
	LmKvShardGatherView, uint32_t, uint64_t, const uint8_t *, uint64_t, const uint16_t *, uint32_t,
	const uint32_t *, const uint32_t *, const uint32_t *, float, float *, uint64_t, uint32_t, SparkGpuStream)
{ return SPARK_GPU_SUCCESS; }

template<class Geometry>
static inline SparkGpuError K3ExpandedGatherPrefillLaunch(
	LmKvShardGatherView, const uint8_t *, const uint16_t *, uint32_t,
	const uint32_t *, const uint32_t *, const uint32_t *, float, float *, uint32_t, SparkGpuStream)
{ return SPARK_GPU_SUCCESS; }

template<class Plan>
static inline SparkGpuError K3Skl2Launch(uint32_t, dim3, dim3, size_t, SparkGpuStream, const Plan &)
{ return SPARK_GPU_SUCCESS; }

enum HeadHostSkl2Ids
{
	HEADSKL2_stage_embedding_lookup_pdl_bf16x8 = 1u,
	HEADSKL2_stage_embedding_alias_pdl_bf16x8 = 2u,
	HEADSKL2_stage_embedding_whole_pdl_bf16x8 = 3u,
	HEADSKL2_stage_head_rank_token_pdl_u32 = 4u,
	HEADSKL2_stage_softcap_pdl_f32 = 5u,
	HEADSKL2_stage_maxloc_pack_pdl_f32_u32 = 6u,
	HEADSKL2_stage_maxloc_unpack_pdl_u64 = 7u,
	HEADSKL2_stage_last_rows_gather_pdl_bf16x8 = 8u,
	HEADSKL2_stage_last_rows_scatter_pdl_u32_f32 = 9u,
	HEADSKL2_stage_rows_gather_pdl_bf16x8 = 10u,
	HEADSKL2_head_certified_fp8_quantize_256 = 11u,
	HEADSKL2_head_certified_hidden_norm_256 = 12u,
	HEADSKL2_head_certified_fp8_score_1024 = 13u,
	HEADSKL2_head_certified_screen_256 = 14u,
	HEADSKL2_head_certified_rescore_f32_bf16 = 15u,
	HEADSKL2_head_certified_reduce_f32 = 16u,
	HEADSKL2_head_certified_hidden_norm_batched_256 = 17u,
	HEADSKL2_head_certified_fp8_score_mma_16x64 = 18u,
	HEADSKL2_head_certified_fp8_score_mma_32x64 = 19u,
	HEADSKL2_head_certified_fp8_score_mma_64x64 = 20u,
	HEADSKL2_head_certified_fp8_score_rows_1024 = 21u,
	HEADSKL2_head_certified_screen_batched_512 = 22u,
	HEADSKL2_head_certified_rescore_batched_f32_bf16 = 23u,
	HEADSKL2_head_certified_reduce_batched_f32 = 24u
};

static inline SparkGpuError K3HostHeadLaunchArgs(uint32_t id, uint32_t gx, uint32_t gy, const SparkGpuArg *a, uint32_t n)
{
	(void)gx; (void)gy; (void)n;
	if ( id == HEADSKL2_stage_head_rank_token_pdl_u32 )
	{
		uint32_t *tokens = (uint32_t *)a[0].v.p;
		const uint32_t rows = a[1].v.u32, rank_offset = a[2].v.u32;
		for ( uint32_t r = 0u; r < rows; ++r )
			if ( tokens[r] != 0xFFFFFFFFu ) tokens[r] += rank_offset;
	}
	return SPARK_GPU_SUCCESS;
}

template<typename... A>
static inline SparkGpuError K3HostHeadPack(uint32_t id, uint32_t gx, uint32_t gy, A... a)
{ const SparkGpuArg arr[sizeof...(A)] = { a... }; return K3HostHeadLaunchArgs(id, gx, gy, arr, (uint32_t)sizeof...(A)); }

#define HEAD_SKL2_LAUNCH(dep, id, gx, gy, bx, sh, s, ...) K3HostHeadPack((id), (gx), (gy), __VA_ARGS__)

template<bool Dependent = true, typename... Args>
static inline SparkGpuError LmHeadSkl2Launch(uint32_t, dim3, uint32_t, size_t, SparkGpuStream, Args...)
{
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadSkl2Launch(uint32_t id, dim3 grid, uint32_t block, size_t shared, SparkGpuStream stream,
	uint32_t *tokens, uint32_t rows, uint32_t rank_offset)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < rows; ++row)
		if ( tokens[row] != 0xFFFFFFFFu )
			tokens[row] += rank_offset;
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	const uint16_t *qkvb, uint16_t *q, uint16_t *k, uint16_t *v, uint16_t *beta,
	uint16_t *rq, uint16_t *rk, uint16_t *rv,
	uint32_t rows, uint32_t qk_dim, uint32_t v_dim, uint32_t heads, uint32_t fused_rows)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < rows; ++row)
	{
		const uint16_t *src = qkvb + (uint64_t)row * fused_rows;
		for (uint32_t i = 0u; i < qk_dim; ++i)
		{
			q[(uint64_t)row * qk_dim + i] = src[i];
			if ( rq != 0 ) rq[(uint64_t)row * qk_dim + i] = src[i];
			k[(uint64_t)row * qk_dim + i] = src[qk_dim + i];
			if ( rk != 0 ) rk[(uint64_t)row * qk_dim + i] = src[qk_dim + i];
		}
		for (uint32_t i = 0u; i < v_dim; ++i)
		{
			v[(uint64_t)row * v_dim + i] = src[2u * qk_dim + i];
			if ( rv != 0 ) rv[(uint64_t)row * v_dim + i] = src[2u * qk_dim + i];
		}
		for (uint32_t i = 0u; i < heads; ++i)
			beta[(uint64_t)row * heads + i] = src[2u * qk_dim + v_dim + i];
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	uint16_t *query_bf16, uint16_t *key_bf16, const uint16_t *decay_logit_bf16,
	const float *channel_bias, const float *head_log_scale, const uint16_t *beta_logit_bf16,
	float *retention, float *write_gate,
	uint32_t heads, float min_log_decay, float epsilon, uint32_t rows)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < rows; ++row)
		for (uint32_t head = 0u; head < heads; ++head)
		{
			const uint64_t base = ((uint64_t)row * heads + head) * 128u;
			float qs = 0.0f, ks = 0.0f;
			for (uint32_t i = 0u; i < 128u; ++i)
			{
				const float qv = LmBf16ToFloat(query_bf16[base + i]);
				const float kv = LmBf16ToFloat(key_bf16[base + i]);
				qs += qv * qv;
				ks += kv * kv;
			}
			const float qi = 1.0f / sqrtf(qs + epsilon), ki = 1.0f / sqrtf(ks + epsilon);
			const float hls = head_log_scale[head];
			for (uint32_t i = 0u; i < 128u; ++i)
			{
				query_bf16[base + i] = LmFloatToBf16(LmBf16ToFloat(query_bf16[base + i]) * qi);
				key_bf16[base + i] = LmFloatToBf16(LmBf16ToFloat(key_bf16[base + i]) * ki);
				const float dl = LmBf16ToFloat(decay_logit_bf16[base + i]);
				const float scaled = expf(hls) * (dl + channel_bias[head * 128u + i]);
				retention[base + i] = expf(min_log_decay / (1.0f + expf(-scaled)));
			}
			const float bl = LmBf16ToFloat(beta_logit_bf16[(uint64_t)row * heads + head]);
			write_gate[(uint64_t)row * heads + head] = 1.0f / (1.0f + expf(-bl));
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	uint16_t *output_bf16, const uint16_t *gate_bf16, const float *norm_weight,
	uint32_t heads, float epsilon, uint32_t rows)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < rows; ++row)
		for (uint32_t head = 0u; head < heads; ++head)
		{
			const uint64_t base = ((uint64_t)row * heads + head) * 128u;
			float sum = 0.0f;
			for (uint32_t i = 0u; i < 128u; ++i)
			{
				const float v = LmBf16ToFloat(output_bf16[base + i]);
				sum += v * v;
			}
			const float sc = 1.0f / sqrtf(sum / 128.0f + epsilon);
			for (uint32_t i = 0u; i < 128u; ++i)
			{
				const float n = LmBf16ToFloat(LmFloatToBf16(LmBf16ToFloat(output_bf16[base + i]) * sc * norm_weight[i]));
				const float g = LmBf16ToFloat(gate_bf16[base + i]);
				output_bf16[base + i] = LmFloatToBf16(n / (1.0f + expf(-g)));
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16,
	uint32_t dim, uint32_t col_offset, uint32_t slice_width, float epsilon)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.x; ++row)
	{
		const uint64_t base = (uint64_t)row * dim;
		float sum = 0.0f;
		for (uint32_t i = 0u; i < dim; ++i)
		{
			const float v = LmBf16ToFloat(input_bf16[base + i]);
			sum += v * v;
		}
		const float sc = 1.0f / sqrtf(sum / (float)dim + epsilon);
		for (uint32_t i = 0u; i < slice_width; ++i)
		{
			const uint32_t col = col_offset + i;
			const float n = LmBf16ToFloat(LmFloatToBf16(LmBf16ToFloat(input_bf16[base + col]) * sc));
			output_bf16[(uint64_t)row * slice_width + i] = LmFloatToBf16(n * LmBf16ToFloat(weight_bf16[col]));
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	uint16_t *query_bf16, uint16_t *key_bf16, uint32_t heads, uint32_t rows, float epsilon)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < rows; ++row)
		for (uint32_t head = 0u; head < heads; ++head)
		{
			const uint64_t base = ((uint64_t)row * heads + head) * 128u;
			float qs = 0.0f, ks = 0.0f;
			for (uint32_t i = 0u; i < 128u; ++i)
			{
				const float qv = LmBf16ToFloat(query_bf16[base + i]);
				const float kv = LmBf16ToFloat(key_bf16[base + i]);
				qs += qv * qv;
				ks += kv * kv;
			}
			const float qi = 1.0f / sqrtf(qs + epsilon), ki = 1.0f / sqrtf(ks + epsilon);
			for (uint32_t i = 0u; i < 128u; ++i)
			{
				query_bf16[base + i] = LmFloatToBf16(LmBf16ToFloat(query_bf16[base + i]) * qi);
				key_bf16[base + i] = LmFloatToBf16(LmBf16ToFloat(key_bf16[base + i]) * ki);
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline uint16_t *K3HostShardSlot(const LmKvShardView &view, uint32_t seq, uint32_t pos, uint32_t page_slots, uint32_t slot_bytes)
{
	if ( SparkKvShardOwns(view.shard, pos) == 0u || seq >= view.pages.sequence_count )
		return 0;
	const uint32_t page = pos / page_slots;
	if ( page >= view.pages.page_table_stride )
		return 0;
	const uint32_t phys = view.pages.page_table[(uint64_t)seq * view.pages.page_table_stride + page];
	if ( phys >= view.pages.pool_page_count )
		return 0;
	const uint32_t sh_ps = page_slots / view.shard.degree;
	const uint32_t sip = view.shard.degree > 1u ? SparkKvShardSlotInPage(view.shard, page_slots, pos) : (pos % page_slots);
	return (uint16_t *)(view.pages.pool + ((uint64_t)phys * sh_ps + sip) * slot_bytes);
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	LmKvShardView view, const uint16_t *rows_bf16, const uint16_t *norm_weight,
	const uint32_t *sequence_of_row, const uint32_t *position_of_row,
	uint32_t row_count, float epsilon, uint16_t *kv_all, uint32_t total_ctx, uint32_t page_slots, uint32_t slot_bytes)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < row_count; ++row)
	{
		const uint32_t pos = position_of_row[row];
		uint16_t *dst_all = kv_all != 0 && pos < total_ctx ? kv_all + (uint64_t)pos * 576u : 0;
		uint16_t *slot = K3HostShardSlot(view, sequence_of_row[row], pos, page_slots, slot_bytes);
		if ( slot == 0 && dst_all == 0 )
			continue;
		const uint16_t *src = rows_bf16 + (uint64_t)row * 576u;
		float sum = 0.0f;
		for (uint32_t i = 0u; i < 512u; ++i) { const float v = LmBf16ToFloat(src[i]); sum += v * v; }
		const float sc = 1.0f / sqrtf(sum / 512.0f + epsilon);
		for (uint32_t i = 0u; i < 512u; ++i)
		{
			const uint16_t out = LmFloatToBf16(LmBf16ToFloat(LmFloatToBf16(LmBf16ToFloat(src[i]) * sc)) * LmBf16ToFloat(norm_weight[i]));
			if ( slot != 0 ) slot[i] = out;
			if ( dst_all != 0 ) dst_all[i] = out;
		}
		for (uint32_t i = 0u; i < 64u; ++i)
		{
			if ( slot != 0 ) slot[512u + i] = src[512u + i];
			if ( dst_all != 0 ) dst_all[512u + i] = src[512u + i];
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	LmKvShardView view, const uint16_t *rows_bf16, const uint16_t *weight, const uint16_t *bias,
	const uint32_t *sequence_of_row, const uint32_t *position_of_row,
	uint32_t row_count, float epsilon, uint32_t page_slots, uint32_t slot_bytes)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < row_count; ++row)
	{
		uint16_t *slot = K3HostShardSlot(view, sequence_of_row[row], position_of_row[row], page_slots, slot_bytes);
		if ( slot == 0 )
			continue;
		const uint16_t *src = rows_bf16 + (uint64_t)row * 128u;
		float sum = 0.0f, sum_sq = 0.0f;
		for (uint32_t i = 0u; i < 128u; ++i) { const float v = LmBf16ToFloat(src[i]); sum += v; sum_sq += v * v; }
		const float mean = sum / 128.0f;
		const float inv = 1.0f / sqrtf(fmaxf(sum_sq / 128.0f - mean * mean, 0.0f) + epsilon);
		for (uint32_t i = 0u; i < 128u; ++i)
			slot[i] = LmFloatToBf16(((LmBf16ToFloat(src[i]) - mean) * inv * LmBf16ToFloat(weight[i])) + LmBf16ToFloat(bias[i]));
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	const uint16_t *bank_bf16, uint16_t *partial_bf16, const uint16_t *addend_bf16, const uint16_t *score_w,
	float *score_f32, uint32_t sources, uint32_t rows, uint32_t hidden, uint32_t max_sources, float eps)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t r = 0u; r < grid.x; ++r)
	{
		if ( addend_bf16 != 0 )
			for (uint32_t i = 0u; i < hidden; ++i)
				partial_bf16[(uint64_t)r * hidden + i] = LmFloatToBf16(
					LmBf16ToFloat(partial_bf16[(uint64_t)r * hidden + i]) + LmBf16ToFloat(addend_bf16[(uint64_t)r * hidden + i]));
		for (uint32_t s = 0u; s < sources; ++s)
		{
			const uint16_t *src = (s + 1u == sources) ? (partial_bf16 + (uint64_t)r * hidden) : (bank_bf16 + ((uint64_t)s * rows + r) * hidden);
			float sq = 0.0f;
			for (uint32_t i = 0u; i < hidden; ++i) { const float v = LmBf16ToFloat(src[i]); sq += v * v; }
			const float inv = SparkMathRmsScale(sq, (float)hidden, eps);
			float dot = 0.0f;
			for (uint32_t i = 0u; i < hidden; ++i)
				dot += LmBf16ToFloat(LmFloatToBf16(LmBf16ToFloat(src[i]) * inv)) * LmBf16ToFloat(score_w[i]);
			score_f32[(uint64_t)r * max_sources + s] = dot;
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	const uint16_t *bank_bf16, const uint16_t *partial_bf16, const float *score_f32, const uint16_t *norm_w,
	uint16_t *hidden_bf16, uint16_t *normed_bf16, uint32_t sources, uint32_t rows, uint32_t hidden, uint32_t max_sources, float eps)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t r = 0u; r < grid.x; ++r)
	{
		float w[16], mx = -INFINITY, sum = 0.0f;
		for (uint32_t s = 0u; s < sources; ++s) mx = fmaxf(mx, score_f32[(uint64_t)r * max_sources + s]);
		for (uint32_t s = 0u; s < sources; ++s) { w[s] = expf(score_f32[(uint64_t)r * max_sources + s] - mx); sum += w[s]; }
		for (uint32_t s = 0u; s < sources; ++s) w[s] /= sum;
		float sq = 0.0f;
		for (uint32_t i = 0u; i < hidden; ++i)
		{
			float acc = 0.0f;
			for (uint32_t s = 0u; s < sources; ++s)
			{
				const uint16_t *src = (s + 1u == sources) ? (partial_bf16 + (uint64_t)r * hidden) : (bank_bf16 + ((uint64_t)s * rows + r) * hidden);
				acc += w[s] * LmBf16ToFloat(src[i]);
			}
			const uint16_t v = LmFloatToBf16(acc);
			if ( hidden_bf16 != 0 ) hidden_bf16[(uint64_t)r * hidden + i] = v;
			const float vf = LmBf16ToFloat(v);
			sq += vf * vf;
		}
		if ( norm_w != 0 && normed_bf16 != 0 )
		{
			const float sc = SparkMathRmsScale(sq, (float)hidden, eps);
			for (uint32_t i = 0u; i < hidden; ++i)
			{
				const float v = LmBf16ToFloat(hidden_bf16[(uint64_t)r * hidden + i]);
				normed_bf16[(uint64_t)r * hidden + i] = LmFloatToBf16(LmBf16ToFloat(LmFloatToBf16(v * sc)) * LmBf16ToFloat(norm_w[i]));
			}
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError K3Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream,
	const uint16_t *bank_bf16, uint16_t *partial_bf16, const uint16_t *addend_bf16, const uint16_t *score_w, const uint16_t *norm_w,
	uint16_t *hidden_bf16, uint16_t *normed_bf16, uint32_t sources, uint32_t rows, uint32_t hidden, float eps)
{
	(void)grid;
	std::vector<float> scores((uint64_t)rows * 16u);
	K3Skl2Launch(K3SKL2_k3_attnres_score_add_256, dim3(rows, sources), block, shared, stream,
		bank_bf16, partial_bf16, addend_bf16, score_w, scores.data(), sources, rows, hidden, 16u, eps);
	return K3Skl2Launch(K3SKL2_k3_attnres_mix_norm_256, dim3(rows), block, shared, stream,
		bank_bf16, partial_bf16, scores.data(), norm_w, hidden_bf16, normed_bf16, sources, rows, hidden, 16u, eps);
}

static inline SparkGpuError K3ExpandedGatherPrefillSourcesLaunchC(
	uint32_t, LmKvShardGatherView, uint32_t, uint64_t, const uint8_t *, uint64_t, const uint16_t *, uint32_t,
	const uint32_t *, const uint32_t *, const uint32_t *, float, float *, uint64_t, uint32_t, SparkGpuStream)
{ return SPARK_GPU_SUCCESS; }

static inline SparkGpuError K3ExpandedGatherPrefillLaunchC(
	uint32_t, LmKvShardGatherView, const uint8_t *, const uint16_t *, uint32_t,
	const uint32_t *, const uint32_t *, const uint32_t *, float, float *, uint32_t, SparkGpuStream)
{ return SPARK_GPU_SUCCESS; }

static inline SparkGpuError K3Skl2_k3_l2_load_256(uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream, const void *)
{ return SPARK_GPU_SUCCESS; }

static inline SparkGpuError K3Skl2_k3_split_fused_proj_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *qkvb, const void *q, const void *k, const void *v, const void *beta, const void *rq, const void *rk, const void *rv,
	uint32_t rows, uint32_t qk_dim, uint32_t v_dim, uint32_t heads, uint32_t fused_rows)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_split_fused_proj_256, dim3(gx, gy, gz), dim3(256u), sh, s, (const uint16_t *)qkvb, (uint16_t *)q, (uint16_t *)k, (uint16_t *)v, (uint16_t *)beta, (uint16_t *)rq, (uint16_t *)rk, (uint16_t *)rv, rows, qk_dim, v_dim, heads, fused_rows); }

static inline SparkGpuError K3Skl2_k3_kda_prep_finish_128(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *q, const void *k, const void *dl, const void *cb, const void *hls, const void *bl, const void *ret, const void *wg,
	uint32_t heads, float mld, float eps, uint32_t rows)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_kda_prep_finish_128, dim3(gx, gy, gz), dim3(128u), sh, s, (uint16_t *)q, (uint16_t *)k, (const uint16_t *)dl, (const float *)cb, (const float *)hls, (const uint16_t *)bl, (float *)ret, (float *)wg, heads, mld, eps, rows); }

static inline SparkGpuError K3Skl2_k3_kda_norm_gate_128(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *out, const void *gate, const void *nw, uint32_t heads, float eps, uint32_t rows)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_kda_norm_gate_128, dim3(gx, gy, gz), dim3(128u), sh, s, (uint16_t *)out, (const uint16_t *)gate, (const float *)nw, heads, eps, rows); }

static inline SparkGpuError K3Skl2_k3_rms_norm_slice_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *in, const void *w, const void *out, uint32_t dim, uint32_t off, uint32_t sw, float eps)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_rms_norm_slice_256, dim3(gx, gy, gz), dim3(256u), sh, s, (const uint16_t *)in, (const uint16_t *)w, (uint16_t *)out, dim, off, sw, eps); }

static inline SparkGpuError K3Skl2_k3_fold_l2_norm_128(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *q, const void *k, uint32_t heads, uint32_t rows, float eps)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_fold_l2_norm_128, dim3(gx, gy, gz), dim3(128u), sh, s, (uint16_t *)q, (uint16_t *)k, heads, rows, eps); }

static inline SparkGpuError K3Skl2_k3_rms_norm_kv_shard_store_64(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *view, const void *rows, const void *nw, const void *seq, const void *pos, uint32_t rc, float eps, const void *kv_all, uint32_t tctx, uint32_t ps, uint32_t sb)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_rms_norm_kv_shard_store_64, dim3(gx, gy, gz), dim3(64u), sh, s, *(const LmKvShardView *)view, (const uint16_t *)rows, (const uint16_t *)nw, (const uint32_t *)seq, (const uint32_t *)pos, rc, eps, (uint16_t *)kv_all, tctx, ps, sb); }

static inline SparkGpuError K3Skl2_k3_layer_norm_kv_shard_store_32(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *view, const void *rows, const void *w, const void *b, const void *seq, const void *pos, uint32_t rc, float eps, uint32_t ps, uint32_t sb)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_layer_norm_kv_shard_store_32, dim3(gx, gy, gz), dim3(32u), sh, s, *(const LmKvShardView *)view, (const uint16_t *)rows, (const uint16_t *)w, (const uint16_t *)b, (const uint32_t *)seq, (const uint32_t *)pos, rc, eps, ps, sb); }

static inline SparkGpuError K3Skl2_k3_attnres_score_add_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *bank, const void *part, const void *add, const void *sw, const void *sf, uint32_t srcs, uint32_t rows, uint32_t hid, uint32_t msrcs, float eps)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_attnres_score_add_256, dim3(gx, gy, gz), dim3(256u), sh, s, (const uint16_t *)bank, (uint16_t *)part, (const uint16_t *)add, (const uint16_t *)sw, (float *)sf, srcs, rows, hid, msrcs, eps); }

static inline SparkGpuError K3Skl2_k3_attnres_mix_norm_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *bank, const void *part, const void *sf, const void *nw, const void *hid_out, const void *norm_out, uint32_t srcs, uint32_t rows, uint32_t hid, uint32_t msrcs, float eps)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_attnres_mix_norm_256, dim3(gx, gy, gz), dim3(256u), sh, s, (const uint16_t *)bank, (const uint16_t *)part, (const float *)sf, (const uint16_t *)nw, (uint16_t *)hid_out, (uint16_t *)norm_out, srcs, rows, hid, msrcs, eps); }

static inline SparkGpuError K3Skl2_k3_partial_add_attnres_norm_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *bank, const void *part, const void *add, const void *sw, const void *nw, const void *hid_out, const void *norm_out, uint32_t srcs, uint32_t rows, uint32_t hid, float eps)
{ (void)dep; return K3Skl2Launch(K3SKL2_k3_partial_add_attnres_norm_256, dim3(gx, gy, gz), dim3(256u), sh, s, (const uint16_t *)bank, (uint16_t *)part, (const uint16_t *)add, (const uint16_t *)sw, (const uint16_t *)nw, (uint16_t *)hid_out, (uint16_t *)norm_out, srcs, rows, hid, eps); }

static inline SparkGpuError HeadSkl2_stage_head_rank_token_pdl_u32(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s,
	const void *tokens, uint32_t rows, uint32_t rank_offset)
{ (void)dep; return LmHeadSkl2Launch(HEADSKL2_stage_head_rank_token_pdl_u32, dim3(gx, gy, gz), 256u, sh, s, (uint32_t *)tokens, rows, rank_offset); }

static inline SparkGpuError LmHeadCandidateC(uint32_t dep, uint32_t tiles, uint32_t rows, SparkGpuStream s,
	const uint16_t *normed, const uint16_t *head_w, const uint32_t *tids, float *cs, uint32_t *ct, uint32_t hid, uint32_t vocab)
{ return NormSkl2_head_candidate_256_1024_pdl_bf16(tiles, rows, 1u, 0u, dep, s, normed, head_w, tids, cs, ct, rows, hid, vocab); }

static inline SparkGpuError LmHeadCommitC(uint32_t dep, uint32_t rows, SparkGpuStream s,
	const float *cs, const uint32_t *ct, uint32_t tiles, uint32_t *tout, float *sout)
{ return NormSkl2_head_commit_argmax_pdl_f32(rows, 1u, 1u, 0u, dep, s, cs, ct, tiles, tout, sout, rows); }
