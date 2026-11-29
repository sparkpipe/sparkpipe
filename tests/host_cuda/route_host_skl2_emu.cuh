#ifndef ROUTE_HOST_SKL2_EMU_TOPK_GUARD
#define ROUTE_HOST_SKL2_EMU_TOPK_GUARD

#include <algorithm>
#include <math.h>
#include <stdint.h>
#include <vector>
#include "inference/kernels/topk.cuh"
#include "inference/kernels/dtype.cuh"

#ifndef LM_TOPK_SCORE_DEFINED
#define LM_TOPK_SCORE_DEFINED 1
template<uint32_t SCORE_TRANSFORM>
static inline float LmTopkScore(const float *scores, const uint16_t *logits_bf16, uint64_t index)
{
	const float value = logits_bf16 != 0 ? LmBf16ToFloat(logits_bf16[index]) : scores[index];
	if ( SCORE_TRANSFORM == LM_TOPK_SCORE_SIGMOID ) return(SparkMathSigmoidFast(value));
	if ( SCORE_TRANSFORM == LM_TOPK_SCORE_SQRT_SOFTPLUS ) return(SparkMathSqrtSoftplus(value));
	return(value);
}

static inline uint32_t LmTopkKey(float value)
{
	uint32_t bits = __float_as_uint(value);
	return(bits ^ ((bits >> 31u) ? 0xffffffffu : 0x80000000u));
}

static inline float LmTopkValue(uint32_t key)
{
	return(__uint_as_float(key ^ ((key >> 31u) ? 0x80000000u : 0xffffffffu)));
}

static inline uint32_t LmTopkRouteKey(float value)
{
	return((__float_as_uint(value) & 0x7f800000u) != 0x7f800000u ? LmTopkKey(value) : 0u);
}
#endif

static inline uint32_t RouteHostTopkKey(float value)
{
	uint32_t bits = __float_as_uint(value);
	return bits ^ ((bits >> 31u) ? 0xffffffffu : 0x80000000u);
}

static inline void RouteHostTopkExactRow(const float *scores, uint32_t n, uint32_t k, uint32_t *out,
	const uint32_t *sequence_of_row = 0, const uint32_t *context_length = 0, const uint32_t *row_position = 0,
	uint32_t dense_limit = 0u, uint32_t pool_stride = 1u, uint32_t row = 0u)
{
	uint32_t eff_n = n;
	if ( dense_limit != 0u && sequence_of_row != 0 && context_length != 0 )
	{
		uint32_t bound = context_length[sequence_of_row[row]];
		if ( row_position != 0 && row_position[row] + 1u < bound )
			bound = row_position[row] + 1u;
		if ( bound <= dense_limit )
			return;
		uint32_t active = pool_stride > 1u ? bound / pool_stride : bound;
		eff_n = active < n ? active : n;
	}
	if ( eff_n <= k )
	{
		for (uint32_t i = 0u; i < k; ++i)
			out[i] = i < eff_n ? i : 0xffffffffu;
		return;
	}
	std::vector<uint32_t> order(eff_n);
	for (uint32_t i = 0u; i < eff_n; ++i)
		order[i] = i;
	std::nth_element(order.begin(), order.begin() + k, order.end(), [scores](uint32_t a, uint32_t b) {
		uint32_t ka = RouteHostTopkKey(scores[a]), kb = RouteHostTopkKey(scores[b]);
		return ka != kb ? ka > kb : a < b;
	});
	order.resize(k);
	std::sort(order.begin(), order.end());
	for (uint32_t i = 0u; i < k; ++i)
		out[i] = order[i];
}

template<uint32_t THREADS, uint32_t K, bool RENORMALISE = false, uint32_t GROUPS = 1u, uint32_t TOP_GROUPS = 1u, uint32_t SCORE_TRANSFORM = LM_TOPK_SCORE_IDENTITY>
static inline void LmTopkSmallKernel(const float *scores, uint32_t n, uint32_t *out_indices, float *out_values,
	const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault)
{
	const uint32_t row = blockIdx.x;
	const uint64_t base = (uint64_t)row * n;
	std::vector<float> vals(n);
	std::vector<uint32_t> keys(n);
	for (uint32_t e = 0u; e < n; ++e)
	{
		vals[e] = LmTopkScore<SCORE_TRANSFORM>(scores, logits_bf16, base + e);
		float sel = vals[e] + (selection_bias != 0 ? selection_bias[e] : 0.0f) + 0.0f;
		keys[e] = LmTopkRouteKey(sel);
	}
	if ( GROUPS > 1u && GROUPS > TOP_GROUPS )
	{
		const uint32_t per_g = n / GROUPS;
		std::vector<uint32_t> gkey(GROUPS);
		for (uint32_t g = 0u; g < GROUPS; ++g)
		{
			uint32_t b0 = 0u, b1 = 0u;
			for (uint32_t m = 0u; m < per_g; ++m)
			{
				uint32_t v = keys[g * per_g + m];
				if ( v > b0 ) { b1 = b0; b0 = v; }
				else if ( v > b1 ) b1 = v;
			}
			gkey[g] = LmTopkRouteKey(LmTopkValue(b0) + LmTopkValue(b1));
		}
		for (uint32_t g = 0u; g < GROUPS; ++g)
		{
			uint32_t better = 0u;
			for (uint32_t o = 0u; o < GROUPS; ++o)
				if ( gkey[o] > gkey[g] || (gkey[o] == gkey[g] && o < g) )
					++better;
			if ( better >= TOP_GROUPS )
				for (uint32_t m = 0u; m < per_g; ++m)
					keys[g * per_g + m] = 0u;
		}
	}
	std::vector<uint32_t> chosen(K, 0u);
	for (uint32_t rnd = 0u; rnd < K; ++rnd)
	{
		uint32_t bk = 0u, best = 0u;
		for (uint32_t e = 0u; e < n; ++e)
			if ( keys[e] > bk || (e == 0u && bk == 0u) )
			{
				bk = keys[e];
				best = e;
			}
		chosen[rnd] = best;
		keys[best] = 0u;
		if ( bk == 0u && fault != 0 )
			*fault = 1u;
	}
	float total = 1e-20f;
	for (uint32_t i = 0u; i < K; ++i)
		total += vals[chosen[i]];
	for (uint32_t i = 0u; i < K; ++i)
	{
		out_indices[(uint64_t)row * K + i] = chosen[i];
		if ( out_values != 0 )
			out_values[(uint64_t)row * K + i] = RENORMALISE ? (vals[chosen[i]] / total) * mixture_scale : vals[chosen[i]] * mixture_scale;
	}
}
#endif

#if defined(SPARK_KV_SHARD_MAX_DEGREE) && !defined(ROUTE_HOST_SKL2_EMU_SHARD_GUARD)
#define ROUTE_HOST_SKL2_EMU_SHARD_GUARD
static inline SparkGpuError RouteHostIndexShardPack(SparkKvShard shard, const float *local_scores, uint32_t score_stride,
	const uint32_t *local_selected, uint32_t keep, uint32_t rows, uint2 *candidates)
{
	for (uint32_t row = 0u; row < rows; ++row)
		for (uint32_t e = 0u; e < keep; ++e)
		{
			uint32_t loc = local_selected[(uint64_t)row * keep + e];
			float sc = loc < score_stride ? local_scores[(uint64_t)row * score_stride + loc] : -INFINITY;
			uint32_t pos = loc < score_stride && sc > -INFINITY ? SparkKvShardLocalPosition(shard, loc) : 0xffffffffu;
			candidates[(uint64_t)row * keep + e] = make_uint2(__float_as_uint(sc), pos);
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError RouteHostIndexShardScatter(const uint2 *gathered, uint64_t rank_stride, uint32_t degree,
	uint32_t keep, uint32_t rows, uint32_t score_stride, float *scores)
{
	for (uint32_t row = 0u; row < rows; ++row)
	{
		for (uint32_t i = 0u; i < score_stride; ++i)
			scores[(uint64_t)row * score_stride + i] = -INFINITY;
		for (uint32_t d = 0u; d < degree; ++d)
			for (uint32_t j = 0u; j < keep; ++j)
			{
				uint2 c = gathered[(uint64_t)d * rank_stride + (uint64_t)row * keep + j];
				if ( c.y < score_stride )
					scores[(uint64_t)row * score_stride + c.y] = __uint_as_float(c.x);
			}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError RouteHostIndexShardTopk(const uint2 *gathered, uint64_t rank_stride, uint32_t degree,
	uint32_t keep, uint32_t rows, uint32_t positions, uint32_t k, uint32_t fill, uint32_t *selected)
{
	for (uint32_t row = 0u; row < rows; ++row)
	{
		std::vector<uint2> valid;
		for (uint32_t d = 0u; d < degree; ++d)
			for (uint32_t j = 0u; j < keep; ++j)
			{
				uint2 c = gathered[(uint64_t)d * rank_stride + (uint64_t)row * keep + j];
				if ( c.y < positions )
					valid.push_back(c);
			}
		std::sort(valid.begin(), valid.end(), [](uint2 a, uint2 b) {
			uint32_t ka = RouteHostTopkKey(__uint_as_float(a.x)), kb = RouteHostTopkKey(__uint_as_float(b.x));
			return ka != kb ? ka > kb : a.y < b.y;
		});
		if ( valid.size() > k )
			valid.resize(k);
		std::vector<uint32_t> pos;
		for (auto c : valid)
			pos.push_back(c.y);
		std::sort(pos.begin(), pos.end());
		if ( fill != 0u && pos.size() < k )
		{
			size_t cur = 0u, orig = pos.size();
			for (uint32_t v = 0u; pos.size() < k && v < positions; ++v)
			{
				if ( cur < orig && pos[cur] == v )
					++cur;
				else
					pos.push_back(v);
			}
			std::sort(pos.begin(), pos.end());
		}
		for (uint32_t i = 0u; i < k; ++i)
			selected[(uint64_t)row * k + i] = i < pos.size() ? pos[i] : 0xffffffffu;
	}
	return SPARK_GPU_SUCCESS;
}
#endif
