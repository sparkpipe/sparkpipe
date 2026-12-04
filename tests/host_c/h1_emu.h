#ifndef SPARKPIPE_TESTS_HOST_C_H1_EMU_H
#define SPARKPIPE_TESTS_HOST_C_H1_EMU_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tests/host_c/lm_host_c.h"
#include "inference/kernels/gemm.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/topk.h"

static inline SparkGpuError H1EmuClampedUpGate(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[1].v.p;
	const uint32_t dim = a[2].v.u32;
	const float limit = a[3].v.f32;
	uint32_t r, i;
	for ( r = 0u; r < gx; ++r )
	{
		const uint16_t *u_ptr = in_bf16 + (uint64_t)r * dim * 2u;
		const uint16_t *g_ptr = u_ptr + dim;
		uint16_t *dst = out_bf16 + (uint64_t)r * dim;
		for ( i = 0u; i < dim; ++i )
			dst[i] = LmFloatToBf16(SparkMathGateLimitedGlu(LmBf16ToFloat(g_ptr[i]), LmBf16ToFloat(u_ptr[i]), limit));
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuSituMul(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[1].v.p;
	const uint32_t dim = a[2].v.u32;
	const uint64_t pitch = a[3].v.u64;
	const float beta = a[4].v.f32;
	const float linear_beta = a[5].v.f32;
	const uint32_t rg = a[6].v.u32 != 0u ? a[6].v.u32 : 1u;
	uint32_t bx, i;
	for ( bx = 0u; bx < gx; ++bx )
	{
		const uint32_t rq = bx / rg;
		const uint32_t rr = bx % rg;
		const uint16_t *g_ptr = in_bf16 + (uint64_t)bx * dim * 2u;
		const uint16_t *u_ptr = g_ptr + dim;
		uint16_t *dst = out_bf16 + (uint64_t)rq * pitch + (uint64_t)rr * dim;
		for ( i = 0u; i < dim; ++i )
			dst[i] = LmFloatToBf16(SparkMathSitu(LmBf16ToFloat(g_ptr[i]), LmBf16ToFloat(u_ptr[i]), beta, linear_beta));
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuOutputGate(uint32_t gx, const SparkGpuArg *a)
{
	uint16_t *primary = (uint16_t *)a[0].v.p;
	const uint16_t *secondary = (const uint16_t *)a[1].v.p;
	const uint32_t width = a[2].v.u32;
	uint32_t r, i;
	for ( r = 0u; r < gx; ++r )
		for ( i = 0u; i < width; ++i )
		{
			const uint64_t idx = (uint64_t)r * width + i;
			primary[idx] = LmFloatToBf16(LmBf16ToFloat(primary[idx]) * SparkMathSigmoid(LmBf16ToFloat(secondary[idx])));
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuMoeFinalize(const SparkGpuArg *a)
{
	const uint16_t *packed = (const uint16_t *)a[0].v.p;
	const uint32_t *row_map = (const uint32_t *)a[1].v.p;
	const float *route_w = (const float *)a[2].v.p;
	uint16_t *out = (uint16_t *)a[3].v.p;
	const uint32_t tokens = a[4].v.u32;
	const uint32_t top_k = a[5].v.u32;
	const uint32_t dim = a[6].v.u32;
	uint32_t tok, elem, rt;
	for ( tok = 0u; tok < tokens; ++tok )
		for ( elem = 0u; elem < dim; ++elem )
		{
			float tot = 0.0f;
			for ( rt = 0u; rt < top_k; ++rt )
			{
				const uint32_t sl = tok * top_k + rt;
				const uint32_t pr = row_map[sl];
				tot += LmBf16ToFloat(packed[(uint64_t)pr * dim + elem]) * route_w[sl];
			}
			out[(uint64_t)tok * dim + elem] = LmFloatToBf16(tot);
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuRmsNormSigmoidGateF32(const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	const uint16_t *gate_bf16 = (const uint16_t *)a[1].v.p;
	const float *weight = (const float *)a[2].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[3].v.p;
	const uint32_t rows = a[4].v.u32;
	const uint32_t heads = a[5].v.u32;
	const uint32_t hd = a[6].v.u32;
	const float eps = a[7].v.f32;
	uint32_t r, h, i;
	for ( r = 0u; r < rows; ++r )
		for ( h = 0u; h < heads; ++h )
		{
			const uint64_t base = ((uint64_t)r * heads + h) * hd;
			float sum_sq = 0.0f, scale;
			for ( i = 0u; i < hd; ++i )
			{
				const float v = LmBf16ToFloat(in_bf16[base + i]);
				sum_sq += v * v;
			}
			scale = SparkMathRmsScale(sum_sq, (float)hd, eps);
			for ( i = 0u; i < hd; ++i )
			{
				const float v = LmBf16ToFloat(in_bf16[base + i]);
				const float g = SparkMathSigmoid(LmBf16ToFloat(gate_bf16[base + i]));
				out_bf16[base + i] = LmFloatToBf16(SparkMathRmsNormGateOnce(v, scale, weight[i], g));
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuCopyRowsStrided(const SparkGpuArg *a)
{
	const uint16_t *src = (const uint16_t *)a[0].v.p;
	uint16_t *dst = (uint16_t *)a[1].v.p;
	const uint32_t rows = a[2].v.u32;
	const uint32_t dim = a[3].v.u32;
	const uint64_t stride = a[4].v.u64;
	uint32_t r;
	for ( r = 0u; r < rows; ++r )
		memcpy(dst + (uint64_t)r * stride, src + (uint64_t)r * dim, (size_t)dim * sizeof(uint16_t));
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuCausalConv(const char *name, const SparkGpuArg *a)
{
	uint16_t *window = (uint16_t *)a[0].v.p;
	const uint32_t *slot_idx = (const uint32_t *)a[1].v.p;
	const uint32_t *seq_begin = (const uint32_t *)a[2].v.p;
	const uint32_t *seq_count = (const uint32_t *)a[3].v.p;
	const uint16_t *in_bf16 = (const uint16_t *)a[4].v.p;
	const void *w_ptr = a[5].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[6].v.p;
	const uint32_t channels = a[7].v.u32;
	const uint32_t seqs = a[8].v.u32;
	const uint32_t commit = a[9].v.u32;
	const uint32_t *seq_rows = (const uint32_t *)a[10].v.p;
	const int w_f32 = strstr(name, "_f32") != 0;
	const int is_swish = strstr(name, "swish") != 0;
	uint32_t s, c, ord, k;
	for ( s = 0u; s < seqs; ++s )
	{
		const uint32_t beg = seq_begin != 0 ? seq_begin[s] : s;
		const uint32_t end = seq_count != 0 ? (beg + seq_count[s]) : (seq_begin != 0 ? seq_begin[s + 1u] : (s + 1u));
		uint16_t *slot = window + (uint64_t)slot_idx[s] * channels * 4u;
		for ( c = 0u; c < channels; ++c )
		{
			uint16_t h[4];
			for ( k = 0u; k < 4u; ++k )
				h[k] = slot[(uint64_t)c * 4u + k];
			for ( ord = beg; ord < end; ++ord )
			{
				const uint32_t row = seq_rows != 0 ? seq_rows[ord] : ord;
				float acc = 0.0f;
				h[0] = h[1]; h[1] = h[2]; h[2] = h[3];
				h[3] = in_bf16[(uint64_t)row * channels + c];
				for ( k = 0u; k < 4u; ++k )
				{
					const float wv = w_f32 ? ((const float *)w_ptr)[(uint64_t)c * 4u + k]
						: LmBf16ToFloat(((const uint16_t *)w_ptr)[(uint64_t)c * 4u + k]);
					acc += LmBf16ToFloat(h[k]) * wv;
				}
				if ( is_swish )
				{
					const float conv_val = w_f32 ? acc : LmBf16ToFloat(LmFloatToBf16(acc));
					acc = SparkMathSilu(conv_val);
				}
				out_bf16[(uint64_t)row * channels + c] = LmFloatToBf16(acc);
			}
			if ( commit != 0u )
				for ( k = 0u; k < 4u; ++k )
					slot[(uint64_t)c * 4u + k] = h[k];
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline void H1DeltaRuleExec(
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *seq_begin, const uint32_t *seq_count,
	const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16,
	const float *forget_gate, const float *write_gate, uint16_t *output_bf16,
	uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences,
	uint32_t commit, const uint32_t *seq_rows,
	uint32_t key_dim, uint32_t value_dim, uint32_t state_bf16)
{
	const uint64_t head_elems = (uint64_t)key_dim * value_dim;
	const uint64_t head_bytes = head_elems * (state_bf16 != 0u ? sizeof(uint16_t) : sizeof(float));
	const float q_scale = 1.0f / sqrtf((float)key_dim);
	float *st = (float *)malloc((size_t)head_elems * sizeof(float));
	float *kn = (float *)malloc((size_t)key_dim * sizeof(float));
	float *qn = (float *)malloc((size_t)key_dim * sizeof(float));
	uint32_t seq, head, c, e, ord;
	if ( st == 0 || kn == 0 || qn == 0 )
	{
		free(st); free(kn); free(qn);
		return;
	}
	for ( seq = 0u; seq < sequences; ++seq )
	{
		const uint32_t beg = seq_begin != 0 ? seq_begin[seq] : seq;
		const uint32_t end = seq_count != 0 ? (beg + seq_count[seq]) : (seq_begin != 0 ? seq_begin[seq + 1u] : (seq + 1u));
		uint8_t *slot_base = state_pool + (uint64_t)state_index[seq] * slot_bytes;
		for ( head = 0u; head < key_heads; ++head )
		{
			uint8_t *hp = slot_base + (uint64_t)head * head_bytes;
			for ( c = 0u; c < key_dim; ++c )
				for ( e = 0u; e < value_dim; ++e )
				{
					const uint64_t idx = (uint64_t)c * value_dim + e;
					st[idx] = state_bf16 != 0u ? LmBf16ToFloat(((const uint16_t *)hp)[idx]) : ((const float *)hp)[idx];
				}
			for ( ord = beg; ord < end; ++ord )
			{
				const uint32_t row = seq_rows != 0 ? seq_rows[ord] : ord;
				const uint64_t rh = (uint64_t)row * key_heads + head;
				const uint16_t *kp = key_bf16 + rh * key_dim;
				const uint16_t *qp = query_bf16 != 0 ? query_bf16 + rh * key_dim : 0;
				const uint16_t *vp = value_bf16 + rh * value_heads_per_key * value_dim;
				const float *fg = forget_gate + rh * key_dim;
				const float beta = write_gate[rh];
				float kk = 0.0f, qq = 0.0f, k_inv, q_inv;
				for ( c = 0u; c < key_dim; ++c )
				{
					const float kv = LmBf16ToFloat(kp[c]);
					kk += kv * kv;
					if ( qp != 0 )
					{
						const float qv = LmBf16ToFloat(qp[c]);
						qq += qv * qv;
					}
				}
				k_inv = 1.0f / sqrtf(kk + 1.0e-6f);
				q_inv = (1.0f / sqrtf(qq + 1.0e-6f)) * q_scale;
				for ( c = 0u; c < key_dim; ++c )
				{
					kn[c] = LmBf16ToFloat(kp[c]) * k_inv;
					qn[c] = qp != 0 ? (LmBf16ToFloat(qp[c]) * q_inv) : 0.0f;
				}
				for ( e = 0u; e < value_dim; ++e )
				{
					float pred = 0.0f, coeff, total = 0.0f;
					for ( c = 0u; c < key_dim; ++c )
						pred += st[(uint64_t)c * value_dim + e] * kn[c] * fg[c];
					coeff = beta * (LmBf16ToFloat(vp[e]) - pred);
					for ( c = 0u; c < key_dim; ++c )
					{
						const float nv = fg[c] * st[(uint64_t)c * value_dim + e] + coeff * kn[c];
						st[(uint64_t)c * value_dim + e] = nv;
						total += nv * qn[c];
					}
					if ( output_bf16 != 0 )
						output_bf16[rh * value_dim + e] = LmFloatToBf16(total);
				}
			}
			if ( commit != 0u )
				for ( c = 0u; c < key_dim; ++c )
					for ( e = 0u; e < value_dim; ++e )
					{
						const uint64_t idx = (uint64_t)c * value_dim + e;
						if ( state_bf16 != 0u )
							((uint16_t *)hp)[idx] = LmFloatToBf16(st[idx]);
						else
							((float *)hp)[idx] = st[idx];
					}
		}
	}
	free(st); free(kn); free(qn);
}

static inline SparkGpuError H1EmuDeltaRule(const char *name, const SparkGpuArg *a)
{
	if ( strcmp(name, "delta_rule_decode1_256_128_128_4_pdl") == 0 )
	{
		H1DeltaRuleExec(
			(uint8_t *)a[0].v.p, a[1].v.u32, (const uint32_t *)a[2].v.p,
			(const uint32_t *)a[3].v.p, (const uint32_t *)0,
			(const uint16_t *)a[4].v.p, (const uint16_t *)a[5].v.p, (const uint16_t *)a[6].v.p,
			(const float *)a[7].v.p, (const float *)a[8].v.p, (uint16_t *)a[9].v.p,
			a[10].v.u32, a[11].v.u32, a[12].v.u32, a[13].v.u32, (const uint32_t *)a[14].v.p,
			128u, 128u, 0u);
		return SPARK_GPU_SUCCESS;
	}
	H1DeltaRuleExec(
		(uint8_t *)a[0].v.p, a[1].v.u32, (const uint32_t *)a[2].v.p,
		(const uint32_t *)a[3].v.p, (const uint32_t *)a[4].v.p,
		(const uint16_t *)a[5].v.p, (const uint16_t *)a[6].v.p, (const uint16_t *)a[7].v.p,
		(const float *)a[8].v.p, (const float *)a[9].v.p, (uint16_t *)a[10].v.p,
		a[11].v.u32, a[12].v.u32, a[13].v.u32, a[14].v.u32, (const uint32_t *)a[15].v.p,
		128u, 128u, 0u);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuHeadCandidate(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *normed = (const uint16_t *)a[0].v.p;
	const uint16_t *head_w = (const uint16_t *)a[1].v.p;
	const uint32_t *token_ids = (const uint32_t *)a[2].v.p;
	float *cand_score = (float *)a[3].v.p;
	uint32_t *cand_token = (uint32_t *)a[4].v.p;
	const uint32_t rows = a[5].v.u32;
	const uint32_t hidden = a[6].v.u32;
	const uint32_t vocab = a[7].v.u32;
	uint32_t r, tile, idx, k;
	for ( r = 0u; r < rows; ++r )
	{
		const uint16_t *act = normed + (uint64_t)r * hidden;
		for ( tile = 0u; tile < gx; ++tile )
		{
			const uint32_t beg = tile * 1024u;
			const uint32_t end = beg + 1024u < vocab ? beg + 1024u : vocab;
			float best = -INFINITY;
			uint32_t best_tok = 0u;
			for ( idx = beg; idx < end; ++idx )
			{
				const uint32_t tok = token_ids != 0 ? token_ids[idx] : idx;
				const uint16_t *wr = head_w + (uint64_t)tok * hidden;
				float tot = 0.0f;
				for ( k = 0u; k < hidden; ++k )
					tot += LmBf16ToFloat(act[k]) * LmBf16ToFloat(wr[k]);
				if ( tot > best )
				{
					best = tot;
					best_tok = tok;
				}
			}
			cand_score[(uint64_t)r * gx + tile] = best;
			cand_token[(uint64_t)r * gx + tile] = best_tok;
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuHeadCommit(const SparkGpuArg *a)
{
	const float *cand_score = (const float *)a[0].v.p;
	const uint32_t *cand_token = (const uint32_t *)a[1].v.p;
	const uint32_t tiles = a[2].v.u32;
	uint32_t *tok_out = (uint32_t *)a[3].v.p;
	float *score_out = (float *)a[4].v.p;
	const uint32_t rows = a[5].v.u32;
	uint32_t r, t;
	for ( r = 0u; r < rows; ++r )
	{
		float best = -INFINITY;
		uint32_t best_tok = 0xFFFFFFFFu;
		for ( t = 0u; t < tiles; ++t )
		{
			const float sc = cand_score[(uint64_t)r * tiles + t];
			const uint32_t tk = cand_token[(uint64_t)r * tiles + t];
			if ( sc > best || (sc == best && tk < best_tok) )
			{
				best = sc;
				best_tok = tk;
			}
		}
		tok_out[r] = best_tok;
		if ( score_out != 0 )
			score_out[r] = best;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuRouteTopk(uint32_t gx, const SparkGpuArg *a)
{
	const float *scores = (const float *)a[0].v.p;
	const uint16_t *logits_bf16 = (const uint16_t *)a[1].v.p;
	const float *bias = (const float *)a[2].v.p;
	const uint32_t n = a[3].v.u32;
	const uint32_t k = a[4].v.u32;
	const uint32_t score_transform = a[7].v.u32;
	const uint32_t renormalise = a[8].v.u32;
	const float mixture_scale = a[9].v.f32;
	uint32_t *out_indices = (uint32_t *)a[10].v.p;
	float *out_values = (float *)a[11].v.p;
	uint32_t *fault = (uint32_t *)a[12].v.p;
	float sc[LM_TOPK_SMALL_LIMIT], sel[LM_TOPK_SMALL_LIMIT];
	uint8_t used[LM_TOPK_SMALL_LIMIT];
	uint32_t r, e, j;
	if ( fault != 0 )
		*fault = 0u;
	if ( n > LM_TOPK_SMALL_LIMIT )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	for ( r = 0u; r < gx; ++r )
	{
		float sum = 0.0f;
		memset(used, 0, n);
		for ( e = 0u; e < n; ++e )
		{
			const float raw = logits_bf16 != 0 ? LmBf16ToFloat(logits_bf16[(uint64_t)r * n + e]) : scores[(uint64_t)r * n + e];
			float v = raw;
			if ( score_transform == LM_TOPK_SCORE_SIGMOID )
				v = SparkMathSigmoid(raw);
			else if ( score_transform == LM_TOPK_SCORE_SQRT_SOFTPLUS )
				v = SparkMathSqrtSoftplus(raw);
			sc[e] = v;
			sel[e] = v + (bias != 0 ? bias[e] : 0.0f);
		}
		for ( j = 0u; j < k; ++j )
		{
			uint32_t best_e = 0u;
			float best_v = -INFINITY;
			int found = 0;
			for ( e = 0u; e < n; ++e )
			{
				if ( used[e] != 0u )
					continue;
				if ( !found || sel[e] > best_v )
				{
					found = 1;
					best_v = sel[e];
					best_e = e;
				}
			}
			used[best_e] = 1u;
			out_indices[(uint64_t)r * k + j] = best_e;
			sum += sc[best_e];
		}
		if ( out_values != 0 )
		{
			for ( j = 0u; j < k; ++j )
			{
				const uint32_t ch = out_indices[(uint64_t)r * k + j];
				const float w = (renormalise != 0u && sum > 0.0f) ? (sc[ch] / sum) : sc[ch];
				out_values[(uint64_t)r * k + j] = w * mixture_scale;
			}
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuRouteBuildGeneric(const SparkGpuArg *a)
{
	const uint32_t *route_expert = (const uint32_t *)a[0].v.p;
	const uint32_t routes = a[1].v.u32;
	const uint32_t top_k = a[2].v.u32;
	const uint32_t experts = a[3].v.u32;
	uint32_t *group_row_offset = (uint32_t *)a[4].v.p;
	uint32_t *route_packed_row = (uint32_t *)a[5].v.p;
	uint32_t *route_source_token = (uint32_t *)a[6].v.p;
	const uint32_t tile_m = a[7].v.u32 != 0u ? a[7].v.u32 : 16u;
	const uint32_t n_up = a[8].v.u32;
	uint32_t *tile_prefix_up = (uint32_t *)a[9].v.p;
	const uint32_t n_down = a[10].v.u32;
	uint32_t *tile_prefix_down = (uint32_t *)a[11].v.p;
	uint32_t *counts = (uint32_t *)calloc(experts, sizeof(uint32_t));
	uint32_t *cursor = (uint32_t *)calloc(experts, sizeof(uint32_t));
	uint32_t r, e, acc = 0u, tup = 0u, tdn = 0u;
	if ( counts == 0 || cursor == 0 )
	{
		free(counts); free(cursor);
		return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	}
	for ( r = 0u; r < routes; ++r )
		if ( route_expert[r] < experts )
			counts[route_expert[r]]++;
	for ( e = 0u; e < experts; ++e )
	{
		const uint32_t mt = (counts[e] + tile_m - 1u) / tile_m;
		group_row_offset[e] = acc;
		cursor[e] = acc;
		if ( tile_prefix_up != 0 ) tile_prefix_up[e] = tup;
		if ( tile_prefix_down != 0 ) tile_prefix_down[e] = tdn;
		acc += counts[e];
		tup += mt * n_up;
		tdn += mt * n_down;
	}
	group_row_offset[experts] = acc;
	if ( tile_prefix_up != 0 ) tile_prefix_up[experts] = tup;
	if ( tile_prefix_down != 0 ) tile_prefix_down[experts] = tdn;
	for ( r = 0u; r < routes; ++r )
	{
		const uint32_t ex = route_expert[r];
		const uint32_t packed = ex < experts ? cursor[ex]++ : 0u;
		route_packed_row[r] = packed;
		route_source_token[packed] = r / top_k;
	}
	free(counts); free(cursor);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuK3SplitFusedProj(const SparkGpuArg *a)
{
	const uint16_t *qkvb = (const uint16_t *)a[0].v.p;
	uint16_t *q = (uint16_t *)a[1].v.p;
	uint16_t *k = (uint16_t *)a[2].v.p;
	uint16_t *v = (uint16_t *)a[3].v.p;
	uint16_t *beta = (uint16_t *)a[4].v.p;
	uint16_t *rq = (uint16_t *)a[5].v.p;
	uint16_t *rk = (uint16_t *)a[6].v.p;
	uint16_t *rv = (uint16_t *)a[7].v.p;
	const uint32_t rows = a[8].v.u32;
	const uint32_t qk_dim = a[9].v.u32;
	const uint32_t v_dim = a[10].v.u32;
	const uint32_t heads = a[11].v.u32;
	const uint32_t fused_rows = a[12].v.u32;
	uint32_t r, i;
	for ( r = 0u; r < rows; ++r )
	{
		const uint16_t *src = qkvb + (uint64_t)r * fused_rows;
		for ( i = 0u; i < qk_dim; ++i )
		{
			q[(uint64_t)r * qk_dim + i] = src[i];
			if ( rq != 0 ) rq[(uint64_t)r * qk_dim + i] = src[i];
			k[(uint64_t)r * qk_dim + i] = src[qk_dim + i];
			if ( rk != 0 ) rk[(uint64_t)r * qk_dim + i] = src[qk_dim + i];
		}
		for ( i = 0u; i < v_dim; ++i )
		{
			v[(uint64_t)r * v_dim + i] = src[2u * qk_dim + i];
			if ( rv != 0 ) rv[(uint64_t)r * v_dim + i] = src[2u * qk_dim + i];
		}
		for ( i = 0u; i < heads; ++i )
			beta[(uint64_t)r * heads + i] = src[2u * qk_dim + v_dim + i];
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuK3KdaPrepFinish(const SparkGpuArg *a)
{
	uint16_t *query_bf16 = (uint16_t *)a[0].v.p;
	uint16_t *key_bf16 = (uint16_t *)a[1].v.p;
	const uint16_t *decay_logit_bf16 = (const uint16_t *)a[2].v.p;
	const float *channel_bias = (const float *)a[3].v.p;
	const float *head_log_scale = (const float *)a[4].v.p;
	const uint16_t *beta_logit_bf16 = (const uint16_t *)a[5].v.p;
	float *retention = (float *)a[6].v.p;
	float *write_gate = (float *)a[7].v.p;
	const uint32_t heads = a[8].v.u32;
	const float min_log_decay = a[9].v.f32;
	const float epsilon = a[10].v.f32;
	const uint32_t rows = a[11].v.u32;
	uint32_t r, h, i;
	for ( r = 0u; r < rows; ++r )
		for ( h = 0u; h < heads; ++h )
		{
			const uint64_t base = ((uint64_t)r * heads + h) * 128u;
			float qs = 0.0f, ks = 0.0f, qi, ki;
			const float hls = head_log_scale[h];
			for ( i = 0u; i < 128u; ++i )
			{
				const float qv = LmBf16ToFloat(query_bf16[base + i]);
				const float kv = LmBf16ToFloat(key_bf16[base + i]);
				qs += qv * qv;
				ks += kv * kv;
			}
			qi = 1.0f / sqrtf(qs + epsilon);
			ki = 1.0f / sqrtf(ks + epsilon);
			for ( i = 0u; i < 128u; ++i )
			{
				query_bf16[base + i] = LmFloatToBf16(LmBf16ToFloat(query_bf16[base + i]) * qi);
				key_bf16[base + i] = LmFloatToBf16(LmBf16ToFloat(key_bf16[base + i]) * ki);
				retention[base + i] = SparkMathBoundedDecay(
					LmBf16ToFloat(decay_logit_bf16[base + i]),
					channel_bias[(uint64_t)h * 128u + i], hls, min_log_decay);
			}
			write_gate[(uint64_t)r * heads + h] = SparkMathSigmoid(LmBf16ToFloat(beta_logit_bf16[(uint64_t)r * heads + h]));
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuK3KdaNormGate(const SparkGpuArg *a)
{
	uint16_t *out_bf16 = (uint16_t *)a[0].v.p;
	const uint16_t *gate_bf16 = (const uint16_t *)a[1].v.p;
	const float *norm_w = (const float *)a[2].v.p;
	const uint32_t heads = a[3].v.u32;
	const float eps = a[4].v.f32;
	const uint32_t rows = a[5].v.u32;
	uint32_t r, h, i;
	for ( r = 0u; r < rows; ++r )
		for ( h = 0u; h < heads; ++h )
		{
			const uint64_t base = ((uint64_t)r * heads + h) * 128u;
			float sum = 0.0f, sc;
			for ( i = 0u; i < 128u; ++i )
			{
				const float v = LmBf16ToFloat(out_bf16[base + i]);
				sum += v * v;
			}
			sc = 1.0f / sqrtf(sum / 128.0f + eps);
			for ( i = 0u; i < 128u; ++i )
			{
				const float n = LmBf16ToFloat(LmFloatToBf16(LmBf16ToFloat(out_bf16[base + i]) * sc * norm_w[i]));
				const float g = LmBf16ToFloat(gate_bf16[base + i]);
				out_bf16[base + i] = LmFloatToBf16(n * SparkMathSigmoid(g));
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuK3FoldL2Norm(const SparkGpuArg *a)
{
	uint16_t *q = (uint16_t *)a[0].v.p;
	uint16_t *k = (uint16_t *)a[1].v.p;
	const uint32_t heads = a[2].v.u32;
	const uint32_t rows = a[3].v.u32;
	const float eps = a[4].v.f32;
	uint32_t r, h, i;
	for ( r = 0u; r < rows; ++r )
		for ( h = 0u; h < heads; ++h )
		{
			const uint64_t base = ((uint64_t)r * heads + h) * 128u;
			float qs = 0.0f, ks = 0.0f, qi, ki;
			for ( i = 0u; i < 128u; ++i )
			{
				const float qv = LmBf16ToFloat(q[base + i]);
				const float kv = LmBf16ToFloat(k[base + i]);
				qs += qv * qv;
				ks += kv * kv;
			}
			qi = 1.0f / sqrtf(qs + eps);
			ki = 1.0f / sqrtf(ks + eps);
			for ( i = 0u; i < 128u; ++i )
			{
				q[base + i] = LmFloatToBf16(LmBf16ToFloat(q[base + i]) * qi);
				k[base + i] = LmFloatToBf16(LmBf16ToFloat(k[base + i]) * ki);
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuK3RmsNormSlice(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	const uint16_t *w_bf16 = (const uint16_t *)a[1].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[2].v.p;
	const uint32_t dim = a[3].v.u32;
	const uint32_t col_off = a[4].v.u32;
	const uint32_t slice_w = a[5].v.u32;
	const float eps = a[6].v.f32;
	uint32_t r, i;
	for ( r = 0u; r < gx; ++r )
	{
		const uint64_t base = (uint64_t)r * dim;
		float sum = 0.0f, sc;
		for ( i = 0u; i < dim; ++i )
		{
			const float v = LmBf16ToFloat(in_bf16[base + i]);
			sum += v * v;
		}
		sc = SparkMathRmsScale(sum, (float)dim, eps);
		for ( i = 0u; i < slice_w; ++i )
		{
			const uint32_t col = col_off + i;
			const float n = LmBf16ToFloat(LmFloatToBf16(LmBf16ToFloat(in_bf16[base + col]) * sc));
			out_bf16[(uint64_t)r * slice_w + i] = LmFloatToBf16(n * LmBf16ToFloat(w_bf16[col]));
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline void H1AttnResScoreExec(
	const uint16_t *bank, uint16_t *partial, const uint16_t *addend, const uint16_t *score_w,
	float *score_f32, uint32_t count, uint32_t sources, uint32_t rows, uint32_t hidden, uint32_t max_sources, float eps)
{
	uint32_t r, s, i;
	for ( r = 0u; r < count; ++r )
	{
		if ( addend != 0 )
			for ( i = 0u; i < hidden; ++i )
				partial[(uint64_t)r * hidden + i] = LmFloatToBf16(
					LmBf16ToFloat(partial[(uint64_t)r * hidden + i]) + LmBf16ToFloat(addend[(uint64_t)r * hidden + i]));
		for ( s = 0u; s < sources; ++s )
		{
			const uint16_t *src = (s + 1u == sources) ? (partial + (uint64_t)r * hidden) : (bank + ((uint64_t)s * rows + r) * hidden);
			float sq = 0.0f, inv, dot = 0.0f;
			for ( i = 0u; i < hidden; ++i )
			{
				const float v = LmBf16ToFloat(src[i]);
				sq += v * v;
			}
			inv = SparkMathRmsScale(sq, (float)hidden, eps);
			for ( i = 0u; i < hidden; ++i )
				dot += LmBf16ToFloat(LmFloatToBf16(LmBf16ToFloat(src[i]) * inv)) * LmBf16ToFloat(score_w[i]);
			score_f32[(uint64_t)r * max_sources + s] = dot;
		}
	}
}

static inline void H1AttnResMixExec(
	const uint16_t *bank, const uint16_t *partial, const float *score_f32, const uint16_t *norm_w,
	uint16_t *hidden_out, uint16_t *normed_out, uint32_t count, uint32_t sources, uint32_t rows, uint32_t hidden, uint32_t max_sources, float eps)
{
	uint32_t r, s, i;
	for ( r = 0u; r < count; ++r )
	{
		float w[16], mx = -INFINITY, sum = 0.0f, sq = 0.0f;
		for ( s = 0u; s < sources; ++s )
			mx = fmaxf(mx, score_f32[(uint64_t)r * max_sources + s]);
		for ( s = 0u; s < sources; ++s )
		{
			w[s] = expf(score_f32[(uint64_t)r * max_sources + s] - mx);
			sum += w[s];
		}
		for ( s = 0u; s < sources; ++s )
			w[s] /= sum;
		for ( i = 0u; i < hidden; ++i )
		{
			float acc = 0.0f, vf;
			uint16_t v;
			for ( s = 0u; s < sources; ++s )
			{
				const uint16_t *src = (s + 1u == sources) ? (partial + (uint64_t)r * hidden) : (bank + ((uint64_t)s * rows + r) * hidden);
				acc += w[s] * LmBf16ToFloat(src[i]);
			}
			v = LmFloatToBf16(acc);
			if ( hidden_out != 0 )
				hidden_out[(uint64_t)r * hidden + i] = v;
			vf = LmBf16ToFloat(v);
			sq += vf * vf;
		}
		if ( norm_w != 0 && normed_out != 0 )
		{
			const float sc = SparkMathRmsScale(sq, (float)hidden, eps);
			for ( i = 0u; i < hidden; ++i )
			{
				const float v = LmBf16ToFloat(hidden_out[(uint64_t)r * hidden + i]);
				normed_out[(uint64_t)r * hidden + i] = LmFloatToBf16(LmBf16ToFloat(LmFloatToBf16(v * sc)) * LmBf16ToFloat(norm_w[i]));
			}
		}
	}
}

static inline SparkGpuError H1EmuAttnRes(const char *name, uint32_t gx, const SparkGpuArg *a)
{
	if ( strcmp(name, "k3_attnres_score_add_256") == 0 )
	{
		H1AttnResScoreExec(
			(const uint16_t *)a[0].v.p, (uint16_t *)a[1].v.p, (const uint16_t *)a[2].v.p, (const uint16_t *)a[3].v.p,
			(float *)a[4].v.p, gx, a[5].v.u32, a[6].v.u32, a[7].v.u32, a[8].v.u32, a[9].v.f32);
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "k3_attnres_mix_norm_256") == 0 )
	{
		H1AttnResMixExec(
			(const uint16_t *)a[0].v.p, (const uint16_t *)a[1].v.p, (const float *)a[2].v.p, (const uint16_t *)a[3].v.p,
			(uint16_t *)a[4].v.p, (uint16_t *)a[5].v.p, gx, a[6].v.u32, a[7].v.u32, a[8].v.u32, a[9].v.u32, a[10].v.f32);
		return SPARK_GPU_SUCCESS;
	}
	{
		const uint32_t sources = a[7].v.u32;
		const uint32_t rows = a[8].v.u32;
		const uint32_t hidden = a[9].v.u32;
		const float eps = a[10].v.f32;
		float *scores = (float *)malloc((size_t)rows * 16u * sizeof(float));
		if ( scores == 0 )
			return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
		H1AttnResScoreExec(
			(const uint16_t *)a[0].v.p, (uint16_t *)a[1].v.p, (const uint16_t *)a[2].v.p, (const uint16_t *)a[3].v.p,
			scores, rows, sources, rows, hidden, 16u, eps);
		H1AttnResMixExec(
			(const uint16_t *)a[0].v.p, (const uint16_t *)a[1].v.p, scores, (const uint16_t *)a[4].v.p,
			(uint16_t *)a[5].v.p, (uint16_t *)a[6].v.p, rows, sources, rows, hidden, 16u, eps);
		free(scores);
		return SPARK_GPU_SUCCESS;
	}
}

static inline uint8_t *H1KvShardSlotAddr(const LmKvShardView *view, uint32_t seq, uint32_t pos, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	uint32_t page, phys, sip;
	if ( view == 0 || view->pages.pool == 0 || view->pages.page_table == 0 || seq >= view->pages.sequence_count )
		return 0;
	if ( view->shard.degree > 1u && SparkKvShardOwns(view->shard, pos) == 0u )
		return 0;
	page = pos / page_slots;
	if ( page >= view->pages.page_table_stride )
		return 0;
	phys = view->pages.page_table[(uint64_t)seq * view->pages.page_table_stride + page];
	if ( phys == LM_KV_PAGE_UNMAPPED || phys >= view->pages.pool_page_count )
		return 0;
	sip = view->shard.degree > 1u ? SparkKvShardSlotInPage(view->shard, page_slots, pos) : (pos % page_slots);
	return view->pages.pool + (uint64_t)phys * page_bytes + (uint64_t)sip * slot_bytes;
}

static inline SparkGpuError H1EmuKvStore(const SparkGpuArg *a)
{
	const LmKvShardView *view = (const LmKvShardView *)a[0].ext;
	const uint16_t *rows_bf16 = (const uint16_t *)a[1].v.p;
	const uint32_t *seq_of_row = (const uint32_t *)a[2].v.p;
	const uint32_t *pos_of_row = (const uint32_t *)a[3].v.p;
	const uint32_t row_count = a[4].v.u32;
	const uint32_t elements = a[5].v.u32;
	const uint32_t page_slots = a[6].v.u32;
	const uint32_t page_bytes = a[7].v.u32;
	const uint32_t slot_bytes = a[8].v.u32;
	uint32_t r;
	for ( r = 0u; r < row_count; ++r )
	{
		uint8_t *slot = H1KvShardSlotAddr(view, seq_of_row[r], pos_of_row[r], page_slots, page_bytes, slot_bytes);
		if ( slot != 0 )
			memcpy(slot, rows_bf16 + (uint64_t)r * elements, (size_t)elements * sizeof(uint16_t));
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuAttnDecode(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *query_bf16 = (const uint16_t *)a[0].v.p;
	const LmKvShardView *view = (const LmKvShardView *)a[1].ext;
	const uint32_t *seq_of_row = (const uint32_t *)a[2].v.p;
	const uint32_t *ctx_len = (const uint32_t *)a[3].v.p;
	const uint32_t *sel_pos = (const uint32_t *)a[4].v.p;
	const uint32_t sel_cnt = a[5].v.u32;
	const uint32_t heads = a[6].v.u32;
	const float qk_scale = a[7].v.f32;
	uint16_t *output_bf16 = (uint16_t *)a[8].v.p;
	const uint32_t *row_pos = (const uint32_t *)a[9].v.p;
	const uint32_t *fork_pos = (const uint32_t *)a[10].v.p;
	const uint32_t *slot_off = (const uint32_t *)a[11].v.p;
	const uint32_t page_slots = a[12].v.u32;
	const uint32_t page_bytes = a[13].v.u32;
	const uint32_t slot_bytes = a[14].v.u32;
	const uint32_t total_dim = 576u;
	const uint32_t latent_dim = 512u;
	uint32_t r, h, step, i;
	for ( r = 0u; r < gx; ++r )
	{
		const uint32_t seq = seq_of_row[r];
		const uint32_t positions = sel_pos != 0 ? sel_cnt : ctx_len[seq];
		const uint32_t maxp = row_pos != 0 ? row_pos[r] : 0xFFFFFFFFu;
		const uint32_t fk = fork_pos != 0 ? fork_pos[r] : 0xFFFFFFFFu;
		const uint32_t soff = slot_off != 0 ? slot_off[r] : 0u;
		for ( h = 0u; h < heads; ++h )
		{
			const uint16_t *qrow = query_bf16 + ((uint64_t)r * heads + h) * total_dim;
			uint16_t *orow = output_bf16 + ((uint64_t)r * heads + h) * latent_dim;
			float acc[512];
			float rmax = -INFINITY, rsum = 0.0f, denom;
			memset(acc, 0, sizeof(acc));
			for ( step = 0u; step < positions; ++step )
			{
				uint32_t pos = sel_pos != 0 ? sel_pos[(uint64_t)r * sel_cnt + step] : step;
				const uint16_t *krow;
				float dot = 0.0f, prev, sc, pr, vw;
				if ( row_pos != 0 && pos > maxp )
					continue;
				if ( pos >= fk )
					pos += soff;
				krow = (const uint16_t *)H1KvShardSlotAddr(view, seq, pos, page_slots, page_bytes, slot_bytes);
				if ( krow == 0 )
					continue;
				for ( i = 0u; i < total_dim; ++i )
					dot += LmBf16ToFloat(qrow[i]) * LmBf16ToFloat(krow[i]);
				dot *= qk_scale;
				prev = rmax;
				rmax = fmaxf(rmax, dot);
				sc = prev == -INFINITY ? 0.0f : expf(prev - rmax);
				pr = expf(dot - rmax);
				rsum = rsum * sc + pr;
				vw = LmBf16ToFloat(LmFloatToBf16(pr));
				for ( i = 0u; i < latent_dim; ++i )
					acc[i] = acc[i] * sc + vw * LmBf16ToFloat(krow[i]);
			}
			denom = fmaxf(rsum, 1.0e-20f);
			for ( i = 0u; i < latent_dim; ++i )
				orow[i] = LmFloatToBf16(acc[i] / denom);
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuProjHead(const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	const uint16_t *w_bf16 = (const uint16_t *)a[1].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[2].v.p;
	const uint32_t heads = a[3].v.u32;
	const uint32_t rows = a[4].v.u32;
	const uint32_t in_dim = a[5].v.u32;
	const uint32_t out_dim = a[6].v.u32;
	const uint32_t in_hd = a[7].v.u32;
	const uint32_t in_off = a[8].v.u32;
	const uint32_t out_hs = a[9].v.u32;
	uint32_t r, h, o, k;
	for ( r = 0u; r < rows; ++r )
		for ( h = 0u; h < heads; ++h )
		{
			const uint16_t *ap = in_bf16 + ((uint64_t)r * heads + h) * in_hd + in_off;
			uint16_t *op = out_bf16 + ((uint64_t)r * heads + h) * out_hs;
			for ( o = 0u; o < out_dim; ++o )
			{
				const uint16_t *wp = w_bf16 + ((uint64_t)h * out_dim + o) * in_dim;
				float acc = 0.0f;
				for ( k = 0u; k < in_dim; ++k )
					acc += LmBf16ToFloat(ap[k]) * LmBf16ToFloat(wp[k]);
				op[o] = LmFloatToBf16(acc);
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline void H1FillRecordedOutput(
	uint16_t *out_bf16, float *out_f32, uint16_t *acc_bf16,
	uint32_t rows, uint32_t out_dim, uint32_t out_stride, uint32_t col_off, float value)
{
	uint32_t r, e;
	const uint32_t stride = out_stride != 0u ? out_stride : out_dim;
	for ( r = 0u; r < rows; ++r )
		for ( e = 0u; e < out_dim; ++e )
		{
			const uint64_t idx = (uint64_t)r * stride + col_off + e;
			if ( out_f32 != 0 )
			{
				out_f32[idx] = value;
				continue;
			}
			if ( acc_bf16 != 0 )
			{
				acc_bf16[idx] = LmFloatToBf16(LmBf16ToFloat(acc_bf16[idx]) + value);
				if ( acc_bf16 == out_bf16 )
					continue;
			}
			if ( out_bf16 != 0 )
				out_bf16[idx] = LmFloatToBf16(value);
		}
}

static inline SparkGpuError H1EmuSkinnyRecord(const char *name, const SparkGpuArg *a)
{
	LmRecordedGemm rec;
	uint16_t *out_bf16;
	float *out_f32;
	uint32_t rows, in_dim, out_dim, out_stride, col_off;
	float value;
	memset(&rec, 0, sizeof(rec));
	if ( strncmp(name, "std_linear_skinny_multi_", 24u) == 0 )
	{
		const uint8_t *desc = (const uint8_t *)a[0].ext;
		uint32_t count = 0u, p;
		memcpy(&count, desc + 208u, 4u);
		for ( p = 0u; p < count; ++p )
		{
			uint64_t wp = 0u, obp = 0u, ofp = 0u;
			memcpy(&wp, desc + p * 8u, 8u); memcpy(&obp, desc + 32u + p * 8u, 8u); memcpy(&ofp, desc + 64u + p * 8u, 8u);
			memcpy(&out_dim, desc + 128u + p * 4u, 4u); memcpy(&out_stride, desc + 144u + p * 4u, 4u); memcpy(&col_off, desc + 160u + p * 4u, 4u);
			memset(&rec, 0, sizeof(rec));
			rec.weight = (const void *)(uintptr_t)wp; rec.activation = a[1].v.p;
			out_bf16 = (uint16_t *)(uintptr_t)obp; out_f32 = (float *)(uintptr_t)ofp;
			rec.output = out_f32 != 0 ? (const void *)out_f32 : (const void *)out_bf16;
			rec.activation_scale = LmScaleTensorNone(); rec.weight_scale = LmScaleTensorNone();
			rec.input_dimension = a[7].v.u32; rec.output_dimension = out_dim; rec.packed_rows = a[6].v.u32;
			rec.activation_stored_bits = 16u; rec.weight_stored_bits = 16u;
			strncpy(rec.kernel_name, name, sizeof(rec.kernel_name) - 1u);
			LmHostGemmPush(rec);
			H1FillRecordedOutput(out_bf16, out_f32, (uint16_t *)0, a[6].v.u32, out_dim, out_stride, col_off, 0.125f * (float)lm_recorded_gemm_count);
		}
		return SPARK_GPU_SUCCESS;
	}
	if ( strncmp(name, "std_linear_skinny_split_bf16_", 29u) == 0 )
	{
		rec.weight = a[0].v.p;
		rec.activation = a[1].v.p;
		out_bf16 = (uint16_t *)a[2].v.p;
		out_f32 = (float *)a[3].v.p;
		rows = a[8].v.u32;
		in_dim = a[9].v.u32;
		out_dim = a[10].v.u32;
		out_stride = a[11].v.u32;
		col_off = a[12].v.u32;
	}
	else
	{
		rec.weight = a[0].v.p;
		rec.activation = a[1].v.p;
		out_bf16 = (uint16_t *)a[2].v.p;
		out_f32 = (float *)a[3].v.p;
		rows = a[10].v.u32;
		in_dim = a[11].v.u32;
		out_dim = a[12].v.u32;
		out_stride = a[13].v.u32;
		col_off = a[14].v.u32;
	}
	rec.output = out_f32 != 0 ? (const void *)out_f32 : (const void *)out_bf16;
	rec.activation_scale = LmScaleTensorNone();
	rec.weight_scale = LmScaleTensorNone();
	rec.input_dimension = in_dim;
	rec.output_dimension = out_dim;
	rec.packed_rows = rows;
	rec.activation_stored_bits = 16u;
	rec.weight_stored_bits = 16u;
	strncpy(rec.kernel_name, name, sizeof(rec.kernel_name) - 1u);
	LmHostGemmPush(rec);
	value = 0.125f * (float)lm_recorded_gemm_count;
	H1FillRecordedOutput(out_bf16, out_f32, (uint16_t *)0, rows, out_dim, out_stride, col_off, value);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuK3SharedW1SituRecord(const char *name, const SparkGpuArg *a)
{
	LmRecordedGemm rec;
	uint16_t *out_bf16 = (uint16_t *)a[2].v.p;
	const uint32_t rows = a[3].v.u32;
	const uint32_t hidden = a[4].v.u32;
	const uint32_t channels = a[5].v.u32;
	float value;
	memset(&rec, 0, sizeof(rec));
	rec.weight = a[0].v.p;
	rec.activation = a[1].v.p;
	rec.output = out_bf16;
	rec.activation_scale = LmScaleTensorNone();
	rec.weight_scale = LmScaleTensorNone();
	rec.input_dimension = hidden;
	rec.output_dimension = channels * 2u;
	rec.packed_rows = rows;
	rec.activation_stored_bits = 16u;
	rec.weight_stored_bits = 16u;
	strncpy(rec.kernel_name, name, sizeof(rec.kernel_name) - 1u);
	LmHostGemmPush(rec);
	value = 0.125f * (float)lm_recorded_gemm_count;
	H1FillRecordedOutput(out_bf16, (float *)0, (uint16_t *)0, rows, channels, channels, 0u, value);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H1EmuK3KdaNormGateOutRecord(const char *name, const SparkGpuArg *a)
{
	LmRecordedGemm rec;
	uint16_t *dst = (uint16_t *)a[4].v.p;
	const uint32_t rows = a[5].v.u32;
	const uint32_t hidden = a[6].v.u32;
	float value;
	memset(&rec, 0, sizeof(rec));
	rec.activation = a[0].v.p;
	rec.weight = a[3].v.p;
	rec.output = dst;
	rec.activation_scale = LmScaleTensorNone();
	rec.weight_scale = LmScaleTensorNone();
	rec.input_dimension = 6u * 128u;
	rec.output_dimension = hidden;
	rec.packed_rows = rows;
	rec.activation_stored_bits = 16u;
	rec.weight_stored_bits = 16u;
	strncpy(rec.kernel_name, name, sizeof(rec.kernel_name) - 1u);
	LmHostGemmPush(rec);
	value = 0.125f * (float)lm_recorded_gemm_count;
	H1FillRecordedOutput(dst, (float *)0, (uint16_t *)0, rows, hidden, hidden, 0u, value);
	return SPARK_GPU_SUCCESS;
}

static inline uint32_t H1FormatBits(LmWeightFormat fmt)
{
	switch ( fmt )
	{
		case LM_FMT_FP8:
		case LM_FMT_MXFP8:
			return 8u;
		case LM_FMT_NVFP4:
		case LM_FMT_MXFP4:
			return 4u;
		default:
			return 16u;
	}
}

static inline int32_t H1RecordGemmLaunchAsymmetricC(
	LmWeightFormat fmt_a, LmWeightFormat fmt_b, uint32_t tile_n, uint32_t tile_k,
	uint32_t stages, uint32_t indirect_a, uint32_t activation_codec, uint32_t interleaved_b,
	LmGemmArguments *args, const void *activation_bytes, const void *weight_bytes,
	uint32_t packed_rows, uint32_t tokens, uint32_t top_k, uint32_t group_count,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors,
	uint32_t grouped, SparkGpuStream stream)
{
	LmRecordedGemm rec;
	float value;
	(void)tile_n; (void)stages; (void)activation_codec; (void)top_k; (void)group_count; (void)multiprocessors; (void)stream;
	if ( indirect_a != 0u )
	{
		if ( args == 0 || args->source_row_map == 0 || args->source_row_count != tokens )
			return LM_LAUNCH_ERR_SHAPE;
		args->activation_bytes = activation_bytes;
	}
	memset(&rec, 0, sizeof(rec));
	rec.activation = activation_bytes;
	rec.weight = weight_bytes;
	rec.output = args->output_f32 != 0 ? args->output_f32 : args->output_bf16;
	rec.activation_scale = args->scale_a;
	rec.weight_scale = args->scale_b;
	rec.input_dimension = input_dimension;
	rec.output_dimension = output_dimension;
	rec.packed_rows = packed_rows;
	rec.activation_stored_bits = H1FormatBits(fmt_a);
	rec.weight_stored_bits = H1FormatBits(fmt_b);
	rec.tile_k = tile_k;
	rec.grouped = grouped != 0u ? 1u : 0u;
	rec.indirect = args->source_row_map != 0 ? 1u : 0u;
	rec.interleaved = interleaved_b != 0u ? 1u : 0u;
	LmHostGemmPush(rec);
	value = 0.125f * (float)lm_recorded_gemm_count;
	H1FillRecordedOutput(
		(uint16_t *)args->output_bf16, (float *)args->output_f32, (uint16_t *)args->accumulate_bf16,
		packed_rows, output_dimension, args->output_row_stride, args->output_column_offset, value);
	return LM_LAUNCH_OK;
}

static inline int32_t H1RecordGemmWeightOnlyLaunchModeC(
	LmWeightFormat fmt, uint32_t tile_n, uint32_t stages, uint32_t indirect_a, uint32_t act_codec,
	LmGemmArguments *args, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k,
	uint32_t g, uint32_t k, uint32_t n, uint32_t sms, uint32_t grouped, SparkGpuStream s)
{
	return H1RecordGemmLaunchAsymmetricC(
		LM_FMT_BF16, fmt, tile_n, 64u, stages, indirect_a, act_codec, 0u,
		args, act, w, pr, tok, top_k, g, k, n, sms, grouped, s);
}

static inline int H1LaunchHook(
	const char *name, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t bx, uint32_t by, uint32_t bz, size_t shared_bytes,
	const SparkGpuArg *args, uint32_t arg_count, SparkGpuError *out_err)
{
	(void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)shared_bytes;
	if ( strcmp(name, "lm_clamped_up_gate_pdl") == 0 ) { *out_err = H1EmuClampedUpGate(gx, args); return 1; }
	if ( strcmp(name, "lm_situ_mul_pdl") == 0 ) { *out_err = H1EmuSituMul(gx, args); return 1; }
	if ( strcmp(name, "lm_output_gate_pdl_exact_bf16x8") == 0 ) { *out_err = H1EmuOutputGate(gx, args); return 1; }
	if ( strcmp(name, "lm_moe_finalize_pdl") == 0 ) { *out_err = H1EmuMoeFinalize(args); return 1; }
	if ( strcmp(name, "lm_rms_norm_sigmoid_gate_f32_pdl") == 0 ) { *out_err = H1EmuRmsNormSigmoidGateF32(args); return 1; }
	if ( strcmp(name, "lm_copy_rows_strided_pdl_bf16x8") == 0 ) { *out_err = H1EmuCopyRowsStrided(args); return 1; }
	if ( (strncmp(name, "causal_conv_", 12u) == 0 || strncmp(name, "sh_causal_conv_", 15u) == 0) && arg_count >= 11u )
	{ *out_err = H1EmuCausalConv(name, args); return 1; }
	if ( strcmp(name, "sh_delta_rule_column_128") == 0 || strcmp(name, "delta_rule_decode1_256_128_128_4_pdl") == 0 || strncmp(name, "sh_delta_rule_chunk_", 20u) == 0 )
	{ *out_err = H1EmuDeltaRule(name, args); return 1; }
	if ( strcmp(name, "head_candidate_256_1024_pdl_bf16") == 0 ) { *out_err = H1EmuHeadCandidate(gx, args); return 1; }
	if ( strcmp(name, "head_commit_argmax_pdl_f32") == 0 ) { *out_err = H1EmuHeadCommit(args); return 1; }
	if ( strcmp(name, "route_topk_select_256") == 0 ) { *out_err = H1EmuRouteTopk(gx, args); return 1; }
	if ( strcmp(name, "route_build_generic_256") == 0 ) { *out_err = H1EmuRouteBuildGeneric(args); return 1; }
	if ( strcmp(name, "k3_split_fused_proj_256") == 0 ) { *out_err = H1EmuK3SplitFusedProj(args); return 1; }
	if ( strcmp(name, "k3_kda_prep_finish_128") == 0 ) { *out_err = H1EmuK3KdaPrepFinish(args); return 1; }
	if ( strcmp(name, "k3_kda_norm_gate_128") == 0 ) { *out_err = H1EmuK3KdaNormGate(args); return 1; }
	if ( strcmp(name, "k3_fold_l2_norm_128") == 0 ) { *out_err = H1EmuK3FoldL2Norm(args); return 1; }
	if ( strcmp(name, "k3_rms_norm_slice_256") == 0 ) { *out_err = H1EmuK3RmsNormSlice(gx, args); return 1; }
	if ( strcmp(name, "k3_attnres_score_add_256") == 0 || strcmp(name, "k3_attnres_mix_norm_256") == 0 || strcmp(name, "k3_partial_add_attnres_norm_256") == 0 )
	{ *out_err = H1EmuAttnRes(name, gx, args); return 1; }
	if ( strcmp(name, "k3_l2_load_256") == 0 ) { *out_err = SPARK_GPU_SUCCESS; return 1; }
	if ( strcmp(name, "sh_kv_shard_store_256") == 0 ) { *out_err = H1EmuKvStore(args); return 1; }
	if ( strcmp(name, "sh_attn_decode_256") == 0 ) { *out_err = H1EmuAttnDecode(gx, args); return 1; }
	if ( strcmp(name, "std_proj_head_gemv_128") == 0 || strcmp(name, "std_proj_head_mma_128") == 0 )
	{ *out_err = H1EmuProjHead(args); return 1; }
	if ( LmHostGemmIsRecordOnly() != 0 )
	{
		if ( strncmp(name, "std_linear_skinny_dense_bf16", 28u) == 0 || strncmp(name, "std_linear_skinny_split_bf16_", 29u) == 0 || strncmp(name, "std_linear_skinny_multi_", 24u) == 0 )
		{ *out_err = H1EmuSkinnyRecord(name, args); return 1; }
		if ( strncmp(name, "k3_shared_w1_situ_skinny_", 25u) == 0 )
		{ *out_err = H1EmuK3SharedW1SituRecord(name, args); return 1; }
		if ( strncmp(name, "k3_kda_norm_gate_out_", 21u) == 0 )
		{ *out_err = H1EmuK3KdaNormGateOutRecord(name, args); return 1; }
	}
	return 0;
}

static inline void H1EmuInit(void)
{
	LmHostSetLaunchHook(H1LaunchHook);
}

#endif
