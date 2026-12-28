#pragma once

#include "inference/kernels/attn_split.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/norm.h"
#include <math.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

#define LM_LATENT_ATTN_SPLIT_MAX_PARTITIONS 16u
#define LM_LATENT_ATTN_SPLIT_CTAS_PER_SM 4u
#define LM_LATENT_ATTN_SPLIT_BLOCK_FLOATS(l) ((l) + 2u)
#define LM_LATENT_ATTN_SPLIT_GROUP 16u
#define LM_LATENT_ATTN_SPLIT_VALUES(width, threads) (((width) + (threads) - 1u) / (threads))
#define LM_LATENT_HEADS_WARPS 8u
#define LM_LATENT_HEADS_THREADS (LM_LATENT_HEADS_WARPS * 32u)
#define LM_LATENT_HEADS_UNROLL 2u

typedef enum LmRopePairing
{
	LM_ROPE_HALF_SPLIT = 0,
	LM_ROPE_INTERLEAVED = 1
} LmRopePairing;

typedef enum LmRopeRounding
{
	LM_ROPE_FP32 = 0,
	LM_ROPE_ROUNDED_TERMS = 1,
	LM_ROPE_BF16_TRIG = 2
} LmRopeRounding;

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"

typedef struct LmRopeLaunchReq
{
	LmRopePairing pairing;
	LmRopeRounding rounding;
	uint16_t *rows_bf16;
	const uint32_t *positions;
	const float *inv_freq_table;
	uint32_t use_table, rows, row_stride, rope_offset, rope_dim;
	float theta;
} LmRopeLaunchReq;

static inline uint32_t LmRopeShapeInvalid(const LmRopeLaunchReq *r)
{
	if (r->rope_dim == 0u || (r->rope_dim & 1u) != 0u) {
		return 1u;
	}
	if (r->rope_offset > r->row_stride || r->rope_dim > r->row_stride - r->rope_offset) {
		return 1u;
	}
	if (r->use_table != 0u) {
		return r->inv_freq_table == 0 ? 1u : 0u;
	}
	return !(isfinite(r->theta) && r->theta > 0.0f) ? 1u : 0u;
}

static inline SparkGpuError LmRopeLaunch(const LmRopeLaunchReq *r, SparkGpuStream stream)
{
	uint32_t flags;
	float log2_theta;
	float neg2_over_dim;
	if (r->rows == 0u) {
		return SPARK_GPU_SUCCESS;
	}
	if (LmRopeShapeInvalid(r) != 0u) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	flags = (r->pairing == LM_ROPE_INTERLEAVED ? 1u : 0u) |
		(r->use_table != 0u ? 2u : 0u) | ((uint32_t)r->rounding << 2u);
	log2_theta = r->use_table != 0u ? 0.0f : log2f(r->theta);
	neg2_over_dim = -2.0f / (float)r->rope_dim;
	return AttnSharedSkl2_sh_attn_rope_row_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->rows_bf16, r->positions, r->row_stride, r->rope_offset,
		r->rope_dim, log2_theta, neg2_over_dim, r->inv_freq_table, flags);
}

#define LmRopeLaunchC(pair, utab, rnd, rbf, pos, rws, rstr, roff, rdim, th, tab, sm) \
	LmRopeLaunch(&(const LmRopeLaunchReq){ \
		(pair), (rnd), (rbf), (pos), (tab), (utab), (rws), (rstr), (roff), (rdim), (th) }, (sm))

typedef struct LmAttnDecodeReq
{
	const uint16_t *query_bf16;
	uint16_t *output_bf16;
	LmKvView cache;
	const uint32_t *sequence_of_row, *context_length, *selected_positions;
	const uint32_t *row_position, *fork_positions, *slot_offsets;
	uint32_t page_slots, page_bytes, slot_bytes, selected_count, heads, rows;
	float qk_scale;
} LmAttnDecodeReq;

typedef struct LmKvSingleView
{
	LmKvView pages;
	uint32_t degree, rank, grain;
} LmKvSingleView;

static inline SparkGpuError LmAttnDecodeLaunch(const LmAttnDecodeReq *r, SparkGpuStream stream)
{
	LmKvSingleView single = { r->cache, 1u, 0u, 1u };
	return AttnSharedSkl2_sh_attn_decode_256(
		r->rows, r->heads, 1u, 0u, 1u, stream,
		r->query_bf16, &single, r->sequence_of_row, r->context_length,
		r->selected_positions, r->selected_count, r->heads, r->qk_scale,
		r->output_bf16, r->row_position, r->fork_positions, r->slot_offsets,
		r->page_slots, r->page_bytes, r->slot_bytes);
}

#define LmAttentionDecodeLaunchC(ps, pb, sb, q, kv, seq, ctx, spos, scnt, h, sc, out, rws, rpos, fp, so, sm) \
	LmAttnDecodeLaunch(&(const LmAttnDecodeReq){ \
		(q), (out), (kv), (seq), (ctx), (spos), (rpos), (fp), (so), \
		(ps), (pb), (sb), (scnt), (h), (rws), (sc) }, (sm))

#endif
