#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_INDEXER_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_INDEXER_H

#include <stdint.h>

#include "inference/runner/device_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_INDEXER_NONE 0xffffffffu
#define SPARK_INDEXER_MAX_TOPK 2048u
#define SPARK_INDEXER_MAX_RATIO 16u
#define SPARK_INDEXER_MAX_HEADS 128u
#define SPARK_INDEXER_MAX_HEAD_DIM 256u
#define SPARK_INDEXER_SCORE_ALIGN 256u

typedef enum SparkIndexerNorm
{
	SPARK_INDEXER_NORM_NONE = 0,
	SPARK_INDEXER_NORM_RMS = 1,
	SPARK_INDEXER_NORM_LAYER = 2
} SparkIndexerNorm;

typedef struct SparkIndexerShape
{
	uint32_t heads;
	uint32_t head_dimension;
	uint32_t key_norm;
	float key_norm_epsilon;
	float score_scale;
	uint32_t topk;
	uint32_t key_ratio;
	uint32_t query_stride;
	uint32_t weight_stride;
	uint32_t key_stride;
	float weight_scale;
	uint32_t gate_stride;
	uint32_t weight_f32;
	uint32_t weight_shared;
	uint32_t heads_in_order;
	uint32_t round_bf16;
} SparkIndexerShape;

static inline SparkIndexerShape SparkIndexerDenseShape(
	uint32_t heads, uint32_t dim, uint32_t topk, uint32_t ratio, float eps)
{
	return (SparkIndexerShape){
		.heads = heads, .head_dimension = dim, .key_norm = SPARK_INDEXER_NORM_NONE,
		.key_norm_epsilon = eps, .score_scale = 1.0f, .topk = topk, .key_ratio = ratio,
		.query_stride = heads * dim, .weight_stride = heads, .key_stride = dim,
		.heads_in_order = 1u, .round_bf16 = 1u
	};
}

typedef struct SparkIndexerCache
{
	SparkTensor pool;
	SparkTensor page_table;
	uint32_t page_slots;
	uint32_t pages_per_sequence;
	uint32_t pool_pages;
	uint32_t sequences;
	uint32_t slot_pitch;
	uint32_t page_pitch;
} SparkIndexerCache;

uint64_t SparkIndexerCacheBytes(const SparkIndexerShape *shape, uint32_t pool_pages, uint32_t page_slots);
uint32_t SparkIndexerScoreStride(uint32_t positions);
uint64_t SparkIndexerScoreBytes(uint32_t rows, uint32_t score_stride);
uint64_t SparkIndexerSelectedBytes(uint32_t rows, uint32_t topk);
uint32_t SparkIndexerVisibleKeys(const SparkIndexerShape *shape, uint32_t position);
uint32_t SparkIndexerExpandWidth(const SparkIndexerShape *shape);
uint32_t SparkIndexerSlotPitch(const SparkIndexerShape *shape, uint32_t gated);
uint64_t SparkIndexerPoolWindowBytes(const SparkIndexerShape *shape);
uint32_t SparkIndexerBlockStride(uint32_t score_stride, uint32_t block_size);

#define SparkIndexerAttentionScratchBytes(r, h, vd, tk) SparkOpsAttentionGatherScratchBytes(r, h, vd, tk)
#define SparkIndexerAttentionExtraScratchBytes(r, h, p, w, tk) SparkOpsExtraGatherBytes(r, h, p, w, tk)
#define SPARK_IX(o, q, id, ...) \
	SparkIndexerDispatch(o, q, id, &(const SparkOpsCall){__VA_ARGS__})

#define SparkIndexerStoreKeys(o, q, ca, k, nw, nb, rp, sr, rpos, spos, sh, r) \
	SPARK_IX(o, q, 4u, .ish = sh, .ica = ca, .irope = rp, .opt = {0, nw, nb}, .t = {k, sr, rpos, spos}, .u = {r, 0u})
#define SparkIndexerStoreGatedKeys(o, q, ca, k, g, nw, nb, rp, sr, rpos, spos, sh, r) \
	SPARK_IX(o, q, 4u, .ish = sh, .ica = ca, .irope = rp, .opt = {0, nw, nb}, .t = {k, sr, rpos, spos, g}, .u = {r, 1u})
#define SparkIndexerScore(o, q, ca, qr, hw, sr, rpos, sc, sh, r, ss) \
	SPARK_IX(o, q, 5u, .ish = sh, .ica = ca, .t = {qr, hw, sr, rpos, sc}, .u = {r, ss})
#define SparkIndexerTopk(o, q, sc, sel, r, ss, tk) \
	SPARK_IX(o, q, 6u, .t = {sc, sel}, .u = {r, ss, tk})
#define SparkIndexerSelect(o, q, ca, qr, hw, sr, rpos, sc, sel, sh, r, ss) \
	SPARK_IX(o, q, 7u, .ish = sh, .ica = ca, .t = {qr, hw, sr, rpos, sc, sel}, .u = {r, ss})
#define SparkIndexerAttention(o, q, pgd, qr, g, sk, sel, tk, kr, pt, out, pv) \
	SPARK_IX(o, q, 8u, .p = (const SparkAttentionParams *)(pv), .pg = pgd, .opt = {sk}, \
		.t = {qr, g, sel, pt, out}, .u = {tk, kr})
#define SparkIndexerScorePooledNorm(o, q, ca, qr, hw, ap, nm, sr, rpos, sc, sh, r, ss) \
	SPARK_IX(o, q, 9u, .ish = sh, .ica = ca, .pnorm = nm, .t = {qr, hw, ap, sr, rpos, sc}, .u = {r, ss, 0u})
#define SparkIndexerScorePooled(o, q, ca, qr, hw, ap, sr, rpos, sc, sh, r, ss) \
	SPARK_IX(o, q, 9u, .ish = sh, .ica = ca, .t = {qr, hw, ap, sr, rpos, sc}, .u = {r, ss, 1u})
#define SparkIndexerExpandPools(o, q, sp, rpos, sel, sh, r, w) \
	SPARK_IX(o, q, 10u, .ish = sh, .t = {sp, rpos, sel}, .u = {r, w})
#define SparkIndexerAttentionExtra(o, q, pgd, ex, qr, sk, sel, tk, pt, out, pv, hp) \
	SPARK_IX(o, q, 11u, .p = (const SparkAttentionParams *)(pv), .pg = pgd, .pg2 = ex, \
		.opt = {sk}, .host = {hp}, .t = {qr, sel, pt, out}, .u = {tk})
#define SparkIndexerPoolKeys(o, q, wn, sq, k, pl, sh, r) \
	SPARK_IX(o, q, 12u, .ish = sh, .seq = sq, .t = {wn, k, pl}, .u = {r})
#define SparkIndexerCandidateBlocks(o, q, sc, rpos, bk, cd, sh, r, ss, bs, bstr, cb) \
	SPARK_IX(o, q, 13u, .ish = sh, .t = {sc, rpos, bk, cd}, .u = {r, ss, bs, bstr, cb})
#define SparkIndexerApplyCandidates(o, q, sc, rpos, cd, sh, r, ss, bs, cb) \
	SPARK_IX(o, q, 14u, .ish = sh, .t = {sc, rpos, cd}, .u = {r, ss, bs, cb})

#ifdef __cplusplus
}
#endif

#endif
