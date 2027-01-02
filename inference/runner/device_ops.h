#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_H

#include <stdint.h>

#include "sparkpipe/spark_device.h"
#include "inference/kernels/metal/kernel_params.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_OPS_GEMV_MAX_ROWS 2u
#define SPARK_OPS_GEMV_PASS_ROWS 8u
#define SPARK_OPS_FP8_GEMV_ROWS 16u
#define SPARK_OPS_DECODE_MAX_ROWS 64u
#define SPARK_OPS_SPLIT_TARGET_GROUPS 512u
#define SPARK_OPS_PARTIAL_BYTES \
	(8ULL * SPARK_OPS_DECODE_MAX_ROWS * SPARK_OPS_SPLIT_TARGET_GROUPS * SPARK_GEMM_ROWS_OUTPUTS)
#define SPARK_OPS_ATTENTION_HEAD_DIM 256u
#define SPARK_OPS_ATTENTION_WIDE_HEAD_DIM 512u
#define SPARK_OPS_ATTENTION_NARROW_HEAD_DIM 128u
#define SPARK_OPS_ATTENTION_TINY_HEAD_DIM 64u
#define SPARK_OPS_ATTENTION_SPLIT_KEY_DIM 192u
#define SPARK_OPS_ATTENTION_SPLIT_VALUE_DIM 128u
#define SPARK_OPS_ATTENTION_LATENT_VALUE_DIM 512u
#define SPARK_OPS_ATTENTION_LATENT_ROPE_DIM 64u
#define SPARK_OPS_ATTENTION_LATENT_KEY_DIM (SPARK_OPS_ATTENTION_LATENT_VALUE_DIM + SPARK_OPS_ATTENTION_LATENT_ROPE_DIM)
#define SPARK_OPS_DELTA_KEY_DIM 128u
#define SPARK_OPS_MAX_LANES 16u

typedef enum SparkOpsKernel
{
	SPARK_OPS_GATHER = 0, SPARK_OPS_RMSNORM_RESIDUAL, SPARK_OPS_RMSNORM_GATE, SPARK_OPS_HEAD_RMSNORM_ROPE,
	SPARK_OPS_GEMV_R1, SPARK_OPS_GEMV_R2, SPARK_OPS_GEMV_R4, SPARK_OPS_GEMV_R8,
	SPARK_OPS_GEMV_F32_R1, SPARK_OPS_GEMV_F32_R2, SPARK_OPS_GEMV_F32_R4, SPARK_OPS_GEMV_F32_R8,
	SPARK_OPS_GEMV_FP8_R1, SPARK_OPS_GEMV_FP8_R2, SPARK_OPS_GEMV_FP8_R4, SPARK_OPS_GEMV_FP8_R8,
	SPARK_OPS_DEQUANT_FP8, SPARK_OPS_GEMM, SPARK_OPS_GEMM_F32, SPARK_OPS_GEMM_ROWS16, SPARK_OPS_GEMM_ROWS32,
	SPARK_OPS_GEMM_REDUCE, SPARK_OPS_CAUSAL_CONV, SPARK_OPS_DELTA_PREPARE, SPARK_OPS_DELTA_RULE, SPARK_OPS_KV_STORE,
	SPARK_OPS_ATTENTION_DECODE, SPARK_OPS_ATTENTION_DECODE_WIDE, SPARK_OPS_ATTENTION_DECODE_NARROW,
	SPARK_OPS_ATTENTION_DECODE_SPLIT, SPARK_OPS_ATTENTION_DECODE_LATENT, SPARK_OPS_ATTENTION_DECODE_TINY,
	SPARK_OPS_ATTENTION_DECODE_MID,
	SPARK_OPS_ATTENTION_PREFILL, SPARK_OPS_ATTENTION_PREFILL_WIDE, SPARK_OPS_ATTENTION_PREFILL_NARROW,
	SPARK_OPS_ATTENTION_PREFILL_SPLIT, SPARK_OPS_ATTENTION_PREFILL_LATENT, SPARK_OPS_ATTENTION_PREFILL_TINY,
	SPARK_OPS_ATTENTION_PREFILL_MID,
	SPARK_OPS_ATTENTION_COMBINE, SPARK_OPS_ATTENTION_COMBINE_WIDE, SPARK_OPS_ATTENTION_COMBINE_NARROW,
	SPARK_OPS_ATTENTION_COMBINE_SPLIT, SPARK_OPS_ATTENTION_COMBINE_LATENT, SPARK_OPS_ATTENTION_COMBINE_TINY,
	SPARK_OPS_ATTENTION_COMBINE_MID,
	SPARK_OPS_SILU_MUL, SPARK_OPS_GELU_TANH_MUL, SPARK_OPS_SILU_MUL_ROUTED, SPARK_OPS_GELU_TANH_MUL_ROUTED,
	SPARK_OPS_RMSNORM_BRANCHES, SPARK_OPS_RMSNORM_SCALED, SPARK_OPS_SCALE_ROWS, SPARK_OPS_SOFTCAP_ROWS,
	SPARK_OPS_ROUTE_TOPK, SPARK_OPS_ROUTE_PINNED, SPARK_OPS_ROUTE_COMBINE, SPARK_OPS_GEMV_ROUTED,
	SPARK_OPS_GEMV_MXFP4_ROUTED, SPARK_OPS_ADD_ROWS, SPARK_OPS_LOGPROB, SPARK_OPS_STREAM_READ,
	SPARK_OPS_SILU_ROUNDED_MUL, SPARK_OPS_ROUTE_COMBINE_WEIGHTED, SPARK_OPS_ROUTE_SIGMOID, SPARK_OPS_RMSNORM_BF16,
	SPARK_OPS_HYPER_EXPAND, SPARK_OPS_GROUP_RMSNORM, SPARK_OPS_HYPER_GATE, SPARK_OPS_HYPER_MIX,
	SPARK_OPS_HYPER_INJECT_WEIGHTS, SPARK_OPS_HYPER_INJECT, SPARK_OPS_HYPER_KEY_GATE, SPARK_OPS_HYPER_ADD,
	SPARK_OPS_GEMV_NVFP4_ROUTED, SPARK_OPS_ROUTE_COMBINE_SHARED, SPARK_OPS_SIGMOID_GATE_ROWS,
	SPARK_OPS_NGRAM_HASH, SPARK_OPS_NGRAM_GATHER_FP8, SPARK_OPS_NGRAM_HISTORY,
	SPARK_OPS_ROUTE_LOCAL, SPARK_OPS_RANK_SUM_BF16, SPARK_OPS_RANK_MAX_U64, SPARK_OPS_RANK_ROWS, SPARK_OPS_HEAD_GATE,
	SPARK_OPS_CHANNEL_DELTA_PREPARE, SPARK_OPS_SILU_CLAMP_MUL, SPARK_OPS_SILU_CLAMP_MUL_ROUTED,
	SPARK_OPS_SILU_GATE_LIMIT_MUL, SPARK_OPS_SILU_GATE_LIMIT_MUL_ROUTED,
	SPARK_OPS_GEMV_MXFP8_R1, SPARK_OPS_GEMV_MXFP8_R2, SPARK_OPS_GEMV_MXFP8_R4, SPARK_OPS_GEMV_MXFP8_R8,
	SPARK_OPS_DEQUANT_MXFP8, SPARK_OPS_GEMV_MXFP8_ROUTED,
	SPARK_OPS_HC_MIX8, SPARK_OPS_HC_MIX4, SPARK_OPS_HC_POST, SPARK_OPS_HC_SITE, SPARK_OPS_HC_POST_COMB,
	SPARK_OPS_STREAM_MEAN, SPARK_OPS_GEMV_FP8_ROUTED, SPARK_OPS_SITU_MUL, SPARK_OPS_ATTNRES_SCORE,
	SPARK_OPS_ATTNRES_MIX, SPARK_OPS_GEMM_FP8_BLOCKS, SPARK_OPS_GEMM_MXFP8_BLOCKS, SPARK_OPS_ROUTE_SQRT_SOFTPLUS,
	SPARK_OPS_BLOCK_QDQ, SPARK_OPS_KV_COMPRESS, SPARK_OPS_KV_COMPRESS_SAVE, SPARK_OPS_COMPRESSED_POSITIONS,
	SPARK_OPS_HC_SITE_LAGGED, SPARK_OPS_HC_POST_COMB_F32, SPARK_OPS_HC_COLLAPSE, SPARK_OPS_STREAM_KEY_GATE,
	SPARK_OPS_KV_STORE_SKIP, SPARK_OPS_ATTENTION_DECODE_EXTRA, SPARK_OPS_ATTENTION_COMBINE_EXTRA,
	SPARK_OPS_NGRAM_HASH_MAPPED, SPARK_OPS_NGRAM_GATHER_E8M0, SPARK_OPS_NGRAM_HISTORY_MAPPED,
	SPARK_OPS_POLY_NORM_MUL, SPARK_OPS_DIFFERENTIAL_GATE, SPARK_OPS_HC_SITE_CLAMPED,
	SPARK_OPS_ROUTE_COMBINE_WEIGHTED_SHARED, SPARK_OPS_KV_MOVE, SPARK_OPS_ROUTE_SIGMOID_PINNED,
	SPARK_OPS_ROUTE_SQRT_SOFTPLUS_PINNED, SPARK_OPS_SILU_ROUNDED_CLAMP_MUL, SPARK_OPS_RANK_SUM_F32,
	SPARK_OPS_GEMV_ROUTED_F32, SPARK_OPS_ROUTE_COMBINE_WEIGHTED_SHARED_F32, SPARK_OPS_SAMPLE_ROWS,
	SPARK_OPS_INDEXER_STORE_KEYS, SPARK_OPS_INDEXER_SCORE, SPARK_OPS_INDEXER_TOPK,
	SPARK_OPS_ATTENTION_DECODE_GATHER, SPARK_OPS_ATTENTION_DECODE_GATHER_WIDE, SPARK_OPS_ATTENTION_DECODE_GATHER_NARROW,
	SPARK_OPS_ATTENTION_DECODE_GATHER_SPLIT, SPARK_OPS_ATTENTION_DECODE_GATHER_LATENT,
	SPARK_OPS_ATTENTION_DECODE_GATHER_TINY, SPARK_OPS_ATTENTION_DECODE_GATHER_MID,
	SPARK_OPS_ATTENTION_COMBINE_GATHER, SPARK_OPS_ATTENTION_COMBINE_GATHER_WIDE,
	SPARK_OPS_ATTENTION_COMBINE_GATHER_NARROW, SPARK_OPS_ATTENTION_COMBINE_GATHER_SPLIT,
	SPARK_OPS_ATTENTION_COMBINE_GATHER_LATENT, SPARK_OPS_ATTENTION_COMBINE_GATHER_TINY,
	SPARK_OPS_ATTENTION_COMBINE_GATHER_MID,
	SPARK_OPS_INDEXER_SCORE_POOLED, SPARK_OPS_INDEXER_EXPAND_POOLS, SPARK_OPS_INDEXER_POOL_KEYS,
	SPARK_OPS_ATTENTION_DECODE_EXTRA_GATHER, SPARK_OPS_INDEXER_BLOCK_MAX, SPARK_OPS_INDEXER_CANDIDATE_MASK,
	SPARK_OPS_GEMM_ROWS64, SPARK_OPS_ATTENTION_DECODE_GQA4, SPARK_OPS_ATTENTION_DECODE_GQA6,
	SPARK_OPS_ATTENTION_DECODE_GQA4_NARROW, SPARK_OPS_ATTENTION_DECODE_GQA4_WIDE,
	SPARK_OPS_ATTENTION_DECODE_GQA4_LATENT, SPARK_OPS_ATTENTION_DECODE_GATHER_GQA4_LATENT,
	SPARK_OPS_SSM_SCAN, SPARK_OPS_SSM_NORM_GATE, SPARK_OPS_POS_HEAD_SCALE, SPARK_OPS_LAYERNORM_BF16,
	SPARK_OPS_RMSNORM_AFFINE, SPARK_OPS_KV_COMPRESS_WINDOW, SPARK_OPS_HADAMARD_128,
	SPARK_OPS_DECODE_F8C12_DENSE, SPARK_OPS_DECODE_F8C12_ESCAPES,
	SPARK_OPS_GATHER_F8C12_ROWS, SPARK_OPS_GEMV_F8C12_R1,
	SPARK_OPS_KERNEL_COUNT
} SparkOpsKernel;

typedef enum SparkOpsSkl2Kernel
{
	SPARK_OPS_SKL2_RMS_F32 = 0, SPARK_OPS_SKL2_RMS_F32_RND, SPARK_OPS_SKL2_RMS_BF16,
	SPARK_OPS_SKL2_SWIGLU, SPARK_OPS_SKL2_DENSE_BF16, SPARK_OPS_SKL2_DENSE_FP8, SPARK_OPS_SKL2_DENSE_FP8_R1,
	SPARK_OPS_SKL2_DENSE_MXFP8, SPARK_OPS_SKL2_DENSE_MXFP8_R1, SPARK_OPS_SKL2_GRP_BF16, SPARK_OPS_SKL2_GRP_FP8,
	SPARK_OPS_SKL2_GRP_MXFP8, SPARK_OPS_SKL2_COUNT
} SparkOpsSkl2Kernel;

typedef struct SparkTensor
{
	SparkDeviceRange range;
	uint64_t bytes;
} SparkTensor;

typedef struct SparkDeviceOps
{
	SparkDeviceLibrary *library, *skl2_libs[2];
	SparkDeviceKernel *kernels[SPARK_OPS_KERNEL_COUNT], *skl2_kernels[SPARK_OPS_SKL2_COUNT];
	SparkDeviceBuffer error, partial;
	SparkDeviceQueue *partial_queue;
	uint32_t lane, compute_units;
	uint64_t skl2_launches;
} SparkDeviceOps;

typedef struct SparkOpsSequences
{
	SparkTensor state_index, row_begin;
	uint32_t sequences, commit, tree;
	SparkTensor parent_rows, state_loads, state_saves, snapshots;
} SparkOpsSequences;

typedef struct SparkOpsPaged
{
	SparkTensor pool, page_table, sequence_of_row, positions;
	uint32_t page_slots, pages_per_sequence, pool_pages, kv_heads, tree;
	SparkTensor slots, fork_positions, slot_offsets;
} SparkOpsPaged;

typedef struct SparkIndexerPooledNorm
{
	const SparkTensor *weight, *bias;
	const SparkHeadRopeParams *rope;
} SparkIndexerPooledNorm;

struct SparkIndexerShape;
struct SparkIndexerCache;

typedef struct SparkOpsCall
{
	const void *p;
	const SparkOpsSequences *seq;
	const SparkOpsPaged *pg, *pg2;
	const SparkIndexerPooledNorm *pnorm;
	const SparkTensor *opt[4];
	const uint32_t *host[2];
	const SparkDeviceBinding *binds;
	SparkTensor t[8];
	uint64_t u64;
	uint32_t u[7];
	float f[2];
	const struct SparkIndexerShape *ish;
	const struct SparkIndexerCache *ica;
	const SparkHeadRopeParams *irope;
} SparkOpsCall;

SparkStatus SparkDeviceOpsOpen(SparkDeviceOps *ops, const char *library_path);
void SparkDeviceOpsClose(SparkDeviceOps *ops);
SparkStatus SparkDeviceOpsAcquire(SparkDeviceOps **ops);
SparkStatus SparkDeviceOpsAcquireLane(SparkDeviceOps **ops, uint32_t lane);
void SparkDeviceOpsRelease(SparkDeviceOps *ops);
SparkStatus SparkDeviceOpsTakeError(SparkDeviceOps *ops, uint32_t *error);
SparkTensor SparkTensorAt(const SparkDeviceBuffer *buffer, uint64_t offset, uint64_t bytes);
SparkTensor SparkTensorSlice(SparkTensor tensor, uint64_t offset, uint64_t bytes);
SparkStatus SparkOpsDispatch(SparkDeviceOps *o, SparkDeviceQueue *q, uint32_t id, const SparkOpsCall *c);

SparkStatus SparkIndexerDispatch(SparkDeviceOps *o, SparkDeviceQueue *q, uint32_t id, const SparkOpsCall *c);
#define SparkOpsHeadScale(o, q, v, sc, b, ps, pv) \
	SparkIndexerDispatch(o, q, 0u, &(const SparkOpsCall){.p = pv, .opt = {b}, .t = {v, sc, ps}})
#define SparkOpsLayerNorm(o, q, in, w, b, out, pv) \
	SparkIndexerDispatch(o, q, 1u, &(const SparkOpsCall){.p = pv, .opt = {b}, .t = {in, w, out}})
#define SparkOpsAffineNorm(o, q, in, w, ra, out, pv) \
	SparkIndexerDispatch(o, q, 2u, &(const SparkOpsCall){.p = pv, .opt = {w, ra}, .t = {in, out}})
#define SparkOpsKvCompressWindow(o, q, kv, sc, ap, st, sq, ps, rm, pl, pv) \
	SparkIndexerDispatch(o, q, 3u, &(const SparkOpsCall){.p = pv, .seq = sq, .opt = {rm}, .t = {kv, sc, ap, st, ps, pl}})
SparkStatus SparkOpsHadamard128(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor data, uint64_t rows);
#define SparkOpsDecodeF8c12(o, q, enc, out, pv) \
	SPARK_OC(o, q, 57u, .p = pv, .t = {enc, out})
#define SparkOpsLinearF8c12(o, q, x, enc, deq, y, fp, gp) \
	SPARK_OC(o, q, 58u, .p = fp, .opt = {(const SparkTensor *)(gp)}, .t = {x, enc, deq, y})
#define SparkOpsGatherF8c12Rows(o, q, enc, idx, out, pv) \
	SPARK_OC(o, q, 59u, .p = pv, .t = {enc, idx, out})
#define SparkOpsGemvF8c12(o, q, enc, x, out, pv) \
	SPARK_OC(o, q, 60u, .p = pv, .t = {enc, x, out})

uint64_t SparkOpsExtraGatherBytes(uint32_t rows, uint32_t heads, uint32_t positions, uint32_t window,
	uint32_t gather_keys);
uint64_t SparkOpsAttentionScratchBytes(uint32_t rows, uint32_t heads, uint32_t head_dimension, uint32_t positions);

#define SparkOpsAttentionExtraGatherScratchBytes SparkOpsExtraGatherBytes
#define SparkOpsAttentionGatherScratchBytes(r, h, vd, gk) \
	(4ULL * (r) * (h) * (((gk) + SPARK_ATTENTION_DECODE_PARTITION_KEYS - 1u) \
		/ SPARK_ATTENTION_DECODE_PARTITION_KEYS) * ((vd) + 2u))
#define SparkOpsDeltaScratchBytes(r, kh, vh, kd) ((8ULL * (kh) * (kd) + 8ULL * (vh)) * (r))
#define SparkOpsChannelDeltaScratchBytes(r, h, kd) (4ULL * (r) * (h) * (3ULL * (kd) + 1u))

#define SPARK_OC(o, q, id, ...) SparkOpsDispatch(o, q, id, &(const SparkOpsCall){__VA_ARGS__})
#define SPARK_OT(o, q, id, pv, ...) SPARK_OC(o, q, id, pv, .t = {__VA_ARGS__})
#define SPARK_OM(o, q, id, m, pv, ...) SPARK_OC(o, q, id, pv, .u = {m}, .t = {__VA_ARGS__})
#define SPARK_OS(o, q, id, sq, pv, ...) SPARK_OC(o, q, id, pv, sq, .t = {__VA_ARGS__})
#define SPARK_OP(o, q, id, m, pgd, pv, ...) SPARK_OC(o, q, id, pv, 0, pgd, .u = {m}, .t = {__VA_ARGS__})

#define SparkOpsLaunch(o, q, k, gx, gy, gz, th, pv, pb, bd, cnt) \
	SPARK_OC(o, q, 0, pv, .binds = bd, .u = {(uint32_t)(k), gx, gy, gz, th, pb, cnt})
#define SparkOpsGather(o, q, tb, id, out, r, w, tr) SPARK_OC(o, q, 1, .t = {tb, id, out}, .u = {r, w, tr})
#define SparkOpsGatherSlice(o, q, tb, id, out, r, w, tr, fr) \
	SPARK_OC(o, q, 1, .t = {tb, id, out}, .u = {r, w, tr, fr, 1})
#define SparkOpsHeadGate(o, q, v, l, pv) SPARK_OT(o, q, 2, pv, v, l)
#define SparkOpsHeadGateBiased(o, q, v, l, b, pv) SPARK_OC(o, q, 2, pv, .opt = {b}, .t = {v, l})
#define SparkOpsRankSumBf16(o, q, l, f, r, e) SPARK_OC(o, q, 3, .t = {l, f}, .u = {r, 0}, .u64 = e)
#define SparkOpsRankSumF32(o, q, l, f, r, e) SPARK_OC(o, q, 3, .t = {l, f}, .u = {r, 1}, .u64 = e)
#define SparkOpsRankMaxU64(o, q, l, f, r, e) SPARK_OC(o, q, 3, .t = {l, f}, .u = {r, 2}, .u64 = e)
#define SparkOpsRankRows(o, q, g, r, rk, rc, w) SPARK_OC(o, q, 4, .t = {g, r}, .u = {rk, rc, w})
#define SparkOpsRmsNormResidual(o, q, h, ad, w, out, pv) SPARK_OC(o, q, 5, pv, .opt = {ad}, .t = {h, w, out})
#define SparkOpsRmsNormGate(o, q, in, g, w, out, pv) SPARK_OT(o, q, 6, pv, in, g, w, out)
#define SparkOpsHeadRmsNormRope(o, q, in, w, ps, out, pv) SPARK_OT(o, q, 7, pv, in, w, ps, out)
#define SparkOpsLinear(o, q, x, w, y, pv) SPARK_OT(o, q, 8, pv, x, w, y)
#define SparkOpsLinearFp8(o, q, x, w, sc, dq, y, pv) SPARK_OT(o, q, 9, pv, x, w, sc, dq, y)
#define SparkOpsCausalConvBiased(o, q, wn, sq, in, w, b, out, pv) \
	SPARK_OC(o, q, 10, pv, sq, .opt = {b}, .t = {wn, in, w, out})
#define SparkOpsCausalConv(o, q, wn, sq, in, w, out, pv) SPARK_OS(o, q, 10, sq, pv, wn, in, w, out)
#define SparkOpsSsmScan(o, q, st, sq, x, pr, al, ds, db, oy, pv) SPARK_OS(o, q, 11, sq, pv, st, x, pr, al, ds, db, oy)
#define SparkOpsSsmNormGate(o, q, y, pr, w, out, pv) SPARK_OT(o, q, 12, pv, y, pr, w, out)
#define SparkOpsGatedDelta(o, q, st, sq, m, g, ls, b, sc, out, pv) SPARK_OS(o, q, 13, sq, pv, st, m, g, ls, b, sc, out)
#define SparkOpsChannelDelta(o, q, st, sq, m, dl, bl, ls, b, sc, out, pv) \
	SPARK_OS(o, q, 14, sq, pv, st, m, dl, bl, ls, b, sc, out)
#define SparkOpsKvStore(o, q, pgd, k, v, pv) SPARK_OP(o, q, 15, 0, pgd, pv, k, v)
#define SparkOpsKvMove(o, q, pgd, s, d, pv) SPARK_OP(o, q, 15, 1, pgd, pv, s, d)
#define SparkOpsAttention(o, q, pgd, qr, g, sk, pt, out, pv, hp, hs) \
	SPARK_OC(o, q, 16, pv, 0, pgd, .opt = {sk}, .host = {hp, hs}, .t = {qr, g, pt, out})
#define SparkOpsAttentionExtra(o, q, pgd, ex, qr, sk, pt, out, pv, hp, hep) \
	SPARK_OC(o, q, 17, pv, 0, pgd, ex, .opt = {sk}, .host = {hp, hep}, .t = {qr, pt, out})
#define SparkOpsAttentionExtraGather(o, q, pgd, ex, qr, sk, sel, pt, out, pv, hp) \
	SPARK_OC(o, q, 17, pv, 0, pgd, ex, .opt = {sk}, .host = {hp}, .t = {qr, pt, out, sel}, .u = {1})
#define SparkOpsAttentionGather(o, q, pgd, qr, g, sk, sel, pt, out, pv) \
	SPARK_OC(o, q, 18, pv, 0, pgd, .opt = {sk}, .t = {qr, g, sel, pt, out})
#define SparkOpsIndexerStoreKeys(o, q, k, g, nw, nb, sr, rp, sp, pt, pl, pv) \
	SPARK_OC(o, q, 19, pv, .opt = {g, nw, nb}, .t = {k, sr, rp, sp, pt, pl})
#define SparkOpsIndexerScore(o, q, qr, hw, pl, pt, sr, rp, sc, pv) SPARK_OT(o, q, 20, pv, qr, hw, pl, pt, sr, rp, sc)
#define SparkOpsIndexerScorePooled(o, q, qr, hw, ap, nm, pl, pt, sr, rp, sc, pv) \
	SPARK_OC(o, q, 21, pv, .pnorm = nm, .t = {qr, hw, ap, pl, pt, sr, rp, sc})
#define SparkOpsIndexerExpandPools(o, q, sp, rp, sel, pv) SPARK_OM(o, q, 22, 0, pv, sp, rp, sel)
#define SparkOpsIndexerBlockMax(o, q, sc, rp, bk, pv) SPARK_OM(o, q, 22, 1, pv, sc, rp, bk)
#define SparkOpsIndexerCandidateMask(o, q, sc, rp, cd, pv) SPARK_OM(o, q, 22, 2, pv, sc, rp, cd)
#define SparkOpsIndexerPoolKeys(o, q, wn, sq, k, pl, pv) SPARK_OS(o, q, 23, sq, pv, wn, k, pl)
#define SparkOpsAddRows(o, q, h, ad, r, d, hs, as) SPARK_OC(o, q, 24, .t = {h, ad}, .u = {r, d, hs, as})
#define SparkOpsGatedMul(o, q, in, out, pv, act) SPARK_OC(o, q, 25, pv, .u = {act, 0}, .t = {in, out})
#define SparkOpsGatedMulRouted(o, q, in, w, out, pv, act) SPARK_OC(o, q, 25, pv, .u = {act, 1}, .t = {in, w, out})
#define SparkOpsRmsNormBranches(o, q, h, f1, f2, w1, w2, ow, sc, pv) \
	SPARK_OC(o, q, 26, pv, .opt = {f2, w1, w2, sc}, .t = {h, f1, ow})
#define SparkOpsRmsNormScaled(o, q, in, sc, out, pv) SPARK_OT(o, q, 27, pv, in, sc, out)
#define SparkOpsScaleRows(o, q, v, cnt, sc) SPARK_OC(o, q, 28, .t = {v}, .u64 = cnt, .f = {sc}, .u = {2})
#define SparkOpsSoftcap(o, q, v, cnt, cp, mul) SPARK_OC(o, q, 28, .t = {v}, .u64 = cnt, .f = {cp, mul}, .u = {4})
#define SparkOpsRouteTopk(o, q, lg, es, pn, ex, w, pv) SPARK_OC(o, q, 29, pv, .opt = {pn}, .t = {lg, es, ex, w})
#define SparkOpsRouteCombine(o, q, eo, out, pv) SPARK_OM(o, q, 30, 0, pv, eo, out)
#define SparkOpsRouteCombineWeighted(o, q, eo, w, out, pv) SPARK_OM(o, q, 30, 1, pv, eo, out, w)
#define SparkOpsRouteCombineShared(o, q, eo, sh, out, pv) SPARK_OM(o, q, 30, 2, pv, eo, out, sh)
#define SparkOpsRouteCombineWeightedShared(o, q, eo, w, sh, out, pv) SPARK_OM(o, q, 30, 3, pv, eo, out, w, sh)
#define SparkOpsRouteCombineWeightedSharedF32(o, q, eo, w, sh, out, pv) SPARK_OM(o, q, 30, 7, pv, eo, out, w, sh)
#define SparkOpsRouteSigmoid(o, q, lg, b, ex, w, pv) SPARK_OM(o, q, 31, 0, pv, lg, b, ex, w)
#define SparkOpsRouteSigmoidPinned(o, q, lg, b, pn, ex, w, pv) SPARK_OM(o, q, 31, 1, pv, lg, b, ex, w, pn)
#define SparkOpsRmsNormBf16(o, q, in, w, out, pv) SPARK_OT(o, q, 32, pv, in, w, out)
#define SparkOpsAttnResScore(o, q, bk, pt, w, sc, pv) SPARK_OM(o, q, 33, 0, pv, bk, pt, sc, w)
#define SparkOpsAttnResMix(o, q, bk, pt, sc, out, pv) SPARK_OM(o, q, 33, 1, pv, bk, pt, sc, out)
#define SparkOpsHyperExpand(o, q, h, s, pv) SPARK_OM(o, q, 34, 0, pv, h, s)
#define SparkOpsGroupRmsNorm(o, q, in, w, out, pv) SPARK_OM(o, q, 34, 1, pv, in, w, out)
#define SparkOpsHyperGate(o, q, v, pv) SPARK_OM(o, q, 34, 2, pv, v)
#define SparkOpsHyperMix(o, q, up, nm, mx, pv) SPARK_OM(o, q, 34, 3, pv, up, nm, mx)
#define SparkOpsHyperInjectWeights(o, q, nm, w, ij, pv) SPARK_OM(o, q, 34, 4, pv, nm, w, ij)
#define SparkOpsHyperInject(o, q, s, out, ij, pv) SPARK_OM(o, q, 34, 5, pv, s, out, ij)
#define SparkOpsHyperKeyGate(o, q, k, qr, v, g, pv) SPARK_OM(o, q, 34, 6, pv, k, qr, v, g)
#define SparkOpsHyperAdd(o, q, s, g, cv, pv) SPARK_OM(o, q, 34, 7, pv, s, g, cv)
#define SparkOpsHcMix(o, q, s, fn, bs, sc, ps, mx, pv) SPARK_OT(o, q, 35, pv, s, fn, bs, sc, ps, mx)
#define SparkOpsHcPost(o, q, s, ps, out, pv) SPARK_OT(o, q, 36, pv, s, ps, out)
#define SparkOpsHcSite(o, q, s, fn, bs, sc, ps, cb, mx, pv) SPARK_OM(o, q, 37, 0, pv, s, fn, bs, sc, ps, cb, mx)
#define SparkOpsHcSiteLagged(o, q, s, fn, bs, sc, pr, ps, cb, mx, pv) \
	SPARK_OM(o, q, 37, 1, pv, s, fn, bs, sc, ps, cb, mx, pr)
#define SparkOpsHcSiteClamped(o, q, s, fn, bs, sc, ps, cb, mx, pv) SPARK_OM(o, q, 37, 2, pv, s, fn, bs, sc, ps, cb, mx)
#define SparkOpsHcPostComb(o, q, s, ps, cb, out, pv) SPARK_OM(o, q, 38, 0, pv, s, ps, cb, out)
#define SparkOpsHcPostCombF32(o, q, s, ps, cb, out, pv) SPARK_OM(o, q, 38, 1, pv, s, ps, cb, out)
#define SparkOpsStreamMean(o, q, s, out, pv) SPARK_OM(o, q, 39, 0, pv, s, out)
#define SparkOpsHcCollapse(o, q, s, pr, out, pv) SPARK_OM(o, q, 39, 1, pv, s, out, pr)
#define SparkOpsStreamKeyGate(o, q, s, kv, qw, kw, pv) SPARK_OT(o, q, 40, pv, s, kv, qw, kw)
#define SparkOpsKvCompressSave(o, q, kv, sc, st, sq, pos, rm, pv) \
	SPARK_OC(o, q, 41, pv, sq, .opt = {rm}, .t = {kv, sc, st, pos})
#define SparkOpsKvCompress(o, q, kv, sc, st, sq, pos, pl, pv) SPARK_OS(o, q, 42, sq, pv, kv, sc, st, pos, pl)
#define SparkOpsCompressedPositions(o, q, pos, st, rp, ls, pv) SPARK_OT(o, q, 43, pv, pos, st, rp, ls)
#define SparkOpsLinearRouted(o, q, x, w, y, ex, ec, pv) SPARK_OC(o, q, 44, pv, .u = {0, ec}, .t = {x, w, y, ex})
#define SparkOpsLinearRoutedFp8(o, q, x, w, sc, y, ex, ec, pv) \
	SPARK_OC(o, q, 44, pv, .u = {1, ec}, .t = {x, w, y, ex, sc})
#define SparkOpsLinearRoutedMxfp4(o, q, x, w, sc, y, ex, ec, pv) \
	SPARK_OC(o, q, 44, pv, .u = {2, ec}, .t = {x, w, y, ex, sc})
#define SparkOpsLinearRoutedNvfp4(o, q, x, w, sc, gs, y, ex, ec, pv) \
	SPARK_OC(o, q, 44, pv, .u = {3, ec}, .t = {x, w, y, ex, sc, gs})
#define SparkOpsNgramHash(o, q, tid, pos, sq, hs, ml, pr, of, id, pv) \
	SPARK_OS(o, q, 45, sq, pv, tid, pos, hs, ml, pr, of, id)
#define SparkOpsNgramHashMapped(o, q, tid, tm, pos, sq, hs, ml, pr, of, id, pv) \
	SPARK_OC(o, q, 45, pv, sq, .t = {tid, pos, hs, ml, pr, of, id, tm}, .u = {1})
#define SparkOpsNgramGatherFp8(o, q, id, py, sc, em, pv) SPARK_OM(o, q, 46, 0, pv, id, py, sc, em)
#define SparkOpsNgramGatherE8m0(o, q, id, py, sc, em, pv) SPARK_OM(o, q, 46, 1, pv, id, py, sc, em)
#define SparkOpsNgramHistory(o, q, tid, rm, sq, hs, pv) SPARK_OC(o, q, 47, pv, sq, .opt = {rm}, .t = {tid, hs})
#define SparkOpsNgramHistoryMapped(o, q, tid, rm, tm, sq, hs, pv) \
	SPARK_OC(o, q, 47, pv, sq, .opt = {rm}, .t = {tid, hs, tm}, .u = {1})
#define SparkOpsLogprob(o, q, lg, tg, rs, am, pv) SPARK_OT(o, q, 48, pv, lg, tg, rs, am)
#define SparkOpsSampleRows(o, q, lg, rw, tk, cl, lp, pv) SPARK_OT(o, q, 49, pv, lg, rw, tk, cl, lp)
#define SparkOpsPolyNormMul(o, q, gu, pf, pr, out, pv) SPARK_OC(o, q, 50, pv, .opt = {pr}, .t = {gu, pf, out})
#define SparkOpsDifferentialGate(o, q, hd, lm, gt, out, pv) SPARK_OT(o, q, 51, pv, hd, lm, gt, out)
#define SparkOpsRouteLocal(o, q, ex, pv) SPARK_OT(o, q, 52, pv, ex)
#define SparkOpsIndexerTopk(o, q, sc, sel, pv) SPARK_OT(o, q, 53, pv, sc, sel)
#define SparkOpsSigmoidGateRows(o, q, v, lg, pv) SPARK_OT(o, q, 54, pv, v, lg)
#define SparkOpsBlockQdq(o, q, in, out, pv) SPARK_OT(o, q, 55, pv, in, out)
#define SparkOpsStreamRead(o, q, wd, sk, gr) SPARK_OM(o, q, 56, gr, 0, wd, sk)

#ifdef __cplusplus
}
#endif

#endif
