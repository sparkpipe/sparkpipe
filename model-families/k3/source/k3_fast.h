#pragma once
#define SPARKPIPE_K3_FAST_H 1

#include <stdalign.h>
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "inference/kernels/cell_mma.h"
#include "inference/kernels/gqa_shard.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/weight_prefetch.h"
#include "model-families/k3/source/config.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_k3_embedded.h"

#define K3_EXPANDED_PREFILL_ROWS 32u
#define K3_EXPANDED_PREFILL_HEADS 2u
#define K3_EXPANDED_PREFILL_TILE 16u
#define K3_EXPANDED_PREFILL_SHARED 43904u
#define K3_LATENT_EXPAND_KEYS 128u
#define K3_LATENT_EXPAND_SHARED 49152u
#define K3_ATTN_BLOCK_QUERIES 128u
#define K3_ATTN_BLOCK_SHARED 81920u
#define K3_ATTNRES_PERSISTENT_BLOCKS 144u
#define K3_STATIC_ASSERT static_assert
#define K3_FAST_OK(e) \
	((e) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH)

typedef struct K3CellsReq {
	const void *w1, *w2;
	const uint16_t *lat_full;
	uint16_t *gu, *mid, *lat;
	const uint32_t *goff, *rexp, *rsrc, *prow;
	const float *rw;
	const uint32_t *act;
	uint32_t rows, prows, ch;
} K3CellsReq;

static inline uint32_t K3SliceCols(uint32_t prows, uint32_t tc)
{
	if ( (uint64_t)prows * K3_ROUTED_EXPERT_HIDDEN * sizeof(uint16_t) <= 256u * 1024u * 1024u )
		return tc;
	uint32_t raw = (uint32_t)((64u * 1024u * 1024u) /
		((uint64_t)prows * LM_SKINNY_CELL_NEURONS * sizeof(uint16_t)));
	raw = (raw / LM_CELL_MMA_BLOCK_CELLS) * LM_CELL_MMA_BLOCK_CELLS;
	if ( raw < LM_CELL_MMA_BLOCK_CELLS )
		return LM_CELL_MMA_BLOCK_CELLS;
	return raw > tc ? tc : raw;
}

typedef SparkGpuError (*K3W2Fn)(
	uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
	const void *, const void *, const void *, const void *, const void *,
	uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

typedef SparkGpuError (*K3W1Fn)(
	uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
	const void *, const void *, const void *, const void *, const void *, const void *,
	uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float);

static inline int32_t K3CellsW2(const K3CellsReq *r, uint32_t max_act, SparkGpuStream s)
{
	static const K3W2Fn kW2[3] = {
		K3Skl2_k3_cell_mma_w2_slice_c1,
		K3Skl2_k3_cell_mma_w2_slice_c2,
		K3Skl2_k3_cell_mma_w2_slice_c4_stream
	};
	const uint32_t kt = r->ch / LM_SKINNY_CELL_TILE_K;
	const uint32_t tc = K3_ROUTED_EXPERT_HIDDEN / LM_SKINNY_CELL_NEURONS;
	const uint32_t gb = kt * tc * LM_CELL_MMA_CELL_BYTES, sc = K3SliceCols(r->prows, tc);
	if ( sc == tc )
	{
		uint32_t ti = r->prows <= 1024u ? 0u : 1u;
		if ( r->prows > 2048u ) ti = 2u;
		if ( kW2[ti](max_act * (tc / LM_CELL_MMA_BLOCK_CELLS), 1u, 1u, 0u, 1u, s,
				r->w2, r->mid, r->gu, r->goff, r->act, gb, kt, tc, 0u, tc, r->ch) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return K3_FAST_OK(K3Skl2_k3_moe_finalize_token224_224(
			r->rows, 1u, 1u, 0u, 1u, s, r->gu, r->prow, r->rw, r->lat, r->rows, K3_ROUTED_EXPERT_HIDDEN));
	}
	for ( uint32_t cb = 0u; cb < tc; cb += sc )
	{
		const uint32_t cur = tc - cb < sc ? tc - cb : sc;
		if ( K3Skl2_k3_cell_mma_w2_slice_c4(max_act * (cur / LM_CELL_MMA_BLOCK_CELLS),
				1u, 1u, 0u, 1u, s, r->w2, r->mid, r->gu, r->goff, r->act,
				gb, kt, tc, cb, cur, r->ch) != SPARK_GPU_SUCCESS ||
			K3Skl2_k3_moe_finalize_warp_slice_128((r->rows + 3u) / 4u, 1u, 1u, 0u, 1u, s,
				r->gu, r->prow, r->rw, r->lat, r->rows, cb * LM_SKINNY_CELL_NEURONS,
				cur * LM_SKINNY_CELL_NEURONS, K3_ROUTED_EXPERT_HIDDEN) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t K3CellsMmaGo(const K3CellsReq *r, SparkGpuStream s)
{
	static const K3W1Fn kW1[3] = {
		K3Skl2_k3_cell_mma_w1_situ_c1,
		K3Skl2_k3_cell_mma_w1_situ_c2,
		K3Skl2_k3_cell_mma_w1_situ_c4
	};
	const uint32_t kt = K3_ROUTED_EXPERT_HIDDEN / LM_SKINNY_CELL_TILE_K;
	const uint32_t hc = r->ch / LM_SKINNY_CELL_NEURONS;
	const uint32_t ma = r->prows < K3_EXPERTS ? r->prows : K3_EXPERTS;
	uint32_t ti = r->prows <= 1024u ? 0u : 1u;
	if ( r->prows > 2048u ) ti = 2u;
	if ( kW1[ti](ma * (hc / 4u), 1u, 1u, 0u, 1u, s, r->w1, r->lat_full, r->mid, r->goff,
			r->rsrc, r->act, kt * hc * 2u * LM_CELL_MMA_CELL_BYTES, kt, hc,
			K3_ROUTED_EXPERT_HIDDEN, r->ch, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3CellsW2(r, ma, s);
}

#define K3CellsMma(w1, w2, lf, gu, md, lt, go, rs, pr, rw, ac, rw_c, pw, ch, s) \
	K3CellsMmaGo(&(const K3CellsReq){ (w1), (w2), (lf), (gu), (md), (lt), \
		(go), 0, (rs), (pr), (rw), (ac), (rw_c), (pw), (ch) }, (s))

static inline int32_t K3CellsSkinnyGo(const K3CellsReq *r, SparkGpuStream s)
{
	const uint32_t kt1 = K3_ROUTED_EXPERT_HIDDEN / LM_SKINNY_CELL_TILE_K;
	const uint32_t hc = r->ch / LM_SKINNY_CELL_NEURONS;
	const uint32_t ma = r->prows < K3_EXPERTS ? r->prows : K3_EXPERTS;
	const uint32_t gb1 = kt1 * (hc * 2u) * LM_CELL_MMA_CELL_BYTES;
	if ( (r->rows == 1u ? K3Skl2_k3_cell_skinny_w1_situ_b1 : K3Skl2_k3_cell_skinny_w1_situ_b4)(
			ma * hc, 1u, 1u, 0u, 1u, s, r->w1, r->lat_full, r->mid, r->goff, r->rsrc,
			r->act, gb1, kt1, hc, K3_ROUTED_EXPERT_HIDDEN, r->ch,
			(float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const uint32_t kt2 = r->ch / LM_SKINNY_CELL_TILE_K;
	const uint32_t tc2 = K3_ROUTED_EXPERT_HIDDEN / LM_SKINNY_CELL_NEURONS;
	const uint32_t gb2 = kt2 * tc2 * LM_CELL_MMA_CELL_BYTES;
	if ( r->rows == 1u )
		return K3_FAST_OK(K3Skl2_k3_cell_skinny_w2_finalize_row1(tc2, 1u, 1u, 0u, 1u, s,
			r->w2, r->mid, r->rexp, r->prow, r->rw, r->lat, gb2, kt2, tc2, r->ch));
	if ( K3Skl2_k3_cell_skinny_w2_b4(ma * (tc2 / 8u), 1u, 1u, 0u, 1u, s, r->w2, r->mid,
			r->gu, r->goff, r->act, gb2, kt2, tc2, r->ch,
			K3_ROUTED_EXPERT_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3_FAST_OK(K3Skl2_k3_moe_finalize_token224_224(r->rows, 1u, 1u, 0u, 1u, s,
		r->gu, r->prow, r->rw, r->lat, r->rows, K3_ROUTED_EXPERT_HIDDEN));
}

#define K3CellsSkinny(w1, w2, lf, gu, md, lt, go, re, rs, pr, rw, ac, rw_c, pw, ch, s) \
	K3CellsSkinnyGo(&(const K3CellsReq){ (w1), (w2), (lf), (gu), (md), (lt), \
		(go), (re), (rs), (pr), (rw), (ac), (rw_c), (pw), (ch) }, (s))

typedef struct K3SplitKTarget {
	const uint8_t *weight;
	uint16_t *out_bf16;
	float *out_f32;
	uint32_t n, stride, col_offset, first_tile;
} K3SplitKTarget;

typedef struct K3SplitKArgs {
	K3SplitKTarget t[2];
	uint32_t count, total_tiles, total_cols, k_tiles, split_k, rows, input_dim;
	const uint16_t *activation;
	float *scratch;
} K3SplitKArgs;

K3_STATIC_ASSERT(sizeof(K3SplitKTarget) == 40u && sizeof(K3SplitKArgs) == 128u &&
	offsetof(K3SplitKArgs, count) == 80u && offsetof(K3SplitKArgs, total_cols) == 88u &&
	offsetof(K3SplitKArgs, k_tiles) == 92u && offsetof(K3SplitKArgs, split_k) == 96u &&
	offsetof(K3SplitKArgs, rows) == 100u && offsetof(K3SplitKArgs, input_dim) == 104u &&
	offsetof(K3SplitKArgs, activation) == 112u && offsetof(K3SplitKArgs, scratch) == 120u,
	"K3SplitKArgs layout matches skl2 blob[128, 8]");

typedef struct K3SplitKReq {
	const K3SplitKTarget *tgts;
	const uint16_t *act;
	float *scr;
	uint16_t *situ;
	uint32_t cnt, rows, in_dim, spk;
} K3SplitKReq;

static inline int32_t K3SplitKGo(const K3SplitKReq *r, SparkGpuStream s)
{
	K3SplitKArgs a;
	uint32_t tiles = 0u;
	uint32_t spk = r->spk;
	memset(&a, 0, sizeof(a));
	a.count = r->cnt;
	a.k_tiles = r->in_dim / 64u;
	a.rows = r->rows;
	a.input_dim = r->in_dim;
	a.activation = r->act;
	a.scratch = r->scr;
	for ( uint32_t p = 0u; p < r->cnt; ++p )
	{
		a.t[p] = r->tgts[p];
		a.t[p].first_tile = tiles;
		tiles += (r->tgts[p].n + 63u) / 64u;
		LmWeightPrefetchNote(s, r->tgts[p].weight,
			(uint64_t)r->tgts[p].n * r->in_dim * sizeof(uint16_t));
	}
	if ( tiles * spk < 48u && spk * 2u <= a.k_tiles )
		spk *= 2u;
	a.split_k = spk;
	a.total_tiles = tiles;
	a.total_cols = tiles * 64u;
	if ( (r->rows <= 32u ? K3Skl2_k3_splitk_mma_32x64 : K3Skl2_k3_splitk_mma_64x64)(
			tiles, spk, 1u, 0u, 1u, s, &a) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( r->situ != 0 )
	{
		const uint32_t ch = r->tgts[0].n / 2u;
		return K3_FAST_OK(K3Skl2_k3_splitk_reduce_situ_256(
			((ch / 2u) + 255u) / 256u, r->rows, 1u, 0u, 1u, s, r->scr, r->situ,
			r->rows, ch, spk, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA));
	}
	return K3_FAST_OK(K3Skl2_k3_splitk_reduce_256(
		((a.total_cols / 2u) + 255u) / 256u, r->rows, 1u, 0u, 1u, s, &a));
}

#define K3SplitK(tg, cn, ac, sc, rw, id, sk, so, st) \
	K3SplitKGo(&(const K3SplitKReq){ (tg), (ac), (sc), (so), (cn), (rw), (id), (sk) }, (st))

typedef struct K3KdaProjMmaArgs {
	const uint8_t *w_qkvb, *w_gate, *w_decay;
	const uint16_t *activation;
	uint16_t *q, *k, *v, *beta, *gate, *latent, *rq, *rk, *rv;
	uint32_t rows, qkvb_n, gate_n, decay_n, rank_qk, rank_v, rank_heads, tiles_qkvb, tiles_gate;
} K3KdaProjMmaArgs;

K3_STATIC_ASSERT(sizeof(K3KdaProjMmaArgs) == 144u &&
	offsetof(K3KdaProjMmaArgs, activation) == 24u && offsetof(K3KdaProjMmaArgs, q) == 32u &&
	offsetof(K3KdaProjMmaArgs, rq) == 80u && offsetof(K3KdaProjMmaArgs, rows) == 104u &&
	offsetof(K3KdaProjMmaArgs, tiles_qkvb) == 132u && offsetof(K3KdaProjMmaArgs, tiles_gate) == 136u,
	"K3KdaProjMmaArgs layout matches skl2 blob[144, 8]");

typedef struct K3MmaReq {
	const void *w, *w2;
	const uint16_t *act, *add;
	uint16_t *out;
	float *f32;
	uint32_t rows, k, n;
} K3MmaReq;

static inline int32_t K3WideMmaGo(const K3MmaReq *r, SparkGpuStream s)
{
	LmWeightPrefetchNote(s, r->w, (uint64_t)r->n * r->k * sizeof(uint16_t));
	return K3_FAST_OK((r->rows <= 32u ? K3Skl2_k3_wide_mma_32x64 : K3Skl2_k3_wide_mma_64x64)(
		(r->n + 63u) / 64u, 1u, 1u, 0u, 1u, s, r->w, r->act, r->out, r->rows, r->k, r->n));
}

#define K3WideMmaLaunch(w, ac, ob, rw, id, od, s) \
	K3WideMmaGo(&(const K3MmaReq){ (w), 0, (ac), 0, (ob), 0, (rw), (id), (od) }, (s))

typedef struct K3IdxQReq {
	const void *w;
	const uint16_t *act;
	uint16_t *out;
	const uint32_t *seq, *ctx, *pos;
	uint32_t rows;
} K3IdxQReq;

static inline int32_t K3IdxQGo(const K3IdxQReq *r, SparkGpuStream s)
{
	LmWeightPrefetchNote(s, r->w, (uint64_t)K3_INDEX_QUERY * K3_Q_LORA_RANK * sizeof(uint16_t));
	const uint32_t wide = r->rows >= 128u ? 1u : 0u;
	const uint32_t sh = wide != 0u ? (3u * 256u * 128u) : (3u * 192u * 128u);
	const uint32_t tl = (wide != 0u ? ((r->rows + 127u) / 128u) : ((r->rows + 63u) / 64u)) *
		(K3_INDEX_QUERY / 128u);
	return K3_FAST_OK((wide != 0u ? K3Skl2_k3_index_q_mma_wide_skip_128x128 :
		K3Skl2_k3_index_q_mma_wide_skip_64x128)(tl, 1u, 1u, sh, 1u, s, r->w, r->act,
		r->out, r->seq, r->ctx, r->pos, r->rows, K3_Q_LORA_RANK, K3_INDEX_QUERY, K3_INDEX_TOPK));
}

#define K3IdxQWide(w, ac, ou, sq, cx, ps, rw, s) \
	K3IdxQGo(&(const K3IdxQReq){ (w), (ac), (ou), (sq), (cx), (ps), (rw) }, (s))

static inline int32_t K3KdaProjMma(const K3KdaProjMmaArgs *a, SparkGpuStream s)
{
	LmWeightPrefetchNote(s, a->w_qkvb, (uint64_t)a->qkvb_n * K3_HIDDEN * sizeof(uint16_t));
	LmWeightPrefetchNote(s, a->w_gate, (uint64_t)a->gate_n * K3_HIDDEN * sizeof(uint16_t));
	if ( a->decay_n != 0u )
		LmWeightPrefetchNote(s, a->w_decay, (uint64_t)a->decay_n * K3_HIDDEN * sizeof(uint16_t));
	const uint32_t tl = ((a->rows + 127u) / 128u) *
		(a->tiles_qkvb + a->tiles_gate + (a->decay_n + 127u) / 128u);
	return K3_FAST_OK(K3Skl2_k3_kda_proj_prefill_mma_128x128(
		tl, 1u, 1u, 3u * 256u * 128u, 1u, s, a, K3_HIDDEN));
}

static inline int32_t K3MoeDownGo(const K3MmaReq *r, SparkGpuStream s)
{
	LmWeightPrefetchNote(s, r->w, (uint64_t)r->k * K3_HIDDEN * sizeof(uint16_t));
	LmWeightPrefetchNote(s, r->w2, (uint64_t)r->n * K3_HIDDEN * sizeof(uint16_t));
	const uint32_t tl = ((r->rows + 63u) / 64u) * ((r->k + 63u) / 64u + (r->n + 63u) / 64u);
	return K3_FAST_OK(K3Skl2_k3_moe_down_route_prefill_mma_64x64(
		tl, 1u, 1u, 3u * 128u * 128u, 1u, s, r->w, r->w2, r->act, r->out,
		r->f32, r->rows, K3_HIDDEN, r->k, r->n));
}

#define K3MoeDownMma(wd, wr, ac, lb, rf, rw, dn, rn, s) \
	K3MoeDownGo(&(const K3MmaReq){ (wd), (wr), (ac), 0, (lb), (rf), (rw), (dn), (rn) }, (s))

static inline int32_t K3SharedMmaGo(const K3MmaReq *r, SparkGpuStream s)
{
	LmWeightPrefetchNote(s, r->w, (uint64_t)r->n * 2u * K3_HIDDEN * sizeof(uint16_t));
	const uint32_t wide = r->rows >= 1024u ? 1u : 0u;
	const uint32_t sh = wide != 0u ? (3u * 256u * 128u) : (3u * 192u * 128u);
	const uint32_t tl = (wide != 0u ? ((r->rows + 127u) / 128u) : ((r->rows + 63u) / 64u)) *
		((r->n + 63u) / 64u);
	return K3_FAST_OK((wide != 0u ? K3Skl2_k3_shared_w1_situ_prefill_mma_128x128 :
		K3Skl2_k3_shared_w1_situ_prefill_mma_64x128)(tl, 1u, 1u, sh, 1u, s, r->w, r->act,
		r->out, r->rows, K3_HIDDEN, r->n, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA));
}

#define K3SharedMma(w, ac, ob, rw, ch, s) \
	K3SharedMmaGo(&(const K3MmaReq){ (w), 0, (ac), 0, (ob), 0, (rw), 0u, (ch) }, (s))

static inline int32_t K3RoutedUpGo(const K3MmaReq *r, SparkGpuStream s)
{
	LmWeightPrefetchNote(s, r->w, (uint64_t)r->n * r->k * sizeof(uint16_t));
	return K3_FAST_OK(K3Skl2_k3_routed_up_add_prefill_mma_128x128(
		((r->rows + 127u) / 128u) * ((r->n + 127u) / 128u), 1u, 1u, 3u * 256u * 64u,
		1u, s, r->w, r->act, r->add, r->out, r->rows, r->k, r->n));
}

#define K3RoutedUpMma(w, ac, ad, ob, rw, id, od, s) \
	K3RoutedUpGo(&(const K3MmaReq){ (w), 0, (ac), (ad), (ob), 0, (rw), (id), (od) }, (s))

typedef struct K3ExpandReq {
	const uint8_t *keys;
	const uint16_t *w;
	uint8_t *out;
	uint64_t ks_str, vs_str, k_pitch, h_pitch, rope_off;
	uint32_t src, k_cnt, heads;
} K3ExpandReq;

static inline SparkGpuError K3ValExpandGo(const K3ExpandReq *r, SparkGpuStream s)
{
	if ( !r->keys || !r->w || !r->out )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( !r->src || !r->heads || (r->ks_str % 16u) != 0u || (r->vs_str % 16u) != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( r->src > 1u && (r->ks_str < (uint64_t)r->k_cnt * 576u * 2u ||
			r->vs_str < (uint64_t)r->k_cnt * r->heads * 128u * 2u) )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( r->k_cnt == 0u )
		return SPARK_GPU_SUCCESS;
	const uint32_t kb = (r->k_cnt + K3_LATENT_EXPAND_KEYS - 1u) / K3_LATENT_EXPAND_KEYS;
	if ( kb > 65535u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return K3Skl2_k3_latent_value_expand_256(r->heads, kb, r->src, K3_LATENT_EXPAND_SHARED,
		1u, s, r->keys, r->ks_str, r->k_cnt, r->w, r->heads, r->out, r->vs_str,
		(uint64_t)r->heads * 128u, (uint64_t)128u);
}

#define K3ValExpand(ky, ks, sr, kc, wb, hd, vl, vs, s) \
	K3ValExpandGo(&(const K3ExpandReq){ (ky), (wb), (vl), (ks), (vs), 0u, 0u, 0u, (sr), (kc), (hd) }, (s))

static inline SparkGpuError K3PitchExpandGo(const K3ExpandReq *r, SparkGpuStream s)
{
	if ( !r->keys || !r->w || !r->out || !r->heads )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( (uintptr_t)r->out % 4u != 0u || r->h_pitch % 2u != 0u || r->k_pitch % 2u != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( r->h_pitch < 128u || r->k_pitch < (uint64_t)(r->heads - 1u) * r->h_pitch + 128u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( r->k_cnt == 0u )
		return SPARK_GPU_SUCCESS;
	const uint32_t kb = (r->k_cnt + K3_LATENT_EXPAND_KEYS - 1u) / K3_LATENT_EXPAND_KEYS;
	if ( kb > 65535u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return K3Skl2_k3_latent_value_expand_256(r->heads, kb, 1u, K3_LATENT_EXPAND_SHARED,
		1u, s, r->keys, (uint64_t)0u, r->k_cnt, r->w, r->heads, r->out,
		(uint64_t)0u, r->k_pitch, r->h_pitch);
}

#define K3PitchExpand(ky, kc, wb, hd, ou, kp, hp, s) \
	K3PitchExpandGo(&(const K3ExpandReq){ (ky), (wb), (ou), 0u, 0u, (kp), (hp), 0u, 1u, (kc), (hd) }, (s))

static inline SparkGpuError K3RopeBcastGo(const K3ExpandReq *r, SparkGpuStream s)
{
	if ( !r->keys || !r->out || !r->heads || (uintptr_t)r->out % 4u != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( r->rope_off % 2u != 0u || r->h_pitch % 2u != 0u || r->k_pitch % 2u != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( r->h_pitch < r->rope_off + 64u ||
		r->k_pitch < (uint64_t)(r->heads - 1u) * r->h_pitch + r->rope_off + 64u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( r->k_cnt == 0u )
		return SPARK_GPU_SUCCESS;
	return K3Skl2_k3_latent_rope_broadcast_256(r->k_cnt, 1u, 1u, 0u, 1u, s,
		r->keys, r->k_cnt, r->heads, r->out, r->k_pitch, r->h_pitch, r->rope_off);
}

#define K3RopeBcast(ky, kc, hd, ou, kp, hp, ro, s) \
	K3RopeBcastGo(&(const K3ExpandReq){ (ky), 0, (ou), 0u, 0u, (kp), (hp), (ro), 1u, (kc), (hd) }, (s))

typedef struct K3GatherReq {
	LmKvShardGatherView cache;
	const uint8_t *val;
	const uint16_t *q;
	const uint32_t *seq, *ctx, *pos;
	float *part;
	uint64_t ks_str, vs_str, ps_str;
	uint32_t sb, ps, src, hpr, rows;
	float sc;
} K3GatherReq;

static inline bool K3GatherValid(const K3GatherReq *r)
{
	if ( r->sb != 1152u || r->ps != 64u || !r->rows || !r->hpr ) return false;
	if ( (r->hpr % K3_EXPANDED_PREFILL_HEADS) != 0u ) return false;
	if ( !r->val || !r->q || !r->part || !r->pos ) return false;
	if ( !r->cache.keys || !r->cache.key_offset || !r->cache.key_context ) return false;
	if ( !SparkKvShardValid(r->cache.shard, r->ps) ||
		(r->cache.key_begin % K3_EXPANDED_PREFILL_TILE) != 0u ) return false;
	if ( !r->src || r->src > 65535u ||
		(uint64_t)r->cache.shard.rank + r->src > r->cache.shard.degree ) return false;
	if ( r->src > 1u && (!r->ks_str || !r->vs_str ||
		r->ps_str < (uint64_t)r->rows * r->hpr * 130u) ) return false;
	return (r->ks_str % 16u) == 0u && (r->vs_str % 16u) == 0u && (r->ps_str % 2u) == 0u;
}

static inline SparkGpuError K3ExpGatherGo(const K3GatherReq *r, SparkGpuStream s)
{
	K3_STATIC_ASSERT(sizeof(LmKvShardGatherView) == 88u && alignof(LmKvShardGatherView) == 8u,
		"expanded gather view ABI");
	if ( !K3GatherValid(r) )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return K3Skl2_k3_expanded_gather_prefill_256(
		(r->rows + K3_EXPANDED_PREFILL_ROWS - 1u) / K3_EXPANDED_PREFILL_ROWS,
		r->hpr / K3_EXPANDED_PREFILL_HEADS, r->src, K3_EXPANDED_PREFILL_SHARED, 1u, s,
		&r->cache, r->val, r->q, r->hpr, r->seq, r->ctx, r->pos, r->sc, r->part, r->rows,
		r->ks_str, r->vs_str, r->ps_str);
}

#define K3ExpGatherSrc(sb, ps, ca, sr, ks, vl, vs, qb, hp, sq, cx, rp, sc, pr, pst, rw, s) \
	K3ExpGatherGo(&(const K3GatherReq){ (ca), (vl), (qb), (sq), (cx), (rp), (pr), \
		(ks), (vs), (pst), (sb), (ps), (sr), (hp), (rw), (sc) }, (s))

#define K3ExpGather(sb, ps, ca, vl, qb, hp, sq, cx, rp, sc, pr, rw, s) \
	K3ExpGatherGo(&(const K3GatherReq){ (ca), (vl), (qb), (sq), (cx), (rp), (pr), \
		0u, 0u, 0u, (sb), (ps), 1u, (hp), (rw), (sc) }, (s))

typedef struct K3AttnPartReq {
	const uint16_t *q, *slots;
	const uint32_t *pos;
	float *send;
	uint64_t sp, ss;
	uint32_t heads, rows, kf, kc;
	float sc;
} K3AttnPartReq;

static inline SparkGpuError K3AttnPartGo(const K3AttnPartReq *r, SparkGpuStream s)
{
	if ( !r->rows || !r->heads || !r->kc )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( !r->q || !r->pos || !r->slots || !r->send )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( r->sp < (uint64_t)r->heads * 320u ||
		r->ss < (uint64_t)r->rows * LmGqaShardRecordFloats(r->heads, 128u, 1u) )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return K3Skl2_k3_attn_block_partial_192_128_256(
		(r->rows + K3_ATTN_BLOCK_QUERIES - 1u) / K3_ATTN_BLOCK_QUERIES, r->heads, 1u,
		K3_ATTN_BLOCK_SHARED, 1u, s, r->q, r->heads, r->pos, r->rows, r->slots, r->sp,
		r->kf, r->kc, r->sc, r->send);
}

#define K3AttnPartial(qb, hd, rp, rw, sl, sp, kf, kc, sc, sn, ss, s) \
	K3AttnPartGo(&(const K3AttnPartReq){ (qb), (sl), (rp), (sn), (sp), (ss), \
		(hd), (rw), (kf), (kc), (sc) }, (s))
