#pragma once
#include "inference/kernels/attn_prefill.h"
#include "inference/kernels/attn_shard.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define LM_LATENT_SHARD_PREFILL_MIN_ROWS 17u
#define LM_LATENT_SHARD_QUERIES 32u
#define LM_LATENT_SHARD_ROW_PAD 16u
#define LM_LATENT_SHARD_PREFILL_THREADS ((LM_PREFILL_ATTN_WARPS + 1u) * 32u)
#define LM_LATENT_SHARD_REG_STEPS 11u
#define LM_LATENT_SHARD_SMEM_STEPS_SPARSE 2u
#define LM_LATENT_SHARD_SMEM_BYTES_SPARSE (LM_LATENT_SHARD_SMEM_STEPS_SPARSE * 4u * 32u * 16u)
#define LM_LATENT_SHARD_SMEM_STEP_BYTES (4u * 32u * 16u)
#define LM_LATENT_SHARD_COOP_CHUNK_TILES 1u
#define LM_LATENT_SHARD_COOP_MAX_SPLITS 16u
#define LM_LATENT_SHARD_DEVICES 64u

typedef struct LmLatentShardSelection
{
	const uint32_t *selected_positions, *split_positions, *split_offsets, *fork_positions, *slot_offsets;
	uint32_t selected_count, dense_limit, record_heads, record_copies, empty_rows, padded_heads;
	float *coop_partials; uint32_t *coop_done, coop_chunk_tiles;
} LmLatentShardSelection;

static inline LmLatentShardSelection LmLatentShardDenseC(uint32_t hpr, const uint32_t *fp, const uint32_t *so) { LmLatentShardSelection s = {0,0,0,fp,so,0u,0u,hpr,1u,0u,0u,0,0,0u}; return s; }
static inline uint64_t LmLatentShardListBytes(uint32_t n) { return ((uint64_t)n + LM_LATENT_SHARD_THREADS) * sizeof(uint32_t); }
static inline uint32_t LmLatentShardPrefillSharedBytesC(uint32_t dim) { return 2u * 32u * dim * 2u + 2048u * 4u + 2560u + 256u * 4u; }
static inline uint32_t LmLatentShardDecodeSplits(uint32_t r) { return r >= 16u ? 1u : 16u / r; }
static inline uint64_t LmLatentShardDecodeSplitFloats(uint32_t r, uint32_t th, uint32_t lat) { return (uint64_t)LmLatentShardDecodeSplits(r) * r * th * LM_LATENT_SHARD_RECORD_FLOATS(lat); }

static inline uint32_t LmLatentShardPrefillMultiprocessors(void)
{
	static uint32_t known[LM_LATENT_SHARD_DEVICES]; int dev = 0, cnt = 0;
	if ( SparkGpuGetDevice(&dev) != SPARK_GPU_SUCCESS || dev < 0 ) return 1u;
	if ( (uint32_t)dev < LM_LATENT_SHARD_DEVICES && known[dev] != 0u ) return known[dev];
	if ( SparkGpuDeviceGetAttribute(&cnt, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != SPARK_GPU_SUCCESS || cnt < 1 ) return 1u;
	if ( (uint32_t)dev < LM_LATENT_SHARD_DEVICES ) known[dev] = (uint32_t)cnt;
	return (uint32_t)cnt;
}

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmLatentShardPrefillRowsLaunchC(uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, uint32_t rpb, LmKvAnyView cache, const uint16_t *q, uint64_t qrs, uint32_t hpr, uint32_t th, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rpos, float sc, float *pt, uint64_t prs, uint32_t rows, uint32_t spl, uint64_t sstr, SparkGpuStream sm, LmLatentShardSelection sel)
{
	const uint32_t bh = LM_LATENT_SHARD_QUERIES / rpb, unsp = sel.selected_positions != 0 && sel.split_positions == 0 ? 1u : 0u;
	const uint64_t sh = (uint64_t)LmLatentShardPrefillSharedBytesC(lat + rope) + (unsp != 0u ? (uint64_t)(sel.selected_count + 32u) * 4u : 0u);
	if ( rows == 0u || hpr == 0u || q == 0 || pt == 0 || rpos == 0 || th == 0u || (sel.padded_heads != 0u ? rpb != 1u || sel.padded_heads != th || th >= bh : (th % bh) != 0u) ||
		sel.record_heads == 0u || sel.record_copies == 0u || th % sel.record_heads != 0u || (sel.fork_positions == 0) != (sel.slot_offsets == 0) || (sel.fork_positions != 0 && rpb != 1u) ||
		(sel.selected_positions != 0 && (rpb != 1u || (spl != 1u && sel.coop_partials == 0) || (sel.split_positions == 0) != (sel.split_offsets == 0))) ||
		(sel.coop_partials != 0 && (sel.coop_done == 0 || sel.coop_chunk_tiles == 0u || rpb != 1u || spl > LM_LATENT_SHARD_COOP_MAX_SPLITS)) ||
		sh > LM_PREFILL_ATTN_SHARED_LIMIT || SparkKvShardValid(cache.shard, ps) == 0u || qrs < (uint64_t)rows * hpr * (lat + rope) || prs < (uint64_t)rows * sel.record_heads * LM_LATENT_SHARD_RECORD_FLOATS(lat) || (prs % 2u) != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	const uint32_t blks = (rows + rpb - 1u) / rpb, grps = sel.padded_heads != 0u ? 1u : th / bh;
	return rope == 64u ? AttnSharedSkl2_sh_attn_latent_prefill_512_64(grps, blks, spl, (size_t)sh, 1u, sm, &cache, q, qrs, hpr, seq, ctx, rpos, sc, pt, prs, rows, spl, sstr, &sel, rpb, ps, pb, sb)
		: AttnSharedSkl2_sh_attn_latent_prefill_512_0(grps, blks, spl, (size_t)sh, 1u, sm, &cache, q, qrs, hpr, seq, ctx, rpos, sc, pt, prs, rows, spl, sstr, &sel, rpb, ps, pb, sb);
}

static inline SparkGpuError LmLatentShardSplitLaunchC(uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache, const uint16_t *q, uint64_t qrs, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rpos, float sc, float *spt, uint64_t scap, float *pt, uint64_t prs, uint32_t rows, uint32_t spl, SparkGpuStream sm, const uint32_t *fp, const uint32_t *so)
{
	const uint32_t th = hpr * cache.shard.degree; const uint64_t rf = (uint64_t)spl * th * LM_LATENT_SHARD_RECORD_FLOATS(lat);
	if ( rows == 0u || spl == 0u || th == 0u || th % LM_LATENT_SHARD_QUERIES != 0u ) SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( spl == 1u ) return LmLatentShardPrefillRowsLaunchC(ps, pb, sb, lat, rope, 1u, cache, q, qrs, hpr, th, seq, ctx, rpos, sc, pt, prs, rows, 1u, 0u, sm, LmLatentShardDenseC(hpr, fp, so));
	if ( spt == 0 || scap < rf ) SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	uint32_t ch = scap / rf < rows ? (uint32_t)(scap / rf) : rows;
	for ( uint32_t f = 0u, cnt = 0u; f < rows; f += cnt )
	{
		cnt = rows - f < ch ? rows - f : ch;
		const uint64_t srs = (uint64_t)cnt * hpr * LM_LATENT_SHARD_RECORD_FLOATS(lat), sstr = (uint64_t)cache.shard.degree * srs, rec = (uint64_t)f * hpr;
		SparkGpuError e = LmLatentShardPrefillRowsLaunchC(ps, pb, sb, lat, rope, 1u, cache, q + rec * (lat + rope), qrs, hpr, th, seq + f, ctx, rpos + f, sc, spt, srs, cnt, spl, sstr, sm, LmLatentShardDenseC(hpr, fp != 0 ? fp + f : 0, so != 0 ? so + f : 0));
		if ( e == SPARK_GPU_SUCCESS ) e = AttnSharedSkl2_sh_attn_latent_split_merge_256(cnt, th, 1u, 0u, 1u, sm, spt, srs, sstr, spl, pt + rec * LM_LATENT_SHARD_RECORD_FLOATS(lat), prs, hpr, lat);
		if ( e != SPARK_GPU_SUCCESS ) return e;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError LmLatentShardDecodeLaunchC(uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache, const uint16_t *q, uint64_t qrs, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rpos, float sc, float *spt, uint64_t scap, float *pt, uint64_t prs, uint32_t rows, SparkGpuStream sm)
{
	const uint32_t th = hpr * cache.shard.degree, spl = rows != 0u ? LmLatentShardDecodeSplits(rows) : 1u;
	if ( rows == 0u || rows >= LM_LATENT_SHARD_PREFILL_MIN_ROWS || th % LM_LATENT_SHARD_QUERIES != 0u || (spl > 1u && (spt == 0 || scap < LmLatentShardDecodeSplitFloats(rows, th, lat))) ) SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return LmLatentShardSplitLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, seq, ctx, rpos, sc, spt, scap, pt, prs, rows, spl, sm, 0, 0);
}

static inline SparkGpuError LmLatentGatherPrefillLaunchC(uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache, const uint16_t *q, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rpos, float sc, float *pt, uint32_t rows, SparkGpuStream sm)
{
	const uint32_t rpb = (hpr % 32u == 0u) ? 1u : (hpr % 16u == 0u) ? 2u : (hpr % 8u == 0u) ? 4u : (hpr % 4u == 0u) ? 8u : (hpr % 2u == 0u) ? 16u : 32u;
	return LmLatentShardPrefillRowsLaunchC(ps, pb, sb, lat, rope, rpb, cache, q, (uint64_t)rows * hpr * (lat + rope), hpr, hpr, seq, ctx, rpos, sc, pt, (uint64_t)rows * hpr * LM_LATENT_SHARD_RECORD_FLOATS(lat), rows, 1u, 0u, sm, LmLatentShardDenseC(hpr, 0, 0));
}

static inline SparkGpuError LmLatentShardAttendHeadsLaunchC(uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache, const uint16_t *q, uint64_t qrs, uint32_t hpr, uint32_t th, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rpos, const uint32_t *spos, uint32_t scnt, uint32_t dlim, float sc, float *pt, uint64_t prs, uint32_t rh, uint32_t rc, uint32_t rows, SparkGpuStream sm, const uint32_t *splp, const uint32_t *splo, uint32_t hpbl, const uint32_t *fp, const uint32_t *so)
{
	const uint64_t list = spos != 0 && splp == 0 ? LmLatentShardListBytes(scnt) : 0u; const uint32_t pad = th < LM_LATENT_SHARD_QUERIES ? th : 0u; (void)hpbl;
	if ( th % LM_LATENT_SHARD_QUERIES != 0u && pad == 0u ) LM_GPU_REFUSE("shard prefill attention: %u heads over all ranks; expected < %u or multiple of %u\n", th, LM_LATENT_SHARD_QUERIES, LM_LATENT_SHARD_QUERIES);
	if ( rpos == 0 || (prs % 2u) != 0u ) LM_GPU_REFUSE("shard prefill attention: needs each row's position and an even partial stride (got %llu)\n", (unsigned long long)prs);
	if ( LmLatentShardPrefillSharedBytesC(lat + rope) + list > LM_PREFILL_ATTN_SHARED_LIMIT ) LM_GPU_REFUSE("shard prefill attention: %u selected positions exceed shared memory limit %u\n", scnt, LM_PREFILL_ATTN_SHARED_LIMIT);
	const LmLatentShardSelection sel = { spos, splp, splo, fp, so, scnt, dlim, rh, rc, 1u, pad, 0, 0, 0u };
	return LmLatentShardPrefillRowsLaunchC(ps, pb, sb, lat, rope, 1u, cache, q, qrs, hpr, th, seq, ctx, rpos, sc, pt, prs, rows, 1u, 0u, sm, sel);
}

static inline SparkGpuError LmLatentShardAttendCoopLaunchC(uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache, const uint16_t *q, uint64_t qrs, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rpos, const uint32_t *spos, uint32_t scnt, uint32_t dlim, float sc, float *cp, uint64_t ccap, uint32_t *cd, uint32_t cde, float *pt, uint64_t prs, uint32_t rows, SparkGpuStream sm, const uint32_t *fp, const uint32_t *so, uint32_t cct)
{
	const uint32_t th = hpr * cache.shard.degree, gr = th < LM_LATENT_SHARD_QUERIES ? 1u : th / LM_LATENT_SHARD_QUERIES, pad = th < LM_LATENT_SHARD_QUERIES ? th : 0u;
	const uint64_t rf = (uint64_t)gr * LM_LATENT_SHARD_COOP_MAX_SPLITS * LM_LATENT_SHARD_QUERIES * LM_LATENT_SHARD_RECORD_FLOATS(lat);
	if ( rows == 0u || th == 0u || (th >= LM_LATENT_SHARD_QUERIES && th % LM_LATENT_SHARD_QUERIES != 0u) ) SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( cp == 0 || cd == 0 || cct == 0u || ccap < rf || cde < gr )
		return LmLatentShardAttendHeadsLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, th, seq, ctx, rpos, spos, scnt, dlim, sc, pt, prs, hpr, 1u, rows, sm, 0, 0, 4u, fp, so);
	const uint32_t bp = (uint32_t)(ccap / rf < rows ? ccap / rf : rows), bd = cde / gr < rows ? cde / gr : rows, ch = bp < bd ? bp : bd;
	for ( uint32_t f = 0u; f < rows; f += ch )
	{
		const uint32_t cnt = rows - f < ch ? rows - f : ch; const uint64_t rec = (uint64_t)f * hpr;
		const LmLatentShardSelection sel = { spos != 0 ? spos + (uint64_t)f * scnt : 0, 0, 0, fp != 0 ? fp + f : 0, so != 0 ? so + f : 0, scnt, dlim, hpr, 1u, 1u, pad, cp, cd, cct };
		SparkGpuError e = LmLatentShardPrefillRowsLaunchC(ps, pb, sb, lat, rope, 1u, cache, q + rec * (lat + rope), qrs, hpr, th, seq + f, ctx, rpos + f, sc, pt + rec * LM_LATENT_SHARD_RECORD_FLOATS(lat), prs, cnt, LM_LATENT_SHARD_COOP_MAX_SPLITS, 0u, sm, sel);
		if ( e != SPARK_GPU_SUCCESS ) return e;
	}
	return SPARK_GPU_SUCCESS;
}
#endif
