#pragma once
#include "inference/kernels/head_skl2.h"
#include "inference/kernels/norm_skl2.h"
#include "inference/kernels/stage_head_shape.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_head_screen.h"
#include "sparkpipe/spark_lm_certified_launch.h"
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

static inline uint32_t LmStageEmbedGridX(const uint16_t *w, const uint16_t *h, uint32_t hid)
{ uint32_t items = (((hid & 7u) == 0u) && LmIsAligned16(w) && LmIsAligned16(h)) ? (hid >> 3u) : hid; return (items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS; }

static inline int32_t LmStageEmbedding(const uint16_t *w, const uint32_t *t, uint16_t *h, uint32_t r, uint32_t hid, uint32_t voff, uint32_t vrows, SparkGpuStream s)
{ return HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_embedding_lookup_pdl_bf16x8, LmStageEmbedGridX(w, h, hid), r, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(w), SG_P(t), SG_P(h), SG_U32(hid), SG_U32(voff), SG_U32(vrows)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH; }

static inline int32_t LmStageEmbeddingAlias(const uint16_t *w, const uint32_t *t, uint16_t *h, uint32_t r, uint32_t hid, uint32_t voff, uint32_t vrows, uint32_t af, uint32_t ac, uint32_t ar, SparkGpuStream s)
{ return HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_embedding_alias_pdl_bf16x8, LmStageEmbedGridX(w, h, hid), r, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(w), SG_P(t), SG_P(h), SG_U32(hid), SG_U32(voff), SG_U32(vrows), SG_U32(af), SG_U32(ac), SG_U32(ar)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH; }

static inline int32_t LmStageEmbeddingWhole(const uint16_t *w, const uint32_t *t, uint16_t *h, uint32_t r, uint32_t hid, uint32_t voc, uint32_t af, uint32_t ac, uint32_t ar, SparkGpuStream s)
{ return HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_embedding_whole_pdl_bf16x8, LmStageEmbedGridX(w, h, hid), r, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(w), SG_P(t), SG_P(h), SG_U32(hid), SG_U32(voc), SG_U32(af), SG_U32(ac), SG_U32(ar)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH; }

typedef struct LmStageHeadRows { const uint16_t *hidden_bf16; uint16_t *normed_bf16; const void *norm_weight, *head_weight; uint32_t hidden; float epsilon; uint32_t norm_f32, norm_round_first, prenormed, vocab_slice_rows, rank_offset; float *candidate_score; uint32_t *candidate_token, *output_token; float *output_score; } LmStageHeadRows;
typedef struct LmStageHeadCertified { const uint8_t *payload; const float *scale, *norm; void *scratch; uint32_t *candidates, *screened; } LmStageHeadCertified;

static inline SparkGpuError LmStageRmsNormDispatch(uint32_t nf32, uint32_t rnd, uint32_t r, SparkGpuStream s, const uint16_t *in, const void *w, uint16_t *out, uint32_t dim, float eps)
{
	const SparkGpuArg a[8] = { SG_P(in), SG_P(0), SG_P(w), SG_P(0), SG_P(out), SG_U32(dim), SG_U32(dim), SG_F32(eps) };
	const uint32_t id = nf32 != 0u ? (rnd != 0u ? NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 : NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8)
		: (rnd != 0u ? NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 : NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8);
	NormSkl2CheckArgs(NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8, a, 8u); NormSkl2CheckArgs(NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8, a, 8u);
	NormSkl2CheckArgs(NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8, a, 8u); NormSkl2CheckArgs(NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8, a, 8u);
	return NormSkl2LaunchArgs(id, r, 1u, 1u, 256u, 1u, 0u, s, a, 8u);
}

static inline SparkGpuError LmStageHeadLogitsRows(uint32_t r, uint32_t voc, SparkGpuStream s, const uint16_t *n, const uint16_t *hw, float *lg, uint32_t hid, uint32_t ls)
{ return NORM_SKL2_LAUNCH(1u, NORMSKL2_head_logits_rows_pdl_bf16, (voc + 127u) / 128u, r, 256u, 0u, s, SG_P(n), SG_P(hw), SG_P(lg), SG_U32(r), SG_U32(hid), SG_U32(voc), SG_U32(ls)); }

static inline int32_t LmStageNormRowsPtr(const LmStageHeadRows *h, uint32_t r, SparkGpuStream s)
{ return h->prenormed != 0u ? (h->normed_bf16 == h->hidden_bf16 ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE) : (LmStageRmsNormDispatch(h->norm_f32, h->norm_round_first, r, s, h->hidden_bf16, h->norm_weight, h->normed_bf16, h->hidden, h->epsilon) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH); }

static inline int32_t LmStageHeadSlicePtr(const LmStageHeadRows *h, uint32_t r, SparkGpuStream s)
{
	const uint32_t tiles = (h->vocab_slice_rows + LM_STAGE_HEAD_TILE - 1u) / LM_STAGE_HEAD_TILE;
	if ( LmStageNormRowsPtr(h, r, s) != LM_LAUNCH_OK ||
		NORM_SKL2_LAUNCH(1u, NORMSKL2_head_candidate_256_1024_pdl_bf16, tiles, r, 256u, 0u, s, SG_P(h->normed_bf16), SG_P(h->head_weight), SG_P(0), SG_P(h->candidate_score), SG_P(h->candidate_token), SG_U32(r), SG_U32(h->hidden), SG_U32(h->vocab_slice_rows)) != SPARK_GPU_SUCCESS ||
		NORM_SKL2_LAUNCH(1u, NORMSKL2_head_commit_argmax_pdl_f32, r, 1u, 256u, 0u, s, SG_P(h->candidate_score), SG_P(h->candidate_token), SG_U32(tiles), SG_P(h->output_token), SG_P(h->output_score), SG_U32(r)) != SPARK_GPU_SUCCESS ) return LM_LAUNCH_ERR_LAUNCH;
	if ( h->rank_offset == 0u || r == 0u ) return LM_LAUNCH_OK;
	return HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_head_rank_token_pdl_u32, 1u, r, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(h->output_token), SG_U32(r), SG_U32(h->rank_offset)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmStageSoftcap(float *v, uint64_t n, float cap, float sc, SparkGpuStream s)
{
	if ( (cap == 0.0f && sc == 0.0f) || n == 0u ) return LM_LAUNCH_OK;
	uint64_t b = ((LmIsAligned16(v) ? ((n + 3u) >> 2u) : n) + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS;
	return HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_softcap_pdl_f32, (uint32_t)(b < 4096u ? b : 4096u), 1u, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(v), SG_U64(n), SG_F32(cap), SG_F32(sc)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmHeadFusedB1(
	const LmStageHeadRows *h, const LmStageHeadCertified *c, SparkGpuStream s)
{
	if ( h->prenormed == 0u && (h->norm_f32 == 0u || ((uintptr_t)h->norm_weight & 31u) != 0u) )
		return -1;
	if ( h->hidden == 0u || h->hidden > 8192u || (h->hidden & 255u) != 0u )
		return -1;
	const void *src = h->prenormed != 0u ? h->normed_bf16 : h->hidden_bf16;
	if ( (((uintptr_t)src | (uintptr_t)h->normed_bf16) & 15u) != 0u )
		return -1;
	const SlmFp8FusedArgs fa = {
		s, src, h->prenormed != 0u ? 0 : h->norm_weight, h->normed_bf16, h->head_weight,
		c->payload, c->scale, c->norm, c->scratch, c->candidates, c->screened,
		h->output_token, h->output_score, h->rank_offset, h->vocab_slice_rows,
		h->hidden, h->norm_round_first, h->epsilon
	};
	return SparkHeadFused(&fa) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmStageHeadCertifiedSlicePtr(const LmStageHeadRows *h, const LmStageHeadCertified *c, uint32_t r, SparkGpuStream s)
{
	if ( h->hidden_bf16 == 0 || h->normed_bf16 == 0 || (h->norm_weight == 0 && h->prenormed == 0u) || h->head_weight == 0 || h->output_token == 0 || h->output_score == 0 || c->payload == 0 || c->scale == 0 || c->norm == 0 || c->scratch == 0 || c->candidates == 0 || c->screened == 0 ) return LM_LAUNCH_ERR_SHAPE;
	if ( r == 1u )
	{
		int32_t fr = LmHeadFusedB1(h, c, s);
		if ( fr >= 0 )
			return fr;
	}
	if ( LmStageNormRowsPtr(h, r, s) != LM_LAUNCH_OK ) return LM_LAUNCH_ERR_LAUNCH;
	return SparkLmHostLaunchHeadCertifiedFp8RowsWithScore(s, h->normed_bf16, h->head_weight, c->payload, c->scale, c->norm, c->scratch, c->candidates, c->screened, h->output_token, h->output_score, h->rank_offset, r, h->vocab_slice_rows, h->hidden) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmStageMaxlocPack(const float *sc, const uint32_t *t, uint64_t *ml, uint32_t r, SparkGpuStream s)
{ return r == 0u ? LM_LAUNCH_OK : (HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_maxloc_pack_pdl_f32_u32, 1u, r, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(sc), SG_P(t), SG_P(ml), SG_U32(r)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH); }
static inline int32_t LmStageMaxlocUnpack(const uint64_t *ml, uint32_t *t, float *sc, uint32_t r, SparkGpuStream s)
{ return r == 0u ? LM_LAUNCH_OK : (HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_maxloc_unpack_pdl_u64, 1u, r, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(ml), SG_P(t), SG_P(sc), SG_U32(r)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH); }
static inline int32_t LmStageLastRowsGather(const uint32_t *rb, const uint32_t *ri, const uint16_t *h, uint16_t *o, uint32_t seq, uint32_t hid, SparkGpuStream s)
{ return HEAD_SKL2_LAUNCH(0u, HEADSKL2_stage_last_rows_gather_pdl_bf16x8, seq, 1u, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(rb), SG_P(ri), SG_P(h), SG_P(o), SG_U32(hid)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH; }
static inline int32_t LmStageLastRowsScatter(const uint32_t *rb, const uint32_t *ri, const uint32_t *t, const float *sc, uint32_t *ot, float *os, uint32_t seq, SparkGpuStream s)
{ return HEAD_SKL2_LAUNCH(0u, HEADSKL2_stage_last_rows_scatter_pdl_u32_f32, (seq + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS, 1u, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(rb), SG_P(ri), SG_P(t), SG_P(sc), SG_P(ot), SG_P(os), SG_U32(seq)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH; }
static inline int32_t LmStageRowsGather(const uint32_t *ri, const uint16_t *h, uint16_t *o, uint32_t r, uint32_t hid, SparkGpuStream s)
{ return HEAD_SKL2_LAUNCH(0u, HEADSKL2_stage_rows_gather_pdl_bf16x8, r, 1u, LM_STAGE_HEAD_THREADS, 0u, s, SG_P(ri), SG_P(h), SG_P(o), SG_U32(hid)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH; }
