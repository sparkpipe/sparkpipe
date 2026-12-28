#pragma once

#include "inference/kernels/head_skl2.h"
#include "inference/kernels/norm_skl2.h"
#include "inference/kernels/stage_head_shape.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_head_screen.h"
#include "sparkpipe/spark_lm_certified_launch.h"
#include <stdint.h>

static inline uint32_t LmEmbedGridX(const uint16_t *w, const uint16_t *h, uint32_t hid)
{
	const uint32_t vec = ((hid & 7u) == 0u) && LmIsAligned16(w) && LmIsAligned16(h) ? 1u : 0u;
	const uint32_t items = vec != 0u ? (hid >> 3u) : hid;
	return (items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS;
}

#define LmStageEmbedGridX LmEmbedGridX

typedef struct LmStageEmbedReq
{
	const uint16_t *weight;
	const uint32_t *tokens;
	uint16_t *hidden_bf16;
	uint32_t rows;
	uint32_t hidden;
	uint32_t vocab_off;
	uint32_t vocab_rows;
	uint32_t alias_first;
	uint32_t alias_count;
	uint32_t alias_row;
	SparkGpuStream stream;
} LmStageEmbedReq;

static inline int32_t LmEmbedRun(const LmStageEmbedReq *q, uint32_t mode)
{
	const uint32_t gx = LmEmbedGridX(q->weight, q->hidden_bf16, q->hidden);
	SparkGpuError err;
	if ( mode == 0u )
		err = HEAD_SKL2_LAUNCH(
			1u, HEADSKL2_stage_embedding_lookup_pdl_bf16x8, gx, q->rows, LM_STAGE_HEAD_THREADS, 0u, q->stream,
			SG_P(q->weight), SG_P(q->tokens), SG_P(q->hidden_bf16),
			SG_U32(q->hidden), SG_U32(q->vocab_off), SG_U32(q->vocab_rows));
	else if ( mode == 1u )
		err = HEAD_SKL2_LAUNCH(
			1u, HEADSKL2_stage_embedding_alias_pdl_bf16x8, gx, q->rows, LM_STAGE_HEAD_THREADS, 0u, q->stream,
			SG_P(q->weight), SG_P(q->tokens), SG_P(q->hidden_bf16), SG_U32(q->hidden), SG_U32(q->vocab_off),
			SG_U32(q->vocab_rows), SG_U32(q->alias_first), SG_U32(q->alias_count), SG_U32(q->alias_row));
	else
		err = HEAD_SKL2_LAUNCH(
			1u, HEADSKL2_stage_embedding_whole_pdl_bf16x8, gx, q->rows, LM_STAGE_HEAD_THREADS, 0u, q->stream,
			SG_P(q->weight), SG_P(q->tokens), SG_P(q->hidden_bf16), SG_U32(q->hidden), SG_U32(q->vocab_rows),
			SG_U32(q->alias_first), SG_U32(q->alias_count), SG_U32(q->alias_row));
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageEmbedding(w_, t_, h_, r_, hid_, voff_, vrows_, s_) \
	LmEmbedRun(&(const LmStageEmbedReq){ (w_), (t_), (h_), (r_), (hid_), (voff_), (vrows_), 0u, 0u, 0u, (s_) }, 0u)

#define LmStageEmbeddingAlias(w_, t_, h_, r_, hid_, voff_, vrows_, af_, ac_, ar_, s_) \
	LmEmbedRun(&(const LmStageEmbedReq){ \
		(w_), (t_), (h_), (r_), (hid_), (voff_), (vrows_), (af_), (ac_), (ar_), (s_) }, 1u)

#define LmStageEmbeddingWhole(w_, t_, h_, r_, hid_, voc_, af_, ac_, ar_, s_) \
	LmEmbedRun(&(const LmStageEmbedReq){ \
		(w_), (t_), (h_), (r_), (hid_), 0u, (voc_), (af_), (ac_), (ar_), (s_) }, 2u)

typedef struct LmStageHeadRows
{
	const uint16_t *hidden_bf16;
	uint16_t *normed_bf16;
	const void *norm_weight;
	const void *head_weight;
	uint32_t hidden;
	float epsilon;
	uint32_t norm_f32;
	uint32_t norm_round_first;
	uint32_t prenormed;
	uint32_t vocab_slice_rows;
	uint32_t rank_offset;
	float *candidate_score;
	uint32_t *candidate_token;
	uint32_t *output_token;
	float *output_score;
} LmStageHeadRows;

typedef struct LmStageHeadCertified
{
	const uint8_t *payload;
	const float *scale;
	const float *norm;
	void *scratch;
	uint32_t *candidates;
	uint32_t *screened;
} LmStageHeadCertified;

typedef struct LmRmsNormReq
{
	uint32_t nf32;
	uint32_t rnd;
	uint32_t rows;
	SparkGpuStream stream;
	const uint16_t *in_bf16;
	const void *weight;
	uint16_t *out_bf16;
	uint32_t dim;
	float eps;
} LmRmsNormReq;

static inline SparkGpuError LmRmsNormRun(const LmRmsNormReq *q)
{
	const SparkGpuArg a[8] = {
		SG_P(q->in_bf16), SG_P(0), SG_P(q->weight), SG_P(0),
		SG_P(q->out_bf16), SG_U32(q->dim), SG_U32(q->dim), SG_F32(q->eps)
	};
	uint32_t id = q->rnd != 0u
		? NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8
		: NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8;
	if ( q->nf32 != 0u )
		id = q->rnd != 0u
			? NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8
			: NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8;
	NormSkl2CheckArgs(NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8, a, 8u);
	NormSkl2CheckArgs(NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8, a, 8u);
	NormSkl2CheckArgs(NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8, a, 8u);
	NormSkl2CheckArgs(NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8, a, 8u);
	return NormSkl2LaunchArgs(id, q->rows, 1u, 1u, 256u, 1u, 0u, q->stream, a, 8u);
}

#define LmStageRmsNormDispatch(nf_, rn_, r_, s_, in_, w_, out_, dm_, ep_) \
	LmRmsNormRun(&(const LmRmsNormReq){ (nf_), (rn_), (r_), (s_), (in_), (w_), (out_), (dm_), (ep_) })

typedef struct LmStageHeadLogitsReq
{
	uint32_t rows;
	uint32_t vocab;
	SparkGpuStream stream;
	const uint16_t *normed;
	const uint16_t *head_weight;
	float *logits;
	uint32_t hidden;
	uint32_t stride;
} LmStageHeadLogitsReq;

static inline SparkGpuError LmStageHeadLogitsRun(const LmStageHeadLogitsReq *q)
{
	return NORM_SKL2_LAUNCH(
		1u, NORMSKL2_head_logits_rows_pdl_bf16, (q->vocab + 127u) / 128u, q->rows, 256u, 0u, q->stream,
		SG_P(q->normed), SG_P(q->head_weight), SG_P(q->logits),
		SG_U32(q->rows), SG_U32(q->hidden), SG_U32(q->vocab), SG_U32(q->stride));
}

#define LmStageHeadLogitsRows(r_, voc_, s_, n_, hw_, lg_, hid_, ls_) \
	LmStageHeadLogitsRun(&(const LmStageHeadLogitsReq){ (r_), (voc_), (s_), (n_), (hw_), (lg_), (hid_), (ls_) })

static inline int32_t LmNormRowsPtr(const LmStageHeadRows *h, uint32_t r, SparkGpuStream s)
{
	if ( h->prenormed != 0u )
		return h->normed_bf16 == h->hidden_bf16 ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	const SparkGpuError err = LmStageRmsNormDispatch(
		h->norm_f32, h->norm_round_first, r, s,
		h->hidden_bf16, h->norm_weight, h->normed_bf16, h->hidden, h->epsilon);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageNormRowsPtr LmNormRowsPtr

static inline int32_t LmHeadSlicePtr(const LmStageHeadRows *h, uint32_t r, SparkGpuStream s)
{
	const uint32_t tiles = (h->vocab_slice_rows + LM_STAGE_HEAD_TILE - 1u) / LM_STAGE_HEAD_TILE;
	if ( LmNormRowsPtr(h, r, s) != LM_LAUNCH_OK )
		return LM_LAUNCH_ERR_LAUNCH;
	const SparkGpuError cand_err = NORM_SKL2_LAUNCH(
		1u, NORMSKL2_head_candidate_256_1024_pdl_bf16, tiles, r, 256u, 0u, s,
		SG_P(h->normed_bf16), SG_P(h->head_weight), SG_P(0),
		SG_P(h->candidate_score), SG_P(h->candidate_token),
		SG_U32(r), SG_U32(h->hidden), SG_U32(h->vocab_slice_rows));
	const SparkGpuError commit_err = cand_err == SPARK_GPU_SUCCESS
		? NORM_SKL2_LAUNCH(
			1u, NORMSKL2_head_commit_argmax_pdl_f32, r, 1u, 256u, 0u, s,
			SG_P(h->candidate_score), SG_P(h->candidate_token), SG_U32(tiles),
			SG_P(h->output_token), SG_P(h->output_score), SG_U32(r))
		: cand_err;
	if ( commit_err != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	if ( h->rank_offset == 0u || r == 0u )
		return LM_LAUNCH_OK;
	const SparkGpuError rank_err = HEAD_SKL2_LAUNCH(
		1u, HEADSKL2_stage_head_rank_token_pdl_u32, 1u, r, LM_STAGE_HEAD_THREADS, 0u, s,
		SG_P(h->output_token), SG_U32(r), SG_U32(h->rank_offset));
	return rank_err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageHeadSlicePtr LmHeadSlicePtr

static inline int32_t LmStageSoftcap(float *v, uint64_t n, float cap, float sc, SparkGpuStream s)
{
	if ( (cap == 0.0f && sc == 0.0f) || n == 0u )
		return LM_LAUNCH_OK;
	const uint64_t items = LmIsAligned16(v) ? ((n + 3u) >> 2u) : n;
	const uint64_t b = (items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS;
	const uint32_t gx = (uint32_t)(b < 4096u ? b : 4096u);
	const SparkGpuError err = HEAD_SKL2_LAUNCH(
		1u, HEADSKL2_stage_softcap_pdl_f32, gx, 1u, LM_STAGE_HEAD_THREADS, 0u, s,
		SG_P(v), SG_U64(n), SG_F32(cap), SG_F32(sc));
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmHeadFusedBatch(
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
	return SparkHeadFused(&fa) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t LmCertRowsReady(const LmStageHeadRows *h)
{
	if ( h->hidden_bf16 == 0 || h->normed_bf16 == 0 || h->head_weight == 0 )
		return 0u;
	if ( h->prenormed == 0u && h->norm_weight == 0 )
		return 0u;
	return h->output_token != 0 && h->output_score != 0 ? 1u : 0u;
}

static inline uint32_t LmCertPackReady(const LmStageHeadCertified *c)
{
	if ( c->payload == 0 || c->scale == 0 || c->norm == 0 )
		return 0u;
	return c->scratch != 0 && c->candidates != 0 && c->screened != 0 ? 1u : 0u;
}

static inline int32_t LmCertSlicePtr(
	const LmStageHeadRows *h, const LmStageHeadCertified *c, uint32_t r, SparkGpuStream s)
{
	if ( LmCertRowsReady(h) == 0u || LmCertPackReady(c) == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( r == 1u )
	{
		const int32_t fr = LmHeadFusedBatch(h, c, s);
		if ( fr >= 0 )
			return fr;
	}
	if ( LmNormRowsPtr(h, r, s) != LM_LAUNCH_OK )
		return LM_LAUNCH_ERR_LAUNCH;
	const SparkGpuError err = SparkLmHostLaunchHeadCertifiedFp8RowsWithScore(
		s, h->normed_bf16, h->head_weight, c->payload, c->scale, c->norm,
		c->scratch, c->candidates, c->screened, h->output_token, h->output_score,
		h->rank_offset, r, h->vocab_slice_rows, h->hidden);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageHeadCertifiedSlicePtr LmCertSlicePtr

static inline int32_t LmMaxlocPack(
	const float *sc, const uint32_t *t, uint64_t *ml, uint32_t r, SparkGpuStream s)
{
	if ( r == 0u )
		return LM_LAUNCH_OK;
	const SparkGpuError err = HEAD_SKL2_LAUNCH(
		1u, HEADSKL2_stage_maxloc_pack_pdl_f32_u32, 1u, r, LM_STAGE_HEAD_THREADS, 0u, s,
		SG_P(sc), SG_P(t), SG_P(ml), SG_U32(r));
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageMaxlocPack LmMaxlocPack

static inline int32_t LmMaxlocUnpack(
	const uint64_t *ml, uint32_t *t, float *sc, uint32_t r, SparkGpuStream s)
{
	if ( r == 0u )
		return LM_LAUNCH_OK;
	const SparkGpuError err = HEAD_SKL2_LAUNCH(
		1u, HEADSKL2_stage_maxloc_unpack_pdl_u64, 1u, r, LM_STAGE_HEAD_THREADS, 0u, s,
		SG_P(ml), SG_P(t), SG_P(sc), SG_U32(r));
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageMaxlocUnpack LmMaxlocUnpack

typedef struct LmRowsMapReq
{
	const uint32_t *row_begin;
	const uint32_t *row_indices;
	const uint16_t *hidden_bf16;
	uint16_t *out_bf16;
	const uint32_t *token;
	const float *score;
	uint32_t *out_token;
	float *out_score;
	uint32_t count;
	uint32_t hidden;
	SparkGpuStream stream;
} LmRowsMapReq;

static inline int32_t LmLastGatherRun(const LmRowsMapReq *q)
{
	const SparkGpuError err = HEAD_SKL2_LAUNCH(
		0u, HEADSKL2_stage_last_rows_gather_pdl_bf16x8, q->count, 1u, LM_STAGE_HEAD_THREADS, 0u, q->stream,
		SG_P(q->row_begin), SG_P(q->row_indices), SG_P(q->hidden_bf16), SG_P(q->out_bf16), SG_U32(q->hidden));
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageLastRowsGather(rb_, ri_, h_, o_, seq_, hid_, s_) \
	LmLastGatherRun(&(const LmRowsMapReq){ (rb_), (ri_), (h_), (o_), 0, 0, 0, 0, (seq_), (hid_), (s_) })

static inline int32_t LmLastScatterRun(const LmRowsMapReq *q)
{
	const uint32_t gx = (q->count + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS;
	const SparkGpuError err = HEAD_SKL2_LAUNCH(
		0u, HEADSKL2_stage_last_rows_scatter_pdl_u32_f32, gx, 1u, LM_STAGE_HEAD_THREADS, 0u, q->stream,
		SG_P(q->row_begin), SG_P(q->row_indices), SG_P(q->token), SG_P(q->score),
		SG_P(q->out_token), SG_P(q->out_score), SG_U32(q->count));
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageLastRowsScatter(rb_, ri_, t_, sc_, ot_, os_, seq_, s_) \
	LmLastScatterRun(&(const LmRowsMapReq){ (rb_), (ri_), 0, 0, (t_), (sc_), (ot_), (os_), (seq_), 0u, (s_) })

static inline int32_t LmRowsGatherRun(const LmRowsMapReq *q)
{
	const SparkGpuError err = HEAD_SKL2_LAUNCH(
		0u, HEADSKL2_stage_rows_gather_pdl_bf16x8, q->count, 1u, LM_STAGE_HEAD_THREADS, 0u, q->stream,
		SG_P(q->row_indices), SG_P(q->hidden_bf16), SG_P(q->out_bf16), SG_U32(q->hidden));
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmStageRowsGather(ri_, h_, o_, r_, hid_, s_) \
	LmRowsGatherRun(&(const LmRowsMapReq){ 0, (ri_), (h_), (o_), 0, 0, 0, 0, (r_), (hid_), (s_) })
