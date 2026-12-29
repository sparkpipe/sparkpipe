#pragma once

#include "spark_device_stage_common.h"

typedef enum SdsExpertFmt
{
	SDS_EXP_BF16 = 0,
	SDS_EXP_FP8_DOT = 1,
	SDS_EXP_FP8_DOT_OR_BF16 = 2,
	SDS_EXP_FP8_UNDER_OR_BF16 = 3,
	SDS_EXP_NVFP4_DOT = 4,
	SDS_EXP_NVFP4_UNDER_U8 = 5,
	SDS_EXP_MXFP8_UNDER_U8 = 6,
	SDS_EXP_MXFP8_UNDER_FP8 = 7,
	SDS_EXP_MXFP8_NAMED = 8,
	SDS_EXP_MXFP4_DOT = 9,
	SDS_EXP_MXFP4_UNDER = 10,
	SDS_EXP_FP8_UNDER = 11
} SdsExpertFmt;

typedef struct SdsTripletReq
{
	SparkDeviceStage *stage;
	const SparkStageRunnerDeviceWeights *weights;
	uint32_t layer;
	uint32_t local_experts;
	uint32_t top_k;
	uint32_t hidden;
	uint32_t inter;
	uint32_t group;
	uint32_t fmt;
	const char *n1;
	const char *n3;
	const char *n2;
	const char *s1;
	const char *s3;
	const char *s2;
	SparkDeviceExpertMatrix *m1;
	SparkDeviceExpertMatrix *m3;
	SparkDeviceExpertMatrix *m2;
} SdsTripletReq;

typedef struct SdsOneExp
{
	const char *name;
	const char *sname;
	uint32_t rows;
	uint32_t cols;
	SparkDeviceExpertMatrix *mat;
} SdsOneExp;

typedef struct SdsPagedGqaReq
{
	SparkDeviceStage *stage;
	const SparkDeviceFrame *frame;
	uint32_t layer;
	uint32_t heads;
	uint32_t kv_heads;
	uint32_t head_dim;
	uint32_t val_stride;
	uint32_t window;
	float scale;
	SparkTensor q_buf;
	SparkTensor k_buf;
	SparkTensor v_buf;
	const SparkTensor *attn_gate;
	SparkTensor records;
	SparkTensor attn_out;
} SdsPagedGqaReq;

typedef struct SdsLatentScratchReq
{
	const SparkDeviceStage *stage;
	uint32_t local_heads;
	uint32_t q_lora;
	uint32_t qk_dim;
	uint32_t latent;
	uint32_t v_dim;
	uint32_t slot;
	uint32_t has_gate;
	uint64_t extra_rec;
	SparkDeviceLatentAttentionScratch *scratch;
} SdsLatentScratchReq;

typedef struct SdsDualMlpReq
{
	SparkDeviceStage *stage;
	const SparkDeviceFrame *frame;
	SparkTensor normed;
	SparkTensor gate_buf;
	SparkTensor act_buf;
	SparkTensor partial;
	SparkTensor shared_out;
	uint32_t hidden;
	uint32_t dense_rows;
	uint32_t shared_rows;
	uint32_t activation;
	float limit;
	uint32_t is_shared;
} SdsDualMlpReq;

static inline SparkStatus SdsBindNvfpU8(
	const SdsTripletReq *r,
	const SdsOneExp *e)
{
	char sc[64];
	const uint64_t le = r->local_experts;
	const uint64_t gb = le * sizeof(float);
	const uint64_t pl = le * e->rows * (e->cols / 16u);
	SparkTensor full = { 0 };
	snprintf(sc, sizeof(sc), "%s_scale", e->name);
	SparkStatus st = SparkDeviceStageLayerTensor(
		r->stage, r->weights, r->layer, e->name, "u8",
		le * e->rows * (e->cols / 2u), &e->mat->values);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(
		r->stage, r->weights, r->layer, sc, "u8", gb + pl, &full));
	if ( st == SPARK_STATUS_OK )
	{
		e->mat->codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
		e->mat->scale_group = 16u;
		e->mat->global = SparkTensorSlice(full, 0u, gb);
		e->mat->scale = SparkTensorSlice(full, gb, pl);
		SparkDeviceStageNoteRouted(
			r->stage, e->mat->values.bytes + full.bytes,
			r->local_experts, r->top_k);
	}
	return st;
}

static inline SparkStatus SdsBindMxfp8Custom(
	const SdsTripletReq *r,
	const SdsOneExp *e)
{
	char sc[64];
	const bool named = r->fmt == SDS_EXP_MXFP8_NAMED;
	const char *vk = named ? "fp8_e4m3" : "u8";
	const char *sn = named ? e->sname : sc;
	const uint64_t le = r->local_experts;
	if ( !named )
		snprintf(sc, sizeof(sc), "%s_scale", e->name);
	SparkStatus st = SparkDeviceStageLayerTensor(
		r->stage, r->weights, r->layer, e->name, vk,
		le * e->rows * e->cols, &e->mat->values);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(
		r->stage, r->weights, r->layer, sn, "u8",
		le * e->rows * (e->cols / r->group), &e->mat->scale));
	e->mat->codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
	e->mat->scale_group = r->group;
	if ( st == SPARK_STATUS_OK )
	{
		SparkDeviceStageNoteRouted(
			r->stage, e->mat->values.bytes + e->mat->scale.bytes,
			r->local_experts, r->top_k);
	}
	return st;
}

static inline SparkStatus SdsBindOneRouted(
	const SdsTripletReq *r,
	const SdsOneExp *e)
{
	SdsExpertReq er = {
		r->stage, r->weights, r->layer, e->name, e->rows, e->cols,
		r->local_experts, r->top_k, r->group,
		(r->fmt == SDS_EXP_FP8_DOT || r->fmt == SDS_EXP_FP8_DOT_OR_BF16) ? 1u : 0u
	};
	if ( r->fmt == SDS_EXP_FP8_UNDER )
	{
		return SparkDeviceStageBindExpertFp8(
			r->stage, r->weights, r->layer, e->name, r->local_experts,
			r->top_k, e->rows, e->cols, r->group, e->mat);
	}
	if ( r->fmt == SDS_EXP_FP8_UNDER_OR_BF16 &&
	     SparkDeviceStageBindExpertFp8(
			r->stage, r->weights, r->layer, e->name, r->local_experts,
			r->top_k, e->rows, e->cols, r->group, e->mat) == SPARK_STATUS_OK )
	{
		return SPARK_STATUS_OK;
	}
	if ( r->fmt == SDS_EXP_FP8_DOT_OR_BF16 )
	{
		if ( SdsBindRoutedExpert(&er, e->mat) == SPARK_STATUS_OK )
			return SPARK_STATUS_OK;
		er.is_fp8 = 0u;
	}
	return SdsBindRoutedExpert(&er, e->mat);
}

static inline SparkStatus SdsBindOneExpert(
	const SdsTripletReq *r,
	const SdsOneExp *e)
{
	if ( r->fmt == SDS_EXP_NVFP4_DOT )
	{
		const SdsNvfp4Req nr = {
			r->stage, r->weights, r->layer, e->name, "nvfp4", "u8",
			e->rows, e->cols, r->local_experts, r->top_k
		};
		return SdsBindNvfp4Expert(&nr, e->mat);
	}
	if ( r->fmt == SDS_EXP_NVFP4_UNDER_U8 )
		return SdsBindNvfpU8(r, e);
	if ( r->fmt == SDS_EXP_MXFP8_UNDER_U8 || r->fmt == SDS_EXP_MXFP8_NAMED )
		return SdsBindMxfp8Custom(r, e);
	if ( r->fmt == SDS_EXP_MXFP8_UNDER_FP8 )
	{
		return SparkDeviceStageBindExpertMxfp8(
			r->stage, r->weights, r->layer, e->name, r->local_experts,
			r->top_k, e->rows, e->cols, r->group, e->mat);
	}
	if ( r->fmt == SDS_EXP_MXFP4_DOT || r->fmt == SDS_EXP_MXFP4_UNDER )
	{
		const char *sep = r->fmt == SDS_EXP_MXFP4_DOT ? "." : "_";
		return SparkDeviceStageBindExpertMxfp4(
			r->stage, r->weights, r->layer, e->name, sep, r->local_experts,
			r->top_k, e->rows, e->cols, r->group, e->mat);
	}
	return SdsBindOneRouted(r, e);
}

static inline SparkStatus SdsBindTriplet(const SdsTripletReq *r)
{
	const SdsOneExp items[3] = {
		{ r->n1, r->s1, r->inter, r->hidden, r->m1 },
		{ r->n3, r->s3, r->inter, r->hidden, r->m3 },
		{ r->n2, r->s2, r->hidden, r->inter, r->m2 }
	};
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < 3u && st == SPARK_STATUS_OK; ++i )
		st = SdsBindOneExpert(r, &items[i]);
	return st;
}

static inline SparkStatus SdsPagedGqaAttend(const SdsPagedGqaReq *r)
{
	SparkDeviceStage *s = r->stage;
	const SparkDeviceFrame *f = r->frame;
	const uint32_t rows = f->t.rows;
	const uint32_t qw = r->heads * r->head_dim;
	const uint32_t kvw = r->kv_heads * r->head_dim;
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &f->t, r->layer);
	SparkKvParams kvp = SdsMakePagedKvParams(rows, r->kv_heads, r->head_dim, kvw, &paged);
	kvp.value_stride = r->val_stride != 0u ? r->val_stride : kvw;
	const SparkAttentionParams ap = {
		.rows = rows, .heads = r->heads, .kv_heads = r->kv_heads,
		.head_dimension = r->head_dim, .page_slots = paged.page_slots,
		.pages_per_sequence = paged.pages_per_sequence,
		.pool_pages = paged.pool_pages, .query_stride = qw, .output_stride = qw,
		.gate_stride = r->attn_gate != 0 ? qw : 0u, .scale = r->scale,
		.output_gate = r->attn_gate != 0 ? SPARK_ATTENTION_GATE_SIGMOID_BF16 : 0u,
		.row_exact = s->step_exact, .window = r->window
	};
	const SparkTensor g = r->attn_gate != 0 ? *r->attn_gate : r->q_buf;
	paged.kv_heads = r->kv_heads;
	SparkStatus st = SparkOpsKvStore(s->ops, f->queue, &paged, r->k_buf, r->v_buf, &kvp);
	SPARK_TRY(st, SparkOpsAttention(
		s->ops, f->queue, &paged, r->q_buf, g, 0, r->records,
		r->attn_out, &ap, f->t.host_positions, f->t.host_sequence_of_row));
	return st;
}

static inline uint32_t SdsAppendLatentScratch(
	const SdsLatentScratchReq *r,
	SparkDeviceStageSlice *slices,
	uint32_t count)
{
	const uint64_t rows = r->stage->max_rows;
	const uint64_t h = r->local_heads;
	const uint64_t base_rec = SparkOpsAttentionScratchBytes(
		r->stage->max_rows, r->local_heads, r->latent, r->stage->max_positions);
	const uint64_t rec = SparkDeviceStageMax(base_rec, r->extra_rec);
	SparkDeviceLatentAttentionScratch *a = r->scratch;
	const SparkDeviceStageSlice pre[] = {
		{ rows * r->q_lora * 2u, &a->query_lora },
		{ rows * h * r->qk_dim * 2u, &a->query },
		{ rows * r->slot * 2u, &a->kv }
	};
	const SparkDeviceStageSlice post[] = {
		{ rows * h * r->slot * 2u, &a->packed },
		{ rec, &a->records },
		{ rows * h * r->latent * 2u, &a->latent },
		{ rows * h * r->v_dim * 2u, &a->value }
	};
	count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, pre);
	if ( r->has_gate != 0u )
	{
		const SparkDeviceStageSlice gs[1] = { { rows * h * r->v_dim * 2u, &a->gate } };
		count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, gs);
	}
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, post);
}

static inline SparkStatus SdsDualSplitTensor(
	const SdsDualMlpReq *r,
	const SparkTensor dense[3],
	const SparkTensor shared[3])
{
	const bool sh = r->is_shared != 0u;
	const SparkTensor *w = sh ? shared : dense;
	const SdsSplitMlpPlan plan = {
		r->stage, r->frame, r->normed, r->gate_buf, r->act_buf,
		sh ? r->shared_out : r->partial, r->hidden,
		sh ? r->shared_rows : r->dense_rows, r->activation, r->limit
	};
	return SdsSplitMlpTensor(&plan, w[0], w[1], w[2]);
}

static inline SparkStatus SdsDualSplitWeight(
	const SdsDualMlpReq *r,
	const SparkDeviceWeight *const dense[3],
	const SparkDeviceWeight *const shared[3])
{
	const bool sh = r->is_shared != 0u;
	const SparkDeviceWeight *const *w = sh ? shared : dense;
	const SdsSplitMlpPlan plan = {
		r->stage, r->frame, r->normed, r->gate_buf, r->act_buf,
		sh ? r->shared_out : r->partial, r->hidden,
		sh ? r->shared_rows : r->dense_rows, r->activation, r->limit
	};
	return SdsSplitMlpWeight(&plan, w[0], w[1], w[2]);
}

static inline SparkStatus SdsReduceAdd(
	SparkDeviceStage *s,
	const SparkDeviceFrame *f,
	SparkTensor partial,
	SparkStatus st)
{
	SPARK_TRY(st, SparkDeviceStageAllReduce(s, f->queue, partial, f->t.rows));
	SPARK_TRY(st, SparkDeviceStageAddRows(s, f, partial));
	return st;
}

static inline SparkStatus SdsReduceAddDump(
	SparkDeviceStage *s,
	const SparkDeviceFrame *f,
	SparkTensor partial,
	uint32_t layer,
	SparkStatus st)
{
	st = SdsReduceAdd(s, f, partial, st);
	SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, f, layer));
	return st;
}

#define SDS_PRE_INIT_U32(FN, STATE_T, FIELD) \
	static void FN(void *raw, const void *v) \
	{ \
		((STATE_T *)raw)->FIELD = *(const uint32_t *)v; \
	}

#define SDS_PRE_INIT_PTR(FN, STATE_T, VAR_T, FIELD) \
	static void FN(void *raw, const void *v) \
	{ \
		((STATE_T *)raw)->FIELD = (const VAR_T *)v; \
	}

#define SDS_AFTER_RESERVE_ATTN1(FN, STATE_T, SH, RP) \
	static SparkStatus FN(void *raw, const SparkStageRunnerModelOpen *req) \
	{ \
		STATE_T *s = (STATE_T *)raw; \
		(void)req; \
		SparkDeviceAttentionRopePrepare(&s->SH, &s->RP); \
		return SPARK_STATUS_OK; \
	}

#define SDS_AFTER_RESERVE_ATTN2(FN, STATE_T, SH1, RP1, SH2, RP2) \
	static SparkStatus FN(void *raw, const SparkStageRunnerModelOpen *req) \
	{ \
		STATE_T *s = (STATE_T *)raw; \
		(void)req; \
		SparkDeviceAttentionRopePrepare(&s->SH1, &s->RP1); \
		SparkDeviceAttentionRopePrepare(&s->SH2, &s->RP2); \
		return SPARK_STATUS_OK; \
	}

#define SDS_AFTER_RESERVE_LATENT1(FN, STATE_T, SH, HEADS_EXPR, RP) \
	static SparkStatus FN(void *raw, const SparkStageRunnerModelOpen *req) \
	{ \
		STATE_T *s = (STATE_T *)raw; \
		(void)req; \
		SparkDeviceLatentAttentionRopePrepare(&s->SH, (HEADS_EXPR), &s->RP); \
		return SPARK_STATUS_OK; \
	}

#define SDS_AFTER_RESERVE_LATENT2(FN, STATE_T, SH1, H1_EXPR, RP1, SH2, H2_EXPR, RP2) \
	static SparkStatus FN(void *raw, const SparkStageRunnerModelOpen *req) \
	{ \
		STATE_T *s = (STATE_T *)raw; \
		(void)req; \
		SparkDeviceLatentAttentionRopePrepare(&s->SH1, (H1_EXPR), &s->RP1); \
		SparkDeviceLatentAttentionRopePrepare(&s->SH2, (H2_EXPR), &s->RP2); \
		return SPARK_STATUS_OK; \
	}

#define SDS_KEEP_ATTN_FNS(KEEP_FN, SHAPE_FN, STATE_T, LAYERS_EXPR, FULL_EXPR, FULL_F, SLIDE_F) \
	static const SparkDeviceAttentionShape *SHAPE_FN(const void *raw, uint32_t i) \
	{ \
		const STATE_T *s = (const STATE_T *)raw; \
		return (FULL_EXPR) ? &s->FULL_F : &s->SLIDE_F; \
	} \
	static SparkStatus KEEP_FN( \
		void *m, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *q) \
	{ \
		STATE_T *s = (STATE_T *)m; \
		return SparkDeviceStageKeepAttentionKv( \
			&s->base.stage, q, step, kept, (LAYERS_EXPR), SHAPE_FN, s); \
	}

#define SDS_KEEP_INDEX_FN(KEEP_FN, STATE_T, LAYERS_EXPR, DIM_EXPR) \
	static SparkStatus KEEP_FN( \
		void *m, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *q) \
	{ \
		return SparkDeviceStageKeepIndexKv( \
			&((STATE_T *)m)->base.stage, q, step, kept, (LAYERS_EXPR), (DIM_EXPR)); \
	}

#define SDS_SPEC_AND_BIND(SPEC_VAR, BIND_FN, STATE_T, TV, PRE, SHP, CFG, POOL, SCR, AR, BW) \
	static const SparkDeviceStageSpec SPEC_VAR = { \
		sizeof(STATE_T), (TV), (PRE), (SHP), (CFG), (POOL), (SCR), (AR), (BW), 0, 0 \
	}; \
	static SparkStatus BIND_FN( \
		void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g) \
	{ \
		return SparkDeviceStageModelBindDevice(&(SPEC_VAR), m, w, g); \
	}

#define SDS_DEFINE_TP4_U32(AT_FN, PFX, ID, TAG_S, NAME_S, SPEC_VAR, STEP_FN, KEEP_FN, BIND_FN) \
	static const uint32_t PFX##_##ID##_tps[4] = { 1u, 2u, 4u, 8u }; \
	SPARK_DEVICE_STAGE_DEFINE_TP4( \
		AT_FN, PFX, ID, TAG_S, NAME_S, &(SPEC_VAR), PFX##_##ID##_tps, \
		SparkDeviceStageClose, STEP_FN, KEEP_FN, BIND_FN)

#define SDS_DEFINE_EXPECT_CONFIG(FN, STATE_T, ...) \
	static SparkStatus FN(void *raw, const SparkStageRunnerModelOpen *request) \
	{ \
		STATE_T *state = (STATE_T *)raw; \
		const SparkDeviceStageConfigValue cfg[] = { __VA_ARGS__ }; \
		(void)request; \
		return SparkDeviceStageExpectConfig(&state->base.stage, cfg, sizeof(cfg) / sizeof(cfg[0])); \
	}

typedef struct SdsSharedMoeReq
{
	SparkDeviceStage *stage;
	SparkDeviceQueue *queue;
	const SparkDeviceStepTensors *step;
	SparkTensor normed, partial, shared_out, router_w, router_b, router_logits;
	SparkDeviceExpertsScratch *experts;
	SparkDeviceFfnScratch *ffn_scratch;
	const SparkDeviceExpertMatrix *w1, *w3, *w2;
	const SparkDeviceFfnWeights *shared;
	uint32_t hidden, total_experts, top_k, moe_inter, tp_degree;
	uint32_t activation, exp_groups, top_groups;
	float routed_scale, limit;
} SdsSharedMoeReq;

static inline SparkStatus SdsRunSharedMoe(const SdsSharedMoeReq *r)
{
	const uint32_t rows = r->step->rows;
	const SparkDeviceRoutedFfnShape ffn = {
		r->total_experts, r->top_k, r->moe_inter, r->activation, 0u, r->limit, 0.0f, 0u
	};
	SparkRouteParams route;
	SparkStatus st = SparkDeviceStageRouteSigmoid(
		r->stage, r->queue, r->normed, r->router_w, r->router_b, r->router_logits,
		r->experts, rows, r->hidden, r->total_experts, r->total_experts, r->top_k,
		r->tp_degree, r->routed_scale, 1u, r->exp_groups, r->top_groups, 0u, r->hidden, &route);
	SPARK_TRY(st, SparkDeviceRoutedFfn(
		r->stage, r->queue, &ffn, rows, r->w1, r->w3, r->w2, r->experts, r->normed));
	SPARK_TRY(st, SparkOpsRouteCombineWeighted(
		r->stage->ops, r->queue, r->experts->out, r->experts->weights, r->partial, &route));
	SPARK_TRY(st, SparkDeviceGatedFfn(
		r->stage, r->queue, r->moe_inter, r->activation, r->limit, r->step,
		r->shared, r->ffn_scratch, r->normed, r->shared_out));
	SPARK_TRY(st, SparkOpsAddRows(
		r->stage->ops, r->queue, r->partial, r->shared_out, rows, r->hidden, r->hidden, r->hidden));
	return st;
}

#define SDS_DEFINE_TP4_VAR(AT_FN, PFX, ID, TAG_S, NAME_S, SPEC_VAR, VAR_T, V_MAC, STEP_FN, KEEP_FN, BIND_FN) \
	static const VAR_T PFX##_##ID##_vars[4] = { V_MAC(1u), V_MAC(2u), V_MAC(4u), V_MAC(8u) }; \
	SPARK_DEVICE_STAGE_DEFINE_TP4( \
		AT_FN, PFX, ID, TAG_S, NAME_S, &(SPEC_VAR), PFX##_##ID##_vars, \
		SparkDeviceStageClose, STEP_FN, KEEP_FN, BIND_FN)

#define SDS_DEFINE_TP1_ALIAS(FN, AT_FN) \
	const SparkStageRunnerModelInterface *FN(void) \
	{ \
		return AT_FN(1u); \
	}
