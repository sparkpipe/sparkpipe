#pragma once

#include "sparkpipe/spark_stage_family_dry.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/linear_attn.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/topk.h"
#include "inference/kernels/weight_prefetch.h"
#include "sparkpipe/spark_ling_family.h"
#include "skl2_ling_embedded.h"

#define LG_THREADS 256u
#define LG_FP8_BLOCK 128u
#define LG_PREFILL_MAX_SEQS 64u
#define LG_MAX_LAYERS 96u
#define LG_MAX_ATTN_LAYERS 24u

typedef float (*LingLayerLimitFn)(uint32_t layer);

typedef struct LingConfig
{
	uint32_t tp_degree, hidden, layers, vocab, period, phase, dense_layers,
		kda_heads, kda_dim, kda_rank, conv, mla_heads, nope, rope, value_dim, latent, q_lora,
		gqa_heads, gqa_kv_heads, gqa_head_dim, experts, local_experts, top_k, groups, topk_groups,
		moe_inter, shared_rows, verify_rows, page_slots, attention,
		norm_round_first, kda_doubled_beta, kda_conv_rounded_sum,
		kda_norm_round_once, ffn_silu_rounded, expert_weight_after_down;
	float kda_lower_bound, rope_theta, route_scale, norm_epsilon;
	LingLayerLimitFn routed_limit, shared_limit;
	const char *tag, *name, *report_tag;
} LingConfig;

#define LingIsGqa(c) ((c)->attention == LING_ATTENTION_GQA)
#define LingIsAttnLayer(c, idx) StageIsPeriod(c, idx)
#define LingAttnLayers(c) ((c)->layers / (c)->period)
#define LingKdaLayers(c) StageNonPeriod(c, LingAttnLayers(c))
#define LingKdaRankHeads(c) ((c)->kda_heads / (c)->tp_degree)
#define LingKdaWidth(c) (LingKdaRankHeads((c)) * (c)->kda_dim)
#define LingKdaChannels(c) (3u * LingKdaWidth(c))
static inline uint32_t LingMlaRankHeads(const LingConfig *c)
{
	return ((c)->mla_heads / (c)->tp_degree);
}
#define LingQkDim(c) ((c)->nope + (c)->rope)
static inline uint32_t LingGqaWidth(const LingConfig *c)
{
	return ((c)->gqa_heads * (c)->gqa_head_dim);
}
static inline uint32_t LingGqaKvWidth(const LingConfig *c) { return c->gqa_kv_heads * c->gqa_head_dim; }
static inline uint32_t LingGqaFused(const LingConfig *c) { return LingGqaWidth(c) + 2u * LingGqaKvWidth(c); }
#define LingGqaRankFused(c) (LingGqaFused(c) / (c)->tp_degree)
static inline uint32_t LingGqaRankWidth(const LingConfig *c)
{
	return (LingGqaWidth(c) / (c)->tp_degree);
}
#define LingSlot(c) (LingIsGqa(c) ? 2u * LingGqaKvWidth(c) : (c)->latent + (c)->rope)
#define LingRecord(c) LM_LATENT_SHARD_RECORD_FLOATS((c)->latent)
#define LingKvSlotBytes(c) (LingSlot(c) * 2u)

typedef struct LingGqaPrefillSeqPlan
{
	uint32_t count, total_prior, total_peer, seq_id[LG_PREFILL_MAX_SEQS], row_begin[LG_PREFILL_MAX_SEQS];
	uint32_t row_len[LG_PREFILL_MAX_SEQS], old_ctx[LG_PREFILL_MAX_SEQS], prior_off[LG_PREFILL_MAX_SEQS];
	uint32_t peer_off[LG_PREFILL_MAX_SEQS], peer_keys[LG_PREFILL_MAX_SEQS], ctx_off[LG_PREFILL_MAX_SEQS];
} LingGqaPrefillSeqPlan;

typedef struct LingMultiDensePlan
{
	uint32_t count, tile_prefix[4];
	const uint16_t *weight[3];
	uint16_t *out_bf16[3];
	float *out_f32[3];
	uint32_t out_dim[3];
} LingMultiDensePlan;

static_assert(sizeof(LingMultiDensePlan) == 112u && alignof(LingMultiDensePlan) == 8u &&
	offsetof(LingMultiDensePlan, weight) == 24u && offsetof(LingMultiDensePlan, out_bf16) == 48u &&
	offsetof(LingMultiDensePlan, out_f32) == 72u && offsetof(LingMultiDensePlan, out_dim) == 96u,
	"LingMultiDensePlan matches skl2 blob[112, 8] ABI");

typedef struct LingWeight
{
	const void *weight, *scale;
	uint32_t codec;
} LingWeight;

typedef struct LingLayer
{
	float *input_norm, *post_norm, *kda_a_log, *kda_dt_bias, *mla_q_norm, *mla_kv_norm, *expert_bias;
	LingWeight kda_qkv, kda_f_a, kda_f, kda_g_a, kda_g, kda_out, mla_q, mla_q_a, mla_q_b, mla_kv_a, mla_out;
	LingWeight ffn_gate_up, ffn_down, moe_w1, moe_w3, moe_w2;
	const uint16_t *kda_beta, *kda_conv, *kda_norm, *mla_uk, *mla_uv, *mla_gate, *gqa_qkv, *gqa_gate, *gqa_out;
	const uint16_t *router, *shared_gate_up, *shared_down;
	uint32_t recurrent_index, kv_index;
} LingLayer;

typedef struct LingState
{
	CudaStagePackStateC pack;
	uint32_t ffn_rows, expert_first;
	uint64_t partial_stride, kda_state_bytes, kda_window_bytes;
	LingLayer layers[LG_MAX_LAYERS];
	uint16_t *normed, *partial, *qkv, *kda_low_f, *kda_low_g;
	uint16_t *decay_logit, *kda_gate, *beta, *query, *key, *value;
	float *retention, *write_gate;
	uint16_t *kda_mixed, *replay_qkv;
	float *replay_retention, *replay_write_gate, *kda_snapshots;
	uint16_t *mla_q_resid, *mla_q, *mla_latent_query, *mla_query, *mla_kv, *mla_gathered;
	float *attn_send, *attn_received;
	uint16_t *gqa_local, *gqa_gathered, *gqa_full, *gqa_query, *gqa_slot, *gqa_gate, *gqa_merged;
	uint16_t *mla_latent, *mla_value, *mla_gate, *gate_up, *intermediate;
	float *router_logits;
	uint32_t *route_expert, *route_global;
	float *route_weight;
	uint32_t *group_row_offset, *route_packed_row, *route_source_token,
		*tile_prefix_up, *tile_prefix_down, *active_experts;
	float *packed_weight;
	uint16_t *expert_gate, *expert_up, *expert_act, *expert_out, *shared_gate_up, *shared_act, *shared_out;
	uint8_t *kda_state;
	uint16_t *kda_window;
	uint32_t *gather_seq, *gather_offset, *gather_prior_ctx, *gather_total_ctx;
	LmKvShardView kv_views[LG_MAX_ATTN_LAYERS];
} LingState;

static_assert(
	offsetof(LingState, gather_total_ctx) - offsetof(LingState, normed) == 61u * sizeof(void *),
	"LingState scratch span matches LingPlan");

typedef StageStepFrame LingFrame;

typedef struct LgGateOut
{
	const uint16_t *prim, *gate, *norm;
	LingWeight out;
} LgGateOut;

#define LingBase(s) (&(s)->pack.base)
#define LingBaseC(s) StageBaseC(s)
#define LingCfg(s) StageCfg(LingConfig, s)

static inline LmScaleTensor LgScaleOf(LingWeight w, uint32_t groups, uint32_t rows, uint32_t in_dim)
{
	return LmWeightCodecScaleTensorC(w.codec, w.scale, groups, rows, in_dim);
}

static inline LmSkinnyDenseTarget LgScaledTgt(LingWeight w, uint16_t *dst, uint32_t dim, uint32_t in_dim)
{
	return StageScaledTgt(w.weight, dst, dim, LgScaleOf(w, 1u, dim, in_dim));
}

static inline SparkStatus LgStagedGateOut(
	LingState *s, const LingFrame *f, const LgGateOut *g, uint32_t k_dim, uint32_t mode)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows;
	bool fp8 = g->out.scale != 0;
	uint32_t lanes = 32u;
	if ( fp8 ) lanes = (k_dim >> 4u) >= 32u ? 32u : 16u;
	uint32_t id = LINGSKL2_ling_staged_gate_out_bf16_l32_r1, rg = 1u, cpg = 2u;
	if ( fp8 )
	{
		static const uint32_t kFpId[4] = {
			LINGSKL2_ling_staged_gate_out_fp8_l16_r1, LINGSKL2_ling_staged_gate_out_fp8_l16_r4,
			LINGSKL2_ling_staged_gate_out_fp8_l32_r1, LINGSKL2_ling_staged_gate_out_fp8_l32_r4
		};
		rg = rows == 1u ? 1u : 4u;
		id = kFpId[(lanes == 32u ? 2u : 0u) + (rg == 1u ? 0u : 1u)];
	}
	else if ( rows > 4u )
	{
		rg = 8u;
		cpg = 1u;
		id = LINGSKL2_ling_staged_gate_out_bf16_l32_r8;
	}
	else if ( rows > 1u )
	{
		rg = 4u;
		id = LINGSKL2_ling_staged_gate_out_bf16_l32_r4;
	}
	uint32_t cols = (LG_THREADS / lanes) * cpg;
	float eps = mode >= 2u ? 0.0f : c->norm_epsilon;
	const SparkGpuArg a[11] = {
		SGP(g->prim), SGP(g->gate), SGP(g->norm), SGP(g->out.weight), SGP(g->out.scale), SGP(s->partial),
		SGU(rows), SGU(k_dim), SGU(c->hidden), SGU(mode), SGF(eps)
	};
	STG_GPU(LingSkl2LaunchArgs(id, SLA2((c->hidden + cols - 1u) / cols, (rows + rg - 1u) / rg, LG_THREADS, f->stream, a,
		11u)));
	return SPARK_STATUS_OK;
}

static inline int32_t LgLinTgt(
	const LingConfig *c, LmSkinnyDenseTarget t, const uint16_t *src, uint32_t in_dim, const LingFrame *f)
{
	uint32_t rows = f->step->rows, exact = !f->step->commit;
	bool pw = CudaStagePrefillWave(f->step);
	uint32_t out_dim = t.output_dimension;
	bool small_n = out_dim <= 8u && !t.output_f32 && in_dim == c->hidden;
	if ( !exact && (pw || rows > LM_SKINNY_ROWS_WIDE) && small_n )
	{
		LmWeightPrefetchNote(f->stream, t.weight, (uint64_t)out_dim * in_dim * 2u);
		return LingSkl2_ling_small_n_proj_128(S1D(rows, f->stream), (const uint16_t *)t.weight, src, t.output_bf16, rows,
			in_dim, out_dim) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	return LmLinearDispatchC(
		LM_FMT_BF16, t.weight, LmScaleTensorNone(), src, t.output_bf16, t.output_f32,
		rows, in_dim, out_dim, pw, exact, f->step->multiprocessors, f->stream);
}

static inline int32_t LgLinWeight(
	LingWeight w, const uint16_t *src, uint16_t *dst, const uint32_t io[2], const LingFrame *f)
{
	uint32_t exact = !f->step->commit;
	return LmLinearDispatchC(
		w.scale ? LM_FMT_FP8 : LM_FMT_BF16, w.weight, LgScaleOf(w, 1u, io[1], io[0]),
		src, dst, 0, f->step->rows, io[0], io[1], CudaStagePrefillWave(f->step),
		exact, f->step->multiprocessors, f->stream);
}

static inline int32_t LgMultiDense(
	const LmSkinnyDenseTarget *t, uint32_t cnt, const uint16_t *src, uint32_t K, const LingFrame *f)
{
	uint32_t rows = f->step->rows, sms = f->step->multiprocessors;
	if ( cnt < 2u || cnt > 3u || (K & 63u) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	uint32_t n128 = 0u;
	for ( uint32_t i = 0u; i < cnt; ++i )
	{
		uint32_t od = t[i].output_dimension;
		if ( od <= 8u || (od & 1u) != 0u ) return LM_LAUNCH_ERR_SHAPE;
		n128 += (od + 127u) / 128u;
	}
	bool u128 = rows >= 256u && ((rows + 63u) / 64u) * n128 >= sms;
	uint32_t ti = u128 ? 2u : (rows <= 32u ? 0u : 1u), tm = !ti ? 32u : 64u, tn = u128 ? 128u : 64u,
		sh = 3u * (tm + tn) * 128u;
	LingMultiDensePlan plan;
	memset(&plan, 0, sizeof(plan));
	plan.count = cnt;
	for ( uint32_t i = 0u; i < cnt; ++i )
	{
		uint32_t od = t[i].output_dimension;
		if ( rows > LM_SKINNY_ROWS_WIDE ) LmWeightPrefetchNote(f->stream, t[i].weight, (uint64_t)od * K * 2u);
		plan.weight[i] = (const uint16_t *)t[i].weight;
		plan.out_bf16[i] = t[i].output_bf16;
		plan.out_f32[i] = t[i].output_f32;
		plan.out_dim[i] = od;
		plan.tile_prefix[i + 1u] = plan.tile_prefix[i] + (od + tn - 1u) / tn;
	}
	static const uint32_t kId[3] = {
		LINGSKL2_ling_multi_dense_mma_32x64,
		LINGSKL2_ling_multi_dense_mma_64x64,
		LINGSKL2_ling_multi_dense_mma_64x128
	};
	const SparkGpuArg a[4] = { SGB(&plan, 112u, 8u), SGP(src), SGU(rows), SGU(K) };
	return LingSkl2LaunchArgs(
		kId[ti], CudaStagePersistentBlocks(sms, sh), 1u, 1u, 256u, 1u, sh, f->stream, a, 4u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LgTryFusedMulti(
	const LingState *s, const LmSkinnyDenseTarget *t, uint32_t cnt, const LingFrame *f)
{
	const LingConfig *c = LingCfg(s);
	LmSkinnyDenseTarget big[3];
	uint32_t sm_idx[4];
	uint32_t big_n = 0u, sm_n = 0u;
	for ( uint32_t i = 0u; i < cnt; ++i )
	{
		if ( t[i].output_dimension <= 8u && !t[i].output_f32 && sm_n < 4u ) sm_idx[sm_n++] = i;
		else if ( big_n < 3u ) big[big_n++] = t[i];
		else return LM_LAUNCH_ERR_SHAPE;
	}
	if ( big_n < 2u ) return LM_LAUNCH_ERR_SHAPE;
	int32_t st = LgMultiDense(big, big_n, s->normed, c->hidden, f);
	if ( st != LM_LAUNCH_OK ) return st;
	for ( uint32_t j = 0u; j < sm_n; ++j )
	{
		if ( LgLinTgt(c, t[sm_idx[j]], s->normed, c->hidden, f) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t LgNormMulti(
	const LingState *s, const LmSkinnyDenseTarget *t, uint32_t cnt, const LingFrame *f)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows, exact = !f->step->commit;
	bool pw = CudaStagePrefillWave(f->step);
	if ( !pw && (rows <= LM_SKINNY_ROWS_WIDE || exact) )
	{
		return LmSkinnyDenseMultiC(
			LM_FMT_BF16, t, cnt, s->normed, rows, c->hidden, f->stream,
			exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
	}
	if ( (pw || !exact) && rows >= 32u && (c->hidden & 63u) == 0u )
	{
		int32_t st = LgTryFusedMulti(s, t, cnt, f);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	for ( uint32_t i = 0u; i < cnt; ++i )
	{
		if ( LgLinTgt(c, t[i], s->normed, c->hidden, f) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline bool LgStreamTargetOk(const LmSkinnyDenseTarget *t, uint32_t h)
{
	uint32_t od = t->output_dimension;
	bool ok = t->weight && t->output_bf16 && !t->output_f32 && !t->output_column_offset && !(od & 1u);
	ok = ok && (!t->output_row_stride || t->output_row_stride == od) && !(((uintptr_t)t->weight) & 15u);
	return ok && !(((uintptr_t)t->output_bf16) & 7u) && LmStreamScaleFitsC(LM_FMT_FP8, &t->scale, 1u, od, h) &&
		t->scale.row_group_stride_entries == h / 128u;
}

static inline int32_t LgTryStreamScaled(
	const LingState *s, const LmSkinnyDenseTarget *t, uint32_t cnt, const LingFrame *f)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows;
	if ( cnt < 2u || cnt > 4u || rows <= 96u ) return LM_LAUNCH_ERR_SHAPE;
	if ( (c->hidden & 127u) != 0u || (((uintptr_t)s->normed) & 15u) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	LmStreamMulti128Args ma;
	memset(&ma, 0, sizeof(ma));
	ma.cnt = cnt;
	for ( uint32_t i = 0u; i < cnt; ++i )
	{
		if ( !LgStreamTargetOk(&t[i], c->hidden) ) return LM_LAUNCH_ERR_SHAPE;
		ma.w[i] = (const uint8_t *)t[i].weight;
		ma.sc[i] = t[i].scale.data;
		ma.out[i] = t[i].output_bf16;
		ma.n[i] = t[i].output_dimension;
		ma.tp[i + 1u] = ma.tp[i] + (t[i].output_dimension + 127u) / 128u;
	}
	if ( ((rows + 127u) / 128u) * ma.tp[cnt] * 2u < f->step->multiprocessors ) return LM_LAUNCH_ERR_SHAPE;
	return LmStreamGemmMulti128LaunchC(LM_FMT_FP8, &ma, s->normed, rows, c->hidden, f->stream);
}

static inline int32_t LgNormMultiScaled(
	const LingState *s, const LmSkinnyDenseTarget *t, uint32_t cnt, const LingFrame *f)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows, exact = !f->step->commit;
	bool pw = CudaStagePrefillWave(f->step);
	if ( !pw && (rows <= LM_SKINNY_ROWS_WIDE || exact) )
	{
		int32_t st = LmSkinnyDenseMultiC(
			LM_FMT_FP8, t, cnt, s->normed, rows, c->hidden, f->stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	if ( !exact )
	{
		int32_t st = LgTryStreamScaled(s, t, cnt, f);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	for ( uint32_t i = 0u; i < cnt; ++i )
	{
		if ( LmLinearDispatchC(
			LM_FMT_FP8, t[i].weight, t[i].scale, s->normed, t[i].output_bf16, t[i].output_f32,
			rows, c->hidden, t[i].output_dimension, pw, exact, f->step->multiprocessors, f->stream) != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

#define LingReplayQkv(s, l) \
	((s)->replay_qkv + (uint64_t)(l)->recurrent_index * LingCfg(s)->verify_rows * LingKdaChannels(LingCfg(s)))
#define LingReplayRetention(s, l) \
	((s)->replay_retention + (uint64_t)(l)->recurrent_index * LingCfg(s)->verify_rows * LingKdaWidth(LingCfg(s)))
#define LingReplayWriteGate(s, l) \
	((s)->replay_write_gate + (uint64_t)(l)->recurrent_index * LingCfg(s)->verify_rows * LingKdaRankHeads(LingCfg(s)))

#include "ling_stage_attn.h"
#include "ling_stage_moe.h"

static inline SparkStatus LingRmsNorm(
	LingState *s, const LingFrame *f, const float *weight, bool add_partial)
{
	const LingConfig *c = LingCfg(s);
	const uint16_t *res = add_partial ? s->partial : 0;
	uint16_t *res_out = add_partial ? f->step->hidden_bf16 : 0;
	SparkGpuError err = c->norm_round_first
		? LingSkl2_fused_residual_rmsnorm_f32_round_pdl_bf16x8(S1D(f->step->rows, f->stream), f->step->hidden_bf16, res,
			weight, res_out, s->normed, c->hidden, c->hidden, c->norm_epsilon)
		: LingSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(S1D(f->step->rows, f->stream), f->step->hidden_bf16,
			res, weight, res_out, s->normed, c->hidden, c->hidden, c->norm_epsilon);
	STG_GPU(err);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	LingState *s = (LingState *)model;
	LingFrame *f = (LingFrame *)frame_void;
	const CudaStageState *base = LingBaseC(s);
	STG_REQ(!step->tree || LingCfg(s)->verify_rows != 0u, SPARK_STATUS_UNSUPPORTED);
	STG_OK(CudaStageCheckTreeBeginC(step, true, s->kda_snapshots));
	STG_REQ(step && step->rows && step->rows <= base->max_rows, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(step->sequences && step->sequences <= base->slots, SPARK_STATUS_INVALID_ARGUMENT);
	f->step = step;
	f->stream = (SparkGpuStream)queue;
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	LingState *s = (LingState *)model;
	const LingFrame *f = (const LingFrame *)frame_void;
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	const LingLayer *l = &s->layers[index];
	(void)queue;
	STG_OK(LingRmsNorm(s, f, l->input_norm, index != 0u));
	STG_OK(!LingIsAttnLayer(c, index) ? LingKda(s, f, l) : (LingIsGqa(c) ? LingGqa(s, f, l) : LingMla(s, f, l)));
	STG_OK(CudaStageAllReduceSum(base, f->stream, s->partial, f->step->rows));
	STG_OK(LingRmsNorm(s, f, l->post_norm, true));
	if ( index < c->dense_layers )
	{
		uint32_t gu[2] = { c->hidden, 2u * s->ffn_rows }, dn[2] = { s->ffn_rows, c->hidden };
		STG_LM(LgLinWeight(l->ffn_gate_up, s->normed, s->gate_up, gu, f));
		STG_GPU(LingSkl2_ling_silu_mul_limit_256(S1D(f->step->rows, f->stream), s->gate_up, s->intermediate,
			s->ffn_rows, !!c->ffn_silu_rounded, (float)INFINITY));
		STG_LM(LgLinWeight(l->ffn_down, s->intermediate, s->partial, dn, f));
	}
	else STG_OK(LingExperts(s, f, l, index));
	STG_OK(CudaStageAllReduceSum(base, f->stream, s->partial, f->step->rows));
	CudaStageLayerDone(base, index);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	LingState *s = (LingState *)model;
	const LingFrame *f = (const LingFrame *)frame_void;
	const LingConfig *c = LingCfg(s);
	(void)queue;
	STG_OK(status);
	STG_GPU(LingSkl2_ling_add_rows_256(S2D(LmVecBlocksC(c->hidden, LG_THREADS), f->step->rows, f->stream),
		f->step->hidden_bf16, s->partial, c->hidden >> 3u));
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(
	LingStep, LingStepBegin, LingStepLayer, LingStepEnd, LingFrame,
	LingCfg((const LingState *)model)->layers)

static inline SparkStatus LgKeepKdaLayer(
	LingState *s, const SparkStageRunnerStep *step, const uint32_t *kept, const LingLayer *l, SparkGpuStream st)
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	uint32_t seqs = step->sequences, kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c),
		rsum = !!c->kda_conv_rounded_sum;
	uint8_t *pool = s->kda_state + (uint64_t)l->recurrent_index * base->slots * s->kda_state_bytes;
	uint16_t *win = s->kda_window + (uint64_t)l->recurrent_index * base->slots * (s->kda_window_bytes / 2u);
	SparkGpuError cerr = step->rows <= LM_CAUSAL_CONV_SERIAL_ROWS * seqs
		? LingSkl2_ling_kda_conv_split_serial_256(S2D(seqs, (kda_ch + LG_THREADS - 1u) / LG_THREADS, st), win,
			step->recurrent_index, step->sequence_row_begin, kept, LingReplayQkv(s, l), l->kda_conv, s->query, s->key, s->value,
			kda_ch, kda_w, seqs, 1u, rsum, step->sequence_row_indices, 0)
		: LingSkl2_ling_kda_conv_split_tiled_256(S2D(seqs,
			(kda_ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, st), win, step->recurrent_index,
			step->sequence_row_begin, kept, LingReplayQkv(s, l), l->kda_conv, s->query, s->key, s->value, 0, kda_ch, kda_w,
			seqs, 1u, rsum, step->sequence_row_indices);
	STG_GPU(cerr);
	STG_GPU(LmDeltaRuleColumnLaunchC(
		c->kda_dim, pool, (uint32_t)s->kda_state_bytes, step->recurrent_index, step->sequence_row_begin,
		kept, s->query, s->key, s->value, LingReplayRetention(s, l), LingReplayWriteGate(s, l),
		s->kda_mixed, LingKdaRankHeads(c), 1u, seqs, 1u, step->sequence_row_indices, st, 0, 0, 0));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	LingState *s = (LingState *)model;
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	SparkGpuStream st = (SparkGpuStream)stream_void;
	STG_REQ(c->verify_rows && kept && step->rows, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(step->rows <= c->verify_rows && step->sequences, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(step->sequences <= base->slots, SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < c->layers; ++i )
	{
		if ( !LingIsAttnLayer(c, i) ) STG_OK(LgKeepKdaLayer(s, step, kept, &s->layers[i], st));
	}
	if ( step->tree )
	{
		bool ok = step->sequences == 1u && step->slots;
		STG_REQ(ok && step->sequence_of_row && step->sequence_row_indices, SPARK_STATUS_INVALID_ARGUMENT);
		uint32_t sb = LingKvSlotBytes(c);
		STG_OK(CudaStageKeepMoveViewsC(
			c->page_slots, c->page_slots * sb, sb, base, s->kv_views, LingAttnLayers(c),
			LingSlot(c), c->verify_rows, step, kept, st, false));
	}
	return CudaStageLaunched();
}

static inline void LgFillAttnSizes(const LingState *s, uint32_t lane, uint64_t sz[36])
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	uint64_t rows = base->max_rows, vrows = !lane ? c->verify_rows : 0u, deg = base->tp_degree,
		width = rows * c->hidden * 2u;
	uint64_t kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c),
		kda_l = LingKdaLayers(c), mla_rh = LingMlaRankHeads(c), slot = LingSlot(c), gqa_rf = LingGqaRankFused(c),
		gqa_rw = LingGqaRankWidth(c),
		snap = vrows ? LmDeltaRuleSnapshotBytes(LingKdaRankHeads(c), c->kda_dim, c->kda_dim) : 0u;
	uint64_t tmp[36] = {
		width, width, rows * kda_ch * 2u, rows * c->kda_rank * 2u, rows * c->kda_rank * 2u,
		rows * kda_w * 2u, rows * kda_w * 2u, rows * kda_rh * 2u, rows * kda_w * 2u, rows * kda_w * 2u,
		rows * kda_w * 2u, rows * kda_w * 4u, rows * kda_rh * 4u, rows * kda_w * 2u,
		kda_l * vrows * kda_ch * 2u, kda_l * vrows * kda_w * 4u, kda_l * vrows * kda_rh * 4u, snap,
		rows * c->q_lora * 2u, rows * mla_rh * LingQkDim(c) * 2u, rows * mla_rh * c->latent * 2u,
		rows * mla_rh * slot * 2u, rows * slot * 2u, deg * rows * mla_rh * slot * 2u,
		deg * s->partial_stride * 4u, deg * s->partial_stride * 4u, rows * gqa_rf * 2u,
		deg * rows * gqa_rf * 2u, rows * LingGqaFused(c) * 2u, rows * LingGqaWidth(c) * 2u,
		LingIsGqa(c) ? rows * slot * 2u : 0u, rows * gqa_rw * 2u, rows * gqa_rw * 2u,
		rows * mla_rh * c->latent * 2u, rows * mla_rh * c->value_dim * 2u, rows * mla_rh * 2u
	};
	memcpy(sz, tmp, sizeof(tmp));
}

static inline uint64_t LingPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	LingState *s = (LingState *)model;
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	uint64_t rows = base->max_rows, slots = !lane ? base->slots : 0u,
		routes = rows * c->top_k;
	uint64_t grps = c->local_experts + 2u,
		width = rows * c->hidden * 2u;
	uint64_t kda_l = LingKdaLayers(c),
		sb4 = (uint64_t)base->slots * 4u;
	uint64_t sz[62];
	LgFillAttnSizes(s, lane, sz);
	uint64_t tail[26] = {
		rows * 2u * s->ffn_rows * 2u, rows * s->ffn_rows * 2u, rows * c->experts * 4u,
		routes * 4u, routes * 4u, routes * 4u, grps * 4u, routes * 4u, routes * 4u, grps * 4u, grps * 4u,
		(c->local_experts + 1u) * 4u, routes * 4u, routes * c->moe_inter * 2u, routes * c->moe_inter * 2u,
		routes * c->moe_inter * 2u, routes * c->hidden * 2u, rows * 2u * c->shared_rows * 2u,
		rows * c->shared_rows * 2u, width, kda_l * slots * s->kda_state_bytes,
		kda_l * slots * s->kda_window_bytes, 4u, sb4, sb4, sb4
	};
	memcpy(sz + 36, tail, sizeof(tail));
	return StagePlaceSpan(s, offsetof(LingState, normed), sz, 62u, base_ptr);
}

static inline SparkStatus LingShapeFn(void *model)
{
	LingState *s = (LingState *)model;
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	s->kda_state_bytes = (uint64_t)LingKdaRankHeads(c) * c->kda_dim * c->kda_dim * 4u;
	s->kda_window_bytes = (uint64_t)LingKdaChannels(c) * c->conv * 2u;
	uint64_t rec = LingIsGqa(c)
		? LmGqaShardRecordFloats(c->gqa_heads, c->gqa_head_dim, base->tp_degree)
		: (uint64_t)LingMlaRankHeads(c) * LingRecord(c);
	s->partial_stride = CudaStageRecordStride(base->max_rows, rec, c->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t LingAccepts(const SparkStageRunnerConfiguration *conf)
{
	uint32_t cd = conf->linear_weight_codec;
	return (cd == SPARK_WEIGHT_CODEC_BF16 || cd == SPARK_WEIGHT_CODEC_FP8_E4M3) ? 1u : 0u;
}

static inline SparkStatus LingConfigFn(void *model, const SparkStageRunnerConfiguration *conf)
{
	STG_REQ(model != 0, SPARK_STATUS_INVALID_ARGUMENT);
	LingState *s = (LingState *)model;
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	uint32_t bdims[3] = { c->hidden, c->layers, c->vocab };
	uint32_t mdims[3] = { c->experts, c->local_experts, c->top_k };
	STG_OK(StageCheckBasePack(c->tag, &s->pack.pack, conf, bdims));
	STG_OK(StageCheckMoePack(c->tag, &s->pack.pack, conf->tp_rank, mdims, &s->expert_first));
	SparkStatus ps = SparkNamedPackConfigU32(&s->pack.pack, "ffn_rows", &s->ffn_rows);
	STG_REQ(ps == SPARK_STATUS_OK, SPARK_STATUS_PARSE_ERROR);
	STG_REQ(!c->dense_layers || (s->ffn_rows && (s->ffn_rows % 64u) == 0u), SPARK_STATUS_TARGET_MISMATCH);
	if ( LingIsGqa(c) && LmGqaShardGeometryValid(c->gqa_heads, c->gqa_kv_heads, c->gqa_head_dim, base->tp_degree) == 0u )
	{
		fprintf(stderr, "%s: %u query heads over %u KV heads do not shard over %u ranks\n",
			c->tag, c->gqa_heads, c->gqa_kv_heads, base->tp_degree);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingHeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	LingState *s = (LingState *)model;
	const LingConfig *c = LingCfg(s);
	g->tree_verify = !!c->verify_rows;
	g->head_norm_round_first = !!c->norm_round_first;
	return CudaStageHeadCheckC(
		c->tag, &s->pack.pack, LingBaseC(s)->tp_degree, c->vocab, c->hidden, g, false, false, true);
}

typedef struct LgWeightSpec
{
	const char *name;
	LingWeight *field;
	uint64_t rows;
	uint32_t cols;
} LgWeightSpec;

static inline SparkStatus LgAddWeight(LingState *s, CudaStageTensors *t, uint32_t idx, const LgWeightSpec *sp)
{
	char full_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	snprintf(full_name, sizeof(full_name), "layers.%u.%s", idx, sp->name);
	if ( SparkNamedPackEntryLoad(&s->pack.pack, full_name, &entry) == SPARK_STATUS_OK )
	{
		if ( strcmp(entry.kind, "mxfp4_e2m1") == 0 )
		{
			sp->field->codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
			CudaStageTensorsAdd(
				t, sp->name, "mxfp4_e2m1",
				SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, sp->rows, sp->cols), &sp->field->weight, 0u);
			CudaStageTensorsAddScaled(
				t, sp->name, ".scale", "e8m0",
				SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, 1u, sp->rows, sp->cols), &sp->field->scale, 0u);
			return SPARK_STATUS_OK;
		}
		if ( strcmp(entry.kind, "fp8_e4m3") == 0 )
		{
			sp->field->codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
			return CudaStageTensorsAddFp8BlockChecked(
				t, LingCfg(s)->tag, idx, sp->name, sp->rows, sp->cols,
				LG_FP8_BLOCK, &sp->field->weight, &sp->field->scale);
		}
	}
	sp->field->codec = SPARK_WEIGHT_CODEC_BF16;
	sp->field->scale = 0;
	StageAddBf16(t, sp->name, sp->rows * sp->cols, &sp->field->weight);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgAddWeights(
	LingState *s, CudaStageTensors *t, uint32_t idx, const LgWeightSpec *items, size_t cnt)
{
	for ( size_t i = 0u; i < cnt; ++i ) STG_OK(LgAddWeight(s, t, idx, &items[i]));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgAddMlaTensors(LingState *s, uint32_t idx, CudaStageTensors *t, LingLayer *l)
{
	const LingConfig *c = LingCfg(s);
	uint32_t mla_rh = LingMlaRankHeads(c), qk = LingQkDim(c);
	if ( c->q_lora )
	{
		const LgWeightSpec qa = { "mla_q_a", &l->mla_q_a, c->q_lora, c->hidden };
		const LgWeightSpec qb = { "mla_q_b", &l->mla_q_b, (uint64_t)mla_rh * qk, c->q_lora };
		STG_OK(LgAddWeight(s, t, idx, &qa));
		StageAddF32(t, "mla_q_norm", c->q_lora, &l->mla_q_norm);
		STG_OK(LgAddWeight(s, t, idx, &qb));
	}
	else
	{
		const LgWeightSpec q = { "mla_q", &l->mla_q, (uint64_t)mla_rh * qk, c->hidden };
		STG_OK(LgAddWeight(s, t, idx, &q));
	}
	const LgWeightSpec kva = { "mla_kv_a", &l->mla_kv_a, LingSlot(c), c->hidden };
	const LgWeightSpec out = { "mla_out", &l->mla_out, c->hidden, mla_rh * c->value_dim };
	STG_OK(LgAddWeight(s, t, idx, &kva));
	StageAddF32(t, "mla_kv_norm", c->latent, &l->mla_kv_norm);
	const StageNamedSpan bf[3] = {
		{ "mla_uk", (uint64_t)mla_rh * c->latent * c->nope, &l->mla_uk },
		{ "mla_uv", (uint64_t)mla_rh * c->value_dim * c->latent, &l->mla_uv },
		{ "mla_gate", (uint64_t)mla_rh * c->hidden, &l->mla_gate }
	};
	StageAddBf16Table(t, bf, 3u);
	return LgAddWeight(s, t, idx, &out);
}

static inline SparkStatus LgAddKdaTensors(LingState *s, uint32_t idx, CudaStageTensors *t, LingLayer *l)
{
	const LingConfig *c = LingCfg(s);
	uint32_t kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c),
		fg_in = c->kda_rank ? c->kda_rank : c->hidden;
	const LgWeightSpec qkv = { "kda_qkv", &l->kda_qkv, kda_ch, c->hidden };
	STG_OK(LgAddWeight(s, t, idx, &qkv));
	if ( c->kda_rank )
	{
		const LgWeightSpec fa = { "kda_f_a", &l->kda_f_a, c->kda_rank, c->hidden };
		STG_OK(LgAddWeight(s, t, idx, &fa));
	}
	const LgWeightSpec kf = { "kda_f", &l->kda_f, kda_w, fg_in };
	STG_OK(LgAddWeight(s, t, idx, &kf));
	if ( c->kda_rank )
	{
		const LgWeightSpec ga = { "kda_g_a", &l->kda_g_a, c->kda_rank, c->hidden };
		STG_OK(LgAddWeight(s, t, idx, &ga));
	}
	const LgWeightSpec kg = { "kda_g", &l->kda_g, kda_w, fg_in };
	const LgWeightSpec ko = { "kda_out", &l->kda_out, c->hidden, kda_w };
	STG_OK(LgAddWeight(s, t, idx, &kg));
	StageAddBf16(t, "kda_beta", (uint64_t)kda_rh * c->hidden, &l->kda_beta);
	StageAddBf16(t, "kda_conv", (uint64_t)kda_ch * c->conv, &l->kda_conv);
	StageAddF32(t, "kda_a_log", kda_rh, &l->kda_a_log);
	StageAddF32(t, "kda_dt_bias", kda_w, &l->kda_dt_bias);
	StageAddBf16(t, "kda_norm", c->kda_dim, &l->kda_norm);
	return LgAddWeight(s, t, idx, &ko);
}

static inline SparkStatus LingLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	LingState *s = (LingState *)model;
	const LingConfig *c = LingCfg(s);
	LingLayer *l = &s->layers[index];
	uint32_t hid = c->hidden;
	StageAddF32(t, "input_norm", hid, &l->input_norm);
	StageAddF32(t, "post_norm", hid, &l->post_norm);
	if ( LingIsAttnLayer(c, index) && LingIsGqa(c) )
	{
		uint64_t rw = LingGqaRankWidth(c);
		StageAddBf16(t, "gqa_qkv", (uint64_t)LingGqaRankFused(c) * hid, &l->gqa_qkv);
		StageAddBf16(t, "gqa_gate", rw * hid, &l->gqa_gate);
		StageAddBf16(t, "gqa_out", hid * rw, &l->gqa_out);
	}
	else if ( LingIsAttnLayer(c, index) ) STG_OK(LgAddMlaTensors(s, index, t, l));
	else STG_OK(LgAddKdaTensors(s, index, t, l));
	if ( index < c->dense_layers )
	{
		LgWeightSpec dn[2] = {
			{ "ffn_gate_up", &l->ffn_gate_up, (uint64_t)2u * s->ffn_rows, hid },
			{ "ffn_down", &l->ffn_down, hid, s->ffn_rows }
		};
		return LgAddWeights(s, t, index, dn, 2u);
	}
	uint64_t le = c->local_experts;
	StageAddBf16(t, "router", (uint64_t)c->experts * hid, &l->router);
	StageAddF32(t, "expert_bias", c->experts, &l->expert_bias);
	LgWeightSpec mw[3] = {
		{ "moe_w1", &l->moe_w1, le * c->moe_inter, hid },
		{ "moe_w3", &l->moe_w3, le * c->moe_inter, hid },
		{ "moe_w2", &l->moe_w2, le * hid, c->moe_inter }
	};
	STG_OK(LgAddWeights(s, t, index, mw, 3u));
	StageAddBf16(t, "shared_gate_up", (uint64_t)2u * c->shared_rows * hid, &l->shared_gate_up);
	StageAddBf16(t, "shared_down", (uint64_t)c->shared_rows * hid, &l->shared_down);
	return SPARK_STATUS_OK;
}

STAGE_DEFINE_HYBRID_ARRANGE(LingArrangeFn, LingState, LingConfig, LingCfg, LingIsAttnLayer)

static inline uint32_t LingRecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const LingState *s = (const LingState *)model;
	uint32_t kl = LingKdaLayers(LingCfg(s));
	parts[0] = (CudaStageRecurrent){ s->kda_state, s->kda_state_bytes, kl };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->kda_window, s->kda_window_bytes, kl };
	return 2u;
}

static inline uint32_t LingReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const LingState *s = (const LingState *)model;
	return CudaStageStandardReport(LingBaseC(s), fields, s->ffn_rows, s->expert_first);
}

static inline void LingLaneSharedCopy(void *to, const void *from)
{
	LingState *d = (LingState *)to;
	const LingState *s = (const LingState *)from;
	d->kda_state = s->kda_state;
	d->kda_window = s->kda_window;
	d->pack.base.kv_error = s->pack.base.kv_error;
}

static inline void LingInitSpec(CudaStageKvViewDesc kv[1], SparkGpuStageSpec *spec, const LingConfig *c)
{
	uint32_t sb = LingKvSlotBytes(c);
	kv[0] = (CudaStageKvViewDesc){
		0u, LingAttnLayers(c), 0u, c->page_slots, c->page_slots * sb, sb, 0u, offsetof(LingState, kv_views), 0
	};
	*spec = (SparkGpuStageSpec){
		c->tag, c->report_tag, c, c->tp_degree, c->hidden, c->vocab, c->layers, c->norm_epsilon,
		LG_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(LingState), SPARK_STATUS_OK, kv, 1u,
		LingAccepts, 0, LingConfigFn, LingShapeFn, LingPlan, LingHeadFn, 0, LingLayerTensorsFn, 0, 0,
		LingArrangeFn, 0, 0, LingRecurrentPartsFn, LingReportFieldsFn, 0, 0, LingLaneSharedCopy, 0, 0
	};
}

#define LING_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN) \
	CUDA_STAGE_DEFINE_OPEN(PREFIX, PREFIX##Open, 1u, LingInitSpec, CFG) \
	SPARK_GPU_STAGE_DEFINE_INTERFACE( \
		INTERFACE_FN, TAG_STR, NAME_STR, "official", PREFIX##Open, LingStep, \
		LingStepBegin, LingStepLayer, LingStepEnd, LingFrame, \
		.lane = SparkGpuStageLane, .keep_rows = LingKeepRows)
