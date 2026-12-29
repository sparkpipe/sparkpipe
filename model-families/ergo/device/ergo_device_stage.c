#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_ext.h"
#include "sparkpipe/spark_ergo_device_stage.h"

#define EG_ALIGN 128u
#define EG_LAYERS 64u

static const uint32_t kHidden = 8192u, kVocab = 262144u, kFullLayers = 16u, kHeads = 64u, kKvHeads = 8u,
    kHeadDim = 128u;
static const uint32_t kWindow = 512u, kDenseInter = 32768u, kSharedInter = 8192u, kMoeInter = 4096u;
static const uint32_t kExperts = 256u, kTopK = 8u;
static const float kEps = 1.0e-12f, kRopeTheta = 1000000.0f, kAttnScale = 0.08838834764831845f;
static const float kRoutedScale = 2.8284271247461903f;

static bool ErgoIsFull(uint32_t layer) { return ((layer + 1u) % 4u) == 0u; }

typedef struct ErgoDeviceLayer
{
	SparkTensor input_norm, post_attn_norm, post_attn_scale, ffn_norm, post_ffn_norm, post_ffn_scale;
	SparkTensor ffn_up, ffn_down, router, router_bias, expert_norm, shared_up, shared_down, shared_norm;
	SparkDeviceAttentionWeights attention;
	SparkDeviceExpertMatrix moe_up, moe_down;
} ErgoDeviceLayer;

typedef struct ErgoDeviceState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, dense_rows, shared_rows, local_experts;
	SparkDeviceAttentionShape sliding, full;
	SparkDeviceAttentionRope sliding_rope, full_rope;
	ErgoDeviceLayer layers[EG_LAYERS];
	SparkTensor normed, partial, shared_out, dense_act, router_logits;
	SparkDeviceAttentionScratch attention;
	SparkDeviceExpertsScratch experts;
} ErgoDeviceState;

SDS_PRE_INIT_U32(ErgoDevicePreInit, ErgoDeviceState, tp_degree)

static void ErgoDeviceShapes(void *raw)
{
	ErgoDeviceState *s = (ErgoDeviceState *)raw;
	s->dense_rows = kDenseInter / s->tp_degree;
	s->shared_rows = kSharedInter / s->tp_degree;
	s->local_experts = kExperts / s->tp_degree;
	s->base.shape = (SparkDeviceStageShape){
		.tag = "sparkpipe_ergo_device", .hidden = kHidden, .vocab = kVocab, .layers = EG_LAYERS,
		.kv_layers = EG_LAYERS, .kv_heads = kKvHeads, .kv_head_dimension = kHeadDim, .pack_alignment = EG_ALIGN,
		.epsilon = kEps, .post_epsilon = kEps, .projection = SPARK_PROJECTION_GEMV
	};
	s->sliding = (SparkDeviceAttentionShape){
		.heads = kHeads, .kv_heads = kKvHeads, .head_dimension = kHeadDim, .rope_dimension = kHeadDim,
		.rope_theta = kRopeTheta, .epsilon = kEps, .scale = kAttnScale, .window = kWindow,
		.rope_rounding = SPARK_ROPE_ROUNDING_TERMS
	};
	s->full = s->sliding;
	s->full.rope_dimension = 0u;
	s->full.window = 0u;
}

static SparkStatus ErgoDeviceConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	ErgoDeviceState *state = (ErgoDeviceState *)raw;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = {
		{ "hidden", kHidden }, { "layers", EG_LAYERS }, { "full_layers", kFullLayers },
		{ "vocab_rows", SparkCeilDivU32(kVocab, state->tp_degree) }, { "dense_rows", state->dense_rows },
		{ "shared_rows", state->shared_rows }, { "sliding_window", kWindow }, { "experts", kExperts },
		{ "local_experts", state->local_experts }, { "top_k", kTopK }, { "moe_intermediate", kMoeInter }
	};
	return SparkDeviceStageExpectConfig(&state->base.stage, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static uint32_t ErgoDeviceScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	ErgoDeviceState *state = (ErgoDeviceState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, fused = SparkDeviceAttentionFusedWidth(&state->sliding);
	const uint64_t query = SparkDeviceAttentionQueryWidth(&state->sliding);
	const uint64_t kv = SparkDeviceAttentionKvWidth(&state->sliding);
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * kHidden * 2u, &state->normed }, { rows * kHidden * 2u, &state->partial },
		{ rows * kHidden * 2u, &state->shared_out }, { rows * ffn * 2u, &state->dense_act },
		{ rows * kExperts * sizeof(float), &state->router_logits }, { rows * fused * 2u, &state->attention.qkv },
		{ state->tp_degree > 1u ? rows * fused / state->tp_degree * 2u : 0u, &state->attention.qkv_local },
		{ state->tp_degree > 1u ? rows * fused * 2u : 0u, &state->attention.qkv_gathered },
		{ rows * query * 2u, &state->attention.query }, { rows * kv * 2u, &state->attention.key },
		{ rows * kv * 2u, &state->attention.value }, { rows * query * 2u, &state->attention.gated },
		{ SparkOpsAttentionScratchBytes(s->max_rows, kHeads, kHeadDim, s->max_positions), &state->attention.records }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, rows * kTopK, kMoeInter, kHidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

SDS_AFTER_RESERVE_ATTN2(ErgoDeviceAfterReserve, ErgoDeviceState, sliding, sliding_rope, full, full_rope)

static SparkStatus ErgoBindMoeLayer(ErgoDeviceState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	ErgoDeviceLayer *l = &state->layers[i];
	const uint64_t hb = (uint64_t)kHidden * sizeof(float);
	const SdsTensorSpec mt[] = {
		{ "router", "bf16", (uint64_t)kExperts * kHidden * 2u, &l->router },
		{ "router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias },
		{ "expert_output_norm", "f32", (uint64_t)state->local_experts * hb, &l->expert_norm },
		{ "shared_up", "bf16", (uint64_t)state->shared_rows * kHidden * 2u, &l->shared_up },
		{ "shared_down", "bf16", (uint64_t)kHidden * state->shared_rows * 2u, &l->shared_down },
		{ "shared_output_norm", "f32", hb, &l->shared_norm }
	};
	SparkStatus status = SdsBindLayerTensors(s, weights, i, mt, 6u);
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(s, weights, i, "moe_up", ".", state->local_experts, kTopK,
		kMoeInter, kHidden, SPARK_MXFP4_GROUP, &l->moe_up));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(s, weights, i, "moe_down", ".", state->local_experts, kTopK,
		kHidden, kMoeInter, SPARK_MXFP4_GROUP, &l->moe_down));
	return status;
}

static SparkStatus ErgoBindLayer(ErgoDeviceState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	ErgoDeviceLayer *l = &state->layers[i];
	const uint64_t hb = (uint64_t)kHidden * sizeof(float);
	const SdsTensorSpec base[] = {
		{ "input_norm", "f32", hb, &l->input_norm }, { "post_attn_norm", "f32", hb, &l->post_attn_norm },
		{ "post_attn_res_scale", "f32", hb, &l->post_attn_scale }, { "ffn_norm", "f32", hb, &l->ffn_norm },
		{ "post_ffn_norm", "f32", hb, &l->post_ffn_norm }, { "post_ffn_res_scale", "f32", hb, &l->post_ffn_scale }
	};
	SparkStatus status = SdsBindLayerTensors(s, weights, i, base, 6u);
	SPARK_TRY(status, SparkDeviceAttentionBind(s, weights, i, ErgoIsFull(i) ? &state->full : &state->sliding,
		&l->attention));
	if ( i > 0u )
		return status == SPARK_STATUS_OK ? ErgoBindMoeLayer(state, weights, i) : status;
	const SdsTensorSpec dt[] = {
		{ "ffn_up", "bf16", (uint64_t)state->dense_rows * kHidden * 2u, &l->ffn_up },
		{ "ffn_down", "bf16", (uint64_t)kHidden * state->dense_rows * 2u, &l->ffn_down }
	};
	return status == SPARK_STATUS_OK ? SdsBindLayerTensors(s, weights, i, dt, 2u) : status;
}

static SparkStatus ErgoDeviceBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	ErgoDeviceState *state = (ErgoDeviceState *)raw;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < EG_LAYERS && status == SPARK_STATUS_OK; i++ )
		status = ErgoBindLayer(state, weights, i);
	return status;
}

static SparkStatus ErgoDevicePostBranch(ErgoDeviceState *state, const SparkDeviceFrame *frame,
	SparkTensor norm, SparkTensor scale)
{
	const SparkBranchNormParams p = {
		.rows = frame->t.rows, .dimension = kHidden, .branch_stride = kHidden,
		.hidden_stride = kHidden, .branches = 1u, .has_scalar = 2u, .epsilon = kEps
	};
	return SparkOpsRmsNormBranches(state->base.stage.ops, frame->queue, frame->t.hidden,
		state->partial, 0, 0, 0, norm, &scale, &p);
}

static SparkStatus ErgoDeviceSharedFfn(ErgoDeviceState *state, const SparkDeviceFrame *frame,
	const ErgoDeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkNormParams sn = SparkDeviceStageNormParams(rows, kHidden, kEps);
	SparkStatus status = SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->shared_up,
		state->dense_act, state->shared_rows, rows, kHidden, state->shared_rows);
	SPARK_TRY(status, SparkStageRelu2(s, frame->queue, state->dense_act, rows, state->shared_rows));
	SPARK_TRY(status, SparkDeviceLinear(s, frame->queue, state->dense_act, state->shared_rows, l->shared_down,
		state->shared_out, kHidden, rows, state->shared_rows, kHidden));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->queue, state->partial, rows));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->queue, state->shared_out, rows));
	SPARK_TRY(status, SparkOpsRmsNormResidual(s->ops, frame->queue, state->shared_out, 0, l->shared_norm,
		state->shared_out, &sn));
	SPARK_TRY(status, SparkOpsAddRows(s->ops, frame->queue, state->partial, state->shared_out, rows, kHidden, kHidden,
		kHidden));
	return status;
}

static SparkStatus ErgoRunRoutedMxfp(ErgoDeviceState *state, const SparkDeviceFrame *frame,
	const ErgoDeviceLayer *l, uint32_t routes)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkGemvParams up_p = {
		.rows = routes, .input_dimension = kHidden, .input_stride = kHidden, .route_divisor = kTopK,
		.output_dimension = kMoeInter, .output_stride = kMoeInter,
		.projection = SPARK_PROJECTION_GEMV, .row_exact = s->step_exact
	};
	SparkGemvParams dn_p = {
		.rows = routes, .input_dimension = kMoeInter, .input_stride = kMoeInter, .route_divisor = 1u,
		.output_dimension = kHidden, .output_stride = kHidden,
		.projection = SPARK_PROJECTION_GEMV, .row_exact = s->step_exact
	};
	SparkStatus status = SparkOpsLinearRoutedMxfp4(s->ops, frame->queue, state->normed, l->moe_up.values,
		l->moe_up.scale, state->experts.act, state->experts.experts, state->local_experts, &up_p);
	SPARK_TRY(status, SparkStageRelu2(s, frame->queue, state->experts.act, routes, kMoeInter));
	SPARK_TRY(status, SparkOpsLinearRoutedMxfp4(s->ops, frame->queue, state->experts.act, l->moe_down.values,
		l->moe_down.scale, state->experts.out, state->experts.experts, state->local_experts, &dn_p));
	return status;
}

static SparkStatus ErgoDeviceMoe(ErgoDeviceState *state, const SparkDeviceFrame *frame, const ErgoDeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, routes = rows * kTopK;
	SparkRouteParams route;
	const SparkNormParams en = {
		.rows = routes, .dimension = kHidden, .input_stride = kHidden, .output_stride = kHidden,
		.has_addend = 2u, .write_sum = state->local_experts, .epsilon = kEps, .weightless = 2u
	};
	SparkStatus status = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->router,
		l->router_bias, state->router_logits, &state->experts, rows, kHidden, kExperts,
		state->local_experts, kTopK, state->tp_degree, kRoutedScale, 1u, 0u, 0u, 0u, kHidden, &route);
	SPARK_TRY(status, ErgoRunRoutedMxfp(state, frame, l, routes));
	SPARK_TRY(status, SparkOpsRmsNormResidual(s->ops, frame->queue, state->experts.out,
		&state->experts.experts, l->expert_norm, state->experts.out, &en));
	SPARK_TRY(status, SparkOpsRouteCombineWeighted(s->ops, frame->queue, state->experts.out, state->experts.weights,
		state->partial, &route));
	SPARK_TRY(status, ErgoDeviceSharedFfn(state, frame, l));
	return status;
}

static SparkStatus ErgoDeviceStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	ErgoDeviceState *state = (ErgoDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	for ( uint32_t i = 0u; i < EG_LAYERS && status == SPARK_STATUS_OK; i++ )
	{
		const ErgoDeviceLayer *l = &state->layers[i];
		const bool full = ErgoIsFull(i);
		status = SparkDeviceStageRmsNorm(s, &frame, l->input_norm, state->normed);
		SPARK_TRY(status, SparkDeviceAttention(s, frame.queue, full ? &state->full : &state->sliding,
			full ? &state->full_rope : &state->sliding_rope, &frame.t, &l->attention, i, &state->attention,
			state->normed, state->partial));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, ErgoDevicePostBranch(state, &frame, l->post_attn_norm, l->post_attn_scale));
		SPARK_TRY(status, SparkDeviceStageRmsNorm(s, &frame, l->ffn_norm, state->normed));
		if ( i == 0u )
		{
			SPARK_TRY(status, SparkDeviceLinear(s, frame.queue, state->normed, kHidden, l->ffn_up, state->dense_act,
				state->dense_rows, frame.t.rows, kHidden, state->dense_rows));
			SPARK_TRY(status, SparkStageRelu2(s, frame.queue, state->dense_act, frame.t.rows, state->dense_rows));
			SPARK_TRY(status, SparkDeviceLinear(s, frame.queue, state->dense_act, state->dense_rows, l->ffn_down,
				state->partial, kHidden, frame.t.rows, state->dense_rows, kHidden));
			SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		}
		else
			SPARK_TRY(status, ErgoDeviceMoe(state, &frame, l));
		SPARK_TRY(status, ErgoDevicePostBranch(state, &frame, l->post_ffn_norm, l->post_ffn_scale));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	return status;
}

SDS_KEEP_ATTN_FNS(ErgoDeviceKeepRows, ErgoKeepShape, ErgoDeviceState, EG_LAYERS, ErgoIsFull(i), full, sliding)
SDS_SPEC_AND_BIND(ergo_device_spec, ErgoDeviceBindDevice, ErgoDeviceState, 1u, ErgoDevicePreInit,
	ErgoDeviceShapes, ErgoDeviceConfigure, 0, ErgoDeviceScratchSlices, ErgoDeviceAfterReserve, ErgoDeviceBindWeights)
SDS_DEFINE_TP4_U32(SparkErgoDeviceStageModelAt, Ergo, amazon_ergo, "sparkpipe_ergo_device", "amazon-ergo",
	ergo_device_spec, ErgoDeviceStep, ErgoDeviceKeepRows, ErgoDeviceBindDevice)
