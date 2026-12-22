#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_beam_device_stage.h"
#include "sparkpipe/spark_beam_model.h"

#define BM_ALIGN 128u
#define BM_LAYERS SPARK_BEAM_MODEL_LAYERS
#define BM_FP8_BLOCK 128u

static const uint32_t kHidden = SPARK_BEAM_MODEL_HIDDEN, kVocab = SPARK_BEAM_MODEL_VOCAB;
static const uint32_t kHeads = SPARK_BEAM_MODEL_HEADS, kKvHeads = SPARK_BEAM_MODEL_KV_HEADS, kHeadDim = SPARK_BEAM_MODEL_HEAD_DIM;
static const uint32_t kWindow = SPARK_BEAM_MODEL_WINDOW, kDenseLayers = SPARK_BEAM_MODEL_DENSE_LAYERS;
static const uint32_t kMoeInter = SPARK_BEAM_MODEL_MOE_INTER, kExperts = SPARK_BEAM_MODEL_EXPERTS, kTopK = SPARK_BEAM_MODEL_TOP_K;
static const float kEps = SPARK_BEAM_MODEL_RMS_EPS;

typedef struct BeamLayer
{
	SparkTensor input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm, router, router_bias;
	SparkDeviceAttentionWeights attention;
	SparkDeviceFfnWeights ffn;
	SparkDeviceExpertMatrix gate, up, down;
	uint32_t router_f32;
} BeamLayer;

typedef struct BeamState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, dense_rows, local_experts, is_fp8;
	SparkDeviceAttentionShape sliding, full;
	SparkDeviceAttentionRope sliding_rope, full_rope;
	BeamLayer layers[BM_LAYERS];
	SparkTensor normed, partial, router_logits;
	SparkDeviceAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} BeamState;

static void BeamPreInit(void *raw, const void *variant) { ((BeamState *)raw)->tp_degree = *(const uint32_t *)variant; }

static void BeamShapes(void *raw)
{
	BeamState *s = (BeamState *)raw;
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_beam_device", .hidden = kHidden, .vocab = kVocab, .layers = BM_LAYERS,
		.kv_layers = BM_LAYERS, .kv_heads = kKvHeads, .kv_head_dimension = kHeadDim, .pack_alignment = BM_ALIGN, .epsilon = kEps,
		.post_epsilon = kEps, .logit_softcap = SPARK_BEAM_MODEL_LOGIT_SOFTCAP, .projection = SPARK_PROJECTION_GEMV };
	s->sliding = (SparkDeviceAttentionShape){ .heads = kHeads, .kv_heads = kKvHeads, .head_dimension = kHeadDim, .rope_dimension = kHeadDim,
		.rope_theta = SPARK_BEAM_MODEL_ROPE_THETA, .epsilon = kEps, .scale = SPARK_BEAM_MODEL_ATTN_SCALE,
		.output_gate = SPARK_ATTENTION_GATE_SIGMOID_BF16, .gate_projection = 1u, .window = kWindow, .rope_rounding = SPARK_ROPE_ROUNDING_TERMS };
	s->full = s->sliding;
	s->full.rope_dimension = 0u;
	s->full.window = 0u;
}

static SparkStatus BeamConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	BeamState *state = (BeamState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", BM_LAYERS },
		{ "full_layers", SPARK_BEAM_MODEL_FULL_LAYERS }, { "dense_layers", kDenseLayers },
		{ "vocab_rows", SparkCeilDivU32(kVocab, state->tp_degree) }, { "sliding_window", kWindow },
		{ "experts", kExperts }, { "top_k", kTopK }, { "moe_intermediate", kMoeInter } };
	SparkStatus status = SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
	SPARK_TRY(status, SparkNamedPackConfigU32(&s->pack, "dense_rows", &state->dense_rows));
	SPARK_TRY(status, SparkNamedPackConfigU32(&s->pack, "local_experts", &state->local_experts));
	if ( status == SPARK_STATUS_OK && SparkNamedPackConfigU32(&s->pack, "is_fp8", &state->is_fp8) != SPARK_STATUS_OK ) state->is_fp8 = 0u;
	if ( status == SPARK_STATUS_OK && (state->dense_rows == 0u || state->local_experts == 0u) )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_INVALID_ARGUMENT, "beam pack needs nonzero dense_rows and local_experts");
	return status;
}

static uint32_t BeamScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	BeamState *state = (BeamState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, hidden = kHidden, routes = rows * kTopK;
	const uint64_t fused = SparkDeviceAttentionFusedWidth(&state->sliding);
	const uint64_t query = SparkDeviceAttentionQueryWidth(&state->sliding), kv = SparkDeviceAttentionKvWidth(&state->sliding);
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial },
		{ rows * kExperts * sizeof(float), &state->router_logits }, { rows * fused * 2u, &state->attention.qkv },
		{ state->tp_degree > 1u ? rows * fused / state->tp_degree * 2u : 0u, &state->attention.qkv_local },
		{ state->tp_degree > 1u ? rows * fused * 2u : 0u, &state->attention.qkv_gathered },
		{ rows * query * 2u, &state->attention.query }, { rows * kv * 2u, &state->attention.key },
		{ rows * kv * 2u, &state->attention.value }, { rows * query * 2u, &state->attention.gate },
		{ rows * query * 2u, &state->attention.gated },
		{ SparkOpsAttentionScratchBytes(s->max_rows, kHeads, kHeadDim, s->max_positions), &state->attention.records },
		{ rows * 2u * state->dense_rows * 2u, &state->ffn_scratch.gate_up }, { rows * state->dense_rows * 2u, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(fused, 2u * (uint64_t)state->dense_rows) * hidden * 2u, &s->dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, hidden, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus BeamAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	BeamState *s = (BeamState *)raw;
	(void)request;
	SparkDeviceAttentionRopePrepare(&s->sliding, &s->sliding_rope);
	SparkDeviceAttentionRopePrepare(&s->full, &s->full_rope);
	return SPARK_STATUS_OK;
}

static SparkStatus BeamBindExpert(BeamState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t i, const char *name,
	uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *matrix)
{
	SparkDeviceStage *s = &state->base.stage;
	if ( state->is_fp8 != 0u )
		return SparkDeviceStageBindExpertMatrix(s, weights, i, name, "fp8_e4m3", ".", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3, 0u,
			state->local_experts, kTopK, (uint64_t)state->local_experts * rows * cols,
			(uint64_t)state->local_experts * rows * (cols / BM_FP8_BLOCK) * sizeof(float), matrix);
	SparkStatus status = SparkDeviceStageLayerTensor(s, weights, i, name, "bf16", (uint64_t)state->local_experts * rows * cols * 2u, &matrix->values);
	matrix->codec = SPARK_WEIGHT_CODEC_BF16;
	matrix->scale = (SparkTensor){ 0 };
	matrix->scale_group = 0u;
	if ( status == SPARK_STATUS_OK ) SparkDeviceStageNoteRouted(s, matrix->values.bytes, state->local_experts, kTopK);
	return status;
}

static SparkStatus BeamBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	BeamState *state = (BeamState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t lh = kHeads / state->tp_degree;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < BM_LAYERS && status == SPARK_STATUS_OK; i++ )
	{
		BeamLayer *l = &state->layers[i];
		const SparkDeviceAttentionShape *attn = SparkBeamIsFullAttn(i) != 0u ? &state->full : &state->sliding;
		status = SparkDeviceStageLayerTensor(s, weights, i, "input_norm", "f32", (uint64_t)kHidden * sizeof(float), &l->input_norm);
		SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "post_attn_norm", "f32", (uint64_t)kHidden * sizeof(float), &l->post_attn_norm));
		SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "pre_ffn_norm", "f32", (uint64_t)kHidden * sizeof(float), &l->pre_ffn_norm));
		SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "post_ffn_norm", "f32", (uint64_t)kHidden * sizeof(float), &l->post_ffn_norm));
		SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "attn_gate_bias", "f32", (uint64_t)lh * 4u, &l->attention.gate_bias));
		SPARK_TRY(status, SparkDeviceAttentionBind(s, weights, i, attn, &l->attention));
		if ( i < kDenseLayers ) { SPARK_TRY(status, SparkDeviceFfnBind(s, weights, i, state->dense_rows, &l->ffn)); continue; }
		if ( SparkDeviceStageLayerTensor(s, weights, i, "router", "bf16", (uint64_t)kExperts * kHidden * 2u, &l->router) != SPARK_STATUS_OK )
		{
			l->router_f32 = 1u;
			SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "router", "f32", (uint64_t)kExperts * kHidden * sizeof(float), &l->router));
		}
		SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias));
		SPARK_TRY(status, BeamBindExpert(state, weights, i, "moe_w1", kMoeInter, kHidden, &l->gate));
		SPARK_TRY(status, BeamBindExpert(state, weights, i, "moe_w3", kMoeInter, kHidden, &l->up));
		SPARK_TRY(status, BeamBindExpert(state, weights, i, "moe_w2", kHidden, kMoeInter, &l->down));
	}
	return status;
}

static SparkStatus BeamRoutedMlp(BeamState *state, const SparkDeviceFrame *frame, const BeamLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU, 0u, 0.0f, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->router, l->router_bias, state->router_logits,
		&state->experts, rows, kHidden, kExperts, state->local_experts, kTopK, state->tp_degree, SPARK_BEAM_MODEL_ROUTED_SCALE,
		1u, SPARK_BEAM_MODEL_N_GROUP, SPARK_BEAM_MODEL_TOPK_GROUP, 0u, kHidden, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->gate, &l->up, &l->down, &state->experts, state->normed));
	SPARK_TRY(status, SparkOpsRouteCombineWeighted(s->ops, frame->queue, state->experts.out, state->experts.weights, state->partial, &route));
	return status;
}

static SparkStatus BeamDepth(SparkDeviceStage *s, const SparkDeviceFrame *f, SparkTensor br, SparkTensor w, uint32_t n)
{
	const float hs = (float)(1.0 / sqrt((double)n)), rs = (float)sqrt(((double)n - 1.0) / (double)n);
	const SparkBranchNormParams p = { .rows = f->t.rows, .dimension = kHidden, .branch_stride = kHidden,
		.hidden_stride = kHidden, .branches = 1u, .epsilon = kEps, .output_scale = hs };
	SparkStatus st = SparkOpsScaleRows(s->ops, f->queue, f->t.hidden, (uint64_t)f->t.rows * kHidden, rs);
	SPARK_TRY(st, SparkOpsRmsNormBranches(s->ops, f->queue, f->t.hidden, br, 0, 0, 0, w, 0, &p));
	return st;
}
static SparkStatus BeamStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	BeamState *state = (BeamState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	for ( uint32_t i = 0u; i < BM_LAYERS && status == SPARK_STATUS_OK; i++ )
	{
		const BeamLayer *l = &state->layers[i];
		const bool full = SparkBeamIsFullAttn(i) != 0u;
		status = SparkDeviceStageRmsNorm(s, &frame, l->input_norm, state->normed);
		SPARK_TRY(status, SparkDeviceAttention(s, frame.queue, full ? &state->full : &state->sliding,
			full ? &state->full_rope : &state->sliding_rope, &frame.t, &l->attention, i, &state->attention, state->normed, state->partial));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, BeamDepth(s, &frame, state->partial, l->post_attn_norm, 2u * (i + 1u)));
		SPARK_TRY(status, SparkDeviceStageRmsNorm(s, &frame, l->pre_ffn_norm, state->normed));
		SPARK_TRY(status, i < kDenseLayers
			? SparkDeviceGatedFfn(s, frame.queue, state->dense_rows, SPARK_GATED_SILU, 0.0f, &frame.t, &l->ffn, &state->ffn_scratch, state->normed, state->partial)
			: BeamRoutedMlp(state, &frame, l));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, BeamDepth(s, &frame, state->partial, l->post_ffn_norm, 2u * (i + 1u) + 1u));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	return status;
}

static const SparkDeviceAttentionShape *BeamKeepShape(const void *raw, uint32_t i)
{ const BeamState *s = (const BeamState *)raw; return SparkBeamIsFullAttn(i) != 0u ? &s->full : &s->sliding; }
static SparkStatus BeamKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue)
{ BeamState *s = (BeamState *)model; return SparkDeviceStageKeepAttentionKv(&s->base.stage, queue, step, kept, BM_LAYERS, BeamKeepShape, s); }

static const SparkDeviceStageSpec beam_device_spec = { sizeof(BeamState), 1u, BeamPreInit, BeamShapes, BeamConfigure, 0,
	BeamScratchSlices, BeamAfterReserve, BeamBindWeights, 0, 0 };
static SparkStatus BeamBindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&beam_device_spec, m, w, g); }

static const uint32_t beam_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkBeamDeviceStageModelAt, Beam, beam_501b, "sparkpipe_beam_device", "beam-1.0-501b",
	&beam_device_spec, beam_tp_degrees, SparkDeviceStageClose, BeamStep, BeamKeepRows, BeamBindDevice)
