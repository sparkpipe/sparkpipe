#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_longcat_device_stage.h"

#define LC_ALIGN 128u
#define LC_LAYERS 28u

static const uint32_t kHidden = 6144u, kVocab = 131072u, kHeads = 64u, kQLora = 1536u, kLatent = 512u;
static const uint32_t kNope = 128u, kRope = 64u, kQkDim = 192u, kValueDim = 128u, kSlot = 576u;
static const uint32_t kDenseInter = 12288u, kMoeInter = 2048u, kRealExperts = 512u, kTotalExperts = 768u,
	kTopK = 12u;
static const float kEps = 1.0e-5f, kLoraEps = 1.0e-6f, kRouteScale = 6.0f;

typedef struct LongcatSub
{
	SparkTensor input_norm, post_norm;
	SparkDeviceLatentAttentionWeights attention;
	SparkDeviceFfnWeights dense;
} LongcatSub;

typedef struct LongcatLayer
{
	LongcatSub sub[2];
	SparkTensor router, router_bias;
	SparkDeviceExpertMatrix gate, up, down;
} LongcatLayer;

typedef struct LongcatState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, dense_rows, local_experts;
	SparkDeviceLatentAttentionShape attn_shape[2];
	SparkDeviceLatentAttentionRope rope;
	LongcatLayer layers[LC_LAYERS];
	SparkTensor final_norm, normed, partial, shortcut, router_logits;
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} LongcatState;

static void LongcatPreInit(void *raw,
	const void *variant) { ((LongcatState *)raw)->tp_degree = *(const uint32_t *)variant; }
static uint32_t LongcatLocalHeads(const LongcatState *s) { return kHeads / s->tp_degree; }

static void LongcatShapes(void *raw)
{
	LongcatState *s = (LongcatState *)raw;
	s->dense_rows = kDenseInter / s->tp_degree;
	s->local_experts = kRealExperts / s->tp_degree;
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_longcat_device", .hidden = kHidden, .vocab = kVocab,
		.layers = LC_LAYERS, .kv_layers = 2u * LC_LAYERS, .kv_heads = 1u, .kv_head_dimension = kSlot,
		.pack_alignment = LC_ALIGN, .epsilon = kEps, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u };
	for ( uint32_t k = 0u; k < 2u; k++ )
		s->attn_shape[k] = (SparkDeviceLatentAttentionShape){ .heads = kHeads, .nope = kNope, .rope = kRope,
			.latent = kLatent, .value_dimension = kValueDim, .rope_theta = 10000000.0, .epsilon = kLoraEps,
			.scale = 1.0f / sqrtf((float)kQkDim), .query_lora = kQLora, .norm_bf16 = 1u,
			.tensor_prefix = k == 0u ? "attn0_" : "attn1_", .norm_a_name = 1u };
}

static SparkStatus LongcatConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	LongcatState *state = (LongcatState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", LC_LAYERS },
		{ "vocab_rows", SparkCeilDivU32(kVocab, state->tp_degree) }, { "experts", kRealExperts }, { "top_k", kTopK } };
	(void)SparkNamedPackConfigU32(&s->pack, "dense_rows", &state->dense_rows);
	(void)SparkNamedPackConfigU32(&s->pack, "local_experts", &state->local_experts);
	return SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static uint32_t LongcatScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	LongcatState *state = (LongcatState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t lh = LongcatLocalHeads(state);
	const uint64_t rows = s->max_rows, heads = lh, routes = rows * kTopK;
	const SparkDeviceStageSlice plan[] = {
		{ rows * kHidden * 2u, &state->normed }, { rows * kHidden * 2u, &state->partial }, { rows * kHidden * 2u,
			&state->shortcut },
		{ rows * kTotalExperts * sizeof(float), &state->router_logits }, { rows * kQLora * 2u,
			&state->attention.query_lora },
		{ rows * heads * kQkDim * 2u, &state->attention.query }, { rows * kSlot * 2u, &state->attention.kv },
		{ rows * heads * kSlot * 2u, &state->attention.packed },
		{ SparkOpsAttentionScratchBytes(s->max_rows, lh, kLatent, s->max_positions), &state->attention.records },
		{ rows * heads * kLatent * 2u, &state->attention.latent }, { rows * heads * kValueDim * 2u,
			&state->attention.value },
		{ rows * 2u * state->dense_rows * 2u, &state->ffn_scratch.gate_up },
		{ rows * state->dense_rows * 2u, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(2u * state->dense_rows,
			SparkDeviceStageMax(heads * kQkDim, kHidden)) * kHidden * 2u, &s->dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, kHidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus LongcatAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	LongcatState *s = (LongcatState *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&s->attn_shape[0], LongcatLocalHeads(s), &s->rope);
	return SPARK_STATUS_OK;
}

typedef struct LongcatBindCtx {
	LongcatState *state;
	const SparkStageRunnerDeviceWeights *w;
	uint32_t layer;
} LongcatBindCtx;

static SparkStatus LongcatBindExpert(const LongcatBindCtx *ctx,
	const char *name, uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *m)
{
	SparkDeviceStage *s = &ctx->state->base.stage;
	const uint32_t le = ctx->state->local_experts;
	if ( SparkDeviceStageBindExpertFp8(s, ctx->w, ctx->layer, name, le, kTopK, rows, cols,
		SPARK_FP8_SCALE_K, m) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	const SdsExpertReq req = { s, ctx->w, ctx->layer, name, rows, cols, le, kTopK, SPARK_FP8_SCALE_K, 0u };
	return SdsBindRoutedExpert(&req, m);
}

static SparkStatus LongcatBindSub(LongcatState *st_s, const SparkStageRunnerDeviceWeights *w,
	uint32_t i, uint32_t k, LongcatSub *sub)
{
	static const char *const kNm[2][4] = {
		{ "input_norm_0", "post_norm_0", "ffn0_gate_up", "ffn0_down" },
		{ "input_norm_1", "post_norm_1", "ffn1_gate_up", "ffn1_down" } };
	SparkDeviceStage *s = &st_s->base.stage;
	const SdsTensorSpec ts[2] = {
		{ kNm[k][0], "bf16", (uint64_t)kHidden * 2u, &sub->input_norm },
		{ kNm[k][1], "bf16", (uint64_t)kHidden * 2u, &sub->post_norm } };
	SparkStatus st = SdsBindLayerTensors(s, w, i, ts, 2u);
	SPARK_TRY(st, SparkDeviceLatentAttentionBind(s, w, i, &st_s->attn_shape[k], &sub->attention));
	SPARK_TRY(st, SparkDeviceFfnBindNamed(s, w, i, kNm[k][2], kNm[k][3], st_s->dense_rows, &sub->dense));
	return st;
}

static SparkStatus LongcatBindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	LongcatState *state = (LongcatState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus st = SparkDeviceStageTensor(s, w, "final_norm", "bf16", (uint64_t)kHidden * 2u, &state->final_norm);
	for ( uint32_t i = 0u; i < LC_LAYERS && st == SPARK_STATUS_OK; i++ )
	{
		LongcatLayer *l = &state->layers[i];
		const SdsTensorSpec rt[2] = {
			{ "router", "bf16", (uint64_t)kTotalExperts * kHidden * 2u, &l->router },
			{ "router_bias", "f32", (uint64_t)kTotalExperts * sizeof(float), &l->router_bias } };
		st = LongcatBindSub(state, w, i, 0u, &l->sub[0]);
		SPARK_TRY(st, LongcatBindSub(state, w, i, 1u, &l->sub[1]));
		SPARK_TRY(st, SdsBindLayerTensors(s, w, i, rt, 2u));
		const LongcatBindCtx bctx = { state, w, i };
		SPARK_TRY(st, LongcatBindExpert(&bctx, "moe_w1", kMoeInter, kHidden, &l->gate));
		SPARK_TRY(st, LongcatBindExpert(&bctx, "moe_w3", kMoeInter, kHidden, &l->up));
		SPARK_TRY(st, LongcatBindExpert(&bctx, "moe_w2", kHidden, kMoeInter, &l->down));
	}
	return st;
}

static SparkStatus LongcatMoe(LongcatState *state, const SparkDeviceFrame *frame, const LongcatLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = SdsSiluRoutedFfn(state->local_experts, kTopK, kMoeInter);
	const SparkRouteParams route = { .rows = rows, .experts = kTotalExperts, .top_k = kTopK, .width = kHidden,
		.logit_stride = kTotalExperts, .first_expert = s->tp_rank * state->local_experts,
		.local_experts = state->local_experts, .scale = kRouteScale, .score = SPARK_ROUTE_SCORE_SOFTMAX,
		.identity_from = kRealExperts };
	SparkStatus st = SparkDeviceStageLinearF32(s, frame->queue, state->normed, l->router, state->router_logits, rows,
		kHidden, kTotalExperts);
	SPARK_TRY(st, SparkOpsRouteSigmoid(s->ops, frame->queue, state->router_logits, l->router_bias,
		state->experts.experts, state->experts.weights, &route));
	SPARK_TRY(st, SparkOpsRouteLocal(s->ops, frame->queue, state->experts.experts, &route));
	SPARK_TRY(st, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->gate, &l->up, &l->down, &state->experts,
		state->normed));
	SPARK_TRY(st, SparkOpsRouteCombineWeightedShared(s->ops, frame->queue, state->experts.out, state->experts.weights,
		state->normed, state->shortcut, &route));
	return st == SPARK_STATUS_OK ? SparkDeviceStageAllReduce(s, frame->queue, state->shortcut, rows) : st;
}

static SparkStatus LongcatStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	LongcatState *state = (LongcatState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, kHidden, kEps);
	SdsLatentStepCtx ctx;
	SdsBindLatentBase(&ctx, s, &frame, &norm);
	SdsBindLatentAttn(&ctx, &state->attn_shape[0], &state->rope, &state->attention);
	ctx.normed = state->normed;
	ctx.partial = state->partial;
	for ( uint32_t i = 0u; i < LC_LAYERS && st == SPARK_STATUS_OK; i++ )
	{
		const LongcatLayer *l = &state->layers[i];
		for ( uint32_t k = 0u; k < 2u && st == SPARK_STATUS_OK; k++ )
		{
			ctx.attn_shape = &state->attn_shape[k];
			st = SdsRunLatentSublayer(&ctx, l->sub[k].input_norm, l->sub[k].post_norm, &l->sub[k].attention, 2u * i + k);
			if ( k == 0u ) SPARK_TRY(st, LongcatMoe(state, &frame, l));
			SPARK_TRY(st, SparkDeviceGatedFfn(s, frame.queue, state->dense_rows, SPARK_GATED_SILU, 0.0f, &frame.t,
				&l->sub[k].dense, &state->ffn_scratch, state->normed, state->partial));
			SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
			SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		}
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->shortcut));
		SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, state->final_norm, frame.t.hidden, &norm));
	return st;
}

static const SparkDeviceStageSpec lc_device_spec = { sizeof(LongcatState), 1u, LongcatPreInit, LongcatShapes,
	LongcatConfigure,
	0, LongcatScratchSlices, LongcatAfterReserve, LongcatBindWeights, 0, 0 };
static SparkStatus LongcatBindDevice(void *m, const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&lc_device_spec, m, w, g); }

static const uint32_t lc_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkLongcatFlashOmniDeviceStageModelAt, Longcat, longcat_flash_omni,
	"sparkpipe_longcat_device",
	"longcat-flash-omni", &lc_device_spec, lc_tp_degrees, SparkDeviceStageClose, LongcatStep,
		SparkDeviceStageKeepRelocateOnly, LongcatBindDevice)
