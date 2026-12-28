#include <math.h>
#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_hy4_device_stage.h"
#include "sparkpipe/spark_hy4_family.h"

#define H4F_LAYERS 42u
#define H4F_INDEX_LAYERS 11u
#define H4F_MIXES 8u
#define H4F_FP8_BLOCK 128u

static const uint32_t kHidden = 3072u, kVocab = 120832u, kStreams = 4u, kResidual = 4u * 3072u;
static const uint32_t kSparseHeads = 32u, kSwaHeads = 64u, kWindow = 512u;
static const uint32_t kQLora = 1024u, kLatent = 512u, kNope = 192u, kRope = 64u, kQkDim = 256u, kValueDim = 256u,
	kSlot = 576u;
static const uint32_t kIdxHeads = 16u, kIdxDim = 128u, kIdxTopk = 2048u;
static const uint32_t kDenseLayers = 1u, kExperts = 512u, kTopK = 16u, kMoeHidden = 1536u, kMoeInter = 1536u;
static const float kEps = 1.0e-5f, kHcEps = 1.0e-6f, kRouteScale = 2.827f, kSwigluLimit = 10.0f;

static bool Hy4fIsSparse(uint32_t i) { return i == 0u || (i % 4u) == 1u; }

typedef struct Hy4fLayer
{
	SparkDeviceHyper hyper[2];
	SparkTensor input_norm, post_norm, attn_post_norm, mlp_post_norm, router, router_bias, moe_down, moe_up;
	SparkDeviceLatentAttentionWeights attn;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix w1, w3, w2;
} Hy4fLayer;

typedef struct Hy4fState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, ffn_rows, shared_rows, local_experts;
	SparkDeviceLatentAttentionShape sparse_shape, swa_shape;
	SparkDeviceLatentAttentionRope sparse_rope, swa_rope;
	SparkIndexerShape index_shape;
	SparkDeviceHyper head;
	Hy4fLayer layers[H4F_LAYERS];
	SparkTensor streams, post, mixed, normed, partial, shared_out, moe_in, moe_out, router_logits;
	SparkDeviceLatentAttentionScratch attn_scratch;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} Hy4fState;

static void Hy4fPreInit(void *raw,
	const void *variant) { ((Hy4fState *)raw)->tp_degree = *(const uint32_t *)variant; }

static void Hy4fShapes(void *raw)
{
	Hy4fState *s = (Hy4fState *)raw;
	s->index_shape = (SparkIndexerShape){ .heads = kIdxHeads, .head_dimension = kIdxDim,
		.key_norm = SPARK_INDEXER_NORM_LAYER,
		.key_norm_epsilon = 1.0e-6f, .score_scale = 1.0f / sqrtf((float)(kIdxHeads * kIdxDim)), .topk = kIdxTopk,
			.key_ratio = 4u,
		.query_stride = kIdxHeads * kIdxDim, .weight_stride = kIdxHeads, .key_stride = kIdxDim };
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_hy4_flash_device", .hidden = kHidden, .vocab = kVocab,
		.layers = H4F_LAYERS,
		.kv_layers = H4F_LAYERS, .kv_heads = 1u, .kv_head_dimension = (kSlot + kLatent) / 2u,
			.pack_alignment = HY_PACK_ALIGNMENT,
		.epsilon = kEps, .projection = SPARK_PROJECTION_GEMV, .index_layers = H4F_INDEX_LAYERS,
		.index_page_bytes = SparkIndexerCacheBytes(&s->index_shape, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS) };
	s->sparse_shape = (SparkDeviceLatentAttentionShape){ .heads = kSparseHeads, .nope = kNope, .rope = kRope,
		.rope_rounding = SPARK_ROPE_ROUNDING_TERMS, .latent = kLatent, .value_dimension = kValueDim,
			.rope_theta = 10000000.0,
		.epsilon = kEps, .scale = 1.0f / sqrtf((float)kQkDim), .head_gate = SPARK_LATENT_GATE_ELEMENT,
			.query_lora = kQLora,
		.norm_bf16 = 1u, .sinks = 1u, .tensor_prefix = "" };
	s->swa_shape = s->sparse_shape;
	s->swa_shape.heads = kSwaHeads;
	s->swa_shape.window = kWindow;
}

static SparkStatus Hy4fConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Hy4fState *state = (Hy4fState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	state->local_experts = kExperts / state->tp_degree;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", H4F_LAYERS },
		{ "vocab_rows", SparkCeilDivU32(kVocab, state->tp_degree) }, { "experts", kExperts },
		{ "local_experts", state->local_experts }, { "top_k", kTopK } };
	if ( SparkNamedPackConfigU32(&s->pack, "ffn_rows", &state->ffn_rows) != SPARK_STATUS_OK ||
		SparkNamedPackConfigU32(&s->pack, "shared_rows", &state->shared_rows) != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_PARSE_ERROR, "hy4_flash pack lacks ffn_rows or shared_rows");
	return SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static uint32_t Hy4fScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Hy4fState *state = (Hy4fState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t max_lh = kSwaHeads / state->tp_degree;
	const uint64_t rows = s->max_rows, heads = max_lh, routes = rows * kTopK;
	const uint64_t ffn = SparkDeviceStageMax(state->ffn_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * kResidual * 2u, &state->streams }, { rows * kStreams * sizeof(float), &state->post },
		{ rows * kHidden * 2u, &state->mixed }, { rows * kHidden * 2u, &state->normed },
		{ rows * kHidden * 2u, &state->partial }, { rows * kHidden * 2u, &state->shared_out },
		{ rows * kMoeHidden * 2u, &state->moe_in }, { rows * kMoeHidden * 2u, &state->moe_out },
		{ rows * kExperts * sizeof(float), &state->router_logits }, { rows * kQLora * 2u,
			&state->attn_scratch.query_lora },
		{ rows * heads * kQkDim * 2u, &state->attn_scratch.query }, { rows * kSlot * 2u, &state->attn_scratch.kv },
		{ rows * heads * kValueDim * 2u, &state->attn_scratch.gate }, { rows * heads * kSlot * 2u,
			&state->attn_scratch.packed },
		{ SparkOpsAttentionScratchBytes(s->max_rows, max_lh, kLatent, s->max_positions), &state->attn_scratch.records },
		{ rows * heads * kLatent * 2u, &state->attn_scratch.latent }, { rows * heads * kValueDim * 2u,
			&state->attn_scratch.value },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(2u * ffn, heads * kQkDim) * kHidden * 2u, &s->dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, kMoeHidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus Hy4fAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	Hy4fState *s = (Hy4fState *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&s->sparse_shape, kSparseHeads / s->tp_degree, &s->sparse_rope);
	SparkDeviceLatentAttentionRopePrepare(&s->swa_shape, kSwaHeads / s->tp_degree, &s->swa_rope);
	return SPARK_STATUS_OK;
}

typedef struct Hy4fExpertSpec
{
	const char *name;
	uint64_t rows;
	uint64_t cols;
	SparkDeviceExpertMatrix *m;
} Hy4fExpertSpec;

static SparkStatus Hy4fBindExpert(Hy4fState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	Hy4fExpertSpec spec)
{
	SdsExpertReq req = {
		&state->base.stage, w, i, spec.name, spec.rows, spec.cols,
		state->local_experts, kTopK, H4F_FP8_BLOCK, 1u
	};
	if ( SdsBindRoutedExpert(&req, spec.m) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	req.is_fp8 = 0u;
	return SdsBindRoutedExpert(&req, spec.m);
}

static SparkStatus Hy4fBindMoe(Hy4fState *state, const SparkStageRunnerDeviceWeights *w,
	uint32_t i, Hy4fLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const SdsTensorSpec moe_t[] = {
		{ "router", "bf16", (uint64_t)kExperts * kHidden * 2u, &l->router },
		{ "router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias },
		{ "moe_down_proj", "bf16", (uint64_t)kMoeHidden * kHidden * 2u, &l->moe_down },
		{ "moe_up_proj", "bf16", (uint64_t)kHidden * kMoeHidden * 2u, &l->moe_up }
	};
	SparkStatus st = SdsBindLayerTensors(s, w, i, moe_t, 4u);
	SPARK_TRY(st, Hy4fBindExpert(state, w, i, (Hy4fExpertSpec){ "moe_w1", kMoeInter, kMoeHidden, &l->w1 }));
	SPARK_TRY(st, Hy4fBindExpert(state, w, i, (Hy4fExpertSpec){ "moe_w3", kMoeInter, kMoeHidden, &l->w3 }));
	SPARK_TRY(st, Hy4fBindExpert(state, w, i, (Hy4fExpertSpec){ "moe_w2", kMoeHidden, kMoeInter, &l->w2 }));
	SPARK_TRY(st, SparkDeviceFfnBindNamed(s, w, i, "shared_gate_up", "shared_down", state->shared_rows, &l->shared));
	return st;
}

static SparkStatus Hy4fBindLayer(Hy4fState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	Hy4fLayer *l = &state->layers[i];
	const uint64_t hb = (uint64_t)kHidden * 2u;
	const SparkDeviceLatentAttentionShape *ash = Hy4fIsSparse(i) ? &state->sparse_shape : &state->swa_shape;
	const SdsTensorSpec base[] = {
		{ "input_norm", "bf16", hb, &l->input_norm },
		{ "post_norm", "bf16", hb, &l->post_norm },
		{ "attn_post_norm", "bf16", hb, &l->attn_post_norm },
		{ "mlp_post_norm", "bf16", hb, &l->mlp_post_norm }
	};
	SparkStatus st = SparkDeviceStageBindLayerHyper(s, w, i, "attn_hc", "_", H4F_MIXES, kResidual, 2u, &l->hyper[0]);
	SPARK_TRY(st, SparkDeviceStageBindLayerHyper(s, w, i, "mlp_hc", "_", H4F_MIXES, kResidual, 2u, &l->hyper[1]));
	SPARK_TRY(st, SdsBindLayerTensors(s, w, i, base, 4u));
	SPARK_TRY(st, SparkDeviceLatentAttentionBind(s, w, i, ash, &l->attn));
	if ( st != SPARK_STATUS_OK )
		return st;
	return i < kDenseLayers
		? SparkDeviceFfnBind(s, w, i, state->ffn_rows, &l->ffn)
		: Hy4fBindMoe(state, w, i, l);
}

static SparkStatus Hy4fBindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	Hy4fState *state = (Hy4fState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus st = SparkDeviceStageBindHyper(s, w, "head_hc", "_", kStreams, kResidual, 1u, &state->head);
	for ( uint32_t i = 0u; i < H4F_LAYERS && st == SPARK_STATUS_OK; i++ )
		st = Hy4fBindLayer(state, w, i);
	return st;
}

static SparkStatus Hy4fMoe(Hy4fState *state, const SparkDeviceFrame *frame, const Hy4fLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU_GATE_LIMIT, 1u,
		kSwigluLimit, 0.0f, kMoeHidden };
	SparkRouteParams route;
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->router, l->router_bias,
		state->router_logits,
		&state->experts, rows, kHidden, kExperts, state->local_experts, kTopK, state->tp_degree, kRouteScale, 0u, 0u, 0u,
			0u, kMoeHidden, &route);
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->moe_down, state->moe_in, kMoeHidden,
		rows, kHidden, kMoeHidden));
	SPARK_TRY(st, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->w1, &l->w3, &l->w2, &state->experts,
		state->moe_in));
	SPARK_TRY(st, SparkOpsRouteCombine(s->ops, frame->queue, state->experts.out, state->moe_out, &route));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->moe_out, kMoeHidden, l->moe_up, state->partial, kHidden,
		rows, kMoeHidden, kHidden));
	SPARK_TRY(st, SparkDeviceGatedFfn(s, frame->queue, state->shared_rows, SPARK_GATED_SILU, 0.0f, &frame->t,
		&l->shared, &state->ffn_scratch, state->normed, state->shared_out));
	SPARK_TRY(st, SparkOpsAddRows(s->ops, frame->queue, state->partial, state->shared_out, rows, kHidden, kHidden,
		kHidden));
	return st;
}

static SparkStatus Hy4fSubPost(Hy4fState *state, const SparkDeviceFrame *frame, SparkTensor post_norm,
	const SparkHcParams *hcp, const SparkNormParams *norm)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus st = SparkDeviceStageAllReduce(s, frame->queue, state->partial, frame->t.rows);
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->partial, post_norm, state->partial, norm));
	SPARK_TRY(st, SparkOpsHcPost(s->ops, frame->queue, state->streams, state->post, state->partial, hcp));
	return st;
}

static SparkStatus Hy4fLayerStep(Hy4fState *state, const SparkDeviceFrame *frame, const SparkHcParams *hcp,
	const SparkNormParams *norm, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const Hy4fLayer *l = &state->layers[i];
	const bool sp = Hy4fIsSparse(i);
	SparkStatus st = SparkOpsHcMix(s->ops, frame->queue, state->streams, l->hyper[0].fn, l->hyper[0].base,
		l->hyper[0].scale, state->post, state->mixed, hcp);
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->mixed, l->input_norm, state->normed, norm));
	SPARK_TRY(st, SparkDeviceLatentAttention(s, frame->queue, sp ? &state->sparse_shape : &state->swa_shape,
		sp ? &state->sparse_rope : &state->swa_rope, &frame->t, &l->attn, i, &state->attn_scratch,
		state->normed, state->partial));
	SPARK_TRY(st, Hy4fSubPost(state, frame, l->attn_post_norm, hcp, norm));
	SPARK_TRY(st, SparkOpsHcMix(s->ops, frame->queue, state->streams, l->hyper[1].fn, l->hyper[1].base,
		l->hyper[1].scale, state->post, state->mixed, hcp));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->mixed, l->post_norm, state->normed, norm));
	SPARK_TRY(st, i < kDenseLayers
		? SparkDeviceGatedFfn(s, frame->queue, state->ffn_rows, SPARK_GATED_SILU, 0.0f, &frame->t, &l->ffn,
			&state->ffn_scratch, state->normed, state->partial)
		: Hy4fMoe(state, frame, l));
	SPARK_TRY(st, Hy4fSubPost(state, frame, l->mlp_post_norm, hcp, norm));
	if ( st == SPARK_STATUS_OK )
	{
		SparkDeviceStageLayerDone(s, i);
		st = SparkDeviceStageDumpRows(s, frame->queue, &frame->t, state->streams, kResidual, i);
	}
	return st;
}

static SparkStatus Hy4fStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Hy4fState *state = (Hy4fState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkHcParams hcp = { .rows = frame.t.rows, .streams = kStreams, .width = kHidden, .mixes = H4F_MIXES,
		.norm_epsilon = kEps, .hc_epsilon = kHcEps, .post_magnitude = 2.0f };
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, kHidden, kEps);
	SPARK_TRY(st, SparkDeviceStageHyperExpand(s, frame.queue, frame.t.hidden, state->streams, frame.t.rows, kStreams,
		kHidden));
	for ( uint32_t i = 0u; i < H4F_LAYERS && st == SPARK_STATUS_OK; i++ )
		st = Hy4fLayerStep(state, &frame, &hcp, &norm, i);
	if ( st == SPARK_STATUS_OK )
	{
		SparkHcParams hp = hcp;
		hp.mixes = kStreams;
		st = SparkOpsHcMix(s->ops, frame.queue, state->streams, state->head.fn, state->head.base, state->head.scale,
			state->post, frame.t.hidden, &hp);
	}
	return st;
}

static SparkStatus Hy4fKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{ return SparkDeviceStageKeepIndexKv(&((Hy4fState *)model)->base.stage, queue, step, kept, H4F_INDEX_LAYERS,
	kIdxDim); }

static const SparkDeviceStageSpec hy4f_device_spec = { sizeof(Hy4fState), 1u, Hy4fPreInit, Hy4fShapes,
	Hy4fConfigure, 0,
	Hy4fScratchSlices, Hy4fAfterReserve, Hy4fBindWeights, 0, 0 };
static SparkStatus Hy4fBindDevice(void *m, const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&hy4f_device_spec, m, w, g); }

static const uint32_t hy4f_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkHy4FlashDeviceStageModelAt, Hy4f, hy4_flash, "sparkpipe_hy4_flash_device",
	"hy4-flash",
	&hy4f_device_spec, hy4f_tp_degrees, SparkDeviceStageClose, Hy4fStep, Hy4fKeepRows, Hy4fBindDevice)
