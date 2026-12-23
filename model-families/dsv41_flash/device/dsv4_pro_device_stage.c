#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_dsv41_flash_device_stage.h"

#define D4P_ALIGN 128u
#define D4P_LAYERS 61u
#define D4P_FP8_BLOCK 128u

static const uint32_t kHidden = 7168u, kVocab = 129280u, kHeads = 128u, kQLora = 1536u, kLatent = 512u;
static const uint32_t kNope = 128u, kRope = 64u, kQkDim = 192u, kValueDim = 128u, kSlot = 576u;
static const uint32_t kDenseLayers = 3u, kDenseInter = 18432u, kMoeInter = 2048u, kExperts = 384u, kTopK = 6u;
static const float kEps = 1.0e-6f, kRouteScale = 2.5f;

typedef struct D4ProLayer
{
	SparkTensor input_norm, post_norm, router, router_bias;
	SparkDeviceLatentAttentionWeights attention;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix gate, up, down;
} D4ProLayer;

typedef struct D4ProState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, dense_rows, shared_rows, local_experts;
	SparkDeviceLatentAttentionShape attention_shape;
	SparkDeviceLatentAttentionRope rope;
	D4ProLayer layers[D4P_LAYERS];
	SparkTensor final_norm, normed, partial, shared_out, router_logits;
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} D4ProState;

static void D4ProPreInit(void *raw,
	const void *variant) { ((D4ProState *)raw)->tp_degree = *(const uint32_t *)variant; }
static uint32_t D4ProLocalHeads(const D4ProState *s) { return kHeads / s->tp_degree; }

static void D4ProShapes(void *raw)
{
	D4ProState *s = (D4ProState *)raw;
	s->dense_rows = kDenseInter / s->tp_degree;
	s->shared_rows = kMoeInter / s->tp_degree;
	s->local_experts = kExperts / s->tp_degree;
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_dsv4_pro_device", .hidden = kHidden, .vocab = kVocab,
		.layers = D4P_LAYERS, .kv_layers = D4P_LAYERS, .kv_heads = 1u, .kv_head_dimension = (kSlot + kLatent) / 2u,
			.pack_alignment = D4P_ALIGN,
		.epsilon = kEps, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u };
	s->attention_shape = (SparkDeviceLatentAttentionShape){ .heads = kHeads, .nope = kNope, .rope = kRope,
		.latent = kLatent,
		.value_dimension = kValueDim, .rope_theta = 10000.0, .epsilon = kEps, .scale = 0.1352337788608801f,
			.query_lora = kQLora,
		.norm_bf16 = 1u, .tensor_prefix = "attn_", .rope_factor = 40.0f, .rope_beta_fast = 32.0f, .rope_beta_slow = 1.0f,
		.rope_original = 4096u, .norm_a_name = 1u };
}

static SparkStatus D4ProConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	D4ProState *state = (D4ProState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", D4P_LAYERS },
		{ "vocab_rows", SparkCeilDivU32(kVocab, state->tp_degree) }, { "experts", kExperts }, { "top_k", kTopK } };
	(void)SparkNamedPackConfigU32(&s->pack, "dense_rows", &state->dense_rows);
	(void)SparkNamedPackConfigU32(&s->pack, "shared_rows", &state->shared_rows);
	(void)SparkNamedPackConfigU32(&s->pack, "local_experts", &state->local_experts);
	return SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static uint32_t D4ProScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	D4ProState *state = (D4ProState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t lh = D4ProLocalHeads(state);
	const uint64_t rows = s->max_rows, heads = lh, routes = rows * kTopK,
		ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * kHidden * 2u, &state->normed }, { rows * kHidden * 2u, &state->partial }, { rows * kHidden * 2u,
			&state->shared_out },
		{ rows * kExperts * sizeof(float), &state->router_logits }, { rows * kQLora * 2u, &state->attention.query_lora },
		{ rows * heads * kQkDim * 2u, &state->attention.query }, { rows * kSlot * 2u, &state->attention.kv },
		{ rows * heads * kSlot * 2u, &state->attention.packed },
		{ SparkOpsAttentionScratchBytes(s->max_rows, lh, kLatent, s->max_positions), &state->attention.records },
		{ rows * heads * kLatent * 2u, &state->attention.latent }, { rows * heads * kValueDim * 2u, &state->attention.value },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(2u * ffn,
			SparkDeviceStageMax((uint64_t)kQLora, SparkDeviceStageMax(heads * kQkDim, (uint64_t)kHidden))) * kHidden * 2u,
			&s->dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, kHidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus D4ProAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	D4ProState *s = (D4ProState *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&s->attention_shape, D4ProLocalHeads(s), &s->rope);
	return SPARK_STATUS_OK;
}

static SparkStatus D4ProBindExpert(D4ProState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	const char *name, uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *m)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t le = state->local_experts;
	if ( SparkDeviceStageBindExpertMxfp4(s, w, i, name, ".", le, kTopK, rows, cols, SPARK_MXFP4_GROUP,
		m) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	char sc_name[64];
	snprintf(sc_name, sizeof(sc_name), "%s.scale", name);
	if ( SparkDeviceStageLayerTensor(s, w, i, name, "nvfp4_e2m1", (uint64_t)le * rows * (cols / 2u),
		&m->values) == SPARK_STATUS_OK )
	{
		SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, sc_name, "ue4m3_f32_global",
			(uint64_t)le * (sizeof(float) + rows * (cols / 16u)), &m->scale);
		if ( st == SPARK_STATUS_OK )
		{
			m->codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
			m->scale_group = 16u;
			m->global = SparkTensorSlice(m->scale, 0u, (uint64_t)le * sizeof(float));
			m->scale = SparkTensorSlice(m->scale, (uint64_t)le * sizeof(float), (uint64_t)le * rows * (cols / 16u));
			SparkDeviceStageNoteRouted(s, m->values.bytes + m->scale.bytes + m->global.bytes, le, kTopK);
		}
		return st;
	}
	return SparkDeviceStageBindExpertMatrix(s, w, i, name, "fp8_e4m3", ".", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3, 0u,
		le, kTopK, (uint64_t)le * rows * cols, (uint64_t)le * rows * (cols / D4P_FP8_BLOCK) * sizeof(float), m);
}

static SparkStatus D4ProBindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	D4ProState *state = (D4ProState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus st = SparkDeviceStageTensor(s, w, "final_norm", "bf16", (uint64_t)kHidden * 2u, &state->final_norm);
	for ( uint32_t i = 0u; i < D4P_LAYERS && st == SPARK_STATUS_OK; i++ )
	{
		D4ProLayer *l = &state->layers[i];
		st = SparkDeviceStageLayerTensor(s, w, i, "input_norm", "bf16", (uint64_t)kHidden * 2u, &l->input_norm);
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "post_norm", "bf16", (uint64_t)kHidden * 2u, &l->post_norm));
		SPARK_TRY(st, SparkDeviceLatentAttentionBind(s, w, i, &state->attention_shape, &l->attention));
		if ( i < kDenseLayers ) { SPARK_TRY(st, SparkDeviceFfnBind(s, w, i, state->dense_rows, &l->ffn));
		continue; }
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "router", "bf16", (uint64_t)kExperts * kHidden * 2u, &l->router));
		SPARK_TRY(st,
			SparkDeviceStageLayerTensor(s, w, i, "router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias));
		SPARK_TRY(st, D4ProBindExpert(state, w, i, "moe_w1", kMoeInter, kHidden, &l->gate));
		SPARK_TRY(st, D4ProBindExpert(state, w, i, "moe_w3", kMoeInter, kHidden, &l->up));
		SPARK_TRY(st, D4ProBindExpert(state, w, i, "moe_w2", kHidden, kMoeInter, &l->down));
		SPARK_TRY(st, SparkDeviceFfnBindNamed(s, w, i, "shared_gate_up", "shared_down", state->shared_rows, &l->shared));
	}
	return st;
}

static SparkStatus D4ProMoe(D4ProState *state, const SparkDeviceFrame *frame, const D4ProLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU, 1u, 0.0f, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->router, l->router_bias,
		state->router_logits,
		&state->experts, rows, kHidden, kExperts, state->local_experts, kTopK, state->tp_degree, kRouteScale, 1u, 8u, 4u, 0u,
			kHidden, &route);
	SPARK_TRY(st,
		SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->gate, &l->up, &l->down, &state->experts, state->normed));
	SPARK_TRY(st,
		SparkDeviceGatedFfn(s, frame->queue, state->shared_rows, SPARK_GATED_SILU, 0.0f, &frame->t, &l->shared,
		&state->ffn_scratch, state->normed, state->shared_out));
	SPARK_TRY(st,
		SparkOpsRouteCombineShared(s->ops, frame->queue, state->experts.out, state->shared_out, state->partial, &route));
	return st;
}

static SparkStatus D4ProStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	D4ProState *state = (D4ProState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, kHidden, kEps);
	for ( uint32_t i = 0u; i < D4P_LAYERS && st == SPARK_STATUS_OK; i++ )
	{
		const D4ProLayer *l = &state->layers[i];
		st = SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->input_norm, state->normed, &norm);
		SPARK_TRY(st,
			SparkDeviceLatentAttention(s, frame.queue, &state->attention_shape, &state->rope, &frame.t, &l->attention, i,
			&state->attention, state->normed, state->partial));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->post_norm, state->normed, &norm));
		SPARK_TRY(st, i < kDenseLayers
			? SparkDeviceGatedFfn(s, frame.queue, state->dense_rows, SPARK_GATED_SILU, 0.0f, &frame.t, &l->ffn,
				&state->ffn_scratch, state->normed, state->partial)
			: D4ProMoe(state, &frame, l));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, state->final_norm, frame.t.hidden, &norm));
	return st;
}

static const SparkDeviceStageSpec d4p_device_spec = { sizeof(D4ProState), 1u, D4ProPreInit, D4ProShapes, D4ProConfigure,
	0, D4ProScratchSlices, D4ProAfterReserve, D4ProBindWeights, 0, 0 };
static SparkStatus D4ProBindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&d4p_device_spec, m, w, g); }

static const uint32_t d4p_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkDeepSeekV4ProDeviceStageModelAt, D4Pro, dsv4_pro, "sparkpipe_dsv4_pro_device",
	"deepseek-v4-pro",
	&d4p_device_spec, d4p_tp_degrees, SparkDeviceStageClose, D4ProStep, SparkDeviceStageKeepRelocateOnly, D4ProBindDevice)
