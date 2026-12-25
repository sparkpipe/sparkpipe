#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_keye_vl_device_stage.h"
#include "sparkpipe/spark_keye_vl_model.h"

#define KV_ALIGNMENT 128u
#define KV_LAYERS SPARK_KEYE_VL_MODEL_LAYERS
#define KV_FP8_BLOCK 128u

static const uint32_t kHidden = SPARK_KEYE_VL_MODEL_HIDDEN, kVocab = SPARK_KEYE_VL_MODEL_VOCAB,
	kHeads = SPARK_KEYE_VL_MODEL_HEADS;
static const uint32_t kQueryLora = SPARK_KEYE_VL_MODEL_Q_LORA, kLatent = SPARK_KEYE_VL_MODEL_KV_LORA,
	kNope = SPARK_KEYE_VL_MODEL_QK_NOPE;
static const uint32_t kRope = SPARK_KEYE_VL_MODEL_QK_ROPE, kQkDim = SPARK_KEYE_VL_MODEL_QK_DIM,
	kValueDim = SPARK_KEYE_VL_MODEL_V_DIM;
static const uint32_t kSlot = SPARK_KEYE_VL_MODEL_SLOT, kDenseLayers = SPARK_KEYE_VL_MODEL_DENSE_LAYERS,
	kMoeInter = SPARK_KEYE_VL_MODEL_MOE_INTER;
static const uint32_t kExperts = SPARK_KEYE_VL_MODEL_EXPERTS, kTopK = SPARK_KEYE_VL_MODEL_TOP_K;
static const float kEpsilon = SPARK_KEYE_VL_MODEL_RMS_EPS;

typedef struct KeyeVlLayer
{
	SparkTensor input_norm, post_norm, router, router_bias;
	SparkDeviceLatentAttentionWeights attention;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix gate, up, down;
} KeyeVlLayer;

typedef struct KeyeVlState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, dense_rows, shared_rows, local_experts, is_fp8;
	SparkDeviceLatentAttentionShape attention_shape;
	SparkDeviceLatentAttentionRope rope;
	KeyeVlLayer layers[KV_LAYERS];
	SparkTensor final_norm, normed, partial, shared_out, router_logits;
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} KeyeVlState;

static void KeyeVlPreInit(void *raw,
	const void *variant) { ((KeyeVlState *)raw)->tp_degree = *(const uint32_t *)variant; }
static uint32_t KeyeVlLocalHeads(const KeyeVlState *s) { return kHeads / s->tp_degree; }

static void KeyeVlShapes(void *raw)
{
	KeyeVlState *state = (KeyeVlState *)raw;
	state->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_keye_vl_device", .hidden = kHidden, .vocab = kVocab,
		.layers = KV_LAYERS, .kv_layers = KV_LAYERS, .kv_heads = 1u, .kv_head_dimension = (kSlot + kLatent) / 2u,
			.pack_alignment = KV_ALIGNMENT,
		.epsilon = kEpsilon, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u };
	state->attention_shape = (SparkDeviceLatentAttentionShape){ .heads = kHeads, .nope = kNope, .rope = kRope,
		.latent = kLatent,
		.value_dimension = kValueDim, .rope_theta = SPARK_KEYE_VL_MODEL_ROPE_THETA, .epsilon = kEpsilon,
			.scale = SPARK_KEYE_VL_MODEL_MLA_QK_SCALE,
		.query_lora = kQueryLora, .norm_bf16 = 1u, .tensor_prefix = "attn_",
			.rope_factor = (float)SPARK_KEYE_VL_MODEL_YARN_FACTOR,
		.rope_beta_fast = (float)SPARK_KEYE_VL_MODEL_YARN_BETA_FAST,
			.rope_beta_slow = (float)SPARK_KEYE_VL_MODEL_YARN_BETA_SLOW,
		.rope_original = (uint32_t)SPARK_KEYE_VL_MODEL_YARN_ORIG, .norm_a_name = 1u };
}

static SparkStatus KeyeVlConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	KeyeVlState *state = (KeyeVlState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", KV_LAYERS }, { "dense_layers",
		kDenseLayers },
		{ "heads", kHeads }, { "vocab_rows", SparkCeilDivU32(kVocab, state->tp_degree) }, { "experts", kExperts },
		{ "top_k", kTopK }, { "moe_intermediate", kMoeInter } };
	SparkStatus status = SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
	SPARK_TRY(status, SparkNamedPackConfigU32(&s->pack, "dense_rows", &state->dense_rows));
	SPARK_TRY(status, SparkNamedPackConfigU32(&s->pack, "shared_rows", &state->shared_rows));
	SPARK_TRY(status, SparkNamedPackConfigU32(&s->pack, "local_experts", &state->local_experts));
	if ( status == SPARK_STATUS_OK &&
		SparkNamedPackConfigU32(&s->pack, "is_fp8", &state->is_fp8) != SPARK_STATUS_OK ) state->is_fp8 = 0u;
	if ( status == SPARK_STATUS_OK && (state->dense_rows == 0u || state->shared_rows == 0u || state->local_experts == 0u) )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_INVALID_ARGUMENT,
			"keye_vl pack needs nonzero dense_rows, shared_rows and local_experts");
	return status;
}

static uint32_t KeyeVlScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	KeyeVlState *state = (KeyeVlState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t local_heads = KeyeVlLocalHeads(state);
	const uint64_t rows = s->max_rows, hidden = kHidden, routes = rows * kTopK, heads = local_heads;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * hidden * 2u,
			&state->shared_out },
		{ rows * kExperts * sizeof(float), &state->router_logits }, { rows * kQueryLora * 2u, &state->attention.query_lora },
		{ rows * heads * kQkDim * 2u, &state->attention.query }, { rows * kSlot * 2u, &state->attention.kv },
		{ rows * heads * kSlot * 2u, &state->attention.packed },
		{ SparkOpsAttentionScratchBytes(s->max_rows, local_heads, kLatent, s->max_positions), &state->attention.records },
		{ rows * heads * kLatent * 2u, &state->attention.latent }, { rows * heads * kValueDim * 2u, &state->attention.value },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(2u * ffn,
			SparkDeviceStageMax((uint64_t)kQueryLora, SparkDeviceStageMax(heads * kQkDim, hidden))) *
			SparkDeviceStageMax(hidden, (uint64_t)kQueryLora) * 2u, &s->dequant }
	};
	const uint32_t count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan);
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, hidden, slices, count);
}

static SparkStatus KeyeVlAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	KeyeVlState *state = (KeyeVlState *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&state->attention_shape, KeyeVlLocalHeads(state), &state->rope);
	return SPARK_STATUS_OK;
}

static SparkStatus KeyeVlBindExpert(KeyeVlState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index,
	const char *name,
	uint64_t rows, uint64_t columns, SparkDeviceExpertMatrix *matrix)
{
	SparkDeviceStage *s = &state->base.stage;
	if ( state->is_fp8 != 0u )
		return SparkDeviceStageBindExpertMatrix(s, weights, index, name, "fp8_e4m3", ".", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3,
			0u,
			state->local_experts, kTopK, (uint64_t)state->local_experts * rows * columns,
			(uint64_t)state->local_experts * rows * (columns / KV_FP8_BLOCK) * sizeof(float), matrix);
	SparkStatus status = SparkDeviceStageLayerTensor(s, weights, index, name, "bf16",
		(uint64_t)state->local_experts * rows * columns * 2u, &matrix->values);
	matrix->codec = SPARK_WEIGHT_CODEC_BF16;
	matrix->scale = (SparkTensor){ 0 };
	matrix->scale_group = 0u;
	if ( status == SPARK_STATUS_OK ) SparkDeviceStageNoteRouted(s, matrix->values.bytes, state->local_experts, kTopK);
	return status;
}

static SparkStatus KeyeVlBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	KeyeVlState *state = (KeyeVlState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus status = SparkDeviceStageTensor(s, weights, "final_norm", "bf16", (uint64_t)kHidden * 2u,
		&state->final_norm);
	for ( uint32_t i = 0u; i < KV_LAYERS && status == SPARK_STATUS_OK; i++ )
	{
		KeyeVlLayer *l = &state->layers[i];
		status = SparkDeviceStageLayerTensor(s, weights, i, "input_norm", "bf16", (uint64_t)kHidden * 2u, &l->input_norm);
		SPARK_TRY(status,
			SparkDeviceStageLayerTensor(s, weights, i, "post_norm", "bf16", (uint64_t)kHidden * 2u, &l->post_norm));
		SPARK_TRY(status, SparkDeviceLatentAttentionBind(s, weights, i, &state->attention_shape, &l->attention));
		if ( i < kDenseLayers )
		{
			SPARK_TRY(status, SparkDeviceFfnBind(s, weights, i, state->dense_rows, &l->ffn));
			continue;
		}
		SPARK_TRY(status,
			SparkDeviceStageLayerTensor(s, weights, i, "router", "bf16", (uint64_t)kExperts * kHidden * 2u, &l->router));
		SPARK_TRY(status,
			SparkDeviceStageLayerTensor(s, weights, i, "router_bias", "f32", (uint64_t)kExperts * sizeof(float),
			&l->router_bias));
		SPARK_TRY(status, KeyeVlBindExpert(state, weights, i, "moe_w1", kMoeInter, kHidden, &l->gate));
		SPARK_TRY(status, KeyeVlBindExpert(state, weights, i, "moe_w3", kMoeInter, kHidden, &l->up));
		SPARK_TRY(status, KeyeVlBindExpert(state, weights, i, "moe_w2", kHidden, kMoeInter, &l->down));
		SPARK_TRY(status,
			SparkDeviceFfnBindNamed(s, weights, i, "shared_gate_up", "shared_down", state->shared_rows, &l->shared));
	}
	return status;
}

static SparkStatus KeyeVlRoutedMlp(KeyeVlState *state, const SparkDeviceFrame *frame, const KeyeVlLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU, 0u, 0.0f, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(s, q, state->normed, l->router, l->router_bias, state->router_logits,
		&state->experts, rows, kHidden,
		kExperts, state->local_experts, kTopK, state->tp_degree, SPARK_KEYE_VL_MODEL_ROUTED_SCALE, 1u,
			SPARK_KEYE_VL_MODEL_N_GROUP,
		SPARK_KEYE_VL_MODEL_TOPK_GROUP, 0u, kHidden, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfn(s, q, &ffn, rows, &l->gate, &l->up, &l->down, &state->experts, state->normed));
	SPARK_TRY(status,
		SparkOpsRouteCombineWeighted(s->ops, q, state->experts.out, state->experts.weights, state->partial, &route));
	SPARK_TRY(status,
		SparkDeviceGatedFfn(s, q, state->shared_rows, SPARK_GATED_SILU, 0.0f, &frame->t, &l->shared, &state->ffn_scratch,
		state->normed, state->shared_out));
	SPARK_TRY(status, SparkOpsAddRows(s->ops, q, state->partial, state->shared_out, rows, kHidden, kHidden, kHidden));
	return status;
}

static SparkStatus KeyeVlStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	KeyeVlState *state = (KeyeVlState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, kHidden, kEpsilon);
	for ( uint32_t i = 0u; i < KV_LAYERS && status == SPARK_STATUS_OK; i++ )
	{
		const KeyeVlLayer *l = &state->layers[i];
		status = SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->input_norm, state->normed, &norm);
		SPARK_TRY(status,
			SparkDeviceLatentAttention(s, frame.queue, &state->attention_shape, &state->rope, &frame.t, &l->attention, i,
			&state->attention, state->normed, state->partial));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(status, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->post_norm, state->normed, &norm));
		SPARK_TRY(status,
			i < kDenseLayers ? SparkDeviceGatedFfn(s, frame.queue, state->dense_rows, SPARK_GATED_SILU, 0.0f, &frame.t, &l->ffn,
			&state->ffn_scratch, state->normed, state->partial) : KeyeVlRoutedMlp(state, &frame, l));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(status, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, state->final_norm, frame.t.hidden, &norm));
	return status;
}

static const SparkDeviceStageSpec keye_vl_device_spec = { sizeof(KeyeVlState), 1u, KeyeVlPreInit, KeyeVlShapes,
	KeyeVlConfigure,
	0, KeyeVlScratchSlices, KeyeVlAfterReserve, KeyeVlBindWeights, 0, 0 };
static SparkStatus KeyeVlBindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&keye_vl_device_spec, m, w, g); }

static const uint32_t keye_vl_tp_degrees[4] = { 1u, 2u, 4u, 8u  };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkKeyeVl671bDeviceStageModelAt, KeyeVl, keye_vl_671b, "sparkpipe_keye_vl_device",
	"keye-vl-671b", &keye_vl_device_spec, keye_vl_tp_degrees, SparkDeviceStageClose, KeyeVlStep,
	SparkDeviceStageKeepRelocateOnly, KeyeVlBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkDeepSeekProverV2_671bDeviceStageModelAt, KeyeVl, dsv2_prover_671b,
	"sparkpipe_keye_vl_device", "deepseek-prover-v2-671b", &keye_vl_device_spec, keye_vl_tp_degrees, SparkDeviceStageClose,
	KeyeVlStep, SparkDeviceStageKeepRelocateOnly, KeyeVlBindDevice)
