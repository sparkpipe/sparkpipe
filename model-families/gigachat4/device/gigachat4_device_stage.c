#include <math.h>

#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_gigachat4_device_stage.h"
#include "sparkpipe/spark_gigachat4_model.h"
#include "sparkpipe/spark_rope_plan.h"

#define GC4_ALIGN 128u
#define GC4_FP8_BLOCK 128u
#define GC4_VOCAB SPARK_GIGACHAT4_MODEL_VOCAB
#define GC4_Q_LORA SPARK_GIGACHAT4_MODEL_Q_LORA
#define GC4_KV_LORA SPARK_GIGACHAT4_MODEL_KV_LORA
#define GC4_QK_NOPE SPARK_GIGACHAT4_MODEL_QK_NOPE
#define GC4_QK_ROPE SPARK_GIGACHAT4_MODEL_QK_ROPE
#define GC4_QK_DIM SPARK_GIGACHAT4_MODEL_QK_DIM
#define GC4_V_DIM SPARK_GIGACHAT4_MODEL_V_DIM
#define GC4_SLOT SPARK_GIGACHAT4_MODEL_SLOT
#define GC4_IDX_HEADS SPARK_GIGACHAT4_MODEL_INDEX_HEADS
#define GC4_IDX_DIM SPARK_GIGACHAT4_MODEL_INDEX_DIM
#define GC4_IDX_WIDTH SPARK_GIGACHAT4_MODEL_INDEX_WIDTH
#define GC4_IDX_TOPK SPARK_GIGACHAT4_MODEL_INDEX_TOPK
#define GC4_GDN_K_DIM SPARK_GIGACHAT4_MODEL_GDN_KEY_DIM
#define GC4_GDN_V_DIM SPARK_GIGACHAT4_MODEL_GDN_VAL_DIM
#define GC4_GDN_CONV SPARK_GIGACHAT4_MODEL_GDN_CONV
#define GC4_NORM_RANK SPARK_GIGACHAT4_MODEL_NORM_RANK
#define GC4_TOP_K SPARK_GIGACHAT4_MODEL_TOP_K
#define GC4_EPS SPARK_GIGACHAT4_MODEL_RMS_EPS
#define GC4_NORM_GATE SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT
#define GC4_ROUTED_SCALE SPARK_GIGACHAT4_MODEL_ROUTED_SCALE
#define GC4_SWIGLU_LIMIT SPARK_GIGACHAT4_MODEL_SWIGLU_LIMIT
#define GC4_TAG "sparkpipe_gigachat4_device"

typedef struct Gc4DeviceVariant
{
	uint32_t tp_degree, hidden, layers, full_layers, gdn_layers, dense_layers;
	uint32_t dense_inter, moe_inter, experts, heads, gdn_k_heads, gdn_v_heads;
	float alpha_q, alpha_kv;
} Gc4DeviceVariant;

typedef struct Gc4GatedNormWeights
{
	SparkTensor weight, gate_up, gate_down;
} Gc4GatedNormWeights;

typedef struct Gc4DeviceLayer
{
	Gc4GatedNormWeights in_norm, post_attn_norm, pre_mlp_norm, post_mlp_norm, q_a_norm, kv_a_norm;
	SparkDeviceLatentAttentionWeights attn;
	SparkDeviceWeight index_q;
	SparkTensor index_k, index_k_norm, index_weights;
	SparkDeviceGatedDeltaWeights gdn;
	SparkDeviceFfnWeights ffn, shared;
	SparkTensor router, router_bias;
	SparkDeviceExpertMatrix gate, up, down;
	uint32_t is_full, full_slot, gdn_slot;
} Gc4DeviceLayer;

typedef struct Gc4DeviceState
{
	SparkDeviceStageBase base;
	const Gc4DeviceVariant *v;
	uint32_t dense_rows, shared_rows, local_experts, is_fp8;
	SparkDeviceLatentAttentionShape attn_shape;
	SparkDeviceLatentAttentionRope attn_rope;
	SparkDeviceGatedDeltaShape gdn_shape;
	SparkIndexerShape index_shape;
	SparkHeadRopeParams index_query_rope, index_key_rope;
	Gc4GatedNormWeights final_norm;
	Gc4DeviceLayer layers[SPARK_GIGACHAT4_MODEL_MAX_LAYERS];
	SparkTensor normed, partial, shared_out, router_logits, gn_hv, gn_up, gn_gate;
	SparkDeviceLatentAttentionScratch attn;
	SparkDeviceGatedDeltaScratch gdn;
	SparkTensor index_key, index_query, index_weights, index_scores, selected;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} Gc4DeviceState;

static void Gc4PreInit(void *raw,
	const void *variant) { ((Gc4DeviceState *)raw)->v = (const Gc4DeviceVariant *)variant; }
static uint32_t Gc4LocalHeads(const Gc4DeviceState *s) { return s->v->heads / s->v->tp_degree; }

static SparkHeadRopeParams Gc4IndexRope(uint32_t heads, const float *table)
{
	SparkHeadRopeParams p = { .heads = heads, .head_dimension = GC4_QK_ROPE, .rope_dimension = GC4_QK_ROPE,
		.input_stride = heads * GC4_IDX_DIM, .output_stride = heads * GC4_IDX_DIM, .input_offset = 0u,
		.input_head_stride = GC4_IDX_DIM, .output_head_stride = GC4_IDX_DIM, .plain = 1u, .interleaved = 1u,
			.scale = 1.0f };
	for ( uint32_t pair = 0u; pair < GC4_QK_ROPE / 2u; pair++ ) p.inverse_frequency[pair] = table[pair];
	return p;
}

static void Gc4Shapes(void *raw)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	const Gc4DeviceVariant *v = state->v;
	float table[SPARK_KERNEL_ROPE_PAIRS];
	state->index_shape = (SparkIndexerShape){ .heads = GC4_IDX_HEADS, .head_dimension = GC4_IDX_DIM,
		.key_norm = SPARK_INDEXER_NORM_NONE,
		.key_norm_epsilon = GC4_EPS, .score_scale = SPARK_GIGACHAT4_MODEL_IDX_QK_SCALE,
			.weight_scale = SPARK_GIGACHAT4_MODEL_IDX_WSCALE,
		.topk = GC4_IDX_TOPK, .key_ratio = 1u, .query_stride = GC4_IDX_WIDTH, .weight_stride = GC4_IDX_HEADS,
			.key_stride = GC4_IDX_DIM };
	state->base.shape = (SparkDeviceStageShape){ .tag = GC4_TAG, .hidden = v->hidden, .vocab = GC4_VOCAB,
		.layers = v->layers,
		.kv_layers = v->full_layers, .kv_heads = 1u, .kv_head_dimension = GC4_SLOT, .pack_alignment = GC4_ALIGN,
			.epsilon = GC4_EPS,
		.projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u, .logit_softcap = SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP,
		.logit_scale = 1.0f, .index_layers = v->full_layers,
		.index_page_bytes = SparkIndexerCacheBytes(&state->index_shape, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS) };
	state->attn_shape = (SparkDeviceLatentAttentionShape){ .heads = v->heads, .nope = GC4_QK_NOPE, .rope = GC4_QK_ROPE,
		.latent = GC4_KV_LORA,
		.value_dimension = GC4_V_DIM, .rope_theta = SPARK_GIGACHAT4_MODEL_ROPE_THETA, .epsilon = GC4_EPS,
		.scale = SPARK_GIGACHAT4_MODEL_MLA_QK_SCALE, .head_gate = SPARK_LATENT_GATE_ELEMENT, .query_lora = GC4_Q_LORA,
		.norm_bf16 = 1u, .tensor_prefix = "attn_", .rope_factor = (float)SPARK_GIGACHAT4_MODEL_YARN_FACTOR,
		.rope_beta_fast = (float)SPARK_GIGACHAT4_MODEL_YARN_BETA_FAST,
			.rope_beta_slow = (float)SPARK_GIGACHAT4_MODEL_YARN_BETA_SLOW,
		.rope_original = (uint32_t)SPARK_GIGACHAT4_MODEL_YARN_ORIG, .norm_a_name = 1u };
	state->gdn_shape = (SparkDeviceGatedDeltaShape){ .key_heads = v->gdn_k_heads / v->tp_degree,
		.value_heads = v->gdn_v_heads / v->tp_degree,
		.key_dimension = GC4_GDN_K_DIM, .value_dimension = GC4_GDN_V_DIM, .conv_taps = GC4_GDN_CONV, .epsilon = GC4_EPS,
			.sigmoid_gate = 1u };
	SparkRopeYarnRampTable(table, GC4_QK_ROPE, (float)SPARK_GIGACHAT4_MODEL_ROPE_THETA,
		(float)SPARK_GIGACHAT4_MODEL_YARN_FACTOR,
		(float)SPARK_GIGACHAT4_MODEL_YARN_BETA_FAST, (float)SPARK_GIGACHAT4_MODEL_YARN_BETA_SLOW,
			(uint32_t)SPARK_GIGACHAT4_MODEL_YARN_ORIG);
	state->index_query_rope = Gc4IndexRope(GC4_IDX_HEADS, table);
	state->index_key_rope = Gc4IndexRope(1u, table);
}

static uint32_t Gc4RecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const Gc4DeviceState *state = (const Gc4DeviceState *)raw;
	pools[SPARK_DEVICE_GATED_DELTA_STATE_POOL] = (SparkDeviceStageRecurrentPlan){ state->v->gdn_layers,
		SparkDeviceGatedDeltaStateBytes(&state->gdn_shape) };
	pools[SPARK_DEVICE_GATED_DELTA_WINDOW_POOL] = (SparkDeviceStageRecurrentPlan){ state->v->gdn_layers,
		SparkDeviceGatedDeltaWindowBytes(&state->gdn_shape) };
	return SPARK_DEVICE_GATED_DELTA_POOLS;
}

static SparkStatus Gc4Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	if ( v->heads % v->tp_degree != 0u || v->gdn_k_heads % v->tp_degree != 0u || v->gdn_v_heads % v->tp_degree != 0u )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_UNSUPPORTED,
			"gigachat4 tp_degree must divide attention and gdn heads");
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", v->hidden }, { "layers", v->layers }, { "full_layers",
		v->full_layers },
		{ "gdn_layers", v->gdn_layers }, { "dense_layers", v->dense_layers }, { "vocab_rows", SparkCeilDivU32(GC4_VOCAB,
			v->tp_degree) },
		{ "experts", v->experts }, { "top_k", GC4_TOP_K }, { "moe_intermediate", v->moe_inter } };
	SparkStatus status = SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
	SPARK_TRY(status, SparkNamedPackConfigU32(&s->pack, "dense_rows", &state->dense_rows));
	SPARK_TRY(status, SparkNamedPackConfigU32(&s->pack, "shared_rows", &state->shared_rows));
	SPARK_TRY(status, SparkNamedPackConfigU32(&s->pack, "local_experts", &state->local_experts));
	if ( status == SPARK_STATUS_OK && SparkNamedPackConfigU32(&s->pack, "is_fp8",
		&state->is_fp8) != SPARK_STATUS_OK ) state->is_fp8 = 0u;
	if ( status == SPARK_STATUS_OK && (state->dense_rows == 0u || state->shared_rows == 0u || state->local_experts ==
		0u) )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_INVALID_ARGUMENT,
			"gigachat4 pack needs nonzero dense_rows, shared_rows and local_experts");
	return status;
}

static uint32_t Gc4ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t lh = Gc4LocalHeads(state), mix = SparkDeviceGatedDeltaMix(&state->gdn_shape);
	const uint32_t gates = SparkDeviceGatedDeltaGates(&state->gdn_shape),
		vals = SparkDeviceGatedDeltaValues(&state->gdn_shape);
	const uint64_t rows = s->max_rows, hidden = v->hidden, routes = rows * GC4_TOP_K, heads = lh;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows);
	const uint64_t gn_dim = SparkDeviceStageMax(hidden, (uint64_t)GC4_Q_LORA);
	const uint32_t score_stride = SparkIndexerScoreStride(s->max_positions);
	const uint64_t attn_rec = SparkDeviceStageMax(SparkOpsAttentionScratchBytes(s->max_rows, lh, GC4_KV_LORA,
		s->max_positions),
		SparkIndexerAttentionScratchBytes(s->max_rows, lh, GC4_KV_LORA, GC4_IDX_TOPK));
	const uint64_t dq_a = SparkDeviceStageMax(SparkDeviceStageMax((uint64_t)GC4_IDX_WIDTH * GC4_Q_LORA,
		(uint64_t)heads * GC4_QK_DIM * GC4_Q_LORA),
		SparkDeviceStageMax((uint64_t)mix * hidden, (uint64_t)2u * ffn * hidden));
	const uint64_t dq_b = SparkDeviceStageMax((uint64_t)hidden * SparkDeviceStageMax((uint64_t)vals,
		heads * GC4_V_DIM), (uint64_t)GC4_Q_LORA * hidden);
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * hidden * 2u,
			&state->shared_out },
		{ rows * v->experts * sizeof(float), &state->router_logits }, { rows * gn_dim * 2u, &state->gn_hv },
		{ rows * GC4_NORM_RANK * 2u, &state->gn_up }, { rows * gn_dim * 2u, &state->gn_gate },
		{ rows * mix * 2u, &state->gdn.mix }, { rows * gates * 2u, &state->gdn.gates },
		{ SparkOpsDeltaScratchBytes(s->max_rows, state->gdn_shape.key_heads, state->gdn_shape.value_heads, GC4_GDN_K_DIM),
			&state->gdn.delta },
		{ rows * vals * 2u, &state->gdn.core }, { rows * vals * 2u, &state->gdn.gated },
		{ SparkDeviceGatedDeltaKeepBytes(&state->gdn_shape, s->verify_rows, v->gdn_layers), &state->gdn.keep },
		{ SparkDeviceGatedDeltaSnapshotBytes(&state->gdn_shape), &state->gdn.snapshots },
		{ rows * GC4_Q_LORA * 2u, &state->attn.query_lora }, { rows * heads * GC4_QK_DIM * 2u, &state->attn.query },
		{ rows * GC4_SLOT * 2u, &state->attn.kv }, { rows * heads * GC4_V_DIM * 2u, &state->attn.gate },
		{ rows * heads * GC4_SLOT * 2u, &state->attn.packed }, { attn_rec, &state->attn.records },
		{ rows * heads * GC4_KV_LORA * 2u, &state->attn.latent }, { rows * heads * GC4_V_DIM * 2u, &state->attn.value },
		{ rows * GC4_IDX_DIM * 2u, &state->index_key }, { rows * GC4_IDX_WIDTH * 2u, &state->index_query },
		{ rows * GC4_IDX_HEADS * 2u, &state->index_weights }, { SparkIndexerScoreBytes(s->max_rows, score_stride),
			&state->index_scores },
		{ SparkIndexerSelectedBytes(s->max_rows, GC4_IDX_TOPK), &state->selected },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(dq_a, dq_b) * 2u, &s->dequant }
	};
	const uint32_t count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan);
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, v->moe_inter, hidden, slices, count);
}

static SparkStatus Gc4AfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&state->attn_shape, Gc4LocalHeads(state), &state->attn_rope);
	return SPARK_STATUS_OK;
}

static SparkStatus Gc4BindGatedNormGlobal(SparkDeviceStage *s, const SparkStageRunnerDeviceWeights *weights,
	const char *prefix,
	uint32_t dim, Gc4GatedNormWeights *out)
{
	char name[96];
	snprintf(name, sizeof(name), "%s.weight", prefix);
	SparkStatus status = SparkDeviceStageTensor(s, weights, name, "bf16", (uint64_t)dim * 2u, &out->weight);
	snprintf(name, sizeof(name), "%s.gate_up", prefix);
	SPARK_TRY(status, SparkDeviceStageTensor(s, weights, name, "bf16", (uint64_t)GC4_NORM_RANK * dim * 2u,
		&out->gate_up));
	snprintf(name, sizeof(name), "%s.gate_down", prefix);
	SPARK_TRY(status, SparkDeviceStageTensor(s, weights, name, "bf16", (uint64_t)dim * GC4_NORM_RANK * 2u,
		&out->gate_down));
	return status;
}

static SparkStatus Gc4BindGatedNormLayer(SparkDeviceStage *s, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index,
	const char *prefix, uint32_t dim, Gc4GatedNormWeights *out)
{
	char full[96];
	snprintf(full, sizeof(full), "layers.%u.%s", index, prefix);
	return Gc4BindGatedNormGlobal(s, weights, full, dim, out);
}

static SparkStatus Gc4BindExpert(Gc4DeviceState *state, const SparkStageRunnerDeviceWeights *weights,
	uint32_t index, const char *name,
	uint64_t rows, uint64_t columns, SparkDeviceExpertMatrix *matrix)
{
	const SdsExpertReq req = {
		&state->base.stage, weights, index, name, rows, columns,
		state->local_experts, GC4_TOP_K, GC4_FP8_BLOCK, state->is_fp8
	};
	return SdsBindRoutedExpert(&req, matrix);
}

static SparkStatus Gc4BindFullAttn(Gc4DeviceState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t i,
	Gc4DeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t hidden = state->v->hidden, lh = Gc4LocalHeads(state);
	SparkStatus status = SparkDeviceStageLayerWeight(s, weights, i, "attn_q_a", GC4_Q_LORA, hidden,
		&l->attn.query_down);
	SPARK_TRY(status, Gc4BindGatedNormLayer(s, weights, i, "attn_q_a_norm", GC4_Q_LORA, &l->q_a_norm));
	SPARK_TRY(status, SparkDeviceStageLayerWeight(s, weights, i, "attn_q_b", lh * GC4_QK_DIM, GC4_Q_LORA,
		&l->attn.query));
	SPARK_TRY(status, SparkDeviceStageLayerWeight(s, weights, i, "attn_kv_a", GC4_SLOT, hidden, &l->attn.kv));
	SPARK_TRY(status, Gc4BindGatedNormLayer(s, weights, i, "attn_kv_a_norm", GC4_KV_LORA, &l->kv_a_norm));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "attn_uk", "bf16",
		lh * GC4_KV_LORA * GC4_QK_NOPE * 2u, &l->attn.key_up));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "attn_uv", "bf16", lh * GC4_V_DIM * GC4_KV_LORA * 2u,
		&l->attn.value_up));
	SPARK_TRY(status, SparkDeviceStageLayerWeight(s, weights, i, "attn_gate", lh * GC4_V_DIM, hidden, &l->attn.gate));
	SPARK_TRY(status, SparkDeviceStageLayerWeight(s, weights, i, "attn_out", hidden, lh * GC4_V_DIM, &l->attn.out));
	SPARK_TRY(status, SparkDeviceStageLayerWeight(s, weights, i, "index_q", GC4_IDX_WIDTH, GC4_Q_LORA, &l->index_q));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "index_k", "bf16",
		(uint64_t)GC4_IDX_DIM * hidden * 2u, &l->index_k));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "index_k_norm", "bf16", (uint64_t)GC4_IDX_DIM * 2u,
		&l->index_k_norm));
	SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "index_weights", "bf16",
		(uint64_t)GC4_IDX_HEADS * hidden * 2u, &l->index_weights));
	SPARK_TRY(status, SparkDeviceStageNoteKvRead(s, 0u, (GC4_SLOT + GC4_KV_LORA) * sizeof(uint16_t)));
	return status;
}

static SparkStatus Gc4BindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	Gc4DeviceState *state = (Gc4DeviceState *)raw;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	uint32_t full_slot = 0u, gdn_slot = 0u;
	SparkStatus status = Gc4BindGatedNormGlobal(s, weights, "final_norm", v->hidden, &state->final_norm);
	for ( uint32_t i = 0u; i < v->layers && status == SPARK_STATUS_OK; i++ )
	{
		Gc4DeviceLayer *l = &state->layers[i];
		l->is_full = SparkGigaChat4IsFullAttn(i);
		l->full_slot = l->is_full != 0u ? full_slot++ : 0u;
		l->gdn_slot = l->is_full == 0u ? gdn_slot++ : 0u;
		status = Gc4BindGatedNormLayer(s, weights, i, "input_norm", v->hidden, &l->in_norm);
		SPARK_TRY(status, Gc4BindGatedNormLayer(s, weights, i, "post_attn_norm", v->hidden, &l->post_attn_norm));
		SPARK_TRY(status, Gc4BindGatedNormLayer(s, weights, i, "pre_mlp_norm", v->hidden, &l->pre_mlp_norm));
		SPARK_TRY(status, Gc4BindGatedNormLayer(s, weights, i, "post_mlp_norm", v->hidden, &l->post_mlp_norm));
		if ( l->is_full != 0u ) SPARK_TRY(status, Gc4BindFullAttn(state, weights, i, l));
		else SPARK_TRY(status, SparkDeviceGatedDeltaBind(s, weights, i, &state->gdn_shape, &l->gdn));
		if ( i < v->dense_layers )
		{
			SPARK_TRY(status, SparkDeviceFfnBind(s, weights, i, state->dense_rows, &l->ffn));
			continue;
		}
		SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "router", "bf16",
			(uint64_t)v->experts * v->hidden * 2u, &l->router));
		SPARK_TRY(status, SparkDeviceStageLayerTensor(s, weights, i, "router_bias", "f32",
			(uint64_t)v->experts * sizeof(float), &l->router_bias));
		SPARK_TRY(status, Gc4BindExpert(state, weights, i, "moe_w1", v->moe_inter, v->hidden, &l->gate));
		SPARK_TRY(status, Gc4BindExpert(state, weights, i, "moe_w3", v->moe_inter, v->hidden, &l->up));
		SPARK_TRY(status, Gc4BindExpert(state, weights, i, "moe_w2", v->hidden, v->moe_inter, &l->down));
		SPARK_TRY(status, SparkDeviceFfnBindNamed(s, weights, i, "shared_gate_up", "shared_down", state->shared_rows,
			&l->shared));
	}
	if ( status == SPARK_STATUS_OK && (full_slot != v->full_layers || gdn_slot != v->gdn_layers) )
		return SparkDeviceStageRefuse(s, SPARK_STATUS_TARGET_MISMATCH,
			"gigachat4 layer counts mismatch full_layers/gdn_layers");
	return status;
}

static SparkStatus Gc4GatedNorm(Gc4DeviceState *state, SparkDeviceQueue *q, SparkTensor src, uint32_t in_stride,
	const Gc4GatedNormWeights *norm, SparkTensor dst, uint32_t out_stride, uint32_t rows, uint32_t dim, float scale,
		uint32_t add_to_dst)
{
	SparkDeviceStage *s = &state->base.stage;
	const SparkNormParams rms = { .rows = rows, .dimension = dim, .input_stride = in_stride, .output_stride = dim,
		.epsilon = GC4_EPS };
	const SparkHeadGateParams g1 = { .rows = rows, .heads = 1u, .head_dimension = GC4_NORM_RANK,
		.gate_stride = GC4_NORM_RANK,
		.gate_head_stride = GC4_NORM_RANK, .activation = SPARK_HEAD_GATE_SIGMOID_BF16 };
	const SparkHeadGateParams g2 = { .rows = rows, .heads = 1u, .head_dimension = dim, .gate_stride = dim,
		.gate_head_stride = dim, .activation = SPARK_HEAD_GATE_SIGMOID_BF16 };
	SparkStatus status = SparkOpsRmsNormBf16(s->ops, q, src, norm->weight, state->gn_hv, &rms);
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->gn_hv, dim, norm->gate_up, state->gn_up, GC4_NORM_RANK, rows, dim,
		GC4_NORM_RANK));
	SPARK_TRY(status, SparkOpsHeadGate(s->ops, q, state->gn_up, state->gn_up, &g1));
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->gn_up, GC4_NORM_RANK, norm->gate_down, state->gn_gate, dim, rows,
		GC4_NORM_RANK, dim));
	SPARK_TRY(status, SparkOpsHeadGate(s->ops, q, state->gn_hv, state->gn_gate, &g2));
	SPARK_TRY(status, SparkOpsScaleRows(s->ops, q, state->gn_hv, (uint64_t)rows * dim, scale));
	if ( add_to_dst != 0u )
		SPARK_TRY(status, SparkOpsAddRows(s->ops, q, dst, state->gn_hv, rows, dim, out_stride, dim));
	else if ( out_stride == dim )
		SPARK_TRY(status, SparkDeviceCopy(q, dst.range, state->gn_hv.range, (uint64_t)rows * dim * sizeof(uint16_t)));
	else
	{
		const SparkNormParams copy = { .rows = rows, .dimension = dim, .input_stride = dim, .output_stride = out_stride,
			.weightless = 1u };
		(void)copy;
		SPARK_TRY(status, SparkDeviceFill(q, dst.range, 0u, (uint64_t)rows * out_stride * sizeof(uint16_t)));
		SPARK_TRY(status, SparkOpsAddRows(s->ops, q, dst, state->gn_hv, rows, dim, out_stride, dim));
	}
	return status;
}

static uint32_t Gc4MaxPosition(const SparkDeviceFrame *frame)
{
	uint32_t best = 0u;
	for ( uint32_t r = 0u; frame->t.host_positions != 0 && r < frame->t.rows; r++ )
		if ( frame->t.host_positions[r] > best ) best = frame->t.host_positions[r];
	return best;
}

static SparkStatus Gc4StoreFullKv(
	Gc4DeviceState *state,
	const SparkDeviceFrame *frame,
	const Gc4DeviceLayer *l,
	SparkOpsPaged *paged,
	SparkStatus status)
{
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows;
	const SparkNormParams kv_rms = {
		.rows = rows, .dimension = GC4_KV_LORA,
		.input_stride = GC4_SLOT, .output_stride = GC4_KV_LORA, .epsilon = GC4_EPS
	};
	const SparkHeadGateParams g1 = {
		.rows = rows, .heads = 1u, .head_dimension = GC4_NORM_RANK,
		.gate_stride = GC4_NORM_RANK, .gate_head_stride = GC4_NORM_RANK,
		.activation = SPARK_HEAD_GATE_SIGMOID_BF16
	};
	const SparkHeadGateParams g2 = {
		.rows = rows, .heads = 1u, .head_dimension = GC4_KV_LORA,
		.gate_stride = GC4_KV_LORA, .gate_head_stride = GC4_KV_LORA,
		.activation = SPARK_HEAD_GATE_SIGMOID_BF16
	};
	const SparkKvParams store_k = {
		.rows = rows, .kv_heads = 1u, .head_dimension = GC4_SLOT, .value_dimension = GC4_KV_LORA,
		.page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS, .pages_per_sequence = s->pages_per_sequence,
		.key_stride = GC4_SLOT, .value_stride = GC4_KV_LORA, .pool_pages = s->pool_pages
	};
	const SparkHeadRopeParams copy_rope = {
		.rows = rows, .heads = 1u, .head_dimension = GC4_KV_LORA,
		.input_stride = GC4_KV_LORA, .output_stride = GC4_SLOT,
		.input_head_stride = GC4_KV_LORA, .output_head_stride = GC4_SLOT,
		.plain = 1u, .scale = 1.0f
	};
	SPARK_TRY(status, SparkOpsRmsNormBf16(s->ops, q, state->attn.kv, l->kv_a_norm.weight, state->gn_hv, &kv_rms));
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->gn_hv, GC4_KV_LORA, l->kv_a_norm.gate_up,
		state->gn_up, GC4_NORM_RANK, rows, GC4_KV_LORA, GC4_NORM_RANK));
	SPARK_TRY(status, SparkOpsHeadGate(s->ops, q, state->gn_up, state->gn_up, &g1));
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->gn_up, GC4_NORM_RANK, l->kv_a_norm.gate_down,
		state->gn_gate, GC4_KV_LORA, rows, GC4_NORM_RANK, GC4_KV_LORA));
	SPARK_TRY(status, SparkOpsHeadGate(s->ops, q, state->gn_hv, state->gn_gate, &g2));
	SPARK_TRY(status, SparkOpsScaleRows(s->ops, q, state->gn_hv, (uint64_t)rows * GC4_KV_LORA,
		GC4_NORM_GATE * v->alpha_kv));
	SPARK_TRY(status, SparkOpsScaleRows(s->ops, q, state->attn.kv, (uint64_t)rows * GC4_SLOT, 1.0f));
	SPARK_TRY(status, SparkOpsHeadRmsNormRope(
		s->ops, q, state->gn_hv, state->gn_hv, frame->t.positions, state->attn.kv, &copy_rope));
	paged->kv_heads = 1u;
	SPARK_TRY(status, SparkOpsKvStore(s->ops, q, paged, state->attn.kv, state->gn_hv, &store_k));
	return status;
}

static SparkStatus Gc4AttendSparse(
	Gc4DeviceState *state,
	const SparkDeviceFrame *frame,
	const Gc4DeviceLayer *l,
	const SparkIndexerCache *icache,
	uint32_t stride)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows;
	const uint32_t hidden = state->v->hidden;
	SparkHeadRopeParams iq_rope = state->index_query_rope;
	iq_rope.rows = rows;
	const SparkDeviceLatentSelection sel = {
		.sparse = 1u, .selected = state->selected, .topk = GC4_IDX_TOPK, .key_ratio = 1u
	};
	SparkStatus st = SparkDeviceLinearWeight(
		s, q, state->attn.query_lora, GC4_Q_LORA, &l->index_q,
		state->index_query, GC4_IDX_WIDTH, rows, GC4_Q_LORA, GC4_IDX_WIDTH);
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(
		s->ops, q, state->index_query, state->index_query,
		frame->t.positions, state->index_query, &iq_rope));
	SPARK_TRY(st, SparkDeviceLinear(
		s, q, state->normed, hidden, l->index_weights,
		state->index_weights, GC4_IDX_HEADS, rows, hidden, GC4_IDX_HEADS));
	SPARK_TRY(st, SparkIndexerSelect(
		s->ops, q, icache, state->index_query, state->index_weights,
		frame->t.sequence_of_row, frame->t.positions,
		SparkTensorSlice(state->index_scores, 0u, SparkIndexerScoreBytes(rows, stride)),
		state->selected, &state->index_shape, rows, stride));
	SPARK_TRY(st, SparkDeviceLatentAttentionAttendSelected(
		s, q, &state->attn_shape, &frame->t, &l->attn,
		l->full_slot, &state->attn, &sel, state->attn.records, 0u, rows));
	return st;
}

static SparkStatus Gc4FullAttn(Gc4DeviceState *state, const SparkDeviceFrame *frame, const Gc4DeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows, hidden = v->hidden, lh = Gc4LocalHeads(state);
	const uint64_t uk_bytes = (uint64_t)GC4_KV_LORA * GC4_QK_NOPE * sizeof(uint16_t);
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame->t, l->full_slot);
	SparkIndexerCache icache = SparkDeviceStageIndexCache(s, l->full_slot);
	SparkHeadRopeParams q_rope = state->attn_rope.query, k_rope = state->attn_rope.key;
	SparkHeadRopeParams ik_rope = state->index_key_rope;
	const SparkNormParams ik_norm = SparkDeviceStageNormParams(rows, GC4_IDX_DIM, GC4_EPS);
	const uint32_t max_pos = Gc4MaxPosition(frame);
	const uint32_t sparse = max_pos >= GC4_IDX_TOPK ? 1u : 0u;
	SparkStatus status = SparkDeviceLinearWeight(s, q, state->normed, hidden, &l->attn.query_down,
		state->attn.query_lora, GC4_Q_LORA, rows, hidden, GC4_Q_LORA);
	SPARK_TRY(status, Gc4GatedNorm(state, q, state->attn.query_lora, GC4_Q_LORA, &l->q_a_norm, state->attn.query_lora,
		GC4_Q_LORA, rows, GC4_Q_LORA, GC4_NORM_GATE * v->alpha_q, 0u));
	SPARK_TRY(status, SparkDeviceLinearWeight(s, q, state->attn.query_lora, GC4_Q_LORA, &l->attn.query,
		state->attn.query, lh * GC4_QK_DIM, rows, GC4_Q_LORA, lh * GC4_QK_DIM));
	SPARK_TRY(status, SparkDeviceLinearWeight(s, q, state->normed, hidden, &l->attn.kv, state->attn.kv, GC4_SLOT, rows,
		hidden, GC4_SLOT));
	SPARK_TRY(status, SparkDeviceLinearWeight(s, q, state->normed, hidden, &l->attn.gate, state->attn.gate,
		lh * GC4_V_DIM, rows, hidden, lh * GC4_V_DIM));
	for ( uint32_t h = 0u; h < lh && status == SPARK_STATUS_OK; h++ )
	{
		const uint64_t in_at = (uint64_t)h * GC4_QK_DIM * sizeof(uint16_t),
			out_at = (uint64_t)h * GC4_SLOT * sizeof(uint16_t);
		status = SparkDeviceLinear(s, q, SparkTensorSlice(state->attn.query, in_at, state->attn.query.bytes - in_at),
			lh * GC4_QK_DIM,
			SparkTensorSlice(l->attn.key_up, (uint64_t)h * uk_bytes, uk_bytes),
			SparkTensorSlice(state->attn.packed, out_at, state->attn.packed.bytes - out_at), lh * GC4_SLOT, rows,
				GC4_QK_NOPE, GC4_KV_LORA);
	}
	q_rope.rows = k_rope.rows = ik_rope.rows = rows;
	SPARK_TRY(status, SparkOpsHeadRmsNormRope(s->ops, q, state->attn.query, state->attn.query, frame->t.positions,
		SparkTensorSlice(state->attn.packed, (uint64_t)GC4_KV_LORA * sizeof(uint16_t),
			state->attn.packed.bytes - (uint64_t)GC4_KV_LORA * sizeof(uint16_t)), &q_rope));
	SPARK_TRY(status, SparkOpsHeadRmsNormRope(s->ops, q, state->attn.kv, state->attn.kv, frame->t.positions,
		SparkTensorSlice(state->attn.kv, (uint64_t)GC4_KV_LORA * sizeof(uint16_t),
			state->attn.kv.bytes - (uint64_t)GC4_KV_LORA * sizeof(uint16_t)), &k_rope));
	status = Gc4StoreFullKv(state, frame, l, &paged, status);
	SPARK_TRY(status, SparkDeviceLinear(s, q, state->normed, hidden, l->index_k, state->index_key, GC4_IDX_DIM, rows,
		hidden, GC4_IDX_DIM));
	SPARK_TRY(status, SparkOpsRmsNormBf16(s->ops, q, state->index_key, l->index_k_norm, state->index_key, &ik_norm));
	SPARK_TRY(status, SparkIndexerStoreKeys(s->ops, q, &icache, state->index_key, 0, 0, &ik_rope,
		frame->t.sequence_of_row, frame->t.positions,
		frame->t.tree != 0u ? frame->t.slots : frame->t.positions, &state->index_shape, rows));
	if ( status == SPARK_STATUS_OK && sparse != 0u )
	{
		status = Gc4AttendSparse(state, frame, l, &icache, SparkIndexerScoreStride(max_pos + 1u));
	}
	else
		SPARK_TRY(status, SparkDeviceLatentAttentionAttend(s, q, &state->attn_shape, &frame->t, &l->attn, l->full_slot,
			&state->attn, 0u, rows));
	SPARK_TRY(status, SparkDeviceLatentAttentionOutput(s, q, &state->attn_shape, &frame->t, &l->attn, &state->attn,
		state->partial));
	return status;
}

static SparkStatus Gc4MoeMlp(Gc4DeviceState *state, const SparkDeviceFrame *frame, const Gc4DeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceQueue *q = frame->queue;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, GC4_TOP_K, v->moe_inter, SPARK_GATED_SILU_GATE_LIMIT,
		1u, GC4_SWIGLU_LIMIT, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(s, q, state->normed, l->router, l->router_bias,
		state->router_logits, &state->experts,
		rows, v->hidden, v->experts, state->local_experts, GC4_TOP_K, v->tp_degree, GC4_ROUTED_SCALE, 0u, 1u, 1u, 0u,
			v->hidden, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfn(s, q, &ffn, rows, &l->gate, &l->up, &l->down, &state->experts,
		state->normed));
	SPARK_TRY(status, SparkDeviceGatedFfn(s, q, state->shared_rows, SPARK_GATED_SILU_GATE_LIMIT, GC4_SWIGLU_LIMIT,
		&frame->t, &l->shared, &state->ffn_scratch, state->normed, state->shared_out));
	SPARK_TRY(status, SparkOpsRouteCombineShared(s->ops, q, state->experts.out, state->shared_out, state->partial,
		&route));
	return status;
}

static SparkStatus Gc4Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Gc4DeviceState *state = (Gc4DeviceState *)model;
	const Gc4DeviceVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	for ( uint32_t i = 0u; i < v->layers && status == SPARK_STATUS_OK; i++ )
	{
		const Gc4DeviceLayer *l = &state->layers[i];
		status = Gc4GatedNorm(state, frame.queue, frame.t.hidden, v->hidden, &l->in_norm, state->normed, v->hidden,
			frame.t.rows, v->hidden, GC4_NORM_GATE, 0u);
		if ( status == SPARK_STATUS_OK )
			status = l->is_full != 0u
				? Gc4FullAttn(state, &frame, l)
				: SparkDeviceGatedDelta(s, frame.queue, &state->gdn_shape, &frame.t, &l->gdn, l->gdn_slot, &state->gdn,
					state->normed, state->partial);
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, Gc4GatedNorm(state, frame.queue, state->partial, v->hidden, &l->post_attn_norm, frame.t.hidden,
			v->hidden, frame.t.rows, v->hidden, GC4_NORM_GATE, 1u));
		SPARK_TRY(status, Gc4GatedNorm(state, frame.queue, frame.t.hidden, v->hidden, &l->pre_mlp_norm, state->normed,
			v->hidden, frame.t.rows, v->hidden, GC4_NORM_GATE, 0u));
		if ( status == SPARK_STATUS_OK )
			status = i < v->dense_layers
				? SparkDeviceGatedFfn(s, frame.queue, state->dense_rows, SPARK_GATED_SILU_GATE_LIMIT, GC4_SWIGLU_LIMIT,
					&frame.t, &l->ffn, &state->ffn_scratch, state->normed, state->partial)
				: Gc4MoeMlp(state, &frame, l);
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, Gc4GatedNorm(state, frame.queue, state->partial, v->hidden, &l->post_mlp_norm, frame.t.hidden,
			v->hidden, frame.t.rows, v->hidden, GC4_NORM_GATE, 1u));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(status, Gc4GatedNorm(state, frame.queue, frame.t.hidden, v->hidden, &state->final_norm, frame.t.hidden,
		v->hidden, frame.t.rows, v->hidden, GC4_NORM_GATE, 0u));
	return status;
}

static SparkStatus Gc4Keep(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{
	Gc4DeviceState *state = (Gc4DeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageKeepIndexKv(s, queue, step, kept, state->v->full_layers, GC4_IDX_DIM);
	SPARK_TRY(status, SparkDeviceStageKeepTables(s, step, kept, &keep));
	for ( uint32_t i = 0u; i < state->v->layers && status == SPARK_STATUS_OK; i++ )
		if ( state->layers[i].is_full == 0u )
			status = SparkDeviceGatedDeltaKeep(s, queue, &state->gdn_shape, &keep, &state->layers[i].gdn,
				state->layers[i].gdn_slot, &state->gdn);
	return status;
}

static const SparkDeviceStageSpec gc4_device_spec = { sizeof(Gc4DeviceState), 0u, Gc4PreInit, Gc4Shapes,
	Gc4Configure,
	Gc4RecurrentPools, Gc4ScratchSlices, Gc4AfterReserve, Gc4BindWeights, 0, 0 };
static SparkStatus Gc4BindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&gc4_device_spec, m, w, g); }

#define GC4_708B_V(tp) { (tp), SPARK_GIGACHAT4_708B_HIDDEN, SPARK_GIGACHAT4_708B_LAYERS, \
	SPARK_GIGACHAT4_708B_FULL_LAYERS, \
	SPARK_GIGACHAT4_708B_GDN_LAYERS, SPARK_GIGACHAT4_708B_DENSE_LAYERS, SPARK_GIGACHAT4_708B_DENSE_INTER, \
		SPARK_GIGACHAT4_708B_MOE_INTER, \
	SPARK_GIGACHAT4_708B_EXPERTS, SPARK_GIGACHAT4_708B_HEADS, SPARK_GIGACHAT4_708B_GDN_K_HEADS, \
		SPARK_GIGACHAT4_708B_GDN_V_HEADS, \
	2.160246899469287f, 3.7416573867739413f }
#define GC4_37B_V(tp) { (tp), SPARK_GIGACHAT4_37B_HIDDEN, SPARK_GIGACHAT4_37B_LAYERS, \
	SPARK_GIGACHAT4_37B_FULL_LAYERS, \
	SPARK_GIGACHAT4_37B_GDN_LAYERS, SPARK_GIGACHAT4_37B_DENSE_LAYERS, SPARK_GIGACHAT4_37B_DENSE_INTER, \
		SPARK_GIGACHAT4_37B_MOE_INTER, \
	SPARK_GIGACHAT4_37B_EXPERTS, SPARK_GIGACHAT4_37B_HEADS, SPARK_GIGACHAT4_37B_GDN_K_HEADS, \
		SPARK_GIGACHAT4_37B_GDN_V_HEADS, \
	1.2909944487358056f, 2.23606797749979f }

static const Gc4DeviceVariant gc4_708b_variants[4] = { GC4_708B_V(1u), GC4_708B_V(2u), GC4_708B_V(4u),
	GC4_708B_V(8u)  };
static const Gc4DeviceVariant gc4_37b_variants[4] = { GC4_37B_V(1u), GC4_37B_V(2u), GC4_37B_V(4u),
	GC4_37B_V(8u)  };

SPARK_DEVICE_STAGE_DEFINE_TP4(SparkGigaChat4_708bDeviceStageModelAt, Gc4, gc4_708b, GC4_TAG, "gigachat4-708b-a41b",
	&gc4_device_spec, gc4_708b_variants, SparkDeviceStageClose, Gc4Step, Gc4Keep, Gc4BindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkGigaChat4_37bDeviceStageModelAt, Gc4, gc4_37b, GC4_TAG, "gigachat4-37b-a4b",
	&gc4_device_spec, gc4_37b_variants, SparkDeviceStageClose, Gc4Step, Gc4Keep, Gc4BindDevice)
