#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "sparkpipe/spark_inkling2_device_stage.h"

#define INK2_ALIGN 128u
#define INK2_MAX_LAYERS 64u
#define INK2_VOCAB 201024u
#define INK2_HEAD_DIM 128u
#define INK2_WINDOW 1024u
#define INK2_BLOCK 6u

typedef struct Ink2Variant
{
	const char *tag;
	uint32_t tp_degree, hidden, layers, heads, kv_heads, experts, top_k, inter, loop_passes;
} Ink2Variant;

typedef struct Ink2Layer
{
	SparkTensor attn_norm, q_in_norm, k_in_norm, v_in_norm, mlp_norm;
	SparkTensor q_proj, k_proj, v_proj, gate_attn, o_proj, router_w, router_b;
	SparkDeviceExpertMatrix w1, w3, w2;
	uint32_t is_full;
} Ink2Layer;

typedef struct Ink2State
{
	SparkDeviceStageBase base;
	const Ink2Variant *v;
	uint32_t local_heads, local_kv, local_experts;
	uint64_t mxfp8_mask;
	SparkDeviceAttentionShape sliding, full;
	SparkDeviceAttentionRope rope;
	SparkTensor embed_norm, q_normed, k_normed, v_normed, partial, q_buf, k_buf, v_buf, g_buf, attn_out, records,
		router_logits;
	Ink2Layer layers[INK2_MAX_LAYERS];
	SparkDeviceExpertsScratch experts;
} Ink2State;

static void Ink2PreInit(void *raw, const void *variant) { ((Ink2State *)raw)->v = (const Ink2Variant *)variant; }

static void Ink2Shapes(void *raw)
{
	Ink2State *s = (Ink2State *)raw;
	const Ink2Variant *v = s->v;
	const uint32_t tp = v->tp_degree;
	s->local_heads = v->heads / tp;
	s->local_kv = tp >= v->kv_heads ? 1u : (v->kv_heads / tp);
	s->local_experts = v->experts / tp;
	s->base.shape = (SparkDeviceStageShape){ .tag = v->tag, .hidden = v->hidden, .vocab = INK2_VOCAB,
		.layers = v->layers,
		.kv_layers = v->layers, .kv_heads = s->local_kv, .kv_head_dimension = INK2_HEAD_DIM,
			.pack_alignment = INK2_ALIGN,
		.epsilon = 1.0e-6f, .projection = SPARK_PROJECTION_GEMV };
	s->sliding = (SparkDeviceAttentionShape){ .heads = s->local_heads, .kv_heads = s->local_kv,
		.head_dimension = INK2_HEAD_DIM,
		.rope_dimension = 0u, .rope_theta = 10000.0, .epsilon = 1.0e-6f, .scale = 1.0f / sqrtf((float)INK2_HEAD_DIM),
		.qk_plain = 1u, .window = INK2_WINDOW };
	s->full = s->sliding;
	s->full.window = 0u;
}

static uint32_t Ink2RecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const Ink2State *s = (const Ink2State *)raw;
	pools[0] = (SparkDeviceStageRecurrentPlan){ s->v->layers, (uint64_t)s->v->hidden * 4u * sizeof(float) };
	return 1u;
}

static SparkStatus Ink2Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Ink2State *state = (Ink2State *)raw;
	const Ink2Variant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", v->hidden }, { "layers", v->layers }, { "vocab",
		INK2_VOCAB },
		{ "heads", v->heads }, { "kv_heads", v->kv_heads }, { "experts", v->experts }, { "top_k", v->top_k },
			{ "intermediate", v->inter } };
	uint32_t lo = 0u, hi = 0u;
	SparkStatus st = SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
	(void)SparkNamedPackConfigU32(&s->pack, "mxfp8_layer_mask", &lo);
	(void)SparkNamedPackConfigU32(&s->pack, "mxfp8_layer_mask_hi", &hi);
	state->mxfp8_mask = ((uint64_t)hi << 32u) | (uint64_t)lo;
	return st;
}

static uint32_t Ink2ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Ink2State *state = (Ink2State *)raw;
	const Ink2Variant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, qw = (uint64_t)state->local_heads * INK2_HEAD_DIM,
		kvw = (uint64_t)state->local_kv * INK2_HEAD_DIM;
	const SparkDeviceStageSlice plan[] = {
		{ rows * v->hidden * 2u, &state->q_normed }, { rows * v->hidden * 2u, &state->k_normed }, { rows * v->hidden * 2u,
			&state->v_normed },
		{ rows * v->hidden * 2u, &state->partial }, { rows * qw * 2u, &state->q_buf }, { rows * kvw * 2u,
			&state->k_buf },
		{ rows * kvw * 2u, &state->v_buf }, { rows * qw * 2u, &state->g_buf }, { rows * qw * 2u, &state->attn_out },
		{ SparkOpsAttentionScratchBytes(s->max_rows, state->local_heads, INK2_HEAD_DIM, s->max_positions),
			&state->records },
		{ rows * v->experts * sizeof(float), &state->router_logits }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, rows * v->top_k, v->inter, v->hidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus Ink2AfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	Ink2State *s = (Ink2State *)raw;
	(void)request;
	SparkDeviceAttentionRopePrepare(&s->sliding, &s->rope);
	return SPARK_STATUS_OK;
}

typedef struct Ink2ExpertSpec
{
	const char *name;
	uint64_t rows;
	uint64_t cols;
	SparkDeviceExpertMatrix *m;
} Ink2ExpertSpec;

static SparkStatus Ink2BindExpert(Ink2State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	Ink2ExpertSpec spec)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceExpertMatrix *m = spec.m;
	const uint32_t le = state->local_experts, top_k = state->v->top_k;
	char sc_name[64];
	snprintf(sc_name, sizeof(sc_name), "%s_scale", spec.name);
	if ( ((state->mxfp8_mask >> i) & 1ull) != 0ull )
	{
		SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, spec.name, "u8",
			(uint64_t)le * spec.rows * spec.cols, &m->values);
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, sc_name, "u8",
			(uint64_t)le * spec.rows * (spec.cols / SPARK_MXFP8_GROUP), &m->scale));
		m->codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
		m->scale_group = SPARK_MXFP8_GROUP;
		if ( st == SPARK_STATUS_OK )
			SparkDeviceStageNoteRouted(s, m->values.bytes + m->scale.bytes, le, top_k);
		return st;
	}
	SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, spec.name, "u8",
		(uint64_t)le * spec.rows * (spec.cols / 2u), &m->values);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, sc_name, "u8",
		(uint64_t)le * (sizeof(float) + spec.rows * (spec.cols / 16u)), &m->scale));
	if ( st == SPARK_STATUS_OK )
	{
		m->codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
		m->scale_group = 16u;
		m->global = SparkTensorSlice(m->scale, 0u, (uint64_t)le * sizeof(float));
		m->scale = SparkTensorSlice(m->scale, (uint64_t)le * sizeof(float), (uint64_t)le * spec.rows * (spec.cols / 16u));
		SparkDeviceStageNoteRouted(s, m->values.bytes + m->scale.bytes + m->global.bytes, le, top_k);
	}
	return st;
}

static SparkStatus Ink2BindAttnNorms(SparkDeviceStage *s, const SparkStageRunnerDeviceWeights *w,
	uint32_t i, uint64_t hb, Ink2Layer *l)
{
	SparkStatus st = SPARK_STATUS_OK;
	l->is_full = ((i % INK2_BLOCK) == INK2_BLOCK - 1u) ? 1u : 0u;
	if ( l->is_full == 0u )
		return SparkDeviceStageLayerTensor(s, w, i, "attn_norm", "f32", hb, &l->attn_norm);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "q_input_norm", "f32", hb, &l->q_in_norm));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "k_input_norm", "f32", hb, &l->k_in_norm));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "v_input_norm", "f32", hb, &l->v_in_norm));
	return st;
}

static SparkStatus Ink2BindLayer(Ink2State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	const Ink2Variant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	Ink2Layer *l = &state->layers[i];
	const uint64_t hb = (uint64_t)v->hidden * sizeof(float);
	const uint64_t qw = (uint64_t)state->local_heads * INK2_HEAD_DIM, kvw = (uint64_t)state->local_kv * INK2_HEAD_DIM;
	SparkStatus st = Ink2BindAttnNorms(s, w, i, hb, l);
	const SdsTensorSpec ts[] = {
		{ "mlp_norm", "f32", hb, &l->mlp_norm },
		{ "attn.q_proj", "bf16", qw * v->hidden * 2u, &l->q_proj },
		{ "attn.k_proj", "bf16", kvw * v->hidden * 2u, &l->k_proj },
		{ "attn.v_proj", "bf16", kvw * v->hidden * 2u, &l->v_proj },
		{ "attn.gate_attn", "bf16", qw * v->hidden * 2u, &l->gate_attn },
		{ "attn.o_proj", "bf16", v->hidden * qw * 2u, &l->o_proj },
		{ "mlp.gate.weight", "bf16", (uint64_t)v->experts * v->hidden * 2u, &l->router_w },
		{ "mlp.gate.bias", "f32", (uint64_t)v->experts * sizeof(float), &l->router_b }
	};
	SPARK_TRY(st, SdsBindLayerTensors(s, w, i, ts, 8u));
	SPARK_TRY(st, Ink2BindExpert(state, w, i, (Ink2ExpertSpec){ "mlp.w1", v->inter, v->hidden, &l->w1 }));
	SPARK_TRY(st, Ink2BindExpert(state, w, i, (Ink2ExpertSpec){ "mlp.w3", v->inter, v->hidden, &l->w3 }));
	SPARK_TRY(st, Ink2BindExpert(state, w, i, (Ink2ExpertSpec){ "mlp.w2", v->hidden, v->inter, &l->w2 }));
	return st;
}

static SparkStatus Ink2BindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	Ink2State *state = (Ink2State *)raw;
	const Ink2Variant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus st = SparkDeviceStageTensor(s, w, "embed_norm", "f32",
		(uint64_t)v->hidden * sizeof(float), &state->embed_norm);
	for ( uint32_t i = 0u; i < v->layers && st == SPARK_STATUS_OK; i++ )
		st = Ink2BindLayer(state, w, i);
	return st;
}

static SparkStatus Ink2AttnProj(Ink2State *state, const SparkDeviceFrame *frame, const Ink2Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const Ink2Variant *v = state->v;
	const uint32_t rows = frame->t.rows, qw = state->local_heads * INK2_HEAD_DIM;
	const uint32_t kvw = state->local_kv * INK2_HEAD_DIM;
	SparkStatus st = SPARK_STATUS_OK;
	if ( l->is_full != 0u )
	{
		st = SparkDeviceStageRmsNorm(s, frame, l->q_in_norm, state->q_normed);
		SPARK_TRY(st, SparkDeviceStageRmsNorm(s, frame, l->k_in_norm, state->k_normed));
		SPARK_TRY(st, SparkDeviceStageRmsNorm(s, frame, l->v_in_norm, state->v_normed));
	}
	else
	{
		st = SparkDeviceStageRmsNorm(s, frame, l->attn_norm, state->q_normed);
		state->k_normed = state->v_normed = state->q_normed;
	}
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->q_normed, v->hidden, l->q_proj, state->q_buf, qw, rows,
		v->hidden, qw));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->k_normed, v->hidden, l->k_proj, state->k_buf, kvw, rows,
		v->hidden, kvw));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->v_normed, v->hidden, l->v_proj, state->v_buf, kvw, rows,
		v->hidden, kvw));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->q_normed, v->hidden, l->gate_attn, state->g_buf, qw, rows,
		v->hidden, qw));
	return st;
}

static SparkStatus Ink2Attn(Ink2State *state, const SparkDeviceFrame *frame, const Ink2Layer *l, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const Ink2Variant *v = state->v;
	const uint32_t rows = frame->t.rows, qw = state->local_heads * INK2_HEAD_DIM;
	const uint32_t kvw = state->local_kv * INK2_HEAD_DIM;
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame->t, i);
	const SparkKvParams kvp = SdsMakePagedKvParams(rows, state->local_kv, INK2_HEAD_DIM, kvw, &paged);
	const SparkAttentionParams ap = {
		.rows = rows, .heads = state->local_heads, .kv_heads = state->local_kv, .head_dimension = INK2_HEAD_DIM,
		.page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages,
		.query_stride = qw, .output_stride = qw, .gate_stride = qw, .scale = 1.0f / sqrtf((float)INK2_HEAD_DIM),
		.output_gate = SPARK_ATTENTION_GATE_SIGMOID_BF16, .row_exact = s->step_exact,
		.window = l->is_full != 0u ? 0u : INK2_WINDOW
	};
	SparkStatus st = Ink2AttnProj(state, frame, l);
	paged.kv_heads = state->local_kv;
	SPARK_TRY(st, SparkOpsKvStore(s->ops, frame->queue, &paged, state->k_buf, state->v_buf, &kvp));
	SPARK_TRY(st, SparkOpsAttention(s->ops, frame->queue, &paged, state->q_buf, state->g_buf, 0, state->records,
		state->attn_out, &ap, frame->t.host_positions, frame->t.host_sequence_of_row));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->attn_out, qw, l->o_proj, state->partial, v->hidden, rows,
		qw, v->hidden));
	return st;
}

static SparkStatus Ink2Moe(Ink2State *state, const SparkDeviceFrame *frame, const Ink2Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const Ink2Variant *v = state->v;
	SparkRouteParams route;
	const SdsSigmoidMoeReq req = {
		s, frame->queue, state->q_normed, l->router_w, l->router_b,
		state->router_logits, &state->experts, &l->w1, &l->w3, &l->w2,
		frame->t.rows, v->hidden, v->experts, state->local_experts,
		v->top_k, v->inter, v->tp_degree, 0u
	};
	SparkStatus st = SdsSigmoidMoeRoute(&req, &route);
	SPARK_TRY(st, SparkOpsRouteCombineWeighted(s->ops, frame->queue, state->experts.out, state->experts.weights,
		state->partial, &route));
	return st;
}

static SparkStatus Ink2Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Ink2State *state = (Ink2State *)model;
	const Ink2Variant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	SPARK_TRY(st, SparkDeviceStageRmsNorm(s, &frame, state->embed_norm, frame.t.hidden));
	for ( uint32_t i = 0u; i < v->layers && st == SPARK_STATUS_OK; i++ )
	{
		const Ink2Layer *l = &state->layers[i];
		st = Ink2Attn(state, &frame, l, i);
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRmsNorm(s, &frame, state->partial, l->mlp_norm, state->q_normed));
		SPARK_TRY(st, Ink2Moe(state, &frame, l));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	return st;
}

static const SparkDeviceAttentionShape *Ink2KeepShape(const void *raw, uint32_t i)
{ const Ink2State *s = (const Ink2State *)raw;
	return s->layers[i].is_full != 0u ? &s->full : &s->sliding;
}
static SparkStatus Ink2KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{ Ink2State *s = (Ink2State *)model;
	return SparkDeviceStageKeepAttentionKv(&s->base.stage, queue, step, kept, s->v->layers, Ink2KeepShape, s);
}

static const SparkDeviceStageSpec ink2_device_spec = { sizeof(Ink2State), 1u, Ink2PreInit, Ink2Shapes,
	Ink2Configure,
	Ink2RecurrentPools, Ink2ScratchSlices, Ink2AfterReserve, Ink2BindWeights, 0, 0 };
static SparkStatus Ink2BindDevice(void *m, const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&ink2_device_spec, m, w, g); }

#define INK2_SMALL_V(tp) { "sparkpipe_inkling2_small_device", (tp), 4608u, 48u, 48u, 8u, 384u, 8u, 2304u, 1u }
#define INK2_MINI_V(tp) { "sparkpipe_inkling2_mini_device", (tp), 2304u, 24u, 24u, 8u, 128u, 8u, 1152u, 2u }

static const Ink2Variant ink2_small_variants[4] = { INK2_SMALL_V(1u), INK2_SMALL_V(2u), INK2_SMALL_V(4u),
	INK2_SMALL_V(8u) };
static const Ink2Variant ink2_mini_variants[4] = { INK2_MINI_V(1u), INK2_MINI_V(2u), INK2_MINI_V(4u),
	INK2_MINI_V(8u) };

SPARK_DEVICE_STAGE_DEFINE_TP4(SparkInkling2SmallDeviceStageModelAt, Ink2, inkling2_small,
	"sparkpipe_inkling2_small_device", "inkling-2-small",
	&ink2_device_spec, ink2_small_variants, SparkDeviceStageClose, Ink2Step, Ink2KeepRows, Ink2BindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkInkling2MiniDeviceStageModelAt, Ink2, inkling2_mini,
	"sparkpipe_inkling2_mini_device", "inkling-2-mini",
	&ink2_device_spec, ink2_mini_variants, SparkDeviceStageClose, Ink2Step, Ink2KeepRows, Ink2BindDevice)
