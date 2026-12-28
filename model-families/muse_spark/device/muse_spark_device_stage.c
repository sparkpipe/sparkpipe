#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "sparkpipe/spark_muse_spark_device_stage.h"

#define MS_ALIGN 128u
#define MS_LAYERS 62u

static const uint32_t kHidden = 8192u, kVocab = 202048u, kHeads = 128u, kKvHeads = 16u, kHeadDim = 64u,
	kWindow = 2048u;
static const uint32_t kMoeHidden = 4096u, kMoeInter = 4096u, kExperts = 256u, kTopK = 8u;
static const float kEps = 1.0e-5f, kPostEps = 1.0e-8f, kRopeTheta = 500000.0f, kAttnScale = 0.6841258107984375f;
static const float kSoftcap = 20.0f, kLogitScale = 0.17677669529663687f;

static bool MuseSparkFull(uint32_t i) { return (i % 4u) == 1u; }
static bool MuseSparkBf16Exp(uint32_t i) { return i == 0u || i == MS_LAYERS - 1u; }

typedef struct MuseSparkDeviceLayer
{
	SparkTensor input_norm, pre_ffn_norm, pre_expert_norm, post_expert_norm, post_ffn_norm, attn_res_ab, ffn_res_ab;
	SparkTensor qkv_gate, o_proj, router_w, router_bias, pre_exp_proj, post_exp_proj;
	SparkDeviceExpertMatrix w1, w3, w2;
} MuseSparkDeviceLayer;

typedef struct MuseSparkDeviceState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, local_heads, local_kv, local_experts, pre_cols, post_cols;
	SparkDeviceAttentionShape sliding, full;
	SparkDeviceAttentionRope sliding_rope, full_rope;
	MuseSparkDeviceLayer layers[MS_LAYERS];
	SparkTensor head_norm, stream_f32, normed, partial, qkvg, query, key, value, attn_out, records;
	SparkTensor pre_local, pre_lanes, moe_in, moe_acc, post_local, post_lanes, router_logits;
	SparkDeviceExpertsScratch experts;
} MuseSparkDeviceState;

static void MuseSparkPreInit(void *raw,
	const void *variant) { ((MuseSparkDeviceState *)raw)->tp_degree = *(const uint32_t *)variant; }

static void MuseSparkShapes(void *raw)
{
	MuseSparkDeviceState *s = (MuseSparkDeviceState *)raw;
	const uint32_t tp = s->tp_degree;
	s->local_heads = kHeads / tp;
	s->local_kv = kKvHeads / tp;
	s->local_experts = kExperts / tp;
	s->pre_cols = kMoeHidden / tp;
	s->post_cols = kHidden / tp;
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_muse_spark_device", .hidden = kHidden, .vocab = kVocab,
		.layers = MS_LAYERS,
		.kv_layers = MS_LAYERS, .kv_heads = s->local_kv, .kv_head_dimension = kHeadDim, .pack_alignment = MS_ALIGN,
			.epsilon = kEps,
		.post_epsilon = kPostEps, .logit_softcap = kSoftcap, .logit_scale = kLogitScale,
		.projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u };
	s->sliding = (SparkDeviceAttentionShape){ .heads = s->local_heads, .kv_heads = s->local_kv,
		.head_dimension = kHeadDim,
		.rope_dimension = kHeadDim, .rope_theta = kRopeTheta, .epsilon = kEps, .scale = kAttnScale, .qk_weightless = 1u,
			.window = kWindow };
	s->full = s->sliding;
	s->full.rope_dimension = 0u;
	s->full.window = 0u;
}

static SparkStatus MuseSparkConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	MuseSparkDeviceState *state = (MuseSparkDeviceState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", MS_LAYERS }, { "vocab", kVocab },
		{ "heads", kHeads }, { "kv_heads", kKvHeads }, { "head_dim", kHeadDim }, { "sliding_window", kWindow },
		{ "moe_hidden", kMoeHidden }, { "moe_inter", kMoeInter }, { "experts", kExperts }, { "top_k", kTopK } };
	return SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static uint32_t MuseSparkScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	MuseSparkDeviceState *state = (MuseSparkDeviceState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, qw = (uint64_t)state->local_heads * kHeadDim,
		kvw = (uint64_t)state->local_kv * kHeadDim;
	const uint64_t qkvgw = 2u * qw + 2u * kvw, routes = rows * kTopK;
	const SparkDeviceStageSlice plan[] = {
		{ rows * kHidden * sizeof(float), &state->stream_f32 },
		{ rows * kHidden * 2u, &state->normed }, { rows * kHidden * 2u, &state->partial }, { rows * qkvgw * 2u,
			&state->qkvg },
		{ rows * qw * 2u, &state->query }, { rows * kvw * 2u, &state->key }, { rows * kvw * 2u, &state->value },
		{ rows * qw * 2u, &state->attn_out }, { SparkOpsAttentionScratchBytes(s->max_rows, state->local_heads, kHeadDim,
			s->max_positions), &state->records },
		{ rows * state->pre_cols * 2u, &state->pre_local }, { (uint64_t)state->tp_degree * rows * state->pre_cols * 2u,
			&state->pre_lanes },
		{ rows * kMoeHidden * 2u, &state->moe_in }, { rows * kMoeHidden * 2u, &state->moe_acc },
		{ rows * state->post_cols * 2u, &state->post_local }, { (uint64_t)state->tp_degree * rows * state->post_cols * 2u,
			&state->post_lanes },
		{ rows * kExperts * sizeof(float), &state->router_logits }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, kMoeHidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus MuseSparkAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	MuseSparkDeviceState *s = (MuseSparkDeviceState *)raw;
	(void)request;
	SparkDeviceAttentionRopePrepare(&s->sliding, &s->sliding_rope);
	SparkDeviceAttentionRopePrepare(&s->full, &s->full_rope);
	return SPARK_STATUS_OK;
}

typedef struct MuseExpertSpec
{
	const char *name;
	uint64_t rows;
	uint64_t cols;
	SparkDeviceExpertMatrix *m;
} MuseExpertSpec;

static SparkStatus MuseSparkBindExpert(MuseSparkDeviceState *state, const SparkStageRunnerDeviceWeights *w,
	uint32_t i, MuseExpertSpec spec)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceExpertMatrix *m = spec.m;
	const uint32_t le = state->local_experts;
	if ( MuseSparkBf16Exp(i) )
	{
		SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, spec.name, "bf16",
			(uint64_t)le * spec.rows * spec.cols * 2u, &m->values);
		m->codec = SPARK_WEIGHT_CODEC_BF16;
		m->scale = (SparkTensor){ 0 };
		m->scale_group = 0u;
		if ( st == SPARK_STATUS_OK )
			SparkDeviceStageNoteRouted(s, m->values.bytes, le, kTopK);
		return st;
	}
	const SdsNvfp4Req req = { s, w, i, spec.name, "u8", "u8", spec.rows, spec.cols, le, kTopK };
	char sc_name[64];
	snprintf(sc_name, sizeof(sc_name), "%s_scale", req.name);
	SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, req.name, "u8",
		(uint64_t)le * req.rows * (req.cols / 2u), &m->values);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, sc_name, "u8",
		(uint64_t)le * (sizeof(float) + req.rows * (req.cols / 16u)), &m->scale));
	if ( st == SPARK_STATUS_OK )
	{
		m->codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
		m->scale_group = 16u;
		m->global = SparkTensorSlice(m->scale, 0u, (uint64_t)le * sizeof(float));
		m->scale = SparkTensorSlice(m->scale, (uint64_t)le * sizeof(float), (uint64_t)le * req.rows * (req.cols / 16u));
		SparkDeviceStageNoteRouted(s, m->values.bytes + m->scale.bytes + m->global.bytes, le, kTopK);
	}
	return st;
}

static SparkStatus MuseSparkBindLayer(MuseSparkDeviceState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	MuseSparkDeviceLayer *l = &state->layers[i];
	const uint64_t hb = (uint64_t)kHidden * sizeof(float), mb = (uint64_t)kMoeHidden * sizeof(float);
	const uint64_t qw = (uint64_t)state->local_heads * kHeadDim, kvw = (uint64_t)state->local_kv * kHeadDim;
	const SdsTensorSpec ts[] = {
		{ "input_layernorm", "f32", hb, &l->input_norm },
		{ "pre_ffn_norm", "f32", hb, &l->pre_ffn_norm },
		{ "pre_expert_norm", "f32", mb, &l->pre_expert_norm },
		{ "post_expert_norm", "f32", mb, &l->post_expert_norm },
		{ "post_ffn_norm", "f32", hb, &l->post_ffn_norm },
		{ "attn_res_ab", "f32", 2u * hb, &l->attn_res_ab },
		{ "ffn_res_ab", "f32", 2u * hb, &l->ffn_res_ab },
		{ "self_attn.qkv_gate_proj", "bf16", (2u * qw + 2u * kvw) * kHidden * 2u, &l->qkv_gate },
		{ "self_attn.o_proj", "bf16", kHidden * qw * 2u, &l->o_proj },
		{ "mlp.router_w", "f32", (uint64_t)kExperts * kHidden * sizeof(float), &l->router_w },
		{ "mlp.router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias },
		{ "mlp.pre_expert_proj", "bf16", (uint64_t)state->pre_cols * kHidden * 2u, &l->pre_exp_proj },
		{ "mlp.post_expert_proj", "bf16", (uint64_t)state->post_cols * kMoeHidden * 2u, &l->post_exp_proj }
	};
	SparkStatus st = SdsBindLayerTensors(s, w, i, ts, 13u);
	SPARK_TRY(st, MuseSparkBindExpert(state, w, i, (MuseExpertSpec){ "mlp.w1", kMoeInter, kMoeHidden, &l->w1 }));
	SPARK_TRY(st, MuseSparkBindExpert(state, w, i, (MuseExpertSpec){ "mlp.w3", kMoeInter, kMoeHidden, &l->w3 }));
	SPARK_TRY(st, MuseSparkBindExpert(state, w, i, (MuseExpertSpec){ "mlp.w2", kMoeHidden, kMoeInter, &l->w2 }));
	return st;
}

static SparkStatus MuseSparkBindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	MuseSparkDeviceState *state = (MuseSparkDeviceState *)raw;
	SparkStatus st = SparkDeviceStageTensor(&state->base.stage, w, "head_norm", "f32",
		(uint64_t)kHidden * sizeof(float), &state->head_norm);
	for ( uint32_t i = 0u; i < MS_LAYERS && st == SPARK_STATUS_OK; i++ )
		st = MuseSparkBindLayer(state, w, i);
	return st;
}

static SparkStatus MuseAttnGate(MuseSparkDeviceState *m, const SparkDeviceFrame *f, uint32_t w, uint32_t g,
	uint64_t o)
{
	SparkDeviceStage *s = &m->base.stage;
	const SparkHeadRopeParams on = { .rows = f->t.rows, .heads = m->local_heads, .head_dimension = kHeadDim,
		.input_stride = w, .input_head_stride = kHeadDim, .output_stride = w, .epsilon = kEps };
	const SparkHeadGateParams gp = { .rows = f->t.rows, .heads = m->local_heads, .head_dimension = kHeadDim,
		.gate_stride = g, .gate_head_stride = kHeadDim, .activation = SPARK_HEAD_GATE_SIGMOID_BF16 };
	const SparkTensor gt = SparkTensorSlice(m->qkvg, o, m->qkvg.bytes - o);
	SparkStatus st = SparkOpsHeadRmsNormRope(s->ops, f->queue, m->attn_out, m->attn_out, f->t.positions, m->attn_out,
		&on);
	SPARK_TRY(st, SparkOpsHeadGate(s->ops, f->queue, m->attn_out, gt, &gp));
	return st;
}

static SparkStatus MuseAttnRope(MuseSparkDeviceState *state, const SparkDeviceFrame *frame,
	const MuseSparkDeviceLayer *l, bool full)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, qw = state->local_heads * kHeadDim, kvw = state->local_kv * kHeadDim;
	const uint32_t qkvgw = 2u * qw + 2u * kvw;
	SparkHeadRopeParams qr = (full ? state->full_rope : state->sliding_rope).query;
	SparkHeadRopeParams kr = (full ? state->full_rope : state->sliding_rope).key;
	qr.rows = kr.rows = rows;
	qr.input_stride = kr.input_stride = qkvgw;
	kr.input_offset = qw;
	SparkStatus st = SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->qkv_gate, state->qkvg, qkvgw, rows,
		kHidden, qkvgw);
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->qkvg, state->qkvg, frame->t.positions,
		state->query, &qr));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->qkvg, state->qkvg, frame->t.positions,
		state->key, &kr));
	return st;
}

static SparkStatus MuseSparkAttn(MuseSparkDeviceState *state, const SparkDeviceFrame *frame,
	const MuseSparkDeviceLayer *l, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, qw = state->local_heads * kHeadDim, kvw = state->local_kv * kHeadDim;
	const uint32_t qkvgw = 2u * qw + 2u * kvw;
	const bool full = MuseSparkFull(i);
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame->t, i);
	const SparkKvParams kvp = {
		.rows = rows, .kv_heads = state->local_kv, .head_dimension = kHeadDim, .page_slots = paged.page_slots,
		.pages_per_sequence = paged.pages_per_sequence, .key_stride = kvw, .value_stride = qkvgw,
		.pool_pages = paged.pool_pages
	};
	const SparkAttentionParams ap = {
		.rows = rows, .heads = state->local_heads, .kv_heads = state->local_kv, .head_dimension = kHeadDim,
		.page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages,
		.query_stride = qw, .output_stride = qw, .scale = kAttnScale, .row_exact = s->step_exact,
		.window = full ? 0u : kWindow
	};
	SparkStatus st = MuseAttnRope(state, frame, l, full);
	paged.kv_heads = state->local_kv;
	const uint64_t voff = (uint64_t)(qw + kvw) * 2u, goff = (uint64_t)(qw + 2u * kvw) * 2u;
	SPARK_TRY(st, SparkOpsKvStore(s->ops, frame->queue, &paged, state->key,
		SparkTensorSlice(state->qkvg, voff, state->qkvg.bytes - voff), &kvp));
	SPARK_TRY(st, SparkOpsAttention(s->ops, frame->queue, &paged, state->query, state->query,
		0, state->records, state->attn_out, &ap, frame->t.host_positions, frame->t.host_sequence_of_row));
	SPARK_TRY(st, MuseAttnGate(state, frame, qw, qkvgw, goff));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->attn_out, qw, l->o_proj, state->partial, kHidden, rows, qw,
		kHidden));
	SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame->queue, state->partial, rows));
	return st;
}

static SparkStatus MuseMoePost(MuseSparkDeviceState *state, const SparkDeviceFrame *frame,
	const MuseSparkDeviceLayer *l, const SparkRouteParams *route, SparkStatus st)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkAffineNormParams post_n = {
		.rows = rows * kTopK, .dimension = kMoeHidden, .input_stride = kMoeHidden, .output_stride = kMoeHidden,
		.epsilon = kPostEps, .gain_offset = 1.0f, .flags = SPARK_AFFINE_NORM_PRE_SCALE | SPARK_AFFINE_NORM_HAS_WEIGHT
	};
	SPARK_TRY(st, SparkOpsAffineNorm(s->ops, frame->queue, state->experts.out,
		&l->post_expert_norm, 0, state->experts.out, &post_n));
	SPARK_TRY(st, SparkOpsRouteCombineWeighted(s->ops, frame->queue, state->experts.out, state->experts.weights,
		state->moe_acc, route));
	SPARK_TRY(st, SparkDeviceStageAllReduceWidth(s, frame->queue, state->moe_acc, rows, kMoeHidden));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->moe_acc, kMoeHidden, l->post_exp_proj, state->post_local,
		state->post_cols, rows, kMoeHidden, state->post_cols));
	if ( st == SPARK_STATUS_OK && state->tp_degree > 1u )
		return SparkDeviceStageGatherRows(s, frame->queue, state->post_local, state->post_lanes, state->partial,
			rows, state->post_cols);
	if ( st == SPARK_STATUS_OK )
		return SparkDeviceCopy(frame->queue, state->partial.range, state->post_local.range,
			(uint64_t)rows * kHidden * sizeof(uint16_t));
	return st;
}

static SparkStatus MuseSparkMoe(MuseSparkDeviceState *state, const SparkDeviceFrame *frame,
	const MuseSparkDeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = {
		state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU, 0u, 0.0f, 0.0f, kMoeHidden
	};
	const SparkAffineNormParams pre_n = {
		.rows = rows, .dimension = kMoeHidden, .input_stride = kMoeHidden, .output_stride = kMoeHidden,
		.epsilon = kEps, .gain_offset = 1.0f, .flags = SPARK_AFFINE_NORM_HAS_WEIGHT
	};
	SparkRouteParams route;
	SparkTensor pre_src = state->pre_local;
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->router_w, l->router_bias,
		state->router_logits, &state->experts, rows, kHidden, kExperts, state->local_experts, kTopK,
		state->tp_degree, 1.0f, 0u, 0u, 0u, 0u, kMoeHidden, &route);
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->pre_exp_proj, state->pre_local,
		state->pre_cols, rows, kHidden, state->pre_cols));
	if ( st == SPARK_STATUS_OK && state->tp_degree > 1u )
		st = SparkDeviceStageGatherRows(s, frame->queue, state->pre_local, state->pre_lanes, pre_src = state->moe_in,
			rows, state->pre_cols);
	SPARK_TRY(st, SparkOpsAffineNorm(s->ops, frame->queue, pre_src, &l->pre_expert_norm, 0, state->moe_in, &pre_n));
	SPARK_TRY(st, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->w1, &l->w3, &l->w2, &state->experts,
		state->moe_in));
	return MuseMoePost(state, frame, l, &route, st);
}

static SparkAffineNormParams MuseAffineP(uint32_t rows, float eps, float gain, uint32_t flags)
{
	return (SparkAffineNormParams){
		.rows = rows, .dimension = kHidden, .input_stride = kHidden, .output_stride = kHidden,
		.epsilon = eps, .gain_offset = gain, .flags = flags
	};
}

static SparkStatus MuseSparkStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	MuseSparkDeviceState *state = (MuseSparkDeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const uint32_t rows = frame.t.rows;
	const SparkAffineNormParams init_p = MuseAffineP(rows, kEps, 0.0f, SPARK_AFFINE_NORM_OUT_F32);
	const SparkAffineNormParams pre_p = MuseAffineP(rows, kEps, 1.0f,
		SPARK_AFFINE_NORM_INPUT_F32 | SPARK_AFFINE_NORM_HAS_WEIGHT);
	const SparkAffineNormParams att_r = MuseAffineP(rows, kPostEps, 0.0f, SPARK_AFFINE_NORM_MIX_F32);
	const SparkAffineNormParams ffn_r = MuseAffineP(rows, kPostEps, 1.0f,
		SPARK_AFFINE_NORM_PRE_SCALE | SPARK_AFFINE_NORM_HAS_WEIGHT | SPARK_AFFINE_NORM_MIX_F32);
	const SparkAffineNormParams head_p = MuseAffineP(rows, kEps, 0.0f,
		SPARK_AFFINE_NORM_INPUT_F32 | SPARK_AFFINE_NORM_HAS_WEIGHT);
	SPARK_TRY(st, SparkOpsAffineNorm(s->ops, frame.queue, frame.t.hidden, 0, 0, state->stream_f32, &init_p));
	for ( uint32_t i = 0u; i < MS_LAYERS && st == SPARK_STATUS_OK; i++ )
	{
		const MuseSparkDeviceLayer *l = &state->layers[i];
		st = SparkOpsAffineNorm(s->ops, frame.queue, state->stream_f32, &l->input_norm, 0, state->normed, &pre_p);
		SPARK_TRY(st, MuseSparkAttn(state, &frame, l, i));
		SPARK_TRY(st, SparkOpsAffineNorm(s->ops, frame.queue, state->partial, 0, &l->attn_res_ab,
			state->stream_f32, &att_r));
		SPARK_TRY(st, SparkOpsAffineNorm(s->ops, frame.queue, state->stream_f32, &l->pre_ffn_norm, 0,
			state->normed, &pre_p));
		SPARK_TRY(st, MuseSparkMoe(state, &frame, l));
		SPARK_TRY(st, SparkOpsAffineNorm(s->ops, frame.queue, state->partial, &l->post_ffn_norm, &l->ffn_res_ab,
			state->stream_f32, &ffn_r));
		SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(st, SparkOpsAffineNorm(s->ops, frame.queue, state->stream_f32, &state->head_norm, 0,
		frame.t.hidden, &head_p));
	return st;
}

static const SparkDeviceAttentionShape *MuseSparkKeepShape(const void *raw, uint32_t i)
{ const MuseSparkDeviceState *s = (const MuseSparkDeviceState *)raw;
	return MuseSparkFull(i) ? &s->full : &s->sliding;
}
static SparkStatus MuseSparkKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{ MuseSparkDeviceState *s = (MuseSparkDeviceState *)model;
	return SparkDeviceStageKeepAttentionKv(&s->base.stage, queue, step, kept, MS_LAYERS, MuseSparkKeepShape, s);
}

static const SparkDeviceStageSpec muse_spark_device_spec = { sizeof(MuseSparkDeviceState), 1u, MuseSparkPreInit,
	MuseSparkShapes,
	MuseSparkConfigure, 0, MuseSparkScratchSlices, MuseSparkAfterReserve, MuseSparkBindWeights, 0, 0 };
static SparkStatus MuseSparkBindDevice(void *m, const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&muse_spark_device_spec, m, w, g); }

static const uint32_t muse_spark_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkMuseSparkDeviceStageModelAt, MuseSpark, muse_spark,
	"sparkpipe_muse_spark_device", "muse-spark",
	&muse_spark_device_spec, muse_spark_tp_degrees, SparkDeviceStageClose, MuseSparkStep, MuseSparkKeepRows,
		MuseSparkBindDevice)
