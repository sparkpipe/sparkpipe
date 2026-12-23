#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_step5_device_stage.h"

#define S5_ALIGN 128u
#define S5_LAYERS 92u
#define S5_CSA_LAYERS 23u
#define S5_FP8_BLOCK 128u
static const uint32_t kHidden = 4096u, kVocab = 128896u, kHeads = 64u, kKvHeads = 4u, kHeadDim = 192u, kWindow = 512u;
static const uint32_t kDenseInter = 13824u, kExperts = 352u, kTopK = 8u, kMoeInter = 1536u, kProxyDim = 256u;
static const float kEps = 1.0e-5f, kSwigluLimit = 7.0f, kRouteScale = 3.0f, kQkScale = 0.07216878364870323f;
static bool Step5IsCsa(uint32_t i) { return (i % 4u) == 3u; }
static bool Step5IsDense(uint32_t i) { return i < 3u || i == 91u; }
static bool Step5IsFp8Moe(uint32_t i) { return i >= 3u && i <= 87u; }
typedef struct Step5Bind {
	const char *name, *kind;
	uint64_t bytes;
	SparkTensor *out;
} Step5Bind;
typedef struct Step5DeviceLayer {
	SparkTensor attn_norm, mlp_norm, q_norm, k_norm, q_proj, k_proj, v_proj, g_proj, o_proj;
	SparkTensor ssmax_s, idx_q, idx_q_norm, idx_k, idx_k_nw, idx_k_nb, idx_z, idx_w;
	SparkTensor dense_gate, dense_up, dense_down, moe_gate, moe_bias, share_gate, share_up, share_down;
	SparkDeviceExpertMatrix w1, w3, w2;
} Step5DeviceLayer;
typedef struct Step5DeviceState {
	SparkDeviceStageBase base;
	uint32_t tp_degree, local_heads, local_kv, local_idx_heads, dense_rows, share_rows, local_experts;
	SparkDeviceAttentionShape sliding, csa;
	SparkDeviceAttentionRope sliding_rope, csa_rope;
	Step5DeviceLayer layers[S5_LAYERS];
	SparkTensor head_norm, stream_f32, normed, partial, shared_out, q_buf, k_buf, v_buf, g_buf, attn_out, records;
	SparkTensor gate_buf, act_buf, router_logits;
	SparkDeviceExpertsScratch experts;
} Step5DeviceState;
static void Step5PreInit(void *raw, const void *variant) { ((Step5DeviceState *)raw)->tp_degree = *(const uint32_t *)variant; }
static void Step5Shapes(void *raw) {
	Step5DeviceState *s = (Step5DeviceState *)raw;
	const uint32_t tp = s->tp_degree;
	s->local_heads = kHeads / tp;
	s->local_kv = tp <= 4u ? (kKvHeads / tp) : 1u;
	s->local_idx_heads = s->local_kv * 4u;
	s->dense_rows = kDenseInter / tp;
	s->share_rows = kMoeInter / tp;
	s->local_experts = kExperts / tp;
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_step5_device", .hidden = kHidden, .vocab = kVocab, .layers = S5_LAYERS,
		.kv_layers = S5_LAYERS, .kv_heads = s->local_kv, .kv_head_dimension = kHeadDim, .pack_alignment = S5_ALIGN, .epsilon = kEps,
		.projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u };
	s->sliding = (SparkDeviceAttentionShape){ .heads = s->local_heads, .kv_heads = s->local_kv, .head_dimension = kHeadDim,
		.rope_dimension = 192u, .rope_theta = 10000.0, .epsilon = kEps, .scale = kQkScale, .window = kWindow, .head_gate = 1u };
	s->csa = s->sliding;
	s->csa.rope_dimension = 64u;
	s->csa.rope_theta = 10000000.0;
	s->csa.window = 0u;
}
static uint32_t Step5RecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools) {
	(void)raw;
	pools[0] = (SparkDeviceStageRecurrentPlan){ S5_CSA_LAYERS, 16u * 2u * kProxyDim * sizeof(uint16_t) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ S5_CSA_LAYERS, 4096u * kProxyDim };
	return 2u;
}
static SparkStatus Step5Configure(void *raw, const SparkStageRunnerModelOpen *request) {
	Step5DeviceState *state = (Step5DeviceState *)raw;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", S5_LAYERS }, { "vocab", kVocab },
		{ "experts", kExperts }, { "top_k", kTopK }, { "intermediate", kDenseInter }, { "moe_intermediate", kMoeInter } };
	return SparkDeviceStageExpectConfig(&state->base.stage, cfg, sizeof(cfg) / sizeof(cfg[0]));
}
static uint32_t Step5ScratchSlices(void *raw, SparkDeviceStageSlice *slices) {
	Step5DeviceState *state = (Step5DeviceState *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, qw = (uint64_t)state->local_heads * kHeadDim, kvw = (uint64_t)state->local_kv * kHeadDim;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->share_rows), routes = rows * kTopK;
	const SparkDeviceStageSlice plan[] = {
		{ rows * kHidden * 4u, &state->stream_f32 }, { rows * kHidden * 2u, &state->normed },
		{ rows * kHidden * 2u, &state->partial }, { rows * kHidden * 2u, &state->shared_out },
		{ rows * qw * 2u, &state->q_buf }, { rows * kvw * 2u, &state->k_buf }, { rows * kvw * 2u, &state->v_buf },
		{ rows * state->local_heads * 2u, &state->g_buf }, { rows * qw * 2u, &state->attn_out },
		{ SparkOpsAttentionScratchBytes(s->max_rows, state->local_heads, kHeadDim, s->max_positions), &state->records },
		{ rows * 2u * ffn * 2u, &state->gate_buf }, { rows * ffn * 2u, &state->act_buf },
		{ rows * kExperts * 4u, &state->router_logits } };
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, kHidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}
static SparkStatus Step5AfterReserve(void *raw, const SparkStageRunnerModelOpen *request) {
	Step5DeviceState *s = (Step5DeviceState *)raw;
	(void)request;
	SparkDeviceAttentionRopePrepare(&s->sliding, &s->sliding_rope);
	SparkDeviceAttentionRopePrepare(&s->csa, &s->csa_rope);
	return SPARK_STATUS_OK;
}

static SparkStatus Step5BindExpert(Step5DeviceState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	const char *name, uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *m) {
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t le = state->local_experts;
	if ( Step5IsFp8Moe(i) )
		return SparkDeviceStageBindExpertMatrix(s, w, i, name, "fp8_e4m3", ".", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3, 0u,
			le, kTopK, (uint64_t)le * rows * cols, (uint64_t)le * rows * (cols / S5_FP8_BLOCK) * 4u, m);
	SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, name, "bf16", (uint64_t)le * rows * cols * 2u, &m->values);
	*m = (SparkDeviceExpertMatrix){ .values = m->values, .codec = SPARK_WEIGHT_CODEC_BF16 };
	if ( st == SPARK_STATUS_OK ) SparkDeviceStageNoteRouted(s, m->values.bytes, le, kTopK);
	return st;
}

static SparkStatus Step5BindList(SparkDeviceStage *s, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	const Step5Bind *b, uint32_t n) {
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t k = 0u; k < n && st == SPARK_STATUS_OK; k++ )
		st = SparkDeviceStageLayerTensor(s, w, i, b[k].name, b[k].kind, b[k].bytes, b[k].out);
	return st;
}

static SparkStatus Step5BindLayer(Step5DeviceState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i) {
	SparkDeviceStage *s = &state->base.stage;
	Step5DeviceLayer *l = &state->layers[i];
	const uint64_t qw = (uint64_t)state->local_heads * kHeadDim, kvw = (uint64_t)state->local_kv * kHeadDim;
	const uint64_t dr = state->dense_rows, sr = state->share_rows, ih = state->local_idx_heads;
	const Step5Bind base[] = {
		{ "attn_norm", "f32", (uint64_t)kHidden * 4u, &l->attn_norm }, { "mlp_norm", "f32", (uint64_t)kHidden * 4u, &l->mlp_norm },
		{ "attn.q_proj", "bf16", qw * kHidden * 2u, &l->q_proj }, { "attn.k_proj", "bf16", kvw * kHidden * 2u, &l->k_proj },
		{ "attn.v_proj", "bf16", kvw * kHidden * 2u, &l->v_proj }, { "attn.o_proj", "bf16", kHidden * qw * 2u, &l->o_proj },
		{ "attn.g_proj", "bf16", (uint64_t)state->local_heads * kHidden * 2u, &l->g_proj },
		{ "attn.q_norm", "f32", (uint64_t)kHeadDim * 4u, &l->q_norm }, { "attn.k_norm", "f32", (uint64_t)kHeadDim * 4u, &l->k_norm } };
	SparkStatus st = Step5BindList(s, w, i, base, 9u);
	if ( st == SPARK_STATUS_OK && Step5IsCsa(i) ) {
		const Step5Bind csa[] = {
			{ "attn.ssmax_s", "f32", (uint64_t)state->local_heads * 4u, &l->ssmax_s },
			{ "attn.indexer_q", "bf16", ih * kProxyDim * kHidden * 2u, &l->idx_q },
			{ "attn.indexer_q_norm", "f32", (uint64_t)kProxyDim * 4u, &l->idx_q_norm },
			{ "attn.indexer_k", "bf16", (uint64_t)kProxyDim * kHidden * 2u, &l->idx_k },
			{ "attn.indexer_k_norm_w", "f32", (uint64_t)kProxyDim * 4u, &l->idx_k_nw },
			{ "attn.indexer_k_norm_b", "f32", (uint64_t)kProxyDim * 4u, &l->idx_k_nb },
			{ "attn.indexer_z", "bf16", (uint64_t)kProxyDim * kHidden * 2u, &l->idx_z },
			{ "attn.indexer_w", "bf16", ih * kHidden * 2u, &l->idx_w } };
		st = Step5BindList(s, w, i, csa, 8u);
	}
	if ( st == SPARK_STATUS_OK && Step5IsDense(i) ) {
		const Step5Bind mlp[] = { { "mlp.gate_proj", "bf16", dr * kHidden * 2u, &l->dense_gate },
			{ "mlp.up_proj", "bf16", dr * kHidden * 2u, &l->dense_up },
			{ "mlp.down_proj", "bf16", (uint64_t)kHidden * dr * 2u, &l->dense_down } };
		return Step5BindList(s, w, i, mlp, 3u);
	}
	if ( st != SPARK_STATUS_OK ) return st;
	const Step5Bind moe[] = { { "moe.gate", "bf16", (uint64_t)kExperts * kHidden * 2u, &l->moe_gate },
		{ "moe.router_bias", "f32", (uint64_t)kExperts * 4u, &l->moe_bias },
		{ "share.gate_proj", "bf16", sr * kHidden * 2u, &l->share_gate },
		{ "share.up_proj", "bf16", sr * kHidden * 2u, &l->share_up },
		{ "share.down_proj", "bf16", (uint64_t)kHidden * sr * 2u, &l->share_down } };
	st = Step5BindList(s, w, i, moe, 5u);
	SPARK_TRY(st, Step5BindExpert(state, w, i, "moe.w1", kMoeInter, kHidden, &l->w1));
	SPARK_TRY(st, Step5BindExpert(state, w, i, "moe.w3", kMoeInter, kHidden, &l->w3));
	return st == SPARK_STATUS_OK ? Step5BindExpert(state, w, i, "moe.w2", kHidden, kMoeInter, &l->w2) : st;
}

static SparkStatus Step5BindWeights(void *raw, const SparkStageRunnerDeviceWeights *w) {
	Step5DeviceState *state = (Step5DeviceState *)raw;
	SparkStatus st = SparkDeviceStageTensor(&state->base.stage, w, "head_norm", "f32", (uint64_t)kHidden * 4u, &state->head_norm);
	for ( uint32_t i = 0u; i < S5_LAYERS && st == SPARK_STATUS_OK; i++ ) st = Step5BindLayer(state, w, i);
	return st;
}
static SparkStatus Step5SplitMlp(Step5DeviceState *state, const SparkDeviceFrame *frame, SparkTensor g, SparkTensor u, SparkTensor d,
	uint32_t inter, SparkTensor out) {
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkSiluMulParams sp = { .rows = rows, .dimension = inter, .input_stride = 2u * inter, .output_stride = inter, .limit = kSwigluLimit };
	SparkStatus st = SparkDeviceLinear(s, frame->queue, state->normed, kHidden, g, state->gate_buf, 2u * inter, rows, kHidden, inter);
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->normed, kHidden, u,
		SparkTensorSlice(state->gate_buf, (uint64_t)inter * 2u, state->gate_buf.bytes - (uint64_t)inter * 2u), 2u * inter, rows, kHidden, inter));
	SPARK_TRY(st, SparkOpsGatedMul(s->ops, frame->queue, state->gate_buf, state->act_buf, &sp, SPARK_GATED_SILU_CLAMP));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->act_buf, inter, d, out, kHidden, rows, inter, kHidden));
	return st;
}
static SparkStatus Step5Attn(Step5DeviceState *state, const SparkDeviceFrame *frame, const Step5DeviceLayer *l, uint32_t i) {
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, qw = state->local_heads * kHeadDim, kvw = state->local_kv * kHeadDim;
	const bool csa = Step5IsCsa(i);
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame->t, i);
	SparkHeadRopeParams qr = (csa ? state->csa_rope : state->sliding_rope).query, kr = (csa ? state->csa_rope : state->sliding_rope).key;
	qr.rows = kr.rows = rows;
	qr.input_stride = qr.output_stride = qw;
	kr.input_stride = kr.output_stride = kvw;
	qr.input_offset = kr.input_offset = 0u;
	const SparkKvParams kvp = { .rows = rows, .kv_heads = state->local_kv, .head_dimension = kHeadDim, .page_slots = paged.page_slots,
		.pages_per_sequence = paged.pages_per_sequence, .key_stride = kvw, .value_stride = kvw, .pool_pages = paged.pool_pages };
	const SparkAttentionParams ap = { .rows = rows, .heads = state->local_heads, .kv_heads = state->local_kv, .head_dimension = kHeadDim,
		.page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages,
		.query_stride = qw, .output_stride = qw, .scale = kQkScale, .row_exact = s->step_exact, .window = csa ? 0u : kWindow };
	const SparkHeadGateParams gp = { .rows = rows, .heads = state->local_heads, .head_dimension = kHeadDim,
		.gate_stride = state->local_heads, .gate_head_stride = 0u, .activation = SPARK_HEAD_GATE_SIGMOID_BF16 };
	SparkStatus st = SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->q_proj, state->q_buf, qw, rows, kHidden, qw);
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->k_proj, state->k_buf, kvw, rows, kHidden, kvw));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->v_proj, state->v_buf, kvw, rows, kHidden, kvw));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->g_proj, state->g_buf, state->local_heads, rows, kHidden, state->local_heads));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->q_buf, l->q_norm, frame->t.positions, state->q_buf, &qr));
	if ( st == SPARK_STATUS_OK && csa )
	{
		const SparkPosHeadScaleParams sp = { .rows = rows, .heads = state->local_heads,
			.head_dimension = kHeadDim, .row_stride = qw };
		st = SparkOpsHeadScale(s->ops, frame->queue, state->q_buf, l->ssmax_s, 0, frame->t.positions, &sp);
	}
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->k_buf, l->k_norm, frame->t.positions, state->k_buf, &kr));
	paged.kv_heads = state->local_kv;
	SPARK_TRY(st, SparkOpsKvStore(s->ops, frame->queue, &paged, state->k_buf, state->v_buf, &kvp));
	SPARK_TRY(st, SparkOpsAttention(s->ops, frame->queue, &paged, state->q_buf, state->q_buf, 0, state->records, state->attn_out,
		&ap, frame->t.host_positions, frame->t.host_sequence_of_row));
	SPARK_TRY(st, SparkOpsHeadGate(s->ops, frame->queue, state->attn_out, state->g_buf, &gp));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->attn_out, qw, l->o_proj, state->partial, kHidden, rows, qw, kHidden));
	return st;
}

static SparkStatus Step5Moe(Step5DeviceState *state, const SparkDeviceFrame *frame, const Step5DeviceLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU_CLAMP, 1u, kSwigluLimit, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->moe_gate, l->moe_bias, state->router_logits,
		&state->experts, rows, kHidden, kExperts, state->local_experts, kTopK, state->tp_degree, kRouteScale, 1u, 0u, 0u, 0u, kHidden, &route);
	SPARK_TRY(st, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->w1, &l->w3, &l->w2, &state->experts, state->normed));
	SPARK_TRY(st, Step5SplitMlp(state, frame, l->share_gate, l->share_up, l->share_down, state->share_rows, state->shared_out));
	SPARK_TRY(st, SparkOpsRouteCombineShared(s->ops, frame->queue, state->experts.out, state->shared_out, state->partial, &route));
	return st;
}

static SparkStatus Step5Affine(SparkDeviceStage *s, const SparkDeviceFrame *f, SparkTensor in,
	const SparkTensor *w, SparkTensor out, uint32_t flags) {
	const SparkAffineNormParams p = { f->t.rows, kHidden, kHidden, kHidden, kEps, 0.0f, flags, 0u };
	return SparkOpsAffineNorm(s->ops, f->queue, in, w, 0, out, &p);
}
static SparkStatus Step5Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue) {
	Step5DeviceState *state = (Step5DeviceState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const uint32_t nf = SPARK_AFFINE_NORM_INPUT_F32 | SPARK_AFFINE_NORM_HAS_WEIGHT;
	const uint32_t af = SPARK_AFFINE_NORM_NO_NORM | SPARK_AFFINE_NORM_OUT_F32 | SPARK_AFFINE_NORM_ADD_OUT;
	SPARK_TRY(st, Step5Affine(s, &frame, frame.t.hidden, 0, state->stream_f32,
		SPARK_AFFINE_NORM_NO_NORM | SPARK_AFFINE_NORM_OUT_F32));
	for ( uint32_t i = 0u; i < S5_LAYERS && st == SPARK_STATUS_OK; i++ ) {
		const Step5DeviceLayer *l = &state->layers[i];
		st = Step5Affine(s, &frame, state->stream_f32, &l->attn_norm, state->normed, nf);
		SPARK_TRY(st, Step5Attn(state, &frame, l, i));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, Step5Affine(s, &frame, state->partial, 0, state->stream_f32, af));
		SPARK_TRY(st, Step5Affine(s, &frame, state->stream_f32, &l->mlp_norm, state->normed, nf));
		SPARK_TRY(st, Step5IsDense(i)
			? Step5SplitMlp(state, &frame, l->dense_gate, l->dense_up, l->dense_down, state->dense_rows, state->partial)
			: Step5Moe(state, &frame, l));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, Step5Affine(s, &frame, state->partial, 0, state->stream_f32, af));
		SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(st, Step5Affine(s, &frame, state->stream_f32, &state->head_norm, frame.t.hidden, nf));
	return st;
}

static const SparkDeviceAttentionShape *Step5KeepShape(const void *raw, uint32_t i)
{ const Step5DeviceState *s = (const Step5DeviceState *)raw; return Step5IsCsa(i) ? &s->csa : &s->sliding; }
static SparkStatus Step5KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue)
{ Step5DeviceState *s = (Step5DeviceState *)model; return SparkDeviceStageKeepAttentionKv(&s->base.stage, queue, step, kept, S5_LAYERS, Step5KeepShape, s); }

static const SparkDeviceStageSpec step5_device_spec = { sizeof(Step5DeviceState), 1u, Step5PreInit, Step5Shapes, Step5Configure,
	Step5RecurrentPools, Step5ScratchSlices, Step5AfterReserve, Step5BindWeights, 0, 0 };
static SparkStatus Step5BindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&step5_device_spec, m, w, g); }

static const uint32_t step5_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkStep5PreviewDeviceStageModelAt, Step5, step5_preview, "sparkpipe_step5_device", "step-5-preview",
	&step5_device_spec, step5_tp_degrees, SparkDeviceStageClose, Step5Step, Step5KeepRows, Step5BindDevice)
