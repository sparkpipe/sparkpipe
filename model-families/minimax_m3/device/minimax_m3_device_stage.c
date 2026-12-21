#include <math.h>
#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_minimax_m3_device_stage.h"

#define MM3_ALIGN 128u
#define MM3_LAYERS 60u
#define MM3_DENSE_LAYERS 3u

static const uint32_t kHidden = 6144u, kVocab = 200064u, kHeads = 64u, kKvHeads = 4u, kHeadDim = 128u;
static const uint32_t kDenseInter = 12288u, kSharedInter = 3072u, kMoeInter = 3072u, kExperts = 128u, kTopK = 4u;
static const uint32_t kIdxHeads = 4u, kIdxDim = 128u, kIdxTopk = 2048u;
static const float kEps = 1.0e-6f, kRopeTheta = 1000000.0f;

typedef struct Mm3Layer
{
	SparkTensor input_norm, post_norm, q_norm, k_norm, idx_q_norm, idx_k_norm, router, router_bias;
	SparkDeviceWeight q, k, v, o, idx_q, idx_k;
	SparkDeviceWeight dense_gate, dense_up, dense_down, shared_gate, shared_up, shared_down;
	SparkDeviceExpertMatrix w1, w3, w2;
} Mm3Layer;

typedef struct Mm3State
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, local_heads, local_kv, local_idx_heads, dense_rows, shared_rows, local_experts, score_stride;
	SparkDeviceAttentionShape attn_shape;
	SparkDeviceAttentionRope rope;
	SparkIndexerShape index_shape;
	Mm3Layer layers[MM3_LAYERS];
	SparkTensor head_norm, normed, partial, shared_out, q_buf, k_buf, v_buf, attn_out, records;
	SparkTensor gate_buf, up_buf, act_buf, router_logits;
	SparkDeviceExpertsScratch experts;
} Mm3State;

static void Mm3PreInit(void *raw, const void *variant) { ((Mm3State *)raw)->tp_degree = *(const uint32_t *)variant; }

static void Mm3Shapes(void *raw)
{
	Mm3State *s = (Mm3State *)raw;
	const uint32_t tp = s->tp_degree;
	s->local_heads = kHeads / tp;
	s->local_kv = tp >= kKvHeads ? 1u : (kKvHeads / tp);
	s->local_idx_heads = tp >= kIdxHeads ? 1u : (kIdxHeads / tp);
	s->dense_rows = kDenseInter / tp;
	s->shared_rows = kSharedInter / tp;
	s->local_experts = kExperts / tp;
	s->index_shape = (SparkIndexerShape){ .heads = s->local_idx_heads, .head_dimension = kIdxDim, .key_norm = SPARK_INDEXER_NORM_NONE,
		.key_norm_epsilon = kEps, .score_scale = 1.0f / sqrtf((float)kIdxDim), .topk = kIdxTopk, .key_ratio = 1u,
		.query_stride = s->local_idx_heads * kIdxDim, .weight_stride = s->local_idx_heads, .key_stride = kIdxDim };
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_minimax_m3_device", .hidden = kHidden, .vocab = kVocab, .layers = MM3_LAYERS,
		.kv_layers = MM3_LAYERS, .kv_heads = s->local_kv, .kv_head_dimension = kHeadDim, .pack_alignment = MM3_ALIGN, .epsilon = kEps,
		.projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u, .index_layers = MM3_LAYERS,
		.index_page_bytes = SparkIndexerCacheBytes(&s->index_shape, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS) };
	s->attn_shape = (SparkDeviceAttentionShape){ .heads = s->local_heads, .kv_heads = s->local_kv, .head_dimension = kHeadDim,
		.rope_dimension = kHeadDim, .rope_theta = kRopeTheta, .epsilon = kEps, .scale = 1.0f / sqrtf((float)kHeadDim) };
}

static SparkStatus Mm3Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Mm3State *state = (Mm3State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", MM3_LAYERS }, { "vocab", kVocab },
		{ "experts", kExperts }, { "top_k", kTopK }, { "intermediate", kMoeInter } };
	state->score_stride = SparkIndexerScoreStride(s->max_positions);
	return SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static uint32_t Mm3ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Mm3State *state = (Mm3State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, qw = (uint64_t)state->local_heads * kHeadDim, kvw = (uint64_t)state->local_kv * kHeadDim;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows), routes = rows * kTopK;
	const SparkDeviceStageSlice plan[] = {
		{ rows * kHidden * 2u, &state->normed }, { rows * kHidden * 2u, &state->partial }, { rows * kHidden * 2u, &state->shared_out },
		{ rows * qw * 2u, &state->q_buf }, { rows * kvw * 2u, &state->k_buf }, { rows * kvw * 2u, &state->v_buf },
		{ rows * qw * 2u, &state->attn_out }, { SparkOpsAttentionScratchBytes(s->max_rows, state->local_heads, kHeadDim, s->max_positions), &state->records },
		{ rows * 2u * ffn * 2u, &state->gate_buf }, { rows * ffn * 2u, &state->up_buf }, { rows * ffn * 2u, &state->act_buf },
		{ rows * kExperts * sizeof(float), &state->router_logits },
		{ SparkDeviceStageMax(qw, SparkDeviceStageMax((uint64_t)kHidden, ffn)) * kHidden * 2u, &s->dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, kHidden, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus Mm3AfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{ (void)request; SparkDeviceAttentionRopePrepare(&((Mm3State *)raw)->attn_shape, &((Mm3State *)raw)->rope); return SPARK_STATUS_OK; }

static SparkStatus Mm3BindNvfp4(Mm3State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i, const char *name,
	uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *m)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t le = state->local_experts;
	char sc_name[64];
	snprintf(sc_name, sizeof(sc_name), "%s.scale", name);
	SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, name, "nvfp4", (uint64_t)le * rows * (cols / 2u), &m->values);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, sc_name, "u8", (uint64_t)le * (sizeof(float) + rows * (cols / 16u)), &m->scale));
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

static SparkStatus Mm3BindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	Mm3State *state = (Mm3State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t qw = state->local_heads * kHeadDim, kvw = state->local_kv * kHeadDim, iqw = state->local_idx_heads * kIdxDim;
	SparkStatus st = SparkDeviceStageTensor(s, w, "head_norm", "bf16", (uint64_t)kHidden * 2u, &state->head_norm);
	for ( uint32_t i = 0u; i < MM3_LAYERS && st == SPARK_STATUS_OK; i++ )
	{
		Mm3Layer *l = &state->layers[i];
		st = SparkDeviceStageLayerTensor(s, w, i, "input_norm", "bf16", (uint64_t)kHidden * 2u, &l->input_norm);
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "post_norm", "bf16", (uint64_t)kHidden * 2u, &l->post_norm));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "q_norm", "bf16", (uint64_t)kHeadDim * 2u, &l->q_norm));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "k_norm", "bf16", (uint64_t)kHeadDim * 2u, &l->k_norm));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "index_q_norm", "bf16", (uint64_t)kIdxDim * 2u, &l->idx_q_norm));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "index_k_norm", "bf16", (uint64_t)kIdxDim * 2u, &l->idx_k_norm));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "q", qw, kHidden, &l->q));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "k", kvw, kHidden, &l->k));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "v", kvw, kHidden, &l->v));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "o", kHidden, qw, &l->o));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "index_q", iqw, kHidden, &l->idx_q));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "index_k", kIdxDim, kHidden, &l->idx_k));
		if ( i < MM3_DENSE_LAYERS )
		{
			SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "dense_gate", state->dense_rows, kHidden, &l->dense_gate));
			SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "dense_up", state->dense_rows, kHidden, &l->dense_up));
			SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "dense_down", kHidden, state->dense_rows, &l->dense_down));
			continue;
		}
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "router", "f32", (uint64_t)kExperts * kHidden * sizeof(float), &l->router));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "shared_gate", state->shared_rows, kHidden, &l->shared_gate));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "shared_up", state->shared_rows, kHidden, &l->shared_up));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "shared_down", kHidden, state->shared_rows, &l->shared_down));
		SPARK_TRY(st, Mm3BindNvfp4(state, w, i, "w1", kMoeInter, kHidden, &l->w1));
		SPARK_TRY(st, Mm3BindNvfp4(state, w, i, "w3", kMoeInter, kHidden, &l->w3));
		SPARK_TRY(st, Mm3BindNvfp4(state, w, i, "w2", kHidden, kMoeInter, &l->w2));
	}
	return st;
}

static SparkStatus Mm3SplitMlp(Mm3State *state, const SparkDeviceFrame *frame, const SparkDeviceWeight *g, const SparkDeviceWeight *u,
	const SparkDeviceWeight *d, uint32_t inter, SparkTensor out)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkSiluMulParams sp = { .rows = rows, .dimension = inter, .input_stride = 2u * inter, .output_stride = inter };
	SparkStatus st = SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, g, state->gate_buf, 2u * inter, rows, kHidden, inter);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, u,
		SparkTensorSlice(state->gate_buf, (uint64_t)inter * 2u, state->gate_buf.bytes - (uint64_t)inter * 2u), 2u * inter, rows, kHidden, inter));
	SPARK_TRY(st, SparkOpsGatedMul(s->ops, frame->queue, state->gate_buf, state->act_buf, &sp, SPARK_GATED_SILU));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->act_buf, inter, d, out, kHidden, rows, inter, kHidden));
	return st;
}

static SparkStatus Mm3Attn(Mm3State *state, const SparkDeviceFrame *frame, const Mm3Layer *l, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, qw = state->local_heads * kHeadDim, kvw = state->local_kv * kHeadDim;
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame->t, i);
	SparkHeadRopeParams qr = state->rope.query, kr = state->rope.key;
	qr.rows = kr.rows = rows; qr.input_stride = qr.output_stride = qw; kr.input_stride = kr.output_stride = kvw;
	qr.input_offset = kr.input_offset = qr.has_weight = kr.has_weight = 0u; qr.plain = kr.plain = 1u;
	const SparkNormParams qn = SparkDeviceStageNormParams(rows * state->local_heads, kHeadDim, kEps), kn = SparkDeviceStageNormParams(rows * state->local_kv, kHeadDim, kEps);
	const SparkKvParams kvp = { .rows = rows, .kv_heads = state->local_kv, .head_dimension = kHeadDim, .page_slots = paged.page_slots,
		.pages_per_sequence = paged.pages_per_sequence, .key_stride = kvw, .value_stride = kvw, .pool_pages = paged.pool_pages };
	const SparkAttentionParams ap = { .rows = rows, .heads = state->local_heads, .kv_heads = state->local_kv, .head_dimension = kHeadDim,
		.page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages,
		.query_stride = qw, .output_stride = qw, .scale = 1.0f / sqrtf((float)kHeadDim), .row_exact = s->step_exact };
	SparkStatus st = SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->q, state->q_buf, qw, rows, kHidden, qw);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->k, state->k_buf, kvw, rows, kHidden, kvw));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->v, state->v_buf, kvw, rows, kHidden, kvw));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->q_buf, l->q_norm, state->q_buf, &qn));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->k_buf, l->k_norm, state->k_buf, &kn));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->q_buf, state->q_buf, frame->t.positions, state->q_buf, &qr));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->k_buf, state->k_buf, frame->t.positions, state->k_buf, &kr));
	paged.kv_heads = state->local_kv;
	SPARK_TRY(st, SparkOpsKvStore(s->ops, frame->queue, &paged, state->k_buf, state->v_buf, &kvp));
	SPARK_TRY(st, SparkOpsAttention(s->ops, frame->queue, &paged, state->q_buf, state->q_buf, 0, state->records, state->attn_out,
		&ap, frame->t.host_positions, frame->t.host_sequence_of_row));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->attn_out, qw, &l->o, state->partial, kHidden, rows, qw, kHidden));
	return st;
}

static SparkStatus Mm3Moe(Mm3State *state, const SparkDeviceFrame *frame, const Mm3Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU, 1u, 0.0f, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->router, l->router_bias, state->router_logits,
		&state->experts, rows, kHidden, kExperts, state->local_experts, kTopK, state->tp_degree, 1.0f, 1u, 0u, 0u, 0u, kHidden, &route);
	SPARK_TRY(st, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->w1, &l->w3, &l->w2, &state->experts, state->normed));
	SPARK_TRY(st, Mm3SplitMlp(state, frame, &l->shared_gate, &l->shared_up, &l->shared_down, state->shared_rows, state->shared_out));
	SPARK_TRY(st, SparkOpsRouteCombineShared(s->ops, frame->queue, state->experts.out, state->shared_out, state->partial, &route));
	return st;
}

static SparkStatus Mm3Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Mm3State *state = (Mm3State *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, kHidden, kEps);
	for ( uint32_t i = 0u; i < MM3_LAYERS && st == SPARK_STATUS_OK; i++ )
	{
		const Mm3Layer *l = &state->layers[i];
		st = SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->input_norm, state->normed, &norm);
		SPARK_TRY(st, Mm3Attn(state, &frame, l, i));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->post_norm, state->normed, &norm));
		SPARK_TRY(st, i < MM3_DENSE_LAYERS
			? Mm3SplitMlp(state, &frame, &l->dense_gate, &l->dense_up, &l->dense_down, state->dense_rows, state->partial)
			: Mm3Moe(state, &frame, l));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, state->head_norm, frame.t.hidden, &norm));
	return st;
}

static SparkStatus Mm3KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue)
{ return SparkDeviceStageKeepIndexKv(&((Mm3State *)model)->base.stage, queue, step, kept, MM3_LAYERS, kIdxDim); }

static const SparkDeviceStageSpec mm3_device_spec = { sizeof(Mm3State), 1u, Mm3PreInit, Mm3Shapes, Mm3Configure, 0,
	Mm3ScratchSlices, Mm3AfterReserve, Mm3BindWeights, 0, 0 };
static SparkStatus Mm3BindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&mm3_device_spec, m, w, g); }

static const uint32_t mm3_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkMinimaxM31FlashDeviceStageModelAt, Mm3, minimax_m31_flash, "sparkpipe_minimax_m3_device", "minimax-m3.1-flash",
	&mm3_device_spec, mm3_tp_degrees, SparkDeviceStageClose, Mm3Step, Mm3KeepRows, Mm3BindDevice)
