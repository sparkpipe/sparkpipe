#include <math.h>
#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_ext.h"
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

SDS_PRE_INIT_U32(Mm3PreInit, Mm3State, tp_degree)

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
	s->index_shape = (SparkIndexerShape){
		.heads = s->local_idx_heads, .head_dimension = kIdxDim, .key_norm = SPARK_INDEXER_NORM_NONE,
		.key_norm_epsilon = kEps, .score_scale = 1.0f / sqrtf((float)kIdxDim), .topk = kIdxTopk, .key_ratio = 1u,
		.query_stride = s->local_idx_heads * kIdxDim, .weight_stride = s->local_idx_heads, .key_stride = kIdxDim
	};
	s->base.shape = (SparkDeviceStageShape){
		.tag = "sparkpipe_minimax_m3_device", .hidden = kHidden, .vocab = kVocab, .layers = MM3_LAYERS,
		.kv_layers = MM3_LAYERS, .kv_heads = s->local_kv, .kv_head_dimension = kHeadDim, .pack_alignment = MM3_ALIGN,
		.epsilon = kEps, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u, .index_layers = MM3_LAYERS,
		.index_page_bytes = SparkIndexerCacheBytes(&s->index_shape, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS)
	};
	s->attn_shape = (SparkDeviceAttentionShape){
		.heads = s->local_heads, .kv_heads = s->local_kv, .head_dimension = kHeadDim,
		.rope_dimension = kHeadDim, .rope_theta = kRopeTheta, .epsilon = kEps, .scale = 1.0f / sqrtf((float)kHeadDim)
	};
}

static SparkStatus Mm3Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Mm3State *state = (Mm3State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = {
		{ "hidden", kHidden }, { "layers", MM3_LAYERS }, { "vocab", kVocab },
		{ "experts", kExperts }, { "top_k", kTopK }, { "intermediate", kMoeInter }
	};
	state->score_stride = SparkIndexerScoreStride(s->max_positions);
	return SparkDeviceStageExpectConfig(s, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static uint32_t Mm3ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Mm3State *state = (Mm3State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, qw = (uint64_t)state->local_heads * kHeadDim;
	const uint64_t kvw = (uint64_t)state->local_kv * kHeadDim;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * kHidden * 2u, &state->normed }, { rows * kHidden * 2u, &state->partial },
		{ rows * kHidden * 2u, &state->shared_out }, { rows * qw * 2u, &state->q_buf },
		{ rows * kvw * 2u, &state->k_buf }, { rows * kvw * 2u, &state->v_buf }, { rows * qw * 2u, &state->attn_out },
		{ SparkOpsAttentionScratchBytes(s->max_rows, state->local_heads, kHeadDim, s->max_positions),
			&state->records },
		{ rows * 2u * ffn * 2u, &state->gate_buf }, { rows * ffn * 2u, &state->up_buf },
		{ rows * ffn * 2u, &state->act_buf }, { rows * kExperts * sizeof(float), &state->router_logits },
		{ SparkDeviceStageMax(qw, SparkDeviceStageMax((uint64_t)kHidden, ffn)) * kHidden * 2u, &s->dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, rows * kTopK, kMoeInter, kHidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

SDS_AFTER_RESERVE_ATTN1(Mm3AfterReserve, Mm3State, attn_shape, rope)

static SparkStatus Mm3BindLayerFfn(Mm3State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i, Mm3Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	if ( i < MM3_DENSE_LAYERS )
	{
		const SdsWeightSpec dw[] = {
			{ "dense_gate", state->dense_rows, kHidden, &l->dense_gate },
			{ "dense_up", state->dense_rows, kHidden, &l->dense_up },
			{ "dense_down", kHidden, state->dense_rows, &l->dense_down }
		};
		return SdsBindLayerWeights(s, w, i, dw, 3u);
	}
	const SdsTensorSpec rt[] = {
		{ "router", "f32", (uint64_t)kExperts * kHidden * sizeof(float), &l->router },
		{ "router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias }
	};
	const SdsWeightSpec sw[] = {
		{ "shared_gate", state->shared_rows, kHidden, &l->shared_gate },
		{ "shared_up", state->shared_rows, kHidden, &l->shared_up },
		{ "shared_down", kHidden, state->shared_rows, &l->shared_down }
	};
	const SdsTripletReq er = {
		s, w, i, state->local_experts, kTopK, kHidden, kMoeInter, 16u, SDS_EXP_NVFP4_DOT,
		"w1", "w3", "w2", 0, 0, 0, &l->w1, &l->w3, &l->w2
	};
	SparkStatus st = SdsBindLayerTensors(s, w, i, rt, 2u);
	SPARK_TRY(st, SdsBindLayerWeights(s, w, i, sw, 3u));
	SPARK_TRY(st, SdsBindTriplet(&er));
	return st;
}

static SparkStatus Mm3BindLayer(void *raw, const SparkStageRunnerDeviceWeights *w, uint32_t i, SdsLayerSlots *sl)
{
	Mm3State *state = (Mm3State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	Mm3Layer *l = &state->layers[i];
	const uint32_t qw = state->local_heads * kHeadDim, kvw = state->local_kv * kHeadDim;
	const uint32_t iqw = state->local_idx_heads * kIdxDim;
	(void)sl;
	const SdsTensorSpec ts[] = {
		{ "input_norm", "bf16", (uint64_t)kHidden * 2u, &l->input_norm },
		{ "post_norm", "bf16", (uint64_t)kHidden * 2u, &l->post_norm },
		{ "q_norm", "bf16", (uint64_t)kHeadDim * 2u, &l->q_norm },
		{ "k_norm", "bf16", (uint64_t)kHeadDim * 2u, &l->k_norm },
		{ "index_q_norm", "bf16", (uint64_t)kIdxDim * 2u, &l->idx_q_norm },
		{ "index_k_norm", "bf16", (uint64_t)kIdxDim * 2u, &l->idx_k_norm }
	};
	const SdsWeightSpec ws[] = {
		{ "q", qw, kHidden, &l->q }, { "k", kvw, kHidden, &l->k },
		{ "v", kvw, kHidden, &l->v }, { "o", kHidden, qw, &l->o },
		{ "index_q", iqw, kHidden, &l->idx_q }, { "index_k", kIdxDim, kHidden, &l->idx_k }
	};
	SparkStatus st = SdsBindLayerTensors(s, w, i, ts, 6u);
	SPARK_TRY(st, SdsBindLayerWeights(s, w, i, ws, 6u));
	return st == SPARK_STATUS_OK ? Mm3BindLayerFfn(state, w, i, l) : st;
}

_Static_assert(offsetof(Mm3State, base) == 0u, "base at 0");
static SparkStatus Mm3BindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	Mm3State *state = (Mm3State *)raw;
	return SdsBindBaseLayers(&state->base, w,
		SdsBf16Spec("head_norm", kHidden, &state->head_norm), MM3_LAYERS, Mm3BindLayer);
},
		MM3_LAYERS, Mm3BindLayer);
}

static SparkStatus Mm3SplitMlp(Mm3State *state, const SparkDeviceFrame *frame, const Mm3Layer *l, bool shared)
{
	const SparkDeviceWeight *const dw[3] = { &l->dense_gate, &l->dense_up, &l->dense_down };
	const SparkDeviceWeight *const sw[3] = { &l->shared_gate, &l->shared_up, &l->shared_down };
	const SdsDualMlpReq req = {
		&state->base.stage, frame, state->normed, state->gate_buf, state->act_buf,
		state->partial, state->shared_out, kHidden, state->dense_rows, state->shared_rows,
		SPARK_GATED_SILU, 0.0f, shared ? 1u : 0u
	};
	return SdsDualSplitWeight(&req, dw, sw);
}

static SparkStatus Mm3AttnProj(Mm3State *state, const SparkDeviceFrame *frame, const Mm3Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, qw = state->local_heads * kHeadDim, kvw = state->local_kv * kHeadDim;
	SparkHeadRopeParams qr = state->rope.query, kr = state->rope.key;
	qr.rows = kr.rows = rows;
	qr.input_stride = qr.output_stride = qw;
	kr.input_stride = kr.output_stride = kvw;
	qr.input_offset = kr.input_offset = qr.has_weight = kr.has_weight = 0u;
	qr.plain = kr.plain = 1u;
	const SparkNormParams qn = SparkDeviceStageNormParams(rows * state->local_heads, kHeadDim, kEps);
	const SparkNormParams kn = SparkDeviceStageNormParams(rows * state->local_kv, kHeadDim, kEps);
	SparkStatus st = SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->q, state->q_buf, qw, rows,
		kHidden, qw);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->k, state->k_buf, kvw, rows,
		kHidden, kvw));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, kHidden, &l->v, state->v_buf, kvw, rows,
		kHidden, kvw));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->q_buf, l->q_norm, state->q_buf, &qn));
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame->queue, state->k_buf, l->k_norm, state->k_buf, &kn));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->q_buf, state->q_buf, frame->t.positions,
		state->q_buf, &qr));
	SPARK_TRY(st, SparkOpsHeadRmsNormRope(s->ops, frame->queue, state->k_buf, state->k_buf, frame->t.positions,
		state->k_buf, &kr));
	return st;
}

static SparkStatus Mm3Attn(Mm3State *state, const SparkDeviceFrame *frame, const Mm3Layer *l, uint32_t i)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t qw = state->local_heads * kHeadDim;
	const SdsPagedGqaReq req = {
		s, frame, i, state->local_heads, state->local_kv, kHeadDim, 0u, 0u, 1.0f / sqrtf((float)kHeadDim),
		state->q_buf, state->k_buf, state->v_buf, 0, state->records, state->attn_out
	};
	SparkStatus st = Mm3AttnProj(state, frame, l);
	SPARK_TRY(st, SdsPagedGqaAttend(&req));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->attn_out, qw, &l->o, state->partial, kHidden,
		frame->t.rows, qw, kHidden));
	return st;
}

static SparkStatus Mm3Moe(Mm3State *state, const SparkDeviceFrame *frame, const Mm3Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkRouteParams route;
	const SdsSigmoidMoeReq req = {
		s, frame->queue, state->normed, l->router, l->router_bias,
		state->router_logits, &state->experts, &l->w1, &l->w3, &l->w2,
		frame->t.rows, kHidden, kExperts, state->local_experts,
		kTopK, kMoeInter, state->tp_degree, 1u
	};
	SparkStatus st = SdsSigmoidMoeRoute(&req, &route);
	SPARK_TRY(st, Mm3SplitMlp(state, frame, l, true));
	return SdsCombineSharedMoe(&req, state->shared_out, state->partial, &route, st);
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
		st = SdsReduceAdd(s, &frame, state->partial, st);
		SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->post_norm, state->normed, &norm));
		SPARK_TRY(st, i < MM3_DENSE_LAYERS ? Mm3SplitMlp(state, &frame, l, false) : Mm3Moe(state, &frame, l));
		st = SdsReduceAddDump(s, &frame, state->partial, i, st);
	}
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, state->head_norm, frame.t.hidden, &norm));
	return st;
}

SDS_KEEP_INDEX_FN(Mm3KeepRows, Mm3State, MM3_LAYERS, kIdxDim)
SDS_SPEC_AND_BIND(mm3_device_spec, Mm3BindDevice, Mm3State, 1u, Mm3PreInit, Mm3Shapes, Mm3Configure, 0,
	Mm3ScratchSlices, Mm3AfterReserve, Mm3BindWeights)
SDS_DEFINE_TP4_U32(SparkMinimaxM31FlashDeviceStageModelAt, Mm3, minimax_m31_flash, "sparkpipe_minimax_m3_device",
	"minimax-m3.1-flash", mm3_device_spec, Mm3Step, Mm3KeepRows, Mm3BindDevice)
