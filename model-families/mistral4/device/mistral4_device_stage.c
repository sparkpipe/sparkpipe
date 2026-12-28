#include <math.h>
#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_mistral4_device_stage.h"
#include "sparkpipe/spark_mistral4_model.h"

#define M4_ALIGN 128u
#define M4_LAYERS SPARK_MISTRAL4_MODEL_LAYERS
#define M4_SELECT_ROWS 64u

static const uint32_t kHidden = SPARK_MISTRAL4_MODEL_HIDDEN, kVocab = SPARK_MISTRAL4_MODEL_VOCAB,
	kHeads = SPARK_MISTRAL4_MODEL_HEADS;
static const uint32_t kLatent = SPARK_MISTRAL4_MODEL_LATENT, kNope = SPARK_MISTRAL4_MODEL_QK_NOPE_ROPE,
	kRope = SPARK_MISTRAL4_MODEL_QK_ROPE;
static const uint32_t kQkDim = SPARK_MISTRAL4_MODEL_HEAD_DIM, kValueDim = SPARK_MISTRAL4_MODEL_V_HEAD_DIM,
	kSlot = SPARK_MISTRAL4_MODEL_SLOT;
static const uint32_t kExperts = SPARK_MISTRAL4_MODEL_EXPERTS, kTopK = SPARK_MISTRAL4_MODEL_TOP_K,
	kMoeInter = SPARK_MISTRAL4_MODEL_MOE_INTER;
static const uint32_t kIdxHeads = SPARK_MISTRAL4_MODEL_INDEX_HEADS, kIdxDim = SPARK_MISTRAL4_MODEL_INDEX_DIM,
	kIdxTopk = SPARK_MISTRAL4_MODEL_INDEX_TOPK;
static const uint32_t kIdxWidth = SPARK_MISTRAL4_MODEL_INDEX_HEADS * SPARK_MISTRAL4_MODEL_INDEX_DIM;
static const float kEps = SPARK_MISTRAL4_MODEL_RMS_EPS;

typedef struct Mistral4Layer
{
	SparkTensor input_norm, post_norm, ssmax_s, ssmax_b, router;
	SparkTensor idx_q_norm, idx_q_bias, idx_k, idx_k_norm, idx_k_bias, idx_weights, idx_ssmax_s, idx_ssmax_b;
	SparkDeviceWeight idx_q;
	SparkDeviceLatentAttentionWeights attn;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix gate, up, down;
	uint32_t kv_slot, idx_slot;
} Mistral4Layer;

typedef struct Mistral4State
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, dense_rows, shared_rows, local_experts, score_stride;
	SparkDeviceLatentAttentionShape rope_attn, nope_attn;
	SparkDeviceLatentAttentionRope rope, nope;
	SparkIndexerShape index_shape;
	SparkHeadRopeParams index_q_rope, index_k_rope;
	SparkTensor lerope_inv_freq, normed, partial, shared_out, router_logits;
	SparkTensor idx_in, index_query, index_key, index_weights, index_scores, selected;
	Mistral4Layer layers[M4_LAYERS];
	SparkDeviceLatentAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} Mistral4State;

static void Mistral4PreInit(void *raw,
	const void *variant) { ((Mistral4State *)raw)->tp_degree = *(const uint32_t *)variant; }
static uint32_t Mistral4LocalHeads(const Mistral4State *s) { return kHeads / s->tp_degree; }

static void Mistral4Shapes(void *raw)
{
	Mistral4State *s = (Mistral4State *)raw;
	s->index_shape = (SparkIndexerShape){ .heads = kIdxHeads, .head_dimension = kIdxDim,
		.key_norm = SPARK_INDEXER_NORM_LAYER,
		.key_norm_epsilon = SPARK_MISTRAL4_MODEL_INDEX_EPS, .score_scale = 1.0f / sqrtf((float)(kIdxHeads * kIdxDim)),
		.topk = kIdxTopk, .key_ratio = 1u, .query_stride = kIdxWidth, .weight_stride = kIdxHeads,
			.key_stride = kIdxDim };
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_mistral4_device", .hidden = kHidden, .vocab = kVocab,
		.layers = M4_LAYERS,
		.kv_layers = SPARK_MISTRAL4_MODEL_UNIQUE_KV_LAYERS, .kv_heads = 1u, .kv_head_dimension = kSlot,
			.pack_alignment = M4_ALIGN,
		.epsilon = kEps, .logit_softcap = SPARK_MISTRAL4_MODEL_LOGIT_SOFTCAP, .projection = SPARK_PROJECTION_GEMV,
		.index_layers = SPARK_MISTRAL4_MODEL_INDEX_LAYERS,
		.index_page_bytes = SparkIndexerCacheBytes(&s->index_shape, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS) };
	s->rope_attn = (SparkDeviceLatentAttentionShape){ .heads = kHeads, .nope = kNope, .rope = kRope,
		.latent = kLatent,
		.value_dimension = kValueDim, .rope_theta = SPARK_MISTRAL4_MODEL_ROPE_THETA, .epsilon = kEps,
		.scale = 1.0f / sqrtf((float)kQkDim), .norm_bf16 = 1u, .tensor_prefix = "attn_",
		.rope_factor = (float)SPARK_MISTRAL4_MODEL_YARN_FACTOR, .rope_beta_fast = (float)SPARK_MISTRAL4_MODEL_YARN_BETA,
		.rope_beta_slow = (float)SPARK_MISTRAL4_MODEL_YARN_ALPHA,
			.rope_original = (uint32_t)SPARK_MISTRAL4_MODEL_YARN_ORIG };
	s->nope_attn = s->rope_attn;
	s->nope_attn.nope = SPARK_MISTRAL4_MODEL_QK_NOPE_NOPE;
	s->nope_attn.rope = 0u;
}

static SparkStatus Mistral4Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Mistral4State *state = (Mistral4State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = {
		{ "hidden", kHidden }, { "layers", M4_LAYERS },
		{ "unique_kv_layers", SPARK_MISTRAL4_MODEL_UNIQUE_KV_LAYERS },
		{ "index_layers", SPARK_MISTRAL4_MODEL_INDEX_LAYERS },
		{ "vocab_rows", SparkCeilDivU32(kVocab, state->tp_degree) }, { "experts", kExperts },
		{ "top_k", kTopK }, { "moe_intermediate", kMoeInter }
	};
	const SdsMoePackCfg pack_cfg = {
		s, cfg, (uint32_t)(sizeof(cfg) / sizeof(cfg[0])),
		&state->dense_rows, &state->shared_rows, 0, &state->local_experts, 0,
		"mistral4 pack needs nonzero dense_rows, shared_rows and local_experts"
	};
	state->score_stride = SparkIndexerScoreStride(s->max_positions);
	return SdsConfigureMoePack(&pack_cfg);
}

static uint32_t Mistral4ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Mistral4State *state = (Mistral4State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t lh = Mistral4LocalHeads(state), sel = s->max_rows < M4_SELECT_ROWS ? s->max_rows : M4_SELECT_ROWS;
	const uint64_t rows = s->max_rows, hidden = kHidden, routes = rows * kTopK, heads = lh;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * hidden * 2u,
			&state->shared_out },
		{ rows * kExperts * sizeof(uint16_t), &state->router_logits }, { rows * heads * kQkDim * 2u,
			&state->attention.query },
		{ rows * kSlot * 2u, &state->attention.kv }, { rows * heads * kSlot * 2u, &state->attention.packed },
		{ SparkDeviceStageMax(SparkOpsAttentionScratchBytes(s->max_rows, lh, kLatent, s->max_positions),
			SparkIndexerAttentionScratchBytes(s->max_rows, lh, kLatent, kIdxTopk)), &state->attention.records },
		{ rows * heads * kLatent * 2u, &state->attention.latent }, { rows * heads * kValueDim * 2u,
			&state->attention.value },
		{ rows * hidden * 2u, &state->idx_in }, { rows * kIdxWidth * 2u, &state->index_query },
		{ rows * kIdxDim * 2u, &state->index_key }, { rows * kIdxHeads * 2u, &state->index_weights },
		{ SparkIndexerScoreBytes(sel, state->score_stride), &state->index_scores },
		{ SparkIndexerSelectedBytes(s->max_rows, kIdxTopk), &state->selected },
		{ rows * 2u * ffn * 2u, &state->ffn_scratch.gate_up }, { rows * ffn * 2u, &state->ffn_scratch.act },
		{ SparkDeviceStageMax(2u * ffn, SparkDeviceStageMax((uint64_t)kIdxWidth, SparkDeviceStageMax(heads * kQkDim,
			hidden))) * hidden * 2u, &s->dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&state->experts, routes, kMoeInter, hidden, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus Mistral4AfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	Mistral4State *s = (Mistral4State *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&s->rope_attn, Mistral4LocalHeads(s), &s->rope);
	SparkDeviceLatentAttentionRopePrepare(&s->nope_attn, Mistral4LocalHeads(s), &s->nope);
	s->index_q_rope = s->rope.key;
	s->index_q_rope.heads = kIdxHeads;
	s->index_q_rope.input_stride = s->index_q_rope.output_stride = kIdxWidth;
	s->index_q_rope.input_offset = kIdxDim - kRope;
	s->index_q_rope.input_head_stride = s->index_q_rope.output_head_stride = kIdxDim;
	s->index_k_rope = s->index_q_rope;
	s->index_k_rope.heads = 1u;
	s->index_k_rope.input_stride = s->index_k_rope.output_stride = kIdxDim;
	return SPARK_STATUS_OK;
}

typedef struct Mistral4BindCtx {
	Mistral4State *state;
	const SparkStageRunnerDeviceWeights *w;
	uint32_t layer;
} Mistral4BindCtx;

static SparkStatus Mistral4BindExpert(const Mistral4BindCtx *ctx,
	const char *name, uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *m)
{
	SparkDeviceStage *s = &ctx->state->base.stage;
	const uint32_t le = ctx->state->local_experts;
	if ( SparkDeviceStageBindExpertMxfp4(s, ctx->w, ctx->layer, name, ".", le, kTopK,
		rows, cols, SPARK_MXFP4_GROUP, m) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	const SdsNvfp4Req req = {
		s, ctx->w, ctx->layer, name, "nvfp4_e2m1", "ue4m3_f32_global", rows, cols, le, kTopK
	};
	return SdsBindNvfp4Expert(&req, m);
}

static SparkStatus Mistral4BindIndexer(
	SparkDeviceStage *s,
	const SparkStageRunnerDeviceWeights *w,
	uint32_t i,
	Mistral4Layer *l,
	SparkStatus st)
{
	const SdsTensorSpec items[] = {
		{ "index_q_in_norm", "bf16", (uint64_t)kHidden * 2u, &l->idx_q_norm },
		{ "index_q_in_bias", "bf16", (uint64_t)kHidden * 2u, &l->idx_q_bias },
		{ "index_k", "bf16", (uint64_t)kIdxDim * kHidden * 2u, &l->idx_k },
		{ "index_k_norm", "f32", (uint64_t)kIdxDim * sizeof(float), &l->idx_k_norm },
		{ "index_k_bias", "f32", (uint64_t)kIdxDim * sizeof(float), &l->idx_k_bias },
		{ "index_weights", "bf16", (uint64_t)kIdxHeads * kHidden * 2u, &l->idx_weights },
		{ "index_ssmax_s", "f32", (uint64_t)kIdxHeads * sizeof(float), &l->idx_ssmax_s },
		{ "index_ssmax_b", "f32", (uint64_t)kIdxHeads * sizeof(float), &l->idx_ssmax_b }
	};
	SPARK_TRY(st, SdsBindLayerTensors(s, w, i, items, 8u));
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "index_q", kIdxWidth, kHidden, &l->idx_q));
	return st;
}

static SparkStatus Mistral4BindAttn(const Mistral4BindCtx *ctx, Mistral4Layer *l, uint32_t kv_sh)
{
	SparkDeviceStage *s = &ctx->state->base.stage;
	const uint32_t i = ctx->layer;
	const uint32_t lh = Mistral4LocalHeads(ctx->state);
	const uint32_t is_nope = SparkMistral4IsNope(i);
	const uint32_t nope = is_nope != 0u ? SPARK_MISTRAL4_MODEL_QK_NOPE_NOPE : kNope;
	const uint32_t kv_in = is_nope != 0u ? kLatent : kSlot;
	SparkStatus st = SparkDeviceStageLayerTensor(s, ctx->w, i, "input_norm", "bf16",
		(uint64_t)kHidden * 2u, &l->input_norm);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, ctx->w, i, "post_norm", "bf16",
		(uint64_t)kHidden * 2u, &l->post_norm));
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, ctx->w, i, "attn_q",
		(uint64_t)lh * kQkDim, kHidden, &l->attn.query));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, ctx->w, i, "attn_ssmax_s", "f32",
		(uint64_t)lh * sizeof(float), &l->ssmax_s));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, ctx->w, i, "attn_ssmax_b", "f32",
		(uint64_t)lh * sizeof(float), &l->ssmax_b));
	l->attn.query_pos_scale = l->ssmax_s;
	l->attn.query_pos_bias = l->ssmax_b;
	if ( kv_sh == 0u )
	{
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, ctx->w, i, "attn_kv_a", kv_in, kHidden, &l->attn.kv));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, ctx->w, i, "attn_kv_norm", "bf16",
			(uint64_t)kLatent * 2u, &l->attn.kv_norm));
	}
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, ctx->w, i, "attn_uk", "bf16",
		(uint64_t)lh * kLatent * nope * 2u, &l->attn.key_up));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, ctx->w, i, "attn_uv", "bf16",
		(uint64_t)lh * kValueDim * kLatent * 2u, &l->attn.value_up));
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, ctx->w, i, "attn_out", kHidden,
		(uint64_t)lh * kValueDim, &l->attn.out));
	return st;
}

static SparkStatus Mistral4BindLayer(Mistral4State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	uint32_t *kv_cur, uint32_t *idx_cur)
{
	SparkDeviceStage *s = &state->base.stage;
	Mistral4Layer *l = &state->layers[i];
	const Mistral4BindCtx ctx = { state, w, i };
	const uint32_t kv_sh = SparkMistral4IsKvShared(i);
	l->kv_slot = kv_sh != 0u ? state->layers[SPARK_MISTRAL4_MODEL_KV_SHARE_SRC].kv_slot : (*kv_cur)++;
	l->idx_slot = SparkMistral4HasFullIndexer(i) != 0u ? (*idx_cur)++ : (*idx_cur > 0u ? *idx_cur - 1u : 0u);
	SparkStatus st = Mistral4BindAttn(&ctx, l, kv_sh);
	if ( SparkMistral4HasFullIndexer(i) != 0u )
		st = Mistral4BindIndexer(s, w, i, l, st);
	if ( i == 0u )
		return st == SPARK_STATUS_OK ? SparkDeviceFfnBind(s, w, i, state->dense_rows, &l->ffn) : st;
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "router", "bf16",
		(uint64_t)kExperts * kHidden * 2u, &l->router));
	SPARK_TRY(st, SparkDeviceFfnBindNamed(s, w, i, "shared_gate_up", "shared_down",
		state->shared_rows, &l->shared));
	SPARK_TRY(st, Mistral4BindExpert(&ctx, "moe_w1", kMoeInter, kHidden, &l->gate));
	SPARK_TRY(st, Mistral4BindExpert(&ctx, "moe_w3", kMoeInter, kHidden, &l->up));
	SPARK_TRY(st, Mistral4BindExpert(&ctx, "moe_w2", kHidden, kMoeInter, &l->down));
	return st;
}

static SparkStatus Mistral4BindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	Mistral4State *state = (Mistral4State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	uint32_t kv_cur = 0u, idx_cur = 0u;
	SparkStatus status = SparkDeviceStageTensor(s, weights, "lerope_inv_freq", "f32",
		(uint64_t)(kRope / 2u) * sizeof(float), &state->lerope_inv_freq);
	if ( status == SPARK_STATUS_OK )
	{
		void *inv = 0;
		const uint64_t nbytes = (uint64_t)(kRope / 2u) * sizeof(float);
		status = SparkDeviceHostOf(state->lerope_inv_freq.range, nbytes, &inv);
		if ( status == SPARK_STATUS_OK && inv != 0 )
		{
			memcpy(state->rope.query.inverse_frequency, inv, (size_t)nbytes);
			memcpy(state->rope.key.inverse_frequency, inv, (size_t)nbytes);
			memcpy(state->index_q_rope.inverse_frequency, inv, (size_t)nbytes);
			memcpy(state->index_k_rope.inverse_frequency, inv, (size_t)nbytes);
		}
	}
	for ( uint32_t i = 0u; i < M4_LAYERS && status == SPARK_STATUS_OK; i++ )
		status = Mistral4BindLayer(state, weights, i, &kv_cur, &idx_cur);
	return status;
}

static SparkStatus Mistral4RoutedMlp(Mistral4State *state, const SparkDeviceFrame *frame, const Mistral4Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, kTopK, kMoeInter, SPARK_GATED_SILU, 1u, 0.0f, 0.0f,
		0u };
	SparkRouteParams route = { .rows = rows, .experts = kExperts, .top_k = kTopK, .width = kHidden,
		.logit_stride = kExperts,
		.scale = 1.0f, .local_experts = state->local_experts, .first_expert = s->tp_rank * state->local_experts };
	SparkStatus status = SparkDeviceLinear(s, frame->queue, state->normed, kHidden, l->router, state->router_logits,
		kExperts, rows, kHidden, kExperts);
	SPARK_TRY(status, SparkOpsRouteTopk(s->ops, frame->queue, state->router_logits, SparkDeviceStageUnitScale(s), 0,
		state->experts.experts, state->experts.weights, &route));
	if ( status == SPARK_STATUS_OK && state->tp_degree > 1u ) status = SparkOpsRouteLocal(s->ops, frame->queue,
		state->experts.experts, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->gate, &l->up, &l->down, &state->experts,
		state->normed));
	SPARK_TRY(status, SparkDeviceGatedFfn(s, frame->queue, state->shared_rows, SPARK_GATED_SILU, 0.0f, &frame->t,
		&l->shared, &state->ffn_scratch, state->normed, state->shared_out));
	SPARK_TRY(status, SparkOpsRouteCombineShared(s->ops, frame->queue, state->experts.out, state->shared_out,
		state->partial, &route));
	return status;
}

static uint32_t Mistral4MaxPos(const SparkDeviceFrame *frame)
{
	uint32_t best = 0u;
	for ( uint32_t r = 0u; frame->t.host_positions != 0 && r < frame->t.rows; r++ )
		if ( frame->t.host_positions[r] > best ) best = frame->t.host_positions[r];
	return best;
}
typedef struct Mistral4IdxCtx {
	Mistral4State *state;
	const SparkDeviceFrame *frame;
	const Mistral4Layer *layer;
	const SparkIndexerCache *cache;
} Mistral4IdxCtx;

static SparkStatus Mistral4SelectChunks(const Mistral4IdxCtx *ctx, uint32_t stride)
{
	Mistral4State *st_m = ctx->state;
	const SparkDeviceFrame *f = ctx->frame;
	SparkDeviceStage *s = &st_m->base.stage;
	const uint32_t rows = f->t.rows;
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t off = 0u; st == SPARK_STATUS_OK && off < rows; off += M4_SELECT_ROWS )
	{
		const uint32_t ch = rows - off < M4_SELECT_ROWS ? rows - off : M4_SELECT_ROWS;
		const SparkTensor iq = SparkTensorSlice(st_m->index_query,
			(uint64_t)off * kIdxWidth * 2u, (uint64_t)ch * kIdxWidth * 2u);
		const SparkTensor iw = SparkTensorSlice(st_m->index_weights,
			(uint64_t)off * kIdxHeads * 2u, (uint64_t)ch * kIdxHeads * 2u);
		const SparkTensor sq = SparkTensorSlice(f->t.sequence_of_row, (uint64_t)off * 4u, (uint64_t)ch * 4u);
		const SparkTensor ps = SparkTensorSlice(f->t.positions, (uint64_t)off * 4u, (uint64_t)ch * 4u);
		const SparkTensor sc = SparkTensorSlice(st_m->index_scores, 0u, SparkIndexerScoreBytes(ch, stride));
		const SparkTensor sl = SparkTensorSlice(st_m->selected,
			(uint64_t)off * kIdxTopk * 4u, (uint64_t)ch * kIdxTopk * 4u);
		st = SparkIndexerSelect(s->ops, f->queue, ctx->cache, iq, iw, sq, ps, sc, sl, &st_m->index_shape, ch, stride);
	}
	return st;
}

static SparkStatus Mistral4SelectIdx(const Mistral4IdxCtx *ctx, uint32_t max_pos, bool is_nope)
{
	Mistral4State *st_m = ctx->state;
	const SparkDeviceFrame *f = ctx->frame;
	const Mistral4Layer *l = ctx->layer;
	SparkDeviceStage *s = &st_m->base.stage;
	SparkDeviceQueue *q = f->queue;
	const uint32_t rows = f->t.rows;
	const uint32_t stride = SparkIndexerScoreStride(max_pos + 1u);
	const SparkNormParams ln = SparkDeviceStageNormParams(rows, kHidden, SPARK_MISTRAL4_MODEL_INDEX_EPS);
	const SparkPosHeadScaleParams sp = {
		.rows = rows, .heads = kIdxHeads, .head_dimension = kIdxDim, .row_stride = kIdxWidth
	};
	SparkStatus st = SparkOpsLayerNorm(s->ops, q, st_m->normed, l->idx_q_norm, &l->idx_q_bias, st_m->idx_in, &ln);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, q, st_m->idx_in, kHidden,
		&l->idx_q, st_m->index_query, kIdxWidth, rows, kHidden, kIdxWidth));
	SPARK_TRY(st, SparkOpsHeadScale(s->ops, q, st_m->index_query,
		l->idx_ssmax_s, &l->idx_ssmax_b, f->t.positions, &sp));
	if ( st == SPARK_STATUS_OK && !is_nope )
	{
		SparkHeadRopeParams qr = st_m->index_q_rope;
		qr.rows = rows;
		st = SparkOpsHeadRmsNormRope(s->ops, q, st_m->index_query,
			st_m->index_query, f->t.positions, st_m->index_query, &qr);
	}
	SPARK_TRY(st, SparkDeviceLinear(s, q, st_m->normed, kHidden,
		l->idx_weights, st_m->index_weights, kIdxHeads, rows, kHidden, kIdxHeads));
	SPARK_TRY(st, Mistral4SelectChunks(ctx, stride));
	return st;
}

static SparkStatus Mistral4IndexAttend(
	Mistral4State *m, const SparkDeviceFrame *f, const Mistral4Layer *l,
	const SparkDeviceLatentAttentionShape *as, bool is_nope)
{
	SparkDeviceStage *s = &m->base.stage;
	const uint32_t rows = f->t.rows;
	const uint32_t max_pos = Mistral4MaxPos(f);
	SparkIndexerCache ic = SparkDeviceStageIndexCache(s, l->idx_slot);
	SparkHeadRopeParams kr = m->index_k_rope;
	kr.rows = rows;
	SparkStatus st = SparkDeviceLinear(s, f->queue, m->normed, kHidden, l->idx_k,
		m->index_key, kIdxDim, rows, kHidden, kIdxDim);
	SPARK_TRY(st, SparkIndexerStoreKeys(s->ops, f->queue, &ic, m->index_key, &l->idx_k_norm, &l->idx_k_bias,
		is_nope ? 0 : &kr, f->t.sequence_of_row, f->t.positions,
		f->t.tree != 0u ? f->t.slots : f->t.positions, &m->index_shape, rows));
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( max_pos < kIdxTopk )
		return SparkDeviceLatentAttentionAttend(s, f->queue, as, &f->t,
			&l->attn, l->kv_slot, &m->attention, 0u, rows);
	const Mistral4IdxCtx ctx = { m, f, l, &ic };
	const SparkDeviceLatentSelection sel = {
		.sparse = 1u, .selected = m->selected, .topk = kIdxTopk, .key_ratio = 1u
	};
	st = Mistral4SelectIdx(&ctx, max_pos, is_nope);
	SPARK_TRY(st, SparkDeviceLatentAttentionAttendSelected(s, f->queue, as, &f->t,
		&l->attn, l->kv_slot, &m->attention, &sel, m->attention.records, 0u, rows));
	return st;
}

static SparkStatus Mistral4Attention(Mistral4State *m, const SparkDeviceFrame *f, const Mistral4Layer *l,
	uint32_t i)
{
	SparkDeviceStage *s = &m->base.stage;
	const bool is_nope = SparkMistral4IsNope(i) != 0u;
	const bool has_idx = SparkMistral4HasFullIndexer(i) != 0u;
	const SparkDeviceLatentAttentionShape *as = is_nope ? &m->nope_attn : &m->rope_attn;
	const SparkDeviceLatentAttentionRope *ar = is_nope ? &m->nope : &m->rope;
	SparkStatus st = SparkDeviceLatentAttentionProject(s, f->queue, as, ar,
		&f->t, &l->attn, l->kv_slot, &m->attention, m->normed);
	if ( st == SPARK_STATUS_OK && has_idx )
		st = Mistral4IndexAttend(m, f, l, as, is_nope);
	else
		SPARK_TRY(st, SparkDeviceLatentAttentionAttend(s, f->queue, as, &f->t,
			&l->attn, l->kv_slot, &m->attention, 0u, f->t.rows));
	SPARK_TRY(st, SparkDeviceLatentAttentionOutput(s, f->queue, as, &f->t, &l->attn, &m->attention, m->partial));
	return st;
}
static SparkStatus Mistral4Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Mistral4State *state = (Mistral4State *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, kHidden, kEps);
	for ( uint32_t i = 0u; i < M4_LAYERS && status == SPARK_STATUS_OK; i++ )
	{
		const Mistral4Layer *l = &state->layers[i];
		status = SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->input_norm, state->normed, &norm);
		SPARK_TRY(status, Mistral4Attention(state, &frame, l, i));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(status, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->post_norm, state->normed, &norm));
		SPARK_TRY(status, i == 0u
			? SparkDeviceGatedFfn(s, frame.queue, state->dense_rows, SPARK_GATED_SILU, 0.0f, &frame.t, &l->ffn,
				&state->ffn_scratch, state->normed, state->partial)
			: Mistral4RoutedMlp(state, &frame, l));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(status, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	return status;
}

static SparkStatus Mistral4KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{
	Mistral4State *state = (Mistral4State *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceKeepTensors keep;
	SparkDeviceStepTensors frame;
	SparkStatus status = SparkDeviceStageKeepTables(s, step, kept, &keep);
	if ( status != SPARK_STATUS_OK || step->tree == 0u || keep.moves == 0u )
		return status;
	status = SparkDeviceStageStepTables(s, step, &frame);
	for ( uint32_t i = 0u; i < M4_LAYERS && status == SPARK_STATUS_OK; i++ )
	{
		if ( SparkMistral4IsKvShared(i) != 0u ) continue;
		const uint32_t head_dim = SparkMistral4IsNope(i) != 0u ? kLatent : kSlot;
		SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame, state->layers[i].kv_slot);
		const SparkKvParams move = { .rows = keep.moves, .kv_heads = 1u, .head_dimension = head_dim,
			.value_dimension = kLatent, .page_slots = paged.page_slots,
			.pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages };
		paged.kv_heads = 1u;
		status = SparkOpsKvMove(s->ops, queue, &paged, keep.move_sources, keep.move_destinations, &move);
	}
	return status == SPARK_STATUS_OK
		? SparkDeviceStageKeepIndexKv(s, queue, step, kept, SPARK_MISTRAL4_MODEL_INDEX_LAYERS, kIdxDim) : status;
}

static const SparkDeviceStageSpec mistral4_device_spec = { sizeof(Mistral4State), 1u, Mistral4PreInit,
	Mistral4Shapes, Mistral4Configure,
	0, Mistral4ScratchSlices, Mistral4AfterReserve, Mistral4BindWeights, 0, 0 };
static SparkStatus Mistral4BindDevice(void *m, const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&mistral4_device_spec, m, w, g); }

static const uint32_t mistral4_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkMistral4DeviceStageModelAt, Mistral4, mistral4_1t, "sparkpipe_mistral4_device",
	"mistral-large-4",
	&mistral4_device_spec, mistral4_tp_degrees, SparkDeviceStageClose, Mistral4Step, Mistral4KeepRows,
		Mistral4BindDevice)
