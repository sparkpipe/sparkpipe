#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_ext.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_glm5_next_device_stage.h"
#include "sparkpipe/spark_glm5_next_family.h"
#include "sparkpipe/spark_glm53_flash_tp16_stage_model.h"

#define GD_ALIGNMENT 128u
#define GD_LAYERS SPARK_GLM5_NEXT_MODEL_LAYER_COUNT

static const uint32_t kHidden = SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION,
	kVocab = SPARK_GLM5_NEXT_MODEL_OUTPUT_VOCAB_COUNT, kKdaLayers = SPARK_GLM5_NEXT_MODEL_KDA_LAYER_COUNT,
	kMlaLayers = SPARK_GLM5_NEXT_MODEL_DSA_LAYER_COUNT;
static const uint32_t kKdaDim = SPARK_GLM5_NEXT_MODEL_KDA_HEAD_KEY_DIMENSION,
	kKdaRank = SPARK_GLM5_NEXT_MODEL_KDA_LOW_RANK_GATE_BOTTLENECK,
	kNope = SPARK_GLM5_NEXT_MODEL_MLA_QK_NOPE_HEAD_DIMENSION, kLatent = SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION;
static const uint32_t kValueDim = SPARK_GLM5_NEXT_MODEL_MLA_VALUE_HEAD_DIMENSION,
	kQueryLora = SPARK_GLM5_NEXT_MODEL_MLA_QUERY_A_DIMENSION, kExperts = SPARK_GLM5_NEXT_MODEL_MOE_EXPERT_COUNT,
	kTopK = SPARK_GLM5_NEXT_MODEL_MOE_TOP_K;
static const uint32_t kStreams = SPARK_GLM5_NEXT_MODEL_HC_MULT,
	kResidual = SPARK_GLM5_NEXT_MODEL_HC_MULT * SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION,
	kDenseKeys = SPARK_GLM5_NEXT_MODEL_INDEX_TOP_K, kIndexHeads = SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_COUNT;
static const uint32_t kIndexDim = SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_DIMENSION,
	kIndexQuery = SPARK_GLM5_NEXT_MODEL_INDEX_QUERY_DIMENSION, kPool = SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL,
	kSelectedPools = SPARK_GLM5_NEXT_MODEL_INDEX_POOL_SELECT_COUNT;
static const uint32_t kExpandedKeys = SPARK_GLM5_NEXT_MODEL_INDEX_OUTPUT_WIDTH,
	kScaleBlock = SPARK_GLM5_NEXT_MODEL_FP8_SCALE_BLOCK;
static const float kEpsilon = SPARK_GLM5_NEXT_MODEL_RMS_NORM_EPSILON;

typedef struct Glm5NextIndexer { SparkDeviceWeight query, key, gate, head;
	SparkTensor norm, norm_bias, ape;
	} Glm5NextIndexer;
typedef struct Glm5NextIndexScratch { SparkTensor query, key, gate, head, scores, pools, selected, partial;
	} Glm5NextIndexScratch;
typedef struct Glm5NextFrame { SparkDeviceStepTensors t;
	SparkDeviceQueue *queue;
	const struct Glm5NextLayer *layer;
	uint32_t sparse_rows;
	} Glm5NextFrame;

typedef struct Glm5NextLayer
{
	SparkDeviceHyper hyper[2];
	SparkTensor norm[2], router, router_bias;
	SparkDeviceChannelDeltaWeights delta;
	SparkDeviceLatentAttentionWeights attention;
	Glm5NextIndexer indexer;
	SparkDeviceFfnWeights ffn, shared;
	SparkDeviceExpertMatrix gate, up, down;
	uint32_t recurrent_index, kv_index;
} Glm5NextLayer;

typedef struct Glm5NextState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, score_stride;
	SparkDeviceChannelDeltaShape delta_shape;
	SparkDeviceLatentAttentionShape attention_shape;
	SparkDeviceLatentAttentionRope rope;
	SparkIndexerShape index_shape;
	Glm5NextLayer layers[GD_LAYERS];
	SparkTensor final_norm, streams, post, comb, mixed, normed, partial, shared_out, router_logits;
	SparkDeviceChannelDeltaScratch delta;
	SparkDeviceLatentAttentionScratch attention;
	Glm5NextIndexScratch index;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceExpertsScratch experts;
} Glm5NextState;

static uint32_t Glm5NextKdaHeads(const Glm5NextState *s) { return SPARK_GLM5_NEXT_MODEL_KDA_HEAD_COUNT /
	s->tp_degree; }
static uint32_t Glm5NextMlaHeads(const Glm5NextState *s) { return SPARK_GLM5_NEXT_MODEL_MLA_HEAD_COUNT /
	s->tp_degree; }
static uint32_t Glm5NextMoeRows(const Glm5NextState *s) { return SPARK_GLM5_NEXT_MODEL_MOE_INTERMEDIATE_DIMENSION /
	s->tp_degree; }
static uint32_t Glm5NextDenseRows(
	const Glm5NextState *s) { return SPARK_GLM5_NEXT_MODEL_DENSE_INTERMEDIATE_DIMENSION / s->tp_degree; }
static bool Glm5NextIsKda(uint32_t layer) { return SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(layer); }
static bool Glm5NextIsRouted(uint32_t layer) { return layer >= SPARK_GLM5_NEXT_MODEL_FIRST_ROUTED_LAYER; }
static bool Glm5NextSparse(uint32_t position) { return position >= kDenseKeys; }
SDS_PRE_INIT_U32(Glm5NextPreInit, Glm5NextState, tp_degree)

static SparkHcParams Glm5NextHcParams(const Glm5NextFrame *f)
{ return (SparkHcParams){ .rows = f->t.rows, .streams = kStreams, .width = kHidden, .mixes = SPARK_HC_COMB_MIXES,
	.norm_epsilon = kEpsilon, .hc_epsilon = SPARK_GLM5_NEXT_MODEL_HC_EPSILON, .post_magnitude = 2.0f,
	.iterations = SPARK_GLM5_NEXT_MODEL_HC_SINKHORN_ITERATIONS }; }

static void Glm5NextShapes(void *raw)
{
	Glm5NextState *state = (Glm5NextState *)raw;
	state->index_shape = (SparkIndexerShape){ .heads = kIndexHeads, .head_dimension = kIndexDim,
		.key_norm = SPARK_INDEXER_NORM_LAYER,
		.key_norm_epsilon = SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON,
			.score_scale = SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE,
		.topk = kSelectedPools, .key_ratio = kPool, .query_stride = kIndexQuery, .weight_stride = kIndexHeads,
		.weight_scale = SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, .key_stride = kIndexDim,
			.gate_stride = kIndexDim };
	state->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_glm53_flash_device", .hidden = kHidden,
		.vocab = kVocab,
		.layers = GD_LAYERS, .kv_layers = kMlaLayers, .kv_heads = 1u, .kv_head_dimension = kLatent,
			.pack_alignment = GD_ALIGNMENT,
		.epsilon = kEpsilon, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u, .index_layers = kMlaLayers,
		.index_page_bytes = (uint64_t)SPARK_DEVICE_RUNNER_PAGE_SLOTS * SparkIndexerSlotPitch(&state->index_shape,
			1u) * sizeof(uint16_t) };
	state->delta_shape = (SparkDeviceChannelDeltaShape){ .heads = Glm5NextKdaHeads(state), .dimension = kKdaDim,
		.conv_taps = SPARK_GLM5_NEXT_MODEL_KDA_CONV_KERNEL, .low_rank = kKdaRank, .epsilon = kEpsilon,
			.l2_epsilon = 1e-6f,
		.minimum_log_decay = SPARK_GLM5_NEXT_MODEL_KDA_GATE_LOWER_BOUND, .beta_mode = SPARK_DELTA_BETA_ROUNDED,
			.norm_f32 = 1u };
	state->attention_shape = (SparkDeviceLatentAttentionShape){ .heads = SPARK_GLM5_NEXT_MODEL_MLA_HEAD_COUNT,
		.nope = kNope,
		.rope = SPARK_GLM5_NEXT_MODEL_MLA_QK_ROPE_HEAD_DIMENSION, .latent = kLatent, .value_dimension = kValueDim,
		.rope_theta = 1.0f, .epsilon = kEpsilon, .scale = SPARK_GLM5_NEXT_MODEL_MLA_QK_SCALE,
			.query_lora = kQueryLora,
			.norm_bf16 = 1u };
}

static uint32_t Glm5NextAppendIdx(Glm5NextState *st, SparkDeviceStageSlice *slices, uint32_t c)
{
	SparkDeviceStage *s = &st->base.stage;
	const uint64_t r = s->max_rows;
	st->score_stride = SparkIndexerScoreStride(s->max_positions / kPool);
	const SparkDeviceStageSlice idx[] = {
		{ r * kIndexQuery * 2u, &st->index.query }, { r * kIndexDim * 2u, &st->index.key },
		{ r * kIndexDim * 2u, &st->index.gate }, { r * kIndexHeads * 2u, &st->index.head },
		{ SparkIndexerScoreBytes(s->max_rows, st->score_stride), &st->index.scores },
		{ SparkIndexerSelectedBytes(s->max_rows, kSelectedPools), &st->index.pools },
		{ SparkIndexerSelectedBytes(s->max_rows, kExpandedKeys), &st->index.selected },
		{ SparkIndexerAttentionScratchBytes(s->max_rows, Glm5NextMlaHeads(st), kLatent, kExpandedKeys),
			&st->index.partial }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, c, idx);
}

static uint32_t Glm5NextScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Glm5NextState *st = (Glm5NextState *)raw;
	SparkDeviceStage *s = &st->base.stage;
	const uint32_t kh = Glm5NextKdaHeads(st), mh = Glm5NextMlaHeads(st), moe = Glm5NextMoeRows(st);
	const uint64_t r = s->max_rows, H = kHidden, hb = r * H * 2u,
		ffn = SparkDeviceStageMax(Glm5NextDenseRows(st), moe);
	const SparkDeviceStageSlice pre[] = {
		{ r * kResidual * 2u, &st->streams }, { r * kStreams * sizeof(float), &st->post },
		{ r * kStreams * kStreams * sizeof(float), &st->comb },
		{ hb, &st->mixed }, { hb, &st->normed }, { hb, &st->partial }, { hb, &st->shared_out },
		{ r * kExperts * sizeof(float), &st->router_logits }
	};
	const SdsLatentScratchReq lr = { s, mh, kQueryLora, kNope, kLatent, kValueDim, kLatent, 0u, 0u, &st->attention };
	const uint64_t dq = SparkDeviceStageMax(2u * ffn, SparkDeviceStageMax((uint64_t)kQueryLora,
		SparkDeviceStageMax((uint64_t)mh * kNope, SparkDeviceStageMax(3u * (uint64_t)kh * kKdaDim, H))));
	const SparkDeviceStageSlice post[] = {
		{ r * 4u * ffn, &st->ffn_scratch.gate_up }, { r * 2u * ffn, &st->ffn_scratch.act },
		{ dq * SparkDeviceStageMax(H, (uint64_t)kQueryLora) * 2u, &s->dequant }
	};
	uint32_t c = SdsAppendLatentScratch(&lr, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, pre));
	c = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, Glm5NextAppendIdx(st, slices, c), post);
	c = SparkDeviceStageAppendChannelDeltaScratch(s, &st->delta_shape, kKdaLayers,
		SparkDeviceStageMax(kKdaRank, 64u), &st->delta, slices, c);
	return SparkDeviceStageAppendRoutedScratch(&st->experts, r * kTopK, moe, H, slices, c);
}
static uint32_t Glm5NextRecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const Glm5NextState *s = (const Glm5NextState *)raw;
	pools[0] = (SparkDeviceStageRecurrentPlan){ kKdaLayers, SparkDeviceChannelDeltaStateBytes(&s->delta_shape) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ kKdaLayers, SparkDeviceChannelDeltaWindowBytes(&s->delta_shape) };
	return SPARK_DEVICE_GATED_DELTA_POOLS;
}

static SparkStatus Glm5NextConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Glm5NextState *s = (Glm5NextState *)raw;
	const uint32_t moe = Glm5NextMoeRows(s);
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", kHidden }, { "layers", GD_LAYERS }, { "vocab", kVocab },
		{ "vocab_rows", SparkCeilDivU32(kVocab, s->tp_degree) },
		{ "experts", kExperts }, { "local_experts", kExperts }, { "top_k", kTopK }, { "ffn_rows",
			Glm5NextDenseRows(s) },
			{ "shared_rows", moe }, { "moe_rows", moe } };
	return SparkDeviceStageExpectConfig(&s->base.stage, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static SparkStatus Glm5NextAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	Glm5NextState *s = (Glm5NextState *)raw;
	(void)request;
	if ( SparkIndexerExpandWidth(&s->index_shape) != kExpandedKeys ) return SparkDeviceStageRefuse(&s->base.stage,
		SPARK_STATUS_INVALID_ARGUMENT, "the expanded selection holds every selected pool and the open pool");
	SparkDeviceLatentAttentionRopePrepare(&s->attention_shape, Glm5NextMlaHeads(s), &s->rope);
	return SPARK_STATUS_OK;
}

static SparkStatus Glm5NextBindIndexer(
	Glm5NextState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index, Glm5NextIndexer *idx)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t nb = (uint64_t)kIndexDim * sizeof(float);
	const SdsWeightSpec ws[4] = {
		{ "index_q", kIndexQuery, kQueryLora, &idx->query }, { "index_k", kIndexDim, kHidden, &idx->key },
		{ "index_gate", kIndexDim, kHidden, &idx->gate }, { "index_head", kIndexHeads, kHidden, &idx->head }
	};
	const SdsTensorSpec ts[3] = {
		{ "index_norm", "f32", nb, &idx->norm }, { "index_norm_bias", "f32", nb, &idx->norm_bias },
		{ "index_ape", "f32", (uint64_t)kPool * nb, &idx->ape }
	};
	SparkStatus st = SdsBindLayerWeights(s, weights, index, ws, 4u);
	SPARK_TRY(st, SdsBindLayerTensors(s, weights, index, ts, 3u));
	SPARK_TRY(st, SparkDeviceStageNoteKvRead(s, 0u, s->shape->index_page_bytes / SPARK_DEVICE_RUNNER_PAGE_SLOTS));
	return st;
}
static SparkStatus Glm5NextBindRouted(
	Glm5NextState *state, const SparkStageRunnerDeviceWeights *weights, uint32_t index, SparkStatus status)
{
	SparkDeviceStage *s = &state->base.stage;
	Glm5NextLayer *l = &state->layers[index];
	const uint32_t moe = Glm5NextMoeRows(state);
	const SdsTensorSpec rs[2] = {
		{ "router", "bf16", (uint64_t)kExperts * kHidden * 2u, &l->router },
		{ "router_bias", "f32", (uint64_t)kExperts * sizeof(float), &l->router_bias }
	};
	SPARK_TRY(status, SdsBindLayerTensors(s, weights, index, rs, 2u));
	const SdsTripletReq tr = {
		s, weights, index, kExperts, kTopK, kHidden, moe, kScaleBlock, SDS_EXP_FP8_UNDER,
		"moe_w1", "moe_w3", "moe_w2", 0, 0, 0, &l->gate, &l->up, &l->down
	};
	SPARK_TRY(status, SdsBindTriplet(&tr));
	SPARK_TRY(status, SparkDeviceFfnBindNamed(s, weights, index, "shared_gate_up", "shared_down", moe, &l->shared));
	return status;
}


static SparkStatus Glm5NextBindLayer(void *raw, const SparkStageRunnerDeviceWeights *weights, uint32_t index,
	SdsLayerSlots *slots)
{
	Glm5NextState *state = (Glm5NextState *)raw;
	uint32_t *recurrent = &slots->first;
	uint32_t *kv = &slots->second;
	SparkDeviceStage *s = &state->base.stage;
	Glm5NextLayer *l = &state->layers[index];
	SparkStatus status = SparkDeviceStageBindLayerHyper(s, weights, index, "attn_hc", "_", SPARK_HC_COMB_MIXES,
		kResidual, SPARK_GLM5_NEXT_MODEL_HC_SCALE_COUNT, &l->hyper[GLM5_NEXT_ATTENTION_PART]);
	SPARK_TRY(status, SparkDeviceStageBindLayerHyper(s, weights, index, "ffn_hc", "_", SPARK_HC_COMB_MIXES, kResidual,
		SPARK_GLM5_NEXT_MODEL_HC_SCALE_COUNT, &l->hyper[GLM5_NEXT_FFN_PART]));
	const SdsTensorSpec ns[2] = {
		{ "attn_norm", "bf16", (uint64_t)kHidden * 2u, &l->norm[GLM5_NEXT_ATTENTION_PART] },
		{ "post_norm", "bf16", (uint64_t)kHidden * 2u, &l->norm[GLM5_NEXT_FFN_PART] }
	};
	SPARK_TRY(status, SdsBindLayerTensors(s, weights, index, ns, 2u));
	if ( status == SPARK_STATUS_OK && Glm5NextIsKda(index) )
	{
		l->recurrent_index = (*recurrent)++;
		status = SparkDeviceChannelDeltaBind(s, weights, index, &state->delta_shape, &l->delta);
	}
	else if ( status == SPARK_STATUS_OK )
	{
		l->kv_index = (*kv)++;
		status = SparkDeviceLatentAttentionBind(s, weights, index, &state->attention_shape, &l->attention);
		SPARK_TRY(status, Glm5NextBindIndexer(state, weights, index, &l->indexer));
	}
	if ( status == SPARK_STATUS_OK && !Glm5NextIsRouted(index) ) return SparkDeviceFfnBind(s, weights, index,
		Glm5NextDenseRows(state), &l->ffn);
	return Glm5NextBindRouted(state, weights, index, status);
}
static SparkStatus Glm5NextBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	Glm5NextState *state = (Glm5NextState *)raw;
	const SdsBindPlan plan = {
		&state->base.stage, weights, "final_norm", "bf16",
		(uint64_t)kHidden * 2u, &state->final_norm,
		GD_LAYERS, state, Glm5NextBindLayer
	};
	return SdsBindModelLayers(&plan);
}

static SparkStatus Glm5NextBegin(Glm5NextState *state, const SparkStageRunnerStep *step, void *queue,
	Glm5NextFrame *frame)
{
	*frame = (Glm5NextFrame){ .queue = (SparkDeviceQueue *)queue };
	SparkStatus status = SparkDeviceStageStepTables(&state->base.stage, step, &frame->t);
	if ( status == SPARK_STATUS_OK && frame->t.host_positions == 0 ) return SparkDeviceStageRefuse(&state->base.stage,
		SPARK_STATUS_INVALID_ARGUMENT, "the indexer needs the step's host positions");
	for ( uint32_t row = 0u; status == SPARK_STATUS_OK &&
		row < frame->t.rows; row++ )
	{
		frame->sparse_rows += Glm5NextSparse(frame->t.host_positions[row]) ? 1u : 0u;
	}
	if ( status == SPARK_STATUS_OK && frame->sparse_rows != 0u && frame->t.tree != 0u )
		return SparkDeviceStageRefuse(&state->base.stage, SPARK_STATUS_INVALID_ARGUMENT,
			"a tree frame attends densely: every row must see at most the indexer's selected keys");
	return status;
}

static SparkStatus Glm5NextHyperNorm(Glm5NextState *state, const Glm5NextFrame *frame, Glm5NextPart part)
{
	const SparkDeviceHyper *h = &frame->layer->hyper[part];
	const SparkHcParams params = Glm5NextHcParams(frame);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame->t.rows, kHidden, kEpsilon);
	SparkStatus status = SparkOpsHcSite(state->base.stage.ops, frame->queue, state->streams, h->fn, h->base, h->scale,
		state->post, state->comb, state->mixed, &params);
	SPARK_TRY(status, SparkOpsRmsNormBf16(state->base.stage.ops, frame->queue, state->mixed, frame->layer->norm[part],
		state->normed, &norm));
	return status;
}

static SparkStatus Glm5NextIndexSelect(Glm5NextState *state, const Glm5NextFrame *frame,
	const SparkIndexerCache *cache)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->queue;
	const Glm5NextIndexer *idx = &frame->layer->indexer;
	const uint32_t rows = frame->t.rows;
	SparkStatus status = SparkDeviceLinearWeight(s, q, state->attention.query_lora, kQueryLora, &idx->query,
		state->index.query, kIndexQuery, rows, kQueryLora, kIndexQuery);
	SPARK_TRY(status, SparkDeviceLinearWeight(s, q, state->normed, kHidden, &idx->head,
		state->index.head, kIndexHeads,
		rows, kHidden, kIndexHeads));
	SPARK_TRY(status, SparkIndexerScorePooled(s->ops, q, cache, state->index.query, state->index.head, idx->ape,
		frame->t.sequence_of_row, frame->t.positions, state->index.scores, &state->index_shape, rows,
		state->score_stride));
	SPARK_TRY(status, SparkIndexerTopk(s->ops, q, state->index.scores, state->index.pools, rows, state->score_stride,
		kSelectedPools));
	SPARK_TRY(status, SparkIndexerExpandPools(s->ops, q, state->index.pools, frame->t.positions,
		state->index.selected,
		&state->index_shape, rows, kExpandedKeys));
	return status;
}

static SparkStatus Glm5NextAttend(Glm5NextState *state, const Glm5NextFrame *frame)
{
	SparkDeviceStage *s = &state->base.stage;
	const SparkDeviceLatentSelection sel = { .sparse = 1u, .selected = state->index.selected, .topk = kExpandedKeys,
		.key_ratio = 1u };
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t first = 0u, row = 1u; status == SPARK_STATUS_OK && row <= frame->t.rows; row++ )
	{
		const bool sparse = Glm5NextSparse(frame->t.host_positions[first]);
		if ( row < frame->t.rows && Glm5NextSparse(frame->t.host_positions[row]) == sparse ) continue;
		status = sparse ? SparkDeviceLatentAttentionAttendSelected(s, frame->queue,
			&state->attention_shape, &frame->t,
			&frame->layer->attention, frame->layer->kv_index, &state->attention, &sel, state->index.partial, first,
			row - first) :
			SparkDeviceLatentAttentionAttend(s, frame->queue, &state->attention_shape, &frame->t,
				&frame->layer->attention,
				frame->layer->kv_index, &state->attention, first, row - first);
		first = row;
	}
	return status;
}

static SparkStatus Glm5NextAttention(Glm5NextState *state, const Glm5NextFrame *frame)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->queue;
	const Glm5NextIndexer *idx = &frame->layer->indexer;
	const uint32_t rows = frame->t.rows;
	SparkIndexerCache cache = SparkDeviceStageIndexCache(s, frame->layer->kv_index);
	cache.slot_pitch = SparkIndexerSlotPitch(&state->index_shape, 1u);
	SparkStatus status = SparkDeviceLatentAttentionProject(s, q, &state->attention_shape, &state->rope, &frame->t,
		&frame->layer->attention, frame->layer->kv_index, &state->attention, state->normed);
	SPARK_TRY(status, SparkDeviceLinearWeight(s, q, state->normed, kHidden, &idx->key, state->index.key, kIndexDim,
		rows, kHidden, kIndexDim));
	SPARK_TRY(status, SparkDeviceLinearWeight(s, q, state->normed, kHidden, &idx->gate, state->index.gate, kIndexDim,
		rows, kHidden, kIndexDim));
	SPARK_TRY(status, SparkIndexerStoreGatedKeys(s->ops, q, &cache, state->index.key, state->index.gate, &idx->norm,
		&idx->norm_bias, 0, frame->t.sequence_of_row, frame->t.positions, frame->t.positions, &state->index_shape,
		rows));
	if ( frame->sparse_rows != 0u ) SPARK_TRY(status, Glm5NextIndexSelect(state, frame, &cache));
	SPARK_TRY(status, frame->sparse_rows == 0u ? SparkDeviceLatentAttentionAttend(s, q, &state->attention_shape,
		&frame->t, &frame->layer->attention, frame->layer->kv_index, &state->attention, 0u,
			rows) : Glm5NextAttend(state,
		frame));
	SPARK_TRY(status, SparkDeviceLatentAttentionOutput(s, q, &state->attention_shape, &frame->t,
		&frame->layer->attention, &state->attention, state->partial));
	return status;
}

static SparkStatus Glm5NextHyperPost(Glm5NextState *state, const Glm5NextFrame *frame, uint32_t layer,
	Glm5NextPart part)
{
	const SparkHcParams params = Glm5NextHcParams(frame);
	SparkStatus status = SparkOpsHcPostComb(state->base.stage.ops, frame->queue, state->streams, state->post,
		state->comb, state->partial, &params);
	if ( status != SPARK_STATUS_OK || part != GLM5_NEXT_FFN_PART ) return status;
	SparkDeviceStageLayerDone(&state->base.stage, layer);
	return SparkDeviceStageDumpRows(&state->base.stage, frame->queue, &frame->t, state->streams, kResidual, layer);
}

static SparkStatus Glm5NextRoutedMlp(Glm5NextState *st, const Glm5NextFrame *f)
{
	const Glm5NextLayer *w = f->layer;
	const SdsSharedMoeReq req = {
		&st->base.stage, f->queue, &f->t, st->normed, st->partial, st->shared_out,
		w->router, w->router_bias, st->router_logits, &st->experts, &st->ffn_scratch,
		&w->gate, &w->up, &w->down, &w->shared, kHidden, kExperts, kTopK, Glm5NextMoeRows(st),
		st->tp_degree, SPARK_GATED_SILU_GATE_LIMIT, 0u, 0u,
		SPARK_GLM5_NEXT_MODEL_MOE_ROUTED_SCALING_FACTOR, SPARK_GLM5_NEXT_MODEL_SWIGLU_LIMIT
	};
	return SdsRunSharedMoe(&req);
}

static SparkStatus Glm5NextPartStep(Glm5NextState *st, const Glm5NextFrame *f, uint32_t i, Glm5NextPart part)
{
	SparkDeviceStage *s = &st->base.stage;
	SparkStatus status = Glm5NextHyperNorm(st, f, part);
	if ( part == GLM5_NEXT_ATTENTION_PART ) {
		SPARK_TRY(status, Glm5NextIsKda(i)
			? SparkDeviceChannelDelta(s, f->queue, &st->delta_shape, &f->t, &f->layer->delta,
				f->layer->recurrent_index, &st->delta, st->normed, st->partial)
			: Glm5NextAttention(st, f));
	} else {
		SPARK_TRY(status, Glm5NextIsRouted(i)
			? Glm5NextRoutedMlp(st, f)
			: SparkDeviceGatedFfn(s, f->queue, Glm5NextDenseRows(st), SPARK_GATED_SILU_GATE_LIMIT,
				SPARK_GLM5_NEXT_MODEL_SWIGLU_LIMIT, &f->t, &f->layer->ffn, &st->ffn_scratch, st->normed,
					st->partial));
	}
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, f->queue, st->partial, f->t.rows));
	SPARK_TRY(status, Glm5NextHyperPost(st, f, i, part));
	return status;
}

static SparkStatus Glm5NextStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Glm5NextState *state = (Glm5NextState *)model;
	SparkDeviceStage *s = &state->base.stage;
	Glm5NextFrame frame;
	SparkStatus status = Glm5NextBegin(state, step, queue, &frame);
	SPARK_TRY(status, SparkDeviceStageHyperExpand(
		s, frame.queue, frame.t.hidden, state->streams, frame.t.rows, kStreams, kHidden));
	for ( uint32_t i = 0u; i < GD_LAYERS && status == SPARK_STATUS_OK; i++ ) {
		frame.layer = &state->layers[i];
		status = Glm5NextPartStep(state, &frame, i, GLM5_NEXT_ATTENTION_PART);
		SPARK_TRY(status, Glm5NextPartStep(state, &frame, i, GLM5_NEXT_FFN_PART));
	}
	if ( status == SPARK_STATUS_OK ) {
		const SparkHcParams params = Glm5NextHcParams(&frame);
		const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, kHidden, kEpsilon);
		status = SparkOpsStreamMean(s->ops, frame.queue, state->streams, state->mixed, &params);
		SPARK_TRY(status, SparkOpsRmsNormBf16(s->ops, frame.queue, state->mixed, state->final_norm,
			frame.t.hidden, &norm));
	}
	return status;
}
static SparkStatus Glm5NextKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue)
{
	Glm5NextState *state = (Glm5NextState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = (SparkDeviceQueue *)queue;
	SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageKeepTables(s, step, kept, &keep);
	for ( uint32_t i = 0u; i < GD_LAYERS && status == SPARK_STATUS_OK; i++ )
		if ( Glm5NextIsKda(i) )
			status = SparkDeviceChannelDeltaKeep(s, q, &state->delta_shape, &keep, &state->layers[i].delta,
				state->layers[i].recurrent_index, &state->delta);
	SPARK_TRY(status, SparkDeviceStageKeepIndexKv(s, q, step, kept, kMlaLayers,
		SparkIndexerSlotPitch(&state->index_shape, 1u)));
	return status;
}

SDS_SPEC_AND_BIND(glm5_next_device_spec, Glm5NextBindDevice, Glm5NextState, 0u, Glm5NextPreInit,
	Glm5NextShapes, Glm5NextConfigure, Glm5NextRecurrentPools, Glm5NextScratchSlices,
	Glm5NextAfterReserve, Glm5NextBindWeights)
SDS_DEFINE_TP4_U32(SparkGlm53FlashDeviceStageModelAt, Glm5Next, flash, "sparkpipe_glm53_flash_device",
	"glm-5.3-flash", glm5_next_device_spec, Glm5NextStep, Glm5NextKeepRows, Glm5NextBindDevice)
SDS_DEFINE_TP4_U32(SparkSage21FlashDeviceStageModelAt, Glm5Next, sage21, "sparkpipe_sage21_flash_device",
	"sage-s2.1-flash", glm5_next_device_spec, Glm5NextStep, Glm5NextKeepRows, Glm5NextBindDevice)
