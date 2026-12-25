#include "inference/runner/device_stage_c.h"
#include "qwen38_stage_helpers.h"

_Static_assert(QD_INDEX_WINDOW_POOL == QD_PLE_HISTORY_POOL + 1u,
	"the index key window follows the n-gram pools");
_Static_assert(SPARK_DEVICE_RUNNER_PAGE_SLOTS % QD_INDEX_RATIO == 0u,
	"a KV page holds whole index blocks");

static void QdPreInit(void *raw, const void *variant)
{
	((QdState *)raw)->v = (const QdVariant *)variant;
}

static uint32_t QdTreeVerify(const void *raw)
{
	const QdVariant *v = ((const QdState *)raw)->v;
	return v->ple == 0u && v->indexer == 0u ? 1u : 0u;
}

static void QdAfterAllocate(void *raw)
{
	QdState *s = (QdState *)raw;
	s->attention.qkv = s->delta.mix;
	s->attention.gated = s->delta.gated;
}

static SparkStatus QdAfterReserve(void *raw, const SparkStageRunnerModelOpen *r)
{
	QdState *s = (QdState *)raw;
	(void)r;
	SparkDeviceAttentionRopePrepare(&s->attention_shape, &s->rope);
	return SPARK_STATUS_OK;
}

static SparkTensor QdIndexKeep(const QdState *s, uint32_t kv)
{
	const uint64_t b = (uint64_t)s->base.stage.verify_rows * QD_INDEX_WIDTH * 2u;
	return SparkTensorSlice(s->index_keep, (uint64_t)kv * b, b);
}

static void QdShapes(void *raw)
{
	QdState *state = (QdState *)raw;
	const QdVariant *v = state->v;
	const uint64_t idx_page = v->indexer != 0u
		? (uint64_t)(SPARK_DEVICE_RUNNER_PAGE_SLOTS / QD_INDEX_RATIO) * QD_INDEX_DIM * 2u
		: 0u;
	state->base.shape = (SparkDeviceStageShape){
		.tag = v->tag, .hidden = v->hidden, .vocab = v->vocab, .layers = v->layers,
		.kv_layers = QdAttnLayers(v),
		.index_layers = v->indexer != 0u ? QdAttnLayers(v) : 0u,
		.index_page_bytes = idx_page, .kv_heads = v->kv_heads,
		.kv_head_dimension = QD_HEAD_DIM, .pack_alignment = QH_PACK_ALIGNMENT,
		.epsilon = QH_EPSILON, .projection = SPARK_PROJECTION_ROW_TILES,
		.prenormed_head = QdIsHyper(v) ? 1u : 0u, .tied_head = v->tied_head
	};
	state->delta_shape = (SparkDeviceGatedDeltaShape){
		.key_heads = QD_GDN_KEY_HEADS / v->tp_degree,
		.value_heads = v->gdn_value_heads / v->tp_degree,
		.key_dimension = QH_KEY_DIM, .value_dimension = QH_VALUE_DIM,
		.conv_taps = QH_CONV, .epsilon = QH_EPSILON,
		.sigmoid_gate = v->gdn_sigmoid_gate
	};
	state->attention_shape = (SparkDeviceAttentionShape){
		.heads = v->heads, .kv_heads = v->kv_heads, .head_dimension = QD_HEAD_DIM,
		.rope_dimension = QD_ROPE_DIM, .rope_theta = QD_ROPE_THETA,
		.rope_rounding = v->rope_rounded_terms != 0u
			? SPARK_ROPE_ROUNDING_TERMS
			: SPARK_ROPE_ROUNDING_FP32,
		.epsilon = QH_EPSILON, .scale = (float)(1.0 / sqrt((double)QD_HEAD_DIM)),
		.output_gate = SPARK_ATTENTION_GATE_SIGMOID_BF16
	};
	if ( v->indexer == 0u )
	{
		return;
	}
	state->index_shape = (SparkIndexerShape){
		.heads = QD_INDEX_HEADS, .head_dimension = QD_INDEX_DIM,
		.key_norm = SPARK_INDEXER_NORM_RMS, .key_norm_epsilon = QH_EPSILON,
		.score_scale = (float)(1.0 / sqrt((double)QD_INDEX_DIM)),
		.topk = QD_INDEX_BLOCKS, .key_ratio = QD_INDEX_RATIO,
		.query_stride = QD_INDEX_HEADS * QD_INDEX_DIM, .weight_f32 = 1u,
		.weight_shared = 1u, .heads_in_order = 1u, .key_stride = QD_INDEX_WIDTH
	};
	state->index_store_shape = state->index_shape;
	state->index_store_shape.key_stride = QD_INDEX_DIM;
	QdIndexRope(&state->index_query_rope, QD_INDEX_HEADS, QD_INDEX_WIDTH, QD_INDEX_HEADS * QD_INDEX_DIM);
	QdIndexRope(&state->index_key_rope, 1u, QD_INDEX_DIM, QD_INDEX_DIM);
}

static uint32_t QdScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	QdState *state = (QdState *)raw;
	const QdVariant *v = state->v;
	const uint64_t rows = state->base.stage.max_rows;
	uint32_t count = QdAppendBaseSlices(state, slices);
	count = QdAppendExtraSlices(state, slices, count);
	if ( v->moe == 0u )
	{
		return count;
	}
	return SparkDeviceStageAppendRoutedScratch(
		&state->experts, rows * v->top_k, v->moe_inter, v->hidden, slices, count);
}

static uint32_t QdRecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const QdState *s = (const QdState *)raw;
	const QdVariant *v = s->v;
	pools[0] = (SparkDeviceStageRecurrentPlan){
		QdGdnLayers(v), SparkDeviceGatedDeltaStateBytes(&s->delta_shape)
	};
	pools[1] = (SparkDeviceStageRecurrentPlan){
		QdGdnLayers(v), SparkDeviceGatedDeltaWindowBytes(&s->delta_shape)
	};
	pools[2] = (SparkDeviceStageRecurrentPlan){
		1u, (uint64_t)QdResidual(v) * SPARK_CONV_SPAN(QD_PLE_CONV, QD_PLE_DILATION) * 2u
	};
	pools[3] = (SparkDeviceStageRecurrentPlan){ 1u, QD_PLE_HISTORY * sizeof(int32_t) };
	pools[4] = (SparkDeviceStageRecurrentPlan){
		QdAttnLayers(v),
		v->indexer != 0u ? SparkIndexerPoolWindowBytes(&s->index_shape) : 0u
	};
	if ( v->indexer != 0u )
	{
		return 5u;
	}
	return v->ple != 0u ? 4u : SPARK_DEVICE_GATED_DELTA_POOLS;
}

static SparkStatus QdConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	QdState *state = (QdState *)raw;
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const SparkDeviceStageConfigValue config[] = {
		{ "hidden", v->hidden }, { "layers", v->layers },
		{ "vocab_rows", SparkCeilDivU32(v->vocab, v->tp_degree) }
	};
	const SparkDeviceStageConfigValue moe[] = {
		{ "experts", v->experts }, { "local_experts", v->local_experts },
		{ "top_k", v->top_k }, { "moe_inter", v->moe_inter }
	};
	const SparkDeviceStageConfigValue hyper[] = {
		{ "hc_streams", v->streams }, { "hc_lowrank", v->hc_low_rank },
		{ "index_heads", QD_INDEX_HEADS }, { "index_dim", QD_INDEX_DIM },
		{ "index_budget", QD_INDEX_BUDGET }, { "index_ratio", QD_INDEX_RATIO },
		{ "ple_table_first", 0u }
	};
	const SparkDeviceStageConfigValue windows[] = { { "attn_rank_heads", 0u } };
	SparkStatus status = SPARK_STATUS_OK;
	(void)request;
	if ( v->moe != 0u )
	{
		if ( SparkNamedPackConfigU32(&s->pack, "shared_rows", &state->shared_rows) != SPARK_STATUS_OK )
		{
			status = SparkDeviceStageRefuse(
				s, SPARK_STATUS_PARSE_ERROR, "the pack configuration lacks shared_rows");
		}
		SPARK_TRY(status, SparkDeviceStageExpectConfig(s, moe, QD_COUNT(moe)));
	}
	else
	{
		SparkNamedPackEntry entry;
		if ( SparkNamedPackConfigU32(&s->pack, "ffn_rows", &state->ffn) != SPARK_STATUS_OK )
		{
			status = SparkDeviceStageRefuse(
				s, SPARK_STATUS_PARSE_ERROR, "the pack configuration lacks ffn_rows");
		}
		else
		{
			const bool is_fp8 = SparkNamedPackEntryLoad(&s->pack, "layers.0.ffn_gate_up", &entry) == SPARK_STATUS_OK
				&& strcmp(entry.kind, "fp8_e4m3") == 0;
			state->fp8 = is_fp8 ? 1u : 0u;
		}
	}
	if ( QdIsHyper(v) )
	{
		SPARK_TRY(status, SparkDeviceStageExpectConfig(s, hyper, QD_COUNT(hyper)));
	}
	if ( v->rank_heads != 0u && v->tp_degree > 1u )
	{
		SPARK_TRY(status, SparkDeviceStageExpectConfig(s, windows, QD_COUNT(windows)));
	}
	SPARK_TRY(status, SparkDeviceStageExpectConfig(s, config, QD_COUNT(config)));
	if ( v->indexer != 0u && status == SPARK_STATUS_OK )
	{
		state->index_score_stride = SparkIndexerScoreStride(s->max_positions / QD_INDEX_RATIO);
	}
	return status;
}

static SparkStatus QdBindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	QdState *state = (QdState *)raw;
	uint32_t recurrent = 0u;
	uint32_t attention = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < state->v->layers && status == SPARK_STATUS_OK; i++ )
	{
		status = QdBindLayer(state, weights, i);
		if ( QdIsAttn(i) )
		{
			state->layers[i].kv_index = attention++;
		}
		else
		{
			state->layers[i].recurrent_index = recurrent++;
		}
	}
	if ( state->v->ple != 0u )
	{
		SPARK_TRY(status, QdBindPle(state, weights));
	}
	return status;
}

static SparkStatus QdIndexPool(
	QdState *s,
	SparkDeviceQueue *q,
	const SparkOpsSequences *seq,
	uint32_t kv,
	uint32_t rows)
{
	const uint64_t off = (uint64_t)QD_INDEX_HEADS * QD_INDEX_DIM * 2u;
	return SparkIndexerPoolKeys(
		s->base.stage.ops, q,
		SparkDeviceStageRecurrent(&s->base.stage, QD_INDEX_WINDOW_POOL, kv),
		seq, SparkTensorSlice(s->index_qk, off, s->index_qk.bytes - off),
		s->index_pooled, &s->index_shape, rows);
}

static SparkStatus QdIndex(QdState *state, const QdFrame *frame, const QdLayer *layer)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceOps *ops = s->ops;
	SparkDeviceQueue *q = frame->base.queue;
	const SparkDeviceStepTensors *t = &frame->base.t;
	const uint32_t rows = t->rows;
	SparkIndexerCache cache = SparkDeviceStageIndexCache(s, layer->kv_index);
	const SparkCompressParams blocks = { .rows = rows, .ratio = QD_INDEX_RATIO };
	SparkHeadRopeParams query = state->index_query_rope;
	cache.page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS / QD_INDEX_RATIO;
	query.rows = rows;
	SparkStatus status = SparkDeviceLinear(
		s, q, state->normed, state->v->hidden, layer->index_qk,
		state->index_qk, QD_INDEX_WIDTH, rows, state->v->hidden, QD_INDEX_WIDTH);
	if ( t->sequences.commit == 0u )
	{
		SPARK_TRY(status, SparkOpsGather(
			ops, q, state->index_qk, t->row_identity,
			QdIndexKeep(state, layer->kv_index), rows, QD_INDEX_WIDTH, rows));
	}
	SPARK_TRY(status, QdIndexPool(state, q, &t->sequences, layer->kv_index, rows));
	SPARK_TRY(status, SparkOpsCompressedPositions(
		ops, q, t->positions, state->index_store, state->index_rope, state->index_last, &blocks));
	SPARK_TRY(status, SparkIndexerStoreKeys(
		ops, q, &cache, state->index_pooled, &layer->index_k_norm, 0,
		&state->index_key_rope, t->sequence_of_row, state->index_rope,
		state->index_store, &state->index_store_shape, rows));
	if ( status != SPARK_STATUS_OK || frame->sparse == 0u )
	{
		return status;
	}
	status = SparkOpsHeadRmsNormRope(
		ops, q, state->index_qk, layer->index_q_norm, t->positions, state->index_query, &query);
	SPARK_TRY(status, SparkIndexerSelect(
		ops, q, &cache, state->index_query, SparkDeviceStageUnitScale(s),
		t->sequence_of_row, t->positions, state->index_scores, state->index_selected,
		&state->index_shape, rows, state->index_score_stride));
	SPARK_TRY(status, SparkIndexerExpandPools(
		ops, q, state->index_selected, t->positions, state->index_expanded,
		&state->index_shape, rows, QD_INDEX_EXPANDED));
	return status;
}

static SparkStatus QdMixer(QdState *state, const QdFrame *frame, uint32_t index)
{
	SparkDeviceStage *s = &state->base.stage;
	const QdLayer *layer = &state->layers[index];
	if ( !QdIsAttn(index) )
	{
		return SparkDeviceGatedDelta(
			s, frame->base.queue, &state->delta_shape, &frame->base.t,
			&layer->delta, layer->recurrent_index, &state->delta,
			state->normed, state->partial);
	}
	if ( state->v->indexer != 0u )
	{
		const SparkDeviceAttentionSelection sel = { state->index_expanded, QD_INDEX_EXPANDED, 1u };
		const SparkStatus status = QdIndex(state, frame, layer);
		if ( status != SPARK_STATUS_OK )
		{
			return status;
		}
		if ( frame->sparse != 0u )
		{
			return SparkDeviceAttentionSelected(
				s, frame->base.queue, &state->attention_shape, &state->rope,
				&frame->base.t, &layer->attention, layer->kv_index,
				&state->attention, &sel, state->normed, state->partial);
		}
	}
	return SparkDeviceAttention(
		s, frame->base.queue, &state->attention_shape, &state->rope,
		&frame->base.t, &layer->attention, layer->kv_index,
		&state->attention, state->normed, state->partial);
}

static SparkStatus QdHyperMix(
	QdState *state,
	const QdFrame *frame,
	const QdHyper *w,
	SparkTensor mixed,
	uint32_t inject)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->base.queue;
	const QdVariant *v = state->v;
	const uint32_t rows = frame->base.t.rows;
	const uint32_t res = QdResidual(v);
	const SparkHyperParams streams = QdHyperShape(rows, v->streams, v->hidden);
	SparkHyperParams low = QdHyperShape(rows, 1u, v->hc_low_rank);
	low.divisor = (float)v->streams;
	SparkStatus status = SparkOpsGroupRmsNorm(s->ops, q, state->residual, w->norm, state->hc_normed, &streams);
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->hc_normed, res, w->down, state->hc_low, v->hc_low_rank, rows, res, v->hc_low_rank));
	SPARK_TRY(status, SparkOpsHyperGate(s->ops, q, state->hc_low, &low));
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->hc_low, v->hc_low_rank, w->up, state->hc_up, res, rows, v->hc_low_rank, res));
	SPARK_TRY(status, SparkOpsHyperMix(s->ops, q, state->hc_up, state->hc_normed, mixed, &streams));
	if ( inject != 0u )
	{
		SPARK_TRY(status, SparkOpsHyperInjectWeights(
			s->ops, q, state->hc_normed, w->inject, state->hc_inject, &streams));
	}
	return status;
}

static SparkNgramParams QdNgramShape(const QdState *s, uint32_t rows, const SparkOpsSequences *seq)
{
	return (SparkNgramParams){
		.rows = rows, .sequences = seq->sequences, .orders = QD_PLE_ORDERS,
		.heads = QD_PLE_HEADS, .pad_token = (int32_t)QD_PLE_EOS,
		.block_token = (int32_t)QD_PLE_EOS, .block_from = 1u,
		.history_stride = QD_PLE_HISTORY, .head_dimension = s->v->ple_head_dim,
		.commit = seq->commit, .table_rows = s->ple.table_rows
	};
}

static SparkConvParams QdPleConvShape(const QdVariant *v, const SparkOpsSequences *seq)
{
	return (SparkConvParams){
		.channels = QdResidual(v), .row_stride = QdResidual(v),
		.sequences = seq->sequences, .kernel_taps = QD_PLE_CONV,
		.dilation = QD_PLE_DILATION, .commit = seq->commit
	};
}

static SparkStatus QdPleEmbed(
	QdState *state,
	const QdFrame *frame,
	const SparkNgramParams *ngram,
	SparkTensor history)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->base.queue;
	const SparkDeviceStepTensors *t = &frame->base.t;
	const QdVariant *v = state->v;
	const QdPleWeights *ple = &state->ple;
	const uint32_t rows = t->rows;
	const uint32_t residual = QdResidual(v);
	SparkStatus status = SparkOpsNgramHash(
		s->ops, q, t->token_ids, t->positions, &t->sequences, history,
		ple->multipliers, ple->primes, ple->offsets, state->ple_ids, ngram);
	SPARK_TRY(status, SparkOpsNgramGatherFp8(
		s->ops, q, state->ple_ids, ple->table, ple->table_scale, state->ple_embed, ngram));
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->ple_embed, v->hidden, ple->key, state->ple_key, residual, rows, v->hidden, residual));
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->ple_embed, v->hidden, ple->value, state->ple_value, v->hidden, rows, v->hidden, v->hidden));
	return status;
}

static SparkStatus QdPle(QdState *state, const QdFrame *frame)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceOps *ops = s->ops;
	SparkDeviceQueue *q = frame->base.queue;
	const SparkDeviceStepTensors *t = &frame->base.t;
	const QdVariant *v = state->v;
	const QdPleWeights *ple = &state->ple;
	const uint32_t rows = t->rows;
	const uint32_t residual = QdResidual(v);
	const SparkHyperParams streams = QdHyperShape(rows, v->streams, v->hidden);
	const SparkNgramParams ngram = QdNgramShape(state, rows, &t->sequences);
	const SparkConvParams conv = QdPleConvShape(v, &t->sequences);
	const SparkTensor history = SparkDeviceStageRecurrent(s, QD_PLE_HISTORY_POOL, 0u);
	SparkStatus status = QdPleEmbed(state, frame, &ngram, history);
	SPARK_TRY(status, SparkOpsGroupRmsNorm(ops, q, state->ple_key, ple->norm_key, state->ple_key, &streams));
	SPARK_TRY(status, SparkOpsGroupRmsNorm(ops, q, state->residual, ple->norm_query, state->ple_query, &streams));
	SPARK_TRY(status, SparkOpsHyperKeyGate(
		ops, q, state->ple_key, state->ple_query, state->ple_value, state->ple_gated, &streams));
	SPARK_TRY(status, SparkOpsGroupRmsNorm(ops, q, state->ple_gated, ple->norm_conv, state->ple_conv_in, &streams));
	if ( t->sequences.commit == 0u )
	{
		SPARK_TRY(status, SparkOpsGather(
			ops, q, state->ple_conv_in, t->row_identity, state->ple_keep, rows, residual, rows));
	}
	SPARK_TRY(status, SparkOpsCausalConv(
		ops, q, SparkDeviceStageRecurrent(s, QD_PLE_WINDOW_POOL, 0u),
		&t->sequences, state->ple_conv_in, ple->conv, state->ple_conv_out, &conv));
	SPARK_TRY(status, SparkOpsHyperAdd(ops, q, state->residual, state->ple_gated, state->ple_conv_out, &streams));
	SPARK_TRY(status, SparkOpsNgramHistory(ops, q, t->token_ids, 0, &t->sequences, history, &ngram));
	return status;
}

static SparkStatus QdMoe(QdState *state, const QdFrame *frame, const QdLayer *layer)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceOps *ops = s->ops;
	SparkDeviceQueue *q = frame->base.queue;
	const QdVariant *v = state->v;
	const uint32_t rows = frame->base.t.rows;
	const uint32_t hidden = v->hidden;
	const uint32_t shared = state->shared_rows;
	const SparkDeviceRoutedFfnShape ffn = {
		v->local_experts, v->top_k, v->moe_inter, SPARK_GATED_SILU, 1u, 0.0f, 0.0f, 0u
	};
	SparkRouteParams route = {
		.rows = rows, .experts = v->experts, .top_k = v->top_k,
		.width = hidden, .logit_stride = v->experts
	};
	const SparkSiluMulParams act = {
		.rows = rows, .dimension = shared, .input_stride = 2u * shared, .output_stride = shared
	};
	SparkStatus status = SparkDeviceLinear(
		s, q, state->normed, hidden, layer->router, state->router_logits, v->experts, rows, hidden, v->experts);
	SPARK_TRY(status, SparkOpsRouteTopk(
		ops, q, state->router_logits, SparkDeviceStageUnitScale(s), 0,
		state->experts.experts, state->experts.weights, &route));
	if ( v->tp_degree > 1u )
	{
		route.local_experts = v->local_experts;
		route.first_expert = s->tp_rank * v->local_experts;
		SPARK_TRY(status, SparkOpsRouteLocal(ops, q, state->experts.experts, &route));
	}
	SPARK_TRY(status, SparkDeviceRoutedFfn(
		s, q, &ffn, rows, &layer->gate, &layer->up, &layer->down, &state->experts, state->normed));
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->normed, hidden, layer->shared_gate_up, state->shared_gate_up,
		2u * shared, rows, hidden, 2u * shared));
	SPARK_TRY(status, SparkOpsGatedMul(ops, q, state->shared_gate_up, state->shared_act, &act, SPARK_GATED_SILU));
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->shared_act, shared, layer->shared_down, state->shared_out, hidden, rows, shared, hidden));
	SPARK_TRY(status, SparkDeviceLinear(
		s, q, state->normed, hidden, layer->shared_gate, state->shared_logit, 1u, rows, hidden, 1u));
	route.logit_stride = 1u;
	SPARK_TRY(status, SparkOpsSigmoidGateRows(ops, q, state->shared_out, state->shared_logit, &route));
	SPARK_TRY(status, SparkOpsRouteCombineShared(ops, q, state->experts.out, state->shared_out, state->partial, &route));
	return status;
}

static SparkStatus QdFfn(QdState *s, const QdFrame *f, const QdLayer *l)
{
	if ( s->v->moe != 0u )
	{
		return QdMoe(s, f, l);
	}
	return SparkDeviceGatedFfn(
		&s->base.stage, f->base.queue, s->ffn, SPARK_GATED_SILU, 0.0f,
		&f->base.t, &l->ffn, &s->ffn_scratch, s->normed, s->partial);
}

static SparkStatus QdBegin(
	QdState *state,
	const SparkStageRunnerStep *step,
	void *queue,
	QdFrame *frame)
{
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &frame->base);
	if ( status == SPARK_STATUS_OK && v->moe != 0u && frame->base.t.route_override_width != 0u )
	{
		return SparkDeviceStageRefuse(
			s, SPARK_STATUS_UNSUPPORTED, "route overrides are not built for these experts");
	}
	if ( status == SPARK_STATUS_OK && v->ple != 0u && frame->base.t.token_ids.bytes == 0u )
	{
		return SparkDeviceStageRefuse(
			s, SPARK_STATUS_INVALID_ARGUMENT, "the n-gram embedding needs the step's token ids");
	}
	if ( status == SPARK_STATUS_OK && v->ple != 0u && frame->base.t.tree != 0u )
	{
		return SparkDeviceStageRefuse(
			s, SPARK_STATUS_UNSUPPORTED,
			"the n-gram embedding hashes chains of rows; tree frames are refused");
	}
	if ( status == SPARK_STATUS_OK && v->indexer != 0u && frame->base.t.tree != 0u )
	{
		return SparkDeviceStageRefuse(
			s, SPARK_STATUS_UNSUPPORTED,
			"index keys pool at logical positions and a kept tree path "
			"does not store them again; tree frames are refused");
	}
	frame->sparse = 0u;
	for ( uint32_t row = 0u; v->indexer != 0u && status == SPARK_STATUS_OK && row < frame->base.t.rows; row++ )
	{
		if ( frame->base.t.host_positions[row] >= QD_DENSE_INDEX_POS )
		{
			frame->sparse = 1u;
		}
	}
	if ( QdIsHyper(v) )
	{
		const SparkHyperParams streams = QdHyperShape(frame->base.t.rows, v->streams, v->hidden);
		SPARK_TRY(status, SparkOpsHyperExpand(
			s->ops, frame->base.queue, frame->base.t.hidden, state->residual, &streams));
	}
	return status;
}

static SparkStatus QdHyperLayer(QdState *state, const QdFrame *frame, uint32_t index)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->base.queue;
	const QdVariant *v = state->v;
	const QdLayer *layer = &state->layers[index];
	const SparkHyperParams streams = QdHyperShape(frame->base.t.rows, v->streams, v->hidden);
	SparkStatus status = v->ple != 0u && index == QD_PLE_LAYER ? QdPle(state, frame) : SPARK_STATUS_OK;
	for ( uint32_t part = 0u; part < 2u && status == SPARK_STATUS_OK; ++part )
	{
		status = QdHyperMix(state, frame, &layer->hyper[part], state->normed, 1u);
		SPARK_TRY(status, part == 1u ? QdFfn(state, frame, layer) : QdMixer(state, frame, index));
		SPARK_TRY(status, SparkDeviceStageAllReduce(s, q, state->partial, frame->base.t.rows));
		SPARK_TRY(status, SparkOpsHyperInject(
			s->ops, q, state->residual, state->partial, state->hc_inject, &streams));
	}
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	SparkDeviceStageLayerDone(s, index);
	return SparkDeviceStageDumpRows(s, q, &frame->base.t, state->residual, QdResidual(v), index);
}

static SparkStatus QdPlainLayer(QdState *state, const QdFrame *frame, uint32_t index)
{
	SparkDeviceStage *s = &state->base.stage;
	const QdLayer *layer = &state->layers[index];
	SparkStatus status = index == 0u
		? SparkDeviceStageRmsNorm(s, &frame->base, layer->input_norm, state->normed)
		: SparkDeviceStageAddRmsNorm(s, &frame->base, state->partial, layer->input_norm, state->normed);
	SPARK_TRY(status, QdMixer(state, frame, index));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->base.queue, state->partial, frame->base.t.rows));
	SPARK_TRY(status, SparkDeviceStageAddRmsNorm(s, &frame->base, state->partial, layer->post_norm, state->normed));
	SPARK_TRY(status, QdFfn(state, frame, layer));
	SPARK_TRY(status, SparkDeviceStageAllReduce(s, frame->base.queue, state->partial, frame->base.t.rows));
	SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &frame->base, index));
	return status;
}

static SparkStatus QdStep(
	void *model,
	const SparkStageRunnerStep *step,
	SparkDeviceQueue *queue)
{
	QdState *state = (QdState *)model;
	const bool hyper = QdIsHyper(state->v);
	QdFrame frame;
	SparkStatus status = QdBegin(state, step, queue, &frame);
	for ( uint32_t i = 0u; i < state->v->layers && status == SPARK_STATUS_OK; ++i )
	{
		status = hyper ? QdHyperLayer(state, &frame, i) : QdPlainLayer(state, &frame, i);
	}
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	return hyper
		? QdHyperMix(state, &frame, &state->final_hyper, frame.base.t.hidden, 0u)
		: SparkDeviceStageAddRows(&state->base.stage, &frame.base, state->partial);
}

static SparkStatus QdKeepRows(
	void *model,
	const SparkStageRunnerStep *step,
	const uint32_t *kept,
	SparkDeviceQueue *queue)
{
	QdState *state = (QdState *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = (SparkDeviceQueue *)queue;
	const QdVariant *v = state->v;
	SparkDeviceKeepTensors keep;
	SparkDeviceStepTensors frame;
	SparkStatus status = v->ple != 0u ? SparkDeviceStageStepTables(s, step, &frame) : SPARK_STATUS_OK;
	SPARK_TRY(status, SparkDeviceStageKeepTables(s, step, kept, &keep));
	for ( uint32_t i = 0u; i < v->layers && status == SPARK_STATUS_OK; i++ )
	{
		if ( !QdIsAttn(i) )
		{
			status = SparkDeviceGatedDeltaKeep(
				s, q, &state->delta_shape, &keep,
				&state->layers[i].delta, state->layers[i].recurrent_index, &state->delta);
		}
	}
	if ( v->ple != 0u && keep.rows != 0u && status == SPARK_STATUS_OK )
	{
		const SparkNgramParams ngram = QdNgramShape(state, keep.rows, &keep.sequences);
		const SparkConvParams conv = QdPleConvShape(v, &keep.sequences);
		status = SparkOpsGather(
			s->ops, q, state->ple_keep, keep.kept_rows,
			state->ple_conv_in, keep.rows, QdResidual(v), keep.frame_rows);
		SPARK_TRY(status, SparkOpsCausalConv(
			s->ops, q, SparkDeviceStageRecurrent(s, QD_PLE_WINDOW_POOL, 0u),
			&keep.sequences, state->ple_conv_in, state->ple.conv, state->ple_conv_out, &conv));
		SPARK_TRY(status, SparkOpsNgramHistory(
			s->ops, q, frame.token_ids, &keep.kept_rows, &keep.sequences,
			SparkDeviceStageRecurrent(s, QD_PLE_HISTORY_POOL, 0u), &ngram));
	}
	for ( uint32_t
		kv = 0u; v->indexer != 0u && kv < QdAttnLayers(v) && status == SPARK_STATUS_OK && keep.rows != 0u; kv++ )
	{
		status = SparkOpsGather(
			s->ops, q, QdIndexKeep(state, kv), keep.kept_rows,
			state->index_qk, keep.rows, QD_INDEX_WIDTH, keep.frame_rows);
		SPARK_TRY(status, QdIndexPool(state, q, &keep.sequences, kv, keep.rows));
	}
	if ( step->tree != 0u )
	{
		SPARK_TRY(status, SparkDeviceStageKeepRelocate(s, q, step, &keep));
	}
	return status;
}

static const SparkDeviceStageSpec qd_spec = {
	sizeof(QdState), 0u, QdPreInit, QdShapes, QdConfigure,
	QdRecurrentPools, QdScratchSlices, QdAfterReserve,
	QdBindWeights, QdAfterAllocate, QdTreeVerify
};

static SparkStatus QdBindDevice(
	void *m,
	const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{
	return SparkDeviceStageModelBindDevice(&qd_spec, m, w, g);
}

#define QD_DENSE_VARIANT(tag_s, tp, hidden_v, layers_v, gdn_v_heads, heads_v, kv_heads_v, tied_v) \
	{ \
		(tag_s), (tp), (hidden_v), (layers_v), 248320u, (gdn_v_heads), (heads_v), (kv_heads_v), \
		0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, (tied_v), 1u, 0u, 0u, 0u, 0u \
	}

#define QD_DENSE_TP4(tag_s, h_v, l_v, gv_v, hd_v, kv_v, t_v) \
	{ \
		QD_DENSE_VARIANT((tag_s), 1u, (h_v), (l_v), (gv_v), (hd_v), (kv_v), (t_v)), \
		QD_DENSE_VARIANT((tag_s), 2u, (h_v), (l_v), (gv_v), (hd_v), (kv_v), (t_v)), \
		QD_DENSE_VARIANT((tag_s), 4u, (h_v), (l_v), (gv_v), (hd_v), (kv_v), (t_v)), \
		QD_DENSE_VARIANT((tag_s), 8u, (h_v), (l_v), (gv_v), (hd_v), (kv_v), (t_v)) \
	}

#define QD_FLASH_VARIANT(tp) \
	{ \
		"sparkpipe_qwen38_flash_device", (tp), SPARK_QWEN38_FLASH_STAGE_HIDDEN, \
		SPARK_QWEN38_FLASH_STAGE_LAYERS, 248320u, 48u, 24u, \
		SPARK_QWEN38_FLASH_STAGE_KV_HEADS, 0u, 1u, 512u, 512u / (tp), \
		10u, 640u, 0u, 1u, 0u, 0u, 4u, 320u, 1u, 160u, 1u \
	}

#define QD_MAX_VARIANT(tp) \
	{ \
		"sparkpipe_qwen38_max_device", (tp), SPARK_QWEN38_MAX_STAGE_HIDDEN, \
		SPARK_QWEN38_MAX_STAGE_LAYERS, 248320u, 128u, 64u, \
		SPARK_QWEN38_MAX_STAGE_KV_HEADS, 1u, 1u, 512u, 512u / (tp), \
		10u, 2048u, 0u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u \
	}

#define QD_INTERN_S2_VARIANT(tp) \
	{ \
		"sparkpipe_intern_s2_397b_device", (tp), 4096u, 60u, 251392u, \
		64u, 32u, 2u, 0u, 1u, 512u, 512u / (tp), 10u, 1024u, \
		1u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u \
	}

#define QD_QWEN4_35B_VARIANT(tp) \
	{ \
		"sparkpipe_qwen4_35b_device", (tp), 2048u, 40u, 248320u, \
		32u, 16u, 2u, 0u, 1u, 256u, 256u / (tp), 8u, 512u, \
		0u, 1u, 0u, 0u, 4u, 256u, 1u, 128u, 1u \
	}

#define QD_EXPORT(fn, id, tag_s, name_s, var_ptr) \
	SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP( \
		Qd, id, 1, tag_s, name_s, &qd_spec, var_ptr, \
		SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice) \
	const SparkStageRunnerModelInterface *fn(void) \
	{ \
		return Qd_##id##_tp1_Interface(); \
	}

static const QdVariant qd_27b[4] = QD_DENSE_TP4(
	"sparkpipe_qwen38_27b_device", SPARK_QWEN38_27B_STAGE_HIDDEN,
	64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u);
static const QdVariant qd_daisyrose[4] = QD_DENSE_TP4(
	"sparkpipe_daisyrose_27b_device", SPARK_QWEN38_27B_STAGE_HIDDEN,
	64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u);
static const QdVariant qd_distill_9b[4] = QD_DENSE_TP4(
	"sparkpipe_mimo26_distill_qwen_9b_device", 4096u, 32u, 32u, 16u, 4u, 0u);
static const QdVariant qd_flash[4] = {
	QD_FLASH_VARIANT(1u), QD_FLASH_VARIANT(2u), QD_FLASH_VARIANT(4u), QD_FLASH_VARIANT(8u)
};
static const QdVariant qd_qwen4_35b[4] = {
	QD_QWEN4_35B_VARIANT(1u), QD_QWEN4_35B_VARIANT(2u),
	QD_QWEN4_35B_VARIANT(4u), QD_QWEN4_35B_VARIANT(8u)
};
static const QdVariant qd_max[4] = {
	QD_MAX_VARIANT(1u), QD_MAX_VARIANT(2u), QD_MAX_VARIANT(4u), QD_MAX_VARIANT(8u)
};
static const QdVariant qd_intern_s2[4] = {
	QD_INTERN_S2_VARIANT(1u), QD_INTERN_S2_VARIANT(2u),
	QD_INTERN_S2_VARIANT(4u), QD_INTERN_S2_VARIANT(8u)
};
static const QdVariant qd_4b = QD_DENSE_VARIANT(
	"sparkpipe_qwen35_4b_device", 1u, 2560u, 32u, 32u, 16u, 4u, 1u);
static const QdVariant qd_2b = QD_DENSE_VARIANT(
	"sparkpipe_qwen35_2b_device", 1u, 2048u, 24u, 16u, 8u, 2u, 1u);

SPARK_DEVICE_STAGE_DEFINE_TP4(
	SparkQwen38_27bDeviceStageModelAt, Qd, 27b,
	"sparkpipe_qwen38_27b_device", "qwen3.8-27b", &qd_spec, qd_27b,
	SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(
	SparkDaisyrose27bDeviceStageModelAt, Qd, daisyrose,
	"sparkpipe_daisyrose_27b_device", "daisyrose-27b", &qd_spec, qd_daisyrose,
	SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(
	SparkMimo26DistillQwen9bDeviceStageModelAt, Qd, distill9b,
	"sparkpipe_mimo26_distill_qwen_9b_device", "mimo-v2.6-distill-qwen-9b",
	&qd_spec, qd_distill_9b, SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(
	SparkQwen38FlashDeviceStageModelAt, Qd, flash,
	"sparkpipe_qwen38_flash_device", "qwen3.8-flash", &qd_spec, qd_flash,
	SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(
	SparkQwen4_35bDeviceStageModelAt, Qd, qwen4_35b,
	"sparkpipe_qwen4_35b_device", "qwen4-35b-a3b", &qd_spec, qd_qwen4_35b,
	SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(
	SparkQwen38MaxDeviceStageModelAt, Qd, max,
	"sparkpipe_qwen38_max_device", "qwen3.8-max", &qd_spec, qd_max,
	SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(
	SparkInternS2_397bDeviceStageModelAt, Qd, intern_s2,
	"sparkpipe_intern_s2_397b_device", "intern-s2-397b", &qd_spec, qd_intern_s2,
	SparkDeviceStageClose, QdStep, QdKeepRows, QdBindDevice)

const SparkStageRunnerModelInterface *SparkQwen38_27bDeviceStageModel(void)
{
	return SparkQwen38_27bDeviceStageModelAt(1u);
}

const SparkStageRunnerModelInterface *SparkDaisyrose27bDeviceStageModel(void)
{
	return SparkDaisyrose27bDeviceStageModelAt(1u);
}

const SparkStageRunnerModelInterface *SparkMimo26DistillQwen9bDeviceStageModel(void)
{
	return SparkMimo26DistillQwen9bDeviceStageModelAt(1u);
}

const SparkStageRunnerModelInterface *SparkQwen38FlashDeviceStageModel(void)
{
	return SparkQwen38FlashDeviceStageModelAt(1u);
}

QD_EXPORT(SparkQwen35_4bDeviceStageModel, 4b, "sparkpipe_qwen35_4b_device", "qwen3.5-4b", &qd_4b)
QD_EXPORT(SparkQwen35_2bDeviceStageModel, 2b, "sparkpipe_qwen35_2b_device", "qwen3.5-2b", &qd_2b)
