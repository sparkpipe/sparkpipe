#include "dsv41_flash_engram_helpers.h"

_Static_assert(SPARK_DSV41_FLASH_MODEL_OUTPUT_GROUP_COUNT % 8u == 0u,
	"a rank holds whole output groups");
_Static_assert((DD_MOE_INTER / 8u) % SPARK_MXFP8_GROUP == 0u
	&& (DD_ENGRAM_KV / 8u) % SPARK_MXFP8_GROUP == 0u,
	"rank slices hold whole 32-wide scale groups");
_Static_assert(DD_INDEX_HEADS <= SPARK_INDEXER_MAX_HEADS
	&& DD_INDEX_DIM <= SPARK_INDEXER_MAX_HEAD_DIM
	&& DD_DENSE_KEYS <= SPARK_INDEXER_MAX_TOPK,
	"the indexer fits the shared indexer's heads, head width and top-k");
_Static_assert(DD_CANDIDATE_BLOCKS <= SPARK_INDEXER_MAX_TOPK && DD_CANDIDATE_BLOCK != 0u,
	"the candidate blocks fit the shared top-k");
_Static_assert(DD_INDEX_DIM > DD_ROPE && DD_INDEX_DIM % 32u == 0u,
	"an index head ropes its last 64 dimensions and rounds in 32-wide FP4 blocks");

typedef struct D41LinearReq
{
	SparkTensor x;
	uint32_t xs;
	const SparkDeviceWeight *w;
	SparkTensor y;
	uint32_t ys;
	uint32_t in_dim;
	uint32_t out_dim;
} D41LinearReq;

static void D41PreInit(void *raw, const void *variant)
{
	D41State *s = (D41State *)raw;
	s->v = (const D41Variant *)variant;
	s->engram_fd = -1;
	atomic_store_explicit(&s->engram_error, 0u, memory_order_relaxed);
}

static uint32_t D41ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	D41State *s = (D41State *)raw;
	const uint64_t r = s->base.stage.max_rows;
	uint32_t count = D41AppendCoreSlices(s, slices);
	count = D41AppendIndexSlices(s, slices, count);
	return SparkDeviceStageAppendRoutedScratch(
		&s->experts, r * DD_TOP_K, DD_MOE_INTER, DD_HIDDEN, slices, count);
}

static uint32_t D41RecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	(void)raw;
	pools[0] = (SparkDeviceStageRecurrentPlan){ DD_CACHES - 1u, 2u * DD_HEAD_DIM * sizeof(float) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ 1u, (DD_ORDERS + 1u) * sizeof(int32_t) };
	return 2u;
}

static SparkStatus D41AfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	return D41OpenEngramTables((D41State *)raw, request);
}

static void D41Close(void *model)
{
	D41State *s = (D41State *)model;
	if ( s == 0 )
	{
		return;
	}
	if ( s->engram_calls != 0 || s->engram_ids.handle != 0u )
	{
		(void)SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER);
	}
	if ( s->engram_map != 0 )
	{
		munmap(s->engram_map, (size_t)s->engram_bytes);
	}
	if ( s->engram_fd >= 0 )
	{
		close(s->engram_fd);
	}
	if ( s->engram_open != 0u )
	{
		SparkNamedPackClose(&s->engram_pack);
	}
	SparkDeviceBuffer *bufs[] = {
		&s->engram_ids, &s->engram_payload, &s->engram_scale,
		&s->engram_local_ids, &s->pre_init
	};
	for ( uint32_t i = 0u; i < 5u; i++ )
	{
		if ( bufs[i]->handle != 0u )
		{
			(void)SparkDeviceFree(bufs[i]);
		}
	}
	d41_engram_host_free(s);
	SparkDeviceStageClose(model);
}

static SparkHcParams D41HcParams(const SparkDeviceFrame *f)
{
	return (SparkHcParams){
		.rows = f->t.rows,
		.streams = DD_STREAMS,
		.width = DD_HIDDEN,
		.mixes = SPARK_HC_COMB_MIXES,
		.norm_epsilon = DD_EPSILON,
		.hc_epsilon = SPARK_DSV41_FLASH_MODEL_HC_EPS,
		.post_magnitude = 2.0f,
		.iterations = SPARK_DSV41_FLASH_MODEL_HC_SINKHORN_ITERATIONS
	};
}

static SparkNgramParams D41NgramParams(const D41State *s, const SparkDeviceFrame *f)
{
	return (SparkNgramParams){
		.rows = f->t.rows,
		.sequences = f->t.sequences.sequences,
		.orders = DD_ORDERS,
		.heads = DD_ENGRAM_HEADS,
		.pad_token = (int32_t)s->engram_pad,
		.block_token = -1,
		.block_from = 0u,
		.history_stride = DD_ORDERS + 1u,
		.head_dimension = DD_ENGRAM_DIM,
		.commit = f->t.sequences.commit,
		.table_rows = (uint64_t)f->t.rows * DD_ENGRAM_COLUMNS
	};
}

static SparkStatus D41LinearOp(
	D41State *s,
	const SparkDeviceFrame *f,
	const D41LinearReq *req)
{
	return SparkDeviceLinearWeight(
		&s->base.stage, f->queue, req->x, req->xs, req->w,
		req->y, req->ys, f->t.rows, req->in_dim, req->out_dim);
}

static SparkStatus D41Norm(
	D41State *s,
	const SparkDeviceFrame *f,
	SparkTensor in_t,
	SparkTensor w,
	SparkTensor out)
{
	const uint32_t width = (uint32_t)(w.bytes / sizeof(float));
	const SparkNormParams p = SparkDeviceStageNormParams(f->t.rows, width, DD_EPSILON);
	return SparkOpsRmsNormResidual(s->base.stage.ops, f->queue, in_t, 0, w, out, &p);
}

static SparkStatus D41QdqFp8(
	D41State *s,
	const SparkDeviceFrame *f,
	SparkTensor io_t,
	SparkTensor out,
	uint32_t w)
{
	const SparkQdqParams p = {
		.rows = f->t.rows, .width = w, .input_stride = w, .output_stride = w, .format = SPARK_QDQ_FP8
	};
	return SparkOpsBlockQdq(s->base.stage.ops, f->queue, io_t, out, &p);
}

static SparkStatus D41QdqInPlace(
	D41State *s,
	const SparkDeviceFrame *f,
	SparkTensor io_t,
	uint32_t w,
	uint32_t fmt)
{
	const SparkQdqParams p = {
		.rows = f->t.rows, .width = w, .input_stride = w, .output_stride = w, .format = fmt
	};
	return SparkOpsBlockQdq(s->base.stage.ops, f->queue, io_t, io_t, &p);
}

static SparkTensor D41SliceRows(
	SparkTensor t,
	uint32_t first,
	uint32_t count,
	uint64_t row_bytes)
{
	return SparkTensorSlice(t, (uint64_t)first * row_bytes, (uint64_t)count * row_bytes);
}

static SparkTensor D41EngramSlice(
	const SparkDeviceBuffer *b,
	uint32_t which,
	uint64_t per_row,
	uint64_t max_rows,
	uint32_t rows)
{
	return SparkTensorAt(b, (uint64_t)which * max_rows * per_row, (uint64_t)rows * per_row);
}

static SparkTensor D41KeepSlice(const D41State *s, SparkTensor t, uint32_t c)
{
	const uint64_t b = (uint64_t)s->base.stage.verify_rows * DD_HEAD_DIM * sizeof(float);
	return SparkTensorSlice(t, (uint64_t)c * b, b);
}

static SparkStatus D41Tail(
	D41State *s,
	const SparkDeviceFrame *f,
	const SparkHeadRopeParams *base,
	SparkTensor rows,
	SparkTensor pos)
{
	SparkHeadRopeParams p = *base;
	const uint64_t off = (uint64_t)base->input_offset * sizeof(uint16_t);
	p.rows = f->t.rows;
	return SparkOpsHeadRmsNormRope(
		s->base.stage.ops, f->queue, rows, pos, pos,
		SparkTensorSlice(rows, off, rows.bytes - off), &p);
}

static SparkStatus D41Store(
	D41State *s,
	const SparkDeviceFrame *f,
	uint32_t kv_layer,
	SparkTensor rows,
	SparkTensor pos)
{
	const uint32_t skip = kv_layer >= DD_LAYERS ? 1u : 0u;
	const SdsSingleKvReq req = {
		&s->base.stage, f, kv_layer, DD_HEAD_DIM, rows, pos, skip
	};
	return SdsStoreSingleKv(&req);
}

static SparkStatus D41CheckEngramError(D41State *s)
{
	if ( atomic_exchange_explicit(&s->engram_error, 0u, memory_order_acq_rel) != 0u )
	{
		return SparkDeviceStageRefuse(
			&s->base.stage, SPARK_STATUS_INTERNAL_ERROR,
			"an engram hash left its module's table");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41EngramRows(D41State *s, const SparkDeviceFrame *f)
{
	const uint32_t rows = f->t.rows;
	const uint64_t max_rows = s->base.stage.max_rows;
	const SparkNgramParams p = D41NgramParams(s, f);
	const SparkTensor history = SparkDeviceStageRecurrent(&s->base.stage, 1u, 0u);
	SparkStatus status = SPARK_STATUS_OK;
	if ( rows > max_rows )
	{
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for ( uint32_t w = 0u; w < DD_ENGRAMS && status == SPARK_STATUS_OK; w++ )
	{
		status = SparkOpsNgramHashMapped(
			s->base.stage.ops, f->queue, f->t.token_ids, s->token_map,
			f->t.positions, &f->t.sequences, history,
			D41SliceRows(s->multipliers, w, 1u, (DD_ORDERS + 1u) * sizeof(int64_t)),
			D41SliceRows(s->primes, w, 1u, DD_ENGRAM_COLUMNS * sizeof(int64_t)),
			D41SliceRows(s->offsets, w, 1u, DD_ENGRAM_COLUMNS * sizeof(int64_t)),
			D41EngramSlice(&s->engram_ids, w, DD_ENGRAM_COLUMNS * sizeof(int64_t), max_rows, rows),
			&p);
	}
	SPARK_TRY(status, SparkDeviceQueueHostCallback(
		f->queue, D41EngramFetch, &s->engram_calls[rows]));
	return status;
}

static SparkStatus D41Begin(
	void *raw,
	const SparkStageRunnerStep *step,
	void *queue,
	void *raw_frame)
{
	D41State *s = (D41State *)raw;
	SparkDeviceFrame *f = (SparkDeviceFrame *)raw_frame;
	SparkStatus status = D41CheckEngramError(s);
	SPARK_TRY(status, SparkDeviceStageBeginFrame(&s->base.stage, step, queue, f));
	for ( uint32_t r = 0u; status == SPARK_STATUS_OK && r < f->t.rows; r++ )
	{
		s->host_last[r] = f->t.host_positions[r] >= 1u
			? (f->t.host_positions[r] + 1u) / 2u - 1u
			: SPARK_KV_SKIP;
	}
	if ( status == SPARK_STATUS_OK && f->t.token_ids.bytes == 0u )
	{
		status = SparkDeviceStageRefuse(
			&s->base.stage, SPARK_STATUS_INVALID_ARGUMENT,
			"the engram hash needs the step's token ids");
	}
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	status = SparkDeviceStageHyperExpand(
		&s->base.stage, f->queue, f->t.hidden, s->streams,
		f->t.rows, DD_STREAMS, DD_HIDDEN);
	SPARK_TRY(status, SparkDeviceCopy(
		f->queue, s->pre.range, SparkTensorAt(&s->pre_init, 0u, 0u).range,
		(uint64_t)f->t.rows * DD_STREAMS * sizeof(float)));
	for ( uint32_t ratio = 1u; status == SPARK_STATUS_OK && ratio <= 2u; ratio++ )
	{
		const uint32_t slot = D41RatioSlot(ratio);
		const SparkCompressParams cp = { .rows = f->t.rows, .ratio = ratio };
		status = SparkOpsCompressedPositions(
			s->base.stage.ops, f->queue, f->t.positions,
			s->store[slot], s->rope[slot], s->last[slot], &cp);
	}
	SPARK_TRY(status, D41EngramRows(s, f));
	return status;
}

static SparkStatus D41LayerRows(void *raw, void *raw_frame, uint32_t index)
{
	(void)raw;
	(void)raw_frame;
	(void)index;
	return SPARK_STATUS_OK;
}

static uint32_t D41HasRows(const void *raw_frame)
{
	return ((const SparkDeviceFrame *)raw_frame)->t.rows != 0u ? 1u : 0u;
}

static SparkStatus D41Tap(void *raw, void *raw_frame, uint32_t index)
{
	(void)raw;
	(void)raw_frame;
	(void)index;
	return SPARK_STATUS_OK;
}

static void D41LayerEnd(void *raw, void *raw_frame, uint32_t index, SparkStatus status)
{
	(void)raw_frame;
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s: layer %u failed status=%" PRId32 "\n",
			((D41State *)raw)->base.shape.tag, index, (int32_t)status);
	}
}

static SparkStatus D41Engram(void *raw, void *raw_frame, uint32_t which)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const D41Variant *v = s->v;
	const D41Layer *l = &s->layers[D41EngramLayer(which)];
	const uint32_t rows = f->t.rows;
	const uint64_t max_rows = s->base.stage.max_rows;
	const SparkNgramParams p = D41NgramParams(s, f);
	const SparkGateParams gate = {
		.rows = rows, .streams = DD_STREAMS, .width = DD_HIDDEN,
		.epsilon = DD_EPSILON, .floor = 1e-6f
	};
	const D41LinearReq lin = {
		s->engram_embed, DD_ENGRAM_EMBED, &l->engram_kv,
		s->engram_local, v->engram_kv_local, DD_ENGRAM_EMBED, v->engram_kv_local
	};
	SparkTensor kv = s->engram_local;
	SparkStatus status = D41CheckEngramError(s);
	SPARK_TRY(status, SparkOpsNgramGatherE8m0(
		s->base.stage.ops, f->queue,
		SparkTensorAt(&s->engram_local_ids, 0u, p.table_rows * sizeof(int64_t)),
		D41EngramSlice(&s->engram_payload, which, DD_ENGRAM_COLUMNS * DD_ENGRAM_DIM, max_rows, rows),
		D41EngramSlice(&s->engram_scale, which, DD_ENGRAM_COLUMNS * DD_ENGRAM_SCALES, max_rows, rows),
		s->engram_embed, &p));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->engram_embed, DD_ENGRAM_EMBED, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41LinearOp(s, f, &lin));
	if ( status == SPARK_STATUS_OK && v->tp_degree > 1u )
	{
		kv = s->engram_gathered;
		status = SparkDeviceStageGatherRows(
			&s->base.stage, f->queue, s->engram_local,
			s->engram_lanes, kv, rows, v->engram_kv_local);
	}
	SPARK_TRY(status, SparkOpsStreamKeyGate(
		s->base.stage.ops, f->queue, s->streams, kv, l->engram_query, l->engram_key, &gate));
	return status;
}

static SparkStatus D41HyperMix(void *raw, void *raw_frame, uint32_t i, D41Part part)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const SparkDeviceHyper *h = &s->layers[i].hyper[part];
	const SparkHcParams p = D41HcParams(f);
	return SparkOpsHcSiteLagged(
		s->base.stage.ops, f->queue, s->streams,
		h->fn, h->base, h->scale, s->pre, s->post, s->comb, s->mixed, &p);
}

static SparkStatus D41CollapseNorm(void *raw, void *raw_frame, uint32_t i, D41Part part)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	SparkStatus status = D41Norm(s, f, s->mixed, s->layers[i].norm[part], s->normed);
	SPARK_TRY(status, D41QdqFp8(s, f, s->normed, s->quantized, DD_HIDDEN));
	return status;
}

static SparkStatus D41IndexCache(
	D41State *s,
	uint32_t cache,
	const SparkIndexerShape *shape,
	SparkIndexerCache *out)
{
	*out = SparkDeviceStageIndexCache(&s->base.stage, cache);
	if ( out->pool.bytes == 0u
		|| SparkIndexerCacheBytes(shape, out->pool_pages, out->page_slots) > out->pool.bytes )
	{
		return SparkDeviceStageRefuse(
			&s->base.stage, SPARK_STATUS_INVALID_ARGUMENT,
			"the index-key pool is not attached or does not hold a cache's pages");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41CompressStore(
	D41State *s,
	const SparkDeviceFrame *f,
	uint32_t i,
	SparkStatus status)
{
	const D41Layer *l = &s->layers[i];
	const uint32_t ratio = D41Ratio(i);
	const uint32_t cache_id = D41CacheIndex(i);
	const uint32_t slot = D41RatioSlot(ratio);
	const SparkIndexerShape shape = D41IndexShape(ratio);
	SparkIndexerCache cache;
	SPARK_TRY(status, D41Norm(s, f, s->pooled, l->c_norm, s->latent));
	SPARK_TRY(status, SparkDeviceLinear(
		&s->base.stage, f->queue, s->latent, DD_HEAD_DIM,
		l->idx_k, s->index_key, DD_INDEX_DIM, f->t.rows, DD_HEAD_DIM, DD_INDEX_DIM));
	SPARK_TRY(status, D41Norm(s, f, s->index_key, l->idx_k_norm, s->index_key));
	SPARK_TRY(status, D41Tail(s, f, &s->index_key_rope, s->index_key, s->rope[slot]));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->index_key, DD_INDEX_DIM, SPARK_QDQ_FP4_POW2));
	SPARK_TRY(status, D41IndexCache(s, cache_id, &shape, &cache));
	SPARK_TRY(status, SparkIndexerStoreKeys(
		s->base.stage.ops, f->queue, &cache, s->index_key, 0, 0, 0,
		f->t.sequence_of_row, s->rope[slot], s->store[slot], &shape, f->t.rows));
	SPARK_TRY(status, D41Tail(s, f, &s->key_rope[1], s->latent, s->rope[slot]));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->latent, DD_HEAD_DIM, SPARK_QDQ_FP4));
	SPARK_TRY(status, D41Store(s, f, DD_LAYERS + cache_id, s->latent, s->store[slot]));
	return status;
}

static SparkStatus D41Compress(D41State *s, const SparkDeviceFrame *f, uint32_t i)
{
	const D41Layer *l = &s->layers[i];
	const uint32_t ratio = D41Ratio(i);
	const uint32_t cache_id = D41CacheIndex(i);
	const bool keep = ratio == 2u && f->t.sequences.commit == 0u;
	const SparkTensor ckv = keep ? D41KeepSlice(s, s->keep_kv, cache_id) : s->compressed_kv;
	const SparkTensor csc = keep ? D41KeepSlice(s, s->keep_score, cache_id) : s->compressed_score;
	const SparkCompressParams p = {
		.rows = f->t.rows, .sequences = f->t.sequences.sequences, .width = DD_HEAD_DIM,
		.ratio = ratio, .state_stride = 2u * DD_HEAD_DIM, .commit = f->t.sequences.commit
	};
	SparkStatus status = SparkDeviceStageLinearF32(
		&s->base.stage, f->queue, s->normed, l->c_kv, ckv, f->t.rows, DD_HIDDEN, DD_HEAD_DIM);
	if ( status == SPARK_STATUS_OK && ratio == 2u )
	{
		status = SparkDeviceStageLinearF32(
			&s->base.stage, f->queue, s->normed, l->c_gate, csc, f->t.rows, DD_HIDDEN, DD_HEAD_DIM);
	}
	const SparkTensor rec_t = ratio == 2u
		? SparkDeviceStageRecurrent(&s->base.stage, 0u, cache_id)
		: ckv;
	SPARK_TRY(status, SparkOpsKvCompress(
		s->base.stage.ops, f->queue, ckv, csc, rec_t,
		&f->t.sequences, f->t.positions, s->pooled, &p));
	return D41CompressStore(s, f, i, status);
}

static uint32_t D41Longest(const SparkDeviceFrame *f, uint32_t ratio)
{
	uint32_t best = 0u;
	for ( uint32_t r = 0u; ratio != 0u && r < f->t.rows; r++ )
	{
		const uint32_t len = (f->t.host_positions[r] + 1u) / ratio;
		if ( len > best )
		{
			best = len;
		}
	}
	return best;
}

static SparkStatus D41ScoreBatch(
	D41State *s,
	const SparkDeviceFrame *f,
	const SparkIndexerCache *cache,
	uint32_t i,
	uint64_t packed_first_n)
{
	const uint32_t first = (uint32_t)(packed_first_n >> 32u);
	const uint32_t n = (uint32_t)(packed_first_n & 0xffffffffu);
	const uint32_t ratio = D41Ratio(i);
	const uint32_t stride = SparkIndexerScoreStride(D41Longest(f, ratio));
	const uint32_t blocks = SparkIndexerBlockStride(stride, DD_CANDIDATE_BLOCK);
	const bool use_cand = D41Longest(f, D41Ratio(DD_CANDIDATE_SOURCE)) > DD_CANDIDATE_KEYS
		&& i >= DD_CANDIDATE_SOURCE;
	const SparkIndexerShape shape = D41IndexShape(ratio);
	SparkDeviceOps *ops = s->base.stage.ops;
	const SparkTensor pos = D41SliceRows(f->t.positions, first, n, sizeof(uint32_t));
	const SparkTensor scores = SparkTensorSlice(s->index_scores, 0u, SparkIndexerScoreBytes(n, stride));
	const SparkTensor chosen = SparkTensorSlice(
		s->candidates,
		SparkIndexerSelectedBytes(first, DD_CANDIDATE_BLOCKS),
		SparkIndexerSelectedBytes(n, DD_CANDIDATE_BLOCKS));
	SparkStatus status = SparkIndexerScore(
		ops, f->queue, cache,
		D41SliceRows(s->index_query, first, n, DD_INDEX_WIDTH * sizeof(uint16_t)),
		D41SliceRows(s->index_weights, first, n, DD_INDEX_HEADS * sizeof(uint16_t)),
		D41SliceRows(f->t.sequence_of_row, first, n, sizeof(uint32_t)),
		pos, scores, &shape, n, stride);
	if ( status == SPARK_STATUS_OK && use_cand && i == DD_CANDIDATE_SOURCE )
	{
		status = SparkIndexerCandidateBlocks(
			ops, f->queue, scores, pos,
			SparkTensorSlice(s->candidate_blocks, 0u, (uint64_t)n * blocks * sizeof(float)),
			chosen, &shape, n, stride, DD_CANDIDATE_BLOCK, blocks, DD_CANDIDATE_BLOCKS);
	}
	else if ( status == SPARK_STATUS_OK && use_cand )
	{
		status = SparkIndexerApplyCandidates(
			ops, f->queue, scores, pos, chosen, &shape, n, stride,
			DD_CANDIDATE_BLOCK, DD_CANDIDATE_BLOCKS);
	}
	SPARK_TRY(status, SparkIndexerTopk(
		ops, f->queue, scores,
		SparkTensorSlice(s->selected, SparkIndexerSelectedBytes(first, DD_DENSE_KEYS),
			SparkIndexerSelectedBytes(n, DD_DENSE_KEYS)),
		n, stride, DD_DENSE_KEYS));
	return status;
}

static SparkStatus D41SelectPrepare(
	D41State *s,
	const SparkDeviceFrame *f,
	uint32_t i,
	SparkIndexerCache *cache)
{
	const D41Layer *l = &s->layers[i];
	const uint32_t rows = f->t.rows;
	const SparkIndexerShape shape = D41IndexShape(D41Ratio(i));
	const D41LinearReq q_lin = {
		s->q_normed, DD_Q_LORA, &l->idx_q_b,
		s->index_query, DD_INDEX_WIDTH, DD_Q_LORA, DD_INDEX_WIDTH
	};
	SparkStatus status = D41LinearOp(s, f, &q_lin);
	SPARK_TRY(status, D41Tail(s, f, &s->index_query_rope, s->index_query, f->t.positions));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->index_query, DD_INDEX_WIDTH, SPARK_QDQ_FP4_POW2));
	SPARK_TRY(status, SparkDeviceStageLinearEx(
		&s->base.stage, f->queue, s->normed, l->idx_weights,
		s->index_weights, rows, DD_HIDDEN, DD_INDEX_HEADS, 0u));
	SPARK_TRY(status, SparkOpsScaleRows(
		s->base.stage.ops, f->queue, s->index_weights, (uint64_t)rows * DD_INDEX_HEADS,
		(float)(pow((double)DD_INDEX_DIM, -0.5) * pow((double)DD_INDEX_HEADS, -0.5))));
	SPARK_TRY(status, D41IndexCache(s, D41CacheIndex(i), &shape, cache));
	return status;
}

static SparkStatus D41Select(D41State *s, const SparkDeviceFrame *f, uint32_t i)
{
	const uint32_t ratio = D41Ratio(i);
	const uint32_t rows = f->t.rows;
	SparkIndexerCache cache;
	SparkStatus status = D41SelectPrepare(s, f, i, &cache);
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	const uint32_t stride = SparkIndexerScoreStride(D41Longest(f, ratio));
	const uint32_t blocks = SparkIndexerBlockStride(stride, DD_CANDIDATE_BLOCK);
	const uint64_t sf = stride == 0u ? 0u : s->index_scores.bytes / ((uint64_t)stride * sizeof(float));
	const uint64_t bf = blocks == 0u ? 0u : s->candidate_blocks.bytes / ((uint64_t)blocks * sizeof(float));
	const uint64_t fit = sf < bf ? sf : bf;
	if ( fit == 0u )
	{
		return SparkDeviceStageRefuse(
			&s->base.stage, SPARK_STATUS_CAPACITY_EXCEEDED,
			"the index score buffer cannot hold one row's compressed keys");
	}
	for ( uint32_t first = 0u; status == SPARK_STATUS_OK && first < rows; )
	{
		const uint32_t n = (uint64_t)(rows - first) < fit ? rows - first : (uint32_t)fit;
		const uint64_t packed = ((uint64_t)first << 32u) | (uint64_t)n;
		status = D41ScoreBatch(s, f, &cache, i, packed);
		first += n;
	}
	return status;
}

static SparkStatus D41AttendSparse(
	D41State *s,
	const SparkDeviceFrame *f,
	const SparkOpsPaged *paged,
	const SparkAttentionParams *base,
	uint32_t i)
{
	const D41Variant *v = s->v;
	const D41Layer *l = &s->layers[i];
	const uint32_t rows = f->t.rows;
	const uint32_t ratio = D41Ratio(i);
	SparkOpsPaged extra = SparkDeviceStagePaged(&s->base.stage, &f->t, DD_LAYERS + D41CacheIndex(i));
	extra.positions = s->last[D41RatioSlot(ratio)];
	const uint64_t qrow = (uint64_t)v->query_width * sizeof(uint16_t);
	const uint64_t srow = SparkIndexerSelectedBytes(1u, DD_DENSE_KEYS);
	const uint64_t per_row = SparkIndexerAttentionExtraScratchBytes(
		1u, v->heads, D41Longest(f, 1u), base->window, DD_DENSE_KEYS);
	const uint64_t fit = per_row == 0u ? 0u : s->records.bytes / per_row;
	if ( fit == 0u )
	{
		return SparkDeviceStageRefuse(
			&s->base.stage, SPARK_STATUS_CAPACITY_EXCEEDED,
			"the attention records cannot hold one row's window partitions and its selected compressed keys");
	}
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t first = 0u; status == SPARK_STATUS_OK && first < rows; )
	{
		const uint32_t n = (uint64_t)(rows - first) < fit ? rows - first : (uint32_t)fit;
		SparkOpsPaged win = *paged;
		SparkOpsPaged comp = extra;
		SparkAttentionParams p = *base;
		win.sequence_of_row = D41SliceRows(f->t.sequence_of_row, first, n, 4u);
		comp.sequence_of_row = win.sequence_of_row;
		win.positions = D41SliceRows(f->t.positions, first, n, 4u);
		win.slots = win.positions;
		comp.positions = D41SliceRows(extra.positions, first, n, 4u);
		p.rows = n;
		status = SparkIndexerAttentionExtra(
			s->base.stage.ops, f->queue, &win, &comp,
			D41SliceRows(s->query, first, n, qrow), &l->sinks,
			D41SliceRows(s->selected, first, n, srow), DD_DENSE_KEYS,
			s->records, D41SliceRows(s->attended, first, n, qrow), &p,
			f->t.host_positions + first);
		first += n;
	}
	return status;
}

static SparkStatus D41Attend(D41State *s, const SparkDeviceFrame *f, uint32_t i)
{
	const D41Variant *v = s->v;
	const D41Layer *l = &s->layers[i];
	const uint32_t ratio = D41Ratio(i);
	SparkOpsPaged paged = SparkDeviceStagePaged(&s->base.stage, &f->t, i);
	const SparkAttentionParams base = {
		.rows = f->t.rows, .heads = v->heads, .kv_heads = 1u, .head_dimension = DD_HEAD_DIM,
		.page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence,
		.pool_pages = paged.pool_pages, .query_stride = v->query_width,
		.output_stride = v->query_width, .scale = 1.0f / sqrtf((float)DD_HEAD_DIM),
		.row_exact = s->base.stage.step_exact, .has_sinks = 1u,
		.window = SPARK_DSV41_FLASH_MODEL_SLIDING_WINDOW
	};
	if ( ratio == 0u )
	{
		return SparkOpsAttention(
			s->base.stage.ops, f->queue, &paged, s->query, s->query,
			&l->sinks, s->records, s->attended, &base,
			f->t.host_positions, f->t.host_sequence_of_row);
	}
	if ( D41Longest(f, ratio) <= DD_DENSE_KEYS )
	{
		SparkOpsPaged extra = SparkDeviceStagePaged(&s->base.stage, &f->t, DD_LAYERS + D41CacheIndex(i));
		extra.positions = s->last[D41RatioSlot(ratio)];
		return SparkOpsAttentionExtra(
			s->base.stage.ops, f->queue, &paged, &extra, s->query, &l->sinks,
			s->records, s->attended, &base, f->t.host_positions,
			ratio == 2u ? s->host_last : f->t.host_positions);
	}
	return D41AttendSparse(s, f, &paged, &base, i);
}

static SparkStatus D41OutputGroups(D41State *s, const SparkDeviceFrame *f, const D41Layer *l)
{
	const D41Variant *v = s->v;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t g = 0u; g < v->groups && status == SPARK_STATUS_OK; g++ )
	{
		SparkDeviceWeight part = l->o_a;
		const uint64_t e = (uint64_t)DD_O_LORA * DD_GROUP_INPUT;
		const bool fp8 = l->o_a.scale.bytes != 0u;
		const uint64_t vals = fp8 ? e : e * 2u;
		const uint64_t sg = l->o_a.scale_group;
		const uint64_t scales = sg != 0u ? e / sg : e / SPARK_FP8_SCALE_K * 4u;
		part.values = SparkTensorSlice(l->o_a.values, g * vals, vals);
		if ( fp8 )
		{
			part.scale = SparkTensorSlice(l->o_a.scale, g * scales, scales);
		}
		const uint64_t ao = (uint64_t)g * DD_GROUP_INPUT * 2u;
		const uint64_t wo = (uint64_t)g * DD_O_LORA * 2u;
		const D41LinearReq grp = {
			SparkTensorSlice(s->attended, ao, s->attended.bytes - ao), v->query_width,
			&part, SparkTensorSlice(s->wo_a_out, wo, s->wo_a_out.bytes - wo),
			v->output_width, DD_GROUP_INPUT, DD_O_LORA
		};
		status = D41LinearOp(s, f, &grp);
	}
	return status;
}

static SparkStatus D41AttentionProject(
	D41State *s,
	const SparkDeviceFrame *f,
	uint32_t i)
{
	const D41Variant *v = s->v;
	const D41Layer *l = &s->layers[i];
	const uint32_t table = D41Ratio(i) > 0u ? 1u : 0u;
	const D41LinearReq qa = { s->quantized, DD_HIDDEN, &l->q_a, s->q_latent, DD_Q_LORA, DD_HIDDEN, DD_Q_LORA };
	const D41LinearReq qb = { s->q_normed, DD_Q_LORA, &l->q_b, s->query, v->query_width, DD_Q_LORA, v->query_width };
	const D41LinearReq kvl = { s->quantized, DD_HIDDEN, &l->kv, s->kv, DD_HEAD_DIM, DD_HIDDEN, DD_HEAD_DIM };
	SparkStatus status = D41LinearOp(s, f, &qa);
	SPARK_TRY(status, D41Norm(s, f, s->q_latent, l->q_norm, s->q_normed));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->q_normed, DD_Q_LORA, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41LinearOp(s, f, &qb));
	SPARK_TRY(status, D41Tail(s, f, &s->query_rope[table], s->query, f->t.positions));
	SPARK_TRY(status, D41LinearOp(s, f, &kvl));
	SPARK_TRY(status, D41Norm(s, f, s->kv, l->kv_norm, s->kv));
	SPARK_TRY(status, D41Tail(s, f, &s->key_rope[table], s->kv, f->t.positions));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->kv, DD_HEAD_DIM, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41Store(s, f, i, s->kv, f->t.positions));
	return status;
}

static SparkStatus D41Attention(void *raw, void *raw_frame, uint32_t i)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const D41Variant *v = s->v;
	const D41Layer *l = &s->layers[i];
	const uint32_t table = D41Ratio(i) > 0u ? 1u : 0u;
	const D41LinearReq ob = { s->wo_a_out, v->output_width, &l->o_b, s->partial, DD_HIDDEN, v->output_width, DD_HIDDEN };
	SparkStatus status = D41AttentionProject(s, f, i);
	if ( status == SPARK_STATUS_OK && D41KvSource(i) != 0u )
	{
		status = D41Compress(s, f, i);
	}
	if ( status == SPARK_STATUS_OK && D41IndexSource(i) != 0u && D41Longest(f, D41Ratio(i)) > DD_DENSE_KEYS )
	{
		status = D41Select(s, f, i);
	}
	SPARK_TRY(status, D41Attend(s, f, i));
	SPARK_TRY(status, D41Tail(s, f, &s->output_rope[table], s->attended, f->t.positions));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->attended, v->query_width, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41OutputGroups(s, f, l));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->wo_a_out, v->output_width, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41LinearOp(s, f, &ob));
	return status;
}

static SparkStatus D41AttentionReduce(void *raw, void *raw_frame, uint32_t i)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	(void)i;
	return SparkDeviceStageAllReduce(&s->base.stage, f->queue, s->partial, f->t.rows);
}

static SparkStatus D41HyperPost(void *raw, void *raw_frame, D41Part part)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const SparkHcParams p = D41HcParams(f);
	(void)part;
	return SparkOpsHcPostCombF32(
		s->base.stage.ops, f->queue, s->streams, s->post, s->comb, s->partial, &p);
}

static SparkStatus D41Finish(void *raw, void *raw_frame, uint32_t i)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	SparkDeviceStageLayerDone(&s->base.stage, i);
	return SparkDeviceStageDumpRows(
		&s->base.stage, f->queue, &f->t, s->streams, DD_RESIDUAL, i);
}

static SparkStatus D41MoeShared(
	D41State *s,
	const SparkDeviceFrame *f,
	const D41Layer *l,
	const SparkRouteParams *route,
	SparkStatus status)
{
	const uint32_t rows = f->t.rows;
	const uint32_t shared = s->v->shared_rows;
	const SparkSiluMulParams gated = {
		.rows = rows, .dimension = shared, .input_stride = 2u * shared,
		.output_stride = shared, .limit = SPARK_DSV41_FLASH_MODEL_SWIGLU_LIMIT
	};
	const D41LinearReq sh_gu = {
		s->quantized, DD_HIDDEN, &l->shared_gate_up,
		s->ffn.gate_up, 2u * shared, DD_HIDDEN, 2u * shared
	};
	const D41LinearReq sh_dn = {
		s->ffn.act, shared, &l->shared_down,
		s->shared_out, DD_HIDDEN, shared, DD_HIDDEN
	};
	SPARK_TRY(status, D41LinearOp(s, f, &sh_gu));
	SPARK_TRY(status, SparkOpsGatedMul(
		s->base.stage.ops, f->queue, s->ffn.gate_up, s->ffn.act,
		&gated, SPARK_GATED_SILU_GATE_LIMIT));
	SPARK_TRY(status, D41QdqInPlace(s, f, s->ffn.act, shared, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41LinearOp(s, f, &sh_dn));
	SPARK_TRY(status, SparkOpsRouteCombineShared(
		s->base.stage.ops, f->queue, s->experts.out, s->shared_out, s->partial, route));
	SPARK_TRY(status, SparkDeviceStageAllReduce(&s->base.stage, f->queue, s->partial, rows));
	return status;
}

static SparkStatus D41Moe(void *raw, void *raw_frame, uint32_t i)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const D41Variant *v = s->v;
	const D41Layer *l = &s->layers[i];
	const uint32_t rows = f->t.rows;
	const SparkDeviceRoutedFfnShape ffn = {
		v->local_experts, DD_TOP_K, DD_MOE_INTER, SPARK_GATED_SILU_GATE_LIMIT, 1u,
		SPARK_DSV41_FLASH_MODEL_SWIGLU_LIMIT, 0.0f, 0u
	};
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(
		&s->base.stage, f->queue, s->normed, l->router, l->router_bias,
		s->router_logits, &s->experts, rows, DD_HIDDEN, DD_EXPERTS,
		v->local_experts, DD_TOP_K, v->tp_degree,
		SPARK_DSV41_FLASH_MODEL_MOE_ROUTED_SCALING_FACTOR, 1u, 0u, 0u,
		SPARK_ROUTE_SCORE_SQRT_SOFTPLUS, DD_HIDDEN, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfnQdq(
		&s->base.stage, f->queue, &ffn, rows, &l->gate, &l->up, &l->down,
		&s->experts, s->quantized));
	return D41MoeShared(s, f, l, &route, status);
}

static SparkStatus D41End(void *raw, void *raw_frame, SparkStatus status)
{
	D41State *s = (D41State *)raw;
	const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	const SparkHcParams p = D41HcParams(f);
	const SparkNgramParams h = D41NgramParams(s, f);
	status = SparkOpsHcCollapse(s->base.stage.ops, f->queue, s->streams, s->pre, s->mixed, &p);
	SPARK_TRY(status, D41Norm(s, f, s->mixed, s->final_norm, f->t.hidden));
	SPARK_TRY(status, SparkOpsNgramHistoryMapped(
		s->base.stage.ops, f->queue, f->t.token_ids, 0, s->token_map,
		&f->t.sequences, SparkDeviceStageRecurrent(&s->base.stage, 1u, 0u), &h));
	SPARK_TRY(status, D41CheckEngramError(s));
	return status;
}

static SparkStatus D41KeepRows(
	void *model,
	const SparkStageRunnerStep *step,
	const uint32_t *kept,
	SparkDeviceQueue *queue)
{
	D41State *s = (D41State *)model;
	SparkDeviceStage *st = &s->base.stage;
	SparkDeviceStepTensors frame;
	SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageStepTables(st, step, &frame);
	SPARK_TRY(status, SparkDeviceStageKeepTables(st, step, kept, &keep));
	if ( status != SPARK_STATUS_OK || keep.rows == 0u )
	{
		return status;
	}
	const SparkCompressParams cp = {
		.rows = keep.rows, .sequences = keep.sequences.sequences,
		.width = DD_HEAD_DIM, .ratio = 2u, .state_stride = 2u * DD_HEAD_DIM, .commit = 1u
	};
	const SparkNgramParams np = {
		.rows = keep.rows, .sequences = keep.sequences.sequences,
		.orders = DD_ORDERS, .heads = DD_ENGRAM_HEADS,
		.pad_token = (int32_t)s->engram_pad, .block_token = -1,
		.history_stride = DD_ORDERS + 1u, .head_dimension = DD_ENGRAM_DIM, .commit = 1u
	};
	for ( uint32_t c = 0u; c < DD_CACHES - 1u && status == SPARK_STATUS_OK; c++ )
	{
		status = SparkOpsKvCompressSave(
			st->ops, queue, D41KeepSlice(s, s->keep_kv, c),
			D41KeepSlice(s, s->keep_score, c),
			SparkDeviceStageRecurrent(st, 0u, c), &keep.sequences,
			frame.positions, &keep.kept_rows, &cp);
	}
	SPARK_TRY(status, SparkOpsNgramHistoryMapped(
		st->ops, queue, frame.token_ids, &keep.kept_rows, s->token_map,
		&keep.sequences, SparkDeviceStageRecurrent(st, 1u, 0u), &np));
	return status;
}

static const D41ScheduleOps d41_schedule = {
	0u, D41Begin, 0, 0, D41LayerRows, D41HasRows, D41Engram, D41HyperMix,
	D41CollapseNorm, D41Attention, D41AttentionReduce, D41HyperPost,
	D41Moe, D41Tap, D41Finish, D41LayerEnd, D41End
};

static SparkStatus D41Step(
	void *model,
	const SparkStageRunnerStep *step,
	SparkDeviceQueue *queue)
{
	SparkDeviceFrame f;
	return D41ScheduleRun(&d41_schedule, model, step, queue, &f);
}

static const SparkDeviceStageSpec d41_spec = {
	sizeof(D41State), 0u, D41PreInit, D41Shapes, D41Configure,
	D41RecurrentPools, D41ScratchSlices, D41AfterReserve, D41BindWeights, 0, 0
};

static SparkStatus D41BindDevice(
	void *model,
	const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{
	return SparkDeviceStageModelBindDevice(&d41_spec, model, w, g);
}

#define DD_VARIANT(tp) \
	{ \
		(tp), \
		SPARK_DSV41_FLASH_MODEL_ATTENTION_HEAD_COUNT / (tp), \
		(SPARK_DSV41_FLASH_MODEL_ATTENTION_HEAD_COUNT / (tp)) * DD_HEAD_DIM, \
		SPARK_DSV41_FLASH_MODEL_OUTPUT_GROUP_COUNT / (tp), \
		(SPARK_DSV41_FLASH_MODEL_OUTPUT_GROUP_COUNT / (tp)) * DD_O_LORA, \
		DD_EXPERTS / (tp), DD_MOE_INTER / (tp), DD_ENGRAM_KV / (tp) \
	}

static const D41Variant d41_variants[4] = {
	DD_VARIANT(1u), DD_VARIANT(2u), DD_VARIANT(4u), DD_VARIANT(8u)
};

#include "inference/runner/device_stage_c.h"
SPARK_DEVICE_STAGE_DEFINE_TP4(
	SparkDsv41FlashDeviceStageModelAt, D41, flash, DD_TAG,
	"deepseek-v4.1-flash", &d41_spec, d41_variants,
	D41Close, D41Step, D41KeepRows, D41BindDevice)
