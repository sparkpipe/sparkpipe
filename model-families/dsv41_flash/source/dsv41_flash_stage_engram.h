#ifndef DSV41_FLASH_STAGE_ENGRAM_H
#define DSV41_FLASH_STAGE_ENGRAM_H

static inline uint32_t DfEngramIdsValid(const int64_t *ids, uint64_t count, uint64_t table_rows)
{
	if (!table_rows || (count && !ids))
		return 0u;
	for (uint64_t i = 0u; i < count; ++i)
		if (ids[i] < 0 || (uint64_t)ids[i] >= table_rows)
			return 0u;
	return 1u;
}

static void D41EngramFetch(void *arg)
{
	const D41EngramCall *c = arg;
	D41ModelState *s = c ? c->state : 0;
	if (!s)
		return;
	uint64_t cnt = (uint64_t)c->rows * D41_ENGRAM_COLUMNS;
	if (c->which >= 2u || c->rows > s->base.max_rows ||
			!DfEngramIdsValid(s->engram_ids_host, cnt, s->engram[c->which].table_rows)) {
		atomic_store_explicit(&s->engram_failed, 2u, memory_order_release);
		return;
	}
	if (!s->engram_file[c->which] || !s->engram_rows_host ||
			SparkRowFileFetch(s->engram_file[c->which], s->engram_ids_host, cnt,
				(int64_t)s->engram[c->which].first_row, s->engram_rows_host, D41_ENGRAM_HEAD_DIM))
		atomic_store_explicit(&s->engram_failed, 1u, memory_order_release);
}

static inline uint32_t DfAheadPop(D41EngramAhead *a, uint32_t *w, uint32_t *rows)
{
	while (!a->stop && !a->pending)
		pthread_cond_wait(&a->wake, &a->lock);
	if (a->stop)
		return 0u;
	*w = (a->pending & 1u) ? 0u : 1u;
	*rows = a->rows;
	a->pending &= ~(1u << *w);
	a->busy = 1u;
	return 1u;
}

static void *D41EngramAheadWork(void *arg)
{
	D41ModelState *s = arg;
	D41EngramAhead *a = &s->engram_ahead;
	uint32_t w = 0u, rows = 0u;
	pthread_mutex_lock(&a->lock);
	while (DfAheadPop(a, &w, &rows)) {
		pthread_mutex_unlock(&a->lock);
		uint64_t cnt = (uint64_t)rows * D41_ENGRAM_COLUMNS;
		uint32_t ok = rows <= s->base.max_rows &&
			DfEngramIdsValid(s->engram_ahead_ids_host[w], cnt, s->engram[w].table_rows);
		SparkStatus st = SPARK_STATUS_INTERNAL_ERROR;
		if (ok)
			st = (!s->engram_file[w] || !s->engram_ahead_rows_host[w]) ? SPARK_STATUS_IO_ERROR :
				SparkRowFileFetch(s->engram_file[w], s->engram_ahead_ids_host[w], cnt,
					(int64_t)s->engram[w].first_row, s->engram_ahead_rows_host[w], D41_ENGRAM_HEAD_DIM);
		pthread_mutex_lock(&a->lock);
		a->busy = 0u;
		a->finished |= 1u << w;
		if (st)
			a->failed |= (st == SPARK_STATUS_INTERNAL_ERROR ? 2u : 1u) << (2u * w);
		pthread_cond_broadcast(&a->done);
	}
	pthread_mutex_unlock(&a->lock);
	return 0;
}

static void D41EngramAheadStart(void *arg)
{
	const D41EngramCall *c = arg;
	D41EngramAhead *a = &c->state->engram_ahead;
	pthread_mutex_lock(&a->lock);
	while (a->busy)
		pthread_cond_wait(&a->done, &a->lock);
	a->rows = c->rows;
	a->pending = 3u;
	a->finished = 0u;
	a->failed = 0u;
	pthread_cond_signal(&a->wake);
	pthread_mutex_unlock(&a->lock);
}

static void D41EngramAheadJoin(void *arg)
{
	const D41EngramCall *c = arg;
	D41EngramAhead *a = &c->state->engram_ahead;
	uint32_t bit = 1u << c->which;
	pthread_mutex_lock(&a->lock);
	while (!(a->finished & bit))
		pthread_cond_wait(&a->done, &a->lock);
	uint32_t code = (a->failed >> (2u * c->which)) & 3u;
	if (code)
		atomic_store_explicit(&c->state->engram_failed, code, memory_order_release);
	pthread_mutex_unlock(&a->lock);
}

static void D41EngramHash(D41ModelState *s, uint32_t w, int64_t *ids)
{
	const SparkStageRunnerStep *step = s->cur_step;
	const D41Engram *e = &s->engram[w];
	const int32_t *hist = (const int32_t *)(s->recurrent + s->ring_bytes + s->compressor_bytes);
	uint32_t stride = (uint32_t)(s->recurrent_bytes / 4u);
	D41Grid g = DfGridX((step->rows + 63u) / 64u);
	if (step->tree)
		D41TreeNgramHashLaunchC(g, s->cur_stream, step->token_ids, s->token_map, step->positions,
			step->parent_rows, step->recurrent_index, hist, stride, e->multipliers, e->primes,
			e->offsets, ids, step->rows, D41_ENGRAM_ORDERS, D41_ENGRAM_HEADS, s->engram_pad);
	else
		D41NgramHashLaunchC(g, s->cur_stream, step->token_ids, s->token_map, step->positions,
			s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
			step->recurrent_index, hist, stride, e->multipliers, e->primes, e->offsets, ids,
			step->rows, D41_ENGRAM_ORDERS, D41_ENGRAM_HEADS, s->engram_pad, -1, 0u);
}

static D41EngramCall *D41EngramCallOf(D41ModelState *s, uint32_t w, uint32_t rows)
{
	D41EngramCall *c = &s->engram_calls[(uint64_t)w * (s->base.max_rows + 1u) + rows];
	c->state = s;
	c->which = w;
	c->rows = rows;
	return c;
}

static SparkStatus D41EngramAheadBegin(D41ModelState *s)
{
	uint32_t rows = s->cur_step->rows;
	s->engram_ahead_step = 0u;
	if (!s->engram_ahead.started || rows <= SPARK_STAGE_RUNNER_GRAPH_ROWS)
		return SPARK_STATUS_OK;
	for (uint32_t w = 0u; w < 2u; ++w)
		D41EngramHash(s, w, s->engram_ahead_ids[w]);
	D41_TRY(DfHostLaunch(s->cur_stream, D41EngramAheadStart, D41EngramCallOf(s, 0u, rows)));
	s->engram_ahead_step = rows;
	return D41Launched();
}

static void D41NgramHistory(D41ModelState *s, const SparkStageRunnerStep *step, const uint32_t *kept)
{
	const int32_t *hist = (const int32_t *)(s->recurrent + s->ring_bytes + s->compressor_bytes);
	D41NgramHistoryLaunchC(DfGridX((step->sequences + 63u) / 64u), s->cur_stream, step->token_ids,
		s->token_map, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
		hist, (uint32_t)(s->recurrent_bytes / 4u), step->sequences, D41_ENGRAM_ORDERS,
		kept ? 1u : step->commit, kept);
}

static inline uint32_t DfEngramMaxCap(const uint32_t *ch, uint32_t w)
{
	uint32_t cap = 0u, base = w * D41_TP * D41_TP;
	for (uint32_t i = 0u; i < D41_TP * D41_TP; ++i)
		if (ch[base + i] > cap)
			cap = ch[base + i];
	return cap ? (cap + 7u) / 8u * 8u : 8u;
}

static SparkStatus D41EngramPlanExchange(D41ModelState *s)
{
	uint32_t rows = s->cur_step->rows, *ch = s->exchange_counts_host + D41_TP * D41_TP;
	for (uint32_t w = 0u; w < 2u; ++w)
		D41EngramSlotsLaunchC(D41_TP, DfGridX(D41_TP), s->cur_stream,
			w == 0u ? s->engram_ids : s->engram_ids_next, rows, s->own_rows, D41_ENGRAM_COLUMNS,
			s->engram[w].part, s->engram[w].table_rows,
			s->engram_slot + (uint64_t)w * s->base.max_rows * D41_ENGRAM_COLUMNS,
			s->engram_counts + w * D41_TP * D41_TP);
	if (D41Launched())
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if (rows <= 128u) {
		s->engram_capacity[0] = s->own_rows * D41_ENGRAM_COLUMNS;
		s->engram_capacity[1] = s->own_rows * D41_ENGRAM_COLUMNS;
		return SPARK_STATUS_OK;
	}
	if (SparkGpuMemcpyAsync(ch, s->engram_counts, 2u * D41_TP * D41_TP * sizeof(*ch),
			SPARK_GPU_COPY_DEVICE_TO_HOST, s->cur_stream) ||
		SparkGpuStreamSynchronize(s->cur_stream))
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for (uint32_t w = 0u; w < 2u; ++w) {
		uint32_t cap = DfEngramMaxCap(ch, w);
		if (cap > s->own_rows * D41_ENGRAM_COLUMNS)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s->engram_capacity[w] = cap;
	}
	return SPARK_STATUS_OK;
}

static inline SparkGpuError DfEngramGate(D41ModelState *s, const D41Engram *e,
	const uint16_t *kv, uint32_t rows)
{
	uint16_t *st = s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN;
	if (!st || !kv || !e->q_weight)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (!e->k_weight || !rows)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return D41Skl2_d41_engram_gate_256(rows, D41K_HC, 1u, 0u, 1u, s->cur_stream,
		st, kv, e->q_weight, e->k_weight, D41K_HC, D41_HIDDEN, D41_EPS);
}

static SparkStatus D41EngramFinishOwn(D41ModelState *s, const D41Engram *e, uint32_t own)
{
	D41_LM(DfQdq(s, &e->wkv_whole, s->engram_kv_local, s->engram_kv, own));
	D41_GPU(DfEngramGate(s, e, s->engram_kv, own));
	return D41Launched();
}

static SparkStatus D41EngramExchange(D41ModelState *s, uint32_t w, const int64_t *ids)
{
	const D41Engram *e = &s->engram[w];
	uint32_t rows = s->cur_step->rows, own = s->own_rows, cap = s->engram_capacity[w];
	const uint32_t *slot = s->engram_slot + (uint64_t)w * s->base.max_rows * D41_ENGRAM_COLUMNS;
	D41EngramPackLaunchC(DfGridX(rows), s->cur_stream, ids, slot, e->payload, e->scale,
		own, D41_ENGRAM_COLUMNS, e->first_row, e->local_rows, cap, s->engram_send);
	D41_TRY(D41Round(s, ALL_TO_ALL, cap, D41K_ENGRAM_RECORD_BYTES / 2u, s->engram_send, s->engram_received));
	D41EngramUnpackLaunchC(DfGridXY(own, D41_ENGRAM_COLUMNS), s->cur_stream, ids, slot,
		s->engram_received, rows, s->own_first, D41_ENGRAM_COLUMNS, e->part, e->table_rows,
		cap, s->engram_kv_local);
	return D41EngramFinishOwn(s, e, own);
}

static SparkStatus DfEngramHostSync(D41ModelState *s, SparkGpuStream st, uint32_t w, uint32_t rows, uint32_t ahead)
{
	D41EngramCall *call = D41EngramCallOf(s, w, rows);
	SparkGpuHostFunction fn = ahead ? D41EngramAheadJoin : D41EngramFetch;
	SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
	if (SparkGpuStreamIsCapturing(st, &cap) == SPARK_GPU_SUCCESS && cap != SPARK_GPU_CAPTURE_STATUS_NONE)
		return DfHostLaunch(st, fn, call);
	D41_GPU(SparkGpuStreamSynchronize(st));
	fn(call);
	uint32_t err = atomic_exchange_explicit(&s->engram_failed, 0u, memory_order_acq_rel);
	uint32_t has_rd = D41_TP > 1u && s->base.services && s->base.services->round;
	if (has_rd && s->engram_ids_host && s->engram_ids) {
		uint64_t fslot = (uint64_t)s->base.max_rows * D41_ENGRAM_COLUMNS;
		*(uint64_t *)&s->engram_ids_host[fslot] = (uint64_t)err;
		D41_TRY(D41Round(s, ALL_REDUCE_MAX_U64, 1u, 1u, &s->engram_ids[fslot], &s->engram_ids[fslot]));
		D41_GPU(SparkGpuStreamSynchronize(st));
		err = (uint32_t)(*(uint64_t *)&s->engram_ids_host[fslot]);
	}
	if (err)
		return DfFail(err >= 2u ? SPARK_STATUS_INTERNAL_ERROR : SPARK_STATUS_IO_ERROR,
			"engram table read failed (%u) from %s", err, s->engram_path);
	return SPARK_STATUS_OK;
}

static SparkStatus DfEngramGather(D41ModelState *s, uint32_t w, uint32_t rows, uint32_t ahead)
{
	const D41Engram *e = &s->engram[w];
	D41Grid g = DfGridXY(rows, D41_ENGRAM_COLUMNS);
	SparkGpuStream st = s->cur_stream;
	if (ahead) {
		D41_TRY(DfEngramHostSync(s, st, w, rows, 1u));
		D41NgramGatherFetchedE8m0LaunchC(g, st, s->engram_ahead_ids[w], s->engram_ahead_rows[w],
			e->scale, s->engram_embed, e->first_row, e->local_rows, D41_ENGRAM_COLUMNS, D41_ENGRAM_HEAD_DIM);
	} else if (D41_ENGRAM_DISK) {
		D41_TRY(DfEngramHostSync(s, st, w, rows, 0u));
		D41NgramGatherFetchedE8m0LaunchC(g, st, s->engram_ids, s->engram_rows, e->scale,
			s->engram_embed, e->first_row, e->local_rows, D41_ENGRAM_COLUMNS, D41_ENGRAM_HEAD_DIM);
	} else {
		D41NgramGatherE8m0LaunchC(g, st, w ? s->engram_ids_next : s->engram_ids, e->payload,
			e->scale, s->engram_embed, e->first_row, e->local_rows, D41_ENGRAM_COLUMNS, D41_ENGRAM_HEAD_DIM);
	}
	return D41Launched();
}

static SparkStatus DfEngramPrep(D41ModelState *s, uint32_t w, uint32_t ahead, uint32_t own)
{
	if (!ahead && (D41_ENGRAM_DISK || !w))
		D41EngramHash(s, w, s->engram_ids);
	if (!D41_ENGRAM_DISK && !w) {
		D41EngramHash(s, 1u, s->engram_ids_next);
		D41NgramHistory(s, s->cur_step, 0);
		if (own && D41EngramPlanExchange(s))
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41EngramApply(D41ModelState *s, uint32_t w)
{
	uint32_t rows = s->cur_step->rows, split = rows <= D41_ENGRAM_SPLIT_ROWS, ahead = s->engram_ahead_step == rows;
	uint32_t ar_rows = split ? 2u * rows : (rows * D41_ENGRAM_EMBED + D41_HIDDEN - 1u) / D41_HIDDEN;
	uint32_t ar_width = split ? D41_ENGRAM_HALF : D41_HIDDEN;
	uint32_t own = (D41_WHOLE && !split && !s->row_invariant) ? s->own_rows : 0u;
	const D41Engram *e = &s->engram[w];
	D41_TRY(DfEngramPrep(s, w, ahead, own));
	if (!D41_ENGRAM_DISK && own)
		return D41EngramExchange(s, w, w ? s->engram_ids_next : s->engram_ids);
	uint64_t eb = (own ? (uint64_t)own * D41_TP * D41_ENGRAM_EMBED : (uint64_t)ar_rows * ar_width) * 2u;
	SparkGpuMemsetAsync(s->engram_embed, 0, eb, s->cur_stream);
	D41_TRY(DfEngramGather(s, w, rows, ahead));
	if (own) {
		D41_TRY(D41Round(s, REDUCE_SCATTER_SUM_BF16, 2u * own * D41_TP, D41_ENGRAM_HALF,
			s->engram_embed, s->engram_kv_local));
		return D41EngramFinishOwn(s, e, own);
	}
	D41_TRY(D41Round(s, ALL_REDUCE_SUM_BF16, ar_rows, ar_width, s->engram_embed, s->engram_embed));
	D41_LM(DfQdq(s, &e->wkv, s->engram_embed, s->engram_kv_local, rows));
	D41_TRY(D41Round(s, ALL_GATHER, rows * D41_ENGRAM_KV_PARTS,
		D41_ENGRAM_KV_LOCAL / D41_ENGRAM_KV_PARTS, s->engram_kv_local, s->engram_kv_gathered));
	D41_GPU(NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_ENGRAM_KV_ROWS / 8u), rows,
		1u, 0u, 1u, s->cur_stream, s->engram_kv_gathered, s->engram_kv, rows, D41_ENGRAM_KV_LOCAL, D41_TP, 0u));
	D41PadZeroBf16(s->engram_kv + (uint64_t)rows * D41_ENGRAM_KV_ROWS, s->own_pad, D41_ENGRAM_KV_ROWS, s->cur_stream);
	D41_GPU(DfEngramGate(s, e, s->engram_kv + (uint64_t)s->own_first * D41_ENGRAM_KV_ROWS,
		s->own_rows ? s->own_rows : rows));
	return D41Launched();
}

static SparkStatus DfCompressProj(D41ModelState *s, const D41Layer *l, uint32_t ratio, float * const c_buf[2])
{
	uint32_t rows = s->cur_step->rows;
	if (D41_ROWS && s->own_rows && !s->x_complete) {
		uint32_t own = s->own_rows;
		float *okv = s->own_c, *osc = s->own_c + (uint64_t)own * D41_HEAD_DIM;
		uint64_t rio = DfPio(0u, own, D41_HIDDEN, D41_HEAD_DIM);
		D41_LM(DfProjF32(s, l->c_wkv, s->own_x, okv, rio));
		if (ratio > 1u)
			D41_LM(DfProjF32(s, l->c_wgate, s->own_x, osc, rio));
		D41_TRY(D41Round(s, ALL_GATHER, own, 2u * D41_HEAD_DIM, okv, c_buf[0]));
		return ratio > 1u ? D41Round(s, ALL_GATHER, own, 2u * D41_HEAD_DIM, osc, c_buf[1]) : SPARK_STATUS_OK;
	}
	if (ratio > 1u && (rows <= LM_SKINNY_ROWS_WIDE || s->row_invariant)) {
		LmSkinnyDenseTarget t[2] = {
			{.weight = (const uint8_t *)l->c_wkv, .output_f32 = c_buf[0],
				.output_dimension = D41_HEAD_DIM, .scale = LmScaleTensorNone()},
			{.weight = (const uint8_t *)l->c_wgate, .output_f32 = c_buf[1],
				.output_dimension = D41_HEAD_DIM, .scale = LmScaleTensorNone()}
		};
		D41_LM(LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, s->x, rows, D41_HIDDEN, s->cur_stream,
			s->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u));
		return SPARK_STATUS_OK;
	}
	uint64_t rio = DfPio(0u, rows, D41_HIDDEN, D41_HEAD_DIM);
	D41_LM(DfProjF32(s, l->c_wkv, s->x, c_buf[0], rio));
	if (ratio > 1u)
		D41_LM(DfProjF32(s, l->c_wgate, s->x, c_buf[1], rio));
	return SPARK_STATUS_OK;
}

static SparkStatus DfCompressStore(D41ModelState *s, const D41Layer *l, uint32_t rows, uint32_t index)
{
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t ratio = D41Ratio(index), cache = D41CacheIndex(index);
	D41_LM(DfProjBf16(s, l->idx_wk, s->c_latent, s->idx_key, DfPio(0u, rows, D41_HEAD_DIM, D41_INDEX_DIM)));
	D41CompressFinishStoreLaunchC(cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS, D41_SLOT_BYTES,
		DfGridX(rows), s->cur_stream, s->latent_views[cache], s->c_latent, s->idx_key, l->idx_kn,
		step->positions, 1 - (int32_t)ratio, s->compress_frequency, s->emit_row,
		step->sequence_of_row, D41_INDEX_DIM, D41_EPS);
	return D41Launched();
}

static SparkStatus D41Compress(D41ModelState *s, const D41Layer *l, uint32_t index)
{
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t rows = step->rows, ratio = D41Ratio(index), cache = D41CacheIndex(index);
	uint32_t ver = ratio > 1u && !step->commit;
	if (ver && (rows > D41_VERIFY_ROWS || cache >= D41_PAIR_CACHES))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	uint64_t voff = (uint64_t)cache * D41_VERIFY_ROWS * D41_HEAD_DIM;
	float *cb[2];
	cb[0] = ver ? s->verify_c_kv + voff : s->c_kv;
	cb[1] = ver ? s->verify_c_score + voff : s->c_score;
	D41_TRY(DfCompressProj(s, l, ratio, cb));
	float *cs = (float *)(s->recurrent + s->ring_bytes) + (uint64_t)cache * 2u * D41_HEAD_DIM;
	uint32_t s_stride = (uint32_t)(s->recurrent_bytes / 4u);
	uint32_t save_commit = ratio > 1u && step->commit;
	uint32_t save_inline = save_commit && !step->tree && rows == 1u;
	D41CompressorRowsLaunchC(DfGridX(rows), s->cur_stream, cb[0], cb[1], s->c_latent, s->emit_row, cs,
		step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
		step->recurrent_index, ratio, s_stride, D41_HEAD_DIM, step->tree ? step->slots : 0,
		step->tree ? step->parent_rows : 0, l->c_norm, D41_EPS, save_inline);
	if (save_commit && !save_inline)
		D41CompressorSaveLaunchC(DfGridX(rows), s->cur_stream, cb[0], cb[1], cs, step->positions,
			s->row_lane, s->row_ordinal, step->sequence_row_begin, step->recurrent_index,
			rows, ratio, s_stride, D41_HEAD_DIM, step->commit, 0, 0);
	return DfCompressStore(s, l, rows, index);
}

static SparkStatus D41CandidateBlocks(D41ModelState *s, const uint32_t *bound, const uint32_t *length)
{
	const SparkStageRunnerStep *step = s->cur_step;
	SparkGpuStream st = s->cur_stream;
	uint32_t rows = step->rows, keep = s->local_block_keep;
	SparkKvShard blocks = {D41_TP, s->shard.rank, 1u};
	if (!s->local_scores || !step->sequence_of_row || !length || !bound)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (!s->block_scores || !rows || (uint64_t)s->local_block_stride * s->shard.grain < s->step_score_stride)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41_GPU(D41Skl2_d41_shard_block_max_256(rows, 1u, 1u, 0u, 1u, st, s->local_scores, s->step_score_stride,
		&s->shard, step->sequence_of_row, length, bound, s->block_scores, s->local_block_stride));
	D41_GPU(LmTopkExactLaunchC(s->block_scores, rows, s->local_block_stride, keep, LM_TOPK_EXACT_CHUNK,
		LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions, s->topk_entries,
		s->block_local_selected, st, 0, 0, 0, 0u, 1u));
	D41_GPU(LmIndexShardCandidatePackLaunchC(blocks, s->block_scores, s->local_block_stride,
		s->block_local_selected, keep, rows, s->block_candidates, st));
	for (uint32_t first = 0u; first < rows; first += D41_SELECTION_CHUNK) {
		uint32_t count = rows - first < D41_SELECTION_CHUNK ? rows - first : D41_SELECTION_CHUNK;
		D41_TRY(D41Round(s, ALL_GATHER, count * s->block_round_parts, keep * 4u / s->block_round_parts,
			s->block_candidates + (uint64_t)first * keep, s->block_gathered));
		D41_GPU(LmIndexShardCandidateTopkLaunchC(D41_CANDIDATE_BLOCKS, s->block_gathered,
			(uint64_t)count * keep, D41_TP, keep, count, s->global_block_stride,
			s->global_block_keep, 0u, s->block_selected, st));
		D41_GPU(D41Skl2_d41_shard_block_mask_256(count, 1u, 1u, 0u, 1u, st, s->global_block_stride,
			s->block_selected, s->global_block_keep, &blocks,
			s->block_mask + (uint64_t)first * s->local_block_stride, s->local_block_stride));
	}
	return D41Launched();
}

static SparkStatus D41IndexQuerySkip(D41ModelState *s, const D41Layer *l, uint64_t idx_smax,
	uint16_t *packed, const uint32_t * const len_bnd[2])
{
	uint32_t index = DfHi(idx_smax), smax = DfLo(idx_smax), rows = s->cur_step->rows;
	uint32_t lw = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	if (s->candidate_blocks && index >= D41_CANDIDATE_SOURCE && D41Ratio(index) != 1u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	s->sk_len = smax ? len_bnd[0] : 0;
	s->sk_bnd = smax ? len_bnd[1] : 0;
	s->sk_max = smax;
	int32_t rc = DfProjBf16(s, l->idx_wp, s->x, s->idx_w_full, DfPio(0u, rows, D41_HIDDEN, D41_LOCAL_INDEX_HEADS));
	s->sk_max = 0u;
	s->sk_len = 0;
	s->sk_bnd = 0;
	D41_LM(rc);
	float sc = (float)(1.0 / sqrt((double)D41_INDEX_DIM) / sqrt((double)D41_INDEX_HEADS));
	D41IndexQueryPrepLaunchC(DfGridXY(rows, D41_LOCAL_INDEX_HEADS), s->cur_stream, s->idx_pack_local,
		s->idx_w_full, s->cur_step->positions, s->compress_frequency, D41_LOCAL_INDEX_HEADS,
		D41_INDEX_DIM, sc, smax ? s->cur_step->sequence_of_row : 0, len_bnd[0], len_bnd[1],
		smax, s->rope_sc_compress);
	if (packed)
		D41IndexPackLaunchC(DfGridX(rows), s->cur_stream, s->idx_pack_local, s->idx_w_full,
			packed, lw, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	return D41Launched();
}

static inline const uint16_t *DfFastQPtr(const D41ModelState *s, uint32_t cfl, uint64_t qoff)
{
	uint32_t use_loc = D41_ROWS && (((cfl >> 5) & 1u) || ((cfl >> 3) & 1u) == 0u);
	const uint16_t *base = use_loc ? s->idx_pack_local : s->idx_query;
	return base + qoff * D41_INDEX_HEADS * D41_INDEX_DIM;
}

static uint32_t DfIndexFastRun(D41ModelState *s, uint64_t ps_cache_fl, uint64_t first_cnt,
	uint64_t str_dl, const uint32_t * const len_bnd_m[3])
{
	uint32_t ps = DfHi(ps_cache_fl), cfl = DfLo(ps_cache_fl), cache = cfl & 7u;
	uint32_t first = DfHi(first_cnt), count = DfLo(first_cnt), stride = DfHi(str_dl);
	uint64_t k_cb = (uint64_t)stride * 64u, k_b = (k_cb + (uint64_t)stride * 4u + 127u) & ~127ull;
	uint64_t q_cb = (uint64_t)count * D41_INDEX_HEADS * 64u;
	uint64_t qoff = ((cfl >> 5) & 1u) ? first - s->own_first : first;
	uint8_t *sc = (uint8_t *)(D41_WHOLE ? s->moe_send : s->expert_act);
	uint32_t *kc = (uint32_t *)sc, *ks = (uint32_t *)(sc + k_cb), *qc = (uint32_t *)(sc + k_b);
	const uint32_t *seqs = s->cur_step->sequence_of_row + first;
	if ((cfl >> 4) & 1u)
		D41PackIndexKeysMxfp4LaunchC(ps, D41_SLOT_BYTES,
			DfGridX((uint32_t)(((uint64_t)stride * 16u + 255u) / 256u)),
			s->cur_stream, s->index_views[cache], seqs, len_bnd_m[0], stride, kc, ks);
	uint64_t qo = (uint64_t)count * D41_INDEX_HEADS * (D41_INDEX_DIM / 8u);
	D41PackIndexQueriesMxfp4LaunchC(DfGridX((uint32_t)((qo + 255u) / 256u)), s->cur_stream,
		DfFastQPtr(s, cfl, qoff), qc, sc + k_b + q_cb, qo);
	D41IndexScoreMxfp4LaunchC((cfl >> 3) & 1u, DfGridXY((stride + 255u) / 256u, (count + 7u) / 8u),
		s->cur_stream, qc, (const uint32_t *)(sc + k_b + q_cb), s->idx_w_full + qoff * D41_INDEX_HEADS,
		kc, ks, s->index_views[cache].shard, seqs, len_bnd_m[0], len_bnd_m[1],
		(const uint8_t *)len_bnd_m[2], s->local_block_stride, count, stride, s->local_scores, DfLo(str_dl));
	return len_bnd_m[2] ? 2u : 1u;
}

static uint32_t DfIndexScoreFast(D41ModelState *s, uint64_t ps_cache_fl, uint64_t first_cnt,
	uint64_t str_dl, const uint32_t * const len_bnd_m[3])
{
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t cache = DfLo(ps_cache_fl) & 7u, count = DfLo(first_cnt), stride = DfHi(str_dl);
	uint64_t act_b = (D41_WHOLE ? (uint64_t)D41_TP * s->base.max_rows * D41_MOE_ROW_ELEMENTS :
		(uint64_t)s->base.max_rows * D41_TOPK * D41_MOE_INTER) * 2u;
	uint64_t k_b = ((uint64_t)stride * 68u + 127u) & ~127ull;
	uint64_t q_b = ((uint64_t)count * D41_INDEX_HEADS * 68u + 127u) & ~127ull;
	if (step->sequences != 1u || step->tree || count < 8u || (stride & 7u))
		return 0u;
	if (!LmKvViewIsConfigured(s->index_views[cache].pages) || k_b + q_b > act_b)
		return 0u;
	return DfIndexFastRun(s, ps_cache_fl, first_cnt, str_dl, len_bnd_m);
}

static SparkStatus DfShardTopk(D41ModelState *s, uint32_t cache, uint32_t rows)
{
	SparkGpuStream st = s->cur_stream;
	D41_GPU(LmTopkExactLaunchC(s->local_scores, rows, s->step_score_stride, D41_INDEX_TOPK,
		LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions,
		s->topk_entries, s->local_selected, st, 0, 0, 0, 0u, 1u));
	D41_GPU(LmIndexShardCandidatePackLaunchC(s->index_views[cache].shard, s->local_scores,
		s->step_score_stride, s->local_selected, D41_INDEX_TOPK, rows, s->candidates, st));
	D41_TRY(D41Round(s, ALL_GATHER, rows, D41_INDEX_TOPK * 4u, s->candidates, s->candidates_gathered));
	D41_GPU(LmIndexShardCandidateTopkLaunchC(D41_INDEX_TOPK, s->candidates_gathered,
		(uint64_t)rows * D41_INDEX_TOPK, D41_TP, D41_INDEX_TOPK, rows,
		s->global_score_stride, D41_INDEX_TOPK, 1u, s->selected, st));
	return D41Launched();
}

static SparkStatus D41SelectShard(D41ModelState *s, uint64_t ps_idx, const uint32_t * const len_bnd[2],
	const uint16_t *packed, uint64_t r_stride)
{
	const SparkStageRunnerStep *step = s->cur_step;
	SparkGpuStream st = s->cur_stream;
	uint32_t ps = DfHi(ps_idx), index = DfLo(ps_idx), rows = step->rows, cache = D41CacheIndex(index);
	const uint8_t *am = (s->step_blocks && index > D41_CANDIDATE_SOURCE) ? s->block_mask : 0;
	D41IndexUnpackLaunchC(DfGridXY(rows, D41_TP), st, packed, r_stride, s->idx_query, s->idx_w_full,
		D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	const uint32_t *lbm[3] = {len_bnd[0], len_bnd[1], (const uint32_t *)am};
	uint32_t fast = DfIndexScoreFast(s, DfDim(ps, cache | 24u), DfDim(0u, rows),
		DfDim(s->step_score_stride, 0u), lbm);
	if (!fast)
		D41_GPU(LmWeightedSparseScoreLaunchC(ps, D41_SLOT_BYTES, D41_INDEX_HEADS, D41_INDEX_DIM,
			1u, 0u, 0, s->index_views[cache], s->idx_query, s->idx_w_full, step->sequence_of_row,
			len_bnd[0], len_bnd[1], rows, s->step_score_stride, 1.0f, s->local_scores, st,
			D41ForkPositions(s, step, D41Ratio(index)), D41SlotOffsets(s, step, D41Ratio(index)), 0u));
	if (s->step_blocks && index == D41_CANDIDATE_SOURCE) {
		D41_TRY(D41CandidateBlocks(s, len_bnd[1], len_bnd[0]));
	} else if (am && fast < 2u) {
		uint64_t sp = (s->step_score_stride + 4095u) / 4096u;
		D41_GPU(D41Skl2_d41_shard_block_apply_256((uint32_t)(sp < 256u ? sp : 256u), rows, 1u, 0u, 1u,
			st, s->local_scores, s->step_score_stride, D41_GRAIN, s->block_mask, s->local_block_stride));
	}
	return DfShardTopk(s, cache, rows);
}

static SparkStatus DfWholeBlocks(D41ModelState *s, uint64_t first_cnt, uint32_t stride,
	const uint32_t * const len_bs[2])
{
	uint32_t first = DfHi(first_cnt), count = DfLo(first_cnt), keep = s->local_block_keep;
	uint32_t bd = !s->dump ? D41_CANDIDATE_ROWS : 0u;
	uint32_t *bc = s->block_local_selected + (uint64_t)first * keep;
	const uint32_t *seqs = s->cur_step->sequence_of_row + first;
	const uint32_t *bseq = bd ? seqs : 0;
	const uint32_t *blen = bd ? len_bs[0] : 0;
	const uint32_t *bbnd = bd ? len_bs[1] : 0;
	D41WholeBlockMaxLaunchC(DfGridXY((s->local_block_stride + D41_THREADS - 1u) / D41_THREADS, count),
		s->cur_stream, s->local_scores, stride, seqs, len_bs[0], len_bs[1],
		s->block_scores, s->local_block_stride, D41_GRAIN, bd);
	D41_GPU(D41TopkExactLaunchC(s->block_scores, count, s->local_block_stride, keep, bc,
		s->cur_stream, bseq, blen, bbnd, bd, D41_GRAIN, s->topk_values, s->topk_positions, s->topk_entries));
	D41WholeBlockMaskLaunchC(DfGridX(count), s->cur_stream, s->block_scores, bc, keep,
		s->block_mask + (uint64_t)first * s->local_block_stride, s->local_block_stride,
		bseq, blen, bbnd, D41_GRAIN, bd);
	return SPARK_STATUS_OK;
}

static SparkStatus DfWholeTopk(D41ModelState *s, uint32_t cache, uint64_t first_cnt,
	uint32_t stride, const uint32_t * const len_bs[2])
{
	uint32_t first = DfHi(first_cnt), count = DfLo(first_cnt), dl = !s->dump ? D41_INDEX_TOPK : 0u;
	const uint32_t *seqs = s->cur_step->sequence_of_row + first;
	uint32_t *sel = s->own_rows ? s->own_selected + (uint64_t)(first - s->own_first) * D41_INDEX_TOPK :
		s->selected + (uint64_t)first * D41_INDEX_TOPK;
	if (stride >= D41_INDEX_TOPK) {
		D41_GPU(D41TopkExactLaunchC(s->local_scores, count, stride, D41_INDEX_TOPK, sel,
			s->cur_stream, dl ? seqs : 0, dl ? len_bs[0] : 0, dl ? len_bs[1] : 0, dl, 1u,
			s->topk_values, s->topk_positions, s->topk_entries));
		return SPARK_STATUS_OK;
	}
	uint32_t *chosen = s->local_selected + (uint64_t)first * D41_INDEX_TOPK;
	D41U32x2 *cand = s->candidates + (uint64_t)first * D41_INDEX_TOPK;
	D41_GPU(LmTopkExactLaunchC(s->local_scores, count, stride, D41_INDEX_TOPK, LM_TOPK_EXACT_CHUNK,
		LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions, s->topk_entries,
		chosen, s->cur_stream, 0, 0, 0, 0u, 1u));
	D41_GPU(LmIndexShardCandidatePackLaunchC(s->index_views[cache].shard, s->local_scores, stride,
		chosen, D41_INDEX_TOPK, count, cand, s->cur_stream));
	D41_GPU(LmIndexShardCandidateTopkLaunchC(D41_INDEX_TOPK, cand, (uint64_t)count * D41_INDEX_TOPK,
		1u, D41_INDEX_TOPK, count, s->global_score_stride, D41_INDEX_TOPK, 1u, sel, s->cur_stream));
	return SPARK_STATUS_OK;
}

static SparkStatus DfWholeChunk(D41ModelState *s, uint64_t ps_idx, uint64_t first_cnt,
	uint32_t stride, const uint32_t * const len_bnd[2])
{
	uint32_t ps = DfHi(ps_idx), index = DfLo(ps_idx), cache = D41CacheIndex(index), ratio = D41Ratio(index);
	uint32_t first = DfHi(first_cnt), count = DfLo(first_cnt), dl = !s->dump ? D41_INDEX_TOPK : 0u;
	uint32_t qloc = D41_ROWS && s->own_rows, qoff = qloc ? first - s->own_first : first;
	const uint16_t *rq = (D41_ROWS ? s->idx_pack_local : s->idx_query) +
		(uint64_t)qoff * D41_INDEX_HEADS * D41_INDEX_DIM;
	const uint32_t *bs = len_bnd[1] + first;
	const uint8_t *am = (s->step_blocks && index > D41_CANDIDATE_SOURCE) ?
		s->block_mask + (uint64_t)first * s->local_block_stride : 0;
	uint32_t cfl = cache | ((first == s->own_first) << 4) | (qloc << 5);
	const uint32_t *lbm[3] = {len_bnd[0], bs, (const uint32_t *)am};
	if (!DfIndexScoreFast(s, DfDim(ps, cfl), first_cnt, DfDim(stride, dl), lbm)) {
		const uint32_t *fk = D41ForkPositions(s, s->cur_step, ratio);
		const uint32_t *of = D41SlotOffsets(s, s->cur_step, ratio);
		D41_GPU(D41IndexScoreDirectLaunchC(ps, D41_SLOT_BYTES, DfGridXY((stride + 255u) / 256u, count),
			s->cur_stream, rq, s->idx_w_full + (uint64_t)qoff * D41_INDEX_HEADS,
			s->index_views[cache], s->cur_step->sequence_of_row + first, len_bnd[0], bs, am,
			s->local_block_stride, count, stride, 1.0f, s->local_scores,
			fk ? fk + first : 0, of ? of + first : 0, dl));
	}
	const uint32_t *lbs[2] = {len_bnd[0], bs};
	if (s->step_blocks && index == D41_CANDIDATE_SOURCE)
		D41_TRY(DfWholeBlocks(s, first_cnt, stride, lbs));
	return DfWholeTopk(s, cache, first_cnt, stride, lbs);
}

static SparkStatus D41SelectWhole(D41ModelState *s, uint32_t ps, uint32_t index,
	const uint32_t * const len_bnd[2])
{
	uint32_t rows = s->cur_step->rows, ratio = D41Ratio(index);
	uint32_t stride = ratio == 2u ? s->step_ratio2_stride : s->step_score_stride;
	uint32_t own = s->own_rows, begin = s->own_first, end = (own && begin + own < rows) ? begin + own : rows;
	if (!D41_ROWS)
		D41IndexUnpackLaunchC(DfGridXY(rows, D41_TP), s->cur_stream, s->q_gathered,
			(uint64_t)rows * D41_INDEX_PACK, s->idx_query, s->idx_w_full,
			D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	uint64_t fits = (uint64_t)s->select_rows * s->local_score_stride / stride;
	uint32_t fit_r = fits < (uint64_t)s->base.max_rows ? (uint32_t)fits : s->base.max_rows;
	uint32_t chunk = ratio != 2u ? s->select_rows : fit_r;
	for (uint32_t first = begin; first < end; first += chunk) {
		uint32_t count = end - first < chunk ? end - first : chunk;
		D41_TRY(DfWholeChunk(s, DfDim(ps, index), DfDim(first, count), stride, len_bnd));
	}
	if (!D41_ROWS && own)
		return D41Round(s, ALL_GATHER, own, D41_INDEX_TOPK * 2u, s->own_selected, s->selected);
	return D41Launched();
}

#endif
