#ifndef SPARKPIPE_DSPARK_DRAFT_RING_H
#define SPARKPIPE_DSPARK_DRAFT_RING_H

#include "inference/kernels/dspark_draft_kernels.h"

typedef struct DsparkRingSequence {
	uint64_t id;
	uint64_t control_generation;
	uint64_t request_id;
	uint64_t last_used;
	uint32_t live;
	uint32_t retired;
	int64_t *positions;
	uint32_t *tokens;
	uint16_t *cache;
} DsparkRingSequence;

typedef struct DsparkRingPool {
	DsparkRingSequence *sequences;
	int64_t *positions_slab;
	uint32_t *tokens_slab;
	uint32_t capacity;
	uint32_t window;
	uint64_t clock;
	uint64_t gaps;
	uint64_t donor_fills;
} DsparkRingPool;

#define DSPARK_RING_INIT_PARAMS \
	DsparkRingPool *pool, uint32_t win, uint32_t max_seq, uint64_t ctx_b, uint64_t seq_e, uint16_t **caches_out

static inline bool dspark_ring_pool_init(DSPARK_RING_INIT_PARAMS)
{
	uint64_t cap = ctx_b / (seq_e * sizeof(uint16_t));
	uint32_t lim = max_seq < DSPARK_RING_MAX_SEQ ? max_seq : DSPARK_RING_MAX_SEQ;
	if (cap < 1u) {
		cap = 1u;
	} else if (cap > lim) {
		cap = lim;
	}
	pool->capacity = (uint32_t)cap;
	pool->window = win;
	pool->sequences = (DsparkRingSequence *)calloc(cap, sizeof(DsparkRingSequence));
	pool->positions_slab = (int64_t *)calloc(cap * win, sizeof(int64_t));
	pool->tokens_slab = (uint32_t *)calloc(cap * win, sizeof(uint32_t));
	if (pool->sequences == 0 || pool->positions_slab == 0 || pool->tokens_slab == 0) {
		return false;
	}
	if (!DSPARK_DEVICE(*caches_out, cap * seq_e)) {
		return false;
	}
	for (uint32_t i = 0u; i < pool->capacity; i++) {
		pool->sequences[i].positions = pool->positions_slab + (uint64_t)i * win;
		pool->sequences[i].tokens = pool->tokens_slab + (uint64_t)i * win;
		pool->sequences[i].cache = *caches_out + (uint64_t)i * seq_e;
	}
	return true;
}
#define DsparkRingPoolInit dspark_ring_pool_init

static inline void dspark_ring_pool_destroy(DsparkRingPool *p)
{
	free(p->sequences);
	free(p->positions_slab);
	free(p->tokens_slab);
	p->sequences = 0;
	p->positions_slab = 0;
	p->tokens_slab = 0;
}
#define DsparkRingPoolDestroy dspark_ring_pool_destroy

static inline uint32_t DsparkRingHeld(uint32_t w, const DsparkRingSequence *s, uint64_t pos)
{
	return s->positions[pos % w] == (int64_t)pos ? 1u : 0u;
}

static inline void DsparkRingReset(uint32_t w, DsparkRingSequence *s)
{
	for (uint32_t i = 0u; i < w; i++) {
		s->positions[i] = -1;
		s->tokens[i] = 0u;
	}
	s->retired = 0u;
}

static inline uint64_t DsparkRingCheckedFrom(uint32_t w, const DsparkRingSequence *s, uint64_t first, uint64_t pos)
{
	uint64_t c = first;
	for (uint64_t a = first; a < pos; a++) {
		if (DsparkRingHeld(w, s, a) == 0u) {
			c = a + 1u;
		}
	}
	return c;
}

#define DSPARK_RING_COPY_KV_PARAMS \
	uint32_t layers, uint32_t kvh, uint32_t cols, uint32_t hd, DsparkRingSequence *dst, \
	const DsparkRingSequence *src, uint32_t slot, uint32_t n, SparkGpuStream s

static inline SparkStatus dspark_ring_copy_kv(DSPARK_RING_COPY_KV_PARAMS)
{
	const uint64_t lkv = (uint64_t)kvh * cols * hd;
	const size_t b = (size_t)n * hd * sizeof(uint16_t);
	for (uint32_t l = 0u; l < layers; l++) {
		for (uint32_t h = 0u; h < kvh; h++) {
			const uint64_t ko = (uint64_t)(2u * l) * lkv + ((uint64_t)h * cols + slot) * hd;
			const SparkGpuCopyKind d2d = SPARK_GPU_COPY_DEVICE_TO_DEVICE;
			if (SparkGpuMemcpyAsync(dst->cache + ko, src->cache + ko, b, d2d, s) != SPARK_GPU_SUCCESS ||
					SparkGpuMemcpyAsync(dst->cache + ko + lkv, src->cache + ko + lkv, b, d2d, s) != SPARK_GPU_SUCCESS) {
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
		}
	}
	return SPARK_STATUS_OK;
}
#define DsparkRingCopyKvRange dspark_ring_copy_kv

static inline DsparkRingSequence *DsparkRingLive(const DsparkRingPool *p, uint64_t id)
{
	for (uint32_t i = 0u; i < p->capacity; i++) {
		if (p->sequences[i].live != 0u && p->sequences[i].retired == 0u && p->sequences[i].id == id) {
			return &p->sequences[i];
		}
	}
	return 0;
}

#define DSPARK_RING_READBACK_PARAMS \
	const DsparkRingPool *p, uint32_t layers, uint64_t lkv, uint64_t seq_id, \
	uint32_t l, uint16_t *k, uint16_t *v, int64_t *pos

static inline SparkStatus DsparkRingCacheReadback(DSPARK_RING_READBACK_PARAMS)
{
	const DsparkRingSequence *s = DsparkRingLive(p, seq_id);
	if (s == 0 || l >= layers) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	if (k == 0 || v == 0 || pos == 0) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	memcpy(pos, s->positions, (size_t)p->window * sizeof(int64_t));
	SparkStatus st = DsparkReadback(k, s->cache + (uint64_t)(2u * l) * lkv, (size_t)(lkv * sizeof(uint16_t)));
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	return DsparkReadback(v, s->cache + (uint64_t)(2u * l + 1u) * lkv, (size_t)(lkv * sizeof(uint16_t)));
}

static inline DsparkRingSequence *DsparkRingClaim(const DsparkRingPool *p)
{
	DsparkRingSequence *old = 0;
	for (uint32_t i = 0u; i < p->capacity; i++) {
		DsparkRingSequence *s = &p->sequences[i];
		if (s->live == 0u) {
			return s;
		}
		if (old == 0 || s->last_used < old->last_used) {
			old = s;
		}
	}
	return old;
}

static inline uint32_t DsparkRingUsable(
	uint32_t w, const DsparkRingSequence *s, const DsparkRingSequence *d, const SparkDraftServerRequest *r, uint64_t pos)
{
	if (DsparkRingHeld(w, s, pos) != 0u || DsparkRingHeld(w, d, pos) == 0u) {
		return 0u;
	}
	return (pos < r->committed_token_count && d->tokens[pos % w] == r->committed_token_ids[pos]) ? 1u : 0u;
}

typedef SparkStatus (*DsparkRingCopySlotsFn)(
	DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx);

static inline DsparkRingSequence *dspark_ring_next_donor(
	DsparkRingPool *p, const DsparkRingSequence *s, uint8_t tried[DSPARK_RING_MAX_SEQ])
{
	DsparkRingSequence *donor = 0;
	uint32_t chosen = 0u;
	uint32_t lim = p->capacity < DSPARK_RING_MAX_SEQ ? p->capacity : DSPARK_RING_MAX_SEQ;
	for (uint32_t i = 0u; i < lim; i++) {
		DsparkRingSequence *cand = &p->sequences[i];
		if (cand->live != 0u && cand->retired == 0u && cand != s && tried[i] == 0u) {
			if (donor == 0 || cand->last_used > donor->last_used) {
				donor = cand;
				chosen = i;
			}
		}
	}
	if (donor != 0) {
		tried[chosen] = 1u;
	}
	return donor;
}

static inline uint64_t dspark_ring_donor_limit(
	uint32_t w, const DsparkRingSequence *d, const SparkDraftServerRequest *req, uint64_t first)
{
	if (first != 0u) {
		return 0u;
	}
	uint64_t lim = 0u;
	while (lim < req->position && DsparkRingHeld(w, d, lim) != 0u &&
			d->tokens[lim % w] == req->committed_token_ids[lim]) {
		lim++;
	}
	return lim;
}

static inline uint32_t dspark_ring_missing_slots(
	uint32_t w, const DsparkRingSequence *s, uint64_t first, uint64_t end)
{
	uint32_t miss = 0u;
	for (uint64_t a = first; a < end; a++) {
		miss += DsparkRingHeld(w, s, a) == 0u ? 1u : 0u;
	}
	return miss;
}

#define DSPARK_RING_APPLY_PARAMS \
	DsparkRingPool *p, DsparkRingSequence *s, const DsparkRingSequence *donor, \
	const SparkDraftServerRequest *req, uint64_t first, uint64_t lim, \
	DsparkRingCopySlotsFn copy_fn, void *ctx

static inline SparkStatus dspark_ring_apply_donor(DSPARK_RING_APPLY_PARAMS)
{
	const uint32_t w = p->window;
	uint64_t pos = first;
	while (pos < lim) {
		if (DsparkRingUsable(w, s, donor, req, pos) == 0u) {
			pos++;
			continue;
		}
		uint64_t stop = pos + 1u;
		while (stop < lim && DsparkRingUsable(w, s, donor, req, stop) != 0u && stop % w != 0u) {
			stop++;
		}
		if (copy_fn(s, donor, (uint32_t)(pos % w), (uint32_t)(stop - pos), ctx) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		for (uint64_t a = pos; a < stop; a++) {
			s->positions[a % w] = (int64_t)a;
			s->tokens[a % w] = donor->tokens[a % w];
			p->donor_fills++;
		}
		pos = stop;
	}
	return SPARK_STATUS_OK;
}

#define DSPARK_RING_DONOR_PARAMS \
	DsparkRingPool *p, DsparkRingSequence *s, const SparkDraftServerRequest *req, \
	uint64_t first, DsparkRingCopySlotsFn copy_fn, void *ctx

static inline SparkStatus DsparkRingFillFromDonors(DSPARK_RING_DONOR_PARAMS)
{
	const uint32_t w = p->window;
	uint8_t tried[DSPARK_RING_MAX_SEQ];
	if (req->committed_token_ids == 0 || (uint64_t)req->committed_token_count < req->position) {
		return SPARK_STATUS_OK;
	}
	memset(tried, 0, sizeof(tried));
	while (dspark_ring_missing_slots(w, s, first, req->position) != 0u) {
		DsparkRingSequence *donor = dspark_ring_next_donor(p, s, tried);
		if (donor == 0) {
			return SPARK_STATUS_OK;
		}
		const uint64_t lim = dspark_ring_donor_limit(w, donor, req, first);
		SparkStatus st = dspark_ring_apply_donor(p, s, donor, req, first, lim, copy_fn, ctx);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t dspark_ring_has_newer(
	const DsparkRingSequence *s, uint32_t w, uint32_t end, uint32_t blk, uint64_t pos)
{
	for (uint32_t sl = end; sl < w && sl < end + blk; sl++) {
		if (s->positions[sl] > (int64_t)(pos - 1u)) {
			return 1u;
		}
	}
	return 0u;
}

#define DSPARK_RING_SPAN_PARAMS \
	uint32_t w, uint32_t blk, uint32_t slid, bool per_row, DsparkRingSequence *s, \
	uint64_t chk, uint64_t pos, uint32_t *st_out, uint32_t *ba_out, uint32_t *mk_out, \
	uint8_t *valid, size_t vbytes

static inline void DsparkRingSpan(DSPARK_RING_SPAN_PARAMS)
{
	const uint64_t cnt = pos - chk;
	const uint32_t first = cnt != 0u ? (uint32_t)(chk % w) : 0u;
	const uint32_t end = first + (uint32_t)cnt;
	const uint32_t newer = cnt != 0u ? dspark_ring_has_newer(s, w, end, blk, pos) : 0u;
	memset(valid, 0, vbytes);
	*mk_out = 0u;
	if (!per_row && cnt == w) {
		*st_out = 0u;
		*ba_out = w;
		return;
	}
	if ((!per_row || pos <= slid - blk) && end <= w && newer == 0u) {
		for (uint32_t sl = end; sl < w && sl < end + blk; sl++) {
			s->positions[sl] = -1;
		}
		*st_out = first;
		*ba_out = end;
		return;
	}
	for (uint64_t a = chk; a < pos; a++) {
		uint32_t sh = pos - a <= slid - blk ? blk - 1u : (uint32_t)((slid - 1u) - (pos - a));
		valid[a % w] = per_row ? (uint8_t)((1u << (sh + 1u)) - 1u) : 1u;
	}
	*mk_out = 1u;
	*st_out = 0u;
	*ba_out = w;
}

typedef SparkStatus (*DsparkRingIngestRowsFn)(DsparkRingSequence *sequence, uint32_t part, void *ctx);

static inline DsparkRingSequence *dspark_ring_acquire_seq(
	DsparkRingPool *p, const SparkTapStreamReaderFrame *fr)
{
	const uint32_t w = p->window;
	DsparkRingSequence *s = DsparkRingLive(p, fr->header.sequence_id);
	if (s != 0 && fr->header.first_position != 0u &&
			(s->control_generation != fr->header.control_generation || s->request_id != fr->header.request_id)) {
		s->retired = 1u;
		s->last_used = ++p->clock;
		s = 0;
	}
	if (s == 0) {
		s = DsparkRingClaim(p);
		DsparkRingReset(w, s);
		s->live = 1u;
		s->id = fr->header.sequence_id;
	} else if (fr->header.first_position == 0u) {
		DsparkRingReset(w, s);
	}
	s->control_generation = fr->header.control_generation;
	s->request_id = fr->header.request_id;
	s->last_used = ++p->clock;
	return s;
}

static inline void dspark_ring_commit_ingest(
	uint32_t w, DsparkRingSequence *s, const SparkTapStreamReaderFrame *fr, uint32_t skip, uint64_t first)
{
	const uint32_t rows = fr->header.row_count;
	for (uint32_t sl = 0u; sl < w; sl++) {
		if (s->positions[sl] >= (int64_t)first) {
			s->positions[sl] = -1;
		}
	}
	for (uint32_t r = skip; r < rows; r++) {
		const uint64_t pos = fr->header.first_position + r;
		s->positions[pos % w] = (int64_t)pos;
		s->tokens[pos % w] = fr->tokens != 0 ? fr->tokens[r] : 0u;
	}
}

#define DSPARK_RING_INGEST_PARAMS \
	DsparkRingPool *p, uint32_t taps, uint32_t hid, uint32_t cap, const SparkTapStreamReaderFrame *fr, \
	uint16_t *htaps, uint32_t *hpos, uint16_t *dtaps, uint32_t *dpos, SparkGpuStream stream, \
	uint64_t *fc, uint64_t *rc, DsparkRingIngestRowsFn fn, void *ctx

static inline SparkStatus DsparkRingIngestFrame(DSPARK_RING_INGEST_PARAMS)
{
	const uint32_t w = p->window, rows = fr->header.row_count;
	const uint32_t skip = rows > w ? rows - w : 0u;
	if (rows == 0u) {
		return SPARK_STATUS_OK;
	}
	SparkStatus st = DsparkCheckTapFrame(fr, taps, hid);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (fr->header.first_position > UINT32_MAX - rows) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint64_t first = fr->header.first_position + skip;
	DsparkRingSequence *s = dspark_ring_acquire_seq(p, fr);
	for (uint32_t r = skip; r < rows; r++) {
		s->positions[(fr->header.first_position + r) % w] = -1;
	}
	for (uint32_t done = skip; done < rows && st == SPARK_STATUS_OK; done += cap) {
		const uint32_t part = rows - done < cap ? rows - done : cap;
		st = DsparkUploadTapChunk(fr, taps, hid, done, part, htaps, hpos, dtaps, dpos, stream);
		if (st == SPARK_STATUS_OK) {
			st = fn(s, part, ctx);
		}
	}
	if (st == SPARK_STATUS_OK) {
		dspark_ring_commit_ingest(w, s, fr, skip, first);
	}
	(*fc)++;
	(*rc) += rows;
	return st;
}

#define DSPARK_RING_PREP_PARAMS \
	DsparkRingPool *p, const SparkDraftServerRequest *req, uint64_t first, SparkGpuStream stream, \
	DsparkRingSequence **seq_out, uint64_t *chk_out, DsparkRingCopySlotsFn copy_fn, void *ctx

static inline SparkStatus dspark_ring_prep_propose(DSPARK_RING_PREP_PARAMS)
{
	const uint32_t w = p->window;
	DsparkRingSequence *s = DsparkRingLive(p, req->sequence_id);
	if (s == 0 || (req->position != 0u && DsparkRingHeld(w, s, req->position - 1u) == 0u)) {
		return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
	}
	SparkStatus st = DsparkRingFillFromDonors(p, s, req, first, copy_fn, ctx);
	if (st != SPARK_STATUS_OK) {
		return DsparkSettle(stream, st);
	}
	uint64_t chk = DsparkRingCheckedFrom(w, s, first, req->position);
	if (chk != first) {
		p->gaps++;
	}
	if (req->committed_token_count < req->position) {
		return DsparkSettle(stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
	}
	for (uint64_t pos = chk; pos < req->position; pos++) {
		if (s->tokens[pos % w] != req->committed_token_ids[pos]) {
			return DsparkSettle(stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
		}
	}
	*seq_out = s;
	*chk_out = chk;
	return SPARK_STATUS_OK;
}
#define DsparkRingPrepareProposeContext dspark_ring_prep_propose

#endif
