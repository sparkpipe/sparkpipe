#ifndef SPARKPIPE_DSPARK_DRAFT_STAGE_COMMON_H
#define SPARKPIPE_DSPARK_DRAFT_STAGE_COMMON_H

#include "inference/kernels/dspark_draft_ring.h"
#include <sys/mman.h>

static inline bool dspark_alloc_host(void **ptr, size_t bytes)
{
	return SparkGpuMallocHost(ptr, bytes) == SPARK_GPU_SUCCESS;
}

static inline SparkStatus DsparkReadback(void *host, const void *device, size_t bytes)
{
	if (SparkGpuMemcpy(host, device, bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t dspark_pos_double(double x)
{
	return (isfinite(x) && x > 0.0) ? 1u : 0u;
}

static inline uint32_t dspark_yarn_args_ok(
	uint32_t dim, double base, double factor, double orig, const double betas[2])
{
	if (dim == 0u || base == 1.0 || dspark_pos_double(base) == 0u) {
		return 0u;
	}
	if (dspark_pos_double(factor) == 0u || dspark_pos_double(orig) == 0u) {
		return 0u;
	}
	return (dspark_pos_double(betas[0]) != 0u && dspark_pos_double(betas[1]) != 0u) ? 1u : 0u;
}

static inline double dspark_clamp_range(double v, double lo, double hi)
{
	if (v < lo) {
		return lo;
	}
	return v > hi ? hi : v;
}

#define DSPARK_YARN_FILL_PARAMS \
	float *host, uint32_t half, uint32_t dim, double base, double factor, double orig, double bfast, double bslow
static inline void DsparkFillYarnHost(DSPARK_YARN_FILL_PARAMS)
{
	const double betas[2] = {bfast, bslow};
	if (host == 0) {
		return;
	}
	if (dspark_yarn_args_ok(dim, base, factor, orig, betas) == 0u) {
		for (uint32_t p = 0u; p < half; p++) {
			host[p] = 0.0f;
		}
		return;
	}
	const double d = (double)dim, denom = 2.0 * log(base);
	double lo = dspark_clamp_range(floor(d * log(orig / (bfast * 2.0 * DSPARK_PI)) / denom), 0.0, d - 1.0);
	double hi = dspark_clamp_range(ceil(d * log(orig / (bslow * 2.0 * DSPARK_PI)) / denom), 0.0, d - 1.0);
	if (hi <= lo) {
		hi = lo + 0.001;
	}
	for (uint32_t p = 0u; p < half; p++) {
		const double inv = 1.0 / pow(base, (2.0 * (double)p) / d);
		const double ramp = dspark_clamp_range(((double)p - lo) / (hi - lo), 0.0, 1.0);
		host[p] = (float)(inv / factor * ramp + inv * (1.0 - ramp));
	}
}

static inline SparkStatus DsparkUploadFloatTable(float *dev, const float *host, uint32_t n, SparkGpuStream s)
{
	if (SparkGpuMemcpyAsync(dev, host, (size_t)n * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE, s) != SPARK_GPU_SUCCESS ||
			SparkGpuStreamSynchronize(s) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkUploadRopeTable(float *dev, uint32_t half, uint32_t dim, float theta, SparkGpuStream s)
{
	float host[64];
	if (dev == 0 || half == 0u || half > 64u || dim < 2u * half) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (!isfinite(theta) || theta <= 0.0f) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (uint32_t p = 0u; p < half; p++) {
		host[p] = 1.0f / powf(theta, (float)(2u * p) / (float)dim);
	}
	return DsparkUploadFloatTable(dev, host, half, s);
}

#define DSPARK_YARN_UPLOAD_PARAMS \
	float *dev, uint32_t half, uint32_t dim, double base, double factor, double orig, \
	double bfast, double bslow, SparkGpuStream s
static inline SparkStatus DsparkUploadYarnTable(DSPARK_YARN_UPLOAD_PARAMS)
{
	float host[64];
	const double betas[2] = {bfast, bslow};
	if (dev == 0 || half == 0u || half > 64u || dim < 2u * half) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (dspark_yarn_args_ok(dim, base, factor, orig, betas) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	DsparkFillYarnHost(host, half, dim, base, factor, orig, bfast, bslow);
	return DsparkUploadFloatTable(dev, host, half, s);
}

typedef struct DsparkPagedSequence {
	uint64_t id;
	uint64_t control_generation;
	uint64_t request_id;
	uint64_t held_end;
	uint64_t verified;
	uint64_t last_used;
	uint32_t retired;
	uint32_t page_count;
	uint16_t **pages;
	uint8_t *held;
	uint32_t *tokens;
} DsparkPagedSequence;

typedef struct DsparkPagedPool {
	uint64_t context_bytes;
	uint64_t page_bytes;
	uint64_t pages_used;
	uint64_t clock;
	uint32_t page_positions;
	uint32_t pages_max;
	uint32_t sequences_max;
	uint32_t runs_max;
	DsparkPagedSequence sequences[DSPARK_PAGED_MAX_SEQ];
	uint8_t *slab_base;
	size_t slab_bytes;
} DsparkPagedPool;

static inline void DsparkPagedFree(DsparkPagedPool *p, DsparkPagedSequence *s)
{
	for (uint32_t i = 0u; i < s->page_count; i++) {
		if (s->pages[i] != 0) {
			(void)SparkGpuFree(s->pages[i]);
			p->pages_used--;
		}
	}
	memset(s, 0, sizeof(*s));
}

static inline void dspark_paged_pool_free(DsparkPagedPool *p)
{
	for (uint32_t i = 0u; i < p->sequences_max; i++) {
		if (p->sequences[i].pages != 0) {
			DsparkPagedFree(p, &p->sequences[i]);
		}
	}
	if (p->slab_base != 0 && p->slab_base != (uint8_t *)MAP_FAILED && p->slab_bytes != 0u) {
		(void)munmap(p->slab_base, p->slab_bytes);
	}
	p->slab_base = 0;
	p->slab_bytes = 0u;
}
#define DsparkPagedFreeAll dspark_paged_pool_free

static inline size_t dspark_paged_seq_stride(uint32_t pp, uint32_t pm)
{
	const size_t pos_cap = (size_t)pm * (size_t)pp;
	const size_t raw = (size_t)pm * sizeof(uint16_t *) + pos_cap * sizeof(uint32_t) + pos_cap;
	return (raw + 63u) & ~(size_t)63u;
}

#define DSPARK_PAGED_CFG_PARAMS \
	DsparkPagedPool *p, uint32_t pp, uint32_t pm, uint64_t pb, uint32_t sm, uint32_t rm, uint64_t cb

static inline void dspark_paged_pool_init(DSPARK_PAGED_CFG_PARAMS)
{
	dspark_paged_pool_free(p);
	uint32_t clamped_sm = sm < DSPARK_PAGED_MAX_SEQ ? sm : DSPARK_PAGED_MAX_SEQ;
	p->page_positions = pp;
	p->pages_max = pm;
	p->page_bytes = pb;
	p->sequences_max = clamped_sm;
	p->runs_max = rm;
	p->context_bytes = cb;
	if (pp == 0u || pm == 0u || clamped_sm == 0u) {
		return;
	}
	size_t total = (size_t)clamped_sm * dspark_paged_seq_stride(pp, pm);
	int32_t flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
	flags |= MAP_NORESERVE;
#endif
	void *mem = mmap(0, total, PROT_READ | PROT_WRITE, flags, -1, 0);
	if (mem != MAP_FAILED) {
		p->slab_base = (uint8_t *)mem;
		p->slab_bytes = total;
	}
}
#define DsparkPagedPoolConfig dspark_paged_pool_init

#define DSPARK_SPLIT_CALC_PARAMS \
	uint32_t held, uint32_t min_rows, uint32_t max_spl, uint32_t tile, uint32_t *spl_out, uint32_t *sr_out
static inline void DsparkPagedComputeSplits(DSPARK_SPLIT_CALC_PARAMS)
{
	uint32_t spl = 0u, sr = 0u;
	if (held != 0u && min_rows != 0u && max_spl != 0u && tile != 0u) {
		uint64_t s64 = ((uint64_t)held + min_rows - 1u) / min_rows;
		if (s64 > max_spl) {
			s64 = max_spl;
		}
		const uint64_t sr64 = ((((uint64_t)held + s64 - 1u) / s64 + tile - 1u) / tile) * tile;
		sr = sr64 > UINT32_MAX ? UINT32_MAX : (uint32_t)sr64;
		spl = (uint32_t)(((uint64_t)held + sr - 1u) / sr);
	}
	*spl_out = spl;
	*sr_out = sr;
}

static inline void dspark_paged_bind_slot(DsparkPagedPool *p, DsparkPagedSequence *s, uint32_t slot_idx)
{
	const size_t stride = dspark_paged_seq_stride(p->page_positions, p->pages_max);
	const size_t pages_bytes = (size_t)p->pages_max * sizeof(uint16_t *);
	const size_t toks_bytes = (size_t)p->pages_max * (size_t)p->page_positions * sizeof(uint32_t);
	uint8_t *base = p->slab_base + (size_t)slot_idx * stride;
	s->pages = (uint16_t **)base;
	s->tokens = (uint32_t *)(base + pages_bytes);
	s->held = base + pages_bytes + toks_bytes;
	memset(s->pages, 0, pages_bytes);
}

static inline DsparkPagedSequence *dspark_paged_lookup_live(DsparkPagedPool *p, uint64_t id)
{
	for (uint32_t i = 0u; i < p->sequences_max; i++) {
		DsparkPagedSequence *s = &p->sequences[i];
		if (s->pages != 0 && s->retired == 0u && s->id == id) {
			s->last_used = ++p->clock;
			return s;
		}
	}
	return 0;
}

static inline DsparkPagedSequence *DsparkPagedFind(DsparkPagedPool *p, uint64_t id, uint32_t create)
{
	DsparkPagedSequence *hit = dspark_paged_lookup_live(p, id);
	if (hit != 0 || create == 0u || p->pages_max == 0u || p->slab_base == 0) {
		return hit;
	}
	DsparkPagedSequence *emp = 0, *old = 0;
	for (uint32_t i = 0u; i < p->sequences_max; i++) {
		DsparkPagedSequence *s = &p->sequences[i];
		if (s->pages == 0) {
			emp = s;
			break;
		}
		if (old == 0 || s->last_used < old->last_used) {
			old = s;
		}
	}
	if (emp == 0 && old == 0) {
		return 0;
	}
	if (emp == 0) {
		DsparkPagedFree(p, old);
		emp = old;
	}
	dspark_paged_bind_slot(p, emp, (uint32_t)(emp - p->sequences));
	emp->id = id;
	emp->last_used = ++p->clock;
	return emp;
}

static inline DsparkPagedSequence *dspark_paged_pick_victim(
	DsparkPagedPool *p, const DsparkPagedSequence *s, const DsparkPagedSequence *donor)
{
	DsparkPagedSequence *old = 0;
	for (uint32_t i = 0u; i < p->sequences_max; i++) {
		DsparkPagedSequence *cand = &p->sequences[i];
		if (cand->pages != 0 && cand != s && cand != donor) {
			if (old == 0 || cand->last_used < old->last_used) {
				old = cand;
			}
		}
	}
	return old;
}

static inline SparkStatus DsparkPagedEnsurePages(
	DsparkPagedPool *p, DsparkPagedSequence *s, uint64_t end, const DsparkPagedSequence *donor)
{
	if (p->page_positions == 0u || end > UINT64_MAX - (p->page_positions - 1u)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint64_t need = (end + p->page_positions - 1u) / p->page_positions;
	const uint64_t had = (uint64_t)s->page_count * p->page_positions;
	if (need > p->pages_max || s->held == 0 || s->tokens == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (need <= s->page_count) {
		return SPARK_STATUS_OK;
	}
	const size_t grow = (size_t)(need * p->page_positions - had);
	memset(s->held + had, 0, grow);
	memset(s->tokens + had, 0, grow * sizeof(uint32_t));
	for (uint64_t pg = s->page_count; pg < need; pg++) {
		while (p->page_bytes == 0u || p->page_bytes > p->context_bytes ||
				p->pages_used > (p->context_bytes - p->page_bytes) / p->page_bytes) {
			DsparkPagedSequence *old = dspark_paged_pick_victim(p, s, donor);
			if (old == 0) {
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			}
			DsparkPagedFree(p, old);
		}
		if (SparkGpuMalloc((void **)&s->pages[pg], (size_t)p->page_bytes) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		p->pages_used++;
		s->page_count = (uint32_t)pg + 1u;
	}
	return SPARK_STATUS_OK;
}

static inline void DsparkPagedForget(const DsparkPagedPool *p, DsparkPagedSequence *s, uint64_t f)
{
	const uint64_t c = (uint64_t)s->page_count * p->page_positions;
	if (f < c) {
		memset(s->held + f, 0, (size_t)(c - f));
	}
	if (s->held_end > f) {
		s->held_end = f;
	}
	if (s->verified > f) {
		s->verified = f;
	}
}

static inline uint32_t DsparkPagedCovers(const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t pos)
{
	if (pos == 0u) {
		return 1u;
	}
	if (s == 0 || pos - 1u >= (uint64_t)s->page_count * p->page_positions) {
		return 0u;
	}
	return s->held[pos - 1u] != 0u ? 1u : 0u;
}

static inline uint32_t DsparkPagedComplete(const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t pos)
{
	if (pos > (uint64_t)s->page_count * p->page_positions) {
		return 0u;
	}
	return memchr(s->held, 0, (size_t)pos) == 0 ? 1u : 0u;
}

static inline uint32_t DsparkPagedSpanHeld(
	const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t first, uint32_t cnt)
{
	if (p == 0 || s == 0 || p->page_positions == 0u) {
		return 0u;
	}
	const uint64_t cap = (uint64_t)s->page_count * p->page_positions;
	if (first > s->held_end || cnt > s->held_end - first) {
		return 0u;
	}
	if (first > cap || cnt > cap - first) {
		return 0u;
	}
	if (cnt == 0u) {
		return 1u;
	}
	if (s->held == 0 || s->pages == 0 || memchr(s->held + first, 0, (size_t)cnt) != 0) {
		return 0u;
	}
	for (uint64_t pg = first / p->page_positions, last = (first + cnt - 1u) / p->page_positions; pg <= last; pg++) {
		if (s->pages[pg] == 0) {
			return 0u;
		}
	}
	return 1u;
}

static inline uint32_t DsparkPagedTokensMatch(
	const DsparkPagedPool *p, DsparkPagedSequence *s, const SparkDraftServerRequest *r)
{
	const uint64_t cap = (uint64_t)s->page_count * p->page_positions;
	const uint64_t end = r->position < cap ? r->position : cap;
	uint32_t comp = end == r->position ? 1u : 0u;
	if ((uint64_t)r->committed_token_count < r->position || (r->position != 0u && r->committed_token_ids == 0)) {
		return 0u;
	}
	for (uint64_t a = s->verified; a < end; a++) {
		if (s->held[a] == 0u) {
			comp = 0u;
		} else if (s->tokens[a] != r->committed_token_ids[a]) {
			return 0u;
		}
	}
	if (comp != 0u && end > s->verified) {
		s->verified = end;
	}
	return 1u;
}

#define DSPARK_BUILD_RUNS_FROM_PARAMS \
	const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t from_pos, uint64_t pos, \
	uint32_t *runs_out, uint32_t *rf, uint32_t *rp, uint32_t *held_out

static inline SparkStatus DsparkPagedBuildRunsFrom(DSPARK_BUILD_RUNS_FROM_PARAMS)
{
	const uint64_t cap = s != 0 ? (uint64_t)s->page_count * p->page_positions : 0u;
	const uint64_t lim = pos < cap ? pos : cap;
	uint64_t at = from_pos < lim ? from_pos : lim, held = 0u;
	*runs_out = 0u;
	while (at < lim) {
		const uint8_t *st = (const uint8_t *)memchr(s->held + at, 1, (size_t)(lim - at));
		if (st == 0) {
			break;
		}
		uint64_t beg = (uint64_t)(st - s->held);
		const uint8_t *sp = (const uint8_t *)memchr(st, 0, (size_t)(lim - beg));
		uint64_t fin = sp != 0 ? (uint64_t)(sp - s->held) : lim;
		if (*runs_out == p->runs_max) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		rf[*runs_out] = (uint32_t)held;
		rp[*runs_out] = (uint32_t)beg;
		(*runs_out)++;
		held += fin - beg;
		at = fin;
	}
	*held_out = (uint32_t)held;
	return SPARK_STATUS_OK;
}

#define DSPARK_BUILD_RUNS_PARAMS \
	const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t pos, \
	uint32_t *runs_out, uint32_t *rf, uint32_t *rp, uint32_t *held_out

static inline SparkStatus DsparkPagedBuildRuns(DSPARK_BUILD_RUNS_PARAMS)
{
	return DsparkPagedBuildRunsFrom(p, s, 0u, pos, runs_out, rf, rp, held_out);
}

typedef SparkStatus (*DsparkPagedCopyRowsFn)(
	DsparkPagedSequence *dst, const DsparkPagedSequence *src, uint64_t at, uint64_t stop, void *ctx);

static inline DsparkPagedSequence *dspark_paged_next_donor(
	DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t *tried)
{
	DsparkPagedSequence *d = 0;
	uint32_t ch = 64u;
	const uint32_t lim = p->sequences_max < 64u ? p->sequences_max : 64u;
	for (uint32_t i = 0u; i < lim; i++) {
		DsparkPagedSequence *cand = &p->sequences[i];
		if (cand->pages != 0 && cand->retired == 0u && cand != s && (((*tried) >> i) & 1u) == 0u) {
			if (d == 0 || cand->last_used > d->last_used) {
				d = cand;
				ch = i;
			}
		}
	}
	if (d != 0 && ch < 64u) {
		*tried |= UINT64_C(1) << ch;
	}
	return d;
}

static inline SparkStatus dspark_paged_copy_donor_runs(
	DsparkPagedSequence *s, const DsparkPagedSequence *d, uint64_t pfx, DsparkPagedCopyRowsFn copy_fn, void *ctx)
{
	uint64_t at = 0u;
	while (at < pfx) {
		if (d->held[at] == 0u || s->held[at] != 0u) {
			at++;
			continue;
		}
		uint64_t sp = at + 1u;
		while (sp < pfx && d->held[sp] != 0u && s->held[sp] == 0u) {
			sp++;
		}
		SparkStatus st = copy_fn(s, d, at, sp, ctx);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
		memset(s->held + at, 1, (size_t)(sp - at));
		memcpy(s->tokens + at, d->tokens + at, (size_t)(sp - at) * sizeof(uint32_t));
		if (sp > s->held_end) {
			s->held_end = sp;
		}
		at = sp;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkPagedFillFromDonors(
	DsparkPagedPool *p,
	DsparkPagedSequence *s,
	const SparkDraftServerRequest *req,
	DsparkPagedCopyRowsFn copy_fn,
	void *ctx)
{
	uint64_t tried = 0u;
	SparkStatus st = SPARK_STATUS_OK;
	if (req->committed_token_ids == 0 || (uint64_t)req->committed_token_count < req->position) {
		return SPARK_STATUS_OK;
	}
	while (st == SPARK_STATUS_OK && DsparkPagedComplete(p, s, req->position) == 0u) {
		DsparkPagedSequence *d = dspark_paged_next_donor(p, s, &tried);
		if (d == 0) {
			break;
		}
		const uint64_t dcap = (uint64_t)d->page_count * p->page_positions;
		const uint64_t sh = req->position < dcap ? req->position : dcap;
		uint64_t pfx = 0u;
		while (pfx < sh && d->held[pfx] != 0u && d->tokens[pfx] == req->committed_token_ids[pfx]) {
			pfx++;
		}
		if (pfx == 0u) {
			continue;
		}
		st = DsparkPagedEnsurePages(p, s, pfx, d);
		if (st == SPARK_STATUS_OK) {
			st = dspark_paged_copy_donor_runs(s, d, pfx, copy_fn, ctx);
		}
	}
	return st;
}

typedef SparkStatus (*DsparkPagedBeforeChunksFn)(DsparkPagedSequence *sequence, void *ctx);
typedef SparkStatus (*DsparkPagedWriteChunkFn)(DsparkPagedSequence *sequence, uint64_t first, uint32_t part, void *ctx);

static inline DsparkPagedSequence *dspark_paged_acquire_seq(
	DsparkPagedPool *p, const SparkTapStreamReaderFrame *fr)
{
	DsparkPagedSequence *s = DsparkPagedFind(p, fr->header.sequence_id, 0u);
	if (s != 0 && fr->header.first_position != 0u &&
			(s->control_generation != fr->header.control_generation || s->request_id != fr->header.request_id)) {
		s->retired = 1u;
		s = 0;
	}
	if (s == 0) {
		s = DsparkPagedFind(p, fr->header.sequence_id, 1u);
		if (s != 0) {
			s->control_generation = fr->header.control_generation;
			s->request_id = fr->header.request_id;
		}
	}
	return s;
}

static inline void dspark_paged_commit_ingest(
	DsparkPagedSequence *s, const SparkTapStreamReaderFrame *fr, uint64_t first, uint64_t end)
{
	const uint32_t rows = fr->header.row_count;
	memset(s->held + first, 1, rows);
	if (fr->tokens != 0) {
		memcpy(s->tokens + first, fr->tokens, (size_t)rows * sizeof(uint32_t));
	}
	if (end > s->held_end) {
		s->held_end = end;
	}
}

#define DSPARK_PAGED_INGEST_PARAMS \
	DsparkPagedPool *p, uint32_t taps, uint32_t hid, uint32_t cap, const SparkTapStreamReaderFrame *fr, \
	uint16_t *htaps, uint32_t *hpos, uint16_t *dtaps, uint32_t *dpos, SparkGpuStream stream, \
	uint64_t *fc, uint64_t *rc, DsparkPagedBeforeChunksFn bef, DsparkPagedWriteChunkFn wr, void *ctx

static inline SparkStatus DsparkPagedIngestFrame(DSPARK_PAGED_INGEST_PARAMS)
{
	const uint32_t rows = fr->header.row_count;
	const uint64_t first = fr->header.first_position;
	const uint64_t cap_pos = (uint64_t)p->pages_max * p->page_positions;
	if (rows == 0u) {
		return SPARK_STATUS_OK;
	}
	SparkStatus st = DsparkCheckTapFrame(fr, taps, hid);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (first > cap_pos || rows > cap_pos - first) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint64_t end = first + rows;
	DsparkPagedSequence *s = dspark_paged_acquire_seq(p, fr);
	if (s == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	st = DsparkPagedEnsurePages(p, s, end, 0);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (first == 0u) {
		DsparkPagedForget(p, s, 0u);
		s->control_generation = fr->header.control_generation;
		s->request_id = fr->header.request_id;
	}
	DsparkPagedForget(p, s, first);
	st = bef != 0 ? bef(s, ctx) : SPARK_STATUS_OK;
	for (uint32_t done = 0u; done < rows && st == SPARK_STATUS_OK; done += cap) {
		const uint32_t part = rows - done < cap ? rows - done : cap;
		st = DsparkUploadTapChunk(fr, taps, hid, done, part, htaps, hpos, dtaps, dpos, stream);
		if (st == SPARK_STATUS_OK) {
			st = wr(s, first + done, part, ctx);
		}
	}
	if (st == SPARK_STATUS_OK) {
		dspark_paged_commit_ingest(s, fr, first, end);
	}
	(*fc)++;
	(*rc) += rows;
	return st;
}

typedef struct DsparkMarkovShape {
	uint32_t block;
	uint32_t hidden;
	uint32_t vocab;
	uint32_t draft_vocab;
	uint32_t markov;
	uint32_t candidates;
	uint32_t branches;
	uint32_t branch_stride;
	bool has_d2t;
} DsparkMarkovShape;

typedef struct DsparkMarkovDraftView {
	const uint64_t *seed;
	const uint32_t *anchor;
	const uint32_t *position;
	const uint32_t *top_k;
	const float *inverse_temperature;
	const float *nucleus;
	const uint32_t *drafts;
	const float *scale;
} DsparkMarkovDraftView;

typedef struct DsparkMarkovPicksView {
	uint32_t *tokens;
	float *scores;
	uint32_t *alt_tokens;
	float *alt_scores;
	uint32_t *branch_fork;
	uint32_t *branch_len;
	uint32_t *branch_tokens;
	float *branch_scores;
	void *device_base;
	void *host_base;
	size_t bytes;
} DsparkMarkovPicksView;

#define DSPARK_MARKOV_BRANCH_PARAMS \
	const DsparkMarkovShape *s, const uint16_t *logits, const uint32_t *cands, float *mrow, \
	const uint16_t *mprev, const uint16_t *mnext, const int64_t *d2t_p, \
	const DsparkMarkovDraftView *dv, const DsparkMarkovPicksView *pv, uint32_t bsteps, SparkGpuStream stream

static inline SparkStatus dspark_launch_markov_tree(DSPARK_MARKOV_BRANCH_PARAMS)
{
	SparkGpuError sel = DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_branch_select_32, 1u, 1u, DSPARK_WARP, 0u, stream,
		DA_P(dv->drafts), DA_P(pv->tokens), DA_P(pv->alt_tokens), DA_P(pv->alt_scores),
		DA_P(pv->branch_fork), DA_P(pv->branch_len), DA_P(pv->branch_tokens), DA_P(pv->branch_scores),
		DA_U32(s->block), DA_U32(s->branches), DA_U32(s->branch_stride),
		DA_F32(SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE));
	if (sel != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	for (uint32_t off = 1u; off < bsteps; off++) {
		SparkGpuError er = DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_branch_row_256, s->candidates / DSPARK_WARPS, s->branches, DSPARK_THREADS, 0u, stream,
			DA_P(dv->drafts), DA_P(pv->branch_fork), DA_P(pv->branch_tokens), DA_P(cands), DA_P(logits),
			DA_P(mprev), DA_P(mnext), DA_P(mrow), DA_U32(off), DA_U32(s->draft_vocab),
			DA_U32(s->markov), DA_U32(s->candidates), DA_U32(s->branch_stride));
		SparkGpuError ep = DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_branch_pick_1024, s->branches, 1u, DSPARK_PICK_THREADS, 0u, stream,
			DA_P(dv->drafts), DA_P(dv->scale), DA_P(mrow), DA_P(cands), DA_P(d2t_p),
			DA_P(pv->branch_fork), DA_P(pv->branch_len), DA_P(pv->branch_tokens), DA_P(pv->branch_scores),
			DA_U32(off), DA_U32(s->vocab), DA_U32(s->candidates), DA_U32(s->branch_stride));
		if (er != SPARK_GPU_SUCCESS || ep != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

#define DSPARK_MARKOV_HEADS_PARAMS \
	const DsparkMarkovShape *s, const uint16_t *head, const uint16_t *y, uint16_t *logits, \
	SparkDrafterTopkBf16Workspace *topk_ws, uint32_t *cands, float *mrow, \
	const uint16_t *mprev, const uint16_t *mnext, const int64_t *d2t, \
	const uint16_t *cw, const uint16_t *cb, const DsparkMarkovDraftView *dv, \
	const DsparkMarkovPicksView *pv, uint32_t bsteps, uint32_t tree_en, uint32_t mps, SparkGpuStream stream

#define DSPARK_MARKOV_TRUNK_PARAMS \
	const DsparkMarkovShape *s, const uint16_t *y, const uint16_t *logits, const uint32_t *cands, \
	float *mrow, const uint16_t *mprev, const uint16_t *mnext, const int64_t *d2t_p, \
	const uint16_t *cw, const uint16_t *cb, const DsparkMarkovDraftView *dv, \
	const DsparkMarkovPicksView *pv, SparkGpuStream stream

static inline SparkStatus dspark_launch_markov_trunk(DSPARK_MARKOV_TRUNK_PARAMS)
{
	for (uint32_t step = 0u; step < s->block; step++) {
		SparkGpuError er = DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_markov_row_256, s->candidates / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, stream,
			DA_P(dv->anchor), DA_P(pv->tokens), DA_P(0), DA_P(cands), DA_P(logits), DA_P(mprev), DA_P(mnext),
			DA_P(mrow), DA_U32(step), DA_U32(s->draft_vocab), DA_U32(s->markov), DA_U32(s->candidates), DA_U32(0u));
		SparkGpuError ep = DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_markov_pick_1024, 1u, 1u, DSPARK_PICK_THREADS, 0u, stream,
			DA_P(dv->seed), DA_P(dv->anchor), DA_P(dv->position), DA_P(dv->top_k), DA_P(dv->inverse_temperature),
			DA_P(dv->nucleus), DA_P(mrow), DA_P(cands), DA_P(d2t_p), DA_P(y), DA_P(mprev), DA_P(cw), DA_P(cb),
			DA_P(pv->tokens), DA_P(pv->scores), DA_P(pv->alt_tokens), DA_P(pv->alt_scores),
			DA_U32(step), DA_U32(s->hidden), DA_U32(s->vocab), DA_U32(s->markov), DA_U32(s->candidates));
		if (er != SPARK_GPU_SUCCESS || ep != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkLaunchMarkovHeads(DSPARK_MARKOV_HEADS_PARAMS)
{
	const int64_t *d2t_p = s->has_d2t ? d2t : (const int64_t *)0;
	const SparkGpuCopyKind d2h = SPARK_GPU_COPY_DEVICE_TO_HOST;
	SparkStatus st = DsparkGemm(head, y, logits, s->block, s->hidden, s->draft_vocab, mps, stream);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	st = SparkDrafterTopkBf16Launch(logits, s->block, s->draft_vocab, s->candidates, topk_ws, cands, stream);
	if (st != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	st = dspark_launch_markov_trunk(s, y, logits, cands, mrow, mprev, mnext, d2t_p, cw, cb, dv, pv, stream);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (tree_en != 0u) {
		st = dspark_launch_markov_tree(s, logits, cands, mrow, mprev, mnext, d2t_p, dv, pv, bsteps, stream);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	if (SparkGpuMemcpyAsync(pv->host_base, pv->device_base, pv->bytes, d2h, stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (SparkGpuGetLastError() != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t dspark_match_fork_branch(
	uint32_t st, uint32_t bn, const uint32_t *bf, const uint32_t *bl)
{
	uint32_t m = bn;
	for (uint32_t b = 0u; b < bn; b++) {
		if (bl[b] > 0u && bf[b] == st) {
			m = b;
		}
	}
	return m;
}

#define DSPARK_PACK_MARKOV_PARAMS \
	uint32_t anchor, uint32_t src, const uint32_t *toks, const float *sc, const uint32_t *atoks, const float *asc, \
	const uint32_t *bf, const uint32_t *bl, const uint32_t *bt, const float *bs, \
	uint32_t bn, uint32_t bstr, uint32_t tree, uint32_t drafts, uint32_t req, uint32_t lim, SparkDraftBridgeNode *nodes

static inline uint32_t DsparkPackMarkovTree(DSPARK_PACK_MARKOV_PARAMS)
{
	SparkDraftTreeBranch br[DSPARK_TREE_MAX_DRAFTS] = {0};
	uint32_t bc = 0u;
	const uint32_t cap = drafts < DSPARK_TREE_MAX_DRAFTS ? drafts : DSPARK_TREE_MAX_DRAFTS;
	for (uint32_t st = 0u; tree != 0u && st < cap; st++) {
		uint32_t m = dspark_match_fork_branch(st, bn, bf, bl);
		br[bc].fork_step = st;
		if (m < bn) {
			br[bc].length = bl[m];
			for (uint32_t k = 0u; k < bl[m]; k++) {
				br[bc].tokens[k] = bt[m * bstr + k];
				br[bc].scores[k] = bs[m * bstr + k];
			}
		} else {
			br[bc].length = 1u;
			br[bc].tokens[0] = atoks[st];
			br[bc].scores[0] = asc[st];
		}
		bc++;
	}
	return SparkDraftTreePackBranches(
		anchor, src, toks, sc, br, bc, drafts, req, lim, SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
}

#define DSPARK_PACK_GRID_PARAMS \
	uint32_t anchor, uint32_t src, const uint32_t *toks, const float *sc, const uint32_t *bt, const float *bs, \
	uint32_t blen, uint32_t tree, uint32_t drafts, uint32_t req, uint32_t lim, SparkDraftBridgeNode *nodes

static inline uint32_t DsparkPackGridTree(DSPARK_PACK_GRID_PARAMS)
{
	SparkDraftTreeBranch br[DSPARK_TREE_MAX_DRAFTS] = {0};
	uint32_t bc = 0u;
	const uint32_t cap = drafts < DSPARK_TREE_MAX_DRAFTS ? drafts : DSPARK_TREE_MAX_DRAFTS;
	for (uint32_t st = 0u; tree != 0u && st < cap; st++) {
		const uint32_t len = drafts - st < blen ? drafts - st : blen;
		br[bc].fork_step = st;
		br[bc].length = len;
		for (uint32_t k = 0u; k < len; k++) {
			br[bc].tokens[k] = bt[st * blen + k];
			br[bc].scores[k] = bs[st * blen + k];
		}
		bc++;
	}
	return SparkDraftTreePackBranches(
		anchor, src, toks, sc, br, bc, drafts, req, lim, SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
}

#endif
