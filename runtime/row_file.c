#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "sparkpipe/spark_row_file.h"
#include "sparkpipe/spark_error_site.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sched.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

#define SPARK_ROW_FILE_BATCH_SPANS 16u
#define SPARK_ROW_FILE_SPAN_BYTES 65536u
#define SPARK_ROW_FILE_SLOT_BYTES (SPARK_ROW_FILE_SPAN_BYTES + SPARK_ROW_FILE_BLOCK_BYTES)
#define SPARK_ROW_FILE_RADIX_BITS 11u
#define SPARK_ROW_FILE_FETCH_CAP 65536u
#define SPARK_ROW_CACHE_WRITE_BIT 0x80000000u
#define SPARK_ROW_MAX_CACHE_BYTES (1ull << 36)
#if defined(__linux__)
#define SPARK_ROW_FILE_SLOTS 128u
#else
#define SPARK_ROW_FILE_SLOTS 1u
#endif

typedef struct SparkRowFileMiss
{
	uint64_t index;
	uint64_t row;
} SparkRowFileMiss;

typedef struct SparkRowFileSpan
{
	uint64_t first;
	uint32_t bytes;
	uint64_t miss_begin;
	uint64_t miss_end;
} SparkRowFileSpan;

typedef struct SparkRowFileJob
{
	const SparkRowFileSpan *spans;
	uint8_t *out;
	uint64_t stride;
	uint64_t next;
	uint64_t end;
} SparkRowFileJob;

typedef struct SparkRowFileWorker
{
	SparkRowFile *file;
	uint32_t index;
} SparkRowFileWorker;

#if defined(__linux__)
typedef struct SparkRowFileRing
{
	int32_t descriptor;
	uint32_t generation;
	void *map;
	void *sqe_map;
	size_t map_bytes;
	size_t sqe_bytes;
	uint32_t *sq_tail;
	uint32_t *sq_mask;
	uint32_t *sq_array;
	uint32_t *cq_head;
	uint32_t *cq_tail;
	uint32_t *cq_mask;
	struct io_uring_sqe *sqes;
	struct io_uring_cqe *cqes;
} SparkRowFileRing;
#endif

struct SparkRowFile
{
	int32_t descriptor;
	uint64_t offset;
	uint64_t rows;
	uint64_t file_bytes;
	uint64_t row_bytes;
	uint64_t cache_rows;
	uint32_t workers;
	uint32_t started;
	uint32_t cache_gate;
	uint64_t *tags;
	uint8_t *cache;
	pthread_t threads[SPARK_ROW_FILE_MAX_WORKERS];
	SparkRowFileWorker worker_args[SPARK_ROW_FILE_MAX_WORKERS];
	uint8_t *blocks[SPARK_ROW_FILE_MAX_WORKERS];
#if defined(__linux__)
	SparkRowFileRing rings[SPARK_ROW_FILE_MAX_WORKERS];
	uint32_t rings_open;
#endif
	pthread_mutex_t fetch_lock;
	pthread_mutex_t job_lock;
	pthread_cond_t job_ready;
	pthread_cond_t job_done;
	SparkRowFileMiss *misses;
	SparkRowFileMiss *sorted;
	uint64_t miss_capacity;
	uint64_t *radix_counts;
	SparkRowFileSpan *spans;
	uint64_t span_capacity;
	uint64_t span_count;
	uint64_t span_next;
	uint64_t span_left;
	uint8_t *out;
	uint64_t out_stride;
	uint32_t stop;
	uint32_t failed;
	SparkRowFileCounters counters;
};

static int32_t RowFileCopySpan(
	const SparkRowFile *file, const SparkRowFileSpan *span,
	const uint8_t *block, uint64_t done, const SparkRowFileJob *job)
{
	uint64_t at;
	for ( at = span->miss_begin; at < span->miss_end; ++at )
	{
		const SparkRowFileMiss *miss = &file->sorted[at];
		const uint64_t start = file->offset + miss->row * file->row_bytes - span->first;
		if ( start + file->row_bytes > done )
			return(-3);
		memcpy(job->out + miss->index * job->stride, block + start, file->row_bytes);
	}
	return(0);
}

static void RowCpuRelax(void)
{
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_pause();
#elif defined(__aarch64__)
	__asm__ __volatile__("yield" ::: "memory");
#else
	sched_yield();
#endif
}

static uint32_t RowFileTakeJob(SparkRowFile *file, SparkRowFileJob *job)
{
	const uint64_t total = __atomic_load_n(&file->span_count, __ATOMIC_ACQUIRE);
	uint64_t cur, take, start;
	job->next = 0u;
	job->end = 0u;
	if ( total == 0u )
		return(0u);
	cur = __atomic_load_n(&file->span_next, __ATOMIC_RELAXED);
	if ( cur >= total )
		return(0u);
	take = (total - cur) / (4u * (uint64_t)file->workers);
	if ( take == 0u )
		take = 1u;
	else if ( take > SPARK_ROW_FILE_BATCH_SPANS )
		take = SPARK_ROW_FILE_BATCH_SPANS;
	start = __atomic_fetch_add(&file->span_next, take, __ATOMIC_ACQ_REL);
	if ( start >= total )
		return(0u);
	job->spans = file->spans;
	job->out = file->out;
	job->stride = file->out_stride;
	job->next = start;
	job->end = (total - start < take) ? total : (start + take);
	return(1u);
}

#if defined(__linux__)
static void row_ring_close(SparkRowFileRing *ring)
{
	if ( ring->sqe_map != 0 && ring->sqe_map != MAP_FAILED )
		munmap(ring->sqe_map, ring->sqe_bytes);
	if ( ring->map != 0 && ring->map != MAP_FAILED )
		munmap(ring->map, ring->map_bytes);
	if ( ring->descriptor >= 0 )
		close(ring->descriptor);
	ring->sqe_map = 0;
	ring->map = 0;
	ring->descriptor = -1;
}

static int32_t row_ring_open(SparkRowFileRing *ring)
{
	struct io_uring_params params;
	const uint32_t prev_gen = ring->generation;
	size_t sq_bytes, cq_bytes;
	uint8_t *base;
	memset(&params, 0, sizeof(params));
	memset(ring, 0, sizeof(*ring));
	ring->generation = prev_gen;
	ring->descriptor = (int32_t)syscall(__NR_io_uring_setup, SPARK_ROW_FILE_SLOTS, &params);
	if ( ring->descriptor < 0 || (params.features & IORING_FEAT_SINGLE_MMAP) == 0u )
	{
		row_ring_close(ring);
		return(-1);
	}
	sq_bytes = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
	cq_bytes = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
	ring->map_bytes = sq_bytes > cq_bytes ? sq_bytes : cq_bytes;
	ring->sqe_bytes = params.sq_entries * sizeof(struct io_uring_sqe);
	ring->map = mmap(
		0, ring->map_bytes, PROT_READ | PROT_WRITE,
		MAP_SHARED | MAP_POPULATE, ring->descriptor, IORING_OFF_SQ_RING);
	ring->sqe_map = mmap(
		0, ring->sqe_bytes, PROT_READ | PROT_WRITE,
		MAP_SHARED | MAP_POPULATE, ring->descriptor, IORING_OFF_SQES);
	if ( ring->map == MAP_FAILED || ring->sqe_map == MAP_FAILED )
	{
		row_ring_close(ring);
		return(-1);
	}
	base = (uint8_t *)ring->map;
	ring->sq_tail = (uint32_t *)(base + params.sq_off.tail);
	ring->sq_mask = (uint32_t *)(base + params.sq_off.ring_mask);
	ring->sq_array = (uint32_t *)(base + params.sq_off.array);
	ring->cq_head = (uint32_t *)(base + params.cq_off.head);
	ring->cq_tail = (uint32_t *)(base + params.cq_off.tail);
	ring->cq_mask = (uint32_t *)(base + params.cq_off.ring_mask);
	ring->cqes = (struct io_uring_cqe *)(base + params.cq_off.cqes);
	ring->sqes = (struct io_uring_sqe *)ring->sqe_map;
	return(0);
}

typedef struct RowRingSubmitReq
{
	int32_t descriptor;
	uint8_t *buffer;
	uint64_t offset;
	uint64_t bytes;
	uint64_t user_data;
} RowRingSubmitReq;

static void RowRingPostRead(SparkRowFileRing *ring, const RowRingSubmitReq *req)
{
	const uint32_t tail = *ring->sq_tail;
	const uint32_t at = tail & *ring->sq_mask;
	struct io_uring_sqe *sqe = &ring->sqes[at];
	memset(sqe, 0, sizeof(*sqe));
	sqe->opcode = IORING_OP_READ;
	sqe->fd = req->descriptor;
	sqe->addr = (uint64_t)(uintptr_t)req->buffer;
	sqe->len = (uint32_t)req->bytes;
	sqe->off = req->offset;
	sqe->user_data = req->user_data;
	ring->sq_array[at] = at;
	__atomic_store_n(ring->sq_tail, tail + 1u, __ATOMIC_RELEASE);
}

typedef struct RowUringState
{
	SparkRowFile *file;
	SparkRowFileRing *ring;
	uint8_t *buffers;
	SparkRowFileJob job;
	uint64_t gen_tag;
	uint64_t span_of[SPARK_ROW_FILE_SLOTS];
	uint64_t done_of[SPARK_ROW_FILE_SLOTS];
	uint32_t idle[SPARK_ROW_FILE_SLOTS];
	uint8_t active[SPARK_ROW_FILE_SLOTS];
	uint32_t idle_count;
	uint32_t inflight;
	uint32_t unsubmitted;
	uint32_t failed;
	uint32_t fatal;
	uint32_t more;
} RowUringState;

static void RowUringInit(RowUringState *st, SparkRowFile *file, uint32_t worker)
{
	uint32_t slot;
	memset(st, 0, sizeof(*st));
	st->file = file;
	st->ring = &file->rings[worker];
	st->buffers = file->blocks[worker];
	st->ring->generation += 1u;
	if ( st->ring->generation == 0u )
		st->ring->generation = 1u;
	st->gen_tag = ((uint64_t)st->ring->generation) << 32u;
	st->idle_count = SPARK_ROW_FILE_SLOTS;
	st->more = 1u;
	for ( slot = 0u; slot < SPARK_ROW_FILE_SLOTS; ++slot )
		st->idle[slot] = slot;
}

static void RowUringFillSlots(RowUringState *st)
{
	while ( st->idle_count != 0u && st->more != 0u )
	{
		RowRingSubmitReq req;
		uint32_t slot;
		uint64_t sp_idx;
		if ( st->job.next == st->job.end && RowFileTakeJob(st->file, &st->job) == 0u )
		{
			st->more = 0u;
			break;
		}
		slot = st->idle[--st->idle_count];
		sp_idx = st->job.next++;
		st->span_of[slot] = sp_idx;
		st->done_of[slot] = 0u;
		st->active[slot] = 1u;
		req.descriptor = st->file->descriptor;
		req.buffer = st->buffers + (uint64_t)slot * SPARK_ROW_FILE_SLOT_BYTES;
		req.offset = st->job.spans[sp_idx].first;
		req.bytes = st->job.spans[sp_idx].bytes;
		req.user_data = st->gen_tag | (uint64_t)slot;
		RowRingPostRead(st->ring, &req);
		++st->inflight;
		++st->unsubmitted;
	}
}

static int32_t RowUringNeedsRetry(
	const RowUringState *st, const SparkRowFileSpan *span, uint32_t slot, int32_t res)
{
	if ( res == -EINTR || res == -EAGAIN )
		return(1);
	if ( res > 0 && st->done_of[slot] < span->bytes )
		return(span->first + st->done_of[slot] < st->file->file_bytes ? 1 : 0);
	return(0);
}

static void RowUringHandleCqe(
	RowUringState *st, const struct io_uring_cqe *cqe, uint64_t *finished)
{
	const uint64_t tag = cqe->user_data & 0xffffffff00000000ull;
	const uint32_t slot = (uint32_t)(cqe->user_data & 0xffffffffull);
	const int32_t res = cqe->res;
	const SparkRowFileSpan *span;
	uint8_t *block;
	if ( tag != st->gen_tag || slot >= SPARK_ROW_FILE_SLOTS || st->active[slot] == 0u )
	{
		st->failed = 1u;
		st->fatal = 1u;
		return;
	}
	span = &st->job.spans[st->span_of[slot]];
	block = st->buffers + (uint64_t)slot * SPARK_ROW_FILE_SLOT_BYTES;
	if ( res > 0 )
		st->done_of[slot] += (uint64_t)res;
	if ( RowUringNeedsRetry(st, span, slot, res) != 0 )
	{
		const RowRingSubmitReq req = {
			st->file->descriptor, block + st->done_of[slot],
			span->first + st->done_of[slot], span->bytes - st->done_of[slot],
			st->gen_tag | (uint64_t)slot
		};
		RowRingPostRead(st->ring, &req);
		++st->unsubmitted;
		return;
	}
	if ( res < 0 || RowFileCopySpan(st->file, span, block, st->done_of[slot], &st->job) != 0 )
		st->failed = 1u;
	st->active[slot] = 0u;
	st->idle[st->idle_count++] = slot;
	--st->inflight;
	++(*finished);
}

static void RowUringResetOnFatal(SparkRowFileRing *ring)
{
	row_ring_close(ring);
	(void)row_ring_open(ring);
}

static uint32_t RowFilePreadSpans(SparkRowFile *file, uint32_t worker, uint64_t *finished);

static uint32_t RowUringDrainCq(RowUringState *st, uint64_t *finished)
{
	uint32_t head = *st->ring->cq_head;
	const uint32_t tail = __atomic_load_n(st->ring->cq_tail, __ATOMIC_ACQUIRE);
	for ( ; head != tail; ++head )
	{
		const struct io_uring_cqe *cqe = &st->ring->cqes[head & *st->ring->cq_mask];
		RowUringHandleCqe(st, cqe, finished);
		if ( st->fatal != 0u )
		{
			__atomic_store_n(st->ring->cq_head, head + 1u, __ATOMIC_RELEASE);
			RowUringResetOnFatal(st->ring);
			*finished += (uint64_t)st->inflight + (st->job.end - st->job.next);
			return(1u);
		}
	}
	__atomic_store_n(st->ring->cq_head, head, __ATOMIC_RELEASE);
	return(0u);
}

static uint32_t SparkRowFileReadSpans(SparkRowFile *file, uint32_t worker, uint64_t *finished)
{
	RowUringState st;
	if ( file->rings[worker].descriptor < 0 )
		return(RowFilePreadSpans(file, worker, finished));
	RowUringInit(&st, file, worker);
	for ( ;; )
	{
		int64_t entered;
		RowUringFillSlots(&st);
		if ( st.inflight == 0u )
			return(st.failed);
		entered = (int64_t)syscall(
			__NR_io_uring_enter, st.ring->descriptor, st.unsubmitted,
			1u, IORING_ENTER_GETEVENTS, 0, 0);
		if ( entered < 0 )
		{
			if ( errno == EINTR || errno == EAGAIN || errno == EBUSY )
				continue;
			RowUringResetOnFatal(st.ring);
			*finished += st.inflight + (st.job.end - st.job.next);
			return(1u);
		}
		st.unsubmitted = (uint64_t)entered >= (uint64_t)st.unsubmitted
			? 0u : (st.unsubmitted - (uint32_t)entered);
		if ( RowUringDrainCq(&st, finished) != 0u )
			return(1u);
	}
}
#endif

static uint32_t RowFilePreadOneSpan(
	const SparkRowFile *file, uint32_t worker,
	const SparkRowFileSpan *span, const SparkRowFileJob *job)
{
	uint64_t done = 0u;
	uint32_t failed = 0u;
	while ( done < span->bytes )
	{
		if ( span->first + done > (uint64_t)INT64_MAX )
		{
			failed = 1u;
			break;
		}
		const ssize_t got = pread(
			file->descriptor, file->blocks[worker] + done,
			(size_t)(span->bytes - done), (off_t)(span->first + done));
		if ( got < 0 && errno == EINTR )
			continue;
		if ( got <= 0 )
		{
			failed |= got < 0 ? 1u : 0u;
			break;
		}
		done += (uint64_t)got;
		if ( span->first + done >= file->file_bytes )
			break;
	}
	if ( RowFileCopySpan(file, span, file->blocks[worker], done, job) != 0 )
		failed = 1u;
	return(failed);
}

static uint32_t RowFilePreadSpans(SparkRowFile *file, uint32_t worker, uint64_t *finished)
{
	SparkRowFileJob job = {0, 0, 0u, 0u, 0u};
	uint32_t failed = 0u;
	while ( RowFileTakeJob(file, &job) != 0u )
	{
		for ( ; job.next < job.end; ++job.next, ++(*finished) )
			failed |= RowFilePreadOneSpan(file, worker, &job.spans[job.next], &job);
	}
	return(failed);
}

#if !defined(__linux__)
static uint32_t SparkRowFileReadSpans(SparkRowFile *file, uint32_t worker, uint64_t *finished)
{
	return(RowFilePreadSpans(file, worker, finished));
}
#endif

static void *SparkRowFileWork(void *argument)
{
	const SparkRowFileWorker *worker = (const SparkRowFileWorker *)argument;
	SparkRowFile *file = worker->file;
	const uint32_t index = worker->index;
	pthread_mutex_lock(&file->job_lock);
	for ( ;; )
	{
		uint64_t finished = 0u;
		uint32_t failed;
		while ( file->stop == 0u &&
			__atomic_load_n(&file->span_next, __ATOMIC_ACQUIRE) >=
			__atomic_load_n(&file->span_count, __ATOMIC_ACQUIRE) )
			pthread_cond_wait(&file->job_ready, &file->job_lock);
		if ( file->stop != 0u )
			break;
		pthread_mutex_unlock(&file->job_lock);
		failed = SparkRowFileReadSpans(file, index, &finished);
		pthread_mutex_lock(&file->job_lock);
		if ( failed != 0u )
			file->failed = 1u;
		file->span_left -= finished;
		if ( file->span_left == 0u )
			pthread_cond_signal(&file->job_done);
	}
	pthread_mutex_unlock(&file->job_lock);
	return(0);
}

static void RowFileRadixPass(
	SparkRowFile *file, const SparkRowFileMiss *from,
	SparkRowFileMiss *to, uint64_t count, uint32_t shift)
{
	const uint64_t buckets = 1ull << SPARK_ROW_FILE_RADIX_BITS;
	uint64_t total = 0u, at, bucket;
	memset(file->radix_counts, 0, (size_t)buckets * sizeof(uint64_t));
	for ( at = 0u; at < count; ++at )
		++file->radix_counts[(from[at].row >> shift) & (buckets - 1u)];
	for ( bucket = 0u; bucket < buckets; ++bucket )
	{
		const uint64_t here = file->radix_counts[bucket];
		file->radix_counts[bucket] = total;
		total += here;
	}
	for ( at = 0u; at < count; ++at )
		to[file->radix_counts[(from[at].row >> shift) & (buckets - 1u)]++] = from[at];
}

static void SparkRowFileSortMisses(SparkRowFile *file, uint64_t count)
{
	uint32_t bits = 1u, shift;
	SparkRowFileMiss *from = file->misses;
	SparkRowFileMiss *to = file->sorted;
	while ( bits < 64u && ((file->rows - 1u) >> bits) != 0u )
		++bits;
	for ( shift = 0u; shift < bits; shift += SPARK_ROW_FILE_RADIX_BITS )
	{
		SparkRowFileMiss *swap = from;
		RowFileRadixPass(file, from, to, count, shift);
		from = to;
		to = swap;
	}
	if ( from != file->sorted )
		memcpy(file->sorted, from, (size_t)count * sizeof(*from));
}

static int32_t RowFileTryMergeSpan(SparkRowFileSpan *span, uint64_t first, uint64_t last, uint64_t at)
{
	if ( span == 0 )
		return(0);
	if ( first < span->first + span->bytes && last - span->first <= SPARK_ROW_FILE_SLOT_BYTES )
	{
		if ( last > span->first + span->bytes )
			span->bytes = last - span->first;
		span->miss_end = at + 1u;
		return(1);
	}
	if ( first == span->first + span->bytes && last - span->first <= SPARK_ROW_FILE_SPAN_BYTES )
	{
		span->bytes = last - span->first;
		span->miss_end = at + 1u;
		return(1);
	}
	return(0);
}

static uint64_t SparkRowFilePlanSpans(SparkRowFile *file, uint64_t count)
{
	uint64_t spans = 0u, at;
	for ( at = 0u; at < count; ++at )
	{
		const uint64_t begin = file->offset + file->sorted[at].row * file->row_bytes;
		const uint64_t end = begin + file->row_bytes;
		const uint64_t first = begin - (begin % SPARK_ROW_FILE_BLOCK_BYTES);
		const uint64_t blocks = (end + SPARK_ROW_FILE_BLOCK_BYTES - 1u) / SPARK_ROW_FILE_BLOCK_BYTES;
		const uint64_t last = blocks * SPARK_ROW_FILE_BLOCK_BYTES;
		SparkRowFileSpan *prev = spans != 0u ? &file->spans[spans - 1u] : 0;
		if ( RowFileTryMergeSpan(prev, first, last, at) != 0 )
			continue;
		file->spans[spans].first = first;
		file->spans[spans].bytes = (uint32_t)(last - first);
		file->spans[spans].miss_begin = at;
		file->spans[spans].miss_end = at + 1u;
		++spans;
	}
	return(spans);
}

static void row_file_free_buffers_close(SparkRowFile *file)
{
	uint32_t index;
	for ( index = 0u; index < file->workers; ++index )
		free(file->blocks[index]);
	free(file->misses);
	free(file->sorted);
	free(file->spans);
	free(file->radix_counts);
	free(file->cache);
	free(file->tags);
	free(file);
}

void SparkRowFileClose(SparkRowFile *file)
{
	uint32_t index;
	if ( file == 0 )
		return;
	pthread_mutex_lock(&file->job_lock);
	file->stop = 1u;
	pthread_cond_broadcast(&file->job_ready);
	pthread_mutex_unlock(&file->job_lock);
	for ( index = 0u; index < file->started; ++index )
		pthread_join(file->threads[index], 0);
#if defined(__linux__)
	for ( index = 0u; index < file->rings_open; ++index )
		row_ring_close(&file->rings[index]);
#endif
	if ( file->descriptor >= 0 )
		close(file->descriptor);
	pthread_cond_destroy(&file->job_done);
	pthread_cond_destroy(&file->job_ready);
	pthread_mutex_destroy(&file->job_lock);
	pthread_mutex_destroy(&file->fetch_lock);
	row_file_free_buffers_close(file);
}

static int32_t RowFileOptionsValid(const char *path, const SparkRowFileOptions *opt, SparkRowFile **out)
{
	uint64_t region_bytes = 0u, end_byte = 0u, aligned_end = 0u;
	if ( path == 0 || opt == 0 || out == 0 )
		return(0);
	if ( opt->rows == 0u || opt->row_bytes == 0u || opt->row_bytes > SPARK_ROW_FILE_BLOCK_BYTES )
		return(0);
	if ( __builtin_mul_overflow(opt->rows, opt->row_bytes, &region_bytes) ||
		__builtin_add_overflow(opt->offset, region_bytes, &end_byte) )
		return(0);
	if ( __builtin_add_overflow(end_byte, (uint64_t)SPARK_ROW_FILE_BLOCK_BYTES - 1u, &aligned_end) ||
		aligned_end > (uint64_t)INT64_MAX )
		return(0);
	return((opt->workers != 0u && opt->workers <= SPARK_ROW_FILE_MAX_WORKERS) ? 1 : 0);
}

static SparkStatus row_file_alloc_tables_init(SparkRowFile *file)
{
	const uint64_t cap = file->rows < SPARK_ROW_FILE_FETCH_CAP ? file->rows : SPARK_ROW_FILE_FETCH_CAP;
	uint32_t index;
	if ( file->cache_rows != 0u )
	{
		uint64_t tag_bytes = 0u, cache_bytes = 0u;
		if ( __builtin_mul_overflow(file->cache_rows, (uint64_t)sizeof(uint64_t), &tag_bytes) ||
			__builtin_mul_overflow(file->cache_rows, file->row_bytes, &cache_bytes) ||
			tag_bytes > SPARK_ROW_MAX_CACHE_BYTES || cache_bytes > SPARK_ROW_MAX_CACHE_BYTES )
			return(SPARK_STATUS_CAPACITY_EXCEEDED);
		file->tags = (uint64_t *)calloc((size_t)file->cache_rows, sizeof(uint64_t));
		file->cache = (uint8_t *)malloc((size_t)cache_bytes);
		if ( file->tags == 0 || file->cache == 0 )
			return(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	file->radix_counts = (uint64_t *)malloc(((size_t)1u << SPARK_ROW_FILE_RADIX_BITS) * sizeof(uint64_t));
	file->misses = (SparkRowFileMiss *)calloc((size_t)cap, sizeof(SparkRowFileMiss));
	file->sorted = (SparkRowFileMiss *)calloc((size_t)cap, sizeof(SparkRowFileMiss));
	file->spans = (SparkRowFileSpan *)calloc((size_t)cap, sizeof(SparkRowFileSpan));
	if ( file->radix_counts == 0 || file->misses == 0 || file->sorted == 0 || file->spans == 0 )
		return(SPARK_STATUS_CAPACITY_EXCEEDED);
	file->miss_capacity = cap;
	file->span_capacity = cap;
	for ( index = 0u; index < file->workers; ++index )
	{
		const size_t blk_b = (size_t)SPARK_ROW_FILE_SLOTS * SPARK_ROW_FILE_SLOT_BYTES;
		if ( posix_memalign((void **)&file->blocks[index], SPARK_ROW_FILE_BLOCK_BYTES, blk_b) != 0 )
		{
			file->blocks[index] = 0;
			return(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus row_file_open_fd_init(
	SparkRowFile *file, const char *path, uint32_t buffered)
{
	struct stat status;
	(void)buffered;
#if defined(O_DIRECT)
	file->descriptor = open(path, O_RDONLY | O_CLOEXEC | (buffered != 0u ? 0 : O_DIRECT));
#else
	file->descriptor = open(path, O_RDONLY | O_CLOEXEC);
#if defined(F_NOCACHE)
	if ( file->descriptor >= 0 && buffered == 0u )
		(void)fcntl(file->descriptor, F_NOCACHE, 1);
#endif
#endif
	if ( file->descriptor < 0 || fstat(file->descriptor, &status) != 0 )
		return(SPARK_STATUS_NOT_FOUND);
	file->file_bytes = (uint64_t)status.st_size;
	if ( file->offset > file->file_bytes ||
		file->rows > (file->file_bytes - file->offset) / file->row_bytes )
		return(SPARK_STATUS_SCHEMA_ERROR);
	return(SPARK_STATUS_OK);
}

static SparkStatus row_file_start_workers_init(SparkRowFile *file)
{
	uint32_t index;
#if defined(__linux__)
	for ( ; file->rings_open < file->workers; ++file->rings_open )
	{
		if ( row_ring_open(&file->rings[file->rings_open]) != 0 )
			return(SPARK_STATUS_IO_ERROR);
	}
#endif
	for ( index = 0u; index < file->workers; ++index )
	{
		file->worker_args[index].file = file;
		file->worker_args[index].index = index;
		if ( pthread_create(&file->threads[index], 0, SparkRowFileWork, &file->worker_args[index]) != 0 )
			return(SPARK_STATUS_CAPACITY_EXCEEDED);
		file->started = index + 1u;
	}
	return(SPARK_STATUS_OK);
}

static SparkRowFile *row_file_new_init(const SparkRowFileOptions *options)
{
	SparkRowFile *file = (SparkRowFile *)calloc(1u, sizeof(*file));
	if ( file == 0 )
		return(0);
	file->descriptor = -1;
	pthread_mutex_init(&file->fetch_lock, 0);
	pthread_mutex_init(&file->job_lock, 0);
	pthread_cond_init(&file->job_ready, 0);
	pthread_cond_init(&file->job_done, 0);
	file->offset = options->offset;
	file->rows = options->rows;
	file->row_bytes = options->row_bytes;
	file->cache_rows = options->cache_rows;
	file->workers = options->workers;
	return(file);
}

SparkStatus SparkRowFileOpen(
	const char *path, const SparkRowFileOptions *options, SparkRowFile **out)
{
	SparkRowFile *file;
	SparkStatus st;
	if ( RowFileOptionsValid(path, options, out) == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*out = 0;
	file = row_file_new_init(options);
	if ( file == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st = row_file_open_fd_init(file, path, options->buffered);
	if ( st == SPARK_STATUS_OK )
		st = row_file_alloc_tables_init(file);
	if ( st == SPARK_STATUS_OK )
		st = row_file_start_workers_init(file);
	if ( st != SPARK_STATUS_OK )
	{
		SparkRowFileClose(file);
		SPARK_FAIL(st);
	}
	*out = file;
	return(SPARK_STATUS_OK);
}

static uint64_t RowFileCollectMisses(
	SparkRowFile *file, const SparkRowFileRequest *req, uint64_t *wanted)
{
	uint64_t missing = 0u, index;
	*wanted = 0u;
	for ( index = 0u; index < req->count; ++index )
	{
		uint64_t row, slot;
		if ( req->ids[index] < req->first_id )
			continue;
		row = (uint64_t)req->ids[index] - (uint64_t)req->first_id;
		if ( row >= file->rows )
			continue;
		++(*wanted);
		slot = file->cache_rows != 0u ? (row % file->cache_rows) : 0u;
		if ( file->cache_rows != 0u && file->tags[slot] == row + 1u )
		{
			memcpy(req->out + index * req->out_stride, file->cache + slot * file->row_bytes, file->row_bytes);
			continue;
		}
		file->misses[missing].index = index;
		file->misses[missing].row = row;
		++missing;
	}
	return(missing);
}

static SparkStatus RowFileDispatchSpans(
	SparkRowFile *file, const SparkRowFileRequest *req, uint64_t spans)
{
	SparkStatus status = SPARK_STATUS_OK;
	uint64_t wake;
	pthread_mutex_lock(&file->job_lock);
	file->out = req->out;
	file->out_stride = req->out_stride;
	file->span_left = spans;
	file->failed = 0u;
	__atomic_store_n(&file->span_next, 0u, __ATOMIC_RELEASE);
	__atomic_store_n(&file->span_count, spans, __ATOMIC_RELEASE);
	if ( spans >= file->workers )
		pthread_cond_broadcast(&file->job_ready);
	else
	{
		for ( wake = 0u; wake < spans; ++wake )
			pthread_cond_signal(&file->job_ready);
	}
	while ( file->span_left != 0u )
		pthread_cond_wait(&file->job_done, &file->job_lock);
	if ( file->failed != 0u )
		status = SPARK_STATUS_IO_ERROR;
	__atomic_store_n(&file->span_count, 0u, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&file->job_lock);
	return(status);
}

static uint32_t RowCacheReadTryEnter(SparkRowFile *file)
{
	uint32_t gate = __atomic_load_n(&file->cache_gate, __ATOMIC_ACQUIRE);
	while ( (gate & SPARK_ROW_CACHE_WRITE_BIT) == 0u )
	{
		if ( __atomic_compare_exchange_n(
				&file->cache_gate, &gate, gate + 1u, 1, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) )
			return(1u);
	}
	return(0u);
}

static uint32_t RowFileTryCacheFast(SparkRowFile *file, const SparkRowFileRequest *req)
{
	uint64_t wanted = 0u, index;
	uint32_t all_hit = 1u;
	if ( req->count == 0u )
		return(1u);
	if ( file->cache_rows == 0u || RowCacheReadTryEnter(file) == 0u )
		return(0u);
	for ( index = 0u; index < req->count; ++index )
	{
		uint64_t row, slot;
		if ( req->ids[index] < req->first_id )
			continue;
		row = (uint64_t)req->ids[index] - (uint64_t)req->first_id;
		if ( row >= file->rows )
			continue;
		++wanted;
		slot = row % file->cache_rows;
		if ( file->tags[slot] != row + 1u )
		{
			all_hit = 0u;
			break;
		}
		memcpy(
			req->out + index * req->out_stride,
			file->cache + slot * file->row_bytes,
			(size_t)file->row_bytes);
	}
	__atomic_fetch_sub(&file->cache_gate, 1u, __ATOMIC_RELEASE);
	if ( all_hit == 0u )
		return(0u);
	__atomic_fetch_add(&file->counters.requested, wanted, __ATOMIC_RELAXED);
	__atomic_fetch_add(&file->counters.cached, wanted, __ATOMIC_RELAXED);
	return(1u);
}

static void RowFilePopulateCache(
	SparkRowFile *file, const SparkRowFileRequest *req, uint64_t missing)
{
	uint64_t index;
	uint32_t spins = 0u;
	if ( file->cache_rows == 0u )
		return;
	__atomic_fetch_or(&file->cache_gate, SPARK_ROW_CACHE_WRITE_BIT, __ATOMIC_ACQ_REL);
	while ( (__atomic_load_n(&file->cache_gate, __ATOMIC_ACQUIRE) & ~SPARK_ROW_CACHE_WRITE_BIT) != 0u )
	{
		if ( ++spins < 4096u )
			RowCpuRelax();
		else
			sched_yield();
	}
	for ( index = 0u; index < missing; ++index )
	{
		const uint64_t row = file->sorted[index].row;
		const uint64_t slot = row % file->cache_rows;
		memcpy(
			file->cache + slot * file->row_bytes,
			req->out + file->sorted[index].index * req->out_stride,
			(size_t)file->row_bytes);
		file->tags[slot] = row + 1u;
	}
	__atomic_fetch_and(&file->cache_gate, ~SPARK_ROW_CACHE_WRITE_BIT, __ATOMIC_RELEASE);
}

static SparkStatus RowFileFetchBatch(SparkRowFile *file, const SparkRowFileRequest *req)
{
	uint64_t wanted = 0u;
	const uint64_t missing = RowFileCollectMisses(file, req, &wanted);
	SparkStatus status = SPARK_STATUS_OK;
	if ( missing != 0u )
	{
		SparkRowFileSortMisses(file, missing);
		status = RowFileDispatchSpans(file, req, SparkRowFilePlanSpans(file, missing));
		if ( status == SPARK_STATUS_OK )
			RowFilePopulateCache(file, req, missing);
	}
	__atomic_fetch_add(&file->counters.requested, wanted, __ATOMIC_RELAXED);
	__atomic_fetch_add(&file->counters.cached, wanted - missing, __ATOMIC_RELAXED);
	__atomic_fetch_add(&file->counters.read, missing, __ATOMIC_RELAXED);
	return(status);
}

static SparkStatus RowFileValidateFetchReq(const SparkRowFile *file, const SparkRowFileRequest *req)
{
	uint64_t last_off = 0u, total_out = 0u;
	if ( file == 0 || req == 0 || req->out_stride < file->row_bytes )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( req->count == 0u )
		return(SPARK_STATUS_OK);
	if ( req->ids == 0 || req->out == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( __builtin_mul_overflow(req->count - 1u, req->out_stride, &last_off) ||
		__builtin_add_overflow(last_off, file->row_bytes, &total_out) ||
		total_out > (uint64_t)SIZE_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkRowFileFetchReq(SparkRowFile *file, const SparkRowFileRequest *req)
{
	SparkStatus status = RowFileValidateFetchReq(file, req);
	uint64_t base;
	if ( status != SPARK_STATUS_OK )
		return(status);
	if ( RowFileTryCacheFast(file, req) != 0u )
		return(SPARK_STATUS_OK);
	pthread_mutex_lock(&file->fetch_lock);
	for ( base = 0u; base < req->count && status == SPARK_STATUS_OK; base += file->miss_capacity )
	{
		const uint64_t rem = req->count - base;
		const SparkRowFileRequest sub = {
			req->ids + base,
			rem < file->miss_capacity ? rem : file->miss_capacity,
			req->first_id,
			req->out + base * req->out_stride,
			req->out_stride
		};
		status = RowFileFetchBatch(file, &sub);
	}
	pthread_mutex_unlock(&file->fetch_lock);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	return(SPARK_STATUS_OK);
}

void SparkRowFileCount(SparkRowFile *file, SparkRowFileCounters *counters)
{
	if ( file == 0 || counters == 0 )
		return;
	memset(counters, 0, sizeof(*counters));
	counters->requested = __atomic_load_n(&file->counters.requested, __ATOMIC_RELAXED);
	counters->cached = __atomic_load_n(&file->counters.cached, __ATOMIC_RELAXED);
	counters->read = __atomic_load_n(&file->counters.read, __ATOMIC_RELAXED);
}
