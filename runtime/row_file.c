#include "sparkpipe/spark_row_file.h"
#include "sparkpipe/spark_error_site.h"

#include <errno.h>
#include <fcntl.h>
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
#if defined(__linux__)
#define SPARK_ROW_FILE_SLOTS 128u
#else
#define SPARK_ROW_FILE_SLOTS 1u
#endif

typedef struct SparkRowFileMiss {
	uint64_t index, row;
} SparkRowFileMiss;

typedef struct SparkRowFileSpan {
	uint64_t first, bytes, miss_begin, miss_end;
} SparkRowFileSpan;

typedef struct SparkRowFileJob {
	const SparkRowFileSpan *spans;
	uint8_t *out;
	uint64_t stride, next, end;
} SparkRowFileJob;

#if defined(__linux__)
typedef struct SparkRowFileRing {
	int32_t descriptor;
	void *map, *sqe_map;
	size_t map_bytes, sqe_bytes;
	uint32_t *sq_tail, *sq_mask, *sq_array, *cq_head, *cq_tail, *cq_mask;
	struct io_uring_sqe *sqes;
	struct io_uring_cqe *cqes;
} SparkRowFileRing;
#endif

struct SparkRowFile {
	int32_t descriptor;
	uint64_t offset, rows, file_bytes;
	uint32_t row_bytes, cache_rows, workers, started;
	uint64_t *tags;
	uint8_t *cache;
	pthread_t threads[SPARK_ROW_FILE_MAX_WORKERS];
	uint8_t *blocks[SPARK_ROW_FILE_MAX_WORKERS];
#if defined(__linux__)
	SparkRowFileRing rings[SPARK_ROW_FILE_MAX_WORKERS];
	uint32_t rings_open;
#endif
	pthread_mutex_t fetch_lock, job_lock;
	pthread_cond_t job_ready, job_done;
	SparkRowFileMiss *misses, *sorted;
	uint64_t miss_capacity;
	uint64_t *radix_counts;
	SparkRowFileSpan *spans;
	uint64_t span_capacity, span_count, span_next, span_left;
	uint8_t *out;
	uint64_t out_stride;
	uint32_t stop, failed;
	SparkRowFileCounters counters;
};

typedef struct SparkRowFileWorker {
	SparkRowFile *file;
	uint32_t index;
} SparkRowFileWorker;

static int32_t SparkRowFileCopy(
	const SparkRowFile *f, const SparkRowFileSpan *sp, const uint8_t *blk, uint64_t done, const SparkRowFileJob *job) {
	for ( uint64_t at = sp->miss_begin; at < sp->miss_end; ++at ) {
		const SparkRowFileMiss *miss = &f->sorted[at];
		const uint64_t start = f->offset + miss->row * f->row_bytes - sp->first;
		if ( start + f->row_bytes > done ) return(-3);
		memcpy(job->out + miss->index * job->stride, blk + start, f->row_bytes);
	}
	return(0);
}

static uint32_t SparkRowFileTake(SparkRowFile *file, SparkRowFileJob *job) {
	pthread_mutex_lock(&file->job_lock);
	if ( file->span_next < file->span_count ) {
		uint64_t take = (file->span_count - file->span_next) / (4u * file->workers);
		if ( take == 0u ) take = 1u;
		if ( take > SPARK_ROW_FILE_BATCH_SPANS ) take = SPARK_ROW_FILE_BATCH_SPANS;
		job->spans = file->spans;
		job->out = file->out;
		job->stride = file->out_stride;
		job->next = file->span_next;
		job->end = file->span_next + take;
		file->span_next = job->end;
	}
	pthread_mutex_unlock(&file->job_lock);
	return job->next < job->end ? 1u : 0u;
}

#if defined(__linux__)
typedef struct SparkRowFileRingCtx {
	SparkRowFile *file;
	SparkRowFileRing *ring;
	uint8_t *buffers;
	SparkRowFileJob job;
	uint64_t span_of[SPARK_ROW_FILE_SLOTS], done_of[SPARK_ROW_FILE_SLOTS];
	uint32_t idle[SPARK_ROW_FILE_SLOTS], idle_count, inflight, unsubmitted, failed, more;
} SparkRowFileRingCtx;

static void SparkRowFileRingClose(SparkRowFileRing *ring) {
	if ( ring->sqe_map != 0 && ring->sqe_map != MAP_FAILED ) munmap(ring->sqe_map, ring->sqe_bytes);
	if ( ring->map != 0 && ring->map != MAP_FAILED ) munmap(ring->map, ring->map_bytes);
	if ( ring->descriptor >= 0 ) close(ring->descriptor);
	ring->descriptor = -1;
}

static int32_t SparkRowFileRingOpen(SparkRowFileRing *ring) {
	struct io_uring_params params;
	const int32_t prot = PROT_READ | PROT_WRITE, flags = MAP_SHARED | MAP_POPULATE;
	memset(&params, 0, sizeof(params));
	memset(ring, 0, sizeof(*ring));
	ring->descriptor = (int32_t)syscall(__NR_io_uring_setup, SPARK_ROW_FILE_SLOTS, &params);
	if ( ring->descriptor < 0 || (params.features & IORING_FEAT_SINGLE_MMAP) == 0u ) {
		SparkRowFileRingClose(ring);
		return(-1);
	}
	const size_t sq_bytes = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
	const size_t cq_bytes = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
	ring->map_bytes = sq_bytes > cq_bytes ? sq_bytes : cq_bytes;
	ring->sqe_bytes = params.sq_entries * sizeof(struct io_uring_sqe);
	ring->map = mmap(0, ring->map_bytes, prot, flags, ring->descriptor, IORING_OFF_SQ_RING);
	ring->sqe_map = mmap(0, ring->sqe_bytes, prot, flags, ring->descriptor, IORING_OFF_SQES);
	if ( ring->map == MAP_FAILED || ring->sqe_map == MAP_FAILED ) {
		SparkRowFileRingClose(ring);
		return(-1);
	}
	uint8_t *base = (uint8_t *)ring->map;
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

static void SparkRowFileRingRead(SparkRowFileRing *r, int32_t fd, uint8_t *b, uint64_t off, uint64_t len, uint32_t sl) {
	const uint32_t tail = *r->sq_tail, at = tail & *r->sq_mask;
	struct io_uring_sqe *sqe = &r->sqes[at];
	memset(sqe, 0, sizeof(*sqe));
	sqe->opcode = IORING_OP_READ;
	sqe->fd = fd;
	sqe->addr = (uint64_t)(uintptr_t)b;
	sqe->len = (uint32_t)len;
	sqe->off = off;
	sqe->user_data = sl;
	r->sq_array[at] = at;
	__atomic_store_n(r->sq_tail, tail + 1u, __ATOMIC_RELEASE);
}

static void SparkRowFileRingCqe(SparkRowFileRingCtx *ctx, const struct io_uring_cqe *cqe, uint64_t *finished) {
	const uint32_t slot = (uint32_t)cqe->user_data;
	const int32_t res = cqe->res;
	const SparkRowFileSpan *sp = &ctx->job.spans[ctx->span_of[slot]];
	uint8_t *blk = ctx->buffers + (uint64_t)slot * SPARK_ROW_FILE_SLOT_BYTES;
	if ( res > 0 ) ctx->done_of[slot] += (uint64_t)res;
	const uint64_t d = ctx->done_of[slot];
	const int32_t retry = (res == -EINTR || res == -EAGAIN);
	const int32_t partial = (res > 0 && d < sp->bytes && sp->first + d < ctx->file->file_bytes);
	if ( retry || partial ) {
		SparkRowFileRingRead(ctx->ring, ctx->file->descriptor, blk + d, sp->first + d, sp->bytes - d, slot);
		++ctx->unsubmitted;
		return;
	}
	if ( res < 0 || SparkRowFileCopy(ctx->file, sp, blk, d, &ctx->job) != 0 ) ctx->failed = 1u;
	ctx->idle[ctx->idle_count++] = slot;
	--ctx->inflight;
	++*finished;
}

static void SparkRowFileRingFill(SparkRowFileRingCtx *ctx) {
	while ( ctx->idle_count != 0u && ctx->more != 0u ) {
		if ( ctx->job.next == ctx->job.end && SparkRowFileTake(ctx->file, &ctx->job) == 0u ) {
			ctx->more = 0u;
			break;
		}
		const uint32_t slot = ctx->idle[--ctx->idle_count];
		const SparkRowFileSpan *sp = &ctx->job.spans[ctx->job.next];
		uint8_t *buf = ctx->buffers + (uint64_t)slot * SPARK_ROW_FILE_SLOT_BYTES;
		ctx->span_of[slot] = ctx->job.next++;
		ctx->done_of[slot] = 0u;
		SparkRowFileRingRead(ctx->ring, ctx->file->descriptor, buf, sp->first, sp->bytes, slot);
		++ctx->inflight;
		++ctx->unsubmitted;
	}
}

static uint32_t SparkRowFileReadSpans(SparkRowFile *file, uint32_t worker, uint64_t *finished) {
	SparkRowFileRingCtx ctx = { .file = file, .ring = &file->rings[worker],
		.buffers = file->blocks[worker], .idle_count = SPARK_ROW_FILE_SLOTS, .more = 1u };
	for ( uint32_t slot = 0u; slot < SPARK_ROW_FILE_SLOTS; ++slot ) ctx.idle[slot] = slot;
	for ( ;; ) {
		SparkRowFileRingFill(&ctx);
		if ( ctx.inflight == 0u ) return ctx.failed;
		const int64_t entered = syscall(
			__NR_io_uring_enter, ctx.ring->descriptor, ctx.unsubmitted, 1u, IORING_ENTER_GETEVENTS, 0, 0);
		if ( entered < 0 ) {
			if ( errno == EINTR || errno == EAGAIN || errno == EBUSY ) continue;
			*finished += ctx.inflight + (ctx.job.end - ctx.job.next);
			return 1u;
		}
		ctx.unsubmitted -= (uint32_t)entered;
		uint32_t head = *ctx.ring->cq_head;
		const uint32_t tail = __atomic_load_n(ctx.ring->cq_tail, __ATOMIC_ACQUIRE);
		for ( ; head != tail; ++head ) SparkRowFileRingCqe(&ctx, &ctx.ring->cqes[head & *ctx.ring->cq_mask], finished);
		__atomic_store_n(ctx.ring->cq_head, head, __ATOMIC_RELEASE);
	}
}
#else
static uint32_t SparkRowFileReadOne(
	SparkRowFile *file, uint8_t *blk, const SparkRowFileSpan *span, uint64_t *done_out) {
	uint64_t done = 0u;
	while ( done < span->bytes ) {
		const ssize_t got = pread(file->descriptor, blk + done,
			(size_t)(span->bytes - done), (off_t)(span->first + done));
		if ( got < 0 && errno == EINTR ) continue;
		if ( got <= 0 ) {
			*done_out = done;
			return got < 0 ? 1u : 0u;
		}
		done += (uint64_t)got;
		if ( span->first + done >= file->file_bytes ) break;
	}
	*done_out = done;
	return 0u;
}

static uint32_t SparkRowFileReadSpans(SparkRowFile *file, uint32_t worker, uint64_t *finished) {
	SparkRowFileJob job = { 0, 0, 0u, 0u, 0u };
	uint32_t failed = 0u;
	uint8_t *blk = file->blocks[worker];
	while ( SparkRowFileTake(file, &job) != 0u )
		for ( ; job.next < job.end; ++job.next, ++*finished ) {
			uint64_t done = 0u;
			failed |= SparkRowFileReadOne(file, blk, &job.spans[job.next], &done);
			if ( SparkRowFileCopy(file, &job.spans[job.next], blk, done, &job) != 0 ) failed = 1u;
		}
	return failed;
}
#endif

static void *SparkRowFileWork(void *argument) {
	SparkRowFileWorker *worker = (SparkRowFileWorker *)argument;
	SparkRowFile *file = worker->file;
	const uint32_t index = worker->index;
	free(worker);
	pthread_mutex_lock(&file->job_lock);
	for ( ;; ) {
		while ( file->stop == 0u && file->span_next >= file->span_count )
			pthread_cond_wait(&file->job_ready, &file->job_lock);
		if ( file->stop != 0u ) break;
		pthread_mutex_unlock(&file->job_lock);
		uint64_t finished = 0u;
		const uint32_t failed = SparkRowFileReadSpans(file, index, &finished);
		pthread_mutex_lock(&file->job_lock);
		if ( failed != 0u ) file->failed = 1u;
		file->span_left -= finished;
		if ( file->span_left == 0u ) pthread_cond_signal(&file->job_done);
	}
	pthread_mutex_unlock(&file->job_lock);
	return(0);
}

static void SparkRowFileSortMisses(SparkRowFile *file, uint64_t count) {
	const uint64_t buckets = 1ull << SPARK_ROW_FILE_RADIX_BITS;
	uint32_t bits = 1u;
	SparkRowFileMiss *from = file->misses, *to = file->sorted;
	while ( bits < 64u && (file->rows - 1u) >> bits != 0u ) ++bits;
	for ( uint32_t shift = 0u; shift < bits; shift += SPARK_ROW_FILE_RADIX_BITS ) {
		uint64_t total = 0u;
		memset(file->radix_counts, 0, (size_t)buckets * sizeof(uint64_t));
		for ( uint64_t at = 0u; at < count; ++at ) ++file->radix_counts[(from[at].row >> shift) & (buckets - 1u)];
		for ( uint64_t bucket = 0u; bucket < buckets; ++bucket ) {
			const uint64_t here = file->radix_counts[bucket];
			file->radix_counts[bucket] = total;
			total += here;
		}
		for ( uint64_t at = 0u; at < count; ++at )
			to[file->radix_counts[(from[at].row >> shift) & (buckets - 1u)]++] = from[at];
		SparkRowFileMiss *swap = from;
		from = to;
		to = swap;
	}
	if ( from != file->sorted ) memcpy(file->sorted, from, (size_t)count * sizeof(*from));
}

static uint64_t SparkRowFilePlanSpans(SparkRowFile *file, uint64_t count) {
	const uint64_t blk = SPARK_ROW_FILE_BLOCK_BYTES;
	uint64_t spans = 0u;
	for ( uint64_t at = 0u; at < count; ++at ) {
		const uint64_t begin = file->offset + file->sorted[at].row * file->row_bytes, end = begin + file->row_bytes;
		const uint64_t first = begin - begin % blk, last = (end + blk - 1u) / blk * blk;
		SparkRowFileSpan *span = spans != 0u ? &file->spans[spans - 1u] : 0;
		if ( span != 0 && first < span->first + span->bytes && last - span->first <= SPARK_ROW_FILE_SLOT_BYTES ) {
			if ( last > span->first + span->bytes ) span->bytes = last - span->first;
			span->miss_end = at + 1u;
			continue;
		}
		if ( span != 0 && first == span->first + span->bytes && last - span->first <= SPARK_ROW_FILE_SPAN_BYTES ) {
			span->bytes = last - span->first;
			span->miss_end = at + 1u;
			continue;
		}
		file->spans[spans++] = (SparkRowFileSpan){ first, last - first, at, at + 1u };
	}
	return(spans);
}

void SparkRowFileClose(SparkRowFile *file) {
	if ( file == 0 ) return;
	pthread_mutex_lock(&file->job_lock);
	file->stop = 1u;
	pthread_cond_broadcast(&file->job_ready);
	pthread_mutex_unlock(&file->job_lock);
	for ( uint32_t index = 0u; index < file->started; ++index ) pthread_join(file->threads[index], 0);
	for ( uint32_t index = 0u; index < file->workers; ++index ) free(file->blocks[index]);
#if defined(__linux__)
	for ( uint32_t index = 0u; index < file->rings_open; ++index ) SparkRowFileRingClose(&file->rings[index]);
#endif
	if ( file->descriptor >= 0 ) close(file->descriptor);
	pthread_cond_destroy(&file->job_done);
	pthread_cond_destroy(&file->job_ready);
	pthread_mutex_destroy(&file->job_lock);
	pthread_mutex_destroy(&file->fetch_lock);
	free(file->misses);
	free(file->sorted);
	free(file->spans);
	free(file->radix_counts);
	free(file->cache);
	free(file->tags);
	free(file);
}

static SparkStatus SparkRowFileOpenFd(SparkRowFile *file, const char *path, uint32_t buffered) {
	struct stat status;
#if defined(O_DIRECT)
	file->descriptor = open(path, O_RDONLY | O_CLOEXEC | (buffered != 0u ? 0 : O_DIRECT));
#else
	file->descriptor = open(path, O_RDONLY | O_CLOEXEC);
#if defined(F_NOCACHE)
	if ( file->descriptor >= 0 && buffered == 0u ) (void)fcntl(file->descriptor, F_NOCACHE, 1);
#endif
#endif
	if ( file->descriptor < 0 || fstat(file->descriptor, &status) != 0 ) return SPARK_STATUS_NOT_FOUND;
	file->file_bytes = (uint64_t)status.st_size;
	if ( file->offset > file->file_bytes || file->rows > (file->file_bytes - file->offset) / file->row_bytes )
		return SPARK_STATUS_SCHEMA_ERROR;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkRowFileAllocBufs(SparkRowFile *file) {
	const size_t slot_bytes = (size_t)SPARK_ROW_FILE_SLOTS * SPARK_ROW_FILE_SLOT_BYTES;
	if ( file->cache_rows != 0u ) {
		file->tags = (uint64_t *)calloc(file->cache_rows, sizeof(uint64_t));
		file->cache = (uint8_t *)malloc((size_t)file->cache_rows * file->row_bytes);
		if ( file->tags == 0 || file->cache == 0 ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	file->radix_counts = (uint64_t *)malloc(((size_t)1u << SPARK_ROW_FILE_RADIX_BITS) * sizeof(uint64_t));
	if ( file->radix_counts == 0 ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	for ( uint32_t index = 0u; index < file->workers; ++index )
		if ( posix_memalign((void **)&file->blocks[index], SPARK_ROW_FILE_BLOCK_BYTES, slot_bytes) != 0 ) {
			file->blocks[index] = 0;
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
#if defined(__linux__)
	for ( ; file->rings_open < file->workers; ++file->rings_open )
		if ( SparkRowFileRingOpen(&file->rings[file->rings_open]) != 0 ) return SPARK_STATUS_IO_ERROR;
#endif
	for ( uint32_t index = 0u; index < file->workers; ++index ) {
		SparkRowFileWorker *worker = (SparkRowFileWorker *)malloc(sizeof(*worker));
		if ( worker == 0 ) return SPARK_STATUS_CAPACITY_EXCEEDED;
		*worker = (SparkRowFileWorker){ file, index };
		if ( pthread_create(&file->threads[index], 0, SparkRowFileWork, worker) != 0 ) {
			free(worker);
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
		file->started = index + 1u;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkRowFileOpen(const char *path, const SparkRowFileOptions *options, SparkRowFile **out) {
	if ( path == 0 || options == 0 || out == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( options->rows == 0u || options->row_bytes == 0u || options->row_bytes > SPARK_ROW_FILE_BLOCK_BYTES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( options->workers == 0u || options->workers > SPARK_ROW_FILE_MAX_WORKERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*out = 0;
	SparkRowFile *file = (SparkRowFile *)calloc(1u, sizeof(*file));
	if ( file == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	pthread_mutex_init(&file->fetch_lock, 0);
	pthread_mutex_init(&file->job_lock, 0);
	pthread_cond_init(&file->job_ready, 0);
	pthread_cond_init(&file->job_done, 0);
	file->offset = options->offset;
	file->rows = options->rows;
	file->row_bytes = options->row_bytes;
	file->cache_rows = options->cache_rows;
	file->workers = options->workers;
	SparkStatus status = SparkRowFileOpenFd(file, path, options->buffered);
	if ( status == SPARK_STATUS_OK ) status = SparkRowFileAllocBufs(file);
	if ( status != SPARK_STATUS_OK ) {
		SparkRowFileClose(file);
		SPARK_FAIL(status);
	}
	*out = file;
	return(SPARK_STATUS_OK);
}

static int32_t SparkRowFileGrow(SparkRowFile *file, uint64_t count) {
	SparkRowFileMiss *grown = 0, *grown_sorted = 0;
	SparkRowFileSpan *grown_spans = 0;
	if ( count <= file->miss_capacity ) return 1;
	if ( count <= SIZE_MAX / sizeof(*grown) )
		grown = (SparkRowFileMiss *)realloc(file->misses, (size_t)count * sizeof(*grown));
	if ( grown != 0 && count <= SIZE_MAX / sizeof(*grown_sorted) )
		grown_sorted = (SparkRowFileMiss *)realloc(file->sorted, (size_t)count * sizeof(*grown_sorted));
	if ( grown_sorted != 0 && count <= SIZE_MAX / sizeof(*grown_spans) )
		grown_spans = (SparkRowFileSpan *)realloc(file->spans, (size_t)count * sizeof(*grown_spans));
	if ( grown != 0 ) file->misses = grown;
	if ( grown_sorted != 0 ) file->sorted = grown_sorted;
	if ( grown_spans != 0 ) file->spans = grown_spans;
	if ( grown == 0 || grown_sorted == 0 || grown_spans == 0 ) return 0;
	file->miss_capacity = count;
	file->span_capacity = count;
	return 1;
}

static uint64_t SparkRowFileCollect(
	SparkRowFile *file, const int64_t *ids, uint64_t count, int64_t first_id, uint64_t *wanted_out) {
	uint64_t missing = 0u, wanted = 0u;
	for ( uint64_t index = 0u; index < count; ++index ) {
		if ( ids[index] < first_id ) continue;
		const uint64_t row = (uint64_t)ids[index] - (uint64_t)first_id;
		if ( row >= file->rows ) continue;
		++wanted;
		if ( file->cache_rows != 0u && file->tags[row % file->cache_rows] == row + 1u ) {
			const uint8_t *src = file->cache + (row % file->cache_rows) * file->row_bytes;
			memcpy(file->out + index * file->out_stride, src, file->row_bytes);
			continue;
		}
		file->misses[missing++] = (SparkRowFileMiss){ index, row };
	}
	*wanted_out = wanted;
	return missing;
}

static SparkStatus SparkRowFileDispatch(SparkRowFile *file, uint64_t missing) {
	SparkStatus status = SPARK_STATUS_OK;
	SparkRowFileSortMisses(file, missing);
	const uint64_t spans = SparkRowFilePlanSpans(file, missing);
	pthread_mutex_lock(&file->job_lock);
	file->span_count = spans;
	file->span_next = 0u;
	file->span_left = spans;
	file->failed = 0u;
	if ( spans >= file->workers ) pthread_cond_broadcast(&file->job_ready);
	else for ( uint64_t wake = 0u; wake < spans; ++wake ) pthread_cond_signal(&file->job_ready);
	while ( file->span_left != 0u ) pthread_cond_wait(&file->job_done, &file->job_lock);
	if ( file->failed != 0u ) status = SPARK_STATUS_IO_ERROR;
	file->span_count = 0u;
	pthread_mutex_unlock(&file->job_lock);
	if ( status == SPARK_STATUS_OK && file->cache_rows != 0u )
		for ( uint64_t index = 0u; index < missing; ++index ) {
			const uint64_t row = file->sorted[index].row, slot = row % file->cache_rows;
			const uint8_t *src = file->out + file->sorted[index].index * file->out_stride;
			memcpy(file->cache + slot * file->row_bytes, src, file->row_bytes);
			file->tags[slot] = row + 1u;
		}
	return status;
}

SparkStatus SparkRowFileFetch(
	SparkRowFile *file, const int64_t *ids, uint64_t count, int64_t first_id, uint8_t *out, uint64_t out_stride) {
	SparkStatus status = SPARK_STATUS_OK;
	uint64_t wanted = 0u, missing;
	if ( file == 0 || out_stride < file->row_bytes ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( count != 0u && (ids == 0 || out == 0) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&file->fetch_lock);
	if ( !SparkRowFileGrow(file, count) ) {
		pthread_mutex_unlock(&file->fetch_lock);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	file->out = out;
	file->out_stride = out_stride;
	missing = SparkRowFileCollect(file, ids, count, first_id, &wanted);
	if ( missing != 0u ) status = SparkRowFileDispatch(file, missing);
	file->counters.requested += wanted;
	file->counters.cached += wanted - missing;
	file->counters.read += missing;
	pthread_mutex_unlock(&file->fetch_lock);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return(SPARK_STATUS_OK);
}

void SparkRowFileCount(SparkRowFile *file, SparkRowFileCounters *counters) {
	if ( file == 0 || counters == 0 ) return;
	pthread_mutex_lock(&file->fetch_lock);
	*counters = file->counters;
	pthread_mutex_unlock(&file->fetch_lock);
}
