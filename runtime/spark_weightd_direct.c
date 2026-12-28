#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "sparkpipe/spark_weightd_direct.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define DIRECT_SLOT_EMPTY 0u
#define DIRECT_SLOT_READING 1u
#define DIRECT_SLOT_FULL 2u

typedef struct DirectBlock {
	uint64_t start;
	uint64_t end;
} DirectBlock;

typedef struct DirectSlot {
	uint8_t *buffer;
	DirectBlock range;
	uint64_t block;
	uint64_t length;
	uint32_t state;
	SparkStatus status;
} DirectSlot;

struct SparkWeightdDirect {
	size_t arena_bytes;
	uint64_t block_bytes;
	uint64_t capacity;
	uint32_t readers;
	uint32_t slot_count;
	DirectSlot slots[2u * SPARK_WEIGHTD_DIRECT_READERS_MAX];
};

typedef struct DirectRun {
	SparkWeightdDirect *direct;
	const SparkWeightdDirectSpan *spans;
	uint32_t span_count;
	uint32_t cursor_span;
	uint64_t cursor_pos;
	uint64_t issued_blocks;
	uint64_t consumed_blocks;
	int32_t fd;
	uint32_t is_direct;
	uint32_t stream_done;
	uint32_t abort;
	pthread_mutex_t lock;
	pthread_cond_t changed;
} DirectRun;

typedef struct DirectReader {
	DirectRun *run;
	uint32_t index;
} DirectReader;

typedef struct DirectSinkCtx {
	const SparkWeightdDirectSpan *spans;
	uint32_t span_count;
	SparkWeightdDirectSink sink;
	void *context;
	uint32_t cursor;
} DirectSinkCtx;

static int32_t direct_config_valid(uint64_t block_bytes, uint32_t readers)
{
	if (readers == 0u || readers > SPARK_WEIGHTD_DIRECT_READERS_MAX) {
		return 0;
	}
	if (block_bytes < SPARK_WEIGHTD_DIRECT_ALIGNMENT || block_bytes > (UINT64_C(1) << 32)) {
		return 0;
	}
	return (block_bytes % SPARK_WEIGHTD_DIRECT_ALIGNMENT) == 0u ? 1 : 0;
}

SparkStatus SparkWeightdDirectCreate(
	uint64_t block_bytes,
	uint32_t readers,
	SparkWeightdDirect **out)
{
	size_t hdr_bytes;
	size_t slot_cap;
	size_t arena_bytes;
	uint32_t slot_count;
	void *mapped;
	SparkWeightdDirect *direct;
	if (out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*out = 0;
	if (!direct_config_valid(block_bytes, readers)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	slot_count = 2u * readers;
	slot_cap = (size_t)(block_bytes + 2u * SPARK_WEIGHTD_DIRECT_ALIGNMENT);
	hdr_bytes = (sizeof(*direct) + 4095u) & ~(size_t)4095u;
	arena_bytes = hdr_bytes + (size_t)slot_count * slot_cap;
	mapped = mmap(0, arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (mapped == MAP_FAILED) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	direct = (SparkWeightdDirect *)mapped;
	direct->arena_bytes = arena_bytes;
	direct->block_bytes = block_bytes;
	direct->capacity = (uint64_t)slot_cap;
	direct->readers = readers;
	direct->slot_count = slot_count;
	for (uint32_t idx = 0u; idx < slot_count; idx++) {
		direct->slots[idx].buffer = (uint8_t *)mapped + hdr_bytes + (size_t)idx * slot_cap;
	}
	*out = direct;
	return SPARK_STATUS_OK;
}

void SparkWeightdDirectDestroy(SparkWeightdDirect *direct)
{
	if (direct == 0 || direct->arena_bytes == 0u) {
		return;
	}
	(void)munmap(direct, direct->arena_bytes);
}

int32_t SparkWeightdDirectOpen(const char *path, uint32_t *is_direct)
{
	int32_t fd = -1;
	if (is_direct != 0) {
		*is_direct = 0u;
	}
	if (path == 0) {
		return -1;
	}
#ifdef O_DIRECT
	fd = (int32_t)open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
	if (fd >= 0) {
		if (is_direct != 0) {
			*is_direct = 1u;
		}
		return fd;
	}
	if (errno != EINVAL) {
		return -1;
	}
#endif
	fd = (int32_t)open(path, O_RDONLY | O_CLOEXEC);
	return fd;
}

#ifdef O_DIRECT
static int32_t direct_try_reopen(int32_t fd, uint32_t *is_direct)
{
	char path[64];
	struct stat before;
	struct stat after;
	int32_t reopened;
	int32_t same;
	(void)snprintf(path, sizeof(path), "/proc/self/fd/%" PRId32, fd);
	reopened = (int32_t)open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
	if (reopened < 0) {
		return -1;
	}
	same = (fstat(fd, &before) == 0 && fstat(reopened, &after) == 0 &&
		before.st_dev == after.st_dev) ? 1 : 0;
	if (same && before.st_ino == after.st_ino) {
		if (is_direct != 0) {
			*is_direct = 1u;
		}
		return reopened;
	}
	(void)close(reopened);
	return -1;
}
#endif

int32_t SparkWeightdDirectReopen(int32_t fd, uint32_t *is_direct)
{
	if (is_direct != 0) {
		*is_direct = 0u;
	}
	if (fd < 0) {
		return -1;
	}
#ifdef O_DIRECT
	int32_t reopened = direct_try_reopen(fd, is_direct);
	if (reopened >= 0) {
		return reopened;
	}
#endif
	return (int32_t)dup(fd);
}

static SparkStatus direct_validate_spans(
	const SparkWeightdDirectSpan *spans,
	uint32_t span_count)
{
	const uint64_t max_end = (uint64_t)INT64_MAX - SPARK_WEIGHTD_DIRECT_ALIGNMENT;
	for (uint32_t idx = 0u; idx < span_count; idx++) {
		if (spans[idx].bytes == 0u || spans[idx].bytes > max_end ||
			spans[idx].offset > max_end - spans[idx].bytes) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		if (idx > 0u &&
			spans[idx].offset < spans[idx - 1u].offset + spans[idx - 1u].bytes) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	return SPARK_STATUS_OK;
}

static uint64_t direct_coalesce_end(
	const SparkWeightdDirectSpan *spans,
	uint32_t span_count,
	uint64_t start,
	uint64_t block_bytes,
	uint32_t *index_io)
{
	uint32_t idx = *index_io;
	uint64_t span_end = spans[idx].offset + spans[idx].bytes;
	uint64_t end = (span_end - start) > block_bytes ? start + block_bytes : span_end;
	if (end != span_end) {
		return end;
	}
	idx++;
	while (idx < span_count &&
		spans[idx].offset - end <= SPARK_WEIGHTD_DIRECT_GAP_BYTES &&
		spans[idx].offset + spans[idx].bytes - start <= block_bytes) {
		end = spans[idx].offset + spans[idx].bytes;
		idx++;
	}
	*index_io = idx;
	return end;
}

static uint32_t direct_claim_next_slot(
	DirectRun *run,
	DirectSlot **slot_out,
	DirectBlock *range_out)
{
	SparkWeightdDirect *direct = run->direct;
	uint64_t blk_id;
	uint64_t start;
	uint64_t end;
	DirectSlot *slot;
	pthread_mutex_lock(&run->lock);
	while (run->abort == 0u && run->cursor_span < run->span_count &&
		(run->issued_blocks - run->consumed_blocks) >= direct->slot_count) {
		pthread_cond_wait(&run->changed, &run->lock);
	}
	if (run->abort != 0u || run->cursor_span >= run->span_count) {
		if (run->cursor_span >= run->span_count && run->stream_done == 0u) {
			run->stream_done = 1u;
			pthread_cond_broadcast(&run->changed);
		}
		pthread_mutex_unlock(&run->lock);
		return 0u;
	}
	blk_id = run->issued_blocks;
	slot = &direct->slots[blk_id % direct->slot_count];
	start = run->spans[run->cursor_span].offset > run->cursor_pos
		? run->spans[run->cursor_span].offset
		: run->cursor_pos;
	end = direct_coalesce_end(
		run->spans, run->span_count, start, direct->block_bytes, &run->cursor_span);
	run->cursor_pos = end;
	run->issued_blocks = blk_id + 1u;
	if (run->cursor_span >= run->span_count) {
		run->stream_done = 1u;
		pthread_cond_broadcast(&run->changed);
	}
	slot->block = blk_id;
	slot->range.start = start;
	slot->range.end = end;
	slot->state = DIRECT_SLOT_READING;
	*slot_out = slot;
	*range_out = slot->range;
	pthread_mutex_unlock(&run->lock);
	return 1u;
}

static SparkStatus direct_pread_span(
	const DirectRun *run,
	uint64_t first,
	uint64_t want,
	uint8_t *dst,
	uint64_t *got_out)
{
	const uint64_t mask = SPARK_WEIGHTD_DIRECT_ALIGNMENT - 1u;
	uint64_t got = 0u;
	while (got < want) {
		ssize_t moved = pread(run->fd, dst + got, (size_t)(want - got), (off_t)(first + got));
		if (moved < 0 && errno == EINTR) {
			continue;
		}
		if (moved < 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		if (moved == 0) {
			break;
		}
		got += (uint64_t)moved;
		if (run->is_direct != 0u && ((uint64_t)moved & mask) != 0u) {
			break;
		}
	}
	*got_out = got;
	return SPARK_STATUS_OK;
}

static SparkStatus direct_read_block(
	const DirectRun *run,
	const DirectBlock *block,
	DirectSlot *slot)
{
	const uint64_t mask = SPARK_WEIGHTD_DIRECT_ALIGNMENT - 1u;
	uint64_t first = run->is_direct != 0u ? (block->start & ~mask) : block->start;
	uint64_t last = run->is_direct != 0u ? ((block->end + mask) & ~mask) : block->end;
	uint64_t want = last - first;
	uint64_t got = 0u;
	SparkStatus st;
	if (want > run->direct->capacity) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	st = direct_pread_span(run, first, want, slot->buffer, &got);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (got < block->end - first) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	slot->length = got;
	return SPARK_STATUS_OK;
}

static void *direct_reader_main(void *argument)
{
	DirectReader *reader = (DirectReader *)argument;
	DirectRun *run = reader->run;
	for (;;) {
		DirectSlot *slot = 0;
		DirectBlock range = { 0u, 0u };
		SparkStatus status;
		if (direct_claim_next_slot(run, &slot, &range) == 0u) {
			break;
		}
		status = direct_read_block(run, &range, slot);
		pthread_mutex_lock(&run->lock);
		slot->status = status;
		slot->state = DIRECT_SLOT_FULL;
		if (status != SPARK_STATUS_OK) {
			run->abort = 1u;
		}
		pthread_cond_broadcast(&run->changed);
		pthread_mutex_unlock(&run->lock);
		if (status != SPARK_STATUS_OK) {
			break;
		}
	}
	return 0;
}

static SparkStatus direct_deliver_block(
	DirectSinkCtx *ctx,
	const DirectBlock *block,
	const uint8_t *data)
{
	for (uint32_t idx = ctx->cursor; idx < ctx->span_count; idx++) {
		uint64_t span_end;
		uint64_t piece_start;
		uint64_t piece_end;
		if (ctx->spans[idx].offset >= block->end) {
			break;
		}
		span_end = ctx->spans[idx].offset + ctx->spans[idx].bytes;
		piece_start = ctx->spans[idx].offset > block->start ? ctx->spans[idx].offset : block->start;
		piece_end = span_end < block->end ? span_end : block->end;
		if (piece_end > piece_start) {
			SparkStatus st = ctx->sink(
				ctx->context,
				idx,
				piece_start - ctx->spans[idx].offset,
				data + (piece_start - block->start),
				piece_end - piece_start);
			if (st != SPARK_STATUS_OK) {
				SPARK_RETURN(st);
			}
		}
		if (span_end > block->end) {
			break;
		}
		ctx->cursor = idx + 1u;
	}
	return SPARK_STATUS_OK;
}

static uint32_t direct_wait_slot_ready(DirectRun *run, DirectSlot *slot, uint64_t block)
{
	uint32_t done = 0u;
	pthread_mutex_lock(&run->lock);
	while (!(slot->state == DIRECT_SLOT_FULL && slot->block == block)) {
		if (run->stream_done != 0u && block >= run->issued_blocks) {
			done = 1u;
			break;
		}
		pthread_cond_wait(&run->changed, &run->lock);
	}
	pthread_mutex_unlock(&run->lock);
	return done;
}

static SparkStatus direct_consume_blocks(
	DirectRun *run,
	DirectSinkCtx *sink_ctx,
	uint64_t *sink_ns,
	uint64_t *bytes_read)
{
	SparkStatus status = SPARK_STATUS_OK;
	SparkWeightdDirect *direct = run->direct;
	const uint64_t align_mask = ~(SPARK_WEIGHTD_DIRECT_ALIGNMENT - 1u);
	for (uint64_t block = 0u; status == SPARK_STATUS_OK; block++) {
		DirectSlot *slot = &direct->slots[block % direct->slot_count];
		DirectBlock range;
		if (direct_wait_slot_ready(run, slot, block) != 0u) {
			break;
		}
		status = slot->status;
		range = slot->range;
		if (status == SPARK_STATUS_OK) {
			uint64_t first = run->is_direct != 0u ? (range.start & align_mask) : range.start;
			uint64_t mark = SparkMonotonicNs();
			status = direct_deliver_block(sink_ctx, &range, slot->buffer + (range.start - first));
			*sink_ns += SparkMonotonicNs() - mark;
			*bytes_read += slot->length;
		}
		pthread_mutex_lock(&run->lock);
		slot->state = DIRECT_SLOT_EMPTY;
		run->consumed_blocks = block + 1u;
		if (status != SPARK_STATUS_OK) {
			run->abort = 1u;
		}
		pthread_cond_broadcast(&run->changed);
		pthread_mutex_unlock(&run->lock);
	}
	return status;
}

static SparkStatus direct_spawn_readers(
	DirectRun *run,
	DirectReader *readers,
	pthread_t *threads,
	uint32_t *launched)
{
	uint32_t limit = run->direct->readers;
	if (run->span_count < limit) {
		limit = run->span_count;
	}
	*launched = 0u;
	for (uint32_t idx = 0u; idx < run->direct->slot_count; idx++) {
		run->direct->slots[idx].state = DIRECT_SLOT_EMPTY;
		run->direct->slots[idx].status = SPARK_STATUS_OK;
	}
	if (limit == 0u) {
		run->stream_done = 1u;
	}
	for (uint32_t idx = 0u; idx < limit; idx++) {
		readers[idx].run = run;
		readers[idx].index = idx;
		if (pthread_create(&threads[idx], 0, direct_reader_main, &readers[idx]) != 0) {
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
		(*launched)++;
	}
	return SPARK_STATUS_OK;
}

static void direct_fill_stats(
	const SparkWeightdDirect *direct,
	const DirectRun *run,
	uint64_t started_ns,
	uint64_t sink_ns,
	SparkWeightdDirectStats *stats)
{
	if (stats == 0) {
		return;
	}
	stats->blocks = run->issued_blocks;
	stats->wall_ns = SparkMonotonicNs() - started_ns;
	stats->sink_ns = sink_ns;
	stats->direct = run->is_direct;
	stats->readers = direct->readers;
}

SparkStatus SparkWeightdDirectRunReq(
	SparkWeightdDirect *direct,
	const SparkWeightdDirectRequest *req)
{
	DirectRun run;
	DirectReader readers[SPARK_WEIGHTD_DIRECT_READERS_MAX];
	pthread_t threads[SPARK_WEIGHTD_DIRECT_READERS_MAX];
	uint32_t launched = 0u;
	uint64_t started_ns;
	uint64_t sink_ns = 0u;
	uint64_t bytes_read = 0u;
	SparkStatus status;
	if (direct == 0 || req == 0 || req->fd < 0 || req->sink == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (req->spans == 0 && req->span_count != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	started_ns = SparkMonotonicNs();
	status = direct_validate_spans(req->spans, req->span_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	memset(&run, 0, sizeof(run));
	run.direct = direct;
	run.spans = req->spans;
	run.span_count = req->span_count;
	run.fd = req->fd;
	run.is_direct = req->is_direct;
	pthread_mutex_init(&run.lock, 0);
	pthread_cond_init(&run.changed, 0);
	status = direct_spawn_readers(&run, readers, threads, &launched);
	if (status == SPARK_STATUS_OK) {
		DirectSinkCtx sink_ctx = { req->spans, req->span_count, req->sink, req->context, 0u };
		status = direct_consume_blocks(&run, &sink_ctx, &sink_ns, &bytes_read);
	}
	pthread_mutex_lock(&run.lock);
	run.abort = 1u;
	pthread_cond_broadcast(&run.changed);
	pthread_mutex_unlock(&run.lock);
	for (uint32_t idx = 0u; idx < launched; idx++) {
		pthread_join(threads[idx], 0);
	}
	pthread_cond_destroy(&run.changed);
	pthread_mutex_destroy(&run.lock);
	if (req->stats != 0) {
		req->stats->bytes_read = bytes_read;
		direct_fill_stats(direct, &run, started_ns, sink_ns, req->stats);
	}
	SPARK_RETURN(status);
}
