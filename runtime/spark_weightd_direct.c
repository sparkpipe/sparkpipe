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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define DIRECT_SLOT_EMPTY 0u
#define DIRECT_SLOT_FULL 1u

typedef struct DirectSlot {
	uint8_t *buffer;
	uint64_t block;
	uint64_t length;
	uint32_t state;
	SparkStatus status;
} DirectSlot;

typedef struct DirectBlock {
	uint64_t start;
	uint64_t end;
} DirectBlock;

struct SparkWeightdDirect {
	uint64_t block_bytes;
	uint64_t capacity;
	uint32_t readers;
	uint32_t slot_count;
	DirectSlot slots[2u * SPARK_WEIGHTD_DIRECT_READERS_MAX];
};

typedef struct DirectRun {
	SparkWeightdDirect *direct;
	const DirectBlock *blocks;
	uint64_t block_count;
	int32_t fd;
	uint32_t is_direct;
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

SparkStatus SparkWeightdDirectCreate(uint64_t block_bytes, uint32_t readers,
	SparkWeightdDirect **out)
{
	if (out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*out = 0;
	if (!direct_config_valid(block_bytes, readers)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkWeightdDirect *direct = (SparkWeightdDirect *)calloc(1u, sizeof(*direct));
	if (direct == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	direct->block_bytes = block_bytes;
	direct->capacity = block_bytes + 2u * SPARK_WEIGHTD_DIRECT_ALIGNMENT;
	direct->readers = readers;
	direct->slot_count = 2u * readers;
	for (uint32_t index = 0u; index < direct->slot_count; index++) {
		void *buffer = 0;
		if (posix_memalign(&buffer, (size_t)SPARK_WEIGHTD_DIRECT_ALIGNMENT,
				(size_t)direct->capacity) != 0) {
			SparkWeightdDirectDestroy(direct);
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		direct->slots[index].buffer = (uint8_t *)buffer;
	}
	*out = direct;
	return SPARK_STATUS_OK;
}

void SparkWeightdDirectDestroy(SparkWeightdDirect *direct)
{
	if (direct == 0) {
		return;
	}
	for (uint32_t index = 0u; index < 2u * SPARK_WEIGHTD_DIRECT_READERS_MAX; index++) {
		free(direct->slots[index].buffer);
	}
	free(direct);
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
	(void)snprintf(path, sizeof(path), "/proc/self/fd/%" PRId32, fd);
	int32_t reopened = (int32_t)open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
	if (reopened < 0) {
		return -1;
	}
	int32_t same = (fstat(fd, &before) == 0 && fstat(reopened, &after) == 0 &&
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

static SparkStatus direct_validate_spans(const SparkWeightdDirectSpan *spans, uint32_t span_count,
	uint64_t *total_out)
{
	uint64_t total = 0u;
	for (uint32_t index = 0u; index < span_count; index++) {
		if (spans[index].bytes == 0u || spans[index].offset > UINT64_MAX - spans[index].bytes) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		if (index > 0u &&
			spans[index].offset < spans[index - 1u].offset + spans[index - 1u].bytes) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		total += spans[index].bytes;
	}
	*total_out = total;
	return SPARK_STATUS_OK;
}

static uint64_t direct_coalesce_end(const SparkWeightdDirectSpan *spans, uint32_t span_count,
	uint64_t start, uint64_t block_bytes, uint32_t *index_io)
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

static SparkStatus direct_plan(const SparkWeightdDirectSpan *spans, uint32_t span_count,
	uint64_t block_bytes, DirectBlock **blocks_out, uint64_t *count_out)
{
	uint64_t total = 0u;
	SparkStatus st = direct_validate_spans(spans, span_count, &total);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	uint64_t capacity = (uint64_t)span_count + total / block_bytes + 1u;
	DirectBlock *blocks = (DirectBlock *)calloc((size_t)capacity, sizeof(*blocks));
	if (blocks == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	uint64_t count = 0u;
	uint64_t position = 0u;
	uint32_t index = 0u;
	while (index < span_count) {
		uint64_t start = spans[index].offset > position ? spans[index].offset : position;
		uint64_t end = direct_coalesce_end(spans, span_count, start, block_bytes, &index);
		if (count >= capacity) {
			free(blocks);
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		blocks[count].start = start;
		blocks[count].end = end;
		count++;
		position = end;
	}
	*blocks_out = blocks;
	*count_out = count;
	return SPARK_STATUS_OK;
}

static SparkStatus direct_read_block(DirectRun *run, const DirectBlock *block, DirectSlot *slot)
{
	uint64_t mask = SPARK_WEIGHTD_DIRECT_ALIGNMENT - 1u;
	uint64_t first = run->is_direct != 0u ? (block->start & ~mask) : block->start;
	uint64_t last = run->is_direct != 0u ? ((block->end + mask) & ~mask) : block->end;
	uint64_t want = last - first;
	uint64_t got = 0u;
	if (want > run->direct->capacity) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	while (got < want) {
		ssize_t moved = pread(run->fd, slot->buffer + got, (size_t)(want - got),
			(off_t)(first + got));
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
	for (uint64_t block = reader->index; block < run->block_count; block += run->direct->readers) {
		DirectSlot *slot = &run->direct->slots[block % run->direct->slot_count];
		pthread_mutex_lock(&run->lock);
		while (slot->state != DIRECT_SLOT_EMPTY && run->abort == 0u) {
			pthread_cond_wait(&run->changed, &run->lock);
		}
		if (run->abort != 0u) {
			pthread_mutex_unlock(&run->lock);
			break;
		}
		pthread_mutex_unlock(&run->lock);
		SparkStatus status = direct_read_block(run, &run->blocks[block], slot);
		pthread_mutex_lock(&run->lock);
		slot->status = status;
		slot->block = block;
		slot->state = DIRECT_SLOT_FULL;
		pthread_cond_broadcast(&run->changed);
		pthread_mutex_unlock(&run->lock);
		if (status != SPARK_STATUS_OK) {
			break;
		}
	}
	return 0;
}

static SparkStatus direct_deliver(DirectSinkCtx *ctx, const DirectBlock *block,
	const uint8_t *data)
{
	for (uint32_t index = ctx->cursor; index < ctx->span_count; index++) {
		if (ctx->spans[index].offset >= block->end) {
			break;
		}
		uint64_t span_end = ctx->spans[index].offset + ctx->spans[index].bytes;
		uint64_t piece_start = ctx->spans[index].offset > block->start
			? ctx->spans[index].offset : block->start;
		uint64_t piece_end = span_end < block->end ? span_end : block->end;
		if (piece_end > piece_start) {
			SparkStatus st = ctx->sink(ctx->context, index,
				piece_start - ctx->spans[index].offset,
				data + (piece_start - block->start), piece_end - piece_start);
			if (st != SPARK_STATUS_OK) {
				SPARK_RETURN(st);
			}
		}
		if (span_end > block->end) {
			break;
		}
		ctx->cursor = index + 1u;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus direct_consume_blocks(DirectRun *run, DirectSinkCtx *sink_ctx,
	uint64_t *sink_ns, uint64_t *bytes_read)
{
	SparkStatus status = SPARK_STATUS_OK;
	SparkWeightdDirect *direct = run->direct;
	const uint64_t align_mask = ~(SPARK_WEIGHTD_DIRECT_ALIGNMENT - 1u);
	for (uint64_t block = 0u; status == SPARK_STATUS_OK && block < run->block_count; block++) {
		DirectSlot *slot = &direct->slots[block % direct->slot_count];
		pthread_mutex_lock(&run->lock);
		while (!(slot->state == DIRECT_SLOT_FULL && slot->block == block)) {
			pthread_cond_wait(&run->changed, &run->lock);
		}
		pthread_mutex_unlock(&run->lock);
		status = slot->status;
		if (status == SPARK_STATUS_OK) {
			uint64_t bstart = run->blocks[block].start;
			uint64_t first = run->is_direct != 0u ? (bstart & align_mask) : bstart;
			uint64_t mark = SparkMonotonicNs();
			status = direct_deliver(sink_ctx, &run->blocks[block],
				slot->buffer + (bstart - first));
			*sink_ns += SparkMonotonicNs() - mark;
			*bytes_read += slot->length;
		}
		pthread_mutex_lock(&run->lock);
		slot->state = DIRECT_SLOT_EMPTY;
		if (status != SPARK_STATUS_OK) {
			run->abort = 1u;
		}
		pthread_cond_broadcast(&run->changed);
		pthread_mutex_unlock(&run->lock);
	}
	return status;
}

static SparkStatus direct_spawn_readers(DirectRun *run, DirectReader *readers,
	pthread_t *threads, uint32_t *launched)
{
	*launched = 0u;
	for (uint32_t index = 0u; index < run->direct->slot_count; index++) {
		run->direct->slots[index].state = DIRECT_SLOT_EMPTY;
		run->direct->slots[index].status = SPARK_STATUS_OK;
	}
	for (uint32_t index = 0u; index < run->direct->readers && index < run->block_count; index++) {
		readers[index].run = run;
		readers[index].index = index;
		if (pthread_create(&threads[index], 0, direct_reader_main, &readers[index]) != 0) {
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
		(*launched)++;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdDirectStream(SparkWeightdDirect *direct, int32_t fd, uint32_t is_direct,
	const SparkWeightdDirectSpan *spans, uint32_t span_count, SparkWeightdDirectSink sink,
	void *context, SparkWeightdDirectStats *stats)
{
	if (direct == 0 || fd < 0 || sink == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (spans == 0 && span_count != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	uint64_t started_ns = SparkMonotonicNs();
	DirectBlock *blocks = 0;
	uint64_t block_count = 0u;
	SparkStatus status = direct_plan(spans, span_count, direct->block_bytes, &blocks, &block_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	DirectRun run;
	memset(&run, 0, sizeof(run));
	run.direct = direct;
	run.blocks = blocks;
	run.block_count = block_count;
	run.fd = fd;
	run.is_direct = is_direct;
	pthread_mutex_init(&run.lock, 0);
	pthread_cond_init(&run.changed, 0);
	DirectReader readers[SPARK_WEIGHTD_DIRECT_READERS_MAX];
	pthread_t threads[SPARK_WEIGHTD_DIRECT_READERS_MAX];
	uint32_t launched = 0u;
	uint64_t sink_ns = 0u;
	uint64_t bytes_read = 0u;
	status = direct_spawn_readers(&run, readers, threads, &launched);
	if (status == SPARK_STATUS_OK) {
		DirectSinkCtx sink_ctx = { spans, span_count, sink, context, 0u };
		status = direct_consume_blocks(&run, &sink_ctx, &sink_ns, &bytes_read);
	}
	pthread_mutex_lock(&run.lock);
	run.abort = 1u;
	pthread_cond_broadcast(&run.changed);
	pthread_mutex_unlock(&run.lock);
	for (uint32_t index = 0u; index < launched; index++) {
		pthread_join(threads[index], 0);
	}
	pthread_cond_destroy(&run.changed);
	pthread_mutex_destroy(&run.lock);
	free(blocks);
	if (stats != 0) {
		stats->bytes_read = bytes_read;
		stats->blocks = block_count;
		stats->wall_ns = SparkMonotonicNs() - started_ns;
		stats->sink_ns = sink_ns;
		stats->direct = is_direct;
		stats->readers = direct->readers;
	}
	SPARK_RETURN(status);
}
