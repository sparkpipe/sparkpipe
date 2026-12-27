#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_weightd_manifest.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_weightd.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct ChunkSpan {
	uint64_t first;
	uint64_t last;
} ChunkSpan;

typedef struct LayerFilter {
	uint32_t active;
	uint32_t first_layer;
	uint32_t layer_count;
} LayerFilter;

static uint32_t read_u32_le(const uint8_t *p)
{
	uint32_t value;
	memcpy(&value, p, sizeof(value));
	return value;
}

static uint64_t read_u64_le(const uint8_t *p)
{
	uint64_t value;
	memcpy(&value, p, sizeof(value));
	return value;
}

static int32_t compare_offset(const void *a, const void *b)
{
	const SparkWeightdRange *left = (const SparkWeightdRange *)a;
	const SparkWeightdRange *right = (const SparkWeightdRange *)b;
	return left->offset < right->offset ? -1 : (left->offset > right->offset ? 1 : 0);
}

static int32_t compare_group(const void *a, const void *b)
{
	const SparkWeightdRange *left = (const SparkWeightdRange *)a;
	const SparkWeightdRange *right = (const SparkWeightdRange *)b;
	if (left->layer != right->layer) {
		return left->layer < right->layer ? -1 : 1;
	}
	if (left->expert != right->expert) {
		return left->expert < right->expert ? -1 : 1;
	}
	return left->kind < right->kind ? -1 : (left->kind > right->kind ? 1 : 0);
}

static void *manifest_open_array(size_t count, size_t elem)
{
	return calloc(count, elem);
}

static void manifest_free_ptr(void *ptr)
{
	free(ptr);
}

void SparkWeightdManifestDestroy(SparkWeightdManifest *manifest)
{
	if (manifest == 0) {
		return;
	}
	manifest_free_ptr(manifest->ranges);
	manifest_free_ptr(manifest->groups);
	manifest_free_ptr(manifest->spine);
	memset(manifest, 0, sizeof(*manifest));
}

static SparkStatus read_ranges(FILE *file, uint64_t pack_bytes, SparkWeightdManifest *out)
{
	uint8_t record[48];
	for (uint32_t i = 0u; i < out->range_count; i++) {
		if (fread(record, 1u, sizeof(record), file) != sizeof(record)) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		SparkWeightdRange *range = &out->ranges[i];
		range->layer = read_u32_le(record);
		range->expert = read_u32_le(record + 4u);
		range->kind = read_u32_le(record + 8u);
		range->offset = read_u64_le(record + 16u);
		range->bytes = read_u64_le(record + 24u);
		memcpy(range->digest, record + 32u, sizeof(range->digest));
		if (read_u32_le(record + 12u) != 0u || range->bytes == 0u ||
			range->bytes > SPARK_WEIGHTD_EXPERT_BYTES_MAX) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		if (range->offset > pack_bytes || range->bytes > (pack_bytes - range->offset)) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
	}
	if (fgetc(file) != EOF || ferror(file) != 0) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus build_spine(SparkWeightdManifest *out, uint64_t pack_bytes)
{
	uint64_t cursor = 0u;
	out->spine = (SparkWeightdSpan *)manifest_open_array(out->range_count + 1u, sizeof(*out->spine));
	if (out->spine == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (uint32_t i = 0u; i <= out->range_count; i++) {
		uint64_t end = i < out->range_count ? out->ranges[i].offset : pack_bytes;
		if (end > cursor) {
			SparkWeightdSpan *span = &out->spine[out->spine_count++];
			span->offset = cursor;
			span->bytes = end - cursor;
			uint64_t padding = (cursor - out->spine_allocation_bytes) & UINT64_C(255);
			if (padding > (UINT64_MAX - out->spine_allocation_bytes)) {
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			}
			span->compact_offset = out->spine_allocation_bytes + padding;
			if (span->bytes > (UINT64_MAX - span->compact_offset)) {
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			}
			out->spine_allocation_bytes = span->compact_offset + span->bytes;
			out->spine_bytes += span->bytes;
		}
		if (i < out->range_count) {
			cursor = out->ranges[i].offset + out->ranges[i].bytes;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus append_grouped_ranges(SparkWeightdManifest *out)
{
	SparkWeightdRangeGroup *group = 0;
	for (uint32_t i = 0u; i < out->range_count; i++) {
		SparkWeightdRange *range = &out->ranges[i];
		if (group == 0 || group->layer != range->layer || group->expert != range->expert) {
			group = &out->groups[out->group_count++];
			group->layer = range->layer;
			group->expert = range->expert;
			group->first_range = i;
		} else if (range->kind == out->ranges[i - 1u].kind) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		group->range_count++;
		if (group->range_count > SPARK_WEIGHTD_RANGES_PER_EXPERT_MAX) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus group_ranges(SparkWeightdManifest *out, uint64_t pack_bytes)
{
	qsort(out->ranges, out->range_count, sizeof(*out->ranges), compare_offset);
	for (uint32_t i = 1u; i < out->range_count; i++) {
		SparkWeightdRange *previous = &out->ranges[i - 1u];
		if (out->ranges[i].offset < (previous->offset + previous->bytes)) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
	}
	SparkStatus status = build_spine(out, pack_bytes);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	qsort(out->ranges, out->range_count, sizeof(*out->ranges), compare_group);
	return append_grouped_ranges(out);
}

static SparkStatus load_manifest(const char *path, FILE *file, uint64_t pack_bytes,
	SparkWeightdManifest *out)
{
	uint8_t header[16];
	if (fread(header, 1u, sizeof(header), file) != sizeof(header)) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (read_u32_le(header) != SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC ||
		read_u32_le(header + 4u) != SPARK_WEIGHTD_RANGE_MANIFEST_VERSION ||
		read_u32_le(header + 12u) != 0u) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	out->range_count = read_u32_le(header + 8u);
	if (out->range_count > SPARK_WEIGHTD_RANGE_COUNT_MAX) {
		fprintf(stderr, "weightd manifest refused: %s has %" PRIu32
			" ranges, above SPARK_WEIGHTD_RANGE_COUNT_MAX %" PRIu32
			" (%" PRIu64 " table bytes per range, %" PRIu64
			"-byte manifest table budget)\n",
			path, out->range_count, (uint32_t)SPARK_WEIGHTD_RANGE_COUNT_MAX,
			(uint64_t)SPARK_WEIGHTD_MANIFEST_RANGE_TABLE_BYTES,
			(uint64_t)SPARK_WEIGHTD_MANIFEST_TABLE_BYTES_MAX);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	out->ranges = (SparkWeightdRange *)manifest_open_array(out->range_count + 1u, sizeof(*out->ranges));
	out->groups = (SparkWeightdRangeGroup *)manifest_open_array(out->range_count + 1u, sizeof(*out->groups));
	if (out->ranges == 0 || out->groups == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	SparkStatus status = read_ranges(file, pack_bytes, out);
	if (status == SPARK_STATUS_OK) {
		status = group_ranges(out, pack_bytes);
	}
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdManifestLoad(const char *path, uint64_t pack_bytes,
	SparkWeightdManifest *out)
{
	if (out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(out, 0, sizeof(*out));
	if (path == 0 || pack_bytes == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	int32_t fd = (int32_t)open(path, O_RDONLY | O_NONBLOCK);
	if (fd < 0) {
		return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
	}
	struct stat info;
	if (fstat(fd, &info) != 0 || S_ISREG(info.st_mode) == 0) {
		(void)close(fd);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	FILE *file = fdopen(fd, "rb");
	if (file == 0) {
		(void)close(fd);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	SparkStatus status = load_manifest(path, file, pack_bytes, out);
	if (fclose(file) != 0 && status == SPARK_STATUS_OK) {
		status = SPARK_STATUS_IO_ERROR;
	}
	if (status != SPARK_STATUS_OK) {
		SparkWeightdManifestDestroy(out);
	}
	SPARK_RETURN(status);
}

const SparkWeightdRangeGroup *SparkWeightdManifestFind(const SparkWeightdManifest *manifest,
	uint32_t layer, uint32_t expert)
{
	if (manifest == 0) {
		return 0;
	}
	uint32_t low = 0u;
	uint32_t high = manifest->group_count;
	while (low < high) {
		uint32_t middle = low + ((high - low) / 2u);
		const SparkWeightdRangeGroup *group = &manifest->groups[middle];
		if (group->layer == layer && group->expert == expert) {
			return group;
		}
		int32_t before = (group->layer < layer ||
			(group->layer == layer && group->expert < expert)) ? 1 : 0;
		if (before) {
			low = middle + 1u;
		} else {
			high = middle;
		}
	}
	return 0;
}

static int32_t spine_slice_valid(const SparkWeightdManifest *manifest, uint64_t offset,
	uint64_t bytes)
{
	if (manifest == 0 || bytes == 0u || bytes > (UINT64_MAX - offset)) {
		return 0;
	}
	return (manifest->spine_count == 0u || manifest->spine != 0) ? 1 : 0;
}

SparkStatus SparkWeightdManifestSpineSlice(const SparkWeightdManifest *manifest,
	uint64_t offset, uint64_t bytes, uint64_t *compact_offset)
{
	if (compact_offset == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*compact_offset = 0u;
	if (!spine_slice_valid(manifest, offset, bytes)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	uint32_t low = 0u;
	uint32_t high = manifest->spine_count;
	while (low < high) {
		uint32_t middle = low + ((high - low) / 2u);
		const SparkWeightdSpan *span = &manifest->spine[middle];
		if (span->bytes > (UINT64_MAX - span->offset) ||
			span->bytes > (UINT64_MAX - span->compact_offset)) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		if (offset < span->offset) {
			high = middle;
		} else if ((offset - span->offset) >= span->bytes) {
			low = middle + 1u;
		} else {
			uint64_t relative = offset - span->offset;
			if (bytes > (span->bytes - relative)) {
				SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
			}
			*compact_offset = span->compact_offset + relative;
			return SPARK_STATUS_OK;
		}
	}
	SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
}

static int32_t compare_chunk_span(const void *a, const void *b)
{
	const ChunkSpan *left = (const ChunkSpan *)a;
	const ChunkSpan *right = (const ChunkSpan *)b;
	return left->first < right->first ? -1 : (left->first > right->first ? 1 : 0);
}

static int32_t layer_in_filter(const LayerFilter *filter, uint32_t layer)
{
	if (filter->active == 0u) {
		return 1;
	}
	return (layer >= filter->first_layer &&
		layer - filter->first_layer < filter->layer_count) ? 1 : 0;
}

static uint64_t sum_merged_spans(const ChunkSpan *spans, uint32_t count)
{
	uint64_t next = 0u;
	uint64_t chunks = 0u;
	for (uint32_t i = 0u; i < count; i++) {
		uint64_t first = spans[i].first < next ? next : spans[i].first;
		if (spans[i].last >= first) {
			chunks += spans[i].last - first + 1u;
			next = spans[i].last + 1u;
		}
	}
	return chunks;
}

static SparkStatus count_manifest_chunks(const SparkWeightdManifest *manifest,
	uint64_t chunk_bytes, const LayerFilter *filter, uint64_t *chunks_out)
{
	*chunks_out = 0u;
	if (manifest == 0 || chunk_bytes == 0u ||
		(manifest->range_count != 0u && manifest->ranges == 0)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (manifest->range_count == 0u) {
		return SPARK_STATUS_OK;
	}
	ChunkSpan *spans = (ChunkSpan *)manifest_open_array(manifest->range_count, sizeof(*spans));
	if (spans == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	uint32_t count = 0u;
	for (uint32_t i = 0u; i < manifest->range_count; i++) {
		const SparkWeightdRange *range = &manifest->ranges[i];
		if (!layer_in_filter(filter, range->layer)) {
			continue;
		}
		if (range->bytes == 0u || range->bytes > (UINT64_MAX - range->offset)) {
			manifest_free_ptr(spans);
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		spans[count].first = range->offset / chunk_bytes;
		spans[count].last = (range->offset + range->bytes - 1u) / chunk_bytes;
		count++;
	}
	qsort(spans, count, sizeof(*spans), compare_chunk_span);
	*chunks_out = sum_merged_spans(spans, count);
	manifest_free_ptr(spans);
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdManifestPoolBytes(const SparkWeightdManifest *manifest,
	uint64_t chunk_bytes, uint64_t *bytes_out)
{
	if (bytes_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*bytes_out = 0u;
	LayerFilter filter = { 0u, 0u, 0u };
	uint64_t count = 0u;
	SparkStatus status = count_manifest_chunks(manifest, chunk_bytes, &filter, &count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (manifest->range_count == 0u) {
		*bytes_out = chunk_bytes;
		return SPARK_STATUS_OK;
	}
	if (count > (UINT64_MAX / chunk_bytes)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	*bytes_out = count * chunk_bytes;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdManifestPoolPlan(const SparkWeightdManifest *manifest,
	uint64_t arena_bytes, uint64_t cap_bytes, SparkWeightdPoolPlan *plan)
{
	const uint64_t chunk = SPARK_WEIGHTD_EXPERT_CHUNK_BYTES;
	char cap[24];
	if (plan == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(plan, 0, sizeof(*plan));
	if (manifest == 0 || arena_bytes == 0u || arena_bytes > (UINT64_MAX - chunk)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkStatus status = SparkWeightdManifestPoolBytes(manifest, chunk, &plan->exact_bytes);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (cap_bytes > plan->exact_bytes) {
		fprintf(stderr, "weightd pool refused: cap=%" PRIu64
			" is larger than exact=%" PRIu64 ", the %" PRIu64
			"-byte chunks the pack's expert ranges touch; "
			"a larger cap only wastes memory\n",
			cap_bytes, plan->exact_bytes, chunk);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ((cap_bytes % chunk) != 0u) {
		fprintf(stderr, "weightd pool refused: cap=%" PRIu64
			" is not a whole number of %" PRIu64
			"-byte chunks (exact=%" PRIu64 ")\n",
			cap_bytes, chunk, plan->exact_bytes);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	plan->cap_bytes = cap_bytes;
	uint64_t uncap = manifest->range_count != 0u ? (arena_bytes + chunk) : plan->exact_bytes;
	plan->request_bytes = cap_bytes != 0u ? cap_bytes : uncap;
	plan->whole_arena = plan->request_bytes > arena_bytes ? 1u : 0u;
	plan->used_bytes = plan->whole_arena != 0u
		? (((arena_bytes + chunk - 1u) / chunk) * chunk)
		: plan->request_bytes;
	if (cap_bytes != 0u) {
		(void)snprintf(cap, sizeof(cap), "%" PRIu64, cap_bytes);
	} else {
		(void)snprintf(cap, sizeof(cap), "none");
	}
	fprintf(stderr, "weightd pool exact=%" PRIu64 " cap=%s used=%" PRIu64 " mode=%s\n",
		plan->exact_bytes, cap, plan->used_bytes,
		plan->whole_arena != 0u ? "whole-arena" : "slots");
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdPackPoolPlan(const char *pack_path, uint64_t arena_bytes,
	uint64_t cap_bytes, SparkWeightdPoolPlan *plan)
{
	char path[SPARK_WEIGHTD_PATH_BYTES + 8u];
	SparkWeightdManifest manifest;
	if (plan == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(plan, 0, sizeof(*plan));
	if (pack_path == 0 || pack_path[0] == 0 ||
		strlen(pack_path) >= SPARK_WEIGHTD_PATH_BYTES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	(void)snprintf(path, sizeof(path), "%s.experts", pack_path);
	SparkStatus status = SparkWeightdManifestLoad(path, arena_bytes, &manifest);
	if (status != SPARK_STATUS_OK) {
		fprintf(stderr, "weightd pool refused: %s status=%" PRId32
			"; the pool is sized from the pack's expert manifest\n",
			path, (int32_t)status);
		SPARK_RETURN(status);
	}
	status = SparkWeightdManifestPoolPlan(&manifest, arena_bytes, cap_bytes, plan);
	SparkWeightdManifestDestroy(&manifest);
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdManifestLayerChunks(const SparkWeightdManifest *manifest,
	uint64_t chunk_bytes, uint32_t first_layer, uint32_t layer_count, uint64_t *chunks)
{
	if (chunks == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*chunks = 0u;
	if (layer_count == 0u || first_layer > (UINT32_MAX - layer_count)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	LayerFilter filter = { 1u, first_layer, layer_count };
	return count_manifest_chunks(manifest, chunk_bytes, &filter, chunks);
}
