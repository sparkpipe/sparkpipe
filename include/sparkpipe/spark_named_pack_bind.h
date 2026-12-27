#ifndef SPARKPIPE_SPARK_NAMED_PACK_BIND_H
#define SPARKPIPE_SPARK_NAMED_PACK_BIND_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"

typedef struct SparkNamedTensorQuery {
	const SparkNamedPack *pack;
	const char *tag;
	const char *name;
	const char *kind;
} SparkNamedTensorQuery;

static inline SparkStatus SparkNamedTensorRangeReq(
	const SparkNamedTensorQuery *q,
	uint64_t *offset,
	uint64_t *bytes,
	uint32_t *rows)
{
	SparkNamedPackEntry entry;
	if (SparkNamedPackEntryLoad(q->pack, q->name, &entry) != SPARK_STATUS_OK ||
		strcmp(entry.kind, q->kind) != 0 || entry.shape_count < 1u) {
		fprintf(stderr, "%s: pack tensor %s missing or not %s\n",
			q->tag, q->name, q->kind);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	*offset = q->pack->payload_base + entry.payload_offset;
	*bytes = entry.bytes;
	if (rows != 0) {
		*rows = entry.shape[0];
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkNamedBindSizedReq(
	const SparkNamedTensorQuery *q,
	SparkWeightdLazyPack *lazy_pack,
	uint64_t expected_bytes,
	const void **bound)
{
	uint64_t offset, bytes;
	const void *slice = 0;
	if (SparkNamedTensorRangeReq(q, &offset, &bytes, 0) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (expected_bytes == 0u || bytes != expected_bytes) {
		fprintf(stderr,
			"%s: pack tensor %s is %" PRIu64 " bytes, the stage geometry needs %" PRIu64 "\n",
			q->tag, q->name, (uint64_t)bytes, (uint64_t)expected_bytes);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	if (SparkWeightdLazyPackSlice(lazy_pack, offset, bytes, &slice) != SPARK_STATUS_OK ||
		slice == 0) {
		fprintf(stderr, "%s: weightd has no resident bytes for %s\n", q->tag, q->name);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	*bound = slice;
	return SPARK_STATUS_OK;
}

#ifndef __cplusplus
#define SparkNamedPackTensorRange(pack, tag, name, kind, off, bytes, rows) \
	SparkNamedTensorRangeReq( \
		&(const SparkNamedTensorQuery){(pack), (tag), (name), (kind)}, (off), (bytes), (rows))
#define SparkNamedPackBindSized(pack, lp, tag, name, kind, exp_bytes, bound) \
	SparkNamedBindSizedReq( \
		&(const SparkNamedTensorQuery){(pack), (tag), (name), (kind)}, (lp), (exp_bytes), (bound))
#endif

#endif
