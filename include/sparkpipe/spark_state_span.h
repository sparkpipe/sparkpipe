#pragma once

#include <stdint.h>

#define SPARK_STATE_SPAN_ALIGN 16u

typedef struct SparkStateSpan {
	uint8_t *base;
	uint64_t row_stride;
	uint64_t snapshot_offset;
	uint32_t row_bytes;
	uint32_t state_rows;
} SparkStateSpan;

static inline uint32_t spark_state_span_valid(const SparkStateSpan *span)
{
	if (span->base == 0 || span->row_bytes == 0u || span->state_rows == 0u) {
		return 0u;
	}
	if (((uintptr_t)span->base % SPARK_STATE_SPAN_ALIGN) != 0u ||
		(span->row_stride % SPARK_STATE_SPAN_ALIGN) != 0u) {
		return 0u;
	}
	if ((span->row_bytes % SPARK_STATE_SPAN_ALIGN) != 0u || span->row_bytes > span->row_stride) {
		return 0u;
	}
	return 1u;
}

static inline uint64_t SparkStateSpansLayout(
	SparkStateSpan *spans,
	uint32_t span_count,
	uint32_t rows_max,
	uint32_t *row_words_max)
{
	uint64_t offset = 0u;
	uint32_t index;
	uint32_t words = 0u;
	for (index = 0u; index < span_count; index++) {
		uint32_t row_words;
		if (spark_state_span_valid(&spans[index]) == 0u) {
			return 0u;
		}
		spans[index].snapshot_offset = offset;
		offset += (uint64_t)rows_max * spans[index].row_bytes;
		row_words = spans[index].row_bytes / SPARK_STATE_SPAN_ALIGN;
		if (row_words > words) {
			words = row_words;
		}
	}
	if (row_words_max != 0) {
		*row_words_max = words;
	}
	return offset;
}
