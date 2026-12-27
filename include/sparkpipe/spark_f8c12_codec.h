#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_F8C12_MAGIC 0x32314338u
#define SPARK_F8C12_VERSION 1u
#define SPARK_F8C12_HEADER_BYTES 32u
#define SPARK_F8C12_WINDOW_PAIRS 8u
#define SPARK_F8C12_MAX_HIGH_BASE 120u
#define SPARK_F8C12_ESCAPE_RECORD_BYTES 6u
#define SPARK_F8C12_MAX_ELEMENTS UINT32_MAX

typedef struct SparkF8c12Plan {
	uint32_t high_base;
	uint32_t flags;
	uint64_t element_count;
	uint64_t escape_count;
	uint64_t encoded_bytes;
} SparkF8c12Plan;

uint64_t SparkF8c12EncodedBytes(uint64_t element_count, uint64_t escape_count);

uint64_t SparkF8c12MaxEncodedBytes(uint64_t element_count);

SparkStatus SparkF8c12PlanEncode(const uint16_t *bf16_values, uint64_t element_count, SparkF8c12Plan *plan);

SparkStatus SparkF8c12Encode(const uint16_t *bf16_values, uint64_t element_count, uint8_t *out_buffer,
	uint64_t out_capacity, uint64_t *out_written_bytes);

SparkStatus SparkF8c12Inspect(const uint8_t *encoded, uint64_t encoded_bytes, SparkF8c12Plan *plan);

SparkStatus SparkF8c12Decode(const uint8_t *encoded, uint64_t encoded_bytes, uint16_t *out_bf16,
	uint64_t out_element_capacity, uint64_t *out_element_count);

#ifdef __cplusplus
}
#endif
