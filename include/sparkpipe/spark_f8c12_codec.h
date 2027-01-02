#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_F8C12_MAGIC 0x32314338u
#define SPARK_F8C12_STRIPED_MAGIC 0x53323143u
#define SPARK_F8C12_VERSION 1u
#define SPARK_F8C12_HEADER_BYTES 32u
#define SPARK_F8C12_STRIPED_HEADER_BYTES 32u
#define SPARK_F8C12_ROW_DESC_BYTES 16u
#define SPARK_F8C12_WINDOW_PAIRS 8u
#define SPARK_F8C12_MAX_HIGH_BASE 120u
#define SPARK_F8C12_ESCAPE_RECORD_BYTES 6u
#define SPARK_F8C12_MAX_ELEMENTS UINT32_MAX

typedef union SparkBf16Bits {
	uint16_t raw;
	struct {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
		uint16_t sign : 1;
		uint16_t pair : 7;
		uint16_t low : 8;
#else
		uint16_t low : 8;
		uint16_t pair : 7;
		uint16_t sign : 1;
#endif
	} fields;
} SparkBf16Bits;

typedef union SparkF8c12NibblePair {
	uint8_t raw;
	struct {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
		uint8_t hi_sign : 1;
		uint8_t hi_delta : 3;
		uint8_t lo_sign : 1;
		uint8_t lo_delta : 3;
#else
		uint8_t lo_delta : 3;
		uint8_t lo_sign : 1;
		uint8_t hi_delta : 3;
		uint8_t hi_sign : 1;
#endif
	} fields;
} SparkF8c12NibblePair;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(SparkBf16Bits) == 2u, "SparkBf16Bits must be 2 bytes");
_Static_assert(sizeof(SparkF8c12NibblePair) == 1u, "SparkF8c12NibblePair must be 1 byte");
#endif

typedef struct SparkF8c12Plan {
	uint32_t high_base, flags;
	uint64_t element_count, escape_count, encoded_bytes;
} SparkF8c12Plan;

typedef struct SparkF8c12StripedPlan {
	uint32_t row_count, row_elements, row_nibble_bytes;
	uint32_t total_escapes, flags, reserved;
	uint64_t encoded_bytes;
} SparkF8c12StripedPlan;

typedef struct SparkFcOut {
	uint8_t *buf;
	uint64_t cap;
	uint64_t *written;
} SparkFcOut;

uint64_t spark_fc_bytes(uint64_t element_count, uint64_t escape_count);

uint64_t spark_fc_max_bytes(uint64_t element_count);

SparkStatus spark_fc_plan(const uint16_t *bf16_values, uint64_t element_count, SparkF8c12Plan *plan);

SparkStatus spark_fc_encode(const uint16_t *bf16_values, uint64_t element_count, uint8_t *out_buffer,
	uint64_t out_capacity, uint64_t *out_written_bytes);

SparkStatus spark_fc_inspect(const uint8_t *encoded, uint64_t encoded_bytes, SparkF8c12Plan *plan);

SparkStatus spark_fc_decode(const uint8_t *encoded, uint64_t encoded_bytes, uint16_t *out_bf16,
	uint64_t out_element_capacity, uint64_t *out_element_count);

uint64_t spark_fc_sbytes(uint32_t row_count, uint32_t row_elements, uint32_t total_escapes);

SparkStatus spark_fc_splan(const uint16_t *bf16_rows, uint32_t row_count, uint32_t row_elements,
	SparkF8c12StripedPlan *plan);

SparkStatus spark_fc_sencode(const uint16_t *bf16_rows, uint32_t row_count, uint32_t row_elements,
	const SparkFcOut *out);

SparkStatus spark_fc_sinspect(const uint8_t *encoded, uint64_t encoded_bytes, SparkF8c12StripedPlan *plan);

SparkStatus spark_fc_srow(const uint8_t *encoded, uint64_t encoded_bytes, uint32_t row_index,
	uint16_t *out_row, uint32_t out_element_capacity);

SparkStatus spark_fc_sall(const uint8_t *encoded, uint64_t encoded_bytes, uint16_t *out_rows,
	uint64_t out_element_capacity, uint64_t *out_element_count);

#define SparkF8c12EncodedBytes spark_fc_bytes
#define SparkF8c12MaxEncodedBytes spark_fc_max_bytes
#define SparkF8c12PlanEncode spark_fc_plan
#define SparkF8c12Encode spark_fc_encode
#define SparkF8c12Inspect spark_fc_inspect
#define SparkF8c12Decode spark_fc_decode
#define SparkF8c12StripedEncodedBytes spark_fc_sbytes
#define SparkF8c12StripedPlanEncode spark_fc_splan
#define SparkF8c12StripedEncode(rows, rc, re, buf, cap, w) \
	spark_fc_sencode((rows), (rc), (re), &(const SparkFcOut){(buf), (cap), (w)})
#define SparkF8c12StripedInspect spark_fc_sinspect
#define SparkF8c12StripedDecodeRow spark_fc_srow
#define SparkF8c12StripedDecodeAll spark_fc_sall

#ifdef __cplusplus
}
#endif
