#include "sparkpipe/spark_f8c12_codec.h"

#include <string.h>

#include "sparkpipe/spark_error_site.h"

static void SparkF8c12StoreU16Le(uint8_t *dst, uint16_t value)
{
	dst[0] = (uint8_t)(value & 0xFFu);
	dst[1] = (uint8_t)((value >> 8) & 0xFFu);
}

static void SparkF8c12StoreU32Le(uint8_t *dst, uint32_t value)
{
	dst[0] = (uint8_t)(value & 0xFFu);
	dst[1] = (uint8_t)((value >> 8) & 0xFFu);
	dst[2] = (uint8_t)((value >> 16) & 0xFFu);
	dst[3] = (uint8_t)((value >> 24) & 0xFFu);
}

static void SparkF8c12StoreU64Le(uint8_t *dst, uint64_t value)
{
	SparkF8c12StoreU32Le(dst, (uint32_t)(value & 0xFFFFFFFFu));
	SparkF8c12StoreU32Le(dst + 4, (uint32_t)((value >> 32) & 0xFFFFFFFFu));
}

static uint16_t SparkF8c12LoadU16Le(const uint8_t *src)
{
	return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8));
}

static uint32_t SparkF8c12LoadU32Le(const uint8_t *src)
{
	return (uint32_t)src[0] | ((uint32_t)src[1] << 8) |
		((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

static uint64_t SparkF8c12LoadU64Le(const uint8_t *src)
{
	uint64_t lo = (uint64_t)SparkF8c12LoadU32Le(src);
	uint64_t hi = (uint64_t)SparkF8c12LoadU32Le(src + 4);
	return lo | (hi << 32);
}

uint64_t SparkF8c12EncodedBytes(uint64_t element_count, uint64_t escape_count)
{
	uint64_t nibble_bytes;
	uint64_t escape_bytes;
	if ( element_count > (uint64_t)SPARK_F8C12_MAX_ELEMENTS || escape_count > element_count )
		return 0u;
	nibble_bytes = (element_count + 1u) >> 1;
	escape_bytes = escape_count * (uint64_t)SPARK_F8C12_ESCAPE_RECORD_BYTES;
	return (uint64_t)SPARK_F8C12_HEADER_BYTES + element_count + nibble_bytes + escape_bytes;
}

uint64_t SparkF8c12MaxEncodedBytes(uint64_t element_count)
{
	return SparkF8c12EncodedBytes(element_count, element_count);
}

SparkStatus SparkF8c12PlanEncode(const uint16_t *bf16_values, uint64_t element_count, SparkF8c12Plan *plan)
{
	uint64_t hist[128];
	uint64_t i;
	uint64_t window;
	uint64_t best_count;
	uint32_t best_base;
	uint32_t base;
	if ( plan == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( element_count > (uint64_t)SPARK_F8C12_MAX_ELEMENTS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( element_count > 0u && bf16_values == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(hist, 0, sizeof(hist));
	for ( i = 0u; i < element_count; ++i ) {
		uint32_t pair = (uint32_t)((bf16_values[i] >> 8) & 0x7Fu);
		hist[pair]++;
	}
	window = 0u;
	for ( base = 0u; base < SPARK_F8C12_WINDOW_PAIRS; ++base )
		window += hist[base];
	best_base = 0u;
	best_count = window;
	for ( base = 1u; base <= SPARK_F8C12_MAX_HIGH_BASE; ++base ) {
		window = window - hist[base - 1u] + hist[base + SPARK_F8C12_WINDOW_PAIRS - 1u];
		if ( window > best_count ) {
			best_count = window;
			best_base = base;
		}
	}
	plan->high_base = best_base;
	plan->flags = 0u;
	plan->element_count = element_count;
	plan->escape_count = element_count - best_count;
	plan->encoded_bytes = SparkF8c12EncodedBytes(element_count, plan->escape_count);
	return SPARK_STATUS_OK;
}

SparkStatus SparkF8c12Encode(const uint16_t *bf16_values, uint64_t element_count, uint8_t *out_buffer,
	uint64_t out_capacity, uint64_t *out_written_bytes)
{
	SparkF8c12Plan plan;
	SparkStatus status;
	uint64_t nibble_bytes;
	uint8_t *low_dst;
	uint8_t *nibble_dst;
	uint8_t *esc_idx_dst;
	uint8_t *esc_val_dst;
	uint64_t i;
	uint64_t esc_written;
	uint32_t hb;
	uint32_t hb_hi;
	if ( out_buffer == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkF8c12PlanEncode(bf16_values, element_count, &plan);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( out_capacity < plan.encoded_bytes )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkF8c12StoreU32Le(out_buffer + 0u, SPARK_F8C12_MAGIC);
	SparkF8c12StoreU32Le(out_buffer + 4u, SPARK_F8C12_VERSION);
	SparkF8c12StoreU32Le(out_buffer + 8u, plan.high_base);
	SparkF8c12StoreU32Le(out_buffer + 12u, plan.flags);
	SparkF8c12StoreU64Le(out_buffer + 16u, plan.element_count);
	SparkF8c12StoreU64Le(out_buffer + 24u, plan.escape_count);
	nibble_bytes = (element_count + 1u) >> 1;
	low_dst = out_buffer + SPARK_F8C12_HEADER_BYTES;
	nibble_dst = low_dst + element_count;
	esc_idx_dst = nibble_dst + nibble_bytes;
	esc_val_dst = esc_idx_dst + (plan.escape_count * 4u);
	if ( nibble_bytes > 0u )
		memset(nibble_dst, 0, (size_t)nibble_bytes);
	hb = plan.high_base;
	hb_hi = hb + SPARK_F8C12_WINDOW_PAIRS - 1u;
	esc_written = 0u;
	for ( i = 0u; i < element_count; ++i ) {
		uint16_t raw = bf16_values[i];
		uint32_t pair = (uint32_t)((raw >> 8) & 0x7Fu);
		uint8_t nib = 0u;
		low_dst[i] = (uint8_t)(raw & 0xFFu);
		if ( pair >= hb && pair <= hb_hi ) {
			uint32_t sign = (uint32_t)(raw >> 15);
			uint32_t delta = pair - hb;
			nib = (uint8_t)((sign << 3) | delta);
		} else {
			SparkF8c12StoreU32Le(esc_idx_dst + (esc_written * 4u), (uint32_t)i);
			SparkF8c12StoreU16Le(esc_val_dst + (esc_written * 2u), raw);
			esc_written++;
		}
		if ( (i & 1u) == 0u )
			nibble_dst[i >> 1] = nib;
		else
			nibble_dst[i >> 1] = (uint8_t)(nibble_dst[i >> 1] | (uint8_t)(nib << 4));
	}
	if ( esc_written != plan.escape_count )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( out_written_bytes != 0 )
		*out_written_bytes = plan.encoded_bytes;
	return SPARK_STATUS_OK;
}

SparkStatus SparkF8c12Inspect(const uint8_t *encoded, uint64_t encoded_bytes, SparkF8c12Plan *plan)
{
	uint32_t magic;
	uint32_t version;
	uint32_t high_base;
	uint32_t flags;
	uint64_t element_count;
	uint64_t escape_count;
	uint64_t expected_bytes;
	if ( encoded == 0 || plan == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( encoded_bytes < SPARK_F8C12_HEADER_BYTES )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	magic = SparkF8c12LoadU32Le(encoded + 0u);
	version = SparkF8c12LoadU32Le(encoded + 4u);
	high_base = SparkF8c12LoadU32Le(encoded + 8u);
	flags = SparkF8c12LoadU32Le(encoded + 12u);
	element_count = SparkF8c12LoadU64Le(encoded + 16u);
	escape_count = SparkF8c12LoadU64Le(encoded + 24u);
	if ( magic != SPARK_F8C12_MAGIC )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( version != SPARK_F8C12_VERSION )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( flags != 0u || high_base > SPARK_F8C12_MAX_HIGH_BASE )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	expected_bytes = SparkF8c12EncodedBytes(element_count, escape_count);
	if ( expected_bytes == 0u || encoded_bytes != expected_bytes )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	plan->high_base = high_base;
	plan->flags = flags;
	plan->element_count = element_count;
	plan->escape_count = escape_count;
	plan->encoded_bytes = expected_bytes;
	return SPARK_STATUS_OK;
}

SparkStatus SparkF8c12Decode(const uint8_t *encoded, uint64_t encoded_bytes, uint16_t *out_bf16,
	uint64_t out_element_capacity, uint64_t *out_element_count)
{
	SparkF8c12Plan plan;
	SparkStatus status;
	uint64_t nibble_bytes;
	const uint8_t *low_src;
	const uint8_t *nibble_src;
	const uint8_t *esc_idx_src;
	const uint8_t *esc_val_src;
	uint64_t i;
	uint64_t e;
	uint32_t hb;
	uint32_t prev_idx;
	status = SparkF8c12Inspect(encoded, encoded_bytes, &plan);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( out_element_capacity < plan.element_count )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( plan.element_count > 0u && out_bf16 == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	nibble_bytes = (plan.element_count + 1u) >> 1;
	low_src = encoded + SPARK_F8C12_HEADER_BYTES;
	nibble_src = low_src + plan.element_count;
	esc_idx_src = nibble_src + nibble_bytes;
	esc_val_src = esc_idx_src + (plan.escape_count * 4u);
	if ( (plan.element_count & 1u) != 0u && (nibble_src[nibble_bytes - 1u] >> 4) != 0u )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	hb = plan.high_base;
	for ( i = 0u; i < plan.element_count; ++i ) {
		uint8_t packed = nibble_src[i >> 1];
		uint8_t nib = (i & 1u) == 0u ? (uint8_t)(packed & 0x0Fu) : (uint8_t)(packed >> 4);
		uint16_t sign = (uint16_t)((nib >> 3) & 1u);
		uint16_t delta = (uint16_t)(nib & 7u);
		uint16_t pair = (uint16_t)(hb + delta);
		out_bf16[i] = (uint16_t)((sign << 15) | (pair << 8) | (uint16_t)low_src[i]);
	}
	prev_idx = 0u;
	for ( e = 0u; e < plan.escape_count; ++e ) {
		uint32_t idx = SparkF8c12LoadU32Le(esc_idx_src + (e * 4u));
		uint16_t val = SparkF8c12LoadU16Le(esc_val_src + (e * 2u));
		if ( (uint64_t)idx >= plan.element_count )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( e > 0u && idx <= prev_idx )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		prev_idx = idx;
		out_bf16[idx] = val;
	}
	if ( out_element_count != 0 )
		*out_element_count = plan.element_count;
	return SPARK_STATUS_OK;
}
