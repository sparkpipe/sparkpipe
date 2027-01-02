#include "sparkpipe/spark_f8c12_codec.h"

#include <string.h>

#include "sparkpipe/spark_error_site.h"

typedef union SparkF8c12LeU16 {
	uint16_t value;
	uint8_t bytes[2];
} SparkF8c12LeU16;

typedef union SparkF8c12LeU32 {
	uint32_t value;
	uint8_t bytes[4];
} SparkF8c12LeU32;

typedef union SparkF8c12LeU64 {
	uint64_t value;
	uint8_t bytes[8];
} SparkF8c12LeU64;

static void wr_half(uint8_t *dst, uint16_t value)
{
	SparkF8c12LeU16 u;
	u.value = value;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
	dst[0] = u.bytes[1];
	dst[1] = u.bytes[0];
#else
	memcpy(dst, u.bytes, sizeof(u.bytes));
#endif
}

static void wr_word(uint8_t *dst, uint32_t value)
{
	SparkF8c12LeU32 u;
	u.value = value;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
	dst[0] = u.bytes[3];
	dst[1] = u.bytes[2];
	dst[2] = u.bytes[1];
	dst[3] = u.bytes[0];
#else
	memcpy(dst, u.bytes, sizeof(u.bytes));
#endif
}

static void wr_qword(uint8_t *dst, uint64_t value)
{
	SparkF8c12LeU64 u;
	u.value = value;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
	uint32_t i;
	for ( i = 0u; i < 8u; ++i )
		dst[i] = u.bytes[7u - i];
#else
	memcpy(dst, u.bytes, sizeof(u.bytes));
#endif
}

static uint16_t rd_half(const uint8_t *src)
{
	SparkF8c12LeU16 u;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
	u.bytes[0] = src[1];
	u.bytes[1] = src[0];
#else
	memcpy(u.bytes, src, sizeof(u.bytes));
#endif
	return u.value;
}

static uint32_t rd_word(const uint8_t *src)
{
	SparkF8c12LeU32 u;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
	u.bytes[0] = src[3];
	u.bytes[1] = src[2];
	u.bytes[2] = src[1];
	u.bytes[3] = src[0];
#else
	memcpy(u.bytes, src, sizeof(u.bytes));
#endif
	return u.value;
}

static uint64_t rd_qword(const uint8_t *src)
{
	SparkF8c12LeU64 u;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
	uint32_t i;
	for ( i = 0u; i < 8u; ++i )
		u.bytes[i] = src[7u - i];
#else
	memcpy(u.bytes, src, sizeof(u.bytes));
#endif
	return u.value;
}

static void pick_window(const uint16_t *bf16_values, uint64_t element_count, uint32_t *out_high_base,
	uint64_t *out_escape_count)
{
	uint64_t hist[128];
	uint64_t i;
	uint64_t window;
	uint64_t best_count;
	uint32_t best_base;
	uint32_t base;
	memset(hist, 0, sizeof(hist));
	for ( i = 0u; i < element_count; ++i ) {
		SparkBf16Bits bits;
		bits.raw = bf16_values[i];
		hist[bits.fields.pair]++;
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
	*out_high_base = best_base;
	*out_escape_count = element_count - best_count;
}

typedef struct FcEncDst {
	uint8_t *low;
	uint8_t *nib;
	uint8_t *eidx;
	uint8_t *eval;
	uint32_t hb;
} FcEncDst;

static uint64_t enc_slice(const uint16_t *bf16_values, uint64_t element_count, const FcEncDst *d)
{
	uint64_t nibble_bytes = (element_count + 1u) / 2u;
	uint64_t i;
	uint64_t esc_written = 0u;
	uint32_t high_base = d->hb, hb_hi = d->hb + SPARK_F8C12_WINDOW_PAIRS - 1u;
	if ( nibble_bytes > 0u )
		memset(d->nib, 0, (size_t)nibble_bytes);
	for ( i = 0u; i < element_count; ++i ) {
		SparkBf16Bits bits;
		SparkF8c12NibblePair pair_byte;
		uint8_t sign = 0u;
		uint8_t delta = 0u;
		bits.raw = bf16_values[i];
		if ( bits.fields.pair >= high_base && bits.fields.pair <= hb_hi ) {
			d->low[i] = (uint8_t)bits.fields.low;
			sign = (uint8_t)bits.fields.sign;
			delta = (uint8_t)(bits.fields.pair - high_base);
		} else {
			d->low[i] = 0u;
			wr_word(d->eidx + (esc_written * 4u), (uint32_t)i);
			wr_half(d->eval + (esc_written * 2u), bits.raw);
			esc_written++;
		}
		pair_byte.raw = d->nib[i / 2u];
		if ( (i % 2u) == 0u ) {
			pair_byte.fields.lo_delta = delta;
			pair_byte.fields.lo_sign = sign;
		} else {
			pair_byte.fields.hi_delta = delta;
			pair_byte.fields.hi_sign = sign;
		}
		d->nib[i / 2u] = pair_byte.raw;
	}
	return esc_written;
}

typedef struct FcDecSrc {
	const uint8_t *low;
	const uint8_t *nib;
	const uint8_t *eidx;
	const uint8_t *eval;
	uint64_t count;
	uint64_t escapes;
	uint32_t hb;
} FcDecSrc;

static SparkStatus dec_slice(const FcDecSrc *s, uint16_t *out_bf16)
{
	uint64_t element_count = s->count, escape_count = s->escapes;
	uint32_t high_base = s->hb;
	uint64_t nibble_bytes = (element_count + 1u) / 2u;
	uint64_t i;
	uint64_t e;
	uint32_t prev_idx = 0u;
	if ( (element_count % 2u) != 0u ) {
		SparkF8c12NibblePair tail;
		tail.raw = s->nib[nibble_bytes - 1u];
		if ( tail.fields.hi_delta != 0u || tail.fields.hi_sign != 0u )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	for ( i = 0u; i < element_count; ++i ) {
		SparkF8c12NibblePair pair_byte;
		SparkBf16Bits out_bits;
		pair_byte.raw = s->nib[i / 2u];
		out_bits.raw = 0u;
		out_bits.fields.low = s->low[i];
		if ( (i % 2u) == 0u ) {
			out_bits.fields.pair = (uint16_t)(high_base + pair_byte.fields.lo_delta);
			out_bits.fields.sign = pair_byte.fields.lo_sign;
		} else {
			out_bits.fields.pair = (uint16_t)(high_base + pair_byte.fields.hi_delta);
			out_bits.fields.sign = pair_byte.fields.hi_sign;
		}
		out_bf16[i] = out_bits.raw;
	}
	for ( e = 0u; e < escape_count; ++e ) {
		uint32_t idx = rd_word(s->eidx + (e * 4u));
		uint16_t val = rd_half(s->eval + (e * 2u));
		if ( (uint64_t)idx >= element_count )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( e > 0u && idx <= prev_idx )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		prev_idx = idx;
		out_bf16[idx] = val;
	}
	return SPARK_STATUS_OK;
}

uint64_t spark_fc_bytes(uint64_t element_count, uint64_t escape_count)
{
	uint64_t nibble_bytes;
	uint64_t escape_bytes;
	if ( element_count > (uint64_t)SPARK_F8C12_MAX_ELEMENTS || escape_count > element_count )
		return 0u;
	nibble_bytes = (element_count + 1u) / 2u;
	escape_bytes = escape_count * (uint64_t)SPARK_F8C12_ESCAPE_RECORD_BYTES;
	return (uint64_t)SPARK_F8C12_HEADER_BYTES + element_count + nibble_bytes + escape_bytes;
}

uint64_t spark_fc_max_bytes(uint64_t element_count)
{
	return spark_fc_bytes(element_count, element_count);
}

SparkStatus spark_fc_plan(const uint16_t *bf16_values, uint64_t element_count, SparkF8c12Plan *plan)
{
	uint32_t high_base = 0u;
	uint64_t escape_count = 0u;
	if ( plan == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( element_count > (uint64_t)SPARK_F8C12_MAX_ELEMENTS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( element_count > 0u && bf16_values == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pick_window(bf16_values, element_count, &high_base, &escape_count);
	plan->high_base = high_base;
	plan->flags = 0u;
	plan->element_count = element_count;
	plan->escape_count = escape_count;
	plan->encoded_bytes = spark_fc_bytes(element_count, escape_count);
	return SPARK_STATUS_OK;
}

SparkStatus spark_fc_encode(const uint16_t *bf16_values, uint64_t element_count, uint8_t *out_buffer,
	uint64_t out_capacity, uint64_t *out_written_bytes)
{
	SparkF8c12Plan plan;
	SparkStatus status;
	uint64_t nibble_bytes;
	uint8_t *low_dst;
	uint8_t *nibble_dst;
	uint8_t *esc_idx_dst;
	uint8_t *esc_val_dst;
	uint64_t esc_written;
	if ( out_buffer == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = spark_fc_plan(bf16_values, element_count, &plan);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( out_capacity < plan.encoded_bytes )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	wr_word(out_buffer + 0u, SPARK_F8C12_MAGIC);
	wr_word(out_buffer + 4u, SPARK_F8C12_VERSION);
	wr_word(out_buffer + 8u, plan.high_base);
	wr_word(out_buffer + 12u, plan.flags);
	wr_qword(out_buffer + 16u, plan.element_count);
	wr_qword(out_buffer + 24u, plan.escape_count);
	nibble_bytes = (element_count + 1u) / 2u;
	low_dst = out_buffer + SPARK_F8C12_HEADER_BYTES;
	nibble_dst = low_dst + element_count;
	esc_idx_dst = nibble_dst + nibble_bytes;
	esc_val_dst = esc_idx_dst + (plan.escape_count * 4u);
	{
		const FcEncDst dst = {low_dst, nibble_dst, esc_idx_dst, esc_val_dst, plan.high_base};
		esc_written = enc_slice(bf16_values, element_count, &dst);
	}
	if ( esc_written != plan.escape_count )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( out_written_bytes != 0 )
		*out_written_bytes = plan.encoded_bytes;
	return SPARK_STATUS_OK;
}

SparkStatus spark_fc_inspect(const uint8_t *encoded, uint64_t encoded_bytes, SparkF8c12Plan *plan)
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
	magic = rd_word(encoded + 0u);
	version = rd_word(encoded + 4u);
	high_base = rd_word(encoded + 8u);
	flags = rd_word(encoded + 12u);
	element_count = rd_qword(encoded + 16u);
	escape_count = rd_qword(encoded + 24u);
	if ( magic != SPARK_F8C12_MAGIC )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( version != SPARK_F8C12_VERSION )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( flags != 0u || high_base > SPARK_F8C12_MAX_HIGH_BASE )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	expected_bytes = spark_fc_bytes(element_count, escape_count);
	if ( expected_bytes == 0u || encoded_bytes != expected_bytes )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	plan->high_base = high_base;
	plan->flags = flags;
	plan->element_count = element_count;
	plan->escape_count = escape_count;
	plan->encoded_bytes = expected_bytes;
	return SPARK_STATUS_OK;
}

SparkStatus spark_fc_decode(const uint8_t *encoded, uint64_t encoded_bytes, uint16_t *out_bf16,
	uint64_t out_element_capacity, uint64_t *out_element_count)
{
	SparkF8c12Plan plan;
	SparkStatus status;
	uint64_t nibble_bytes;
	const uint8_t *low_src;
	const uint8_t *nibble_src;
	const uint8_t *esc_idx_src;
	const uint8_t *esc_val_src;
	status = spark_fc_inspect(encoded, encoded_bytes, &plan);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( out_element_capacity < plan.element_count )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( plan.element_count > 0u && out_bf16 == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	nibble_bytes = (plan.element_count + 1u) / 2u;
	low_src = encoded + SPARK_F8C12_HEADER_BYTES;
	nibble_src = low_src + plan.element_count;
	esc_idx_src = nibble_src + nibble_bytes;
	esc_val_src = esc_idx_src + (plan.escape_count * 4u);
	{
		const FcDecSrc src = {low_src, nibble_src, esc_idx_src, esc_val_src,
			plan.element_count, plan.escape_count, plan.high_base};
		status = dec_slice(&src, out_bf16);
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( out_element_count != 0 )
		*out_element_count = plan.element_count;
	return SPARK_STATUS_OK;
}

uint64_t spark_fc_sbytes(uint32_t row_count, uint32_t row_elements, uint32_t total_escapes)
{
	uint64_t total_elements = (uint64_t)row_count * (uint64_t)row_elements;
	uint64_t row_nibble_bytes = ((uint64_t)row_elements + 1u) / 2u;
	uint64_t desc_bytes = (uint64_t)row_count * (uint64_t)SPARK_F8C12_ROW_DESC_BYTES;
	uint64_t nibble_bytes = (uint64_t)row_count * row_nibble_bytes;
	uint64_t escape_bytes = (uint64_t)total_escapes * (uint64_t)SPARK_F8C12_ESCAPE_RECORD_BYTES;
	if ( (uint64_t)total_escapes > total_elements )
		return 0u;
	if ( total_elements > UINT64_MAX - (uint64_t)SPARK_F8C12_STRIPED_HEADER_BYTES -
		desc_bytes - nibble_bytes - escape_bytes )
		return 0u;
	return (uint64_t)SPARK_F8C12_STRIPED_HEADER_BYTES + desc_bytes + total_elements + nibble_bytes + escape_bytes;
}

SparkStatus spark_fc_splan(const uint16_t *bf16_rows, uint32_t row_count, uint32_t row_elements,
	SparkF8c12StripedPlan *plan)
{
	uint64_t total_escapes = 0u;
	uint32_t r;
	if ( plan == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( row_count > 0u && row_elements > 0u && bf16_rows == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( r = 0u; r < row_count; ++r ) {
		uint32_t hb = 0u;
		uint64_t row_esc = 0u;
		const uint16_t *row_ptr = row_elements > 0u ? (bf16_rows + ((uint64_t)r * (uint64_t)row_elements)) : 0;
		pick_window(row_ptr, row_elements, &hb, &row_esc);
		total_escapes += row_esc;
		if ( total_escapes > UINT32_MAX )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	plan->row_count = row_count;
	plan->row_elements = row_elements;
	plan->row_nibble_bytes = (uint32_t)(((uint64_t)row_elements + 1u) / 2u);
	plan->total_escapes = (uint32_t)total_escapes;
	plan->flags = 0u;
	plan->reserved = 0u;
	plan->encoded_bytes = spark_fc_sbytes(row_count, row_elements, (uint32_t)total_escapes);
	if ( plan->encoded_bytes == 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static void put_shdr(uint8_t *dst, const SparkF8c12StripedPlan *plan)
{
	wr_word(dst + 0u, SPARK_F8C12_STRIPED_MAGIC);
	wr_word(dst + 4u, SPARK_F8C12_VERSION);
	wr_word(dst + 8u, plan->row_count);
	wr_word(dst + 12u, plan->row_elements);
	wr_word(dst + 16u, plan->row_nibble_bytes);
	wr_word(dst + 20u, plan->total_escapes);
	wr_word(dst + 24u, plan->flags);
	wr_word(dst + 28u, plan->reserved);
}

SparkStatus spark_fc_sencode(const uint16_t *bf16_rows, uint32_t row_count, uint32_t row_elements,
	const SparkFcOut *out)
{
	SparkF8c12StripedPlan plan;
	SparkStatus status;
	uint8_t *desc_dst, *low_base, *nibble_base, *esc_idx_base, *esc_val_base;
	uint32_t esc_cursor = 0u, r;
	if ( out == 0 || out->buf == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = spark_fc_splan(bf16_rows, row_count, row_elements, &plan);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( out->cap < plan.encoded_bytes )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	put_shdr(out->buf, &plan);
	desc_dst = out->buf + SPARK_F8C12_STRIPED_HEADER_BYTES;
	low_base = desc_dst + ((uint64_t)plan.row_count * (uint64_t)SPARK_F8C12_ROW_DESC_BYTES);
	nibble_base = low_base + ((uint64_t)plan.row_count * (uint64_t)plan.row_elements);
	esc_idx_base = nibble_base + ((uint64_t)plan.row_count * (uint64_t)plan.row_nibble_bytes);
	esc_val_base = esc_idx_base + ((uint64_t)plan.total_escapes * 4u);
	for ( r = 0u; r < row_count; ++r ) {
		uint32_t hb = 0u;
		uint64_t row_esc = 0u, written_esc;
		const uint16_t *rp = row_elements > 0u ? (bf16_rows + ((uint64_t)r * (uint64_t)row_elements)) : 0;
		uint8_t *rd = desc_dst + ((uint64_t)r * (uint64_t)SPARK_F8C12_ROW_DESC_BYTES);
		pick_window(rp, row_elements, &hb, &row_esc);
		wr_word(rd + 0u, hb);
		wr_word(rd + 4u, esc_cursor);
		wr_word(rd + 8u, (uint32_t)row_esc);
		wr_word(rd + 12u, 0u);
		const FcEncDst dst = {
			low_base + ((uint64_t)r * (uint64_t)row_elements),
			nibble_base + ((uint64_t)r * (uint64_t)plan.row_nibble_bytes),
			esc_idx_base + ((uint64_t)esc_cursor * 4u),
			esc_val_base + ((uint64_t)esc_cursor * 2u), hb
		};
		written_esc = enc_slice(rp, row_elements, &dst);
		if ( written_esc != row_esc )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		esc_cursor += (uint32_t)written_esc;
	}
	if ( esc_cursor != plan.total_escapes )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( out->written != 0 )
		*out->written = plan.encoded_bytes;
	return SPARK_STATUS_OK;
}

SparkStatus spark_fc_sinspect(const uint8_t *encoded, uint64_t encoded_bytes, SparkF8c12StripedPlan *plan)
{
	uint32_t magic;
	uint32_t version;
	uint32_t row_count;
	uint32_t row_elements;
	uint32_t row_nibble_bytes;
	uint32_t total_escapes;
	uint32_t flags;
	uint32_t reserved;
	uint64_t expected_bytes;
	if ( encoded == 0 || plan == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( encoded_bytes < SPARK_F8C12_STRIPED_HEADER_BYTES )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	magic = rd_word(encoded + 0u);
	version = rd_word(encoded + 4u);
	row_count = rd_word(encoded + 8u);
	row_elements = rd_word(encoded + 12u);
	row_nibble_bytes = rd_word(encoded + 16u);
	total_escapes = rd_word(encoded + 20u);
	flags = rd_word(encoded + 24u);
	reserved = rd_word(encoded + 28u);
	if ( magic != SPARK_F8C12_STRIPED_MAGIC )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( version != SPARK_F8C12_VERSION )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( flags != 0u || reserved != 0u || row_nibble_bytes != (uint32_t)(((uint64_t)row_elements + 1u) / 2u) )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	expected_bytes = spark_fc_sbytes(row_count, row_elements, total_escapes);
	if ( expected_bytes == 0u || encoded_bytes != expected_bytes )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	plan->row_count = row_count;
	plan->row_elements = row_elements;
	plan->row_nibble_bytes = row_nibble_bytes;
	plan->total_escapes = total_escapes;
	plan->flags = flags;
	plan->reserved = reserved;
	plan->encoded_bytes = expected_bytes;
	return SPARK_STATUS_OK;
}

SparkStatus spark_fc_srow(const uint8_t *encoded, uint64_t encoded_bytes, uint32_t row_index,
	uint16_t *out_row, uint32_t out_element_capacity)
{
	SparkF8c12StripedPlan plan;
	SparkStatus status;
	const uint8_t *desc_src;
	const uint8_t *row_desc;
	const uint8_t *low_base;
	const uint8_t *nibble_base;
	const uint8_t *esc_idx_base;
	const uint8_t *esc_val_base;
	uint32_t hb;
	uint32_t esc_off;
	uint32_t esc_cnt;
	uint32_t desc_res;
	status = spark_fc_sinspect(encoded, encoded_bytes, &plan);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( row_index >= plan.row_count )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( out_element_capacity < plan.row_elements )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( plan.row_elements > 0u && out_row == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	desc_src = encoded + SPARK_F8C12_STRIPED_HEADER_BYTES;
	row_desc = desc_src + ((uint64_t)row_index * (uint64_t)SPARK_F8C12_ROW_DESC_BYTES);
	hb = rd_word(row_desc + 0u);
	esc_off = rd_word(row_desc + 4u);
	esc_cnt = rd_word(row_desc + 8u);
	desc_res = rd_word(row_desc + 12u);
	if ( hb > SPARK_F8C12_MAX_HIGH_BASE || desc_res != 0u || esc_cnt > plan.row_elements ||
		(uint64_t)esc_off + (uint64_t)esc_cnt > (uint64_t)plan.total_escapes )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	low_base = desc_src + ((uint64_t)plan.row_count * (uint64_t)SPARK_F8C12_ROW_DESC_BYTES);
	nibble_base = low_base + ((uint64_t)plan.row_count * (uint64_t)plan.row_elements);
	esc_idx_base = nibble_base + ((uint64_t)plan.row_count * (uint64_t)plan.row_nibble_bytes);
	esc_val_base = esc_idx_base + ((uint64_t)plan.total_escapes * 4u);
	{
		const FcDecSrc src = {
			low_base + ((uint64_t)row_index * (uint64_t)plan.row_elements),
			nibble_base + ((uint64_t)row_index * (uint64_t)plan.row_nibble_bytes),
			esc_idx_base + ((uint64_t)esc_off * 4u),
			esc_val_base + ((uint64_t)esc_off * 2u),
			plan.row_elements, esc_cnt, hb
		};
		return dec_slice(&src, out_row);
	}
}

SparkStatus spark_fc_sall(const uint8_t *encoded, uint64_t encoded_bytes, uint16_t *out_rows,
	uint64_t out_element_capacity, uint64_t *out_element_count)
{
	SparkF8c12StripedPlan plan;
	SparkStatus status;
	uint64_t total_elements;
	uint32_t r;
	status = spark_fc_sinspect(encoded, encoded_bytes, &plan);
	if ( status != SPARK_STATUS_OK )
		return status;
	total_elements = (uint64_t)plan.row_count * (uint64_t)plan.row_elements;
	if ( out_element_capacity < total_elements )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( total_elements > 0u && out_rows == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( r = 0u; r < plan.row_count; ++r ) {
		uint16_t *row_out = plan.row_elements > 0u ? (out_rows + ((uint64_t)r * (uint64_t)plan.row_elements)) : 0;
		status = spark_fc_srow(encoded, encoded_bytes, r, row_out, plan.row_elements);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	if ( out_element_count != 0 )
		*out_element_count = total_elements;
	return SPARK_STATUS_OK;
}
