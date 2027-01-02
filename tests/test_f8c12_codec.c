#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_f8c12_codec.h"
#include "sparkpipe/spark_weight_codec.h"

static uint32_t SparkTestRngNext(uint64_t *state)
{
	uint64_t x = *state;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*state = x;
	return (uint32_t)(x >> 32);
}

static void SparkTestBitfieldLayout(void)
{
	SparkBf16Bits bits;
	SparkF8c12NibblePair pair;
	bits.raw = 0xBF80u;
	assert(bits.fields.sign == 1u);
	assert(bits.fields.pair == 0x3Fu);
	assert(bits.fields.low == 0x80u);
	pair.raw = 0u;
	pair.fields.lo_delta = 5u;
	pair.fields.lo_sign = 1u;
	pair.fields.hi_delta = 3u;
	pair.fields.hi_sign = 0u;
	assert(pair.raw == 0x3Du);
}

static void SparkTestRoundTrip(const uint16_t *input, uint64_t count, SparkF8c12Plan *out_plan)
{
	SparkF8c12Plan plan;
	SparkF8c12Plan inspected;
	uint64_t written = 0u;
	uint64_t decoded_count = 0u;
	uint8_t *encoded;
	uint16_t *decoded;
	assert(SparkF8c12PlanEncode(input, count, &plan) == SPARK_STATUS_OK);
	assert(plan.element_count == count);
	assert(plan.high_base <= SPARK_F8C12_MAX_HIGH_BASE);
	assert(plan.encoded_bytes == SparkF8c12EncodedBytes(count, plan.escape_count));
	assert(plan.encoded_bytes <= SparkF8c12MaxEncodedBytes(count));
	encoded = (uint8_t *)malloc((size_t)plan.encoded_bytes);
	assert(encoded != 0);
	assert(SparkF8c12Encode(input, count, encoded, plan.encoded_bytes, &written) == SPARK_STATUS_OK);
	assert(written == plan.encoded_bytes);
	assert(SparkF8c12Inspect(encoded, written, &inspected) == SPARK_STATUS_OK);
	assert(inspected.high_base == plan.high_base);
	assert(inspected.element_count == plan.element_count);
	assert(inspected.escape_count == plan.escape_count);
	assert(inspected.encoded_bytes == plan.encoded_bytes);
	decoded = count > 0u ? (uint16_t *)malloc((size_t)(count * sizeof(uint16_t))) : 0;
	if ( count > 0u )
		assert(decoded != 0);
	assert(SparkF8c12Decode(encoded, written, decoded, count, &decoded_count) == SPARK_STATUS_OK);
	assert(decoded_count == count);
	if ( count > 0u )
		assert(memcmp(input, decoded, (size_t)(count * sizeof(uint16_t))) == 0);
	if ( out_plan != 0 )
		*out_plan = plan;
	free(decoded);
	free(encoded);
}

static void SparkTestEmptyAndOddCounts(void)
{
	uint16_t single[1] = {0x3F80u};
	uint16_t triple[3] = {0x0000u, 0x8000u, 0x7FC0u};
	SparkF8c12Plan plan;
	SparkTestRoundTrip(0, 0u, &plan);
	assert(plan.encoded_bytes == SPARK_F8C12_HEADER_BYTES);
	assert(plan.escape_count == 0u);
	SparkTestRoundTrip(single, 1u, &plan);
	assert(plan.escape_count == 0u);
	assert(plan.encoded_bytes == SPARK_F8C12_HEADER_BYTES + 2u);
	SparkTestRoundTrip(triple, 3u, &plan);
}

static void SparkTestExhaustiveAllBf16Patterns(void)
{
	uint16_t *all = (uint16_t *)malloc(65536u * sizeof(uint16_t));
	uint32_t i;
	SparkF8c12Plan plan;
	assert(all != 0);
	for ( i = 0u; i < 65536u; ++i )
		all[i] = (uint16_t)i;
	SparkTestRoundTrip(all, 65536u, &plan);
	assert(plan.escape_count == 65536u - 4096u);
	free(all);
}

static void SparkTestRealisticWeightDistribution(void)
{
	const uint64_t count = 65536u;
	uint16_t *weights = (uint16_t *)malloc((size_t)(count * sizeof(uint16_t)));
	uint64_t rng = 0x5A17C0DEC12ULL;
	uint64_t i;
	SparkF8c12Plan plan;
	double bpw;
	assert(weights != 0);
	for ( i = 0u; i < count; ++i ) {
		SparkBf16Bits bits;
		uint32_t r = SparkTestRngNext(&rng);
		bits.raw = 0u;
		bits.fields.sign = (uint16_t)(r & 1u);
		bits.fields.low = (uint16_t)((r / 2u) % 256u);
		if ( (r % 5000u) == 0u )
			bits.fields.pair = (uint16_t)((r / 512u) % 128u);
		else
			bits.fields.pair = (uint16_t)(56u + ((r / 512u) % 8u));
		weights[i] = bits.raw;
	}
	SparkTestRoundTrip(weights, count, &plan);
	assert(plan.high_base == 56u);
	bpw = ((double)plan.encoded_bytes * 8.0) / (double)count;
	assert(bpw < 12.10);
	assert(plan.encoded_bytes < count * 2u);
	free(weights);
}

static void SparkTestStripedEmbeddingsAndKvPages(void)
{
	const uint32_t rows = 32u;
	const uint32_t cols = 1025u;
	const uint64_t total = (uint64_t)rows * (uint64_t)cols;
	uint16_t *pages = (uint16_t *)malloc((size_t)(total * sizeof(uint16_t)));
	uint16_t *decoded_all = (uint16_t *)malloc((size_t)(total * sizeof(uint16_t)));
	uint16_t *decoded_row = (uint16_t *)malloc((size_t)(cols * sizeof(uint16_t)));
	uint8_t *encoded;
	uint64_t rng = 0x99F8C12CAFEULL;
	uint64_t written = 0u;
	uint64_t decoded_total = 0u;
	SparkF8c12StripedPlan plan;
	SparkF8c12StripedPlan inspected;
	uint32_t r;
	uint32_t c;
	double bpw;
	assert(pages != 0 && decoded_all != 0 && decoded_row != 0);
	assert(SparkWeightCodecIsKnown(SPARK_WEIGHT_CODEC_F8C12) != 0u);
	for ( r = 0u; r < rows; ++r ) {
		uint32_t page_base = 40u + (r % 24u);
		for ( c = 0u; c < cols; ++c ) {
			SparkBf16Bits bits;
			uint32_t v = SparkTestRngNext(&rng);
			bits.raw = 0u;
			bits.fields.sign = (uint16_t)(v & 1u);
			bits.fields.low = (uint16_t)((v / 2u) % 256u);
			if ( (v % 4000u) == 0u )
				bits.fields.pair = (uint16_t)((v / 512u) % 128u);
			else
				bits.fields.pair = (uint16_t)(page_base + ((v / 512u) % 8u));
			pages[(uint64_t)r * cols + c] = bits.raw;
		}
	}
	assert(SparkF8c12StripedPlanEncode(pages, rows, cols, &plan) == SPARK_STATUS_OK);
	assert(plan.row_count == rows && plan.row_elements == cols);
	bpw = ((double)plan.encoded_bytes * 8.0) / (double)total;
	assert(bpw < 12.25);
	encoded = (uint8_t *)malloc((size_t)plan.encoded_bytes);
	assert(encoded != 0);
	assert(SparkF8c12StripedEncode(pages, rows, cols, encoded, plan.encoded_bytes, &written) == SPARK_STATUS_OK);
	assert(written == plan.encoded_bytes);
	assert(SparkF8c12StripedInspect(encoded, written, &inspected) == SPARK_STATUS_OK);
	assert(inspected.total_escapes == plan.total_escapes);
	assert(SparkF8c12StripedDecodeRow(encoded, written, 17u, decoded_row, cols) == SPARK_STATUS_OK);
	assert(memcmp(decoded_row, pages + (17u * cols), (size_t)cols * sizeof(uint16_t)) == 0);
	assert(SparkF8c12StripedDecodeAll(encoded, written, decoded_all, total, &decoded_total) == SPARK_STATUS_OK);
	assert(decoded_total == total);
	assert(memcmp(decoded_all, pages, (size_t)(total * sizeof(uint16_t))) == 0);
	assert(SparkF8c12StripedDecodeRow(encoded, written, rows, decoded_row, cols) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkF8c12StripedDecodeRow(encoded, written, 0u, decoded_row, cols - 1u) == SPARK_STATUS_CAPACITY_EXCEEDED);
	free(encoded);
	free(decoded_row);
	free(decoded_all);
	free(pages);
}

static void SparkTestErrorHandling(void)
{
	uint16_t sample[5] = {0x3F80u, 0xBF80u, 0x0000u, 0x7F80u, 0x3F00u};
	uint8_t buf[256];
	uint16_t out[5];
	uint64_t written = 0u;
	uint64_t decoded = 0u;
	SparkF8c12Plan plan;
	SparkF8c12NibblePair tail;
	assert(SparkF8c12PlanEncode(sample, 5u, 0) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkF8c12PlanEncode(0, 5u, &plan) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkF8c12Encode(sample, 5u, 0, sizeof(buf), &written) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkF8c12Encode(sample, 5u, buf, 16u, &written) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(SparkF8c12Encode(sample, 5u, buf, sizeof(buf), &written) == SPARK_STATUS_OK);
	assert(SparkF8c12Decode(buf, written, out, 4u, &decoded) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(SparkF8c12Decode(buf, written - 1u, out, 5u, &decoded) == SPARK_STATUS_PARSE_ERROR);
	assert(SparkF8c12Inspect(buf, 8u, &plan) == SPARK_STATUS_PARSE_ERROR);
	buf[0] ^= 0xFFu;
	assert(SparkF8c12Inspect(buf, written, &plan) == SPARK_STATUS_PARSE_ERROR);
	buf[0] ^= 0xFFu;
	buf[4] = 2u;
	assert(SparkF8c12Inspect(buf, written, &plan) == SPARK_STATUS_ABI_MISMATCH);
	buf[4] = SPARK_F8C12_VERSION;
	buf[8] = 121u;
	assert(SparkF8c12Inspect(buf, written, &plan) == SPARK_STATUS_PARSE_ERROR);
	assert(SparkF8c12Encode(sample, 5u, buf, sizeof(buf), &written) == SPARK_STATUS_OK);
	tail.raw = buf[SPARK_F8C12_HEADER_BYTES + 5u + 2u];
	tail.fields.hi_delta = 1u;
	buf[SPARK_F8C12_HEADER_BYTES + 5u + 2u] = tail.raw;
	assert(SparkF8c12Decode(buf, written, out, 5u, &decoded) == SPARK_STATUS_PARSE_ERROR);
}


static uint32_t SparkTestLcgNext(uint32_t *state)
{
	*state = (*state) * 1664525u + 1013904223u;
	return *state;
}

static float SparkTestBf16ToF32(uint16_t h)
{
	union {
		uint32_t u;
		float f;
	} v;
	v.u = ((uint32_t)h) << 16;
	return v.f;
}

static uint16_t SparkTestF32ToBf16(float x)
{
	union {
		uint32_t u;
		float f;
	} v;
	v.f = x;
	if ((v.u & 0x7FFFFFFFu) > 0x7F800000u)
		return (uint16_t)(((v.u >> 16) | 0x0040u) & 0xFFFFu);
	return (uint16_t)(((v.u + 0x7FFFu + ((v.u >> 16) & 1u)) >> 16) & 0xFFFFu);
}

static void SparkTestFlatRoundtrip4099(void)
{
	enum { kCount = 4099 };
	uint32_t rng = 20261227u;
	uint16_t raw[kCount];
	uint16_t out[kCount];
	SparkF8c12Plan plan;
	uint8_t *enc;
	uint64_t written = 0u, decoded = 0u;
	for (uint32_t i = 0u; i < kCount; i++) {
		if (i % 400u == 0u) {
			raw[i] = (uint16_t)(SparkTestLcgNext(&rng) >> 16);
		} else {
			uint32_t s = (SparkTestLcgNext(&rng) >> 31) & 1u;
			uint32_t pair = 56u + ((SparkTestLcgNext(&rng) >> 16) & 7u);
			uint32_t low = (SparkTestLcgNext(&rng) >> 16) & 255u;
			raw[i] = (uint16_t)((s << 15) | (pair << 8) | low);
		}
	}
	assert(SparkF8c12PlanEncode(raw, kCount, &plan) == SPARK_STATUS_OK);
	enc = (uint8_t *)malloc((size_t)plan.encoded_bytes);
	assert(enc != 0);
	assert(SparkF8c12Encode(raw, kCount, enc, plan.encoded_bytes, &written) == SPARK_STATUS_OK);
	assert(written == plan.encoded_bytes);
	assert(SparkF8c12Decode(enc, written, out, kCount, &decoded) == SPARK_STATUS_OK);
	assert(decoded == kCount);
	assert(memcmp(raw, out, sizeof(raw)) == 0);
	free(enc);
}

static void SparkTestStripedGatherRows(void)
{
	enum { kRows = 16, kCols = 257, kPicks = 5 };
	static const uint32_t kPickIdx[kPicks] = {13u, 0u, 7u, 15u, 2u};
	uint32_t rng = 20261228u;
	uint16_t mat[kRows * kCols];
	uint16_t row_out[kCols];
	SparkF8c12StripedPlan splan;
	uint8_t *senc;
	uint64_t swritten = 0u;
	for (uint32_t r = 0u; r < kRows; r++) {
		uint32_t base = 50u + (r % 16u);
		for (uint32_t c = 0u; c < kCols; c++) {
			if ((r * kCols + c) % 300u == 0u) {
				mat[r * kCols + c] = (uint16_t)(SparkTestLcgNext(&rng) >> 16);
			} else {
				uint32_t s = (SparkTestLcgNext(&rng) >> 31) & 1u;
				uint32_t pair = base + ((SparkTestLcgNext(&rng) >> 16) & 7u);
				uint32_t low = (SparkTestLcgNext(&rng) >> 16) & 255u;
				mat[r * kCols + c] = (uint16_t)((s << 15) | (pair << 8) | low);
			}
		}
	}
	assert(SparkF8c12StripedPlanEncode(mat, kRows, kCols, &splan) == SPARK_STATUS_OK);
	senc = (uint8_t *)malloc((size_t)splan.encoded_bytes);
	assert(senc != 0);
	assert(SparkF8c12StripedEncode(mat, kRows, kCols, senc, splan.encoded_bytes, &swritten) == SPARK_STATUS_OK);
	assert(swritten == splan.encoded_bytes);
	for (uint32_t p_i = 0u; p_i < kPicks; p_i++) {
		uint32_t r = kPickIdx[p_i];
		assert(SparkF8c12StripedDecodeRow(senc, swritten, r, row_out, kCols) == SPARK_STATUS_OK);
		assert(memcmp(row_out, &mat[r * kCols], kCols * sizeof(uint16_t)) == 0);
	}
	free(senc);
}

static void SparkTestStripedGemvB1(void)
{
	enum { kRows = 12, kCols = 128 };
	uint32_t rng = 20261229u;
	uint16_t w_mat[kRows * kCols];
	uint16_t x_vec[kCols];
	uint16_t row_dec[kCols];
	SparkF8c12StripedPlan gplan;
	uint8_t *genc;
	uint64_t written = 0u;
	for (uint32_t r = 0u; r < kRows; r++) {
		for (uint32_t c = 0u; c < kCols; c++) {
			float v = ((float)(int32_t)((SparkTestLcgNext(&rng) >> 16) % 2001u) - 1000.0f) * 0.0001f;
			if ((r * kCols + c) % 250u == 0u)
				v = (r & 1u) ? -4.0f : 4.0f;
			w_mat[r * kCols + c] = SparkTestF32ToBf16(v);
		}
	}
	for (uint32_t c = 0u; c < kCols; c++) {
		float v = ((float)(int32_t)((SparkTestLcgNext(&rng) >> 16) % 2001u) - 1000.0f) * 0.001f;
		x_vec[c] = SparkTestF32ToBf16(v);
	}
	assert(SparkF8c12StripedPlanEncode(w_mat, kRows, kCols, &gplan) == SPARK_STATUS_OK);
	genc = (uint8_t *)malloc((size_t)gplan.encoded_bytes);
	assert(genc != 0);
	assert(SparkF8c12StripedEncode(w_mat, kRows, kCols, genc, gplan.encoded_bytes, &written) == SPARK_STATUS_OK);
	assert(written == gplan.encoded_bytes);
	for (uint32_t r = 0u; r < kRows; r++) {
		float ref = 0.0f, got = 0.0f;
		assert(SparkF8c12StripedDecodeRow(genc, written, r, row_dec, kCols) == SPARK_STATUS_OK);
		for (uint32_t c = 0u; c < kCols; c++) {
			ref += SparkTestBf16ToF32(w_mat[r * kCols + c]) * SparkTestBf16ToF32(x_vec[c]);
			got += SparkTestBf16ToF32(row_dec[c]) * SparkTestBf16ToF32(x_vec[c]);
		}
		assert(SparkTestF32ToBf16(got) == SparkTestF32ToBf16(ref));
	}
	free(genc);
}

int main(void)
{
	SparkTestBitfieldLayout();
	SparkTestEmptyAndOddCounts();
	SparkTestExhaustiveAllBf16Patterns();
	SparkTestRealisticWeightDistribution();
	SparkTestStripedEmbeddingsAndKvPages();
	SparkTestErrorHandling();
	SparkTestFlatRoundtrip4099();
	SparkTestStripedGatherRows();
	SparkTestStripedGemvB1();
	return 0;
}
