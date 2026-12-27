#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_f8c12_codec.h"

static uint32_t SparkTestRngNext(uint64_t *state)
{
	uint64_t x = *state;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*state = x;
	return (uint32_t)(x >> 32);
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
		uint32_t r = SparkTestRngNext(&rng);
		uint16_t sign = (uint16_t)((r & 1u) << 15);
		uint16_t low = (uint16_t)((r >> 1) & 0xFFu);
		uint16_t pair;
		if ( (r % 5000u) == 0u )
			pair = (uint16_t)((r >> 9) & 0x7Fu);
		else
			pair = (uint16_t)(56u + ((r >> 9) & 7u));
		weights[i] = (uint16_t)(sign | (uint16_t)(pair << 8) | low);
	}
	SparkTestRoundTrip(weights, count, &plan);
	assert(plan.high_base == 56u);
	bpw = ((double)plan.encoded_bytes * 8.0) / (double)count;
	assert(bpw < 12.10);
	assert(plan.encoded_bytes < count * 2u);
	free(weights);
}

static void SparkTestErrorHandling(void)
{
	uint16_t sample[5] = {0x3F80u, 0xBF80u, 0x0000u, 0x7F80u, 0x3F00u};
	uint8_t buf[256];
	uint16_t out[5];
	uint64_t written = 0u;
	uint64_t decoded = 0u;
	SparkF8c12Plan plan;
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
	buf[8] = (uint8_t)0u;
	assert(SparkF8c12Encode(sample, 5u, buf, sizeof(buf), &written) == SPARK_STATUS_OK);
	buf[SPARK_F8C12_HEADER_BYTES + 5u + 2u] |= 0x10u;
	assert(SparkF8c12Decode(buf, written, out, 5u, &decoded) == SPARK_STATUS_PARSE_ERROR);
}

int main(void)
{
	SparkTestEmptyAndOddCounts();
	SparkTestExhaustiveAllBf16Patterns();
	SparkTestRealisticWeightDistribution();
	SparkTestErrorHandling();
	return 0;
}
