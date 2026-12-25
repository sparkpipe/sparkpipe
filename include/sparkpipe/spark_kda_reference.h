#pragma once

#include <stdint.h>

typedef struct SparkKdaHeadStep {
	const float *query, *key, *value, *retention;
	float beta;
	uint32_t key_count, value_count;
} SparkKdaHeadStep;

static inline void SparkKdaReferenceHead(
	float *state, const SparkKdaHeadStep *s, float *output)
{
	uint32_t k, v;
	float prediction, correction, total;
	for (k = 0u; k < s->key_count; k++)
		for (v = 0u; v < s->value_count; v++)
			state[(uint64_t)k * s->value_count + v] *= s->retention[k];
	for (v = 0u; v < s->value_count; v++) {
		prediction = 0.0f;
		for (k = 0u; k < s->key_count; k++)
			prediction += state[(uint64_t)k * s->value_count + v] * s->key[k];
		correction = s->beta * (s->value[v] - prediction);
		total = 0.0f;
		for (k = 0u; k < s->key_count; k++) {
			state[(uint64_t)k * s->value_count + v] += correction * s->key[k];
			total += state[(uint64_t)k * s->value_count + v] * s->query[k];
		}
		output[v] = total;
	}
}
