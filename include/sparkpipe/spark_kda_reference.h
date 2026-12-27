#pragma once

#include <stdint.h>

typedef struct SparkKdaHeadReq {
	float *state;
	const float *query;
	const float *key;
	const float *value;
	const float *retention;
	float *output;
	float beta;
	uint32_t key_count;
	uint32_t value_count;
} SparkKdaHeadReq;

static inline void kda_ref_step_value(const SparkKdaHeadReq *r, uint32_t v)
{
	uint32_t k;
	float pred = 0.0f;
	float corr, total = 0.0f;

	for (k = 0u; k < r->key_count; k++) {
		pred += r->state[(uint64_t)k * r->value_count + v] * r->key[k];
	}
	corr = r->beta * (r->value[v] - pred);
	for (k = 0u; k < r->key_count; k++) {
		uint64_t idx = (uint64_t)k * r->value_count + v;
		r->state[idx] += corr * r->key[k];
		total += r->state[idx] * r->query[k];
	}
	r->output[v] = total;
}

static inline void SparkKdaRunHead(const SparkKdaHeadReq *r)
{
	uint32_t k, v;
	for (k = 0u; k < r->key_count; k++) {
		for (v = 0u; v < r->value_count; v++) {
			r->state[(uint64_t)k * r->value_count + v] *= r->retention[k];
		}
	}
	for (v = 0u; v < r->value_count; v++) {
		kda_ref_step_value(r, v);
	}
}

#ifndef __cplusplus
#define SparkKdaReferenceHead(st, q, k, v, ret, beta, kc, vc, out) \
	SparkKdaRunHead(&(const SparkKdaHeadReq){(st), (q), (k), (v), (ret), (out), (beta), (kc), (vc)})
#endif
