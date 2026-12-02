#pragma once
#include <math.h>
#include <stdint.h>

#define SPARK_ROPE_TABLE_ELEMENTS(rotary_dimension) ((rotary_dimension) / 2u)

typedef struct SparkRopePlanDomain { float theta, yarn_factor, original_positions, beta_fast, beta_slow, attention_factor; uint32_t rotary_dimension; } SparkRopePlanDomain;
typedef struct SparkRopePlan { SparkRopePlanDomain full, sliding; } SparkRopePlan;

static inline void SparkRopePlanBuildYarnInvFrequency(const SparkRopePlanDomain *d, float *inv)
{
	if ( d == 0 || inv == 0 || d->rotary_dimension < 2u || d->yarn_factor <= 1.0f ) return;
	const float denom = 2.0f * logf(d->theta), rdim = (float)d->rotary_dimension;
	const float lo = floorf(fmaxf(fminf(rdim * logf(d->original_positions / (d->beta_fast * 6.283185307179586f)) / denom, rdim - 1.0f), 0.0f));
	const float hi = ceilf(fmaxf(fminf(rdim * logf(d->original_positions / (d->beta_slow * 6.283185307179586f)) / denom, rdim - 1.0f), 0.0f));
	const float span = fmaxf(hi - lo, 1e-6f);
	for ( uint32_t i = 0u; i < d->rotary_dimension / 2u; ++i )
	{
		const float base = powf(d->theta, -2.0f * (float)i / rdim);
		const float b = fminf(fmaxf(((float)i - lo) / span, 0.0f), 1.0f);
		inv[i] = base * (1.0f - b) + (base / d->yarn_factor) * b;
	}
}

static inline void SparkRopeYarnRampTable(float *table, uint32_t rope, float theta, float factor, float beta_fast, float beta_slow, uint32_t original_positions)
{
	const double pi2 = 2.0 * 3.14159265358979323846, denom = 2.0 * log((double)theta);
	double lo = floor((double)rope * log((double)original_positions / ((double)beta_fast * pi2)) / denom);
	double hi = ceil((double)rope * log((double)original_positions / ((double)beta_slow * pi2)) / denom);
	lo = lo > 0.0 ? lo : 0.0;
	hi = hi < (double)(rope - 1u) ? hi : (double)(rope - 1u);
	if ( lo == hi ) hi += 0.001;
	for ( uint32_t i = 0u; i < rope / 2u; ++i )
	{
		const float freq = powf(theta, (float)(2u * i) / (float)rope), ext = 1.0f / freq, interp = 1.0f / (factor * freq);
		float r = ((float)i - (float)lo) / ((float)hi - (float)lo);
		r = r < 0.0f ? 0.0f : r > 1.0f ? 1.0f : r;
		const float ef = 1.0f - r;
		table[i] = interp * (1.0f - ef) + ext * ef;
	}
}

static inline uint32_t SparkRopePlanYarnTableIsValid(const SparkRopePlanDomain *d, const float *inv)
{
	return d != 0 && inv != 0 && d->rotary_dimension >= 2u && inv[0] == 1.0f && inv[d->rotary_dimension / 2u - 1u] < 1.0f ? 1u : 0u;
}
