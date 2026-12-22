#pragma once
#include <math.h>
#include <stdint.h>

#define SPARK_ROPE_TABLE_ELEMENTS(rotary_dimension) ((rotary_dimension) / 2u)

typedef struct SparkRopePlanDomain {
    float theta;
    float yarn_factor;
    float original_positions;
    float beta_fast;
    float beta_slow;
    float attention_factor;
    uint32_t rotary_dimension;
} SparkRopePlanDomain;

typedef struct SparkRopePlan {
    SparkRopePlanDomain full;
    SparkRopePlanDomain sliding;
} SparkRopePlan;

static inline void SparkRopePlanBuildYarnInvFrequency(const SparkRopePlanDomain *d, float *inv)
{
    if (d == 0 || inv == 0 || d->rotary_dimension < 2u || !isfinite(d->theta) ||
        d->theta <= 1.0f || !isfinite(d->yarn_factor) || d->yarn_factor <= 1.0f ||
        !isfinite(d->original_positions) || d->original_positions <= 0.0f ||
        !isfinite(d->beta_fast) || d->beta_fast <= 0.0f ||
        !isfinite(d->beta_slow) || d->beta_slow <= 0.0f) {
        return;
    }
    const float denom = 2.0f * logf(d->theta);
    const float rdim = (float)d->rotary_dimension;
    const float lo_raw = rdim * logf(d->original_positions /
        (d->beta_fast * 6.283185307179586f)) / denom;
    const float hi_raw = rdim * logf(d->original_positions /
        (d->beta_slow * 6.283185307179586f)) / denom;
    const float lo = floorf(fmaxf(fminf(lo_raw, rdim - 1.0f), 0.0f));
    const float hi = ceilf(fmaxf(fminf(hi_raw, rdim - 1.0f), 0.0f));
    const float span = fmaxf(hi - lo, 1e-6f);
    for (uint32_t i = 0u; i < d->rotary_dimension / 2u; ++i) {
        const float base = powf(d->theta, -2.0f * (float)i / rdim);
        const float b = fminf(fmaxf(((float)i - lo) / span, 0.0f), 1.0f);
        inv[i] = base * (1.0f - b) + (base / d->yarn_factor) * b;
    }
}

static inline void SparkRopeYarnRampTable(
    float *table,
    uint32_t rope,
    float theta,
    float factor,
    float beta_fast,
    float beta_slow,
    uint32_t original_positions)
{
    if (table == 0) {
        return;
    }
    if (rope < 2u || !isfinite(theta) || theta <= 1.0f || !isfinite(factor) ||
        factor <= 0.0f || !isfinite(beta_fast) || beta_fast <= 0.0f ||
        !isfinite(beta_slow) || beta_slow <= 0.0f || original_positions == 0u) {
        for (uint32_t i = 0u; i < rope / 2u; ++i) {
            table[i] = 0.0f;
        }
        return;
    }
    const double pi2 = 2.0 * 3.14159265358979323846;
    const double denom = 2.0 * log((double)theta);
    double lo = floor((double)rope *
        log((double)original_positions / ((double)beta_fast * pi2)) / denom);
    double hi = ceil((double)rope *
        log((double)original_positions / ((double)beta_slow * pi2)) / denom);
    lo = lo > 0.0 ? (lo < (double)(rope - 1u) ? lo : (double)(rope - 1u)) : 0.0;
    hi = hi > 0.0 ? (hi < (double)(rope - 1u) ? hi : (double)(rope - 1u)) : 0.0;
    if (hi <= lo) {
        hi = lo + 0.001;
    }
    for (uint32_t i = 0u; i < rope / 2u; ++i) {
        const float freq = powf(theta, (float)(2u * i) / (float)rope);
        const float ext = 1.0f / freq;
        const float interp = 1.0f / (factor * freq);
        float r = ((float)i - (float)lo) / ((float)hi - (float)lo);
        r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
        const float ef = 1.0f - r;
        table[i] = interp * (1.0f - ef) + ext * ef;
    }
}

static inline uint32_t SparkRopePlanYarnTableIsValid(
    const SparkRopePlanDomain *d,
    const float *inv)
{
    if (d == 0 || inv == 0 || d->rotary_dimension < 2u ||
        !isfinite(d->theta) || d->theta <= 1.0f || inv[0] != 1.0f) {
        return 0u;
    }
    for (uint32_t i = 1u; i < d->rotary_dimension / 2u; ++i) {
        if (!isfinite(inv[i]) || inv[i] <= 0.0f || inv[i] >= inv[i - 1u]) {
            return 0u;
        }
    }
    return 1u;
}
