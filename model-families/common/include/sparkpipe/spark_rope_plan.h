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

typedef struct SparkRopeRampSpec {
    uint32_t rope;
    float theta;
    float factor;
    float beta_fast;
    float beta_slow;
    uint32_t original_positions;
} SparkRopeRampSpec;

static inline uint32_t spark_rope_pos_finite(float x, float min_exclusive)
{
    return (isfinite(x) != 0 && x > min_exclusive) ? 1u : 0u;
}

static inline uint32_t spark_rope_domain_valid(const SparkRopePlanDomain *d)
{
    if (d == 0 || d->rotary_dimension < 2u) {
        return 0u;
    }
    if (spark_rope_pos_finite(d->theta, 1.0f) == 0u ||
        spark_rope_pos_finite(d->yarn_factor, 1.0f) == 0u) {
        return 0u;
    }
    if (spark_rope_pos_finite(d->original_positions, 0.0f) == 0u) {
        return 0u;
    }
    return (spark_rope_pos_finite(d->beta_fast, 0.0f) != 0u &&
        spark_rope_pos_finite(d->beta_slow, 0.0f) != 0u) ? 1u : 0u;
}

static inline void SparkRopeBuildYarnFreq(const SparkRopePlanDomain *d, float *inv)
{
    if (inv == 0 || spark_rope_domain_valid(d) == 0u) {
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

#define SparkRopePlanBuildYarnInvFrequency SparkRopeBuildYarnFreq

static inline double spark_rope_clamp_d(double val, double hi)
{
    if (val <= 0.0) {
        return 0.0;
    }
    return val < hi ? val : hi;
}

static inline float spark_rope_clamp01_f(float val)
{
    if (val <= 0.0f) {
        return 0.0f;
    }
    return val < 1.0f ? val : 1.0f;
}

static inline uint32_t spark_rope_ramp_args_ok(const SparkRopeRampSpec *s)
{
    if (s->original_positions == 0u || s->rope < 2u ||
        spark_rope_pos_finite(s->theta, 1.0f) == 0u) {
        return 0u;
    }
    if (spark_rope_pos_finite(s->factor, 0.0f) == 0u) {
        return 0u;
    }
    return (spark_rope_pos_finite(s->beta_fast, 0.0f) != 0u &&
        spark_rope_pos_finite(s->beta_slow, 0.0f) != 0u) ? 1u : 0u;
}

static inline void SparkRopeBuildYarnRamp(float *table, SparkRopeRampSpec s)
{
    if (table == 0) {
        return;
    }
    if (spark_rope_ramp_args_ok(&s) == 0u) {
        for (uint32_t i = 0u; i < s.rope / 2u; ++i) {
            table[i] = 0.0f;
        }
        return;
    }
    const double pi2 = 2.0 * 3.14159265358979323846;
    const double denom = 2.0 * log((double)s.theta);
    double lo = floor((double)s.rope *
        log((double)s.original_positions / ((double)s.beta_fast * pi2)) / denom);
    double hi = ceil((double)s.rope *
        log((double)s.original_positions / ((double)s.beta_slow * pi2)) / denom);
    lo = spark_rope_clamp_d(lo, (double)(s.rope - 1u));
    hi = spark_rope_clamp_d(hi, (double)(s.rope - 1u));
    if (hi <= lo) {
        hi = lo + 0.001;
    }
    for (uint32_t i = 0u; i < s.rope / 2u; ++i) {
        const float freq = powf(s.theta, (float)(2u * i) / (float)s.rope);
        const float ext = 1.0f / freq;
        const float interp = 1.0f / (s.factor * freq);
        const float r = spark_rope_clamp01_f(((float)i - (float)lo) / ((float)hi - (float)lo));
        const float ef = 1.0f - r;
        table[i] = interp * (1.0f - ef) + ext * ef;
    }
}

#ifdef __cplusplus
#define SPARK_ROPE_RAMP_INIT(r, t, f, bf, bs, op) \
    (SparkRopeRampSpec{(r), (t), (f), (bf), (bs), (op)})
#else
#define SPARK_ROPE_RAMP_INIT(r, t, f, bf, bs, op) \
    ((SparkRopeRampSpec){(r), (t), (f), (bf), (bs), (op)})
#endif

#define SparkRopeYarnRampTable(tbl, r, t, f, bf, bs, op) \
    SparkRopeBuildYarnRamp((tbl), SPARK_ROPE_RAMP_INIT((r), (t), (f), (bf), (bs), (op)))

static inline uint32_t SparkRopeYarnTableValid(
    const SparkRopePlanDomain *d,
    const float *inv)
{
    if (d == 0 || inv == 0 || d->rotary_dimension < 2u) {
        return 0u;
    }
    if (spark_rope_pos_finite(d->theta, 1.0f) == 0u || inv[0] != 1.0f) {
        return 0u;
    }
    for (uint32_t i = 1u; i < d->rotary_dimension / 2u; ++i) {
        if (!isfinite(inv[i]) || inv[i] <= 0.0f || inv[i] >= inv[i - 1u]) {
            return 0u;
        }
    }
    return 1u;
}

#define SparkRopePlanYarnTableIsValid SparkRopeYarnTableValid
