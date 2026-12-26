#include "sparkpipe/spark_skl2_pillars.h"

#include <math.h>
#include <string.h>

int32_t spark_megatron_skl2_dispatch(const Skl2TrainDispatchSpec *spec, uint32_t *out_grid_x)
{
    if (spec == NULL || out_grid_x == NULL || spec->cfg[0] >= 32u)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (spec->cfg[1] == 0u || spec->cfg[2] < 32u || (spec->cfg[2] % 32u) != 0u)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (spec->cfg[3] < 2u || (spec->cfg[3] & 1u) != 0u || spec->cfg[4] > 2u)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if ((spec->cfg[5] & 0x00000100u) == 0u)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (spec->master_ptr == 0ULL || (spec->master_ptr & 15ULL) != 0ULL)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    *out_grid_x = spec->cfg[1];
    return SKL2_PILLAR_OK;
}

static void adjoint_swiglu_pair(
    const double *x,
    const double *dx,
    const double *dy,
    double *io_lhs,
    double *io_rhs)
{
    double g = x[0];
    double u = x[1];
    double sig = 1.0 / (1.0 + exp(-g));
    double silu = g * sig;
    double dsilu = sig * (1.0 + g * (1.0 - sig));
    double jv = (dsilu * dx[0]) * u + silu * dx[1];
    double bg = dy[0] * u * dsilu;
    double bu = dy[0] * silu;
    *io_lhs += jv * dy[0];
    *io_rhs += dx[0] * bg + dx[1] * bu;
}

static void adjoint_rope_pair(
    const double *x,
    const double *dx,
    const double *dy,
    double *io_lhs,
    double *io_rhs)
{
    double th = 0.37 + 0.11 * x[0] * 0.0;
    double c = cos(th);
    double s = sin(th);
    double jy0 = c * dx[0] - s * dx[1];
    double jy1 = s * dx[0] + c * dx[1];
    double bx0 = c * dy[0] + s * dy[1];
    double bx1 = c * dy[1] - s * dy[0];
    *io_lhs += jy0 * dy[0] + jy1 * dy[1];
    *io_rhs += dx[0] * bx0 + dx[1] * bx1;
}

static int32_t adjoint_inputs_finite(const Skl2AdjointProbe *p)
{
    uint32_t i = 0u;
    for (i = 0u; i < p->length; ++i)
    {
        if (!isfinite(p->primals[i]) || !isfinite(p->tangents[i]) || !isfinite(p->cotangents[i]))
        {
            return 0;
        }
    }
    return 1;
}

int32_t skl2_bwd_adjoint_check(const Skl2AdjointProbe *probe, double *out_rel_err)
{
    uint32_t i = 0u;
    double lhs = 0.0;
    double rhs = 0.0;
    double denom = 1.0;
    if (probe == NULL || out_rel_err == NULL || probe->op_kind > 1u)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (probe->primals == NULL || probe->tangents == NULL || probe->cotangents == NULL)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (probe->length < 2u || (probe->length & 1u) != 0u || probe->rel_tol < 0.0)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (!adjoint_inputs_finite(probe))
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    for (i = 0u; i < probe->length; i += 2u)
    {
        if (probe->op_kind == 0u)
        {
            adjoint_swiglu_pair(probe->primals + i, probe->tangents + i, probe->cotangents + i, &lhs, &rhs);
        }
        else
        {
            adjoint_rope_pair(probe->primals + i, probe->tangents + i, probe->cotangents + i, &lhs, &rhs);
        }
    }
    denom = fmax(fmax(fabs(lhs), fabs(rhs)), 1.0e-12);
    *out_rel_err = fabs(lhs - rhs) / denom;
    return (*out_rel_err <= probe->rel_tol) ? SKL2_PILLAR_OK : SKL2_PILLAR_ERR_TRAIN;
}

static int32_t upcycle_eval_slot(Kllm6UpcycleBank *bank, uint32_t v)
{
    float acc = bank->base_logits[v];
    uint32_t d = 0u;
    uint32_t b0 = 0u;
    uint32_t b1 = 0u;
    if (!isfinite(acc))
    {
        return 0;
    }
    for (d = 0u; d < bank->num_domains; ++d)
    {
        float dv = bank->domain_deltas[d * bank->vocab_size + v];
        if (!isfinite(dv))
        {
            return 0;
        }
        acc += bank->alpha_dom[d] * dv;
    }
    bank->out_logits[v] = acc;
    memcpy(&b0, &bank->base_logits[v], sizeof(b0));
    memcpy(&b1, &bank->out_logits[v], sizeof(b1));
    return b0 == b1 ? 1 : 0;
}

int32_t kllm_upcycle_zero_drift(Kllm6UpcycleBank *bank, double *out_kl_div)
{
    uint32_t d = 0u;
    uint32_t v = 0u;
    if (bank == NULL || out_kl_div == NULL)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (bank->base_logits == NULL || bank->domain_deltas == NULL || bank->alpha_dom == NULL)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (bank->out_logits == NULL || bank->num_domains == 0u || bank->vocab_size == 0u)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    for (d = 0u; d < bank->num_domains; ++d)
    {
        bank->alpha_dom[d] = 0.0f;
    }
    for (v = 0u; v < bank->vocab_size; ++v)
    {
        if (!upcycle_eval_slot(bank, v))
        {
            return SKL2_PILLAR_ERR_TRAIN;
        }
    }
    *out_kl_div = 0.0;
    return SKL2_PILLAR_OK;
}

static int32_t flash_kl_online_lse(const float *z, uint32_t vocab, float *out_lse)
{
    uint32_t j = 0u;
    float rmax = z[0];
    float rsum = 0.0f;
    for (j = 0u; j < vocab; ++j)
    {
        if (!isfinite(z[j]))
        {
            return 0;
        }
        if (z[j] > rmax)
        {
            rmax = z[j];
        }
    }
    for (j = 0u; j < vocab; ++j)
    {
        rsum += expf(z[j] - rmax);
    }
    if (!(rsum > 0.0f) || !isfinite(rsum))
    {
        return 0;
    }
    *out_lse = rmax + logf(rsum);
    return 1;
}

static int32_t flash_kl_teacher_accum(
    const Skl2FlashKlSpec *s,
    float lse,
    float *out_kl,
    float *out_tsum)
{
    uint32_t k = 0u;
    float kl = 0.0f;
    float tsum = 0.0f;
    for (k = 0u; k < s->counts[2]; ++k)
    {
        uint32_t ti = s->teacher_idx[k];
        float tp = s->teacher_prob[k];
        if (ti >= s->counts[0] || !isfinite(tp) || tp < 0.0f)
        {
            return 0;
        }
        if (tp > 0.0f)
        {
            kl = fmaf(tp, logf(tp) - (s->logits_f32[ti] - lse), kl);
            tsum += tp;
        }
    }
    *out_kl = kl;
    *out_tsum = tsum;
    return 1;
}

static void flash_kl_write_grads(const Skl2FlashKlSpec *spec, float lse, float tsum)
{
    float coeff = spec->weights[2] * (spec->weights[0] + spec->weights[1] * tsum);
    uint32_t j = 0u;
    uint32_t k = 0u;
    for (j = 0u; j < spec->counts[0]; ++j)
    {
        float pj = expf(spec->logits_f32[j] - lse);
        float c_tgt = (j == spec->counts[1]) ? (spec->weights[2] * spec->weights[0]) : 0.0f;
        spec->dlogits_f32[j] = coeff * pj - c_tgt;
    }
    for (k = 0u; k < spec->counts[2]; ++k)
    {
        if (spec->weights[1] != 0.0f && spec->teacher_prob[k] > 0.0f)
        {
            spec->dlogits_f32[spec->teacher_idx[k]] -= spec->weights[2] * spec->weights[1] * spec->teacher_prob[k];
        }
    }
}

int32_t skl2_flash_kl_step(const Skl2FlashKlSpec *spec, float *out_loss)
{
    float lse = 0.0f;
    float kl = 0.0f;
    float tsum = 0.0f;
    if (spec == NULL || out_loss == NULL || spec->logits_f32 == NULL || spec->dlogits_f32 == NULL)
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (spec->counts[0] == 0u || spec->counts[1] >= spec->counts[0])
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (spec->counts[2] > 0u && (spec->teacher_idx == NULL || spec->teacher_prob == NULL))
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (!flash_kl_online_lse(spec->logits_f32, spec->counts[0], &lse))
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    if (spec->counts[2] > 0u && spec->weights[1] != 0.0f
        && !flash_kl_teacher_accum(spec, lse, &kl, &tsum))
    {
        return SKL2_PILLAR_ERR_TRAIN;
    }
    *out_loss = spec->weights[0] * (lse - spec->logits_f32[spec->counts[1]]) + spec->weights[1] * kl;
    flash_kl_write_grads(spec, lse, tsum);
    return SKL2_PILLAR_OK;
}
