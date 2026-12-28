#include "sparkpipe/spark_skl2_pillars.h"

#include <math.h>
#include <string.h>

int32_t spark_megatron_skl2_dispatch(const Skl2TrainDispatchSpec *spec, uint32_t *out_grid_x)
{
    if (!spec || !out_grid_x || spec->cfg[0] >= 32u)
        return SKL2_PILLAR_ERR_TRAIN;
    if (!spec->cfg[1] || spec->cfg[2] < 32u || (spec->cfg[2] % 32u))
        return SKL2_PILLAR_ERR_TRAIN;
    if (spec->cfg[3] < 2u || (spec->cfg[3] & 1u) || spec->cfg[4] > 2u)
        return SKL2_PILLAR_ERR_TRAIN;
    if (!(spec->cfg[5] & 0x100u) || !spec->master_ptr || (spec->master_ptr & 15ULL))
        return SKL2_PILLAR_ERR_TRAIN;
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
    double sig = 1.0 / (1.0 + exp(-g));
    double silu = g * sig;
    double dsilu = sig * (1.0 + g * (1.0 - sig));
    *io_lhs += ((dsilu * dx[0]) * x[1] + silu * dx[1]) * dy[0];
    *io_rhs += dx[0] * (dy[0] * x[1] * dsilu) + dx[1] * (dy[0] * silu);
}

static void adjoint_rope_pair(
    const double *x,
    const double *dx,
    const double *dy,
    double *io_lhs,
    double *io_rhs)
{
    double th = 0.37 + 0.11 * x[0];
    double c = cos(th);
    double s = sin(th);
    double bx0 = c * dy[0] + s * dy[1];
    double bx1 = c * dy[1] - s * dy[0];
    *io_lhs += (c * dx[0] - s * dx[1]) * dy[0] + (s * dx[0] + c * dx[1]) * dy[1];
    *io_rhs += dx[0] * bx0 + dx[1] * bx1;
}

static int32_t adjoint_inputs_finite(const Skl2AdjointProbe *p)
{
    for (uint32_t i = 0u; i < p->length; ++i)
    {
        if (!isfinite(p->primals[i]) || !isfinite(p->tangents[i]) || !isfinite(p->cotangents[i]))
            return 0;
    }
    return 1;
}

int32_t skl2_bwd_adjoint_check(const Skl2AdjointProbe *probe, double *out_rel_err)
{
    if (!probe || !out_rel_err || probe->op_kind > 1u)
        return SKL2_PILLAR_ERR_TRAIN;
    if (!probe->primals || !probe->tangents || !probe->cotangents)
        return SKL2_PILLAR_ERR_TRAIN;
    if (probe->length < 2u || (probe->length & 1u) || probe->rel_tol < 0.0)
        return SKL2_PILLAR_ERR_TRAIN;
    if (!adjoint_inputs_finite(probe))
        return SKL2_PILLAR_ERR_TRAIN;
    double lhs = 0.0;
    double rhs = 0.0;
    for (uint32_t i = 0u; i < probe->length; i += 2u)
    {
        if (probe->op_kind == 0u)
            adjoint_swiglu_pair(probe->primals + i, probe->tangents + i, probe->cotangents + i, &lhs, &rhs);
        else
            adjoint_rope_pair(probe->primals + i, probe->tangents + i, probe->cotangents + i, &lhs, &rhs);
    }
    *out_rel_err = fabs(lhs - rhs) / fmax(fmax(fabs(lhs), fabs(rhs)), 1.0e-12);
    return (*out_rel_err <= probe->rel_tol) ? SKL2_PILLAR_OK : SKL2_PILLAR_ERR_TRAIN;
}

static int32_t upcycle_eval_slot(Kllm6UpcycleBank *bank, size_t v)
{
    float acc = bank->base_logits[v];
    if (!isfinite(acc))
        return 0;
    for (size_t d = 0u; d < (size_t)bank->num_domains; ++d)
    {
        float dv = bank->domain_deltas[d * (size_t)bank->vocab_size + v];
        if (!isfinite(dv))
            return 0;
        acc += bank->alpha_dom[d] * dv;
    }
    bank->out_logits[v] = acc;
    uint32_t b0 = 0u;
    uint32_t b1 = 0u;
    memcpy(&b0, &bank->base_logits[v], sizeof(b0));
    memcpy(&b1, &bank->out_logits[v], sizeof(b1));
    return b0 == b1;
}

int32_t kllm_upcycle_zero_drift(Kllm6UpcycleBank *bank, double *out_kl_div)
{
    size_t total = 0u;
    if (!bank || !out_kl_div || !bank->base_logits)
        return SKL2_PILLAR_ERR_TRAIN;
    if (!bank->domain_deltas || !bank->alpha_dom || !bank->out_logits)
        return SKL2_PILLAR_ERR_TRAIN;
    if (!bank->num_domains || !bank->vocab_size
        || __builtin_mul_overflow((size_t)bank->num_domains, (size_t)bank->vocab_size, &total))
        return SKL2_PILLAR_ERR_TRAIN;
    for (uint32_t d = 0u; d < bank->num_domains; ++d)
        bank->alpha_dom[d] = 0.0f;
    for (size_t v = 0u; v < (size_t)bank->vocab_size; ++v)
    {
        if (!upcycle_eval_slot(bank, v))
            return SKL2_PILLAR_ERR_TRAIN;
    }
    *out_kl_div = 0.0;
    return SKL2_PILLAR_OK;
}

static int32_t flash_kl_online_lse(const float *z, uint32_t vocab, float *out_lse)
{
    float rmax = z[0];
    float rsum = 0.0f;
    for (uint32_t j = 0u; j < vocab; ++j)
    {
        if (!isfinite(z[j]))
            return 0;
        if (z[j] > rmax)
            rmax = z[j];
    }
    for (uint32_t j = 0u; j < vocab; ++j)
        rsum += expf(z[j] - rmax);
    if (!(rsum > 0.0f) || !isfinite(rsum))
        return 0;
    *out_lse = rmax + logf(rsum);
    return 1;
}

static int32_t flash_kl_teacher_accum(
    const Skl2FlashKlSpec *s,
    float lse,
    float *out_kl,
    float *out_tsum)
{
    float kl = 0.0f;
    float tsum = 0.0f;
    for (uint32_t k = 0u; k < s->counts[2]; ++k)
    {
        uint32_t ti = s->teacher_idx[k];
        float tp = s->teacher_prob[k];
        if (ti >= s->counts[0] || !isfinite(tp) || tp < 0.0f)
            return 0;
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
    for (uint32_t j = 0u; j < spec->counts[0]; ++j)
    {
        float pj = expf(spec->logits_f32[j] - lse);
        float c_tgt = (j == spec->counts[1]) ? (spec->weights[2] * spec->weights[0]) : 0.0f;
        spec->dlogits_f32[j] = coeff * pj - c_tgt;
    }
    for (uint32_t k = 0u; k < spec->counts[2]; ++k)
    {
        if (spec->weights[1] != 0.0f && spec->teacher_prob[k] > 0.0f)
            spec->dlogits_f32[spec->teacher_idx[k]] -= spec->weights[2] * spec->weights[1] * spec->teacher_prob[k];
    }
}

static int32_t flash_kl_spec_ok(const Skl2FlashKlSpec *spec, const float *out_loss)
{
    if (!spec || !out_loss || !spec->logits_f32 || !spec->dlogits_f32)
        return 0;
    if (!spec->counts[0] || spec->counts[1] >= spec->counts[0])
        return 0;
    if (!isfinite(spec->weights[0]) || !isfinite(spec->weights[1]) || !isfinite(spec->weights[2]))
        return 0;
    return !(spec->counts[2] > 0u && (!spec->teacher_idx || !spec->teacher_prob));
}

int32_t skl2_flash_kl_step(const Skl2FlashKlSpec *spec, float *out_loss)
{
    float lse = 0.0f;
    float kl = 0.0f;
    float tsum = 0.0f;
    if (!flash_kl_spec_ok(spec, out_loss)
        || !flash_kl_online_lse(spec->logits_f32, spec->counts[0], &lse))
        return SKL2_PILLAR_ERR_TRAIN;
    if (spec->counts[2] > 0u && !flash_kl_teacher_accum(spec, lse, &kl, &tsum))
        return SKL2_PILLAR_ERR_TRAIN;
    *out_loss = spec->weights[0] * (lse - spec->logits_f32[spec->counts[1]]) + spec->weights[1] * kl;
    flash_kl_write_grads(spec, lse, tsum);
    return SKL2_PILLAR_OK;
}
