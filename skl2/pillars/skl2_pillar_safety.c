#include "sparkpipe/spark_skl2_pillars.h"

#include <math.h>
#include <string.h>

int32_t skl2_barrier_uniform(const Skl2BarrierSite *sites, size_t site_count)
{
    size_t i = 0u;
    if (site_count > 0u && sites == NULL)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    for (i = 0u; i < site_count; ++i)
    {
        if (sites[i].block_and_depth[1] != 0u || sites[i].masks_and_step[1] == 0u)
        {
            return SKL2_PILLAR_ERR_BARRIER;
        }
        if (sites[i].masks_and_step[0] != sites[i].masks_and_step[1])
        {
            return SKL2_PILLAR_ERR_BARRIER;
        }
    }
    return SKL2_PILLAR_OK;
}

static int32_t has_separating_barrier(
    uint32_t end_a,
    uint32_t start_b,
    const uint32_t *bars,
    size_t nbars)
{
    size_t k = 0u;
    if (end_a > start_b)
    {
        return 0;
    }
    for (k = 0u; k < nbars; ++k)
    {
        if (end_a <= bars[k] && bars[k] <= start_b)
        {
            return 1;
        }
    }
    return 0;
}

static int32_t intervals_conflict(
    const Skl2SmemInterval *a,
    const Skl2SmemInterval *b,
    const uint32_t *bars,
    size_t nbars)
{
    uint64_t end_a = (uint64_t)a->region_and_write[0] + (uint64_t)a->region_and_write[1];
    uint64_t end_b = (uint64_t)b->region_and_write[0] + (uint64_t)b->region_and_write[1];
    if ((a->region_and_write[2] == 0u && b->region_and_write[2] == 0u)
        || end_a <= (uint64_t)b->region_and_write[0]
        || end_b <= (uint64_t)a->region_and_write[0])
    {
        return 0;
    }
    if (has_separating_barrier(a->step_range[1], b->step_range[0], bars, nbars))
    {
        return 0;
    }
    if (has_separating_barrier(b->step_range[1], a->step_range[0], bars, nbars))
    {
        return 0;
    }
    return 1;
}

int32_t skl2_smem_alias_check(
    const Skl2SmemInterval *ivs,
    size_t iv_count,
    const uint32_t *bar_steps,
    size_t bar_count)
{
    size_t i = 0u;
    size_t j = 0u;
    if ((iv_count > 0u && ivs == NULL) || (bar_count > 0u && bar_steps == NULL))
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    for (i = 0u; i < iv_count; ++i)
    {
        if (ivs[i].region_and_write[1] == 0u || ivs[i].step_range[0] > ivs[i].step_range[1])
        {
            return SKL2_PILLAR_ERR_BARRIER;
        }
    }
    for (i = 0u; i < iv_count; ++i)
    {
        for (j = i + 1u; j < iv_count; ++j)
        {
            if (intervals_conflict(&ivs[i], &ivs[j], bar_steps, bar_count))
            {
                return SKL2_PILLAR_ERR_BARRIER;
            }
        }
    }
    return SKL2_PILLAR_OK;
}

static uint32_t f32_ulp_distance(float a, float b)
{
    uint32_t ua = 0u;
    uint32_t ub = 0u;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    ua = (ua & 0x80000000u) != 0u ? (0x80000000u - (ua & 0x7FFFFFFFu)) : (ua + 0x80000000u);
    ub = (ub & 0x80000000u) != 0u ? (0x80000000u - (ub & 0x7FFFFFFFu)) : (ub + 0x80000000u);
    return ua >= ub ? (ua - ub) : (ub - ua);
}

static int32_t check_float_lane(const Skl2ParitySpec *s, size_t idx)
{
    float r = s->ref_f32[idx];
    float c = s->cand_f32[idx];
    float diff = 0.0f;
    float bound = 0.0f;
    if (!isfinite(r) || !isfinite(c))
    {
        return 0;
    }
    if (f32_ulp_distance(r, c) <= s->max_ulp)
    {
        return 1;
    }
    diff = fabsf(c - r);
    bound = s->abs_tol + s->rel_tol * fabsf(r);
    return diff <= bound ? 1 : 0;
}

static int32_t count_u32_matches(const Skl2ParitySpec *spec, size_t *out_ok)
{
    size_t i = 0u;
    size_t ok = 0u;
    if (spec->ref_u32 == NULL || spec->cand_u32 == NULL)
    {
        return 0;
    }
    for (i = 0u; i < spec->count; ++i)
    {
        ok += (spec->ref_u32[i] == spec->cand_u32[i]) ? 1u : 0u;
    }
    *out_ok = ok;
    return 1;
}

static int32_t count_f32_matches(const Skl2ParitySpec *spec, size_t *out_ok)
{
    size_t i = 0u;
    size_t ok = 0u;
    if (spec->ref_f32 == NULL || spec->cand_f32 == NULL)
    {
        return 0;
    }
    if (spec->abs_tol < 0.0f || spec->rel_tol < 0.0f)
    {
        return 0;
    }
    for (i = 0u; i < spec->count; ++i)
    {
        ok += check_float_lane(spec, i) ? 1u : 0u;
    }
    *out_ok = ok;
    return 1;
}

int32_t skl2_parity_verify_kernel(const Skl2ParitySpec *spec, double *out_pass_rate)
{
    size_t ok = 0u;
    int32_t valid = 0;
    if (spec == NULL || out_pass_rate == NULL || spec->count == 0u)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    if (spec->is_integer_mode != 0u)
    {
        valid = count_u32_matches(spec, &ok);
    }
    else
    {
        valid = count_f32_matches(spec, &ok);
    }
    if (!valid)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    *out_pass_rate = (double)ok / (double)spec->count;
    return ok == spec->count ? SKL2_PILLAR_OK : SKL2_PILLAR_ERR_PARITY;
}

static uint32_t expected_sg_bytes(uint32_t sg_kind)
{
    static const uint32_t k_w[9] = { 0u, 8u, 4u, 8u, 4u, 4u, 2u, 1u, 0xFFFFu };
    return sg_kind <= SKL2_SG_BLOB ? k_w[sg_kind] : 0u;
}

static int32_t validate_one_sg_slot(const Skl2SgArgSlot *a)
{
    uint32_t exp_w = expected_sg_bytes(a->attr[0]);
    if (exp_w == 0u || a->attr[1] == 0u)
    {
        return 0;
    }
    if (exp_w != 0xFFFFu && a->attr[1] != exp_w)
    {
        return 0;
    }
    if (a->attr[0] == SKL2_SG_PTR)
    {
        uint32_t al = a->attr[2] == 0u ? 4u : a->attr[2];
        if (a->ptr_or_val == 0ULL || (al & (al - 1u)) != 0u || (a->ptr_or_val % (uint64_t)al) != 0ULL)
        {
            return 0;
        }
    }
    return 1;
}

int32_t skl2_launch_validate_sig(const Skl2LaunchSigDesc *desc)
{
    uint64_t threads = 0ULL;
    uint32_t i = 0u;
    if (desc == NULL || desc->counts[0] != desc->counts[1])
    {
        return SKL2_PILLAR_ERR_ABI;
    }
    if (desc->counts[0] > 0u && desc->args == NULL)
    {
        return SKL2_PILLAR_ERR_ABI;
    }
    if (desc->grid[0] == 0u || desc->grid[1] == 0u || desc->grid[2] == 0u)
    {
        return SKL2_PILLAR_ERR_ABI;
    }
    if (desc->block[0] == 0u || desc->block[1] == 0u || desc->block[2] == 0u)
    {
        return SKL2_PILLAR_ERR_ABI;
    }
    threads = (uint64_t)desc->block[0] * (uint64_t)desc->block[1] * (uint64_t)desc->block[2];
    if (threads > 1024ULL)
    {
        return SKL2_PILLAR_ERR_ABI;
    }
    for (i = 0u; i < desc->counts[0]; ++i)
    {
        if (!validate_one_sg_slot(&desc->args[i]))
        {
            return SKL2_PILLAR_ERR_ABI;
        }
    }
    return SKL2_PILLAR_OK;
}

int32_t skl2_tail_pred_lower(Skl2TailPredPlan *plan)
{
    uint32_t lane = 0u;
    uint64_t mask = 0ULL;
    if (plan == NULL || plan->geom[1] == 0u || plan->geom[1] > 64u)
    {
        return SKL2_PILLAR_ERR_BOUNDS;
    }
    for (lane = 0u; lane < plan->geom[1]; ++lane)
    {
        int32_t inb = (plan->geom[0] <= plan->geom[2])
            && (lane < (plan->geom[2] - plan->geom[0]));
        if (inb)
        {
            mask |= (1ULL << lane);
            plan->clamped_indices[lane] = plan->geom[0] + lane;
        }
        else
        {
            plan->clamped_indices[lane] = plan->geom[2] > 0u ? (plan->geom[2] - 1u) : 0u;
        }
    }
    plan->inbound_mask = mask;
    return SKL2_PILLAR_OK;
}
