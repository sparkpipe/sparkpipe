#include "sparkpipe/spark_skl2_pillars.h"

#include <math.h>

static float warp_butterfly_32(const float *vals, size_t count)
{
    float lane[32];
    uint32_t i = 0u;
    uint32_t delta = 16u;
    for (i = 0u; i < 32u; ++i)
    {
        lane[i] = ((size_t)i < count) ? vals[i] : 0.0f;
    }
    while (delta > 0u)
    {
        for (i = 0u; i < delta; ++i)
        {
            lane[i] = lane[i] + lane[i + delta];
        }
        delta >>= 1u;
    }
    return lane[0];
}

int32_t skl2_reduce_deterministic(const float *lane_vals, size_t count, float *out_sum)
{
    size_t i = 0u;
    size_t off = 0u;
    float total = 0.0f;
    if (lane_vals == NULL || out_sum == NULL || count == 0u)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    for (i = 0u; i < count; ++i)
    {
        if (!isfinite(lane_vals[i]))
        {
            return SKL2_PILLAR_ERR_PARITY;
        }
    }
    for (off = 0u; off < count; off += 32u)
    {
        size_t rem = (count - off) < 32u ? (count - off) : 32u;
        total = total + warp_butterfly_32(lane_vals + off, rem);
    }
    *out_sum = total;
    return SKL2_PILLAR_OK;
}

static int32_t decode_mx_scale(uint8_t ue8, float *out_scale)
{
    if (ue8 == 0u || ue8 == 255u)
    {
        return 0;
    }
    *out_scale = ldexpf(1.0f, (int32_t)ue8 - 127);
    return isfinite(*out_scale) ? 1 : 0;
}

static int32_t quant_dot_row_col(
    const Skl2QuantGemmSpec *s,
    uint32_t r,
    uint32_t c,
    float *out_acc)
{
    uint32_t k = 0u;
    uint32_t k_dim = s->shape_mnk[2];
    uint32_t k_blks = k_dim / 32u;
    float acc = 0.0f;
    for (k = 0u; k < k_dim; ++k)
    {
        float x = s->act_f32[r * k_dim + k];
        uint8_t ue8 = s->scale_ue8m0[c * k_blks + (k / 32u)];
        float sc = 0.0f;
        float w = 0.0f;
        if (!isfinite(x) || !decode_mx_scale(ue8, &sc))
        {
            return 0;
        }
        w = (float)((int32_t)s->weight_q[c * k_dim + k] - s->zero_point) * sc;
        acc = fmaf(x, w, acc);
    }
    if (!isfinite(acc))
    {
        return 0;
    }
    *out_acc = acc;
    return 1;
}

int32_t skl2_quant_gemm_launch(const Skl2QuantGemmSpec *spec)
{
    uint32_t r = 0u;
    uint32_t c = 0u;
    if (spec == NULL || spec->act_f32 == NULL || spec->weight_q == NULL)
    {
        return SKL2_PILLAR_ERR_QUANT;
    }
    if (spec->scale_ue8m0 == NULL || spec->out_f32 == NULL)
    {
        return SKL2_PILLAR_ERR_QUANT;
    }
    if (spec->shape_mnk[0] == 0u || spec->shape_mnk[1] == 0u
        || spec->shape_mnk[2] == 0u || (spec->shape_mnk[2] % 32u) != 0u)
    {
        return SKL2_PILLAR_ERR_QUANT;
    }
    if (spec->zero_point < -128 || spec->zero_point > 127)
    {
        return SKL2_PILLAR_ERR_QUANT;
    }
    for (r = 0u; r < spec->shape_mnk[0]; ++r)
    {
        for (c = 0u; c < spec->shape_mnk[1]; ++c)
        {
            float v = 0.0f;
            if (!quant_dot_row_col(spec, r, c, &v))
            {
                return SKL2_PILLAR_ERR_QUANT;
            }
            spec->out_f32[r * spec->shape_mnk[1] + c] = v;
        }
    }
    return SKL2_PILLAR_OK;
}

static int32_t patch_entry_valid(const Skl2GraphArenaCtx *ctx, const Skl2GraphPtrPatch *p)
{
    if (p->slot_index >= ctx->slot_count || (p->new_device_ptr & 63ULL) != 0ULL || p->align_mask > 63u)
    {
        return 0;
    }
    if (p->new_device_ptr < ctx->arena_span[0])
    {
        return 0;
    }
    return (p->new_device_ptr - ctx->arena_span[0]) <= (ctx->arena_span[1] - 64ULL) ? 1 : 0;
}

int32_t skl2_graph_patch_ptrs(
    Skl2GraphArenaCtx *ctx,
    const Skl2GraphPtrPatch *patches,
    size_t patch_count)
{
    size_t i = 0u;
    if (ctx == NULL || ctx->graph_slots == NULL || patches == NULL || patch_count == 0u)
    {
        return SKL2_PILLAR_ERR_GRAPH;
    }
    if (ctx->slot_count == 0u || ctx->arena_span[1] < 64ULL || ctx->gen_pair[1] <= ctx->gen_pair[0])
    {
        return SKL2_PILLAR_ERR_GRAPH;
    }
    for (i = 0u; i < patch_count; ++i)
    {
        if (!patch_entry_valid(ctx, &patches[i]))
        {
            return SKL2_PILLAR_ERR_GRAPH;
        }
    }
    for (i = 0u; i < patch_count; ++i)
    {
        ctx->graph_slots[patches[i].slot_index] = patches[i].new_device_ptr;
    }
    ctx->gen_pair[0] = ctx->gen_pair[1];
    return SKL2_PILLAR_OK;
}

int32_t skl2_persistent_queue_step(Skl2PersistentQueue *q, uint32_t *out_work_item)
{
    if (q == NULL || out_work_item == NULL || q->ring[2] == 0u || q->ring[1] > q->ring[2])
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    if (q->flags[0] != 0u || q->flags[1] != 0u)
    {
        q->ring[3] = 0u;
        *out_work_item = 0xFFFFFFFFu;
        return SKL2_PILLAR_ERR_PROGRESS;
    }
    if (q->ring[0] < q->ring[1])
    {
        *out_work_item = q->ring[0];
        q->ring[0] += 1u;
        return SKL2_PILLAR_OK;
    }
    if (q->ring[3] == 0u)
    {
        *out_work_item = 0xFFFFFFFFu;
        return SKL2_PILLAR_ERR_PROGRESS;
    }
    q->ring[3] -= 1u;
    *out_work_item = 0xFFFFFFFFu;
    return SKL2_PILLAR_OK;
}

static int32_t find_matching_tree_child(const Skl2SpecTreeM16 *t, uint32_t cur, uint32_t *out_child)
{
    uint32_t j = 0u;
    uint32_t hits = 0u;
    for (j = cur + 1u; j < t->node_count; ++j)
    {
        if (t->parent_idx[j] == (int32_t)cur && t->draft_tok[j] == t->target_tok[cur])
        {
            *out_child = j;
            hits++;
        }
    }
    if (hits == 1u)
    {
        return 1;
    }
    return hits == 0u ? 0 : -1;
}

int32_t skl2_spec_tree_verify(Skl2SpecTreeM16 *tree)
{
    uint32_t i = 0u;
    uint32_t cur = 0u;
    uint32_t len = 0u;
    if (tree == NULL || tree->node_count == 0u || tree->node_count > 16u)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    if (tree->parent_idx[0] != -1)
    {
        return SKL2_PILLAR_ERR_BOUNDS;
    }
    for (i = 1u; i < tree->node_count; ++i)
    {
        if (tree->parent_idx[i] < 0 || tree->parent_idx[i] >= (int32_t)i)
        {
            return SKL2_PILLAR_ERR_BOUNDS;
        }
    }
    while (len + 1u < tree->node_count)
    {
        uint32_t nxt = 0u;
        int32_t st = find_matching_tree_child(tree, cur, &nxt);
        if (st < 0)
        {
            return SKL2_PILLAR_ERR_BOUNDS;
        }
        if (st == 0)
        {
            break;
        }
        tree->accepted_path[len] = nxt;
        len++;
        cur = nxt;
    }
    tree->accepted_len = len;
    tree->committed_bonus_tok = tree->target_tok[cur];
    return SKL2_PILLAR_OK;
}
