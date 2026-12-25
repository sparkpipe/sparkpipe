#ifndef GLM52_STAGE_MOE_HELPERS_H
#define GLM52_STAGE_MOE_HELPERS_H

typedef struct GlmMoeCtx
{
    const GlmBuffers *b;
    const GlmConfig *c;
    uint32_t rows;
    uint32_t packed;
    uint32_t sms;
    SparkGpuStream stream;
    bool fp8;
    bool nv4;
} GlmMoeCtx;

static inline uint32_t GlmSelectTileM(uint32_t packed, uint32_t experts)
{
    const uint32_t mean = (packed + experts - 1u) / experts;
    if (mean >= 22u)
    {
        return 64u;
    }
    return mean >= 10u ? 32u : 16u;
}

static inline void GlmPrefetchShared(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    const uint64_t lb = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 2u;
    const uint64_t gu_bytes = (uint64_t)b->shared_gate_up_rows * c->hidden * lb;
    const uint64_t dn_bytes = (uint64_t)c->hidden * b->shared_intermediate * lb;
    LmWeightPrefetchNote(x->stream, b->weights->shared_gate_up.weight, gu_bytes);
    LmWeightPrefetchNote(x->stream, b->weights->shared_down.weight, dn_bytes);
}

static inline SparkGpuError GlmExactGateAct(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    const uint32_t gx = b->expert_intermediate / 4u;
    if (x->fp8)
    {
        return Glm52Skl2_glm52_moe_exact_w1_act_fp8(
            gx, c->experts, 1u, 0u, 1u, x->stream,
            b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16,
            b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden);
    }
    if (x->nv4)
    {
        return Glm52Skl2_glm52_moe_exact_w1_act_nvfp4(
            gx, c->experts, 1u, 0u, 1u, x->stream,
            b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16,
            b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts);
    }
    return Glm52Skl2_glm52_moe_exact_w1_act_bf16(
        gx, c->experts, 1u, 0u, 1u, x->stream,
        b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16,
        b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden);
}

static inline SparkGpuError GlmExactDown(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    if (x->fp8)
    {
        return Glm52Skl2_glm52_moe_exact_w2_fp8(
            c->hidden / 64u, c->experts, 1u, 0u, 1u, x->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16,
            b->group_row_offset, b->expert_out_bf16, c->hidden);
    }
    if (x->nv4)
    {
        return Glm52Skl2_glm52_moe_exact_w2_nvfp4(
            c->hidden / 128u, c->experts, 1u, 0u, 1u, x->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16,
            b->group_row_offset, b->expert_out_bf16, c->hidden, c->experts);
    }
    return Glm52Skl2_glm52_moe_exact_w2_bf16(
        c->hidden / 32u, c->experts, 1u, 0u, 1u, x->stream,
        b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16,
        b->group_row_offset, b->expert_out_bf16, c->hidden);
}

static inline SparkGpuError GlmRowOneGate(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    const uint32_t w1b = c->top_k * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
    if (x->fp8)
    {
        return Glm52Skl2_glm52_moe_b1_w1_act_fp8(
            w1b, 1u, 1u, 0u, 1u, x->stream,
            b->expert_w1_weight, b->expert_w1_scale,
            b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale,
            b->normed_bf16, b->route_expert, b->intermediate_bf16,
            b->gate_up_bf16, b->expert_intermediate, c->hidden);
    }
    if (x->nv4)
    {
        return Glm52Skl2_glm52_moe_b1_w1_act_nvfp4(
            w1b, 1u, 1u, 0u, 1u, x->stream,
            b->expert_w1_weight, b->expert_w1_scale, b->weights->shared_gate_up.weight,
            b->normed_bf16, b->route_expert, b->intermediate_bf16,
            b->gate_up_bf16, b->expert_intermediate, c->hidden, c->experts);
    }
    return Glm52Skl2_glm52_moe_b1_w1_act_bf16(
        w1b, 1u, 1u, 0u, 1u, x->stream,
        b->expert_w1_weight, b->expert_w1_scale, b->weights->shared_gate_up.weight,
        b->normed_bf16, b->route_expert, b->intermediate_bf16,
        b->gate_up_bf16, b->expert_intermediate, c->hidden);
}

static inline SparkGpuError GlmRowOneDown(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    if (x->fp8)
    {
        return Glm52Skl2_glm52_moe_b1_w2_finalize_fp8(
            c->hidden / 32u, 1u, 1u, 0u, 1u, x->stream,
            b->expert_w2_weight, b->expert_w2_scale,
            b->weights->shared_down.weight, b->weights->shared_down.scale,
            b->intermediate_bf16, b->gate_up_bf16, b->route_expert,
            b->route_weight, b->hidden_bf16, c->hidden);
    }
    if (x->nv4)
    {
        return Glm52Skl2_glm52_moe_b1_w2_finalize_nvfp4(
            c->hidden / 64u, 1u, 1u, 0u, 1u, x->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight,
            b->intermediate_bf16, b->gate_up_bf16, b->route_expert,
            b->route_weight, b->hidden_bf16, c->hidden, c->experts);
    }
    return Glm52Skl2_glm52_moe_b1_w2_finalize_bf16(
        c->hidden / 16u, 1u, 1u, 0u, 1u, x->stream,
        b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight,
        b->intermediate_bf16, b->gate_up_bf16, b->route_expert,
        b->route_weight, b->hidden_bf16, c->hidden);
}

static inline SparkGpuError GlmSmallDown(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    if (x->fp8)
    {
        return Glm52Skl2_glm52_moe_small_w2_finalize_fp8(
            c->hidden / 32u, x->rows, 1u, 0u, 1u, x->stream,
            b->expert_w2_weight, b->expert_w2_scale,
            b->weights->shared_down.weight, b->weights->shared_down.scale,
            b->intermediate_bf16, b->gate_up_bf16, b->route_expert,
            b->route_packed_row, b->route_weight, b->hidden_bf16, c->hidden);
    }
    if (x->nv4)
    {
        return Glm52Skl2_glm52_moe_small_w2_finalize_nvfp4(
            c->hidden / 64u, x->rows, 1u, 0u, 1u, x->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight,
            b->intermediate_bf16, b->gate_up_bf16, b->route_expert,
            b->route_packed_row, b->route_weight, b->hidden_bf16, c->hidden, c->experts);
    }
    return Glm52Skl2_glm52_moe_small_w2_finalize_bf16(
        c->hidden / 16u, x->rows, 1u, 0u, 1u, x->stream,
        b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight,
        b->intermediate_bf16, b->gate_up_bf16, b->route_expert,
        b->route_packed_row, b->route_weight, b->hidden_bf16, c->hidden);
}

static inline int32_t GlmFusedPath(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    SparkGpuError e1 = SPARK_GPU_SUCCESS;
    SparkGpuError e2 = SPARK_GPU_SUCCESS;
    SparkGpuError e3 = SPARK_GPU_SUCCESS;
    GlmPrefetchShared(x);
    if (x->rows == 1u)
    {
        e1 = GlmRowOneGate(x);
        e2 = GlmRowOneDown(x);
        if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS)
        {
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        }
        return LM_LAUNCH_OK;
    }
    e1 = GlmExactGateAct(x);
    if (x->fp8)
    {
        e2 = Glm52Skl2_glm52_shared_w1_act_tile_fp8_r4(
            b->shared_intermediate / 2u, (x->rows + 3u) / 4u, 1u, 0u, 1u, x->stream,
            b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale,
            b->normed_bf16, b->gate_up_bf16, x->rows, c->hidden);
    }
    else
    {
        e2 = Glm52Skl2_glm52_shared_w1_act_tile_bf16_r4(
            b->shared_intermediate / 2u, (x->rows + 3u) / 4u, 1u, 0u, 1u, x->stream,
            b->weights->shared_gate_up.weight, b->normed_bf16, b->gate_up_bf16, x->rows, c->hidden);
    }
    e3 = GlmSmallDown(x);
    if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS || e3 != SPARK_GPU_SUCCESS)
    {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline bool GlmExpertAlignedOk(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    if (!b->expert_w1_weight || !b->expert_w2_weight)
    {
        return false;
    }
    if (GlmExpertScaledC(c) && (!b->expert_w1_scale || !b->expert_w2_scale))
    {
        return false;
    }
    if (!LmIsAligned16(b->expert_w2_weight) || !LmIsAligned16(b->intermediate_bf16)
        || !LmIsAligned16(b->expert_out_bf16))
    {
        return false;
    }
    if (c->expert_codec == SPARK_WEIGHT_CODEC_BF16)
    {
        return LmIsAligned32(b->expert_w1_weight) && LmIsAligned32(b->normed_bf16);
    }
    return LmIsAligned16(b->expert_w1_weight) && LmIsAligned16(b->normed_bf16);
}

static inline bool GlmFastPathReady(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    const bool codec_ok = x->fp8 || x->nv4 || c->expert_codec == SPARK_WEIGHT_CODEC_BF16;
    const bool rows_ok = x->rows > 1u || b->single_sequence_rows || x->nv4;
    if (!codec_ok || c->hidden % 128u != 0u)
    {
        return false;
    }
    if (!rows_ok || b->expert_intermediate != 128u)
    {
        return false;
    }
    return GlmExpertAlignedOk(x);
}

static inline int32_t GlmFastGateAct(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    if (b->row_exact || (!b->single_sequence_rows && x->rows < GlmStreamExpertW1RowsC(c)))
    {
        return GlmExactGateAct(x) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    int32_t st = GlmMoeMmaW1ActLaunchC(b, x->packed, x->sms, x->stream);
    if (st != LM_LAUNCH_ERR_SHAPE)
    {
        return st;
    }
    st = GlmExpertsProjectC(
        b, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->gate_up_bf16,
        x->rows, x->packed, 0u, c->hidden, b->expert_w1_rows, x->sms, x->stream);
    if (st != LM_LAUNCH_OK)
    {
        return st;
    }
    const SparkGpuError se = Glm52Skl2_glm52_silu_mul_packed128_256(
        (x->packed + 15u) / 16u, 1u, 1u, 0u, 1u, x->stream,
        b->gate_up_bf16, b->intermediate_bf16, x->packed);
    if (se != SPARK_GPU_SUCCESS)
    {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t GlmSlicePrefix(const GlmMoeCtx *x, uint32_t tm, uint32_t cur, uint32_t *prev)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    if (cur == *prev)
    {
        return LM_LAUNCH_OK;
    }
    const SparkGpuError pe = Glm52Skl2_glm52_build_tile_prefix_32(
        1u, 1u, 1u, 0u, 1u, x->stream, b->group_row_offset,
        b->group_tile_prefix_w2, CudaStageTileShift(tm), cur, c->experts);
    if (pe != SPARK_GPU_SUCCESS)
    {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    *prev = cur;
    return LM_LAUNCH_OK;
}

static inline int32_t GlmSliceDown(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    const uint32_t tnt = c->hidden / 128u;
    const uint32_t tm = GlmSelectTileM(x->packed, c->experts);
    uint32_t snt = (uint32_t)((12u * 1024u * 1024u) / ((uint64_t)x->packed * 256u));
    uint32_t prev = 0u;
    if (snt < 1u)
    {
        snt = 1u;
    }
    if (snt > tnt)
    {
        snt = tnt;
    }
    for (uint32_t ct = 0u; ct < tnt; ct += snt)
    {
        const uint32_t cur = tnt - ct < snt ? tnt - ct : snt;
        int32_t st = GlmSlicePrefix(x, tm, cur, &prev);
        if (st != LM_LAUNCH_OK)
        {
            return st;
        }
        st = GlmMoeMmaW2LaunchSliceC(b, x->sms, tm, ct, cur, 0u, x->stream);
        if (st != LM_LAUNCH_OK)
        {
            return st;
        }
        const SparkGpuError fe = Glm52Skl2_glm52_moe_finalize_add_slice_128(
            (x->rows + 3u) / 4u, 1u, 1u, 0u, 1u, x->stream,
            b->expert_out_bf16, b->route_packed_row, b->route_weight,
            b->shared_out_bf16, b->hidden_bf16, x->rows, ct * 128u, cur * 128u, c->hidden);
        if (fe != SPARK_GPU_SUCCESS)
        {
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        }
    }
    return LM_LAUNCH_OK;
}

static inline bool GlmSharedAlignedOk(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    if (!b->weights->shared_gate_up.weight || !b->weights->shared_down.weight)
    {
        return false;
    }
    if (GlmLinearScaledC(c) && (!b->weights->shared_gate_up.scale || !b->weights->shared_down.scale))
    {
        return false;
    }
    if (!LmIsAligned16(b->weights->shared_down.weight))
    {
        return false;
    }
    if (c->linear_codec == SPARK_WEIGHT_CODEC_BF16)
    {
        return LmIsAligned32(b->weights->shared_gate_up.weight) && LmIsAligned32(b->normed_bf16);
    }
    return LmIsAligned16(b->weights->shared_gate_up.weight) && LmIsAligned16(b->normed_bf16);
}

static inline uint32_t GlmSharedTailKind(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    const bool is_bf16 = c->linear_codec == SPARK_WEIGHT_CODEC_BF16;
    const bool is_fp8 = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3;
    const uint32_t tile_cap = is_fp8 ? 64u : 16u;
    if ((!is_bf16 && !is_fp8) || c->hidden % 128u != 0u)
    {
        return 0u;
    }
    if (c->hidden / 16u < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES || c->top_k != 8u || b->shared_intermediate != 128u)
    {
        return 0u;
    }
    if (!GlmSharedAlignedOk(x))
    {
        return 0u;
    }
    if (!b->single_sequence_rows && (x->rows <= tile_cap || b->row_exact))
    {
        return 1u;
    }
    if (is_bf16 && (b->single_sequence_rows || (!b->row_exact && x->rows > 16u)))
    {
        return 2u;
    }
    return 0u;
}

static inline int32_t GlmSharedTileTail(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    SparkGpuError e1 = SPARK_GPU_SUCCESS;
    SparkGpuError e2 = SPARK_GPU_SUCCESS;
    GlmPrefetchShared(x);
    if (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3)
    {
        e1 = Glm52Skl2_glm52_shared_w1_act_tile_fp8_r4(
            b->shared_intermediate / 2u, (x->rows + 3u) / 4u, 1u, 0u, 1u, x->stream,
            b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale,
            b->normed_bf16, b->intermediate_bf16, x->rows, c->hidden);
        e2 = Glm52Skl2_glm52_shared_down_finalize_fp8_r8(
            c->hidden / 32u, (x->rows + 7u) / 8u, 1u, 0u, 1u, x->stream,
            b->weights->shared_down.weight, b->weights->shared_down.scale,
            b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row,
            b->route_weight, b->hidden_bf16, x->rows, c->hidden);
    }
    else
    {
        e1 = Glm52Skl2_glm52_shared_w1_act_tile_bf16_r8(
            b->shared_intermediate / 2u, (x->rows + 7u) / 8u, 1u, 0u, 1u, x->stream,
            b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, x->rows, c->hidden);
        e2 = Glm52Skl2_glm52_shared_down_finalize_exact_r8(
            c->hidden / 16u, (x->rows + 7u) / 8u, 1u, 0u, 1u, x->stream,
            b->weights->shared_down.weight, b->intermediate_bf16, b->expert_out_bf16,
            b->route_packed_row, b->route_weight, b->hidden_bf16, x->rows, c->hidden);
    }
    if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS)
    {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t GlmSharedMmaTail(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    const uint32_t tm = x->rows >= 512u ? 32u : 16u;
    const uint32_t sh = 3u * (tm * 128u + 16384u);
    const uint32_t dm = x->rows <= 32u ? 32u : 64u;
    const uint32_t dsh = 2u * (dm * 128u + 16384u);
    SparkGpuError e1 = SPARK_GPU_SUCCESS;
    SparkGpuError e2 = SPARK_GPU_SUCCESS;
    GlmPrefetchShared(x);
    if (tm == 32u)
    {
        e1 = Glm52Skl2_glm52_shared_mma_w1_act_m32(
            2u, (x->rows + tm - 1u) / tm, 1u, sh, 1u, x->stream,
            b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, x->rows, c->hidden);
    }
    else
    {
        e1 = Glm52Skl2_glm52_shared_mma_w1_act_m16(
            2u, (x->rows + tm - 1u) / tm, 1u, sh, 1u, x->stream,
            b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, x->rows, c->hidden);
    }
    if (dm == 32u)
    {
        e2 = Glm52Skl2_g5n_shared_down_finalize_add_mma_m32(
            c->hidden / 128u, (x->rows + 31u) / 32u, 1u, dsh, 1u, x->stream,
            b->weights->shared_down.weight, b->intermediate_bf16, b->expert_out_bf16,
            b->route_packed_row, b->route_weight, b->hidden_bf16, x->rows, 0u, c->hidden);
    }
    else
    {
        e2 = Glm52Skl2_g5n_shared_down_finalize_add_mma_m64(
            c->hidden / 128u, (x->rows + 63u) / 64u, 1u, dsh, 1u, x->stream,
            b->weights->shared_down.weight, b->intermediate_bf16, b->expert_out_bf16,
            b->route_packed_row, b->route_weight, b->hidden_bf16, x->rows, 0u, c->hidden);
    }
    if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS)
    {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t GlmFastPath(const GlmMoeCtx *x, bool *done)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    const bool w2m = !b->row_exact && (b->single_sequence_rows || x->rows >= GLM_STREAM_EXPERT_W2_ROWS);
    const bool w2s = w2m && (uint64_t)x->packed * c->hidden * 2u > 16u * 1024u * 1024u;
    int32_t st = LM_LAUNCH_OK;
    *done = false;
    if (w2s)
    {
        st = GlmMoeSharedProjectC(b, x->rows, x->sms, x->stream);
        if (st != LM_LAUNCH_OK)
        {
            return st;
        }
    }
    st = GlmFastGateAct(x);
    if (st != LM_LAUNCH_OK)
    {
        return st;
    }
    if (w2s)
    {
        *done = true;
        return GlmSliceDown(x);
    }
    if (w2m)
    {
        const uint32_t tnt = c->hidden / 128u;
        const uint32_t tm = GlmSelectTileM(x->packed, c->experts);
        const SparkGpuError pe = Glm52Skl2_glm52_build_tile_prefix_32(
            1u, 1u, 1u, 0u, 1u, x->stream, b->group_row_offset,
            b->group_tile_prefix_w2, CudaStageTileShift(tm), tnt, c->experts);
        if (pe != SPARK_GPU_SUCCESS)
        {
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        }
        st = GlmMoeMmaW2LaunchSliceC(b, x->sms, tm, 0u, tnt, 1u, x->stream);
    }
    else
    {
        st = GlmExactDown(x) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    if (st != LM_LAUNCH_OK)
    {
        return st;
    }
    const uint32_t tail = GlmSharedTailKind(x);
    if (tail == 1u)
    {
        *done = true;
        return GlmSharedTileTail(x);
    }
    if (tail == 2u)
    {
        *done = true;
        return GlmSharedMmaTail(x);
    }
    return GlmMoeSharedProjectC(b, x->rows, x->sms, x->stream);
}

static inline int32_t GlmFallbackPath(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    int32_t st = GlmMoeSharedProjectC(b, x->rows, x->sms, x->stream);
    if (st == LM_LAUNCH_OK)
    {
        st = GlmExpertsProjectC(
            b, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->gate_up_bf16,
            x->rows, x->packed, 0u, c->hidden, b->expert_w1_rows, x->sms, x->stream);
    }
    if (st != LM_LAUNCH_OK)
    {
        return st;
    }
    if (b->expert_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16))
    {
        const SparkGpuError se = Glm52Skl2_glm52_silu_mul_packed128_256(
            (x->packed + 15u) / 16u, 1u, 1u, 0u, 1u, x->stream,
            b->gate_up_bf16, b->intermediate_bf16, x->packed);
        if (se != SPARK_GPU_SUCCESS)
        {
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        }
    }
    else
    {
        const SparkGpuError se = NormSkl2_lm_silu_mul_pdl_bf16x8(
            x->packed, 1u, 1u, 0u, 1u, x->stream,
            b->gate_up_bf16, b->intermediate_bf16, b->expert_intermediate, 0u);
        if (se != SPARK_GPU_SUCCESS)
        {
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        }
    }
    return GlmExpertsProjectC(
        b, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->expert_out_bf16,
        x->rows, x->packed, 1u, b->expert_intermediate, c->hidden, x->sms, x->stream);
}

#endif
