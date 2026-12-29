#ifndef GLM52_STAGE_MOE_HELPERS_H
#define GLM52_STAGE_MOE_HELPERS_H

typedef struct GlmMoeCtx {
    const GlmBuffers *b;
    const GlmConfig *c;
    uint32_t rows, packed, sms, ci;
    SparkGpuStream stream;
    bool fp8, nv4;
} GlmMoeCtx;

static inline void gp_prefetch_shared(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    uint64_t lb = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 2u;
    LmWeightPrefetchNote(x->stream, b->weights->shared_gate_up.weight,
        (uint64_t)b->shared_gate_up_rows * c->hidden * lb);
    LmWeightPrefetchNote(x->stream, b->weights->shared_down.weight, (uint64_t)c->hidden * b->shared_intermediate * lb);
}

static inline SparkGpuError gp_exact_up(const GlmMoeCtx *x)
{
    static const uint32_t kIds[3] = {
        GLM52SKL2_glm52_moe_exact_w1_act_bf16, GLM52SKL2_glm52_moe_exact_w1_act_fp8,
        GLM52SKL2_glm52_moe_exact_w1_act_nvfp4
    };
    const GlmBuffers *b = x->b;
    const SparkGpuArg a[8] = {
        SparkGpuArgP(b->expert_w1_weight), SparkGpuArgP(b->expert_w1_scale), SparkGpuArgP(b->normed_bf16),
        SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->route_source_token), SparkGpuArgP(b->intermediate_bf16),
        SparkGpuArgU32(x->c->hidden), SparkGpuArgU32(x->c->experts)
    };
    return GLM_SKL(kIds[x->ci], b->expert_intermediate / 4u, x->c->experts, 128u, 0u, x->stream, a, x->nv4 ? 8u : 7u);
}

static inline SparkGpuError gp_exact_down(const GlmMoeCtx *x)
{
    static const uint32_t kIds[3] = {
        GLM52SKL2_glm52_moe_exact_w2_bf16, GLM52SKL2_glm52_moe_exact_w2_fp8, GLM52SKL2_glm52_moe_exact_w2_nvfp4
    };
    static const uint32_t kDiv[3] = {32u, 64u, 128u};
    const GlmBuffers *b = x->b;
    const SparkGpuArg a[7] = {
        SparkGpuArgP(b->expert_w2_weight), SparkGpuArgP(b->expert_w2_scale), SparkGpuArgP(b->intermediate_bf16),
        SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->expert_out_bf16),
        SparkGpuArgU32(x->c->hidden), SparkGpuArgU32(x->c->experts)
    };
    return GLM_SKL(kIds[x->ci], x->c->hidden / kDiv[x->ci], x->c->experts, 256u, 0u, x->stream, a, x->nv4 ? 7u : 6u);
}

static inline SparkGpuError gp_single_up(const GlmMoeCtx *x)
{
    static const uint32_t kIds[3] = {
        GLM52SKL2_glm52_moe_b1_w1_act_bf16, GLM52SKL2_glm52_moe_b1_w1_act_fp8, GLM52SKL2_glm52_moe_b1_w1_act_nvfp4
    };
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    uint32_t w1b = c->top_k * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
    SparkGpuArg a[10];
    uint32_t n = 0u;
    a[n++] = SparkGpuArgP(b->expert_w1_weight);
    a[n++] = SparkGpuArgP(b->expert_w1_scale);
    a[n++] = SparkGpuArgP(b->weights->shared_gate_up.weight);
    if (x->fp8)
        a[n++] = SparkGpuArgP(b->weights->shared_gate_up.scale);
    a[n++] = SparkGpuArgP(b->normed_bf16);
    a[n++] = SparkGpuArgP(b->route_expert);
    a[n++] = SparkGpuArgP(b->intermediate_bf16);
    a[n++] = SparkGpuArgP(b->gate_up_bf16);
    a[n++] = SparkGpuArgU32(b->expert_intermediate);
    a[n++] = SparkGpuArgU32(c->hidden);
    if (x->nv4)
        a[n++] = SparkGpuArgU32(c->experts);
    return GLM_SKL(kIds[x->ci], w1b, 1u, 256u, 0u, x->stream, a, n);
}

static inline SparkGpuError gp_down_fin(const GlmMoeCtx *x, uint32_t b1)
{
    static const uint32_t kIds[2][3] = {
        {GLM52SKL2_glm52_moe_small_w2_finalize_bf16, GLM52SKL2_glm52_moe_small_w2_finalize_fp8,
         GLM52SKL2_glm52_moe_small_w2_finalize_nvfp4},
        {GLM52SKL2_glm52_moe_b1_w2_finalize_bf16, GLM52SKL2_glm52_moe_b1_w2_finalize_fp8,
         GLM52SKL2_glm52_moe_b1_w2_finalize_nvfp4}
    };
    static const uint32_t kDiv[3] = {16u, 32u, 64u};
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    SparkGpuArg a[11];
    uint32_t n = 0u;
    a[n++] = SparkGpuArgP(b->expert_w2_weight);
    a[n++] = SparkGpuArgP(b->expert_w2_scale);
    a[n++] = SparkGpuArgP(b->weights->shared_down.weight);
    if (x->fp8)
        a[n++] = SparkGpuArgP(b->weights->shared_down.scale);
    a[n++] = SparkGpuArgP(b->intermediate_bf16);
    a[n++] = SparkGpuArgP(b->gate_up_bf16);
    a[n++] = SparkGpuArgP(b->route_expert);
    if (b1 == 0u)
        a[n++] = SparkGpuArgP(b->route_packed_row);
    a[n++] = SparkGpuArgP(b->route_weight);
    a[n++] = SparkGpuArgP(b->hidden_bf16);
    a[n++] = SparkGpuArgU32(c->hidden);
    if (x->nv4)
        a[n++] = SparkGpuArgU32(c->experts);
    return GLM_SKL(kIds[b1][x->ci], c->hidden / kDiv[x->ci], b1 ? 1u : x->rows, 256u, 0u, x->stream, a, n);
}

static inline SparkGpuError gp_shared_tile(const GlmBuffers *b, uint16_t *dst, uint32_t r8_bf16)
{
    static const uint32_t kIds[3] = {
        GLM52SKL2_glm52_shared_w1_act_tile_bf16_r4, GLM52SKL2_glm52_shared_w1_act_tile_bf16_r8,
        GLM52SKL2_glm52_shared_w1_act_tile_fp8_r4
    };
    const GlmConfig *c = b->cfg;
    uint32_t fp8 = (uint32_t)(c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3), r8 = (uint32_t)(!fp8 && r8_bf16);
    uint32_t rdiv = r8 ? 8u : 4u;
    const SparkGpuArg a[6] = {
        SparkGpuArgP(b->weights->shared_gate_up.weight),
        SparkGpuArgP(fp8 ? (const void *)b->weights->shared_gate_up.scale : b->weights->shared_gate_up.weight),
        SparkGpuArgP(b->normed_bf16), SparkGpuArgP(dst), SparkGpuArgU32(b->rows), SparkGpuArgU32(c->hidden)
    };
    return GLM_SKL(kIds[fp8 ? 2u : r8], b->shared_intermediate / 2u, (b->rows + rdiv - 1u) / rdiv,
        256u, 0u, b->stream, fp8 ? a : a + 1, fp8 ? 6u : 5u);
}

static inline SparkGpuError gp_shared_mma(const GlmBuffers *b)
{
    uint32_t tm = b->rows >= 512u ? 32u : 16u;
    return (tm == 32u ? Glm52Skl2_glm52_shared_mma_w1_act_m32 : Glm52Skl2_glm52_shared_mma_w1_act_m16)(
        2u, (b->rows + tm - 1u) / tm, 1u, 3u * (tm * 128u + 16384u), 1u, b->stream,
        b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, b->rows, b->cfg->hidden);
}

static inline int32_t gp_silu_pack(const GlmBuffers *b, uint32_t count, uint32_t width)
{
    SparkGpuError se = (width == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16))
        ? GLM_K1(Glm52Skl2_glm52_silu_mul_packed128_256, (count + 15u) / 16u, b->stream,
            b->gate_up_bf16, b->intermediate_bf16, count)
        : GLM_K1(NormSkl2_lm_silu_mul_pdl_bf16x8, count, b->stream,
            b->gate_up_bf16, b->intermediate_bf16, width, 0u);
    return se == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gp_fused_path(const GlmMoeCtx *x)
{
    gp_prefetch_shared(x);
    if (x->rows == 1u) {
        if (gp_single_up(x) != SPARK_GPU_SUCCESS || gp_down_fin(x, 1u) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        return LM_LAUNCH_OK;
    }
    if (gp_exact_up(x) != SPARK_GPU_SUCCESS || gp_shared_tile(x->b, x->b->gate_up_bf16, 0u) != SPARK_GPU_SUCCESS ||
        gp_down_fin(x, 0u) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline bool gp_fast_ready(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    bool codec_ok = x->fp8 || x->nv4 || c->expert_codec == SPARK_WEIGHT_CODEC_BF16;
    bool rows_ok = x->rows > 1u || b->single_sequence_rows != 0u || x->nv4;
    if (!codec_ok || c->hidden % 128u != 0u || !rows_ok || b->expert_intermediate != 128u)
        return false;
    return gp_expert_aligned(b, c);
}

static inline int32_t gp_fast_up(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    if (b->row_exact != 0u || (!b->single_sequence_rows && x->rows < glm_stream_w1_rows(x->c)))
        return gp_exact_up(x) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    int32_t st = glm_mma_w1_act(b, x->packed);
    if (st != LM_LAUNCH_ERR_SHAPE)
        return st;
    st = glm_experts_project(b, x->packed, 0u);
    return st != LM_LAUNCH_OK ? st : gp_silu_pack(b, x->packed, 128u);
}

static inline int32_t gp_slice_down(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    uint32_t tnt = c->hidden / 128u, tm = glm_select_tile_m(x->packed, c->experts), prev = 0u;
    uint32_t snt = (uint32_t)((12u * 1024u * 1024u) / ((uint64_t)x->packed * 256u));
    if (snt < 1u)
        snt = 1u;
    if (snt > tnt)
        snt = tnt;
    for (uint32_t ct = 0u; ct < tnt; ct += snt) {
        uint32_t cur = tnt - ct < snt ? tnt - ct : snt;
        if (cur != prev) {
            if (GLM_K1(Glm52Skl2_glm52_build_tile_prefix_32, 1u, x->stream, b->group_row_offset,
                b->group_tile_prefix_w2, CudaStageTileShift(tm), cur, c->experts) != SPARK_GPU_SUCCESS)
                SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
            prev = cur;
        }
        int32_t st = glm_mma_w2_slice(b, tm, ct, cur, 0u);
        if (st != LM_LAUNCH_OK)
            return st;
        if (GLM_K1(Glm52Skl2_glm52_moe_finalize_add_slice_128, (x->rows + 3u) / 4u, x->stream,
            b->expert_out_bf16, b->route_packed_row, b->route_weight,
            b->shared_out_bf16, b->hidden_bf16, x->rows, ct * 128u, cur * 128u, c->hidden) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline uint32_t gp_tail_kind(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    bool bf16 = c->linear_codec == SPARK_WEIGHT_CODEC_BF16, fp8 = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3;
    if ((!bf16 && !fp8) || c->hidden % 128u != 0u)
        return 0u;
    if (c->hidden / 16u < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES || c->top_k != 8u || b->shared_intermediate != 128u)
        return 0u;
    if (!gp_shared_ok(b, c))
        return 0u;
    if (!b->single_sequence_rows && (x->rows <= (fp8 ? 64u : 16u) || b->row_exact != 0u))
        return 1u;
    return (bf16 && (b->single_sequence_rows != 0u || (!b->row_exact && x->rows > 16u))) ? 2u : 0u;
}

static inline int32_t gp_tile_tail(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    uint32_t fp8 = (uint32_t)(c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3);
    gp_prefetch_shared(x);
    if (gp_shared_tile(b, b->intermediate_bf16, 1u) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    const SparkGpuArg a[9] = {
        SparkGpuArgP(b->weights->shared_down.weight),
        SparkGpuArgP(fp8 ? (const void *)b->weights->shared_down.scale : b->weights->shared_down.weight),
        SparkGpuArgP(b->intermediate_bf16), SparkGpuArgP(b->expert_out_bf16), SparkGpuArgP(b->route_packed_row),
        SparkGpuArgP(b->route_weight), SparkGpuArgP(b->hidden_bf16),
        SparkGpuArgU32(x->rows), SparkGpuArgU32(c->hidden)
    };
    uint32_t kid = fp8 ? GLM52SKL2_glm52_shared_down_finalize_fp8_r8
        : GLM52SKL2_glm52_shared_down_finalize_exact_r8;
    return GLM_SKL_OPT(kid, c->hidden / (fp8 ? 32u : 16u), (x->rows + 7u) / 8u, 256u, 0u, x->stream, a, 9u, fp8);
}

static inline int32_t gp_mma_tail(const GlmMoeCtx *x)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    uint32_t dm = x->rows <= 32u ? 32u : 64u;
    gp_prefetch_shared(x);
    SparkGpuError e1 = gp_shared_mma(b);
    SparkGpuError e2 = (dm == 32u ? Glm52Skl2_g5n_shared_down_finalize_add_mma_m32
        : Glm52Skl2_g5n_shared_down_finalize_add_mma_m64)(c->hidden / 128u, (x->rows + dm - 1u) / dm,
        1u, 2u * (dm * 128u + 16384u), 1u, x->stream, b->weights->shared_down.weight, b->intermediate_bf16,
        b->expert_out_bf16, b->route_packed_row, b->route_weight, b->hidden_bf16, x->rows, 0u, c->hidden);
    if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline bool gp_shared_shape_ok(const GlmBuffers *b)
{
    const GlmConfig *c = b->cfg;
    bool codec_ok = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16;
    if (!codec_ok || c->hidden % 128u != 0u || b->shared_intermediate != 128u)
        return false;
    return LmIsAligned16(b->intermediate_bf16);
}

static inline int32_t gp_shared_project(const GlmBuffers *b)
{
    const GlmConfig *c = b->cfg;
    bool bf16 = c->linear_codec == SPARK_WEIGHT_CODEC_BF16, sh_ok = gp_shared_shape_ok(b);
    bool tile_r = !b->single_sequence_rows && (b->rows <= 16u || b->row_exact != 0u);
    if (sh_ok && c->hidden / 16u >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES && tile_r && gp_shared_up_ok(b, c)) {
        LmWeightPrefetchNote(b->stream, b->weights->shared_gate_up.weight,
            (uint64_t)b->shared_gate_up_rows * c->hidden * (bf16 ? 2u : 1u));
        if (gp_shared_tile(b, b->intermediate_bf16, (uint32_t)(b->rows > 4u)) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        return glm_linear(b, b->intermediate_bf16, b->weights->shared_down, b->shared_out_bf16,
            GLM_KN(b->shared_intermediate, c->hidden));
    }
    bool mma_r = b->single_sequence_rows != 0u || (!b->row_exact && b->rows >= 32u);
    if (bf16 && sh_ok && mma_r && gp_shared_up_ok(b, c)) {
        if (gp_shared_mma(b) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        return glm_linear(b, b->intermediate_bf16, b->weights->shared_down, b->shared_out_bf16,
            GLM_KN(b->shared_intermediate, c->hidden));
    }
    GlmBuffers sb = *b;
    if (!bf16 && !b->row_exact && b->rows >= 16u)
        sb.single_sequence_rows = 1u;
    int32_t st = glm_linear(&sb, b->normed_bf16, b->weights->shared_gate_up, b->gate_up_bf16,
        GLM_KN(c->hidden, b->shared_gate_up_rows));
    if (st == LM_LAUNCH_OK)
        st = gp_silu_pack(b, b->rows, b->shared_intermediate);
    return st != LM_LAUNCH_OK ? st
        : glm_linear(b, b->intermediate_bf16, b->weights->shared_down, b->shared_out_bf16,
            GLM_KN(b->shared_intermediate, c->hidden));
}

static inline int32_t gp_fast_path(const GlmMoeCtx *x, bool *done)
{
    const GlmBuffers *b = x->b;
    const GlmConfig *c = x->c;
    bool w2m = !b->row_exact && (b->single_sequence_rows != 0u || x->rows >= GLM_STREAM_EXPERT_W2_ROWS);
    bool w2s = w2m && (uint64_t)x->packed * c->hidden * 2u > 16u * 1024u * 1024u;
    int32_t st = w2s ? gp_shared_project(b) : LM_LAUNCH_OK;
    *done = false;
    if (st == LM_LAUNCH_OK)
        st = gp_fast_up(x);
    if (st != LM_LAUNCH_OK)
        return st;
    if (w2s) {
        *done = true;
        return gp_slice_down(x);
    }
    if (w2m) {
        uint32_t tnt = c->hidden / 128u;
        uint32_t tm = glm_select_tile_m(x->packed, c->experts);
        if (GLM_K1(Glm52Skl2_glm52_build_tile_prefix_32, 1u, x->stream, b->group_row_offset,
            b->group_tile_prefix_w2, CudaStageTileShift(tm), tnt, c->experts) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        st = glm_mma_w2_slice(b, tm, 0u, tnt, 1u);
    } else {
        st = gp_exact_down(x) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    if (st != LM_LAUNCH_OK)
        return st;
    uint32_t tail = gp_tail_kind(x);
    if (tail != 0u) {
        *done = true;
        return tail == 1u ? gp_tile_tail(x) : gp_mma_tail(x);
    }
    return gp_shared_project(b);
}

static inline int32_t gp_fallback_path(const GlmMoeCtx *x)
{
    int32_t st = gp_shared_project(x->b);
    if (st == LM_LAUNCH_OK)
        st = glm_experts_project(x->b, x->packed, 0u);
    if (st == LM_LAUNCH_OK)
        st = gp_silu_pack(x->b, x->packed, x->b->expert_intermediate);
    return st != LM_LAUNCH_OK ? st : glm_experts_project(x->b, x->packed, 1u);
}

static inline int32_t glm_moe_experts(const GlmBuffers *b, uint32_t packed)
{
    const GlmConfig *c = b->cfg;
    GlmMoeCtx ctx = {
        b, c, b->rows, packed, b->sms, glm_codec_idx(c->expert_codec), b->stream,
        c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3,
        c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1
    };
    if (glm_moe_fused_ready(b) != 0u)
        return gp_fused_path(&ctx);
    bool done = false;
    int32_t st = gp_fast_ready(&ctx) ? gp_fast_path(&ctx, &done) : gp_fallback_path(&ctx);
    if (done || st != LM_LAUNCH_OK)
        return st;
    uint32_t fin_gx = (c->hidden / LM_MOE_FINALIZE_ADD_ELEMENTS + 127u) / 128u;
    return GLM_K2(Glm52Skl2_glm52_moe_finalize_add_128, fin_gx, b->rows, b->stream, b->expert_out_bf16,
        b->route_packed_row, b->route_weight, b->shared_out_bf16, b->hidden_bf16, b->rows, c->hidden) ==
        SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#endif
