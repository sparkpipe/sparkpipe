#ifndef GLM5_NEXT_STAGE_MOE_HELPERS_H
#define GLM5_NEXT_STAGE_MOE_HELPERS_H

typedef struct Glm5nMoeCtx {
    uint32_t codec, packed, pw, fp8;
    const Glm5NextLayerBuffers *b;
    LmWeightFormat fmt;
} Glm5nMoeCtx;

static inline void gm_prefetch_shared(const Glm5NextLayerBuffers *b)
{
    LmWeightPrefetchNote(b->stream, b->w->shared_gate_up, (uint64_t)b->shared_gate_up_rows * G5N_HIDDEN * 2u);
    LmWeightPrefetchNote(b->stream, b->w->shared_down, (uint64_t)G5N_HIDDEN * b->shared_intermediate * 2u);
}

static inline int32_t gm_exact_up(const Glm5nMoeCtx *ctx)
{
    const Glm5NextLayerBuffers *b = ctx->b;
    SparkGpuError e = (ctx->fp8 ? Glm5NextSkl2_g5n_moe_exact_w1_act_fp8
        : Glm5NextSkl2_g5n_moe_exact_w1_act_bf16)(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u,
        b->stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16,
        b->group_row_offset, b->route_source_token, b->intermediate_bf16);
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gm_single_fast(const Glm5nMoeCtx *ctx)
{
    const Glm5NextLayerBuffers *b = ctx->b;
    uint32_t w1b = G5N_TOP_K * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
    SparkGpuError e1 = (ctx->fp8 ? Glm5NextSkl2_g5n_moe_b1_w1_act_fp8 : Glm5NextSkl2_g5n_moe_b1_w1_act_bf16)(
        w1b, 1u, 1u, 0u, 1u, b->stream, b->expert_w1_weight, b->expert_w1_scale,
        b->w->shared_gate_up, b->normed_bf16, b->route_expert,
        b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate);
    SparkGpuError e2 = (ctx->fp8 ? Glm5NextSkl2_g5n_moe_b1_w2_finalize_fp8
        : Glm5NextSkl2_g5n_moe_b1_w2_finalize_bf16)(G5N_HIDDEN / (ctx->fp8 ? 32u : 16u), 1u, 1u, 0u, 1u,
        b->stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16,
        b->gate_up_bf16, b->route_expert, b->route_weight, b->attention_out_bf16);
    if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline int32_t gm_small_fast(const Glm5nMoeCtx *ctx)
{
    const Glm5NextLayerBuffers *b = ctx->b;
    int32_t st = gm_exact_up(ctx);
    SparkGpuError e2 = (b->rows <= 4u ? Glm5NextSkl2_g5n_shared_w1_act_tile_r4
        : Glm5NextSkl2_g5n_shared_w1_act_tile_r8)(b->shared_intermediate / 2u, 1u, 1u, 0u, 1u, b->stream,
        b->w->shared_gate_up, b->normed_bf16, b->gate_up_bf16, b->rows);
    SparkGpuError e3 = (ctx->fp8 ? Glm5NextSkl2_g5n_moe_small_w2_finalize_fp8
        : Glm5NextSkl2_g5n_moe_small_w2_finalize_bf16)(G5N_HIDDEN / (ctx->fp8 ? 32u : 16u), b->rows,
        1u, 0u, 1u, b->stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down,
        b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row,
        b->route_weight, b->attention_out_bf16);
    if (st != LM_LAUNCH_OK || e2 != SPARK_GPU_SUCCESS || e3 != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline int32_t gm_mma_up(const Glm5nMoeCtx *ctx, uint32_t mean)
{
    static const uint32_t kw1[2][3] = {
        {GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m16, GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m32,
         GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m64},
        {GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m16, GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m32,
         GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m64}
    };
    const Glm5NextLayerBuffers *b = ctx->b;
    uint32_t shift = 4u + (uint32_t)(mean > 6u) + (uint32_t)(mean > 12u), tm = 1u << shift;
    uint32_t sh = 3u * (tm * (ctx->fp8 ? 256u : 128u) + 16384u);
    const SparkGpuArg args[7] = {
        SparkGpuArgP(b->expert_w1_weight), SparkGpuArgP(ctx->fp8 ? b->expert_w1_scale : b->expert_w1_weight),
        SparkGpuArgP(b->normed_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w1),
        SparkGpuArgP(b->route_source_token), SparkGpuArgP(b->intermediate_bf16)
    };
    if (GN_K1(Glm5NextSkl2_g5n_build_tile_prefix_32, 1u, b->stream,
            b->group_row_offset, b->group_tile_prefix_w1, shift, 2u) != SPARK_GPU_SUCCESS ||
        Glm5NextSkl2LaunchArgs(kw1[ctx->fp8][shift - 4u], CudaStagePersistentBlocks(b->sms, sh), 1u, 1u,
            (ctx->fp8 == 0u && tm == 16u) ? 128u : 256u, 1u, sh, b->stream,
            ctx->fp8 ? args : args + 1, ctx->fp8 ? 7u : 6u) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline int32_t gm_mma_down(const Glm5nMoeCtx *ctx, uint32_t mean)
{
    const Glm5NextLayerBuffers *b = ctx->b;
    uint32_t shift = 4u + (uint32_t)(mean > 4u) + (uint32_t)(mean > 8u) + (uint32_t)(mean > 16u);
    uint32_t nt = G5N_HIDDEN / 128u;
    if (GN_K1(Glm5NextSkl2_g5n_build_tile_prefix_32, 1u, b->stream,
        b->group_row_offset, b->group_tile_prefix_w2, shift, nt) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_moe_mma_down(b, ctx->fp8, 1u << shift, nt, 1u);
}

static inline int32_t gm_exact_down(const Glm5nMoeCtx *ctx)
{
    const Glm5NextLayerBuffers *b = ctx->b;
    SparkGpuError e = (ctx->fp8 ? Glm5NextSkl2_g5n_moe_exact_w2_fp8 : Glm5NextSkl2_g5n_moe_exact_w2_bf16)(
        G5N_HIDDEN / (ctx->fp8 ? 64u : 32u), G5N_EXPERTS, 1u, 0u, 1u, b->stream,
        b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16);
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gm_shared_exact(const Glm5NextLayerBuffers *b)
{
    uint32_t rb = (b->rows + 7u) / 8u;
    if (GN_K2(Glm5NextSkl2_g5n_shared_w1_act_tile_r8, b->shared_intermediate / 2u, rb, b->stream,
            b->w->shared_gate_up, b->normed_bf16, b->intermediate_bf16, b->rows) != SPARK_GPU_SUCCESS ||
        GN_K2(Glm5NextSkl2_g5n_shared_down_finalize_exact_r8, G5N_HIDDEN / 16u, rb, b->stream,
            b->w->shared_down, b->intermediate_bf16, b->expert_out_bf16,
            b->route_packed_row, b->route_weight, b->attention_out_bf16, b->rows) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline int32_t gm_shared_mma(const Glm5NextLayerBuffers *b)
{
    int32_t st = gn_shared_mma_up(b, 0);
    if (st != LM_LAUNCH_OK)
        return st;
    uint32_t dm = b->rows <= 32u ? 32u : 64u;
    SparkGpuError e = (dm == 32u ? Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m32
        : Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m64)(G5N_HIDDEN / 128u, (b->rows + dm - 1u) / dm,
        1u, 2u * (dm * 128u + 16384u), 1u, b->stream, b->w->shared_down, b->intermediate_bf16,
        b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16,
        b->rows, 0u, G5N_HIDDEN);
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gm_clamped_act(const Glm5NextLayerBuffers *b, uint32_t count, uint32_t width)
{
    SparkGpuError e = (width == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16))
        ? GN_K1(Glm5NextSkl2_g5n_clamped_up_gate_packed128_256, (count + 15u) / 16u, b->stream,
            b->gate_up_bf16, b->intermediate_bf16, count)
        : GN_K1(NormSkl2_lm_clamped_up_gate_pdl, count, b->stream,
            b->gate_up_bf16, b->intermediate_bf16, width, (float)G5N_SWIGLU_LIMIT);
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gm_shared_tail(const Glm5NextLayerBuffers *b)
{
    int32_t st = gn_linear(b, b->normed_bf16, b->w->shared_gate_up, b->gate_up_bf16,
        GN_KN(G5N_HIDDEN, b->shared_gate_up_rows));
    if (st == LM_LAUNCH_OK)
        st = gm_clamped_act(b, b->rows, b->shared_intermediate);
    if (st == LM_LAUNCH_OK)
        st = gn_linear(b, b->intermediate_bf16, b->w->shared_down, b->shared_out_bf16,
            GN_KN(b->shared_intermediate, G5N_HIDDEN));
    if (st != LM_LAUNCH_OK)
        return st;
    return GN_K2(Glm5NextSkl2_g5n_moe_finalize_add_256, (G5N_HIDDEN / 8u + 255u) / 256u, b->rows, b->stream,
        b->expert_out_bf16, b->route_packed_row, b->route_weight,
        b->shared_out_bf16, b->attention_out_bf16, b->rows) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gm_large_fast(const Glm5nMoeCtx *ctx)
{
    const Glm5NextLayerBuffers *b = ctx->b;
    uint32_t mean = (ctx->packed + G5N_EXPERTS - 1u) / G5N_EXPERTS;
    int32_t st = gn_stream_experts(ctx->fmt, b, G5N_STREAM_EXPERT_ROWS) != 0u ? gm_mma_up(ctx, mean) : gm_exact_up(ctx);
    if (st == LM_LAUNCH_OK)
        st = gn_stream_experts(ctx->fmt, b, G5N_STREAM_EXPERT_W2_ROWS) != 0u
            ? gm_mma_down(ctx, mean) : gm_exact_down(ctx);
    if (st != LM_LAUNCH_OK)
        return st;
    if (!b->prefill_wave && (b->rows <= 16u || b->row_invariant != 0u))
        return gm_shared_exact(b);
    return (b->prefill_wave != 0u || (!b->row_invariant && b->rows > 16u)) ? gm_shared_mma(b) : gm_shared_tail(b);
}

static inline int32_t gm_gemm_step(const Glm5nMoeCtx *ctx, uint32_t d)
{
    static const char *const kTags[2] = {"w1", "w2"};
    const Glm5NextLayerBuffers *b = ctx->b;
    uint32_t idim = d != 0u ? b->expert_intermediate : G5N_HIDDEN, odim = d != 0u ? G5N_HIDDEN : b->expert_w1_rows;
    uint32_t thr = d != 0u ? G5N_STREAM_EXPERT_W2_ROWS : G5N_STREAM_EXPERT_ROWS;
    const void *wt = d != 0u ? b->expert_w2_weight : b->expert_w1_weight;
    const uint16_t *src = d != 0u ? b->intermediate_bf16 : b->normed_bf16;
    uint16_t *dst = d != 0u ? b->expert_out_bf16 : b->gate_up_bf16;
    LmScaleTensor sc = LmWeightCodecScaleTensorC(ctx->codec,
        d != 0u ? b->expert_w2_scale : b->expert_w1_scale, G5N_EXPERTS, odim, idim);
    const char *kind = "grouped skinny";
    int32_t st;
    if (gn_stream_experts(ctx->fmt, b, thr) != 0u) {
        kind = "grouped stream GEMM";
        st = LmStreamGemmGroupedC(ctx->fmt, wt, sc, src, dst, b->group_row_offset,
            d != 0u ? 0 : b->route_source_token, G5N_EXPERTS, ctx->packed, idim, odim, b->sms, b->stream);
    } else if (ctx->pw) {
        kind = "per-pair skinny";
        st = LmSkinnyExpertsC(ctx->fmt, wt, sc, src, dst, b->route_expert, b->route_packed_row,
            ctx->packed, G5N_TOP_K, d, idim, odim, b->stream);
    } else {
        st = LmSkinnyGroupedExpertsC(ctx->fmt, wt, sc, src, dst, b->group_row_offset,
            b->route_source_token, G5N_EXPERTS, ctx->packed, d, idim, odim, b->stream, b->row_invariant);
    }
    if (st == LM_LAUNCH_ERR_SHAPE)
        LM_LAUNCH_REFUSE("glm5 experts: %s refused %s for %u rows (%u pairs, %u x %u)\n",
            kind, kTags[d], b->rows, ctx->packed, odim, idim);
    return st;
}

static inline int32_t gm_generic_path(const Glm5nMoeCtx *ctx)
{
    int32_t st = gm_gemm_step(ctx, 0u);
    if (st == LM_LAUNCH_OK)
        st = gm_clamped_act(ctx->b, ctx->packed, ctx->b->expert_intermediate);
    if (st == LM_LAUNCH_OK)
        st = gm_gemm_step(ctx, 1u);
    return st != LM_LAUNCH_OK ? st : gm_shared_tail(ctx->b);
}

#endif
