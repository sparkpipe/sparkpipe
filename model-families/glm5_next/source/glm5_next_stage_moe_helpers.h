#ifndef GLM5_NEXT_STAGE_MOE_HELPERS_H
#define GLM5_NEXT_STAGE_MOE_HELPERS_H

typedef struct Glm5nMoeCtx {
    uint32_t codec;
    const Glm5NextLayerBuffers *b;
    uint32_t rows;
    uint32_t sms;
    SparkGpuStream stream;
    LmWeightFormat fmt;
    uint32_t scale_enc;
    uint32_t packed;
    uint32_t pw;
    uint32_t fp8;
    uint32_t fa;
} Glm5nMoeCtx;

static inline uint32_t gm_inputs_ok(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    if (!b->expert_w1_weight || !b->expert_w2_weight) {
        return 0u;
    }
    if (ctx->scale_enc != LM_SCALE_ENCODING_NONE) {
        if (!b->expert_w1_scale || !b->expert_w2_scale) {
            return 0u;
        }
    }
    return 1u;
}

static inline uint32_t gm_fast_aligned(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    uint32_t w1_ok;
    if (b->expert_intermediate != 128u || b->shared_intermediate != 128u) {
        return 0u;
    }
    w1_ok = ctx->fp8 ? LmIsAligned16(b->expert_w1_weight) : LmIsAligned32(b->expert_w1_weight);
    if (!w1_ok || !LmIsAligned16(b->expert_w2_weight)) {
        return 0u;
    }
    if (!LmIsAligned32(b->w->shared_gate_up) || !LmIsAligned16(b->w->shared_down)) {
        return 0u;
    }
    return LmIsAligned32(b->normed_bf16) ? 1u : 0u;
}

static inline void gm_prefetch_shared(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    uint64_t up_bytes = (uint64_t)b->shared_gate_up_rows * G5N_HIDDEN * sizeof(uint16_t);
    uint64_t dn_bytes = (uint64_t)G5N_HIDDEN * b->shared_intermediate * sizeof(uint16_t);
    LmWeightPrefetchNote(ctx->stream, b->w->shared_gate_up, up_bytes);
    LmWeightPrefetchNote(ctx->stream, b->w->shared_down, dn_bytes);
}

static inline int32_t gm_exact_up(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    SparkGpuError err;
    if (ctx->fp8) {
        err = Glm5NextSkl2_g5n_moe_exact_w1_act_fp8(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u,
            ctx->stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16,
            b->group_row_offset, b->route_source_token, b->intermediate_bf16);
    } else {
        err = Glm5NextSkl2_g5n_moe_exact_w1_act_bf16(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u,
            ctx->stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16,
            b->group_row_offset, b->route_source_token, b->intermediate_bf16);
    }
    return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gm_single_fast(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    const uint32_t w1b = G5N_TOP_K * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
    SparkGpuError e1;
    SparkGpuError e2;
    if (ctx->fp8) {
        e1 = Glm5NextSkl2_g5n_moe_b1_w1_act_fp8(w1b, 1u, 1u, 0u, 1u, ctx->stream, b->expert_w1_weight,
            b->expert_w1_scale, b->w->shared_gate_up, b->normed_bf16, b->route_expert,
            b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate);
        e2 = Glm5NextSkl2_g5n_moe_b1_w2_finalize_fp8(G5N_HIDDEN / 32u, 1u, 1u, 0u, 1u, ctx->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16,
            b->gate_up_bf16, b->route_expert, b->route_weight, b->attention_out_bf16);
    } else {
        e1 = Glm5NextSkl2_g5n_moe_b1_w1_act_bf16(w1b, 1u, 1u, 0u, 1u, ctx->stream, b->expert_w1_weight,
            b->expert_w1_scale, b->w->shared_gate_up, b->normed_bf16, b->route_expert,
            b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate);
        e2 = Glm5NextSkl2_g5n_moe_b1_w2_finalize_bf16(G5N_HIDDEN / 16u, 1u, 1u, 0u, 1u, ctx->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16,
            b->gate_up_bf16, b->route_expert, b->route_weight, b->attention_out_bf16);
    }
    if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t gm_small_fast(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    const uint32_t sh_blk = b->shared_intermediate / 2u;
    int32_t st = gm_exact_up(ctx);
    SparkGpuError e2;
    SparkGpuError e3;
    e2 = ctx->rows <= 4u
        ? Glm5NextSkl2_g5n_shared_w1_act_tile_r4(sh_blk, 1u, 1u, 0u, 1u, ctx->stream,
            b->w->shared_gate_up, b->normed_bf16, b->gate_up_bf16, ctx->rows)
        : Glm5NextSkl2_g5n_shared_w1_act_tile_r8(sh_blk, 1u, 1u, 0u, 1u, ctx->stream,
            b->w->shared_gate_up, b->normed_bf16, b->gate_up_bf16, ctx->rows);
    if (ctx->fp8) {
        e3 = Glm5NextSkl2_g5n_moe_small_w2_finalize_fp8(G5N_HIDDEN / 32u, ctx->rows, 1u, 0u, 1u, ctx->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16,
            b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->attention_out_bf16);
    } else {
        e3 = Glm5NextSkl2_g5n_moe_small_w2_finalize_bf16(G5N_HIDDEN / 16u, ctx->rows, 1u, 0u, 1u, ctx->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16,
            b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->attention_out_bf16);
    }
    if (st != LM_LAUNCH_OK || e2 != SPARK_GPU_SUCCESS || e3 != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline uint32_t gm_tile_up(uint32_t mean) {
    if (mean > 12u) {
        return 64u;
    }
    return mean > 6u ? 32u : 16u;
}

static inline uint32_t gm_tile_down(uint32_t mean) {
    if (mean > 16u) {
        return 128u;
    }
    if (mean > 8u) {
        return 64u;
    }
    return mean > 4u ? 32u : 16u;
}

static inline int32_t gm_mma_up(const Glm5nMoeCtx *ctx, uint32_t mean) {
    static const uint32_t kw1[2][3] = {
        { GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m16,
          GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m32,
          GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m64 },
        { GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m16,
          GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m32,
          GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m64 }
    };
    const Glm5NextLayerBuffers *b = ctx->b;
    const uint32_t tm = gm_tile_up(mean);
    const uint32_t shift = CudaStageTileShift(tm);
    const uint32_t sh = 3u * (tm * (ctx->fp8 ? 256u : 128u) + 16384u);
    const uint32_t blocks = CudaStagePersistentBlocks(ctx->sms, sh);
    const uint32_t threads = (!ctx->fp8 && tm == 16u) ? 128u : 256u;
    SparkGpuArg args[7];
    uint32_t nargs;
    if (Glm5NextSkl2_g5n_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, ctx->stream,
            b->group_row_offset, b->group_tile_prefix_w1, shift, 2u) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    args[0] = SparkGpuArgP(b->expert_w1_weight);
    nargs = 1u;
    if (ctx->fp8) {
        args[nargs++] = SparkGpuArgP(b->expert_w1_scale);
    }
    args[nargs++] = SparkGpuArgP(b->normed_bf16);
    args[nargs++] = SparkGpuArgP(b->group_row_offset);
    args[nargs++] = SparkGpuArgP(b->group_tile_prefix_w1);
    args[nargs++] = SparkGpuArgP(b->route_source_token);
    args[nargs++] = SparkGpuArgP(b->intermediate_bf16);
    if (Glm5NextSkl2LaunchArgs(kw1[ctx->fp8][shift - 4u], blocks, 1u, 1u, threads, 1u,
            sh, ctx->stream, args, nargs) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t gm_mma_down(const Glm5nMoeCtx *ctx, uint32_t mean) {
    const Glm5NextLayerBuffers *b = ctx->b;
    const uint32_t tm = gm_tile_down(mean);
    const uint32_t nt = G5N_HIDDEN / 128u;
    const uint32_t sh = 2u * (tm * (ctx->fp8 ? 256u : 128u) + 16384u);
    if (Glm5NextSkl2_g5n_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, ctx->stream,
            b->group_row_offset, b->group_tile_prefix_w2, CudaStageTileShift(tm), nt) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return Glm5NextMoeMmaW2Call(ctx->fp8, tm, CudaStagePersistentBlocks(ctx->sms, sh),
        sh, b, 0u, nt, 1u, ctx->stream);
}

static inline int32_t gm_exact_down(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    SparkGpuError err;
    if (ctx->fp8) {
        err = Glm5NextSkl2_g5n_moe_exact_w2_fp8(G5N_HIDDEN / 64u, G5N_EXPERTS, 1u, 0u, 1u, ctx->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16,
            b->group_row_offset, b->expert_out_bf16);
    } else {
        err = Glm5NextSkl2_g5n_moe_exact_w2_bf16(G5N_HIDDEN / 32u, G5N_EXPERTS, 1u, 0u, 1u, ctx->stream,
            b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16,
            b->group_row_offset, b->expert_out_bf16);
    }
    return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gm_shared_exact(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    const uint32_t row_blk = (ctx->rows + 7u) / 8u;
    SparkGpuError e1;
    SparkGpuError e2;
    e1 = Glm5NextSkl2_g5n_shared_w1_act_tile_r8(b->shared_intermediate / 2u, row_blk, 1u, 0u, 1u,
        ctx->stream, b->w->shared_gate_up, b->normed_bf16, b->intermediate_bf16, ctx->rows);
    e2 = Glm5NextSkl2_g5n_shared_down_finalize_exact_r8(G5N_HIDDEN / 16u, row_blk, 1u, 0u, 1u,
        ctx->stream, b->w->shared_down, b->intermediate_bf16, b->expert_out_bf16,
        b->route_packed_row, b->route_weight, b->attention_out_bf16, ctx->rows);
    if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t gm_shared_mma(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    SparkGpuError err;
    int32_t st = Glm5NextSharedMmaW1ActLaunch(b, ctx->rows, ctx->stream, 0);
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    if (ctx->rows <= 32u) {
        err = Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m32(G5N_HIDDEN / 128u, (ctx->rows + 31u) / 32u,
            1u, 2u * (32u * 128u + 16384u), 1u, ctx->stream, b->w->shared_down, b->intermediate_bf16,
            b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16,
            ctx->rows, 0u, G5N_HIDDEN);
    } else {
        err = Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m64(G5N_HIDDEN / 128u, (ctx->rows + 63u) / 64u,
            1u, 2u * (64u * 128u + 16384u), 1u, ctx->stream, b->w->shared_down, b->intermediate_bf16,
            b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16,
            ctx->rows, 0u, G5N_HIDDEN);
    }
    if (err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t gm_clamped_act(const Glm5nMoeCtx *ctx, uint32_t count, uint32_t width) {
    const Glm5NextLayerBuffers *b = ctx->b;
    SparkGpuError err;
    if (width == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16)) {
        err = Glm5NextSkl2_g5n_clamped_up_gate_packed128_256((count + 15u) / 16u, 1u, 1u, 0u, 1u,
            ctx->stream, b->gate_up_bf16, b->intermediate_bf16, count);
    } else {
        err = NormSkl2_lm_clamped_up_gate_pdl(count, 1u, 1u, 0u, 1u, ctx->stream,
            b->gate_up_bf16, b->intermediate_bf16, width, (float)G5N_SWIGLU_LIMIT);
    }
    if (err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t gm_shared_tail(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    int32_t st;
    SparkGpuError err;
    st = Glm5NextLinear(b, b->normed_bf16, b->w->shared_gate_up, b->gate_up_bf16,
        ctx->rows, G5N_HIDDEN, b->shared_gate_up_rows, ctx->sms, ctx->stream);
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    st = gm_clamped_act(ctx, ctx->rows, b->shared_intermediate);
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    st = Glm5NextLinear(b, b->intermediate_bf16, b->w->shared_down, b->shared_out_bf16,
        ctx->rows, b->shared_intermediate, G5N_HIDDEN, ctx->sms, ctx->stream);
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    err = Glm5NextSkl2_g5n_moe_finalize_add_256((G5N_HIDDEN / 8u + 255u) / 256u, ctx->rows, 1u, 0u, 1u,
        ctx->stream, b->expert_out_bf16, b->route_packed_row, b->route_weight,
        b->shared_out_bf16, b->attention_out_bf16, ctx->rows);
    if (err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return LM_LAUNCH_OK;
}

static inline int32_t gm_large_fast(const Glm5nMoeCtx *ctx) {
    const Glm5NextLayerBuffers *b = ctx->b;
    const uint32_t mean = (ctx->packed + G5N_EXPERTS - 1u) / G5N_EXPERTS;
    int32_t st;
    if (Glm5NextStreamExpertsC(ctx->fmt, b, ctx->rows, G5N_STREAM_EXPERT_ROWS)) {
        st = gm_mma_up(ctx, mean);
    } else {
        st = gm_exact_up(ctx);
    }
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    if (Glm5NextStreamExpertsC(ctx->fmt, b, ctx->rows, G5N_STREAM_EXPERT_W2_ROWS)) {
        st = gm_mma_down(ctx, mean);
    } else {
        st = gm_exact_down(ctx);
    }
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    if (!b->prefill_wave && (ctx->rows <= 16u || b->row_invariant)) {
        return gm_shared_exact(ctx);
    }
    if (b->prefill_wave || (!b->row_invariant && ctx->rows > 16u)) {
        return gm_shared_mma(ctx);
    }
    return gm_shared_tail(ctx);
}

static inline uint32_t gm_try_fast(Glm5nMoeCtx *ctx, int32_t *status_out) {
    const Glm5NextLayerBuffers *b = ctx->b;
    uint32_t small_lim;
    if (ctx->codec != SPARK_WEIGHT_CODEC_FP8_E4M3 && ctx->codec != SPARK_WEIGHT_CODEC_BF16) {
        return 0u;
    }
    ctx->fp8 = ctx->codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
    small_lim = ctx->fp8 ? 8u : 4u;
    ctx->fa = gm_fast_aligned(ctx);
    if (!ctx->fa) {
        return 0u;
    }
    gm_prefetch_shared(ctx);
    if (!b->prefill_wave && ctx->rows == 1u) {
        *status_out = gm_single_fast(ctx);
        return 1u;
    }
    if (!b->prefill_wave && ctx->rows >= 2u && ctx->rows <= small_lim) {
        *status_out = gm_small_fast(ctx);
        return 1u;
    }
    if (LmIsAligned16(b->intermediate_bf16) && LmIsAligned16(b->expert_out_bf16)) {
        *status_out = gm_large_fast(ctx);
        return 1u;
    }
    return 0u;
}

typedef struct GmGemmDesc {
    uint32_t is_down;
    uint32_t in_dim;
    uint32_t out_dim;
    const void *wt;
    const void *src;
    void *dst;
    LmScaleTensor sc;
    const char *tag;
} GmGemmDesc;

static inline GmGemmDesc gm_make_desc(const Glm5nMoeCtx *ctx, uint32_t is_down) {
    const Glm5NextLayerBuffers *b = ctx->b;
    GmGemmDesc d;
    d.is_down = is_down;
    d.in_dim = is_down ? b->expert_intermediate : G5N_HIDDEN;
    d.out_dim = is_down ? G5N_HIDDEN : b->expert_w1_rows;
    d.wt = is_down ? b->expert_w2_weight : b->expert_w1_weight;
    d.src = is_down ? b->intermediate_bf16 : b->normed_bf16;
    d.dst = is_down ? b->expert_out_bf16 : b->gate_up_bf16;
    d.tag = is_down ? "w2" : "w1";
    d.sc = LmWeightCodecScaleTensorC(ctx->codec,
        is_down ? b->expert_w2_scale : b->expert_w1_scale, G5N_EXPERTS, d.out_dim, d.in_dim);
    return d;
}

static inline int32_t gm_gemm_step(const Glm5nMoeCtx *ctx, uint32_t is_down) {
    const Glm5NextLayerBuffers *b = ctx->b;
    const GmGemmDesc d = gm_make_desc(ctx, is_down);
    const uint32_t thresh = is_down ? G5N_STREAM_EXPERT_W2_ROWS : G5N_STREAM_EXPERT_ROWS;
    const uint32_t *tok = is_down ? 0 : b->route_source_token;
    int32_t st;
    if (Glm5NextStreamExpertsC(ctx->fmt, b, ctx->rows, thresh)) {
        st = LmStreamGemmGroupedC(ctx->fmt, d.wt, d.sc, d.src, d.dst, b->group_row_offset, tok,
            G5N_EXPERTS, ctx->packed, d.in_dim, d.out_dim, ctx->sms, ctx->stream);
        if (st == LM_LAUNCH_ERR_SHAPE) {
            G5N_EXPERTS_REFUSE("grouped stream GEMM", d.tag, ctx->rows, ctx->packed, d.out_dim, d.in_dim);
        }
        return st;
    }
    if (ctx->pw) {
        st = LmSkinnyExpertsC(ctx->fmt, d.wt, d.sc, d.src, d.dst, b->route_expert, b->route_packed_row,
            ctx->packed, G5N_TOP_K, is_down, d.in_dim, d.out_dim, ctx->stream);
    } else {
        st = LmSkinnyGroupedExpertsC(ctx->fmt, d.wt, d.sc, d.src, d.dst, b->group_row_offset,
            b->route_source_token, G5N_EXPERTS, ctx->packed, is_down, d.in_dim, d.out_dim,
            ctx->stream, b->row_invariant);
    }
    if (st == LM_LAUNCH_ERR_SHAPE) {
        G5N_EXPERTS_REFUSE(ctx->pw ? "per-pair skinny" : "grouped skinny", d.tag,
            ctx->rows, ctx->packed, d.out_dim, d.in_dim);
    }
    return st;
}

static inline int32_t gm_generic_path(const Glm5nMoeCtx *ctx) {
    int32_t st = gm_gemm_step(ctx, 0u);
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    st = gm_clamped_act(ctx, ctx->packed, ctx->b->expert_intermediate);
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    st = gm_gemm_step(ctx, 1u);
    if (st != LM_LAUNCH_OK) {
        return st;
    }
    return gm_shared_tail(ctx);
}

#endif
