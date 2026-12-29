#pragma once

static inline uint32_t glm_rope_flags(const GlmConfig *c)
{
    return (uint32_t)(c->index_pairing == LM_ROPE_HALF_SPLIT) | (glm_rope_table(c) << 1u) |
        ((uint32_t)(c->rope_rounded_terms != 0u) << 2u);
}

static inline int32_t glm_indexer_keys(const GlmBuffers *b, uint32_t ik_done)
{
    const GlmConfig *c = b->cfg;
    const uint32_t *sl = b->slots ? b->slots : b->positions;
    if (ik_done == 0u) {
        int32_t st = glm_linear(b, b->normed_bf16, b->weights->index_k, b->index_key_bf16,
            GLM_KN(c->hidden, c->index_dim));
        if (st != LM_LAUNCH_OK)
            return st;
    }
    bool al = LmIsAligned16(b->index_key_bf16) && LmIsAligned16(b->weights->index_norm_weight) &&
        LmIsAligned16(b->weights->index_norm_bias);
    if (c->index_dim == 128u && c->rope == 64u && al)
        return GLM_K1(Glm52Skl2_glm52_index_key_norm_rope_store_32, b->rows, b->stream,
            b->index_key_bf16, b->weights->index_norm_weight, b->weights->index_norm_bias,
            b->positions, b->rope_table, &b->index_shard, b->sequence_of_row, sl,
            log2f(c->rope_theta), c->index_epsilon, glm_rope_flags(c)) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    uint32_t prec = c->rope_rounded_terms != 0u ? LM_ROPE_ROUNDED_TERMS : LM_ROPE_FP32;
    if (GLM_K1(NormSkl2_lm_layer_norm_bf16_pdl, b->rows, b->stream, b->index_key_bf16,
            b->weights->index_norm_weight, b->weights->index_norm_bias, b->index_key_bf16,
            c->index_dim, c->index_dim, c->index_epsilon) != SPARK_GPU_SUCCESS ||
        LmRopeLaunchC(c->index_pairing, glm_rope_table(c), prec, b->index_key_bf16, b->positions,
            b->rows, c->index_dim, 0u, c->rope, c->rope_theta, b->rope_table, b->stream) != SPARK_GPU_SUCCESS ||
        LmKvShardStoreLaunchC(b->index_shard, b->index_key_bf16, b->sequence_of_row, sl, b->rows,
            c->index_dim, GLM_PAGE_SLOTS, glm_index_page_bytes(c), glm_index_slot_bytes(c), b->stream) !=
            SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return glm_launched();
}

static inline int32_t glm_idx_q_fast(const GlmBuffers *b, uint32_t iq, uint32_t dl, uint32_t fp8)
{
    static const uint32_t kIds[2][2] = {
        {GLM52SKL2_g5n_index_q_mma_skip_32x64, GLM52SKL2_glm52_index_q_mma_skip_fp8_32x64},
        {GLM52SKL2_g5n_index_q_exact_skip_128, GLM52SKL2_glm52_index_q_exact_skip_fp8_128}
    };
    const GlmConfig *c = b->cfg;
    uint32_t ex = (uint32_t)(!b->single_sequence_rows && (b->rows <= 16u || b->row_exact != 0u));
    LmWeightPrefetchNote(b->stream, b->weights->index_q.weight, (uint64_t)iq * c->query_a * (fp8 ? 1u : 2u));
    const SparkGpuArg a[11] = {
        SparkGpuArgP(b->weights->index_q.weight),
        SparkGpuArgP(fp8 ? (const void *)b->weights->index_q.scale : b->weights->index_q.weight),
        SparkGpuArgP(b->q_compressed_bf16), SparkGpuArgP(b->index_query_bf16),
        SparkGpuArgP(b->sequence_of_row), SparkGpuArgP(b->context_length), SparkGpuArgP(b->row_positions),
        SparkGpuArgU32(b->rows), SparkGpuArgU32(c->query_a), SparkGpuArgU32(iq), SparkGpuArgU32(dl)
    };
    uint32_t gx = ex ? iq / 8u : iq / 64u;
    uint32_t gy = ex ? (b->rows + 7u) / 8u : (b->rows + 31u) / 32u;
    return GLM_SKL_OPT(kIds[ex][fp8], gx, gy, ex ? 128u : 256u, 0u, b->stream, a, 11u, fp8);
}

static inline int32_t glm_indexer_q_proj(const GlmBuffers *b, uint32_t dl)
{
    const GlmConfig *c = b->cfg;
    uint32_t iq = glm_index_query(c);
    uint32_t fp8 = (uint32_t)(c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3);
    bool codec_ok = fp8 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16;
    bool sh_ok = dl && codec_ok && c->query_a % 128u == 0u && iq % 64u == 0u;
    if (sh_ok && LmIsAligned16(b->weights->index_q.weight) && LmIsAligned16(b->q_compressed_bf16))
        return glm_idx_q_fast(b, iq, dl, fp8);
    if (dl && b->rows == 1u) {
        GlmLinReq r = {
            LmWeightCodecFormatC(c->linear_codec), b->weights->index_q.weight,
            glm_linear_scale(c, b->weights->index_q, c->query_a, iq), 0,
            b->q_compressed_bf16, b->index_query_bf16, 0,
            b->rows, c->query_a, iq, iq, 0u, b->sms, 0u, 0u, 0u, b->stream
        };
        return glm_skinny_req(&r, dl, b);
    }
    return glm_linear(b, b->q_compressed_bf16, b->weights->index_q, b->index_query_bf16, GLM_KN(c->query_a, iq));
}

static inline int32_t glm_indexer_head_proj(const GlmBuffers *b, uint32_t dl)
{
    static const GlmP3U2Fn kFns[2][3] = {
        {Glm52Skl2_glm52_prefill_idx_head_mma_32x32, Glm52Skl2_glm52_prefill_idx_head_mma_32x32,
         Glm52Skl2_glm52_prefill_idx_head_mma_64x32},
        {Glm52Skl2_glm52_prefill_idx_head_mma_16x64, Glm52Skl2_glm52_prefill_idx_head_mma_32x64,
         Glm52Skl2_glm52_prefill_idx_head_mma_64x64}
    };
    const GlmConfig *c = b->cfg;
    bool al = LmIsAligned16(b->weights->index_head) && LmIsAligned16(b->normed_bf16);
    if (dl && al) {
        LmWeightPrefetchNote(b->stream, b->weights->index_head, (uint64_t)c->index_heads * c->hidden * 2u);
        return GLM_K2(Glm52Skl2_glm52_index_head_skip_256, c->index_heads, (b->rows + 7u) / 8u, b->stream,
            b->weights->index_head, b->normed_bf16, b->index_head_weight, b->sequence_of_row,
            b->context_length, b->row_positions, b->rows, c->hidden, c->index_heads, dl) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    bool h_ok = c->hidden % 64u == 0u && (c->index_heads == 32u || c->index_heads == 64u);
    bool pf = !dl && b->single_sequence_rows != 0u && !b->row_exact;
    if (h_ok && pf && al) {
        uint32_t ti = b->rows >= 48u ? 2u : (uint32_t)(c->index_heads == 32u || b->rows >= 20u), tm = 16u << ti;
        LmWeightPrefetchNote(b->stream, b->weights->index_head, (uint64_t)c->index_heads * c->hidden * 2u);
        return kFns[(uint32_t)(c->index_heads == 64u)][ti]((b->rows + tm - 1u) / tm, 1u, 1u,
            3u * (tm + c->index_heads) * 128u, 1u, b->stream,
            b->weights->index_head, b->normed_bf16, b->index_head_weight, b->rows, c->hidden) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    return glm_linear_scores(b, b->normed_bf16, b->weights->index_head, b->index_head_weight,
        GLM_KN(c->hidden, c->index_heads));
}

static inline int32_t glm_indexer_query(const GlmBuffers *b, uint32_t dl, uint32_t iq_done)
{
    const GlmConfig *c = b->cfg;
    int32_t st = iq_done != 0u ? LM_LAUNCH_OK : glm_indexer_q_proj(b, dl);
    if (st == LM_LAUNCH_OK)
        st = glm_indexer_head_proj(b, dl);
    if (st != LM_LAUNCH_OK)
        return st;
    const uint32_t *seq = dl ? b->sequence_of_row : 0;
    const uint32_t *cl = dl ? b->context_length : 0;
    const uint32_t *rp = dl ? b->row_positions : 0;
    if (GLM_K2(Glm52Skl2_glm52_index_query_rope_skip_256, b->rows, (c->index_heads + 7u) / 8u, b->stream,
        b->index_query_bf16, b->positions, b->rope_table, seq, cl, rp,
        dl, c->index_heads, log2f(c->rope_theta), glm_rope_flags(c)) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline uint32_t glm_can_fuse_ik(const GlmBuffers *b, uint32_t with_ik)
{
    if (!with_ik || !b->weights->index_k.weight || !b->index_key_bf16)
        return 0u;
    return (uint32_t)(!glm_linear_scaled(b->cfg) || b->weights->index_k.scale != 0);
}

static inline SparkGpuError glm_proj_mma_launch(
    const GlmBuffers *b,
    GlmLinearWeight qa,
    GlmLinearWeight kva,
    const uint32_t sl[4],
    uint32_t fik)
{
    typedef SparkGpuError (*QkvFn)(uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
        const void *, const void *, const void *, uint32_t, const void *, const void *, uint32_t,
        const void *, const void *, uint32_t, uint32_t, const void *, uint32_t, uint32_t,
        const void *, uint32_t, uint32_t);
    static const QkvFn kFns[2][3] = {
        {Glm52Skl2_glm52_prefill_qkv_idx_bf16_m16, Glm52Skl2_glm52_prefill_qkv_idx_bf16_m32,
         Glm52Skl2_glm52_prefill_qkv_idx_bf16_m64},
        {Glm52Skl2_glm52_prefill_qkv_idx_fp8_m16, Glm52Skl2_glm52_prefill_qkv_idx_fp8_m32,
         Glm52Skl2_glm52_prefill_qkv_idx_fp8_m64}
    };
    const GlmConfig *c = b->cfg;
    uint32_t fp8 = (uint32_t)(c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3);
    uint32_t ti = (uint32_t)(b->rows >= 20u) + (uint32_t)(b->rows >= 48u), tm = 16u << ti;
    uint32_t nt = (sl[1] + 63u) / 64u + (sl[3] + 63u) / 64u + fik * ((c->index_dim + 63u) / 64u);
    return kFns[fp8][ti](nt, (b->rows + tm - 1u) / tm, 1u, 3u * (tm * (fp8 ? 256u : 128u) + 8192u), 1u,
        b->stream, b->normed_bf16, qa.weight, qa.scale, sl[1], kva.weight, kva.scale, sl[3],
        fik ? b->weights->index_k.weight : 0, fik ? b->weights->index_k.scale : 0,
        fik, c->index_dim, b->projection_local_bf16, glm_proj_width(c, b->tp_degree),
        glm_proj_slice_max(c->query_a, b->tp_degree), b->index_key_bf16, b->rows, c->hidden);
}

static inline int32_t glm_attn_proj_mma(
    const GlmBuffers *b,
    const uint32_t sl[4],
    uint32_t with_ik,
    uint32_t *ik_done)
{
    const GlmConfig *c = b->cfg;
    GlmLinearWeight qa = glm_linear_rows(c, b->weights->q_a, sl[0], c->hidden);
    GlmLinearWeight kva = glm_linear_rows(c, b->weights->kv_a, sl[2], c->hidden);
    if (!LmIsAligned16(qa.weight) || !LmIsAligned16(kva.weight))
        return LM_LAUNCH_ERR_SHAPE;
    uint32_t fik = (uint32_t)(glm_can_fuse_ik(b, with_ik) != 0u &&
        LmIsAligned16(b->weights->index_k.weight) && LmIsAligned16(b->index_key_bf16));
    uint64_t eb = (uint64_t)c->hidden * (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 2u);
    LmWeightPrefetchNote(b->stream, qa.weight, sl[1] * eb);
    LmWeightPrefetchNote(b->stream, kva.weight, sl[3] * eb);
    if (fik)
        LmWeightPrefetchNote(b->stream, b->weights->index_k.weight, c->index_dim * eb);
    if (glm_proj_mma_launch(b, qa, kva, sl, fik) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    if (fik && ik_done != 0)
        *ik_done = 1u;
    return LM_LAUNCH_OK;
}

static inline int32_t glm_exact_targets(
    const GlmBuffers *b,
    LmWeightFormat fmt,
    const LmSkinnyDenseTarget *t,
    uint32_t tc,
    uint32_t in_dim)
{
    bool fmt_ok = fmt == LM_FMT_FP8 || fmt == LM_FMT_BF16;
    if (!b->row_exact || b->rows <= LM_SKINNY_ROWS_WIDE || !fmt_ok)
        return LM_LAUNCH_ERR_SHAPE;
    uint32_t tot = 0u;
    for (uint32_t i = 0u; i < tc; ++i)
        tot += t[i].output_dimension;
    uint32_t as = (uint32_t)(in_dim == b->cfg->hidden && tot <= LM_SKINNY_SPLIT_MAX_OUTPUTS);
    uint32_t sc = glm_linear_scaled(b->cfg);
    int32_t st = LM_LAUNCH_OK;
    for (uint32_t i = 0u; i < tc && st == LM_LAUNCH_OK; ++i) {
        const uint16_t *act = in_dim == b->cfg->hidden ? b->normed_bf16 : b->q_compressed_bf16;
        GlmLinReq r = {
            fmt, t[i].weight, t[i].scale, sc ? (const float *)t[i].scale.data : 0,
            act, t[i].output_bf16, t[i].output_f32, b->rows, in_dim,
            t[i].output_dimension, t[i].output_row_stride, t[i].output_column_offset,
            b->sms, 1u, as, 0u, b->stream
        };
        st = glm_exact_linear(&r);
    }
    return st;
}

static inline int32_t glm_attn_proj_skinny(
    const GlmBuffers *b,
    const uint32_t sl[4],
    uint32_t with_ik,
    uint32_t *ik_done)
{
    const GlmConfig *c = b->cfg;
    LmWeightFormat fmt = LmWeightCodecFormatC(c->linear_codec);
    GlmLinearWeight qa = glm_linear_rows(c, b->weights->q_a, sl[0], c->hidden);
    GlmLinearWeight kva = glm_linear_rows(c, b->weights->kv_a, sl[2], c->hidden);
    uint32_t w = glm_proj_width(c, b->tp_degree);
    uint32_t qm = glm_proj_slice_max(c->query_a, b->tp_degree);
    uint32_t fik = (uint32_t)(glm_can_fuse_ik(b, with_ik) != 0u &&
        sl[1] + sl[3] + c->index_dim <= LM_SKINNY_SPLIT_MAX_OUTPUTS);
    uint32_t tc = fik ? 3u : 2u;
    LmSkinnyDenseTarget t[3] = {
        {.weight = qa.weight, .output_bf16 = b->projection_local_bf16, .output_dimension = sl[1],
         .output_row_stride = w, .scale = glm_linear_scale(c, qa, c->hidden, sl[1])},
        {.weight = kva.weight, .output_bf16 = b->projection_local_bf16, .output_dimension = sl[3],
         .output_row_stride = w, .output_column_offset = qm, .scale = glm_linear_scale(c, kva, c->hidden, sl[3])},
        {.weight = b->weights->index_k.weight, .output_bf16 = b->index_key_bf16, .output_dimension = c->index_dim,
         .output_row_stride = c->index_dim, .scale = glm_linear_scale(c, b->weights->index_k, c->hidden, c->index_dim)}
    };
    int32_t st = glm_exact_targets(b, fmt, t, tc, c->hidden);
    if (st == LM_LAUNCH_ERR_SHAPE)
        st = LmSkinnyDenseMultiC(fmt, t, tc, b->normed_bf16, b->rows, c->hidden, b->stream,
            (uint32_t)(b->rows > LM_SKINNY_ROWS_WIDE), 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
    if (st != LM_LAUNCH_ERR_SHAPE) {
        if (st == LM_LAUNCH_OK && fik && ik_done != 0)
            *ik_done = 1u;
        return st;
    }
    LM_LAUNCH_REFUSE("%s projection: fused q_a/kv_a refused %u rows\n", c->tag, b->rows);
}

static inline bool glm_proj_mma_ok(const GlmBuffers *b, const uint32_t sl[4])
{
    const GlmConfig *c = b->cfg;
    bool codec_ok = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16;
    if (!codec_ok || c->hidden % 128u != 0u || !b->single_sequence_rows || b->row_exact != 0u)
        return false;
    if (!sl[1] || !sl[3])
        return false;
    return LmIsAligned16(b->normed_bf16) && LmIsAligned16(b->projection_local_bf16);
}

static inline int32_t glm_attn_proj(const GlmBuffers *b, uint32_t *ik_done, uint32_t with_ik)
{
    const GlmConfig *c = b->cfg;
    uint32_t sl[4];
    if (ik_done != 0)
        *ik_done = 0u;
    if (b->prenormed == 0u) {
        if (glm_res_norm(b, b->hidden_bf16, b->weights->attn_norm, b->residual_bf16, b->normed_bf16) !=
                SPARK_GPU_SUCCESS ||
            glm_norm_gate(b, b->normed_bf16, b->weights->attn_gate_down, b->weights->attn_gate_up) != LM_LAUNCH_OK)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    glm_proj_slice(c->query_a, b->tp_degree, b->tp_rank, &sl[0], &sl[1]);
    glm_proj_slice(glm_slot(c), b->tp_degree, b->tp_rank, &sl[2], &sl[3]);
    if (glm_proj_mma_ok(b, sl)) {
        int32_t ms = glm_attn_proj_mma(b, sl, with_ik, ik_done);
        if (ms != LM_LAUNCH_ERR_SHAPE)
            return ms;
    }
    bool sk_r = (b->rows <= LM_SKINNY_ROWS_WIDE && !b->single_sequence_rows) || b->row_exact != 0u;
    if (sl[1] != 0u && sl[3] != 0u && sk_r)
        return glm_attn_proj_skinny(b, sl, with_ik, ik_done);
    uint32_t w = glm_proj_width(c, b->tp_degree);
    int32_t st = LM_LAUNCH_OK;
    if (sl[1] != 0u) {
        uint32_t d0[4] = {c->hidden, sl[1], w, 0u};
        st = glm_linear_ex(b, b->normed_bf16, glm_linear_rows(c, b->weights->q_a, sl[0], c->hidden),
            b->projection_local_bf16, d0);
    }
    if (st == LM_LAUNCH_OK && sl[3] != 0u) {
        uint32_t d1[4] = {c->hidden, sl[3], w, glm_proj_slice_max(c->query_a, b->tp_degree)};
        st = glm_linear_ex(b, b->normed_bf16, glm_linear_rows(c, b->weights->kv_a, sl[2], c->hidden),
            b->projection_local_bf16, d1);
    }
    return st;
}

static inline uint32_t glm_can_fuse_qb_iq(const GlmBuffers *b, uint32_t fuse_iq, uint32_t dl)
{
    const GlmConfig *c = b->cfg;
    if (c->query_concat != 0u || !fuse_iq || (b->rows != 1u && dl))
        return 0u;
    if ((b->rows > LM_SKINNY_ROWS_WIDE || b->single_sequence_rows != 0u) && !b->row_exact)
        return 0u;
    if (!b->weights->index_q.weight || !b->index_query_bf16 ||
        (glm_linear_scaled(c) != 0u && !b->weights->index_q.scale))
        return 0u;
    uint32_t iq = glm_index_query(c);
    uint32_t sb = LmFormatInfo(LmWeightCodecFormatC(c->linear_codec)).stored_bits;
    bool big_out = b->q_b_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && iq > LM_SKINNY_SPLIT_MAX_OUTPUTS;
    return (uint32_t)(big_out || c->query_a / (128u / sb) < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES);
}

static inline int32_t glm_prolog_qb(const GlmBuffers *b, uint32_t fuse_iq, uint32_t dl, uint32_t *iq_done)
{
    const GlmConfig *c = b->cfg;
    uint32_t qin = glm_query_input(c);
    if (glm_can_fuse_qb_iq(b, fuse_iq, dl) == 0u)
        return glm_linear(b, c->query_concat != 0u ? b->q_input_bf16 : b->q_compressed_bf16,
            b->weights->q_b, b->q_bf16, GLM_KN(qin, b->q_b_rows));
    LmWeightFormat fmt = LmWeightCodecFormatC(c->linear_codec);
    uint32_t iq = glm_index_query(c);
    LmSkinnyDenseTarget t[2] = {
        {.weight = b->weights->q_b.weight, .output_bf16 = b->q_bf16, .output_dimension = b->q_b_rows,
         .output_row_stride = b->q_b_rows, .scale = glm_linear_scale(c, b->weights->q_b, c->query_a, b->q_b_rows)},
        {.weight = b->weights->index_q.weight, .output_bf16 = b->index_query_bf16, .output_dimension = iq,
         .output_row_stride = iq, .scale = glm_linear_scale(c, b->weights->index_q, c->query_a, iq)}
    };
    int32_t st = glm_exact_targets(b, fmt, t, 2u, c->query_a);
    if (st == LM_LAUNCH_ERR_SHAPE)
        st = LmSkinnyDenseMultiC(fmt, t, 2u, b->q_compressed_bf16, b->rows, c->query_a, b->stream,
            (uint32_t)(b->rows > LM_SKINNY_ROWS_WIDE), 0u,
            (dl && b->rows == 1u) ? 1u : LM_SKINNY_MULTI_MAX,
            b->sequence_of_row, b->context_length, b->row_positions, dl);
    if (st == LM_LAUNCH_OK) {
        if (iq_done != 0)
            *iq_done = 1u;
        return st;
    }
    if (st != LM_LAUNCH_ERR_SHAPE)
        return st;
    return glm_linear(b, b->q_compressed_bf16, b->weights->q_b, b->q_bf16, GLM_KN(qin, b->q_b_rows));
}

static inline int32_t glm_prolog_rope_kv(const GlmBuffers *b, const uint16_t *kv_w, uint16_t *pq)
{
    const GlmConfig *c = b->cfg;
    uint32_t slot = glm_slot(c);
    uint32_t qh = glm_query_head(c);
    uint32_t ut = glm_rope_table(c);
    uint32_t rt = (uint32_t)(c->rope_rounded_terms != 0u);
    uint16_t *rdst = pq ? pq : b->query_rope_bf16;
    uint32_t roff = pq ? c->latent : 0u;
    uint32_t prec = rt ? LM_ROPE_ROUNDED_TERMS : LM_ROPE_FP32;
    uint32_t rstr = pq ? slot : c->rope;
    uint32_t pstr = pq ? slot : 0u;
    SparkGpuError re = (c->rope == 64u && b->attn_heads == 4u)
        ? GLM_K1(Glm52Skl2_glm52_prefill_extract_rope_256, (b->rows + 1u) / 2u, b->stream,
            b->q_bf16, rdst, b->positions, b->rope_table, b->rows, qh, c->nope,
            rstr, roff, log2f(c->rope_theta), ut | (rt << 1u))
        : LmExtractRopePerHeadLaunchC(LM_ROPE_INTERLEAVED, ut, prec,
            b->q_bf16, rdst, b->positions, b->attn_heads, qh, c->nope, c->rope, c->rope_theta,
            b->rope_table, pstr, roff, b->rows, b->stream);
    if (re != SPARK_GPU_SUCCESS ||
        LmPerHeadProjectChainLaunchC(c->nope, c->latent, qh, 0u, pq ? slot : c->latent,
            b->q_bf16, kv_w, pq ? pq : b->query_latent_bf16, b->attn_heads, b->rows, b->stream,
            b->row_exact, b->single_sequence_rows) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline int32_t glm_attn_prolog(
    const GlmBuffers *b,
    uint16_t *pq,
    uint32_t flags_in,
    uint32_t dl,
    uint32_t *iq_done)
{
    const GlmConfig *c = b->cfg;
    uint32_t pflags = (uint32_t)(c->query_concat != 0u) | ((uint32_t)(c->norm_round_first != 0u) << 1u) |
        (glm_rope_table(c) << 2u) | ((uint32_t)(c->rope_rounded_terms != 0u) << 3u);
    if (iq_done != 0)
        *iq_done = 0u;
    if (GLM_K2(Glm52Skl2_glm52_projection_norm_256, b->rows, 2u, b->stream,
        b->projection_gather_bf16, b->weights->q_a_norm, b->weights->kv_a_norm, b->positions,
        b->q_compressed_bf16, b->kv_slot_bf16, b->rows, b->tp_degree,
        glm_proj_width(c, b->tp_degree), glm_proj_slice_max(c->query_a, b->tp_degree),
        c->query_a, c->latent, glm_slot(c), log2f(c->rope_theta), c->rms_epsilon, b->q_input_bf16, b->rope_table,
        &b->cache_shard, b->sequence_of_row, b->slots ? b->slots : b->positions,
        flags_in & 1u, GLM_PAGE_SLOTS * c->layers, pflags) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    int32_t st = glm_prolog_qb(b, (flags_in >> 1u) & 1u, dl, iq_done);
    if (st != LM_LAUNCH_OK)
        return st;
    const uint16_t *kv_w = b->weights->kv_b_key + (uint64_t)b->tp_rank * b->attn_heads * c->latent * c->nope;
    LmWeightPrefetchNote(b->stream, kv_w, (uint64_t)b->attn_heads * c->latent * c->nope * 2u);
    if (pq != 0) {
        int32_t kf = glm_attn_kv_fast(b, kv_w, pq);
        if (kf != LM_LAUNCH_ERR_SHAPE)
            return kf;
    }
    return glm_prolog_rope_kv(b, kv_w, pq);
}

static inline int32_t glm_attn_val_fast(const GlmBuffers *b, const uint16_t *kv_v)
{
    typedef SparkGpuError (*ValFn)(uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
        const void *, const void *, const void *, const void *, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t);
    static const ValFn kFns[4] = {
        Glm52Skl2_glm52_kv_b_value_chain_r2, Glm52Skl2_glm52_kv_b_value_chain_r4,
        Glm52Skl2_glm52_kv_b_value_chain_r8, Glm52Skl2_glm52_kv_b_value_mma_gate_128
    };
    const GlmConfig *c = b->cfg;
    uint32_t qh = glm_query_head(c), go = c->nope + c->rope, hg = (uint32_t)(c->query_gate != 0u);
    if (c->latent % 64u != 0u || c->latent > 512u || c->value % 16u != 0u)
        return 0;
    if (!b->single_sequence_rows && b->rows == 1u) {
        if (GLM_K2(Glm52Skl2_glm52_kv_b_value_b1_gate_32, c->value / 16u, b->attn_heads, b->stream,
            b->attention_latent_bf16, kv_v, b->q_bf16, b->attention_value_bf16, c->latent, c->value, qh, go, hg) !=
            SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        return 1;
    }
    bool ch_r = !b->single_sequence_rows && b->rows > 1u && (b->rows <= 8u || b->row_exact != 0u);
    bool mma_sh = hg != 0u && c->value % 64u == 0u && !b->row_exact;
    bool mma_r = mma_sh && (b->single_sequence_rows != 0u || b->rows > 8u);
    if (!ch_r && !mma_r)
        return 0;
    uint32_t ri = ch_r ? (uint32_t)(b->rows > 2u) + (uint32_t)(b->rows > 4u) : 3u;
    uint32_t gx = ch_r ? c->value / 16u : c->value / 64u, gz = ch_r ? 1u : (b->rows + 63u) / 64u;
    if (kFns[ri](gx, b->attn_heads, gz, 0u, 1u, b->stream, b->attention_latent_bf16, kv_v, b->q_bf16,
        b->attention_value_bf16, b->attn_heads, b->rows, c->latent, c->value, qh, go, hg) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return 1;
}

static inline int32_t glm_attn_output(const GlmBuffers *b)
{
    const GlmConfig *c = b->cfg;
    const uint16_t *kv_v = b->weights->kv_b_value + (uint64_t)b->tp_rank * b->attn_heads * c->value * c->latent;
    LmWeightPrefetchNote(b->stream, kv_v, (uint64_t)b->attn_heads * c->value * c->latent * 2u);
    if (glm_attn_val_fast(b, kv_v) == 0) {
        if (LmPerHeadProjectChainLaunchC(c->latent, c->value, c->latent, 0u, c->value,
            b->attention_latent_bf16, kv_v, b->attention_value_bf16, b->attn_heads, b->rows,
            b->stream, b->row_exact, b->single_sequence_rows) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        if (c->query_gate != 0u &&
            GLM_K2(NormSkl2_lm_head_sigmoid_gate_pdl, b->rows, b->attn_heads, b->stream,
                b->attention_value_bf16, b->q_bf16, c->value, b->attn_heads,
                glm_query_head(c), c->nope + c->rope) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return glm_linear(b, b->attention_value_bf16, b->weights->o_proj, b->attention_out_bf16,
        GLM_KN(b->attn_output_columns, c->hidden));
}

static inline SparkGpuError glm_scatter_score_chunk(
    const GlmBuffers *b,
    uint32_t first,
    uint32_t cnt,
    uint32_t ss)
{
    typedef SparkGpuError (*ScoreFn)(uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
        const void *, const void *, const void *, const void *, const void *, const void *,
        uint32_t, uint32_t, float, const void *, const void *, const void *, uint32_t);
    static const ScoreFn kFns[2][2] = {
        {Glm52Skl2_glm52_index_score_skip_h32_r1, Glm52Skl2_glm52_index_score_skip_h64_r1},
        {Glm52Skl2_glm52_index_score_skip_h32_r8, Glm52Skl2_glm52_index_score_skip_h64_r8}
    };
    const GlmConfig *c = b->cfg;
    const uint32_t *fp = b->fork_positions ? b->fork_positions + first : 0;
    const uint32_t *op = b->slot_offsets ? b->slot_offsets + first : 0;
    uint32_t r8 = (uint32_t)(cnt >= LM_INDEX_SCORE_WARPS && !fp);
    uint32_t gy = r8 ? (cnt + LM_INDEX_SCORE_WARPS - 1u) / LM_INDEX_SCORE_WARPS : cnt;
    uint32_t tile = (r8 ? 1u : LM_INDEX_SCORE_WARPS) * LM_INDEX_SCORE_TILE_POSITIONS;
    uint32_t mb = (ss + tile - 1u) / tile, tgx = r8 ? (96u + gy - 1u) / gy : (48u + cnt - 1u) / cnt;
    if (mb == 0u)
        mb = 1u;
    if (r8 == 0u && tgx < 16u)
        tgx = 16u;
    return GLM_K2(kFns[r8][(uint32_t)(c->index_heads != 32u)], mb < tgx ? mb : tgx, gy, b->stream,
        b->index_query_bf16 + (uint64_t)first * glm_index_query(c),
        b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard,
        b->sequence_of_row + first, b->context_length, b->row_positions + first,
        cnt, ss, c->index_scale / sqrtf((float)c->index_heads), b->selection_scores, fp, op, c->selected);
}

static inline int32_t glm_scatter_pre(const GlmBuffers *b, uint32_t ctx, uint32_t layer, uint32_t ik_done)
{
    const GlmConfig *c = b->cfg;
    uint32_t idx = glm_shard_indexing(c, layer, ctx);
    uint32_t iq_done = 0u;
    int32_t st = glm_attn_prolog(b, b->shard_send_bf16, 1u | (idx << 1u), c->selected, &iq_done);
    if (st == LM_LAUNCH_OK && c->full_indexer(layer) != 0u && ik_done < 2u)
        st = glm_indexer_keys(b, ik_done);
    if (st == LM_LAUNCH_OK && idx != 0u)
        st = glm_indexer_query(b, c->selected, iq_done);
    if (st != LM_LAUNCH_OK || idx == 0u)
        return st;
    uint32_t ss = SparkKvShardGatherKeys(b->kv_shard, ctx);
    uint32_t keep = glm_shard_keep(c, b->kv_shard, ctx);
    uint32_t cr = glm_chunk_rows(b->selection_floats, b->rows, ss);
    uint64_t *cands = (uint64_t *)((uint8_t *)b->shard_send_bf16 + b->shard_candidate_offset);
    for (uint32_t first = 0u; first < b->rows; first += cr) {
        uint32_t cnt = b->rows - first < cr ? b->rows - first : cr;
        if (glm_scatter_score_chunk(b, first, cnt, ss) != SPARK_GPU_SUCCESS ||
            LmIndexSelectLocalLaunchC(b->kv_shard, b->selection_scores, ss,
                b->sequence_of_row + first, b->context_length, b->row_positions + first,
                keep, c->selected, cnt, cands + (uint64_t)first * keep, b->index_error, b->stream) !=
                SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return glm_launched();
}

static inline int32_t glm_scatter_mid(const GlmBuffers *b, uint32_t ctx, uint32_t layer)
{
    const GlmConfig *c = b->cfg;
    if (glm_shard_indexing(c, layer, ctx) != 0u) {
        uint32_t keep = glm_shard_keep(c, b->kv_shard, ctx);
        uint32_t cr = b->index_bitmap_rows < b->rows ? b->index_bitmap_rows : b->rows;
        const uint64_t *cands = (const uint64_t *)((const uint8_t *)b->shard_received_bf16 + b->shard_candidate_offset);
        for (uint32_t first = 0u; first < b->rows; first += cr) {
            uint32_t cnt = b->rows - first < cr ? b->rows - first : cr;
            if (LmIndexSelectMergeLaunchC(cands + (uint64_t)first * keep, b->shard_rank_stride_bytes / 8u,
                b->kv_shard, keep, b->sequence_of_row + first, b->context_length, b->row_positions + first,
                c->selected, c->selected, cnt, b->index_bitmap_words, b->index_bitmaps,
                b->selected_positions + (uint64_t)first * c->selected, b->index_error, b->stream) !=
                SPARK_GPU_SUCCESS)
                SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        }
    }
    return LmLatentShardAttendCoopLaunchC(GLM_PAGE_SLOTS, glm_kv_page_bytes(c), glm_slot_bytes(c),
        c->latent, c->rope, LmKvShardToAnyView(b->cache_shard), b->shard_received_bf16,
        b->shard_rank_stride_bytes / 2u, b->attn_heads, b->sequence_of_row, b->context_length, b->row_positions,
        ctx > c->selected ? b->selected_positions : 0, c->selected, c->selected, c->qk_scale,
        (float *)b->expert_out_bf16, b->shard_coop_floats, b->shard_split_done, b->shard_split_done_count,
        b->shard_partials, b->shard_partial_stride, b->rows, b->stream,
        b->fork_positions, b->slot_offsets, LM_LATENT_SHARD_COOP_CHUNK_TILES) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline SparkGpuError glm_gather_pack_chunk(
    const GlmBuffers *b,
    uint32_t first,
    uint32_t cnt,
    uint32_t ss)
{
    uint64_t *co = b->kv_select_candidates ? b->kv_select_candidates + (uint64_t)first * b->kv_select_keep : 0;
    if (co != 0 && b->kv_select_keep == ss)
        return GLM_K2(Glm52Skl2_glm52_index_pack_direct_256, (ss + GLM_THREADS - 1u) / GLM_THREADS, cnt, b->stream,
            b->kv_shard.degree, b->kv_shard.rank, b->kv_shard.grain, b->selection_scores, ss, cnt, co);
    uint32_t *lo = b->kv_select_local + (uint64_t)first * b->kv_select_keep;
    SparkGpuError e = LmTopkExactLaunchC(b->selection_scores, cnt, ss, b->kv_select_keep, LM_TOPK_EXACT_CHUNK,
        LM_TOPK_EXACT_CHUNKED_ROWS, b->topk_scratch_values, b->topk_scratch_positions,
        b->topk_scratch_entries, lo, b->stream, 0, 0, 0, 0u, 1u);
    if (e == SPARK_GPU_SUCCESS && co != 0)
        e = LmIndexShardCandidatePackLaunchC(b->kv_shard, b->selection_scores, ss, lo,
            b->kv_select_keep, cnt, co, b->stream);
    return e;
}

static inline int32_t glm_gather_index(const GlmBuffers *b, uint32_t ctx)
{
    const GlmConfig *c = b->cfg;
    GlmBuffers qb = *b;
    qb.rows = b->kv_select_rows;
    int32_t st = glm_indexer_query(&qb, 0u, 0u);
    if (st != LM_LAUNCH_OK)
        return st;
    uint32_t ss = SparkKvShardGatherKeys(b->kv_shard, ctx);
    uint32_t cr = glm_chunk_rows(b->selection_floats, b->kv_select_rows, ss);
    uint32_t iq = glm_index_query(c);
    float qks = c->index_scale / sqrtf((float)c->index_heads);
    for (uint32_t first = 0u; first < b->kv_select_rows; first += cr) {
        uint32_t cnt = b->kv_select_rows - first < cr ? b->kv_select_rows - first : cr;
        const uint32_t *rp = b->row_positions ? b->row_positions + first : 0;
        if (LmWeightedSparseScoreLaunchC(GLM_PAGE_SLOTS, glm_index_slot_bytes(c), c->index_heads, c->index_dim,
                0u, 1u, 0, b->index_shard, b->index_query_bf16 + (uint64_t)first * iq,
                b->index_head_weight + (uint64_t)first * c->index_heads, b->sequence_of_row + first,
                b->context_length, rp, cnt, ss, qks, b->selection_scores, b->stream, 0, 0, 0u) !=
                SPARK_GPU_SUCCESS ||
            glm_gather_pack_chunk(b, first, cnt, ss) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    }
    return glm_launched();
}

static inline int32_t glm_gather_pre(const GlmBuffers *b, uint32_t ctx, uint32_t layer, uint32_t ik_done)
{
    const GlmConfig *c = b->cfg;
    int32_t st = glm_attn_prolog(b, 0, 1u, 0u, 0);
    if (st == LM_LAUNCH_OK && c->full_indexer(layer) != 0u)
        st = glm_indexer_keys(b, ik_done);
    if (st != LM_LAUNCH_OK)
        return st;
    if (SparkGpuMemcpyAsync(b->kv_gather_latent_tail, b->kv_slot_bf16, (size_t)b->rows * glm_slot_bytes(c),
            SPARK_GPU_COPY_DEVICE_TO_DEVICE, b->stream) != SPARK_GPU_SUCCESS ||
        GLM_K1(Glm52Skl2_glm52_row_digest_256, b->rows, b->stream, b->kv_slot_bf16, glm_slot(c),
            b->positions, b->rows, (uint64_t)layer, b->kv_gather_digest) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    if (glm_shard_indexing(c, layer, ctx) != 0u) {
        st = glm_gather_index(b, ctx);
        if (st != LM_LAUNCH_OK)
            return st;
    }
    if (!b->kv_gather_old_keys)
        return LM_LAUNCH_OK;
    return LmKvShardGatherPackRangeLaunchC(b->cache_shard, b->kv_gather_sequences, b->kv_gather_offset,
        b->kv_gather_old_bound, 1u, 0u, LM_KV_SHARD_KEYS_ALL, b->kv_gather_old_keys, b->kv_gather_latent_pack,
        GLM_PAGE_SLOTS, glm_kv_page_bytes(c), glm_slot_bytes(c), b->stream) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t glm_gather_post(const GlmBuffers *b, uint32_t ctx)
{
    const GlmConfig *c = b->cfg;
    const uint32_t *sel = ctx > c->selected ? b->selected_positions : 0;
    bool ok = (b->single_sequence_rows != 0u || b->prefill_block_table != 0) &&
        (b->rows > LM_SKINNY_ROWS || b->single_sequence_rows != 0u);
    if (!ok || (sel != 0 && !b->prefill_union_positions))
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    uint32_t sb = glm_slot_bytes(c);
    SparkGpuError e = sel == 0
        ? LmLatentAttentionPrefillLaunchC(1u, sb, sb, GLM_PREFILL_QUERIES,
            b->query_latent_bf16, b->query_rope_bf16, b->cache_gathered, b->kv_gather_rows_zero, b->row_positions,
            b->attn_heads, c->qk_scale, b->attention_latent_bf16, b->rows,
            b->prefill_block_table, b->prefill_table_blocks, b->stream)
        : LmLatentAttentionSparsePrefillLaunchC(1u, sb, sb, c->selected,
            GLM_PREFILL_QUERIES, b->query_latent_bf16, b->query_rope_bf16, b->cache_gathered,
            b->kv_gather_rows_zero, b->row_positions, b->attn_heads, c->qk_scale, b->attention_latent_bf16,
            b->rows, b->prefill_block_table, b->prefill_table_blocks, sel, b->selected_position_count,
            b->prefill_union_positions, b->prefill_union_masks, b->prefill_union_counts,
            b->prefill_union_entries, b->stream);
    if (e != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return glm_attn_output(b);
}
