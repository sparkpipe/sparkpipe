#pragma once

#include "glm5_next_stage_types.h"

static inline int32_t gn_kda_recur_unified(const Glm5NextLayerBuffers *b, uint32_t rqk)
{
    const Glm5NextLayerWeights *w = b->w;
    uint32_t hsb = (uint32_t)(b->sequence_row_begin != 0), hsi = (uint32_t)(b->sequence_row_indices != 0);
    uint32_t nc = (b->rows + G5N_KDA_WY_C - 1u) / G5N_KDA_WY_C, cg = 3u * (rqk / 128u);
    if (GN_K2(Glm5NextSkl2_g5n_kda_causal_conv_prefill_128, (b->rows + 7u) / 8u, cg, b->stream,
            b->kda_q_window, b->kda_k_window, b->kda_v_window, b->kda_state_index,
            b->sequence_row_begin, b->sequence_row_indices, b->kda_q_input, b->kda_k_input, b->kda_v_input,
            w->kda_q_conv, w->kda_k_conv, w->kda_v_conv, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16,
            rqk, b->rows, hsb, hsi) != SPARK_GPU_SUCCESS ||
        GN_K1(Glm5NextSkl2_g5n_kda_conv_window_commit_128, cg, b->stream,
            b->kda_q_window, b->kda_k_window, b->kda_v_window, b->kda_state_index,
            b->sequence_row_begin, b->sequence_row_indices, b->kda_q_input, b->kda_k_input, b->kda_v_input,
            rqk, b->rows, hsb, hsi) != SPARK_GPU_SUCCESS ||
        Glm5NextSkl2_g5n_kda_wy_prepare_256(nc, b->kda_heads, 1u, 87040u, 1u, b->stream,
            b->sequence_row_begin, b->sequence_row_indices, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16,
            b->kda_retention, b->kda_write_gate, b->expert_out_bf16, b->kda_heads, nc, b->rows) != SPARK_GPU_SUCCESS ||
        Glm5NextSkl2_g5n_kda_wy_state_256(b->kda_heads, G5N_KDA_VALUE / 16u, 1u, 66048u, 1u, b->stream,
            b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index,
            b->sequence_row_begin, b->sequence_row_indices, b->expert_out_bf16, b->attention_out_bf16,
            b->kda_heads, nc, b->rows, b->commit) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline int32_t gn_kda_recur(const Glm5NextLayerBuffers *b, const uint32_t *kept, uint32_t commit)
{
    const Glm5NextLayerWeights *w = b->w;
    uint32_t heads = b->kda_heads, rqk = heads * G5N_KDA_KEY, rv = heads * G5N_KDA_VALUE;
    bool uni = b->prefill_unified != 0u && b->rows >= 256u && !kept;
    bool u_ok = uni && commit != 0u && b->seqs == 1u;
    if (u_ok && heads == 4u && b->expert_out_bf16 != 0)
        return gn_kda_recur_unified(b, rqk);
    LmCausalConvStreamsC conv = {
        {b->kda_q_window, b->kda_k_window, b->kda_v_window},
        {b->kda_q_input, b->kda_k_input, b->kda_v_input},
        {w->kda_q_conv, w->kda_k_conv, w->kda_v_conv},
        {b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16},
        {rqk, rqk, rv}
    };
    if (LmCausalConvStreamsLaunchC(G5N_KDA_CONV, LM_CONV_SWISH, 0u, &conv, b->kda_state_index,
        b->sequence_row_begin, kept, b->seqs, commit, b->sequence_row_indices, b->rows, b->stream,
        commit == 0u ? b->parent_rows : 0) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    SparkGpuError de = (b->prefill_wave != 0u && !kept && commit != 0u)
        ? LmDeltaRuleChunkLaunchC(G5N_KDA_VALUE, b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index,
            b->sequence_row_begin, 0, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16,
            b->kda_retention, b->kda_write_gate, b->attention_out_bf16,
            heads, 1u, b->seqs, commit, b->sequence_row_indices, b->stream)
        : LmDeltaRuleLaunchC(G5N_KDA_VALUE, b->rows, b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index,
            b->sequence_row_begin, kept, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16,
            b->kda_retention, b->kda_write_gate, b->attention_out_bf16,
            heads, 1u, b->seqs, commit, b->sequence_row_indices, b->stream,
            commit == 0u ? b->state_loads : 0, commit == 0u ? b->state_saves : 0,
            commit == 0u ? b->kda_snapshots : 0);
    if (de != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_launched();
}

static inline int32_t gn_kda_multipart(const Glm5NextLayerBuffers *b, uint32_t rqk, uint32_t fused)
{
    const Glm5NextLayerWeights *w = b->w;
    const uint16_t *wq = (const uint16_t *)w->kda_qkv_beta;
    uint16_t *pq = b->fused_qkvb_bf16;
    uint32_t wide = (uint32_t)(b->rows >= 128u), step = wide ? 4u : 8u;
    Glm5NextMultipartDesc d = {
        {wq, wq + 512u * G5N_HIDDEN, wq + 1024u * G5N_HIDDEN, w->kda_decay_gate_down, wq + 1536u * G5N_HIDDEN},
        {pq, pq + (uint64_t)b->rows * rqk, pq + (uint64_t)b->rows * 2u * rqk,
            b->fused_decay_gate_bf16, b->kda_beta_logit},
        {512u, 512u, 512u, 2u * G5N_KDA_LOW_RANK, 4u},
        {step, 2u * step, 3u * step, wide ? 14u : 28u}, 0u
    };
    LmWeightPrefetchNote(b->stream, w->kda_qkv_beta, (uint64_t)fused * G5N_HIDDEN * 2u);
    LmWeightPrefetchNote(b->stream, w->kda_decay_gate_down, (uint64_t)2u * G5N_KDA_LOW_RANK * G5N_HIDDEN * 2u);
    return gn_multipart_launch(b, &d, wide, 15u, 29u);
}

static inline int32_t gn_kda_proj(const Glm5NextLayerBuffers *b, uint32_t rqk, uint32_t fused, uint32_t *fused_p)
{
    const Glm5NextLayerWeights *w = b->w;
    uint32_t skinny = (uint32_t)(!b->prefill_wave && (b->rows <= 16u || b->row_invariant != 0u));
    bool al = LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->kda_qkv_beta) && LmIsAligned16(w->kda_decay_gate_down);
    bool can_fuse = !skinny && b->kda_heads == 4u && b->fused_qkvb_bf16 != 0;
    *fused_p = (uint32_t)(can_fuse && (b->prefill_wave != 0u || !b->row_invariant) && al);
    if (skinny != 0u) {
        LmSkinnyDenseTarget t[2] = {
            gn_skinny_target(w->kda_qkv_beta, b->fused_qkvb_bf16, fused),
            gn_skinny_target(w->kda_decay_gate_down, b->fused_decay_gate_bf16, 2u * G5N_KDA_LOW_RANK)
        };
        int32_t st = gn_skinny_multi(b, t, 2u, b->normed_bf16, G5N_HIDDEN);
        if (st == LM_LAUNCH_ERR_SHAPE)
            LM_LAUNCH_REFUSE("glm5 kda: fused qkv-beta/decay-gate launch refused %u rows\n", b->rows);
        return st;
    }
    if (*fused_p)
        return gn_kda_multipart(b, rqk, fused);
    int32_t st = gn_linear(b, b->normed_bf16, w->kda_qkv_beta, b->fused_qkvb_bf16, GN_KN(G5N_HIDDEN, fused));
    return st != LM_LAUNCH_OK ? st
        : gn_linear(b, b->normed_bf16, w->kda_decay_gate_down, b->fused_decay_gate_bf16,
            GN_KN(G5N_HIDDEN, 2u * G5N_KDA_LOW_RANK));
}

static inline int32_t gn_kda_gates_fallback(const Glm5NextLayerBuffers *kb, uint32_t rqk, uint32_t rv)
{
    const Glm5NextLayerWeights *w = kb->w;
    if (LmSplit2RowsLaunch(kb->fused_decay_gate_bf16, kb->kda_decay_latent_bf16, kb->kda_gate_latent_bf16,
        kb->rows, G5N_KDA_LOW_RANK, 0u, kb->stream) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    int32_t st = gn_linear(kb, kb->kda_decay_latent_bf16, w->kda_decay_up, kb->kda_decay_logit_bf16,
        GN_KN(G5N_KDA_LOW_RANK, rqk));
    if (st == LM_LAUNCH_OK)
        st = gn_linear(kb, kb->kda_gate_latent_bf16, w->kda_gate_up, kb->kda_gate_bf16, GN_KN(G5N_KDA_LOW_RANK, rv));
    if (st != LM_LAUNCH_OK)
        return st;
    return GN_K1(Glm5NextSkl2_g5n_kda_decay_beta_256, kb->rows, kb->stream,
        kb->kda_decay_logit_bf16, w->kda_decay_bias, w->kda_head_log_scale, kb->kda_beta_logit,
        kb->kda_retention, kb->kda_write_gate, kb->kda_heads, kb->rows) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gn_kda_gates(const Glm5NextLayerBuffers *kb, uint32_t rqk, uint32_t fused, uint32_t fused_p)
{
    const Glm5NextLayerWeights *w = kb->w;
    uint32_t heads = kb->kda_heads, rv = heads * G5N_KDA_VALUE;
    const uint16_t *bsrc = fused_p ? kb->kda_beta_logit : kb->fused_qkvb_bf16;
    uint32_t bstr = fused_p ? heads : fused, boff = (1u - fused_p) * (2u * rqk + rv);
    bool al = LmIsAligned16(kb->fused_decay_gate_bf16) && LmIsAligned16(w->kda_decay_up) &&
        LmIsAligned16(w->kda_gate_up);
    if (!al)
        return gn_kda_gates_fallback(kb, rqk, rv);
    bool mma = kb->prefill_wave != 0u || (!kb->row_invariant && kb->rows >= 32u);
    if (mma)
        return GN_K2(Glm5NextSkl2_g5n_kda_up_decay_beta_mma_256, (rqk + 63u) / 64u, (kb->rows + 63u) / 64u, kb->stream,
            kb->fused_decay_gate_bf16, w->kda_decay_up, w->kda_gate_up, w->kda_decay_bias, w->kda_head_log_scale,
            bsrc, bstr, boff, kb->kda_retention, kb->kda_gate_bf16, kb->kda_write_gate,
            rqk, heads, kb->rows, (float)G5N_KDA_GATE_LOWER) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    if (!kb->prefill_wave && (kb->rows <= 64u || kb->row_invariant != 0u)) {
        static const uint8_t kTr[5] = {8u, 1u, 4u, 4u, 4u};
        uint32_t tr = kb->rows <= 4u ? kTr[kb->rows] : 8u;
        return GN_K2(Glm5NextSkl2_g5n_kda_up_decay_beta_128, (rqk + 7u) / 8u, (kb->rows + tr - 1u) / tr, kb->stream,
            kb->fused_decay_gate_bf16, w->kda_decay_up, w->kda_gate_up, w->kda_decay_bias, w->kda_head_log_scale,
            bsrc, bstr, boff, kb->kda_retention, kb->kda_gate_bf16, kb->kda_write_gate,
            rqk, heads, kb->rows, tr, (float)G5N_KDA_GATE_LOWER) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    return gn_kda_gates_fallback(kb, rqk, rv);
}

static inline int32_t gn_kda_out(const Glm5NextLayerBuffers *b, uint32_t rv, uint32_t fo)
{
    const Glm5NextLayerWeights *w = b->w;
    if (fo) {
        typedef SparkGpuError (*OutFn)(uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
            const void *, const void *, const void *, const void *, const void *, uint32_t, uint32_t, float);
        static const OutFn kFns[4] = {
            Glm5NextSkl2_g5n_kda_norm_gate_out_r1, Glm5NextSkl2_g5n_kda_norm_gate_out_r4,
            Glm5NextSkl2_g5n_kda_norm_gate_out_r8, Glm5NextSkl2_g5n_kda_norm_gate_out_r16
        };
        uint32_t ri = (uint32_t)(b->rows > 1u) + (uint32_t)(b->rows > 4u) + (uint32_t)(b->rows > 8u);
        LmWeightPrefetchNote(b->stream, w->kda_out, (uint64_t)G5N_HIDDEN * rv * 2u);
        return GN_K2(kFns[ri], (G5N_HIDDEN + 31u) / 32u, (b->rows + 15u) / 16u, b->stream,
            b->attention_latent_bf16, b->kda_gate_bf16, w->kda_out_norm, w->kda_out,
            b->attention_out_bf16, b->rows, G5N_HIDDEN, (float)G5N_EPS) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    bool al_a = LmIsAligned16(b->attention_out_bf16) && LmIsAligned16(b->kda_gate_bf16);
    bool al = al_a && LmIsAligned16(w->kda_out_norm) && LmIsAligned16(b->kv_slot_bf16);
    SparkGpuError ne = al
        ? GN_K1(Glm5NextSkl2_g5n_kda_norm_gate_prefill_256, (b->rows * b->kda_heads + 15u) / 16u, b->stream,
            b->attention_out_bf16, b->kda_gate_bf16, w->kda_out_norm, b->kv_slot_bf16,
            (float)G5N_EPS, b->rows * b->kda_heads)
        : GN_K2(NormSkl2_lm_rms_norm_sigmoid_gate_f32_pdl, b->kda_heads, b->rows, b->stream,
            b->attention_out_bf16, b->kda_gate_bf16, w->kda_out_norm, b->kv_slot_bf16,
            b->rows, b->kda_heads, G5N_KDA_VALUE, (float)G5N_EPS);
    if (ne != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_linear(b, b->kv_slot_bf16, w->kda_out, b->attention_out_bf16, GN_KN(rv, G5N_HIDDEN));
}

static inline int32_t gn_kda_split_inputs(Glm5NextLayerBuffers *kb, uint32_t rqk, uint32_t fused, uint32_t fused_p)
{
    uint32_t rv = kb->kda_heads * G5N_KDA_VALUE;
    if (fused_p || (kb->rows == 1u && kb->commit != 0u)) {
        uint64_t st = fused_p ? (uint64_t)kb->rows * rqk : (uint64_t)rqk;
        kb->kda_q_input = kb->fused_qkvb_bf16;
        kb->kda_k_input = kb->fused_qkvb_bf16 + st;
        kb->kda_v_input = kb->fused_qkvb_bf16 + 2u * st;
        if (fused_p == 0u)
            kb->kda_beta_logit = kb->fused_qkvb_bf16 + 2u * rqk + rv;
        return LM_LAUNCH_OK;
    }
    return LmSplitQkvbLaunch(kb->fused_qkvb_bf16, kb->kda_q_input, kb->kda_k_input, kb->kda_v_input,
        kb->kda_beta_logit, kb->rows, rqk, rv, kb->kda_heads, fused, kb->stream) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t gn_kda_weights_ok(const Glm5NextLayerBuffers *b, uint32_t rqk)
{
    const Glm5NextLayerWeights *w = b->w;
    if (!b->kda_state_pool || b->kda_state_slot_bytes != rqk * G5N_KDA_VALUE * 4u)
        return 0u;
    if (!w->kda_qkv_beta || !w->kda_decay_gate_down || !w->kda_decay_up || !w->kda_gate_up)
        return 0u;
    if (!w->kda_q_conv || !w->kda_k_conv || !w->kda_v_conv || !w->kda_decay_bias)
        return 0u;
    return (uint32_t)(w->kda_head_log_scale && w->kda_out_norm && w->kda_out);
}

static inline int32_t gn_kda(const Glm5NextLayerBuffers *b)
{
    uint32_t heads = b->kda_heads, rqk = heads * G5N_KDA_KEY, rv = heads * G5N_KDA_VALUE;
    uint32_t fused = rqk * 2u + rv + heads, fused_p = 0u;
    if (gn_kda_weights_ok(b, rqk) == 0u)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    int32_t st = gn_prenorm(b, b->w->attn_norm);
    if (st == LM_LAUNCH_OK)
        st = gn_kda_proj(b, rqk, fused, &fused_p);
    if (st != LM_LAUNCH_OK)
        return st;
    Glm5NextLayerBuffers kb = *b;
    if (gn_kda_split_inputs(&kb, rqk, fused, fused_p) != LM_LAUNCH_OK)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    st = gn_kda_gates(&kb, rqk, fused, fused_p);
    if (st != LM_LAUNCH_OK)
        return st;
    bool fast_ok = !b->prefill_unified && heads == 4u && (b->rows <= 16u || b->row_invariant != 0u);
    uint32_t fo = (uint32_t)(fast_ok && b->attention_latent_bf16 != 0 && LmIsAligned16(b->w->kda_out));
    if (fo)
        kb.attention_out_bf16 = b->attention_latent_bf16;
    st = gn_kda_recur(&kb, 0, b->commit);
    return st != LM_LAUNCH_OK ? st : gn_kda_out(b, rv, fo);
}

static inline int32_t gn_index_head_proj(const Glm5NextLayerBuffers *b, uint32_t dl)
{
    if (dl && LmIsAligned16(b->w->index_head) && LmIsAligned16(b->normed_bf16))
        return GN_K2(Glm5NextSkl2_g5n_index_head_skip_32, G5N_INDEX_HEADS, (b->rows + 7u) / 8u, b->stream,
            b->w->index_head, b->normed_bf16, b->index_head_weight_bf16, b->sequence_of_row,
            b->context_length, b->positions, b->rows, G5N_HIDDEN, G5N_INDEX_HEADS, dl) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    return gn_linear(b, b->normed_bf16, b->w->index_head, b->index_head_weight_bf16,
        GN_KN(G5N_HIDDEN, G5N_INDEX_HEADS));
}

static inline int32_t gn_index_store_pre(const Glm5NextLayerBuffers *b, uint32_t proj, uint32_t skip, uint32_t dl)
{
    const Glm5NextLayerWeights *w = b->w;
    int32_t st = LM_LAUNCH_OK;
    if (proj == 0u) {
        st = gn_linear(b, b->normed_bf16, w->index_k, b->index_key_bf16, GN_KN(G5N_HIDDEN, G5N_INDEX_DIM));
        if (st == LM_LAUNCH_OK)
            st = gn_linear(b, b->normed_bf16, w->index_compress_gate, b->index_gate_bf16,
                GN_KN(G5N_HIDDEN, G5N_INDEX_DIM));
        if (st != LM_LAUNCH_OK)
            return st;
    }
    if (GN_K1(NormSkl2_lm_layer_norm_bf16_pdl, b->rows, b->stream,
        b->index_key_bf16, w->index_norm_weight, w->index_norm_bias, b->index_key_bf16,
        G5N_INDEX_DIM, G5N_INDEX_DIM, (float)SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    if (proj == 0u && skip == 0u) {
        st = gn_index_head_proj(b, dl);
        if (st != LM_LAUNCH_OK)
            return st;
    }
    if (GN_K1(Glm5NextSkl2_g5n_index_pack_256, b->rows, b->stream,
            b->index_key_bf16, b->index_gate_bf16, b->index_packed_bf16, G5N_INDEX_DIM) != SPARK_GPU_SUCCESS ||
        LmKvShardStoreLaunchC(b->index_cache, b->index_packed_bf16, b->sequence_of_row,
            b->slots ? b->slots : b->positions, b->rows, G5N_INDEX_PACKED,
            G5N_PAGE_SLOTS, G5N_INDEX_KV_PAGE_BYTES, G5N_INDEX_KV_SLOT_BYTES, b->stream) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline int32_t gn_index_q_proj(const Glm5NextLayerBuffers *b, uint32_t dl)
{
    const void *wq = b->w->index_q;
    if (dl && b->rows == 1u) {
        LmSkinnyArguments a = {
            .weight = (const uint8_t *)wq, .activation = b->q_compressed_bf16, .output_bf16 = b->index_query_bf16,
            .scale = LmScaleTensorNone(), .rows = 1u, .input_dimension = G5N_QA,
            .output_dimension = G5N_INDEX_QUERY, .output_row_stride = G5N_INDEX_QUERY,
            .skip_sequence_of_row = b->sequence_of_row, .skip_context_length = b->context_length,
            .skip_row_position = b->positions, .skip_max_context = dl
        };
        return LmSkinnyLaunchC(LM_FMT_BF16, &a, b->stream, 1u, 1u);
    }
    if (dl && LmIsAligned16(wq) && LmIsAligned16(b->q_compressed_bf16)) {
        SparkGpuError e;
        if (!b->prefill_unified && (b->rows <= 16u || b->row_invariant != 0u))
            e = GN_K2(Glm5NextSkl2_g5n_index_q_exact_skip_128, G5N_INDEX_QUERY / 8u, (b->rows + 7u) / 8u, b->stream,
                wq, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row,
                b->context_length, b->positions, b->rows, G5N_QA, G5N_INDEX_QUERY, dl);
        else if (b->rows > 64u)
            e = Glm5NextSkl2_g5n_index_q_mma_skip_64x128(G5N_INDEX_QUERY / 128u, (b->rows + 63u) / 64u, 1u,
                3u * 192u * 128u, 1u, b->stream, wq, b->q_compressed_bf16, b->index_query_bf16,
                b->sequence_of_row, b->context_length, b->positions, b->rows, G5N_QA, G5N_INDEX_QUERY, dl);
        else
            e = GN_K2(Glm5NextSkl2_g5n_index_q_mma_skip_32x64, G5N_INDEX_QUERY / 64u, (b->rows + 31u) / 32u, b->stream,
                wq, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row,
                b->context_length, b->positions, b->rows, G5N_QA, G5N_INDEX_QUERY, dl);
        return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    return gn_linear(b, b->q_compressed_bf16, wq, b->index_query_bf16, GN_KN(G5N_QA, G5N_INDEX_QUERY));
}

#define G5N_IDX_SM ((float)SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE)
#define G5N_IDX_HW ((float)SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE)

static inline int32_t gn_pool_cached(const Glm5NextLayerBuffers *b, uint32_t pools, uint32_t ls, float *dst)
{
    uint32_t deg = b->index_owner_degree;
    float *pk = b->selection_scores;
    uint32_t *pr = (uint32_t *)(pk + (uint64_t)ls * G5N_INDEX_DIM);
    if (GN_K1(Glm5NextSkl2_g5n_pool_key_build_128, ls, b->stream, &b->index_cache, b->sequence_of_row,
        b->context_length, b->w->index_compress_ape, pools, b->index_owner_rank, deg, ls, pk, pr) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    SparkGpuError e = b->prefill_unified != 0u
        ? Glm5NextSkl2_g5n_pool_score_mma_256((ls + 63u) / 64u, (b->rows + 15u) / 16u, 1u, 77184u, 1u, b->stream,
            b->index_query_bf16, b->index_head_weight_bf16, pk, pr, b->sequence_of_row, b->context_length,
            b->positions, pools, b->index_owner_rank, deg, ls, G5N_IDX_SM, G5N_IDX_HW, dst, b->rows)
        : GN_K2(Glm5NextSkl2_g5n_pool_score_cached_256, (ls + G5N_POOL_BLOCK_POOLS - 1u) / G5N_POOL_BLOCK_POOLS,
            (b->rows + G5N_POOL_BLOCK_ROWS - 1u) / G5N_POOL_BLOCK_ROWS, b->stream,
            b->index_query_bf16, b->index_head_weight_bf16, pk, pr, b->sequence_of_row, b->context_length,
            b->positions, pools, b->index_owner_rank, deg, ls, G5N_IDX_SM, G5N_IDX_HW, dst, b->rows);
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gn_pool_score(
    const Glm5NextLayerBuffers *b,
    uint32_t pools,
    uint32_t ls,
    uint32_t dl,
    float *dst)
{
    uint32_t deg = b->index_owner_degree, gx = (ls + G5N_POOL_BLOCK_POOLS - 1u) / G5N_POOL_BLOCK_POOLS;
    uint32_t gy = (b->rows + G5N_POOL_BLOCK_ROWS - 1u) / G5N_POOL_BLOCK_ROWS;
    bool c_ok = b->single_sequence != 0u && b->rows >= 64u && !b->fork_positions;
    if (c_ok && deg >= 8u && b->selection_scores != 0)
        return gn_pool_cached(b, pools, ls, dst);
    SparkGpuError e;
    if (b->rows >= 128u && !b->fork_positions) {
        e = GN_K2(Glm5NextSkl2_g5n_pool_score_rows_256, gx, gy, b->stream,
            b->index_query_bf16, b->index_head_weight_bf16, &b->index_cache, b->sequence_of_row,
            b->context_length, b->positions, b->w->index_compress_ape, pools, b->index_owner_rank, deg, ls,
            G5N_IDX_SM, G5N_IDX_HW, dst, b->rows);
    } else {
        bool strided = dl && ls > 128u;
        e = (strided ? Glm5NextSkl2_g5n_pool_score_stride_256 : Glm5NextSkl2_g5n_pool_score_256)(
            strided ? 128u : ls, b->rows, 1u, 0u, 1u, b->stream, b->index_query_bf16, b->index_head_weight_bf16,
            &b->index_cache, b->sequence_of_row, b->context_length, b->positions, b->w->index_compress_ape,
            pools, b->index_owner_rank, deg, ls, G5N_IDX_SM, G5N_IDX_HW, dst, b->fork_positions, b->slot_offsets, dl);
    }
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t gn_index_ok(const Glm5NextLayerBuffers *b)
{
    const Glm5NextLayerWeights *w = b->w;
    uint32_t deg = b->index_owner_degree;
    if (!w->index_q || !w->index_k || !w->index_head || !w->index_norm_weight)
        return 0u;
    if (!w->index_norm_bias || !w->index_compress_gate || !w->index_compress_ape)
        return 0u;
    if (deg == 0u || b->index_owner_rank >= deg)
        return 0u;
    return (uint32_t)(deg == b->index_cache.shard.degree && b->index_owner_rank == b->index_cache.shard.rank);
}

static inline int32_t gn_index_score(
    const Glm5NextLayerBuffers *b,
    uint32_t ctx,
    uint32_t flags,
    uint32_t dl,
    float *scores_ovr)
{
    uint32_t pools = SparkGlm5NextIndexCpPools(ctx), ls = SparkGlm5NextIndexCpLocalStride(pools, b->index_owner_degree);
    uint32_t skip = (uint32_t)(dl && ctx <= dl);
    if (gn_index_ok(b) == 0u)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    if ((flags & 2u) == 0u) {
        int32_t st = gn_index_store_pre(b, flags & 1u, skip, dl);
        if (st != LM_LAUNCH_OK)
            return st;
    }
    if (skip)
        return gn_launched();
    int32_t st = gn_index_q_proj(b, dl);
    return st != LM_LAUNCH_OK ? st : gn_pool_score(b, pools, ls, dl, scores_ovr ? scores_ovr : b->index_local_scores);
}

static inline int32_t gn_attn_query_proj(const Glm5NextLayerBuffers *b)
{
    int32_t st = gn_linear(b, b->q_compressed_bf16, b->w->q_b, b->q_bf16, GN_KN(G5N_QA, b->q_b_rows));
    if (st != LM_LAUNCH_OK)
        return st;
    if (LmPerHeadProjectChainLaunchC(G5N_NOPE, G5N_LATENT, G5N_NOPE, 0u, G5N_LATENT, b->q_bf16,
        (const uint16_t *)b->kv_b_key, b->query_latent_bf16, b->attn_heads, b->rows, b->stream,
        b->row_invariant, b->prefill_wave) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_launched();
}

static inline int32_t gn_attn_multipart(const Glm5NextLayerBuffers *b, uint32_t ctx)
{
    const Glm5NextLayerWeights *w = b->w;
    uint32_t wide = (uint32_t)(b->rows >= 128u), te = wide ? 1u : 2u, eh = (uint32_t)(ctx > G5N_SELECTED);
    Glm5NextMultipartDesc d = {
        {w->q_a, w->kv_a, w->index_k, w->index_compress_gate, w->index_head},
        {b->q_compressed_bf16, b->kv_slot_bf16, b->index_key_bf16, b->index_gate_bf16, b->index_head_weight_bf16},
        {G5N_QA, G5N_LATENT, G5N_INDEX_DIM, G5N_INDEX_DIM, eh * G5N_INDEX_HEADS},
        {12u * te, 16u * te, 17u * te, 18u * te}, 0u
    };
    LmWeightPrefetchNote(b->stream, w->q_a, (uint64_t)G5N_QA * G5N_HIDDEN * 2u);
    LmWeightPrefetchNote(b->stream, w->kv_a, (uint64_t)G5N_LATENT * G5N_HIDDEN * 2u);
    LmWeightPrefetchNote(b->stream, w->index_k, (uint64_t)G5N_INDEX_DIM * G5N_HIDDEN * 2u);
    LmWeightPrefetchNote(b->stream, w->index_compress_gate, (uint64_t)G5N_INDEX_DIM * G5N_HIDDEN * 2u);
    return gn_multipart_launch(b, &d, wide, 18u + eh, 36u + eh);
}

static inline int32_t gn_attn_proj_in(const Glm5NextLayerBuffers *b, uint32_t ctx, uint32_t *fused_out)
{
    const Glm5NextLayerWeights *w = b->w;
    uint32_t proj = (uint32_t)(!b->prefill_wave && (b->rows <= 8u || b->row_invariant != 0u));
    bool al_a = LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->q_a) && LmIsAligned16(w->kv_a);
    bool al_b = LmIsAligned16(w->index_k) && LmIsAligned16(w->index_compress_gate) && LmIsAligned16(w->index_head);
    bool f_mode = !proj && (b->prefill_wave != 0u || !b->row_invariant);
    *fused_out = (uint32_t)(f_mode && al_a && al_b);
    if (proj) {
        LmSkinnyDenseTarget t[4] = {
            gn_skinny_target(w->q_a, b->q_compressed_bf16, G5N_QA),
            gn_skinny_target(w->kv_a, b->kv_slot_bf16, G5N_LATENT),
            gn_skinny_target(w->index_k, b->index_key_bf16, G5N_INDEX_DIM),
            gn_skinny_target(w->index_compress_gate, b->index_gate_bf16, G5N_INDEX_DIM)
        };
        int32_t st = gn_skinny_multi(b, t, 4u, b->normed_bf16, G5N_HIDDEN);
        if (st == LM_LAUNCH_ERR_SHAPE)
            LM_LAUNCH_REFUSE("glm5 mla: fused q_a and index launch refused %u rows\n", b->rows);
        return st;
    }
    if (*fused_out != 0u)
        return gn_attn_multipart(b, ctx);
    int32_t st = gn_linear(b, b->normed_bf16, w->q_a, b->q_compressed_bf16, GN_KN(G5N_HIDDEN, G5N_QA));
    if (st == LM_LAUNCH_OK)
        st = gn_linear(b, b->normed_bf16, w->kv_a, b->kv_slot_bf16, GN_KN(G5N_HIDDEN, G5N_LATENT));
    if (st == LM_LAUNCH_OK)
        st = gn_linear(b, b->normed_bf16, w->index_k, b->index_key_bf16, GN_KN(G5N_HIDDEN, G5N_INDEX_DIM));
    return st != LM_LAUNCH_OK ? st
        : gn_linear(b, b->normed_bf16, w->index_compress_gate, b->index_gate_bf16, GN_KN(G5N_HIDDEN, G5N_INDEX_DIM));
}

typedef struct GnHeadExtra {
    uint32_t ctx, proj_q, total_ctx;
    float *idx_send;
    uint16_t *kv_all;
} GnHeadExtra;

static inline int32_t gn_attn_store_score(const Glm5NextLayerBuffers *b, GnHeadExtra ex, uint32_t cand)
{
    const Glm5NextLayerWeights *w = b->w;
    const uint32_t *sl = b->slots ? b->slots : b->positions;
    float *ovr = cand == 0u ? ex.idx_send : 0;
    bool al_k = LmIsAligned16(b->index_key_bf16) && LmIsAligned16(b->index_gate_bf16);
    if (al_k && LmIsAligned16(w->index_norm_weight) && LmIsAligned16(w->index_norm_bias)) {
        if (GN_K2(Glm5NextSkl2_g5n_dsa_pre_store_256, b->rows, 3u, b->stream,
            b->q_compressed_bf16, w->q_a_norm, b->kv_slot_bf16, w->kv_a_norm, b->index_key_bf16,
            w->index_norm_weight, w->index_norm_bias, b->index_gate_bf16, &b->cache, &b->index_cache,
            b->sequence_of_row, sl, b->rows, ex.kv_all, ex.total_ctx, G5N_QA,
            (float)G5N_EPS, (float)SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON, G5N_PAGE_SLOTS) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        return gn_index_score(b, ex.ctx, 3u, G5N_SELECTED, ovr);
    }
    if (GN_K1(NormSkl2_bf16_rmsnorm_pdl_bf16x8, b->rows, b->stream,
            b->q_compressed_bf16, w->q_a_norm, b->q_compressed_bf16, G5N_QA, G5N_QA, (float)G5N_EPS) !=
            SPARK_GPU_SUCCESS ||
        GN_K1(NormSkl2_bf16_rmsnorm_pdl_bf16x8, b->rows, b->stream,
            b->kv_slot_bf16, w->kv_a_norm, b->kv_slot_bf16, G5N_LATENT, G5N_LATENT, (float)G5N_EPS) !=
            SPARK_GPU_SUCCESS ||
        LmKvShardStoreLaunchC(b->cache, b->kv_slot_bf16, b->sequence_of_row, sl, b->rows,
            G5N_LATENT, G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, b->stream) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    if (ex.kv_all != 0 && ex.total_ctx != 0u &&
        GN_K1(Glm5NextSkl2_g5n_copy_new_kv_256, b->rows, b->stream,
            b->kv_slot_bf16, sl, ex.kv_all, b->rows, ex.total_ctx) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_index_score(b, ex.ctx, 1u, G5N_SELECTED, ovr);
}

static inline uint32_t gn_mla_weights_ok(const Glm5NextLayerBuffers *b)
{
    const Glm5NextLayerWeights *w = b->w;
    if (!w->attn_norm || !w->q_a || !w->q_a_norm || !w->q_b)
        return 0u;
    if (!w->kv_a || !w->kv_a_norm || !b->kv_b_key)
        return 0u;
    return (uint32_t)(b->kv_b_value && w->attn_output);
}

static inline int32_t gn_attn_head(const Glm5NextLayerBuffers *b, GnHeadExtra ex)
{
    uint32_t ls = SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(ex.ctx), b->index_owner_degree);
    uint32_t cand = gn_index_candidates(b->rows, ls), fused = 0u;
    if (gn_mla_weights_ok(b) == 0u)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    int32_t st = gn_prenorm(b, b->w->attn_norm);
    if (st == LM_LAUNCH_OK)
        st = gn_attn_proj_in(b, ex.ctx, &fused);
    if (st == LM_LAUNCH_OK && ex.ctx > G5N_SELECTED && fused == 0u)
        st = gn_index_head_proj(b, G5N_SELECTED);
    if (st == LM_LAUNCH_OK)
        st = gn_attn_store_score(b, ex, cand);
    if (st == LM_LAUNCH_OK && ex.ctx > G5N_SELECTED && cand != 0u) {
        SparkKvShard sh = {b->index_owner_degree, b->index_owner_rank, 1u};
        if (LmTopkExactRowsLaunchC(b->index_local_scores, b->rows, ls, gn_index_keep(),
                b->selected_pools, b->stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
            LmIndexShardCandidatePackLaunchC(sh, b->index_local_scores, ls, b->selected_pools,
                gn_index_keep(), b->rows, ex.idx_send ? (void *)ex.idx_send : (void *)b->selection_scores,
                b->stream) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
        st = gn_launched();
    }
    return (st == LM_LAUNCH_OK && ex.proj_q != 0u) ? gn_attn_query_proj(b) : st;
}

static inline int32_t gn_index_select(
    const Glm5NextLayerBuffers *b,
    uint32_t ctx,
    const float *g_ovr,
    uint64_t peer_f,
    uint32_t fill_dense)
{
    uint32_t pools = SparkGlm5NextIndexCpPools(ctx), deg = b->index_owner_degree;
    uint32_t ls = SparkGlm5NextIndexCpLocalStride(pools, deg);
    const float *g = g_ovr ? g_ovr : b->index_gathered_scores;
    if (ctx <= G5N_SELECTED)
        return LM_LAUNCH_OK;
    SparkGpuError se;
    if (gn_index_candidates(b->rows, ls) != 0u) {
        uint64_t ps = peer_f != 0u ? peer_f / 2u : (uint64_t)SparkGlm5NextIndexCpGatherSequences(
            b->rows, 2u * gn_index_keep()) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS / 2u;
        se = LmIndexShardCandidateScatterLaunchC(g, ps, deg, gn_index_keep(),
            b->rows, pools, b->selection_scores, b->stream);
    } else {
        uint64_t ps = peer_f != 0u ? peer_f
            : (uint64_t)SparkGlm5NextIndexCpGatherSequences(b->rows, ls) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
        se = GN_K1(Glm5NextSkl2_g5n_pool_permute_256, b->rows, b->stream, g, b->selection_scores,
            pools, ls, ps * 4u, deg, b->sequence_of_row, b->context_length, b->positions,
            G5N_SELECTED, (uint32_t)(b->sequence_of_row && b->context_length), (uint32_t)(b->positions != 0));
    }
    if (se != SPARK_GPU_SUCCESS ||
        LmTopkExactRowsLaunchC(b->selection_scores, b->rows, pools, gn_index_keep(), b->selected_pools,
            b->stream, b->sequence_of_row, b->context_length, b->positions, G5N_SELECTED, G5N_KPOOL) !=
            SPARK_GPU_SUCCESS ||
        GN_K1(Glm5NextSkl2_g5n_pool_expand_256, b->rows, b->stream, b->selected_pools, b->sequence_of_row,
            b->context_length, b->positions, b->selected_positions, b->rows, G5N_SELECTED, fill_dense) !=
            SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_launched();
}

static inline int32_t gn_attn_output(const Glm5NextLayerBuffers *b)
{
    if (LmPerHeadProjectChainLaunchC(G5N_LATENT, G5N_VALUE, G5N_LATENT, 0u, G5N_VALUE,
        b->attention_latent_bf16, (const uint16_t *)b->kv_b_value, b->attention_value_bf16,
        b->attn_heads, b->rows, b->stream, b->row_invariant, b->prefill_wave) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_linear(b, b->attention_value_bf16, b->w->attn_output, b->attention_out_bf16,
        GN_KN(b->attn_output_columns, G5N_HIDDEN));
}

static inline int32_t gn_dense_mlp(const Glm5NextLayerBuffers *b)
{
    const Glm5NextLayerWeights *w = b->w;
    if (!w->post_attn_norm || !w->dense_gate_up || !w->dense_down)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    int32_t st = gn_prenorm(b, w->post_attn_norm);
    if (st == LM_LAUNCH_OK)
        st = gn_linear(b, b->normed_bf16, w->dense_gate_up, b->gate_up_bf16, GN_KN(G5N_HIDDEN, b->dense_gate_up_rows));
    if (st != LM_LAUNCH_OK)
        return st;
    if (GN_K1(NormSkl2_lm_clamped_up_gate_pdl, b->rows, b->stream,
        b->gate_up_bf16, b->intermediate_bf16, b->dense_intermediate, (float)G5N_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_linear(b, b->intermediate_bf16, w->dense_down, b->attention_out_bf16,
        GN_KN(b->dense_intermediate, G5N_HIDDEN));
}

static inline int32_t gn_moe_route(const Glm5NextLayerBuffers *b, uint32_t skip_build)
{
    const Glm5NextLayerWeights *w = b->w;
    if (!w->post_attn_norm || !w->router || !w->router_correction)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    if (!w->shared_gate_up || !w->shared_down)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    int32_t st = gn_prenorm(b, w->post_attn_norm);
    if (st != LM_LAUNCH_OK)
        return st;
    if (b->prefill_wave != 0u)
        st = LmStreamGemmDenseC(LM_FMT_BF16, w->router, LmScaleTensorNone(), b->normed_bf16, 0, b->router_logits,
            b->rows, G5N_HIDDEN, G5N_EXPERTS, G5N_EXPERTS, 0u, b->sms, b->stream);
    else if (b->row_invariant != 0u && b->rows > LM_SKINNY_ROWS_WIDE &&
        LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->router))
        st = gn_exact_linear((GnExactReq){
            b->normed_bf16, w->router, 0, b->router_logits, b->rows, G5N_HIDDEN, G5N_EXPERTS, 1u, b->stream
        });
    else
        st = LmDenseRowsC(LM_FMT_BF16, w->router, LmScaleTensorNone(), b->normed_bf16, 0, b->router_logits,
            b->rows, G5N_HIDDEN, G5N_EXPERTS, b->row_invariant, b->sms, b->stream);
    if (st != LM_LAUNCH_OK)
        return st;
    int32_t rt;
    if (skip_build)
        rt = LmTopkRouteLaunchC(b->rows, G5N_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits,
            G5N_EXPERTS, b->route_expert, b->route_weight, w->router_correction, 0,
            (float)G5N_ROUTED_SCALE, b->route_fault, b->stream) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    else
        rt = LmTopkRouteBuildC(G5N_EXPERTS, G5N_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits,
            w->router_correction, 0, (float)G5N_ROUTED_SCALE, b->route_fault, b->rows, b->rows * G5N_TOP_K,
            b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token,
            b->expert_w1_rows, G5N_HIDDEN, G5N_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, b->stream);
    return rt != LM_LAUNCH_OK ? rt : gn_launched();
}

static inline int32_t gn_moe_mma_down(
    const Glm5NextLayerBuffers *b,
    uint32_t is_fp8,
    uint32_t tm,
    uint32_t nt,
    uint32_t sout)
{
    static const uint32_t kIds[2][4] = {
        {GLM5NEXTSKL2_g5n_moe_mma_w2_k128_bf16_m16, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_bf16_m32,
         GLM5NEXTSKL2_g5n_moe_mma_w2_k128_bf16_m64, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_bf16_m128},
        {GLM5NEXTSKL2_g5n_moe_mma_w2_k128_fp8_m16, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_fp8_m32,
         GLM5NEXTSKL2_g5n_moe_mma_w2_k128_fp8_m64, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_fp8_m128}
    };
    uint32_t sh = 2u * (tm * (is_fp8 ? 256u : 128u) + 16384u);
    const SparkGpuArg a[9] = {
        SparkGpuArgP(b->expert_w2_weight), SparkGpuArgP(is_fp8 ? b->expert_w2_scale : b->expert_w2_weight),
        SparkGpuArgP(b->intermediate_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w2),
        SparkGpuArgP(b->expert_out_bf16), SparkGpuArgU32(0u), SparkGpuArgU32(nt), SparkGpuArgU32(sout)
    };
    return Glm5NextSkl2LaunchArgs(kIds[is_fp8][CudaStageTileShift(tm) - 4u],
        CudaStagePersistentBlocks(b->sms, sh), 1u, 1u, 256u, 1u, sh, b->stream,
        is_fp8 ? a : a + 1, is_fp8 ? 9u : 8u) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gn_shared_mma_up(const Glm5NextLayerBuffers *b, uint16_t *dst_ovr)
{
    uint32_t tm = b->rows >= 512u ? 32u : 16u;
    SparkGpuError e = (tm == 32u ? Glm5NextSkl2_g5n_shared_mma_w1_act_m32 : Glm5NextSkl2_g5n_shared_mma_w1_act_m16)(
        2u, (b->rows + tm - 1u) / tm, 1u, 3u * (tm * 128u + 16384u), 1u, b->stream,
        b->w->shared_gate_up, b->normed_bf16, dst_ovr ? dst_ovr : b->intermediate_bf16, b->rows);
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t gn_stream_experts(LmWeightFormat fmt, const Glm5NextLayerBuffers *b, uint32_t thr)
{
    bool ok_fmt = fmt == LM_FMT_BF16 || fmt == LM_FMT_FP8 || fmt == LM_FMT_MXFP8 || fmt == LM_FMT_NVFP4;
    return (uint32_t)(ok_fmt && (b->prefill_wave != 0u || (b->rows >= thr && !b->row_invariant)));
}
