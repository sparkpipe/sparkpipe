#pragma once

#include "glm5_next_stage_types.h"
#include "glm5_next_stage_kernels.h"
#include "glm5_next_stage_moe_helpers.h"
#include "glm5_next_stage_attn_helpers.h"

static inline uint32_t gn_moe_fast_ok(uint32_t codec, const Glm5NextLayerBuffers *b)
{
    bool fp8 = codec == SPARK_WEIGHT_CODEC_FP8_E4M3;
    if (!fp8 && codec != SPARK_WEIGHT_CODEC_BF16)
        return 0u;
    if (b->expert_intermediate != 128u || b->shared_intermediate != 128u)
        return 0u;
    if (!b->expert_w1_weight || !b->expert_w2_weight)
        return 0u;
    if (fp8 && (!b->expert_w1_scale || !b->expert_w2_scale))
        return 0u;
    bool w1_al = fp8 ? LmIsAligned16(b->expert_w1_weight) : LmIsAligned32(b->expert_w1_weight);
    if (!w1_al || !LmIsAligned16(b->expert_w2_weight))
        return 0u;
    return (uint32_t)(LmIsAligned32(b->w->shared_gate_up) && LmIsAligned16(b->w->shared_down) &&
        LmIsAligned32(b->normed_bf16));
}

static inline int32_t gn_moe_experts(uint32_t codec, const Glm5NextLayerBuffers *b)
{
    if (!b->expert_w1_weight || !b->expert_w2_weight)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    if (LmWeightCodecScaleEncodingC(codec) != LM_SCALE_ENCODING_NONE && (!b->expert_w1_scale || !b->expert_w2_scale))
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    uint32_t fp8 = (uint32_t)(codec == SPARK_WEIGHT_CODEC_FP8_E4M3);
    Glm5nMoeCtx ctx = {codec, b->rows * G5N_TOP_K, (uint32_t)(b->rows == 1u), fp8, b, LmWeightCodecFormatC(codec)};
    if (gn_moe_fast_ok(codec, b) == 0u)
        return gm_generic_path(&ctx);
    if (!b->prefill_wave && b->rows == 1u) {
        gm_prefetch_shared(b);
        return gm_single_fast(&ctx);
    }
    if (!b->prefill_wave && b->rows <= (fp8 ? 8u : 4u)) {
        gm_prefetch_shared(b);
        return gm_small_fast(&ctx);
    }
    if (!LmIsAligned16(b->intermediate_bf16) || !LmIsAligned16(b->expert_out_bf16))
        return gm_generic_path(&ctx);
    gm_prefetch_shared(b);
    return gm_large_fast(&ctx);
}

static inline void gn_buffer_sizes_tail(
    const Glm5NextModelState *s,
    uint32_t lane,
    uint64_t gf,
    uint64_t sz[G5N_ALL_GPU_PTRS])
{
    uint64_t R = s->base.max_rows, P = R * G5N_TOP_K, D = s->base.tp_degree;
    uint64_t qs = SparkGlm5NextKvShardQueryStride(s->base.max_rows, s->base.tp_degree);
    uint64_t ps = SparkGlm5NextKvShardPartialStrideCapacity(s->base.tp_degree, s->base.max_rows);
    uint64_t kh = G5N_KDA_HEADS / D, rqk = kh * G5N_KDA_KEY, mh = G5N_HEADS / D;
    uint64_t inter = gn_u64_max(P * (G5N_EXPERT_INTER / D), R * (G5N_DENSE_INTER / D));
    uint64_t ml = (uint64_t)(lane == 0u), rep = ml * G5N_KDA_LAYERS * s->verify_rows;
    const uint64_t tail[29] = {
        R * gn_u64_max(rqk, G5N_LATENT) * 2u, R * mh * G5N_LATENT * 2u, R * mh * G5N_VALUE * 2u, R * G5N_HIDDEN * 2u,
        inter * 4u, inter * 2u, P * G5N_HIDDEN * 2u, R * G5N_HIDDEN * 2u,
        R * G5N_EXPERTS * 4u, P * 4u, P * 4u, P * 4u, P * 4u,
        (G5N_EXPERTS + 1u) * 4u, (G5N_EXPERTS + 1u) * 4u, (G5N_EXPERTS + 1u) * 4u,
        D * (qs + gf * 2u) * 2u, D * ps * 4u, D * ps * 4u,
        R * G5N_HIDDEN * 2u, 4u, (uint64_t)s->base.slots * 4u, (uint64_t)s->base.slots * 4u,
        ml * G5N_KDA_LAYERS * s->base.slots * s->kda_state_slot_bytes,
        ml * 3u * G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes,
        rep * 3u * rqk * 2u, rep * rqk * 4u, rep * kh * 4u,
        (uint64_t)(rep != 0u) * LmDeltaRuleSnapshotBytes((uint32_t)kh, G5N_KDA_KEY, G5N_KDA_VALUE)
    };
    memcpy(sz + 29u, tail, sizeof(tail));
}

static inline void gn_buffer_sizes(const Glm5NextModelState *s, uint32_t lane, uint64_t sz[G5N_ALL_GPU_PTRS])
{
    uint64_t R = s->base.max_rows, D = s->base.tp_degree;
    uint64_t gf = (uint64_t)SparkGlm5NextIndexCpGatherSequences(
        s->base.max_rows, gn_local_stride(s, s->context_capacity)) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
    uint64_t qs = SparkGlm5NextKvShardQueryStride(s->base.max_rows, s->base.tp_degree);
    uint64_t kh = G5N_KDA_HEADS / D, rqk = kh * G5N_KDA_KEY, mh = G5N_HEADS / D;
    const uint64_t head[29] = {
        R * G5N_HC_FLAT * 2u, R * G5N_HC_FLAT * 2u, R * G5N_HIDDEN * 2u, R * G5N_HIDDEN * 2u,
        R * G5N_HC_MIX * 4u, R * G5N_HC * 4u, R * G5N_HC * 4u, R * G5N_HC * G5N_HC * 4u,
        R * G5N_QA * 2u, R * gn_u64_max(mh * G5N_NOPE, rqk) * 2u, (gn_u64_max(R * mh * G5N_LATENT, qs) + gf * 2u) * 2u,
        R * G5N_INDEX_QUERY * 2u, R * G5N_INDEX_DIM * 2u, R * G5N_INDEX_HEADS * 2u,
        R * G5N_INDEX_DIM * 2u, R * G5N_INDEX_PACKED * 2u, R * gn_index_keep() * 4u, R * G5N_INDEX_WIDTH * 4u,
        R * SparkGlm5NextIndexCpPools(s->context_capacity) * 4u, gf * 4u,
        R * (3u * rqk + kh) * 2u, R * 4u * G5N_KDA_LOW_RANK, R * G5N_KDA_LOW_RANK * 2u, R * G5N_KDA_LOW_RANK * 2u,
        R * kh * 2u, R * rqk * 2u, R * rqk * 2u, R * rqk * 4u, R * kh * 4u
    };
    memcpy(sz, head, sizeof(head));
    gn_buffer_sizes_tail(s, lane, gf, sz);
}

static inline SparkStatus gn_alloc_buffers(Glm5NextModelState *s, uint32_t lane)
{
    uint64_t sz[G5N_ALL_GPU_PTRS];
    gn_buffer_sizes(s, lane, sz);
    char *base = (char *)&s->streams;
    for (uint32_t i = 0u; i < G5N_ALL_GPU_PTRS; ++i) {
        void *p = 0;
        if (sz[i] != 0u && (SparkGpuMalloc(&p, (size_t)sz[i]) != SPARK_GPU_SUCCESS ||
            SparkGpuMemset(p, 0, (size_t)sz[i]) != SPARK_GPU_SUCCESS)) {
            if (p != 0)
                (void)SparkGpuFree(p);
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
        memcpy(base + i * sizeof(void *), &p, sizeof(p));
    }
    if (lane != 0u)
        return SPARK_STATUS_OK;
    s->base.kv_error_tag = s->cfg->tag;
    return CudaStageAllocKvErrorN(&s->base.kv_error_host, &s->base.kv_error, 1u);
}

static inline void gn_free_gpu_range(Glm5NextModelState *st, uint32_t count)
{
    char *base = (char *)&st->streams;
    for (uint32_t i = 0u; i < count; ++i) {
        void *p = 0, *z = 0;
        memcpy(&p, base + i * sizeof(void *), sizeof(p));
        if (p != 0) {
            (void)SparkGpuFree(p);
            memcpy(base + i * sizeof(void *), &z, sizeof(z));
        }
    }
}

static inline void gn_state_free(Glm5NextModelState *s)
{
    if (s->lane_scratch != 0) {
        gn_free_gpu_range(s->lane_scratch, G5N_SCRATCH_PTRS);
        free(s->lane_scratch);
        s->lane_scratch = 0;
    }
    gn_free_gpu_range(s, G5N_ALL_GPU_PTRS);
    CudaStageFreeKvErrorN(&s->base.kv_error_host, &s->base.kv_error);
    for (uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l) {
        free(s->base.lane_states[l]);
        s->base.lane_states[l] = 0;
    }
    free(s->entries);
    s->entries = 0;
}

static inline void gn_bind_layer_state(
    const Glm5NextModelState *s,
    const SparkStageRunnerStep *step,
    const Glm5NextLayerWeights *w,
    Glm5NextLayerBuffers *b)
{
    if (step->tree != 0u) {
        b->slots = step->slots;
        b->fork_positions = step->fork_positions;
        b->slot_offsets = step->slot_offsets;
        b->parent_rows = step->parent_rows;
        b->state_loads = step->state_loads;
        b->state_saves = step->state_saves;
        b->kda_snapshots = s->kda_snapshots;
    }
    if (w->kda_ordinal != G5N_NO_ORDINAL) {
        uint64_t ws = (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes;
        uint64_t w0 = (uint64_t)w->kda_ordinal * s->base.slots * s->kda_window_slot_bytes;
        b->kda_state_pool = s->kda_state + (uint64_t)w->kda_ordinal * s->base.slots * s->kda_state_slot_bytes;
        b->kda_state_slot_bytes = (uint32_t)s->kda_state_slot_bytes;
        b->kda_q_window = (uint16_t *)(s->kda_windows + w0);
        b->kda_k_window = (uint16_t *)(s->kda_windows + ws + w0);
        b->kda_v_window = (uint16_t *)(s->kda_windows + 2u * ws + w0);
        b->kda_q_input = b->q_bf16;
        b->kda_k_input = b->kv_slot_bf16;
        b->kda_v_input = b->gate_up_bf16;
        if (step->commit == 0u) {
            uint64_t rep = (uint64_t)w->kda_ordinal * s->verify_rows, rqk = (uint64_t)b->kda_heads * G5N_KDA_KEY;
            b->kda_q_input = s->replay_inputs + rep * 3u * rqk;
            b->kda_k_input = b->kda_q_input + s->verify_rows * rqk;
            b->kda_v_input = b->kda_k_input + s->verify_rows * rqk;
            b->kda_retention = s->replay_retention + rep * rqk;
            b->kda_write_gate = s->replay_write_gate + rep * b->kda_heads;
        }
    }
    if (w->dsa_ordinal != G5N_NO_ORDINAL) {
        b->cache = s->latent_views[w->dsa_ordinal];
        b->index_cache = s->index_views[w->dsa_ordinal];
    }
}

static inline void gn_bind_layer(
    const Glm5NextModelState *s,
    const SparkStageRunnerStep *step,
    uint32_t layer,
    SparkGpuStream stream,
    Glm5NextLayerBuffers *b)
{
    const Glm5NextLayerWeights *w = &s->layers[layer];
    uint32_t D = s->base.tp_degree, heads = G5N_HEADS / D, ei = G5N_EXPERT_INTER / D;
    uint32_t pf = (uint32_t)(step->commit != 0u && step->last_rows_only != 0u && step->tree == 0u);
    uint64_t kv_off = (uint64_t)s->base.tp_rank * heads * G5N_LATENT;
    *b = (Glm5NextLayerBuffers){
        .w = w, .stream = stream, .rows = step->rows, .seqs = step->sequences, .commit = step->commit,
        .sms = step->multiprocessors, .layer_index = layer, .tp_rank = s->base.tp_rank, .attn_heads = heads,
        .q_b_rows = heads * G5N_NOPE, .attn_output_columns = heads * G5N_VALUE,
        .dense_gate_up_rows = 2u * G5N_DENSE_INTER / D, .dense_intermediate = G5N_DENSE_INTER / D,
        .expert_w1_rows = 2u * ei, .expert_intermediate = ei, .shared_gate_up_rows = 2u * ei, .shared_intermediate = ei,
        .kda_heads = G5N_KDA_HEADS / D, .row_invariant = (uint32_t)(step->commit == 0u),
        .kv_b_key = w->kv_b_key ? (const uint16_t *)w->kv_b_key + kv_off * G5N_NOPE : 0,
        .kv_b_value = w->kv_b_value ? (const uint16_t *)w->kv_b_value + kv_off * G5N_VALUE : 0,
        .route_fault = step->route_fault, .kda_state_index = step->recurrent_index,
        .sequence_row_begin = step->sequence_row_begin, .sequence_row_indices = step->sequence_row_indices,
        .shard_query_stride = SparkGlm5NextKvShardQueryStride(step->rows, D),
        .shard_partial_stride = SparkGlm5NextKvShardPartialStride(step->rows, D, UINT32_MAX),
        .sequence_of_row = step->sequence_of_row, .context_length = step->context_length, .positions = step->positions,
        .index_owner_rank = s->base.tp_rank, .index_owner_degree = D,
        .single_sequence = (uint32_t)(step->sequences == 1u),
        .prefill_unified = (uint32_t)(pf != 0u && step->sequences == 1u), .prefill_wave = pf,
        .index_gathered_scores = (const float *)s->shard_query_gathered
    };
    memcpy(&b->hidden_bf16, &s->streams, G5N_BOUND_PTRS * sizeof(void *));
    gn_bind_layer_state(s, step, w, b);
}

static inline SparkStatus gn_latent_shard_of(const void *m, const SparkStageRunnerKv *kv, SparkKvShard *sh)
{
    const Glm5NextModelState *s = (const Glm5NextModelState *)m;
    *sh = SparkGlm5NextKvShardLatent(s->base.tp_rank, s->base.tp_degree);
    if (kv->context_shard.degree != sh->degree || kv->context_shard.rank != sh->rank ||
        kv->context_shard.grain != sh->grain)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SPARK_STATUS_OK;
}

static inline SparkStatus gn_index_shard_of(const void *m, const SparkStageRunnerKv *kv, SparkKvShard *sh)
{
    const Glm5NextModelState *s = (const Glm5NextModelState *)m;
    (void)kv;
    *sh = SparkGlm5NextKvShardIndex(s->base.tp_rank, s->base.tp_degree);
    return SPARK_STATUS_OK;
}

static inline void gn_kv_descs(CudaStageKvViewDesc kv[2])
{
    kv[0] = (CudaStageKvViewDesc){
        .pool = 0u, .layers = G5N_DSA_LAYERS, .page_slots = G5N_PAGE_SLOTS, .page_bytes = G5N_KV_PAGE_BYTES,
        .slot_bytes = G5N_KV_SLOT_BYTES, .views_offset = offsetof(Glm5NextModelState, latent_views),
        .shard_of = gn_latent_shard_of
    };
    kv[1] = (CudaStageKvViewDesc){
        .pool = 1u, .layers = G5N_DSA_LAYERS, .page_slots = G5N_PAGE_SLOTS, .page_bytes = G5N_INDEX_KV_PAGE_BYTES,
        .slot_bytes = G5N_INDEX_KV_SLOT_BYTES, .views_offset = offsetof(Glm5NextModelState, index_views),
        .shard_of = gn_index_shard_of
    };
}

static inline uint32_t gn_recurrent_parts(const void *m, CudaStageRecurrent *p)
{
    const Glm5NextModelState *s = (const Glm5NextModelState *)m;
    uint64_t w = (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes;
    p[0] = (CudaStageRecurrent){s->kda_state, s->kda_state_slot_bytes, G5N_KDA_LAYERS};
    for (uint32_t i = 0u; i < 3u; ++i)
        p[i + 1u] = (CudaStageRecurrent){s->kda_windows + i * w, s->kda_window_slot_bytes, G5N_KDA_LAYERS};
    return 4u;
}

static inline SparkStatus gn_latent_attn(
    Glm5NextModelState *s,
    const Glm5NextLayerBuffers *b,
    const SparkStageRunnerStep *step,
    uint32_t ctx,
    SparkGpuStream stream)
{
    Glm5AttnCtx a = {.s = s, .b = b, .step = step, .ctx = ctx, .stream = stream};
    ga_setup(&a);
    if (a.prefill_ok != 0u)
        return ga_prefill(&a);
    return a.deg == 1u ? ga_single(&a) : ga_multi(&a);
}

static inline SparkStatus gn_tap_streams(
    const Glm5NextModelState *s,
    const Glm5NextFrame *f,
    const uint16_t *streams,
    uint32_t layer)
{
    if (!s->tap_slab || s->tap_output[layer] < 0)
        return SPARK_STATUS_OK;
    uint64_t off = (uint64_t)f->step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[layer] * G5N_HIDDEN;
    return GN_K2(NormSkl2_lm_stream_mean_rows_pdl, (G5N_HIDDEN + G5N_THREADS - 1u) / G5N_THREADS,
        f->step->rows, f->stream, streams, s->tap_slab + off,
        f->step->rows, G5N_HC, G5N_HIDDEN, s->tap_stride) == SPARK_GPU_SUCCESS
        ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus gn_hyper_norm(
    Glm5NextModelState *s,
    Glm5NextFrame *f,
    uint32_t layer,
    Glm5NextPart part)
{
    const uint16_t *si = f->stream_bank != 0u ? s->snapshot : s->streams;
    uint16_t *so = f->stream_bank != 0u ? s->streams : s->snapshot;
    const uint16_t *po = f->post_pending != 0u ? f->b.attention_out_bf16 : 0;
    f->b.prenormed = 1u;
    if (f->post_pending != 0u) {
        f->stream_bank ^= 1u;
        f->post_pending = 0u;
    }
    SparkStatus st = CudaStageCheckLaunch(s->cfg->tag, gn_hc_post_norm(&f->b, si, po, so, part),
        part == GLM5_NEXT_FFN_PART ? "ffn hc site" : "attention hc site", layer, 1u);
    return (st == SPARK_STATUS_OK && part != GLM5_NEXT_FFN_PART && layer > 0u)
        ? gn_tap_streams(s, f, so, layer - 1u) : st;
}

static inline uint32_t gn_step_ok(const Glm5NextModelState *s, const SparkStageRunnerStep *step)
{
    if (!s->base.kv_attached || !step->rows || step->rows > s->base.max_rows)
        return 0u;
    if (!step->sequences || step->sequences > s->base.slots || (!step->commit && step->rows > s->verify_rows))
        return 0u;
    if (!step->recurrent_index || !step->sequence_row_begin || !step->sequence_row_indices)
        return 0u;
    if (!step->tree)
        return 1u;
    if (step->commit != 0u || step->sequences != 1u || !s->kda_snapshots)
        return 0u;
    if (!step->slots || !step->fork_positions || !step->slot_offsets)
        return 0u;
    return (uint32_t)(step->parent_rows && step->state_loads && step->state_saves);
}

static inline SparkStatus gn_step_begin(
    void *model,
    const SparkStageRunnerStep *step,
    void *frame_void,
    void *stream_void)
{
    Glm5NextModelState *s = (Glm5NextModelState *)model;
    Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
    uint32_t ctx = (step->commit != 0u && step->gather_context != 0u && step->gather_context <= s->context_capacity)
        ? step->gather_context : s->context_capacity;
    *f = (Glm5NextFrame){.step = step, .stream = (SparkGpuStream)stream_void,
        .context = ctx < G5N_KPOOL ? G5N_KPOOL : ctx};
    if (gn_step_ok(s, step) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (GN_K2(Glm5NextSkl2_hc_expand_streams_256, ((G5N_HIDDEN >> 3u) + G5N_THREADS - 1u) / G5N_THREADS,
        step->rows, f->stream, step->hidden_bf16, s->streams, G5N_HC, G5N_HIDDEN, step->rows) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    return SPARK_STATUS_OK;
}

static inline void gn_bind_expert_ptrs(Glm5NextLayerBuffers *b, uint32_t codec, const void *w1, const void *w2)
{
    b->expert_w1_weight = w1;
    b->expert_w2_weight = w2;
    if (LmWeightCodecScaleEncodingC(codec) != LM_SCALE_ENCODING_NONE) {
        b->expert_w1_scale = (const uint8_t *)w1 - b->w->expert_w1_offset + b->w->expert_w1_scale_offset;
        b->expert_w2_scale = (const uint8_t *)w2 - b->w->expert_w2_offset + b->w->expert_w2_scale_offset;
    }
}

static inline SparkStatus gn_step_routed(Glm5NextModelState *s, Glm5NextFrame *f, uint32_t layer)
{
    const SparkStageRunnerServices *sv = s->base.services;
    uint32_t codec = s->cfg->expert_codec, pairs = f->step->rows * G5N_TOP_K, ahead = 0u;
    const void *w1 = 0, *w2 = 0;
    bool try_ah = f->step->rows == 1u && sv->expert_weights_ahead != 0;
    if (try_ah && sv->expert_weights_ahead(sv->context, layer, pairs, &w1, &w2) == SPARK_STATUS_OK && w1 && w2) {
        ahead = 1u;
        gn_bind_expert_ptrs(&f->b, codec, w1, w2);
    }
    uint32_t skip = (uint32_t)(ahead && !f->b.prefill_wave && gn_moe_fast_ok(codec, &f->b) != 0u);
    SparkStatus st = CudaStageCheckLaunch(s->cfg->tag, gn_moe_route(&f->b, skip), "moe route", layer, 1u);
    if (st == SPARK_STATUS_OK && ahead == 0u) {
        st = sv->expert_weights(sv->context, layer, f->b.group_row_offset, pairs, &w1, &w2);
        if (st == SPARK_STATUS_OK)
            gn_bind_expert_ptrs(&f->b, codec, w1, w2);
    }
    if (st == SPARK_STATUS_OK) {
        st = CudaStageCheckLaunch(s->cfg->tag, gn_moe_experts(codec, &f->b), "moe experts", layer, 1u);
        sv->layer_done(sv->context, layer);
    }
    return st;
}

static inline SparkStatus gn_step_layer_tail(Glm5NextModelState *s, Glm5NextFrame *f, uint32_t layer)
{
    if (layer + 1u < G5N_LAYERS) {
        f->post_pending = 1u;
        return SPARK_STATUS_OK;
    }
    const uint16_t *src = f->stream_bank != 0u ? s->snapshot : s->streams;
    uint32_t rows = f->step->rows;
    f->stream_bank = 0u;
    int32_t pe;
    if (LmIsAligned16(f->b.attention_out_bf16) && LmIsAligned16(src) && LmIsAligned16(s->streams))
        pe = GN_K1(Glm5NextSkl2_g5n_hc_post_vec_256, rows, f->stream,
            f->b.attention_out_bf16, src, f->b.hc_post_f32, f->b.hc_comb_f32, s->streams, rows) == SPARK_GPU_SUCCESS
            ? gn_launched() : LM_LAUNCH_ERR_LAUNCH;
    else
        pe = LmHcPostBf16_4C(1u, rows, G5N_HIDDEN / G5N_THREADS, f->stream,
            f->b.attention_out_bf16, src, f->b.hc_post_f32, f->b.hc_comb_f32, s->streams, G5N_HIDDEN) ==
            SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    SparkStatus st = CudaStageCheckLaunch(s->cfg->tag, pe, "ffn hc post", layer, 1u);
    return st != SPARK_STATUS_OK ? st : gn_tap_streams(s, f, s->streams, layer);
}

static inline SparkStatus gn_step_layer(void *model, void *frame_void, uint32_t layer, void *queue)
{
    Glm5NextModelState *s = (Glm5NextModelState *)model;
    Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
    uint64_t ar = GN_RWIRE(SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, 0u, f->step->rows);
    (void)queue;
    gn_bind_layer(s, f->step, layer, f->stream, &f->b);
    SparkStatus st = gn_hyper_norm(s, f, layer, GLM5_NEXT_ATTENTION_PART);
    if (st == SPARK_STATUS_OK) {
        if (SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(layer)) {
            CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
            st = CudaStageCheckLaunch(s->cfg->tag, gn_kda(&f->b), "kda", layer, 1u);
            CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
        } else {
            st = gn_latent_attn(s, &f->b, f->step, f->context, f->stream);
        }
    }
    if (st == SPARK_STATUS_OK)
        st = gn_round_wire(s, f->stream, ar, f->b.attention_out_bf16, f->b.attention_out_bf16);
    if (st == SPARK_STATUS_OK) {
        f->post_pending = 1u;
        st = gn_hyper_norm(s, f, layer, GLM5_NEXT_FFN_PART);
    }
    if (st == SPARK_STATUS_OK) {
        if (layer >= G5N_FIRST_ROUTED) {
            st = gn_step_routed(s, f, layer);
        } else {
            st = CudaStageCheckLaunch(s->cfg->tag, gn_dense_mlp(&f->b), "dense mlp", layer, 1u);
            s->base.services->layer_done(s->base.services->context, layer);
        }
    }
    if (st == SPARK_STATUS_OK)
        st = gn_round_wire(s, f->stream, ar, f->b.attention_out_bf16, f->b.attention_out_bf16);
    return st != SPARK_STATUS_OK ? st : gn_step_layer_tail(s, f, layer);
}

static inline SparkStatus gn_step_end(void *model, void *frame_void, SparkStatus st, void *queue)
{
    Glm5NextModelState *s = (Glm5NextModelState *)model;
    Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
    (void)queue;
    if (st != SPARK_STATUS_OK)
        return st;
    uint32_t rows = f->step->rows;
    if (GN_K1(Glm5NextSkl2_hc_streams_mean_256, rows, f->stream,
            s->streams, s->streams_mean, G5N_HIDDEN, rows) != SPARK_GPU_SUCCESS ||
        GN_K1(NormSkl2_bf16_rmsnorm_pdl_bf16x8, rows, f->stream,
            s->streams_mean, s->final_norm, f->step->hidden_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS) !=
            SPARK_GPU_SUCCESS ||
        SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS)
        return SPARK_STATUS_INTERNAL_ERROR;
    s->steps++;
    if (rows > f->step->sequences)
        s->prefill_rows += rows;
    return SPARK_STATUS_OK;
}

CUDA_STAGE_DEFINE_STEP(gn_step, gn_step_begin, gn_step_layer, gn_step_end, Glm5NextFrame, G5N_LAYERS)

static inline uint32_t gn_open_req_ok(const Glm5NextConfig *cfg, const SparkStageRunnerConfiguration *cf)
{
    if (cf->stage_count != 1u || cf->tp_degree != cfg->tp_degree || cf->tp_degree == 0u || cf->tp_rank >= cf->tp_degree)
        return 0u;
    if (!cf->max_input_row_count || !cf->state_budget_bytes || !cf->kv_pages_per_sequence)
        return 0u;
    if (cf->tp_degree > 1u && !cf->device_collective)
        return 0u;
    return (uint32_t)(cf->resident_sequence_capacity <= cf->max_active_sequence_count);
}

static inline uint32_t gn_open_shards_ok(const Glm5NextModelState *s)
{
    uint32_t D = s->base.tp_degree, cap = s->collective_capacity;
    if (D > SPARK_KV_SHARD_MAX_DEGREE || (G5N_HEADS % D) != 0u || (G5N_KDA_HEADS % D) != 0u)
        return 0u;
    if ((G5N_EXPERTS % D) != 0u || (G5N_DENSE_INTER % D) != 0u || (G5N_EXPERT_INTER % D) != 0u)
        return 0u;
    if (!SparkKvShardValid(SparkGlm5NextKvShardLatent(0u, D), G5N_PAGE_SLOTS) ||
        !SparkKvShardValid(SparkGlm5NextKvShardIndex(0u, D), G5N_PAGE_SLOTS))
        return 0u;
    if (D <= 1u)
        return 1u;
    uint32_t ls = gn_local_stride(s, s->context_capacity), keep2 = 2u * gn_index_keep();
    uint32_t sr = s->base.max_rows < G5N_POOL_ROWS_MIN - 1u ? s->base.max_rows : G5N_POOL_ROWS_MIN - 1u;
    uint32_t is_s = SparkGlm5NextIndexCpGatherSequences(sr, ls);
    uint32_t is_l = SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, ls > keep2 ? keep2 : ls);
    if ((is_s > is_l ? is_s : is_l) > cap || s->base.max_rows > cap)
        return 0u;
    return (uint32_t)(SparkGlm5NextKvShardPartialSequences(s->base.max_rows, D, UINT32_MAX) <= cap &&
        SparkGlm5NextKvShardQuerySequences(s->base.max_rows, D) <= cap);
}

static inline SparkStatus gn_alloc_lanes(Glm5NextModelState *s)
{
    Glm5NextModelState *donor = (Glm5NextModelState *)malloc(sizeof(*donor));
    if (!donor)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    *donor = *s;
    memset(&donor->streams, 0, G5N_SCRATCH_PTRS * sizeof(void *));
    s->lane_scratch = donor;
    for (uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l) {
        s->base.lane_states[l] = calloc(1u, sizeof(Glm5NextModelState));
        if (!s->base.lane_states[l])
            return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    return gn_alloc_buffers(donor, 1u);
}

static inline void gn_fill_geometry(Glm5NextModelState *s, SparkStageRunnerModelGeometry *g)
{
    CudaStageKvViewDesc kv[2];
    CudaStageRecurrent parts[4];
    *g = (SparkStageRunnerModelGeometry){
        .hidden = G5N_HIDDEN, .vocab = G5N_VOCAB, .total_layers = G5N_LAYERS, .layer_count = G5N_LAYERS,
        .rms_epsilon = G5N_EPS, .pack_bytes = s->file_bytes,
        .embed_offset = g->embed_offset, .embed_bytes = g->embed_bytes, .embed_rows = g->embed_rows,
        .head_offset = g->head_offset, .head_bytes = g->head_bytes, .head_rows = g->head_rows,
        .head_prenormed = 1u, .kv_shard = SparkGlm5NextKvShardLatent(s->base.tp_rank, s->base.tp_degree),
        .recurrent_bytes = CudaStageRecurrentBytes(parts, gn_recurrent_parts(s, parts)),
        .tree_verify = (uint32_t)(s->verify_rows != 0u), .tree_slot_grain = G5N_KPOOL * s->base.tp_degree,
        .experts = G5N_EXPERTS, .top_k = G5N_TOP_K,
        .expert_w1_offset = s->expert_w1_offset, .expert_w2_offset = s->expert_w2_offset
    };
    gn_kv_descs(kv);
    CudaStageKvGeometryC(kv, 2u, g);
}

static inline void gn_init_ordinals(Glm5NextModelState *s)
{
    for (uint32_t l = 0u; l < G5N_LAYERS; ++l) {
        s->tap_output[l] = -1;
        s->layers[l].kda_ordinal = gn_kda_ordinal(l);
        s->layers[l].dsa_ordinal = SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(l)
            ? G5N_NO_ORDINAL : l / SPARK_GLM5_NEXT_MODEL_ATTENTION_PERIOD;
    }
}

static inline SparkStatus gn_open_with(
    const Glm5NextConfig *cfg,
    const SparkStageRunnerModelOpen *req,
    void **model_out,
    SparkStageRunnerModelGeometry *g)
{
    const SparkStageRunnerConfiguration *cf = req ? req->configuration : 0;
    const SparkStageRunnerServices *sv = req ? req->services : 0;
    if (!cf || !sv || !model_out)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!g || gn_open_req_ok(cfg, cf) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    Glm5NextModelState *s = (Glm5NextModelState *)calloc(1u, sizeof(*s));
    if (!s)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    uint64_t kh = G5N_KDA_HEADS / cf->tp_degree;
    *s = (Glm5NextModelState){
        .base = {.services = sv, .tp_degree = cf->tp_degree, .tp_rank = cf->tp_rank,
                 .max_rows = cf->max_input_row_count, .slots = cf->max_active_sequence_count},
        .spec = {.tag = cfg->tag, .recurrent_parts = gn_recurrent_parts},
        .cfg = cfg, .context_capacity = cf->kv_pages_per_sequence * G5N_PAGE_SLOTS,
        .collective_capacity = cf->device_collective
            ? cf->device_collective->max_active_sequence_count : cf->max_input_row_count,
        .verify_rows = cfg->verify_rows,
        .kda_state_slot_bytes = kh * G5N_KDA_KEY * G5N_KDA_VALUE * 4u,
        .kda_window_slot_bytes = kh * G5N_KDA_KEY * G5N_KDA_CONV * 2u
    };
    s->base.spec = &s->spec;
    gn_init_ordinals(s);
    if (gn_open_shards_ok(s) == 0u) {
        free(s);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *g = (SparkStageRunnerModelGeometry){0};
    SparkStatus st = gn_pack_open(s, cf->rank_pack_path, cfg->expert_codec, g);
    if (st == SPARK_STATUS_OK)
        st = gn_alloc_buffers(s, 0u);
    if (st == SPARK_STATUS_OK)
        st = gn_alloc_lanes(s);
    if (st != SPARK_STATUS_OK) {
        gn_state_free(s);
        free(s);
        return st;
    }
    gn_fill_geometry(s, g);
    *model_out = s;
    return SPARK_STATUS_OK;
}

static inline SparkStatus gn_manifest_check(void *m, const SparkWeightdManifest *mf)
{
    const Glm5NextModelState *s = (const Glm5NextModelState *)m;
    return spw_manifest_check(s->entries, s->entry_count,
        GLM5_NEXT_T_EXPERT_UP_GATE, GLM5_NEXT_T_EXPERT_DOWN, mf);
}

static inline SparkStatus gn_bind_one(Glm5NextModelState *s, SparkWeightdLazyPack *lp, const Glm5NextPackEntry *e)
{
    uint32_t k = e->tensor_kind;
    const void *p = 0;
    bool skip = k == GLM5_NEXT_T_EXPERT_UP_GATE || k == GLM5_NEXT_T_EXPERT_DOWN ||
        k == GLM5_NEXT_T_EMBEDDING || k == GLM5_NEXT_T_LM_HEAD ||
        (e->layer_index >= G5N_LAYERS && e->layer_index != GLM5_NEXT_PACK_GLOBAL_LAYER);
    if (skip)
        return SPARK_STATUS_OK;
    if (SparkWeightdLazyPackSlice(lp, e->payload_offset, e->payload_bytes, &p) != SPARK_STATUS_OK || !p)
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    if (k == GLM5_NEXT_T_FINAL_NORM) {
        s->final_norm = p;
        return SPARK_STATUS_OK;
    }
    uint32_t slot = k - GLM5_NEXT_T_ATTN_NORM - 2u * (uint32_t)(k > GLM5_NEXT_T_EXPERT_DOWN);
    if (k < GLM5_NEXT_T_ATTN_NORM || k > GLM5_NEXT_T_INDEX_COMPRESS_GATE || slot >= 40u)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    memcpy((char *)&s->layers[e->layer_index].attn_norm + (size_t)slot * sizeof(p), &p, sizeof(p));
    return SPARK_STATUS_OK;
}

static inline SparkStatus gn_bind(void *m, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *g)
{
    Glm5NextModelState *s = (Glm5NextModelState *)m;
    (void)g;
    for (uint32_t i = 0u; i < s->entry_count; ++i) {
        SparkStatus st = gn_bind_one(s, lp, &s->entries[i]);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    if (!s->final_norm)
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    return SPARK_STATUS_OK;
}

static inline void gn_state_close(void *m)
{
    Glm5NextModelState *s = (Glm5NextModelState *)m;
    if (s != 0) {
        gn_state_free(s);
        free(s);
    }
}

static inline SparkStatus gn_attach_kv(void *m, const SparkStageRunnerKv *kv)
{
    CudaStageKvViewDesc d[2];
    gn_kv_descs(d);
    return CudaStageKvAttachC(((const Glm5NextModelState *)m)->cfg->tag, d, 2u, m, kv);
}

static inline void gn_lane_fold(Glm5NextModelState *s)
{
    for (uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l) {
        const Glm5NextModelState *c = (const Glm5NextModelState *)s->base.lane_states[l];
        if (!s->base.lane_bound[l] || !c)
            continue;
        s->steps += c->steps - s->base.lane_base[l][0];
        s->base.lane_base[l][0] = c->steps;
        s->prefill_rows += c->prefill_rows - s->base.lane_base[l][1];
        s->base.lane_base[l][1] = c->prefill_rows;
    }
}

static inline SparkStatus gn_lane(
    void *m,
    uint32_t lane,
    const SparkStageRunnerStep *step,
    const SparkStageRunnerServices *sv,
    void **lm)
{
    Glm5NextModelState *s = (Glm5NextModelState *)m;
    if (lane >= SPARK_STAGE_RUNNER_LANES || !step || !sv || !lm)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!s->base.lane_states[lane] || !s->lane_scratch)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (step->rows > s->base.max_rows || step->commit == 0u)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    gn_lane_fold(s);
    Glm5NextModelState *copy = (Glm5NextModelState *)s->base.lane_states[lane];
    *copy = *s;
    copy->base.spec = &copy->spec;
    copy->base.services = sv;
    if (lane != 0u) {
        copy->replay_inputs = 0;
        copy->replay_retention = 0;
        copy->replay_write_gate = 0;
        copy->kda_snapshots = 0;
        memcpy(&copy->streams, &s->lane_scratch->streams, G5N_SCRATCH_PTRS * sizeof(void *));
    }
    s->base.lane_bound[lane] = 1u;
    s->base.lane_base[lane][0] = copy->steps;
    s->base.lane_base[lane][1] = copy->prefill_rows;
    *lm = copy;
    return SPARK_STATUS_OK;
}

static inline SparkStatus gn_tap_plan(void *m, const SparkStageRunnerTapPlan *p)
{
    Glm5NextModelState *s = (Glm5NextModelState *)m;
    char detail[64];
    if (!s)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    snprintf(detail, sizeof(detail), "layer outputs are the mean of the %u streams", G5N_HC);
    return CudaStageTapPlanApplyC(s->cfg->tag, detail, p, s->tap_output, G5N_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline void gn_report(void *m, uint32_t rank)
{
    Glm5NextModelState *s = (Glm5NextModelState *)m;
    gn_lane_fold(s);
    const CudaStageReportField f[3] = {
        {"steps", s->steps}, {"prefill_rows", s->prefill_rows}, {"context_capacity", s->context_capacity}
    };
    CudaStageReport(s->cfg->report_tag, rank, f, 3u);
}

static inline SparkStatus gn_keep_rows(
    void *m,
    const SparkStageRunnerStep *step,
    const uint32_t *kept,
    SparkDeviceQueue *sv)
{
    Glm5NextModelState *s = (Glm5NextModelState *)m;
    Glm5NextLayerBuffers b;
    SparkStatus st = SPARK_STATUS_OK;
    bool r_ok = kept && step->commit == 0u && step->rows != 0u && step->rows <= s->verify_rows;
    bool s_ok = step->sequences != 0u && step->sequences <= s->base.slots && step->recurrent_index != 0;
    bool i_ok = step->sequence_row_begin != 0 && step->sequence_row_indices != 0;
    bool t_ok = !step->tree || (step->sequences == 1u && step->slots && step->sequence_of_row);
    if (!r_ok || !s_ok || !i_ok || !t_ok)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (uint32_t l = 0u; l < G5N_LAYERS && st == SPARK_STATUS_OK; ++l) {
        if (s->layers[l].kda_ordinal != G5N_NO_ORDINAL) {
            gn_bind_layer(s, step, l, (SparkGpuStream)sv, &b);
            st = CudaStageCheckLaunch(s->cfg->tag, gn_kda_recur(&b, kept, 1u), "kda keep", l, 1u);
        }
    }
    if (st == SPARK_STATUS_OK && step->tree != 0u)
        st = CudaStageKeepMoveTwoViewsC(G5N_PAGE_SLOTS, G5N_KV_SLOT_BYTES, s->latent_views, G5N_DSA_LAYERS,
            G5N_LATENT, G5N_INDEX_KV_SLOT_BYTES, s->index_views, G5N_DSA_LAYERS, G5N_INDEX_PACKED,
            &s->base, step, kept, sv, true);
    return st;
}

#define Glm5NextPackOpen gn_pack_open
#define Glm5NextOpenWith gn_open_with
#define Glm5NextManifestCheck gn_manifest_check
#define Glm5NextBind gn_bind
#define Glm5NextClose gn_state_close
#define Glm5NextStep gn_step
#define Glm5NextAttachKv gn_attach_kv
#define Glm5NextRecurrentCopy SparkGpuStageRecurrentCopy
#define Glm5NextResetSlot SparkGpuStageResetSlot
#define Glm5NextReport gn_report
#define Glm5NextLane gn_lane
#define Glm5NextKeepRows gn_keep_rows
#define Glm5NextTapPlan gn_tap_plan
#define Glm5NextStepBegin gn_step_begin
#define Glm5NextStepLayer gn_step_layer
#define Glm5NextStepEnd gn_step_end
