#ifndef SPARKPIPE_GLM5_NEXT_STAGE_ATTN_HELPERS_H
#define SPARKPIPE_GLM5_NEXT_STAGE_ATTN_HELPERS_H

#define GN_RWIRE(op, nw, rows) \
    (((uint64_t)(uint32_t)(rows) << 32u) | ((uint64_t)(uint32_t)(nw) << 16u) | (uint32_t)(op))

static inline SparkStatus gn_round_wire(
    Glm5NextModelState *s,
    SparkGpuStream stream,
    uint64_t op_rows,
    const void *local,
    void *full)
{
    uint32_t op = (uint32_t)(op_rows & 0xffffu), nw = (uint32_t)((op_rows >> 16u) & 0xffffu);
    uint32_t rows = (uint32_t)(op_rows >> 32u);
    if (s->base.tp_degree <= 1u)
        return SPARK_STATUS_OK;
    if (!rows || rows > s->collective_capacity) {
        fprintf(stderr, "%s: %u-seq collective exceeds %u\n", s->cfg->tag, rows, s->collective_capacity);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return nw ? CudaStageRoundNoWire(&s->base, stream, op, rows, 0u, local, full)
        : CudaStageRound(&s->base, stream, op, rows, 0u, local, full);
}

typedef struct Glm5AttnCtx {
    Glm5NextModelState *s;
    const Glm5NextLayerBuffers *b;
    Glm5NextLayerBuffers lb;
    const SparkStageRunnerStep *step;
    SparkGpuStream stream;
    uint32_t ctx, rows, layer, deg, qseqs, ls, cand, iseqs, combine;
    uint32_t total_ctx, old_ctx, prior_lk, kv_pu, sparse, keep, sslice, prows, ie, ublks, prefill_ok;
    uint64_t kv_rs, upb, umb;
} Glm5AttnCtx;

static inline void ga_setup_caps(Glm5AttnCtx *a)
{
    Glm5NextModelState *s = a->s;
    uint32_t D = a->deg, ucap = 8u * G5N_INDEX_WIDTH;
    uint64_t ub = (uint64_t)G5N_HIDDEN * 2u;
    uint64_t pcap = (uint64_t)D * SparkGlm5NextKvShardPartialStrideCapacity(D, s->base.max_rows) * 4u;
    if (D > 1u && a->prior_lk)
        a->kv_pu = (uint32_t)(((uint64_t)a->prior_lk * G5N_KV_SLOT_BYTES + ub - 1u) / ub);
    a->kv_rs = (uint64_t)a->kv_pu * ub;
    uint64_t qst = SparkGlm5NextKvShardQueryStride(s->base.max_rows, D);
    uint64_t icap = SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, gn_local_stride(s, s->context_capacity));
    uint64_t gcap = (uint64_t)D * (qst + icap * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS * 2u) * 2u;
    a->ublks = (a->rows + 7u) / 8u;
    a->upb = (uint64_t)a->ublks * ucap * 4u;
    a->umb = ((uint64_t)a->ublks * ucap + 15u) & ~UINT64_C(15);
    uint64_t utb = a->upb + a->umb + (uint64_t)a->ublks * 4u, ia2a = (uint64_t)a->prows * a->ie * 2u;
    bool idx_w = a->ie <= G5N_HIDDEN && a->sslice <= s->collective_capacity;
    bool idx_a = ia2a <= pcap && ia2a <= gcap && (uint64_t)a->prows * a->keep * 4u <= pcap;
    bool idx_ok = !a->sparse || (idx_w && idx_a && utb <= pcap);
    bool pf_sh = a->b->prefill_unified && a->rows >= 256u && a->b->attn_heads == 4u;
    bool pf_cx = a->total_ctx >= a->rows && a->kv_pu <= s->collective_capacity;
    bool pf_cp = (uint64_t)a->total_ctx * G5N_KV_SLOT_BYTES <= pcap && a->kv_rs <= pcap;
    a->prefill_ok = (uint32_t)(pf_sh && pf_cx && pf_cp && (uint64_t)D * a->kv_rs <= gcap && idx_ok);
    a->lb = *a->b;
}

static inline void ga_setup(Glm5AttnCtx *a)
{
    Glm5NextModelState *s = a->s;
    const Glm5NextLayerBuffers *b = a->b;
    uint32_t D = s->base.tp_degree;
    a->rows = a->step->rows;
    a->layer = b->layer_index;
    a->deg = D;
    a->qseqs = SparkGlm5NextKvShardQuerySequences(a->rows, D);
    a->ls = gn_local_stride(s, a->ctx);
    a->cand = gn_index_candidates(a->rows, a->ls);
    a->keep = gn_index_keep();
    a->sparse = (uint32_t)(a->ctx > G5N_SELECTED);
    if (a->sparse)
        a->iseqs = SparkGlm5NextIndexCpGatherSequences(a->rows, a->cand ? (2u * a->keep) : a->ls);
    a->combine = (uint32_t)(!a->iseqs || a->qseqs + a->iseqs <= s->collective_capacity);
    if (a->step->gather_context && a->step->gather_context <= s->context_capacity)
        a->total_ctx = a->step->gather_context;
    a->old_ctx = a->total_ctx > a->rows ? (a->total_ctx - a->rows) : 0u;
    a->prior_lk = a->old_ctx ? SparkKvShardGatherKeys(b->cache.shard, a->old_ctx) : 0u;
    a->sslice = (a->rows + D - 1u) / D;
    a->prows = a->sslice * D;
    a->ie = a->cand ? (4u * a->keep) : (2u * a->ls);
    ga_setup_caps(a);
}

static inline SparkStatus ga_sparse_rank(const Glm5AttnCtx *a)
{
    const Glm5NextLayerBuffers *b = a->b;
    uint32_t pools = SparkGlm5NextIndexCpPools(a->ctx), of = a->s->base.tp_rank * a->sslice;
    uint32_t orows = of < a->rows ? (a->rows - of) : 0u;
    if (orows > a->sslice)
        orows = a->sslice;
    if (!orows)
        return SPARK_STATUS_OK;
    SparkGpuError e = a->cand
        ? LmIndexShardCandidateScatterLaunchC(b->shard_query_gathered_bf16, (uint64_t)a->sslice * a->keep,
            a->deg, a->keep, orows, pools, b->selection_scores, a->stream)
        : GN_K1(Glm5NextSkl2_g5n_pool_permute_256, orows, a->stream, b->shard_query_gathered_bf16, b->selection_scores,
            pools, a->ls, (uint64_t)a->sslice * a->ls * 4u, a->deg,
            b->sequence_of_row + of, b->context_length, b->positions + of, G5N_SELECTED, 1u, 1u);
    if (e != SPARK_GPU_SUCCESS ||
        LmTopkExactRowsLaunchC(b->selection_scores, orows, pools, a->keep, b->selected_pools, a->stream,
            b->sequence_of_row + of, b->context_length, b->positions + of, G5N_SELECTED, G5N_KPOOL) !=
            SPARK_GPU_SUCCESS ||
        SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    return SPARK_STATUS_OK;
}

static inline SparkStatus ga_sparse_plan(const Glm5AttnCtx *a)
{
    const Glm5NextLayerBuffers *b = a->b;
    if (a->prows > a->rows) {
        uint32_t stride = a->cand ? a->keep : a->ls;
        uint32_t blocks = (uint32_t)(((uint64_t)(a->prows - a->rows) * stride + G5N_THREADS - 1u) / G5N_THREADS);
        if ((a->cand ? Glm5NextSkl2_g5n_pad_candidates_256 : Glm5NextSkl2_g5n_pad_floats_256)(
            blocks, 1u, 1u, 0u, 1u, a->stream, b->shard_partials_f32, a->rows, a->prows, stride) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    SparkStatus st = CudaStageRound(&a->s->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
        a->sslice, a->ie, b->shard_partials_f32, b->shard_query_gathered_bf16);
    if (st == SPARK_STATUS_OK)
        st = ga_sparse_rank(a);
    if (st == SPARK_STATUS_OK)
        st = CudaStageRoundNoWire(&a->s->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
            a->sslice, 2u * a->keep, b->selected_pools, b->shard_partials_f32);
    if (st == SPARK_STATUS_OK &&
        GN_K1(Glm5NextSkl2_g5n_pool_expand_256, a->rows, a->stream, b->shard_partials_f32, b->sequence_of_row,
            b->context_length, b->positions, b->selected_positions, a->rows, G5N_SELECTED, 1u) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    return st;
}

static inline SparkStatus ga_gather_prior(const Glm5AttnCtx *a, uint16_t *kv_all)
{
    Glm5NextModelState *s = a->s;
    const Glm5NextLayerBuffers *b = a->b;
    if (GN_K1(Glm5NextSkl2_g5n_gather_meta_32, 1u, a->stream, b->sequence_of_row,
            a->old_ctx, s->gather_seq, s->gather_offset, s->gather_prior_ctx) != SPARK_GPU_SUCCESS ||
        LmKvShardGatherPackRangeLaunchC(b->cache, s->gather_seq, s->gather_offset, s->gather_prior_ctx,
            1u, 0u, LM_KV_SHARD_KEYS_ALL, a->prior_lk, (uint8_t *)b->shard_partials_f32,
            G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, a->stream) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    SparkStatus st = CudaStageRoundNoWire(&s->base, a->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        a->kv_pu, 0u, b->shard_partials_f32, b->shard_query_gathered_bf16);
    if (st == SPARK_STATUS_OK &&
        GN_K2(Glm5NextSkl2_g5n_unpack_prior_kv_64, a->prior_lk, a->deg, a->stream,
            b->cache.shard.degree, b->cache.shard.grain, b->shard_query_gathered_bf16,
            a->kv_rs, a->prior_lk, a->old_ctx, kv_all) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    return st;
}

static inline int32_t ga_prefill_gather(const Glm5AttnCtx *a, uint16_t *kv_all)
{
    const Glm5NextLayerBuffers *b = a->b;
    uint8_t *u = (uint8_t *)b->shard_partials_f32;
    uint32_t ucap = 8u * G5N_INDEX_WIDTH;
    SparkGpuError e;
    if (a->sparse) {
        e = LmPrefillSparseUnionLaunchC(8u, G5N_INDEX_WIDTH, a->ublks, b->selected_positions,
            b->positions, a->rows, 0, ucap, (uint32_t *)u, u + a->upb, (uint32_t *)(u + a->upb + a->umb), a->stream);
        if (e == SPARK_GPU_SUCCESS)
            e = Glm5NextSkl2_g5n_mla_gather_prefill_sparse_256(a->ublks, 1u, 1u, 79264u, 1u, a->stream,
                b->query_latent_bf16, kv_all, b->sequence_of_row, b->context_length, b->positions,
                (float)G5N_QK_SCALE, b->attention_latent_bf16, a->rows, a->total_ctx,
                (uint32_t *)u, u + a->upb, (uint32_t *)(u + a->upb + a->umb), ucap);
    } else {
        e = Glm5NextSkl2_g5n_mla_gather_prefill_dense_256(a->ublks, 1u, 1u, 79264u, 1u, a->stream,
            b->query_latent_bf16, kv_all, b->sequence_of_row, b->context_length, b->positions,
            (float)G5N_QK_SCALE, b->attention_latent_bf16, a->rows, a->total_ctx, 0, 0, 0, 0u);
    }
    return e == SPARK_GPU_SUCCESS ? gn_launched() : LM_LAUNCH_ERR_LAUNCH;
}

static inline SparkStatus ga_prefill(Glm5AttnCtx *a)
{
    const Glm5NextLayerBuffers *b = a->b;
    const char *tag = a->s->cfg->tag;
    uint16_t *kv_all = (uint16_t *)b->shard_partials_received_f32;
    CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
    SparkStatus st = CudaStageCheckLaunch(tag,
        gn_attn_head(b, (GnHeadExtra){a->ctx, 1u, a->total_ctx, a->sparse ? b->shard_partials_f32 : 0, kv_all}),
        "attention head", a->layer, 1u);
    CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
    if (st == SPARK_STATUS_OK && a->sparse)
        st = ga_sparse_plan(a);
    if (st == SPARK_STATUS_OK && a->old_ctx)
        st = ga_gather_prior(a, kv_all);
    if (st == SPARK_STATUS_OK)
        st = CudaStageCheckLaunch(tag, ga_prefill_gather(a, kv_all), "attention gather prefill", a->layer, 1u);
    return st != SPARK_STATUS_OK ? st : CudaStageCheckLaunch(tag, gn_attn_output(b), "attention output", a->layer, 1u);
}

static inline SparkStatus ga_attend_tail(Glm5AttnCtx *a, uint32_t multi)
{
    const Glm5NextLayerBuffers *b = a->b, *lb = &a->lb;
    const char *tag = a->s->cfg->tag;
    SparkGpuError e = LmLatentShardAttendHeadsLaunchC(
        G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, G5N_LATENT, 0u, LmKvShardToAnyView(lb->cache),
        multi ? lb->shard_query_gathered_bf16 : lb->query_latent_bf16, lb->shard_query_stride,
        lb->attn_heads, multi ? lb->attn_heads * lb->cache.shard.degree : lb->attn_heads,
        lb->sequence_of_row, lb->context_length, lb->positions, lb->selected_positions, G5N_INDEX_WIDTH, G5N_SELECTED,
        (float)G5N_QK_SCALE, lb->shard_partials_f32, lb->shard_partial_stride,
        lb->attn_heads, 1u, a->rows, a->stream, 0, 0, 4u, lb->fork_positions, lb->slot_offsets);
    SparkStatus st = CudaStageCheckLaunch(tag, e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH,
        "attention partial", a->layer, 1u);
    if (st == SPARK_STATUS_OK && multi)
        st = gn_round_wire(a->s, a->stream, GN_RWIRE(SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, 0u,
            SparkGlm5NextKvShardPartialSequences(a->rows, a->deg, UINT32_MAX)),
            b->shard_partials_f32, b->shard_partials_received_f32);
    if (st == SPARK_STATUS_OK) {
        SparkGpuError me = LmLatentShardMergeLaunchC(G5N_LATENT,
            multi ? b->shard_partials_received_f32 : b->shard_partials_f32, b->shard_partial_stride,
            multi ? b->cache.shard.degree : 1u, b->attn_heads, b->attention_latent_bf16, a->rows, a->stream, 0);
        st = CudaStageCheckLaunch(tag, me == SPARK_GPU_SUCCESS ? gn_attn_output(b) : LM_LAUNCH_ERR_LAUNCH,
            "attention merge", a->layer, 1u);
    }
    return st;
}

static inline SparkStatus ga_single(Glm5AttnCtx *a)
{
    const Glm5NextLayerBuffers *b = a->b;
    const char *tag = a->s->cfg->tag;
    float *cb = a->cand ? (float *)b->shard_query_gathered_bf16 : 0;
    CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
    SparkStatus st = CudaStageCheckLaunch(tag,
        gn_attn_head(b, (GnHeadExtra){a->ctx, 1u, 0u, cb, 0}), "attention head", a->layer, 1u);
    CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
    if (st == SPARK_STATUS_OK && a->iseqs != 0u)
        st = CudaStageCheckLaunch(tag,
            gn_index_select(b, a->ctx, cb ? cb : b->index_local_scores, 0u, 0u), "index select", a->layer, 1u);
    return st != SPARK_STATUS_OK ? st : ga_attend_tail(a, 0u);
}

static inline SparkStatus ga_multi_split(Glm5AttnCtx *a)
{
    const Glm5NextLayerBuffers *b = a->b;
    const char *tag = a->s->cfg->tag;
    SparkStatus st = gn_round_wire(a->s, a->stream,
        GN_RWIRE(SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, a->iseqs),
        a->cand ? b->selection_scores : b->index_local_scores, (void *)b->index_gathered_scores);
    if (st == SPARK_STATUS_OK) {
        int32_t ts = gn_index_select(b, a->ctx, 0, 0u, 0u);
        st = CudaStageCheckLaunch(tag, ts == LM_LAUNCH_OK ? gn_attn_query_proj(b) : ts, "attention tail", a->layer, 1u);
    }
    return st != SPARK_STATUS_OK ? st : gn_round_wire(a->s, a->stream,
        GN_RWIRE(SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 0u, a->qseqs),
        b->query_latent_bf16, b->shard_query_gathered_bf16);
}

static inline SparkStatus ga_multi(Glm5AttnCtx *a)
{
    const Glm5NextLayerBuffers *b = a->b;
    const char *tag = a->s->cfg->tag;
    float *cb = (a->combine && a->iseqs) ? (float *)(b->query_latent_bf16 + (uint64_t)a->qseqs * G5N_HIDDEN) : 0;
    CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
    SparkStatus st = CudaStageCheckLaunch(tag,
        gn_attn_head(b, (GnHeadExtra){a->ctx, a->combine, 0u, cb, 0}), "attention head", a->layer, 1u);
    CudaStageRowState(&a->s->base, a->layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
    if (st != SPARK_STATUS_OK)
        return st;
    if (a->combine != 0u) {
        uint32_t tot = a->qseqs + a->iseqs;
        st = gn_round_wire(a->s, a->stream,
            GN_RWIRE(SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, (uint32_t)(a->iseqs != 0u), tot),
            b->query_latent_bf16, b->shard_query_gathered_bf16);
        if (st == SPARK_STATUS_OK && a->iseqs != 0u) {
            a->lb.shard_query_stride = (uint64_t)tot * G5N_HIDDEN;
            st = CudaStageCheckLaunch(tag, gn_index_select(&a->lb, a->ctx,
                (const float *)(b->shard_query_gathered_bf16 + (uint64_t)a->qseqs * G5N_HIDDEN),
                (uint64_t)tot * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS, 0u), "index select", a->layer, 1u);
        }
    } else {
        st = ga_multi_split(a);
    }
    return st != SPARK_STATUS_OK ? st : ga_attend_tail(a, 1u);
}

#endif
