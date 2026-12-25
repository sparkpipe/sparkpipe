#ifndef MISTRAL4_STAGE_ATTN_HELPERS_H
#define MISTRAL4_STAGE_ATTN_HELPERS_H

typedef struct M4AttnCtx {
    M4State *s;
    const CudaStageState *base;
    const M4Layer *layer;
    const SparkStageRunnerStep *step;
    SparkGpuStream stream;
    const LmKvShardView *kv_view;
    const uint32_t *store_pos;
    uint32_t rows;
    uint32_t degree;
    uint32_t exact;
    uint32_t is_nope;
    uint32_t rope_dim;
    uint32_t q_slot;
    uint32_t gather_ctx;
    uint32_t local_keys;
    uint32_t kv_units;
    uint32_t select_slice;
    uint64_t unit_bytes;
    uint64_t record_unit;
    uint64_t partial_stride;
    uint64_t kv_stride;
    bool prefill;
    bool has_idx;
    bool host_dense;
    bool run_idx;
    bool use_gather;
} M4AttnCtx;

static inline uint32_t MaClamp(uint32_t val, uint32_t limit) {
    return val < limit ? val : limit;
}

static inline void MaSetupGather(M4AttnCtx *c) {
    const uint32_t greq = c->step->gather_context;
    const uint64_t comm_min = (uint64_t)c->degree * c->s->partial_stride * sizeof(float);
    const uint64_t row_blocks = ((uint64_t)c->base->max_rows + c->degree - 1u) / c->degree;
    const uint64_t cand_min = row_blocks * c->degree * M4_INDEX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
    const uint64_t cap_bytes = comm_min > cand_min ? comm_min : cand_min;
    const uint32_t ccap = c->s->collective_capacity;
    uint32_t idx_keep = 0u;
    uint64_t idx_bytes;
    bool fit_units;
    bool fit_bytes;

    c->gather_ctx = (greq != 0u && greq <= c->s->context_capacity) ? greq : 0u;
    c->local_keys = c->gather_ctx != 0u ? SparkKvShardGatherKeys(c->kv_view->shard, c->gather_ctx) : 0u;
    c->kv_units = c->local_keys != 0u
        ? (uint32_t)(((uint64_t)c->local_keys * M4_KV_SLOT_BYTES + c->unit_bytes - 1u) / c->unit_bytes)
        : 0u;
    c->kv_stride = (uint64_t)c->kv_units * c->unit_bytes;
    c->select_slice = (c->rows + c->degree - 1u) / c->degree;
    if (c->gather_ctx != 0u) {
        idx_keep = MaClamp(c->local_keys, M4_INDEX_TOPK);
    }
    idx_bytes = (uint64_t)c->degree * c->select_slice * idx_keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
    fit_units = c->kv_units <= c->s->indexing_units_max && (ccap == 0u || c->kv_units <= ccap);
    fit_bytes = c->kv_stride <= cap_bytes && (c->host_dense || idx_bytes <= cap_bytes);
    c->use_gather = c->prefill && c->gather_ctx >= c->rows && fit_units && fit_bytes;
}

static inline void MaInitCtx(M4AttnCtx *c, M4State *s, const M4Frame *f, const M4Layer *L) {
    const uint32_t rows = f->step->rows;
    const uint32_t greq = f->step->gather_context;
    const uint64_t unit_bytes = (uint64_t)M4_HIDDEN * sizeof(uint16_t);
    const uint64_t rec_unit = unit_bytes / sizeof(float);
    const uint64_t rec_num = (uint64_t)rows * M4_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(M4_LATENT);

    c->s = s;
    c->base = M4BaseC(s);
    c->layer = L;
    c->step = f->step;
    c->stream = f->stream;
    c->kv_view = &s->kv_views[L->kv_slot];
    c->store_pos = f->step->tree != 0u ? f->step->slots : f->step->positions;
    c->rows = rows;
    c->degree = c->base->tp_degree;
    c->exact = M4RowExact(f->step);
    c->is_nope = L->is_nope;
    c->rope_dim = L->is_nope != 0u ? 0u : M4_QK_ROPE;
    c->q_slot = M4_LATENT + c->rope_dim;
    c->unit_bytes = unit_bytes;
    c->record_unit = rec_unit;
    c->partial_stride = (rec_num + rec_unit - 1u) / rec_unit * rec_unit;
    c->prefill = CudaStagePrefillUnified(f->step);
    c->has_idx = L->has_idx != 0u;
    c->host_dense = greq != 0u && greq <= M4_INDEX_TOPK;
    c->run_idx = c->has_idx && !c->host_dense;
    MaSetupGather(c);
}

static inline SparkStatus MaPrepQkv(const M4AttnCtx *c) {
    M4State *s = c->s;
    const M4Layer *L = c->layer;
    const uint32_t kv_in = c->is_nope != 0u ? M4_LATENT : M4_SLOT;
    const uint32_t q_out = M4_LOCAL_HEADS * M4_HEAD_DIM;

    if (M4Fp8Linear(&L->q, s->normed, s->q, c->rows, M4_HIDDEN, q_out, c->step, c->stream) != LM_LAUNCH_OK) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (Mistral4Skl2_m4_q_ssmax_scale_256(
            c->rows, 1u, 1u, 0u, 1u, c->stream, s->q, L->ss_s, L->ss_b,
            c->step->positions, c->rows, M4_LOCAL_HEADS, M4_HEAD_DIM) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (L->kv_shared != 0u) {
        return SPARK_STATUS_OK;
    }
    if (M4Bf16Linear(L->kv_a, s->normed, s->kv, 0, c->rows, M4_HIDDEN, kv_in, c->step, c->stream) != LM_LAUNCH_OK) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    CudaStageRowState(c->base, L->kv_slot, SPARK_STAGE_RUNNER_ROW_STATE_READ);
    if (Mistral4Skl2_m4_kv_prep_store_256(
            c->rows, 1u, 1u, 0u, 1u, c->stream, s->kv, L->kv_norm, s->inv_freq,
            c->step->positions, c->store_pos, c->step->sequence_of_row,
            c->kv_view, c->is_nope, kv_in, M4_EPS) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    CudaStageRowState(c->base, L->kv_slot, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
    return SPARK_STATUS_OK;
}

static inline SparkStatus MaPrepIdx(const M4AttnCtx *c) {
    M4State *s = c->s;
    const M4Layer *L = c->layer;
    const uint32_t bx = c->host_dense ? c->rows : M4_INDEX_HEADS + 1u;
    const uint32_t by = c->host_dense ? 1u : c->rows;
    const uint32_t dense_u = c->host_dense ? 1u : 0u;
    SparkStatus status;

    if (!c->has_idx) {
        return SPARK_STATUS_OK;
    }
    status = M4RunIndexerProj(s, L, c->step, c->stream, c->host_dense);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (Mistral4Skl2_m4_index_prep_store_128(
            bx, by, 1u, 0u, 1u, c->stream, s->idx_q, s->idx_k,
            L->idx_k_norm, L->idx_k_bias, L->idx_ss_s, L->idx_ss_b,
            s->idx_weights, s->inv_freq, c->step->positions, c->store_pos,
            c->step->sequence_of_row, c->step->context_length,
            &s->idx_views[L->idx_slot], dense_u, c->is_nope,
            M4_INDEX_HEADS, M4_INDEX_TOPK, M4_IDX_WSCALE, M4_INDEX_EPS) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus MaPrepQuery(const M4AttnCtx *c) {
    M4State *s = c->s;
    const M4Layer *L = c->layer;
    const uint32_t pf = c->prefill ? 1u : 0u;

    if (c->is_nope != 0u) {
        if (LmPerHeadProjectChainLaunchC(
                M4_QK_NOPE_NOPE, M4_LATENT, M4_HEAD_DIM, 0u, M4_LATENT,
                s->q, L->uk, s->query, M4_LOCAL_HEADS, c->rows, c->stream, c->exact, pf) != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        return SPARK_STATUS_OK;
    }
    if (c->rows == 1u && !c->prefill) {
        if (Mistral4Skl2_glm52_kv_b_key_rope_b1_32(
                M4_LATENT / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream,
                s->q, L->uk, c->step->positions, s->inv_freq, s->query,
                M4_QK_NOPE_ROPE, M4_LATENT, M4_HEAD_DIM, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        return SPARK_STATUS_OK;
    }
    if (LmPerHeadProjectChainLaunchC(
            M4_QK_NOPE_ROPE, M4_LATENT, M4_HEAD_DIM, 0u, M4_SLOT,
            s->q, L->uk, s->query, M4_LOCAL_HEADS, c->rows, c->stream, c->exact, pf) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (Mistral4Skl2_glm52_prefill_extract_rope_256(
            (c->rows + 1u) / 2u, 1u, 1u, 0u, 1u, c->stream,
            s->q, s->query, c->step->positions, s->inv_freq, c->rows,
            M4_HEAD_DIM, M4_QK_NOPE_ROPE, M4_SLOT, M4_LATENT, 0.0f, 1u) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus MaSplitSel(const M4AttnCtx *c, const LmKvShardView *iv) {
    M4State *s = c->s;

    if (Mistral4Skl2_hy4_split_selected_256(
            c->rows, 1u, 1u, 0u, 1u, c->stream, iv->shard.degree, iv->shard.rank, iv->shard.grain,
            s->selected, c->step->sequence_of_row, c->step->context_length, c->step->positions,
            M4_INDEX_TOPK, s->split_positions, s->split_offsets) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus MaGatherMerge(const M4AttnCtx *c, const LmKvShardView *iv, uint32_t keep) {
    M4State *s = c->s;
    const uint32_t padded = c->select_slice * c->degree;
    const uint32_t own_first = c->base->tp_rank * c->select_slice;
    uint32_t own_rows = 0u;
    SparkStatus status;

    if (c->degree == 1u) {
        return M4MergeChunked(
            s, iv->shard, s->received, (uint64_t)c->rows * keep, keep,
            c->step, 0u, c->rows, s->selected, c->stream);
    }
    if (own_first < c->rows) {
        own_rows = MaClamp(c->rows - own_first, c->select_slice);
    }
    if (padded > c->rows) {
        uint32_t bx = (uint32_t)(((uint64_t)(padded - c->rows) * keep + M4_THREADS - 1u) / M4_THREADS);
        if (Mistral4Skl2_g5n_pad_candidates_256(
                bx, 1u, 1u, 0u, 1u, c->stream, (uint8_t *)s->received, c->rows, padded, keep) != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    status = CudaStageRound(
        c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
        2u * c->select_slice, 2u * keep, s->received, s->send);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = M4MergeChunked(
        s, iv->shard, s->send, (uint64_t)c->select_slice * keep, keep,
        c->step, own_first, own_rows, s->split_positions, c->stream);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return CudaStageRoundNoWire(
        c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        c->select_slice, 2u * M4_INDEX_TOPK, s->split_positions, s->selected);
}

static inline SparkStatus MaGatherIdx(const M4AttnCtx *c) {
    M4State *s = c->s;
    const LmKvShardView *iv = &s->idx_views[c->layer->idx_slot];
    const uint32_t cap = s->local_capacity;
    const uint32_t stride = (c->local_keys > 0u && c->local_keys <= cap) ? c->local_keys : cap;
    const uint32_t keep = MaClamp(stride, M4_INDEX_TOPK);
    SparkStatus status;

    if (!c->run_idx) {
        return SPARK_STATUS_OK;
    }
    if (LmWeightedSparseScoreLaunchC(
            M4_PAGE_SLOTS, M4_INDEX_SLOT_BYTES, M4_INDEX_HEADS, M4_INDEX_DIM, 0u, 1u, 0,
            *iv, s->idx_q, s->idx_weights, c->step->sequence_of_row, c->step->context_length,
            c->step->positions, c->rows, stride, 1.0f, s->idx_scores, c->stream, 0, 0,
            M4_INDEX_TOPK) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (LmIndexSelectLocalLaunchC(
            iv->shard, s->idx_scores, stride, c->step->sequence_of_row, c->step->context_length,
            c->step->positions, keep, M4_INDEX_TOPK, c->rows, (uint8_t *)s->received,
            M4Base(s)->kv_error, c->stream) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    status = MaGatherMerge(c, iv, keep);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return MaSplitSel(c, iv);
}

static inline SparkStatus MaGatherPack(const M4AttnCtx *c, LmKvShardGatherAllView *all_view) {
    M4State *s = c->s;
    SparkStatus status;

    memset(all_view, 0, sizeof(*all_view));
    if (Mistral4Skl2_g5n_gather_meta_32(
            1u, 1u, 1u, 0u, 1u, c->stream, c->step->sequence_of_row, c->gather_ctx,
            s->gather_seq, s->gather_offset, s->gather_context) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (LmKvShardGatherPackRangeLaunchC(
            *c->kv_view, s->gather_seq, s->gather_offset, s->gather_context, 1u, 0u,
            LM_KV_SHARD_KEYS_ALL, c->local_keys, (uint8_t *)s->send,
            M4_PAGE_SLOTS, M4_KV_PAGE_BYTES, M4_KV_SLOT_BYTES, c->stream) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    status = CudaStageRoundNoWire(
        c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        c->kv_units, 0u, s->send, s->gathered);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (LmKvShardGatherAllViewInitC(
            all_view, M4_PAGE_SLOTS, 1u, c->kv_view->pages, c->kv_view->shard,
            (const uint8_t *)s->gathered, c->kv_stride, s->gather_offset, s->gather_context) != 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus MaGatherAttend(const M4AttnCtx *c) {
    M4State *s = c->s;
    LmKvShardGatherAllView all_view;
    const uint64_t q_stride = (uint64_t)c->rows * M4_LOCAL_HEADS * c->q_slot;
    const uint64_t p_stride = (uint64_t)c->rows * M4_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(M4_LATENT);
    const uint32_t *sel = c->host_dense ? 0 : s->selected;
    const uint32_t *sp = c->host_dense ? 0 : s->split_positions;
    const uint32_t *so = c->host_dense ? 0 : s->split_offsets;
    SparkStatus status;

    status = MaGatherIdx(c);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = MaGatherPack(c, &all_view);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (LmLatentShardAttendHeadsLaunchC(
            M4_PAGE_SLOTS, M4_KV_PAGE_BYTES, M4_KV_SLOT_BYTES, M4_LATENT, c->rope_dim,
            LmKvShardGatherAllToAnyView(all_view), s->query, q_stride, M4_LOCAL_HEADS, M4_LOCAL_HEADS,
            c->step->sequence_of_row, c->step->context_length, c->step->positions,
            sel, M4_INDEX_TOPK, M4_INDEX_TOPK, M4_QK_SCALE, s->send, p_stride,
            M4_LOCAL_HEADS, 1u, c->rows, c->stream, sp, so, 4u, 0, 0) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (LmLatentShardMergeLaunchC(
            M4_LATENT, s->send, p_stride, 1u, M4_LOCAL_HEADS, s->latent, c->rows, c->stream, 0) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkGpuError MaScoreShard(
    const M4AttnCtx *c, const LmKvShardView *iv, uint32_t score_stride) {
    const uint32_t *forks = c->step->tree != 0u ? c->step->fork_positions : 0;
    const uint32_t *offs = c->step->tree != 0u ? c->step->slot_offsets : 0;
    const uint32_t tile = LM_INDEX_SCORE_TILE_POSITIONS;
    const uint32_t warps = LM_INDEX_SCORE_WARPS;
    uint32_t raw_bx;

    if (c->rows <= 8u) {
        raw_bx = (score_stride + warps * tile - 1u) / (warps * tile);
        return Mistral4Skl2_glm52_index_score_skip_h32_r1(
            MaClamp(raw_bx, 48u), c->rows, 1u, 0u, 1u, c->stream,
            c->s->idx_q, c->s->idx_weights, iv, c->step->sequence_of_row,
            c->step->context_length, c->step->positions, c->rows, score_stride,
            1.0f, c->s->idx_scores, forks, offs, M4_INDEX_TOPK);
    }
    raw_bx = (score_stride + tile - 1u) / tile;
    return Mistral4Skl2_glm52_index_score_skip_h32_r8(
        MaClamp(raw_bx, 48u), (c->rows + warps - 1u) / warps, 1u, 0u, 1u, c->stream,
        c->s->idx_q, c->s->idx_weights, iv, c->step->sequence_of_row,
        c->step->context_length, c->step->positions, c->rows, score_stride,
        1.0f, c->s->idx_scores, forks, offs, M4_INDEX_TOPK);
}

static inline SparkStatus MaShardGather(
    const M4AttnCtx *c, const LmKvShardView *iv, uint32_t keep, uint64_t cand_off, uint64_t *query_stride) {
    M4State *s = c->s;
    const uint64_t cand_bytes = (uint64_t)c->rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
    const uint32_t g_units = (uint32_t)((cand_off + cand_bytes + c->unit_bytes - 1u) / c->unit_bytes);
    const uint64_t g_cands = (uint64_t)g_units * (c->unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES);
    SparkStatus status;

    status = CudaStageRoundNoWire(
        c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        g_units, 0u, s->query, s->gathered);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    *query_stride = (uint64_t)g_units * M4_HIDDEN;
    return M4MergeChunked(
        s, iv->shard, (const uint8_t *)s->gathered + cand_off, g_cands, keep,
        c->step, 0u, c->rows, s->selected, c->stream);
}

static inline SparkStatus MaShardIdx(const M4AttnCtx *c, uint64_t *query_stride) {
    M4State *s = c->s;
    const SparkStageRunnerStep *st = c->step;
    const LmKvShardView *iv = &s->idx_views[c->layer->idx_slot];
    const uint32_t ctx = c->gather_ctx != 0u ? c->gather_ctx : s->context_capacity;
    const uint32_t keys = SparkKvShardGatherKeys(iv->shard, ctx);
    const uint32_t stride = (keys > 0u && keys <= s->local_capacity) ? keys : s->local_capacity;
    const uint32_t keep = MaClamp(stride, M4_INDEX_TOPK);
    const uint64_t cand_off = (*query_stride) * sizeof(uint16_t);
    SparkStatus status;

    if (MaScoreShard(c, iv, stride) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (LmIndexSelectLocalLaunchC(
            iv->shard, s->idx_scores, stride, st->sequence_of_row, st->context_length,
            st->positions, keep, M4_INDEX_TOPK, c->rows, (uint8_t *)s->query + cand_off,
            M4Base(s)->kv_error, c->stream) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    status = MaShardGather(c, iv, keep, cand_off, query_stride);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return MaSplitSel(c, iv);
}

static inline SparkStatus MaShardLaunch(const M4AttnCtx *c, uint64_t q_stride) {
    M4State *s = c->s;
    const SparkStageRunnerStep *st = c->step;
    const uint32_t *sel = c->host_dense ? 0 : s->selected;
    const uint32_t *sp = c->host_dense ? 0 : s->split_positions;
    const uint32_t *so = c->host_dense ? 0 : s->split_offsets;
    const uint32_t *forks = st->tree != 0u ? st->fork_positions : 0;
    const uint32_t *offs = st->tree != 0u ? st->slot_offsets : 0;

    if (LmLatentShardAttendHeadsLaunchC(
            M4_PAGE_SLOTS, M4_KV_PAGE_BYTES, M4_KV_SLOT_BYTES, M4_LATENT, c->rope_dim,
            LmKvShardToAnyView(*c->kv_view), s->gathered, q_stride,
            M4_LOCAL_HEADS, M4_LOCAL_HEADS * c->degree, st->sequence_of_row,
            st->context_length, st->positions, sel, M4_INDEX_TOPK, M4_INDEX_TOPK,
            M4_QK_SCALE, s->send, c->partial_stride, M4_LOCAL_HEADS, 1u, c->rows,
            c->stream, sp, so, 4u, forks, offs) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus MaShardAttend(const M4AttnCtx *c) {
    M4State *s = c->s;
    uint64_t q_stride = (uint64_t)c->rows * M4_LOCAL_HEADS * c->q_slot;
    SparkStatus status;

    if (c->run_idx) {
        status = MaShardIdx(c, &q_stride);
    } else {
        status = CudaStageRound(
            c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
            c->rows, M4_LOCAL_HEADS * c->q_slot, s->query, s->gathered);
    }
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = MaShardLaunch(c, q_stride);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = CudaStageRound(
        c->base, c->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
        (uint32_t)(c->partial_stride / c->record_unit), 0u, s->send, s->received);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (LmLatentShardMergeLaunchC(
            M4_LATENT, s->received, c->partial_stride, c->degree, M4_LOCAL_HEADS,
            s->latent, c->rows, c->stream, 0) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkGpuError MaValueChain(const M4AttnCtx *c) {
    M4State *s = c->s;
    const M4Layer *L = c->layer;

    if (c->rows == 2u) {
        return Mistral4Skl2_glm52_kv_b_value_chain_r2(
            M4_V_DIM / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream,
            s->latent, L->uv, 0, s->value, M4_LOCAL_HEADS, c->rows,
            M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
    }
    if (c->rows <= 4u) {
        return Mistral4Skl2_glm52_kv_b_value_chain_r4(
            M4_V_DIM / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream,
            s->latent, L->uv, 0, s->value, M4_LOCAL_HEADS, c->rows,
            M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
    }
    return Mistral4Skl2_glm52_kv_b_value_chain_r8(
        M4_V_DIM / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream,
        s->latent, L->uv, 0, s->value, M4_LOCAL_HEADS, c->rows,
        M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
}

static inline SparkStatus MaRunValue(const M4AttnCtx *c) {
    M4State *s = c->s;
    const M4Layer *L = c->layer;
    const uint32_t pf = c->prefill ? 1u : 0u;
    const uint32_t out_in = M4_LOCAL_HEADS * M4_V_DIM;
    SparkGpuError uv_err;

    if (c->rows == 1u && !c->prefill) {
        uv_err = Mistral4Skl2_glm52_kv_b_value_b1_gate_32(
            M4_V_DIM / 16u, M4_LOCAL_HEADS, 1u, 0u, 1u, c->stream,
            s->latent, L->uv, 0, s->value, M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
    } else if (!c->prefill && c->rows <= LM_PROJECT_CHAIN_ROWS) {
        uv_err = MaValueChain(c);
    } else if (c->exact == 0u) {
        uint32_t bz = (c->rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS;
        uv_err = Mistral4Skl2_glm52_kv_b_value_mma_gate_128(
            M4_V_DIM / LM_PROJECT_MMA_OUTPUTS, M4_LOCAL_HEADS, bz, 0u, 1u, c->stream,
            s->latent, L->uv, 0, s->value, M4_LOCAL_HEADS, c->rows,
            M4_LATENT, M4_V_DIM, M4_V_DIM, 0u, 0u);
    } else {
        uv_err = LmPerHeadProjectChainLaunchC(
            M4_LATENT, M4_V_DIM, M4_LATENT, 0u, M4_V_DIM,
            s->latent, L->uv, s->value, M4_LOCAL_HEADS, c->rows, c->stream, c->exact, pf);
    }
    if (uv_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (M4Fp8Linear(&L->out, s->value, s->partial, c->rows, out_in, M4_HIDDEN, c->step, c->stream) != LM_LAUNCH_OK) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

#endif
