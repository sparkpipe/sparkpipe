#ifndef HY4_STAGE_ATTN_HELPERS_H
#define HY4_STAGE_ATTN_HELPERS_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct HyAttnCtx {
    HyState *state;
    const HyFrame *frame;
    const HyLayer *layer;
    const HyConfig *cfg;
    const CudaStageState *base;
    const SparkStageRunnerStep *step;
    const LmKvShardView *kv_view;
    SparkGpuStream stream;
    uint32_t index;
    uint32_t rows;
    uint32_t degree;
    uint32_t exact;
    uint32_t rank_heads;
    uint32_t qk_dim;
    uint32_t slot;
    uint32_t idx_w;
    uint32_t kv_slot_b;
    uint32_t kv_page_b;
    uint32_t idx_slot_b;
    uint32_t gather_ctx;
    uint32_t old_ctx;
    uint32_t sparse_blocks;
    uint32_t union_cap;
    uint32_t prior_ctx;
    uint32_t prior_keys;
    uint32_t kv_pack_units;
    uint32_t select_slice;
    uint32_t idx_keep;
    uint32_t sel_limit;
    uint64_t unit_bytes;
    uint64_t record_unit;
    uint64_t partial_stride;
    uint64_t send_cap_bytes;
    uint64_t pos_bytes;
    uint64_t mask_bytes;
    uint64_t kv_rank_stride;
    float log2_theta;
    float qk_scale;
    bool prefill_unified;
    bool has_idx;
    bool is_swa;
    bool is_compressed;
    bool host_dense;
    bool run_idx;
    bool union_fits;
    bool use_kv_gather;
} HyAttnCtx;

static inline void HyAttnInitUnionMeta(HyAttnCtx *ctx) {
    const HyConfig *g = ctx->cfg;
    const HyState *st = ctx->state;
    const SparkStageRunnerStep *step = ctx->step;
    const uint32_t gctx = step->gather_context;
    ctx->gather_ctx = (gctx != 0u && gctx <= st->context_capacity) ? gctx : 0u;
    ctx->old_ctx = ctx->gather_ctx > ctx->rows ? ctx->gather_ctx - ctx->rows : 0u;
    const uint64_t comm_min = (uint64_t)ctx->degree * st->partial_stride * sizeof(float);
    const uint64_t mrows = ((uint64_t)ctx->base->max_rows + ctx->degree - 1u) / ctx->degree;
    const uint64_t cand_min = mrows * ctx->degree * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES;
    ctx->send_cap_bytes = comm_min > cand_min ? comm_min : cand_min;
    ctx->sparse_blocks = (ctx->rows + 3u) / 4u;
    ctx->union_cap = 4u * g->index_topk;
    const uint64_t u_entries = (uint64_t)ctx->sparse_blocks * ctx->union_cap;
    ctx->pos_bytes = ((u_entries * sizeof(uint32_t) + 127u) / 128u) * 128u;
    ctx->mask_bytes = ((u_entries + 127u) / 128u) * 128u;
    const uint64_t u_total = ctx->pos_bytes + ctx->mask_bytes + (uint64_t)ctx->sparse_blocks * sizeof(uint32_t);
    ctx->union_fits = !ctx->is_swa && ctx->rank_heads == 4u && u_total <= ctx->send_cap_bytes;
}

static inline void HyAttnInitGatherMeta(HyAttnCtx *ctx) {
    HyAttnInitUnionMeta(ctx);
    const HyConfig *g = ctx->cfg;
    const HyState *st = ctx->state;
    const bool use_full = (!ctx->host_dense && !ctx->union_fits) || ctx->is_swa || ctx->rank_heads != 4u;
    ctx->prior_ctx = use_full ? ctx->gather_ctx : ctx->old_ctx;
    ctx->prior_keys = ctx->prior_ctx != 0u ? SparkKvShardGatherKeys(ctx->kv_view->shard, ctx->prior_ctx) : 0u;
    const uint64_t pk_bytes = (uint64_t)ctx->prior_keys * ctx->kv_slot_b;
    const uint64_t p_units = (pk_bytes + ctx->unit_bytes - 1u) / ctx->unit_bytes;
    ctx->kv_pack_units = ctx->prior_keys != 0u ? (uint32_t)p_units : 0u;
    ctx->kv_rank_stride = (uint64_t)ctx->kv_pack_units * ctx->unit_bytes;
    ctx->select_slice = (ctx->rows + ctx->degree - 1u) / ctx->degree;
    const uint32_t g_keys = ctx->gather_ctx != 0u ? SparkKvShardGatherKeys(ctx->kv_view->shard, ctx->gather_ctx) : 0u;
    ctx->idx_keep = g_keys < g->index_topk ? g_keys : g->index_topk;
    const uint64_t idx_bytes =
        (uint64_t)ctx->degree * ctx->select_slice * ctx->idx_keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
    const bool cap_ok = st->collective_capacity == 0u || ctx->kv_pack_units <= st->collective_capacity;
    const bool units_ok = ctx->kv_pack_units <= st->indexing_units_max && ctx->kv_rank_stride <= ctx->send_cap_bytes;
    const bool idx_ok = ctx->host_dense || ctx->is_swa || idx_bytes <= ctx->send_cap_bytes;
    const bool base_ok = ctx->prefill_unified && ctx->gather_ctx >= ctx->rows && units_ok;
    ctx->use_kv_gather = base_ok && cap_ok && idx_ok;
}

static inline void HyAttnInitFlags(HyAttnCtx *ctx) {
    const HyConfig *g = ctx->cfg;
    const SparkStageRunnerStep *step = ctx->step;
    ctx->prefill_unified = CudaStagePrefillUnified(step);
    ctx->has_idx = HyIndexerLayer(ctx->index);
    ctx->is_swa = HyLayerIsSwa(g, ctx->index);
    ctx->is_compressed = g->index_kpool > 1u && ctx->has_idx;
    const bool g_dense = step->gather_context != 0u && step->gather_context <= g->index_topk;
    const bool c_dense = step->context != 0u && step->context <= g->index_topk;
    ctx->host_dense = !ctx->is_swa && (g_dense || c_dense);
    ctx->run_idx = ctx->has_idx && !ctx->host_dense;
    ctx->sel_limit = ctx->is_swa ? g->sliding_window : g->index_topk;
    ctx->unit_bytes = (uint64_t)g->hidden * sizeof(uint16_t);
    ctx->record_unit = ctx->unit_bytes / sizeof(float);
    const uint64_t p_raw = (uint64_t)ctx->rows * ctx->rank_heads * HyRecord(g);
    ctx->partial_stride = (p_raw + ctx->record_unit - 1u) / ctx->record_unit * ctx->record_unit;
    ctx->log2_theta = log2f(HyLayerRopeTheta(g, ctx->index));
    ctx->qk_scale = (float)(1.0 / sqrt((double)ctx->qk_dim));
}

static inline void HyAttnCtxInit(
    HyAttnCtx *ctx,
    HyState *state,
    const HyFrame *frame,
    const HyLayer *layer,
    uint32_t index) {
    const HyConfig *g = HyCfg(state);
    const CudaStageState *base = HyBaseC(state);
    const SparkStageRunnerStep *step = frame->step;
    ctx->state = state;
    ctx->frame = frame;
    ctx->layer = layer;
    ctx->cfg = g;
    ctx->base = base;
    ctx->step = step;
    ctx->kv_view = &state->kv_views[index];
    ctx->stream = frame->stream;
    ctx->index = index;
    ctx->rows = step->rows;
    ctx->degree = base->tp_degree;
    ctx->exact = step->commit == 0u ? 1u : 0u;
    ctx->rank_heads = HyLayerRankHeads(g, index);
    ctx->qk_dim = HyQkDim(g);
    ctx->slot = HySlot(g);
    ctx->idx_w = HyIndexWidth(g);
    ctx->kv_slot_b = HyKvSlotBytes(g);
    ctx->kv_page_b = ctx->kv_slot_b * g->page_slots;
    ctx->idx_slot_b = HyIndexSlotBytes(g);
    HyAttnInitFlags(ctx);
    HyAttnInitGatherMeta(ctx);
}

static inline SparkStatus HyAttnProjectQ(const HyAttnCtx *ctx) {
    const HyConfig *g = ctx->cfg;
    HyState *st = ctx->state;
    const SparkGpuError norm_err = Hy4Skl2_bf16_rmsnorm_pdl_bf16x8(
        ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
        st->q_resid, ctx->layer->q_norm, st->q_resid,
        g->q_lora, g->q_lora, g->epsilon);
    if (norm_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    const LmLaunchStatus lin_err = HyLinear(
        &ctx->layer->q_b, st->q_resid, st->q,
        ctx->rows, g->q_lora, ctx->rank_heads * ctx->qk_dim,
        ctx->step, ctx->stream, 0u);
    if (lin_err != LM_LAUNCH_OK) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkGpuError HyAttnIndexQScaled(
    const HyAttnCtx *ctx,
    uint32_t gx,
    uint32_t gy,
    bool use_mma) {
    const HyConfig *g = ctx->cfg;
    HyState *st = ctx->state;
    const SparkStageRunnerStep *step = ctx->step;
    const bool is_fp8 = ctx->layer->index_q.codec == HY_CODEC_FP8_BLOCK128;
    if (use_mma && is_fp8) {
        return Hy4Skl2_hy4_index_q_mma_skip_fp8_256(
            gx, gy, 1u, 0u, 1u, ctx->stream,
            ctx->layer->index_q.weight, ctx->layer->index_q.scale,
            st->q_resid, st->index_q,
            step->sequence_of_row, step->context_length, step->positions,
            ctx->rows, g->q_lora, ctx->idx_w, g->index_topk);
    }
    if (use_mma) {
        return Hy4Skl2_hy4_index_q_mma_skip_mxfp8_256(
            gx, gy, 1u, 0u, 1u, ctx->stream,
            ctx->layer->index_q.weight, ctx->layer->index_q.scale,
            st->q_resid, st->index_q,
            step->sequence_of_row, step->context_length, step->positions,
            ctx->rows, g->q_lora, ctx->idx_w, g->index_topk);
    }
    if (is_fp8) {
        return Hy4Skl2_glm52_index_q_exact_skip_fp8_128(
            gx, gy, 1u, 0u, 1u, ctx->stream,
            ctx->layer->index_q.weight, ctx->layer->index_q.scale,
            st->q_resid, st->index_q,
            step->sequence_of_row, step->context_length, step->positions,
            ctx->rows, g->q_lora, ctx->idx_w, g->index_topk);
    }
    return Hy4Skl2_hy4_index_q_exact_skip_mxfp8_128(
        gx, gy, 1u, 0u, 1u, ctx->stream,
        ctx->layer->index_q.weight, ctx->layer->index_q.scale,
        st->q_resid, st->index_q,
        step->sequence_of_row, step->context_length, step->positions,
        ctx->rows, g->q_lora, ctx->idx_w, g->index_topk);
}

static inline SparkStatus HyAttnIndexQSkip(const HyAttnCtx *ctx, bool use_mma) {
    const HyConfig *g = ctx->cfg;
    HyState *st = ctx->state;
    const SparkStageRunnerStep *step = ctx->step;
    const uint32_t gx = use_mma ? (ctx->idx_w / 64u) : ((ctx->idx_w + 7u) / 8u);
    const uint32_t gy = use_mma ? ((ctx->rows + 15u) / 16u) : ((ctx->rows + 7u) / 8u);
    SparkGpuError err;
    if (ctx->layer->index_q.codec == HY_CODEC_BF16) {
        err = use_mma
            ? Hy4Skl2_hy4_index_q_mma_skip_bf16_256(
                  gx, gy, 1u, 0u, 1u, ctx->stream,
                  ctx->layer->index_q.weight, st->q_resid, st->index_q,
                  step->sequence_of_row, step->context_length, step->positions,
                  ctx->rows, g->q_lora, ctx->idx_w, g->index_topk)
            : Hy4Skl2_g5n_index_q_exact_skip_128(
                  gx, gy, 1u, 0u, 1u, ctx->stream,
                  ctx->layer->index_q.weight, st->q_resid, st->index_q,
                  step->sequence_of_row, step->context_length, step->positions,
                  ctx->rows, g->q_lora, ctx->idx_w, g->index_topk);
    } else {
        err = HyAttnIndexQScaled(ctx, gx, gy, use_mma);
    }
    if (err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnRunIndexQ(const HyAttnCtx *ctx) {
    if (!ctx->run_idx) {
        return SPARK_STATUS_OK;
    }
    if (!ctx->prefill_unified && (ctx->rows <= 8u || ctx->exact != 0u)) {
        return HyAttnIndexQSkip(ctx, false);
    }
    if (!ctx->prefill_unified && ctx->exact == 0u && ctx->rows <= 64u) {
        return HyAttnIndexQSkip(ctx, true);
    }
    const LmLaunchStatus err = HyLinear(
        &ctx->layer->index_q, ctx->state->q_resid, ctx->state->index_q,
        ctx->rows, ctx->cfg->q_lora, ctx->idx_w, ctx->step, ctx->stream, 0u);
    if (err != LM_LAUNCH_OK) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnQueryRope(const HyAttnCtx *ctx) {
    const HyConfig *g = ctx->cfg;
    HyState *st = ctx->state;
    const SparkStageRunnerStep *step = ctx->step;
    if (ctx->rows == 1u && !ctx->prefill_unified) {
        const SparkGpuError err = Hy4Skl2_glm52_kv_b_key_rope_b1_32(
            g->latent / 16u, ctx->rank_heads, 1u, 0u, 1u, ctx->stream,
            st->q, ctx->layer->uk, step->positions, 0, st->query,
            g->nope, g->latent, ctx->qk_dim, 0u, 3u, ctx->log2_theta);
        if (err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        return SPARK_STATUS_OK;
    }
    const uint32_t unified = ctx->prefill_unified ? 1u : 0u;
    const SparkGpuError proj_err = LmPerHeadProjectChainLaunchC(
        g->nope, g->latent, ctx->qk_dim, 0u, ctx->slot,
        st->q, ctx->layer->uk, st->query,
        ctx->rank_heads, ctx->rows, ctx->stream, ctx->exact, unified);
    if (proj_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    SparkGpuError rope_err;
    if (ctx->rank_heads == 4u) {
        rope_err = Hy4Skl2_glm52_prefill_extract_rope_256(
            (ctx->rows + 1u) / 2u, 1u, 1u, 0u, 1u, ctx->stream,
            st->q, st->query, step->positions, 0, ctx->rows,
            ctx->qk_dim, g->nope, ctx->slot, g->latent, ctx->log2_theta, 6u);
    } else {
        rope_err = Hy4Skl2_hy4_flash_extract_rope_32(
            ctx->rows, ctx->rank_heads, 1u, 0u, 1u, ctx->stream,
            st->q, st->query, step->positions, ctx->rows, ctx->rank_heads,
            ctx->qk_dim, g->nope, ctx->slot, g->latent, ctx->log2_theta);
    }
    if (rope_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnStoreIndex(const HyAttnCtx *ctx, const uint32_t *store_pos) {
    const HyConfig *g = ctx->cfg;
    HyState *st = ctx->state;
    const HyLayer *ly = ctx->layer;
    const SparkStageRunnerStep *step = ctx->step;
    const uint32_t gx = ctx->host_dense ? ctx->rows : g->index_heads + 1u;
    const uint32_t gy = ctx->host_dense ? 1u : ctx->rows;
    const uint32_t dense_flag = ctx->host_dense ? 1u : 0u;
    const float scale = (float)(1.0 / sqrt((double)g->index_heads) / sqrt((double)g->index_dim));
    if (ctx->is_compressed) {
        const LmKvShardView *tok_view = &st->index_views[ly->index_slot];
        const LmKvShardView *grp_view = &st->index_views[g->index_layers + ly->index_slot];
        const SparkGpuError tok_err = Hy4Skl2_hy4_flash_index_tok_store_128(
            gx, gy, 1u, 0u, 1u, ctx->stream,
            st->index_q, st->index_k, ly->index_tok_norm, st->index_weights,
            step->positions, store_pos, step->sequence_of_row, step->context_length,
            tok_view, dense_flag, g->index_heads, g->index_topk, scale, g->epsilon, ctx->log2_theta);
        const SparkGpuError grp_err = Hy4Skl2_hy4_flash_index_pool_group_128(
            ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
            ly->index_k_val, ly->index_k_gate, ly->index_ape, ly->index_k_norm,
            step->positions, store_pos, step->sequence_of_row,
            tok_view, grp_view, g->epsilon, ctx->log2_theta);
        if (tok_err != SPARK_GPU_SUCCESS || grp_err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        return SPARK_STATUS_OK;
    }
    if (ctx->has_idx) {
        const SparkGpuError prep_err = Hy4Skl2_hy4_index_prep_store_128(
            gx, gy, 1u, 0u, 1u, ctx->stream,
            st->index_q, st->index_k, ly->index_k_norm, ly->index_k_bias, st->index_weights,
            step->positions, store_pos, step->sequence_of_row, step->context_length,
            &st->index_views[ly->index_slot], dense_flag, g->index_heads, g->index_topk,
            scale, g->index_norm_epsilon, ctx->log2_theta);
        if (prep_err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnKvStore(const HyAttnCtx *ctx) {
    const SparkStageRunnerStep *step = ctx->step;
    HyState *st = ctx->state;
    const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
    const uint32_t gather_flag = ctx->use_kv_gather ? 1u : 0u;
    CudaStageRowState(ctx->base, ctx->index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
    const SparkGpuError kv_err = Hy4Skl2_hy4_kv_prep_store_256(
        ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
        st->kv, ctx->layer->kv_norm, step->positions, store_pos,
        step->sequence_of_row, ctx->kv_view, gather_flag,
        ctx->cfg->epsilon, ctx->log2_theta);
    if (kv_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    SparkStatus status = HyAttnStoreIndex(ctx, store_pos);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    CudaStageRowState(ctx->base, ctx->index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
    if (ctx->is_swa) {
        const SparkGpuError swa_err = Hy4Skl2_hy4_flash_window_list_256(
            ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
            step->positions, st->selected, ctx->rows, ctx->cfg->sliding_window);
        if (swa_err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnScoreCompressed(
    const HyAttnCtx *ctx,
    uint32_t score_stride,
    const uint32_t *forks,
    const uint32_t *offs) {
    HyState *st = ctx->state;
    const HyConfig *g = ctx->cfg;
    const SparkStageRunnerStep *step = ctx->step;
    const uint32_t bn = ctx->rows > ctx->base->slots ? ctx->rows : ctx->base->slots;
    const uint32_t gb = (score_stride + 7u) / 8u;
    const SparkGpuError b_err = Hy4Skl2_hy4_flash_group_bounds_256(
        (bn + 255u) / 256u, 1u, 1u, 0u, 1u, ctx->stream,
        step->positions, step->context_length, st->group_pos, st->group_ctx,
        ctx->rows, ctx->base->slots);
    const SparkGpuError s_err = Hy4Skl2_hy4_flash_index_score_groups_256(
        gb < 64u ? gb : 64u, ctx->rows, 1u, 0u, 1u, ctx->stream,
        st->index_q, st->index_weights,
        &st->index_views[g->index_layers + ctx->layer->index_slot],
        step->sequence_of_row, step->context_length, step->positions,
        ctx->rows, score_stride, score_stride, st->index_scores,
        forks, offs, g->index_topk);
    if (b_err != SPARK_GPU_SUCCESS || s_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnScoreSkip(
    const HyAttnCtx *ctx,
    uint32_t score_stride,
    const uint32_t *forks,
    const uint32_t *offs) {
    HyState *st = ctx->state;
    const SparkStageRunnerStep *step = ctx->step;
    const LmKvShardView *idx_view = &st->index_views[ctx->layer->index_slot];
    const uint32_t warps = LM_INDEX_SCORE_WARPS;
    const uint32_t tile = LM_INDEX_SCORE_TILE_POSITIONS;
    SparkGpuError err;
    if (ctx->rows <= 8u) {
        const uint32_t raw_bx = (score_stride + warps * tile - 1u) / (warps * tile);
        err = Hy4Skl2_glm52_index_score_skip_h32_r1(
            raw_bx < 48u ? raw_bx : 48u, ctx->rows, 1u, 0u, 1u, ctx->stream,
            st->index_q, st->index_weights, idx_view,
            step->sequence_of_row, step->context_length, step->positions,
            ctx->rows, score_stride, 1.0f, st->index_scores,
            forks, offs, ctx->cfg->index_topk);
    } else {
        const uint32_t raw_bx = (score_stride + tile - 1u) / tile;
        const uint32_t gy = (ctx->rows + warps - 1u) / warps;
        err = Hy4Skl2_glm52_index_score_skip_h32_r8(
            raw_bx < 48u ? raw_bx : 48u, gy, 1u, 0u, 1u, ctx->stream,
            st->index_q, st->index_weights, idx_view,
            step->sequence_of_row, step->context_length, step->positions,
            ctx->rows, score_stride, 1.0f, st->index_scores,
            forks, offs, ctx->cfg->index_topk);
    }
    if (err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnPadCandidates(
    const HyAttnCtx *ctx,
    uint32_t padded_rows,
    uint32_t keep) {
    if (padded_rows <= ctx->rows) {
        return SPARK_STATUS_OK;
    }
    const uint64_t total = (uint64_t)(padded_rows - ctx->rows) * keep;
    const uint32_t gx = (uint32_t)((total + HY_THREADS - 1u) / HY_THREADS);
    if (Hy4Skl2_g5n_pad_candidates_256(
            gx, 1u, 1u, 0u, 1u, ctx->stream,
            (uint8_t *)ctx->state->received, ctx->rows, padded_rows, keep) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnGatherMerge(
    const HyAttnCtx *ctx,
    SparkKvShard sel_shard,
    uint32_t keep,
    uint32_t recall) {
    HyState *st = ctx->state;
    const SparkStageRunnerStep *step = ctx->step;
    const uint32_t *sel_ctx = ctx->is_compressed ? st->group_ctx : step->context_length;
    const uint32_t *sel_pos = ctx->is_compressed ? st->group_pos : step->positions;
    uint32_t *merge_dst = ctx->is_compressed ? st->recalled_groups : st->selected;
    if (ctx->degree <= 1u) {
        return HyMergeChunked(
            st, sel_shard, (uint8_t *)st->received, (uint64_t)ctx->rows * keep, keep,
            step, sel_ctx, sel_pos, recall, 0u, ctx->rows, merge_dst, ctx->stream);
    }
    const uint32_t slice = ctx->select_slice;
    const uint32_t own_first = ctx->base->tp_rank * slice;
    const uint32_t rem = own_first < ctx->rows ? ctx->rows - own_first : 0u;
    const uint32_t own_rows = rem < slice ? rem : slice;
    SparkStatus status = HyAttnPadCandidates(ctx, slice * ctx->degree, keep);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = CudaStageRound(
        ctx->base, ctx->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
        2u * slice, 2u * keep, st->received, st->send);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = HyMergeChunked(
        st, sel_shard, st->send, (uint64_t)slice * keep, keep,
        step, sel_ctx, sel_pos, recall, own_first, own_rows,
        st->split_positions, ctx->stream);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return CudaStageRoundNoWire(
        ctx->base, ctx->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        slice, 2u * recall, st->split_positions, merge_dst);
}

static inline SparkStatus HyAttnExpandGroups(const HyAttnCtx *ctx, uint32_t recall) {
    if (!ctx->is_compressed) {
        return SPARK_STATUS_OK;
    }
    const SparkStageRunnerStep *step = ctx->step;
    const SparkGpuError exp_err = Hy4Skl2_hy4_flash_expand_groups_256(
        ctx->rows, 1u, 1u, 0u, 1u, ctx->stream, ctx->state->recalled_groups,
        step->sequence_of_row, step->context_length, step->positions,
        ctx->state->selected, ctx->rows, recall, ctx->cfg->index_topk);
    if (exp_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnGatherIndex(const HyAttnCtx *ctx) {
    if (!ctx->run_idx) {
        return SPARK_STATUS_OK;
    }
    HyState *st = ctx->state;
    const HyConfig *g = ctx->cfg;
    const SparkStageRunnerStep *step = ctx->step;
    const LmKvShardView *idx_view = &st->index_views[ctx->layer->index_slot];
    const uint32_t local_keys = SparkKvShardGatherKeys(idx_view->shard, ctx->gather_ctx);
    const uint32_t recall = ctx->is_compressed ? (g->index_topk / g->index_kpool - 1u) : g->index_topk;
    const SparkKvShard cmp_shard = { ctx->degree, ctx->base->tp_rank, 1u };
    const SparkKvShard sel_shard = ctx->is_compressed ? cmp_shard : idx_view->shard;
    const uint32_t local_units = ctx->is_compressed ? (local_keys + g->index_kpool - 1u) / g->index_kpool : local_keys;
    const uint32_t stride = (local_units > 0u && local_units <= st->local_capacity) ? local_units : st->local_capacity;
    const uint32_t keep = stride < recall ? stride : recall;
    const uint32_t *sel_ctx = ctx->is_compressed ? st->group_ctx : step->context_length;
    const uint32_t *sel_pos = ctx->is_compressed ? st->group_pos : step->positions;
    SparkStatus status;
    if (ctx->is_compressed) {
        status = HyAttnScoreCompressed(ctx, stride, 0, 0);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    } else if (LmWeightedSparseScoreLaunchC(
                   g->page_slots, ctx->idx_slot_b, g->index_heads, g->index_dim, 0u, 1u, 0,
                   *idx_view, st->index_q, st->index_weights, step->sequence_of_row,
                   step->context_length, step->positions, ctx->rows, stride, 1.0f,
                   st->index_scores, ctx->stream, 0, 0, g->index_topk) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    if (LmIndexSelectLocalLaunchC(
            sel_shard, st->index_scores, stride, step->sequence_of_row, sel_ctx, sel_pos,
            keep, recall, ctx->rows, (uint8_t *)st->received, HyBase(st)->kv_error,
            ctx->stream) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    status = HyAttnGatherMerge(ctx, sel_shard, keep, recall);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return HyAttnExpandGroups(ctx, recall);
}

static inline SparkStatus HyAttnBuildAllView(const HyAttnCtx *ctx, LmKvShardGatherAllView *all_view) {
    memset(all_view, 0, sizeof(*all_view));
    if (ctx->prior_ctx == 0u) {
        return SPARK_STATUS_OK;
    }
    HyState *st = ctx->state;
    const HyConfig *g = ctx->cfg;
    const SparkGpuError meta_err = Hy4Skl2_g5n_gather_meta_32(
        1u, 1u, 1u, 0u, 1u, ctx->stream,
        ctx->step->sequence_of_row, ctx->prior_ctx,
        st->gather_seq, st->gather_offset, st->gather_context);
    const SparkGpuError pack_err = LmKvShardGatherPackRangeLaunchC(
        *ctx->kv_view, st->gather_seq, st->gather_offset, st->gather_context,
        1u, 0u, LM_KV_SHARD_KEYS_ALL, ctx->prior_keys,
        (uint8_t *)st->send, g->page_slots, ctx->kv_page_b, ctx->kv_slot_b, ctx->stream);
    if (meta_err != SPARK_GPU_SUCCESS || pack_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    const SparkStatus status = CudaStageRoundNoWire(
        ctx->base, ctx->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        ctx->kv_pack_units, 0u, st->send, st->gathered);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    const int32_t init_rc = LmKvShardGatherAllViewInitC(
        all_view, g->page_slots, 1u, ctx->kv_view->pages, ctx->kv_view->shard,
        (const uint8_t *)st->gathered, ctx->kv_rank_stride,
        st->gather_offset, st->gather_context);
    if (init_rc != 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnPrefillUnion(
    const HyAttnCtx *ctx,
    const LmKvShardGatherAllView *all_view,
    uint32_t p_shared) {
    HyState *st = ctx->state;
    const HyConfig *g = ctx->cfg;
    const SparkStageRunnerStep *step = ctx->step;
    const float *rank_sinks = ctx->layer->sinks + (uint64_t)ctx->base->tp_rank * ctx->rank_heads;
    uint8_t *ubase = (uint8_t *)st->received;
    uint32_t *u_pos = (uint32_t *)ubase;
    uint8_t *u_mask = ubase + ctx->pos_bytes;
    uint32_t *u_cnt = (uint32_t *)(ubase + ctx->pos_bytes + ctx->mask_bytes);
    if (ctx->has_idx) {
        const SparkGpuError fill_err = Hy4Skl2_k3_fill_dense_selected_256(
            ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
            step->sequence_of_row, step->context_length, step->positions,
            st->selected, g->index_topk);
        const SparkGpuError union_err = LmPrefillSparseUnionLaunchC(
            4u, g->index_topk, ctx->sparse_blocks, st->selected, step->positions,
            ctx->rows, 0, ctx->union_cap, u_pos, u_mask, u_cnt, ctx->stream);
        if (fill_err != SPARK_GPU_SUCCESS || union_err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    const SparkGpuError sp_err = Hy4Skl2_hy4_gather_prefill_sparse_256(
        ctx->sparse_blocks, 1u, 1u, p_shared, 1u, ctx->stream,
        st->query, all_view, st->kv, ctx->old_ctx,
        step->sequence_of_row, step->positions, rank_sinks,
        ctx->qk_scale, st->latent, ctx->rows,
        u_pos, u_mask, u_cnt, ctx->union_cap);
    if (sp_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnPrefillFallback(
    const HyAttnCtx *ctx,
    const LmKvShardGatherAllView *all_view) {
    HyState *st = ctx->state;
    const HyConfig *g = ctx->cfg;
    const SparkStageRunnerStep *step = ctx->step;
    const float *rank_sinks = ctx->layer->sinks + (uint64_t)ctx->base->tp_rank * ctx->rank_heads;
    if (!ctx->host_dense) {
        const SparkGpuError sp_err = Hy4Skl2_hy4_split_selected_256(
            ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
            all_view->shard.degree, all_view->shard.rank, all_view->shard.grain,
            st->selected, step->sequence_of_row, step->context_length, step->positions,
            ctx->sel_limit, st->split_positions, st->split_offsets);
        if (sp_err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    const uint64_t q_stride = (uint64_t)ctx->rows * ctx->rank_heads * ctx->slot;
    const uint64_t r_stride = (uint64_t)ctx->rows * ctx->rank_heads * HyRecord(g);
    const uint32_t *sel = ctx->host_dense ? 0 : st->selected;
    const uint32_t *s_pos = ctx->host_dense ? 0 : st->split_positions;
    const uint32_t *s_off = ctx->host_dense ? 0 : st->split_offsets;
    const SparkGpuError att_err = LmLatentShardAttendHeadsLaunchC(
        g->page_slots, ctx->kv_page_b, ctx->kv_slot_b, g->latent, g->rope,
        LmKvShardGatherAllToAnyView(*all_view), st->query, q_stride,
        ctx->rank_heads, ctx->rank_heads, step->sequence_of_row, step->context_length,
        step->positions, sel, ctx->sel_limit, ctx->sel_limit, ctx->qk_scale,
        st->send, r_stride, ctx->rank_heads, 1u, ctx->rows, ctx->stream,
        s_pos, s_off, 4u, 0, 0);
    const SparkGpuError mrg_err = LmLatentShardMergeLaunchC(
        g->latent, st->send, r_stride, 1u, ctx->rank_heads,
        st->latent, ctx->rows, ctx->stream, rank_sinks);
    if (att_err != SPARK_GPU_SUCCESS || mrg_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnGatherPrefill(const HyAttnCtx *ctx) {
    SparkStatus status = HyAttnGatherIndex(ctx);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    LmKvShardGatherAllView all_view;
    status = HyAttnBuildAllView(ctx, &all_view);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    const uint32_t p_shared = LmPrefillAttnSharedBytesC(ctx->slot, LM_PREFILL_ATTN_QUERIES);
    if (ctx->host_dense && ctx->rank_heads == 4u) {
        const float *rank_sinks = ctx->layer->sinks + (uint64_t)ctx->base->tp_rank * ctx->rank_heads;
        const SparkGpuError err = Hy4Skl2_hy4_gather_prefill_dense_256(
            (ctx->rows + 3u) / 4u, 1u, 1u, p_shared, 1u, ctx->stream,
            ctx->state->query, &all_view, ctx->state->kv, ctx->old_ctx,
            ctx->step->sequence_of_row, ctx->step->positions, rank_sinks,
            ctx->qk_scale, ctx->state->latent, ctx->rows, 0, 0, 0, 0u);
        if (err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        return SPARK_STATUS_OK;
    }
    if (ctx->union_fits) {
        return HyAttnPrefillUnion(ctx, &all_view, p_shared);
    }
    return HyAttnPrefillFallback(ctx, &all_view);
}

static inline SparkStatus HyAttnShardIndexCore(
    const HyAttnCtx *ctx,
    const LmKvShardView *idx_view,
    uint32_t stride,
    uint32_t keep,
    uint64_t *query_stride) {
    HyState *st = ctx->state;
    const HyConfig *g = ctx->cfg;
    const SparkStageRunnerStep *step = ctx->step;
    const uint32_t recall = ctx->is_compressed ? (g->index_topk / g->index_kpool - 1u) : g->index_topk;
    const SparkKvShard cmp_shard = { ctx->degree, ctx->base->tp_rank, 1u };
    const SparkKvShard sel_shard = ctx->is_compressed ? cmp_shard : idx_view->shard;
    const uint32_t *sel_ctx = ctx->is_compressed ? st->group_ctx : step->context_length;
    const uint32_t *sel_pos = ctx->is_compressed ? st->group_pos : step->positions;
    uint32_t *merge_dst = ctx->is_compressed ? st->recalled_groups : st->selected;
    const uint64_t cand_off = (*query_stride) * sizeof(uint16_t);
    const uint64_t total_b = cand_off + (uint64_t)ctx->rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
    const uint32_t g_units = (uint32_t)((total_b + ctx->unit_bytes - 1u) / ctx->unit_bytes);
    if (LmIndexSelectLocalLaunchC(
            sel_shard, st->index_scores, stride, step->sequence_of_row, sel_ctx, sel_pos,
            keep, recall, ctx->rows, (uint8_t *)st->query + cand_off,
            HyBase(st)->kv_error, ctx->stream) != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    SparkStatus status = CudaStageRoundNoWire(
        ctx->base, ctx->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        g_units, 0u, st->query, st->gathered);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    *query_stride = (uint64_t)g_units * g->hidden;
    const uint64_t cap = (uint64_t)g_units * (ctx->unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES);
    status = HyMergeChunked(
        st, sel_shard, (const uint8_t *)st->gathered + cand_off, cap, keep,
        step, sel_ctx, sel_pos, recall, 0u, ctx->rows, merge_dst, ctx->stream);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return HyAttnExpandGroups(ctx, recall);
}

static inline SparkStatus HyAttnShardIndex(const HyAttnCtx *ctx, uint64_t *query_stride) {
    HyState *st = ctx->state;
    const HyConfig *g = ctx->cfg;
    const SparkStageRunnerStep *step = ctx->step;
    const LmKvShardView *idx_view = &st->index_views[ctx->layer->index_slot];
    const uint32_t gctx = step->gather_context;
    const uint32_t eff_ctx = (gctx != 0u && gctx <= st->context_capacity) ? gctx : st->context_capacity;
    const uint32_t local_keys = SparkKvShardGatherKeys(idx_view->shard, eff_ctx);
    const uint32_t recall = ctx->is_compressed ? (g->index_topk / g->index_kpool - 1u) : g->index_topk;
    const uint32_t l_units = ctx->is_compressed ? (local_keys + g->index_kpool - 1u) / g->index_kpool : local_keys;
    const uint32_t stride = (l_units > 0u && l_units <= st->local_capacity) ? l_units : st->local_capacity;
    const uint32_t keep = stride < recall ? stride : recall;
    const uint32_t *forks = step->tree != 0u ? step->fork_positions : 0;
    const uint32_t *offs = step->tree != 0u ? step->slot_offsets : 0;
    SparkStatus status = ctx->is_compressed
        ? HyAttnScoreCompressed(ctx, stride, forks, offs)
        : HyAttnScoreSkip(ctx, stride, forks, offs);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = HyAttnShardIndexCore(ctx, idx_view, stride, keep, query_stride);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    const SparkGpuError sp_err = Hy4Skl2_hy4_split_selected_256(
        ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
        ctx->kv_view->shard.degree, ctx->kv_view->shard.rank, ctx->kv_view->shard.grain,
        st->selected, step->sequence_of_row, step->context_length, step->positions,
        g->index_topk, st->split_positions, st->split_offsets);
    if (sp_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnShardLaunch(const HyAttnCtx *ctx, uint64_t query_stride) {
    HyState *st = ctx->state;
    const HyConfig *g = ctx->cfg;
    const SparkStageRunnerStep *step = ctx->step;
    const uint32_t *sel = ctx->host_dense ? 0 : st->selected;
    const uint32_t *s_pos = ctx->host_dense ? 0 : st->split_positions;
    const uint32_t *s_off = ctx->host_dense ? 0 : st->split_offsets;
    const uint32_t *forks = step->tree != 0u ? step->fork_positions : 0;
    const uint32_t *offs = step->tree != 0u ? step->slot_offsets : 0;
    const SparkGpuError att_err = LmLatentShardAttendHeadsLaunchC(
        g->page_slots, ctx->kv_page_b, ctx->kv_slot_b, g->latent, g->rope,
        LmKvShardToAnyView(*ctx->kv_view), st->gathered, query_stride,
        ctx->rank_heads, ctx->rank_heads * ctx->degree,
        step->sequence_of_row, step->context_length, step->positions,
        sel, ctx->sel_limit, ctx->sel_limit, ctx->qk_scale,
        st->send, ctx->partial_stride, ctx->rank_heads, 1u, ctx->rows, ctx->stream,
        s_pos, s_off, 4u, forks, offs);
    if (att_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    const SparkStatus status = CudaStageRound(
        ctx->base, ctx->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
        (uint32_t)(ctx->partial_stride / ctx->record_unit), 0u, st->send, st->received);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    const float *rank_sinks = ctx->layer->sinks + (uint64_t)ctx->base->tp_rank * ctx->rank_heads;
    const SparkGpuError mrg_err = LmLatentShardMergeLaunchC(
        g->latent, st->received, ctx->partial_stride, ctx->degree,
        ctx->rank_heads, st->latent, ctx->rows, ctx->stream, rank_sinks);
    if (mrg_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttnShardAttend(const HyAttnCtx *ctx) {
    HyState *st = ctx->state;
    const SparkStageRunnerStep *step = ctx->step;
    uint64_t query_stride = (uint64_t)ctx->rows * ctx->rank_heads * ctx->slot;
    SparkStatus status;
    if (ctx->run_idx) {
        status = HyAttnShardIndex(ctx, &query_stride);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
        return HyAttnShardLaunch(ctx, query_stride);
    }
    if (ctx->is_swa) {
        const SparkGpuError swa_err = Hy4Skl2_hy4_split_selected_256(
            ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
            ctx->kv_view->shard.degree, ctx->kv_view->shard.rank, ctx->kv_view->shard.grain,
            st->selected, step->sequence_of_row, step->context_length, step->positions,
            ctx->cfg->sliding_window, st->split_positions, st->split_offsets);
        if (swa_err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    status = CudaStageRound(
        ctx->base, ctx->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        ctx->rows, ctx->rank_heads * ctx->slot, st->query, st->gathered);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return HyAttnShardLaunch(ctx, query_stride);
}

static inline SparkGpuError HyAttnValueChain(const HyAttnCtx *ctx) {
    const HyConfig *g = ctx->cfg;
    HyState *st = ctx->state;
    const uint32_t gx = g->value_dim / 16u;
    if (ctx->rows == 2u) {
        return Hy4Skl2_glm52_kv_b_value_chain_r2(
            gx, ctx->rank_heads, 1u, 0u, 1u, ctx->stream,
            st->latent, ctx->layer->uv, st->gate, st->value,
            ctx->rank_heads, ctx->rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
    }
    if (ctx->rows <= 4u) {
        return Hy4Skl2_glm52_kv_b_value_chain_r4(
            gx, ctx->rank_heads, 1u, 0u, 1u, ctx->stream,
            st->latent, ctx->layer->uv, st->gate, st->value,
            ctx->rank_heads, ctx->rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
    }
    return Hy4Skl2_glm52_kv_b_value_chain_r8(
        gx, ctx->rank_heads, 1u, 0u, 1u, ctx->stream,
        st->latent, ctx->layer->uv, st->gate, st->value,
        ctx->rank_heads, ctx->rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
}

static inline SparkStatus HyAttnValueOut(const HyAttnCtx *ctx) {
    const HyConfig *g = ctx->cfg;
    HyState *st = ctx->state;
    SparkGpuError uv_err;
    if (ctx->rows == 1u && !ctx->prefill_unified) {
        uv_err = Hy4Skl2_glm52_kv_b_value_b1_gate_32(
            g->value_dim / 16u, ctx->rank_heads, 1u, 0u, 1u, ctx->stream,
            st->latent, ctx->layer->uv, st->gate, st->value,
            g->latent, g->value_dim, g->value_dim, 0u, 2u);
    } else if (!ctx->prefill_unified && ctx->rows <= LM_PROJECT_CHAIN_ROWS) {
        uv_err = HyAttnValueChain(ctx);
    } else if (ctx->exact == 0u) {
        const uint32_t gx = g->value_dim / LM_PROJECT_MMA_OUTPUTS;
        const uint32_t gz = (ctx->rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS;
        uv_err = Hy4Skl2_glm52_kv_b_value_mma_gate_128(
            gx, ctx->rank_heads, gz, 0u, 1u, ctx->stream,
            st->latent, ctx->layer->uv, st->gate, st->value,
            ctx->rank_heads, ctx->rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
    } else {
        const uint32_t unified = ctx->prefill_unified ? 1u : 0u;
        const SparkGpuError proj_err = LmPerHeadProjectChainLaunchC(
            g->latent, g->value_dim, g->latent, 0u, g->value_dim,
            st->latent, ctx->layer->uv, st->value,
            ctx->rank_heads, ctx->rows, ctx->stream, ctx->exact, unified);
        if (proj_err != SPARK_GPU_SUCCESS) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        uv_err = Hy4Skl2_ling_output_gate_256(
            ctx->rows, 1u, 1u, 0u, 1u, ctx->stream,
            st->value, st->gate, ctx->rank_heads * g->value_dim);
    }
    if (uv_err != SPARK_GPU_SUCCESS) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    const LmLaunchStatus out_err = HyLinear(
        &ctx->layer->out, st->value, st->partial,
        ctx->rows, ctx->rank_heads * g->value_dim, g->hidden,
        ctx->step, ctx->stream, 0u);
    if (out_err != LM_LAUNCH_OK) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

#endif
