#pragma once

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/family/stagepack/spark_stagepack_manifest.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_expert_planes.h"
#include "sparkpipe/spark_kv_shard.h"
#include "sparkpipe/spark_rope_plan.h"
#include "sparkpipe/spark_row_layout.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_glm52_family.h"
#include "sparkpipe/spark_glm52_stagepack.h"
#include "inference/kernels/attn.h"
#include "inference/kernels/attn_prefill.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/attn_split.h"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/head.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/index_select.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/route.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/topk.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/topk_exact_plan.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/weight_codec.h"
#include "inference/kernels/weight_prefetch.h"
#include "glm52_row_shard.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_glm52_embedded.h"

#define GLM_THREADS 256u
#define GLM_PAGE_SLOTS 64u
#define GLM_GRANULE 8u
#define GLM_TILE_N 128u
#define GLM_STREAM_EXPERT_ROWS 256u
#define GLM_STREAM_EXPERT_BF16_ROWS 512u
#define GLM_STREAM_EXPERT_W2_ROWS 128u
#define GLM_CANDIDATE_BYTES 8u
#define GLM_SCATTER_ROWS 256u
#define GLM_PREFILL_HEADS 4u
#define GLM_PREFILL_QUERIES 32u
#define GLM_PREFILL_BLOCK_ROWS (GLM_PREFILL_QUERIES / GLM_PREFILL_HEADS)
#define GLM_PREFILL_SPANS 8u
#define GLM_PLAN_ARRAYS 3u
#define GLM_PLAN_WORDS 2u
#define GLM_DIGESTS 1u
#define GLM_DIGEST_WORDS (3u * GLM_DIGESTS)
#define GLM_TENSOR_KINDS SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT
#define GLM_MAX_TENSORS 2048u
#define GLM_MAX_LAYERS 128u

typedef struct GlmConfig {
    uint32_t tp_degree, index_layers, linear_codec, expert_codec;
    uint32_t hidden, layers, first_routed, vocab, heads, latent, rope, nope, value, query_a, selected, max_positions;
    uint32_t index_heads, index_dim, experts, top_k, expert_inter, dense_inter;
    uint32_t query_gate, query_concat, norm_gate_rank, expert_groups, top_groups;
    uint32_t rope_original_positions, norm_round_first, rope_rounded_terms;
    LmRopePairing index_pairing;
    float rms_epsilon, index_epsilon, index_scale, rope_theta, qk_scale, routed_scale;
    float rope_factor, rope_beta_fast, rope_beta_slow;
    uint32_t (*full_indexer)(uint32_t layer);
    const SparkGlm52StagePackGeometry *(*pack_geometry)(void);
    const char *tag, *report_tag, *weightd_model, *revision, *contract;
} GlmConfig;

#include "glm52_stage_linear.h"

static inline bool gp_expert_aligned(const GlmBuffers *b, const GlmConfig *c)
{
    if (!b->expert_w1_weight || !b->expert_w2_weight)
        return false;
    if (glm_expert_scaled(c) != 0u && (!b->expert_w1_scale || !b->expert_w2_scale))
        return false;
    if (!LmIsAligned16(b->expert_w2_weight) || !LmIsAligned16(b->intermediate_bf16) ||
        !LmIsAligned16(b->expert_out_bf16))
        return false;
    if (c->expert_codec == SPARK_WEIGHT_CODEC_BF16)
        return LmIsAligned32(b->expert_w1_weight) && LmIsAligned32(b->normed_bf16);
    return LmIsAligned16(b->expert_w1_weight) && LmIsAligned16(b->normed_bf16);
}

static inline bool gp_shared_up_ok(const GlmBuffers *b, const GlmConfig *c)
{
    if (!b->weights->shared_gate_up.weight || (glm_linear_scaled(c) != 0u && !b->weights->shared_gate_up.scale))
        return false;
    if (c->linear_codec == SPARK_WEIGHT_CODEC_BF16)
        return LmIsAligned32(b->weights->shared_gate_up.weight) && LmIsAligned32(b->normed_bf16);
    return LmIsAligned16(b->weights->shared_gate_up.weight) && LmIsAligned16(b->normed_bf16);
}

static inline bool gp_shared_ok(const GlmBuffers *b, const GlmConfig *c)
{
    if (!b->weights->shared_down.weight || (glm_linear_scaled(c) != 0u && !b->weights->shared_down.scale))
        return false;
    return LmIsAligned16(b->weights->shared_down.weight) && gp_shared_up_ok(b, c);
}

static inline uint32_t glm_moe_fused_ready(const GlmBuffers *b)
{
    const GlmConfig *c = b->cfg;
    bool fp8_p = c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3;
    bool bf_e = c->expert_codec == SPARK_WEIGHT_CODEC_BF16 || c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
    if (!fp8_p && !(bf_e && c->linear_codec == SPARK_WEIGHT_CODEC_BF16))
        return 0u;
    uint32_t rmax = c->linear_codec == SPARK_WEIGHT_CODEC_BF16 ? 4u : 8u;
    bool sh_ok = c->hidden % 128u == 0u && c->hidden / 16u >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES;
    if (!sh_ok || b->single_sequence_rows != 0u || b->rows < 1u || b->rows > rmax)
        return 0u;
    if (c->top_k != 8u || b->expert_intermediate != 128u || b->shared_intermediate != 128u)
        return 0u;
    if (!LmIsAligned16(b->intermediate_bf16) || !LmIsAligned16(b->gate_up_bf16))
        return 0u;
    if (!b->expert_w1_weight || !b->expert_w2_weight || !LmIsAligned16(b->expert_w2_weight))
        return 0u;
    if (glm_expert_scaled(c) != 0u && (!b->expert_w1_scale || !b->expert_w2_scale))
        return 0u;
    bool w1_al = c->expert_codec == SPARK_WEIGHT_CODEC_BF16
        ? LmIsAligned32(b->expert_w1_weight) : LmIsAligned16(b->expert_w1_weight);
    return (uint32_t)(w1_al && gp_shared_ok(b, c));
}

#include "glm52_stage_moe_helpers.h"

static inline int32_t glm_attn_kv_fast(const GlmBuffers *b, const uint16_t *kv_w, uint16_t *pq)
{
    typedef SparkGpuError (*KvFn)(uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
        const void *, const void *, const void *, const void *, const void *,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float);
    static const KvFn kFns[4] = {
        Glm52Skl2_glm52_kv_b_key_rope_chain_r2, Glm52Skl2_glm52_kv_b_key_rope_chain_r4,
        Glm52Skl2_glm52_kv_b_key_rope_chain_r8, Glm52Skl2_glm52_kv_b_key_rope_chain_multi
    };
    const GlmConfig *c = b->cfg;
    if (c->rope != 64u || c->latent % 16u != 0u || b->single_sequence_rows != 0u)
        return LM_LAUNCH_ERR_SHAPE;
    uint32_t qh = glm_query_head(c), ut = glm_rope_table(c), rt = (uint32_t)(c->rope_rounded_terms != 0u);
    uint32_t lblk = c->latent / 16u;
    float l2t = log2f(c->rope_theta);
    if (b->rows == 1u && c->nope % 64u == 0u && c->nope <= 256u && lblk * b->attn_heads >= 48u)
        return GLM_K2(Glm52Skl2_glm52_kv_b_key_rope_b1_32, lblk, b->attn_heads, b->stream,
            b->q_bf16, kv_w, b->positions, b->rope_table, pq, c->nope, c->latent, qh, ut, rt, l2t) ==
            SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    bool ch_ok = c->nope % 8u == 0u && c->nope <= 200u && b->rows > 1u;
    if (!ch_ok || (b->rows > 16u && !b->row_exact))
        return LM_LAUNCH_ERR_SHAPE;
    uint32_t ri = (uint32_t)(b->rows > 2u) + (uint32_t)(b->rows > 4u) + (uint32_t)(b->rows > 8u);
    return GLM_K2(kFns[ri], lblk, b->attn_heads, b->stream, b->q_bf16, kv_w, b->positions, b->rope_table,
        pq, b->attn_heads, b->rows, c->nope, c->latent, qh, ut, rt, l2t) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#include "glm52_stage_attn.h"

static inline void glm_release(void *m)
{
    GlmState *s = (GlmState *)m;
    if (s->rope_table != 0)
        (void)SparkGpuFree(s->rope_table);
    if (s->host_staging != 0)
        (void)SparkGpuFreeHost(s->host_staging);
}

static inline SparkStatus glm_arrange(void *m)
{
    GlmState *s = (GlmState *)m;
    const GlmConfig *c = s->cfg;
    uint32_t ord = 0u;
    for (uint32_t l = 0u; l < c->layers; ++l)
        s->layers[l].index_ordinal = c->full_indexer(l) != 0u ? ord++ : UINT32_MAX;
    if (ord != c->index_layers || !s->final_norm) {
        fprintf(stderr, "%s: %u indexer layers bound, need %u\n", c->tag, ord, c->index_layers);
        SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_upload(void *m)
{
    GlmState *s = (GlmState *)m;
    const GlmConfig *c = s->cfg;
    size_t hbytes = (size_t)(3u * (uint64_t)s->base.max_rows * sizeof(uint32_t) + 64u);
    void *hs = 0;
    if (SparkGpuHostAlloc(&hs, hbytes, SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS) {
        s->host_staging = 0;
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    s->host_staging = (uint32_t *)hs;
    s->host_order = s->host_staging;
    s->host_positions = s->host_staging + s->base.max_rows;
    s->host_slots = s->host_positions + s->base.max_rows;
    if (glm_rope_table(c) != 0u) {
        float freqs[128];
        size_t bytes = (size_t)(c->rope / 2u) * sizeof(float);
        SparkRopeYarnRampTable(freqs, c->rope, c->rope_theta, c->rope_factor,
            c->rope_beta_fast, c->rope_beta_slow, c->rope_original_positions);
        void *rt = 0;
        if (SparkGpuMalloc(&rt, bytes) != SPARK_GPU_SUCCESS ||
            SparkGpuMemcpy(rt, freqs, bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        s->rope_table = (float *)rt;
    }
    if (s->shard_split_done != 0 && s->shard_split_done_count != 0u &&
        SparkGpuMemset(s->shard_split_done, 0, (size_t)s->shard_split_done_count * sizeof(uint32_t)) !=
            SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    fprintf(stderr, "%s rank=%u arena_bytes=%" PRIu64 " rows=%u slots=%u positions=%u "
        "scatter_units=%u/%u/%u gather_latent=%u x %u units select_rows=%u\n",
        c->tag, s->base.tp_rank, s->base.arena_bytes, s->base.max_rows, s->base.slots, s->max_positions,
        s->query_units_max, s->indexing_units_max, s->partial_units_max,
        s->latent_max.chunks, s->latent_max.chunk_units, s->select_rows_max);
    return SPARK_STATUS_OK;
}

#include "glm52_stage_pack.h"

#define glm_row_sharded(w) ((uint32_t)((w)->ordered && (w)->rows >= GLM_ROW_SHARD_ROWS))

typedef struct GlmShardNorm {
    const uint16_t *partial, *weight, *gd, *gu;
    uint32_t layer, keep;
} GlmShardNorm;

static inline SparkStatus glm_row_shard(GlmState *s, const GlmFrame *f, GlmShardNorm n)
{
    const GlmConfig *c = s->cfg;
    GlmRowShare row = GlmRowShareOf(f->wave.rows, s->base.tp_degree, s->base.tp_rank);
    SparkStatus st = CudaStageRoundNoWire(&s->base, f->stream,
        SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16,
        row.share * s->base.tp_degree, 0u, n.partial, s->row_share);
    if (st != SPARK_STATUS_OK)
        return st;
    GlmBuffers nb = f->b;
    nb.rows = row.count;
    if (GlmRowShareNormC(c->norm_round_first, &row, s->row_share, s->residual, n.weight, n.keep,
            s->row_normed, c->hidden, c->rms_epsilon, f->stream) != SPARK_GPU_SUCCESS ||
        glm_launched() != LM_LAUNCH_OK || glm_norm_gate(&nb, s->row_normed, n.gd, n.gu) != LM_LAUNCH_OK)
        return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "row shard norm", n.layer, 0u);
    return CudaStageRoundNoWire(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        row.share, 0u, s->row_normed, s->normed);
}

static inline uint32_t glm_frame_shape(const SparkStageRunnerStep *step)
{
    uint32_t lim = step->commit == 0u ? SPARK_STAGE_RUNNER_GRAPH_ROWS : LM_SKINNY_ROWS;
    if (step->last_rows_only != 0u || step->sequences != 1u)
        return 0u;
    return (uint32_t)(step->rows > 1u && step->rows <= lim && (!step->tree || !step->commit));
}

static inline uint32_t glm_graph_key(void *m, const SparkStageRunnerStep *step)
{
    (void)m;
    if (step->last_rows_only != 0u)
        return 0u;
    if (step->rows == step->sequences && !step->tree)
        return 1u;
    if (glm_frame_shape(step) != 0u)
        return 2u;
    return (uint32_t)(!step->commit && step->rows > step->sequences && !step->tree);
}

static inline uint32_t glm_step_begin_ok(const GlmState *s, const SparkStageRunnerStep *step, uint32_t ordered)
{
    if (!step->rows || step->rows > s->base.max_rows || step->sequences > s->base.slots)
        return 0u;
    if (!s->base.kv_attached || !step->positions || !step->sequence_of_row)
        return 0u;
    if (ordered && (!step->host_positions || !step->host_sequence_of_row))
        return 0u;
    if (!step->tree)
        return 1u;
    if (step->commit != 0u || step->sequences != 1u)
        return 0u;
    return (uint32_t)(step->slots && step->fork_positions && step->slot_offsets);
}

static inline SparkStatus glm_step_begin(void *m, const SparkStageRunnerStep *step, void *fv, void *sv)
{
    GlmState *s = (GlmState *)m;
    GlmFrame *f = (GlmFrame *)fv;
    SparkGpuStream stream = (SparkGpuStream)sv;
    uint32_t rows = step->rows;
    uint32_t exact = (uint32_t)(step->commit == 0u);
    bool multi_r = rows != step->sequences && (!glm_frame_shape(step) || step->graph_key != 2u);
    uint32_t ordered = (uint32_t)(exact == 0u && (step->last_rows_only != 0u || multi_r));
    s->route_fault = step->route_fault;
    *f = (GlmFrame){.step = step, .stream = stream, .ordered = ordered, .exact = exact};
    if (glm_step_begin_ok(s, step, ordered) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (ordered == 0u)
        return SPARK_STATUS_OK;
    if (SparkRowLayoutLaneMajorOrder(rows, step->host_sequence_of_row, s->host_order) != SPARK_STATUS_OK)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (uint32_t r = 0u; r < rows; ++r) {
        s->host_positions[r] = step->host_positions[s->host_order[r]];
        s->host_slots[r] = step->host_sequence_of_row[s->host_order[r]];
    }
    size_t rb = (size_t)rows * sizeof(uint32_t);
    if (SparkGpuMemcpyAsync(s->order, s->host_order, rb, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
        SparkGpuMemcpyAsync(s->positions, s->host_positions, rb, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) !=
            SPARK_GPU_SUCCESS ||
        SparkGpuMemcpyAsync(s->wave_slots, s->host_slots, rb, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) !=
            SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    f->regime = (GlmRegime){s->host_positions, s->max_positions, s->cfg->selected};
    return SPARK_STATUS_OK;
}

static inline void glm_plan_wave(const GlmState *s, GlmFrame *f)
{
    const SparkStageRunnerStep *step = f->step;
    GlmWave *w = &f->wave;
    *w = (GlmWave){.first = f->first, .ordered = f->ordered, .exact = f->exact};
    if (!w->ordered) {
        uint32_t rem = step->rows - f->first;
        uint32_t u_out[3];
        w->rows = rem < s->scatter_rows ? rem : s->scatter_rows;
        w->context = (step->context != 0u && step->context < s->max_positions) ? step->context : s->max_positions;
        glm_scatter_sizes(s, w->rows, u_out, &w->candidate_offset);
        w->query_units = u_out[0];
        w->indexing_units = u_out[1];
        w->partial_units = u_out[2];
        return;
    }
    w->rows = SparkRowLayoutPackedSpanWaveRowCount(f->first, step->rows, s->host_slots,
        glm_sel_regime, &f->regime, s->base.max_rows, 1u);
    for (uint32_t r = 0u; r < w->rows; ++r)
        if (s->host_positions[w->first + r] + 1u > w->context)
            w->context = s->host_positions[w->first + r] + 1u;
    w->gather = 1u;
    uint32_t ob = w->rows != 0u ? glm_old_bound(s->host_positions + w->first, w->rows) : 0u;
    w->old_bound = ob != UINT32_MAX ? ob : w->context;
    w->latent = glm_gather_layout(s, w->old_bound);
    w->select_keep = glm_shard_keep(s->cfg, s->shard, w->context);
    w->select_slice = (w->rows + s->base.tp_degree - 1u) / s->base.tp_degree;
    w->select_rows = w->select_slice * s->base.tp_degree;
}

static inline SparkGpuError glm_wave_btable(const GlmState *s, const GlmFrame *f, SparkGpuStream stream)
{
    return LmPrefillBlockTableLaunchC(GLM_PREFILL_HEADS, GLM_PREFILL_QUERIES, glm_view_of(s, s->kv_pool),
        f->slots, f->wave.rows, s->block_table, glm_prefill_blocks(f->wave.rows), 0, GLM_PREFILL_SPANS, stream);
}

static inline SparkStatus glm_wave_gather_prep(GlmState *s, GlmFrame *f, SparkGpuStream stream)
{
    const GlmWave *w = &f->wave;
    if (GLM_K1(Glm52Skl2_glm52_gather_plan_32, 1u, stream, f->slots, f->positions, w->rows,
            s->base.slots, s->plan, s->base.kv_error) != SPARK_GPU_SUCCESS ||
        SparkGpuMemsetAsync(s->digest, 0, GLM_DIGESTS * sizeof(uint64_t), stream) != SPARK_GPU_SUCCESS ||
        LmKvShardRemapLaunchC(s->shard, w->latent, s->plan + 3u * s->base.slots,
            s->max_positions, s->latent_remap, stream) != SPARK_GPU_SUCCESS ||
        LmKvRowsRemapLaunchC(f->positions, w->rows, (uint32_t)s->tail_slot, s->max_positions,
            s->latent_remap, s->base.kv_error, stream) != SPARK_GPU_SUCCESS)
        return CudaStageCheckLaunch(s->cfg->tag, LM_LAUNCH_ERR_LAUNCH, "gather plan", 0u, 0u);
    if (glm_wave_btable(s, f, stream) != SPARK_GPU_SUCCESS)
        return CudaStageCheckLaunch(s->cfg->tag, LM_LAUNCH_ERR_LAUNCH, "prefill block table", 0u, 0u);
    if (w->select_rows > w->rows) {
        if (GLM_K1(Glm52Skl2_glm52_pad_rows_256, 1u, stream, f->positions, f->slots,
            s->padded_positions, s->padded_slots, w->rows, w->select_rows) != SPARK_GPU_SUCCESS)
            return CudaStageCheckLaunch(s->cfg->tag, LM_LAUNCH_ERR_LAUNCH, "wave metadata", 0u, 0u);
        f->positions = s->padded_positions;
        f->slots = s->padded_slots;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_step_wave(void *m, void *fv, void *sv, uint32_t *more)
{
    GlmState *s = (GlmState *)m;
    GlmFrame *f = (GlmFrame *)fv;
    const GlmConfig *c = s->cfg;
    SparkGpuStream stream = (SparkGpuStream)sv;
    GlmWave *w = &f->wave;
    f->first += w->rows;
    *more = (uint32_t)(f->first < f->step->rows);
    if (!*more)
        return SPARK_STATUS_OK;
    glm_plan_wave(s, f);
    if (!w->rows)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    f->hidden = w->ordered ? s->hidden : f->step->hidden_bf16 + (uint64_t)w->first * c->hidden;
    f->positions = w->ordered ? s->positions + w->first : f->step->positions + w->first;
    f->slots = w->ordered ? s->wave_slots + w->first : f->step->sequence_of_row + w->first;
    if (w->ordered && GLM_K2(NormSkl2_lm_gather_rows_pdl_bf16x8, 1u, w->rows, stream,
        f->step->hidden_bf16, s->order + w->first, f->hidden, w->rows, c->hidden) != SPARK_GPU_SUCCESS)
        return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "gather rows", 0u, 0u);
    if (SparkGpuMemsetAsync(s->residual, 0, (size_t)w->rows * c->hidden * sizeof(uint16_t), stream) !=
        SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (GLM_K1(Glm52Skl2_glm52_wave_context_32, 1u, stream, f->slots, f->positions, s->context_lengths, w->rows) !=
        SPARK_GPU_SUCCESS)
        return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "wave metadata", 0u, 0u);
    if (w->gather != 0u) {
        SparkStatus gs = glm_wave_gather_prep(s, f, stream);
        if (gs != SPARK_STATUS_OK)
            return gs;
    } else if (w->ordered && glm_wave_btable(s, f, stream) != SPARK_GPU_SUCCESS) {
        return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "prefill block table", 0u, 0u);
    }
    return SparkGpuPeekAtLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK
        : CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "wave metadata", 0u, 0u);
}

static inline SparkStatus glm_step_layer_tap(GlmState *s, const GlmFrame *f, uint32_t layer, uint32_t sharded)
{
    const GlmConfig *c = s->cfg;
    const GlmWave *w = &f->wave;
    uint64_t eo = (uint64_t)s->tap_output[layer] * c->hidden;
    uint32_t gx = (c->hidden + GLM_THREADS - 1u) / GLM_THREADS;
    if (sharded) {
        GlmRowShare row = GlmRowShareOf(w->rows, s->base.tp_degree, s->base.tp_rank);
        SparkStatus st = CudaStageRound(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
            row.share, 0u, s->residual + (uint64_t)s->base.tp_rank * row.share * c->hidden, s->hidden);
        if (st != SPARK_STATUS_OK || !s->tap_slab)
            return st;
        return GLM_K2(Glm52Skl2_glm52_tap_scatter_256, gx, w->rows, f->stream, s->hidden, 0, s->order + w->first,
            s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride + eo,
            w->rows, c->hidden, s->tap_stride) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    }
    if (!s->tap_slab)
        return SPARK_STATUS_OK;
    uint16_t *dst = s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride + eo;
    SparkGpuError e = w->ordered
        ? GLM_K2(Glm52Skl2_glm52_tap_scatter_add_256, gx, w->rows, f->stream, s->residual, f->hidden,
            s->order + w->first, dst, w->rows, c->hidden, s->tap_stride)
        : GLM_K2(NormSkl2_lm_add_rows_strided_pdl_bf16x8, gx, w->rows, f->stream, s->residual, f->hidden,
            dst + (uint64_t)w->first * s->tap_stride, w->rows, c->hidden, s->tap_stride);
    return e == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static inline SparkStatus glm_gather_select_merge(GlmState *s, const GlmFrame *f, uint32_t layer)
{
    const GlmConfig *c = s->cfg;
    const GlmWave *w = &f->wave;
    if (w->context > s->max_positions)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    uint64_t rc = (uint64_t)w->select_slice * w->select_keep;
    uint32_t cr = glm_chunk_rows(f->b.selection_floats, w->select_slice, w->context);
    SparkStatus st = CudaStageRoundNoWire(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
        2u * w->select_slice, 2u * w->select_keep, s->select_candidates, s->select_received);
    if (st != SPARK_STATUS_OK)
        return st;
    for (uint32_t first = 0u; first < w->select_slice; first += cr) {
        uint32_t cnt = w->select_slice - first < cr ? w->select_slice - first : cr;
        if (LmIndexShardCandidateScatterLaunchC(s->select_received + (uint64_t)first * w->select_keep,
                rc, s->base.tp_degree, w->select_keep, cnt, w->context, s->selection_scores, f->stream) !=
                SPARK_GPU_SUCCESS ||
            LmTopkExactLaunchC(s->selection_scores, cnt, w->context, c->selected, LM_TOPK_EXACT_CHUNK,
                LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions, s->topk_entries,
                s->select_merged + (uint64_t)first * c->selected, f->stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS)
            return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "kv select merge", layer, 0u);
    }
    return CudaStageRoundNoWire(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        w->select_slice, 2u * c->selected, s->select_merged, s->selected);
}

static inline SparkStatus glm_layer_gather_attn(GlmState *s, GlmFrame *f, uint32_t layer, uint32_t ik_done)
{
    const GlmConfig *c = s->cfg;
    const GlmWave *w = &f->wave;
    CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
    int32_t code = glm_gather_pre(&f->b, w->context, layer, ik_done);
    CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
    SparkStatus st = CudaStageCheckLaunch(c->tag, code, "gather pre", layer, 0u);
    if (st == SPARK_STATUS_OK && glm_shard_indexing(c, layer, w->context) != 0u)
        st = glm_gather_select_merge(s, f, layer);
    for (uint32_t ch = 0u; st == SPARK_STATUS_OK && ch < w->latent.chunks; ++ch)
        st = CudaStageRoundNoWire(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
            w->latent.chunk_units, 0u, s->latent_pack + (uint64_t)ch * w->latent.chunk_bytes,
            s->latent_pool + (uint64_t)ch * s->base.tp_degree * w->latent.chunk_bytes);
    return st != SPARK_STATUS_OK ? st
        : CudaStageCheckLaunch(c->tag, glm_gather_post(&f->b, w->context), "gather post", layer, 0u);
}

static inline SparkStatus glm_layer_scatter_attn(
    GlmState *s,
    GlmFrame *f,
    uint32_t layer,
    uint32_t ov,
    uint32_t ik_done)
{
    const GlmConfig *c = s->cfg;
    const GlmWave *w = &f->wave;
    const GlmBuffers *b = &f->b;
    if (ov == 0u)
        CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
    SparkStatus st = CudaStageCheckLaunch(c->tag, glm_scatter_pre(b, w->context, layer, ik_done),
        "scatter pre", layer, 0u);
    if (st == SPARK_STATUS_OK) {
        uint32_t units = glm_shard_indexing(c, layer, w->context) != 0u ? w->indexing_units : w->query_units;
        st = CudaStageRoundNoWire(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
            units, 0u, s->shard_send, s->shard_received);
    }
    if (st != SPARK_STATUS_OK)
        return st;
    int32_t code = glm_scatter_mid(b, w->context, layer);
    CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
    st = CudaStageCheckLaunch(c->tag, code, "scatter mid", layer, 0u);
    if (st == SPARK_STATUS_OK)
        st = CudaStageRoundNoWire(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
            w->partial_units, 0u, s->shard_partials, s->shard_partials_received);
    if (st != SPARK_STATUS_OK)
        return st;
    SparkGpuError me = LmLatentShardMergeLaunchC(c->latent, b->shard_partials_received, b->shard_partial_stride,
        b->kv_shard.degree, b->attn_heads, b->attention_latent_bf16, w->rows, f->stream, 0);
    return CudaStageCheckLaunch(c->tag, me == SPARK_GPU_SUCCESS ? glm_attn_output(b) : LM_LAUNCH_ERR_LAUNCH,
        "scatter post", layer, 0u);
}

static inline void glm_bind_experts(const GlmState *s, GlmBuffers *b, uint32_t layer, const void *w1, const void *w2)
{
    uint32_t sc = glm_expert_scaled(s->cfg);
    b->expert_w1_weight = w1;
    b->expert_w1_scale = sc ? (const uint8_t *)w1 - s->w1_offset[layer] + s->layers[layer].up_gate_scale : 0;
    b->expert_w2_weight = w2;
    b->expert_w2_scale = sc ? (const uint8_t *)w2 - s->w2_offset[layer] + s->layers[layer].down_scale : 0;
}

static inline SparkStatus glm_layer_mlp(GlmState *s, GlmFrame *f, uint32_t layer)
{
    const GlmConfig *c = s->cfg;
    GlmBuffers *b = &f->b;
    if (layer < c->first_routed)
        return CudaStageCheckLaunch(c->tag, glm_dense_mlp(b), "mlp", layer, 0u);
    const SparkStageRunnerServices *sv = s->base.services;
    uint32_t packed = b->rows * c->top_k;
    const void *w1 = 0;
    const void *w2 = 0;
    uint32_t ahead = 0u;
    bool try_ah = b->rows == 1u && c->expert_groups <= 1u && sv->expert_weights_ahead != 0;
    if (try_ah && sv->expert_weights_ahead(sv->context, layer, packed, &w1, &w2) == SPARK_STATUS_OK && w1 && w2) {
        ahead = 1u;
        glm_bind_experts(s, b, layer, w1, w2);
    }
    uint32_t skip = (uint32_t)(ahead && glm_moe_fused_ready(b) != 0u);
    SparkStatus st = CudaStageCheckLaunch(c->tag, glm_moe_route(b, packed, skip), "moe route", layer, 0u);
    if (st != SPARK_STATUS_OK)
        return st;
    if (ahead == 0u) {
        st = sv->expert_weights(sv->context, layer, s->group_offset, packed, &w1, &w2);
        if (st != SPARK_STATUS_OK || !w1 || !w2)
            return st != SPARK_STATUS_OK ? st : SPARK_STATUS_INTERNAL_ERROR;
        glm_bind_experts(s, b, layer, w1, w2);
    }
    return CudaStageCheckLaunch(c->tag, glm_moe_experts(b, packed), "mlp", layer, 0u);
}

static inline SparkStatus glm_proj_allgather(GlmState *s, GlmFrame *f, uint32_t layer, uint32_t ov, uint32_t *ik_done)
{
    uint32_t pw = glm_proj_width(s->cfg, s->base.tp_degree);
    const SparkStageRunnerServices *sv = s->base.services;
    if (ov == 0u)
        return CudaStageRoundNoWire(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
            f->wave.rows, pw, s->projection_local, s->projection_gather);
    CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
    SparkStatus st = sv->round(sv->context, (void *)f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        SPARK_STAGE_RUNNER_ROUND_BEGIN | SPARK_STAGE_RUNNER_ROUND_NO_WIRE,
        f->wave.rows, pw, s->projection_local, s->projection_gather);
    if (st != SPARK_STATUS_OK)
        return st;
    int32_t code = glm_indexer_keys(&f->b, 0u);
    if (code == LM_LAUNCH_OK)
        *ik_done = 2u;
    SparkStatus fin = sv->round(sv->context, (void *)f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
        SPARK_STAGE_RUNNER_ROUND_FINISH | SPARK_STAGE_RUNNER_ROUND_NO_WIRE,
        f->wave.rows, pw, s->projection_local, s->projection_gather);
    st = CudaStageCheckLaunch(s->cfg->tag, code, "indexer keys", layer, 0u);
    return st != SPARK_STATUS_OK ? st : fin;
}

static inline SparkStatus glm_reduce_or_shard(GlmState *s, const GlmFrame *f, uint32_t sharded, GlmShardNorm n, void *p)
{
    if (sharded)
        return glm_row_shard(s, f, n);
    return CudaStageRoundNoWire(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
        f->wave.rows, 0u, p, p);
}

static inline SparkStatus glm_step_layer_tail(GlmState *s, GlmFrame *f, uint32_t layer, uint32_t sharded)
{
    uint32_t last = (uint32_t)(layer + 1u == s->cfg->layers);
    bool tapped = s->taps != 0u && s->tap_output[layer] >= 0;
    const GlmLayer *nx = last ? 0 : &s->layers[layer + 1u];
    GlmShardNorm n2 = {f->hidden, last ? s->final_norm : nx->attn_norm,
        last ? 0 : nx->attn_gate_down, last ? 0 : nx->attn_gate_up, layer, (uint32_t)(!last || tapped)};
    SparkStatus st = glm_reduce_or_shard(s, f, sharded, n2, f->hidden);
    if (st == SPARK_STATUS_OK && tapped)
        st = glm_step_layer_tap(s, f, layer, sharded);
    if (st == SPARK_STATUS_OK)
        CudaStageLayerDone(&s->base, layer);
    return st;
}

static inline SparkStatus glm_step_layer(void *m, void *fv, uint32_t layer, void *queue)
{
    GlmState *s = (GlmState *)m;
    GlmFrame *f = (GlmFrame *)fv;
    const GlmConfig *c = s->cfg;
    const GlmWave *w = &f->wave;
    uint32_t sharded = glm_row_sharded(w);
    uint32_t ik_done = 0u;
    (void)queue;
    glm_bind_layer(s, f, layer);
    f->b.prenormed = (uint32_t)(sharded && layer != 0u);
    uint32_t fi = c->full_indexer(layer);
    uint32_t ov = (uint32_t)(fi != 0u && w->gather == 0u && s->base.tp_degree > 1u);
    SparkStatus st = CudaStageCheckLaunch(c->tag, glm_attn_proj(&f->b, &ik_done, ov != 0u ? 0u : fi),
        "attention projection", layer, 0u);
    if (st == SPARK_STATUS_OK)
        st = glm_proj_allgather(s, f, layer, ov, &ik_done);
    if (st == SPARK_STATUS_OK)
        st = w->gather != 0u ? glm_layer_gather_attn(s, f, layer, ik_done)
            : glm_layer_scatter_attn(s, f, layer, ov, ik_done);
    if (st == SPARK_STATUS_OK) {
        GlmShardNorm n1 = {s->attention_out, s->layers[layer].post_norm,
            s->layers[layer].post_gate_down, s->layers[layer].post_gate_up, layer, 1u};
        st = glm_reduce_or_shard(s, f, sharded, n1, s->attention_out);
    }
    if (st == SPARK_STATUS_OK) {
        f->b.prenormed = sharded;
        st = glm_layer_mlp(s, f, layer);
    }
    return st != SPARK_STATUS_OK ? st : glm_step_layer_tail(s, f, layer, sharded);
}

static inline SparkStatus glm_step_wave_end(void *m, void *fv, void *sv)
{
    GlmState *s = (GlmState *)m;
    GlmFrame *f = (GlmFrame *)fv;
    const GlmConfig *c = s->cfg;
    const GlmWave *w = &f->wave;
    SparkGpuStream stream = (SparkGpuStream)sv;
    if (w->gather != 0u) {
        if (GLM_K1(Glm52Skl2_glm52_row_digest_finish_32, 1u, stream, s->digest, GLM_DIGESTS,
            s->digest + GLM_DIGESTS) != SPARK_GPU_SUCCESS)
            return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "kv digest", c->layers, 0u);
        SparkStatus st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64,
            2u * GLM_DIGESTS, 0u, s->digest + GLM_DIGESTS, s->digest + GLM_DIGESTS);
        if (st != SPARK_STATUS_OK)
            return st;
        if (GLM_K1(Glm52Skl2_glm52_row_digest_check_32, 1u, stream, s->digest + GLM_DIGESTS,
            GLM_DIGESTS, s->base.kv_error) != SPARK_GPU_SUCCESS)
            return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "kv digest check", c->layers, 0u);
    }
    GlmBuffers nb = f->b;
    nb.rows = w->rows;
    nb.stream = stream;
    if (glm_row_sharded(w) == 0u &&
        glm_res_norm(&nb, f->hidden, s->final_norm, 0, w->ordered ? s->normed : f->hidden) != SPARK_GPU_SUCCESS)
        return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "final norm", c->layers, 0u);
    if (w->ordered &&
        GLM_K2(NormSkl2_lm_scatter_rows_pdl_bf16x8, 1u, w->rows, stream, s->normed,
            s->order + w->first, f->step->hidden_bf16, w->rows, c->hidden) != SPARK_GPU_SUCCESS)
        return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "scatter rows", c->layers, 0u);
    if (SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS)
        return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "final norm", c->layers, 0u);
    s->waves++;
    s->gather_waves += w->gather;
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_step_end(void *m, void *fv, SparkStatus st, void *sv)
{
    GlmState *s = (GlmState *)m;
    GlmFrame *f = (GlmFrame *)fv;
    (void)sv;
    if (st != SPARK_STATUS_OK)
        return st;
    s->steps++;
    if (f->ordered && SparkGpuStreamSynchronize(f->stream) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_step(void *m, const SparkStageRunnerStep *step, SparkDeviceQueue *sv)
{
    GlmState *s = (GlmState *)m;
    GlmFrame frame;
    uint32_t more = 0u;
    SparkStatus st = glm_step_begin(m, step, &frame, sv);
    if (st != SPARK_STATUS_OK)
        return st;
    for (st = glm_step_wave(m, &frame, sv, &more); st == SPARK_STATUS_OK && more != 0u;
        st = glm_step_wave(m, &frame, sv, &more)) {
        for (uint32_t l = 0u; l < s->cfg->layers && st == SPARK_STATUS_OK; ++l)
            st = glm_step_layer(m, &frame, l, sv);
        if (st == SPARK_STATUS_OK)
            st = glm_step_wave_end(m, &frame, sv);
    }
    return glm_step_end(m, &frame, st, sv);
}

static inline SparkStatus glm_keep_rows(
    void *m,
    const SparkStageRunnerStep *step,
    const uint32_t *kept,
    SparkDeviceQueue *sv)
{
    GlmState *s = (GlmState *)m;
    const GlmConfig *c = s->cfg;
    SparkGpuStream stream = (SparkGpuStream)sv;
    SparkStatus st = CudaStageKeepRowsCheck(&s->base, step, kept);
    if (st != SPARK_STATUS_OK || !step->tree)
        return st;
    for (uint32_t l = 0u; l < c->layers; ++l) {
        LmKvShardView v = {glm_view_of(s, s->kv_pool + (uint64_t)l * s->kv_layer_stride), s->shard};
        if (LmKvShardPathMoveLaunchC(v, step->sequence_of_row, step->sequence_row_indices, kept, step->slots,
            step->rows, glm_slot(c), GLM_PAGE_SLOTS, glm_kv_page_bytes(c), glm_slot_bytes(c), stream) !=
            SPARK_GPU_SUCCESS)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        if (s->layers[l].index_ordinal != UINT32_MAX) {
            v.pages = glm_view_of(s, s->index_pool + (uint64_t)s->layers[l].index_ordinal * s->index_layer_stride);
            if (LmKvShardPathMoveLaunchC(v, step->sequence_of_row, step->sequence_row_indices, kept, step->slots,
                step->rows, c->index_dim, GLM_PAGE_SLOTS, glm_index_page_bytes(c), glm_index_slot_bytes(c), stream) !=
                SPARK_GPU_SUCCESS)
                SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
    }
    if (SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_tap_plan(void *m, const SparkStageRunnerTapPlan *p)
{
    GlmState *s = (GlmState *)m;
    if (!s)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return CudaStageTapPlanApplyC(s->cfg->tag, "a layer output is its residual after the feed-forward add",
        p, s->tap_output, s->cfg->layers, &s->tap_slab, &s->tap_stride, &s->taps);
}

static inline void glm_report(void *m, uint32_t rank)
{
    const GlmState *s = (const GlmState *)m;
    const CudaStageReportField f[4] = {
        {"steps", s->steps}, {"waves", s->waves},
        {"gather_waves", s->gather_waves}, {"arena_bytes", s->base.arena_bytes}
    };
    CudaStageReport(s->cfg->report_tag, rank, f, 4u);
}

#define GlmOpenWith glm_open_with
#define GlmManifestCheck glm_manifest_check
#define GlmBind glm_bind
#define GlmStep glm_step
#define GlmAttachKv glm_attach_kv
#define GlmReport glm_report
#define GlmStepBegin glm_step_begin
#define GlmStepLayer glm_step_layer
#define GlmStepEnd glm_step_end
#define GlmGraphKey glm_graph_key
#define GlmKeepRows glm_keep_rows
#define GlmTapPlan glm_tap_plan
#define GlmStepWave glm_step_wave
#define GlmStepWaveEnd glm_step_wave_end

static inline void GlmFillInterface(
    SparkStageRunnerModelInterface *iface,
    const GlmConfig *c,
    SparkStatus (*open_fn)(const SparkStageRunnerModelOpen *, void **, SparkStageRunnerModelGeometry *))
{
    *iface = (SparkStageRunnerModelInterface)SPARK_GPU_STAGE_INTERFACE_BASE(c->tag, c->weightd_model, c->revision,
        open_fn, GlmManifestCheck, GlmBind, GlmStep, GlmAttachKv, GlmReport, SparkGpuStageCheckErrors,
        GlmStepBegin, GlmStepLayer, GlmStepEnd, GlmFrame,
        .graph_key = GlmGraphKey, .keep_rows = GlmKeepRows, .tap_plan = GlmTapPlan,
        .wave = GlmStepWave, .wave_end = GlmStepWaveEnd);
}
