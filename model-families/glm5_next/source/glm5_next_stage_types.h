#pragma once

#include <assert.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "inference/kernels/attn.h"
#include "inference/kernels/attn_prefill.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/dense_rows.h"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/hc.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/linear_attn.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/route.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/topk.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/weight_codec.h"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/family/stagepack/spark_stagepack_manifest.h"
#include "sparkpipe/spark_expert_planes.h"
#include "sparkpipe/spark_glm5_next_index_cp.h"
#include "sparkpipe/spark_glm5_next_kv_shard.h"
#include "sparkpipe/spark_glm5_next_family.h"
#include "sparkpipe/spark_glm5_next_model.h"
#include "sparkpipe/spark_glm5_next_stagepack.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_glm5next_embedded.h"

#define G5N_STATIC_ASSERT static_assert
#define G5N_HIDDEN SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION
#define G5N_LAYERS SPARK_GLM5_NEXT_MODEL_LAYER_COUNT
#define G5N_VOCAB SPARK_GLM5_NEXT_MODEL_OUTPUT_VOCAB_COUNT
#define G5N_EPS SPARK_GLM5_NEXT_MODEL_RMS_NORM_EPSILON
#define G5N_SWIGLU_LIMIT SPARK_GLM5_NEXT_MODEL_SWIGLU_LIMIT
#define G5N_FIRST_ROUTED SPARK_GLM5_NEXT_MODEL_FIRST_ROUTED_LAYER
#define G5N_HEADS SPARK_GLM5_NEXT_MODEL_MLA_HEAD_COUNT
#define G5N_LATENT SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION
#define G5N_NOPE SPARK_GLM5_NEXT_MODEL_MLA_QK_NOPE_HEAD_DIMENSION
#define G5N_VALUE SPARK_GLM5_NEXT_MODEL_MLA_VALUE_HEAD_DIMENSION
#define G5N_QA SPARK_GLM5_NEXT_MODEL_MLA_QUERY_A_DIMENSION
#define G5N_QK_SCALE SPARK_GLM5_NEXT_MODEL_MLA_QK_SCALE
#define G5N_SELECTED SPARK_GLM5_NEXT_MODEL_INDEX_TOP_K
#define G5N_INDEX_HEADS SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_COUNT
#define G5N_INDEX_DIM SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_DIMENSION
#define G5N_INDEX_QUERY SPARK_GLM5_NEXT_MODEL_INDEX_QUERY_DIMENSION
#define G5N_INDEX_PACKED SPARK_GLM5_NEXT_MODEL_INDEX_PACKED_TOKEN_DIMENSION
#define G5N_INDEX_WIDTH SPARK_GLM5_NEXT_MODEL_INDEX_OUTPUT_WIDTH
#define G5N_KPOOL SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL
#define G5N_KDA_HEADS SPARK_GLM5_NEXT_MODEL_KDA_HEAD_COUNT
#define G5N_KDA_KEY SPARK_GLM5_NEXT_MODEL_KDA_HEAD_KEY_DIMENSION
#define G5N_KDA_VALUE SPARK_GLM5_NEXT_MODEL_KDA_HEAD_VALUE_DIMENSION
#define G5N_KDA_CONV SPARK_GLM5_NEXT_MODEL_KDA_CONV_KERNEL
#define G5N_KDA_LOW_RANK SPARK_GLM5_NEXT_MODEL_KDA_LOW_RANK_GATE_BOTTLENECK
#define G5N_KDA_GATE_LOWER SPARK_GLM5_NEXT_MODEL_KDA_GATE_LOWER_BOUND
#define G5N_HC SPARK_GLM5_NEXT_MODEL_HC_MULT
#define G5N_HC_MIX SPARK_GLM5_NEXT_MODEL_HC_MIX_DIMENSION
#define G5N_HC_FLAT (G5N_HC * G5N_HIDDEN)
#define G5N_EXPERTS SPARK_GLM5_NEXT_MODEL_MOE_EXPERT_COUNT
#define G5N_TOP_K SPARK_GLM5_NEXT_MODEL_MOE_TOP_K
#define G5N_EXPERT_INTER SPARK_GLM5_NEXT_MODEL_MOE_INTERMEDIATE_DIMENSION
#define G5N_DENSE_INTER SPARK_GLM5_NEXT_MODEL_DENSE_INTERMEDIATE_DIMENSION
#define G5N_ROUTED_SCALE SPARK_GLM5_NEXT_MODEL_MOE_ROUTED_SCALING_FACTOR
#define G5N_PAGE_SLOTS SPARK_GLM5_NEXT_MODEL_KV_PAGE_SLOTS
#define G5N_DSA_LAYERS SPARK_GLM5_NEXT_MODEL_DSA_LAYER_COUNT
#define G5N_KDA_LAYERS SPARK_GLM5_NEXT_MODEL_KDA_LAYER_COUNT
#define G5N_KV_SLOT_BYTES SPARK_GLM5_NEXT_MODEL_KV_SLOT_BYTES
#define G5N_KV_PAGE_BYTES (G5N_KV_SLOT_BYTES * G5N_PAGE_SLOTS)
#define G5N_INDEX_KV_SLOT_BYTES (G5N_INDEX_PACKED * 2u)
#define G5N_INDEX_KV_PAGE_BYTES (G5N_INDEX_KV_SLOT_BYTES * G5N_PAGE_SLOTS)
#define G5N_THREADS 256u
#define G5N_TILE_N 128u
#define G5N_STREAM_EXPERT_ROWS 256u
#define G5N_STREAM_EXPERT_W2_ROWS 128u
#define G5N_POOL_BLOCK_POOLS 32u
#define G5N_POOL_BLOCK_ROWS 16u
#define G5N_POOL_ROWS_MIN 64u
#define G5N_KDA_WY_C 32u
#define G5N_NO_ORDINAL 0xffffffffu
#define G5N_BOUND_PTRS 48u
#define G5N_SCRATCH_PTRS 52u
#define G5N_ALL_GPU_PTRS 58u
#define G5N_LANE_ROWS 1024u

#define GN_K1 SPW_K1
#define GN_K2 SPW_K2
#define GN_KN SPW_KN
#define gn_index_keep() (G5N_SELECTED / G5N_KPOOL)
#define gn_index_candidates(rows, ls) ((uint32_t)((rows) >= G5N_POOL_ROWS_MIN && (ls) > 2u * gn_index_keep()))
#define gn_local_stride(s, ctx) SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(ctx), (s)->base.tp_degree)

static_assert(SPARK_GLM5_NEXT_MODEL_MLA_QK_ROPE_HEAD_DIMENSION == 0u, "latent slot carries no rope");
static_assert(G5N_HC == 4u && G5N_HC_MIX == 24u, "HC site is 4 streams");
static_assert(G5N_THREADS == 256u, "HC site runs stage block size");
static_assert(G5N_HIDDEN % 64u == 0u && G5N_QA % 64u == 0u, "BF16 K tiles");
static_assert(G5N_KDA_KEY == G5N_KDA_VALUE, "KDA q k v width");
static_assert(sizeof(LmKvShardView) == 56u, "LmKvShardView matches skl2 blob[56, 8]");
static_assert((G5N_STREAM_EXPERT_ROWS - 1u) * G5N_TOP_K <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * G5N_EXPERTS,
    "grouped skinny bound");
static_assert(G5N_HIDDEN % LM_MOE_FINALIZE_ADD_ELEMENTS == 0u, "finalize alignment");

typedef struct Glm5NextConfig {
    uint32_t tp_degree, expert_codec, verify_rows;
    const char *tag, *weightd_model, *weightd_revision, *report_tag;
} Glm5NextConfig;

typedef struct Glm5NextMultipartDesc {
    const void *w[5];
    void *d[5];
    uint32_t n[5], tile_end[4], pad;
} Glm5NextMultipartDesc;
static_assert(sizeof(Glm5NextMultipartDesc) == 120u, "Glm5NextMultipartDesc matches skl2 blob[120, 8]");

typedef struct Glm5NextLayerWeights {
    const void *attn_norm, *q_a, *q_a_norm, *q_b, *kv_a, *kv_a_norm, *kv_b_key, *kv_b_value, *attn_output;
    const void *post_attn_norm, *index_q, *index_k, *index_head, *index_norm_weight, *index_norm_bias;
    const void *dense_gate_up, *dense_down, *router, *router_correction, *shared_gate_up, *shared_down;
    const void *kda_qkv_beta, *kda_decay_gate_down, *kda_decay_up, *kda_gate_up;
    const void *kda_q_conv, *kda_k_conv, *kda_v_conv, *kda_decay_bias, *kda_head_log_scale;
    const void *kda_out_norm, *kda_out, *hc_attn_fn, *hc_attn_base, *hc_attn_scale;
    const void *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale, *index_compress_ape, *index_compress_gate;
    uint64_t expert_w1_offset, expert_w1_scale_offset, expert_w2_offset, expert_w2_scale_offset, seen;
    uint32_t kda_ordinal, dsa_ordinal;
} Glm5NextLayerWeights;
static_assert(
    offsetof(Glm5NextLayerWeights, index_compress_gate) - offsetof(Glm5NextLayerWeights, attn_norm) ==
    39u * sizeof(const void *), "Glm5NextLayerWeights tensor table layout");

typedef struct Glm5NextLayerBuffers {
    const Glm5NextLayerWeights *w;
    SparkGpuStream stream;
    uint32_t rows, seqs, commit, sms;
    uint32_t layer_index, tp_rank, attn_heads, q_b_rows, attn_output_columns, dense_gate_up_rows, dense_intermediate;
    uint32_t expert_w1_rows, expert_intermediate, shared_gate_up_rows, shared_intermediate, kda_heads;
    uint32_t row_invariant, prenormed, kda_state_slot_bytes;
    const void *kv_b_key, *kv_b_value, *expert_w1_weight, *expert_w1_scale, *expert_w2_weight, *expert_w2_scale;
    uint16_t *hidden_bf16, *hc_snapshot_bf16, *normed_bf16, *hc_collapsed_bf16;
    float *hc_mixes_f32, *hc_pre_f32, *hc_post_f32, *hc_comb_f32;
    uint16_t *q_compressed_bf16, *q_bf16, *query_latent_bf16, *index_query_bf16, *index_key_bf16;
    uint16_t *index_head_weight_bf16, *index_gate_bf16, *index_packed_bf16;
    uint32_t *selected_pools, *selected_positions;
    float *selection_scores, *index_local_scores;
    uint16_t *fused_qkvb_bf16, *fused_decay_gate_bf16, *kda_decay_latent_bf16, *kda_gate_latent_bf16;
    uint16_t *kda_beta_logit, *kda_gate_bf16, *kda_decay_logit_bf16;
    float *kda_retention, *kda_write_gate;
    uint16_t *kv_slot_bf16, *attention_latent_bf16, *attention_value_bf16, *attention_out_bf16;
    uint16_t *gate_up_bf16, *intermediate_bf16, *expert_out_bf16, *shared_out_bf16;
    float *router_logits;
    uint32_t *route_expert;
    float *route_weight;
    uint32_t *route_source_token, *route_packed_row, *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2;
    uint16_t *shard_query_gathered_bf16;
    float *shard_partials_f32, *shard_partials_received_f32;
    uint32_t *route_fault;
    float *kda_snapshots;
    uint8_t *kda_state_pool;
    uint16_t *kda_q_window, *kda_k_window, *kda_v_window, *kda_q_input, *kda_k_input, *kda_v_input;
    const uint32_t *kda_state_index, *sequence_row_begin, *sequence_row_indices;
    LmKvShardView cache, index_cache;
    uint64_t shard_query_stride, shard_partial_stride;
    const uint32_t *sequence_of_row, *context_length, *positions, *slots, *fork_positions, *slot_offsets;
    const uint32_t *parent_rows, *state_loads, *state_saves;
    uint32_t index_owner_rank, index_owner_degree, single_sequence, prefill_unified, prefill_wave;
    const float *index_gathered_scores;
} Glm5NextLayerBuffers;

typedef struct Glm5NextModelState {
    CudaStageState base;
    SparkGpuStageSpec spec;
    const Glm5NextConfig *cfg;
    uint32_t context_capacity, collective_capacity, entry_count, verify_rows;
    uint64_t file_bytes, global_seen, final_norm_offset, kda_state_slot_bytes, kda_window_slot_bytes;
    uint64_t steps, prefill_rows, tap_stride;
    Glm5NextPackEntry *entries;
    Glm5NextLayerWeights layers[G5N_LAYERS];
    const void *final_norm;
    uint64_t expert_w1_offset[G5N_LAYERS], expert_w2_offset[G5N_LAYERS];
    LmKvShardView latent_views[G5N_DSA_LAYERS], index_views[G5N_DSA_LAYERS];
    uint16_t *streams, *snapshot, *normed, *collapsed;
    float *hc_mixes, *hc_pre, *hc_post, *hc_comb;
    uint16_t *q_compressed, *q, *query_latent, *index_query, *index_key, *index_head_weight, *index_gate, *index_packed;
    uint32_t *selected_pools, *selected_positions;
    float *selection_scores, *index_local_scores;
    uint16_t *fused_qkvb, *fused_decay_gate, *kda_decay_latent, *kda_gate_latent;
    uint16_t *kda_beta_logit, *kda_gate, *kda_decay_logit;
    float *kda_retention, *kda_write_gate;
    uint16_t *kv_slot, *attention_latent, *attention_value, *attention_out;
    uint16_t *gate_up, *intermediate, *expert_out, *shared_out;
    float *router_logits;
    uint32_t *route_expert;
    float *route_weight;
    uint32_t *route_source_token, *route_packed_row, *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2;
    uint16_t *shard_query_gathered;
    float *shard_partials, *shard_partials_received;
    uint16_t *streams_mean;
    uint32_t *gather_seq, *gather_offset, *gather_prior_ctx;
    uint8_t *kda_state, *kda_windows;
    uint16_t *replay_inputs;
    float *replay_retention, *replay_write_gate, *kda_snapshots;
    uint16_t *tap_slab;
    struct Glm5NextModelState *lane_scratch;
    int16_t tap_output[G5N_LAYERS];
} Glm5NextModelState;
static_assert(
    offsetof(Glm5NextLayerBuffers, shard_partials_received_f32) - offsetof(Glm5NextLayerBuffers, hidden_bf16) ==
    (G5N_BOUND_PTRS - 1u) * sizeof(void *), "Glm5NextLayerBuffers bound slice layout");
static_assert(
    offsetof(Glm5NextModelState, shard_partials_received) - offsetof(Glm5NextModelState, streams) ==
    (G5N_BOUND_PTRS - 1u) * sizeof(void *), "Glm5NextModelState bound slice layout");
static_assert(
    offsetof(Glm5NextModelState, gather_prior_ctx) - offsetof(Glm5NextModelState, streams) ==
    (G5N_SCRATCH_PTRS - 1u) * sizeof(void *), "Glm5NextModelState scratch layout");
static_assert(
    offsetof(Glm5NextModelState, kda_snapshots) - offsetof(Glm5NextModelState, streams) ==
    (G5N_ALL_GPU_PTRS - 1u) * sizeof(void *), "Glm5NextModelState all gpu ptr layout");

typedef struct Glm5NextFrame {
    const SparkStageRunnerStep *step;
    SparkGpuStream stream;
    uint32_t context, post_pending, stream_bank;
    Glm5NextLayerBuffers b;
} Glm5NextFrame;

typedef struct GnExactReq {
    const uint16_t *act;
    const void *w;
    uint16_t *ob;
    float *of;
    uint32_t rows, k, n, allow_split;
    SparkGpuStream stream;
} GnExactReq;

static inline uint64_t gn_u64_max(uint64_t a, uint64_t b)
{
    return a > b ? a : b;
}

static inline int32_t gn_launched(void)
{
    if (SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline LmSkinnyDenseTarget gn_skinny_target(const void *w, uint16_t *out, uint32_t dim)
{
    return (LmSkinnyDenseTarget){
        .weight = w, .output_bf16 = out, .output_dimension = dim, .output_row_stride = dim,
        .scale = LmScaleTensorNone()
    };
}

static inline int32_t gn_exact_linear(GnExactReq r)
{
    uint32_t ch = r.k >> 3u, f32 = (uint32_t)(r.of != 0), gx = (r.n + 3u) / 4u;
    SparkGpuError e;
    LmWeightPrefetchNote(r.stream, r.w, (uint64_t)r.n * r.k * 2u);
    if (r.allow_split != 0u && r.n <= LM_SKINNY_SPLIT_MAX_OUTPUTS && ch >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES)
        e = GN_K2(Glm5NextSkl2_g5n_exact_split_linear_256, gx, (r.rows + 7u) / 8u, r.stream,
            r.w, r.act, r.ob, r.of, r.rows, r.k, r.n, f32);
    else if (ch >= 16u)
        e = (ch >= 32u ? Glm5NextSkl2_g5n_exact_linear_l32_r8 : Glm5NextSkl2_g5n_exact_linear_l16_r4)(
            gx, (r.rows + 63u) / 64u, 1u, 0u, 1u, r.stream, r.w, r.act, r.ob, r.of, r.rows, r.k, r.n, f32);
    else
        return LM_LAUNCH_ERR_SHAPE;
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t gn_exact_multi_ok(
    const Glm5NextLayerBuffers *b,
    const LmSkinnyDenseTarget *t,
    uint32_t cnt,
    const uint16_t *act,
    uint32_t k)
{
    if (b->rows <= LM_SKINNY_ROWS_WIDE || !b->row_invariant || (k & 7u) != 0u)
        return 0u;
    if ((k >> 3u) < 16u || !LmIsAligned16(act))
        return 0u;
    for (uint32_t i = 0u; i < cnt; ++i)
        if (t[i].output_column_offset != 0u || t[i].output_row_stride != t[i].output_dimension ||
            !LmIsAligned16(t[i].weight))
            return 0u;
    return 1u;
}

static inline int32_t gn_skinny_multi(
    const Glm5NextLayerBuffers *b,
    const LmSkinnyDenseTarget *t,
    uint32_t cnt,
    const uint16_t *act,
    uint32_t k)
{
    if (gn_exact_multi_ok(b, t, cnt, act, k) != 0u) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            int32_t st = gn_exact_linear((GnExactReq){
                act, t[i].weight, t[i].output_bf16, t[i].output_f32,
                b->rows, k, t[i].output_dimension, 0u, b->stream
            });
            if (st != LM_LAUNCH_OK)
                return st;
        }
        return LM_LAUNCH_OK;
    }
    return LmSkinnyDenseMultiC(LM_FMT_BF16, t, cnt, act, b->rows, k, b->stream,
        (uint32_t)(b->rows > LM_SKINNY_ROWS_WIDE && b->row_invariant != 0u), 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
}

static inline int32_t gn_linear(
    const Glm5NextLayerBuffers *b,
    const uint16_t *act,
    const void *w,
    uint16_t *out,
    uint64_t kn)
{
    uint32_t k = (uint32_t)(kn >> 32u), n = (uint32_t)kn;
    if (b->sms == 0u)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    bool big_r = !b->row_invariant && b->rows >= 16u;
    bool force_s = b->prefill_wave != 0u || (big_r && k >= 256u && n >= 512u);
    bool ex_ok = !force_s && b->row_invariant != 0u && b->rows > LM_SKINNY_ROWS_WIDE &&
        (k & 7u) == 0u && (k >> 3u) >= 16u;
    if (ex_ok && LmIsAligned16(act) && LmIsAligned16(w))
        return gn_exact_linear((GnExactReq){act, w, out, 0, b->rows, k, n, 1u, b->stream});
    return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), act, out, 0,
        b->rows, k, n, force_s, b->row_invariant, b->sms, b->stream);
}

static inline int32_t gn_hc_post_norm(
    const Glm5NextLayerBuffers *b,
    const uint16_t *s_in,
    const uint16_t *post_out,
    uint16_t *s_out,
    Glm5NextPart part)
{
    const Glm5NextLayerWeights *w = b->w;
    bool ffn = part == GLM5_NEXT_FFN_PART;
    const void *fn = ffn ? w->hc_ffn_fn : w->hc_attn_fn, *base = ffn ? w->hc_ffn_base : w->hc_attn_base;
    const void *sc = ffn ? w->hc_ffn_scale : w->hc_attn_scale, *nw = ffn ? w->post_attn_norm : w->attn_norm;
    bool ptr_ok = fn && base && sc && nw;
    bool al_ok = LmIsAligned16(fn) && LmIsAligned16(s_in) && LmIsAligned16(b->hc_collapsed_bf16) &&
        LmIsAligned16(nw);
    bool post_ok = !post_out || (s_out != s_in && LmIsAligned16(post_out) && LmIsAligned16(s_out));
    if (!ptr_ok || !al_ok || !LmIsAligned16(b->normed_bf16) || !post_ok)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    uint32_t rt = b->rows >= 4u ? 2u : b->rows;
    if (b->rows >= 8u)
        rt = b->rows >= 16u ? 6u : 4u;
    const uint16_t *act = post_out ? s_out : s_in;
    LmWeightPrefetchNote(b->stream, fn, (uint64_t)G5N_HC * G5N_HIDDEN * 24u * 2u);
    SparkGpuError e = post_out
        ? GN_K2(Glm5NextSkl2_g5n_hc_multi_dot24_fuse_post, 24u, rt, b->stream,
            s_in, post_out, b->hc_post_f32, b->hc_comb_f32, s_out, fn, b->hc_collapsed_bf16, b->rows)
        : GN_K2(Glm5NextSkl2_g5n_hc_multi_dot24_plain, 24u, rt, b->stream,
            act, 0, 0, 0, 0, fn, b->hc_collapsed_bf16, b->rows);
    if (e != SPARK_GPU_SUCCESS ||
        GN_K1(Glm5NextSkl2_g5n_hc_finish_norm_256, b->rows, b->stream,
            b->hc_collapsed_bf16, act, sc, base, b->hc_post_f32, b->hc_comb_f32, nw, b->normed_bf16, b->rows) !=
            SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return gn_launched();
}

static inline int32_t gn_prenorm(const Glm5NextLayerBuffers *b, const void *norm_w)
{
    if (b->prenormed != 0u)
        return LM_LAUNCH_OK;
    return GN_K1(NormSkl2_bf16_rmsnorm_pdl_bf16x8, b->rows, b->stream,
        b->hc_collapsed_bf16, norm_w, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t gn_multipart_launch(
    const Glm5NextLayerBuffers *b,
    const Glm5NextMultipartDesc *d,
    uint32_t wide,
    uint32_t tw,
    uint32_t tn)
{
    SparkGpuError e = wide
        ? Glm5NextSkl2_g5n_multipart_mma_64x128(tw, (b->rows + 63u) / 64u, 1u, 3u * 192u * 128u, 1u,
            b->stream, d, b->normed_bf16, b->rows, G5N_HIDDEN)
        : Glm5NextSkl2_g5n_multipart_mma_32x64(tn, (b->rows + 31u) / 32u, 1u, 3u * 96u * 128u, 1u,
            b->stream, d, b->normed_bf16, b->rows, G5N_HIDDEN);
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t gn_kda_ordinal(uint32_t l)
{
    uint32_t o = 0u;
    for (uint32_t i = 0u; i < l; ++i)
        o += (uint32_t)(SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(i) != 0);
    return SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(l) ? o : G5N_NO_ORDINAL;
}

static inline uint64_t gn_expected_mask(uint32_t l)
{
    uint64_t m = 0u;
    for (uint32_t k = GLM5_NEXT_T_ATTN_NORM; k < GLM5_NEXT_T_COUNT; ++k)
        if (Glm5NextPackKindAllowed(k, l) != 0u)
            m |= UINT64_C(1) << k;
    return m;
}

static inline SparkStatus gn_pack_read(FILE *f, uint64_t off, void *dst, uint64_t n)
{
    if (fseeko(f, (off_t)off, SEEK_SET) != 0 || fread(dst, 1u, (size_t)n, f) != (size_t)n)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return SPARK_STATUS_OK;
}

static inline SparkStatus gn_pack_hdr_ok(
    const Glm5NextModelState *s,
    const Glm5NextPackHeader *h,
    uint32_t codec)
{
    if (!spw_hdr_abi_ok(h, GLM5_NEXT_PACK_MAGIC, GLM5_NEXT_PACK_VERSION))
        return SPARK_STATUS_ABI_MISMATCH;
    bool tp_ok = (h->flags & ~GLM5_NEXT_PACK_FLAG_MTP) == 0u &&
        h->tp_degree == s->base.tp_degree && h->tp_rank == s->base.tp_rank;
    bool cnt_ok = h->tensor_count != 0u && h->tensor_count <= GLM5_NEXT_PACK_MAX_TENSORS;
    if (!tp_ok || !cnt_ok || !spw_hdr_geom_ok(h, G5N_LAYERS, G5N_HIDDEN, G5N_VOCAB, G5N_EXPERTS) ||
        !spw_dir_ok(h, s->file_bytes, 0))
        return SPARK_STATUS_SCHEMA_ERROR;
    if (h->linear_weight_codec != SPARK_WEIGHT_CODEC_BF16 || h->expert_weight_codec != codec ||
        h->kv_cache_codec != SPARK_WEIGHT_CODEC_BF16)
        return SPARK_STATUS_TARGET_MISMATCH;
    return SPARK_STATUS_OK;
}

static inline SparkStatus gn_pack_note_entry(
    Glm5NextModelState *s,
    const Glm5NextPackEntry *e,
    SparkStageRunnerModelGeometry *g,
    uint64_t *mtp_seen)
{
    uint64_t bit = UINT64_C(1) << e->tensor_kind;
    if (e->layer_index == SPARK_GLM5_NEXT_MODEL_MTP_LAYER_INDEX) {
        if ((*mtp_seen & bit) != 0u)
            return SPARK_STATUS_DUPLICATE;
        *mtp_seen |= bit;
        return SPARK_STATUS_OK;
    }
    if (e->layer_index == GLM5_NEXT_PACK_GLOBAL_LAYER) {
        if ((s->global_seen & bit) != 0u)
            return SPARK_STATUS_DUPLICATE;
        s->global_seen |= bit;
        if (e->tensor_kind == GLM5_NEXT_T_FINAL_NORM) {
            s->final_norm_offset = e->payload_offset;
        } else if (e->tensor_kind == GLM5_NEXT_T_EMBEDDING) {
            g->embed_offset = e->payload_offset;
            g->embed_bytes = e->payload_bytes;
            g->embed_rows = e->rows;
        } else if (e->tensor_kind == GLM5_NEXT_T_LM_HEAD) {
            g->head_offset = e->payload_offset;
            g->head_bytes = e->payload_bytes;
            g->head_rows = e->rows;
        }
        return SPARK_STATUS_OK;
    }
    Glm5NextLayerWeights *w = &s->layers[e->layer_index];
    if ((w->seen & bit) != 0u)
        return SPARK_STATUS_DUPLICATE;
    w->seen |= bit;
    if (e->tensor_kind == GLM5_NEXT_T_EXPERT_UP_GATE) {
        w->expert_w1_offset = e->payload_offset;
        w->expert_w1_scale_offset = e->scale_offset;
        s->expert_w1_offset[e->layer_index] = e->payload_offset;
    } else if (e->tensor_kind == GLM5_NEXT_T_EXPERT_DOWN) {
        w->expert_w2_offset = e->payload_offset;
        w->expert_w2_scale_offset = e->scale_offset;
        s->expert_w2_offset[e->layer_index] = e->payload_offset;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus gn_pack_verify_seen(const Glm5NextModelState *s, uint32_t flags, uint64_t mtp_seen)
{
    uint32_t mtp = (uint32_t)(mtp_seen != 0u);
    uint64_t gmask = (UINT64_C(1) << GLM5_NEXT_T_EMBEDDING) |
        (UINT64_C(1) << GLM5_NEXT_T_FINAL_NORM) | (UINT64_C(1) << GLM5_NEXT_T_LM_HEAD);
    if (s->global_seen != gmask || mtp != (uint32_t)((flags & GLM5_NEXT_PACK_FLAG_MTP) != 0u))
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    if (mtp && mtp_seen != gn_expected_mask(SPARK_GLM5_NEXT_MODEL_MTP_LAYER_INDEX))
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    for (uint32_t l = 0u; l < G5N_LAYERS; ++l)
        if (s->layers[l].seen != gn_expected_mask(l))
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    return SPARK_STATUS_OK;
}

static inline SparkStatus gn_pack_open(
    Glm5NextModelState *s,
    const char *path,
    uint32_t codec,
    SparkStageRunnerModelGeometry *g)
{
    Glm5NextPackHeader h = {0};
    FILE *file = fopen(path, "rb");
    uint64_t mtp_seen = 0u;
    if (!file)
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    off_t fend = fseeko(file, 0, SEEK_END) == 0 ? ftello(file) : (off_t)-1;
    SparkStatus st = fend >= 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    if (st == SPARK_STATUS_OK) {
        s->file_bytes = (uint64_t)fend;
        st = gn_pack_read(file, 0u, &h, sizeof(h));
    }
    if (st == SPARK_STATUS_OK)
        st = gn_pack_hdr_ok(s, &h, codec);
    if (st == SPARK_STATUS_OK) {
        s->entry_count = h.tensor_count;
        s->entries = (Glm5NextPackEntry *)calloc(h.tensor_count, sizeof(Glm5NextPackEntry));
        st = s->entries ? gn_pack_read(file, h.directory_offset, s->entries,
            (uint64_t)h.tensor_count * sizeof(Glm5NextPackEntry)) : SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    (void)fclose(file);
    for (uint32_t i = 0u; st == SPARK_STATUS_OK && i < s->entry_count; ++i) {
        const Glm5NextPackEntry *e = &s->entries[i];
        if (Glm5NextPackEntryCheck(e, codec, s->base.tp_degree, s->file_bytes) != 0 ||
            e->tensor_kind >= GLM5_NEXT_T_COUNT)
            return SPARK_STATUS_SCHEMA_ERROR;
        st = gn_pack_note_entry(s, e, g, &mtp_seen);
    }
    return st != SPARK_STATUS_OK ? st : gn_pack_verify_seen(s, h.flags, mtp_seen);
}
