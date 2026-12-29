#pragma once

#define GLM_K1 SPW_K1
#define GLM_K2 SPW_K2
#define GLM_KN SPW_KN

static inline uint32_t glm_prefill_blocks(uint32_t rows) {
    return (rows + GLM_PREFILL_BLOCK_ROWS - 1u) / GLM_PREFILL_BLOCK_ROWS + GLM_PREFILL_SPANS;
}
static inline uint32_t glm_slot(const GlmConfig *c) { return c->latent + c->rope; }
static inline uint32_t glm_slot_bytes(const GlmConfig *c) { return glm_slot(c) * 2u; }
static inline uint32_t glm_index_query(const GlmConfig *c) { return c->index_heads * c->index_dim; }
static inline uint64_t glm_unit_bytes(const GlmConfig *c) { return (uint64_t)c->hidden * 2u; }
static inline uint32_t glm_query_head(const GlmConfig *c) { return c->nope + c->rope + c->query_gate; }
static inline uint32_t glm_query_input(const GlmConfig *c) { return c->query_concat ? 2u * c->query_a : c->query_a; }
static inline uint32_t glm_rope_table(const GlmConfig *c) { return (uint32_t)(c->rope_factor > 1.0f); }
static inline uint32_t glm_kv_page_bytes(const GlmConfig *c) { return glm_slot_bytes(c) * GLM_PAGE_SLOTS * c->layers; }
static inline uint32_t glm_index_slot_bytes(const GlmConfig *c) { return c->index_dim * 2u; }
static inline uint32_t glm_index_page_bytes(const GlmConfig *c) { return glm_index_slot_bytes(c) * GLM_PAGE_SLOTS; }
static inline uint32_t glm_linear_scaled(const GlmConfig *c) {
    return (uint32_t)(LmWeightCodecScaleEncodingC(c->linear_codec) != LM_SCALE_ENCODING_NONE);
}
static inline uint32_t glm_expert_scaled(const GlmConfig *c) {
    return (uint32_t)(LmWeightCodecScaleEncodingC(c->expert_codec) != LM_SCALE_ENCODING_NONE);
}
static inline uint32_t glm_proj_slice_max(uint32_t tot, uint32_t deg) {
    return GLM_GRANULE * ((tot / GLM_GRANULE + deg - 1u) / deg);
}
static inline uint32_t glm_proj_width(const GlmConfig *c, uint32_t deg) {
    return glm_proj_slice_max(c->query_a, deg) + glm_proj_slice_max(glm_slot(c), deg);
}
static inline uint32_t glm_shard_indexing(const GlmConfig *c, uint32_t l, uint32_t ctx) {
    return (uint32_t)(c->full_indexer(l) != 0u && ctx > c->selected);
}

typedef struct GlmLinearWeight {
    const uint8_t *weight;
    const float *scale;
} GlmLinearWeight;

typedef struct GlmLayer {
    const uint16_t *attn_norm, *q_a_norm, *kv_a_norm, *kv_b_key, *kv_b_value, *post_norm;
    const uint16_t *index_head, *index_norm_weight, *index_norm_bias, *router;
    const uint16_t *attn_gate_down, *attn_gate_up, *post_gate_down, *post_gate_up;
    const float *router_bias;
    GlmLinearWeight q_a, q_b, kv_a, o_proj, index_q, index_k, dense_gate_up, dense_down, shared_gate_up, shared_down;
    uint64_t up_gate_payload, up_gate_scale, down_payload, down_scale;
    uint32_t index_ordinal;
} GlmLayer;
static_assert(
    offsetof(GlmLayer, router_bias) - offsetof(GlmLayer, attn_norm) == 14u * sizeof(void *),
    "GlmLayer non-linear pointer table layout");
static_assert(
    offsetof(GlmLayer, shared_down) - offsetof(GlmLayer, q_a) == 9u * sizeof(GlmLinearWeight),
    "GlmLayer linear weight table layout");

#define GLM_BOUND_PTRS 36u
#define GLM_PLAN_PTRS 62u

typedef struct GlmBuffers {
    const GlmConfig *cfg;
    SparkGpuStream stream;
    uint32_t rows, sms, tp_degree, tp_rank, row_exact, attn_heads, q_b_rows, attn_output_columns;
    uint32_t dense_gate_up_rows, dense_intermediate, expert_w1_rows, expert_intermediate;
    uint32_t shared_gate_up_rows, shared_intermediate, prenormed;
    const GlmLayer *weights;
    const void *expert_w1_weight, *expert_w1_scale, *expert_w2_weight, *expert_w2_scale;
    const float *rope_table;
    uint16_t *hidden_bf16, *residual_bf16, *normed_bf16, *q_compressed_bf16, *q_input_bf16, *q_bf16;
    uint16_t *query_latent_bf16, *query_rope_bf16, *index_query_bf16, *index_key_bf16;
    uint16_t *kv_slot_bf16, *attention_latent_bf16, *attention_value_bf16, *attention_out_bf16;
    uint16_t *projection_local_bf16, *projection_gather_bf16;
    uint16_t *gate_up_bf16, *intermediate_bf16, *expert_out_bf16, *shared_out_bf16;
    float *index_head_weight, *router_logits, *selection_scores;
    float *gate_bottleneck, *topk_scratch_values, *route_weight;
    uint32_t *selected_positions, *topk_scratch_positions;
    uint32_t *route_expert, *route_source_token, *route_packed_row;
    uint32_t *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2;
    uint32_t *prefill_union_positions, *prefill_union_counts;
    uint8_t *prefill_union_masks;
    uint32_t *route_fault;
    LmKvView cache, index_cache, cache_gathered;
    const uint32_t *sequence_of_row, *context_length, *positions, *row_positions;
    const uint32_t *slots, *fork_positions, *slot_offsets;
    uint32_t selected_position_count, single_sequence_rows, prefill_table_blocks;
    uint64_t selection_floats, prefill_union_entries, topk_scratch_entries;
    const uint32_t *prefill_block_table;
    SparkKvShard kv_shard;
    LmKvShardView cache_shard, index_shard;
    uint8_t *kv_gather_latent_pack, *kv_gather_latent_tail;
    uint32_t *kv_select_local, kv_select_keep, kv_select_rows, kv_gather_old_keys;
    uint64_t *kv_select_candidates;
    const uint32_t *kv_gather_sequences, *kv_gather_offset, *kv_gather_old_bound;
    const uint32_t *kv_gather_rows_zero, *kv_gather_context_word;
    uint64_t *kv_gather_digest;
    uint16_t *shard_send_bf16;
    const uint16_t *shard_received_bf16;
    uint64_t shard_candidate_offset, shard_rank_stride_bytes, shard_partial_stride, shard_coop_floats;
    float *shard_partials, *shard_partials_received;
    uint32_t *shard_split_done, shard_split_done_count, *index_bitmaps, index_bitmap_words, index_bitmap_rows;
    LmKvAccessError *index_error;
} GlmBuffers;
static_assert(
    offsetof(GlmBuffers, prefill_union_masks) - offsetof(GlmBuffers, residual_bf16) ==
    (GLM_BOUND_PTRS - 1u) * sizeof(void *), "GlmBuffers bound pointer layout");

typedef struct GlmWave {
    uint32_t first, rows, context, ordered, exact, gather, old_bound;
    uint32_t query_units, indexing_units, partial_units, select_keep, select_slice, select_rows;
    uint64_t candidate_offset;
    SparkKvShardSectionLayout latent;
} GlmWave;

typedef struct GlmRegime {
    const uint32_t *positions;
    uint32_t max_positions, selected;
} GlmRegime;

typedef struct GlmState {
    CudaStageState base;
    const GlmConfig *cfg;
    SparkGpuStageSpec spec;
    uint32_t heads, scatter_rows, max_positions, selection_rows, entry_count;
    uint32_t query_units_max, indexing_units_max, partial_units_max, select_rows_max;
    uint64_t topk_entries, union_entries, file_bytes, latent_bytes, tail_slot;
    SparkGlm52StagePackHeader header;
    SparkGlm52StagePackEntry entries[GLM_MAX_TENSORS];
    SparkKvShard shard;
    SparkKvShardSectionLayout latent_max;
    GlmLayer layers[GLM_MAX_LAYERS];
    uint64_t w1_offset[GLM_MAX_LAYERS], w2_offset[GLM_MAX_LAYERS];
    const uint16_t *final_norm;
    float *rope_table;
    uint32_t *route_fault;
    uint16_t *tap_slab;
    uint8_t *kv_pool, *index_pool;
    uint16_t *residual, *normed, *q_compressed, *q_input, *q;
    uint16_t *query_latent, *query_rope, *index_query, *index_key;
    uint16_t *kv_slot, *attention_latent, *attention_value, *attention_out;
    uint16_t *projection_local, *projection_gather, *gate_up, *intermediate, *expert_out, *shared_out;
    float *index_head, *router_logits, *selection_scores, *gate_bottleneck, *topk_values, *route_weight;
    uint32_t *selected, *topk_positions, *route_expert, *route_source, *route_packed;
    uint32_t *group_offset, *tile_prefix_w1, *tile_prefix_w2, *union_positions, *union_counts;
    uint8_t *union_masks;
    uint16_t *hidden, *row_share, *row_normed, *shard_send, *shard_received;
    float *shard_partials, *shard_partials_received;
    uint32_t *positions, *wave_slots, *order, *padded_positions, *padded_slots;
    uint32_t *context_lengths, *block_table, *shard_split_done, *index_bitmaps;
    uint8_t *latent_pack, *latent_pool;
    uint32_t *latent_remap, *select_local;
    uint64_t *select_candidates, *select_received;
    uint32_t *select_merged, *rows_zero, *plan;
    uint64_t *digest;
    uint32_t shard_split_done_count;
    uint64_t shard_coop_floats, kv_layer_stride, index_layer_stride, steps, waves, gather_waves, tap_stride;
    uint32_t *host_order, *host_positions, *host_slots, *host_staging;
    const uint32_t *page_table;
    uint32_t page_table_stride, pool_page_count, sequence_count, taps;
    int16_t tap_output[GLM_MAX_LAYERS];
} GlmState;
static_assert(
    offsetof(GlmState, union_masks) - offsetof(GlmState, residual) ==
    (GLM_BOUND_PTRS - 1u) * sizeof(void *), "GlmState bound pointer layout");
static_assert(
    offsetof(GlmState, digest) - offsetof(GlmState, residual) ==
    (GLM_PLAN_PTRS - 1u) * sizeof(void *), "GlmState plan pointer layout");

typedef struct GlmFrame {
    const SparkStageRunnerStep *step;
    SparkGpuStream stream;
    uint32_t ordered, exact, first;
    GlmRegime regime;
    GlmWave wave;
    uint16_t *hidden;
    const uint32_t *positions, *slots;
    GlmBuffers b;
} GlmFrame;

#define GLM_SKL(kid, gx, gy, th, sh, s, a, n) \
    Glm52Skl2LaunchArgs((kid), (gx), (gy), 1u, (th), 1u, (sh), (s), (a), (n))
#define GLM_SKL_RC(kid, gx, gy, th, sh, s, a, n) \
    (GLM_SKL((kid), (gx), (gy), (th), (sh), (s), (a), (n)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH)
#define GLM_SKL_OPT(kid, gx, gy, th, sh, s, a, n, has0) \
    GLM_SKL_RC((kid), (gx), (gy), (th), (sh), (s), (has0) ? (a) : (a) + 1, (has0) ? (n) : (n) - 1u)

static inline uint64_t glm_gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0u) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline uint32_t glm_slot_align(const GlmConfig *c)
{
    return (uint32_t)(glm_slot_bytes(c) / glm_gcd_u64(glm_unit_bytes(c), glm_slot_bytes(c)));
}

static inline uint32_t glm_mlp_inter(const GlmConfig *c)
{
    uint32_t ei = c->top_k * c->expert_inter;
    return ei > c->dense_inter ? ei : c->dense_inter;
}

static inline uint32_t glm_stream_w1_rows(const GlmConfig *c)
{
    uint32_t mg = (LM_SKINNY_GROUPED_MAX_MEAN_ROWS * c->experts) / c->top_k + 1u;
    uint32_t thr = c->expert_codec == SPARK_WEIGHT_CODEC_BF16 ? GLM_STREAM_EXPERT_BF16_ROWS : GLM_STREAM_EXPERT_ROWS;
    return thr <= mg ? thr : mg;
}

static inline void glm_proj_slice(uint32_t tot, uint32_t deg, uint32_t rank, uint32_t *first, uint32_t *cnt)
{
    uint32_t g = tot / GLM_GRANULE;
    uint32_t base = g / deg;
    uint32_t ex = g % deg;
    *cnt = GLM_GRANULE * (base + (uint32_t)(rank < ex));
    *first = GLM_GRANULE * (rank * base + (rank < ex ? rank : ex));
}

static inline uint32_t glm_units(const GlmConfig *c, uint64_t bytes)
{
    uint64_t u = glm_unit_bytes(c);
    return (uint32_t)((bytes + u - 1u) / u);
}

static inline uint32_t glm_shard_keep(const GlmConfig *c, SparkKvShard sh, uint32_t ctx)
{
    uint32_t s = SparkKvShardGatherKeys(sh, ctx);
    return s < c->selected ? s : c->selected;
}

static inline uint32_t glm_chunk_rows(uint64_t sf, uint32_t rows, uint32_t st)
{
    uint64_t f = sf / st;
    return f < rows ? (uint32_t)f : rows;
}

static inline int32_t glm_launched(void)
{
    if (SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

typedef struct GlmLinReq {
    LmWeightFormat fmt;
    const void *w;
    LmScaleTensor sc;
    const float *sc_f;
    const uint16_t *act;
    uint16_t *ob;
    float *of;
    uint32_t rows, k, n, os, oc, sms, exact, allow_split, force_stream;
    SparkGpuStream stream;
} GlmLinReq;

static inline int32_t glm_exact_split(const GlmLinReq *r, uint32_t fp8, uint32_t st, uint32_t f32)
{
    uint32_t div = fp8 ? 2u : 4u;
    uint32_t gx = (r->n + div - 1u) / div;
    uint32_t gy = (r->rows + 7u) / 8u;
    SparkGpuError e = fp8
        ? GLM_K2(Glm52Skl2_glm52_exact_split_fp8_256, gx, gy, r->stream,
            r->w, r->sc_f, r->act, r->ob, r->of, r->rows, r->k, r->n, st, r->oc, f32)
        : GLM_K2(Glm52Skl2_glm52_exact_split_bf16_256, gx, gy, r->stream,
            r->w, r->act, r->ob, r->of, r->rows, r->k, r->n, st, r->oc, f32);
    return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t glm_exact_linear(const GlmLinReq *r)
{
    static const uint32_t kIds[2][3] = {
        {GLM52SKL2_glm52_exact_linear_bf16_l8_r2, GLM52SKL2_glm52_exact_linear_bf16_l16_r4,
         GLM52SKL2_glm52_exact_linear_bf16_l32_r8},
        {GLM52SKL2_glm52_exact_linear_fp8_l8_r2, GLM52SKL2_glm52_exact_linear_fp8_l16_r4,
         GLM52SKL2_glm52_exact_linear_fp8_l32_r8}
    };
    uint32_t fp8 = (uint32_t)(r->fmt == LM_FMT_FP8);
    uint32_t elems = fp8 ? 16u : 8u;
    if (!LmIsAligned16(r->act) || !LmIsAligned16(r->w) || (r->k % elems) != 0u)
        return LM_LAUNCH_ERR_SHAPE;
    uint32_t st = r->os != 0u ? r->os : r->n;
    uint32_t ch = r->k / elems;
    uint32_t f32 = (uint32_t)(r->of != 0);
    LmWeightPrefetchNote(r->stream, r->w, (uint64_t)r->n * r->k * (fp8 ? 1u : 2u));
    if (r->allow_split != 0u && r->n <= LM_SKINNY_SPLIT_MAX_OUTPUTS && ch >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES)
        return glm_exact_split(r, fp8, st, f32);
    if (ch < 8u)
        return LM_LAUNCH_ERR_SHAPE;
    uint32_t ci = (uint32_t)(ch >= 16u) + (uint32_t)(ch >= 32u);
    const SparkGpuArg a[11] = {
        SparkGpuArgP(r->w), SparkGpuArgP(fp8 ? (const void *)r->sc_f : r->w),
        SparkGpuArgP(r->act), SparkGpuArgP(r->ob), SparkGpuArgP(r->of),
        SparkGpuArgU32(r->rows), SparkGpuArgU32(r->k), SparkGpuArgU32(r->n),
        SparkGpuArgU32(st), SparkGpuArgU32(r->oc), SparkGpuArgU32(f32)
    };
    return GLM_SKL_OPT(kIds[fp8][ci], (r->n + 3u) / 4u, (r->rows + 63u) / 64u, 256u, 0u, r->stream, a, 11u, fp8);
}

static inline int32_t glm_skinny_req(const GlmLinReq *r, uint32_t skip_max, const GlmBuffers *b)
{
    bool sk = b != 0 && skip_max != 0u;
    LmSkinnyArguments a = {
        .weight = (const uint8_t *)r->w, .activation = r->act, .output_bf16 = r->ob, .output_f32 = r->of,
        .scale = r->sc, .rows = r->rows, .input_dimension = r->k, .output_dimension = r->n,
        .output_row_stride = r->os != 0u ? r->os : r->n, .output_column_offset = r->oc,
        .skip_sequence_of_row = sk ? b->sequence_of_row : 0, .skip_context_length = sk ? b->context_length : 0,
        .skip_row_position = sk ? b->row_positions : 0, .skip_max_context = sk ? skip_max : 0u
    };
    return LmSkinnyLaunchC(r->fmt, &a, r->stream, 1u, 1u);
}

static inline int32_t glm_linear_dispatch(GlmLinReq *r)
{
    if (!r->act || !r->w || (r->ob == 0) == (r->of == 0))
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    if (!r->rows || !r->k || !r->n || !r->sms)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    bool ex_fmt = r->fmt == LM_FMT_BF16 || r->fmt == LM_FMT_FP8;
    if (r->exact && r->rows > LM_SKINNY_ROWS_WIDE && ex_fmt) {
        r->allow_split = 1u;
        int32_t st = glm_exact_linear(r);
        if (st != LM_LAUNCH_ERR_SHAPE)
            return st;
    }
    if ((r->rows <= LM_SKINNY_ROWS_WIDE && r->force_stream == 0u) || r->exact)
        return glm_skinny_req(r, 0u, 0);
    return LmStreamGemmDenseC(r->fmt, r->w, r->sc, r->act, r->ob, r->of,
        r->rows, r->k, r->n, r->os, r->oc, r->sms, r->stream);
}

static inline GlmLinearWeight glm_linear_rows(const GlmConfig *c, GlmLinearWeight w, uint32_t first_row, uint32_t k)
{
    LmFormatMeta t = LmFormatInfo(LmWeightCodecFormatC(c->linear_codec));
    w.weight += (uint64_t)first_row * k * t.stored_bits / 8u;
    if (glm_linear_scaled(c) != 0u)
        w.scale += (uint64_t)first_row * ((k + t.scale_group - 1u) / t.scale_group);
    return w;
}

#define glm_linear_scale(c, w, k, n) LmWeightCodecScaleTensorC((c)->linear_codec, (w).scale, 1u, (n), (k))

static inline int32_t glm_linear_ex(
    const GlmBuffers *b,
    const uint16_t *act,
    GlmLinearWeight w,
    uint16_t *out,
    const uint32_t dims[4])
{
    const GlmConfig *c = b->cfg;
    uint32_t sc = glm_linear_scaled(c);
    if (sc && !w.scale)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    GlmLinReq r = {
        LmWeightCodecFormatC(c->linear_codec), w.weight, glm_linear_scale(c, w, dims[0], dims[1]),
        sc ? w.scale : 0, act, out, 0,
        b->rows, dims[0], dims[1], dims[2], dims[3], b->sms, b->row_exact, 1u, b->single_sequence_rows, b->stream
    };
    return glm_linear_dispatch(&r);
}

static inline int32_t glm_linear(
    const GlmBuffers *b,
    const uint16_t *act,
    GlmLinearWeight w,
    uint16_t *out,
    uint64_t kn)
{
    uint32_t dims[4] = {(uint32_t)(kn >> 32u), (uint32_t)kn, (uint32_t)kn, 0u};
    return glm_linear_ex(b, act, w, out, dims);
}

static inline int32_t glm_linear_scores(
    const GlmBuffers *b,
    const uint16_t *act,
    const void *w,
    float *of,
    uint64_t kn)
{
    uint32_t n = (uint32_t)kn;
    GlmLinReq r = {
        LM_FMT_BF16, w, LmScaleTensorNone(), 0, act, 0, of,
        b->rows, (uint32_t)(kn >> 32u), n, n, 0u, b->sms, b->row_exact, 1u, b->single_sequence_rows, b->stream
    };
    return glm_linear_dispatch(&r);
}

static inline SparkGpuError glm_res_norm(
    const GlmBuffers *b,
    const uint16_t *in,
    const uint16_t *w,
    uint16_t *ro,
    uint16_t *out)
{
    const GlmConfig *c = b->cfg;
    return (c->norm_round_first != 0u
        ? NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8
        : NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8)(
            b->rows, 1u, 1u, 0u, 1u, b->stream, in, b->residual_bf16,
            w, ro, out, c->hidden, c->hidden, c->rms_epsilon);
}

typedef SparkGpuError (*GlmP3U2Fn)(uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
    const void *, const void *, const void *, uint32_t, uint32_t);

static inline int32_t glm_norm_gate_fast(
    const GlmConfig *c,
    uint16_t *r_bf16,
    const uint16_t *down,
    const uint16_t *up,
    const GlmBuffers *b)
{
    static const GlmP3U2Fn kDn[3] = {
        Glm52Skl2_glm52_low_rank_gate_down_r1, Glm52Skl2_glm52_low_rank_gate_down_r4,
        Glm52Skl2_glm52_low_rank_gate_down_r8
    };
    static const GlmP3U2Fn kAp[3] = {
        Glm52Skl2_glm52_low_rank_gate_apply_r1, Glm52Skl2_glm52_low_rank_gate_apply_r4,
        Glm52Skl2_glm52_low_rank_gate_apply_r8
    };
    uint32_t ri = (uint32_t)(b->rows > 2u) + (uint32_t)(b->rows > 4u), ry = (b->rows + 7u) / 8u;
    if (ri < 2u)
        ry = ri == 0u ? b->rows : 1u;
    if (GLM_K2(kDn[ri], c->norm_gate_rank, ry, b->stream, r_bf16, down, b->gate_bottleneck, b->rows, c->hidden) !=
            SPARK_GPU_SUCCESS ||
        GLM_K2(kAp[ri], (c->hidden + GLM_THREADS - 1u) / GLM_THREADS, ry, b->stream,
            r_bf16, b->gate_bottleneck, up, b->rows, c->hidden) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LM_LAUNCH_OK;
}

static inline int32_t glm_norm_gate(
    const GlmBuffers *b,
    uint16_t *r_bf16,
    const uint16_t *down,
    const uint16_t *up)
{
    const GlmConfig *c = b->cfg;
    if (!c->norm_gate_rank || !down || !up || !b->rows)
        return glm_launched();
    if (!b->gate_bottleneck)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    bool fast_ok = c->norm_gate_rank == 16u && (c->hidden & 7u) == 0u;
    if (fast_ok && LmIsAligned16(r_bf16) && LmIsAligned16(down) && LmIsAligned16(up))
        return glm_norm_gate_fast(c, r_bf16, down, up, b);
    if (GLM_K2(NormSkl2_lm_low_rank_gate_down_pdl, c->norm_gate_rank, b->rows, b->stream,
            r_bf16, down, b->gate_bottleneck, c->hidden, c->norm_gate_rank) != SPARK_GPU_SUCCESS ||
        GLM_K2(NormSkl2_lm_low_rank_gate_apply_pdl, (c->hidden + 255u) / 256u, b->rows, b->stream,
            r_bf16, b->gate_bottleneck, up, c->hidden, c->norm_gate_rank) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return glm_launched();
}

static inline int32_t glm_post_norm_gate(const GlmBuffers *b)
{
    if (b->prenormed != 0u)
        return LM_LAUNCH_OK;
    if (glm_res_norm(b, b->attention_out_bf16, b->weights->post_norm, b->residual_bf16, b->normed_bf16) !=
        SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return glm_norm_gate(b, b->normed_bf16, b->weights->post_gate_down, b->weights->post_gate_up);
}

static inline int32_t glm_dense_mlp(const GlmBuffers *b)
{
    const GlmConfig *c = b->cfg;
    if (glm_post_norm_gate(b) != LM_LAUNCH_OK)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    int32_t st = glm_linear(b, b->normed_bf16, b->weights->dense_gate_up, b->gate_up_bf16,
        GLM_KN(c->hidden, b->dense_gate_up_rows));
    if (st != LM_LAUNCH_OK)
        return st;
    if (GLM_K1(NormSkl2_lm_silu_mul_pdl_bf16x8, b->rows, b->stream,
        b->gate_up_bf16, b->intermediate_bf16, b->dense_intermediate, 0u) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return glm_linear(b, b->intermediate_bf16, b->weights->dense_down, b->hidden_bf16,
        GLM_KN(b->dense_intermediate, c->hidden));
}

static inline uint32_t glm_codec_idx(uint32_t codec)
{
    if (codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1)
        return 2u;
    return (uint32_t)(codec == SPARK_WEIGHT_CODEC_FP8_E4M3);
}

static inline uint32_t glm_select_tile_m(uint32_t packed, uint32_t experts)
{
    uint32_t mean = (packed + experts - 1u) / experts;
    return 16u << ((uint32_t)(mean >= 10u) + (uint32_t)(mean >= 22u));
}

static inline int32_t glm_mma_w1_act(const GlmBuffers *b, uint32_t packed)
{
    static const uint32_t kIds[3][3] = {
        {GLM52SKL2_glm52_moe_mma_w1_act_bf16_m16, GLM52SKL2_glm52_moe_mma_w1_act_bf16_m32,
         GLM52SKL2_glm52_moe_mma_w1_act_bf16_m64},
        {GLM52SKL2_glm52_moe_mma_w1_act_fp8_m16, GLM52SKL2_glm52_moe_mma_w1_act_fp8_m32,
         GLM52SKL2_glm52_moe_mma_w1_act_fp8_m64},
        {GLM52SKL2_glm52_moe_mma_w1_act_nvfp4_m16, GLM52SKL2_glm52_moe_mma_w1_act_nvfp4_m32,
         GLM52SKL2_glm52_moe_mma_w1_act_nvfp4_m64}
    };
    const GlmConfig *c = b->cfg;
    uint32_t ci = glm_codec_idx(c->expert_codec);
    uint32_t tm = glm_select_tile_m(packed, c->experts);
    uint32_t wmul = ci ? 256u : 128u;
    uint32_t stages = (ci == 2u && tm == 64u) ? 2u : 3u;
    uint32_t sh = stages * (tm * wmul + (ci == 2u ? 8192u : 16384u));
    if (GLM_K1(Glm52Skl2_glm52_build_tile_prefix_32, 1u, b->stream,
        b->group_row_offset, b->group_tile_prefix_w1, CudaStageTileShift(tm), 2u, c->experts) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    const SparkGpuArg a[9] = {
        SparkGpuArgP(b->expert_w1_weight), SparkGpuArgP(ci ? b->expert_w1_scale : b->expert_w1_weight),
        SparkGpuArgP(b->normed_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w1),
        SparkGpuArgP(b->route_source_token), SparkGpuArgP(b->intermediate_bf16),
        SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->experts)
    };
    uint32_t th = (ci == 0u && tm == 16u) ? 128u : 256u;
    return GLM_SKL_OPT(kIds[ci][CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(b->sms, sh),
        1u, th, sh, b->stream, a, 9u, ci);
}

static inline int32_t glm_mma_w2_slice(const GlmBuffers *b, uint32_t tm, uint32_t ct, uint32_t snt, uint32_t sout)
{
    static const uint32_t kIds[3][3] = {
        {GLM52SKL2_glm52_moe_mma_w2_k128_bf16_m16, GLM52SKL2_glm52_moe_mma_w2_k128_bf16_m32,
         GLM52SKL2_glm52_moe_mma_w2_k128_bf16_m64},
        {GLM52SKL2_glm52_moe_mma_w2_k128_fp8_m16, GLM52SKL2_glm52_moe_mma_w2_k128_fp8_m32,
         GLM52SKL2_glm52_moe_mma_w2_k128_fp8_m64},
        {GLM52SKL2_glm52_moe_mma_w2_k128_nvfp4_m16, GLM52SKL2_glm52_moe_mma_w2_k128_nvfp4_m32,
         GLM52SKL2_glm52_moe_mma_w2_k128_nvfp4_m64}
    };
    const GlmConfig *c = b->cfg;
    uint32_t ci = glm_codec_idx(c->expert_codec);
    uint32_t sh = 2u * (tm * (ci ? 256u : 128u) + (ci == 2u ? 8192u : 16384u));
    const SparkGpuArg a[11] = {
        SparkGpuArgP(b->expert_w2_weight), SparkGpuArgP(ci ? b->expert_w2_scale : b->expert_w2_weight),
        SparkGpuArgP(b->intermediate_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w2),
        SparkGpuArgP(b->expert_out_bf16), SparkGpuArgU32(ct * 128u), SparkGpuArgU32(snt),
        SparkGpuArgU32(sout), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->experts)
    };
    return GLM_SKL_OPT(kIds[ci][CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(b->sms, sh),
        1u, 256u, sh, b->stream, a, 11u, ci);
}

static inline int32_t glm_route_grouped(const GlmBuffers *b, uint32_t packed)
{
    const GlmConfig *c = b->cfg;
    bool sm_ok = c->experts <= LM_TOPK_SMALL_LIMIT && c->top_k <= LM_TOPK_SELECT_ROUNDS;
    if (sm_ok && b->rows <= 4u && packed <= LM_ROUTE_SMALL_MAX)
        return GLM_K1(Glm52Skl2_glm52_grouped_topk_route_small_256, 1u, b->stream,
            b->router_logits, b->weights->router_bias, c->routed_scale, b->route_fault,
            b->rows, c->experts, c->expert_groups, c->top_groups,
            b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token,
            LmLaunchGroupedTileM(b->rows, c->top_k, c->experts),
            (b->expert_w1_rows + GLM_TILE_N - 1u) / GLM_TILE_N, b->group_tile_prefix_w1,
            (c->hidden + GLM_TILE_N - 1u) / GLM_TILE_N, b->group_tile_prefix_w2) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    if (LmTopkSmallLaunchC(b->rows, b->router_logits, c->experts, c->top_k, 1u, c->expert_groups, c->top_groups,
        LM_TOPK_SCORE_SIGMOID, b->route_expert, b->route_weight, b->weights->router_bias, 0,
        c->routed_scale, b->route_fault, b->stream) != SPARK_GPU_SUCCESS)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    return LmRouteBuildC(c->experts, b->route_expert, b->rows, packed, c->top_k,
        b->group_row_offset, b->route_packed_row, b->route_source_token,
        b->expert_w1_rows, c->hidden, GLM_TILE_N, GLM_TILE_N,
        b->group_tile_prefix_w1, b->group_tile_prefix_w2, b->stream);
}

static inline int32_t glm_moe_route(const GlmBuffers *b, uint32_t packed, uint32_t skip_build)
{
    const GlmConfig *c = b->cfg;
    if (glm_post_norm_gate(b) != LM_LAUNCH_OK)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    int32_t st = glm_linear_scores(b, b->normed_bf16, b->weights->router, b->router_logits,
        GLM_KN(c->hidden, c->experts));
    if (st != LM_LAUNCH_OK)
        return st;
    if (glm_launched() != LM_LAUNCH_OK)
        SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
    if (!b->route_fault)
        SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
    if (c->expert_groups > 1u) {
        st = glm_route_grouped(b, packed);
    } else if (skip_build) {
        st = LmTopkRouteLaunchC(b->rows, c->top_k, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits,
            c->experts, b->route_expert, b->route_weight, b->weights->router_bias, 0,
            c->routed_scale, b->route_fault, b->stream) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    } else {
        st = LmTopkRouteBuildC(c->experts, c->top_k, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits,
            b->weights->router_bias, 0, c->routed_scale, b->route_fault, b->rows, packed,
            b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token,
            b->expert_w1_rows, c->hidden, GLM_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, b->stream);
    }
    return st != LM_LAUNCH_OK ? st : glm_launched();
}

static inline int32_t glm_experts_project(const GlmBuffers *b, uint32_t packed, uint32_t mode)
{
    const GlmConfig *c = b->cfg;
    const void *w = mode ? b->expert_w2_weight : b->expert_w1_weight;
    const uint16_t *in = mode ? b->intermediate_bf16 : b->normed_bf16;
    uint16_t *out = mode ? b->expert_out_bf16 : b->gate_up_bf16;
    uint32_t k = mode ? b->expert_intermediate : c->hidden, n = mode ? c->hidden : b->expert_w1_rows;
    LmWeightFormat fmt = LmWeightCodecFormatC(c->expert_codec);
    LmScaleTensor sc = LmWeightCodecScaleTensorC(c->expert_codec,
        mode ? b->expert_w2_scale : b->expert_w1_scale, c->experts, n, k);
    if (b->row_exact != 0u)
        return LmSkinnyGroupedExpertsC(fmt, w, sc, in, out, b->group_row_offset,
            b->route_source_token, c->experts, packed, mode, k, n, b->stream, 1u);
    uint32_t thr = mode ? GLM_STREAM_EXPERT_W2_ROWS : glm_stream_w1_rows(c);
    int32_t st;
    if (b->single_sequence_rows != 0u || b->rows >= thr)
        st = LmStreamGemmGroupedC(fmt, w, sc, in, out, b->group_row_offset,
            mode == 0u ? b->route_source_token : 0, c->experts, packed, k, n, b->sms, b->stream);
    else if (b->rows == 1u)
        st = LmSkinnyExpertsC(fmt, w, sc, in, out, b->route_expert, b->route_packed_row,
            packed, c->top_k, mode, k, n, b->stream);
    else
        st = LmSkinnyGroupedExpertsC(fmt, w, sc, in, out, b->group_row_offset,
            b->route_source_token, c->experts, packed, mode, k, n, b->stream, 0u);
    if (st == LM_LAUNCH_ERR_SHAPE)
        LM_LAUNCH_REFUSE("%s experts: skinny kernel refused %s for %u rows\n",
            c->tag, mode ? "w2" : "w1", b->rows);
    return st != LM_LAUNCH_OK ? st : glm_launched();
}
