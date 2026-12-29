#pragma once

static inline void glm_scatter_sizes(const GlmState *s, uint32_t rows, uint32_t u_out[3], uint64_t *co)
{
    const GlmConfig *c = s->cfg;
    uint64_t q = (uint64_t)rows * s->heads * glm_slot(c) * 2u;
    *co = q;
    u_out[0] = glm_units(c, q);
    u_out[1] = glm_units(c, q + (uint64_t)rows * c->selected * GLM_CANDIDATE_BYTES);
    u_out[2] = glm_units(c, (uint64_t)rows * s->heads * (c->latent + 2u) * 4u);
}

static inline SparkKvShardSectionLayout glm_gather_layout(const GlmState *s, uint32_t ob)
{
    const GlmConfig *c = s->cfg;
    uint32_t al = glm_slot_align(c);
    return SparkKvShardSectionLayoutBuild(SparkKvShardGatherKeys(s->shard, ob),
        glm_slot_bytes(c), glm_unit_bytes(c), al, s->base.max_rows / al * al);
}

static inline void glm_plan_bound_sizes(const GlmState *s, uint64_t sz[GLM_PLAN_PTRS])
{
    const GlmConfig *c = s->cfg;
    uint64_t R = s->base.max_rows, P = R * c->top_k, D = s->base.tp_degree, H = s->heads;
    uint64_t hid = ((R + D - 1u) / D) * D * c->hidden * 2u, w = glm_proj_width(c, D), eo = P * c->hidden * 2u;
    uint64_t cmin = (uint64_t)((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) *
        LM_LATENT_SHARD_COOP_MAX_SPLITS * LM_LATENT_SHARD_QUERIES * LM_LATENT_SHARD_RECORD_FLOATS(c->latent) * 4u;
    uint64_t mi = glm_mlp_inter(c) / D;
    const uint64_t bsz[GLM_BOUND_PTRS] = {
        hid, hid, R * c->query_a * 2u, c->query_concat ? R * glm_query_input(c) * 2u : 0u,
        R * H * glm_query_head(c) * 2u, R * H * c->latent * 2u, R * H * c->rope * 2u,
        R * glm_index_query(c) * 2u, R * c->index_dim * 2u, R * glm_slot(c) * 2u,
        R * H * c->latent * 2u, R * H * c->value * 2u, hid, R * w * 2u, D * R * w * 2u,
        R * 2u * mi * 2u, R * mi * 2u, eo > cmin ? eo : cmin, hid,
        R * c->index_heads * 4u, R * c->experts * 4u, (uint64_t)s->selection_rows * s->max_positions * 4u,
        R * c->norm_gate_rank * 4u, s->topk_entries * 4u, P * 4u,
        R * c->selected * 4u, s->topk_entries * 4u, P * 4u, P * 4u, P * 4u,
        (c->experts + 1u) * 4u, (c->experts + 1u) * 4u, (c->experts + 1u) * 4u,
        s->union_entries * 4u, s->union_entries ? (uint64_t)glm_prefill_blocks(s->base.max_rows) * 4u : 0u,
        s->union_entries
    };
    memcpy(sz, bsz, sizeof(bsz));
}

static inline uint64_t glm_plan(void *model, uint8_t *base, uint32_t lane)
{
    GlmState *s = (GlmState *)model;
    const GlmConfig *c = s->cfg;
    uint64_t R = s->base.max_rows, D = s->base.tp_degree, sh = (R + D - 1u) / D;
    uint64_t ub = glm_unit_bytes(c), sel = (uint64_t)s->select_rows_max * c->selected;
    uint64_t sz[GLM_PLAN_PTRS];
    CudaStageSlice sl[GLM_PLAN_PTRS];
    (void)lane;
    glm_plan_bound_sizes(s, sz);
    const uint64_t tsz[GLM_PLAN_PTRS - GLM_BOUND_PTRS] = {
        sh * D * c->hidden * 2u, sh * c->hidden * 2u, sh * c->hidden * 2u,
        s->indexing_units_max * ub, D * s->indexing_units_max * ub,
        D * s->partial_units_max * ub, D * s->partial_units_max * ub,
        R * 4u, R * 4u, R * 4u, (uint64_t)s->select_rows_max * 4u, (uint64_t)s->select_rows_max * 4u,
        (uint64_t)s->base.slots * 4u, (uint64_t)glm_prefill_blocks(s->base.max_rows) * 4u,
        (uint64_t)s->shard_split_done_count * 4u,
        (uint64_t)s->scatter_rows * 2u * LmIndexSelectBitmapWords(s->max_positions) * 4u,
        s->latent_bytes, D * s->latent_bytes + R * glm_slot_bytes(c),
        (uint64_t)s->max_positions * 4u, sel * 4u, sel * 8u, sel * 8u, sel / D * 4u, R * 4u,
        ((uint64_t)GLM_PLAN_ARRAYS * s->base.slots + GLM_PLAN_WORDS) * 4u,
        GLM_DIGEST_WORDS * sizeof(uint64_t)
    };
    memcpy(sz + GLM_BOUND_PTRS, tsz, sizeof(tsz));
    void *ptrs[GLM_PLAN_PTRS] = {0};
    for (uint32_t i = 0u; i < GLM_PLAN_PTRS; ++i)
        sl[i] = (CudaStageSlice){&ptrs[i], sz[i]};
    uint64_t total = CudaStagePlaceN(sl, GLM_PLAN_PTRS, base);
    if (base != 0)
        memcpy(&s->residual, ptrs, sizeof(ptrs));
    return total;
}

static inline SparkStatus glm_size(GlmState *s)
{
    const GlmConfig *c = s->cfg;
    uint32_t u_out[3];
    uint64_t co;
    s->selection_rows = LmTopkExactSelectionRows(s->base.max_rows, s->max_positions);
    s->topk_entries = LmTopkExactScratchEntries(s->selection_rows, s->max_positions, c->selected);
    s->union_entries = s->max_positions > c->selected
        ? LmPrefillSparseUnionEntriesC(GLM_PREFILL_QUERIES, glm_prefill_blocks(s->base.max_rows),
            GLM_PREFILL_HEADS, c->selected) : 0u;
    glm_scatter_sizes(s, s->scatter_rows, u_out, &co);
    s->query_units_max = u_out[0];
    s->indexing_units_max = u_out[1];
    s->partial_units_max = u_out[2];
    s->latent_max = glm_gather_layout(s, s->max_positions);
    if (!s->latent_max.chunks)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    s->latent_bytes = (uint64_t)s->latent_max.chunks * s->latent_max.chunk_bytes;
    s->tail_slot = s->base.tp_degree * s->latent_bytes / s->latent_max.slot_bytes;
    s->select_rows_max = (s->base.max_rows + s->base.tp_degree - 1u) / s->base.tp_degree * s->base.tp_degree;
    uint64_t qg = (c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES;
    uint64_t min_c = qg * LM_LATENT_SHARD_COOP_MAX_SPLITS * LM_LATENT_SHARD_QUERIES *
        LM_LATENT_SHARD_RECORD_FLOATS(c->latent) * 4u;
    uint64_t eo_b = (uint64_t)s->base.max_rows * c->top_k * c->hidden * 2u;
    s->shard_coop_floats = (eo_b > min_c ? eo_b : min_c) / 4u;
    s->shard_split_done_count = s->scatter_rows * (uint32_t)qg;
    s->base.arena_bytes = glm_plan(s, 0, 0u);
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_pack_fail(const char *tag, const char *path, const char *reason)
{
    fprintf(stderr, "%s: pack %s refused: %s\n", tag, path, reason);
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static inline SparkStatus glm_pack_hdr_check(const GlmState *s, const char *path)
{
    const GlmConfig *c = s->cfg;
    const SparkGlm52StagePackHeader *h = &s->header;
    uint8_t contract[SPARK_GLM52_STAGEPACK_SHA256_BYTES];
    if (!spw_hdr_abi_ok(h, SPARK_GLM52_STAGEPACK_MAGIC, SPARK_GLM52_STAGEPACK_FORMAT_VERSION))
        return glm_pack_fail(c->tag, path, "not version 3 glm52 stage pack");
    if ((h->flags & ~SPARK_GLM52_STAGEPACK_KNOWN_FLAGS) != 0u || (h->flags & SPARK_GLM52_STAGEPACK_FLAG_MTP) != 0u)
        return glm_pack_fail(c->tag, path, "MTP or unknown flags");
    bool tp_ok = SparkGlm52StagePackHeaderTpDegree(h) == s->base.tp_degree &&
        SparkGlm52StagePackHeaderTpRank(h) == s->base.tp_rank;
    bool cnt_ok = h->tensor_count != 0u && h->tensor_count <= GLM_MAX_TENSORS;
    if (!tp_ok || !cnt_ok || !spw_hdr_geom_ok(h, c->layers, c->hidden, c->vocab, c->experts))
        SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
    if (h->linear_weight_codec != c->linear_codec || h->expert_weight_codec != c->expert_codec ||
        h->kv_cache_codec != SPARK_WEIGHT_CODEC_BF16)
        return glm_pack_fail(c->tag, path, "codec mismatch");
    if (!spw_hex_sha256(c->contract, contract) || memcmp(h->contract_sha256, contract, sizeof(contract)) != 0 ||
        h->model_revision[SPARK_GLM52_STAGEPACK_MODEL_REVISION_BYTES - 1u] != '\0' ||
        strcmp(h->model_revision, c->revision) != 0)
        return glm_pack_fail(c->tag, path, "contract or revision mismatch");
    if (spw_bytes_zero(h->source_config_sha256, sizeof(h->source_config_sha256)) != 0u ||
        spw_bytes_zero(h->pack_recipe_sha256, sizeof(h->pack_recipe_sha256)) != 0u)
        return glm_pack_fail(c->tag, path, "contract or revision mismatch");
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_pack_entry_check(
    const GlmState *s,
    const char *path,
    uint32_t idx,
    uint64_t dir_end,
    uint64_t seen_all[GLM_MAX_LAYERS + 1u])
{
    const GlmConfig *c = s->cfg;
    const SparkGlm52StagePackEntry *e = &s->entries[idx];
    SparkGlm52StagePackTensorShape sh;
    if (SparkGlm52StagePackExpectedShapeFor(c->pack_geometry(), e->tensor_kind, e->layer_index,
            c->linear_codec, c->expert_codec, s->base.tp_degree, &sh) < 0 ||
        e->payload_type != sh.payload_type || e->weight_codec != sh.weight_codec)
        return glm_pack_fail(c->tag, path, "unexpected tensor shape");
    if (e->scale_encoding != sh.scale_encoding || e->group_count != sh.group_count ||
        e->rows != sh.rows || e->columns != sh.columns)
        return glm_pack_fail(c->tag, path, "unexpected tensor shape");
    uint64_t pay = SparkGlm52StagePackExpectedPayloadBytes(&sh);
    uint64_t sc = SparkGlm52StagePackExpectedScaleBytes(&sh);
    if (spw_entry_bounds(e, pay, sc, dir_end, s->file_bytes) != 0)
        return glm_pack_fail(c->tag, path, "bad tensor offsets");
    uint32_t sidx = e->layer_index == SPARK_GLM52_STAGEPACK_GLOBAL_LAYER ? GLM_MAX_LAYERS : e->layer_index;
    uint64_t bit = UINT64_C(1) << e->tensor_kind;
    if ((seen_all[sidx] & bit) != 0u)
        return glm_pack_fail(c->tag, path, sidx == GLM_MAX_LAYERS ? "duplicate global" : "duplicate layer tensor");
    seen_all[sidx] |= bit;
    for (uint32_t j = 0u; j < idx; ++j)
        if (spw_entries_overlap(e, &s->entries[j]) != 0u)
            return glm_pack_fail(c->tag, path, "overlapping tensors");
    if (spw_overlap(e->payload_offset, pay, e->scale_offset, sc) != 0u)
        return glm_pack_fail(c->tag, path, "payload overlaps scale");
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_pack_verify_seen(
    const GlmState *s,
    const char *path,
    const uint64_t seen_all[GLM_MAX_LAYERS + 1u])
{
    const GlmConfig *c = s->cfg;
    const SparkGlm52StagePackGeometry *pg = c->pack_geometry();
    uint64_t gmask = (UINT64_C(1) << SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING) |
        (UINT64_C(1) << SPARK_GLM52_STAGEPACK_TENSOR_FINAL_NORM) |
        (UINT64_C(1) << SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD);
    if (seen_all[GLM_MAX_LAYERS] != gmask)
        return glm_pack_fail(c->tag, path, "missing global tensor");
    for (uint32_t l = 0u; l < c->layers; ++l) {
        uint64_t exp = 0u;
        SparkGlm52StagePackTensorShape sh;
        for (uint32_t k = SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM; k < GLM_TENSOR_KINDS; ++k)
            if (SparkGlm52StagePackExpectedShapeFor(pg, k, l, c->linear_codec, c->expert_codec,
                s->base.tp_degree, &sh) == 0)
                exp |= UINT64_C(1) << k;
        if (seen_all[l] != exp)
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_pack_read(GlmState *s, const char *path)
{
    const GlmConfig *c = s->cfg;
    SparkGlm52StagePackHeader *h = &s->header;
    uint64_t seen_all[GLM_MAX_LAYERS + 1u] = {0};
    uint64_t dir_end = 0u;
    FILE *file = fopen(path, "rb");
    if (!file)
        return glm_pack_fail(c->tag, path, "cannot open");
    off_t end = -1;
    if (fread(h, 1u, sizeof(*h), file) == sizeof(*h) && fseeko(file, 0, SEEK_END) == 0)
        end = ftello(file);
    if (end <= 0) {
        (void)fclose(file);
        return glm_pack_fail(c->tag, path, "header unreadable");
    }
    s->file_bytes = (uint64_t)end;
    SparkStatus st = glm_pack_hdr_check(s, path);
    if (st != SPARK_STATUS_OK) {
        (void)fclose(file);
        return st;
    }
    if (!spw_dir_ok(h, s->file_bytes, &dir_end) || fseeko(file, (off_t)h->directory_offset, SEEK_SET) != 0 ||
        fread(s->entries, h->directory_entry_bytes, h->tensor_count, file) != h->tensor_count) {
        (void)fclose(file);
        return glm_pack_fail(c->tag, path, "directory out of bounds");
    }
    (void)fclose(file);
    s->entry_count = h->tensor_count;
    for (uint32_t i = 0u; i < s->entry_count; ++i) {
        st = glm_pack_entry_check(s, path, i, dir_end, seen_all);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return glm_pack_verify_seen(s, path, seen_all);
}

static inline const SparkGlm52StagePackEntry *glm_find_entry(const GlmState *s, uint32_t kind, uint32_t layer)
{
    for (uint32_t i = 0u; i < s->entry_count; ++i)
        if (s->entries[i].tensor_kind == kind && s->entries[i].layer_index == layer)
            return &s->entries[i];
    return 0;
}

static inline uint32_t glm_sel_regime(void *ctx, uint32_t row)
{
    const GlmRegime *r = (const GlmRegime *)ctx;
    return (uint32_t)(r->positions[row] + 1u > r->selected);
}

static inline uint32_t glm_old_bound(const uint32_t *pos, uint32_t rows)
{
    uint32_t first = pos[0], end = pos[0] + 1u, contig = 1u;
    for (uint32_t r = 1u; r < rows; ++r) {
        if (pos[r] < pos[r - 1u])
            return UINT32_MAX;
        contig &= (uint32_t)(pos[r] - pos[r - 1u] <= 1u);
        end = pos[r] + 1u;
    }
    return contig != 0u ? first : end;
}

static inline LmKvView glm_view_of(const GlmState *s, uint8_t *pool)
{
    return (LmKvView){
        .pool = pool, .page_table = s->page_table, .page_table_stride = s->page_table_stride,
        .sequence_count = s->sequence_count, .pool_page_count = s->pool_page_count, .access_error = s->base.kv_error
    };
}

static inline void glm_bind_layer_mode(
    const GlmState *s,
    const SparkStageRunnerStep *step,
    const GlmWave *w,
    uint32_t layer,
    GlmBuffers *b)
{
    const GlmConfig *c = s->cfg;
    b->cache_shard = (LmKvShardView){b->cache, s->shard};
    if (step->tree != 0u) {
        b->slots = step->slots + w->first;
        b->fork_positions = step->fork_positions + w->first;
        b->slot_offsets = step->slot_offsets + w->first;
    }

    if (w->gather != 0u) {
        b->kv_gather_latent_pack = s->latent_pack;
        b->kv_gather_latent_tail = s->latent_pool + s->tail_slot * glm_slot_bytes(c);
        b->kv_select_local = s->select_local;
        b->kv_select_candidates = s->select_candidates;
        b->kv_select_keep = w->select_keep;
        b->kv_select_rows = w->select_rows;
        b->kv_gather_sequences = s->plan;
        b->kv_gather_offset = s->plan + s->base.slots;
        b->kv_gather_old_bound = s->plan + 2u * s->base.slots;
        b->kv_gather_rows_zero = s->rows_zero;
        b->kv_gather_context_word = s->plan + 3u * s->base.slots + 1u;
        b->kv_gather_digest = s->digest;
        b->kv_gather_old_keys = (uint32_t)w->latent.keys;
        b->cache_gathered = (LmKvView){
            .pool = s->latent_pool, .page_table = s->latent_remap, .page_table_stride = s->max_positions,
            .sequence_count = 1u, .pool_page_count = (uint32_t)(s->tail_slot + s->base.max_rows),
            .access_error = s->base.kv_error
        };
        return;
    }
    uint32_t ru = glm_shard_indexing(c, layer, w->context) != 0u ? w->indexing_units : w->query_units;
    b->shard_send_bf16 = s->shard_send;
    b->shard_candidate_offset = w->candidate_offset;
    b->shard_received_bf16 = s->shard_received;
    b->shard_rank_stride_bytes = (uint64_t)ru * glm_unit_bytes(c);
    b->shard_partials = s->shard_partials;
    b->shard_partials_received = s->shard_partials_received;
    b->shard_partial_stride = (uint64_t)w->partial_units * (glm_unit_bytes(c) / 4u);
    b->shard_split_done = s->shard_split_done;
    b->shard_split_done_count = s->shard_split_done_count;
    b->shard_coop_floats = s->shard_coop_floats;
    b->index_bitmaps = s->index_bitmaps;
    b->index_bitmap_words = LmIndexSelectBitmapWords(s->max_positions);
    b->index_bitmap_rows = s->scatter_rows;
    b->index_error = s->base.kv_error;
}

static inline void glm_bind_layer(const GlmState *s, GlmFrame *f, uint32_t layer)
{
    const GlmConfig *c = s->cfg;
    const GlmWave *w = &f->wave;
    const GlmLayer *lw = &s->layers[layer];
    uint32_t D = s->base.tp_degree, H = s->heads, ei = c->expert_inter / D, di = c->dense_inter / D, ord = w->ordered;
    f->b = (GlmBuffers){
        .cfg = c, .stream = f->stream, .rows = w->rows, .sms = f->step->multiprocessors,
        .tp_degree = D, .tp_rank = s->base.tp_rank, .row_exact = w->exact, .attn_heads = H,
        .q_b_rows = H * glm_query_head(c), .attn_output_columns = H * c->value,
        .dense_gate_up_rows = 2u * di, .dense_intermediate = di,
        .expert_w1_rows = 2u * ei, .expert_intermediate = ei, .shared_gate_up_rows = 2u * ei, .shared_intermediate = ei,
        .weights = lw, .rope_table = s->rope_table, .hidden_bf16 = f->hidden, .route_fault = s->route_fault,
        .cache = glm_view_of(s, s->kv_pool + (uint64_t)layer * s->kv_layer_stride),
        .sequence_of_row = f->slots, .context_length = s->context_lengths, .positions = f->positions,
        .row_positions = f->positions, .selected_position_count = c->selected, .single_sequence_rows = ord,
        .prefill_table_blocks = ord ? glm_prefill_blocks(w->rows) : 0u,
        .prefill_block_table = ord ? s->block_table : 0,
        .selection_floats = (uint64_t)s->selection_rows * s->max_positions,
        .prefill_union_entries = s->union_entries, .topk_scratch_entries = s->topk_entries, .kv_shard = s->shard
    };
    memcpy(&f->b.residual_bf16, &s->residual, GLM_BOUND_PTRS * sizeof(void *));
    if (lw->index_ordinal != UINT32_MAX)
        f->b.index_cache = glm_view_of(s, s->index_pool + (uint64_t)lw->index_ordinal * s->index_layer_stride);
    f->b.index_shard = (LmKvShardView){f->b.index_cache, s->shard};
    glm_bind_layer_mode(s, f->step, w, layer, &f->b);
}

static inline void glm_init_spec(GlmState *s, const GlmConfig *c)
{
    s->cfg = c;
    s->spec = (SparkGpuStageSpec){
        .tag = c->tag, .report_tag = c->report_tag, .cfg = c, .tp_degree = c->tp_degree,
        .hidden = c->hidden, .vocab = c->vocab, .layers = c->layers, .epsilon = c->rms_epsilon,
        .state_bytes = (uint32_t)sizeof(GlmState),
        .plan = glm_plan, .arrange = glm_arrange, .upload = glm_upload, .release = glm_release
    };
    s->base.spec = &s->spec;
}

static inline uint32_t glm_open_req_ok(const GlmConfig *c, const SparkStageRunnerConfiguration *cf)
{
    if (!cf || cf->stage_count != 1u || cf->tp_degree != c->tp_degree)
        return 0u;
    if (!cf->max_input_row_count || cf->max_input_row_count % c->tp_degree != 0u)
        return 0u;
    return (uint32_t)(cf->state_budget_bytes != 0u && cf->kv_pages_per_sequence != 0u);
}

static inline void glm_fill_geometry(GlmState *s, SparkStageRunnerModelGeometry *g)
{
    const GlmConfig *c = s->cfg;
    const SparkGlm52StagePackEntry *em = glm_find_entry(s, SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING,
        SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
    const SparkGlm52StagePackEntry *nm = glm_find_entry(s, SPARK_GLM52_STAGEPACK_TENSOR_FINAL_NORM,
        SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
    const SparkGlm52StagePackEntry *hd = glm_find_entry(s, SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD,
        SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
    for (uint32_t l = c->first_routed; l < c->layers; ++l) {
        s->w1_offset[l] = glm_find_entry(s, SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE, l)->payload_offset;
        s->w2_offset[l] = glm_find_entry(s, SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN, l)->payload_offset;
    }
    *g = (SparkStageRunnerModelGeometry){
        .hidden = c->hidden, .vocab = c->vocab, .total_layers = c->layers, .layer_count = c->layers,
        .rms_epsilon = c->rms_epsilon, .pack_bytes = s->file_bytes,
        .embed_offset = em->payload_offset, .embed_bytes = em->payload_bytes, .embed_rows = em->rows,
        .head_norm_offset = nm->payload_offset, .head_norm_bytes = nm->payload_bytes,
        .head_offset = hd->payload_offset, .head_bytes = hd->payload_bytes, .head_rows = hd->rows,
        .head_prenormed = 1u, .kv_layer_count = c->layers,
        .kv_layer_page_bytes = (uint64_t)GLM_PAGE_SLOTS * glm_slot_bytes(c),
        .kv_second_layer_count = c->index_layers, .kv_second_layer_page_bytes = glm_index_page_bytes(c),
        .kv_shard = s->shard, .tree_verify = 1u, .tree_slot_grain = s->shard.degree * s->shard.grain,
        .experts = c->experts, .top_k = c->top_k,
        .sparse_context_threshold = c->index_layers != 0u ? c->selected : 0u,
        .expert_w1_offset = s->w1_offset, .expert_w2_offset = s->w2_offset
    };
}

static inline SparkStatus glm_open_with(
    const GlmConfig *c,
    const SparkStageRunnerModelOpen *req,
    void **model_out,
    SparkStageRunnerModelGeometry *g)
{
    if (!req || !req->services || !model_out || !g)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const SparkStageRunnerConfiguration *cf = req->configuration;
    if (glm_open_req_ok(c, cf) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    GlmState *s = (GlmState *)calloc(1u, sizeof(*s));
    if (!s)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    glm_init_spec(s, c);
    s->base.services = req->services;
    s->base.tp_degree = cf->tp_degree;
    s->base.tp_rank = cf->tp_rank;
    s->base.max_rows = cf->max_input_row_count;
    s->base.slots = cf->resident_sequence_capacity > cf->max_active_sequence_count
        ? cf->resident_sequence_capacity : cf->max_active_sequence_count;
    for (uint32_t l = 0u; l < c->layers; ++l)
        s->tap_output[l] = -1;
    s->heads = c->heads / s->base.tp_degree;
    s->scatter_rows = s->base.max_rows < GLM_SCATTER_ROWS ? s->base.max_rows : GLM_SCATTER_ROWS;
    s->max_positions = cf->kv_pages_per_sequence * GLM_PAGE_SLOTS;
    s->shard = (SparkKvShard){s->base.tp_degree, s->base.tp_rank, 1u};
    uint32_t w1s = glm_stream_w1_rows(c);
    uint32_t below = s->base.max_rows < w1s ? s->base.max_rows : w1s - 1u;
    bool cap_bad = (uint64_t)cf->kv_pages_per_sequence * GLM_PAGE_SLOTS > c->max_positions ||
        (uint64_t)below * c->top_k > (uint64_t)LM_SKINNY_GROUPED_MAX_MEAN_ROWS * c->experts;
    if (cap_bad || s->heads != GLM_PREFILL_HEADS || !SparkKvShardValid(s->shard, GLM_PAGE_SLOTS)) {
        free(s);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkStatus st = glm_pack_read(s, cf->rank_pack_path);
    if (st == SPARK_STATUS_OK)
        st = glm_size(s);
    if (st == SPARK_STATUS_OK && s->base.arena_bytes > cf->state_budget_bytes)
        st = SPARK_STATUS_CAPACITY_EXCEEDED;
    if (st != SPARK_STATUS_OK) {
        free(s);
        return st;
    }
    glm_fill_geometry(s, g);
    *model_out = s;
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_manifest_check(void *m, const struct SparkWeightdManifest *mf)
{
    const GlmState *s = (const GlmState *)m;
    return spw_manifest_check(s->entries, s->entry_count,
        SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE, SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN, mf);
}

static inline SparkStatus glm_bind_linear(
    const GlmConfig *c,
    GlmLayer *l,
    SparkWeightdLazyPack *lp,
    const SparkGlm52StagePackEntry *e,
    int8_t idx)
{
    const void *p = 0;
    const void *sc = 0;
    uint32_t scaled = glm_linear_scaled(c);
    if (idx < 0 || idx >= 10 || !l)
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    if (e->weight_codec != c->linear_codec || (uint32_t)(e->scale_bytes != 0u) != scaled)
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    if (SparkWeightdLazyPackSlice(lp, e->payload_offset, e->payload_bytes, &p) != SPARK_STATUS_OK || !p)
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    if (scaled && (SparkWeightdLazyPackSlice(lp, e->scale_offset, e->scale_bytes, &sc) !=
        SPARK_STATUS_OK || !sc))
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    GlmLinearWeight w = {(const uint8_t *)p, (const float *)sc};
    memcpy((char *)&l->q_a + (size_t)idx * sizeof(w), &w, sizeof(w));
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_bind_entry(GlmState *s, SparkWeightdLazyPack *lp, const SparkGlm52StagePackEntry *e)
{
    static const int8_t kLin[30] = {
        -1, -1, -1, -1, 0, -1, 1, 2, -1, -1, -1, 3, -1, 4, 5,
        -1, -1, -1, 6, 7, -1, -1, -1, -1, 8, 9, -1, -1, -1, -1
    };
    static const int8_t kPtr[30] = {
        -1, -2, -1, 0, -1, 1, -1, -1, 2, 3, 4, -1, 5, -1, -1,
        6, 7, 8, -1, -1, 9, 14, -1, -1, -1, -1, 10, 11, 12, 13
    };
    uint32_t k = e->tensor_kind;
    GlmLayer *l = e->layer_index != SPARK_GLM52_STAGEPACK_GLOBAL_LAYER ? &s->layers[e->layer_index] : 0;
    if (k == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE) {
        l->up_gate_payload = e->payload_offset;
        l->up_gate_scale = e->scale_offset;
        return SPARK_STATUS_OK;
    }
    if (k == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN) {
        l->down_payload = e->payload_offset;
        l->down_scale = e->scale_offset;
        return SPARK_STATUS_OK;
    }
    if (k == SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING || k == SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD)
        return SPARK_STATUS_OK;
    if (k >= 30u)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    if (SparkGlm52StagePackKindIsLinear(k) != 0u)
        return glm_bind_linear(s->cfg, l, lp, e, kLin[k]);
    const void *p = 0;
    if (SparkWeightdLazyPackSlice(lp, e->payload_offset, e->payload_bytes, &p) != SPARK_STATUS_OK || !p)
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    if (kPtr[k] == -2) {
        s->final_norm = (const uint16_t *)p;
        return SPARK_STATUS_OK;
    }
    if (kPtr[k] < 0 || kPtr[k] >= 15 || !l)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    memcpy((char *)&l->attn_norm + (size_t)kPtr[k] * sizeof(p), &p, sizeof(p));
    return SPARK_STATUS_OK;
}

static inline SparkStatus glm_bind(void *m, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *g)
{
    GlmState *s = (GlmState *)m;
    (void)g;
    for (uint32_t i = 0u; i < s->entry_count; ++i) {
        SparkStatus st = glm_bind_entry(s, lp, &s->entries[i]);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return SparkGpuStageAllocate(&s->spec, s);
}

static inline uint32_t glm_kv_valid(const GlmState *s, const SparkStageRunnerKv *kv)
{
    const GlmConfig *c = s->cfg;
    uint64_t lpb = (uint64_t)GLM_PAGE_SLOTS * glm_slot_bytes(c);
    if (!kv || !kv->pool || !kv->page_table || !kv->pool_page_count)
        return 0u;
    if (!kv->sequence_count || kv->sequence_count > s->base.slots || !s->shard.degree)
        return 0u;
    if (kv->page_table_stride < s->max_positions / GLM_PAGE_SLOTS || kv->layer_count != c->layers)
        return 0u;
    if (kv->layer_page_bytes != lpb || kv->layer_stride_bytes != lpb / s->base.tp_degree)
        return 0u;
    if (!kv->second_pool || kv->second_layer_count != c->index_layers ||
        kv->second_layer_page_bytes != glm_index_page_bytes(c))
        return 0u;
    if (kv->second_layer_stride_bytes < (uint64_t)kv->pool_page_count * (glm_index_page_bytes(c) / s->shard.degree))
        return 0u;
    return (uint32_t)(kv->context_shard.degree == s->shard.degree && kv->context_shard.rank == s->shard.rank &&
        kv->context_shard.grain == s->shard.grain);
}

static inline SparkStatus glm_attach_kv(void *m, const SparkStageRunnerKv *kv)
{
    GlmState *s = (GlmState *)m;
    if (glm_kv_valid(s, kv) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    s->kv_pool = kv->pool;
    s->kv_layer_stride = kv->layer_stride_bytes;
    s->index_pool = kv->second_pool;
    s->index_layer_stride = kv->second_layer_stride_bytes;
    s->page_table = kv->page_table;
    s->page_table_stride = kv->page_table_stride;
    s->pool_page_count = kv->pool_page_count;
    s->sequence_count = kv->sequence_count;
    s->base.kv_attached = 1u;
    return SPARK_STATUS_OK;
}
