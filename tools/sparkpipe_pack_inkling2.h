#pragma once

typedef struct SpInk2Cfg
{
    uint32_t hidden, layers, vocab, unpadded_vocab, heads, kv_heads, head_dim;
    uint32_t d_rel, rel_extent, sliding_window, sconv_kernel, attn_res_block;
    uint32_t experts, top_k, inter, loop_start, loop_end, loop_passes, gate_rank, default_tp;
    uint64_t local_mask;
    char default_name[32];
} SpInk2Cfg;

static const SpTensorMeta *SpInk2Need(const SpCheckpoint *ckpt, const char *name, uint64_t expect_bytes)
{
    const SpTensorMeta *tm = SpFindTensor(ckpt, name);
    if (tm == 0)
    {
        fprintf(stderr, "sparkpipe_pack pack-inkling2: missing tensor %s\n", name);
        return 0;
    }
    if (expect_bytes != 0u && (tm->data_end - tm->data_begin) != expect_bytes)
    {
        fprintf(stderr, "sparkpipe_pack pack-inkling2: tensor %s bytes=%llu expected=%llu\n",
            name, (unsigned long long)(tm->data_end - tm->data_begin), (unsigned long long)expect_bytes);
        return 0;
    }
    return tm;
}

static bool SpInk2ParseConfig(const char *source_dir, SpInk2Cfg *c)
{
    char path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root, tc, arr, lp, tok;
    uint64_t u = 0u;
    uint32_t i, n;
    memset(c, 0, sizeof(*c));
    c->head_dim = 128u; c->d_rel = 16u; c->rel_extent = 1024u;
    c->sliding_window = 1024u; c->sconv_kernel = 4u; c->attn_res_block = 6u; c->loop_passes = 1u;
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    tc = SparkJsonFindObjectMember(&doc, root, "text_config");
    if (tc < 0) tc = root;
    SpR1JsonU32(&doc, tc, "hidden_size", &c->hidden);
    SpR1JsonU32(&doc, tc, "num_hidden_layers", &c->layers);
    SpR1JsonU32(&doc, tc, "vocab_size", &c->vocab);
    SpR1JsonU32(&doc, tc, "unpadded_vocab_size", &c->unpadded_vocab);
    SpR1JsonU32(&doc, tc, "num_attention_heads", &c->heads);
    SpR1JsonU32(&doc, tc, "num_key_value_heads", &c->kv_heads);
    SpR1JsonU32(&doc, tc, "head_dim", &c->head_dim);
    SpR1JsonU32(&doc, tc, "d_rel", &c->d_rel);
    SpR1JsonU32(&doc, tc, "rel_extent", &c->rel_extent);
    SpR1JsonU32(&doc, tc, "sliding_window_size", &c->sliding_window);
    SpR1JsonU32(&doc, tc, "sconv_kernel_size", &c->sconv_kernel);
    SpR1JsonU32(&doc, tc, "n_layers_per_attn_res_block", &c->attn_res_block);
    SpR1JsonU32(&doc, tc, "n_routed_experts", &c->experts);
    SpR1JsonU32(&doc, tc, "num_experts_per_tok", &c->top_k);
    SpR1JsonU32(&doc, tc, "intermediate_size", &c->inter);
    arr = SparkJsonFindObjectMember(&doc, tc, "local_layer_ids");
    if (arr >= 0)
    {
        n = SparkJsonGetArrayElementCount(&doc, arr);
        for (i = 0u; i < n; ++i)
        {
            tok = SparkJsonGetArrayElement(&doc, arr, i);
            if (SparkJsonGetUInt64(&doc, tok, &u) == SPARK_STATUS_OK && u < 64u)
                c->local_mask |= (1ull << (uint32_t)u);
        }
    }
    else if (c->attn_res_block > 0u)
    {
        for (i = 0u; i < c->layers && i < 64u; ++i)
            if ((i % c->attn_res_block) != c->attn_res_block - 1u) c->local_mask |= (1ull << i);
    }
    lp = SparkJsonFindObjectMember(&doc, tc, "loop_config");
    if (lp >= 0)
    {
        SpR1JsonU32(&doc, lp, "core_start", &c->loop_start);
        SpR1JsonU32(&doc, lp, "core_end", &c->loop_end);
        SpR1JsonU32(&doc, lp, "num_passes", &c->loop_passes);
        SpR1JsonU32(&doc, lp, "gate_rank", &c->gate_rank);
        snprintf(c->default_name, sizeof(c->default_name), "inkling2_mini");
        c->default_tp = 1u;
    }
    else
    {
        snprintf(c->default_name, sizeof(c->default_name), "inkling2_small");
        c->default_tp = 16u;
    }
    if (c->unpadded_vocab == 0u) c->unpadded_vocab = c->vocab;
    SparkJsonDocumentDestroy(&doc);
    return c->hidden > 0u && c->layers > 0u && c->layers <= 64u && c->vocab > 0u &&
           c->heads > 0u && c->kv_heads > 0u && c->experts > 0u && c->inter > 0u;
}

static bool SpInk2EmitBf16RowSlice(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t total_rows, uint32_t cols, uint32_t r0, uint32_t nrows)
{
    const SpTensorMeta *tm = SpInk2Need(ckpt, src, 0u);
    const uint8_t *raw;
    uint32_t sh[2] = { nrows, cols }, r, c;
    if (tm == 0 || SpR1Elems(tm) != (uint64_t)total_rows * cols || r0 + nrows > total_rows) return false;
    raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    if (tm->dtype == SP_DTYPE_BF16)
    {
        const size_t bytes = (size_t)nrows * cols * sizeof(uint16_t);
        return SpWriterAppendEntry(w, dst, "bf16", sh, 2u, raw + (size_t)r0 * cols * sizeof(uint16_t), bytes, false, 0.0f);
    }
    {
        uint16_t *buf = (uint16_t *)malloc((size_t)nrows * cols * sizeof(uint16_t));
        bool ok;
        if (buf == 0) return false;
        for (r = 0u; r < nrows; ++r)
            for (c = 0u; c < cols; ++c)
                buf[(size_t)r * cols + c] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)(r0 + r) * cols + c));
        ok = SpWriterAppendEntry(w, dst, "bf16", sh, 2u, buf, (size_t)nrows * cols * sizeof(uint16_t), false, 0.0f);
        free(buf);
        return ok;
    }
}

static bool SpInk2EmitF32ColSlice(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t rows, uint32_t total_cols, uint32_t c0, uint32_t ncols)
{
    const SpTensorMeta *tm = SpInk2Need(ckpt, src, 0u);
    const uint8_t *raw;
    float *buf;
    uint32_t sh[2] = { rows, ncols }, r, c;
    bool ok;
    if (tm == 0 || SpR1Elems(tm) != (uint64_t)rows * total_cols || c0 + ncols > total_cols) return false;
    raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    buf = (float *)malloc((size_t)rows * ncols * sizeof(float));
    if (buf == 0) return false;
    for (r = 0u; r < rows; ++r)
        for (c = 0u; c < ncols; ++c)
            buf[(size_t)r * ncols + c] = SpLoadElementF32(raw, tm->dtype, (size_t)r * total_cols + c0 + c);
    ok = SpWriterAppendEntry(w, dst, "f32", sh, 2u, buf, (size_t)rows * ncols * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpInk2EmitRelProjT(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t d_rel, uint32_t rel_extent)
{
    const SpTensorMeta *tm = SpInk2Need(ckpt, src, 0u);
    const uint8_t *raw;
    float *buf;
    uint32_t sh[2] = { rel_extent, d_rel }, r, c;
    bool ok;
    if (tm == 0 || SpR1Elems(tm) != (uint64_t)d_rel * rel_extent) return false;
    raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    buf = (float *)malloc((size_t)rel_extent * d_rel * sizeof(float));
    if (buf == 0) return false;
    for (r = 0u; r < d_rel; ++r)
        for (c = 0u; c < rel_extent; ++c)
            buf[(size_t)c * d_rel + r] = SpLoadElementF32(raw, tm->dtype, (size_t)r * rel_extent + c);
    ok = SpWriterAppendEntry(w, dst, "f32", sh, 2u, buf, (size_t)rel_extent * d_rel * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpInk2DeinterleaveAppend(SpRankWriter *w, const uint8_t *src_base, const char *dst1, const char *dst3,
    uint32_t local_e, uint32_t inter, uint64_t row_bytes, const float *gs)
{
    const uint64_t gs_b = gs != 0 ? (uint64_t)local_e * sizeof(float) : 0u;
    const uint64_t body_b = (uint64_t)local_e * inter * row_bytes;
    const uint64_t tot_b = gs_b + body_b;
    const uint64_t src_e_b = (uint64_t)(2u * inter) * row_bytes;
    uint8_t *b1 = (uint8_t *)malloc((size_t)tot_b);
    uint8_t *b3 = (uint8_t *)malloc((size_t)tot_b);
    uint32_t sh3[3] = { local_e, inter, (uint32_t)row_bytes };
    uint32_t sh1[1] = { (uint32_t)tot_b };
    uint32_t e, i;
    bool ok;
    if (b1 == 0 || b3 == 0) { free(b1); free(b3); return false; }
    if (gs != 0)
    {
        memcpy(b1, gs, (size_t)gs_b);
        memcpy(b3, gs, (size_t)gs_b);
    }
    for (e = 0u; e < local_e; ++e)
    {
        const uint8_t *se = src_base + (uint64_t)e * src_e_b;
        uint8_t *d1 = b1 + gs_b + (uint64_t)e * inter * row_bytes;
        uint8_t *d3 = b3 + gs_b + (uint64_t)e * inter * row_bytes;
        for (i = 0u; i < inter; ++i)
        {
            memcpy(d1 + (uint64_t)i * row_bytes, se + (uint64_t)(2u * i) * row_bytes, (size_t)row_bytes);
            memcpy(d3 + (uint64_t)i * row_bytes, se + (uint64_t)(2u * i + 1u) * row_bytes, (size_t)row_bytes);
        }
    }
    ok = SpWriterAppendEntry(w, dst1, "u8", gs != 0 ? sh1 : sh3, gs != 0 ? 1u : 3u, b1, (size_t)tot_b, false, 0.0f) &&
         SpWriterAppendEntry(w, dst3, "u8", gs != 0 ? sh1 : sh3, gs != 0 ? 1u : 3u, b3, (size_t)tot_b, false, 0.0f);
    free(b1); free(b3);
    return ok;
}

static bool SpInk2EmitNvfp4ScBlob(SpRankWriter *w, const uint8_t *sc_base, const float *gs, const char *dst,
    uint32_t local_e, uint64_t one_sc_b)
{
    const uint64_t gs_b = (uint64_t)local_e * sizeof(float);
    const uint64_t tot_b = gs_b + (uint64_t)local_e * one_sc_b;
    uint32_t sh1[1] = { (uint32_t)tot_b };
    uint8_t *buf = (uint8_t *)malloc((size_t)tot_b);
    bool ok;
    if (buf == 0) return false;
    memcpy(buf, gs, (size_t)gs_b);
    memcpy(buf + gs_b, sc_base, (size_t)((uint64_t)local_e * one_sc_b));
    ok = SpWriterAppendEntry(w, dst, "u8", sh1, 1u, buf, (size_t)tot_b, false, 0.0f);
    free(buf);
    return ok;
}

static bool SpInk2LoadGlobalScales(const SpCheckpoint *ckpt, const char *amax_name, const char *den_name,
    uint32_t experts, uint32_t exp0, uint32_t local_e, float *gs_out)
{
    const SpTensorMeta *ta = SpInk2Need(ckpt, amax_name, (uint64_t)experts * sizeof(float));
    const SpTensorMeta *td = SpInk2Need(ckpt, den_name, sizeof(float));
    float den;
    uint32_t i;
    if (ta == 0 || td == 0) return false;
    den = SpLoadElementF32(ckpt->shards[td->shard_index].base + td->data_begin, td->dtype, 0u);
    if (!(den > 0.0f)) return false;
    for (i = 0u; i < local_e; ++i)
        gs_out[i] = SpLoadElementF32(ckpt->shards[ta->shard_index].base + ta->data_begin, ta->dtype, (size_t)(exp0 + i)) / den;
    return true;
}

static bool SpInk2EmitExperts(SpRankWriter *w, const SpCheckpoint *ckpt, const SpInk2Cfg *c, uint32_t l,
    uint32_t rank, uint32_t tp, uint64_t *mxfp8_mask)
{
    const uint32_t H = c->hidden, I = c->inter, E = c->experts, local_e = E / tp, exp0 = rank * local_e;
    char sn[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d3[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const SpTensorMeta *tw13, *ts13, *tw2, *ts2;
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w13_weight", l);
    tw13 = SpInk2Need(ckpt, sn, 0u);
    if (tw13 == 0) return false;
    if (tw13->dtype == SP_DTYPE_F8_E4M3)
    {
        const uint64_t w13_eb = (uint64_t)(2u * I) * H, s13_eb = (uint64_t)(2u * I) * (H / 32u);
        const uint64_t w2_eb = (uint64_t)H * I, s2_eb = (uint64_t)H * (I / 32u);
        uint32_t sh_w2[3] = { local_e, H, I }, sh_s2[3] = { local_e, H, I / 32u };
        *mxfp8_mask |= (1ull << l);
        if ((tw13->data_end - tw13->data_begin) != (uint64_t)E * w13_eb) return false;
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w13_weight_scale", l);
        ts13 = SpInk2Need(ckpt, sn, (uint64_t)E * s13_eb);
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight", l);
        tw2 = SpInk2Need(ckpt, sn, (uint64_t)E * w2_eb);
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight_scale", l);
        ts2 = SpInk2Need(ckpt, sn, (uint64_t)E * s2_eb);
        if (ts13 == 0 || tw2 == 0 || ts2 == 0) return false;
        snprintf(d1, sizeof(d1), "layers.%u.mlp.w1", l); snprintf(d3, sizeof(d3), "layers.%u.mlp.w3", l);
        if (!SpInk2DeinterleaveAppend(w, ckpt->shards[tw13->shard_index].base + tw13->data_begin + (uint64_t)exp0 * w13_eb, d1, d3, local_e, I, H, 0)) return false;
        snprintf(d1, sizeof(d1), "layers.%u.mlp.w1_scale", l); snprintf(d3, sizeof(d3), "layers.%u.mlp.w3_scale", l);
        if (!SpInk2DeinterleaveAppend(w, ckpt->shards[ts13->shard_index].base + ts13->data_begin + (uint64_t)exp0 * s13_eb, d1, d3, local_e, I, H / 32u, 0)) return false;
        snprintf(d1, sizeof(d1), "layers.%u.mlp.w2", l); snprintf(d3, sizeof(d3), "layers.%u.mlp.w2_scale", l);
        return SpWriterAppendEntry(w, d1, "u8", sh_w2, 3u, ckpt->shards[tw2->shard_index].base + tw2->data_begin + (uint64_t)exp0 * w2_eb, (size_t)((uint64_t)local_e * w2_eb), false, 0.0f) &&
               SpWriterAppendEntry(w, d3, "u8", sh_s2, 3u, ckpt->shards[ts2->shard_index].base + ts2->data_begin + (uint64_t)exp0 * s2_eb, (size_t)((uint64_t)local_e * s2_eb), false, 0.0f);
    }
    if (tw13->dtype == SP_DTYPE_U8)
    {
        const uint64_t w13_eb = (uint64_t)(2u * I) * (H / 2u), s13_eb = (uint64_t)(2u * I) * (H / 16u);
        const uint64_t w2_eb = (uint64_t)H * (I / 2u), s2_eb = (uint64_t)H * (I / 16u);
        uint32_t sh_w2[3] = { local_e, H, I / 2u };
        float *gs13 = (float *)malloc((size_t)local_e * sizeof(float));
        float *gs2 = (float *)malloc((size_t)local_e * sizeof(float));
        bool ok = (gs13 != 0 && gs2 != 0 && (tw13->data_end - tw13->data_begin) == (uint64_t)E * w13_eb);
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w13_weight_scale", l);
        ts13 = ok ? SpInk2Need(ckpt, sn, (uint64_t)E * s13_eb) : 0;
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight", l);
        tw2 = ok ? SpInk2Need(ckpt, sn, (uint64_t)E * w2_eb) : 0;
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight_scale", l);
        ts2 = ok ? SpInk2Need(ckpt, sn, (uint64_t)E * s2_eb) : 0;
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w13_weight_amax", l);
        snprintf(s2, sizeof(s2), "model.llm.layers.%u.mlp.experts.w13_weight_outer_scale_denominator", l);
        ok = ok && ts13 != 0 && tw2 != 0 && ts2 != 0 && SpInk2LoadGlobalScales(ckpt, sn, s2, E, exp0, local_e, gs13);
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight_amax", l);
        snprintf(s2, sizeof(s2), "model.llm.layers.%u.mlp.experts.w2_weight_outer_scale_denominator", l);
        ok = ok && SpInk2LoadGlobalScales(ckpt, sn, s2, E, exp0, local_e, gs2);
        snprintf(d1, sizeof(d1), "layers.%u.mlp.w1", l); snprintf(d3, sizeof(d3), "layers.%u.mlp.w3", l);
        ok = ok && SpInk2DeinterleaveAppend(w, ckpt->shards[tw13->shard_index].base + tw13->data_begin + (uint64_t)exp0 * w13_eb, d1, d3, local_e, I, H / 2u, 0);
        snprintf(d1, sizeof(d1), "layers.%u.mlp.w1_scale", l); snprintf(d3, sizeof(d3), "layers.%u.mlp.w3_scale", l);
        ok = ok && SpInk2DeinterleaveAppend(w, ckpt->shards[ts13->shard_index].base + ts13->data_begin + (uint64_t)exp0 * s13_eb, d1, d3, local_e, I, H / 16u, gs13);
        snprintf(d1, sizeof(d1), "layers.%u.mlp.w2", l); snprintf(d3, sizeof(d3), "layers.%u.mlp.w2_scale", l);
        ok = ok && SpWriterAppendEntry(w, d1, "u8", sh_w2, 3u, ckpt->shards[tw2->shard_index].base + tw2->data_begin + (uint64_t)exp0 * w2_eb, (size_t)((uint64_t)local_e * w2_eb), false, 0.0f) &&
             SpInk2EmitNvfp4ScBlob(w, ckpt->shards[ts2->shard_index].base + ts2->data_begin + (uint64_t)exp0 * s2_eb, gs2, d3, local_e, s2_eb);
        free(gs13); free(gs2);
        return ok;
    }
    fprintf(stderr, "sparkpipe_pack pack-inkling2: unsupported expert dtype %s on layer %u\n", SpSrcDtypeName(tw13->dtype), l);
    return false;
}

static bool SpInk2EmitLoopMsgs(SpRankWriter *w, const SpCheckpoint *ckpt, const SpInk2Cfg *c)
{
    const uint32_t nl = c->loop_end - c->loop_start, H = c->hidden, qcnt = 4u;
    const SpTensorMeta *tqm = SpInk2Need(ckpt, "model.llm.middle_cycle_cross_pass_queries", 0u);
    const SpTensorMeta *tkv = SpInk2Need(ckpt, "model.llm.middle_cycle_cross_pass_kv_queries", 0u);
    float *buf;
    uint32_t sh[3] = { nl, qcnt, H }, i, j;
    bool ok;
    if (tqm == 0 || tkv == 0 || SpR1Elems(tqm) != (uint64_t)2u * nl * H || SpR1Elems(tkv) != (uint64_t)2u * nl * H) return false;
    buf = (float *)malloc((size_t)nl * qcnt * H * sizeof(float));
    if (buf == 0) return false;
    for (i = 0u; i < nl; ++i)
    {
        const uint8_t *rqm = ckpt->shards[tqm->shard_index].base + tqm->data_begin;
        const uint8_t *rkv = ckpt->shards[tkv->shard_index].base + tkv->data_begin;
        float *dst = buf + (size_t)i * qcnt * H;
        for (j = 0u; j < H; ++j)
        {
            dst[j] = SpLoadElementF32(rqm, tqm->dtype, (size_t)(2u * i) * H + j);
            dst[H + j] = SpLoadElementF32(rkv, tkv->dtype, (size_t)(2u * i) * H + j);
            dst[2u * H + j] = SpLoadElementF32(rkv, tkv->dtype, (size_t)(2u * i + 1u) * H + j);
            dst[3u * H + j] = SpLoadElementF32(rqm, tqm->dtype, (size_t)(2u * i + 1u) * H + j);
        }
    }
    ok = SpWriterAppendEntry(w, "loop.message_queries", "f32", sh, 3u, buf, (size_t)nl * qcnt * H * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpInk2EmitLayer(SpRankWriter *w, const SpCheckpoint *ckpt, const SpInk2Cfg *c, uint32_t l,
    uint32_t rank, uint32_t tp, uint64_t *mxfp8_mask)
{
    const uint32_t H = c->hidden, hd = c->head_dim, dr = c->d_rel, kc = c->sconv_kernel;
    const uint32_t lh = c->heads / tp, qh0 = rank * lh, lqw = lh * hd, lrw = lh * dr;
    const uint32_t lkvh = tp >= c->kv_heads ? 1u : (c->kv_heads / tp);
    const uint32_t kvh0 = tp >= c->kv_heads ? (rank / (tp / c->kv_heads)) : (rank * lkvh);
    const uint32_t lkvw = lkvh * hd, kvw = c->kv_heads * hd, qw = c->heads * hd, rw = c->heads * dr;
    const bool is_full = ((c->local_mask >> l) & 1ull) == 0ull;
    const bool is_loop = c->loop_passes > 1u && l >= c->loop_start && l < c->loop_end;
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    if (l > 0u)
    {
        snprintf(sn, sizeof(sn), "model.llm.attn_res.attn_queries.%u", l - 1u);
        snprintf(dn, sizeof(dn), "layers.%u.attn_res.attn_query", l);
        ok = ok && SpR1EmitF32(w, ckpt, sn, dn, (is_full ? 3u : 1u) * H, 0u, is_full ? 3u : H, is_full ? H : 0u);
    }
    snprintf(sn, sizeof(sn), "model.llm.attn_res.mlp_queries.%u", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn_res.mlp_query", l);
    ok = ok && SpR1EmitF32(w, ckpt, sn, dn, H, 0u, H, 0u);
    if (is_full)
    {
        static const char *const kInNorms[3] = { "q_input_norm", "k_input_norm", "v_input_norm" };
        uint32_t ni;
        for (ni = 0u; ok && ni < 3u; ++ni)
        {
            snprintf(sn, sizeof(sn), "model.llm.layers.%u.%s.weight", l, kInNorms[ni]);
            snprintf(dn, sizeof(dn), "layers.%u.%s", l, kInNorms[ni]);
            ok = SpR1EmitF32(w, ckpt, sn, dn, H, 0u, H, 0u);
        }
    }
    else
    {
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn_norm.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.attn_norm", l);
        ok = ok && SpR1EmitF32(w, ckpt, sn, dn, H, 0u, H, 0u);
    }
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp_norm.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mlp_norm", l);
    ok = ok && SpR1EmitF32(w, ckpt, sn, dn, H, 0u, H, 0u);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wq_du.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.q_proj", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, qw, H, qh0 * hd, lqw);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wk_dv.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.k_proj", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, kvw, H, kvh0 * hd, lkvw);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wv_dv.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.v_proj", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, kvw, H, kvh0 * hd, lkvw);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wr_du.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.r_proj", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, rw, H, qh0 * dr, lrw);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.gate_attn.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.gate_attn", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, qw, H, qh0 * hd, lqw);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.attn_sink_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.sink_proj", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, c->heads, H, qh0, lh);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wo_ud.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.o_proj", l);
    ok = ok && SpR1EmitBf16Cols(w, ckpt, sn, dn, H, qw, qh0 * hd, lqw);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.q_l2_clip.scale", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.q_clip_scale", l);
    ok = ok && SpR1EmitF32(w, ckpt, sn, dn, qw, qh0 * hd, lh, hd);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.rel_l2_clip.scale", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.rel_clip_scale", l);
    ok = ok && SpR1EmitF32(w, ckpt, sn, dn, rw, qh0 * dr, lh, dr);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.rel_logits_proj.proj", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.rel_proj_t", l);
    ok = ok && SpInk2EmitRelProjT(w, ckpt, sn, dn, dr, c->rel_extent);
    if (is_full)
    {
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.k_sconv.static_w", l);
        snprintf(dn, sizeof(dn), "layers.%u.attn.k_sconv_static", l);
        ok = ok && SpInk2EmitF32ColSlice(w, ckpt, sn, dn, kc, kvw, kvh0 * hd, lkvw);
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.k_sconv.weight_proj", l);
        snprintf(dn, sizeof(dn), "layers.%u.attn.k_sconv_proj", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, c->kv_heads * kc, H, kvh0 * kc, lkvh * kc);
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.v_sconv.static_w", l);
        snprintf(dn, sizeof(dn), "layers.%u.attn.v_sconv_static", l);
        ok = ok && SpInk2EmitF32ColSlice(w, ckpt, sn, dn, kc, kvw, kvh0 * hd, lkvw);
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.v_sconv.weight_proj", l);
        snprintf(dn, sizeof(dn), "layers.%u.attn.v_sconv_proj", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, c->kv_heads * kc, H, kvh0 * kc, lkvh * kc);
    }
    else
    {
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.k_sconv.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.attn.k_sconv", l);
        ok = ok && SpR1EmitF32(w, ckpt, sn, dn, kvw * kc, kvh0 * hd * kc, lkvw, kc);
        snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.v_sconv.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.attn.v_sconv", l);
        ok = ok && SpR1EmitF32(w, ckpt, sn, dn, kvw * kc, kvh0 * hd * kc, lkvw, kc);
    }
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn_sconv.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn_sconv", l);
    ok = ok && SpR1EmitF32(w, ckpt, sn, dn, H * kc, 0u, H, kc);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp_sconv.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mlp_sconv", l);
    ok = ok && SpR1EmitF32(w, ckpt, sn, dn, H * kc, 0u, H, kc);
    if (is_loop)
    {
        static const char *const kCtrlSrc[4] = { "attn", "k", "v", "mlp" };
        static const char *const kCtrlDst[4] = { "q", "k", "v", "mlp" };
        uint32_t ci;
        for (ci = 0u; ok && ci < 4u; ++ci)
        {
            snprintf(sn, sizeof(sn), "model.llm.layers.%u.controllers.%s.down_weight", l, kCtrlSrc[ci]);
            snprintf(dn, sizeof(dn), "layers.%u.ctrl.%s.down", l, kCtrlDst[ci]);
            ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, c->gate_rank, 2u * H, 0u, c->gate_rank);
            snprintf(sn, sizeof(sn), "model.llm.layers.%u.controllers.%s.forget_weight", l, kCtrlSrc[ci]);
            snprintf(dn, sizeof(dn), "layers.%u.ctrl.%s.forget", l, kCtrlDst[ci]);
            ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, H, c->gate_rank, 0u, H);
            snprintf(sn, sizeof(sn), "model.llm.layers.%u.controllers.%s.gain_weight", l, kCtrlSrc[ci]);
            snprintf(dn, sizeof(dn), "layers.%u.ctrl.%s.gain", l, kCtrlDst[ci]);
            ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, H, c->gate_rank, 0u, H);
        }
    }
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.gate.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mlp.gate.weight", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, dn, c->experts, H, 0u, c->experts);
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.gate.bias", l);
    snprintf(dn, sizeof(dn), "layers.%u.mlp.gate.bias", l);
    ok = ok && SpR1EmitF32(w, ckpt, sn, dn, c->experts, 0u, c->experts, 0u);
    return ok && SpInk2EmitExperts(w, ckpt, c, l, rank, tp, mxfp8_mask);
}

static bool SpInk2PackRank(const SpCheckpoint *ckpt, const SpInk2Cfg *c, const char *out_dir, const char *pack_name,
    uint32_t tp, uint32_t rank)
{
    SpRankWriter w;
    char cfg[1024];
    const uint32_t lv = c->vocab / tp, H = c->hidden, lh = c->heads / tp;
    const uint32_t lkvh = tp >= c->kv_heads ? 1u : (c->kv_heads / tp), le = c->experts / tp;
    uint64_t mxfp8_mask = 0ull, all_mask = c->layers == 64u ? ~0ull : ((1ull << c->layers) - 1ull);
    uint32_t l;
    bool ok;
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack", out_dir, pack_name, tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, tp, rank);
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "model.llm.embed.weight", "embed", c->vocab, H, rank * lv, lv);
    ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "model.llm.unembed.weight", "head", c->vocab, H, rank * lv, lv);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.llm.embed_norm.weight", "embed_norm", H, 0u, H, 0u);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.llm.norm.weight", "head_norm", H, 0u, H, 0u);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.llm.attn_res.output_query", "attn_res.output_query", H, 0u, H, 0u);
    if (ok && c->loop_passes > 1u) ok = SpInk2EmitLoopMsgs(&w, ckpt, c);
    for (l = 0u; ok && l < c->layers; ++l) ok = SpInk2EmitLayer(&w, ckpt, c, l, rank, tp, &mxfp8_mask);
    snprintf(cfg, sizeof(cfg),
        "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,\"unpadded_vocab\":%u,"
        "\"heads\":%u,\"kv_heads\":%u,\"local_heads\":%u,\"local_kv_heads\":%u,\"head_dim\":%u,"
        "\"d_rel\":%u,\"rel_extent\":%u,\"sliding_window\":%u,\"sconv_kernel\":%u,\"attn_res_block\":%u,"
        "\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,\"intermediate\":%u,"
        "\"loop_start\":%u,\"loop_end\":%u,\"loop_passes\":%u,\"gate_rank\":%u,"
        "\"mxfp8_layer_mask\":%u,\"mxfp8_layer_mask_hi\":%u",
        tp, rank, H, c->layers, c->vocab, c->unpadded_vocab,
        c->heads, c->kv_heads, lh, lkvh, c->head_dim,
        c->d_rel, c->rel_extent, c->sliding_window, c->sconv_kernel, c->attn_res_block,
        c->experts, le, rank * le, c->top_k, c->inter,
        c->loop_start, c->loop_end, c->loop_passes, c->gate_rank,
        (uint32_t)(mxfp8_mask & 0xffffffffull), (uint32_t)(mxfp8_mask >> 32u));
    if (ok)
    {
        const char *codec = mxfp8_mask == all_mask ? "mxfp8" : (mxfp8_mask == 0ull ? "nvfp4" : "nvfp4_mxfp8");
        ok = SpWriterFinalizeJson(&w, cfg, codec);
        if (ok) printf("WROTE %s tensors=%zu codec=%s mxfp8_lo=0x%08x mxfp8_hi=0x%08x\n",
            w.final_path, w.entry_count, codec, (uint32_t)(mxfp8_mask & 0xffffffffull), (uint32_t)(mxfp8_mask >> 32u));
    }
    else SpWriterCleanupPayload(&w);
    free(w.entries);
    return ok;
}

static int SpCmdPackInkling2(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = 0;
    uint32_t tp = 0u, r, r_beg, r_end;
    int32_t only_rank = -1;
    int i;
    SpInk2Cfg cfg;
    SpCheckpoint ckpt;
    bool ok = true;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) tp = (uint32_t)strtoul(argv[++i], 0, 10);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) only_rank = (int32_t)strtol(argv[++i], 0, 10);
        else { fprintf(stderr, "sparkpipe_pack pack-inkling2: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (source_dir == 0 || out_dir == 0)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-inkling2 --source <dir> --out <dir> [--tp 1|2|4|8|16] [--rank R] [--name <prefix>]\n");
        return 2;
    }
    if (!SpInk2ParseConfig(source_dir, &cfg)) return 1;
    if (tp == 0u) tp = cfg.default_tp;
    if (pack_name == 0) pack_name = cfg.default_name;
    if ((tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || only_rank >= (int32_t)tp ||
        !SpIsSafeName(pack_name) || (cfg.vocab % tp) != 0u || (cfg.experts % tp) != 0u || (cfg.heads % tp) != 0u ||
        ((cfg.kv_heads % tp) != 0u && (tp % cfg.kv_heads) != 0u))
    {
        fprintf(stderr, "sparkpipe_pack pack-inkling2: invalid tp=%u rank=%d or name=%s for geometry\n", tp, only_rank, pack_name);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    if (!SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    r_beg = only_rank >= 0 ? (uint32_t)only_rank : 0u;
    r_end = only_rank >= 0 ? (uint32_t)only_rank + 1u : tp;
    for (r = r_beg; ok && r < r_end; ++r) ok = SpInk2PackRank(&ckpt, &cfg, out_dir, pack_name, tp, r);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
