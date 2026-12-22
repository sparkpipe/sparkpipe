#pragma once

typedef struct SpQwen4Cfg {
    const char *pfx;
    uint32_t hidden;
    uint32_t layers;
    uint32_t vocab;
    uint32_t full_period;
    uint32_t full_phase;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t gdn_key_heads;
    uint32_t gdn_value_heads;
    uint32_t gdn_key_dim;
    uint32_t gdn_value_dim;
    uint32_t dense_inter;
    uint32_t experts;
    uint32_t top_k;
    uint32_t moe_inter;
    uint32_t shared_inter;
    uint32_t hc_streams;
    uint32_t hc_lowrank;
    uint32_t index_heads;
    uint32_t index_dim;
    uint32_t index_budget;
    uint32_t index_ratio;
    uint32_t ple_layer;
    uint32_t ple_eos;
    uint32_t ple_shards;
    uint32_t ple_shard_rows;
    uint32_t ple_head_dim;
    uint32_t ple_conv;
    uint32_t lin_codec;
    bool has_hc;
    bool has_moe;
    bool is_fp8;
    bool has_indexer;
    bool has_ple;
    bool ple_fp8;
    bool nvfp4_experts;
    bool fp8_experts;
    bool fused_experts;
} SpQwen4Cfg;

typedef struct QwCtx {
    SpRankWriter *w;
    const SpCheckpoint *ckpt;
    const SpQwen4Cfg *cfg;
    uint32_t rank;
    uint32_t tp;
} QwCtx;

typedef struct QwPadSpec {
    uint32_t rows;
    uint32_t tot_cols;
    uint32_t col0;
    uint32_t real_cols;
    uint32_t dst_cols;
    uint32_t codec;
} QwPadSpec;

typedef struct QwRawShape {
    const char *kind;
    uint32_t d0;
    uint32_t d1;
    uint32_t eb;
} QwRawShape;

typedef struct QwExpSpec {
    uint32_t layer;
    uint32_t e0;
    uint32_t le;
    const char *proj;
    const char *tag;
    uint32_t rows;
    uint32_t cols;
} QwExpSpec;

typedef struct QwF32Slice {
    uint32_t off;
    uint32_t cnt;
    float add;
} QwF32Slice;

#define SpQ4Find SpNeedTensor

static const uint8_t *qw_typed_raw(const SpCheckpoint *ckpt, const char *name, SpSrcDtype want, uint64_t expected) {
    const SpTensorMeta *tm = SpNeedTensor(ckpt, name);
    const size_t w = tm != NULL ? SpSrcDtypeWidth(want) : 0u;
    if (!tm || tm->dtype != want || w == 0u) {
        return NULL;
    }
    if (SpR1Elems(tm) > UINT64_MAX / w || SpR1Elems(tm) * w != expected) {
        return NULL;
    }
    return SpRawBytes(ckpt, tm, expected);
}

static bool qw_json_opt(const SparkJsonDocument *doc, int32_t obj, const char *key, uint32_t *out, uint32_t def) {
    const int32_t tok = obj >= 0 ? SparkJsonFindObjectMember(doc, obj, key) : -1;
    const bool is_null = tok >= 0 && doc->tokens[tok].type == SPARK_JSON_TOKEN_PRIMITIVE &&
                         (size_t)(doc->tokens[tok].end - doc->tokens[tok].start) == sizeof("null") - 1u &&
                         memcmp(doc->text + doc->tokens[tok].start, "null", sizeof("null") - 1u) == 0;
    if (tok >= 0 && !is_null) {
        uint64_t u = 0u;
        if (SparkJsonGetUInt64(doc, tok, &u) != SPARK_STATUS_OK || u > UINT32_MAX) {
            return false;
        }
        *out = (uint32_t)u;
        return true;
    }
    *out = def;
    return true;
}

static bool qw_json_req(const SparkJsonDocument *doc, int32_t obj, const char *key, uint32_t *out) {
    const int32_t tok = obj >= 0 ? SparkJsonFindObjectMember(doc, obj, key) : -1;
    uint64_t u = 0u;
    if (tok >= 0 && SparkJsonGetUInt64(doc, tok, &u) == SPARK_STATUS_OK && u <= UINT32_MAX) {
        *out = (uint32_t)u;
        return true;
    }
    fprintf(stderr, "sparkpipe_pack pack-qwen4: missing config key %s\n", key);
    return false;
}

static bool qw_load_json_base(const SparkJsonDocument *doc, int32_t tc, SpQwen4Cfg *c) {
    bool ok = qw_json_req(doc, tc, "hidden_size", &c->hidden);
    ok = ok && qw_json_req(doc, tc, "num_hidden_layers", &c->layers);
    ok = ok && qw_json_req(doc, tc, "vocab_size", &c->vocab);
    ok = ok && qw_json_req(doc, tc, "num_attention_heads", &c->heads);
    ok = ok && qw_json_req(doc, tc, "num_key_value_heads", &c->kv_heads);
    ok = ok && qw_json_opt(doc, tc, "head_dim", &c->head_dim, 256u);
    ok = ok && qw_json_opt(doc, tc, "full_attention_interval", &c->full_period, 4u);
    ok = ok && qw_json_opt(doc, tc, "linear_num_key_heads", &c->gdn_key_heads, 16u);
    ok = ok && qw_json_opt(doc, tc, "linear_num_value_heads", &c->gdn_value_heads, 32u);
    ok = ok && qw_json_opt(doc, tc, "linear_key_head_dim", &c->gdn_key_dim, 128u);
    ok = ok && qw_json_opt(doc, tc, "linear_value_head_dim", &c->gdn_value_dim, 128u);
    ok = ok && qw_json_opt(doc, tc, "intermediate_size", &c->dense_inter, 0u);
    ok = ok && qw_json_opt(doc, tc, "num_experts", &c->experts, 0u);
    ok = ok && qw_json_opt(doc, tc, "num_experts_per_tok", &c->top_k, 0u);
    ok = ok && qw_json_opt(doc, tc, "moe_intermediate_size", &c->moe_inter, 0u);
    ok = ok && qw_json_opt(doc, tc, "shared_expert_intermediate_size", &c->shared_inter, 0u);
    ok = ok && qw_json_opt(doc, tc, "index_topk", &c->index_budget, 2048u);
    return ok && qw_json_opt(doc, tc, "index_compress_ratio", &c->index_ratio, 4u);
}

static bool qw_cfg_dims_ok(const SpQwen4Cfg *c) {
    if (c->hidden == 0u || (c->hidden % 16u) != 0u || c->layers == 0u || c->vocab == 0u) {
        return false;
    }
    if (c->heads == 0u || c->kv_heads == 0u || c->head_dim == 0u || c->full_period == 0u) {
        return false;
    }
    if (c->gdn_key_heads == 0u || c->gdn_value_heads == 0u || c->gdn_key_dim == 0u || c->gdn_value_dim == 0u) {
        return false;
    }
    if (c->index_budget == 0u || c->index_ratio == 0u) {
        return false;
    }
    if (!c->has_moe) {
        return c->dense_inter > 0u;
    }
    if (c->top_k == 0u || c->top_k > c->experts || c->moe_inter == 0u) {
        return false;
    }
    return (c->moe_inter % 16u) == 0u && c->shared_inter > 0u;
}

static bool qw_probe_hc(const SpCheckpoint *ckpt, SpQwen4Cfg *c) {
    char probe[SP_NAME_CAP];
    snprintf(probe, sizeof(probe), "%shyper_connection_mixer.input_mix_weight_down.weight", c->pfx);
    const SpTensorMeta *tm = SpFindTensor(ckpt, probe);
    if (!tm) {
        c->has_hc = false;
        c->hc_lowrank = 0u;
        c->hc_streams = 1u;
        return true;
    }
    if (tm->ndim != 2u || tm->shape[0] == 0u || tm->shape[0] > UINT32_MAX) {
        return false;
    }
    if (tm->shape[1] == 0u || (tm->shape[1] % c->hidden) != 0u || (tm->shape[1] / c->hidden) > UINT32_MAX) {
        return false;
    }
    c->has_hc = true;
    c->hc_lowrank = (uint32_t)tm->shape[0];
    c->hc_streams = (uint32_t)(tm->shape[1] / c->hidden);
    return true;
}

static bool qw_probe_indexer(const SpCheckpoint *ckpt, SpQwen4Cfg *c) {
    char probe[SP_NAME_CAP];
    snprintf(probe, sizeof(probe), "%slayers.%u.self_attn.indexer.index_qk_proj.weight", c->pfx, c->full_phase);
    const SpTensorMeta *tm = SpFindTensor(ckpt, probe);
    if (!tm || tm->ndim != 2u) {
        return true;
    }
    char nprobe[SP_NAME_CAP];
    snprintf(nprobe, sizeof(nprobe), "%slayers.%u.self_attn.indexer.q_layernorm.weight", c->pfx, c->full_phase);
    const SpTensorMeta *qn = SpNeedTensor(ckpt, nprobe);
    if (!qn || qn->ndim != 1u || qn->shape[0] == 0u || qn->shape[0] > UINT32_MAX) {
        return false;
    }
    if (tm->shape[0] < 2ull * qn->shape[0] || (tm->shape[0] % qn->shape[0]) != 0u) {
        return false;
    }
    if ((tm->shape[0] / qn->shape[0]) - 1u > UINT32_MAX) {
        return false;
    }
    c->has_indexer = true;
    c->index_dim = (uint32_t)qn->shape[0];
    c->index_heads = (uint32_t)(tm->shape[0] / c->index_dim) - 1u;
    return true;
}

static bool qw_probe_ple_layer(const SpCheckpoint *ckpt, SpQwen4Cfg *c, uint32_t l) {
    char probe[SP_NAME_CAP];
    c->has_ple = true;
    c->ple_layer = l;
    snprintf(probe, sizeof(probe), "%slayers.%u.ple.conv1d.weight", c->pfx, l);
    const SpTensorMeta *cv = SpNeedTensor(ckpt, probe);
    snprintf(probe, sizeof(probe), "%slayers.%u.ple.ple_embedding.ngram_embedding.shard_0.weight", c->pfx, l);
    const SpTensorMeta *s0 = SpNeedTensor(ckpt, probe);
    if (!cv || cv->ndim < 2u || cv->shape[cv->ndim - 1u] == 0u || cv->shape[cv->ndim - 1u] > UINT32_MAX) {
        return false;
    }
    if (!s0 || s0->ndim != 2u || s0->shape[0] == 0u || s0->shape[0] > UINT32_MAX) {
        return false;
    }
    if (s0->shape[1] == 0u || s0->shape[1] > UINT32_MAX) {
        return false;
    }
    c->ple_conv = (uint32_t)cv->shape[cv->ndim - 1u];
    c->ple_shard_rows = (uint32_t)s0->shape[0];
    c->ple_head_dim = (uint32_t)s0->shape[1];
    c->ple_fp8 = s0->dtype == SP_DTYPE_F8_E4M3;
    uint32_t s = 0u;
    for (; s < 512u; ++s) {
        snprintf(probe, sizeof(probe), "%slayers.%u.ple.ple_embedding.ngram_embedding.shard_%u.weight", c->pfx, l, s);
        if (!SpFindTensor(ckpt, probe)) {
            break;
        }
    }
    if (s == 0u) {
        return false;
    }
    c->ple_shards = s;
    return true;
}

static bool qw_probe_codec(const SpCheckpoint *ckpt, SpQwen4Cfg *c) {
    char probe[SP_NAME_CAP];
    if (c->has_moe) {
        snprintf(probe, sizeof(probe), "%slayers.0.mlp.experts.0.gate_proj.weight", c->pfx);
        const SpTensorMeta *tm = SpFindTensor(ckpt, probe);
        if (tm) {
            c->nvfp4_experts = tm->dtype == SP_DTYPE_U8;
            c->fp8_experts = tm->dtype == SP_DTYPE_F8_E4M3;
            c->fused_experts = false;
            return true;
        }
        snprintf(probe, sizeof(probe), "%slayers.0.mlp.experts.gate_up_proj", c->pfx);
        if (!SpNeedTensor(ckpt, probe)) {
            return false;
        }
        c->fused_experts = true;
        return true;
    }
    snprintf(probe, sizeof(probe), "%slayers.0.mlp.gate_proj.weight", c->pfx);
    const SpTensorMeta *tm = SpNeedTensor(ckpt, probe);
    if (!tm) {
        return false;
    }
    c->is_fp8 = tm->dtype == SP_DTYPE_F8_E4M3;
    c->lin_codec = c->is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
    return true;
}

static void qw_load_json_meta(const SparkJsonDocument *doc, int32_t root, int32_t tc, SpQwen4Cfg *c) {
    c->full_phase = c->full_period - 1u;
    int32_t tok = SparkJsonFindObjectMember(doc, tc, "layer_types");
    if (tok >= 0) {
        uint32_t cnt = SparkJsonGetArrayElementCount(doc, tok);
        for (uint32_t l = 0u; l < cnt; ++l) {
            if (SparkJsonStringEquals(doc, SparkJsonGetArrayElement(doc, tok, l), "full_attention")) {
                c->full_phase = l % c->full_period;
                break;
            }
        }
    }
    c->ple_eos = 248044u;
    tok = SparkJsonFindObjectMember(doc, tc, "eos_token_id");
    if (tok < 0) {
        tok = SparkJsonFindObjectMember(doc, root, "eos_token_id");
    }
    if (tok >= 0 && SparkJsonGetUInt32(doc, tok, &c->ple_eos) != SPARK_STATUS_OK &&
        SparkJsonGetArrayElementCount(doc, tok) > 0u) {
        (void)SparkJsonGetUInt32(doc, SparkJsonGetArrayElement(doc, tok, 0u), &c->ple_eos);
    }
}

static bool qw_load_cfg(const char *source_dir, const SpCheckpoint *ckpt, SpQwen4Cfg *c) {
    SparkJsonDocument doc;
    char path[SP_PATH_CAP];
    memset(c, 0, sizeof(*c));
    SparkJsonDocumentReset(&doc);
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
        fprintf(stderr, "sparkpipe_pack pack-qwen4: failed to read %s\n", path);
        return false;
    }
    int32_t root = SparkJsonGetRootToken(&doc);
    int32_t tc = SparkJsonFindObjectMember(&doc, root, "text_config");
    if (tc < 0) {
        tc = root;
    }
    bool ok = qw_load_json_base(&doc, tc, c);
    c->has_moe = c->experts > 0u;
    if (!ok || !qw_cfg_dims_ok(c)) {
        SparkJsonDocumentDestroy(&doc);
        return false;
    }
    qw_load_json_meta(&doc, root, tc, c);
    SparkJsonDocumentDestroy(&doc);
    bool lm = SpFindTensor(ckpt, "model.language_model.embed_tokens.weight") != NULL;
    c->pfx = lm ? "model.language_model." : "model.";
    if (!qw_probe_hc(ckpt, c) || !qw_probe_indexer(ckpt, c)) {
        return false;
    }
    for (uint32_t l = 0u; l < c->layers; ++l) {
        char probe[SP_NAME_CAP];
        snprintf(probe, sizeof(probe), "%slayers.%u.ple.key_proj.weight", c->pfx, l);
        if (SpFindTensor(ckpt, probe) != NULL) {
            if (!qw_probe_ple_layer(ckpt, c, l)) {
                return false;
            }
            break;
        }
    }
    return qw_probe_codec(ckpt, c);
}

static bool qw_alloc_f32(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
                         QwF32Slice sl) {
    const SpTensorMeta *tm = SpNeedTensor(ckpt, src);
    const uint64_t elems = SpR1Elems(tm);
    const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, elems, false);
    if (!raw || sl.off > elems || sl.cnt > elems - sl.off) {
        return false;
    }
    float *buf = (float *)malloc((size_t)sl.cnt * sizeof(float));
    if (!buf) {
        return false;
    }
    for (uint32_t i = 0u; i < sl.cnt; ++i) {
        buf[i] = sl.add + SpLoadElementF32(raw, tm->dtype, (size_t)(sl.off + i));
    }
    uint32_t shape[1] = { sl.cnt };
    bool ok = SpWriterAppendEntry(w, dst, "f32", shape, 1u, buf, (size_t)sl.cnt * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static SpSrcDtype qw_raw_dtype(const char *kind) {
    if (strcmp(kind, "bf16") == 0) {
        return SP_DTYPE_BF16;
    }
    if (strcmp(kind, "i64") == 0) {
        return SP_DTYPE_I64;
    }
    return SP_DTYPE_F8_E4M3;
}

static bool qw_emit_raw(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst, QwRawShape rs) {
    const uint32_t shape[2] = { rs.d0, rs.d1 };
    const uint64_t bytes = (uint64_t)rs.d0 * (rs.d1 != 0u ? rs.d1 : 1u) * rs.eb;
    const uint8_t *raw = qw_typed_raw(ckpt, src, qw_raw_dtype(rs.kind), bytes);
    return raw != NULL &&
           SpWriterAppendEntry(w, dst, rs.kind, shape, rs.d1 != 0u ? 2u : 1u, raw, (size_t)bytes, false, 0.0f);
}

static bool qw_alloc_col_pad(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
                             const QwPadSpec *ps) {
    const uint8_t *sp = qw_typed_raw(ckpt, src, SP_DTYPE_BF16, (uint64_t)ps->rows * ps->tot_cols * sizeof(uint16_t));
    if (!sp || ps->col0 > ps->tot_cols || ps->real_cols > ps->tot_cols - ps->col0 || ps->real_cols > ps->dst_cols) {
        return false;
    }
    uint16_t *dp = (uint16_t *)calloc((size_t)ps->rows * ps->dst_cols, sizeof(uint16_t));
    if (!dp) {
        return false;
    }
    for (uint32_t r = 0u; r < ps->rows; ++r) {
        memcpy(dp + (size_t)r * ps->dst_cols, sp + ((size_t)r * ps->tot_cols + ps->col0) * sizeof(uint16_t),
               (size_t)ps->real_cols * sizeof(uint16_t));
    }
    bool ok = SpEmitQuantBf16(w, dst, dp, 1u, ps->rows, ps->dst_cols, ps->codec, false);
    free(dp);
    return ok;
}

typedef struct {
    uint32_t layer;
    uint32_t rows;
    uint32_t lo;
    uint32_t n;
    uint8_t *wb;
    float *sb;
} QwFpPart;

static bool qw_copy_qkv_part(const QwCtx *ctx, const char *tag, const QwFpPart *p) {
    const SpQwen4Cfg *c = ctx->cfg;
    char nw[SP_NAME_CAP];
    char ns[SP_NAME_CAP];
    snprintf(nw, sizeof(nw), "%slayers.%u.self_attn.%s.weight", c->pfx, p->layer, tag);
    snprintf(ns, sizeof(ns), "%slayers.%u.self_attn.%s.weight_scale_inv", c->pfx, p->layer, tag);
    return SpE55CopyFp8Slice(ctx->ckpt, nw, ns, p->rows, c->hidden, p->lo, p->n, 0u, c->hidden, p->wb, p->sb);
}

static bool qw_fill_qkv_fp(const QwCtx *ctx, uint32_t l, uint8_t *wb, float *sb) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t q_r = 2u * c->heads * c->head_dim;
    const uint32_t kv_r = c->kv_heads * c->head_dim;
    const uint32_t loc = (q_r + 2u * kv_r) / ctx->tp;
    const uint32_t r0 = ctx->rank * loc;
    const uint32_t r1 = r0 + loc;
    const uint32_t sc_c = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    const char *tags[3] = { "q_proj", "k_proj", "v_proj" };
    const uint32_t bases[3] = { 0u, q_r, q_r + kv_r };
    const uint32_t lens[3] = { q_r, kv_r, kv_r };
    uint32_t off = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        uint32_t a = r0 > bases[i] ? r0 : bases[i];
        uint32_t b = r1 < bases[i] + lens[i] ? r1 : bases[i] + lens[i];
        if (a < b) {
            uint32_t n = b - a;
            QwFpPart pt = { l, lens[i], a - bases[i], n, wb + (size_t)off * H, sb + (size_t)off * sc_c };
            if (!qw_copy_qkv_part(ctx, tags[i], &pt)) {
                return false;
            }
            off += n;
        }
    }
    return off == loc;
}

static bool qw_alloc_qkv_fp(const QwCtx *ctx, uint32_t l, const char *dst) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t loc = (2u * c->heads * c->head_dim + 2u * c->kv_heads * c->head_dim) / ctx->tp;
    const uint32_t sc_c = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)malloc((size_t)loc * H * sizeof(uint8_t));
    float *sb = (float *)malloc((size_t)loc * sc_c * sizeof(float));
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh[2] = { loc, H };
    uint32_t sh_s[2] = { loc, sc_c };
    snprintf(dsc, sizeof(dsc), "layers.%u.attn_qkv.scale", l);
    bool ok = wb != NULL && sb != NULL && qw_fill_qkv_fp(ctx, l, wb, sb);
    ok = ok && SpWriterAppendEntry(ctx->w, dst, "fp8_e4m3", sh, 2u, wb, (size_t)loc * H, false, 0.0f);
    ok = ok && SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 2u, sb, (size_t)loc * sc_c * sizeof(float), false, 0.0f);
    free(wb);
    free(sb);
    return ok;
}

typedef struct {
    const void *const *ptr;
    const size_t *sz;
    size_t n;
} QwChunks;

static bool qw_alloc_bf_chunks(const QwCtx *ctx, const char *dst, uint32_t rows, const QwChunks *ch) {
    const SpQwen4Cfg *c = ctx->cfg;
    uint32_t sh[2] = { rows, c->hidden };
    if (c->lin_codec == SPARK_WEIGHT_CODEC_BF16 || c->has_moe) {
        return SpWriterAppendChunks(ctx->w, dst, "bf16", sh, 2u, ch->ptr, ch->sz, ch->n);
    }
    uint16_t *bf = (uint16_t *)malloc((size_t)rows * c->hidden * sizeof(uint16_t));
    if (!bf) {
        return false;
    }
    size_t off = 0u;
    for (size_t ci = 0u; ci < ch->n; ++ci) {
        memcpy((uint8_t *)bf + off, ch->ptr[ci], ch->sz[ci]);
        off += ch->sz[ci];
    }
    bool ok = SpEmitQuantBf16(ctx->w, dst, bf, 1u, rows, c->hidden, c->lin_codec, false);
    free(bf);
    return ok;
}

static bool qw_alloc_qkv_bf(const QwCtx *ctx, uint32_t l, const char *dst) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t q_r = 2u * c->heads * c->head_dim;
    const uint32_t kv_r = c->kv_heads * c->head_dim;
    const uint32_t loc = (q_r + 2u * kv_r) / ctx->tp;
    const uint32_t r0 = ctx->rank * loc;
    const uint32_t r1 = r0 + loc;
    const size_t rb = (size_t)c->hidden * sizeof(uint16_t);
    const char *tags[3] = { "q_proj", "k_proj", "v_proj" };
    const uint32_t bases[3] = { 0u, q_r, q_r + kv_r };
    const uint32_t lens[3] = { q_r, kv_r, kv_r };
    const void *chunks[3];
    size_t sizes[3];
    size_t nc = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        char nm[SP_NAME_CAP];
        snprintf(nm, sizeof(nm), "%slayers.%u.self_attn.%s.weight", c->pfx, l, tags[i]);
        const uint8_t *raw = qw_typed_raw(ctx->ckpt, nm, SP_DTYPE_BF16, (uint64_t)lens[i] * rb);
        if (!raw) {
            return false;
        }
        uint32_t a = r0 > bases[i] ? r0 : bases[i];
        uint32_t b = r1 < bases[i] + lens[i] ? r1 : bases[i] + lens[i];
        if (a < b) {
            chunks[nc] = raw + (size_t)(a - bases[i]) * rb;
            sizes[nc++] = (size_t)(b - a) * rb;
        }
    }
    QwChunks ch = { chunks, sizes, nc };
    return qw_alloc_bf_chunks(ctx, dst, loc, &ch);
}

static bool qw_emit_qkv(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t tot = 2u * c->heads * c->head_dim + 2u * c->kv_heads * c->head_dim;
    if ((tot % ctx->tp) != 0u) {
        return false;
    }
    char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(dst, sizeof(dst), "layers.%u.attn_qkv", l);
    if (c->is_fp8) {
        return qw_alloc_qkv_fp(ctx, l, dst);
    }
    return qw_alloc_qkv_bf(ctx, l, dst);
}

static bool qw_copy_gdn_fp(const QwCtx *ctx, uint32_t l, uint8_t *wb, float *sb) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t tot_qk = c->gdn_key_heads * c->gdn_key_dim;
    const uint32_t tot_v = c->gdn_value_heads * c->gdn_value_dim;
    const uint32_t gqk = tot_qk / ctx->tp;
    const uint32_t gv = tot_v / ctx->tp;
    const uint32_t sc_c = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    char s0[SP_NAME_CAP];
    char sqs[SP_NAME_CAP];
    char s1[SP_NAME_CAP];
    char szs[SP_NAME_CAP];
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.in_proj_qkv.weight", c->pfx, l);
    snprintf(sqs, sizeof(sqs), "%slayers.%u.linear_attn.in_proj_qkv.weight_scale_inv", c->pfx, l);
    snprintf(s1, sizeof(s1), "%slayers.%u.linear_attn.in_proj_z.weight", c->pfx, l);
    snprintf(szs, sizeof(szs), "%slayers.%u.linear_attn.in_proj_z.weight_scale_inv", c->pfx, l);
    bool ok = SpE55CopyFp8Slice(ctx->ckpt, s0, sqs, 2u * tot_qk + tot_v, H, ctx->rank * gqk, gqk, 0u, H, wb, sb);
    ok = ok && SpE55CopyFp8Slice(ctx->ckpt, s0, sqs, 2u * tot_qk + tot_v, H, tot_qk + ctx->rank * gqk, gqk, 0u, H,
                                 wb + (size_t)gqk * H, sb + (size_t)gqk * sc_c);
    ok = ok && SpE55CopyFp8Slice(ctx->ckpt, s0, sqs, 2u * tot_qk + tot_v, H, 2u * tot_qk + ctx->rank * gv, gv, 0u, H,
                                 wb + (size_t)(2u * gqk) * H, sb + (size_t)(2u * gqk) * sc_c);
    return ok && SpE55CopyFp8Slice(ctx->ckpt, s1, szs, tot_v, H, ctx->rank * gv, gv, 0u, H,
                                   wb + (size_t)(2u * gqk + gv) * H, sb + (size_t)(2u * gqk + gv) * sc_c);
}

static bool qw_alloc_gdn_fp(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t tot_qk = c->gdn_key_heads * c->gdn_key_dim;
    const uint32_t tot_v = c->gdn_value_heads * c->gdn_value_dim;
    const uint32_t gv = tot_v / ctx->tp;
    const uint32_t out_r = 2u * (tot_qk / ctx->tp) + 2u * gv;
    const uint32_t sc_c = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)malloc((size_t)out_r * H * sizeof(uint8_t));
    float *sb = (float *)malloc((size_t)out_r * sc_c * sizeof(float));
    char s0[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh[2] = { out_r, H };
    uint32_t sh_s[2] = { out_r, sc_c };
    snprintf(d, sizeof(d), "layers.%u.gdn_qkvz", l);
    snprintf(dsc, sizeof(dsc), "layers.%u.gdn_qkvz.scale", l);
    bool ok = wb != NULL && sb != NULL && qw_copy_gdn_fp(ctx, l, wb, sb);
    ok = ok && SpWriterAppendEntry(ctx->w, d, "fp8_e4m3", sh, 2u, wb, (size_t)out_r * H, false, 0.0f);
    ok = ok && SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 2u, sb, (size_t)out_r * sc_c * sizeof(float), false, 0.0f);
    free(wb);
    free(sb);
    if (!ok) {
        return false;
    }
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.out_proj", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.gdn_out", l);
    return SpE55EmitFp8(ctx->w, ctx->ckpt, s0, d, H, tot_v, 0u, H, ctx->rank * gv, gv);
}

static bool qw_alloc_gdn_bf(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t tot_qk = c->gdn_key_heads * c->gdn_key_dim;
    const uint32_t tot_v = c->gdn_value_heads * c->gdn_value_dim;
    const uint32_t gqk = tot_qk / ctx->tp;
    const uint32_t gv = tot_v / ctx->tp;
    const size_t rb = (size_t)c->hidden * sizeof(uint16_t);
    char s0[SP_NAME_CAP];
    char s1[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.in_proj_qkv.weight", c->pfx, l);
    snprintf(s1, sizeof(s1), "%slayers.%u.linear_attn.in_proj_z.weight", c->pfx, l);
    const uint8_t *rqkv = qw_typed_raw(ctx->ckpt, s0, SP_DTYPE_BF16, (uint64_t)(2u * tot_qk + tot_v) * rb);
    const uint8_t *rz = qw_typed_raw(ctx->ckpt, s1, SP_DTYPE_BF16, (uint64_t)tot_v * rb);
    if (!rqkv || !rz) {
        return false;
    }
    const void *chunks[4] = {
        rqkv + (size_t)(ctx->rank * gqk) * rb,
        rqkv + (size_t)(tot_qk + ctx->rank * gqk) * rb,
        rqkv + (size_t)(2u * tot_qk + ctx->rank * gv) * rb,
        rz + (size_t)(ctx->rank * gv) * rb,
    };
    size_t sizes[4] = { (size_t)gqk * rb, (size_t)gqk * rb, (size_t)gv * rb, (size_t)gv * rb };
    QwChunks ch = { chunks, sizes, 4u };
    snprintf(d, sizeof(d), "layers.%u.gdn_qkvz", l);
    if (!qw_alloc_bf_chunks(ctx, d, 2u * gqk + 2u * gv, &ch)) {
        return false;
    }
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.out_proj.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.gdn_out", l);
    QwPadSpec ps = { c->hidden, tot_v, ctx->rank * gv, gv, gv, c->has_moe ? SPARK_WEIGHT_CODEC_BF16 : c->lin_codec };
    return qw_alloc_col_pad(ctx->w, ctx->ckpt, s0, d, &ps);
}

static bool qw_emit_gdn_ba(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t gh = c->gdn_value_heads / ctx->tp;
    const size_t rb = (size_t)H * sizeof(uint16_t);
    char s0[SP_NAME_CAP];
    char s1[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.in_proj_b.weight", c->pfx, l);
    snprintf(s1, sizeof(s1), "%slayers.%u.linear_attn.in_proj_a.weight", c->pfx, l);
    const uint8_t *rbp = qw_typed_raw(ctx->ckpt, s0, SP_DTYPE_BF16, (uint64_t)c->gdn_value_heads * rb);
    const uint8_t *rap = qw_typed_raw(ctx->ckpt, s1, SP_DTYPE_BF16, (uint64_t)c->gdn_value_heads * rb);
    if (!rbp || !rap) {
        return false;
    }
    const void *chunks[2] = { rbp + (size_t)(ctx->rank * gh) * rb, rap + (size_t)(ctx->rank * gh) * rb };
    size_t sizes[2] = { (size_t)gh * rb, (size_t)gh * rb };
    uint32_t sh[2] = { 2u * gh, H };
    snprintf(d, sizeof(d), "layers.%u.gdn_ba", l);
    return SpWriterAppendChunks(ctx->w, d, "bf16", sh, 2u, chunks, sizes, 2u);
}

static bool qw_emit_gdn_conv(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t tot_qk = c->gdn_key_heads * c->gdn_key_dim;
    const uint32_t tot_v = c->gdn_value_heads * c->gdn_value_dim;
    const uint32_t gqk = tot_qk / ctx->tp;
    const uint32_t gv = tot_v / ctx->tp;
    const size_t cb = 4u * sizeof(uint16_t);
    char s0[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.conv1d.weight", c->pfx, l);
    const uint8_t *rc = qw_typed_raw(ctx->ckpt, s0, SP_DTYPE_BF16, (uint64_t)(2u * tot_qk + tot_v) * cb);
    if (!rc) {
        return false;
    }
    const void *chunks[3] = {
        rc + (size_t)(ctx->rank * gqk) * cb,
        rc + (size_t)(tot_qk + ctx->rank * gqk) * cb,
        rc + (size_t)(2u * tot_qk + ctx->rank * gv) * cb,
    };
    size_t sizes[3] = { (size_t)gqk * cb, (size_t)gqk * cb, (size_t)gv * cb };
    uint32_t sh[2] = { 2u * gqk + gv, 4u };
    snprintf(d, sizeof(d), "layers.%u.gdn_conv", l);
    return SpWriterAppendChunks(ctx->w, d, "bf16", sh, 2u, chunks, sizes, 3u);
}

static bool qw_emit_gdn(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t gh = c->gdn_value_heads / ctx->tp;
    bool ok = c->is_fp8 ? qw_alloc_gdn_fp(ctx, l) : qw_alloc_gdn_bf(ctx, l);
    if (!ok || !qw_emit_gdn_ba(ctx, l) || !qw_emit_gdn_conv(ctx, l)) {
        return false;
    }
    char s0[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.norm.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.gdn_norm", l);
    if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s0, d, c->gdn_value_dim, 1u, 0u, c->gdn_value_dim, true)) {
        return false;
    }
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.A_log", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.gdn_a_log", l);
    if (!qw_alloc_f32(ctx->w, ctx->ckpt, s0, d, (QwF32Slice){ ctx->rank * gh, gh, 0.0f })) {
        return false;
    }
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.dt_bias", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.gdn_dt_bias", l);
    return qw_alloc_f32(ctx->w, ctx->ckpt, s0, d, (QwF32Slice){ ctx->rank * gh, gh, 0.0f });
}

#define SpQ4TypedRaw(ckpt, name, want, expected) qw_typed_raw((ckpt), (name), (want), (expected))
#define SpQ4JsonU32(doc, obj, key, out, def, req) \
    ((req) ? qw_json_req((doc), (obj), (key), (out)) : qw_json_opt((doc), (obj), (key), (out), (def)))
#define SpQ4EmitF32(w, ckpt, src, dst, off, cnt, add) \
    qw_alloc_f32((w), (ckpt), (src), (dst), (QwF32Slice){ (off), (cnt), (add) })
