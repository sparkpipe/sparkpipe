#pragma once

typedef struct SpLingCfg {
    uint32_t hidden;
    uint32_t layers;
    uint32_t dense_layers;
    uint32_t vocab;
    uint32_t period;
    uint32_t phase;
    uint32_t kda_heads;
    uint32_t kda_dim;
    uint32_t conv;
    uint32_t mla_heads;
    uint32_t q_lora;
    uint32_t kv_lora;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t v_dim;
    uint32_t dense_inter;
    uint32_t moe_inter;
    uint32_t shared_inter;
    uint32_t experts;
    uint32_t top_k;
    uint32_t index_ratio;
    uint32_t index_heads;
    uint32_t index_dim;
    uint32_t index_topk;
} SpLingCfg;

typedef struct LingCtx {
    SpRankWriter *w;
    const SpCheckpoint *ckpt;
    const SpLingCfg *cfg;
    uint32_t rank;
    uint32_t tp;
} LingCtx;

typedef struct LingRect {
    uint32_t tot_r;
    uint32_t tot_c;
    uint32_t r0;
    uint32_t nr;
    uint32_t c0;
    uint32_t nc;
} LingRect;

typedef struct LingPackArgs {
    const char *source_dir;
    const char *out_dir;
    const char *pack_name;
    uint32_t tp;
    int32_t only_rank;
    SpCodec codec;
} LingPackArgs;

typedef struct LingSharedMeta {
    const SpTensorMeta *tgw;
    const SpTensorMeta *tgs;
    const SpTensorMeta *tuw;
    const SpTensorMeta *tus;
    const SpTensorMeta *tdw;
    const SpTensorMeta *tds;
} LingSharedMeta;

typedef struct LingMetaPair {
    const SpTensorMeta *tw;
    const SpTensorMeta *ts;
} LingMetaPair;

static void *ling_alloc_raw(size_t bytes) {
    return malloc(bytes);
}

static void *ling_alloc_zero(size_t count, size_t size) {
    return calloc(count, size);
}

static void ling_free(void *ptr) {
    free(ptr);
}

static bool ling_cfg_dims_ok(const SpLingCfg *c) {
    if (c->hidden == 0u || (c->hidden % 32u) != 0u) {
        return false;
    }
    if (c->layers == 0u || c->dense_layers > c->layers) {
        return false;
    }
    if (c->vocab == 0u || c->mla_heads == 0u) {
        return false;
    }
    return c->kda_dim != 0u && c->conv != 0u;
}

static bool ling_cfg_valid(const SpLingCfg *c) {
    if (!ling_cfg_dims_ok(c)) {
        return false;
    }
    if (c->kv_lora == 0u || (c->qk_nope + c->qk_rope) == 0u || c->v_dim == 0u) {
        return false;
    }
    if (c->dense_layers != 0u && c->dense_inter == 0u) {
        return false;
    }
    if (c->moe_inter == 0u || (c->moe_inter % 32u) != 0u || c->shared_inter == 0u) {
        return false;
    }
    return c->experts > 0u && c->top_k > 0u && c->top_k <= c->experts;
}

static bool ling_model_type_ok(const char *m) {
    return strcmp(m, "bailing_hybrid") == 0 || strcmp(m, "bailing_moe_v3_vl") == 0 || strcmp(m, "bailing_moe") == 0;
}

static bool ling_parse_q_lora(const SparkJsonDocument *doc, int32_t tc, SpLingCfg *c) {
    const int32_t qtok = tc >= 0 ? SparkJsonFindObjectMember(doc, tc, "q_lora_rank") : -1;
    if (qtok < 0) {
        return true;
    }
    const size_t len = (size_t)(doc->tokens[qtok].end - doc->tokens[qtok].start);
    const size_t null_len = sizeof("null") - 1u;
    if (SparkJsonTokenIsType(doc, qtok, SPARK_JSON_TOKEN_PRIMITIVE) && len == null_len &&
        memcmp(doc->text + doc->tokens[qtok].start, "null", null_len) == 0) {
        return true;
    }
    return SpR1JsonU32(doc, tc, "q_lora_rank", &c->q_lora);
}

static bool ling_parse_period(const SparkJsonDocument *doc, int32_t tc, SpLingCfg *c) {
    const int32_t tok = SparkJsonFindObjectMember(doc, tc, "layer_group_size");
    if (tok < 0) {
        return true;
    }
    if (!SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_ARRAY)) {
        return SpR1JsonU32(doc, tc, "layer_group_size", &c->period);
    }
    const uint32_t count = SparkJsonGetArrayElementCount(doc, tok);
    if (count == 0u) {
        return false;
    }
    int32_t elem = SparkJsonGetArrayElementFirst(doc, tok);
    for (uint32_t i = 0u; i < count && elem >= 0; ++i) {
        uint32_t val = 0u;
        if (SparkJsonGetUInt32(doc, elem, &val) != SPARK_STATUS_OK) {
            return false;
        }
        if (c->period == 0u && val == 0u) {
            c->period = i + 1u;
        }
        elem = SparkJsonGetArrayElementNext(doc, tok, elem);
    }
    return c->period != 0u;
}

static bool ling_parse_fields(const SparkJsonDocument *doc, int32_t tc, SpLingCfg *c) {
    const SpJsonU32Field uf[] = {
        { "hidden_size", &c->hidden },
        { "num_hidden_layers", &c->layers },
        { "first_k_dense_replace", &c->dense_layers },
        { "vocab_size", &c->vocab },
        { "num_attention_heads", &c->mla_heads },
        { "head_dim", &c->kda_dim },
        { "short_conv_kernel_size", &c->conv },
        { "kv_lora_rank", &c->kv_lora },
        { "qk_nope_head_dim", &c->qk_nope },
        { "qk_rope_head_dim", &c->qk_rope },
        { "v_head_dim", &c->v_dim },
        { "intermediate_size", &c->dense_inter },
        { "moe_intermediate_size", &c->moe_inter },
        { "moe_shared_expert_intermediate_size", &c->shared_inter },
        { "num_experts", &c->experts },
        { "num_experts_per_tok", &c->top_k },
        { "index_compress_ratio", &c->index_ratio },
        { "index_n_heads", &c->index_heads },
        { "index_head_dim", &c->index_dim },
        { "index_topk", &c->index_topk },
    };
    return SpJsonU32Fields(doc, tc, uf, sizeof(uf) / sizeof(uf[0])) && ling_parse_period(doc, tc, c) &&
           ling_parse_q_lora(doc, tc, c);
}

static bool ling_parse_config(const char *source_dir, SpLingCfg *c) {
    char path[SP_PATH_CAP];
    char *mtype = NULL;
    SparkJsonDocument doc;
    memset(c, 0, sizeof(*c));
    c->kda_dim = 128u;
    c->conv = 4u;
    c->kv_lora = 512u;
    c->qk_nope = 128u;
    c->qk_rope = 64u;
    c->v_dim = 128u;
    const int32_t np = snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (np <= 0 || (size_t)np >= sizeof(path) || SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
        return false;
    }
    const int32_t root = SparkJsonGetRootToken(&doc);
    const int32_t tok = SparkJsonFindObjectMember(&doc, root, "model_type");
    if (tok < 0 || SparkJsonCopyString(&doc, tok, &mtype) != SPARK_STATUS_OK || !ling_model_type_ok(mtype)) {
        ling_free(mtype);
        SparkJsonDocumentDestroy(&doc);
        return false;
    }
    ling_free(mtype);
    int32_t tc = SparkJsonFindObjectMember(&doc, root, "text_config");
    if (tc < 0) {
        tc = root;
    }
    bool ok = ling_parse_fields(&doc, tc, c);
    SparkJsonDocumentDestroy(&doc);
    c->kda_heads = c->mla_heads;
    if (c->period == 0u) {
        c->period = 6u;
    }
    c->phase = c->period - 1u;
    if (c->shared_inter == 0u) {
        c->shared_inter = c->moe_inter;
    }
    return ok && ling_cfg_valid(c);
}

static bool ling_is_fp_weight(const SpCheckpoint *ckpt, const char *pfx) {
    char wn[SP_NAME_CAP + 16u];
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    const SpTensorMeta *tm = SpFindTensor(ckpt, wn);
    return tm != NULL && tm->dtype == SP_DTYPE_F8_E4M3;
}

static bool ling_emit_linear(const LingCtx *ctx, const char *pfx, const char *dst, const LingRect *r) {
    return SpGc4EmitLinear(ctx->w, ctx->ckpt, pfx, dst, r->tot_r, r->tot_c, r->r0, r->nr, r->c0, r->nc,
                           ling_is_fp_weight(ctx->ckpt, pfx));
}

static bool ling_emit_l_lin(const LingCtx *ctx, uint32_t l, const char *src_sfx, const char *dst_sfx,
                            const LingRect *r) {
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "model.layers.%u.%s", l, src_sfx);
    snprintf(d, sizeof(d), "layers.%u.%s", l, dst_sfx);
    return ling_emit_linear(ctx, s, d, r);
}

static bool ling_emit_l_f32(const LingCtx *ctx, uint32_t l, const char *src_sfx, const char *dst_sfx,
                            const LingRect *r) {
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "model.layers.%u.%s", l, src_sfx);
    snprintf(d, sizeof(d), "layers.%u.%s", l, dst_sfx);
    return SpR1EmitF32(ctx->w, ctx->ckpt, s, d, r->tot_r, r->r0, r->nr, r->nc);
}

static bool ling_emit_l_bf16(const LingCtx *ctx, uint32_t l, const char *src_sfx, const char *dst_sfx,
                             const LingRect *r) {
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "model.layers.%u.%s", l, src_sfx);
    snprintf(d, sizeof(d), "layers.%u.%s", l, dst_sfx);
    return SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d, r->tot_r, r->tot_c, r->r0, r->nr, r->c0 != 0u);
}

static bool ling_emit_qkv_fp(const LingCtx *ctx, uint32_t l, const char *dst, uint32_t r0, uint32_t loc_w) {
    static const char *const kParts[3] = { "q_proj", "k_proj", "v_proj" };
    const uint32_t h = ctx->cfg->hidden;
    const uint32_t tot_w = ctx->cfg->kda_heads * ctx->cfg->kda_dim;
    const uint32_t sc_c = (h + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)ling_alloc_raw((size_t)3u * loc_w * h);
    float *sb = (float *)ling_alloc_raw((size_t)3u * loc_w * sc_c * sizeof(float));
    uint32_t sh_w[2] = { 3u * loc_w, h };
    uint32_t sh_s[2] = { 3u * loc_w, sc_c };
    char wn[SP_NAME_CAP];
    char sn[SP_NAME_CAP];
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = wb != NULL && sb != NULL;
    snprintf(dsc, sizeof(dsc), "layers.%u.kda_qkv.scale", l);
    for (uint32_t i = 0u; ok && i < 3u; ++i) {
        snprintf(wn, sizeof(wn), "model.layers.%u.attention.%s.weight", l, kParts[i]);
        snprintf(sn, sizeof(sn), "model.layers.%u.attention.%s.weight_scale_inv", l, kParts[i]);
        ok = SpE55CopyFp8Slice(ctx->ckpt, wn, sn, tot_w, h, r0, loc_w, 0u, h, wb + (size_t)i * loc_w * h,
                               sb + (size_t)i * loc_w * sc_c);
    }
    ok = ok && SpWriterAppendEntry(ctx->w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)3u * loc_w * h, false, 0.0f);
    ok = ok &&
         SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 2u, sb, (size_t)3u * loc_w * sc_c * sizeof(float), false, 0.0f);
    ling_free(wb);
    ling_free(sb);
    return ok;
}

static bool ling_emit_kda_qkv(const LingCtx *ctx, uint32_t l, uint32_t r0, uint32_t loc_w) {
    static const char *const kParts[3] = { "q_proj", "k_proj", "v_proj" };
    char pfx[SP_NAME_CAP];
    char wn[SP_NAME_CAP];
    char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(pfx, sizeof(pfx), "model.layers.%u.attention.q_proj", l);
    snprintf(dst, sizeof(dst), "layers.%u.kda_qkv", l);
    if (ling_is_fp_weight(ctx->ckpt, pfx)) {
        return ling_emit_qkv_fp(ctx, l, dst, r0, loc_w);
    }
    const uint32_t h = ctx->cfg->hidden;
    const uint32_t tot_w = ctx->cfg->kda_heads * ctx->cfg->kda_dim;
    uint32_t sh_w[2] = { 3u * loc_w, h };
    uint16_t *bb = (uint16_t *)ling_alloc_raw((size_t)3u * loc_w * h * sizeof(uint16_t));
    bool ok = bb != NULL;
    for (uint32_t i = 0u; ok && i < 3u; ++i) {
        snprintf(wn, sizeof(wn), "model.layers.%u.attention.%s.weight", l, kParts[i]);
        ok = SpR1CopyBf16Rows(ctx->ckpt, wn, tot_w, h, r0, loc_w, bb + (size_t)i * loc_w * h);
    }
    ok = ok && SpWriterAppendEntry(ctx->w, dst, "bf16", sh_w, 2u, bb, (size_t)3u * loc_w * h * sizeof(uint16_t), false,
                                   0.0f);
    ling_free(bb);
    return ok;
}

static bool ling_emit_kda_conv(const LingCtx *ctx, uint32_t l, uint32_t r0, uint32_t loc_w) {
    static const char *const kParts[3] = { "q_conv1d", "k_conv1d", "v_conv1d" };
    const uint32_t conv = ctx->cfg->conv;
    const uint32_t tot_w = ctx->cfg->kda_heads * ctx->cfg->kda_dim;
    char wn[SP_NAME_CAP];
    char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint16_t *buf = (uint16_t *)ling_alloc_raw((size_t)3u * loc_w * conv * sizeof(uint16_t));
    uint32_t sh[2] = { 3u * loc_w, conv };
    bool ok = buf != NULL;
    snprintf(dst, sizeof(dst), "layers.%u.kda_conv", l);
    for (uint32_t i = 0u; ok && i < 3u; ++i) {
        snprintf(wn, sizeof(wn), "model.layers.%u.attention.%s.weight", l, kParts[i]);
        ok = SpR1CopyBf16Rows(ctx->ckpt, wn, tot_w, conv, r0, loc_w, buf + (size_t)i * loc_w * conv);
    }
    ok = ok && SpWriterAppendEntry(ctx->w, dst, "bf16", sh, 2u, buf, (size_t)3u * loc_w * conv * sizeof(uint16_t),
                                   false, 0.0f);
    ling_free(buf);
    return ok;
}

static bool ling_shared_ok(const SpCheckpoint *ckpt, const SpTensorMeta *tw, const SpTensorMeta *ts, uint64_t elems,
                           uint64_t sc_elems) {
    if (SpTensorTypedRaw(ckpt, tw, elems, true) == NULL) {
        return false;
    }
    return tw->dtype != SP_DTYPE_F8_E4M3 || SpTensorTypedRaw(ckpt, ts, sc_elems, false) != NULL;
}

static bool ling_find_shared_meta(const LingCtx *ctx, uint32_t l, LingSharedMeta *m) {
    const uint32_t h = ctx->cfg->hidden;
    const uint32_t sh_inter = ctx->cfg->shared_inter;
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint64_t sc_n = (uint64_t)((sh_inter + blk - 1u) / blk) * ((h + blk - 1u) / blk);
    const char *p[3] = { "gate_proj", "up_proj", "down_proj" };
    const SpTensorMeta **w[3] = { &m->tgw, &m->tuw, &m->tdw };
    const SpTensorMeta **s[3] = { &m->tgs, &m->tus, &m->tds };
    char wn[SP_NAME_CAP];
    char sn[SP_NAME_CAP];
    for (uint32_t i = 0u; i < 3u; ++i) {
        snprintf(wn, sizeof(wn), "model.layers.%u.mlp.shared_experts.%s.weight", l, p[i]);
        snprintf(sn, sizeof(sn), "model.layers.%u.mlp.shared_experts.%s.weight_scale_inv", l, p[i]);
        *w[i] = SpE55Need(ctx->ckpt, wn);
        *s[i] = SpFindTensor(ctx->ckpt, sn);
    }
    return ling_shared_ok(ctx->ckpt, m->tgw, m->tgs, (uint64_t)sh_inter * h, sc_n) &&
           ling_shared_ok(ctx->ckpt, m->tuw, m->tus, (uint64_t)sh_inter * h, sc_n) &&
           ling_shared_ok(ctx->ckpt, m->tdw, m->tds, (uint64_t)h * sh_inter, sc_n);
}

static void ling_fill_shared_bufs(const LingCtx *ctx, const LingSharedMeta *m, const LingRect *sl, uint16_t *gu,
                                  uint16_t *dn) {
    const uint32_t h = ctx->cfg->hidden;
    const uint32_t sh_inter = ctx->cfg->shared_inter;
    for (uint32_t r = 0u; r < sl->nr; ++r) {
        for (uint32_t c = 0u; c < h; ++c) {
            gu[(size_t)r * h + c] = SpF32ToBf16(SpE55DequantElem(ctx->ckpt, m->tgw, m->tgs, h, sl->r0 + r, c));
            gu[(size_t)(sl->nc + r) * h + c] =
                SpF32ToBf16(SpE55DequantElem(ctx->ckpt, m->tuw, m->tus, h, sl->r0 + r, c));
        }
    }
    for (uint32_t r = 0u; r < h; ++r) {
        for (uint32_t c = 0u; c < sl->nr; ++c) {
            dn[(size_t)r * sl->nc + c] =
                SpF32ToBf16(SpE55DequantElem(ctx->ckpt, m->tdw, m->tds, sh_inter, r, sl->r0 + c));
        }
    }
}

static bool ling_emit_shared_mlp(const LingCtx *ctx, uint32_t l, uint32_t r0, uint32_t real_r, uint32_t pad_r) {
    const uint32_t h = ctx->cfg->hidden;
    const uint32_t sh_inter = ctx->cfg->shared_inter;
    if (h == 0u || sh_inter == 0u || r0 > sh_inter) {
        return false;
    }
    if (real_r > sh_inter - r0 || real_r > pad_r) {
        return false;
    }
    LingSharedMeta meta;
    if (!ling_find_shared_meta(ctx, l, &meta)) {
        return false;
    }
    uint16_t *gu = (uint16_t *)ling_alloc_zero((size_t)2u * pad_r * h, sizeof(uint16_t));
    uint16_t *dn = (uint16_t *)ling_alloc_zero((size_t)h * pad_r, sizeof(uint16_t));
    if (!gu || !dn) {
        ling_free(gu);
        ling_free(dn);
        return false;
    }
    const LingRect sl = { 0u, 0u, r0, real_r, 0u, pad_r };
    ling_fill_shared_bufs(ctx, &meta, &sl, gu, dn);
    uint32_t sh_gu[2] = { 2u * pad_r, h };
    uint32_t sh_dn[2] = { h, pad_r };
    char dgu[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char ddn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(dgu, sizeof(dgu), "layers.%u.shared_gate_up", l);
    snprintf(ddn, sizeof(ddn), "layers.%u.shared_down", l);
    bool ok = SpWriterAppendEntry(ctx->w, dgu, "bf16", sh_gu, 2u, gu, (size_t)2u * pad_r * h * sizeof(uint16_t), false,
                                  0.0f) &&
              SpWriterAppendEntry(ctx->w, ddn, "bf16", sh_dn, 2u, dn, (size_t)h * pad_r * sizeof(uint16_t), false,
                                  0.0f);
    ling_free(gu);
    ling_free(dn);
    return ok;
}

static bool ling_mx_meta_ok(const SpTensorMeta *tw, const SpTensorMeta *ts, size_t one_wb, size_t one_sb) {
    if (!tw || !ts || tw->dtype != SP_DTYPE_U8 || ts->dtype != SP_DTYPE_U8) {
        return false;
    }
    if (SpR1Elems(tw) != one_wb || SpR1Elems(ts) != one_sb) {
        return false;
    }
    return (tw->data_end - tw->data_begin) == one_wb && (ts->data_end - ts->data_begin) == one_sb;
}

static bool ling_fetch_mx_pair(const LingCtx *ctx, uint32_t l, const char *part, uint32_t exp_id, LingMetaPair *out) {
    char wn[SP_NAME_CAP];
    char sn[SP_NAME_CAP];
    snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight", l, exp_id, part);
    out->tw = SpE55Need(ctx->ckpt, wn);
    snprintf(sn, sizeof(sn), "model.layers.%u.mlp.experts.%u.%s.weight_scale_inv", l, exp_id, part);
    out->ts = SpFindTensor(ctx->ckpt, sn);
    if (!out->ts) {
        snprintf(sn, sizeof(sn), "model.layers.%u.mlp.experts.%u.%s.weight_scale", l, exp_id, part);
        out->ts = SpE55Need(ctx->ckpt, sn);
    }
    return out->tw != NULL && out->ts != NULL;
}

static bool ling_emit_mx_experts(const LingCtx *ctx, uint32_t l, const char *part, const char *tag,
                                 const LingRect *dim) {
    const uint32_t local_e = ctx->cfg->experts / ctx->tp;
    const uint32_t exp0 = ctx->rank * local_e;
    const uint32_t out_d = dim->tot_r;
    const uint32_t in_d = dim->tot_c;
    if (local_e == 0u || out_d == 0u || in_d == 0u || (in_d % SP_MX_GROUP) != 0u) {
        return false;
    }
    const size_t one_wb = (size_t)out_d * (in_d / 2u);
    const size_t one_sb = (size_t)out_d * (in_d / SP_MX_GROUP);
    const void **wc = (const void **)ling_alloc_raw((size_t)local_e * sizeof(void *));
    const void **sc = (const void **)ling_alloc_raw((size_t)local_e * sizeof(void *));
    size_t *ws = (size_t *)ling_alloc_raw((size_t)local_e * sizeof(size_t));
    size_t *ss = (size_t *)ling_alloc_raw((size_t)local_e * sizeof(size_t));
    bool ok = wc != NULL && sc != NULL && ws != NULL && ss != NULL;
    for (uint32_t e = 0u; ok && e < local_e; ++e) {
        LingMetaPair mp = { NULL, NULL };
        if (!ling_fetch_mx_pair(ctx, l, part, exp0 + e, &mp) || !ling_mx_meta_ok(mp.tw, mp.ts, one_wb, one_sb)) {
            ok = false;
            break;
        }
        wc[e] = ctx->ckpt->shards[mp.tw->shard_index].base + mp.tw->data_begin;
        ws[e] = one_wb;
        sc[e] = ctx->ckpt->shards[mp.ts->shard_index].base + mp.ts->data_begin;
        ss[e] = one_sb;
    }
    uint32_t sh_w[3] = { local_e, out_d, in_d / 2u };
    uint32_t sh_s[3] = { local_e, out_d, in_d / SP_MX_GROUP };
    char dw[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(dw, sizeof(dw), "layers.%u.%s", l, tag);
    snprintf(dsc, sizeof(dsc), "layers.%u.%s.scale", l, tag);
    ok = ok && SpWriterAppendChunks(ctx->w, dw, "mxfp4_e2m1", sh_w, 3u, wc, ws, local_e);
    ok = ok && SpWriterAppendChunks(ctx->w, dsc, "e8m0", sh_s, 3u, sc, ss, local_e);
    ling_free(wc);
    ling_free(sc);
    ling_free(ws);
    ling_free(ss);
    return ok;
}

static bool ling_emit_head_t(const LingCtx *ctx, uint32_t l, const char *src_sfx, const char *dst_sfx,
                             const LingRect *r) {
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "model.layers.%u.%s", l, src_sfx);
    snprintf(d, sizeof(d), "layers.%u.%s", l, dst_sfx);
    const SpTensorMeta *tm = NULL;
    const uint8_t *raw = SpNeedFloatRaw(ctx->ckpt, s, (uint64_t)r->tot_r * r->c0 * r->nc, &tm);
    uint16_t *buf = raw ? (uint16_t *)ling_alloc_raw((size_t)r->nr * r->nc * r->c0 * sizeof(uint16_t)) : NULL;
    uint32_t sh[3] = { r->nr, r->nc, r->c0 };
    if (!buf) {
        return false;
    }
    for (uint32_t h = 0u; h < r->nr; ++h) {
        for (uint32_t i = 0u; i < r->c0; ++i) {
            for (uint32_t o = 0u; o < r->nc; ++o) {
                const size_t si = ((size_t)(r->r0 + h) * r->c0 + i) * r->nc + o;
                buf[((size_t)h * r->nc + o) * r->c0 + i] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, si));
            }
        }
    }
    const size_t nbytes = (size_t)r->nr * r->nc * r->c0 * sizeof(uint16_t);
    const bool ok = SpWriterAppendEntry(ctx->w, d, "bf16", sh, 3u, buf, nbytes, false, 0.0f);
    ling_free(buf);
    return ok;
}

static bool ling_emit_csa_indexer(const LingCtx *ctx, uint32_t l) {
    const SpLingCfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const uint32_t q_in = c->q_lora != 0u ? c->q_lora : h;
    const uint32_t iw = c->index_heads * c->index_dim;
    const LingRect rq = { iw, q_in, 0u, iw, 0u, q_in };
    const LingRect rk = { c->index_dim, h, 0u, c->index_dim, 0u, h };
    const LingRect rw = { c->index_heads, h, 0u, c->index_heads, 0u, h };
    const LingRect rn = { c->index_dim, 0u, 0u, c->index_dim, 0u, 0u };
    const LingRect ra = { c->index_ratio * c->index_dim, 0u, 0u, c->index_ratio, 0u, c->index_dim };
    bool ok = ling_emit_l_lin(ctx, l, "attention.indexer.wq_b", "index_q", &rq) &&
              ling_emit_l_lin(ctx, l, "attention.indexer.wk", "index_k", &rk) &&
              ling_emit_l_lin(ctx, l, "attention.indexer.wk_gate", "index_k_gate", &rk);
    ok = ok && ling_emit_l_lin(ctx, l, "attention.indexer.weights_proj", "index_weights", &rw);
    ok = ok && ling_emit_l_f32(ctx, l, "attention.indexer.k_norm.weight", "index_k_norm", &rn);
    ok = ok && ling_emit_l_f32(ctx, l, "attention.indexer.k_norm.bias", "index_k_bias", &rn);
    return ok && ling_emit_l_f32(ctx, l, "attention.indexer.wk_gate_ape", "index_k_ape", &ra);
}

static bool ling_emit_mla_q(const LingCtx *ctx, uint32_t l) {
    const SpLingCfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const uint32_t lh = c->mla_heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    const uint32_t qk = c->qk_nope + c->qk_rope;
    if (c->q_lora != 0u) {
        const LingRect qa = { c->q_lora, h, 0u, c->q_lora, 0u, h };
        const LingRect qn = { c->q_lora, 0u, 0u, c->q_lora, 0u, 0u };
        const LingRect qb = { c->mla_heads * qk, c->q_lora, h0 * qk, lh * qk, 0u, c->q_lora };
        return ling_emit_l_lin(ctx, l, "attention.q_a_proj", "mla_q_a", &qa) &&
               ling_emit_l_f32(ctx, l, "attention.q_a_layernorm.weight", "mla_q_norm", &qn) &&
               ling_emit_l_lin(ctx, l, "attention.q_b_proj", "mla_q_b", &qb);
    }
    const LingRect qp = { c->mla_heads * qk, h, h0 * qk, lh * qk, 0u, h };
    return ling_emit_l_lin(ctx, l, "attention.q_proj", "mla_q", &qp);
}

static bool ling_emit_mla(const LingCtx *ctx, uint32_t l) {
    const SpLingCfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const uint32_t lh = c->mla_heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    const uint32_t slot = c->kv_lora + c->qk_rope;
    const LingRect kva = { slot, h, 0u, slot, 0u, h };
    const LingRect kvn = { c->kv_lora, 0u, 0u, c->kv_lora, 0u, 0u };
    const LingRect gate_r = { c->mla_heads, h, h0, lh, 0u, 0u };
    const LingRect out_r = { h, c->mla_heads * c->v_dim, 0u, h, h0 * c->v_dim, lh * c->v_dim };
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = ling_emit_mla_q(ctx, l) && ling_emit_l_lin(ctx, l, "attention.kv_a_proj_with_mqa", "mla_kv_a", &kva) &&
              ling_emit_l_f32(ctx, l, "attention.kv_a_layernorm.weight", "mla_kv_norm", &kvn);
    snprintf(s1, sizeof(s1), "model.layers.%u.attention.w_kc", l);
    if (ok && SpFindTensor(ctx->ckpt, s1) != NULL) {
        const LingRect rkc = { c->mla_heads, 0u, h0, lh, c->qk_nope, c->kv_lora };
        const LingRect rvc = { c->mla_heads, 0u, h0, lh, c->kv_lora, c->v_dim };
        ok = ling_emit_head_t(ctx, l, "attention.w_kc", "mla_uk", &rkc) &&
             ling_emit_head_t(ctx, l, "attention.w_vc", "mla_uv", &rvc);
    } else if (ok) {
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.kv_b_proj", l);
        snprintf(d1, sizeof(d1), "layers.%u.mla_uk", l);
        snprintf(d2, sizeof(d2), "layers.%u.mla_uv", l);
        ok = SpE55EmitDsaKvB(ctx->w, ctx->ckpt, s1, d1, d2, c->mla_heads, h0, lh, c->qk_nope, c->v_dim, c->kv_lora);
    }
    ok = ok && ling_emit_l_bf16(ctx, l, "attention.g_proj.weight", "mla_gate", &gate_r);
    ok = ok && ling_emit_l_lin(ctx, l, "attention.dense", "mla_out", &out_r);
    if (ok && c->index_ratio > 1u) {
        ok = ling_emit_csa_indexer(ctx, l);
    }
    return ok;
}

static bool ling_emit_kda(const LingCtx *ctx, uint32_t l) {
    const SpLingCfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const uint32_t kda_tot = c->kda_heads * c->kda_dim;
    const uint32_t kda_rh = c->kda_heads / ctx->tp;
    const uint32_t kda_w = kda_rh * c->kda_dim;
    const uint32_t r0 = ctx->rank * kda_w;
    const LingRect fg = { kda_tot, h, r0, kda_w, 0u, h };
    const LingRect out_r = { h, kda_tot, 0u, h, r0, kda_w };
    const LingRect beta_r = { c->kda_heads, h, ctx->rank * kda_rh, kda_rh, 0u, 0u };
    const LingRect alog_r = { c->kda_heads, 0u, ctx->rank * kda_rh, kda_rh, 0u, 0u };
    const LingRect dt_r = { kda_tot, 0u, r0, kda_w, 0u, 0u };
    const LingRect onorm_r = { c->kda_dim, 1u, 0u, c->kda_dim, 1u, 0u };
    bool ok = ling_emit_kda_qkv(ctx, l, r0, kda_w) && ling_emit_l_lin(ctx, l, "attention.f_proj", "kda_f", &fg);
    ok = ok && ling_emit_l_lin(ctx, l, "attention.g_proj", "kda_g", &fg);
    ok = ok && ling_emit_l_bf16(ctx, l, "attention.b_proj.weight", "kda_beta", &beta_r);
    ok = ok && ling_emit_kda_conv(ctx, l, r0, kda_w);
    ok = ok && ling_emit_l_f32(ctx, l, "attention.A_log", "kda_a_log", &alog_r);
    ok = ok && ling_emit_l_f32(ctx, l, "attention.dt_bias", "kda_dt_bias", &dt_r);
    ok = ok && ling_emit_l_bf16(ctx, l, "attention.o_norm.weight", "kda_norm", &onorm_r);
    return ok && ling_emit_l_lin(ctx, l, "attention.o_proj", "kda_out", &out_r);
}

static bool ling_emit_moe(const LingCtx *ctx, uint32_t l) {
    const SpLingCfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const uint32_t le = c->experts / ctx->tp;
    const uint32_t exp0 = ctx->rank * le;
    const uint32_t sh_real = c->shared_inter / ctx->tp;
    const uint32_t sh_pad = ((sh_real + 63u) / 64u) * 64u;
    const LingRect rr = { c->experts, h, 0u, c->experts, 0u, 0u };
    const LingRect rb = { c->experts, 0u, 0u, c->experts, 0u, 0u };
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = ling_emit_l_bf16(ctx, l, "mlp.gate.weight", "router", &rr) &&
              ling_emit_l_f32(ctx, l, "mlp.gate.expert_bias", "expert_bias", &rb);
    snprintf(s1, sizeof(s1), "model.layers.%u.mlp.experts.0.gate_proj.weight", l);
    const SpTensorMeta *ep = SpE55Need(ctx->ckpt, s1);
    if (!ok || !ep) {
        return false;
    }
    if (ep->dtype == SP_DTYPE_U8) {
        const LingRect d13 = { c->moe_inter, h, 0u, 0u, 0u, 0u };
        const LingRect d2 = { h, c->moe_inter, 0u, 0u, 0u, 0u };
        ok = ling_emit_mx_experts(ctx, l, "gate_proj", "moe_w1", &d13) &&
             ling_emit_mx_experts(ctx, l, "up_proj", "moe_w3", &d13) &&
             ling_emit_mx_experts(ctx, l, "down_proj", "moe_w2", &d2);
    } else {
        const bool e_fp8 = ep->dtype == SP_DTYPE_F8_E4M3;
        snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l);
        ok = SpGc4EmitExperts(ctx->w, ctx->ckpt, l, "gate_proj", d1, exp0, le, c->moe_inter, h, e_fp8);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l);
        ok = ok && SpGc4EmitExperts(ctx->w, ctx->ckpt, l, "up_proj", d1, exp0, le, c->moe_inter, h, e_fp8);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l);
        ok = ok && SpGc4EmitExperts(ctx->w, ctx->ckpt, l, "down_proj", d1, exp0, le, h, c->moe_inter, e_fp8);
    }
    return ok && ling_emit_shared_mlp(ctx, l, ctx->rank * sh_real, sh_real, sh_pad);
}

static bool ling_emit_layer(const LingCtx *ctx, uint32_t l) {
    const SpLingCfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const uint32_t ffn_r = c->dense_inter / ctx->tp;
    const LingRect nr = { h, 0u, 0u, h, 0u, 0u };
    bool ok = ling_emit_l_f32(ctx, l, "input_layernorm.weight", "input_norm", &nr) &&
              ling_emit_l_f32(ctx, l, "post_attention_layernorm.weight", "post_norm", &nr);
    if (!ok) {
        return false;
    }
    ok = (l % c->period) == c->phase ? ling_emit_mla(ctx, l) : ling_emit_kda(ctx, l);
    if (!ok) {
        return false;
    }
    if (l < c->dense_layers) {
        char s1[SP_NAME_CAP];
        char s2[SP_NAME_CAP];
        char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        const LingRect dn = { h, c->dense_inter, 0u, h, ctx->rank * ffn_r, ffn_r };
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj", l);
        snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj", l);
        snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
        return SpKeyeEmitGateUp(ctx->w, ctx->ckpt, s1, s2, d1, c->dense_inter, h, ctx->rank * ffn_r, ffn_r,
                                ling_is_fp_weight(ctx->ckpt, s1)) &&
               ling_emit_l_lin(ctx, l, "mlp.down_proj", "ffn_down", &dn);
    }
    return ling_emit_moe(ctx, l);
}

static const char *ling_codec_name(SpCodec codec) {
    return codec == SP_CODEC_MXFP4 ? "mxfp4" : codec == SP_CODEC_FP8_E4M3 ? "fp8" : "bf16";
}

static bool ling_open_rank_writer(SpRankWriter *w, const LingPackArgs *args, uint32_t rank, const char *cname) {
    memset(w, 0, sizeof(*w));
    w->rank = rank;
    const int32_t nf = snprintf(w->final_path, sizeof(w->final_path), "%s/%s.%s.tp%u.rank%u.sp", args->out_dir,
                                args->pack_name, cname, args->tp, rank);
    const int32_t np = snprintf(w->payload_path, sizeof(w->payload_path), "%s/%s.%s.tp%u.rank%u.sp.payload",
                                args->out_dir, args->pack_name, cname, args->tp, rank);
    if (nf <= 0 || (size_t)nf >= sizeof(w->final_path)) {
        return false;
    }
    if (np <= 0 || (size_t)np >= sizeof(w->payload_path)) {
        return false;
    }
    w->payload_fp = fopen(w->payload_path, "wb");
    return w->payload_fp != NULL;
}

static bool ling_pack_rank(const SpCheckpoint *ckpt, const SpLingCfg *c, const LingPackArgs *args, uint32_t rank) {
    const uint32_t tp = args->tp;
    const uint32_t vr = c->vocab / tp;
    const uint32_t le = c->experts / tp;
    const uint32_t sh_pad = ((c->shared_inter / tp + 63u) / 64u) * 64u;
    const char *cname = ling_codec_name(args->codec);
    SpRankWriter w;
    if (!ling_open_rank_writer(&w, args, rank, cname)) {
        return false;
    }
    const char *head_src =
        SpFindTensor(ckpt, "lm_head.weight") != NULL ? "lm_head.weight" : "model.word_embeddings.weight";
    bool ok = SpR1EmitBf16Rows(&w, ckpt, "model.word_embeddings.weight", "embed", c->vocab, c->hidden, rank * vr, vr,
                               false);
    ok = ok && SpR1EmitBf16Rows(&w, ckpt, head_src, "head", c->vocab, c->hidden, rank * vr, vr, false);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.norm.weight", "head_norm", c->hidden, 0u, c->hidden, 0u);
    const LingCtx ctx = { &w, ckpt, c, rank, tp };
    for (uint32_t l = 0u; ok && l < c->layers; ++l) {
        ok = ling_emit_layer(&ctx, l);
    }
    char cfg_json[1024];
    snprintf(cfg_json, sizeof(cfg_json),
             "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,"
             "\"vocab\":%u,\"vocab_first\":%u,\"vocab_rows\":%u,\"ffn_rows\":%u,"
             "\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,"
             "\"shared_rows\":%u}",
             tp, rank, c->hidden, c->layers, c->vocab, rank * vr, vr, c->dense_inter / tp, c->experts, le, rank * le,
             c->top_k, sh_pad);
    if (ok) {
        ok = SpWriterFinalizeWithConfig(&w, cfg_json, args->codec);
    } else {
        SpWriterCleanupPayload(&w);
    }
    if (ok) {
        printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, cname);
    }
    ling_free(w.entries);
    return ok;
}

static bool ling_tp_valid(uint32_t tp) {
    return tp == 1u || tp == 2u || tp == 4u || tp == 8u || tp == 16u;
}

static bool ling_parse_cli(int32_t argc, char **argv, LingPackArgs *a) {
    *a = (LingPackArgs){ NULL, NULL, "ling", 16u, -1, SP_CODEC_BF16 };
    bool aok = true;
    for (int32_t i = 0; i < argc; ++i) {
        if (i + 1 >= argc) {
            fprintf(stderr, "sparkpipe_pack pack-ling: unexpected argument %s\n", argv[i]);
            return false;
        }
        if (strcmp(argv[i], "--source") == 0) {
            a->source_dir = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0) {
            a->out_dir = argv[++i];
        } else if (strcmp(argv[i], "--name") == 0) {
            a->pack_name = argv[++i];
        } else if (strcmp(argv[i], "--tp") == 0) {
            aok = aok && SpParseArgU32(argv[++i], &a->tp);
        } else if (strcmp(argv[i], "--rank") == 0) {
            aok = aok && SpParseRankArg(argv[++i], &a->only_rank);
        } else {
            fprintf(stderr, "sparkpipe_pack pack-ling: unexpected argument %s\n", argv[i]);
            return false;
        }
    }
    bool paths_ok = aok && a->source_dir != NULL && a->out_dir != NULL && SpIsSafeName(a->pack_name);
    if (!paths_ok || !ling_tp_valid(a->tp) || a->only_rank >= (int32_t)a->tp) {
        fprintf(stderr, "usage: sparkpipe_pack pack-ling --source <dir> "
                        "--out <dir> [--tp 16] [--rank R] [--name ling]\n");
        return false;
    }
    return true;
}

static bool ling_dims_divisible(const SpLingCfg *c, uint32_t tp) {
    if ((c->vocab % tp) != 0u || (c->experts % tp) != 0u || (c->mla_heads % tp) != 0u) {
        return false;
    }
    return (c->dense_inter % tp) == 0u && (c->shared_inter % tp) == 0u;
}

static int32_t SpCmdPackLing(int32_t argc, char **argv) {
    LingPackArgs a;
    if (!ling_parse_cli(argc, argv, &a)) {
        return 2;
    }
    SpLingCfg c;
    if (!ling_parse_config(a.source_dir, &c)) {
        return 1;
    }
    if (!ling_dims_divisible(&c, a.tp)) {
        fprintf(stderr, "sparkpipe_pack pack-ling: invalid tp=%u for Ling geometry\n", a.tp);
        return 1;
    }
    SpCheckpoint ckpt;
    memset(&ckpt, 0, sizeof(ckpt));
    if (!SpCheckpointLoad(a.source_dir, &ckpt)) {
        return 1;
    }
    char probe_name[SP_NAME_CAP];
    snprintf(probe_name, sizeof(probe_name), "model.layers.%u.mlp.experts.0.gate_proj.weight", c.dense_layers);
    const SpTensorMeta *ep = SpFindTensor(&ckpt, probe_name);
    if (ep != NULL && ep->dtype == SP_DTYPE_U8) {
        a.codec = SP_CODEC_MXFP4;
    } else if (ep != NULL && ep->dtype == SP_DTYPE_F8_E4M3) {
        a.codec = SP_CODEC_FP8_E4M3;
    }
    if (!SpMakeDirs(a.out_dir)) {
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    const uint32_t r_beg = a.only_rank >= 0 ? (uint32_t)a.only_rank : 0u;
    const uint32_t r_end = a.only_rank >= 0 ? (uint32_t)a.only_rank + 1u : a.tp;
    bool ok = true;
    for (uint32_t r = r_beg; ok && r < r_end; ++r) {
        ok = ling_pack_rank(&ckpt, &c, &a, r);
    }
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
