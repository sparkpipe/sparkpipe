#pragma once

typedef struct SpGemma4Cfg {
    const char *pfx;
    uint32_t hidden;
    uint32_t layers;
    uint32_t vocab;
    uint32_t inter;
    uint32_t heads;
    uint32_t s_kvh;
    uint32_t s_dim;
    uint32_t f_kvh;
    uint32_t f_dim;
    uint32_t window;
    uint32_t experts;
    uint32_t top_k;
    uint32_t moe_inter;
    uint32_t lin_codec;
    uint32_t exp_codec;
    uint8_t is_full[96];
    bool k_eq_v;
    bool pre_norm;
    bool has_qk_norm;
    bool has_scalar;
    bool has_head;
    bool has_moe;
    bool has_attn_gate;
    bool fused_mlp;
    bool centered_norms;
} SpGemma4Cfg;

typedef struct SpG4EmitCtx {
    SpRankWriter *w;
    const SpCheckpoint *ckpt;
    const SpGemma4Cfg *c;
    uint32_t tp;
    uint32_t rank;
} SpG4EmitCtx;

typedef struct SpG4ColSlice {
    uint32_t rows;
    uint32_t tot_c;
    uint32_t c0;
    uint32_t real_c;
    uint32_t pad_c;
} SpG4ColSlice;

typedef struct SpG4CliArgs {
    const char *source_dir;
    const char *out_dir;
    const char *pack_name;
    uint32_t tp;
    int32_t only_rank;
    uint32_t lin_c;
    uint32_t exp_c;
} SpG4CliArgs;

static bool g4_parse_req(const SparkJsonDocument *doc, int32_t tc, SpGemma4Cfg *c) {
    bool ok = SpQ4JsonU32(doc, tc, "hidden_size", &c->hidden, 0u, true);
    ok = ok && SpQ4JsonU32(doc, tc, "num_hidden_layers", &c->layers, 0u, true);
    ok = ok && SpQ4JsonU32(doc, tc, "vocab_size", &c->vocab, 0u, true);
    ok = ok && SpQ4JsonU32(doc, tc, "intermediate_size", &c->inter, 0u, true);
    ok = ok && SpQ4JsonU32(doc, tc, "num_attention_heads", &c->heads, 0u, true);
    if (!ok || c->layers == 0u || c->layers > 96u || c->heads == 0u) {
        return false;
    }
    return c->hidden != 0u && c->vocab != 0u && c->inter != 0u;
}

static bool g4_parse_opt_dims(const SparkJsonDocument *doc, int32_t tc, SpGemma4Cfg *c) {
    bool ok = SpQ4JsonU32(doc, tc, "num_key_value_heads", &c->s_kvh, c->heads, false);
    ok = ok && SpQ4JsonU32(doc, tc, "head_dim", &c->s_dim, c->hidden / c->heads, false);
    ok = ok && SpQ4JsonU32(doc, tc, "num_global_key_value_heads", &c->f_kvh, c->s_kvh, false);
    ok = ok && SpQ4JsonU32(doc, tc, "global_head_dim", &c->f_dim, c->s_dim, false);
    ok = ok && SpQ4JsonU32(doc, tc, "num_experts", &c->experts, 0u, false);
    ok = ok && SpQ4JsonU32(doc, tc, "top_k_experts", &c->top_k, 0u, false);
    return ok && SpQ4JsonU32(doc, tc, "moe_intermediate_size", &c->moe_inter, 0u, false);
}

static void g4_parse_opt_flags(const SparkJsonDocument *doc, int32_t tc, SpGemma4Cfg *c) {
    int32_t tok = SparkJsonFindObjectMember(doc, tc, "sliding_window");
    uint64_t val = 0u;
    if (tok >= 0 && SparkJsonGetUInt64(doc, tok, &val) == SPARK_STATUS_OK && val <= UINT32_MAX) {
        c->window = (uint32_t)val;
    }
    tok = SparkJsonFindObjectMember(doc, tc, "attention_k_eq_v");
    bool bv = false;
    if (tok >= 0 && SparkJsonGetBoolean(doc, tok, &bv) == SPARK_STATUS_OK) {
        c->k_eq_v = bv;
    }
    tok = SparkJsonFindObjectMember(doc, tc, "model_type");
    if (tok >= 0 && SparkJsonStringEquals(doc, tok, "muse_glimmer_text")) {
        c->centered_norms = true;
    }
    tok = SparkJsonFindObjectMember(doc, tc, "layer_types");
    bool arr = tok >= 0 && SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_ARRAY) &&
               SparkJsonGetArrayElementCount(doc, tok) == c->layers;
    for (uint32_t l = 0u; l < c->layers; ++l) {
        int32_t elem = arr ? SparkJsonGetArrayElement(doc, tok, l) : -1;
        c->is_full[l] = (!arr || SparkJsonStringEquals(doc, elem, "full_attention")) ? 1u : 0u;
    }
}

static void g4_probe_ckpt(const SpCheckpoint *ckpt, SpGemma4Cfg *c) {
    char probe[SP_NAME_CAP];
    bool lm = SpFindTensor(ckpt, "model.language_model.embed_tokens.weight") != NULL;
    c->pfx = lm ? "model.language_model." : "model.";
    c->has_head = SpFindTensor(ckpt, "lm_head.weight") != NULL;
    snprintf(probe, sizeof(probe), "%slayers.0.pre_feedforward_layernorm.weight", c->pfx);
    c->pre_norm = SpFindTensor(ckpt, probe) == NULL;
    snprintf(probe, sizeof(probe), "%slayers.0.self_attn.q_norm.weight", c->pfx);
    c->has_qk_norm = SpFindTensor(ckpt, probe) != NULL;
    snprintf(probe, sizeof(probe), "%slayers.0.layer_scalar", c->pfx);
    c->has_scalar = SpFindTensor(ckpt, probe) != NULL;
    snprintf(probe, sizeof(probe), "%slayers.0.self_attn.gate_proj.weight", c->pfx);
    c->has_attn_gate = SpFindTensor(ckpt, probe) != NULL;
    snprintf(probe, sizeof(probe), "%slayers.0.mlp.gate_up_proj.weight", c->pfx);
    c->fused_mlp = SpFindTensor(ckpt, probe) != NULL;
    snprintf(probe, sizeof(probe), "%slayers.0.experts.gate_up_proj", c->pfx);
    c->has_moe = c->experts > 0u && SpFindTensor(ckpt, probe) != NULL;
}

static bool g4_load_cfg(const char *source_dir, const SpCheckpoint *ckpt, SpGemma4Cfg *c) {
    SparkJsonDocument doc;
    char path[SP_PATH_CAP];
    memset(c, 0, sizeof(*c));
    c->lin_codec = SPARK_WEIGHT_CODEC_BF16;
    c->exp_codec = SPARK_WEIGHT_CODEC_BF16;
    SparkJsonDocumentReset(&doc);
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
        return false;
    }
    int32_t root = SparkJsonGetRootToken(&doc);
    int32_t tc = SparkJsonFindObjectMember(&doc, root, "text_config");
    if (tc < 0) {
        tc = root;
    }
    bool ok = g4_parse_req(&doc, tc, c) && g4_parse_opt_dims(&doc, tc, c);
    if (ok) {
        g4_parse_opt_flags(&doc, tc, c);
    }
    SparkJsonDocumentDestroy(&doc);
    if (!ok) {
        return false;
    }
    g4_probe_ckpt(ckpt, c);
    if (c->s_kvh == 0u || c->s_dim == 0u || c->f_kvh == 0u || c->f_dim == 0u) {
        return false;
    }
    return !c->has_moe || (c->top_k > 0u && c->moe_inter > 0u);
}

static bool g4_alloc_cols_q(const SpG4EmitCtx *ctx, const char *src, const char *dst, const SpG4ColSlice *sl) {
    uint64_t need = (uint64_t)sl->rows * sl->tot_c * sizeof(uint16_t);
    const uint8_t *sp = SpQ4TypedRaw(ctx->ckpt, src, SP_DTYPE_BF16, need);
    uint16_t *dp = sp != NULL ? (uint16_t *)calloc((size_t)sl->rows * sl->pad_c, sizeof(uint16_t)) : NULL;
    bool ok = dp != NULL && sl->c0 <= sl->tot_c && sl->real_c <= sl->tot_c - sl->c0;
    ok = ok && sl->real_c <= sl->pad_c;
    for (uint32_t r = 0u; ok && r < sl->rows; ++r) {
        memcpy(dp + (size_t)r * sl->pad_c, sp + ((size_t)r * sl->tot_c + sl->c0) * sizeof(uint16_t),
               (size_t)sl->real_c * sizeof(uint16_t));
    }
    ok = ok && SpEmitQuantBf16(ctx->w, dst, dp, 1u, sl->rows, sl->pad_c, ctx->c->lin_codec, false);
    free(dp);
    return ok;
}

static uint32_t g4_qkv_seg(uint32_t global_row, uint32_t qw, uint32_t kvw, uint32_t seg_out[3]) {
    if (global_row < qw) {
        seg_out[0] = qw;
        seg_out[1] = global_row;
        seg_out[2] = qw - global_row;
        return 0u;
    }
    if (global_row < qw + kvw) {
        seg_out[0] = kvw;
        seg_out[1] = global_row - qw;
        seg_out[2] = qw + kvw - global_row;
        return 1u;
    }
    seg_out[0] = kvw;
    seg_out[1] = global_row - qw - kvw;
    seg_out[2] = qw + 2u * kvw - global_row;
    return 2u;
}

static bool g4_alloc_qkv(const SpG4EmitCtx *ctx, uint32_t l) {
    const SpGemma4Cfg *c = ctx->c;
    bool full = c->is_full[l] != 0u;
    bool keqv = full && c->k_eq_v;
    uint32_t hd = full ? c->f_dim : c->s_dim;
    uint32_t kvh = full ? c->f_kvh : c->s_kvh;
    uint32_t qw = c->heads * hd;
    uint32_t kvw = kvh * hd;
    uint32_t fused = qw + (keqv ? kvw : 2u * kvw);
    uint32_t nr = fused / ctx->tp;
    uint32_t r0 = ctx->rank * nr;
    char names[3][SP_NAME_CAP];
    char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint16_t *buf = (uint16_t *)malloc((size_t)nr * c->hidden * sizeof(uint16_t));
    uint32_t done = 0u;
    bool ok = buf != NULL && (fused % ctx->tp) == 0u;
    snprintf(names[0], sizeof(names[0]), "%slayers.%u.self_attn.q_proj.weight", c->pfx, l);
    snprintf(names[1], sizeof(names[1]), "%slayers.%u.self_attn.k_proj.weight", c->pfx, l);
    snprintf(names[2], sizeof(names[2]), "%slayers.%u.self_attn.v_proj.weight", c->pfx, l);
    snprintf(dst, sizeof(dst), "layers.%u.attn_qkv", l);
    while (ok && done < nr) {
        uint32_t seg[3];
        uint32_t which = g4_qkv_seg(r0 + done, qw, kvw, seg);
        uint32_t take = seg[2] > (nr - done) ? (nr - done) : seg[2];
        ok = SpCopyBfRows(ctx->ckpt, names[which], seg[0], c->hidden, seg[1], take, buf + (size_t)done * c->hidden);
        done += take;
    }
    ok = ok && SpEmitQuantBf16(ctx->w, dst, buf, 1u, nr, c->hidden, c->lin_codec, false);
    free(buf);
    return ok;
}

static bool g4_emit_moe_meta(const SpG4EmitCtx *ctx, uint32_t l) {
    const SpGemma4Cfg *c = ctx->c;
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const char *f32_pairs[5][2] = {
        { "router.scale", "router_scale" },
        { "router.per_expert_scale", "expert_scale" },
        { "post_feedforward_layernorm_1.weight", "post_ff_norm_1" },
        { "pre_feedforward_layernorm_2.weight", "pre_ff_norm_2" },
        { "post_feedforward_layernorm_2.weight", "post_ff_norm_2" },
    };
    snprintf(s, sizeof(s), "%slayers.%u.router.proj.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.router_proj", l);
    if (!SpEmitBfRows(ctx->w, ctx->ckpt, s, d, c->experts, c->hidden, 0u, c->experts, false)) {
        return false;
    }
    for (uint32_t i = 0u; i < 5u; ++i) {
        uint32_t len = (i == 1u) ? c->experts : c->hidden;
        snprintf(s, sizeof(s), "%slayers.%u.%s", c->pfx, l, f32_pairs[i][0]);
        snprintf(d, sizeof(d), "layers.%u.%s", l, f32_pairs[i][1]);
        if (!SpREmitF(ctx->w, ctx->ckpt, s, d, len, 0u, len, 0u)) {
            return false;
        }
    }
    return true;
}

static bool g4_emit_moe_weights(
    const SpG4EmitCtx *ctx, uint32_t l, const uint16_t *b1, const uint16_t *b3, const uint8_t *rdn)
{
    const SpGemma4Cfg *c = ctx->c;
    uint32_t le = c->experts / ctx->tp;
    size_t elems = (size_t)c->moe_inter * c->hidden;
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(d, sizeof(d), "layers.%u.moe_w1", l);
    bool ok = SpEmitQuantBf16(ctx->w, d, b1, le, c->moe_inter, c->hidden, c->exp_codec, false);
    snprintf(d, sizeof(d), "layers.%u.moe_w3", l);
    ok = ok && SpEmitQuantBf16(ctx->w, d, b3, le, c->moe_inter, c->hidden, c->exp_codec, false);
    snprintf(d, sizeof(d), "layers.%u.moe_w2", l);
    if (ok) {
        const uint16_t *dn_ptr = (const uint16_t *)(rdn + (size_t)(ctx->rank * le) * elems * sizeof(uint16_t));
        ok = SpEmitQuantBf16(ctx->w, d, dn_ptr, le, c->hidden, c->moe_inter, c->exp_codec, false);
    }
    return ok;
}

static bool g4_alloc_moe(const SpG4EmitCtx *ctx, uint32_t l) {
    const SpGemma4Cfg *c = ctx->c;
    uint32_t le = c->experts / ctx->tp;
    uint32_t e0 = ctx->rank * le;
    size_t elems = (size_t)c->moe_inter * c->hidden;
    char s[SP_NAME_CAP];
    if ((c->experts % ctx->tp) != 0u || !g4_emit_moe_meta(ctx, l)) {
        return false;
    }
    uint16_t *b1 = (uint16_t *)malloc((size_t)le * elems * sizeof(uint16_t));
    uint16_t *b3 = (uint16_t *)malloc((size_t)le * elems * sizeof(uint16_t));
    snprintf(s, sizeof(s), "%slayers.%u.experts.gate_up_proj", c->pfx, l);
    const uint8_t *rgu =
        SpQ4TypedRaw(ctx->ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * 2u * elems * sizeof(uint16_t));
    snprintf(s, sizeof(s), "%slayers.%u.experts.down_proj", c->pfx, l);
    const uint8_t *rdn = SpQ4TypedRaw(ctx->ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * elems * sizeof(uint16_t));
    bool ok = b1 != NULL && b3 != NULL && rgu != NULL && rdn != NULL;
    for (uint32_t i = 0u; ok && i < le; ++i) {
        const uint16_t *ep = (const uint16_t *)rgu + (size_t)(e0 + i) * 2u * elems;
        memcpy(b1 + (size_t)i * elems, ep, elems * sizeof(uint16_t));
        memcpy(b3 + (size_t)i * elems, ep + elems, elems * sizeof(uint16_t));
    }
    ok = ok && g4_emit_moe_weights(ctx, l, b1, b3, rdn);
    free(b1);
    free(b3);
    return ok;
}

static bool g4_emit_ff_norms(const SpG4EmitCtx *ctx, uint32_t l, float nadd) {
    const SpGemma4Cfg *c = ctx->c;
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    if (c->pre_norm) {
        snprintf(s, sizeof(s), "%slayers.%u.post_attention_layernorm.weight", c->pfx, l);
        snprintf(d, sizeof(d), "layers.%u.pre_ff_norm", l);
        return SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, c->hidden, nadd);
    }
    static const char *const kPairs[3][2] = {
        { "post_attention_layernorm.weight", "post_attn_norm" },
        { "pre_feedforward_layernorm.weight", "pre_ff_norm" },
        { "post_feedforward_layernorm.weight", "post_ff_norm" },
    };
    for (uint32_t i = 0u; i < 3u; ++i) {
        snprintf(s, sizeof(s), "%slayers.%u.%s", c->pfx, l, kPairs[i][0]);
        snprintf(d, sizeof(d), "layers.%u.%s", l, kPairs[i][1]);
        if (!SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, c->hidden, nadd)) {
            return false;
        }
    }
    return true;
}

static bool g4_emit_layer_norms(const SpG4EmitCtx *ctx, uint32_t l) {
    const SpGemma4Cfg *c = ctx->c;
    uint32_t hd = c->is_full[l] != 0u ? c->f_dim : c->s_dim;
    float nadd = c->centered_norms ? 1.0f : 0.0f;
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "%slayers.%u.input_layernorm.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.input_norm", l);
    if (!SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, c->hidden, nadd) || !g4_emit_ff_norms(ctx, l, nadd)) {
        return false;
    }
    if (c->has_scalar) {
        snprintf(s, sizeof(s), "%slayers.%u.layer_scalar", c->pfx, l);
        snprintf(d, sizeof(d), "layers.%u.layer_scalar", l);
        if (!SpREmitF(ctx->w, ctx->ckpt, s, d, 1u, 0u, 1u, 0u)) {
            return false;
        }
    }
    if (!c->has_qk_norm) {
        return true;
    }
    snprintf(s, sizeof(s), "%slayers.%u.self_attn.q_norm.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.attn_q_norm", l);
    if (!SpREmitF(ctx->w, ctx->ckpt, s, d, hd, 0u, hd, 0u)) {
        return false;
    }
    snprintf(s, sizeof(s), "%slayers.%u.self_attn.k_norm.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.attn_k_norm", l);
    return SpREmitF(ctx->w, ctx->ckpt, s, d, hd, 0u, hd, 0u);
}

static bool g4_alloc_ffn(const SpG4EmitCtx *ctx, uint32_t l) {
    const SpGemma4Cfg *c = ctx->c;
    uint32_t ffn_real = c->inter / ctx->tp;
    uint32_t ffn_pad = ((ffn_real + 63u) / 64u) * 64u;
    uint16_t *bgu = (uint16_t *)calloc((size_t)2u * ffn_pad * c->hidden, sizeof(uint16_t));
    char s[SP_NAME_CAP];
    char s2[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    SpG4ColSlice dn_slice = { c->hidden, c->inter, ctx->rank * ffn_real, ffn_real, ffn_pad };
    bool ok = bgu != NULL;
    if (ok && c->fused_mlp) {
        snprintf(s, sizeof(s), "%slayers.%u.mlp.gate_up_proj.weight", c->pfx, l);
        ok = SpCopyBfRows(ctx->ckpt, s, 2u * c->inter, c->hidden, ctx->rank * ffn_real, ffn_real, bgu) &&
             SpCopyBfRows(ctx->ckpt, s, 2u * c->inter, c->hidden, c->inter + ctx->rank * ffn_real, ffn_real,
                              bgu + (size_t)ffn_pad * c->hidden);
    } else if (ok) {
        snprintf(s, sizeof(s), "%slayers.%u.mlp.gate_proj.weight", c->pfx, l);
        snprintf(s2, sizeof(s2), "%slayers.%u.mlp.up_proj.weight", c->pfx, l);
        ok = SpCopyBfRows(ctx->ckpt, s, c->inter, c->hidden, ctx->rank * ffn_real, ffn_real, bgu) &&
             SpCopyBfRows(ctx->ckpt, s2, c->inter, c->hidden, ctx->rank * ffn_real, ffn_real,
                              bgu + (size_t)ffn_pad * c->hidden);
    }
    snprintf(d, sizeof(d), "layers.%u.ffn_gate_up", l);
    ok = ok && SpEmitQuantBf16(ctx->w, d, bgu, 1u, 2u * ffn_pad, c->hidden, c->lin_codec, false);
    free(bgu);
    if (!ok) {
        return false;
    }
    snprintf(s, sizeof(s), "%slayers.%u.mlp.down_proj.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.ffn_down", l);
    return g4_alloc_cols_q(ctx, s, d, &dn_slice);
}

static bool g4_alloc_attn_gate(const SpG4EmitCtx *ctx, uint32_t l, uint32_t qw, uint32_t ql) {
    const SpGemma4Cfg *c = ctx->c;
    uint16_t *bg = (uint16_t *)malloc((size_t)ql * c->hidden * sizeof(uint16_t));
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "%slayers.%u.self_attn.gate_proj.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.attn_gate", l);
    bool ok = bg != NULL && SpCopyBfRows(ctx->ckpt, s, qw, c->hidden, ctx->rank * ql, ql, bg) &&
              SpEmitQuantBf16(ctx->w, d, bg, 1u, ql, c->hidden, c->lin_codec, false);
    free(bg);
    return ok;
}

static bool g4_emit_layer(const SpG4EmitCtx *ctx, uint32_t l) {
    const SpGemma4Cfg *c = ctx->c;
    uint32_t hd = c->is_full[l] != 0u ? c->f_dim : c->s_dim;
    uint32_t qw = c->heads * hd;
    uint32_t ql = qw / ctx->tp;
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    SpG4ColSlice o_slice = { c->hidden, qw, ctx->rank * ql, ql, ql };
    if (!g4_emit_layer_norms(ctx, l) || !g4_alloc_qkv(ctx, l)) {
        return false;
    }
    if (c->has_attn_gate && !g4_alloc_attn_gate(ctx, l, qw, ql)) {
        return false;
    }
    snprintf(s, sizeof(s), "%slayers.%u.self_attn.o_proj.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.attn_out", l);
    if (!g4_alloc_cols_q(ctx, s, d, &o_slice) || !g4_alloc_ffn(ctx, l)) {
        return false;
    }
    return !c->has_moe || g4_alloc_moe(ctx, l);
}

static const char *g4_codec_name(const SpGemma4Cfg *c) {
    if (c->lin_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) {
        return "nvfp4_e2m1";
    }
    if (c->lin_codec == SPARK_WEIGHT_CODEC_FP8_E4M3) {
        return "fp8_e4m3";
    }
    if (c->has_moe && c->exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) {
        return "bf16_nvfp4";
    }
    return "bf16";
}

static void g4_format_cfg_json(const SpG4EmitCtx *ctx, char *cfg, size_t cap) {
    const SpGemma4Cfg *c = ctx->c;
    uint32_t vr = c->vocab / ctx->tp;
    uint32_t ffn_real = c->inter / ctx->tp;
    uint32_t ffn_pad = ((ffn_real + 63u) / 64u) * 64u;
    if (c->has_moe) {
        uint32_t le = c->experts / ctx->tp;
        snprintf(cfg, cap, "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
                 "\"vocab_first\":%u,\"vocab_rows\":%u,\"sliding_window\":%u,\"ffn_rows\":%u,"
                 "\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u",
                 ctx->tp, ctx->rank, c->hidden, c->layers, c->vocab, ctx->rank * vr, vr, c->window, ffn_pad,
                 c->experts, le, ctx->rank * le, c->top_k);
    } else {
        snprintf(cfg, cap, "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
                 "\"vocab_first\":%u,\"vocab_rows\":%u,\"sliding_window\":%u,\"ffn_rows\":%u",
                 ctx->tp, ctx->rank, c->hidden, c->layers, c->vocab, ctx->rank * vr, vr, c->window, ffn_pad);
    }
}

static void g4_release_writer(SpRankWriter *w) {
    free(w->entries);
    w->entries = NULL;
}

static bool g4_pack_rank(const SpCheckpoint *ckpt, const SpGemma4Cfg *c, const SpG4CliArgs *args, uint32_t rank) {
    uint32_t vr = c->vocab / args->tp;
    SpRankWriter w;
    char s[SP_NAME_CAP];
    char cfg[768];
    const char *cn = g4_codec_name(c);
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack", args->out_dir, args->pack_name, args->tp,
             rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.tp%u.rank%02u.pack.payload", args->out_dir, args->pack_name,
             args->tp, rank);
    w.payload_fp = fopen(w.payload_path, "wb");
    if (w.payload_fp == NULL) {
        return false;
    }
    SpG4EmitCtx ctx = { &w, ckpt, c, args->tp, rank };
    snprintf(s, sizeof(s), "%sembed_tokens.weight", c->pfx);
    bool ok = SpBfRowSlice(&w, ckpt, s, "embed", c->vocab, c->hidden, rank * vr, vr);
    if (ok && c->has_head) {
        ok = SpBfRowSlice(&w, ckpt, "lm_head.weight", "head", c->vocab, c->hidden, rank * vr, vr);
    }
    snprintf(s, sizeof(s), "%snorm.weight", c->pfx);
    ok = ok && SpREmitF(&w, ckpt, s, "head_norm", c->hidden, 0u, c->hidden, 0u);
    for (uint32_t l = 0u; ok && l < c->layers; ++l) {
        ok = g4_emit_layer(&ctx, l);
    }
    g4_format_cfg_json(&ctx, cfg, sizeof(cfg));
    if (ok) {
        ok = SpWriterFinalizeJson(&w, cfg, cn);
    }
    if (ok) {
        printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, cn);
    } else {
        SpWriterCleanupPayload(&w);
    }
    g4_release_writer(&w);
    return ok;
}

static bool g4_tp_valid(uint32_t tp) {
    return tp == 1u || tp == 2u || tp == 4u || tp == 8u || tp == 16u;
}

static int32_t g4_parse_flag(const char *flag, const char *val, SpG4CliArgs *args) {
    if (strcmp(flag, "--source") == 0) {
        args->source_dir = val;
        return 1;
    }
    if (strcmp(flag, "--out") == 0) {
        args->out_dir = val;
        return 1;
    }
    if (strcmp(flag, "--name") == 0) {
        args->pack_name = val;
        return 1;
    }
    if (strcmp(flag, "--tp") == 0) {
        return SpParseArgU32(val, &args->tp) ? 1 : -1;
    }
    if (strcmp(flag, "--rank") == 0) {
        return SpParseRankArg(val, &args->only_rank) ? 1 : -1;
    }
    if (strcmp(flag, "--dtype") == 0) {
        return SpParseDtypeFlag(val, &args->lin_c, false) ? 1 : -1;
    }
    if (strcmp(flag, "--expert-dtype") == 0) {
        return SpParseDtypeFlag(val, &args->exp_c, false) ? 1 : -1;
    }
    return 0;
}

static int32_t g4_parse_cli(int32_t argc, char **argv, SpG4CliArgs *args) {
    bool aok = true;
    memset(args, 0, sizeof(*args));
    args->pack_name = "gemma4";
    args->tp = 1u;
    args->only_rank = -1;
    args->lin_c = SPARK_WEIGHT_CODEC_BF16;
    for (int32_t i = 0; i < argc; i += 2) {
        int32_t rc = (i + 1 < argc) ? g4_parse_flag(argv[i], argv[i + 1], args) : 0;
        if (rc == 0) {
            fprintf(stderr, "sparkpipe_pack pack-gemma4: unexpected argument %s\n", argv[i]);
            return 2;
        }
        aok = aok && (rc > 0);
    }
    bool paths_ok = aok && args->source_dir != NULL && args->out_dir != NULL && SpIsSafeName(args->pack_name);
    if (!paths_ok || !g4_tp_valid(args->tp) || args->only_rank >= (int32_t)args->tp) {
        fprintf(stderr, "usage: sparkpipe_pack pack-gemma4 --source <dir> --out <dir>"
                " [--tp 1|2|4|8|16] [--rank R] [--name gemma4]"
                " [--dtype bf16|fp8|nvfp4] [--expert-dtype bf16|fp8|nvfp4]\n");
        return 2;
    }
    return 0;
}

static bool g4_cfg_tp_ok(const SpGemma4Cfg *c, uint32_t tp) {
    if ((c->vocab % tp) != 0u || (c->heads % tp) != 0u || (c->inter % tp) != 0u) {
        return false;
    }
    return !c->has_moe || (c->experts % tp) == 0u;
}

static int32_t SpCmdPackGemma4(int32_t argc, char **argv) {
    SpG4CliArgs args;
    SpGemma4Cfg c;
    SpCheckpoint ckpt;
    int32_t parse_rc = g4_parse_cli(argc, argv, &args);
    if (parse_rc != 0) {
        return parse_rc;
    }
    memset(&ckpt, 0, sizeof(ckpt));
    if (!SpCheckpointLoad(args.source_dir, &ckpt)) {
        return 1;
    }
    if (!g4_load_cfg(args.source_dir, &ckpt, &c) || !g4_cfg_tp_ok(&c, args.tp) || !SpMakeDirs(args.out_dir)) {
        fprintf(stderr, "sparkpipe_pack pack-gemma4: invalid config or tp=%u in %s\n", args.tp, args.source_dir);
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    c.lin_codec = args.lin_c;
    c.exp_codec = args.exp_c != 0u ? args.exp_c : args.lin_c;
    uint32_t r_beg = args.only_rank >= 0 ? (uint32_t)args.only_rank : 0u;
    uint32_t r_end = args.only_rank >= 0 ? (uint32_t)args.only_rank + 1u : args.tp;
    bool ok = true;
    for (uint32_t r = r_beg; ok && r < r_end; ++r) {
        ok = g4_pack_rank(&ckpt, &c, &args, r);
    }
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
