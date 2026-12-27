#ifndef SPARKPIPE_PACK_QWEN4_H
#define SPARKPIPE_PACK_QWEN4_H
#ifdef SP_PACK_HDR_SIZE

typedef struct SpQwen4Cfg {
    const char *pfx;
    uint32_t hidden, layers, vocab, full_period, full_phase, heads, kv_heads, head_dim;
    uint32_t gdn_key_heads, gdn_value_heads, gdn_key_dim, gdn_value_dim, dense_inter;
    uint32_t experts, top_k, moe_inter, shared_inter, hc_streams, hc_lowrank;
    uint32_t index_heads, index_dim, index_budget, index_ratio;
    uint32_t ple_layer, ple_eos, ple_shards, ple_shard_rows, ple_head_dim, ple_conv, lin_codec;
    bool has_hc, has_moe, is_fp8, has_indexer, has_ple, ple_fp8;
    bool nvfp4_experts, fp8_experts, fused_experts;
} SpQwen4Cfg;

typedef struct QwenCfgField {
    const char *k;
    uint32_t *p;
    int64_t dr;
} QwenCfgField;

typedef struct QwenF32Spec {
    const char *src, *dst;
    uint32_t off, cnt;
    float add;
} QwenF32Spec;

typedef struct QwenPadSpec {
    const char *src, *dst;
    uint32_t rows, tot_cols, col0, real_cols, dst_cols, codec;
} QwenPadSpec;

typedef struct QwenPackCtx {
    SpPackCliCommon cli;
    uint32_t req_dtype;
    SpCheckpoint ckpt;
    SpQwen4Cfg cfg;
    SpRankWriter w;
    uint8_t *scratch_base;
    size_t scratch_cap, scratch_off;
    uint32_t cur_layer, cur_rank;
    bool ckpt_loaded;
} QwenPackCtx;

#define SpQ4Find SpNeedTensor

static const uint8_t *SpQ4TypedRaw(const SpCheckpoint *ckpt, const char *name,
    SpSrcDtype want, uint64_t expected)
{
    const SpTensorMeta *tm = SpNeedTensor(ckpt, name);
    if (tm == 0 || tm->dtype != want)
        return 0;
    size_t w = SpSrcDtypeWidth(want);
    uint64_t elems = SpR1Elems(tm);
    if (w == 0u || elems > UINT64_MAX / w || elems * w != expected)
        return 0;
    return SpRawBytes(ckpt, tm, expected);
}

static bool QwenIsJsonNull(const SparkJsonDocument *doc, int32_t tok)
{
    if (tok < 0 || doc->tokens[tok].type != SPARK_JSON_TOKEN_PRIMITIVE)
        return false;
    size_t len = (size_t)(doc->tokens[tok].end - doc->tokens[tok].start);
    size_t nlen = sizeof("null") - 1u;
    return len == nlen && memcmp(doc->text + doc->tokens[tok].start, "null", nlen) == 0;
}

static bool QwenJsonReadU32(const SparkJsonDocument *doc, int32_t obj,
    const char *key, uint32_t *out, int64_t def_or_req)
{
    int32_t tok = obj >= 0 ? SparkJsonFindObjectMember(doc, obj, key) : -1;
    if (tok >= 0 && !QwenIsJsonNull(doc, tok)) {
        uint64_t u = 0u;
        if (SparkJsonGetUInt64(doc, tok, &u) != SPARK_STATUS_OK || u > UINT32_MAX)
            return false;
        *out = (uint32_t)u;
        return true;
    }
    if (def_or_req < 0) {
        fprintf(stderr, "sparkpipe_pack pack-qwen4: missing config key %s\n", key);
        return false;
    }
    *out = (uint32_t)def_or_req;
    return true;
}

#define SpQ4JsonU32(doc, obj, key, out, def, req) \
    QwenJsonReadU32((doc), (obj), (key), (out), (req) ? -1 : (int64_t)(uint32_t)(def))

static void *QwenTakeBuf(QwenPackCtx *ctx, size_t count, size_t elem_sz, bool zero)
{
    if (ctx == 0 || ctx->scratch_base == 0 || (elem_sz != 0u && count > (SIZE_MAX - 64u) / elem_sz))
        return 0;
    size_t raw = count * elem_sz, need = raw == 0u ? 1u : raw;
    size_t aligned = (need + 63u) & ~(size_t)63u;
    if (aligned > ctx->scratch_cap - ctx->scratch_off)
        return 0;
    uint8_t *ptr = ctx->scratch_base + ctx->scratch_off;
    ctx->scratch_off += aligned;
    if (zero)
        memset(ptr, 0, need);
    return ptr;
}

static const char *QwenLyrSrc(const QwenPackCtx *ctx, char buf[SP_NAME_CAP], const char *sfx)
{
    snprintf(buf, SP_NAME_CAP, "%slayers.%u.%s", ctx->cfg.pfx, ctx->cur_layer, sfx);
    return buf;
}

static const char *QwenLyrDst(const QwenPackCtx *ctx, char buf[128], const char *sfx)
{
    snprintf(buf, 128u, "layers.%u.%s", ctx->cur_layer, sfx);
    return buf;
}

static const uint8_t *QwenLyrRaw(const QwenPackCtx *ctx, const char *sfx, uint64_t bytes)
{
    char s[SP_NAME_CAP];
    return SpQ4TypedRaw(&ctx->ckpt, QwenLyrSrc(ctx, s, sfx), SP_DTYPE_BF16, bytes);
}

static bool QwenParseCoreJson(const SparkJsonDocument *doc, int32_t tc, SpQwen4Cfg *c)
{
    const QwenCfgField tbl[] = {
        { "hidden_size", &c->hidden, -1 }, { "num_hidden_layers", &c->layers, -1 },
        { "vocab_size", &c->vocab, -1 }, { "num_attention_heads", &c->heads, -1 },
        { "num_key_value_heads", &c->kv_heads, -1 }, { "head_dim", &c->head_dim, 256 },
        { "full_attention_interval", &c->full_period, 4 },
        { "linear_num_key_heads", &c->gdn_key_heads, 16 },
        { "linear_num_value_heads", &c->gdn_value_heads, 32 },
        { "linear_key_head_dim", &c->gdn_key_dim, 128 },
        { "linear_value_head_dim", &c->gdn_value_dim, 128 },
        { "intermediate_size", &c->dense_inter, 0 }, { "num_experts", &c->experts, 0 },
        { "num_experts_per_tok", &c->top_k, 0 }, { "moe_intermediate_size", &c->moe_inter, 0 },
        { "shared_expert_intermediate_size", &c->shared_inter, 0 },
        { "index_topk", &c->index_budget, 2048 }, { "index_compress_ratio", &c->index_ratio, 4 }
    };
    for (size_t i = 0u; i < 18u; ++i) {
        if (!QwenJsonReadU32(doc, tc, tbl[i].k, tbl[i].p, tbl[i].dr))
            return false;
    }
    return true;
}

static bool QwenCheckDims(SpQwen4Cfg *c)
{
    if (c->hidden == 0u || (c->hidden % 16u) != 0u || c->layers == 0u)
        return false;
    if (c->vocab == 0u || c->heads == 0u || c->kv_heads == 0u || c->head_dim == 0u)
        return false;
    if (c->full_period == 0u || c->gdn_key_heads == 0u || c->gdn_value_heads == 0u)
        return false;
    if (c->gdn_key_dim == 0u || c->gdn_value_dim == 0u || c->index_budget == 0u || c->index_ratio == 0u)
        return false;
    c->has_moe = (c->experts > 0u);
    if (!c->has_moe)
        return c->dense_inter != 0u;
    if (c->top_k == 0u || c->top_k > c->experts || c->shared_inter == 0u)
        return false;
    return c->moe_inter != 0u && (c->moe_inter % 16u) == 0u;
}

static void QwenParsePhaseEos(const SparkJsonDocument *doc, int32_t root, int32_t tc, SpQwen4Cfg *c)
{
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
    if (tok < 0)
        tok = SparkJsonFindObjectMember(doc, root, "eos_token_id");
    if (tok >= 0 && SparkJsonGetUInt32(doc, tok, &c->ple_eos) != SPARK_STATUS_OK &&
        SparkJsonGetArrayElementCount(doc, tok) > 0u)
        (void)SparkJsonGetUInt32(doc, SparkJsonGetArrayElement(doc, tok, 0u), &c->ple_eos);
}

static bool QwenProbeHcIdx(const SpCheckpoint *ckpt, SpQwen4Cfg *c)
{
    char p[SP_NAME_CAP], np[SP_NAME_CAP];
    c->pfx = SpFindTensor(ckpt, "model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    snprintf(p, sizeof(p), "%shyper_connection_mixer.input_mix_weight_down.weight", c->pfx);
    const SpTensorMeta *tm = SpFindTensor(ckpt, p);
    c->hc_streams = 1u;
    if (tm != 0) {
        if (tm->ndim != 2u || tm->shape[0] == 0u || tm->shape[0] > UINT32_MAX)
            return false;
        if (tm->shape[1] == 0u || (tm->shape[1] % c->hidden) != 0u || (tm->shape[1] / c->hidden) > UINT32_MAX)
            return false;
        c->has_hc = true;
        c->hc_lowrank = (uint32_t)tm->shape[0];
        c->hc_streams = (uint32_t)(tm->shape[1] / c->hidden);
    }
    snprintf(p, sizeof(p), "%slayers.%u.self_attn.indexer.index_qk_proj.weight", c->pfx, c->full_phase);
    tm = SpFindTensor(ckpt, p);
    if (tm == 0 || tm->ndim != 2u)
        return true;
    snprintf(np, sizeof(np), "%slayers.%u.self_attn.indexer.q_layernorm.weight", c->pfx, c->full_phase);
    const SpTensorMeta *qn = SpQ4Find(ckpt, np);
    if (qn == 0 || qn->ndim != 1u || qn->shape[0] == 0u || qn->shape[0] > UINT32_MAX)
        return false;
    uint64_t d = qn->shape[0];
    if (tm->shape[0] < 2ull * d || (tm->shape[0] % d) != 0u || (tm->shape[0] / d) - 1u > UINT32_MAX)
        return false;
    c->has_indexer = true;
    c->index_dim = (uint32_t)d;
    c->index_heads = (uint32_t)(tm->shape[0] / d) - 1u;
    return true;
}

static bool QwenProbePleLayer(const SpCheckpoint *ckpt, SpQwen4Cfg *c, uint32_t l)
{
    char p[SP_NAME_CAP];
    c->has_ple = true;
    c->ple_layer = l;
    snprintf(p, sizeof(p), "%slayers.%u.ple.conv1d.weight", c->pfx, l);
    const SpTensorMeta *cv = SpQ4Find(ckpt, p);
    snprintf(p, sizeof(p), "%slayers.%u.ple.ple_embedding.ngram_embedding.shard_0.weight", c->pfx, l);
    const SpTensorMeta *s0 = SpQ4Find(ckpt, p);
    if (cv == 0 || cv->ndim < 2u || s0 == 0 || s0->ndim != 2u)
        return false;
    uint64_t cw = cv->shape[cv->ndim - 1u];
    if (cw == 0u || cw > UINT32_MAX || s0->shape[0] == 0u || s0->shape[0] > UINT32_MAX)
        return false;
    if (s0->shape[1] == 0u || s0->shape[1] > UINT32_MAX)
        return false;
    c->ple_conv = (uint32_t)cw;
    c->ple_shard_rows = (uint32_t)s0->shape[0];
    c->ple_head_dim = (uint32_t)s0->shape[1];
    c->ple_fp8 = (s0->dtype == SP_DTYPE_F8_E4M3);
    uint32_t s = 0u;
    while (s < 512u) {
        snprintf(p, sizeof(p), "%slayers.%u.ple.ple_embedding.ngram_embedding.shard_%u.weight", c->pfx, l, s);
        if (SpFindTensor(ckpt, p) == 0)
            break;
        ++s;
    }
    c->ple_shards = s;
    return s != 0u;
}

static bool QwenProbePleMlp(const SpCheckpoint *ckpt, SpQwen4Cfg *c)
{
    char p[SP_NAME_CAP];
    for (uint32_t l = 0u; l < c->layers; ++l) {
        snprintf(p, sizeof(p), "%slayers.%u.ple.key_proj.weight", c->pfx, l);
        if (SpFindTensor(ckpt, p) != 0) {
            if (!QwenProbePleLayer(ckpt, c, l))
                return false;
            break;
        }
    }
    if (c->has_moe) {
        snprintf(p, sizeof(p), "%slayers.0.mlp.experts.0.gate_proj.weight", c->pfx);
        const SpTensorMeta *tm = SpFindTensor(ckpt, p);
        if (tm != 0) {
            c->nvfp4_experts = (tm->dtype == SP_DTYPE_U8);
            c->fp8_experts = (tm->dtype == SP_DTYPE_F8_E4M3);
            return true;
        }
        snprintf(p, sizeof(p), "%slayers.0.mlp.experts.gate_up_proj", c->pfx);
        c->fused_experts = true;
        return SpQ4Find(ckpt, p) != 0;
    }
    snprintf(p, sizeof(p), "%slayers.0.mlp.gate_proj.weight", c->pfx);
    const SpTensorMeta *tm = SpQ4Find(ckpt, p);
    if (tm == 0)
        return false;
    c->is_fp8 = (tm->dtype == SP_DTYPE_F8_E4M3);
    c->lin_codec = c->is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
    return true;
}

static bool QwenLoadCfg(const char *source_dir, const SpCheckpoint *ckpt, SpQwen4Cfg *c)
{
    SparkJsonDocument doc;
    int32_t root = -1, tc = -1;
    memset(c, 0, sizeof(*c));
    if (!sp_pack_load_cfg_json(source_dir, &doc, &root, &tc))
        return false;
    bool ok = QwenParseCoreJson(&doc, tc, c) && QwenCheckDims(c);
    if (ok)
        QwenParsePhaseEos(&doc, root, tc, c);
    SparkJsonDocumentDestroy(&doc);
    return ok && QwenProbeHcIdx(ckpt, c) && QwenProbePleMlp(ckpt, c);
}

static size_t QwenScratchCap(const SpQwen4Cfg *c, uint32_t tp)
{
    size_t H = c->hidden, le = c->has_moe ? (c->experts / tp) : 0u;
    size_t rows = (size_t)c->hc_streams * H + c->head_dim + c->index_dim;
    size_t attn = ((size_t)(c->heads + c->kv_heads) * c->head_dim * 2u) / tp;
    size_t gdn = ((size_t)c->gdn_key_heads * c->gdn_key_dim + (size_t)c->gdn_value_heads * c->gdn_value_dim) * 2u / tp;
    size_t ffn = c->has_moe ? ((c->shared_inter / tp) + 32u) : (((c->dense_inter / tp) + 256u) * 2u);
    if (attn > rows)
        rows = attn;
    if (gdn > rows)
        rows = gdn;
    if (ffn > rows)
        rows = ffn;
    size_t cap = rows * (H * 4u + 64u) + (le + 4u) * 64u;
    if (c->has_moe && c->fp8_experts)
        cap += le * (size_t)c->moe_inter * (H + 32u) + le * (H + c->moe_inter) * 32u;
    return cap + 8192u;
}

static bool QwenEmitF32Slice(SpRankWriter *w, const SpCheckpoint *ckpt,
    const QwenF32Spec *spec, float *stage)
{
    const SpTensorMeta *tm = SpQ4Find(ckpt, spec->src);
    uint64_t elems = SpR1Elems(tm);
    const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, elems, false);
    if (raw == 0 || spec->off > elems || spec->cnt > elems - spec->off)
        return false;
    float sbuf[32768], *buf = stage != 0 ? stage : (spec->cnt <= 32768u ? sbuf : 0);
    if (buf == 0)
        return false;
    for (uint32_t i = 0u; i < spec->cnt; ++i)
        buf[i] = spec->add + SpLoadElementF32(raw, tm->dtype, spec->off + i);
    uint32_t shape[1] = { spec->cnt };
    return SpWriterAppendEntry(w, spec->dst, "f32", shape, 1u,
        buf, (size_t)spec->cnt * sizeof(float), false, 0.0f);
}

#define SpQ4EmitF32(w, ck, s, d, o, n, a) \
    QwenEmitF32Slice((w), (ck), &(const QwenF32Spec){ (s), (d), (o), (n), (a) }, 0)

static bool QwenCtxF32(QwenPackCtx *ctx, const char *src,
    const char *dst, uint32_t off, uint32_t cnt_add)
{
    ctx->scratch_off = 0u;
    float *st = QwenTakeBuf(ctx, cnt_add >> 1u, sizeof(float), false);
    float add = (cnt_add & 1u) != 0u ? 1.0f : 0.0f;
    return st != 0 && QwenEmitF32Slice(&ctx->w, &ctx->ckpt,
        &(const QwenF32Spec){ src, dst, off, cnt_add >> 1u, add }, st);
}

static bool QwenLyrF32(QwenPackCtx *ctx, const char *s_sfx,
    const char *d_sfx, uint32_t off, uint32_t cnt_add)
{
    char s[SP_NAME_CAP], d[128];
    return QwenCtxF32(ctx, QwenLyrSrc(ctx, s, s_sfx), QwenLyrDst(ctx, d, d_sfx), off, cnt_add);
}

static bool QwenEmitRaw(QwenPackCtx *ctx, const char *src, const char *dst,
    const char *kind, const uint32_t dims[3])
{
    uint32_t shape[2] = { dims[0], dims[1] };
    uint64_t bytes = (uint64_t)dims[0] * (dims[1] != 0u ? dims[1] : 1u) * dims[2];
    SpSrcDtype want = dims[2] == 2u ? SP_DTYPE_BF16 : (dims[2] == 8u ? SP_DTYPE_I64 : SP_DTYPE_F8_E4M3);
    const uint8_t *raw = SpQ4TypedRaw(&ctx->ckpt, src, want, bytes);
    return raw != 0 && SpWriterAppendEntry(&ctx->w, dst, kind, shape,
        dims[1] != 0u ? 2u : 1u, raw, (size_t)bytes, false, 0.0f);
}

static bool QwenLyrBf16(QwenPackCtx *ctx, const char *s_sfx,
    const char *d_sfx, uint32_t d0, uint32_t d1)
{
    char s[SP_NAME_CAP], d[128];
    uint32_t dims[3] = { d0, d1, 2u };
    return QwenEmitRaw(ctx, QwenLyrSrc(ctx, s, s_sfx), QwenLyrDst(ctx, d, d_sfx), "bf16", dims);
}

static bool QwenEmitColPad(QwenPackCtx *ctx, const QwenPadSpec *spec)
{
    uint64_t in_bytes = (uint64_t)spec->rows * spec->tot_cols * sizeof(uint16_t);
    const uint8_t *sp = SpQ4TypedRaw(&ctx->ckpt, spec->src, SP_DTYPE_BF16, in_bytes);
    if (sp == 0 || spec->col0 > spec->tot_cols)
        return false;
    if (spec->real_cols > spec->tot_cols - spec->col0 || spec->real_cols > spec->dst_cols)
        return false;
    ctx->scratch_off = 0u;
    uint16_t *dp = QwenTakeBuf(ctx, (size_t)spec->rows * spec->dst_cols, sizeof(uint16_t), true);
    if (dp == 0)
        return false;
    size_t rb = (size_t)spec->real_cols * sizeof(uint16_t);
    for (uint32_t r = 0u; r < spec->rows; ++r) {
        size_t so = ((size_t)r * spec->tot_cols + spec->col0) * sizeof(uint16_t);
        memcpy(dp + (size_t)r * spec->dst_cols, sp + so, rb);
    }
    return SpEmitQuantBf16(&ctx->w, spec->dst, dp, 1u, spec->rows, spec->dst_cols, spec->codec, false);
}

static bool QwenFp8Slice(QwenPackCtx *ctx, const char *sfx,
    const uint32_t g[6], uint8_t *wb, float *sb)
{
    char wn[SP_NAME_CAP], sn[SP_NAME_CAP], wsfx[128], ssfx[128];
    snprintf(wsfx, sizeof(wsfx), "%s.weight", sfx);
    snprintf(ssfx, sizeof(ssfx), "%s.weight_scale_inv", sfx);
    return SpE55CopyFp8Slice(&ctx->ckpt, QwenLyrSrc(ctx, wn, wsfx), QwenLyrSrc(ctx, sn, ssfx),
        g[0], g[1], g[2], g[3], g[4], g[5], wb, sb);
}

static bool QwenAppendFp8Pair(QwenPackCtx *ctx, const char *tag,
    uint32_t rows, uint32_t cols, const void * const bufs[2])
{
    char dw[128], ds[160];
    uint32_t sc_c = (cols + 127u) / 128u, sh[2] = { rows, cols }, sh_s[2] = { rows, sc_c };
    QwenLyrDst(ctx, dw, tag);
    snprintf(ds, sizeof(ds), "%s.scale", dw);
    return SpWriterAppendEntry(&ctx->w, dw, "fp8_e4m3", sh, 2u, bufs[0], (size_t)rows * cols, false, 0.0f) &&
        SpWriterAppendEntry(&ctx->w, ds, "f32", sh_s, 2u, bufs[1], (size_t)rows * sc_c * sizeof(float), false, 0.0f);
}

static bool QwenQuantChunks(QwenPackCtx *ctx, const char *tag,
    const void * const *ck, const size_t *sz, uint32_t nc)
{
    const SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, codec = c->has_moe ? SPARK_WEIGHT_CODEC_BF16 : c->lin_codec;
    size_t tot_b = 0u, rb = (size_t)H * sizeof(uint16_t);
    for (uint32_t i = 0u; i < nc; ++i)
        tot_b += sz[i];
    uint32_t rows = (uint32_t)(tot_b / rb), sh[2] = { rows, H };
    char dst[128];
    QwenLyrDst(ctx, dst, tag);
    if (codec == SPARK_WEIGHT_CODEC_BF16)
        return SpWriterAppendChunks(&ctx->w, dst, "bf16", sh, 2u, ck, sz, nc);
    ctx->scratch_off = 0u;
    uint16_t *bf = QwenTakeBuf(ctx, (size_t)rows * H, sizeof(uint16_t), false);
    if (bf == 0)
        return false;
    size_t off = 0u;
    for (uint32_t i = 0u; i < nc; ++i) {
        memcpy((uint8_t *)bf + off, ck[i], sz[i]);
        off += sz[i];
    }
    return SpEmitQuantBf16(&ctx->w, dst, bf, 1u, rows, H, codec, false);
}

static bool QwenEmitQkvFp8(QwenPackCtx *ctx, uint32_t q_r, uint32_t kv_r, uint32_t loc)
{
    uint32_t H = ctx->cfg.hidden, sc_c = (H + 127u) / 128u;
    uint32_t r0 = ctx->cur_rank * loc, r1 = r0 + loc, off = 0u;
    ctx->scratch_off = 0u;
    uint8_t *wb = QwenTakeBuf(ctx, (size_t)loc * H, 1u, false);
    float *sb = QwenTakeBuf(ctx, (size_t)loc * sc_c, sizeof(float), false);
    if (wb == 0 || sb == 0)
        return false;
    const char * const sfx[3] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj" };
    uint32_t base[3] = { 0u, q_r, q_r + kv_r }, len[3] = { q_r, kv_r, kv_r };
    for (uint32_t p = 0u; p < 3u; ++p) {
        uint32_t b0 = base[p], b1 = b0 + len[p];
        if (r1 <= b0 || r0 >= b1)
            continue;
        uint32_t lo = r0 > b0 ? (r0 - b0) : 0u, hi = r1 < b1 ? (r1 - b0) : len[p];
        uint32_t g[6] = { len[p], H, lo, hi - lo, 0u, H };
        if (!QwenFp8Slice(ctx, sfx[p], g, wb + (size_t)off * H, sb + (size_t)off * sc_c))
            return false;
        off += (hi - lo);
    }
    const void * const bufs[2] = { wb, sb };
    return off == loc && QwenAppendFp8Pair(ctx, "attn_qkv", loc, H, bufs);
}

static bool QwenEmitAttnQkv(QwenPackCtx *ctx)
{
    const SpQwen4Cfg *c = &ctx->cfg;
    uint32_t q_r = 2u * c->heads * c->head_dim, kv_r = c->kv_heads * c->head_dim;
    uint32_t tot = q_r + 2u * kv_r, tp = ctx->cli.tp, loc = tot / tp;
    if ((tot % tp) != 0u)
        return false;
    if (c->is_fp8)
        return QwenEmitQkvFp8(ctx, q_r, kv_r, loc);
    const char * const sfx[3] = { "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight" };
    uint32_t base[3] = { 0u, q_r, q_r + kv_r }, len[3] = { q_r, kv_r, kv_r };
    uint32_t r0 = ctx->cur_rank * loc, r1 = r0 + loc, nc = 0u;
    size_t rb = (size_t)c->hidden * sizeof(uint16_t), sz[3];
    const void *ck[3];
    for (uint32_t p = 0u; p < 3u; ++p) {
        const uint8_t *rp = QwenLyrRaw(ctx, sfx[p], (uint64_t)len[p] * rb);
        if (rp == 0)
            return false;
        if (r1 > base[p] && r0 < base[p] + len[p]) {
            uint32_t lo = r0 > base[p] ? (r0 - base[p]) : 0u;
            uint32_t hi = r1 < base[p] + len[p] ? (r1 - base[p]) : len[p];
            ck[nc] = rp + lo * rb;
            sz[nc++] = (hi - lo) * rb;
        }
    }
    return nc > 0u && QwenQuantChunks(ctx, "attn_qkv", ck, sz, nc);
}

#include "sparkpipe_pack_qwen4_emit.h"

#endif
#endif
