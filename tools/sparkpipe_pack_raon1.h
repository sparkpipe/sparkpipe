#pragma once

typedef struct SpR1Cfg
{
    uint32_t hidden, layers, vocab, rda_heads, mla_heads, q_lora, kv_lora;
    uint32_t dense_inter, src_moe_inter, moe_inter, src_shared_inter, shared_inter;
    uint32_t experts, top_k, ple_dim, first_moe_layer, is_tied, use_situ, tap_streams;
    uint32_t rda_mask, steer_mask;
    float rms_eps, mla_eps, mhc_eps, route_scale, effort_alpha;
    char default_name[64];
} SpR1Cfg;

static uint32_t SpR1F32Bits(float v) { uint32_t b = 0u; memcpy(&b, &v, sizeof(b)); return b; }
static uint32_t SpR1Pad128(uint32_t v) { return (v == 0u || v > UINT32_MAX - 127u) ? 0u : ((v + 127u) / 128u) * 128u; }
static const SpTensorMeta *SpR1Need(const SpCheckpoint *ckpt, const char *name) {
    const SpTensorMeta *tm = SpFindTensor(ckpt, name);
    if (tm == 0) fprintf(stderr, "sparkpipe_pack pack-raon1: missing tensor %s\n", name);
    return tm;
}

static uint64_t SpR1Elems(const SpTensorMeta *tm) {
    uint64_t n = 1u;
    for (uint32_t d = 0u; d < tm->ndim; ++d) {
        if (tm->shape[d] != 0u && n > UINT64_MAX / tm->shape[d]) return UINT64_MAX;
        n *= tm->shape[d]; }
    return n; }
static const uint8_t *SpR1Raw(const SpCheckpoint *ckpt, const char *name, uint64_t elems, const SpTensorMeta **out_tm) {
    const SpTensorMeta *tm = SpR1Need(ckpt, name);
    const size_t w = tm != 0 ? SpSrcDtypeWidth(tm->dtype) : 0u;
    if (tm == 0 || w == 0u || elems > UINT64_MAX / w || SpR1Elems(tm) != elems || (tm->data_end - tm->data_begin) != elems * w) {
        if (tm != 0) fprintf(stderr, "sparkpipe_pack pack-raon1: bad tensor span or shape for %s\n", name);
        return 0; }
    if (out_tm != 0) *out_tm = tm;
    return ckpt->shards[tm->shard_index].base + tm->data_begin; }
static bool SpR1JsonU32(const SparkJsonDocument *doc, int32_t obj, const char *key, uint32_t *out) {
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key); uint64_t u = 0u;
    if (tok < 0) return true;
    if (SparkJsonGetUInt64(doc, tok, &u) != SPARK_STATUS_OK || u > UINT32_MAX) return false;
    *out = (uint32_t)u; return true; }
static void SpR1JsonF32(const SparkJsonDocument *doc, int32_t obj, const char *key, float *out) {
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key); float fv = 0.0f;
    if (tok >= 0 && SparkJsonGetFloat(doc, tok, &fv) == SPARK_STATUS_OK) *out = fv; }

static bool SpR1ParseConfig(const char *source_dir, SpR1Cfg *c)
{
    char path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root, tok, rda, arr, steer, al;
    char *mtype = 0, *act = 0, *def_eff = 0;
    uint64_t u = 0u;
    bool bv = false, jok = true;
    uint32_t i, n;
    memset(c, 0, sizeof(*c));
    c->rms_eps = 1.0e-5f; c->mla_eps = 1.0e-6f; c->mhc_eps = 1.0e-5f;
    c->route_scale = 1.0f; c->effort_alpha = 0.0f; c->tap_streams = 4u;
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    tok = SparkJsonFindObjectMember(&doc, root, "model_type");
    if (tok < 0 || SparkJsonCopyString(&doc, tok, &mtype) != SPARK_STATUS_OK ||
        (strcmp(mtype, "raon1_mini") != 0 && strcmp(mtype, "raon1_nano") != 0))
    {
        fprintf(stderr, "sparkpipe_pack pack-raon1: unsupported model_type in %s\n", path);
        free(mtype); SparkJsonDocumentDestroy(&doc); return false;
    }
    snprintf(c->default_name, sizeof(c->default_name), "%s", mtype);
    jok = SpR1JsonU32(&doc, root, "hidden_size", &c->hidden) && jok;
    jok = SpR1JsonU32(&doc, root, "num_hidden_layers", &c->layers) && jok;
    jok = SpR1JsonU32(&doc, root, "vocab_size", &c->vocab) && jok;
    jok = SpR1JsonU32(&doc, root, "num_attention_heads", &c->mla_heads) && jok;
    jok = SpR1JsonU32(&doc, root, "q_lora_rank", &c->q_lora) && jok;
    jok = SpR1JsonU32(&doc, root, "kv_lora_rank", &c->kv_lora) && jok;
    jok = SpR1JsonU32(&doc, root, "intermediate_size", &c->dense_inter) && jok;
    tok = SparkJsonFindObjectMember(&doc, root, "tie_word_embeddings");
    if (tok >= 0 && SparkJsonGetBoolean(&doc, tok, &bv) == SPARK_STATUS_OK) c->is_tied = bv ? 1u : 0u;
    SpR1JsonF32(&doc, root, "rms_norm_eps", &c->rms_eps);
    SpR1JsonF32(&doc, root, "mla_latent_norm_eps", &c->mla_eps);
    jok = SpR1JsonU32(&doc, root, "per_layer_embedding_dim", &c->ple_dim) && jok;
    tok = SparkJsonFindObjectMember(&doc, root, "hidden_act");
    if (tok >= 0 && SparkJsonCopyString(&doc, tok, &act) == SPARK_STATUS_OK && strcmp(act, "situ") == 0) c->use_situ = 1u;
    c->first_moe_layer = c->layers;
    jok = SpR1JsonU32(&doc, root, "num_experts", &c->experts) && jok;
    if (c->experts > 0u)
    {
        uint32_t nsh = 1u;
        jok = SpR1JsonU32(&doc, root, "num_experts_per_token", &c->top_k) && jok;
        jok = SpR1JsonU32(&doc, root, "moe_intermediate_size", &c->src_moe_inter) && jok;
        jok = SpR1JsonU32(&doc, root, "num_shared_experts", &nsh) && jok;
        jok = SpR1JsonU32(&doc, root, "first_k_dense_replace", &c->first_moe_layer) && jok;
        SpR1JsonF32(&doc, root, "routed_scaling_factor", &c->route_scale);
        if (nsh == 0u || c->src_moe_inter == 0u || c->src_moe_inter > (UINT32_MAX - 127u) / nsh) jok = false;
        else { c->src_shared_inter = c->src_moe_inter * nsh; c->moe_inter = SpR1Pad128(c->src_moe_inter); c->shared_inter = SpR1Pad128(c->src_shared_inter); }
    }
    rda = SparkJsonFindObjectMember(&doc, root, "rda_config");
    if (rda >= 0)
    {
        jok = SpR1JsonU32(&doc, rda, "num_heads", &c->rda_heads) && jok;
        arr = SparkJsonFindObjectMember(&doc, rda, "rda_layers");
        if (arr >= 0)
        {
            n = SparkJsonGetArrayElementCount(&doc, arr);
            for (i = 0u; i < n; ++i)
                if (SparkJsonGetUInt64(&doc, SparkJsonGetArrayElement(&doc, arr, i), &u) == SPARK_STATUS_OK && u >= 1u && u <= 32u)
                    c->rda_mask |= (1u << (uint32_t)(u - 1u));
        }
    }
    steer = SparkJsonFindObjectMember(&doc, root, "reasoning_effort_steering");
    if (steer >= 0)
    {
        arr = SparkJsonFindObjectMember(&doc, steer, "layers");
        if (arr >= 0)
        {
            n = SparkJsonGetArrayElementCount(&doc, arr);
            for (i = 0u; i < n; ++i)
                if (SparkJsonGetUInt64(&doc, SparkJsonGetArrayElement(&doc, arr, i), &u) == SPARK_STATUS_OK && u < 32u)
                    c->steer_mask |= (1u << (uint32_t)u);
        }
        tok = SparkJsonFindObjectMember(&doc, steer, "default");
        al = SparkJsonFindObjectMember(&doc, steer, "alpha");
        if (tok >= 0 && al >= 0 && SparkJsonCopyString(&doc, tok, &def_eff) == SPARK_STATUS_OK)
            SpR1JsonF32(&doc, al, def_eff, &c->effort_alpha);
    }
    free(mtype); free(act); free(def_eff);
    SparkJsonDocumentDestroy(&doc);
    return jok && c->hidden > 0u && (c->hidden % 32u) == 0u && c->hidden <= UINT32_MAX / 4u && c->layers > 0u && c->layers <= 32u &&
           c->vocab > 0u && c->rda_heads > 0u && c->rda_heads <= UINT32_MAX / 384u && c->mla_heads > 0u && c->mla_heads <= UINT32_MAX / 256u &&
           (c->ple_dim == 0u || (c->ple_dim <= UINT32_MAX / c->layers && ((c->layers * c->ple_dim) % c->hidden) == 0u));
}

static bool SpR1CopyBf16Rows(const SpCheckpoint *ckpt, const char *src_name, uint32_t src_rows, uint32_t cols,
    uint32_t row0, uint32_t rows, uint16_t *dst)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpR1Raw(ckpt, src_name, (uint64_t)src_rows * cols, &tm);
    uint32_t r, c;
    if (raw == 0) return false;
    memset(dst, 0, (size_t)rows * cols * sizeof(uint16_t));
    if (row0 >= src_rows) return true;
    {
        const uint32_t avail = (src_rows - row0 > rows) ? rows : (src_rows - row0);
        if (tm->dtype == SP_DTYPE_BF16) { memcpy(dst, raw + (size_t)row0 * cols * sizeof(uint16_t), (size_t)avail * cols * sizeof(uint16_t)); return true; }
        for (r = 0u; r < avail; ++r)
            for (c = 0u; c < cols; ++c)
                dst[(size_t)r * cols + c] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)(row0 + r) * cols + c));
    }
    return true;
}

static bool SpR1EmitBf16Rows(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_name, const char *dst_name,
    uint32_t src_rows, uint32_t cols, uint32_t row0, uint32_t rows, bool is_1d)
{
    uint16_t *buf = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
    uint32_t sh[2] = { rows, cols };
    bool ok = buf != 0 && SpR1CopyBf16Rows(ckpt, src_name, src_rows, cols, row0, rows, buf) &&
              SpWriterAppendEntry(w, dst_name, "bf16", sh, is_1d ? 1u : 2u, buf, (size_t)rows * cols * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpR1EmitBf16Cols(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_name, const char *dst_name,
    uint32_t rows, uint32_t src_cols, uint32_t col0, uint32_t cols)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpR1Raw(ckpt, src_name, (uint64_t)rows * src_cols, &tm);
    uint16_t *buf;
    uint32_t sh[2] = { rows, cols }, r, c, avail = 0u;
    bool ok;
    if (raw == 0) return false;
    buf = (uint16_t *)calloc((size_t)rows * cols, sizeof(uint16_t));
    if (buf == 0) return false;
    if (col0 < src_cols) avail = (src_cols - col0 > cols) ? cols : (src_cols - col0);
    for (r = 0u; r < rows && avail > 0u; ++r)
    {
        if (tm->dtype == SP_DTYPE_BF16) memcpy(buf + (size_t)r * cols, raw + ((size_t)r * src_cols + col0) * sizeof(uint16_t), (size_t)avail * sizeof(uint16_t));
        else for (c = 0u; c < avail; ++c) buf[(size_t)r * cols + c] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)r * src_cols + col0 + c));
    }
    ok = SpWriterAppendEntry(w, dst_name, "bf16", sh, 2u, buf, (size_t)rows * cols * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpR1EmitF32(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_name, const char *dst_name,
    uint32_t src_elems, uint32_t off, uint32_t d0, uint32_t d1)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpR1Raw(ckpt, src_name, (uint64_t)src_elems, &tm);
    const uint64_t cnt64 = (uint64_t)d0 * (d1 != 0u ? d1 : 1u);
    uint32_t sh[2] = { d0, d1 }, cnt = (uint32_t)cnt64, i, avail = 0u;
    float *buf;
    bool ok;
    if (raw == 0 || cnt64 > UINT32_MAX) return false;
    buf = (float *)calloc(cnt, sizeof(float));
    if (buf == 0) return false;
    if (off < src_elems) avail = (src_elems - off > cnt) ? cnt : (src_elems - off);
    for (i = 0u; i < avail; ++i) buf[i] = SpLoadElementF32(raw, tm->dtype, (size_t)(off + i));
    ok = SpWriterAppendEntry(w, dst_name, "f32", sh, d1 != 0u ? 2u : 1u, buf, (size_t)cnt * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpR1LoadScalarF32(const SpCheckpoint *ckpt, const char *name, float *out)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpR1Raw(ckpt, name, 1u, &tm);
    if (raw == 0) return false;
    *out = SpLoadElementF32(raw, tm->dtype, 0u);
    return true;
}

static bool SpR1LoadVecF32(const SpCheckpoint *ckpt, const char *name, uint32_t n, float *dst)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpR1Raw(ckpt, name, (uint64_t)n, &tm);
    if (raw == 0) return false;
    for (uint32_t i = 0u; i < n; ++i) dst[i] = SpLoadElementF32(raw, tm->dtype, i);
    return true;
}

static bool SpR1EmitMhc(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l, uint32_t H,
    const char *src_site, const char *dst_site)
{
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t cols = 4u * H;
    uint16_t *phi = (uint16_t *)calloc((size_t)18u * cols, sizeof(uint16_t));
    float param[21];
    uint32_t sh_phi[2] = { 18u, cols }, sh_p[1] = { 21u };
    bool ok = (phi != 0);
    if (!ok) return false;
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.phi_pre", l, src_site);
    ok = ok && SpR1CopyBf16Rows(ckpt, sn, 4u, cols, 0u, 4u, phi);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.phi_post", l, src_site);
    ok = ok && SpR1CopyBf16Rows(ckpt, sn, 4u, cols, 0u, 4u, phi + (size_t)4u * cols);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.res.phi_z", l, src_site);
    ok = ok && SpR1CopyBf16Rows(ckpt, sn, 9u, cols, 0u, 9u, phi + (size_t)8u * cols);
    snprintf(dn, sizeof(dn), "layers.%u.%s.phi", l, dst_site);
    ok = ok && SpWriterAppendEntry(w, dn, "bf16", sh_phi, 2u, phi, (size_t)18u * cols * sizeof(uint16_t), false, 0.0f);
    free(phi);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.alpha_pre", l, src_site);
    ok = ok && SpR1LoadScalarF32(ckpt, sn, &param[0]);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.alpha_post", l, src_site);
    ok = ok && SpR1LoadScalarF32(ckpt, sn, &param[1]);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.res.alpha_z", l, src_site);
    ok = ok && SpR1LoadScalarF32(ckpt, sn, &param[2]);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.res.eta", l, src_site);
    ok = ok && SpR1LoadScalarF32(ckpt, sn, &param[3]);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.b_pre", l, src_site);
    ok = ok && SpR1LoadVecF32(ckpt, sn, 4u, &param[4]);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.b_post", l, src_site);
    ok = ok && SpR1LoadVecF32(ckpt, sn, 4u, &param[8]);
    snprintf(sn, sizeof(sn), "model.layers.%u.%s.res.b_z", l, src_site);
    ok = ok && SpR1LoadVecF32(ckpt, sn, 9u, &param[12]);
    snprintf(dn, sizeof(dn), "layers.%u.%s.param", l, dst_site);
    return ok && SpWriterAppendEntry(w, dn, "f32", sh_p, 1u, param, sizeof(param), false, 0.0f);
}

static bool SpR1EmitCatRows(SpRankWriter *w, const SpCheckpoint *ckpt, const char *const *srcs, uint32_t count,
    const char *dst_name, uint32_t src_rows, uint32_t cols, uint32_t row0, uint32_t rows)
{
    uint16_t *buf = (uint16_t *)malloc((size_t)count * rows * cols * sizeof(uint16_t));
    uint32_t sh[2] = { count * rows, cols }, i;
    bool ok = (buf != 0);
    if (!ok) return false;
    for (i = 0u; ok && i < count; ++i)
        ok = SpR1CopyBf16Rows(ckpt, srcs[i], src_rows, cols, row0, rows, buf + (size_t)i * rows * cols);
    ok = ok && SpWriterAppendEntry(w, dst_name, "bf16", sh, 2u, buf, (size_t)count * rows * cols * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpR1EmitRda(SpRankWriter *w, const SpCheckpoint *ckpt, const SpR1Cfg *c, uint32_t l, uint32_t rank, uint32_t tp)
{
    char s0[SP_NAME_CAP], s1[SP_NAME_CAP], s2[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const char *qkv_s[3] = { s0, s1, s2 };
    const uint32_t lh = (c->rda_heads + tp - 1u) / tp, h0 = rank * lh, proj = c->rda_heads * 128u, lp = lh * 128u, H = c->hidden;
    bool ok = true;
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.q_proj.weight", l);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.k_proj.weight", l);
    snprintf(s2, sizeof(s2), "model.layers.%u.self_attn.v_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.qkv", l);
    ok = ok && SpR1EmitCatRows(w, ckpt, qkv_s, 3u, dn, proj, H, h0 * 128u, lp);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.q_conv1d.weight", l);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.k_conv1d.weight", l);
    snprintf(s2, sizeof(s2), "model.layers.%u.self_attn.v_conv1d.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.conv", l);
    ok = ok && SpR1EmitCatRows(w, ckpt, qkv_s, 3u, dn, proj, 4u, h0 * 128u, lp);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.f_a_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.fa", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s0, dn, 128u, H, 0u, 128u, false);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.f_b_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.fb", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s0, dn, proj, 128u, h0 * 128u, lp, false);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.b_proj.weight", l);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.rda_w_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.bw", l);
    ok = ok && SpR1EmitCatRows(w, ckpt, qkv_s, 2u, dn, c->rda_heads, H, h0, lh);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.g_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.g", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s0, dn, proj, H, h0 * 128u, lp, false);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.A_log", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.alog", l);
    ok = ok && SpR1EmitF32(w, ckpt, s0, dn, c->rda_heads, h0, lh, 0u);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.dt_bias", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.dt", l);
    ok = ok && SpR1EmitF32(w, ckpt, s0, dn, proj, h0 * 128u, lp, 0u);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.o_norm.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.onorm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s0, dn, 128u, 1u, 0u, 128u, true);
    snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.o_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.rda.o", l);
    return ok && SpR1EmitBf16Cols(w, ckpt, s0, dn, H, proj, h0 * 128u, lp);
}

static bool SpR1EmitMla(SpRankWriter *w, const SpCheckpoint *ckpt, const SpR1Cfg *c, uint32_t l, uint32_t rank, uint32_t tp)
{
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t lh = (c->mla_heads + tp - 1u) / tp, h0 = rank * lh, H = c->hidden;
    uint16_t *kvb = 0, *kt = 0, *vv = 0;
    uint32_t sh_kt[2] = { lh * 512u, 128u }, sh_v[2] = { lh * 128u, 512u }, hi, d, j;
    bool ok = true;
    snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.q_a_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mla.qa", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, c->q_lora, H, 0u, c->q_lora, false);
    snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.q_a_layernorm.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mla.qn", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, c->q_lora, 1u, 0u, c->q_lora, true);
    snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.q_b_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mla.qb", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, c->mla_heads * 192u, c->q_lora, h0 * 192u, lh * 192u, false);
    snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.kv_a_proj_with_mqa.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mla.kva", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, 576u, H, 0u, 576u, false);
    snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.kv_a_layernorm.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mla.kvn", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, 512u, 1u, 0u, 512u, true);
    snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.kv_b_proj.weight", l);
    kvb = (uint16_t *)malloc((size_t)lh * 256u * 512u * sizeof(uint16_t));
    kt = (uint16_t *)calloc((size_t)lh * 512u * 128u, sizeof(uint16_t));
    vv = (uint16_t *)calloc((size_t)lh * 128u * 512u, sizeof(uint16_t));
    ok = ok && kvb != 0 && kt != 0 && vv != 0 &&
         SpR1CopyBf16Rows(ckpt, sn, c->mla_heads * 256u, 512u, h0 * 256u, lh * 256u, kvb);
    for (hi = 0u; ok && hi < lh; ++hi)
    {
        const uint16_t *uk = kvb + (size_t)hi * 256u * 512u;
        const uint16_t *uv = uk + (size_t)128u * 512u;
        uint16_t *dkt = kt + (size_t)hi * 512u * 128u;
        for (d = 0u; d < 128u; ++d)
            for (j = 0u; j < 512u; ++j)
                dkt[(size_t)j * 128u + d] = uk[(size_t)d * 512u + j];
        memcpy(vv + (size_t)hi * 128u * 512u, uv, (size_t)128u * 512u * sizeof(uint16_t));
    }
    snprintf(dn, sizeof(dn), "layers.%u.mla.kvb_kt", l);
    ok = ok && SpWriterAppendEntry(w, dn, "bf16", sh_kt, 2u, kt, (size_t)lh * 512u * 128u * sizeof(uint16_t), false, 0.0f);
    snprintf(dn, sizeof(dn), "layers.%u.mla.kvb_v", l);
    ok = ok && SpWriterAppendEntry(w, dn, "bf16", sh_v, 2u, vv, (size_t)lh * 128u * 512u * sizeof(uint16_t), false, 0.0f);
    free(kvb); free(kt); free(vv);
    snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.g_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mla.g", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, c->mla_heads * 128u, H, h0 * 128u, lh * 128u, false);
    snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.o_proj.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.mla.o", l);
    return ok && SpR1EmitBf16Cols(w, ckpt, sn, dn, H, c->mla_heads * 128u, h0 * 128u, lh * 128u);
}

static bool SpR1EmitMxfp8Experts(SpRankWriter *w, const SpCheckpoint *ckpt, const SpR1Cfg *c, uint32_t l,
    uint32_t rank, uint32_t tp, const char *proj_name, const char *dst_w, const char *dst_s, bool is_down)
{
    char sw[SP_NAME_CAP], ss[SP_NAME_CAP], dnw[SPARK_NAMED_PACK_MAX_NAME_BYTES], dns[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t le = c->experts / tp, e0 = rank * le, H = c->hidden, smi = c->src_moe_inter, pmi = c->moe_inter;
    const uint32_t out_r = is_down ? H : pmi, in_c = is_down ? pmi : H;
    const uint32_t src_r = is_down ? H : smi, src_c = is_down ? smi : H;
    const uint32_t sp = in_c / 32u, src_sp = src_c / 32u;
    const size_t w_tot = (size_t)le * out_r * in_c, s_tot = (size_t)le * out_r * sp;
    uint8_t *wb = (uint8_t *)calloc(w_tot, 1u), *sb = (uint8_t *)malloc(s_tot);
    uint32_t sh_w[3] = { le, out_r, in_c }, sh_s[3] = { le, out_r, sp }, ei, r;
    bool ok = (wb != 0 && sb != 0);
    if (!ok) { free(wb); free(sb); return false; }
    memset(sb, 0x7Fu, s_tot);
    for (ei = 0u; ok && ei < le; ++ei)
    {
        const SpTensorMeta *tw, *ts;
        const uint8_t *rw, *rs;
        snprintf(sw, sizeof(sw), "model.layers.%u.moe.experts.%u.%s.weight", l, e0 + ei, proj_name);
        snprintf(ss, sizeof(ss), "model.layers.%u.moe.experts.%u.%s.weight_scale_inv", l, e0 + ei, proj_name);
        tw = SpR1Need(ckpt, sw); ts = SpR1Need(ckpt, ss);
        if (tw == 0 || ts == 0 || tw->dtype != SP_DTYPE_F8_E4M3 || ts->dtype != SP_DTYPE_U8 ||
            (tw->data_end - tw->data_begin) != (uint64_t)src_r * src_c ||
            (ts->data_end - ts->data_begin) != (uint64_t)src_r * src_sp)
        {
            fprintf(stderr, "sparkpipe_pack pack-raon1: bad MXFP8 expert %s\n", sw);
            ok = false; break;
        }
        rw = ckpt->shards[tw->shard_index].base + tw->data_begin;
        rs = ckpt->shards[ts->shard_index].base + ts->data_begin;
        for (r = 0u; r < src_r; ++r)
        {
            memcpy(wb + ((size_t)ei * out_r + r) * in_c, rw + (size_t)r * src_c, src_c);
            memcpy(sb + ((size_t)ei * out_r + r) * sp, rs + (size_t)r * src_sp, src_sp);
        }
    }
    snprintf(dnw, sizeof(dnw), "layers.%u.moe.%s", l, dst_w);
    snprintf(dns, sizeof(dns), "layers.%u.moe.%s", l, dst_s);
    ok = ok && SpWriterAppendEntry(w, dnw, "fp8_e4m3", sh_w, 3u, wb, w_tot, false, 0.0f) &&
         SpWriterAppendEntry(w, dns, "u8", sh_s, 3u, sb, s_tot, false, 0.0f);
    free(wb); free(sb);
    return ok;
}

static bool SpR1EmitMlpOrMoe(SpRankWriter *w, const SpCheckpoint *ckpt, const SpR1Cfg *c, uint32_t l, uint32_t rank, uint32_t tp)
{
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t H = c->hidden;
    bool ok = true;
    if (c->experts > 0u && l >= c->first_moe_layer)
    {
        const uint32_t lsi = c->shared_inter / tp;
        snprintf(sn, sizeof(sn), "model.layers.%u.moe.gate.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.moe.router", l);
        ok = ok && SpR1EmitF32(w, ckpt, sn, dn, c->experts * H, 0u, c->experts, H);
        snprintf(sn, sizeof(sn), "model.layers.%u.moe.gate.e_score_correction_bias", l);
        snprintf(dn, sizeof(dn), "layers.%u.moe.bias", l);
        ok = ok && SpR1EmitF32(w, ckpt, sn, dn, c->experts, 0u, c->experts, 0u);
        snprintf(sn, sizeof(sn), "model.layers.%u.moe.shared_experts.gate_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.moe.sh_gate", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, c->src_shared_inter, H, rank * lsi, lsi, false);
        snprintf(sn, sizeof(sn), "model.layers.%u.moe.shared_experts.up_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.moe.sh_up", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, c->src_shared_inter, H, rank * lsi, lsi, false);
        snprintf(sn, sizeof(sn), "model.layers.%u.moe.shared_experts.down_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.moe.sh_down", l);
        ok = ok && SpR1EmitBf16Cols(w, ckpt, sn, dn, H, c->src_shared_inter, rank * lsi, lsi);
        ok = ok && SpR1EmitMxfp8Experts(w, ckpt, c, l, rank, tp, "gate_proj", "w1", "s1", false) &&
             SpR1EmitMxfp8Experts(w, ckpt, c, l, rank, tp, "up_proj", "w3", "s3", false) &&
             SpR1EmitMxfp8Experts(w, ckpt, c, l, rank, tp, "down_proj", "w2", "s2", true);
        if (ok && ((c->steer_mask >> l) & 1u) != 0u)
        {
            snprintf(sn, sizeof(sn), "model.layers.%u.moe.reasoning_effort_steering", l);
            snprintf(dn, sizeof(dn), "layers.%u.moe.steer", l);
            ok = SpR1EmitF32(w, ckpt, sn, dn, H, 0u, H, 0u);
        }
        return ok;
    }
    {
        const uint32_t ldi = c->dense_inter / tp;
        snprintf(sn, sizeof(sn), "model.layers.%u.mlp.gate_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.mlp.gate", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, c->dense_inter, H, rank * ldi, ldi, false);
        snprintf(sn, sizeof(sn), "model.layers.%u.mlp.up_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.mlp.up", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, c->dense_inter, H, rank * ldi, ldi, false);
        snprintf(sn, sizeof(sn), "model.layers.%u.mlp.down_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.mlp.down", l);
        return ok && SpR1EmitBf16Cols(w, ckpt, sn, dn, H, c->dense_inter, rank * ldi, ldi);
    }
}

static bool SpR1PackRank(const SpCheckpoint *ckpt, const SpR1Cfg *c, const char *out_dir, const char *pack_name,
    uint32_t tp, uint32_t rank)
{
    SpRankWriter w;
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES], cfg[1024];
    const uint32_t lv = c->vocab / tp, H = c->hidden;
    const uint32_t lrda = (c->rda_heads + tp - 1u) / tp, lmla = (c->mla_heads + tp - 1u) / tp;
    uint32_t l;
    bool ok;
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack", out_dir, pack_name, tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, tp, rank);
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    ok = ok && SpR1EmitBf16Rows(&w, ckpt, "model.embed_tokens.weight", "embed", c->vocab, H, rank * lv, lv, false);
    if (ok && c->is_tied == 0u)
        ok = SpR1EmitBf16Rows(&w, ckpt, "lm_head.weight", "head", c->vocab, H, rank * lv, lv, false);
    ok = ok && SpR1EmitBf16Rows(&w, ckpt, "model.norm.weight", "head_norm", H, 1u, 0u, H, true);
    if (ok && c->ple_dim > 0u)
    {
        const uint32_t pw = c->layers * c->ple_dim;
        ok = SpR1EmitBf16Rows(&w, ckpt, "model.per_layer_inputs.table", "ple.table", c->vocab, pw, rank * lv, lv, false) &&
             SpR1EmitBf16Rows(&w, ckpt, "model.per_layer_inputs.embedding_projection", "ple.emb_proj", pw, H, 0u, pw, false) &&
             SpR1EmitBf16Rows(&w, ckpt, "model.per_layer_inputs.projection_norm.weight", "ple.proj_norm", c->ple_dim, 1u, 0u, c->ple_dim, true);
    }
    for (l = 0u; ok && l < c->layers; ++l)
    {
        snprintf(sn, sizeof(sn), "model.layers.%u.input_layernorm.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.in_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, ckpt, sn, dn, H, 1u, 0u, H, true);
        snprintf(sn, sizeof(sn), "model.layers.%u.post_attention_layernorm.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.post_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, ckpt, sn, dn, H, 1u, 0u, H, true);
        ok = ok && SpR1EmitMhc(&w, ckpt, l, H, "self_attn_raon_mhc", "attn_mhc") &&
             SpR1EmitMhc(&w, ckpt, l, H, "mlp_raon_mhc", "mlp_mhc");
        ok = ok && (((c->rda_mask >> l) & 1u) != 0u ? SpR1EmitRda(&w, ckpt, c, l, rank, tp) : SpR1EmitMla(&w, ckpt, c, l, rank, tp));
        ok = ok && SpR1EmitMlpOrMoe(&w, ckpt, c, l, rank, tp);
        if (ok && c->ple_dim > 0u)
        {
            snprintf(sn, sizeof(sn), "model.layers.%u.per_layer_input_gate.gate", l);
            snprintf(dn, sizeof(dn), "layers.%u.ple.gate", l);
            ok = ok && SpR1EmitBf16Rows(&w, ckpt, sn, dn, c->ple_dim, H, 0u, c->ple_dim, false);
            snprintf(sn, sizeof(sn), "model.layers.%u.per_layer_input_gate.projection", l);
            snprintf(dn, sizeof(dn), "layers.%u.ple.proj", l);
            ok = ok && SpR1EmitBf16Rows(&w, ckpt, sn, dn, H, c->ple_dim, 0u, H, false);
            snprintf(sn, sizeof(sn), "model.layers.%u.per_layer_input_gate.output_norm.weight", l);
            snprintf(dn, sizeof(dn), "layers.%u.ple.norm", l);
            ok = ok && SpR1EmitBf16Rows(&w, ckpt, sn, dn, H, 1u, 0u, H, true);
        }
    }
    snprintf(cfg, sizeof(cfg),
        "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
        "\"rda_heads\":%u,\"mla_heads\":%u,\"local_rda_heads\":%u,\"local_mla_heads\":%u,"
        "\"q_lora\":%u,\"kv_lora\":%u,\"dense_inter\":%u,\"moe_inter\":%u,\"shared_inter\":%u,"
        "\"experts\":%u,\"top_k\":%u,\"ple_dim\":%u,\"first_moe_layer\":%u,\"is_tied\":%u,"
        "\"use_situ\":%u,\"tap_streams\":%u,\"rda_mask\":%u,\"steer_mask\":%u,"
        "\"rms_eps_bits\":%u,\"mla_eps_bits\":%u,\"mhc_eps_bits\":%u,\"route_scale_bits\":%u,\"effort_alpha_bits\":%u",
        tp, rank, c->hidden, c->layers, c->vocab,
        c->rda_heads, c->mla_heads, lrda, lmla,
        c->q_lora, c->kv_lora, c->dense_inter, c->moe_inter, c->shared_inter,
        c->experts, c->top_k, c->ple_dim, c->first_moe_layer, c->is_tied,
        c->use_situ, c->tap_streams, c->rda_mask, c->steer_mask,
        SpR1F32Bits(c->rms_eps), SpR1F32Bits(c->mla_eps), SpR1F32Bits(c->mhc_eps),
        SpR1F32Bits(c->route_scale), SpR1F32Bits(c->effort_alpha));
    if (ok)
    {
        ok = SpWriterFinalizeJson(&w, cfg, c->experts > 0u ? "bf16_mxfp8" : "bf16");
        if (ok) printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    }
    else SpWriterCleanupPayload(&w);
    free(w.entries);
    return ok;
}

static bool SpR1ParseArgU32(const char *s, uint32_t *out)
{
    char *ep = 0;
    unsigned long v;
    if (s == 0 || s[0] == '\0' || s[0] == '-' || s[0] == '+') return false;
    errno = 0;
    v = strtoul(s, &ep, 10);
    if (errno != 0 || ep == s || *ep != '\0' || v > UINT32_MAX) return false;
    *out = (uint32_t)v;
    return true;
}

static int SpCmdPackRaon1(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = 0;
    uint32_t tp = 16u, r, r_beg, r_end, rk = 0u;
    int32_t only_rank = -1;
    int i;
    SpR1Cfg cfg;
    SpCheckpoint ckpt;
    bool ok = true, aok = true;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpR1ParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) { aok = aok && SpR1ParseArgU32(argv[++i], &rk) && rk <= INT32_MAX; only_rank = (int32_t)rk; }
        else { fprintf(stderr, "sparkpipe_pack pack-raon1: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) ||
        only_rank >= (int32_t)tp)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-raon1 --source <dir> --out <dir> [--tp 1|2|4|8|16] [--rank R] [--name <prefix>]\n");
        return 2;
    }
    if (!SpR1ParseConfig(source_dir, &cfg)) return 1;
    if (pack_name == 0) pack_name = cfg.default_name;
    if (!SpIsSafeName(pack_name) || (cfg.vocab % tp) != 0u || (cfg.dense_inter % tp) != 0u ||
        (cfg.experts > 0u && ((cfg.experts % tp) != 0u || (cfg.shared_inter % tp) != 0u)))
    {
        fprintf(stderr, "sparkpipe_pack pack-raon1: invalid tp=%u or name=%s for checkpoint geometry\n", tp, pack_name);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    if (!SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    r_beg = only_rank >= 0 ? (uint32_t)only_rank : 0u;
    r_end = only_rank >= 0 ? (uint32_t)only_rank + 1u : tp;
    for (r = r_beg; ok && r < r_end; ++r) ok = SpR1PackRank(&ckpt, &cfg, out_dir, pack_name, tp, r);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
