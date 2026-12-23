#pragma once

typedef struct SpNemCfg
{
    uint32_t hidden, layers, vocab;
    uint32_t mamba_num_heads, mamba_head_dim, ssm_state_size, n_groups, conv_kernel;
    uint32_t num_attn_heads, num_kv_heads, head_dim, use_rope, rotary_dim;
    uint32_t dense_inter, moe_latent_size, moe_inter, share_inter;
    uint32_t n_routed_experts, top_k, n_group, topk_group, norm_topk_prob;
    uint32_t mtp_layers, mtp_sublayers, mtp_use_repeated;
    float eps, rope_theta, routed_scaling, dt_min, dt_max;
    uint8_t block_type[256];
    uint8_t mtp_block_type[16];
    char pattern[257];
    char mtp_pattern[17];
    char b_pfx[96];
    char embed_name[SP_NAME_CAP];
    char norm_f_name[SP_NAME_CAP];
    char head_base[128];
    char mtp_pfx[96];
    uint32_t req_codec;
    bool head_is_embed, has_fp8, has_nvfp4;
} SpNemCfg;

#define SpNemFindOpt SpFindTensor
#define SpNemFind SpNeedTensor

static uint32_t SpNemJsonBool(const SparkJsonDocument *doc, int32_t obj, const char *key, uint32_t def_v)
{
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    bool val = false;
    if (tok >= 0 && SparkJsonGetBoolean(doc, tok, &val) == SPARK_STATUS_OK) return val ? 1u : 0u;
    return def_v;
}

static uint8_t SpNemParseBlockStr(const SparkJsonDocument *doc, int32_t tok)
{
    if (SparkJsonStringEquals(doc, tok, "mamba") || SparkJsonStringEquals(doc, tok, "linear_attention")) return 0u;
    if (SparkJsonStringEquals(doc, tok, "attention") || SparkJsonStringEquals(doc, tok, "full_attention")) return 1u;
    if (SparkJsonStringEquals(doc, tok, "mlp")) return 2u;
    return 3u;
}

static uint8_t SpNemParseBlockChar(char ch)
{
    if (ch == 'M') return 0u;
    if (ch == '*') return 1u;
    if (ch == '-') return 2u;
    return 3u;
}

static char SpNemBlockToChar(uint8_t bt)
{
    static const char map[4] = { 'M', '*', '-', 'E' };
    return map[bt & 3u];
}

static int32_t SpNemPickConfigObj(const SparkJsonDocument *doc, int32_t root)
{
    int32_t sub = SparkJsonFindObjectMember(doc, root, "llm_config");
    if (sub >= 0 && SparkJsonTokenIsType(doc, sub, SPARK_JSON_TOKEN_OBJECT)) return sub;
    sub = SparkJsonFindObjectMember(doc, root, "text_config");
    if (sub >= 0 && SparkJsonTokenIsType(doc, sub, SPARK_JSON_TOKEN_OBJECT)) return sub;
    return root;
}

static bool SpNemIsNemotronConfig(const char *source_dir)
{
    char cfg_path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root, obj, mt, arch;
    bool match = false;
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(cfg_path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    if (root >= 0 && SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT))
    {
        obj = SpNemPickConfigObj(&doc, root);
        mt = SparkJsonFindObjectMember(&doc, obj, "model_type");
        if (mt >= 0 && (SparkJsonStringEquals(&doc, mt, "nemotron_h") || SparkJsonStringEquals(&doc, mt, "nemotron")))
            match = true;
        if (!match && SparkJsonFindObjectMember(&doc, obj, "hybrid_override_pattern") >= 0) match = true;
        if (!match && SparkJsonFindObjectMember(&doc, obj, "layers_block_type") >= 0 &&
            SparkJsonFindObjectMember(&doc, obj, "mamba_num_heads") >= 0) match = true;
        arch = SparkJsonFindObjectMember(&doc, root, "architectures");
        if (!match && arch >= 0 && SparkJsonTokenIsType(&doc, arch, SPARK_JSON_TOKEN_ARRAY) &&
            SparkJsonGetArrayElementCount(&doc, arch) > 0u)
        {
            char *s = 0;
            if (SparkJsonCopyString(&doc, SparkJsonGetArrayElement(&doc, arch, 0u), &s) == SPARK_STATUS_OK && s != 0)
            {
                if (strstr(s, "Nemotron") != 0) match = true;
                free(s);
            }
        }
    }
    SparkJsonDocumentDestroy(&doc);
    return match;
}

static bool SpNemParsePatterns(const SparkJsonDocument *doc, int32_t obj, SpNemCfg *c)
{
    int32_t lbt = SparkJsonFindObjectMember(doc, obj, "layers_block_type");
    int32_t hop = SparkJsonFindObjectMember(doc, obj, "hybrid_override_pattern");
    int32_t mlbt = SparkJsonFindObjectMember(doc, obj, "mtp_layers_block_type");
    int32_t mhop = SparkJsonFindObjectMember(doc, obj, "mtp_hybrid_override_pattern");
    uint32_t i;
    if (c->layers > 256u) return false;
    if (lbt >= 0)
    {
        uint32_t n;
        if (!SparkJsonTokenIsType(doc, lbt, SPARK_JSON_TOKEN_ARRAY)) return false;
        n = SparkJsonGetArrayElementCount(doc, lbt);
        if (n == 0u || n > 256u || (c->layers > 0u && n != c->layers)) return false;
        c->layers = n;
        for (i = 0u; i < c->layers; ++i)
            c->block_type[i] = SpNemParseBlockStr(doc, SparkJsonGetArrayElement(doc, lbt, i));
    }
    else if (hop >= 0)
    {
        char *pat = 0;
        size_t n;
        if (!SparkJsonTokenIsType(doc, hop, SPARK_JSON_TOKEN_STRING) ||
            SparkJsonCopyString(doc, hop, &pat) != SPARK_STATUS_OK || pat == 0) return false;
        n = strlen(pat);
        if (n == 0u || n > 256u || (c->layers > 0u && n != (size_t)c->layers)) { free(pat); return false; }
        c->layers = (uint32_t)n;
        for (i = 0u; i < c->layers; ++i) c->block_type[i] = SpNemParseBlockChar(pat[i]);
        free(pat);
    }
    else
    {
        if (c->layers == 0u) return false;
        for (i = 0u; i < c->layers; ++i) c->block_type[i] = (uint8_t)((i & 1u) != 0u ? 2u : 1u);
    }
    for (i = 0u; i < c->layers; ++i) c->pattern[i] = SpNemBlockToChar(c->block_type[i]);
    c->pattern[c->layers] = '\0';
    if (mlbt >= 0)
    {
        uint32_t n;
        if (!SparkJsonTokenIsType(doc, mlbt, SPARK_JSON_TOKEN_ARRAY)) return false;
        n = SparkJsonGetArrayElementCount(doc, mlbt);
        if (n > 16u) return false;
        c->mtp_sublayers = n;
        for (i = 0u; i < c->mtp_sublayers; ++i)
            c->mtp_block_type[i] = SpNemParseBlockStr(doc, SparkJsonGetArrayElement(doc, mlbt, i));
    }
    else if (mhop >= 0)
    {
        char *pat = 0;
        size_t n;
        if (!SparkJsonTokenIsType(doc, mhop, SPARK_JSON_TOKEN_STRING) ||
            SparkJsonCopyString(doc, mhop, &pat) != SPARK_STATUS_OK || pat == 0) return false;
        n = strlen(pat);
        if (n > 16u) { free(pat); return false; }
        c->mtp_sublayers = (uint32_t)n;
        for (i = 0u; i < c->mtp_sublayers; ++i) c->mtp_block_type[i] = SpNemParseBlockChar(pat[i]);
        free(pat);
    }
    for (i = 0u; i < c->mtp_sublayers; ++i) c->mtp_pattern[i] = SpNemBlockToChar(c->mtp_block_type[i]);
    c->mtp_pattern[c->mtp_sublayers] = '\0';
    return true;
}

static bool SpNemLoadConfig(const char *source_dir, SpNemCfg *c)
{
    char cfg_path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root, obj, tsl, mt;
    float prf = 1.0f;
    bool jok = true;
    memset(c, 0, sizeof(*c));
    c->mamba_num_heads = 128u; c->mamba_head_dim = 64u; c->ssm_state_size = 128u; c->n_groups = 8u; c->conv_kernel = 4u;
    c->num_attn_heads = 32u; c->num_kv_heads = 2u; c->n_group = 1u; c->topk_group = 1u; c->norm_topk_prob = 1u;
    c->routed_scaling = 1.0f; c->eps = 1.0e-5f; c->rope_theta = 500000.0f; c->dt_max = 1.0e30f;
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(cfg_path, &doc) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "sparkpipe_pack nemotron: failed to load %s\n", cfg_path);
        return false;
    }
    root = SparkJsonGetRootToken(&doc);
    if (root < 0 || !SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT))
    {
        SparkJsonDocumentDestroy(&doc);
        return false;
    }
    obj = SpNemPickConfigObj(&doc, root);
    jok = SpR1JsonU32(&doc, obj, "hidden_size", &c->hidden) && jok;
    jok = SpR1JsonU32(&doc, obj, "num_hidden_layers", &c->layers) && jok;
    jok = SpR1JsonU32(&doc, obj, "vocab_size", &c->vocab) && jok;
    jok = SpR1JsonU32(&doc, obj, "mamba_num_heads", &c->mamba_num_heads) && jok;
    jok = SpR1JsonU32(&doc, obj, "mamba_head_dim", &c->mamba_head_dim) && jok;
    jok = SpR1JsonU32(&doc, obj, "ssm_state_size", &c->ssm_state_size) && jok;
    jok = SpR1JsonU32(&doc, obj, "n_groups", &c->n_groups) && jok;
    jok = SpR1JsonU32(&doc, obj, "conv_kernel", &c->conv_kernel) && jok;
    jok = SpR1JsonU32(&doc, obj, "num_attention_heads", &c->num_attn_heads) && jok;
    jok = SpR1JsonU32(&doc, obj, "num_key_value_heads", &c->num_kv_heads) && jok;
    c->head_dim = c->num_attn_heads > 0u ? c->hidden / c->num_attn_heads : 128u;
    jok = SpR1JsonU32(&doc, obj, "head_dim", &c->head_dim) && jok;
    jok = SpR1JsonU32(&doc, obj, "intermediate_size", &c->dense_inter) && jok;
    jok = SpR1JsonU32(&doc, obj, "moe_latent_size", &c->moe_latent_size) && jok;
    jok = SpR1JsonU32(&doc, obj, "moe_intermediate_size", &c->moe_inter) && jok;
    jok = SpR1JsonU32(&doc, obj, "moe_shared_expert_intermediate_size", &c->share_inter) && jok;
    jok = SpR1JsonU32(&doc, obj, "n_routed_experts", &c->n_routed_experts) && jok;
    jok = SpR1JsonU32(&doc, obj, "num_experts_per_tok", &c->top_k) && jok;
    jok = SpR1JsonU32(&doc, obj, "n_group", &c->n_group) && jok;
    jok = SpR1JsonU32(&doc, obj, "topk_group", &c->topk_group) && jok;
    c->norm_topk_prob = SpNemJsonBool(&doc, obj, "norm_topk_prob", 1u);
    jok = SpR1JsonF32(&doc, obj, "routed_scaling_factor", &c->routed_scaling) && jok;
    jok = SpR1JsonF32(&doc, obj, "rms_norm_eps", &c->eps) && jok;
    jok = SpR1JsonF32(&doc, obj, "layer_norm_epsilon", &c->eps) && jok;
    jok = SpR1JsonF32(&doc, obj, "rope_theta", &c->rope_theta) && jok;
    mt = SparkJsonFindObjectMember(&doc, obj, "model_type");
    c->use_rope = SpNemJsonBool(&doc, obj, "use_rope", (mt >= 0 && SparkJsonStringEquals(&doc, mt, "nemotron")) ? 1u : 0u);
    jok = SpR1JsonF32(&doc, obj, "partial_rotary_factor", &prf) && jok;
    c->rotary_dim = (c->use_rope != 0u && prf > 0.0f && prf <= 1.0f) ? (uint32_t)((float)c->head_dim * prf + 0.5f) : 0u;
    tsl = SparkJsonFindObjectMember(&doc, obj, "time_step_limit");
    if (tsl >= 0 && SparkJsonTokenIsType(&doc, tsl, SPARK_JSON_TOKEN_ARRAY) && SparkJsonGetArrayElementCount(&doc, tsl) >= 2u)
    {
        jok = (SparkJsonGetFloat(&doc, SparkJsonGetArrayElement(&doc, tsl, 0u), &c->dt_min) == SPARK_STATUS_OK && isfinite(c->dt_min)) && jok;
        if (SparkJsonGetFloat(&doc, SparkJsonGetArrayElement(&doc, tsl, 1u), &c->dt_max) != SPARK_STATUS_OK || !isfinite(c->dt_max)) c->dt_max = 1.0e30f;
    }
    jok = SpR1JsonU32(&doc, obj, "mtp_num_hidden_layers", &c->mtp_layers) && jok;
    jok = SpR1JsonU32(&doc, obj, "num_nextn_predict_layers", &c->mtp_layers) && jok;
    c->mtp_use_repeated = SpNemJsonBool(&doc, obj, "mtp_use_repeated_layer", 0u);
    jok = jok && SpNemParsePatterns(&doc, obj, c);
    SparkJsonDocumentDestroy(&doc);
    bool has_mlp = false, has_moe = false;
    for (uint32_t l = 0u; jok && l < c->layers && l < 256u; ++l) { has_mlp = has_mlp || c->block_type[l] == 2u; has_moe = has_moe || c->block_type[l] == 3u; }
    for (uint32_t l = 0u; jok && c->mtp_layers > 0u && l < c->mtp_sublayers && l < 16u; ++l) { has_mlp = has_mlp || c->mtp_block_type[l] == 2u; has_moe = has_moe || c->mtp_block_type[l] == 3u; }
    if (!jok || c->hidden == 0u || c->layers == 0u || c->layers > 256u || c->vocab == 0u ||
        c->mamba_num_heads == 0u || c->mamba_head_dim == 0u || c->ssm_state_size == 0u ||
        c->n_groups == 0u || ((c->mamba_num_heads * c->mamba_head_dim) % c->n_groups) != 0u || c->conv_kernel == 0u ||
        c->num_attn_heads == 0u || c->num_kv_heads == 0u || c->head_dim == 0u || c->eps <= 0.0f ||
        (has_mlp && c->dense_inter == 0u) ||
        (has_moe && (c->n_routed_experts == 0u || c->moe_inter == 0u || c->top_k == 0u || c->top_k > c->n_routed_experts)) ||
        (c->use_rope != 0u && (c->rotary_dim < 2u || (c->rotary_dim % 2u) != 0u || c->rotary_dim > c->head_dim || !(c->rope_theta > 0.0f))))
    {
        fprintf(stderr, "sparkpipe_pack nemotron: invalid config hidden=%u layers=%u vocab=%u\n", c->hidden, c->layers, c->vocab);
        return false;
    }
    return true;
}

static bool SpNemDiscoverPrefixes(const SpCheckpoint *ckpt, SpNemCfg *c)
{
    static const char *const bpfx[] = {
        "language_model.backbone.", "backbone.", "stt_model.llm.backbone.",
        "stt_model.llm.model.", "stt_model.llm.", "language_model.model.", "model.", ""
    };
    static const char *const enames[] = { "embeddings.weight", "embed_tokens.weight", "embedding.weight" };
    static const char *const nnames[] = { "norm_f.weight", "norm.weight", "final_layernorm.weight" };
    static const char *const hbases[] = { "language_model.lm_head", "stt_model.llm.lm_head", "lm_head" };
    static const char *const mpfx[] = { "language_model.mtp.layers.", "mtp.layers.", "stt_model.llm.mtp.layers." };
    char probe[SP_NAME_CAP];
    size_t i, j;
    for (i = 0u; i < sizeof(bpfx) / sizeof(bpfx[0]); ++i)
    {
        for (j = 0u; j < sizeof(enames) / sizeof(enames[0]); ++j)
        {
            snprintf(probe, sizeof(probe), "%s%s", bpfx[i], enames[j]);
            if (SpNemFindOpt(ckpt, probe) != 0)
            {
                snprintf(c->b_pfx, sizeof(c->b_pfx), "%s", bpfx[i]);
                snprintf(c->embed_name, sizeof(c->embed_name), "%s", probe);
                break;
            }
        }
        if (c->embed_name[0] != '\0') break;
    }
    if (c->embed_name[0] == '\0')
    {
        fprintf(stderr, "sparkpipe_pack nemotron: could not locate embedding tensor\n");
        return false;
    }
    for (j = 0u; j < sizeof(nnames) / sizeof(nnames[0]); ++j)
    {
        snprintf(probe, sizeof(probe), "%s%s", c->b_pfx, nnames[j]);
        if (SpNemFindOpt(ckpt, probe) != 0)
        {
            snprintf(c->norm_f_name, sizeof(c->norm_f_name), "%s", probe);
            break;
        }
    }
    if (c->norm_f_name[0] == '\0')
    {
        fprintf(stderr, "sparkpipe_pack nemotron: could not locate final norm tensor under %s\n", c->b_pfx);
        return false;
    }
    for (i = 0u; i < sizeof(hbases) / sizeof(hbases[0]); ++i)
    {
        snprintf(probe, sizeof(probe), "%s.weight", hbases[i]);
        if (SpNemFindOpt(ckpt, probe) != 0)
        {
            snprintf(c->head_base, sizeof(c->head_base), "%s", hbases[i]);
            break;
        }
    }
    if (c->head_base[0] == '\0') c->head_is_embed = true;
    for (i = 0u; i < sizeof(mpfx) / sizeof(mpfx[0]); ++i)
    {
        snprintf(probe, sizeof(probe), "%s0.norm.weight", mpfx[i]);
        if (SpNemFindOpt(ckpt, probe) != 0)
        {
            snprintf(c->mtp_pfx, sizeof(c->mtp_pfx), "%s", mpfx[i]);
            break;
        }
    }
    if (c->mtp_pfx[0] == '\0') { c->mtp_layers = 0u; c->mtp_sublayers = 0u; }
    return true;
}

static bool SpNemEmitConverted1D(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const char *src_name, const char *dst_name, uint32_t count, bool shard, bool to_f32)
{
    const SpTensorMeta *tm = 0;
    if (tp == 0u || (shard && (count % tp) != 0u)) return false;
    const uint32_t local_n = shard ? (count / tp) : count;
    const uint32_t out_elem = to_f32 ? (uint32_t)sizeof(float) : (uint32_t)sizeof(uint16_t);
    const char *kind = to_f32 ? "f32" : "bf16";
    const uint8_t *raw;
    uint8_t *buf;
    uint32_t shape[1] = { local_n };
    uint32_t r, k;
    bool ok = true;
    raw = SpNeedFloatRaw(ckpt, src_name, (uint64_t)count, &tm);
    if (raw == 0 || (buf = (uint8_t *)malloc((size_t)local_n * out_elem)) == 0) return false;
    for (r = 0u; ok && r < tp; ++r)
    {
        const uint32_t off = shard ? r * local_n : 0u;
        for (k = 0u; k < local_n; ++k)
        {
            const float v = SpLoadElementF32(raw, tm->dtype, (size_t)(off + k));
            if (to_f32) memcpy(buf + (size_t)k * sizeof(float), &v, sizeof(v));
            else { uint16_t b = SpF32ToBf16(v); memcpy(buf + (size_t)k * sizeof(uint16_t), &b, sizeof(b)); }
        }
        ok = SpWriterAppendEntry(&writers[r], dst_name, kind, shape, 1u, buf, (size_t)local_n * out_elem, false, 0.0f);
    }
    free(buf);
    return ok;
}

static bool SpNemEmitBf16TensorQ(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const SpTensorMeta *tm, const char *dst_name, uint32_t mode, uint32_t rows, uint32_t cols, uint32_t kv_heads, uint32_t codec)
{
    const uint64_t total_elems = (uint64_t)rows * cols;
    const uint8_t *raw = (tm != 0 && tm->ndim == 2u && tm->shape[0] == rows && tm->shape[1] == cols) ? SpTensorTypedRaw(ckpt, tm, total_elems, false) : 0;
    uint16_t *bf = 0; const uint16_t *sb; uint32_t r, row; bool ok = true;
    if (raw == 0 || tp == 0u) return false;
    if (tm->dtype == SP_DTYPE_BF16) sb = (const uint16_t *)raw;
    else {
        bf = (uint16_t *)malloc((size_t)total_elems * sizeof(uint16_t));
        if (bf == 0) return false;
        for (uint64_t k = 0u; k < total_elems; ++k) bf[k] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)k));
        sb = bf;
    }
    if (mode == 0u) {
        for (r = 0u; ok && r < tp; ++r) ok = SpEmitQuantBf16(&writers[r], dst_name, sb, 1u, rows, cols, codec, true);
    } else if (mode == 1u) {
        const uint32_t sr = rows / tp; ok = (rows % tp) == 0u;
        for (r = 0u; ok && r < tp; ++r) ok = SpEmitQuantBf16(&writers[r], dst_name, sb + (size_t)r * sr * cols, 1u, sr, cols, codec, true);
    } else if (mode == 2u) {
        const uint32_t sc = cols / tp; uint16_t *tmp = (uint16_t *)malloc((size_t)rows * sc * sizeof(uint16_t));
        ok = (cols % tp) == 0u && tmp != 0;
        for (r = 0u; ok && r < tp; ++r) {
            for (row = 0u; row < rows; ++row) memcpy(tmp + (size_t)row * sc, sb + (size_t)row * cols + (size_t)r * sc, (size_t)sc * sizeof(uint16_t));
            ok = SpEmitQuantBf16(&writers[r], dst_name, tmp, 1u, rows, sc, codec, true);
        }
        free(tmp);
    } else {
        if (kv_heads == 0u || (rows % kv_heads) != 0u || ((kv_heads % tp) != 0u && (tp % kv_heads) != 0u)) { free(bf); return false; }
        const uint32_t hd = rows / kv_heads, lkv = tp <= kv_heads ? (kv_heads / tp) : 1u, rg = tp <= kv_heads ? 1u : (tp / kv_heads);
        for (r = 0u; ok && r < tp; ++r) {
            const uint32_t h0 = tp <= kv_heads ? r * lkv : r / rg;
            ok = SpEmitQuantBf16(&writers[r], dst_name, sb + (size_t)h0 * hd * cols, 1u, lkv * hd, cols, codec, true);
        }
    }
    free(bf); return ok;
}

static bool SpNemEmitBf16Tensor(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const SpTensorMeta *tm, const char *dst_name, uint32_t mode, uint32_t rows, uint32_t cols, uint32_t kv_heads)
{ return SpNemEmitBf16TensorQ(writers, tp, ckpt, tm, dst_name, mode, rows, cols, kv_heads, SPARK_WEIGHT_CODEC_BF16); }

static bool SpNemEmitFp8Scale(SpRankWriter *w, const char *ds, uint32_t lr, uint32_t lc, float sc) {
    uint32_t sbk = (lc + 127u) / 128u, sh[2] = { lr, sbk };
    size_t n = (size_t)lr * sbk, k;
    float *sb = (float *)malloc(n * sizeof(float));
    if (sb == 0) return false;
    for (k = 0u; k < n; ++k) sb[k] = sc;
    bool ok = SpWriterAppendEntry(w, ds, "f32", sh, 2u, sb, n * sizeof(float), false, 0.0f);
    free(sb); return ok;
}
static bool SpNemEmitFp8Linear(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const SpTensorMeta *tw, const char *src_base, const char *dst_name, uint32_t mode, uint32_t rows, uint32_t cols, uint32_t kv_heads) {
    char skey[512], ds[192];
    const SpTensorMeta *ts;
    float sc = 1.0f;
    uint32_t r, lr = rows, lc = cols;
    snprintf(skey, sizeof(skey), "%s.weight_scale", src_base);
    snprintf(ds, sizeof(ds), "%s.scale", dst_name);
    ts = SpNemFindOpt(ckpt, skey);
    if (ts != 0 && !SpLoadScalarF32(ckpt, ts, &sc)) return false;
    if (mode == 0u) { if (!SpMm3EmitRep(writers, tp, ckpt, tw->name, dst_name, "fp8_e4m3", rows, cols, 1u)) return false; }
    else if (mode == 1u) { lr = rows / tp; if (!SpMm3EmitRow(writers, tp, ckpt, tw->name, dst_name, "fp8_e4m3", rows, cols, 1u)) return false; }
    else if (mode == 2u) { lc = cols / tp; if (!SpMm3EmitCol(writers, tp, ckpt, tw->name, dst_name, "fp8_e4m3", rows, cols, 1u)) return false; }
    else {
        if (kv_heads == 0u || (rows % kv_heads) != 0u || ((kv_heads % tp) != 0u && (tp % kv_heads) != 0u) ||
            !SpMm3EmitKv(writers, tp, ckpt, tw->name, dst_name, "fp8_e4m3", kv_heads, rows / kv_heads, cols, 1u)) return false;
        lr = (tp <= kv_heads ? (kv_heads / tp) : 1u) * (rows / kv_heads);
    }
    for (r = 0u; r < tp; ++r) if (!SpNemEmitFp8Scale(&writers[r], ds, lr, lc, sc)) return false;
    return true;
}

static bool SpNemEmitNvfp4Linear(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const SpTensorMeta *tw, const char *src_base, const char *dst_name, uint32_t mode, uint32_t rows, uint32_t cols)
{
    char n_ws[512], n_s2[512], ds[192];
    const SpTensorMeta *ts, *tg;
    const uint8_t *rw, *rs;
    float s2 = 1.0f;
    uint32_t r, row;
    bool ok = true;
    if (tp == 0u || (cols % 16u) != 0u || mode > 2u) return false;
    snprintf(n_ws, sizeof(n_ws), "%s.weight_scale", src_base);
    snprintf(n_s2, sizeof(n_s2), "%s.weight_scale_2", src_base);
    snprintf(ds, sizeof(ds), "%s.scale", dst_name);
    ts = SpNemFind(ckpt, n_ws);
    tg = SpNemFindOpt(ckpt, n_s2);
    if (tg == 0)
    {
        snprintf(n_s2, sizeof(n_s2), "%s.weight_global_scale", src_base);
        tg = SpNemFind(ckpt, n_s2);
    }
    if (ts == 0 || tg == 0 || (ts->dtype != SP_DTYPE_U8 && ts->dtype != SP_DTYPE_F8_E4M3)) return false;
    rw = SpMm3Raw(ckpt, tw, (uint64_t)rows * (cols / 2u));
    rs = SpMm3Raw(ckpt, ts, (uint64_t)rows * (cols / 16u));
    if (rw == 0 || rs == 0 || !SpLoadScalarF32(ckpt, tg, &s2)) return false;
    if (strstr(tg->name, "weight_global_scale") != 0 && s2 != 0.0f) s2 = 1.0f / s2;
    if (mode == 1u || mode == 0u)
    {
        const uint32_t sr = mode == 1u ? (rows / tp) : rows;
        const size_t w_sz = (size_t)sr * (cols / 2u);
        const size_t bs_sz = (size_t)sr * (cols / 16u);
        const size_t s_sz = sizeof(float) + bs_sz;
        uint8_t *sb = (uint8_t *)malloc(s_sz);
        uint32_t wsh[2] = { sr, cols / 2u }, ssh[1] = { (uint32_t)s_sz };
        if (sb == 0 || (mode == 1u && (rows % tp) != 0u)) { free(sb); return false; }
        memcpy(sb, &s2, sizeof(s2));
        for (r = 0u; ok && r < tp; ++r)
        {
            const uint32_t r0 = mode == 1u ? r * sr : 0u;
            memcpy(sb + sizeof(float), rs + (size_t)r0 * (cols / 16u), bs_sz);
            ok = SpWriterAppendEntry(&writers[r], dst_name, "nvfp4", wsh, 2u, rw + (size_t)r0 * (cols / 2u), w_sz, false, 0.0f) &&
                 SpWriterAppendEntry(&writers[r], ds, "u8", ssh, 1u, sb, s_sz, false, 0.0f);
        }
        free(sb);
        return ok;
    }
    {
        const uint32_t sc = cols / tp;
        const size_t w_row = sc / 2u, s_row = sc / 16u;
        const size_t w_sz = (size_t)rows * w_row, s_sz = sizeof(float) + (size_t)rows * s_row;
        uint8_t *wb = (uint8_t *)malloc(w_sz), *sb = (uint8_t *)malloc(s_sz);
        uint32_t wsh[2] = { rows, (uint32_t)w_row }, ssh[1] = { (uint32_t)s_sz };
        if ((cols % tp) != 0u || (sc % 16u) != 0u || wb == 0 || sb == 0) { free(wb); free(sb); return false; }
        memcpy(sb, &s2, sizeof(s2));
        for (r = 0u; ok && r < tp; ++r)
        {
            for (row = 0u; row < rows; ++row)
            {
                memcpy(wb + (size_t)row * w_row, rw + (size_t)row * (cols / 2u) + (size_t)r * w_row, w_row);
                memcpy(sb + sizeof(float) + (size_t)row * s_row, rs + (size_t)row * (cols / 16u) + (size_t)r * s_row, s_row);
            }
            ok = SpWriterAppendEntry(&writers[r], dst_name, "nvfp4", wsh, 2u, wb, w_sz, false, 0.0f) &&
                 SpWriterAppendEntry(&writers[r], ds, "u8", ssh, 1u, sb, s_sz, false, 0.0f);
        }
        free(wb); free(sb);
        return ok;
    }
}

static bool SpNemEmitLinearAuto(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    SpNemCfg *c, const char *src_base, const char *dst_name, uint32_t mode, uint32_t rows, uint32_t cols, uint32_t kv_heads)
{
    char wkey[512];
    const SpTensorMeta *tw;
    snprintf(wkey, sizeof(wkey), "%s.weight", src_base);
    tw = SpNemFindOpt(ckpt, wkey);
    if (tw == 0)
    {
        snprintf(wkey, sizeof(wkey), "%s.weight_packed", src_base);
        tw = SpNemFind(ckpt, wkey);
    }
    if (tw == 0) return false;
    if (tw->dtype == SP_DTYPE_U8)
    {
        c->has_nvfp4 = true;
        return SpNemEmitNvfp4Linear(writers, tp, ckpt, tw, src_base, dst_name, mode, rows, cols);
    }
    if (tw->dtype == SP_DTYPE_F8_E4M3)
    {
        c->has_fp8 = true;
        return SpNemEmitFp8Linear(writers, tp, ckpt, tw, src_base, dst_name, mode, rows, cols, kv_heads);
    }
    const size_t dl = strlen(dst_name);
    const bool is_gate = dl >= 8u && strcmp(dst_name + dl - 8u, "moe.gate") == 0;
    const uint32_t qcodec = (!is_gate && c->req_codec != 0u) ? c->req_codec : SPARK_WEIGHT_CODEC_BF16;
    if (qcodec == SPARK_WEIGHT_CODEC_FP8_E4M3) c->has_fp8 = true;
    else if (qcodec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) c->has_nvfp4 = true;
    return SpNemEmitBf16TensorQ(writers, tp, ckpt, tw, dst_name, mode, rows, cols, kv_heads, qcodec);
}

static bool SpNemEmitMambaInProj(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    SpNemCfg *c, const char *src_base, const char *dst_name)
{
    char wkey[512], skey[512], ds[192];
    const SpTensorMeta *tw, *ts;
    const uint32_t d_in = c->mamba_num_heads * c->mamba_head_dim;
    const uint32_t ng = c->n_groups, ds_n = c->ssm_state_size, mh = c->mamba_num_heads, H = c->hidden;
    const uint32_t l_mh = mh / tp, l_din = l_mh * c->mamba_head_dim;
    const uint32_t l_ng = tp <= ng ? (ng / tp) : 1u;
    const uint32_t rep_g = tp <= ng ? 1u : (tp / ng);
    const uint32_t tot_rows = 2u * d_in + 2u * ng * ds_n + mh;
    const uint32_t loc_rows = 2u * l_din + 2u * l_ng * ds_n + l_mh;
    const uint8_t *raw;
    uint32_t elem_b, r;
    const char *kind;
    uint8_t *buf;
    uint32_t sh[2] = { loc_rows, H };
    bool ok = true, is_fp8;
    snprintf(wkey, sizeof(wkey), "%s.weight", src_base);
    tw = SpNemFind(ckpt, wkey);
    if (tw == 0 || (mh % tp) != 0u || ((ng % tp) != 0u && (tp % ng) != 0u)) return false;
    is_fp8 = (tw->dtype == SP_DTYPE_F8_E4M3);
    if (is_fp8) c->has_fp8 = true;
    elem_b = is_fp8 ? (uint32_t)sizeof(uint8_t) : (uint32_t)sizeof(uint16_t);
    kind = is_fp8 ? "fp8_e4m3" : "bf16";
    raw = SpTensorTypedRaw(ckpt, tw, (uint64_t)tot_rows * H, true);
    if (raw == 0 || (buf = (uint8_t *)malloc((size_t)loc_rows * H * elem_b)) == 0) return false;
    for (r = 0u; ok && r < tp; ++r)
    {
        const uint32_t g0 = tp <= ng ? r * l_ng : r / rep_g;
        const uint32_t seg_src[5] = {
            r * l_din, d_in + r * l_din,
            2u * d_in + g0 * ds_n, 2u * d_in + ng * ds_n + g0 * ds_n,
            2u * d_in + 2u * ng * ds_n + r * l_mh
        };
        const uint32_t seg_cnt[5] = { l_din, l_din, l_ng * ds_n, l_ng * ds_n, l_mh };
        size_t dst_off = 0u;
        uint32_t seg;
        for (seg = 0u; seg < 5u; ++seg)
        {
            const size_t elems = (size_t)seg_cnt[seg] * H;
            const size_t src_e = (size_t)seg_src[seg] * H;
            if (is_fp8 || tw->dtype == SP_DTYPE_BF16)
                memcpy(buf + dst_off * elem_b, raw + src_e * elem_b, elems * elem_b);
            else
            {
                for (size_t k = 0u; k < elems; ++k)
                {
                    uint16_t b = SpF32ToBf16(SpLoadElementF32(raw, tw->dtype, src_e + k));
                    memcpy(buf + (dst_off + k) * sizeof(uint16_t), &b, sizeof(b));
                }
            }
            dst_off += elems;
        }
        if (is_fp8) ok = SpWriterAppendEntry(&writers[r], dst_name, kind, sh, 2u, buf, (size_t)loc_rows * H * elem_b, false, 0.0f);
        else {
            const uint32_t qcodec = c->req_codec != 0u ? c->req_codec : SPARK_WEIGHT_CODEC_BF16;
            if (qcodec == SPARK_WEIGHT_CODEC_FP8_E4M3) c->has_fp8 = true;
            else if (qcodec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) c->has_nvfp4 = true;
            ok = SpEmitQuantBf16(&writers[r], dst_name, (const uint16_t *)buf, 1u, loc_rows, H, qcodec, true);
        }
        if (ok && is_fp8)
        {
            float sc = 1.0f;
            snprintf(skey, sizeof(skey), "%s.weight_scale", src_base);
            snprintf(ds, sizeof(ds), "%s.scale", dst_name);
            ts = SpNemFindOpt(ckpt, skey);
            if (ts != 0 && !SpLoadScalarF32(ckpt, ts, &sc)) { ok = false; break; }
            ok = SpNemEmitFp8Scale(&writers[r], ds, loc_rows, H, sc);
        }
    }
    free(buf);
    return ok;
}

static bool SpNemEmitMambaConv(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const SpNemCfg *c, const char *src_name, const char *dst_name, uint32_t width)
{
    const SpTensorMeta *tm = 0;
    const uint32_t d_in = c->mamba_num_heads * c->mamba_head_dim;
    const uint32_t ng = c->n_groups, ds_n = c->ssm_state_size;
    const uint32_t l_din = d_in / tp, l_ng = tp <= ng ? (ng / tp) : 1u, rep_g = tp <= ng ? 1u : (tp / ng);
    const uint32_t tot_c = d_in + 2u * ng * ds_n, loc_c = l_din + 2u * l_ng * ds_n;
    const uint8_t *raw;
    uint16_t *buf;
    uint32_t sh[2] = { loc_c, width };
    uint32_t ndim = width > 1u ? 2u : 1u;
    uint32_t r, seg;
    bool ok = true;
    if ((d_in % tp) != 0u || ((ng % tp) != 0u && (tp % ng) != 0u)) return false;
    raw = SpNeedFloatRaw(ckpt, src_name, (uint64_t)tot_c * width, &tm);
    if (raw == 0 || (buf = (uint16_t *)malloc((size_t)loc_c * width * sizeof(uint16_t))) == 0) return false;
    for (r = 0u; ok && r < tp; ++r)
    {
        const uint32_t g0 = tp <= ng ? r * l_ng : r / rep_g;
        const uint32_t seg_src[3] = { r * l_din, d_in + g0 * ds_n, d_in + ng * ds_n + g0 * ds_n };
        const uint32_t seg_cnt[3] = { l_din, l_ng * ds_n, l_ng * ds_n };
        size_t dst_off = 0u;
        for (seg = 0u; seg < 3u; ++seg)
        {
            const size_t elems = (size_t)seg_cnt[seg] * width;
            const size_t src_e = (size_t)seg_src[seg] * width;
            if (tm->dtype == SP_DTYPE_BF16)
                memcpy(buf + dst_off, raw + src_e * sizeof(uint16_t), elems * sizeof(uint16_t));
            else
                for (size_t k = 0u; k < elems; ++k) buf[dst_off + k] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, src_e + k));
            dst_off += elems;
        }
        ok = SpWriterAppendEntry(&writers[r], dst_name, "bf16", sh, ndim, buf, (size_t)loc_c * width * sizeof(uint16_t), false, 0.0f);
    }
    free(buf);
    return ok;
}

static bool SpNemEmitMoeGroup(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    SpNemCfg *c, const char *src_pfx, const char *dst_pfx, const char *proj_tag, const char *out_tag, uint32_t out_dim, uint32_t in_dim)
{
    const uint32_t n_e = c->n_routed_experts, local_e = n_e / tp;
    char probe[512], dw[192], ds[192];
    const SpTensorMeta *t0;
    uint32_t r, le;
    bool ok = (n_e % tp) == 0u;
    snprintf(probe, sizeof(probe), "%sexperts.0.%s.weight", src_pfx, proj_tag);
    t0 = SpNemFindOpt(ckpt, probe);
    if (t0 == 0)
    {
        snprintf(probe, sizeof(probe), "%sexperts.0.%s.weight_packed", src_pfx, proj_tag);
        t0 = SpNemFind(ckpt, probe);
    }
    if (!ok || t0 == 0) return false;
    snprintf(dw, sizeof(dw), "%s%s", dst_pfx, out_tag);
    snprintf(ds, sizeof(ds), "%s%s.scale", dst_pfx, out_tag);
    if (t0->dtype == SP_DTYPE_U8)
    {
        const size_t one_w = (size_t)out_dim * (in_dim / 2u), one_s = (size_t)out_dim * (in_dim / 16u);
        const size_t tot_w = (size_t)local_e * one_w, tot_s = (size_t)local_e * (sizeof(float) + one_s);
        uint8_t *wb = (uint8_t *)malloc(tot_w), *sb = (uint8_t *)malloc(tot_s);
        uint32_t wsh[3] = { local_e, out_dim, in_dim / 2u }, ssh[1] = { (uint32_t)tot_s };
        c->has_nvfp4 = true;
        if ((in_dim % 16u) != 0u || wb == 0 || sb == 0) { free(wb); free(sb); return false; }
        for (r = 0u; ok && r < tp; ++r)
        {
            for (le = 0u; ok && le < local_e; ++le)
            {
                const uint32_t e = r * local_e + le;
                char nw[512], ns[512], ng[512];
                const SpTensorMeta *tw, *ts, *tg;
                const uint8_t *rw, *rs;
                float s2 = 1.0f;
                snprintf(nw, sizeof(nw), "%sexperts.%u.%s.weight", src_pfx, e, proj_tag);
                tw = SpNemFindOpt(ckpt, nw);
                if (tw == 0) { snprintf(nw, sizeof(nw), "%sexperts.%u.%s.weight_packed", src_pfx, e, proj_tag); tw = SpNemFind(ckpt, nw); }
                snprintf(ns, sizeof(ns), "%sexperts.%u.%s.weight_scale", src_pfx, e, proj_tag);
                ts = SpNemFind(ckpt, ns);
                snprintf(ng, sizeof(ng), "%sexperts.%u.%s.weight_scale_2", src_pfx, e, proj_tag);
                tg = SpNemFindOpt(ckpt, ng);
                if (tg == 0) { snprintf(ng, sizeof(ng), "%sexperts.%u.%s.weight_global_scale", src_pfx, e, proj_tag); tg = SpNemFind(ckpt, ng); }
                rw = (tw && tw->dtype == SP_DTYPE_U8) ? SpMm3Raw(ckpt, tw, one_w) : 0;
                rs = (ts && (ts->dtype == SP_DTYPE_U8 || ts->dtype == SP_DTYPE_F8_E4M3)) ? SpMm3Raw(ckpt, ts, one_s) : 0;
                if (!rw || !rs || !SpLoadScalarF32(ckpt, tg, &s2)) { ok = false; break; }
                if (strstr(tg->name, "weight_global_scale") != 0 && s2 != 0.0f) s2 = 1.0f / s2;
                memcpy(wb + (size_t)le * one_w, rw, one_w);
                memcpy(sb + (size_t)le * sizeof(float), &s2, sizeof(s2));
                memcpy(sb + (size_t)local_e * sizeof(float) + (size_t)le * one_s, rs, one_s);
            }
            if (ok) ok = SpWriterAppendEntry(&writers[r], dw, "nvfp4", wsh, 3u, wb, tot_w, false, 0.0f) &&
                         SpWriterAppendEntry(&writers[r], ds, "u8", ssh, 1u, sb, tot_s, false, 0.0f);
        }
        free(wb); free(sb);
        return ok;
    }
    if (t0->dtype == SP_DTYPE_F8_E4M3)
    {
        const size_t one_w = (size_t)out_dim * in_dim, tot_w = (size_t)local_e * one_w;
        uint8_t *wb = (uint8_t *)malloc(tot_w);
        float *sb = (float *)malloc((size_t)local_e * sizeof(float));
        uint32_t wsh[3] = { local_e, out_dim, in_dim }, ssh[1] = { local_e };
        c->has_fp8 = true;
        if (wb == 0 || sb == 0) { free(wb); free(sb); return false; }
        for (r = 0u; ok && r < tp; ++r)
        {
            for (le = 0u; ok && le < local_e; ++le)
            {
                const uint32_t e = r * local_e + le;
                char nw[512], ns[512];
                const SpTensorMeta *tw, *ts;
                const uint8_t *rw;
                float s1 = 1.0f;
                snprintf(nw, sizeof(nw), "%sexperts.%u.%s.weight", src_pfx, e, proj_tag);
                snprintf(ns, sizeof(ns), "%sexperts.%u.%s.weight_scale", src_pfx, e, proj_tag);
                tw = SpNemFind(ckpt, nw);
                rw = (tw && tw->dtype == SP_DTYPE_F8_E4M3) ? SpMm3Raw(ckpt, tw, one_w) : 0;
                ts = SpNemFindOpt(ckpt, ns);
                if (!rw || (ts != 0 && !SpLoadScalarF32(ckpt, ts, &s1))) { ok = false; break; }
                memcpy(wb + (size_t)le * one_w, rw, one_w);
                sb[le] = s1;
            }
            if (ok) ok = SpWriterAppendEntry(&writers[r], dw, "fp8_e4m3", wsh, 3u, wb, tot_w, false, 0.0f) &&
                         SpWriterAppendEntry(&writers[r], ds, "f32", ssh, 1u, sb, (size_t)local_e * sizeof(float), false, 0.0f);
        }
        free(wb); free(sb);
        return ok;
    }
    {
        const size_t one_e = (size_t)out_dim * in_dim, tot_e = (size_t)local_e * one_e;
        const uint32_t qcodec = c->req_codec != 0u ? c->req_codec : SPARK_WEIGHT_CODEC_BF16;
        uint16_t *wb = (uint16_t *)malloc(tot_e * sizeof(uint16_t));
        if (wb == 0) return false;
        if (qcodec == SPARK_WEIGHT_CODEC_FP8_E4M3) c->has_fp8 = true;
        else if (qcodec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) c->has_nvfp4 = true;
        for (r = 0u; ok && r < tp; ++r)
        {
            for (le = 0u; ok && le < local_e; ++le)
            {
                const uint32_t e = r * local_e + le;
                char nw[512]; const SpTensorMeta *tw = 0; const uint8_t *rw;
                snprintf(nw, sizeof(nw), "%sexperts.%u.%s.weight", src_pfx, e, proj_tag);
                rw = SpNeedFloatRaw(ckpt, nw, one_e, &tw);
                if (rw == 0) { ok = false; break; }
                if (tw->dtype == SP_DTYPE_BF16) memcpy(wb + (size_t)le * one_e, rw, one_e * sizeof(uint16_t));
                else for (size_t k = 0u; k < one_e; ++k) wb[(size_t)le * one_e + k] = SpF32ToBf16(SpLoadElementF32(rw, tw->dtype, k));
            }
            if (ok) ok = SpEmitQuantBf16(&writers[r], dw, wb, local_e, out_dim, in_dim, qcodec, true);
        }
        free(wb); return ok;
    }
}

static bool SpNemEmitBlock(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    SpNemCfg *c, const char *src_layer_pfx, const char *dst_pfx, uint8_t bt)
{
    char sb[384], db[128], mpfx[192];
    const uint32_t H = c->hidden;
    snprintf(sb, sizeof(sb), "%snorm.weight", src_layer_pfx);
    if (SpNemFindOpt(ckpt, sb) == 0) snprintf(sb, sizeof(sb), "%sinput_layernorm.weight", src_layer_pfx);
    snprintf(db, sizeof(db), "%snorm", dst_pfx);
    if (!SpNemEmitConverted1D(writers, tp, ckpt, sb, db, H, false, false)) return false;
    snprintf(mpfx, sizeof(mpfx), "%smixer.", src_layer_pfx);
    if (bt == 0u)
    {
        const uint32_t d_in = c->mamba_num_heads * c->mamba_head_dim;
        snprintf(sb, sizeof(sb), "%sin_proj", mpfx);
        snprintf(db, sizeof(db), "%smamba.in_proj", dst_pfx);
        if (!SpNemEmitMambaInProj(writers, tp, ckpt, c, sb, db)) return false;
        snprintf(sb, sizeof(sb), "%sconv1d.weight", mpfx);
        snprintf(db, sizeof(db), "%smamba.conv_w", dst_pfx);
        if (!SpNemEmitMambaConv(writers, tp, ckpt, c, sb, db, c->conv_kernel)) return false;
        snprintf(sb, sizeof(sb), "%sconv1d.bias", mpfx);
        snprintf(db, sizeof(db), "%smamba.conv_b", dst_pfx);
        if (SpNemFindOpt(ckpt, sb) != 0 && !SpNemEmitMambaConv(writers, tp, ckpt, c, sb, db, 1u)) return false;
        snprintf(sb, sizeof(sb), "%sA_log", mpfx);
        snprintf(db, sizeof(db), "%smamba.a_log", dst_pfx);
        if (!SpNemEmitConverted1D(writers, tp, ckpt, sb, db, c->mamba_num_heads, true, true)) return false;
        snprintf(sb, sizeof(sb), "%sD", mpfx);
        snprintf(db, sizeof(db), "%smamba.d", dst_pfx);
        if (!SpNemEmitConverted1D(writers, tp, ckpt, sb, db, c->mamba_num_heads, true, true)) return false;
        snprintf(sb, sizeof(sb), "%sdt_bias", mpfx);
        snprintf(db, sizeof(db), "%smamba.dt_bias", dst_pfx);
        if (!SpNemEmitConverted1D(writers, tp, ckpt, sb, db, c->mamba_num_heads, true, true)) return false;
        snprintf(sb, sizeof(sb), "%snorm.weight", mpfx);
        snprintf(db, sizeof(db), "%smamba.norm", dst_pfx);
        if (!SpNemEmitConverted1D(writers, tp, ckpt, sb, db, d_in, true, false)) return false;
        snprintf(sb, sizeof(sb), "%sout_proj", mpfx);
        snprintf(db, sizeof(db), "%smamba.out_proj", dst_pfx);
        return SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 2u, H, d_in, 0u);
    }
    if (bt == 1u)
    {
        const uint32_t qw = c->num_attn_heads * c->head_dim, kvw = c->num_kv_heads * c->head_dim;
        snprintf(sb, sizeof(sb), "%sq_proj.weight", mpfx);
        if (SpNemFindOpt(ckpt, sb) == 0) snprintf(mpfx, sizeof(mpfx), "%sself_attn.", src_layer_pfx);
        snprintf(sb, sizeof(sb), "%sq_proj", mpfx); snprintf(db, sizeof(db), "%sattn.q_proj", dst_pfx);
        if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 1u, qw, H, 0u)) return false;
        snprintf(sb, sizeof(sb), "%sk_proj", mpfx); snprintf(db, sizeof(db), "%sattn.k_proj", dst_pfx);
        if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 3u, kvw, H, c->num_kv_heads)) return false;
        snprintf(sb, sizeof(sb), "%sv_proj", mpfx); snprintf(db, sizeof(db), "%sattn.v_proj", dst_pfx);
        if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 3u, kvw, H, c->num_kv_heads)) return false;
        snprintf(sb, sizeof(sb), "%so_proj", mpfx); snprintf(db, sizeof(db), "%sattn.o_proj", dst_pfx);
        return SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 2u, H, qw, 0u);
    }
    if (bt == 2u)
    {
        snprintf(sb, sizeof(sb), "%sup_proj.weight", mpfx);
        if (SpNemFindOpt(ckpt, sb) == 0) snprintf(mpfx, sizeof(mpfx), "%smlp.", src_layer_pfx);
        snprintf(sb, sizeof(sb), "%sup_proj", mpfx); snprintf(db, sizeof(db), "%smlp.up_proj", dst_pfx);
        if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 1u, c->dense_inter, H, 0u)) return false;
        snprintf(sb, sizeof(sb), "%sdown_proj", mpfx); snprintf(db, sizeof(db), "%smlp.down_proj", dst_pfx);
        return SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 2u, H, c->dense_inter, 0u);
    }
    {
        const uint32_t edim = c->moe_latent_size != 0u ? c->moe_latent_size : H;
        snprintf(sb, sizeof(sb), "%sgate", mpfx); snprintf(db, sizeof(db), "%smoe.gate", dst_pfx);
        if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 0u, c->n_routed_experts, H, 0u)) return false;
        snprintf(sb, sizeof(sb), "%sgate.e_score_correction_bias", mpfx); snprintf(db, sizeof(db), "%smoe.router_bias", dst_pfx);
        if (SpNemFindOpt(ckpt, sb) != 0 && !SpNemEmitConverted1D(writers, tp, ckpt, sb, db, c->n_routed_experts, false, true)) return false;
        if (c->moe_latent_size != 0u)
        {
            snprintf(sb, sizeof(sb), "%sfc1_latent_proj", mpfx); snprintf(db, sizeof(db), "%smoe.fc1_latent", dst_pfx);
            if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 0u, c->moe_latent_size, H, 0u)) return false;
            snprintf(sb, sizeof(sb), "%sfc2_latent_proj", mpfx); snprintf(db, sizeof(db), "%smoe.fc2_latent", dst_pfx);
            if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 0u, H, c->moe_latent_size, 0u)) return false;
        }
        if (c->share_inter != 0u)
        {
            snprintf(sb, sizeof(sb), "%sshared_experts.up_proj", mpfx); snprintf(db, sizeof(db), "%sshare.up_proj", dst_pfx);
            if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 1u, c->share_inter, H, 0u)) return false;
            snprintf(sb, sizeof(sb), "%sshared_experts.down_proj", mpfx); snprintf(db, sizeof(db), "%sshare.down_proj", dst_pfx);
            if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 2u, H, c->share_inter, 0u)) return false;
        }
        return SpNemEmitMoeGroup(writers, tp, ckpt, c, mpfx, dst_pfx, "up_proj", "moe.up", c->moe_inter, edim) &&
               SpNemEmitMoeGroup(writers, tp, ckpt, c, mpfx, dst_pfx, "down_proj", "moe.down", edim, c->moe_inter);
    }
}

static bool SpNemEmitHead(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt, SpNemCfg *c)
{
    char wkey[SP_NAME_CAP], skey[SP_NAME_CAP];
    const SpTensorMeta *tw, *ts;
    if (writers == 0 || ckpt == 0 || c == 0 || tp == 0u || (c->vocab % tp) != 0u) return false;
    if (c->head_is_embed)
    {
        tw = SpNemFind(ckpt, c->embed_name);
        return tw != 0 && SpNemEmitBf16Tensor(writers, tp, ckpt, tw, "head", 1u, c->vocab, c->hidden, 0u);
    }
    snprintf(wkey, sizeof(wkey), "%s.weight", c->head_base);
    tw = SpNemFind(ckpt, wkey);
    if (tw == 0) return false;
    if (tw->dtype != SP_DTYPE_F8_E4M3)
        return SpNemEmitBf16Tensor(writers, tp, ckpt, tw, "head", 1u, c->vocab, c->hidden, 0u);
    c->has_fp8 = true;
    snprintf(skey, sizeof(skey), "%s.weight_scale", c->head_base);
    ts = SpNemFindOpt(ckpt, skey);
    {
        float sc = 1.0f;
        const uint32_t sr = c->vocab / tp;
        const size_t slice_elems = (size_t)sr * c->hidden;
        const uint8_t *raw = (tw->ndim == 2u && tw->shape[0] == c->vocab && tw->shape[1] == c->hidden)
            ? SpTensorTypedRaw(ckpt, tw, (uint64_t)c->vocab * c->hidden, true) : 0;
        uint16_t *bf = raw != 0 ? (uint16_t *)malloc((slice_elems ? slice_elems : 1u) * sizeof(uint16_t)) : 0;
        uint32_t sh[2] = { sr, c->hidden }, r;
        bool ok = raw != 0 && bf != 0 && (ts == 0 || SpLoadScalarF32(ckpt, ts, &sc));
        for (r = 0u; ok && r < tp; ++r)
        {
            const uint8_t *src = raw + (size_t)r * slice_elems;
            for (size_t k = 0u; k < slice_elems; ++k) bf[k] = SpF32ToBf16(SpFp8E4M3ToF32(src[k]) * sc);
            ok = SpWriterAppendEntry(&writers[r], "head", "bf16", sh, 2u, bf, slice_elems * sizeof(uint16_t), false, 0.0f);
        }
        free(bf);
        if (!ok) return false;
    }
    return SpNemEmitFp8Linear(writers, tp, ckpt, tw, c->head_base, "head_fp8", 1u, c->vocab, c->hidden, 0u);
}

static bool SpNemEmitMtp(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt, SpNemCfg *c)
{
    const uint32_t phys = (c->mtp_use_repeated != 0u && c->mtp_layers > 0u) ? c->mtp_sublayers : (c->mtp_layers * c->mtp_sublayers);
    uint32_t si;
    if (c->mtp_layers > 0u && c->mtp_sublayers == 0u) return false;
    for (si = 0u; si < phys; ++si)
    {
        char spfx[160], dpfx[32], sb[384], db[128];
        const uint32_t lj = si % c->mtp_sublayers;
        snprintf(spfx, sizeof(spfx), "%s%u.", c->mtp_pfx, si);
        snprintf(dpfx, sizeof(dpfx), "mtp.%u.", si);
        if (lj == 0u)
        {
            snprintf(sb, sizeof(sb), "%senorm.weight", spfx); snprintf(db, sizeof(db), "%senorm", dpfx);
            if (!SpNemEmitConverted1D(writers, tp, ckpt, sb, db, c->hidden, false, false)) return false;
            snprintf(sb, sizeof(sb), "%shnorm.weight", spfx); snprintf(db, sizeof(db), "%shnorm", dpfx);
            if (!SpNemEmitConverted1D(writers, tp, ckpt, sb, db, c->hidden, false, false)) return false;
            snprintf(sb, sizeof(sb), "%seh_proj", spfx); snprintf(db, sizeof(db), "%seh_proj", dpfx);
            if (!SpNemEmitLinearAuto(writers, tp, ckpt, c, sb, db, 0u, c->hidden, 2u * c->hidden, 0u)) return false;
        }
        if (lj + 1u == c->mtp_sublayers)
        {
            snprintf(sb, sizeof(sb), "%sfinal_layernorm.weight", spfx); snprintf(db, sizeof(db), "%sfinal_norm", dpfx);
            if (SpNemFindOpt(ckpt, sb) != 0 && !SpNemEmitConverted1D(writers, tp, ckpt, sb, db, c->hidden, false, false)) return false;
        }
        if (!SpNemEmitBlock(writers, tp, ckpt, c, spfx, dpfx, c->mtp_block_type[lj])) return false;
    }
    return true;
}

static bool SpNemFinalizeRank(SpRankWriter *w, const SpNemCfg *c, uint32_t tp, uint32_t rank)
{
    char *cfg = 0;
    size_t len = 0u, cap = 0u;
    char buf[1024];
    uint32_t words = (c->layers + 15u) / 16u, wi, mtp_w = 0u, j;
    const char *codec_name = (c->has_nvfp4 && c->has_fp8) ? "fp8_nvfp4" : (c->has_nvfp4 ? "nvfp4" : (c->has_fp8 ? "fp8_e4m3" : "bf16"));
    snprintf(buf, sizeof(buf),
        "\"family\":\"nemotron_h\",\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
        "\"mamba_num_heads\":%u,\"mamba_head_dim\":%u,\"ssm_state_size\":%u,\"n_groups\":%u,\"conv_kernel\":%u,"
        "\"num_attention_heads\":%u,\"num_key_value_heads\":%u,\"head_dim\":%u,\"use_rope\":%u,\"rotary_dim\":%u,"
        "\"intermediate_size\":%u,\"moe_latent_size\":%u,\"moe_intermediate_size\":%u,\"moe_shared_expert_intermediate_size\":%u,"
        "\"n_routed_experts\":%u,\"num_experts_per_tok\":%u,\"n_group\":%u,\"topk_group\":%u,\"norm_topk_prob\":%u,"
        "\"mtp_layers\":%u,\"mtp_sublayers\":%u,\"mtp_use_repeated_layer\":%u,"
        "\"eps_bits\":%u,\"rope_theta_bits\":%u,\"routed_scaling_bits\":%u,\"dt_min_bits\":%u,\"dt_max_bits\":%u,"
        "\"hybrid_override_pattern\":\"%s\",\"mtp_hybrid_override_pattern\":\"%s\"",
        tp, rank, c->hidden, c->layers, c->vocab,
        c->mamba_num_heads, c->mamba_head_dim, c->ssm_state_size, c->n_groups, c->conv_kernel,
        c->num_attn_heads, c->num_kv_heads, c->head_dim, c->use_rope, c->rotary_dim,
        c->dense_inter, c->moe_latent_size, c->moe_inter, c->share_inter,
        c->n_routed_experts, c->top_k, c->n_group, c->topk_group, c->norm_topk_prob,
        c->mtp_layers, c->mtp_sublayers, c->mtp_use_repeated,
        SpReadU32Bits(c->eps), SpReadU32Bits(c->rope_theta), SpReadU32Bits(c->routed_scaling),
        SpReadU32Bits(c->dt_min), SpReadU32Bits(c->dt_max), c->pattern, c->mtp_pattern);
    if (!SpAppendStr(&cfg, &len, &cap, buf)) { free(cfg); return false; }
    for (wi = 0u; wi < words; ++wi)
    {
        uint32_t wv = 0u, b;
        for (b = 0u; b < 16u && wi * 16u + b < c->layers; ++b)
            wv |= ((uint32_t)(c->block_type[wi * 16u + b] & 3u)) << (b * 2u);
        snprintf(buf, sizeof(buf), ",\"layer_types_%u\":%u", wi, wv);
        if (!SpAppendStr(&cfg, &len, &cap, buf)) { free(cfg); return false; }
    }
    for (j = 0u; j < c->mtp_sublayers; ++j) mtp_w |= ((uint32_t)(c->mtp_block_type[j] & 3u)) << (j * 2u);
    snprintf(buf, sizeof(buf), ",\"mtp_types_0\":%u", mtp_w);
    if (!SpAppendStr(&cfg, &len, &cap, buf)) { free(cfg); return false; }
    {
        bool ok = SpWriterFinalizeJson(w, cfg, codec_name);
        free(cfg);
        return ok;
    }
}

static int32_t SpPackNemotronRunQ(const char *source_dir, const char *out_dir, const char *pack_name, uint32_t tp, int32_t only_rank, uint32_t req_codec)
{
    SpNemCfg cfg;
    SpCheckpoint ckpt;
    SpRankWriter *writers = 0;
    const SpTensorMeta *te;
    uint32_t r, l;
    bool ok = true;
    if (!SpNemLoadConfig(source_dir, &cfg)) return 1;
    cfg.req_codec = req_codec;
    if (tp == 0u || (cfg.vocab % tp) != 0u) return 1;
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    if (!SpNemDiscoverPrefixes(&ckpt, &cfg) || (cfg.mtp_layers > 0u && cfg.mtp_sublayers == 0u) || !SpMakeDirs(out_dir))
    {
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    writers = (SpRankWriter *)calloc(tp, sizeof(*writers));
    if (writers == 0) { SpCheckpointDestroy(&ckpt); return 1; }
    for (r = 0u; r < tp; ++r)
    {
        writers[r].rank = r;
        if (only_rank >= 0 && r != (uint32_t)only_rank) { writers[r].skip = true; continue; }
        snprintf(writers[r].final_path, sizeof(writers[r].final_path), "%s/%s.tp%u.rank%02u.pack", out_dir, pack_name, tp, r);
        snprintf(writers[r].payload_path, sizeof(writers[r].payload_path), "%s/%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, tp, r);
        if ((writers[r].payload_fp = fopen(writers[r].payload_path, "wb")) == 0) { ok = false; break; }
    }
    te = SpNemFind(&ckpt, cfg.embed_name);
    if (ok) ok = (te != 0) && SpNemEmitBf16Tensor(writers, tp, &ckpt, te, "embed", 1u, cfg.vocab, cfg.hidden, 0u);
    if (ok) ok = SpNemEmitHead(writers, tp, &ckpt, &cfg);
    if (ok) ok = SpNemEmitConverted1D(writers, tp, &ckpt, cfg.norm_f_name, "head_norm", cfg.hidden, false, false);
    for (l = 0u; ok && l < cfg.layers; ++l)
    {
        char spfx[160], dpfx[32];
        snprintf(spfx, sizeof(spfx), "%slayers.%u.", cfg.b_pfx, l);
        snprintf(dpfx, sizeof(dpfx), "layers.%u.", l);
        ok = SpNemEmitBlock(writers, tp, &ckpt, &cfg, spfx, dpfx, cfg.block_type[l]);
    }
    if (ok && cfg.mtp_layers > 0u) ok = SpNemEmitMtp(writers, tp, &ckpt, &cfg);
    for (r = 0u; r < tp; ++r)
    {
        if (writers[r].skip) continue;
        if (ok)
        {
            ok = SpNemFinalizeRank(&writers[r], &cfg, tp, r);
            if (ok) printf("WROTE %s tensors=%zu\n", writers[r].final_path, writers[r].entry_count);
        }
        if (!ok) SpWriterCleanupPayload(&writers[r]);
        free(writers[r].entries);
    }
    free(writers);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static int32_t SpCmdPackNemotron(int32_t argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "nemotron_h";
    uint32_t tp = 1u, req_codec = 0u;
    int32_t only_rank = -1;
    int32_t i;
    bool aok = true;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &only_rank);
        else if (strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) aok = aok && SpParseDtypeFlag(argv[++i], &req_codec, true);
        else { fprintf(stderr, "sparkpipe_pack pack-nemotron: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || !SpIsSafeName(pack_name) ||
        (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || only_rank >= (int32_t)tp)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-nemotron --source <dir> --out <dir> --tp <1|2|4|8|16> [--rank R] [--name <prefix>] [--dtype auto|bf16|fp8|nvfp4]\n");
        return 2;
    }
    return SpPackNemotronRunQ(source_dir, out_dir, pack_name, tp, only_rank, req_codec);
}

static int32_t SpPackNemotronRun(const char *source_dir, const char *out_dir, const char *pack_name, uint32_t tp, int32_t only_rank)
{ return SpPackNemotronRunQ(source_dir, out_dir, pack_name, tp, only_rank, 0u); }
