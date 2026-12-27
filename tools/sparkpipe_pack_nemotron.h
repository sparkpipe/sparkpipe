#ifndef SPARKPIPE_PACK_NEMOTRON_H
#define SPARKPIPE_PACK_NEMOTRON_H
#ifdef SP_PACK_HDR_SIZE

typedef struct SpNemCfg {
    uint32_t hidden, layers, vocab;
    uint32_t mamba_num_heads, mamba_head_dim, ssm_state_size, n_groups, conv_kernel;
    uint32_t num_attn_heads, num_kv_heads, head_dim, use_rope, rotary_dim;
    uint32_t dense_inter, moe_latent_size, moe_inter, share_inter;
    uint32_t n_routed_experts, top_k, n_group, topk_group, norm_topk_prob;
    uint32_t mtp_layers, mtp_sublayers, mtp_use_repeated;
    float eps, rope_theta, routed_scaling, dt_min, dt_max;
    uint8_t block_type[256], mtp_block_type[16];
    char pattern[257], mtp_pattern[17], b_pfx[96];
    char embed_name[SP_NAME_CAP], norm_f_name[SP_NAME_CAP], head_base[128], mtp_pfx[96];
    uint32_t req_codec;
    bool head_is_embed, has_fp8, has_nvfp4;
} SpNemCfg;

typedef struct NemU32Field {
    const char *k;
    uint32_t *p;
} NemU32Field;

typedef struct NemF32Field {
    const char *k;
    float *p;
} NemF32Field;

typedef struct NemScratch {
    uint8_t *base;
    size_t cap, off;
} NemScratch;

typedef struct NemShape {
    uint32_t mode, rows, cols, kv;
} NemShape;

typedef struct NemLinEnv {
    SpRankWriter *writers;
    const SpCheckpoint *ckpt;
    NemScratch *scr;
    uint32_t tp, codec;
} NemLinEnv;

typedef struct NemMoeSpec {
    const char *src_pfx, *dst_pfx, *proj_tag, *out_tag;
    uint32_t out_dim, in_dim;
} NemMoeSpec;

typedef struct NemPackCtx {
    SpNemCfg cfg;
    SpCheckpoint ckpt;
    SpRankWriter *writers;
    NemScratch scr;
    uint32_t tp;
    int32_t only_rank;
    bool ckpt_loaded;
} NemPackCtx;

#define SpNemFindOpt SpFindTensor
#define SpNemFind SpNeedTensor

static void *NemSliceBuf(NemScratch *scr, size_t count, size_t width)
{
    if (scr == 0 || scr->base == 0 || (width != 0u && count > (SIZE_MAX - 64u) / width))
        return 0;
    size_t raw = count * width, bytes = raw == 0u ? 1u : raw;
    size_t step = (bytes + 63u) & ~(size_t)63u;
    if (step > scr->cap - scr->off)
        return 0;
    uint8_t *out = scr->base + scr->off;
    scr->off += step;
    return out;
}

static void NemToBf16(const uint8_t *raw, SpSrcDtype dt,
    size_t src_e, size_t count, uint16_t *dst)
{
    if (dt == SP_DTYPE_BF16) {
        memcpy(dst, raw + src_e * sizeof(uint16_t), count * sizeof(uint16_t));
        return;
    }
    for (size_t k = 0u; k < count; ++k)
        dst[k] = SpF32ToBf16(SpLoadElementF32(raw, dt, src_e + k));
}

static void NemMarkCodec(SpNemCfg *c, uint32_t qc)
{
    if (qc == SPARK_WEIGHT_CODEC_FP8_E4M3)
        c->has_fp8 = true;
    else if (qc == SPARK_WEIGHT_CODEC_NVFP4_E2M1)
        c->has_nvfp4 = true;
}

static const SpTensorMeta *NemFindWeight(const SpCheckpoint *ckpt, const char *base)
{
    char nw[544];
    snprintf(nw, sizeof(nw), "%s.weight", base);
    const SpTensorMeta *tw = SpNemFindOpt(ckpt, nw);
    if (tw != 0)
        return tw;
    snprintf(nw, sizeof(nw), "%s.weight_packed", base);
    return SpNemFind(ckpt, nw);
}

static bool NemLoadScaleOpt(const SpCheckpoint *ckpt, const char *base, float *sc)
{
    char skey[544];
    *sc = 1.0f;
    snprintf(skey, sizeof(skey), "%s.weight_scale", base);
    const SpTensorMeta *ts = SpNemFindOpt(ckpt, skey);
    return ts == 0 || SpLoadScalarF32(ckpt, ts, sc);
}

static uint32_t NemJsonBool(const SparkJsonDocument *doc, int32_t obj,
    const char *key, uint32_t def_v)
{
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    bool val = false;
    if (tok >= 0 && SparkJsonGetBoolean(doc, tok, &val) == SPARK_STATUS_OK)
        return val ? 1u : 0u;
    return def_v;
}

static uint8_t NemBlockFromStr(const SparkJsonDocument *doc, int32_t tok)
{
    if (SparkJsonStringEquals(doc, tok, "mamba") || SparkJsonStringEquals(doc, tok, "linear_attention"))
        return 0u;
    if (SparkJsonStringEquals(doc, tok, "attention") || SparkJsonStringEquals(doc, tok, "full_attention"))
        return 1u;
    return SparkJsonStringEquals(doc, tok, "mlp") ? 2u : 3u;
}

static int32_t NemPickCfgObj(const SparkJsonDocument *doc, int32_t root)
{
    int32_t sub = SparkJsonFindObjectMember(doc, root, "llm_config");
    if (sub >= 0 && SparkJsonTokenIsType(doc, sub, SPARK_JSON_TOKEN_OBJECT))
        return sub;
    sub = SparkJsonFindObjectMember(doc, root, "text_config");
    return (sub >= 0 && SparkJsonTokenIsType(doc, sub, SPARK_JSON_TOKEN_OBJECT)) ? sub : root;
}

static bool NemArchMatches(const SparkJsonDocument *doc, int32_t root)
{
    int32_t arch = SparkJsonFindObjectMember(doc, root, "architectures");
    if (arch < 0 || !SparkJsonTokenIsType(doc, arch, SPARK_JSON_TOKEN_ARRAY) ||
        SparkJsonGetArrayElementCount(doc, arch) == 0u)
        return false;
    char buf[256];
    uint32_t len = 0u;
    int32_t e0 = SparkJsonGetArrayElement(doc, arch, 0u);
    if (SparkJsonDecodeToBuffer(doc, e0, buf, sizeof(buf), &len) != SPARK_STATUS_OK)
        return false;
    return strstr(buf, "Nemotron") != 0;
}

static bool SpNemIsNemotronConfig(const char *source_dir)
{
    SparkJsonDocument doc;
    int32_t root = -1;
    bool match = false;
    if (!sp_pack_load_cfg_json(source_dir, &doc, &root, 0))
        return false;
    if (root >= 0 && SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT)) {
        int32_t obj = NemPickCfgObj(&doc, root);
        int32_t mt = SparkJsonFindObjectMember(&doc, obj, "model_type");
        if (mt >= 0)
            match = SparkJsonStringEquals(&doc, mt, "nemotron_h") || SparkJsonStringEquals(&doc, mt, "nemotron");
        if (!match && SparkJsonFindObjectMember(&doc, obj, "hybrid_override_pattern") >= 0)
            match = true;
        if (!match && SparkJsonFindObjectMember(&doc, obj, "layers_block_type") >= 0)
            match = SparkJsonFindObjectMember(&doc, obj, "mamba_num_heads") >= 0;
        if (!match)
            match = NemArchMatches(&doc, root);
    }
    SparkJsonDocumentDestroy(&doc);
    return match;
}

static uint8_t NemBlockFromChar(char ch)
{
    if (ch == 'M')
        return 0u;
    return ch == '*' ? 1u : (ch == '-' ? 2u : 3u);
}

static bool NemDecodePatField(const SparkJsonDocument *doc, int32_t arr_tok,
    int32_t str_tok, uint8_t *dst_bt, uint32_t *io_len)
{
    uint32_t cap = *io_len;
    if (arr_tok >= 0) {
        if (!SparkJsonTokenIsType(doc, arr_tok, SPARK_JSON_TOKEN_ARRAY))
            return false;
        uint32_t n = SparkJsonGetArrayElementCount(doc, arr_tok);
        if (n > cap)
            return false;
        for (uint32_t i = 0u; i < n; ++i)
            dst_bt[i] = NemBlockFromStr(doc, SparkJsonGetArrayElement(doc, arr_tok, i));
        *io_len = n;
        return true;
    }
    char pat[260];
    uint32_t n = 0u;
    if (!SparkJsonTokenIsType(doc, str_tok, SPARK_JSON_TOKEN_STRING) ||
        SparkJsonDecodeToBuffer(doc, str_tok, pat, sizeof(pat), &n) != SPARK_STATUS_OK || n > cap)
        return false;
    for (uint32_t i = 0u; i < n; ++i)
        dst_bt[i] = NemBlockFromChar(pat[i]);
    *io_len = n;
    return true;
}

static void NemRenderPatStr(const uint8_t *bt, uint32_t n, char *out)
{
    static const char kMap[4] = { 'M', '*', '-', 'E' };
    for (uint32_t i = 0u; i < n; ++i)
        out[i] = kMap[bt[i] & 3u];
    out[n] = '\0';
}

static bool NemParsePatterns(const SparkJsonDocument *doc, int32_t obj, SpNemCfg *c)
{
    if (c->layers > 256u)
        return false;
    int32_t lbt = SparkJsonFindObjectMember(doc, obj, "layers_block_type");
    int32_t hop = SparkJsonFindObjectMember(doc, obj, "hybrid_override_pattern");
    if (lbt >= 0 || hop >= 0) {
        uint32_t n = 256u;
        if (!NemDecodePatField(doc, lbt, hop, c->block_type, &n) || n == 0u)
            return false;
        if (c->layers > 0u && n != c->layers)
            return false;
        c->layers = n;
    } else {
        if (c->layers == 0u)
            return false;
        for (uint32_t i = 0u; i < c->layers; ++i)
            c->block_type[i] = (uint8_t)((i & 1u) != 0u ? 2u : 1u);
    }
    NemRenderPatStr(c->block_type, c->layers, c->pattern);
    return true;
}

static bool NemParseMtp(const SparkJsonDocument *doc, int32_t obj, SpNemCfg *c)
{
    int32_t mlbt = SparkJsonFindObjectMember(doc, obj, "mtp_layers_block_type");
    int32_t mhop = SparkJsonFindObjectMember(doc, obj, "mtp_hybrid_override_pattern");
    if (mlbt >= 0 || mhop >= 0) {
        uint32_t mn = 16u;
        if (!NemDecodePatField(doc, mlbt, mhop, c->mtp_block_type, &mn))
            return false;
        c->mtp_sublayers = mn;
    }
    NemRenderPatStr(c->mtp_block_type, c->mtp_sublayers, c->mtp_pattern);
    return true;
}

static bool NemReadU32Json(const SparkJsonDocument *doc, int32_t obj, SpNemCfg *c)
{
    c->head_dim = UINT32_MAX;
    const NemU32Field tbl[] = {
        { "hidden_size", &c->hidden }, { "num_hidden_layers", &c->layers },
        { "vocab_size", &c->vocab }, { "mamba_num_heads", &c->mamba_num_heads },
        { "mamba_head_dim", &c->mamba_head_dim }, { "ssm_state_size", &c->ssm_state_size },
        { "n_groups", &c->n_groups }, { "conv_kernel", &c->conv_kernel },
        { "num_attention_heads", &c->num_attn_heads }, { "num_key_value_heads", &c->num_kv_heads },
        { "head_dim", &c->head_dim }, { "intermediate_size", &c->dense_inter },
        { "moe_latent_size", &c->moe_latent_size }, { "moe_intermediate_size", &c->moe_inter },
        { "moe_shared_expert_intermediate_size", &c->share_inter },
        { "n_routed_experts", &c->n_routed_experts }, { "num_experts_per_tok", &c->top_k },
        { "n_group", &c->n_group }, { "topk_group", &c->topk_group },
        { "mtp_num_hidden_layers", &c->mtp_layers }, { "num_nextn_predict_layers", &c->mtp_layers }
    };
    bool jok = true;
    for (size_t i = 0u; i < 21u; ++i)
        jok = SpR1JsonU32(doc, obj, tbl[i].k, tbl[i].p) && jok;
    if (c->head_dim == UINT32_MAX)
        c->head_dim = c->num_attn_heads > 0u ? c->hidden / c->num_attn_heads : 128u;
    c->norm_topk_prob = NemJsonBool(doc, obj, "norm_topk_prob", 1u);
    c->mtp_use_repeated = NemJsonBool(doc, obj, "mtp_use_repeated_layer", 0u);
    return jok;
}

static bool NemReadF32Json(const SparkJsonDocument *doc, int32_t obj, SpNemCfg *c)
{
    const NemF32Field f32_tbl[] = {
        { "routed_scaling_factor", &c->routed_scaling }, { "rms_norm_eps", &c->eps },
        { "layer_norm_epsilon", &c->eps }, { "rope_theta", &c->rope_theta }
    };
    bool jok = true;
    for (size_t i = 0u; i < 4u; ++i)
        jok = SpR1JsonF32(doc, obj, f32_tbl[i].k, f32_tbl[i].p) && jok;
    int32_t mt = SparkJsonFindObjectMember(doc, obj, "model_type");
    uint32_t def_rope = (mt >= 0 && SparkJsonStringEquals(doc, mt, "nemotron")) ? 1u : 0u;
    c->use_rope = NemJsonBool(doc, obj, "use_rope", def_rope);
    float prf = 1.0f;
    jok = SpR1JsonF32(doc, obj, "partial_rotary_factor", &prf) && jok;
    c->rotary_dim = (c->use_rope != 0u && prf > 0.0f && prf <= 1.0f)
        ? (uint32_t)((float)c->head_dim * prf + 0.5f) : 0u;
    int32_t tsl = SparkJsonFindObjectMember(doc, obj, "time_step_limit");
    if (tsl >= 0 && SparkJsonTokenIsType(doc, tsl, SPARK_JSON_TOKEN_ARRAY) &&
        SparkJsonGetArrayElementCount(doc, tsl) >= 2u) {
        int32_t e0 = SparkJsonGetArrayElement(doc, tsl, 0u);
        int32_t e1 = SparkJsonGetArrayElement(doc, tsl, 1u);
        jok = (SparkJsonGetFloat(doc, e0, &c->dt_min) == SPARK_STATUS_OK && isfinite(c->dt_min)) && jok;
        if (SparkJsonGetFloat(doc, e1, &c->dt_max) != SPARK_STATUS_OK || !isfinite(c->dt_max))
            c->dt_max = 1.0e30f;
    }
    return jok;
}

static bool NemCheckBaseDims(const SpNemCfg *c)
{
    if (c->hidden == 0u || c->layers == 0u || c->layers > 256u || c->vocab == 0u)
        return false;
    if (c->mamba_num_heads == 0u || c->mamba_head_dim == 0u || c->ssm_state_size == 0u)
        return false;
    if (c->n_groups == 0u || c->conv_kernel == 0u || ((c->mamba_num_heads * c->mamba_head_dim) % c->n_groups) != 0u)
        return false;
    if (c->num_attn_heads == 0u || c->num_kv_heads == 0u || c->head_dim == 0u || !(c->eps > 0.0f))
        return false;
    if (c->use_rope == 0u)
        return true;
    return c->rotary_dim >= 2u && (c->rotary_dim % 2u) == 0u &&
        c->rotary_dim <= c->head_dim && c->rope_theta > 0.0f;
}

static bool NemValidateCfg(const SpNemCfg *c)
{
    if (!NemCheckBaseDims(c))
        return false;
    bool has_mlp = false, has_moe = false;
    for (uint32_t l = 0u; l < c->layers; ++l) {
        has_mlp = has_mlp || c->block_type[l] == 2u;
        has_moe = has_moe || c->block_type[l] == 3u;
    }
    uint32_t mn = c->mtp_layers > 0u && c->mtp_sublayers <= 16u ? c->mtp_sublayers : 0u;
    for (uint32_t l = 0u; l < mn; ++l) {
        has_mlp = has_mlp || c->mtp_block_type[l] == 2u;
        has_moe = has_moe || c->mtp_block_type[l] == 3u;
    }
    if (has_mlp && c->dense_inter == 0u)
        return false;
    if (!has_moe)
        return true;
    return c->n_routed_experts != 0u && c->moe_inter != 0u &&
        c->top_k != 0u && c->top_k <= c->n_routed_experts;
}

static bool SpNemLoadConfig(const char *source_dir, SpNemCfg *c)
{
    SparkJsonDocument doc;
    int32_t root = -1;
    *c = (SpNemCfg){
        .mamba_num_heads = 128u, .mamba_head_dim = 64u, .ssm_state_size = 128u,
        .n_groups = 8u, .conv_kernel = 4u, .num_attn_heads = 32u, .num_kv_heads = 2u,
        .n_group = 1u, .topk_group = 1u, .norm_topk_prob = 1u,
        .routed_scaling = 1.0f, .eps = 1.0e-5f, .rope_theta = 500000.0f, .dt_max = 1.0e30f
    };
    if (!sp_pack_load_cfg_json(source_dir, &doc, &root, 0))
        return false;
    if (root < 0 || !SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT)) {
        SparkJsonDocumentDestroy(&doc);
        return false;
    }
    int32_t obj = NemPickCfgObj(&doc, root);
    bool jok = NemReadU32Json(&doc, obj, c);
    jok = NemReadF32Json(&doc, obj, c) && jok;
    jok = jok && NemParsePatterns(&doc, obj, c) && NemParseMtp(&doc, obj, c);
    SparkJsonDocumentDestroy(&doc);
    return jok && NemValidateCfg(c);
}

static bool NemFindEmbedPfx(const SpCheckpoint *ckpt, SpNemCfg *c)
{
    static const char *const kBpfx[] = {
        "language_model.backbone.", "backbone.", "stt_model.llm.backbone.",
        "stt_model.llm.model.", "stt_model.llm.", "language_model.model.", "model.", ""
    };
    static const char *const kEnames[] = { "embeddings.weight", "embed_tokens.weight", "embedding.weight" };
    char probe[SP_NAME_CAP];
    for (size_t i = 0u; i < 8u; ++i) {
        for (size_t j = 0u; j < 3u; ++j) {
            snprintf(probe, sizeof(probe), "%s%s", kBpfx[i], kEnames[j]);
            if (SpNemFindOpt(ckpt, probe) != 0) {
                snprintf(c->b_pfx, sizeof(c->b_pfx), "%s", kBpfx[i]);
                snprintf(c->embed_name, sizeof(c->embed_name), "%s", probe);
                return true;
            }
        }
    }
    return false;
}

static bool NemDiscoverPrefixes(const SpCheckpoint *ckpt, SpNemCfg *c)
{
    static const char *const kNnames[] = { "norm_f.weight", "norm.weight", "final_layernorm.weight" };
    static const char *const kHbases[] = { "language_model.lm_head", "stt_model.llm.lm_head", "lm_head" };
    static const char *const kMpfx[] = { "language_model.mtp.layers.", "mtp.layers.", "stt_model.llm.mtp.layers." };
    if (!NemFindEmbedPfx(ckpt, c))
        return false;
    char probe[SP_NAME_CAP];
    for (size_t i = 0u; i < 3u; ++i) {
        snprintf(probe, sizeof(probe), "%s%s", c->b_pfx, kNnames[i]);
        if (c->norm_f_name[0] == '\0' && SpNemFindOpt(ckpt, probe) != 0)
            snprintf(c->norm_f_name, sizeof(c->norm_f_name), "%s", probe);
        snprintf(probe, sizeof(probe), "%s.weight", kHbases[i]);
        if (c->head_base[0] == '\0' && SpNemFindOpt(ckpt, probe) != 0)
            snprintf(c->head_base, sizeof(c->head_base), "%s", kHbases[i]);
        snprintf(probe, sizeof(probe), "%s0.norm.weight", kMpfx[i]);
        if (c->mtp_pfx[0] == '\0' && SpNemFindOpt(ckpt, probe) != 0)
            snprintf(c->mtp_pfx, sizeof(c->mtp_pfx), "%s", kMpfx[i]);
    }
    c->head_is_embed = (c->head_base[0] == '\0');
    if (c->mtp_pfx[0] == '\0') {
        c->mtp_layers = 0u;
        c->mtp_sublayers = 0u;
    }
    return c->norm_f_name[0] != '\0';
}

static size_t NemScratchCap(const SpNemCfg *c, uint32_t tp)
{
    size_t H = c->hidden, d_in = (size_t)c->mamba_num_heads * c->mamba_head_dim;
    size_t m_rows = 2u * d_in + 2u * (size_t)c->n_groups * c->ssm_state_size + c->mamba_num_heads;
    size_t rows = c->vocab / tp + 2u * H + (size_t)c->num_attn_heads * c->head_dim + c->moe_latent_size;
    size_t alts[5] = { d_in, m_rows, c->dense_inter, c->share_inter, c->n_routed_experts };
    for (size_t i = 0u; i < 5u; ++i) {
        if (alts[i] > rows)
            rows = alts[i];
    }
    size_t cap = rows * (H + c->conv_kernel + 16u) * 3u;
    size_t le = c->n_routed_experts >= tp ? (c->n_routed_experts / tp) : c->n_routed_experts;
    size_t ed = c->moe_latent_size != 0u ? c->moe_latent_size : H;
    size_t moe = le * (size_t)c->moe_inter * ed * 2u + le * 64u;
    return (moe > cap ? moe : cap) + 16384u;
}

static void NemVecData(const uint8_t *raw, SpSrcDtype dt,
    uint32_t off, uint32_t ln_f32, void *buf)
{
    uint32_t ln = ln_f32 >> 1u;
    if ((ln_f32 & 1u) == 0u) {
        NemToBf16(raw, dt, off, ln, buf);
        return;
    }
    float *fb = buf;
    for (uint32_t k = 0u; k < ln; ++k)
        fb[k] = SpLoadElementF32(raw, dt, off + k);
}

static bool NemEmitVec(NemPackCtx *ctx, const char *src_name,
    const char *dst_name, uint32_t count, uint32_t flags)
{
    const SpTensorMeta *tm = 0;
    bool shard = (flags & 1u) != 0u, to_f32 = (flags & 2u) != 0u;
    if (ctx->tp == 0u || (shard && (count % ctx->tp) != 0u))
        return false;
    uint32_t ln = shard ? (count / ctx->tp) : count;
    uint32_t eb = to_f32 ? (uint32_t)sizeof(float) : (uint32_t)sizeof(uint16_t);
    const uint8_t *raw = SpNeedFloatRaw(&ctx->ckpt, src_name, count, &tm);
    ctx->scr.off = 0u;
    uint8_t *buf = NemSliceBuf(&ctx->scr, ln, eb);
    if (raw == 0 || buf == 0)
        return false;
    uint32_t shape[1] = { ln };
    for (uint32_t r = 0u; r < ctx->tp; ++r) {
        NemVecData(raw, tm->dtype, shard ? r * ln : 0u, (ln << 1u) | (uint32_t)to_f32, buf);
        if (!SpWriterAppendEntry(&ctx->writers[r], dst_name, to_f32 ? "f32" : "bf16",
                shape, 1u, buf, (size_t)ln * eb, false, 0.0f))
            return false;
    }
    return true;
}

static bool NemResolveSlice(const NemShape *sh, uint32_t tp, uint32_t *out_lr, uint32_t *out_lc)
{
    if (tp == 0u)
        return false;
    *out_lr = sh->rows;
    *out_lc = sh->cols;
    if (sh->mode == 0u)
        return true;
    if (sh->mode == 1u) {
        *out_lr = sh->rows / tp;
        return (sh->rows % tp) == 0u;
    }
    if (sh->mode == 2u) {
        *out_lc = sh->cols / tp;
        return (sh->cols % tp) == 0u;
    }
    if (sh->kv == 0u || (sh->rows % sh->kv) != 0u || ((sh->kv % tp) != 0u && (tp % sh->kv) != 0u))
        return false;
    *out_lr = (tp <= sh->kv ? (sh->kv / tp) : 1u) * (sh->rows / sh->kv);
    return true;
}

static size_t NemRowOffset(const NemShape *sh, uint32_t tp, uint32_t r, uint32_t lr)
{
    if (sh->mode == 0u)
        return 0u;
    if (sh->mode == 1u)
        return (size_t)r * lr * sh->cols;
    uint32_t h0 = tp <= sh->kv ? r * (sh->kv / tp) : r / (tp / sh->kv);
    return (size_t)h0 * (sh->rows / sh->kv) * sh->cols;
}

static void NemBf16Rank(const uint8_t *raw, SpSrcDtype dt,
    const NemShape *sh, const uint32_t r_dims[4], uint16_t *tmp)
{
    uint32_t tp = r_dims[0], r = r_dims[1], lr = r_dims[2], lc = r_dims[3];
    if (sh->mode != 2u) {
        NemToBf16(raw, dt, NemRowOffset(sh, tp, r, lr), (size_t)lr * lc, tmp);
        return;
    }
    for (uint32_t row = 0u; row < lr; ++row)
        NemToBf16(raw, dt, (size_t)row * sh->cols + (size_t)r * lc, lc, tmp + (size_t)row * lc);
}

static bool NemEmitBf16(const NemLinEnv *env, const SpTensorMeta *tm,
    const char *dst_name, const NemShape *sh)
{
    bool ok_m = tm != 0 && tm->ndim == 2u && tm->shape[0] == sh->rows && tm->shape[1] == sh->cols;
    const uint8_t *raw = ok_m ? SpTensorTypedRaw(env->ckpt, tm, (uint64_t)sh->rows * sh->cols, false) : 0;
    uint32_t lr = 0u, lc = 0u;
    if (raw == 0 || !NemResolveSlice(sh, env->tp, &lr, &lc))
        return false;
    bool zcopy = sh->mode != 2u && tm->dtype == SP_DTYPE_BF16 && (((uintptr_t)raw & 1u) == 0u);
    size_t n_el = (size_t)lr * lc;
    uint16_t sbuf[4096], *tmp = n_el <= 4096u ? sbuf : 0;
    if (!zcopy && env->scr != 0) {
        env->scr->off = 0u;
        tmp = NemSliceBuf(env->scr, n_el, sizeof(uint16_t));
    }
    if (!zcopy && tmp == 0)
        return false;
    for (uint32_t r = 0u; r < env->tp; ++r) {
        const uint16_t *src = (const uint16_t *)(const void *)raw + NemRowOffset(sh, env->tp, r, lr);
        if (!zcopy) {
            uint32_t r_dims[4] = { env->tp, r, lr, lc };
            NemBf16Rank(raw, tm->dtype, sh, r_dims, tmp);
            src = tmp;
        }
        if (!SpEmitQuantBf16(&env->writers[r], dst_name, src, 1u, lr, lc, env->codec, true))
            return false;
    }
    return true;
}

#define SpNemEmitBf16Tensor(w, tp, ck, tm, dn, m, r, c, kv) \
    NemEmitBf16(&(const NemLinEnv){ (w), (ck), 0, (tp), SPARK_WEIGHT_CODEC_BF16 }, \
        (tm), (dn), &(const NemShape){ (m), (r), (c), (kv) })

static bool NemEmitFp8Scale(SpRankWriter *w, NemScratch *scr,
    const char *ds, const uint32_t dims[2], float sc)
{
    uint32_t sbk = (dims[1] + 127u) / 128u, sh[2] = { dims[0], sbk };
    size_t n = (size_t)dims[0] * sbk;
    float sbuf[1024], *sb = scr != 0 ? NemSliceBuf(scr, n, sizeof(float)) : (n <= 1024u ? sbuf : 0);
    if (sb == 0)
        return false;
    for (size_t k = 0u; k < n; ++k)
        sb[k] = sc;
    return SpWriterAppendEntry(w, ds, "f32", sh, 2u, sb, n * sizeof(float), false, 0.0f);
}

static bool NemEmitFp8Lin(const NemLinEnv *env, const SpTensorMeta *tw,
    const char *src_base, const char *dst_name, const NemShape *sh)
{
    uint32_t lr = 0u, lc = 0u, m = sh->mode;
    float sc = 1.0f;
    if (!NemResolveSlice(sh, env->tp, &lr, &lc) || !NemLoadScaleOpt(env->ckpt, src_base, &sc))
        return false;
    bool ok = false;
    if (m == 0u)
        ok = SpMm3EmitRep(env->writers, env->tp, env->ckpt, tw->name, dst_name, "fp8_e4m3", sh->rows, sh->cols, 1u);
    else if (m == 1u)
        ok = SpMm3EmitRow(env->writers, env->tp, env->ckpt, tw->name, dst_name, "fp8_e4m3", sh->rows, sh->cols, 1u);
    else if (m == 2u)
        ok = SpMm3EmitCol(env->writers, env->tp, env->ckpt, tw->name, dst_name, "fp8_e4m3", sh->rows, sh->cols, 1u);
    else
        ok = SpMm3EmitKv(env->writers, env->tp, env->ckpt, tw->name, dst_name, "fp8_e4m3",
            sh->kv, sh->rows / sh->kv, sh->cols, 1u);
    if (!ok)
        return false;
    char ds[192];
    snprintf(ds, sizeof(ds), "%s.scale", dst_name);
    uint32_t dims[2] = { lr, lc };
    for (uint32_t r = 0u; r < env->tp; ++r) {
        if (env->scr != 0)
            env->scr->off = 0u;
        if (!NemEmitFp8Scale(&env->writers[r], env->scr, ds, dims, sc))
            return false;
    }
    return true;
}

#include "sparkpipe_pack_nemotron_emit.h"

#endif
#endif
