#pragma once

#include "sparkpipe_pack_arena.h"

typedef struct HyCfg {
    uint32_t hidden;
    uint32_t layers;
    uint32_t vocab;
    uint32_t heads;
    uint32_t swa_heads;
    uint32_t dense_layers;
    uint32_t dense_inter;
    uint32_t moe_inter;
    uint32_t moe_hidden;
    uint32_t experts;
    uint32_t top_k;
    uint32_t q_lora;
    uint32_t kv_lora;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t v_dim;
    uint32_t idx_heads;
    uint32_t idx_dim;
    uint32_t idx_kpool;
    uint32_t hc_mult;
    uint32_t engram_seed;
    uint32_t engram_pad_id;
    uint32_t engram_heads_per_order;
    uint32_t engram_head_dim;
    uint32_t engram_layer_count;
    uint32_t engram_layers[4];
    uint64_t engram_primes[4][16];
    bool engram_fp8;
} HyCfg;

typedef struct HyPackCtx {
    SpRankWriter *writer;
    const SpCheckpoint *ckpt;
    const HyCfg *cfg;
    SpPackArena *ar;
    const char *pfx;
    const char *head_name;
    uint32_t tp;
    uint32_t rank;
    bool is_fp8;
} HyPackCtx;

typedef struct HyCliOpts {
    const char *source_dir;
    const char *out_dir;
    const char *pack_name;
    uint32_t tp;
    int32_t single_rank;
} HyCliOpts;

typedef struct HyEngramBounds {
    uint64_t tot_rows;
    uint64_t row_start;
    uint64_t loc_rows;
    int64_t primes[16];
    int64_t offsets[16];
} HyEngramBounds;

static uint32_t hy_hash_mix(uint32_t val, uint32_t *hc) {
    val ^= *hc;
    *hc *= 0x931e8875u;
    val *= *hc;
    val ^= val >> 16u;
    return val;
}

static uint32_t hy_word_mix(uint32_t x, uint32_t y) {
    uint32_t res = 0xca01f9ddu * x - 0x4973f715u * y;
    res ^= res >> 16u;
    return res;
}

static uint64_t hy_pcg_step(__uint128_t *st, __uint128_t inc) {
    const __uint128_t mult = (((__uint128_t)2549297995355413924ULL) << 64u) | 4865540595714422341ULL;
    uint64_t x;
    uint64_t rot;
    *st = (*st) * mult + inc;
    x = (uint64_t)((*st) >> 64u) ^ (uint64_t)(*st);
    rot = (uint64_t)((*st) >> 122u);
    return (x >> rot) | (x << ((64u - rot) & 63u));
}

static void hy_seed_pool(uint64_t seed, uint64_t out_u[4]) {
    uint32_t ent[2] = { (uint32_t)seed, (uint32_t)(seed >> 32u) };
    uint32_t n_ent = ent[1] != 0u ? 2u : 1u;
    uint32_t pool[4];
    uint32_t words[8];
    uint32_t hc = 0x43b0d7e5u;
    uint32_t i;
    uint32_t j;
    for (i = 0u; i < 4u; ++i) {
        pool[i] = hy_hash_mix(i < n_ent ? ent[i] : 0u, &hc);
    }
    for (i = 0u; i < 4u; ++i) {
        for (j = 0u; j < 4u; ++j) {
            if (i != j) {
                pool[j] = hy_word_mix(pool[j], hy_hash_mix(pool[i], &hc));
            }
        }
    }
    hc = 0x8b51f9ddu;
    for (i = 0u; i < 8u; ++i) {
        uint32_t d = pool[i & 3u] ^ hc;
        hc *= 0x58f38dedu;
        d *= hc;
        d ^= d >> 16u;
        words[i] = d;
    }
    for (i = 0u; i < 4u; ++i) {
        out_u[i] = (uint64_t)words[2u * i] | ((uint64_t)words[2u * i + 1u] << 32u);
    }
}

static uint64_t hy_draw_bounded(__uint128_t *st, __uint128_t inc, uint64_t bound) {
    __uint128_t prod;
    uint64_t lo;
    uint64_t thr;
    if (bound <= 1u) {
        return 0u;
    }
    prod = ((__uint128_t)hy_pcg_step(st, inc)) * bound;
    lo = (uint64_t)prod;
    if (lo < bound) {
        thr = (UINT64_MAX - (bound - 1u)) % bound;
        while (lo < thr) {
            prod = ((__uint128_t)hy_pcg_step(st, inc)) * bound;
            lo = (uint64_t)prod;
        }
    }
    return (uint64_t)(prod >> 64u);
}

static void hy_draw_mults(uint64_t seed, uint64_t comp_vocab, int64_t out[3]) {
    const __uint128_t mult = (((__uint128_t)2549297995355413924ULL) << 64u) | 4865540595714422341ULL;
    uint64_t u[4];
    uint64_t half_bound;
    __uint128_t init_st;
    __uint128_t init_seq;
    __uint128_t st = 0u;
    __uint128_t inc;
    uint32_t i;
    hy_seed_pool(seed, u);
    init_st = (((__uint128_t)u[0]) << 64u) | u[1];
    init_seq = (((__uint128_t)u[2]) << 64u) | u[3];
    inc = (init_seq << 1u) | 1u;
    st = st * mult + inc;
    st += init_st;
    st = st * mult + inc;
    half_bound = comp_vocab > 0u ? (uint64_t)INT64_MAX / comp_vocab / 2u : 1u;
    if (half_bound == 0u) {
        half_bound = 1u;
    }
    for (i = 0u; i < 3u; ++i) {
        out[i] = (int64_t)(hy_draw_bounded(&st, inc, half_bound) * 2u + 1u);
    }
}

static void hy_cfg_defaults(HyCfg *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->hidden = 3072u;
    cfg->layers = 42u;
    cfg->vocab = 120832u;
    cfg->heads = 32u;
    cfg->swa_heads = 64u;
    cfg->dense_layers = 1u;
    cfg->dense_inter = 13824u;
    cfg->moe_inter = 1536u;
    cfg->moe_hidden = 1536u;
    cfg->experts = 512u;
    cfg->top_k = 16u;
    cfg->q_lora = 1024u;
    cfg->kv_lora = 512u;
    cfg->qk_nope = 192u;
    cfg->qk_rope = 64u;
    cfg->v_dim = 256u;
    cfg->idx_heads = 16u;
    cfg->idx_dim = 128u;
    cfg->idx_kpool = 4u;
    cfg->hc_mult = 4u;
    cfg->engram_pad_id = 120002u;
    cfg->engram_heads_per_order = 8u;
    cfg->engram_fp8 = true;
}

static bool hy_cfg_dims_ok(const HyCfg *cfg) {
    if (cfg->hidden == 0u || cfg->layers == 0u || cfg->dense_layers > cfg->layers) {
        return false;
    }
    if (cfg->vocab == 0u || cfg->heads == 0u || cfg->swa_heads == 0u) {
        return false;
    }
    if (cfg->dense_inter == 0u || cfg->q_lora == 0u || cfg->kv_lora == 0u) {
        return false;
    }
    if (cfg->qk_nope == 0u || cfg->qk_rope == 0u || (cfg->qk_rope % 2u) != 0u) {
        return false;
    }
    if (cfg->v_dim == 0u || cfg->idx_heads == 0u || cfg->idx_dim == 0u) {
        return false;
    }
    if (cfg->idx_kpool == 0u || cfg->engram_head_dim == 0u) {
        return false;
    }
    if (cfg->dense_layers == cfg->layers) {
        return true;
    }
    if (cfg->moe_inter == 0u || cfg->moe_hidden == 0u || cfg->experts == 0u) {
        return false;
    }
    return cfg->top_k > 0u && cfg->top_k <= cfg->experts;
}

static bool hy_parse_order(const SparkJsonDocument *doc, int32_t ord_tok, uint32_t heads, uint64_t *dst) {
    uint32_t h;
    if (!SparkJsonTokenIsType(doc, ord_tok, SPARK_JSON_TOKEN_ARRAY)) {
        return false;
    }
    if (SparkJsonGetArrayElementCount(doc, ord_tok) != heads) {
        return false;
    }
    for (h = 0u; h < heads; ++h) {
        uint64_t prime = 0u;
        int32_t elem = SparkJsonGetArrayElement(doc, ord_tok, h);
        if (SparkJsonGetUInt64(doc, elem, &prime) != SPARK_STATUS_OK || prime == 0u) {
            return false;
        }
        dst[h] = prime;
    }
    return true;
}

static bool hy_parse_engram_layer(const SparkJsonDocument *doc, int32_t arr, int32_t map_tok, uint32_t idx, HyCfg *cfg)
{
    char key[32];
    uint64_t lid = 0u;
    int32_t elem = SparkJsonGetArrayElement(doc, arr, idx);
    int32_t lt;
    uint32_t prev;
    uint32_t ord;
    if (SparkJsonGetUInt64(doc, elem, &lid) != SPARK_STATUS_OK || lid == 0u || lid > cfg->layers) {
        return false;
    }
    cfg->engram_layers[idx] = (uint32_t)(lid - 1u);
    for (prev = 0u; prev < idx; ++prev) {
        if (cfg->engram_layers[prev] == cfg->engram_layers[idx]) {
            return false;
        }
    }
    snprintf(key, sizeof(key), "%" PRIu64, lid);
    lt = SparkJsonFindObjectMember(doc, map_tok, key);
    if (lt < 0 || !SparkJsonTokenIsType(doc, lt, SPARK_JSON_TOKEN_ARRAY)) {
        return false;
    }
    if (SparkJsonGetArrayElementCount(doc, lt) != 2u) {
        return false;
    }
    for (ord = 0u; ord < 2u; ++ord) {
        int32_t ot = SparkJsonGetArrayElement(doc, lt, ord);
        uint64_t *dst = &cfg->engram_primes[idx][ord * cfg->engram_heads_per_order];
        if (!hy_parse_order(doc, ot, cfg->engram_heads_per_order, dst)) {
            return false;
        }
    }
    return true;
}

static bool hy_parse_engram(const SparkJsonDocument *doc, int32_t tc, HyCfg *cfg) {
    int32_t tok = SparkJsonFindObjectMember(doc, tc, "engram_fp8_embedding");
    int32_t arr = SparkJsonFindObjectMember(doc, tc, "engram_layer_ids");
    int32_t map_tok = SparkJsonFindObjectMember(doc, tc, "engram_layer_head_vocab_sizes");
    size_t count;
    uint32_t i;
    if (tok >= 0 && SparkJsonGetBoolean(doc, tok, &cfg->engram_fp8) != SPARK_STATUS_OK) {
        return false;
    }
    if ((arr >= 0) != (map_tok >= 0)) {
        return false;
    }
    if (arr < 0) {
        return true;
    }
    count = SparkJsonGetArrayElementCount(doc, arr);
    if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY) || count > 4u) {
        return false;
    }
    cfg->engram_layer_count = (uint32_t)count;
    for (i = 0u; i < cfg->engram_layer_count; ++i) {
        if (!hy_parse_engram_layer(doc, arr, map_tok, i, cfg)) {
            return false;
        }
    }
    return true;
}

static bool hy_engram_cfg_ok(HyCfg *cfg, uint32_t embed_per_ngram) {
    if (cfg->hc_mult == 0u || cfg->hc_mult >= 16u || cfg->engram_heads_per_order == 0u) {
        return false;
    }
    if (2u * cfg->engram_heads_per_order > 16u || embed_per_ngram == 0u) {
        return false;
    }
    if ((embed_per_ngram % cfg->engram_heads_per_order) != 0u) {
        return false;
    }
    cfg->engram_head_dim = embed_per_ngram / cfg->engram_heads_per_order;
    return true;
}

static bool hy_parse_cfg(const char *source_dir, HyCfg *cfg) {
    SparkJsonDocument doc;
    int32_t root = -1;
    int32_t tc = -1;
    uint32_t embed_per_ngram = 768u;
    bool ok;
    const SpJsonU32Field fields[] = {
        {"hidden_size", &cfg->hidden}, {"num_hidden_layers", &cfg->layers},
        {"vocab_size", &cfg->vocab}, {"num_attention_heads", &cfg->heads},
        {"swa_num_attention_heads", &cfg->swa_heads}, {"first_k_dense_replace", &cfg->dense_layers},
        {"intermediate_size", &cfg->dense_inter}, {"moe_intermediate_size", &cfg->moe_inter},
        {"routed_expert_hidden_size", &cfg->moe_hidden}, {"n_routed_experts", &cfg->experts},
        {"num_experts_per_tok", &cfg->top_k}, {"q_lora_rank", &cfg->q_lora},
        {"kv_lora_rank", &cfg->kv_lora}, {"qk_nope_head_dim", &cfg->qk_nope},
        {"qk_rope_head_dim", &cfg->qk_rope}, {"v_head_dim", &cfg->v_dim},
        {"compressed_indexer_num_attention_heads", &cfg->idx_heads},
        {"compressed_indexer_head_dim", &cfg->idx_dim},
        {"compressed_indexer_compress_ratio", &cfg->idx_kpool},
        {"hc_mult", &cfg->hc_mult}, {"engram_seed", &cfg->engram_seed},
        {"engram_pad_id", &cfg->engram_pad_id},
        {"engram_n_head_per_ngram", &cfg->engram_heads_per_order},
        {"engram_n_embed_per_ngram", &embed_per_ngram}
    };
    hy_cfg_defaults(cfg);
    if (!sp_pack_load_cfg_json(source_dir, &doc, &root, &tc)) {
        return false;
    }
    ok = SpJsonU32Fields(&doc, tc, fields, sizeof(fields) / sizeof(fields[0]));
    ok = ok && hy_engram_cfg_ok(cfg, embed_per_ngram);
    ok = ok && hy_parse_engram(&doc, tc, cfg) && hy_cfg_dims_ok(cfg);
    SparkJsonDocumentDestroy(&doc);
    return ok;
}

static bool hy_is_fp8(const SpCheckpoint *ckpt, const char *pfx) {
    char wn[SP_NAME_CAP + 16];
    const SpTensorMeta *tm;
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    tm = SpFindTensor(ckpt, wn);
    return tm != 0 && tm->dtype == SP_DTYPE_F8_E4M3;
}

static bool hy_emit_stacked(const HyPackCtx *ctx, const char *const *srcs, uint32_t count,
    const uint32_t shape[2], const char *dst) {
    const uint32_t ndim = shape[1] > 0u ? 2u : 1u;
    const uint32_t elem_per_src = (shape[0] / count) * (ndim == 2u ? shape[1] : 1u);
    uint16_t *buf = (uint16_t *)sp_pack_arena_take(ctx->ar, (size_t)count * elem_per_src * sizeof(uint16_t), false);
    uint32_t i;
    bool ok = buf != 0;
    for (i = 0u; ok && i < count; ++i) {
        ok = SpR1CopyBf16Rows(ctx->ckpt, srcs[i], elem_per_src, 1u, 0u, elem_per_src,
            buf + (size_t)i * elem_per_src);
    }
    if (ok) {
        ok = SpWriterAppendEntry(ctx->writer, dst, "bf16", shape, ndim, buf,
            (size_t)count * elem_per_src * sizeof(uint16_t), false, 0.0f);
    }
    sp_pack_arena_put(ctx->ar, buf);
    return ok;
}

typedef struct HyMoeScaleCtx {
    const uint8_t *gus_r;
    const uint8_t *dns_r;
    const SpTensorMeta *tgus;
    const SpTensorMeta *tdns;
    const uint8_t *dn_r;
    uint8_t *w1;
    uint8_t *w3;
    float *s1;
    float *s3;
    float *s2;
} HyMoeScaleCtx;

static void hy_moe_fp8_scales(const HyPackCtx *ctx, const HyMoeScaleCtx *sc) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t loc = cfg->experts / ctx->tp;
    const uint32_t exp0 = ctx->rank * loc;
    const uint32_t sc_m = cfg->moe_hidden / blk;
    const uint32_t sc_i = cfg->moe_inter / blk;
    const uint32_t sc_2i = (2u * cfg->moe_inter) / blk;
    uint32_t e;
    uint32_t r;
    uint32_t cb;
    for (e = 0u; e < loc; ++e) {
        const size_t ge = (size_t)(exp0 + e);
        for (r = 0u; r < cfg->moe_inter; ++r) {
            const uint32_t rb1 = r / blk;
            const uint32_t rb3 = (cfg->moe_inter + r) / blk;
            for (cb = 0u; cb < sc_m; ++cb) {
                const size_t dst = ((size_t)e * cfg->moe_inter + r) * sc_m + cb;
                sc->s1[dst] = SpLoadElementF32(sc->gus_r, sc->tgus->dtype, (ge * sc_2i + rb1) * sc_m + cb);
                sc->s3[dst] = SpLoadElementF32(sc->gus_r, sc->tgus->dtype, (ge * sc_2i + rb3) * sc_m + cb);
            }
        }
        for (r = 0u; r < cfg->moe_hidden; ++r) {
            const uint32_t rb2 = r / blk;
            for (cb = 0u; cb < sc_i; ++cb) {
                const size_t dst = ((size_t)e * cfg->moe_hidden + r) * sc_i + cb;
                sc->s2[dst] = SpLoadElementF32(sc->dns_r, sc->tdns->dtype, (ge * sc_m + rb2) * sc_i + cb);
            }
        }
    }
}

static bool hy_emit_fp8_pair(SpRankWriter *w, const char *name, const uint32_t sh[3],
    const uint8_t *wt, const float *sc) {
    const uint32_t sc_cols = sh[2] / SP_FP8_E4M3_GROUP;
    uint32_t sh_sc[3] = { sh[0], sh[1], sc_cols };
    char sn[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16];
    const size_t wbytes = (size_t)sh[0] * sh[1] * sh[2];
    const size_t sbytes = (size_t)sh[0] * sh[1] * sc_cols * sizeof(float);
    snprintf(sn, sizeof(sn), "%s.scale", name);
    return SpWriterAppendEntry(w, name, "fp8_e4m3", sh, 3u, wt, wbytes, false, 0.0f) &&
        SpWriterAppendEntry(w, sn, "f32", sh_sc, 3u, sc, sbytes, false, 0.0f);
}

static bool hy_write_moe_fp8(const HyPackCtx *ctx, uint32_t layer, const HyMoeScaleCtx *sc) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t loc = cfg->experts / ctx->tp;
    const uint32_t exp0 = ctx->rank * loc;
    const size_t e2_b = (size_t)cfg->moe_hidden * cfg->moe_inter;
    uint32_t sh13[3] = { loc, cfg->moe_inter, cfg->moe_hidden };
    uint32_t sh2[3] = { loc, cfg->moe_hidden, cfg->moe_inter };
    char name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok;
    snprintf(name, sizeof(name), "layers.%u.moe_w1", layer);
    ok = hy_emit_fp8_pair(ctx->writer, name, sh13, sc->w1, sc->s1);
    snprintf(name, sizeof(name), "layers.%u.moe_w3", layer);
    ok = ok && hy_emit_fp8_pair(ctx->writer, name, sh13, sc->w3, sc->s3);
    snprintf(name, sizeof(name), "layers.%u.moe_w2", layer);
    return ok && hy_emit_fp8_pair(ctx->writer, name, sh2, sc->dn_r + (size_t)exp0 * e2_b, sc->s2);
}

static bool hy_load_moe_scales(const HyPackCtx *ctx, uint32_t layer, HyMoeScaleCtx *sc) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sc_m = cfg->moe_hidden / blk;
    const uint32_t sc_i = cfg->moe_inter / blk;
    const uint32_t sc_2i = (2u * cfg->moe_inter) / blk;
    char ngus[SP_NAME_CAP];
    char ndns[SP_NAME_CAP];
    if (cfg->moe_hidden == 0u || cfg->moe_inter == 0u) {
        return false;
    }
    if ((cfg->moe_hidden % blk) != 0u || (cfg->moe_inter % blk) != 0u) {
        return false;
    }
    snprintf(ngus, sizeof(ngus), "%slayers.%u.mlp.experts.gate_up_proj_scale_inv", ctx->pfx, layer);
    snprintf(ndns, sizeof(ndns), "%slayers.%u.mlp.experts.down_proj_scale_inv", ctx->pfx, layer);
    sc->tgus = SpR1Need(ctx->ckpt, ngus);
    sc->tdns = SpR1Need(ctx->ckpt, ndns);
    sc->gus_r = SpTensorTypedRaw(ctx->ckpt, sc->tgus, (uint64_t)cfg->experts * sc_2i * sc_m, false);
    sc->dns_r = SpTensorTypedRaw(ctx->ckpt, sc->tdns, (uint64_t)cfg->experts * sc_m * sc_i, false);
    return sc->gus_r != 0 && sc->dns_r != 0;
}

static void hy_split_moe_gu(const HyPackCtx *ctx, const uint8_t *gu_r, uint8_t *w1,
    uint8_t *w3, size_t e13_b) {
    const uint32_t loc = ctx->cfg->experts / ctx->tp;
    const uint32_t exp0 = ctx->rank * loc;
    for (uint32_t e = 0u; e < loc; ++e) {
        const size_t gu_off = (size_t)(exp0 + e) * (e13_b + e13_b);
        memcpy(w1 + (size_t)e * e13_b, gu_r + gu_off, e13_b);
        memcpy(w3 + (size_t)e * e13_b, gu_r + gu_off + e13_b, e13_b);
    }
}

static bool hy_emit_moe_fp8(const HyPackCtx *ctx, uint32_t layer, const uint8_t *gu_r, const uint8_t *dn_r) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t loc = cfg->experts / ctx->tp;
    const uint32_t sc_m = cfg->moe_hidden / blk;
    const uint32_t sc_i = cfg->moe_inter / blk;
    const size_t e13_b = (size_t)cfg->moe_inter * cfg->moe_hidden;
    HyMoeScaleCtx sc;
    if (!hy_load_moe_scales(ctx, layer, &sc)) {
        return false;
    }
    const size_t wb = (size_t)loc * e13_b;
    const size_t s13b = (size_t)loc * cfg->moe_inter * sc_m * sizeof(float);
    const size_t s2b = (size_t)loc * cfg->moe_hidden * sc_i * sizeof(float);
    sc.dn_r = dn_r;
    sc.w1 = (uint8_t *)sp_pack_arena_take(ctx->ar, wb, false);
    sc.w3 = (uint8_t *)sp_pack_arena_take(ctx->ar, wb, false);
    sc.s1 = (float *)sp_pack_arena_take(ctx->ar, s13b, false);
    sc.s3 = (float *)sp_pack_arena_take(ctx->ar, s13b, false);
    sc.s2 = (float *)sp_pack_arena_take(ctx->ar, s2b, false);
    bool ok = sc.w1 != 0 && sc.w3 != 0 && sc.s1 != 0 && sc.s3 != 0 && sc.s2 != 0;
    if (ok) {
        hy_split_moe_gu(ctx, gu_r, sc.w1, sc.w3, e13_b);
        hy_moe_fp8_scales(ctx, &sc);
        ok = hy_write_moe_fp8(ctx, layer, &sc);
    }
    void *const bufs[5] = { sc.s2, sc.s3, sc.s1, sc.w3, sc.w1 };
    for (uint32_t i = 0u; i < 5u; ++i) {
        sp_pack_arena_put(ctx->ar, bufs[i]);
    }
    return ok;
}

static bool hy_emit_moe_bf16(const HyPackCtx *ctx, uint32_t layer, const uint8_t *gu_r, const uint8_t *dn_r) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t loc = cfg->experts / ctx->tp;
    const uint32_t exp0 = ctx->rank * loc;
    const size_t e13_b = (size_t)cfg->moe_inter * cfg->moe_hidden * sizeof(uint16_t);
    const size_t e2_b = (size_t)cfg->moe_hidden * cfg->moe_inter * sizeof(uint16_t);
    uint32_t sh13[3] = { loc, cfg->moe_inter, cfg->moe_hidden };
    uint32_t sh2[3] = { loc, cfg->moe_hidden, cfg->moe_inter };
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d3[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint8_t *w1 = (uint8_t *)sp_pack_arena_take(ctx->ar, (size_t)loc * e13_b * sizeof(uint8_t), false);
    uint8_t *w3 = (uint8_t *)sp_pack_arena_take(ctx->ar, (size_t)loc * e13_b * sizeof(uint8_t), false);
    bool ok = w1 != 0 && w3 != 0;
    snprintf(d1, sizeof(d1), "layers.%u.moe_w1", layer);
    snprintf(d3, sizeof(d3), "layers.%u.moe_w3", layer);
    snprintf(d2, sizeof(d2), "layers.%u.moe_w2", layer);
    if (ok) {
        hy_split_moe_gu(ctx, gu_r, w1, w3, e13_b);
        ok = SpWriterAppendEntry(ctx->writer, d1, "bf16", sh13, 3u, w1, (size_t)loc * e13_b, false, 0.0f);
        ok = ok && SpWriterAppendEntry(ctx->writer, d3, "bf16", sh13, 3u, w3, (size_t)loc * e13_b, false, 0.0f);
        ok = ok && SpWriterAppendEntry(ctx->writer, d2, "bf16", sh2, 3u,
            dn_r + (size_t)exp0 * e2_b, (size_t)loc * e2_b, false, 0.0f);
    }
    sp_pack_arena_put(ctx->ar, w1);
    sp_pack_arena_put(ctx->ar, w3);
    return ok;
}

static bool hy_emit_moe_experts(const HyPackCtx *ctx, uint32_t layer) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t loc = cfg->experts / ctx->tp;
    const uint32_t exp0 = ctx->rank * loc;
    char ngu[SP_NAME_CAP];
    char ndn[SP_NAME_CAP];
    const SpTensorMeta *tgu;
    const SpTensorMeta *tdn;
    const uint8_t *gu_r;
    const uint8_t *dn_r;
    snprintf(ngu, sizeof(ngu), "%slayers.%u.mlp.experts.gate_up_proj", ctx->pfx, layer);
    snprintf(ndn, sizeof(ndn), "%slayers.%u.mlp.experts.down_proj", ctx->pfx, layer);
    tgu = SpR1Need(ctx->ckpt, ngu);
    tdn = SpR1Need(ctx->ckpt, ndn);
    if (tgu == 0 || tdn == 0 || tgu->dtype != tdn->dtype) {
        return false;
    }
    if (exp0 > cfg->experts || loc > cfg->experts - exp0) {
        return false;
    }
    gu_r = SpTensorTypedRaw(ctx->ckpt, tgu, (uint64_t)cfg->experts * 2u * cfg->moe_inter * cfg->moe_hidden, true);
    dn_r = SpTensorTypedRaw(ctx->ckpt, tdn, (uint64_t)cfg->experts * cfg->moe_hidden * cfg->moe_inter, true);
    if (gu_r == 0 || dn_r == 0) {
        return false;
    }
    if (tgu->dtype == SP_DTYPE_F8_E4M3) {
        return hy_emit_moe_fp8(ctx, layer, gu_r, dn_r);
    }
    if (tgu->dtype == SP_DTYPE_BF16) {
        return hy_emit_moe_bf16(ctx, layer, gu_r, dn_r);
    }
    return false;
}

