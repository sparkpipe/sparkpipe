#pragma once

typedef struct SpHy4fCfg
{
    uint32_t hidden, layers, vocab, heads, swa_heads, dense_layers, dense_inter, moe_inter, moe_hidden;
    uint32_t experts, top_k, q_lora, kv_lora, qk_nope, qk_rope, v_dim;
    uint32_t idx_heads, idx_dim, idx_kpool, hc_mult;
    uint32_t engram_seed, engram_pad_id, engram_heads_per_order, engram_head_dim, engram_layer_count;
    uint32_t engram_layers[4];
    uint64_t engram_primes[4][16];
    bool engram_fp8;
} SpHy4fCfg;

static uint32_t SpHy4fHashMix(uint32_t v, uint32_t *hc)
{
    v ^= *hc;
    *hc *= 0x931e8875u;
    v *= *hc;
    v ^= v >> 16u;
    return v;
}

static uint32_t SpHy4fMix(uint32_t x, uint32_t y)
{
    uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y;
    r ^= r >> 16u;
    return r;
}

static uint64_t SpHy4fPcgNext(__uint128_t *st, __uint128_t inc)
{
    const __uint128_t mult = (((__uint128_t)2549297995355413924ULL) << 64u) | 4865540595714422341ULL;
    uint64_t x, rot;
    *st = (*st) * mult + inc;
    x = (uint64_t)((*st) >> 64u) ^ (uint64_t)(*st);
    rot = (uint64_t)((*st) >> 122u);
    return (x >> rot) | (x << ((64u - rot) & 63u));
}

static void SpHy4fDrawMultipliers(uint64_t seed, uint64_t compressed_vocab, int64_t out[3])
{
    const __uint128_t mult = (((__uint128_t)2549297995355413924ULL) << 64u) | 4865540595714422341ULL;
    uint32_t ent[2] = { (uint32_t)seed, (uint32_t)(seed >> 32u) };
    uint32_t n_ent = ent[1] != 0u ? 2u : 1u, pool[4], w[8], hc = 0x43b0d7e5u, i, j;
    uint64_t u[4], half_bound;
    __uint128_t init_st, init_seq, st = 0u, inc;
    for (i = 0u; i < 4u; ++i) pool[i] = SpHy4fHashMix(i < n_ent ? ent[i] : 0u, &hc);
    for (i = 0u; i < 4u; ++i)
        for (j = 0u; j < 4u; ++j)
            if (i != j) pool[j] = SpHy4fMix(pool[j], SpHy4fHashMix(pool[i], &hc));
    hc = 0x8b51f9ddu;
    for (i = 0u; i < 8u; ++i)
    {
        uint32_t d = pool[i & 3u] ^ hc;
        hc *= 0x58f38dedu;
        d *= hc;
        d ^= d >> 16u;
        w[i] = d;
    }
    for (i = 0u; i < 4u; ++i) u[i] = (uint64_t)w[2u * i] | ((uint64_t)w[2u * i + 1u] << 32u);
    init_st = (((__uint128_t)u[0]) << 64u) | u[1];
    init_seq = (((__uint128_t)u[2]) << 64u) | u[3];
    inc = (init_seq << 1u) | 1u;
    st = st * mult + inc;
    st += init_st;
    st = st * mult + inc;
    half_bound = compressed_vocab > 0u ? (uint64_t)INT64_MAX / compressed_vocab / 2u : 1u;
    if (half_bound == 0u) half_bound = 1u;
    for (i = 0u; i < 3u; ++i)
    {
        uint64_t drawn = 0u;
        if (half_bound > 1u)
        {
            __uint128_t m = ((__uint128_t)SpHy4fPcgNext(&st, inc)) * half_bound;
            uint64_t lo = (uint64_t)m;
            if (lo < half_bound)
            {
                const uint64_t thr = (UINT64_MAX - (half_bound - 1u)) % half_bound;
                while (lo < thr)
                {
                    m = ((__uint128_t)SpHy4fPcgNext(&st, inc)) * half_bound;
                    lo = (uint64_t)m;
                }
            }
            drawn = (uint64_t)(m >> 64u);
        }
        out[i] = (int64_t)(drawn * 2u + 1u);
    }
}

static bool SpHy4fParseConfig(const char *source_dir, SpHy4fCfg *c)
{
    char path[SP_PATH_CAP], lkey[32];
    SparkJsonDocument doc;
    int32_t root, tc, tok, arr, map_tok;
    uint32_t embed_per_ngram = 768u, i;
    memset(c, 0, sizeof(*c));
    c->hidden = 3072u; c->layers = 42u; c->vocab = 120832u; c->heads = 32u; c->swa_heads = 64u;
    c->dense_layers = 1u; c->dense_inter = 13824u; c->moe_inter = 1536u; c->moe_hidden = 1536u;
    c->experts = 512u; c->top_k = 16u; c->q_lora = 1024u; c->kv_lora = 512u;
    c->qk_nope = 192u; c->qk_rope = 64u; c->v_dim = 256u;
    c->idx_heads = 16u; c->idx_dim = 128u; c->idx_kpool = 4u; c->hc_mult = 4u;
    c->engram_pad_id = 120002u; c->engram_heads_per_order = 8u; c->engram_fp8 = true;
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    tc = SparkJsonFindObjectMember(&doc, root, "text_config");
    if (tc < 0) tc = root;
    {
        const SpJsonU32Field uf[] = {
            {"hidden_size", &c->hidden}, {"num_hidden_layers", &c->layers}, {"vocab_size", &c->vocab}, {"num_attention_heads", &c->heads},
            {"swa_num_attention_heads", &c->swa_heads}, {"first_k_dense_replace", &c->dense_layers}, {"intermediate_size", &c->dense_inter},
            {"moe_intermediate_size", &c->moe_inter}, {"routed_expert_hidden_size", &c->moe_hidden}, {"n_routed_experts", &c->experts},
            {"num_experts_per_tok", &c->top_k}, {"q_lora_rank", &c->q_lora}, {"kv_lora_rank", &c->kv_lora}, {"qk_nope_head_dim", &c->qk_nope},
            {"qk_rope_head_dim", &c->qk_rope}, {"v_head_dim", &c->v_dim}, {"compressed_indexer_num_attention_heads", &c->idx_heads},
            {"compressed_indexer_head_dim", &c->idx_dim}, {"compressed_indexer_compress_ratio", &c->idx_kpool}, {"hc_mult", &c->hc_mult},
            {"engram_seed", &c->engram_seed}, {"engram_pad_id", &c->engram_pad_id}, {"engram_n_head_per_ngram", &c->engram_heads_per_order},
            {"engram_n_embed_per_ngram", &embed_per_ngram}
        };
        bool jok = SpJsonU32Fields(&doc, tc, uf, sizeof(uf) / sizeof(uf[0]));
        if (!jok || c->hc_mult == 0u || c->hc_mult >= 16u || c->engram_heads_per_order == 0u ||
            2u * c->engram_heads_per_order > 16u || embed_per_ngram == 0u || (embed_per_ngram % c->engram_heads_per_order) != 0u)
        { SparkJsonDocumentDestroy(&doc); return false; }
        c->engram_head_dim = embed_per_ngram / c->engram_heads_per_order;
        tok = SparkJsonFindObjectMember(&doc, tc, "engram_fp8_embedding");
        if (tok >= 0 && SparkJsonGetBoolean(&doc, tok, &c->engram_fp8) != SPARK_STATUS_OK) { SparkJsonDocumentDestroy(&doc); return false; }
        arr = SparkJsonFindObjectMember(&doc, tc, "engram_layer_ids");
        map_tok = SparkJsonFindObjectMember(&doc, tc, "engram_layer_head_vocab_sizes");
        if ((arr >= 0) != (map_tok >= 0)) { SparkJsonDocumentDestroy(&doc); return false; }
        if (arr >= 0) {
            size_t n = SparkJsonGetArrayElementCount(&doc, arr);
            if (!SparkJsonTokenIsType(&doc, arr, SPARK_JSON_TOKEN_ARRAY) || n > 4u) { SparkJsonDocumentDestroy(&doc); return false; }
            c->engram_layer_count = (uint32_t)n;
            for (i = 0u; i < c->engram_layer_count; ++i) {
                uint64_t lid = 0u, pr = 0u; int32_t lt, o, h; uint32_t prev;
                if (SparkJsonGetUInt64(&doc, SparkJsonGetArrayElement(&doc, arr, i), &lid) != SPARK_STATUS_OK || lid == 0u || lid > c->layers) { SparkJsonDocumentDestroy(&doc); return false; }
                c->engram_layers[i] = (uint32_t)(lid - 1u);
                for (prev = 0u; prev < i; ++prev) if (c->engram_layers[prev] == c->engram_layers[i]) { SparkJsonDocumentDestroy(&doc); return false; }
                snprintf(lkey, sizeof(lkey), "%llu", (unsigned long long)lid);
                lt = SparkJsonFindObjectMember(&doc, map_tok, lkey);
                if (lt < 0 || !SparkJsonTokenIsType(&doc, lt, SPARK_JSON_TOKEN_ARRAY) || SparkJsonGetArrayElementCount(&doc, lt) != 2u) { SparkJsonDocumentDestroy(&doc); return false; }
                for (o = 0; o < 2; ++o) {
                    int32_t ot = SparkJsonGetArrayElement(&doc, lt, (size_t)o);
                    if (!SparkJsonTokenIsType(&doc, ot, SPARK_JSON_TOKEN_ARRAY) || SparkJsonGetArrayElementCount(&doc, ot) != c->engram_heads_per_order) { SparkJsonDocumentDestroy(&doc); return false; }
                    for (h = 0; h < (int32_t)c->engram_heads_per_order; ++h) {
                        if (SparkJsonGetUInt64(&doc, SparkJsonGetArrayElement(&doc, ot, (size_t)h), &pr) != SPARK_STATUS_OK || pr == 0u) { SparkJsonDocumentDestroy(&doc); return false; }
                        c->engram_primes[i][(uint32_t)o * c->engram_heads_per_order + (uint32_t)h] = pr; } } } }
        SparkJsonDocumentDestroy(&doc);
        return c->hidden > 0u && c->layers > 0u && c->dense_layers <= c->layers && c->vocab > 0u && c->heads > 0u && c->swa_heads > 0u &&
               c->dense_inter > 0u && c->q_lora > 0u && c->kv_lora > 0u && c->qk_nope > 0u && c->qk_rope > 0u && (c->qk_rope % 2u) == 0u &&
               c->v_dim > 0u && c->idx_heads > 0u && c->idx_dim > 0u && c->idx_kpool > 0u && c->engram_head_dim > 0u &&
               (c->dense_layers == c->layers || (c->moe_inter > 0u && c->moe_hidden > 0u && c->experts > 0u && c->top_k > 0u && c->top_k <= c->experts));
    }
}

static bool SpHy4fIsFp8(const SpCheckpoint *ckpt, const char *pfx)
{
    char wn[SP_NAME_CAP + 16];
    const SpTensorMeta *tm;
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    tm = SpFindTensor(ckpt, wn);
    return tm != 0 && tm->dtype == SP_DTYPE_F8_E4M3;
}

static bool SpHy4fEmitStackedBf16(SpRankWriter *w, const SpCheckpoint *ckpt, const char *const *srcs, uint32_t count,
    uint32_t elem_per_src, const uint32_t *shape, uint32_t ndim, const char *dst)
{
    uint16_t *buf = (uint16_t *)malloc((size_t)count * elem_per_src * sizeof(uint16_t));
    uint32_t i;
    bool ok = buf != 0;
    for (i = 0u; ok && i < count; ++i)
        ok = SpR1CopyBf16Rows(ckpt, srcs[i], elem_per_src, 1u, 0u, elem_per_src, buf + (size_t)i * elem_per_src);
    ok = ok && SpWriterAppendEntry(w, dst, "bf16", shape, ndim, buf, (size_t)count * elem_per_src * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpHy4fEmitFusedMoe(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, uint32_t l,
    uint32_t experts, uint32_t exp0, uint32_t loc, uint32_t moe_h, uint32_t moe_i)
{
    char ngu[SP_NAME_CAP], ngus[SP_NAME_CAP], ndn[SP_NAME_CAP], ndns[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d3[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char s1n[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16], s3n[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16], s2n[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16];
    const SpTensorMeta *tgu, *tdn;
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    uint32_t sh13[3] = { loc, moe_i, moe_h }, sh2[3] = { loc, moe_h, moe_i }, e, r, cb;
    snprintf(ngu, sizeof(ngu), "%slayers.%u.mlp.experts.gate_up_proj", pfx, l);
    snprintf(ndn, sizeof(ndn), "%slayers.%u.mlp.experts.down_proj", pfx, l);
    snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l);
    snprintf(d3, sizeof(d3), "layers.%u.moe_w3", l);
    snprintf(d2, sizeof(d2), "layers.%u.moe_w2", l);
    tgu = SpR1Need(ckpt, ngu);
    tdn = SpR1Need(ckpt, ndn);
    if (tgu == 0 || tdn == 0 || tgu->dtype != tdn->dtype || exp0 > experts || loc > experts - exp0)
        return false;
    {
        const uint8_t *gu_r = SpTensorTypedRaw(ckpt, tgu, (uint64_t)experts * 2u * moe_i * moe_h, true);
        const uint8_t *dn_r = SpTensorTypedRaw(ckpt, tdn, (uint64_t)experts * moe_h * moe_i, true);
        if (gu_r == 0 || dn_r == 0) return false;
        if (tgu->dtype == SP_DTYPE_F8_E4M3)
        {
            const SpTensorMeta *tgus, *tdns;
            const uint32_t sc_m = moe_h / blk, sc_i = moe_i / blk, sc_2i = (2u * moe_i) / blk;
            const uint8_t *gus_r = 0, *dns_r = 0;
            const size_t e13_b = (size_t)moe_i * moe_h, e2_b = (size_t)moe_h * moe_i;
            uint8_t *w1, *w3;
            float *s1, *s3, *s2;
            uint32_t shs13[3] = { loc, moe_i, sc_m }, shs2[3] = { loc, moe_h, sc_i };
            bool ok;
            if (moe_h == 0u || moe_i == 0u || (moe_h % blk) != 0u || (moe_i % blk) != 0u) return false;
            w1 = (uint8_t *)malloc((size_t)loc * e13_b);
            w3 = (uint8_t *)malloc((size_t)loc * e13_b);
            s1 = (float *)malloc((size_t)loc * moe_i * sc_m * sizeof(float));
            s3 = (float *)malloc((size_t)loc * moe_i * sc_m * sizeof(float));
            s2 = (float *)malloc((size_t)loc * moe_h * sc_i * sizeof(float));
            snprintf(ngus, sizeof(ngus), "%slayers.%u.mlp.experts.gate_up_proj_scale_inv", pfx, l);
            snprintf(ndns, sizeof(ndns), "%slayers.%u.mlp.experts.down_proj_scale_inv", pfx, l);
            snprintf(s1n, sizeof(s1n), "%s.scale", d1);
            snprintf(s3n, sizeof(s3n), "%s.scale", d3);
            snprintf(s2n, sizeof(s2n), "%s.scale", d2);
            tgus = SpR1Need(ckpt, ngus);
            tdns = SpR1Need(ckpt, ndns);
            gus_r = SpTensorTypedRaw(ckpt, tgus, (uint64_t)experts * sc_2i * sc_m, false);
            dns_r = SpTensorTypedRaw(ckpt, tdns, (uint64_t)experts * sc_m * sc_i, false);
            ok = (gus_r != 0 && dns_r != 0 && w1 != 0 && w3 != 0 && s1 != 0 && s3 != 0 && s2 != 0);
            if (ok)
            {
                for (e = 0u; e < loc; ++e)
                {
                    const size_t ge = (size_t)(exp0 + e), gu_off = ge * (e13_b + e13_b);
                    memcpy(w1 + (size_t)e * e13_b, gu_r + gu_off, e13_b);
                    memcpy(w3 + (size_t)e * e13_b, gu_r + gu_off + e13_b, e13_b);
                    for (r = 0u; r < moe_i; ++r)
                    {
                        const uint32_t rb1 = r / blk, rb3 = (moe_i + r) / blk;
                        for (cb = 0u; cb < sc_m; ++cb)
                        {
                            s1[((size_t)e * moe_i + r) * sc_m + cb] = SpLoadElementF32(gus_r, tgus->dtype, (ge * sc_2i + rb1) * sc_m + cb);
                            s3[((size_t)e * moe_i + r) * sc_m + cb] = SpLoadElementF32(gus_r, tgus->dtype, (ge * sc_2i + rb3) * sc_m + cb);
                        }
                    }
                    for (r = 0u; r < moe_h; ++r)
                    {
                        const uint32_t rb2 = r / blk;
                        for (cb = 0u; cb < sc_i; ++cb)
                            s2[((size_t)e * moe_h + r) * sc_i + cb] = SpLoadElementF32(dns_r, tdns->dtype, (ge * sc_m + rb2) * sc_i + cb);
                    }
                }
                ok = SpWriterAppendEntry(w, d1, "fp8_e4m3", sh13, 3u, w1, (size_t)loc * e13_b, false, 0.0f) &&
                     SpWriterAppendEntry(w, s1n, "f32", shs13, 3u, s1, (size_t)loc * moe_i * sc_m * sizeof(float), false, 0.0f) &&
                     SpWriterAppendEntry(w, d3, "fp8_e4m3", sh13, 3u, w3, (size_t)loc * e13_b, false, 0.0f) &&
                     SpWriterAppendEntry(w, s3n, "f32", shs13, 3u, s3, (size_t)loc * moe_i * sc_m * sizeof(float), false, 0.0f) &&
                     SpWriterAppendEntry(w, d2, "fp8_e4m3", sh2, 3u, dn_r + (size_t)exp0 * e2_b, (size_t)loc * e2_b, false, 0.0f) &&
                     SpWriterAppendEntry(w, s2n, "f32", shs2, 3u, s2, (size_t)loc * moe_h * sc_i * sizeof(float), false, 0.0f);
            }
            free(w1); free(w3); free(s1); free(s3); free(s2);
            return ok;
        }
        {
            const size_t e13_b = (size_t)moe_i * moe_h * sizeof(uint16_t), e2_b = (size_t)moe_h * moe_i * sizeof(uint16_t);
            uint8_t *w1 = (uint8_t *)malloc((size_t)loc * e13_b), *w3 = (uint8_t *)malloc((size_t)loc * e13_b);
            bool ok = (w1 != 0 && w3 != 0 && tgu->dtype == SP_DTYPE_BF16);
            for (e = 0u; ok && e < loc; ++e)
            {
                const size_t ge = (size_t)(exp0 + e), gu_off = ge * (e13_b + e13_b);
                memcpy(w1 + (size_t)e * e13_b, gu_r + gu_off, e13_b);
                memcpy(w3 + (size_t)e * e13_b, gu_r + gu_off + e13_b, e13_b);
            }
            ok = ok && SpWriterAppendEntry(w, d1, "bf16", sh13, 3u, w1, (size_t)loc * e13_b, false, 0.0f) &&
                 SpWriterAppendEntry(w, d3, "bf16", sh13, 3u, w3, (size_t)loc * e13_b, false, 0.0f) &&
                 SpWriterAppendEntry(w, d2, "bf16", sh2, 3u, dn_r + (size_t)exp0 * e2_b, (size_t)loc * e2_b, false, 0.0f);
            free(w1); free(w3);
            return ok;
        }
    }
}

static bool SpHy4fEmitEngram(SpRankWriter *w, const SpCheckpoint *ckpt, const SpHy4fCfg *c, const char *pfx,
    uint32_t l, uint32_t eslot, uint32_t rank, uint32_t tp, uint64_t comp_vocab, uint32_t *out_rows)
{
    const uint32_t H = c->hidden, hc = c->hc_mult, total_h = 2u * c->engram_heads_per_order;
    const uint32_t loc_h = total_h / tp, h0 = rank * loc_h, hd = c->engram_head_dim, ew = total_h * hd;
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char sbuf[16][SP_NAME_CAP];
    const char *sptrs[16];
    int64_t mult[3], primes[16], offsets[16];
    uint64_t tot_rows = 0u, row_start = 0u, loc_rows = 0u, loc_cur = 0u, r;
    uint32_t sh_m[1] = { 3u }, sh_h[1] = { total_h }, sh_hn[2] = { loc_h, hd }, sh_kvw[2] = { (hc + 1u) * H, ew };
    uint32_t sh_kvb[1] = { (hc + 1u) * H }, sh_nk[2] = { hc, H }, h, d;
    const SpTensorMeta *te;
    bool ok = true;
    SpHy4fDrawMultipliers((uint64_t)c->engram_seed + 10007ULL * (uint64_t)(l + 1u), comp_vocab, mult);
    for (h = 0u; h < total_h; ++h)
    {
        const uint64_t pr = c->engram_primes[eslot][h];
        primes[h] = (int64_t)pr;
        if (h < h0) { row_start += pr; offsets[h] = 0; }
        else if (h < h0 + loc_h) { offsets[h] = (int64_t)loc_cur; loc_cur += pr; loc_rows += pr; }
        else offsets[h] = 0;
        tot_rows += pr;
    }
    *out_rows = (uint32_t)loc_rows;
    snprintf(sn, sizeof(sn), "%slayers.%u.engram_layer.multi_head_embedding.embedding.weight", pfx, l);
    te = SpR1Need(ckpt, sn);
    if (te == 0 || SpR1Elems(te) != tot_rows * hd) return false;
    snprintf(dn, sizeof(dn), "layers.%u.engram_table", l);
    if (c->engram_fp8)
    {
        const uint8_t *raw = SpTensorTypedRaw(ckpt, te, tot_rows * hd, false);
        uint8_t *fp8 = (uint8_t *)malloc((size_t)loc_rows * hd);
        float *sc = (float *)malloc((size_t)loc_rows * sizeof(float));
        uint32_t sh_t[2] = { (uint32_t)loc_rows, hd }, sh_s[1] = { (uint32_t)loc_rows };
        snprintf(dsc, sizeof(dsc), "layers.%u.engram_table_scale", l);
        ok = (raw != 0 && fp8 != 0 && sc != 0);
        for (r = 0u; ok && r < loc_rows; ++r)
        {
            const uint64_t gr = row_start + r;
            float amax = 0.0f, s, inv;
            for (d = 0u; d < hd; ++d)
            {
                const float v = fabsf(SpLoadElementF32(raw, te->dtype, (size_t)gr * hd + d));
                if (v > amax) amax = v;
            }
            s = (amax > 1.0e-12f ? amax : 1.0e-12f) / 448.0f;
            inv = 1.0f / s;
            sc[r] = s;
            for (d = 0u; d < hd; ++d)
                fp8[(size_t)r * hd + d] = SpF32ToFp8E4M3(SpLoadElementF32(raw, te->dtype, (size_t)gr * hd + d) * inv);
        }
        ok = ok && SpWriterAppendEntry(w, dn, "fp8", sh_t, 2u, fp8, (size_t)loc_rows * hd, false, 0.0f) &&
             SpWriterAppendEntry(w, dsc, "f32", sh_s, 1u, sc, (size_t)loc_rows * sizeof(float), false, 0.0f);
        free(fp8); free(sc);
    }
    else
        ok = SpR1EmitBf16Rows(w, ckpt, sn, dn, (uint32_t)tot_rows, hd, (uint32_t)row_start, (uint32_t)loc_rows, false);
    snprintf(dn, sizeof(dn), "layers.%u.engram_mult", l);
    ok = ok && SpWriterAppendEntry(w, dn, "i64", sh_m, 1u, mult, sizeof(mult), false, 0.0f);
    snprintf(dn, sizeof(dn), "layers.%u.engram_primes", l);
    ok = ok && SpWriterAppendEntry(w, dn, "i64", sh_h, 1u, primes, (size_t)total_h * sizeof(int64_t), false, 0.0f);
    snprintf(dn, sizeof(dn), "layers.%u.engram_offsets", l);
    ok = ok && SpWriterAppendEntry(w, dn, "i64", sh_h, 1u, offsets, (size_t)total_h * sizeof(int64_t), false, 0.0f);
    for (h = 0u; h < loc_h; ++h)
    {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.lookup_per_head_norms.%u.weight", pfx, l, h0 + h);
        sptrs[h] = sbuf[h];
    }
    snprintf(dn, sizeof(dn), "layers.%u.engram_head_norms", l);
    ok = ok && SpHy4fEmitStackedBf16(w, ckpt, sptrs, loc_h, hd, sh_hn, 2u, dn);
    for (h = 0u; h < hc; ++h)
    {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.key_projs.%u.weight", pfx, l, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(sbuf[hc], sizeof(sbuf[hc]), "%slayers.%u.engram_layer.value_proj.weight", pfx, l);
    sptrs[hc] = sbuf[hc];
    snprintf(dn, sizeof(dn), "layers.%u.engram_kv_w", l);
    ok = ok && SpHy4fEmitStackedBf16(w, ckpt, sptrs, hc + 1u, H * ew, sh_kvw, 2u, dn);
    for (h = 0u; h < hc; ++h)
    {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.key_projs.%u.bias", pfx, l, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(sbuf[hc], sizeof(sbuf[hc]), "%slayers.%u.engram_layer.value_proj.bias", pfx, l);
    sptrs[hc] = sbuf[hc];
    snprintf(dn, sizeof(dn), "layers.%u.engram_kv_b", l);
    ok = ok && SpHy4fEmitStackedBf16(w, ckpt, sptrs, hc + 1u, H, sh_kvb, 1u, dn);
    for (h = 0u; h < hc; ++h)
    {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.norm_key.%u.weight", pfx, l, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(dn, sizeof(dn), "layers.%u.engram_norm_k", l);
    ok = ok && SpHy4fEmitStackedBf16(w, ckpt, sptrs, hc, H, sh_nk, 2u, dn);
    for (h = 0u; h < hc; ++h)
    {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.norm_query.%u.weight", pfx, l, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(dn, sizeof(dn), "layers.%u.engram_norm_q", l);
    ok = ok && SpHy4fEmitStackedBf16(w, ckpt, sptrs, hc, H, sh_nk, 2u, dn);
    snprintf(sn, sizeof(sn), "%slayers.%u.engram_layer.unified_pre_gamma", pfx, l);
    snprintf(dn, sizeof(dn), "layers.%u.engram_pre_gamma", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, dn, H, 1u, 0u, H, true);
    for (h = 0u; h < hc; ++h)
    {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.unified_per_hc_scales.%u", pfx, l, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(dn, sizeof(dn), "layers.%u.engram_hc_scales", l);
    return ok && SpHy4fEmitStackedBf16(w, ckpt, sptrs, hc, H, sh_nk, 2u, dn);
}

static bool SpHy4fEmitLookupTable(SpRankWriter *w, const SpCheckpoint *ckpt, const SpHy4fCfg *c, const char *pfx,
    uint32_t *out_pad_comp, uint64_t *out_comp_vocab)
{
    char sn[SP_NAME_CAP];
    const SpTensorMeta *tm;
    uint32_t *tbl, n, i, pad_c = 0u, max_v = 0u, sh[1] = { c->vocab };
    const uint8_t *raw;
    int32_t sv = 0;
    bool ok;
    snprintf(sn, sizeof(sn), "%slayers.%u.engram_layer.lookup_table", pfx, c->engram_layers[0]);
    tm = SpR1Need(ckpt, sn);
    if (tm == 0 || tm->dtype != SP_DTYPE_I32) return false;
    n = (uint32_t)SpR1Elems(tm);
    if (n == 0u || n > c->vocab || c->engram_pad_id >= n ||
        (tm->data_end - tm->data_begin) != (uint64_t)n * sizeof(int32_t)) return false;
    raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    memcpy(&sv, raw + (size_t)c->engram_pad_id * sizeof(int32_t), sizeof(sv));
    if (sv < 0) return false;
    pad_c = (uint32_t)sv;
    tbl = (uint32_t *)malloc((size_t)c->vocab * sizeof(uint32_t));
    if (tbl == 0) return false;
    for (i = 0u; i < n; ++i)
    {
        memcpy(&sv, raw + (size_t)i * sizeof(int32_t), sizeof(sv));
        if (sv < 0) { free(tbl); return false; }
        tbl[i] = (uint32_t)sv;
        if ((uint32_t)sv > max_v) max_v = (uint32_t)sv;
    }
    for (i = n; i < c->vocab; ++i) tbl[i] = pad_c;
    *out_pad_comp = pad_c;
    *out_comp_vocab = (uint64_t)max_v + 1u;
    ok = SpWriterAppendEntry(w, "engram_lookup_table", "u32", sh, 1u, tbl, (size_t)c->vocab * sizeof(uint32_t), false, 0.0f);
    free(tbl);
    return ok;
}

static bool SpHy4fPackRank(const SpCheckpoint *ckpt, const SpHy4fCfg *c, const char *pfx, const char *head_name,
    const char *out_dir, const char *pack_name, uint32_t tp, uint32_t rank, bool is_fp8)
{
    SpRankWriter w;
    char cfg[1024], s1[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t H = c->hidden, V = c->vocab, vr = V / tp, res = c->hc_mult * H;
    const uint32_t ffn_rows = c->dense_inter / tp, sh_rows = c->moe_inter / tp;
    const uint32_t loc_e = c->experts / tp, exp0 = rank * loc_e, qk = c->qk_nope + c->qk_rope, sl = c->kv_lora + c->qk_rope;
    uint32_t pad_comp = 0u, erows[4] = { 0u, 0u, 0u, 0u }, l;
    uint64_t comp_vocab = 0u;
    bool ok;
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%02u.sp", out_dir, pack_name, is_fp8 ? "fp8" : "bf16", tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.%s.tp%u.rank%02u.sp.payload", out_dir, pack_name, is_fp8 ? "fp8" : "bf16", tp, rank);
    w.payload_fp = fopen(w.payload_path, "wb");
    if (w.payload_fp == 0) return false;
    snprintf(s1, sizeof(s1), "%sembed_tokens.weight", pfx);
    ok = SpR1EmitBf16Rows(&w, ckpt, s1, "embed", V, H, rank * vr, vr, false);
    snprintf(s1, sizeof(s1), "%snorm.weight", pfx);
    ok = ok && SpR1EmitF32(&w, ckpt, s1, "head_norm", H, 0u, H, 0u);
    ok = ok && SpR1EmitBf16Rows(&w, ckpt, head_name, "head", V, H, rank * vr, vr, false);
    snprintf(s1, sizeof(s1), "%shc_head.hc_head_fn", pfx);
    ok = ok && SpR1EmitF32(&w, ckpt, s1, "head_hc_fn", c->hc_mult * res, 0u, c->hc_mult * res, 0u);
    snprintf(s1, sizeof(s1), "%shc_head.hc_head_base", pfx);
    ok = ok && SpR1EmitF32(&w, ckpt, s1, "head_hc_base", c->hc_mult, 0u, c->hc_mult, 0u);
    snprintf(s1, sizeof(s1), "%shc_head.hc_head_scale", pfx);
    ok = ok && SpR1EmitF32(&w, ckpt, s1, "head_hc_scale", 1u, 0u, 1u, 0u);
    if (ok && c->engram_layer_count > 0u)
        ok = SpHy4fEmitLookupTable(&w, ckpt, c, pfx, &pad_comp, &comp_vocab);
    for (l = 0u; ok && l < c->layers; ++l)
    {
        const bool is_sparse = (l == 0u || (l % 4u) == 1u);
        const uint32_t heads = is_sparse ? c->heads : c->swa_heads, lh = heads / tp, h0 = rank * lh;
        uint32_t eslot = 4u, k;
        for (k = 0u; k < c->engram_layer_count; ++k) if (c->engram_layers[k] == l) eslot = k;
        snprintf(s1, sizeof(s1), "%slayers.%u.hc_attn_layer.hc_pre.hc_fn", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.attn_hc_fn", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, 2u * c->hc_mult * res, 0u, 2u * c->hc_mult * res, 0u);
        snprintf(s1, sizeof(s1), "%slayers.%u.hc_attn_layer.hc_pre.hc_base", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.attn_hc_base", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, 2u * c->hc_mult, 0u, 2u * c->hc_mult, 0u);
        snprintf(s1, sizeof(s1), "%slayers.%u.hc_attn_layer.hc_pre.hc_scale", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.attn_hc_scale", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, 2u, 0u, 2u, 0u);
        snprintf(s1, sizeof(s1), "%slayers.%u.hc_mlp_layer.hc_pre.hc_fn", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.mlp_hc_fn", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, 2u * c->hc_mult * res, 0u, 2u * c->hc_mult * res, 0u);
        snprintf(s1, sizeof(s1), "%slayers.%u.hc_mlp_layer.hc_pre.hc_base", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.mlp_hc_base", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, 2u * c->hc_mult, 0u, 2u * c->hc_mult, 0u);
        snprintf(s1, sizeof(s1), "%slayers.%u.hc_mlp_layer.hc_pre.hc_scale", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.mlp_hc_scale", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, 2u, 0u, 2u, 0u);
        snprintf(s1, sizeof(s1), "%slayers.%u.input_layernorm.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, H, 1u, 0u, H, true);
        snprintf(s1, sizeof(s1), "%slayers.%u.post_attention_layernorm.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, H, 1u, 0u, H, true);
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.post_proj_norm.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.attn_post_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, H, 1u, 0u, H, true);
        snprintf(s1, sizeof(s1), l < c->dense_layers ? "%slayers.%u.mlp.post_fc2_norm.weight" : "%slayers.%u.mlp.combine_output_norm.weight", pfx, l);
        snprintf(d1, sizeof(d1), "layers.%u.mlp_post_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, H, 1u, 0u, H, true);
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.q_a_proj", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.q_a", l);
        ok = ok && SpGc4EmitLinear(&w, ckpt, s1, d1, c->q_lora, H, 0u, c->q_lora, 0u, H, SpHy4fIsFp8(ckpt, s1));
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.q_a_layernorm.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.q_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, c->q_lora, 1u, 0u, c->q_lora, true);
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.q_b_proj", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.q_b", l);
        ok = ok && SpGc4EmitLinear(&w, ckpt, s1, d1, heads * qk, c->q_lora, h0 * qk, lh * qk, 0u, c->q_lora, SpHy4fIsFp8(ckpt, s1));
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.kv_a_proj_with_mqa", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.kv_a", l);
        ok = ok && SpGc4EmitLinear(&w, ckpt, s1, d1, sl, H, 0u, sl, 0u, H, SpHy4fIsFp8(ckpt, s1));
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.kv_a_layernorm.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.kv_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, c->kv_lora, 1u, 0u, c->kv_lora, true);
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.kv_b_proj", pfx, l);
        snprintf(d1, sizeof(d1), "layers.%u.uk", l); snprintf(d2, sizeof(d2), "layers.%u.uv", l);
        ok = ok && SpE55EmitDsaKvB(&w, ckpt, s1, d1, d2, heads, h0, lh, c->qk_nope, c->v_dim, c->kv_lora);
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.linear_gate", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.gate", l);
        ok = ok && SpGc4EmitLinear(&w, ckpt, s1, d1, heads * c->v_dim, H, h0 * c->v_dim, lh * c->v_dim, 0u, H, SpHy4fIsFp8(ckpt, s1));
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.o_proj", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.out", l);
        ok = ok && SpGc4EmitLinear(&w, ckpt, s1, d1, H, heads * c->v_dim, 0u, H, h0 * c->v_dim, lh * c->v_dim, SpHy4fIsFp8(ckpt, s1));
        snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.learnable_sink_param", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.sinks", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, heads, 0u, heads, 0u);
        if (is_sparse)
        {
            snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.compressed_indexer.query_projection", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.index_q", l);
            ok = ok && SpGc4EmitLinear(&w, ckpt, s1, d1, c->idx_heads * c->idx_dim, c->q_lora, 0u, c->idx_heads * c->idx_dim, 0u, c->q_lora, SpHy4fIsFp8(ckpt, s1));
            snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.compressed_indexer.token_key_projection", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.index_k", l);
            ok = ok && SpGc4EmitLinear(&w, ckpt, s1, d1, c->idx_dim, H, 0u, c->idx_dim, 0u, H, SpHy4fIsFp8(ckpt, s1));
            snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.compressed_indexer.token_key_norm.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.index_tok_norm", l);
            ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, c->idx_dim, 1u, 0u, c->idx_dim, true);
            snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.compressed_indexer.key_norm.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.index_k_norm", l);
            ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
            snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.compressed_indexer.key_value_projection.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.index_k_val", l);
            ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->idx_dim * c->idx_dim, 0u, c->idx_dim * c->idx_dim, 0u);
            snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.compressed_indexer.key_gate_projection.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.index_k_gate", l);
            ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->idx_dim * c->idx_dim, 0u, c->idx_dim * c->idx_dim, 0u);
            snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.compressed_indexer.intra_group_ape", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.index_ape", l);
            ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->idx_kpool * c->idx_dim, 0u, c->idx_kpool * c->idx_dim, 0u);
            snprintf(s1, sizeof(s1), "%slayers.%u.self_attn.compressed_indexer.head_weight_projection.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.index_weights", l);
            ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, c->idx_heads, H, 0u, c->idx_heads, false);
        }
        if (l < c->dense_layers)
        {
            snprintf(s1, sizeof(s1), "%slayers.%u.mlp.gate_proj.weight", pfx, l);
            snprintf(s2, sizeof(s2), "%slayers.%u.mlp.up_proj.weight", pfx, l);
            snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
            ok = ok && SpGc4EmitBf16GateUp(&w, ckpt, s1, s2, d1, c->dense_inter, H, rank * ffn_rows, ffn_rows);
            snprintf(s1, sizeof(s1), "%slayers.%u.mlp.down_proj.weight", pfx, l);
            snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
            ok = ok && SpR1EmitBf16Cols(&w, ckpt, s1, d1, H, c->dense_inter, rank * ffn_rows, ffn_rows);
        }
        else
        {
            snprintf(s1, sizeof(s1), "%slayers.%u.mlp.gate.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.router", l);
            ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, c->experts, H, 0u, c->experts, false);
            snprintf(s1, sizeof(s1), "%slayers.%u.mlp.gate.e_score_correction_bias", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.router_bias", l);
            ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
            snprintf(s1, sizeof(s1), "%slayers.%u.mlp.routed_expert_down_proj.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.moe_down_proj", l);
            ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, c->moe_hidden, H, 0u, c->moe_hidden, false);
            snprintf(s1, sizeof(s1), "%slayers.%u.mlp.routed_expert_up_proj.weight", pfx, l); snprintf(d1, sizeof(d1), "layers.%u.moe_up_proj", l);
            ok = ok && SpR1EmitBf16Rows(&w, ckpt, s1, d1, H, c->moe_hidden, 0u, H, false);
            ok = ok && SpHy4fEmitFusedMoe(&w, ckpt, pfx, l, c->experts, exp0, loc_e, c->moe_hidden, c->moe_inter);
            snprintf(s1, sizeof(s1), "%slayers.%u.mlp.shared_experts.gate_proj.weight", pfx, l);
            snprintf(s2, sizeof(s2), "%slayers.%u.mlp.shared_experts.up_proj.weight", pfx, l);
            snprintf(d1, sizeof(d1), "layers.%u.shared_gate_up", l);
            ok = ok && SpGc4EmitBf16GateUp(&w, ckpt, s1, s2, d1, c->moe_inter, H, rank * sh_rows, sh_rows);
            snprintf(s1, sizeof(s1), "%slayers.%u.mlp.shared_experts.down_proj.weight", pfx, l);
            snprintf(d1, sizeof(d1), "layers.%u.shared_down", l);
            ok = ok && SpR1EmitBf16Cols(&w, ckpt, s1, d1, H, c->moe_inter, rank * sh_rows, sh_rows);
        }
        if (ok && eslot < 4u)
            ok = SpHy4fEmitEngram(&w, ckpt, c, pfx, l, eslot, rank, tp, comp_vocab, &erows[eslot]);
    }
    snprintf(cfg, sizeof(cfg),
        "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab_rows\":%u,\"experts\":%u,\"local_experts\":%u,"
        "\"expert_first\":%u,\"top_k\":%u,\"ffn_rows\":%u,\"shared_rows\":%u,\"engram_pad_compressed\":%u,"
        "\"engram_table_rows_0\":%u,\"engram_table_rows_1\":%u,\"engram_table_rows_2\":%u,\"engram_table_rows_3\":%u}",
        tp, rank, H, c->layers, vr, c->experts, loc_e, exp0, c->top_k, ffn_rows, sh_rows, pad_comp,
        erows[0], erows[1], erows[2], erows[3]);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, is_fp8 ? "fp8" : "bf16");
    free(w.entries);
    return ok;
}

static int SpCmdPackHy4Flash(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "hy4-flash";
    const char *pfx = "model.", *head_name = "lm_head.weight";
    uint32_t tp = 16u;
    int32_t single_rank = -1;
    int i;
    SpHy4fCfg cfg;
    SpCheckpoint ckpt;
    char probe[SP_NAME_CAP];
    bool is_fp8 = false, ok = true, aok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &single_rank);
        else { fprintf(stderr, "sparkpipe_pack pack-hy4-flash: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || !source_dir || !out_dir || (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || !SpIsSafeName(pack_name) ||
        single_rank >= (int32_t)tp)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-hy4-flash --source <dir> --out <dir> [--tp 1|2|4|8|16] [--rank R] [--name <prefix>]\n");
        return 2;
    }
    if (!SpHy4fParseConfig(source_dir, &cfg))
    {
        fprintf(stderr, "sparkpipe_pack pack-hy4-flash: could not parse %s/config.json\n", source_dir);
        return 1;
    }
    if ((cfg.vocab % tp) != 0u || (cfg.heads % tp) != 0u || (cfg.swa_heads % tp) != 0u ||
        (cfg.dense_inter % tp) != 0u ||
        (cfg.dense_layers < cfg.layers && ((cfg.moe_inter % tp) != 0u || (cfg.experts % tp) != 0u)) ||
        (cfg.engram_layer_count > 0u && ((2u * cfg.engram_heads_per_order) % tp) != 0u))
    {
        fprintf(stderr, "sparkpipe_pack pack-hy4-flash: config dimensions do not divide evenly by tp=%u\n", tp);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt) || !SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    if (SpFindTensor(&ckpt, "language_model.model.embed_tokens.weight") != 0) pfx = "language_model.model.";
    else if (SpFindTensor(&ckpt, "model.language_model.embed_tokens.weight") != 0) pfx = "model.language_model.";
    if (SpFindTensor(&ckpt, "language_model.lm_head.weight") != 0) head_name = "language_model.lm_head.weight";
    snprintf(probe, sizeof(probe), "%slayers.%u.self_attn.q_b_proj", pfx, cfg.layers > 1u ? 1u : 0u);
    is_fp8 = SpHy4fIsFp8(&ckpt, probe);
    if (single_rank >= 0) ok = SpHy4fPackRank(&ckpt, &cfg, pfx, head_name, out_dir, pack_name, tp, (uint32_t)single_rank, is_fp8);
    else for (uint32_t r = 0u; ok && r < tp; ++r) ok = SpHy4fPackRank(&ckpt, &cfg, pfx, head_name, out_dir, pack_name, tp, r, is_fp8);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
