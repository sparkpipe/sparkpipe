#pragma once

typedef struct SpQwen4Cfg
{
    const char *pfx;
    uint32_t hidden, layers, vocab, full_period, full_phase, heads, kv_heads, head_dim;
    uint32_t gdn_key_heads, gdn_value_heads, gdn_key_dim, gdn_value_dim, dense_inter;
    uint32_t experts, top_k, moe_inter, shared_inter, hc_streams, hc_lowrank;
    uint32_t index_heads, index_dim, index_budget, index_ratio;
    uint32_t ple_layer, ple_eos, ple_shards, ple_shard_rows, ple_head_dim, ple_conv, lin_codec;
    bool has_hc, has_moe, is_fp8, has_indexer, has_ple, ple_fp8, nvfp4_experts, fp8_experts, fused_experts;
} SpQwen4Cfg;

#define SpQ4Find SpNeedTensor

static const uint8_t *SpQ4TypedRaw(const SpCheckpoint *ckpt, const char *name, SpSrcDtype want, uint64_t expected)
{
    const SpTensorMeta *tm = SpNeedTensor(ckpt, name);
    const size_t w = tm != 0 ? SpSrcDtypeWidth(want) : 0u;
    if (tm == 0 || tm->dtype != want || w == 0u || SpR1Elems(tm) > UINT64_MAX / w || SpR1Elems(tm) * w != expected) return 0;
    return SpRawBytes(ckpt, tm, expected);
}

static bool SpQ4JsonU32(const SparkJsonDocument *doc, int32_t obj, const char *key, uint32_t *out, uint32_t def, bool req)
{
    const int32_t tok = obj >= 0 ? SparkJsonFindObjectMember(doc, obj, key) : -1;
    const bool is_null = tok >= 0 && doc->tokens[tok].type == SPARK_JSON_TOKEN_PRIMITIVE &&
        (size_t)(doc->tokens[tok].end - doc->tokens[tok].start) == sizeof("null") - 1u &&
        memcmp(doc->text + doc->tokens[tok].start, "null", sizeof("null") - 1u) == 0;
    uint64_t u = 0u;
    if (tok >= 0 && !is_null)
    {
        if (SparkJsonGetUInt64(doc, tok, &u) != SPARK_STATUS_OK || u > UINT32_MAX) return false;
        *out = (uint32_t)u;
        return true;
    }
    if (req) { fprintf(stderr, "sparkpipe_pack pack-qwen4: missing config key %s\n", key); return false; }
    *out = def;
    return true;
}

static bool SpQ4LoadCfg(const char *source_dir, const SpCheckpoint *ckpt, SpQwen4Cfg *c)
{
    SparkJsonDocument doc;
    char path[SP_PATH_CAP], probe[SP_NAME_CAP];
    int32_t root, tc, tok;
    const SpTensorMeta *tm;
    uint32_t l;
    memset(c, 0, sizeof(*c));
    SparkJsonDocumentReset(&doc);
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) { fprintf(stderr, "sparkpipe_pack pack-qwen4: failed to read %s\n", path); return false; }
    root = SparkJsonGetRootToken(&doc);
    tc = SparkJsonFindObjectMember(&doc, root, "text_config");
    if (tc < 0) tc = root;
    if (!SpQ4JsonU32(&doc, tc, "hidden_size", &c->hidden, 0u, true) || !SpQ4JsonU32(&doc, tc, "num_hidden_layers", &c->layers, 0u, true) ||
        !SpQ4JsonU32(&doc, tc, "vocab_size", &c->vocab, 0u, true) || !SpQ4JsonU32(&doc, tc, "num_attention_heads", &c->heads, 0u, true) ||
        !SpQ4JsonU32(&doc, tc, "num_key_value_heads", &c->kv_heads, 0u, true) || !SpQ4JsonU32(&doc, tc, "head_dim", &c->head_dim, 256u, false) ||
        !SpQ4JsonU32(&doc, tc, "full_attention_interval", &c->full_period, 4u, false) ||
        !SpQ4JsonU32(&doc, tc, "linear_num_key_heads", &c->gdn_key_heads, 16u, false) ||
        !SpQ4JsonU32(&doc, tc, "linear_num_value_heads", &c->gdn_value_heads, 32u, false) ||
        !SpQ4JsonU32(&doc, tc, "linear_key_head_dim", &c->gdn_key_dim, 128u, false) ||
        !SpQ4JsonU32(&doc, tc, "linear_value_head_dim", &c->gdn_value_dim, 128u, false) ||
        !SpQ4JsonU32(&doc, tc, "intermediate_size", &c->dense_inter, 0u, false) ||
        !SpQ4JsonU32(&doc, tc, "num_experts", &c->experts, 0u, false) || !SpQ4JsonU32(&doc, tc, "num_experts_per_tok", &c->top_k, 0u, false) ||
        !SpQ4JsonU32(&doc, tc, "moe_intermediate_size", &c->moe_inter, 0u, false) ||
        !SpQ4JsonU32(&doc, tc, "shared_expert_intermediate_size", &c->shared_inter, 0u, false) ||
        !SpQ4JsonU32(&doc, tc, "index_topk", &c->index_budget, 2048u, false) || !SpQ4JsonU32(&doc, tc, "index_compress_ratio", &c->index_ratio, 4u, false) ||
        c->hidden == 0u || (c->hidden % 16u) != 0u || c->layers == 0u || c->vocab == 0u || c->heads == 0u || c->kv_heads == 0u ||
        c->head_dim == 0u || c->full_period == 0u || c->gdn_key_heads == 0u || c->gdn_value_heads == 0u ||
        c->gdn_key_dim == 0u || c->gdn_value_dim == 0u || c->index_budget == 0u || c->index_ratio == 0u)
    {
        SparkJsonDocumentDestroy(&doc);
        return false;
    }
    c->has_moe = (c->experts > 0u);
    if (c->has_moe ? (c->top_k == 0u || c->top_k > c->experts || c->moe_inter == 0u || (c->moe_inter % 16u) != 0u || c->shared_inter == 0u) : (c->dense_inter == 0u))
    {
        SparkJsonDocumentDestroy(&doc);
        return false;
    }
    c->full_phase = c->full_period - 1u;
    tok = SparkJsonFindObjectMember(&doc, tc, "layer_types");
    if (tok >= 0)
    {
        const uint32_t cnt = SparkJsonGetArrayElementCount(&doc, tok);
        for (l = 0u; l < cnt; ++l)
            if (SparkJsonStringEquals(&doc, SparkJsonGetArrayElement(&doc, tok, l), "full_attention")) { c->full_phase = l % c->full_period; break; }
    }
    c->ple_eos = 248044u;
    tok = SparkJsonFindObjectMember(&doc, tc, "eos_token_id");
    if (tok < 0) tok = SparkJsonFindObjectMember(&doc, root, "eos_token_id");
    if (tok >= 0 && SparkJsonGetUInt32(&doc, tok, &c->ple_eos) != SPARK_STATUS_OK && SparkJsonGetArrayElementCount(&doc, tok) > 0u)
        (void)SparkJsonGetUInt32(&doc, SparkJsonGetArrayElement(&doc, tok, 0u), &c->ple_eos);
    SparkJsonDocumentDestroy(&doc);

    c->pfx = SpFindTensor(ckpt, "model.language_model.embed_tokens.weight") != 0 ? "model.language_model." : "model.";
    snprintf(probe, sizeof(probe), "%shyper_connection_mixer.input_mix_weight_down.weight", c->pfx);
    tm = SpFindTensor(ckpt, probe);
    if (tm != 0)
    {
        if (tm->ndim != 2u || tm->shape[0] == 0u || tm->shape[0] > UINT32_MAX ||
            tm->shape[1] == 0u || (tm->shape[1] % c->hidden) != 0u || (tm->shape[1] / c->hidden) > UINT32_MAX) return false;
        c->has_hc = true;
        c->hc_lowrank = (uint32_t)tm->shape[0];
        c->hc_streams = (uint32_t)(tm->shape[1] / c->hidden);
    }
    else
    {
        c->has_hc = false;
        c->hc_lowrank = 0u;
        c->hc_streams = 1u;
    }

    snprintf(probe, sizeof(probe), "%slayers.%u.self_attn.indexer.index_qk_proj.weight", c->pfx, c->full_phase);
    tm = SpFindTensor(ckpt, probe);
    if (tm != 0 && tm->ndim == 2u)
    {
        char nprobe[SP_NAME_CAP];
        const SpTensorMeta *qn;
        snprintf(nprobe, sizeof(nprobe), "%slayers.%u.self_attn.indexer.q_layernorm.weight", c->pfx, c->full_phase);
        qn = SpQ4Find(ckpt, nprobe);
        if (qn == 0 || qn->ndim != 1u || qn->shape[0] == 0u || qn->shape[0] > UINT32_MAX ||
            tm->shape[0] < 2ull * qn->shape[0] || (tm->shape[0] % qn->shape[0]) != 0u || (tm->shape[0] / qn->shape[0]) - 1u > UINT32_MAX)
            return false;
        c->has_indexer = true; c->index_dim = (uint32_t)qn->shape[0]; c->index_heads = (uint32_t)(tm->shape[0] / c->index_dim) - 1u;
    }
    for (l = 0u; l < c->layers; ++l)
    {
        snprintf(probe, sizeof(probe), "%slayers.%u.ple.key_proj.weight", c->pfx, l);
        if (SpFindTensor(ckpt, probe) != 0)
        {
            const SpTensorMeta *s0, *cv;
            uint32_t s = 0u;
            c->has_ple = true; c->ple_layer = l;
            snprintf(probe, sizeof(probe), "%slayers.%u.ple.conv1d.weight", c->pfx, l);
            cv = SpQ4Find(ckpt, probe);
            snprintf(probe, sizeof(probe), "%slayers.%u.ple.ple_embedding.ngram_embedding.shard_0.weight", c->pfx, l);
            s0 = SpQ4Find(ckpt, probe);
            if (cv == 0 || cv->ndim < 2u || cv->shape[cv->ndim - 1u] == 0u || cv->shape[cv->ndim - 1u] > UINT32_MAX ||
                s0 == 0 || s0->ndim != 2u || s0->shape[0] == 0u || s0->shape[0] > UINT32_MAX || s0->shape[1] == 0u || s0->shape[1] > UINT32_MAX)
                return false;
            c->ple_conv = (uint32_t)cv->shape[cv->ndim - 1u];
            c->ple_shard_rows = (uint32_t)s0->shape[0]; c->ple_head_dim = (uint32_t)s0->shape[1];
            c->ple_fp8 = (s0->dtype == SP_DTYPE_F8_E4M3);
            for (s = 0u; s < 512u; ++s)
            {
                snprintf(probe, sizeof(probe), "%slayers.%u.ple.ple_embedding.ngram_embedding.shard_%u.weight", c->pfx, l, s);
                if (SpFindTensor(ckpt, probe) == 0) break;
            }
            if (s == 0u) return false;
            c->ple_shards = s;
            break;
        }
    }
    if (c->has_moe) {
        snprintf(probe, sizeof(probe), "%slayers.0.mlp.experts.0.gate_proj.weight", c->pfx);
        tm = SpFindTensor(ckpt, probe);
        if (tm != 0) { c->nvfp4_experts = (tm->dtype == SP_DTYPE_U8); c->fp8_experts = (tm->dtype == SP_DTYPE_F8_E4M3); c->fused_experts = false; }
        else {
            snprintf(probe, sizeof(probe), "%slayers.0.mlp.experts.gate_up_proj", c->pfx);
            if (SpQ4Find(ckpt, probe) == 0) return false;
            c->nvfp4_experts = false; c->fp8_experts = false; c->fused_experts = true;
        }
    } else {
        snprintf(probe, sizeof(probe), "%slayers.0.mlp.gate_proj.weight", c->pfx);
        tm = SpQ4Find(ckpt, probe);
        if (tm == 0) return false;
        c->is_fp8 = (tm->dtype == SP_DTYPE_F8_E4M3);
        c->lin_codec = c->is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
    }
    return true;
}

static bool SpQ4EmitF32(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst, uint32_t off, uint32_t cnt, float add)
{
    const SpTensorMeta *tm = SpQ4Find(ckpt, src);
    const uint64_t elems = SpR1Elems(tm);
    const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, elems, false);
    float *buf;
    uint32_t i, shape[1] = { cnt };
    bool ok;
    if (raw == 0 || off > elems || cnt > elems - off || (buf = (float *)malloc((size_t)cnt * sizeof(float))) == 0) return false;
    for (i = 0u; i < cnt; ++i) buf[i] = add + SpLoadElementF32(raw, tm->dtype, (size_t)(off + i));
    ok = SpWriterAppendEntry(w, dst, "f32", shape, 1u, buf, (size_t)cnt * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpQ4EmitRaw2(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst, const char *kind, uint32_t d0, uint32_t d1, uint32_t eb)
{
    const uint32_t shape[2] = { d0, d1 };
    const uint64_t bytes = (uint64_t)d0 * (d1 != 0u ? d1 : 1u) * eb;
    const SpSrcDtype want = strcmp(kind, "bf16") == 0 ? SP_DTYPE_BF16 : (strcmp(kind, "i64") == 0 ? SP_DTYPE_I64 : SP_DTYPE_F8_E4M3);
    const uint8_t *raw = SpQ4TypedRaw(ckpt, src, want, bytes);
    return raw != 0 && SpWriterAppendEntry(w, dst, kind, shape, d1 != 0u ? 2u : 1u, raw, (size_t)bytes, false, 0.0f);
}

static bool SpQ4EmitBf16ColPadQ(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t rows, uint32_t tot_cols, uint32_t col0, uint32_t real_cols, uint32_t dst_cols, uint32_t codec)
{
    const uint8_t *sp = SpQ4TypedRaw(ckpt, src, SP_DTYPE_BF16, (uint64_t)rows * tot_cols * sizeof(uint16_t));
    uint16_t *dp; uint32_t r; bool ok;
    if (sp == 0 || col0 > tot_cols || real_cols > tot_cols - col0 || real_cols > dst_cols ||
        (dp = (uint16_t *)calloc((size_t)rows * dst_cols, sizeof(uint16_t))) == 0) return false;
    for (r = 0u; r < rows; ++r)
        memcpy(dp + (size_t)r * dst_cols, sp + ((size_t)r * tot_cols + col0) * sizeof(uint16_t), (size_t)real_cols * sizeof(uint16_t));
    ok = SpEmitQuantBf16(w, dst, dp, 1u, rows, dst_cols, codec, false);
    free(dp); return ok;
}

static bool SpQ4EmitBf16ColPad(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t rows, uint32_t tot_cols, uint32_t col0, uint32_t real_cols, uint32_t dst_cols)
{ return SpQ4EmitBf16ColPadQ(w, ckpt, src, dst, rows, tot_cols, col0, real_cols, dst_cols, SPARK_WEIGHT_CODEC_BF16); }

static bool SpQ4EmitAttnQkv(SpRankWriter *w, const SpCheckpoint *ckpt, const SpQwen4Cfg *c, uint32_t l, uint32_t rank, uint32_t tp)
{
    char nq[SP_NAME_CAP], nk[SP_NAME_CAP], nv[SP_NAME_CAP], dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t H = c->hidden, q_r = 2u * c->heads * c->head_dim, kv_r = c->kv_heads * c->head_dim;
    const uint32_t tot = q_r + 2u * kv_r, loc = tot / tp, r0 = rank * loc, r1 = r0 + loc, sh[2] = { loc, H };
    if ((tot % tp) != 0u) return false;
    snprintf(dst, sizeof(dst), "layers.%u.attn_qkv", l);
    if (c->is_fp8)
    {
        const uint32_t sc_c = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
        uint8_t *wb = (uint8_t *)malloc((size_t)loc * H);
        float *sb = (float *)malloc((size_t)loc * sc_c * sizeof(float));
        char sq[SP_NAME_CAP], sk[SP_NAME_CAP], sv[SP_NAME_CAP], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t off = 0u, sh_s[2] = { loc, sc_c };
        bool ok = (wb != 0 && sb != 0);
        snprintf(nq, sizeof(nq), "%slayers.%u.self_attn.q_proj.weight", c->pfx, l);
        snprintf(sq, sizeof(sq), "%slayers.%u.self_attn.q_proj.weight_scale_inv", c->pfx, l);
        snprintf(nk, sizeof(nk), "%slayers.%u.self_attn.k_proj.weight", c->pfx, l);
        snprintf(sk, sizeof(sk), "%slayers.%u.self_attn.k_proj.weight_scale_inv", c->pfx, l);
        snprintf(nv, sizeof(nv), "%slayers.%u.self_attn.v_proj.weight", c->pfx, l);
        snprintf(sv, sizeof(sv), "%slayers.%u.self_attn.v_proj.weight_scale_inv", c->pfx, l);
        snprintf(dsc, sizeof(dsc), "layers.%u.attn_qkv.scale", l);
        if (ok && r0 < q_r)
        {
            const uint32_t n = (r1 < q_r ? r1 : q_r) - r0;
            ok = SpE55CopyFp8Slice(ckpt, nq, sq, q_r, H, r0, n, 0u, H, wb + (size_t)off * H, sb + (size_t)off * sc_c);
            off += n;
        }
        if (ok && r1 > q_r && r0 < q_r + kv_r)
        {
            const uint32_t lo = r0 > q_r ? r0 - q_r : 0u, n = (r1 < q_r + kv_r ? r1 : q_r + kv_r) - q_r - lo;
            ok = SpE55CopyFp8Slice(ckpt, nk, sk, kv_r, H, lo, n, 0u, H, wb + (size_t)off * H, sb + (size_t)off * sc_c);
            off += n;
        }
        if (ok && r1 > q_r + kv_r)
        {
            const uint32_t lo = r0 > q_r + kv_r ? r0 - (q_r + kv_r) : 0u, n = r1 - (q_r + kv_r) - lo;
            ok = SpE55CopyFp8Slice(ckpt, nv, sv, kv_r, H, lo, n, 0u, H, wb + (size_t)off * H, sb + (size_t)off * sc_c);
            off += n;
        }
        ok = ok && off == loc && SpWriterAppendEntry(w, dst, "fp8_e4m3", sh, 2u, wb, (size_t)loc * H, false, 0.0f) &&
             SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, sb, (size_t)loc * sc_c * sizeof(float), false, 0.0f);
        free(wb); free(sb);
        return ok;
    }
    {
        const size_t rb = (size_t)H * sizeof(uint16_t);
        const uint8_t *rq, *rk, *rv;
        const void *chunks[3];
        size_t sizes[3], nc = 0u;
        snprintf(nq, sizeof(nq), "%slayers.%u.self_attn.q_proj.weight", c->pfx, l);
        snprintf(nk, sizeof(nk), "%slayers.%u.self_attn.k_proj.weight", c->pfx, l);
        snprintf(nv, sizeof(nv), "%slayers.%u.self_attn.v_proj.weight", c->pfx, l);
        rq = SpQ4TypedRaw(ckpt, nq, SP_DTYPE_BF16, (uint64_t)q_r * rb);
        rk = SpQ4TypedRaw(ckpt, nk, SP_DTYPE_BF16, (uint64_t)kv_r * rb);
        rv = SpQ4TypedRaw(ckpt, nv, SP_DTYPE_BF16, (uint64_t)kv_r * rb);
        if (rq == 0 || rk == 0 || rv == 0) return false;
        if (r0 < q_r) { chunks[nc] = rq + (size_t)r0 * rb; sizes[nc++] = (size_t)((r1 < q_r ? r1 : q_r) - r0) * rb; }
        if (r1 > q_r && r0 < q_r + kv_r)
        {
            const uint32_t lo = r0 > q_r ? r0 - q_r : 0u, hi = (r1 < q_r + kv_r ? r1 : q_r + kv_r) - q_r;
            chunks[nc] = rk + (size_t)lo * rb; sizes[nc++] = (size_t)(hi - lo) * rb;
        }
        if (r1 > q_r + kv_r)
        {
            const uint32_t lo = r0 > q_r + kv_r ? r0 - (q_r + kv_r) : 0u;
            chunks[nc] = rv + (size_t)lo * rb; sizes[nc++] = (size_t)(r1 - (q_r + kv_r) - lo) * rb;
        }
        if (c->lin_codec == SPARK_WEIGHT_CODEC_BF16 || c->has_moe) return SpWriterAppendChunks(w, dst, "bf16", sh, 2u, chunks, sizes, nc);
        uint16_t *bf = (uint16_t *)malloc((size_t)loc * rb); size_t off = 0u; bool ok = bf != 0;
        for (size_t ci = 0u; ok && ci < nc; ++ci) { memcpy((uint8_t *)bf + off, chunks[ci], sizes[ci]); off += sizes[ci]; }
        ok = ok && SpEmitQuantBf16(w, dst, bf, 1u, loc, H, c->lin_codec, false);
        free(bf); return ok;
    }
}

static bool SpQ4EmitGdn(SpRankWriter *w, const SpCheckpoint *ckpt, const SpQwen4Cfg *c, uint32_t l, uint32_t rank, uint32_t tp)
{
    char s0[SP_NAME_CAP], s1[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t H = c->hidden, tot_qk = c->gdn_key_heads * c->gdn_key_dim, tot_v = c->gdn_value_heads * c->gdn_value_dim;
    const uint32_t gh = c->gdn_value_heads / tp, gqk = tot_qk / tp, gv = tot_v / tp, ch = 2u * gqk + gv;
    const size_t rb = (size_t)H * sizeof(uint16_t), cb = 4u * sizeof(uint16_t);
    const uint8_t *rbp, *rap, *rc;
    const void *chunks[4];
    size_t sizes[4];
    uint32_t sh[2];
    if (c->is_fp8)
    {
        const uint32_t out_r = ch + gv, sc_c = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
        uint8_t *wb = (uint8_t *)malloc((size_t)out_r * H);
        float *sb = (float *)malloc((size_t)out_r * sc_c * sizeof(float));
        char sqs[SP_NAME_CAP], szs[SP_NAME_CAP], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t sh_s[2] = { out_r, sc_c };
        bool ok = (wb != 0 && sb != 0);
        snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.in_proj_qkv.weight", c->pfx, l);
        snprintf(sqs, sizeof(sqs), "%slayers.%u.linear_attn.in_proj_qkv.weight_scale_inv", c->pfx, l);
        snprintf(s1, sizeof(s1), "%slayers.%u.linear_attn.in_proj_z.weight", c->pfx, l);
        snprintf(szs, sizeof(szs), "%slayers.%u.linear_attn.in_proj_z.weight_scale_inv", c->pfx, l);
        snprintf(d, sizeof(d), "layers.%u.gdn_qkvz", l);
        snprintf(dsc, sizeof(dsc), "layers.%u.gdn_qkvz.scale", l);
        sh[0] = out_r; sh[1] = H;
        ok = ok &&
             SpE55CopyFp8Slice(ckpt, s0, sqs, 2u * tot_qk + tot_v, H, rank * gqk, gqk, 0u, H, wb, sb) &&
             SpE55CopyFp8Slice(ckpt, s0, sqs, 2u * tot_qk + tot_v, H, tot_qk + rank * gqk, gqk, 0u, H, wb + (size_t)gqk * H, sb + (size_t)gqk * sc_c) &&
             SpE55CopyFp8Slice(ckpt, s0, sqs, 2u * tot_qk + tot_v, H, 2u * tot_qk + rank * gv, gv, 0u, H, wb + (size_t)(2u * gqk) * H, sb + (size_t)(2u * gqk) * sc_c) &&
             SpE55CopyFp8Slice(ckpt, s1, szs, tot_v, H, rank * gv, gv, 0u, H, wb + (size_t)ch * H, sb + (size_t)ch * sc_c) &&
             SpWriterAppendEntry(w, d, "fp8_e4m3", sh, 2u, wb, (size_t)out_r * H, false, 0.0f) &&
             SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, sb, (size_t)out_r * sc_c * sizeof(float), false, 0.0f);
        free(wb); free(sb);
        if (!ok) return false;
        snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.out_proj", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.gdn_out", l);
        if (!SpE55EmitFp8(w, ckpt, s0, d, H, tot_v, 0u, H, rank * gv, gv)) return false;
    }
    else
    {
        const uint8_t *rqkv, *rz;
        snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.in_proj_qkv.weight", c->pfx, l);
        snprintf(s1, sizeof(s1), "%slayers.%u.linear_attn.in_proj_z.weight", c->pfx, l);
        rqkv = SpQ4TypedRaw(ckpt, s0, SP_DTYPE_BF16, (uint64_t)(2u * tot_qk + tot_v) * rb);
        rz = SpQ4TypedRaw(ckpt, s1, SP_DTYPE_BF16, (uint64_t)tot_v * rb);
        if (rqkv == 0 || rz == 0) return false;
        chunks[0] = rqkv + (size_t)(rank * gqk) * rb; sizes[0] = (size_t)gqk * rb;
        chunks[1] = rqkv + (size_t)(tot_qk + rank * gqk) * rb; sizes[1] = (size_t)gqk * rb;
        chunks[2] = rqkv + (size_t)(2u * tot_qk + rank * gv) * rb; sizes[2] = (size_t)gv * rb;
        chunks[3] = rz + (size_t)(rank * gv) * rb; sizes[3] = (size_t)gv * rb;
        snprintf(d, sizeof(d), "layers.%u.gdn_qkvz", l); sh[0] = ch + gv; sh[1] = H;
        if (c->lin_codec == SPARK_WEIGHT_CODEC_BF16 || c->has_moe) { if (!SpWriterAppendChunks(w, d, "bf16", sh, 2u, chunks, sizes, 4u)) return false; }
        else {
            uint16_t *bf = (uint16_t *)malloc((size_t)(ch + gv) * rb); size_t off = 0u; bool ok = bf != 0;
            for (size_t ci = 0u; ok && ci < 4u; ++ci) { memcpy((uint8_t *)bf + off, chunks[ci], sizes[ci]); off += sizes[ci]; }
            ok = ok && SpEmitQuantBf16(w, d, bf, 1u, ch + gv, H, c->lin_codec, false);
            free(bf); if (!ok) return false;
        }
        snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.out_proj.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.gdn_out", l);
        if (!SpQ4EmitBf16ColPadQ(w, ckpt, s0, d, H, tot_v, rank * gv, gv, gv, c->has_moe ? SPARK_WEIGHT_CODEC_BF16 : c->lin_codec)) return false;
    }

    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.in_proj_b.weight", c->pfx, l);
    snprintf(s1, sizeof(s1), "%slayers.%u.linear_attn.in_proj_a.weight", c->pfx, l);
    rbp = SpQ4TypedRaw(ckpt, s0, SP_DTYPE_BF16, (uint64_t)c->gdn_value_heads * rb);
    rap = SpQ4TypedRaw(ckpt, s1, SP_DTYPE_BF16, (uint64_t)c->gdn_value_heads * rb);
    if (rbp == 0 || rap == 0) return false;
    chunks[0] = rbp + (size_t)(rank * gh) * rb; sizes[0] = (size_t)gh * rb;
    chunks[1] = rap + (size_t)(rank * gh) * rb; sizes[1] = (size_t)gh * rb;
    snprintf(d, sizeof(d), "layers.%u.gdn_ba", l); sh[0] = 2u * gh; sh[1] = H;
    if (!SpWriterAppendChunks(w, d, "bf16", sh, 2u, chunks, sizes, 2u)) return false;

    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.conv1d.weight", c->pfx, l);
    rc = SpQ4TypedRaw(ckpt, s0, SP_DTYPE_BF16, (uint64_t)(2u * tot_qk + tot_v) * cb);
    if (rc == 0) return false;
    chunks[0] = rc + (size_t)(rank * gqk) * cb; sizes[0] = (size_t)gqk * cb;
    chunks[1] = rc + (size_t)(tot_qk + rank * gqk) * cb; sizes[1] = (size_t)gqk * cb;
    chunks[2] = rc + (size_t)(2u * tot_qk + rank * gv) * cb; sizes[2] = (size_t)gv * cb;
    snprintf(d, sizeof(d), "layers.%u.gdn_conv", l); sh[0] = ch; sh[1] = 4u;
    if (!SpWriterAppendChunks(w, d, "bf16", sh, 2u, chunks, sizes, 3u)) return false;

    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.norm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.gdn_norm", l);
    if (!SpR1EmitBf16Rows(w, ckpt, s0, d, c->gdn_value_dim, 1u, 0u, c->gdn_value_dim, true)) return false;
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.A_log", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.gdn_a_log", l);
    if (!SpQ4EmitF32(w, ckpt, s0, d, rank * gh, gh, 0.0f)) return false;
    snprintf(s0, sizeof(s0), "%slayers.%u.linear_attn.dt_bias", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.gdn_dt_bias", l);
    return SpQ4EmitF32(w, ckpt, s0, d, rank * gh, gh, 0.0f);
}

static bool SpQ4EmitPle(SpRankWriter *w, const SpCheckpoint *ckpt, const SpQwen4Cfg *c, uint32_t rank, uint32_t tp)
{
    static const char *const kNorms[3][2] = { { "norm_key.weight", "ple_norm_key" }, { "norm_query.weight", "ple_norm_query" }, { "norm_conv.weight", "ple_norm_conv" } };
    static const char *const kI64[3][2] = { { "layer_multipliers", "ple_multipliers" }, { "ngram_heads_vocab_sizes", "ple_vocab_sizes" }, { "ngram_heads_offsets", "ple_offsets" } };
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t l = c->ple_layer, H = c->hidden, rw = c->hc_streams * H, spr = c->ple_shards / tp;
    const size_t sb = (size_t)c->ple_shard_rows * c->ple_head_dim * (c->ple_fp8 ? sizeof(uint8_t) : sizeof(uint16_t));
    const void *chunks[128];
    size_t sizes[128];
    uint32_t sh[2] = { spr * c->ple_shard_rows, c->ple_head_dim }, k;
    if ((c->ple_shards % tp) != 0u || spr == 0u || spr > 128u) return false;
    snprintf(s, sizeof(s), "%slayers.%u.ple.key_proj.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.ple_key", l);
    if (!SpQ4EmitRaw2(w, ckpt, s, d, "bf16", rw, H, 2u)) return false;
    snprintf(s, sizeof(s), "%slayers.%u.ple.value_proj.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.ple_value", l);
    if (!SpQ4EmitRaw2(w, ckpt, s, d, "bf16", H, H, 2u)) return false;
    for (k = 0u; k < 3u; ++k)
    {
        snprintf(s, sizeof(s), "%slayers.%u.ple.%s", c->pfx, l, kNorms[k][0]); snprintf(d, sizeof(d), "layers.%u.%s", l, kNorms[k][1]);
        if (!SpQ4EmitF32(w, ckpt, s, d, 0u, rw, 1.0f)) return false;
    }
    snprintf(s, sizeof(s), "%slayers.%u.ple.conv1d.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.ple_conv", l);
    if (!SpQ4EmitRaw2(w, ckpt, s, d, "bf16", rw, c->ple_conv, 2u)) return false;
    for (k = 0u; k < spr; ++k)
    {
        snprintf(s, sizeof(s), "%slayers.%u.ple.ple_embedding.ngram_embedding.shard_%u.weight", c->pfx, l, rank * spr + k);
        if ((chunks[k] = SpQ4TypedRaw(ckpt, s, c->ple_fp8 ? SP_DTYPE_F8_E4M3 : SP_DTYPE_BF16, sb)) == 0) return false;
        sizes[k] = sb;
    }
    snprintf(d, sizeof(d), "layers.%u.ple_table", l);
    if (!SpWriterAppendChunks(w, d, c->ple_fp8 ? "fp8_e4m3" : "bf16", sh, 2u, chunks, sizes, spr)) return false;
    if (c->ple_fp8)
    {
        snprintf(s, sizeof(s), "%slayers.%u.ple.ple_embedding.ngram_embedding.weight_scale", c->pfx, l);
        snprintf(d, sizeof(d), "layers.%u.ple_table_scale", l);
        if (!SpQ4EmitF32(w, ckpt, s, d, 0u, 1u, 0.0f)) return false;
    }
    for (k = 0u; k < 3u; ++k)
    {
        const SpTensorMeta *tm;
        snprintf(s, sizeof(s), "%slayers.%u.ple.ple_embedding.%s", c->pfx, l, kI64[k][0]);
        snprintf(d, sizeof(d), "layers.%u.%s", l, kI64[k][1]);
        tm = SpQ4Find(ckpt, s);
        if (tm == 0 || tm->ndim != 1u || tm->shape[0] == 0u || tm->shape[0] > UINT32_MAX ||
            !SpQ4EmitRaw2(w, ckpt, s, d, "i64", (uint32_t)tm->shape[0], 0u, 8u)) return false;
    }
    return true;
}

static bool SpQ4EmitNvfp4Proj(SpRankWriter *w, const SpCheckpoint *ckpt, const SpQwen4Cfg *c,
    uint32_t l, uint32_t e0, uint32_t le, const char *proj, const char *tag, uint32_t rows, uint32_t cols)
{
    char sw[SP_NAME_CAP], ss[SP_NAME_CAP], sg[SP_NAME_CAP], dw[SPARK_NAMED_PACK_MAX_NAME_BYTES], ds[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const size_t ow = (size_t)rows * (cols / 2u), os = (size_t)rows * (cols / 16u);
    const void **wc = (const void **)malloc((size_t)le * sizeof(void *)), **sc = (const void **)malloc((size_t)(le + 1u) * sizeof(void *));
    size_t *ws = (size_t *)malloc((size_t)le * sizeof(size_t)), *ssz = (size_t *)malloc((size_t)(le + 1u) * sizeof(size_t));
    float *gs = (float *)malloc((size_t)le * sizeof(float));
    uint32_t i, wsh[2] = { le * rows, cols }, ssh[3] = { le, rows, cols / 16u };
    bool ok = (wc != 0 && sc != 0 && ws != 0 && ssz != 0 && gs != 0 && (cols % 16u) == 0u);
    if (ok)
    {
        sc[0] = gs; ssz[0] = (size_t)le * sizeof(float);
        for (i = 0u; i < le; ++i)
        {
            const uint8_t *rw, *rs;
            const SpTensorMeta *ts;
            snprintf(sw, sizeof(sw), "%slayers.%u.mlp.experts.%u.%s.weight", c->pfx, l, e0 + i, proj);
            snprintf(ss, sizeof(ss), "%slayers.%u.mlp.experts.%u.%s.weight_scale", c->pfx, l, e0 + i, proj);
            snprintf(sg, sizeof(sg), "%slayers.%u.mlp.experts.%u.%s.weight_scale_2", c->pfx, l, e0 + i, proj);
            rw = SpQ4TypedRaw(ckpt, sw, SP_DTYPE_U8, ow);
            ts = SpQ4Find(ckpt, ss);
            rs = (ts != 0 && (ts->dtype == SP_DTYPE_F8_E4M3 || ts->dtype == SP_DTYPE_U8) && SpR1Elems(ts) == os) ? SpRawBytes(ckpt, ts, os) : 0;
            if (rw == 0 || rs == 0 || !SpLoadScalarF32(ckpt, SpQ4Find(ckpt, sg), &gs[i])) { ok = false; break; }
            wc[i] = rw; ws[i] = ow; sc[i + 1u] = rs; ssz[i + 1u] = os;
        }
    }
    if (ok)
    {
        snprintf(dw, sizeof(dw), "layers.%u.%s", l, tag); snprintf(ds, sizeof(ds), "layers.%u.%s.scale", l, tag);
        ok = SpWriterAppendChunks(w, dw, "nvfp4_e2m1", wsh, 2u, wc, ws, le) &&
             SpWriterAppendChunks(w, ds, "ue4m3_f32_global", ssh, 3u, sc, ssz, (size_t)le + 1u);
    }
    free(wc); free(ws); free(sc); free(ssz); free(gs);
    return ok;
}

static bool SpQ4EmitFp8Proj(SpRankWriter *w, const SpCheckpoint *ckpt, const SpQwen4Cfg *c, uint32_t l,
    uint32_t e0, uint32_t le, const char *proj, const char *tag, uint32_t rows, uint32_t cols)
{
    char wn[SP_NAME_CAP], sn[SP_NAME_CAP], dw[SPARK_NAMED_PACK_MAX_NAME_BYTES], ds[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t sc_c = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    const uint32_t wsh[2] = { le * rows, cols }, ssh[2] = { le * rows, sc_c };
    uint8_t *wb = (uint8_t *)malloc((size_t)le * rows * cols);
    float *sb = (float *)malloc((size_t)le * rows * sc_c * sizeof(float));
    bool ok = (wb != 0 && sb != 0);
    for (uint32_t i = 0u; ok && i < le; ++i) {
        snprintf(wn, sizeof(wn), "%slayers.%u.mlp.experts.%u.%s.weight", c->pfx, l, e0 + i, proj);
        snprintf(sn, sizeof(sn), "%slayers.%u.mlp.experts.%u.%s.weight_scale_inv", c->pfx, l, e0 + i, proj);
        ok = SpE55CopyFp8Slice(ckpt, wn, sn, rows, cols, 0u, rows, 0u, cols, wb + (size_t)i * rows * cols, sb + (size_t)i * rows * sc_c);
    }
    snprintf(dw, sizeof(dw), "layers.%u.%s", l, tag); snprintf(ds, sizeof(ds), "layers.%u.%s.scale", l, tag);
    ok = ok && SpWriterAppendEntry(w, dw, "fp8_e4m3", wsh, 2u, wb, (size_t)le * rows * cols, false, 0.0f) &&
         SpWriterAppendEntry(w, ds, "f32", ssh, 2u, sb, (size_t)le * rows * sc_c * sizeof(float), false, 0.0f);
    free(wb); free(sb);
    return ok;
}

static bool SpQ4EmitBf16Experts(SpRankWriter *w, const SpCheckpoint *ckpt, const SpQwen4Cfg *c, uint32_t l, uint32_t e0, uint32_t le)
{
    char s[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d3[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t H = c->hidden, I = c->moe_inter, shu[2] = { le * I, H }, shd[2] = { le * H, I };
    const size_t hb = (size_t)I * H * sizeof(uint16_t), db = (size_t)H * I * sizeof(uint16_t);
    const void **c1 = (const void **)malloc((size_t)le * sizeof(void *)), **c3 = (const void **)malloc((size_t)le * sizeof(void *));
    const void **c2 = (const void **)malloc((size_t)le * sizeof(void *));
    size_t *s1 = (size_t *)malloc((size_t)le * sizeof(size_t)), *s2 = (size_t *)malloc((size_t)le * sizeof(size_t));
    bool ok = (c1 != 0 && c3 != 0 && c2 != 0 && s1 != 0 && s2 != 0);
    if (ok && c->fused_experts) {
        snprintf(s, sizeof(s), "%slayers.%u.mlp.experts.gate_up_proj", c->pfx, l);
        const uint8_t *rgu = SpQ4TypedRaw(ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * 2u * hb);
        snprintf(s, sizeof(s), "%slayers.%u.mlp.experts.down_proj", c->pfx, l);
        const uint8_t *rdn = SpQ4TypedRaw(ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * db);
        if (rgu == 0 || rdn == 0) ok = false;
        else for (uint32_t i = 0u; i < le; ++i) {
            const size_t ge = (size_t)(e0 + i);
            c1[i] = rgu + ge * (2u * hb); c3[i] = rgu + ge * (2u * hb) + hb; c2[i] = rdn + ge * db; s1[i] = hb; s2[i] = db;
        }
    } else if (ok) {
        for (uint32_t i = 0u; i < le; ++i) {
            snprintf(s, sizeof(s), "%slayers.%u.mlp.experts.%u.gate_proj.weight", c->pfx, l, e0 + i); c1[i] = SpQ4TypedRaw(ckpt, s, SP_DTYPE_BF16, hb);
            snprintf(s, sizeof(s), "%slayers.%u.mlp.experts.%u.up_proj.weight", c->pfx, l, e0 + i); c3[i] = SpQ4TypedRaw(ckpt, s, SP_DTYPE_BF16, hb);
            snprintf(s, sizeof(s), "%slayers.%u.mlp.experts.%u.down_proj.weight", c->pfx, l, e0 + i); c2[i] = SpQ4TypedRaw(ckpt, s, SP_DTYPE_BF16, db);
            if (c1[i] == 0 || c3[i] == 0 || c2[i] == 0) { ok = false; break; }
            s1[i] = hb; s2[i] = db;
        }
    }
    if (ok) {
        snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l); snprintf(d3, sizeof(d3), "layers.%u.moe_w3", l); snprintf(d2, sizeof(d2), "layers.%u.moe_w2", l);
        ok = SpWriterAppendChunks(w, d1, "bf16", shu, 2u, c1, s1, le) && SpWriterAppendChunks(w, d3, "bf16", shu, 2u, c3, s1, le) &&
             SpWriterAppendChunks(w, d2, "bf16", shd, 2u, c2, s2, le);
    }
    free(c1); free(c3); free(c2); free(s1); free(s2);
    return ok;
}

static bool SpQ4EmitMoe(SpRankWriter *w, const SpCheckpoint *ckpt, const SpQwen4Cfg *c, uint32_t l, uint32_t rank, uint32_t tp, uint32_t sr)
{
    char s0[SP_NAME_CAP], s1[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t H = c->hidden, le = c->experts / tp, e0 = rank * le, real = c->shared_inter / tp, sh[2] = { 2u * sr, H };
    const size_t rb = (size_t)H * sizeof(uint16_t);
    uint8_t *zpad = 0;
    const void *chunks[4]; size_t sizes[4], nc = 0u;
    snprintf(s0, sizeof(s0), "%slayers.%u.mlp.gate.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.moe_router", l);
    if (!SpQ4EmitRaw2(w, ckpt, s0, d, "bf16", c->experts, H, 2u)) return false;
    snprintf(s0, sizeof(s0), "%slayers.%u.mlp.shared_expert_gate.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.moe_shared_gate", l);
    if (!SpQ4EmitRaw2(w, ckpt, s0, d, "bf16", 1u, H, 2u)) return false;
    snprintf(s0, sizeof(s0), "%slayers.%u.mlp.shared_expert.gate_proj.weight", c->pfx, l);
    snprintf(s1, sizeof(s1), "%slayers.%u.mlp.shared_expert.up_proj.weight", c->pfx, l);
    const uint8_t *rg = SpQ4TypedRaw(ckpt, s0, SP_DTYPE_BF16, (uint64_t)c->shared_inter * rb);
    const uint8_t *ru = SpQ4TypedRaw(ckpt, s1, SP_DTYPE_BF16, (uint64_t)c->shared_inter * rb);
    if (rg == 0 || ru == 0 || (sr > real && (zpad = (uint8_t *)calloc((size_t)(sr - real), rb)) == 0)) return false;
    chunks[nc] = rg + (size_t)(rank * real) * rb; sizes[nc++] = (size_t)real * rb;
    if (zpad != 0) { chunks[nc] = zpad; sizes[nc++] = (size_t)(sr - real) * rb; }
    chunks[nc] = ru + (size_t)(rank * real) * rb; sizes[nc++] = (size_t)real * rb;
    if (zpad != 0) { chunks[nc] = zpad; sizes[nc++] = (size_t)(sr - real) * rb; }
    snprintf(d, sizeof(d), "layers.%u.moe_shared_gate_up", l);
    bool ok = SpWriterAppendChunks(w, d, "bf16", sh, 2u, chunks, sizes, nc);
    free(zpad);
    if (!ok) return false;
    snprintf(s0, sizeof(s0), "%slayers.%u.mlp.shared_expert.down_proj.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.moe_shared_down", l);
    if (!SpQ4EmitBf16ColPad(w, ckpt, s0, d, H, c->shared_inter, rank * real, real, sr)) return false;
    if (c->nvfp4_experts)
        return SpQ4EmitNvfp4Proj(w, ckpt, c, l, e0, le, "gate_proj", "moe_w1", c->moe_inter, H) &&
               SpQ4EmitNvfp4Proj(w, ckpt, c, l, e0, le, "up_proj", "moe_w3", c->moe_inter, H) &&
               SpQ4EmitNvfp4Proj(w, ckpt, c, l, e0, le, "down_proj", "moe_w2", H, c->moe_inter);
    if (c->fp8_experts)
        return SpQ4EmitFp8Proj(w, ckpt, c, l, e0, le, "gate_proj", "moe_w1", c->moe_inter, H) &&
               SpQ4EmitFp8Proj(w, ckpt, c, l, e0, le, "up_proj", "moe_w3", c->moe_inter, H) &&
               SpQ4EmitFp8Proj(w, ckpt, c, l, e0, le, "down_proj", "moe_w2", H, c->moe_inter);
    return SpQ4EmitBf16Experts(w, ckpt, c, l, e0, le);
}

static bool SpQ4EmitDense(SpRankWriter *w, const SpCheckpoint *ckpt, const SpQwen4Cfg *c, uint32_t l, uint32_t r0, uint32_t real, uint32_t pad)
{
    char sg[SP_NAME_CAP], su[SP_NAME_CAP], sd[SP_NAME_CAP], dgu[SPARK_NAMED_PACK_MAX_NAME_BYTES], ddn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t H = c->hidden, tot = c->dense_inter;
    snprintf(dgu, sizeof(dgu), "layers.%u.ffn_gate_up", l);
    snprintf(ddn, sizeof(ddn), "layers.%u.ffn_down", l);
    if (c->is_fp8)
    {
        const uint32_t sc_h = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP, sc_p = (pad + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
        const uint32_t sc_r = (real + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
        uint8_t *wgu = (uint8_t *)calloc((size_t)2u * pad * H, 1u), *wdn = (uint8_t *)calloc((size_t)H * pad, 1u);
        uint8_t *wd_tmp = (uint8_t *)malloc((size_t)H * real);
        float *sgu = (float *)calloc((size_t)2u * pad * sc_h, sizeof(float)), *sdn = (float *)calloc((size_t)H * sc_p, sizeof(float));
        float *sd_tmp = (float *)malloc((size_t)H * sc_r * sizeof(float));
        char sgs[SP_NAME_CAP], sus[SP_NAME_CAP], sds[SP_NAME_CAP], dgus[SPARK_NAMED_PACK_MAX_NAME_BYTES], ddns[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t r, sh_gu[2] = { 2u * pad, H }, sh_gus[2] = { 2u * pad, sc_h }, sh_dn[2] = { H, pad }, sh_dns[2] = { H, sc_p };
        bool ok = (wgu != 0 && wdn != 0 && wd_tmp != 0 && sgu != 0 && sdn != 0 && sd_tmp != 0);
        snprintf(sg, sizeof(sg), "%slayers.%u.mlp.gate_proj.weight", c->pfx, l);
        snprintf(sgs, sizeof(sgs), "%slayers.%u.mlp.gate_proj.weight_scale_inv", c->pfx, l);
        snprintf(su, sizeof(su), "%slayers.%u.mlp.up_proj.weight", c->pfx, l);
        snprintf(sus, sizeof(sus), "%slayers.%u.mlp.up_proj.weight_scale_inv", c->pfx, l);
        snprintf(sd, sizeof(sd), "%slayers.%u.mlp.down_proj.weight", c->pfx, l);
        snprintf(sds, sizeof(sds), "%slayers.%u.mlp.down_proj.weight_scale_inv", c->pfx, l);
        snprintf(dgus, sizeof(dgus), "layers.%u.ffn_gate_up.scale", l);
        snprintf(ddns, sizeof(ddns), "layers.%u.ffn_down.scale", l);
        ok = ok &&
             SpE55CopyFp8Slice(ckpt, sg, sgs, tot, H, r0, real, 0u, H, wgu, sgu) &&
             SpE55CopyFp8Slice(ckpt, su, sus, tot, H, r0, real, 0u, H, wgu + (size_t)pad * H, sgu + (size_t)pad * sc_h) &&
             SpE55CopyFp8Slice(ckpt, sd, sds, H, tot, 0u, H, r0, real, wd_tmp, sd_tmp);
        if (ok)
        {
            for (r = 0u; r < H; ++r)
            {
                memcpy(wdn + (size_t)r * pad, wd_tmp + (size_t)r * real, (size_t)real);
                memcpy(sdn + (size_t)r * sc_p, sd_tmp + (size_t)r * sc_r, (size_t)sc_r * sizeof(float));
            }
            ok = SpWriterAppendEntry(w, dgu, "fp8_e4m3", sh_gu, 2u, wgu, (size_t)2u * pad * H, false, 0.0f) &&
                 SpWriterAppendEntry(w, dgus, "f32", sh_gus, 2u, sgu, (size_t)2u * pad * sc_h * sizeof(float), false, 0.0f) &&
                 SpWriterAppendEntry(w, ddn, "fp8_e4m3", sh_dn, 2u, wdn, (size_t)H * pad, false, 0.0f) &&
                 SpWriterAppendEntry(w, ddns, "f32", sh_dns, 2u, sdn, (size_t)H * sc_p * sizeof(float), false, 0.0f);
        }
        free(wgu); free(wdn); free(wd_tmp); free(sgu); free(sdn); free(sd_tmp);
        return ok;
    }
    {
        uint16_t *bgu = (uint16_t *)calloc((size_t)2u * pad * H, sizeof(uint16_t));
        bool ok = (bgu != 0);
        snprintf(sg, sizeof(sg), "%slayers.%u.mlp.gate_proj.weight", c->pfx, l);
        snprintf(su, sizeof(su), "%slayers.%u.mlp.up_proj.weight", c->pfx, l);
        snprintf(sd, sizeof(sd), "%slayers.%u.mlp.down_proj.weight", c->pfx, l);
        ok = ok && SpR1CopyBf16Rows(ckpt, sg, tot, H, r0, real, bgu) &&
             SpR1CopyBf16Rows(ckpt, su, tot, H, r0, real, bgu + (size_t)pad * H) &&
             SpEmitQuantBf16(w, dgu, bgu, 1u, 2u * pad, H, c->lin_codec, false) &&
             SpQ4EmitBf16ColPadQ(w, ckpt, sd, ddn, H, tot, r0, real, pad, c->lin_codec);
        free(bgu); return ok;
    }
}

static bool SpQ4PackRank(const SpCheckpoint *ckpt, const SpQwen4Cfg *c, const char *out_dir, const char *pack_name, uint32_t tp, uint32_t rank)
{
    SpRankWriter w;
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES], cfg[1024];
    const uint32_t H = c->hidden, rw = c->hc_streams * H, vr = c->vocab / tp;
    const uint32_t sr = c->has_moe ? (((c->shared_inter / tp + 31u) / 32u) * 32u) : 0u;
    const uint32_t blks = c->has_moe ? 0u : (c->dense_inter / SP_FP8_E4M3_GROUP);
    const uint32_t ffn_pad = c->has_moe ? 0u : (((blks + tp - 1u) / tp) * SP_FP8_E4M3_GROUP);
    const uint32_t ffn_r0 = c->has_moe ? 0u : ((rank * (blks / tp) + (rank < (blks % tp) ? rank : (blks % tp))) * SP_FP8_E4M3_GROUP);
    const uint32_t ffn_real = c->has_moe ? 0u : (((blks / tp) + (rank < (blks % tp) ? 1u : 0u)) * SP_FP8_E4M3_GROUP);
    const uint32_t ple_rows = c->has_ple ? ((c->ple_shards / tp) * c->ple_shard_rows) : 0u;
    uint32_t l, p;
    bool ok;
    memset(&w, 0, sizeof(w)); w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack", out_dir, pack_name, tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, tp, rank);
    if ((w.payload_fp = fopen(w.payload_path, "wb")) == 0) return false;
    snprintf(s, sizeof(s), "%sembed_tokens.weight", c->pfx);
    ok = SpInk2EmitBf16RowSlice(&w, ckpt, s, "embed", c->vocab, H, rank * vr, vr) &&
         SpInk2EmitBf16RowSlice(&w, ckpt, SpFindTensor(ckpt, "lm_head.weight") != 0 ? "lm_head.weight" : s, "head", c->vocab, H, rank * vr, vr);
    if (c->has_hc)
    {
        snprintf(s, sizeof(s), "%shyper_connection_mixer.hc_norm.weight", c->pfx);
        ok = ok && SpQ4EmitF32(&w, ckpt, s, "final_hc_norm", 0u, rw, 1.0f);
        snprintf(s, sizeof(s), "%shyper_connection_mixer.input_mix_weight_down.weight", c->pfx);
        ok = ok && SpQ4EmitRaw2(&w, ckpt, s, "final_hc_down", "bf16", c->hc_lowrank, rw, 2u);
        snprintf(s, sizeof(s), "%shyper_connection_mixer.input_mix_weight_up.weight", c->pfx);
        ok = ok && SpQ4EmitRaw2(&w, ckpt, s, "final_hc_up", "bf16", rw, c->hc_lowrank, 2u);
    }
    else
    {
        snprintf(s, sizeof(s), "%snorm.weight", c->pfx);
        ok = ok && SpQ4EmitF32(&w, ckpt, s, "head_norm", 0u, H, 1.0f);
    }
    for (l = 0u; ok && l < c->layers; ++l)
    {
        if (c->has_hc)
        {
            for (p = 0u; ok && p < 2u; ++p)
            {
                const char *shc = p == 0u ? "attn_hyper_connection" : "mlp_hyper_connection", *dhc = p == 0u ? "attn_hc_" : "mlp_hc_";
                snprintf(s, sizeof(s), "%slayers.%u.%s.hc_norm.weight", c->pfx, l, shc); snprintf(d, sizeof(d), "layers.%u.%snorm", l, dhc);
                ok = ok && SpQ4EmitF32(&w, ckpt, s, d, 0u, rw, 1.0f);
                snprintf(s, sizeof(s), "%slayers.%u.%s.input_mix_weight_down.weight", c->pfx, l, shc); snprintf(d, sizeof(d), "layers.%u.%sdown", l, dhc);
                ok = ok && SpQ4EmitRaw2(&w, ckpt, s, d, "bf16", c->hc_lowrank, rw, 2u);
                snprintf(s, sizeof(s), "%slayers.%u.%s.input_mix_weight_up.weight", c->pfx, l, shc); snprintf(d, sizeof(d), "layers.%u.%sup", l, dhc);
                ok = ok && SpQ4EmitRaw2(&w, ckpt, s, d, "bf16", rw, c->hc_lowrank, 2u);
                snprintf(s, sizeof(s), "%slayers.%u.%s.block_inject_weight.weight", c->pfx, l, shc); snprintf(d, sizeof(d), "layers.%u.%sinject", l, dhc);
                ok = ok && SpQ4EmitRaw2(&w, ckpt, s, d, "bf16", c->hc_streams, rw, 2u);
            }
        }
        else
        {
            snprintf(s, sizeof(s), "%slayers.%u.input_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.input_norm", l);
            ok = ok && SpQ4EmitF32(&w, ckpt, s, d, 0u, H, 1.0f);
            snprintf(s, sizeof(s), "%slayers.%u.post_attention_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.post_norm", l);
            ok = ok && SpQ4EmitF32(&w, ckpt, s, d, 0u, H, 1.0f);
        }
        if (ok && c->has_ple && l == c->ple_layer) ok = SpQ4EmitPle(&w, ckpt, c, rank, tp);
        if (ok && (l % c->full_period) == c->full_phase)
        {
            const uint32_t qw = c->heads * c->head_dim, ql = qw / tp;
            ok = SpQ4EmitAttnQkv(&w, ckpt, c, l, rank, tp);
            snprintf(d, sizeof(d), "layers.%u.attn_out", l);
            if (c->is_fp8)
            {
                snprintf(s, sizeof(s), "%slayers.%u.self_attn.o_proj", c->pfx, l);
                ok = ok && SpE55EmitFp8(&w, ckpt, s, d, H, qw, 0u, H, rank * ql, ql);
            }
            else
            {
                snprintf(s, sizeof(s), "%slayers.%u.self_attn.o_proj.weight", c->pfx, l);
                ok = ok && SpQ4EmitBf16ColPadQ(&w, ckpt, s, d, H, qw, rank * ql, ql, ql, c->has_moe ? SPARK_WEIGHT_CODEC_BF16 : c->lin_codec);
            }
            snprintf(s, sizeof(s), "%slayers.%u.self_attn.q_norm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.attn_q_norm", l);
            ok = ok && SpQ4EmitF32(&w, ckpt, s, d, 0u, c->head_dim, 1.0f);
            snprintf(s, sizeof(s), "%slayers.%u.self_attn.k_norm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.attn_k_norm", l);
            ok = ok && SpQ4EmitF32(&w, ckpt, s, d, 0u, c->head_dim, 1.0f);
            if (ok && c->has_indexer)
            {
                snprintf(s, sizeof(s), "%slayers.%u.self_attn.indexer.index_qk_proj.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.attn_index_qk", l);
                ok = ok && SpQ4EmitRaw2(&w, ckpt, s, d, "bf16", (c->index_heads + 1u) * c->index_dim, H, 2u);
                snprintf(s, sizeof(s), "%slayers.%u.self_attn.indexer.q_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.attn_index_q_norm", l);
                ok = ok && SpQ4EmitF32(&w, ckpt, s, d, 0u, c->index_dim, 1.0f);
                snprintf(s, sizeof(s), "%slayers.%u.self_attn.indexer.k_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.attn_index_k_norm", l);
                ok = ok && SpQ4EmitF32(&w, ckpt, s, d, 0u, c->index_dim, 1.0f);
            }
        }
        else if (ok) ok = SpQ4EmitGdn(&w, ckpt, c, l, rank, tp);
        if (ok) ok = c->has_moe ? SpQ4EmitMoe(&w, ckpt, c, l, rank, tp, sr) : SpQ4EmitDense(&w, ckpt, c, l, ffn_r0, ffn_real, ffn_pad);
    }
    if (c->has_moe)
        snprintf(cfg, sizeof(cfg),
            "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,\"vocab_first\":%u,\"vocab_rows\":%u,"
            "\"full_period\":%u,\"full_phase\":%u,\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,"
            "\"moe_inter\":%u,\"shared_rows\":%u,\"hc_streams\":%u,\"hc_lowrank\":%u,\"index_heads\":%u,\"index_dim\":%u,"
            "\"index_budget\":%u,\"index_ratio\":%u,\"ple_layer\":%u,\"ple_eos\":%u,\"ple_table_first\":%u,\"ple_table_rows\":%u,\"ple_shard_rows\":%u",
            tp, rank, H, c->layers, c->vocab, rank * vr, vr, c->full_period, c->full_phase, c->experts, c->experts / tp,
            rank * (c->experts / tp), c->top_k, c->moe_inter, sr, c->hc_streams, c->hc_lowrank, c->index_heads, c->index_dim,
            c->index_budget, c->index_ratio, c->ple_layer, c->ple_eos, rank * ple_rows, ple_rows, c->ple_shard_rows);
    else
        snprintf(cfg, sizeof(cfg),
            "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,\"vocab_first\":%u,\"vocab_rows\":%u,"
            "\"full_period\":%u,\"full_phase\":%u,\"ffn_rows\":%u",
            tp, rank, H, c->layers, c->vocab, rank * vr, vr, c->full_period, c->full_phase, ffn_pad);
    if (ok)
    {
        const char *cn = c->has_moe ? (c->nvfp4_experts ? "nvfp4_e2m1" : c->fp8_experts ? "fp8_e4m3" : "bf16") : (c->lin_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? "nvfp4_e2m1" : (c->lin_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? "fp8_e4m3" : "bf16"));
        ok = SpWriterFinalizeJson(&w, cfg, cn);
        if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, cn);
    }
    if (!ok) SpWriterCleanupPayload(&w);
    free(w.entries);
    return ok;
}

static int SpCmdPackQwen4(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "qwen4_35b";
    uint32_t tp = 16u, req_dtype = 0u;
    int32_t single_rank = -1;
    int i;
    SpCheckpoint ckpt;
    SpQwen4Cfg cfg;
    bool ok = true, aok = true;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &single_rank);
        else if (strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) aok = aok && SpParseDtypeFlag(argv[++i], &req_dtype, true);
        else { fprintf(stderr, "sparkpipe_pack pack-qwen4: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || !SpIsSafeName(pack_name) ||
        (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || single_rank >= (int32_t)tp)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-qwen4 --source <dir> --out <dir> [--tp 16] [--rank R] [--name <prefix>] [--dtype auto|bf16|fp8|nvfp4]\n");
        return 2;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    if (!SpQ4LoadCfg(source_dir, &ckpt, &cfg) || !SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    if (req_dtype != 0u && !cfg.has_moe && !cfg.is_fp8) cfg.lin_codec = req_dtype;
    if (req_dtype != 0u && cfg.is_fp8 && req_dtype != SPARK_WEIGHT_CODEC_FP8_E4M3) { fprintf(stderr, "sparkpipe_pack pack-qwen4: fp8 source cannot repack to dtype %u\n", req_dtype); SpCheckpointDestroy(&ckpt); return 1; }
    if ((cfg.vocab % tp) != 0u || ((cfg.heads * cfg.head_dim) % tp) != 0u ||
        (cfg.gdn_key_heads % tp) != 0u || (cfg.gdn_value_heads % tp) != 0u ||
        (cfg.has_moe ? ((cfg.experts % tp) != 0u || (cfg.shared_inter % tp) != 0u) : ((cfg.dense_inter % SP_FP8_E4M3_GROUP) != 0u))) {
        fprintf(stderr, "sparkpipe_pack pack-qwen4: model geometry not evenly divisible by tp=%u\n", tp);
        SpCheckpointDestroy(&ckpt); return 1;
    }
    if (single_rank >= 0) ok = SpQ4PackRank(&ckpt, &cfg, out_dir, pack_name, tp, (uint32_t)single_rank);
    else for (uint32_t r = 0u; ok && r < tp; ++r) ok = SpQ4PackRank(&ckpt, &cfg, out_dir, pack_name, tp, r);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
