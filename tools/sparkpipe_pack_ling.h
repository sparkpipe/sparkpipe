#pragma once

typedef struct SpLingCfg
{
    uint32_t hidden, layers, dense_layers, vocab, period, phase, kda_heads, kda_dim, conv;
    uint32_t mla_heads, q_lora, kv_lora, qk_nope, qk_rope, v_dim, dense_inter, moe_inter, shared_inter, experts, top_k;
} SpLingCfg;

static bool SpLingParseConfig(const char *source_dir, SpLingCfg *c)
{
    char path[SP_PATH_CAP], *mtype = 0;
    SparkJsonDocument doc;
    int32_t root, tc, tok, qtok;
    int np;
    bool jok = true;
    memset(c, 0, sizeof(*c));
    c->kda_dim = 128u; c->conv = 4u; c->kv_lora = 512u; c->qk_nope = 128u; c->qk_rope = 64u; c->v_dim = 128u;
    np = snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (np <= 0 || (size_t)np >= sizeof(path) || SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    tok = SparkJsonFindObjectMember(&doc, root, "model_type");
    if (tok < 0 || SparkJsonCopyString(&doc, tok, &mtype) != SPARK_STATUS_OK ||
        (strcmp(mtype, "bailing_hybrid") != 0 && strcmp(mtype, "bailing_moe_v3_vl") != 0 && strcmp(mtype, "bailing_moe") != 0))
    {
        free(mtype); SparkJsonDocumentDestroy(&doc); return false;
    }
    free(mtype);
    tc = SparkJsonFindObjectMember(&doc, root, "text_config");
    if (tc < 0) tc = root;
    jok = SpR1JsonU32(&doc, tc, "hidden_size", &c->hidden) && SpR1JsonU32(&doc, tc, "num_hidden_layers", &c->layers) &&
          SpR1JsonU32(&doc, tc, "first_k_dense_replace", &c->dense_layers) && SpR1JsonU32(&doc, tc, "vocab_size", &c->vocab) &&
          SpR1JsonU32(&doc, tc, "layer_group_size", &c->period) && SpR1JsonU32(&doc, tc, "num_attention_heads", &c->mla_heads) &&
          SpR1JsonU32(&doc, tc, "head_dim", &c->kda_dim) && SpR1JsonU32(&doc, tc, "short_conv_kernel_size", &c->conv) &&
          SpR1JsonU32(&doc, tc, "kv_lora_rank", &c->kv_lora) && SpR1JsonU32(&doc, tc, "qk_nope_head_dim", &c->qk_nope) &&
          SpR1JsonU32(&doc, tc, "qk_rope_head_dim", &c->qk_rope) && SpR1JsonU32(&doc, tc, "v_head_dim", &c->v_dim) &&
          SpR1JsonU32(&doc, tc, "intermediate_size", &c->dense_inter) && SpR1JsonU32(&doc, tc, "moe_intermediate_size", &c->moe_inter) &&
          SpR1JsonU32(&doc, tc, "moe_shared_expert_intermediate_size", &c->shared_inter) &&
          SpR1JsonU32(&doc, tc, "num_experts", &c->experts) && SpR1JsonU32(&doc, tc, "num_experts_per_tok", &c->top_k);
    qtok = tc >= 0 ? SparkJsonFindObjectMember(&doc, tc, "q_lora_rank") : -1;
    if (qtok >= 0 && !(SparkJsonTokenIsType(&doc, qtok, SPARK_JSON_TOKEN_PRIMITIVE) &&
        (size_t)(doc.tokens[qtok].end - doc.tokens[qtok].start) == sizeof("null") - 1u &&
        memcmp(doc.text + doc.tokens[qtok].start, "null", sizeof("null") - 1u) == 0))
        jok = SpR1JsonU32(&doc, tc, "q_lora_rank", &c->q_lora) && jok;
    SparkJsonDocumentDestroy(&doc);
    c->kda_heads = c->mla_heads;
    if (c->period == 0u) c->period = 6u;
    c->phase = c->period - 1u;
    if (c->shared_inter == 0u) c->shared_inter = c->moe_inter;
    return jok && c->hidden > 0u && (c->hidden % 32u) == 0u && c->layers > 0u && c->dense_layers <= c->layers &&
           c->vocab > 0u && c->mla_heads > 0u && c->kda_dim > 0u && c->conv > 0u && c->kv_lora > 0u &&
           (c->qk_nope + c->qk_rope) > 0u && c->v_dim > 0u && (c->dense_layers == 0u || c->dense_inter > 0u) &&
           c->moe_inter > 0u && (c->moe_inter % 32u) == 0u && c->shared_inter > 0u &&
           c->experts > 0u && c->top_k > 0u && c->top_k <= c->experts;
}

static bool SpLingIsFp8(const SpCheckpoint *ckpt, const char *pfx)
{
    char wn[SP_NAME_CAP + 16u];
    const SpTensorMeta *tm;
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    tm = SpFindTensor(ckpt, wn);
    return tm != 0 && tm->dtype == SP_DTYPE_F8_E4M3;
}

static bool SpLingEmitAutoLinear(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst,
    uint32_t tot_r, uint32_t tot_c, uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc)
{
    return SpGc4EmitLinear(w, ckpt, pfx, dst, tot_r, tot_c, r0, nr, c0, nc, SpLingIsFp8(ckpt, pfx));
}

static bool SpLingEmitKdaQkv(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l, uint32_t H, uint32_t tot_w, uint32_t r0, uint32_t loc_w)
{
    static const char *const kParts[3] = { "q_proj", "k_proj", "v_proj" };
    char pfx[SP_NAME_CAP], wn[SP_NAME_CAP], sn[SP_NAME_CAP], dst[SPARK_NAMED_PACK_MAX_NAME_BYTES], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t i, sh_w[2] = { 3u * loc_w, H };
    bool is_fp8;
    snprintf(pfx, sizeof(pfx), "model.layers.%u.attention.q_proj", l);
    is_fp8 = SpLingIsFp8(ckpt, pfx);
    snprintf(dst, sizeof(dst), "layers.%u.kda_qkv", l);
    if (is_fp8)
    {
        const uint32_t sc_c = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
        uint8_t *wb = (uint8_t *)malloc((size_t)3u * loc_w * H);
        float *sb = (float *)malloc((size_t)3u * loc_w * sc_c * sizeof(float));
        uint32_t sh_s[2] = { 3u * loc_w, sc_c };
        bool ok = (wb != 0 && sb != 0);
        snprintf(dsc, sizeof(dsc), "layers.%u.kda_qkv.scale", l);
        for (i = 0u; ok && i < 3u; ++i)
        {
            snprintf(wn, sizeof(wn), "model.layers.%u.attention.%s.weight", l, kParts[i]);
            snprintf(sn, sizeof(sn), "model.layers.%u.attention.%s.weight_scale_inv", l, kParts[i]);
            ok = SpE55CopyFp8Slice(ckpt, wn, sn, tot_w, H, r0, loc_w, 0u, H,
                wb + (size_t)i * loc_w * H, sb + (size_t)i * loc_w * sc_c);
        }
        ok = ok && SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)3u * loc_w * H, false, 0.0f) &&
             SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, sb, (size_t)3u * loc_w * sc_c * sizeof(float), false, 0.0f);
        free(wb); free(sb);
        return ok;
    }
    {
        uint16_t *bb = (uint16_t *)malloc((size_t)3u * loc_w * H * sizeof(uint16_t));
        bool ok = (bb != 0);
        for (i = 0u; ok && i < 3u; ++i)
        {
            snprintf(wn, sizeof(wn), "model.layers.%u.attention.%s.weight", l, kParts[i]);
            ok = SpR1CopyBf16Rows(ckpt, wn, tot_w, H, r0, loc_w, bb + (size_t)i * loc_w * H);
        }
        ok = ok && SpWriterAppendEntry(w, dst, "bf16", sh_w, 2u, bb, (size_t)3u * loc_w * H * sizeof(uint16_t), false, 0.0f);
        free(bb);
        return ok;
    }
}

static bool SpLingEmitKdaConv(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l, uint32_t conv, uint32_t tot_w, uint32_t r0, uint32_t loc_w)
{
    static const char *const kParts[3] = { "q_conv1d", "k_conv1d", "v_conv1d" };
    char wn[SP_NAME_CAP], dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint16_t *buf = (uint16_t *)malloc((size_t)3u * loc_w * conv * sizeof(uint16_t));
    uint32_t i, sh[2] = { 3u * loc_w, conv };
    bool ok = (buf != 0);
    snprintf(dst, sizeof(dst), "layers.%u.kda_conv", l);
    for (i = 0u; ok && i < 3u; ++i)
    {
        snprintf(wn, sizeof(wn), "model.layers.%u.attention.%s.weight", l, kParts[i]);
        ok = SpR1CopyBf16Rows(ckpt, wn, tot_w, conv, r0, loc_w, buf + (size_t)i * loc_w * conv);
    }
    ok = ok && SpWriterAppendEntry(w, dst, "bf16", sh, 2u, buf, (size_t)3u * loc_w * conv * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpLingEmitSharedMlp(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l, uint32_t H,
    uint32_t sh_inter, uint32_t r0, uint32_t real_r, uint32_t pad_r)
{
    char gw[SP_NAME_CAP], gs[SP_NAME_CAP], uw[SP_NAME_CAP], us[SP_NAME_CAP], dw[SP_NAME_CAP], ds[SP_NAME_CAP];
    char dgu[SPARK_NAMED_PACK_MAX_NAME_BYTES], ddn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const SpTensorMeta *tgw, *tgs, *tuw, *tus, *tdw, *tds;
    const uint32_t blk = SP_FP8_E4M3_GROUP, sc_h = (H + blk - 1u) / blk, sc_sh = (sh_inter + blk - 1u) / blk;
    uint16_t *gu, *dn;
    uint32_t r, c, sh_gu[2] = { 2u * pad_r, H }, sh_dn[2] = { H, pad_r };
    bool ok;
    if (H == 0u || sh_inter == 0u || r0 > sh_inter || real_r > sh_inter - r0 || real_r > pad_r) return false;
    gu = (uint16_t *)calloc((size_t)2u * pad_r * H, sizeof(uint16_t));
    dn = (uint16_t *)calloc((size_t)H * pad_r, sizeof(uint16_t));
    snprintf(gw, sizeof(gw), "model.layers.%u.mlp.shared_experts.gate_proj.weight", l);
    snprintf(gs, sizeof(gs), "model.layers.%u.mlp.shared_experts.gate_proj.weight_scale_inv", l);
    snprintf(uw, sizeof(uw), "model.layers.%u.mlp.shared_experts.up_proj.weight", l);
    snprintf(us, sizeof(us), "model.layers.%u.mlp.shared_experts.up_proj.weight_scale_inv", l);
    snprintf(dw, sizeof(dw), "model.layers.%u.mlp.shared_experts.down_proj.weight", l);
    snprintf(ds, sizeof(ds), "model.layers.%u.mlp.shared_experts.down_proj.weight_scale_inv", l);
    tgw = SpE55Need(ckpt, gw); tgs = SpFindTensor(ckpt, gs);
    tuw = SpE55Need(ckpt, uw); tus = SpFindTensor(ckpt, us);
    tdw = SpE55Need(ckpt, dw); tds = SpFindTensor(ckpt, ds);
    ok = (gu != 0 && dn != 0 &&
          SpTensorTypedRaw(ckpt, tgw, (uint64_t)sh_inter * H, true) != 0 &&
          SpTensorTypedRaw(ckpt, tuw, (uint64_t)sh_inter * H, true) != 0 &&
          SpTensorTypedRaw(ckpt, tdw, (uint64_t)H * sh_inter, true) != 0 &&
          (tgw->dtype != SP_DTYPE_F8_E4M3 || SpTensorTypedRaw(ckpt, tgs, (uint64_t)sc_sh * sc_h, false) != 0) &&
          (tuw->dtype != SP_DTYPE_F8_E4M3 || SpTensorTypedRaw(ckpt, tus, (uint64_t)sc_sh * sc_h, false) != 0) &&
          (tdw->dtype != SP_DTYPE_F8_E4M3 || SpTensorTypedRaw(ckpt, tds, (uint64_t)sc_h * sc_sh, false) != 0));
    if (ok)
    {
        for (r = 0u; r < real_r; ++r)
            for (c = 0u; c < H; ++c)
            {
                gu[(size_t)r * H + c] = SpF32ToBf16(SpE55DequantElem(ckpt, tgw, tgs, H, r0 + r, c));
                gu[(size_t)(pad_r + r) * H + c] = SpF32ToBf16(SpE55DequantElem(ckpt, tuw, tus, H, r0 + r, c));
            }
        for (r = 0u; r < H; ++r)
            for (c = 0u; c < real_r; ++c)
                dn[(size_t)r * pad_r + c] = SpF32ToBf16(SpE55DequantElem(ckpt, tdw, tds, sh_inter, r, r0 + c));
        snprintf(dgu, sizeof(dgu), "layers.%u.shared_gate_up", l);
        snprintf(ddn, sizeof(ddn), "layers.%u.shared_down", l);
        ok = SpWriterAppendEntry(w, dgu, "bf16", sh_gu, 2u, gu, (size_t)2u * pad_r * H * sizeof(uint16_t), false, 0.0f) &&
             SpWriterAppendEntry(w, ddn, "bf16", sh_dn, 2u, dn, (size_t)H * pad_r * sizeof(uint16_t), false, 0.0f);
    }
    free(gu); free(dn);
    return ok;
}

static bool SpLingEmitMxfp4Experts(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l, const char *part, const char *tag,
    uint32_t exp0, uint32_t local_e, uint32_t out_d, uint32_t in_d)
{
    char wn[SP_NAME_CAP], sn[SP_NAME_CAP], dw[SPARK_NAMED_PACK_MAX_NAME_BYTES], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    size_t one_wb, one_sb, *ws, *ss;
    const void **wc, **sc;
    uint32_t sh_w[3] = { local_e, out_d, in_d / 2u }, sh_s[3] = { local_e, out_d, in_d / SP_MX_GROUP }, e;
    bool ok;
    if (local_e == 0u || out_d == 0u || in_d == 0u || (in_d % SP_MX_GROUP) != 0u) return false;
    one_wb = (size_t)out_d * (in_d / 2u); one_sb = (size_t)out_d * (in_d / SP_MX_GROUP);
    wc = (const void **)malloc((size_t)local_e * sizeof(void *));
    sc = (const void **)malloc((size_t)local_e * sizeof(void *));
    ws = (size_t *)malloc((size_t)local_e * sizeof(size_t));
    ss = (size_t *)malloc((size_t)local_e * sizeof(size_t));
    ok = (wc != 0 && sc != 0 && ws != 0 && ss != 0);
    for (e = 0u; ok && e < local_e; ++e)
    {
        const SpTensorMeta *tw, *ts;
        snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight", l, exp0 + e, part);
        tw = SpE55Need(ckpt, wn);
        snprintf(sn, sizeof(sn), "model.layers.%u.mlp.experts.%u.%s.weight_scale_inv", l, exp0 + e, part);
        ts = SpFindTensor(ckpt, sn);
        if (ts == 0) { snprintf(sn, sizeof(sn), "model.layers.%u.mlp.experts.%u.%s.weight_scale", l, exp0 + e, part); ts = SpE55Need(ckpt, sn); }
        if (tw == 0 || ts == 0 || tw->dtype != SP_DTYPE_U8 || ts->dtype != SP_DTYPE_U8 ||
            SpR1Elems(tw) != one_wb || SpR1Elems(ts) != one_sb ||
            (tw->data_end - tw->data_begin) != one_wb || (ts->data_end - ts->data_begin) != one_sb) { ok = false; break; }
        wc[e] = ckpt->shards[tw->shard_index].base + tw->data_begin; ws[e] = one_wb;
        sc[e] = ckpt->shards[ts->shard_index].base + ts->data_begin; ss[e] = one_sb;
    }
    snprintf(dw, sizeof(dw), "layers.%u.%s", l, tag);
    snprintf(dsc, sizeof(dsc), "layers.%u.%s.scale", l, tag);
    ok = ok && SpWriterAppendChunks(w, dw, "mxfp4_e2m1", sh_w, 3u, wc, ws, local_e) &&
         SpWriterAppendChunks(w, dsc, "e8m0", sh_s, 3u, sc, ss, local_e);
    free(wc); free(sc); free(ws); free(ss);
    return ok;
}

static bool SpLingEmitLayer(SpRankWriter *w, const SpCheckpoint *ckpt, const SpLingCfg *c, uint32_t l, uint32_t rank, uint32_t tp)
{
    const uint32_t H = c->hidden, lh = c->mla_heads / tp, h0 = rank * lh, qk = c->qk_nope + c->qk_rope, slot = c->kv_lora + c->qk_rope;
    const uint32_t kda_tot = c->kda_heads * c->kda_dim, kda_rh = c->kda_heads / tp, kda_w = kda_rh * c->kda_dim;
    const uint32_t ffn_r = c->dense_inter / tp, le = c->experts / tp, exp0 = rank * le;
    const uint32_t sh_real = c->shared_inter / tp, sh_pad = ((sh_real + 63u) / 64u) * 64u;
    char s1[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "model.layers.%u.input_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
    ok = ok && SpR1EmitF32(w, ckpt, s1, d1, H, 0u, H, 0u);
    snprintf(s1, sizeof(s1), "model.layers.%u.post_attention_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
    ok = ok && SpR1EmitF32(w, ckpt, s1, d1, H, 0u, H, 0u);
    if (ok && (l % c->period) == c->phase)
    {
        if (c->q_lora != 0u)
        {
            snprintf(s1, sizeof(s1), "model.layers.%u.attention.q_a_proj", l); snprintf(d1, sizeof(d1), "layers.%u.mla_q_a", l);
            ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, c->q_lora, H, 0u, c->q_lora, 0u, H);
            snprintf(s1, sizeof(s1), "model.layers.%u.attention.q_a_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.mla_q_norm", l);
            ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->q_lora, 0u, c->q_lora, 0u);
            snprintf(s1, sizeof(s1), "model.layers.%u.attention.q_b_proj", l); snprintf(d1, sizeof(d1), "layers.%u.mla_q_b", l);
            ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, c->mla_heads * qk, c->q_lora, h0 * qk, lh * qk, 0u, c->q_lora);
        }
        else
        {
            snprintf(s1, sizeof(s1), "model.layers.%u.attention.q_proj", l); snprintf(d1, sizeof(d1), "layers.%u.mla_q", l);
            ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, c->mla_heads * qk, H, h0 * qk, lh * qk, 0u, H);
        }
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.kv_a_proj_with_mqa", l); snprintf(d1, sizeof(d1), "layers.%u.mla_kv_a", l);
        ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, slot, H, 0u, slot, 0u, H);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.kv_a_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.mla_kv_norm", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->kv_lora, 0u, c->kv_lora, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.kv_b_proj", l);
        snprintf(d1, sizeof(d1), "layers.%u.mla_uk", l); snprintf(d2, sizeof(d2), "layers.%u.mla_uv", l);
        ok = ok && SpE55EmitDsaKvB(w, ckpt, s1, d1, d2, c->mla_heads, h0, lh, c->qk_nope, c->v_dim, c->kv_lora);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.g_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.mla_gate", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->mla_heads, H, h0, lh, false);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.dense", l); snprintf(d1, sizeof(d1), "layers.%u.mla_out", l);
        ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, H, c->mla_heads * c->v_dim, 0u, H, h0 * c->v_dim, lh * c->v_dim);
    }
    else if (ok)
    {
        ok = SpLingEmitKdaQkv(w, ckpt, l, H, kda_tot, rank * kda_w, kda_w);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.f_proj", l); snprintf(d1, sizeof(d1), "layers.%u.kda_f", l);
        ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, kda_tot, H, rank * kda_w, kda_w, 0u, H);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.g_proj", l); snprintf(d1, sizeof(d1), "layers.%u.kda_g", l);
        ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, kda_tot, H, rank * kda_w, kda_w, 0u, H);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.b_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.kda_beta", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->kda_heads, H, rank * kda_rh, kda_rh, false);
        ok = ok && SpLingEmitKdaConv(w, ckpt, l, c->conv, kda_tot, rank * kda_w, kda_w);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.A_log", l); snprintf(d1, sizeof(d1), "layers.%u.kda_a_log", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->kda_heads, rank * kda_rh, kda_rh, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.dt_bias", l); snprintf(d1, sizeof(d1), "layers.%u.kda_dt_bias", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, kda_tot, rank * kda_w, kda_w, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.o_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.kda_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->kda_dim, 1u, 0u, c->kda_dim, true);
        snprintf(s1, sizeof(s1), "model.layers.%u.attention.o_proj", l); snprintf(d1, sizeof(d1), "layers.%u.kda_out", l);
        ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, H, kda_tot, 0u, H, rank * kda_w, kda_w);
    }
    if (ok && l < c->dense_layers)
    {
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj", l); snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj", l);
        snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
        ok = SpKeyeEmitGateUp(w, ckpt, s1, s2, d1, c->dense_inter, H, rank * ffn_r, ffn_r, SpLingIsFp8(ckpt, s1));
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj", l); snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
        ok = ok && SpLingEmitAutoLinear(w, ckpt, s1, d1, H, c->dense_inter, 0u, H, rank * ffn_r, ffn_r);
    }
    else if (ok)
    {
        const SpTensorMeta *ep;
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.weight", l); snprintf(d1, sizeof(d1), "layers.%u.router", l);
        ok = SpR1EmitBf16Rows(w, ckpt, s1, d1, c->experts, H, 0u, c->experts, false);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.expert_bias", l); snprintf(d1, sizeof(d1), "layers.%u.expert_bias", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.experts.0.gate_proj.weight", l);
        ep = SpE55Need(ckpt, s1);
        ok = ok && (ep != 0);
        if (ok && ep->dtype == SP_DTYPE_U8)
        {
            ok = SpLingEmitMxfp4Experts(w, ckpt, l, "gate_proj", "moe_w1", exp0, le, c->moe_inter, H) &&
                 SpLingEmitMxfp4Experts(w, ckpt, l, "up_proj", "moe_w3", exp0, le, c->moe_inter, H) &&
                 SpLingEmitMxfp4Experts(w, ckpt, l, "down_proj", "moe_w2", exp0, le, H, c->moe_inter);
        }
        else if (ok)
        {
            const bool e_fp8 = (ep->dtype == SP_DTYPE_F8_E4M3);
            snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l); ok = SpGc4EmitExperts(w, ckpt, l, "gate_proj", d1, exp0, le, c->moe_inter, H, e_fp8);
            snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l); ok = ok && SpGc4EmitExperts(w, ckpt, l, "up_proj", d1, exp0, le, c->moe_inter, H, e_fp8);
            snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l); ok = ok && SpGc4EmitExperts(w, ckpt, l, "down_proj", d1, exp0, le, H, c->moe_inter, e_fp8);
        }
        ok = ok && SpLingEmitSharedMlp(w, ckpt, l, H, c->shared_inter, rank * sh_real, sh_real, sh_pad);
    }
    return ok;
}

static bool SpLingPackRank(const SpCheckpoint *ckpt, const SpLingCfg *c, const char *out_dir, const char *pack_name,
    uint32_t tp, uint32_t rank, SpCodec codec)
{
    const uint32_t vr = c->vocab / tp, le = c->experts / tp, sh_pad = ((c->shared_inter / tp + 63u) / 64u) * 64u;
    const char *cname = codec == SP_CODEC_MXFP4 ? "mxfp4" : (codec == SP_CODEC_FP8_E4M3 ? "fp8" : "bf16");
    SpRankWriter w;
    char cfg[1024];
    uint32_t l;
    int nf, np;
    bool ok;
    memset(&w, 0, sizeof(w)); w.rank = rank;
    nf = snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%u.sp", out_dir, pack_name, cname, tp, rank);
    np = snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.%s.tp%u.rank%u.sp.payload", out_dir, pack_name, cname, tp, rank);
    if (nf <= 0 || (size_t)nf >= sizeof(w.final_path) || np <= 0 || (size_t)np >= sizeof(w.payload_path) ||
        (w.payload_fp = fopen(w.payload_path, "wb")) == 0) return false;
    ok = SpR1EmitBf16Rows(&w, ckpt, "model.word_embeddings.weight", "embed", c->vocab, c->hidden, rank * vr, vr, false) &&
         SpR1EmitBf16Rows(&w, ckpt, SpFindTensor(ckpt, "lm_head.weight") != 0 ? "lm_head.weight" : "model.word_embeddings.weight",
             "head", c->vocab, c->hidden, rank * vr, vr, false) &&
         SpR1EmitF32(&w, ckpt, "model.norm.weight", "head_norm", c->hidden, 0u, c->hidden, 0u);
    for (l = 0u; ok && l < c->layers; ++l) ok = SpLingEmitLayer(&w, ckpt, c, l, rank, tp);
    snprintf(cfg, sizeof(cfg),
        "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,\"vocab_first\":%u,\"vocab_rows\":%u,"
        "\"ffn_rows\":%u,\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,\"shared_rows\":%u}",
        tp, rank, c->hidden, c->layers, c->vocab, rank * vr, vr, c->dense_inter / tp,
        c->experts, le, rank * le, c->top_k, sh_pad);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, codec);
    else SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, cname);
    free(w.entries);
    return ok;
}

static int SpCmdPackLing(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "ling";
    uint32_t tp = 16u, r, r_beg, r_end;
    int32_t only_rank = -1;
    int i;
    SpLingCfg c;
    SpCheckpoint ckpt;
    SpCodec codec = SP_CODEC_BF16;
    char probe_name[SP_NAME_CAP];
    bool ok = true, aok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &only_rank);
        else { fprintf(stderr, "sparkpipe_pack pack-ling: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || !SpIsSafeName(pack_name) ||
        (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || only_rank >= (int32_t)tp)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-ling --source <dir> --out <dir> [--tp 16] [--rank R] [--name ling]\n");
        return 2;
    }
    if (!SpLingParseConfig(source_dir, &c)) return 1;
    if ((c.vocab % tp) != 0u || (c.experts % tp) != 0u || (c.mla_heads % tp) != 0u ||
        (c.dense_inter % tp) != 0u || (c.shared_inter % tp) != 0u)
    {
        fprintf(stderr, "sparkpipe_pack pack-ling: invalid tp=%u rank=%d for Ling geometry\n", tp, only_rank);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    snprintf(probe_name, sizeof(probe_name), "model.layers.%u.mlp.experts.0.gate_proj.weight", c.dense_layers);
    {
        const SpTensorMeta *ep = SpFindTensor(&ckpt, probe_name);
        if (ep != 0 && ep->dtype == SP_DTYPE_U8) codec = SP_CODEC_MXFP4;
        else if (ep != 0 && ep->dtype == SP_DTYPE_F8_E4M3) codec = SP_CODEC_FP8_E4M3;
    }
    if (!SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    r_beg = only_rank >= 0 ? (uint32_t)only_rank : 0u;
    r_end = only_rank >= 0 ? (uint32_t)only_rank + 1u : tp;
    for (r = r_beg; ok && r < r_end; ++r) ok = SpLingPackRank(&ckpt, &c, out_dir, pack_name, tp, r, codec);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
