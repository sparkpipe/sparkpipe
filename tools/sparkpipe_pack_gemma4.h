#pragma once

typedef struct SpGemma4Cfg
{
    const char *pfx;
    uint32_t hidden, layers, vocab, inter, heads, s_kvh, s_dim, f_kvh, f_dim, window;
    uint8_t is_full[96];
    bool k_eq_v, pre_norm, has_qk_norm, has_scalar, has_head;
} SpGemma4Cfg;

static bool SpG4LoadCfg(const char *source_dir, const SpCheckpoint *ckpt, SpGemma4Cfg *c)
{
    SparkJsonDocument doc;
    char path[SP_PATH_CAP], probe[SP_NAME_CAP];
    int32_t root, tc, tok;
    uint32_t l;
    memset(c, 0, sizeof(*c));
    SparkJsonDocumentReset(&doc);
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    tc = SparkJsonFindObjectMember(&doc, root, "text_config");
    if (tc < 0) tc = root;
    if (!SpQ4JsonU32(&doc, tc, "hidden_size", &c->hidden, 0u, true) ||
        !SpQ4JsonU32(&doc, tc, "num_hidden_layers", &c->layers, 0u, true) ||
        !SpQ4JsonU32(&doc, tc, "vocab_size", &c->vocab, 0u, true) ||
        !SpQ4JsonU32(&doc, tc, "intermediate_size", &c->inter, 0u, true) ||
        !SpQ4JsonU32(&doc, tc, "num_attention_heads", &c->heads, 0u, true) ||
        c->layers == 0u || c->layers > 96u || c->heads == 0u || c->hidden == 0u || c->vocab == 0u || c->inter == 0u ||
        !SpQ4JsonU32(&doc, tc, "num_key_value_heads", &c->s_kvh, c->heads, false) ||
        !SpQ4JsonU32(&doc, tc, "head_dim", &c->s_dim, c->hidden / c->heads, false) ||
        !SpQ4JsonU32(&doc, tc, "num_global_key_value_heads", &c->f_kvh, c->s_kvh, false) ||
        !SpQ4JsonU32(&doc, tc, "global_head_dim", &c->f_dim, c->s_dim, false))
    { SparkJsonDocumentDestroy(&doc); return false; }
    tok = SparkJsonFindObjectMember(&doc, tc, "sliding_window");
    if (tok >= 0) { uint64_t u = 0u; if (SparkJsonGetUInt64(&doc, tok, &u) == SPARK_STATUS_OK && u <= UINT32_MAX) c->window = (uint32_t)u; }
    tok = SparkJsonFindObjectMember(&doc, tc, "attention_k_eq_v");
    if (tok >= 0) { bool bv = false; if (SparkJsonGetBoolean(&doc, tok, &bv) == SPARK_STATUS_OK) c->k_eq_v = bv; }
    tok = SparkJsonFindObjectMember(&doc, tc, "layer_types");
    if (tok >= 0 && SparkJsonTokenIsType(&doc, tok, SPARK_JSON_TOKEN_ARRAY) && SparkJsonGetArrayElementCount(&doc, tok) == c->layers)
        for (l = 0u; l < c->layers; ++l) c->is_full[l] = SparkJsonStringEquals(&doc, SparkJsonGetArrayElement(&doc, tok, l), "full_attention") ? 1u : 0u;
    else
        for (l = 0u; l < c->layers; ++l) c->is_full[l] = 1u;
    SparkJsonDocumentDestroy(&doc);
    c->pfx = SpFindTensor(ckpt, "model.language_model.embed_tokens.weight") != 0 ? "model.language_model." : "model.";
    c->has_head = SpFindTensor(ckpt, "lm_head.weight") != 0;
    snprintf(probe, sizeof(probe), "%slayers.0.pre_feedforward_layernorm.weight", c->pfx); c->pre_norm = SpFindTensor(ckpt, probe) == 0;
    snprintf(probe, sizeof(probe), "%slayers.0.self_attn.q_norm.weight", c->pfx); c->has_qk_norm = SpFindTensor(ckpt, probe) != 0;
    snprintf(probe, sizeof(probe), "%slayers.0.layer_scalar", c->pfx); c->has_scalar = SpFindTensor(ckpt, probe) != 0;
    return c->s_kvh > 0u && c->s_dim > 0u && c->f_kvh > 0u && c->f_dim > 0u;
}

static bool SpG4EmitQkv(SpRankWriter *w, const SpCheckpoint *ckpt, const SpGemma4Cfg *c, uint32_t l, uint32_t rank, uint32_t tp)
{
    const bool full = c->is_full[l] != 0u, keqv = full && c->k_eq_v;
    const uint32_t H = c->hidden, hd = full ? c->f_dim : c->s_dim, kvh = full ? c->f_kvh : c->s_kvh;
    const uint32_t qw = c->heads * hd, kvw = kvh * hd, fused = qw + (keqv ? kvw : 2u * kvw), nr = fused / tp, r0 = rank * nr;
    char sq[SP_NAME_CAP], sk[SP_NAME_CAP], sv[SP_NAME_CAP], dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint16_t *buf = (uint16_t *)malloc((size_t)nr * H * sizeof(uint16_t));
    uint32_t sh[2] = { nr, H }, done = 0u;
    bool ok = buf != 0 && (fused % tp) == 0u;
    snprintf(sq, sizeof(sq), "%slayers.%u.self_attn.q_proj.weight", c->pfx, l);
    snprintf(sk, sizeof(sk), "%slayers.%u.self_attn.k_proj.weight", c->pfx, l);
    snprintf(sv, sizeof(sv), "%slayers.%u.self_attn.v_proj.weight", c->pfx, l);
    snprintf(dst, sizeof(dst), "layers.%u.attn_qkv", l);
    while (ok && done < nr) {
        const uint32_t g = r0 + done;
        const char *sn = g < qw ? sq : (g < qw + kvw ? sk : sv);
        uint32_t tr = g < qw ? qw : kvw, lr = g < qw ? g : (g < qw + kvw ? g - qw : g - qw - kvw);
        uint32_t take = g < qw ? qw - g : (g < qw + kvw ? qw + kvw - g : qw + 2u * kvw - g);
        if (take > nr - done) take = nr - done;
        ok = SpR1CopyBf16Rows(ckpt, sn, tr, H, lr, take, buf + (size_t)done * H);
        done += take;
    }
    ok = ok && SpWriterAppendEntry(w, dst, "bf16", sh, 2u, buf, (size_t)nr * H * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpG4PackRank(const SpCheckpoint *ckpt, const SpGemma4Cfg *c, const char *out_dir, const char *pack_name, uint32_t tp, uint32_t rank)
{
    const uint32_t H = c->hidden, V = c->vocab, vr = V / tp, ffn_real = c->inter / tp, ffn_pad = ((ffn_real + 63u) / 64u) * 64u;
    SpRankWriter w;
    char s[SP_NAME_CAP], s2[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES], cfg[512];
    uint32_t l;
    bool ok;
    memset(&w, 0, sizeof(w)); w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack", out_dir, pack_name, tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, tp, rank);
    if ((w.payload_fp = fopen(w.payload_path, "wb")) == 0) return false;
    snprintf(s, sizeof(s), "%sembed_tokens.weight", c->pfx);
    ok = SpInk2EmitBf16RowSlice(&w, ckpt, s, "embed", V, H, rank * vr, vr);
    if (ok && c->has_head) ok = SpInk2EmitBf16RowSlice(&w, ckpt, "lm_head.weight", "head", V, H, rank * vr, vr);
    snprintf(s, sizeof(s), "%snorm.weight", c->pfx);
    ok = ok && SpR1EmitF32(&w, ckpt, s, "head_norm", H, 0u, H, 0u);
    for (l = 0u; ok && l < c->layers; ++l) {
        const uint32_t hd = c->is_full[l] ? c->f_dim : c->s_dim, qw = c->heads * hd, ql = qw / tp;
        snprintf(s, sizeof(s), "%slayers.%u.input_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.input_norm", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s, d, H, 0u, H, 0u);
        if (c->pre_norm) {
            snprintf(s, sizeof(s), "%slayers.%u.post_attention_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.pre_ff_norm", l);
            ok = ok && SpR1EmitF32(&w, ckpt, s, d, H, 0u, H, 0u);
        } else {
            snprintf(s, sizeof(s), "%slayers.%u.post_attention_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.post_attn_norm", l); ok = ok && SpR1EmitF32(&w, ckpt, s, d, H, 0u, H, 0u);
            snprintf(s, sizeof(s), "%slayers.%u.pre_feedforward_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.pre_ff_norm", l); ok = ok && SpR1EmitF32(&w, ckpt, s, d, H, 0u, H, 0u);
            snprintf(s, sizeof(s), "%slayers.%u.post_feedforward_layernorm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.post_ff_norm", l); ok = ok && SpR1EmitF32(&w, ckpt, s, d, H, 0u, H, 0u);
        }
        if (ok && c->has_scalar) { snprintf(s, sizeof(s), "%slayers.%u.layer_scalar", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.layer_scalar", l); ok = SpR1EmitF32(&w, ckpt, s, d, 1u, 0u, 1u, 0u); }
        if (ok && c->has_qk_norm) {
            snprintf(s, sizeof(s), "%slayers.%u.self_attn.q_norm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.attn_q_norm", l); ok = SpR1EmitF32(&w, ckpt, s, d, hd, 0u, hd, 0u);
            snprintf(s, sizeof(s), "%slayers.%u.self_attn.k_norm.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.attn_k_norm", l); ok = ok && SpR1EmitF32(&w, ckpt, s, d, hd, 0u, hd, 0u);
        }
        ok = ok && SpG4EmitQkv(&w, ckpt, c, l, rank, tp);
        snprintf(s, sizeof(s), "%slayers.%u.self_attn.o_proj.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.attn_out", l); ok = ok && SpR1EmitBf16Cols(&w, ckpt, s, d, H, qw, rank * ql, ql);
        if (ok) {
            uint16_t *bgu = (uint16_t *)calloc((size_t)2u * ffn_pad * H, sizeof(uint16_t));
            uint32_t sh[2] = { 2u * ffn_pad, H };
            snprintf(s, sizeof(s), "%slayers.%u.mlp.gate_proj.weight", c->pfx, l); snprintf(s2, sizeof(s2), "%slayers.%u.mlp.up_proj.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.ffn_gate_up", l);
            ok = bgu != 0 && SpR1CopyBf16Rows(ckpt, s, c->inter, H, rank * ffn_real, ffn_real, bgu) &&
                 SpR1CopyBf16Rows(ckpt, s2, c->inter, H, rank * ffn_real, ffn_real, bgu + (size_t)ffn_pad * H) &&
                 SpWriterAppendEntry(&w, d, "bf16", sh, 2u, bgu, (size_t)2u * ffn_pad * H * sizeof(uint16_t), false, 0.0f);
            free(bgu);
            snprintf(s, sizeof(s), "%slayers.%u.mlp.down_proj.weight", c->pfx, l); snprintf(d, sizeof(d), "layers.%u.ffn_down", l);
            ok = ok && SpQ4EmitBf16ColPad(&w, ckpt, s, d, H, c->inter, rank * ffn_real, ffn_real, ffn_pad);
        }
    }
    snprintf(cfg, sizeof(cfg),
        "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,\"vocab_first\":%u,\"vocab_rows\":%u,\"sliding_window\":%u,\"ffn_rows\":%u",
        tp, rank, H, c->layers, V, rank * vr, vr, c->window, ffn_pad);
    if (ok) ok = SpWriterFinalizeJson(&w, cfg, "bf16");
    if (ok) printf("WROTE %s tensors=%zu codec=bf16\n", w.final_path, w.entry_count);
    else SpWriterCleanupPayload(&w);
    free(w.entries);
    return ok;
}

static int SpCmdPackGemma4(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "gemma4";
    uint32_t tp = 1u, r, r_beg, r_end;
    int32_t only_rank = -1;
    int i;
    SpGemma4Cfg c;
    SpCheckpoint ckpt;
    bool ok = true, aok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    for (i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &only_rank);
        else { fprintf(stderr, "sparkpipe_pack pack-gemma4: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || !SpIsSafeName(pack_name) || (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || only_rank >= (int32_t)tp)
    { fprintf(stderr, "usage: sparkpipe_pack pack-gemma4 --source <dir> --out <dir> [--tp 1|2|4|8|16] [--rank R] [--name gemma4]\n"); return 2; }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    if (!SpG4LoadCfg(source_dir, &ckpt, &c) || (c.vocab % tp) != 0u || (c.heads % tp) != 0u || (c.inter % tp) != 0u || !SpMakeDirs(out_dir))
    { fprintf(stderr, "sparkpipe_pack pack-gemma4: invalid config or tp=%u in %s\n", tp, source_dir); SpCheckpointDestroy(&ckpt); return 1; }
    r_beg = only_rank >= 0 ? (uint32_t)only_rank : 0u; r_end = only_rank >= 0 ? (uint32_t)only_rank + 1u : tp;
    for (r = r_beg; ok && r < r_end; ++r) ok = SpG4PackRank(&ckpt, &c, out_dir, pack_name, tp, r);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
