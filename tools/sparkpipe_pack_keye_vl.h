#pragma once

#include "sparkpipe/spark_keye_vl_model.h"

typedef struct SpKeyeCfg
{
    uint32_t hidden, layers, dense_layers, vocab, heads, q_lora, kv_lora, qk_nope, qk_rope, v_dim;
    uint32_t dense_inter, moe_inter, experts, top_k, n_group, topk_group, yarn_orig;
    float rope_theta, yarn_factor, yarn_beta_fast, yarn_beta_slow;
} SpKeyeCfg;

static bool SpKeyeParseConfig(const char *source_dir, SpKeyeCfg *c)
{
    char path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root, tok, rs;
    char *mtype = 0;
    memset(c, 0, sizeof(*c));
    c->hidden = SPARK_KEYE_VL_MODEL_HIDDEN;
    c->layers = SPARK_KEYE_VL_MODEL_LAYERS;
    c->dense_layers = SPARK_KEYE_VL_MODEL_DENSE_LAYERS;
    c->vocab = SPARK_KEYE_VL_MODEL_VOCAB;
    c->heads = SPARK_KEYE_VL_MODEL_HEADS;
    c->q_lora = SPARK_KEYE_VL_MODEL_Q_LORA;
    c->kv_lora = SPARK_KEYE_VL_MODEL_KV_LORA;
    c->qk_nope = SPARK_KEYE_VL_MODEL_QK_NOPE;
    c->qk_rope = SPARK_KEYE_VL_MODEL_QK_ROPE;
    c->v_dim = SPARK_KEYE_VL_MODEL_V_DIM;
    c->dense_inter = SPARK_KEYE_VL_MODEL_DENSE_INTER;
    c->moe_inter = SPARK_KEYE_VL_MODEL_MOE_INTER;
    c->experts = SPARK_KEYE_VL_MODEL_EXPERTS;
    c->top_k = SPARK_KEYE_VL_MODEL_TOP_K;
    c->n_group = SPARK_KEYE_VL_MODEL_N_GROUP;
    c->topk_group = SPARK_KEYE_VL_MODEL_TOPK_GROUP;
    c->rope_theta = (float)SPARK_KEYE_VL_MODEL_ROPE_THETA;
    c->yarn_orig = (uint32_t)SPARK_KEYE_VL_MODEL_YARN_ORIG;
    c->yarn_factor = (float)SPARK_KEYE_VL_MODEL_YARN_FACTOR;
    c->yarn_beta_fast = (float)SPARK_KEYE_VL_MODEL_YARN_BETA_FAST;
    c->yarn_beta_slow = (float)SPARK_KEYE_VL_MODEL_YARN_BETA_SLOW;
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    tok = SparkJsonFindObjectMember(&doc, root, "model_type");
    if (tok < 0 || SparkJsonCopyString(&doc, tok, &mtype) != SPARK_STATUS_OK || (strcmp(mtype, "KeyeVL") != 0 && strcmp(mtype, "deepseek_v3") != 0))
    {
        free(mtype);
        SparkJsonDocumentDestroy(&doc);
        return false;
    }
    free(mtype);
    {
        const SpJsonU32Field uf[] = {
            {"hidden_size", &c->hidden}, {"num_hidden_layers", &c->layers}, {"first_k_dense_replace", &c->dense_layers}, {"vocab_size", &c->vocab},
            {"num_attention_heads", &c->heads}, {"q_lora_rank", &c->q_lora}, {"kv_lora_rank", &c->kv_lora}, {"qk_nope_head_dim", &c->qk_nope},
            {"qk_rope_head_dim", &c->qk_rope}, {"v_head_dim", &c->v_dim}, {"intermediate_size", &c->dense_inter}, {"moe_intermediate_size", &c->moe_inter},
            {"n_routed_experts", &c->experts}, {"num_experts_per_tok", &c->top_k}, {"n_group", &c->n_group}, {"topk_group", &c->topk_group}
        };
        bool jok = SpJsonU32Fields(&doc, root, uf, sizeof(uf) / sizeof(uf[0])) && SpR1JsonF32(&doc, root, "rope_theta", &c->rope_theta);
        rs = SparkJsonFindObjectMember(&doc, root, "rope_scaling");
        if (rs >= 0) jok = jok && SpR1JsonF32(&doc, rs, "factor", &c->yarn_factor) && SpR1JsonU32(&doc, rs, "original_max_position_embeddings", &c->yarn_orig) &&
                           SpR1JsonF32(&doc, rs, "beta_fast", &c->yarn_beta_fast) && SpR1JsonF32(&doc, rs, "beta_slow", &c->yarn_beta_slow);
        SparkJsonDocumentDestroy(&doc);
        return jok && c->hidden > 0u && c->layers > 0u && c->dense_layers <= c->layers && c->vocab > 0u && c->heads > 0u && c->q_lora > 0u && c->kv_lora > 0u &&
               c->qk_nope > 0u && c->qk_rope >= 2u && (c->qk_rope % 2u) == 0u && c->qk_rope <= 128u && c->v_dim > 0u && c->dense_inter > 0u && c->yarn_orig > 0u &&
               (c->dense_layers == c->layers || (c->moe_inter > 0u && c->experts > 0u && c->top_k > 0u && c->top_k <= c->experts &&
                   c->n_group > 0u && c->topk_group > 0u && c->topk_group <= c->n_group && (c->experts % c->n_group) == 0u)) &&
               isfinite(c->rope_theta) && c->rope_theta > 1.0f && isfinite(c->yarn_factor) && c->yarn_factor > 0.0f &&
               isfinite(c->yarn_beta_fast) && c->yarn_beta_fast > 0.0f && isfinite(c->yarn_beta_slow) && c->yarn_beta_slow > 0.0f && c->yarn_beta_fast >= c->yarn_beta_slow;
    }
}

static bool SpKeyeEmitYarnInvFreq(SpRankWriter *w, const SpKeyeCfg *c)
{
    const uint32_t half = c->qk_rope / 2u;
    float inv_buf[64];
    uint32_t sh[1] = { half };
    return SpComputeYarnInvFreq(c->qk_rope, (double)c->rope_theta, (double)c->yarn_orig,
               (double)c->yarn_factor, (double)c->yarn_beta_fast, (double)c->yarn_beta_slow, true, inv_buf) &&
           SpWriterAppendEntry(w, "yarn_inv_freq", "f32", sh, 1u, inv_buf, (size_t)half * sizeof(float), false, 0.0f);
}

static bool SpKeyeEmitGateUp(SpRankWriter *w, const SpCheckpoint *ckpt, const char *g_pfx, const char *u_pfx,
    const char *dst, uint32_t tot_r, uint32_t cols, uint32_t r0, uint32_t nr, bool is_fp8)
{
    char gs[SP_NAME_CAP + 16], us[SP_NAME_CAP + 16];
    if (is_fp8) return SpE55EmitFp8GateUp(w, ckpt, g_pfx, u_pfx, dst, tot_r, cols, r0, nr);
    snprintf(gs, sizeof(gs), "%s.weight", g_pfx);
    snprintf(us, sizeof(us), "%s.weight", u_pfx);
    return SpGc4EmitBf16GateUp(w, ckpt, gs, us, dst, tot_r, cols, r0, nr);
}

static bool SpKeyeEmitLayer(SpRankWriter *w, const SpCheckpoint *ckpt, const SpKeyeCfg *c, uint32_t l, uint32_t rank, uint32_t tp, bool is_fp8)
{
    const uint32_t H = c->hidden, lh = c->heads / tp, h0 = rank * lh, qk = c->qk_nope + c->qk_rope, slot = c->kv_lora + c->qk_rope;
    const uint32_t d_rows = c->dense_inter / tp, sh_rows = c->moe_inter / tp, le = c->experts / tp, exp0 = rank * le;
    char s1[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "model.layers.%u.input_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, H, 1u, 0u, H, true);
    snprintf(s1, sizeof(s1), "model.layers.%u.post_attention_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, H, 1u, 0u, H, true);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_proj", l); snprintf(d1, sizeof(d1), "layers.%u.attn_q_a", l);
    ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, c->q_lora, H, 0u, c->q_lora, 0u, H, is_fp8);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attn_q_a_norm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->q_lora, 1u, 0u, c->q_lora, true);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_b_proj", l); snprintf(d1, sizeof(d1), "layers.%u.attn_q_b", l);
    ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, c->heads * qk, c->q_lora, h0 * qk, lh * qk, 0u, c->q_lora, is_fp8);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_proj_with_mqa", l); snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a", l);
    ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, slot, H, 0u, slot, 0u, H, is_fp8);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a_norm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->kv_lora, 1u, 0u, c->kv_lora, true);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_b_proj", l);
    snprintf(d1, sizeof(d1), "layers.%u.attn_uk", l); snprintf(d2, sizeof(d2), "layers.%u.attn_uv", l);
    ok = ok && SpE55EmitDsaKvB(w, ckpt, s1, d1, d2, c->heads, h0, lh, c->qk_nope, c->v_dim, c->kv_lora);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.o_proj", l); snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
    ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, H, c->heads * c->v_dim, 0u, H, h0 * c->v_dim, lh * c->v_dim, is_fp8);
    if (l < c->dense_layers)
    {
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj", l); snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj", l);
        snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
        ok = ok && SpKeyeEmitGateUp(w, ckpt, s1, s2, d1, c->dense_inter, H, rank * d_rows, d_rows, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj", l); snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
        ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, H, c->dense_inter, 0u, H, rank * d_rows, d_rows, is_fp8);
    }
    else
    {
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.weight", l); snprintf(d1, sizeof(d1), "layers.%u.router", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->experts, H, 0u, c->experts, false);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.e_score_correction_bias", l); snprintf(d1, sizeof(d1), "layers.%u.router_bias", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.shared_experts.gate_proj", l);
        snprintf(s2, sizeof(s2), "model.layers.%u.mlp.shared_experts.up_proj", l);
        snprintf(d1, sizeof(d1), "layers.%u.shared_gate_up", l);
        ok = ok && SpKeyeEmitGateUp(w, ckpt, s1, s2, d1, c->moe_inter, H, rank * sh_rows, sh_rows, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.shared_experts.down_proj", l); snprintf(d1, sizeof(d1), "layers.%u.shared_down", l);
        ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, H, c->moe_inter, 0u, H, rank * sh_rows, sh_rows, is_fp8);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l); ok = ok && SpGc4EmitExperts(w, ckpt, l, "gate_proj", d1, exp0, le, c->moe_inter, H, is_fp8);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l); ok = ok && SpGc4EmitExperts(w, ckpt, l, "up_proj", d1, exp0, le, c->moe_inter, H, is_fp8);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l); ok = ok && SpGc4EmitExperts(w, ckpt, l, "down_proj", d1, exp0, le, H, c->moe_inter, is_fp8);
    }
    return ok;
}

static bool SpKeyePackRank(const SpCheckpoint *ckpt, const SpKeyeCfg *c, const char *out_dir, const char *pack_name, uint32_t tp, uint32_t rank, bool is_fp8)
{
    const uint32_t vr = c->vocab / tp, le = c->experts / tp;
    SpRankWriter w;
    char cfg[1024];
    uint32_t l;
    bool ok;
    memset(&w, 0, sizeof(w));
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%u.sp", out_dir, pack_name, is_fp8 ? "fp8" : "bf16", tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
    w.payload_fp = fopen(w.payload_path, "wb");
    if (w.payload_fp == 0) return false;
    ok = SpKeyeEmitYarnInvFreq(&w, c) &&
         SpR1EmitBf16Rows(&w, ckpt, "model.embed_tokens.weight", "embed", c->vocab, c->hidden, rank * vr, vr, false) &&
         SpR1EmitBf16Rows(&w, ckpt, "lm_head.weight", "head", c->vocab, c->hidden, rank * vr, vr, false) &&
         SpR1EmitBf16Rows(&w, ckpt, "model.norm.weight", "final_norm", c->hidden, 1u, 0u, c->hidden, true);
    for (l = 0u; ok && l < c->layers; ++l) ok = SpKeyeEmitLayer(&w, ckpt, c, l, rank, tp, is_fp8);
    snprintf(cfg, sizeof(cfg),
        "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"dense_layers\":%u,\"heads\":%u,"
        "\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"experts\":%u,\"local_experts\":%u,"
        "\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"is_fp8\":%u}",
        tp, rank, c->hidden, c->layers, c->dense_layers, c->heads, vr, c->dense_inter / tp,
        c->moe_inter / tp, c->experts, le, rank * le, c->top_k, c->moe_inter, is_fp8 ? 1u : 0u);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, is_fp8 ? "fp8" : "bf16");
    free(w.entries);
    return ok;
}

static int SpCmdPackKeyeVl(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "keye_vl";
    uint32_t tp = 16u, r, r_beg, r_end;
    int32_t only_rank = -1;
    int i;
    SpKeyeCfg c;
    SpCheckpoint ckpt;
    bool is_fp8 = false, ok = true, aok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &only_rank);
        else { fprintf(stderr, "sparkpipe_pack pack-keye-vl: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || !SpIsSafeName(pack_name) ||
        (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || only_rank >= (int32_t)tp)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-keye-vl --source <dir> --out <dir> [--tp 16] [--rank R] [--name keye_vl]\n");
        return 2;
    }
    if (!SpKeyeParseConfig(source_dir, &c)) return 1;
    if ((c.vocab % tp) != 0u || (c.dense_layers < c.layers && (c.experts % tp) != 0u) || (c.heads % tp) != 0u ||
        (c.dense_inter % tp) != 0u || (c.dense_layers < c.layers && (c.moe_inter % tp) != 0u))
    {
        fprintf(stderr, "sparkpipe_pack pack-keye-vl: invalid tp=%u rank=%d for Keye-VL geometry\n", tp, only_rank);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    {
        const SpTensorMeta *probe = SpFindTensor(&ckpt, "model.layers.0.self_attn.q_a_proj.weight");
        if (probe != 0 && probe->dtype == SP_DTYPE_F8_E4M3) is_fp8 = true;
    }
    if (!SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    r_beg = only_rank >= 0 ? (uint32_t)only_rank : 0u;
    r_end = only_rank >= 0 ? (uint32_t)only_rank + 1u : tp;
    for (r = r_beg; ok && r < r_end; ++r) ok = SpKeyePackRank(&ckpt, &c, out_dir, pack_name, tp, r, is_fp8);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
