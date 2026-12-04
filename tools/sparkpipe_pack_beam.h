#pragma once

#include "sparkpipe/spark_beam_model.h"

typedef struct SpBeamCfg
{
    uint32_t hidden, layers, full_layers, dense_layers, vocab, heads, kv_heads, head_dim;
    uint32_t window, dense_inter, moe_inter, experts, top_k, n_group, topk_group;
} SpBeamCfg;

static bool SpBeamParseConfig(const char *source_dir, SpBeamCfg *c)
{
    char path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root, tok, arr;
    char *mtype = 0;
    size_t i, n;
    memset(c, 0, sizeof(*c));
    c->hidden = SPARK_BEAM_MODEL_HIDDEN;
    c->layers = SPARK_BEAM_MODEL_LAYERS;
    c->full_layers = SPARK_BEAM_MODEL_FULL_LAYERS;
    c->dense_layers = SPARK_BEAM_MODEL_DENSE_LAYERS;
    c->vocab = SPARK_BEAM_MODEL_VOCAB;
    c->heads = SPARK_BEAM_MODEL_HEADS;
    c->kv_heads = SPARK_BEAM_MODEL_KV_HEADS;
    c->head_dim = SPARK_BEAM_MODEL_HEAD_DIM;
    c->window = SPARK_BEAM_MODEL_WINDOW;
    c->dense_inter = SPARK_BEAM_MODEL_DENSE_INTER;
    c->moe_inter = SPARK_BEAM_MODEL_MOE_INTER;
    c->experts = SPARK_BEAM_MODEL_EXPERTS;
    c->top_k = SPARK_BEAM_MODEL_TOP_K;
    c->n_group = SPARK_BEAM_MODEL_N_GROUP;
    c->topk_group = SPARK_BEAM_MODEL_TOPK_GROUP;
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    tok = SparkJsonFindObjectMember(&doc, root, "model_type");
    if (tok < 0 || SparkJsonCopyString(&doc, tok, &mtype) != SPARK_STATUS_OK || strcmp(mtype, "beam") != 0)
    {
        free(mtype);
        SparkJsonDocumentDestroy(&doc);
        return false;
    }
    free(mtype);
    SpR1JsonU32(&doc, root, "hidden_size", &c->hidden);
    SpR1JsonU32(&doc, root, "num_hidden_layers", &c->layers);
    SpR1JsonU32(&doc, root, "vocab_size", &c->vocab);
    SpR1JsonU32(&doc, root, "num_attention_heads", &c->heads);
    SpR1JsonU32(&doc, root, "num_key_value_heads", &c->kv_heads);
    SpR1JsonU32(&doc, root, "head_dim", &c->head_dim);
    SpR1JsonU32(&doc, root, "sliding_window", &c->window);
    SpR1JsonU32(&doc, root, "intermediate_size", &c->dense_inter);
    SpR1JsonU32(&doc, root, "moe_intermediate_size", &c->moe_inter);
    SpR1JsonU32(&doc, root, "num_experts", &c->experts);
    SpR1JsonU32(&doc, root, "num_experts_per_tok", &c->top_k);
    SpR1JsonU32(&doc, root, "n_group", &c->n_group);
    SpR1JsonU32(&doc, root, "topk_group", &c->topk_group);
    arr = SparkJsonFindObjectMember(&doc, root, "layer_types");
    if (arr >= 0)
    {
        uint32_t fc = 0u;
        n = SparkJsonGetArrayElementCount(&doc, arr);
        for (i = 0u; i < n; ++i)
            if (SparkJsonStringEquals(&doc, SparkJsonGetArrayElement(&doc, arr, i), "full_attention")) fc++;
        c->full_layers = fc;
    }
    arr = SparkJsonFindObjectMember(&doc, root, "mlp_layer_types");
    if (arr >= 0)
    {
        uint32_t dc = 0u;
        n = SparkJsonGetArrayElementCount(&doc, arr);
        for (i = 0u; i < n; ++i)
            if (SparkJsonStringEquals(&doc, SparkJsonGetArrayElement(&doc, arr, i), "dense")) dc++;
        c->dense_layers = dc;
    }
    SparkJsonDocumentDestroy(&doc);
    return c->hidden > 0u && c->layers > 0u && c->vocab > 0u && c->heads > 0u && c->kv_heads > 0u && c->head_dim > 0u;
}

static void SpBeamQuantBf16RowsFp8(const uint16_t *bf16, uint32_t rows, uint32_t cols, uint8_t *q, float *sc)
{
    const uint32_t groups = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    uint32_t r, g;
    for (r = 0u; r < rows; ++r)
    {
        const uint16_t *src = bf16 + (size_t)r * cols;
        uint8_t *dst = q + (size_t)r * cols;
        float *srow = sc + (size_t)r * groups;
        for (g = 0u; g < groups; ++g)
        {
            const uint32_t c0 = g * SP_FP8_E4M3_GROUP;
            const uint32_t c1 = (c0 + SP_FP8_E4M3_GROUP < cols) ? (c0 + SP_FP8_E4M3_GROUP) : cols;
            float amax = 0.0f, scale, inv;
            uint32_t c;
            for (c = c0; c < c1; ++c)
            {
                const float a = fabsf(SpBf16ToF32(src[c]));
                if (a > amax) amax = a;
            }
            scale = amax > 0.0f ? (amax / SP_FP8_E4M3_MAX) : 1.0f;
            inv = 1.0f / scale;
            srow[g] = scale;
            for (c = c0; c < c1; ++c) dst[c] = SpF32ToFp8E4M3(SpBf16ToF32(src[c]) * inv);
        }
    }
}

static bool SpBeamEmitBf16Buf(SpRankWriter *w, const char *dst, const uint16_t *bf16,
    const uint32_t *shape, uint32_t ndim, uint32_t total_rows, uint32_t cols, bool is_fp8)
{
    if (!is_fp8)
        return SpWriterAppendEntry(w, dst, "bf16", shape, ndim, bf16, (size_t)total_rows * cols * sizeof(uint16_t), false, 0.0f);
    {
        const uint32_t groups = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
        uint8_t *q = (uint8_t *)malloc((size_t)total_rows * cols * sizeof(uint8_t));
        float *sc = (float *)malloc((size_t)total_rows * groups * sizeof(float));
        char sname[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t sshape[4] = { 0u, 0u, 0u, 0u };
        bool ok = (q != 0 && sc != 0 && ndim >= 2u && ndim <= 4u);
        if (ok)
        {
            uint32_t d;
            for (d = 0u; d < ndim; ++d) sshape[d] = shape[d];
            sshape[ndim - 1u] = groups;
            SpBeamQuantBf16RowsFp8(bf16, total_rows, cols, q, sc);
            snprintf(sname, sizeof(sname), "%s.scale", dst);
            ok = SpWriterAppendEntry(w, dst, "fp8_e4m3", shape, ndim, q, (size_t)total_rows * cols * sizeof(uint8_t), false, 0.0f) &&
                 SpWriterAppendEntry(w, sname, "f32", sshape, ndim, sc, (size_t)total_rows * groups * sizeof(float), false, 0.0f);
        }
        free(q);
        free(sc);
        return ok;
    }
}

static bool SpBeamCopyBf16Cols(const SpCheckpoint *ckpt, const char *src_name, uint32_t rows, uint32_t src_cols,
    uint32_t col0, uint32_t cols, uint16_t *dst)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpR1Raw(ckpt, src_name, (uint64_t)rows * src_cols, &tm);
    uint32_t r, c;
    if (raw == 0 || col0 + cols > src_cols) return false;
    for (r = 0u; r < rows; ++r)
    {
        if (tm->dtype == SP_DTYPE_BF16)
            memcpy(dst + (size_t)r * cols, raw + ((size_t)r * src_cols + col0) * sizeof(uint16_t), (size_t)cols * sizeof(uint16_t));
        else
            for (c = 0u; c < cols; ++c)
                dst[(size_t)r * cols + c] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)r * src_cols + col0 + c));
    }
    return true;
}

static bool SpBeamEmitRowLinear(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t tot_r, uint32_t cols, uint32_t r0, uint32_t nr, bool is_fp8)
{
    uint16_t *buf = (uint16_t *)malloc((size_t)nr * cols * sizeof(uint16_t));
    uint32_t sh[2] = { nr, cols };
    bool ok = buf != 0 && SpR1CopyBf16Rows(ckpt, src, tot_r, cols, r0, nr, buf) &&
              SpBeamEmitBf16Buf(w, dst, buf, sh, 2u, nr, cols, is_fp8);
    free(buf);
    return ok;
}

static bool SpBeamEmitColLinear(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t rows, uint32_t tot_c, uint32_t c0, uint32_t nc, bool is_fp8)
{
    uint16_t *buf = (uint16_t *)malloc((size_t)rows * nc * sizeof(uint16_t));
    uint32_t sh[2] = { rows, nc };
    bool ok = buf != 0 && SpBeamCopyBf16Cols(ckpt, src, rows, tot_c, c0, nc, buf) &&
              SpBeamEmitBf16Buf(w, dst, buf, sh, 2u, rows, nc, is_fp8);
    free(buf);
    return ok;
}

static bool SpBeamEmitQkv(SpRankWriter *w, const SpCheckpoint *ckpt, const SpBeamCfg *c,
    uint32_t l, uint32_t r0, uint32_t nr, bool is_fp8)
{
    const uint32_t H = c->hidden, qw = c->heads * c->head_dim, kvw = c->kv_heads * c->head_dim;
    char sq[SP_NAME_CAP], sk[SP_NAME_CAP], sv[SP_NAME_CAP], dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint16_t *buf = (uint16_t *)malloc((size_t)nr * H * sizeof(uint16_t));
    uint32_t sh[2] = { nr, H }, done = 0u;
    bool ok = (buf != 0);
    snprintf(sq, sizeof(sq), "model.layers.%u.self_attn.q_proj.weight", l);
    snprintf(sk, sizeof(sk), "model.layers.%u.self_attn.k_proj.weight", l);
    snprintf(sv, sizeof(sv), "model.layers.%u.self_attn.v_proj.weight", l);
    snprintf(dst, sizeof(dst), "layers.%u.attn_qkv", l);
    while (ok && done < nr)
    {
        const uint32_t g = r0 + done;
        const char *sname = 0;
        uint32_t tot_r = 0u, loc_r0 = 0u, take = 0u;
        if (g < qw) { sname = sq; tot_r = qw; loc_r0 = g; take = qw - g; }
        else if (g < qw + kvw) { sname = sk; tot_r = kvw; loc_r0 = g - qw; take = qw + kvw - g; }
        else { sname = sv; tot_r = kvw; loc_r0 = g - qw - kvw; take = qw + 2u * kvw - g; }
        if (take > nr - done) take = nr - done;
        ok = SpR1CopyBf16Rows(ckpt, sname, tot_r, H, loc_r0, take, buf + (size_t)done * H);
        done += take;
    }
    ok = ok && SpBeamEmitBf16Buf(w, dst, buf, sh, 2u, nr, H, is_fp8);
    free(buf);
    return ok;
}

static bool SpBeamEmitGateUp(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l,
    uint32_t tot_r, uint32_t H, uint32_t r0, uint32_t nr, bool is_fp8)
{
    char sg[SP_NAME_CAP], su[SP_NAME_CAP], dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint16_t *buf = (uint16_t *)malloc((size_t)2u * nr * H * sizeof(uint16_t));
    uint32_t sh[2] = { 2u * nr, H };
    bool ok = (buf != 0);
    snprintf(sg, sizeof(sg), "model.layers.%u.mlp.gate_proj.weight", l);
    snprintf(su, sizeof(su), "model.layers.%u.mlp.up_proj.weight", l);
    snprintf(dst, sizeof(dst), "layers.%u.ffn_gate_up", l);
    ok = ok && SpR1CopyBf16Rows(ckpt, sg, tot_r, H, r0, nr, buf) &&
         SpR1CopyBf16Rows(ckpt, su, tot_r, H, r0, nr, buf + (size_t)nr * H) &&
         SpBeamEmitBf16Buf(w, dst, buf, sh, 2u, 2u * nr, H, is_fp8);
    free(buf);
    return ok;
}

static bool SpBeamEmitExperts(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l,
    const char *proj, const char *dst, uint32_t exp0, uint32_t loc_e, uint32_t rows, uint32_t cols, bool is_fp8)
{
    char src[SP_NAME_CAP], sname[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh[3] = { loc_e, rows, cols }, e;
    if (!is_fp8)
    {
        uint16_t *buf = (uint16_t *)malloc((size_t)loc_e * rows * cols * sizeof(uint16_t));
        bool ok = (buf != 0);
        for (e = 0u; ok && e < loc_e; ++e)
        {
            snprintf(src, sizeof(src), "model.layers.%u.mlp.experts.%u.%s.weight", l, exp0 + e, proj);
            ok = SpR1CopyBf16Rows(ckpt, src, rows, cols, 0u, rows, buf + (size_t)e * rows * cols);
        }
        ok = ok && SpWriterAppendEntry(w, dst, "bf16", sh, 3u, buf, (size_t)loc_e * rows * cols * sizeof(uint16_t), false, 0.0f);
        free(buf);
        return ok;
    }
    {
        const uint32_t groups = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
        uint32_t ssh[3] = { loc_e, rows, groups };
        uint16_t *tmp = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
        uint8_t *q = (uint8_t *)malloc((size_t)loc_e * rows * cols * sizeof(uint8_t));
        float *sc = (float *)malloc((size_t)loc_e * rows * groups * sizeof(float));
        bool ok = (tmp != 0 && q != 0 && sc != 0);
        for (e = 0u; ok && e < loc_e; ++e)
        {
            snprintf(src, sizeof(src), "model.layers.%u.mlp.experts.%u.%s.weight", l, exp0 + e, proj);
            ok = SpR1CopyBf16Rows(ckpt, src, rows, cols, 0u, rows, tmp);
            if (ok) SpBeamQuantBf16RowsFp8(tmp, rows, cols, q + (size_t)e * rows * cols, sc + (size_t)e * rows * groups);
        }
        snprintf(sname, sizeof(sname), "%s.scale", dst);
        ok = ok && SpWriterAppendEntry(w, dst, "fp8_e4m3", sh, 3u, q, (size_t)loc_e * rows * cols * sizeof(uint8_t), false, 0.0f) &&
             SpWriterAppendEntry(w, sname, "f32", ssh, 3u, sc, (size_t)loc_e * rows * groups * sizeof(float), false, 0.0f);
        free(tmp);
        free(q);
        free(sc);
        return ok;
    }
}

static bool SpBeamPackRank(const SpCheckpoint *ckpt, const SpBeamCfg *c, const char *out_dir,
    const char *pack_name, uint32_t tp, uint32_t rank, bool is_fp8)
{
    const uint32_t H = c->hidden, V = c->vocab, vr = V / tp;
    const uint32_t lh = c->heads / tp, rw = lh * c->head_dim;
    const uint32_t fqkv = (c->heads + 2u * c->kv_heads) * c->head_dim, qkv_r = fqkv / tp;
    const uint32_t dr = c->dense_inter / tp, loc_e = c->experts / tp, exp0 = rank * loc_e;
    SpRankWriter w;
    char s1[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], cfg[512];
    uint32_t l;
    bool ok;
    memset(&w, 0, sizeof(w));
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%u.sp",
        out_dir, pack_name, is_fp8 ? "fp8_e4m3" : "bf16", tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    ok = ok && SpR1EmitBf16Rows(&w, ckpt, "model.embed_tokens.weight", "embed", V, H, rank * vr, vr, false);
    ok = ok && SpR1EmitBf16Rows(&w, ckpt, "lm_head.weight", "head", V, H, rank * vr, vr, false);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.norm.weight", "head_norm", H, 0u, H, 0u);
    for (l = 0u; ok && l < c->layers; ++l)
    {
        snprintf(s1, sizeof(s1), "model.layers.%u.input_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, H, 0u, H, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.post_attention_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.post_attn_norm", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, H, 0u, H, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.pre_feedforward_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.pre_ffn_norm", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, H, 0u, H, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.post_feedforward_layernorm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.post_ffn_norm", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, H, 0u, H, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.q_norm", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->head_dim, 0u, c->head_dim, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.k_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.k_norm", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->head_dim, 0u, c->head_dim, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.gate_bias", l); snprintf(d1, sizeof(d1), "layers.%u.attn_gate_bias", l);
        ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->heads, rank * lh, lh, 0u);
        ok = ok && SpBeamEmitQkv(&w, ckpt, c, l, rank * qkv_r, qkv_r, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.gate_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attn_gate", l);
        ok = ok && SpBeamEmitRowLinear(&w, ckpt, s1, d1, c->heads * c->head_dim, H, rank * rw, rw, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.o_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
        ok = ok && SpBeamEmitColLinear(&w, ckpt, s1, d1, H, c->heads * c->head_dim, rank * rw, rw, is_fp8);
        if (l < c->dense_layers)
        {
            ok = ok && SpBeamEmitGateUp(&w, ckpt, l, c->dense_inter, H, rank * dr, dr, is_fp8);
            snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
            ok = ok && SpBeamEmitColLinear(&w, ckpt, s1, d1, H, c->dense_inter, rank * dr, dr, is_fp8);
        }
        else
        {
            snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.weight", l); snprintf(d1, sizeof(d1), "layers.%u.router", l);
            ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->experts * H, 0u, c->experts, H);
            snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.e_score_correction_bias", l); snprintf(d1, sizeof(d1), "layers.%u.router_bias", l);
            ok = ok && SpR1EmitF32(&w, ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
            snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l);
            ok = ok && SpBeamEmitExperts(&w, ckpt, l, "gate_proj", d1, exp0, loc_e, c->moe_inter, H, is_fp8);
            snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l);
            ok = ok && SpBeamEmitExperts(&w, ckpt, l, "up_proj", d1, exp0, loc_e, c->moe_inter, H, is_fp8);
            snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l);
            ok = ok && SpBeamEmitExperts(&w, ckpt, l, "down_proj", d1, exp0, loc_e, H, c->moe_inter, is_fp8);
        }
    }
    snprintf(cfg, sizeof(cfg),
        "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"full_layers\":%u,\"dense_layers\":%u,"
        "\"vocab_rows\":%u,\"dense_rows\":%u,\"sliding_window\":%u,\"experts\":%u,\"local_experts\":%u,"
        "\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"is_fp8\":%u}",
        tp, rank, H, c->layers, c->full_layers, c->dense_layers, vr, dr, c->window,
        c->experts, loc_e, exp0, c->top_k, c->moe_inter, is_fp8 ? 1u : 0u);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
    else SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, is_fp8 ? "fp8_e4m3" : "bf16");
    free(w.entries);
    return ok;
}

static int SpCmdPackBeam(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "beam", *dtype = "bf16";
    uint32_t tp = 16u;
    int single_rank = -1, i;
    SpBeamCfg cfg;
    SpCheckpoint ckpt;
    bool is_fp8 = false, ok = true;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) dtype = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) tp = (uint32_t)strtoul(argv[++i], 0, 10);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) single_rank = atoi(argv[++i]);
        else { fprintf(stderr, "sparkpipe_pack pack-beam: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (strcmp(dtype, "fp8") == 0 || strcmp(dtype, "fp8_e4m3") == 0) is_fp8 = true;
    else if (strcmp(dtype, "bf16") != 0)
    {
        fprintf(stderr, "sparkpipe_pack pack-beam: unsupported --dtype '%s' (expected bf16 or fp8)\n", dtype);
        return 2;
    }
    if (!source_dir || !out_dir || (tp != 16u && tp != 1u) || !SpIsSafeName(pack_name) ||
        (single_rank >= 0 && (uint32_t)single_rank >= tp))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-beam --source <dir> --out <dir> [--tp 16|1] [--rank R] [--dtype bf16|fp8] [--name <prefix>]\n");
        return 2;
    }
    if (!SpBeamParseConfig(source_dir, &cfg))
    {
        fprintf(stderr, "sparkpipe_pack pack-beam: could not parse Beam config in %s/config.json\n", source_dir);
        return 1;
    }
    if ((cfg.vocab % tp) != 0u || (cfg.heads % tp) != 0u || (((cfg.heads + 2u * cfg.kv_heads) * cfg.head_dim) % tp) != 0u ||
        (cfg.dense_inter % tp) != 0u || (cfg.experts % tp) != 0u)
    {
        fprintf(stderr, "sparkpipe_pack pack-beam: config dimensions do not divide evenly by tp=%u\n", tp);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt) || !SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    if (single_rank >= 0) ok = SpBeamPackRank(&ckpt, &cfg, out_dir, pack_name, tp, (uint32_t)single_rank, is_fp8);
    else for (uint32_t r = 0u; ok && r < tp; ++r) ok = SpBeamPackRank(&ckpt, &cfg, out_dir, pack_name, tp, r, is_fp8);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
