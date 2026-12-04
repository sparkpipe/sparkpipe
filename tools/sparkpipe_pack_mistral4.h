#pragma once

#include "sparkpipe/spark_mistral4_model.h"

typedef struct SpM4Cfg
{
    uint32_t hidden, layers, vocab, heads, head_dim, dense_inter, kv_lora, qk_nope, qk_rope, v_dim;
    uint32_t experts, top_k, moe_inter, shared_inter, idx_heads, idx_dim, idx_topk;
    uint32_t mtp_layers, mtp_depth, mtp_window, mtp_markov, mtp_taps;
    float norm_eps, softcap, rope_theta;
} SpM4Cfg;

static bool SpM4ParseParams(const char *source_dir, SpM4Cfg *c)
{
    char path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root, dsa, moe, mtp, ds;
    bool jok = true;
    memset(c, 0, sizeof(*c));
    c->hidden = SPARK_MISTRAL4_MODEL_HIDDEN; c->layers = SPARK_MISTRAL4_MODEL_LAYERS;
    c->vocab = SPARK_MISTRAL4_MODEL_VOCAB; c->heads = SPARK_MISTRAL4_MODEL_HEADS;
    c->head_dim = SPARK_MISTRAL4_MODEL_HEAD_DIM; c->dense_inter = SPARK_MISTRAL4_MODEL_DENSE_INTER;
    c->kv_lora = SPARK_MISTRAL4_MODEL_LATENT; c->qk_nope = SPARK_MISTRAL4_MODEL_QK_NOPE_ROPE;
    c->qk_rope = SPARK_MISTRAL4_MODEL_QK_ROPE; c->v_dim = SPARK_MISTRAL4_MODEL_V_HEAD_DIM;
    c->experts = SPARK_MISTRAL4_MODEL_EXPERTS; c->top_k = SPARK_MISTRAL4_MODEL_TOP_K;
    c->moe_inter = SPARK_MISTRAL4_MODEL_MOE_INTER; c->shared_inter = SPARK_MISTRAL4_MODEL_SHARED_INTER;
    c->idx_heads = SPARK_MISTRAL4_MODEL_INDEX_HEADS; c->idx_dim = SPARK_MISTRAL4_MODEL_INDEX_DIM;
    c->idx_topk = SPARK_MISTRAL4_MODEL_INDEX_TOPK; c->mtp_layers = SPARK_MISTRAL4_MODEL_MTP_LAYERS;
    c->mtp_depth = SPARK_MISTRAL4_MODEL_MTP_DEPTH; c->mtp_window = SPARK_MISTRAL4_MODEL_MTP_WINDOW;
    c->mtp_markov = SPARK_MISTRAL4_MODEL_MTP_MARKOV_RANK; c->mtp_taps = SPARK_MISTRAL4_MODEL_MTP_TAPS;
    c->norm_eps = SPARK_MISTRAL4_MODEL_RMS_EPS; c->softcap = SPARK_MISTRAL4_MODEL_LOGIT_SOFTCAP;
    c->rope_theta = (float)SPARK_MISTRAL4_MODEL_ROPE_THETA;
    snprintf(path, sizeof(path), "%s/params.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK)
    {
        snprintf(path, sizeof(path), "%s/config.json", source_dir);
        SparkJsonDocumentReset(&doc);
        if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    }
    root = SparkJsonGetRootToken(&doc);
    jok = SpR1JsonU32(&doc, root, "dim", &c->hidden) && jok;
    jok = SpR1JsonU32(&doc, root, "n_layers", &c->layers) && jok;
    jok = SpR1JsonU32(&doc, root, "vocab_size", &c->vocab) && jok;
    jok = SpR1JsonU32(&doc, root, "n_heads", &c->heads) && jok;
    jok = SpR1JsonU32(&doc, root, "head_dim", &c->head_dim) && jok;
    jok = SpR1JsonU32(&doc, root, "hidden_dim", &c->dense_inter) && jok;
    jok = SpR1JsonU32(&doc, root, "kv_lora_rank", &c->kv_lora) && jok;
    jok = SpR1JsonU32(&doc, root, "qk_nope_head_dim", &c->qk_nope) && jok;
    jok = SpR1JsonU32(&doc, root, "qk_rope_head_dim", &c->qk_rope) && jok;
    jok = SpR1JsonU32(&doc, root, "v_head_dim", &c->v_dim) && jok;
    jok = SpR1JsonF32(&doc, root, "norm_eps", &c->norm_eps) && jok;
    jok = SpR1JsonF32(&doc, root, "softmax_tanh_gating", &c->softcap) && jok;
    jok = SpR1JsonF32(&doc, root, "rope_theta", &c->rope_theta) && jok;
    dsa = SparkJsonFindObjectMember(&doc, root, "dsa");
    if (dsa >= 0)
    {
        jok = SpR1JsonU32(&doc, dsa, "n_heads", &c->idx_heads) && jok;
        jok = SpR1JsonU32(&doc, dsa, "head_dim", &c->idx_dim) && jok;
        jok = SpR1JsonU32(&doc, dsa, "topk", &c->idx_topk) && jok;
    }
    moe = SparkJsonFindObjectMember(&doc, root, "moe");
    if (moe >= 0)
    {
        uint32_t nsh = 1u;
        jok = SpR1JsonU32(&doc, moe, "num_experts", &c->experts) && jok;
        jok = SpR1JsonU32(&doc, moe, "num_experts_per_tok", &c->top_k) && jok;
        jok = SpR1JsonU32(&doc, moe, "expert_hidden_dim", &c->moe_inter) && jok;
        jok = SpR1JsonU32(&doc, moe, "num_shared_experts", &nsh) && jok;
        if (nsh == 0u || c->moe_inter == 0u || c->moe_inter > UINT32_MAX / nsh) jok = false;
        else c->shared_inter = c->moe_inter * nsh;
    }
    mtp = SparkJsonFindObjectMember(&doc, root, "mtp");
    if (mtp >= 0)
    {
        jok = SpR1JsonU32(&doc, mtp, "n_layers", &c->mtp_layers) && jok;
        jok = SpR1JsonU32(&doc, mtp, "depth", &c->mtp_depth) && jok;
        ds = SparkJsonFindObjectMember(&doc, mtp, "dspark");
        if (ds >= 0) jok = SpR1JsonU32(&doc, ds, "markov_rank", &c->mtp_markov) && jok;
    }
    SparkJsonDocumentDestroy(&doc);
    return jok && c->hidden >= SP_FP8_E4M3_GROUP && (c->hidden % SP_FP8_E4M3_GROUP) == 0u &&
           c->layers > 0u && c->vocab > 0u && c->heads > 0u && c->head_dim > 0u &&
           c->kv_lora > 0u && c->qk_nope > 0u && c->qk_rope >= 2u && (c->qk_rope % 2u) == 0u && c->qk_rope <= 128u &&
           c->v_dim > 0u && c->dense_inter >= SP_FP8_E4M3_GROUP && (c->dense_inter % SP_FP8_E4M3_GROUP) == 0u &&
           c->experts > 0u && c->top_k > 0u && c->top_k <= c->experts &&
           c->moe_inter >= SP_MX_GROUP && (c->moe_inter % SP_MX_GROUP) == 0u &&
           c->shared_inter >= SP_FP8_E4M3_GROUP && (c->shared_inter % SP_FP8_E4M3_GROUP) == 0u &&
           c->idx_heads > 0u && c->idx_dim > 0u && ((c->idx_heads * c->idx_dim) % SP_FP8_E4M3_GROUP) == 0u &&
           c->mtp_depth >= 1u && c->mtp_markov > 0u && c->norm_eps > 0.0f && c->rope_theta > 1.0f;
}

static bool SpM4EmitInvFreq(SpRankWriter *w, const SpCheckpoint *ckpt, const SpM4Cfg *c)
{
    const uint32_t half = c->qk_rope / 2u;
    const SpTensorMeta *tm = 0;
    const uint8_t *raw;
    const double d = (double)c->qk_rope, base = (double)c->rope_theta;
    const double orig = SPARK_MISTRAL4_MODEL_YARN_ORIG, factor = SPARK_MISTRAL4_MODEL_YARN_FACTOR;
    const double bfast = SPARK_MISTRAL4_MODEL_YARN_BETA, bslow = SPARK_MISTRAL4_MODEL_YARN_ALPHA;
    double lo = floor(d * log(orig / (bfast * 2.0 * 3.14159265358979323846)) / (2.0 * log(base)));
    double hi = ceil(d * log(orig / (bslow * 2.0 * 3.14159265358979323846)) / (2.0 * log(base)));
    float inv_buf[64];
    uint32_t sh[1] = { half }, p;
    if (half > 64u || (raw = SpNeedFloatRaw(ckpt, "lerope.alpha", (uint64_t)half, &tm)) == 0) return false;
    if (lo < 0.0) lo = 0.0;
    if (hi > d - 1.0) hi = d - 1.0;
    if (lo == hi) hi += 0.001;
    for (p = 0u; p < half; ++p)
    {
        const double inv = 1.0 / pow(base, (2.0 * (double)p) / d);
        double ramp = ((double)p - lo) / (hi - lo);
        const double alpha = (double)SpLoadElementF32(raw, tm->dtype, p);
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        inv_buf[p] = (float)((inv / factor * ramp + inv * (1.0 - ramp)) * exp(alpha));
    }
    return SpWriterAppendEntry(w, "lerope_inv_freq", "f32", sh, 1u, inv_buf, (size_t)half * sizeof(float), false, 0.0f);
}

static bool SpM4CopyFp8BlockSlice(const SpCheckpoint *ckpt, const char *src_pfx, uint32_t tot_r, uint32_t tot_c,
    uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc, uint8_t *w_dst, float *s_dst)
{
    char wn[SP_NAME_CAP], sn[SP_NAME_CAP];
    const SpTensorMeta *tw, *ts;
    const uint8_t *wr, *sr;
    const uint32_t blk = SP_FP8_E4M3_GROUP, sc_tot_c = tot_c / blk, sc_nc = nc / blk, sc_c0 = c0 / blk;
    uint32_t r, cb;
    if ((tot_r % blk) != 0u || (tot_c % blk) != 0u || r0 > tot_r || nr > tot_r - r0 ||
        c0 > tot_c || nc > tot_c - c0 || (c0 % blk) != 0u || (nc % blk) != 0u) return false;
    snprintf(wn, sizeof(wn), "%s.weight", src_pfx);
    snprintf(sn, sizeof(sn), "%s.weight_scale", src_pfx);
    tw = SpNeedTensor(ckpt, wn); ts = SpNeedTensor(ckpt, sn);
    wr = (tw && tw->dtype == SP_DTYPE_F8_E4M3) ? SpRawBytes(ckpt, tw, (uint64_t)tot_r * tot_c) : 0;
    sr = SpTensorTypedRaw(ckpt, ts, (uint64_t)(tot_r / blk) * sc_tot_c, false);
    if (!wr || !sr) return false;
    for (r = 0u; r < nr; ++r)
    {
        const uint32_t gr = r0 + r, rb = gr / blk;
        memcpy(w_dst + (size_t)r * nc, wr + (size_t)gr * tot_c + c0, (size_t)nc);
        for (cb = 0u; cb < sc_nc; ++cb)
            s_dst[(size_t)r * sc_nc + cb] = SpLoadElementF32(sr, ts->dtype, (size_t)rb * sc_tot_c + sc_c0 + cb);
    }
    return true;
}

static bool SpM4EmitFp8Slice(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_pfx, const char *dst,
    uint32_t tot_r, uint32_t tot_c, uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc)
{
    const uint32_t sc_nc = nc / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)malloc((size_t)nr * nc);
    float *sb = (float *)malloc((size_t)nr * sc_nc * sizeof(float));
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh_w[2] = { nr, nc }, sh_s[2] = { nr, sc_nc };
    bool ok = (wb != 0 && sb != 0);
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && SpM4CopyFp8BlockSlice(ckpt, src_pfx, tot_r, tot_c, r0, nr, c0, nc, wb, sb) &&
         SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)nr * nc, false, 0.0f) &&
         SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, sb, (size_t)nr * sc_nc * sizeof(float), false, 0.0f);
    free(wb); free(sb);
    return ok;
}

static bool SpM4EmitFp8GateUp(SpRankWriter *w, const SpCheckpoint *ckpt, const char *w1_pfx, const char *w3_pfx,
    const char *dst, uint32_t tot_r, uint32_t cols, uint32_t r0, uint32_t nr)
{
    const uint32_t sc_c = cols / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)malloc((size_t)2u * nr * cols);
    float *sb = (float *)malloc((size_t)2u * nr * sc_c * sizeof(float));
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh_w[2] = { 2u * nr, cols }, sh_s[2] = { 2u * nr, sc_c };
    bool ok = (wb != 0 && sb != 0);
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && SpM4CopyFp8BlockSlice(ckpt, w1_pfx, tot_r, cols, r0, nr, 0u, cols, wb, sb) &&
         SpM4CopyFp8BlockSlice(ckpt, w3_pfx, tot_r, cols, r0, nr, 0u, cols, wb + (size_t)nr * cols, sb + (size_t)nr * sc_c) &&
         SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)2u * nr * cols, false, 0.0f) &&
         SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, sb, (size_t)2u * nr * sc_c * sizeof(float), false, 0.0f);
    free(wb); free(sb);
    return ok;
}

static bool SpM4EmitExpertsOne(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l, const char *part, const char *dst,
    uint32_t exp0, uint32_t local_e, uint32_t out_dim, uint32_t in_dim, bool is_nvfp4)
{
    const uint64_t one_wb = (uint64_t)out_dim * (in_dim / 2u);
    const uint32_t sc_grp = is_nvfp4 ? SP_NVFP4_GROUP : SP_MX_GROUP;
    const uint64_t one_sb = (uint64_t)out_dim * (in_dim / sc_grp);
    const uint64_t gs_b = is_nvfp4 ? (uint64_t)local_e * sizeof(float) : 0u;
    const uint64_t tot_wb = (uint64_t)local_e * one_wb, tot_sb = gs_b + (uint64_t)local_e * one_sb;
    uint8_t *wb = (uint8_t *)malloc((size_t)tot_wb), *sb = (uint8_t *)malloc((size_t)tot_sb);
    char sn[SP_NAME_CAP], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh_w[3] = { local_e, out_dim, in_dim / 2u }, sh_smx[3] = { local_e, out_dim, in_dim / sc_grp }, sh_snv[1] = { (uint32_t)tot_sb };
    uint32_t e;
    bool ok = (wb != 0 && sb != 0 && (in_dim % sc_grp) == 0u);
    for (e = 0u; ok && e < local_e; ++e)
    {
        const SpTensorMeta *tw, *ts, *tg;
        const uint8_t *rw, *rs;
        snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight", l, exp0 + e, part); tw = SpNeedTensor(ckpt, sn);
        snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight_scale", l, exp0 + e, part); ts = SpNeedTensor(ckpt, sn);
        rw = (tw && tw->dtype == SP_DTYPE_U8) ? SpRawBytes(ckpt, tw, one_wb) : 0;
        rs = (ts && ts->dtype == SP_DTYPE_U8) ? SpRawBytes(ckpt, ts, one_sb) : 0;
        if (!rw || !rs) { ok = false; break; }
        memcpy(wb + (uint64_t)e * one_wb, rw, (size_t)one_wb);
        memcpy(sb + gs_b + (uint64_t)e * one_sb, rs, (size_t)one_sb);
        if (is_nvfp4)
        {
            float gv = 0.0f;
            snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight_scale_2", l, exp0 + e, part); tg = SpNeedTensor(ckpt, sn);
            if (!SpLoadScalarF32(ckpt, tg, &gv)) { ok = false; break; }
            memcpy(sb + (uint64_t)e * sizeof(float), &gv, sizeof(float));
        }
    }
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && SpWriterAppendEntry(w, dst, is_nvfp4 ? "nvfp4_e2m1" : "mxfp4_e2m1", sh_w, 3u, wb, (size_t)tot_wb, false, 0.0f) &&
         SpWriterAppendEntry(w, dsc, is_nvfp4 ? "ue4m3_f32_global" : "e8m0", is_nvfp4 ? sh_snv : sh_smx, is_nvfp4 ? 1u : 3u, sb, (size_t)tot_sb, false, 0.0f);
    free(wb); free(sb);
    return ok;
}

static bool SpM4EmitLayer(SpRankWriter *w, const SpCheckpoint *ckpt, const SpM4Cfg *c, uint32_t l, uint32_t rank, uint32_t tp, bool is_nvfp4)
{
    const uint32_t H = c->hidden, lh = c->heads / tp, h0 = rank * lh, q_local = lh * c->head_dim, q_tot = c->heads * c->head_dim;
    const uint32_t is_nope = SparkMistral4IsNope(l), kv_sh = SparkMistral4IsKvShared(l), has_idx = SparkMistral4HasFullIndexer(l);
    const uint32_t qk_nope = is_nope != 0u ? (c->qk_nope + c->qk_rope) : c->qk_nope;
    const uint32_t kv_in = is_nope != 0u ? c->kv_lora : (c->kv_lora + c->qk_rope);
    char s1[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "layers.%u.attention_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, H, 1u, 0u, H, true);
    snprintf(s1, sizeof(s1), "layers.%u.ffn_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, H, 1u, 0u, H, true);
    snprintf(s1, sizeof(s1), "layers.%u.attention.wq", l); snprintf(d1, sizeof(d1), "layers.%u.attn_q", l);
    ok = ok && SpM4EmitFp8Slice(w, ckpt, s1, d1, q_tot, H, rank * q_local, q_local, 0u, H);
    snprintf(s1, sizeof(s1), "layers.%u.attention.ssmax_scaling.s", l); snprintf(d1, sizeof(d1), "layers.%u.attn_ssmax_s", l);
    ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->heads, h0, lh, 0u);
    snprintf(s1, sizeof(s1), "layers.%u.attention.ssmax_scaling.b", l); snprintf(d1, sizeof(d1), "layers.%u.attn_ssmax_b", l);
    ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->heads, h0, lh, 0u);
    if (kv_sh == 0u)
    {
        snprintf(s1, sizeof(s1), "layers.%u.attention.wkv_a_with_mqa.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, kv_in, H, 0u, kv_in);
        snprintf(s1, sizeof(s1), "layers.%u.attention.kv_a_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attn_kv_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->kv_lora, 1u, 0u, c->kv_lora, true);
    }
    snprintf(s1, sizeof(s1), "layers.%u.attention.wkv_b.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.attn_uk", l); snprintf(d2, sizeof(d2), "layers.%u.attn_uv", l);
    ok = ok && SpEmitMlaKvB(w, ckpt, s1, 0, d1, d2, c->heads, h0, lh, qk_nope, c->v_dim, c->kv_lora);
    snprintf(s1, sizeof(s1), "layers.%u.attention.wo", l); snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
    ok = ok && SpM4EmitFp8Slice(w, ckpt, s1, d1, H, c->heads * c->v_dim, 0u, H, rank * lh * c->v_dim, lh * c->v_dim);
    if (has_idx != 0u)
    {
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.q_input_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.index_q_in_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, H, 1u, 0u, H, true);
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.q_input_norm.bias", l); snprintf(d1, sizeof(d1), "layers.%u.index_q_in_bias", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, H, 1u, 0u, H, true);
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.wq_b", l); snprintf(d1, sizeof(d1), "layers.%u.index_q", l);
        ok = ok && SpM4EmitFp8Slice(w, ckpt, s1, d1, c->idx_heads * c->idx_dim, H, 0u, c->idx_heads * c->idx_dim, 0u, H);
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.wk.weight", l); snprintf(d1, sizeof(d1), "layers.%u.index_k", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->idx_dim, H, 0u, c->idx_dim);
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.k_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.index_k_norm", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.k_norm.bias", l); snprintf(d1, sizeof(d1), "layers.%u.index_k_bias", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.weights_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.index_weights", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->idx_heads, H, 0u, c->idx_heads);
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.ssmax_scaling.s", l); snprintf(d1, sizeof(d1), "layers.%u.index_ssmax_s", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->idx_heads, 0u, c->idx_heads, 0u);
        snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.ssmax_scaling.b", l); snprintf(d1, sizeof(d1), "layers.%u.index_ssmax_b", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->idx_heads, 0u, c->idx_heads, 0u);
    }
    if (l == 0u)
    {
        const uint32_t dr = c->dense_inter / tp;
        snprintf(s1, sizeof(s1), "layers.%u.feed_forward.w1", l); snprintf(s2, sizeof(s2), "layers.%u.feed_forward.w3", l);
        snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
        ok = ok && SpM4EmitFp8GateUp(w, ckpt, s1, s2, d1, c->dense_inter, H, rank * dr, dr);
        snprintf(s1, sizeof(s1), "layers.%u.feed_forward.w2", l); snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
        ok = ok && SpM4EmitFp8Slice(w, ckpt, s1, d1, H, c->dense_inter, 0u, H, rank * dr, dr);
    }
    else
    {
        const uint32_t sr = c->shared_inter / tp, le = c->experts / tp, exp0 = rank * le;
        snprintf(s1, sizeof(s1), "layers.%u.gate.weight", l); snprintf(d1, sizeof(d1), "layers.%u.router", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->experts, H, 0u, c->experts);
        snprintf(s1, sizeof(s1), "layers.%u.shared_experts.w1", l); snprintf(s2, sizeof(s2), "layers.%u.shared_experts.w3", l);
        snprintf(d1, sizeof(d1), "layers.%u.shared_gate_up", l);
        ok = ok && SpM4EmitFp8GateUp(w, ckpt, s1, s2, d1, c->shared_inter, H, rank * sr, sr);
        snprintf(s1, sizeof(s1), "layers.%u.shared_experts.w2", l); snprintf(d1, sizeof(d1), "layers.%u.shared_down", l);
        ok = ok && SpM4EmitFp8Slice(w, ckpt, s1, d1, H, c->shared_inter, 0u, H, rank * sr, sr);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l);
        ok = ok && SpM4EmitExpertsOne(w, ckpt, l, "w1", d1, exp0, le, c->moe_inter, H, is_nvfp4);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l);
        ok = ok && SpM4EmitExpertsOne(w, ckpt, l, "w3", d1, exp0, le, c->moe_inter, H, is_nvfp4);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l);
        ok = ok && SpM4EmitExpertsOne(w, ckpt, l, "w2", d1, exp0, le, H, c->moe_inter, is_nvfp4);
    }
    return ok;
}

static bool SpM4PackRank(const SpCheckpoint *ckpt, const SpM4Cfg *c, const char *out_dir, const char *pack_name,
    uint32_t tp, uint32_t rank, bool is_nvfp4)
{
    SpRankWriter w;
    char cfg[1024];
    const uint32_t lv = c->vocab / tp, le = c->experts / tp;
    uint32_t l, uniq_kv = 0u, idx_l = 0u;
    bool ok;
    for (l = 0u; l < c->layers; ++l)
    {
        if (SparkMistral4IsKvShared(l) == 0u) uniq_kv++;
        if (SparkMistral4HasFullIndexer(l) != 0u) idx_l++;
    }
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%02u.pack", out_dir, pack_name, is_nvfp4 ? "nvfp4" : "mxfp4", tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, is_nvfp4 ? "nvfp4" : "mxfp4", tp, rank);
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "tok_embeddings.weight", "embed", c->vocab, c->hidden, rank * lv, lv);
    ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "output.weight", "head", c->vocab, c->hidden, rank * lv, lv);
    ok = ok && SpR1EmitF32(&w, ckpt, "norm.weight", "head_norm", c->hidden, 0u, c->hidden, 0u);
    ok = ok && SpM4EmitInvFreq(&w, ckpt, c);
    for (l = 0u; ok && l < c->layers; ++l) ok = SpM4EmitLayer(&w, ckpt, c, l, rank, tp, is_nvfp4);
    snprintf(cfg, sizeof(cfg),
        "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"unique_kv_layers\":%u,\"index_layers\":%u,"
        "\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"experts\":%u,\"local_experts\":%u,"
        "\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"expert_codec\":\"%s\"",
        tp, rank, c->hidden, c->layers, uniq_kv, idx_l, lv, c->dense_inter / tp, c->shared_inter / tp,
        c->experts, le, rank * le, c->top_k, c->moe_inter, is_nvfp4 ? "nvfp4" : "mxfp4");
    if (ok)
    {
        ok = SpWriterFinalizeJson(&w, cfg, is_nvfp4 ? "nvfp4" : "mxfp4");
        if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, is_nvfp4 ? "nvfp4" : "mxfp4");
    }
    if (!ok) SpWriterCleanupPayload(&w);
    free(w.entries);
    return ok;
}

static int SpCmdPackMistral4(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "mistral4_1t";
    uint32_t tp = 16u, r, r_beg, r_end;
    int32_t only_rank = -1;
    int i;
    SpM4Cfg cfg;
    SpCheckpoint ckpt;
    bool is_nvfp4 = false, ok = true, aok = true;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &only_rank);
        else { fprintf(stderr, "sparkpipe_pack pack-mistral4: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) ||
        only_rank >= (int32_t)tp || !SpIsSafeName(pack_name))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-mistral4 --source <dir> --out <dir> [--tp 16] [--rank R] [--name mistral4_1t]\n");
        return 2;
    }
    if (!SpM4ParseParams(source_dir, &cfg)) return 1;
    if ((cfg.vocab % tp) != 0u || (cfg.experts % tp) != 0u || (cfg.heads % tp) != 0u ||
        (cfg.dense_inter % tp) != 0u || (cfg.shared_inter % tp) != 0u ||
        (((cfg.heads * cfg.head_dim) / tp) % SP_FP8_E4M3_GROUP) != 0u ||
        (((cfg.heads * cfg.v_dim) / tp) % SP_FP8_E4M3_GROUP) != 0u ||
        ((cfg.dense_inter / tp) % SP_FP8_E4M3_GROUP) != 0u || ((cfg.shared_inter / tp) % SP_FP8_E4M3_GROUP) != 0u)
    {
        fprintf(stderr, "sparkpipe_pack pack-mistral4: invalid tp=%u rank=%d for geometry\n", tp, only_rank);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    if (cfg.layers > 1u) is_nvfp4 = (SpFindTensor(&ckpt, "layers.1.experts.0.w1.weight_scale_2") != 0);
    if (is_nvfp4 && (cfg.moe_inter % SP_NVFP4_GROUP) != 0u) { SpCheckpointDestroy(&ckpt); return 1; }
    if (!SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    r_beg = only_rank >= 0 ? (uint32_t)only_rank : 0u;
    r_end = only_rank >= 0 ? (uint32_t)only_rank + 1u : tp;
    for (r = r_beg; ok && r < r_end; ++r) ok = SpM4PackRank(&ckpt, &cfg, out_dir, pack_name, tp, r, is_nvfp4);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static int SpCmdPackMistral4Dspark(int argc, char **argv)
{
    const char *source_dir = 0, *out_arg = 0;
    int i, nf, np;
    SpM4Cfg c;
    SpCheckpoint ckpt;
    SpRankWriter w;
    char sn[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES], cfg[1024];
    uint32_t l;
    bool ok = true;
    memset(&ckpt, 0, sizeof(ckpt)); memset(&w, 0, sizeof(w));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_arg = argv[++i];
        else { fprintf(stderr, "sparkpipe_pack pack-mistral4-dspark: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (source_dir == 0 || out_arg == 0)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-mistral4-dspark --source <dir> --out <pack_path>\n");
        return 2;
    }
    if (!SpM4ParseParams(source_dir, &c) || !SpCheckpointLoad(source_dir, &ckpt)) { SpCheckpointDestroy(&ckpt); return 1; }
    {
        struct stat st;
        nf = (stat(out_arg, &st) == 0 && S_ISDIR(st.st_mode))
            ? snprintf(w.final_path, sizeof(w.final_path), "%s/mistral4_dspark.bf16.tp1.rank0.sp", out_arg)
            : snprintf(w.final_path, sizeof(w.final_path), "%s", out_arg);
    }
    np = snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
    if (nf <= 0 || (size_t)nf >= sizeof(w.final_path) || np <= 0 || (size_t)np >= sizeof(w.payload_path)) { SpCheckpointDestroy(&ckpt); return 1; }
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    ok = ok && SpM4EmitInvFreq(&w, &ckpt, &c);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "tok_embeddings.weight", "target.embed", c.vocab, c.hidden, 0u, c.vocab);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "output.weight", "target.head", c.vocab, c.hidden, 0u, c.vocab);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "mtp_dspark.backbone.target_projection.weight", "backbone.target_projection.weight", c.hidden, c.mtp_taps * c.hidden, 0u, c.hidden);
    ok = ok && SpR1EmitBf16Rows(&w, &ckpt, "mtp_dspark.backbone.target_norm.weight", "backbone.target_norm.weight", c.hidden, 1u, 0u, c.hidden, true);
    if (c.mtp_depth > 1u)
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "mtp_dspark.backbone.mask_embedding", "backbone.mask_embedding", c.mtp_depth - 1u, c.hidden, 0u, c.mtp_depth - 1u);
    ok = ok && SpR1EmitBf16Rows(&w, &ckpt, "mtp_dspark.backbone.final_norm.weight", "backbone.final_norm.weight", c.hidden, 1u, 0u, c.hidden, true);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "mtp_dspark.autoregressive_head.embedding.weight", "head.embedding.weight", c.vocab, c.mtp_markov, 0u, c.vocab);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "mtp_dspark.autoregressive_head.joint_proj.weight", "head.joint_proj.weight", 3u * c.mtp_markov, 2u * c.mtp_markov + c.hidden, 0u, 3u * c.mtp_markov);
    ok = ok && SpR1EmitBf16Rows(&w, &ckpt, "mtp_dspark.autoregressive_head.joint_proj.bias", "head.joint_proj.bias", 3u * c.mtp_markov, 1u, 0u, 3u * c.mtp_markov, true);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "mtp_dspark.autoregressive_head.output.weight", "head.output.weight", c.vocab, c.mtp_markov, 0u, c.vocab);
    for (l = 0u; ok && l < c.mtp_layers; ++l)
    {
        const uint32_t qw = c.heads * c.head_dim, sl = c.kv_lora + c.qk_rope;
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attention_norm.weight", l);
        ok = ok && SpR1EmitBf16Rows(&w, &ckpt, sn, d1, c.hidden, 1u, 0u, c.hidden, true);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.ffn_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.ffn_norm.weight", l);
        ok = ok && SpR1EmitBf16Rows(&w, &ckpt, sn, d1, c.hidden, 1u, 0u, c.hidden, true);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.wq.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attention.wq.weight", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, sn, d1, qw, c.hidden, 0u, qw);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.wkv_a_with_mqa.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attention.wkv_a.weight", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, sn, d1, sl, c.hidden, 0u, sl);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.kv_a_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attention.kv_a_norm.weight", l);
        ok = ok && SpR1EmitBf16Rows(&w, &ckpt, sn, d1, c.kv_lora, 1u, 0u, c.kv_lora, true);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.wkv_b.weight", l);
        snprintf(d1, sizeof(d1), "layers.%u.attention.uk.weight", l); snprintf(d2, sizeof(d2), "layers.%u.attention.uv.weight", l);
        ok = ok && SpEmitMlaKvB(&w, &ckpt, sn, 0, d1, d2, c.heads, 0u, c.heads, c.qk_nope, c.v_dim, c.kv_lora);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.wo.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attention.wo.weight", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, sn, d1, c.hidden, qw, 0u, c.hidden);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.feed_forward.w1.weight", l); snprintf(d1, sizeof(d1), "layers.%u.feed_forward.w1.weight", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, sn, d1, c.dense_inter, c.hidden, 0u, c.dense_inter);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.feed_forward.w2.weight", l); snprintf(d1, sizeof(d1), "layers.%u.feed_forward.w2.weight", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, sn, d1, c.hidden, c.dense_inter, 0u, c.hidden);
        snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.feed_forward.w3.weight", l); snprintf(d1, sizeof(d1), "layers.%u.feed_forward.w3.weight", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, sn, d1, c.dense_inter, c.hidden, 0u, c.dense_inter);
    }
    snprintf(cfg, sizeof(cfg),
        "{\"checkpoint_config\":{\"dim\":%u,\"vocab_size\":%u,\"n_heads\":%u,\"head_dim\":%u,\"kv_lora_rank\":%u,"
        "\"qk_nope_head_dim\":%u,\"qk_rope_head_dim\":%u,\"v_head_dim\":%u,\"hidden_dim\":%u,\"n_layers\":%u,"
        "\"depth\":%u,\"window\":%u,\"markov_rank\":%u,\"taps\":%u,\"norm_eps\":%.8g,\"softcap\":%.6g}}",
        c.hidden, c.vocab, c.heads, c.head_dim, c.kv_lora, c.qk_nope, c.qk_rope, c.v_dim, c.dense_inter,
        c.mtp_layers, c.mtp_depth, c.mtp_window, c.mtp_markov, c.mtp_taps, (double)c.norm_eps, (double)c.softcap);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, SP_CODEC_BF16);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    free(w.entries);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
