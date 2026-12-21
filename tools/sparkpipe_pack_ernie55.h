#pragma once

#include "sparkpipe/spark_ernie55_model.h"

#define SpE55Need SpNeedTensor

typedef struct SpE55Cfg
{
    uint32_t hidden, layers, vocab, heads, hca_dim, hca_nope, rope_dim, q_lora, kv_lora, o_groups, o_lora, vha_rank;
    uint32_t swa, mla_nope, mla_v, idx_heads, idx_dim, idx_topk, dense_inter, moe_latent, moe_inter, shared_inter;
    uint32_t experts, top_k, hc_mult, mtp_layers, mtp_block, mtp_markov, mtp_noise, mtp_taps;
    float rms_eps, hc_eps, rope_theta, comp_rope_theta;
} SpE55Cfg;

static bool SpE55ParseConfig(const char *source_dir, SpE55Cfg *c)
{
    char path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root;
    bool jok = true;
    memset(c, 0, sizeof(*c));
    c->hidden = SPARK_ERNIE55_MODEL_HIDDEN; c->layers = SPARK_ERNIE55_MODEL_LAYERS;
    c->vocab = SPARK_ERNIE55_MODEL_VOCAB; c->heads = SPARK_ERNIE55_MODEL_HEADS;
    c->hca_dim = SPARK_ERNIE55_MODEL_HCA_HEAD_DIM; c->hca_nope = SPARK_ERNIE55_MODEL_HCA_QK_NOPE;
    c->rope_dim = SPARK_ERNIE55_MODEL_HCA_QK_ROPE; c->q_lora = SPARK_ERNIE55_MODEL_Q_LORA;
    c->kv_lora = SPARK_ERNIE55_MODEL_KV_LORA; c->o_groups = SPARK_ERNIE55_MODEL_O_GROUPS;
    c->o_lora = SPARK_ERNIE55_MODEL_O_LORA; c->vha_rank = SPARK_ERNIE55_MODEL_VHA_RANK;
    c->swa = SPARK_ERNIE55_MODEL_SLIDING_WINDOW; c->mla_nope = SPARK_ERNIE55_MODEL_MLA_QK_NOPE;
    c->mla_v = SPARK_ERNIE55_MODEL_MLA_V_DIM; c->idx_heads = SPARK_ERNIE55_MODEL_INDEX_HEADS;
    c->idx_dim = SPARK_ERNIE55_MODEL_INDEX_DIM; c->idx_topk = SPARK_ERNIE55_MODEL_INDEX_TOPK;
    c->dense_inter = SPARK_ERNIE55_MODEL_DENSE_INTER; c->moe_latent = SPARK_ERNIE55_MODEL_MOE_LATENT;
    c->moe_inter = SPARK_ERNIE55_MODEL_MOE_INTER; c->shared_inter = SPARK_ERNIE55_MODEL_SHARED_INTER;
    c->experts = SPARK_ERNIE55_MODEL_EXPERTS; c->top_k = SPARK_ERNIE55_MODEL_TOP_K;
    c->hc_mult = SPARK_ERNIE55_MODEL_HC_MULT; c->mtp_layers = SPARK_ERNIE55_MODEL_MTP_LAYERS;
    c->mtp_block = SPARK_ERNIE55_MODEL_MTP_BLOCK; c->mtp_markov = SPARK_ERNIE55_MODEL_MTP_MARKOV_RANK;
    c->mtp_noise = SPARK_ERNIE55_MODEL_MTP_NOISE_TOKEN; c->mtp_taps = SPARK_ERNIE55_MODEL_MTP_TAPS;
    c->rms_eps = SPARK_ERNIE55_MODEL_RMS_EPS; c->hc_eps = SPARK_ERNIE55_MODEL_HC_EPS;
    c->rope_theta = (float)SPARK_ERNIE55_MODEL_ROPE_THETA;
    c->comp_rope_theta = (float)SPARK_ERNIE55_MODEL_COMPRESS_ROPE_THETA;
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    jok = SpR1JsonU32(&doc, root, "hidden_size", &c->hidden) && jok;
    jok = SpR1JsonU32(&doc, root, "num_hidden_layers", &c->layers) && jok;
    jok = SpR1JsonU32(&doc, root, "vocab_size", &c->vocab) && jok;
    jok = SpR1JsonU32(&doc, root, "num_attention_heads", &c->heads) && jok;
    jok = SpR1JsonU32(&doc, root, "intermediate_size", &c->dense_inter) && jok;
    jok = SpR1JsonU32(&doc, root, "moe_intermediate_size", &c->moe_inter) && jok;
    jok = SpR1JsonU32(&doc, root, "moe_latent_size", &c->moe_latent) && jok;
    jok = SpR1JsonU32(&doc, root, "num_experts", &c->experts) && jok;
    jok = SpR1JsonU32(&doc, root, "num_experts_per_tok", &c->top_k) && jok;
    jok = SpR1JsonU32(&doc, root, "q_lora_rank", &c->q_lora) && jok;
    jok = SpR1JsonU32(&doc, root, "o_groups", &c->o_groups) && jok;
    jok = SpR1JsonU32(&doc, root, "o_lora_rank", &c->o_lora) && jok;
    jok = SpR1JsonU32(&doc, root, "sliding_window", &c->swa) && jok;
    jok = SpR1JsonU32(&doc, root, "hc_mult", &c->hc_mult) && jok;
    jok = SpR1JsonU32(&doc, root, "dspark_block_size", &c->mtp_block) && jok;
    jok = SpR1JsonU32(&doc, root, "dspark_markov_rank", &c->mtp_markov) && jok;
    jok = SpR1JsonU32(&doc, root, "dspark_noise_token_id", &c->mtp_noise) && jok;
    jok = SpR1JsonU32(&doc, root, "num_nextn_predict_layers", &c->mtp_layers) && jok;
    jok = SpR1JsonF32(&doc, root, "rms_norm_eps", &c->rms_eps) && jok;
    jok = SpR1JsonF32(&doc, root, "hc_eps", &c->hc_eps) && jok;
    jok = SpR1JsonF32(&doc, root, "rope_theta", &c->rope_theta) && jok;
    jok = SpR1JsonF32(&doc, root, "compress_rope_theta", &c->comp_rope_theta) && jok;
    SparkJsonDocumentDestroy(&doc);
    return jok && c->hidden > 0u && c->layers > 0u && c->vocab > 0u && c->heads > 0u && c->hca_dim > 0u &&
           c->q_lora > 0u && c->kv_lora > 0u && c->o_groups > 0u && c->o_lora >= 2u && (c->o_lora % 2u) == 0u &&
           ((c->heads * c->hca_dim) % (2u * c->o_groups)) == 0u && c->swa > 0u && c->dense_inter > 0u &&
           c->moe_latent >= SP_MX_GROUP && (c->moe_latent % SP_MX_GROUP) == 0u &&
           c->moe_inter >= SP_MX_GROUP && (c->moe_inter % SP_MX_GROUP) == 0u &&
           c->shared_inter > 0u && c->experts > 0u && c->top_k > 0u && c->top_k <= c->experts &&
           c->hc_mult > 0u && c->mtp_block > 0u && c->mtp_markov > 0u &&
           c->rope_dim >= 2u && (c->rope_dim % 2u) == 0u && c->rope_dim <= 128u &&
           c->rms_eps > 0.0f && c->hc_eps > 0.0f && c->rope_theta > 0.0f && c->comp_rope_theta > 1.0f;
}

static bool SpE55EmitRopeTables(SpRankWriter *w, const SpE55Cfg *c, bool emit_hca)
{
    const uint32_t half = c->rope_dim / 2u;
    const double d = (double)c->rope_dim, cb = (double)c->comp_rope_theta, db = (double)c->rope_theta;
    const double orig = SPARK_ERNIE55_MODEL_YARN_ORIG, fac = SPARK_ERNIE55_MODEL_YARN_FACTOR;
    const double bfast = SPARK_ERNIE55_MODEL_YARN_BETA_FAST, bslow = SPARK_ERNIE55_MODEL_YARN_BETA_SLOW;
    double lo = floor(d * log(orig / (bfast * 2.0 * 3.14159265358979323846)) / (2.0 * log(cb)));
    double hi = ceil(d * log(orig / (bslow * 2.0 * 3.14159265358979323846)) / (2.0 * log(cb)));
    float hca_inv[64], dsa_inv[64];
    uint32_t sh[1] = { half }, p;
    if (half > 64u) return false;
    if (lo < 0.0) lo = 0.0;
    if (hi > d - 1.0) hi = d - 1.0;
    if (lo == hi) hi += 0.001;
    for (p = 0u; p < half; ++p)
    {
        const double ic = 1.0 / pow(cb, (2.0 * (double)p) / d);
        double ramp = ((double)p - lo) / (hi - lo);
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        hca_inv[p] = (float)((ic / fac) * ramp + ic * (1.0 - ramp));
        dsa_inv[p] = (float)(1.0 / pow(db, (2.0 * (double)p) / d));
    }
    if (emit_hca && !SpWriterAppendEntry(w, "hca_inv_freq", "f32", sh, 1u, hca_inv, (size_t)half * sizeof(float), false, 0.0f))
        return false;
    return SpWriterAppendEntry(w, "dsa_inv_freq", "f32", sh, 1u, dsa_inv, (size_t)half * sizeof(float), false, 0.0f);
}

static bool SpE55CopyFp8Slice(const SpCheckpoint *ckpt, const char *w_name, const char *s_name, uint32_t tot_r, uint32_t tot_c,
    uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc, uint8_t *w_dst, float *s_dst)
{
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sc_tot_c = (tot_c + blk - 1u) / blk, sc_nc = (nc + blk - 1u) / blk, sc_c0 = c0 / blk;
    const SpTensorMeta *tw = SpNeedTensor(ckpt, w_name), *ts = s_name != 0 ? SpFindTensor(ckpt, s_name) : 0;
    const uint8_t *wr;
    uint32_t r, cb, c;
    if (tw == 0 || r0 > tot_r || nr > tot_r - r0 || c0 > tot_c || nc > tot_c - c0 || (c0 % blk) != 0u) return false;
    wr = SpTensorTypedRaw(ckpt, tw, (uint64_t)tot_r * tot_c, true);
    if (wr == 0) return false;
    if (tw->dtype == SP_DTYPE_F8_E4M3)
    {
        const uint32_t sc_tot_r = (tot_r + blk - 1u) / blk;
        const uint8_t *sr = SpTensorTypedRaw(ckpt, ts, (uint64_t)sc_tot_r * sc_tot_c, false);
        if (sr == 0) return false;
        for (r = 0u; r < nr; ++r)
        {
            const uint32_t gr = r0 + r, rb = gr / blk;
            memcpy(w_dst + (size_t)r * nc, wr + (size_t)gr * tot_c + c0, (size_t)nc);
            for (cb = 0u; cb < sc_nc; ++cb)
                s_dst[(size_t)r * sc_nc + cb] = SpLoadElementF32(sr, ts->dtype, (size_t)rb * sc_tot_c + sc_c0 + cb);
        }
        return true;
    }
    for (r = 0u; r < nr; ++r)
    {
        const uint32_t gr = r0 + r;
        for (cb = 0u; cb < sc_nc; ++cb)
        {
            const uint32_t bc0 = cb * blk, bc1 = bc0 + blk < nc ? bc0 + blk : nc;
            float amax = 0.0f, sc, inv;
            for (c = bc0; c < bc1; ++c)
            {
                const float v = fabsf(SpLoadElementF32(wr, tw->dtype, (size_t)gr * tot_c + c0 + c));
                if (v > amax) amax = v;
            }
            sc = amax > 1.0e-12f ? amax / 448.0f : 1.0f;
            inv = 1.0f / sc;
            s_dst[(size_t)r * sc_nc + cb] = sc;
            for (c = bc0; c < bc1; ++c)
                w_dst[(size_t)r * nc + c] = SpF32ToFp8E4M3(SpLoadElementF32(wr, tw->dtype, (size_t)gr * tot_c + c0 + c) * inv);
        }
    }
    return true;
}

static bool SpE55EmitFp8Raw(SpRankWriter *w, const SpCheckpoint *ckpt, const char *w_name, const char *s_name, const char *dst,
    uint32_t tot_r, uint32_t tot_c, uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc)
{
    const uint32_t sc_nc = (nc + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)malloc((size_t)nr * nc);
    float *sb = (float *)malloc((size_t)nr * sc_nc * sizeof(float));
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16];
    uint32_t sh_w[2] = { nr, nc }, sh_s[2] = { nr, sc_nc };
    bool ok = (wb != 0 && sb != 0);
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && SpE55CopyFp8Slice(ckpt, w_name, s_name, tot_r, tot_c, r0, nr, c0, nc, wb, sb) &&
         SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)nr * nc, false, 0.0f) &&
         SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, sb, (size_t)nr * sc_nc * sizeof(float), false, 0.0f);
    free(wb); free(sb);
    return ok;
}

static bool SpE55EmitFp8(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst,
    uint32_t tot_r, uint32_t tot_c, uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc)
{
    char wn[SP_NAME_CAP + 24], sn[SP_NAME_CAP + 24];
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    snprintf(sn, sizeof(sn), "%s.weight_scale_inv", pfx);
    if (SpFindTensor(ckpt, sn) == 0) snprintf(sn, sizeof(sn), "%s.weight_scale", pfx);
    return SpE55EmitFp8Raw(w, ckpt, wn, sn, dst, tot_r, tot_c, r0, nr, c0, nc);
}

static bool SpE55EmitFp8GateUp(SpRankWriter *w, const SpCheckpoint *ckpt, const char *w1_pfx, const char *w3_pfx,
    const char *dst, uint32_t tot_r, uint32_t cols, uint32_t r0, uint32_t nr)
{
    const uint32_t sc_c = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)malloc((size_t)2u * nr * cols);
    float *sb = (float *)malloc((size_t)2u * nr * sc_c * sizeof(float));
    char w1n[SP_NAME_CAP + 24], s1n[SP_NAME_CAP + 24], w3n[SP_NAME_CAP + 24], s3n[SP_NAME_CAP + 24], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16];
    uint32_t sh_w[2] = { 2u * nr, cols }, sh_s[2] = { 2u * nr, sc_c };
    bool ok = (wb != 0 && sb != 0);
    snprintf(w1n, sizeof(w1n), "%s.weight", w1_pfx); snprintf(s1n, sizeof(s1n), "%s.weight_scale_inv", w1_pfx);
    if (SpFindTensor(ckpt, s1n) == 0) snprintf(s1n, sizeof(s1n), "%s.weight_scale", w1_pfx);
    snprintf(w3n, sizeof(w3n), "%s.weight", w3_pfx); snprintf(s3n, sizeof(s3n), "%s.weight_scale_inv", w3_pfx);
    if (SpFindTensor(ckpt, s3n) == 0) snprintf(s3n, sizeof(s3n), "%s.weight_scale", w3_pfx);
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && SpE55CopyFp8Slice(ckpt, w1n, s1n, tot_r, cols, r0, nr, 0u, cols, wb, sb) &&
         SpE55CopyFp8Slice(ckpt, w3n, s3n, tot_r, cols, r0, nr, 0u, cols, wb + (size_t)nr * cols, sb + (size_t)nr * sc_c) &&
         SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)2u * nr * cols, false, 0.0f) &&
         SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, sb, (size_t)2u * nr * sc_c * sizeof(float), false, 0.0f);
    free(wb); free(sb);
    return ok;
}

static bool SpE55EmitHcTriplet(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_pfx, const char *dst_pfx, uint32_t hc_flat)
{
    char sn[SP_NAME_CAP + 24], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16];
    float sc[3];
    uint32_t sh[1] = { 3u };
    snprintf(sn, sizeof(sn), "%s.mapping_proj.weight", src_pfx); snprintf(dn, sizeof(dn), "%s_fn", dst_pfx);
    if (!SpEmitTranspose(w, ckpt, sn, dn, hc_flat, SPARK_ERNIE55_MODEL_HC_MIX, false)) return false;
    snprintf(sn, sizeof(sn), "%s.bias", src_pfx); snprintf(dn, sizeof(dn), "%s_base", dst_pfx);
    if (!SpR1EmitF32(w, ckpt, sn, dn, SPARK_ERNIE55_MODEL_HC_MIX, 0u, SPARK_ERNIE55_MODEL_HC_MIX, 0u)) return false;
    snprintf(sn, sizeof(sn), "%s.alpha_pre", src_pfx);
    if (!SpLoadScalarF32(ckpt, SpNeedTensor(ckpt, sn), &sc[0])) return false;
    snprintf(sn, sizeof(sn), "%s.alpha_post", src_pfx);
    if (!SpLoadScalarF32(ckpt, SpNeedTensor(ckpt, sn), &sc[1])) return false;
    snprintf(sn, sizeof(sn), "%s.alpha_res", src_pfx);
    if (!SpLoadScalarF32(ckpt, SpNeedTensor(ckpt, sn), &sc[2])) return false;
    snprintf(dn, sizeof(dn), "%s_scale", dst_pfx);
    return SpWriterAppendEntry(w, dn, "f32", sh, 1u, sc, sizeof(sc), false, 0.0f);
}

static float SpE55DequantElem(const SpCheckpoint *ckpt, const SpTensorMeta *tw, const SpTensorMeta *ts, uint32_t tot_c, uint32_t r, uint32_t c)
{
    const uint8_t *wr = ckpt->shards[tw->shard_index].base + tw->data_begin;
    const float v = SpLoadElementF32(wr, tw->dtype, (size_t)r * tot_c + c);
    if (tw->dtype == SP_DTYPE_F8_E4M3 && ts != 0)
    {
        const uint32_t blk = SP_FP8_E4M3_GROUP, sc_c = (tot_c + blk - 1u) / blk;
        const uint8_t *sr = ckpt->shards[ts->shard_index].base + ts->data_begin;
        return v * SpLoadElementF32(sr, ts->dtype, (size_t)(r / blk) * sc_c + (c / blk));
    }
    return v;
}

static bool SpE55EmitDsaKvA(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst, uint32_t rows, uint32_t cols)
{
    char wn[SP_NAME_CAP + 24], sn[SP_NAME_CAP + 24];
    const SpTensorMeta *tw, *ts;
    const uint32_t blk = SP_FP8_E4M3_GROUP, sc_r = (rows + blk - 1u) / blk, sc_c = (cols + blk - 1u) / blk;
    uint16_t *buf = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
    uint32_t sh[2] = { rows, cols }, r, c;
    bool ok;
    snprintf(wn, sizeof(wn), "%s.weight", pfx); snprintf(sn, sizeof(sn), "%s.weight_scale_inv", pfx);
    if (SpFindTensor(ckpt, sn) == 0) snprintf(sn, sizeof(sn), "%s.weight_scale", pfx);
    tw = SpNeedTensor(ckpt, wn); ts = SpFindTensor(ckpt, sn);
    ok = buf != 0 && SpTensorTypedRaw(ckpt, tw, (uint64_t)rows * cols, true) != 0 &&
         (tw->dtype != SP_DTYPE_F8_E4M3 || SpTensorTypedRaw(ckpt, ts, (uint64_t)sc_r * sc_c, false) != 0);
    if (ok)
    {
        for (r = 0u; r < rows; ++r)
            for (c = 0u; c < cols; ++c)
                buf[(size_t)r * cols + c] = SpF32ToBf16(SpE55DequantElem(ckpt, tw, ts, cols, r, c));
        ok = SpWriterAppendEntry(w, dst, "bf16", sh, 2u, buf, (size_t)rows * cols * sizeof(uint16_t), false, 0.0f);
    }
    free(buf);
    return ok;
}

static bool SpE55EmitSplitRouter(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst, uint32_t experts, uint32_t hidden)
{
    char n0[SP_NAME_CAP + 24], n1[SP_NAME_CAP + 24];
    const SpTensorMeta *t0 = 0, *t1 = 0;
    const uint8_t *r0, *r1;
    uint16_t *buf = (uint16_t *)malloc((size_t)2u * experts * hidden * sizeof(uint16_t));
    uint32_t sh[2] = { 2u * experts, hidden };
    size_t i, elems = (size_t)experts * hidden;
    bool ok;
    snprintf(n0, sizeof(n0), "%s.weight", pfx); snprintf(n1, sizeof(n1), "%s.weight_1", pfx);
    r0 = SpNeedFloatRaw(ckpt, n0, (uint64_t)elems, &t0);
    r1 = SpNeedFloatRaw(ckpt, n1, (uint64_t)elems, &t1);
    ok = (r0 != 0 && r1 != 0 && buf != 0);
    if (ok)
    {
        for (i = 0u; i < elems; ++i)
        {
            buf[i] = SpF32ToBf16(SpLoadElementF32(r0, t0->dtype, i));
            buf[elems + i] = SpF32ToBf16(SpLoadElementF32(r1, t1->dtype, i));
        }
        ok = SpWriterAppendEntry(w, dst, "bf16", sh, 2u, buf, 2u * elems * sizeof(uint16_t), false, 0.0f);
    }
    free(buf);
    return ok;
}

static bool SpE55EmitExpertsOne(SpRankWriter *w, const SpCheckpoint *ckpt, const char *layer_pfx, const char *part, const char *dst,
    uint32_t exp0, uint32_t local_e, uint32_t out_dim, uint32_t in_dim, bool is_mxfp4)
{
    char sn[SP_NAME_CAP], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    if (is_mxfp4)
    {
        const uint64_t one_wb = (uint64_t)out_dim * (in_dim / 2u), one_sb = (uint64_t)out_dim * (in_dim / SP_MX_GROUP);
        uint8_t *wb = (uint8_t *)malloc((size_t)((uint64_t)local_e * one_wb));
        uint8_t *sb = (uint8_t *)malloc((size_t)((uint64_t)local_e * one_sb));
        uint32_t sh_w[3] = { local_e, out_dim, in_dim / 2u }, sh_s[3] = { local_e, out_dim, in_dim / SP_MX_GROUP }, e;
        bool ok = (wb != 0 && sb != 0 && (in_dim % SP_MX_GROUP) == 0u);
        for (e = 0u; ok && e < local_e; ++e)
        {
            const SpTensorMeta *tw, *ts;
            const uint8_t *rw, *rs;
            snprintf(sn, sizeof(sn), "%s.block_sparse_moe.experts.%u.%s.weight", layer_pfx, exp0 + e, part);
            tw = SpNeedTensor(ckpt, sn);
            snprintf(sn, sizeof(sn), "%s.block_sparse_moe.experts.%u.%s.weight_scale_inv", layer_pfx, exp0 + e, part);
            ts = SpFindTensor(ckpt, sn);
            if (ts == 0) { snprintf(sn, sizeof(sn), "%s.block_sparse_moe.experts.%u.%s.weight_scale", layer_pfx, exp0 + e, part); ts = SpNeedTensor(ckpt, sn); }
            rw = (tw && tw->dtype == SP_DTYPE_U8) ? SpRawBytes(ckpt, tw, one_wb) : 0;
            rs = (ts && ts->dtype == SP_DTYPE_U8) ? SpRawBytes(ckpt, ts, one_sb) : 0;
            if (!rw || !rs) { ok = false; break; }
            memcpy(wb + (uint64_t)e * one_wb, rw, (size_t)one_wb);
            memcpy(sb + (uint64_t)e * one_sb, rs, (size_t)one_sb);
        }
        ok = ok && SpWriterAppendEntry(w, dst, "mxfp4_e2m1", sh_w, 3u, wb, (size_t)((uint64_t)local_e * one_wb), false, 0.0f) &&
             SpWriterAppendEntry(w, dsc, "e8m0", sh_s, 3u, sb, (size_t)((uint64_t)local_e * one_sb), false, 0.0f);
        free(wb); free(sb);
        return ok;
    }
    {
        const uint32_t blk = SP_FP8_E4M3_GROUP, sr = out_dim / blk, sc = in_dim / blk;
        const uint64_t one_wb = (uint64_t)out_dim * in_dim, one_se = (uint64_t)sr * sc;
        uint8_t *wb = (uint8_t *)malloc((size_t)((uint64_t)local_e * one_wb));
        float *sb = (float *)malloc((size_t)((uint64_t)local_e * one_se * sizeof(float)));
        uint32_t sh_w[3] = { local_e, out_dim, in_dim }, sh_s[3] = { local_e, sr, sc }, e, br, bc, r, c;
        bool ok = (wb != 0 && sb != 0 && (out_dim % blk) == 0u && (in_dim % blk) == 0u);
        for (e = 0u; ok && e < local_e; ++e)
        {
            const SpTensorMeta *tw, *ts;
            const uint8_t *wraw;
            snprintf(sn, sizeof(sn), "%s.block_sparse_moe.experts.%u.%s.weight", layer_pfx, exp0 + e, part);
            tw = SpNeedTensor(ckpt, sn);
            snprintf(sn, sizeof(sn), "%s.block_sparse_moe.experts.%u.%s.weight_scale_inv", layer_pfx, exp0 + e, part);
            ts = SpFindTensor(ckpt, sn);
            if (ts == 0) { snprintf(sn, sizeof(sn), "%s.block_sparse_moe.experts.%u.%s.weight_scale", layer_pfx, exp0 + e, part); ts = SpFindTensor(ckpt, sn); }
            wraw = SpTensorTypedRaw(ckpt, tw, one_wb, true);
            if (wraw == 0) { ok = false; break; }
            if (tw->dtype == SP_DTYPE_F8_E4M3)
            {
                const uint8_t *sraw = SpTensorTypedRaw(ckpt, ts, one_se, false);
                size_t k;
                if (sraw == 0) { ok = false; break; }
                memcpy(wb + (uint64_t)e * one_wb, wraw, (size_t)one_wb);
                for (k = 0u; k < (size_t)one_se; ++k) sb[(uint64_t)e * one_se + k] = SpLoadElementF32(sraw, ts->dtype, k);
            }
            else
            {
                for (br = 0u; br < sr; ++br)
                    for (bc = 0u; bc < sc; ++bc)
                    {
                        float amax = 0.0f, scv, inv;
                        for (r = br * blk; r < (br + 1u) * blk; ++r)
                            for (c = bc * blk; c < (bc + 1u) * blk; ++c)
                            {
                                const float v = fabsf(SpLoadElementF32(wraw, tw->dtype, (size_t)r * in_dim + c));
                                if (v > amax) amax = v;
                            }
                        scv = amax > 1.0e-12f ? amax / 448.0f : 1.0f;
                        inv = 1.0f / scv;
                        sb[(uint64_t)e * one_se + (uint64_t)br * sc + bc] = scv;
                        for (r = br * blk; r < (br + 1u) * blk; ++r)
                            for (c = bc * blk; c < (bc + 1u) * blk; ++c)
                                wb[(uint64_t)e * one_wb + (uint64_t)r * in_dim + c] = SpF32ToFp8E4M3(SpLoadElementF32(wraw, tw->dtype, (size_t)r * in_dim + c) * inv);
                    }
            }
        }
        ok = ok && SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 3u, wb, (size_t)((uint64_t)local_e * one_wb), false, 0.0f) &&
             SpWriterAppendEntry(w, dsc, "f32", sh_s, 3u, sb, (size_t)((uint64_t)local_e * one_se * sizeof(float)), false, 0.0f);
        free(wb); free(sb);
        return ok;
    }
}

static bool SpE55EmitMoeBlock(SpRankWriter *w, const SpCheckpoint *ckpt, const SpE55Cfg *c, const char *lpfx, uint32_t out_l,
    uint32_t rank, uint32_t tp, bool is_mxfp4)
{
    const uint32_t H = c->hidden, sr = c->shared_inter / tp, lr = c->moe_latent / tp, le = c->experts / tp, exp0 = rank * le;
    char s1[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.gate", lpfx); snprintf(d1, sizeof(d1), "layers.%u.router", out_l);
    ok = ok && SpE55EmitSplitRouter(w, ckpt, s1, d1, c->experts, H);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.e_score_correction_bias", lpfx); snprintf(d1, sizeof(d1), "layers.%u.router_bias", out_l);
    ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.gate.routed_scaling_factor_param", lpfx); snprintf(d1, sizeof(d1), "layers.%u.router_scale", out_l);
    ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.fc1_latent_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.fc1_latent", out_l);
    ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, c->moe_latent, H, 0u, c->moe_latent, 0u, H);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.latent_norm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.latent_norm", out_l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->moe_latent, 1u, 0u, c->moe_latent, true);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.fc2_latent_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.fc2_latent", out_l);
    ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, H, c->moe_latent, 0u, H, rank * lr, lr);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.shared_experts.w1", lpfx); snprintf(s2, sizeof(s2), "%s.block_sparse_moe.shared_experts.w3", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.shared_gate_up", out_l);
    ok = ok && SpE55EmitFp8GateUp(w, ckpt, s1, s2, d1, c->shared_inter, H, rank * sr, sr);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.shared_experts.w2", lpfx); snprintf(d1, sizeof(d1), "layers.%u.shared_down", out_l);
    ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, H, c->shared_inter, 0u, H, rank * sr, sr);
    snprintf(d1, sizeof(d1), "layers.%u.moe_w1", out_l);
    ok = ok && SpE55EmitExpertsOne(w, ckpt, lpfx, "w1", d1, exp0, le, c->moe_inter, c->moe_latent, is_mxfp4);
    snprintf(d1, sizeof(d1), "layers.%u.moe_w3", out_l);
    ok = ok && SpE55EmitExpertsOne(w, ckpt, lpfx, "w3", d1, exp0, le, c->moe_inter, c->moe_latent, is_mxfp4);
    snprintf(d1, sizeof(d1), "layers.%u.moe_w2", out_l);
    ok = ok && SpE55EmitExpertsOne(w, ckpt, lpfx, "w2", d1, exp0, le, c->moe_latent, c->moe_inter, is_mxfp4);
    return ok;
}

static bool SpE55EmitTargetLayer(SpRankWriter *w, const SpCheckpoint *ckpt, const SpCheckpoint *fi_ckpt, const SpE55Cfg *c,
    uint32_t l, uint32_t rank, uint32_t tp, bool is_mxfp4)
{
    const uint32_t H = c->hidden, lh = c->heads / tp, h0 = rank * lh, is_dsa = SparkErnie55IsDsa(l);
    const uint32_t hc_flat = c->hc_mult * H;
    char lpfx[64], s1[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(lpfx, sizeof(lpfx), "model.layers.%u", l);
    snprintf(s1, sizeof(s1), "%s.input_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, H, 1u, 0u, H, true);
    snprintf(s1, sizeof(s1), "%s.post_attention_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, H, 1u, 0u, H, true);
    snprintf(s1, sizeof(s1), "%s.self_attention_hyper_connection", lpfx); snprintf(d1, sizeof(d1), "layers.%u.attn_hc", l);
    ok = ok && SpE55EmitHcTriplet(w, ckpt, s1, d1, hc_flat);
    snprintf(s1, sizeof(s1), "%s.mlp_hyper_connection", lpfx); snprintf(d1, sizeof(d1), "layers.%u.ffn_hc", l);
    ok = ok && SpE55EmitHcTriplet(w, ckpt, s1, d1, hc_flat);
    snprintf(s1, sizeof(s1), "%s.self_attn.vha_postmix_U", lpfx); snprintf(d1, sizeof(d1), "layers.%u.vha_u", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->heads, c->vha_rank, h0, lh);
    snprintf(s1, sizeof(s1), "%s.self_attn.vha_postmix_V", lpfx); snprintf(d1, sizeof(d1), "layers.%u.vha_v", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->heads, c->vha_rank, h0, lh);
    if (is_dsa == 0u)
    {
        const uint32_t o_w = c->o_groups * c->o_lora, o_sl = o_w / tp, o_off = rank * o_sl, grp_in = (c->heads * c->hca_dim) / c->o_groups;
        const uint32_t grp = tp > c->o_groups ? (rank / 2u) : (rank * (c->o_groups / tp));
        const uint32_t wo_r = tp > c->o_groups ? c->o_lora : o_sl, wo_c0 = tp > c->o_groups ? ((rank % 2u) * (grp_in / 2u)) : 0u, wo_nc = tp > c->o_groups ? (grp_in / 2u) : grp_in;
        snprintf(s1, sizeof(s1), "%s.self_attn.linear_q_down_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_a", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, c->q_lora, H, 0u, c->q_lora, 0u, H);
        snprintf(s1, sizeof(s1), "%s.self_attn.q_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_a_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->q_lora, 1u, 0u, c->q_lora, true);
        snprintf(s1, sizeof(s1), "%s.self_attn.linear_q_up_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_b", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, c->heads * c->hca_dim, c->q_lora, h0 * c->hca_dim, lh * c->hca_dim, 0u, c->q_lora);
        snprintf(s1, sizeof(s1), "%s.self_attn.linear_kv_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.kv_a", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, c->hca_dim, H, 0u, c->hca_dim, 0u, H);
        snprintf(s1, sizeof(s1), "%s.self_attn.kv_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.kv_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->hca_dim, 1u, 0u, c->hca_dim, true);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.attn_sink", lpfx); snprintf(d1, sizeof(d1), "layers.%u.attn_sink", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->heads, h0, lh, 0u);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.compressor.linear_wkv.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.comp_wkv", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->hca_dim, H, 0u, c->hca_dim);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.compressor.linear_wgate.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.comp_wgate", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->hca_dim, H, 0u, c->hca_dim);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.compressor.ape", lpfx); snprintf(d1, sizeof(d1), "layers.%u.comp_ape", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->swa * c->hca_dim, 0u, c->swa * c->hca_dim, 0u);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.compressor.norm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.comp_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->hca_dim, 1u, 0u, c->hca_dim, true);
        snprintf(s1, sizeof(s1), "%s.self_attn.linear_o_group_proj", lpfx); snprintf(s2, sizeof(s2), "%s.self_attn.linear_o_group_proj_scale_inv", lpfx);
        snprintf(d1, sizeof(d1), "layers.%u.wo_a", l);
        ok = ok && SpE55EmitFp8Raw(w, ckpt, s1, s2, d1, o_w, grp_in, grp * c->o_lora, wo_r, wo_c0, wo_nc);
        snprintf(s1, sizeof(s1), "%s.self_attn.gate_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.o_gate", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, o_w, c->q_lora, o_off, o_sl, 0u, c->q_lora);
        snprintf(s1, sizeof(s1), "%s.self_attn.o_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.wo_b", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, H, o_w, 0u, H, o_off, o_sl);
    }
    else
    {
        const uint32_t mla_qk = c->mla_nope + c->rope_dim, slot = c->kv_lora + c->rope_dim;
        snprintf(s1, sizeof(s1), "%s.self_attn.q_a_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_a", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, c->q_lora, H, 0u, c->q_lora, 0u, H);
        snprintf(s1, sizeof(s1), "%s.self_attn.q_a_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_a_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->q_lora, 1u, 0u, c->q_lora, true);
        snprintf(s1, sizeof(s1), "%s.self_attn.q_b_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_b", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, c->heads * mla_qk, c->q_lora, h0 * mla_qk, lh * mla_qk, 0u, c->q_lora);
        snprintf(s1, sizeof(s1), "%s.self_attn.kv_a_proj_with_mqa", lpfx); snprintf(d1, sizeof(d1), "layers.%u.kv_a", l);
        ok = ok && SpE55EmitDsaKvA(w, ckpt, s1, d1, slot, H);
        snprintf(s1, sizeof(s1), "%s.self_attn.kv_a_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.kv_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->kv_lora, 1u, 0u, c->kv_lora, true);
        snprintf(s1, sizeof(s1), "%s.self_attn.kv_b_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.uk", l); snprintf(d2, sizeof(d2), "layers.%u.uv", l);
        ok = ok && SpE55EmitDsaKvB(w, ckpt, s1, d1, d2, c->heads, h0, lh, c->mla_nope, c->mla_v, c->kv_lora);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.softmax_offset", lpfx); snprintf(d1, sizeof(d1), "layers.%u.attn_sink", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->heads, h0, lh, 0u);
        snprintf(s1, sizeof(s1), "%s.self_attn.gate_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.o_gate", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, c->heads * c->mla_v, c->q_lora, h0 * c->mla_v, lh * c->mla_v, 0u, c->q_lora);
        snprintf(s1, sizeof(s1), "%s.self_attn.o_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.wo_b", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, H, c->heads * c->mla_v, 0u, H, h0 * c->mla_v, lh * c->mla_v);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.wq_b", lpfx); snprintf(d1, sizeof(d1), "layers.%u.index_q", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, c->idx_heads * c->idx_dim, c->q_lora, 0u, c->idx_heads * c->idx_dim, 0u, c->q_lora);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.wk.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.index_k", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->idx_dim, H, 0u, c->idx_dim);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.k_norm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.index_k_norm", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.k_norm.bias", lpfx); snprintf(d1, sizeof(d1), "layers.%u.index_k_bias", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.weights_proj.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.index_weights", l);
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, s1, d1, c->idx_heads, H, 0u, c->idx_heads);
        if (fi_ckpt != 0)
        {
            snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.linear_gate.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.fi_gate", l);
            ok = ok && SpInk2EmitBf16RowSlice(w, fi_ckpt, s1, d1, c->idx_heads, H, 0u, c->idx_heads);
            snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.flashindexer_bias", lpfx); snprintf(d1, sizeof(d1), "layers.%u.fi_bias", l);
            ok = ok && SpR1EmitF32(w, fi_ckpt, s1, d1, c->idx_heads, 0u, c->idx_heads, 0u);
        }
    }
    if (l == 0u)
    {
        const uint32_t dr = c->dense_inter / tp;
        snprintf(s1, sizeof(s1), "%s.mlp.gate_proj", lpfx); snprintf(s2, sizeof(s2), "%s.mlp.up_proj", lpfx);
        snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
        ok = ok && SpE55EmitFp8GateUp(w, ckpt, s1, s2, d1, c->dense_inter, H, rank * dr, dr);
        snprintf(s1, sizeof(s1), "%s.mlp.down_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
        ok = ok && SpE55EmitFp8(w, ckpt, s1, d1, H, c->dense_inter, 0u, H, rank * dr, dr);
    }
    else
        ok = ok && SpE55EmitMoeBlock(w, ckpt, c, lpfx, l, rank, tp, is_mxfp4);
    return ok;
}

static bool SpE55PackRank(const SpCheckpoint *ckpt, const SpCheckpoint *fi_ckpt, const SpE55Cfg *c, const char *out_dir,
    const char *pack_name, uint32_t tp, uint32_t rank, bool is_mxfp4)
{
    SpRankWriter w;
    char cfg[1024];
    const uint32_t lv = c->vocab / tp, le = c->experts / tp, hc_flat = c->hc_mult * c->hidden;
    uint32_t l, hca_n = 0u, dsa_n = 0u;
    bool ok;
    for (l = 0u; l < c->layers; ++l) { if (SparkErnie55IsDsa(l) != 0u) dsa_n++; else hca_n++; }
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%02u.pack", out_dir, pack_name, is_mxfp4 ? "mxfp4" : "fp8", tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, is_mxfp4 ? "mxfp4" : "fp8", tp, rank);
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "model.embed_tokens.weight", "embed", c->vocab, c->hidden, rank * lv, lv);
    ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "lm_head.weight", "head", c->vocab, c->hidden, rank * lv, lv);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.norm.weight", "head_norm", c->hidden, 0u, c->hidden, 0u);
    ok = ok && SpE55EmitRopeTables(&w, c, true);
    ok = ok && SpEmitTranspose(&w, ckpt, "model.mhc_contract.hc_head_fn", "mhc_contract_fn", hc_flat, c->hc_mult, false);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.mhc_contract.hc_head_base", "mhc_contract_base", c->hc_mult, 0u, c->hc_mult, 0u);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.mhc_contract.hc_head_scale", "mhc_contract_scale", 1u, 0u, 1u, 0u);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.lm_head.multimax_ranges", "multimax_ranges", 4u, 0u, 4u, 0u);
    ok = ok && SpR1EmitF32(&w, ckpt, "model.lm_head.multimax_ts", "multimax_ts", 4u, 0u, 4u, 0u);
    for (l = 0u; ok && l < c->layers; ++l) ok = SpE55EmitTargetLayer(&w, ckpt, fi_ckpt, c, l, rank, tp, is_mxfp4);
    snprintf(cfg, sizeof(cfg),
        "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"hca_layers\":%u,\"dsa_layers\":%u,"
        "\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"latent_rows\":%u,\"experts\":%u,\"local_experts\":%u,"
        "\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"has_flashindexer\":%u,\"expert_codec\":\"%s\"",
        tp, rank, c->hidden, c->layers, hca_n, dsa_n, lv, c->dense_inter / tp, c->shared_inter / tp,
        c->moe_latent / tp, c->experts, le, rank * le, c->top_k, c->moe_inter, fi_ckpt != 0 ? 1u : 0u, is_mxfp4 ? "mxfp4" : "fp8");
    if (ok)
    {
        ok = SpWriterFinalizeJson(&w, cfg, is_mxfp4 ? "mxfp4" : "fp8");
        if (ok) printf("WROTE %s tensors=%zu codec=%s flashindexer=%u\n", w.final_path, w.entry_count, is_mxfp4 ? "mxfp4" : "fp8", fi_ckpt != 0 ? 1u : 0u);
    }
    if (!ok) SpWriterCleanupPayload(&w);
    free(w.entries);
    return ok;
}

static int SpCmdPackErnie55(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "ernie55_flash";
    uint32_t tp = 16u, r, r_beg, r_end;
    int32_t only_rank = -1;
    int i;
    SpE55Cfg cfg;
    SpCheckpoint ckpt, fi_ckpt;
    char fi_dir[SP_PATH_CAP], fi_file[SP_PATH_CAP + 32];
    bool has_fi = false, is_mxfp4 = false, ok = true, aok = true;
    memset(&ckpt, 0, sizeof(ckpt)); memset(&fi_ckpt, 0, sizeof(fi_ckpt));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &only_rank);
        else { fprintf(stderr, "sparkpipe_pack pack-ernie55: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || only_rank >= (int32_t)tp || !SpIsSafeName(pack_name)) {
        fprintf(stderr, "usage: sparkpipe_pack pack-ernie55 --source <dir> --out <dir> [--tp 1|2|4|8|16] [--rank R] [--name ernie55_flash]\n");
        return 2;
    }
    if (!SpE55ParseConfig(source_dir, &cfg)) return 1;
    if ((tp > cfg.o_groups ? (cfg.o_groups != tp / 2u) : (cfg.o_groups % tp) != 0u) || (cfg.vocab % tp) != 0u || (cfg.experts % tp) != 0u ||
        (cfg.heads % tp) != 0u || (cfg.dense_inter % tp) != 0u || (cfg.shared_inter % tp) != 0u || (cfg.moe_latent % tp) != 0u) {
        fprintf(stderr, "sparkpipe_pack pack-ernie55: invalid tp=%u rank=%d for ERNIE 5.5 geometry\n", tp, only_rank);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    snprintf(fi_dir, sizeof(fi_dir), "%s/flashindexer", source_dir);
    snprintf(fi_file, sizeof(fi_file), "%s/flashindexer.safetensors", fi_dir);
    if (SparkPathExists(fi_file) && SpCheckpointLoad(fi_dir, &fi_ckpt)) has_fi = true;
    {
        const SpTensorMeta *e0 = SpFindTensor(&ckpt, "model.layers.1.block_sparse_moe.experts.0.w1.weight");
        if (e0 != 0 && e0->dtype == SP_DTYPE_U8) is_mxfp4 = true;
    }
    if (!SpMakeDirs(out_dir)) { if (has_fi) SpCheckpointDestroy(&fi_ckpt); SpCheckpointDestroy(&ckpt); return 1; }
    r_beg = only_rank >= 0 ? (uint32_t)only_rank : 0u;
    r_end = only_rank >= 0 ? (uint32_t)only_rank + 1u : tp;
    for (r = r_beg; ok && r < r_end; ++r) ok = SpE55PackRank(&ckpt, has_fi ? &fi_ckpt : 0, &cfg, out_dir, pack_name, tp, r, is_mxfp4);
    if (has_fi) SpCheckpointDestroy(&fi_ckpt);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static int SpCmdPackErnie55Dspark(int argc, char **argv)
{
    const char *source_dir = 0, *out_arg = 0, *pack_name = "ernie55_dspark";
    int i, nf, np;
    SpE55Cfg c;
    SpCheckpoint ckpt;
    SpRankWriter w;
    char lpfx[64], s1[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], cfg[1024];
    uint32_t l, hc_flat, o_w, grp_in;
    bool is_mxfp4 = false, ok = true;
    memset(&ckpt, 0, sizeof(ckpt)); memset(&w, 0, sizeof(w));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_arg = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else { fprintf(stderr, "sparkpipe_pack pack-ernie55-dspark: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (source_dir == 0 || out_arg == 0 || !SpIsSafeName(pack_name))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-ernie55-dspark --source <dir> --out <dir_or_file> [--name ernie55_dspark]\n");
        return 2;
    }
    if (!SpE55ParseConfig(source_dir, &c) || !SpCheckpointLoad(source_dir, &ckpt)) { SpCheckpointDestroy(&ckpt); return 1; }
    {
        const SpTensorMeta *e0 = SpFindTensor(&ckpt, "model.mtp.0.block_sparse_moe.experts.0.w1.weight");
        if (e0 != 0 && e0->dtype == SP_DTYPE_U8) is_mxfp4 = true;
    }
    {
        struct stat st;
        nf = (stat(out_arg, &st) == 0 && S_ISDIR(st.st_mode))
            ? snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp1.rank0.sp", out_arg, pack_name, is_mxfp4 ? "mxfp4" : "fp8")
            : snprintf(w.final_path, sizeof(w.final_path), "%s", out_arg);
    }
    np = snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
    if (nf <= 0 || (size_t)nf >= sizeof(w.final_path) || np <= 0 || (size_t)np >= sizeof(w.payload_path)) { SpCheckpointDestroy(&ckpt); return 1; }
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    hc_flat = c.hc_mult * c.hidden; o_w = c.o_groups * c.o_lora; grp_in = (c.heads * c.hca_dim) / c.o_groups;
    ok = ok && SpE55EmitRopeTables(&w, &c, false);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "model.embed_tokens.weight", "target.embed", c.vocab, c.hidden, 0u, c.vocab);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "lm_head.weight", "target.head", c.vocab, c.hidden, 0u, c.vocab);
    ok = ok && SpR1EmitF32(&w, &ckpt, "model.lm_head.multimax_ranges", "multimax_ranges", 4u, 0u, 4u, 0u);
    ok = ok && SpR1EmitF32(&w, &ckpt, "model.lm_head.multimax_ts", "multimax_ts", 4u, 0u, 4u, 0u);
    ok = ok && SpE55EmitFp8(&w, &ckpt, "model.mtp.feature_projection", "feature_projection", c.hidden, c.mtp_taps * c.hidden, 0u, c.hidden, 0u, c.mtp_taps * c.hidden);
    ok = ok && SpR1EmitBf16Rows(&w, &ckpt, "model.mtp.feature_norm.weight", "feature_norm", c.hidden, 1u, 0u, c.hidden, true);
    ok = ok && SpEmitTranspose(&w, &ckpt, "model.mtp.mhc_contract.hc_head_fn", "mhc_contract_fn", hc_flat, c.hc_mult, false);
    ok = ok && SpR1EmitF32(&w, &ckpt, "model.mtp.mhc_contract.hc_head_base", "mhc_contract_base", c.hc_mult, 0u, c.hc_mult, 0u);
    ok = ok && SpR1EmitF32(&w, &ckpt, "model.mtp.mhc_contract.hc_head_scale", "mhc_contract_scale", 1u, 0u, 1u, 0u);
    ok = ok && SpR1EmitBf16Rows(&w, &ckpt, "model.mtp.norm.weight", "final_norm", c.hidden, 1u, 0u, c.hidden, true);
    ok = ok && SpEmitTranspose(&w, &ckpt, "model.mtp.markov_head.markov_w1.weight", "markov_w1", c.mtp_markov, c.vocab, true);
    ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, "model.mtp.markov_head.markov_w2.weight", "markov_w2", c.vocab, c.mtp_markov, 0u, c.vocab);
    if (c.mtp_layers == 0u) {
        for (l = 0u; l < 16u; ++l) { snprintf(s1, sizeof(s1), "model.mtp.%u.input_layernorm.weight", l); if (SpFindTensor(&ckpt, s1) == 0) break; }
        c.mtp_layers = l;
    }
    for (l = 0u; ok && l < c.mtp_layers; ++l)
    {
        snprintf(lpfx, sizeof(lpfx), "model.mtp.%u", l);
        snprintf(s1, sizeof(s1), "%s.input_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, &ckpt, s1, d1, c.hidden, 1u, 0u, c.hidden, true);
        snprintf(s1, sizeof(s1), "%s.post_attention_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, &ckpt, s1, d1, c.hidden, 1u, 0u, c.hidden, true);
        snprintf(s1, sizeof(s1), "%s.self_attention_hyper_connection", lpfx); snprintf(d1, sizeof(d1), "layers.%u.attn_hc", l);
        ok = ok && SpE55EmitHcTriplet(&w, &ckpt, s1, d1, hc_flat);
        snprintf(s1, sizeof(s1), "%s.mlp_hyper_connection", lpfx); snprintf(d1, sizeof(d1), "layers.%u.ffn_hc", l);
        ok = ok && SpE55EmitHcTriplet(&w, &ckpt, s1, d1, hc_flat);
        snprintf(s1, sizeof(s1), "%s.self_attn.vha_postmix_U", lpfx); snprintf(d1, sizeof(d1), "layers.%u.vha_u", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, s1, d1, c.heads, c.vha_rank, 0u, c.heads);
        snprintf(s1, sizeof(s1), "%s.self_attn.vha_postmix_V", lpfx); snprintf(d1, sizeof(d1), "layers.%u.vha_v", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, &ckpt, s1, d1, c.heads, c.vha_rank, 0u, c.heads);
        snprintf(s1, sizeof(s1), "%s.self_attn.linear_q_down_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_a", l);
        ok = ok && SpE55EmitFp8(&w, &ckpt, s1, d1, c.q_lora, c.hidden, 0u, c.q_lora, 0u, c.hidden);
        snprintf(s1, sizeof(s1), "%s.self_attn.q_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_a_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, &ckpt, s1, d1, c.q_lora, 1u, 0u, c.q_lora, true);
        snprintf(s1, sizeof(s1), "%s.self_attn.linear_q_up_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.q_b", l);
        ok = ok && SpE55EmitFp8(&w, &ckpt, s1, d1, c.heads * c.hca_dim, c.q_lora, 0u, c.heads * c.hca_dim, 0u, c.q_lora);
        snprintf(s1, sizeof(s1), "%s.self_attn.linear_kv_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.kv_a", l);
        ok = ok && SpE55EmitFp8(&w, &ckpt, s1, d1, c.hca_dim, c.hidden, 0u, c.hca_dim, 0u, c.hidden);
        snprintf(s1, sizeof(s1), "%s.self_attn.kv_layernorm.weight", lpfx); snprintf(d1, sizeof(d1), "layers.%u.kv_norm", l);
        ok = ok && SpR1EmitBf16Rows(&w, &ckpt, s1, d1, c.hca_dim, 1u, 0u, c.hca_dim, true);
        snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.attn_sink", lpfx); snprintf(d1, sizeof(d1), "layers.%u.attn_sink", l);
        ok = ok && SpR1EmitF32(&w, &ckpt, s1, d1, c.heads, 0u, c.heads, 0u);
        snprintf(s1, sizeof(s1), "%s.self_attn.linear_o_group_proj", lpfx); snprintf(s2, sizeof(s2), "%s.self_attn.linear_o_group_proj_scale_inv", lpfx);
        snprintf(d1, sizeof(d1), "layers.%u.wo_a", l);
        ok = ok && SpE55EmitFp8Raw(&w, &ckpt, s1, s2, d1, o_w, grp_in, 0u, o_w, 0u, grp_in);
        snprintf(s1, sizeof(s1), "%s.self_attn.gate_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.o_gate", l);
        ok = ok && SpE55EmitFp8(&w, &ckpt, s1, d1, o_w, c.q_lora, 0u, o_w, 0u, c.q_lora);
        snprintf(s1, sizeof(s1), "%s.self_attn.o_proj", lpfx); snprintf(d1, sizeof(d1), "layers.%u.wo_b", l);
        ok = ok && SpE55EmitFp8(&w, &ckpt, s1, d1, c.hidden, o_w, 0u, c.hidden, 0u, o_w);
        ok = ok && SpE55EmitMoeBlock(&w, &ckpt, &c, lpfx, l, 0u, 1u, is_mxfp4);
    }
    snprintf(cfg, sizeof(cfg),
        "{\"checkpoint_config\":{\"hidden\":%u,\"vocab\":%u,\"layers\":%u,\"block\":%u,\"window\":%u,\"markov_rank\":%u,"
        "\"taps\":%u,\"noise_token\":%u,\"experts\":%u,\"top_k\":%u,\"moe_latent\":%u,\"moe_intermediate\":%u,"
        "\"rms_eps\":%.8g,\"hc_eps\":%.8g}}",
        c.hidden, c.vocab, c.mtp_layers, c.mtp_block, c.swa, c.mtp_markov, c.mtp_taps, c.mtp_noise,
        c.experts, c.top_k, c.moe_latent, c.moe_inter, (double)c.rms_eps, (double)c.hc_eps);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, is_mxfp4 ? SP_CODEC_MXFP4 : SP_CODEC_FP8_E4M3);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, is_mxfp4 ? "mxfp4" : "fp8");
    free(w.entries);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
