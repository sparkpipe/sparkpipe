#pragma once

#include "sparkpipe/spark_gigachat4_model.h"

typedef struct SpGc4Cfg
{
    uint32_t hidden, layers, vocab, heads, dense_layers, dense_inter, moe_inter, experts, top_k;
    uint32_t q_lora, kv_lora, qk_nope, qk_rope, v_dim, idx_heads, idx_dim, idx_topk;
    uint32_t gdn_k_heads, gdn_v_heads, gdn_k_dim, gdn_v_dim, gdn_conv, mtp_layers;
    float rms_eps, softcap, rope_theta, gdn_gate_scale;
} SpGc4Cfg;

static bool SpGc4ParseConfig(const char *source_dir, SpGc4Cfg *c)
{
    char path[SP_PATH_CAP];
    SparkJsonDocument doc;
    int32_t root;
    memset(c, 0, sizeof(*c));
    c->vocab = SPARK_GIGACHAT4_MODEL_VOCAB;
    c->q_lora = SPARK_GIGACHAT4_MODEL_Q_LORA; c->kv_lora = SPARK_GIGACHAT4_MODEL_KV_LORA;
    c->qk_nope = SPARK_GIGACHAT4_MODEL_QK_NOPE; c->qk_rope = SPARK_GIGACHAT4_MODEL_QK_ROPE;
    c->v_dim = SPARK_GIGACHAT4_MODEL_V_DIM; c->idx_heads = SPARK_GIGACHAT4_MODEL_INDEX_HEADS;
    c->idx_dim = SPARK_GIGACHAT4_MODEL_INDEX_DIM; c->idx_topk = SPARK_GIGACHAT4_MODEL_INDEX_TOPK;
    c->gdn_k_dim = SPARK_GIGACHAT4_MODEL_GDN_KEY_DIM; c->gdn_v_dim = SPARK_GIGACHAT4_MODEL_GDN_VAL_DIM;
    c->gdn_conv = SPARK_GIGACHAT4_MODEL_GDN_CONV; c->top_k = SPARK_GIGACHAT4_MODEL_TOP_K;
    c->rms_eps = SPARK_GIGACHAT4_MODEL_RMS_EPS; c->softcap = SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP;
    c->rope_theta = (float)SPARK_GIGACHAT4_MODEL_ROPE_THETA;
    c->gdn_gate_scale = SPARK_GIGACHAT4_MODEL_GDN_GATE_SCALE;
    c->mtp_layers = 1u;
    snprintf(path, sizeof(path), "%s/config.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    {
        const SpJsonU32Field uf[] = {
            {"hidden_size", &c->hidden}, {"num_hidden_layers", &c->layers}, {"vocab_size", &c->vocab}, {"num_attention_heads", &c->heads},
            {"first_k_dense_replace", &c->dense_layers}, {"intermediate_size", &c->dense_inter}, {"moe_intermediate_size", &c->moe_inter},
            {"n_routed_experts", &c->experts}, {"num_experts_per_tok", &c->top_k}, {"q_lora_rank", &c->q_lora}, {"kv_lora_rank", &c->kv_lora},
            {"qk_nope_head_dim", &c->qk_nope}, {"qk_rope_head_dim", &c->qk_rope}, {"v_head_dim", &c->v_dim}, {"index_n_heads", &c->idx_heads},
            {"index_head_dim", &c->idx_dim}, {"index_topk", &c->idx_topk}, {"linear_num_key_heads", &c->gdn_k_heads},
            {"linear_num_value_heads", &c->gdn_v_heads}, {"linear_key_head_dim", &c->gdn_k_dim}, {"linear_value_head_dim", &c->gdn_v_dim},
            {"linear_conv_kernel_dim", &c->gdn_conv}, {"num_nextn_predict_layers", &c->mtp_layers}
        };
        bool jok = SpJsonU32Fields(&doc, root, uf, sizeof(uf) / sizeof(uf[0])) && SpR1JsonF32(&doc, root, "rms_norm_eps", &c->rms_eps) &&
                   SpR1JsonF32(&doc, root, "final_logit_softcapping", &c->softcap) && SpR1JsonF32(&doc, root, "rope_theta", &c->rope_theta) &&
                   SpR1JsonF32(&doc, root, "linear_sigmoid_gate_scale", &c->gdn_gate_scale);
        SparkJsonDocumentDestroy(&doc);
        if (!jok || c->hidden == 0u || c->layers == 0u || c->dense_layers > c->layers || c->vocab == 0u || c->heads == 0u ||
            c->gdn_k_heads == 0u || c->gdn_v_heads < c->gdn_k_heads || (c->gdn_v_heads % c->gdn_k_heads) != 0u ||
            c->gdn_k_dim == 0u || c->gdn_v_dim == 0u || c->gdn_conv == 0u || c->q_lora == 0u || c->kv_lora == 0u || c->qk_nope == 0u ||
            c->qk_rope < 2u || (c->qk_rope % 2u) != 0u || c->qk_rope > 128u || c->v_dim == 0u || c->idx_heads == 0u || c->idx_dim == 0u ||
            c->idx_topk == 0u || c->dense_inter == 0u || (c->dense_layers < c->layers && (c->moe_inter == 0u || c->experts == 0u || c->top_k == 0u || c->top_k > c->experts)) ||
            !isfinite(c->rms_eps) || c->rms_eps <= 0.0f || !isfinite(c->softcap) || c->softcap < 0.0f || !isfinite(c->rope_theta) || c->rope_theta <= 1.0f || !isfinite(c->gdn_gate_scale))
            return false;
        {
            const uint64_t qk = (uint64_t)c->qk_nope + c->qk_rope, slot = (uint64_t)c->kv_lora + c->qk_rope, rep = c->gdn_v_heads / c->gdn_k_heads;
            const uint64_t grp_r = 2ull * c->gdn_k_dim + 2ull * rep * c->gdn_v_dim, tot_r = grp_r <= UINT32_MAX ? (uint64_t)c->gdn_k_heads * grp_r : (uint64_t)UINT32_MAX + 1u;
            return 2ull * c->hidden <= UINT32_MAX && c->hidden <= UINT32_MAX - SP_FP8_E4M3_GROUP && 2ull * c->dense_inter <= UINT32_MAX &&
                   (c->dense_layers == c->layers || (2ull * c->moe_inter <= UINT32_MAX && c->moe_inter <= UINT32_MAX - SP_FP8_E4M3_GROUP)) &&
                   qk <= UINT32_MAX && slot <= UINT32_MAX && (uint64_t)c->heads * qk <= UINT32_MAX && (uint64_t)c->heads * c->v_dim <= UINT32_MAX &&
                   (uint64_t)c->idx_heads * c->idx_dim <= UINT32_MAX && (uint64_t)c->gdn_v_heads * c->gdn_v_dim <= UINT32_MAX && tot_r <= UINT32_MAX &&
                   2ull * c->dense_inter <= SIZE_MAX / sizeof(uint16_t) / c->hidden && tot_r <= SIZE_MAX / sizeof(float) / c->hidden &&
                   tot_r <= SIZE_MAX / sizeof(uint16_t) / c->gdn_conv &&
                   (c->dense_layers == c->layers || (uint64_t)c->experts <= SIZE_MAX / sizeof(float) / c->moe_inter / c->hidden);
        }
    }
}

static bool SpGc4EmitYarnInvFreq(SpRankWriter *w, const SpGc4Cfg *c)
{
    const uint32_t half = c->qk_rope / 2u;
    float inv_buf[64];
    uint32_t sh[1] = { half };
    return SpComputeYarnInvFreq(c->qk_rope, (double)c->rope_theta, SPARK_GIGACHAT4_MODEL_YARN_ORIG,
               SPARK_GIGACHAT4_MODEL_YARN_FACTOR, SPARK_GIGACHAT4_MODEL_YARN_BETA_FAST, SPARK_GIGACHAT4_MODEL_YARN_BETA_SLOW, false, inv_buf) &&
           SpWriterAppendEntry(w, "yarn_inv_freq", "f32", sh, 1u, inv_buf, (size_t)half * sizeof(float), false, 0.0f);
}

static bool SpGc4EmitNorm(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_pfx, const char *dst_pfx, uint32_t dim)
{
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "%s.weight", src_pfx); snprintf(d, sizeof(d), "%s.weight", dst_pfx);
    if (!SpR1EmitBf16Rows(w, ckpt, s, d, dim, 1u, 0u, dim, true)) return false;
    snprintf(s, sizeof(s), "%s.gate_up_projection.weight", src_pfx); snprintf(d, sizeof(d), "%s.gate_up", dst_pfx);
    if (!SpR1EmitBf16Rows(w, ckpt, s, d, SPARK_GIGACHAT4_MODEL_NORM_RANK, dim, 0u, SPARK_GIGACHAT4_MODEL_NORM_RANK, false)) return false;
    snprintf(s, sizeof(s), "%s.gate_down_projection.weight", src_pfx); snprintf(d, sizeof(d), "%s.gate_down", dst_pfx);
    return SpR1EmitBf16Rows(w, ckpt, s, d, dim, SPARK_GIGACHAT4_MODEL_NORM_RANK, 0u, dim, false);
}

static bool SpGc4EmitLinear(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst,
    uint32_t tot_r, uint32_t tot_c, uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc, bool is_fp8)
{
    char wn[SP_NAME_CAP];
    if (is_fp8) return SpE55EmitFp8(w, ckpt, pfx, dst, tot_r, tot_c, r0, nr, c0, nc);
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    if (r0 == 0u && nr == tot_r && (c0 != 0u || nc != tot_c))
        return SpR1EmitBf16Cols(w, ckpt, wn, dst, tot_r, tot_c, c0, nc);
    if (c0 == 0u && nc == tot_c)
        return SpR1EmitBf16Rows(w, ckpt, wn, dst, tot_r, tot_c, r0, nr, false);
    return false;
}

static bool SpGc4EmitBf16GateUp(SpRankWriter *w, const SpCheckpoint *ckpt, const char *g_src, const char *u_src,
    const char *dst, uint32_t tot_r, uint32_t cols, uint32_t r0, uint32_t nr)
{
    if ((uint64_t)nr > UINT32_MAX / 2u || (cols != 0u && 2ull * nr > SIZE_MAX / sizeof(uint16_t) / cols)) return false;
    uint16_t *buf = (uint16_t *)malloc((size_t)2u * nr * cols * sizeof(uint16_t));
    uint32_t sh[2] = { 2u * nr, cols };
    bool ok = (buf != 0) && SpR1CopyBf16Rows(ckpt, g_src, tot_r, cols, r0, nr, buf) &&
         SpR1CopyBf16Rows(ckpt, u_src, tot_r, cols, r0, nr, buf + (size_t)nr * cols) &&
         SpWriterAppendEntry(w, dst, "bf16", sh, 2u, buf, (size_t)2u * nr * cols * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpGc4EmitGdnQkvz(SpRankWriter *w, const SpCheckpoint *ckpt, const SpGc4Cfg *c, uint32_t l, uint32_t rank, uint32_t tp, bool is_fp8)
{
    const uint32_t H = c->hidden, ng = c->gdn_k_heads, nv = c->gdn_v_heads, rep = nv / ng;
    const uint32_t ng_loc = ng / tp, nv_loc = nv / tp, g0 = rank * ng_loc;
    const uint32_t kd = c->gdn_k_dim, vd = c->gdn_v_dim, grp_r = 2u * kd + 2u * rep * vd;
    const uint32_t tot_r = ng * grp_r, out_qk = ng_loc * kd, out_v = nv_loc * vd, out_r = 2u * out_qk + 2u * out_v;
    const uint32_t sc_c = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    char wn[SP_NAME_CAP], sn[SP_NAME_CAP], dst[SPARK_NAMED_PACK_MAX_NAME_BYTES], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t g, sh_w[2] = { out_r, H }, sh_s[2] = { out_r, sc_c };
    bool ok = true;
    snprintf(wn, sizeof(wn), "model.layers.%u.self_attn.in_proj_qkvz.weight", l); snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.in_proj_qkvz.weight_scale_inv", l);
    snprintf(dst, sizeof(dst), "layers.%u.gdn_qkvz", l); snprintf(dsc, sizeof(dsc), "layers.%u.gdn_qkvz.scale", l);
    if (is_fp8)
    {
        uint8_t *wb = (uint8_t *)malloc((size_t)out_r * H);
        float *sb = (float *)malloc((size_t)out_r * sc_c * sizeof(float));
        ok = (wb != 0 && sb != 0);
        for (g = 0u; ok && g < ng_loc; ++g)
        {
            const uint32_t src_g = (g0 + g) * grp_r;
            const uint32_t oq = g * kd, ok_ = out_qk + g * kd, ov = 2u * out_qk + g * rep * vd, oz = 2u * out_qk + out_v + g * rep * vd;
            ok = SpE55CopyFp8Slice(ckpt, wn, sn, tot_r, H, src_g, kd, 0u, H, wb + (size_t)oq * H, sb + (size_t)oq * sc_c) &&
                 SpE55CopyFp8Slice(ckpt, wn, sn, tot_r, H, src_g + kd, kd, 0u, H, wb + (size_t)ok_ * H, sb + (size_t)ok_ * sc_c) &&
                 SpE55CopyFp8Slice(ckpt, wn, sn, tot_r, H, src_g + 2u * kd, rep * vd, 0u, H, wb + (size_t)ov * H, sb + (size_t)ov * sc_c) &&
                 SpE55CopyFp8Slice(ckpt, wn, sn, tot_r, H, src_g + 2u * kd + rep * vd, rep * vd, 0u, H, wb + (size_t)oz * H, sb + (size_t)oz * sc_c);
        }
        ok = ok && SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)out_r * H, false, 0.0f) &&
             SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, sb, (size_t)out_r * sc_c * sizeof(float), false, 0.0f);
        free(wb); free(sb);
        return ok;
    }
    {
        uint16_t *bb = (uint16_t *)malloc((size_t)out_r * H * sizeof(uint16_t));
        ok = (bb != 0);
        for (g = 0u; ok && g < ng_loc; ++g)
        {
            const uint32_t src_g = (g0 + g) * grp_r;
            const uint32_t oq = g * kd, ok_ = out_qk + g * kd, ov = 2u * out_qk + g * rep * vd, oz = 2u * out_qk + out_v + g * rep * vd;
            ok = SpR1CopyBf16Rows(ckpt, wn, tot_r, H, src_g, kd, bb + (size_t)oq * H) &&
                 SpR1CopyBf16Rows(ckpt, wn, tot_r, H, src_g + kd, kd, bb + (size_t)ok_ * H) &&
                 SpR1CopyBf16Rows(ckpt, wn, tot_r, H, src_g + 2u * kd, rep * vd, bb + (size_t)ov * H) &&
                 SpR1CopyBf16Rows(ckpt, wn, tot_r, H, src_g + 2u * kd + rep * vd, rep * vd, bb + (size_t)oz * H);
        }
        ok = ok && SpWriterAppendEntry(w, dst, "bf16", sh_w, 2u, bb, (size_t)out_r * H * sizeof(uint16_t), false, 0.0f);
        free(bb);
        return ok;
    }
}

static bool SpGc4EmitGdnMisc(SpRankWriter *w, const SpCheckpoint *ckpt, const SpGc4Cfg *c, uint32_t l, uint32_t rank, uint32_t tp)
{
    const uint32_t H = c->hidden, ng = c->gdn_k_heads, nv = c->gdn_v_heads, rep = nv / ng;
    const uint32_t ng_loc = ng / tp, nv_loc = nv / tp, g0 = rank * ng_loc, v0 = rank * nv_loc;
    const uint32_t kd = c->gdn_k_dim, vd = c->gdn_v_dim, tot_ch = 2u * ng * kd + nv * vd, loc_ch = 2u * ng_loc * kd + nv_loc * vd;
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint16_t *ba = (uint16_t *)malloc((size_t)2u * nv_loc * H * sizeof(uint16_t));
    uint16_t *cv = (uint16_t *)malloc((size_t)loc_ch * c->gdn_conv * sizeof(uint16_t));
    uint16_t *nw = (uint16_t *)malloc((size_t)vd * sizeof(uint16_t));
    uint32_t sh_ba[2] = { 2u * nv_loc, H }, sh_cv[2] = { loc_ch, c->gdn_conv }, sh_nw[1] = { vd }, g, i;
    bool ok = (ba != 0 && cv != 0 && nw != 0);
    snprintf(s, sizeof(s), "model.layers.%u.self_attn.in_proj_ba.weight", l);
    for (g = 0u; ok && g < ng_loc; ++g)
    {
        const uint32_t sg = (g0 + g) * (2u * rep);
        ok = SpR1CopyBf16Rows(ckpt, s, 2u * nv, H, sg, rep, ba + (size_t)(g * rep) * H) &&
             SpR1CopyBf16Rows(ckpt, s, 2u * nv, H, sg + rep, rep, ba + (size_t)(nv_loc + g * rep) * H);
    }
    snprintf(d, sizeof(d), "layers.%u.gdn_ba", l);
    ok = ok && SpWriterAppendEntry(w, d, "bf16", sh_ba, 2u, ba, (size_t)2u * nv_loc * H * sizeof(uint16_t), false, 0.0f);
    snprintf(s, sizeof(s), "model.layers.%u.self_attn.conv1d.weight", l);
    ok = ok && SpR1CopyBf16Rows(ckpt, s, tot_ch, c->gdn_conv, g0 * kd, ng_loc * kd, cv) &&
         SpR1CopyBf16Rows(ckpt, s, tot_ch, c->gdn_conv, ng * kd + g0 * kd, ng_loc * kd, cv + (size_t)(ng_loc * kd) * c->gdn_conv) &&
         SpR1CopyBf16Rows(ckpt, s, tot_ch, c->gdn_conv, 2u * ng * kd + v0 * vd, nv_loc * vd, cv + (size_t)(2u * ng_loc * kd) * c->gdn_conv);
    snprintf(d, sizeof(d), "layers.%u.gdn_conv", l);
    ok = ok && SpWriterAppendEntry(w, d, "bf16", sh_cv, 2u, cv, (size_t)loc_ch * c->gdn_conv * sizeof(uint16_t), false, 0.0f);
    snprintf(s, sizeof(s), "model.layers.%u.self_attn.A_log", l); snprintf(d, sizeof(d), "layers.%u.gdn_a_log", l);
    ok = ok && SpR1EmitF32(w, ckpt, s, d, nv, v0, nv_loc, 0u);
    snprintf(s, sizeof(s), "model.layers.%u.self_attn.dt_bias", l); snprintf(d, sizeof(d), "layers.%u.gdn_dt_bias", l);
    ok = ok && SpR1EmitF32(w, ckpt, s, d, nv, v0, nv_loc, 0u);
    snprintf(s, sizeof(s), "model.layers.%u.self_attn.norm.weight", l);
    if (ok)
    {
        const SpTensorMeta *tm = 0; const uint8_t *raw = SpNeedFloatRaw(ckpt, s, vd, &tm);
        if (raw == 0) ok = false;
        else
        {
            for (i = 0u; i < vd; ++i) nw[i] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, i) * c->gdn_gate_scale);
            snprintf(d, sizeof(d), "layers.%u.gdn_norm", l);
            ok = SpWriterAppendEntry(w, d, "bf16", sh_nw, 1u, nw, (size_t)vd * sizeof(uint16_t), false, 0.0f);
        }
    }
    free(ba); free(cv); free(nw);
    return ok;
}

static bool SpGc4EmitExpertsQ(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l, const char *part, const char *dst,
    uint32_t exp0, uint32_t local_e, uint32_t out_d, uint32_t in_d, bool is_fp8, uint32_t exp_codec)
{
    char wn[SP_NAME_CAP], sn[SP_NAME_CAP], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t sc_c = (in_d + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    uint32_t sh_w[3] = { local_e, out_d, in_d }, sh_s[3] = { local_e, out_d, sc_c }, e;
    bool ok = true;
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    if (exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1)
    {
        float *fv = (float *)malloc((size_t)local_e * out_d * in_d * sizeof(float));
        ok = fv != 0;
        if (ok && is_fp8) {
            uint8_t *wb = (uint8_t *)malloc((size_t)out_d * in_d); float *sb = (float *)malloc((size_t)out_d * sc_c * sizeof(float));
            ok = wb != 0 && sb != 0;
            for (e = 0u; ok && e < local_e; ++e) {
                snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight", l, exp0 + e, part);
                snprintf(sn, sizeof(sn), "model.layers.%u.mlp.experts.%u.%s.weight_scale_inv", l, exp0 + e, part);
                ok = SpE55CopyFp8Slice(ckpt, wn, sn, out_d, in_d, 0u, out_d, 0u, in_d, wb, sb);
                for (uint32_t r = 0u; ok && r < out_d; ++r) for (uint32_t col = 0u; col < in_d; ++col)
                    fv[((size_t)e * out_d + r) * in_d + col] = SpFp8E4M3ToF32(wb[(size_t)r * in_d + col]) * sb[(size_t)r * sc_c + (col / SP_FP8_E4M3_GROUP)];
            }
            free(wb); free(sb);
        } else if (ok) {
            uint16_t *bb = (uint16_t *)malloc((size_t)out_d * in_d * sizeof(uint16_t)); ok = bb != 0;
            for (e = 0u; ok && e < local_e; ++e) {
                snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight", l, exp0 + e, part);
                ok = SpR1CopyBf16Rows(ckpt, wn, out_d, in_d, 0u, out_d, bb);
                for (size_t k = 0u; ok && k < (size_t)out_d * in_d; ++k) fv[(size_t)e * out_d * in_d + k] = SpBf16ToF32(bb[k]);
            }
            free(bb);
        }
        ok = ok && SpEmitQuantF32(w, dst, fv, local_e, out_d, in_d, SPARK_WEIGHT_CODEC_NVFP4_E2M1, false);
        free(fv); return ok;
    }
    if (is_fp8)
    {
        uint8_t *wb = (uint8_t *)malloc((size_t)local_e * out_d * in_d);
        float *sb = (float *)malloc((size_t)local_e * out_d * sc_c * sizeof(float));
        ok = (wb != 0 && sb != 0);
        for (e = 0u; ok && e < local_e; ++e)
        {
            snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight", l, exp0 + e, part);
            snprintf(sn, sizeof(sn), "model.layers.%u.mlp.experts.%u.%s.weight_scale_inv", l, exp0 + e, part);
            ok = SpE55CopyFp8Slice(ckpt, wn, sn, out_d, in_d, 0u, out_d, 0u, in_d, wb + (size_t)e * out_d * in_d, sb + (size_t)e * out_d * sc_c);
        }
        ok = ok && SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 3u, wb, (size_t)local_e * out_d * in_d, false, 0.0f) &&
             SpWriterAppendEntry(w, dsc, "f32", sh_s, 3u, sb, (size_t)local_e * out_d * sc_c * sizeof(float), false, 0.0f);
        free(wb); free(sb); return ok;
    }
    {
        uint16_t *bb = (uint16_t *)malloc((size_t)local_e * out_d * in_d * sizeof(uint16_t));
        ok = (bb != 0);
        for (e = 0u; ok && e < local_e; ++e) { snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight", l, exp0 + e, part); ok = SpR1CopyBf16Rows(ckpt, wn, out_d, in_d, 0u, out_d, bb + (size_t)e * out_d * in_d); }
        ok = ok && SpWriterAppendEntry(w, dst, "bf16", sh_w, 3u, bb, (size_t)local_e * out_d * in_d * sizeof(uint16_t), false, 0.0f);
        free(bb); return ok;
    }
}

static bool SpGc4EmitExperts(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t l, const char *part, const char *dst,
    uint32_t exp0, uint32_t local_e, uint32_t out_d, uint32_t in_d, bool is_fp8)
{ return SpGc4EmitExpertsQ(w, ckpt, l, part, dst, exp0, local_e, out_d, in_d, is_fp8, is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16); }

static bool SpGc4EmitLayer(SpRankWriter *w, const SpCheckpoint *ckpt, const SpGc4Cfg *c, uint32_t l, uint32_t rank, uint32_t tp, bool is_fp8, uint32_t exp_codec)
{
    const uint32_t H = c->hidden, lh = c->heads / tp, h0 = rank * lh, qk = c->qk_nope + c->qk_rope, slot = c->kv_lora + c->qk_rope;
    const uint32_t le = c->experts / tp, exp0 = rank * le, d_rows = c->dense_inter / tp, sh_rows = c->moe_inter / tp;
    const uint32_t nv_loc = c->gdn_v_heads / tp, v0 = rank * nv_loc;
    char s1[SP_NAME_CAP], s2[SP_NAME_CAP], d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "model.layers.%u.input_layernorm", l); snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
    ok = ok && SpGc4EmitNorm(w, ckpt, s1, d1, H);
    snprintf(s1, sizeof(s1), "model.layers.%u.post_self_attn_layernorm", l); snprintf(d1, sizeof(d1), "layers.%u.post_attn_norm", l);
    ok = ok && SpGc4EmitNorm(w, ckpt, s1, d1, H);
    snprintf(s1, sizeof(s1), "model.layers.%u.post_attention_layernorm", l); snprintf(d1, sizeof(d1), "layers.%u.pre_mlp_norm", l);
    ok = ok && SpGc4EmitNorm(w, ckpt, s1, d1, H);
    snprintf(s1, sizeof(s1), "model.layers.%u.post_feedforward_layernorm", l); snprintf(d1, sizeof(d1), "layers.%u.post_mlp_norm", l);
    ok = ok && SpGc4EmitNorm(w, ckpt, s1, d1, H);
    if (SparkGigaChat4IsFullAttn(l) != 0u)
    {
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_proj", l); snprintf(d1, sizeof(d1), "layers.%u.attn_q_a", l);
        ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, c->q_lora, H, 0u, c->q_lora, 0u, H, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_layernorm", l); snprintf(d1, sizeof(d1), "layers.%u.attn_q_a_norm", l);
        ok = ok && SpGc4EmitNorm(w, ckpt, s1, d1, c->q_lora);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_b_proj", l); snprintf(d1, sizeof(d1), "layers.%u.attn_q_b", l);
        ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, c->heads * qk, c->q_lora, h0 * qk, lh * qk, 0u, c->q_lora, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_proj_with_mqa", l); snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a", l);
        ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, slot, H, 0u, slot, 0u, H, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_layernorm", l); snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a_norm", l);
        ok = ok && SpGc4EmitNorm(w, ckpt, s1, d1, c->kv_lora);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_b_proj", l); snprintf(d1, sizeof(d1), "layers.%u.attn_uk", l); snprintf(d2, sizeof(d2), "layers.%u.attn_uv", l);
        ok = ok && SpE55EmitDsaKvB(w, ckpt, s1, d1, d2, c->heads, h0, lh, c->qk_nope, c->v_dim, c->kv_lora);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.gate_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.attn_gate", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->heads * c->v_dim, H, h0 * c->v_dim, lh * c->v_dim, false);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.o_proj", l); snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
        ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, H, c->heads * c->v_dim, 0u, H, h0 * c->v_dim, lh * c->v_dim, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.indexer.wq_b", l); snprintf(d1, sizeof(d1), "layers.%u.index_q", l);
        ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, c->idx_heads * c->idx_dim, c->q_lora, 0u, c->idx_heads * c->idx_dim, 0u, c->q_lora, is_fp8);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.indexer.wk.weight", l); snprintf(d1, sizeof(d1), "layers.%u.index_k", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->idx_dim, H, 0u, c->idx_dim, false);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.indexer.k_norm.weight", l); snprintf(d1, sizeof(d1), "layers.%u.index_k_norm", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->idx_dim, 1u, 0u, c->idx_dim, true);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.indexer.weights_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.index_weights", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->idx_heads, H, 0u, c->idx_heads, false);
    }
    else
    {
        ok = ok && SpGc4EmitGdnQkvz(w, ckpt, c, l, rank, tp, is_fp8) && SpGc4EmitGdnMisc(w, ckpt, c, l, rank, tp);
        snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.out_proj", l); snprintf(d1, sizeof(d1), "layers.%u.gdn_out", l);
        ok = ok && SpGc4EmitLinear(w, ckpt, s1, d1, H, c->gdn_v_heads * c->gdn_v_dim, 0u, H, v0 * c->gdn_v_dim, nv_loc * c->gdn_v_dim, is_fp8);
    }
    if (l < c->dense_layers)
    {
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj.weight", l); snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj.weight", l);
        snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
        ok = ok && SpGc4EmitBf16GateUp(w, ckpt, s1, s2, d1, c->dense_inter, H, rank * d_rows, d_rows);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
        ok = ok && SpR1EmitBf16Cols(w, ckpt, s1, d1, H, c->dense_inter, rank * d_rows, d_rows);
    }
    else
    {
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.weight", l); snprintf(d1, sizeof(d1), "layers.%u.router", l);
        ok = ok && SpR1EmitBf16Rows(w, ckpt, s1, d1, c->experts, H, 0u, c->experts, false);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.e_score_correction_bias", l); snprintf(d1, sizeof(d1), "layers.%u.router_bias", l);
        ok = ok && SpR1EmitF32(w, ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.shared_experts.gate_proj.weight", l); snprintf(s2, sizeof(s2), "model.layers.%u.mlp.shared_experts.up_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.shared_gate_up", l);
        ok = ok && SpGc4EmitBf16GateUp(w, ckpt, s1, s2, d1, c->moe_inter, H, rank * sh_rows, sh_rows);
        snprintf(s1, sizeof(s1), "model.layers.%u.mlp.shared_experts.down_proj.weight", l); snprintf(d1, sizeof(d1), "layers.%u.shared_down", l);
        ok = ok && SpR1EmitBf16Cols(w, ckpt, s1, d1, H, c->moe_inter, rank * sh_rows, sh_rows);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l); ok = ok && SpGc4EmitExpertsQ(w, ckpt, l, "gate_proj", d1, exp0, le, c->moe_inter, H, is_fp8, exp_codec);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l); ok = ok && SpGc4EmitExpertsQ(w, ckpt, l, "up_proj", d1, exp0, le, c->moe_inter, H, is_fp8, exp_codec);
        snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l); ok = ok && SpGc4EmitExpertsQ(w, ckpt, l, "down_proj", d1, exp0, le, H, c->moe_inter, is_fp8, exp_codec);
    }
    return ok;
}

static bool SpGc4PackRank(const SpCheckpoint *ckpt, const SpGc4Cfg *c, const char *out_dir, const char *pack_name, uint32_t tp, uint32_t rank, bool is_fp8, uint32_t exp_codec)
{
    const uint32_t vr = c->vocab / tp, le = c->experts / tp, full_l = c->layers / SPARK_GIGACHAT4_MODEL_FULL_PERIOD, gdn_l = c->layers - full_l;
    const char *tag = exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? (is_fp8 ? "fp8_nvfp4" : "bf16_nvfp4") : (is_fp8 ? "fp8" : "bf16");
    SpRankWriter w; char cfg[1024]; uint32_t l; bool ok;
    memset(&w, 0, sizeof(w));
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%u.sp", out_dir, pack_name, tag, tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
    w.payload_fp = fopen(w.payload_path, "wb");
    if (w.payload_fp == 0) return false;
    ok = SpGc4EmitYarnInvFreq(&w, c) &&
         SpR1EmitBf16Rows(&w, ckpt, "model.embed_tokens.weight", "embed", c->vocab, c->hidden, rank * vr, vr, false) &&
         SpR1EmitBf16Rows(&w, ckpt, "lm_head.weight", "head", c->vocab, c->hidden, rank * vr, vr, false) &&
         SpGc4EmitNorm(&w, ckpt, "model.norm", "final_norm", c->hidden);
    for (l = 0u; ok && l < c->layers; ++l) ok = SpGc4EmitLayer(&w, ckpt, c, l, rank, tp, is_fp8, exp_codec);
    snprintf(cfg, sizeof(cfg),
        "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"full_layers\":%u,\"gdn_layers\":%u,"
        "\"dense_layers\":%u,\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"experts\":%u,"
        "\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"is_fp8\":%u}",
        tp, rank, c->hidden, c->layers, full_l, gdn_l, c->dense_layers, vr, c->dense_inter / tp,
        c->moe_inter / tp, c->experts, le, rank * le, c->top_k, c->moe_inter, is_fp8 ? 1u : 0u);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, tag);
    free(w.entries); return ok;
}

static int SpCmdPackGigaChat4(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "gigachat4";
    uint32_t tp = 16u, exp_codec = 0u, r, r_beg, r_end;
    int32_t only_rank = -1;
    SpGc4Cfg c; SpCheckpoint ckpt;
    bool is_fp8 = false, ok = true, aok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    for (int i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &only_rank);
        else if (strcmp(argv[i], "--expert-dtype") == 0 && i + 1 < argc) aok = aok && SpParseDtypeFlag(argv[++i], &exp_codec, true);
        else { fprintf(stderr, "sparkpipe_pack pack-gigachat4: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || source_dir == 0 || out_dir == 0 || !SpIsSafeName(pack_name) ||
        (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u) || only_rank >= (int32_t)tp)
    { fprintf(stderr, "usage: sparkpipe_pack pack-gigachat4 --source <dir> --out <dir> [--tp 1|2|4|8|16] [--rank R] [--name gigachat4] [--expert-dtype auto|bf16|fp8|nvfp4]\n"); return 2; }
    if (!SpGc4ParseConfig(source_dir, &c)) return 1;
    if ((c.vocab % tp) != 0u || (c.dense_layers < c.layers && (c.experts % tp) != 0u) ||
        (c.heads % tp) != 0u || (c.dense_inter % tp) != 0u || (c.dense_layers < c.layers && (c.moe_inter % tp) != 0u) ||
        (c.gdn_k_heads % tp) != 0u || (c.gdn_v_heads % tp) != 0u)
    { fprintf(stderr, "sparkpipe_pack pack-gigachat4: invalid tp=%u rank=%d for GigaChat4 geometry\n", tp, only_rank); return 1; }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    { const SpTensorMeta *probe = SpFindTensor(&ckpt, "model.layers.0.self_attn.in_proj_qkvz.weight"); if (probe != 0 && probe->dtype == SP_DTYPE_F8_E4M3) is_fp8 = true; }
    if (exp_codec == 0u) exp_codec = is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
    if (!SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    r_beg = only_rank >= 0 ? (uint32_t)only_rank : 0u; r_end = only_rank >= 0 ? (uint32_t)only_rank + 1u : tp;
    for (r = r_beg; ok && r < r_end; ++r) ok = SpGc4PackRank(&ckpt, &c, out_dir, pack_name, tp, r, is_fp8, exp_codec);
    SpCheckpointDestroy(&ckpt); return ok ? 0 : 1;
}

static int SpCmdPackGigaChat4Mtp(int argc, char **argv)
{
    const char *source_dir = 0, *out_arg = 0, *pack_name = "gigachat4_mtp";
    int i;
    SpGc4Cfg c;
    SpCheckpoint ckpt;
    SpRankWriter w;
    char s1[SP_NAME_CAP], s2[SP_NAME_CAP], cfg[1024]; uint32_t ml, H, qk, slot; bool is_fp8 = false, ok = true;
    memset(&ckpt, 0, sizeof(ckpt)); memset(&w, 0, sizeof(w));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_arg = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else { fprintf(stderr, "sparkpipe_pack pack-gigachat4-mtp: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (source_dir == 0 || out_arg == 0 || !SpIsSafeName(pack_name))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-gigachat4-mtp --source <dir> --out <dir_or_file> [--name gigachat4_mtp]\n");
        return 2;
    }
    if (!SpGc4ParseConfig(source_dir, &c) || !SpCheckpointLoad(source_dir, &ckpt)) { SpCheckpointDestroy(&ckpt); return 1; }
    ml = c.layers; H = c.hidden; qk = c.qk_nope + c.qk_rope; slot = c.kv_lora + c.qk_rope;
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_proj.weight", ml);
    { const SpTensorMeta *probe = SpFindTensor(&ckpt, s1); if (probe != 0 && probe->dtype == SP_DTYPE_F8_E4M3) is_fp8 = true; }
    {
        const size_t olen = strlen(out_arg);
        if (olen >= 3u && strcmp(out_arg + olen - 3u, ".sp") == 0)
            snprintf(w.final_path, sizeof(w.final_path), "%s", out_arg);
        else
        {
            if (!SpMakeDirs(out_arg)) { SpCheckpointDestroy(&ckpt); return 1; }
            snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp1.rank0.sp", out_arg, pack_name, is_fp8 ? "fp8" : "bf16");
        }
    }
    snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0) && SpGc4EmitYarnInvFreq(&w, &c);
    snprintf(s1, sizeof(s1), "model.layers.%u.embed_tokens.weight", ml);
    ok = ok && SpR1EmitBf16Rows(&w, &ckpt, SpFindTensor(&ckpt, s1) != 0 ? s1 : "model.embed_tokens.weight", "mtp.embed", c.vocab, H, 0u, c.vocab, false);
    snprintf(s1, sizeof(s1), "model.layers.%u.shared_head.head.weight", ml);
    ok = ok && SpR1EmitBf16Rows(&w, &ckpt, SpFindTensor(&ckpt, s1) != 0 ? s1 : "lm_head.weight", "mtp.head", c.vocab, H, 0u, c.vocab, false);
    snprintf(s1, sizeof(s1), "model.layers.%u.eh_proj.weight", ml);
    ok = ok && SpR1EmitBf16Rows(&w, &ckpt, s1, "mtp.eh_proj", H, 2u * H, 0u, H, false);
    snprintf(s1, sizeof(s1), "model.layers.%u.enorm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.enorm", H);
    snprintf(s1, sizeof(s1), "model.layers.%u.hnorm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.hnorm", H);
    snprintf(s1, sizeof(s1), "model.layers.%u.input_layernorm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.input_norm", H);
    snprintf(s1, sizeof(s1), "model.layers.%u.post_self_attn_layernorm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.post_attn_norm", H);
    snprintf(s1, sizeof(s1), "model.layers.%u.post_attention_layernorm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.pre_mlp_norm", H);
    snprintf(s1, sizeof(s1), "model.layers.%u.post_feedforward_layernorm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.post_mlp_norm", H);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_layernorm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.attn_q_a_norm", c.q_lora);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_layernorm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.attn_kv_a_norm", c.kv_lora);
    snprintf(s1, sizeof(s1), "model.layers.%u.shared_head.norm", ml); ok = ok && SpGc4EmitNorm(&w, &ckpt, s1, "mtp.head_norm", H);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_proj", ml); ok = ok && SpGc4EmitLinear(&w, &ckpt, s1, "mtp.attn_q_a", c.q_lora, H, 0u, c.q_lora, 0u, H, is_fp8);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_b_proj", ml); ok = ok && SpGc4EmitLinear(&w, &ckpt, s1, "mtp.attn_q_b", c.heads * qk, c.q_lora, 0u, c.heads * qk, 0u, c.q_lora, is_fp8);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_proj_with_mqa", ml); ok = ok && SpGc4EmitLinear(&w, &ckpt, s1, "mtp.attn_kv_a", slot, H, 0u, slot, 0u, H, is_fp8);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_b_proj", ml); ok = ok && SpE55EmitDsaKvB(&w, &ckpt, s1, "mtp.attn_uk", "mtp.attn_uv", c.heads, 0u, c.heads, c.qk_nope, c.v_dim, c.kv_lora);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.gate_proj.weight", ml); ok = ok && SpR1EmitBf16Rows(&w, &ckpt, s1, "mtp.attn_gate", c.heads * c.v_dim, H, 0u, c.heads * c.v_dim, false);
    snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.o_proj", ml); ok = ok && SpGc4EmitLinear(&w, &ckpt, s1, "mtp.attn_out", H, c.heads * c.v_dim, 0u, H, 0u, c.heads * c.v_dim, is_fp8);
    snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj.weight", ml); snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj.weight", ml);
    ok = ok && SpGc4EmitBf16GateUp(&w, &ckpt, s1, s2, "mtp.ffn_gate_up", c.dense_inter, H, 0u, c.dense_inter);
    snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj.weight", ml); ok = ok && SpR1EmitBf16Rows(&w, &ckpt, s1, "mtp.ffn_down", H, c.dense_inter, 0u, H, false);
    snprintf(cfg, sizeof(cfg),
        "{\"checkpoint_config\":{\"vocab_size\":%u,\"hidden_size\":%u,\"num_attention_heads\":%u,\"q_lora_rank\":%u,"
        "\"kv_lora_rank\":%u,\"qk_nope_head_dim\":%u,\"qk_rope_head_dim\":%u,\"v_head_dim\":%u,"
        "\"intermediate_size\":%u,\"is_fp8\":%u,\"rms_norm_eps\":%.8g,\"final_logit_softcapping\":%.8g}}",
        c.vocab, H, c.heads, c.q_lora, c.kv_lora, c.qk_nope, c.qk_rope, c.v_dim,
        c.dense_inter, is_fp8 ? 1u : 0u, (double)c.rms_eps, (double)c.softcap);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, is_fp8 ? "fp8" : "bf16");
    free(w.entries);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
