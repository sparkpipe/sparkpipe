#pragma once
#include <inttypes.h>

#include "sparkpipe/spark_ernie55_model.h"
#include "sparkpipe_pack_arena.h"

static SpPackArena g_e55_ar;

#define SpE55Need SpNeedTensor

typedef struct SpE55Cfg {
    uint32_t hidden;
    uint32_t layers;
    uint32_t vocab;
    uint32_t heads;
    uint32_t hca_dim;
    uint32_t hca_nope;
    uint32_t rope_dim;
    uint32_t q_lora;
    uint32_t kv_lora;
    uint32_t o_groups;
    uint32_t o_lora;
    uint32_t vha_rank;
    uint32_t swa;
    uint32_t mla_nope;
    uint32_t mla_v;
    uint32_t idx_heads;
    uint32_t idx_dim;
    uint32_t idx_topk;
    uint32_t dense_inter;
    uint32_t moe_latent;
    uint32_t moe_inter;
    uint32_t shared_inter;
    uint32_t experts;
    uint32_t top_k;
    uint32_t hc_mult;
    uint32_t mtp_layers;
    uint32_t mtp_block;
    uint32_t mtp_markov;
    uint32_t mtp_noise;
    uint32_t mtp_taps;
    float rms_eps;
    float hc_eps;
    float rope_theta;
    float comp_rope_theta;
} SpE55Cfg;

typedef struct ErDims {
    uint32_t rows;
    uint32_t cols;
} ErDims;

typedef struct ErSlice {
    ErDims tot;
    ErDims off;
    ErDims len;
    uint32_t blk;
} ErSlice;

typedef struct ErNames {
    const char *w;
    const char *s;
} ErNames;

typedef struct ErFpBuf {
    uint8_t *w;
    float *s;
} ErFpBuf;

typedef struct ErExpSpec {
    const char *lpfx;
    const char *part;
    const char *dst;
    uint32_t exp0;
    uint32_t count;
    uint32_t out_dim;
    uint32_t in_dim;
    bool mxfp4;
} ErExpSpec;

typedef struct ErCtx {
    SpRankWriter *w;
    const SpCheckpoint *ckpt;
    const SpCheckpoint *fi;
    const SpE55Cfg *cfg;
    uint32_t rank;
    uint32_t tp;
    bool mxfp4;
} ErCtx;

static void er_init_cfg_defaults(SpE55Cfg *c) {
    memset(c, 0, sizeof(*c));
    c->hidden = SPARK_ERNIE55_MODEL_HIDDEN;
    c->layers = SPARK_ERNIE55_MODEL_LAYERS;
    c->vocab = SPARK_ERNIE55_MODEL_VOCAB;
    c->heads = SPARK_ERNIE55_MODEL_HEADS;
    c->hca_dim = SPARK_ERNIE55_MODEL_HCA_HEAD_DIM;
    c->hca_nope = SPARK_ERNIE55_MODEL_HCA_QK_NOPE;
    c->rope_dim = SPARK_ERNIE55_MODEL_HCA_QK_ROPE;
    c->q_lora = SPARK_ERNIE55_MODEL_Q_LORA;
    c->kv_lora = SPARK_ERNIE55_MODEL_KV_LORA;
    c->o_groups = SPARK_ERNIE55_MODEL_O_GROUPS;
    c->o_lora = SPARK_ERNIE55_MODEL_O_LORA;
    c->vha_rank = SPARK_ERNIE55_MODEL_VHA_RANK;
    c->swa = SPARK_ERNIE55_MODEL_SLIDING_WINDOW;
    c->mla_nope = SPARK_ERNIE55_MODEL_MLA_QK_NOPE;
    c->mla_v = SPARK_ERNIE55_MODEL_MLA_V_DIM;
    c->idx_heads = SPARK_ERNIE55_MODEL_INDEX_HEADS;
    c->idx_dim = SPARK_ERNIE55_MODEL_INDEX_DIM;
    c->idx_topk = SPARK_ERNIE55_MODEL_INDEX_TOPK;
    c->dense_inter = SPARK_ERNIE55_MODEL_DENSE_INTER;
    c->moe_latent = SPARK_ERNIE55_MODEL_MOE_LATENT;
    c->moe_inter = SPARK_ERNIE55_MODEL_MOE_INTER;
    c->shared_inter = SPARK_ERNIE55_MODEL_SHARED_INTER;
    c->experts = SPARK_ERNIE55_MODEL_EXPERTS;
    c->top_k = SPARK_ERNIE55_MODEL_TOP_K;
    c->hc_mult = SPARK_ERNIE55_MODEL_HC_MULT;
    c->mtp_layers = SPARK_ERNIE55_MODEL_MTP_LAYERS;
    c->mtp_block = SPARK_ERNIE55_MODEL_MTP_BLOCK;
    c->mtp_markov = SPARK_ERNIE55_MODEL_MTP_MARKOV_RANK;
    c->mtp_noise = SPARK_ERNIE55_MODEL_MTP_NOISE_TOKEN;
    c->mtp_taps = SPARK_ERNIE55_MODEL_MTP_TAPS;
    c->rms_eps = SPARK_ERNIE55_MODEL_RMS_EPS;
    c->hc_eps = SPARK_ERNIE55_MODEL_HC_EPS;
    c->rope_theta = (float)SPARK_ERNIE55_MODEL_ROPE_THETA;
    c->comp_rope_theta = (float)SPARK_ERNIE55_MODEL_COMPRESS_ROPE_THETA;
}

static bool er_valid_dims(const SpE55Cfg *c) {
    if (c->hidden == 0u || c->layers == 0u || c->vocab == 0u) {
        return false;
    }
    if (c->heads == 0u || c->hca_dim == 0u || c->q_lora == 0u || c->kv_lora == 0u) {
        return false;
    }
    if (c->o_groups == 0u || c->o_lora < 2u || (c->o_lora % 2u) != 0u) {
        return false;
    }
    if (((c->heads * c->hca_dim) % (2u * c->o_groups)) != 0u || c->swa == 0u) {
        return false;
    }
    if (c->dense_inter == 0u || c->shared_inter == 0u) {
        return false;
    }
    return true;
}

static bool er_valid_moe(const SpE55Cfg *c) {
    if (c->moe_latent < SP_MX_GROUP || (c->moe_latent % SP_MX_GROUP) != 0u) {
        return false;
    }
    if (c->moe_inter < SP_MX_GROUP || (c->moe_inter % SP_MX_GROUP) != 0u) {
        return false;
    }
    if (c->experts == 0u || c->top_k == 0u || c->top_k > c->experts) {
        return false;
    }
    if (c->hc_mult == 0u || c->mtp_block == 0u || c->mtp_markov == 0u) {
        return false;
    }
    if (c->rope_dim < 2u || (c->rope_dim % 2u) != 0u || c->rope_dim > 128u) {
        return false;
    }
    if (c->rms_eps <= 0.0f || c->hc_eps <= 0.0f || c->rope_theta <= 0.0f) {
        return false;
    }
    return c->comp_rope_theta > 1.0f;
}

static bool er_parse_cfg_fields(const SparkJsonDocument *doc, int32_t root, SpE55Cfg *c) {
    bool ok = SpR1JsonU32(doc, root, "hidden_size", &c->hidden);
    ok = SpR1JsonU32(doc, root, "num_hidden_layers", &c->layers) && ok;
    ok = SpR1JsonU32(doc, root, "vocab_size", &c->vocab) && ok;
    ok = SpR1JsonU32(doc, root, "num_attention_heads", &c->heads) && ok;
    ok = SpR1JsonU32(doc, root, "intermediate_size", &c->dense_inter) && ok;
    ok = SpR1JsonU32(doc, root, "moe_intermediate_size", &c->moe_inter) && ok;
    ok = SpR1JsonU32(doc, root, "moe_latent_size", &c->moe_latent) && ok;
    ok = SpR1JsonU32(doc, root, "num_experts", &c->experts) && ok;
    ok = SpR1JsonU32(doc, root, "num_experts_per_tok", &c->top_k) && ok;
    ok = SpR1JsonU32(doc, root, "q_lora_rank", &c->q_lora) && ok;
    ok = SpR1JsonU32(doc, root, "o_groups", &c->o_groups) && ok;
    ok = SpR1JsonU32(doc, root, "o_lora_rank", &c->o_lora) && ok;
    ok = SpR1JsonU32(doc, root, "sliding_window", &c->swa) && ok;
    ok = SpR1JsonU32(doc, root, "hc_mult", &c->hc_mult) && ok;
    ok = SpR1JsonU32(doc, root, "dspark_block_size", &c->mtp_block) && ok;
    ok = SpR1JsonU32(doc, root, "dspark_markov_rank", &c->mtp_markov) && ok;
    ok = SpR1JsonU32(doc, root, "dspark_noise_token_id", &c->mtp_noise) && ok;
    ok = SpR1JsonU32(doc, root, "num_nextn_predict_layers", &c->mtp_layers) && ok;
    ok = SpR1JsonF32(doc, root, "rms_norm_eps", &c->rms_eps) && ok;
    ok = SpR1JsonF32(doc, root, "hc_eps", &c->hc_eps) && ok;
    ok = SpR1JsonF32(doc, root, "rope_theta", &c->rope_theta) && ok;
    ok = SpR1JsonF32(doc, root, "compress_rope_theta", &c->comp_rope_theta) && ok;
    return ok;
}

static bool er_parse_config(const char *source_dir, SpE55Cfg *c) {
    SparkJsonDocument doc;
    int32_t root = -1;
    er_init_cfg_defaults(c);
    if (!sp_pack_load_cfg_json(source_dir, &doc, &root, 0)) {
        return false;
    }
    bool jok = er_parse_cfg_fields(&doc, root, c);
    SparkJsonDocumentDestroy(&doc);
    return jok && er_valid_dims(c) && er_valid_moe(c);
}

static bool er_emit_rope_tables(SpRankWriter *w, const SpE55Cfg *c, bool emit_hca) {
    const uint32_t half = c->rope_dim / 2u;
    if (half > 64u) {
        return false;
    }
    const double d = (double)c->rope_dim;
    const double cb = (double)c->comp_rope_theta;
    const double db = (double)c->rope_theta;
    const double orig = SPARK_ERNIE55_MODEL_YARN_ORIG;
    const double fac = SPARK_ERNIE55_MODEL_YARN_FACTOR;
    const double bfast = SPARK_ERNIE55_MODEL_YARN_BETA_FAST;
    const double bslow = SPARK_ERNIE55_MODEL_YARN_BETA_SLOW;
    double lo = floor(d * log(orig / (bfast * 2.0 * 3.14159265358979323846)) / (2.0 * log(cb)));
    double hi = ceil(d * log(orig / (bslow * 2.0 * 3.14159265358979323846)) / (2.0 * log(cb)));
    if (lo < 0.0) {
        lo = 0.0;
    }
    if (hi > d - 1.0) {
        hi = d - 1.0;
    }
    if (lo == hi) {
        hi += 0.001;
    }
    float hca_inv[64];
    float dsa_inv[64];
    for (uint32_t p = 0u; p < half; ++p) {
        double ic = 1.0 / pow(cb, (2.0 * (double)p) / d);
        double ramp = ((double)p - lo) / (hi - lo);
        if (ramp < 0.0) {
            ramp = 0.0;
        }
        if (ramp > 1.0) {
            ramp = 1.0;
        }
        hca_inv[p] = (float)((ic / fac) * ramp + ic * (1.0 - ramp));
        dsa_inv[p] = (float)(1.0 / pow(db, (2.0 * (double)p) / d));
    }
    uint32_t sh[1] = { half };
    size_t bytes = (size_t)half * sizeof(float);
    if (emit_hca && !SpWriterAppendEntry(w, "hca_inv_freq", "f32", sh, 1u, hca_inv, bytes, false, 0.0f)) {
        return false;
    }
    return SpWriterAppendEntry(w, "dsa_inv_freq", "f32", sh, 1u, dsa_inv, bytes, false, 0.0f);
}

static void er_quant_row(const uint8_t *wr, const SpTensorMeta *tw, const ErSlice *sl, uint32_t r,
    const ErFpBuf *out) {
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sc_nc = (sl->len.cols + blk - 1u) / blk;
    const uint32_t gr = sl->off.rows + r;
    for (uint32_t cb = 0u; cb < sc_nc; ++cb) {
        uint32_t bc0 = cb * blk;
        uint32_t bc1 = bc0 + blk < sl->len.cols ? bc0 + blk : sl->len.cols;
        float amax = 0.0f;
        for (uint32_t c = bc0; c < bc1; ++c) {
            float v = fabsf(SpLoadElementF32(wr, tw->dtype, (size_t)gr * sl->tot.cols + sl->off.cols + c));
            amax = v > amax ? v : amax;
        }
        float sc = amax > 1.0e-12f ? amax / 448.0f : 1.0f;
        float inv = 1.0f / sc;
        out->s[(size_t)r * sc_nc + cb] = sc;
        for (uint32_t c = bc0; c < bc1; ++c) {
            float val = SpLoadElementF32(wr, tw->dtype, (size_t)gr * sl->tot.cols + sl->off.cols + c);
            out->w[(size_t)r * sl->len.cols + c] = SpF32ToFp8E4M3(val * inv);
        }
    }
}

static bool er_copy_prequant(const SpCheckpoint *ckpt, const uint8_t *wr, const SpTensorMeta *ts, const ErSlice *sl,
                             const ErFpBuf *out) {
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sc_tot_r = (sl->tot.rows + blk - 1u) / blk;
    const uint32_t sc_tot_c = (sl->tot.cols + blk - 1u) / blk;
    const uint32_t sc_nc = (sl->len.cols + blk - 1u) / blk;
    const uint32_t sc_c0 = sl->off.cols / blk;
    const uint8_t *sr = SpTensorTypedRaw(ckpt, ts, (uint64_t)sc_tot_r * sc_tot_c, false);
    if (!sr) {
        return false;
    }
    for (uint32_t r = 0u; r < sl->len.rows; ++r) {
        uint32_t gr = sl->off.rows + r;
        uint32_t rb = gr / blk;
        memcpy(out->w + (size_t)r * sl->len.cols, wr + (size_t)gr * sl->tot.cols + sl->off.cols,
            (size_t)sl->len.cols);
        for (uint32_t cb = 0u; cb < sc_nc; ++cb) {
            out->s[(size_t)r * sc_nc + cb] = SpLoadElementF32(sr, ts->dtype, (size_t)rb * sc_tot_c + sc_c0 + cb);
        }
    }
    return true;
}

static bool er_copy_slice(const SpCheckpoint *ckpt, const ErNames *nm, const ErSlice *sl, const ErFpBuf *out) {
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const SpTensorMeta *tw = SpNeedTensor(ckpt, nm->w);
    const SpTensorMeta *ts = nm->s ? SpFindTensor(ckpt, nm->s) : NULL;
    if (!tw || sl->off.rows > sl->tot.rows || sl->len.rows > sl->tot.rows - sl->off.rows) {
        return false;
    }
    if (sl->off.cols > sl->tot.cols || sl->len.cols > sl->tot.cols - sl->off.cols || (sl->off.cols % blk) != 0u) {
        return false;
    }
    const uint8_t *wr = SpTensorTypedRaw(ckpt, tw, (uint64_t)sl->tot.rows * sl->tot.cols, true);
    if (!wr) {
        return false;
    }
    if (tw->dtype == SP_DTYPE_F8_E4M3) {
        return er_copy_prequant(ckpt, wr, ts, sl, out);
    }
    for (uint32_t r = 0u; r < sl->len.rows; ++r) {
        er_quant_row(wr, tw, sl, r, out);
    }
    return true;
}

static void er_resolve_scale(const SpCheckpoint *ckpt, const char *pfx, char *sn, size_t cap) {
    snprintf(sn, cap, "%s.weight_scale_inv", pfx);
    if (!SpFindTensor(ckpt, sn)) {
        snprintf(sn, cap, "%s.weight_scale", pfx);
    }
}

static bool er_stage_fp_raw(SpRankWriter *w, const SpCheckpoint *ckpt, const ErNames *nm, const char *dst,
                            const ErSlice *sl) {
    const uint32_t sc_nc = (sl->len.cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    ErFpBuf out = {
        (uint8_t *)sp_pack_arena_take(&g_e55_ar, (size_t)sl->len.rows * sl->len.cols * sizeof(uint8_t), false),
        (float *)sp_pack_arena_take(&g_e55_ar, (size_t)sl->len.rows * sc_nc * sizeof(float), false),
    };
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16];
    uint32_t sh_w[2] = { sl->len.rows, sl->len.cols };
    uint32_t sh_s[2] = { sl->len.rows, sc_nc };
    bool ok = out.w != NULL && out.s != NULL;
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && er_copy_slice(ckpt, nm, sl, &out);
    ok = ok && SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 2u, out.w, (size_t)sl->len.rows * sl->len.cols,
        false, 0.0f);
    ok = ok &&
         SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, out.s, (size_t)sl->len.rows * sc_nc * sizeof(float), false,
             0.0f);
    sp_pack_arena_put(&g_e55_ar, out.s);
    sp_pack_arena_put(&g_e55_ar, out.w);
    return ok;
}

static bool er_emit_fp(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst,
    const ErSlice *sl) {
    char wn[SP_NAME_CAP + 24];
    char sn[SP_NAME_CAP + 24];
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    er_resolve_scale(ckpt, pfx, sn, sizeof(sn));
    ErNames nm = { wn, sn };
    return er_stage_fp_raw(w, ckpt, &nm, dst, sl);
}

static bool er_copy_pfx_slice(const SpCheckpoint *ckpt, const char *pfx, const ErSlice *sl, const ErFpBuf *out) {
    char wn[SP_NAME_CAP + 24];
    char sn[SP_NAME_CAP + 24];
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    er_resolve_scale(ckpt, pfx, sn, sizeof(sn));
    ErNames nm = { wn, sn };
    return er_copy_slice(ckpt, &nm, sl, out);
}

static bool er_stage_gate_up(SpRankWriter *w, const SpCheckpoint *ckpt, const ErNames *nm, const char *dst,
                             const ErSlice *sl) {
    const uint32_t nr = sl->len.rows;
    const uint32_t nc = sl->len.cols;
    const uint32_t sc_c = (nc + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    ErFpBuf out = {
        (uint8_t *)sp_pack_arena_take(&g_e55_ar, (size_t)2u * nr * nc, false),
        (float *)sp_pack_arena_take(&g_e55_ar, (size_t)2u * nr * sc_c * sizeof(float), false),
    };
    ErFpBuf hi = { out.w + (size_t)nr * nc, out.s + (size_t)nr * sc_c };
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16];
    uint32_t sh_w[2] = { 2u * nr, nc };
    uint32_t sh_s[2] = { 2u * nr, sc_c };
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    bool ok = out.w != NULL && out.s != NULL && er_copy_pfx_slice(ckpt, nm->w, sl, &out) &&
              er_copy_pfx_slice(ckpt, nm->s, sl, &hi);
    ok = ok && SpWriterAppendEntry(w, dst, "fp8_e4m3", sh_w, 2u, out.w, (size_t)2u * nr * nc, false, 0.0f);
    ok = ok && SpWriterAppendEntry(w, dsc, "f32", sh_s, 2u, out.s, (size_t)2u * nr * sc_c * sizeof(float), false,
        0.0f);
    sp_pack_arena_put(&g_e55_ar, out.s);
    sp_pack_arena_put(&g_e55_ar, out.w);
    return ok;
}

static bool er_emit_hc_triplet(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_pfx, const char *dst_pfx,
                               uint32_t hc_flat) {
    char sn[SP_NAME_CAP + 24];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES + 16];
    float sc[3];
    uint32_t sh[1] = { 3u };
    snprintf(sn, sizeof(sn), "%s.mapping_proj.weight", src_pfx);
    snprintf(dn, sizeof(dn), "%s_fn", dst_pfx);
    if (!SpEmitTranspose(w, ckpt, sn, dn, hc_flat, SPARK_ERNIE55_MODEL_HC_MIX, false)) {
        return false;
    }
    snprintf(sn, sizeof(sn), "%s.bias", src_pfx);
    snprintf(dn, sizeof(dn), "%s_base", dst_pfx);
    if (!SpR1EmitF32(w, ckpt, sn, dn, SPARK_ERNIE55_MODEL_HC_MIX, 0u, SPARK_ERNIE55_MODEL_HC_MIX, 0u)) {
        return false;
    }
    snprintf(sn, sizeof(sn), "%s.alpha_pre", src_pfx);
    if (!SpLoadScalarF32(ckpt, SpNeedTensor(ckpt, sn), &sc[0])) {
        return false;
    }
    snprintf(sn, sizeof(sn), "%s.alpha_post", src_pfx);
    if (!SpLoadScalarF32(ckpt, SpNeedTensor(ckpt, sn), &sc[1])) {
        return false;
    }
    snprintf(sn, sizeof(sn), "%s.alpha_res", src_pfx);
    if (!SpLoadScalarF32(ckpt, SpNeedTensor(ckpt, sn), &sc[2])) {
        return false;
    }
    snprintf(dn, sizeof(dn), "%s_scale", dst_pfx);
    return SpWriterAppendEntry(w, dn, "f32", sh, 1u, sc, sizeof(sc), false, 0.0f);
}

static float er_dequant_elem(const SpCheckpoint *ckpt, const SpTensorMeta *tw, const SpTensorMeta *ts, uint32_t tot_c,
                             ErDims pos) {
    const uint8_t *wr = ckpt->shards[tw->shard_index].base + tw->data_begin;
    float v = SpLoadElementF32(wr, tw->dtype, (size_t)pos.rows * tot_c + pos.cols);
    if (tw->dtype == SP_DTYPE_F8_E4M3 && ts != NULL) {
        const uint32_t blk = SP_FP8_E4M3_GROUP;
        const uint32_t sc_c = (tot_c + blk - 1u) / blk;
        const uint8_t *sr = ckpt->shards[ts->shard_index].base + ts->data_begin;
        return v * SpLoadElementF32(sr, ts->dtype, (size_t)(pos.rows / blk) * sc_c + (pos.cols / blk));
    }
    return v;
}

static bool er_stage_dsa_kva(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst,
    ErDims dim) {
    char wn[SP_NAME_CAP + 24];
    char sn[SP_NAME_CAP + 24];
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sc_r = (dim.rows + blk - 1u) / blk;
    const uint32_t sc_c = (dim.cols + blk - 1u) / blk;
    uint16_t *buf = (uint16_t *)sp_pack_arena_take(&g_e55_ar, (size_t)dim.rows * dim.cols * sizeof(uint16_t), false);
    uint32_t sh[2] = { dim.rows, dim.cols };
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    er_resolve_scale(ckpt, pfx, sn, sizeof(sn));
    const SpTensorMeta *tw = SpNeedTensor(ckpt, wn);
    const SpTensorMeta *ts = SpFindTensor(ckpt, sn);
    bool ok = buf != NULL && SpTensorTypedRaw(ckpt, tw, (uint64_t)dim.rows * dim.cols, true) != NULL;
    if (ok && tw->dtype == SP_DTYPE_F8_E4M3) {
        ok = SpTensorTypedRaw(ckpt, ts, (uint64_t)sc_r * sc_c, false) != NULL;
    }
    if (!ok) {
        sp_pack_arena_put(&g_e55_ar, buf);
        return false;
    }
    for (uint32_t r = 0u; r < dim.rows; ++r) {
        for (uint32_t c = 0u; c < dim.cols; ++c) {
            ErDims pos = { r, c };
            buf[(size_t)r * dim.cols + c] = SpF32ToBf16(er_dequant_elem(ckpt, tw, ts, dim.cols, pos));
        }
    }
    size_t bytes = (size_t)dim.rows * dim.cols * sizeof(uint16_t);
    ok = SpWriterAppendEntry(w, dst, "bf16", sh, 2u, buf, bytes, false, 0.0f);
    sp_pack_arena_put(&g_e55_ar, buf);
    return ok;
}

static bool er_stage_router(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst, ErDims dim) {
    char n0[SP_NAME_CAP + 24];
    char n1[SP_NAME_CAP + 24];
    const SpTensorMeta *t0 = NULL;
    const SpTensorMeta *t1 = NULL;
    size_t elems = (size_t)dim.rows * dim.cols;
    uint16_t *buf = (uint16_t *)sp_pack_arena_take(&g_e55_ar, 2u * elems * sizeof(uint16_t), false);
    uint32_t sh[2] = { 2u * dim.rows, dim.cols };
    snprintf(n0, sizeof(n0), "%s.weight", pfx);
    snprintf(n1, sizeof(n1), "%s.weight_1", pfx);
    const uint8_t *r0 = SpNeedFloatRaw(ckpt, n0, (uint64_t)elems, &t0);
    const uint8_t *r1 = SpNeedFloatRaw(ckpt, n1, (uint64_t)elems, &t1);
    bool ok = r0 != NULL && r1 != NULL && buf != NULL;
    if (ok) {
        for (size_t i = 0u; i < elems; ++i) {
            buf[i] = SpF32ToBf16(SpLoadElementF32(r0, t0->dtype, i));
            buf[elems + i] = SpF32ToBf16(SpLoadElementF32(r1, t1->dtype, i));
        }
        ok = SpWriterAppendEntry(w, dst, "bf16", sh, 2u, buf, 2u * elems * sizeof(uint16_t), false, 0.0f);
    }
    sp_pack_arena_put(&g_e55_ar, buf);
    return ok;
}

static void er_quant_tile(const uint8_t *wraw, const SpTensorMeta *tw, const ErExpSpec *sp, ErDims blk_rc,
                          const ErFpBuf *out) {
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sc = sp->in_dim / blk;
    float amax = 0.0f;
    for (uint32_t r = blk_rc.rows * blk; r < (blk_rc.rows + 1u) * blk; ++r) {
        for (uint32_t c = blk_rc.cols * blk; c < (blk_rc.cols + 1u) * blk; ++c) {
            float v = fabsf(SpLoadElementF32(wraw, tw->dtype, (size_t)r * sp->in_dim + c));
            amax = v > amax ? v : amax;
        }
    }
    float scv = amax > 1.0e-12f ? amax / 448.0f : 1.0f;
    float inv = 1.0f / scv;
    out->s[(uint64_t)blk_rc.rows * sc + blk_rc.cols] = scv;
    for (uint32_t r = blk_rc.rows * blk; r < (blk_rc.rows + 1u) * blk; ++r) {
        for (uint32_t c = blk_rc.cols * blk; c < (blk_rc.cols + 1u) * blk; ++c) {
            float val = SpLoadElementF32(wraw, tw->dtype, (size_t)r * sp->in_dim + c);
            out->w[(size_t)r * sp->in_dim + c] = SpF32ToFp8E4M3(val * inv);
        }
    }
}

static bool er_fill_exp_fp(const SpCheckpoint *ckpt, const ErExpSpec *sp, uint32_t e, const ErFpBuf *out) {
    char pfx[SP_NAME_CAP];
    char wn[SP_NAME_CAP + 24];
    char sn[SP_NAME_CAP + 24];
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sr = sp->out_dim / blk;
    const uint32_t sc = sp->in_dim / blk;
    const uint64_t one_wb = (uint64_t)sp->out_dim * sp->in_dim;
    const uint64_t one_se = (uint64_t)sr * sc;
    snprintf(pfx, sizeof(pfx), "%s.block_sparse_moe.experts.%u.%s", sp->lpfx, sp->exp0 + e, sp->part);
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    er_resolve_scale(ckpt, pfx, sn, sizeof(sn));
    const SpTensorMeta *tw = SpNeedTensor(ckpt, wn);
    const SpTensorMeta *ts = SpFindTensor(ckpt, sn);
    const uint8_t *wraw = SpTensorTypedRaw(ckpt, tw, one_wb, true);
    if (!wraw) {
        return false;
    }
    if (tw->dtype == SP_DTYPE_F8_E4M3) {
        const uint8_t *sraw = SpTensorTypedRaw(ckpt, ts, one_se, false);
        if (!sraw) {
            return false;
        }
        memcpy(out->w, wraw, (size_t)one_wb);
        for (size_t k = 0u; k < (size_t)one_se; ++k) {
            out->s[k] = SpLoadElementF32(sraw, ts->dtype, k);
        }
        return true;
    }
    for (uint32_t br = 0u; br < sr; ++br) {
        for (uint32_t bc = 0u; bc < sc; ++bc) {
            ErDims blk_rc = { br, bc };
            er_quant_tile(wraw, tw, sp, blk_rc, out);
        }
    }
    return true;
}

static bool er_fill_exp_mx(const SpCheckpoint *ckpt, const ErExpSpec *sp, uint32_t e, uint8_t *wb_e, uint8_t *sb_e) {
    char pfx[SP_NAME_CAP];
    char wn[SP_NAME_CAP + 24];
    char sn[SP_NAME_CAP + 24];
    const uint64_t one_wb = (uint64_t)sp->out_dim * (sp->in_dim / 2u);
    const uint64_t one_sb = (uint64_t)sp->out_dim * (sp->in_dim / SP_MX_GROUP);
    snprintf(pfx, sizeof(pfx), "%s.block_sparse_moe.experts.%u.%s", sp->lpfx, sp->exp0 + e, sp->part);
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    er_resolve_scale(ckpt, pfx, sn, sizeof(sn));
    const SpTensorMeta *tw = SpNeedTensor(ckpt, wn);
    const SpTensorMeta *ts = SpNeedTensor(ckpt, sn);
    const uint8_t *rw = (tw && tw->dtype == SP_DTYPE_U8) ? SpRawBytes(ckpt, tw, one_wb) : NULL;
    const uint8_t *rs = (ts && ts->dtype == SP_DTYPE_U8) ? SpRawBytes(ckpt, ts, one_sb) : NULL;
    if (!rw || !rs) {
        return false;
    }
    memcpy(wb_e, rw, (size_t)one_wb);
    memcpy(sb_e, rs, (size_t)one_sb);
    return true;
}

static bool er_stage_exp_mx(SpRankWriter *w, const SpCheckpoint *ckpt, const ErExpSpec *sp) {
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint64_t one_wb = (uint64_t)sp->out_dim * (sp->in_dim / 2u);
    const uint64_t one_sb = (uint64_t)sp->out_dim * (sp->in_dim / SP_MX_GROUP);
    uint8_t *wb = (uint8_t *)sp_pack_arena_take(
        &g_e55_ar, (size_t)((uint64_t)sp->count * one_wb) * sizeof(uint8_t), false);
    uint8_t *sb = (uint8_t *)sp_pack_arena_take(
        &g_e55_ar, (size_t)((uint64_t)sp->count * one_sb) * sizeof(uint8_t), false);
    uint32_t sh_w[3] = { sp->count, sp->out_dim, sp->in_dim / 2u };
    uint32_t sh_s[3] = { sp->count, sp->out_dim, sp->in_dim / SP_MX_GROUP };
    bool ok = wb != NULL && sb != NULL && (sp->in_dim % SP_MX_GROUP) == 0u;
    snprintf(dsc, sizeof(dsc), "%s.scale", sp->dst);
    for (uint32_t e = 0u; ok && e < sp->count; ++e) {
        ok = er_fill_exp_mx(ckpt, sp, e, wb + (uint64_t)e * one_wb, sb + (uint64_t)e * one_sb);
    }
    ok = ok && SpWriterAppendEntry(w, sp->dst, "mxfp4_e2m1", sh_w, 3u, wb, (size_t)((uint64_t)sp->count * one_wb),
                                   false, 0.0f);
    ok = ok && SpWriterAppendEntry(w, dsc, "e8m0", sh_s, 3u, sb, (size_t)((uint64_t)sp->count * one_sb), false, 0.0f);
    sp_pack_arena_put(&g_e55_ar, sb);
    sp_pack_arena_put(&g_e55_ar, wb);
    return ok;
}

static bool er_stage_exp_fp(SpRankWriter *w, const SpCheckpoint *ckpt, const ErExpSpec *sp) {
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sr = sp->out_dim / blk;
    const uint32_t sc = sp->in_dim / blk;
    const uint64_t one_wb = (uint64_t)sp->out_dim * sp->in_dim;
    const uint64_t one_se = (uint64_t)sr * sc;
    uint8_t *wb = (uint8_t *)sp_pack_arena_take(
        &g_e55_ar, (size_t)((uint64_t)sp->count * one_wb) * sizeof(uint8_t), false);
    float *sb = (float *)sp_pack_arena_take(&g_e55_ar, (size_t)((uint64_t)sp->count * one_se) * sizeof(float), false);
    uint32_t sh_w[3] = { sp->count, sp->out_dim, sp->in_dim };
    uint32_t sh_s[3] = { sp->count, sr, sc };
    bool ok = wb != NULL && sb != NULL && (sp->out_dim % blk) == 0u && (sp->in_dim % blk) == 0u;
    snprintf(dsc, sizeof(dsc), "%s.scale", sp->dst);
    for (uint32_t e = 0u; ok && e < sp->count; ++e) {
        ErFpBuf out = { wb + (uint64_t)e * one_wb, sb + (uint64_t)e * one_se };
        ok = er_fill_exp_fp(ckpt, sp, e, &out);
    }
    ok = ok && SpWriterAppendEntry(w, sp->dst, "fp8_e4m3", sh_w, 3u, wb, (size_t)((uint64_t)sp->count * one_wb),
        false,
                                   0.0f);
    ok = ok && SpWriterAppendEntry(w, dsc, "f32", sh_s, 3u, sb,
        (size_t)((uint64_t)sp->count * one_se * sizeof(float)),
                                   false, 0.0f);
    sp_pack_arena_put(&g_e55_ar, sb);
    sp_pack_arena_put(&g_e55_ar, wb);
    return ok;
}

static bool er_emit_experts(SpRankWriter *w, const SpCheckpoint *ckpt, const ErExpSpec *sp) {
    if (sp->mxfp4) {
        return er_stage_exp_mx(w, ckpt, sp);
    }
    return er_stage_exp_fp(w, ckpt, sp);
}

#define SpE55CopyFp8Slice(ck, wn, sn, tr, tc, r0, nr, c0, nc, wd, sd) \
    er_copy_slice((ck), &(ErNames){ (wn), (sn) }, &(ErSlice){ { (tr), (tc) }, { (r0), (c0) }, { (nr), (nc) }, \
        SP_FP8_E4M3_GROUP }, \
                  &(ErFpBuf){ (wd), (sd) })
#define SpE55EmitFp8(w, ck, pfx, dst, tr, tc, r0, nr, c0, nc) \
    er_emit_fp((w), (ck), (pfx), (dst), &(ErSlice){ { (tr), (tc) }, { (r0), (c0) }, { (nr), (nc) }, \
        SP_FP8_E4M3_GROUP })
#define SpE55EmitFp8GateUp(w, ck, w1, w3, dst, tr, cols, r0, nr) \
    er_stage_gate_up((w), (ck), &(ErNames){ (w1), (w3) }, (dst), &(ErSlice){ { (tr), (cols) }, { (r0), 0u }, \
        { (nr), (cols) }, SP_FP8_E4M3_GROUP })
#define SpE55DequantElem(ck, tw, ts, tc, r, c) er_dequant_elem((ck), (tw), (ts), (tc), (ErDims){ (r), (c) })
