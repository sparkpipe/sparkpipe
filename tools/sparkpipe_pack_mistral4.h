#pragma once

#include "sparkpipe/spark_mistral4_model.h"

typedef struct SpM4Cfg {
    uint32_t hidden;
    uint32_t layers;
    uint32_t vocab;
    uint32_t heads;
    uint32_t head_dim;
    uint32_t dense_inter;
    uint32_t kv_lora;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t v_dim;
    uint32_t experts;
    uint32_t top_k;
    uint32_t moe_inter;
    uint32_t shared_inter;
    uint32_t idx_heads;
    uint32_t idx_dim;
    uint32_t idx_topk;
    uint32_t mtp_layers;
    uint32_t mtp_depth;
    uint32_t mtp_window;
    uint32_t mtp_markov;
    uint32_t mtp_taps;
    float norm_eps;
    float softcap;
    float rope_theta;
} SpM4Cfg;

typedef struct M4Ctx {
    SpRankWriter *w;
    const SpCheckpoint *ckpt;
    const SpM4Cfg *cfg;
    uint32_t rank;
    uint32_t tp;
    bool is_nvfp4;
} M4Ctx;

typedef struct M4Rect {
    uint32_t tot_r;
    uint32_t tot_c;
    uint32_t r0;
    uint32_t nr;
    uint32_t c0;
    uint32_t nc;
} M4Rect;

typedef struct M4PackArgs {
    const char *source_dir;
    const char *out_dir;
    const char *pack_name;
    uint32_t tp;
    int32_t only_rank;
    bool is_nvfp4;
} M4PackArgs;

typedef struct MsExpBuf {
    uint32_t layer;
    uint32_t exp0;
    const char *part;
    uint64_t one_wb;
    uint64_t one_sb;
    uint64_t gs_b;
    uint8_t *wb;
    uint8_t *sb;
} MsExpBuf;

static void *ms_alloc(size_t bytes) {
    return malloc(bytes);
}

static void ms_free(void *ptr) {
    free(ptr);
}

static void ms_cfg_defaults(SpM4Cfg *c) {
    memset(c, 0, sizeof(*c));
    c->hidden = SPARK_MISTRAL4_MODEL_HIDDEN;
    c->layers = SPARK_MISTRAL4_MODEL_LAYERS;
    c->vocab = SPARK_MISTRAL4_MODEL_VOCAB;
    c->heads = SPARK_MISTRAL4_MODEL_HEADS;
    c->head_dim = SPARK_MISTRAL4_MODEL_HEAD_DIM;
    c->dense_inter = SPARK_MISTRAL4_MODEL_DENSE_INTER;
    c->kv_lora = SPARK_MISTRAL4_MODEL_LATENT;
    c->qk_nope = SPARK_MISTRAL4_MODEL_QK_NOPE_ROPE;
    c->qk_rope = SPARK_MISTRAL4_MODEL_QK_ROPE;
    c->v_dim = SPARK_MISTRAL4_MODEL_V_HEAD_DIM;
    c->experts = SPARK_MISTRAL4_MODEL_EXPERTS;
    c->top_k = SPARK_MISTRAL4_MODEL_TOP_K;
    c->moe_inter = SPARK_MISTRAL4_MODEL_MOE_INTER;
    c->shared_inter = SPARK_MISTRAL4_MODEL_SHARED_INTER;
    c->idx_heads = SPARK_MISTRAL4_MODEL_INDEX_HEADS;
    c->idx_dim = SPARK_MISTRAL4_MODEL_INDEX_DIM;
    c->idx_topk = SPARK_MISTRAL4_MODEL_INDEX_TOPK;
    c->mtp_layers = SPARK_MISTRAL4_MODEL_MTP_LAYERS;
    c->mtp_depth = SPARK_MISTRAL4_MODEL_MTP_DEPTH;
    c->mtp_window = SPARK_MISTRAL4_MODEL_MTP_WINDOW;
    c->mtp_markov = SPARK_MISTRAL4_MODEL_MTP_MARKOV_RANK;
    c->mtp_taps = SPARK_MISTRAL4_MODEL_MTP_TAPS;
    c->norm_eps = SPARK_MISTRAL4_MODEL_RMS_EPS;
    c->softcap = SPARK_MISTRAL4_MODEL_LOGIT_SOFTCAP;
    c->rope_theta = (float)SPARK_MISTRAL4_MODEL_ROPE_THETA;
}

static bool ms_cfg_valid(const SpM4Cfg *c) {
    if (c->hidden < SP_FP8_E4M3_GROUP || (c->hidden % SP_FP8_E4M3_GROUP) != 0u || c->layers == 0u || c->vocab == 0u) {
        return false;
    }
    if (c->heads == 0u || c->head_dim == 0u || c->kv_lora == 0u || c->qk_nope == 0u) {
        return false;
    }
    if (c->qk_rope < 2u || (c->qk_rope % 2u) != 0u || c->qk_rope > 128u || c->v_dim == 0u) {
        return false;
    }
    if (c->dense_inter < SP_FP8_E4M3_GROUP || (c->dense_inter % SP_FP8_E4M3_GROUP) != 0u || c->experts == 0u ||
        c->top_k == 0u) {
        return false;
    }
    if (c->top_k > c->experts || c->moe_inter < SP_MX_GROUP || (c->moe_inter % SP_MX_GROUP) != 0u ||
        c->shared_inter < SP_FP8_E4M3_GROUP) {
        return false;
    }
    if ((c->shared_inter % SP_FP8_E4M3_GROUP) != 0u || c->idx_heads == 0u || c->idx_dim == 0u ||
        ((c->idx_heads * c->idx_dim) % SP_FP8_E4M3_GROUP) != 0u) {
        return false;
    }
    return c->mtp_depth >= 1u && c->mtp_markov > 0u && c->norm_eps > 0.0f && c->rope_theta > 1.0f;
}

static bool ms_parse_subconfigs(const SparkJsonDocument *doc, int32_t root, SpM4Cfg *c) {
    bool ok = true;
    const int32_t dsa = SparkJsonFindObjectMember(doc, root, "dsa");
    if (dsa >= 0) {
        ok = SpR1JsonU32(doc, dsa, "n_heads", &c->idx_heads) && ok;
        ok = SpR1JsonU32(doc, dsa, "head_dim", &c->idx_dim) && ok;
        ok = SpR1JsonU32(doc, dsa, "topk", &c->idx_topk) && ok;
    }
    const int32_t moe = SparkJsonFindObjectMember(doc, root, "moe");
    if (moe >= 0) {
        uint32_t nsh = 1u;
        ok = SpR1JsonU32(doc, moe, "num_experts", &c->experts) && ok;
        ok = SpR1JsonU32(doc, moe, "num_experts_per_tok", &c->top_k) && ok;
        ok = SpR1JsonU32(doc, moe, "expert_hidden_dim", &c->moe_inter) && ok;
        ok = SpR1JsonU32(doc, moe, "num_shared_experts", &nsh) && ok;
        if (nsh == 0u || c->moe_inter == 0u || c->moe_inter > UINT32_MAX / nsh) {
            ok = false;
        } else {
            c->shared_inter = c->moe_inter * nsh;
        }
    }
    const int32_t mtp = SparkJsonFindObjectMember(doc, root, "mtp");
    if (mtp >= 0) {
        ok = SpR1JsonU32(doc, mtp, "n_layers", &c->mtp_layers) && ok;
        ok = SpR1JsonU32(doc, mtp, "depth", &c->mtp_depth) && ok;
        const int32_t ds = SparkJsonFindObjectMember(doc, mtp, "dspark");
        if (ds >= 0) {
            ok = SpR1JsonU32(doc, ds, "markov_rank", &c->mtp_markov) && ok;
        }
    }
    return ok;
}

static bool ms_parse_params(const char *source_dir, SpM4Cfg *c) {
    char path[SP_PATH_CAP];
    SparkJsonDocument doc;
    ms_cfg_defaults(c);
    snprintf(path, sizeof(path), "%s/params.json", source_dir);
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
        snprintf(path, sizeof(path), "%s/config.json", source_dir);
        SparkJsonDocumentReset(&doc);
        if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
            return false;
        }
    }
    const int32_t root = SparkJsonGetRootToken(&doc);
    const SpJsonU32Field uf[] = {
        { "dim", &c->hidden },
        { "n_layers", &c->layers },
        { "vocab_size", &c->vocab },
        { "n_heads", &c->heads },
        { "head_dim", &c->head_dim },
        { "hidden_dim", &c->dense_inter },
        { "kv_lora_rank", &c->kv_lora },
        { "qk_nope_head_dim", &c->qk_nope },
        { "qk_rope_head_dim", &c->qk_rope },
        { "v_head_dim", &c->v_dim },
    };
    bool ok = SpJsonU32Fields(&doc, root, uf, sizeof(uf) / sizeof(uf[0]));
    ok = SpR1JsonF32(&doc, root, "norm_eps", &c->norm_eps) && ok;
    ok = SpR1JsonF32(&doc, root, "softmax_tanh_gating", &c->softcap) && ok;
    ok = SpR1JsonF32(&doc, root, "rope_theta", &c->rope_theta) && ok;
    ok = ms_parse_subconfigs(&doc, root, c) && ok;
    SparkJsonDocumentDestroy(&doc);
    return ok && ms_cfg_valid(c);
}

static bool ms_emit_inv_freq(SpRankWriter *w, const SpCheckpoint *ckpt, const SpM4Cfg *c) {
    const uint32_t half = c->qk_rope / 2u;
    const SpTensorMeta *tm = NULL;
    float inv_buf[64];
    uint32_t sh[1] = { half };
    if (!SpComputeYarnInvFreq(c->qk_rope, (double)c->rope_theta, SPARK_MISTRAL4_MODEL_YARN_ORIG,
                              SPARK_MISTRAL4_MODEL_YARN_FACTOR, SPARK_MISTRAL4_MODEL_YARN_BETA,
                              SPARK_MISTRAL4_MODEL_YARN_ALPHA, false, inv_buf)) {
        return false;
    }
    const uint8_t *raw = SpNeedFloatRaw(ckpt, "lerope.alpha", (uint64_t)half, &tm);
    if (raw == NULL) {
        return false;
    }
    for (uint32_t p = 0u; p < half; ++p) {
        const double alpha = (double)SpLoadElementF32(raw, tm->dtype, p);
        inv_buf[p] = (float)((double)inv_buf[p] * exp(alpha));
        if (!isfinite(inv_buf[p])) {
            return false;
        }
    }
    return SpWriterAppendEntry(w, "lerope_inv_freq", "f32", sh, 1u, inv_buf, (size_t)half * sizeof(float), false, 0.0f);
}

static bool ms_rect_aligned(const M4Rect *r) {
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    if ((r->tot_r % blk) != 0u || (r->tot_c % blk) != 0u) {
        return false;
    }
    if (r->r0 > r->tot_r || r->nr > r->tot_r - r->r0) {
        return false;
    }
    if (r->c0 > r->tot_c || r->nc > r->tot_c - r->c0) {
        return false;
    }
    return (r->c0 % blk) == 0u && (r->nc % blk) == 0u;
}

static bool ms_copy_fp_block(const SpCheckpoint *ckpt, const char *src_pfx, const M4Rect *rect, uint8_t *w_dst,
                             float *s_dst) {
    if (!ms_rect_aligned(rect)) {
        return false;
    }
    const uint32_t blk = SP_FP8_E4M3_GROUP;
    const uint32_t sc_tot_c = rect->tot_c / blk;
    const uint32_t sc_nc = rect->nc / blk;
    const uint32_t sc_c0 = rect->c0 / blk;
    char wn[SP_NAME_CAP];
    char sn[SP_NAME_CAP];
    snprintf(wn, sizeof(wn), "%s.weight", src_pfx);
    snprintf(sn, sizeof(sn), "%s.weight_scale", src_pfx);
    const SpTensorMeta *tw = SpNeedTensor(ckpt, wn);
    const SpTensorMeta *ts = SpNeedTensor(ckpt, sn);
    const uint8_t *wr = (tw && tw->dtype == SP_DTYPE_F8_E4M3)
                            ? SpRawBytes(ckpt, tw, (uint64_t)rect->tot_r * rect->tot_c)
                            : NULL;
    const uint8_t *sr = SpTensorTypedRaw(ckpt, ts, (uint64_t)(rect->tot_r / blk) * sc_tot_c, false);
    if (!wr || !sr) {
        return false;
    }
    for (uint32_t r = 0u; r < rect->nr; ++r) {
        const uint32_t gr = rect->r0 + r;
        const uint32_t rb = gr / blk;
        memcpy(w_dst + (size_t)r * rect->nc, wr + (size_t)gr * rect->tot_c + rect->c0, (size_t)rect->nc);
        for (uint32_t cb = 0u; cb < sc_nc; ++cb) {
            s_dst[(size_t)r * sc_nc + cb] = SpLoadElementF32(sr, ts->dtype, (size_t)rb * sc_tot_c + sc_c0 + cb);
        }
    }
    return true;
}

static bool ms_emit_fp_slice(const M4Ctx *ctx, const char *src_pfx, const char *dst, const M4Rect *rect) {
    const uint32_t sc_nc = rect->nc / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)ms_alloc((size_t)rect->nr * rect->nc);
    float *sb = (float *)ms_alloc((size_t)rect->nr * sc_nc * sizeof(float));
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh_w[2] = { rect->nr, rect->nc };
    uint32_t sh_s[2] = { rect->nr, sc_nc };
    bool ok = wb != NULL && sb != NULL;
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && ms_copy_fp_block(ctx->ckpt, src_pfx, rect, wb, sb);
    ok = ok && SpWriterAppendEntry(ctx->w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)rect->nr * rect->nc, false, 0.0f);
    ok = ok && SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 2u, sb, (size_t)rect->nr * sc_nc * sizeof(float), false,
                                   0.0f);
    ms_free(wb);
    ms_free(sb);
    return ok;
}

static bool ms_emit_gate_up(const M4Ctx *ctx, const char *w1_pfx, const char *w3_pfx, const char *dst,
                            const M4Rect *rect) {
    const uint32_t sc_c = rect->nc / SP_FP8_E4M3_GROUP;
    uint8_t *wb = (uint8_t *)ms_alloc((size_t)2u * rect->nr * rect->nc);
    float *sb = (float *)ms_alloc((size_t)2u * rect->nr * sc_c * sizeof(float));
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh_w[2] = { 2u * rect->nr, rect->nc };
    uint32_t sh_s[2] = { 2u * rect->nr, sc_c };
    bool ok = wb != NULL && sb != NULL;
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && ms_copy_fp_block(ctx->ckpt, w1_pfx, rect, wb, sb);
    ok = ok && ms_copy_fp_block(ctx->ckpt, w3_pfx, rect, wb + (size_t)rect->nr * rect->nc,
                                sb + (size_t)rect->nr * sc_c);
    ok = ok &&
         SpWriterAppendEntry(ctx->w, dst, "fp8_e4m3", sh_w, 2u, wb, (size_t)2u * rect->nr * rect->nc, false, 0.0f);
    ok = ok && SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 2u, sb, (size_t)2u * rect->nr * sc_c * sizeof(float),
                                   false, 0.0f);
    ms_free(wb);
    ms_free(sb);
    return ok;
}

static bool ms_load_expert(const M4Ctx *ctx, const MsExpBuf *b, uint32_t e) {
    char sn[SP_NAME_CAP];
    snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight", b->layer, b->exp0 + e, b->part);
    const SpTensorMeta *tw = SpNeedTensor(ctx->ckpt, sn);
    snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight_scale", b->layer, b->exp0 + e, b->part);
    const SpTensorMeta *ts = SpNeedTensor(ctx->ckpt, sn);
    const uint8_t *rw = (tw && tw->dtype == SP_DTYPE_U8) ? SpRawBytes(ctx->ckpt, tw, b->one_wb) : NULL;
    const uint8_t *rs = (ts && ts->dtype == SP_DTYPE_U8) ? SpRawBytes(ctx->ckpt, ts, b->one_sb) : NULL;
    if (!rw || !rs) {
        return false;
    }
    memcpy(b->wb + (uint64_t)e * b->one_wb, rw, (size_t)b->one_wb);
    memcpy(b->sb + b->gs_b + (uint64_t)e * b->one_sb, rs, (size_t)b->one_sb);
    if (!ctx->is_nvfp4) {
        return true;
    }
    float gv = 0.0f;
    snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight_scale_2", b->layer, b->exp0 + e, b->part);
    if (!SpLoadScalarF32(ctx->ckpt, SpNeedTensor(ctx->ckpt, sn), &gv)) {
        return false;
    }
    memcpy(b->sb + (uint64_t)e * sizeof(float), &gv, sizeof(float));
    return true;
}

static bool ms_emit_experts(const M4Ctx *ctx, uint32_t l, const char *part, const char *dst, const M4Rect *dim) {
    const uint32_t local_e = ctx->cfg->experts / ctx->tp;
    const uint32_t out_dim = dim->tot_r;
    const uint32_t in_dim = dim->tot_c;
    const uint32_t sc_grp = ctx->is_nvfp4 ? SP_NVFP4_GROUP : SP_MX_GROUP;
    if ((in_dim % sc_grp) != 0u) {
        return false;
    }
    const uint64_t one_wb = (uint64_t)out_dim * (in_dim / 2u);
    const uint64_t one_sb = (uint64_t)out_dim * (in_dim / sc_grp);
    const uint64_t gs_b = ctx->is_nvfp4 ? (uint64_t)local_e * sizeof(float) : 0u;
    const uint64_t tot_wb = (uint64_t)local_e * one_wb;
    const uint64_t tot_sb = gs_b + (uint64_t)local_e * one_sb;
    uint8_t *wb = (uint8_t *)ms_alloc((size_t)tot_wb);
    uint8_t *sb = (uint8_t *)ms_alloc((size_t)tot_sb);
    MsExpBuf buf = { l, ctx->rank * local_e, part, one_wb, one_sb, gs_b, wb, sb };
    bool ok = wb != NULL && sb != NULL;
    for (uint32_t e = 0u; ok && e < local_e; ++e) {
        ok = ms_load_expert(ctx, &buf, e);
    }
    uint32_t sh_w[3] = { local_e, out_dim, in_dim / 2u };
    uint32_t sh_smx[3] = { local_e, out_dim, in_dim / sc_grp };
    uint32_t sh_snv[1] = { (uint32_t)tot_sb };
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(dsc, sizeof(dsc), "%s.scale", dst);
    ok = ok && SpWriterAppendEntry(ctx->w, dst, ctx->is_nvfp4 ? "nvfp4_e2m1" : "mxfp4_e2m1", sh_w, 3u, wb,
                                   (size_t)tot_wb, false, 0.0f);
    ok = ok && SpWriterAppendEntry(ctx->w, dsc, ctx->is_nvfp4 ? "ue4m3_f32_global" : "e8m0",
                                   ctx->is_nvfp4 ? sh_snv : sh_smx, ctx->is_nvfp4 ? 1u : 3u, sb, (size_t)tot_sb, false,
                                   0.0f);
    ms_free(wb);
    ms_free(sb);
    return ok;
}

static bool ms_emit_indexer(const M4Ctx *ctx, uint32_t l) {
    const SpM4Cfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const M4Rect q_r = { c->idx_heads * c->idx_dim, h, 0u, c->idx_heads * c->idx_dim, 0u, h };
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.q_input_norm.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_q_in_norm", l);
    bool ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, h, 1u, 0u, h, true);
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.q_input_norm.bias", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_q_in_bias", l);
    ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, h, 1u, 0u, h, true);
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.wq_b", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_q", l);
    ok = ok && ms_emit_fp_slice(ctx, s1, d1, &q_r);
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.wk.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_k", l);
    ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->idx_dim, h, 0u, c->idx_dim);
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.k_norm.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_k_norm", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.k_norm.bias", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_k_bias", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.weights_proj.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_weights", l);
    ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->idx_heads, h, 0u, c->idx_heads);
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.ssmax_scaling.s", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_ssmax_s", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->idx_heads, 0u, c->idx_heads, 0u);
    snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.ssmax_scaling.b", l);
    snprintf(d1, sizeof(d1), "layers.%u.index_ssmax_b", l);
    return ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->idx_heads, 0u, c->idx_heads, 0u);
}

static bool ms_emit_ffn(const M4Ctx *ctx, uint32_t l) {
    const SpM4Cfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    char s1[SP_NAME_CAP];
    char s2[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    if (l == 0u) {
        const uint32_t dr = c->dense_inter / ctx->tp;
        const M4Rect gu = { c->dense_inter, h, ctx->rank * dr, dr, 0u, h };
        const M4Rect dn = { h, c->dense_inter, 0u, h, ctx->rank * dr, dr };
        snprintf(s1, sizeof(s1), "layers.%u.feed_forward.w1", l);
        snprintf(s2, sizeof(s2), "layers.%u.feed_forward.w3", l);
        snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
        bool ok = ms_emit_gate_up(ctx, s1, s2, d1, &gu);
        snprintf(s1, sizeof(s1), "layers.%u.feed_forward.w2", l);
        snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
        return ok && ms_emit_fp_slice(ctx, s1, d1, &dn);
    }
    const uint32_t sr = c->shared_inter / ctx->tp;
    const M4Rect sgu = { c->shared_inter, h, ctx->rank * sr, sr, 0u, h };
    const M4Rect sdn = { h, c->shared_inter, 0u, h, ctx->rank * sr, sr };
    const M4Rect d13 = { c->moe_inter, h, 0u, 0u, 0u, 0u };
    const M4Rect d2 = { h, c->moe_inter, 0u, 0u, 0u, 0u };
    snprintf(s1, sizeof(s1), "layers.%u.gate.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.router", l);
    bool ok = SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->experts, h, 0u, c->experts);
    snprintf(s1, sizeof(s1), "layers.%u.shared_experts.w1", l);
    snprintf(s2, sizeof(s2), "layers.%u.shared_experts.w3", l);
    snprintf(d1, sizeof(d1), "layers.%u.shared_gate_up", l);
    ok = ok && ms_emit_gate_up(ctx, s1, s2, d1, &sgu);
    snprintf(s1, sizeof(s1), "layers.%u.shared_experts.w2", l);
    snprintf(d1, sizeof(d1), "layers.%u.shared_down", l);
    ok = ok && ms_emit_fp_slice(ctx, s1, d1, &sdn);
    snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l);
    ok = ok && ms_emit_experts(ctx, l, "w1", d1, &d13);
    snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l);
    ok = ok && ms_emit_experts(ctx, l, "w3", d1, &d13);
    snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l);
    return ok && ms_emit_experts(ctx, l, "w2", d1, &d2);
}

static bool ms_emit_attn_kv(const M4Ctx *ctx, uint32_t l) {
    const SpM4Cfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const uint32_t lh = c->heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    const uint32_t is_nope = SparkMistral4IsNope(l);
    const uint32_t qk_nope = is_nope != 0u ? (c->qk_nope + c->qk_rope) : c->qk_nope;
    const uint32_t kv_in = is_nope != 0u ? c->kv_lora : (c->kv_lora + c->qk_rope);
    const M4Rect o_r = { h, c->heads * c->v_dim, 0u, h, h0 * c->v_dim, lh * c->v_dim };
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    if (SparkMistral4IsKvShared(l) == 0u) {
        snprintf(s1, sizeof(s1), "layers.%u.attention.wkv_a_with_mqa.weight", l);
        snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a", l);
        ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, kv_in, h, 0u, kv_in);
        snprintf(s1, sizeof(s1), "layers.%u.attention.kv_a_norm.weight", l);
        snprintf(d1, sizeof(d1), "layers.%u.attn_kv_norm", l);
        ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->kv_lora, 1u, 0u, c->kv_lora, true);
    }
    snprintf(s1, sizeof(s1), "layers.%u.attention.wkv_b.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.attn_uk", l);
    snprintf(d2, sizeof(d2), "layers.%u.attn_uv", l);
    ok = ok && SpEmitMlaKvB(ctx->w, ctx->ckpt, s1, NULL, d1, d2, c->heads, h0, lh, qk_nope, c->v_dim, c->kv_lora);
    snprintf(s1, sizeof(s1), "layers.%u.attention.wo", l);
    snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
    return ok && ms_emit_fp_slice(ctx, s1, d1, &o_r);
}

static bool ms_emit_layer(const M4Ctx *ctx, uint32_t l) {
    const SpM4Cfg *c = ctx->cfg;
    const uint32_t h = c->hidden;
    const uint32_t lh = c->heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    const uint32_t q_loc = lh * c->head_dim;
    const M4Rect q_r = { c->heads * c->head_dim, h, ctx->rank * q_loc, q_loc, 0u, h };
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s1, sizeof(s1), "layers.%u.attention_norm.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
    bool ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, h, 1u, 0u, h, true);
    snprintf(s1, sizeof(s1), "layers.%u.ffn_norm.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
    ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, h, 1u, 0u, h, true);
    snprintf(s1, sizeof(s1), "layers.%u.attention.wq", l);
    snprintf(d1, sizeof(d1), "layers.%u.attn_q", l);
    ok = ok && ms_emit_fp_slice(ctx, s1, d1, &q_r);
    snprintf(s1, sizeof(s1), "layers.%u.attention.ssmax_scaling.s", l);
    snprintf(d1, sizeof(d1), "layers.%u.attn_ssmax_s", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->heads, h0, lh, 0u);
    snprintf(s1, sizeof(s1), "layers.%u.attention.ssmax_scaling.b", l);
    snprintf(d1, sizeof(d1), "layers.%u.attn_ssmax_b", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->heads, h0, lh, 0u);
    ok = ok && ms_emit_attn_kv(ctx, l);
    if (SparkMistral4HasFullIndexer(l) != 0u) {
        ok = ok && ms_emit_indexer(ctx, l);
    }
    return ok && ms_emit_ffn(ctx, l);
}

static bool ms_pack_rank(const SpCheckpoint *ckpt, const SpM4Cfg *c, const M4PackArgs *args, uint32_t rank) {
    SpRankWriter w;
    char cfg_json[1024];
    const uint32_t tp = args->tp;
    const uint32_t lv = c->vocab / tp;
    const uint32_t le = c->experts / tp;
    const char *codec_str = args->is_nvfp4 ? "nvfp4" : "mxfp4";
    uint32_t uniq_kv = 0u;
    uint32_t idx_l = 0u;
    for (uint32_t l = 0u; l < c->layers; ++l) {
        uniq_kv += SparkMistral4IsKvShared(l) == 0u ? 1u : 0u;
        idx_l += SparkMistral4HasFullIndexer(l) != 0u ? 1u : 0u;
    }
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%02u.pack", args->out_dir, args->pack_name,
             codec_str, tp, rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.%s.tp%u.rank%02u.pack.payload", args->out_dir,
             args->pack_name, codec_str, tp, rank);
    w.payload_fp = fopen(w.payload_path, "wb");
    bool ok = w.payload_fp != NULL;
    ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "tok_embeddings.weight", "embed", c->vocab, c->hidden, rank * lv, lv);
    ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "output.weight", "head", c->vocab, c->hidden, rank * lv, lv);
    ok = ok && SpR1EmitF32(&w, ckpt, "norm.weight", "head_norm", c->hidden, 0u, c->hidden, 0u);
    ok = ok && ms_emit_inv_freq(&w, ckpt, c);
    const M4Ctx ctx = { &w, ckpt, c, rank, tp, args->is_nvfp4 };
    for (uint32_t l = 0u; ok && l < c->layers; ++l) {
        ok = ms_emit_layer(&ctx, l);
    }
    snprintf(cfg_json, sizeof(cfg_json),
             "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,"
             "\"unique_kv_layers\":%u,\"index_layers\":%u,\"vocab_rows\":%u,"
             "\"dense_rows\":%u,\"shared_rows\":%u,\"experts\":%u,"
             "\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,"
             "\"moe_intermediate\":%u,\"expert_codec\":\"%s\"",
             tp, rank, c->hidden, c->layers, uniq_kv, idx_l, lv, c->dense_inter / tp, c->shared_inter / tp, c->experts,
             le, rank * le, c->top_k, c->moe_inter, codec_str);
    if (ok && SpWriterFinalizeJson(&w, cfg_json, codec_str)) {
        printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, codec_str);
    } else {
        ok = false;
        SpWriterCleanupPayload(&w);
    }
    ms_free(w.entries);
    return ok;
}

static bool ms_tp_valid(uint32_t tp) {
    return tp == 1u || tp == 2u || tp == 4u || tp == 8u || tp == 16u;
}

static int32_t ms_parse_flag(const char *flag, const char *val, M4PackArgs *a) {
    if (strcmp(flag, "--source") == 0) {
        a->source_dir = val;
        return 1;
    }
    if (strcmp(flag, "--out") == 0) {
        a->out_dir = val;
        return 1;
    }
    if (strcmp(flag, "--name") == 0) {
        a->pack_name = val;
        return 1;
    }
    if (strcmp(flag, "--tp") == 0) {
        return SpParseArgU32(val, &a->tp) ? 1 : -1;
    }
    if (strcmp(flag, "--rank") == 0) {
        return SpParseRankArg(val, &a->only_rank) ? 1 : -1;
    }
    return 0;
}

static bool ms_parse_cli(int32_t argc, char **argv, M4PackArgs *a) {
    a->source_dir = NULL;
    a->out_dir = NULL;
    a->pack_name = "mistral4_1t";
    a->tp = 16u;
    a->only_rank = -1;
    a->is_nvfp4 = false;
    bool aok = true;
    for (int32_t i = 0; i < argc; i += 2) {
        int32_t rc = (i + 1 < argc) ? ms_parse_flag(argv[i], argv[i + 1], a) : 0;
        if (rc == 0) {
            fprintf(stderr, "sparkpipe_pack pack-mistral4: unexpected argument %s\n", argv[i]);
            return false;
        }
        aok = aok && (rc > 0);
    }
    bool paths_ok = aok && a->source_dir != NULL && a->out_dir != NULL && SpIsSafeName(a->pack_name);
    if (!paths_ok || !ms_tp_valid(a->tp) || a->only_rank >= (int32_t)a->tp) {
        fprintf(stderr, "usage: sparkpipe_pack pack-mistral4 --source <dir> "
                        "--out <dir> [--tp 16] [--rank R] [--name mistral4_1t]\n");
        return false;
    }
    return true;
}

static bool ms_dims_divisible(const SpM4Cfg *cfg, uint32_t tp) {
    if ((cfg->vocab % tp) != 0u || (cfg->experts % tp) != 0u || (cfg->heads % tp) != 0u) {
        return false;
    }
    if ((cfg->dense_inter % tp) != 0u || (cfg->shared_inter % tp) != 0u) {
        return false;
    }
    if ((((cfg->heads * cfg->head_dim) / tp) % SP_FP8_E4M3_GROUP) != 0u ||
        (((cfg->heads * cfg->v_dim) / tp) % SP_FP8_E4M3_GROUP) != 0u) {
        return false;
    }
    return ((cfg->dense_inter / tp) % SP_FP8_E4M3_GROUP) == 0u &&
           ((cfg->shared_inter / tp) % SP_FP8_E4M3_GROUP) == 0u;
}

static int32_t SpCmdPackMistral4(int32_t argc, char **argv) {
    M4PackArgs a;
    if (!ms_parse_cli(argc, argv, &a)) {
        return 2;
    }
    SpM4Cfg cfg;
    if (!ms_parse_params(a.source_dir, &cfg)) {
        return 1;
    }
    if (!ms_dims_divisible(&cfg, a.tp)) {
        fprintf(stderr, "sparkpipe_pack pack-mistral4: invalid tp=%u rank=%d for geometry\n", a.tp, a.only_rank);
        return 1;
    }
    SpCheckpoint ckpt;
    if (!SpCheckpointLoad(a.source_dir, &ckpt)) {
        return 1;
    }
    if (cfg.layers > 1u) {
        a.is_nvfp4 = SpFindTensor(&ckpt, "layers.1.experts.0.w1.weight_scale_2") != NULL;
    }
    if ((a.is_nvfp4 && (cfg.moe_inter % SP_NVFP4_GROUP) != 0u) || !SpMakeDirs(a.out_dir)) {
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    const uint32_t r_beg = a.only_rank >= 0 ? (uint32_t)a.only_rank : 0u;
    const uint32_t r_end = a.only_rank >= 0 ? (uint32_t)a.only_rank + 1u : a.tp;
    bool ok = true;
    for (uint32_t r = r_beg; ok && r < r_end; ++r) {
        ok = ms_pack_rank(&ckpt, &cfg, &a, r);
    }
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static bool ms_emit_ds_attn(SpRankWriter *w, const SpCheckpoint *ckpt, const SpM4Cfg *c, uint32_t l) {
    const uint32_t qw = c->heads * c->head_dim;
    const uint32_t sl = c->kv_lora + c->qk_rope;
    char sn[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention_norm.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.attention_norm.weight", l);
    bool ok = SpR1EmitBf16Rows(w, ckpt, sn, d1, c->hidden, 1u, 0u, c->hidden, true);
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.ffn_norm.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.ffn_norm.weight", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, d1, c->hidden, 1u, 0u, c->hidden, true);
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.wq.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.attention.wq.weight", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, d1, qw, c->hidden, 0u, qw);
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.wkv_a_with_mqa.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.attention.wkv_a.weight", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, d1, sl, c->hidden, 0u, sl);
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.kv_a_norm.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.attention.kv_a_norm.weight", l);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, sn, d1, c->kv_lora, 1u, 0u, c->kv_lora, true);
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.wkv_b.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.attention.uk.weight", l);
    snprintf(d2, sizeof(d2), "layers.%u.attention.uv.weight", l);
    ok = ok && SpEmitMlaKvB(w, ckpt, sn, NULL, d1, d2, c->heads, 0u, c->heads, c->qk_nope, c->v_dim, c->kv_lora);
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.attention.wo.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.attention.wo.weight", l);
    return ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, d1, c->hidden, qw, 0u, c->hidden);
}

static bool ms_emit_ds_ffn(SpRankWriter *w, const SpCheckpoint *ckpt, const SpM4Cfg *c, uint32_t l) {
    char sn[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.feed_forward.w1.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.feed_forward.w1.weight", l);
    bool ok = SpInk2EmitBf16RowSlice(w, ckpt, sn, d1, c->dense_inter, c->hidden, 0u, c->dense_inter);
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.feed_forward.w2.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.feed_forward.w2.weight", l);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, d1, c->hidden, c->dense_inter, 0u, c->hidden);
    snprintf(sn, sizeof(sn), "mtp_dspark.backbone.layers.%u.feed_forward.w3.weight", l);
    snprintf(d1, sizeof(d1), "layers.%u.feed_forward.w3.weight", l);
    return ok && SpInk2EmitBf16RowSlice(w, ckpt, sn, d1, c->dense_inter, c->hidden, 0u, c->dense_inter);
}

static bool ms_emit_ds_body(SpRankWriter *w, const SpCheckpoint *ckpt, const SpM4Cfg *c) {
    bool ok = ms_emit_inv_freq(w, ckpt, c);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "tok_embeddings.weight", "target.embed", c->vocab, c->hidden, 0u,
                                      c->vocab);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "output.weight", "target.head", c->vocab, c->hidden, 0u, c->vocab);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "mtp_dspark.backbone.target_projection.weight",
                                      "backbone.target_projection.weight", c->hidden, c->mtp_taps * c->hidden, 0u,
                                      c->hidden);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, "mtp_dspark.backbone.target_norm.weight", "backbone.target_norm.weight",
                                c->hidden, 1u, 0u, c->hidden, true);
    if (c->mtp_depth > 1u) {
        ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "mtp_dspark.backbone.mask_embedding", "backbone.mask_embedding",
                                          c->mtp_depth - 1u, c->hidden, 0u, c->mtp_depth - 1u);
    }
    ok = ok && SpR1EmitBf16Rows(w, ckpt, "mtp_dspark.backbone.final_norm.weight", "backbone.final_norm.weight",
                                c->hidden, 1u, 0u, c->hidden, true);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "mtp_dspark.autoregressive_head.embedding.weight",
                                      "head.embedding.weight", c->vocab, c->mtp_markov, 0u, c->vocab);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "mtp_dspark.autoregressive_head.joint_proj.weight",
                                      "head.joint_proj.weight", 3u * c->mtp_markov, 2u * c->mtp_markov + c->hidden, 0u,
                                      3u * c->mtp_markov);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, "mtp_dspark.autoregressive_head.joint_proj.bias", "head.joint_proj.bias",
                                3u * c->mtp_markov, 1u, 0u, 3u * c->mtp_markov, true);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "mtp_dspark.autoregressive_head.output.weight", "head.output.weight",
                                      c->vocab, c->mtp_markov, 0u, c->vocab);
    for (uint32_t l = 0u; ok && l < c->mtp_layers; ++l) {
        ok = ms_emit_ds_attn(w, ckpt, c, l) && ms_emit_ds_ffn(w, ckpt, c, l);
    }
    return ok;
}

static bool ms_ds_paths(const char *out_arg, SpRankWriter *w) {
    struct stat st;
    const int32_t nf = (stat(out_arg, &st) == 0 && S_ISDIR(st.st_mode))
                           ? snprintf(w->final_path, sizeof(w->final_path), "%s/mistral4_dspark.bf16.tp1.rank0.sp",
                                      out_arg)
                           : snprintf(w->final_path, sizeof(w->final_path), "%s", out_arg);
    const int32_t np = snprintf(w->payload_path, sizeof(w->payload_path), "%s.payload", w->final_path);
    return nf > 0 && (size_t)nf < sizeof(w->final_path) && np > 0 && (size_t)np < sizeof(w->payload_path);
}

static int32_t SpCmdPackMistral4Dspark(int32_t argc, char **argv) {
    const char *source_dir = NULL;
    const char *out_arg = NULL;
    for (int32_t i = 0; i < argc; i += 2) {
        if (i + 1 < argc && strcmp(argv[i], "--source") == 0) {
            source_dir = argv[i + 1];
        } else if (i + 1 < argc && strcmp(argv[i], "--out") == 0) {
            out_arg = argv[i + 1];
        } else {
            fprintf(stderr, "sparkpipe_pack pack-mistral4-dspark: unexpected argument %s\n", argv[i]);
            return 2;
        }
    }
    if (source_dir == NULL || out_arg == NULL) {
        fprintf(stderr, "usage: sparkpipe_pack pack-mistral4-dspark --source <dir> --out <pack_path>\n");
        return 2;
    }
    SpM4Cfg c;
    SpCheckpoint ckpt;
    SpRankWriter w;
    memset(&ckpt, 0, sizeof(ckpt));
    memset(&w, 0, sizeof(w));
    if (!ms_parse_params(source_dir, &c) || !SpCheckpointLoad(source_dir, &ckpt) || !ms_ds_paths(out_arg, &w)) {
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    w.payload_fp = fopen(w.payload_path, "wb");
    bool ok = w.payload_fp != NULL && ms_emit_ds_body(&w, &ckpt, &c);
    char cfg_json[1024];
    snprintf(cfg_json, sizeof(cfg_json),
             "{\"checkpoint_config\":{\"dim\":%u,\"vocab_size\":%u,\"n_heads\":%u,"
             "\"head_dim\":%u,\"kv_lora_rank\":%u,\"qk_nope_head_dim\":%u,"
             "\"qk_rope_head_dim\":%u,\"v_head_dim\":%u,\"hidden_dim\":%u,"
             "\"n_layers\":%u,\"depth\":%u,\"window\":%u,\"markov_rank\":%u,"
             "\"taps\":%u,\"norm_eps\":%.8g,\"softcap\":%.6g}}",
             c.hidden, c.vocab, c.heads, c.head_dim, c.kv_lora, c.qk_nope, c.qk_rope, c.v_dim, c.dense_inter,
             c.mtp_layers, c.mtp_depth, c.mtp_window, c.mtp_markov, c.mtp_taps, (double)c.norm_eps, (double)c.softcap);
    if (ok && SpWriterFinalizeWithConfig(&w, cfg_json, SP_CODEC_BF16)) {
        printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    } else {
        ok = false;
        SpWriterCleanupPayload(&w);
    }
    ms_free(w.entries);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
