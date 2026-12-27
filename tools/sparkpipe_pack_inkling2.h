#pragma once

typedef struct InklingCfg
{
    uint32_t hidden, layers, vocab, unpadded_vocab, heads, kv_heads, head_dim;
    uint32_t d_rel, rel_extent, sliding_window, sconv_kernel, attn_res_block;
    uint32_t experts, top_k, inter, loop_start, loop_end, loop_passes, gate_rank, default_tp;
    uint64_t local_mask;
    char default_name[32];
} InklingCfg;

typedef struct InklingPackCtx
{
    const SpCheckpoint *ckpt;
    const InklingCfg *cfg;
    SpRankWriter w;
    uint32_t tp, rank;
    uint64_t mxfp8_mask;
    uint8_t *scratch, *stage;
    float *gs_a, *gs_b;
} InklingPackCtx;

typedef struct InklingColSpec
{
    const char *src, *dst;
    uint32_t rows, total_cols, c0, ncols;
} InklingColSpec;

typedef struct InklingSplitSpec
{
    const uint8_t *src_base;
    const char *dst1, *dst3;
    uint32_t local_e, inter;
    uint64_t row_bytes;
    const float *gs;
} InklingSplitSpec;

typedef struct InklingRowSpec
{
    const char *src_suf, *dst_suf;
    uint32_t rows, cols, r0, nr;
} InklingRowSpec;

typedef struct InklingExpRaw
{
    const uint8_t *rw13, *rs13, *rw2, *rs2;
    uint64_t w13_eb, s13_eb, w2_eb, s2_eb;
    uint32_t w_div, s_div, local_e, exp0;
} InklingExpRaw;

static bool inkling_ctx_init(InklingPackCtx *ctx, const SpCheckpoint *ckpt,
    const InklingCfg *c, uint32_t tp)
{
    const uint32_t local_e = c->experts / tp;
    const uint32_t nl = c->loop_passes > 1u ? (c->loop_end - c->loop_start) : 0u;
    const uint64_t b_col = (uint64_t)c->sconv_kernel * c->kv_heads * c->head_dim * sizeof(float);
    const uint64_t b_deint = (uint64_t)local_e * c->inter * c->hidden;
    const uint64_t b_loop = (uint64_t)nl * 4u * c->hidden * sizeof(float);
    uint64_t stage_b = b_col > b_deint ? b_col : b_deint;
    if (b_loop > stage_b) stage_b = b_loop;
    if (stage_b == 0u) stage_b = 64u;
    const size_t gs_one = (size_t)local_e * sizeof(float);
    const size_t gs_span = ((2u * gs_one) + 63u) & ~(size_t)63u;
    memset(ctx, 0, sizeof(*ctx));
    if (stage_b > (uint64_t)(SIZE_MAX - gs_span)) return false;
    ctx->scratch = (uint8_t *)malloc(gs_span + (size_t)stage_b);
    if (!ctx->scratch) return false;
    ctx->ckpt = ckpt;
    ctx->cfg = c;
    ctx->tp = tp;
    ctx->gs_a = (float *)(void *)ctx->scratch;
    ctx->gs_b = (float *)(void *)(ctx->scratch + gs_one);
    ctx->stage = ctx->scratch + gs_span;
    return true;
}

static void inkling_ctx_destroy(InklingPackCtx *ctx)
{
    if (ctx)
    {
        free(ctx->scratch);
        ctx->scratch = 0;
    }
}

static void InklingParseLocalMask(const SparkJsonDocument *doc, int32_t tc, InklingCfg *c)
{
    const int32_t arr = SparkJsonFindObjectMember(doc, tc, "local_layer_ids");
    if (arr >= 0)
    {
        const uint32_t n = SparkJsonGetArrayElementCount(doc, arr);
        for (uint32_t i = 0u; i < n; ++i)
        {
            uint64_t u = 0u;
            if (SparkJsonGetUInt64(doc, SparkJsonGetArrayElement(doc, arr, i), &u) == SPARK_STATUS_OK && u < 64u)
                c->local_mask |= (1ull << (uint32_t)u);
        }
        return;
    }
    if (c->attn_res_block == 0u) return;
    for (uint32_t i = 0u; i < c->layers && i < 64u; ++i)
    {
        if ((i % c->attn_res_block) != c->attn_res_block - 1u) c->local_mask |= (1ull << i);
    }
}

static bool InklingParseLoop(const SparkJsonDocument *doc, int32_t tc, InklingCfg *c)
{
    const int32_t lp = SparkJsonFindObjectMember(doc, tc, "loop_config");
    if (lp < 0)
    {
        snprintf(c->default_name, sizeof(c->default_name), "inkling2_small");
        c->default_tp = 16u;
        return true;
    }
    const SpJsonU32Field lf[4] = {
        { "core_start", &c->loop_start }, { "core_end", &c->loop_end },
        { "num_passes", &c->loop_passes }, { "gate_rank", &c->gate_rank },
    };
    snprintf(c->default_name, sizeof(c->default_name), "inkling2_mini");
    c->default_tp = 1u;
    return SpJsonU32Fields(doc, lp, lf, 4u);
}

static bool InklingCheckCfg(const InklingCfg *c)
{
    if (c->hidden < 32u || (c->hidden % 32u) != 0u || c->layers == 0u || c->layers > 64u) return false;
    if (c->vocab == 0u || c->heads == 0u || c->kv_heads == 0u || c->head_dim == 0u) return false;
    if (c->d_rel == 0u || c->rel_extent == 0u || c->sconv_kernel == 0u) return false;
    if (c->experts == 0u || c->top_k == 0u || c->top_k > c->experts) return false;
    if (c->inter < 32u || (c->inter % 32u) != 0u || c->loop_passes < 1u) return false;
    if (c->loop_passes > 1u &&
        (c->loop_start >= c->loop_end || c->loop_end > c->layers || c->gate_rank == 0u))
        return false;
    return true;
}

static bool InklingParseCfg(const char *source_dir, InklingCfg *c)
{
    SparkJsonDocument doc;
    int32_t root = -1, tc = -1;
    *c = (InklingCfg){ .head_dim = 128u, .d_rel = 16u, .rel_extent = 1024u,
        .sliding_window = 1024u, .sconv_kernel = 4u, .attn_res_block = 6u, .loop_passes = 1u };
    if (!sp_pack_load_cfg_json(source_dir, &doc, &root, &tc)) return false;
    const SpJsonU32Field fields[15] = {
        { "hidden_size", &c->hidden }, { "num_hidden_layers", &c->layers },
        { "vocab_size", &c->vocab }, { "unpadded_vocab_size", &c->unpadded_vocab },
        { "num_attention_heads", &c->heads }, { "num_key_value_heads", &c->kv_heads },
        { "head_dim", &c->head_dim }, { "d_rel", &c->d_rel },
        { "rel_extent", &c->rel_extent }, { "sliding_window_size", &c->sliding_window },
        { "sconv_kernel_size", &c->sconv_kernel }, { "n_layers_per_attn_res_block", &c->attn_res_block },
        { "n_routed_experts", &c->experts }, { "num_experts_per_tok", &c->top_k },
        { "intermediate_size", &c->inter },
    };
    bool ok = SpJsonU32Fields(&doc, tc, fields, 15u);
    InklingParseLocalMask(&doc, tc, c);
    ok = InklingParseLoop(&doc, tc, c) && ok;
    if (c->unpadded_vocab == 0u) c->unpadded_vocab = c->vocab;
    SparkJsonDocumentDestroy(&doc);
    return ok && InklingCheckCfg(c);
}

typedef struct InklingF32Slice
{
    const char *ss, *ds;
    uint32_t total, off, d0, d1;
} InklingF32Slice;

static bool InklingLayerF32Slice(InklingPackCtx *ctx, uint32_t l, const InklingF32Slice *sp)
{
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.%s", l, sp->ss);
    snprintf(dn, sizeof(dn), "layers.%u.%s", l, sp->ds);
    return SpR1EmitF32(&ctx->w, ctx->ckpt, sn, dn, sp->total, sp->off, sp->d0, sp->d1);
}

#define InklingLayerF32(c, l, s, d, n) \
    InklingLayerF32Slice((c), (l), &(const InklingF32Slice){ (s), (d), (n), 0u, (n), 0u })

static bool InklingLayerRow(InklingPackCtx *ctx, uint32_t l, const InklingRowSpec *r)
{
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.%s", l, r->src_suf);
    snprintf(dn, sizeof(dn), "layers.%u.%s", l, r->dst_suf);
    return SpInk2EmitBf16RowSlice(&ctx->w, ctx->ckpt, sn, dn, r->rows, r->cols, r->r0, r->nr);
}

static bool InklingEmitColSlice(InklingPackCtx *ctx, const InklingColSpec *sp)
{
    const SpTensorMeta *tm = 0;
    float *buf = (float *)(void *)ctx->stage;
    uint32_t sh[2] = { sp->rows, sp->ncols };
    if (sp->c0 > sp->total_cols || sp->ncols > sp->total_cols - sp->c0) return false;
    const uint8_t *raw = SpNeedFloatRaw(ctx->ckpt, sp->src, (uint64_t)sp->rows * sp->total_cols, &tm);
    if (!raw) return false;
    for (uint32_t r = 0u; r < sp->rows; ++r)
        for (uint32_t c = 0u; c < sp->ncols; ++c)
            buf[(size_t)r * sp->ncols + c] = SpLoadElementF32(raw, tm->dtype, (size_t)r * sp->total_cols + sp->c0 + c);
    return SpWriterAppendEntry(&ctx->w, sp->dst, "f32", sh, 2u, buf,
        (size_t)sp->rows * sp->ncols * sizeof(float), false, 0.0f);
}

static bool InklingEmitSplitHalf(InklingPackCtx *ctx, const InklingSplitSpec *sp,
    const char *dst, uint32_t odd)
{
    const size_t row_b = (size_t)sp->row_bytes;
    const uint64_t gs_b = sp->gs ? (uint64_t)sp->local_e * sizeof(float) : 0u;
    const uint64_t body_b = (uint64_t)sp->local_e * sp->inter * sp->row_bytes;
    const uint64_t src_e_b = (uint64_t)(2u * sp->inter) * sp->row_bytes;
    uint32_t sh3[3] = { sp->local_e, sp->inter, (uint32_t)sp->row_bytes };
    uint32_t sh1[1] = { (uint32_t)(gs_b + body_b) };
    for (uint32_t e = 0u; e < sp->local_e; ++e)
    {
        const uint8_t *se = sp->src_base + e * src_e_b;
        uint8_t *de = ctx->stage + e * sp->inter * sp->row_bytes;
        for (uint32_t i = 0u; i < sp->inter; ++i)
            memcpy(de + i * row_b, se + (2u * i + odd) * sp->row_bytes, row_b);
    }
    if (sp->gs)
    {
        const void *chunks[2] = { sp->gs, ctx->stage };
        const size_t sizes[2] = { (size_t)gs_b, (size_t)body_b };
        return SpWriterAppendChunks(&ctx->w, dst, "u8", sh1, 1u, chunks, sizes, 2u);
    }
    return SpWriterAppendEntry(&ctx->w, dst, "u8", sh3, 3u, ctx->stage, (size_t)body_b, false, 0.0f);
}

static bool InklingEmitSplitPair(InklingPackCtx *ctx, const InklingSplitSpec *sp)
{
    return InklingEmitSplitHalf(ctx, sp, sp->dst1, 0u) &&
           InklingEmitSplitHalf(ctx, sp, sp->dst3, 1u);
}

static bool InklingLoadScales(const InklingPackCtx *ctx, uint32_t l, const char *stem, float *gs_out)
{
    const uint32_t E = ctx->cfg->experts, local_e = E / ctx->tp, exp0 = ctx->rank * local_e;
    char amax_n[SP_NAME_CAP], den_n[SP_NAME_CAP];
    const SpTensorMeta *ta = 0;
    float den = 0.0f;
    snprintf(amax_n, sizeof(amax_n), "model.llm.layers.%u.mlp.experts.%s_amax", l, stem);
    snprintf(den_n, sizeof(den_n), "model.llm.layers.%u.mlp.experts.%s_outer_scale_denominator", l, stem);
    const uint8_t *ra = SpNeedFloatRaw(ctx->ckpt, amax_n, (uint64_t)E, &ta);
    if (!ra || exp0 > E || local_e > E - exp0) return false;
    if (!SpLoadScalarF32(ctx->ckpt, SpNeedTensor(ctx->ckpt, den_n), &den) || !(den > 0.0f)) return false;
    for (uint32_t i = 0u; i < local_e; ++i)
    {
        gs_out[i] = SpLoadElementF32(ra, ta->dtype, (size_t)(exp0 + i)) / den;
        if (!isfinite(gs_out[i])) return false;
    }
    return true;
}

static const SpTensorMeta *InklingExpTensor(const SpCheckpoint *ckpt, uint32_t l, const char *suf)
{
    char sn[SP_NAME_CAP];
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.%s", l, suf);
    return SpNeedTensor(ckpt, sn);
}

static bool InklingLoadExpRaw(InklingPackCtx *ctx, uint32_t l,
    const SpTensorMeta *tw13, bool is_mxfp, InklingExpRaw *er)
{
    const uint32_t H = ctx->cfg->hidden, I = ctx->cfg->inter, E = ctx->cfg->experts;
    *er = (InklingExpRaw){ .local_e = E / ctx->tp, .w_div = is_mxfp ? 1u : 2u, .s_div = is_mxfp ? 32u : 16u };
    er->exp0 = ctx->rank * er->local_e;
    er->w13_eb = (uint64_t)(2u * I) * (H / er->w_div);
    er->s13_eb = (uint64_t)(2u * I) * (H / er->s_div);
    er->w2_eb = (uint64_t)H * (I / er->w_div);
    er->s2_eb = (uint64_t)H * (I / er->s_div);
    if (is_mxfp) ctx->mxfp8_mask |= (1ull << l);
    const SpTensorMeta *ts13 = InklingExpTensor(ctx->ckpt, l, "w13_weight_scale");
    const SpTensorMeta *tw2 = InklingExpTensor(ctx->ckpt, l, "w2_weight");
    const SpTensorMeta *ts2 = InklingExpTensor(ctx->ckpt, l, "w2_weight_scale");
    const bool s_ok = is_mxfp
        ? (ts13 && ts13->dtype == SP_DTYPE_U8 && ts2 && ts2->dtype == SP_DTYPE_U8)
        : (SpIsByteScaleTensor(ts13) && SpIsByteScaleTensor(ts2));
    if (!s_ok || !tw2 || tw2->dtype != (is_mxfp ? SP_DTYPE_F8_E4M3 : SP_DTYPE_U8)) return false;
    er->rw13 = SpRawBytes(ctx->ckpt, tw13, (uint64_t)E * er->w13_eb);
    er->rs13 = SpRawBytes(ctx->ckpt, ts13, (uint64_t)E * er->s13_eb);
    er->rw2 = SpRawBytes(ctx->ckpt, tw2, (uint64_t)E * er->w2_eb);
    er->rs2 = SpRawBytes(ctx->ckpt, ts2, (uint64_t)E * er->s2_eb);
    if (!er->rw13 || !er->rs13 || !er->rw2 || !er->rs2) return false;
    return is_mxfp || (InklingLoadScales(ctx, l, "w13_weight", ctx->gs_a) &&
                       InklingLoadScales(ctx, l, "w2_weight", ctx->gs_b));
}

static bool InklingEmitExpDown(InklingPackCtx *ctx, uint32_t l,
    const InklingExpRaw *er, bool is_mxfp)
{
    const uint32_t H = ctx->cfg->hidden, I = ctx->cfg->inter;
    uint32_t sh_w2[3] = { er->local_e, H, I / er->w_div }, sh_s2[3] = { er->local_e, H, I / er->s_div };
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d3[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(d1, sizeof(d1), "layers.%u.mlp.w2", l);
    snprintf(d3, sizeof(d3), "layers.%u.mlp.w2_scale", l);
    const size_t w2_b = er->local_e * er->w2_eb, s2_b = er->local_e * er->s2_eb;
    const uint8_t *s2_ptr = er->rs2 + er->exp0 * er->s2_eb;
    if (!SpWriterAppendEntry(&ctx->w, d1, "u8", sh_w2, 3u, er->rw2 + er->exp0 * er->w2_eb, w2_b, false, 0.0f))
        return false;
    if (is_mxfp) return SpWriterAppendEntry(&ctx->w, d3, "u8", sh_s2, 3u, s2_ptr, s2_b, false, 0.0f);
    const size_t gs_b = (size_t)er->local_e * sizeof(float);
    uint32_t sh1[1] = { (uint32_t)(gs_b + s2_b) };
    const void *chunks[2] = { ctx->gs_b, s2_ptr };
    const size_t sizes[2] = { gs_b, s2_b };
    return SpWriterAppendChunks(&ctx->w, d3, "u8", sh1, 1u, chunks, sizes, 2u);
}

static bool InklingEmitExperts(InklingPackCtx *ctx, uint32_t l)
{
    const SpTensorMeta *tw13 = InklingExpTensor(ctx->ckpt, l, "w13_weight");
    if (!tw13) return false;
    if (tw13->dtype != SP_DTYPE_F8_E4M3 && tw13->dtype != SP_DTYPE_U8)
    {
        fprintf(stderr, "sparkpipe_pack pack-inkling2: unsupported expert dtype %s on layer %u\n",
            SpSrcDtypeName(tw13->dtype), l);
        return false;
    }
    const bool is_mxfp = (tw13->dtype == SP_DTYPE_F8_E4M3);
    const uint32_t H = ctx->cfg->hidden, I = ctx->cfg->inter;
    InklingExpRaw er;
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES], d3[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    if (!InklingLoadExpRaw(ctx, l, tw13, is_mxfp, &er)) return false;
    snprintf(d1, sizeof(d1), "layers.%u.mlp.w1", l);
    snprintf(d3, sizeof(d3), "layers.%u.mlp.w3", l);
    const InklingSplitSpec sp_w = { er.rw13 + er.exp0 * er.w13_eb, d1, d3, er.local_e, I, H / er.w_div, 0 };
    if (!InklingEmitSplitPair(ctx, &sp_w)) return false;
    snprintf(d1, sizeof(d1), "layers.%u.mlp.w1_scale", l);
    snprintf(d3, sizeof(d3), "layers.%u.mlp.w3_scale", l);
    const InklingSplitSpec sp_s = {
        er.rs13 + er.exp0 * er.s13_eb, d1, d3, er.local_e, I, H / er.s_div, is_mxfp ? 0 : ctx->gs_a
    };
    return InklingEmitSplitPair(ctx, &sp_s) && InklingEmitExpDown(ctx, l, &er, is_mxfp);
}

static bool InklingEmitLoop(InklingPackCtx *ctx)
{
    const uint32_t nl = ctx->cfg->loop_end - ctx->cfg->loop_start, H = ctx->cfg->hidden;
    const SpTensorMeta *tqm = 0, *tkv = 0;
    const uint8_t *rqm = SpNeedFloatRaw(
        ctx->ckpt, "model.llm.middle_cycle_cross_pass_queries", (uint64_t)2u * nl * H, &tqm);
    const uint8_t *rkv = SpNeedFloatRaw(
        ctx->ckpt, "model.llm.middle_cycle_cross_pass_kv_queries", (uint64_t)2u * nl * H, &tkv);
    float *buf = (float *)(void *)ctx->stage;
    uint32_t sh[3] = { nl, 4u, H };
    if (!rqm || !rkv) return false;
    for (uint32_t i = 0u; i < nl; ++i)
    {
        float *dst = buf + (size_t)i * 4u * H;
        for (uint32_t j = 0u; j < H; ++j)
        {
            const size_t e0 = (size_t)(2u * i) * H + j, e1 = (size_t)(2u * i + 1u) * H + j;
            dst[j] = SpLoadElementF32(rqm, tqm->dtype, e0);
            dst[H + j] = SpLoadElementF32(rkv, tkv->dtype, e0);
            dst[2u * H + j] = SpLoadElementF32(rkv, tkv->dtype, e1);
            dst[3u * H + j] = SpLoadElementF32(rqm, tqm->dtype, e1);
        }
    }
    return SpWriterAppendEntry(&ctx->w, "loop.message_queries", "f32", sh, 3u, buf,
        (size_t)nl * 4u * H * sizeof(float), false, 0.0f);
}

static bool InklingEmitNorms(InklingPackCtx *ctx, uint32_t l, bool is_full)
{
    const uint32_t H = ctx->cfg->hidden;
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    if (l > 0u)
    {
        snprintf(sn, sizeof(sn), "model.llm.attn_res.attn_queries.%u", l - 1u);
        snprintf(dn, sizeof(dn), "layers.%u.attn_res.attn_query", l);
        ok = SpR1EmitF32(&ctx->w, ctx->ckpt, sn, dn,
            (is_full ? 3u : 1u) * H, 0u, is_full ? 3u : H, is_full ? H : 0u);
    }
    snprintf(sn, sizeof(sn), "model.llm.attn_res.mlp_queries.%u", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn_res.mlp_query", l);
    ok = ok && SpR1EmitF32(&ctx->w, ctx->ckpt, sn, dn, H, 0u, H, 0u);
    if (is_full)
    {
        ok = ok && InklingLayerF32(ctx, l, "q_input_norm.weight", "q_input_norm", H) &&
             InklingLayerF32(ctx, l, "k_input_norm.weight", "k_input_norm", H) &&
             InklingLayerF32(ctx, l, "v_input_norm.weight", "v_input_norm", H);
    }
    else ok = ok && InklingLayerF32(ctx, l, "attn_norm.weight", "attn_norm", H);
    return ok && InklingLayerF32(ctx, l, "mlp_norm.weight", "mlp_norm", H);
}

static bool InklingEmitAttnTail(InklingPackCtx *ctx, uint32_t l)
{
    const InklingCfg *c = ctx->cfg;
    const uint32_t hd = c->head_dim, dr = c->d_rel, lh = c->heads / ctx->tp, qh0 = ctx->rank * lh;
    const uint32_t qw = c->heads * hd, rw = c->heads * dr;
    const InklingF32Slice q_cl = { "attn.q_l2_clip.scale", "attn.q_clip_scale", qw, qh0 * hd, lh, hd };
    const InklingF32Slice r_cl = { "attn.rel_l2_clip.scale", "attn.rel_clip_scale", rw, qh0 * dr, lh, dr };
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wo_ud.weight", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.o_proj", l);
    if (!SpR1EmitBf16Cols(&ctx->w, ctx->ckpt, sn, dn, c->hidden, qw, qh0 * hd, lh * hd)) return false;
    if (!InklingLayerF32Slice(ctx, l, &q_cl) || !InklingLayerF32Slice(ctx, l, &r_cl)) return false;
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.rel_logits_proj.proj", l);
    snprintf(dn, sizeof(dn), "layers.%u.attn.rel_proj_t", l);
    return SpEmitTranspose(&ctx->w, ctx->ckpt, sn, dn, dr, c->rel_extent, false);
}

static bool InklingEmitAttn(InklingPackCtx *ctx, uint32_t l)
{
    const InklingCfg *c = ctx->cfg;
    const uint32_t H = c->hidden, hd = c->head_dim, dr = c->d_rel;
    const uint32_t lh = c->heads / ctx->tp, qh0 = ctx->rank * lh;
    const uint32_t lkvh = ctx->tp >= c->kv_heads ? 1u : (c->kv_heads / ctx->tp);
    const uint32_t kvh0 = ctx->tp >= c->kv_heads
        ? (ctx->rank / (ctx->tp / c->kv_heads)) : (ctx->rank * lkvh);
    const uint32_t qw = c->heads * hd, kvw = c->kv_heads * hd, rw = c->heads * dr;
    const InklingRowSpec rows[6] = {
        { "attn.wq_du.weight", "attn.q_proj", qw, H, qh0 * hd, lh * hd },
        { "attn.wk_dv.weight", "attn.k_proj", kvw, H, kvh0 * hd, lkvh * hd },
        { "attn.wv_dv.weight", "attn.v_proj", kvw, H, kvh0 * hd, lkvh * hd },
        { "attn.wr_du.weight", "attn.r_proj", rw, H, qh0 * dr, lh * dr },
        { "attn.gate_attn.weight", "attn.gate_attn", qw, H, qh0 * hd, lh * hd },
        { "attn.attn_sink_proj.weight", "attn.sink_proj", c->heads, H, qh0, lh },
    };
    for (uint32_t i = 0u; i < 6u; ++i)
        if (!InklingLayerRow(ctx, l, &rows[i])) return false;
    return InklingEmitAttnTail(ctx, l);
}

static bool InklingEmitKvSconv(InklingPackCtx *ctx, uint32_t l, bool is_full, const char *kv)
{
    const InklingCfg *c = ctx->cfg;
    const uint32_t hd = c->head_dim, kc = c->sconv_kernel;
    const uint32_t lkvh = ctx->tp >= c->kv_heads ? 1u : (c->kv_heads / ctx->tp);
    const uint32_t kvh0 = ctx->tp >= c->kv_heads ? (ctx->rank / (ctx->tp / c->kv_heads)) : (ctx->rank * lkvh);
    const uint32_t kvw = c->kv_heads * hd, lkvw = lkvh * hd;
    char sn[SP_NAME_CAP], dn[SPARK_NAMED_PACK_MAX_NAME_BYTES], ss[48], ds[48];
    if (!is_full)
    {
        snprintf(ss, sizeof(ss), "attn.%s_sconv.weight", kv);
        snprintf(ds, sizeof(ds), "attn.%s_sconv", kv);
        const InklingF32Slice fs = { ss, ds, kvw * kc, kvh0 * hd * kc, lkvw, kc };
        return InklingLayerF32Slice(ctx, l, &fs);
    }
    snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.%s_sconv.static_w", l, kv);
    snprintf(dn, sizeof(dn), "layers.%u.attn.%s_sconv_static", l, kv);
    const InklingColSpec cs = { sn, dn, kc, kvw, kvh0 * hd, lkvw };
    if (!InklingEmitColSlice(ctx, &cs)) return false;
    snprintf(ss, sizeof(ss), "attn.%s_sconv.weight_proj", kv);
    snprintf(ds, sizeof(ds), "attn.%s_sconv_proj", kv);
    const InklingRowSpec rs = { ss, ds, c->kv_heads * kc, c->hidden, kvh0 * kc, lkvh * kc };
    return InklingLayerRow(ctx, l, &rs);
}

static bool InklingEmitSconv(InklingPackCtx *ctx, uint32_t l, bool is_full)
{
    const uint32_t H = ctx->cfg->hidden, kc = ctx->cfg->sconv_kernel;
    const InklingF32Slice a_sc = { "attn_sconv.weight", "attn_sconv", H * kc, 0u, H, kc };
    const InklingF32Slice m_sc = { "mlp_sconv.weight", "mlp_sconv", H * kc, 0u, H, kc };
    return InklingEmitKvSconv(ctx, l, is_full, "k") &&
           InklingEmitKvSconv(ctx, l, is_full, "v") &&
           InklingLayerF32Slice(ctx, l, &a_sc) &&
           InklingLayerF32Slice(ctx, l, &m_sc);
}

static bool InklingEmitCtrl(InklingPackCtx *ctx, uint32_t l)
{
    const uint32_t H = ctx->cfg->hidden, gr = ctx->cfg->gate_rank;
    static const char *const kSrc[4] = { "attn", "k", "v", "mlp" };
    static const char *const kDst[4] = { "q", "k", "v", "mlp" };
    static const char *const kW[3] = { "down", "forget", "gain" };
    const uint32_t r_dim[3] = { gr, H, H }, c_dim[3] = { 2u * H, gr, gr };
    char ss[64], ds[64];
    for (uint32_t ci = 0u; ci < 4u; ++ci)
    {
        for (uint32_t wi = 0u; wi < 3u; ++wi)
        {
            snprintf(ss, sizeof(ss), "controllers.%s.%s_weight", kSrc[ci], kW[wi]);
            snprintf(ds, sizeof(ds), "ctrl.%s.%s", kDst[ci], kW[wi]);
            const InklingRowSpec rs = { ss, ds, r_dim[wi], c_dim[wi], 0u, r_dim[wi] };
            if (!InklingLayerRow(ctx, l, &rs)) return false;
        }
    }
    return true;
}

static bool InklingEmitLayer(InklingPackCtx *ctx, uint32_t l)
{
    const InklingCfg *c = ctx->cfg;
    const bool is_full = ((c->local_mask >> l) & 1ull) == 0ull;
    const bool is_loop = c->loop_passes > 1u && l >= c->loop_start && l < c->loop_end;
    const InklingRowSpec gate_w = { "mlp.gate.weight", "mlp.gate.weight", c->experts, c->hidden, 0u, c->experts };
    bool ok = InklingEmitNorms(ctx, l, is_full) && InklingEmitAttn(ctx, l) && InklingEmitSconv(ctx, l, is_full);
    if (ok && is_loop) ok = InklingEmitCtrl(ctx, l);
    return ok && InklingLayerRow(ctx, l, &gate_w) &&
           InklingLayerF32(ctx, l, "mlp.gate.bias", "mlp.gate.bias", c->experts) &&
           InklingEmitExperts(ctx, l);
}

static bool InklingFinalizeRank(InklingPackCtx *ctx)
{
    const InklingCfg *c = ctx->cfg;
    const uint32_t tp = ctx->tp, rank = ctx->rank, le = c->experts / tp;
    const uint32_t lkvh = tp >= c->kv_heads ? 1u : (c->kv_heads / tp);
    const uint64_t all_mask = c->layers == 64u ? ~0ull : ((1ull << c->layers) - 1ull);
    const uint32_t lo = (uint32_t)(ctx->mxfp8_mask & 0xffffffffull), hi = (uint32_t)(ctx->mxfp8_mask >> 32u);
    char cfg[1024];
    snprintf(cfg, sizeof(cfg),
        "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,\"unpadded_vocab\":%u,"
        "\"heads\":%u,\"kv_heads\":%u,\"local_heads\":%u,\"local_kv_heads\":%u,\"head_dim\":%u,"
        "\"d_rel\":%u,\"rel_extent\":%u,\"sliding_window\":%u,\"sconv_kernel\":%u,\"attn_res_block\":%u,"
        "\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,\"intermediate\":%u,"
        "\"loop_start\":%u,\"loop_end\":%u,\"loop_passes\":%u,\"gate_rank\":%u,"
        "\"mxfp8_layer_mask\":%u,\"mxfp8_layer_mask_hi\":%u",
        tp, rank, c->hidden, c->layers, c->vocab, c->unpadded_vocab,
        c->heads, c->kv_heads, c->heads / tp, lkvh, c->head_dim,
        c->d_rel, c->rel_extent, c->sliding_window, c->sconv_kernel, c->attn_res_block,
        c->experts, le, rank * le, c->top_k, c->inter,
        c->loop_start, c->loop_end, c->loop_passes, c->gate_rank, lo, hi);
    const char *codec = "nvfp4_mxfp8";
    if (ctx->mxfp8_mask == all_mask) codec = "mxfp8";
    else if (ctx->mxfp8_mask == 0ull) codec = "nvfp4";
    if (!SpWriterFinalizeJson(&ctx->w, cfg, codec)) return false;
    printf("WROTE %s tensors=%zu codec=%s mxfp8_lo=0x%08x mxfp8_hi=0x%08x\n",
        ctx->w.final_path, ctx->w.entry_count, codec, lo, hi);
    return true;
}

static bool InklingPackRank(InklingPackCtx *ctx, const char *out_dir, const char *pack_name, uint32_t rank)
{
    const InklingCfg *c = ctx->cfg;
    const uint32_t lv = c->vocab / ctx->tp, H = c->hidden;
    memset(&ctx->w, 0, sizeof(ctx->w));
    ctx->rank = rank;
    ctx->mxfp8_mask = 0ull;
    ctx->w.rank = rank;
    snprintf(ctx->w.final_path, sizeof(ctx->w.final_path),
        "%s/%s.tp%u.rank%02u.pack", out_dir, pack_name, ctx->tp, rank);
    snprintf(ctx->w.payload_path, sizeof(ctx->w.payload_path), "%s.payload", ctx->w.final_path);
    ctx->w.payload_fp = fopen(ctx->w.payload_path, "wb");
    bool ok = (ctx->w.payload_fp != 0);
    ok = ok && SpInk2EmitBf16RowSlice(&ctx->w, ctx->ckpt,
        "model.llm.embed.weight", "embed", c->vocab, H, rank * lv, lv);
    ok = ok && SpInk2EmitBf16RowSlice(&ctx->w, ctx->ckpt,
        "model.llm.unembed.weight", "head", c->vocab, H, rank * lv, lv);
    ok = ok && SpR1EmitF32(&ctx->w, ctx->ckpt, "model.llm.embed_norm.weight", "embed_norm", H, 0u, H, 0u);
    ok = ok && SpR1EmitF32(&ctx->w, ctx->ckpt, "model.llm.norm.weight", "head_norm", H, 0u, H, 0u);
    ok = ok && SpR1EmitF32(&ctx->w, ctx->ckpt,
        "model.llm.attn_res.output_query", "attn_res.output_query", H, 0u, H, 0u);
    if (ok && c->loop_passes > 1u) ok = InklingEmitLoop(ctx);
    for (uint32_t l = 0u; ok && l < c->layers; ++l) ok = InklingEmitLayer(ctx, l);
    if (ok) ok = InklingFinalizeRank(ctx);
    if (!ok) SpWriterCleanupPayload(&ctx->w);
    sp_writer_destroy(&ctx->w);
    return ok;
}

static bool InklingParseCli(int32_t argc, char **argv, SpPackCliCommon *cli, bool *has_tp)
{
    *cli = (SpPackCliCommon){ 0, 0, 0, 0, 0u, -1 };
    *has_tp = false;
    for (int32_t i = 0; i < argc; i += 2)
    {
        if (strcmp(argv[i], "--tp") == 0) *has_tp = true;
        if (i + 1 >= argc || !sp_pack_apply_flag(argv[i], argv[i + 1], cli))
        {
            fprintf(stderr, "sparkpipe_pack pack-inkling2: unexpected argument %s\n", argv[i]);
            return false;
        }
    }
    if (!cli->source_dir || !cli->out_dir) return false;
    if (cli->pack_name && !SpIsSafeName(cli->pack_name)) return false;
    return !(*has_tp) || (sp_pack_tp_ok(cli->tp) && cli->rank < (int32_t)cli->tp);
}

static bool InklingCheckGeom(const InklingCfg *cfg, const SpPackCliCommon *cli)
{
    if (!sp_pack_tp_ok(cli->tp) || cli->rank >= (int32_t)cli->tp || !SpIsSafeName(cli->pack_name))
        return false;
    if ((cfg->vocab % cli->tp) != 0u || (cfg->experts % cli->tp) != 0u || (cfg->heads % cli->tp) != 0u)
        return false;
    return (cfg->kv_heads % cli->tp) == 0u || (cli->tp % cfg->kv_heads) == 0u;
}

static int32_t SpCmdPackInkling2(int32_t argc, char **argv)
{
    SpPackCliCommon cli;
    bool has_tp = false;
    InklingCfg cfg;
    SpCheckpoint ckpt;
    InklingPackCtx ctx;
    if (!InklingParseCli(argc, argv, &cli, &has_tp))
    {
        fprintf(stderr,
            "usage: sparkpipe_pack pack-inkling2 --source <dir> --out <dir> "
            "[--tp 1|2|4|8|16] [--rank R] [--name <prefix>]\n");
        return 2;
    }
    if (!InklingParseCfg(cli.source_dir, &cfg)) return 1;
    if (!has_tp) cli.tp = cfg.default_tp;
    if (!cli.pack_name) cli.pack_name = cfg.default_name;
    if (!InklingCheckGeom(&cfg, &cli))
    {
        fprintf(stderr, "sparkpipe_pack pack-inkling2: invalid tp=%u rank=%d or name=%s for geometry\n",
            cli.tp, cli.rank, cli.pack_name);
        return 1;
    }
    if (!SpCheckpointLoad(cli.source_dir, &ckpt)) return 1;
    if (!SpMakeDirs(cli.out_dir) || !inkling_ctx_init(&ctx, &ckpt, &cfg, cli.tp))
    {
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    const uint32_t r_beg = cli.rank >= 0 ? (uint32_t)cli.rank : 0u;
    const uint32_t r_end = cli.rank >= 0 ? (uint32_t)cli.rank + 1u : cli.tp;
    bool ok = true;
    for (uint32_t r = r_beg; ok && r < r_end; ++r)
        ok = InklingPackRank(&ctx, cli.out_dir, cli.pack_name, r);
    inkling_ctx_destroy(&ctx);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
