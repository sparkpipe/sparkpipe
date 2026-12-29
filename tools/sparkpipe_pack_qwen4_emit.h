#ifndef SPARKPIPE_PACK_QWEN4_EMIT_H
#define SPARKPIPE_PACK_QWEN4_EMIT_H
#ifdef SP_PACK_HDR_SIZE

static bool QwenEmitGdnFp8(QwenPackCtx *ctx)
{
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, tp = ctx->cli.tp, rank = ctx->cur_rank;
    uint32_t tqk = c->gdn_key_heads * c->gdn_key_dim, tv = c->gdn_value_heads * c->gdn_value_dim;
    uint32_t gqk = tqk / tp, gv = tv / tp, out_r = 2u * gqk + 2u * gv, sc_c = (H + 127u) / 128u;
    sp_pack_arena_reset(&ctx->ar);
    uint8_t *wb = sp_pack_arena_take(&ctx->ar, ((size_t)out_r * H), false);
    float *sb = sp_pack_arena_take(&ctx->ar, ((size_t)out_r * sc_c) * sizeof(float), false);
    if (wb == 0 || sb == 0)
        return false;
    uint32_t in_r = 2u * tqk + tv, ro[4] = { 0u, gqk, 2u * gqk, 2u * gqk + gv };
    uint32_t sr[4] = { rank * gqk, tqk + rank * gqk, 2u * tqk + rank * gv, rank * gv };
    uint32_t nr[4] = { gqk, gqk, gv, gv };
    for (uint32_t i = 0u; i < 4u; ++i) {
        const char *sfx = i < 3u ? "linear_attn.in_proj_qkv" : "linear_attn.in_proj_z";
        uint32_t g[6] = { i < 3u ? in_r : tv, H, sr[i], nr[i], 0u, H };
        if (!QwenFp8Slice(ctx, sfx, g, wb + (size_t)ro[i] * H, sb + (size_t)ro[i] * sc_c))
            return false;
    }
    const void *bufs[2] = { wb, sb };
    char s0[SP_NAME_CAP], d[128];
    return QwenAppendFp8Pair(ctx, "gdn_qkvz", out_r, H, bufs) &&
        SpE55EmitFp8(&ctx->w, &ctx->ckpt, QwenLyrSrc(ctx, s0, "linear_attn.out_proj"),
            QwenLyrDst(ctx, d, "gdn_out"), H, tv, 0u, H, rank * gv, gv);
}

static bool QwenEmitGdnBf16(QwenPackCtx *ctx)
{
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, tp = ctx->cli.tp, rank = ctx->cur_rank;
    uint32_t tqk = c->gdn_key_heads * c->gdn_key_dim, tv = c->gdn_value_heads * c->gdn_value_dim;
    uint32_t gqk = tqk / tp, gv = tv / tp;
    size_t rb = (size_t)H * sizeof(uint16_t);
    char s0[SP_NAME_CAP], d[128];
    const uint8_t *rq = QwenLyrRaw(ctx, "linear_attn.in_proj_qkv.weight", (uint64_t)(2u * tqk + tv) * rb);
    const uint8_t *rz = QwenLyrRaw(ctx, "linear_attn.in_proj_z.weight", (uint64_t)tv * rb);
    if (rq == 0 || rz == 0)
        return false;
    const void *ck[4] = {
        rq + (rank * gqk) * rb, rq + (tqk + rank * gqk) * rb,
        rq + (2u * tqk + rank * gv) * rb, rz + (rank * gv) * rb
    };
    size_t sz[4] = { gqk * rb, gqk * rb, gv * rb, gv * rb };
    uint32_t codec = c->has_moe ? SPARK_WEIGHT_CODEC_BF16 : c->lin_codec;
    return QwenQuantChunks(ctx, "gdn_qkvz", ck, sz, 4u) &&
        QwenEmitColPad(ctx, &(const QwenPadSpec){
            QwenLyrSrc(ctx, s0, "linear_attn.out_proj.weight"),
            QwenLyrDst(ctx, d, "gdn_out"), H, tv, rank * gv, gv, gv, codec });
}

static bool QwenEmitGdnTail(QwenPackCtx *ctx)
{
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t tp = ctx->cli.tp, rank = ctx->cur_rank;
    uint32_t tqk = c->gdn_key_heads * c->gdn_key_dim, tv = c->gdn_value_heads * c->gdn_value_dim;
    uint32_t gh = c->gdn_value_heads / tp, gqk = tqk / tp, gv = tv / tp;
    size_t cb = 4u * sizeof(uint16_t);
    char s0[SP_NAME_CAP], d[128];
    const uint8_t *rc = QwenLyrRaw(ctx, "linear_attn.conv1d.weight", (uint64_t)(2u * tqk + tv) * cb);
    if (rc == 0)
        return false;
    const void *cv_c[3] = { rc + (rank * gqk) * cb, rc + (tqk + rank * gqk) * cb, rc + (2u * tqk + rank * gv) * cb };
    size_t cv_s[3] = { gqk * cb, gqk * cb, gv * cb };
    uint32_t cv_sh[2] = { 2u * gqk + gv, 4u };
    if (!SpWriterAppendChunks(&ctx->w, QwenLyrDst(ctx, d, "gdn_conv"), "bf16", cv_sh, 2u, cv_c, cv_s, 3u))
        return false;
    if (!SpR1EmitBf16Rows(&ctx->w, &ctx->ckpt, QwenLyrSrc(ctx, s0, "linear_attn.norm.weight"),
            QwenLyrDst(ctx, d, "gdn_norm"), c->gdn_value_dim, 1u, 0u, c->gdn_value_dim, true))
        return false;
    return QwenLyrF32(ctx, "linear_attn.A_log", "gdn_a_log", rank * gh, gh << 1u) &&
        QwenLyrF32(ctx, "linear_attn.dt_bias", "gdn_dt_bias", rank * gh, gh << 1u);
}

static bool QwenEmitGdn(QwenPackCtx *ctx)
{
    if (!(ctx->cfg.is_fp8 ? QwenEmitGdnFp8(ctx) : QwenEmitGdnBf16(ctx)))
        return false;
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, gh = c->gdn_value_heads / ctx->cli.tp, rank = ctx->cur_rank;
    size_t rb = (size_t)H * sizeof(uint16_t);
    char d[128];
    const uint8_t *rbp = QwenLyrRaw(ctx, "linear_attn.in_proj_b.weight", (uint64_t)c->gdn_value_heads * rb);
    const uint8_t *rap = QwenLyrRaw(ctx, "linear_attn.in_proj_a.weight", (uint64_t)c->gdn_value_heads * rb);
    if (rbp == 0 || rap == 0)
        return false;
    const void *ba_c[2] = { rbp + (rank * gh) * rb, rap + (rank * gh) * rb };
    size_t ba_s[2] = { gh * rb, gh * rb };
    uint32_t ba_sh[2] = { 2u * gh, H };
    return SpWriterAppendChunks(&ctx->w, QwenLyrDst(ctx, d, "gdn_ba"), "bf16", ba_sh, 2u, ba_c, ba_s, 2u) &&
        QwenEmitGdnTail(ctx);
}

static bool QwenEmitPleMeta(QwenPackCtx *ctx)
{
    static const char *const kNorms[3][2] = {
        { "ple.norm_key.weight", "ple_norm_key" },
        { "ple.norm_query.weight", "ple_norm_query" },
        { "ple.norm_conv.weight", "ple_norm_conv" }
    };
    static const char *const kI64[3][2] = {
        { "ple.ple_embedding.layer_multipliers", "ple_multipliers" },
        { "ple.ple_embedding.ngram_heads_vocab_sizes", "ple_vocab_sizes" },
        { "ple.ple_embedding.ngram_heads_offsets", "ple_offsets" }
    };
    uint32_t H = ctx->cfg.hidden, rw = ctx->cfg.hc_streams * H;
    if (!QwenLyrBf16(ctx, "ple.key_proj.weight", "ple_key", rw, H) ||
        !QwenLyrBf16(ctx, "ple.value_proj.weight", "ple_value", H, H))
        return false;
    for (uint32_t k = 0u; k < 3u; ++k) {
        if (!QwenLyrF32(ctx, kNorms[k][0], kNorms[k][1], 0u, (rw << 1u) | 1u))
            return false;
    }
    if (!QwenLyrBf16(ctx, "ple.conv1d.weight", "ple_conv", rw, ctx->cfg.ple_conv))
        return false;
    if (ctx->cfg.ple_fp8 && !QwenLyrF32(ctx,
            "ple.ple_embedding.ngram_embedding.weight_scale", "ple_table_scale", 0u, 2u))
        return false;
    char s[SP_NAME_CAP], d[128];
    for (uint32_t k = 0u; k < 3u; ++k) {
        const SpTensorMeta *tm = SpQ4Find(&ctx->ckpt, QwenLyrSrc(ctx, s, kI64[k][0]));
        if (tm == 0 || tm->ndim != 1u || tm->shape[0] == 0u || tm->shape[0] > UINT32_MAX)
            return false;
        uint32_t dims[3] = { (uint32_t)tm->shape[0], 0u, 8u };
        if (!QwenEmitRaw(ctx, s, QwenLyrDst(ctx, d, kI64[k][1]), "i64", dims))
            return false;
    }
    return true;
}

static bool QwenEmitPle(QwenPackCtx *ctx)
{
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t tp = ctx->cli.tp, spr = c->ple_shards / tp;
    if ((c->ple_shards % tp) != 0u || spr == 0u || spr > 128u || !QwenEmitPleMeta(ctx))
        return false;
    size_t sb = (size_t)c->ple_shard_rows * c->ple_head_dim * (c->ple_fp8 ? 1u : 2u);
    const void *chunks[128];
    size_t sizes[128];
    char s[SP_NAME_CAP], sfx[96], d[128];
    for (uint32_t k = 0u; k < spr; ++k) {
        snprintf(sfx, sizeof(sfx), "ple.ple_embedding.ngram_embedding.shard_%u.weight", ctx->cur_rank * spr + k);
        chunks[k] = SpQ4TypedRaw(&ctx->ckpt, QwenLyrSrc(ctx, s, sfx),
            c->ple_fp8 ? SP_DTYPE_F8_E4M3 : SP_DTYPE_BF16, sb);
        if (chunks[k] == 0)
            return false;
        sizes[k] = sb;
    }
    uint32_t sh[2] = { spr * c->ple_shard_rows, c->ple_head_dim };
    return SpWriterAppendChunks(&ctx->w, QwenLyrDst(ctx, d, "ple_table"),
        c->ple_fp8 ? "fp8_e4m3" : "bf16", sh, 2u, chunks, sizes, spr);
}

typedef struct QwenExpSpec {
    uint32_t e0, le, rows, cols;
    const char *proj, *tag;
} QwenExpSpec;

static bool QwenFillNvfp4Exp(QwenPackCtx *ctx, const QwenExpSpec *es,
    const void **ptrs, size_t *szs, float *gs)
{
    size_t ow = (size_t)es->rows * (es->cols / 2u), os = (size_t)es->rows * (es->cols / 16u);
    const void **sc = ptrs + es->le;
    size_t *ssz = szs + es->le;
    sc[0] = gs;
    ssz[0] = es->le * sizeof(float);
    char nm[SP_NAME_CAP], sfx[96];
    for (uint32_t i = 0u; i < es->le; ++i) {
        snprintf(sfx, sizeof(sfx), "mlp.experts.%u.%s.weight", es->e0 + i, es->proj);
        const uint8_t *rw = SpQ4TypedRaw(&ctx->ckpt, QwenLyrSrc(ctx, nm, sfx), SP_DTYPE_U8, ow);
        snprintf(sfx, sizeof(sfx), "mlp.experts.%u.%s.weight_scale", es->e0 + i, es->proj);
        const SpTensorMeta *ts = SpQ4Find(&ctx->ckpt, QwenLyrSrc(ctx, nm, sfx));
        const uint8_t *rs = (SpIsByteScaleTensor(ts) && SpR1Elems(ts) == os) ? SpRawBytes(&ctx->ckpt, ts, os) : 0;
        snprintf(sfx, sizeof(sfx), "mlp.experts.%u.%s.weight_scale_2", es->e0 + i, es->proj);
        if (rw == 0 || rs == 0 || !SpLoadScalarF32(&ctx->ckpt, SpQ4Find(&ctx->ckpt, QwenLyrSrc(ctx, nm, sfx)), &gs[i]))
            return false;
        ptrs[i] = rw;
        szs[i] = ow;
        sc[i + 1u] = rs;
        ssz[i + 1u] = os;
    }
    return true;
}

static bool QwenEmitNvfp4Exp(QwenPackCtx *ctx, const QwenExpSpec *es)
{
    if ((es->cols % 16u) != 0u)
        return false;
    sp_pack_arena_reset(&ctx->ar);
    uint32_t le = es->le;
    const void **ptrs = sp_pack_arena_take(&ctx->ar, (2ULL * le + 1u) * sizeof(void *), false);
    size_t *szs = sp_pack_arena_take(&ctx->ar, (2ULL * le + 1u) * sizeof(size_t), false);
    float *gs = sp_pack_arena_take(&ctx->ar, (le) * sizeof(float), false);
    if (ptrs == 0 || szs == 0 || gs == 0 || !QwenFillNvfp4Exp(ctx, es, ptrs, szs, gs))
        return false;
    char dw[128], ds[160];
    QwenLyrDst(ctx, dw, es->tag);
    snprintf(ds, sizeof(ds), "%s.scale", dw);
    uint32_t wsh[2] = { le * es->rows, es->cols }, ssh[3] = { le, es->rows, es->cols / 16u };
    return SpWriterAppendChunks(&ctx->w, dw, "nvfp4_e2m1", wsh, 2u, ptrs, szs, le) &&
        SpWriterAppendChunks(&ctx->w, ds, "ue4m3_f32_global", ssh, 3u, ptrs + le, szs + le, le + 1ULL);
}

static bool QwenEmitFp8Exp(QwenPackCtx *ctx, const QwenExpSpec *es)
{
    uint32_t sc_c = (es->cols + 127u) / 128u;
    sp_pack_arena_reset(&ctx->ar);
    uint8_t *wb = sp_pack_arena_take(&ctx->ar, ((size_t)es->le * es->rows * es->cols), false);
    float *sb = sp_pack_arena_take(&ctx->ar, ((size_t)es->le * es->rows * sc_c) * sizeof(float), false);
    if (wb == 0 || sb == 0)
        return false;
    char sfx[96];
    uint32_t g[6] = { es->rows, es->cols, 0u, es->rows, 0u, es->cols };
    for (uint32_t i = 0u; i < es->le; ++i) {
        snprintf(sfx, sizeof(sfx), "mlp.experts.%u.%s", es->e0 + i, es->proj);
        if (!QwenFp8Slice(ctx, sfx, g, wb + (size_t)i * es->rows * es->cols, sb + (size_t)i * es->rows * sc_c))
            return false;
    }
    const void *bufs[2] = { wb, sb };
    return QwenAppendFp8Pair(ctx, es->tag, es->le * es->rows, es->cols, bufs);
}

static bool QwenLoadBf16Exp(QwenPackCtx *ctx, uint32_t e0, uint32_t le, const void **ptrs[3])
{
    size_t hb = (size_t)ctx->cfg.moe_inter * ctx->cfg.hidden * sizeof(uint16_t);
    char sfx[96];
    if (ctx->cfg.fused_experts) {
        const uint8_t *rgu = QwenLyrRaw(ctx, "mlp.experts.gate_up_proj", (uint64_t)ctx->cfg.experts * 2u * hb);
        const uint8_t *rdn = QwenLyrRaw(ctx, "mlp.experts.down_proj", (uint64_t)ctx->cfg.experts * hb);
        if (rgu == 0 || rdn == 0)
            return false;
        for (uint32_t i = 0u; i < le; ++i) {
            ptrs[0][i] = rgu + (size_t)(e0 + i) * (2u * hb);
            ptrs[1][i] = rgu + (size_t)(e0 + i) * (2u * hb) + hb;
            ptrs[2][i] = rdn + (size_t)(e0 + i) * hb;
        }
        return true;
    }
    const char *pn[3] = { "gate_proj", "up_proj", "down_proj" };
    for (uint32_t i = 0u; i < le; ++i) {
        for (uint32_t p = 0u; p < 3u; ++p) {
            snprintf(sfx, sizeof(sfx), "mlp.experts.%u.%s.weight", e0 + i, pn[p]);
            ptrs[p][i] = QwenLyrRaw(ctx, sfx, hb);
            if (ptrs[p][i] == 0)
                return false;
        }
    }
    return true;
}

static bool QwenEmitBf16Exp(QwenPackCtx *ctx, uint32_t e0, uint32_t le)
{
    sp_pack_arena_reset(&ctx->ar);
    const void **all = sp_pack_arena_take(&ctx->ar, (3ULL * le) * sizeof(void *), false);
    size_t *sz = sp_pack_arena_take(&ctx->ar, (le) * sizeof(size_t), false);
    if (all == 0 || sz == 0)
        return false;
    const void **ptrs[3] = { all, all + le, all + 2u * le };
    if (!QwenLoadBf16Exp(ctx, e0, le, ptrs))
        return false;
    uint32_t H = ctx->cfg.hidden, I = ctx->cfg.moe_inter;
    for (uint32_t i = 0u; i < le; ++i)
        sz[i] = (size_t)I * H * sizeof(uint16_t);
    const char *tags[3] = { "moe_w1", "moe_w3", "moe_w2" };
    char dst[128];
    for (uint32_t p = 0u; p < 3u; ++p) {
        uint32_t sh[2] = { le * (p < 2u ? I : H), p < 2u ? H : I };
        if (!SpWriterAppendChunks(&ctx->w, QwenLyrDst(ctx, dst, tags[p]), "bf16", sh, 2u, ptrs[p], sz, le))
            return false;
    }
    return true;
}

static bool QwenSharedGateUp(QwenPackCtx *ctx, uint32_t sr)
{
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, real = c->shared_inter / ctx->cli.tp;
    size_t rb = (size_t)H * sizeof(uint16_t);
    char d[128];
    const uint8_t *srcs[2] = {
        QwenLyrRaw(ctx, "mlp.shared_expert.gate_proj.weight", (uint64_t)c->shared_inter * rb),
        QwenLyrRaw(ctx, "mlp.shared_expert.up_proj.weight", (uint64_t)c->shared_inter * rb)
    };
    if (srcs[0] == 0 || srcs[1] == 0)
        return false;
    sp_pack_arena_reset(&ctx->ar);
    uint8_t *zpad = sr > real ? sp_pack_arena_take(&ctx->ar, (sr - real) * (rb), true) : 0;
    if (sr > real && zpad == 0)
        return false;
    const void *ck[4];
    size_t sz[4], nc = 0u;
    for (uint32_t p = 0u; p < 2u; ++p) {
        ck[nc] = srcs[p] + (ctx->cur_rank * real) * rb;
        sz[nc++] = real * rb;
        if (zpad != 0) {
            ck[nc] = zpad;
            sz[nc++] = (sr - real) * rb;
        }
    }
    uint32_t sh[2] = { 2u * sr, H };
    return SpWriterAppendChunks(&ctx->w, QwenLyrDst(ctx, d, "moe_shared_gate_up"), "bf16", sh, 2u, ck, sz, nc);
}

static bool QwenEmitMoe(QwenPackCtx *ctx, uint32_t sr)
{
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, le = c->experts / ctx->cli.tp, e0 = ctx->cur_rank * le;
    uint32_t real = c->shared_inter / ctx->cli.tp;
    if (!QwenLyrBf16(ctx, "mlp.gate.weight", "moe_router", c->experts, H) ||
        !QwenLyrBf16(ctx, "mlp.shared_expert_gate.weight", "moe_shared_gate", 1u, H) ||
        !QwenSharedGateUp(ctx, sr))
        return false;
    char s0[SP_NAME_CAP], d[128];
    if (!QwenEmitColPad(ctx, &(const QwenPadSpec){
            QwenLyrSrc(ctx, s0, "mlp.shared_expert.down_proj.weight"),
            QwenLyrDst(ctx, d, "moe_shared_down"),
            H, c->shared_inter, ctx->cur_rank * real, real, sr, SPARK_WEIGHT_CODEC_BF16 }))
        return false;
    QwenExpSpec specs[3] = {
        { e0, le, c->moe_inter, H, "gate_proj", "moe_w1" },
        { e0, le, c->moe_inter, H, "up_proj", "moe_w3" },
        { e0, le, H, c->moe_inter, "down_proj", "moe_w2" }
    };
    if (!c->nvfp4_experts && !c->fp8_experts)
        return QwenEmitBf16Exp(ctx, e0, le);
    for (uint32_t i = 0u; i < 3u; ++i) {
        bool ok = c->nvfp4_experts ? QwenEmitNvfp4Exp(ctx, &specs[i]) : QwenEmitFp8Exp(ctx, &specs[i]);
        if (!ok)
            return false;
    }
    return true;
}

static bool QwenEmitDenseFp8(QwenPackCtx *ctx, uint32_t r0, uint32_t real, uint32_t pad)
{
    uint32_t H = ctx->cfg.hidden, tot = ctx->cfg.dense_inter;
    uint32_t sc_h = (H + 127u) / 128u, sc_p = (pad + 127u) / 128u, sc_r = (real + 127u) / 128u;
    sp_pack_arena_reset(&ctx->ar);
    uint8_t *wgu = sp_pack_arena_take(&ctx->ar, ((size_t)2u * pad * H), true);
    uint8_t *wdn = sp_pack_arena_take(&ctx->ar, ((size_t)H * (pad + real)), true);
    float *sgu = sp_pack_arena_take(&ctx->ar, ((size_t)2u * pad * sc_h) * sizeof(float), true);
    float *sdn = sp_pack_arena_take(&ctx->ar, ((size_t)H * (sc_p + sc_r)) * sizeof(float), true);
    if (wgu == 0 || wdn == 0 || sgu == 0 || sdn == 0)
        return false;
    uint8_t *wdt = wdn + (size_t)H * pad;
    float *sdt = sdn + (size_t)H * sc_p;
    uint32_t g_gu[6] = { tot, H, r0, real, 0u, H }, g_dn[6] = { H, tot, 0u, H, r0, real };
    if (!QwenFp8Slice(ctx, "mlp.gate_proj", g_gu, wgu, sgu) ||
        !QwenFp8Slice(ctx, "mlp.up_proj", g_gu, wgu + (size_t)pad * H, sgu + (size_t)pad * sc_h) ||
        !QwenFp8Slice(ctx, "mlp.down_proj", g_dn, wdt, sdt))
        return false;
    for (uint32_t r = 0u; r < H; ++r) {
        memcpy(wdn + (size_t)r * pad, wdt + (size_t)r * real, real);
        memcpy(sdn + (size_t)r * sc_p, sdt + (size_t)r * sc_r, sc_r * sizeof(float));
    }
    const void *gu_b[2] = { wgu, sgu }, * const dn_b[2] = { wdn, sdn };
    return QwenAppendFp8Pair(ctx, "ffn_gate_up", 2u * pad, H, gu_b) &&
        QwenAppendFp8Pair(ctx, "ffn_down", H, pad, dn_b);
}

static bool QwenEmitDense(QwenPackCtx *ctx, uint32_t r0, uint32_t real, uint32_t pad)
{
    if (ctx->cfg.is_fp8)
        return QwenEmitDenseFp8(ctx, r0, real, pad);
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, tot = c->dense_inter;
    sp_pack_arena_reset(&ctx->ar);
    uint16_t *bgu = sp_pack_arena_take(&ctx->ar, ((size_t)2u * pad * H) * sizeof(uint16_t), true);
    char s[SP_NAME_CAP], d[128];
    if (bgu == 0 ||
        !SpR1CopyBf16Rows(&ctx->ckpt, QwenLyrSrc(ctx, s, "mlp.gate_proj.weight"), tot, H, r0, real, bgu) ||
        !SpR1CopyBf16Rows(&ctx->ckpt, QwenLyrSrc(ctx, s, "mlp.up_proj.weight"),
            tot, H, r0, real, bgu + (size_t)pad * H) ||
        !SpEmitQuantBf16(&ctx->w, QwenLyrDst(ctx, d, "ffn_gate_up"), bgu, 1u, 2u * pad, H, c->lin_codec, false))
        return false;
    return QwenEmitColPad(ctx, &(const QwenPadSpec){
        QwenLyrSrc(ctx, s, "mlp.down_proj.weight"), QwenLyrDst(ctx, d, "ffn_down"),
        H, tot, r0, real, pad, c->lin_codec });
}

static bool QwenEmitHcPair(QwenPackCtx *ctx, const char *shc, const char *dhc)
{
    uint32_t rw = ctx->cfg.hc_streams * ctx->cfg.hidden, lr = ctx->cfg.hc_lowrank;
    const char *s_sfx[3] = {
        "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight"
    };
    const char *d_sfx[3] = { "down", "up", "inject" };
    uint32_t dims[3][2] = { { lr, rw }, { rw, lr }, { ctx->cfg.hc_streams, rw } };
    char ss[128], ds[64];
    snprintf(ss, sizeof(ss), "%s.hc_norm.weight", shc);
    snprintf(ds, sizeof(ds), "%snorm", dhc);
    if (!QwenLyrF32(ctx, ss, ds, 0u, (rw << 1u) | 1u))
        return false;
    for (uint32_t i = 0u; i < 3u; ++i) {
        snprintf(ss, sizeof(ss), "%s.%s", shc, s_sfx[i]);
        snprintf(ds, sizeof(ds), "%s%s", dhc, d_sfx[i]);
        if (!QwenLyrBf16(ctx, ss, ds, dims[i][0], dims[i][1]))
            return false;
    }
    return true;
}

static bool QwenEmitLayerNorms(QwenPackCtx *ctx)
{
    uint32_t h_f = (ctx->cfg.hidden << 1u) | 1u;
    if (!ctx->cfg.has_hc) {
        return QwenLyrF32(ctx, "input_layernorm.weight", "input_norm", 0u, h_f) &&
            QwenLyrF32(ctx, "post_attention_layernorm.weight", "post_norm", 0u, h_f);
    }
    return QwenEmitHcPair(ctx, "attn_hyper_connection", "attn_hc_") &&
        QwenEmitHcPair(ctx, "mlp_hyper_connection", "mlp_hc_");
}

static bool QwenEmitFullAttn(QwenPackCtx *ctx)
{
    if (!QwenEmitAttnQkv(ctx))
        return false;
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, qw = c->heads * c->head_dim, ql = qw / ctx->cli.tp;
    char s[SP_NAME_CAP], d[128];
    QwenLyrDst(ctx, d, "attn_out");
    bool ok = c->is_fp8
        ? SpE55EmitFp8(&ctx->w, &ctx->ckpt, QwenLyrSrc(ctx, s, "self_attn.o_proj"),
            d, H, qw, 0u, H, ctx->cur_rank * ql, ql)
        : QwenEmitColPad(ctx, &(const QwenPadSpec){ QwenLyrSrc(ctx, s, "self_attn.o_proj.weight"), d,
            H, qw, ctx->cur_rank * ql, ql, ql, c->has_moe ? SPARK_WEIGHT_CODEC_BF16 : c->lin_codec });
    uint32_t hd_f = (c->head_dim << 1u) | 1u, id_f = (c->index_dim << 1u) | 1u;
    if (!ok || !QwenLyrF32(ctx, "self_attn.q_norm.weight", "attn_q_norm", 0u, hd_f) ||
        !QwenLyrF32(ctx, "self_attn.k_norm.weight", "attn_k_norm", 0u, hd_f))
        return false;
    if (!c->has_indexer)
        return true;
    return QwenLyrBf16(ctx, "self_attn.indexer.index_qk_proj.weight", "attn_index_qk",
            (c->index_heads + 1u) * c->index_dim, H) &&
        QwenLyrF32(ctx, "self_attn.indexer.q_layernorm.weight", "attn_index_q_norm", 0u, id_f) &&
        QwenLyrF32(ctx, "self_attn.indexer.k_layernorm.weight", "attn_index_k_norm", 0u, id_f);
}

static bool QwenEmitGlobals(QwenPackCtx *ctx)
{
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t H = c->hidden, rw = c->hc_streams * H, vr = c->vocab / ctx->cli.tp;
    char s[SP_NAME_CAP];
    snprintf(s, sizeof(s), "%sembed_tokens.weight", c->pfx);
    const char *hn = SpFindTensor(&ctx->ckpt, "lm_head.weight") != 0 ? "lm_head.weight" : s;
    if (!SpInk2EmitBf16RowSlice(&ctx->w, &ctx->ckpt, s, "embed", c->vocab, H, ctx->cur_rank * vr, vr) ||
        !SpInk2EmitBf16RowSlice(&ctx->w, &ctx->ckpt, hn, "head", c->vocab, H, ctx->cur_rank * vr, vr))
        return false;
    if (!c->has_hc) {
        snprintf(s, sizeof(s), "%snorm.weight", c->pfx);
        return QwenCtxF32(ctx, s, "head_norm", 0u, (H << 1u) | 1u);
    }
    snprintf(s, sizeof(s), "%shyper_connection_mixer.hc_norm.weight", c->pfx);
    bool ok = QwenCtxF32(ctx, s, "final_hc_norm", 0u, (rw << 1u) | 1u);
    uint32_t d_dn[3] = { c->hc_lowrank, rw, 2u }, d_up[3] = { rw, c->hc_lowrank, 2u };
    snprintf(s, sizeof(s), "%shyper_connection_mixer.input_mix_weight_down.weight", c->pfx);
    ok = ok && QwenEmitRaw(ctx, s, "final_hc_down", "bf16", d_dn);
    snprintf(s, sizeof(s), "%shyper_connection_mixer.input_mix_weight_up.weight", c->pfx);
    return ok && QwenEmitRaw(ctx, s, "final_hc_up", "bf16", d_up);
}

static const char *QwenCodecTag(SpQwen4Cfg *c)
{
    bool nv = c->has_moe ? c->nvfp4_experts : (c->lin_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1);
    bool f8 = c->has_moe ? c->fp8_experts : (c->lin_codec == SPARK_WEIGHT_CODEC_FP8_E4M3);
    if (nv)
        return "nvfp4_e2m1";
    return f8 ? "fp8_e4m3" : "bf16";
}

static void QwenDenseSlice(SpQwen4Cfg *c, uint32_t tp, uint32_t rank, uint32_t ffn[3])
{
    uint32_t b = c->has_moe ? 0u : c->dense_inter / 128u, rm = b % tp, qb = b / tp;
    ffn[0] = (rank * qb + (rank < rm ? rank : rm)) * 128u;
    ffn[1] = (qb + (rank < rm ? 1u : 0u)) * 128u;
    ffn[2] = c->has_moe ? 0u : ((b + tp - 1u) / tp) * 128u;
}

static void QwenFormatCfgJson(const QwenPackCtx *ctx, uint32_t sr, uint32_t ffn_pad, char *cfg)
{
    const SpQwen4Cfg *c = &ctx->cfg;
    uint32_t tp = ctx->cli.tp, rank = ctx->cur_rank, vr = c->vocab / tp;
    size_t n = (size_t)snprintf(cfg, 1024u,
        "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
        "\"vocab_first\":%u,\"vocab_rows\":%u,\"full_period\":%u,\"full_phase\":%u",
        tp, rank, c->hidden, c->layers, c->vocab, rank * vr, vr, c->full_period, c->full_phase);
    if (!c->has_moe) {
        snprintf(cfg + n, 1024u - n, ",\"ffn_rows\":%u", ffn_pad);
        return;
    }
    uint32_t le = c->experts / tp, pr = c->has_ple ? ((c->ple_shards / tp) * c->ple_shard_rows) : 0u;
    snprintf(cfg + n, 1024u - n,
        ",\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,"
        "\"moe_inter\":%u,\"shared_rows\":%u,\"hc_streams\":%u,\"hc_lowrank\":%u,"
        "\"index_heads\":%u,\"index_dim\":%u,\"index_budget\":%u,\"index_ratio\":%u,"
        "\"ple_layer\":%u,\"ple_eos\":%u,\"ple_table_first\":%u,\"ple_table_rows\":%u,"
        "\"ple_shard_rows\":%u,\"attn_rank_heads\":0",
        c->experts, le, rank * le, c->top_k, c->moe_inter, sr, c->hc_streams, c->hc_lowrank,
        c->index_heads, c->index_dim, c->index_budget, c->index_ratio, c->ple_layer,
        c->ple_eos, rank * pr, pr, c->ple_shard_rows);
}

static bool QwenPackLayer(QwenPackCtx *ctx, uint32_t sr, const uint32_t ffn[3])
{
    SpQwen4Cfg *c = &ctx->cfg;
    if (!QwenEmitLayerNorms(ctx))
        return false;
    if (c->has_ple && ctx->cur_layer == c->ple_layer && !QwenEmitPle(ctx))
        return false;
    bool full = (ctx->cur_layer % c->full_period) == c->full_phase;
    if (!(full ? QwenEmitFullAttn(ctx) : QwenEmitGdn(ctx)))
        return false;
    return c->has_moe ? QwenEmitMoe(ctx, sr) : QwenEmitDense(ctx, ffn[0], ffn[1], ffn[2]);
}

static bool QwenPackRank(QwenPackCtx *ctx, uint32_t rank)
{
    SpQwen4Cfg *c = &ctx->cfg;
    uint32_t tp = ctx->cli.tp, ffn[3], sr = c->has_moe ? (((c->shared_inter / tp + 31u) / 32u) * 32u) : 0u;
    QwenDenseSlice(c, tp, rank, ffn);
    memset(&ctx->w, 0, sizeof(ctx->w));
    ctx->w.rank = rank;
    ctx->cur_rank = rank;
    snprintf(ctx->w.final_path, sizeof(ctx->w.final_path), "%s/%s.tp%u.rank%02u.pack",
        ctx->cli.out_dir, ctx->cli.pack_name, tp, rank);
    snprintf(ctx->w.payload_path, sizeof(ctx->w.payload_path), "%s.payload", ctx->w.final_path);
    ctx->w.payload_fp = fopen(ctx->w.payload_path, "wb");
    if (ctx->w.payload_fp == 0)
        return false;
    bool ok = QwenEmitGlobals(ctx);
    for (uint32_t l = 0u; ok && l < c->layers; ++l) {
        ctx->cur_layer = l;
        ok = QwenPackLayer(ctx, sr, ffn);
    }
    if (ok) {
        char cfg[1024];
        QwenFormatCfgJson(ctx, sr, ffn[2], cfg);
        const char *cn = QwenCodecTag(c);
        ok = SpWriterFinalizeJson(&ctx->w, cfg, cn);
        if (ok)
            printf("WROTE %s tensors=%zu codec=%s\n", ctx->w.final_path, ctx->w.entry_count, cn);
    }
    if (!ok)
        SpWriterCleanupPayload(&ctx->w);
    sp_writer_destroy(&ctx->w);
    return ok;
}

static void qwen_ctx_destroy(QwenPackCtx *ctx)
{
    sp_pack_arena_destroy(&ctx->ar);
    if (ctx->ckpt_loaded) {
        SpCheckpointDestroy(&ctx->ckpt);
        ctx->ckpt_loaded = false;
    }
}

static bool qwen_ctx_init(QwenPackCtx *ctx)
{
    SpPackCliCommon *a = &ctx->cli;
    SpQwen4Cfg *c = &ctx->cfg;
    if (!SpCheckpointLoad(a->source_dir, &ctx->ckpt))
        return false;
    ctx->ckpt_loaded = true;
    if (!QwenLoadCfg(a->source_dir, &ctx->ckpt, c) || !SpMakeDirs(a->out_dir)) {
        qwen_ctx_destroy(ctx);
        return false;
    }
    if (ctx->req_dtype != 0u && !c->has_moe && !c->is_fp8)
        c->lin_codec = ctx->req_dtype;
    uint32_t tp = a->tp;
    bool tp_ok = (c->vocab % tp) == 0u && ((c->heads * c->head_dim) % tp) == 0u &&
        (c->gdn_key_heads % tp) == 0u && (c->gdn_value_heads % tp) == 0u;
    bool ffn_ok = c->has_moe
        ? ((c->experts % tp) == 0u && (c->shared_inter % tp) == 0u)
        : ((c->dense_inter % 128u) == 0u);
    tp_ok = tp_ok && ffn_ok;
    if (!tp_ok || (ctx->req_dtype != 0u && c->is_fp8 && ctx->req_dtype != SPARK_WEIGHT_CODEC_FP8_E4M3)) {
        qwen_ctx_destroy(ctx);
        return false;
    }
    if (!sp_pack_arena_init(&ctx->ar, 0u)) {
        qwen_ctx_destroy(ctx);
        return false;
    }
    return true;
}

static int32_t SpCmdPackQwen4(int32_t argc, char **argv)
{
    QwenPackCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.cli.dtype = "auto";
    if (!sp_pack_parse_cli(argc, argv, "pack-qwen4", "qwen4_35b", &ctx.cli) ||
        !SpParseDtypeFlag(ctx.cli.dtype, &ctx.req_dtype, true))
        return 2;
    if (!qwen_ctx_init(&ctx))
        return 1;
    bool ok = true;
    if (ctx.cli.rank >= 0) {
        ok = QwenPackRank(&ctx, (uint32_t)ctx.cli.rank);
    } else {
        for (uint32_t r = 0u; ok && r < ctx.cli.tp; ++r)
            ok = QwenPackRank(&ctx, r);
    }
    qwen_ctx_destroy(&ctx);
    return ok ? 0 : 1;
}

#endif
#endif
