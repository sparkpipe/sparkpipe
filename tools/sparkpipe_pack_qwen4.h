#pragma once

#include "sparkpipe_pack_qwen4_ops.h"

typedef struct QwCli {
    const char *source_dir;
    const char *out_dir;
    const char *pack_name;
    uint32_t tp;
    uint32_t req_dtype;
    int32_t single_rank;
} QwCli;

typedef struct QwDenseRange {
    uint32_t layer;
    uint32_t r0;
    uint32_t real;
    uint32_t pad;
} QwDenseRange;

static bool qw_emit_ple_proj(const QwCtx *ctx) {
    static const char *const kNorms[3][2] = {
        { "norm_key.weight", "ple_norm_key" },
        { "norm_query.weight", "ple_norm_query" },
        { "norm_conv.weight", "ple_norm_conv" },
    };
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t l = c->ple_layer;
    const uint32_t H = c->hidden;
    const uint32_t rw = c->hc_streams * H;
    char s[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "%slayers.%u.ple.key_proj.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.ple_key", l);
    if (!qw_emit_raw(ctx->w, ctx->ckpt, s, d, (QwRawShape){ "bf16", rw, H, 2u })) {
        return false;
    }
    snprintf(s, sizeof(s), "%slayers.%u.ple.value_proj.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.ple_value", l);
    if (!qw_emit_raw(ctx->w, ctx->ckpt, s, d, (QwRawShape){ "bf16", H, H, 2u })) {
        return false;
    }
    for (uint32_t k = 0u; k < 3u; ++k) {
        snprintf(s, sizeof(s), "%slayers.%u.ple.%s", c->pfx, l, kNorms[k][0]);
        snprintf(d, sizeof(d), "layers.%u.%s", l, kNorms[k][1]);
        if (!qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, rw, 1.0f })) {
            return false;
        }
    }
    snprintf(s, sizeof(s), "%slayers.%u.ple.conv1d.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.ple_conv", l);
    return qw_emit_raw(ctx->w, ctx->ckpt, s, d, (QwRawShape){ "bf16", rw, c->ple_conv, 2u });
}

static void qw_src(const SpQwen4Cfg *c, char *s, uint32_t l, const char *sf) {
    snprintf(s, SP_NAME_CAP, "%slayers.%u.%s", c->pfx, l, sf);
}

static void qw_dst(char *d, uint32_t l, const char *df) {
    snprintf(d, SPARK_NAMED_PACK_MAX_NAME_BYTES, "layers.%u.%s", l, df);
}

static bool qw_emit_ple_meta(const QwCtx *ctx) {
    static const char *const kI64[3][2] = {
        { "layer_multipliers", "ple_multipliers" },
        { "ngram_heads_vocab_sizes", "ple_vocab_sizes" },
        { "ngram_heads_offsets", "ple_offsets" },
    };
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t l = c->ple_layer;
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    if (c->ple_fp8) {
        qw_src(c, s, l, "ple.ple_embedding.ngram_embedding.weight_scale");
        qw_dst(d, l, "ple_table_scale");
        if (!qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, 1u, 0.0f })) {
            return false;
        }
    }
    for (uint32_t k = 0u; k < 3u; ++k) {
        snprintf(s, sizeof(s), "%slayers.%u.ple.ple_embedding.%s", c->pfx, l, kI64[k][0]);
        qw_dst(d, l, kI64[k][1]);
        const SpTensorMeta *tm = SpNeedTensor(ctx->ckpt, s);
        if (!tm || tm->ndim != 1u || tm->shape[0] == 0u || tm->shape[0] > UINT32_MAX) {
            return false;
        }
        if (!qw_emit_raw(ctx->w, ctx->ckpt, s, d, (QwRawShape){ "i64", (uint32_t)tm->shape[0], 0u, 8u })) {
            return false;
        }
    }
    return true;
}

static bool qw_emit_ple(const QwCtx *ctx) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t l = c->ple_layer, spr = c->ple_shards / ctx->tp;
    if ((c->ple_shards % ctx->tp) != 0u || spr == 0u || spr > 128u || !qw_emit_ple_proj(ctx)) {
        return false;
    }
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const size_t sb =
        (size_t)c->ple_shard_rows * c->ple_head_dim * (c->ple_fp8 ? sizeof(uint8_t) : sizeof(uint16_t));
    const void *chunks[128];
    size_t sizes[128];
    for (uint32_t k = 0u; k < spr; ++k) {
        snprintf(s, sizeof(s), "%slayers.%u.ple.ple_embedding.ngram_embedding.shard_%u.weight", c->pfx, l,
                 ctx->rank * spr + k);
        chunks[k] = qw_typed_raw(ctx->ckpt, s, c->ple_fp8 ? SP_DTYPE_F8_E4M3 : SP_DTYPE_BF16, sb);
        if (!chunks[k]) {
            return false;
        }
        sizes[k] = sb;
    }
    uint32_t sh[2] = { spr * c->ple_shard_rows, c->ple_head_dim };
    qw_dst(d, l, "ple_table");
    if (!SpWriterAppendChunks(ctx->w, d, c->ple_fp8 ? "fp8_e4m3" : "bf16", sh, 2u, chunks, sizes, spr)) {
        return false;
    }
    return qw_emit_ple_meta(ctx);
}

typedef struct {
    const void **wc;
    const void **sc;
    size_t *ws;
    size_t *ssz;
    float *gs;
} QwNvBufs;

static bool qw_load_nv_exp(const QwCtx *ctx, const QwExpSpec *sp, uint32_t i, QwNvBufs *b) {
    const size_t ow = (size_t)sp->rows * (sp->cols / 2u);
    const size_t os = (size_t)sp->rows * (sp->cols / 16u);
    char sw[SP_NAME_CAP];
    char ss[SP_NAME_CAP];
    char sg[SP_NAME_CAP];
    snprintf(sw, sizeof(sw), "%slayers.%u.mlp.experts.%u.%s.weight", ctx->cfg->pfx, sp->layer, sp->e0 + i, sp->proj);
    snprintf(ss, sizeof(ss), "%slayers.%u.mlp.experts.%u.%s.weight_scale", ctx->cfg->pfx, sp->layer, sp->e0 + i,
             sp->proj);
    snprintf(sg, sizeof(sg), "%slayers.%u.mlp.experts.%u.%s.weight_scale_2", ctx->cfg->pfx, sp->layer, sp->e0 + i,
             sp->proj);
    const uint8_t *rw = qw_typed_raw(ctx->ckpt, sw, SP_DTYPE_U8, ow);
    const SpTensorMeta *ts = SpNeedTensor(ctx->ckpt, ss);
    bool ts_ok = ts != NULL && (ts->dtype == SP_DTYPE_F8_E4M3 || ts->dtype == SP_DTYPE_U8) && SpR1Elems(ts) == os;
    const uint8_t *rs = ts_ok ? SpRawBytes(ctx->ckpt, ts, os) : NULL;
    if (!rw || !rs || !SpLoadScalarF32(ctx->ckpt, SpNeedTensor(ctx->ckpt, sg), &b->gs[i])) {
        return false;
    }
    b->wc[i] = rw;
    b->ws[i] = ow;
    b->sc[i + 1u] = rs;
    b->ssz[i + 1u] = os;
    return true;
}

static bool qw_alloc_nv_proj(const QwCtx *ctx, const QwExpSpec *sp) {
    QwNvBufs b = {
        (const void **)malloc((size_t)sp->le * sizeof(void *)),
        (const void **)malloc((size_t)(sp->le + 1u) * sizeof(void *)),
        (size_t *)malloc((size_t)sp->le * sizeof(size_t)),
        (size_t *)malloc((size_t)(sp->le + 1u) * sizeof(size_t)),
        (float *)malloc((size_t)sp->le * sizeof(float)),
    };
    bool ok = b.wc != NULL && b.sc != NULL && b.ws != NULL && b.ssz != NULL;
    ok = ok && b.gs != NULL && (sp->cols % 16u) == 0u;
    if (ok) {
        b.sc[0] = b.gs;
        b.ssz[0] = (size_t)sp->le * sizeof(float);
        for (uint32_t i = 0u; ok && i < sp->le; ++i) {
            ok = qw_load_nv_exp(ctx, sp, i, &b);
        }
    }
    if (ok) {
        char dw[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        char ds[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t wsh[2] = { sp->le * sp->rows, sp->cols };
        uint32_t ssh[3] = { sp->le, sp->rows, sp->cols / 16u };
        snprintf(dw, sizeof(dw), "layers.%u.%s", sp->layer, sp->tag);
        snprintf(ds, sizeof(ds), "layers.%u.%s.scale", sp->layer, sp->tag);
        ok = SpWriterAppendChunks(ctx->w, dw, "nvfp4_e2m1", wsh, 2u, b.wc, b.ws, sp->le) &&
             SpWriterAppendChunks(ctx->w, ds, "ue4m3_f32_global", ssh, 3u, b.sc, b.ssz, (size_t)sp->le + 1u);
    }
    free(b.wc);
    free(b.ws);
    free(b.sc);
    free(b.ssz);
    free(b.gs);
    return ok;
}

static bool qw_alloc_fp_proj(const QwCtx *ctx, const QwExpSpec *sp) {
    const uint32_t sc_c = (sp->cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    const uint32_t wsh[2] = { sp->le * sp->rows, sp->cols };
    const uint32_t ssh[2] = { sp->le * sp->rows, sc_c };
    uint8_t *wb = (uint8_t *)malloc((size_t)sp->le * sp->rows * sp->cols * sizeof(uint8_t));
    float *sb = (float *)malloc((size_t)sp->le * sp->rows * sc_c * sizeof(float));
    bool ok = wb != NULL && sb != NULL;
    for (uint32_t i = 0u; ok && i < sp->le; ++i) {
        char wn[SP_NAME_CAP];
        char sn[SP_NAME_CAP];
        snprintf(wn, sizeof(wn), "%slayers.%u.mlp.experts.%u.%s.weight", ctx->cfg->pfx, sp->layer, sp->e0 + i,
                 sp->proj);
        snprintf(sn, sizeof(sn), "%slayers.%u.mlp.experts.%u.%s.weight_scale_inv", ctx->cfg->pfx, sp->layer, sp->e0 + i,
                 sp->proj);
        ok = SpE55CopyFp8Slice(ctx->ckpt, wn, sn, sp->rows, sp->cols, 0u, sp->rows, 0u, sp->cols,
                               wb + (size_t)i * sp->rows * sp->cols, sb + (size_t)i * sp->rows * sc_c);
    }
    char dw[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char ds[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(dw, sizeof(dw), "layers.%u.%s", sp->layer, sp->tag);
    snprintf(ds, sizeof(ds), "layers.%u.%s.scale", sp->layer, sp->tag);
    ok = ok && SpWriterAppendEntry(ctx->w, dw, "fp8_e4m3", wsh, 2u, wb, (size_t)sp->le * sp->rows * sp->cols, false,
                                   0.0f);
    ok = ok && SpWriterAppendEntry(ctx->w, ds, "f32", ssh, 2u, sb, (size_t)sp->le * sp->rows * sc_c * sizeof(float),
                                   false, 0.0f);
    free(wb);
    free(sb);
    return ok;
}

typedef struct {
    const void **c1;
    const void **c3;
    const void **c2;
    size_t *s1;
    size_t *s2;
} QwBfBufs;

static bool qw_fill_bf_exp(const QwCtx *ctx, uint32_t l, uint32_t e0, uint32_t le, QwBfBufs *b) {
    const SpQwen4Cfg *c = ctx->cfg;
    const size_t hb = (size_t)c->moe_inter * c->hidden * sizeof(uint16_t);
    char s[SP_NAME_CAP];
    if (c->fused_experts) {
        qw_src(c, s, l, "mlp.experts.gate_up_proj");
        const uint8_t *rgu = qw_typed_raw(ctx->ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * 2u * hb);
        qw_src(c, s, l, "mlp.experts.down_proj");
        const uint8_t *rdn = qw_typed_raw(ctx->ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * hb);
        if (!rgu || !rdn) {
            return false;
        }
        for (uint32_t i = 0u; i < le; ++i) {
            size_t ge = (size_t)(e0 + i);
            b->c1[i] = rgu + ge * (2u * hb);
            b->c3[i] = b->c1[i] + hb;
            b->c2[i] = rdn + ge * hb;
            b->s1[i] = b->s2[i] = hb;
        }
        return true;
    }
    for (uint32_t i = 0u; i < le; ++i) {
        snprintf(s, sizeof(s), "%slayers.%u.mlp.experts.%u.gate_proj.weight", c->pfx, l, e0 + i);
        b->c1[i] = qw_typed_raw(ctx->ckpt, s, SP_DTYPE_BF16, hb);
        snprintf(s, sizeof(s), "%slayers.%u.mlp.experts.%u.up_proj.weight", c->pfx, l, e0 + i);
        b->c3[i] = qw_typed_raw(ctx->ckpt, s, SP_DTYPE_BF16, hb);
        snprintf(s, sizeof(s), "%slayers.%u.mlp.experts.%u.down_proj.weight", c->pfx, l, e0 + i);
        b->c2[i] = qw_typed_raw(ctx->ckpt, s, SP_DTYPE_BF16, hb);
        if (!b->c1[i] || !b->c3[i] || !b->c2[i]) {
            return false;
        }
        b->s1[i] = b->s2[i] = hb;
    }
    return true;
}

static bool qw_alloc_bf_experts(const QwCtx *ctx, uint32_t l, uint32_t e0, uint32_t le) {
    const SpQwen4Cfg *c = ctx->cfg;
    QwBfBufs b = {
        (const void **)malloc((size_t)le * sizeof(void *)),
        (const void **)malloc((size_t)le * sizeof(void *)),
        (const void **)malloc((size_t)le * sizeof(void *)),
        (size_t *)malloc((size_t)le * sizeof(size_t)),
        (size_t *)malloc((size_t)le * sizeof(size_t)),
    };
    bool ok = b.c1 != NULL && b.c3 != NULL && b.c2 != NULL;
    ok = ok && b.s1 != NULL && b.s2 != NULL && qw_fill_bf_exp(ctx, l, e0, le, &b);
    if (ok) {
        char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        char d3[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t shu[2] = { le * c->moe_inter, c->hidden };
        uint32_t shd[2] = { le * c->hidden, c->moe_inter };
        snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l);
        snprintf(d3, sizeof(d3), "layers.%u.moe_w3", l);
        snprintf(d2, sizeof(d2), "layers.%u.moe_w2", l);
        ok = SpWriterAppendChunks(ctx->w, d1, "bf16", shu, 2u, b.c1, b.s1, le) &&
             SpWriterAppendChunks(ctx->w, d3, "bf16", shu, 2u, b.c3, b.s1, le) &&
             SpWriterAppendChunks(ctx->w, d2, "bf16", shd, 2u, b.c2, b.s2, le);
    }
    free(b.c1);
    free(b.c3);
    free(b.c2);
    free(b.s1);
    free(b.s2);
    return ok;
}

static bool qw_alloc_moe_shared(const QwCtx *ctx, uint32_t l, uint32_t sr) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden, real = c->shared_inter / ctx->tp;
    const size_t rb = (size_t)H * sizeof(uint16_t), rsz = (size_t)real * rb;
    const size_t zsz = (size_t)(sr - real) * rb, off = (size_t)ctx->rank * rsz;
    char s0[SP_NAME_CAP], s1[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    qw_src(c, s0, l, "mlp.shared_expert.gate_proj.weight");
    qw_src(c, s1, l, "mlp.shared_expert.up_proj.weight");
    const uint8_t *rg = qw_typed_raw(ctx->ckpt, s0, SP_DTYPE_BF16, (uint64_t)c->shared_inter * rb);
    const uint8_t *ru = qw_typed_raw(ctx->ckpt, s1, SP_DTYPE_BF16, (uint64_t)c->shared_inter * rb);
    if (!rg || !ru) {
        return false;
    }
    uint8_t *zpad = sr > real ? (uint8_t *)calloc((size_t)(sr - real), rb) : NULL;
    if (sr > real && !zpad) {
        return false;
    }
    const void *chunks[4];
    size_t sizes[4], nc = 0u;
    chunks[nc] = rg + off;
    sizes[nc++] = rsz;
    if (zpad) {
        chunks[nc] = zpad;
        sizes[nc++] = zsz;
    }
    chunks[nc] = ru + off;
    sizes[nc++] = rsz;
    if (zpad) {
        chunks[nc] = zpad;
        sizes[nc++] = zsz;
    }
    uint32_t sh[2] = { 2u * sr, H };
    qw_dst(d, l, "moe_shared_gate_up");
    bool ok = SpWriterAppendChunks(ctx->w, d, "bf16", sh, 2u, chunks, sizes, nc);
    free(zpad);
    if (!ok) {
        return false;
    }
    qw_src(c, s0, l, "mlp.shared_expert.down_proj.weight");
    qw_dst(d, l, "moe_shared_down");
    QwPadSpec ps = { H, c->shared_inter, ctx->rank * real, real, sr, SPARK_WEIGHT_CODEC_BF16 };
    return qw_alloc_col_pad(ctx->w, ctx->ckpt, s0, d, &ps);
}

static bool qw_emit_moe(const QwCtx *ctx, uint32_t l, uint32_t sr) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t le = c->experts / ctx->tp;
    const uint32_t e0 = ctx->rank * le;
    char s0[SP_NAME_CAP];
    char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s0, sizeof(s0), "%slayers.%u.mlp.gate.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.moe_router", l);
    if (!qw_emit_raw(ctx->w, ctx->ckpt, s0, d, (QwRawShape){ "bf16", c->experts, H, 2u })) {
        return false;
    }
    snprintf(s0, sizeof(s0), "%slayers.%u.mlp.shared_expert_gate.weight", c->pfx, l);
    snprintf(d, sizeof(d), "layers.%u.moe_shared_gate", l);
    if (!qw_emit_raw(ctx->w, ctx->ckpt, s0, d, (QwRawShape){ "bf16", 1u, H, 2u })) {
        return false;
    }
    if (!qw_alloc_moe_shared(ctx, l, sr)) {
        return false;
    }
    QwExpSpec w1 = { l, e0, le, "gate_proj", "moe_w1", c->moe_inter, H };
    QwExpSpec w3 = { l, e0, le, "up_proj", "moe_w3", c->moe_inter, H };
    QwExpSpec w2 = { l, e0, le, "down_proj", "moe_w2", H, c->moe_inter };
    if (c->nvfp4_experts) {
        return qw_alloc_nv_proj(ctx, &w1) && qw_alloc_nv_proj(ctx, &w3) && qw_alloc_nv_proj(ctx, &w2);
    }
    if (c->fp8_experts) {
        return qw_alloc_fp_proj(ctx, &w1) && qw_alloc_fp_proj(ctx, &w3) && qw_alloc_fp_proj(ctx, &w2);
    }
    return qw_alloc_bf_experts(ctx, l, e0, le);
}

static bool qw_alloc_dense_gu(const QwCtx *ctx, const QwDenseRange *dr) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden, sc_h = (H + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    const size_t w_half = (size_t)dr->pad * H, s_half = (size_t)dr->pad * sc_h;
    uint8_t *wgu = (uint8_t *)calloc(2u * w_half, 1u);
    float *sgu = (float *)calloc(2u * s_half, sizeof(float));
    char sg[SP_NAME_CAP], sgs[SP_NAME_CAP], su[SP_NAME_CAP], sus[SP_NAME_CAP];
    char dgu[SPARK_NAMED_PACK_MAX_NAME_BYTES], dgus[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh_w[2] = { 2u * dr->pad, H }, sh_s[2] = { 2u * dr->pad, sc_h };
    qw_src(c, sg, dr->layer, "mlp.gate_proj.weight");
    qw_src(c, sgs, dr->layer, "mlp.gate_proj.weight_scale_inv");
    qw_src(c, su, dr->layer, "mlp.up_proj.weight");
    qw_src(c, sus, dr->layer, "mlp.up_proj.weight_scale_inv");
    qw_dst(dgu, dr->layer, "ffn_gate_up");
    qw_dst(dgus, dr->layer, "ffn_gate_up.scale");
    bool ok = wgu && sgu;
    ok = ok && SpE55CopyFp8Slice(ctx->ckpt, sg, sgs, c->dense_inter, H, dr->r0, dr->real, 0u, H, wgu, sgu);
    ok = ok && SpE55CopyFp8Slice(ctx->ckpt, su, sus, c->dense_inter, H, dr->r0, dr->real, 0u, H,
                                 wgu + w_half, sgu + s_half);
    ok = ok && SpWriterAppendEntry(ctx->w, dgu, "fp8_e4m3", sh_w, 2u, wgu, 2u * w_half, false, 0.0f);
    ok = ok && SpWriterAppendEntry(ctx->w, dgus, "f32", sh_s, 2u, sgu, 2u * s_half * sizeof(float), false, 0.0f);
    free(wgu);
    free(sgu);
    return ok;
}

static bool qw_alloc_dense_dn(const QwCtx *ctx, const QwDenseRange *dr) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden, pad = dr->pad, real = dr->real;
    const uint32_t sc_p = (pad + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    const uint32_t sc_r = (real + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    const size_t w_sz = (size_t)H * pad, s_sz = (size_t)H * sc_p;
    uint8_t *wdn = calloc(w_sz, 1u), *wtmp = malloc((size_t)H * real);
    float *sdn = calloc(s_sz, sizeof(float)), *stmp = malloc((size_t)H * sc_r * sizeof(float));
    char sd[SP_NAME_CAP], sds[SP_NAME_CAP];
    char ddn[SPARK_NAMED_PACK_MAX_NAME_BYTES], ddns[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t sh_w[2] = { H, pad }, sh_s[2] = { H, sc_p };
    qw_src(c, sd, dr->layer, "mlp.down_proj.weight");
    qw_src(c, sds, dr->layer, "mlp.down_proj.weight_scale_inv");
    qw_dst(ddn, dr->layer, "ffn_down");
    qw_dst(ddns, dr->layer, "ffn_down.scale");
    bool ok = wdn && wtmp && sdn && stmp;
    ok = ok && SpE55CopyFp8Slice(ctx->ckpt, sd, sds, H, c->dense_inter, 0u, H, dr->r0, real, wtmp, stmp);
    for (uint32_t r = 0u; ok && r < H; ++r) {
        memcpy(wdn + (size_t)r * pad, wtmp + (size_t)r * real, (size_t)real);
        memcpy(sdn + (size_t)r * sc_p, stmp + (size_t)r * sc_r, (size_t)sc_r * sizeof(float));
    }
    ok = ok && SpWriterAppendEntry(ctx->w, ddn, "fp8_e4m3", sh_w, 2u, wdn, w_sz, false, 0.0f);
    ok = ok && SpWriterAppendEntry(ctx->w, ddns, "f32", sh_s, 2u, sdn, s_sz * sizeof(float), false, 0.0f);
    free(wdn);
    free(wtmp);
    free(sdn);
    free(stmp);
    return ok;
}

static bool qw_alloc_dense_fp(const QwCtx *ctx, const QwDenseRange *dr) {
    return qw_alloc_dense_gu(ctx, dr) && qw_alloc_dense_dn(ctx, dr);
}

static bool qw_alloc_dense_bf(const QwCtx *ctx, const QwDenseRange *dr) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden, tot = c->dense_inter;
    char sg[SP_NAME_CAP], su[SP_NAME_CAP], sd[SP_NAME_CAP];
    char dgu[SPARK_NAMED_PACK_MAX_NAME_BYTES], ddn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    qw_src(c, sg, dr->layer, "mlp.gate_proj.weight");
    qw_src(c, su, dr->layer, "mlp.up_proj.weight");
    qw_src(c, sd, dr->layer, "mlp.down_proj.weight");
    qw_dst(dgu, dr->layer, "ffn_gate_up");
    qw_dst(ddn, dr->layer, "ffn_down");
    uint16_t *bgu = calloc((size_t)2u * dr->pad * H, sizeof(uint16_t));
    bool ok = bgu != NULL;
    ok = ok && SpCopyBfRows(ctx->ckpt, sg, tot, H, dr->r0, dr->real, bgu);
    ok = ok && SpCopyBfRows(ctx->ckpt, su, tot, H, dr->r0, dr->real, bgu + (size_t)dr->pad * H);
    ok = ok && SpEmitQuantBf16(ctx->w, dgu, bgu, 1u, 2u * dr->pad, H, c->lin_codec, false);
    QwPadSpec ps = { H, tot, dr->r0, dr->real, dr->pad, c->lin_codec };
    ok = ok && qw_alloc_col_pad(ctx->w, ctx->ckpt, sd, ddn, &ps);
    free(bgu);
    return ok;
}

static bool qw_emit_hc_pair(const QwCtx *ctx, uint32_t l, const char *shc, const char *dhc) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t rw = c->hc_streams * c->hidden;
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s, sizeof(s), "%slayers.%u.%s.hc_norm.weight", c->pfx, l, shc);
    snprintf(d, sizeof(d), "layers.%u.%snorm", l, dhc);
    bool ok = qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, rw, 1.0f });
    snprintf(s, sizeof(s), "%slayers.%u.%s.input_mix_weight_down.weight", c->pfx, l, shc);
    snprintf(d, sizeof(d), "layers.%u.%sdown", l, dhc);
    ok = ok && qw_emit_raw(ctx->w, ctx->ckpt, s, d, (QwRawShape){ "bf16", c->hc_lowrank, rw, 2u });
    snprintf(s, sizeof(s), "%slayers.%u.%s.input_mix_weight_up.weight", c->pfx, l, shc);
    snprintf(d, sizeof(d), "layers.%u.%sup", l, dhc);
    ok = ok && qw_emit_raw(ctx->w, ctx->ckpt, s, d, (QwRawShape){ "bf16", rw, c->hc_lowrank, 2u });
    snprintf(s, sizeof(s), "%slayers.%u.%s.block_inject_weight.weight", c->pfx, l, shc);
    snprintf(d, sizeof(d), "layers.%u.%sinject", l, dhc);
    return ok && qw_emit_raw(ctx->w, ctx->ckpt, s, d, (QwRawShape){ "bf16", c->hc_streams, rw, 2u });
}

static bool qw_emit_layer_norms(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    if (!c->has_hc) {
        qw_src(c, s, l, "input_layernorm.weight");
        qw_dst(d, l, "input_norm");
        bool ok = qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, c->hidden, 1.0f });
        qw_src(c, s, l, "post_attention_layernorm.weight");
        qw_dst(d, l, "post_norm");
        return ok && qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, c->hidden, 1.0f });
    }
    return qw_emit_hc_pair(ctx, l, "attn_hyper_connection", "attn_hc_") &&
           qw_emit_hc_pair(ctx, l, "mlp_hyper_connection", "mlp_hc_");
}

static bool qw_emit_attn_indexer(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    qw_src(c, s, l, "self_attn.indexer.index_qk_proj.weight");
    qw_dst(d, l, "attn_index_qk");
    bool ok = qw_emit_raw(ctx->w, ctx->ckpt, s, d,
                          (QwRawShape){ "bf16", (c->index_heads + 1u) * c->index_dim, c->hidden, 2u });
    qw_src(c, s, l, "self_attn.indexer.q_layernorm.weight");
    qw_dst(d, l, "attn_index_q_norm");
    ok = ok && qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, c->index_dim, 1.0f });
    qw_src(c, s, l, "self_attn.indexer.k_layernorm.weight");
    qw_dst(d, l, "attn_index_k_norm");
    return ok && qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, c->index_dim, 1.0f });
}

static bool qw_emit_full_attn(const QwCtx *ctx, uint32_t l) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden, qw = c->heads * c->head_dim, ql = qw / ctx->tp;
    char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = qw_emit_qkv(ctx, l);
    qw_dst(d, l, "attn_out");
    if (c->is_fp8) {
        qw_src(c, s, l, "self_attn.o_proj");
        ok = ok && SpE55EmitFp8(ctx->w, ctx->ckpt, s, d, H, qw, 0u, H, ctx->rank * ql, ql);
    } else {
        qw_src(c, s, l, "self_attn.o_proj.weight");
        QwPadSpec ps = { H, qw, ctx->rank * ql, ql, ql, c->has_moe ? SPARK_WEIGHT_CODEC_BF16 : c->lin_codec };
        ok = ok && qw_alloc_col_pad(ctx->w, ctx->ckpt, s, d, &ps);
    }
    qw_src(c, s, l, "self_attn.q_norm.weight");
    qw_dst(d, l, "attn_q_norm");
    ok = ok && qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, c->head_dim, 1.0f });
    qw_src(c, s, l, "self_attn.k_norm.weight");
    qw_dst(d, l, "attn_k_norm");
    ok = ok && qw_alloc_f32(ctx->w, ctx->ckpt, s, d, (QwF32Slice){ 0u, c->head_dim, 1.0f });
    return ok && (!c->has_indexer || qw_emit_attn_indexer(ctx, l));
}

static const char *qw_codec_label(const SpQwen4Cfg *c) {
    if (c->has_moe) {
        if (c->nvfp4_experts) {
            return "nvfp4_e2m1";
        }
        return c->fp8_experts ? "fp8_e4m3" : "bf16";
    }
    if (c->lin_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) {
        return "nvfp4_e2m1";
    }
    return c->lin_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? "fp8_e4m3" : "bf16";
}

static void qw_format_cfg_json(const QwCtx *ctx, uint32_t sr, uint32_t ffn_pad, char *cfg, size_t cap) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t vr = c->vocab / ctx->tp;
    const uint32_t ple_rows = c->has_ple ? ((c->ple_shards / ctx->tp) * c->ple_shard_rows) : 0u;
    if (c->has_moe) {
        snprintf(cfg, cap,
                 "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,\"vocab_first\":%u,"
                 "\"vocab_rows\":%u,\"full_period\":%u,\"full_phase\":%u,\"experts\":%u,\"local_experts\":%u,"
                 "\"expert_first\":%u,\"top_k\":%u,\"moe_inter\":%u,\"shared_rows\":%u,\"hc_streams\":%u,"
                 "\"hc_lowrank\":%u,\"index_heads\":%u,\"index_dim\":%u,\"index_budget\":%u,\"index_ratio\":%u,"
                 "\"ple_layer\":%u,\"ple_eos\":%u,\"ple_table_first\":%u,\"ple_table_rows\":%u,\"ple_shard_rows\":%u",
                 ctx->tp, ctx->rank, c->hidden, c->layers, c->vocab, ctx->rank * vr, vr, c->full_period, c->full_phase,
                 c->experts, c->experts / ctx->tp, ctx->rank * (c->experts / ctx->tp), c->top_k, c->moe_inter, sr,
                 c->hc_streams, c->hc_lowrank, c->index_heads, c->index_dim, c->index_budget, c->index_ratio,
                 c->ple_layer, c->ple_eos, ctx->rank * ple_rows, ple_rows, c->ple_shard_rows);
    } else {
        snprintf(cfg, cap,
                 "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,\"vocab_first\":%u,"
                 "\"vocab_rows\":%u,\"full_period\":%u,\"full_phase\":%u,\"ffn_rows\":%u",
                 ctx->tp, ctx->rank, c->hidden, c->layers, c->vocab, ctx->rank * vr, vr, c->full_period, c->full_phase,
                 ffn_pad);
    }
}

static bool qw_emit_rank_head(const QwCtx *ctx) {
    const SpQwen4Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t rw = c->hc_streams * H;
    const uint32_t vr = c->vocab / ctx->tp;
    char s[SP_NAME_CAP];
    snprintf(s, sizeof(s), "%sembed_tokens.weight", c->pfx);
    const char *head_src = SpFindTensor(ctx->ckpt, "lm_head.weight") != NULL ? "lm_head.weight" : s;
    bool ok = SpBfRowSlice(ctx->w, ctx->ckpt, s, "embed", c->vocab, H, ctx->rank * vr, vr);
    ok = ok && SpBfRowSlice(ctx->w, ctx->ckpt, head_src, "head", c->vocab, H, ctx->rank * vr, vr);
    if (c->has_hc) {
        snprintf(s, sizeof(s), "%shyper_connection_mixer.hc_norm.weight", c->pfx);
        ok = ok && qw_alloc_f32(ctx->w, ctx->ckpt, s, "final_hc_norm", (QwF32Slice){ 0u, rw, 1.0f });
        snprintf(s, sizeof(s), "%shyper_connection_mixer.input_mix_weight_down.weight", c->pfx);
        ok = ok && qw_emit_raw(ctx->w, ctx->ckpt, s, "final_hc_down", (QwRawShape){ "bf16", c->hc_lowrank, rw, 2u });
        snprintf(s, sizeof(s), "%shyper_connection_mixer.input_mix_weight_up.weight", c->pfx);
        return ok && qw_emit_raw(ctx->w, ctx->ckpt, s, "final_hc_up", (QwRawShape){ "bf16", rw, c->hc_lowrank, 2u });
    }
    snprintf(s, sizeof(s), "%snorm.weight", c->pfx);
    return ok && qw_alloc_f32(ctx->w, ctx->ckpt, s, "head_norm", (QwF32Slice){ 0u, H, 1.0f });
}

static QwDenseRange qw_dense_range(const SpQwen4Cfg *c, uint32_t tp, uint32_t rank) {
    if (c->has_moe) {
        return (QwDenseRange){ 0u, 0u, 0u, 0u };
    }
    const uint32_t blks = c->dense_inter / SP_FP8_E4M3_GROUP;
    const uint32_t pad = ((blks + tp - 1u) / tp) * SP_FP8_E4M3_GROUP;
    const uint32_t rem = blks % tp;
    const uint32_t b0 = rank * (blks / tp) + (rank < rem ? rank : rem);
    const uint32_t bn = (blks / tp) + (rank < rem ? 1u : 0u);
    return (QwDenseRange){ 0u, b0 * SP_FP8_E4M3_GROUP, bn * SP_FP8_E4M3_GROUP, pad };
}

static bool qw_emit_layer(const QwCtx *ctx, uint32_t l, uint32_t sr, QwDenseRange dr) {
    const SpQwen4Cfg *c = ctx->cfg;
    bool ok = qw_emit_layer_norms(ctx, l);
    if (ok && c->has_ple && l == c->ple_layer) {
        ok = qw_emit_ple(ctx);
    }
    if (ok) {
        ok = (l % c->full_period) == c->full_phase ? qw_emit_full_attn(ctx, l) : qw_emit_gdn(ctx, l);
    }
    if (!ok) {
        return false;
    }
    if (c->has_moe) {
        return qw_emit_moe(ctx, l, sr);
    }
    dr.layer = l;
    return c->is_fp8 ? qw_alloc_dense_fp(ctx, &dr) : qw_alloc_dense_bf(ctx, &dr);
}

static bool qw_pack_rank(const SpCheckpoint *ckpt, const SpQwen4Cfg *c, const QwCli *cli, uint32_t rank) {
    SpRankWriter w;
    char cfg[1024];
    const uint32_t sr = c->has_moe ? (((c->shared_inter / cli->tp + 31u) / 32u) * 32u) : 0u;
    const QwDenseRange dr = qw_dense_range(c, cli->tp, rank);
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack", cli->out_dir, cli->pack_name, cli->tp,
             rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
    w.payload_fp = fopen(w.payload_path, "wb");
    if (!w.payload_fp) {
        return false;
    }
    QwCtx ctx = { &w, ckpt, c, rank, cli->tp };
    bool ok = qw_emit_rank_head(&ctx);
    for (uint32_t l = 0u; ok && l < c->layers; ++l) {
        ok = qw_emit_layer(&ctx, l, sr, dr);
    }
    qw_format_cfg_json(&ctx, sr, dr.pad, cfg, sizeof(cfg));
    if (ok) {
        const char *cn = qw_codec_label(c);
        ok = SpWriterFinalizeJson(&w, cfg, cn);
        if (ok) {
            printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, cn);
        }
    }
    if (!ok) {
        SpWriterCleanupPayload(&w);
    }
    free(w.entries);
    return ok;
}

static bool qw_parse_cli(int32_t argc, char **argv, QwCli *cli) {
    bool aok = true;
    for (int32_t i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) {
            cli->source_dir = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            cli->out_dir = argv[++i];
        } else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) {
            cli->pack_name = argv[++i];
        } else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) {
            aok = aok && SpParseArgU32(argv[++i], &cli->tp);
        } else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) {
            aok = aok && SpParseRankArg(argv[++i], &cli->single_rank);
        } else if (strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) {
            aok = aok && SpParseDtypeFlag(argv[++i], &cli->req_dtype, true);
        } else {
            fprintf(stderr, "sparkpipe_pack pack-qwen4: unexpected argument %s\n", argv[i]);
            return false;
        }
    }
    bool tp_ok = cli->tp == 1u || cli->tp == 2u || cli->tp == 4u || cli->tp == 8u || cli->tp == 16u;
    bool paths_ok = aok && cli->source_dir != NULL && cli->out_dir != NULL && SpIsSafeName(cli->pack_name);
    return paths_ok && tp_ok && cli->single_rank < (int32_t)cli->tp;
}

static bool qw_valid_tp(const SpQwen4Cfg *cfg, uint32_t tp) {
    if ((cfg->vocab % tp) != 0u || ((cfg->heads * cfg->head_dim) % tp) != 0u) {
        return false;
    }
    if ((cfg->gdn_key_heads % tp) != 0u || (cfg->gdn_value_heads % tp) != 0u) {
        return false;
    }
    if (cfg->has_moe) {
        return (cfg->experts % tp) == 0u && (cfg->shared_inter % tp) == 0u;
    }
    return (cfg->dense_inter % SP_FP8_E4M3_GROUP) == 0u;
}

static int32_t SpCmdPackQwen4(int32_t argc, char **argv) {
    QwCli cli = { NULL, NULL, "qwen4_35b", 16u, 0u, -1 };
    if (!qw_parse_cli(argc, argv, &cli)) {
        fprintf(stderr,
                "usage: sparkpipe_pack pack-qwen4 --source <dir> --out <dir> "
                "[--tp 16] [--rank R] [--name <prefix>] [--dtype auto|bf16|fp8|nvfp4]\n");
        return 2;
    }
    SpCheckpoint ckpt;
    SpQwen4Cfg cfg;
    if (!SpCheckpointLoad(cli.source_dir, &ckpt)) {
        return 1;
    }
    if (!qw_load_cfg(cli.source_dir, &ckpt, &cfg) || !SpMakeDirs(cli.out_dir)) {
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    if (cli.req_dtype != 0u && !cfg.has_moe && !cfg.is_fp8) {
        cfg.lin_codec = cli.req_dtype;
    }
    if (cli.req_dtype != 0u && cfg.is_fp8 && cli.req_dtype != SPARK_WEIGHT_CODEC_FP8_E4M3) {
        fprintf(stderr, "sparkpipe_pack pack-qwen4: fp8 source cannot repack to dtype %u\n", cli.req_dtype);
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    if (!qw_valid_tp(&cfg, cli.tp)) {
        fprintf(stderr, "sparkpipe_pack pack-qwen4: model geometry not evenly divisible by tp=%u\n", cli.tp);
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    uint32_t r_beg = cli.single_rank >= 0 ? (uint32_t)cli.single_rank : 0u;
    uint32_t r_end = cli.single_rank >= 0 ? (uint32_t)cli.single_rank + 1u : cli.tp;
    bool ok = true;
    for (uint32_t r = r_beg; ok && r < r_end; ++r) {
        ok = qw_pack_rank(&ckpt, &cfg, &cli, r);
    }
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}
