#pragma once
#include "sparkpipe_pack_hy4_flash_ops.h"

static void hy_engram_bounds(const HyPackCtx *ctx, uint32_t eslot, HyEngramBounds *out) {
    const uint32_t total_h = 2u * ctx->cfg->engram_heads_per_order;
    const uint32_t loc_h = total_h / ctx->tp;
    const uint32_t h0 = ctx->rank * loc_h;
    uint64_t loc_cur = 0u;
    uint32_t h;
    memset(out, 0, sizeof(*out));
    for (h = 0u; h < total_h; ++h) {
        const uint64_t pr = ctx->cfg->engram_primes[eslot][h];
        out->primes[h] = (int64_t)pr;
        if (h < h0) {
            out->row_start += pr;
        }
        else if (h < h0 + loc_h) {
            out->offsets[h] = (int64_t)loc_cur;
            loc_cur += pr;
            out->loc_rows += pr;
        }
        out->tot_rows += pr;
    }
}

static float hy_quantize_row(const uint8_t *raw, uint32_t dtype, size_t base, uint32_t hd, uint8_t *fp8_row) {
    float amax = 0.0f;
    float scale;
    float inv;
    uint32_t d;
    for (d = 0u; d < hd; ++d) {
        const float val = fabsf(SpLoadElementF32(raw, dtype, base + d));
        if (val > amax) {
            amax = val;
        }
    }
    scale = (amax > 1.0e-12f ? amax : 1.0e-12f) / 448.0f;
    inv = 1.0f / scale;
    for (d = 0u; d < hd; ++d) {
        fp8_row[d] = SpF32ToFp8E4M3(SpLoadElementF32(raw, dtype, base + d) * inv);
    }
    return scale;
}

static bool hy_emit_engram_fp8(const HyPackCtx *ctx, uint32_t layer, const SpTensorMeta *te,
    const HyEngramBounds *b) {
    const uint32_t hd = ctx->cfg->engram_head_dim;
    const uint8_t *raw = SpTensorTypedRaw(ctx->ckpt, te, b->tot_rows * hd, false);
    uint8_t *fp8 = (uint8_t *)sp_pack_arena_take(ctx->ar, (size_t)b->loc_rows * hd * sizeof(uint8_t), false);
    float *sc = (float *)sp_pack_arena_take(ctx->ar, (size_t)b->loc_rows * sizeof(float), false);
    uint32_t sh_t[2] = { (uint32_t)b->loc_rows, hd };
    uint32_t sh_s[1] = { (uint32_t)b->loc_rows };
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint64_t r;
    bool ok = raw != 0 && fp8 != 0 && sc != 0;
    snprintf(dn, sizeof(dn), "layers.%u.engram_table", layer);
    snprintf(dsc, sizeof(dsc), "layers.%u.engram_table_scale", layer);
    for (r = 0u; ok && r < b->loc_rows; ++r) {
        sc[r] = hy_quantize_row(raw, te->dtype, (size_t)(b->row_start + r) * hd, hd,
            fp8 + (size_t)r * hd);
    }
    if (ok) {
        ok = SpWriterAppendEntry(ctx->writer, dn, "fp8", sh_t, 2u, fp8, (size_t)b->loc_rows * hd, false, 0.0f);
        ok = ok && SpWriterAppendEntry(ctx->writer, dsc, "f32", sh_s, 1u, sc,
            (size_t)b->loc_rows * sizeof(float), false, 0.0f);
    }
    sp_pack_arena_put(ctx->ar, fp8);
    sp_pack_arena_put(ctx->ar, sc);
    return ok;
}

static bool hy_emit_engram_kv(const HyPackCtx *ctx, uint32_t layer) {
    const uint32_t hid = ctx->cfg->hidden;
    const uint32_t hc = ctx->cfg->hc_mult;
    const uint32_t ew = 2u * ctx->cfg->engram_heads_per_order * ctx->cfg->engram_head_dim;
    uint32_t sh_kvw[2] = { (hc + 1u) * hid, ew };
    uint32_t sh_kvb[2] = { (hc + 1u) * hid, 0u };
    char sbuf[16][SP_NAME_CAP];
    const char *sptrs[16];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t h;
    bool ok;
    for (h = 0u; h < hc; ++h) {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.key_projs.%u.weight", ctx->pfx, layer, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(sbuf[hc], sizeof(sbuf[hc]), "%slayers.%u.engram_layer.value_proj.weight", ctx->pfx, layer);
    sptrs[hc] = sbuf[hc];
    snprintf(dn, sizeof(dn), "layers.%u.engram_kv_w", layer);
    ok = hy_emit_stacked(ctx, sptrs, hc + 1u, sh_kvw, dn);
    for (h = 0u; h < hc; ++h) {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.key_projs.%u.bias", ctx->pfx, layer, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(sbuf[hc], sizeof(sbuf[hc]), "%slayers.%u.engram_layer.value_proj.bias", ctx->pfx, layer);
    sptrs[hc] = sbuf[hc];
    snprintf(dn, sizeof(dn), "layers.%u.engram_kv_b", layer);
    return ok && hy_emit_stacked(ctx, sptrs, hc + 1u, sh_kvb, dn);
}

static bool hy_emit_engram_norms(const HyPackCtx *ctx, uint32_t layer) {
    const uint32_t hid = ctx->cfg->hidden;
    const uint32_t hc = ctx->cfg->hc_mult;
    uint32_t sh_nk[2] = { hc, hid };
    char sbuf[16][SP_NAME_CAP];
    const char *sptrs[16];
    char sn[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t h;
    bool ok;
    for (h = 0u; h < hc; ++h) {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.norm_key.%u.weight", ctx->pfx, layer, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(dn, sizeof(dn), "layers.%u.engram_norm_k", layer);
    ok = hy_emit_stacked(ctx, sptrs, hc, sh_nk, dn);
    for (h = 0u; h < hc; ++h) {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.norm_query.%u.weight", ctx->pfx, layer, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(dn, sizeof(dn), "layers.%u.engram_norm_q", layer);
    ok = ok && hy_emit_stacked(ctx, sptrs, hc, sh_nk, dn);
    snprintf(sn, sizeof(sn), "%slayers.%u.engram_layer.unified_pre_gamma", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.engram_pre_gamma", layer);
    ok = ok && SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, dn, hid, 1u, 0u, hid, true);
    for (h = 0u; h < hc; ++h) {
        snprintf(sbuf[h], sizeof(sbuf[h]), "%slayers.%u.engram_layer.unified_per_hc_scales.%u", ctx->pfx, layer, h);
        sptrs[h] = sbuf[h];
    }
    snprintf(dn, sizeof(dn), "layers.%u.engram_hc_scales", layer);
    return ok && hy_emit_stacked(ctx, sptrs, hc, sh_nk, dn);
}

static bool hy_emit_engram_meta(const HyPackCtx *ctx, uint32_t layer, uint32_t total_h,
    const int64_t mult[3], const HyEngramBounds *b) {
    uint32_t sh_m[1] = { 3u };
    uint32_t sh_h[1] = { total_h };
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const size_t hb = (size_t)total_h * sizeof(int64_t);
    snprintf(dn, sizeof(dn), "layers.%u.engram_mult", layer);
    bool ok = SpWriterAppendEntry(ctx->writer, dn, "i64", sh_m, 1u, mult, 3u * sizeof(int64_t), false, 0.0f);
    snprintf(dn, sizeof(dn), "layers.%u.engram_primes", layer);
    ok = ok && SpWriterAppendEntry(ctx->writer, dn, "i64", sh_h, 1u, b->primes, hb, false, 0.0f);
    snprintf(dn, sizeof(dn), "layers.%u.engram_offsets", layer);
    return ok && SpWriterAppendEntry(ctx->writer, dn, "i64", sh_h, 1u, b->offsets, hb, false, 0.0f);
}

static bool hy_emit_engram(const HyPackCtx *ctx, uint32_t layer, uint32_t eslot,
    uint64_t comp_vocab, uint32_t *out_rows) {
    const uint32_t total_h = 2u * ctx->cfg->engram_heads_per_order;
    const uint32_t loc_h = total_h / ctx->tp;
    const uint32_t h0 = ctx->rank * loc_h;
    const uint32_t hd = ctx->cfg->engram_head_dim;
    HyEngramBounds b;
    int64_t mult[3];
    uint32_t sh_hn[2] = { loc_h, hd };
    char sn[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char sbuf[16][SP_NAME_CAP];
    const char *sptrs[16];
    const SpTensorMeta *te;
    uint32_t h;
    bool ok;
    hy_draw_mults((uint64_t)ctx->cfg->engram_seed + 10007ULL * (uint64_t)(layer + 1u), comp_vocab, mult);
    hy_engram_bounds(ctx, eslot, &b);
    *out_rows = (uint32_t)b.loc_rows;
    snprintf(sn, sizeof(sn), "%slayers.%u.engram_layer.multi_head_embedding.embedding.weight", ctx->pfx, layer);
    te = SpR1Need(ctx->ckpt, sn);
    if (te == 0 || SpR1Elems(te) != b.tot_rows * hd) {
        return false;
    }
    if (ctx->cfg->engram_fp8) {
        ok = hy_emit_engram_fp8(ctx, layer, te, &b);
    }
    else {
        snprintf(dn, sizeof(dn), "layers.%u.engram_table", layer);
        ok = SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, dn,
            (uint32_t)b.tot_rows, hd, (uint32_t)b.row_start, (uint32_t)b.loc_rows, false);
    }
    ok = ok && hy_emit_engram_meta(ctx, layer, total_h, mult, &b);
    for (h = 0u; h < loc_h; ++h) {
        snprintf(sbuf[h], sizeof(sbuf[h]),
            "%slayers.%u.engram_layer.lookup_per_head_norms.%u.weight", ctx->pfx, layer, h0 + h);
        sptrs[h] = sbuf[h];
    }
    snprintf(dn, sizeof(dn), "layers.%u.engram_head_norms", layer);
    ok = ok && hy_emit_stacked(ctx, sptrs, loc_h, sh_hn, dn);
    return ok && hy_emit_engram_kv(ctx, layer) && hy_emit_engram_norms(ctx, layer);
}

static bool hy_emit_lookup(const HyPackCtx *ctx, uint32_t *out_pad_comp, uint64_t *out_comp_vocab) {
    char sn[SP_NAME_CAP];
    const SpTensorMeta *tm;
    const uint8_t *raw;
    uint32_t *tbl;
    uint32_t max_v = 0u;
    uint32_t sh[1] = { ctx->cfg->vocab };
    int32_t sv = 0;
    snprintf(sn, sizeof(sn), "%slayers.%u.engram_layer.lookup_table", ctx->pfx, ctx->cfg->engram_layers[0]);
    tm = SpR1Need(ctx->ckpt, sn);
    if (tm == 0 || tm->dtype != SP_DTYPE_I32) {
        return false;
    }
    const uint32_t n = (uint32_t)SpR1Elems(tm);
    if (n == 0u || n > ctx->cfg->vocab || ctx->cfg->engram_pad_id >= n ||
        (tm->data_end - tm->data_begin) != (uint64_t)n * sizeof(int32_t)) {
        return false;
    }
    raw = ctx->ckpt->shards[tm->shard_index].base + tm->data_begin;
    memcpy(&sv, raw + (size_t)ctx->cfg->engram_pad_id * sizeof(int32_t), sizeof(sv));
    const size_t tb = (size_t)ctx->cfg->vocab * sizeof(uint32_t);
    tbl = (sv >= 0) ? (uint32_t *)sp_pack_arena_take(ctx->ar, tb, false) : 0;
    if (tbl == 0) {
        return false;
    }
    const uint32_t pad_c = (uint32_t)sv;
    uint32_t i;
    for (i = 0u; i < n; ++i) {
        memcpy(&sv, raw + (size_t)i * sizeof(int32_t), sizeof(sv));
        if (sv < 0) {
            sp_pack_arena_put(ctx->ar, tbl);
            return false;
        }
        tbl[i] = (uint32_t)sv;
        if ((uint32_t)sv > max_v) {
            max_v = (uint32_t)sv;
        }
    }
    for (i = n; i < ctx->cfg->vocab; ++i) {
        tbl[i] = pad_c;
    }
    *out_pad_comp = pad_c;
    *out_comp_vocab = (uint64_t)max_v + 1u;
    const bool ok = SpWriterAppendEntry(ctx->writer, "engram_lookup_table", "u32", sh, 1u, tbl,
        (size_t)ctx->cfg->vocab * sizeof(uint32_t), false, 0.0f);
    sp_pack_arena_put(ctx->ar, tbl);
    return ok;
}

static bool hy_emit_head_tensors(const HyPackCtx *ctx) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t hid = cfg->hidden;
    const uint32_t vr = cfg->vocab / ctx->tp;
    const uint32_t res = cfg->hc_mult * hid;
    char sn[SP_NAME_CAP];
    bool ok;
    snprintf(sn, sizeof(sn), "%sembed_tokens.weight", ctx->pfx);
    ok = SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, "embed", cfg->vocab, hid, ctx->rank * vr, vr, false);
    snprintf(sn, sizeof(sn), "%snorm.weight", ctx->pfx);
    ok = ok && SpR1EmitF32(ctx->writer, ctx->ckpt, sn, "head_norm", hid, 0u, hid, 0u);
    ok = ok && SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, ctx->head_name, "head",
        cfg->vocab, hid, ctx->rank * vr, vr, false);
    snprintf(sn, sizeof(sn), "%shc_head.hc_head_fn", ctx->pfx);
    ok = ok && SpR1EmitF32(ctx->writer, ctx->ckpt, sn, "head_hc_fn", cfg->hc_mult * res, 0u, cfg->hc_mult * res, 0u);
    snprintf(sn, sizeof(sn), "%shc_head.hc_head_base", ctx->pfx);
    ok = ok && SpR1EmitF32(ctx->writer, ctx->ckpt, sn, "head_hc_base", cfg->hc_mult, 0u, cfg->hc_mult, 0u);
    snprintf(sn, sizeof(sn), "%shc_head.hc_head_scale", ctx->pfx);
    return ok && SpR1EmitF32(ctx->writer, ctx->ckpt, sn, "head_hc_scale", 1u, 0u, 1u, 0u);
}

static bool hy_emit_hc_block(const HyPackCtx *ctx, uint32_t layer, const char *src_tag, const char *dst_tag) {
    const uint32_t hc = ctx->cfg->hc_mult;
    const uint32_t res = hc * ctx->cfg->hidden;
    char sn[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok;
    snprintf(sn, sizeof(sn), "%slayers.%u.%s.hc_pre.hc_fn", ctx->pfx, layer, src_tag);
    snprintf(dn, sizeof(dn), "layers.%u.%s_hc_fn", layer, dst_tag);
    ok = SpR1EmitF32(ctx->writer, ctx->ckpt, sn, dn, 2u * hc * res, 0u, 2u * hc * res, 0u);
    snprintf(sn, sizeof(sn), "%slayers.%u.%s.hc_pre.hc_base", ctx->pfx, layer, src_tag);
    snprintf(dn, sizeof(dn), "layers.%u.%s_hc_base", layer, dst_tag);
    ok = ok && SpR1EmitF32(ctx->writer, ctx->ckpt, sn, dn, 2u * hc, 0u, 2u * hc, 0u);
    snprintf(sn, sizeof(sn), "%slayers.%u.%s.hc_pre.hc_scale", ctx->pfx, layer, src_tag);
    snprintf(dn, sizeof(dn), "layers.%u.%s_hc_scale", layer, dst_tag);
    return ok && SpR1EmitF32(ctx->writer, ctx->ckpt, sn, dn, 2u, 0u, 2u, 0u);
}

static bool hy_emit_layer_norms(const HyPackCtx *ctx, uint32_t layer) {
    const uint32_t hid = ctx->cfg->hidden;
    const char *mlp_norm_fmt = layer < ctx->cfg->dense_layers
        ? "%slayers.%u.mlp.post_fc2_norm.weight"
        : "%slayers.%u.mlp.combine_output_norm.weight";
    char sn[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok;
    snprintf(sn, sizeof(sn), "%slayers.%u.input_layernorm.weight", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.input_norm", layer);
    ok = SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, dn, hid, 1u, 0u, hid, true);
    snprintf(sn, sizeof(sn), "%slayers.%u.post_attention_layernorm.weight", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.post_norm", layer);
    ok = ok && SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, dn, hid, 1u, 0u, hid, true);
    snprintf(sn, sizeof(sn), "%slayers.%u.self_attn.post_proj_norm.weight", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.attn_post_norm", layer);
    ok = ok && SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, dn, hid, 1u, 0u, hid, true);
    snprintf(sn, sizeof(sn), mlp_norm_fmt, ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.mlp_post_norm", layer);
    return ok && SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, dn, hid, 1u, 0u, hid, true);
}

static bool hy_emit_attn_q(const HyPackCtx *ctx, uint32_t layer, uint32_t heads) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t hid = cfg->hidden;
    const uint32_t lh = heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    const uint32_t qk = cfg->qk_nope + cfg->qk_rope;
    char sn[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok;
    snprintf(sn, sizeof(sn), "%slayers.%u.self_attn.q_a_proj", ctx->pfx, layer);
    snprintf(d1, sizeof(d1), "layers.%u.q_a", layer);
    ok = SpGc4EmitLinear(ctx->writer, ctx->ckpt, sn, d1, cfg->q_lora, hid, 0u, cfg->q_lora, 0u, hid,
        hy_is_fp8(ctx->ckpt, sn));
    snprintf(sn, sizeof(sn), "%slayers.%u.self_attn.q_a_layernorm.weight", ctx->pfx, layer);
    snprintf(d1, sizeof(d1), "layers.%u.q_norm", layer);
    ok = ok && SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, d1, cfg->q_lora, 1u, 0u, cfg->q_lora, true);
    snprintf(sn, sizeof(sn), "%slayers.%u.self_attn.q_b_proj", ctx->pfx, layer);
    snprintf(d1, sizeof(d1), "layers.%u.q_b", layer);
    return ok && SpGc4EmitLinear(ctx->writer, ctx->ckpt, sn, d1, heads * qk, cfg->q_lora,
        h0 * qk, lh * qk, 0u, cfg->q_lora, hy_is_fp8(ctx->ckpt, sn));
}

static bool hy_emit_l_f32(const HyPackCtx *ctx, uint32_t layer, const char *s_sfx,
    const char *d_sfx, uint32_t n) {
    char sn[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "%slayers.%u.%s", ctx->pfx, layer, s_sfx);
    snprintf(dn, sizeof(dn), "layers.%u.%s", layer, d_sfx);
    return SpR1EmitF32(ctx->writer, ctx->ckpt, sn, dn, n, 0u, n, 0u);
}

static bool hy_emit_l_bf16(const HyPackCtx *ctx, uint32_t layer, const char *s_sfx,
    const char *d_sfx, const uint32_t dm[3]) {
    char sn[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "%slayers.%u.%s", ctx->pfx, layer, s_sfx);
    snprintf(dn, sizeof(dn), "layers.%u.%s", layer, d_sfx);
    return SpR1EmitBf16Rows(ctx->writer, ctx->ckpt, sn, dn, dm[0], dm[1], 0u, dm[0], dm[2] != 0u);
}

static bool hy_emit_l_lin(const HyPackCtx *ctx, uint32_t layer, const char *s_sfx,
    const char *d_sfx, const uint32_t dm[6]) {
    char sn[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "%slayers.%u.%s", ctx->pfx, layer, s_sfx);
    snprintf(dn, sizeof(dn), "layers.%u.%s", layer, d_sfx);
    return SpGc4EmitLinear(ctx->writer, ctx->ckpt, sn, dn, dm[0], dm[1], dm[2], dm[3], dm[4], dm[5],
        hy_is_fp8(ctx->ckpt, sn));
}

static bool hy_emit_layer_attn(const HyPackCtx *ctx, uint32_t layer, bool is_sparse) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t hid = cfg->hidden;
    const uint32_t heads = is_sparse ? cfg->heads : cfg->swa_heads;
    const uint32_t lh = heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    const uint32_t sl = cfg->kv_lora + cfg->qk_rope;
    const uint32_t kvn[3] = { cfg->kv_lora, 1u, 1u };
    char sn[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const uint32_t kva_d[6] = { sl, hid, 0u, sl, 0u, hid };
    const uint32_t gt_d[6] = { heads * cfg->v_dim, hid, h0 * cfg->v_dim, lh * cfg->v_dim, 0u, hid };
    const uint32_t out_d[6] = { hid, heads * cfg->v_dim, 0u, hid, h0 * cfg->v_dim, lh * cfg->v_dim };
    bool ok = hy_emit_attn_q(ctx, layer, heads) &&
        hy_emit_l_lin(ctx, layer, "self_attn.kv_a_proj_with_mqa", "kv_a", kva_d) &&
        hy_emit_l_bf16(ctx, layer, "self_attn.kv_a_layernorm.weight", "kv_norm", kvn);
    snprintf(sn, sizeof(sn), "%slayers.%u.self_attn.kv_b_proj", ctx->pfx, layer);
    snprintf(d1, sizeof(d1), "layers.%u.uk", layer);
    snprintf(d2, sizeof(d2), "layers.%u.uv", layer);
    ok = ok && SpE55EmitDsaKvB(ctx->writer, ctx->ckpt, sn, d1, d2, heads, h0, lh, cfg->qk_nope, cfg->v_dim,
        cfg->kv_lora);
    return ok && hy_emit_l_lin(ctx, layer, "self_attn.linear_gate", "gate", gt_d) &&
        hy_emit_l_lin(ctx, layer, "self_attn.o_proj", "out", out_d) &&
        hy_emit_l_f32(ctx, layer, "self_attn.learnable_sink_param", "sinks", heads);
}

static bool hy_emit_indexer(const HyPackCtx *ctx, uint32_t layer) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t hid = cfg->hidden;
    const uint32_t dim = cfg->idx_dim;
    const uint32_t qdim = cfg->idx_heads * dim;
    const uint32_t tn[3] = { dim, 1u, 1u };
    const uint32_t hw[3] = { cfg->idx_heads, hid, 0u };
    char sn[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sn, sizeof(sn), "%slayers.%u.self_attn.compressed_indexer.query_projection", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.index_q", layer);
    bool ok = SpGc4EmitLinear(ctx->writer, ctx->ckpt, sn, dn, qdim, cfg->q_lora, 0u, qdim, 0u, cfg->q_lora,
        hy_is_fp8(ctx->ckpt, sn));
    snprintf(sn, sizeof(sn), "%slayers.%u.self_attn.compressed_indexer.token_key_projection", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.index_k", layer);
    ok = ok && SpGc4EmitLinear(ctx->writer, ctx->ckpt, sn, dn, dim, hid, 0u, dim, 0u, hid, hy_is_fp8(ctx->ckpt, sn));
    return ok &&
        hy_emit_l_bf16(ctx, layer, "self_attn.compressed_indexer.token_key_norm.weight", "index_tok_norm", tn) &&
        hy_emit_l_f32(ctx, layer, "self_attn.compressed_indexer.key_norm.weight", "index_k_norm", dim) &&
        hy_emit_l_f32(ctx, layer, "self_attn.compressed_indexer.key_value_projection.weight",
            "index_k_val", dim * dim) &&
        hy_emit_l_f32(ctx, layer, "self_attn.compressed_indexer.key_gate_projection.weight",
            "index_k_gate", dim * dim) &&
        hy_emit_l_f32(ctx, layer, "self_attn.compressed_indexer.intra_group_ape", "index_ape", cfg->idx_kpool * dim) &&
        hy_emit_l_bf16(ctx, layer, "self_attn.compressed_indexer.head_weight_projection.weight",
            "index_weights", hw);
}

static bool hy_emit_dense_mlp(const HyPackCtx *ctx, uint32_t layer) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t ffn_rows = cfg->dense_inter / ctx->tp;
    char s1[SP_NAME_CAP];
    char s2[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok;
    snprintf(s1, sizeof(s1), "%slayers.%u.mlp.gate_proj.weight", ctx->pfx, layer);
    snprintf(s2, sizeof(s2), "%slayers.%u.mlp.up_proj.weight", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.ffn_gate_up", layer);
    ok = SpGc4EmitBf16GateUp(ctx->writer, ctx->ckpt, s1, s2, dn, cfg->dense_inter, cfg->hidden,
        ctx->rank * ffn_rows, ffn_rows);
    snprintf(s1, sizeof(s1), "%slayers.%u.mlp.down_proj.weight", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.ffn_down", layer);
    return ok && SpR1EmitBf16Cols(ctx->writer, ctx->ckpt, s1, dn, cfg->hidden, cfg->dense_inter,
        ctx->rank * ffn_rows, ffn_rows);
}

static bool hy_emit_moe_mlp(const HyPackCtx *ctx, uint32_t layer) {
    const HyCfg *cfg = ctx->cfg;
    const uint32_t sh_rows = cfg->moe_inter / ctx->tp;
    char s1[SP_NAME_CAP];
    char s2[SP_NAME_CAP];
    char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok;
    const uint32_t rt[3] = { cfg->experts, cfg->hidden, 0u };
    const uint32_t dp[3] = { cfg->moe_hidden, cfg->hidden, 0u };
    const uint32_t up[3] = { cfg->hidden, cfg->moe_hidden, 0u };
    ok = hy_emit_l_bf16(ctx, layer, "mlp.gate.weight", "router", rt) &&
        hy_emit_l_f32(ctx, layer, "mlp.gate.e_score_correction_bias", "router_bias", cfg->experts) &&
        hy_emit_l_bf16(ctx, layer, "mlp.routed_expert_down_proj.weight", "moe_down_proj", dp) &&
        hy_emit_l_bf16(ctx, layer, "mlp.routed_expert_up_proj.weight", "moe_up_proj", up);
    ok = ok && hy_emit_moe_experts(ctx, layer);
    snprintf(s1, sizeof(s1), "%slayers.%u.mlp.shared_experts.gate_proj.weight", ctx->pfx, layer);
    snprintf(s2, sizeof(s2), "%slayers.%u.mlp.shared_experts.up_proj.weight", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.shared_gate_up", layer);
    ok = ok && SpGc4EmitBf16GateUp(ctx->writer, ctx->ckpt, s1, s2, dn, cfg->moe_inter, cfg->hidden,
        ctx->rank * sh_rows, sh_rows);
    snprintf(s1, sizeof(s1), "%slayers.%u.mlp.shared_experts.down_proj.weight", ctx->pfx, layer);
    snprintf(dn, sizeof(dn), "layers.%u.shared_down", layer);
    return ok && SpR1EmitBf16Cols(ctx->writer, ctx->ckpt, s1, dn, cfg->hidden, cfg->moe_inter,
        ctx->rank * sh_rows, sh_rows);
}

static bool hy_emit_layer(const HyPackCtx *ctx, uint32_t layer, uint64_t comp_vocab, uint32_t erows[4]) {
    const bool is_sparse = layer == 0u || (layer % 4u) == 1u;
    uint32_t eslot = 4u;
    uint32_t k;
    bool ok;
    for (k = 0u; k < ctx->cfg->engram_layer_count; ++k) {
        if (ctx->cfg->engram_layers[k] == layer) {
            eslot = k;
        }
    }
    ok = hy_emit_hc_block(ctx, layer, "hc_attn_layer", "attn");
    ok = ok && hy_emit_hc_block(ctx, layer, "hc_mlp_layer", "mlp");
    ok = ok && hy_emit_layer_norms(ctx, layer);
    ok = ok && hy_emit_layer_attn(ctx, layer, is_sparse);
    if (ok && is_sparse) {
        ok = hy_emit_indexer(ctx, layer);
    }
    if (ok) {
        ok = layer < ctx->cfg->dense_layers ? hy_emit_dense_mlp(ctx, layer) : hy_emit_moe_mlp(ctx, layer);
    }
    if (ok && eslot < 4u) {
        ok = hy_emit_engram(ctx, layer, eslot, comp_vocab, &erows[eslot]);
    }
    return ok;
}

static bool hy_pack_rank(HyPackCtx *ctx, const char *out_dir, const char *pack_name) {
    SpRankWriter w;
    char meta[1024];
    const HyCfg *cfg = ctx->cfg;
    const char *codec = ctx->is_fp8 ? "fp8" : "bf16";
    const uint32_t loc_e = cfg->experts / ctx->tp;
    uint32_t pad_comp = 0u;
    uint32_t erows[4] = { 0u, 0u, 0u, 0u };
    uint64_t comp_vocab = 0u;
    uint32_t layer;
    bool ok;
    sp_pack_arena_reset(ctx->ar);
    char stem[256];
    snprintf(stem, sizeof(stem), "%s.%s", pack_name, codec);
    ctx->writer = &w;
    if (!sp_writer_open_sp(&w, out_dir, stem, ctx->tp, ctx->rank | 0x10000u)) {
        return false;
    }
    ok = hy_emit_head_tensors(ctx);
    if (ok && cfg->engram_layer_count > 0u) {
        ok = hy_emit_lookup(ctx, &pad_comp, &comp_vocab);
    }
    for (layer = 0u; ok && layer < cfg->layers; ++layer) {
        ok = hy_emit_layer(ctx, layer, comp_vocab, erows);
    }
    snprintf(meta, sizeof(meta),
        "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab_rows\":%u,\"experts\":%u,"
        "\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,\"ffn_rows\":%u,\"shared_rows\":%u,"
        "\"engram_pad_compressed\":%u,\"engram_table_rows_0\":%u,\"engram_table_rows_1\":%u,"
        "\"engram_table_rows_2\":%u,\"engram_table_rows_3\":%u}",
        ctx->tp, ctx->rank, cfg->hidden, cfg->layers, cfg->vocab / ctx->tp, cfg->experts, loc_e,
        ctx->rank * loc_e, cfg->top_k, cfg->dense_inter / ctx->tp, cfg->moe_inter / ctx->tp,
        pad_comp, erows[0], erows[1], erows[2], erows[3]);
    return sp_writer_close_sp(&w, ok, meta, ctx->is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16, codec);
}

static bool hy_parse_args(int32_t argc, char **argv, HyCliOpts *opts) {
    SpPackCliCommon c = { 0 };
    if (!sp_pack_parse_cli(argc, argv, "pack-hy4-flash", "hy4-flash", &c)) {
        return false;
    }
    opts->source_dir = c.source_dir;
    opts->out_dir = c.out_dir;
    opts->pack_name = c.pack_name;
    opts->tp = c.tp;
    opts->single_rank = c.rank;
    return true;
}

static bool hy_dims_aligned(const HyCfg *cfg, uint32_t tp) {
    if ((cfg->vocab % tp) != 0u || (cfg->heads % tp) != 0u || (cfg->swa_heads % tp) != 0u) {
        return false;
    }
    if ((cfg->dense_inter % tp) != 0u) {
        return false;
    }
    if (cfg->dense_layers < cfg->layers && ((cfg->moe_inter % tp) != 0u || (cfg->experts % tp) != 0u)) {
        return false;
    }
    if (cfg->engram_layer_count > 0u && ((2u * cfg->engram_heads_per_order) % tp) != 0u) {
        return false;
    }
    return true;
}

static int32_t SpPackHy4Flash(int32_t argc, char **argv) {
    SpPackArena ar;
    HyCliOpts opts;
    HyCfg cfg;
    SpCheckpoint ckpt;
    HyPackCtx ctx;
    char probe[SP_NAME_CAP];
    bool ok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    memset(&ctx, 0, sizeof(ctx));
    if (!hy_parse_args(argc, argv, &opts)) {
        fprintf(stderr,
            "usage: sparkpipe_pack pack-hy4-flash --source <dir> --out <dir> "
            "[--tp 1|2|4|8|16] [--rank R] [--name <prefix>]\n");
        return 2;
    }
    if (!hy_parse_cfg(opts.source_dir, &cfg)) {
        fprintf(stderr, "sparkpipe_pack pack-hy4-flash: could not parse %s/config.json\n", opts.source_dir);
        return 1;
    }
    if (!hy_dims_aligned(&cfg, opts.tp)) {
        fprintf(stderr, "sparkpipe_pack pack-hy4-flash: config dimensions do not divide evenly by tp=%u\n", opts.tp);
        return 1;
    }
    if (!SpCheckpointLoad(opts.source_dir, &ckpt) || !SpMakeDirs(opts.out_dir) ||
        !sp_pack_arena_init(&ar, 0u)) {
        sp_pack_arena_destroy(&ar);
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    ctx.ar = &ar;
    ctx.ckpt = &ckpt;
    ctx.cfg = &cfg;
    ctx.tp = opts.tp;
    ctx.pfx = "model.";
    if (SpFindTensor(&ckpt, "language_model.model.embed_tokens.weight") != 0) {
        ctx.pfx = "language_model.model.";
    } else if (SpFindTensor(&ckpt, "model.language_model.embed_tokens.weight") != 0) {
        ctx.pfx = "model.language_model.";
    }
    ctx.head_name = SpFindTensor(&ckpt, "language_model.lm_head.weight") != 0
        ? "language_model.lm_head.weight" : "lm_head.weight";
    snprintf(probe, sizeof(probe), "%slayers.%u.self_attn.q_b_proj", ctx.pfx, cfg.layers > 1u ? 1u : 0u);
    ctx.is_fp8 = hy_is_fp8(&ckpt, probe);
    const uint32_t r_beg = opts.single_rank >= 0 ? (uint32_t)opts.single_rank : 0u;
    const uint32_t r_end = opts.single_rank >= 0 ? (uint32_t)opts.single_rank + 1u : opts.tp;
    for (uint32_t r = r_beg; ok && r < r_end; ++r) {
        ctx.rank = r;
        ok = hy_pack_rank(&ctx, opts.out_dir, opts.pack_name);
    }
    sp_pack_arena_destroy(&ar);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

#define SpCmdPackHy4Flash SpPackHy4Flash
