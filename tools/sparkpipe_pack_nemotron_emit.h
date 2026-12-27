#ifndef SPARKPIPE_PACK_NEMOTRON_EMIT_H
#define SPARKPIPE_PACK_NEMOTRON_EMIT_H
#ifdef SP_PACK_HDR_SIZE

typedef struct NemNvfp4Src {
    const uint8_t *rw, *rs;
    float s2;
} NemNvfp4Src;

static bool NemLoadNvfp4(const SpCheckpoint *ckpt, const char *base,
    size_t w_bytes, size_t s_bytes, NemNvfp4Src *out)
{
    char ns[544], ng[544];
    const SpTensorMeta *tw = NemFindWeight(ckpt, base);
    snprintf(ns, sizeof(ns), "%s.weight_scale", base);
    const SpTensorMeta *ts = SpNemFind(ckpt, ns);
    snprintf(ng, sizeof(ng), "%s.weight_scale_2", base);
    const SpTensorMeta *tg = SpNemFindOpt(ckpt, ng);
    if (tg == 0) {
        snprintf(ng, sizeof(ng), "%s.weight_global_scale", base);
        tg = SpNemFind(ckpt, ng);
    }
    out->rw = (tw != 0 && tw->dtype == SP_DTYPE_U8) ? SpMm3Raw(ckpt, tw, w_bytes) : 0;
    out->rs = SpIsByteScaleTensor(ts) ? SpMm3Raw(ckpt, ts, s_bytes) : 0;
    out->s2 = 1.0f;
    if (out->rw == 0 || out->rs == 0 || tg == 0 || !SpLoadScalarF32(ckpt, tg, &out->s2))
        return false;
    if (strstr(tg->name, "weight_global_scale") != 0 && out->s2 != 0.0f)
        out->s2 = 1.0f / out->s2;
    return true;
}

static bool NemNvfp4Row(const NemLinEnv *env, const NemNvfp4Src *src,
    const char *dst_name, const char *ds, const NemShape *sh)
{
    if (sh->mode == 1u && (sh->rows % env->tp) != 0u)
        return false;
    uint32_t sr = sh->mode == 1u ? (sh->rows / env->tp) : sh->rows;
    size_t w_sz = (size_t)sr * (sh->cols / 2u), bs_sz = (size_t)sr * (sh->cols / 16u);
    size_t s_sz = sizeof(float) + bs_sz;
    env->scr->off = 0u;
    uint8_t *sb = NemSliceBuf(env->scr, s_sz, 1u);
    if (sb == 0)
        return false;
    memcpy(sb, &src->s2, sizeof(src->s2));
    uint32_t wsh[2] = { sr, sh->cols / 2u }, ssh[1] = { (uint32_t)s_sz };
    for (uint32_t r = 0u; r < env->tp; ++r) {
        uint32_t r0 = sh->mode == 1u ? r * sr : 0u;
        memcpy(sb + sizeof(float), src->rs + (size_t)r0 * (sh->cols / 16u), bs_sz);
        if (!SpWriterAppendEntry(&env->writers[r], dst_name, "nvfp4", wsh, 2u,
                src->rw + (size_t)r0 * (sh->cols / 2u), w_sz, false, 0.0f) ||
            !SpWriterAppendEntry(&env->writers[r], ds, "u8", ssh, 1u, sb, s_sz, false, 0.0f))
            return false;
    }
    return true;
}

static bool NemNvfp4Col(const NemLinEnv *env, const NemNvfp4Src *src,
    const char *dst_name, const char *ds, const NemShape *sh)
{
    uint32_t sc = sh->cols / env->tp;
    if ((sh->cols % env->tp) != 0u || (sc % 16u) != 0u)
        return false;
    size_t w_row = sc / 2u, s_row = sc / 16u;
    size_t w_sz = (size_t)sh->rows * w_row, s_sz = sizeof(float) + (size_t)sh->rows * s_row;
    env->scr->off = 0u;
    uint8_t *wb = NemSliceBuf(env->scr, w_sz, 1u), *sb = NemSliceBuf(env->scr, s_sz, 1u);
    if (wb == 0 || sb == 0)
        return false;
    memcpy(sb, &src->s2, sizeof(src->s2));
    uint32_t wsh[2] = { sh->rows, (uint32_t)w_row }, ssh[1] = { (uint32_t)s_sz };
    for (uint32_t r = 0u; r < env->tp; ++r) {
        for (uint32_t row = 0u; row < sh->rows; ++row) {
            memcpy(wb + row * w_row, src->rw + (size_t)row * (sh->cols / 2u) + r * w_row, w_row);
            memcpy(sb + sizeof(float) + row * s_row,
                src->rs + (size_t)row * (sh->cols / 16u) + r * s_row, s_row);
        }
        if (!SpWriterAppendEntry(&env->writers[r], dst_name, "nvfp4", wsh, 2u, wb, w_sz, false, 0.0f) ||
            !SpWriterAppendEntry(&env->writers[r], ds, "u8", ssh, 1u, sb, s_sz, false, 0.0f))
            return false;
    }
    return true;
}

static bool NemEmitNvfp4Lin(const NemLinEnv *env, const char *src_base,
    const char *dst_name, const NemShape *sh)
{
    if (env->tp == 0u || (sh->cols % 16u) != 0u || sh->mode > 2u || env->scr == 0)
        return false;
    NemNvfp4Src src;
    if (!NemLoadNvfp4(env->ckpt, src_base, (size_t)sh->rows * (sh->cols / 2u),
            (size_t)sh->rows * (sh->cols / 16u), &src))
        return false;
    char ds[192];
    snprintf(ds, sizeof(ds), "%s.scale", dst_name);
    return sh->mode <= 1u
        ? NemNvfp4Row(env, &src, dst_name, ds, sh)
        : NemNvfp4Col(env, &src, dst_name, ds, sh);
}

static bool NemEmitLinAuto(NemPackCtx *ctx, const char *src_base,
    const char *dst_name, const NemShape *sh)
{
    const SpTensorMeta *tw = NemFindWeight(&ctx->ckpt, src_base);
    if (tw == 0)
        return false;
    NemLinEnv env = { ctx->writers, &ctx->ckpt, &ctx->scr, ctx->tp, 0u };
    if (tw->dtype == SP_DTYPE_U8) {
        ctx->cfg.has_nvfp4 = true;
        return NemEmitNvfp4Lin(&env, src_base, dst_name, sh);
    }
    if (tw->dtype == SP_DTYPE_F8_E4M3) {
        ctx->cfg.has_fp8 = true;
        return NemEmitFp8Lin(&env, tw, src_base, dst_name, sh);
    }
    size_t dl = strlen(dst_name);
    bool is_gate = dl >= 8u && strcmp(dst_name + dl - 8u, "moe.gate") == 0;
    env.codec = (!is_gate && ctx->cfg.req_codec != 0u) ? ctx->cfg.req_codec : SPARK_WEIGHT_CODEC_BF16;
    NemMarkCodec(&ctx->cfg, env.codec);
    return NemEmitBf16(&env, tw, dst_name, sh);
}

static bool NemLinSfx(NemPackCtx *ctx, const char *pfx[2],
    const char *ssfx, const char *dsfx, const NemShape *sh)
{
    char sb[384], db[128];
    snprintf(sb, sizeof(sb), "%s%s", pfx[0], ssfx);
    snprintf(db, sizeof(db), "%s%s", pfx[1], dsfx);
    return NemEmitLinAuto(ctx, sb, db, sh);
}

static bool NemVecSfx(NemPackCtx *ctx, const char *pfx[2],
    const char *ssfx, const char *dsfx, uint64_t cnt_flags)
{
    char sb[384], db[128];
    uint32_t count = (uint32_t)(cnt_flags >> 4u), flags = (uint32_t)(cnt_flags & 15u);
    snprintf(sb, sizeof(sb), "%s%s", pfx[0], ssfx);
    snprintf(db, sizeof(db), "%s%s", pfx[1], dsfx);
    if ((flags & 4u) != 0u && SpNemFindOpt(&ctx->ckpt, sb) == 0)
        return true;
    return NemEmitVec(ctx, sb, db, count, flags);
}

static void NemCopyMambaSeg(const SpTensorMeta *tw, const uint8_t *raw,
    const uint32_t seg[5][2], uint32_t H, uint8_t *buf)
{
    bool is_fp8 = (tw->dtype == SP_DTYPE_F8_E4M3);
    size_t dst_off = 0u;
    for (uint32_t s = 0u; s < 5u; ++s) {
        size_t elems = (size_t)seg[s][1] * H, src_e = (size_t)seg[s][0] * H;
        if (is_fp8)
            memcpy(buf + dst_off, raw + src_e, elems);
        else
            NemToBf16(raw, tw->dtype, src_e, elems, (uint16_t *)(void *)buf + dst_off);
        dst_off += elems;
    }
}

static bool NemAppendMambaRank(NemPackCtx *ctx, uint32_t r, const char *names[2],
    const uint32_t dims[3], uint8_t *buf)
{
    uint32_t sh[2] = { dims[0], dims[1] };
    if (dims[2] != 0u) {
        float sc = 1.0f;
        char ds[192];
        snprintf(ds, sizeof(ds), "%s.scale", names[1]);
        return NemLoadScaleOpt(&ctx->ckpt, names[0], &sc) &&
            SpWriterAppendEntry(&ctx->writers[r], names[1], "fp8_e4m3", sh, 2u,
                buf, (size_t)dims[0] * dims[1], false, 0.0f) &&
            NemEmitFp8Scale(&ctx->writers[r], &ctx->scr, ds, sh, sc);
    }
    uint32_t qc = ctx->cfg.req_codec != 0u ? ctx->cfg.req_codec : SPARK_WEIGHT_CODEC_BF16;
    NemMarkCodec(&ctx->cfg, qc);
    return SpEmitQuantBf16(&ctx->writers[r], names[1], (void *)buf,
        1u, dims[0], dims[1], qc, true);
}

static bool NemMambaInLoop(NemPackCtx *ctx, const SpTensorMeta *tw,
    const uint8_t *raw, const char *names[2], uint8_t *buf)
{
    const SpNemCfg *c = &ctx->cfg;
    uint32_t tp = ctx->tp, mh = c->mamba_num_heads, ng = c->n_groups, ds_n = c->ssm_state_size;
    uint32_t d_in = mh * c->mamba_head_dim, l_mh = mh / tp, l_din = l_mh * c->mamba_head_dim;
    uint32_t l_ng = tp <= ng ? (ng / tp) : 1u, rep_g = tp <= ng ? 1u : (tp / ng);
    uint32_t loc_rows = 2u * l_din + 2u * l_ng * ds_n + l_mh;
    uint32_t dims[3] = { loc_rows, c->hidden, tw->dtype == SP_DTYPE_F8_E4M3 ? 1u : 0u };
    size_t base_off = ctx->scr.off;
    for (uint32_t r = 0u; r < tp; ++r) {
        uint32_t g0 = tp <= ng ? r * l_ng : r / rep_g;
        uint32_t seg[5][2] = {
            { r * l_din, l_din }, { d_in + r * l_din, l_din },
            { 2u * d_in + g0 * ds_n, l_ng * ds_n }, { 2u * d_in + ng * ds_n + g0 * ds_n, l_ng * ds_n },
            { 2u * d_in + 2u * ng * ds_n + r * l_mh, l_mh }
        };
        NemCopyMambaSeg(tw, raw, seg, c->hidden, buf);
        ctx->scr.off = base_off;
        if (!NemAppendMambaRank(ctx, r, names, dims, buf))
            return false;
    }
    return true;
}

static bool NemEmitMambaIn(NemPackCtx *ctx, const char *src_base, const char *dst_name)
{
    SpNemCfg *c = &ctx->cfg;
    uint32_t tp = ctx->tp, mh = c->mamba_num_heads, ng = c->n_groups, ds_n = c->ssm_state_size;
    char wkey[512];
    snprintf(wkey, sizeof(wkey), "%s.weight", src_base);
    const SpTensorMeta *tw = SpNemFind(&ctx->ckpt, wkey);
    if (tw == 0 || (mh % tp) != 0u || ((ng % tp) != 0u && (tp % ng) != 0u))
        return false;
    uint32_t d_in = mh * c->mamba_head_dim, l_mh = mh / tp, l_ng = tp <= ng ? (ng / tp) : 1u;
    uint32_t tot_r = 2u * d_in + 2u * ng * ds_n + mh;
    uint32_t loc_r = 2u * l_mh * c->mamba_head_dim + 2u * l_ng * ds_n + l_mh;
    bool is_fp8 = (tw->dtype == SP_DTYPE_F8_E4M3);
    if (is_fp8)
        c->has_fp8 = true;
    const uint8_t *raw = SpTensorTypedRaw(&ctx->ckpt, tw, (uint64_t)tot_r * c->hidden, true);
    ctx->scr.off = 0u;
    uint8_t *buf = NemSliceBuf(&ctx->scr, (size_t)loc_r * c->hidden, is_fp8 ? 1u : 2u);
    if (raw == 0 || buf == 0)
        return false;
    const char *names[2] = { src_base, dst_name };
    return NemMambaInLoop(ctx, tw, raw, names, buf);
}

static bool NemEmitMambaConv(NemPackCtx *ctx, const char *src_name,
    const char *dst_name, uint32_t width)
{
    const SpNemCfg *c = &ctx->cfg;
    uint32_t tp = ctx->tp, d_in = c->mamba_num_heads * c->mamba_head_dim;
    uint32_t ng = c->n_groups, ds_n = c->ssm_state_size;
    if ((d_in % tp) != 0u || ((ng % tp) != 0u && (tp % ng) != 0u))
        return false;
    uint32_t l_din = d_in / tp, l_ng = tp <= ng ? (ng / tp) : 1u, rep_g = tp <= ng ? 1u : (tp / ng);
    uint32_t tot_c = d_in + 2u * ng * ds_n, loc_c = l_din + 2u * l_ng * ds_n;
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpNeedFloatRaw(&ctx->ckpt, src_name, (uint64_t)tot_c * width, &tm);
    ctx->scr.off = 0u;
    uint16_t *buf = NemSliceBuf(&ctx->scr, (size_t)loc_c * width, sizeof(uint16_t));
    if (raw == 0 || buf == 0)
        return false;
    uint32_t sh[2] = { loc_c, width }, ndim = width > 1u ? 2u : 1u;
    for (uint32_t r = 0u; r < tp; ++r) {
        uint32_t g0 = tp <= ng ? r * l_ng : r / rep_g;
        uint32_t s0[3] = { r * l_din, d_in + g0 * ds_n, d_in + ng * ds_n + g0 * ds_n };
        uint32_t sc[3] = { l_din, l_ng * ds_n, l_ng * ds_n };
        size_t off = 0u;
        for (uint32_t seg = 0u; seg < 3u; ++seg) {
            NemToBf16(raw, tm->dtype, (size_t)s0[seg] * width, (size_t)sc[seg] * width, buf + off);
            off += (size_t)sc[seg] * width;
        }
        if (!SpWriterAppendEntry(&ctx->writers[r], dst_name, "bf16", sh, ndim,
                buf, (size_t)loc_c * width * sizeof(uint16_t), false, 0.0f))
            return false;
    }
    return true;
}

static bool NemEmitMoeNvfp4(NemPackCtx *ctx, const NemMoeSpec *ms,
    const char *dw, const char *ds)
{
    uint32_t local_e = ctx->cfg.n_routed_experts / ctx->tp;
    if ((ms->in_dim % 16u) != 0u)
        return false;
    size_t one_w = (size_t)ms->out_dim * (ms->in_dim / 2u), one_s = (size_t)ms->out_dim * (ms->in_dim / 16u);
    size_t tot_w = local_e * one_w, tot_s = local_e * (sizeof(float) + one_s);
    ctx->cfg.has_nvfp4 = true;
    ctx->scr.off = 0u;
    uint8_t *wb = NemSliceBuf(&ctx->scr, tot_w, 1u), *sb = NemSliceBuf(&ctx->scr, tot_s, 1u);
    if (wb == 0 || sb == 0)
        return false;
    uint32_t wsh[3] = { local_e, ms->out_dim, ms->in_dim / 2u }, ssh[1] = { (uint32_t)tot_s };
    char base[448];
    for (uint32_t r = 0u; r < ctx->tp; ++r) {
        for (uint32_t le = 0u; le < local_e; ++le) {
            NemNvfp4Src src;
            snprintf(base, sizeof(base), "%sexperts.%u.%s", ms->src_pfx, r * local_e + le, ms->proj_tag);
            if (!NemLoadNvfp4(&ctx->ckpt, base, one_w, one_s, &src))
                return false;
            memcpy(wb + le * one_w, src.rw, one_w);
            memcpy(sb + le * sizeof(float), &src.s2, sizeof(src.s2));
            memcpy(sb + local_e * sizeof(float) + le * one_s, src.rs, one_s);
        }
        if (!SpWriterAppendEntry(&ctx->writers[r], dw, "nvfp4", wsh, 3u, wb, tot_w, false, 0.0f) ||
            !SpWriterAppendEntry(&ctx->writers[r], ds, "u8", ssh, 1u, sb, tot_s, false, 0.0f))
            return false;
    }
    return true;
}

static bool NemEmitMoeFp8(NemPackCtx *ctx, const NemMoeSpec *ms,
    const char *dw, const char *ds)
{
    uint32_t local_e = ctx->cfg.n_routed_experts / ctx->tp;
    size_t one_w = (size_t)ms->out_dim * ms->in_dim, tot_w = local_e * one_w;
    ctx->cfg.has_fp8 = true;
    ctx->scr.off = 0u;
    uint8_t *wb = NemSliceBuf(&ctx->scr, tot_w, 1u);
    float *sb = NemSliceBuf(&ctx->scr, local_e, sizeof(float));
    if (wb == 0 || sb == 0)
        return false;
    uint32_t wsh[3] = { local_e, ms->out_dim, ms->in_dim }, ssh[1] = { local_e };
    char base[448], nw[544];
    for (uint32_t r = 0u; r < ctx->tp; ++r) {
        for (uint32_t le = 0u; le < local_e; ++le) {
            snprintf(base, sizeof(base), "%sexperts.%u.%s", ms->src_pfx, r * local_e + le, ms->proj_tag);
            snprintf(nw, sizeof(nw), "%s.weight", base);
            const SpTensorMeta *tw = SpNemFind(&ctx->ckpt, nw);
            const uint8_t *rw = (tw != 0 && tw->dtype == SP_DTYPE_F8_E4M3) ? SpMm3Raw(&ctx->ckpt, tw, one_w) : 0;
            if (rw == 0 || !NemLoadScaleOpt(&ctx->ckpt, base, &sb[le]))
                return false;
            memcpy(wb + le * one_w, rw, one_w);
        }
        size_t s_sz = local_e * sizeof(float);
        if (!SpWriterAppendEntry(&ctx->writers[r], dw, "fp8_e4m3", wsh, 3u, wb, tot_w, false, 0.0f) ||
            !SpWriterAppendEntry(&ctx->writers[r], ds, "f32", ssh, 1u, sb, s_sz, false, 0.0f))
            return false;
    }
    return true;
}

static bool NemEmitMoeBf16(NemPackCtx *ctx, const NemMoeSpec *ms, const char *dw)
{
    uint32_t local_e = ctx->cfg.n_routed_experts / ctx->tp;
    size_t one_e = (size_t)ms->out_dim * ms->in_dim, tot_e = local_e * one_e;
    uint32_t qc = ctx->cfg.req_codec != 0u ? ctx->cfg.req_codec : SPARK_WEIGHT_CODEC_BF16;
    ctx->scr.off = 0u;
    uint16_t *wb = NemSliceBuf(&ctx->scr, tot_e, sizeof(uint16_t));
    if (wb == 0)
        return false;
    NemMarkCodec(&ctx->cfg, qc);
    char nw[512];
    for (uint32_t r = 0u; r < ctx->tp; ++r) {
        for (uint32_t le = 0u; le < local_e; ++le) {
            const SpTensorMeta *tw = 0;
            snprintf(nw, sizeof(nw), "%sexperts.%u.%s.weight", ms->src_pfx, r * local_e + le, ms->proj_tag);
            const uint8_t *rw = SpNeedFloatRaw(&ctx->ckpt, nw, one_e, &tw);
            if (rw == 0)
                return false;
            NemToBf16(rw, tw->dtype, 0u, one_e, wb + le * one_e);
        }
        if (!SpEmitQuantBf16(&ctx->writers[r], dw, wb, local_e, ms->out_dim, ms->in_dim, qc, true))
            return false;
    }
    return true;
}

static bool NemEmitMoeGroup(NemPackCtx *ctx, const NemMoeSpec *ms)
{
    if ((ctx->cfg.n_routed_experts % ctx->tp) != 0u)
        return false;
    char probe[448], dw[192], ds[192];
    snprintf(probe, sizeof(probe), "%sexperts.0.%s", ms->src_pfx, ms->proj_tag);
    const SpTensorMeta *t0 = NemFindWeight(&ctx->ckpt, probe);
    if (t0 == 0)
        return false;
    snprintf(dw, sizeof(dw), "%s%s", ms->dst_pfx, ms->out_tag);
    snprintf(ds, sizeof(ds), "%s%s.scale", ms->dst_pfx, ms->out_tag);
    if (t0->dtype == SP_DTYPE_U8)
        return NemEmitMoeNvfp4(ctx, ms, dw, ds);
    if (t0->dtype == SP_DTYPE_F8_E4M3)
        return NemEmitMoeFp8(ctx, ms, dw, ds);
    return NemEmitMoeBf16(ctx, ms, dw);
}

static bool NemEmitMambaBlk(NemPackCtx *ctx, const char *mpfx, const char *dst_pfx)
{
    const SpNemCfg *c = &ctx->cfg;
    uint32_t d_in = c->mamba_num_heads * c->mamba_head_dim;
    uint64_t mh_f = ((uint64_t)c->mamba_num_heads << 4u) | 3u;
    const char *pfx[2] = { mpfx, dst_pfx };
    char sb[384], db[128];
    snprintf(sb, sizeof(sb), "%sin_proj", mpfx);
    snprintf(db, sizeof(db), "%smamba.in_proj", dst_pfx);
    if (!NemEmitMambaIn(ctx, sb, db))
        return false;
    snprintf(sb, sizeof(sb), "%sconv1d.weight", mpfx);
    snprintf(db, sizeof(db), "%smamba.conv_w", dst_pfx);
    if (!NemEmitMambaConv(ctx, sb, db, c->conv_kernel))
        return false;
    snprintf(sb, sizeof(sb), "%sconv1d.bias", mpfx);
    snprintf(db, sizeof(db), "%smamba.conv_b", dst_pfx);
    if (SpNemFindOpt(&ctx->ckpt, sb) != 0 && !NemEmitMambaConv(ctx, sb, db, 1u))
        return false;
    NemShape out_sh = { 2u, c->hidden, d_in, 0u };
    return NemVecSfx(ctx, pfx, "A_log", "mamba.a_log", mh_f) &&
        NemVecSfx(ctx, pfx, "D", "mamba.d", mh_f) &&
        NemVecSfx(ctx, pfx, "dt_bias", "mamba.dt_bias", mh_f) &&
        NemVecSfx(ctx, pfx, "norm.weight", "mamba.norm", ((uint64_t)d_in << 4u) | 1u) &&
        NemLinSfx(ctx, pfx, "out_proj", "mamba.out_proj", &out_sh);
}

static bool NemEmitMoeBlk(NemPackCtx *ctx, const char *mpfx, const char *dst_pfx)
{
    const SpNemCfg *c = &ctx->cfg;
    uint32_t H = c->hidden, edim = c->moe_latent_size != 0u ? c->moe_latent_size : H;
    const char *pfx[2] = { mpfx, dst_pfx };
    if (!NemLinSfx(ctx, pfx, "gate", "moe.gate", &(const NemShape){ 0u, c->n_routed_experts, H, 0u }) ||
        !NemVecSfx(ctx, pfx, "gate.e_score_correction_bias", "moe.router_bias",
            ((uint64_t)c->n_routed_experts << 4u) | 6u))
        return false;
    uint32_t L = c->moe_latent_size, S = c->share_inter;
    if (L != 0u && (!NemLinSfx(ctx, pfx, "fc1_latent_proj", "moe.fc1_latent", &(const NemShape){ 0u, L, H, 0u }) ||
            !NemLinSfx(ctx, pfx, "fc2_latent_proj", "moe.fc2_latent", &(const NemShape){ 0u, H, L, 0u })))
        return false;
    if (S != 0u &&
        (!NemLinSfx(ctx, pfx, "shared_experts.up_proj", "share.up_proj", &(const NemShape){ 1u, S, H, 0u }) ||
            !NemLinSfx(ctx, pfx, "shared_experts.down_proj", "share.down_proj", &(const NemShape){ 2u, H, S, 0u })))
        return false;
    return NemEmitMoeGroup(ctx, &(const NemMoeSpec){ mpfx, dst_pfx, "up_proj", "moe.up", c->moe_inter, edim }) &&
        NemEmitMoeGroup(ctx, &(const NemMoeSpec){ mpfx, dst_pfx, "down_proj", "moe.down", edim, c->moe_inter });
}

static bool NemEmitAttnBlk(NemPackCtx *ctx, const char *src_layer_pfx,
    const char *mpfx_in, const char *dst_pfx)
{
    const SpNemCfg *c = &ctx->cfg;
    uint32_t H = c->hidden, qw = c->num_attn_heads * c->head_dim, kvw = c->num_kv_heads * c->head_dim;
    char sb[384], mpfx[192];
    snprintf(sb, sizeof(sb), "%sq_proj.weight", mpfx_in);
    snprintf(mpfx, sizeof(mpfx), "%s", SpNemFindOpt(&ctx->ckpt, sb) != 0 ? mpfx_in : "");
    if (mpfx[0] == '\0')
        snprintf(mpfx, sizeof(mpfx), "%sself_attn.", src_layer_pfx);
    const char *pfx[2] = { mpfx, dst_pfx };
    NemShape kv_sh = { 3u, kvw, H, c->num_kv_heads };
    return NemLinSfx(ctx, pfx, "q_proj", "attn.q_proj", &(const NemShape){ 1u, qw, H, 0u }) &&
        NemLinSfx(ctx, pfx, "k_proj", "attn.k_proj", &kv_sh) &&
        NemLinSfx(ctx, pfx, "v_proj", "attn.v_proj", &kv_sh) &&
        NemLinSfx(ctx, pfx, "o_proj", "attn.o_proj", &(const NemShape){ 2u, H, qw, 0u });
}

static bool NemEmitBlock(NemPackCtx *ctx, const char *src_layer_pfx,
    const char *dst_pfx, uint8_t bt)
{
    const SpNemCfg *c = &ctx->cfg;
    uint32_t H = c->hidden;
    char sb[384], mpfx[192];
    snprintf(sb, sizeof(sb), "%snorm.weight", src_layer_pfx);
    const char *nsfx = SpNemFindOpt(&ctx->ckpt, sb) != 0 ? "norm.weight" : "input_layernorm.weight";
    const char *lpfx[2] = { src_layer_pfx, dst_pfx };
    if (!NemVecSfx(ctx, lpfx, nsfx, "norm", (uint64_t)H << 4u))
        return false;
    snprintf(mpfx, sizeof(mpfx), "%smixer.", src_layer_pfx);
    if (bt == 0u)
        return NemEmitMambaBlk(ctx, mpfx, dst_pfx);
    if (bt == 1u)
        return NemEmitAttnBlk(ctx, src_layer_pfx, mpfx, dst_pfx);
    if (bt == 2u) {
        snprintf(sb, sizeof(sb), "%sup_proj.weight", mpfx);
        if (SpNemFindOpt(&ctx->ckpt, sb) == 0)
            snprintf(mpfx, sizeof(mpfx), "%smlp.", src_layer_pfx);
        const char *pfx[2] = { mpfx, dst_pfx };
        return NemLinSfx(ctx, pfx, "up_proj", "mlp.up_proj", &(const NemShape){ 1u, c->dense_inter, H, 0u }) &&
            NemLinSfx(ctx, pfx, "down_proj", "mlp.down_proj", &(const NemShape){ 2u, H, c->dense_inter, 0u });
    }
    return NemEmitMoeBlk(ctx, mpfx, dst_pfx);
}

static bool NemEmitFp8Head(const NemLinEnv *env, const SpTensorMeta *tw, SpNemCfg *c)
{
    c->has_fp8 = true;
    float sc = 1.0f;
    bool shape_ok = tw->ndim == 2u && tw->shape[0] == c->vocab && tw->shape[1] == c->hidden;
    const uint8_t *raw = shape_ok ? SpTensorTypedRaw(env->ckpt, tw, (uint64_t)c->vocab * c->hidden, true) : 0;
    if (raw == 0 || !NemLoadScaleOpt(env->ckpt, c->head_base, &sc))
        return false;
    uint32_t sr = c->vocab / env->tp, sh[2] = { sr, c->hidden };
    size_t n_el = (size_t)sr * c->hidden;
    uint16_t sbuf[4096], *bf = n_el <= 4096u ? sbuf : 0;
    if (env->scr != 0) {
        env->scr->off = 0u;
        bf = NemSliceBuf(env->scr, n_el, sizeof(uint16_t));
    }
    if (bf == 0)
        return false;
    for (uint32_t r = 0u; r < env->tp; ++r) {
        const uint8_t *src = raw + r * n_el;
        for (size_t k = 0u; k < n_el; ++k)
            bf[k] = SpF32ToBf16(SpFp8E4M3ToF32(src[k]) * sc);
        if (!SpWriterAppendEntry(&env->writers[r], "head", "bf16", sh, 2u,
                bf, n_el * sizeof(uint16_t), false, 0.0f))
            return false;
    }
    return NemEmitFp8Lin(env, tw, c->head_base, "head_fp8", &(const NemShape){ 1u, c->vocab, c->hidden, 0u });
}

static bool NemEmitHeadCtx(SpRankWriter *writers, uint32_t tp,
    const SpCheckpoint *ckpt, SpNemCfg *c, NemScratch *scr)
{
    bool args_ok = writers != 0 && ckpt != 0 && c != 0;
    if (!args_ok || tp == 0u || (c->vocab % tp) != 0u)
        return false;
    NemLinEnv env = { writers, ckpt, scr, tp, SPARK_WEIGHT_CODEC_BF16 };
    NemShape hshape = { 1u, c->vocab, c->hidden, 0u };
    if (c->head_is_embed) {
        const SpTensorMeta *tw = SpNemFind(ckpt, c->embed_name);
        return tw != 0 && NemEmitBf16(&env, tw, "head", &hshape);
    }
    char wkey[SP_NAME_CAP];
    snprintf(wkey, sizeof(wkey), "%s.weight", c->head_base);
    const SpTensorMeta *tw = SpNemFind(ckpt, wkey);
    if (tw == 0)
        return false;
    return tw->dtype == SP_DTYPE_F8_E4M3 ? NemEmitFp8Head(&env, tw, c) : NemEmitBf16(&env, tw, "head", &hshape);
}

#define SpNemEmitHead(w, tp, ck, c) NemEmitHeadCtx((w), (tp), (ck), (c), 0)

static bool NemEmitMtpSub(NemPackCtx *ctx, uint32_t si)
{
    const SpNemCfg *c = &ctx->cfg;
    char spfx[160], dpfx[32];
    uint32_t lj = si % c->mtp_sublayers, H = c->hidden;
    snprintf(spfx, sizeof(spfx), "%s%u.", c->mtp_pfx, si);
    snprintf(dpfx, sizeof(dpfx), "mtp.%u.", si);
    const char *pfx[2] = { spfx, dpfx };
    if (lj == 0u) {
        if (!NemVecSfx(ctx, pfx, "enorm.weight", "enorm", (uint64_t)H << 4u) ||
            !NemVecSfx(ctx, pfx, "hnorm.weight", "hnorm", (uint64_t)H << 4u) ||
            !NemLinSfx(ctx, pfx, "eh_proj", "eh_proj", &(const NemShape){ 0u, H, 2u * H, 0u }))
            return false;
    }
    if (lj + 1u == c->mtp_sublayers &&
        !NemVecSfx(ctx, pfx, "final_layernorm.weight", "final_norm", ((uint64_t)H << 4u) | 4u))
        return false;
    return NemEmitBlock(ctx, spfx, dpfx, c->mtp_block_type[lj]);
}

static bool NemEmitMtp(NemPackCtx *ctx)
{
    const SpNemCfg *c = &ctx->cfg;
    if (c->mtp_layers > 0u && c->mtp_sublayers == 0u)
        return false;
    uint32_t phys = (c->mtp_use_repeated != 0u && c->mtp_layers > 0u)
        ? c->mtp_sublayers : (c->mtp_layers * c->mtp_sublayers);
    for (uint32_t si = 0u; si < phys; ++si) {
        if (!NemEmitMtpSub(ctx, si))
            return false;
    }
    return true;
}

static bool NemFinalizeRank(SpRankWriter *w, const SpNemCfg *c, uint32_t tp, uint32_t rank)
{
    char cfg[2560];
    uint32_t words = (c->layers + 15u) / 16u, mtp_w = 0u;
    size_t off = (size_t)snprintf(cfg, sizeof(cfg),
        "\"family\":\"nemotron_h\",\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,"
        "\"layers\":%u,\"vocab\":%u,\"mamba_num_heads\":%u,\"mamba_head_dim\":%u,"
        "\"ssm_state_size\":%u,\"n_groups\":%u,\"conv_kernel\":%u,"
        "\"num_attention_heads\":%u,\"num_key_value_heads\":%u,\"head_dim\":%u,"
        "\"use_rope\":%u,\"rotary_dim\":%u,\"intermediate_size\":%u,\"moe_latent_size\":%u,"
        "\"moe_intermediate_size\":%u,\"moe_shared_expert_intermediate_size\":%u,"
        "\"n_routed_experts\":%u,\"num_experts_per_tok\":%u,\"n_group\":%u,"
        "\"topk_group\":%u,\"norm_topk_prob\":%u,\"mtp_layers\":%u,\"mtp_sublayers\":%u,"
        "\"mtp_use_repeated_layer\":%u,\"eps_bits\":%u,\"rope_theta_bits\":%u,"
        "\"routed_scaling_bits\":%u,\"dt_min_bits\":%u,\"dt_max_bits\":%u,"
        "\"hybrid_override_pattern\":\"%s\",\"mtp_hybrid_override_pattern\":\"%s\"",
        tp, rank, c->hidden, c->layers, c->vocab,
        c->mamba_num_heads, c->mamba_head_dim, c->ssm_state_size, c->n_groups, c->conv_kernel,
        c->num_attn_heads, c->num_kv_heads, c->head_dim, c->use_rope, c->rotary_dim,
        c->dense_inter, c->moe_latent_size, c->moe_inter, c->share_inter,
        c->n_routed_experts, c->top_k, c->n_group, c->topk_group, c->norm_topk_prob,
        c->mtp_layers, c->mtp_sublayers, c->mtp_use_repeated,
        SpReadU32Bits(c->eps), SpReadU32Bits(c->rope_theta), SpReadU32Bits(c->routed_scaling),
        SpReadU32Bits(c->dt_min), SpReadU32Bits(c->dt_max), c->pattern, c->mtp_pattern);
    for (uint32_t wi = 0u; wi < words && off + 64u < sizeof(cfg); ++wi) {
        uint32_t wv = 0u;
        for (uint32_t b = 0u; b < 16u && wi * 16u + b < c->layers; ++b)
            wv |= ((uint32_t)(c->block_type[wi * 16u + b] & 3u)) << (b * 2u);
        off += (size_t)snprintf(cfg + off, sizeof(cfg) - off, ",\"layer_types_%u\":%u", wi, wv);
    }
    for (uint32_t j = 0u; j < c->mtp_sublayers; ++j)
        mtp_w |= ((uint32_t)(c->mtp_block_type[j] & 3u)) << (j * 2u);
    off += (size_t)snprintf(cfg + off, sizeof(cfg) - off, ",\"mtp_types_0\":%u", mtp_w);
    const char *ct = c->has_fp8 ? "fp8_e4m3" : "bf16";
    if (c->has_nvfp4)
        ct = c->has_fp8 ? "fp8_nvfp4" : "nvfp4";
    return off + 16u < sizeof(cfg) && SpWriterFinalizeJson(w, cfg, ct);
}

static void nem_ctx_destroy(NemPackCtx *ctx, bool ok)
{
    if (ctx->writers != 0) {
        for (uint32_t r = 0u; r < ctx->tp; ++r) {
            if (!ctx->writers[r].skip && !ok)
                SpWriterCleanupPayload(&ctx->writers[r]);
            sp_writer_destroy(&ctx->writers[r]);
        }
        free(ctx->writers);
        ctx->writers = 0;
    }
    free(ctx->scr.base);
    ctx->scr.base = 0;
    ctx->scr.cap = 0u;
    if (ctx->ckpt_loaded) {
        SpCheckpointDestroy(&ctx->ckpt);
        ctx->ckpt_loaded = false;
    }
}

static bool nem_ctx_init(NemPackCtx *ctx, const SpPackCliCommon *cli)
{
    if (ctx->tp == 0u || (ctx->cfg.vocab % ctx->tp) != 0u || !SpCheckpointLoad(cli->source_dir, &ctx->ckpt))
        return false;
    ctx->ckpt_loaded = true;
    bool mtp_bad = ctx->cfg.mtp_layers > 0u && ctx->cfg.mtp_sublayers == 0u;
    if (!NemDiscoverPrefixes(&ctx->ckpt, &ctx->cfg) || mtp_bad || !SpMakeDirs(cli->out_dir)) {
        nem_ctx_destroy(ctx, false);
        return false;
    }
    ctx->writers = calloc(ctx->tp, sizeof(*ctx->writers));
    ctx->scr.cap = NemScratchCap(&ctx->cfg, ctx->tp);
    ctx->scr.base = malloc(ctx->scr.cap);
    if (ctx->writers == 0 || ctx->scr.base == 0) {
        nem_ctx_destroy(ctx, false);
        return false;
    }
    for (uint32_t r = 0u; r < ctx->tp; ++r) {
        ctx->writers[r].rank = r;
        if (ctx->only_rank >= 0 && r != (uint32_t)ctx->only_rank) {
            ctx->writers[r].skip = true;
            continue;
        }
        snprintf(ctx->writers[r].final_path, sizeof(ctx->writers[r].final_path),
            "%s/%s.tp%u.rank%02u.pack", cli->out_dir, cli->pack_name, ctx->tp, r);
        snprintf(ctx->writers[r].payload_path, sizeof(ctx->writers[r].payload_path),
            "%s.payload", ctx->writers[r].final_path);
        ctx->writers[r].payload_fp = fopen(ctx->writers[r].payload_path, "wb");
        if (ctx->writers[r].payload_fp == 0) {
            nem_ctx_destroy(ctx, false);
            return false;
        }
    }
    return true;
}

static int32_t NemExecutePack(const SpPackCliCommon *cli, uint32_t req_codec)
{
    NemPackCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.tp = cli->tp;
    ctx.only_rank = cli->rank;
    if (!SpNemLoadConfig(cli->source_dir, &ctx.cfg))
        return 1;
    ctx.cfg.req_codec = req_codec;
    if (!nem_ctx_init(&ctx, cli))
        return 1;
    const SpTensorMeta *te = SpNemFind(&ctx.ckpt, ctx.cfg.embed_name);
    NemLinEnv bf_env = { ctx.writers, &ctx.ckpt, &ctx.scr, ctx.tp, SPARK_WEIGHT_CODEC_BF16 };
    bool ok = te != 0 && NemEmitBf16(&bf_env, te, "embed", &(const NemShape){ 1u, ctx.cfg.vocab, ctx.cfg.hidden, 0u });
    ok = ok && NemEmitHeadCtx(ctx.writers, ctx.tp, &ctx.ckpt, &ctx.cfg, &ctx.scr);
    ok = ok && NemEmitVec(&ctx, ctx.cfg.norm_f_name, "head_norm", ctx.cfg.hidden, 0u);
    for (uint32_t l = 0u; ok && l < ctx.cfg.layers; ++l) {
        char spfx[160], dpfx[32];
        snprintf(spfx, sizeof(spfx), "%slayers.%u.", ctx.cfg.b_pfx, l);
        snprintf(dpfx, sizeof(dpfx), "layers.%u.", l);
        ok = NemEmitBlock(&ctx, spfx, dpfx, ctx.cfg.block_type[l]);
    }
    if (ok && ctx.cfg.mtp_layers > 0u)
        ok = NemEmitMtp(&ctx);
    for (uint32_t r = 0u; ok && r < ctx.tp; ++r) {
        if (ctx.writers[r].skip)
            continue;
        ok = NemFinalizeRank(&ctx.writers[r], &ctx.cfg, ctx.tp, r);
        if (ok)
            printf("WROTE %s tensors=%zu\n", ctx.writers[r].final_path, ctx.writers[r].entry_count);
    }
    nem_ctx_destroy(&ctx, ok);
    return ok ? 0 : 1;
}

static int32_t SpCmdPackNemotron(int32_t argc, char **argv)
{
    SpPackCliCommon cli = { .dtype = "auto" };
    uint32_t req_codec = 0u;
    bool has_tp = false;
    for (int32_t i = 0; i < argc; i += 2)
        has_tp = has_tp || strcmp(argv[i], "--tp") == 0;
    if (!sp_pack_parse_cli(argc, argv, "pack-nemotron", "nemotron_h", &cli) ||
        !SpParseDtypeFlag(cli.dtype, &req_codec, true))
        return 2;
    if (!has_tp)
        cli.tp = 1u;
    return NemExecutePack(&cli, req_codec);
}

static int32_t SpPackNemotronRun(const char *source_dir, const char *out_dir,
    const char *pack_name, uint32_t tp, int32_t only_rank)
{
    SpPackCliCommon cli = { source_dir, out_dir, pack_name, "auto", tp, only_rank };
    return NemExecutePack(&cli, 0u);
}

#endif
#endif
