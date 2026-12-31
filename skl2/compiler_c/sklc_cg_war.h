#pragma once

typedef struct SmemWarCtx {
    sk_kcp kc;
    OpCfg g;
    size_t ns, nb0, nbz;
    int64_t bspan;
    uint8_t *bhdr, *bhas_bar, *rch;
    sk_u64p bwr_m;
    uint32_t (*in_kz)[320];
    uint32_t (*in_mn)[320];
    uint32_t (*in_mx)[320];
    int8_t (*in_pv)[8];
    uint8_t (*in_wr)[64];
    uint8_t *tbar, *hbar;
    int32_t (*in_r3)[64];
    int32_t (*in_sw)[64];
    SmemRd (*in_rd)[4][64];
    SmemRd (*in_swr)[64];
} SmemWarCtx;
typedef const SmemWarCtx *sk_csmemwarctx_p;
typedef SmemWarCtx *sk_smemwarctx_p;

typedef struct SmemWarLocal {
    uint8_t wr[64];
    int32_t r3[64], rsw[64];
    SmemRd rd[4][64];
    SmemRd swr[64];
    uint32_t kz[320], mn[320], mx[320];
    int8_t pv[8];
} SmemWarLocal;
typedef const SmemWarLocal *sk_csmemwarlocal_p;

typedef struct SmemEdgeFlag {
    size_t nst;
    int32_t back, clr, fpp;
} SmemEdgeFlag;
typedef const SmemEdgeFlag *sk_csmemedgeflag_p;

static void war_ctx_free(sk_smemwarctx_p c) {
    skl2_xfree(c->bwr_m);
    skl2_xfree(c->rch);
    skl2_xfree(c->bhas_bar);
    skl2_xfree(c->bhdr);
    skl2_xfree(c->in_pv);
    skl2_xfree(c->in_mx);
    skl2_xfree(c->in_mn);
    skl2_xfree(c->in_kz);
    skl2_xfree(c->hbar);
    skl2_xfree(c->tbar);
    skl2_xfree(c->in_swr);
    skl2_xfree(c->in_rd);
    skl2_xfree(c->in_sw);
    skl2_xfree(c->in_r3);
    skl2_xfree(c->in_wr);
    op_cfg_free(&c->g);
}

static void war_ctx_alloc_smem(sk_smemwarctx_p c) {
    size_t nbz_ = c->nbz;
    c->in_wr = skl2_xcalloc(nbz_, sizeof *c->in_wr);
    c->tbar = SK_Z1(c->nb0);
    c->hbar = SK_Z1(c->nb0);
    c->in_r3 = skl2_xmalloc(nbz_ * sizeof *c->in_r3);
    c->in_sw = skl2_xmalloc(nbz_ * sizeof *c->in_sw);
    memset(c->in_r3, 0xFF, nbz_ * sizeof *c->in_r3);
    memset(c->in_sw, 0xFF, nbz_ * sizeof *c->in_sw);
    c->in_rd = (SmemRd (*)[4][64])skl2_xcalloc(nbz_, sizeof *c->in_rd);
    c->in_swr = skl2_xcalloc(nbz_, sizeof *c->in_swr);
}

static void war_ctx_init(sk_smemwarctx_p c, sk_kcp kc) {
    memset(c, 0, sizeof *c);
    if (kc->smem.len > 63u)
        SKL2_CFAIL(kc, "E_COMPLEXITY", kc->kdef->line,
            "shared symbol count %zu exceeds 63", kc->smem.len);
    c->kc = kc;
    c->ns = kc->smem.len;
    c->nb0 = 1u;
    c->nbz = 3u;
    c->bspan = (int64_t)kc->kdef->block * (int64_t)4;
    op_cfg_build(kc->ops, kc->op_len, &c->g);
    if (c->g.nb > 0u) {
        c->nb0 = c->g.nb;
        c->nbz = c->g.nb * 3u;
    }
    c->bhdr = SK_Z1(c->nb0);
    c->bhas_bar = SK_Z1(c->nb0);
    c->rch = SK_Z1(c->nbz);
    c->bwr_m = SK_ZNEW(c->nb0, uint64_t);
    c->rch[0] = 1u;
    c->in_kz = skl2_xmalloc(c->nbz * sizeof *c->in_kz);
    c->in_mn = skl2_xmalloc(c->nbz * sizeof *c->in_mn);
    c->in_mx = skl2_xcalloc(c->nbz, sizeof *c->in_mx);
    c->in_pv = skl2_xmalloc(c->nbz * sizeof *c->in_pv);
    memset(c->in_kz, 0xFF, c->nbz * sizeof *c->in_kz);
    memset(c->in_mn, 0xFF, c->nbz * sizeof *c->in_mn);
    memset(c->in_pv, -2, c->nbz * sizeof *c->in_pv);
    memset(c->in_pv[0], -1, sizeof c->in_pv[0]);
    war_ctx_alloc_smem(c);
}

static size_t war_next_phase(sk_csmemwarctx_p c, size_t b, size_t sb, size_t ph) {
    if (!c->bhdr[sb])
        return ph;
    if (b < sb)
        return 0u;
    return (ph + 1u) % 3u;
}

static void war_mark_back_hdr(sk_smemwarctx_p c, size_t b, size_t sb) {
    size_t m;
    for (m = sb; m <= b; ++m) {
        if (c->bhas_bar[m]) {
            c->bhdr[sb] = 1u;
            break;
        }
    }
}

static void war_scan_block(sk_smemwarctx_p c, size_t b) {
    size_t i;
    int32_t k;
    for (i = c->g.blk_s[b]; i < c->g.blk_e[b]; ++i) {
        sk_copp op = c->kc->ops[i];
        uint32_t sym = (op->f >> 2u) & 63u;
        int32_t st_ld = op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32,
            is_st = op->kind == OP_STS || st_ld || op->kind == OP_UTMALDG_2D;
        if (op->kind == OP_BAR_SYNC || op->kind == OP_UCGABAR_WAIT)
            c->bhas_bar[b] = 1u;
        if (is_st && sym > 0u && sym <= c->ns)
            c->bwr_m[b] |= 1ull << (sym - 1u);
    }
    c->tbar[b] = (uint8_t)is_tail_bar_latch(c->kc, &c->g, b);
    c->hbar[b] = (uint8_t)is_head_bar_hdr(c->kc, &c->g, b);
    for (k = 0; k < 2; ++k) {
        int32_t succ = c->g.succ[b][k];
        if (succ >= 0 && (size_t)succ <= b)
            war_mark_back_hdr(c, b, (size_t)succ);
    }
}

static int32_t war_merge_range(sk_u32p d_mn, sk_u32p d_mx, uint32_t s_mn, uint32_t s_mx, int32_t back) {
    int32_t init = *d_mn > *d_mx;
    uint32_t n_mn = *d_mn;
    uint32_t n_mx = *d_mx;
    if (s_mn > s_mx)
        return 0;
    if (!init && s_mn >= *d_mn && s_mx <= *d_mx)
        return 0;
    if (init) {
        *d_mn = s_mn;
        *d_mx = s_mx;
        return 1;
    }
    if (s_mn < *d_mn)
        n_mn = back ? 0u : s_mn;
    if (s_mx > *d_mx)
        n_mx = back ? ~0u : s_mx;
    *d_mn = n_mn;
    *d_mx = n_mx;
    return 1;
}

static int32_t war_merge_reg(sk_smemwarctx_p c, size_t nst, sk_csmemwarlocal_p loc, int32_t back) {
    int32_t chg = 0;
    size_t p, r;
    if (!c->rch[nst]) {
        c->rch[nst] = 1u;
        chg = 1;
    }
    for (p = 0u; p < 8u; ++p) {
        int8_t cur = c->in_pv[nst][p], eq_val = cur == loc->pv[p] ? loc->pv[p] : -1,
            np = cur == -2 ? loc->pv[p] : eq_val;
        if (np != cur) {
            c->in_pv[nst][p] = np;
            chg = 1;
        }
    }
    for (r = 0u; r < 319u; ++r) {
        if (r == 255u)
            continue;
        if ((c->in_kz[nst][r] & loc->kz[r]) != c->in_kz[nst][r]) {
            c->in_kz[nst][r] &= loc->kz[r];
            chg = 1;
        }
        if (war_merge_range(&c->in_mn[nst][r], &c->in_mx[nst][r], loc->mn[r], loc->mx[r], back))
            chg = 1;
    }
    return chg;
}

static int32_t war_step_const_blk(sk_smemwarctx_p c, size_t b, size_t ph) {
    size_t st = b * 3u + ph;
    SmemWarLocal loc;
    int32_t chg = 0, k;
    size_t i;
    if (!c->rch[st])
        return 0;
    memcpy(loc.kz, c->in_kz[st], sizeof loc.kz);
    memcpy(loc.mn, c->in_mn[st], sizeof loc.mn);
    memcpy(loc.mx, c->in_mx[st], sizeof loc.mx);
    memcpy(loc.pv, c->in_pv[st], sizeof loc.pv);
    for (i = c->g.blk_s[b]; i < c->g.blk_e[b]; ++i)
        war_step_op_state(c->kc->ops[i], loc.kz, loc.mn, loc.mx, loc.pv, c->kc->kdef->block);
    for (k = 0; k < 2; ++k) {
        if (c->g.succ[b][k] >= 0) {
            size_t sb = (size_t)c->g.succ[b][k], nph = war_next_phase(c, b, sb, ph);
            if (war_merge_reg(c, sb * 3u + nph, &loc, (sb <= b)))
                chg = 1;
        }
    }
    return chg;
}



static int32_t war_copy_rd_list(SmemRd *dst, const SmemRd *src, int32_t fpp) {
    int32_t chg = 0;
    uint8_t j;
    for (j = 0u; j < src->n; ++j) {
        uint8_t pp_ = src->pp[j], pp = (fpp && pp_) ? SK_U8(pp_ ^ 1u) : (pp_);
        if (smem_rd_add(dst, src->lo[j], src->hi[j], pp))
            chg = 1;
    }
    return chg;
}

static int32_t war_merge_swiz(sk_smemwarctx_p c, sk_csmemwarlocal_p loc, sk_csmemedgeflag_p ef, size_t s) {
    size_t nst_ = ef->nst;
    int32_t nsw = ef->clr ? -1 : loc->rsw[s], chg = 0;
    if (nsw != -1 && c->in_sw[nst_][s] != nsw) {
        if (c->in_sw[nst_][s] == -1 && nsw > 0) {
            c->in_sw[nst_][s] = nsw;
            return 1;
        }
        chg |= war_copy_rd_list(&c->in_rd[nst_][0][s], &c->in_swr[nst_][s], 0);
        if (!ef->clr)
            chg |= war_copy_rd_list(&c->in_rd[nst_][0][s], &loc->swr[s], ef->fpp);
        c->in_swr[nst_][s].n = 0u;
        if (c->in_sw[nst_][s] != -2) {
            c->in_sw[nst_][s] = -2;
            chg = 1;
        }
        return chg;
    }
    if (!ef->clr && nsw > 0)
        chg |= war_copy_rd_list(&c->in_swr[nst_][s], &loc->swr[s], ef->fpp);
    return chg;
}

static int32_t war_merge_stride(sk_smemwarctx_p c, sk_csmemwarlocal_p loc, sk_csmemedgeflag_p ef, size_t s) {
    size_t nst_ = ef->nst;
    int32_t back_tsh = ef->back && (loc->r3[s] & 0x1000000) != 0, keep_r3 = back_tsh ? -2 : loc->r3[s],
        n3 = ef->clr ? -1 : keep_r3, chg = 0;
    if (n3 == -1 || c->in_r3[nst_][s] == n3)
        return 0;
    if (c->in_r3[nst_][s] == -1 && n3 >= 0) {
        c->in_r3[nst_][s] = n3;
        return 1;
    }
    chg |= war_copy_rd_list(&c->in_rd[nst_][0][s], &c->in_rd[nst_][3][s], 0);
    if (!ef->clr)
        chg |= war_copy_rd_list(&c->in_rd[nst_][0][s], &loc->rd[3][s], ef->fpp);
    c->in_rd[nst_][3][s].n = 0u;
    if (c->in_r3[nst_][s] != -2) {
        c->in_r3[nst_][s] = -2;
        chg = 1;
    }
    return chg;
}

static int32_t war_merge_reads(sk_smemwarctx_p c, sk_csmemwarlocal_p loc, sk_csmemedgeflag_p ef, size_t s) {
    size_t nst_ = ef->nst;
    uint8_t nw = ef->clr && loc->wr[s] ? 2u : loc->wr[s];
    int32_t chg = 0, m;
    if (nw > c->in_wr[nst_][s]) {
        c->in_wr[nst_][s] = nw;
        chg = 1;
    }
    if (ef->clr)
        return chg;
    for (m = 0; m < 4; ++m) {
        if (m == 3 && c->in_r3[nst_][s] == -2)
            continue;
        chg |= war_copy_rd_list(&c->in_rd[nst_][m][s], &loc->rd[m][s], ef->fpp);
    }
    return chg;
}

static int32_t war_prop_smem_edge(sk_smemwarctx_p c, sk_csmemwarlocal_p loc, size_t b, size_t sb, size_t ph) {
    SmemEdgeFlag ef;
    uint64_t lwm = 0ull;
    int32_t chg = 0;
    size_t s;
    ef.nst = sb * 3u + war_next_phase(c, b, sb, ph);
    ef.back = sb <= b;
    ef.clr = (c->tbar[b] || c->hbar[sb]) && ef.back;
    if (ef.back) {
        size_t m;
        for (m = sb; m <= b; ++m)
            lwm |= c->bwr_m[m];
    }
    for (s = 0u; s < c->ns; ++s) {
        ef.fpp = ef.back && ((lwm & (1ull << s)) != 0ull);
        chg |= war_merge_swiz(c, loc, &ef, s);
        chg |= war_merge_stride(c, loc, &ef, s);
        chg |= war_merge_reads(c, loc, &ef, s);
    }
    return chg;
}

static int32_t war_op_mode(sk_csmemwarctx_p c, sk_copp op, uint32_t sym, uint32_t tsh) {
    int64_t se_off = 0;
    if (sym > 0u && sym <= c->ns) {
        const SmemEntry *se = SK_MG(c->kc->smem, c->kc->smem.order[sym - 1u]);
        se_off = (int64_t)se->offset;
    }
    if (tsh >= 2u)
        return 0x1000000 | (int32_t)tsh;
    return ((int32_t)(((((int64_t)op->offset - se_off) % c->bspan) + c->bspan) % c->bspan));
}

static void war_step_bar(sk_csmemwarctx_p c, SmemWarLocal *loc) {
    size_t s;
    for (s = 0u; s < c->ns; ++s) {
        if (loc->wr[s])
            loc->wr[s] = 2u;
        loc->rd[0][s].n = 0u;
        loc->rd[1][s].n = 0u;
        loc->rd[2][s].n = 0u;
        loc->rd[3][s].n = 0u;
        loc->swr[s].n = 0u;
        loc->r3[s] = -1;
        loc->rsw[s] = -1;
    }
}

static void war_record_swiz_load(SmemWarLocal *loc, size_t s, uint32_t sw, sk_cu32 span[2], uint8_t pp) {
    sk_i32p rsw_ = loc->rsw;
    if (rsw_[s] == -1 || rsw_[s] == (int32_t)sw) {
        rsw_[s] = (int32_t)sw;
        smem_rd_add(&loc->swr[s], span[0], span[1], pp);
        return;
    }
    war_copy_rd_list(&loc->rd[0][s], &loc->swr[s], 0);
    loc->swr[s].n = 0u;
    rsw_[s] = -2;
    smem_rd_add(&loc->rd[0][s], span[0], span[1], pp);
}

static void war_step_load(sk_csmemwarctx_p c, SmemWarLocal *loc, sk_copp op, int32_t md) {
    uint32_t f_ = op->f;
    uint8_t pp = SK_U8((f_ >> 16u) & 0xFFu);
    uint32_t tsh = (f_ >> 24u) & 0xFFu, sw = (f_ >> 8u) & 0xFFu, sym = (f_ >> 2u) & 63u, priv = f_ & 3u;
    uint32_t span[2];
    if (!sym || sym > c->ns || loc->wr[sym - 1u] != 2u)
        return;
    size_t s = sym - 1u;
    if (priv == 3u && !tsh && !md && op->kind == OP_LDS_W)
        priv = 1u;
    if (!smem_op_span(c->kc, loc->kz, loc->mn, loc->mx, op, sym, &span[0], &span[1]))
        return;
    if (sw > 0u) {
        war_record_swiz_load(loc, s, sw, span, pp);
        return;
    }
    if (priv < 3u)
        smem_rd_add(&loc->rd[priv][s], span[0], span[1], pp);
    else if (op->kind == OP_LDS_W && loc->r3[s] != -2 && (loc->r3[s] == -1 || loc->r3[s] == md)) {
        loc->r3[s] = md;
        smem_rd_add(&loc->rd[3][s], span[0], span[1], pp);
    } else {
        loc->r3[s] = -2;
        smem_rd_add(&loc->rd[0][s], span[0], span[1], pp);
    }
}

static int32_t war_hit_check(sk_csmemwarlocal_p loc, sk_copp op, int32_t md, sk_cu32 span[2], size_t s) {
    uint32_t f_ = op->f;
    uint8_t pp = SK_U8((f_ >> 16u) & 0xFFu);
    uint32_t tsh = (f_ >> 24u) & 0xFFu, sw = (f_ >> 8u) & 0xFFu, priv = f_ & 3u, w0 = span[0], w1 = span[1];
    int32_t same_p3;
    if (priv == 3u && !tsh && !md && op->kind == OP_STS)
        priv = 1u;
    if (loc->rsw[s] > 0 && sw != (uint32_t)loc->rsw[s] && smem_rd_hit(&loc->swr[s], w0, w1, pp))
        return 1;
    if (smem_rd_hit(&loc->rd[0][s], w0, w1, pp))
        return 1;
    if (priv != 1u && smem_rd_hit(&loc->rd[1][s], w0, w1, pp))
        return 1;
    if (priv != 2u && smem_rd_hit(&loc->rd[2][s], w0, w1, pp))
        return 1;
    same_p3 = priv == 3u && op->kind == OP_STS && loc->r3[s] == md;
    return !same_p3 && smem_rd_hit(&loc->rd[3][s], w0, w1, pp);
}

static void war_step_store(sk_smemwarctx_p c, SmemWarLocal *loc, sk_copp op, int32_t md) {
    uint32_t sym = (op->f >> 2u) & 63u, span[2];
    size_t s;
    if (!sym || sym > c->ns)
        return;
    if (op->pred < 7u && loc->pv[op->pred] == (op->pred_neg & 1))
        return;
    s = sym - 1u;
    if (!smem_op_span(c->kc, loc->kz, loc->mn, loc->mx, op, sym, &span[0], &span[1]))
        return;
    if (war_hit_check(loc, op, md, span, s)) {
        sk_kcp kc = c->kc;
        sk_cstr name = strip_synth_pfx(kc->smem.order[s]);
        war_ctx_free(c);
        SKL2_CFAIL(kc, "E_SMEM_WAR", kc->kdef->line,
            "shared array '%s' in kernel '%s' overwritten before barrier() after cross-warp read",
            name, kc->kdef->name);
    }
    if (!loc->wr[s])
        loc->wr[s] = 1u;
}

static void war_load_smem_local(sk_csmemwarctx_p c, size_t st, SmemWarLocal *loc) {
    memcpy(loc->wr, c->in_wr[st], sizeof loc->wr);
    memcpy(loc->r3, c->in_r3[st], sizeof loc->r3);
    memcpy(loc->rsw, c->in_sw[st], sizeof loc->rsw);
    memcpy(loc->rd, c->in_rd[st], sizeof loc->rd);
    memcpy(loc->swr, c->in_swr[st], sizeof loc->swr);
    memcpy(loc->kz, c->in_kz[st], sizeof loc->kz);
    memcpy(loc->mn, c->in_mn[st], sizeof loc->mn);
    memcpy(loc->mx, c->in_mx[st], sizeof loc->mx);
    memcpy(loc->pv, c->in_pv[st], sizeof loc->pv);
}

static int32_t war_step_smem_blk(sk_smemwarctx_p c, size_t b, size_t ph) {
    size_t st = b * 3u + ph;
    SmemWarLocal loc;
    int32_t chg = 0;
    if (!c->rch[st])
        return 0;
    war_load_smem_local(c, st, &loc);
    for (size_t i = c->g.blk_s[b]; i < c->g.blk_e[b]; ++i) {
        sk_copp op = c->kc->ops[i];
        uint32_t tsh = (op->f >> 24u) & 0xFFu, sym = (op->f >> 2u) & 63u;
        int32_t md = war_op_mode(c, op, sym, tsh),
            is_ld = op->kind == OP_LDS_W || op->kind == OP_LDSM_X4 || op->kind == OP_LDSM_X2,
            st_ld = op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32,
            is_st = op->kind == OP_STS || st_ld || op->kind == OP_UTMALDG_2D;
        if (op->kind == OP_BAR_SYNC || op->kind == OP_UCGABAR_WAIT)
            war_step_bar(c, &loc);
        else if (is_ld)
            war_step_load(c, &loc, op, md);
        else if (is_st)
            war_step_store(c, &loc, op, md);
        war_step_op_state(op, loc.kz, loc.mn, loc.mx, loc.pv, c->kc->kdef->block);
    }
    for (int32_t k = 0; k < 2; ++k) {
        if (c->g.succ[b][k] >= 0)
            chg |= war_prop_smem_edge(c, &loc, b, (size_t)c->g.succ[b][k], ph);
    }
    return chg;
}


static void verify_smem_war(sk_kcp kc) {
    SmemWarCtx c;
    size_t b;
    if (kc->kdef->block <= 32u || !kc->smem.len || !kc->op_len)
        return;
    war_ctx_init(&c, kc);
    for (b = 0u; b < c.g.nb; ++b)
        war_scan_block(&c, b);
    int32_t chg = 1, chg_ = 1;
    size_t total = c.g.nb * 3u;
    while (chg) {
        chg = 0;
        for (size_t st = 0u; st < total; ++st) {
            if (war_step_const_blk((&c), st / 3u, st % 3u))
                chg = 1;
        }
    }
    size_t total_ = c.g.nb * 3u;
    while (chg_) {
        chg_ = 0;
        for (size_t st_ = 0u; st_ < total_; ++st_) {
            if (war_step_smem_blk(&c, st_ / 3u, st_ % 3u))
                chg_ = 1;
        }
    }
    war_ctx_free(&c);
}

