#pragma once

typedef struct UnifyRoMovCtx {
    sk_kcp kc;
    size_t ins_pos;
    uint64_t body_uwr;
    sk_cu8p in_loop;
    sk_rsp used_r;
    sk_u8p done1, done2;
    CodeOp **cms;
} UnifyRoMovCtx;
typedef const UnifyRoMovCtx *sk_cunifyromovct_p;

typedef struct UnifyRoScan {
    uint8_t bad1[256], bad2[256], ur_of[256], map_r[256], kill_r[256];
    uint32_t hits[256], lhits[256];
    size_t cm_n;
} UnifyRoScan;
typedef const UnifyRoScan *sk_cunifyroscan_p;

static void unify_ro_mark_op_bad(sk_copp op, UnifyRoScan *sc)
{
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (OP_WR(op, r)) {
            sc->bad1[r] = 1u;
            sc->bad2[r] = 1u;
        }
    }
    OpGprSlot sl[6];
    size_t sn = op_gpr_operands((sk_opp)op, sl);
    for (size_t s = 0u; s < sn; ++s) {
        if (sl[s].is_wr || *sl[s].reg >= 255u || sl[s].width <= 1u)
            continue;
        int32_t bad_p = sl[s].width != 2u || (*sl[s].reg & 1u) != 0u;
        for (uint32_t w = 0u; w < sl[s].width && *sl[s].reg + w < 255u; ++w) {
            sc->bad1[*sl[s].reg + w] = 1u;
            if (bad_p)
                sc->bad2[*sl[s].reg + w] = 1u;
        }
    }
}

static void unify_ro_mark_prol_touches(sk_copp op, UnifyRoScan *sc)
{
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (op_touches_reg(op, r)) {
            sc->bad1[r] = 1u;
            sc->bad2[r] = 1u;
        }
    }
}

static void unify_ro_scan_ops(sk_cunifyromovct_p c, UnifyRoScan *sc)
{
    memset(sc, 0, sizeof *sc);
    memset(sc->ur_of, 0xFF, sizeof sc->ur_of);
    for (uint32_t r = 0u; r < 256u; ++r)
        sc->map_r[r] = (uint8_t)r;
    for (size_t i = 0u; i < c->kc->op_len; ++i) {
        sk_copp op = c->kc->ops[i];
        if (i < c->ins_pos)
            unify_ro_mark_prol_touches(op, sc);
        else if (is_immut_mov_u_op(op, c->body_uwr)) {
            if (sc->ur_of[op->a] == 0xFFu)
                sc->ur_of[op->a] = (uint8_t)op->b;
            else if (sc->ur_of[op->a] != (uint8_t)op->b) {
                sc->bad1[op->a] = 1u;
                sc->bad2[op->a] = 1u;
            }
            sc->hits[op->a]++;
            sc->lhits[op->a] += c->in_loop[i];
        }
        else
            unify_ro_mark_op_bad(op, sc);
    }
}

static sk_opp alloc_prol_mov_u(sk_arp a, sk_rsp used_r, uint32_t dst_r, uint32_t src_u)
{
    if (used_r)
        rset_add(used_r, dst_r);
    sk_opp cm = alloc_code_op(a, OP_MOV_U);
    cm->a = dst_r;
    cm->b = src_u;
    OP_ADD_URD(cm, src_u);
    OP_ADD_WR(cm, dst_r);
    return cm;
}

static int32_t unify_pair_reg_match(sk_cunifyroscan_p sc, uint32_t r, uint32_t u)
{
    if (sc->bad2[r] || sc->bad2[r + 1u] || sc->ur_of[r] != u || sc->ur_of[r + 1u] != u + 1u)
        return 0;
    return sc->hits[r] > 0u && sc->hits[r + 1u] > 0u;
}

static uint32_t unify_find_pair_leader(sk_cunifyroscan_p sc, uint32_t u)
{
    uint32_t r0 = 255u, th = 0u, tl = 0u;
    for (uint32_t r = 0u; r < 254u; r += 2u) {
        if (!unify_pair_reg_match(sc, r, u))
            continue;
        if (r0 == 255u)
            r0 = r;
        th += sc->hits[r];
        tl += sc->lhits[r] + sc->lhits[r + 1u];
    }
    return (r0 < 254u && (th >= 2u || tl > 0u)) ? r0 : 255u;
}

static void unify_ro_emit_pairs(sk_cunifyromovct_p c, UnifyRoScan *sc)
{
    for (uint32_t u = 0u; u < 62u && sc->cm_n + 2u <= 128u; u += 2u) {
        uint32_t r0 = unify_find_pair_leader(sc, u);
        if (r0 >= 254u)
            continue;
        for (uint32_t r = 0u; r < 254u; r += 2u) {
            if (!unify_pair_reg_match(sc, r, u))
                continue;
            sc->kill_r[r] = 1u;
            sc->kill_r[r + 1u] = 1u;
            sc->bad1[r] = 1u;
            sc->bad1[r + 1u] = 1u;
            sc->map_r[r] = (uint8_t)r0;
            sc->map_r[r + 1u] = SK_U8(r0 + 1u);
        }
        c->done2[u] = 1u;
        c->done1[u] = 1u;
        c->done1[u + 1u] = 1u;
        c->cms[sc->cm_n++] = alloc_prol_mov_u(c->kc->a, c->used_r, r0, u);
        c->cms[sc->cm_n++] = alloc_prol_mov_u(c->kc->a, c->used_r, r0 + 1u, u + 1u);
    }
}

static uint32_t unify_find_scalar_leader(sk_cunifyroscan_p sc, uint32_t u)
{
    uint32_t r0 = 255u, th = 0u, tl = 0u;
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (sc->bad1[r] || sc->ur_of[r] != u || !sc->hits[r])
            continue;
        if (r0 == 255u)
            r0 = r;
        th += sc->hits[r];
        tl += sc->lhits[r];
    }
    return (r0 < 255u && (th >= 2u || tl > 0u)) ? r0 : 255u;
}

static void unify_ro_emit_scalars(sk_cunifyromovct_p c, UnifyRoScan *sc)
{
    for (uint32_t u = 0u; u < 63u && sc->cm_n + 1u <= 128u; ++u) {
        uint32_t r0 = c->done1[u] ? 255u : unify_find_scalar_leader(sc, u);
        if (r0 >= 255u)
            continue;
        for (uint32_t r = 0u; r < 255u; ++r) {
            if (!sc->bad1[r] && sc->ur_of[r] == u && sc->hits[r] > 0u) {
                sc->kill_r[r] = 1u;
                sc->map_r[r] = (uint8_t)r0;
            }
        }
        c->done1[u] = 1u;
        c->cms[sc->cm_n++] = alloc_prol_mov_u(c->kc->a, c->used_r, r0, u);
    }
}

static size_t opt_unify_ro_mov_ctx(sk_cunifyromovct_p c)
{
    UnifyRoScan sc;
    unify_ro_scan_ops(c, &sc);
    unify_ro_emit_pairs(c, &sc);
    unify_ro_emit_scalars(c, &sc);
    if (!sc.cm_n)
        return 0u;
    for (size_t i = c->ins_pos; i < c->kc->op_len; ++i) {
        sk_opp op = c->kc->ops[i];
        if (op->kind == OP_MOV_U && op->a < 255u && sc.kill_r[op->a]) {
            opt_set_mov(op, op->a);
            continue;
        }
        OpGprSlot sl[6];
        size_t sn = op_gpr_operands(op, sl);
        int32_t chg = 0;
        for (size_t s = 0u; s < sn; ++s) {
            if (!sl[s].is_wr && *sl[s].reg < 255u && sc.map_r[*sl[s].reg] != *sl[s].reg) {
                *sl[s].reg = sc.map_r[*sl[s].reg];
                chg = 1;
            }
        }
        if (chg)
            opt_refresh_slots_rw(op, sl, sn);
    }
    return sc.cm_n;
}

#define opt_unify_ro_mov_u(kc, ip, buw, ilp, ur, d1, d2, cms) \
    opt_unify_ro_mov_ctx(&(UnifyRoMovCtx){ (kc), ip, buw, ilp, ur, d1, d2, (cms) })

static int32_t mate_scan_blocked(sk_copp om, uint32_t rd)
{
    if (om->kind == OP_LABEL || om->is_bar || om->is_branch || om->is_exit)
        return 1;
    return op_touches_reg(om, rd) || op_touches_reg(om, rd + 1u);
}

static size_t find_mov_u_mate(sk_kcp kc, size_t i, size_t be, uint32_t bu, sk_u32p out_rd)
{
    sk_copp op = kc->ops[i];
    uint32_t lo = op->b == bu ? 1u : 0u;
    if ((op->b != bu && op->b != bu + 1u) || (op->a & 1u) != (1u - lo) || op->a >= 254u + (1u - lo))
        return be;
    uint32_t rd = op->a & ~1u, wr = op->a ^ 1u, wu = lo ? (bu + 1u) : bu;
    for (size_t m = i + 1u; m < be && m <= i + 64u; ++m) {
        sk_copp om = kc->ops[m];
        int32_t hit = om->kind == OP_MOV_U && om->pred == ISA_PT && !om->forced_wait;
        if (hit && om->a == wr && om->b == wu) {
            *out_rd = rd;
            return m;
        }
        if (mate_scan_blocked(om, rd))
            break;
    }
    return be;
}

static sk_u8p mark_loop_ops(sk_ckcp kc)
{
    sk_u8p ilp = SK_Z1(kc->op_len);
    hoist_mark_backedge_loops(kc, ilp);
    return ilp;
}

typedef struct HoistMovSiteCtx {
    sk_kcp kc;
    const CfgLive *cl;
    size_t flr;
    uint32_t cap;
    sk_cu64p u_ok;
    int32_t trk_u;
    sk_crsp av;
    sk_cu8p ilp;
    sk_rsp unused_r;
    sk_crsp pref_nt;
    sk_rsp clm;
    sk_u8p d1, d2;
    CodeOp **cms;
    sk_szp cm_n;
    size_t max_cm;
} HoistMovSiteCtx;
typedef const HoistMovSiteCtx *sk_choistmovsite_p;

typedef struct MovSiteScores {
    uint32_t (*bs1)[64];
    uint32_t (*bs2)[64];
    uint32_t sc1[64], sc2[64];
} MovSiteScores;
typedef const MovSiteScores *sk_cmovsitescore_p;

static void mov_site_score_op(sk_choistmovsite_p c, size_t b, size_t i, uint64_t um, MovSiteScores *ms)
{
    sk_copp op = c->kc->ops[i];
    if (op->kind != OP_MOV_U || op->pred != ISA_PT || op->forced_wait)
        return;
    if (op->a >= 255u || op->b >= 63u || (um & (1ull << op->b)) == 0ull)
        return;
    uint32_t rd_m = 0u, w = 2u;
    if (c->ilp)
        w = c->ilp[i] ? 5u : 1u;
    ms->sc1[op->b] += w;
    ms->bs1[b][op->b] += w;
    uint32_t base_u = op->b & ~1u, peer_u = op->b ^ 1u;
    if (peer_u < 63u && (um & (1ull << peer_u)) != 0ull
        && find_mov_u_mate(c->kc, i, c->cl->bb_e[b], base_u, &rd_m) < c->cl->bb_e[b]) {
        ms->sc2[base_u] += w * 2u;
        ms->bs2[b][base_u] += w * 2u;
    }
}

static void mov_site_score_all(sk_choistmovsite_p c, MovSiteScores *ms)
{
    for (size_t b = 0u; b < c->cl->nb; ++b) {
        if (RS_EMP(c->av[b]) || !c->u_ok[b])
            continue;
        uint64_t wuc = 0ull;
        for (size_t i = (c->cl->bb_s[b] > c->flr ? c->cl->bb_s[b] : c->flr); i < c->cl->bb_e[b]; ++i) {
            mov_site_score_op(c, b, i, c->u_ok[b] & ~wuc, ms);
            if (c->trk_u)
                wuc |= c->kc->ops[i]->uwrites;
        }
    }
}

static uint32_t mov_site_reg_avail_score(sk_choistmovsite_p c, int32_t pw, uint32_t bu,
    uint32_t r, sk_cmovsitescore_p ms)
{
    uint32_t rs = 0u;
    for (size_t b = 0u; b < c->cl->nb; ++b) {
        if (RS_HAS(c->av[b], r) && (pw == 1 || RS_HAS(c->av[b], r + 1u)))
            rs += pw == 2 ? ms->bs2[b][bu] : ms->bs1[b][bu];
    }
    return rs;
}

static uint32_t mov_site_pick_free_reg(sk_choistmovsite_p c, int32_t pw, uint32_t bu,
    uint32_t min_s, sk_cmovsitescore_p ms)
{
    uint32_t step = (uint32_t)pw, best_rs = min_s, fr = 255u;
    for (uint32_t r = 0u; c->unused_r != NULL && r + step <= c->cap; r += step) {
        if (!unit_in_rset(c->unused_r, r, (uint8_t)step))
            return r;
    }
    for (uint32_t r = 0u; r + step <= c->cap; r += step) {
        if (unit_in_rset(c->clm, r, (uint8_t)step))
            continue;
        uint32_t rs = mov_site_reg_avail_score(c, pw, bu, r, ms),
            bon = (c->pref_nt && !rset_has(c->pref_nt, r)) ? 1u : 0u;
        if (rs > min_s && rs + bon > best_rs)
            return r;
    }
    return fr;
}

static int32_t mov_site_try_pair(sk_choistmovsite_p c, sk_csz bim[3],
    sk_cu32 rd_fr[2], uint32_t stats[4])
{
    sk_kcp kc_ = c->kc;
    size_t b = bim[0], i = bim[1], mpos = bim[2];
    uint32_t rd = rd_fr[0], fr = rd_fr[1], l0 = 0u, l1 = 0u;
    int32_t k0 = 0, k1 = 0;
    for (size_t k = mpos + 1u; k < c->cl->bb_e[b] && !(k0 && k1); ++k) {
        if (!opt_ldc64_step(kc_->ops[k], rd, fr, 0, &k0, &k1, &l0, &l1))
            return 0;
    }
    int32_t live_ok = (k0 || !RS_HAS(c->cl->lout[b], rd)) && (k1 || !RS_HAS(c->cl->lout[b], rd + 1u));
    if (l0 + l1 == 0 || !live_ok)
        return 0;
    k0 = k1 = 0;
    for (size_t k = mpos + 1u; k < c->cl->bb_e[b] && !(k0 && k1); ++k)
        opt_ldc64_step(kc_->ops[k], rd, fr, 1, &k0, &k1, &l0, &l1);
    opt_set_mov(kc_->ops[i], kc_->ops[i]->a);
    opt_set_mov(kc_->ops[mpos], kc_->ops[mpos]->a);
    stats[0]++;
    stats[1] += 2u;
    stats[2] |= SK_U32(l0 != 0u);
    stats[3] |= SK_U32(l1 != 0u);
    return 1;
}

static void mov_site_rewrite_one_op(sk_choistmovsite_p c, sk_csz b_i[2],
    sk_cu32 pbf[3], uint32_t stats[4])
{
    size_t b = b_i[0], i = b_i[1];
    uint32_t pw = pbf[0], bu = pbf[1], fr = pbf[2], rd = 0u;
    sk_opp op = c->kc->ops[i];
    size_t mpos = pw == 2u ? find_mov_u_mate(c->kc, i, c->cl->bb_e[b], bu, &rd) : c->cl->bb_e[b];
    size_t bim[3] = { b, i, mpos };
    uint32_t rd_fr[2] = { rd, fr };
    if (mpos < c->cl->bb_e[b] && mov_site_try_pair(c, bim, rd_fr, stats))
        return;
    if (op->b != bu && !(pw == 2u && op->b == bu + 1u))
        return;
    CodeOp bak = *op;
    opt_set_mov(op, fr + (op->b - bu));
    if (try_fwd_phys_mov(c->kc, i, c->cl->bb_e[b], &c->cl->lout[b])) {
        stats[0]++;
        stats[1]++;
        stats[bak.b == bu ? 2 : 3] = 1u;
    }
    else
        *op = bak;
}

static void mov_site_rewrite_block(sk_choistmovsite_p c, size_t b, sk_cu32 pbf[3], uint32_t stats[4])
{
    uint64_t wuc = 0ull, nm = pbf[0] == 2u ? (3ull << pbf[1]) : (1ull << pbf[1]);
    for (size_t i = (c->cl->bb_s[b] > c->flr ? c->cl->bb_s[b] : c->flr); i < c->cl->bb_e[b]; ++i) {
        sk_opp op = c->kc->ops[i];
        int32_t is_mu = op->kind == OP_MOV_U && op->pred == ISA_PT && !op->forced_wait && op->a < 255u;
        size_t b_i[2] = { b, i };
        if (is_mu && (!c->trk_u || ((c->u_ok[b] & ~wuc) & nm) == nm))
            mov_site_rewrite_one_op(c, b_i, pbf, stats);
        if (c->trk_u)
            wuc |= op->uwrites;
    }
}

static void mov_site_emit_prol_lanes(sk_choistmovsite_p c, sk_cu32 pbf[3], sk_cu32 stats[4])
{
    for (uint32_t w = 0u; w < pbf[0]; ++w) {
        if (!stats[2u + w])
            continue;
        rset_add(c->clm, pbf[2] + w);
        c->d1[pbf[1] + w] = 1u;
        c->cms[(*c->cm_n)++] = alloc_prol_mov_u(c->kc->a, c->unused_r, pbf[2] + w, pbf[1] + w);
    }
}

static void mov_site_sweep_blocks(sk_choistmovsite_p c, sk_cu32 pbf[3], uint32_t stats[4])
{
    uint32_t pw = pbf[0], fr = pbf[2];
    for (size_t b = 0u; b < c->cl->nb; ++b) {
        if (RS_HAS(c->av[b], fr) && (pw == 1u || RS_HAS(c->av[b], fr + 1u)))
            mov_site_rewrite_block(c, b, pbf, stats);
    }
}

static void mov_site_apply_candidate(sk_choistmovsite_p c, sk_cu32 pbf[3])
{
    uint32_t pw = pbf[0], stats[4] = { 0u, 0u, 0u, 0u };
    size_t s0 = (c->cl->nb == 1u && c->cl->bb_s[0] < c->flr) ? c->flr : c->cl->bb_s[0],
        sn = (c->cl->nb == 1u && c->cl->bb_e[0] > s0) ? (c->cl->bb_e[0] - s0) : 0u;
    sk_opp snap = sn > 0u ? skl2_xmalloc(sn * sizeof(CodeOp)) : NULL;
    for (size_t k = 0u; k < sn; ++k)
        snap[k] = *c->kc->ops[s0 + k];
    mov_site_sweep_blocks(c, pbf, stats);
    if (snap && stats[1] <= ((stats[2] != 0u ? 1u : 0u) + ((pw == 2u && stats[3]) ? 1u : 0u))) {
        for (size_t k = 0u; k < sn; ++k)
            *c->kc->ops[s0 + k] = snap[k];
        stats[0] = 0u;
    }
    skl2_xfree(snap);
    if (stats[0] > 0u)
        mov_site_emit_prol_lanes(c, pbf, stats);
}

static uint32_t mov_site_best_ur(sk_choistmovsite_p c, int32_t pw, uint32_t min_s, sk_cmovsitescore_p ms)
{
    uint32_t bu = 64u, bs = min_s;
    sk_cu32p sc = pw == 2 ? ms->sc2 : ms->sc1;
    sk_cu8p done = pw == 2 ? c->d2 : c->d1;
    for (uint32_t u = 0u; u < 63u; u += (uint32_t)pw) {
        if (!done[u] && sc[u] > bs) {
            bs = sc[u];
            bu = u;
        }
    }
    return bu;
}

static void hoist_mov_site_ctx(sk_choistmovsite_p c)
{
    size_t nbz = c->cl->nb > 0u ? c->cl->nb : 1u;
    MovSiteScores ms;
    SK_ZERO(ms);
    ms.bs1 = skl2_xcalloc(nbz, sizeof *ms.bs1);
    ms.bs2 = skl2_xcalloc(nbz, sizeof *ms.bs2);
    mov_site_score_all(c, &ms);
    for (int32_t pw = 2; pw >= 1; --pw) {
        uint32_t min_s = (!c->ilp && pw == 2) ? 4u : 2u;
        sk_u8p done = pw == 2 ? c->d2 : c->d1;
        while (*c->cm_n + 2u <= c->max_cm) {
            uint32_t bu = mov_site_best_ur(c, pw, min_s, &ms);
            if (bu >= 63u)
                break;
            done[bu] = 1u;
            uint32_t fr = mov_site_pick_free_reg(c, pw, bu, min_s, &ms);
            if (fr >= 255u)
                continue;
            uint32_t pbf[3] = { (uint32_t)pw, bu, fr };
            mov_site_apply_candidate(c, pbf);
        }
    }
    skl2_xfree(ms.bs2);
    skl2_xfree(ms.bs1);
}

#define hoist_mov_u_site(kc, cl, flr, cap, uok, trk, av, ilp, unr, pnt, clm, d1, d2, cms, cmn, mcm) \
    hoist_mov_site_ctx(&(HoistMovSiteCtx){ (kc), cl, flr, cap, uok, trk, av, ilp, \
        (unr), pnt, clm, d1, d2, cms, cmn, (mcm) })

static void kc_add_op_touch(sk_rsp bt, sk_copp op)
{
    if (op->kind == OP_MOV_R && op->a == op->b && op->pred == ISA_PT)
        return;
    rset_or(bt, &op->reads);
    rset_or(bt, &op->writes);
    rset_or(bt, &op->mem_addr_reads);
}

static uint32_t kc_slack_cap(sk_ckcp kc, sk_u32p out_need)
{
    uint32_t need = kc_used_regs(kc, NULL), occ0 = sm121_cta_occ(kc->kdef->block, need, kc->smem_bytes), bud = need,
        lim = kc->kdef->regs < SKL2_REG_LIMIT ? kc->kdef->regs : SKL2_REG_LIMIT;
    if (out_need)
        *out_need = need;
    if (need > lim)
        return 0u;
    for (uint32_t r = need + 2u; r <= lim; r += 2u) {
        if (sm121_cta_occ(kc->kdef->block, r, kc->smem_bytes) < occ0)
            break;
        bud = r;
    }
    return bud >= 4u ? bud - 2u : 0u;
}

