#pragma once

static size_t slack_find_prol_pos(sk_ckcp kc)
{
    size_t ins_pos = 1u;
    for (size_t k = 0u; k < kc->op_len; ++k) {
        sk_copp op = kc->ops[k];
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit)
            break;
        if (op->is_bar && op->kind != OP_ACQBULK)
            break;
        if (is_prol_uni_op(op->kind))
            ins_pos = k + 1u;
    }
    return ins_pos;
}

static int32_t slack_reg_avail_from_entry(const CfgLive *cl, sk_crsp b_touch, sk_crsp pcl,
    size_t b, uint32_t r)
{
    if (cl->nb > CFG_DOM_MAX || RS_HAS(b_touch[0], r) || RS_HAS(cl->lout[0], r))
        return 0;
    if (RS_HAS(b_touch[b], r) || RS_HAS(cl->lin[b], r) || RS_HAS(cl->lout[b], r))
        return 0;
    return !rset_has(pcl, r);
}

static void slack_fill_entry_avail(const CfgLive *cl, sk_crsp used_r, sk_crsp b_touch,
    uint32_t cap, sk_rsp avail)
{
    for (size_t b = 0u; b < cl->nb; ++b) {
        RegSet pcl = (b > 0u && cl->nb <= CFG_DOM_MAX) ? (cfg_path_clobber_ex(cl, b_touch, NULL, 0u, b, NULL,
            NULL)) : (RegSet){{0}};
        for (uint32_t r = 0u; r < cap; ++r) {
            if (!rset_has(used_r, r) || slack_reg_avail_from_entry(cl, b_touch, &pcl, b, r))
                RS_ADD(avail[b], r);
        }
    }
}

static int32_t slack_hoist_entry_prol(sk_kcp kc, uint32_t cap, sk_szp out_ins_pos)
{
    RegSet used_r = {{0}}, claimed = {{0}};
    uint8_t done1[64] = {0}, done2[64] = {0};
    for (size_t i = 0u; i < kc->op_len; ++i) {
        RS_OR(used_r, kc->ops[i]->reads);
        RS_OR(used_r, kc->ops[i]->writes);
        RS_OR(used_r, kc->ops[i]->mem_addr_reads);
    }
    size_t ins_pos = slack_find_prol_pos(kc);
    *out_ins_pos = ins_pos;
    uint64_t body_uwr = kc_mutable_urs(kc, ins_pos);
    sk_u8p in_loop = mark_loop_ops(kc);
    sk_opp cms[128];
    size_t cm_n = opt_unify_ro_mov_u(kc, ins_pos, body_uwr, in_loop, &used_r, done1, done2, cms);
    CfgLive cl;
    kc_build_live1(kc, &cl);
    size_t nbz = cl.nb > 0u ? cl.nb : 1u;
    sk_rsp b_touch = SK_ZNEW(nbz, RegSet), avail = SK_ZNEW(nbz, RegSet);
    sk_u64p u_ro = skl2_xmalloc(nbz * sizeof(uint64_t));
    for (size_t c = 0u; c < cm_n; ++c)
        RS_ADD(claimed, cms[c]->a);
    for (size_t b = 0u; b < cl.nb; ++b) {
        u_ro[b] = ~body_uwr;
        for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i)
            kc_add_op_touch(&b_touch[b], kc->ops[i]);
    }
    slack_fill_entry_avail(&cl, &used_r, b_touch, cap, avail);
    hoist_mov_u_site(kc, &cl, ins_pos, cap, u_ro, 0, avail, in_loop, &used_r, NULL, &claimed,
        done1, done2, cms, &cm_n, 128u);
    skl2_xfree(u_ro);
    skl2_xfree(avail);
    skl2_xfree(b_touch);
    cfg_free_liveness(&cl);
    skl2_xfree(in_loop);
    if (cm_n > 0u)
        insert_ops_at(kc, ins_pos, cms, cm_n);
    return cm_n > 0u;
}

typedef struct SlackDomState {
    sk_kcp kc;
    CfgLive cl2;
    uint64_t (*dom)[CFG_DOM_W];
    sk_u64p buwr, u_ok;
    sk_i16p idom;
    sk_u16p depth;
    sk_rsp bt, av;
    sk_u8p ilp, bmu, is_pre;
    uint32_t cap;
    size_t ins_pos;
    sk_opp dcms[64];
} SlackDomState;

static void slack_mark_dom_preheaders(SlackDomState *ds)
{
    for (size_t h = 1u; h < ds->cl2.nb; ++h) {
        if (ds->idom[h] < 0 || (size_t)ds->idom[h] >= h)
            continue;
        for (size_t bk = h; bk < ds->cl2.nb; ++bk) {
            if ((ds->cl2.succ[bk][0] == (int32_t)h || ds->cl2.succ[bk][1] == (int32_t)h)
                && (ds->dom[bk][h >> 6u] & (1ull << (h & 63u))) != 0u) {
                ds->is_pre[ds->idom[h]] = 1u;
                break;
            }
        }
    }
}


static int32_t slack_dom_pass_elig(const SlackDomState *ds, int32_t pass, size_t sd, sk_u8p done_sd)
{
    if ((*done_sd & (1u << pass)) != 0u || ds->cl2.bb_e[sd] <= ds->cl2.bb_s[sd])
        return 0;
    if (!pass && !ds->is_pre[sd])
        return 0;
    int32_t in_lp = ds->ilp[ds->cl2.bb_s[sd]] != 0u;
    if ((pass == 1 && in_lp) || (pass == 2 && !in_lp))
        return 0;
    *done_sd |= SK_U8(1u << pass);
    if (!pass)
        return 1;
    uint32_t smu = 0u;
    for (size_t b = 0u; b < ds->cl2.nb; ++b) {
        if (b != sd && ds->bmu[b] && (ds->dom[b][sd >> 6u] & (1ull << (sd & 63u))) != 0u)
            smu++;
    }
    return smu >= 2u;
}

static uint64_t slack_dom_uwr_and_dead(const SlackDomState *ds, size_t sd, size_t dp, sk_rsp d_dead)
{
    sk_kcp kc_ = ds->kc;
    uint64_t dom_uwr = (1ull << kc_->ur_desc) | (1ull << (kc_->ur_desc + 1u));
    for (size_t x = 0u; x < ds->cl2.nb; ++x) {
        if (x != sd && (ds->dom[sd][x >> 6u] & (1ull << (x & 63u))) != 0u)
            dom_uwr |= ds->buwr[x];
    }
    for (size_t i = ds->cl2.bb_s[sd]; i < dp; ++i)
        dom_uwr |= kc_->ops[i]->uwrites;
    if (dp < ds->cl2.bb_e[sd])
        dom_uwr &= ~kc_->ops[dp]->uwrites;
    for (uint32_t r = 0u; r < ds->cap; ++r) {
        int32_t tail_free = dp == ds->cl2.bb_e[sd]
            || (!OP_RD(kc_->ops[dp], r) && !OP_MRD(kc_->ops[dp], r));
        if (!RS_HAS(ds->cl2.lout[sd], r) && tail_free)
            rset_add(d_dead, r);
    }
    return dom_uwr;
}

static void slack_fill_dom_avail(SlackDomState *ds, int32_t pass, size_t sd, size_t dp)
{
    RegSet d_dead = {{0}};
    memset(ds->av, 0, ds->cl2.nb * sizeof(RegSet));
    memset(ds->u_ok, 0, ds->cl2.nb * sizeof(uint64_t));
    uint64_t dom_uwr = slack_dom_uwr_and_dead(ds, sd, dp, &d_dead);
    for (size_t b = 0u; b < ds->cl2.nb; ++b) {
        int32_t lp_ok = pass != 0 || !ds->ilp[ds->cl2.bb_s[sd]] || ds->ilp[ds->cl2.bb_s[b]];
        if (b == sd || (ds->dom[b][sd >> 6u] & (1ull << (sd & 63u))) == 0u || !lp_ok)
            continue;
        uint64_t uc = 0ull;
        RegSet pcl = cfg_path_clobber_ex(&ds->cl2, ds->bt, ds->buwr, sd, b, &uc, NULL);
        ds->u_ok[b] = dom_uwr & ~uc;
        for (uint32_t r = 0u; r < ds->cap; ++r) {
            int32_t blk_free = !RS_HAS(ds->bt[b], r) && !RS_HAS(ds->cl2.lin[b], r)
                && !RS_HAS(ds->cl2.lout[b], r);
            if (RS_HAS(d_dead, r) && !RS_HAS(pcl, r) && blk_free)
                RS_ADD(ds->av[b], r);
        }
    }
}

static size_t slack_try_dom_candidate(SlackDomState *ds, int32_t pass, size_t sd,
    sk_u8p done_sd, sk_szp out_pos)
{
    if (!slack_dom_pass_elig(ds, pass, sd, done_sd))
        return 0u;
    sk_copp lt = ds->kc->ops[ds->cl2.bb_e[sd] - 1u];
    if (lt->is_exit || lt->kind == OP_BSYNC)
        return 0u;
    size_t dp = (lt->kind == OP_BRA || lt->kind == OP_BSSY) ? ds->cl2.bb_e[sd] - 1u : ds->cl2.bb_e[sd];
    if (!sd && dp <= ds->ins_pos)
        return 0u;
    slack_fill_dom_avail(ds, pass, sd, dp);
    RegSet clm = {{0}};
    uint8_t dd1[64] = {0}, dd2[64] = {0};
    size_t dcm_n = 0u;
    hoist_mov_u_site(ds->kc, &ds->cl2, 0u, ds->cap, ds->u_ok, 1, ds->av, pass == 2 ? NULL : ds->ilp,
        NULL, &ds->bt[sd], &clm, dd1, dd2, ds->dcms, &dcm_n, 64u);
    *out_pos = dp;
    return dcm_n;
}


static void slack_alloc_dom_state(SlackDomState *ds)
{
    size_t nb = ds->cl2.nb;
    ds->dom = skl2_xcalloc(nb, sizeof *ds->dom);
    ds->buwr = SK_ZNEW(nb, uint64_t);
    ds->u_ok = SK_ZNEW(nb, uint64_t);
    ds->idom = skl2_xmalloc(nb * sizeof *ds->idom);
    ds->depth = skl2_xmalloc(nb * sizeof *ds->depth);
    cfg_compute_idom(&ds->cl2, ds->dom, ds->idom, ds->depth);
    ds->bt = SK_ZNEW(nb, RegSet);
    ds->av = SK_ZNEW(nb, RegSet);
    ds->ilp = mark_loop_ops(ds->kc);
    ds->bmu = SK_Z1(nb);
    ds->is_pre = SK_Z1(nb);
    for (size_t b = 0u; b < ds->cl2.nb; ++b) {
        for (size_t i = ds->cl2.bb_s[b]; i < ds->cl2.bb_e[b]; ++i) {
            sk_copp op = ds->kc->ops[i];
            ds->buwr[b] |= op->uwrites;
            if (op->kind == OP_MOV_U && op->pred == ISA_PT)
                ds->bmu[b] = 1u;
            kc_add_op_touch(&ds->bt[b], op);
        }
    }
    slack_mark_dom_preheaders(ds);
}

static int32_t slack_run_dom_iter(sk_kcp kc, uint32_t cap, size_t ins_pos, uint8_t done_d[CFG_DOM_MAX])
{
    SlackDomState ds;
    SK_ZERO(ds);
    ds.kc = kc;
    ds.cap = cap;
    ds.ins_pos = ins_pos;
    kc_build_live1(kc, &ds.cl2);
    if (ds.cl2.nb < 2u || ds.cl2.nb > CFG_DOM_MAX) {
        cfg_free_liveness(&ds.cl2);
        return 0;
    }
    slack_alloc_dom_state(&ds);
    size_t d_pos = 0u, dcm_n = 0u;
    for (int32_t pass = 0; pass < 3 && !dcm_n; ++pass) {
        for (size_t it = 0u; it < ds.cl2.nb && !dcm_n; ++it) {
            size_t sd = !pass ? (ds.cl2.nb - 1u - it) : it;
            dcm_n = slack_try_dom_candidate(&ds, pass, sd, &done_d[sd], &d_pos);
        }
    }
    skl2_xfree(ds.is_pre);
    skl2_xfree(ds.bmu);
    skl2_xfree(ds.depth);
    skl2_xfree(ds.idom);
    skl2_xfree(ds.u_ok);
    skl2_xfree(ds.buwr);
    skl2_xfree(ds.dom);
    skl2_xfree(ds.ilp);
    skl2_xfree(ds.av);
    skl2_xfree(ds.bt);
    cfg_free_liveness(&ds.cl2);
    if (!dcm_n)
        return 0;
    insert_ops_at(kc, d_pos, ds.dcms, dcm_n);
    return 1;
}


static int32_t slack_try_one_window(sk_kcp kc, sk_csz bounds[4], uint32_t cap, sk_crsp lv)
{
    size_t bb_s = bounds[0], s0 = bounds[1], ws = bounds[2], we = bounds[3],
        p0 = ws > bb_s + 20u ? ws - 20u : bb_s, p1 = we + 20u < kc->op_len ? we + 20u : kc->op_len;
    RegSet busy = lv[ws - s0], av_w = {{0}}, clm_w = {{0}};
    rset_or(&busy, &lv[we - s0]);
    for (size_t i = p0; i < p1; ++i) {
        sk_copp op = kc->ops[i];
        int32_t in_win = (i >= ws && i < we) || op->pipe == PIPE_MMA;
        if (in_win || op->var_lat || !RS_EMP(op->mem_addr_reads))
            kc_add_op_touch(&busy, op);
    }
    for (uint32_t r = 0u; r < cap; ++r) {
        if (!RS_HAS(busy, r))
            RS_ADD(av_w, r);
    }
    if (RS_EMP(av_w))
        return 0;
    CfgLive sub = { 1u, &ws, &we, NULL, (sk_rsp)&lv[ws - s0], (sk_rsp)&lv[we - s0], NULL };
    uint64_t u_all = ~0ull;
    uint8_t bd1[64] = {0}, bd2[64] = {0};
    sk_opp bcms[64];
    size_t bn = 0u;
    hoist_mov_u_site(kc, &sub, ws, cap, &u_all, 1, &av_w, NULL, NULL, NULL, &clm_w, bd1, bd2, bcms, &bn, 64u);
    if (bn > 0u)
        insert_ops_at(kc, ws, bcms, bn);
    return bn > 0u;
}

static int32_t slack_sweep_block_windows(sk_kcp kc, sk_csz blk_cfg[5],
    uint32_t cap, sk_crsp lout)
{
    size_t bb_s = blk_cfg[0], s0 = blk_cfg[1], be = blk_cfg[2], step = blk_cfg[3], sh = blk_cfg[4],
        in_nb_op_ = be - s0;
    sk_rsp lv = SK_ZNEW(in_nb_op_ + 1u, RegSet);
    {
        lv[in_nb_op_] = *lout;
        for (size_t k = in_nb_op_; k > 0u; --k) {
            sk_copp op = kc->ops[s0 + k - 1u];
            RegSet c = lv[k];
            if (op->pred == ISA_PT)
                RS_SUB(c, op->writes);
            else
                RS_OR(c, op->writes);
            RS_OR(c, op->reads);
            RS_OR(c, op->mem_addr_reads);
            lv[k - 1u] = c;
        }
    }
    int32_t any_h = 0;
    for (size_t we = be - sh, ws = 0u; we > s0 + 2u; we = ws) {
        ws = we > s0 + step ? we - step : s0;
        while (ws < we && kc->ops[ws]->kind == OP_LABEL)
            ws++;
        size_t bounds[4] = { bb_s, s0, ws, we };
        if (ws + 2u < we)
            any_h |= slack_try_one_window(kc, bounds, cap, lv);
        if (ws <= s0)
            break;
    }
    skl2_xfree(lv);
    return any_h;
}

static int32_t slack_run_window_pass(sk_kcp kc, uint32_t cap, size_t ins_pos, int32_t wp)
{
    static sk_csz kWS[6] = { 0u, 640u, 640u, 260u, 260u, 88u };
    int32_t any_h = 0;
    CfgLive cl3;
    kc_build_live1(kc, &cl3);
    for (size_t rb = cl3.nb; rb > 0u; --rb) {
        size_t b = rb - 1u, s0 = (!b && ins_pos > cl3.bb_s[0]) ? ins_pos : cl3.bb_s[b], be = cl3.bb_e[b];
        while (s0 < be && kc->ops[s0]->kind == OP_LABEL)
            s0++;
        if (s0 + 2u >= be)
            continue;
        size_t nb_op = be - s0, step = !kWS[wp] ? nb_op : kWS[wp], sh = (wp == 2 || wp == 4) ? (step >> 1u) : 0u;
        if (wp > 0 && nb_op <= step + sh + 16u)
            continue;
        size_t blk_cfg[5] = { cl3.bb_s[b], s0, be, step, sh };
        any_h |= slack_sweep_block_windows(kc, blk_cfg, cap, &cl3.lout[b]);
    }
    cfg_free_liveness(&cl3);
    return any_h;
}

static void opt_hoist_phys_slack(sk_kcp kc)
{
    if (kc->op_len < 4u || kc->ops[0]->is_exit || kc->ops[0]->is_branch || kc->ops[0]->kind == OP_LABEL)
        return;
    uint32_t cap = kc_slack_cap(kc, NULL);
    if (!cap)
        return;
    size_t ins_pos = 1u;
    int32_t any_h = slack_hoist_entry_prol(kc, cap, &ins_pos);
    uint8_t done_d[CFG_DOM_MAX] = {0};
    for (int32_t pit = 0; pit < 40; ++pit) {
        if (!slack_run_dom_iter(kc, cap, ins_pos, done_d))
            break;
        any_h = 1;
    }
    for (int32_t wp = 0; wp < 6; ++wp)
        any_h |= slack_run_window_pass(kc, cap, ins_pos, wp);
    if (any_h)
        opt_dedup_phys(kc);
}


static int32_t unalias_lanes_saw_write(sk_copp op, uint32_t rd, uint32_t w, sk_crsp sw)
{
    int32_t any_sw = 0;
    for (uint32_t c = 0u; c < w; ++c) {
        if (!OP_WR(op, rd + c))
            return 0;
        if (rset_has(sw, rd + c))
            any_sw = 1;
    }
    return any_sw && (SK_U32(__builtin_popcountll(op->writes.w[0]) + __builtin_popcountll(op->writes.w[1])
        + __builtin_popcountll(op->writes.w[2]) + __builtin_popcountll(op->writes.w[3]))) == w;
}

static int32_t unalias_op_has_side_fx(sk_copp op)
{
    if (op->is_store || op->is_bar || op->is_branch || op->is_exit)
        return 1;
    return op->pwrites != 0u || op->uwrites != 0u;
}

static uint32_t unalias_elig_width(sk_copp op, const OpGprSlot *osl, size_t osn, sk_crsp sw)
{
    if (!op->var_lat || op->pred != ISA_PT || unalias_op_has_side_fx(op))
        return 0u;
    uint32_t rd = op->a, w = (osn >= 1u && osl[0].is_wr && *osl[0].reg == rd) ? osl[0].width : 0u;
    int32_t w_ok = (w == 1u || w == 2u || w == 4u) && rd + w <= 255u && (rd & (w - 1u)) == 0u;
    if (!w_ok || RS_INT(op->reads, op->writes) || RS_INT(op->mem_addr_reads, op->writes))
        return 0u;
    for (size_t s = 1u; s < osn; ++s) {
        if (osl[s].is_wr)
            return 0u;
    }
    return unalias_lanes_saw_write(op, rd, w, sw) ? w : 0u;
}

static uint32_t unalias_pick_free_reg(sk_crsp avail, uint32_t w, uint32_t need, uint32_t cap)
{
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t r = 0u; r + w <= ((!pass && need >= 2u && need - 2u < cap) ? need - 2u : cap); r += w) {
            int32_t aok = 1;
            for (uint32_t c = 0u; c < w; ++c) {
                if (!rset_has(avail, r + c))
                    aok = 0;
            }
            if (aok)
                return r;
        }
    }
    return 255u;
}

static int32_t unalias_check_op_reads(sk_opp u, uint32_t rd, uint32_t w, uint32_t km, uint32_t rneed)
{
    OpGprSlot sl[6];
    size_t sn = op_gpr_operands(u, sl);
    uint32_t rhit = 0u;
    for (size_t s = 0u; s < sn; ++s) {
        if (sl[s].is_wr || *sl[s].reg >= 255u || *sl[s].reg >= rd + w || *sl[s].reg + sl[s].width <= rd)
            continue;
        if (*sl[s].reg < rd || *sl[s].reg + sl[s].width > rd + w)
            return 0;
        uint32_t sm2 = ((1u << sl[s].width) - 1u) << (*sl[s].reg - rd);
        if ((sm2 & km))
            return 0;
        rhit |= sm2;
    }
    return rhit == rneed;
}

static uint32_t unalias_scan_span_bits(sk_copp u, uint32_t rd, uint32_t w, sk_u32p whit)
{
    uint32_t rneed = 0u;
    for (uint32_t c = 0u; c < w; ++c) {
        if (OP_RD(u, rd + c) || OP_MRD(u, rd + c))
            rneed |= 1u << c;
        if (OP_WR(u, rd + c))
            *whit |= 1u << c;
    }
    return rneed;
}

static int32_t unalias_step_span_op(sk_opp u, sk_cu32 rd_w[2], sk_u32p km)
{
    uint32_t rd = rd_w[0], w = rd_w[1], whit = 0u, rneed = unalias_scan_span_bits(u, rd, w, &whit);
    if (rneed) {
        if ((rneed & *km) != 0u || (u->pred != ISA_PT && whit) || !unalias_check_op_reads(u, rd, w, *km, rneed))
            return -1;
    }
    if (whit) {
        if (u->pred != ISA_PT)
            return -1;
        *km |= whit;
    }
    return rneed ? 1 : 0;
}

static int32_t unalias_verify_span(sk_kcp kc, sk_csz i_be[2], sk_cu32 rd_w[2],
    sk_crsp lout, sk_szp out_last)
{
    uint32_t rd = rd_w[0], w = rd_w[1], full_m = (1u << w) - 1u, km = 0u;
    int32_t used = 0;
    *out_last = i_be[0];
    for (size_t k = i_be[0] + 1u; k < i_be[1] && km != full_m; ++k) {
        int32_t rc = unalias_step_span_op(kc->ops[k], rd_w, &km);
        if (rc < 0)
            return 0;
        if (rc > 0) {
            used = 1;
            *out_last = k;
        }
    }
    for (uint32_t c = 0u; c < w; ++c) {
        if ((km & (1u << c)) == 0u && rset_has(lout, rd + c))
            return 0;
    }
    return used;
}

static void unalias_apply_rewrite(sk_kcp kc, sk_csz i_last[2], sk_cu32 rwf[3],
    OpGprSlot *osl, size_t osn)
{
    uint32_t rd = rwf[0], w = rwf[1], fr = rwf[2];
    *osl[0].reg = fr;
    opt_refresh_slots_rw(kc->ops[i_last[0]], osl, osn);
    for (size_t k = i_last[0] + 1u; k <= i_last[1]; ++k) {
        OpGprSlot sl[6];
        size_t sn = op_gpr_operands(kc->ops[k], sl);
        int32_t chg = 0;
        for (size_t s = 0u; s < sn; ++s) {
            if (!sl[s].is_wr && *sl[s].reg >= rd && *sl[s].reg + sl[s].width <= rd + w) {
                *sl[s].reg = fr + (*sl[s].reg - rd);
                chg = 1;
            }
        }
        if (chg)
            opt_refresh_slots_rw(kc->ops[k], sl, sn);
    }
}

static void unalias_process_block(sk_kcp kc, const CfgLive *cl, size_t b, uint32_t need, uint32_t cap)
{
    RegSet bt = cl->lin[b], sw = {{0}}, avail = {{0}};
    RS_OR(bt, cl->lout[b]);
    for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i)
        kc_add_op_touch(&bt, kc->ops[i]);
    for (uint32_t r = 0u; r < cap; ++r) {
        if (!RS_HAS(bt, r))
            RS_ADD(avail, r);
    }
    for (size_t i = cl->bb_s[b]; !RS_EMP(avail) && i < cl->bb_e[b]; ++i) {
        sk_opp op = kc->ops[i];
        OpGprSlot osl[6];
        size_t osn = op_gpr_operands(op, osl), last_u = i;
        uint32_t w = unalias_elig_width(op, osl, osn, &sw),
            fr = w > 0u ? unalias_pick_free_reg(&avail, w, need, cap) : 255u;
        size_t i_be[2] = { i, cl->bb_e[b] };
        uint32_t rd_w[2] = { op->a, w };
        if (fr < 255u && unalias_verify_span(kc, i_be, rd_w, &cl->lout[b], &last_u)) {
            for (uint32_t c = 0u; c < w; ++c) {
                rset_del(&avail, fr + c);
                RS_ADD(sw, fr + c);
            }
            size_t i_last[2] = { i, last_u };
            uint32_t rwf[3] = { op->a, w, fr };
            unalias_apply_rewrite(kc, i_last, rwf, osl, osn);
        }
        else
            RS_OR(sw, op->writes);
    }
}

static void opt_unalias_loads(sk_kcp kc)
{
    uint32_t need = 0u, cap = kc->op_len >= 4u ? kc_slack_cap(kc, &need) : 0u;
    if (!cap)
        return;
    CfgLive cl;
    kc_build_live1(kc, &cl);
    for (size_t b = 0u; b < cl.nb; ++b)
        unalias_process_block(kc, &cl, b, need, cap);
    cfg_free_liveness(&cl);
}

static int32_t is_acqbulk_hoist_kind(sk_copp op)
{
    OpKind kind_ = op->kind;
    if ((kind_ == OP_LDC && op->d == ISA_RZ) || kind_ == OP_S2R)
        return 1;
    if (kind_ == OP_LDCU || kind_ == OP_S2UR || kind_ == OP_UMOV_I)
        return 1;
    return is_prol_uni_op(kind_);
}

static int32_t can_hoist_before_acqbulk(sk_copp op, sk_crsp sr, uint64_t su)
{
    if (op->pred != ISA_PT || op->forced_wait || op->preads || op->pwrites)
        return 0;
    if (!is_acqbulk_hoist_kind(op) || ((op->ureads | op->uwrites) & su) != 0ull)
        return 0;
    return !rset_intersects(&op->reads, sr) && !rset_intersects(&op->writes, sr);
}

static size_t find_entry_acqbulk_pos(sk_ckcp kc)
{
    for (size_t i = 0u; i < kc->op_len; ++i) {
        sk_copp op = kc->ops[i];
        if (op->kind == OP_ACQBULK && op->pred == ISA_PT)
            return i;
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar)
            return kc->op_len;
    }
    return kc->op_len;
}

static void opt_hoist_before_acqbulk(sk_kcp kc)
{
    size_t acq = find_entry_acqbulk_pos(kc);
    if (acq >= kc->op_len)
        return;
    RegSet sr;
    rset_clear(&sr);
    uint64_t su = 0ull;
    for (size_t j = acq + 1u; j < kc->op_len; ++j) {
        sk_opp op = kc->ops[j];
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar)
            break;
        if (can_hoist_before_acqbulk(op, &sr, su)) {
            for (size_t k = j; k > acq; --k)
                kc->ops[k] = kc->ops[k - 1u];
            kc->ops[acq++] = op;
        } else {
            RS_OR(sr, op->reads);
            RS_OR(sr, op->writes);
            RS_OR(sr, op->mem_addr_reads);
            su |= op->ureads | op->uwrites;
        }
    }
}

typedef struct ReuseLookahead {
    sk_opp p1, p2, p3;
    RegSet clob, clob2, clob3;
} ReuseLookahead;

static int32_t is_reuse_fence_op(sk_copp op)
{
    if (op->is_branch || op->is_exit || op->is_bar)
        return 1;
    return op->pipe == PIPE_MMA || op->var_lat || op->rd < SKL2_BAR_COUNT;
}

static int32_t push_reuse_peer(sk_opp m, ReuseLookahead *rl)
{
    if (!rl->p1) {
        rl->p1 = m;
        rl->clob2 = m->writes;
        return 0;
    }
    if (!rl->p2) {
        rl->p2 = m;
        rl->clob3 = m->writes;
        return 0;
    }
    rl->p3 = m;
    return 1;
}


static void scan_reuse_lookahead(sk_oppp ops, size_t len, size_t i, ReuseLookahead *rl)
{
    uint32_t sc[3];
    memset(rl, 0, sizeof *rl);
    rl->clob = ops[i]->writes;
    for (size_t j = i + 1u; j < len && j <= i + 18u; ++j) {
        sk_opp m = ops[j];
        if (m->kind == OP_LABEL || is_reuse_fence_op(m))
            break;
        if (op_reuse_slots(m, sc)) {
            if (push_reuse_peer(m, rl))
                break;
        } else if (!is_zero_gpr_uni_mov(m)) {
            break;
        } else {
            sk_rsp dst = &rl->clob3;
            if (!rl->p1)
                dst = &rl->clob;
            else if (!rl->p2)
                dst = &rl->clob2;
            rset_or(dst, &m->writes);
        }
    }
}

static void try_commute_mid_peer(ReuseLookahead *rl, sk_cu32 s1[3], uint32_t s2[3])
{
    uint32_t s3[3], sc[3];
    if (!rl->p3 || !op_reuse_slots(rl->p3, s3))
        return;
    CodeOp cp2 = *rl->p2;
    op_commute_reuse(&cp2, s3, &rl->clob3, 1);
    op_reuse_slots(&cp2, sc);
    int32_t g_new = count_reuse_s(s1, &rl->clob2, sc) + count_reuse_s(sc, &rl->clob3, s3),
        g_old = count_reuse_s(s1, &rl->clob2, s2) + count_reuse_s(s2, &rl->clob3, s3);
    if (g_new > g_old) {
        *rl->p2 = cp2;
        memcpy(s2, sc, sizeof s3);
    }
}

static uint32_t eval_reuse_commutes(sk_opp op, uint32_t s0[3], sk_cu32 latch_r[3], ReuseLookahead *rl)
{
    uint32_t s1[3], s2[3], sc[3], reuse = 0u;
    if (!rl->p1 || !op_reuse_slots(rl->p1, s1))
        return 0u;
    RegSet nocl = {{0}};
    int32_t in0 = count_reuse_s(latch_r, &nocl, s0);
    CodeOp cp0 = *op;
    op_commute_reuse(&cp0, s1, &rl->clob, 1);
    op_reuse_slots(&cp0, sc);
    int32_t inc = count_reuse_s(latch_r, &nocl, sc);
    if (inc >= in0 && inc + count_reuse_s(sc, &rl->clob, s1) > in0 + count_reuse_s(s0, &rl->clob, s1)) {
        *op = cp0;
        memcpy(s0, sc, sizeof s1);
    }
    int32_t h2 = rl->p2 != NULL && op_reuse_slots(rl->p2, s2);
    if (h2)
        try_commute_mid_peer(rl, s1, s2);
    int32_t base = count_reuse_s(s0, &rl->clob, s1) + (h2 ? count_reuse_s(s1, &rl->clob2, s2) : 0);
    CodeOp cp = *rl->p1;
    op_commute_reuse(&cp, s0, &rl->clob, 1);
    op_reuse_slots(&cp, sc);
    if (count_reuse_s(s0, &rl->clob, sc) + (h2 ? count_reuse_s(sc, &rl->clob2, s2) : 0) > base) {
        *rl->p1 = cp;
        memcpy(s1, sc, sizeof s1);
    }
    for (uint32_t k = 0u; k < 3u; ++k) {
        if (s0[k] < 255u && s0[k] == s1[k] && !RS_HAS(rl->clob, s0[k]))
            reuse |= 1u << k;
    }
    return reuse;
}

static uint32_t tune_block_reuse(sk_oppp ops, size_t len, size_t i, uint32_t latch_r[3])
{
    sk_opp op = ops[i];
    uint32_t s0[3];
    if (is_reuse_fence_op(op)) {
        latch_r[0] = ISA_RZ;
        latch_r[1] = ISA_RZ;
        latch_r[2] = ISA_RZ;
        return 0u;
    }
    if (!op_reuse_slots(op, s0)) {
        if (!is_zero_gpr_uni_mov(op)) {
            latch_r[0] = ISA_RZ;
            latch_r[1] = ISA_RZ;
            latch_r[2] = ISA_RZ;
            return 0u;
        }
        for (uint32_t k = 0u; k < 3u; ++k) {
            if (latch_r[k] < 255u && OP_WR(op, latch_r[k]))
                latch_r[k] = ISA_RZ;
        }
        return 0u;
    }
    ReuseLookahead rl;
    scan_reuse_lookahead(ops, len, i, &rl);
    uint32_t reuse = eval_reuse_commutes(op, s0, latch_r, &rl);
    for (uint32_t k = 0u; k < 3u; ++k)
        latch_r[k] = (reuse & (1u << k)) != 0u ? s0[k] : ISA_RZ;
    return reuse;
}


static int32_t ur_or_urz(uint32_t r, sk_ci32 ur_of[256])
{
    if (r == ISA_RZ)
        return (int32_t)ISA_URZ;
    return r < 255u ? ur_of[r] : -1;
}

