#pragma once

typedef struct DomAluCand {
    sk_opp proto;
    size_t idx[16];
    uint16_t blk[16];
    uint8_t ldg[16], cnt;
} DomAluCand;
typedef const DomAluCand *sk_cdomalucand_p;

typedef struct DomInsItem {
    size_t pos;
    sk_opp op;
} DomInsItem;

typedef struct DomGraphCtx {
    const CfgLive *cl;
    sk_crsp bwr;
    sk_cu64p buwr;
    uint64_t (*dom)[CFG_DOM_W];
    const sk_i16p idom;
    const sk_u16p depth;
    uint32_t cap;
} DomGraphCtx;
typedef const DomGraphCtx *sk_cdomgraphctx_p;


static int32_t is_dom_hoist_op_elig(sk_copp op, uint64_t wucur)
{
    if (op->pred != ISA_PT || op->forced_wait || op->var_lat)
        return 0;
    if (op->is_store || op->is_bar || op->is_branch || op->is_exit)
        return 0;
    if (op->preads || op->pwrites || op->uwrites || !is_single_gpr_wr(op))
        return 0;
    if (op->kind == OP_MOV_U && op->b < 63u && (op->ureads & wucur) == 0ull)
        return 1;
    if (!(!op->ureads && !RS_EMP(op->reads)))
        return 0;
    switch (op->kind) {
    case OP_SHF_L_I: case OP_SHF_R_I: case OP_LOP3_I: case OP_LOP3_R:
    case OP_IADD3_I: case OP_IADD3_R: case OP_IMAD_I: case OP_IMAD_R:
    case OP_PRMT_I: case OP_F2FP_E4M3_UNPACK: case OP_F2FP_E2M1_UNPACK:
    case OP_F2FP_BF16_PACK: case OP_F2FP_E4M3_PACK: case OP_F2FP_E2M1_PACK:
    case OP_HADD2_F32_HALF: case OP_HMUL2_BF16_I: case OP_HMUL2_BF16_R:
    case OP_I2FP_U32: case OP_FADD_I: case OP_FADD_R: case OP_FMUL_I:
    case OP_FMUL_R: case OP_FFMA_I: case OP_FFMA_R: case OP_FMNMX_R:
        return 1;
    default:
        return 0;
    }
}


static void dom_record_cand_hit(sk_opp op, sk_csz i_b[2], uint8_t saw_ldg,
    DomAluCand cands[160], sk_szp nc)
{
    size_t i = i_b[0], b = i_b[1], ci = *nc;
    for (size_t c = 0u; c < *nc; ++c) {
        if (opt_pure_cse_eq(op, cands[c].proto)) {
            ci = c;
            break;
        }
    }
    if (ci == *nc && *nc < 160u)
        cands[(*nc)++] = (DomAluCand){ op, {0}, {0}, {0}, 0u };
    if (ci < *nc && cands[ci].cnt < 16u && (cands[ci].cnt == 0u || cands[ci].blk[cands[ci].cnt - 1u] != b)) {
        uint8_t k = cands[ci].cnt++;
        cands[ci].idx[k] = i;
        cands[ci].blk[k] = (uint16_t)b;
        cands[ci].ldg[k] = saw_ldg;
    }
}

static void dom_collect_block_cands(sk_ckcp kc, const CfgLive *cl, size_t b,
    DomAluCand cands[160], sk_szp nc)
{
    RegSet wcur;
    rset_clear(&wcur);
    uint64_t wucur = 0ull;
    uint8_t saw_ldg = 0u;
    for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i) {
        sk_opp op = kc->ops[i];
        if ((op->kind == OP_LDG || op->kind == OP_LDG256 || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32))
            saw_ldg = 1u;
        size_t i_b[2] = { i, b };
        if (is_dom_hoist_op_elig(op, wucur) && !RS_INT(op->reads, wcur))
            dom_record_cand_hit(op, i_b, saw_ldg, cands, nc);
        RS_OR(wcur, op->writes);
        wucur |= op->uwrites;
    }
}

static int32_t dom_validate_cand_sites(sk_kcp kc, const CfgLive *cl, sk_cdomalucand_p cand)
{
    int32_t rw_ok = 1;
    for (uint8_t k = 0u; k < cand->cnt; ++k) {
        if (!opt_pure_cse_eq(kc->ops[cand->idx[k]], cand->proto))
            return -1;
        uint16_t bk = cand->blk[k];
        if (!opt_try_rw_uses(kc, cand->idx[k], cl->bb_e[bk], &cl->lout[bk], 0u, 0))
            rw_ok = 0;
    }
    return (cand->proto->kind == OP_MOV_U && !rw_ok) ? -1 : rw_ok;
}

static int32_t dom_deepest_common_blk(sk_cdomalucand_p cand, sk_cdomgraphctx_p dg, sk_u8p any_ldg)
{
    size_t nw = (dg->cl->nb + 63u) >> 6u;
    uint64_t cd[CFG_DOM_W];
    for (size_t w = 0u; w < nw; ++w)
        cd[w] = ~0ull;
    *any_ldg = 0u;
    for (uint8_t k = 0u; k < cand->cnt; ++k) {
        uint16_t bk = cand->blk[k];
        *any_ldg |= cand->ldg[k];
        for (size_t w = 0u; w < nw; ++w)
            cd[w] &= dg->dom[bk][w];
        cd[bk >> 6u] &= ~(1ull << (bk & 63u));
    }
    int32_t d0 = -1;
    uint16_t best_dp = 0u;
    for (size_t x = 0u; x < dg->cl->nb; ++x) {
        if ((cd[x >> 6u] & (1ull << (x & 63u))) != 0u && dg->depth[x] > best_dp) {
            best_dp = dg->depth[x];
            d0 = (int32_t)x;
        }
    }
    return d0;
}

static int32_t dom_reads_live_unclobbered(sk_cdomalucand_p cand, size_t cur, sk_cdomgraphctx_p dg)
{
    sk_copp pr = cand->proto;
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (OP_RD(pr, r) && !RS_HAS(dg->cl->lout[cur], r))
            return 0;
    }
    int32_t any_lp = 0;
    for (uint8_t k = 0u; k < cand->cnt; ++k) {
        uint64_t uc = 0ull;
        int32_t lp = 0;
        RegSet clb = cfg_path_clobber_ex(dg->cl, dg->bwr, dg->buwr, cur, cand->blk[k], &uc, &lp);
        if (RS_INT(pr->reads, clb) || (pr->ureads & uc))
            return 0;
        any_lp |= lp;
    }
    return !any_lp;
}

static int32_t dom_has_pending_var_lat(sk_ckcp kc, size_t bs, size_t pos, sk_crsp reads)
{
    sk_oppp ops_ = kc->ops;
    RegSet vpend;
    rset_clear(&vpend);
    for (size_t i = bs; i < pos; ++i) {
        if (ops_[i]->pred == ISA_PT)
            RS_SUB(vpend, ops_[i]->reads);
        if (ops_[i]->var_lat)
            RS_OR(vpend, ops_[i]->writes);
    }
    return rset_intersects(reads, &vpend);
}

static int32_t dom_pick_insert_pos(sk_ckcp kc, sk_cdomalucand_p cand, sk_ci32 d0_ldg[2],
    sk_cdomgraphctx_p dg, sk_szp out_pos)
{
    const CfgLive * cl_ = dg->cl;
    for (int32_t cur = d0_ldg[0]; cur >= 0; cur = dg->idom[cur]) {
        if (!dom_reads_live_unclobbered(cand, (size_t)cur, dg))
            break;
        if (cl_->bb_e[cur] <= cl_->bb_s[cur] || cl_->bb_e[cur] < 2u)
            continue;
        sk_opp lc = kc->ops[cl_->bb_e[cur] - 1u];
        if (lc->kind != OP_BRA || lc->pred == ISA_PT)
            continue;
        size_t pos = cl_->bb_e[cur] - 1u;
        if (d0_ldg[1] && dom_has_pending_var_lat(kc, cl_->bb_s[cur], pos, &cand->proto->reads))
            continue;
        *out_pos = pos;
        return cur;
    }
    return -1;
}

static int32_t dom_try_hoist_cand(sk_kcp kc, DomAluCand *cand, sk_rsp used_r,
    sk_cdomgraphctx_p dg, DomInsItem *out_ins)
{
    if (cand->cnt < 2u)
        return 0;
    int32_t rw_ok = dom_validate_cand_sites(kc, dg->cl, cand);
    if (rw_ok < 0)
        return 0;
    uint8_t any_ldg = 0u;
    int32_t d0_ldg[2] = { dom_deepest_common_blk(cand, dg, &any_ldg), 0 };
    d0_ldg[1] = any_ldg;
    size_t best_pos = 0u;
    if (dom_pick_insert_pos(kc, cand, d0_ldg, dg, &best_pos) < 0)
        return 0;
    uint32_t fr = hoist_alloc_free_reg(used_r, dg->cap, 1u);
    if (fr >= 255u)
        return -1;
    sk_opp ho = KC_NEW(kc, CodeOp);
    *ho = *cand->proto;
    ho->a = fr;
    rset_clear(&ho->writes);
    OP_ADD_WR(ho, fr);
    *out_ins = (DomInsItem){ best_pos, ho };
    for (uint8_t k = 0u; k < cand->cnt; ++k) {
        uint16_t bk = cand->blk[k];
        if (rw_ok)
            opt_try_rw_uses(kc, cand->idx[k], dg->cl->bb_e[bk], &dg->cl->lout[bk], fr, 1);
        else
            opt_set_mov(kc->ops[cand->idx[k]], fr);
    }
    cand->cnt = 0u;
    return 1;
}

static void dom_collect_blk_writes(sk_ckcp kc, const CfgLive *cl, sk_rsp bwr, sk_u64p buwr)
{
    for (size_t b = 0u; b < cl->nb; ++b) {
        for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i) {
            sk_copp op = kc->ops[i];
            if (buwr)
                buwr[b] |= op->uwrites;
            if (!(op->pred == ISA_PT && op->kind == OP_MOV_R && op->a == op->b))
                RS_OR(bwr[b], op->writes);
        }
    }
}

static void dom_apply_hoist_insertions(sk_kcp kc, DomInsItem *ins, size_t nins)
{
    for (size_t a = 0u; a < nins; ++a) {
        insert_ops_at(kc, ins[a].pos, &ins[a].op, 1u);
        for (size_t b = a + 1u; b < nins; ++b) {
            if (ins[b].pos >= ins[a].pos)
                ins[b].pos++;
        }
    }
}

static void opt_hoist_dom_alu(sk_kcp kc, int32_t mode)
{
    CfgLive cl;
    cfg_build_liveness(kc, &cl);
    if (cl.nb < 2u || cl.nb > CFG_DOM_MAX) {
        cfg_free_liveness(&cl);
        return;
    }
    RegSet used_r, *bwr = SK_ZNEW(cl.nb, RegSet);
    uint32_t cap = opt_cliff_reg_cap(kc, &used_r, mode);
    uint64_t (*dom)[CFG_DOM_W] = skl2_xcalloc(cl.nb, sizeof *dom);
    sk_u64p buwr = SK_ZNEW(cl.nb, uint64_t);
    sk_i16p idom = skl2_xmalloc(cl.nb * sizeof *idom);
    sk_u16p depth = skl2_xmalloc(cl.nb * sizeof *depth);
    cfg_compute_idom(&cl, dom, idom, depth);
    dom_collect_blk_writes(kc, &cl, bwr, buwr);
    DomAluCand cands[160];
    size_t nc = 0u, nins = 0u;
    for (size_t b = 1u; b < cl.nb; ++b) {
        if (depth[b] >= 2u)
            dom_collect_block_cands(kc, &cl, b, cands, &nc);
    }
    DomGraphCtx dg = { &cl, bwr, buwr, dom, idom, depth, cap };
    DomInsItem ins[64];
    for (size_t c = 0u; c < nc && nins < 64u; ++c) {
        int32_t rc = dom_try_hoist_cand(kc, &cands[c], &used_r, &dg, &ins[nins]);
        if (rc < 0)
            break;
        if (rc > 0)
            nins++;
    }
    dom_apply_hoist_insertions(kc, ins, nins);
    skl2_xfree(depth);
    skl2_xfree(idom);
    skl2_xfree(buwr);
    skl2_xfree(dom);
    skl2_xfree(bwr);
    cfg_free_liveness(&cl);
}

static void sim_dom_kill_gpr(uint32_t w, EntryDom *ed)
{
    sk_oppp wdef_ = ed->wdef, def_ = ed->def;
    ed->kz[w] = 0u;
    def_[w] = NULL;
    wdef_[w & ~1u] = NULL;
    ed->wbase[w & ~1u] = 0xFFu;
    for (uint32_t k = 0u; k < 255u; ++k) {
        if (def_[k] && OP_RD(def_[k], w))
            def_[k] = NULL;
    }
    for (uint32_t k = 0u; k < 254u; k += 2u) {
        if (wdef_[k] && OP_RD(wdef_[k], w))
            wdef_[k] = NULL;
        if (ed->wbase[k] == (w & ~1u))
            ed->wbase[k] = 0xFFu;
    }
}

static void sim_dom_kill_op_writes(sk_copp op, EntryDom *ed)
{
    if (op->uwrites) {
        for (uint32_t k = 0u; k < 255u; ++k) {
            if (ed->def[k] && (ed->def[k]->ureads & op->uwrites))
                ed->def[k] = NULL;
        }
    }
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t wm = op->writes.w[wi]; wm; wm &= wm - 1u) {
            uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
            if (w < 255u)
                sim_dom_kill_gpr(w, ed);
        }
    }
}


static void sim_dom_commit_wide(sk_opp op, EntryDom *ed, int32_t rd_ok, int32_t w64, sk_ci32 wb_wd[2])
{
    if (!rd_ok)
        return;
    if (w64)
        ed->wdef[op->a] = op;
    if (wb_wd[0] >= 0) {
        ed->wbase[op->a] = (uint8_t)wb_wd[0];
        ed->wdisp[op->a] = wb_wd[1];
    }
}

static void sim_dom_step_op(uint32_t blk_threads, sk_opp op, EntryDom *ed, int32_t mode)
{
    if (op->pred == ISA_PT && op->kind == OP_MOV_R && op->a == op->b)
        return;
    int32_t clean_pt = !(op->pred != ISA_PT || op->is_store || op->is_bar) && (!op->pwrites && !op->uwrites);
    uint32_t nkz = (op->pred == ISA_PT && !op->is_store && !op->is_bar) ? opt_op_kz(op, ed->kz, blk_threads) : 0u;
    int32_t rd_ok = !op->preads && (!op->ureads || (op->kind == OP_MOV_U && op->b < 63u)),
        w_op = clean_pt && is_wide_def_candidate(op),
        w64 = w_op && !unit_in_rset(&op->reads, op->a, 2u), nwb = -1, nwd = 0;
    if (w_op && rd_ok)
        opt_match_wide_disp(op, ed->def, ed->kz, ed->wdef, ed->wbase, ed->wdisp, mode, 0, &nwb, &nwd);
    sim_dom_kill_op_writes(op, ed);
    if (!clean_pt)
        return;
    if (w_op) {
        int32_t wb_wd[2] = { nwb, nwd };
        sim_dom_commit_wide(op, ed, rd_ok, w64, wb_wd);
        return;
    }
    if (is_single_gpr_wr(op)) {
        int32_t can_def = !op->var_lat || (op->kind == OP_LDC && op->c == 32u) || op->kind == OP_S2R;
        ed->kz[op->a] = nkz;
        if (can_def && rd_ok && !OP_RD(op, op->a))
            ed->def[op->a] = op;
    }
}



static void inherit_idom_entry(const EntryDom *src, EntryDom *dst, sk_crsp clb, uint64_t uclb, int32_t full_prop)
{
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (rset_has(clb, r))
            continue;
        dst->kz[r] = src->kz[r];
        sk_opp sd = src->def[r];
        int32_t kind_ok = sd != NULL && (full_prop || sd->kind == OP_MOV_I || sd->kind == OP_MOV_U);
        if (kind_ok && !rset_intersects(&sd->reads, clb) && (sd->ureads & uclb) == 0ull)
            dst->def[r] = sd;
        if ((r & 1u) || r >= 254u || rset_has(clb, r + 1u))
            continue;
        if (full_prop && src->wdef[r] && !rset_intersects(&src->wdef[r]->reads, clb))
            dst->wdef[r] = src->wdef[r];
        if (src->wbase[r] < 254u && !unit_in_rset(clb, src->wbase[r], 2u)) {
            dst->wbase[r] = src->wbase[r];
            dst->wdisp[r] = src->wdisp[r];
        }
    }
}

static void sim_dom_block_mode(uint32_t blk_threads, int32_t mode, sk_opp snap, sk_csz range[2], EntryDom *ed)
{
    for (size_t i = range[0]; i < range[1]; ++i) {
        sk_opp op = &snap[i];
        if (op->kind == OP_LABEL || op->kind == OP_BSSY || op->kind == OP_BSYNC)
            continue;
        if (op->kind == OP_BRA || op->is_exit)
            break;
        sim_dom_step_op(blk_threads, op, ed, mode);
    }
}

typedef struct SpanRunCtx {
    sk_kcp kc;
    sk_cu32p use_cnt;
    const CfgLive *cl;
    const EntryDom *bd_in;
    sk_crsp bwr;
    int32_t mode;
} SpanRunCtx;

static void opt_run_span_ctx(const SpanRunCtx *sc, size_t s, size_t e)
{
    if (e <= s || !sc->cl->nb)
        return;
    size_t b0 = 0u;
    while (b0 + 1u < sc->cl->nb && sc->cl->bb_e[b0] <= s)
        b0++;
    size_t b1 = b0;
    while (b1 + 1u < sc->cl->nb && sc->cl->bb_s[b1 + 1u] < e)
        b1++;
    RegSet ubw = sc->bwr[b0], empty_k;
    rset_clear(&empty_k);
    for (size_t b = b0 + 1u; b <= b1; ++b)
        RS_OR(ubw, sc->bwr[b]);
    const EntryDom *ed = (sc->bd_in && s > 0u && b0 > 0u) ? &sc->bd_in[b0] : NULL;
    opt_process_block(sc->kc->ops + s, e - s, sc->use_cnt, sc->kc->kdef->block,
        ed, &empty_k, &ubw, &sc->cl->lin[b0], &sc->cl->lout[b1], sc->mode);
}

static void count_all_reg_reads(sk_ckcp kc, uint32_t use_cnt[256])
{
    memset(use_cnt, 0, 256u * sizeof(uint32_t));
    for (size_t i = 0u; i < kc->op_len; ++i) {
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            for (uint64_t m = kc->ops[i]->reads.w[wi]; m; m &= m - 1u) {
                uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m);
                if (r < 255u)
                    use_cnt[r]++;
            }
        }
    }
}

static void step_cfg_dom_depth(sk_ckcp kc, sk_opp snap, size_t dp,
    EntryDom *bd_io[2], sk_cdomgraphctx_p dg)
{
    for (size_t b = 0u; b < dg->cl->nb; ++b) {
        if (dg->depth[b] != dp)
            continue;
        if (b > 0u && dg->idom[b] >= 0) {
            size_t d = (size_t)dg->idom[b];
            uint64_t uclb = 0ull;
            RegSet clb = cfg_path_clobber_ex(dg->cl, dg->bwr, dg->buwr, d, b, &uclb, NULL);
            inherit_idom_entry(&bd_io[1][d], &bd_io[0][b], &clb, uclb, kc->opt_mode >= 3 || !d);
        }
        bd_io[1][b] = bd_io[0][b];
        size_t rng[2] = { dg->cl->bb_s[b], dg->cl->bb_e[b] };
        sim_dom_block_mode(kc->kdef->block, kc->opt_mode, snap, rng, &bd_io[1][b]);
    }
}

static void build_cfg_dom_with_mode(sk_kcp kc, sk_opp snap, const CfgLive *cl,
    EntryDom *bd_in, sk_rsp bwr)
{
    size_t nb_ = cl->nb;
    for (size_t b = 0u; b < nb_; ++b)
        memset(bd_in[b].wbase, 0xFF, sizeof bd_in[b].wbase);
    dom_collect_blk_writes(kc, cl, bwr, NULL);
    if (!nb_ || nb_ > CFG_DOM_MAX)
        return;
    uint64_t (*dom)[CFG_DOM_W] = skl2_xcalloc(nb_, sizeof *dom);
    sk_u64p buwr = SK_ZNEW(nb_, uint64_t);
    sk_i16p idom = skl2_xmalloc(nb_ * sizeof *idom);
    sk_u16p depth = skl2_xmalloc(nb_ * sizeof *depth);
    for (size_t b = 0u; b < nb_; ++b) {
        for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i)
            buwr[b] |= kc->ops[i]->uwrites;
    }
    cfg_compute_idom(cl, dom, idom, depth);
    EntryDom *bd_out = SK_ZNEW(nb_, EntryDom);
    DomGraphCtx dg = { cl, bwr, buwr, dom, idom, depth, 0u };
    EntryDom *bd_io[2] = { bd_in, bd_out };
    for (size_t dp = 1u; dp <= nb_; ++dp)
        step_cfg_dom_depth(kc, snap, dp, bd_io, &dg);
    skl2_xfree(bd_out);
    skl2_xfree(depth);
    skl2_xfree(idom);
    skl2_xfree(buwr);
    skl2_xfree(dom);
}

static void opt_lower_uniform_alu(sk_kcp kc);

static void opt_run_all_spans(const SpanRunCtx *sc)
{
    size_t bs = 0u;
    for (size_t i = 0u; i < sc->kc->op_len; ++i) {
        sk_opp op = sc->kc->ops[i];
        if (op->kind == OP_LABEL || op->kind == OP_BRA || op->is_exit || op->kind == OP_BSYNC) {
            opt_run_span_ctx(sc, bs, (op->kind == OP_BRA || op->kind == OP_EXIT) ? (i + 1u) : i);
            bs = i + 1u;
        }
    }
    opt_run_span_ctx(sc, bs, sc->kc->op_len);
}

static void optimize_ops_pass(sk_kcp kc, int32_t pass, int32_t mode)
{
    uint32_t use_cnt[256];
    if (pass == 2)
        opt_lower_uniform_alu(kc);
    if (pass == 1 || pass == 2)
        opt_compact_regs(kc, 0);
    if (pass == 2 && mode >= 3)
        opt_hoist_dom_alu(kc, mode);
    count_all_reg_reads(kc, use_cnt);
    if (pass == 2 && mode >= 3) {
        opt_hoist_const_movs(kc, use_cnt, mode);
        count_all_reg_reads(kc, use_cnt);
    }
    CfgLive cl;
    cfg_build_liveness(kc, &cl);
    size_t nbz = cl.nb > 0u ? cl.nb : 1u, bs = 0u;
    sk_opp dom_snap = skl2_xmalloc((kc->op_len > 0u ? kc->op_len : 1u) * sizeof(CodeOp));
    EntryDom *bd_in = SK_ZNEW(nbz, EntryDom);
    sk_rsp bwr = SK_ZNEW(nbz, RegSet);
    for (size_t i = 0u; i < kc->op_len; ++i)
        dom_snap[i] = *kc->ops[i];
    build_cfg_dom_with_mode(kc, dom_snap, &cl, bd_in, bwr);
    SpanRunCtx sc = { kc, use_cnt, &cl, bd_in, bwr, mode };
    (void)bs;
    opt_run_all_spans(&sc);
    skl2_xfree(dom_snap);
    skl2_xfree(bd_in);
    skl2_xfree(bwr);
    cfg_free_liveness(&cl);
    opt_eliminate_dead_writes(kc, mode);
    opt_clean_cfg(kc);
}

static void optimize_ops(sk_kcp kc, int32_t mode)
{
    kc->opt_mode = mode;
    opt_clean_cfg(kc);
    for (int32_t pass = 0; pass < 4; ++pass)
        optimize_ops_pass(kc, pass, mode);
    opt_compact_regs(kc, 0);
    opt_clean_cfg(kc);
}

static int32_t breaks_warp_convergence(sk_copp op)
{
    if (op->kind == OP_LABEL || op->is_branch || op->is_exit)
        return 1;
    return op->kind == OP_BSSY || op->is_store;
}


static int32_t step_warp_conv_op(sk_copp op, sk_i32p wconv)
{
    OpKind kind_ = op->kind;
    if (breaks_warp_convergence(op)) {
        *wconv = 0;
        return 1;
    }
    if (((kind_ == OP_BAR_SYNC || kind_ == OP_BSYNC) || (kind_ == OP_WARPSYNC_ALL && !op->flags))) {
        *wconv = 1;
        return 1;
    }
    if (kind_ == OP_WARPSYNC_ALL && op->flags == 1) {
        if (*wconv && !op->forced_wait)
            return 0;
        *wconv = 1;
    }
    return 1;
}

static void prune_redundant_warpsyncs(sk_kcp kc)
{
    int32_t wconv = 1;
    size_t wout = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        sk_opp op = kc->ops[i];
        if (op->kind == OP_MOV_R && op->a == op->b) {
            if (!op->forced_wait)
                continue;
            op = MKNOP1(kc, op->forced_wait);
        }
        if (step_warp_conv_op(op, &wconv))
            kc->ops[wout++] = op;
    }
    kc->op_len = wout;
}

static int32_t is_sched_fence_op(sk_copp op)
{
    if (op->kind == OP_LABEL || op->is_branch || op->is_exit)
        return 1;
    return op->is_bar || op->forced_wait != 0u;
}

static void reorder_ops(sk_kcp kc, int32_t allow_reuse, int32_t post_phys)
{
    if (!kc->op_len)
        return;
    prune_redundant_warpsyncs(kc);
    sk_oppp out = skl2_xmalloc(kc->op_len * sizeof(sk_opp));
    size_t olen = 0u, bstart = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        sk_opp op = kc->ops[i];
        if (op->kind == OP_MOV_R && op->a == op->b) {
            if (!op->forced_wait)
                continue;
            op = MKNOP1(kc, op->forced_wait);
        }
        if (is_sched_fence_op(op)) {
            if (i > bstart) {
                list_schedule_block(kc->ops + bstart, i - bstart, out + olen, allow_reuse, op, post_phys);
                olen += i - bstart;
            }
            out[olen++] = op;
            bstart = i + 1u;
        }
    }
    if (kc->op_len > bstart) {
        list_schedule_block(kc->ops + bstart, kc->op_len - bstart, out + olen, allow_reuse, NULL, post_phys);
        olen += kc->op_len - bstart;
    }
    memcpy(kc->ops, out, olen * sizeof(sk_opp));
    skl2_xfree(out);
}

