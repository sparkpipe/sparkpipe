#pragma once

static uint8_t op_used_bar_bits(sk_copp op)
{
    uint8_t wb = op->wr < 6u ? (uint8_t)(1u << op->wr) : 0u, rb = op->rd < 6u ? (uint8_t)(1u << op->rd) : 0u;
    return (uint8_t)(wb | rb);
}

static int32_t wait_nop_can_fold(sk_copp op, sk_copp nxt)
{
    if (op->kind != OP_NOP || !op->wait || !can_piggyback_on_op(nxt))
        return 0;
    return (op->wait & op_used_bar_bits(nxt)) == 0u;
}

static void fold_forward_wait_nops(sk_vcp ops)
{
    sk_vpp items_ = ops->items;
    size_t w = 0u;
    for (size_t i = 0u; i < ops->len; ++i) {
        sk_opp op = items_[i];
        int32_t prev_ok = !w || ((sk_opp)items_[w - 1u])->kind != OP_BAR_SYNC;
        sk_opp nxt = (i + 1u < ops->len) ? (sk_opp)items_[i + 1u] : NULL;
        if (prev_ok && wait_nop_can_fold(op, nxt)) {
            nxt->wait |= op->wait;
            continue;
        }
        items_[w++] = op;
    }
    ops->len = w;
}

static void sb_compute_loop_headers(const OpCfg *g, sk_i32p hdr_of)
{
    for (size_t b = 0u; b < g->nb; ++b)
        hdr_of[b] = -1;
    for (size_t eb = 0u; eb < g->nb; ++eb) {
        for (int32_t k = 0; k < 2; ++k) {
            int32_t sb = g->succ[eb][k];
            if (sb < 0 || sb > (int32_t)eb)
                continue;
            for (size_t m = (size_t)sb; m <= eb; ++m) {
                if (sb > hdr_of[m])
                    hdr_of[m] = sb;
            }
        }
    }
}

static void sb_assign_initial_bars(sk_kcp kc, const OpCfg *g, BarPassCfg *cfg)
{
    size_t nb_ = g->nb;
    sk_i32p hdr_of = skl2_xmalloc((nb_ > 0u ? nb_ : 1u) * sizeof(int32_t));
    sb_compute_loop_headers(g, hdr_of);
    sk_barstate_p in_a = skl2_xcalloc(nb_, sizeof(BarState));
    for (size_t b = 0u; b < nb_; ++b) {
        BarState cur = in_a[b];
        bar_step_block(kc, g->blk_s[b], g->blk_e[b], &cur, cfg, 0u, (hdr_of[b] >= 0 ? &in_a[hdr_of[b]] : NULL), NULL);
        for (int32_t k = 0; k < 2; ++k) {
            if (g->succ[b][k] > (int32_t)b)
                bar_meet(&in_a[g->succ[b][k]], &cur, cfg->bar_cap);
        }
    }
    skl2_xfree(in_a);
    skl2_xfree(hdr_of);
    cfg->assign_bars = 0;
}

static void sb_solve_bar_fixpoint(sk_kcp kc, const OpCfg *g, BarPassCfg *cfg,
    sk_cu8p back_gen, sk_barstate_p in_b)
{
    for (int32_t changed = 1; changed;) {
        changed = 0;
        for (size_t b = 0u; b < g->nb; ++b) {
            BarState cur = in_b[b];
            bar_step_block(kc, g->blk_s[b], g->blk_e[b], &cur, cfg, back_gen[b], NULL, NULL);
            for (int32_t k = 0; k < 2; ++k) {
                if (g->succ[b][k] >= 0 && bar_meet(&in_b[g->succ[b][k]], &cur, cfg->bar_cap))
                    changed = 1;
            }
        }
    }
}

static uint8_t sb_span_saturated_gens(sk_ckcp kc, sk_csz se[2],
    sk_cbarstate_p hdr_b, const BarPassCfg *cfg)
{
    sk_oppp ops_ = kc->ops;
    uint8_t bg = 0u, sat = 0u;
    for (size_t k = se[0]; k < se[1]; ++k) {
        if (ops_[k]->var_lat)
            bg |= (uint8_t)(1u << ops_[k]->wr);
        if (op_uses_rd_bar(ops_[k]))
            bg |= (uint8_t)(1u << ops_[k]->rd);
    }
    for (uint32_t s = 0u; s < SKL2_BAR_COUNT; ++s) {
        if (hdr_b->bar_count[s] >= cfg->bar_cap)
            sat |= (uint8_t)(1u << s);
    }
    return (uint8_t)(bg & sat & cfg->dyn_mask);
}

static int32_t sb_detect_backedge_gens(sk_ckcp kc, const OpCfg *g, const BarPassCfg *cfg,
    sk_cbarstate_p in_b, sk_u8p back_gen)
{
    int32_t need_bg = 0;
    for (size_t b = 0u; b < g->nb; ++b) {
        sk_opp last = kc->ops[g->blk_e[b] - 1u];
        if (last->kind != OP_BRA)
            continue;
        int32_t tb = (int32_t)(intptr_t)SK_MG(g->lbl_blk, last->target_label) - 1;
        if (tb < 0 || tb > (int32_t)b)
            continue;
        size_t se[2] = { g->blk_s[tb], g->blk_e[b] };
        back_gen[b] = sb_span_saturated_gens(kc, se, &in_b[tb], cfg);
        if (back_gen[b])
            need_bg = 1;
    }
    return need_bg;
}

static void resolve_scoreboards(sk_kcp kc, sk_vcp real_ops)
{
    if (!kc->op_len)
        return;
    int32_t min_forced = 6, reserve_sb0 = 0;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        int8_t fw = kc->ops[i]->forced_wr;
        if (!fw)
            reserve_sb0 = 1;
        else if (fw > 0 && fw < min_forced)
            min_forced = fw;
    }
    uint32_t dyn_bars = (uint32_t)min_forced, min_wr = reserve_sb0 ? 1u : 0u;
    if (dyn_bars <= min_wr + 1u)
        skl2_fail(kc->err, "E_PIPELINE_SHAPE", kc->file, kc->cur_line,
            "pipeline stage count leaves no dynamic scoreboard when ldgdepbar reserves SB0");
    BarPassCfg cfg = { min_wr, dyn_bars - 1u, dyn_bars - 1u, min_wr, 32u, (uint8_t)((1u << dyn_bars) - 1u), 1 };
    OpCfg g;
    op_cfg_build(kc->ops, kc->op_len, &g);
    mark_needed_rd_bars(kc, &g);
    sb_assign_initial_bars(kc, &g, &cfg);
    sk_u8p back_gen = skl2_xcalloc(g.nb, sizeof(uint8_t));
    sk_barstate_p in_b = skl2_xcalloc(g.nb, sizeof(BarState));
    sb_solve_bar_fixpoint(kc, &g, &cfg, back_gen, in_b);
    if (sb_detect_backedge_gens(kc, &g, &cfg, in_b, back_gen)) {
        memset(in_b, 0, g.nb * sizeof(BarState));
        sb_solve_bar_fixpoint(kc, &g, &cfg, back_gen, in_b);
    }
    for (size_t b = 0u; b < g.nb; ++b) {
        BarState cur = in_b[b];
        bar_step_block(kc, g.blk_s[b], g.blk_e[b], &cur, &cfg, back_gen[b], NULL, real_ops);
    }
    fold_forward_wait_nops(real_ops);
    skl2_xfree(in_b);
    skl2_xfree(back_gen);
    op_cfg_free(&g);
}

typedef struct SmemRd {
    uint8_t n, pp[8];
    uint32_t lo[8], hi[8];
} SmemRd;

static int32_t smem_rd_add(SmemRd *r, uint32_t lo, uint32_t hi, uint8_t pp)
{
    sk_u8p pp_ = r->pp;
    sk_u32p lo_ = r->lo, hi_ = r->hi;
    for (uint8_t i = 0u; i < r->n; ++i) {
        if (pp_[i] == pp && lo >= lo_[i] && hi <= hi_[i])
            return 0;
    }
    for (uint8_t i = 0u; i < r->n; ++i) {
        if (pp_[i] == pp && lo <= hi_[i] && hi >= lo_[i]) {
            if (lo < lo_[i])
                lo_[i] = lo;
            if (hi > hi_[i])
                hi_[i] = hi;
            return 1;
        }
    }
    if (r->n == 8u) {
        lo_[7] = 0u;
        hi_[7] = 0x3FFFFFFFu;
        pp_[7] = 0u;
        return 1;
    }
    lo_[r->n] = lo;
    hi_[r->n] = hi;
    pp_[r->n++] = pp;
    return 1;
}

static int32_t smem_rd_hit(const SmemRd *r, uint32_t lo, uint32_t hi, uint8_t wr_pp)
{
    for (uint8_t i = 0u; i < r->n; ++i) {
        if (lo <= r->hi[i] && hi >= r->lo[i] && !(r->pp[i] != 0u && wr_pp == (uint8_t)(r->pp[i] ^ 1u)))
            return 1;
    }
    return 0;
}

static uint32_t ur_b_lo(uint32_t u, sk_cu32 mn[320], sk_cu32 mx[320])
{
    if (u == ISA_URZ || u >= 63u)
        return 0u;
    return mn[256u + u] <= mx[256u + u] ? mn[256u + u] : 0u;
}

static uint32_t ur_b_hi(uint32_t u, sk_cu32 mn[320], sk_cu32 mx[320], sk_cu32 kz[320])
{
    if (u == ISA_URZ)
        return 0u;
    if (u < 63u && mn[256u + u] <= mx[256u + u])
        return mx[256u + u];
    return ~(u < 63u ? kz[256u + u] : 0u);
}

static uint32_t gpr_b_lo(uint32_t r, sk_cu32 mn[320], sk_cu32 mx[320])
{
    if (r == ISA_RZ || r >= 255u)
        return 0u;
    return mn[r] <= mx[r] ? mn[r] : 0u;
}

static uint32_t gpr_b_hi(uint32_t r, sk_cu32 mn[320], sk_cu32 mx[320], sk_cu32 kz[320])
{
    if (r == ISA_RZ)
        return 0u;
    if (r < 255u && mn[r] <= mx[r])
        return mx[r];
    return ~reg_kz(kz, r);
}

typedef struct OpBoundsCtx {
    sk_cu32p mn, mx, kz;
    const sk_i8p pv;
    uint32_t blk_t, nk;
    sk_u32p out_mn, out_mx;
} OpBoundsCtx;

static void eval_sel_bounds(int8_t p, int32_t flags, sk_cu32 lhs[2], sk_cu32 rhs[2], uint32_t out[2])
{
    if (p >= 0) {
        int32_t cb = p ^ (flags & 1);
        out[0] = cb ? lhs[0] : rhs[0];
        out[1] = cb ? lhs[1] : rhs[1];
    } else {
        out[0] = lhs[0] < rhs[0] ? lhs[0] : rhs[0];
        out[1] = lhs[1] > rhs[1] ? lhs[1] : rhs[1];
    }
}

static int32_t eval_lop_imm_bounds(uint32_t lut, uint32_t imm, uint32_t lb, uint32_t hb, uint32_t out[2])
{
    if (lut == 0xFCu) {
        out[0] = lb | imm;
        out[1] = hb | imm;
        return 1;
    }
    if (lut == 0xC0u) {
        out[1] = hb < imm ? hb : imm;
        return 1;
    }
    if (lut == 0x3Cu && lb == hb) {
        out[0] = lb ^ imm;
        out[1] = out[0];
        return 1;
    }
    return 0;
}

static int32_t op_bounds_lop_sel(sk_copp op, sk_cu32 b_lh[2], sk_cu32 c_lh[2],
    const int8_t pv[8], uint32_t out[2])
{
    if (op->kind == OP_LOP3_I && op->c == ISA_RZ && eval_lop_imm_bounds(op->d, op->imm, b_lh[0], b_lh[1], out))
        return 1;
    if (op->kind == OP_SEL_I && op->c < 8u) {
        uint32_t imm_lh[2] = { op->imm, op->imm };
        eval_sel_bounds(op->c == 7u ? 1 : pv[op->c], op->flags, b_lh, imm_lh, out);
        return 1;
    }
    if (op->kind == OP_SEL_R && op->d < 8u) {
        eval_sel_bounds(op->d == 7u ? 1 : pv[op->d], op->flags, b_lh, c_lh, out);
        return 1;
    }
    return 0;
}

static void op_bounds_arith(sk_copp op, sk_cu32 b_lh[2], sk_cu32 c_lh[2],
    const OpBoundsCtx *c, uint32_t out[2])
{
    OpKind kind_ = op->kind;
    int32_t flags_ = op->flags;
    uint32_t lb = b_lh[0], hb = b_lh[1], lc = c_lh[0], hc = c_lh[1];
    if (kind_ == OP_SHF_R_I && !flags_ && op->b < 32u) {
        out[0] = lc >> op->b;
        out[1] = hc >> op->b;
    } else if (is_plain_shl_op(op) && op->imm < 32u && ((uint64_t)hb << op->imm) <= 0x7FFFFFFFull) {
        out[0] = lb << op->imm;
        out[1] = hb << op->imm;
    } else if (kind_ == OP_IADD3_I && !flags_ && (uint64_t)hb + op->imm + hc <= 0x7FFFFFFFull) {
        out[0] = lb + op->imm + lc;
        out[1] = hb + op->imm + hc;
    } else if (kind_ == OP_IADD3_R && !flags_) {
        uint32_t ld = gpr_b_lo(op->d, c->mn, c->mx), hd = gpr_b_hi(op->d, c->mn, c->mx, c->kz);
        if ((uint64_t)hb + hc + hd <= 0x7FFFFFFFull) {
            out[0] = lb + lc + ld;
            out[1] = hb + hc + hd;
        }
    } else if (kind_ == OP_IMAD_I && !flags_ && (uint64_t)hb * op->imm + hc <= 0x7FFFFFFFull) {
        out[0] = lb * op->imm + lc;
        out[1] = hb * op->imm + hc;
    }
}

static void opt_op_bounds_ctx(sk_copp op, const OpBoundsCtx *c)
{
    OpKind kind_ = op->kind;
    uint32_t b_ = op->b;
    sk_cu32p mx_ = c->mx, mn_ = c->mn;
    uint32_t b_lh[2] = { gpr_b_lo(b_, mn_, mx_), gpr_b_hi(b_, mn_, mx_, c->kz) };
    uint32_t c_lh[2] = { gpr_b_lo(op->c, mn_, mx_), gpr_b_hi(op->c, mn_, mx_, c->kz) };
    uint32_t out[2] = { 0u, ~c->nk };
    if (kind_ == OP_MOV_I) {
        out[0] = op->imm;
        out[1] = op->imm;
    } else if (kind_ == OP_MOV_R) {
        out[0] = b_lh[0];
        out[1] = b_lh[1];
    } else if (kind_ == OP_MOV_U) {
        out[0] = ur_b_lo(b_, mn_, mx_);
        out[1] = ur_b_hi(b_, mn_, mx_, c->kz);
    } else if (kind_ == OP_S2R && (b_ == ISA_SR_LANEID || (b_ == ISA_SR_TID_X && c->blk_t > 0u))) {
        out[1] = b_ == ISA_SR_LANEID ? 31u : (c->blk_t - 1u);
    } else if (!op_bounds_lop_sel(op, b_lh, c_lh, c->pv, out)) {
        op_bounds_arith(op, b_lh, c_lh, c, out);
    }
    *c->out_mn = out[0];
    *c->out_mx = out[1] < ~c->nk ? out[1] : ~c->nk;
}

#define opt_op_bounds(op, mn, mx, kz, pv, bt, nk, omn, omx) \
    opt_op_bounds_ctx((op), &(OpBoundsCtx){ (mn), (mx), (kz), (pv), (bt), (nk), (omn), (omx) })

static void war_eval_setp_pair(sk_cu32 lhs[2], sk_cu32 rhs[2], uint32_t cmp, int32_t is_u, sk_i8p out_p)
{
    *out_p = -1;
    if (cmp < 1u || cmp > 6u)
        return;
    if (lhs[0] == lhs[1] && rhs[0] == rhs[1]) {
        *out_p = (int8_t)opt_eval_icmp(lhs[0], rhs[0], cmp, is_u);
        return;
    }
    int32_t eq_ne = is_u && (cmp == ISA_CMP_EQ || cmp == ISA_CMP_NE) && rhs[0] == rhs[1];
    if (eq_ne && lhs[0] <= lhs[1] && (rhs[0] < lhs[0] || rhs[0] > lhs[1]))
        *out_p = (int8_t)(cmp == ISA_CMP_NE);
}


typedef struct WarStepCtx {
    sk_u32p kz, mn, mx;
    sk_i8p pv;
    uint32_t blk_t;
} WarStepCtx;
typedef const WarStepCtx *sk_cwarstepctx_p;

static uint32_t ur_kz_val(uint32_t u, sk_cu32 kz[320])
{
    if (u == ISA_URZ)
        return ~0u;
    return u < 63u ? kz[256u + u] : 0u;
}

static void war_step_gpr_bounds(sk_copp op, sk_cwarstepctx_p c)
{
    sk_u32p kz_ = c->kz;
    if (op->pred == ISA_PT && is_single_gpr_wr(op)) {
        uint32_t nk = op->kind == OP_MOV_U ? ur_kz_val(op->b, kz_) : opt_op_kz(op, kz_, c->blk_t);
        opt_op_bounds(op, c->mn, c->mx, kz_, c->pv, c->blk_t, nk, &c->mn[op->a], &c->mx[op->a]);
        kz_[op->a] = nk;
        return;
    }
    for (uint32_t w = 0u; w < 255u; ++w) {
        if (RS_HAS(op->writes, w)) {
            kz_[w] = 0u;
            c->mn[w] = 0u;
            c->mx[w] = ~0u;
        }
    }
}

static void war_clear_written_preds(uint32_t pwrites, sk_cwarstepctx_p c)
{
    for (uint32_t p = 0u; p < 7u; ++p) {
        if ((pwrites & (1u << p)) != 0u)
            c->pv[p] = -1;
    }
}

static void war_step_pred_bounds(sk_copp op, sk_cwarstepctx_p c)
{
    sk_u32p mx_ = c->mx, mn_ = c->mn;
    OpKind kind_ = op->kind;
    if (op->pred == ISA_PT && (kind_ == OP_ISETP_I || kind_ == OP_ISETP_R) && op->a < 7u) {
        uint32_t rb = kind_ == OP_ISETP_I ? op->imm : gpr_b_lo(op->c, mn_, mx_),
            rh = kind_ == OP_ISETP_I ? op->imm : gpr_b_hi(op->c, mn_, mx_, c->kz);
        war_eval_setp_pair((uint32_t[2]){ (gpr_b_lo(op->b, mn_, mx_)), (gpr_b_hi(op->b, mn_, mx_, c->kz)) },
            (uint32_t[2]){ rb, rh }, (kind_ == OP_ISETP_I ? op->c : op->d), (op->flags != 0), (&c->pv[op->a]));
    } else if (op->pwrites) {
        war_clear_written_preds(op->pwrites, c);
    }
}

static void war_step_gpr_and_preds(sk_copp op, sk_cwarstepctx_p c)
{
    sk_u32p mx_ = c->mx, mn_ = c->mn;
    OpKind kind_ = op->kind;
    war_step_gpr_bounds(op, c);
    war_step_pred_bounds(op, c);
    if (op->pred == ISA_PT && (kind_ == OP_UISETP_I || kind_ == OP_UISETP_R) && !op->a) {
        uint32_t rb = kind_ == OP_UISETP_I ? op->imm : ur_b_lo(op->c, mn_, mx_),
            rh = kind_ == OP_UISETP_I ? op->imm : ur_b_hi(op->c, mn_, mx_, c->kz);
        war_eval_setp_pair((uint32_t[2]){ (ur_b_lo(op->b, mn_, mx_)), (ur_b_hi(op->b, mn_, mx_, c->kz)) },
            (uint32_t[2]){ rb, rh }, (kind_ == OP_UISETP_I ? op->c : op->d), (op->flags != 0), (&c->pv[7]));
    } else if ((op->uwrites >> 63u)) {
        c->pv[7] = -1;
    }
}

static int32_t war_eval_ureg_arith(sk_copp op, sk_cwarstepctx_p c, uint32_t out_lhk[3])
{
    sk_u32p mx_ = c->mx, mn_ = c->mn;
    OpKind kind_ = op->kind;
    uint32_t lb = ur_b_lo(op->b, mn_, mx_), hb = ur_b_hi(op->b, mn_, mx_, c->kz),
        lc = ur_b_lo(op->c, mn_, mx_), hc = ur_b_hi(op->c, mn_, mx_, c->kz),
        ld = ur_b_lo(op->d, mn_, mx_), hd = ur_b_hi(op->d, mn_, mx_, c->kz);
    if (kind_ == OP_UIADD3_I && !op->flags && (uint64_t)hb + op->imm + hc <= 0x7FFFFFFFull) {
        out_lhk[0] = lb + op->imm + lc;
        out_lhk[1] = hb + op->imm + hc;
        return 1;
    }
    if (kind_ == OP_UIADD3_R && !op->flags && (uint64_t)hb + hc + hd <= 0x7FFFFFFFull) {
        out_lhk[0] = lb + lc + ld;
        out_lhk[1] = hb + hc + hd;
        return 1;
    }
    if (kind_ == OP_UIMAD_I && (uint64_t)hb * op->imm + hc <= 0x7FFFFFFFull) {
        out_lhk[0] = lb * op->imm + lc;
        out_lhk[1] = hb * op->imm + hc;
        return 1;
    }
    if (kind_ == OP_USHF_L_I && op->c == ISA_URZ && op->imm < 32u && ((uint64_t)hb << op->imm) <= 0x7FFFFFFFull) {
        out_lhk[0] = lb << op->imm;
        out_lhk[1] = hb << op->imm;
        return 1;
    }
    if (kind_ == OP_USHF_R_I && !op->flags && op->b < 32u) {
        out_lhk[0] = lc >> op->b;
        out_lhk[1] = hc >> op->b;
        return 1;
    }
    return 0;
}

static int32_t war_eval_ureg_op(sk_copp op, sk_cwarstepctx_p c, uint32_t out_lhk[3])
{
    OpKind kind_ = op->kind;
    sk_u32p mx_ = c->mx, mn_ = c->mn, kz_ = c->kz;
    uint32_t b_ = op->b, lb = ur_b_lo(b_, mn_, mx_), hb = ur_b_hi(b_, mn_, mx_, kz_);
    out_lhk[0] = 0u;
    out_lhk[1] = ~0u;
    out_lhk[2] = 0u;
    if (kind_ == OP_UMOV_I) {
        out_lhk[0] = op->imm;
        out_lhk[1] = op->imm;
        return 1;
    }
    if (kind_ == OP_UMOV_R) {
        out_lhk[0] = lb;
        out_lhk[1] = hb;
        out_lhk[2] = ur_kz_val(b_, kz_);
        return 1;
    }
    if (kind_ == OP_R2UR) {
        out_lhk[0] = gpr_b_lo(b_, mn_, mx_);
        out_lhk[1] = gpr_b_hi(b_, mn_, mx_, kz_);
        out_lhk[2] = reg_kz(kz_, b_);
        return 1;
    }
    if (kind_ == OP_ULOP3_I && op->c == ISA_URZ && eval_lop_imm_bounds(op->d, op->imm, lb, hb, out_lhk))
        return 1;
    return war_eval_ureg_arith(op, c, out_lhk);
}

static void war_commit_ureg_bounds(sk_copp op, sk_cwarstepctx_p c, uint32_t out_lhk[3])
{
    sk_i8p pv_ = c->pv;
    sk_u32p mx_ = c->mx, mn_ = c->mn;
    if (out_lhk[0] == out_lhk[1])
        out_lhk[2] = ~out_lhk[0];
    uint32_t u = 256u + op->a;
    if (op->pred == ISA_PT || (pv_[7] >= 0 && (pv_[7] ^ (op->pred_neg & 1)))) {
        if (op->pred == ISA_PT || (pv_[7] ^ (op->pred_neg & 1))) {
            mn_[u] = out_lhk[0];
            mx_[u] = out_lhk[1];
            c->kz[u] = out_lhk[2];
        }
        return;
    }
    if (pv_[7] >= 0)
        return;
    uint32_t ol = ur_b_lo(op->a, mn_, mx_), oh = ur_b_hi(op->a, mn_, mx_, c->kz);
    mn_[u] = ol < out_lhk[0] ? ol : out_lhk[0];
    mx_[u] = oh > out_lhk[1] ? oh : out_lhk[1];
    c->kz[u] &= out_lhk[2];
}

static void war_step_op_ctx(sk_copp op, sk_cwarstepctx_p c)
{
    war_step_gpr_and_preds(op, c);
    uint64_t ur_mask = op->uwrites & ((1ull << 63u) - 1ull);
    if (!ur_mask)
        return;
    uint32_t out_lhk[3];
    if (op->a < 63u && (op->pred == ISA_PT || op->pred == 8u) && war_eval_ureg_op(op, c, out_lhk)) {
        war_commit_ureg_bounds(op, c, out_lhk);
        return;
    }
    for (uint64_t m = ur_mask; m != 0ull; m &= m - 1ull) {
        uint32_t u = 256u + (uint32_t)__builtin_ctzll(m);
        c->kz[u] = 0u;
        c->mn[u] = 0u;
        c->mx[u] = ~0u;
    }
}

#define war_step_op_state(op, kz, mn, mx, pv, bt) \
    war_step_op_ctx((op), &(WarStepCtx){ (kz), (mn), (mx), (pv), (bt) })

static uint32_t smem_op_byte_width(sk_copp op)
{
    if (op->kind == OP_STS)
        return (uint32_t)sts_slot_width(op->flags) * 4u;
    if (op->kind == OP_LDS_W)
        return (uint32_t)lds_slot_width(op->d) * 4u;
    return op->kind == OP_LDGSTS32 ? 4u : 16u;
}

typedef struct SmemSpanCtx {
    sk_ckcp kc;
    sk_cu32p kz, mn, mx;
    sk_copp op;
    uint32_t sym;
    sk_u32p w0, w1;
} SmemSpanCtx;

static int32_t smem_op_span_ctx(const SmemSpanCtx *c)
{
    sk_copp op = c->op;
    const SmemEntry *se = SK_MG(c->kc->smem, c->kc->smem.order[c->sym - 1u]);
    uint64_t seb = (uint64_t)se->count * (uint64_t)se->elem_bytes;
    int32_t is_ldgsts = op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32;
    uint32_t ra = (op->kind == OP_STS || is_ldgsts) ? op->a : op->b;
    int32_t disp = is_ldgsts ? 0 : op->offset;
    uint32_t nb = smem_op_byte_width(op), ka = reg_kz(c->kz, ra), lo_a = gpr_b_lo(ra, c->mn, c->mx),
        raw_hi = gpr_b_hi(ra, c->mn, c->mx, c->kz), hi_a = raw_hi < ~ka ? raw_hi : ~ka;
    if (hi_a >= 0x40000000u) {
        *c->w0 = 0u;
        *c->w1 = seb > 4ull ? (uint32_t)((seb - 1ull) >> 2u) : 0u;
        return 1;
    }
    int64_t lo_b = (int64_t)lo_a + disp - (int64_t)se->offset,
        hi_b = (int64_t)hi_a + disp - (int64_t)se->offset + (int64_t)nb - 1;
    if (hi_b < 0 || lo_b >= (int64_t)seb) {
        *c->w0 = 0u;
        *c->w1 = 0u;
        return 0;
    }
    if (lo_b < 0)
        lo_b = 0;
    if ((uint64_t)hi_b >= seb && seb > 0ull)
        hi_b = (int64_t)(seb - 1ull);
    *c->w0 = (uint32_t)((uint64_t)lo_b >> 2u);
    uint64_t hw = (uint64_t)hi_b >> 2u;
    *c->w1 = hw > 0x3FFFFFFFull ? 0x3FFFFFFFu : (uint32_t)hw;
    return 1;
}

#define smem_op_span(kc, kz, mn, mx, op, sym, w0, w1) \
    smem_op_span_ctx(&(SmemSpanCtx){ (kc), (kz), (mn), (mx), (op), (sym), (w0), (w1) })

static int32_t block_has_sync_flag_two(sk_ckcp kc, const OpCfg *g, size_t tb)
{
    for (size_t i = g->blk_s[tb]; i < g->blk_e[tb]; ++i) {
        if (kc->ops[i]->kind == OP_BAR_SYNC && kc->ops[i]->flags == 2)
            return 1;
    }
    return 0;
}

static int32_t branch_pair_has_head_bar(sk_ckcp kc, const OpCfg *g, int32_t s0, int32_t s1)
{
    if (s0 < 0 || s1 < 0)
        return 0;
    int32_t bs[2] = { s0, s1 };
    for (int32_t k = 0; k < 2; ++k) {
        size_t tb = (size_t)bs[k], jb = (size_t)bs[1 - k];
        if (g->succ[tb][0] == (int32_t)jb && g->succ[tb][1] < 0 && block_has_sync_flag_two(kc, g, tb))
            return 1;
    }
    return 0;
}

static int32_t blk_has_flagged_smem_op(sk_ckcp kc, const OpCfg *g, size_t b)
{
    for (size_t i = g->blk_s[b]; i < g->blk_e[b]; ++i) {
        if (((kc->ops[i]->f >> 2u) & 63u) != 0u)
            return 1;
    }
    return 0;
}

static int32_t is_head_bar_hdr(sk_ckcp kc, const OpCfg *g, size_t hb)
{
    if (hb >= 512u)
        return 0;
    uint8_t vis[512] = {0};
    size_t q[64], qh = 0u, qt = 0u;
    q[qt++] = hb;
    vis[hb] = 1u;
    while (qh < qt) {
        size_t b = q[qh++];
        if (blk_has_flagged_smem_op(kc, g, b))
            return 0;
        if (branch_pair_has_head_bar(kc, g, g->succ[b][0], g->succ[b][1]))
            return 1;
        for (int32_t k = 0; k < 2 && qt < 64u; ++k) {
            int32_t nx = g->succ[b][k];
            if (nx >= (int32_t)hb && nx < 512 && !vis[nx]) {
                vis[nx] = 1u;
                q[qt++] = (size_t)nx;
            }
        }
    }
    return 0;
}

