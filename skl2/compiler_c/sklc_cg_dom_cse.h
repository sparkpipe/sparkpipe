#pragma once

typedef struct CfgUseDef {
    sk_rsp use, def;
    sk_u8p puse, pdef, plin;
} CfgUseDef;

static int32_t is_cfg_terminator_op(sk_copp op, int32_t opt_mode)
{
    return (opt_mode >= 2 ? (op->kind == OP_BRA) : (int32_t)op->is_branch) || op->is_exit || op->kind == OP_BSYNC;
}

static void cfg_partition_blocks(sk_kcp kc, CfgLive *cl)
{
    size_t op_len_ = kc->op_len;
    cl->bb_s = skl2_xmalloc((op_len_ + 1u) * sizeof(size_t));
    cl->bb_e = skl2_xmalloc((op_len_ + 1u) * sizeof(size_t));
    size_t nb = 0u, cur_s = 0u;
    for (size_t i = 0u; i < op_len_; ++i) {
        sk_opp op = kc->ops[i];
        if (op->kind == OP_MOV_R && op->a == op->b) {
            if (!op->forced_wait)
                continue;
            op = MKNOP1(kc, op->forced_wait);
        }
        if (op->kind == OP_LABEL && i > cur_s) {
            cl->bb_s[nb] = cur_s;
            cl->bb_e[nb++] = i;
            cur_s = i;
        }
        if (is_cfg_terminator_op(op, kc->opt_mode)) {
            cl->bb_s[nb] = cur_s;
            cl->bb_e[nb++] = i + 1u;
            cur_s = i + 1u;
        }
    }
    if (cur_s < op_len_) {
        cl->bb_s[nb] = cur_s;
        cl->bb_e[nb++] = op_len_;
    }
    cl->nb = nb;
}

static void cfg_set_block_succs(sk_ckcp kc, CfgLive *cl, size_t b, const sk_mpp lbl_bb)
{
    cl->succ[b][0] = -1;
    cl->succ[b][1] = -1;
    sk_opp last = kc->ops[cl->bb_e[b] - 1u];
    int32_t ft = (b + 1u < cl->nb) ? (int32_t)(b + 1u) : -1,
        is_br = kc->opt_mode >= 2 ? (last->kind == OP_BRA) : (int32_t)last->is_branch;
    int32_t tb = (is_br && last->target_label)
        ? (int32_t)(uintptr_t)skl2_map_get(lbl_bb, last->target_label) - 1 : -1;
    if (last->kind == OP_EXIT && last->pred == ISA_PT)
        cl->succ[b][0] = -1;
    else if (last->kind == OP_BRA && last->pred == ISA_PT)
        cl->succ[b][0] = tb;
    else if (last->kind == OP_BRA || (kc->opt_mode < 2 && last->kind == OP_BSSY)) {
        cl->succ[b][0] = ft;
        cl->succ[b][1] = tb;
    }
    else
        cl->succ[b][0] = ft;
}

static void cfg_accum_block_use_def(sk_ckcp kc, const CfgLive *cl, size_t b, CfgUseDef *ud)
{
    for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i) {
        sk_opp op = kc->ops[i];
        if (op->kind == OP_MOV_R && op->a == op->b)
            continue;
        RegSet nr = op->reads;
        rset_sub(&nr, &ud->def[b]);
        rset_or(&ud->use[b], &nr);
        ud->puse[b] |= (uint8_t)(op->preads & (uint8_t)~ud->pdef[b]);
        if (op->pred == ISA_PT) {
            rset_or(&ud->def[b], &op->writes);
            ud->pdef[b] |= op->pwrites;
        }
    }
}

static int32_t cfg_step_liveness_block(CfgLive *cl, size_t b, CfgUseDef *ud)
{
    RegSet no, ni;
    rset_clear(&no);
    uint8_t pno = 0u;
    for (int32_t k = 0; k < 2; ++k) {
        if (cl->succ[b][k] >= 0) {
            rset_or(&no, &cl->lin[cl->succ[b][k]]);
            pno |= ud->plin[cl->succ[b][k]];
        }
    }
    ni = no;
    rset_sub(&ni, &ud->def[b]);
    rset_or(&ni, &ud->use[b]);
    uint8_t pni = (uint8_t)((pno & (uint8_t)~ud->pdef[b]) | ud->puse[b]);
    cl->lout[b] = no;
    cl->plout[b] = pno;
    if (rset_eq(&ni, &cl->lin[b]) && pni == ud->plin[b])
        return 0;
    cl->lin[b] = ni;
    ud->plin[b] = pni;
    return 1;
}

static void cfg_build_liveness(sk_kcp kc, CfgLive *cl)
{
    cfg_partition_blocks(kc, cl);
    Skl2Map lbl_bb;
    skl2_map_init(&lbl_bb);
    for (size_t b = 0u; b < cl->nb; ++b) {
        for (size_t i = cl->bb_s[b]; i < cl->bb_e[b] && kc->ops[i]->kind == OP_LABEL; ++i)
            SK_MS(lbl_bb, kc->ops[i]->label, (sk_vp)(uintptr_t)(b + 1u));
    }
    size_t nbz = cl->nb > 0u ? cl->nb : 1u;
    cl->succ = skl2_xmalloc(nbz * sizeof *cl->succ);
    cl->lin = skl2_xcalloc(nbz, sizeof(RegSet));
    cl->lout = skl2_xcalloc(nbz, sizeof(RegSet));
    cl->plout = SK_Z1(nbz);
    CfgUseDef ud = {
        (sk_rsp)skl2_xcalloc(nbz, sizeof(RegSet)),
        (sk_rsp)skl2_xcalloc(nbz, sizeof(RegSet)),
        (sk_u8p)SK_Z1(nbz),
        (sk_u8p)SK_Z1(nbz),
        (sk_u8p)SK_Z1(nbz)
    };
    for (size_t b = 0u; b < cl->nb; ++b) {
        cfg_set_block_succs(kc, cl, b, &lbl_bb);
        cfg_accum_block_use_def(kc, cl, b, &ud);
    }
    for (int32_t chg = 1; chg;) {
        chg = 0;
        for (size_t rb = cl->nb; rb > 0u; --rb)
            chg |= cfg_step_liveness_block(cl, rb - 1u, &ud);
    }
    SK_MF(lbl_bb);
    skl2_xfree(ud.use);
    skl2_xfree(ud.def);
    skl2_xfree(ud.puse);
    skl2_xfree(ud.pdef);
    skl2_xfree(ud.plin);
}

static void cfg_free_liveness(CfgLive *cl)
{
    skl2_xfree(cl->bb_s);
    skl2_xfree(cl->bb_e);
    skl2_xfree(cl->succ);
    skl2_xfree(cl->lin);
    skl2_xfree(cl->lout);
    skl2_xfree(cl->plout);
}


static int32_t try_narrow_half_dead_ldc(sk_opp op, sk_rsp live, int32_t mode)
{
    if (mode < 2 || op->kind != OP_LDC || op->c != 64u || op->d != ISA_RZ)
        return 0;
    if (op->pred != ISA_PT || op->a >= 254u || rset_has(live, op->a) == rset_has(live, op->a + 1u))
        return 0;
    int32_t l1 = rset_has(live, op->a + 1u);
    op->c = 32u;
    if (l1) {
        op->a += 1u;
        op->b += 4u;
    }
    opt_refresh_wide_rw(op);
    rset_sub(live, &op->writes);
    return 1;
}

static void dce_retire_op(sk_kcp kc, size_t i, sk_u8p dead)
{
    if (kc->ops[i]->forced_wait != 0u)
        kc->ops[i] = MKNOP1(kc, kc->ops[i]->forced_wait);
    else
        dead[i] = 1u;
}

static int32_t dce_sweep_block(sk_kcp kc, const CfgLive *cl, size_t b, int32_t mode, sk_u8p dead)
{
    RegSet live = cl->lout[b];
    uint8_t plive = cl->plout[b];
    int32_t chg = 0;
    for (size_t ri = cl->bb_e[b]; ri > cl->bb_s[b]; --ri) {
        size_t i = ri - 1u;
        sk_opp op = kc->ops[i];
        if (op->kind == OP_MOV_R && op->a == op->b) {
            dce_retire_op(kc, i, dead);
            continue;
        }
        int32_t pure_e = (!(op->is_store || op->is_bar || op->is_branch || op->is_exit) && (!op->uwrites
            && rset_empty(&op->mem_addr_reads)));
        int32_t dead_gpr = pure_e && !rset_empty(&op->writes) && !op->pwrites
            && !RS_INT(op->writes, live);
        int32_t dead_prd = pure_e && rset_empty(&op->writes) && op->pwrites
            && !op->var_lat && (op->pwrites & plive) == 0u;
        if (dead_gpr || dead_prd) {
            dce_retire_op(kc, i, dead);
            chg = 1;
            continue;
        }
        if (try_narrow_half_dead_ldc(op, &live, mode)) {
            chg = 1;
            continue;
        }
        if (op->pred == ISA_PT) {
            rset_sub(&live, &op->writes);
            plive &= (uint8_t)~op->pwrites;
        }
        rset_or(&live, &op->reads);
        plive |= op->preads;
    }
    return chg;
}

static void opt_eliminate_dead_writes(sk_kcp kc, int32_t mode)
{
    for (int32_t chg = 1; chg && kc->op_len > 0u;) {
        chg = 0;
        CfgLive cl;
        cfg_build_liveness(kc, &cl);
        sk_u8p dead = SK_Z1(kc->op_len);
        for (size_t b = 0u; b < cl.nb; ++b)
            chg |= dce_sweep_block(kc, &cl, b, mode, dead);
        size_t w = 0u;
        for (size_t i = 0u; i < kc->op_len; ++i) {
            if (!dead[i])
                kc->ops[w++] = kc->ops[i];
        }
        kc->op_len = w;
        cfg_free_liveness(&cl);
        skl2_xfree(dead);
    }
}

typedef struct OpSlotRec {
    uint8_t n, r[6], w[6], wr[6];
} OpSlotRec;
typedef const OpSlotRec *sk_copslotrec_p;

typedef struct ScanSlotsCtx {
    OpSlotRec *sr;
    sk_u8p used, pin, quad_lo, pair_lo;
} ScanSlotsCtx;

static void mark_reg_span_bytes(sk_u8p arr, uint32_t b, uint8_t wd)
{
    for (uint8_t w = 0u; w < wd && b + w < 255u; ++w)
        arr[b + w] = 1u;
}

static void mark_slot_width_pins(uint32_t b, uint8_t wd, const ScanSlotsCtx *c)
{
    mark_reg_span_bytes(c->used, b, wd);
    if (wd == 4u && (b & 3u) == 0u)
        c->quad_lo[b] = 1u;
    else if (wd == 2u && (b & 1u) == 0u)
        c->pair_lo[b] = 1u;
    else if (wd >= 2u)
        mark_reg_span_bytes(c->pin, b, wd);
}

static void scan_slots_widths_ctx(sk_kcp kc, const ScanSlotsCtx *c)
{
    OpSlotRec * sr_ = c->sr;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        OpGprSlot sl[6];
        uint8_t n = (uint8_t)op_gpr_operands(kc->ops[i], sl);
        if (sr_)
            sr_[i].n = n;
        for (uint8_t k = 0u; k < n; ++k) {
            uint32_t b = *sl[k].reg;
            uint8_t wd = sl[k].width;
            if (sr_) {
                sr_[i].r[k] = (uint8_t)(b < 255u ? b : 255u);
                sr_[i].w[k] = wd;
                sr_[i].wr[k] = sl[k].is_wr;
            }
            if (b < 255u)
                mark_slot_width_pins(b, wd, c);
        }
    }
}

#define scan_slots_widths(kc, sr, used, pin, qlo, plo) \
    scan_slots_widths_ctx((kc), &(ScanSlotsCtx){ (sr), (used), (pin), (qlo), (plo) })

static void scan_gpr_widths(sk_kcp kc, uint8_t used[256], uint8_t pin[256], uint8_t quad_lo[256],
    uint8_t pair_lo[256])
{
    scan_slots_widths(kc, NULL, used, pin, quad_lo, pair_lo);
}

static uint32_t uf_find(sk_u32p p, uint32_t x)
{
    while (p[x] != x) {
        p[x] = p[p[x]];
        x = p[x];
    }
    return x;
}

static void uf_union(sk_u32p p, uint32_t a, uint32_t b)
{
    a = uf_find(p, a);
    b = uf_find(p, b);
    if (a != b)
        p[b] = a;
}



static void cp_add_peer(int32_t (*cp)[32], uint32_t a, uint32_t b)
{
    for (int32_t k = 0; k < 32; ++k) {
        if (cp[a][k] == (int32_t)b)
            return;
        if (cp[a][k] < 0) {
            cp[a][k] = (int32_t)b;
            return;
        }
    }
}

static void finish_op_slots(sk_kcp kc)
{
    size_t out_w = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        sk_opp op = kc->ops[i];
        if (op->kind == OP_MOV_R && op->a == op->b) {
            if (!op->forced_wait)
                continue;
            op = MKNOP1(kc, op->forced_wait);
        }
        OpGprSlot sl[6];
        opt_refresh_slots_rw(op, sl, op_gpr_operands(op, sl));
        if (op->kind == OP_MOV_R && op->a == op->b && op->pred == ISA_PT) {
            if (op->forced_wait)
                kc->ops[out_w++] = MKNOP1(kc, op->forced_wait);
        }
        else
            kc->ops[out_w++] = op;
    }
    kc->op_len = out_w;
}

static uint32_t max_used_gpr_lim(sk_ckcp kc)
{
    RegSet u = {{0}};
    for (size_t i = 0u; i < kc->op_len; ++i) {
        rset_or(&u, &kc->ops[i]->reads);
        rset_or(&u, &kc->ops[i]->writes);
    }
    return (uint32_t)(rset_max_reg(&u) + 1);
}

typedef struct PendStepCtx {
    sk_opp op;
    const OpSlotRec *s;
    sk_cu32p slot_w;
    sk_cu8p slot_off;
    uint8_t step_l, sh, is_dvl;
    int32_t only_dvl;
    sk_rsp pend;
    sk_u64p wpend;
    size_t words;
} PendStepCtx;

static int32_t is_full_pend_clear_op(sk_copp op)
{
    if (op->is_exit)
        return 1;
    return (!op->is_bar || op->kind == OP_LDGDEPBAR || op->kind == OP_DEPBAR_LE) ? 0 : op->kind != OP_NANOSLEEP
        && op->kind != OP_CS2R_GT && op->kind != OP_BSYNC;
}

static void pend_mark_var_lat_slots(const PendStepCtx *c)
{
    sk_copslotrec_p s_ = c->s;
    for (uint8_t k = 0u; k < s_->n; ++k) {
        if (!s_->wr[k] || s_->r[k] >= 255u)
            continue;
        if (c->slot_w[k]) {
            uint32_t w = c->slot_w[k] - 1u, wi = w >> 6u;
            uint64_t bit = 1ull << (w & 63u);
            for (uint8_t u = 0u; u < (c->sh ? s_->w[k] : 1u); ++u)
                c->wpend[(size_t)((c->slot_off[k] + u) & (c->step_l - 1u)) * c->words + wi] |= bit;
        } else {
            for (uint8_t u = 0u; u < s_->w[k]; ++u)
                rset_add(c->pend, (uint32_t)s_->r[k] + u);
        }
    }
}

static void pend_step_op_ctx(const PendStepCtx *c)
{
    if (is_full_pend_clear_op(c->op)) {
        rset_clear(c->pend);
        memset(c->wpend, 0, (size_t)c->step_l * c->words * sizeof(uint64_t));
        return;
    }
    if (c->op->pred == ISA_PT) {
        rset_sub(c->pend, &c->op->reads);
        rset_sub(c->pend, &c->op->writes);
        for (uint8_t k = 0u; k < c->s->n; ++k) {
            if (!c->slot_w[k])
                continue;
            uint32_t w = c->slot_w[k] - 1u, wi = w >> 6u;
            uint64_t mask = ~(1ull << (w & 63u));
            for (uint8_t u = 0u; u < c->step_l; ++u)
                c->wpend[(size_t)u * c->words + wi] &= mask;
        }
    }
    if (c->op->var_lat && (!c->only_dvl || c->is_dvl))
        pend_mark_var_lat_slots(c);
}

#define pend_step_op(op, s, sw, so, sl, sh, od, id, pend, wp, wd) \
    pend_step_op_ctx(&(PendStepCtx){ (op), (s), (sw), (so), (sl), (sh), (id), (od), (pend), (wp), (wd) })

typedef struct BuildPendCtx {
    sk_kcp kc;
    const CfgLive *cl;
    const OpSlotRec *sr;
    sk_cu32 (*slot_w)[6];
    sk_cu8 (*slot_off)[6];
    uint8_t step_l, sh;
    int32_t only_dvl;
    sk_cu8p dvl;
    size_t words;
    sk_rsp pin_in;
    sk_u64p wpin_in;
} BuildPendCtx;
typedef const BuildPendCtx *sk_cbuildpendctx_p;

static int32_t prop_pend_to_succ(size_t sb, sk_crsp p, sk_cu64p wp, size_t pwords, sk_cbuildpendctx_p c)
{
    int32_t chg = 0;
    RegSet u = c->pin_in[sb];
    rset_or(&u, p);
    if (!rset_eq(&u, &c->pin_in[sb])) {
        c->pin_in[sb] = u;
        chg = 1;
    }
    for (size_t wi = 0u; wi < pwords; ++wi) {
        uint64_t nw = c->wpin_in[sb * pwords + wi] | wp[wi];
        if (nw != c->wpin_in[sb * pwords + wi]) {
            c->wpin_in[sb * pwords + wi] = nw;
            chg = 1;
        }
    }
    return chg;
}

static int32_t step_pend_block(size_t b, sk_u64p wp, size_t pwords, sk_cbuildpendctx_p c)
{
    RegSet p = c->pin_in[b];
    memcpy(wp, &c->wpin_in[b * pwords], pwords * sizeof(uint64_t));
    for (size_t i = c->cl->bb_s[b]; i < c->cl->bb_e[b]; ++i) {
        sk_opp op = c->kc->ops[i];
        if (op->kind != OP_LABEL && !(op->kind == OP_MOV_R && op->a == op->b && op->pred == ISA_PT))
            pend_step_op(op, &c->sr[i], c->slot_w[i], c->slot_off[i], c->step_l, c->sh,
                c->only_dvl, (uint8_t)(c->dvl[i] & 2u), &p, wp, c->words);
    }
    int32_t chg = 0;
    for (int32_t m = 0; m < 2; ++m) {
        if (c->cl->succ[b][m] >= 0)
            chg |= prop_pend_to_succ((size_t)c->cl->succ[b][m], &p, wp, pwords, c);
    }
    return chg;
}

static void build_pend_in_ctx(sk_cbuildpendctx_p c)
{
    size_t pwords = (size_t)c->step_l * c->words;
    sk_u64p wp = skl2_xmalloc(pwords * sizeof(uint64_t));
    for (int32_t chg = 1; chg;) {
        chg = 0;
        for (size_t b = 0u; b < c->cl->nb; ++b)
            chg |= step_pend_block(b, wp, pwords, c);
    }
    skl2_xfree(wp);
}

#define build_pend_in(kc, cl, sr, sw, so, sl, sh, od, dvl, wd, pin, wpin) \
    build_pend_in_ctx(&(BuildPendCtx){ (kc), (cl), (sr), (sw), (so), (sl), (sh), (od), (dvl), (wd), (pin), (wpin) })

static int32_t unit_pinned(sk_cu8 pin[256], uint32_t b, uint32_t step)
{
    for (uint32_t w = 0u; w < step; ++w) {
        if (pin[b + w])
            return 1;
    }
    return 0;
}

typedef struct CandTwCtx {
    uint32_t t;
    uint8_t tw;
    int32_t allow_sub;
    sk_cu8p used, pin, quad, pair;
    sk_crsp blk;
} CandTwCtx;

static int32_t cand_ok_tw_ctx(const CandTwCtx *c)
{
    sk_cu8p used_ = c->used;
    uint32_t t_ = c->t;
    uint8_t tw_ = c->tw;
    if ((t_ & (tw_ - 1u)) != 0u || t_ + tw_ > 255u)
        return 0;
    if (unit_pinned(c->pin, t_, tw_) || unit_in_rset(c->blk, t_, tw_))
        return 0;
    if (c->allow_sub)
        return 1;
    if (tw_ == 4u)
        return c->quad[t_] || !(used_[t_] | used_[t_ + 1u] | used_[t_ + 2u] | used_[t_ + 3u]);
    return (tw_ == 2u) ? !c->quad[t_ & ~3u] : !c->quad[t_ & ~3u] && !c->pair[t_ & ~1u];
}

#define cand_ok_tw(t, tw, as, used, pin, quad, pair, blk) \
    cand_ok_tw_ctx(&(CandTwCtx){ (t), (tw), (as), (used), (pin), (quad), (pair), (blk) })

typedef struct UnitMovCopyCtx {
    sk_ckcp kc;
    size_t bs, be, i;
    uint8_t tw;
    sk_cu8p dead_pre;
    sk_cu32 (*slot_uf)[6];
    sk_cu8 (*slot_off)[6];
} UnitMovCopyCtx;

static int32_t unit_mov_lane_match(const UnitMovCopyCtx *c, size_t p0, uint8_t m)
{
    sk_copp op = c->kc->ops[p0 + m];
    if (op->kind != OP_MOV_R || op->pred != ISA_PT)
        return 0;
    return (c->slot_off[p0 + m][0] != m || c->slot_off[p0 + m][1] != m) ? 0 : c->slot_uf[p0 + m][0]
        == c->slot_uf[p0][0] && c->slot_uf[p0 + m][1] == c->slot_uf[p0][1];
}

static int32_t is_unit_mov_copy_ctx(const UnitMovCopyCtx *c)
{
    size_t i_ = c->i;
    if (c->kc->ops[i_]->kind != OP_MOV_R || c->kc->ops[i_]->pred != ISA_PT)
        return 0;
    if (!c->slot_uf[i_][0] || !c->slot_uf[i_][1])
        return 0;
    if (c->tw == 1u)
        return 1;
    size_t off = c->slot_off[i_][0];
    if (i_ < c->bs + off || i_ - off + c->tw > c->be || (c->dead_pre[i_ - off] & 1u) == 0u)
        return 0;
    size_t p0 = i_ - off;
    for (uint8_t m = 0u; m < c->tw; ++m) {
        if (!unit_mov_lane_match(c, p0, m))
            return 0;
    }
    return 1;
}

#define is_unit_mov_copy(kc, bs, be, i, tw, dp, suf, soff) \
    is_unit_mov_copy_ctx(&(UnitMovCopyCtx){ (kc), (bs), (be), (i), (tw), (dp), (suf), (soff) })

typedef struct CoalWebCtx {
    uint32_t nw, coal_arg;
    size_t words;
    uint8_t tw;
    int32_t allow_sub;
    sk_cu8p used, pin, quad, pair;
    sk_u64p wif;
    sk_rsp fif;
    int32_t (*cp_peer)[32];
    sk_u8p w_orig;
    sk_u32p c_par;
} CoalWebCtx;
typedef const CoalWebCtx *sk_ccoalwebctx_p;

static uint32_t coal_count_avail(sk_ccoalwebctx_p c, uint32_t coal_lim, sk_crsp blk)
{
    uint32_t avail = 0u;
    for (uint32_t t = 0u; t + c->tw <= coal_lim; t += c->tw) {
        if (cand_ok_tw(t, c->tw, c->allow_sub, c->used, c->pin, c->quad, c->pair, blk))
            avail++;
    }
    return avail;
}

static uint32_t coal_briggs_word_deg(sk_ccoalwebctx_p c, uint32_t coal_lim, uint64_t mu, uint64_t mb, size_t wi)
{
    uint32_t deg = 0u;
    for (uint64_t m = mu; m != 0u; m &= m - 1u) {
        uint32_t nb = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m),
            anb = coal_count_avail(c, coal_lim, &c->fif[nb]), dnb = 0u;
        for (size_t wj = 0u; wj < c->words; ++wj)
            dnb += (uint32_t)__builtin_popcountll(c->wif[nb * c->words + wj]);
        if ((mb & (m & (0ull - m))) != 0u && dnb > 0u)
            dnb--;
        if (dnb >= anb)
            deg++;
    }
    return deg;
}

static uint32_t coal_compute_deg(sk_ccoalwebctx_p c, uint32_t u, uint32_t p, uint32_t coal_lim, int32_t briggs)
{
    size_t words_ = c->words;
    uint32_t deg = 0u;
    for (size_t wi = 0u; wi < words_; ++wi) {
        uint64_t mu = c->wif[u * words_ + wi] | c->wif[p * words_ + wi];
        uint64_t mb = c->wif[u * words_ + wi] & c->wif[p * words_ + wi];
        if (!briggs)
            deg += (uint32_t)__builtin_popcountll(mu);
        else
            deg += coal_briggs_word_deg(c, coal_lim, mu, mb, wi);
    }
    return deg;
}

static void coal_merge_web_pair(sk_ccoalwebctx_p c, uint32_t u, uint32_t p, sk_crsp cf)
{
    sk_u8p w_orig_ = c->w_orig;
    size_t words_ = c->words;
    c->c_par[p] = u;
    c->fif[u] = *cf;
    if (w_orig_[p] > w_orig_[u])
        w_orig_[u] = w_orig_[p];
    for (size_t wi = 0u; wi < words_; ++wi) {
        for (uint64_t m = c->wif[p * words_ + wi]; m != 0u; m &= m - 1u) {
            uint32_t nb = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m);
            c->wif[nb * words_ + (p >> 6u)] &= ~(1ull << (p & 63u));
            if (u != nb) {
                (c->wif)[u * (words_) + (nb >> 6u)] |= (1ull << (nb & 63u));
                (c->wif)[nb * (words_) + (u >> 6u)] |= (1ull << (u & 63u));
            }
        }
    }
    memset(&c->wif[p * words_], 0, words_ * sizeof(uint64_t));
    for (int32_t qk = 0; qk < 32; ++qk) {
        if (c->cp_peer[p][qk] >= 0)
            cp_add_peer(c->cp_peer, u, (uint32_t)c->cp_peer[p][qk]);
    }
}

static void coalesce_web_one_node(sk_ccoalwebctx_p c, uint32_t u0, uint32_t coal_lim, int32_t briggs)
{
    for (int32_t pk = 0; pk < 32; ++pk) {
        if (c->cp_peer[u0][pk] < 0)
            continue;
        uint32_t u = uf_find(c->c_par, u0), p = uf_find(c->c_par, (uint32_t)c->cp_peer[u0][pk]);
        if (u == p || (c->wif[u * c->words + (p >> 6u)] & (1ull << (p & 63u))) != 0u)
            continue;
        RegSet cf = c->fif[u];
        rset_or(&cf, &c->fif[p]);
        uint32_t avail = coal_count_avail(c, coal_lim, &cf), deg = coal_compute_deg(c, u, p, coal_lim, briggs);
        if (deg < avail)
            coal_merge_web_pair(c, u, p, &cf);
    }
}

static void coalesce_web_copies_ctx(sk_ccoalwebctx_p c)
{
    uint32_t coal_lim = c->coal_arg & 0xFFFFu;
    int32_t briggs = (c->coal_arg & 0x10000u) != 0u;
    for (int32_t pass = 0; pass < 4; ++pass) {
        for (uint32_t u0 = 0u; u0 < c->nw; ++u0)
            coalesce_web_one_node(c, u0, coal_lim, briggs);
    }
}

#define coalesce_web_copies(nw, wd, tw, ca, as, used, pin, quad, pair, wif, fif, cp, wo, cpar) \
    coalesce_web_copies_ctx(&(CoalWebCtx){ (nw), (ca), (wd), (tw), (as), \
        (used), (pin), (quad), (pair), (wif), (fif), (cp), (wo), (cpar) })

static uint32_t uf_new(sk_szp uf_n, sk_u32p uf_p, sk_u8p uf_r, uint32_t r)
{
    uint32_t u = (uint32_t)++(*uf_n);
    uf_p[u] = u;
    uf_r[u] = (uint8_t)r;
    return u;
}

