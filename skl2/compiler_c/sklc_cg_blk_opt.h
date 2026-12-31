#pragma once

static void apply_gpr_remap(sk_kcp kc, sk_cu8 remap[256])
{
    for (size_t i = 0u; i < kc->op_len; ++i) {
        OpGprSlot sl[6];
        size_t n = op_gpr_operands(kc->ops[i], sl);
        for (size_t k = 0u; k < n; ++k) {
            if (*sl[k].reg < 255u)
                *sl[k].reg = remap[*sl[k].reg];
        }
    }
    finish_op_slots(kc);
}


static int32_t defrag_target_blocked(uint32_t step, uint32_t t, sk_cu8 q0[256], sk_cu8 pr0[256],
    sk_cu8 pin[256])
{
    return (q0[t & ~3u] || (step == 2u && pr0[t])) ? 1 : unit_pinned(pin, t, step);
}

static int32_t opt_defrag_units(sk_kcp kc, uint32_t step)
{
    uint8_t u0[256] = {0}, pin[256] = {0}, q0[256] = {0}, pr0[256] = {0}, remap[256];
    int32_t moved = 0;
    for (uint32_t r = 0u; r < 256u; ++r)
        remap[r] = (uint8_t)r;
    scan_gpr_widths(kc, u0, pin, q0, pr0);
    for (uint32_t t = 0u, q = 256u - step; t < q; q -= step) {
        if (!((step == 4u ? (int32_t)q0[q] : (pr0[q] && !q0[q & ~3u])) && !unit_pinned(pin, q, step)))
            continue;
        while (t < q && defrag_target_blocked(step, t, q0, pr0, pin))
            t += step;
        if (t >= q)
            break;
        for (uint32_t w = 0u; w < step; ++w) {
            remap[q + w] = SK_U8(t + w);
            remap[t + w] = SK_U8(q + w);
        }
        t += step;
        moved = 1;
    }
    if (moved)
        apply_gpr_remap(kc, remap);
    return moved;
}

typedef struct OpSnap {
    CodeOp **p, *o;
    size_t len;
    uint64_t ur_used, ur_ever;
} OpSnap;
typedef const OpSnap *sk_copsnap_p;

static OpSnap snap_ops(sk_ckcp kc)
{
    size_t op_len_ = kc->op_len, n = op_len_ > 0u ? op_len_ : 1u;
    OpSnap s = {
        (sk_oppp)skl2_xmalloc(n * sizeof(sk_opp)),
        (sk_opp)skl2_xmalloc(n * sizeof(CodeOp)),
        op_len_, kc->ur_used, kc->ur_ever
    };
    for (size_t i = 0u; i < op_len_; ++i) {
        s.p[i] = kc->ops[i];
        s.o[i] = *kc->ops[i];
    }
    return s;
}

static void restore_ops(sk_kcp kc, sk_copsnap_p s)
{
    kc->op_len = s->len;
    kc->ur_used = s->ur_used;
    kc->ur_ever = s->ur_ever;
    for (size_t i = 0u; i < s->len; ++i) {
        *s->p[i] = s->o[i];
        kc->ops[i] = s->p[i];
    }
}

static uint64_t kc_mutable_urs(sk_ckcp kc, size_t ins_pos)
{
    uint64_t u1 = 0ull, u2 = 0ull, bw = 0ull;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        u2 |= u1 & kc->ops[i]->uwrites;
        u1 |= kc->ops[i]->uwrites;
        if (i >= ins_pos)
            bw |= kc->ops[i]->uwrites;
    }
    return bw | u2;
}

static void free_snap(OpSnap *s)
{
    skl2_xfree(s->p);
    skl2_xfree(s->o);
}

static int32_t ops_eq(sk_ckcp kc, sk_copsnap_p s)
{
    if (kc->op_len != s->len)
        return 0;
    for (size_t i = 0u; i < s->len; ++i) {
        if (memcmp(kc->ops[i], &s->o[i], sizeof(CodeOp)) != 0)
            return 0;
    }
    return 1;
}

static uint32_t kc_used_regs(sk_ckcp kc, sk_i32p out_mr)
{
    int32_t mr = (int32_t)max_used_gpr_lim(kc) - 1;
    if (out_mr)
        *out_mr = mr;
    uint32_t br = SK_U32(mr + 1) + 2u;
    return ((br > 16u ? br : 16u) + 1u) & ~1u;
}

static uint32_t sm121_cta_occ(uint32_t threads, uint32_t regs, uint32_t smem_bytes)
{
    uint32_t warps = (threads + 31u) / 32u, w_div = warps ? warps : 1u,
        blocks = 48u / w_div < 24u ? 48u / w_div : 24u;
    if (!threads || warps > 48u)
        return 0u;
    if (regs) {
        uint32_t rb = 65536u / (((regs * 32u) + 255u) & ~255u) / warps;
        if (rb < blocks)
            blocks = rb;
    }
    if (smem_bytes) {
        uint32_t pb = (smem_bytes + 127u) & ~127u, sb = pb <= 101376u ? 101376u / pb : 0u;
        if (sb < blocks)
            blocks = sb;
    }
    return blocks;
}

static void compact_update_best_snap(sk_ckcp kc, OpSnap *sb, sk_u32p r0)
{
    uint32_t rm = kc_used_regs(kc, NULL);
    if (rm < *r0) {
        free_snap(sb);
        *sb = snap_ops(kc);
        *r0 = rm;
    }
}

static void compact_pair_and_scalar(sk_kcp kc, int32_t as, int32_t md, uint32_t ca)
{
    opt_compact_webs(kc, 2u, as, 0, md, ca);
    opt_compact_webs(kc, 1u, as, 0, md, ca);
}

static void compact_run_quad_trial(sk_kcp kc, sk_copsnap_p snaps[3],
    sk_ci32 flags[3], OpSnap *sb, sk_u32p r0)
{
    int32_t as = flags[0], md = flags[1], cr0 = flags[2], qch = 0;
    if (md > 0) {
        restore_ops(kc, snaps[0]);
        qch = opt_compact_webs(kc, 4u, as, 0, md, 0u);
        if (qch)
            compact_pair_and_scalar(kc, as, md, 0u);
    }
    if (!qch)
        restore_ops(kc, snaps[1]);
    int32_t cq = CWEBS0(kc, 4u, as, 0);
    qch |= cq;
    if (qch) {
        if (cq | CWEBS0(kc, 2u, as, 0) | CWEBS0(kc, 1u, as, 0)) {
            CWEBS0(kc, 4u, as, 0);
            compact_pair_and_scalar(kc, as, 0, 0u);
        }
    } else if (cr0) {
        restore_ops(kc, snaps[2]);
        qch = CWEBS0(kc, 4u, as, 0);
        if (qch)
            compact_pair_and_scalar(kc, as, 0, 0u);
    }
    if (qch)
        compact_update_best_snap(kc, sb, r0);
}

static void compact_eval_grid_mode(sk_kcp kc, sk_copsnap_p bs, sk_ci32 cfg[3],
    OpSnap *sb, sk_u32p r0)
{
    int32_t as = cfg[0], md = cfg[1], do_qt = cfg[2];
    restore_ops(kc, bs);
    if (md > 0)
        compact_pair_and_scalar(kc, as, md, 0u);
    OpSnap sa = {0}, sb0 = {0};
    if (do_qt)
        sa = snap_ops(kc);
    int32_t cr0 = CWEBS0(kc, 2u, as, 0) | CWEBS0(kc, 1u, as, 0);
    if (do_qt && cr0)
        sb0 = snap_ops(kc);
    if (cr0)
        compact_pair_and_scalar(kc, as, 0, 0u);
    compact_update_best_snap(kc, sb, r0);
    if (!do_qt)
        return;
    sk_copsnap_p snaps[3] = { bs, &sa, &sb0 };
    int32_t flags[3] = { as, md, cr0 };
    compact_run_quad_trial(kc, snaps, flags, sb, r0);
    free_snap(&sa);
    if (cr0)
        free_snap(&sb0);
}

static void compact_sweep_base_grid(sk_kcp kc, sk_copsnap_p base, sk_ci32 b_near_q[3],
    OpSnap *sb, sk_u32p r0)
{
    int32_t b = b_near_q[0], near = b_near_q[1], md_max = (b == 1 && !near) ? 0 : 2;
    for (int32_t as = 1; as <= 2; ++as) {
        for (int32_t md = b ? 0 : 1; md <= md_max; ++md) {
            int32_t cfg[3] = { as, md, near && b_near_q[2] };
            compact_eval_grid_mode(kc, base, cfg, sb, r0);
        }
    }
}

static void compact_search_sub_grid(sk_kcp kc, sk_copsnap_p s0, sk_u32p r0, int32_t any_q)
{
    OpSnap sb = snap_ops(kc), sq = {0}, sp = {0};
    restore_ops(kc, s0);
    int32_t hq = opt_defrag_units(kc, 4u);
    if (hq) {
        CWEBS0(kc, 4u, 0, 0);
        sq = snap_ops(kc);
    }
    int32_t hp = opt_defrag_units(kc, 2u);
    if (hp)
        sp = snap_ops(kc);
    sk_copsnap_p bases[3] = { s0, &sq, &sp };
    int32_t has_b[3] = { 1, hq, hp };
    for (int32_t b = 0; b < 3; ++b) {
        if (!has_b[b])
            continue;
        uint32_t occ16 = sm121_cta_occ(kc->kdef->block, 16u, kc->smem_bytes);
        int32_t near = *r0 > kc->kdef->regs || occ16 > sm121_cta_occ(kc->kdef->block, *r0, kc->smem_bytes);
        if (b == 2 && !near)
            break;
        int32_t b_near_q[3] = { b, near, any_q };
        compact_sweep_base_grid(kc, bases[b], b_near_q, &sb, r0);
    }
    if (hq)
        free_snap(&sq);
    if (hp)
        free_snap(&sp);
    restore_ops(kc, &sb);
    free_snap(&sb);
}

static size_t count_non_id_movs(sk_ckcp kc)
{
    size_t mv = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        if (kc->ops[i]->kind == OP_MOV_R && kc->ops[i]->a != kc->ops[i]->b)
            mv++;
    }
    return mv;
}

static uint32_t compact_occ_reg_ceiling(sk_ckcp kc, uint32_t r0, uint32_t occ0)
{
    uint32_t gcap = r0 >= 128u ? 255u : (r0 + 8u), kcap = kc->kdef->regs > r0 ? kc->kdef->regs : r0,
        cap_r = gcap < kcap ? gcap : kcap, rmax = r0;
    for (uint32_t r = r0 + 2u; r <= cap_r && r <= SKL2_REG_LIMIT; r += 2u) {
        if (sm121_cta_occ(kc->kdef->block, r, kc->smem_bytes) < occ0)
            break;
        rmax = r;
    }
    return rmax;
}

static int32_t coal_trial_improves(uint32_t r0, uint32_t rc, size_t mv, size_t best_mv, uint32_t best_r)
{
    return !(r0 >= 128u || rc <= r0 || (mv < best_mv && best_mv - mv >= SK_SZ((rc - r0) >> 1u))) ? 0
        : mv < best_mv || (mv == best_mv && rc < best_r);
}

static void compact_coalesce_within_occ(sk_kcp kc, uint32_t r0)
{
    uint32_t occ0 = sm121_cta_occ(kc->kdef->block, r0, kc->smem_bytes),
        rmax = compact_occ_reg_ceiling(kc, r0, occ0), clim = rmax >= 4u ? rmax - 2u : 0u;
    if (!clim)
        return;
    OpSnap sbase = snap_ops(kc), sbest = snap_ops(kc);
    size_t best_mv = count_non_id_movs(kc);
    uint32_t best_r = r0;
    for (int32_t md = 0; md < 3 && best_mv > 0u; ++md) {
        uint32_t ca = clim | (md > 0 ? 0x10000u : 0u);
        int32_t bd = md == 2 ? 1 : 0;
        restore_ops(kc, &sbase);
        opt_compact_webs(kc, 4u, 2, 0, bd, ca);
        compact_pair_and_scalar(kc, 2, bd, ca);
        uint32_t rc = kc_used_regs(kc, NULL);
        size_t mv = count_non_id_movs(kc);
        if ((rc <= rmax && sm121_cta_occ(kc->kdef->block, rc, kc->smem_bytes) >= occ0) && coal_trial_improves(r0, rc,
            mv, best_mv, best_r)) {
            free_snap(&sbest);
            sbest = snap_ops(kc);
            best_mv = mv;
            best_r = rc;
        }
    }
    restore_ops(kc, &sbest);
    free_snap(&sbest);
    free_snap(&sbase);
}

static void compact_regs_allow_sub(sk_kcp kc)
{
    OpSnap s0 = snap_ops(kc);
    uint8_t su[256] = {0}, spin[256] = {0}, sq0[256] = {0}, spr0[256] = {0};
    int32_t any_q = 0;
    scan_gpr_widths(kc, su, spin, sq0, spr0);
    for (uint32_t q = 0u; q < 252u; q += 4u) {
        if (sq0[q] && !unit_pinned(spin, q, 4u))
            any_q = 1;
    }
    for (int32_t it = 0; it < 2; ++it) {
        int32_t c = CWEBS0(kc, 2u, 1, 0) | CWEBS0(kc, 1u, 1, 0);
        if (!c)
            break;
    }
    uint32_t r0 = kc_used_regs(kc, NULL);
    if (r0 > 16u)
        compact_search_sub_grid(kc, &s0, &r0, any_q);
    if (kc->opt_mode >= 2)
        compact_coalesce_within_occ(kc, r0);
    free_snap(&s0);
}

static void opt_compact_regs(sk_kcp kc, int32_t allow_sub)
{
    if (!kc->op_len)
        return;
    if (allow_sub) {
        compact_regs_allow_sub(kc);
        return;
    }
    compact_pair_and_scalar(kc, 0, 0, 0u);
    uint8_t u0[256] = {0}, p0[256] = {0}, q0[256] = {0}, pr0[256] = {0};
    int32_t any_qp = 0;
    scan_gpr_widths(kc, u0, p0, q0, pr0);
    for (uint32_t q = 0u; q < 252u; q += 4u) {
        if (q0[q] && (pr0[q] || pr0[q + 2u]))
            any_qp = 1;
    }
    if (!any_qp)
        return;
    uint32_t lim0 = max_used_gpr_lim(kc);
    OpSnap sn = snap_ops(kc);
    CWEBS0(kc, 2u, 0, 1);
    int32_t ok = CWEBS0(kc, 4u, 0, 0);
    if (ok)
        compact_pair_and_scalar(kc, 0, 0, 0u);
    if (!ok || max_used_gpr_lim(kc) >= lim0)
        restore_ops(kc, &sn);
    free_snap(&sn);
}

static int32_t scalar_use_only_width_one(sk_opp u, uint32_t rd)
{
    if (u->pred != ISA_PT && OP_WR(u, rd))
        return 0;
    OpGprSlot sl[6];
    size_t sn = op_gpr_operands(u, sl);
    int32_t hit = 0;
    for (size_t s = 0u; s < sn; ++s) {
        if (sl[s].is_wr || *sl[s].reg >= 255u)
            continue;
        if (*sl[s].reg == rd && sl[s].width == 1u)
            hit = 1;
        else if (rd >= *sl[s].reg && rd < *sl[s].reg + sl[s].width)
            return 0;
    }
    return hit;
}

static int32_t is_hoistable_const_op(sk_copp op)
{
    if (op->pred != ISA_PT || op->forced_wait || op->a >= 255u)
        return 0;
    return (op->kind == OP_MOV_I && op->imm) ? 1 : op->kind == OP_LDC && op->c == 32u && op->d == ISA_RZ;
}

static int32_t opt_mov_i_hoistable(sk_kcp kc, size_t i, size_t be, sk_cu32 tot_reads[256])
{
    sk_opp op = kc->ops[i];
    if (!is_hoistable_const_op(op))
        return 0;
    uint32_t rd = op->a, lr = 0u;
    int32_t killed = 0;
    for (size_t k = i + 1u; k < be; ++k) {
        sk_opp u = kc->ops[k];
        if (OP_RD(u, rd)) {
            if (!scalar_use_only_width_one(u, rd))
                return 0;
            lr++;
        }
        if (OP_WR(u, rd)) {
            if (u->pred != ISA_PT)
                return 0;
            killed = 1;
            break;
        }
        if (u->is_exit && u->pred == ISA_PT) {
            killed = 1;
            break;
        }
    }
    return lr >= 1u && (op->kind != OP_MOV_I || killed || lr == tot_reads[rd]);
}

typedef struct LdcStepCtx {
    uint32_t rd, fr;
    int32_t do_rw;
    sk_i32p k0, k1;
    sk_u32p lr0, lr1;
} LdcStepCtx;
typedef const LdcStepCtx *sk_cldcstepctx_p;

static int32_t ldc_pair_slot_ok(const OpGprSlot *sl, sk_cldcstepctx_p c, int32_t matched[2])
{
    sk_i32p k1_ = c->k1;
    uint32_t r = *sl->reg, w = sl->width, rd = c->rd;
    if (r == rd && w == 2u && !*c->k0 && !*k1_) {
        matched[0] = 1;
        matched[1] = 1;
        (*c->lr0)++;
        (*c->lr1)++;
        if (c->do_rw)
            *sl->reg = c->fr;
        return 1;
    }
    if (r == rd && w == 1u && !*c->k0) {
        matched[0] = 1;
        (*c->lr0)++;
        if (c->do_rw)
            *sl->reg = c->fr;
        return 1;
    }
    if (r == rd + 1u && w == 1u && !*k1_) {
        matched[1] = 1;
        (*c->lr1)++;
        if (c->do_rw)
            *sl->reg = c->fr + 1u;
        return 1;
    }
    return (r >= rd + 2u || r + w <= rd) ? 1 : (r == rd && *c->k0 && (w == 1u || *k1_)) || (r == rd + 1u && w
        == 1u && *k1_);
}

static int32_t ldc_pair_reads_ok(sk_opp u, OpGprSlot sl[6], size_t sn, sk_cldcstepctx_p c)
{
    int32_t matched[2] = { 0, 0 };
    for (size_t s = 0u; s < sn; ++s) {
        if (!sl[s].is_wr && *sl[s].reg < 255u && !ldc_pair_slot_ok(&sl[s], c, matched))
            return 0;
    }
    if (!*c->k0 && OP_RD(u, c->rd) && !matched[0])
        return 0;
    if (!*c->k1 && OP_RD(u, c->rd + 1u) && !matched[1])
        return 0;
    if (c->do_rw)
        opt_refresh_slots_rw(u, sl, sn);
    return 1;
}

static int32_t opt_ldc_pair_step(sk_opp u, sk_cldcstepctx_p c)
{
    uint32_t rd_ = c->rd;
    OpGprSlot sl[6];
    size_t sn = op_gpr_operands(u, sl);
    if (c->fr < 254u && unit_in_rset(&u->writes, c->fr, 2u))
        return 0;
    if (u->pred != ISA_PT && unit_in_rset(&u->writes, rd_, 2u))
        return 0;
    if (unit_in_rset(&u->reads, rd_, 2u) && !ldc_pair_reads_ok(u, sl, sn, c))
        return 0;
    if (OP_WR(u, rd_)) {
        if (u->pred != ISA_PT)
            return 0;
        *c->k0 = 1;
    }
    if (OP_WR(u, rd_ + 1u)) {
        if (u->pred != ISA_PT)
            return 0;
        *c->k1 = 1;
    }
    return 1;
}

#define opt_ldc64_step(u, rd, fr, drw, k0, k1, lr0, lr1) \
    opt_ldc_pair_step(u, &(LdcStepCtx){ (rd), fr, drw, k0, k1, lr0, (lr1) })

static uint8_t opt_const_hoist_kind(sk_kcp kc, size_t i, size_t be, sk_cu32 tot_reads[256])
{
    sk_opp op = kc->ops[i];
    int32_t is_ldc64 = op->kind == OP_LDC && op->c == 64u && op->d == ISA_RZ,
        pt_even = op->pred == ISA_PT && !op->forced_wait && op->a < 254u && (op->a & 1u) == 0u;
    if (is_ldc64 && pt_even) {
        int32_t k0 = 0, k1 = 0;
        uint32_t lr0 = 0u, lr1 = 0u, rd = op->a;
        for (size_t k = i + 1u; k < be && !(k0 && k1); ++k) {
            if (!opt_ldc64_step(kc->ops[k], rd, 255u, 0, &k0, &k1, &lr0, &lr1))
                return 0u;
        }
        int32_t all_cov = (k0 || lr0 == tot_reads[rd]) && (k1 || lr1 == tot_reads[rd + 1u]);
        return (lr0 + lr1 > 0u && all_cov) ? 2u : 0u;
    }
    return opt_mov_i_hoistable(kc, i, be, tot_reads) ? 1u : 0u;
}


static uint32_t search_cliff_budget_reg(sk_ckcp kc, sk_cu32 bounds[3], uint32_t occ0)
{
    uint32_t need = bounds[0], lo = bounds[1], max_bud = bounds[2], bud = need;
    if (need > 16u && sm121_cta_occ(kc->kdef->block, lo, kc->smem_bytes) > occ0) {
        for (uint32_t r = need - 2u; r >= lo; r -= 2u) {
            if (sm121_cta_occ(kc->kdef->block, r, kc->smem_bytes) > occ0)
                return r;
        }
        return bud;
    }
    for (uint32_t r = need + 2u; r <= max_bud; r += 2u) {
        if (sm121_cta_occ(kc->kdef->block, r, kc->smem_bytes) < occ0)
            break;
        bud = r;
    }
    return bud;
}

static uint32_t opt_cliff_reg_cap(sk_kcp kc, sk_rsp used_r, int32_t mode)
{
    rset_clear(used_r);
    for (size_t i = 0u; i < kc->op_len; ++i) {
        rset_or(used_r, &kc->ops[i]->reads);
        rset_or(used_r, &kc->ops[i]->writes);
    }
    uint32_t need = kc_used_regs(kc, NULL), kmax = kc->kdef->regs > need ? kc->kdef->regs : need,
        max_bud = (kmax + 1u) & ~1u, occ0 = sm121_cta_occ(kc->kdef->block, need, kc->smem_bytes), bud = need,
        dmax = mode >= 2 ? 2u : 24u, lo = need > 16u + dmax ? need - dmax : 16u;
    uint32_t bounds[3] = { need, lo, max_bud };
    bud = search_cliff_budget_reg(kc, bounds, occ0);
    if (bud < 4u)
        return 0u;
    return bud - 2u < SKL2_REG_LIMIT ? bud - 2u : SKL2_REG_LIMIT;
}

