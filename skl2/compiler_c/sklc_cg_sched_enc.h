#pragma once

typedef struct UniAluSpec {
    OpKind kind;
    uint32_t b, c, d, imm, e;
    int32_t flags;
} UniAluSpec;

typedef struct UniTrackState {
    int32_t ur_of[256];
    uint8_t has_imm[256];
    uint32_t imm_of[256];
    int32_t dom_ur[256];
    uint8_t dom_hi[256];
    uint32_t dom_im[256];
} UniTrackState;
typedef const UniTrackState *sk_cunitrackst_p;

static sk_opp build_uni_alu_op(sk_arp a, uint32_t urd, const UniAluSpec *sp)
{
    OpKind kind_ = sp->kind;
    sk_opp u = alloc_code_op(a, kind_);
    u->a = urd;
    u->b = sp->b;
    u->c = sp->c;
    u->d = sp->d;
    u->imm = sp->imm;
    u->e = sp->e;
    u->flags = sp->flags;
    u->fixed_lat = 6u;
    op_add_ur(&u->uwrites, urd);
    if (kind_ != OP_USHF_R_I && sp->b < SKL2_UREG_LIMIT)
        OP_UR1(u, sp->b);
    if (sp->c < SKL2_UREG_LIMIT)
        OP_UR1(u, sp->c);
    int32_t has_d = kind_ == OP_UIADD3_R || kind_ == OP_UIMAD_R || kind_ == OP_ULOP3_R;
    if (has_d && sp->d < SKL2_UREG_LIMIT)
        OP_UR1(u, sp->d);
    return u;
}

static int32_t reg_has_uni_imm(uint32_t r, int32_t allow_rz, sk_cunitrackst_p st, sk_u32p out_imm)
{
    if (allow_rz && r == ISA_RZ) {
        *out_imm = 0u;
        return 1;
    }
    if (r >= 255u || !st->has_imm[r])
        return 0;
    *out_imm = st->imm_of[r];
    return 1;
}

static int32_t match_uni_iadd_reg(sk_copp op, sk_cunitrackst_p st, UniAluSpec *sp)
{
    int32_t flags_ = op->flags;
    int32_t ua = op->b < 255u ? st->ur_of[op->b] : -1, ub0 = op->c < 255u ? st->ur_of[op->c] : -1,
        uc0 = ur_or_urz(op->d, st->ur_of);
    if (ua >= 0 && ub0 >= 0 && uc0 >= 0) {
        *sp = (UniAluSpec){ OP_UIADD3_R, (uint32_t)ua, (uint32_t)ub0, (uint32_t)uc0, 0u, 0u, flags_ };
        return 1;
    }
    uint32_t im = 0u;
    if (op->d == ISA_RZ && ua >= 0 && reg_has_uni_imm(op->c, 0, st, &im)) {
        *sp = (UniAluSpec){ OP_UIADD3_I, (uint32_t)ua, ISA_URZ, ISA_URZ,
            (flags_ & 2) ? (0u - im) : im, 0u, flags_ & 1 };
        return 1;
    }
    if (op->d == ISA_RZ && ub0 >= 0 && reg_has_uni_imm(op->b, 1, st, &im)) {
        *sp = (UniAluSpec){ OP_UIADD3_I, (uint32_t)ub0, ISA_URZ, ISA_URZ,
            (flags_ & 1) ? (0u - im) : im, 0u, (flags_ >> 1) & 1 };
        return 1;
    }
    return 0;
}

static int32_t match_uni_lop_tail(sk_copp op, sk_cunitrackst_p st, uint32_t uc0, UniAluSpec *sp)
{
    int32_t ua = op->b < 255u ? st->ur_of[op->b] : -1, ub0 = op->c < 255u ? st->ur_of[op->c] : -1;
    uint32_t im = 0u;
    if (ua >= 0 && ub0 >= 0) {
        *sp = (UniAluSpec){ OP_ULOP3_R, (uint32_t)ua, (uint32_t)ub0, uc0, 0u, op->e, 0 };
        return 1;
    }
    if (ua >= 0 && reg_has_uni_imm(op->c, 0, st, &im)) {
        *sp = (UniAluSpec){ OP_ULOP3_I, (uint32_t)ua, uc0, op->e, im, 0u, 0 };
        return 1;
    }
    return 0;
}

static int32_t match_uni_imad_lop_reg(sk_copp op, sk_cunitrackst_p st, UniAluSpec *sp)
{
    int32_t ua = op->b < 255u ? st->ur_of[op->b] : -1, ub0 = op->c < 255u ? st->ur_of[op->c] : -1,
        uc0 = ur_or_urz(op->d, st->ur_of);
    uint32_t im = 0u;
    if (uc0 < 0)
        return 0;
    if (op->kind != OP_IMAD_R)
        return match_uni_lop_tail(op, st, (uint32_t)uc0, sp);
    if (ua >= 0 && ub0 >= 0) {
        *sp = (UniAluSpec){ OP_UIMAD_R, (uint32_t)ua, (uint32_t)ub0, (uint32_t)uc0, 0u, 0u, 0 };
        return 1;
    }
    int32_t u_src = -1;
    if (ua >= 0 && reg_has_uni_imm(op->c, 0, st, &im))
        u_src = ua;
    else if (ub0 >= 0 && reg_has_uni_imm(op->b, 0, st, &im))
        u_src = ub0;
    if (u_src >= 0)
        *sp = (UniAluSpec){ OP_UIMAD_I, (uint32_t)u_src, (uint32_t)uc0, ISA_URZ, im, 0u, 0 };
    return u_src >= 0;
}

static int32_t match_uni_alu_spec(sk_copp op, sk_cunitrackst_p st, UniAluSpec *sp)
{
    int32_t flags_ = op->flags;
    OpKind kind_ = op->kind;
    int32_t ub = op->b < 255u ? st->ur_of[op->b] : -1, uc_z = ur_or_urz(op->c, st->ur_of);
    if (is_plain_shl_op(op) && op->imm < 32u && ub >= 0) {
        *sp = (UniAluSpec){ OP_USHF_L_I, (uint32_t)ub, ISA_URZ, ISA_URZ, op->imm, 0u, 0 };
        return 1;
    }
    if (kind_ == OP_SHF_R_I && op->b < 32u && op->c < 255u && st->ur_of[op->c] >= 0) {
        *sp = (UniAluSpec){ OP_USHF_R_I, op->b, (uint32_t)st->ur_of[op->c], ISA_URZ, 0u, 0u, flags_ };
        return 1;
    }
    if (kind_ == OP_IADD3_I && (flags_ & ~1) == 0 && ub >= 0 && uc_z >= 0) {
        *sp = (UniAluSpec){ OP_UIADD3_I, (uint32_t)ub, (uint32_t)uc_z, ISA_URZ, op->imm, 0u, flags_ };
        return 1;
    }
    if (kind_ == OP_IADD3_R && (flags_ & ~3) == 0)
        return match_uni_iadd_reg(op, st, sp);
    if (kind_ == OP_IMAD_I && ub >= 0 && uc_z >= 0) {
        *sp = (UniAluSpec){ OP_UIMAD_I, (uint32_t)ub, (uint32_t)uc_z, ISA_URZ, op->imm, 0u, 0 };
        return 1;
    }
    if (kind_ == OP_LOP3_I && ub >= 0 && uc_z >= 0) {
        *sp = (UniAluSpec){ OP_ULOP3_I, (uint32_t)ub, (uint32_t)uc_z, op->d, op->imm, 0u, 0 };
        return 1;
    }
    if (kind_ == OP_IMAD_R || kind_ == OP_LOP3_R)
        return match_uni_imad_lop_reg(op, st, sp);
    return 0;
}

static int32_t same_uni_alu_spec(sk_copp x, const UniAluSpec *sp)
{
    if (x->kind != sp->kind || x->b != sp->b || x->c != sp->c || x->d != sp->d)
        return 0;
    return x->imm == sp->imm && x->e == sp->e && x->flags == sp->flags;
}

static int32_t lower_uni_alu_op(sk_kcp kc, sk_copp op, sk_cunitrackst_p st,
    sk_opp uops[64], sk_szp un)
{
    UniAluSpec sp;
    if (!match_uni_alu_spec(op, st, &sp))
        return -1;
    for (size_t j = 0u; j < *un; ++j) {
        if (same_uni_alu_spec(uops[j], &sp))
            return (int32_t)uops[j]->a;
    }
    if (*un >= 64u)
        return -1;
    int32_t urd = kc_alloc_ur(kc, 1u, 1u, 6u, 1);
    if (urd < 0)
        return -1;
    uops[(*un)++] = build_uni_alu_op(kc->a, (uint32_t)urd, &sp);
    return urd;
}

static void reset_uni_bb_state(UniTrackState *st)
{
    memcpy(st->ur_of, st->dom_ur, 256u * sizeof(int32_t));
    memcpy(st->has_imm, st->dom_hi, 256u * sizeof(uint8_t));
    memcpy(st->imm_of, st->dom_im, 256u * sizeof(uint32_t));
}

static void set_uni_reg_val(UniTrackState *st, uint32_t dst, int32_t set_dom, int32_t uval, sk_cu32 hi_im[2])
{
    st->ur_of[dst] = uval;
    st->has_imm[dst] = (uint8_t)hi_im[0];
    st->imm_of[dst] = hi_im[1];
    if (set_dom) {
        st->dom_ur[dst] = uval;
        st->dom_hi[dst] = (uint8_t)hi_im[0];
        st->dom_im[dst] = hi_im[1];
    }
}

typedef struct UniLowerBundle {
    UniTrackState st;
    sk_opp uops[64];
    size_t un;
} UniLowerBundle;

static int32_t step_uni_scalar_op(sk_kcp kc, sk_opp op, int32_t set_dom,
    uint64_t body_uwr, UniLowerBundle *ub)
{
    UniTrackState *st = &ub->st;
    uint32_t dst = op->a, z_im[2] = { 0u, 0u };
    if (op->kind == OP_MOV_U && op->b < 63u && (body_uwr & (1ull << op->b)) == 0ull) {
        set_uni_reg_val(st, dst, set_dom, (int32_t)op->b, z_im);
        return 1;
    }
    if (op->kind == OP_MOV_I) {
        uint32_t imm_v[2] = { 1u, op->imm };
        set_uni_reg_val(st, dst, set_dom, -1, imm_v);
        return 1;
    }
    if (op->kind == OP_MOV_R) {
        int32_t nu = (op->b != ISA_RZ && op->b < 255u) ? st->ur_of[op->b] : -1;
        uint32_t nh = op->b == ISA_RZ ? 1u : (op->b < 255u ? st->has_imm[op->b] : 0u),
            ni = (op->b != ISA_RZ && op->b < 255u) ? st->imm_of[op->b] : 0u, mv_im[2] = { nh, ni };
        set_uni_reg_val(st, dst, set_dom, nu, mv_im);
        return 1;
    }
    int32_t ureg = lower_uni_alu_op(kc, op, st, ub->uops, &ub->un);
    if (ureg < 0)
        return 0;
    opt_set_mov_i(op, 0u);
    op->kind = OP_MOV_U;
    op->b = (uint32_t)ureg;
    OP_UR1(op, (uint32_t)ureg);
    set_uni_reg_val(st, dst, set_dom, ureg, z_im);
    return 1;
}


static void clear_uni_written_regs(sk_copp op, UniTrackState *st)
{
    for (uint32_t wj = 0u; wj < 4u; ++wj) {
        for (uint64_t wm = op->writes.w[wj]; wm != 0u; wm &= wm - 1u) {
            uint32_t r = (wj << 6u) + (uint32_t)__builtin_ctzll(wm);
            if (r < 255u) {
                st->ur_of[r] = -1;
                st->has_imm[r] = 0u;
            }
        }
    }
}

static size_t find_uni_blk0_end(sk_ckcp kc, sk_szp out_ins)
{
    sk_oppp ops_ = kc->ops;
    *out_ins = 1u;
    for (size_t k = 0u; k < kc->op_len; ++k) {
        if (ops_[k]->kind == OP_LABEL || ops_[k]->is_branch || ops_[k]->is_exit)
            return k;
        if (ops_[k]->kind != OP_BAR_SYNC && is_prol_uni_op(ops_[k]->kind))
            *out_ins = k + 1u;
    }
    return kc->op_len;
}

static int32_t skip_self_mov_uni(sk_kcp kc, sk_oppp op_ptr)
{
    sk_opp op = *op_ptr;
    if (op->kind != OP_MOV_R || op->a != op->b)
        return 0;
    if (!op->forced_wait)
        return 1;
    *op_ptr = MKNOP1(kc, op->forced_wait);
    return 0;
}

static void sweep_uni_lower_ops(sk_kcp kc, sk_csz ip_b0[2], sk_cu32 wr_cnt[256],
    uint64_t body_uwr, UniLowerBundle *ub)
{
    size_t ins_pos = ip_b0[0], blk0_end = ip_b0[1];
    for (size_t i = 0u; i < kc->op_len; ++i) {
        sk_opp op = kc->ops[i];
        if (skip_self_mov_uni(kc, &op))
            continue;
        if (i >= blk0_end && op->kind == OP_LABEL) {
            reset_uni_bb_state(&ub->st);
            continue;
        }
        int32_t can_trk = i >= ins_pos && op->pred == ISA_PT && !op->forced_wait && is_single_gpr_wr(op);
        if (can_trk && step_uni_scalar_op(kc, op, i < blk0_end && wr_cnt[op->a] == 1u, body_uwr, ub))
            continue;
        clear_uni_written_regs(op, &ub->st);
        if (i >= blk0_end && (op->is_branch || op->is_exit))
            reset_uni_bb_state(&ub->st);
    }
}

static void opt_lower_uniform_alu(sk_kcp kc)
{
    if (kc->kdef->regs < 16u || kc->op_len < 4u)
        return;
    uint32_t wr_cnt[256] = {0};
    UniLowerBundle ub;
    SK_ZERO(ub);
    for (size_t k = 0u; k < 256u; ++k) {
        ub.st.ur_of[k] = -1;
        ub.st.dom_ur[k] = -1;
    }
    for (size_t i = 0u; i < kc->op_len; ++i) {
        for (uint32_t wj = 0u; wj < 4u; ++wj) {
            for (uint64_t wm = kc->ops[i]->writes.w[wj]; wm != 0u; wm &= wm - 1u) {
                uint32_t r = (wj << 6u) + (uint32_t)__builtin_ctzll(wm);
                if (r < 255u)
                    wr_cnt[r]++;
            }
        }
    }
    size_t ins_pos = 1u, blk0_end = find_uni_blk0_end(kc, &ins_pos), ip_b0[2] = { ins_pos, blk0_end };
    sweep_uni_lower_ops(kc, ip_b0, wr_cnt, kc_mutable_urs(kc, ins_pos), &ub);
    if (ub.un > 0u)
        insert_ops_at(kc, ins_pos, ub.uops, ub.un);
}

static int32_t should_try_lower_opt_mode(sk_ckcp kc, int32_t m, sk_cu32 r_o_r2[3])
{
    uint32_t rbest = r_o_r2[0], obest = r_o_r2[1], r2 = r_o_r2[2];
    if (kc->strict_reg_budget && rbest > kc->kdef->regs)
        return 1;
    if (m < 0 || (!m && obest * ((kc->kdef->block + 31u) / 32u) >= 28u))
        return 0;
    return sm121_cta_occ(kc->kdef->block, (m == 2 ? 32u : (r2 > 36u ? r2 - 20u : 16u)), kc->smem_bytes) > obest;
}


static void reset_and_run_opt_mode(sk_kcp kc, uint64_t u_s0, sk_copsnap_p s0, int32_t m)
{
    kc->ur_used = u_s0;
    kc->ur_ever = u_s0;
    restore_ops(kc, s0);
    optimize_ops(kc, m > 0 ? m : 0);
    if (m >= 0)
        reorder_ops(kc, m > 0, 0);
}

static void sched_search_opt_modes(sk_kcp kc, uint64_t u_s0, sk_copsnap_p s0,
    OpSnap *spre, uint32_t rbest)
{
    sk_clkp kdef_ = kc->kdef;
    uint32_t obest = sm121_cta_occ(kdef_->block, rbest, kc->smem_bytes), r2 = rbest;
    int32_t worth = (kc->strict_reg_budget && rbest > kdef_->regs)
        || sm121_cta_occ(kdef_->block, 32u, kc->smem_bytes) > obest;
    if (rbest <= 18u || !worth)
        return;
    OpSnap sb = snap_ops(kc);
    int32_t prev_c = 1;
    for (int32_t m = 2; m >= -1; --m) {
        uint32_t r_o_r2[3] = { rbest, obest, r2 };
        if (!should_try_lower_opt_mode(kc, m, r_o_r2))
            break;
        reset_and_run_opt_mode(kc, u_s0, s0, m);
        if ((m >= 2) == prev_c && ops_eq(kc, spre))
            continue;
        free_snap(spre);
        *spre = snap_ops(kc);
        prev_c = m >= 2;
        opt_compact_regs(kc, 1);
        opt_dedup_phys(kc);
        opt_clean_cfg(kc);
        uint32_t rm = kc_used_regs(kc, NULL), om = sm121_cta_occ(kdef_->block, rm, kc->smem_bytes);
        if (m == 2)
            r2 = rm;
        uint32_t cur_ro[2] = { rm, om }, best_ro[2] = { rbest, obest };
        if (((cur_ro[1] > best_ro[1]) || (kc->strict_reg_budget && best_ro[0] > kdef_->regs
            && cur_ro[0] < best_ro[0]))) {
            free_snap(&sb);
            sb = snap_ops(kc);
            obest = om;
            rbest = rm;
        }
    }
    restore_ops(kc, &sb);
    free_snap(&sb);
}

static void sched_solve_dist_fp(sk_cvcp real_ops, const OpCfg *g, SchedDist *in_dist)
{
    for (int32_t chg = 1; chg;) {
        chg = 0;
        for (size_t rb = g->nb; rb > 0u; --rb) {
            size_t b = rb - 1u;
            SchedDist out_d, ni;
            memset(&out_d, SD_INF, sizeof out_d);
            for (int32_t k = 0; k < 2; ++k) {
                if (g->succ[b][k] >= 0)
                    sched_min_bytes((sk_i8p)&out_d, (const sk_i8p)&in_dist[g->succ[b][k]], sizeof out_d);
            }
            sched_step_back((CodeOp *const *)real_ops->items, g->blk_s[b], g->blk_e[b], &out_d, &ni);
            if (memcmp(&ni, &in_dist[b], sizeof ni) != 0) {
                in_dist[b] = ni;
                chg = 1;
            }
        }
    }
}

typedef struct SchedIssueCtx {
    SchedState ss;
    int32_t bar_has[SKL2_BAR_COUNT], bar_cyc[SKL2_BAR_COUNT], cur_cycle;
    sk_opp last_real;
    sk_vcp sched_ops;
    const SchedDist *in_dist;
} SchedIssueCtx;

static int32_t sched_one_gpr_read_cyc(sk_copp op, int32_t r, int32_t op_i32, const SchedState *ss)
{
    int32_t extra = (op->pipe == PIPE_INT64 || (op->pipe == PIPE_MMA && ss->ready_r_pipe[r] != PIPE_MMA)) ? 3 : 0,
        same4 = (ss->ready_r_pipe[r] == PIPE_FP32 && op->pipe == PIPE_FP32) || (ss->ready_r_i32[r] && op_i32),
        need = ss->ready_r_cyc[r] + (same4 ? 4 : ss->ready_r_lat[r] + extra);
    if (RS_HAS(op->mem_addr_reads, (uint32_t)r))
        need = imax(need, ss->ready_r_cyc[r] + ss->ready_r_lat[r] + 1);
    return need;
}

static int32_t sched_gpr_ready_need(sk_copp op, int32_t op_i32, const SchedState *ss, int32_t need)
{
    for (uint32_t wj = 0u; wj < 4u; ++wj) {
        for (uint64_t rm = op->reads.w[wj]; rm != 0u; rm &= rm - 1u) {
            int32_t r = (int32_t)((wj << 6u) + (uint32_t)__builtin_ctzll(rm));
            if (r < 255 && ss->ready_r_has[r])
                need = imax(need, sched_one_gpr_read_cyc(op, r, op_i32, ss));
        }
        for (uint64_t wm = op->writes.w[wj]; wm != 0u; wm &= wm - 1u) {
            int32_t r = (int32_t)((wj << 6u) + (uint32_t)__builtin_ctzll(wm));
            if (r < 255)
                need = imax(need, ss->war_ready_r[r]);
        }
    }
    return need;
}

static int32_t sched_pred_bar_ready_need(sk_copp op, const SchedIssueCtx *ic, int32_t need)
{
    int32_t slk = op_fast_pred_read(op) ? 8 : 0;
    for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
        if ((op->preads & (1u << p)) != 0u)
            need = imax(need, ic->ss.ready_p[p] - slk);
        if ((op->pwrites & (1u << p)) != 0u)
            need = imax(need, ic->ss.war_ready_p[p]);
    }
    for (uint32_t sb = 0u; op->wait != 0u && sb < SKL2_BAR_COUNT; ++sb) {
        if ((op->wait & (1u << sb)) != 0u && ic->bar_has[sb])
            need = imax(need, ic->bar_cyc[sb] + 5);
    }
    if (op->kind == OP_DEPBAR_LE && ic->bar_has[0])
        need = imax(need, ic->bar_cyc[0] + 5);
    return need;
}

static int32_t sched_op_ready_need(sk_copp op, int32_t op_i32, const SchedIssueCtx *ic)
{
    int32_t need = sched_gpr_ready_need(op, op_i32, &ic->ss, ic->cur_cycle), u_ex = op->pipe == PIPE_MMA ? 3 : 0;
    for (uint32_t u = 0u; u < 64u; ++u) {
        if ((op->ureads & (1ull << u)) != 0u && ic->ss.ready_ur_has[u])
            need = imax(need, ic->ss.ready_ur_cyc[u] + ic->ss.ready_ur_lat[u] + u_ex);
        if ((op->uwrites & (1ull << u)) != 0u)
            need = imax(need, ic->ss.war_ready_ur[u]);
    }
    return sched_pred_bar_ready_need(op, ic, need);
}

static void sched_bump_war_words(sk_cu64 words[4], int32_t target_cyc, int32_t war_ready[256])
{
    for (uint32_t wj = 0u; wj < 4u; ++wj) {
        for (uint64_t m = words[wj]; m != 0u; m &= m - 1u) {
            int32_t r = (int32_t)((wj << 6u) + (uint32_t)__builtin_ctzll(m));
            if (r < 255)
                war_ready[r] = imax(war_ready[r], target_cyc);
        }
    }
}

static void sched_record_gpr_issue(sk_copp op, int32_t op_i32, int32_t r_war, SchedIssueCtx *ic)
{
    for (uint32_t wj = 0u; wj < 4u; ++wj) {
        for (uint64_t wm = op->writes.w[wj]; wm != 0u; wm &= wm - 1u) {
            int32_t r = (int32_t)((wj << 6u) + (uint32_t)__builtin_ctzll(wm));
            if (r < 255) {
                ic->ss.ready_r_has[r] = 1;
                ic->ss.ready_r_cyc[r] = ic->cur_cycle;
                ic->ss.ready_r_pipe[r] = op->pipe;
                ic->ss.ready_r_lat[r] = op->fixed_lat;
                ic->ss.ready_r_i32[r] = (uint8_t)op_i32;
            }
        }
    }
    sched_bump_war_words(op->mem_addr_reads.w, ic->cur_cycle + 6, ic->ss.war_ready_r);
    if (op->var_lat || op->pipe == PIPE_MMA || op->kind == OP_R2UR)
        sched_bump_war_words(op->reads.w, ic->cur_cycle + r_war, ic->ss.war_ready_r);
}

static void sched_record_bar_issue(sk_copp op, SchedIssueCtx *ic)
{
    if (op->var_lat) {
        ic->bar_has[op->wr] = 1;
        ic->bar_cyc[op->wr] = ic->cur_cycle;
    } else if (op->kind == OP_LDGDEPBAR) {
        ic->bar_has[0] = 1;
        ic->bar_cyc[0] = ic->cur_cycle;
    }
    if (op->rd < SKL2_BAR_COUNT) {
        ic->bar_has[op->rd] = 1;
        ic->bar_cyc[op->rd] = ic->cur_cycle;
    }
}

static void sched_record_ur_issue(sk_copp op, int32_t cur_cycle_, int32_t r_war, SchedIssueCtx *ic)
{
    for (uint32_t u = 0u; u < 64u; ++u) {
        if ((op->uwrites & (1ull << u)) != 0u) {
            ic->ss.ready_ur_has[u] = 1;
            ic->ss.ready_ur_cyc[u] = cur_cycle_;
            ic->ss.ready_ur_lat[u] = (int32_t)op->fixed_lat;
            if (op->fixed_lat > 6u)
                ic->ss.war_ready_ur[u] = imax(ic->ss.war_ready_ur[u], cur_cycle_ + (int32_t)op->fixed_lat);
        }
        if ((op->ureads & (1ull << u)) != 0u)
            ic->ss.war_ready_ur[u] = imax(ic->ss.war_ready_ur[u], cur_cycle_ + r_war);
    }
}

static void sched_record_op_issue(sk_copp op, int32_t op_i32, SchedIssueCtx *ic)
{
    int32_t cur_cycle_ = ic->cur_cycle, mma_war = op->kind == OP_HMMA ? 10 : 18,
        r_war = op->pipe == PIPE_MMA ? mma_war : 6;
    sched_record_gpr_issue(op, op_i32, r_war, ic);
    sched_record_ur_issue(op, cur_cycle_, r_war, ic);
    int32_t p_war = op->var_lat || !rset_empty(&op->mem_addr_reads);
    for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
        if ((op->pwrites & (1u << p)) != 0u)
            ic->ss.ready_p[p] = cur_cycle_ + 13;
        if (p_war && (op->preads & (1u << p)) != 0u)
            ic->ss.war_ready_p[p] = imax(ic->ss.war_ready_p[p], cur_cycle_ + 6);
    }
    sched_record_bar_issue(op, ic);
}

static void sched_issue_one_block(sk_kcp kc, sk_cvcp real_ops, const OpCfg *g,
    size_t b, SchedIssueCtx *ic)
{
    for (size_t i = g->blk_s[b]; i < g->blk_e[b]; ++i) {
        sk_opp op = real_ops->items[i];
        if (op->kind == OP_LABEL) {
            skl2_vec_push(ic->sched_ops, op);
            continue;
        }
        int32_t op_i32 = op_is_int32_pipe(op), need = sched_op_ready_need(op, op_i32, ic),
            is_cf = (i + 1u == g->blk_e[b]) && (op->kind == OP_BRA || op->kind == OP_BSYNC);
        for (int32_t k = 0; is_cf && k < 2; ++k) {
            if (g->succ[b][k] >= 0) {
                int32_t sn = sched_need_succ(&ic->ss, ic->bar_has, ic->bar_cyc,
                    ic->cur_cycle, &ic->in_dist[g->succ[b][k]]);
                need = imax(need, sn - imax(op_base_stall(op), (int32_t)op->min_stall));
            }
        }
        drain_stall_gap(kc->a, ic->sched_ops, &ic->last_real, &ic->cur_cycle, need - ic->cur_cycle);
        op->stall = (uint8_t)op_base_stall(op);
        sched_record_op_issue(op, op_i32, ic);
        ic->cur_cycle += imax((int32_t)op->stall, (int32_t)op->min_stall);
        skl2_vec_push(ic->sched_ops, op);
        ic->last_real = (is_cf || (op->is_exit && op->pred == ISA_PT)) ? NULL : op;
    }
}

static void sched_issue_blocks(sk_kcp kc, sk_cvcp real_ops, const OpCfg *g,
    sk_cscheddist_p in_dist, sk_vcp sched_ops)
{
    SchedIssueCtx ic;
    SK_ZERO(ic);
    ic.sched_ops = sched_ops;
    ic.in_dist = in_dist;
    for (size_t b = 0u; b < g->nb; ++b) {
        if (ic.last_real)
            drain_stall_gap(kc->a, sched_ops, &ic.last_real, &ic.cur_cycle, (sched_need_succ(&ic.ss, ic.bar_has,
                ic.bar_cyc, ic.cur_cycle, &in_dist[b]) - ic.cur_cycle));
        SK_ZERO(ic.ss);
        memset(ic.bar_has, 0, sizeof ic.bar_has);
        ic.last_real = NULL;
        sched_issue_one_block(kc, real_ops, g, b, &ic);
    }
}

static int32_t has_checked_mem_disp(OpKind k)
{
    return is_global_disp_mem_op(k) || k == OP_LDS_W || k == OP_STS;
}

static Skl2Insn *encode_scheduled_ops(sk_kcp kc, sk_cvcp sched_ops, sk_szp out_count)
{
    Skl2Map label_pc;
    skl2_map_init(&label_pc);
    int64_t pc = 0;
    size_t insn_n = 0u, wi = 0u;
    for (size_t i = 0u; i < sched_ops->len; ++i) {
        sk_opp op = sched_ops->items[i];
        if (op->kind == OP_LABEL)
            SK_MS(label_pc, op->label, (sk_vp)(intptr_t)(pc + 1));
        else {
            pc += 16;
            insn_n++;
        }
    }
    Skl2Insn *insns = skl2_arena_alloc(kc->a, (insn_n > 0u ? insn_n : 1u) * sizeof(Skl2Insn));
    pc = 0;
    uint32_t latch_r[3] = { ISA_RZ, ISA_RZ, ISA_RZ };
    for (size_t i = 0u; i < sched_ops->len; ++i) {
        sk_opp op = sched_ops->items[i];
        if (op->kind == OP_LABEL) {
            latch_r[0] = ISA_RZ;
            latch_r[1] = ISA_RZ;
            latch_r[2] = ISA_RZ;
            continue;
        }
        uint32_t reuse = tune_block_reuse((sk_oppp)sched_ops->items, sched_ops->len, i, latch_r);
        int64_t delta = op->is_branch
            ? ((int64_t)(intptr_t)SK_MG(label_pc, op->target_label) - 1) - (pc + 16) : 0;
        if (has_checked_mem_disp(op->kind)) {
            int64_t lim = op_disp_lim(op->kind);
            if ((int64_t)op->offset < -lim || (int64_t)op->offset >= lim)
                skl2_fail(kc->err, "E_CONST", kc->file, kc->kdef->line,
                    "kernel %s displacement %d exceeds ISA range", kc->kdef->name, op->offset);
        }
        insns[wi++] = encode_one_op(op, delta, reuse);
        pc += 16;
    }
    SK_MF(label_pc);
    *out_count = wi;
    return insns;
}

static Skl2Insn *schedule_and_encode(sk_kcp kc, sk_szp out_count)
{
    uint64_t u_s0 = (1ull << kc->ur_desc) | (1ull << (kc->ur_desc + 1u))
        | 0x3Full | (kc->kdef->has_cluster ? 0x180ull : 0x80ull);
    for (size_t i = 0u; i < kc->op_len; ++i)
        u_s0 |= (kc->ops[i]->ureads | kc->ops[i]->uwrites) & ((1ull << 63u) - 1ull);
    kc->ur_used = u_s0;
    kc->ur_ever = u_s0;
    OpSnap s0 = snap_ops(kc);
    optimize_ops(kc, 3);
    reorder_ops(kc, 1, 0);
    OpSnap spre = snap_ops(kc);
    opt_compact_regs(kc, 1);
    opt_dedup_phys(kc);
    opt_clean_cfg(kc);
    sched_search_opt_modes(kc, u_s0, &s0, &spre, kc_used_regs(kc, NULL));
    opt_hoist_phys_slack(kc);
    opt_unalias_loads(kc);
    opt_hoist_before_acqbulk(kc);
    reorder_ops(kc, 1, 1);
    free_snap(&spre);
    verify_smem_war(kc);
    free_snap(&s0);
    Skl2Vec real_ops, sched_ops;
    skl2_vec_init(&real_ops);
    skl2_vec_init(&sched_ops);
    resolve_scoreboards(kc, &real_ops);
    OpCfg g;
    op_cfg_build((CodeOp *const *)real_ops.items, real_ops.len, &g);
    size_t nbz = g.nb > 0u ? g.nb : 1u;
    SchedDist *in_dist = skl2_xmalloc(nbz * sizeof *in_dist);
    memset(in_dist, SD_INF, nbz * sizeof *in_dist);
    sched_solve_dist_fp(&real_ops, &g, in_dist);
    sched_issue_blocks(kc, &real_ops, &g, in_dist, &sched_ops);
    skl2_xfree(in_dist);
    op_cfg_free(&g);
    Skl2Insn *insns = encode_scheduled_ops(kc, &sched_ops, out_count);
    SK_VF(real_ops);
    SK_VF(sched_ops);
    return insns;
}

