#pragma once

static int32_t is_same_pred_sel(sk_copp df, uint32_t sp)
{
    if (!df || (df->kind != OP_SEL_R && df->kind != OP_SEL_I))
        return 0;
    return (df->kind == OP_SEL_R ? df->d : df->c) == sp;
}

static int32_t fold_sel_true_chain(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256], uint32_t sp)
{
    if (op->b >= 255u || use_cnt[op->b] > 1u || !is_same_pred_sel(def_op[op->b], sp))
        return 0;
    sk_opp df = def_op[op->b];
    if ((df->flags & 1) == (op->flags & 1)) {
        op->b = df->b;
        opt_refresh_scalar_reads(op);
    } else if (df->kind == OP_SEL_R) {
        op->b = df->c;
        opt_refresh_scalar_reads(op);
    } else if (op->kind == OP_SEL_R) {
        op->kind = OP_SEL_I;
        op->b = op->c;
        op->imm = df->imm;
        op->c = sp;
        op->flags ^= 1;
        opt_refresh_scalar_reads(op);
    } else if (df->imm == op->imm) {
        opt_set_mov_i(op, df->imm);
        return 1;
    }
    return 0;
}


static int32_t fold_sel_const_arms(sk_opp op, CodeOp *const def_op[256])
{
    uint32_t imm = 0u, b_imm = 0u;
    if (op->kind == OP_SEL_R) {
        if (op->b == op->c) {
            opt_set_mov(op, op->b);
            return 1;
        }
        int32_t c_ok = opt_try_const_reg(op->c, def_op, &imm);
        if (c_ok && !(op->c == ISA_RZ && opt_try_const_reg(op->b, def_op, &b_imm))) {
            op->kind = OP_SEL_I;
            op->imm = imm;
            op->c = op->d;
            opt_refresh_scalar_reads(op);
        } else if (opt_try_const_reg(op->b, def_op, &imm)) {
            op->kind = OP_SEL_I;
            op->b = op->c;
            op->imm = imm;
            op->c = op->d;
            op->flags ^= 1;
            opt_refresh_scalar_reads(op);
        }
        return 0;
    }
    if (op->kind == OP_SEL_I && opt_try_const_reg(op->b, def_op, &imm) && imm == op->imm) {
        opt_set_mov_i(op, op->imm);
        return 1;
    }
    return 0;
}

static void fold_sel_reg_isetp_eq(sk_opp op, sk_copp pd, CodeOp *const def_op[256], uint32_t cmp)
{
    uint32_t c_ = pd->c, b_ = pd->b;
    int32_t eq_b = (cmp == ISA_CMP_EQ) == ((op->flags & 1) == 0);
    uint32_t ae = eq_b ? op->b : op->c, an = eq_b ? op->c : op->b;
    if ((ae == b_ && an == c_) || (ae == c_ && an == b_)) {
        opt_set_mov(op, an);
        return;
    }
    if (ae >= 255u || !def_op[ae] || def_op[ae]->kind != OP_SEL_R)
        return;
    int32_t an_ok = an == b_ || an == c_, db_ok = def_op[ae]->b == b_ || def_op[ae]->b == c_,
        dc_ok = def_op[ae]->c == b_ || def_op[ae]->c == c_;
    if (an_ok && db_ok && dc_ok)
        opt_set_mov(op, an);
}

static void fold_sel_with_isetp(sk_opp op, sk_opp pd, uint32_t sp, CodeOp *const def_op[256])
{
    uint32_t cmp = pd->kind == OP_ISETP_R ? pd->d : pd->c;
    if (pd->kind == OP_ISETP_I && pd->b == ISA_RZ && cmp >= 1u && cmp <= 6u) {
        int32_t pv = opt_eval_icmp(0u, pd->imm, cmp, pd->flags != 0) ^ (op->flags & 1);
        if (pv)
            opt_set_mov(op, op->b);
        else if (op->kind == OP_SEL_R)
            opt_set_mov(op, op->c);
        else
            opt_set_mov_i(op, op->imm);
        return;
    }
    if (pd->kind == OP_ISETP_I)
        opt_sel_fold_isetp_i(op, pd, sp);
    else if ((cmp == ISA_CMP_EQ || cmp == ISA_CMP_NE) && op->kind == OP_SEL_R)
        fold_sel_reg_isetp_eq(op, pd, def_op, cmp);
}

static void opt_peephole_sel(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256],
    CodeOp *const pdef[7])
{
    uint32_t sp = op->kind == OP_SEL_R ? op->d : op->c;
    if (fold_sel_true_chain(op, def_op, use_cnt, sp))
        return;
    if (!(op->kind != OP_SEL_R || op->c >= 255u || use_cnt[op->c] > 1u || !is_same_pred_sel(def_op[op->c], sp))) {
        sk_opp df = def_op[op->c];
        if ((df->flags & 1) != (op->flags & 1))
            op->c = df->b;
        else if (df->kind == OP_SEL_R)
            op->c = df->c;
        else {
            op->kind = OP_SEL_I;
            op->imm = df->imm;
            op->c = sp;
        }
        opt_refresh_scalar_reads(op);
    }
    if (fold_sel_const_arms(op, def_op))
        return;
    sp = op->kind == OP_SEL_R ? op->d : op->c;
    if (sp >= 7u || !pdef[sp])
        return;
    if (pdef[sp]->kind == OP_ISETP_R || pdef[sp]->kind == OP_ISETP_I)
        fold_sel_with_isetp(op, pdef[sp], sp, def_op);
}

static int32_t fold_sel_zero_lop(sk_opp op, sk_copp df)
{
    uint32_t d_ = op->d, imm_ = df->imm;
    uint32_t y0 = ((d_ & 4u) ? op->imm : 0u) | ((d_ & 1u) ? ~op->imm : 0u),
        yv = ((d_ & 0x40u) ? (imm_ & op->imm) : 0u) | ((d_ & 0x10u) ? (imm_ & ~op->imm) : 0u);
    yv |= ((d_ & 4u) ? (~imm_ & op->imm) : 0u) | ((d_ & 1u) ? (~imm_ & ~op->imm) : 0u);
    if (y0 == yv) {
        opt_set_mov_i(op, y0);
        return 1;
    }
    if (!y0 || !yv) {
        opt_set_sel_z(op, !y0 ? yv : y0, df->c, df->flags ^ (!yv));
        return 1;
    }
    return 0;
}

static void fold_sel_zero_shr_imm(sk_opp op, sk_copp df)
{
    uint32_t sh = !op->b ? df->imm : (df->imm >> op->b);
    if (op->b > 0u && op->flags && (df->imm & 0x80000000u))
        sh |= ~0u << (32u - op->b);
    opt_set_sel_z(op, sh, df->c, df->flags);
}

static int32_t fold_sel_zero_misc(sk_opp op, sk_copp df)
{
    uint32_t imm_ = df->imm;
    if (op->kind == OP_SHF_R_I && op->b < 32u) {
        fold_sel_zero_shr_imm(op, df);
        return 1;
    }
    int32_t neg_sub = op->kind == OP_IADD3_I && op->c == ISA_RZ && op->flags == 1;
    if (neg_sub && (!op->imm || op->imm == imm_)) {
        opt_set_sel_z(op, !op->imm ? (0u - imm_) : imm_, df->c, df->flags ^ (op->imm == imm_));
        return 1;
    }
    if (op->kind == OP_I2FP_U32) {
        opt_set_sel_z(op, isa_f32_bits((double)imm_), df->c, df->flags);
        return 1;
    }
    if (op->kind == OP_PRMT_I && op->c == ISA_RZ && (op->imm & 0x8888u) == 0u) {
        opt_set_sel_z(op, eval_prmt_const(imm_, 0u, op->imm), df->c, df->flags);
        return 1;
    }
    return (op->kind == OP_LOP3_I && op->c == ISA_RZ) ? fold_sel_zero_lop(op, df) : 0;
}

static int32_t opt_try_fold_sel_z(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256])
{
    uint32_t r = op->kind == OP_SHF_R_I ? op->c : op->b;
    sk_opp df = r < 255u ? def_op[r] : NULL;
    if (!df || df->kind != OP_SEL_I || df->b != ISA_RZ || df->c >= 7u)
        return 0;
    if (op->kind == OP_IMAD_I && op->c == ISA_RZ) {
        opt_set_sel_z(op, df->imm * op->imm, df->c, df->flags);
        return 1;
    }
    if (use_cnt[r] > 1u)
        return 0;
    int32_t plain_shl = op->kind == OP_SHF_L_I && !op->flags && op->c == ISA_RZ;
    if (plain_shl && op->imm < 32u) {
        opt_set_sel_z(op, df->imm << op->imm, df->c, df->flags);
        return 1;
    }
    return fold_sel_zero_misc(op, df);
}

static void opt_set_const_isetp(sk_opp op, int32_t val)
{
    op->b = ISA_RZ;
    op->imm = val ? 0u : 1u;
    op->c = ISA_CMP_EQ;
    op->flags = 1;
    opt_refresh_scalar_reads(op);
}

static int32_t fold_isetp_kz_const(sk_opp op, uint32_t kb)
{
    if ((op->c == ISA_CMP_EQ || op->c == ISA_CMP_NE) && (op->imm & kb)) {
        opt_set_const_isetp(op, op->c == ISA_CMP_NE);
        return 1;
    }
    if (!op->flags || op->c < 1u || op->c > 6u)
        return 0;
    if (~kb == 0u) {
        opt_set_const_isetp(op, opt_eval_icmp(0u, op->imm, op->c, 1));
        return 1;
    }
    int32_t z_triv = !op->imm && (op->c == ISA_CMP_LT || op->c == ISA_CMP_GE),
        m_triv = op->imm == ~0u && (op->c == ISA_CMP_LE || op->c == ISA_CMP_GT);
    if (~kb < op->imm || z_triv || m_triv) {
        int32_t cv = ~kb < op->imm ? opt_eval_icmp(0u, 1u, op->c, 1) : (op->c == ISA_CMP_GE || op->c == ISA_CMP_LE);
        opt_set_const_isetp(op, cv);
        return 1;
    }
    return 0;
}

static int32_t fold_isetp_and_src(sk_opp op, sk_copp df, sk_cu32 kz[256], int32_t eq)
{
    uint32_t b_ = df->b, kbx = reg_kz(kz, b_), lc = ~(df->imm | kbx);
    if ((lc & (lc + 1u)) != 0u)
        return 0;
    if (eq && !op->imm && lc < ~0u) {
        op->b = b_;
        op->imm = lc + 1u;
        op->c = op->c == ISA_CMP_EQ ? ISA_CMP_LT : ISA_CMP_GE;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    if (eq && (~kbx & (~kbx + 1u)) == 0u && op->imm == (~kbx & df->imm)) {
        op->b = b_;
        op->c = op->c == ISA_CMP_EQ ? ISA_CMP_GE : ISA_CMP_LT;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    if ((op->c == ISA_CMP_LT || op->c == ISA_CMP_GE) && (op->imm & lc) == 0u) {
        op->b = b_;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    return 0;
}

static void fold_isetp_shift_src(sk_opp op, sk_copp df, sk_cu32 kz[256], int32_t eq)
{
    uint32_t imm_ = op->imm;
    int32_t shl_ok = df->kind == OP_SHF_L_I && !df->flags && df->c == ISA_RZ,
        shl_in = shl_ok && df->imm > 0u && df->imm < 32u;
    if (shl_in && (reg_kz(kz, df->b) >> (32u - df->imm)) == ((1u << df->imm) - 1u)) {
        uint32_t rem = imm_ & ((1u << df->imm) - 1u);
        if (!eq || !rem) {
            op->b = df->b;
            op->imm = imm_ >> df->imm;
            if (rem)
                op->c = (op->c == ISA_CMP_LT || op->c == ISA_CMP_LE) ? ISA_CMP_LE : ISA_CMP_GT;
            opt_refresh_scalar_reads(op);
            return;
        }
    }
    int32_t lt_ge = op->c == ISA_CMP_LT || op->c == ISA_CMP_GE,
        shr_in = lt_ge && df->kind == OP_SHF_R_I && !df->flags && df->b < 32u;
    if (shr_in && ((uint64_t)imm_ << df->b) <= 0xFFFFFFFFull) {
        op->b = df->c;
        op->imm = imm_ << df->b;
        opt_refresh_scalar_reads(op);
    }
}

static int32_t fold_isetp_iadd_src(sk_opp op, sk_copp df, sk_cu32 kz[256], int32_t eq)
{
    uint32_t imm_ = df->imm;
    if (df->kind != OP_IADD3_I || df->c != ISA_RZ)
        return 0;
    if (eq) {
        op->b = df->b;
        op->imm = df->flags ? (imm_ - op->imm) : (op->imm - imm_);
        opt_refresh_scalar_reads(op);
        return 1;
    }
    if ((op->flags && !df->flags && op->imm >= imm_) && SK_U64(~reg_kz(kz, df->b))
        + (uint64_t)imm_ <= 0xFFFFFFFFull) {
        op->b = df->b;
        op->imm -= imm_;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    return 0;
}

static void opt_peephole_isetp_i(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256],
    sk_cu32 kz[256])
{
    int32_t eq = op->c == ISA_CMP_EQ || op->c == ISA_CMP_NE;
    if (fold_isetp_kz_const(op, reg_kz(kz, op->b)))
        return;
    sk_opp df = def_op[op->b];
    if (!df || use_cnt[op->b] > 1u || fold_isetp_iadd_src(op, df, kz, eq))
        return;
    if (eq && df->kind == OP_LOP3_I && df->c == ISA_RZ && df->d == 0x3Cu) {
        op->b = df->b;
        op->imm ^= df->imm;
        opt_refresh_scalar_reads(op);
        return;
    }
    if (!op->flags)
        return;
    if (df->kind == OP_LOP3_I && df->c == ISA_RZ && df->d == 0xC0u && fold_isetp_and_src(op, df, kz, eq))
        return;
    fold_isetp_shift_src(op, df, kz, eq);
}

static int32_t fold_imad_imm_identity(sk_opp op, CodeOp *const def_op[256])
{
    uint32_t imm = 0u;
    if (op->c == op->b && op->b != ISA_RZ) {
        op->imm += 1u;
        op->c = ISA_RZ;
        opt_refresh_scalar_reads(op);
    }
    if (op->b == ISA_RZ || !op->imm) {
        opt_set_mov(op, op->c);
        return 1;
    }
    if (op->imm == 1u) {
        if (op->c == ISA_RZ)
            opt_set_mov(op, op->b);
        else {
            op->kind = OP_IADD3_R;
            op->d = ISA_RZ;
            op->flags = 0;
            opt_refresh_scalar_reads(op);
        }
        return 1;
    }
    if (!opt_try_const_reg(op->b, def_op, &imm))
        return 0;
    if (op->c == ISA_RZ)
        opt_set_mov_i(op, op->imm * imm);
    else {
        op->kind = OP_IADD3_I;
        op->b = op->c;
        op->imm *= imm;
        op->c = ISA_RZ;
        op->flags = 0;
        opt_refresh_scalar_reads(op);
    }
    return 1;
}


static int32_t fold_iadd_reg_cancel(sk_opp op)
{
    if (op->b == ISA_RZ && op->c == ISA_RZ) {
        opt_set_mov(op, op->d);
        return 1;
    }
    if (op->c == ISA_RZ && op->d == ISA_RZ && (op->flags & 1) == 0) {
        opt_set_mov(op, op->b);
        return 1;
    }
    if (op->b == ISA_RZ && op->d == ISA_RZ && (op->flags & 2) == 0) {
        opt_set_mov(op, op->c);
        return 1;
    }
    if (op->b == op->c && ((op->flags & 3) == 1 || (op->flags & 3) == 2)) {
        opt_set_mov(op, op->d);
        return 1;
    }
    int32_t cancel_b = (op->flags & 1) != 0 && op->b == op->d, cancel_c = (op->flags & 2) != 0 && op->c == op->d;
    if (!cancel_b && !cancel_c)
        return 0;
    uint32_t keep_r = cancel_b ? op->c : op->b;
    if (!(cancel_b ? (op->flags & 2) : (op->flags & 1)))
        opt_set_mov(op, keep_r);
    else {
        op->b = keep_r;
        op->c = ISA_RZ;
        op->d = ISA_RZ;
        op->flags = 1;
        opt_refresh_scalar_reads(op);
    }
    return 1;
}

static int32_t fold_iadd_reg_const(sk_opp op, CodeOp *const def_op[256])
{
    uint32_t imm = 0u;
    if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm)) {
        op->kind = OP_IADD3_I;
        op->b = op->c;
        op->imm = (op->flags & 1) ? (0u - imm) : imm;
        op->c = op->d;
        op->flags = (op->flags & 2) ? 1 : 0;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm)) {
        op->kind = OP_IADD3_I;
        op->imm = (op->flags & 2) ? (0u - imm) : imm;
        op->c = op->d;
        op->flags &= 1;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    if (op->d < 255u && (op->flags & 3) != 3 && opt_try_const_reg(op->d, def_op, &imm)) {
        if ((op->flags & 2)) {
            uint32_t tb = op->b;
            op->b = op->c;
            op->c = tb;
            op->flags = 1;
        }
        op->kind = OP_IADD3_I;
        op->imm = imm;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    return 0;
}

static int32_t fold_imad_reg_const(sk_opp op, CodeOp *const def_op[256])
{
    uint32_t imm = 0u;
    if (opt_try_const_reg(op->c, def_op, &imm)) {
        op->kind = OP_IMAD_I;
        op->imm = imm;
        op->c = op->d;
        opt_refresh_scalar_reads(op);
        return 0;
    }
    if (opt_try_const_reg(op->b, def_op, &imm)) {
        op->kind = OP_IMAD_I;
        op->b = op->c;
        op->imm = imm;
        op->c = op->d;
        opt_refresh_scalar_reads(op);
        return 0;
    }
    if (op->b == ISA_RZ || op->c == ISA_RZ) {
        opt_set_mov(op, op->d);
        return 1;
    }
    return 0;
}

static int32_t fold_iadd_imm_identity(sk_opp op)
{
    if (((op->flags & 1) != 0 && op->b == op->c) || (op->b == ISA_RZ && op->c == ISA_RZ)) {
        opt_set_mov_i(op, op->imm);
        return 1;
    }
    if (!op->imm && op->c == ISA_RZ && !op->flags) {
        opt_set_mov(op, op->b);
        return 1;
    }
    if (op->b == ISA_RZ && op->c != ISA_RZ) {
        op->b = op->c;
        op->c = ISA_RZ;
        op->flags = 0;
        opt_refresh_scalar_reads(op);
    }
    return 0;
}

static int32_t opt_peephole_int_id(sk_opp op, CodeOp *const def_op[256])
{
    if (op->kind == OP_IMAD_R && fold_imad_reg_const(op, def_op))
        return 1;
    if (op->kind == OP_IMAD_I && fold_imad_imm_identity(op, def_op))
        return 1;
    if (op->kind == OP_IADD3_I)
        return fold_iadd_imm_identity(op);
    if (op->kind == OP_IADD3_R)
        return fold_iadd_reg_cancel(op) || fold_iadd_reg_const(op, def_op);
    return 0;
}

