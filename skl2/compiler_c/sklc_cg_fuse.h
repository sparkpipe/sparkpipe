#pragma once

typedef struct PeepAluCtx {
    CodeOp *const *def_op;
    const uint32_t *use_cnt;
    const uint32_t *kz;
    CodeOp *const *pdef;
    const uint8_t *can_cse;
    int32_t mode;
} PeepAluCtx;

static void peep_mma_zero_acc(CodeOp *op, const PeepAluCtx *c)
{
    for (uint32_t k = 0u; k < 4u; ++k) {
        CodeOp *dk = c->def_op[op->d + k];
        if (reg_kz(c->kz, op->d + k) != ~0u && (!dk || dk->kind != OP_MOV_I || dk->imm))
            return;
    }
    op->d = ISA_RZ;
    rset_clear(&op->reads);
    for (uint32_t k = 0u; k < 4u; ++k)
        OP_ADD_RD(op, op->b + k);
    for (uint32_t k = 0u; k < 2u; ++k)
        OP_ADD_RD(op, op->c + k);
    if (op->kind != OP_HMMA) {
        OP_ADD_RD(op, op->e);
        OP_ADD_RD(op, op->f);
    }
}

static void peep_smem_const_off(CodeOp *op, const PeepAluCtx *c)
{
    uint32_t *rp = op->kind == OP_LDS_W ? &op->b : &op->a, ar = 0u, ai = 0u;
    int32_t ch = 0;
    for (int32_t stp = 0; stp < 4 && *rp < 255u; ++stp) {
        if (!opt_as_uadd_i(c->def_op[*rp], c->kz, &ar, &ai) || ai > 0x40000u)
            break;
        if (op->offset < 0 || op->offset + (int32_t)ai > 0x7FFFFF)
            break;
        *rp = ar;
        op->offset += (int32_t)ai;
        ch = 1;
    }
    if (*rp < 255u && opt_try_const_reg(*rp, c->def_op, &ai) && ai <= 0x40000u) {
        if (op->offset >= 0 && op->offset + (int32_t)ai <= 0x7FFFFF) {
            *rp = ISA_RZ;
            op->offset += (int32_t)ai;
            ch = 1;
        }
    }
    if (ch)
        opt_refresh_scalar_reads(op);
}

static int32_t peep_fsetp_ops(CodeOp *op, CodeOp *const def_op[256])
{
    uint32_t imm = 0u;
    double fv = 0.0;
    if (op->kind == OP_FSETP_R) {
        if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm) && opt_bits_to_fval(imm, &fv)) {
            op->kind = OP_FSETP_I;
            op->fval = fv;
            op->c = op->d;
            opt_refresh_scalar_reads(op);
        } else if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm) && opt_bits_to_fval(imm, &fv)) {
            op->kind = OP_FSETP_I;
            op->b = op->c;
            op->fval = fv;
            op->c = commute_cmp_code(op->d);
            opt_refresh_scalar_reads(op);
        }
    }
    if (op->kind == OP_FSETP_I && op->b < 255u && opt_is_fneg(def_op[op->b])
        && opt_bits_to_fval(isa_f32_bits(op->fval) ^ 0x80000000u, &fv)) {
        op->b = def_op[op->b]->b;
        op->fval = fv;
        op->c = commute_cmp_code(op->c);
        opt_refresh_scalar_reads(op);
        return 1;
    }
    return 0;
}

static int32_t peep_setp_ops(CodeOp *op, const PeepAluCtx *c)
{
    uint32_t imm = 0u;
    if (op->kind == OP_ISETP_R) {
        if (op->b == op->c) {
            op->kind = OP_ISETP_I;
            opt_set_const_isetp(op, (op->d & 2u) != 0u);
            return 1;
        }
        if (opt_try_const_reg(op->c, c->def_op, &imm)) {
            op->kind = OP_ISETP_I;
            op->imm = imm;
            op->c = op->d;
            opt_refresh_scalar_reads(op);
        } else if (opt_try_const_reg(op->b, c->def_op, &imm)) {
            op->kind = OP_ISETP_I;
            op->b = op->c;
            op->imm = imm;
            op->c = commute_cmp_code(op->d);
            opt_refresh_scalar_reads(op);
        }
    }
    if (op->kind == OP_ISETP_I && op->b < 255u) {
        opt_peephole_isetp_i(op, c->def_op, c->use_cnt, c->kz);
        return 1;
    }
    return peep_fsetp_ops(op, c->def_op);
}

static uint32_t remap_prmt_shift_byte(uint32_t s, uint32_t sb, int32_t is_l)
{
    if (s >= 4u)
        return 4u;
    if (is_l)
        return s >= sb ? s - sb : 4u;
    return s + sb < 4u ? s + sb : 4u;
}

static void fold_prmt_byte_shift(CodeOp *op, const CodeOp *df)
{
    uint32_t imm_ = df->imm, b_ = df->b;
    int32_t plain_l = df->kind == OP_SHF_L_I && !df->flags && df->c == ISA_RZ,
        is_l = plain_l && (imm_ == 8u || imm_ == 16u || imm_ == 24u),
        plain_r = df->kind == OP_SHF_R_I && !df->flags,
        is_r = plain_r && (b_ == 8u || b_ == 16u || b_ == 24u);
    if (!is_l && !is_r)
        return;
    uint32_t sb = (is_l ? imm_ : b_) >> 3u, nsel = 0u;
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t s = (op->imm >> (j * 4u)) & 7u;
        nsel |= remap_prmt_shift_byte(s, sb, is_l) << (j * 4u);
    }
    op->b = is_l ? b_ : df->c;
    op->imm = nsel;
    opt_refresh_scalar_reads(op);
}

static void peep_prmt_op(CodeOp *op, CodeOp *const def_op[256])
{
    uint32_t ib = 0u, ic = 0u;
    if ((op->imm & 0xFFFFu) == 0x3210u || (op->imm & 0xFFFFu) == 0x7654u) {
        opt_set_mov(op, (op->imm & 0xFFFFu) == 0x3210u ? op->b : op->c);
        return;
    }
    if (opt_try_const_reg(op->b, def_op, &ib) && opt_try_const_reg(op->c, def_op, &ic)) {
        opt_set_mov_i(op, eval_prmt_const(ib, ic, op->imm));
        return;
    }
    if (op->c == ISA_RZ && (op->imm & 0x8888u) == 0u && op->b < 255u && def_op[op->b] != NULL)
        fold_prmt_byte_shift(op, def_op[op->b]);
}

static void peep_bfpack_op(CodeOp *op, CodeOp *const def_op[256])
{
    if (op->b < 255u && def_op[op->b] && def_op[op->b]->kind == OP_F2FP_BF16_PACK && def_op[op->b]->c == ISA_RZ) {
        if (op->c == ISA_RZ) {
            opt_set_mov(op, op->b);
            return;
        }
        op->b = def_op[op->b]->b;
        opt_refresh_scalar_reads(op);
    }
    if (op->c < 255u && def_op[op->c] && def_op[op->c]->kind == OP_F2FP_BF16_PACK && def_op[op->c]->c == ISA_RZ) {
        op->c = def_op[op->c]->b;
        opt_refresh_scalar_reads(op);
    }
    if (op->b == ISA_RZ && op->c == ISA_RZ)
        SMOV_RZ(op);
}

static void fold_fp_mul_neg_const(CodeOp *op, CodeOp *const def_op[256], OpKind imm_k)
{
    uint32_t imm = 0u;
    double fv = 0.0;
    if (op->b < 255u && op->c < 255u && opt_is_fneg(def_op[op->b]) && opt_is_fneg(def_op[op->c])) {
        op->b = def_op[op->b]->b;
        op->c = def_op[op->c]->b;
        opt_refresh_scalar_reads(op);
    }
    uint32_t keep_c = imm_k == OP_FFMA_I ? op->d : ISA_RZ;
    if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm) && opt_bits_to_fval(imm, &fv)) {
        op->kind = imm_k;
        op->c = keep_c;
        op->fval = fv;
        opt_refresh_scalar_reads(op);
    } else if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm) && opt_bits_to_fval(imm, &fv)) {
        op->kind = imm_k;
        op->b = op->c;
        op->c = keep_c;
        op->fval = fv;
        opt_refresh_scalar_reads(op);
    }
}

static uint32_t absorb_fneg_into_fimm(CodeOp *op, CodeOp *const def_op[256])
{
    uint32_t fb = isa_f32_bits(op->fval);
    double fv = 0.0;
    if ((op->b < 255u && opt_is_fneg(def_op[op->b]) && (fb & 0x7FFFFFFFu) <= 0x7F800000u)
        && opt_bits_to_fval(fb ^ 0x80000000u, &fv)) {
        op->b = def_op[op->b]->b;
        op->fval = fv;
        fb ^= 0x80000000u;
        opt_refresh_scalar_reads(op);
    }
    return fb;
}


static void peep_fadd_reg_abs_neg(CodeOp *op, CodeOp *const def_op[256])
{
    if (op->b < 255u && (opt_is_fabsf(def_op[op->b]) || opt_is_fnabsf(def_op[op->b]))) {
        int32_t fn = opt_is_fnabsf(def_op[op->b]);
        op->b = def_op[op->b]->b;
        if (fn && (op->flags & 4) == 0)
            op->flags ^= 1;
        op->flags |= 4;
        opt_refresh_scalar_reads(op);
    } else if ((op->flags & 4) == 0 && op->c < 255u && (opt_is_fabsf(def_op[op->c])
        || opt_is_fnabsf(def_op[op->c]))) {
        int32_t fn = opt_is_fnabsf(def_op[op->c]);
        uint32_t tb = op->b;
        op->b = def_op[op->c]->b;
        op->c = tb;
        op->flags = 4 | (((op->flags & 2) >> 1) ^ fn) | ((op->flags & 1) << 1);
        opt_refresh_scalar_reads(op);
    }
    if (op->b < 255u && opt_is_fneg(def_op[op->b])) {
        op->b = def_op[op->b]->b;
        if ((op->flags & 4) == 0)
            op->flags ^= 1;
        opt_refresh_scalar_reads(op);
    }
    if (op->c < 255u && opt_is_fneg(def_op[op->c])) {
        op->c = def_op[op->c]->b;
        op->flags ^= 2;
        opt_refresh_scalar_reads(op);
    }
}

static void peep_fadd_reg_const(CodeOp *op, CodeOp *const def_op[256])
{
    peep_fadd_reg_abs_neg(op, def_op);
    uint32_t imm = 0u, s_c = (op->flags & 2) ? 0x80000000u : 0u,
        m_b = (op->flags & 4) ? 0x7FFFFFFFu : ~0u, s_b = (op->flags & 1) ? 0x80000000u : 0u;
    double fv = 0.0;
    if ((op->flags & 1) == 0 && op->c < 255u && opt_try_const_reg(op->c, def_op, &imm)
        && opt_bits_to_fval(imm ^ s_c, &fv)) {
        op->kind = OP_FADD_I;
        op->c = ISA_RZ;
        op->flags &= 4;
        op->fval = fv;
        opt_refresh_scalar_reads(op);
    } else if ((op->flags & 2) == 0 && op->b < 255u && opt_try_const_reg(op->b, def_op, &imm)
        && opt_bits_to_fval((imm & m_b) ^ s_b, &fv)) {
        op->kind = OP_FADD_I;
        op->b = op->c;
        op->c = ISA_RZ;
        op->flags = 0;
        op->fval = fv;
        opt_refresh_scalar_reads(op);
    }
}

static void peep_fadd_fmnmx_ops(CodeOp *op, CodeOp *const def_op[256])
{
    if (op->kind == OP_FMNMX_R) {
        if (op->b < 255u && opt_is_fabsf(def_op[op->b])) {
            op->b = def_op[op->b]->b;
            op->flags |= 2;
            opt_refresh_scalar_reads(op);
        }
        if (op->c < 255u && opt_is_fabsf(def_op[op->c])) {
            op->c = def_op[op->c]->b;
            op->flags |= 4;
            opt_refresh_scalar_reads(op);
        }
    }
    if (op->kind == OP_FADD_R)
        peep_fadd_reg_const(op, def_op);
    if (op->kind == OP_FADD_I) {
        if (op->b < 255u && opt_is_fabsf(def_op[op->b])) {
            op->b = def_op[op->b]->b;
            op->flags |= 4;
            opt_refresh_scalar_reads(op);
        }
        if ((op->flags & 4) && op->b < 255u && opt_is_fneg(def_op[op->b])) {
            op->b = def_op[op->b]->b;
            opt_refresh_scalar_reads(op);
        }
    }
}

static void set_and_mask_op(CodeOp *op, uint32_t src_r, uint32_t mask)
{
    op->kind = OP_LOP3_I;
    op->b = src_r;
    op->imm = mask;
    op->c = ISA_RZ;
    op->d = 0xC0u;
    op->flags = 0;
    opt_refresh_scalar_reads(op);
}

static int32_t is_plain_shl_op(const CodeOp *op)
{
    return op != NULL && op->kind == OP_SHF_L_I && !op->flags && op->c == ISA_RZ;
}

static void peep_shl_reassoc_cse(CodeOp *op, const CodeOp *df, uint32_t sh, const PeepAluCtx *c)
{
    uint32_t ar = 0u, ai = 0u;
    if (c->mode < 1 || !sh || !opt_as_uadd_i(df, c->kz, &ar, &ai))
        return;
    uint32_t tb = ar, tsh = sh;
    CodeOp *da = ar < 255u ? c->def_op[ar] : NULL;
    if (is_plain_shl_op(da) && da->imm + sh < 32u) {
        tb = da->b;
        tsh += da->imm;
    }
    for (uint32_t k = 0u; k < 255u; ++k) {
        CodeOp *dk = c->def_op[k];
        if (!c->can_cse[k] || !is_plain_shl_op(dk))
            continue;
        if (dk->b == tb && dk->imm == tsh) {
            op->kind = OP_IADD3_I;
            op->b = k;
            op->imm = ai << sh;
            op->c = ISA_RZ;
            op->flags = 0;
            opt_refresh_scalar_reads(op);
            return;
        }
    }
}

static int32_t fold_shl_and_shr(CodeOp *op, const CodeOp *df, uint32_t sh, uint32_t keep, const PeepAluCtx *c)
{
    if (df->kind == OP_LOP3_I && df->c == ISA_RZ && df->d == 0xC0u) {
        if ((df->imm & keep) == keep) {
            op->b = df->b;
            opt_refresh_scalar_reads(op);
            return 1;
        }
        CodeOp *db = df->b < 255u ? c->def_op[df->b] : NULL;
        if (db && db->kind == OP_SHF_R_I && !db->flags && db->b == sh) {
            set_and_mask_op(op, db->c, df->imm << sh);
            return 1;
        }
    }
    if (df->kind == OP_SHF_R_I && !df->flags && df->b == sh) {
        set_and_mask_op(op, df->c, ~0u << sh);
        return 1;
    }
    return 0;
}

static void peep_shl_imm_op(CodeOp *op, const PeepAluCtx *c)
{
    CodeOp *df = c->def_op[op->b];
    uint32_t sh = op->imm, keep = !sh ? ~0u : ((1u << (32u - sh)) - 1u);
    if (df->kind == OP_F2FP_BF16_PACK && sh == 16u) {
        if (df->c == ISA_RZ)
            SMOV_RZ(op);
        else {
            op->kind = OP_F2FP_BF16_PACK;
            op->b = df->c;
            op->c = ISA_RZ;
            op->imm = 0u;
            op->flags = 0;
            opt_refresh_scalar_reads(op);
        }
        return;
    }
    if (is_plain_shl_op(df) && df->imm < 32u) {
        if (df->imm + sh >= 32u)
            SMOV_RZ(op);
        else {
            op->b = df->b;
            op->imm = df->imm + sh;
            opt_refresh_scalar_reads(op);
        }
        return;
    }
    if (!fold_shl_and_shr(op, df, sh, keep, c))
        peep_shl_reassoc_cse(op, df, sh, c);
}

static void fold_shr_and_shl(CodeOp *op, const CodeOp *df, uint32_t keep, CodeOp *const def_op[256])
{
    if (df->kind != OP_LOP3_I || df->c != ISA_RZ || df->d != 0xC0u)
        return;
    if ((df->imm & keep) == keep) {
        op->c = df->b;
        opt_refresh_scalar_reads(op);
        return;
    }
    CodeOp *db = df->b < 255u ? def_op[df->b] : NULL;
    if (is_plain_shl_op(db) && db->imm == op->b)
        set_and_mask_op(op, db->b, df->imm >> op->b);
}

static void peep_shr_imm_op(CodeOp *op, CodeOp *const def_op[256])
{
    CodeOp *df = def_op[op->c];
    uint32_t keep = !op->b ? ~0u : (~0u << op->b);
    if (df->kind == OP_SHF_R_I && df->flags == op->flags && df->b < 32u) {
        if (!op->flags && df->b + op->b >= 32u)
            SMOV_RZ(op);
        else {
            op->c = df->c;
            op->b = (op->flags && df->b + op->b > 31u) ? 31u : (df->b + op->b);
            opt_refresh_scalar_reads(op);
        }
        return;
    }
    if (op->flags)
        return;
    if (is_plain_shl_op(df) && df->imm == op->b) {
        set_and_mask_op(op, df->b, ~0u >> df->imm);
        return;
    }
    fold_shr_and_shl(op, df, keep, def_op);
}

static int32_t try_fold_imad_pow_funnel(CodeOp *op, const PeepAluCtx *c)
{
    int32_t pow_ok = op->imm > 1u && (op->imm & (op->imm - 1u)) == 0u;
    if (!pow_ok || op->c >= 255u || c->use_cnt[op->c] > 1u || c->def_op[op->c] == NULL)
        return 0;
    uint32_t sh = (uint32_t)__builtin_ctz(op->imm);
    CodeOp *dc = c->def_op[op->c];
    if (dc->kind != OP_SHF_R_I || dc->flags || dc->b != 32u - sh)
        return 0;
    uint32_t hi_r = op->b;
    op->kind = OP_SHF_L_I;
    op->b = dc->c;
    op->imm = sh;
    op->c = hi_r;
    op->flags = 1;
    opt_refresh_scalar_reads(op);
    return 1;
}

static void peep_imad_imm_op(CodeOp *op, const PeepAluCtx *c)
{
    CodeOp *df = op->b < 255u ? c->def_op[op->b] : NULL;
    int32_t df_shl = is_plain_shl_op(df) && df->imm < 32u,
        df_mul = df != NULL && df->kind == OP_IMAD_I && df->c == ISA_RZ;
    if (df_shl || df_mul) {
        op->b = df->b;
        op->imm = df_shl ? (op->imm << df->imm) : (op->imm * df->imm);
        opt_refresh_scalar_reads(op);
    }
    if (try_fold_imad_pow_funnel(op, c))
        return;
    uint32_t ar = 0u, ai = 0u;
    if (c->mode < 1 || op->b >= 255u || !opt_as_uadd_i(c->def_op[op->b], c->kz, &ar, &ai))
        return;
    for (uint32_t k = 0u; k < 255u; ++k) {
        CodeOp *dk = c->def_op[k];
        if (!c->can_cse[k] || !dk || dk->kind != OP_IMAD_I)
            continue;
        if (dk->b == ar && dk->imm == op->imm && dk->c == op->c) {
            op->kind = OP_IADD3_I;
            op->b = k;
            op->imm = ai * op->imm;
            op->c = ISA_RZ;
            op->flags = 0;
            opt_refresh_scalar_reads(op);
            return;
        }
    }
}

static int32_t try_fold_funnel_lop(CodeOp *op, const PeepAluCtx *c)
{
    int32_t lut_ok = op->d == ISA_RZ && (op->e == 0xFCu || op->e == 0x3Cu);
    if (!lut_ok || op->b >= 255u || op->c >= 255u)
        return 0;
    if (c->def_op[op->b] == NULL || c->def_op[op->c] == NULL)
        return 0;
    for (int32_t s = 0; s < 2; ++s) {
        uint32_t rl = s ? op->c : op->b, rr = s ? op->b : op->c;
        if (c->use_cnt[rl] > 1u || c->use_cnt[rr] > 1u)
            continue;
        CodeOp *dl = c->def_op[rl], *dr = c->def_op[rr];
        int32_t ok_l = is_plain_shl_op(dl) && dl->imm > 0u && dl->imm < 32u;
        if (ok_l && dr->kind == OP_SHF_R_I && !dr->flags && dr->b == 32u - dl->imm) {
            op->kind = OP_SHF_L_I;
            op->b = dr->c;
            op->imm = dl->imm;
            op->c = dl->b;
            op->flags = 1;
            opt_refresh_scalar_reads(op);
            return 1;
        }
    }
    return 0;
}

static void peep_lop_reg_const(CodeOp *op, CodeOp *const def_op[256])
{
    uint32_t e_ = op->e, imm = 0u;
    if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm)) {
        op->kind = OP_LOP3_I;
        op->imm = imm;
        op->c = op->d;
        op->d = e_;
        opt_refresh_scalar_reads(op);
    } else if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm)) {
        op->kind = OP_LOP3_I;
        op->b = op->c;
        op->imm = imm;
        op->c = op->d;
        op->d = (e_ & 0xC3u) | ((e_ & 0x0Cu) << 2u) | ((e_ & 0x30u) >> 2u);
        opt_refresh_scalar_reads(op);
    } else if (op->d < 255u && opt_try_const_reg(op->d, def_op, &imm)) {
        op->kind = OP_LOP3_I;
        op->imm = imm;
        op->d = (e_ & 0x99u) | ((e_ & 0x22u) << 1u) | ((e_ & 0x44u) >> 1u);
        opt_refresh_scalar_reads(op);
    }
}

static void peep_lop_ops(CodeOp *op, const PeepAluCtx *c)
{
    if (op->kind == OP_LOP3_R)
        peep_lop_reg_const(op, c->def_op);
    if (op->kind == OP_LOP3_R && try_fold_funnel_lop(op, c))
        return;
    if (!(op->kind == OP_LOP3_I && op->c == ISA_RZ && op->b < 255u) || c->def_op[op->b] == NULL)
        return;
    CodeOp *df = c->def_op[op->b];
    if (op->d == 0xC0u && op->imm == 0xFFFF0000u && df->kind == OP_F2FP_BF16_PACK) {
        if (df->b == ISA_RZ)
            SMOV_RZ(op);
        else {
            op->kind = OP_F2FP_BF16_PACK;
            op->b = df->b;
            op->c = ISA_RZ;
            op->imm = 0u;
            op->d = 0u;
            op->flags = 0;
            op->pipe = PIPE_GEN;
            opt_refresh_scalar_reads(op);
        }
        return;
    }
    if (df->kind == OP_LOP3_I && df->c == ISA_RZ)
        opt_fold_single_lop(op, df);
}

static void peep_int_shift_imad_lop(CodeOp *op, const PeepAluCtx *c)
{
    if (is_plain_shl_op(op) && op->imm < 32u && op->b < 255u && c->def_op[op->b] != NULL) {
        peep_shl_imm_op(op, c);
        return;
    }
    if (op->kind == OP_SHF_R_I && op->b < 32u && op->c < 255u && c->def_op[op->c] != NULL) {
        peep_shr_imm_op(op, c->def_op);
        return;
    }
    if (op->kind == OP_IMAD_I) {
        peep_imad_imm_op(op, c);
        return;
    }
    peep_lop_ops(op, c);
}

static void peep_fp_and_int_tail(CodeOp *op, const PeepAluCtx *c)
{
    CodeOp *const * def_op_ = c->def_op;
    if (op->kind == OP_F2FP_BF16_PACK) {
        peep_bfpack_op(op, def_op_);
        return;
    }
    if (op->kind == OP_PRMT_I) {
        peep_prmt_op(op, def_op_);
        return;
    }
    if (op->kind == OP_FFMA_R)
        fold_fp_mul_neg_const(op, def_op_, OP_FFMA_I);
    if (op->kind == OP_FFMA_I) {
        uint32_t fb = absorb_fneg_into_fimm(op, def_op_);
        if (fb == 0x3F800000u || fb == 0xBF800000u) {
            op->kind = OP_FADD_R;
            op->fval = 0.0;
            op->flags = fb == 0xBF800000u ? 1 : 0;
            opt_refresh_scalar_reads(op);
        }
    }
    if (op->kind == OP_FMUL_R && !op->flags)
        fold_fp_mul_neg_const(op, def_op_, OP_FMUL_I);
    if (op->kind == OP_FMUL_I && !op->flags && absorb_fneg_into_fimm(op, def_op_) == 0x3F800000u) {
        opt_set_mov(op, op->b);
        return;
    }
    peep_fadd_fmnmx_ops(op, def_op_);
    peep_int_shift_imad_lop(op, c);
}

static void opt_peep_alu_ctx(CodeOp *op, const PeepAluCtx *c)
{
    if ((op->kind == OP_HMMA || op->kind == OP_QMMA_SF || op->kind == OP_OMMA_SF) && op->d < 252u) {
        peep_mma_zero_acc(op, c);
        return;
    }
    if ((op->kind == OP_LDS_W || op->kind == OP_STS) && (op->kind == OP_LDS_W ? op->b : op->a) < 255u) {
        peep_smem_const_off(op, c);
        return;
    }
    if (op->kind == OP_SEL_R || op->kind == OP_SEL_I) {
        opt_peephole_sel(op, c->def_op, c->use_cnt, c->pdef);
        return;
    }
    if (opt_try_fold_sel_z(op, c->def_op, c->use_cnt) || (c->mode >= 1 && opt_peephole_int_id(op, c->def_op)))
        return;
    if (peep_setp_ops(op, c))
        return;
    peep_fp_and_int_tail(op, c);
}

#define opt_peephole_alu(op, df, uc, kz, pd, cc, md) \
    opt_peep_alu_ctx(op, &(PeepAluCtx){ (df), uc, kz, pd, cc, (md) })

typedef struct OpGprSlot {
    uint32_t *reg;
    uint8_t width, is_wr;
} OpGprSlot;

