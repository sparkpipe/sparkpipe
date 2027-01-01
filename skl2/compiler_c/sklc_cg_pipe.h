#pragma once

static void push_uniq_lop_reg(uint32_t regs[6], sk_u32p nr, uint32_t r)
{
    if (r == ISA_RZ)
        return;
    for (uint32_t j = 0u; j < *nr; ++j) {
        if (regs[j] == r)
            return;
    }
    regs[(*nr)++] = r;
}

static uint8_t eval_lop_truth_byte(uint32_t lut, sk_cu8 t[3])
{
    uint8_t res = 0u;
    for (int32_t bit = 0; bit < 8; ++bit) {
        uint32_t idx = (((t[0] >> bit) & 1u) << 2u) | (((t[1] >> bit) & 1u) << 1u) | ((t[2] >> bit) & 1u);
        if ((lut >> idx) & 1u)
            res |= SK_U8(1u << bit);
    }
    return res;
}

static uint8_t lookup_lop_slot_truth(uint32_t r, sk_cu32 sl_r[3], sk_ci32 sl_imm[3])
{
    static sk_cu8 kT[3] = { 0xF0u, 0xCCu, 0xAAu };
    if (r == ISA_RZ)
        return 0u;
    for (int32_t m = 0; m < 3; ++m) {
        if (!sl_imm[m] && sl_r[m] == r)
            return kT[m];
    }
    return 0u;
}

static void apply_fused_lop_result(sk_opp op, uint8_t tn, int32_t has_imm, uint32_t imm_v, sk_cu32 sl_r[3])
{
    static sk_cu8 kT[3] = { 0xF0u, 0xCCu, 0xAAu };
    if (!tn || tn == 0xFFu) {
        opt_set_mov_i(op, tn ? 0xFFFFFFFFu : 0u);
        return;
    }
    for (int32_t m = 0; m < 3; ++m) {
        if (tn != kT[m])
            continue;
        if (has_imm && m == 1)
            opt_set_mov_i(op, imm_v);
        else
            opt_set_mov(op, sl_r[m]);
        return;
    }
    if (has_imm) {
        op->kind = OP_LOP3_I;
        op->b = sl_r[0];
        op->imm = imm_v;
        op->c = sl_r[2];
        op->d = tn;
    } else {
        op->kind = OP_LOP3_R;
        op->b = sl_r[0];
        op->c = sl_r[1];
        op->d = sl_r[2];
        op->e = tn;
    }
    opt_refresh_scalar_reads(op);
}

static int32_t is_lop_kind(sk_copp op)
{
    return op != NULL && (op->kind == OP_LOP3_R || op->kind == OP_LOP3_I);
}

static int32_t collect_fused_lop_slots(int32_t s, sk_cu32 ox[3], sk_cu32 ix[3],
    sk_ci32 imm_f[2], uint32_t sl_r[3])
{
    uint32_t regs[6], nr = 0u;
    int32_t has_imm = imm_f[0] || imm_f[1];
    for (int32_t k = 0; k < 3; ++k) {
        if (!(imm_f[0] && k == 1) && k != s)
            push_uniq_lop_reg(regs, &nr, ox[k]);
    }
    for (int32_t k = 0; k < 3; ++k) {
        if (!(imm_f[1] && k == 1))
            push_uniq_lop_reg(regs, &nr, ix[k]);
    }
    if (nr + (uint32_t)has_imm > 3u)
        return 0;
    sk_cu32 dst_map[2][3] = { { 0u, 1u, 2u }, { 0u, 2u, 2u } };
    for (uint32_t j = 0u; j < nr; ++j)
        sl_r[dst_map[has_imm][j]] = regs[j];
    return 1;
}


static uint8_t eval_outer_lop_truth(sk_cu32 ox[3], uint8_t td, uint32_t lut,
    sk_ci32 flags_s[3], sk_cu32 sl_r[3])
{
    int32_t sl_imm[3] = { 0, flags_s[1], 0 };
    uint8_t ot[3];
    for (int32_t k = 0; k < 3; ++k) {
        uint8_t ok_t = (flags_s[0] && k == 1) ? 0xCCu : lookup_lop_slot_truth(ox[k], sl_r, sl_imm);
        ot[k] = (k == flags_s[2]) ? td : ok_t;
    }
    return eval_lop_truth_byte(lut, ot);
}

static int32_t try_fuse_lop_slot(sk_opp op, int32_t s, sk_cu32 ox[3], sk_opp df, uint32_t use_c)
{
    int32_t outer_imm = op->kind == OP_LOP3_I, inner_imm = df->kind == OP_LOP3_I;
    uint32_t third_r = outer_imm ? op->c : op->d;
    if (use_c > 1u && third_r != ISA_RZ)
        return 0;
    if (outer_imm && inner_imm && op->imm != df->imm)
        return 0;
    int32_t has_imm = outer_imm || inner_imm, imm_f[2] = { outer_imm, inner_imm };
    uint32_t ic = inner_imm ? ISA_RZ : df->c, id = inner_imm ? df->c : df->d;
    uint32_t ix[3] = { df->b, ic, id }, sl_r[3] = { ISA_RZ, ISA_RZ, ISA_RZ };
    if (!collect_fused_lop_slots(s, ox, ix, imm_f, sl_r))
        return 0;
    uint32_t lut_ = inner_imm ? df->d : df->e;
    int32_t sl_imm[3] = { 0, has_imm, 0 };
    uint8_t tb[3];
    for (int32_t k = 0; k < 3; ++k)
        tb[k] = (inner_imm && k == 1) ? 0xCCu : lookup_lop_slot_truth(ix[k], sl_r, sl_imm);
    uint8_t td = eval_lop_truth_byte(lut_, tb);
    int32_t flags_s[3] = { outer_imm, has_imm, s };
    apply_fused_lop_result(op, eval_outer_lop_truth(ox, td, outer_imm ? op->d : op->e, flags_s, sl_r), has_imm,
        outer_imm ? op->imm : df->imm, sl_r);
    return 1;
}

static void opt_try_fuse_lop3(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256])
{
    if (!is_lop_kind(op))
        return;
    int32_t outer_imm = op->kind == OP_LOP3_I;
    uint32_t oc = outer_imm ? ISA_RZ : op->c, od = outer_imm ? op->c : op->d, ox[3] = { op->b, oc, od };
    for (int32_t s = 0; s < 3; ++s) {
        if ((outer_imm && s == 1) || ox[s] >= 255u || !is_lop_kind(def_op[ox[s]]))
            continue;
        if (try_fuse_lop_slot(op, s, ox, def_op[ox[s]], use_cnt[ox[s]]))
            return;
    }
}

static uint32_t reg_kz(sk_cu32 kz[256], uint32_t r)
{
    if (r == ISA_RZ)
        return ~0u;
    return r < 255u ? kz[r] : 0u;
}

static int32_t opt_as_uadd_i(sk_copp df, sk_cu32 kz[256], sk_u32p out_r, sk_u32p out_imm)
{
    if (!df || df->c != ISA_RZ)
        return 0;
    if (df->kind == OP_IADD3_I && !df->flags) {
        *out_r = df->b;
        *out_imm = df->imm;
        return 1;
    }
    if ((df->kind == OP_LOP3_I && (df->d == 0xFCu || df->d == 0x3Cu)) && (reg_kz(kz, df->b) & df->imm) == df->imm) {
        *out_r = df->b;
        *out_imm = df->imm;
        return 1;
    }
    return 0;
}

static int32_t try_fuse_iadd_tri(sk_opp op, sk_copp df, uint32_t ro, int32_t sx, int32_t so)
{
    uint32_t tr[3] = { df->b, df->c, ro };
    int32_t ts[3] = { sx * ((df->flags & 1) ? -1 : 1), sx * ((df->flags & 2) ? -1 : 1), so };
    int32_t pi = -1, negs = 0;
    for (int32_t k = 0; k < 3; ++k) {
        if (ts[k] > 0)
            pi = k;
        else
            ++negs;
    }
    if (pi < 0 || negs > 1)
        return 0;
    int32_t i0 = (pi + 1) % 3, i1 = (pi + 2) % 3;
    op->b = tr[i0];
    op->c = tr[i1];
    op->d = tr[pi];
    op->flags = (ts[i0] < 0 ? 1 : 0) | (ts[i1] < 0 ? 2 : 0);
    opt_refresh_scalar_reads(op);
    return 1;
}

static int32_t extract_iadd_imm_def(sk_copp df, uint32_t uc, sk_cu32 kz[256], uint32_t out_bi[2],
    sk_i32p out_sgn)
{
    if (df->kind == OP_IADD3_I && df->c == ISA_RZ) {
        out_bi[0] = df->b;
        out_bi[1] = df->imm;
        *out_sgn = (df->flags & 1) ? -1 : 1;
        return 1;
    }
    if (uc <= 1u && opt_as_uadd_i(df, kz, &out_bi[0], &out_bi[1])) {
        *out_sgn = 1;
        return 1;
    }
    return 0;
}

static int32_t try_fuse_iadd_mul_shl(sk_opp op, sk_copp df, sk_cu32 r_uc[2], sk_ci32 sgn[2])
{
    uint32_t b_ = df->b, ro = r_uc[0], uc = r_uc[1];
    int32_t sx = sgn[0], so = sgn[1];
    if (so > 0 && sx > 0 && df->kind == OP_IMAD_R && df->d == ISA_RZ) {
        op->kind = OP_IMAD_R;
        op->b = b_;
        op->c = df->c;
        op->d = ro;
        op->flags = 0;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    int32_t plain_shl = df->kind == OP_SHF_L_I && !df->flags && df->c == ISA_RZ, shl_ok = plain_shl && uc <= 1u,
        mul_ok = (df->kind == OP_IMAD_I && df->c == ISA_RZ) || (shl_ok && df->imm < 32u);
    if (so > 0 && mul_ok) {
        uint32_t mc = df->kind == OP_SHF_L_I ? (1u << df->imm) : df->imm;
        op->kind = OP_IMAD_I;
        op->b = b_;
        op->imm = sx > 0 ? mc : (0u - mc);
        op->c = ro;
        op->flags = 0;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    if (sx > 0 && so < 0 && shl_ok && df->imm == 1u) {
        op->b = ro;
        op->c = b_;
        op->d = b_;
        op->flags = 1;
        opt_refresh_scalar_reads(op);
        return 1;
    }
    return 0;
}

static int32_t fuse_iadd_reg_arm(sk_opp op, sk_opp df, sk_cu32 r_uc[2], sk_ci32 sgn[2],
    sk_cu32 kz[256])
{
    uint32_t ro = r_uc[0], uc = r_uc[1];
    int32_t sx = sgn[0], so = sgn[1], d_sgn = 1;
    if (try_fuse_iadd_mul_shl(op, df, r_uc, sgn))
        return 1;
    if (df->kind == OP_IADD3_R && df->d == ISA_RZ && try_fuse_iadd_tri(op, df, ro, sx, so))
        return 1;
    uint32_t bi[2];
    if (!extract_iadd_imm_def(df, uc, kz, bi, &d_sgn))
        return 0;
    int32_t sd = sx * d_sgn;
    if (so <= 0 && sd <= 0)
        return 0;
    op->kind = OP_IADD3_I;
    op->b = so > 0 ? bi[0] : ro;
    op->c = so > 0 ? ro : bi[0];
    op->flags = (so <= 0 || sd < 0) ? 1 : 0;
    op->imm = sx > 0 ? bi[1] : (0u - bi[1]);
    opt_refresh_scalar_reads(op);
    return 1;
}


static void fuse_iadd_imm_from_add(sk_opp op, sk_copp df, int32_t sa)
{
    if (df->kind == OP_IADD3_I && df->c != ISA_RZ && sa > 0) {
        op->kind = OP_IADD3_I;
        op->b = df->b;
        op->c = df->c;
        op->imm += df->imm;
        op->flags = df->flags;
        opt_refresh_scalar_reads(op);
        return;
    }
    if (df->kind != OP_IADD3_R || df->d != ISA_RZ)
        return;
    int32_t s0 = sa * (((df->flags) & 1) ? -1 : 1), s1 = sa * (((df->flags) & 2) ? -1 : 1);
    if (s0 <= 0 && s1 <= 0)
        return;
    int32_t rem_s = s0 > 0 ? s1 : s0;
    op->kind = OP_IADD3_I;
    op->b = s0 > 0 ? df->c : df->b;
    op->c = s0 > 0 ? df->b : df->c;
    op->flags = rem_s < 0 ? 1 : 0;
    opt_refresh_scalar_reads(op);
}

static void fuse_iadd_imm_single(sk_opp op, sk_opp df, uint32_t uc, sk_cu32 kz[256])
{
    int32_t sa = (op->kind == OP_IADD3_I && (op->flags & 1)) ? -1 : 1, sb = 1;
    uint32_t bi[2];
    if (extract_iadd_imm_def(df, uc, kz, bi, &sb)) {
        op->kind = OP_IADD3_I;
        op->b = bi[0];
        op->imm += sa > 0 ? bi[1] : (0u - bi[1]);
        op->flags = (sa * sb) < 0 ? 1 : 0;
        opt_refresh_scalar_reads(op);
        return;
    }
    int32_t plain_shl = df->kind == OP_SHF_L_I && !df->flags && df->c == ISA_RZ;
    if (sa > 0 && plain_shl && df->imm == 1u && uc <= 1u) {
        op->kind = OP_IADD3_I;
        op->b = df->b;
        op->c = df->b;
        op->flags = 0;
        opt_refresh_scalar_reads(op);
        return;
    }
    fuse_iadd_imm_from_add(op, df, sa);
}

static int32_t try_fuse_iadd_pair_rhs(sk_opp op, sk_opp df_c, uint32_t uc_c, sk_cu32 kz[256])
{
    uint32_t bi[2];
    int32_t sb = 1;
    if (!df_c || !extract_iadd_imm_def(df_c, uc_c, kz, bi, &sb))
        return 0;
    if (sb <= 0 && (op->flags & 1))
        return 0;
    if (sb < 0) {
        op->c = op->b;
        op->b = bi[0];
        op->flags = 1;
    }
    else
        op->c = bi[0];
    op->imm += bi[1];
    opt_refresh_scalar_reads(op);
    return 1;
}

static void fuse_iadd_imm_pair(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256],
    sk_cu32 kz[256])
{
    if (op->c < 255u && try_fuse_iadd_pair_rhs(op, def_op[op->c], use_cnt[op->c], kz))
        return;
    uint32_t bi[2];
    int32_t sb = 1;
    if (op->b < 255u && def_op[op->b]&& extract_iadd_imm_def(def_op[op->b], use_cnt[op->b], kz, bi, &sb)) {
        int32_t sa = (op->flags & 1) ? -1 : 1;
        op->b = bi[0];
        op->imm += sa > 0 ? bi[1] : (0u - bi[1]);
        op->flags = (sa * sb) < 0 ? 1 : 0;
        opt_refresh_scalar_reads(op);
    }
}

static void fuse_iadd_two_regs(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256],
    sk_cu32 kz[256])
{
    uint32_t rs[2] = { op->b, op->c };
    int32_t s0 = (op->flags & 1) ? -1 : 1, s1 = (op->flags & 2) ? -1 : 1, sgn[2] = { s0, s1 };
    for (int32_t s = 0; s < 2; ++s) {
        uint32_t rx = rs[s];
        if (rx >= 255u || !def_op[rx])
            continue;
        uint32_t r_uc[2] = { rs[1 - s], use_cnt[rx] };
        int32_t pair_s[2] = { sgn[s], sgn[1 - s] };
        if (fuse_iadd_reg_arm(op, def_op[rx], r_uc, pair_s, kz))
            return;
    }
}

static void opt_fuse_int_add(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256],
    sk_cu32 kz[256])
{
    if (op->kind == OP_IADD3_R && op->d == ISA_RZ) {
        fuse_iadd_two_regs(op, def_op, use_cnt, kz);
        return;
    }
    uint32_t d1 = 0u, d2 = 0u;
    int32_t is_single = op->c == ISA_RZ && (op->kind == OP_IADD3_I || opt_as_uadd_i(op, kz, &d1, &d2));
    if (is_single && op->b < 255u && def_op[op->b]) {
        fuse_iadd_imm_single(op, def_op[op->b], use_cnt[op->b], kz);
        return;
    }
    if (op->kind == OP_IADD3_I && op->c != ISA_RZ)
        fuse_iadd_imm_pair(op, def_op, use_cnt, kz);
}

#define opt_try_fuse_int_add opt_fuse_int_add

static int32_t is_pure_cse_exact_kind(sk_copp x, sk_copp y)
{
    OpKind kind_ = x->kind;
    if (kind_ == OP_FADD_I || kind_ == OP_FMUL_I || kind_ == OP_FFMA_I)
        return isa_f32_bits(x->fval) == isa_f32_bits(y->fval);
    switch (kind_) {
    case OP_LDC:
        return x->c == 32u;
    case OP_MOV_U: case OP_IADD3_R: case OP_IADD3_I: case OP_IMAD_I: case OP_IMAD_R:
    case OP_SHF_R_I: case OP_SHF_R_R: case OP_SHF_L_I: case OP_SHF_L_R:
    case OP_LOP3_I: case OP_LOP3_R: case OP_PRMT_I: case OP_I2FP_U32:
    case OP_SEL_I: case OP_SEL_R: case OP_FFMA_R: case OP_FADD_R: case OP_FMUL_R:
    case OP_FMNMX_R: case OP_S2R: case OP_F2FP_BF16_PACK: case OP_F2FP_E4M3_PACK:
    case OP_F2FP_E2M1_PACK: case OP_F2FP_E2M1_UNPACK: case OP_F2FP_E4M3_UNPACK:
    case OP_HADD2_F32_HALF: case OP_HMUL2_BF16_I: case OP_HMUL2_BF16_R:
        return 1;
    default:
        return 0;
    }
}

static int32_t is_iadd3_perm_eq(sk_copp x, sk_copp y)
{
    static sk_cu8 kP[5][3] = { {1, 0, 2}, {2, 1, 0}, {0, 2, 1}, {1, 2, 0}, {2, 0, 1} };
    uint32_t yv[3] = { y->b, y->c, y->d };
    for (int32_t p = 0; p < 5; ++p) {
        if (x->b == yv[kP[p][0]] && x->c == yv[kP[p][1]] && x->d == yv[kP[p][2]])
            return 1;
    }
    return 0;
}

static int32_t same_cse_fields(sk_copp x, sk_copp y)
{
    if (x->flags != y->flags || x->b != y->b)
        return 0;
    return x->c == y->c && x->d == y->d && x->e == y->e;
}

static int32_t opt_pure_cse_eq(sk_copp x, sk_copp y)
{
    uint32_t d_ = y->d;
    int32_t flags_ = x->flags, flags__ = y->flags;
    if (x->kind != y->kind || x->imm != y->imm)
        return 0;
    if (same_cse_fields(x, y))
        return is_pure_cse_exact_kind(x, y);
    if (x->kind == OP_IADD3_R && !flags_ && !flags__)
        return is_iadd3_perm_eq(x, y);
    if (x->b != y->c || x->c != y->b)
        return 0;
    switch (x->kind) {
    case OP_IMAD_R: case OP_FFMA_R:
        return flags_ == flags__ && x->d == d_;
    case OP_FMUL_R: case OP_HMUL2_BF16_R:
        return flags_ == flags__;
    case OP_FADD_R:
        return ((flags_ | flags__) & 4) == 0 && (((flags_ & 1) << 1) | ((flags_ & 2) >> 1)) == (flags__ & 3);
    case OP_FMNMX_R:
        return (flags_ & 1) == (flags__ & 1) && (((flags_ & 2) << 1) | ((flags_ & 4) >> 1)) == (flags__ & 6);
    case OP_SEL_R:
        return x->d == d_ && ((flags_ ^ flags__) & 1) == 1;
    case OP_IADD3_I:
        return !flags_ && !flags__;
    case OP_IADD3_R:
        return (flags_ & ~3) == (flags__ & ~3) && x->d == d_
            && (((flags_ & 1) << 1) | ((flags_ & 2) >> 1)) == (flags__ & 3);
    case OP_LOP3_R:
        return flags_ == flags__ && x->d == d_
            && (((x->e & 0xC3u) | ((x->e & 0x0Cu) << 2u) | ((x->e & 0x30u) >> 2u)) == y->e);
    default:
        return 0;
    }
}

static int32_t opt_try_const_reg(uint32_t r, CodeOp *const def_op[256], sk_u32p out_imm)
{
    if (r == ISA_RZ) {
        *out_imm = 0u;
        return 1;
    }
    if (r < 255u && def_op[r] && def_op[r]->kind == OP_MOV_I) {
        *out_imm = def_op[r]->imm;
        return 1;
    }
    return 0;
}

static int32_t opt_bits_to_fval(uint32_t bits, sk_dblp out_fv)
{
    float f = 0.0f;
    memcpy(&f, &bits, sizeof f);
    if (isa_f32_bits((double)f) != bits)
        return 0;
    *out_fv = (double)f;
    return 1;
}


static uint8_t collect_single_lop_codes(sk_copp op, sk_copp df, uint8_t codes[32], uint8_t uniq[4])
{
    uint8_t nu = 0u;
    for (uint32_t b = 0u; b < 32u; ++b) {
        uint8_t c = 0u;
        for (uint32_t x = 0u, m1 = (df->imm >> b) & 1u, m2 = (op->imm >> b) & 1u; x < 2u; ++x)
            c |= SK_U8(((op->d >> ((((df->d >> ((x << 2u) | (m1 << 1u))) & 1u) << 2u) | (m2 << 1u))) & 1u) << x);
        codes[b] = c;
        if ((nu > 0u && uniq[0] == c) || (nu > 1u && uniq[1] == c))
            continue;
        if (nu >= 2u)
            return 0u;
        uniq[nu++] = c;
    }
    return nu;
}

static void opt_fold_single_lop(sk_opp op, sk_opp df)
{
    uint8_t codes[32], uniq[4] = {0}, nu = collect_single_lop_codes(op, df, codes, uniq);
    if (!nu)
        return;
    if (nu == 1u && uniq[0] != 1u) {
        if (uniq[0] == 2u)
            opt_set_mov(op, df->b);
        else
            opt_set_mov_i(op, uniq[0] == 3u ? 0xFFFFFFFFu : 0u);
        return;
    }
    uint8_t c0 = uniq[0], c1 = nu > 1u ? uniq[1] : uniq[0];
    uint32_t imm_n = 0u, lut_n = 0u;
    for (uint32_t b = 0u; b < 32u; ++b) {
        if (codes[b] == c1)
            imm_n |= 1u << b;
    }
    for (uint32_t idx = 0u; idx < 8u; ++idx) {
        uint8_t pair_c[2] = { c0, c1 }, cx = pair_c[(idx >> 1u) & 1u];
        lut_n |= SK_U32(((cx >> ((idx >> 2u) & 1u)) & 1u) << idx);
    }
    op->b = df->b;
    op->imm = imm_n;
    op->c = ISA_RZ;
    op->d = lut_n;
    opt_refresh_scalar_reads(op);
}


static int32_t opt_is_fabsf(sk_copp df)
{
    if (!df || df->kind != OP_LOP3_I || df->c != ISA_RZ)
        return 0;
    return df->imm == 0x7FFFFFFFu && df->d == 0xC0u;
}

static int32_t opt_is_fnabsf(sk_copp df)
{
    if (!df || df->kind != OP_LOP3_I || df->c != ISA_RZ)
        return 0;
    return df->imm == 0x80000000u && df->d == 0xFCu;
}

static int32_t opt_is_fneg(sk_copp df)
{
    if (!df || df->kind != OP_LOP3_I || df->c != ISA_RZ)
        return 0;
    return df->imm == 0x80000000u && df->d == 0x3Cu;
}

static uint32_t eval_prmt_const(uint32_t b, uint32_t c, uint32_t sel)
{
    uint64_t pair = (uint64_t)b | ((uint64_t)c << 32u);
    uint32_t out = 0u;
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t s = (sel >> (j * 4u)) & 0xFu;
        uint32_t byte = SK_U32((pair >> ((s & 7u) * 8u)) & 0xFFu);
        if ((s & 8u))
            byte = (byte & 0x80u) ? 0xFFu : 0u;
        out |= byte << (j * 8u);
    }
    return out;
}

static int32_t opt_eval_icmp(uint32_t a, uint32_t b, uint32_t cmp, int32_t is_u)
{
    int32_t lt = is_u ? (a < b) : ((int32_t)a < (int32_t)b), gt = is_u ? (a > b) : ((int32_t)a > (int32_t)b);
    if ((cmp & 1u) && lt)
        return 1;
    if ((cmp & 2u) && a == b)
        return 1;
    return (cmp & 4u) != 0u && gt;
}

static void opt_set_sel_z(sk_opp op, uint32_t imm, uint32_t sp, int32_t neg)
{
    if (!imm) {
        SMOV_RZ(op);
        return;
    }
    op->kind = OP_SEL_I;
    op->b = ISA_RZ;
    op->imm = imm;
    op->c = sp;
    op->flags = neg & 1;
    op->pipe = PIPE_GEN;
    op->fixed_lat = 5u;
    op->preads = SK_U8(1u << sp);
    rset_clear(&op->reads);
}

static void fold_sel_reg_eq_isetp(sk_opp op, uint32_t pb, uint32_t kv, uint32_t sp, int32_t eq_b)
{
    if (eq_b && op->b == pb) {
        if (!kv) {
            op->b = ISA_RZ;
            if (op->c == ISA_RZ)
                SMOV_RZ(op);
            else
                opt_refresh_scalar_reads(op);
            return;
        }
        op->kind = OP_SEL_I;
        op->b = op->c;
        op->imm = kv;
        op->c = sp;
        op->flags ^= 1;
        opt_refresh_scalar_reads(op);
    } else if (!eq_b && op->c == pb) {
        if (op->b == ISA_RZ) {
            opt_set_sel_z(op, kv, sp, op->flags);
            return;
        }
        op->kind = OP_SEL_I;
        op->imm = kv;
        op->c = sp;
        opt_refresh_scalar_reads(op);
    }
}

static void opt_sel_fold_isetp_i(sk_opp op, sk_copp pd, uint32_t sp)
{
    uint32_t cmp = pd->c, kv = pd->imm;
    int32_t z1 = kv == 1u && (cmp == ISA_CMP_LT || cmp == ISA_CMP_GE),
        z0 = !kv && (cmp == ISA_CMP_LE || cmp == ISA_CMP_GT), zeq = pd->flags && (z1 || z0);
    if (!(cmp == ISA_CMP_EQ || cmp == ISA_CMP_NE || zeq))
        return;
    if (zeq)
        kv = 0u;
    int32_t is_pos = cmp == ISA_CMP_EQ || cmp == ISA_CMP_LT || cmp == ISA_CMP_LE,
        eq_b = is_pos == ((op->flags & 1) == 0);
    if (op->kind == OP_SEL_I && op->b == pd->b) {
        if (op->imm == kv) {
            if (eq_b)
                opt_set_mov_i(op, kv);
            else
                opt_set_mov(op, pd->b);
        } else if (eq_b && !kv) {
            opt_set_sel_z(op, op->imm, sp, op->flags);
        } else if (eq_b && !op->imm) {
            opt_set_sel_z(op, kv, sp, op->flags ^ 1);
        }
        return;
    }
    if (op->kind == OP_SEL_R)
        fold_sel_reg_eq_isetp(op, pd->b, kv, sp, eq_b);
}

