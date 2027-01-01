#pragma once

static OpGprSlot make_gpr_slot(sk_u32p reg, uint8_t width, uint8_t is_wr)
{
    OpGprSlot s = { reg, width, is_wr };
    return s;
}

static uint8_t ldg_slot_width(uint32_t d)
{
    if (d == ISA_LDG_W_128)
        return 4u;
    return d == ISA_LDG_W_64 ? 2u : 1u;
}

static uint8_t stg_slot_width(uint32_t d)
{
    if (d == ISA_STG_W_128)
        return 4u;
    return d == ISA_STG_W_64 ? 2u : 1u;
}

static uint8_t lds_slot_width(uint32_t d)
{
    if ((d & 0xF00u) == 0xC00u)
        return 4u;
    return (d & 0xF00u) == 0xA00u ? 2u : 1u;
}

static uint8_t sts_slot_width(int32_t flags)
{
    if (flags == 2)
        return 4u;
    return flags == 1 ? 2u : 1u;
}

static size_t op_wide_atom_operands(sk_opp op, OpGprSlot o[6])
{
    uint8_t aw = (op->e == ISA_ATOMG_ADD_64_GPU || op->e == ISA_ATOMG_MAX_64_GPU) ? 2u : 1u;
    switch (op->kind) {
    case OP_LD_GEN32:
        o[0] = GSA1(op, 1u);
        o[1] = GSB0(op, 2u);
        return 2u;
    case OP_ATOMG_U32:
        o[0] = GSA1(op, aw);
        o[1] = GSB0(op, 2u);
        o[2] = GSC0(op, aw);
        return 3u;
    case OP_ATOMG_FP:
        o[0] = GSA1(op, 1u);
        o[1] = GSB0(op, 2u);
        o[2] = GSC0(op, 1u);
        return 3u;
    case OP_REDG_FP:
        o[0] = GSA0(op, 2u);
        o[1] = GSB0(op, 1u);
        return 2u;
    case OP_ATOMG_CAS_U64:
        o[0] = GSA1(op, 2u);
        o[1] = GSB0(op, 2u);
        o[2] = GSC0(op, 2u);
        o[3] = make_gpr_slot(&op->d, 2u, 0u);
        return 4u;
    default:
        return 0u;
    }
}

static size_t op_wide_mem_operands(sk_opp op, OpGprSlot o[6])
{
    switch (op->kind) {
    case OP_LDG:
        o[0] = make_gpr_slot(&op->a, ldg_slot_width(op->d), 1u);
        o[1] = GSB0(op, 2u);
        return 2u;
    case OP_LDG256:
        o[0] = GSA1(op, 4u);
        o[1] = make_gpr_slot(&op->b, 4u, 1u);
        o[2] = GSC0(op, 2u);
        return 3u;
    case OP_STG:
        o[0] = GSA0(op, 2u);
        o[1] = make_gpr_slot(&op->b, stg_slot_width(op->d), 0u);
        return 2u;
    case OP_STG256:
        o[0] = GSA0(op, 2u);
        o[1] = GSB0(op, 4u);
        o[2] = GSC0(op, 4u);
        return 3u;
    case OP_LDS_W:
        o[0] = make_gpr_slot(&op->a, lds_slot_width(op->d), 1u);
        o[1] = GSB0(op, 1u);
        return 2u;
    case OP_STS:
        o[0] = GSA0(op, 1u);
        o[1] = make_gpr_slot(&op->b, sts_slot_width(op->flags), 0u);
        return 2u;
    case OP_LDSM_X4: case OP_LDSM_X2:
        o[0] = GSA1(op, op->kind == OP_LDSM_X4 ? 4u : 2u);
        o[1] = GSB0(op, 1u);
        return 2u;
    case OP_LDGSTS128: case OP_LDGSTS32:
        o[0] = GSA0(op, 1u);
        o[1] = GSB0(op, 2u);
        return 2u;
    default:
        return op_wide_atom_operands(op, o);
    }
}

static size_t op_wide_gpr_operands(sk_opp op, OpGprSlot o[6])
{
    switch (op->kind) {
    case OP_LDC:
        o[0] = GSA1(op, op->c > 32u ? 2u : 1u);
        if (op->d >= 255u)
            return 1u;
        o[1] = make_gpr_slot(&op->d, 1u, 0u);
        return 2u;
    case OP_IADD64:
        o[0] = GSA1(op, 2u);
        o[1] = GSB0(op, 2u);
        o[2] = GSC0(op, 2u);
        return 3u;
    case OP_IMAD_WIDE_I:
        o[0] = GSA1(op, 2u);
        o[1] = GSB0(op, 1u);
        o[2] = GSC0(op, 2u);
        return 3u;
    case OP_IMAD_WIDE_R:
        o[0] = GSA1(op, 2u);
        o[1] = GSB0(op, 1u);
        o[2] = GSC0(op, 1u);
        o[3] = make_gpr_slot(&op->d, 2u, 0u);
        return 4u;
    case OP_HMMA: case OP_QMMA_SF: case OP_OMMA_SF:
        o[0] = GSA1(op, 4u);
        o[1] = GSB0(op, 4u);
        o[2] = GSC0(op, 2u);
        o[3] = make_gpr_slot(&op->d, 4u, 0u);
        if (op->kind == OP_HMMA)
            return 4u;
        o[4] = make_gpr_slot(&op->e, 1u, 0u);
        o[5] = make_gpr_slot(&op->f, 1u, 0u);
        return 6u;
    default:
        return op_wide_mem_operands(op, o);
    }
}

static size_t op_gpr_operands(sk_opp op, OpGprSlot o[6])
{
    size_t n = op_wide_gpr_operands(op, o), sn = 0u;
    int32_t slow = 0;
    if (n > 0u)
        return n;
    if (!RS_EMP(op->writes))
        o[n++] = GSA1(op, 1u);
    sk_u32p sl = opt_scalar_slots(op, &sn, &slow);
    for (size_t k = 0u; k < sn && n < 6u; ++k)
        o[n++] = make_gpr_slot(&sl[k], 1u, 0u);
    return n;
}

static void opt_refresh_slots_rw(sk_opp op, const OpGprSlot *sl, size_t n)
{
    if (!n)
        return;
    rset_clear(&op->reads);
    rset_clear(&op->writes);
    rset_clear(&op->mem_addr_reads);
    for (size_t k = 0u; k < n; ++k) {
        if (*sl[k].reg >= 255u)
            continue;
        sk_rsp dst = sl[k].is_wr ? &op->writes : &op->reads;
        for (uint8_t w = 0u; w < sl[k].width; ++w)
            rset_add(dst, *sl[k].reg + w);
    }
    if (op_mem_space(op) != 0u || op->kind == OP_LDC)
        op->mem_addr_reads = op->reads;
}

static int32_t unit_in_rset(sk_crsp s, uint32_t u, uint8_t tw)
{
    for (uint8_t w = 0u; w < tw; ++w) {
        if (rset_has(s, u + w))
            return 1;
    }
    return 0;
}

static uint32_t opt_wide_mov_src(const OpGprSlot *sl, CodeOp *const def_op[256], sk_cu8 wide_eq[256])
{
    uint32_t r0 = *sl->reg, w = sl->width;
    if (sl->is_wr || (w != 2u && w != 4u) || r0 + w > 255u)
        return 255u;
    if (w == 2u && wide_eq[r0] < 254u && (wide_eq[r0] & 1u) == 0u)
        return wide_eq[r0];
    if (!def_op[r0] || def_op[r0]->kind != OP_MOV_R)
        return 255u;
    uint32_t s0 = def_op[r0]->b;
    if (s0 + w > 255u || (s0 & (w - 1u)) != 0u)
        return 255u;
    for (uint32_t u = 1u; u < w; ++u) {
        if (!def_op[r0 + u] || def_op[r0 + u]->kind != OP_MOV_R || def_op[r0 + u]->b != s0 + u)
            return 255u;
    }
    return s0;
}

static void opt_refresh_wide_rw(sk_opp op)
{
    OpGprSlot sl[6];
    opt_refresh_slots_rw(op, sl, op_wide_gpr_operands(op, sl));
}

typedef struct WidePeepCtx {
    sk_crsp wr_after, rd_after;
    CodeOp *const *def_op;
    CodeOp *const *wide_def;
    sk_cu32p use_cnt, tot_reads;
    sk_cu8p mov_imm_eq, wide_base;
    sk_ci32p wide_disp;
    sk_cu8p wide_eq;
    sk_cu32p kz;
    int32_t mode;
} WidePeepCtx;
typedef const WidePeepCtx *sk_cwidepeepct_p;

static int32_t reg_safe_after(sk_copp op, sk_crsp wr_after, uint32_t r)
{
    return r == ISA_RZ || (r < 255u && !rset_has(wr_after, r) && !OP_WR(op, r));
}

static int32_t wide_peep_ldc(sk_opp op, sk_cwidepeepct_p c)
{
    uint32_t ci = 0u, ar = 0u, ai = 0u, am = op->c == 64u ? 7u : 3u;
    sk_opp dd = c->def_op[op->d];
    if (opt_try_const_reg(op->d, c->def_op, &ci) && (ci & am) == 0u && op->b + ci <= 0x7FFCu) {
        op->b += ci;
        op->d = ISA_RZ;
        return 1;
    }
    if (dd && dd->kind == OP_MOV_R && reg_safe_after(op, c->wr_after, dd->b)) {
        op->d = dd->b;
        return 1;
    }
    uint8_t eq_r = c->mov_imm_eq[op->d];
    if (eq_r < 255u && reg_safe_after(op, c->wr_after, eq_r)) {
        op->d = eq_r;
        return 1;
    }
    if (opt_as_uadd_i(dd, c->kz, &ar, &ai) && (ai & am) == 0u && op->b + ai <= 0x7FFCu
        && reg_safe_after(op, c->wr_after, ar)) {
        op->d = ar;
        op->b += ai;
        return 1;
    }
    return 0;
}

static int32_t try_fuse_wide_mul_arm(sk_opp op, uint32_t rw, uint32_t ro, sk_cwidepeepct_p c)
{
    sk_opp wk = c->wide_def[rw];
    if (!wk || c->tot_reads[rw] != 1u || c->tot_reads[rw + 1u] != 1u)
        return 0;
    if (wk->kind == OP_IMAD_WIDE_I && wk->c == ISA_RZ) {
        op->kind = OP_IMAD_WIDE_I;
        op->b = wk->b;
        op->imm = wk->imm;
        op->c = ro;
        return 1;
    }
    if (wk->kind == OP_IMAD_WIDE_R && wk->d == ISA_RZ) {
        op->kind = OP_IMAD_WIDE_R;
        op->b = wk->b;
        op->c = wk->c;
        op->d = ro;
        return 1;
    }
    return 0;
}

static int32_t wide_peep_iadd_pair(sk_opp op, sk_cwidepeepct_p c)
{
    if (reg_kz(c->kz, op->c + 1u) == ~0u) {
        uint32_t lb = op->b;
        op->kind = OP_IMAD_WIDE_I;
        op->b = op->c;
        op->imm = 1u;
        op->c = lb;
        return 1;
    }
    if (reg_kz(c->kz, op->b + 1u) == ~0u) {
        op->kind = OP_IMAD_WIDE_I;
        op->imm = 1u;
        return 1;
    }
    if (op->b == op->c)
        return 0;
    return try_fuse_wide_mul_arm(op, op->b, op->c, c) || try_fuse_wide_mul_arm(op, op->c, op->b, c);
}

static int32_t wide_peep_scalar_slots(sk_opp op, const OpGprSlot *wsl, size_t wn, sk_cwidepeepct_p c)
{
    int32_t chg = 0, is_iw = op->kind == OP_IMAD_WIDE_I || op->kind == OP_IMAD_WIDE_R;
    for (size_t k = 0u; k < wn; ++k) {
        uint32_t r = *wsl[k].reg;
        if (wsl[k].is_wr || wsl[k].width != 1u || r >= 255u)
            continue;
        sk_opp dr = c->def_op[r];
        int32_t allow_zero = is_iw || (op->kind == OP_ATOMG_U32 && k == 2u);
        if (dr && dr->kind == OP_MOV_I && !dr->imm && allow_zero) {
            *wsl[k].reg = ISA_RZ;
            chg = 1;
        } else if (dr && dr->kind == OP_MOV_R && (is_iw || reg_safe_after(op, c->wr_after, dr->b))) {
            *wsl[k].reg = dr->b;
            chg = 1;
        } else if (c->mov_imm_eq[r] < 255u && (is_iw || reg_safe_after(op, c->wr_after, c->mov_imm_eq[r]))) {
            *wsl[k].reg = c->mov_imm_eq[r];
            chg = 1;
        }
    }
    return chg;
}

static int32_t wide_peep_imad_base(sk_opp op, sk_cwidepeepct_p c)
{
    uint32_t c_imm = 0u;
    if (op->c >= 254u || c->wide_base[op->c] >= 254u || !opt_try_const_reg(op->b, c->def_op, &c_imm) || !c_imm)
        return 0;
    uint32_t wb = c->wide_base[op->c];
    uint64_t prod = (uint64_t)c_imm * (uint64_t)op->imm;
    int64_t nimm = prod <= 0x17FFFFFFFull ? (int64_t)prod + (int64_t)c->wide_disp[op->c] : -1ll;
    int32_t mode_ok = c->mode >= 1 || rset_has(c->rd_after, wb),
        range_ok = nimm >= 0ll && nimm <= 0xFFFFFFFFll && (c_imm == 1u || ((uint64_t)nimm % c_imm) == 0u);
    if (!mode_ok || !range_ok || unit_in_rset(&op->writes, wb, 2u))
        return 0;
    op->c = wb;
    op->imm = SK_U32((uint64_t)nimm / c_imm);
    if (!op->imm)
        op->b = ISA_RZ;
    return 1;
}

static int32_t wide_peep_imad_scale(sk_opp op, sk_cwidepeepct_p c)
{
    if (op->b >= 255u || !c->def_op[op->b])
        return 0;
    sk_opp df = c->def_op[op->b];
    if (c->use_cnt[op->b] > 1u && !(c->mode >= 1 && rset_has(c->rd_after, df->b)))
        return 0;
    int32_t plain_shl = df->kind == OP_SHF_L_I && !df->flags && df->c == ISA_RZ,
        sh_in = plain_shl && df->imm > 0u && df->imm < 32u && ((uint64_t)op->imm << df->imm) <= 0xFFFFFFFFull;
    if (sh_in && (reg_kz(c->kz, df->b) >> (32u - df->imm)) == ((1u << df->imm) - 1u)) {
        op->b = df->b;
        op->imm <<= df->imm;
        return 1;
    }
    if ((df->kind == OP_IMAD_I && df->c == ISA_RZ) && SK_U64(~reg_kz(c->kz,
        df->b)) * (uint64_t)df->imm <= 0xFFFFFFFFull
        && (uint64_t)df->imm * (uint64_t)op->imm <= 0xFFFFFFFFull) {
        op->b = df->b;
        op->imm *= df->imm;
        return 1;
    }
    return 0;
}

static int32_t wide_peep_imad(sk_opp op, OpGprSlot wsl[6], sk_szp wn, sk_cwidepeepct_p c)
{
    int32_t chg = 0;
    uint32_t c_imm = 0u;
    if (op->kind == OP_IMAD_WIDE_R) {
        int32_t hc = opt_try_const_reg(op->c, c->def_op, &c_imm);
        if (hc || opt_try_const_reg(op->b, c->def_op, &c_imm)) {
            if (!hc)
                op->b = op->c;
            op->kind = OP_IMAD_WIDE_I;
            op->imm = c_imm;
            op->c = op->d;
            chg = 1;
            *wn = op_wide_gpr_operands(op, wsl);
        }
    }
    if (op->kind == OP_IMAD_WIDE_I && wide_peep_imad_base(op, c)) {
        chg = 1;
        *wn = op_wide_gpr_operands(op, wsl);
    }
    if (op->kind == OP_IMAD_WIDE_I && wide_peep_imad_scale(op, c))
        chg = 1;
    return chg;
}

static int32_t is_global_disp_mem_op(OpKind k)
{
    if (k == OP_LDG || k == OP_STG || k == OP_ATOMG_CAS_U64)
        return 1;
    return k == OP_LDGSTS128 || k == OP_LDGSTS32;
}

static int32_t wide_peep_mov_disp(sk_opp op, const OpGprSlot *wsl, size_t wn, int32_t need_st, sk_cwidepeepct_p c)
{
    int32_t chg = 0;
    for (size_t k = 0u; k < wn; ++k) {
        uint32_t eq = opt_wide_mov_src(&wsl[k], c->def_op, c->wide_eq), w = wsl[k].width;
        int32_t mma_acc = op->pipe == PIPE_MMA && k == 3u && eq == op->a,
            wr_ok = eq < 255u && (!unit_in_rset(&op->writes, eq, (uint8_t)w) || mma_acc);
        if (wr_ok && (!need_st || !unit_in_rset(c->wr_after, eq, (uint8_t)w))) {
            *wsl[k].reg = eq;
            chg = 1;
        }
    }
    if (!is_global_disp_mem_op(op->kind))
        return chg;
    sk_u32p rp = op->kind == OP_STG ? &op->a : &op->b;
    if (*rp >= 254u || c->wide_base[*rp] >= 254u)
        return chg;
    uint32_t wb = c->wide_base[*rp];
    int64_t noff = (int64_t)op->offset + (int64_t)c->wide_disp[*rp], lim = op_disp_lim(op->kind);
    if (noff >= -lim && noff < lim && !unit_in_rset(c->wr_after, wb, 2u) && !unit_in_rset(&op->writes, wb, 2u)) {
        *rp = wb;
        op->offset = (int32_t)noff;
        chg = 1;
    }
    return chg;
}

static void opt_wide_peep_ctx(sk_opp op, sk_cwidepeepct_p c)
{
    uint32_t pred_ = op->pred;
    OpGprSlot wsl[6];
    size_t wn = op_wide_gpr_operands(op, wsl);
    if (!wn)
        return;
    int32_t chg = 0, need_st = op->var_lat || op->pipe == PIPE_MMA || op_mem_space(op) != 0u;
    if (pred_ == ISA_PT && op->kind == OP_LDC && op->d < 255u && wide_peep_ldc(op, c)) {
        chg = 1;
        wn = op_wide_gpr_operands(op, wsl);
    }
    int32_t is_add64 = op->kind == OP_IADD64 && !op->flags && op->b < 254u && op->c < 254u;
    if (pred_ == ISA_PT && is_add64 && wide_peep_iadd_pair(op, c)) {
        chg = 1;
        wn = op_wide_gpr_operands(op, wsl);
    }
    if (pred_ == ISA_PT && wide_peep_scalar_slots(op, wsl, wn, c))
        chg = 1;
    if (pred_ == ISA_PT && (op->kind == OP_IMAD_WIDE_I || op->kind == OP_IMAD_WIDE_R)
        && wide_peep_imad(op, wsl, &wn, c))
        chg = 1;
    if (wide_peep_mov_disp(op, wsl, wn, need_st, c))
        chg = 1;
    if (chg)
        opt_refresh_wide_rw(op);
}

#define opt_wide_peephole(op, wra, rda, dop, wdef, uc, tr, mie, wb, wd, weq, kz, mode) \
    opt_wide_peep_ctx(op, &(WidePeepCtx){ (wra), rda, dop, wdef, uc, tr, \
        (mie), wb, wd, weq, kz, (mode) })

static uint32_t opt_bound_kz(uint64_t mv, uint32_t nz)
{
    if (!mv)
        return ~0u;
    uint32_t lo = !nz ? ~0u : ((nz & (0u - nz)) - 1u);
    if (mv > 0xFFFFFFFFull)
        return lo;
    uint32_t ldz = (uint32_t)__builtin_clzll(mv) - 32u;
    return lo | (!ldz ? 0u : (~0u << (32u - ldz)));
}

static uint32_t op_kz_sreg(uint32_t sr, uint32_t blk_threads)
{
    if (sr == ISA_SR_LANEID)
        return ~0x1Fu;
    if (sr != ISA_SR_TID_X || !blk_threads || blk_threads > 1024u)
        return 0u;
    uint32_t m = 0u;
    while ((1u << m) < blk_threads)
        m++;
    return !m ? ~0u : (~0u << m);
}

static uint32_t op_kz_shift(sk_copp op, uint32_t kb, uint32_t kc0)
{
    uint32_t imm_ = op->imm, b_ = op->b;
    if (op->kind == OP_SHF_L_I) {
        if (imm_ >= 32u)
            return 0u;
        if (op->flags)
            return !imm_ ? kc0 : ((kc0 << imm_) | (kb >> (32u - imm_)));
        return !imm_ ? kb : ((kb << imm_) | ((1u << imm_) - 1u));
    }
    if (b_ >= 32u)
        return 0u;
    if (!op->flags || (kc0 & 0x80000000u))
        return !b_ ? kc0 : ((kc0 >> b_) | (~0u << (32u - b_)));
    return kc0 >> b_;
}

static uint32_t op_kz_lop(sk_copp op, sk_cu32 kz[256], uint32_t kb, uint32_t kc0)
{
    uint32_t k1 = op->kind == OP_LOP3_I ? ~op->imm : kc0, k2 = op->kind == OP_LOP3_I ? kc0 : reg_kz(kz, op->d),
        lut = op->kind == OP_LOP3_I ? op->d : op->e, p1 = 0u;
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (!((lut >> m) & 1u))
            continue;
        uint32_t mb = (m & 4u) ? ~kb : ~0u, m1 = (m & 2u) ? ~k1 : ~0u, m2 = (m & 1u) ? ~k2 : ~0u;
        p1 |= mb & m1 & m2;
    }
    return ~p1;
}

static uint32_t op_kz_prmt(uint32_t imm, uint32_t kb, uint32_t kc0)
{
    uint32_t m = 0u;
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t s = (imm >> (j * 4u)) & 0xFu;
        if ((s & 8u))
            continue;
        m |= ((s < 4u ? (kb >> (s * 8u)) : (kc0 >> ((s - 4u) * 8u))) & 0xFFu) << (j * 8u);
    }
    return m;
}

static uint32_t op_kz_mem_pack(sk_copp op)
{
    if (op->kind == OP_LDG) {
        if (op->d == ISA_LDG_W_U8)
            return ~0xFFu;
        return op->d == ISA_LDG_W_U16 ? ~0xFFFFu : 0u;
    }
    if (op->kind == OP_LDS_W)
        return (op->d & 0xF00u) == 0u ? ~0xFFu : 0u;
    return (op->b == ISA_RZ ? 0xFFFF0000u : 0u) | (op->c == ISA_RZ ? 0x0000FFFFu : 0u);
}

static uint32_t opt_op_kz(sk_copp op, sk_cu32 kz[256], uint32_t blk_threads)
{
    uint32_t kb = reg_kz(kz, op->b), kc0 = reg_kz(kz, op->c), kd = reg_kz(kz, op->d);
    switch (op->kind) {
    case OP_MOV_I:
        return ~op->imm;
    case OP_MOV_R:
        return kb;
    case OP_S2R:
        return op_kz_sreg(op->b, blk_threads);
    case OP_IADD3_R:
        return !op->flags
            ? opt_bound_kz(SK_U64(~kb) + SK_U64(~kc0) + SK_U64(~kd), (~kb) | (~kc0) | (~kd)) : 0u;
    case OP_IADD3_I:
        return !op->flags
            ? opt_bound_kz(SK_U64(~kb) + (uint64_t)op->imm + SK_U64(~kc0), (~kb) | op->imm | (~kc0)) : 0u;
    case OP_SHF_L_I: case OP_SHF_R_I:
        return op_kz_shift(op, kb, kc0);
    case OP_IMAD_I: {
        uint32_t nb = ~kb;
        uint32_t pl = (nb && op->imm)
            ? SK_U32(SK_U64(nb & (0u - nb)) * SK_U64(op->imm & (0u - op->imm))) : 0u;
        return opt_bound_kz((uint64_t)nb * (uint64_t)op->imm + SK_U64(~kc0), pl | (~kc0));
    }
    case OP_LOP3_I: case OP_LOP3_R:
        return op_kz_lop(op, kz, kb, kc0);
    case OP_SEL_I:
        return kb & ~op->imm;
    case OP_SEL_R:
        return kb & kc0;
    case OP_POPC:
        return ~0x3Fu;
    case OP_LDG: case OP_LDS_W: case OP_F2FP_BF16_PACK:
        return op_kz_mem_pack(op);
    case OP_PRMT_I:
        return op_kz_prmt(op->imm, kb, kc0);
    default:
        return 0u;
    }
}

static int32_t apply_kz_lop_imm(sk_opp op, uint32_t kb)
{
    uint32_t d_ = op->d;
    if (d_ == 0xC0u && (op->imm & ~kb) == 0u) {
        SMOV_RZ(op);
        return 1;
    }
    if (d_ == 0xC0u && (op->imm | kb) == ~0u) {
        opt_set_mov(op, op->b);
        return 1;
    }
    if ((d_ == 0xFCu || d_ == 0x3Cu) && !op->imm) {
        opt_set_mov(op, op->b);
        return 1;
    }
    return 0;
}

static int32_t apply_kz_disjoint_lop(sk_opp op, CodeOp *const def_op[256], sk_cu32 use_cnt[256])
{
    uint32_t rs[2] = { op->b, op->c };
    for (int32_t s = 0; s < 2; ++s) {
        uint32_t rx = rs[s], ro = rs[1 - s];
        sk_opp df = rx < 255u ? def_op[rx] : NULL;
        if (!df || use_cnt[rx] > 1u)
            continue;
        int32_t shl_ok = df->kind == OP_SHF_L_I && !df->flags && df->c == ISA_RZ && df->imm < 32u,
            mul_ok = df->kind == OP_IMAD_I && df->c == ISA_RZ;
        if (shl_ok || mul_ok) {
            op->kind = OP_IMAD_I;
            op->b = df->b;
            op->imm = shl_ok ? (1u << df->imm) : df->imm;
            op->c = ro;
            op->flags = 0;
            op->pipe = PIPE_GEN;
            opt_refresh_scalar_reads(op);
            return 1;
        }
    }
    return 0;
}

static int32_t can_zero_scalar_op(sk_copp op)
{
    if (op->var_lat || op->is_store || op->is_bar)
        return 0;
    if (op->is_branch || op->is_exit || op->kind == OP_MOV_I)
        return 0;
    return !op->pwrites && !op->uwrites && is_single_gpr_wr(op);
}

static void opt_apply_kz(sk_opp op, sk_cu32 kz[256], CodeOp *const def_op[256], sk_cu32 use_cnt[256],
    uint32_t blk_threads)
{
    uint32_t kb = reg_kz(kz, op->b), kc0 = reg_kz(kz, op->c);
    int32_t plain_shl = op->kind == OP_SHF_L_I && !op->flags && op->c == ISA_RZ;
    if (plain_shl && op->imm < 32u && (kb | (!op->imm ? 0u : (~0u << (32u - op->imm)))) == ~0u) {
        SMOV_RZ(op);
        return;
    }
    if (op->kind == OP_SHF_R_I && op->b < 32u && (kc0 | (!op->b ? 0u : ((1u << op->b) - 1u))) == ~0u) {
        SMOV_RZ(op);
        return;
    }
    if (op->kind == OP_LOP3_I && op->c == ISA_RZ && apply_kz_lop_imm(op, kb))
        return;
    int32_t disj_lop = op->kind == OP_LOP3_R && op->d == ISA_RZ && (op->e == 0xFCu || op->e == 0x3Cu);
    if (disj_lop && (kb | kc0) == ~0u && apply_kz_disjoint_lop(op, def_op, use_cnt))
        return;
    if (can_zero_scalar_op(op) && opt_op_kz(op, kz, blk_threads) == ~0u)
        SMOV_RZ(op);
}

