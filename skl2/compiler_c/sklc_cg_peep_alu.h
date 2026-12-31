#pragma once

static sk_u32p pred_operand_slot(sk_opp op)
{
    switch (op->kind) {
    case OP_SEL_I:
        return &op->c;
    case OP_SEL_R:
    case OP_LDGSTS128:
    case OP_LDGSTS32:
        return &op->d;
    case OP_VOTE_ANY:
        return &op->b;
    default:
        return NULL;
    }
}

static void opt_rewrite_pred_alias(sk_opp op, const int8_t p_src[8], sk_cu8 p_inv[8],
    sk_cu32 p_ver[8], sk_cu32 p_alias_ver[8])
{
    int32_t guard_ok = op->pred < 7u && op->kind != OP_LDGSTS128 && op->kind != OP_LDGSTS32;
    if (guard_ok && op->preads == SK_U8(1u << op->pred) && p_src[op->pred] >= 0
        && p_ver[(uint32_t)p_src[op->pred]] == p_alias_ver[op->pred]) {
        uint32_t oq = op->pred, np = (uint32_t)p_src[oq];
        op->pred = np;
        op->pred_neg ^= p_inv[oq];
        op->preads = SK_U8(1u << np);
        return;
    }
    if (op->pred != ISA_PT)
        return;
    sk_u32p ps = pred_operand_slot(op);
    if (!ps || *ps >= 7u || p_src[*ps] < 0 || p_ver[(uint32_t)p_src[*ps]] != p_alias_ver[*ps])
        return;
    uint32_t oq = *ps, np = (uint32_t)p_src[oq];
    int32_t no_inv = op->kind == OP_VOTE_ANY || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32;
    if (no_inv && p_inv[oq])
        return;
    *ps = np;
    if (op->kind == OP_SEL_I || op->kind == OP_SEL_R)
        op->flags ^= p_inv[oq];
    op->preads = SK_U8(1u << np);
}

static int32_t opt_is_setp_op(sk_copp op)
{
    OpKind kind_ = op->kind;
    if (op->pred != ISA_PT || op->a >= 7u)
        return 0;
    return kind_ == OP_ISETP_I || kind_ == OP_ISETP_R || kind_ == OP_FSETP_I || kind_ == OP_FSETP_R;
}

static int32_t setp_cmp_pair_ok(uint32_t xc, uint32_t yc, uint32_t max_c, uint32_t inv_m, sk_u8p out_inv)
{
    if (xc < 1u || xc > max_c)
        return 0;
    if (xc != yc && (xc ^ inv_m) != yc)
        return 0;
    *out_inv = SK_U8(xc != yc);
    return 1;
}

static int32_t opt_setp_match(sk_copp x, sk_copp y, sk_u8p out_inv)
{
    uint32_t c_ = y->c, b_ = y->b, b__ = x->b;
    OpKind kind_ = x->kind;
    if (kind_ != y->kind || x->flags != y->flags)
        return 0;
    if (kind_ == OP_ISETP_I)
        return (b__ == b_ && x->imm == y->imm) ? setp_cmp_pair_ok(x->c, c_, 6u, 7u, out_inv) : 0;
    if (kind_ == OP_FSETP_I) {
        int32_t same = b__ == b_ && isa_f32_bits(x->fval) == isa_f32_bits(y->fval);
        return same ? setp_cmp_pair_ok(x->c, c_, 14u, 15u, out_inv) : 0;
    }
    uint32_t cmp = 0u;
    if (b__ == b_ && x->c == c_)
        cmp = x->d;
    else if (b__ == c_ && x->c == b_)
        cmp = commute_cmp_code(x->d);
    uint32_t max_c = kind_ == OP_ISETP_R ? 6u : 14u, inv_m = kind_ == OP_ISETP_R ? 7u : 15u;
    return setp_cmp_pair_ok(cmp, y->d, max_c, inv_m, out_inv);
}

static int32_t opt_clear_nop_mov(sk_opp op)
{
    op->kind = OP_MOV_R;
    op->a = ISA_RZ;
    op->b = ISA_RZ;
    op->flags = 0;
    op->preads = 0u;
    op->pwrites = 0u;
    rset_clear(&op->reads);
    rset_clear(&op->writes);
    return 2;
}

typedef struct PredCseCtx {
    CodeOp *const *pdef;
    sk_cu8p r_bool_p, r_bool_inv;
    sk_cu32p r_bool_nz, r_bool_ver, p_ver;
    sk_cu8p r_bhas;
    sk_copp r_bsetp;
    sk_u32p out_sp;
    sk_u8p out_inv;
} PredCseCtx;

static void clone_saved_bool_setp(sk_opp op, sk_copp saved, uint8_t inv)
{
    uint32_t pd = op->a;
    *op = *saved;
    op->a = pd;
    op->pwrites = SK_U8(1u << pd);
    if (!inv)
        return;
    if (op->kind == OP_ISETP_I)
        op->c ^= 7u;
    else
        op->d ^= 7u;
}

static int32_t try_bool_reg_pred_cse(sk_opp op, const PredCseCtx *c)
{
    int32_t is_ic = op->pred == ISA_PT && !op->forced_wait && op->kind == OP_ISETP_I;
    if (!is_ic || op->c < 1u || op->c > 6u)
        return 0;
    if (op->b >= 255u || c->r_bool_p[op->b] >= 7u)
        return 0;
    int32_t c0 = opt_eval_icmp(0u, op->imm, op->c, op->flags != 0),
        c1 = opt_eval_icmp(c->r_bool_nz[op->b], op->imm, op->c, op->flags != 0);
    if (c0 == c1) {
        opt_set_const_isetp(op, c0);
        return 0;
    }
    uint32_t sp = c->r_bool_p[op->b];
    uint8_t inv = SK_U8(c->r_bool_inv[op->b] ^ (c0 ? 1u : 0u));
    if (c->p_ver[sp] == c->r_bool_ver[op->b]) {
        if (sp == op->a && !inv)
            return opt_clear_nop_mov(op);
        if (sp != op->a) {
            *c->out_sp = sp;
            *c->out_inv = inv;
            return 1;
        }
    }
    if (c->r_bhas[op->b])
        clone_saved_bool_setp(op, &c->r_bsetp[op->b], inv);
    return 0;
}

static int32_t opt_try_pred_cse_ctx(sk_opp op, const PredCseCtx *c)
{
    int32_t rc = try_bool_reg_pred_cse(op, c);
    if (rc || !opt_is_setp_op(op))
        return rc;
    uint8_t inv = 0u;
    if (c->pdef[op->a] && opt_setp_match(op, c->pdef[op->a], &inv) && !inv)
        return opt_clear_nop_mov(op);
    for (uint32_t sp = 0u; sp < 7u; ++sp) {
        if (sp != op->a && c->pdef[sp] && opt_setp_match(op, c->pdef[sp], &inv)) {
            *c->out_sp = sp;
            *c->out_inv = inv;
            return 1;
        }
    }
    return 0;
}

#define opt_try_pred_cse(op, pdef, rbp, rbi, rbn, rbv, pv, rbh, rbs, osp, oinv) \
    opt_try_pred_cse_ctx(op, &(PredCseCtx){ (pdef), rbp, rbi, rbn, rbv, pv, rbh, rbs, osp, (oinv) })

typedef struct EntryDom {
    CodeOp *def[256], *wdef[256];
    uint32_t kz[256];
    int32_t wdisp[256];
    uint8_t wbase[256];
} EntryDom;

typedef struct WideCanonPtrs {
    uint32_t *out_r;
    uint64_t *out_sc;
    int64_t *out_off;
} WideCanonPtrs;

static void canon_wide_scale_step(sk_u32p ar, sk_u64p nsc, CodeOp *const def_op[256], sk_cu32 kz[256])
{
    sk_opp df = *ar < 255u ? def_op[*ar] : NULL;
    if (!df)
        return;
    int32_t shl_ok = df->kind == OP_SHF_L_I && !df->flags && df->c == ISA_RZ;
    int32_t shl_in = shl_ok && df->imm > 0u && df->imm < 32u && (*nsc << df->imm) <= 0xFFFFFFFFull;
    if (shl_in && (reg_kz(kz, df->b) >> (32u - df->imm)) == ((1u << df->imm) - 1u)) {
        *ar = df->b;
        *nsc <<= df->imm;
        return;
    }
    int32_t mul_ok = df->kind == OP_IMAD_I && df->c == ISA_RZ;
    if (mul_ok && SK_U64(~reg_kz(kz, df->b)) * (uint64_t)df->imm <= 0xFFFFFFFFull
        && (uint64_t)df->imm * (*nsc) <= 0xFFFFFFFFull) {
        *ar = df->b;
        *nsc *= df->imm;
    }
}

static void opt_canon_wide_ptrs(uint32_t r, uint32_t sc, CodeOp *const def_op[256], sk_cu32 kz[256],
    const WideCanonPtrs *p)
{
    uint32_t ar = r, ai = 0u, br = 0u, bi = 0u;
    uint64_t nsc = sc;
    *p->out_off = 0ll;
    sk_opp d0 = r < 255u ? def_op[r] : NULL;
    int32_t dbl_add = d0 != NULL && d0->kind == OP_IADD3_I && !d0->flags && d0->c == d0->b;
    if (dbl_add && (nsc << 1u) <= 0xFFFFFFFFull
        && 2ull * SK_U64(~reg_kz(kz, d0->b)) + (uint64_t)d0->imm <= 0xFFFFFFFFull) {
        *p->out_r = d0->b;
        *p->out_sc = nsc << 1u;
        *p->out_off = (int64_t)d0->imm * (int64_t)sc;
        return;
    }
    if (r < 255u && opt_as_uadd_i(d0, kz, &ar, &ai) && SK_U64(~reg_kz(kz, ar)) + (uint64_t)ai <= 0xFFFFFFFFull)
        *p->out_off = (int64_t)ai * (int64_t)sc;
    else
        ar = r;
    canon_wide_scale_step(&ar, &nsc, def_op, kz);
    int32_t inner_add = *p->out_off == 0ll && ar < 255u && opt_as_uadd_i(def_op[ar], kz, &br, &bi);
    if (inner_add && SK_U64(~reg_kz(kz, br)) + (uint64_t)bi <= 0xFFFFFFFFull
        && nsc <= 0x7FFFFFull && (uint64_t)bi * nsc <= 0x7FFFFFull) {
        ar = br;
        *p->out_off = ((int64_t)((uint64_t)bi * nsc));
    }
    *p->out_r = ar;
    *p->out_sc = nsc;
}

#define opt_canon_wide_idx(r, sc, dop, kz, orp, osc, ooff) \
    opt_canon_wide_ptrs(r, sc, dop, kz, &(WideCanonPtrs){ (orp), osc, (ooff) })

typedef struct WideUrDef {
    uint8_t ur;
    uint32_t idx;
    uint64_t sc;
    int64_t off;
} WideUrDef;

typedef struct MatchWideUrCtx {
    CodeOp *const *def_op;
    sk_cu32p kz;
    sk_cu8p ur_of;
    const WideUrDef *wur;
    sk_cu8p wide_base;
    sk_ci32p wide_disp;
    int32_t is_w64, allow_self;
    sk_i32p new_weq, new_wb, new_wd;
} MatchWideUrCtx;

static uint32_t resolve_wide_base_reg(uint32_t k, sk_cu8p wide_base)
{
    return wide_base[k] < 254u ? wide_base[k] : k;
}

static int64_t resolve_wide_disp_val(uint32_t k, sk_cu8p wide_base, sk_ci32p wide_disp)
{
    return wide_base[k] < 254u ? (int64_t)wide_disp[k] : 0ll;
}

static int32_t store_wide_disp_hit(uint32_t op_a, int32_t allow_self, uint32_t tb, int64_t td, sk_i32p out_pair[2])
{
    if ((!allow_self && tb == op_a) || td < -0x400000ll || td > 0x400000ll)
        return 0;
    *out_pair[0] = (int32_t)tb;
    *out_pair[1] = (int32_t)td;
    return 1;
}

static void opt_match_wide_ur_ctx(sk_copp op, const MatchWideUrCtx *c)
{
    uint32_t a_ = op->a;
    uint32_t c_ = op->c;
    if (op->kind != OP_IMAD_WIDE_I || c_ >= 254u || (c_ & 1u) || c_ == a_)
        return;
    uint8_t cu = c->ur_of[c_];
    if (cu >= 62u || (cu & 1u) || c->ur_of[c_ + 1u] != cu + 1u)
        return;
    uint32_t ar = 0u;
    uint64_t asc = 0u;
    int64_t aoff = 0ll;
    opt_canon_wide_idx(op->b, op->imm, c->def_op, c->kz, &ar, &asc, &aoff);
    sk_i32p out_pair[2] = { c->new_wb, c->new_wd };
    for (uint32_t m = 0u; m < 127u; ++m) {
        uint32_t k = m << 1u;
        int32_t same_key = c->wur[m].ur == cu && c->wur[m].idx == ar && c->wur[m].sc == asc;
        if ((!c->allow_self && k == a_) || !same_key)
            continue;
        if (aoff == c->wur[m].off && c->is_w64 && k != a_) {
            *c->new_weq = (int32_t)k;
            return;
        }
        uint32_t tb = resolve_wide_base_reg(k, c->wide_base);
        int64_t td = resolve_wide_disp_val(k, c->wide_base, c->wide_disp) + (aoff - c->wur[m].off);
        if (*c->new_wb < 0 && store_wide_disp_hit(a_, c->allow_self, tb, td, out_pair))
            return;
    }
}

#define opt_match_wide_ur(op, dop, kz, uof, wur, wb, wd, iw, as, nweq, nwb, nwd) \
    opt_match_wide_ur_ctx(op, &(MatchWideUrCtx){ (dop), kz, uof, wur, \
        (wb), wd, iw, as, nweq, nwb, (nwd) })

static int32_t opt_wide_cse_eq(sk_copp x, sk_copp y)
{
    if (x->kind != y->kind || x->flags != y->flags || x->imm != y->imm)
        return 0;
    if (x->b == y->b && x->c == y->c && x->d == y->d)
        return 1;
    if (x->kind == OP_IMAD_WIDE_R)
        return x->d == y->d && x->b == y->c && x->c == y->b;
    return x->kind == OP_IADD64 && !x->flags && x->b == y->c && x->c == y->b;
}

typedef struct MatchWideDispCtx {
    CodeOp *const *def_op;
    sk_cu32p kz;
    CodeOp *const *wide_def;
    sk_cu8p wide_base;
    sk_ci32p wide_disp;
    int32_t mode, allow_self;
    sk_i32p out_wb, out_wd;
} MatchWideDispCtx;
typedef const MatchWideDispCtx *sk_cmatchwidedis_p;

static int32_t wide_reg_step_match(sk_copp op, sk_copp wk, int32_t is_r, uint32_t stp, sk_u32p wacc)
{
    if (!wk || wk->kind != op->kind || wk->flags != op->flags)
        return 0;
    uint32_t b_ = wk->b;
    if (is_r) {
        int32_t same = (b_ == op->b && wk->c == op->c) || (b_ == op->c && wk->c == op->b);
        *wacc = wk->d;
        return same;
    }
    if (b_ != stp && wk->c != stp)
        return 0;
    *wacc = b_ == stp ? wk->c : b_;
    return 1;
}

static int32_t match_wide_reg_peer(sk_copp op, int32_t is_r, uint32_t acc, uint32_t stp,
    sk_cmatchwidedis_p c)
{
    sk_cu8p wide_base_ = c->wide_base;
    uint32_t cb = resolve_wide_base_reg(acc, wide_base_);
    int64_t cd = resolve_wide_disp_val(acc, wide_base_, c->wide_disp);
    sk_i32p out_pair[2] = { c->out_wb, c->out_wd };
    for (uint32_t k = 0u; k < 254u; k += 2u) {
        uint32_t wacc = 255u;
        if ((!c->allow_self && k == op->a) || !wide_reg_step_match(op, c->wide_def[k], is_r, stp, &wacc))
            continue;
        if (wacc >= 254u || (wacc & 1u) || resolve_wide_base_reg(wacc, wide_base_) != cb)
            continue;
        uint32_t tb = resolve_wide_base_reg(k, wide_base_);
        int64_t td = resolve_wide_disp_val(k, wide_base_, c->wide_disp) + cd
            - resolve_wide_disp_val(wacc, wide_base_, c->wide_disp);
        if (store_wide_disp_hit(op->a, c->allow_self, tb, td, out_pair))
            return 1;
    }
    return 0;
}

static void match_wide_reg_disp(sk_copp op, sk_cmatchwidedis_p c)
{
    int32_t is_r = op->kind == OP_IMAD_WIDE_R, lim = is_r ? 1 : 2;
    for (int32_t s = 0; s < lim; ++s) {
        uint32_t acc = is_r ? op->d : (s ? op->b : op->c), stp = s ? op->c : op->b;
        int32_t bad_acc = acc >= 254u || (acc & 1u) || acc == op->a,
            bad_stp = !is_r && (stp >= 254u || (stp & 1u) || stp == op->a);
        if (bad_acc || bad_stp)
            continue;
        if (match_wide_reg_peer(op, is_r, acc, stp, c))
            return;
    }
}

static int32_t wide_imm_peer_ok(sk_copp wk, uint32_t cb, sk_cu8p wide_base)
{
    if (!wk || wk->kind != OP_IMAD_WIDE_I || wk->c >= 254u || (wk->c & 1u))
        return 0;
    return resolve_wide_base_reg(wk->c, wide_base) == cb;
}

static void match_wide_imm_peer(sk_copp op, uint32_t cb, int64_t cd, sk_cmatchwidedis_p c)
{
    sk_cu8p wide_base_ = c->wide_base;
    uint32_t ar = 0u;
    uint64_t asc = 0u;
    int64_t aoff = 0ll;
    opt_canon_wide_idx(op->b, op->imm, c->def_op, c->kz, &ar, &asc, &aoff);
    sk_i32p out_pair[2] = { c->out_wb, c->out_wd };
    for (uint32_t k = 0u; k < 254u; k += 2u) {
        sk_opp wk = c->wide_def[k];
        if ((!c->allow_self && k == op->a) || !wide_imm_peer_ok(wk, cb, wide_base_))
            continue;
        uint32_t kr = 0u;
        uint64_t ksc = 0u;
        int64_t koff = 0ll;
        opt_canon_wide_idx(wk->b, wk->imm, c->def_op, c->kz, &kr, &ksc, &koff);
        if (kr != ar || ksc != asc)
            continue;
        int64_t kd0 = resolve_wide_disp_val(wk->c, wide_base_, c->wide_disp);
        if (store_wide_disp_hit(op->a, c->allow_self, resolve_wide_base_reg(k, wide_base_),
            resolve_wide_disp_val(k, wide_base_, c->wide_disp)
            + (cd - kd0) + (aoff - koff), out_pair))
            return;
    }
}

static void opt_match_wide_disp_ctx(sk_copp op, sk_cmatchwidedis_p c)
{
    uint32_t a_ = op->a;
    int32_t is_reg_w = op->kind == OP_IMAD_WIDE_R || (op->kind == OP_IADD64 && !op->flags);
    if (is_reg_w && c->mode >= 1) {
        match_wide_reg_disp(op, c);
        return;
    }
    int32_t imm_ok = op->kind == OP_IMAD_WIDE_I && op->c < 254u && (op->c & 1u) == 0u;
    if (!imm_ok || (op->c == a_ && !c->allow_self))
        return;
    uint32_t cb = op->c == a_ ? a_ : resolve_wide_base_reg(op->c, c->wide_base);
    int64_t cd = op->c == a_ ? 0ll : resolve_wide_disp_val(op->c, c->wide_base, c->wide_disp);
    uint32_t cidx = 0u;
    if (opt_try_const_reg(op->b, c->def_op, &cidx) && (uint64_t)cidx * (uint64_t)op->imm <= 0x7FFFFFull) {
        int64_t wd = cd + ((int64_t)((uint64_t)cidx * (uint64_t)op->imm));
        if ((c->allow_self || cb != a_) && wd >= -0x400000ll && wd <= 0x7FFFFFll) {
            *c->out_wb = (int32_t)cb;
            *c->out_wd = (int32_t)wd;
        }
        return;
    }
    if (c->mode >= 1 && op->c != a_)
        match_wide_imm_peer(op, cb, cd, c);
}

#define opt_match_wide_disp(op, dop, kz, wdef, wb, wd, mode, as, owb, owd) \
    opt_match_wide_disp_ctx(op, &(MatchWideDispCtx){ (dop), kz, wdef, wb, wd, mode, as, owb, (owd) })

static int32_t inplace_wide_read_ok(sk_copp u, uint32_t a, int32_t td)
{
    OpKind kind_ = u->kind;
    if (!is_global_disp_mem_op(kind_))
        return 0;
    uint32_t ar = kind_ == OP_STG ? u->a : u->b, sw = stg_slot_width(u->d);
    int64_t noff = (int64_t)u->offset + (int64_t)td, lim = op_disp_lim(kind_);
    if (ar != a || noff < -lim || noff >= lim)
        return 0;
    if (kind_ == OP_STG && a + 1u >= u->b && a < u->b + sw)
        return 0;
    int32_t cas_ov = (a + 1u >= u->c && a <= u->c + 1u) || (a + 1u >= u->d && a <= u->d + 1u);
    if (kind_ == OP_ATOMG_CAS_U64 && cas_ov)
        return 0;
    if ((kind_ == OP_LDGSTS128 || kind_ == OP_LDGSTS32) && (u->a == a || u->a == a + 1u))
        return 0;
    return 1;
}

static int32_t inplace_wide_full_kill(sk_copp u, uint32_t a)
{
    return u->pred == ISA_PT && OP_WR(u, a) && OP_WR(u, a + 1u);
}

static void apply_inplace_wide_offsets(sk_oppp blk, size_t idx, size_t end, uint32_t a, int32_t td)
{
    for (size_t j = idx + 1u; j < end; ++j) {
        if (OP_RD(blk[j], a))
            blk[j]->offset = ((int32_t)((int64_t)blk[j]->offset + (int64_t)td));
    }
    opt_set_mov(blk[idx], a);
}

static int32_t opt_try_fold_inplace_wide(sk_oppp blk, size_t idx, size_t n, sk_crsp lout, int32_t td)
{
    uint32_t a = blk[idx]->a;
    size_t end = n;
    int32_t killed = 0;
    for (size_t j = idx + 1u; j < n; ++j) {
        sk_opp u = blk[j];
        int32_t rd = unit_in_rset(&u->reads, a, 2u), wr = unit_in_rset(&u->writes, a, 2u);
        if (!rd && !wr)
            continue;
        if (rd && !inplace_wide_read_ok(u, a, td))
            return 0;
        if (!wr)
            continue;
        if (!inplace_wide_full_kill(u, a))
            return 0;
        killed = 1;
        end = rd ? (j + 1u) : j;
        break;
    }
    if (!killed && unit_in_rset(lout, a, 2u))
        return 0;
    apply_inplace_wide_offsets(blk, idx, end, a, td);
    return 1;
}

typedef struct SeedEntryDomCtx {
    const EntryDom *ed;
    sk_crsp kin, bwr, lin, lout;
    int32_t mode;
    CodeOp **def_op;
    CodeOp **wide_def;
    sk_u8p wide_base;
    sk_i32p wide_disp;
    sk_u32p def_uc, kz;
    sk_u8p can_cse;
} SeedEntryDomCtx;
typedef const SeedEntryDomCtx *sk_cseedentrydom_p;

static int32_t entry_dom_reads_valid(sk_copp op, sk_cseedentrydom_p c)
{
    for (uint32_t q = 0u; q < 255u; ++q) {
        if (!OP_RD(op, q))
            continue;
        int32_t live_q = rset_has(c->lout, q) || (c->mode >= 2 && rset_has(c->lin, q));
        if (rset_has(c->kin, q) || rset_has(c->bwr, q) || !live_q)
            return 0;
    }
    return 1;
}

static void seed_entry_wide_slot(uint32_t r, sk_cseedentrydom_p c)
{
    sk_crsp lin_ = c->lin;
    if (!rset_has(lin_, r) || !rset_has(lin_, r + 1u))
        return;
    sk_opp w = c->ed->wdef[r];
    int32_t out_ok = (rset_has(c->lout, r) && rset_has(c->lout, r + 1u)) || c->mode >= 2;
    if (w && out_ok && entry_dom_reads_valid(w, c))
        c->wide_def[r] = w;
    uint8_t wb = c->ed->wbase[r];
    if (wb >= 254u || !rset_has(lin_, wb) || !rset_has(lin_, wb + 1u))
        return;
    if (!unit_in_rset(c->kin, wb, 2u) && !unit_in_rset(c->bwr, wb, 2u)) {
        c->wide_base[r] = wb;
        c->wide_disp[r] = c->ed->wdisp[r];
    }
}

static void opt_seed_entry_dom_ctx(sk_cseedentrydom_p c)
{
    if (!c->ed)
        return;
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (rset_has(c->kin, r))
            continue;
        c->kz[r] = c->ed->kz[r];
        sk_opp d = c->ed->def[r];
        if (d && rset_has(c->lin, r) && entry_dom_reads_valid(d, c)) {
            c->def_op[r] = d;
            c->def_uc[r] = 2u;
            c->can_cse[r] = SK_U8(!rset_has(c->bwr, r) && (rset_has(c->lout, r) || c->mode >= 2));
        }
        if (((r & 1u) == 0u && r < 254u && !rset_has(c->kin, r + 1u)) && !unit_in_rset(c->bwr, r, 2u))
            seed_entry_wide_slot(r, c);
    }
}

#define opt_seed_entry_dom(ed, kin, bwr, lin, lout, mode, dop, wdef, wb, wd, uc, kz, cse) \
    opt_seed_entry_dom_ctx(&(SeedEntryDomCtx){ (ed), kin, bwr, lin, lout, \
        (mode), dop, wdef, wb, wd, uc, kz, (cse) })

static void opt_fold_ip_shf(sk_opp op, CodeOp *const ip_shf[256], sk_cu32 ip_mask[256])
{
    if (op->kind == OP_SHF_R_I && !op->flags && op->b < 32u && op->c < 255u) {
        sk_opp sh = ip_shf[op->c];
        if (is_plain_shl_op(sh) && sh->imm == op->b) {
            op->kind = OP_LOP3_I;
            op->imm = ip_mask[op->c] >> op->b;
            op->b = sh->b;
            op->c = ISA_RZ;
            op->d = 0xC0u;
            op->flags = 0;
            opt_refresh_scalar_reads(op);
        }
        return;
    }
    if (is_plain_shl_op(op) && op->imm < 32u && op->b < 255u) {
        sk_opp sh = ip_shf[op->b];
        if (sh && sh->kind == OP_SHF_R_I && !sh->flags && sh->b == op->imm) {
            op->kind = OP_LOP3_I;
            op->imm = ip_mask[op->b] << op->imm;
            op->b = sh->c;
            op->c = ISA_RZ;
            op->d = 0xC0u;
            opt_refresh_scalar_reads(op);
        }
    }
}

static void clear_clobbered_ip_shf(sk_copp op, sk_opp ip_shf[256])
{
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t wm = op->writes.w[wi]; wm; wm &= wm - 1u) {
            uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
            if (w >= 255u)
                continue;
            ip_shf[w] = NULL;
            for (uint32_t k = 0u; k < 255u; ++k) {
                if (ip_shf[k] && OP_RD(ip_shf[k], w))
                    ip_shf[k] = NULL;
            }
        }
    }
}

static void opt_update_ip_shf(sk_copp op, CodeOp *const def_op[256], sk_opp ip_shf[256],
    uint32_t ip_mask[256])
{
    sk_opp pre = NULL;
    uint32_t msk = 0u;
    int32_t is_and_ip = op->pred == ISA_PT && op->kind == OP_LOP3_I && op->c == ISA_RZ && op->d == 0xC0u;
    if (is_and_ip && op->a < 255u && op->b == op->a) {
        if (def_op[op->a]) {
            pre = def_op[op->a];
            msk = op->imm;
        } else if (ip_shf[op->a]) {
            pre = ip_shf[op->a];
            msk = ip_mask[op->a] & op->imm;
        }
    }
    clear_clobbered_ip_shf(op, ip_shf);
    if (pre && !OP_RD(pre, op->a) && (pre->kind == OP_SHF_L_I || pre->kind == OP_SHF_R_I)) {
        ip_shf[op->a] = pre;
        ip_mask[op->a] = msk;
    }
}

