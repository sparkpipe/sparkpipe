#pragma once

static sk_cexp split_smem_idx(sk_kcp kc, sk_cexp idx_e, uint32_t elem_bytes,
    sk_i64p out_off);

static int32_t is_smem_off_i24(int64_t off)
{
    return off >= -0x800000ll && off <= 0x7FFFFFll;
}

static sk_cexp split_smem_add_sub(sk_kcp kc, sk_cexp idx_e, uint32_t elem_bytes,
    sk_i64p out_off, sk_i32p out_hit)
{
    int32_t is_sub = idx_e->op[0] == '-';
    int64_t lo = 0, ro = 0;
    sk_cexp la = split_smem_idx(kc, idx_e->a, elem_bytes, &lo), ra = split_smem_idx(kc, idx_e->b, elem_bytes, &ro);
    int64_t dr = is_sub ? -ro : ro, tot = (is_smem_off_i24(lo) && is_smem_off_i24(ro)) ? (lo + dr) : 0x1000000ll;
    if (!is_smem_off_i24(tot))
        return NULL;
    if (!ra) {
        *out_off = tot;
        *out_hit = 1;
        return la;
    }
    if (!is_sub && !la) {
        *out_off = tot;
        *out_hit = 1;
        return ra;
    }
    if (la && tot) {
        *out_off = tot;
        *out_hit = 1;
        return mk_bin_e(kc->a, idx_e->op, la, ra);
    }
    return NULL;
}

static sk_cexp split_smem_mul_shl(sk_kcp kc, sk_cexp idx_e, uint32_t elem_bytes,
    sk_i64p out_off, sk_i32p out_hit)
{
    Skl2MetaVal c;
    int32_t hb = try_val_int(kc, idx_e->b, &c);
    int32_t ha = (!hb && idx_e->op[0] == '*') ? try_val_int(kc, idx_e->a, &c) : 0;
    if ((!hb && !ha) || c.is_u64)
        return NULL;
    int64_t mul = c.ival, o = 0;
    if (idx_e->op[0] == '<')
        mul = (c.ival >= 0 && c.ival <= 20) ? (1ll << c.ival) : 0ll;
    if (mul <= 0 || mul > 0x100000ll || (int64_t)elem_bytes * mul > 0x100000ll)
        return NULL;
    sk_cexp b = split_smem_idx(kc, hb ? idx_e->a : idx_e->b, SK_U32((int64_t)elem_bytes * mul), &o);
    if (!o || !is_smem_off_i24(o))
        return NULL;
    *out_off = o;
    *out_hit = 1;
    if (!b)
        return NULL;
    return mk_bin_e(kc->a, idx_e->op, hb ? b : idx_e->a, hb ? idx_e->b : b);
}

static int64_t smem_const_byte_off(sk_cmvp mv, uint32_t elem_bytes)
{
    if (!mv->is_u64 && is_smem_off_i24(mv->ival))
        return mv->ival * (int64_t)elem_bytes;
    return (mv->is_u64 || mv->ival > 0) ? 0x1000000ll : -0x1000000ll;
}

static sk_cexp split_smem_idx(sk_kcp kc, sk_cexp idx_e, uint32_t elem_bytes,
    sk_i64p out_off)
{
    Skl2MetaVal mv;
    if (try_val_int(kc, idx_e, &mv)) {
        *out_off = smem_const_byte_off(&mv, elem_bytes);
        return NULL;
    }
    int32_t hit = 0;
    if (idx_e->kind == EXPR_BIN && (E_OPEQ(idx_e, "+") || E_OPEQ(idx_e, "-"))) {
        sk_cexp r = split_smem_add_sub(kc, idx_e, elem_bytes, out_off, &hit);
        if (hit)
            return r;
    } else if (idx_e->kind == EXPR_BIN && (E_OPEQ(idx_e, "<<") || E_OPEQ(idx_e, "*"))) {
        sk_cexp r = split_smem_mul_shl(kc, idx_e, elem_bytes, out_off, &hit);
        if (hit)
            return r;
    }
    *out_off = 0;
    return idx_e;
}

static uint32_t eval_smem_addr(sk_kcp kc, sk_cexp base_e, uint32_t elem_bytes)
{
    if (!base_e)
        return ISA_RZ;
    sk_vlp idx_v = EV0(kc, base_e);
    if (elem_bytes == 1u || VR0(idx_v) == ISA_RZ)
        return VR0(idx_v);
    uint32_t ra = TMP_U32(kc);
    emit_mul_u32_const(kc, ra, VR0(idx_v), elem_bytes);
    return ra;
}

typedef struct {
    uint32_t ra, ub, pred;
    sk_cvlp val;
    int32_t off, flags;
} StsOpReq;

static sk_opp emit_sts_req(sk_kcp kc, const StsOpReq *r)
{
    sk_opp op = emit_abc(kc, OP_STS, r->ra, VR0(r->val), r->ub);
    op->offset = r->off;
    op->pred = r->pred;
    op->flags = r->flags;
    op->is_store = 1u;
    op_add_r(&op->reads, (r->ra));
    OP_MR1(op, r->ra);
    op_add_rmem(op, r->val);
    OP_UR1(op, r->ub);
    OP_PR1(op, r->pred);
    return op;
}
#define emit_sts_op(kc, ra, val, ub, of, pr, fl) \
    emit_sts_req((kc), &(StsOpReq){ (ra), (ub), (pr), (val), (of), (fl) })

typedef struct {
    uint32_t base_off, elem_bytes, sym_id, pred;
    const Skl2Expr *idx_e, *val_e;
    sk_vlp dst;
    int32_t is_128, is_64;
} SmemIoReq;

static uint8_t smem_width_regs(int32_t is_128, int32_t is_64)
{
    if (is_128)
        return 4u;
    return is_64 ? 2u : 1u;
}

static void emit_smem_store_req(sk_kcp kc, const SmemIoReq *r)
{
    uint32_t elem_bytes_ = r->elem_bytes;
    uint8_t nr = smem_width_regs(r->is_128, r->is_64);
    sk_cstr nm = nr == 4u ? "sts128" : (nr == 2u ? "sts64" : "sts32");
    int64_t c_off = 0;
    sk_cexp base_e = split_smem_idx(kc, r->idx_e, elem_bytes_, &c_off);
    int32_t soff = check_smem_off(kc, (int64_t)r->base_off + c_off, nm);
    sk_vlp val = EV0(kc, r->val_e);
    if (r->is_64 && val->nregs == 1u)
        val = as_u64(kc, val);
    require_nregs(kc, val, nr, nm);
    uint32_t nb = (uint32_t)nr * 4u;
    uint32_t min_s = nb / (elem_bytes_ > 0u ? elem_bytes_ : 1u);
    int32_t fl = r->is_128 ? 2 : (r->is_64 ? 1 : 0);
    uint32_t priv = expr_smem_priv_n(kc, r->idx_e, min_s > 0u ? min_s : 1u);
    emit_sts_op(kc, eval_smem_addr(kc, base_e, elem_bytes_), val, kc->ur_cga, soff, r->pred,
        fl)->f = pack_smem_f_n(kc, r->sym_id, priv, r->idx_e, 0, nb, c_off);
}
#define emit_smem_store(kc, bo, eb, sy, ie, ve, pr, i128, i64) \
    emit_smem_store_req((kc), &(SmemIoReq){ (bo), (eb), (sy), (pr), (ie), (ve), NULL, (i128), (i64) })

static sk_vlp emit_smem_load_req(sk_kcp kc, const SmemIoReq *r)
{
    uint32_t elem_bytes_ = r->elem_bytes;
    sk_vlp dst_ = r->dst;
    uint8_t nr = smem_width_regs(r->is_128, r->is_64);
    sk_cstr nm = nr == 4u ? "lds128" : (nr == 2u ? "lds64" : "lds32");
    require_nregs(kc, dst_, nr, nm);
    uint32_t nb = (uint32_t)nr * 4u;
    uint32_t min_s = nb / (elem_bytes_ > 0u ? elem_bytes_ : 1u),
        priv = expr_smem_priv_n(kc, r->idx_e, min_s > 0u ? min_s : 1u);
    int64_t c_off = 0;
    sk_cexp base_e = split_smem_idx(kc, r->idx_e, elem_bytes_, &c_off);
    int32_t soff = check_smem_off(kc, (int64_t)r->base_off + c_off, nm);
    uint32_t ra = eval_smem_addr(kc, base_e, elem_bytes_);
    sk_opp op = emit_abc(kc, OP_LDS_W, VR0(dst_), ra, kc->ur_cga);
    op->offset = soff;
    op->f = pack_smem_f_n(kc, r->sym_id, priv, r->idx_e, 0, nb, c_off);
    op->d = nr == 4u ? 0x08000C00u : (nr == 2u ? 0x08000A00u : 0x08000800u);
    op_add_r(&op->reads, ra);
    OP_MR1(op, ra);
    OP_UR1(op, kc->ur_cga);
    OP_WV(op, dst_);
    op->var_lat = 1u;
    return dst_;
}
#define emit_smem_load(kc, bo, eb, sy, ie, dst, i128, i64) \
    emit_smem_load_req((kc), &(SmemIoReq){ (bo), (eb), (sy), 0u, (ie), NULL, (dst), (i128), (i64) })

static int64_t op_disp_lim(OpKind k)
{
    if (k == OP_LDGSTS128 || k == OP_LDGSTS32)
        return 0x800ll;
    return k == OP_ATOMG_CAS_U64 ? 0x8000ll : 0x800000ll;
}

static int32_t try_step_ptr_add_off(sk_kcp kc, const Skl2Expr **io_cur, int64_t lim, sk_i64p io_acc)
{
    sk_cexp cur = *io_cur;
    check_arity(kc, "ptr_add", cur->arg_count);
    Skl2MetaVal ic, sc;
    if (!try_val_int(kc, EA1(cur), &ic) || !try_val_int(kc, EA2(cur), &sc))
        return 0;
    if (!ic.ival || !sc.ival) {
        *io_cur = EA0(cur);
        return 1;
    }
    int32_t in_ic = !ic.is_u64 && ic.ival >= -lim && ic.ival <= lim,
        in_sc = !sc.is_u64 && sc.ival >= -lim && sc.ival <= lim;
    if (!in_ic || !in_sc)
        return 0;
    int64_t bo = ic.ival * sc.ival;
    if (bo < -lim || bo >= lim || *io_acc + bo < -lim || *io_acc + bo >= lim)
        return 0;
    *io_acc += bo;
    *io_cur = EA0(cur);
    return 1;
}

static sk_vlp eval_addr_offset(sk_kcp kc, sk_cexp e, int32_t disp_mode, sk_i32p out_off)
{
    int64_t lim = 0x800000ll, acc = 0;
    if (disp_mode == 2)
        lim = 0x800ll;
    else if (disp_mode == 1)
        lim = 0x8000ll;
    sk_cexp cur = e;
    while (cur->kind == EXPR_CALL && SK_SVEQ(cur, "ptr_add")) {
        if (!try_step_ptr_add_off(kc, &cur, lim, &acc))
            break;
    }
    *out_off = (int32_t)acc;
    return EV0(kc, cur);
}

static uint32_t eval_raw_smem_addr(sk_kcp kc, sk_cexp arg, sk_cstr nm, sk_i32p out_soff)
{
    int64_t c_off = 0;
    sk_cexp be = split_smem_idx(kc, arg, 1u, &c_off);
    *out_soff = 0;
    if (is_smem_off_i24(c_off)) {
        *out_soff = (int32_t)c_off;
        if (!be)
            return ISA_RZ;
        arg = be;
    }
    sk_vlp ra = ensure_gpr(kc, EV0(kc, arg));
    if (nm)
        require_nregs(kc, ra, 1u, nm);
    return VR0(ra);
}

static int32_t try_emit_smem_store_call(sk_kcp kc, sk_cstr name, sk_cexpp args, uint32_t pred)
{
    if (skl2_streq(name, "sts32_addr") || skl2_streq(name, "sts128_addr")) {
        int32_t is128 = skl2_streq(name, "sts128_addr"), soff = 0;
        uint32_t sym = expr_smem_sym(kc, args[0]), priv = expr_smem_priv_n(kc, args[0], is128 ? 16u : 4u),
            raddr = eval_raw_smem_addr(kc, args[0], name, &soff);
        sk_vlp val = EVA1(kc, args);
        require_nregs(kc, val, is128 ? 4u : 1u, name);
        emit_sts_op(kc, raddr, val, kc->ur_cga, soff, pred, is128 ? 2 : 0)->f = pack_smem_f(kc, sym, priv, args[0],
            1);
        return 1;
    }
    if (skl2_streq(name, "dyn_sts32") || skl2_streq(name, "dyn_sts128")) {
        kc->uses_dyn_smem = 1u;
        emit_smem_store(kc, (kc->smem_bytes + 15u) & ~15u, 4u, 0u, args[0], args[1], pred,
            skl2_streq(name, "dyn_sts128"), 0);
        return 1;
    }
    if (skl2_streq(name, "sts32") || skl2_streq(name, "sts64") || skl2_streq(name, "sts128")) {
        SmemEntry *se = smem_lookup(kc, args[0]);
        emit_smem_store(kc, se->offset, se->elem_bytes, se->sym_id, args[1], args[2], pred,
            skl2_streq(name, "sts128"), skl2_streq(name, "sts64"));
        return 1;
    }
    return 0;
}


static void emit_store(sk_kcp kc, sk_cstr name, sk_cexpp args, size_t argc, uint32_t pred)
{
    check_arity(kc, name, argc);
    if (try_emit_smem_store_call(kc, name, args, pred))
        return;
    if (skl2_streq(name, "stg256") || skl2_streq(name, "stg256_sys")) {
        {
            uint32_t in_pred_ = pred;
            sk_vlp ptr = EVA0(kc, args), val = EVA1(kc, args);
            require_nregs(kc, ptr, 2u, name);
            require_nregs(kc, val, 8u, name);
            set_recent_ptr(kc, ptr);
            sk_opp op = emit_abc(kc, OP_STG256, VR0(ptr), VR0(val), val->regs[4]);
            op->d = kc->ur_desc;
            op->flags = skl2_streq(name, "stg256_sys") ? 1 : 0;
            op->pred = in_pred_;
            op->is_store = 1u;
            op_add_gptr(op, ptr, kc->ur_desc);
            op_add_rmem(op, val);
            OP_PR1(op, in_pred_);
        }
        return;
    }
    int32_t off = 0;
    sk_vlp ptr = eval_addr_offset(kc, args[0], 0, &off);
    const StgSpec *ss = find_stg_spec(name);
    sk_vlp val = EVA1(kc, args);
    if (ss->wbits == ISA_STG_W_64 && val->nregs == 1u)
        val = as_u64(kc, val);
    require_nregs(kc, ptr, 2u, name);
    uint8_t need = 1u;
    if (ss->wbits == ISA_STG_W_128)
        need = 4u;
    else if (ss->wbits == ISA_STG_W_64)
        need = 2u;
    require_nregs(kc, val, need, name);
    set_recent_ptr(kc, ptr);
    emit_stg_op(kc, ptr, val, ss->wbits, ss->cbits, off, pred);
}

typedef struct {
    sk_cstr fn_name;
    sk_exp const *args;
    sk_vlp dst;
    int8_t forced_wr;
    uint32_t batch_id;
} LoadCallReq;

static void emit_load_call_req(sk_kcp kc, const LoadCallReq *r)
{
    sk_vlp dst_ = r->dst;
    int32_t prev_cs = kc->ctx_sgn, off = 0;
    kc->ctx_sgn = -1;
    const LoadSpec *ls = find_load_spec(r->fn_name);
    require_nregs(kc, dst_, type_regs(ls->vtype), r->fn_name);
    sk_vlp ptr = ls->is_256 ? EV0(kc, EA0(r)) : eval_addr_offset(kc, EA0(r), 0, &off);
    kc->ctx_sgn = prev_cs;
    require_nregs(kc, ptr, 2u, r->fn_name);
    set_recent_ptr(kc, ptr);
    sk_opp op = emit_op(kc, ls->is_256 ? OP_LDG256 : OP_LDG);
    if (ls->is_256) {
        op->a = VR0(dst_);
        op->b = dst_->regs[4];
        op->c = VR0(ptr);
        op->d = kc->ur_desc;
        op->e = ls->cbits;
    } else {
        op->a = VR0(dst_);
        op->b = VR0(ptr);
        op->c = kc->ur_desc;
        op->d = ls->wbits;
        op->e = ls->cbits;
        op->offset = off;
    }
    op_add_gptr(op, ptr, kc->ur_desc);
    OP_WV(op, dst_);
    op->var_lat = 1u;
    op->forced_wr = r->forced_wr;
    op->batch_id = r->batch_id;
    op->flags = ls->is_acq ? 1 : 0;
    if (ls->is_acq)
        EBAR0(kc, OP_CCTL_IVALL, 0u, 6u)->flags = 1;
}
#define emit_load_call(kc, fn, ar, dst, fw, bi) \
    emit_load_call_req((kc), &(LoadCallReq){ (fn), (ar), (dst), (fw), (bi) })

typedef struct {
    Val *lv64, *rhs_v;
    sk_cexp rhs_e;
    int32_t has_rc;
    int64_t rc;
    sk_cstr op_str;
    uint32_t pred;
} CmpU64Req;
typedef const CmpU64Req *sk_ccmpu64req_p;


static uint32_t emit_cmp_u64_eq(sk_kcp kc, sk_ccmpu64req_p r, uint32_t cmp_op)
{
    uint32_t alo = VR0(r->lv64), ahi = VR1(r->lv64), t = TMP_U32(kc);
    if (r->has_rc) {
        {
            uint64_t in_urc_ = (uint64_t)r->rc;
            uint32_t blo = SK_U32(in_urc_ & 0xFFFFFFFFu), bhi = SK_U32((in_urc_ >> 32u) & 0xFFFFFFFFu);
            if (!blo && !bhi)
                emit_lop3_r(kc, t, alo, ahi, ISA_RZ, 0xFCu);
            else if (!bhi)
                emit_lop3_ic(kc, t, alo, blo, ahi, 0xBEu);
            else if (!blo)
                emit_lop3_ic(kc, t, ahi, bhi, alo, 0xBEu);
            else {
                uint32_t t0 = TMP_U32(kc), t1 = TMP_U32(kc);
                emit_lop3_i(kc, t0, alo, blo, 0x3Cu, PIPE_GEN);
                emit_lop3_i(kc, t1, ahi, bhi, 0x3Cu, PIPE_GEN);
                emit_lop3_r(kc, t, t0, t1, ISA_RZ, 0xFCu);
            }
        }
    } else {
        sk_vlp rv = r->rhs_v ? r->rhs_v : EV0(kc, r->rhs_e);
        if (is_zext_scalar_val(rv))
            emit_lop3_r(kc, t, alo, VR0(rv), ahi, 0xBEu);
        else {
            sk_vlp rv64 = as_u64(kc, rv);
            uint32_t t0 = TMP_U32(kc), t1 = TMP_U32(kc);
            emit_lop3_r(kc, t0, alo, VR0(rv64), ISA_RZ, 0x3Cu);
            emit_lop3_r(kc, t1, ahi, VR1(rv64), ISA_RZ, 0x3Cu);
            emit_lop3_r(kc, t, t0, t1, ISA_RZ, 0xFCu);
        }
    }
    emit_isetp_i(kc, r->pred, t, 0u, cmp_op, 1, 13u);
    return r->pred;
}

static int32_t prep_wide_cmp_rhs(sk_kcp kc, sk_ccmpu64req_p r, uint32_t cmp_op, uint32_t b[2],
    sk_i32p out_bz)
{
    if (r->has_rc) {
        b[0] = SK_U32((uint64_t)r->rc & 0xFFFFFFFFu);
        b[1] = SK_U32(((uint64_t)r->rc >> 32u) & 0xFFFFFFFFu);
        *out_bz = !b[1];
        int32_t hi_lt = !b[0] && (cmp_op == ISA_CMP_LT || cmp_op == ISA_CMP_GE),
            hi_le = b[0] == 0xFFFFFFFFu && (cmp_op == ISA_CMP_LE || cmp_op == ISA_CMP_GT);
        if (hi_lt || hi_le) {
            emit_isetp_i(kc, r->pred, VR1(r->lv64), b[1], cmp_op, 1, 13u);
            return 1;
        }
        return 0;
    }
    sk_vlp rv = r->rhs_v ? r->rhs_v : EV0(kc, r->rhs_e);
    if (is_zext_scalar_val(rv)) {
        b[0] = VR0(rv);
        b[1] = 0u;
        *out_bz = 1;
        return 0;
    }
    sk_vlp rv64 = as_u64(kc, rv);
    b[0] = VR0(rv64);
    b[1] = VR1(rv64);
    *out_bz = b[1] == ISA_RZ;
    return 0;
}

static uint32_t emit_cmp_u64_req(sk_kcp kc, sk_ccmpu64req_p r)
{
    uint32_t pred_ = r->pred, cmp_op = cmp_op_code(r->op_str);
    if (skl2_streq(r->op_str, "==") || skl2_streq(r->op_str, "!="))
        return emit_cmp_u64_eq(kc, r, cmp_op);
    uint32_t b[2] = { 0u, 0u };
    int32_t bhi_z = 0;
    if (prep_wide_cmp_rhs(kc, r, cmp_op, b, &bhi_z))
        return pred_;
    uint32_t alo = VR0(r->lv64), ahi = VR1(r->lv64);
    int32_t is_lt = cmp_op == ISA_CMP_LT || cmp_op == ISA_CMP_LE;
    uint32_t r_lo = TMP_U32(kc), p_eq = pred_ == 5u ? 1u : 5u, p_st = pred_ == 6u ? 2u : 6u;
    emit_u64_cmp_step(kc, pred_, alo, b[0], cmp_op, r->has_rc);
    emit_u64_cmp_step(kc, p_eq, ahi, bhi_z ? 0u : b[1], ISA_CMP_EQ, r->has_rc || bhi_z);
    if (!bhi_z)
        emit_u64_cmp_step(kc, p_st, ahi, b[1], is_lt ? ISA_CMP_LT : ISA_CMP_GT, r->has_rc);
    emit_sel_i(kc, r_lo, ISA_RZ, 1u, pred_, 1);
    emit_sel_i(kc, r_lo, r_lo, (bhi_z && !is_lt) ? 1u : 0u, p_eq, 0);
    if (!bhi_z)
        emit_sel_i(kc, r_lo, r_lo, 1u, p_st, 1);
    emit_isetp_i(kc, pred_, r_lo, 0u, ISA_CMP_NE, 1, 13u);
    return pred_;
}
#define emit_cmp_u64(kc, lv, re, hr, rc, op, pr, rv) \
    emit_cmp_u64_req((kc), &(CmpU64Req){ (lv), (rv), (re), (hr), (rc), (op), (pr) })

static uint32_t eval_cmp_val(sk_kcp kc, sk_vlp lhs_v, sk_cexp rhs_e, sk_cstr op_str, uint32_t pred)
{
    sk_cstr vtype_ = lhs_v->vtype;
    uint32_t cmp_op = cmp_op_code(op_str);
    int32_t is_float = SK_ISF32(vtype_), is_signed = SK_ISI32(vtype_);
    Skl2MetaVal rc;
    int32_t has_rc = try_val_num(kc, rhs_e, &rc);
    uint32_t fcmp = (is_float && cmp_op == ISA_CMP_NE) ? ISA_CMP_NEU : cmp_op;
    if (has_rc)
        check_f32_const_mix(kc, vtype_, &rc, op_str);
    if (SK_ISU64(vtype_) || (has_rc && is_wide_int(&rc)))
        return emit_cmp_u64(kc, as_u64(kc, lhs_v), rhs_e, has_rc, has_rc ? rc.ival : 0, op_str, pred, NULL);
    if (has_rc) {
        if (is_float)
            emit_fsetp_i(kc, pred, VR0(lhs_v), rc.fval, fcmp, 13u);
        else
            emit_isetp_i(kc, pred, VR0(lhs_v),
                SK_U32((uint64_t)rc.ival & 0xFFFFFFFFu), cmp_op, !is_signed, 13u);
        return pred;
    }
    sk_vlp rhs_v = EV0(kc, rhs_e);
    if (is_float != (SK_VTF32(rhs_v)))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line,
            "cannot compare %s and %s using '%s'", vtype_, rhs_v->vtype, op_str);
    if (SK_VTU64(rhs_v))
        return emit_cmp_u64(kc, as_u64(kc, lhs_v), rhs_e, 0, 0, op_str, pred, rhs_v);
    int32_t any_signed = is_signed || SK_VTI32(rhs_v);
    emit_setp_r(kc, is_float ? OP_FSETP_R : OP_ISETP_R, pred, VR0(lhs_v), VR0(rhs_v), fcmp,
        is_float ? 0 : !any_signed);
    return pred;
}

static int32_t try_fold_shr_eq_zero(sk_kcp kc, sk_cexp lhs_e, sk_cexp rhs_e, sk_cstr op,
    uint32_t pred)
{
    Skl2MetaVal shc;
    if (lhs_e->kind != EXPR_BIN || !E_OPEQ(lhs_e, ">>"))
        return 0;
    if (!try_val_int(kc, lhs_e->b, &shc) || shc.ival <= 0 || shc.ival >= 32)
        return 0;
    sk_vlp xv = EV0(kc, lhs_e->a);
    if (xv->nregs == 1u && !SK_VTI32(xv) && !SK_VTF32(xv)) {
        uint32_t c = skl2_streq(op, "==") ? ISA_CMP_LT : ISA_CMP_GE;
        emit_isetp_i(kc, pred, VR0(xv), 1u << (uint32_t)shc.ival, c, 1, 13u);
        return 1;
    }
    if (SK_VTF32(xv))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and constant with operator '>>'");
    if (xv->nregs == 2u) {
        eval_cmp_val(kc, emit_u64_shift_const(kc, xv, shc.ival, NULL, 0), rhs_e, op, pred);
        return 1;
    }
    uint32_t tr = TMP_U32(kc);
    emit_shf_r_i(kc, tr, (uint32_t)shc.ival, VR0(xv), 1);
    emit_isetp_i(kc, pred, tr, 0u, cmp_op_code(op), 0, 13u);
    return 1;
}

static void emit_shr_mask_zero(sk_kcp kc, uint32_t rx, uint32_t msh, sk_cstr op, uint32_t pred)
{
    if (msh == 0x80000000u) {
        emit_isetp_i(kc, pred, rx, msh, skl2_streq(op, "==") ? ISA_CMP_LT : ISA_CMP_GE, 1, 13u);
        return;
    }
    uint32_t tr = TMP_U32(kc);
    emit_lop3_i(kc, tr, rx, msh, 0xC0u, PIPE_GEN);
    emit_isetp_i(kc, pred, tr, 0u, cmp_op_code(op), 1, 13u);
}

static sk_vlp build_wide_shr_mask(sk_kcp kc, sk_vlp xv, int64_t sh, sk_cmvp mc)
{
    sk_vlp sv = emit_u64_shift_const(kc, xv, sh, NULL, 0), mv = AVAL0(kc, "u64", 1);
    emit_lop3_i(kc, VR0(mv), VR0(sv), (uint32_t)mc->ival, 0xC0u, PIPE_GEN);
    if (!mc->is_u64 && !mc->explicit_u && mc->ival < 0)
        emit_mov_r(kc, VR1(mv), VR1(sv));
    else
        emit_mov_i(kc, VR1(mv), 0u);
    return mv;
}

static int32_t try_fold_shr_and_zero(sk_kcp kc, sk_cexp lhs_e, sk_cexp rhs_e, sk_cstr op,
    uint32_t pred)
{
    Skl2MetaVal shc, mc;
    if (lhs_e->kind != EXPR_BIN || !E_OPEQ(lhs_e, "&"))
        return 0;
    if (lhs_e->a->kind != EXPR_BIN || !E_OPEQ(lhs_e->a, ">>"))
        return 0;
    if (!try_val_int(kc, lhs_e->a->b, &shc) || shc.ival <= 0 || shc.ival >= 32)
        return 0;
    if (!try_val_int(kc, lhs_e->b, &mc) || is_wide_int(&mc))
        return 0;
    sk_vlp xv = EV0(kc, lhs_e->a->a);
    if (xv->nregs == 1u && !SK_VTI32(xv) && !SK_VTF32(xv)) {
        emit_shr_mask_zero(kc, VR0(xv), ((uint32_t)mc.ival) << (uint32_t)shc.ival, op, pred);
        return 1;
    }
    if (SK_VTF32(xv))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and constant with operator '>>'");
    if (xv->nregs == 2u) {
        eval_cmp_val(kc, build_wide_shr_mask(kc, xv, shc.ival, &mc), rhs_e, op, pred);
        return 1;
    }
    uint32_t t0 = TMP_U32(kc), t1 = TMP_U32(kc);
    emit_shf_r_i(kc, t0, (uint32_t)shc.ival, VR0(xv), 1);
    emit_lop3_i(kc, t1, t0, (uint32_t)mc.ival, 0xC0u, PIPE_GEN);
    emit_isetp_i(kc, pred, t1, 0u, cmp_op_code(op), 0, 13u);
    return 1;
}

static uint32_t eval_cmp_expr_inner(sk_kcp kc, sk_cexp lhs_e, sk_cexp rhs_e, sk_cstr op,
    uint32_t pred)
{
    Skl2MetaVal lc, rc;
    int32_t has_lc = try_val_num(kc, lhs_e, &lc), has_rc = try_val_num(kc, rhs_e, &rc);
    if (has_lc && !has_rc)
        return eval_cmp_val(kc, EV0(kc, rhs_e), lhs_e, flip_cmp_op(op), pred);
    int32_t is_eq_op = skl2_streq(op, "==") || skl2_streq(op, "!="),
        rhs_z = has_rc && rc.kind == META_INT && !is_wide_int(&rc) && !rc.ival;
    if (is_eq_op && rhs_z) {
        if (try_fold_shr_eq_zero(kc, lhs_e, rhs_e, op, pred))
            return pred;
        if (try_fold_shr_and_zero(kc, lhs_e, rhs_e, op, pred))
            return pred;
    }
    return eval_cmp_val(kc, EV0(kc, lhs_e), rhs_e, op, pred);
}

static uint32_t eval_cmp_expr(sk_kcp kc, sk_cexp lhs_e, sk_cexp rhs_e, sk_cstr op,
    uint32_t pred)
{
    int32_t prev_cs = kc->ctx_sgn;
    kc->ctx_sgn = -1;
    uint32_t r = eval_cmp_expr_inner(kc, lhs_e, rhs_e, op, pred);
    kc->ctx_sgn = prev_cs;
    return r;
}

static uint32_t eval_cond(sk_kcp kc, sk_cexp e, uint32_t pred)
{
    if (e->kind == EXPR_BIN && cmp_op_code(e->op) != 0u)
        return eval_cmp_expr(kc, e->a, e->b, e->op, pred);
    sk_vlp v = EV0(kc, e);
    uint32_t r = VR0(v);
    if (SK_VTF32(v)) {
        emit_fsetp_i(kc, pred, r, 0.0, ISA_CMP_NEU, 13u);
        return pred;
    }
    if (SK_VTU64(v)) {
        r = TMP_U32(kc);
        emit_lop3_r(kc, r, VR0(v), VR1(v), ISA_RZ, 0xFCu);
    }
    emit_isetp_i(kc, pred, r, 0u, ISA_CMP_NE, 1, 13u);
    return pred;
}

static uint32_t vec_idx(sk_kcp kc, sk_cvlp base, int32_t is_field, sk_cstr fkey, sk_cexp idx_e)
{
    int64_t idx = -1;
    if (is_field) {
        sk_cstr p = (fkey[0] != '\0' && fkey[1] == '\0') ? strchr("xyzw", fkey[0]) : NULL;
        if (!p)
            skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line,
                "invalid vector field .%s on %s", fkey, base->vtype);
        idx = ((int64_t)(p - "xyzw"));
    }
    else
        idx = const_int(kc, idx_e, "vector index");
    if (idx < 0 || idx >= (int64_t)base->nregs)
        skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line,
            "vector index %" PRId64 " out of range for %s (len %u)", idx, base->vtype, base->nregs);
    return (uint32_t)idx;
}

static int32_t pack_has_clobber(sk_cvlp d, sk_cu8p src_regs, uint8_t n)
{
    for (uint8_t i = 0u; i < n; ++i) {
        for (uint8_t j = SK_U8(i + 1u); j < n; ++j) {
            if (d->regs[i] == src_regs[j])
                return 1;
        }
    }
    return 0;
}


