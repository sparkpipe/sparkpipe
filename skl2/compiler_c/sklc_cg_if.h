#pragma once

static int32_t var_immut_for_decl(sk_kcp kc, sk_cstr name)
{
    sk_vlp v = lookup_var(kc, name);
    if (v && v->is_mut_alias)
        return 0;
    if (!SK_MH(kc->assigned_vars, name))
        return 1;
    if (!kc->cur_stmts)
        return 0;
    size_t lo = kc->cur_stmt_idx + 1u, hi = kc->cur_decl_last;
    if (hi <= lo) {
        kc->aliased_mut = 1u;
        return 1;
    }
    if (hi - lo > 6u)
        return 0;
    Skl2StmtList rem = { &kc->cur_stmts->items[lo], (hi <= kc->cur_stmts->len ? hi : kc->cur_stmts->len) - lo, 0u };
    Skl2Map mut = {0};
    collect_assigned_stmts(&rem, &mut);
    int32_t ok = !SK_MH(mut, name);
    SK_MF(mut);
    if (ok)
        kc->aliased_mut = 1u;
    return ok;
}

static int32_t is_live_gpr_lane(sk_ckcp kc, sk_cvlp v, uint32_t idx)
{
    if (!v || v->is_ureg || (v->unset_mask & SK_U8(1u << idx)) != 0u)
        return 0;
    return v->regs[idx] < 255u && kc->alloc.used[v->regs[idx]] != 0u;
}

static int32_t peek_u64_half_reg(sk_kcp kc, sk_cexp e, int32_t req_immut, sk_u8p out_r)
{
    if ((!SK_SVEQ(e, "u64_lo") && !SK_SVEQ(e, "u64_hi")) || EA0(e)->kind != EXPR_IDENT)
        return 0;
    sk_vlp v = lookup_var(kc, EA0(e)->sval);
    uint32_t idx = SK_SVEQ(e, "u64_hi") ? 1u : 0u;
    if (!v || v->nregs != 2u || v->unset_mask || !is_live_gpr_lane(kc, v, idx))
        return 0;
    if (req_immut && !var_immut_for_decl(kc, EA0(e)->sval))
        return 0;
    *out_r = v->regs[idx];
    return 1;
}

static int32_t peek_vec_lane_reg(sk_kcp kc, sk_cexp e, int32_t req_immut, sk_u8p out_r)
{
    sk_vlp v = lookup_var(kc, e->a->sval);
    if (!v || v->is_ureg || (req_immut && !var_immut_for_decl(kc, e->a->sval)))
        return 0;
    uint32_t idx = vec_idx(kc, v, e->kind == EXPR_FIELD, e->sval, e->b);
    if (!is_live_gpr_lane(kc, v, idx))
        return 0;
    *out_r = v->regs[idx];
    return 1;
}

static int32_t try_peek_lane_reg(sk_kcp kc, sk_cexp e, int32_t req_immut, sk_u8p out_r)
{
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        if (!v || v->nregs != 1u || !is_live_gpr_lane(kc, v, 0u))
            return 0;
        if (req_immut && !var_immut_for_decl(kc, e->sval))
            return 0;
        *out_r = VR0(v);
        return 1;
    }
    if ((e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) && e->a->kind == EXPR_IDENT)
        return peek_vec_lane_reg(kc, e, req_immut, out_r);
    if (e->kind == EXPR_CALL && e->arg_count == 1u) {
        if (SK_SVEQ(e, "u32_as_f32") || SK_SVEQ(e, "f32_as_u32"))
            return try_peek_lane_reg(kc, EA0(e), req_immut, out_r);
        return peek_u64_half_reg(kc, e, req_immut, out_r);
    }
    return 0;
}

static sk_vlp try_alias_pack(sk_kcp kc, sk_cstr vtype, sk_cexpp args, uint8_t n, int32_t req_immut)
{
    uint8_t r0 = 0u, ri = 0u;
    if (!try_peek_lane_reg(kc, args[0], req_immut, &r0) || (r0 & (type_align(vtype) - 1u)) != 0u)
        return NULL;
    for (uint8_t i = 1u; i < n; ++i) {
        if (!try_peek_lane_reg(kc, args[i], req_immut, &ri) || ri != SK_U8(r0 + i))
            return NULL;
    }
    sk_vlp av = KC_NEW(kc, Val);
    av->vtype = vtype;
    av->nregs = n;
    for (uint8_t i = 0u; i < n; ++i)
        av->regs[i] = SK_U8(r0 + i);
    return av;
}

static int32_t pack_lane_reg_clobbers(sk_cvlp h, uint8_t lane, uint8_t r)
{
    for (uint8_t k = 0u; k < lane; ++k) {
        if (h->regs[k] == r)
            return 1;
    }
    return 0;
}

static sk_vlp lookup_pack_base_var(sk_kcp kc, sk_cexp a)
{
    if (a->kind == EXPR_IDENT)
        return lookup_var(kc, a->sval);
    Skl2MetaVal im;
    if (a->kind == EXPR_INDEX && a->a->kind == EXPR_IDENT && skl2_try_eval_meta(kc->a, a->b, &kc->consts, &im)) {
        if (im.kind == META_INT && !im.is_u64)
            return lookup_var(kc, skl2_arena_sprintf(kc->a, "%s__%" PRId64, a->a->sval, im.ival));
    }
    return NULL;
}

static int32_t pack_lane_expr_unsafe(sk_kcp kc, sk_cexp e, sk_cvlp h, uint8_t lane);

static int32_t pack_index_unsafe(sk_kcp kc, sk_cexp e, sk_cvlp h, uint8_t lane)
{
    Skl2MetaVal lm;
    sk_vlp v = lookup_pack_base_var(kc, e->a);
    if (v && !v->is_ureg && skl2_try_eval_meta(kc->a, e->b, &kc->consts, &lm)) {
        if ((lm.kind == META_INT && !lm.is_u64 && lm.ival >= 0) && lm.ival < (int64_t)v->nregs)
            return pack_lane_reg_clobbers(h, lane, v->regs[lm.ival]);
    }
    return pack_lane_expr_unsafe(kc, e->a, h, lane) || pack_lane_expr_unsafe(kc, e->b, h, lane);
}

static int32_t pack_ident_unsafe(sk_kcp kc, sk_cstr name, sk_cvlp h, uint8_t lane)
{
    sk_vlp v = lookup_var(kc, name);
    if (!v || v->is_ureg)
        return 0;
    for (uint8_t j = 0u; j < v->nregs; ++j) {
        if (pack_lane_reg_clobbers(h, lane, v->regs[j]))
            return 1;
    }
    return 0;
}

static int32_t pack_lane_expr_unsafe(sk_kcp kc, sk_cexp e, sk_cvlp h, uint8_t lane)
{
    if (!e || e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR)
        return 0;
    if (e->kind == EXPR_INDEX)
        return pack_index_unsafe(kc, e, h, lane);
    if (e->kind == EXPR_IDENT)
        return pack_ident_unsafe(kc, e->sval, h, lane);
    if (pack_lane_expr_unsafe(kc, e->a, h, lane) || pack_lane_expr_unsafe(kc, e->b, h, lane))
        return 1;
    if (pack_lane_expr_unsafe(kc, e->c, h, lane))
        return 1;
    for (size_t i = 0u; i < e->arg_count; ++i) {
        if (pack_lane_expr_unsafe(kc, e->args[i], h, lane))
            return 1;
    }
    return 0;
}

static int32_t pack_args_safe_inplace(sk_kcp kc, sk_cexpp args, uint8_t n, sk_cvlp h)
{
    for (uint8_t i = 1u; i < n; ++i) {
        if (pack_lane_expr_unsafe(kc, args[i], h, i))
            return 0;
    }
    return 1;
}

typedef struct {
    sk_ch *vtype, *fn_name;
    sk_exp const *args;
    uint8_t n;
    sk_vlp hint;
} PackArgsReq;

static sk_vlp emit_pack_args_req(sk_kcp kc, const PackArgsReq *r)
{
    sk_vlp hint_ = r->hint;
    uint8_t n_ = r->n;
    sk_cstr vtype_ = r->vtype;
    if (!hint_) {
        sk_vlp av = try_alias_pack(kc, vtype_, r->args, n_, 0);
        if (av)
            return av;
    }
    int32_t can_in = !hint_;
    if (!can_in && SK_VTEQ(hint_, vtype_))
        can_in = !scope_uses_regs(kc, hint_) || pack_args_safe_inplace(kc, r->args, n_, hint_);
    if (can_in) {
        sk_vlp d = DST00(kc, vtype_, hint_);
        for (uint8_t i = 0u; i < n_; ++i) {
            sk_vlp lv = make_lane_val(kc, d, i), sv = eval_expr(kc, r->args[i], lv);
            require_nregs(kc, sv, 1u, r->fn_name);
            emit_mov_lane(kc, d->regs[i], VR0(sv));
        }
        return d;
    }
    uint8_t sregs[SKL2_MAX_REGS_PER_VAL];
    for (uint8_t i = 0u; i < n_; ++i) {
        sk_vlp sv = EV0(kc, r->args[i]);
        require_nregs(kc, sv, 1u, r->fn_name);
        sregs[i] = VR0(sv);
    }
    sk_vlp d_ = DST00(kc, vtype_, hint_);
    if (pack_has_clobber(d_, sregs, n_))
        d_ = AVAL0(kc, vtype_, 1);
    for (uint8_t i_ = 0u; i_ < n_; ++i_)
        emit_mov_lane(kc, d_->regs[i_], sregs[i_]);
    return d_;
}
#define emit_pack_args(kc, vt, ar, n, hn, fn) \
    emit_pack_args_req(kc, &(PackArgsReq){ (vt), fn, ar, n, (hn) })

static void emit_hadd2_quad(sk_kcp kc, sk_vlp d, uint32_t h0, uint32_t h1)
{
    uint32_t hrs[4] = { h0, h0, h1, h1 };
    for (int32_t i = 0; i < 4; ++i)
        emit_r1(kc, OP_HADD2_F32_HALF, d->regs[i], hrs[i], i & 1, 0, PIPE_FP32);
}

typedef struct {
    sk_cstr op;
    Val *lhs, *rhs_pre, *hint;
    sk_cexp rhs_e;
    int32_t has_rc;
    sk_cmvp rc;
    uint32_t lut;
} BinEvalReq;
typedef const BinEvalReq *sk_cbinevalreq_p;

static sk_vlp eval_fdiv_req(sk_kcp kc, sk_cbinevalreq_p r, sk_vlp d)
{
    sk_vlp rhs = r->rhs_pre ? r->rhs_pre : EV0(kc, r->rhs_e);
    if (!SK_VTF32(rhs))
        KC_FAIL(kc, "E_TYPE", "mixed f32 and %s with operator '/'", rhs->vtype);
    uint32_t inv = TMP_F32(kc);
    emit_mufu(kc, inv, VR0(rhs), ISA_MUFU_RCP);
    emit_r2(kc, OP_FMUL_R, VR0(d), VR0(r->lhs), inv, 0, PIPE_FP32);
    return d;
}

static sk_vlp eval_bin_f32_req(sk_kcp kc, sk_cbinevalreq_p r)
{
    if (r->has_rc)
        check_f32_const_mix(kc, "f32", r->rc, r->op);
    sk_vlp d = DST00(kc, "f32", r->hint);
    if (E_OPEQ(r, "/"))
        return eval_fdiv_req(kc, r, d);
    if (!E_OPEQ(r, "+") && !E_OPEQ(r, "-") && !E_OPEQ(r, "*"))
        KC_FAIL(kc, "E_TYPE", "unsupported f32 op '%s'", r->op);
    if (r->has_rc) {
        double fv = E_OPEQ(r, "-") ? -r->rc->fval : r->rc->fval;
        emit_fp_i(kc, E_OPEQ(r, "*") ? OP_FMUL_I : OP_FADD_I, VR0(d), VR0(r->lhs), fv,
            ISA_RZ, 0, PIPE_FP32);
        return d;
    }
    sk_vlp rhs = r->rhs_pre ? r->rhs_pre : EV0(kc, r->rhs_e);
    if (!SK_VTF32(rhs))
        KC_FAIL(kc, "E_TYPE", "mixed f32 and %s with operator '%s'", rhs->vtype, r->op);
    emit_r2(kc, E_OPEQ(r, "*") ? OP_FMUL_R : OP_FADD_R, VR0(d), VR0(r->lhs), VR0(rhs),
        E_OPEQ(r, "-") ? 2 : 0, PIPE_FP32);
    return d;
}
#define eval_bin_f32(kc, op, lhs, re, rp, hr, rc, hn) \
    eval_bin_f32_req(kc, &(BinEvalReq){ (op), lhs, rp, hn, re, hr, rc, 0u })

typedef struct {
    Val *idx64, *str_v, *dst;
    int32_t has_sc;
    int64_t sc_val;
} MulU64Req;


static sk_vlp emit_mul_u64_req(sk_kcp kc, const MulU64Req *r)
{
    sk_vlp idx64_ = r->idx64, dst_ = r->dst;
    int32_t has_sc_ = r->has_sc;
    uint64_t usc = (uint64_t)r->sc_val;
    if (has_sc_ && !usc)
        return const_u64(kc, 0);
    if (has_sc_ && usc == 1ull)
        return idx64_;
    if (has_sc_ && (usc & (usc - 1ull)) == 0ull)
        return emit_u64_shift_const(kc, idx64_, (int64_t)__builtin_ctzll(usc), dst_, 1);
    sk_vlp str64 = has_sc_ ? NULL : as_u64(kc, r->str_v);
    int32_t reuse_dst = dst_ != NULL && VR0(dst_) != VR0(idx64_)
        && (!str64 || VR0(dst_) != VR0(str64));
    sk_vlp p = reuse_dst ? dst_ : AVAL0(kc, "u64", 1);
    if (has_sc_)
        {
            uint32_t blo = SK_U32(usc & 0xFFFFFFFFu), bhi = SK_U32((usc >> 32u) & 0xFFFFFFFFu);
            emit_imad_wide(kc, p, (idx64_)->regs[0], blo, 1, NULL);
            if (blo)
                emit_ri(kc, OP_IMAD_I, VR1(p), (idx64_)->regs[1], blo, VR1(p));
            if (bhi)
                emit_ri(kc, OP_IMAD_I, VR1(p), (idx64_)->regs[0], bhi, VR1(p));
            return p;
        }
    emit_imad_wide(kc, p, VR0(idx64_), VR0(str64), 0, NULL);
    emit_r3(kc, OP_IMAD_R, VR1(p), VR1(idx64_), VR0(str64), VR1(p), 0, PIPE_GEN);
    if (SK_VTU64(r->str_v) || SK_VTI32(r->str_v))
        emit_r3(kc, OP_IMAD_R, VR1(p), VR0(idx64_), VR1(str64), VR1(p), 0, PIPE_GEN);
    return p;
}
#define emit_mul_u64(kc, idx, sv, hs, sc, dst) \
    emit_mul_u64_req(kc, &(MulU64Req){ (idx), sv, dst, hs, (sc) })

static sk_vlp eval_u64_lut_op(sk_kcp kc, sk_cbinevalreq_p r, sk_cvlp lhs, sk_vlp d)
{
    if (r->has_rc) {
        emit_lop3_i(kc, VR0(d), VR0(lhs), SK_U32((uint64_t)r->rc->ival & 0xFFFFFFFFu), r->lut, PIPE_GEN);
        emit_lop3_i(kc, VR1(d), VR1(lhs), SK_U32(((uint64_t)r->rc->ival >> 32u) & 0xFFFFFFFFu), r->lut,
            PIPE_GEN);
        return d;
    }
    sk_vlp rhs = as_u64(kc, r->rhs_pre ? r->rhs_pre : EV0(kc, r->rhs_e));
    if (SK_VTF32(rhs))
        KC_FAIL(kc, "E_TYPE", "mixed u64 and f32 with operator '%s'", r->op);
    for (int32_t i = 0; i < 2; ++i)
        emit_lop3_r(kc, d->regs[i], lhs->regs[i], rhs->regs[i], ISA_RZ, r->lut);
    return d;
}

static sk_vlp eval_wide_add_sub(sk_kcp kc, sk_cbinevalreq_p r, sk_vlp lhs, sk_vlp d)
{
    if (r->has_rc && !r->rc->ival)
        return lhs;
    sk_vlp raw_r = r->rhs_pre ? r->rhs_pre : (r->has_rc ? NULL : EV0(kc, r->rhs_e)),
        rhs = r->has_rc ? const_u64(kc, r->rc->ival) : as_u64(kc, raw_r);
    if (SK_VTF32(rhs))
        KC_FAIL(kc, "E_TYPE", "mixed u64 and f32 with operator '%s'", r->op);
    emit_iadd64(kc, d, lhs, rhs, E_OPEQ(r, "-") ? 2 : 0);
    return d;
}

static sk_vlp eval_wide_mul_op(sk_kcp kc, sk_cbinevalreq_p r, sk_vlp lhs, sk_vlp d)
{
    sk_vlp rhs = r->has_rc ? NULL : (r->rhs_pre ? r->rhs_pre : EV0(kc, r->rhs_e));
    if (rhs && SK_VTF32(rhs))
        KC_FAIL(kc, "E_TYPE", "mixed u64 and f32 with operator '*'");
    return emit_mul_u64(kc, lhs, rhs, r->has_rc, r->has_rc ? r->rc->ival : 0, d);
}

static sk_vlp eval_bin_u64_req(sk_kcp kc, sk_cbinevalreq_p r)
{
    sk_cmvp rc_ = r->rc;
    sk_vlp lhs = as_u64(kc, r->lhs), d = DST00(kc, "u64", r->hint);
    if (E_OPEQ(r, "+") || E_OPEQ(r, "-"))
        return eval_wide_add_sub(kc, r, lhs, d);
    if (E_OPEQ(r, "*"))
        return eval_wide_mul_op(kc, r, lhs, d);
    if (r->lut)
        return eval_u64_lut_op(kc, r, lhs, d);
    if ((E_OPEQ(r, "<<") || E_OPEQ(r, ">>")) && r->has_rc) {
        if (rc_->ival < 0 || rc_->ival >= 64)
            KC_FAIL(kc, "E_SHIFT_RANGE",
                "u64 shift count %" PRId64 " out of range 0..63", rc_->ival);
        return emit_u64_shift_const(kc, lhs, rc_->ival, d, E_OPEQ(r, "<<"));
    }
    if (E_OPEQ(r, "/"))
        KC_FAIL(kc, "E_INT_DIV", "runtime integer division is not supported on u64");
    KC_FAIL(kc, "E_UNSUPPORTED_OP", "unsupported u64 op '%s'", r->op);
    return NULL;
}
#define eval_bin_u64(kc, op, lhs, re, rp, hr, rc, lt, hn) \
    eval_bin_u64_req(kc, &(BinEvalReq){ (op), lhs, rp, hn, re, hr, rc, (lt) })

static uint32_t eval_u32_int(sk_kcp kc, sk_cexp e, sk_cstr what)
{
    sk_vlp v = EV0(kc, e);
    require_nregs(kc, v, 1u, what);
    if (SK_VTF32(v))
        KC_FAIL(kc, "E_TYPE", "%s expects 32-bit integer operand, got f32", what);
    return VR0(v);
}

static uint32_t eval_f32_arg(sk_kcp kc, sk_cexp e, sk_cstr what)
{
    sk_vlp v = EV0(kc, e);
    require_nregs(kc, v, 1u, what);
    if (!SK_VTF32(v))
        KC_FAIL(kc, "E_TYPE", "%s expects f32 operand, got %s", what, v->vtype);
    return VR0(v);
}

static sk_cstr const kU32ExactCalls[] = {
    "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "ntid_x", "ntid_y",
    "grid_x", "grid_y", "warp_id", "u64_lo", "u64_hi", "ctz", "popc", "brev", "bswap32", "f32_as_u32"
};

static int32_t expr_u32_exact(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal mv;
    if (!e)
        return 0;
    if (try_val_num(kc, e, &mv))
        return mv.kind == META_INT && !is_wide_int(&mv) && (mv.explicit_u || mv.ival >= 0);
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        if (v)
            return v->nregs == 1u && SK_VTU32(v);
        sk_pslp ps = SK_MG(kc->param_offsets, e->sval);
        return ps != NULL && SK_VTU32(ps);
    }
    if (e->kind == EXPR_CALL)
        return str_in(e->sval, kU32ExactCalls, ARRAY_LEN(kU32ExactCalls));
    static sk_cstr const kBinOps[] = { "+", "-", "*", "<<", ">>" };
    if (e->kind == EXPR_BIN && (str_in(e->op, kBinOps, 5u) || bit_lut(e->op) != 0u))
        return expr_u32_exact(kc, e->a) && expr_u32_exact(kc, e->b);
    return 0;
}

static int32_t is_zext_call_exact(sk_kcp kc, sk_cexp e)
{
    return e->kind == EXPR_CALL && SK_SVEQ(e, "u32_to_u64")
        && e->arg_count == 1u && expr_u32_exact(kc, EA0(e));
}

static int32_t unpack_mul_wide(sk_kcp kc, sk_cexp e, const Skl2Expr **o0, const Skl2Expr **o1)
{
    Skl2MetaVal mv;
    if (!e || try_val_num(kc, e, &mv))
        return 0;
    if (e->kind == EXPR_CALL && SK_SVEQ(e, "mul_wide_u32") && e->arg_count == 2u) {
        *o0 = EA0(e);
        *o1 = EA1(e);
        return 1;
    }
    if (e->kind != EXPR_BIN || !E_OPEQ(e, "*"))
        return 0;
    int32_t lu = is_zext_call_exact(kc, e->a), ru = is_zext_call_exact(kc, e->b);
    if (lu && (ru || expr_u32_exact(kc, e->b))) {
        *o0 = EA0(e->a);
        *o1 = ru ? EA0(e->b) : e->b;
        return 1;
    }
    if (ru && expr_u32_exact(kc, e->a)) {
        *o0 = e->a;
        *o1 = EA0(e->b);
        return 1;
    }
    return 0;
}

static int32_t expr_known_u64(sk_kcp kc, sk_cexp e)
{
    const Skl2Expr *t0, *t1;
    Skl2MetaVal mv;
    if (!e)
        return 0;
    if (unpack_mul_wide(kc, e, &t0, &t1))
        return 1;
    if (try_val_num(kc, e, &mv))
        return mv.kind == META_INT && mv.is_u64;
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        if (v)
            return SK_VTU64(v);
        sk_pslp ps = SK_MG(kc->param_offsets, e->sval);
        return ps != NULL && SK_VTU64(ps);
    }
    if (e->kind == EXPR_CALL) {
        static sk_cstr const kCalls[] = { "u32_to_u64", "u64_pack", "ptr_add" };
        return str_in(e->sval, kCalls, 3u);
    }
    if (e->kind == EXPR_BIN && (E_OPEQ(e, "+") || E_OPEQ(e, "-") || E_OPEQ(e, "*"))) {
        if (expr_known_u64(kc, e->a) && (expr_known_u64(kc, e->b) || expr_u32_exact(kc, e->b)))
            return 1;
        return expr_known_u64(kc, e->b) && expr_u32_exact(kc, e->a);
    }
    return e->kind == EXPR_BIN && E_OPEQ(e, "<<") && expr_known_u64(kc, e->a) && expr_u32_exact(kc, e->b);
}

typedef struct {
    const Skl2Expr *e0, *e1;
    uint64_t sc;
    sk_cvlp acc;
    sk_vlp hint;
} MulWideReq;

static sk_vlp eval_mul_wide_regs(sk_kcp kc, const MulWideReq *r)
{
    uint64_t sc_ = r->sc;
    sk_vlp hint_ = r->hint;
    uint64_t m0 = expr_max_u32(kc, r->e0), m1 = expr_max_u32(kc, r->e1);
    if (sc_ == 1ull || m0 <= 0xFFFFFFFFull / sc_ || m1 <= 0xFFFFFFFFull / sc_) {
        uint32_t ar = eval_u32_int(kc, r->e0, "mul_wide_u32"), br = eval_u32_int(kc, r->e1, "mul_wide_u32");
        if (sc_ > 1ull) {
            uint32_t sr = TMP_U32(kc);
            if (m0 <= 0xFFFFFFFFull / sc_) {
                emit_mul_u32_const(kc, sr, ar, (uint32_t)sc_);
                ar = sr;
            } else {
                emit_mul_u32_const(kc, sr, br, (uint32_t)sc_);
                br = sr;
            }
        }
        sk_vlp d = DST00(kc, "u64", hint_);
        emit_imad_wide(kc, d, ar, br, 0, r->acc);
        return d;
    }
    if (sc_ != 2ull)
        return NULL;
    uint32_t ar = eval_u32_int(kc, r->e0, "mul_wide_u32"), br = eval_u32_int(kc, r->e1, "mul_wide_u32");
    int32_t ok_h = hint_ != NULL && SK_VTU64(hint_);
    if (ok_h)
        ok_h = VR0(hint_) != ar && VR1(hint_) != ar && VR0(hint_) != br && VR1(hint_) != br;
    sk_vlp d = ok_h ? hint_ : alloc_val_war(kc, "u64", 1);
    emit_imad_wide(kc, d, ar, br, 0, r->acc);
    emit_imad_wide(kc, d, ar, br, 0, d);
    return d;
}

static sk_vlp try_eval_mul_wide_req(sk_kcp kc, const MulWideReq *in_r)
{
    MulWideReq r = *in_r;
    Skl2MetaVal mc, c0;
    int32_t has_mc = try_val_int(kc, r.e1, &mc);
    if (!has_mc && try_val_int(kc, r.e0, &mc)) {
        sk_cexp t = r.e0;
        r.e0 = r.e1;
        r.e1 = t;
        has_mc = 1;
    }
    if (!has_mc)
        return eval_mul_wide_regs(kc, &r);
    if (!is_u32_const(&mc) || (uint64_t)mc.ival > 0xFFFFFFFFull / r.sc)
        return NULL;
    if (try_val_int(kc, r.e0, &c0) && !is_u32_const(&c0))
        return NULL;
    uint32_t ar = eval_u32_int(kc, r.e0, "mul_wide_u32");
    uint32_t imm = SK_U32((uint64_t)mc.ival * r.sc);
    if (!imm || ar == ISA_RZ)
        return r.acc ? (sk_vlp)r.acc : const_u64(kc, 0);
    sk_vlp d = DST00(kc, "u64", r.hint);
    emit_imad_wide(kc, d, ar, imm, 1, r.acc);
    return d;
}
#define try_eval_mul_wide_pair(kc, e0, e1, sc, ac, hn) \
    try_eval_mul_wide_req(kc, &(MulWideReq){ (e0), e1, sc, ac, (hn) })

