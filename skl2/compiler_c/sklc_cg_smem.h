#pragma once


static sk_vlp try_eval_bin_mul_wide(sk_kcp kc, sk_cstr op, sk_cexp lhs_e, sk_cexp rhs_e,
    sk_vlp hint)
{
    sk_cexp mw0 = NULL, mw1 = NULL;
    if (skl2_streq(op, "*")) {
        Skl2Expr mul_e = { .kind = EXPR_BIN, .op = "*", .a = (sk_exp)lhs_e, .b = (sk_exp)rhs_e };
        if (unpack_mul_wide(kc, &mul_e, &mw0, &mw1))
            return try_eval_mul_wide_pair(kc, mw0, mw1, 1ull, NULL, hint);
        return NULL;
    }
    if (!skl2_streq(op, "+"))
        return NULL;
    int32_t lm = unpack_mul_wide(kc, lhs_e, &mw0, &mw1);
    if (!lm && !unpack_mul_wide(kc, rhs_e, &mw0, &mw1))
        return NULL;
    sk_cexp oe = lm ? rhs_e : lhs_e;
    Skl2MetaVal oc;
    if (try_val_num(kc, oe, &oc)) {
        check_f32_const_mix(kc, "u64", &oc, "+");
        return try_eval_mul_wide_pair(kc, mw0, mw1, 1ull, !oc.ival ? NULL : const_u64(kc, oc.ival), hint);
    }
    sk_vlp ov = EV0(kc, oe);
    if (SK_VTF32(ov))
        KC_FAIL(kc, "E_TYPE", "mixed u64 and f32 with operator '+'");
    return try_eval_mul_wide_pair(kc, mw0, mw1, 1ull, as_u64(kc, ov), hint);
}

typedef struct {
    const Skl2Expr *lhs_e, *rhs_e;
    Val *lhs, *rhs_eval, *hint;
    Skl2MetaVal lc, rc;
    int32_t has_lc, has_rc;
    uint32_t lut;
} BinPrepCtx;
typedef const BinPrepCtx *sk_cbinprepctx_p;

static sk_vlp try_prep_const_lhs(sk_kcp kc, sk_cstr op, BinPrepCtx *c)
{
    c->rhs_eval = EV0(kc, c->rhs_e);
    check_f32_const_mix(kc, c->rhs_eval->vtype, &c->lc, op);
    int32_t comm = skl2_streq(op, "+") || skl2_streq(op, "*") || c->lut != 0u;
    if (SK_VTF32(c->rhs_eval)) {
        if (skl2_streq(op, "+") || skl2_streq(op, "*"))
            return eval_bin_f32(kc, op, c->rhs_eval, c->lhs_e, NULL, 1, &c->lc, c->hint);
        if (skl2_streq(op, "-") && isa_f32_bits(c->lc.fval) == 0u) {
            sk_vlp d = DST00(kc, "f32", c->hint);
            emit_r2(kc, OP_FADD_R, VR0(d), ISA_RZ, VR0(c->rhs_eval), 2, PIPE_FP32);
            return d;
        }
        return NULL;
    }
    if (comm) {
        c->lhs = c->rhs_eval;
        c->rhs_eval = NULL;
        c->rc = c->lc;
        c->has_rc = 1;
        return NULL;
    }
    if (!SK_VTU64(c->rhs_eval) && !is_wide_int(&c->lc) && skl2_streq(op, "-")) {
        sk_cstr vt = (SK_VTI32(c->rhs_eval) || is_i32_expr(kc, c->lhs_e)) ? "i32" : "u32";
        sk_vlp d = DST01(kc, vt, c->hint);
        uint32_t imm = SK_U32((uint64_t)c->lc.ival & 0xFFFFFFFFu);
        if (!imm)
            emit_r3(kc, OP_IADD3_R, VR0(d), ISA_RZ, VR0(c->rhs_eval), ISA_RZ, 2, PIPE_GEN);
        else
            emit_iadd3_i(kc, VR0(d), VR0(c->rhs_eval), imm, ISA_RZ, 1);
        return d;
    }
    return NULL;
}

static sk_vlp try_fold_word_const(sk_kcp kc, sk_cstr op, sk_vlp lhs, sk_cstr res_t, sk_cbinprepctx_p c)
{
    uint32_t imm = SK_U32((uint64_t)c->rc.ival & 0xFFFFFFFFu);
    static sk_cstr const kZeroId[] = { "+", "-", "|", "^" };
    int32_t is_id = (str_in(op, kZeroId, 4u) && !imm)
        || (skl2_streq(op, "*") && imm == 1u) || (skl2_streq(op, "&") && imm == 0xFFFFFFFFu);
    if (is_id)
        return retype_val(kc, lhs, res_t);
    if ((skl2_streq(op, "*") || skl2_streq(op, "&")) && !imm) {
        if (!c->hint)
            return make_typed_rz(kc, res_t);
        sk_vlp d = DST01(kc, res_t, c->hint);
        emit_mov_i(kc, VR0(d), 0u);
        return d;
    }
    if (skl2_streq(op, "|") && imm == 0xFFFFFFFFu) {
        sk_vlp d = DST01(kc, res_t, c->hint);
        emit_mov_i(kc, VR0(d), 0xFFFFFFFFu);
        return d;
    }
    return NULL;
}

static sk_vlp eval_u32_shift_bin(sk_kcp kc, sk_cstr op, sk_vlp lhs, sk_cstr res_t, sk_cbinprepctx_p c)
{
    sk_vlp d = DST01(kc, res_t, c->hint);
    int32_t is_shl = skl2_streq(op, "<<"), sgn = !is_shl && SK_VTI32(lhs);
    if (c->has_rc) {
        if (c->rc.ival < 0 || c->rc.ival >= 32)
            KC_FAIL(kc, "E_SHIFT_RANGE",
                "32-bit shift count %" PRId64 " out of range 0..31", c->rc.ival);
        if (!c->rc.ival)
            return retype_val(kc, lhs, res_t);
        if (is_shl)
            emit_ri(kc, OP_SHF_L_I, VR0(d), VR0(lhs), (uint32_t)c->rc.ival, ISA_RZ);
        else
            emit_shf_r_i(kc, VR0(d), (uint32_t)c->rc.ival, VR0(lhs), sgn);
        return d;
    }
    if (is_shl)
        emit_r3(kc, OP_SHF_L_R, VR0(d), VR0(lhs), VR0(c->rhs_eval), ISA_RZ, 0, PIPE_GEN);
    else
        emit_r2(kc, OP_SHF_R_R, VR0(d), VR0(c->rhs_eval), VR0(lhs), sgn, PIPE_GEN);
    return d;
}

static void emit_word_add_mul(sk_kcp kc, sk_cstr op, sk_vlp d, sk_cbinprepctx_p c)
{
    if (c->has_rc) {
        int64_t sv = skl2_streq(op, "-") ? -c->rc.ival : c->rc.ival;
        uint32_t imm = SK_U32((uint64_t)sv & 0xFFFFFFFFu);
        if (skl2_streq(op, "*"))
            emit_mul_u32_const(kc, VR0(d), VR0(c->lhs), imm);
        else
            emit_ri(kc, OP_IADD3_I, VR0(d), VR0(c->lhs), imm, ISA_RZ);
        return;
    }
    emit_r3(kc, skl2_streq(op, "*") ? OP_IMAD_R : OP_IADD3_R, VR0(d), VR0(c->lhs),
        VR0(c->rhs_eval), ISA_RZ, skl2_streq(op, "-") ? 2 : 0, PIPE_GEN);
}


static sk_cstr pick_u32_bin_type(sk_kcp kc, sk_cbinprepctx_p c, int32_t is_sh)
{
    if (SK_VTI32(c->lhs))
        return "i32";
    if (is_sh)
        return "u32";
    if (c->rhs_eval && SK_VTI32(c->rhs_eval))
        return "i32";
    return (is_i32_expr(kc, c->lhs_e) || is_i32_expr(kc, c->rhs_e)) ? "i32" : "u32";
}

static sk_vlp try_eval_bin_early(sk_kcp kc, sk_cstr op, sk_cexp lhs_e, sk_cexp rhs_e,
    sk_vlp hint)
{
    if (cmp_op_code(op) != 0u) {
        sk_vlp d = DST01(kc, "u32", hint);
        emit_sel_i(kc, VR0(d), ISA_RZ, 1u, eval_cmp_expr(kc, lhs_e, rhs_e, op, 1u + (kc->ifconv_pred++ % 6u)), 1);
        return d;
    }
    if (skl2_streq(op, "&&") || skl2_streq(op, "||"))
        {
            sk_cstr in_op_ = op;
            int32_t is_and = skl2_streq(in_op_, "&&");
            sk_vlp d = DST01(kc, "u32", hint);
            if (!expr_has_load(kc, rhs_e)) {
                Skl2Expr bin_e = { .kind = EXPR_BIN, .op = in_op_, .a = (sk_exp)lhs_e, .b = (sk_exp)rhs_e };
                emit_cond_sel(kc, &bin_e, d->regs, 1u, 1, NULL, 1u, 1, NULL, 0u);
                return d;
            }
            sk_cstr lbl_short = new_label(kc, "SC_VAL_SHORT"), lbl_end = new_label(kc, "SC_VAL_END"), lbl_reconv = NULL;
            uint32_t bar = 0u;
            int32_t rwu = expr_is_warp_uniform(kc, lhs_e), wu = rwu || kc->single_lane_depth > 0u,
                wd = expr_is_warp_divergent_id(kc, lhs_e);
            if (!wu)
                begin_bssy(kc, lbl_end, &bar, &lbl_reconv);
            emit_branch_cond(kc, lhs_e, lbl_short, !is_and);
            kc->div_depth += !rwu;
            kc->wdiv_depth += wd;
            push_temps(kc);
            emit_sel_i(kc, VR0(d), ISA_RZ, 1u, eval_cond(kc, rhs_e, 1u), 1);
            pop_temps(kc, d);
            kc->wdiv_depth -= wd;
            kc->div_depth -= !rwu;
            EBRA0(kc, lbl_end, ISA_PT);
            emit_label(kc, lbl_short);
            emit_mov_i(kc, VR0(d), is_and ? 0u : 1u);
            if (!wu)
                end_bssy(kc, lbl_end, bar, lbl_reconv);
            else
                emit_label(kc, lbl_end);
            return d;
        }
    return try_eval_bin_mul_wide(kc, op, lhs_e, rhs_e, hint);
}

static sk_vlp eval_word_bin_tail(sk_kcp kc, sk_cstr op, BinPrepCtx *c)
{
    sk_vlp lhs_ = c->lhs;
    int32_t is_sh = skl2_streq(op, "<<") || skl2_streq(op, ">>");
    sk_cstr res_t = pick_u32_bin_type(kc, c, is_sh);
    if (c->has_rc) {
        sk_vlp folded = try_fold_word_const(kc, op, lhs_, res_t, c);
        if (folded)
            return folded;
    }
    if (is_sh)
        return eval_u32_shift_bin(kc, op, lhs_, res_t, c);
    sk_vlp d = DST01(kc, res_t, c->hint);
    if (skl2_streq(op, "+") || skl2_streq(op, "-") || skl2_streq(op, "*")) {
        emit_word_add_mul(kc, op, d, c);
        return d;
    }
    if (c->lut) {
        uint32_t imm = SK_U32((uint64_t)c->rc.ival & 0xFFFFFFFFu);
        if (c->has_rc)
            emit_lop3_i(kc, VR0(d), VR0(lhs_), imm, c->lut, PIPE_GEN);
        else
            emit_lop3_r(kc, VR0(d), VR0(lhs_), VR0(c->rhs_eval), ISA_RZ, c->lut);
        return d;
    }
    if (skl2_streq(op, "/")) {
        KC_FAIL(kc, "E_INT_DIV",
            "runtime integer division is not supported; use bit shifts or f32");
    }
    KC_FAIL(kc, "E_UNSUPPORTED_OP", "unsupported integer op '%s'", op);
    return NULL;
}

static sk_vlp eval_bin(sk_kcp kc, sk_cstr op, sk_cexp lhs_e, sk_cexp rhs_e, sk_vlp hint)
{
    sk_vlp early = try_eval_bin_early(kc, op, lhs_e, rhs_e, hint);
    if (early)
        return early;
    BinPrepCtx c = { lhs_e, rhs_e, NULL, NULL, hint, {0}, {0}, 0, 0, bit_lut(op) };
    c.has_lc = try_val_num(kc, lhs_e, &c.lc);
    c.has_rc = try_val_num(kc, rhs_e, &c.rc);
    if (c.has_lc && !c.has_rc) {
        early = try_prep_const_lhs(kc, op, &c);
        if (early)
            return early;
    }
    if (!c.lhs)
        c.lhs = EV0(kc, lhs_e);
    if (SK_VTF32(c.lhs))
        return eval_bin_f32(kc, op, c.lhs, rhs_e, c.rhs_eval, c.has_rc, &c.rc, hint);
    if (c.has_rc)
        check_f32_const_mix(kc, c.lhs->vtype, &c.rc, op);
    if (!SK_VTU64(c.lhs) && !c.has_rc && !c.rhs_eval) {
        c.rhs_eval = EV0(kc, rhs_e);
        if (SK_VTF32(c.rhs_eval))
            KC_FAIL(kc, "E_TYPE",
                "mixed %s and f32 with operator '%s'", c.lhs->vtype, op);
    }
    int32_t rhs_wide = (c.has_rc && is_wide_int(&c.rc))
        || (c.rhs_eval != NULL && SK_VTU64(c.rhs_eval));
    if (SK_VTU64(c.lhs) || rhs_wide)
        return eval_bin_u64(kc, op, c.lhs, rhs_e, c.rhs_eval, c.has_rc, &c.rc, c.lut, hint);
    return eval_word_bin_tail(kc, op, &c);
}

static double meta_as_f64(sk_cmvp mv)
{
    return mv->kind == META_FLOAT ? mv->fval : (double)mv->ival;
}

static void emit_fma_into(sk_kcp kc, sk_cexpp args, sk_vlp dst, int32_t allow_zero_c)
{
    int32_t prev_cs = kc->ctx_sgn;
    kc->ctx_sgn = -1;
    sk_cexp ea = args[0], eb = args[1];
    Skl2MetaVal ac, bc, cc;
    int32_t has_bc = try_val_num(kc, eb, &bc);
    if (!has_bc && try_val_num(kc, ea, &ac)) {
        sk_cexp t = ea;
        ea = eb;
        eb = t;
        bc = ac;
        has_bc = 1;
    }
    sk_vlp a = EV0(kc, ea);
    if (allow_zero_c && try_val_num(kc, args[2], &cc) && isa_f32_bits(meta_as_f64(&cc)) == 0u) {
        if (has_bc)
            emit_fp_i(kc, OP_FMUL_I, VR0(dst), VR0(a), meta_as_f64(&bc), ISA_RZ, 0, PIPE_FP32);
        else
            emit_r2(kc, OP_FMUL_R, VR0(dst), VR0(a), EV0(kc, eb)->regs[0], 0, PIPE_FP32);
        kc->ctx_sgn = prev_cs;
        return;
    }
    sk_vlp c = eval_expr(kc, args[2], NULL);
    if (has_bc)
        emit_fp_i(kc, OP_FFMA_I, VR0(dst), VR0(a), meta_as_f64(&bc), VR0(c), 0, PIPE_FP32);
    else
        emit_r3(kc, OP_FFMA_R, VR0(dst), VR0(a), EV0(kc, eb)->regs[0], VR0(c), 0, PIPE_FP32);
    kc->ctx_sgn = prev_cs;
}

static sk_vlp eval_ptr_add_const(sk_kcp kc, sk_vlp base, uint64_t ubo, sk_vlp hint)
{
    if (!ubo)
        return base;
    sk_vlp d = (hint != NULL && SK_VTU64(hint)) ? hint : alloc_val_war(kc, "u64", 1);
    if (ubo > 0xFFFFFFFFull) {
        emit_iadd64(kc, d, base, const_u64(kc, (int64_t)ubo), 0);
        return d;
    }
    uint32_t tmp = TMP_U32(kc);
    emit_mov_i(kc, tmp, 1u);
    emit_imad_wide(kc, d, tmp, (uint32_t)ubo, 1, base);
    return d;
}

typedef struct {
    Val *base, *hint;
    const Skl2Expr *idx_e, *str_e;
    int32_t has_sc;
    sk_cmvp sc;
} PtrAddReq;
typedef const PtrAddReq *sk_cptraddreq_p;

static sk_vlp eval_ptr_add_req(sk_kcp kc, sk_cptraddreq_p r);

static sk_vlp try_ptr_add_shl_idx(sk_kcp kc, sk_cptraddreq_p r)
{
    sk_cexp idx_e_ = r->idx_e;
    Skl2MetaVal shc;
    if (idx_e_->kind != EXPR_BIN || !E_OPEQ(idx_e_, "<<") || !try_val_int(kc, idx_e_->b, &shc))
        return NULL;
    if (!(!shc.is_u64 && shc.ival >= 0 && shc.ival < 31)
        || (uint64_t)r->sc->ival > (0x7FFFFFFFull >> (uint32_t)shc.ival))
        return NULL;
    if (!expr_known_u64(kc, idx_e_->a))
        return NULL;
    Skl2MetaVal nsc = *r->sc;
    nsc.ival = ((int64_t)((uint64_t)r->sc->ival << (uint32_t)shc.ival));
    PtrAddReq sub = { r->base, r->hint, idx_e_->a, r->str_e, 1, &nsc };
    return eval_ptr_add_req(kc, &sub);
}

static sk_vlp try_ptr_add_pos_stride(sk_kcp kc, sk_cptraddreq_p r)
{
    sk_vlp hint_ = r->hint;
    sk_cexp idx_e_ = r->idx_e;
    sk_cmvp sc_ = r->sc;
    sk_cexp mw0 = NULL, mw1 = NULL;
    sk_vlp shl_v = try_ptr_add_shl_idx(kc, r);
    if (shl_v)
        return shl_v;
    if (unpack_mul_wide(kc, idx_e_, &mw0, &mw1))
        return try_eval_mul_wide_pair(kc, mw0, mw1, (uint64_t)sc_->ival, r->base, hint_);
    if (idx_e_->kind != EXPR_BIN || !E_OPEQ(idx_e_, "+"))
        return NULL;
    int32_t lm = unpack_mul_wide(kc, idx_e_->a, &mw0, &mw1);
    if (!lm && !unpack_mul_wide(kc, idx_e_->b, &mw0, &mw1))
        return NULL;
    sk_cexp mw = lm ? idx_e_->a : idx_e_->b, oe = lm ? idx_e_->b : idx_e_->a;
    Skl2MetaVal oc;
    if (try_val_int(kc, oe, &oc)) {
        sk_vlp b1 = try_eval_mul_wide_pair(kc, mw0, mw1, (uint64_t)sc_->ival, r->base, NULL);
        if (b1)
            return eval_ptr_add_const(kc, b1, (uint64_t)oc.ival * (uint64_t)sc_->ival, hint_);
        return NULL;
    }
    PtrAddReq s1 = { r->base, NULL, oe, r->str_e, 1, sc_ };
    sk_vlp b1 = eval_ptr_add_req(kc, &s1),
        res = try_eval_mul_wide_pair(kc, mw0, mw1, (uint64_t)sc_->ival, b1, hint_);
    if (res)
        return res;
    PtrAddReq s2 = { b1, hint_, mw, r->str_e, 1, sc_ };
    return eval_ptr_add_req(kc, &s2);
}

static sk_vlp eval_ptr_idx_expr(sk_kcp kc, sk_cexp idx_e)
{
    if (idx_e->kind == EXPR_CALL && SK_SVEQ(idx_e, "u32_to_u64") && idx_e->arg_count == 1u) {
        sk_vlp in = EV0(kc, EA0(idx_e));
        int32_t u32_ok = in->nregs == 1u && !SK_VTI32(in) && !SK_VTF32(in);
        return u32_ok ? in : as_u64(kc, in);
    }
    return EV0(kc, idx_e);
}

static int32_t ptr_needs_wide_mul(sk_cptraddreq_p r, sk_cvlp idx_v, sk_cvlp str_v)
{
    if (SK_VTU64(idx_v) || SK_VTI32(idx_v))
        return 1;
    if (str_v && (SK_VTU64(str_v) || SK_VTI32(str_v)))
        return 1;
    return r->has_sc && (r->sc->is_u64 || r->sc->ival < 0 || r->sc->ival > 0xFFFFFFFFll);
}

static sk_vlp emit_ptr_wide_mul(sk_kcp kc, sk_cptraddreq_p r, sk_vlp idx_v, sk_vlp str_v, sk_vlp d)
{
    sk_vlp i64 = as_u64(kc, idx_v);
    if (r->has_sc && !r->sc->is_u64 && r->sc->ival == 2) {
        sk_vlp t = VR0(d) != VR0(i64) ? d : alloc_val_war(kc, "u64", 1);
        emit_iadd64(kc, t, r->base, i64, 0);
        emit_iadd64(kc, d, t, i64, 0);
        return d;
    }
    emit_iadd64(kc, d, r->base, emit_mul_u64(kc, i64, str_v, r->has_sc, r->has_sc ? r->sc->ival : 0, NULL), 0);
    return d;
}

static sk_vlp eval_ptr_add_req(sk_kcp kc, sk_cptraddreq_p r)
{
    sk_vlp hint_ = r->hint;
    int32_t has_sc_ = r->has_sc;
    Skl2MetaVal ic;
    if (has_sc_ && try_val_int(kc, r->idx_e, &ic))
        return eval_ptr_add_const(kc, r->base, (uint64_t)ic.ival * (uint64_t)r->sc->ival, hint_);
    if (has_sc_ && !r->sc->ival)
        return r->base;
    if (has_sc_ && !r->sc->is_u64 && r->sc->ival > 0) {
        sk_vlp fast = try_ptr_add_pos_stride(kc, r);
        if (fast)
            return fast;
    }
    sk_vlp idx_v = eval_ptr_idx_expr(kc, r->idx_e), str_v = has_sc_ ? NULL : EV0(kc, r->str_e);
    if (SK_VTF32(idx_v) || (str_v && SK_VTF32(str_v)))
        KC_FAIL(kc, "E_TYPE", "ptr_add expects integer index and stride");
    sk_vlp d = (hint_ != NULL && SK_VTU64(hint_)) ? hint_ : alloc_val_war(kc, "u64", 1);
    if (ptr_needs_wide_mul(r, idx_v, str_v))
        return emit_ptr_wide_mul(kc, r, idx_v, str_v, d);
    emit_imad_wide(kc, d, VR0(idx_v), has_sc_ ? (uint32_t)r->sc->ival : VR0(str_v), has_sc_, r->base);
    return d;
}
#define eval_ptr_add_idx(kc, bs, ie, se, hs, sc, hn) \
    eval_ptr_add_req(kc, &(PtrAddReq){ (bs), hn, ie, se, hs, (sc) })


