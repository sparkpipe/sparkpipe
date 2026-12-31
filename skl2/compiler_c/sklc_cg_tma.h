#pragma once


static uint32_t meta_word_bits(sk_cmvp mv, int32_t as_f32)
{
    if (as_f32)
        return isa_f32_bits(mv->fval);
    return SK_U32((uint64_t)mv->ival & 0xFFFFFFFFu);
}

static int32_t is_neg_signed_meta(sk_cmvp mv)
{
    return mv->kind == META_INT && !mv->explicit_u && mv->ival < 0;
}

static sk_vlp eval_tern_tconst(sk_kcp kc, sk_cexp e, sk_cmvp tc, int32_t has_fc, sk_vlp hint)
{
    sk_vlp fv = EV0(kc, e->c);
    check_f32_const_mix(kc, fv->vtype, tc, "ternary");
    if (!SK_VTU64(fv) && fv->nregs == 1u) {
        sk_cstr rt = fv->vtype;
        if (has_fc && VR0(fv) == ISA_RZ && tc->kind == META_FLOAT)
            rt = "f32";
        else if (!SK_VTF32(fv) && (is_i32_expr(kc, e->b) || is_neg_signed_meta(tc)))
            rt = "i32";
        sk_vlp d = DST00(kc, rt, hint);
        emit_cond_sel(kc, e->a, d->regs, 1u, 1, NULL, meta_word_bits(tc, SK_ISF32(rt)), 0, fv->regs, 0u);
        return d;
    }
    sk_vlp tv = tc->kind == META_FLOAT ? EV0(kc, e->b) : const_u64(kc, tc->ival),
        d = DST00(kc, "u64", hint);
    fv = as_u64(kc, fv);
    emit_cond_sel(kc, e->a, d->regs, d->nregs, 0, tv->regs, 0u, 0, fv->regs, 0u);
    return d;
}

static sk_vlp emit_tern_reg_pair(sk_kcp kc, sk_cexp cond, sk_vlp tv, sk_vlp fv, sk_vlp hint)
{
    if ((SK_VTF32(tv)) != (SK_VTF32(fv)))
        KC_FAIL(kc, "E_TYPE", "ternary branches mix %s and %s", tv->vtype, fv->vtype);
    sk_vlp d = NULL;
    if (SK_VTU64(tv) || SK_VTU64(fv)) {
        tv = as_u64(kc, tv);
        fv = as_u64(kc, fv);
        d = DST00(kc, "u64", hint);
    }
    else
        d = dst_for(kc, SK_VTI32(tv) || SK_VTI32(fv) ? "i32" : tv->vtype, hint, 0, 0);
    emit_cond_sel(kc, cond, d->regs, d->nregs, 0, tv->regs, 0u, 0, fv->regs, 0u);
    return d;
}

static sk_vlp eval_ternary(sk_kcp kc, sk_cexp e, sk_vlp hint)
{
    Skl2MetaVal cv, tc, fc;
    int32_t fold_c = skl2_try_eval_meta(kc->a, e->a, &kc->consts, &cv);
    if (!fold_c && try_val_num(kc, e->a, &cv))
        fold_c = expr_is_fast_alu(kc, e->b) && expr_is_fast_alu(kc, e->c);
    if (fold_c)
        return eval_expr(kc, meta_truthy(&cv) ? e->b : e->c, hint);
    int32_t has_tc = try_val_num(kc, e->b, &tc), has_fc = try_val_num(kc, e->c, &fc),
        fc_zero = !has_fc || (!is_wide_int(&fc) && meta_word_bits(&fc, fc.kind == META_FLOAT) == 0u);
    if (has_tc && !is_wide_int(&tc) && fc_zero)
        return eval_tern_tconst(kc, e, &tc, has_fc, hint);
    sk_vlp tv = EV0(kc, e->b);
    if (has_fc)
        check_f32_const_mix(kc, tv->vtype, &fc, "ternary");
    int32_t fc64 = has_fc && is_wide_int(&fc);
    if (has_fc && !fc64 && !SK_VTU64(tv) && tv->nregs == 1u) {
        int32_t to_i = !SK_VTF32(tv) && (is_i32_expr(kc, e->c) || is_neg_signed_meta(&fc));
        sk_cstr rt = to_i ? "i32" : tv->vtype;
        sk_vlp d = DST00(kc, rt, hint);
        emit_cond_sel(kc, e->a, d->regs, 1u, 0, tv->regs, 0u, 1, NULL, meta_word_bits(&fc, SK_ISF32(rt)));
        return d;
    }
    sk_vlp fv = (has_fc && (SK_VTU64(tv) || fc64)) ? const_u64(kc, fc.ival) : EV0(kc, e->c);
    return emit_tern_reg_pair(kc, e->a, tv, fv, hint);
}

static int32_t is_zero_var_val(sk_cvlp v)
{
    if (v->nregs != 1u || !v->has_cval)
        return 0;
    if (SK_VTF32(v))
        return v->cval.kind == META_FLOAT && isa_f32_bits(v->cval.fval) == 0u;
    return v->cval.kind == META_INT && !v->cval.ival;
}

static sk_vlp eval_const_meta_val(sk_kcp kc, sk_cmvp cval, sk_vlp hint)
{
    if (cval->kind == META_FLOAT) {
        uint32_t fb = isa_f32_bits(cval->fval);
        if (!hint && !fb)
            return make_typed_rz(kc, "f32");
        sk_vlp d = DST00(kc, "f32", hint);
        emit_mov_i(kc, VR0(d), fb);
        return d;
    }
    int32_t need64 = (hint && SK_VTU64(hint)) || is_wide_int(cval);
    uint32_t lo = SK_U32((uint64_t)cval->ival & 0xFFFFFFFFu);
    if (!need64 && !hint && !lo)
        return make_typed_rz(kc, "u32");
    sk_vlp d = need64 ? DST00(kc, "u64", hint) : DST01(kc, "u32", hint);
    emit_mov_i(kc, VR0(d), lo);
    if (d->nregs == 2u)
        emit_mov_i(kc, VR1(d), SK_U32(((uint64_t)cval->ival >> 32u) & 0xFFFFFFFFu));
    return d;
}

static sk_vlp eval_unary_val(sk_kcp kc, sk_cexp e, sk_vlp hint)
{
    sk_vlp v = EV0(kc, e->a), d = DST00(kc, v->vtype, hint);
    if (E_OPEQ(e, "-")) {
        if (SK_VTF32(v))
            emit_lop3_i(kc, VR0(d), VR0(v), 0x80000000u, 0x3Cu, PIPE_GEN);
        else if (SK_VTU64(v))
            emit_iadd64(kc, d, NULL, v, 2);
        else
            emit_r3(kc, OP_IADD3_R, VR0(d), ISA_RZ, VR0(v), ISA_RZ, 2, PIPE_GEN);
        return d;
    }
    if (E_OPEQ(e, "~")) {
        if (SK_VTF32(v))
            KC_FAIL(kc, "E_TYPE", "bitwise '~' cannot be applied to f32");
        for (uint8_t i = 0u; i < d->nregs; ++i)
            emit_lop3_i(kc, d->regs[i], v->regs[i], 0u, 0x0Fu, PIPE_GEN);
        return d;
    }
    KC_FAIL(kc, "E_UNSUPPORTED_OP", "unsupported runtime unary op '%s'", e->op);
    return NULL;
}

static sk_vlp try_eval_ident_fast(sk_kcp kc, sk_cstr name, sk_vlp hint)
{
    sk_vlp v = lookup_var(kc, name);
    if (v) {
        if (v->unset_mask)
            fail_uninit(kc, name);
        if (!hint && is_zero_var_val(v))
            return make_typed_rz(kc, v->vtype);
        return v->is_ureg ? materialize_ureg(kc, v, hint) : v;
    }
    if (SK_MH(kc->param_offsets, name))
        return get_param(kc, name, hint);
    return NULL;
}


static sk_vlp eval_field_expr(sk_kcp kc, sk_cexp e, sk_vlp hint)
{
    sk_vlp base = e->a->kind == EXPR_IDENT ? lookup_var(kc, e->a->sval) : NULL;
    int32_t is_var = base != NULL;
    if (!is_var)
        base = EV0(kc, e->a);
    uint32_t idx = vec_idx(kc, base, e->kind == EXPR_FIELD, e->sval, e->b);
    if (is_var && (base->unset_mask & SK_U8(1u << idx)) != 0u)
        fail_uninit(kc, e->a->sval);
    sk_vlp lv = make_lane_val(kc, base, idx);
    return lv->is_ureg ? materialize_ureg(kc, lv, hint) : lv;
}

static sk_vlp eval_expr(sk_kcp kc, sk_cexp e, sk_vlp hint)
{
    if (e->kind == EXPR_IDENT) {
        sk_vlp iv = try_eval_ident_fast(kc, e->sval, hint);
        if (iv)
            return iv;
    }
    Skl2MetaVal cval;
    if (try_val_num(kc, e, &cval))
        return eval_const_meta_val(kc, &cval, hint);
    switch (e->kind) {
    case EXPR_IDENT:
        check_undef(kc, e->sval);
        return NULL;
    case EXPR_INDEX:
    case EXPR_FIELD:
        return eval_field_expr(kc, e, hint);
    case EXPR_TERNARY:
        return eval_ternary(kc, e, hint);
    case EXPR_UN:
        return eval_unary_val(kc, e, hint);
    case EXPR_BIN:
        return eval_bin(kc, e->op, e->a, e->b, hint);
    case EXPR_CALL: {
        int32_t prev_cs = kc->ctx_sgn;
        kc->ctx_sgn = -1;
        sk_vlp r = eval_call_inner(kc, e->sval, e->args, e->arg_count, hint);
        kc->ctx_sgn = prev_cs;
        return r;
    }
    default:
        KC_FAIL(kc, "E_UNSUPPORTED_OP", "unsupported expr kind");
        return NULL;
    }
}

static sk_vlp eval_into_ureg(sk_kcp kc, sk_cexp e, sk_vlp dst)
{
    Skl2MetaVal uc;
    if (try_val_num(kc, e, &uc))
        check_f32_const_mix(kc, dst->vtype, &uc, "assignment");
    if (is_f32_expr(kc, e) || (dst->nregs == 1u && is_u64_expr(kc, e)))
        KC_FAIL(kc, "E_TYPE", "cannot assign incompatible value to %s ureg", dst->vtype);
    if (dst->nregs == 2u)
        eval_ureg_wide(kc, e, dst->urs[0], dst->urs[1]);
    else
        eval_ureg_word(kc, e, dst->urs[0]);
    return dst;
}

static void copy_into_dst_regs(sk_kcp kc, sk_vlp dst, sk_cvlp val)
{
    uint8_t nregs_ = dst->nregs;
    int32_t same = val->nregs == nregs_;
    for (uint8_t i = 0u; same && i < nregs_; ++i) {
        if (val->regs[i] != dst->regs[i])
            same = 0;
    }
    if (same)
        return;
    for (uint8_t i = 0u; i < (val->nregs < nregs_ ? val->nregs : nregs_); ++i)
        emit_mov_lane(kc, dst->regs[i], val->regs[i]);
    if (nregs_ == 2u && val->nregs == 1u) {
        if (SK_VTI32(val) && VR0(val) != ISA_RZ)
            emit_shf_r_i(kc, VR1(dst), 31u, VR0(val), 1);
        else
            emit_mov_i(kc, VR1(dst), 0u);
    }
}

static sk_vlp eval_into(sk_kcp kc, sk_cexp e, sk_vlp dst)
{
    if (dst->is_ureg)
        return eval_into_ureg(kc, e, dst);
    if (e->kind == EXPR_CALL && find_load_spec(e->sval) != NULL) {
        check_arity(kc, e->sval, e->arg_count);
        emit_load_call(kc, e->sval, e->args, dst, -1, 0u);
        return dst;
    }
    if (e->kind == EXPR_CALL && SK_SVEQ(e, "fma")) {
        check_arity(kc, "fma", e->arg_count);
        emit_fma_into(kc, e->args, dst, 1);
        return dst;
    }
    Skl2MetaVal cval;
    if (try_val_num(kc, e, &cval))
        check_f32_const_mix(kc, dst->vtype, &cval, "assignment");
    sk_vlp val = eval_expr(kc, e, dst);
    int32_t widened = SK_VTU64(dst) && val->nregs == 1u && !SK_VTF32(val);
    int32_t fp_mis = dst->nregs == 1u && val->nregs == 1u
        && (SK_VTF32(dst)) != SK_VTF32(val);
    if ((val->nregs != dst->nregs && !widened) || fp_mis)
        KC_FAIL(kc, "E_TYPE", "cannot assign %s value to %s", val->vtype, dst->vtype);
    copy_into_dst_regs(kc, dst, val);
    return dst;
}

static void set_lvalue_out(Val **out_root, sk_vlp root, sk_i32p out_lane, int32_t lane)
{
    if (out_root)
        *out_root = root;
    if (out_lane)
        *out_lane = lane;
}

static sk_vlp eval_lvalue(sk_kcp kc, sk_cexp e, Val **out_root, sk_i32p out_lane)
{
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        if (v) {
            set_lvalue_out(out_root, v, out_lane, -1);
            return v;
        }
        if (SK_MH(kc->param_offsets, e->sval))
            KC_FAIL(kc, "E_ASSIGN_PARAM",
                "cannot assign to kernel parameter '%s'", e->sval);
        check_undef(kc, e->sval);
    }
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) {
        Val *root = NULL, *base = eval_lvalue(kc, e->a, &root, NULL);
        uint32_t idx = vec_idx(kc, base, e->kind == EXPR_FIELD, e->sval, e->b);
        set_lvalue_out(out_root, root, out_lane, (int32_t)idx);
        return make_lane_val(kc, base, idx);
    }
    KC_FAIL(kc, "E_SYNTAX", "invalid lvalue");
    return NULL;
}

typedef struct AssignProv {
    int32_t wu, wd, ln, ti, wi;
    uint32_t wm, sm, ws, mx;
} AssignProv;

static void set_full_assign_prov(sk_vlp root, const AssignProv *p)
{
    int32_t u32_r = SK_VTU32(root);
    root->is_wuni = SK_U8((p->wu || p->wm == ~0u) ? 1u : 0u);
    root->wuni_mask = root->is_wuni ? ~0u : p->wm;
    root->is_lane = SK_U8(p->ln ? 1u : 0u);
    root->is_wdiv = SK_U8(p->wd ? 1u : 0u);
    root->is_tidx = SK_U8(u32_r && p->ti);
    root->is_wid = SK_U8(u32_r && p->wi);
    root->wslice_s = u32_r ? p->ws : 0u;
    root->tlin_s = 0u;
    root->tlin_sh = 0u;
    root->inv_max = u32_r ? ~p->mx : 0u;
    root->smem_sym = (uint8_t)p->sm;
}

static void update_assigned_root(sk_kcp kc, sk_vlp root, int32_t lane, sk_cstr op, const AssignProv *p)
{
    root->ver = ++kc->val_ver;
    root->has_cval = 0u;
    root->pp_id = 0u;
    root->pp_src = 0u;
    root->xtid_base = NULL;
    root->unset_mask = lane >= 0 ? SK_U8(root->unset_mask & ~(1u << (uint32_t)lane)) : 0u;
    if (lane < 0 && skl2_streq(op, "=")) {
        set_full_assign_prov(root, p);
        return;
    }
    if (!p->wu && p->wm != ~0u) {
        root->is_wuni = 0u;
        root->wuni_mask = p->wm;
    }
    root->is_tidx = 0u;
    root->is_lane = 0u;
    root->is_wid = 0u;
    root->wslice_s = 0u;
    root->tlin_s = 0u;
    root->inv_max = 0u;
    root->tlin_sh = 0u;
    if (p->wd)
        root->is_wdiv = 1u;
    if (root->smem_sym != p->sm)
        root->smem_sym = 0u;
}

static void compile_assign(sk_kcp kc, sk_cstr op, sk_cexp lhs, sk_cexp rhs)
{
    sk_vlp root = NULL;
    int32_t lane = -1;
    sk_vlp dst = eval_lvalue(kc, lhs, &root, &lane);
    Skl2Expr bin = {0};
    char bop[2] = { op[0], '\0' };
    sk_cexp fr = rhs;
    if (!skl2_streq(op, "=")) {
        bin.kind = EXPR_BIN;
        bin.op = skl2_arena_strdup(kc->a, bop);
        bin.a = (sk_exp)lhs;
        bin.b = (sk_exp)rhs;
        fr = &bin;
    }
    int32_t in_div = kc->div_depth > 0u, in_wd = in_div || kc->wdiv_depth > 0u;
    AssignProv p;
    p.wu = !in_div && expr_is_warp_uniform(kc, fr);
    p.wd = in_wd || expr_is_warp_divergent_id(kc, fr);
    p.ln = !in_wd && !p.wd && expr_is_lane_id(kc, fr);
    uint32_t keep_m = (root && lane < 0 && lhs->kind == EXPR_IDENT) ? expr_keep_bits(kc, lhs->sval, fr) : 0u;
    int32_t ok_wm = root != NULL && lane < 0 && root->nregs == 1u && !SK_VTF32(root);
    uint32_t e_wm = in_div ? 0u : expr_wuni_mask(kc, fr);
    p.wm = ok_wm ? (e_wm | (val_wuni_m(root) & keep_m)) : 0u;
    p.sm = expr_smem_sym(kc, fr);
    p.ws = !in_div ? expr_wslice_stride(kc, fr) : 0u;
    p.mx = expr_max_u32(kc, fr);
    p.ti = !in_div && expr_is_tidx(kc, fr);
    p.wi = !in_div && expr_is_wid(kc, fr);
    int32_t prev_cs = kc->ctx_sgn, ns = SK_VTU32(dst) ? 0 : -1;
    kc->ctx_sgn = SK_VTI32(dst) ? 1 : ns;
    eval_into(kc, fr, dst);
    kc->ctx_sgn = prev_cs;
    if (root)
        update_assigned_root(kc, root, lane, op, &p);
}

static void clear_mut_wuni(sk_kcp kc, const sk_mpp mut, sk_cstr skip)
{
    for (size_t i = 0u; i < mut->len; ++i) {
        if (skip && skl2_streq(mut->order[i], skip))
            continue;
        sk_vlp v = lookup_var(kc, mut->order[i]);
        if (!v)
            continue;
        v->ver = ++kc->val_ver;
        v->has_cval = 0u;
        v->pp_id = 0u;
        v->pp_src = 0u;
        v->xtid_base = NULL;
        v->is_wuni = 0u;
        v->is_tidx = 0u;
        v->is_lane = 0u;
        v->is_wid = 0u;
        v->wslice_s = 0u;
        v->tlin_s = 0u;
        v->inv_max = 0u;
        v->wuni_mask = 0u;
        v->tlin_sh = 0u;
        v->is_wdiv = 1u;
    }
}

static uint32_t for_iv_inv_max(sk_kcp kc, sk_cstp st, int32_t iv_clean)
{
    Skl2MetaVal sc, lc;
    if (!iv_clean || !SK_VTU32(st) || !E_OPEQ(st->step, "+="))
        return 0u;
    if (!try_val_int(kc, st->step->e2, &sc) || sc.ival <= 0)
        return 0u;
    if (!st->e2 || st->e2->kind != EXPR_BIN)
        return 0u;
    int32_t is_lt = E_OPEQ(st->e2, "<") || E_OPEQ(st->e2, "<=");
    if (!is_lt || st->e2->a->kind != EXPR_IDENT || !SK_SVEQ(st->e2->a, st->name))
        return 0u;
    if (!try_val_int(kc, st->e2->b, &lc) || lc.is_u64 || lc.ival <= 0 || lc.ival > 0x7FFFFFFFll)
        return 0u;
    return ~((uint32_t)lc.ival - (st->e2->op[1] == '=' ? 0u : 1u));
}

typedef struct LoopUniScan {
    int32_t in_div, in_wdiv;
    sk_i32p ldiv, lwdiv, rdiv, rwdiv, chg;
} LoopUniScan;
typedef const LoopUniScan *sk_cloopuniscan_p;

static void scan_loop_uni_ctx(sk_kcp kc, sk_cslp sl, sk_cloopuniscan_p s);

static void apply_scan_val_join(sk_vlp v, uint32_t nwm, int32_t wd, uint32_t ni, sk_i32p chg)
{
    if (nwm != val_wuni_m(v)) {
        v->is_wuni = SK_U8(nwm == ~0u);
        v->wuni_mask = nwm;
        *chg = 1;
    }
    if (wd && !v->is_wdiv) {
        v->is_wdiv = 1u;
        v->is_lane = 0u;
        *chg = 1;
    }
    if (ni < v->inv_max) {
        v->inv_max = ni;
        *chg = 1;
    }
}

static void scan_loop_decl(sk_kcp kc, sk_cstp st, sk_cloopuniscan_p s)
{
    sk_mpp sc_map = &kc->scopes[kc->scope_depth - 1u];
    sk_vlp dv = skl2_map_get(sc_map, st->name);
    if (!dv) {
        dv = KC_NEW(kc, Val);
        dv->vtype = st->vtype;
        dv->is_wuni = 1u;
        dv->is_lane = 1u;
        dv->wuni_mask = ~0u;
        dv->inv_max = ~0u;
        skl2_map_set(sc_map, st->name, dv);
    }
    if (!st->e1)
        return;
    int32_t flat = !s->in_div && !*s->ldiv;
    int32_t wu = flat && expr_is_warp_uniform(kc, st->e1);
    int32_t wd = s->in_wdiv || *s->lwdiv || expr_is_warp_divergent_id(kc, st->e1);
    uint32_t wm = (flat && !SK_VTF32(st)) ? expr_wuni_mask(kc, st->e1) : 0u,
        ni = SK_VTU32(st) ? ~expr_max_u32(kc, st->e1) : 0u;
    apply_scan_val_join(dv, val_wuni_m(dv) & (wu ? ~0u : wm), wd, ni, s->chg);
}

static void scan_loop_assign(sk_kcp kc, sk_cstp st, sk_cloopuniscan_p s)
{
    sk_cexp lhs = st->e1;
    while (lhs && (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD))
        lhs = lhs->a;
    sk_vlp tv = (lhs && lhs->kind == EXPR_IDENT) ? lookup_var(kc, lhs->sval) : NULL;
    if (!tv)
        return;
    int32_t cmpd = !E_OPEQ(st, "=") || lhs != st->e1;
    int32_t flat = !s->in_div && !*s->ldiv;
    int32_t wu = flat && expr_is_warp_uniform(kc, st->e2) && (!cmpd || expr_is_warp_uniform(kc, st->e1));
    int32_t wd = s->in_wdiv || *s->lwdiv || expr_is_warp_divergent_id(kc, st->e2);
    if (cmpd && expr_is_warp_divergent_id(kc, st->e1))
        wd = 1;
    uint32_t km = (!cmpd && lhs->kind == EXPR_IDENT) ? expr_keep_bits(kc, lhs->sval, st->e2) : 0u,
        e_wm = (flat && !cmpd) ? expr_wuni_mask(kc, st->e2) : 0u,
        wm = (tv->nregs == 1u && !SK_VTF32(tv)) ? (e_wm | (val_wuni_m(tv) & km)) : 0u,
        ni = (!cmpd && SK_VTU32(tv)) ? ~expr_max_u32(kc, st->e2) : 0u;
    apply_scan_val_join(tv, val_wuni_m(tv) & (wu ? ~0u : wm), wd, ni, s->chg);
}

static void scan_loop_iv_bind(sk_kcp kc, sk_cstp st, int32_t hd, int32_t hwd, sk_i32p chg)
{
    Skl2Map imut = {0};
    collect_assigned_stmts(&st->body, &imut);
    int32_t ok_st = st->step != NULL && st->step->kind == STMT_ASSIGN && st->step->e1->kind == EXPR_IDENT,
        ic = !SK_MH(imut, st->name) && ok_st && SK_SVEQ(st->step->e1, st->name);
    SK_MF(imut);
    sk_mpp sc_map = &kc->scopes[kc->scope_depth - 1u];
    sk_vlp iv = skl2_map_get(sc_map, st->name);
    if (!iv) {
        iv = KC_NEW(kc, Val);
        iv->vtype = st->vtype;
        iv->is_wuni = SK_U8(!hd);
        iv->is_wdiv = (uint8_t)hwd;
        iv->is_lane = SK_U8(!hwd);
        iv->inv_max = for_iv_inv_max(kc, st, ic);
        skl2_map_set(sc_map, st->name, iv);
        return;
    }
    if (hd && iv->is_wuni) {
        iv->is_wuni = 0u;
        *chg = 1;
    }
    if (hwd && !iv->is_wdiv) {
        iv->is_wdiv = 1u;
        iv->is_lane = 0u;
        *chg = 1;
    }
}

static void scan_loop_nested(sk_kcp kc, sk_cstp st, sk_cloopuniscan_p s)
{
    int32_t hd = s->in_div || *s->ldiv || (st->e1 && !expr_is_warp_uniform(kc, st->e1));
    int32_t hwd = s->in_wdiv || *s->lwdiv || (st->e1 && expr_is_warp_divergent_id(kc, st->e1));
    if (st->kind != STMT_WHILE && st->name)
        scan_loop_iv_bind(kc, st, hd, hwd, s->chg);
    if (st->e2 && !expr_is_warp_uniform(kc, st->e2))
        hd = 1;
    if (st->e2 && expr_is_warp_divergent_id(kc, st->e2))
        hwd = 1;
    int32_t idiv = hd, iwdiv = hwd;
    LoopUniScan sub = { idiv, iwdiv, &idiv, &iwdiv, s->rdiv, s->rwdiv, s->chg };
    scan_loop_uni_ctx(kc, &st->body, &sub);
    if (idiv != hd || iwdiv != hwd) {
        sub.in_div = idiv;
        sub.in_wdiv = iwdiv;
        scan_loop_uni_ctx(kc, &st->body, &sub);
    }
    if (st->step) {
        sk_stp sp = st->step;
        Skl2StmtList ssl = { &sp, 1u, 1u };
        sub.in_div = idiv;
        sub.in_wdiv = iwdiv;
        scan_loop_uni_ctx(kc, &ssl, &sub);
    }
}

static void scan_loop_if_unroll(sk_kcp kc, sk_cstp st, sk_cloopuniscan_p s)
{
    Skl2MetaVal cv;
    if (st->kind == STMT_UNROLL) {
        int32_t had = SK_MH(kc->consts, st->name);
        sk_vp old = SK_MG(kc->consts, st->name);
        Skl2MetaVal dm = { .kind = META_INT, .ival = 0 };
        SK_MS(kc->consts, st->name, &dm);
        scan_loop_uni_ctx(kc, &st->body, s);
        if (had)
            SK_MS(kc->consts, st->name, old);
        else
            skl2_map_del(&kc->consts, st->name);
        return;
    }
    if (try_val_num(kc, st->e1, &cv)) {
        scan_loop_uni_ctx(kc, meta_truthy(&cv) ? &st->body : &st->else_body, s);
        return;
    }
    LoopUniScan sub = *s;
    sub.in_div = s->in_div || !expr_is_warp_uniform(kc, st->e1);
    sub.in_wdiv = s->in_wdiv || expr_is_warp_divergent_id(kc, st->e1);
    scan_loop_uni_ctx(kc, &st->body, &sub);
    scan_loop_uni_ctx(kc, &st->else_body, &sub);
}

static void mark_flag_chg(int32_t cond, sk_i32p dst, sk_i32p chg)
{
    if (cond && !*dst) {
        *dst = 1;
        *chg = 1;
    }
}

static void scan_loop_uni_ctx(sk_kcp kc, sk_cslp sl, sk_cloopuniscan_p s)
{
    sk_i32p chg_ = s->chg;
    for (size_t i = 0u; i < sl->len; ++i) {
        sk_cstp st = sl->items[i];
        switch (st->kind) {
        case STMT_DECL:
            scan_loop_decl(kc, st, s);
            break;
        case STMT_ASSIGN:
            scan_loop_assign(kc, st, s);
            break;
        case STMT_RETURN:
            mark_flag_chg(s->in_div || *s->ldiv, s->rdiv, chg_);
            mark_flag_chg(s->in_wdiv || *s->lwdiv, s->rwdiv, chg_);
            break;
        case STMT_BREAK:
            mark_flag_chg(s->in_div, s->ldiv, chg_);
            mark_flag_chg(s->in_wdiv, s->lwdiv, chg_);
            break;
        case STMT_IF:
        case STMT_IF_CONSTEXPR:
        case STMT_UNROLL:
            scan_loop_if_unroll(kc, st, s);
            break;
        case STMT_FOR:
        case STMT_WHILE:
        case STMT_PIPELINE_FOR:
            scan_loop_nested(kc, st, s);
            break;
        default:
            break;
        }
    }
}

#define scan_loop_uni(kc, sl, id, iwd, ld, lwd, rd, rwd, ch) \
    scan_loop_uni_ctx(kc, sl, &(LoopUniScan){ (id), iwd, ld, lwd, rd, rwd, (ch) })

