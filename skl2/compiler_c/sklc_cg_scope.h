#pragma once

static sk_cstr const kF32Calls[] = {
    "u32_to_f32", "i32_to_f32", "u32_as_f32", "bf16_lo", "bf16_hi", "bf16_to_f32",
    "fabsf", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast",
    "silu", "maxf", "minf", "fma", "fmul_rz", "param_f32", "e4m3_to_f32", "ue4m3_to_f32",
    "ue8m0_to_f32", "warp_sum", "warp_max", "oct_sum", "oct_max", "quad_max", "quad_sum", "dyn_lds32_f32"
};


static int32_t is_f32_expr(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal mv;
    if (!e)
        return 0;
    if (e->kind == EXPR_FLOAT || (try_val_num(kc, e, &mv) && mv.kind == META_FLOAT))
        return 1;
    if (e->kind == EXPR_IDENT)
        {
            sk_vlp v = lookup_var(kc, (e->sval));
            if (v)
                return strncmp(v->vtype, "f32", sizeof("f32") - 1u) == 0;
            sk_pslp ps = SK_MG(kc->param_offsets, (e->sval));
            return ps != NULL && strncmp(ps->vtype, "f32", sizeof("f32") - 1u) == 0;
        }
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD || e->kind == EXPR_UN)
        return (e->kind != EXPR_UN || !E_OPEQ(e, "!")) && is_f32_expr(kc, e->a);
    if (e->kind == EXPR_TERNARY)
        return is_f32_expr(kc, e->b) || is_f32_expr(kc, e->c);
    if (e->kind == EXPR_BIN) {
        if (cmp_op_code(e->op) != 0u || E_OPEQ(e, "&&") || E_OPEQ(e, "||"))
            return 0;
        return is_f32_expr(kc, e->a) || is_f32_expr(kc, e->b);
    }
    return e->kind == EXPR_CALL && str_in(e->sval, kF32Calls, ARRAY_LEN(kF32Calls));
}

static int32_t expr_touches_ureg(sk_kcp kc, sk_cexp e)
{
    if (!e)
        return 0;
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        return v != NULL && v->is_ureg != 0u;
    }
    if (expr_touches_ureg(kc, e->a) || expr_touches_ureg(kc, e->b) || expr_touches_ureg(kc, e->c))
        return 1;
    for (size_t i = 0u; i < e->arg_count; ++i) {
        if (expr_touches_ureg(kc, e->args[i]))
            return 1;
    }
    return 0;
}

static Skl2Expr meta_leaf_expr(sk_cmvp mv)
{
    if (mv->kind == META_FLOAT) {
        Skl2Expr fe = { .kind = EXPR_FLOAT, .fval = mv->fval };
        return fe;
    }
    Skl2Expr ie = { .kind = EXPR_INT, .ival = mv->ival, .is_u64 = mv->is_u64, .explicit_u = mv->explicit_u };
    return ie;
}

static int32_t eval_meta_bin_vals(sk_arp a, sk_cstr op, sk_cmvp lv, sk_cmvp rv,
    sk_mvp mv)
{
    Skl2Expr le = meta_leaf_expr(lv);
    Skl2Expr re = meta_leaf_expr(rv);
    Skl2Expr be = { .kind = EXPR_BIN, .op = op, .a = &le, .b = &re };
    return skl2_try_eval_meta(a, &be, NULL, mv) && (mv->kind == META_INT || mv->kind == META_FLOAT);
}

static void set_meta_u32(sk_mvp mv, int64_t ival, uint8_t is_u64, uint8_t exp_u)
{
    memset(mv, 0, sizeof *mv);
    mv->kind = META_INT;
    mv->ival = ival;
    mv->is_u64 = is_u64;
    mv->explicit_u = exp_u;
}

static int32_t try_const_mul_wide(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    Skl2MetaVal a0, a1;
    if (!try_val_num(kc, EA0(e), &a0) || !try_val_num(kc, EA1(e), &a1))
        return 0;
    if (!is_u32_const(&a0) || !is_u32_const(&a1))
        return 0;
    set_meta_u32(mv, (int64_t)((uint64_t)(uint32_t)a0.ival * (uint64_t)(uint32_t)a1.ival), 1u, 1u);
    return 1;
}

static int32_t try_const_call_multi(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    if (SK_SVEQ(e, "smem_base") && e->arg_count == 1u && EA0(e)->kind == EXPR_IDENT) {
        if (!SK_MH(kc->smem, EA0(e)->sval))
            return 0;
        set_meta_u32(mv, (int64_t)smem_lookup(kc, EA0(e))->offset, 0u, 0u);
        return 1;
    }
    if (SK_SVEQ(e, "dyn_smem_base") && !e->arg_count) {
        kc->uses_dyn_smem = 1u;
        set_meta_u32(mv, (int64_t)((kc->smem_bytes + 15u) & ~15u), 0u, 0u);
        return 1;
    }
    if (SK_SVEQ(e, "warp_id") && !e->arg_count) {
        if (!kc->kdef->block || kc->kdef->block > 32u)
            return 0;
        set_meta_u32(mv, 0, 0u, 1u);
        return 1;
    }
    if (SK_SVEQ(e, "mul_wide_u32") && e->arg_count == 2u)
        return try_const_mul_wide(kc, e, mv);
    return 0;
}

static int32_t try_const_call_u32(sk_kcp kc, sk_cexp e, uint32_t x, sk_mvp mv)
{
    if (SK_SVEQ(e, "u32_to_u64") && !is_i32_expr(kc, EA0(e))) {
        set_meta_u32(mv, (int64_t)x, 1u, 1u);
        return 1;
    }
    if (SK_SVEQ(e, "u32_as_f32")) {
        float f = 0.0f;
        memcpy(&f, &x, sizeof f);
        mv->kind = META_FLOAT;
        mv->fval = (double)f;
        return 1;
    }
    if (SK_SVEQ(e, "u32_to_f32") && !is_i32_expr(kc, EA0(e))) {
        mv->kind = META_FLOAT;
        mv->fval = (double)(float)x;
        return 1;
    }
    if (SK_SVEQ(e, "ctz") && x) {
        set_meta_u32(mv, __builtin_ctz(x), 0u, 1u);
        return 1;
    }
    if (SK_SVEQ(e, "popc")) {
        set_meta_u32(mv, __builtin_popcount(x), 0u, 1u);
        return 1;
    }
    if (SK_SVEQ(e, "bswap32")) {
        set_meta_u32(mv, (int64_t)__builtin_bswap32(x), 0u, 1u);
        return 1;
    }
    return 0;
}

static int32_t try_val_call_const_inner(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    if (try_const_call_multi(kc, e, mv))
        return 1;
    if (e->arg_count != 1u)
        return 0;
    if (SK_SVEQ(e, "const_p2")) {
        Skl2MetaVal pv;
        int32_t ok = 0;
        if (try_val_num(kc, EA0(e), &pv) && pv.kind == META_INT && !is_wide_int(&pv)) {
            uint32_t px = (uint32_t)pv.ival;
            ok = px != 0u && (px & (px - 1u)) == 0u;
        }
        set_meta_u32(mv, ok ? 1 : 0, 0u, 1u);
        return 1;
    }
    Skl2MetaVal av;
    if (!try_val_num(kc, EA0(e), &av))
        return 0;
    memset(mv, 0, sizeof *mv);
    if (SK_SVEQ(e, "f32_as_u32") && av.kind == META_FLOAT) {
        set_meta_u32(mv, (int64_t)isa_f32_bits(av.fval), 0u, 1u);
        return 1;
    }
    if (av.kind != META_INT || is_wide_int(&av))
        return 0;
    return try_const_call_u32(kc, e, (uint32_t)av.ival, mv);
}


static int32_t is_neg_lit_expr(sk_cexp e)
{
    if (!e)
        return 0;
    if (e->kind == EXPR_INT && !e->is_u64 && e->ival < 0 && !e->sval)
        return 1;
    return e->kind == EXPR_UN && E_OPEQ(e, "-");
}

static int32_t eval_const_cmp_u32(sk_cstr op, uint32_t x, uint32_t y, int32_t sgn)
{
    int32_t sx = (int32_t)x, sy = (int32_t)y;
    if (skl2_streq(op, "=="))
        return x == y;
    if (skl2_streq(op, "!="))
        return x != y;
    if (skl2_streq(op, "<"))
        return sgn ? sx < sy : x < y;
    if (skl2_streq(op, "<="))
        return sgn ? sx <= sy : x <= y;
    if (skl2_streq(op, ">"))
        return sgn ? sx > sy : x > y;
    return sgn ? sx >= sy : x >= y;
}

typedef struct {
    uint32_t x, y;
    int64_t r_raw;
    int32_t sgn, sh_sgn;
} ConstBinOps;

static int32_t eval_const_div_shf(sk_cstr op, const ConstBinOps *co, sk_u32p out_r)
{
    uint32_t x_ = co->x;
    if (skl2_streq(op, "/") && co->y) {
        if (!co->sgn) {
            *out_r = x_ / co->y;
            return 1;
        }
        *out_r = (uint32_t)(((int32_t)x_ == INT32_MIN && (int32_t)co->y == -1) ? INT32_MIN
            : ((int32_t)x_ / (int32_t)co->y));
        return 1;
    }
    int32_t is_sh = skl2_streq(op, "<<") || skl2_streq(op, ">>");
    if (!is_sh || co->r_raw < 0 || co->r_raw >= 32)
        return 0;
    uint32_t sh = (uint32_t)co->r_raw;
    if (op[0] == '<')
        *out_r = x_ << sh;
    else
        *out_r = co->sh_sgn ? (uint32_t)((int32_t)x_ >> sh) : (x_ >> sh);
    return 1;
}

static int32_t eval_const_arith_u32(sk_cstr op, const ConstBinOps *co, sk_u32p out_r)
{
    uint32_t x_ = co->x;
    if (op[1] != '\0')
        return eval_const_div_shf(op, co, out_r);
    switch (op[0]) {
    case '+':
        *out_r = x_ + co->y;
        return 1;
    case '-':
        *out_r = x_ - co->y;
        return 1;
    case '*':
        *out_r = x_ * co->y;
        return 1;
    case '&':
        *out_r = x_ & co->y;
        return 1;
    case '|':
        *out_r = x_ | co->y;
        return 1;
    case '^':
        *out_r = x_ ^ co->y;
        return 1;
    default:
        return eval_const_div_shf(op, co, out_r);
    }
}

static int32_t try_const_logic_bin(sk_kcp kc, sk_cexp e, sk_cmvp lv, sk_mvp mv)
{
    int32_t is_or = e->op[0] == '|';
    if ((meta_truthy(lv) != 0) == is_or) {
        set_meta_u32(mv, is_or, 0u, 0u);
        return 1;
    }
    Skl2MetaVal rv;
    if (!try_val_num(kc, e->b, &rv))
        return 0;
    set_meta_u32(mv, meta_truthy(&rv) ? 1 : 0, 0u, 0u);
    return 1;
}


static void finish_const_int_bin(sk_cstr op, int64_t a64, int64_t b64, uint32_t r, sk_mvp mv)
{
    int32_t add_sub_mul = skl2_streq(op, "-") || skl2_streq(op, "+") || skl2_streq(op, "*");
    int32_t in_i32 = a64 >= -0x80000000ll && a64 <= 0x7FFFFFFFll
        && b64 >= -0x80000000ll && b64 <= 0x7FFFFFFFll;
    if (!mv->explicit_u && add_sub_mul && in_i32) {
        int64_t s64 = a64 * b64;
        if (op[0] == '+')
            s64 = a64 + b64;
        else if (op[0] == '-')
            s64 = a64 - b64;
        if (s64 >= -0x80000000ll && s64 <= 0x7FFFFFFFll) {
            mv->ival = s64;
            return;
        }
    }
    mv->ival = (int64_t)r;
}

static int32_t compute_bin_signedness(sk_kcp kc, sk_cexp e, sk_cmvp lv,
    sk_cmvp rv, sk_i32p out_exp_u)
{
    int32_t is_cmp = cmp_op_code(e->op) != 0u, i32_op = is_i32_expr(kc, e->a) || is_i32_expr(kc, e->b),
        exp_u = !i32_op && (lv->explicit_u || rv->explicit_u);
    *out_exp_u = exp_u;
    if (i32_op)
        return 1;
    if (exp_u)
        return 0;
    int32_t neg_s = (lv->ival < 0 || rv->ival < 0) && lv->ival < 0x80000000ll && rv->ival < 0x80000000ll;
    if (kc->ctx_sgn >= 0)
        return kc->ctx_sgn == 1 || ((is_cmp || E_OPEQ(e, "/")) && neg_s);
    return neg_s;
}

static int32_t compute_shift_signedness(sk_kcp kc, sk_cexp e, sk_cmvp lv)
{
    if (is_i32_expr(kc, e->a))
        return 1;
    if (lv->explicit_u)
        return 0;
    int32_t sh_neg = is_neg_lit_expr(e->a) && lv->ival < 0 && lv->ival < 0x80000000ll;
    return kc->ctx_sgn >= 0 ? (kc->ctx_sgn == 1 || sh_neg) : (lv->ival < 0);
}

static int32_t eval_narrow_int_bin(sk_kcp kc, sk_cexp e, sk_cmvp lv,
    sk_cmvp rv, sk_mvp mv)
{
    int64_t ival_ = rv->ival;
    int32_t exp_u = 0, sgn = compute_bin_signedness(kc, e, lv, rv, &exp_u);
    if (cmp_op_code(e->op) != 0u) {
        set_meta_u32(mv, eval_const_cmp_u32(e->op, (uint32_t)lv->ival, (uint32_t)ival_, sgn), 0u, 0u);
        return 1;
    }
    int32_t sh_op = E_OPEQ(e, "<<") || E_OPEQ(e, ">>"),
        sh_sgn = compute_shift_signedness(kc, e, lv);
    uint32_t r = 0u;
    ConstBinOps co = { (uint32_t)lv->ival, (uint32_t)ival_, ival_, sgn, sh_sgn };
    if (!eval_const_arith_u32(e->op, &co, &r))
        return 0;
    memset(mv, 0, sizeof *mv);
    mv->kind = META_INT;
    mv->explicit_u = (uint8_t)(sh_op ? (!is_i32_expr(kc, e->a) && lv->explicit_u) : exp_u);
    if (sh_op ? sh_sgn : sgn)
        mv->ival = (int64_t)(int32_t)r;
    else
        finish_const_int_bin(e->op, lv->ival, ival_, r, mv);
    return 1;
}

static int32_t try_val_bin_const(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    Skl2MetaVal lv, rv;
    int32_t prev_cs = kc->ctx_sgn, is_cmp = cmp_op_code(e->op) != 0u,
        is_logic = E_OPEQ(e, "&&") || E_OPEQ(e, "||");
    if (is_cmp || is_logic)
        kc->ctx_sgn = -1;
    if (!try_val_num(kc, e->a, &lv)) {
        kc->ctx_sgn = prev_cs;
        return 0;
    }
    if (is_logic) {
        int32_t res = try_const_logic_bin(kc, e, &lv, mv);
        kc->ctx_sgn = prev_cs;
        return res;
    }
    int32_t ok_b = try_val_num(kc, e->b, &rv);
    kc->ctx_sgn = prev_cs;
    if (!ok_b)
        return 0;
    if (lv.kind == META_FLOAT && rv.kind == META_FLOAT)
        {
            Skl2MetaVal fv = (lv), gv = (rv);
            fv.fval = (double)(float)lv.fval;
            gv.fval = (double)(float)rv.fval;
            if (!eval_meta_bin_vals(kc->a, (e->op), &fv, &gv, mv))
                return 0;
            if (mv->kind == META_FLOAT)
                mv->fval = (double)(float)mv->fval;
            return 1;
        }
    if (lv.kind != META_INT || rv.kind != META_INT)
        return 0;
    int32_t wide_sh = E_OPEQ(e, "<<") && rv.ival >= 32 && rv.ival < 64;
    if (is_wide_int(&lv) || is_wide_int(&rv) || wide_sh)
        return eval_meta_bin_vals(kc->a, e->op, &lv, &rv, mv);
    return eval_narrow_int_bin(kc, e, &lv, &rv, mv);
}

static int32_t try_val_unary_const(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    Skl2MetaVal av;
    if (!try_val_num(kc, e->a, &av))
        return 0;
    if (is_wide_int(&av)) {
        Skl2Expr ae = meta_leaf_expr(&av);
        Skl2Expr ue = { .kind = EXPR_UN, .op = e->op, .a = &ae };
        return skl2_try_eval_meta(kc->a, &ue, NULL, mv);
    }
    if (E_OPEQ(e, "-") && av.kind == META_FLOAT) {
        *mv = av;
        mv->fval = (double)(-(float)av.fval);
        return 1;
    }
    if (E_OPEQ(e, "!")) {
        set_meta_u32(mv, meta_truthy(&av) ? 0 : 1, 0u, 0u);
        return 1;
    }
    if (av.kind != META_INT)
        return 0;
    int32_t i32_a = is_i32_expr(kc, e->a);
    uint8_t exp_u = (uint8_t)(!i32_a && av.explicit_u);
    uint32_t x = (uint32_t)av.ival;
    if (E_OPEQ(e, "-")) {
        if (!i32_a && !av.explicit_u && av.ival >= 0 && av.ival <= 0x80000000ll) {
            set_meta_u32(mv, -av.ival, 0u, exp_u);
            return 1;
        }
        x = 0u - x;
    } else if (E_OPEQ(e, "~")) {
        x = ~x;
    }
    else
        return 0;
    set_meta_u32(mv, (i32_a || !av.explicit_u) ? (int64_t)(int32_t)x : (int64_t)x, 0u, exp_u);
    return 1;
}

static int32_t try_ident_val_const(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    sk_vlp v = lookup_var(kc, e->sval);
    if (v) {
        if (!v->unset_mask && v->has_cval) {
            *mv = v->cval;
            return 1;
        }
        return 0;
    }
    if (SK_MH(kc->param_offsets, e->sval))
        return 0;
    return try_eval_num(kc, e, mv);
}

static int32_t try_val_num(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    Skl2MetaVal cv;
    switch (e->kind) {
    case EXPR_IDENT:
        return try_ident_val_const(kc, e, mv);
    case EXPR_CALL: {
        int32_t prev_cs = kc->ctx_sgn;
        kc->ctx_sgn = -1;
        int32_t r = try_val_call_const_inner(kc, e, mv);
        kc->ctx_sgn = prev_cs;
        return r;
    }
    case EXPR_UN:
        return try_val_unary_const(kc, e, mv);
    case EXPR_TERNARY:
        if (!try_val_num(kc, e->a, &cv))
            return 0;
        return try_val_num(kc, meta_truthy(&cv) ? e->b : e->c, mv);
    case EXPR_BIN:
        return try_val_bin_const(kc, e, mv);
    default:
        return try_eval_num(kc, e, mv);
    }
}

static int32_t try_val_int(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    return try_val_num(kc, e, mv) && mv->kind == META_INT;
}

static sk_cstr flip_cmp_op(sk_cstr op)
{
    static const struct {
        sk_ch *a, *b;
    } kFlip[] = { {"<", ">"}, {">", "<"}, {"<=", ">="}, {">=", "<="} };
    for (size_t i = 0u; i < 4u; ++i) {
        if (skl2_streq(op, kFlip[i].a))
            return kFlip[i].b;
    }
    return op;
}

static int32_t scope_uses_regs(sk_kcp kc, sk_cvlp d)
{
    RegSet live;
    rset_clear(&live);
    for (size_t s = 0u; s < kc->scope_depth; ++s)
        add_map_live(&live, &kc->scopes[s]);
    add_map_live(&live, &kc->param_loaded);
    add_map_live(&live, &kc->cached_sr);
    for (uint8_t i = 0u; i < d->nregs; ++i) {
        if (RS_HAS(live, d->regs[i]))
            return 1;
    }
    return 0;
}

static int64_t const_int(sk_kcp kc, sk_cexp e, sk_cstr what)
{
    Skl2MetaVal mv;
    if (!try_eval_int(kc, e, &mv) || mv.is_u64)
        skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line,
            "%s must be a signed 64-bit compile-time integer constant", what);
    return mv.ival;
}

static int64_t const_int_range(sk_kcp kc, sk_cexp e, int64_t lo, int64_t hi, sk_cstr what)
{
    Skl2MetaVal mv;
    if (!try_eval_int(kc, e, &mv))
        skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s must be a compile-time integer constant", what);
    if (mv.is_u64 || mv.ival < lo || mv.ival > hi)
        skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line,
            "%s %" PRId64 " out of range %" PRId64 "..%" PRId64, what, mv.ival, lo, hi);
    return mv.ival;
}

static sk_cstr strip_synth_pfx(sk_cstr p)
{
    while (p[0] == '_' && p[1] == '_') {
        sk_cstr q = NULL;
        if (p[2] == 'm')
            q = p + 3;
        else if (p[2] == 'r' && p[3] == 'a')
            q = p + 4;
        if (!q || !isdigit((uint8_t)*q))
            break;
        while (isdigit((uint8_t)*q))
            q++;
        if (*q != '_')
            break;
        p = q + 1;
    }
    return p;
}

static void check_undef(sk_kcp kc, sk_cstr name)
{
    sk_cstr du = strstr(name, "__");
    if (du) {
        sk_cstr last = du;
        for (;;) {
            du = strstr(last + 2, "__");
            if (!du)
                break;
            last = du;
        }
        sk_str base = skl2_arena_strndup(kc->a, name, (size_t)(last - name));
        sk_i64p n = SK_MG(kc->kdef->reg_arrays, base);
        if (n)
            skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line,
                "register array %s index %s out of range 0..%" PRId64, strip_synth_pfx(base), last + 2, *n - 1);
    }
    skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined identifier '%s'", name);
}

static void fail_uninit(sk_kcp kc, sk_cstr name)
{
    char nm[256];
    sk_cstr p = strip_synth_pfx(name), du = strstr(p, "__");
    int32_t formatted = 0;
    if (du && isdigit((uint8_t)du[2])) {
        sk_cstr q = du + 2;
        while (isdigit((uint8_t)*q))
            q++;
        if (*q == '\0') {
            snprintf(nm, sizeof nm, "%.*s[%s]", (int32_t)(du - p), p, du + 2);
            formatted = 1;
        }
    }
    if (!formatted)
        snprintf(nm, sizeof nm, "%s", p);
    skl2_fail(kc->err, "E_UNINIT", kc->file, kc->cur_line, "register '%s' is read before it is assigned", nm);
}

static sk_opp make_nop_op(sk_arp a, uint8_t wait, uint8_t stall)
{
    sk_opp nop = alloc_code_op(a, OP_NOP);
    nop->wait = nop->forced_wait = wait;
    nop->stall = stall;
    nop->yield_flag = 1u;
    return nop;
}

static void check_f32_const_mix(sk_kcp kc, sk_cstr vt, sk_cmvp c, sk_cstr what)
{
    if ((SK_ISF32(vt)) != (c->kind == META_FLOAT))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line,
            "mixed %s and %s constant in %s", vt, c->kind == META_FLOAT ? "float" : "integer", what);
}

static void require_nregs(sk_kcp kc, sk_cvlp v, uint8_t need, sk_cstr what)
{
    if (v->nregs != need)
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line,
            "%s expects %u-reg value, got %s (%u regs)", what, (uint32_t)need, v->vtype, (uint32_t)v->nregs);
}

static int32_t can_load_param_ur(sk_ckcp kc, const ParamSlot *ps, uint8_t nr)
{
    if (kc->kdef->regs < 16u || ps->c_off >= 0x8000u)
        return 0;
    if (!(kc->kdef->regs >= 56u || ps->is_ptr || ps->pbytes == 4u))
        return 0;
    int32_t ok32 = ps->pbytes == 4u && nr == 1u && (ps->c_off & 3u) == 0u,
        ok64 = ps->pbytes == 8u && nr == 2u && (ps->c_off & 7u) == 0u;
    return ok32 || ok64;
}

static void emit_param_mem_load(sk_kcp kc, const ParamSlot *ps, sk_vlp v)
{
    uint32_t c_off_ = ps->c_off;
    if (ps->pbytes < 4u) {
        uint32_t bit_off = (c_off_ & 3u) * 8u;
        uint32_t mask = ps->pbytes == 1u ? 0xFFu : 0xFFFFu;
        emit_ldc(kc, v, c_off_ & ~3u, 32u, ISA_RZ, 1);
        if (bit_off)
            emit_shf_r_i(kc, VR0(v), bit_off, VR0(v), 0);
        if (bit_off + ps->pbytes * 8u < 32u)
            emit_lop3_i(kc, VR0(v), VR0(v), mask, 0xC0u, PIPE_GEN);
        return;
    }
    if (v->nregs == 1u) {
        emit_ldc(kc, v, c_off_, 32u, ISA_RZ, 1);
        return;
    }
    for (uint8_t k = 0u; k < v->nregs; k += 2u)
        emit_ldc_raw(kc, v->regs[k], 64u, c_off_ + k * 4u, ISA_RZ);
}

static sk_vlp get_param(sk_kcp kc, sk_cstr name, sk_vlp hint)
{
    sk_vlp ex = SK_MG(kc->param_loaded, name);
    if (ex)
        return ex;
    sk_pslp ps = SK_MG(kc->param_offsets, name);
    uint8_t nr = type_regs(ps->vtype);
    int32_t ur = can_load_param_ur(kc, ps, nr) ? kc_get_uni(kc, 1u, ps->c_off, nr) : -1;
    if (ur >= 0 && kc->temp_depth > 0u && kc->kdef->regs >= 56u) {
        sk_vlp tv = DST00(kc, ps->vtype, hint);
        if (tv != hint)
            tv->is_wuni = 1u;
        for (uint8_t k = 0u; k < nr; ++k)
            emit_mov_u(kc, tv->regs[k], (uint32_t)ur + k);
        return tv;
    }
    sk_vlp v = AVAL0(kc, ps->vtype, 0);
    v->is_wuni = 1u;
    if (ur >= 0) {
        for (uint8_t k = 0u; k < nr; ++k)
            emit_mov_u(kc, v->regs[k], (uint32_t)ur + k);
    }
    else
        emit_param_mem_load(kc, ps, v);
    SK_MS(kc->param_loaded, name, v);
    return v;
}

