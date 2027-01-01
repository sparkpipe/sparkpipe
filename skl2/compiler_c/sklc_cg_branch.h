#pragma once

static uint32_t expr_max_u32(sk_kcp kc, sk_cexp e);

static uint32_t expr_max_call(sk_kcp kc, sk_cexp e)
{
    if (SK_SVEQ(e, "lane_id"))
        return 31u;
    if (SK_SVEQ(e, "tid_x"))
        return kc->tid_lt > 0u ? kc->tid_lt - 1u : ~0u;
    if (SK_SVEQ(e, "warp_id"))
        return kc->kdef->block > 0u ? ((kc->kdef->block - 1u) >> 5u) : ~0u;
    if (SK_SVEQ(e, "ctz") || SK_SVEQ(e, "popc"))
        return 32u;
    if (strncmp(e->sval, "shfl_", sizeof("shfl_") - 1u) == 0 && e->arg_count >= 1u)
        return expr_max_u32(kc, EA0(e));
    return ~0u;
}

static uint32_t clamp_tern_true_max(sk_kcp kc, sk_cexp e, uint32_t a)
{
    if (!e->a || e->a->kind != EXPR_BIN)
        return a;
    sk_cexp cl = e->a->a, cr = e->a->b;
    sk_cstr cop = e->a->op;
    if (skl2_streq(cop, ">") || skl2_streq(cop, ">=")) {
        cl = e->a->b;
        cr = e->a->a;
        cop = flip_cmp_op(cop);
    }
    int32_t is_lt = skl2_streq(cop, "<") || skl2_streq(cop, "<="),
        u_cmp = is_lt && !is_i32_expr(kc, cl) && !is_i32_expr(kc, cr),
        same = cl->kind == EXPR_IDENT && e->b->kind == EXPR_IDENT && SK_SVEQ(cl, e->b->sval);
    if (!u_cmp || !same)
        return a;
    uint32_t cm = expr_max_u32(kc, cr), dec = cm > 0u ? cm - 1u : 0u, cb = cop[1] == '=' ? cm : dec;
    return (cm < ~0u && cb < a) ? cb : a;
}


static uint32_t expr_max_or_xor(uint32_t ma, uint32_t mb)
{
    if (ma == ~0u || mb == ~0u)
        return ~0u;
    uint32_t u = ma | mb, k = 0u;
    while (k < 32u && (u >> k))
        k++;
    return k == 32u ? ~0u : ((1u << k) - 1u);
}

static uint32_t expr_max_shift(sk_kcp kc, sk_cexp e, uint32_t ma)
{
    Skl2MetaVal c;
    if (!try_val_int(kc, e->b, &c) || c.ival < 0 || c.ival >= 32)
        return ~0u;
    uint32_t sh = (uint32_t)c.ival;
    if (E_OPEQ(e, ">>") && !is_i32_expr(kc, e->a))
        return ma >> sh;
    return (E_OPEQ(e, "<<") && ((uint64_t)ma << sh) <= 0xFFFFFFFFull) ? ma << sh : ~0u;
}

static uint32_t expr_max_bin(sk_kcp kc, sk_cexp e)
{
    uint32_t ma = expr_max_u32(kc, e->a), mb = expr_max_u32(kc, e->b);
    if (E_OPEQ(e, "&"))
        return ma < mb ? ma : mb;
    if (E_OPEQ(e, "<<") || E_OPEQ(e, ">>"))
        return expr_max_shift(kc, e, ma);
    if (E_OPEQ(e, "+") && (uint64_t)ma + (uint64_t)mb <= 0xFFFFFFFFull)
        return ma + mb;
    return (E_OPEQ(e, "|") || E_OPEQ(e, "^")) ? expr_max_or_xor(ma, mb) : ~0u;
}

static uint32_t expr_max_u32(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if (!e)
        return ~0u;
    if (try_val_int(kc, e, &c) && !c.is_u64 && c.ival >= 0 && c.ival <= 0xFFFFFFFFll)
        return (uint32_t)c.ival;
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        if (!v || !SK_VTU32(v))
            return ~0u;
        uint32_t m = ~v->inv_max;
        if (v->is_tidx && kc->tid_lt > 0u && kc->tid_lt - 1u < m)
            m = kc->tid_lt - 1u;
        return m;
    }
    if (e->kind == EXPR_CALL)
        return expr_max_call(kc, e);
    if (e->kind == EXPR_TERNARY)
        {
            uint32_t a = clamp_tern_true_max(kc, e, expr_max_u32(kc, e->b)), b = expr_max_u32(kc, e->c);
            return a > b ? a : b;
        }
    return e->kind == EXPR_BIN ? expr_max_bin(kc, e) : ~0u;
}

static int32_t expr_lt_ident(sk_kcp kc, sk_cexp e, sk_cstr sym)
{
    for (uint32_t i = 0u; i < kc->lt_depth; ++i) {
        if (!skl2_streq(kc->lt_rhs[i], sym))
            continue;
        if (e->kind == EXPR_IDENT && SK_SVEQ(e, kc->lt_lhs[i]))
            return 1;
        if (expr_is_tidx(kc, e)) {
            sk_vlp lv = lookup_var(kc, kc->lt_lhs[i]);
            if ((lv && lv->is_tidx) || skl2_streq(kc->lt_lhs[i], "$tid"))
                return 1;
        }
    }
    return 0;
}

static int32_t expr_is_wid(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if (!e)
        return 0;
    if (e->kind == EXPR_CALL && SK_SVEQ(e, "warp_id") && !e->arg_count)
        return 1;
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        return v != NULL && v->is_wid != 0u;
    }
    if (e->kind != EXPR_BIN || !E_OPEQ(e, ">>") || !expr_is_tidx(kc, e->a))
        return 0;
    return try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival == 5;
}

static int32_t is_wid_mul_ident(sk_kcp kc, sk_cexp m, sk_cexp r)
{
    if (!m || m->kind != EXPR_BIN || !E_OPEQ(m, "*"))
        return 0;
    sk_cexp id = NULL;
    if (expr_is_wid(kc, m->a))
        id = m->b;
    else if (expr_is_wid(kc, m->b))
        id = m->a;
    return id != NULL && id->kind == EXPR_IDENT && expr_is_cta_uni(kc, id) && expr_lt_ident(kc, r, id->sval);
}

static uint32_t expr_wslice_stride(sk_kcp kc, sk_cexp e);

static uint32_t wslice_scale_bin(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    uint32_t s = expr_wslice_stride(kc, e->a);
    int32_t ok = s > 0u && try_val_int(kc, e->b, &c) && c.ival > 0;
    if (!ok && e->op[0] == '*') {
        s = expr_wslice_stride(kc, e->b);
        ok = s > 0u && try_val_int(kc, e->a, &c) && c.ival > 0;
    }
    if (!ok)
        return 0u;
    uint64_t ns = (uint64_t)s;
    if (e->op[0] == '<' && c.ival < 30)
        ns = (uint64_t)s << (uint32_t)c.ival;
    else if (e->op[0] == '*' && (uint64_t)c.ival <= 0x100000ull)
        ns = (uint64_t)s * (uint64_t)c.ival;
    return ns > 0x7FFFFFFFull ? 0x7FFFFFFFu : (uint32_t)ns;
}

static uint32_t wslice_add_bin(sk_kcp kc, sk_cexp e)
{
    if (e->op[0] == '+' && (is_wid_mul_ident(kc, e->a, e->b) || is_wid_mul_ident(kc, e->b, e->a)))
        return 1u;
    uint32_t s = expr_wslice_stride(kc, e->a);
    sk_cexp r = s > 0u ? e->b : NULL;
    if (!r) {
        s = expr_wslice_stride(kc, e->b);
        if (s > 0u)
            r = e->a;
    }
    if (!r)
        return 0u;
    uint32_t rm = expr_max_u32(kc, r);
    if (rm < s && (e->op[0] == '+' || (s & (s - 1u)) == 0u))
        return s - rm;
    return (e->op[0] == '+' && expr_is_cta_uni(kc, r)) ? s : 0u;
}

static int32_t is_tidx_wslice_shr(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if (!E_OPEQ(e, ">>") || !expr_is_tidx(kc, e->a))
        return 0;
    return try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 1 && c.ival <= 5;
}

static uint32_t expr_wslice_stride(sk_kcp kc, sk_cexp e)
{
    if (expr_is_wid(kc, e))
        return 1u;
    if (e && e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        return v ? v->wslice_s : 0u;
    }
    if (!e || e->kind != EXPR_BIN)
        return 0u;
    if (is_tidx_wslice_shr(kc, e))
        return 1u;
    if (E_OPEQ(e, "<<") || E_OPEQ(e, "*"))
        return wslice_scale_bin(kc, e);
    return (E_OPEQ(e, "+") || E_OPEQ(e, "|")) ? wslice_add_bin(kc, e) : 0u;
}

static sk_cstr expr_xtid_base(sk_kcp kc, sk_cexp e)
{
    if (!e || e->kind != EXPR_BIN || !E_OPEQ(e, "^"))
        return NULL;
    if (e->a->kind == EXPR_IDENT && expr_is_tidx(kc, e->a) && expr_is_cta_uni(kc, e->b))
        return e->a->sval;
    return (e->b->kind == EXPR_IDENT && expr_is_tidx(kc, e->b) && expr_is_cta_uni(kc, e->a)) ? e->b->sval : NULL;
}

static uint32_t expr_smem_sym(sk_kcp kc, sk_cexp e)
{
    if (!e)
        return 0u;
    if (e->kind == EXPR_CALL && SK_SVEQ(e, "smem_base") && e->arg_count == 1u) {
        if (EA0(e)->kind == EXPR_IDENT && SK_MH(kc->smem, EA0(e)->sval))
            return smem_lookup(kc, EA0(e))->sym_id;
    }
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        return v ? v->smem_sym : 0u;
    }
    uint32_t s = expr_smem_sym(kc, e->a);
    if (!s)
        s = expr_smem_sym(kc, e->b);
    if (!s)
        s = expr_smem_sym(kc, e->c);
    for (size_t i = 0u; !s && i < e->arg_count; ++i)
        s = expr_smem_sym(kc, e->args[i]);
    return s;
}

static int32_t is_pos_blk_mult_const(sk_kcp kc, sk_cexp e, uint32_t blk)
{
    Skl2MetaVal c;
    return try_val_int(kc, e, &c) && !c.is_u64 && c.ival > 0 && (uint64_t)c.ival % blk == 0u;
}

static int32_t expr_is_blk_mult(sk_kcp kc, sk_cexp e, sk_cexp te)
{
    Skl2MetaVal c;
    uint32_t blk = kc->tid_lt > 0u ? kc->tid_lt : kc->kdef->block;
    if (!e || !blk)
        return 0;
    if (te && e->kind == EXPR_IDENT && expr_is_cta_uni(kc, e) && expr_lt_ident(kc, te, e->sval))
        return 1;
    if (try_val_int(kc, e, &c) && !c.is_u64 && c.ival >= 0 && (uint64_t)c.ival % blk == 0u)
        return 1;
    if (e->kind != EXPR_BIN)
        return 0;
    if (E_OPEQ(e, "*")) {
        if (is_pos_blk_mult_const(kc, e->b, blk) || is_pos_blk_mult_const(kc, e->a, blk))
            return 1;
        return expr_is_blk_mult(kc, e->a, te) || expr_is_blk_mult(kc, e->b, te);
    }
    if (E_OPEQ(e, "<<") && try_val_int(kc, e->b, &c) && c.ival >= 0 && c.ival < 32)
        return (1ull << c.ival) % blk == 0u;
    return E_OPEQ(e, "+") && expr_is_blk_mult(kc, e->a, te) && expr_is_blk_mult(kc, e->b, te);
}

static int64_t expr_tlin_stride(sk_kcp kc, sk_cexp e, sk_i32p sh);

static int64_t tlin_scale_bin(sk_kcp kc, sk_cexp e, sk_i32p sh)
{
    Skl2MetaVal c;
    int64_t s = expr_tlin_stride(kc, e->a, sh);
    int32_t ok = s > 0 && try_val_int(kc, e->b, &c) && c.ival > 0;
    if (!ok && e->op[0] == '*') {
        s = expr_tlin_stride(kc, e->b, sh);
        ok = s > 0 && try_val_int(kc, e->a, &c) && c.ival > 0;
    }
    if (!ok)
        return 0;
    if (e->op[0] == '<')
        return c.ival < 30 ? (s << c.ival) : s;
    return c.ival < 1024 ? s * c.ival : s;
}

static int64_t tlin_add_side(sk_kcp kc, sk_cexp lhs, sk_cexp rhs, sk_cstr op, sk_i32p sh)
{
    Skl2MetaVal c;
    int32_t sub_sh = *sh;
    int64_t s = expr_tlin_stride(kc, lhs, &sub_sh);
    if (s <= 0)
        return 0;
    if (op[0] == '+' && expr_is_blk_mult(kc, rhs, lhs)) {
        *sh = sub_sh;
        return s;
    }
    if (try_val_int(kc, rhs, &c)) {
        *sh = sub_sh;
        if (!(c.ival >= 0 && c.ival < s && (op[0] == '+' || (s & (s - 1)) == 0)))
            *sh = 1;
        return s;
    }
    if (op[0] == '+' && expr_is_cta_uni(kc, rhs)) {
        *sh = sub_sh < 2 ? 2 : sub_sh;
        return s;
    }
    return 0;
}

static int64_t ident_tlin_stride(sk_kcp kc, sk_cstr name, sk_i32p sh)
{
    sk_vlp v = lookup_var(kc, name);
    if (!v || !v->tlin_s)
        return 0;
    if ((int32_t)v->tlin_sh > *sh)
        *sh = (int32_t)v->tlin_sh;
    return (int64_t)v->tlin_s;
}

static int64_t expr_tlin_stride(sk_kcp kc, sk_cexp e, sk_i32p sh)
{
    if (expr_is_tidx(kc, e))
        return 1;
    if (e && e->kind == EXPR_IDENT)
        return ident_tlin_stride(kc, e->sval, sh);
    if (!e || e->kind != EXPR_BIN)
        return 0;
    if (E_OPEQ(e, "<<") || E_OPEQ(e, "*"))
        return tlin_scale_bin(kc, e, sh);
    if (E_OPEQ(e, "+") || E_OPEQ(e, "|")) {
        int64_t s = tlin_add_side(kc, e->a, e->b, e->op, sh);
        return s > 0 ? s : tlin_add_side(kc, e->b, e->a, e->op, sh);
    }
    return 0;
}

static uint32_t expr_smem_priv_n(sk_kcp kc, sk_cexp e, uint32_t min_s)
{
    int32_t sh = 0;
    if (expr_tlin_stride(kc, e, &sh) >= (int64_t)min_s)
        return sh ? 3u : 1u;
    return expr_wslice_stride(kc, e) >= min_s ? 2u : 0u;
}


static int32_t is_tidx_mask31(sk_kcp kc, sk_cexp a, sk_cexp b)
{
    Skl2MetaVal c;
    return expr_is_tidx(kc, a) && try_val_int(kc, b, &c) && !c.is_u64 && c.ival == 31;
}

static int32_t is_exact_lane(sk_kcp kc, sk_cexp e)
{
    sk_vlp lv = SK_MG(kc->cached_sr, "lane_id");
    if (!e)
        return 0;
    if (e->kind == EXPR_CALL && SK_SVEQ(e, "lane_id") && !e->arg_count)
        return 1;
    if (e->kind == EXPR_IDENT && lv && lookup_var(kc, e->sval) == lv)
        return 1;
    if (e->kind != EXPR_BIN || !E_OPEQ(e, "&"))
        return 0;
    return is_tidx_mask31(kc, e->a, e->b) || is_tidx_mask31(kc, e->b, e->a);
}

static int32_t expr_is_single_lane(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if (!e || e->kind != EXPR_BIN)
        return 0;
    if (E_OPEQ(e, "&&"))
        return expr_is_single_lane(kc, e->a) || expr_is_single_lane(kc, e->b);
    int32_t la = expr_is_tidx(kc, e->a) || is_exact_lane(kc, e->a),
        lb = expr_is_tidx(kc, e->b) || is_exact_lane(kc, e->b);
    if (E_OPEQ(e, "=="))
        return (la && expr_is_warp_uniform(kc, e->b)) || (lb && expr_is_warp_uniform(kc, e->a));
    if (la && try_val_int(kc, e->b, &c) && !c.is_u64)
        return (E_OPEQ(e, "<") && c.ival <= 1) || (E_OPEQ(e, "<=") && c.ival <= 0);
    if (lb && try_val_int(kc, e->a, &c) && !c.is_u64)
        return (E_OPEQ(e, ">") && c.ival <= 1) || (E_OPEQ(e, ">=") && c.ival <= 0);
    return 0;
}

static void apply_tid_upper_bound(sk_kcp kc, sk_cexp r, int32_t is_le)
{
    Skl2MetaVal c;
    uint32_t rmax = expr_max_u32(kc, r), lim = 0u, pad = is_le ? 1u : 0u;
    if (try_val_int(kc, r, &c) && !c.is_u64 && c.ival >= 0 && c.ival < 1024)
        lim = (uint32_t)c.ival + pad;
    else if (rmax < 1024u)
        lim = rmax + pad;
    if (lim > 0u && (!kc->tid_lt || lim < kc->tid_lt))
        kc->tid_lt = lim;
}

static void push_cond_bounds(sk_kcp kc, sk_cexp e)
{
    if (!e || e->kind != EXPR_BIN)
        return;
    if (E_OPEQ(e, "&&")) {
        push_cond_bounds(kc, e->a);
        push_cond_bounds(kc, e->b);
        return;
    }
    sk_cexp l = e->a, r = e->b;
    sk_cstr op = e->op;
    if (skl2_streq(op, ">") || skl2_streq(op, ">=")) {
        l = e->b;
        r = e->a;
        op = flip_cmp_op(op);
    }
    if ((!skl2_streq(op, "<") && !skl2_streq(op, "<=")) || is_i32_expr(kc, l) || is_i32_expr(kc, r))
        return;
    if (expr_is_tidx(kc, l))
        apply_tid_upper_bound(kc, r, op[1] == '=');
    int32_t can_pair = op[1] == '\0' && r->kind == EXPR_IDENT && kc->lt_depth < 8u;
    if (can_pair && (l->kind == EXPR_IDENT || expr_is_tidx(kc, l))) {
        kc->lt_lhs[kc->lt_depth] = l->kind == EXPR_IDENT ? l->sval : "$tid";
        kc->lt_rhs[kc->lt_depth++] = r->sval;
    }
}

static uint32_t swarp_from_const_cmp(sk_cstr op, int64_t ival, int32_t shift, int64_t lt_lim)
{
    if (skl2_streq(op, "=="))
        return SK_U32(ival >> shift) + 1u;
    return ((skl2_streq(op, "<") && ival <= lt_lim) || (skl2_streq(op, "<=") && ival <= lt_lim - 1)) ? 1u : 0u;
}


static uint32_t swarp_from_eq_bin(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if ((try_val_int(kc, e->a, &c) && !c.is_u64 && c.ival >= 0 && c.ival < 1024)) {
        if (expr_is_wid(kc, e->b) && c.ival < 32)
            return (uint32_t)c.ival + 1u;
        return expr_is_tidx(kc, e->b) ? (((uint32_t)c.ival >> 5u) + 1u) : 0u;
    }
    sk_cexp u = NULL;
    if (expr_is_wid(kc, e->a))
        u = e->b;
    else if (expr_is_wid(kc, e->b))
        u = e->a;
    if (!u || u->kind != EXPR_IDENT)
        return 0u;
    if (SK_MH(kc->assigned_vars, u->sval) || !expr_is_cta_uni(kc, u))
        return 0u;
    uint32_t h = 2166136261u;
    for (sk_cstr p = u->sval; *p; ++p)
        h = (h ^ (uint8_t)*p) * 16777619u;
    return 33u + (h % 223u);
}

static uint32_t expr_single_warp_id(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if (!e || e->kind != EXPR_BIN)
        return 0u;
    if (E_OPEQ(e, "&&")) {
        uint32_t s = expr_single_warp_id(kc, e->a);
        return s ? s : expr_single_warp_id(kc, e->b);
    }
    int32_t hb = try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 0;
    if (hb && expr_is_wid(kc, e->a) && c.ival < 32)
        return swarp_from_const_cmp(e->op, c.ival, 0, 1);
    if (hb && expr_is_tidx(kc, e->a) && c.ival < 1024)
        return swarp_from_const_cmp(e->op, c.ival, 5, 32);
    return E_OPEQ(e, "==") ? swarp_from_eq_bin(kc, e) : 0u;
}

static uint8_t try_var_bit0_pp(sk_kcp kc, sk_cexp a)
{
    if (a->kind != EXPR_IDENT || expr_is_tidx(kc, a))
        return 0u;
    if (is_exact_lane(kc, a) || expr_is_wid(kc, a))
        return 0u;
    sk_vlp iv = lookup_var(kc, a->sval);
    if (!iv || !iv->is_wuni || iv->is_wdiv)
        return 0u;
    if (!iv->pp_src)
        iv->pp_src = SK_U8((((++kc->pp_seq) & 63u) << 1u) | 2u);
    return iv->pp_src;
}

static uint8_t expr_pp_id(sk_kcp kc, sk_cexp e);

static uint8_t expr_pp_scale_add(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    int32_t is_shl_mul = E_OPEQ(e, "<<") || E_OPEQ(e, "*");
    if (is_shl_mul && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival > 0)
        return expr_pp_id(kc, e->a);
    if (E_OPEQ(e, "*") && try_val_int(kc, e->a, &c) && !c.is_u64 && c.ival > 0)
        return expr_pp_id(kc, e->b);
    if (E_OPEQ(e, "+") || E_OPEQ(e, "|")) {
        uint8_t pa = expr_pp_id(kc, e->a), pb = expr_pp_id(kc, e->b);
        return (pa != 0u) != pb ? (pa | pb) : 0u;
    }
    return 0u;
}

static uint8_t expr_pp_id(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if (!e)
        return 0u;
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        return v ? v->pp_id : 0u;
    }
    if (e->kind != EXPR_BIN)
        return 0u;
    int32_t rhs_one = try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival == 1;
    if (rhs_one && E_OPEQ(e, "&"))
        return try_var_bit0_pp(kc, e->a);
    if (rhs_one && E_OPEQ(e, "^")) {
        uint8_t p = expr_pp_id(kc, e->a);
        return p ? SK_U8(p ^ 1u) : 0u;
    }
    return expr_pp_scale_add(kc, e);
}

typedef struct {
    uint32_t sym, priv, nb;
    sk_cexp idx_e;
    int32_t is_raw;
    int64_t co;
} SmemPackReq;

static uint32_t detect_smem_swarp(sk_kcp kc, const SmemEntry *se, sk_cexp idx_e, int32_t is_raw)
{
    if (!idx_e || idx_e->kind != EXPR_BIN || !E_OPEQ(idx_e, "+"))
        return 0u;
    int32_t sh = 0;
    int64_t ts = expr_tlin_stride(kc, idx_e->a, &sh);
    sk_cexp re = idx_e->b;
    if (ts <= 0) {
        sh = 0;
        ts = expr_tlin_stride(kc, idx_e->b, &sh);
        re = idx_e->a;
    }
    return (ts > 0 && !sh && !is_i32_expr(kc, re) && (uint64_t)ts * 32ull >= (is_raw
        ? (uint64_t)se->count * (uint64_t)se->elem_bytes : (uint64_t)se->count)) ? 1u : 0u;
}

static uint32_t pack_smem_req(sk_kcp kc, const SmemPackReq *r)
{
    if (!r->sym)
        return 0u;
    uint32_t sw = kc->swarp_id;
    if (!sw && kc->tid_lt > 0u && kc->tid_lt <= 32u)
        sw = 1u;
    uint32_t pp = expr_pp_id(kc, r->idx_e), tsh = 0u;
    const SmemEntry *se = SK_MG(kc->smem, kc->smem.order[r->sym - 1u]);
    if (!sw)
        sw = detect_smem_swarp(kc, se, r->idx_e, r->is_raw);
    if (r->priv == 3u && !r->is_raw && r->idx_e) {
        int32_t sh = 0;
        int64_t ts = expr_tlin_stride(kc, r->idx_e, &sh);
        int32_t fits = r->co >= 0 && (uint64_t)r->co + (uint64_t)r->nb <= (uint64_t)ts * (uint64_t)se->elem_bytes;
        if (sh >= 2 && ts > 0 && fits)
            tsh = (uint32_t)sh & 0xFFu;
    }
    return (tsh << 24u) | (pp << 16u) | (sw << 8u) | (r->sym << 2u) | r->priv;
}
#define pack_smem_f_n(kc, sy, pr, ie, ir, nb, co) \
    pack_smem_req(kc, &(SmemPackReq){ (sy), pr, nb, ie, ir, (co) })

static uint32_t pack_smem_f(sk_kcp kc, uint32_t sym, uint32_t priv, sk_cexp idx_e, int32_t is_raw)
{
    return pack_smem_f_n(kc, sym, priv, idx_e, is_raw, 16u, -1);
}

