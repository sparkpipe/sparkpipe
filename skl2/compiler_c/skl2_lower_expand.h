static Skl2StmtList expand_stmts(sk_expander_p , sk_cslp , sk_cmpp);



static void expand_macro_call(
    sk_expander_p ex,
    sk_cstp st,
    sk_cmpp rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    sk_cstr mn = st->e1->sval;
    if (is_in_list(mn, ex->mstack, ex->mdepth))
        SKL2_CFAIL(ex, "E_MACRO_RECURSION", ln,
            "recursive macro expansion: %s", mn);
    sk_mdp md = skl2_map_get(ex->macros, mn);
    if (st->e1->arg_count != md->param_count)
        SKL2_CFAIL(ex, "E_MACRO_ARITY", ln,
            "macro %s expects %zu args, got %zu",
            mn, md->param_count, st->e1->arg_count);
    ex->uid++;
    Skl2Map sub_ren = {0};
    map_copy_vals(rename, &sub_ren, NULL);
    size_t acap = md->param_count ? md->param_count : 1u;
    sk_expp sargs = ARENA_ARR(ex->a, sk_exp , acap);
    ex->in_macro_arg++;
    for (size_t p = 0u; p < md->param_count; ++p) {
        sargs[p] = sub_expr(ex, st->e1->args[p], rename, ln);
        SK_MS(sub_ren, md->params[p], sargs[p]);
    }
    ex->in_macro_arg--;
    check_macro_arg_aliasing(ex, md, &sub_ren, sargs, ln);
    {
Skl2Map _i6_m_locals = {0};
    walk_stmts(&md->body, collect_locals_cb, &_i6_m_locals);
    for (size_t _i6_l = 0u; _i6_l < _i6_m_locals.len; ++_i6_l) {
        sk_cstr _i6_loc = _i6_m_locals.order[_i6_l];
        if (!is_in_list(_i6_loc, md->params, md->param_count)) {
            sk_cstr _i6_an = SKL2_ASPF(ex, "__m%u_%s", ex->uid, _i6_loc);
            skl2_map_set((&sub_ren), _i6_loc, mk_sval(ex->a, EXPR_IDENT, _i6_an));
        }
    }
    SK_MF(_i6_m_locals);
}
    if (ex->mdepth >= 63u)
        SKL2_CFAIL(ex, "E_MACRO_RECURSION", ln, "macro recursion too deep");
    ex->mstack[ex->mdepth++] = mn;
    sl_consume(out, expand_stmts(ex, &md->body, &sub_ren));
    ex->mdepth--;
    SK_MF(sub_ren);
}

static void expand_reg_array(
    sk_expander_p ex,
    sk_cstp st,
    sk_cmpp rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    sk_cstr nm = ren_name(rename, st->name);
    int64_t szv = 0;
    char ebuf[256] = "";
    if (!eval_meta_int(ex->a, sub_expr(ex, st->e1, rename, ln), ex->env, &szv, ebuf, sizeof ebuf))
        SKL2_CFAIL(ex, "E_CONST", ln,
            "register array %s size must be compile-time constant: %s", nm, ebuf);
    if (szv <= 0 || szv > 248)
        SKL2_CFAIL(ex, "E_VEC_INDEX", ln,
            "register array %s size %" PRId64 " out of range 1..248", nm, szv);
    sk_cstr pfx = nm;
    if (SK_MH(ex->all_arrays, nm))
        pfx = SKL2_ASPF(ex, "__ra%u_%s", ++ex->uid, nm);
    sk_i64p nptr = ARENA_NEW(ex->a, int64_t);
    Skl2RegArr *rai = ARENA_NEW(ex->a, Skl2RegArr);
    *nptr = szv;
    *rai = (Skl2RegArr){ pfx, szv };
    SK_MS(ex->active_arrays, nm, rai);
    SK_MS(ex->all_arrays, pfx, nptr);
    for (int64_t k = 0; k < szv; ++k) {
        sk_stp ns = mk_stmt(ex->a, STMT_DECL, ln);
        ns->storage = st->storage;
        ns->vtype = st->vtype;
        ns->name = SKL2_ASPF(ex, "%s__%" PRId64, pfx, k);
        sl_append(out, ns);
    }
}

static void expand_if_stmt(
    sk_expander_p ex,
    sk_cstp st,
    sk_cmpp rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    sk_exp cond = sub_expr(ex, st->e1, rename, ln);
    Skl2MetaVal cv;
    int32_t is_ce = st->kind == STMT_IF_CONSTEXPR, is_if = st->kind == STMT_IF,
        can_eval = is_ce || is_const_leaf(cond);
    if (can_eval && skl2_try_eval_meta(ex->a, cond, ex->env, &cv)) {
        sk_cslp chosen = skl2_meta_truthy(&cv) ? &st->body : &st->else_body;
        Skl2StmtList body = is_if
            ? expand_scoped_stmts(ex, chosen, rename, NULL)
            : expand_stmts(ex, chosen, rename);
        sl_append_maybe_wrap(ex->a, out, body, is_if, ln);
        return;
    }
    if (is_ce)
        SKL2_CFAIL(ex, "E_CONST", ln,
            "if constexpr condition is not compile-time constant");
    sl_consume(out, lower_cond_if(ex, cond, expand_scoped_stmts(ex, &st->body, rename, NULL), expand_scoped_stmts(ex,
        &st->else_body, rename, NULL), ln));
}


static int32_t eval_unroll_bounds(
    sk_expander_p ex,
    sk_exp se,
    sk_exp ee,
    int32_t ln,
    sk_i64p bounds) {
    Skl2MetaVal sv, ev;
    int32_t ok_s = skl2_try_eval_meta(ex->a, se, ex->env, &sv),
        ok_e = ok_s && skl2_try_eval_meta(ex->a, ee, ex->env, &ev);
    if (!ok_e || sv.kind != META_INT || ev.kind != META_INT)
        return 0;
    if (sv.is_u64 || ev.is_u64)
        SKL2_CFAIL(ex, "E_CONST", ln,
            "unroll bounds exceed signed 64-bit range");
    if (ev.ival > sv.ival && (uint64_t)ev.ival - (uint64_t)sv.ival > 256ull)
        SKL2_CFAIL(ex, "E_COMPLEXITY", ln,
            "unroll trip count exceeds max 256");
    bounds[0] = sv.ival;
    bounds[1] = ev.ival;
    return 1;
}

static void expand_unroll_stmt(
    sk_expander_p ex,
    sk_cstp st,
    sk_cmpp rename,
    Skl2StmtList *out) {
    sk_mpp env_ = ex->env;
    sk_arp a_ = ex->a;
    int32_t ln = st->line;
    sk_cstr var = ren_name(rename, st->name);
    Skl2Expr *se = sub_expr(ex, st->e1, rename, ln), *ee = sub_expr(ex, st->e2, rename, ln);
    Skl2Map sub_ren = {0};
    map_copy_vals(rename, &sub_ren, st->name);
    int64_t bounds[2] = {0, 0};
    int32_t cb = eval_unroll_bounds(ex, se, ee, ln, bounds);
    if (cb && bounds[1] <= bounds[0]) {
        SK_MF(sub_ren);
        return;
    }
    SK_MS(sub_ren, st->name, mk_sval(a_, EXPR_IDENT, var));
    int32_t need_unroll = cb && (
        walk_stmts(&st->body, has_macro_or_constexpr_cb, ex) ||
        ex->active_arrays.len > 0u);
    if (need_unroll) {
        int32_t ln_ = st->line;
        sk_cstr var_ = ren_name(&sub_ren, st->name);
        int32_t had = skl2_map_has(env_, var_);
        sk_vp old = skl2_map_get(env_, var_);
        for (int64_t iv = bounds[0]; iv < bounds[1]; ++iv) {
            sk_mvp imv = ARENA_NEW(a_, Skl2MetaVal);
            *imv = (Skl2MetaVal){ .kind = META_INT, .ival = iv };
            skl2_map_set(env_, var_, imv);
            SK_MS(sub_ren, st->name, mk_int(a_, iv, 0u));
            sl_append_maybe_wrap(a_, out,
                expand_scoped_stmts(ex, &st->body, &sub_ren, var_), 1, ln_);
        }
        if (had)
            skl2_map_set(env_, var_, old); else {
            skl2_map_del(env_, var_);
        }
        SK_MF(sub_ren);
        return;
    }
    sk_stp ns = mk_stmt(a_, STMT_UNROLL, ln);
    ns->name = var;
    ns->e1 = se;
    ns->e2 = ee;
    ns->body = expand_scoped_stmts(ex, &st->body, &sub_ren, var);
    sl_append(out, ns);
    SK_MF(sub_ren);
}

static void expand_for_stmt(
    sk_expander_p ex,
    sk_cstp st,
    sk_cmpp rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    sk_cstr vname = ren_name(rename, st->name);
    Skl2Map sub_ren = {0};
    map_copy_vals(rename, &sub_ren, NULL);
    SK_MS(sub_ren, st->name, mk_sval(ex->a, EXPR_IDENT, vname));
    sk_stp ns = mk_stmt(ex->a, st->kind, ln);
    ns->storage = st->storage;
    ns->vtype = st->vtype;
    ns->name = vname;
    ns->e1 = sub_expr(ex, st->e1, rename, ln);
    Skl2Map saved_a = {0};
    map_copy_vals(&ex->active_arrays, &saved_a, NULL);
    skl2_map_del(&ex->active_arrays, vname);
    ns->e2 = sub_expr(ex, st->e2, &sub_ren, ln);
    ns->e3 = st->e3 ? sub_expr(ex, st->e3, rename, ln) : NULL;
    ns->step = mk_stmt(ex->a, STMT_ASSIGN, ln);
    ns->step->op = st->step->op;
    ns->step->e1 = sub_expr(ex, st->step->e1, &sub_ren, ln);
    ns->step->e2 = sub_expr(ex, st->step->e2, &sub_ren, ln);
    ns->body = expand_stmts(ex, &st->body, &sub_ren);
    SK_MF(ex->active_arrays);
    ex->active_arrays = saved_a;
    if (st->kind == STMT_FOR)
        lower_loop_cond(ex, &ns->e2, &ns->body, ln);
    SK_MF(sub_ren);
    sl_append(out, ns);
}

static void expand_other_stmt(
    sk_expander_p ex,
    sk_cstp st,
    sk_cmpp rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    sk_stp ns = mk_stmt(ex->a, st->kind, ln);
    ns->storage = st->storage;
    ns->vtype = st->vtype;
    ns->op = st->op;
    if (st->name)
        ns->name = ren_name(rename, st->name);
    if (st->e1)
        ns->e1 = sub_expr(ex, st->e1, rename, ln);
    if (st->e2)
        ns->e2 = sub_expr(ex, st->e2, rename, ln);
    if (st->kind == STMT_DECL || st->kind == STMT_SHARED)
        skl2_map_del(&ex->active_arrays, ns->name);
    if (st->kind == STMT_WHILE) {
        ns->body = expand_scoped_stmts(ex, &st->body, rename, NULL);
        lower_loop_cond(ex, &ns->e1, &ns->body, ln);
    }
    sl_append(out, ns);
}
