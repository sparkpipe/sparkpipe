static Skl2StmtList expand_stmts(
    Expander *ex,
    const Skl2StmtList *stmts,
    const Skl2Map *rename);

static void rename_macro_locals(
    Expander *ex,
    const Skl2MacroDef *md,
    Skl2Map *sub_ren) {
    Skl2Map m_locals = {0};
    walk_stmts(&md->body, collect_locals_cb, &m_locals);
    for (size_t l = 0u; l < m_locals.len; ++l) {
        const char *loc = m_locals.order[l];
        if (!is_in_list(loc, md->params, md->param_count)) {
            const char *an = skl2_arena_sprintf(ex->a, "__m%u_%s", ex->uid, loc);
            skl2_map_set(sub_ren, loc, mk_sval(ex->a, EXPR_IDENT, an));
        }
    }
    skl2_map_free(&m_locals);
}

static void expand_macro_call(
    Expander *ex,
    const Skl2Stmt *st,
    const Skl2Map *rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    const char *mn = st->e1->sval;
    if (is_in_list(mn, ex->mstack, ex->mdepth)) {
        skl2_fail(ex->err, "E_MACRO_RECURSION", ex->file, ln,
            "recursive macro expansion: %s", mn);
    }
    Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(ex->macros, mn);
    if (st->e1->arg_count != md->param_count) {
        skl2_fail(ex->err, "E_MACRO_ARITY", ex->file, ln,
            "macro %s expects %zu args, got %zu",
            mn, md->param_count, st->e1->arg_count);
    }
    ex->uid++;
    Skl2Map sub_ren = {0};
    map_copy_vals(rename, &sub_ren, NULL);
    size_t acap = md->param_count ? md->param_count : 1u;
    Skl2Expr **sargs = ARENA_ARR(ex->a, Skl2Expr *, acap);
    ex->in_macro_arg++;
    for (size_t p = 0u; p < md->param_count; ++p) {
        sargs[p] = sub_expr(ex, st->e1->args[p], rename, ln);
        skl2_map_set(&sub_ren, md->params[p], sargs[p]);
    }
    ex->in_macro_arg--;
    check_macro_arg_aliasing(ex, md, &sub_ren, sargs, ln);
    rename_macro_locals(ex, md, &sub_ren);
    if (ex->mdepth >= 63u) {
        skl2_fail(ex->err, "E_MACRO_RECURSION", ex->file, ln, "macro recursion too deep");
    }
    ex->mstack[ex->mdepth++] = mn;
    sl_consume(out, expand_stmts(ex, &md->body, &sub_ren));
    ex->mdepth--;
    skl2_map_free(&sub_ren);
}

static void expand_reg_array(
    Expander *ex,
    const Skl2Stmt *st,
    const Skl2Map *rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    const char *nm = ren_name(rename, st->name);
    int64_t szv = 0;
    char ebuf[256] = "";
    Skl2Expr *sxe = sub_expr(ex, st->e1, rename, ln);
    if (!eval_meta_int(ex->a, sxe, ex->env, &szv, ebuf, sizeof(ebuf))) {
        skl2_fail(ex->err, "E_CONST", ex->file, ln,
            "register array %s size must be compile-time constant: %s", nm, ebuf);
    }
    if (szv <= 0 || szv > 248) {
        skl2_fail(ex->err, "E_VEC_INDEX", ex->file, ln,
            "register array %s size %" PRId64 " out of range 1..248", nm, szv);
    }
    const char *pfx = nm;
    if (skl2_map_has(&ex->all_arrays, nm)) {
        pfx = skl2_arena_sprintf(ex->a, "__ra%u_%s", ++ex->uid, nm);
    }
    int64_t *nptr = ARENA_NEW(ex->a, int64_t);
    Skl2RegArr *rai = ARENA_NEW(ex->a, Skl2RegArr);
    *nptr = szv;
    *rai = (Skl2RegArr){ pfx, szv };
    skl2_map_set(&ex->active_arrays, nm, rai);
    skl2_map_set(&ex->all_arrays, pfx, nptr);
    for (int64_t k = 0; k < szv; ++k) {
        Skl2Stmt *ns = mk_stmt(ex->a, STMT_DECL, ln);
        ns->storage = st->storage;
        ns->vtype = st->vtype;
        ns->name = skl2_arena_sprintf(ex->a, "%s__%" PRId64, pfx, k);
        sl_append(out, ns);
    }
}

static void expand_if_stmt(
    Expander *ex,
    const Skl2Stmt *st,
    const Skl2Map *rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    Skl2Expr *cond = sub_expr(ex, st->e1, rename, ln);
    Skl2MetaVal cv;
    int32_t is_ce = (st->kind == STMT_IF_CONSTEXPR);
    int32_t is_if = (st->kind == STMT_IF);
    int32_t can_eval = is_ce || is_const_leaf(cond);
    if (can_eval && skl2_try_eval_meta(ex->a, cond, ex->env, &cv)) {
        const Skl2StmtList *chosen = skl2_meta_truthy(&cv) ? &st->body : &st->else_body;
        Skl2StmtList body = is_if
            ? expand_scoped_stmts(ex, chosen, rename, NULL)
            : expand_stmts(ex, chosen, rename);
        sl_append_maybe_wrap(ex->a, out, body, is_if, ln);
        return;
    }
    if (is_ce) {
        skl2_fail(ex->err, "E_CONST", ex->file, ln,
            "if constexpr condition is not compile-time constant");
    }
    Skl2StmtList tb = expand_scoped_stmts(ex, &st->body, rename, NULL);
    Skl2StmtList eb = expand_scoped_stmts(ex, &st->else_body, rename, NULL);
    sl_consume(out, lower_cond_if(ex, cond, tb, eb, ln));
}

static void unroll_const_body(
    Expander *ex,
    const Skl2Stmt *st,
    Skl2Map *sub_ren,
    Skl2StmtList *out,
    const int64_t *bounds) {
    int32_t ln = st->line;
    const char *var = ren_name(sub_ren, st->name);
    int32_t had = skl2_map_has(ex->env, var);
    void *old = skl2_map_get(ex->env, var);
    for (int64_t iv = bounds[0]; iv < bounds[1]; ++iv) {
        Skl2MetaVal *imv = ARENA_NEW(ex->a, Skl2MetaVal);
        *imv = (Skl2MetaVal){ .kind = META_INT, .ival = iv };
        skl2_map_set(ex->env, var, imv);
        skl2_map_set(sub_ren, st->name, mk_int(ex->a, iv, 0u));
        sl_append_maybe_wrap(ex->a, out,
            expand_scoped_stmts(ex, &st->body, sub_ren, var), 1, ln);
    }
    if (had) {
        skl2_map_set(ex->env, var, old);
    } else {
        skl2_map_del(ex->env, var);
    }
}

static int32_t eval_unroll_bounds(
    Expander *ex,
    Skl2Expr *se,
    Skl2Expr *ee,
    int32_t ln,
    int64_t *bounds) {
    Skl2MetaVal sv;
    Skl2MetaVal ev;
    int32_t ok_s = skl2_try_eval_meta(ex->a, se, ex->env, &sv);
    int32_t ok_e = ok_s && skl2_try_eval_meta(ex->a, ee, ex->env, &ev);
    if (!ok_e || sv.kind != META_INT || ev.kind != META_INT) {
        return 0;
    }
    if (sv.is_u64 || ev.is_u64) {
        skl2_fail(ex->err, "E_CONST", ex->file, ln,
            "unroll bounds exceed signed 64-bit range");
    }
    if (ev.ival > sv.ival && (uint64_t)ev.ival - (uint64_t)sv.ival > 256ull) {
        skl2_fail(ex->err, "E_COMPLEXITY", ex->file, ln,
            "unroll trip count exceeds max 256");
    }
    bounds[0] = sv.ival;
    bounds[1] = ev.ival;
    return 1;
}

static void expand_unroll_stmt(
    Expander *ex,
    const Skl2Stmt *st,
    const Skl2Map *rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    const char *var = ren_name(rename, st->name);
    Skl2Expr *se = sub_expr(ex, st->e1, rename, ln);
    Skl2Expr *ee = sub_expr(ex, st->e2, rename, ln);
    Skl2Map sub_ren = {0};
    map_copy_vals(rename, &sub_ren, st->name);
    int64_t bounds[2] = {0, 0};
    int32_t cb = eval_unroll_bounds(ex, se, ee, ln, bounds);
    if (cb && bounds[1] <= bounds[0]) {
        skl2_map_free(&sub_ren);
        return;
    }
    skl2_map_set(&sub_ren, st->name, mk_sval(ex->a, EXPR_IDENT, var));
    int32_t need_unroll = cb && (
        walk_stmts(&st->body, has_macro_or_constexpr_cb, ex) ||
        ex->active_arrays.len > 0u);
    if (need_unroll) {
        unroll_const_body(ex, st, &sub_ren, out, bounds);
        skl2_map_free(&sub_ren);
        return;
    }
    Skl2Stmt *ns = mk_stmt(ex->a, STMT_UNROLL, ln);
    ns->name = var;
    ns->e1 = se;
    ns->e2 = ee;
    ns->body = expand_scoped_stmts(ex, &st->body, &sub_ren, var);
    sl_append(out, ns);
    skl2_map_free(&sub_ren);
}

static void expand_for_stmt(
    Expander *ex,
    const Skl2Stmt *st,
    const Skl2Map *rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    const char *vname = ren_name(rename, st->name);
    Skl2Map sub_ren = {0};
    map_copy_vals(rename, &sub_ren, NULL);
    skl2_map_set(&sub_ren, st->name, mk_sval(ex->a, EXPR_IDENT, vname));
    Skl2Stmt *ns = mk_stmt(ex->a, st->kind, ln);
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
    skl2_map_free(&ex->active_arrays);
    ex->active_arrays = saved_a;
    if (st->kind == STMT_FOR) {
        lower_loop_cond(ex, &ns->e2, &ns->body, ln);
    }
    skl2_map_free(&sub_ren);
    sl_append(out, ns);
}

static void expand_other_stmt(
    Expander *ex,
    const Skl2Stmt *st,
    const Skl2Map *rename,
    Skl2StmtList *out) {
    int32_t ln = st->line;
    Skl2Stmt *ns = mk_stmt(ex->a, st->kind, ln);
    ns->storage = st->storage;
    ns->vtype = st->vtype;
    ns->op = st->op;
    if (st->name) {
        ns->name = ren_name(rename, st->name);
    }
    if (st->e1) {
        ns->e1 = sub_expr(ex, st->e1, rename, ln);
    }
    if (st->e2) {
        ns->e2 = sub_expr(ex, st->e2, rename, ln);
    }
    if (st->kind == STMT_DECL || st->kind == STMT_SHARED) {
        skl2_map_del(&ex->active_arrays, ns->name);
    }
    if (st->kind == STMT_WHILE) {
        ns->body = expand_scoped_stmts(ex, &st->body, rename, NULL);
        lower_loop_cond(ex, &ns->e1, &ns->body, ln);
    }
    sl_append(out, ns);
}
