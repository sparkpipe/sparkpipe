typedef struct {
    Skl2Err *err;
    sk_ct5 *refs, *mparams;
    sk_ch *owner, *file;
} DeadWalkCtx;

static int32_t is_unused_local_decl(const DeadWalkCtx *dc, const Skl2Stmt *st) {
    if (st->kind != STMT_DECL && st->kind != STMT_REG_ARRAY)
        return 0;
    if (skl2_map_has(dc->refs, st->name))
        return 0;
    return !dc->mparams || !skl2_map_has(dc->mparams, st->name);
}

static int32_t dead_walk(const DeadWalkCtx *, sk_ct11 *);

static int32_t dead_step_stmt(const DeadWalkCtx *dc, const Skl2Stmt *st) {
    if (st->kind == STMT_RETURN)
        return 1;
    if (st->kind == STMT_SHARED && !skl2_map_has(dc->refs, st->name)) {
        SKL2_CFAIL(dc, "E_DEAD_CODE", st->line,
            "unused shared array '%s' in %s", st->name, dc->owner);
    }
    if (is_unused_local_decl(dc, st)) {
        SKL2_CFAIL(dc, "E_DEAD_CODE", st->line,
            "unused local register '%s' in %s", st->name, dc->owner);
    }
    if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
        int32_t t1 = dead_walk(dc, &st->body), t2 = st->else_body.len ? dead_walk(dc, &st->else_body) : 0;
        return t1 && t2;
    }
    if (stmt_has_body(st->kind)) {
        (void)dead_walk(dc, &st->body);
    }
    return 0;
}

static int32_t dead_walk(const DeadWalkCtx *dc, sk_ct11 *block) {
    int32_t terminated = 0;
    for (size_t i = 0u; i < block->len; ++i) {
        const Skl2Stmt *st = block->items[i];
        if (terminated) {
            SKL2_CFAIL(dc, "E_DEAD_CODE", st->line,
                "unreachable statement after return in %s", dc->owner);
        }
        if (dead_step_stmt(dc, st)) {
            terminated = 1;
        }
    }
    return terminated;
}

typedef struct {
    Skl2Err *err;
    sk_ct5 *consts;
    sk_ch *owner, *file;
    int32_t ln;
} TernCtx;

static void tern_expr_cb(const Skl2Expr *e, void *ctx) {
    if (e->kind != EXPR_TERNARY)
        return;
    TernCtx *tc = (TernCtx *)ctx;
    Skl2Vec cr = {0}, cc = {0};
    walk_expr_refs(e->a, &cr, NULL, &cc, NULL);
    int32_t is_rt = cc.len > 0u;
    for (size_t i = 0u; !is_rt && i < cr.len; ++i) {
        if (!skl2_map_has(tc->consts, (sk_ch *)cr.items[i])) {
            is_rt = 1;
        }
    }
    skl2_vec_free(&cr);
    skl2_vec_free(&cc);
    if (!is_rt)
        return;
    Skl2Vec bc = {0};
    walk_expr_refs(e->b, NULL, NULL, &bc, NULL);
    walk_expr_refs(e->c, NULL, NULL, &bc, NULL);
    for (size_t i = 0u; i < bc.len; ++i) {
        sk_ch *cn = (sk_ch *)bc.items[i];
        if (is_mem_call_prefix(cn)) {
            skl2_vec_free(&bc);
            SKL2_CFAIL(tc, "E_EAGER_TERNARY_MEM", tc->ln,
                "runtime ternary evaluates memory op %s() eagerly in %s; use an if statement", cn, tc->owner);
        }
    }
    skl2_vec_free(&bc);
}

static void walk_stmt_tern(Skl2Err *err, sk_ct11 *stmts, Skl2Map *consts,
    sk_ch *owner, sk_ch *file) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        TernCtx tc = { err, consts, owner, file, st->line };
        walk_stmt_exprs(st, 0, tern_expr_cb, &tc);
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            walk_stmt_tern(err, &st->body, consts, owner, file);
            walk_stmt_tern(err, &st->else_body, consts, owner, file);
        } else if (st->kind == STMT_UNROLL) {
            int32_t had = skl2_map_has(consts, st->name);
            skl2_map_set(consts, st->name, (void *)1);
            walk_stmt_tern(err, &st->body, consts, owner, file);
            if (!had)
                skl2_map_del(consts, st->name);
        } else if (stmt_has_body(st->kind)) {
            walk_stmt_tern(err, &st->body, consts, owner, file);
        }
    }
}

static uint32_t sat2_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return s > 2u ? 2u : s;
}

static uint32_t sat2_mul(uint32_t a, uint32_t b) {
    uint32_t p = a * b;
    return p > 2u ? 2u : p;
}

typedef struct {
    sk_ct15 *m;
    uint32_t *counts, weight;
} ParamUseCtx;

typedef struct {
    sk_ct27 *unit;
    sk_ct5 *macro_uses;
    sk_ct15 *m;
    uint32_t *counts;
} MacroUseEnv;

static void param_use_expr_cb(const Skl2Expr *e, void *ctx) {
    if (e->kind != EXPR_IDENT)
        return;
    ParamUseCtx *pc = (ParamUseCtx *)ctx;
    for (size_t p = 0u; p < pc->m->param_count; ++p) {
        if (skl2_streq(e->sval, pc->m->params[p])) {
            pc->counts[p] = sat2_add(pc->counts[p], pc->weight);
        }
    }
}

static void count_sub_macro_call(const MacroUseEnv *me, const Skl2Expr *ce, uint32_t weight) {
    uint32_t *cc = skl2_map_get(me->macro_uses, ce->sval);
    Skl2MacroDef *sub = skl2_map_get(&me->unit->macros, ce->sval);
    size_t lim = sub->param_count < ce->arg_count ? sub->param_count : ce->arg_count;
    for (size_t a = 0u; a < ce->arg_count; ++a) {
        uint32_t aw = (a < lim && cc) ? sat2_mul(weight, cc[a]) : weight;
        ParamUseCtx pc = { me->m, me->counts, aw };
        walk_expr(ce->args[a], param_use_expr_cb, &pc);
    }
}

static int32_t is_loop_stmt_kind(Skl2StmtKind k) {
    return k == STMT_FOR || k == STMT_PIPELINE_FOR || k == STMT_WHILE || k == STMT_UNROLL;
}

static void count_for_hdr_uses(const MacroUseEnv *me, const Skl2Stmt *st, uint32_t w, uint32_t sub_w) {
    ParamUseCtx p1 = { me->m, me->counts, w };
    ParamUseCtx p2 = { me->m, me->counts, sub_w };
    walk_expr(st->e1, param_use_expr_cb, &p1);
    if (st->e3)
        walk_expr(st->e3, param_use_expr_cb, &p1);
    walk_expr(st->e2, param_use_expr_cb, &p2);
    if (st->step)
        walk_stmt_exprs(st->step, 0, param_use_expr_cb, &p2);
}

static void count_macro_param_uses(const MacroUseEnv *, sk_ct11 *, uint32_t);

static void count_one_stmt_uses(const MacroUseEnv *me, const Skl2Stmt *st, uint32_t weight) {
    if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(&me->unit->macros, st->e1->sval)) {
        count_sub_macro_call(me, st->e1, weight);
        return;
    }
    uint32_t sub_w = is_loop_stmt_kind(st->kind) ? sat2_mul(weight, 2u) : weight;
    if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        count_for_hdr_uses(me, st, weight, sub_w); else {
        ParamUseCtx pc = { me->m, me->counts, (st->kind == STMT_WHILE) ? sub_w : weight };
        walk_stmt_exprs(st, 0, param_use_expr_cb, &pc);
    }
    if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
        uint32_t cw = st->kind == STMT_IF_CONSTEXPR ? sat2_mul(weight, 2u) : weight;
        count_macro_param_uses(me, &st->body, cw);
        count_macro_param_uses(me, &st->else_body, cw);
    } else if (stmt_has_body(st->kind)) {
        count_macro_param_uses(me, &st->body, sub_w);
    }
}

static void count_macro_param_uses(const MacroUseEnv *me, sk_ct11 *stmts, uint32_t weight) {
    for (size_t i = 0u; i < stmts->len; ++i)
        count_one_stmt_uses(me, stmts->items[i], weight);
}

typedef struct {
    Skl2Err *err;
    sk_ct27 *unit;
    sk_ct5 *macro_uses;
    sk_ch *owner, *file;
} MeCtx;

static void check_me_arg_calls(const MeCtx *mc, sk_ct15 *md, size_t p,
    uint32_t uc, const Skl2Stmt *st) {
    Skl2Vec cs = {0};
    walk_expr_refs(st->e1->args[p], NULL, NULL, &cs, NULL);
    for (size_t c = 0u; c < cs.len; ++c) {
        sk_ch *cn = (sk_ch *)cs.items[c];
        if (is_load_call_prefix(cn) || is_store_call(cn)) {
            skl2_vec_free(&cs);
            SKL2_CFAIL(mc, "E_MACRO_MULTI_EVAL", st->line,
                "passing memory op %s() to %s-use param '%s' (%ux) of macro %s in %s; bind to a reg first",
                cn, uc == 0u ? "zero" : "multi", md->params[p], uc, st->e1->sval, mc->owner);
        }
    }
    skl2_vec_free(&cs);
}

static int32_t check_me_stmt_cb(const Skl2Stmt *st, void *ctx) {
    MeCtx *mc = (MeCtx *)ctx;
    int32_t is_mcall = st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL &&
        skl2_map_has(&mc->unit->macros, st->e1->sval);
    if (!is_mcall)
        return 0;
    sk_ch *mn = st->e1->sval;
    Skl2MacroDef *md = skl2_map_get(&mc->unit->macros, mn);
    uint32_t *counts = skl2_map_get(mc->macro_uses, mn);
    size_t lim = md->param_count < st->e1->arg_count ? md->param_count : st->e1->arg_count;
    for (size_t p = 0u; p < lim; ++p) {
        if (counts && counts[p] == 1u)
            continue;
        check_me_arg_calls(mc, md, p, counts ? counts[p] : 0u, st);
    }
    return 0;
}

static void compute_all_macro_uses(Skl2Arena *a, sk_ct27 *unit, Skl2Map *macro_uses) {
    for (size_t i = 0u; i < unit->macros.len; ++i) {
        sk_ch *mn = unit->macros.order[i];
        Skl2MacroDef *md = skl2_map_get(&unit->macros, mn);
        size_t cap = md->param_count ? md->param_count : 1u;
        skl2_map_set(macro_uses, mn, ARENA_ARR(a, uint32_t, cap));
    }
    for (size_t pass = 0u; pass < 4u; ++pass) {
        for (size_t i = 0u; i < unit->macros.len; ++i) {
            sk_ch *mn = unit->macros.order[i];
            Skl2MacroDef *md = skl2_map_get(&unit->macros, mn);
            uint32_t *cnt = skl2_map_get(macro_uses, mn);
            memset(cnt, 0, (md->param_count ? md->param_count : 1u) * sizeof(uint32_t));
            MacroUseEnv me = { unit, macro_uses, md, cnt };
            count_macro_param_uses(&me, &md->body, 1u);
        }
    }
}



typedef struct {
    uint64_t bits;
} OutDeclMask;

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ch *owner, *file;
    sk_ct5 *consts, *out_decls, *init_scope, *init_bound;
    sk_ci32 *loop_stack;
    size_t loop_depth;
    int32_t check_free;
} HygCtx;

static sk_ch *find_unbound_ref(sk_ct3 *rs, sk_ct5 *bd) {
    for (size_t r = 0u; r < rs->len; ++r) {
        if (!skl2_map_has(bd, (sk_ch *)rs->items[r]))
            return (sk_ch *)rs->items[r];
    }
    return NULL;
}

typedef struct {
    Skl2Map *sc, *bd;
    int32_t ln;
} HygFrame;

static void hyg_fail(const HygCtx *hc, HygFrame *hf, sk_ch *code, sk_ch *msg) {
    skl2_map_free(hf->sc);
    skl2_map_free(hf->bd);
    skl2_fail(hc->err, code, hc->file, hf->ln, "%s", msg);
}

static void hyg_collect_out_call(const Skl2Expr *ce, const OutDeclMask *odm, Skl2Map *bd, Skl2Vec *rs) {
    for (size_t ai = 0u; ai < ce->arg_count; ++ai) {
        int32_t is_out = ai < 64u && (odm->bits & (1ull << ai)) != 0ull && ce->args[ai]->kind == EXPR_IDENT;
        if (is_out)
            skl2_map_set(bd, ce->args[ai]->sval, (void *)1); else {
            walk_expr_refs(ce->args[ai], rs, NULL, NULL, NULL);
        }
    }
}

static sk_ch *hyg_check_stmt_free(const HygCtx *hc, const Skl2Stmt *st, Skl2Map *bd) {
    Skl2Vec rs = {0};
    int32_t is_od = st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL &&
        skl2_map_has(hc->out_decls, st->e1->sval);
    if (is_od) {
        OutDeclMask *odm = skl2_map_get(hc->out_decls, st->e1->sval);
        hyg_collect_out_call(st->e1, odm, bd, &rs);
    } else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
        walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
        if (st->e3)
            walk_expr_refs(st->e3, &rs, NULL, NULL, NULL);
    } else {
        RefCtx rc = { &rs, NULL, NULL, NULL };
        walk_stmt_exprs(st, 0, ref_expr_cb, &rc);
    }
    sk_ch *bad = find_unbound_ref(&rs, bd);
    skl2_vec_free(&rs);
    return bad;
}

static void hygiene_walk(const HygCtx *, sk_ct11 *, Skl2Map *);



static sk_ch *hyg_check_for_tail(const Skl2Stmt *st, sk_ct5 *lbd) {
    Skl2Vec rs = {0};
    walk_expr_refs(st->e2, &rs, NULL, NULL, NULL);
    if (st->step) {
        RefCtx rc = { &rs, NULL, NULL, NULL };
        walk_stmt_exprs(st->step, 0, ref_expr_cb, &rc);
    }
    sk_ch *bad = find_unbound_ref(&rs, lbd);
    skl2_vec_free(&rs);
    return bad;
}

static void hyg_init_loop_var(Skl2Arena *a, const HygCtx *hc, const Skl2Stmt *st,
    HygFrame *hf, Skl2Map *lsc_lbd) {
    if (skl2_map_has(hc->consts, st->name)) {
        sk_ch *lk = st->kind == STMT_UNROLL ? "unroll" : "loop";
        hyg_fail(hc, hf, "E_CONST_SHADOW",
            skl2_arena_sprintf(a, "%s var '%s' shadows const '%s' in %s", lk, st->name, st->name, hc->owner));
    }
    skl2_map_set(&lsc_lbd[0], st->name, (void *)1);
    if (!hc->check_free)
        return;
    map_copy_keys(hf->bd, &lsc_lbd[1]);
    skl2_map_set(&lsc_lbd[1], st->name, (void *)1);
    if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
        sk_ch *bad = hyg_check_for_tail(st, &lsc_lbd[1]);
        if (bad) {
            skl2_map_free(&lsc_lbd[0]);
            skl2_map_free(&lsc_lbd[1]);
            hyg_fail(hc, hf, "E_MACRO_HYGIENE",
                skl2_arena_sprintf(a, "%s references free variable '%s'; pass it as a parameter", hc->owner, bad));
        }
    }
}

static void hyg_step_loop(Skl2Arena *a, const HygCtx *hc, const Skl2Stmt *st, HygFrame *hf) {
    int32_t has_var = st->kind != STMT_WHILE;
    int32_t ls[64];
    Skl2Map lsc_lbd[2] = { {0}, {0} };
    if (has_var)
        hyg_init_loop_var(a, hc, st, hf, lsc_lbd);
    HygCtx sub = *hc;
    sk_ct5 *use_bd = has_var ? &lsc_lbd[1] : hf->bd;
    sub.init_scope = has_var ? &lsc_lbd[0] : NULL;
    sub.init_bound = hc->check_free ? use_bd : NULL;
    if (st->kind != STMT_UNROLL) {
        if (hc->loop_depth >= 63u) {
            skl2_map_free(&lsc_lbd[0]);
            skl2_map_free(&lsc_lbd[1]);
            hyg_fail(hc, hf, "E_COMPLEXITY", skl2_arena_sprintf(a, "loop nesting exceeds limit in %s", hc->owner));
        }
        if (hc->loop_depth)
            memcpy(ls, hc->loop_stack, hc->loop_depth * sizeof(*ls));
        ls[hc->loop_depth] = (int32_t)st->kind;
        sub.loop_stack = ls;
        sub.loop_depth = hc->loop_depth + 1u;
    }
    hygiene_walk(&sub, &st->body, NULL);
    skl2_map_free(&lsc_lbd[0]);
    skl2_map_free(&lsc_lbd[1]);
}

static void hyg_step_decl_or_brk(Skl2Arena *a, const HygCtx *hc, const Skl2Stmt *st, HygFrame *hf) {
    if (st->kind == STMT_BREAK) {
        if (!hc->loop_depth && !hc->check_free) {
            hyg_fail(hc, hf, "E_BREAK",
                skl2_arena_sprintf(a, "break statement outside of loop in %s", hc->owner));
        }
        if (hc->loop_depth && hc->loop_stack[hc->loop_depth - 1u] == STMT_PIPELINE_FOR) {
            hyg_fail(hc, hf, "E_PIPELINE_BREAK",
                skl2_arena_sprintf(a, "break is not allowed inside pipeline for in %s", hc->owner));
        }
        return;
    }
    if (skl2_map_has(hc->consts, st->name)) {
        hyg_fail(hc, hf, "E_CONST_SHADOW",
            skl2_arena_sprintf(a, "local '%s' shadows const '%s' in %s", st->name, st->name, hc->owner));
    }
    if (skl2_map_has(hf->sc, st->name)) {
        hyg_fail(hc, hf, "E_REDECL",
            skl2_arena_sprintf(a, "redeclaration of '%s' in same scope in %s", st->name, hc->owner));
    }
    skl2_map_set(hf->sc, st->name, (void *)1);
    if (hc->check_free)
        skl2_map_set(hf->bd, st->name, (void *)1);
}

static void hyg_dispatch_stmt(Skl2Arena *a, const HygCtx *hc, const Skl2Stmt *st, HygFrame *hf) {
    if (hc->check_free) {
        sk_ch *bad = hyg_check_stmt_free(hc, st, hf->bd);
        if (bad) {
            hyg_fail(hc, hf, "E_MACRO_HYGIENE",
                skl2_arena_sprintf(a, "%s references free variable '%s'; pass it as a parameter", hc->owner, bad));
        }
    }
    int32_t is_decl = st->kind == STMT_SHARED || st->kind == STMT_REG_ARRAY || st->kind == STMT_DECL;
    if (is_decl || st->kind == STMT_BREAK)
        hyg_step_decl_or_brk(a, hc, st, hf); else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
Skl2Map _i13_b1 = {0}, b2 = {0};
    HygCtx sub = *hc;
    sub.init_scope = NULL;
    sub.init_bound = hc->check_free ? (hf->bd) : NULL;
    hygiene_walk(&sub, &st->body, &_i13_b1);
    hygiene_walk(&sub, &st->else_body, &b2);
    if (st->kind == STMT_IF_CONSTEXPR && hc->check_free) {
        map_copy_keys(&_i13_b1, (hf->bd));
        map_copy_keys(&b2, (hf->bd));
    }
    skl2_map_free(&_i13_b1);
    skl2_map_free(&b2);
} else if (stmt_has_body(st->kind)) {
        hyg_step_loop(a, hc, st, hf);
    }
}

static void hygiene_walk(const HygCtx *hc, sk_ct11 *stmts, Skl2Map *out_bound) {
    Skl2Map sc = {0}, bd = {0};
    if (hc->init_scope)
        map_copy_keys(hc->init_scope, &sc);
    if (hc->init_bound)
        map_copy_keys(hc->init_bound, &bd);
    for (size_t i = 0u; i < stmts->len; ++i) {
        HygFrame hf = { &sc, &bd, stmts->items[i]->line };
        hyg_dispatch_stmt(hc->a, hc, stmts->items[i], &hf);
    }
    if (out_bound && hc->check_free)
        map_copy_keys(&bd, out_bound);
    skl2_map_free(&sc);
    skl2_map_free(&bd);
}

static int32_t collect_decl_names_cb(const Skl2Stmt *st, void *ctx) {
    if (st->kind == STMT_DECL || st->kind == STMT_REG_ARRAY)
        skl2_map_set((Skl2Map *)ctx, st->name, (void *)1);
    return 0;
}

static void build_macro_out_decls(Skl2Arena *a, sk_ct27 *unit, Skl2Map *out_decls) {
    for (size_t i = 0u; i < unit->macros.len; ++i) {
        sk_ch *mn = unit->macros.order[i];
        Skl2MacroDef *md = skl2_map_get(&unit->macros, mn);
        Skl2Map decls = {0};
        walk_stmts(&md->body, collect_decl_names_cb, &decls);
        uint64_t bits = 0u;
        for (size_t p = 0u; p < md->param_count && p < 64u; ++p) {
            if (skl2_map_has(&decls, md->params[p])) {
                bits |= (1ull << p);
            }
        }
        if (bits) {
            OutDeclMask *odm = ARENA_NEW(a, OutDeclMask);
            odm->bits = bits;
            skl2_map_set(out_decls, mn, odm);
        }
        skl2_map_free(&decls);
    }
}

static void check_hygiene(Skl2Arena *a, Skl2Err *err, sk_ct27 *unit) {
    Skl2Map consts = {0}, globals_ok = {0};
    Skl2Map out_decls = {0};
    map_copy_keys(&unit->consts, &consts);
    map_copy_keys(&unit->consts, &globals_ok);
    map_copy_keys(&unit->codecs, &globals_ok);
    map_copy_keys(&unit->epilogues, &globals_ok);
    build_macro_out_decls(a, unit, &out_decls);
    UnitOwner o;
    for (size_t oi = 0u; unit_owner_at(unit, oi, &o); ++oi) {
        Skl2Map sc = {0}, bd = {0};
        if (o.is_macro) {
            map_copy_keys(&globals_ok, &bd);
            map_add_strs(&sc, o.md->params, o.md->param_count);
            map_add_strs(&bd, o.md->params, o.md->param_count);
        } else {
            for (size_t p = 0u; p < o.kd->param_count; ++p)
                skl2_map_set(&sc, o.kd->params[p].name, (void *)1);
        }
        char *owner = skl2_arena_sprintf(a, "%s %s", o.is_macro ? "macro" : "kernel", o.name);
        HygCtx hc = { a, err, owner, o.file, &consts, &out_decls, &sc, o.is_macro ? &bd : NULL, NULL, 0u, o.is_macro };
        hygiene_walk(&hc, o.body, NULL);
        skl2_map_free(&sc);
        skl2_map_free(&bd);
    }
    skl2_map_free(&consts);
    skl2_map_free(&globals_ok);
    skl2_map_free(&out_decls);
}

static void check_unused_unit_defs(Skl2Err *err, sk_ct27 *unit,
    sk_ct5 *all_calls, sk_ct5 *used_tpl) {
    for (size_t i = 0u; i < unit->macros.len; ++i) {
        sk_ch *mn = unit->macros.order[i];
        Skl2MacroDef *md = skl2_map_get(&unit->macros, mn);
        if (!skl2_map_has(all_calls, mn) && !md->attrs.has_export) {
            skl2_fail(err, "E_DEAD_CODE", md->file, md->line, "unused macro '%s'", mn);
        }
    }
    for (size_t i = 0u; i < unit->templates.len; ++i) {
        sk_ch *tn = unit->templates.order[i];
        Skl2KernelDef *k = skl2_map_get(&unit->templates, tn);
        if (!skl2_map_has(used_tpl, tn) && !k->attrs.has_export) {
            skl2_fail(err, "E_DEAD_CODE", k->file, k->line, "uninstantiated template kernel '%s'", tn);
        }
    }
    for (size_t i = 0u; i < unit->kernels.len; ++i) {
        Skl2KernelDef *k = (Skl2KernelDef *)unit->kernels.items[i];
        if (k->is_private)
            skl2_fail(err, "E_DEAD_CODE", k->file, k->line, "uninstantiated private kernel '%s'", k->name);
    }
}

static void check_one_owner_slop(Skl2Arena *a, Skl2Err *err, const UnitOwner *o,
    Skl2Map *all_calls, Skl2Vec *dup_vec) {
    sk_ch *kind = o->is_macro ? "macro" : "kernel";
    if (!o->is_macro && count_stmts(o->body) > SKL2_MAX_KERNEL_STMTS) {
        skl2_fail(err, "E_KERNEL_TOO_LONG", o->file, o->line,
            "kernel %s has %zu statements (max %u); compose with macro/codec/epilogue",
            o->name, count_stmts(o->body), SKL2_MAX_KERNEL_STMTS);
    }
    int32_t ccn = 0, depth = 0;
    ccn_and_depth(o->body, 0, &ccn, &depth);
    if ((uint32_t)(ccn + 1) > SKL2_MAX_CCN || (uint32_t)depth > SKL2_MAX_NESTING) {
        skl2_fail(err, "E_COMPLEXITY", o->file, o->line, "%s %s has CCN=%d (max %u) and nesting=%d (max %u)",
            kind, o->name, ccn + 1, SKL2_MAX_CCN, depth, SKL2_MAX_NESTING);
    }
    char *owner = skl2_arena_sprintf(a, "%s %s", kind, o->name);
    Skl2Map refs = {0}, mp = {0};
    collect_refs_and_calls(o->body, &refs, all_calls);
    if (o->is_macro)
        map_add_strs(&mp, o->md->params, o->md->param_count);
    DeadWalkCtx dc = { err, &refs, o->is_macro ? &mp : NULL, owner, o->file };
    (void)dead_walk(&dc, o->body);
    skl2_map_free(&refs);
    skl2_map_free(&mp);
    push_dup_item(a, dup_vec, owner, o->file, o->body);
}

void skl2_check_anti_slop(Skl2Arena *a, Skl2Err *err, sk_ct27 *unit, int32_t allow_unused_lib) {
    check_hygiene(a, err, unit);
    {
Skl2Map _i11_const_base = {0}, macro_uses = {0};
    map_copy_keys(&unit->consts, &_i11_const_base);
    map_copy_keys(&unit->codecs, &_i11_const_base);
    map_copy_keys(&unit->epilogues, &_i11_const_base);
    compute_all_macro_uses(a, unit, &macro_uses);
    UnitOwner _i11_o;
    for (size_t _i11_oi = 0u; unit_owner_at(unit, _i11_oi, &_i11_o); ++_i11_oi) {
        Skl2Map _i11_cm = {0};
        map_copy_keys(&_i11_const_base, &_i11_cm);
        if (_i11_o.is_macro)
            map_add_strs(&_i11_cm, _i11_o.md->params, _i11_o.md->param_count); else if (_i11_o.kd->tparam_count)
            map_add_strs(&_i11_cm, _i11_o.kd->tparams, _i11_o.kd->tparam_count);
        char *_i11_owner = skl2_arena_sprintf(a, "%s %s", _i11_o.is_macro ? "macro" : "kernel", _i11_o.name);
        walk_stmt_tern(err, _i11_o.body, &_i11_cm, _i11_owner, _i11_o.file);
        MeCtx mc = { err, unit, &macro_uses, _i11_owner, _i11_o.file };
        walk_stmts(_i11_o.body, check_me_stmt_cb, &mc);
        skl2_map_free(&_i11_cm);
    }
    skl2_map_free(&_i11_const_base);
    skl2_map_free(&macro_uses);
}
    Skl2Vec dup_vec = {0};
    Skl2Map all_calls = {0}, used_tpl = {0};
    for (size_t i = 0u; i < unit->instantiations.len; ++i)
        skl2_map_set(&used_tpl, ((Skl2InstDef *)unit->instantiations.items[i])->tpl_name, (void *)1);
    UnitOwner o;
    for (size_t oi = 0u; unit_owner_at(unit, oi, &o); ++oi) {
        check_one_owner_slop(a, err, &o, &all_calls, &dup_vec);
    }
    DupScanCtx dsc = { a, err, SKL2_DUP_WINDOW, 1, NULL, NULL, NULL, {0} };
    scan_dup_subtrees(&dsc, &dup_vec);
    if (!allow_unused_lib)
        check_unused_unit_defs(err, unit, &all_calls, &used_tpl);
    skl2_vec_free(&dup_vec);
    skl2_map_free(&all_calls);
    skl2_map_free(&used_tpl);
}

static void walk_dir_skl2(Skl2Arena *a, sk_ch *dir, Skl2Vec *out) {
    DIR *dp = opendir(dir);
    if (!dp)
        return;
    for (;;) {
        struct dirent *de = readdir(dp);
        if (!de)
            break;
        if (skl2_pipe_has("|.|..|", de->d_name))
            continue;
        char *full = skl2_arena_sprintf(a, "%s/%s", dir, de->d_name);
        struct stat st;
        if (stat(full, &st) != 0)
            continue;
        size_t n = strlen(de->d_name);
        if (S_ISDIR(st.st_mode)) {
            walk_dir_skl2(a, full, out);
        } else if (S_ISREG(st.st_mode) && n > 5u && skl2_streq(de->d_name + n - 5u, ".skl2")) {
            skl2_vec_push(out, full);
        }
    }
    closedir(dp);
}

typedef struct {
    sk_ch *pair;
    size_t count;
} PairCount;

static int32_t cmp_pair_desc(sk_cvd *a, sk_cvd *b) {
    const PairCount *pa = (const PairCount *)a, *pb = (const PairCount *)b;
    if (pa->count != pb->count)
        return pa->count > pb->count ? -1 : 1;
    return strcmp(pa->pair, pb->pair);
}

static void json_escape(Skl2Buf *out, sk_ch *s) {
    skl2_buf_push_u8(out, '"');
    for (sk_ch *p = s; p && *p; ++p) {
        if (*p == '"' || *p == '\\') {
            skl2_buf_push_u8(out, '\\');
            skl2_buf_push_u8(out, (uint8_t)*p);
        } else if (*p == '\n')
            skl2_buf_puts(out, "\\n"); else if (*p == '\r')
            skl2_buf_puts(out, "\\r"); else if (*p == '\t')
            skl2_buf_puts(out, "\\t"); else {
            skl2_buf_push_u8(out, (uint8_t)*p);
        }
    }
    skl2_buf_push_u8(out, '"');
}

static void json_str_vec_pretty(Skl2Buf *out, sk_ct3 *v, int32_t indent) {
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < v->len; ++i) {
        skl2_buf_printf(out, "%s\n%*s", i ? "," : "", indent + 2, "");
        json_escape(out, (sk_ch *)v->items[i]);
    }
    if (v->len)
        skl2_buf_printf(out, "\n%*s]", indent, ""); else {
        skl2_buf_push_u8(out, ']');
    }
}

static void json_str_map_pretty(Skl2Buf *out, sk_ct5 *m, int32_t indent) {
    size_t n = 0u;
    sk_ch **ks = map_sorted_keys(m, 0, &n);
    skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < n; ++i) {
        skl2_buf_printf(out, "%s\n%*s", i ? "," : "", indent + 2, "");
        json_escape(out, ks[i]);
        skl2_buf_puts(out, ": ");
        json_escape(out, (sk_ch *)skl2_map_get(m, ks[i]));
    }
    if (n) {
        skl2_buf_printf(out, "\n%*s}", indent, "");
    } else {
        skl2_buf_push_u8(out, '}');
    }
    skl2_xfree(ks);
}

static size_t count_text_lines(sk_ch *txt, size_t n) {
    size_t flines = 0u;
    for (size_t k = 0u; k < n; ++k) {
        if (txt[k] == '\n')
            flines++;
    }
    if (n && txt[n - 1u] != '\n')
        flines++;
    return flines;
}

typedef struct {
    Skl2Vec paths, items;
    Skl2Vec model_files;
    size_t total_lines, train_lines;
} AuditAcc;

static void audit_ingest_file(Skl2Arena *a, Skl2Err *err, sk_ch *p, size_t root_len, AuditAcc *ac) {
    static sk_ch *const kModelPfx[] = {
        "dsv41_", "k3_", "glm5next_", "glm52_", "ling_", "gemma4_", "hy4_", "mimo26_", "motif_"
    };
    size_t n = 0u;
    char *txt = skl2_read_file(p, &n);
    if (!txt)
        return;
    size_t flines = count_text_lines(txt, n);
    sk_ch *rel = (strlen(p) > root_len && p[root_len] == '/') ? p + root_len + 1u : p;
    sk_ch *base = strrchr(p, '/');
    if (str_starts_with(rel, "train/")) {
        ac->train_lines += flines;
    } else
        ac->total_lines += flines;
    if (has_prefix_in(base ? base + 1 : p, kModelPfx, ARRAY_LEN(kModelPfx))) {
        skl2_vec_push(&ac->model_files, (void *)rel);
    }
    Skl2Unit *u = skl2_parse_slice(a, err, (Skl2SrcSlice){ txt, n }, p);
    skl2_xfree(txt);
    UnitOwner o;
    for (size_t oi = 0u; unit_owner_at(u, oi, &o); ++oi) {
        char *own = skl2_arena_sprintf(a, "%s %s", o.is_macro ? "macro" : "kernel", o.name);
        push_dup_item(a, &ac->items, own, rel, o.body);
    }
}

static void emit_top_dup_pairs(Skl2Buf *out_json, const PairCount *pcs, size_t n) {
    skl2_buf_puts(out_json, ",\n  \"top_dup_pairs\": [");
    size_t top_n = n < 12u ? n : 12u;
    for (size_t i = 0u; i < top_n; ++i) {
        skl2_buf_puts(out_json, i ? ",\n    [\n      " : "\n    [\n      ");
        json_escape(out_json, pcs[i].pair);
        skl2_buf_printf(out_json, ",\n      %zu\n    ]", pcs[i].count);
    }
    skl2_buf_puts(out_json, top_n ? "\n  ]" : "]");
}

void skl2_audit_repo(Skl2Arena *a, Skl2Err *err, sk_ch *root_dir, Skl2Buf *out_json) {
    AuditAcc ac = {0};
    walk_dir_skl2(a, root_dir, &ac.paths);
    if (ac.paths.len > 1u)
        qsort(ac.paths.items, ac.paths.len, sizeof(void *), skl2_str_cmp_ptr);
    size_t root_len = strlen(root_dir);
    while (root_len > 0u && root_dir[root_len - 1u] == '/')
        root_len--;
    for (size_t i = 0u; i < ac.paths.len; ++i)
        audit_ingest_file(a, err, (sk_ch *)ac.paths.items[i], root_len, &ac);
    Skl2Map dup_pairs = {0};
    size_t dup_total = 0u, dup_cross = 0u;
    DupScanCtx dsc = { a, NULL, SKL2_DUP_WINDOW, 1, &dup_total, &dup_cross, &dup_pairs, {0} };
    scan_dup_subtrees(&dsc, &ac.items);
    PairCount *pcs = dup_pairs.len ? ARENA_ARR(a, PairCount, dup_pairs.len) : NULL;
    for (size_t i = 0u; i < dup_pairs.len; ++i) {
        pcs[i] = (PairCount){ dup_pairs.order[i], *(size_t *)skl2_map_get(&dup_pairs, dup_pairs.order[i]) };
    }
    if (dup_pairs.len > 1u)
        qsort(pcs, dup_pairs.len, sizeof(*pcs), cmp_pair_desc);
    if (ac.model_files.len > 1u)
        qsort(ac.model_files.items, ac.model_files.len, sizeof(void *), skl2_str_cmp_ptr);
    skl2_buf_printf(out_json, "{\n  \"dup_cross\": %zu,\n  \"dup_total\": %zu,\n  \"files\": %zu,\n  \"model_files\": ",
        dup_cross, dup_total, ac.paths.len);
    json_str_vec_pretty(out_json, &ac.model_files, 2);
    emit_top_dup_pairs(out_json, pcs, dup_pairs.len);
    skl2_buf_printf(out_json, ",\n  \"total_lines\": %zu,\n  \"train_lines\": %zu\n}\n",
        ac.total_lines, ac.train_lines);
    skl2_vec_free(&ac.paths);
    skl2_vec_free(&ac.items);
    skl2_vec_free(&ac.model_files);
    skl2_map_free(&dup_pairs);
}
