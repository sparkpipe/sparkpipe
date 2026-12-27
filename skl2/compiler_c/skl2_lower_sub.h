#include "skl2_lower_expand.h"

static Skl2StmtList expand_stmts(Expander *ex, const Skl2StmtList *stmts, const Skl2Map *rename) {
    Skl2StmtList out = {0};
    int32_t err_ln = stmts->len ? stmts->items[0]->line : 1;
    if (++ex->stmt_depth > SKL2_MAX_AST_DEPTH) {
        skl2_fail(ex->err, "E_COMPLEXITY", ex->file, err_ln, "statement nesting exceeds 128 levels");
    }
    ex->expanded_stmts += stmts->len;
    if (ex->expanded_stmts > 16384u) {
        skl2_fail(ex->err, "E_COMPLEXITY", ex->file, err_ln, "expanded statement count exceeds 16384");
    }
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        int32_t is_macro = st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL &&
            skl2_map_has(ex->macros, st->e1->sval);
        if (is_macro) {
            expand_macro_call(ex, st, rename, &out);
        } else if (st->kind == STMT_REG_ARRAY) {
            expand_reg_array(ex, st, rename, &out);
        } else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            expand_if_stmt(ex, st, rename, &out);
        } else if (st->kind == STMT_UNROLL) {
            expand_unroll_stmt(ex, st, rename, &out);
        } else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
            expand_for_stmt(ex, st, rename, &out);
        } else {
            expand_other_stmt(ex, st, rename, &out);
        }
    }
    ex->stmt_depth--;
    return out;
}

typedef struct {
    int32_t acq;
    int32_t rel;
    int32_t may_rel;
    int32_t exited;
    int32_t brk;
    int32_t brk_noacq;
    int32_t brk_may_rel;
} PdlState;

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2Map *env;
    const char *kname;
    const char *file;
} PdlCtx;

static void pdl_scan_expr_calls(const PdlCtx *pc, const Skl2Expr *e, int32_t ln, PdlState *cur) {
    if (e == NULL) {
        return;
    }
    Skl2Vec calls = {0};
    walk_expr_refs(e, NULL, NULL, &calls, NULL);
    for (size_t c = 0u; c < calls.len; ++c) {
        const char *cn = (const char *)calls.items[c];
        if (is_pdl_wait(cn)) {
            cur->acq = 1;
        } else if (is_pdl_release(cn)) {
            cur->rel = 1;
            cur->may_rel = 1;
        } else if (is_store_call(cn) && (!cur->acq || cur->may_rel)) {
            skl2_vec_free(&calls);
            const char *why = !cur->acq ? "before acqbulk()/pdl_wait()" : "after preexit()/pdl_release()";
            skl2_fail(pc->err, "E_PDL_HAZARD", pc->file, ln,
                "PDL kernel %s performs global write %s() %s", pc->kname, cn, why);
        }
    }
    skl2_vec_free(&calls);
}

static PdlState pdl_step_lowered(const PdlCtx *pc, const Skl2StmtList *stmts, PdlState cur);

static PdlState pdl_merge_branches(PdlState s1, PdlState s2, PdlState cur) {
    int32_t ba = s1.brk || s2.brk;
    int32_t bna = (s1.brk_noacq || s2.brk_noacq) || ((s1.brk && !s2.acq) || (s2.brk && !s1.acq));
    int32_t bmr = (s1.brk_may_rel || s2.brk_may_rel) || ((s1.brk && s2.may_rel) || (s2.brk && s1.may_rel));
    if (s1.exited && s2.exited) {
        return (PdlState){ s1.acq && s2.acq, s1.rel && s2.rel, s1.may_rel || s2.may_rel, 1, ba, bna, bmr };
    }
    if (s1.exited) {
        cur.acq = s2.acq;
        cur.rel = s2.rel;
        cur.may_rel = s2.may_rel;
    } else if (s2.exited) {
        cur.acq = s1.acq;
        cur.rel = s1.rel;
        cur.may_rel = s1.may_rel;
    } else {
        cur.acq = s1.acq && s2.acq;
        cur.rel = s1.rel && s2.rel;
        cur.may_rel = s1.may_rel || s2.may_rel;
    }
    cur.brk |= ba;
    cur.brk_noacq |= bna;
    cur.brk_may_rel |= bmr;
    return cur;
}

static PdlState pdl_step_if(const PdlCtx *pc, const Skl2Stmt *st, PdlState cur) {
    Skl2MetaVal cv;
    if (skl2_try_eval_meta(pc->a, st->e1, pc->env, &cv)) {
        return pdl_step_lowered(pc, skl2_meta_truthy(&cv) ? &st->body : &st->else_body, cur);
    }
    PdlState s1 = pdl_step_lowered(pc, &st->body, cur);
    PdlState s2 = st->else_body.len ? pdl_step_lowered(pc, &st->else_body, cur) : cur;
    return pdl_merge_branches(s1, s2, cur);
}

static PdlState pdl_step_unroll(const PdlCtx *pc, const Skl2Stmt *st, PdlState cur) {
    Skl2MetaVal sv;
    Skl2MetaVal ev;
    int32_t ok = skl2_try_eval_meta(pc->a, st->e1, pc->env, &sv) &&
        skl2_try_eval_meta(pc->a, st->e2, pc->env, &ev);
    int32_t cb = ok && sv.kind == META_INT && ev.kind == META_INT;
    if (cb && ev.ival <= sv.ival) {
        return cur;
    }
    int32_t trips = (!cb || ev.ival - sv.ival > 1) ? 2 : 1;
    for (int32_t t = 0; t < trips && !cur.exited; ++t) {
        cur = pdl_step_lowered(pc, &st->body, cur);
    }
    return cur;
}

static PdlState pdl_step_loop(const PdlCtx *pc, const Skl2Stmt *st, PdlState cur) {
    PdlState sub = pdl_step_lowered(pc, &st->body, (PdlState){ cur.acq, cur.rel, cur.may_rel, 0, 0, 0, 0 });
    if (!sub.exited && st->step) {
        pdl_scan_expr_calls(pc, st->step->e1, st->line, &sub);
        pdl_scan_expr_calls(pc, st->step->e2, st->line, &sub);
    }
    if (!sub.exited && sub.may_rel) {
        (void)pdl_step_lowered(pc, &st->body, sub);
        pdl_scan_expr_calls(pc, st->e1, st->line, &sub);
        pdl_scan_expr_calls(pc, st->e2, st->line, &sub);
        cur.may_rel = 1;
    }
    if (sub.brk_noacq) {
        cur.acq = 0;
    }
    if (sub.brk_may_rel) {
        cur.may_rel = 1;
    }
    return cur;
}

static PdlState pdl_step_one_stmt(const PdlCtx *pc, const Skl2Stmt *st, PdlState cur) {
    pdl_scan_expr_calls(pc, st->e1, st->line, &cur);
    pdl_scan_expr_calls(pc, st->e2, st->line, &cur);
    pdl_scan_expr_calls(pc, st->e3, st->line, &cur);
    switch (st->kind) {
    case STMT_RETURN:
        if (!cur.rel) {
            skl2_fail(pc->err, "E_PDL_HAZARD", pc->file, st->line,
                "PDL kernel %s returns without calling preexit()/pdl_release()", pc->kname);
        }
        cur.exited = 1;
        return cur;
    case STMT_BREAK:
        cur.brk = 1;
        cur.brk_noacq |= !cur.acq;
        cur.brk_may_rel |= cur.may_rel;
        cur.exited = 1;
        return cur;
    case STMT_IF:
    case STMT_IF_CONSTEXPR:
        return pdl_step_if(pc, st, cur);
    case STMT_UNROLL:
        return pdl_step_unroll(pc, st, cur);
    default:
        return stmt_has_body(st->kind) ? pdl_step_loop(pc, st, cur) : cur;
    }
}

static PdlState pdl_step_lowered(const PdlCtx *pc, const Skl2StmtList *stmts, PdlState cur) {
    for (size_t i = 0u; i < stmts->len && !cur.exited; ++i) {
        cur = pdl_step_one_stmt(pc, stmts->items[i], cur);
    }
    return cur;
}

static void check_pdl_lowered(Skl2Arena *a, Skl2Err *err, const Skl2LoweredKernel *lk, const Skl2Map *env) {
    Skl2Map refs = {0};
    Skl2Map calls = {0};
    collect_refs_and_calls(&lk->body, &refs, &calls);
    int32_t has_pdl = lk->pdl;
    for (size_t i = 0u; i < calls.len && !has_pdl; ++i) {
        if (is_pdl_wait(calls.order[i]) || is_pdl_release(calls.order[i])) {
            has_pdl = 1;
        }
    }
    skl2_map_free(&refs);
    skl2_map_free(&calls);
    if (!has_pdl) {
        return;
    }
    PdlCtx pc = { a, err, env, lk->name, lk->file };
    PdlState end = pdl_step_lowered(&pc, &lk->body, (PdlState){0});
    if (!end.exited && !end.rel) {
        skl2_fail(err, "E_PDL_HAZARD", lk->file, lk->line,
            "PDL kernel %s exits without calling preexit()/pdl_release()", lk->name);
    }
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2KernelDef *kdef;
    const char *name;
    Skl2Map *env;
    const Skl2Map *macros;
} LowerKernJob;

static void eval_blob_bounds(const LowerKernJob *job, const Skl2ParamDef *pd, Skl2LoweredParam *lp) {
    char ebuf[256] = "";
    int64_t bb = 0;
    int64_t ba = 0;
    if (!eval_meta_int(job->a, pd->blob_bytes, job->env, &bb, ebuf, sizeof(ebuf)) ||
        !eval_meta_int(job->a, pd->blob_align, job->env, &ba, ebuf, sizeof(ebuf))) {
        skl2_fail(job->err, "E_CONST", job->kdef->file, job->kdef->line,
            "kernel %s blob param const eval failed: %s", job->name, ebuf);
    }
    int32_t bad_al = ba <= 0 || ba > 128 || (ba & (ba - 1)) != 0;
    if (bb <= 0 || bad_al) {
        skl2_fail(job->err, "E_PARAM_BOUNDS", job->kdef->file, job->kdef->line,
            "kernel %s blob %s invalid size/align (%" PRId64 ", %" PRId64 ")", job->name, pd->name, bb, ba);
    }
    if (bb > 0x3FFF) {
        skl2_fail(job->err, "E_ELF", job->kdef->file, job->kdef->line,
            "kernel %s blob %s exceeds 16383 bytes (%" PRId64 ")", job->name, pd->name, bb);
    }
    lp->blob_bytes = (uint32_t)bb;
    lp->blob_align = (uint32_t)ba;
}

static void lower_kernel_params(const LowerKernJob *job, Skl2LoweredKernel *lk) {
    char ebuf[256] = "";
    for (size_t i = 0u; i < job->kdef->param_count; ++i) {
        const Skl2ParamDef *pd = &job->kdef->params[i];
        if (pd->cond) {
            Skl2MetaVal cv;
            if (!skl2_eval_meta(job->a, pd->cond, job->env, &cv, ebuf, sizeof(ebuf))) {
                skl2_fail(job->err, "E_CONST", job->kdef->file, job->kdef->line,
                    "kernel %s header const eval failed: %s", lk->name, ebuf);
            }
            if (!skl2_meta_truthy(&cv)) {
                continue;
            }
        }
        Skl2LoweredParam lp = { pd->name, pd->type, pd->is_ptr, pd->is_blob, 0u, 0u };
        if (pd->is_blob) {
            eval_blob_bounds(job, pd, &lp);
        }
        lk->params[lk->param_count++] = lp;
    }
}

static void eval_kernel_bounds(const LowerKernJob *job, Skl2LoweredKernel *lk) {
    const Skl2KernelDef *kdef = job->kdef;
    char ebuf[256] = "";
    int64_t bv = 0;
    int64_t rv = 0;
    if (!eval_meta_int(job->a, kdef->block_expr, job->env, &bv, ebuf, sizeof(ebuf)) ||
        !eval_meta_int(job->a, kdef->regs_expr, job->env, &rv, ebuf, sizeof(ebuf))) {
        skl2_fail(job->err, "E_CONST", kdef->file, kdef->line,
            "kernel %s header const eval failed: %s", job->name, ebuf);
    }
    int32_t bad_blk = bv < 32 || bv > 1024 || (bv % 32) != 0;
    if (bad_blk || rv < 1 || rv > 255) {
        skl2_fail(job->err, "E_SYNTAX", kdef->file, kdef->line,
            "kernel %s invalid launch bounds [%" PRId64 ", %" PRId64 "]", job->name, bv, rv);
    }
    lk->block = (uint32_t)bv;
    lk->regs = (uint32_t)rv;
}

static Skl2LoweredKernel *lower_kernel(const LowerKernJob *job) {
    Skl2Arena *a = job->a;
    const Skl2KernelDef *kdef = job->kdef;
    Skl2LoweredKernel *lk = ARENA_NEW(a, Skl2LoweredKernel);
    *lk = (Skl2LoweredKernel){ .name = job->name, .file = kdef->file, .line = kdef->line,
        .pdl = kdef->attrs.has_pdl, .has_cluster = kdef->attrs.has_cluster,
        .cluster = { (uint32_t)kdef->attrs.cluster[0], (uint32_t)kdef->attrs.cluster[1],
            (uint32_t)kdef->attrs.cluster[2] } };
    if (kdef->param_count) {
        lk->params = ARENA_ARR(a, Skl2LoweredParam, kdef->param_count);
    }
    lower_kernel_params(job, lk);
    eval_kernel_bounds(job, lk);
    Expander ex = { .a = a, .err = job->err, .macros = job->macros, .env = job->env, .file = kdef->file };
    Skl2Map empty_ren = {0};
    lk->body = expand_stmts(&ex, &kdef->body, &empty_ren);
    skl2_map_free(&ex.active_arrays);
    lk->reg_arrays = ex.all_arrays;
    Skl2Map tern_consts = {0};
    map_copy_keys(job->env, &tern_consts);
    walk_stmt_tern(job->err, &lk->body, &tern_consts, skl2_arena_sprintf(a, "kernel %s", job->name), kdef->file);
    skl2_map_free(&tern_consts);
    check_pdl_lowered(a, job->err, lk, job->env);
    return lk;
}

static void validate_all_prim_policies(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit) {
    for (size_t i = 0u; i < unit->primitives.len; ++i) {
        Skl2Map *vers = (Skl2Map *)skl2_map_get(&unit->primitives, unit->primitives.order[i]);
        for (size_t j = 0u; j < vers->len; ++j) {
            Skl2PrimDef *pd = (Skl2PrimDef *)skl2_map_get(vers, vers->order[j]);
            Skl2KvVal *pv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
            Skl2KvVal *vv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
            if (pv && pv->kind == KV_POLICY && pv->policy) {
                validate_policy(a, err, pd, pv->policy, vv);
            }
        }
    }
}

static void bind_inst_tparams(Skl2Arena *a, Skl2Err *err, const Skl2InstDef *inst,
    const Skl2KernelDef *kd, Skl2Map *env) {
    if (!kd) {
        skl2_fail(err, "E_TEMPLATE", inst->file, inst->line, "unknown template '%s'", inst->tpl_name);
    }
    if (inst->arg_count != kd->tparam_count) {
        skl2_fail(err, "E_TEMPLATE", inst->file, inst->line,
            "template %s expects %zu args, got %zu", inst->tpl_name, kd->tparam_count, inst->arg_count);
    }
    char ebuf[256] = "";
    Skl2Map base_copy = {0};
    map_copy_vals(env, &base_copy, NULL);
    for (size_t p = 0u; p < kd->tparam_count; ++p) {
        Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal);
        if (!skl2_eval_meta(a, inst->args[p], &base_copy, mv, ebuf, sizeof(ebuf))) {
            skl2_map_free(&base_copy);
            skl2_fail(err, "E_CONST", inst->file, inst->line,
                "template arg %s for %s: %s", kd->tparams[p], inst->name, ebuf);
        }
        skl2_map_set(env, kd->tparams[p], mv);
    }
    skl2_map_free(&base_copy);
}

static void lower_target_at(Skl2Arena *a, Skl2Err *err, const Skl2LowerReq *req,
    size_t idx, Skl2Map *envs_and_seen) {
    const Skl2Unit *unit = req->unit;
    int32_t is_inst = idx < unit->instantiations.len;
    const Skl2InstDef *inst = is_inst ? (const Skl2InstDef *)unit->instantiations.items[idx] : NULL;
    const Skl2KernelDef *kd = is_inst
        ? (const Skl2KernelDef *)skl2_map_get(&unit->templates, inst->tpl_name)
        : (const Skl2KernelDef *)unit->kernels.items[idx - unit->instantiations.len];
    const char *raw_name = is_inst ? inst->name : kd->name;
    if (is_inst && (!kd || inst->arg_count != kd->tparam_count)) {
        bind_inst_tparams(a, err, inst, kd, &envs_and_seen[0]);
    }
    if (req->only_set && req->only_set->len && !skl2_map_has(req->only_set, raw_name)) {
        return;
    }
    Skl2Map env = {0};
    map_copy_vals(&envs_and_seen[0], &env, NULL);
    if (is_inst) {
        bind_inst_tparams(a, err, inst, kd, &env);
    }
    const char *kname = (req->renames && skl2_map_has(req->renames, raw_name))
        ? (const char *)skl2_map_get(req->renames, raw_name) : raw_name;
    if (skl2_map_has(&envs_and_seen[1], kname)) {
        skl2_fail(err, "E_DUP_DEF", is_inst ? inst->file : kd->file,
            is_inst ? inst->line : kd->line, "duplicate lowered kernel symbol '%s'", kname);
    }
    LowerKernJob job = { a, err, kd, kname, &env, &unit->macros };
    skl2_map_set(&envs_and_seen[1], kname, lower_kernel(&job));
    skl2_map_free(&env);
}

Skl2LoweredProg *skl2_lower_unit_req(Skl2Arena *a, Skl2Err *err, const Skl2LowerReq *req) {
    const Skl2Unit *unit = req->unit;
    skl2_check_anti_slop(a, err, unit, req->allow_unused_lib);
    validate_all_prim_policies(a, err, unit);
    Skl2Map es[2] = { {0}, {0} };
    resolve_consts(a, err, unit, &es[0]);
    size_t total = unit->instantiations.len + unit->kernels.len;
    for (size_t idx = 0u; idx < total; ++idx) {
        lower_target_at(a, err, req, idx, es);
    }
    Skl2LoweredProg *prog = ARENA_NEW(a, Skl2LoweredProg);
    for (size_t e = 0u; e < es[0].len; ++e) {
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_map_get(&es[0], es[0].order[e]);
        if (mv->kind == META_INT || mv->kind == META_FLOAT) {
            skl2_map_set(&prog->consts, es[0].order[e], mv);
        }
    }
    skl2_map_free(&es[0]);
    prog->kernel_count = es[1].len;
    if (es[1].len) {
        prog->kernels = ARENA_ARR(a, Skl2LoweredKernel *, es[1].len);
        for (size_t i = 0u; i < es[1].len; ++i) {
            prog->kernels[i] = (Skl2LoweredKernel *)skl2_map_get(&es[1], es[1].order[i]);
        }
    }
    skl2_map_free(&es[1]);
    return prog;
}
