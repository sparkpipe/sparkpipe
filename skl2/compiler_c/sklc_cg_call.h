#pragma once

typedef struct LoopMutReq {
    sk_cexp cond_e;
    sk_cslp body;
    sk_cstp step_st;
    sk_cstr skip;
    sk_i32p out_ldiv, out_lwdiv;
    int32_t has_cv;
} LoopMutReq;

static void reset_loop_mut_vars(sk_kcp kc, const sk_mpp bmut, sk_cstr skip)
{
    for (size_t i = 0u; i < bmut->len; ++i) {
        if (skip && skl2_streq(bmut->order[i], skip))
            continue;
        sk_vlp v = lookup_var(kc, bmut->order[i]);
        if (!v)
            continue;
        v->ver = ++kc->val_ver;
        v->pp_id = 0u;
        v->pp_src = 0u;
        v->xtid_base = NULL;
        v->is_tidx = 0u;
        v->is_lane = 0u;
        v->is_wid = 0u;
        v->has_cval = 0u;
        v->wslice_s = 0u;
        v->tlin_s = 0u;
        v->tlin_sh = 0u;
        if (kc->div_depth > 0u) {
            v->is_wuni = 0u;
            v->wuni_mask = 0u;
        }
        if (kc->div_depth > 0u || kc->wdiv_depth > 0u)
            v->is_wdiv = 1u;
    }
}

static void refine_loop_mut_req(sk_kcp kc, const LoopMutReq *r)
{
    Skl2Map bmut = {0};
    collect_assigned_stmts(r->body, &bmut);
    reset_loop_mut_vars(kc, &bmut, r->skip);
    int32_t ldiv = kc->div_depth > 0u, lwdiv = kc->wdiv_depth > 0u;
    push_scope(kc);
    for (int32_t pass = 0, chg = 1; pass < 8 && chg; ++pass) {
        chg = 0;
        if (!r->has_cv && r->cond_e) {
            mark_flag_chg(!expr_is_warp_uniform(kc, r->cond_e), &ldiv, &chg);
            mark_flag_chg(expr_is_warp_divergent_id(kc, r->cond_e), &lwdiv, &chg);
        }
        scan_loop_uni(kc, r->body, kc->div_depth > 0u, kc->wdiv_depth > 0u, &ldiv, &lwdiv, &ldiv, &lwdiv, &chg);
        if (r->step_st && !r->skip) {
            sk_stp sp = (sk_stp)r->step_st;
            Skl2StmtList ssl = { &sp, 1u, 1u };
            scan_loop_uni(kc, &ssl, kc->div_depth > 0u, kc->wdiv_depth > 0u, &ldiv, &lwdiv, &ldiv, &lwdiv, &chg);
        }
    }
    SK_MF(kc->scopes[--kc->scope_depth]);
    SK_MF(bmut);
    *r->out_ldiv = ldiv;
    *r->out_lwdiv = lwdiv;
}

#define refine_loop_mut(kc, ce, hc, bd, ss, sk, ld, lwd) \
    refine_loop_mut_req((kc), &(LoopMutReq){ (ce), (bd), (ss), (sk), (ld), (lwd), (hc) })

static int32_t is_top_if_break(sk_cstp st, int32_t in_if)
{
    if (in_if || st->kind != STMT_IF || st->else_body.len)
        return 0;
    return st->body.len == 1u && st->body.items[0]->kind == STMT_BREAK;
}

static int32_t stmts_have_nested_break(sk_cslp sl, int32_t in_if);

static int32_t stmt_has_nested_break(sk_cstp st, int32_t in_if)
{
    if (st->kind == STMT_BREAK)
        return in_if;
    if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
        if (is_top_if_break(st, in_if))
            return 0;
        return stmts_have_nested_break(&st->body, 1) || stmts_have_nested_break(&st->else_body, 1);
    }
    if (st->kind == STMT_UNROLL)
        return stmts_have_nested_break(&st->body, in_if);
    return 0;
}

static int32_t stmts_have_nested_break(sk_cslp sl, int32_t in_if)
{
    for (size_t i = 0u; i < sl->len; ++i) {
        if (stmt_has_nested_break(sl->items[i], in_if))
            return 1;
    }
    return 0;
}

static void mark_assign_lhs(sk_cstp st, sk_mpp assigned)
{
    sk_cexp lhs = st->e1;
    while (lhs && (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD))
        lhs = lhs->a;
    if (lhs && lhs->kind == EXPR_IDENT)
        skl2_map_set(assigned, lhs->sval, (sk_vp)1);
}

static int32_t collect_assigned_cb(sk_cstp st, sk_vp ctx)
{
    sk_mpp assigned = (sk_mpp)ctx;
    if (st->kind == STMT_ASSIGN)
        mark_assign_lhs(st, assigned);
    else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
        skl2_map_set(assigned, st->name, (sk_vp)1);
        if (st->step && st->step->kind == STMT_ASSIGN)
            mark_assign_lhs(st->step, assigned);
    }
    return 0;
}

static void collect_assigned_stmts(sk_cslp stmts, sk_mpp assigned)
{
    skl2_walk_stmts(stmts, collect_assigned_cb, assigned);
}

typedef struct PipeDepCtx {
    const sk_mpp forbid1, forbid2;
    sk_cstr forbid_nm;
    int32_t bad;
} PipeDepCtx;

static void pipe_dep_cb(sk_cexp e, sk_vp ctx)
{
    PipeDepCtx *pd = (PipeDepCtx *)ctx;
    if (e->kind != EXPR_IDENT)
        return;
    if (pd->forbid1 && skl2_map_has(pd->forbid1, e->sval))
        pd->bad = 1;
    else if (pd->forbid2 && skl2_map_has(pd->forbid2, e->sval))
        pd->bad = 1;
    else if (pd->forbid_nm && SK_SVEQ(e, pd->forbid_nm))
        pd->bad = 1;
}

static size_t count_pipe_load_decls(sk_cslp body)
{
    size_t loads = 0u;
    for (size_t i = 0u; i < body->len; ++i) {
        sk_cstp st = body->items[i];
        int32_t is_call = st->kind == STMT_DECL && st->e1 && st->e1->kind == EXPR_CALL;
        if (is_call && find_load_spec(st->e1->sval) != NULL)
            loads++;
        else
            break;
    }
    return loads;
}

static int32_t can_pipeline_loop(sk_cstr vtype, sk_cstr var, sk_cexp cond, sk_cstp step,
    sk_cslp body)
{
    if (type_regs(vtype) != 1u || SK_ISF32(vtype))
        return 0;
    int32_t ok_c = cond->kind == EXPR_BIN && E_OPEQ(cond, "<") && cond->a->kind == EXPR_IDENT;
    if (!ok_c || !SK_SVEQ(cond->a, var))
        return 0;
    int32_t ok_s = step != NULL && step->kind == STMT_ASSIGN && E_OPEQ(step, "+=");
    if (!ok_s || step->e1->kind != EXPR_IDENT || !SK_SVEQ(step->e1, var))
        return 0;
    size_t loads = count_pipe_load_decls(body);
    if (loads < 1u || loads >= body->len)
        return 0;
    Skl2Map body_mut = {0}, load_names = {0};
    collect_assigned_stmts(body, &body_mut);
    PipeDepCtx hc = { &body_mut, NULL, var, SK_MH(body_mut, var) };
    skl2_walk_expr(cond->b, pipe_dep_cb, &hc);
    skl2_walk_expr(step->e2, pipe_dep_cb, &hc);
    for (size_t i = 0u; !hc.bad && i < loads; ++i) {
        PipeDepCtx lc = { &body_mut, &load_names, NULL, 0 };
        skl2_walk_expr(body->items[i]->e1, pipe_dep_cb, &lc);
        if (lc.bad)
            hc.bad = 1;
        SK_MS(load_names, body->items[i]->name, (sk_vp)1);
    }
    SK_MF(body_mut);
    SK_MF(load_names);
    return !hc.bad;
}

static void emit_step_add(sk_kcp kc, sk_vlp dst_v, sk_vlp src_v, sk_cexp step_expr)
{
    push_temps(kc);
    Skl2MetaVal sc;
    if (try_eval_int(kc, step_expr, &sc)) {
        uint32_t imm = (uint32_t)((uint64_t)sc.ival & 0xFFFFFFFFu);
        emit_ri(kc, OP_IADD3_I, VR0(dst_v), VR0(src_v), imm, ISA_RZ);
    } else {
        uint32_t sr = EV0(kc, step_expr)->regs[0];
        emit_r3(kc, OP_IADD3_R, VR0(dst_v), VR0(src_v), sr, ISA_RZ, 0, PIPE_GEN);
    }
    POPT0(kc);
}

static void emit_pipe_loads(sk_kcp kc, sk_cstp st, size_t load_count, sk_mpp bank, int8_t bar)
{
    uint32_t bid = ++kc->batch_counter;
    push_temps(kc);
    for (size_t i = 0u; i < load_count; ++i) {
        sk_cstp ls = st->body.items[i];
        kc->cur_line = ls->line;
        check_arity(kc, ls->e1->sval, ls->e1->arg_count);
        emit_load_call(kc, ls->e1->sval, ls->e1->args, (sk_vlp)skl2_map_get(bank, ls->name), bar, bid);
    }
    POPT0(kc);
}

static void place_pipe_bar_wait(sk_kcp kc, size_t start_idx, const sk_mpp bank, int8_t bar)
{
    RegSet bregs;
    rset_clear(&bregs);
    for (size_t i = 0u; i < bank->len; ++i)
        op_add_val(&bregs, (sk_vlp)skl2_map_get(bank, bank->order[i]));
    uint8_t wmask = (uint8_t)(1u << (uint32_t)bar);
    for (size_t oi = start_idx; oi < kc->op_len; ++oi) {
        sk_opp op = kc->ops[oi];
        int32_t is_ctrl = op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar,
            touches = RS_INT(op->reads, bregs) || RS_INT(op->writes, bregs);
        if (!is_ctrl && !touches)
            continue;
        if (!is_ctrl && op->pred == ISA_PT)
            op->forced_wait |= wmask;
        else {
            sk_opp nop = MKNOP1(kc, wmask);
            insert_ops_at(kc, oi, &nop, 1u);
        }
        return;
    }
    emit_op(kc, OP_NOP);
    kc->ops[kc->op_len - 1u] = MKNOP1(kc, wmask);
}

static void compile_pipe_body(sk_kcp kc, sk_cstp st, size_t load_count, sk_mpp bank, int8_t bar)
{
    ValSnap *psnap = NULL;
    size_t psnap_n = snap_vals(kc, &psnap);
    push_scope(kc);
    for (size_t i = 0u; i < bank->len; ++i)
        bind_var(kc, bank->order[i], (sk_vlp)skl2_map_get(bank, bank->order[i]));
    push_scope(kc);
    size_t start_idx = kc->op_len;
    if (kc->loop_depth >= 64u)
        skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "loop nesting exceeds 64");
    kc->loop_end_stack[kc->loop_depth++] = "__PIPELINE__";
    for (size_t i = load_count; i < st->body.len; ++i)
        compile_stmt(kc, st->body.items[i]);
    kc->loop_depth--;
    place_pipe_bar_wait(kc, start_idx, bank, bar);
    pop_scope(kc);
    SK_MF(kc->scopes[--kc->scope_depth]);
    for (size_t i = 0u; i < psnap_n; ++i) {
        Val pv = *psnap[i].val;
        join_val_prov(kc, psnap[i].val, &psnap[i].s, &pv, !kc->div_depth,
            kc->div_depth > 0u || kc->wdiv_depth > 0u);
    }
    skl2_xfree(psnap);
}

static int32_t stmts_have_loop_exit(sk_cslp sl, int32_t inner);

static int32_t stmt_has_loop_exit(sk_cstp st, int32_t inner)
{
    if (st->kind == STMT_RETURN || (!inner && st->kind == STMT_BREAK))
        return 1;
    if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        return stmts_have_loop_exit(&st->body, inner) || stmts_have_loop_exit(&st->else_body, inner);
    if (st->kind == STMT_UNROLL)
        return stmts_have_loop_exit(&st->body, inner);
    if (st->kind == STMT_FOR || st->kind == STMT_WHILE || st->kind == STMT_PIPELINE_FOR)
        return stmts_have_loop_exit(&st->body, 1);
    return 0;
}

static int32_t stmts_have_loop_exit(sk_cslp sl, int32_t inner)
{
    for (size_t i = 0u; i < sl->len; ++i) {
        if (stmt_has_loop_exit(sl->items[i], inner))
            return 1;
    }
    return 0;
}

typedef struct PipeForCtx {
    sk_cstp st;
    sk_cexp limit_e, step_e;
    sk_vlp ivar, inext;
    size_t load_count;
    int32_t stages, raw_wu, wuni, wdiv;
    uint32_t bar;
    sk_cstr lbl_loop, lbl_end, lbl_reconv;
    Skl2Map banks[4];
    int8_t bars[4];
    sk_cstr epi_lbl[4][3];
} PipeForCtx;

static void emit_pipe_loads_with_iv(sk_kcp kc, PipeForCtx *p, int32_t slot)
{
    sk_cstp st_ = p->st;
    sk_mpp sc = &kc->scopes[kc->scope_depth - 1u];
    sk_vlp saved = skl2_map_get(sc, st_->name);
    skl2_map_set(sc, st_->name, p->inext);
    emit_pipe_loads(kc, st_, p->load_count, &p->banks[slot], p->bars[slot]);
    skl2_map_set(sc, st_->name, saved);
}

static void init_pipe_banks(sk_kcp kc, PipeForCtx *p)
{
    int32_t stages_ = p->stages;
    for (int32_t s = 0; s < stages_; ++s) {
        skl2_map_init(&p->banks[s]);
        p->bars[s] = (int8_t)(6 - stages_ + s);
    }
    for (size_t i = 0u; i < p->load_count; ++i) {
        sk_cstp ls = p->st->body.items[i];
        for (int32_t s = 0; s < stages_; ++s)
            SK_MS(p->banks[s], ls->name, AVAL0(kc, ls->vtype, 0));
    }
    p->lbl_loop = new_label(kc, "PLOOP");
    p->lbl_end = new_label(kc, "PEND");
    p->lbl_reconv = NULL;
    for (int32_t ph = 0; ph < stages_; ++ph) {
        for (int32_t d = 0; d < stages_ - 1; ++d)
            p->epi_lbl[ph][d] = new_label(kc, "PEPI");
    }
}

static void emit_pipe_prologue(sk_kcp kc, PipeForCtx *p)
{
    sk_vlp inext_ = p->inext;
    uint32_t ip = 0u;
    int32_t pre_ip = !p->wuni && expr_is_fast_alu(kc, p->limit_e);
    Skl2Expr var_id = { .kind = EXPR_IDENT, .sval = p->st->name };
    Skl2Expr init_cmp = { .kind = EXPR_BIN, .op = "<", .a = &var_id, .b = (sk_exp)p->limit_e };
    if (pre_ip) {
        push_temps(kc);
        ip = eval_cond(kc, &init_cmp, 1u + (kc->ifconv_pred++ % 6u));
        POPT0(kc);
    }
    if (!p->wuni)
        begin_bssy(kc, p->lbl_end, &p->bar, &p->lbl_reconv);
    if (!p->raw_wu)
        kc->div_depth++;
    if (p->wdiv)
        kc->wdiv_depth++;
    if (pre_ip)
        emit_bra(kc, p->lbl_end, ip, 1);
    else {
        push_temps(kc);
        uint32_t pr = eval_cond(kc, &init_cmp, 0u);
        emit_bra(kc, p->lbl_end, pr, 1);
        POPT0(kc);
    }
    emit_pipe_loads(kc, p->st, p->load_count, &p->banks[0], p->bars[0]);
    emit_step_add(kc, inext_, p->ivar, p->step_e);
    for (int32_t s = 1; s < p->stages - 1; ++s) {
        push_temps(kc);
        uint32_t pr = eval_cmp_val(kc, inext_, p->limit_e, "<", 0u);
        emit_bra(kc, p->epi_lbl[(s + 1) % p->stages][p->stages - 1 - s], pr, 1);
        POPT0(kc);
        emit_pipe_loads_with_iv(kc, p, s);
        emit_step_add(kc, inext_, inext_, p->step_e);
    }
}

static void emit_pipe_main_and_epi(sk_kcp kc, PipeForCtx *p)
{
    sk_vlp inext_ = p->inext, ivar_ = p->ivar;
    int32_t stages_ = p->stages;
    emit_label(kc, p->lbl_loop);
    for (int32_t ph = 0; ph < stages_; ++ph) {
        int32_t nxt = (ph + stages_ - 1) % stages_;
        push_temps(kc);
        uint32_t pr = eval_cmp_val(kc, inext_, p->limit_e, "<", 0u);
        emit_bra(kc, p->epi_lbl[ph][0], pr, 1);
        POPT0(kc);
        emit_pipe_loads_with_iv(kc, p, nxt);
        compile_pipe_body(kc, p->st, p->load_count, &p->banks[ph], p->bars[ph]);
        if (stages_ == 2)
            emit_mov_r(kc, VR0(ivar_), VR0(inext_));
        else
            emit_step_add(kc, ivar_, ivar_, p->step_e);
        emit_step_add(kc, inext_, inext_, p->step_e);
    }
    EBRA0(kc, p->lbl_loop, ISA_PT);
    for (int32_t ph = 0; ph < stages_; ++ph) {
        for (int32_t d = 0; d < stages_ - 1; ++d) {
            int32_t b = (ph + d) % stages_;
            emit_label(kc, p->epi_lbl[ph][d]);
            compile_pipe_body(kc, p->st, p->load_count, &p->banks[b], p->bars[b]);
            if (d + 1 < stages_ - 1)
                emit_step_add(kc, ivar_, ivar_, p->step_e);
        }
        if (ph + 1 < stages_)
            EBRA0(kc, p->lbl_end, ISA_PT);
    }
}

static void finish_pipe_for(sk_kcp kc, PipeForCtx *p)
{
    sk_mpp banks_ = p->banks;
    uint8_t pipe_mask = (uint8_t)(0x3Fu & ~((1u << (uint32_t)(6 - p->stages)) - 1u));
    if (p->wdiv)
        kc->wdiv_depth--;
    if (!p->raw_wu)
        kc->div_depth--;
    if (!p->wuni) {
        end_bssy(kc, p->lbl_end, p->bar, p->lbl_reconv);
        if (kc->op_len >= 2u && kc->ops[kc->op_len - 2u]->kind == OP_BSYNC)
            kc->ops[kc->op_len - 2u]->forced_wait |= pipe_mask;
    } else {
        emit_label(kc, p->lbl_end);
        emit_op(kc, OP_NOP);
        kc->ops[kc->op_len - 1u] = MKNOP1(kc, pipe_mask);
    }
    for (int32_t s = 0; s < p->stages; ++s) {
        for (size_t i = 0u; i < banks_[s].len; ++i) {
            sk_vlp v = SK_MG(banks_[s], banks_[s].order[i]);
            ra_free_regs(&kc->alloc, v->regs, v->nregs);
        }
        SK_MF(banks_[s]);
    }
    ra_free_regs(&kc->alloc, p->inext->regs, p->inext->nregs);
    pop_scope(kc);
}

static void compile_pipelined_for(sk_kcp kc, sk_cstp st)
{
    int32_t stages = st->e3 != NULL ? (int32_t)const_int_range(kc, st->e3, 2, 4, "pipeline stages") : 2;
    if (stages < 2 || stages > 4)
        return;
    PipeForCtx p;
    SK_ZERO(p);
    p.st = st;
    p.stages = stages;
    p.load_count = count_pipe_load_decls(&st->body);
    push_scope(kc);
    p.ivar = AVAL0(kc, st->vtype, 0);
    p.inext = AVAL0(kc, st->vtype, 0);
    bind_var(kc, st->name, p.ivar);
    push_temps(kc);
    eval_into(kc, st->e1, p.ivar);
    pop_temps(kc, p.ivar);
    p.limit_e = st->e2->b;
    p.step_e = st->step->e2;
    Skl2Map bmut = {0};
    collect_assigned_stmts(&st->body, &bmut);
    clear_mut_wuni(kc, &bmut, st->name);
    SK_MF(bmut);
    int32_t hdr_wu = expr_is_warp_uniform(kc, st->e1) && expr_is_warp_uniform(kc, p.limit_e);
    p.raw_wu = !kc->div_depth && hdr_wu && expr_is_warp_uniform(kc, p.step_e)
        && !stmts_have_loop_exit(&st->body, 0);
    p.wuni = p.raw_wu || kc->single_lane_depth > 0u;
    int32_t iv_wd = expr_is_warp_divergent_id(kc, st->e1) || expr_is_warp_divergent_id(kc, p.step_e);
    p.wdiv = kc->div_depth > 0u || kc->wdiv_depth > 0u || iv_wd || expr_is_warp_divergent_id(kc, p.limit_e);
    if (p.raw_wu) {
        p.ivar->is_wuni = 1u;
        p.inext->is_wuni = 1u;
    }
    if (iv_wd) {
        p.ivar->is_wdiv = 1u;
        p.inext->is_wdiv = 1u;
    }
    init_pipe_banks(kc, &p);
    emit_pipe_prologue(kc, &p);
    emit_pipe_main_and_epi(kc, &p);
    finish_pipe_for(kc, &p);
}

typedef struct UseWalk {
    sk_mpp idents, srs;
} UseWalk;

static void collect_use_expr_cb(sk_cexp e, sk_vp ctx)
{
    UseWalk *uw = (UseWalk *)ctx;
    if (e->kind == EXPR_IDENT)
        skl2_map_set(uw->idents, e->sval, (sk_vp)1);
    else if (e->kind == EXPR_CALL && is_sr_call(e->sval)) {
        skl2_map_set(uw->srs, e->sval, (sk_vp)1);
        if (SK_SVEQ(e, "warp_id"))
            skl2_map_set(uw->srs, "tid_x", (sk_vp)1);
    }
}

static int32_t collect_use_stmt_cb(sk_cstp st, sk_vp ctx)
{
    skl2_walk_stmt_exprs(st, 0, collect_use_expr_cb, ctx);
    return 0;
}

static void collect_stmt_uses(sk_cstp st, sk_mpp used_idents, sk_mpp used_srs)
{
    if (!st)
        return;
    sk_stp one = (sk_stp)st;
    Skl2StmtList sl = { &one, 1u, 1u };
    UseWalk uw = { used_idents, used_srs };
    skl2_walk_stmts(&sl, collect_use_stmt_cb, &uw);
}

static void prune_dead_map(sk_kcp kc, sk_mpp m, const sk_mpp last_use, size_t cur, int32_t le)
{
    Skl2Vec del;
    skl2_vec_init(&del);
    for (size_t i = 0u; i < m->len; ++i) {
        uintptr_t lu = (uintptr_t)skl2_map_get(last_use, m->order[i]);
        if (le ? (lu <= cur) : (lu == cur))
            SK_VP(del, (sk_vp)m->order[i]);
    }
    for (size_t i = 0u; i < del.len; ++i) {
        sk_cstr vn = del.items[i];
        sk_vlp v = skl2_map_get(m, vn);
        skl2_map_del(m, vn);
        if (v)
            free_if_unreferenced(kc, v);
    }
    SK_VF(del);
}

static void compile_scoped_stmts(sk_kcp kc, sk_cslp stmts)
{
    Skl2Map last_local;
    skl2_map_init(&last_local);
    for (size_t idx = 0u; idx < stmts->len; ++idx) {
        Skl2Map ui, us;
        skl2_map_init(&ui);
        skl2_map_init(&us);
        collect_stmt_uses(stmts->items[idx], &ui, &us);
        for (size_t i = 0u; i < ui.len; ++i)
            SK_MS(last_local, ui.order[i], (sk_vp)(uintptr_t)(idx + 1u));
        SK_MF(ui);
        SK_MF(us);
    }
    for (size_t idx = 0u; idx < stmts->len; ++idx) {
        sk_cstp st = stmts->items[idx];
        if (st->kind == STMT_DECL) {
            kc->cur_stmts = stmts;
            kc->cur_stmt_idx = idx;
            kc->cur_decl_last = (size_t)(uintptr_t)SK_MG(last_local, st->name);
        }
        compile_stmt(kc, st);
        kc->cur_stmts = NULL;
        prune_dead_map(kc, &kc->scopes[kc->scope_depth - 1u], &last_local, idx + 1u, 1);
    }
    SK_MF(last_local);
}

static sk_vlp try_alias_immut(sk_kcp kc, sk_cexp e, sk_cstr want_vt);

static sk_vlp try_alias_ident_sym(sk_kcp kc, sk_cstr name, sk_cstr want_vt, uint8_t want_n, int32_t want_f)
{
    sk_vlp sv = lookup_var(kc, name);
    if (sv) {
        int32_t ok_v = !sv->is_ureg && var_immut_for_decl(kc, name) && !sv->unset_mask;
        if (!ok_v || sv->nregs != want_n || (want_n == 1u && (SK_VTF32(sv)) != want_f))
            return NULL;
        sk_vlp av = skl2_arena_alloc(kc->a, sizeof(Val));
        *av = *sv;
        av->vtype = want_vt;
        av->is_temp = 0u;
        if (!SK_VTEQ(sv, want_vt) || SK_MH(kc->assigned_vars, name))
            av->has_cval = 0u;
        return av;
    }
    if (kc->kdef->regs >= 56u || !SK_MH(kc->param_offsets, name))
        return NULL;
    sk_pslp ps = SK_MG(kc->param_offsets, name);
    if (SK_VTEQ(ps, "blob"))
        return NULL;
    sk_vlp pv = get_param(kc, name, NULL);
    if (pv->nregs != want_n || (want_n == 1u && (SK_VTF32(pv)) != want_f))
        return NULL;
    sk_vlp av = skl2_arena_alloc(kc->a, sizeof(Val));
    *av = *pv;
    av->vtype = want_vt;
    av->is_temp = 0u;
    return av;
}

static sk_vlp try_alias_pair_slice(sk_kcp kc, sk_cstr src_name, int32_t o)
{
    sk_vlp sv = lookup_var(kc, src_name);
    int32_t ok = sv != NULL && !sv->is_ureg && var_immut_for_decl(kc, src_name);
    if (!ok || sv->unset_mask || sv->nregs < 4u)
        return NULL;
    sk_vlp av = skl2_arena_alloc(kc->a, sizeof(Val));
    av->vtype = "u32x2";
    av->nregs = 2u;
    VR0(av) = sv->regs[o];
    VR1(av) = sv->regs[o + 1];
    return av;
}

static sk_vlp try_alias_unary_call(sk_kcp kc, sk_cexp e, sk_cstr want_vt, uint8_t want_n, int32_t want_f)
{
    int32_t as_fp = SK_SVEQ(e, "u32_as_f32") && want_f,
        as_int = SK_SVEQ(e, "f32_as_u32") && !want_f;
    if ((as_fp || as_int) && want_n == 1u) {
        sk_vlp sv = try_alias_immut(kc, EA0(e), want_f ? "u32" : "f32");
        if (!sv)
            return NULL;
        sv->vtype = want_vt;
        sv->has_cval = 0u;
        return sv;
    }
    int32_t is_pair = SK_SVEQ(e, "lo_u32x2") || SK_SVEQ(e, "hi_u32x2");
    if (is_pair && skl2_streq(want_vt, "u32x2") && EA0(e)->kind == EXPR_IDENT)
        return try_alias_pair_slice(kc, EA0(e)->sval, e->sval[0] == 'l' ? 0 : 2);
    int32_t is_half = SK_SVEQ(e, "u64_lo") || SK_SVEQ(e, "u64_hi");
    if (is_half && !want_f && want_n == 1u) {
        sk_vlp sv = try_alias_immut(kc, EA0(e), "u64");
        if (!sv)
            return NULL;
        sk_vlp av = make_lane_val(kc, sv, SK_SVEQ(e, "u64_hi"));
        av->vtype = want_vt;
        return av;
    }
    return NULL;
}

static sk_vlp try_alias_immut(sk_kcp kc, sk_cexp e, sk_cstr want_vt)
{
    uint8_t want_n = type_regs(want_vt);
    int32_t want_f = SK_ISF32(want_vt);
    if (e->kind == EXPR_IDENT)
        return try_alias_ident_sym(kc, e->sval, want_vt, want_n, want_f);
    if ((e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) && want_n == 1u && e->a->kind == EXPR_IDENT) {
        sk_vlp sv = lookup_var(kc, e->a->sval);
        int32_t ok = sv != NULL && !sv->is_ureg && var_immut_for_decl(kc, e->a->sval) && !sv->unset_mask;
        if (!ok || (strncmp(sv->vtype, "f32", sizeof("f32") - 1u) == 0) != want_f)
            return NULL;
        sk_vlp av = make_lane_val(kc, sv, vec_idx(kc, sv, e->kind == EXPR_FIELD, e->sval, e->b));
        av->vtype = want_vt;
        return av;
    }
    if (e->kind == EXPR_CALL && e->arg_count == 1u)
        return try_alias_unary_call(kc, e, want_vt, want_n, want_f);
    if (e->kind == EXPR_CALL && want_n >= 2u && e->arg_count == want_n) {
        int32_t u64_p = SK_SVEQ(e, "u64_pack") && SK_ISU64(want_vt),
            vec_p = strncmp(e->sval, "pack_", sizeof("pack_") - 1u) == 0 && skl2_streq(e->sval + 5, want_vt);
        if (u64_p || vec_p)
            return try_alias_pack(kc, want_vt, e->args, want_n, 1);
    }
    return NULL;
}

