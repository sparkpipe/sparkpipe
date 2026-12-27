#ifndef SKLC_CG_STMT_H
#define SKLC_CG_STMT_H

typedef struct {
    int32_t iv_clean;
    int32_t known_cond;
    int32_t raw_wu;
    int32_t wuni;
    int32_t lwdiv;
    uint32_t bar;
    uint32_t saved_tlt;
    uint32_t saved_ltd;
    const char *lbl_reconv;
} CgLoopCtx;

static uint32_t cg_clamp_tlin(int64_t ts) {
    if (ts <= 0) {
        return 0u;
    }
    if (ts > 0x7FFFFFFFll) {
        return 0x7FFFFFFFu;
    }
    return (uint32_t)ts;
}

static int32_t cg_ur_extra(const Skl2Expr *init_expr, uint8_t unr) {
    if (unr <= 1u) {
        return 4;
    }
    if (init_expr != NULL && init_expr->kind == EXPR_TERNARY) {
        return 15;
    }
    return 9;
}

static int32_t cg_ur_try_alloc(KernelCompiler *kc, const Skl2Expr *init_expr, uint8_t unr) {
    int32_t avail = (int32_t)__builtin_popcountll(~kc->ur_used & 0x7FFFFFFFFFFFFE00ull);
    int32_t need = (int32_t)unr + cg_ur_extra(init_expr, unr);
    if (avail < need) {
        return -1;
    }
    return (int32_t)kc_alloc_ur(kc, unr, unr, 9u, 0);
}

static void cg_ur_trim_reserve(KernelCompiler *kc, uint8_t unr) {
    if (kc->ur_reserve <= kc->ur_scratch) {
        return;
    }
    if (kc->ur_reserve > kc->ur_scratch + unr) {
        kc->ur_reserve = (uint8_t)(kc->ur_reserve - unr);
    } else {
        kc->ur_reserve = kc->ur_scratch;
    }
}

static int32_t cg_loop_div_enter(KernelCompiler *kc, const Skl2Expr *cond, const char *lbl_end, CgLoopCtx *lc) {
    int32_t pre = 0;
    lc->bar = 0u;
    lc->lbl_reconv = NULL;
    lc->saved_tlt = kc->tid_lt;
    lc->saved_ltd = kc->lt_depth;
    if (!lc->wuni && !lc->known_cond) {
        pre = expr_is_fast_alu(kc, cond) ? 1 : 0;
    }
    if (pre) {
        emit_div_bssy_cond(kc, cond, lbl_end, lbl_end, &lc->bar, &lc->lbl_reconv);
    } else if (!lc->wuni) {
        begin_bssy(kc, lbl_end, &lc->bar, &lc->lbl_reconv);
    }
    if (!lc->raw_wu) {
        kc->div_depth++;
    }
    if (lc->lwdiv) {
        kc->wdiv_depth++;
    }
    return pre;
}

static void cg_loop_div_leave(KernelCompiler *kc, const char *lbl_end, const CgLoopCtx *lc) {
    if (lc->lwdiv) {
        kc->wdiv_depth--;
    }
    if (!lc->raw_wu) {
        kc->div_depth--;
    }
    if (!lc->wuni) {
        end_bssy(kc, lbl_end, lc->bar, lc->lbl_reconv);
    } else {
        emit_label(kc, lbl_end);
    }
}

static void cg_stmt_shared(KernelCompiler *kc, const Skl2Stmt *st) {
    int64_t cnt = const_int(kc, st->e1, "shared array size");
    uint32_t eb;
    uint32_t align;
    uint32_t off;
    SmemEntry *se;
    if (cnt <= 0) {
        skl2_fail(kc->err, "E_SHARED", kc->file, kc->cur_line,
                  "shared array '%s' size must be positive (got %" PRId64 ")", st->name, cnt);
    }
    eb = 4u * (uint32_t)type_regs(st->vtype);
    align = (eb > 4u) ? eb : 4u;
    off = (kc->smem_bytes + align - 1u) / align * align;
    if (off > 131072u || (uint64_t)cnt > (131072ull - (uint64_t)off) / (uint64_t)eb) {
        skl2_fail(kc->err, "E_SHARED", kc->file, kc->cur_line,
                  "static shared memory exceeds 131072 bytes at '%s'", st->name);
    }
    se = (SmemEntry *)skl2_arena_alloc(kc->a, sizeof(SmemEntry));
    se->offset = off;
    se->vtype = st->vtype;
    se->elem_bytes = eb;
    se->count = (uint32_t)cnt;
    se->sym_id = (uint32_t)(kc->smem.len + 1u);
    skl2_map_set(&kc->smem, st->name, se);
    kc->smem_bytes = off + (uint32_t)cnt * eb;
}

static void cg_stmt_return(KernelCompiler *kc) {
    if (kc->div_depth > 0u || kc->wdiv_depth > 0u) {
        kc->cta_ret_div = 1u;
    }
    if (kc->div_depth > 0u) {
        kc->warp_ret_div = 1u;
    }
    if (kc->has_preexit && kc->bssy_depth == 0u) {
        emit_bra(kc, kc->epilogue_label, ISA_PT, 0);
        return;
    }
    if (kc->has_preexit) {
        emit_bar_op(kc, OP_PREEXIT, 0u, 8u, 0u);
    }
    emit_op(kc, OP_EXIT)->is_exit = 1u;
}

static void cg_stmt_unroll(KernelCompiler *kc, const Skl2Stmt *st) {
    int64_t sv = const_int(kc, st->e1, "unroll start");
    int64_t ev = const_int(kc, st->e2, "unroll end");
    int32_t had;
    void *old;
    if (ev > sv && (uint64_t)ev - (uint64_t)sv > 256ull) {
        skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "unroll trip count exceeds max 256");
    }
    had = skl2_map_has(&kc->consts, st->name);
    old = skl2_map_get(&kc->consts, st->name);
    for (int64_t iv = sv; iv < ev; ++iv) {
        Skl2MetaVal *mv;
        kc->unrolled_stmts += st->body.len;
        if (kc->unrolled_stmts > 16384u) {
            skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "unrolled statement count exceeds 16384");
        }
        mv = (Skl2MetaVal *)skl2_arena_alloc(kc->a, sizeof(Skl2MetaVal));
        mv->kind = META_INT;
        mv->ival = iv;
        skl2_map_set(&kc->consts, st->name, mv);
        push_scope(kc);
        for (size_t i = 0u; i < st->body.len; ++i) {
            const Skl2Stmt *ust = st->body.items[i];
            if (ust->kind == STMT_DECL) {
                kc->cur_stmts = &st->body;
                kc->cur_stmt_idx = i;
                kc->cur_decl_last = st->body.len;
            }
            compile_stmt(kc, ust);
            kc->cur_stmts = NULL;
        }
        pop_scope(kc);
    }
    if (had) {
        skl2_map_set(&kc->consts, st->name, old);
    } else {
        skl2_map_del(&kc->consts, st->name);
    }
}

static int32_t cg_decl_alloc_ur(KernelCompiler *kc, const Skl2Stmt *st, uint8_t unr, int32_t is_immut) {
    int32_t want_ur = can_promote_ureg_decl(kc, st, is_immut);
    int32_t dir_ur = -1;
    int32_t ur_slot = -1;
    if (want_ur && is_immut && st->e1 != NULL) {
        dir_ur = (int32_t)try_direct_uni_ur(kc, st->e1, unr, 1);
    }
    if (dir_ur >= 0) {
        return dir_ur;
    }
    if (want_ur) {
        ur_slot = cg_ur_try_alloc(kc, st->e1, unr);
    }
    if (ur_slot >= 0) {
        cg_ur_trim_reserve(kc, unr);
    }
    return ur_slot;
}

static int32_t cg_decl_is_sr(KernelCompiler *kc, const Skl2Stmt *st) {
    int32_t is_sr_u32 = 0;
    int32_t allow_name = 0;
    if (st->e1->kind == EXPR_CALL && is_sr_call(st->e1->sval)) {
        is_sr_u32 = (strcmp(st->vtype, "u32") == 0) ? 1 : 0;
    }
    if (!is_sr_u32) {
        return 0;
    }
    if (kc->kdef->regs < 56u || strcmp(st->e1->sval, "tid_x") == 0) {
        allow_name = 1;
    } else if (strcmp(st->e1->sval, "lane_id") == 0 || strcmp(st->e1->sval, "warp_id") == 0) {
        allow_name = 1;
    }
    return allow_name;
}

static void cg_set_u32_immut(KernelCompiler *kc, const Skl2Expr *e, Val *v, uint32_t ws) {
    int32_t tsh = 0;
    int64_t ts = expr_tlin_stride(kc, e, &tsh);
    if (tsh == 2) {
        tsh = (int32_t)(2u + ((++kc->tsh_seq) % 253u));
    }
    if (expr_is_tidx(kc, e)) {
        v->is_tidx = 1u;
    }
    v->xtid_base = expr_xtid_base(kc, e);
    if (expr_is_wid(kc, e)) {
        v->is_wid = 1u;
    }
    v->wslice_s = ws;
    v->tlin_s = cg_clamp_tlin(ts);
    v->tlin_sh = (uint8_t)tsh;
    v->pp_id = expr_pp_id(kc, e);
}

static void cg_decl_alias_meta(KernelCompiler *kc, const Skl2Stmt *st, Val *av) {
    if (kc->aliased_mut) {
        av->is_mut_alias = 1u;
    }
    if (expr_is_warp_uniform(kc, st->e1)) {
        av->is_wuni = 1u;
        av->wuni_mask = ~0u;
    } else if (av->nregs == 1u && strcmp(av->vtype, "f32") != 0) {
        av->wuni_mask = expr_wuni_mask(kc, st->e1);
    }
    if (expr_is_warp_divergent_id(kc, st->e1)) {
        av->is_wdiv = 1u;
        av->is_lane = 0u;
    }
    if (strcmp(av->vtype, "u32") == 0) {
        av->inv_max = ~expr_max_u32(kc, st->e1);
        cg_set_u32_immut(kc, st->e1, av, expr_wslice_stride(kc, st->e1));
    }
    av->smem_sym = (uint8_t)expr_smem_sym(kc, st->e1);
    bind_var(kc, st->name, av);
}

static void cg_decl_cval(KernelCompiler *kc, const Skl2Stmt *st, Val *v) {
    Skl2MetaVal cv;
    int32_t is_i32;
    if (v->nregs != 1u || !try_val_num(kc, st->e1, &cv)) {
        return;
    }
    if (strcmp(v->vtype, "f32") == 0 && cv.kind == META_FLOAT) {
        v->has_cval = 1u;
        v->cval.kind = META_FLOAT;
        v->cval.fval = (double)(float)cv.fval;
        return;
    }
    if (strcmp(v->vtype, "f32") == 0 || cv.kind != META_INT || is_wide_int(&cv)) {
        return;
    }
    is_i32 = (strcmp(v->vtype, "i32") == 0) ? 1 : 0;
    v->has_cval = 1u;
    v->cval.kind = META_INT;
    v->cval.is_u64 = 0u;
    v->cval.explicit_u = (uint8_t)(is_i32 ? 0u : 1u);
    v->cval.ival = is_i32 ? (int64_t)(int32_t)(uint32_t)cv.ival : (int64_t)(uint32_t)cv.ival;
}

static int32_t cg_vtype_sgn(const char *vt) {
    if (strcmp(vt, "i32") == 0) {
        return 1;
    }
    return (strcmp(vt, "u32") == 0) ? 0 : -1;
}

static void cg_decl_eval(KernelCompiler *kc, const Skl2Stmt *st, Val *v, int32_t is_immut) {
    int32_t e_wd = expr_is_warp_divergent_id(kc, st->e1);
    int32_t e_wu = (kc->div_depth == 0u && expr_is_warp_uniform(kc, st->e1)) ? 1 : 0;
    int32_t e_ln = ((is_immut || kc->div_depth == 0u) && !e_wd) ? 1 : 0;
    uint32_t e_wm = 0u;
    uint32_t e_sm = expr_smem_sym(kc, st->e1);
    uint32_t e_ws = (is_immut || kc->div_depth == 0u) ? expr_wslice_stride(kc, st->e1) : 0u;
    uint32_t e_mx = expr_max_u32(kc, st->e1);
    int32_t prev_cs = kc->ctx_sgn;
    if (kc->div_depth == 0u && v->nregs == 1u && strcmp(st->vtype, "f32") != 0) {
        e_wm = expr_wuni_mask(kc, st->e1);
    }
    kc->ctx_sgn = cg_vtype_sgn(st->vtype);
    push_temps(kc);
    eval_into(kc, st->e1, v);
    pop_temps(kc, v);
    v->is_wuni = (uint8_t)((e_wu || e_wm == ~0u) ? 1u : 0u);
    v->wuni_mask = v->is_wuni ? ~0u : e_wm;
    v->is_lane = (uint8_t)(e_ln ? 1u : 0u);
    v->is_wdiv = (uint8_t)(e_wd ? 1u : 0u);
    v->smem_sym = (uint8_t)e_sm;
    if (strcmp(v->vtype, "u32") == 0) {
        v->inv_max = ~e_mx;
        if (is_immut) {
            cg_set_u32_immut(kc, st->e1, v, e_ws);
        }
    }
    if (is_immut) {
        cg_decl_cval(kc, st, v);
    }
    kc->ctx_sgn = prev_cs;
}

static void cg_stmt_decl(KernelCompiler *kc, const Skl2Stmt *st) {
    int32_t is_immut = (st->e1 != NULL && !skl2_map_has(&kc->assigned_vars, st->name)) ? 1 : 0;
    uint8_t unr = type_regs(st->vtype);
    int32_t ur_slot = cg_decl_alloc_ur(kc, st, unr, is_immut);
    Val *v = NULL;
    if (ur_slot < 0 && is_immut && cg_decl_is_sr(kc, st)) {
        kc->cur_stmts = NULL;
        check_arity(kc, st->e1->sval, st->e1->arg_count);
        bind_var(kc, st->name, get_sr(kc, st->e1->sval, NULL));
        return;
    }
    if (ur_slot < 0 && is_immut) {
        Val *av;
        kc->aliased_mut = 0u;
        av = try_alias_immut(kc, st->e1, st->vtype);
        kc->cur_stmts = NULL;
        if (av != NULL) {
            cg_decl_alias_meta(kc, st, av);
            return;
        }
    }
    kc->cur_stmts = NULL;
    if (ur_slot >= 0) {
        v = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
        v->vtype = st->vtype;
        v->nregs = unr;
        v->is_ureg = 1u;
        for (uint8_t k = 0u; k < unr; ++k) {
            v->urs[k] = (uint8_t)(ur_slot + k);
            v->regs[k] = ISA_RZ;
        }
    } else {
        v = alloc_val_war(kc, st->vtype, 0);
    }
    if (st->e1 != NULL) {
        cg_decl_eval(kc, st, v, is_immut);
    } else {
        v->unset_mask = (uint8_t)((1u << v->nregs) - 1u);
        v->is_wuni = 1u;
    }
    bind_var(kc, st->name, v);
}

static int32_t cg_for_init_cv(KernelCompiler *kc, const Skl2Stmt *st, Val *ivar, int32_t *cond_true) {
    Skl2MetaVal init_cv;
    Skl2MetaVal cond_cv;
    int32_t known_cond = 0;
    int32_t is_i32;
    *cond_true = 0;
    if (ivar->nregs != 1u || strcmp(ivar->vtype, "f32") == 0) {
        return 0;
    }
    if (!try_val_int(kc, st->e1, &init_cv) || is_wide_int(&init_cv)) {
        return 0;
    }
    is_i32 = (strcmp(ivar->vtype, "i32") == 0) ? 1 : 0;
    ivar->has_cval = 1u;
    ivar->cval.kind = META_INT;
    ivar->cval.explicit_u = (uint8_t)(is_i32 ? 0u : 1u);
    ivar->cval.ival = is_i32 ? (int64_t)(int32_t)(uint32_t)init_cv.ival : (int64_t)(uint32_t)init_cv.ival;
    if (try_val_num(kc, st->e2, &cond_cv)) {
        known_cond = 1;
        *cond_true = (meta_truthy(&cond_cv) != 0) ? 1 : 0;
    }
    ivar->has_cval = 0u;
    return known_cond;
}

static void cg_for_iv_step(KernelCompiler *kc, const Skl2Stmt *st, Val *ivar, int32_t init_ti, int32_t init_wi) {
    Skl2MetaVal step_cv;
    if (strcmp(st->step->op, "+=") != 0 || !try_val_int(kc, st->step->e2, &step_cv) || step_cv.ival <= 0) {
        return;
    }
    ivar->inv_max = for_iv_inv_max(kc, st, 1);
    if (init_ti && (uint64_t)step_cv.ival % kc->kdef->block == 0u) {
        ivar->is_tidx = 1u;
    }
    uint32_t nwarps = kc->kdef->block >> 5u;
    if (init_wi && nwarps > 0u && (uint64_t)step_cv.ival % nwarps == 0u) {
        ivar->is_wid = 1u;
        ivar->wslice_s = 1u;
    }
}

static void cg_for_iv_props(KernelCompiler *kc, const Skl2Stmt *st, Val *ivar, int32_t iv_clean) {
    int32_t u32_top = (kc->div_depth == 0u && strcmp(st->vtype, "u32") == 0) ? 1 : 0;
    int32_t init_wu = (kc->div_depth == 0u && expr_is_warp_uniform(kc, st->e1)) ? 1 : 0;
    int32_t init_ti = (u32_top && expr_is_tidx(kc, st->e1)) ? 1 : 0;
    int32_t init_wi = (u32_top && expr_is_wid(kc, st->e1)) ? 1 : 0;
    if (iv_clean && init_wu) {
        ivar->is_wuni = 1u;
    }
    if (iv_clean && !expr_is_warp_divergent_id(kc, st->e1)) {
        ivar->is_lane = 1u;
    } else {
        ivar->is_wdiv = 1u;
    }
    if (iv_clean) {
        cg_for_iv_step(kc, st, ivar, init_ti, init_wi);
    }
}

static int32_t cg_for_alloc_ur(KernelCompiler *kc, const Skl2Stmt *st, Val *ivar, const CgLoopCtx *lc) {
    int32_t ok_meta = (lc->raw_wu && lc->iv_clean && !kc->warp_ret_div) ? 1 : 0;
    int32_t ok_stor = (st->storage != NULL && strcmp(st->storage, "ureg") == 0) ? 1 : 0;
    int32_t ok_type = (strcmp(st->vtype, "u32") == 0 || strcmp(st->vtype, "i32") == 0) ? 1 : 0;
    int32_t ur_iv = -1;
    if (strcmp(st->vtype, "u64") == 0) {
        ok_type = 1;
    }
    if (ok_meta && ok_stor && ok_type) {
        ur_iv = cg_ur_try_alloc(kc, st->e1, ivar->nregs);
    }
    if (ur_iv >= 0) {
        cg_ur_trim_reserve(kc, ivar->nregs);
    }
    return ur_iv;
}

static void cg_for_emit_loop(KernelCompiler *kc, const Skl2Stmt *st, CgLoopCtx *lc) {
    Skl2MetaVal step_cv;
    Val *brk_v = NULL;
    const char *lbl_head = new_label(kc, "LOOP");
    const char *lbl_end = new_label(kc, "ENDLOOP");
    const char *saved_ivn = kc->for_iv_name;
    const Skl2Expr *saved_ivi = kc->for_iv_init;
    int32_t pre_f;
    int32_t pos_step = 0;
    if (kc->single_lane_depth == 0u && stmts_have_nested_break(&st->body, 0)) {
        brk_v = alloc_val(kc, "u32", 0, NULL);
        emit_mov_i(kc, brk_v->regs[0], 0u);
    }
    pre_f = cg_loop_div_enter(kc, st->e2, lbl_end, lc);
    if (!lc->known_cond && !pre_f) {
        emit_branch_cond(kc, st->e2, lbl_end, 0);
    }
    emit_label(kc, lbl_head);
    if (lc->iv_clean && strcmp(st->step->op, "+=") == 0) {
        pos_step = (try_val_int(kc, st->step->e2, &step_cv) && step_cv.ival > 0) ? 1 : 0;
    }
    kc->for_iv_name = pos_step ? st->name : NULL;
    kc->for_iv_init = st->e1;
    push_cond_bounds(kc, st->e2);
    compile_loop_body(kc, &st->body, lbl_end, brk_v);
    kc->for_iv_name = saved_ivn;
    kc->for_iv_init = saved_ivi;
    kc->tid_lt = lc->saved_tlt;
    kc->lt_depth = lc->saved_ltd;
    push_temps(kc);
    compile_stmt(kc, st->step);
    pop_temps(kc, NULL);
    emit_branch_cond(kc, st->e2, lbl_head, 1);
    cg_loop_div_leave(kc, lbl_end, lc);
}

static int32_t cg_for_is_iv_clean(const Skl2Stmt *st) {
    Skl2Map bmut = {0};
    int32_t clean = 0;
    collect_assigned_stmts(&st->body, &bmut);
    if (!skl2_map_has(&bmut, st->name) && st->step != NULL && st->step->kind == STMT_ASSIGN) {
        if (st->step->e1->kind == EXPR_IDENT && strcmp(st->step->e1->sval, st->name) == 0) {
            clean = 1;
        }
    }
    skl2_map_free(&bmut);
    return clean;
}

static void cg_for_analyze_div(KernelCompiler *kc, const Skl2Stmt *st, Val *ivar, CgLoopCtx *lc) {
    int32_t ldiv = 0;
    int32_t lwdiv = 0;
    lc->iv_clean = cg_for_is_iv_clean(st);
    cg_for_iv_props(kc, st, ivar, lc->iv_clean);
    refine_loop_mut(kc, st->e2, 0, &st->body, st->step, lc->iv_clean ? st->name : NULL, &ldiv, &lwdiv);
    if (lc->iv_clean && st->step->e2 != NULL) {
        if (!expr_is_warp_uniform(kc, st->step->e2)) {
            ivar->is_wuni = 0u;
        }
        if (expr_is_warp_divergent_id(kc, st->step->e2)) {
            ivar->is_wdiv = 1u;
            ivar->is_lane = 0u;
        }
    }
    if (!ivar->is_wuni || !expr_is_warp_uniform(kc, st->e2)) {
        ldiv = 1;
    }
    if (ivar->is_wdiv || expr_is_warp_divergent_id(kc, st->e2)) {
        lwdiv = 1;
    }
    lc->raw_wu = (kc->div_depth == 0u && !ldiv) ? 1 : 0;
    lc->wuni = (lc->raw_wu || kc->single_lane_depth > 0u) ? 1 : 0;
    lc->lwdiv = lwdiv;
}

static uint32_t cg_sr_name_bit(const char *nm) {
    static const char *const nms[7] = {"ctaid_x", "ctaid_y", "ctaid_z", "ntid_x", "ntid_y", "grid_x", "grid_y"};
    if (!nm) {
        return 0u;
    }
    for (uint32_t idx = 0u; idx < 7u; ++idx) {
        if (strcmp(nm, nms[idx]) == 0) {
            return 1u << idx;
        }
    }
    return 0u;
}

static uint32_t cg_expr_sr_mask(const Skl2Expr *ex, uint32_t depth) {
    uint32_t mask = 0u;
    if (!ex || depth > 128u) {
        return 0u;
    }
    if (ex->kind == EXPR_CALL && ex->arg_count == 0u) {
        mask |= cg_sr_name_bit(ex->sval);
    }
    mask |= cg_expr_sr_mask(ex->a, depth + 1u) | cg_expr_sr_mask(ex->b, depth + 1u);
    mask |= cg_expr_sr_mask(ex->c, depth + 1u);
    for (size_t idx = 0u; idx < ex->arg_count; ++idx) {
        mask |= cg_expr_sr_mask(ex->args[idx], depth + 1u);
    }
    return mask;
}

static uint32_t cg_stmt_sr_mask(const Skl2Stmt *st, uint32_t depth);

static uint32_t cg_list_sr_mask(const Skl2StmtList *ls, uint32_t depth) {
    uint32_t mask = 0u;
    for (size_t idx = 0u; idx < ls->len; ++idx) {
        mask |= cg_stmt_sr_mask(ls->items[idx], depth + 1u);
    }
    return mask;
}

static uint32_t cg_stmt_sr_mask(const Skl2Stmt *st, uint32_t depth) {
    uint32_t mask = 0u;
    if (!st || depth > 128u) {
        return 0u;
    }
    mask |= cg_expr_sr_mask(st->e1, 0u) | cg_expr_sr_mask(st->e2, 0u);
    mask |= cg_expr_sr_mask(st->e3, 0u) | cg_stmt_sr_mask(st->step, depth + 1u);
    return mask | cg_list_sr_mask(&st->body, depth) | cg_list_sr_mask(&st->else_body, depth);
}

static void cg_hoist_sr_bit(KernelCompiler *kc, uint32_t mask, uint32_t idx, const char *nm, uint32_t id) {
    uint8_t kd = (idx < 3u) ? 2u : 1u;
    if (((mask >> idx) & 1u) != 0u && !skl2_map_has(&kc->cached_sr, nm) && kc_get_uni(kc, kd, id, 1u) < 0) {
        (void)get_sr(kc, nm, NULL);
    }
}

static void cg_prehoist_overflow_sr(KernelCompiler *kc, const Skl2Stmt *st) {
    static const char *const nms[7] = {"ctaid_x", "ctaid_y", "ctaid_z", "ntid_x", "ntid_y", "grid_x", "grid_y"};
    static const uint32_t ids[7] = {
        ISA_SR_CTAID_X, ISA_SR_CTAID_Y, ISA_SR_CTAID_Z,
        ISA_C0_NTID_X, ISA_C0_NTID_Y, ISA_C0_NCTAID_X, ISA_C0_NCTAID_Y};
    uint32_t mask;
    if (kc->bssy_depth != 0u || kc->div_depth != 0u || kc->kdef->regs < 56u) {
        return;
    }
    mask = cg_stmt_sr_mask(st, 0u);
    for (uint32_t idx = 0u; idx < 7u; ++idx) {
        cg_hoist_sr_bit(kc, mask, idx, nms[idx], ids[idx]);
    }
}

static void cg_stmt_for(KernelCompiler *kc, const Skl2Stmt *st) {
    cg_prehoist_overflow_sr(kc, st);
    CgLoopCtx lc = {0};
    int32_t cond_true = 0;
    push_scope(kc);
    Val *ivar = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
    ivar->vtype = st->vtype;
    ivar->nregs = type_regs(st->vtype);
    bind_var(kc, st->name, ivar);
    lc.known_cond = cg_for_init_cv(kc, st, ivar, &cond_true);
    if (lc.known_cond && !cond_true) {
        Val *gv = alloc_val(kc, st->vtype, 0, NULL);
        memcpy(ivar->regs, gv->regs, sizeof(ivar->regs));
        push_temps(kc);
        eval_into(kc, st->e1, ivar);
        pop_temps(kc, ivar);
        pop_scope(kc);
        return;
    }
    cg_for_analyze_div(kc, st, ivar, &lc);
    int32_t ur_iv = cg_for_alloc_ur(kc, st, ivar, &lc);
    if (ur_iv >= 0) {
        ivar->is_ureg = 1u;
        for (uint8_t k = 0u; k < ivar->nregs; ++k) {
            ivar->urs[k] = (uint8_t)(ur_iv + k);
            ivar->regs[k] = ISA_RZ;
        }
    } else {
        Val *gv = alloc_val(kc, st->vtype, 0, NULL);
        memcpy(ivar->regs, gv->regs, sizeof(ivar->regs));
    }
    push_temps(kc);
    eval_into(kc, st->e1, ivar);
    pop_temps(kc, ivar);
    cg_for_emit_loop(kc, st, &lc);
    pop_scope(kc);
}

static void cg_stmt_while(KernelCompiler *kc, const Skl2Stmt *st) {
    cg_prehoist_overflow_sr(kc, st);
    Skl2MetaVal cv;
    Skl2MetaVal vcv;
    CgLoopCtx lc = {0};
    int32_t has_cv = skl2_try_eval_meta(kc->a, st->e1, &kc->consts, &cv);
    int32_t dead_cv = (has_cv && !meta_truthy(&cv)) ? 1 : 0;
    int32_t dead_vcv = (!has_cv && try_val_num(kc, st->e1, &vcv) && !meta_truthy(&vcv)) ? 1 : 0;
    int32_t ldiv = 0;
    int32_t lwdiv = 0;
    int32_t pre_w;
    Val *brk_v = NULL;
    const char *lbl_head;
    const char *lbl_end;
    if (dead_cv || dead_vcv) {
        return;
    }
    refine_loop_mut(kc, st->e1, has_cv, &st->body, NULL, NULL, &ldiv, &lwdiv);
    lc.known_cond = has_cv;
    lc.raw_wu = (kc->div_depth == 0u && !ldiv) ? 1 : 0;
    lc.wuni = (lc.raw_wu || kc->single_lane_depth > 0u) ? 1 : 0;
    lc.lwdiv = lwdiv;
    if (kc->single_lane_depth == 0u && stmts_have_nested_break(&st->body, 0)) {
        brk_v = alloc_val(kc, "u32", 0, NULL);
        emit_mov_i(kc, brk_v->regs[0], 0u);
    }
    lbl_head = new_label(kc, "WLOOP");
    lbl_end = new_label(kc, "WEND");
    pre_w = cg_loop_div_enter(kc, st->e1, lbl_end, &lc);
    if (!has_cv && !pre_w) {
        emit_branch_cond(kc, st->e1, lbl_end, 0);
    }
    emit_label(kc, lbl_head);
    if (!has_cv) {
        push_cond_bounds(kc, st->e1);
    }
    compile_loop_body(kc, &st->body, lbl_end, brk_v);
    kc->tid_lt = lc.saved_tlt;
    kc->lt_depth = lc.saved_ltd;
    if (has_cv) {
        emit_bra(kc, lbl_head, ISA_PT, 0);
    } else {
        emit_branch_cond(kc, st->e1, lbl_head, 1);
    }
    cg_loop_div_leave(kc, lbl_end, &lc);
}

static void cg_stmt_break(KernelCompiler *kc) {
    size_t ld;
    check_break_valid(kc);
    ld = kc->loop_depth - 1u;
    if (kc->bssy_depth == kc->loop_bssy_base[ld]) {
        emit_bra(kc, kc->loop_end_stack[ld], ISA_PT, 0);
        return;
    }
    kc->loop_used_brk[ld] = 1u;
    for (uint32_t b = kc->loop_bssy_base[ld]; b < kc->bssy_depth; ++b) {
        kc->bssy_has_brk[b] = 1u;
    }
    emit_mov_i(kc, kc->loop_brk_reg[ld], 1u);
    emit_bra(kc, kc->bssy_end_lbl[kc->bssy_depth - 1u], ISA_PT, 0);
}

static void cg_stmt_if(KernelCompiler *kc, const Skl2Stmt *st) {
    Skl2MetaVal cv;
    if (try_val_num(kc, st->e1, &cv)) {
        push_scope(kc);
        compile_scoped_stmts(kc, meta_truthy(&cv) ? &st->body : &st->else_body);
        pop_scope(kc);
        return;
    }
    cg_prehoist_overflow_sr(kc, st);
    compile_runtime_if(kc, st->e1, &st->body, &st->else_body);
}

static void cg_stmt_pipeline_for(KernelCompiler *kc, const Skl2Stmt *st) {
    if (!can_pipeline_loop(st->vtype, st->name, st->e2, st->step, &st->body)) {
        skl2_fail(kc->err, "E_PIPELINE_SHAPE", kc->file, kc->cur_line,
                  "pipeline for (%s) requires cond '%s < N', step '%s += S', "
                  "and >=1 leading load decl followed by compute", st->name, st->name, st->name);
    }
    compile_pipelined_for(kc, st);
}

static void compile_stmt(KernelCompiler *kc, const Skl2Stmt *st) {
    if (st->line > 0) {
        kc->cur_line = st->line;
    }
    switch (st->kind) {
    case STMT_SHARED:
        cg_stmt_shared(kc, st);
        break;
    case STMT_RETURN:
        cg_stmt_return(kc);
        break;
    case STMT_UNROLL:
        cg_stmt_unroll(kc, st);
        break;
    case STMT_DECL:
        cg_stmt_decl(kc, st);
        break;
    case STMT_ASSIGN:
        push_temps(kc);
        compile_assign(kc, st->op, st->e1, st->e2);
        pop_temps(kc, NULL);
        break;
    case STMT_EXPR:
        push_temps(kc);
        kc->void_call = (uint8_t)(st->e1->kind == EXPR_CALL);
        (void)eval_expr(kc, st->e1, NULL);
        kc->void_call = 0u;
        pop_temps(kc, NULL);
        break;
    case STMT_IF:
        cg_stmt_if(kc, st);
        break;
    case STMT_PIPELINE_FOR:
        cg_stmt_pipeline_for(kc, st);
        break;
    case STMT_FOR:
        cg_stmt_for(kc, st);
        break;
    case STMT_WHILE:
        cg_stmt_while(kc, st);
        break;
    case STMT_BREAK:
        cg_stmt_break(kc);
        break;
    default:
        skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported statement kind");
        break;
    }
}

#endif
