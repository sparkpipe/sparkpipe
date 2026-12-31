#pragma once

static void copy_same_ver_prov(sk_vlp dst, sk_cvlp a, sk_cvlp b)
{
    uint8_t ps = a->pp_src ? a->pp_src : b->pp_src, rg[SKL2_MAX_REGS_PER_VAL], ur0 = dst->urs[0], ur1 = dst->urs[1],
        tmp = dst->is_temp, ma = dst->is_mut_alias, iu = dst->is_ureg;
    memcpy(rg, dst->regs, sizeof rg);
    *dst = *a;
    memcpy(dst->regs, rg, sizeof rg);
    dst->urs[0] = ur0;
    dst->urs[1] = ur1;
    dst->is_ureg = iu;
    dst->is_temp = tmp;
    dst->is_mut_alias = ma;
    dst->pp_src = ps;
}

static int32_t same_const_meta(sk_cvlp a, sk_cvlp b)
{
    if (!a->has_cval || !b->has_cval || a->cval.kind != b->cval.kind)
        return 0;
    if (a->cval.kind == META_FLOAT)
        return isa_f32_bits(a->cval.fval) == isa_f32_bits(b->cval.fval);
    return a->cval.ival == b->cval.ival && a->cval.is_u64 == b->cval.is_u64
        && a->cval.explicit_u == b->cval.explicit_u;
}

static void join_val_prov_packed(sk_kcp kc, sk_vlp dst, sk_cvlp a, sk_cvlp b, int32_t mode)
{
    int32_t keep_wu = (mode & 1) != 0, c_wdiv = (mode & 2) != 0;
    if (a->ver == b->ver) {
        copy_same_ver_prov(dst, a, b);
        return;
    }
    uint32_t wm = val_wuni_m(a) & val_wuni_m(b);
    dst->ver = ++kc->val_ver;
    dst->unset_mask = (uint8_t)(a->unset_mask | b->unset_mask);
    dst->inv_max = a->inv_max < b->inv_max ? a->inv_max : b->inv_max;
    int32_t wu = keep_wu ? (a->is_wuni & b->is_wuni) : (wm == ~0u);
    dst->is_wuni = (uint8_t)(wu ? 1u : 0u);
    dst->wuni_mask = dst->is_wuni ? ~0u : wm;
    dst->is_wdiv = (uint8_t)((c_wdiv || a->is_wdiv || b->is_wdiv) ? 1u : 0u);
    dst->is_lane = (uint8_t)((!dst->is_wdiv && a->is_lane && b->is_lane) ? 1u : 0u);
    dst->is_tidx = (uint8_t)(a->is_tidx & b->is_tidx);
    dst->is_wid = (uint8_t)(a->is_wid & b->is_wid);
    dst->wslice_s = (keep_wu && a->wslice_s == b->wslice_s) ? a->wslice_s : 0u;
    dst->tlin_s = (a->tlin_s == b->tlin_s && a->tlin_sh == b->tlin_sh) ? a->tlin_s : 0u;
    dst->tlin_sh = dst->tlin_s ? a->tlin_sh : 0u;
    dst->smem_sym = (a->smem_sym == b->smem_sym) ? a->smem_sym : 0u;
    dst->pp_id = (keep_wu && a->pp_id == b->pp_id) ? a->pp_id : 0u;
    dst->pp_src = 0u;
    int32_t same_xt = a->xtid_base != NULL && b->xtid_base && skl2_streq(a->xtid_base, b->xtid_base);
    dst->xtid_base = same_xt ? a->xtid_base : NULL;
    dst->has_cval = (uint8_t)same_const_meta(a, b);
    if (dst->has_cval)
        dst->cval = a->cval;
}
#define join_val_prov(kc, dst, a, b, kw, cw) \
    join_val_prov_packed((kc), (dst), (a), (b), ((kw) ? 1 : 0) | ((cw) ? 2 : 0))

static void check_break_valid(sk_kcp kc)
{
    if (!kc->loop_depth)
        skl2_fail(kc->err, "E_BREAK", kc->file, kc->cur_line, "break statement outside of loop");
    if (skl2_streq(kc->loop_end_stack[kc->loop_depth - 1u], "__PIPELINE__"))
        skl2_fail(kc->err, "E_PIPELINE_BREAK", kc->file, kc->cur_line, "break is not allowed inside pipeline for");
}

static void fast_alu_expr_cb(sk_cexp e, sk_vp ctx)
{
    HasLoadCtx *fc = (HasLoadCtx *)ctx;
    Skl2MetaVal umv;
    if (fc->f)
        return;
    if (e->kind == EXPR_STR) {
        fc->f = 1;
        return;
    }
    if (e->kind == EXPR_UN && !E_OPEQ(e, "-") && !E_OPEQ(e, "~")) {
        if (!(E_OPEQ(e, "!") && try_val_num(fc->kc, e, &umv)))
            fc->f = 1;
        return;
    }
    if (e->kind == EXPR_BIN && (E_OPEQ(e, "/") || E_OPEQ(e, "%"))) {
        fc->f = 1;
        return;
    }
    if (e->kind == EXPR_CALL && !SK_SVEQ(e, "ptr_add") && !is_const_param_call(fc->kc, e)) {
        if (!str_in(e->sval, kFastAluCalls, ARRAY_LEN(kFastAluCalls)))
            fc->f = 1;
    }
}

static int32_t expr_is_fast_alu(sk_kcp kc, sk_cexp e)
{
    HasLoadCtx fc = { kc, 0 };
    skl2_walk_expr(e, fast_alu_expr_cb, &fc);
    return !fc.f;
}

static int32_t find_outer_var(sk_kcp kc, sk_cstr nm, sk_szp out_s, Val **out_v)
{
    for (size_t s = kc->scope_depth; s > 0u; --s) {
        sk_vlp v = skl2_map_get(&kc->scopes[s - 1u], nm);
        if (v) {
            *out_s = s - 1u;
            *out_v = v;
            return 1;
        }
    }
    return 0;
}

static int32_t check_ifconv_stmts(sk_kcp kc, sk_cslp stmts, sk_mpp locals, sk_mpp mut_out,
    sk_i32p cost);

static int32_t check_ifconv_assign(sk_kcp kc, sk_cstp st, sk_mpp locals, sk_mpp mut_out,
    sk_i32p cost)
{
    if (!expr_is_fast_alu(kc, st->e1) || !expr_is_fast_alu(kc, st->e2) || ++(*cost) > 14)
        return 0;
    sk_cexp lhs = st->e1;
    while (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD)
        lhs = lhs->a;
    if (lhs->kind != EXPR_IDENT)
        return 0;
    if (skl2_map_has(locals, lhs->sval))
        return 1;
    size_t si = 0u;
    sk_vlp ov = NULL;
    if (!find_outer_var(kc, lhs->sval, &si, &ov) || ov->unset_mask || ov->is_ureg)
        return 0;
    skl2_map_set(mut_out, lhs->sval, (sk_vp)(uintptr_t)(si + 1u));
    return 1;
}

static int32_t check_ifconv_sub_if(sk_kcp kc, sk_cstp st, sk_mpp locals, sk_mpp mut_out,
    sk_i32p cost)
{
    Skl2MetaVal cv;
    int32_t hc = try_val_num(kc, st->e1, &cv);
    if (!hc && (!expr_is_fast_alu(kc, st->e1) || ++(*cost) > 14))
        return 0;
    for (int32_t b = 0; b < 2; ++b) {
        sk_cslp bl = !b ? &st->body : &st->else_body;
        if ((hc && (!b) != (meta_truthy(&cv) != 0)) || !bl->len)
            continue;
        Skl2Map sub_l;
        skl2_map_init(&sub_l);
        for (size_t k = 0u; k < locals->len; ++k)
            SK_MS(sub_l, locals->order[k], (sk_vp)1);
        int32_t ok = check_ifconv_stmts(kc, bl, &sub_l, mut_out, cost);
        SK_MF(sub_l);
        if (!ok)
            return 0;
    }
    return 1;
}

static int32_t check_ifconv_stmts(sk_kcp kc, sk_cslp stmts, sk_mpp locals, sk_mpp mut_out,
    sk_i32p cost)
{
    for (size_t i = 0u; i < stmts->len; ++i) {
        sk_cstp st = stmts->items[i];
        if (st->kind == STMT_DECL) {
            if (!st->e1 || !expr_is_fast_alu(kc, st->e1) || ++(*cost) > 14)
                return 0;
            skl2_map_set(locals, st->name, (sk_vp)1);
        } else if (st->kind == STMT_ASSIGN) {
            if (!check_ifconv_assign(kc, st, locals, mut_out, cost))
                return 0;
        } else if (st->kind != STMT_IF || !check_ifconv_sub_if(kc, st, locals, mut_out, cost)) {
            return 0;
        }
    }
    return 1;
}

static int32_t expr_is_warp_uniform(sk_kcp kc, sk_cexp e);
static int32_t expr_is_warp_divergent_id(sk_kcp kc, sk_cexp e);

typedef struct IdFind {
    sk_cstr nm;
    int32_t f;
} IdFind;

static void id_find_cb(sk_cexp e, sk_vp ctx)
{
    IdFind *c = (IdFind *)ctx;
    if (e->kind == EXPR_IDENT && SK_SVEQ(e, c->nm))
        c->f = 1;
}

typedef struct {
    Val *ovs[4], *ptrs[4];
    sk_cexp lds[4];
    const LoadSpec *lss[4];
    int32_t offs[4];
    uint8_t lidx[4], lvec[4];
    size_t nd, nl;
} PredLoadPlan;

static int32_t pred_load_type_matches(sk_cvlp ov, const LoadSpec *ls, int32_t cast_f, uint8_t is_vec, uint8_t idx)
{
    int32_t ls_f = SK_VTF32(ls);
    if (is_vec) {
        if (idx >= ov->nregs || type_regs(ls->vtype) != 1u)
            return 0;
        int32_t ov_f = strncmp(ov->vtype, "f32", sizeof("f32") - 1u) == 0;
        return cast_f ? ov_f : (ov_f == ls_f);
    }
    if (ov->nregs != type_regs(ls->vtype))
        return 0;
    int32_t ov_f = SK_VTF32(ov);
    return cast_f ? (ov_f && ov->nregs == 1u) : (ov_f == ls_f);
}

static int32_t parse_pred_load_lhs(sk_kcp kc, sk_cstp st, sk_cstrp out_vnm, sk_u8p out_idx,
    sk_u8p out_vec)
{
    if (st->kind != STMT_ASSIGN || !E_OPEQ(st, "="))
        return 0;
    if (st->e1->kind == EXPR_IDENT) {
        *out_vnm = st->e1->sval;
        return 1;
    }
    Skl2MetaVal imv;
    if (st->e1->kind == EXPR_INDEX && st->e1->a->kind == EXPR_IDENT && try_val_int(kc, st->e1->b, &imv)) {
        if (imv.ival >= 0 && imv.ival < 8) {
            *out_vnm = st->e1->a->sval;
            *out_idx = (uint8_t)imv.ival;
            *out_vec = 1u;
            return 1;
        }
    }
    return 0;
}

static int32_t pred_load_conflicts_prev(sk_cslp then_b, const PredLoadPlan *p, size_t k,
    sk_cexp addr)
{
    sk_stpp items_ = then_b->items;
    size_t nd_ = p->nd;
    for (size_t d = 0u; d < nd_; ++d) {
        sk_cstr lhs_nm = items_[nd_ + k]->e1->kind == EXPR_IDENT
            ? items_[nd_ + k]->e1->sval : items_[nd_ + k]->e1->a->sval;
        if (skl2_streq(lhs_nm, items_[d]->name))
            return 1;
    }
    for (size_t m = 0u; m < k; ++m) {
        sk_cexp me = items_[nd_ + m]->e1;
        IdFind idf = { me->kind == EXPR_IDENT ? me->sval : me->a->sval, 0 };
        skl2_walk_expr(addr, id_find_cb, &idf);
        int32_t same_lane = !p->lvec[k] || !p->lvec[m] || p->lidx[k] == p->lidx[m];
        if ((p->ovs[k] == p->ovs[m] && same_lane) || idf.f)
            return 1;
    }
    return 0;
}

static int32_t validate_pred_load_item(sk_kcp kc, sk_cslp then_b, PredLoadPlan *p, size_t k)
{
    sk_cstp st = then_b->items[p->nd + k];
    sk_cstr vnm = NULL;
    if (!parse_pred_load_lhs(kc, st, &vnm, &p->lidx[k], &p->lvec[k]))
        return 0;
    size_t si = 0u;
    if (!find_outer_var(kc, vnm, &si, &p->ovs[k]))
        return 0;
    if (p->ovs[k]->unset_mask != 0u || p->ovs[k]->is_mut_alias || p->ovs[k]->is_ureg)
        return 0;
    sk_cexp ce = st->e2;
    int32_t cast_f = 0;
    if (ce->kind == EXPR_CALL && SK_SVEQ(ce, "u32_as_f32") && ce->arg_count == 1u) {
        ce = EA0(ce);
        cast_f = 1;
    }
    const LoadSpec *ls = ce->kind == EXPR_CALL ? find_load_spec(ce->sval) : NULL;
    if (!ls || ls->is_256 || ls->is_acq)
        return 0;
    if (ce->arg_count != 1u || !expr_is_fast_alu(kc, EA0(ce)))
        return 0;
    if (!pred_load_type_matches(p->ovs[k], ls, cast_f, p->lvec[k], p->lidx[k]))
        return 0;
    if (pred_load_conflicts_prev(then_b, p, k, EA0(ce)))
        return 0;
    p->lds[k] = ce;
    p->lss[k] = ls;
    return 1;
}

static void emit_pred_load_item(sk_kcp kc, PredLoadPlan *p, size_t k, uint32_t pred, int32_t wu_wd)
{
    set_recent_ptr(kc, p->ptrs[k]);
    sk_opp op = emit_abc(kc, OP_LDG, p->ovs[k]->regs[p->lidx[k]], VR0(p->ptrs[k]), kc->ur_desc);
    op->d = p->lss[k]->wbits;
    op->e = p->lss[k]->cbits;
    op->offset = p->offs[k];
    op->pred = pred;
    op->var_lat = 1u;
    op->forced_wr = -1;
    op_add_gptr(op, p->ptrs[k], kc->ur_desc);
    OP_PR1(op, pred);
    if (p->lvec[k]) {
        op_add_r(&op->reads, (op->a));
        op_add_r(&op->writes, (op->a));
    }
    else
        OP_WV(op, p->ovs[k]);
    sk_vlp ov = p->ovs[k];
    if (!((wu_wd & 1) != 0 && expr_is_warp_uniform(kc, EA0(p->lds[k])))) {
        ov->is_wuni = 0u;
        ov->wuni_mask = 0u;
        ov->is_wdiv = 1u;
    }
    if ((wu_wd & 2) || expr_is_warp_divergent_id(kc, EA0(p->lds[k])))
        ov->is_wdiv = 1u;
    ov->ver = ++kc->val_ver;
    ov->xtid_base = NULL;
    ov->pp_id = ov->pp_src = 0u;
    ov->has_cval = ov->is_tidx = ov->is_lane = ov->is_wid = 0u;
    ov->wslice_s = ov->tlin_s = ov->inv_max = 0u;
    ov->tlin_sh = ov->smem_sym = 0u;
}

static int32_t count_pred_load_decls(sk_kcp kc, sk_cslp then_b, sk_szp out_nd)
{
    size_t nd = 0u;
    for (; nd < then_b->len && nd < 2u && then_b->items[nd]->kind == STMT_DECL; ++nd) {
        sk_cstp ds = then_b->items[nd];
        int32_t is_ur = ds->storage != NULL && skl2_streq(ds->storage, "ureg");
        if (!ds->e1 || is_ur || !expr_is_fast_alu(kc, ds->e1))
            return 0;
    }
    *out_nd = nd;
    return 1;
}


static int32_t try_pred_load_if(sk_kcp kc, sk_cexp cond, sk_cslp then_b,
    sk_cslp else_b)
{
    PredLoadPlan p;
    SK_ZERO(p);
    if (else_b->len || !then_b->len || then_b->len > 6u || !expr_is_fast_alu(kc, cond))
        return 0;
    if (!count_pred_load_decls(kc, then_b, &p.nd))
        return 0;
    p.nl = then_b->len - p.nd;
    if (!p.nl || p.nl > 4u || !kc_can_if_regs(kc, (uint32_t)(p.nl * 2u + p.nd * 2u + 4u)))
        return 0;
    for (size_t k = 0u; k < p.nl; ++k) {
        if (!validate_pred_load_item(kc, then_b, &p, k))
            return 0;
    }
    int32_t raw_wu = expr_is_warp_uniform(kc, cond), keep_wu = !kc->div_depth && raw_wu,
        c_wd = kc->wdiv_depth > 0u || expr_is_warp_divergent_id(kc, cond);
    push_temps(kc);
    uint32_t pred = eval_cond(kc, cond, 0u), stlt = kc->tid_lt, sltd = kc->lt_depth;
    POPT0(kc);
    kc->div_depth += !raw_wu;
    kc->wdiv_depth += c_wd;
    push_scope(kc);
    push_cond_bounds(kc, cond);
    for (size_t d = 0u; d < p.nd; ++d)
        compile_stmt(kc, then_b->items[d]);
    push_temps(kc);
    for (size_t k = 0u; k < p.nl; ++k) {
        p.ptrs[k] = eval_addr_offset(kc, EA0(p.lds[k]), 0, &p.offs[k]);
        require_nregs(kc, p.ptrs[k], 2u, p.lds[k]->sval);
    }
    kc->tid_lt = stlt;
    kc->lt_depth = sltd;
    int32_t wu_wd = (keep_wu ? 1 : 0) | (c_wd ? 2 : 0);
    for (size_t k = 0u; k < p.nl; ++k)
        emit_pred_load_item(kc, &p, k, pred, wu_wd);
    POPT0(kc);
    pop_scope(kc);
    kc->wdiv_depth -= c_wd;
    kc->div_depth -= !raw_wu;
    return 1;
}

typedef struct {
    sk_cstr nm;
    size_t si;
    Val *orig, *tv, *fv;
} IfMutSlot;

static void run_ifconv_branch(sk_kcp kc, IfMutSlot *ms, size_t mn, const sk_mpp mut_b,
    sk_cslp body)
{
    int32_t is_else = (mut_b != NULL && ms[0].tv != NULL && body->len > 0u) ? 0 : 0;
    (void)is_else;
    for (size_t i = 0u; i < mn; ++i) {
        if (!skl2_map_has(mut_b, ms[i].nm))
            continue;
        sk_vlp nv = AVAL0(kc, ms[i].orig->vtype, 0);
        uint8_t rg[SKL2_MAX_REGS_PER_VAL];
        memcpy(rg, nv->regs, sizeof rg);
        *nv = *ms[i].orig;
        memcpy(nv->regs, rg, sizeof rg);
        nv->is_temp = 0u;
        for (uint8_t k = 0u; k < ms[i].orig->nregs; ++k)
            emit_mov_r(kc, nv->regs[k], ms[i].orig->regs[k]);
        skl2_map_set(&kc->scopes[ms[i].si], ms[i].nm, nv);
    }
    push_scope(kc);
    compile_scoped_stmts(kc, body);
    pop_scope(kc);
    for (size_t i = 0u; i < mn; ++i) {
        sk_vlp cur = skl2_map_get(&kc->scopes[ms[i].si], ms[i].nm);
        if (skl2_map_has(mut_b, ms[i].nm)) {
            if (ms[i].tv == NULL)
                ms[i].tv = cur;
            else
                ms[i].fv = cur;
        }
        skl2_map_set(&kc->scopes[ms[i].si], ms[i].nm, ms[i].orig);
    }
}

static void emit_ifconv_merge(sk_kcp kc, sk_cexp cond, IfMutSlot *ms, size_t mn, int32_t mode)
{
    if (mn == 1u) {
        push_temps(kc);
        emit_cond_sel(kc, cond, ms[0].orig->regs, ms[0].orig->nregs, 0, ms[0].tv->regs, 0u, 0, ms[0].fv->regs, 0u);
        POPT0(kc);
    } else {
        uint32_t pred = 3u + (kc->ifconv_pred++ & 3u);
        push_temps(kc);
        pred = eval_cond(kc, cond, pred);
        POPT0(kc);
        for (size_t i = 0u; i < mn; ++i) {
            for (uint8_t k = 0u; k < ms[i].orig->nregs; ++k) {
                if (ms[i].tv->regs[k] != ms[i].fv->regs[k])
                    emit_sel_r(kc, ms[i].orig->regs[k], ms[i].tv->regs[k], ms[i].fv->regs[k], pred);
            }
        }
    }
    for (size_t i = 0u; i < mn; ++i) {
        Val tv = *ms[i].tv;
        Val fv = *ms[i].fv;
        join_val_prov_packed(kc, ms[i].orig, &tv, &fv, mode);
        if (ms[i].tv != ms[i].orig)
            free_if_unreferenced(kc, ms[i].tv);
        if (ms[i].fv != ms[i].orig)
            free_if_unreferenced(kc, ms[i].fv);
    }
}

static uint32_t count_ifconv_mut_regs(sk_ckcp kc, const sk_mpp mut_all, const sk_mpp mut_t,
    const sk_mpp mut_e)
{
    uint32_t mut_r = 0u;
    for (size_t i = 0u; i < mut_all->len; ++i) {
        sk_cstr nm = mut_all->order[i];
        sk_vlp ov = skl2_map_get(&kc->scopes[((size_t)(uintptr_t)skl2_map_get(mut_all, nm) - 1u)], nm);
        mut_r += ov->nregs * ((uint32_t)skl2_map_has(mut_t, nm) + (uint32_t)skl2_map_has(mut_e, nm));
    }
    return mut_r;
}

static void free_ifconv_maps(sk_mpp mut_t, sk_mpp mut_e, sk_mpp mut_all)
{
    skl2_map_free(mut_t);
    skl2_map_free(mut_e);
    skl2_map_free(mut_all);
}

static int32_t check_ifconv_budget(sk_ckcp kc, const sk_mpp mut_all, uint32_t mut_r, int32_t cost,
    int32_t c_wu)
{
    if (!cost || !mut_all->len || mut_all->len > 8u)
        return 0;
    uint32_t rlim = (kc->kdef->regs >= 4u && kc->kdef->regs - 2u < SKL2_REG_LIMIT) ? kc->kdef->regs - 2u
        : SKL2_REG_LIMIT;
    if (kc->alloc.peak + 16u > rlim && c_wu && cost > 6)
        return 0;
    uint32_t pad = 4u;
    if (cost > 8)
        pad = 12u;
    else if (cost > 4)
        pad = 8u;
    return kc_can_if_regs(kc, mut_r + pad + ((cost > 8 && rlim < 80u) ? 8u : 0u));
}

static size_t init_ifconv_slots(sk_kcp kc, const sk_mpp mut_all, IfMutSlot *ms)
{
    for (size_t i = 0u; i < mut_all->len; ++i) {
        ms[i].nm = mut_all->order[i];
        ms[i].si = (size_t)(uintptr_t)skl2_map_get(mut_all, ms[i].nm) - 1u;
        ms[i].orig = skl2_map_get(&kc->scopes[ms[i].si], ms[i].nm);
        ms[i].tv = NULL;
        ms[i].fv = ms[i].orig;
    }
    return mut_all->len;
}

static int32_t collect_ifconv_muts(sk_kcp kc, sk_cslp tb, sk_cslp eb,
    Skl2Map m[3], sk_i32p out_cost)
{
    Skl2Map lt, le;
    skl2_map_init(&lt);
    skl2_map_init(&le);
    skl2_map_init(&m[0]);
    skl2_map_init(&m[1]);
    skl2_map_init(&m[2]);
    int32_t ok = check_ifconv_stmts(kc, tb, &lt, &m[0], out_cost)
        && check_ifconv_stmts(kc, eb, &le, &m[1], out_cost);
    SK_MF(lt);
    SK_MF(le);
    for (size_t i = 0u; i < m[0].len; ++i)
        skl2_map_set(&m[2], m[0].order[i], skl2_map_get(&m[0], m[0].order[i]));
    for (size_t i = 0u; i < m[1].len; ++i)
        skl2_map_set(&m[2], m[1].order[i], skl2_map_get(&m[1], m[1].order[i]));
    return ok;
}

static int32_t try_if_convert(sk_kcp kc, sk_cexp cond, sk_cslp then_b,
    sk_cslp else_b)
{
    if (!kc_can_if_regs(kc, 4u) || !expr_is_fast_alu(kc, cond))
        return 0;
    Skl2Map m[3];
    int32_t cost = 0, ok = collect_ifconv_muts(kc, then_b, else_b, m, &cost),
        c_wu = !kc->div_depth && expr_is_warp_uniform(kc, cond),
        c_wd = !c_wu || kc->wdiv_depth > 0u || expr_is_warp_divergent_id(kc, cond);
    uint32_t mut_r = ok ? count_ifconv_mut_regs(kc, &m[2], &m[0], &m[1]) : 0u;
    if (!ok || !check_ifconv_budget(kc, &m[2], mut_r, cost, c_wu)) {
        free_ifconv_maps(&m[0], &m[1], &m[2]);
        return 0;
    }
    IfMutSlot ms[8];
    size_t mn = init_ifconv_slots(kc, &m[2], ms);
    kc->div_depth += !c_wu;
    kc->wdiv_depth += c_wd;
    run_ifconv_branch(kc, ms, mn, &m[0], then_b);
    for (size_t i = 0u; i < mn; ++i) {
        if (ms[i].tv == NULL)
            ms[i].tv = ms[i].orig;
    }
    if (else_b->len > 0u)
        run_ifconv_branch(kc, ms, mn, &m[1], else_b);
    kc->wdiv_depth -= c_wd;
    kc->div_depth -= !c_wu;
    emit_ifconv_merge(kc, cond, ms, mn, (c_wu ? 1 : 0) | (c_wd ? 2 : 0));
    free_ifconv_maps(&m[0], &m[1], &m[2]);
    return 1;
}

static int32_t is_early_return_body(sk_cslp b, sk_i32p sets_preexit)
{
    *sets_preexit = 0;
    if (b->len == 1u && b->items[0]->kind == STMT_RETURN)
        return 1;
    if (b->len != 2u || b->items[1]->kind != STMT_RETURN || b->items[0]->kind != STMT_EXPR)
        return 0;
    sk_cexp ce = b->items[0]->e1;
    if (ce->kind != EXPR_CALL || ce->arg_count)
        return 0;
    if (SK_SVEQ(ce, "preexit") || SK_SVEQ(ce, "pdl_release")) {
        *sets_preexit = 1;
        return 1;
    }
    return 0;
}

static int32_t has_lt_pair(sk_ckcp kc, sk_cstr lhs, sk_cstr rhs)
{
    for (uint32_t i = 0u; i < kc->lt_depth; ++i) {
        if (skl2_streq(kc->lt_lhs[i], lhs) && skl2_streq(kc->lt_rhs[i], rhs))
            return 1;
    }
    return 0;
}

static int32_t expr_is_tidx(sk_kcp kc, sk_cexp e)
{
    if (!e)
        return 0;
    if (e->kind == EXPR_CALL && SK_SVEQ(e, "tid_x") && !e->arg_count)
        return 1;
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        if (!v)
            return 0;
        return v->is_tidx != 0u || (v->xtid_base != NULL && has_lt_pair(kc, v->xtid_base, e->sval));
    }
    return 0;
}

static int32_t expr_is_warp_divergent_id(sk_kcp kc, sk_cexp e);
static void collect_assigned_stmts(sk_cslp stmts, sk_mpp assigned);

static int32_t expr_is_cta_uni(sk_kcp kc, sk_cexp e)
{
    return expr_is_warp_uniform(kc, e) && !expr_is_warp_divergent_id(kc, e);
}

