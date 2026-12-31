#pragma once

static uint32_t expr_wuni_mask(sk_kcp kc, sk_cexp e);

static int32_t is_global_sym_ident(sk_ckcp kc, sk_cstr name)
{
    if (SK_MH(kc->consts, name) || SK_MH(kc->param_offsets, name))
        return 1;
    return SK_MH(kc->smem, name);
}

static uint32_t wuni_mask_shift_bin(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if (!try_val_int(kc, e->b, &c) || c.is_u64 || c.ival < 0 || c.ival >= 32)
        return 0u;
    uint32_t sh = (uint32_t)c.ival;
    if (E_OPEQ(e, "<<")) {
        uint32_t ma = expr_wuni_mask(kc, e->a);
        return !sh ? ma : ((ma << sh) | ((1u << sh) - 1u));
    }
    if (is_i32_expr(kc, e->a))
        return 0u;
    uint32_t ma = expr_wuni_mask(kc, e->a);
    return !sh ? ma : ((ma >> sh) | (~0u << (32u - sh)));
}

static uint32_t wuni_const_mask_side(sk_kcp kc, sk_cexp e, int32_t inv)
{
    Skl2MetaVal c;
    if (!try_val_int(kc, e, &c) || c.is_u64)
        return 0u;
    uint32_t v = (uint32_t)c.ival;
    return inv ? ~v : v;
}

static uint32_t wuni_mask_bin(sk_kcp kc, sk_cexp e)
{
    if (E_OPEQ(e, "<<") || E_OPEQ(e, ">>"))
        return wuni_mask_shift_bin(kc, e);
    if (E_OPEQ(e, "&"))
        return (expr_wuni_mask(kc, e->a) & expr_wuni_mask(kc, e->b)) | wuni_const_mask_side(kc, e->b, 1)
            | wuni_const_mask_side(kc, e->a, 1);
    if (E_OPEQ(e, "|"))
        return (expr_wuni_mask(kc, e->a) & expr_wuni_mask(kc, e->b)) | wuni_const_mask_side(kc, e->b, 0)
            | wuni_const_mask_side(kc, e->a, 0);
    if (E_OPEQ(e, "^"))
        return expr_wuni_mask(kc, e->a) & expr_wuni_mask(kc, e->b);
    return (expr_is_warp_uniform(kc, e->a) && expr_is_warp_uniform(kc, e->b)) ? ~0u : 0u;
}

static uint32_t wuni_mask_ident(sk_kcp kc, sk_cstr name)
{
    if (is_global_sym_ident(kc, name))
        return ~0u;
    sk_vlp v = lookup_var(kc, name);
    return (v != NULL && v->nregs == 1u && !SK_VTF32(v)) ? val_wuni_m(v) : 0u;
}

static uint32_t expr_wuni_mask(sk_kcp kc, sk_cexp e)
{
    Skl2MetaVal c;
    if (!e)
        return 0u;
    if (try_val_int(kc, e, &c) && !c.is_u64)
        return ~0u;
    switch (e->kind) {
    case EXPR_IDENT:
        return wuni_mask_ident(kc, e->sval);
    case EXPR_CALL:
        if (SK_SVEQ(e, "tid_x") && !e->arg_count)
            return ~31u;
        return expr_is_warp_uniform(kc, e) ? ~0u : 0u;
    case EXPR_UN:
        return E_OPEQ(e, "~") ? expr_wuni_mask(kc, e->a) : 0u;
    case EXPR_TERNARY:
        return expr_is_warp_uniform(kc, e->a) ? (expr_wuni_mask(kc, e->b) & expr_wuni_mask(kc, e->c)) : 0u;
    case EXPR_BIN:
        return wuni_mask_bin(kc, e);
    default:
        return 0u;
    }
}

static uint32_t expr_keep_bits(sk_kcp kc, sk_cstr vnm, sk_cexp rhs)
{
    Skl2MetaVal c;
    if (!rhs || rhs->kind != EXPR_BIN || !vnm || vnm[0] == '\0')
        return 0u;
    sk_cexp ot = NULL;
    if (rhs->a->kind == EXPR_IDENT && SK_SVEQ(rhs->a, vnm))
        ot = rhs->b;
    else if (rhs->b->kind == EXPR_IDENT && SK_SVEQ(rhs->b, vnm))
        ot = rhs->a;
    if (!ot || !try_val_int(kc, ot, &c) || c.is_u64)
        return 0u;
    if (E_OPEQ(rhs, "&"))
        return (uint32_t)c.ival;
    if (E_OPEQ(rhs, "|") || E_OPEQ(rhs, "^"))
        return ~(uint32_t)c.ival;
    return 0u;
}

static int32_t is_tidx_warp_step_cmp(sk_cstr op, int64_t ival, int32_t tid_on_lhs)
{
    if (tid_on_lhs && skl2_streq(op, ">>"))
        return ival >= 5 && ival < 32;
    sk_cstr cop = tid_on_lhs ? op : flip_cmp_op(op);
    if (skl2_streq(cop, "<") || skl2_streq(cop, ">="))
        return (ival & 31) == 0;
    if (skl2_streq(cop, "<=") || skl2_streq(cop, ">"))
        return ((ival + 1) & 31) == 0;
    return 0;
}

static int32_t wuni_bin_expr(sk_kcp kc, sk_cexp e)
{
    if (expr_is_warp_uniform(kc, e->a) && expr_is_warp_uniform(kc, e->b))
        return 1;
    Skl2MetaVal c;
    if (expr_is_tidx(kc, e->a) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 0) {
        if (is_tidx_warp_step_cmp(e->op, c.ival, 1))
            return 1;
    }
    if (expr_is_tidx(kc, e->b) && try_val_int(kc, e->a, &c) && !c.is_u64 && c.ival >= 0) {
        if (is_tidx_warp_step_cmp(e->op, c.ival, 0))
            return 1;
    }
    static sk_cstr const kMaskOps[] = { "&", "|", "^", "<<", ">>" };
    return str_in(e->op, kMaskOps, 5u) && expr_wuni_mask(kc, e) == ~0u;
}

static sk_cstr const kWuni0Calls[] = {
    "ctaid_x", "ctaid_y", "ctaid_z", "ntid_x", "ntid_y", "grid_x", "grid_y",
    "warp_id", "dyn_smem_base", "globaltimer_u64", "smem_base", "ballot"
};

static sk_cstr const kWuniPureCalls[] = {
    "u32_to_u64", "i32_to_u64", "u64_lo", "u64_hi", "u64_pack", "f32_as_u32", "u32_as_f32",
    "u32_to_f32", "i32_to_f32", "ctz", "popc", "bswap32", "bswap64", "min_u32", "max_u32",
    "min_i32", "max_i32", "maxf", "minf", "fma", "rcp", "rsqrt", "ptr_add", "mul_wide_u32",
    "lds32", "lds64", "lds128", "dyn_lds32", "dyn_lds32_f32"
};

static int32_t wuni_call_expr(sk_kcp kc, sk_cexp e)
{
    if (str_in(e->sval, kWuni0Calls, ARRAY_LEN(kWuni0Calls)))
        return 1;
    static sk_cstr const kPrm[] = { "param_u32", "param_f32", "param_u64" };
    if (str_in(e->sval, kPrm, 3u) || SK_SVEQ(e, "shfl_idx"))
        return e->arg_count == 2u && expr_is_warp_uniform(kc, EA1(e));
    if (!str_in(e->sval, kWuniPureCalls, ARRAY_LEN(kWuniPureCalls)) && find_load_spec(e->sval) == NULL)
        return 0;
    for (size_t i = 0u; i < e->arg_count; ++i) {
        if (!expr_is_warp_uniform(kc, e->args[i]))
            return 0;
    }
    return 1;
}

static int32_t expr_is_warp_uniform(sk_kcp kc, sk_cexp e)
{
    if (!e)
        return 0;
    if (e->kind == EXPR_INT || e->kind == EXPR_FLOAT)
        return 1;
    if (e->kind == EXPR_IDENT) {
        if (is_global_sym_ident(kc, e->sval))
            return 1;
        sk_vlp v = lookup_var(kc, e->sval);
        return v != NULL && v->is_wuni != 0u;
    }
    if (e->kind == EXPR_UN || e->kind == EXPR_FIELD)
        return expr_is_warp_uniform(kc, e->a);
    if (e->kind == EXPR_INDEX)
        return expr_is_warp_uniform(kc, e->a) && expr_is_warp_uniform(kc, e->b);
    if (e->kind == EXPR_TERNARY)
        return expr_is_warp_uniform(kc, e->a) && expr_is_warp_uniform(kc, e->b) && expr_is_warp_uniform(kc, e->c);
    if (e->kind == EXPR_BIN)
        return wuni_bin_expr(kc, e);
    return e->kind == EXPR_CALL ? wuni_call_expr(kc, e) : 0;
}

static sk_exp mk_bin_e(sk_arp a, sk_cstr op, sk_cexp l, sk_cexp r)
{
    sk_exp e = skl2_arena_alloc(a, sizeof(Skl2Expr));
    e->kind = EXPR_BIN;
    e->op = op;
    e->a = (sk_exp)l;
    e->b = (sk_exp)r;
    return e;
}

typedef struct {
    int32_t n_st, n_alu;
} PredStoreCounts;
typedef PredStoreCounts *sk_predstorec_p;

static int32_t check_pstore_stmts_rec(sk_kcp kc, sk_cslp stmts, sk_mpp locals,
    sk_predstorec_p cnt);

static int32_t check_pstore_sub_list(sk_kcp kc, sk_cslp bl, const sk_mpp locals,
    sk_predstorec_p cnt)
{
    if (!bl->len)
        return 1;
    Skl2Map sub_l;
    SK_MI(sub_l);
    for (size_t k = 0u; k < locals->len; ++k)
        SK_MS(sub_l, locals->order[k], (sk_vp)1);
    int32_t ok = check_pstore_stmts_rec(kc, bl, &sub_l, cnt);
    SK_MF(sub_l);
    return ok;
}

static int32_t check_pstore_expr_or_decl(sk_kcp kc, sk_cstp st, sk_mpp locals, sk_predstorec_p cnt)
{
    if (st->kind == STMT_EXPR) {
        int32_t is_st = st->e1->kind == EXPR_CALL
            && (is_store_intrinsic(st->e1->sval) || is_ldgsts_intrinsic(st->e1->sval));
        if (!is_st || ++cnt->n_st > 8)
            return 0;
        for (size_t j = 0u; j < st->e1->arg_count; ++j) {
            if (expr_has_load(kc, st->e1->args[j]))
                return 0;
        }
        return 1;
    }
    int32_t is_ur = st->storage != NULL && skl2_streq(st->storage, "ureg");
    if (!st->e1 || is_ur || !expr_is_fast_alu(kc, st->e1) || ++cnt->n_alu > 12)
        return 0;
    skl2_map_set(locals, st->name, (sk_vp)1);
    return 1;
}

static int32_t check_pstore_assign(sk_kcp kc, sk_cstp st, const sk_mpp locals, sk_predstorec_p cnt)
{
    sk_cexp lhs = st->e1;
    while (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD)
        lhs = lhs->a;
    if (lhs->kind != EXPR_IDENT || !skl2_map_has(locals, lhs->sval))
        return 0;
    if (!expr_is_fast_alu(kc, st->e1) || !expr_is_fast_alu(kc, st->e2))
        return 0;
    return ++cnt->n_alu <= 12;
}


static int32_t check_pstore_one_stmt(sk_kcp kc, sk_cstp st, sk_mpp locals,
    sk_predstorec_p cnt)
{
    Skl2MetaVal cv;
    if (st->kind == STMT_EXPR || st->kind == STMT_DECL)
        return check_pstore_expr_or_decl(kc, st, locals, cnt);
    if (st->kind == STMT_ASSIGN)
        return check_pstore_assign(kc, st, locals, cnt);
    if (st->kind == STMT_IF && try_val_num(kc, st->e1, &cv))
        return check_pstore_sub_list(kc, meta_truthy(&cv) ? &st->body : &st->else_body, locals, cnt);
    if (st->kind == STMT_UNROLL)
        {
            Skl2MetaVal sv, ev, mv;
            if (!try_val_int(kc, st->e1, &sv) || !try_val_int(kc, st->e2, &ev) || ev.ival - sv.ival > 8)
                return 0;
            int32_t had = SK_MH(kc->consts, st->name);
            sk_vp old = SK_MG(kc->consts, st->name);
            SK_ZERO(mv);
            mv.kind = META_INT;
            int32_t ok = 1;
            for (int64_t iv = sv.ival; ok && iv < ev.ival; ++iv) {
                mv.ival = iv;
                SK_MS(kc->consts, st->name, &mv);
                ok = check_pstore_sub_list(kc, &st->body, locals, cnt);
            }
            if (had)
                SK_MS(kc->consts, st->name, old);
            else
                skl2_map_del(&kc->consts, st->name);
            return ok;
        }
    return 0;
}

static int32_t check_pstore_stmts_rec(sk_kcp kc, sk_cslp stmts, sk_mpp locals,
    sk_predstorec_p cnt)
{
    for (size_t i = 0u; i < stmts->len; ++i) {
        if (!check_pstore_one_stmt(kc, stmts->items[i], locals, cnt))
            return 0;
    }
    return 1;
}

static int32_t is_pred_store_if(sk_kcp kc, sk_cexp cond, sk_cslp then_b,
    sk_cslp else_b)
{
    if (kc->pred_store || else_b->len || !then_b->len)
        return 0;
    Skl2Map loc;
    SK_MI(loc);
    PredStoreCounts cnt = { 0, 0 };
    int32_t ok = check_pstore_stmts_rec(kc, then_b, &loc, &cnt);
    SK_MF(loc);
    if (!ok || cnt.n_st <= 0)
        return 0;
    if (cnt.n_alu <= 0)
        return 1;
    if (expr_has_load(kc, cond) || !kc_can_if_regs(kc, SK_U32(cnt.n_alu + 6)))
        return 0;
    return !(expr_is_warp_uniform(kc, cond) && cnt.n_alu > 4);
}

static int32_t expr_is_lane_id(sk_kcp kc, sk_cexp e)
{
    if (!e)
        return 0;
    if (e->kind == EXPR_CALL && SK_SVEQ(e, "lane_id") && !e->arg_count)
        return 1;
    if (e->kind == EXPR_IDENT) {
        sk_vlp v = lookup_var(kc, e->sval);
        return v != NULL && v->is_lane != 0u;
    }
    return 0;
}

static int32_t is_tidx_low5_and(sk_kcp kc, sk_cexp a, sk_cexp b)
{
    Skl2MetaVal mc;
    return expr_is_tidx(kc, a) && try_val_int(kc, b, &mc) && !mc.is_u64 && (mc.ival & ~31ll) == 0;
}

static int32_t check_wdiv_leaf_or_call(sk_kcp kc, sk_cexp e, sk_i32p out_res)
{
    if (e->kind == EXPR_IDENT) {
        if (is_global_sym_ident(kc, e->sval)) {
            *out_res = 0;
            return 1;
        }
        sk_vlp v = lookup_var(kc, e->sval);
        *out_res = !v || v->is_wdiv || (!v->is_wuni && !v->is_lane);
        return 1;
    }
    if (e->kind != EXPR_CALL)
        return 0;
    static sk_cstr const kCtaSr[] = {
        "lane_id", "ctaid_x", "ctaid_y", "ctaid_z", "ntid_x", "ntid_y", "grid_x", "grid_y"
    };
    static sk_cstr const kDiv0[] = { "tid_x", "warp_id", "globaltimer_u64" };
    if (str_in(e->sval, kDiv0, 3u) || strncmp(e->sval, "atomg_", sizeof("atomg_") - 1u) == 0) {
        *out_res = 1;
        return 1;
    }
    if (str_in(e->sval, kCtaSr, ARRAY_LEN(kCtaSr))) {
        *out_res = 0;
        return 1;
    }
    return 0;
}

static int32_t expr_is_warp_divergent_id(sk_kcp kc, sk_cexp e)
{
    if (!e || e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR)
        return 0;
    int32_t res = 0;
    if (check_wdiv_leaf_or_call(kc, e, &res))
        return res;
    if (e->kind == EXPR_BIN && E_OPEQ(e, "&")) {
        if (is_tidx_low5_and(kc, e->a, e->b) || is_tidx_low5_and(kc, e->b, e->a))
            return 0;
    }
    if (expr_is_warp_divergent_id(kc, e->a) || expr_is_warp_divergent_id(kc, e->b)
        || expr_is_warp_divergent_id(kc, e->c))
        return 1;
    for (size_t i = 0u; i < e->arg_count; ++i) {
        if (expr_is_warp_divergent_id(kc, e->args[i]))
            return 1;
    }
    return 0;
}

static int32_t is_single_then_if(sk_cslp then_b, sk_cslp else_b)
{
    return !else_b->len && then_b->len == 1u && then_b->items[0]->kind == STMT_IF
        && then_b->items[0]->else_body.len == 0u;
}

static int32_t collapse_early_exit_ifs(sk_kcp kc, const Skl2Expr **io_cond, const Skl2StmtList **io_then,
    sk_cslp else_b)
{
    Skl2MetaVal cv;
    int32_t sets_pe = 0;
    while (is_single_then_if(*io_then, else_b)) {
        sk_cstp in = (*io_then)->items[0];
        if (try_val_num(kc, in->e1, &cv)) {
            if (meta_truthy(&cv)) {
                *io_then = &in->body;
                continue;
            }
            if (expr_is_fast_alu(kc, *io_cond))
                return 1;
            break;
        }
        int32_t is_ret = is_early_return_body(&in->body, &sets_pe) && (kc->has_preexit || sets_pe),
            is_brk = in->body.len == 1u && in->body.items[0]->kind == STMT_BREAK;
        if ((!is_ret && !is_brk) || !expr_is_fast_alu(kc, in->e1))
            break;
        *io_cond = mk_bin_e(kc->a, "&&", *io_cond, in->e1);
        *io_then = &in->body;
    }
    return 0;
}

static void emit_early_return_if(sk_kcp kc, sk_cexp cond, int32_t sets_pe)
{
    if (sets_pe)
        kc->has_preexit = 1;
    if (kc->div_depth > 0u || kc->wdiv_depth > 0u || !expr_is_cta_uni(kc, cond))
        kc->cta_ret_div = 1u;
    if (kc->div_depth > 0u || !expr_is_warp_uniform(kc, cond))
        kc->warp_ret_div = 1u;
    if (kc->has_preexit && !kc->bssy_depth) {
        emit_branch_cond(kc, cond, kc->epilogue_label, 1);
        return;
    }
    if (kc->has_preexit) {
        sk_cstr sk = new_label(kc, "RET_SK");
        emit_branch_cond(kc, cond, sk, 0);
        EBAR0(kc, OP_PREEXIT, 0u, 8u);
        emit_op(kc, OP_EXIT)->is_exit = 1u;
        emit_label(kc, sk);
        return;
    }
    push_temps(kc);
    uint32_t pred = eval_cond(kc, cond, 0u);
    sk_opp op = emit_op(kc, OP_EXIT);
    op->pred = pred;
    op->pred_neg = 0;
    OP_PR1(op, pred);
    op->is_exit = 1u;
    POPT0(kc);
}

static void emit_early_break_if(sk_kcp kc, sk_cexp cond, sk_cstp brk_st)
{
    check_break_valid(kc);
    size_t ld = kc->loop_depth - 1u;
    if (kc->bssy_depth == kc->loop_bssy_base[ld]) {
        emit_branch_cond(kc, cond, kc->loop_end_stack[ld], 1);
        return;
    }
    sk_cstr sk = new_label(kc, "BRK_SK");
    emit_branch_cond(kc, cond, sk, 0);
    compile_stmt(kc, brk_st);
    emit_label(kc, sk);
}


static void collapse_general_ifs(sk_kcp kc, const Skl2Expr **io_cond, const Skl2StmtList **io_then,
    sk_cslp else_b)
{
    Skl2MetaVal cv;
    while (is_single_then_if(*io_then, else_b)) {
        sk_cstp in = (*io_then)->items[0];
        int32_t wuni_mismatch = expr_is_warp_uniform(kc, *io_cond) && !expr_is_warp_uniform(kc, in->e1);
        if (!expr_is_fast_alu(kc, in->e1) || wuni_mismatch || try_val_num(kc, in->e1, &cv))
            break;
        if (is_pred_store_if(kc, in->e1, &in->body, &in->else_body))
            break;
        Skl2Map lt, mt;
        int32_t ic = 0;
        SK_MI(lt);
        SK_MI(mt);
        int32_t can_ic = check_ifconv_stmts(kc, &in->body, &lt, &mt, &ic) && mt.len > 0u && mt.len <= 8u;
        SK_MF(lt);
        SK_MF(mt);
        if (can_ic)
            break;
        *io_cond = mk_bin_e(kc->a, "&&", *io_cond, in->e1);
        *io_then = &in->body;
    }
}

static int32_t is_for_init_bar_if(sk_ckcp kc, sk_cexp cond, sk_cslp then_b,
    sk_cslp else_b)
{
    if (!kc->for_iv_name || !kc->for_iv_init || else_b->len || then_b->len != 1u)
        return 0;
    sk_cstp st = then_b->items[0];
    if (st->kind != STMT_EXPR || st->e1->kind != EXPR_CALL || !SK_SVEQ(st->e1, "barrier"))
        return 0;
    if (cond->kind != EXPR_BIN || (!E_OPEQ(cond, "!=") && !E_OPEQ(cond, ">")))
        return 0;
    return cond->a->kind == EXPR_IDENT && SK_SVEQ(cond->a, kc->for_iv_name)
        && skl2_expr_equal(cond->b, kc->for_iv_init);
}

typedef struct {
    ValSnap *snap;
    sk_vlp then_v;
    size_t snap_n;
    int32_t has_else, then_term, else_term, keep_wu, c_wdiv;
} IfSnapMerge;

static void merge_if_snaps(sk_kcp kc, const IfSnapMerge *m)
{
    if (m->has_else) {
        for (size_t i = 0u; i < m->snap_n; ++i) {
            Val ev = *m->snap[i].val;
            if (m->then_term && m->else_term)
                *m->snap[i].val = m->snap[i].s;
            else if (m->then_term)
                *m->snap[i].val = ev;
            else if (m->else_term)
                *m->snap[i].val = m->then_v[i];
            else
                join_val_prov(kc, m->snap[i].val, &m->then_v[i], &ev, m->keep_wu, m->c_wdiv);
        }
        return;
    }
    for (size_t i = 0u; i < m->snap_n; ++i) {
        if (m->then_term) {
            *m->snap[i].val = m->snap[i].s;
            if (!m->keep_wu)
                m->snap[i].val->is_wuni &= m->then_v[i].is_wuni;
        }
        else
            join_val_prov(kc, m->snap[i].val, &m->snap[i].s, &m->then_v[i], m->keep_wu, m->c_wdiv);
    }
}

static void finish_if_reconv(sk_kcp kc, int32_t wuni, sk_cstr lbl_end, uint32_t bar, sk_cstr lbl_reconv)
{
    if (wuni) {
        emit_label(kc, lbl_end);
        return;
    }
    end_bssy(kc, lbl_end, bar, lbl_reconv);
    if (kc->bssy_has_brk[bar] && kc->loop_depth > 0u) {
        size_t ld = kc->loop_depth - 1u;
        emit_isetp_i(kc, 0u, kc->loop_brk_reg[ld], 0u, ISA_CMP_NE, 1, 13u);
        sk_cstr tgt = kc->bssy_depth > kc->loop_bssy_base[ld]
            ? kc->bssy_end_lbl[kc->bssy_depth - 1u] : kc->loop_end_stack[ld];
        EBRA0(kc, tgt, 0u);
    }
}


static void run_branched_then(sk_kcp kc, sk_cexp cond, sk_cslp then_b,
    sk_cslp else_b, int32_t slane)
{
    uint32_t saved_sw = kc->swarp_id, saved_tlt = kc->tid_lt, saved_ltd = kc->lt_depth;
    int32_t saved_fib = kc->in_for_init_bar;
    kc->in_for_init_bar = is_for_init_bar_if(kc, cond, then_b, else_b);
    kc->single_lane_depth += slane;
    if (!kc->swarp_id)
        kc->swarp_id = expr_single_warp_id(kc, cond);
    push_cond_bounds(kc, cond);
    push_scope(kc);
    compile_scoped_stmts(kc, then_b);
    pop_scope(kc);
    kc->in_for_init_bar = saved_fib;
    kc->swarp_id = saved_sw;
    kc->tid_lt = saved_tlt;
    kc->lt_depth = saved_ltd;
    kc->single_lane_depth -= slane;
}

static void compile_branched_if(sk_kcp kc, sk_cexp cond, sk_cslp then_body,
    sk_cslp else_body)
{
    size_t len_ = else_body->len;
    int32_t raw_wu = expr_is_warp_uniform(kc, cond), wuni = raw_wu || kc->single_lane_depth > 0u,
        wdiv = expr_is_warp_divergent_id(kc, cond), slane = expr_is_single_lane(kc, cond);
    sk_cstr lbl_else = new_label(kc, "ELSE"), lbl_end = new_label(kc, "ENDIF"), lbl_reconv = NULL,
        f_tgt = len_ > 0u ? lbl_else : lbl_end;
    uint32_t bar = 0u;
    if (!wuni)
        emit_div_bssy_cond(kc, cond, lbl_end, f_tgt, &bar, &lbl_reconv);
    else
        emit_branch_cond(kc, cond, f_tgt, 0);
    ValSnap *snap = NULL;
    size_t snap_n = snap_vals(kc, &snap);
    sk_vlp then_v = snap_n > 0u ? skl2_xmalloc(snap_n * sizeof(Val)) : NULL;
    int32_t then_term = stmts_definitely_terminate(kc, then_body),
        else_term = len_ > 0u ? stmts_definitely_terminate(kc, else_body) : 0;
    kc->div_depth += !raw_wu;
    kc->wdiv_depth += wdiv;
    run_branched_then(kc, cond, then_body, else_body, slane);
    for (size_t i = 0u; i < snap_n; ++i)
        then_v[i] = *snap[i].val;
    if (len_ > 0u) {
        EBRA0(kc, lbl_end, ISA_PT);
        emit_label(kc, lbl_else);
        for (size_t i = 0u; i < snap_n; ++i) {
            *snap[i].val = snap[i].s;
            if (then_v[i].ver == snap[i].s.ver && then_v[i].pp_src)
                snap[i].val->pp_src = then_v[i].pp_src;
        }
        push_scope(kc);
        compile_scoped_stmts(kc, else_body);
        pop_scope(kc);
    }
    kc->wdiv_depth -= wdiv;
    kc->div_depth -= !raw_wu;
    int32_t keep_wu = raw_wu && !kc->div_depth;
    IfSnapMerge m = {
        snap, then_v, snap_n, len_ > 0u, then_term, else_term,
        keep_wu, !keep_wu || wdiv || kc->wdiv_depth > 0u
    };
    merge_if_snaps(kc, &m);
    skl2_xfree(then_v);
    skl2_xfree(snap);
    finish_if_reconv(kc, wuni, lbl_end, bar, lbl_reconv);
}

static void collapse_non_wuni_ifs(sk_kcp kc, const Skl2Expr **io_cond, const Skl2StmtList **io_then,
    sk_cslp else_b)
{
    Skl2MetaVal cv;
    while (is_single_then_if(*io_then, else_b) && !expr_is_warp_uniform(kc, *io_cond)) {
        sk_cstp in = (*io_then)->items[0];
        if (!expr_is_fast_alu(kc, *io_cond) || !expr_is_fast_alu(kc, in->e1) || try_val_num(kc, in->e1, &cv))
            break;
        *io_cond = mk_bin_e(kc->a, "&&", *io_cond, in->e1);
        *io_then = &in->body;
    }
}

static void compile_runtime_if(sk_kcp kc, sk_cexp cond, sk_cslp then_body,
    sk_cslp else_body)
{
    Skl2MetaVal cv;
    int32_t sets_pe = 0;
    if (try_val_num(kc, cond, &cv)) {
        sk_cslp b = meta_truthy(&cv) ? then_body : else_body;
        if (b->len > 0u) {
            push_scope(kc);
            compile_scoped_stmts(kc, b);
            pop_scope(kc);
        }
        return;
    }
    if (collapse_early_exit_ifs(kc, &cond, &then_body, else_body))
        return;
    if (!else_body->len && is_early_return_body(then_body, &sets_pe)) {
        emit_early_return_if(kc, cond, sets_pe);
        return;
    }
    if (!else_body->len && then_body->len == 1u && then_body->items[0]->kind == STMT_BREAK) {
        emit_early_break_if(kc, cond, then_body->items[0]);
        return;
    }
    collapse_non_wuni_ifs(kc, &cond, &then_body, else_body);
    if (is_pred_store_if(kc, cond, then_body, else_body)) {
        int32_t rwu = expr_is_warp_uniform(kc, cond), wd = expr_is_warp_divergent_id(kc, cond);
        push_temps(kc);
        uint32_t pred = eval_cond(kc, cond, 0u), ssw = kc->swarp_id, stlt = kc->tid_lt, sltd = kc->lt_depth;
        POPT0(kc);
        if (!kc->swarp_id)
            kc->swarp_id = expr_single_warp_id(kc, cond);
        kc->div_depth += !rwu;
        kc->wdiv_depth += wd;
        kc->pred_store = SK_U8(pred + 1u);
        push_cond_bounds(kc, cond);
        push_scope(kc);
        compile_scoped_stmts(kc, then_body);
        pop_scope(kc);
        kc->pred_store = 0u;
        kc->wdiv_depth -= wd;
        kc->div_depth -= !rwu;
        kc->swarp_id = ssw;
        kc->tid_lt = stlt;
        kc->lt_depth = sltd;
        return;
    }
    if (try_pred_load_if(kc, cond, then_body, else_body) || try_if_convert(kc, cond, then_body, else_body))
        return;
    collapse_general_ifs(kc, &cond, &then_body, else_body);
    compile_branched_if(kc, cond, then_body, else_body);
}

static int32_t check_smem_off(sk_kcp kc, int64_t off, sk_cstr what)
{
    if (off < -0x800000ll || off > 0x7FFFFFll)
        KC_FAIL(kc, "E_CONST",
            "%s shared offset %" PRId64 " exceeds 24-bit signed range", what, off);
    return (int32_t)off;
}

