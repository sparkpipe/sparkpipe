#pragma once


static int32_t try_direct_uni_call(sk_kcp kc, sk_cexp e, uint8_t unr, int32_t alloc)
{
    static const struct {
        sk_cstr k;
        uint32_t id;
        uint8_t kd;
    } kU[] = {
        {"ctaid_x", ISA_SR_CTAID_X, 2u}, {"ctaid_y", ISA_SR_CTAID_Y, 2u}, {"ctaid_z", ISA_SR_CTAID_Z, 2u},
        {"ntid_x", ISA_C0_NTID_X, 1u}, {"ntid_y", ISA_C0_NTID_Y, 1u},
        {"grid_x", ISA_C0_NCTAID_X, 1u}, {"grid_y", ISA_C0_NCTAID_Y, 1u}
    };
    for (size_t i = 0u; unr == 1u && !e->arg_count && i < ARRAY_LEN(kU); ++i) {
        if (SK_SVEQ(e, kU[i].k))
            return alloc ? kc_get_uni(kc, kU[i].kd, kU[i].id, 1u) : 1;
    }
    int32_t p_w = unr == 1u && SK_SVEQ(e, "param_u32"),
        p_d = unr == 2u && SK_SVEQ(e, "param_u64");
    if ((p_w || p_d) && is_const_param_call(kc, e)) {
        sk_pslp ps = SK_MG(kc->param_offsets, EA0(e)->sval);
        Skl2MetaVal mv;
        try_val_int(kc, EA1(e), &mv);
        uint32_t coff = ps->c_off + (uint32_t)mv.ival;
        if (coff < 0x8000u && (coff & (unr * 4u - 1u)) == 0u)
            return alloc ? kc_get_uni(kc, 1u, coff, unr) : 1;
    }
    return -1;
}

static int32_t try_direct_uni_ur(sk_kcp kc, sk_cexp e, uint8_t unr, int32_t alloc)
{
    if (e->kind == EXPR_IDENT)
        {
            sk_vlp v = alloc ? lookup_var(kc, e->sval) : NULL;
            int32_t ok_v = v != NULL && v->is_ureg && v->nregs == unr && !v->unset_mask;
            if (ok_v && !SK_MH(kc->assigned_vars, e->sval))
                return (int32_t)v->urs[0];
            sk_pslp ps = SK_MG(kc->param_offsets, e->sval);
            int32_t ok_p = ps != NULL && !SK_VTEQ(ps, "blob") && !SK_VTF32(ps);
            if (!ok_p || ps->pbytes != (uint32_t)unr * 4u || ps->c_off >= 0x8000u)
                return -1;
            if ((ps->c_off & (ps->pbytes - 1u)) != 0u)
                return -1;
            return alloc ? kc_get_uni(kc, 1u, ps->c_off, unr) : 1;
        }
    if (e->kind == EXPR_CALL)
        return try_direct_uni_call(kc, e, unr, alloc);
    return -1;
}

static int32_t can_promote_ureg_decl(sk_kcp kc, sk_cstp st, int32_t is_immut)
{
    if (!st->storage || !skl2_streq(st->storage, "ureg"))
        return 0;
    if (kc->div_depth > 0u || kc->warp_ret_div)
        return 0;
    if (!SK_VTU32(st) && !SK_VTI32(st) && !SK_VTU64(st))
        return 0;
    if (st->e1 && !expr_is_warp_uniform(kc, st->e1))
        return 0;
    if (is_immut)
        return 1;
    if (!kc->cur_stmts || kc->cur_stmt_idx + 1u >= kc->cur_stmts->len)
        return kc->cur_stmts != NULL;
    Skl2StmtList rem = {
        &kc->cur_stmts->items[kc->cur_stmt_idx + 1u],
        kc->cur_stmts->len - (kc->cur_stmt_idx + 1u),
        0u
    };
    Val dv;
    SK_ZERO(dv);
    dv.vtype = st->vtype;
    dv.is_wuni = dv.is_lane = 1u;
    dv.inv_max = ~0u;
    push_scope(kc);
    bind_var(kc, st->name, &dv);
    int32_t rd = 0, rwd = 0;
    for (int32_t p = 0, chg = 1; p < 4 && chg && dv.is_wuni && !rd; ++p) {
        chg = 0;
        scan_loop_uni(kc, &rem, 0, kc->wdiv_depth > 0u, &rd, &rwd, &rd, &rwd, &chg);
    }
    SK_MF(kc->scopes[--kc->scope_depth]);
    return dv.is_wuni != 0u && !rd;
}

static void compile_loop_body(sk_kcp kc, sk_cslp body, sk_cstr lbl_end, sk_vlp brk_v)
{
    if (kc->loop_depth >= 64u)
        KC_FAIL(kc, "E_COMPLEXITY", "loop nesting exceeds 64");
    ValSnap *snap = NULL;
    size_t snap_n = snap_vals(kc, &snap), d = kc->loop_depth;
    kc->loop_end_stack[d] = lbl_end;
    kc->loop_bssy_base[d] = (uint8_t)kc->bssy_depth;
    kc->loop_used_brk[d] = 0u;
    kc->loop_brk_reg[d] = brk_v ? VR0(brk_v) : ISA_RZ;
    kc->loop_depth++;
    push_scope(kc);
    compile_scoped_stmts(kc, body);
    pop_scope(kc);
    kc->loop_depth--;
    if (brk_v)
        ra_free_regs(&kc->alloc, brk_v->regs, 1u);
    for (size_t i = 0u; i < snap_n; ++i) {
        Val lv = *snap[i].val;
        join_val_prov(kc, snap[i].val, &snap[i].s, &lv, !kc->div_depth, kc->div_depth > 0u || kc->wdiv_depth > 0u);
    }
    skl2_xfree(snap);
}

