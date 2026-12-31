#pragma once

static void ureg_mov_pair(sk_kcp kc, uint32_t ulo, uint32_t uhi, uint32_t slo, uint32_t shi)
{
    if (ulo == shi) {
        uint32_t s = tmp_ur(kc);
        emit_umov_r(kc, s, shi);
        emit_umov_r(kc, ulo, slo);
        emit_umov_r(kc, uhi, s);
        return;
    }
    if (ulo != slo)
        emit_umov_r(kc, ulo, slo);
    if (uhi != shi)
        emit_umov_r(kc, uhi, shi);
}

static int32_t try_ureg_wide_ident(sk_kcp kc, sk_cstr name, uint32_t ulo, uint32_t uhi)
{
    sk_vlp v = lookup_var(kc, name);
    if (v) {
        if (v->unset_mask)
            fail_uninit(kc, name);
        if (!v->is_ureg || v->nregs != 2u)
            return 0;
        ureg_mov_pair(kc, ulo, uhi, v->urs[0], v->urs[1]);
        return 1;
    }
    sk_pslp ps = SK_MG(kc->param_offsets, name);
    int32_t ok_p = ps != NULL && SK_VTU64(ps) && ps->pbytes == 8u;
    if (!ok_p || ps->c_off >= 0x8000u || (ps->c_off & 7u))
        return 0;
    int32_t ur = kc_get_uni(kc, 1u, ps->c_off, 2u);
    if (ur < 0)
        return 0;
    ureg_copy_if_diff(kc, ulo, (uint32_t)ur);
    ureg_copy_if_diff(kc, uhi, (uint32_t)ur + 1u);
    return 1;
}

static int32_t can_ureg_ptr_fast(sk_kcp kc, sk_cexp e, int32_t hsc, sk_cmvp sc)
{
    if (is_i32_expr(kc, EA1(e)) || is_u64_expr(kc, EA1(e)))
        return 0;
    return hsc ? !sc->is_u64 && sc->ival > 0 && sc->ival <= 0xFFFFFFFFll : !is_i32_expr(kc, EA2(e))
        && !is_u64_expr(kc, EA2(e));
}

static void eval_ureg_ptr_fast(sk_kcp kc, sk_cexp e, int32_t hsc, uint32_t sv, uint32_t p[2])
{
    uint32_t ui = tmp_ur(kc);
    eval_ureg_word(kc, EA1(e), ui);
    uint64_t mx = (uint64_t)expr_max_u32(kc, EA1(e)) * SK_U64(hsc ? sv : expr_max_u32(kc, EA2(e)));
    if (hsc && sv == 1u) {
        p[0] = ui;
        ui = ISA_URZ;
    } else if (hsc && (sv & (sv - 1u)) == 0u) {
        uint32_t sh = (uint32_t)__builtin_ctz(sv);
        p[0] = tmp_ur(kc);
        p[1] = tmp_ur(kc);
        emit_ushf_l_i(kc, p[0], ui, sh, ISA_URZ);
        emit_ushf_r_i(kc, p[1], 32u - sh, ui, 0);
    } else if (mx <= 0xFFFFFFFFull) {
        p[0] = tmp_ur(kc);
        if (hsc)
            emit_uimad_i(kc, p[0], ui, sv, ISA_URZ);
        else {
            uint32_t us = tmp_ur(kc);
            eval_ureg_word(kc, EA2(e), us);
            emit_uimad_r(kc, p[0], ui, us, ISA_URZ);
            rel_ur(kc, us);
        }
    } else {
        uint32_t us = tmp_ur(kc);
        if (hsc)
            emit_umov_i(kc, us, sv);
        else
            eval_ureg_word(kc, EA2(e), us);
        emit_umul64_u32(kc, ui, us, &p[0], &p[1]);
        rel_ur(kc, us);
    }
    rel_ur(kc, ui);
}


static void eval_ureg_ptr_add(sk_kcp kc, sk_cexp e, uint32_t ulo, uint32_t uhi)
{
    Skl2MetaVal ic, sc;
    uint32_t b[2] = { tmp_ur(kc), tmp_ur(kc) };
    uint32_t p[2] = { ISA_URZ, ISA_URZ };
    eval_ureg_wide(kc, EA0(e), b[0], b[1]);
    int32_t hic = try_val_int(kc, EA1(e), &ic), hsc = try_val_int(kc, EA2(e), &sc);
    if ((hic && !ic.ival) || (hsc && !sc.ival)) {
        emit_umov_r(kc, ulo, b[0]);
        emit_umov_r(kc, uhi, b[1]);
        return;
    }
    if (hic && hsc) {
        uint64_t bo_ = (uint64_t)ic.ival * (uint64_t)sc.ival;
        p[0] = tmp_ur(kc);
        emit_umov_i(kc, p[0], (uint32_t)bo_);
        if ((bo_ >> 32u)) {
            p[1] = tmp_ur(kc);
            emit_umov_i(kc, p[1], SK_U32(bo_ >> 32u));
        }
    } else if (can_ureg_ptr_fast(kc, e, hsc, &sc)) {
        eval_ureg_ptr_fast(kc, e, hsc, hsc ? (uint32_t)sc.ival : 0u, p);
    } else {
        uint32_t u[4];
        eval_ur64_2(kc, EA1(e), EA2(e), u);
        emit_umul64_u32(kc, u[0], u[2], &p[0], &p[1]);
        emit_uimad_r(kc, p[1], u[0], u[3], p[1]);
        emit_uimad_r(kc, p[1], u[1], u[2], p[1]);
        rel_ur4(kc, u);
    }
    emit_uadd64_ur(kc, ulo, uhi, b[0], b[1], p[0], p[1], 0);
    uint32_t rels[4] = { b[0], b[1], p[0], p[1] };
    rel_ur4(kc, rels);
}

static int32_t try_ureg_wide_call(sk_kcp kc, sk_cexp e, uint32_t ulo, uint32_t uhi)
{
    Skl2MetaVal ic;
    int32_t is_ext = SK_SVEQ(e, "u32_to_u64") || SK_SVEQ(e, "i32_to_u64");
    if (is_ext && e->arg_count == 1u) {
        eval_ureg_word(kc, EA0(e), ulo);
        if (e->sval[0] == 'i' || is_i32_expr(kc, EA0(e)))
            emit_ushf_r_i(kc, uhi, 31u, ulo, 1);
        else
            emit_umov_i(kc, uhi, 0u);
        return 1;
    }
    if (SK_SVEQ(e, "u64_pack") && e->arg_count == 2u) {
        uint32_t tl = tmp_ur(kc);
        eval_ureg_word(kc, EA0(e), tl);
        eval_ureg_word(kc, EA1(e), uhi);
        emit_umov_r(kc, ulo, tl);
        return 1;
    }
    if (SK_SVEQ(e, "param_u64") && is_const_param_call(kc, e)) {
        sk_pslp ps = SK_MG(kc->param_offsets, EA0(e)->sval);
        try_val_int(kc, EA1(e), &ic);
        uint32_t coff = ps->c_off + (uint32_t)ic.ival;
        int32_t ur = (coff < 0x8000u && (coff & 7u) == 0u) ? kc_get_uni(kc, 1u, coff, 2u) : -1;
        if (ur >= 0) {
            ureg_copy_if_diff(kc, ulo, (uint32_t)ur);
            ureg_copy_if_diff(kc, uhi, (uint32_t)ur + 1u);
            return 1;
        }
    }
    int32_t ok_ptr = SK_SVEQ(e, "ptr_add") && e->arg_count == 3u;
    if (ok_ptr && !is_f32_expr(kc, EA1(e)) && !is_f32_expr(kc, EA2(e))) {
        eval_ureg_ptr_add(kc, e, ulo, uhi);
        return 1;
    }
    return 0;
}


static void emit_ureg_wide_right(sk_kcp kc, uint32_t al, uint32_t ah, uint32_t sh, uint32_t dst[2])
{
    if (sh >= 32u) {
        emit_umov_i(kc, dst[1], 0u);
        if (sh == 32u)
            emit_umov_r(kc, dst[0], ah);
        else
            emit_ushf_r_i(kc, dst[0], sh - 32u, ah, 0);
        return;
    }
    uint32_t t0 = tmp_ur(kc), t1 = tmp_ur(kc);
    emit_ushf_r_i(kc, t0, sh, al, 0);
    emit_ushf_l_i(kc, t1, ah, 32u - sh, ISA_URZ);
    emit_ulop3_r(kc, dst[0], t0, t1, ISA_URZ, 0xFCu);
    emit_ushf_r_i(kc, dst[1], sh, ah, 0);
    rel_ur(kc, t0);
    rel_ur(kc, t1);
}

static int32_t try_ureg_wide_shift(sk_kcp kc, sk_cexp e, uint32_t ulo, uint32_t uhi)
{
    Skl2MetaVal sc;
    if (!E_OPEQ(e, "<<") && !E_OPEQ(e, ">>"))
        return 0;
    if (!try_val_int(kc, e->b, &sc) || sc.ival < 0 || sc.ival >= 64)
        return 0;
    uint32_t al = tmp_ur(kc), ah = tmp_ur(kc), sh = (uint32_t)sc.ival, dst[2] = { ulo, uhi };
    eval_ureg_wide(kc, e->a, al, ah);
    if (!sh) {
        emit_umov_r(kc, ulo, al);
        emit_umov_r(kc, uhi, ah);
    } else if (e->op[0] == '<') {
        if (sh >= 32u) {
            emit_umov_i(kc, dst[0], 0u);
            if (sh == 32u)
                emit_umov_r(kc, dst[1], al);
            else
                emit_ushf_l_i(kc, dst[1], al, sh - 32u, ISA_URZ);
        } else {
            uint32_t t0 = tmp_ur(kc), t1 = tmp_ur(kc);
            emit_ushf_l_i(kc, t0, ah, sh, ISA_URZ);
            emit_ushf_r_i(kc, t1, 32u - sh, al, 0);
            emit_ushf_l_i(kc, dst[0], al, sh, ISA_URZ);
            emit_ulop3_r(kc, dst[1], t0, t1, ISA_URZ, 0xFCu);
            rel_ur(kc, t0);
            rel_ur(kc, t1);
        }
    }
    else
        emit_ureg_wide_right(kc, al, ah, sh, dst);
    rel_ur(kc, al);
    rel_ur(kc, ah);
    return 1;
}

static int32_t try_ureg_wide_bin(sk_kcp kc, sk_cexp e, uint32_t ulo, uint32_t uhi)
{
    if (e->kind != EXPR_BIN || is_f32_expr(kc, e->a) || is_f32_expr(kc, e->b))
        return 0;
    uint32_t lut = bit_lut(e->op), u[4];
    if (E_OPEQ(e, "+") || E_OPEQ(e, "-")) {
        eval_ur64_2(kc, e->a, e->b, u);
        emit_uadd64_ur(kc, ulo, uhi, u[0], u[1], u[2], u[3], e->op[0] == '-');
        rel_ur4(kc, u);
        return 1;
    }
    if (E_OPEQ(e, "*")) {
        uint32_t pl, ph;
        eval_ur64_2(kc, e->a, e->b, u);
        emit_umul64_u32(kc, u[0], u[2], &pl, &ph);
        emit_uimad_r(kc, ph, u[0], u[3], ph);
        emit_uimad_r(kc, uhi, u[1], u[2], ph);
        emit_umov_r(kc, ulo, pl);
        rel_ur4(kc, u);
        rel_ur(kc, pl);
        rel_ur(kc, ph);
        return 1;
    }
    if (lut) {
        eval_ur64_2(kc, e->a, e->b, u);
        emit_ulop3_r(kc, ulo, u[0], u[2], ISA_URZ, lut);
        emit_ulop3_r(kc, uhi, u[1], u[3], ISA_URZ, lut);
        rel_ur4(kc, u);
        return 1;
    }
    return try_ureg_wide_shift(kc, e, ulo, uhi);
}

static int32_t try_ureg_wide_misc(sk_kcp kc, sk_cexp e, uint32_t ulo, uint32_t uhi)
{
    const Skl2Expr *mw0, *mw1;
    if (unpack_mul_wide(kc, e, &mw0, &mw1)) {
        uint32_t ua = tmp_ur(kc), ub = tmp_ur(kc), pl, ph;
        eval_ureg_word(kc, mw0, ua);
        eval_ureg_word(kc, mw1, ub);
        emit_umul64_u32(kc, ua, ub, &pl, &ph);
        emit_umov_r(kc, ulo, pl);
        emit_umov_r(kc, uhi, ph);
        return 1;
    }
    if (e->kind == EXPR_CALL && try_ureg_wide_call(kc, e, ulo, uhi))
        return 1;
    if (e->kind == EXPR_TERNARY && !is_f32_expr(kc, e) && can_ureg_cond(kc, e->a)) {
        uint32_t u[4];
        int32_t un = 0;
        eval_ur64_2(kc, e->b, e->c, u);
        int32_t ok = eval_ureg_cond(kc, e->a, &un);
        if (ok) {
            emit_umov_r(kc, ulo, u[2]);
            emit_umov_r(kc, uhi, u[3]);
            emit_up0_sel_i(kc, ulo, u[0], 0, un);
            emit_up0_sel_i(kc, uhi, u[1], 0, un);
        }
        rel_ur4(kc, u);
        if (ok)
            return 1;
    }
    if (e->kind == EXPR_UN && !is_f32_expr(kc, e->a)) {
        uint32_t alo = tmp_ur(kc), ahi = tmp_ur(kc);
        eval_ureg_wide(kc, e->a, alo, ahi);
        if (E_OPEQ(e, "-")) {
            emit_uadd64_ur(kc, ulo, uhi, ISA_URZ, ISA_URZ, alo, ahi, 1);
            return 1;
        }
        if (E_OPEQ(e, "~")) {
            emit_ulop3_i(kc, ulo, alo, 0u, ISA_URZ, 0x0Fu);
            emit_ulop3_i(kc, uhi, ahi, 0u, ISA_URZ, 0x0Fu);
            return 1;
        }
    }
    return 0;
}

static void eval_ureg_wide(sk_kcp kc, sk_cexp e, uint32_t ulo, uint32_t uhi)
{
    Skl2MetaVal mv;
    if (try_val_num(kc, e, &mv)) {
        if (mv.kind == META_FLOAT)
            KC_FAIL(kc, "E_TYPE", "cannot assign float constant to u64 ureg");
        emit_umov_i(kc, ulo, SK_U32((uint64_t)mv.ival & 0xFFFFFFFFu));
        emit_umov_i(kc, uhi, SK_U32(((uint64_t)mv.ival >> 32u) & 0xFFFFFFFFu));
        return;
    }
    if (!is_u64_expr(kc, e)) {
        eval_ureg_word(kc, e, ulo);
        if (is_i32_expr(kc, e))
            emit_ushf_r_i(kc, uhi, 31u, ulo, 1);
        else
            emit_umov_i(kc, uhi, 0u);
        return;
    }
    if (e->kind == EXPR_IDENT && try_ureg_wide_ident(kc, e->sval, ulo, uhi))
        return;
    if (try_ureg_wide_misc(kc, e, ulo, uhi) || try_ureg_wide_bin(kc, e, ulo, uhi))
        return;
    sk_vlp gv = as_u64(kc, EV0(kc, e));
    emit_r2ur(kc, ulo, VR0(gv));
    emit_r2ur(kc, uhi, VR1(gv));
}

static sk_vlp materialize_ureg(sk_kcp kc, sk_cvlp v, sk_vlp hint)
{
    sk_vlp d = (hint != NULL && !hint->is_ureg && SK_VTEQ(hint, v->vtype)) ? hint : alloc_val_war(kc,
        v->vtype, 1);
    for (uint8_t k = 0u; k < v->nregs; ++k)
        emit_mov_u(kc, d->regs[k], v->urs[k]);
    d->is_wuni = 1u;
    d->inv_max = v->inv_max;
    d->smem_sym = v->smem_sym;
    return d;
}

static void emit_word_to_ur(sk_kcp kc, sk_cexp e, uint32_t ur, sk_cstr who)
{
    if ((!kc->div_depth && expr_is_warp_uniform(kc, e)) && !is_f32_expr(kc, e) && !is_u64_expr(kc, e)) {
        eval_ureg_word(kc, e, ur);
        return;
    }
    Skl2MetaVal mv;
    if (try_val_int(kc, e, &mv)) {
        emit_umov_i(kc, ur, (uint32_t)mv.ival);
        return;
    }
    emit_r2ur(kc, ur, eval_u32_int(kc, e, who));
}

static sk_vlp eval_fp_atom_red(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint, int32_t is_void)
{
    uint32_t ur_desc_ = kc->ur_desc;
    int32_t is_bf = strstr(name, "bf16x2") != NULL, is_red = name[0] == 'r' || (is_void && is_bf);
    sk_vlp ptr = EVA0(kc, args);
    require_nregs(kc, ptr, 2u, name);
    uint32_t vr = is_bf ? eval_u32_int(kc, args[1], name) : eval_f32_arg(kc, args[1], name);
    set_recent_ptr(kc, ptr);
    mark_war_r(kc, vr, 8u);
    if (is_red) {
        sk_opp op = emit_abc(kc, OP_REDG_FP, VR0(ptr), vr, ur_desc_);
        op->e = (uint32_t)is_bf;
        op_add_gptr(op, ptr, ur_desc_);
        OP_ADD_RD(op, vr);
        OP_MR1(op, vr);
        op->is_store = 1u;
        return make_rz_val(kc);
    }
    sk_vlp d = DST00(kc, is_bf ? "u32" : "f32", hint);
    sk_opp op = emit_abc(kc, OP_ATOMG_FP, VR0(d), VR0(ptr), vr);
    op->d = ur_desc_;
    op->e = (uint32_t)is_bf;
    op_add_gptr(op, ptr, ur_desc_);
    OP_ADD_RD(op, vr);
    OP_MR1(op, vr);
    OP_WV(op, d);
    op->var_lat = 1u;
    op->is_store = 1u;
    return d;
}

static sk_vlp eval_mbar_wait_call(sk_kcp kc, sk_cstr name, sk_cexpp args)
{
    kc_ensure_tma_urs(kc);
    uint32_t umb = (uint32_t)kc->ur_tma4 + 1u, rp = eval_u32_int(kc, args[1], name), rp31 = TMP_U32(kc);
    emit_word_to_ur(kc, args[0], umb, name);
    ERI_RZ(kc, OP_SHF_L_I, rp31, rp, 31u);
    sk_cstr lw = new_label(kc, "MB_WAIT");
    emit_label(kc, lw);
    sk_opp tw = emit_bar_op(kc, OP_SYNCS_TRYWAIT, 5u, 6u, 1u);
    tw->b = rp31;
    tw->c = umb;
    tw->var_lat = 1u;
    OP_ADD_URD(tw, umb);
    OP_ADD_RD(tw, rp31);
    OP_MR1(tw, rp31);
    op_add_pr(&tw->pwrites, 5u);
    emit_bra(kc, lw, 5u, 1);
    return make_rz_val(kc);
}

static sk_vlp eval_mbar_call(sk_kcp kc, sk_cstr name, sk_cexpp args)
{
    if (skl2_streq(name, "mbar_init")) {
        kc_ensure_tma_urs(kc);
        uint32_t umb = (uint32_t)kc->ur_tma4 + 1u, uv = kc->ur_tma2;
        emit_word_to_ur(kc, args[0], umb, name);
        emit_word_to_ur(kc, args[1], uv, name);
        emit_uiadd3_i(kc, uv, uv, 0x100000u, ISA_URZ, 1);
        emit_ushf_l_i(kc, uv + 1u, uv, 11u, ISA_URZ);
        emit_ushf_l_i(kc, uv, uv, 1u, ISA_URZ);
        sk_opp sy = EBAR0(kc, OP_SYNCS_EXCH64, umb, 6u);
        sy->b = uv;
        OP_ADD_URD(sy, umb);
        OP_ADD_URD(sy, uv);
        OP_ADD_URD(sy, uv + 1u);
        return make_rz_val(kc);
    }
    if (skl2_streq(name, "mbar_arrive_tx")) {
        kc_ensure_tma_urs(kc);
        uint32_t umb = (uint32_t)kc->ur_tma4 + 1u, rtx = ensure_gpr(kc, EVA1(kc, args))->regs[0];
        emit_word_to_ur(kc, args[0], umb, name);
        mark_war_r(kc, rtx, 8u);
        sk_opp sy = EBAR0(kc, OP_SYNCS_ARRIVE_TX, umb, 6u);
        sy->b = rtx;
        OP_ADD_URD(sy, umb);
        OP_ADD_RD(sy, rtx);
        OP_MR1(sy, rtx);
        return make_rz_val(kc);
    }
    return skl2_streq(name, "mbar_wait_parity") ? eval_mbar_wait_call(kc, name, args) : NULL;
}

static sk_vlp eval_tma_load_tile(sk_kcp kc, sk_cstr name, sk_cexpp args)
{
    kc_ensure_tma_urs(kc);
    uint32_t u4 = kc->ur_tma4, u2 = kc->ur_tma2;
    if (!kc->div_depth && expr_is_warp_uniform(kc, args[1]) && is_u64_expr(kc, args[1]))
        eval_ureg_wide(kc, args[1], u2, u2 + 1u);
    else {
        sk_vlp tp = EVA1(kc, args);
        require_nregs(kc, tp, 2u, name);
        emit_r2ur(kc, u2, VR0(tp));
        emit_r2ur(kc, u2 + 1u, VR1(tp));
    }
    emit_word_to_ur(kc, args[0], u4, name);
    emit_word_to_ur(kc, args[4], u4 + 1u, name);
    emit_word_to_ur(kc, args[2], u4 + 2u, name);
    emit_word_to_ur(kc, args[3], u4 + 3u, name);
    sk_opp tm = EBAR0(kc, OP_UTMALDG_2D, u4, 6u);
    tm->b = u2;
    tm->is_store = 1u;
    for (uint32_t k = 0u; k < 4u; ++k)
        OP_ADD_URD(tm, u4 + k);
    OP_ADD_URD(tm, u2);
    OP_ADD_URD(tm, u2 + 1u);
    return make_rz_val(kc);
}

static sk_vlp eval_train_tma_intrinsic(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint,
    int32_t is_void)
{
    static sk_cstr const kFpAt[] = {
        "atomg_add_f32", "atomg_add_bf16x2", "redg_add_f32", "redg_add_bf16x2"
    };
    if (str_in(name, kFpAt, ARRAY_LEN(kFpAt)))
        return eval_fp_atom_red(kc, name, args, hint, is_void);
    if (skl2_streq(name, "cvt_f32x4_e2m1x4")) {
        sk_vlp v = EVA0(kc, args);
        require_nregs(kc, v, 4u, name);
        uint32_t t0 = TMP_U32(kc), t1 = TMP_U32(kc);
        sk_vlp d = DST10(kc, "u32", hint);
        emit_r2(kc, OP_F2FP_E2M1_PACK, t0, VR1(v), VR0(v), 0, PIPE_GEN);
        emit_r2(kc, OP_F2FP_E2M1_PACK, t1, (v->regs[3]), (v->regs[2]), 0, PIPE_GEN);
        emit_ri(kc, OP_PRMT_I, VR0(d), t0, 0x7640u, t1);
        return d;
    }
    sk_vlp mb = eval_mbar_call(kc, name, args);
    if (mb)
        return mb;
    return skl2_streq(name, "tma_load_2d") ? eval_tma_load_tile(kc, name, args) : NULL;
}

static sk_vlp eval_stg_rel_call(sk_kcp kc, sk_cstr name, sk_cexpp args)
{
    int32_t off = 0;
    sk_vlp ptr = eval_addr_offset(kc, args[0], 0, &off), val = EVA1(kc, args);
    int32_t is64 = strncmp(name, "stg64_", sizeof("stg64_") - 1u) == 0,
        is_sys = strcmp(name + strlen(name) - (sizeof("_sys") - 1u), "_sys") == 0;
    if (is64 && val->nregs == 1u)
        val = as_u64(kc, val);
    require_nregs(kc, ptr, 2u, name);
    require_nregs(kc, val, is64 ? 2u : 1u, name);
    set_recent_ptr(kc, ptr);
    EBAR0(kc, OP_MEMBAR, is_sys ? ISA_MEMBAR_ALL_SYS : ISA_MEMBAR_ALL_GPU, 6u);
    EBAR0(kc, OP_ERRBAR, 0u, 6u);
    EBAR0(kc, OP_CGAERRBAR, 0u, 6u);
    uint32_t w = is64 ? ISA_STG_W_64 : ISA_STG_W_32,
        cc = is_sys ? ISA_STG_CACHE_STRONG_SYS : ISA_STG_CACHE_STRONG_GPU;
    emit_stg_op(kc, ptr, val, w, cc, off, ISA_PT)->is_bar = 1u;
    return make_rz_val(kc);
}

static sk_vlp eval_gtimer_call(sk_kcp kc, sk_vlp hint)
{
    sk_vlp d = DST00(kc, "u64", hint);
    uint32_t hi2 = TMP_U32(kc);
    uint32_t r3[3] = { VR1(d), VR0(d), hi2 };
    uint32_t sr3[3] = { ISA_SR_GLOBALTIMERHI, ISA_SR_GLOBALTIMERLO, ISA_SR_GLOBALTIMERHI };
    sk_cstr lbl_retry = new_label(kc, "GT_RETRY");
    emit_label(kc, lbl_retry);
    for (int32_t i = 0; i < 3; ++i) {
        sk_opp gt = EBAR0(kc, OP_CS2R_GT, r3[i], 0u);
        gt->b = sr3[i];
        gt->fixed_lat = 15u;
        OP_ADD_WR(gt, r3[i]);
    }
    emit_setp_r(kc, OP_ISETP_R, 5u, VR1(d), hi2, ISA_CMP_NE, 1);
    EBRA0(kc, lbl_retry, 5u);
    return d;
}

static sk_vlp eval_int_atom_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    static const struct {
        sk_cstr n;
        int32_t is64;
        uint32_t ob;
    } kAtom[] = {
        {"atomg_add_u64", 1, ISA_ATOMG_ADD_64_GPU}, {"atomg_max_u64", 1, ISA_ATOMG_MAX_64_GPU},
        {"atomg_add_u32", 0, ISA_ATOMG_ADD_GPU}, {"atomg_max_u32", 0, ISA_ATOMG_MAX_GPU},
        {"atomg_exch_u32", 0, ISA_ATOMG_EXCH_GPU}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kAtom); ++i) {
        if (!skl2_streq(name, kAtom[i].n))
            continue;
        Val *ptr = EVA0(kc, args), *val = EVA1(kc, args);
        if (kAtom[i].is64 && val->nregs == 1u)
            val = as_u64(kc, val);
        require_nregs(kc, ptr, 2u, name);
        require_nregs(kc, val, kAtom[i].is64 ? 2u : 1u, name);
        sk_vlp d = DST00(kc, kAtom[i].is64 ? "u64" : "u32", hint);
        set_recent_ptr(kc, ptr);
        if (kAtom[i].is64)
            mark_war_val(kc, val, 8u);
        else
            mark_war_r(kc, VR0(val), 8u);
        sk_opp op = emit_abc(kc, OP_ATOMG_U32, VR0(d), VR0(ptr), VR0(val));
        op->d = kc->ur_desc;
        op->e = kAtom[i].ob;
        op_add_gptr(op, ptr, kc->ur_desc);
        if (kAtom[i].is64)
            op_add_rmem(op, val);
        else {
            OP_ADD_RD(op, VR0(val));
            OP_MR1(op, VR0(val));
        }
        OP_WV(op, d);
        op->var_lat = 1u;
        op->is_store = 1u;
        return d;
    }
    return NULL;
}

