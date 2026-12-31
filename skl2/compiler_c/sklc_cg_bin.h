#pragma once

typedef struct {
    uint32_t up, ua, b_or_imm, cmp;
    int32_t is_u, is_imm;
} UisetpReq;

static void emit_uisetp_req(sk_kcp kc, const UisetpReq *r)
{
    sk_opp u = emit_ab(kc, r->is_imm ? OP_UISETP_I : OP_UISETP_R, r->up, r->ua);
    u->flags = r->is_u;
    u->fixed_lat = 12u;
    OP_ADD_URD(u, r->ua);
    if (r->is_imm) {
        u->imm = r->b_or_imm;
        u->c = r->cmp;
    } else {
        u->c = r->b_or_imm;
        u->d = r->cmp;
        OP_ADD_URD(u, r->b_or_imm);
    }
    OP_ADD_UWR(u, 63u);
}
#define emit_uisetp_i(kc, up, ua, im, cm, iu) \
    emit_uisetp_req(kc, &(UisetpReq){ (up), ua, im, cm, iu, 1 })
#define emit_uisetp_r(kc, up, ua, ub, cm, iu) \
    emit_uisetp_req(kc, &(UisetpReq){ (up), ua, ub, cm, iu, 0 })

static void emit_umul64_u32(sk_kcp kc, uint32_t ua, uint32_t ub, sk_u32p olo, sk_u32p ohi)
{
    uint32_t a0 = tmp_ur(kc), a1 = tmp_ur(kc), b0 = tmp_ur(kc), b1 = tmp_ur(kc);
    *olo = tmp_ur(kc);
    *ohi = tmp_ur(kc);
    emit_uimad_r(kc, *olo, ua, ub, ISA_URZ);
    emit_ulop3_i(kc, a0, ua, 0xFFFFu, ISA_URZ, 0xC0u);
    emit_ushf_r_i(kc, a1, 16u, ua, 0);
    emit_ulop3_i(kc, b0, ub, 0xFFFFu, ISA_URZ, 0xC0u);
    emit_ushf_r_i(kc, b1, 16u, ub, 0);
    emit_uimad_r(kc, *ohi, a0, b0, ISA_URZ);
    emit_ushf_r_i(kc, *ohi, 16u, *ohi, 0);
    emit_uimad_r(kc, *ohi, a1, b0, *ohi);
    emit_ulop3_i(kc, b0, *ohi, 0xFFFFu, ISA_URZ, 0xC0u);
    emit_ushf_r_i(kc, *ohi, 16u, *ohi, 0);
    emit_uimad_r(kc, a0, a0, b1, b0);
    emit_ushf_r_i(kc, a0, 16u, a0, 0);
    emit_uimad_r(kc, *ohi, a1, b1, *ohi);
    emit_uiadd3_r(kc, *ohi, *ohi, a0, ISA_URZ, 0);
    uint32_t tmps[4] = { a0, a1, b0, b1 };
    rel_ur4(kc, tmps);
}

typedef struct {
    uint32_t dlo, dhi, alo, ahi, blo, bhi;
    int32_t is_sub;
} Uadd64Req;

static void emit_uadd64_req(sk_kcp kc, const Uadd64Req *r)
{
    uint32_t slo = tmp_ur(kc), cy = tmp_ur(kc);
    emit_uiadd3_r(kc, slo, r->alo, r->blo, ISA_URZ, r->is_sub ? 2 : 0);
    emit_ulop3_r(kc, cy, r->alo, r->blo, slo, r->is_sub ? 0x8Eu : 0xD4u);
    emit_ushf_r_i(kc, cy, 31u, cy, 0);
    if (r->is_sub)
        emit_uiadd3_r(kc, r->dhi, r->bhi, cy, r->ahi, 3);
    else
        emit_uiadd3_r(kc, r->dhi, r->ahi, r->bhi, cy, 0);
    emit_umov_r(kc, r->dlo, slo);
    rel_ur(kc, slo);
    rel_ur(kc, cy);
}
#define emit_uadd64_ur(kc, dl, dh, al, ah, bl, bh, sb) \
    emit_uadd64_req(kc, &(Uadd64Req){ (dl), dh, al, ah, bl, bh, (sb) })

static int32_t is_u64_call_name(sk_cstr name)
{
    const LoadSpec *ls = find_load_spec(name);
    if (ls && SK_VTU64(ls))
        return 1;
    static sk_cstr const kU64C[] = {
        "ptr_add", "u32_to_u64", "i32_to_u64", "u64_pack", "param_u64", "bswap64", "globaltimer_u64"
    };
    return str_in(name, kU64C, ARRAY_LEN(kU64C)) || strstr(name, "_u64") != NULL;
}

static int32_t is_u64_ident(sk_kcp kc, sk_cstr name)
{
    sk_vlp v = lookup_var(kc, name);
    if (v)
        return SK_VTU64(v);
    sk_pslp ps = SK_MG(kc->param_offsets, name);
    return ps != NULL && SK_VTU64(ps);
}

static int32_t is_u64_expr(sk_kcp kc, sk_cexp e)
{
    const Skl2Expr *t0, *t1;
    Skl2MetaVal mv;
    if (!e)
        return 0;
    if (unpack_mul_wide(kc, e, &t0, &t1) || (try_val_num(kc, e, &mv) && is_wide_int(&mv)))
        return 1;
    if (e->kind == EXPR_IDENT)
        return is_u64_ident(kc, e->sval);
    if (e->kind == EXPR_UN)
        return !E_OPEQ(e, "!") && is_u64_expr(kc, e->a);
    if (e->kind == EXPR_TERNARY)
        return is_u64_expr(kc, e->b) || is_u64_expr(kc, e->c);
    if (e->kind == EXPR_BIN) {
        if (cmp_op_code(e->op) != 0u || E_OPEQ(e, "&&") || E_OPEQ(e, "||"))
            return 0;
        if (E_OPEQ(e, "<<") || E_OPEQ(e, ">>"))
            return is_u64_expr(kc, e->a);
        return is_u64_expr(kc, e->a) || is_u64_expr(kc, e->b);
    }
    return e->kind == EXPR_CALL && is_u64_call_name(e->sval);
}

static void eval_ureg_word(sk_kcp kc, sk_cexp e, uint32_t urd);
static void eval_ureg_wide(sk_kcp kc, sk_cexp e, uint32_t ulo, uint32_t uhi);

static void eval_ur64_pair(sk_kcp kc, sk_cexp a, sk_cexp b, uint32_t u[4])
{
    u[0] = tmp_ur(kc);
    u[1] = tmp_ur(kc);
    eval_ureg_wide(kc, a, u[0], u[1]);
    u[2] = tmp_ur(kc);
    u[3] = tmp_ur(kc);
    eval_ureg_wide(kc, b, u[2], u[3]);
}
#define eval_ur64_2 eval_ur64_pair

static int32_t can_ureg_cond(sk_kcp kc, sk_cexp c)
{
    while (c->kind == EXPR_UN && E_OPEQ(c, "!"))
        c = c->a;
    if (c->kind == EXPR_BIN && cmp_op_code(c->op) != 0u) {
        if (is_f32_expr(kc, c->a) || is_f32_expr(kc, c->b))
            return 0;
        return (is_u64_expr(kc, c->a) || is_u64_expr(kc, c->b)) ? E_OPEQ(c, "==") || E_OPEQ(c, "!=") : 1;
    }
    return is_f32_expr(kc, c) ? 0 : !(c->kind == EXPR_BIN && (E_OPEQ(c, "&&") || E_OPEQ(c, "||")));
}

static int32_t eval_ureg_cmp_cond(sk_kcp kc, sk_cexp cond)
{
    sk_cexp le = cond->a, re = cond->b;
    sk_cstr op = cond->op;
    if (is_f32_expr(kc, le) || is_f32_expr(kc, re))
        return 0;
    if (is_u64_expr(kc, le) || is_u64_expr(kc, re)) {
        if (!skl2_streq(op, "==") && !skl2_streq(op, "!="))
            return 0;
        uint32_t u[4];
        eval_ur64_pair(kc, le, re, u);
        emit_ulop3_r(kc, u[0], u[0], u[2], ISA_URZ, 0x3Cu);
        emit_ulop3_r(kc, u[1], u[1], u[3], ISA_URZ, 0x3Cu);
        emit_ulop3_r(kc, u[0], u[0], u[1], ISA_URZ, 0xFCu);
        emit_uisetp_i(kc, 0u, u[0], 0u, cmp_op_code(op), 1);
        rel_ur4(kc, u);
        return 1;
    }
    int32_t pcs = kc->ctx_sgn;
    kc->ctx_sgn = -1;
    Skl2MetaVal lc, rc;
    int32_t hlc = try_val_int(kc, le, &lc), hrc = try_val_int(kc, re, &rc);
    kc->ctx_sgn = pcs;
    if (hlc && !hrc) {
        sk_cexp t = le;
        le = re;
        re = t;
        op = flip_cmp_op(op);
        rc = lc;
        hrc = 1;
    }
    int32_t is_u = !(is_i32_expr(kc, le) || is_i32_expr(kc, re));
    uint32_t ua = tmp_ur(kc);
    eval_ureg_word(kc, le, ua);
    if (hrc)
        emit_uisetp_i(kc, 0u, ua, SK_U32((uint64_t)rc.ival & 0xFFFFFFFFu), cmp_op_code(op), is_u);
    else {
        uint32_t ub = tmp_ur(kc);
        eval_ureg_word(kc, re, ub);
        emit_uisetp_r(kc, 0u, ua, ub, cmp_op_code(op), is_u);
        rel_ur(kc, ub);
    }
    rel_ur(kc, ua);
    return 1;
}

static int32_t eval_ureg_cond(sk_kcp kc, sk_cexp cond, sk_i32p out_uneg)
{
    if (cond->kind == EXPR_UN && E_OPEQ(cond, "!")) {
        if (!eval_ureg_cond(kc, cond->a, out_uneg))
            return 0;
        *out_uneg = !*out_uneg;
        return 1;
    }
    if (cond->kind == EXPR_BIN && cmp_op_code(cond->op) != 0u) {
        if (!eval_ureg_cmp_cond(kc, cond))
            return 0;
        *out_uneg = 0;
        return 1;
    }
    if (is_f32_expr(kc, cond))
        return 0;
    if (cond->kind == EXPR_BIN && (E_OPEQ(cond, "&&") || E_OPEQ(cond, "||")))
        return 0;
    if (is_u64_expr(kc, cond)) {
        uint32_t alo = tmp_ur(kc), ahi = tmp_ur(kc);
        eval_ureg_wide(kc, cond, alo, ahi);
        emit_ulop3_r(kc, alo, alo, ahi, ISA_URZ, 0xFCu);
        emit_uisetp_i(kc, 0u, alo, 0u, ISA_CMP_NE, 1);
        rel_ur(kc, alo);
        rel_ur(kc, ahi);
    } else {
        uint32_t ua = tmp_ur(kc);
        eval_ureg_word(kc, cond, ua);
        emit_uisetp_i(kc, 0u, ua, 0u, ISA_CMP_NE, 1);
        rel_ur(kc, ua);
    }
    *out_uneg = 0;
    return 1;
}

static int32_t try_emit_ureg_branch(sk_kcp kc, sk_cexp cond, sk_cstr target, int32_t branch_if_true)
{
    if (kc->div_depth > 0u || !expr_is_warp_uniform(kc, cond) || !expr_touches_ureg(kc, cond))
        return 0;
    int32_t uneg = 0;
    push_temps(kc);
    if (!eval_ureg_cond(kc, cond, &uneg)) {
        POPT0(kc);
        return 0;
    }
    emit_bra_u(kc, target, 0u, branch_if_true ? uneg : !uneg);
    POPT0(kc);
    return 1;
}

static void emit_up0_sel_i(sk_kcp kc, uint32_t urd, uint32_t val, int32_t is_imm, int32_t uneg)
{
    sk_opp po = is_imm
        ? emit_uiadd3_i(kc, urd, ISA_URZ, val, ISA_URZ, 0)
        : emit_uiadd3_r(kc, urd, val, ISA_URZ, ISA_URZ, 0);
    po->pred = 8u;
    po->pred_neg = uneg;
    OP_ADD_URD(po, 63u);
    OP_ADD_URD(po, urd);
}

static void ureg_copy_if_diff(sk_kcp kc, uint32_t urd, uint32_t urs)
{
    if (urd != urs)
        emit_umov_r(kc, urd, urs);
}

static int32_t try_ureg_var_sym(sk_kcp kc, sk_cstr name, uint32_t urd)
{
    sk_vlp v = lookup_var(kc, name);
    if (v) {
        if (v->unset_mask)
            fail_uninit(kc, name);
        if (SK_VTF32(v) || v->nregs != 1u)
            KC_FAIL(kc, "E_TYPE", "cannot assign %s to 32-bit ureg", v->vtype);
        if (!v->is_ureg)
            return 0;
        ureg_copy_if_diff(kc, urd, v->urs[0]);
        return 1;
    }
    sk_pslp ps = SK_MG(kc->param_offsets, name);
    int32_t ok_p = ps != NULL && !SK_VTF32(ps) && ps->pbytes == 4u;
    if (!ok_p || ps->c_off >= 0x8000u || (ps->c_off & 3u))
        return 0;
    int32_t ur = kc_get_uni(kc, 1u, ps->c_off, 1u);
    if (ur < 0)
        return 0;
    ureg_copy_if_diff(kc, urd, (uint32_t)ur);
    return 1;
}

static int32_t try_ureg_word_ident(sk_kcp kc, sk_cexp e, uint32_t urd)
{
    if (e->kind == EXPR_IDENT)
        return try_ureg_var_sym(kc, e->sval, urd);
    if ((e->kind != EXPR_INDEX && e->kind != EXPR_FIELD) || e->a->kind != EXPR_IDENT)
        return 0;
    sk_vlp v = lookup_var(kc, e->a->sval);
    if (!v || !v->is_ureg)
        return 0;
    uint32_t idx = vec_idx(kc, v, e->kind == EXPR_FIELD, e->sval, e->b);
    if ((v->unset_mask & SK_U8(1u << idx)) != 0u)
        fail_uninit(kc, e->a->sval);
    ureg_copy_if_diff(kc, urd, v->urs[idx]);
    return 1;
}

static int32_t try_ureg_word_unary(sk_kcp kc, sk_cexp e, uint32_t urd)
{
    if (e->kind != EXPR_UN || is_f32_expr(kc, e->a))
        return 0;
    if (E_OPEQ(e, "-")) {
        uint32_t ua = tmp_ur(kc);
        eval_ureg_word(kc, e->a, ua);
        emit_uiadd3_r(kc, urd, ISA_URZ, ua, ISA_URZ, 2);
        return 1;
    }
    if (E_OPEQ(e, "~")) {
        uint32_t ua = tmp_ur(kc);
        eval_ureg_word(kc, e->a, ua);
        emit_ulop3_i(kc, urd, ua, 0u, ISA_URZ, 0x0Fu);
        return 1;
    }
    if (E_OPEQ(e, "!")) {
        int32_t un = 0;
        if (eval_ureg_cond(kc, e->a, &un)) {
            emit_umov_i(kc, urd, 0u);
            emit_up0_sel_i(kc, urd, 1u, 1, !un);
            return 1;
        }
    }
    return 0;
}

static int32_t try_ureg_word_ternary(sk_kcp kc, sk_cexp e, uint32_t urd)
{
    Skl2MetaVal ca, cb;
    if (e->kind != EXPR_TERNARY || is_f32_expr(kc, e) || !can_ureg_cond(kc, e->a))
        return 0;
    int32_t ht = try_val_int(kc, e->b, &ca) && !is_wide_int(&ca),
        hf = try_val_int(kc, e->c, &cb) && !is_wide_int(&cb), un = 0;
    uint32_t ut = ht ? (uint32_t)ca.ival : tmp_ur(kc), uf = hf ? (uint32_t)cb.ival : tmp_ur(kc);
    if (!ht)
        eval_ureg_word(kc, e->b, ut);
    if (!hf)
        eval_ureg_word(kc, e->c, uf);
    int32_t ok = eval_ureg_cond(kc, e->a, &un);
    if (ok) {
        if (hf)
            emit_umov_i(kc, urd, uf);
        else if (uf != urd)
            emit_umov_r(kc, urd, uf);
        emit_up0_sel_i(kc, urd, ut, ht, un);
    }
    if (!ht)
        rel_ur(kc, ut);
    if (!hf)
        rel_ur(kc, uf);
    return ok;
}

static int32_t try_ureg_sr_call(sk_kcp kc, sk_cstr name, uint32_t urd)
{
    static const struct {
        sk_cstr k;
        uint32_t id;
        uint8_t kd;
    } kUsr[] = {
        {"ctaid_x", ISA_SR_CTAID_X, 2u}, {"ctaid_y", ISA_SR_CTAID_Y, 2u}, {"ctaid_z", ISA_SR_CTAID_Z, 2u},
        {"ntid_x", ISA_C0_NTID_X, 1u}, {"ntid_y", ISA_C0_NTID_Y, 1u},
        {"grid_x", ISA_C0_NCTAID_X, 1u}, {"grid_y", ISA_C0_NCTAID_Y, 1u}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kUsr); ++i) {
        if (!skl2_streq(name, kUsr[i].k))
            continue;
        int32_t ur = kc_get_uni(kc, kUsr[i].kd, kUsr[i].id, 1u);
        if (ur < 0)
            return 0;
        ureg_copy_if_diff(kc, urd, (uint32_t)ur);
        return 1;
    }
    return 0;
}

static int32_t try_ureg_word_call(sk_kcp kc, sk_cexp e, uint32_t urd)
{
    if (e->kind != EXPR_CALL)
        return 0;
    if (!e->arg_count && try_ureg_sr_call(kc, e->sval, urd))
        return 1;
    if ((SK_SVEQ(e, "u64_lo") || SK_SVEQ(e, "u64_hi")) && e->arg_count == 1u) {
        uint32_t tl = tmp_ur(kc), th = tmp_ur(kc);
        eval_ureg_wide(kc, EA0(e), tl, th);
        emit_umov_r(kc, urd, e->sval[4] == 'h' ? th : tl);
        return 1;
    }
    if (SK_SVEQ(e, "param_u32") && is_const_param_call(kc, e)) {
        sk_pslp ps = SK_MG(kc->param_offsets, EA0(e)->sval);
        Skl2MetaVal ca;
        try_val_int(kc, EA1(e), &ca);
        uint32_t coff = ps->c_off + (uint32_t)ca.ival;
        int32_t ur = (coff < 0x8000u && (coff & 3u) == 0u) ? kc_get_uni(kc, 1u, coff, 1u) : -1;
        if (ur >= 0) {
            ureg_copy_if_diff(kc, urd, (uint32_t)ur);
            return 1;
        }
    }
    return 0;
}

static int32_t try_ureg_word_shift(sk_kcp kc, sk_cexp e, sk_cmvp cb, uint32_t urd)
{
    int64_t ival_ = cb->ival;
    if (ival_ < 0 || ival_ >= 32)
        return 0;
    if (!E_OPEQ(e, "<<") && !E_OPEQ(e, ">>"))
        return 0;
    uint32_t ua = tmp_ur(kc);
    eval_ureg_word(kc, e->a, ua);
    if (!ival_)
        emit_umov_r(kc, urd, ua);
    else if (e->op[0] == '<')
        emit_ushf_l_i(kc, urd, ua, (uint32_t)ival_, ISA_URZ);
    else
        emit_ushf_r_i(kc, urd, (uint32_t)ival_, ua, is_i32_expr(kc, e->a));
    return 1;
}

static void emit_ureg_mul_imm(sk_kcp kc, sk_cexp ve, uint32_t imm, uint32_t urd)
{
    if (!imm) {
        emit_umov_i(kc, urd, 0u);
        return;
    }
    uint32_t ua = tmp_ur(kc);
    eval_ureg_word(kc, ve, ua);
    if (imm == 1u)
        emit_umov_r(kc, urd, ua);
    else if ((imm & (imm - 1u)) == 0u)
        emit_ushf_l_i(kc, urd, ua, (uint32_t)__builtin_ctz(imm), ISA_URZ);
    else
        emit_uimad_i(kc, urd, ua, imm, ISA_URZ);
}

typedef struct UregBinImm {
    sk_cexp e;
    int32_t ha, hb;
    uint32_t imm_a, imm_b;
} UregBinImm;

static void emit_ureg_add_imm(sk_kcp kc, sk_cexp ve, uint32_t imm, uint32_t urd)
{
    uint32_t ua = tmp_ur(kc);
    eval_ureg_word(kc, ve, ua);
    if (!imm)
        emit_umov_r(kc, urd, ua);
    else
        emit_uiadd3_i(kc, urd, ua, imm, ISA_URZ, 0);
}

static int32_t try_ureg_word_bin_imm(sk_kcp kc, const UregBinImm *bi, uint32_t urd)
{
    sk_cexp e_ = bi->e;
    uint32_t imm = bi->hb ? bi->imm_b : bi->imm_a;
    sk_cexp ve = bi->hb ? e_->a : e_->b;
    uint32_t lut = bit_lut(e_->op);
    if (E_OPEQ(e_, "+")) {
        emit_ureg_add_imm(kc, ve, imm, urd);
        return 1;
    }
    if (E_OPEQ(e_, "-") && bi->hb) {
        emit_ureg_add_imm(kc, e_->a, 0u - imm, urd);
        return 1;
    }
    if (E_OPEQ(e_, "-") && bi->ha) {
        uint32_t ub = tmp_ur(kc);
        eval_ureg_word(kc, e_->b, ub);
        if (!imm)
            emit_uiadd3_r(kc, urd, ISA_URZ, ub, ISA_URZ, 2);
        else
            emit_uiadd3_i(kc, urd, ub, imm, ISA_URZ, 1);
        return 1;
    }
    if (E_OPEQ(e_, "*")) {
        emit_ureg_mul_imm(kc, ve, imm, urd);
        return 1;
    }
    if (lut) {
        uint32_t ua = tmp_ur(kc);
        eval_ureg_word(kc, ve, ua);
        emit_ulop3_i(kc, urd, ua, imm, ISA_URZ, lut);
        return 1;
    }
    return 0;
}

static int32_t emit_ureg_reg_bin(sk_kcp kc, sk_cexp e, uint32_t urd)
{
    uint32_t lut = bit_lut(e->op);
    int32_t add_sub = E_OPEQ(e, "+") || E_OPEQ(e, "-");
    if (!add_sub && !E_OPEQ(e, "*") && !lut)
        return 0;
    uint32_t ua = tmp_ur(kc), ub = tmp_ur(kc);
    eval_ureg_word(kc, e->a, ua);
    eval_ureg_word(kc, e->b, ub);
    if (add_sub)
        emit_uiadd3_r(kc, urd, ua, ub, ISA_URZ, e->op[0] == '-' ? 2 : 0);
    else if (e->op[0] == '*')
        emit_uimad_r(kc, urd, ua, ub, ISA_URZ);
    else
        emit_ulop3_r(kc, urd, ua, ub, ISA_URZ, lut);
    return 1;
}


static int32_t try_ureg_word_bin(sk_kcp kc, sk_cexp e, uint32_t urd)
{
    if (e->kind != EXPR_BIN || is_f32_expr(kc, e->a) || is_f32_expr(kc, e->b))
        return 0;
    int32_t un = 0;
    if (!(cmp_op_code(e->op) == 0u || !eval_ureg_cond(kc, e, &un))) {
        emit_umov_i(kc, urd, 0u);
        emit_up0_sel_i(kc, urd, 1u, 1, un);
        return 1;
    }
    if (is_u64_expr(kc, e->a) || is_u64_expr(kc, e->b) || E_OPEQ(e, "/"))
        return 0;
    Skl2MetaVal ca, cb;
    int32_t ha = try_val_int(kc, e->a, &ca) && !is_wide_int(&ca),
        hb = try_val_int(kc, e->b, &cb) && !is_wide_int(&cb);
    if (hb && try_ureg_word_shift(kc, e, &cb, urd))
        return 1;
    UregBinImm bi = { e, ha, hb, ha ? (uint32_t)ca.ival : 0u, hb ? (uint32_t)cb.ival : 0u };
    return ((ha || hb) && try_ureg_word_bin_imm(kc, &bi, urd)) ? 1 : emit_ureg_reg_bin(kc, e, urd);
}

static void eval_ureg_word(sk_kcp kc, sk_cexp e, uint32_t urd)
{
    Skl2MetaVal mv;
    if (try_val_num(kc, e, &mv)) {
        if (mv.kind == META_FLOAT)
            KC_FAIL(kc, "E_TYPE", "cannot assign float constant to integer ureg");
        emit_umov_i(kc, urd, SK_U32((uint64_t)mv.ival & 0xFFFFFFFFu));
        return;
    }
    if (try_ureg_word_ident(kc, e, urd) || try_ureg_word_unary(kc, e, urd))
        return;
    if (try_ureg_word_ternary(kc, e, urd) || try_ureg_word_call(kc, e, urd))
        return;
    if (try_ureg_word_bin(kc, e, urd))
        return;
    emit_r2ur(kc, urd, eval_u32_int(kc, e, "ureg"));
}

