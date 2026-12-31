#pragma once


static sk_vlp eval_ballot_call(sk_kcp kc, sk_cexpp args, sk_vlp hint)
{
    uint32_t pred = eval_cond(kc, args[0], 2u);
    sk_vlp d = DST01(kc, "u32", hint);
    if (!kc->div_depth && !(kc->warp_ret_div && kc->has_preexit))
        EBAR0(kc, OP_WARPSYNC_ALL, 0u, 0u)->flags = 1;
    sk_opp vt = emit_ab(kc, OP_VOTE_ANY, VR0(d), pred);
    OP_PR1(vt, pred);
    OP_ADD_WR(vt, VR0(d));
    vt->fixed_lat = 13u;
    return d;
}

static void emit_unary_tbl_op(sk_kcp kc, OpKind k, uint32_t rd, uint32_t ar, uint32_t imm)
{
    if (k == OP_MUFU)
        emit_mufu(kc, rd, ar, imm);
    else if (k == OP_POPC || k == OP_BREV || k == OP_I2FP_U32)
        emit_r1(kc, k, rd, ar, 0, k != OP_I2FP_U32, PIPE_GEN);
    else if (k == OP_LOP3_I)
        emit_lop3_i(kc, rd, ar, imm, 0xC0u, PIPE_LOP3);
    else if (k == OP_F2FP_BF16_PACK)
        emit_r2(kc, k, rd, ISA_RZ, ar, 0, PIPE_GEN);
    else
        ERI_RZ(kc, k, rd, ar, imm);
}

static sk_vlp eval_unary_tbl_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    static const struct {
        sk_ch *n, *vt;
        OpKind k;
        uint32_t imm;
        uint8_t hm, inf;
    } kUn[] = {
        {"popc", "u32", OP_POPC, 0u, 2u, 0u}, {"brev", "u32", OP_BREV, 0u, 2u, 0u},
        {"bswap32", "u32", OP_PRMT_I, 0x0123u, 2u, 0u}, {"u32_to_f32", "f32", OP_I2FP_U32, 0u, 0u, 0u},
        {"bf16_lo", "f32", OP_SHF_L_I, 16u, 0u, 0u}, {"bf16_to_f32", "f32", OP_SHF_L_I, 16u, 0u, 0u},
        {"fabsf", "f32", OP_LOP3_I, 0x7FFFFFFFu, 0u, 1u}, {"bf16_hi", "f32", OP_LOP3_I, 0xFFFF0000u, 0u, 0u},
        {"f32_to_bf16", "u32", OP_F2FP_BF16_PACK, 0u, 1u, 1u}, {"rcp", "f32", OP_MUFU, ISA_MUFU_RCP, 0u, 1u},
        {"rsqrt", "f32", OP_MUFU, ISA_MUFU_RSQ, 0u, 1u}, {"exp2_ftz", "f32", OP_MUFU, ISA_MUFU_EX2, 0u, 1u},
        {"lg2_ftz", "f32", OP_MUFU, ISA_MUFU_LG2, 0u, 1u}, {"sin_ftz", "f32", OP_MUFU, ISA_MUFU_SIN, 0u, 1u},
        {"cos_ftz", "f32", OP_MUFU, ISA_MUFU_COS, 0u, 1u}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kUn); ++i) {
        if (!skl2_streq(name, kUn[i].n))
            continue;
        uint32_t ar = kUn[i].inf ? eval_f32_arg(kc, args[0], name) : eval_u32_int(kc, args[0], name);
        sk_vlp d = dst_for(kc, kUn[i].vt, hint, kUn[i].hm == 1u, kUn[i].hm == 2u);
        emit_unary_tbl_op(kc, kUn[i].k, VR0(d), ar, kUn[i].imm);
        return d;
    }
    return NULL;
}

static sk_vlp eval_binary_tbl_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    static const struct {
        sk_ch *n, *vt;
        OpKind k;
        int32_t fl, any_s;
    } kBin[] = {
        {"maxf", "f32", OP_FMNMX_R, 1, 0}, {"minf", "f32", OP_FMNMX_R, 0, 0},
        {"pack_bf16x2", "u32", OP_F2FP_BF16_PACK, 0, 1}, {"cvt_f32x2_e4m3x2", "u32", OP_F2FP_E4M3_PACK, 0, 1},
        {"cvt_f32x2_e2m1x2", "u32", OP_F2FP_E2M1_PACK, 0, 1}, {"pack_u16x2", "u32", OP_PRMT_I, 0, 1}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kBin); ++i) {
        if (!skl2_streq(name, kBin[i].n))
            continue;
        int32_t inf = kBin[i].k != OP_PRMT_I;
        uint32_t ar = inf ? eval_f32_arg(kc, args[0], name) : eval_u32_int(kc, args[0], name),
            br = inf ? eval_f32_arg(kc, args[1], name) : eval_u32_int(kc, args[1], name);
        sk_vlp d = dst_for(kc, (kBin[i].vt), hint, (kBin[i].any_s), 0);
        if (kBin[i].k == OP_PRMT_I)
            emit_ri(kc, OP_PRMT_I, VR0(d), ar, 0x5410u, br);
        else if (kBin[i].k == OP_FMNMX_R)
            emit_r2(kc, OP_FMNMX_R, VR0(d), ar, br, kBin[i].fl, PIPE_GEN);
        else
            emit_r2(kc, kBin[i].k, VR0(d), br, ar, 0, PIPE_GEN);
        return d;
    }
    return NULL;
}

static sk_vlp eval_wide_conv_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    if (skl2_streq(name, "u64_pack"))
        return emit_pack_args(kc, "u64", args, 2u, hint, name);
    if (skl2_streq(name, "u64_lo") || skl2_streq(name, "u64_hi"))
        return make_lane_val(kc, as_u64(kc, EVA0(kc, args)), skl2_streq(name, "u64_hi"));
    if (skl2_streq(name, "u32_to_u64"))
        return as_u64(kc, EVA0(kc, args));
    if (skl2_streq(name, "mul_wide_u32")) {
        sk_vlp mw = try_eval_mul_wide_pair(kc, args[0], args[1], 1ull, NULL, hint);
        if (!mw)
            KC_FAIL(kc, "E_TYPE", "mul_wide_u32 expects 32-bit unsigned operands");
        return mw;
    }
    return NULL;
}

static sk_vlp eval_bit_wide_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    if (skl2_streq(name, "ctz")) {
        uint32_t ar = eval_u32_int(kc, args[0], name), tmp = TMP_U32(kc);
        sk_vlp d = DST01(kc, "u32", hint);
        emit_r1(kc, OP_BREV, tmp, ar, 0, 1, PIPE_GEN);
        emit_r1(kc, OP_FLO_U32_SH, VR0(d), tmp, 0, 1, PIPE_GEN);
        return d;
    }
    if (skl2_streq(name, "bswap64")) {
        Val *a = as_u64(kc, EVA0(kc, args)), *d = DST00(kc, "u64", hint);
        uint32_t t0 = TMP_U32(kc);
        emit_ri(kc, OP_PRMT_I, t0, VR1(a), 0x0123u, ISA_RZ);
        emit_ri(kc, OP_PRMT_I, VR1(d), VR0(a), 0x0123u, ISA_RZ);
        emit_mov_r(kc, VR0(d), t0);
        return d;
    }
    sk_vlp wv = eval_wide_conv_call(kc, name, args, hint);
    if (wv)
        return wv;
    if (skl2_streq(name, "prmt_i")) {
        uint32_t lo = eval_u32_int(kc, args[0], name), hi = eval_u32_int(kc, args[1], name),
            sel = SK_U32(const_int(kc, args[2], "prmt_i selector") & 0xFFFF);
        sk_vlp d = DST10(kc, "u32", hint);
        emit_ri(kc, OP_PRMT_I, VR0(d), lo, sel, hi);
        return d;
    }
    return NULL;
}

static sk_vlp eval_ldgsts_sym_call(sk_kcp kc, sk_cstr name, sk_cexpp args)
{
    SmemEntry *se = smem_lookup(kc, args[0]);
    Skl2MetaVal ic;
    int32_t has_ic = try_val_int(kc, args[1], &ic), goff = 0;
    sk_vlp ptr = eval_addr_offset(kc, args[2], 2, &goff);
    require_nregs(kc, ptr, 2u, name);
    uint32_t rsm = TMP_U32(kc);
    if (has_ic) {
        uint64_t cap_b = (uint64_t)se->count * (uint64_t)se->elem_bytes;
        int32_t bad_ic = ic.is_u64 || ic.ival < 0 || cap_b < 16ull;
        if (bad_ic || (uint64_t)ic.ival > (cap_b - 16ull) / (uint64_t)se->elem_bytes)
            KC_FAIL(kc, "E_CONST",
                "ldgsts128 shared index %" PRId64 " out of bounds for '%s'", ic.ival, args[0]->sval);
        int64_t b_off = (int64_t)se->offset + ic.ival * (int64_t)se->elem_bytes;
        emit_mov_i(kc, rsm, (uint32_t)check_smem_off(kc, b_off, name));
    } else {
        emit_mul_u32_const(kc, rsm, EVA1(kc, args)->regs[0], se->elem_bytes);
        if (se->offset)
            ERI_RZ(kc, OP_IADD3_I, rsm, rsm, se->offset);
    }
    uint32_t priv = expr_smem_priv_n(kc, args[1], 1u);
    emit_ldgsts(kc, OP_LDGSTS128, rsm, ptr, goff, ISA_PT)->f = pack_smem_f(kc, se->sym_id, priv, args[1], 0);
    return make_rz_val(kc);
}

static sk_vlp eval_ldgsts_raw_call(sk_kcp kc, sk_cstr name, sk_cexpp args)
{
    int32_t is32 = skl2_streq(name, "ldgsts32"), goff = 0;
    uint32_t sym = expr_smem_sym(kc, args[0]), priv = expr_smem_priv_n(kc, args[0], is32 ? 4u : 16u),
        rsm = ensure_gpr(kc, EVA0(kc, args))->regs[0], zp = ISA_PT;
    sk_vlp ptr = eval_addr_offset(kc, args[1], 2, &goff);
    require_nregs(kc, ptr, 2u, name);
    if (skl2_streq(name, "ldgsts128_z")) {
        Skl2MetaVal zc;
        if (!(try_val_int(kc, args[2], &zc) && zc.ival == 1))
            zp = eval_cond(kc, args[2], 1u + (kc->zpred++ & 3u));
    }
    OpKind ok = is32 ? OP_LDGSTS32 : OP_LDGSTS128;
    emit_ldgsts(kc, ok, rsm, ptr, goff, zp)->f = pack_smem_f(kc, sym, priv, args[0], 1);
    return make_rz_val(kc);
}

static sk_vlp eval_lds_addr_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    static const struct {
        sk_ch *n, *vt;
        OpKind k;
        uint32_t wb;
        int32_t fl, any_s;
    } kLdsAddr[] = {
        {"ldsm_x4", "u32x4", OP_LDSM_X4, 0u, 0, 0}, {"ldsm_x4_t", "u32x4", OP_LDSM_X4, 0u, 1, 0},
        {"ldsm_x2", "u32x2", OP_LDSM_X2, 0u, 0, 0}, {"lds32_addr", "u32", OP_LDS_W, 0x08000800u, 0, 1},
        {"lds8_addr", "u32", OP_LDS_W, 0x08000000u, 0, 1}, {"lds128_addr", "u32x4", OP_LDS_W, 0x08000C00u, 0, 0}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kLdsAddr); ++i) {
        if (!skl2_streq(name, kLdsAddr[i].n))
            continue;
        uint32_t nb = kLdsAddr[i].wb == 0x08000000u ? 1u : 16u;
        if (kLdsAddr[i].wb == 0x08000800u)
            nb = 4u;
        uint32_t sym = expr_smem_sym(kc, args[0]),
            priv = kLdsAddr[i].k == OP_LDS_W ? expr_smem_priv_n(kc, args[0], nb) : 0u;
        int32_t soff = 0;
        uint32_t ra = eval_raw_smem_addr(kc, args[0], NULL, &soff);
        sk_vlp d = dst_for(kc, (kLdsAddr[i].vt), hint, (kLdsAddr[i].any_s), 0);
        sk_opp op = emit_ab(kc, kLdsAddr[i].k, VR0(d), ra);
        op->flags = kLdsAddr[i].fl;
        op->offset = soff;
        op->f = pack_smem_f(kc, sym, priv, args[0], 1);
        if (kLdsAddr[i].k == OP_LDS_W) {
            op->c = kc->ur_cga;
            op->d = kLdsAddr[i].wb;
            OP_ADD_URD(op, kc->ur_cga);
        }
        OP_ADD_RD(op, ra);
        OP_MR1(op, ra);
        OP_WV(op, d);
        op->var_lat = 1u;
        mark_war_r(kc, ra, 8u);
        return d;
    }
    return NULL;
}

static uint32_t alloc_mma_sel_ur(sk_kcp kc, sk_cexpp args, size_t argc)
{
    int64_t ba = argc > 5u ? const_int_range(kc, args[5], 0, 3, "mma ba") : 0,
        bb = argc > 6u ? const_int_range(kc, args[6], 0, 3, "mma bb") : 0;
    uint32_t sel_imm = SK_U32(((bb & 3) << 3) | (ba & 3)), slot = SK_U32(((bb & 3) << 2) | (ba & 3));
    if (!sel_imm)
        return ISA_URZ;
    if (!kc->mma_sel_ur[slot]) {
        int32_t su = kc_alloc_ur(kc, 1u, 1u, 6u, 1);
        if (su < 0)
            KC_FAIL(kc, "E_REG_SPILL", "uniform register exhausted for mma_sel");
        uint32_t idx = kc->mma_sel_count++;
        kc->mma_sel_ur[slot] = (uint8_t)su;
        kc->mma_sel_urs[idx] = (uint8_t)su;
        kc->mma_sel_imms[idx] = sel_imm;
    }
    return kc->mma_sel_ur[slot];
}


static sk_vlp finish_mma_op(sk_kcp kc, sk_opp op, sk_vlp const abc[3], sk_vlp d, int32_t is_hmma)
{
    OP_RV(op, abc[0]);
    OP_RV(op, abc[1]);
    if (abc[2])
        OP_RV(op, abc[2]);
    OP_WV(op, d);
    op->fixed_lat = 28u;
    op->pipe = PIPE_MMA;
    mark_war_val(kc, abc[0], is_hmma ? 12u : 20u);
    mark_war_val(kc, abc[1], is_hmma ? 12u : 20u);
    return d;
}

static sk_vlp eval_mma_call(sk_kcp kc, sk_cstr name, sk_cexpp args, size_t argc, sk_vlp hint)
{
    int32_t is_hmma = name[0] == 'h';
    Val *a = EVA0(kc, args), *b = EVA1(kc, args);
    Skl2MetaVal cmv;
    int32_t zero_c = !is_hmma && try_val_int(kc, args[2], &cmv) && !cmv.ival;
    sk_vlp c = zero_c ? NULL : eval_expr(kc, args[2], NULL),
        sa = is_hmma ? NULL : ensure_gpr(kc, EV0(kc, args[3])),
        sb = is_hmma ? NULL : ensure_gpr(kc, EV0(kc, args[4]));
    require_nregs(kc, a, 4u, name);
    require_nregs(kc, b, 2u, name);
    if (c)
        require_nregs(kc, c, 4u, name);
    uint32_t ur_s = ISA_URZ;
    if (!is_hmma) {
        require_nregs(kc, sa, 1u, name);
        require_nregs(kc, sb, 1u, name);
        ur_s = alloc_mma_sel_ur(kc, args, argc);
    }
    sk_vlp d = DST00(kc, "f32x4", hint);
    sk_opp op = emit_op(kc, is_hmma ? OP_HMMA : (skl2_streq(name, "omma_mxf4") ? OP_OMMA_SF : OP_QMMA_SF));
    op->a = VR0(d);
    op->b = VR0(a);
    op->c = VR0(b);
    op->d = c ? VR0(c) : ISA_RZ;
    op->flags = (skl2_streq(name, "hmma1688_tf32") || skl2_streq(name, "qmma_mxf8_e2m1")) ? 1 : 0;
    if (!is_hmma)
        {
            uint32_t rsa_ = VR0(sa), rsb_ = VR0(sb);
            op->e = rsa_;
            op->f = rsb_;
            op->imm = ur_s;
            OP_ADD_RD(op, rsa_);
            OP_ADD_RD(op, rsb_);
            OP_ADD_URD(op, ur_s);
            mark_war_r(kc, rsa_, 20u);
            mark_war_r(kc, rsb_, 20u);
        }
    sk_vlp abc[3] = { a, b, c };
    return finish_mma_op(kc, op, abc, d, is_hmma);
}

static sk_vlp eval_cluster_lds_call(sk_kcp kc, sk_cexpp args, sk_vlp hint)
{
    if (!kc->kdef->has_cluster)
        KC_FAIL(kc, "E_ATTR",
            "cluster_lds32() requires @cluster(...) on kernel '%s'", kc->kdef->name);
    SmemEntry *se = smem_lookup(kc, args[0]);
    if (se->elem_bytes != 4u)
        KC_FAIL(kc, "E_TYPE",
            "cluster_lds32 expects 32-bit shared array element, got %s", se->vtype);
    uint32_t rk = EVA1(kc, args)->regs[0], idx = eval_expr(kc, args[2], NULL)->regs[0],
        r_off = TMP_U32(kc);
    Val *addr = AVAL0(kc, "u64", 1), *d = DST10(kc, se->vtype, hint);
    emit_mul_u32_const(kc, r_off, idx, se->elem_bytes);
    if (se->offset)
        ERI_RZ(kc, OP_IADD3_I, r_off, r_off, se->offset);
    emit_ri(kc, OP_SHF_L_I, VR0(addr), rk, 24u, ISA_RZ);
    emit_r3(kc, OP_IADD3_R, VR0(addr), VR0(addr), r_off, ISA_RZ, 0, PIPE_GEN);
    sk_opp o4 = emit_ab(kc, OP_S2UR, 7u, ISA_SR_SWINHI);
    OP_ADD_UWR(o4, 7u);
    o4->var_lat = 1u;
    sk_opp o5 = emit_ab(kc, OP_MOV_U, VR1(addr), 7u);
    OP_ADD_URD(o5, 7u);
    OP_ADD_WR(o5, VR1(addr));
    set_recent_ptr(kc, addr);
    sk_opp o6 = emit_abc(kc, OP_LD_GEN32, VR0(d), VR0(addr), kc->ur_desc);
    op_add_gptr(o6, addr, kc->ur_desc);
    OP_WV(o6, d);
    o6->var_lat = 1u;
    return d;
}

static int32_t expr_param_align_wide(sk_kcp kc, sk_cexp be)
{
    Skl2MetaVal omv;
    sk_cexp ae = be;
    if (be->kind == EXPR_TERNARY) {
        if (try_val_int(kc, be->b, &omv) && (omv.ival & 7) == 0)
            ae = be->c;
        else if (try_val_int(kc, be->c, &omv) && (omv.ival & 7) == 0)
            ae = be->b;
        else
            ae = NULL;
    }
    if (!ae || ae->kind != EXPR_BIN)
        return 0;
    if (E_OPEQ(ae, "<<"))
        return try_val_int(kc, ae->b, &omv) && omv.ival >= 3;
    if (!E_OPEQ(ae, "*"))
        return 0;
    if (try_val_int(kc, ae->a, &omv) && (omv.ival & 7) == 0)
        return 1;
    return try_val_int(kc, ae->b, &omv) && (omv.ival & 7) == 0;
}

static uint32_t eval_param_dyn_addr(sk_kcp kc, sk_cstr name, const ParamSlot *ps, sk_cexp oe,
    uint32_t io[2])
{
    uint32_t wb = io[1];
    int64_t c_off = 0;
    sk_cexp be = split_smem_idx(kc, oe, 1u, &c_off);
    int32_t ok_c = be != NULL && c_off >= 0 && ((uint64_t)c_off % 4u) == 0u;
    if (ok_c && (uint64_t)c_off + wb <= ps->pbytes && io[0] + (uint32_t)c_off + wb <= 0x10000u)
        io[0] += (uint32_t)c_off;
    else
        be = oe;
    io[1] = (uint32_t)expr_param_align_wide(kc, be);
    sk_vlp ov = EV0(kc, be);
    if (ov->nregs != 1u || SK_VTF32(ov))
        KC_FAIL(kc, "E_TYPE", "%s dynamic offset must be 32-bit integer", name);
    return VR0(ov);
}

static sk_vlp eval_param_blob_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    if (args[0]->kind != EXPR_IDENT || !SK_MH(kc->param_offsets, args[0]->sval))
        KC_FAIL(kc, "E_UNDEF", "undefined blob parameter");
    sk_pslp ps = SK_MG(kc->param_offsets, args[0]->sval);
    uint32_t width = skl2_streq(name, "param_u64") ? 64u : 32u, wb = width / 8u, coff = ps->c_off, raddr = ISA_RZ;
    int32_t align8 = 1;
    Skl2MetaVal omv;
    if (try_val_num(kc, args[1], &omv) || args[1]->kind == EXPR_STR) {
        int64_t boff = const_int(kc, args[1], "param offset");
        if (boff < 0 || (uint64_t)boff + wb > ps->pbytes || ((uint64_t)boff % wb) != 0u)
            KC_FAIL(kc, "E_PARAM_BOUNDS",
                "%s offset %" PRId64 " out of bounds or misaligned for %s (%uB)",
                name, boff, args[0]->sval, ps->pbytes);
        coff += (uint32_t)boff;
    } else {
        uint32_t io[2] = { coff, wb };
        raddr = eval_param_dyn_addr(kc, name, ps, args[1], io);
        coff = io[0];
        align8 = (int32_t)io[1];
    }
    sk_vlp d = DST00(kc, name + 6, hint);
    int32_t can_u = kc->kdef->regs >= 16u && raddr == ISA_RZ && align8 && coff < 0x8000u,
        ok_al = (coff & (wb - 1u)) == 0u,
        ur = (can_u && ok_al) ? kc_get_uni(kc, 1u, coff, SK_U8(width >> 5u)) : -1;
    if (ur >= 0) {
        for (uint8_t k = 0u; k < d->nregs; ++k)
            emit_mov_u(kc, d->regs[k], (uint32_t)ur + k);
    }
    else
        emit_ldc(kc, d, coff, width, raddr, align8);
    return d;
}

static sk_vlp eval_dyn_smem_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    static const struct {
        sk_ch *n, *vt;
        uint32_t eb;
        int32_t is128;
    } kDynLds[] = {
        {"dyn_lds32", "u32", 4u, 0}, {"dyn_lds32_f32", "f32", 4u, 0}, {"dyn_lds32_bf32", "u32", 1u, 0},
        {"dyn_lds128", "u32x4", 4u, 1}, {"dyn_lds128_f32", "f32x4", 4u, 1}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kDynLds); ++i) {
        if (!skl2_streq(name, kDynLds[i].n))
            continue;
        kc->uses_dyn_smem = 1u;
        sk_vlp d = dst_for(kc, (kDynLds[i].vt), hint, (!kDynLds[i].is128), 0);
        return emit_smem_load(kc, (kc->smem_bytes + 15u) & ~15u, kDynLds[i].eb, 0u, args[0], d, kDynLds[i].is128, 0);
    }
    if (skl2_streq(name, "smem_base") || skl2_streq(name, "dyn_smem_base")) {
        int32_t is_dyn = skl2_streq(name, "dyn_smem_base");
        if (is_dyn)
            kc->uses_dyn_smem = 1u;
        sk_vlp d = DST01(kc, "u32", hint);
        uint32_t bo = !is_dyn ? smem_lookup(kc, args[0])->offset : ((kc->smem_bytes + 15u) & ~15u);
        emit_mov_i(kc, VR0(d), bo);
        return d;
    }
    return NULL;
}

static sk_vlp eval_vec_half_slice(sk_kcp kc, sk_cstr name, sk_exp arg)
{
    sk_vlp v = EV0(kc, arg);
    if (v->nregs < 4u)
        KC_FAIL(kc, "E_TYPE",
            "%s expects >=4-reg value, got %s (%u regs)", name, v->vtype, (uint32_t)v->nregs);
    sk_vlp r = KC_NEW(kc, Val);
    int32_t off = name[0] == 'l' ? 0 : 2;
    r->vtype = "u32x2";
    r->nregs = 2u;
    VR0(r) = v->regs[off];
    VR1(r) = v->regs[off + 1];
    return r;
}

static sk_vlp eval_smem_misc_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    sk_vlp dv = eval_dyn_smem_call(kc, name, args, hint);
    if (dv)
        return dv;
    if (skl2_streq(name, "lo_u32x2") || skl2_streq(name, "hi_u32x2"))
        return eval_vec_half_slice(kc, name, args[0]);
    if (skl2_streq(name, "lds128") || skl2_streq(name, "lds64") || skl2_streq(name, "lds32")) {
        SmemEntry *se = smem_lookup(kc, args[0]);
        int32_t is128 = skl2_streq(name, "lds128"), is64 = skl2_streq(name, "lds64");
        sk_cstr vt = se->vtype;
        if (is128)
            vt = SK_VTF32(se) ? "f32x4" : "u32x4";
        else if (is64)
            vt = SK_VTU64(se) ? "u64" : "u32x2";
        return emit_smem_load(kc, se->offset, se->elem_bytes, se->sym_id, args[1], dst_for(kc, vt, hint, (!is128
            && !is64), 0), is128, is64);
    }
    return NULL;
}

static sk_vlp eval_silu_cast_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    if (skl2_streq(name, "silu")) {
        uint32_t xr = EVA0(kc, args)->regs[0],
            t0 = TMP_F32(kc), t1 = TMP_F32(kc), t2 = TMP_F32(kc), t3 = TMP_F32(kc);
        sk_vlp d = DST00(kc, "f32", hint);
        emit_fp_i(kc, OP_FMUL_I, t0, xr, -1.4426950408889634, ISA_RZ, 0, PIPE_FP32);
        emit_mufu(kc, t1, t0, ISA_MUFU_EX2);
        emit_fp_i(kc, OP_FADD_I, t2, t1, 1.0, ISA_RZ, 0, PIPE_FP32);
        emit_mufu(kc, t3, t2, ISA_MUFU_RCP);
        emit_r2(kc, OP_FMUL_R, VR0(d), xr, t3, 0, PIPE_FP32);
        return d;
    }
    if (skl2_streq(name, "u32_as_f32") || skl2_streq(name, "f32_as_u32")) {
        Val ih;
        if (hint && hint->nregs == 1u) {
            ih = *hint;
            ih.vtype = skl2_streq(name, "u32_as_f32") ? "u32" : "f32";
            hint = &ih;
        }
        Val *v = eval_expr(kc, args[0], hint), *r = KC_NEW(kc, Val);
        *r = *v;
        r->vtype = skl2_streq(name, "u32_as_f32") ? "f32" : "u32";
        return r;
    }
    return NULL;
}

static sk_vlp eval_fp_fast_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    if (skl2_streq(name, "fma")) {
        sk_vlp d = DST00(kc, "f32", hint);
        emit_fma_into(kc, args, d, 0);
        return d;
    }
    if (skl2_streq(name, "fmul_rz")) {
        Skl2MetaVal fc;
        if (!try_eval_num(kc, args[1], &fc))
            KC_FAIL(kc, "E_CONST", "fmul_rz scale must be a compile-time constant");
        sk_vlp d = DST00(kc, "f32", hint);
        uint32_t ar = EVA0(kc, args)->regs[0];
        emit_fp_i(kc, OP_FMUL_I, VR0(d), ar, (fc.kind == META_FLOAT ? fc.fval : (double)fc.ival), ISA_RZ, 1,
            PIPE_FP32);
        return d;
    }
    if (skl2_streq(name, "expf_fast")) {
        uint32_t ar = EVA0(kc, args)->regs[0], sc = TMP_F32(kc);
        sk_vlp d = DST00(kc, "f32", hint);
        emit_fp_i(kc, OP_FMUL_I, sc, ar, 1.4426950408889634, ISA_RZ, 0, PIPE_FP32);
        emit_mufu(kc, VR0(d), sc, ISA_MUFU_EX2);
        return d;
    }
    return eval_silu_cast_call(kc, name, args, hint);
}

static sk_vlp eval_call_mem_group(sk_kcp kc, sk_cstr name, sk_cexpp args, size_t argc, sk_vlp hint)
{
    static sk_cstr const kStgRel[] = { "stg64_rel_sys", "stg64_rel_gpu", "stg32_rel_sys" };
    static sk_cstr const kLgRaw[] = { "ldgsts128_z", "ldgsts128_addr", "ldgsts32" };
    static sk_cstr const kMma[] = {
        "hmma16816_bf16", "hmma1688_tf32", "qmma_mxf8_e4m3", "qmma_mxf8_e2m1", "omma_mxf4"
    };
    static sk_cstr const kParam[] = { "param_u32", "param_f32", "param_u64" };
    if (str_in(name, kStgRel, ARRAY_LEN(kStgRel)))
        return eval_stg_rel_call(kc, name, args);
    if (skl2_streq(name, "ldgsts128"))
        return eval_ldgsts_sym_call(kc, name, args);
    if (str_in(name, kLgRaw, ARRAY_LEN(kLgRaw)))
        return eval_ldgsts_raw_call(kc, name, args);
    if (str_in(name, kMma, ARRAY_LEN(kMma)))
        return eval_mma_call(kc, name, args, argc, hint);
    if (skl2_streq(name, "cluster_lds32"))
        return eval_cluster_lds_call(kc, args, hint);
    if (skl2_streq(name, "ptr_add"))
        {
            Skl2MetaVal sc;
            return eval_ptr_add_idx(kc, as_u64(kc, EVA0(kc, args)), args[1], args[2], try_val_int(kc,
                args[2], &sc), &sc,
                hint);
        }
    const LoadSpec *ls = find_load_spec(name);
    if (ls) {
        sk_vlp d = (hint && hint->nregs == type_regs(ls->vtype)) ? hint : AVAL0(kc, ls->vtype, 1);
        emit_load_call(kc, name, args, d, -1, 0u);
        return d;
    }
    if (is_store_intrinsic(name)) {
        emit_store(kc, name, args, argc, kc->pred_store ? SK_U32(kc->pred_store - 1u) : ISA_PT);
        return make_rz_val(kc);
    }
    if (str_in(name, kParam, ARRAY_LEN(kParam)))
        return eval_param_blob_call(kc, name, args, hint);
    return eval_lds_addr_call(kc, name, args, hint);
}

static sk_vlp eval_call_alu_group(sk_kcp kc, sk_cstr name, sk_cexpp args, size_t argc, sk_vlp hint)
{
    static sk_cstr const kPack[] = { "pack_u32x2", "pack_u32x4", "pack_f32x4", "pack_u32x8" };
    sk_vlp rv = eval_unary_tbl_call(kc, name, args, hint);
    if (rv)
        return rv;
    rv = eval_binary_tbl_call(kc, name, args, hint);
    if (rv)
        return rv;
    rv = eval_bit_wide_call(kc, name, args, hint);
    if (rv)
        return rv;
    rv = eval_smem_misc_call(kc, name, args, hint);
    if (rv)
        return rv;
    rv = eval_fp_fast_call(kc, name, args, hint);
    if (rv)
        return rv;
    rv = eval_fp_cvt(kc, name, args, hint);
    if (rv)
        return rv;
    if (str_in(name, kPack, ARRAY_LEN(kPack)))
        return emit_pack_args(kc, name + 5, args, (uint8_t)argc, hint, name);
    return eval_shfl_reduce(kc, name, args, hint);
}

static sk_vlp eval_call_inner(sk_kcp kc, sk_cstr name, sk_cexpp args, size_t argc, sk_vlp hint)
{
    int32_t is_void = kc->void_call != 0u;
    kc->void_call = 0u;
    check_arity(kc, name, argc);
    if (is_sr_call(name))
        return get_sr(kc, name, hint);
    sk_vlp rv = eval_bar_intrinsic(kc, name, args);
    if (rv)
        return rv;
    rv = eval_train_tma_intrinsic(kc, name, args, hint, is_void);
    if (rv)
        return rv;
    if (skl2_streq(name, "globaltimer_u64"))
        return eval_gtimer_call(kc, hint);
    if (skl2_streq(name, "atomg_cas_u64"))
        {
            int32_t off = 0;
            sk_vlp ptr = eval_addr_offset(kc, args[0], 1, &off), cmpv = as_u64(kc, EVA1(kc, args)),
                val = as_u64(kc, eval_expr(kc, args[2], NULL));
            require_nregs(kc, ptr, 2u, name);
            sk_vlp d = DST00(kc, "u64", hint);
            mark_war_val(kc, ptr, 8u);
            mark_war_val(kc, cmpv, 8u);
            mark_war_val(kc, val, 8u);
            sk_opp op = emit_abc(kc, OP_ATOMG_CAS_U64, VR0(d), VR0(ptr), VR0(cmpv));
            op->d = VR0(val);
            op->offset = off;
            op_add_rmem(op, ptr);
            op_add_rmem(op, cmpv);
            op_add_rmem(op, val);
            OP_WV(op, d);
            op->var_lat = 1u;
            op->is_store = 1u;
            return d;
        }
    if (skl2_streq(name, "ballot"))
        return eval_ballot_call(kc, args, hint);
    rv = eval_int_atom_call(kc, name, args, hint);
    if (rv)
        return rv;
    rv = eval_call_mem_group(kc, name, args, argc, hint);
    if (rv)
        return rv;
    rv = eval_call_alu_group(kc, name, args, argc, hint);
    if (rv)
        return rv;
    KC_FAIL(kc, "E_INTRINSIC", "unknown intrinsic '%s'", name);
    return NULL;
}

