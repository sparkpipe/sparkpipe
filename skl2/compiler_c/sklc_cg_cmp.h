#pragma once

static sk_vlp cvt_unpack_fp_vec(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    if (skl2_streq(name, "cvt_e2m1x2_f32x2")) {
        uint32_t br = eval_u32_int(kc, args[0], name), h = TMP_U32(kc);
        sk_vlp d = DST00(kc, "f32x2", hint);
        emit_r1(kc, OP_F2FP_E2M1_UNPACK, h, br, 0, 0, PIPE_GEN);
        emit_r1(kc, OP_HADD2_F32_HALF, VR0(d), h, 0, 0, PIPE_FP32);
        emit_r1(kc, OP_HADD2_F32_HALF, VR1(d), h, 1, 0, PIPE_FP32);
        return d;
    }
    if (skl2_streq(name, "cvt_e2m1x4_f32x4")) {
        uint32_t wr = eval_u32_int(kc, args[0], name),
            sh = (uint32_t)const_int_range(kc, args[1], 0, 16, "cvt_e2m1x4_f32x4 shift");
        sk_vlp d = DST00(kc, "f32x4", hint);
        uint32_t h0 = TMP_U32(kc), h1 = TMP_U32(kc), b0 = sh ? TMP_U32(kc) : wr,
            b1 = TMP_U32(kc);
        if (sh)
            emit_shf_r_i(kc, b0, sh, wr, 0);
        emit_shf_r_i(kc, b1, sh + 8u, wr, 0);
        emit_r1(kc, OP_F2FP_E2M1_UNPACK, h0, b0, 0, 0, PIPE_GEN);
        emit_r1(kc, OP_F2FP_E2M1_UNPACK, h1, b1, 0, 0, PIPE_GEN);
        emit_hadd2_quad(kc, d, h0, h1);
        return d;
    }
    if (skl2_streq(name, "cvt_e4m3x4_f32x4")) {
        uint32_t wr = eval_u32_int(kc, args[0], name), h0 = TMP_U32(kc), h1 = TMP_U32(kc);
        sk_vlp d = DST00(kc, "f32x4", hint);
        emit_r1(kc, OP_F2FP_E4M3_UNPACK, h0, wr, 0, 0, PIPE_GEN);
        emit_r1(kc, OP_F2FP_E4M3_UNPACK, h1, wr, 1, 0, PIPE_GEN);
        emit_hadd2_quad(kc, d, h0, h1);
        return d;
    }
    return NULL;
}

static sk_vlp cvt_fp_bfloat_vec(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    uint32_t wr = eval_u32_int(kc, args[0], name);
    int32_t is4 = name[9] == '4';
    uint32_t s0 = is4 ? 0x1404u : (uint32_t)const_int_range(kc, args[1], 0, 0xFFFF, "cvt_e4m3x2_bf16x2 sel");
    sk_vlp d = dst_for(kc, (is4 ? "u32x2" : "u32"), hint, (is4 ? 0 : 1), 0);
    for (int32_t i = 0; i < (is4 ? 2 : 1); ++i) {
        uint32_t p = TMP_U32(kc), sh = TMP_U32(kc), b = TMP_U32(kc), t = TMP_U32(kc);
        ERI_RZ(kc, OP_PRMT_I, p, wr, !i ? s0 : 0x3424u);
        emit_shf_r_i(kc, sh, 4u, p, 0);
        emit_lop3_i(kc, b, sh, 0x07F007F0u, 0xC0u, PIPE_GEN);
        ERI_RZ(kc, OP_IADD3_I, t, b, 0x00100010u);
        emit_lop3_i(kc, t, t, 0x08000800u, 0xC0u, PIPE_GEN);
        emit_lop3_ic(kc, b, b, 0x80008000u, p, 0xF8u);
        emit_ri(kc, OP_IMAD_I, b, t, 15u, b);
        emit_r1(kc, OP_HMUL2_BF16_I, d->regs[i], b, 0, 0, PIPE_FP32)->imm = 0x7B807B80u;
    }
    return d;
}

static sk_vlp cvt_signed_quarter_fp(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    uint32_t br = eval_u32_int(kc, args[0], name);
    uint32_t sign = TMP_U32(kc), absb = TMP_U32(kc), exp = TMP_U32(kc),
        mant = TMP_U32(kc), sub_s = TMP_F32(kc),
        p0 = 1u + (kc->ifconv_pred++ % 6u), p1 = 1u + (kc->ifconv_pred++ % 6u);
    sk_vlp d = DST00(kc, "f32", hint);
    emit_lop3_i(kc, sign, br, 0x80u, 0xC0u, PIPE_GEN);
    ERI_RZ(kc, OP_SHF_L_I, sign, sign, 24u);
    emit_lop3_i(kc, absb, br, 0x7Fu, 0xC0u, PIPE_GEN);
    emit_shf_r_i(kc, exp, 3u, absb, 0);
    emit_lop3_i(kc, mant, absb, 0x07u, 0xC0u, PIPE_GEN);
    emit_r1(kc, OP_I2FP_U32, sub_s, mant, 0, 0, PIPE_GEN);
    emit_fp_i(kc, OP_FMUL_I, sub_s, sub_s, 1.0 / 512.0, ISA_RZ, 0, PIPE_FP32);
    emit_isetp_i(kc, p0, exp, 0u, ISA_CMP_NE, 1, 5u);
    ERI_RZ(kc, OP_IADD3_I, exp, exp, 120u);
    ERI_RZ(kc, OP_SHF_L_I, exp, exp, 23u);
    ERI_RZ(kc, OP_SHF_L_I, mant, mant, 20u);
    emit_lop3_r(kc, exp, exp, mant, ISA_RZ, 0xFCu);
    emit_sel_r(kc, exp, exp, sub_s, p0);
    emit_isetp_i(kc, p1, absb, 0x7Fu, ISA_CMP_EQ, 1, 5u);
    emit_sel_i(kc, exp, exp, 0x7FC00000u, p1, 1);
    emit_lop3_r(kc, VR0(d), exp, sign, ISA_RZ, 0xFCu);
    return d;
}

static sk_vlp cvt_unsigned_quarter_fp(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    uint32_t br = eval_u32_int(kc, args[0], name);
    uint32_t exp = TMP_U32(kc), mant = TMP_U32(kc), e_adj = TMP_U32(kc), e_sh = TMP_U32(kc),
        m_sh = TMP_U32(kc), norm = TMP_U32(kc), sub_f = TMP_F32(kc), sub_s = TMP_F32(kc),
        p0 = 1u + (kc->ifconv_pred++ % 6u);
    sk_vlp d = DST00(kc, "f32", hint);
    emit_shf_r_i(kc, exp, 3u, br, 0);
    emit_lop3_i(kc, exp, exp, 0x0Fu, 0xC0u, PIPE_GEN);
    emit_lop3_i(kc, mant, br, 0x07u, 0xC0u, PIPE_GEN);
    ERI_RZ(kc, OP_IADD3_I, e_adj, exp, 120u);
    ERI_RZ(kc, OP_SHF_L_I, e_sh, e_adj, 23u);
    ERI_RZ(kc, OP_SHF_L_I, m_sh, mant, 20u);
    emit_lop3_r(kc, norm, e_sh, m_sh, ISA_RZ, 0xFCu);
    emit_r1(kc, OP_I2FP_U32, sub_f, mant, 0, 0, PIPE_GEN);
    emit_fp_i(kc, OP_FMUL_I, sub_s, sub_f, 1.0 / 512.0, ISA_RZ, 0, PIPE_FP32);
    emit_isetp_i(kc, p0, exp, 0u, ISA_CMP_NE, 1, 5u);
    emit_sel_r(kc, VR0(d), norm, sub_s, p0);
    return d;
}

static sk_vlp cvt_exp_scale_fp(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    if (skl2_streq(name, "ue8m0_to_f32")) {
        uint32_t br = eval_u32_int(kc, args[0], name);
        uint32_t eb = TMP_U32(kc), sh = TMP_U32(kc), t1 = TMP_U32(kc),
            p0 = 1u + (kc->ifconv_pred++ % 6u), p1 = 1u + (kc->ifconv_pred++ % 6u);
        sk_vlp d = DST00(kc, "f32", hint);
        emit_lop3_i(kc, eb, br, 0xFFu, 0xC0u, PIPE_GEN);
        ERI_RZ(kc, OP_SHF_L_I, sh, eb, 23u);
        emit_isetp_i(kc, p0, eb, 0u, ISA_CMP_EQ, 1, 5u);
        emit_sel_i(kc, t1, sh, 0x00400000u, p0, 1);
        emit_isetp_i(kc, p1, eb, 255u, ISA_CMP_EQ, 1, 5u);
        emit_sel_i(kc, VR0(d), t1, 0u, p1, 1);
        return d;
    }
    if (skl2_streq(name, "pow2_ceil_e8m0_bits")) {
        uint32_t am = eval_f32_arg(kc, args[0], name);
        uint32_t sc = TMP_F32(kc), b_add = TMP_U32(kc), exp = TMP_U32(kc), cl = TMP_U32(kc),
            p0 = 1u + (kc->ifconv_pred++ % 6u), p1 = 1u + (kc->ifconv_pred++ % 6u);
        sk_vlp d = DST10(kc, "u32", hint);
        emit_fp_i(kc, OP_FMUL_I, sc, am, 1.0 / 448.0, ISA_RZ, 0, PIPE_FP32);
        ERI_RZ(kc, OP_IADD3_I, b_add, sc, 0x007FFFFFu);
        emit_shf_r_i(kc, exp, 23u, b_add, 0);
        emit_isetp_i(kc, p0, exp, 254u, ISA_CMP_GT, 1, 5u);
        emit_sel_i(kc, cl, exp, 254u, p0, 1);
        emit_fsetp_i(kc, p1, am, 0.0, ISA_CMP_GT, 5u);
        emit_sel_i(kc, VR0(d), cl, 0u, p1, 0);
        return d;
    }
    return NULL;
}

static sk_vlp eval_fp_cvt(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    sk_vlp unp = cvt_unpack_fp_vec(kc, name, args, hint);
    if (unp)
        return unp;
    if (skl2_streq(name, "cvt_e4m3x2_bf16x2") || skl2_streq(name, "cvt_e4m3x4_bf16x4"))
        return cvt_fp_bfloat_vec(kc, name, args, hint);
    if (skl2_streq(name, "hmul2_bf16")) {
        uint32_t a = eval_u32_int(kc, args[0], name);
        Skl2MetaVal mv;
        sk_vlp d = DST10(kc, "u32", hint);
        if (try_val_int(kc, args[1], &mv) && !mv.is_u64)
            emit_r1(kc, OP_HMUL2_BF16_I, VR0(d), a, 0, 0, PIPE_FP32)->imm = (uint32_t)mv.ival;
        else
            emit_r2(kc, OP_HMUL2_BF16_R, VR0(d), a, eval_u32_int(kc, args[1], name), 0, PIPE_FP32);
        return d;
    }
    if (skl2_streq(name, "e4m3_to_f32"))
        return cvt_signed_quarter_fp(kc, name, args, hint);
    if (skl2_streq(name, "ue4m3_to_f32"))
        return cvt_unsigned_quarter_fp(kc, name, args, hint);
    return cvt_exp_scale_fp(kc, name, args, hint);
}

static void maybe_emit_opt_warpsync(sk_kcp kc)
{
    if (!kc->div_depth && !(kc->warp_ret_div && kc->has_preexit))
        EBAR0(kc, OP_WARPSYNC_ALL, 0u, 0u)->flags = 1;
}

static sk_vlp eval_shfl_idx_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    int32_t is64 = skl2_streq(name, "shfl_idx_u64");
    sk_vlp v = EVA0(kc, args);
    Skl2MetaVal lc;
    if (is64)
        v = as_u64(kc, v);
    int32_t is_zero = try_eval_int(kc, args[1], &lc) && !lc.ival;
    uint32_t lane = is_zero ? ISA_RZ : EVA1(kc, args)->regs[0];
    sk_vlp d = DST00(kc, is64 ? "u64" : v->vtype, hint);
    if (is64 && ((!is_zero && VR0(d) == lane) || VR0(d) == VR1(v)))
        d = AVAL0(kc, "u64", 1);
    maybe_emit_opt_warpsync(kc);
    for (int32_t i = 0; i < (is64 ? 2 : 1); ++i)
        emit_shfl(kc, OP_SHFL_IDX, d->regs[i], v->regs[i], lane, !is_zero);
    return d;
}

static void emit_warp_u32_step(sk_kcp kc, uint32_t mode, uint32_t rd, uint32_t tmp)
{
    if (mode == 0u) {
        emit_r3(kc, OP_IADD3_R, rd, rd, tmp, ISA_RZ, 0, PIPE_GEN);
        return;
    }
    if (mode >= 3u) {
        emit_lop3_r(kc, rd, rd, tmp, ISA_RZ, mode == 3u ? 0xFCu : 0xC0u);
        return;
    }
    uint32_t pr = 1u + (kc->ifconv_pred++ % 6u);
    emit_setp_r(kc, OP_ISETP_R, pr, tmp, rd, mode == 1u ? ISA_CMP_GT : ISA_CMP_LT, 1);
    emit_sel_r(kc, rd, tmp, rd, pr);
}

static sk_vlp eval_warp_u32(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    static sk_cstr const kNames[5] = {
        "warp_sum_u32", "warp_max_u32", "warp_min_u32", "warp_or_u32", "warp_and_u32"
    };
    static sk_cu32 kWM[5] = { 16u, 8u, 4u, 2u, 1u };
    for (uint32_t m = 0u; m < 5u; ++m) {
        if (!skl2_streq(name, kNames[m]))
            continue;
        uint32_t vr = eval_u32_int(kc, args[0], name), tmp = TMP_U32(kc);
        sk_vlp d = DST01(kc, "u32", hint);
        if (VR0(d) != vr)
            emit_mov_r(kc, VR0(d), vr);
        for (size_t i = 0u; i < 5u; ++i) {
            emit_shfl(kc, OP_SHFL_BFLY, tmp, VR0(d), kWM[i], 0);
            emit_warp_u32_step(kc, m, VR0(d), tmp);
        }
        return d;
    }
    return NULL;
}

static sk_vlp eval_warp_reduce_call(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    sk_vlp wu = eval_warp_u32(kc, name, args, hint);
    if (wu)
        return wu;
    static const struct {
        sk_cstr n;
        size_t start;
        int32_t is_max;
    } kRed[] = {
        {"warp_sum", 0u, 0}, {"warp_max", 0u, 1}, {"oct_sum", 2u, 0},
        {"oct_max", 2u, 1}, {"quad_max", 3u, 1}, {"quad_sum", 3u, 0}
    };
    static sk_cu32 kWM[5] = { 16u, 8u, 4u, 2u, 1u };
    for (size_t k = 0u; k < 6u; ++k) {
        if (!skl2_streq(name, kRed[k].n))
            continue;
        sk_vlp d = DST00(kc, "f32", hint), v = eval_expr(kc, args[0], d);
        uint32_t tmp = TMP_F32(kc);
        if (VR0(d) != VR0(v))
            emit_mov_r(kc, VR0(d), VR0(v));
        OpKind rk = kRed[k].is_max ? OP_FMNMX_R : OP_FADD_R;
        PipeKind rp = kRed[k].is_max ? PIPE_GEN : PIPE_FP32;
        for (size_t i = kRed[k].start; i < 5u; ++i) {
            emit_shfl(kc, OP_SHFL_BFLY, tmp, VR0(d), kWM[i], 0);
            emit_r2(kc, rk, VR0(d), VR0(d), tmp, kRed[k].is_max, rp);
        }
        return d;
    }
    return NULL;
}

static sk_vlp eval_shfl_reduce(sk_kcp kc, sk_cstr name, sk_cexpp args, sk_vlp hint)
{
    if (skl2_streq(name, "shfl_idx") || skl2_streq(name, "shfl_idx_u64"))
        return eval_shfl_idx_call(kc, name, args, hint);
    if (skl2_streq(name, "shfl_xor_u64")) {
        sk_vlp v = as_u64(kc, EVA0(kc, args)), d = DST00(kc, "u64", hint);
        uint32_t mask = (uint32_t)const_int_range(kc, args[1], 0, 31, "shfl_xor_u64 mask");
        if (VR0(d) == VR1(v))
            d = AVAL0(kc, "u64", 1);
        maybe_emit_opt_warpsync(kc);
        for (int32_t i = 0; i < 2; ++i)
            emit_shfl(kc, OP_SHFL_BFLY, d->regs[i], v->regs[i], mask, 0);
        return d;
    }
    static const struct {
        sk_cstr n;
        OpKind k;
    } kShfl[] = { {"shfl_xor", OP_SHFL_BFLY}, {"shfl_down", OP_SHFL_DOWN}, {"shfl_up", OP_SHFL_UP} };
    for (size_t i = 0u; i < 3u; ++i) {
        if (skl2_streq(name, kShfl[i].n)) {
            sk_vlp v = EVA0(kc, args), d = DST00(kc, v->vtype, hint);
            emit_shfl(kc, kShfl[i].k, VR0(d), VR0(v),
                (uint32_t)const_int_range(kc, args[1], 0, 31, "shfl lane arg"), 0);
            return d;
        }
    }
    return eval_warp_reduce_call(kc, name, args, hint);
}

typedef struct {
    OpKind k;
    uint32_t a;
    uint8_t st, yld;
} BarStepSpec;

typedef struct {
    sk_cstr n;
    uint8_t off, len, set_bar;
} BarSeqSpec;

static const BarStepSpec kBarSteps[] = {
    {OP_ACQBULK, 0u, 0u, 0u}, {OP_MEMBAR, ISA_MEMBAR_SC_SYS, 6u, 0u}, {OP_MEMBAR, ISA_MEMBAR_ALL_SYS, 6u, 0u},
    {OP_MEMBAR, ISA_MEMBAR_SC_GPU, 6u, 0u}, {OP_CCTL_IVALL, 0u, 6u, 0u}, {OP_WARPSYNC_ALL, 0u, 0u, 0u},
    {OP_MEMBAR, ISA_MEMBAR_ALL_GPU, 6u, 0u}, {OP_ERRBAR, 0u, 6u, 0u}, {OP_CGAERRBAR, 0u, 6u, 0u},
    {OP_UCGABAR_ARV, 0u, 6u, 0u}, {OP_UCGABAR_WAIT, 0u, 6u, 0u}, {OP_CCTL_IVALL, 0u, 6u, 0u},
    {OP_WARPSYNC_ALL, 0u, 0u, 0u}, {OP_BAR_SYNC, 0u, 0u, 0u}, {OP_NOP, 0u, 1u, 1u}
};

static const BarSeqSpec kBarSeqs[] = {
    {"pdl_wait", 0u, 1u, 0u}, {"acqbulk", 0u, 1u, 0u}, {"membar_sys", 1u, 1u, 0u},
    {"membar_all_sys", 2u, 1u, 0u}, {"membar_gpu", 3u, 2u, 0u}, {"cctl_ivall", 4u, 1u, 0u},
    {"warpsync", 5u, 1u, 0u}, {"cluster_sync", 5u, 7u, 0u}, {"membar_all_gpu", 6u, 1u, 0u},
    {"errbar", 7u, 2u, 0u}, {"barrier", 12u, 3u, 1u}
};

static void validate_bar_seq_context(sk_kcp kc, sk_cstr name)
{
    sk_clkp kdef_ = kc->kdef;
    if (skl2_streq(name, "cluster_sync") && !kdef_->has_cluster)
        KC_FAIL(kc, "E_ATTR",
            "cluster_sync() requires @cluster(...) on kernel '%s'", kdef_->name);
    int32_t cta_bar = skl2_streq(name, "barrier") || skl2_streq(name, "cluster_sync");
    if (cta_bar && (kc->div_depth > 0u || kc->wdiv_depth > 0u || kc->cta_ret_div))
        KC_FAIL(kc, "E_SYNC_DEPTH",
            "%s() inside non-CTA-uniform control flow in kernel '%s'", name, kdef_->name);
    if (skl2_streq(name, "warpsync") && (kc->div_depth > 0u || kc->warp_ret_div))
        KC_FAIL(kc, "E_SYNC_DEPTH",
            "warpsync() inside lane-divergent control flow in kernel '%s'", kdef_->name);
}

static sk_vlp emit_named_bar_seq(sk_kcp kc, sk_cstr name)
{
    for (size_t i = 0u; i < ARRAY_LEN(kBarSeqs); ++i) {
        if (!skl2_streq(name, kBarSeqs[i].n))
            continue;
        validate_bar_seq_context(kc, name);
        if (kBarSeqs[i].set_bar && kc->barriers < 1u)
            kc->barriers = 1u;
        for (uint8_t j = 0u; j < kBarSeqs[i].len; ++j) {
            const BarStepSpec *sp = &kBarSteps[kBarSeqs[i].off + j];
            sk_opp bop = emit_bar_op(kc, sp->k, sp->a, sp->st, sp->yld);
            if (bop->kind == OP_BAR_SYNC && kc->in_for_init_bar)
                bop->flags = 2;
        }
        return make_rz_val(kc);
    }
    return NULL;
}

static sk_vlp eval_bar_intrinsic(sk_kcp kc, sk_cstr name, sk_cexpp args)
{
    if (skl2_streq(name, "pdl_release") || skl2_streq(name, "preexit")) {
        kc->has_preexit = 1;
        return make_rz_val(kc);
    }
    if (skl2_streq(name, "prefetch_l2"))
        return make_rz_val(kc);
    if (skl2_streq(name, "ldgdepbar")) {
        EBAR0(kc, OP_LDGDEPBAR, 0u, 0u)->forced_wr = 0;
        return make_rz_val(kc);
    }
    if (skl2_streq(name, "depbar_le")) {
        emit_bar_op(kc, OP_DEPBAR_LE, (uint32_t)const_int_range(kc, args[0], 0, 63, "depbar_le count"), 7u, 0u);
        return make_rz_val(kc);
    }
    if (skl2_streq(name, "nanosleep")) {
        EBAR0(kc, OP_NANOSLEEP, 0u, 5u)->imm = (uint32_t)const_int(kc, args[0], "nanosleep duration");
        return make_rz_val(kc);
    }
    return emit_named_bar_seq(kc, name);
}

static void kc_ensure_tma_urs(sk_kcp kc)
{
    if (kc->ur_tma4)
        return;
    int32_t u4 = kc_alloc_ur(kc, 4u, 4u, 12u, 1), u2 = u4 >= 0 ? kc_alloc_ur(kc, 2u, 2u, 12u, 1) : -1;
    if (u2 < 0)
        KC_FAIL(kc, "E_REG_SPILL",
            "insufficient uniform registers for TMA/mbarrier in '%s'", kc->kdef->name);
    kc->ur_tma4 = (uint8_t)u4;
    kc->ur_tma2 = (uint8_t)u2;
}

static uint32_t tmp_ur(sk_kcp kc)
{
    int32_t u = kc_alloc_ur(kc, 1u, 1u, 9u, -1);
    if (u < 0)
        KC_FAIL(kc, "E_REG_SPILL", "uniform register allocator exhausted");
    kc->temp_ur_stack[kc->temp_depth - 1u] |= 1ull << (uint32_t)u;
    return (uint32_t)u;
}

static void rel_ur(sk_kcp kc, uint32_t u)
{
    if (u < 63u) {
        uint64_t m = 1ull << u;
        kc->ur_used &= ~m;
        kc->temp_ur_stack[kc->temp_depth - 1u] &= ~m;
    }
}

static void rel_ur4(sk_kcp kc, sk_cu32 u[4])
{
    for (uint32_t i = 0u; i < 4u; ++i)
        rel_ur(kc, u[i]);
}

static sk_opp emit_umov_imm(sk_kcp kc, uint32_t urd, uint32_t imm)
{
    sk_opp u = emit_op(kc, OP_UMOV_I);
    u->a = urd;
    u->imm = imm;
    u->fixed_lat = 6u;
    OP_ADD_UWR(u, urd);
    return u;
}
#define emit_umov_i emit_umov_imm

static sk_opp emit_umov_ureg(sk_kcp kc, uint32_t urd, uint32_t urs)
{
    if (urs == ISA_URZ)
        return emit_umov_i(kc, urd, 0u);
    sk_opp u = emit_ab(kc, OP_UMOV_R, urd, urs);
    u->fixed_lat = 6u;
    OP_ADD_URD(u, urs);
    OP_ADD_UWR(u, urd);
    return u;
}
#define emit_umov_r emit_umov_ureg

static sk_opp emit_r2ur(sk_kcp kc, uint32_t urd, uint32_t rs)
{
    if (rs == ISA_RZ)
        return emit_umov_i(kc, urd, 0u);
    sk_opp u = emit_ab(kc, OP_R2UR, urd, rs);
    u->fixed_lat = 15u;
    OP_ADD_RD(u, rs);
    OP_ADD_UWR(u, urd);
    return u;
}

