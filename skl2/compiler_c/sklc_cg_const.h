#pragma once

typedef struct {
    sk_cstr k;
    uint32_t id;
    int32_t is_c0;
} SrSpec;

static const SrSpec kSrSpecs[] = {
    {"ctaid_x", ISA_SR_CTAID_X, 0}, {"ctaid_y", ISA_SR_CTAID_Y, 0}, {"ctaid_z", ISA_SR_CTAID_Z, 0},
    {"tid_x", ISA_SR_TID_X, 0}, {"lane_id", ISA_SR_LANEID, 0}, {"ntid_x", ISA_C0_NTID_X, 1},
    {"ntid_y", ISA_C0_NTID_Y, 1}, {"grid_x", ISA_C0_NCTAID_X, 1}, {"grid_y", ISA_C0_NCTAID_Y, 1}
};


static sk_vlp load_sr_spec(sk_kcp kc, const SrSpec *sp, size_t idx, sk_vlp hint, sk_i32p out_temp)
{
    *out_temp = 0;
    uint8_t uk = sp->is_c0 ? 1u : 2u;
    int32_t ur = (kc->kdef->regs >= 16u && idx != 3u && idx != 4u) ? kc_get_uni(kc, uk, sp->id, 1u) : -1;
    if (ur >= 0 && kc->temp_depth > 0u && kc->kdef->regs >= 56u) {
        sk_vlp tv = DST01(kc, "u32", hint);
        if (tv != hint)
            tv->is_wuni = 1u;
        emit_mov_u(kc, VR0(tv), (uint32_t)ur);
        *out_temp = 1;
        return tv;
    }
    sk_vlp v = AVAL0(kc, "u32", 0);
    if (ur >= 0)
        emit_mov_u(kc, VR0(v), (uint32_t)ur);
    else if (sp->is_c0)
        emit_ldc(kc, v, sp->id, 32u, ISA_RZ, 1);
    else {
        sk_opp op = emit_ab(kc, OP_S2R, VR0(v), sp->id);
        OP_WV(op, v);
        op->var_lat = 1u;
    }
    if (skl2_streq(sp->k, "tid_x")) {
        v->is_tidx = v->is_wdiv = 1u;
        v->wuni_mask = ~31u;
        if (kc->kdef->block > 0u)
            v->inv_max = ~(kc->kdef->block - 1u);
    } else if (skl2_streq(sp->k, "lane_id")) {
        v->is_lane = 1u;
        v->inv_max = ~31u;
    }
    else
        v->is_wuni = 1u;
    return v;
}

static sk_vlp get_sr(sk_kcp kc, sk_cstr key, sk_vlp hint)
{
    sk_vlp ex = SK_MG(kc->cached_sr, key), v = NULL;
    if (ex)
        return ex;
    for (size_t i = 0u; i < ARRAY_LEN(kSrSpecs); ++i) {
        if (skl2_streq(key, kSrSpecs[i].k)) {
            int32_t is_tmp = 0;
            v = load_sr_spec(kc, &kSrSpecs[i], i, hint, &is_tmp);
            if (is_tmp)
                return v;
            break;
        }
    }
    if (!v && skl2_streq(key, "warp_id")) {
        sk_vlp tid = get_sr(kc, "tid_x", NULL);
        v = AVAL0(kc, "u32", 0);
        v->is_wuni = v->is_wdiv = v->is_wid = 1u;
        v->wslice_s = 1u;
        if (kc->kdef->block > 0u)
            v->inv_max = ~((kc->kdef->block - 1u) >> 5u);
        emit_shf_r_i(kc, VR0(v), 5u, VR0(tid), 0);
    }
    SK_MS(kc->cached_sr, key, v);
    return v;
}

static sk_vlp eval_expr(sk_kcp kc, sk_cexp e, sk_vlp hint);
static sk_vlp eval_into(sk_kcp kc, sk_cexp e, sk_vlp dst);
static uint32_t eval_cond(sk_kcp kc, sk_cexp e, uint32_t pred);
static uint32_t eval_cmp_val(sk_kcp kc, sk_vlp lhs_v, sk_cexp rhs_e, sk_cstr op_str, uint32_t pred);
static void compile_stmt(sk_kcp kc, sk_cstp st);
static void compile_scoped_stmts(sk_kcp kc, sk_cslp stmts);
static void emit_store(sk_kcp kc, sk_cstr name, sk_cexpp args, size_t argc, uint32_t pred);
static sk_vlp eval_addr_offset(sk_kcp kc, sk_cexp e, int32_t disp_mode, sk_i32p out_off);
static void push_cond_bounds(sk_kcp kc, sk_cexp e);

static sk_vlp as_u64(sk_kcp kc, sk_vlp v)
{
    if (SK_VTU64(v) || v->nregs == 2u)
        return v;
    sk_vlp d = AVAL0(kc, "u64", 1);
    if (VR0(v) == ISA_RZ) {
        emit_mov_i(kc, VR0(d), 0u);
        emit_mov_i(kc, VR1(d), 0u);
        return d;
    }
    emit_mov_r(kc, VR0(d), VR0(v));
    if (SK_VTI32(v))
        emit_shf_r_i(kc, VR1(d), 31u, VR0(v), 1);
    else
        emit_mov_i(kc, VR1(d), 0u);
    return d;
}

static sk_vlp const_u64(sk_kcp kc, int64_t val)
{
    sk_vlp d = AVAL0(kc, "u64", 1);
    emit_mov_i(kc, VR0(d), SK_U32((uint64_t)val & 0xFFFFFFFFu));
    emit_mov_i(kc, VR1(d), SK_U32(((uint64_t)val >> 32u) & 0xFFFFFFFFu));
    return d;
}

static sk_cstr const kFastAluCalls[] = {
    "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "ntid_x", "ntid_y",
    "grid_x", "grid_y", "warp_id", "u32_to_f32", "i32_to_f32", "bf16_lo", "bf16_to_f32", "fabsf", "bf16_hi",
    "f32_to_bf16", "maxf", "minf", "min_u32", "max_u32", "min_i32", "max_i32", "ctz", "brev", "popc",
    "pack_bf16x2", "hmul2_bf16", "cvt_f32x2_e4m3x2", "cvt_f32x2_e2m1x2", "cvt_f32x4_e2m1x4",
    "cvt_e4m3x2_bf16x2", "cvt_e4m3x4_bf16x4", "pack_u16x2", "prmt_i", "u64_pack", "u64_lo", "u64_hi",
    "u32_to_u64", "i32_to_u64", "mul_wide_u32", "bswap32", "bswap64", "fma", "fmul_rz", "u32_as_f32",
    "f32_as_u32", "lo_u32x2", "hi_u32x2", "smem_base", "dyn_smem_base", "pack_u32x2", "pack_u32x4",
    "pack_f32x4", "pack_u32x8", "cvt_e2m1x2_f32x2", "cvt_e2m1x4_f32x4", "cvt_e4m3x4_f32x4", "e4m3_to_f32",
    "ue4m3_to_f32", "ue8m0_to_f32", "pow2_ceil_e8m0_bits"
};

static int32_t is_const_param_call(sk_kcp kc, sk_cexp e)
{
    static sk_cstr const kParamCalls[] = { "param_u32", "param_f32", "param_u64" };
    if (!str_in(e->sval, kParamCalls, 3u) || e->arg_count != 2u || EA0(e)->kind != EXPR_IDENT)
        return 0;
    sk_pslp ps = SK_MG(kc->param_offsets, EA0(e)->sval);
    Skl2MetaVal omv;
    if (!ps || !try_val_int(kc, EA1(e), &omv) || omv.is_u64 || omv.ival < 0)
        return 0;
    uint32_t wb = SK_SVEQ(e, "param_u64") ? 8u : 4u;
    return (uint64_t)omv.ival + wb <= ps->pbytes && ((uint64_t)omv.ival % wb) == 0u;
}

typedef struct HasLoadCtx {
    sk_kcp kc;
    int32_t f;
} HasLoadCtx;

static void has_load_cb(sk_cexp e, sk_vp ctx)
{
    HasLoadCtx *hc = (HasLoadCtx *)ctx;
    static sk_cstr const kPureSpec[] = {
        "ptr_add", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast", "silu"
    };
    if (hc->f || e->kind != EXPR_CALL)
        return;
    if (str_in(e->sval, kFastAluCalls, ARRAY_LEN(kFastAluCalls)) || str_in(e->sval, kPureSpec, ARRAY_LEN(kPureSpec)))
        return;
    if (!is_const_param_call(hc->kc, e))
        hc->f = 1;
}

static int32_t expr_has_load(sk_kcp kc, sk_cexp e)
{
    HasLoadCtx hc = { kc, 0 };
    skl2_walk_expr(e, has_load_cb, &hc);
    return hc.f;
}

static uint32_t sm121_cta_occ(uint32_t threads, uint32_t regs, uint32_t smem_bytes);
static void emit_branch_cond(sk_kcp kc, sk_cexp cond, sk_cstr target, int32_t branch_if_true);


static sk_vlp emit_u64_shift_const(sk_kcp kc, sk_vlp lhs, int64_t sh, sk_vlp dst, int32_t is_shl)
{
    if (!sh)
        return lhs;
    sk_vlp d = dst ? dst : AVAL0(kc, "u64", 1);
    if (sh >= 32) {
        uint32_t sub = SK_U32(sh - 32);
        if (is_shl) {
            if (!sub)
                emit_mov_r(kc, VR1(d), VR0(lhs));
            else
                emit_ri(kc, OP_SHF_L_I, VR1(d), VR0(lhs), sub, ISA_RZ);
            emit_mov_i(kc, VR0(d), 0u);
        } else {
            if (!sub)
                emit_mov_r(kc, VR0(d), VR1(lhs));
            else
                emit_shf_r_i(kc, VR0(d), sub, VR1(lhs), 0);
            emit_mov_i(kc, VR1(d), 0u);
        }
        return d;
    }
    uint32_t alo = VR0(lhs), ahi = VR1(lhs);
    if (is_shl) {
        emit_ri(kc, OP_SHF_L_I, VR1(d), alo, (uint32_t)sh, ahi)->flags = 1;
        emit_ri(kc, OP_SHF_L_I, VR0(d), alo, (uint32_t)sh, ISA_RZ);
    } else {
        emit_ri(kc, OP_SHF_L_I, VR0(d), alo, SK_U32(32 - sh), ahi)->flags = 1;
        emit_shf_r_i(kc, VR1(d), (uint32_t)sh, ahi, 0);
    }
    return d;
}

static void begin_bssy(sk_kcp kc, sk_cstr lbl_end, sk_u32p out_bar, sk_cstrp out_lbl)
{
    if (kc->bssy_depth >= SKL2_BSSY_MAX_DEPTH)
        KC_FAIL(kc, "E_SYNC_DEPTH",
            "control-flow reconvergence depth exceeds SM121 limit (16) in kernel %s", kc->kdef->name);
    sk_cstr lbl = new_label(kc, "RECONV");
    uint32_t bar = kc->bssy_depth++;
    kc->bssy_end_lbl[bar] = lbl_end;
    kc->bssy_has_brk[bar] = 0u;
    sk_opp op = emit_op(kc, OP_BSSY);
    op->a = bar;
    op->is_branch = 1u;
    op->target_label = lbl;
    *out_bar = bar;
    *out_lbl = lbl;
}

static void end_bssy(sk_kcp kc, sk_cstr lbl_end, uint32_t bar, sk_cstr lbl_reconv)
{
    emit_label(kc, lbl_end);
    EBAR0(kc, OP_BSYNC, bar, 0u);
    emit_label(kc, lbl_reconv);
    kc->bssy_depth--;
}

static int32_t expr_is_fast_alu(sk_kcp kc, sk_cexp e);

static uint32_t commute_cmp_code(uint32_t c)
{
    return (c & 8u) | ((c & 1u) << 2u) | (c & 2u) | ((c >> 2u) & 1u);
}

static void emit_cmp_step_op(sk_kcp kc, uint32_t pred, uint32_t a, uint32_t b, uint32_t cmp_imm)
{
    if ((cmp_imm & 0x100u))
        emit_isetp_i(kc, pred, a, b, cmp_imm & 0xFFu, 1, 13u);
    else
        emit_setp_r(kc, OP_ISETP_R, pred, a, b, cmp_imm & 0xFFu, 1);
}
#define emit_u64_cmp_step(kc, pr, a, b, cm, ii) \
    emit_cmp_step_op(kc, pr, a, b, SK_U32(cm) | ((ii) ? 0x100u : 0u))

typedef struct {
    sk_cexp cond;
    sk_cu8 *rd, *tr, *fr;
    uint8_t n;
    int32_t t_imm, f_imm;
    uint32_t ti, fi;
} CondSelReq;
typedef const CondSelReq *sk_ccondselreq_p;

static void emit_cond_sel_req(sk_kcp kc, sk_ccondselreq_p in_req);

static int32_t try_split_logic_sel(sk_kcp kc, sk_ccondselreq_p r)
{
    sk_cexp cond_ = r->cond;
    if (r->n != 1u || cond_->kind != EXPR_BIN)
        return 0;
    if (!E_OPEQ(cond_, "&&") && !E_OPEQ(cond_, "||"))
        return 0;
    if (expr_has_load(kc, cond_->b))
        return 0;
    uint8_t t = (uint8_t)TMP_U32(kc);
    CondSelReq r1 = *r;
    r1.cond = cond_->a;
    r1.rd = &t;
    emit_cond_sel_req(kc, &r1);
    int32_t is_and = cond_->op[0] == '&';
    CondSelReq r2 = {
        cond_->b, r->rd, is_and ? &t : r->tr, is_and ? r->fr : &t,
        1u, is_and ? 0 : r->t_imm, is_and ? r->f_imm : 0, r->ti, r->fi
    };
    emit_cond_sel_req(kc, &r2);
    return 1;
}

static void emit_cond_sel_lanes(sk_kcp kc, sk_ccondselreq_p r, uint32_t pred)
{
    sk_cu8p tr_ = r->tr;
    for (uint8_t i = 0u; i < r->n; ++i) {
        if (r->rd[i] == tr_[i] && r->rd[i] == r->fr[i])
            continue;
        if (tr_[i] == r->fr[i])
            emit_mov_lane(kc, r->rd[i], tr_[i]);
        else
            emit_sel_r(kc, r->rd[i], tr_[i], r->fr[i], pred);
    }
}

static void emit_cond_sel_req(sk_kcp kc, sk_ccondselreq_p in_req)
{
    CondSelReq r = *in_req;
    if (r.n == 1u && !r.t_imm && r.tr[0] == ISA_RZ) {
        r.t_imm = 1;
        r.ti = 0u;
    }
    if (r.n == 1u && !r.f_imm && r.fr[0] == ISA_RZ) {
        r.f_imm = 1;
        r.fi = 0u;
    }
    if (try_split_logic_sel(kc, &r))
        return;
    uint32_t pred = eval_cond(kc, r.cond, 1u + (kc->ifconv_pred++ % 6u));
    if (r.t_imm && (!r.f_imm || !r.fi))
        emit_sel_i(kc, r.rd[0], r.f_imm ? ISA_RZ : r.fr[0], r.ti, pred, 1);
    else if (r.f_imm && (!r.t_imm || !r.ti))
        emit_sel_i(kc, r.rd[0], r.t_imm ? ISA_RZ : r.tr[0], r.fi, pred, 0);
    else
        emit_cond_sel_lanes(kc, &r, pred);
}
#define emit_cond_sel(kc, cd, rd, n, ti_f, tr, ti, fi_f, fr, fi) \
    emit_cond_sel_req(kc, &(CondSelReq){ (cd), rd, tr, fr, n, ti_f, fi_f, ti, (fi) })

typedef struct {
    const Val *lv, *rv;
    sk_cmvp rc;
    sk_ch *op, *target;
    int32_t branch_if_true;
} RelBraCtx;

static void emit_rel_bra_narrow(sk_kcp kc, const RelBraCtx *c)
{
    sk_cval_p lv_ = c->lv;
    uint32_t cmp = cmp_op_code(c->op);
    int32_t is_f = SK_VTF32(lv_);
    if (c->rc) {
        if (is_f)
            emit_fsetp_i(kc, 0u, VR0(lv_), c->rc->fval, cmp, 13u);
        else {
            uint32_t imm = SK_U32((uint64_t)c->rc->ival & 0xFFFFFFFFu);
            emit_isetp_i(kc, 0u, VR0(lv_), imm, cmp, !SK_VTI32(lv_), 13u);
        }
    } else {
        int32_t any_i32 = SK_VTI32(lv_) || SK_VTI32(c->rv),
            is_u = is_f ? 0 : !any_i32;
        emit_setp_r(kc, is_f ? OP_FSETP_R : OP_ISETP_R, 0u, VR0(lv_), VR0(c->rv), cmp, is_u);
    }
    emit_bra(kc, c->target, 0u, !c->branch_if_true);
}

typedef struct {
    uint32_t alo, ahi, blo, bhi, cmp;
    int32_t has_rc, bhi_z;
    sk_cstr target;
} U64RelSteps;

static void emit_u64_rel_steps(sk_kcp kc, const U64RelSteps *s)
{
    uint32_t blo_ = s->blo, ahi_ = s->ahi, cmp_ = s->cmp;
    sk_cstr target_ = s->target;
    int32_t has_rc_ = s->has_rc;
    int32_t is_lt = cmp_ == ISA_CMP_LT || cmp_ == ISA_CMP_LE,
        hi_lt = !blo_ && (cmp_ == ISA_CMP_LT || cmp_ == ISA_CMP_GE),
        hi_le = blo_ == 0xFFFFFFFFu && (cmp_ == ISA_CMP_LE || cmp_ == ISA_CMP_GT);
    if (has_rc_ && (hi_lt || hi_le)) {
        emit_isetp_i(kc, 0u, ahi_, s->bhi, cmp_, 1, 13u);
        EBRA0(kc, target_, 0u);
        return;
    }
    if (s->bhi_z) {
        emit_isetp_i(kc, 5u, ahi_, 0u, is_lt ? ISA_CMP_EQ : ISA_CMP_NE, 1, 13u);
        emit_u64_cmp_step(kc, 0u, s->alo, blo_, cmp_, has_rc_);
        if (is_lt) {
            sk_cstr sk = new_label(kc, "U64_SK");
            emit_bra(kc, sk, 5u, 1);
            EBRA0(kc, target_, 0u);
            emit_label(kc, sk);
        } else {
            EBRA0(kc, target_, 5u);
            EBRA0(kc, target_, 0u);
        }
        return;
    }
    sk_cstr sk = new_label(kc, "U64_SK");
    emit_u64_cmp_step(kc, 5u, ahi_, s->bhi, is_lt ? ISA_CMP_LT : ISA_CMP_GT, has_rc_);
    emit_u64_cmp_step(kc, 6u, ahi_, s->bhi, ISA_CMP_NE, has_rc_);
    emit_u64_cmp_step(kc, 0u, s->alo, blo_, cmp_, has_rc_);
    EBRA0(kc, target_, 5u);
    EBRA0(kc, sk, 6u);
    EBRA0(kc, target_, 0u);
    emit_label(kc, sk);
}

static int32_t is_zext_scalar_val(sk_cvlp v)
{
    return v->nregs == 1u && (VR0(v) == ISA_RZ || !SK_VTI32(v));
}

static void emit_rel_bra_wide(sk_kcp kc, sk_vlp lv, sk_vlp rv, sk_cmvp rc, const RelBraCtx *c)
{
    uint32_t cmp = cmp_op_code(c->op) ^ (c->branch_if_true ? 0u : 7u);
    if (!rc && is_zext_scalar_val(lv) && !is_zext_scalar_val(rv)) {
        sk_vlp t = lv;
        lv = rv;
        rv = t;
        cmp = commute_cmp_code(cmp);
    }
    sk_vlp lv64 = as_u64(kc, lv);
    U64RelSteps s = { VR0(lv64), VR1(lv64), 0u, 0u, cmp, rc != NULL, 0, c->target };
    if (rc) {
        s.blo = SK_U32((uint64_t)rc->ival & 0xFFFFFFFFu);
        s.bhi = SK_U32(((uint64_t)rc->ival >> 32u) & 0xFFFFFFFFu);
        s.bhi_z = !s.bhi;
    } else if (is_zext_scalar_val(rv)) {
        s.blo = VR0(rv);
        s.bhi_z = 1;
    } else {
        sk_vlp rv64 = as_u64(kc, rv);
        s.blo = VR0(rv64);
        s.bhi = VR1(rv64);
        s.bhi_z = s.bhi == ISA_RZ;
    }
    emit_u64_rel_steps(kc, &s);
}

static int32_t try_emit_rel_branch_inner(sk_kcp kc, sk_cexp cond, sk_cstr target,
    int32_t branch_if_true)
{
    uint32_t raw_c = cond->kind == EXPR_BIN ? cmp_op_code(cond->op) : 0u;
    if (!raw_c || raw_c == ISA_CMP_EQ || raw_c == ISA_CMP_NE)
        return 0;
    sk_cexp le = cond->a, re = cond->b;
    sk_cstr op = cond->op;
    Skl2MetaVal lc, rc;
    int32_t has_lc = try_val_num(kc, le, &lc), has_rc = try_val_num(kc, re, &rc);
    if (has_lc && has_rc)
        return 0;
    if (has_lc) {
        sk_cexp t = le;
        le = re;
        re = t;
        op = flip_cmp_op(op);
        rc = lc;
        has_rc = 1;
    }
    push_temps(kc);
    sk_vlp lv = EV0(kc, le), rv = has_rc ? NULL : EV0(kc, re);
    if (has_rc)
        check_f32_const_mix(kc, lv->vtype, &rc, op);
    else if ((SK_VTF32(lv)) != (SK_VTF32(rv)))
        KC_FAIL(kc, "E_TYPE",
            "cannot compare %s and %s using '%s'", lv->vtype, rv->vtype, op);
    RelBraCtx ctx = { lv, rv, has_rc ? &rc : NULL, op, target, branch_if_true };
    int32_t rhs_wide = has_rc ? is_wide_int(&rc) : (SK_VTU64(rv));
    if (!SK_VTU64(lv) && !rhs_wide)
        emit_rel_bra_narrow(kc, &ctx);
    else
        emit_rel_bra_wide(kc, lv, rv, has_rc ? &rc : NULL, &ctx);
    POPT0(kc);
    return 1;
}

static int32_t try_emit_ureg_branch(sk_kcp kc, sk_cexp cond, sk_cstr target, int32_t branch_if_true);


static int32_t has_fast_logic_headroom(sk_ckcp kc)
{
    uint32_t pk = kc->alloc.peak > 16u ? kc->alloc.peak : 16u;
    if (pk + 16u > kc->alloc.max_regs)
        return 0;
    return sm121_cta_occ(kc->kdef->block, pk + 8u, kc->smem_bytes)
        == sm121_cta_occ(kc->kdef->block, pk, kc->smem_bytes);
}

static void emit_logic_branch_cond(sk_kcp kc, sk_cexp cond, sk_cstr target, int32_t branch_if_true)
{
    if (!expr_touches_ureg(kc, cond) && expr_is_fast_alu(kc, cond) && has_fast_logic_headroom(kc)) {
        push_temps(kc);
        uint8_t r = (uint8_t)TMP_U32(kc);
        emit_cond_sel(kc, cond, &r, 1u, 1, NULL, 1u, 1, NULL, 0u);
        emit_isetp_i(kc, 0u, r, 0u, ISA_CMP_NE, 1, 13u);
        emit_bra(kc, target, 0u, !branch_if_true);
        POPT0(kc);
        return;
    }
    int32_t is_and = E_OPEQ(cond, "&&");
    if (is_and ? !branch_if_true : branch_if_true) {
        emit_branch_cond(kc, cond->a, target, branch_if_true);
        emit_branch_cond(kc, cond->b, target, branch_if_true);
        return;
    }
    sk_cstr skip = new_label(kc, is_and ? "SC_AND" : "SC_OR");
    emit_branch_cond(kc, cond->a, skip, !branch_if_true);
    emit_branch_cond(kc, cond->b, target, branch_if_true);
    emit_label(kc, skip);
}

static void emit_branch_cond(sk_kcp kc, sk_cexp cond, sk_cstr target, int32_t branch_if_true)
{
    if (cond->kind == EXPR_BIN && (E_OPEQ(cond, "&&") || E_OPEQ(cond, "||"))) {
        emit_logic_branch_cond(kc, cond, target, branch_if_true);
        return;
    }
    if (try_emit_ureg_branch(kc, cond, target, branch_if_true))
        return;
    int32_t prev_cs = kc->ctx_sgn;
    kc->ctx_sgn = -1;
    int32_t r = try_emit_rel_branch_inner(kc, cond, target, branch_if_true);
    kc->ctx_sgn = prev_cs;
    if (r)
        return;
    push_temps(kc);
    emit_bra(kc, target, eval_cond(kc, cond, 0u), !branch_if_true);
    POPT0(kc);
}

typedef struct {
    sk_ch *lbl_end, *target;
    sk_u32p out_bar;
    sk_ch **out_lbl;
} DivBssyReq;

static void emit_div_bssy_req(sk_kcp kc, sk_cexp cond, const DivBssyReq *r)
{
    if (expr_is_fast_alu(kc, cond)) {
        int32_t is_lg = cond->kind == EXPR_BIN && (E_OPEQ(cond, "&&") || E_OPEQ(cond, "||"));
        if (!is_lg || has_fast_logic_headroom(kc)) {
            uint32_t p = 1u + (kc->ifconv_pred++ % 6u);
            push_temps(kc);
            if (is_lg) {
                uint8_t rg = (uint8_t)TMP_U32(kc);
                emit_cond_sel(kc, cond, &rg, 1u, 1, NULL, 1u, 1, NULL, 0u);
                emit_isetp_i(kc, p, rg, 0u, ISA_CMP_NE, 1, 13u);
            }
            else
                p = eval_cond(kc, cond, p);
            POPT0(kc);
            begin_bssy(kc, r->lbl_end, r->out_bar, r->out_lbl);
            emit_bra(kc, r->target, p, 1);
            return;
        }
    }
    begin_bssy(kc, r->lbl_end, r->out_bar, r->out_lbl);
    emit_branch_cond(kc, cond, r->target, 0);
}
#define emit_div_bssy_cond(kc, cd, le, tg, ob, ol) \
    emit_div_bssy_req(kc, cd, &(DivBssyReq){ (le), tg, ob, (ol) })

static int32_t stmts_definitely_terminate(sk_kcp kc, sk_cslp stmts);

static int32_t if_stmt_terminates(sk_kcp kc, sk_cstp st)
{
    Skl2MetaVal cv;
    if (try_val_num(kc, st->e1, &cv))
        return stmts_definitely_terminate(kc, meta_truthy(&cv) ? &st->body : &st->else_body);
    return (!st->else_body.len || !stmts_definitely_terminate(kc, &st->body)) ? 0 : stmts_definitely_terminate(kc,
        &st->else_body);
}

static int32_t stmts_definitely_terminate(sk_kcp kc, sk_cslp stmts)
{
    for (size_t i = 0u; i < stmts->len; ++i) {
        sk_cstp st = stmts->items[i];
        if (st->kind == STMT_RETURN || st->kind == STMT_BREAK)
            return 1;
        if (st->kind == STMT_IF && if_stmt_terminates(kc, st))
            return 1;
    }
    return 0;
}

static size_t snap_vals(sk_kcp kc, ValSnap **out_snaps)
{
    sk_mpp scopes_ = kc->scopes;
    size_t total = 0u, k = 0u;
    for (size_t s = 0u; s < kc->scope_depth; ++s)
        total += scopes_[s].len;
    if (!total) {
        *out_snaps = NULL;
        return 0u;
    }
    ValSnap *arr = skl2_xmalloc(total * sizeof(ValSnap));
    for (size_t s = 0u; s < kc->scope_depth; ++s) {
        for (size_t i = 0u; i < scopes_[s].len; ++i) {
            sk_vlp v = SK_MG(scopes_[s], scopes_[s].order[i]);
            ValSnap vs = { v, *v };
            arr[k++] = vs;
        }
    }
    *out_snaps = arr;
    return k;
}

static uint32_t val_wuni_m(sk_cvlp v)
{
    if (!v)
        return 0u;
    return v->is_wuni ? ~0u : v->wuni_mask;
}

static uint32_t kc_cur_regs(sk_ckcp kc)
{
    uint32_t n = 0u;
    for (uint32_t r = 0u; r < SKL2_REG_LIMIT; ++r)
        n += kc->alloc.used[r] != 0u;
    return n;
}

static int32_t kc_can_if_regs(sk_ckcp kc, uint32_t need_r)
{
    uint32_t rlim = (kc->kdef->regs >= 4u && kc->kdef->regs - 2u < SKL2_REG_LIMIT) ? kc->kdef->regs - 2u
        : SKL2_REG_LIMIT, cur = kc_cur_regs(kc),
        pk = kc->alloc.peak > 16u ? kc->alloc.peak : 16u;
    if (cur + need_r > rlim)
        return 0;
    return sm121_cta_occ(kc->kdef->block, cur + need_r, kc->smem_bytes)
        >= sm121_cta_occ(kc->kdef->block, pk, kc->smem_bytes);
}

