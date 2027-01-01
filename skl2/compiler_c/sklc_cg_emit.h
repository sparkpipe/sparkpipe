#pragma once

static int32_t kc_get_uni(sk_kcp kc, uint8_t kind, uint32_t key, uint8_t width)
{
    for (uint8_t i = 0u; i < kc->uni_count; ++i) {
        const UniSlot *s = &kc->uni_slots[i];
        if (s->kind == kind && s->key == key && s->width >= width)
            return (int32_t)s->ur;
        int32_t hi_half = (kind == 1u && width == 1u) && (s->kind == 1u && s->width == 2u);
        if (hi_half && s->key + 4u == key)
            return ((int32_t)(s->ur + 1u));
    }
    int32_t free_cnt = __builtin_popcountll(~(kc->ur_used | kc->ur_ever) & 0x7FFFFFFFFFFFFE00ull);
    if (kc->uni_count >= 57u || free_cnt < (int32_t)width + (int32_t)kc->ur_reserve)
        return -1;
    int32_t ur = kc_alloc_ur(kc, width, width, kc->ur_min_prol, 1);
    if (ur < 0)
        return -1;
    UniSlot slot = { kind, (uint8_t)ur, width, key };
    kc->uni_slots[kc->uni_count++] = slot;
    return ur;
}

typedef struct {
    OpKind kind;
    uint32_t rd, ra, rb, rc, imm;
    int32_t flags, var_lat, nsrc;
    PipeKind pipe;
    double fval;
} EmitAluReq;

static sk_opp emit_alu_req(sk_kcp kc, const EmitAluReq *r)
{
    sk_opp op = emit_abc(kc, r->kind, r->rd, r->ra, r->rb);
    op->d = r->rc;
    op->imm = r->imm;
    op->fval = r->fval;
    op->flags = r->flags;
    op->var_lat = (uint8_t)r->var_lat;
    op->pipe = r->pipe;
    OP_ADD_RD(op, r->ra);
    if (r->nsrc >= 2)
        OP_ADD_RD(op, r->rb);
    if (r->nsrc >= 3)
        OP_ADD_RD(op, r->rc);
    OP_ADD_WR(op, r->rd);
    return op;
}

#define emit_r1(kc, k, rd, ra, fl, vl, pp) \
    emit_alu_req(kc, &(EmitAluReq){ (k), rd, ra, 0u, 0u, 0u, fl, vl, 1, pp, 0.0 })
#define emit_r2(kc, k, rd, ra, rb, fl, pp) \
    emit_alu_req(kc, &(EmitAluReq){ (k), rd, ra, rb, 0u, 0u, fl, 0, 2, pp, 0.0 })
#define emit_r3(kc, k, rd, ra, rb, rc, fl, pp) \
    emit_alu_req(kc, &(EmitAluReq){ (k), rd, ra, rb, rc, 0u, fl, 0, 3, pp, 0.0 })
#define emit_ri(kc, k, rd, ra, im, rc) \
    emit_alu_req(kc, &(EmitAluReq){ (k), rd, ra, rc, 0u, im, 0, 0, 2, PIPE_GEN, 0.0 })
#define emit_iadd3_i(kc, rd, ra, im, rc, na) \
    emit_alu_req(kc, &(EmitAluReq){ OP_IADD3_I, rd, ra, rc, 0u, im, (na) ? 1 : 0, 0, 2, PIPE_GEN, 0.0 })
#define emit_fp_i(kc, k, rd, ra, fv, rc, fl, pp) \
    emit_alu_req(kc, &(EmitAluReq){ (k), rd, ra, rc, 0u, 0u, fl, 0, 2, pp, (fv) })

static sk_opp emit_mov_reg(sk_kcp kc, uint32_t rd, uint32_t rs)
{
    return emit_r1(kc, OP_MOV_R, rd, rs, 0, 0, PIPE_GEN);
}
#define emit_mov_r emit_mov_reg

static void emit_mov_lane(sk_kcp kc, uint32_t rd, uint32_t rs)
{
    if (rd == rs)
        return;
    if (rs == ISA_RZ)
        emit_mov_i(kc, rd, 0u);
    else
        emit_mov_r(kc, rd, rs);
}

static sk_opp emit_mufu(sk_kcp kc, uint32_t rd, uint32_t ra, uint32_t mop)
{
    sk_opp op = emit_r1(kc, OP_MUFU, rd, ra, 0, 1, PIPE_GEN);
    op->c = mop;
    return op;
}

static void emit_mul_u32_const(sk_kcp kc, uint32_t rd, uint32_t ra, uint32_t c)
{
    if (!c || ra == ISA_RZ) {
        emit_mov_i(kc, rd, 0u);
        return;
    }
    if (c == 1u) {
        if (rd != ra)
            emit_mov_r(kc, rd, ra);
        return;
    }
    if (c == 2u) {
        emit_r3(kc, OP_IADD3_R, rd, ra, ra, ISA_RZ, 0, PIPE_GEN);
        return;
    }
    if (c == 0xFFFFFFFFu) {
        emit_r3(kc, OP_IADD3_R, rd, ISA_RZ, ra, ISA_RZ, 2, PIPE_GEN);
        return;
    }
    if ((c & (c - 1u)) == 0u) {
        uint32_t sh = (uint32_t)__builtin_ctz(c);
        ERI_RZ(kc, OP_SHF_L_I, rd, ra, sh);
        return;
    }
    ERI_RZ(kc, OP_IMAD_I, rd, ra, c);
}

static sk_opp emit_shf_r_i(sk_kcp kc, uint32_t rd, uint32_t sh, uint32_t rc, int32_t sgn)
{
    sk_opp op = emit_abc(kc, OP_SHF_R_I, rd, sh, rc);
    op->flags = sgn;
    OP_ADD_RD(op, rc);
    OP_ADD_WR(op, rd);
    return op;
}


static sk_opp set_op_lut_pipe(sk_opp op, uint32_t lut, PipeKind pipe, int32_t is_r)
{
    if (is_r)
        op->e = lut;
    else
        op->d = lut;
    op->pipe = pipe;
    return op;
}

#define emit_lop3_i(kc, rd, ra, imm, lut, pp) \
    set_op_lut_pipe((ERI_RZ(kc, OP_LOP3_I, rd, ra, imm)), lut, pp, 0)
#define emit_lop3_ic(kc, rd, ra, imm, rc, lut) \
    set_op_lut_pipe((emit_ri(kc, OP_LOP3_I, rd, ra, imm, rc)), lut, PIPE_GEN, 0)
#define emit_lop3_r(kc, rd, ra, rb, rc, lut) \
    set_op_lut_pipe(emit_r3(kc, OP_LOP3_R, rd, ra, rb, rc, 0, PIPE_GEN), lut, PIPE_GEN, 1)

typedef struct {
    OpKind kind;
    uint32_t pred, ra, rb, imm, cmp;
    double fv;
    int32_t is_u, has_rb;
    uint8_t lat;
} EmitSetpReq;

static sk_opp emit_setp_req(sk_kcp kc, const EmitSetpReq *r)
{
    sk_opp op = emit_ab(kc, r->kind, r->pred, r->ra);
    op->imm = r->imm;
    op->fval = r->fv;
    op->flags = r->is_u;
    op->fixed_lat = r->lat;
    OP_ADD_RD(op, r->ra);
    if (r->has_rb) {
        op->c = r->rb;
        op->d = r->cmp;
        OP_ADD_RD(op, r->rb);
    }
    else
        op->c = r->cmp;
    op_add_pr(&op->pwrites, r->pred);
    return op;
}

#define emit_isetp_i(kc, pr, ra, im, cm, iu, lt) \
    emit_setp_req(kc, &(EmitSetpReq){ OP_ISETP_I, pr, ra, 0u, im, cm, 0.0, iu, 0, (lt) })
#define emit_setp_r(kc, k, pr, ra, rb, cm, iu) \
    emit_setp_req(kc, &(EmitSetpReq){ (k), pr, ra, rb, 0u, cm, 0.0, iu, 1, 13u })
#define emit_fsetp_i(kc, pr, ra, fv, cm, lt) \
    emit_setp_req(kc, &(EmitSetpReq){ OP_FSETP_I, pr, ra, 0u, 0u, cm, fv, 0, 0, (lt) })

static sk_opp emit_sel_reg(sk_kcp kc, uint32_t rd, uint32_t ra, uint32_t rb, uint32_t pred)
{
    sk_opp op = emit_r2(kc, OP_SEL_R, rd, ra, rb, 0, PIPE_GEN);
    op->d = pred;
    OP_PR1(op, pred);
    return op;
}
#define emit_sel_r emit_sel_reg

static sk_opp finish_sel_imm(sk_opp op, uint32_t imm, uint32_t pred)
{
    op->imm = imm;
    op->c = pred;
    OP_PR1(op, pred);
    return op;
}
#define emit_sel_i(kc, rd, ra, im, pr, ng) \
    finish_sel_imm(emit_r1(kc, OP_SEL_I, rd, ra, ng, 0, PIPE_GEN), im, pr)

static sk_opp finish_shfl_op(sk_opp op, uint32_t lane, int32_t lane_is_reg)
{
    op->c = lane;
    if (lane_is_reg)
        OP_ADD_RD(op, lane);
    return op;
}
#define emit_shfl(kc, k, rd, ra, ln, is_r) \
    finish_shfl_op(emit_r1(kc, k, rd, ra, 0, 1, PIPE_GEN), ln, is_r)

static sk_opp emit_iadd64(sk_kcp kc, sk_cvlp d, sk_cvlp lhs, sk_cvlp rhs, int32_t flags)
{
    sk_opp op = emit_abc(kc, OP_IADD64, VR0(d), lhs ? VR0(lhs) : ISA_RZ, VR0(rhs));
    op->flags = flags;
    if (lhs)
        OP_RV(op, lhs);
    OP_RV(op, rhs);
    OP_WV(op, d);
    op->fixed_lat = 8u;
    op->pipe = PIPE_INT64;
    return op;
}

typedef struct {
    const Val *d, *acc;
    uint32_t ra, b_or_imm;
    int32_t is_imm;
} ImadWideReq;

static sk_opp emit_imad_wide_req(sk_kcp kc, const ImadWideReq *r)
{
    sk_cval_p acc_ = r->acc;
    sk_opp op = emit_op(kc, r->is_imm ? OP_IMAD_WIDE_I : OP_IMAD_WIDE_R);
    uint32_t acc_r = acc_ ? VR0(acc_) : ISA_RZ;
    op->a = VR0(r->d);
    op->b = r->ra;
    if (r->is_imm) {
        op->imm = r->b_or_imm;
        op->c = acc_r;
    } else {
        op->c = r->b_or_imm;
        op->d = acc_r;
        OP_ADD_RD(op, r->b_or_imm);
    }
    OP_ADD_RD(op, r->ra);
    if (acc_)
        OP_RV(op, acc_);
    OP_WV(op, r->d);
    op->fixed_lat = 8u;
    op->pipe = PIPE_INT64;
    return op;
}
#define emit_imad_wide(kc, d, ra, bi, ii, ac) \
    emit_imad_wide_req(kc, &(ImadWideReq){ (d), ac, ra, bi, (ii) })

typedef struct {
    const Val *ptr, *val;
    uint32_t wbits, cbits, pred;
    int32_t off;
} EmitStgReq;

static sk_opp emit_stg_req(sk_kcp kc, const EmitStgReq *r)
{
    sk_opp op = emit_abc(kc, OP_STG, VR0(r->ptr), VR0(r->val), kc->ur_desc);
    op->d = r->wbits;
    op->e = r->cbits;
    op->offset = r->off;
    op->pred = r->pred;
    op->is_store = 1u;
    op_add_gptr(op, r->ptr, kc->ur_desc);
    op_add_rmem(op, r->val);
    OP_PR1(op, r->pred);
    return op;
}
#define emit_stg_op(kc, ptr, val, wb, cb, of, pr) \
    emit_stg_req(kc, &(EmitStgReq){ (ptr), val, wb, cb, pr, (of) })

typedef struct {
    OpKind kind;
    uint32_t rsm, zp;
    sk_cvlp ptr;
    int32_t goff;
} EmitLdgstsReq;

static sk_opp emit_ldgsts_req(sk_kcp kc, const EmitLdgstsReq *r)
{
    uint32_t rsm_ = r->rsm, pred = kc->pred_store ? SK_U32(kc->pred_store - 1u) : ISA_PT;
    set_recent_ptr(kc, r->ptr);
    mark_war_r(kc, rsm_, 8u);
    sk_opp op = emit_abc(kc, r->kind, rsm_, VR0(r->ptr), kc->ur_desc);
    op->d = r->zp;
    op->offset = r->goff;
    op->pred = pred;
    op->is_store = 1u;
    op_add_gptr(op, r->ptr, kc->ur_desc);
    OP_ADD_RD(op, rsm_);
    OP_MR1(op, rsm_);
    OP_PR1(op, r->zp);
    OP_PR1(op, pred);
    return op;
}
#define emit_ldgsts(kc, k, rsm, ptr, go, zp) \
    emit_ldgsts_req(kc, &(EmitLdgstsReq){ (k), rsm, zp, ptr, (go) })

static void add_map_live(sk_rsp live, const sk_mpp m)
{
    for (size_t i = 0u; i < m->len; ++i) {
        sk_vlp v = skl2_map_get(m, m->order[i]);
        if (v)
            op_add_val(live, v);
    }
}


static RegSet all_live_regs(sk_kcp kc)
{
    RegSet live;
    rset_clear(&live);
    for (size_t s = 0u; s < kc->scope_depth; ++s)
        add_map_live(&live, &kc->scopes[s]);
    add_map_live(&live, &kc->param_loaded);
    add_map_live(&live, &kc->cached_sr);
    for (size_t t = 0u; t < kc->temp_depth; ++t)
        {
            for (size_t i = 0u; i < (kc->temp_stack[t]).len; ++i) {
                if ((kc->temp_stack[t]).items[i])
                    op_add_val(&live, (sk_vlp)(kc->temp_stack[t]).items[i]);
            }
        }
    return live;
}

static uint64_t val_ur_mask(sk_cvlp v)
{
    uint64_t m = 0ull;
    if (!v || !v->is_ureg)
        return 0ull;
    for (uint8_t k = 0u; k < v->nregs; ++k) {
        if (v->urs[k] < 63u)
            m |= 1ull << v->urs[k];
    }
    return m;
}

static uint64_t all_live_urs(sk_ckcp kc)
{
    uint64_t m = 0ull;
    for (size_t s = 0u; s < kc->scope_depth; ++s) {
        for (size_t i = 0u; i < kc->scopes[s].len; ++i) {
            sk_cvlp v = (sk_cvlp)SK_MG(kc->scopes[s], kc->scopes[s].order[i]);
            m |= val_ur_mask(v);
        }
    }
    return m;
}

static void free_dead_val(RegAlloc *ra, sk_crsp live, sk_cvlp v)
{
    uint8_t dead[SKL2_MAX_REGS_PER_VAL], dn = 0u;
    for (uint8_t i = 0u; i < v->nregs; ++i) {
        if (!rset_has(live, v->regs[i]))
            dead[dn++] = v->regs[i];
    }
    if (dn > 0u)
        ra_free_regs(ra, dead, dn);
}

static void free_if_unreferenced(sk_kcp kc, sk_cvlp v)
{
    if (v->is_ureg) {
        kc->ur_used &= ~(val_ur_mask(v) & ~all_live_urs(kc) & ~kc->ur_pinned);
        return;
    }
    RegSet live = all_live_regs(kc);
    free_dead_val(&kc->alloc, &live, v);
}

static void push_temps(sk_kcp kc)
{
    if (kc->temp_depth >= 64u)
        KC_FAIL(kc, "E_COMPLEXITY", "expression nesting exceeds 64");
    kc->temp_ur_stack[kc->temp_depth] = 0ull;
    skl2_vec_init(&kc->temp_stack[kc->temp_depth++]);
}

static void pop_temps(sk_kcp kc, sk_cvlp keep)
{
    Skl2Vec popped = kc->temp_stack[--kc->temp_depth];
    uint64_t tu = kc->temp_ur_stack[kc->temp_depth];
    if (tu)
        kc->ur_used &= ~(tu & ~(all_live_urs(kc) | val_ur_mask(keep)) & ~kc->ur_pinned);
    if (popped.len > 0u) {
        RegSet live = all_live_regs(kc);
        if (keep)
            op_add_val(&live, keep);
        for (size_t i = 0u; i < popped.len; ++i)
            free_dead_val(&kc->alloc, &live, (sk_vlp)popped.items[i]);
    }
    SK_VF(popped);
}

static void push_scope(sk_kcp kc)
{
    if (kc->scope_depth >= 64u)
        KC_FAIL(kc, "E_COMPLEXITY", "scope nesting exceeds 64");
    skl2_map_init(&kc->scopes[kc->scope_depth++]);
}

static void pop_scope(sk_kcp kc)
{
    Skl2Map frame = kc->scopes[--kc->scope_depth];
    for (size_t i = 0u; i < frame.len; ++i) {
        sk_vlp v = SK_MG(frame, frame.order[i]);
        if (v)
            free_if_unreferenced(kc, v);
    }
    SK_MF(frame);
}

static sk_vlp lookup_var(sk_kcp kc, sk_cstr name)
{
    for (size_t s = kc->scope_depth; s > 0u; --s) {
        sk_vlp v = SK_MG(kc->scopes[s - 1u], name);
        if (v)
            return v;
    }
    return NULL;
}

static void bind_var(sk_kcp kc, sk_cstr name, sk_vlp v)
{
    SK_MS(kc->scopes[kc->scope_depth - 1u], name, v);
}

static sk_vlp alloc_val(sk_kcp kc, sk_cstr vtype, int32_t temp, sk_crsp avoid)
{
    sk_vlp v = KC_NEW(kc, Val);
    v->vtype = vtype;
    v->nregs = type_regs(vtype);
    v->is_temp = SK_U8(temp ? 1u : 0u);
    if (!ra_alloc(&kc->alloc, v->nregs, type_align(vtype), (temp || kc->alloc.max_regs >= 80u), avoid, v->regs)) {
        uint32_t saved = kc->alloc.max_regs;
        kc->alloc.max_regs = SKL2_REG_LIMIT;
        int32_t ok = saved < SKL2_REG_LIMIT && ra_alloc(&kc->alloc, v->nregs, type_align(vtype), temp, avoid,
            v->regs);
        if (!ok)
            KC_FAIL(kc, "E_REG_SPILL",
                "register allocator exhausted (need %u aligned %u, peak %u)",
                v->nregs, type_align(vtype), kc->alloc.peak);
    }
    if (temp)
        skl2_vec_push(&kc->temp_stack[kc->temp_depth - 1u], v);
    return v;
}

static sk_vlp alloc_val_war(sk_kcp kc, sk_cstr vtype, int32_t temp)
{
    RegSet av;
    rset_clear(&av);
    uint32_t cur = (uint32_t)kc->op_len + (kc->alloc.max_regs < 80u ? 6u : 0u);
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (kc->war_until[r] > cur)
            RS_ADD(av, r);
    }
    return alloc_val(kc, vtype, temp, &av);
}

static uint32_t tmp_r(sk_kcp kc, sk_cstr vtype)
{
    return alloc_val_war(kc, vtype, 1)->regs[0];
}

static void emit_ldc_raw(sk_kcp kc, uint32_t dst_r, uint32_t width, uint32_t c_off, uint32_t raddr)
{
    sk_vlp tv = NULL;
    if (c_off > 0x7FFCu) {
        tv = alloc_val_war(kc, "u32", 0);
        if (raddr == ISA_RZ)
            emit_mov_i(kc, VR0(tv), c_off);
        else
            emit_iadd3_i(kc, VR0(tv), raddr, c_off, ISA_RZ, 0);
        c_off = 0u;
        raddr = VR0(tv);
    }
    sk_opp op = emit_abc(kc, OP_LDC, dst_r, c_off, width);
    op->d = raddr;
    op->var_lat = 1u;
    if (raddr < 255u) {
        OP_ADD_RD(op, raddr);
        OP_MR1(op, raddr);
    }
    OP_ADD_WR(op, dst_r);
    if (width == 64u)
        OP_ADD_WR(op, dst_r + 1u);
    if (tv)
        ra_free_regs(&kc->alloc, tv->regs, 1u);
}

static void emit_ldc32(sk_kcp kc, uint32_t dst_r, uint32_t c_off, uint32_t raddr)
{
    uint32_t rem = c_off & 3u, al = c_off & ~3u;
    if (!rem) {
        emit_ldc_raw(kc, dst_r, 32u, c_off, raddr);
        return;
    }
    sk_vlp w0 = alloc_val_war(kc, "u32", 0), w1 = alloc_val_war(kc, "u32", 0);
    emit_ldc_raw(kc, VR0(w0), 32u, al, raddr);
    emit_ldc_raw(kc, VR0(w1), 32u, al + 4u, raddr);
    emit_ri(kc, OP_PRMT_I, dst_r, VR0(w0), 0x3210u + rem * 0x1111u, VR0(w1));
    ra_free_regs(&kc->alloc, w0->regs, 1u);
    ra_free_regs(&kc->alloc, w1->regs, 1u);
}

typedef struct {
    sk_cvlp d;
    uint32_t c_off, width, raddr;
    int32_t align8;
} EmitLdcReq;

static void emit_ldc_req(sk_kcp kc, const EmitLdcReq *r)
{
    uint32_t raddr_ = r->raddr, c_off_ = r->c_off;
    sk_cvlp d_ = r->d;
    if (r->width == 64u && (c_off_ & 7u) == 0u && r->align8) {
        emit_ldc_raw(kc, VR0(d_), 64u, c_off_, raddr_);
        return;
    }
    if (r->width == 64u) {
        int32_t hi1 = raddr_ == VR0(d_);
        emit_ldc32(kc, d_->regs[hi1], c_off_ + (hi1 ? 4u : 0u), raddr_);
        emit_ldc32(kc, d_->regs[1 - hi1], c_off_ + (hi1 ? 0u : 4u), raddr_);
        return;
    }
    emit_ldc32(kc, VR0(d_), c_off_, raddr_);
}
#define emit_ldc(kc, d, co, wd, ra, a8) \
    emit_ldc_req(kc, &(EmitLdcReq){ (d), co, wd, ra, (a8) })

static sk_vlp dst_for(sk_kcp kc, sk_cstr vtype, sk_vlp hint, int32_t any_scalar, int32_t non_f32)
{
    if (hint) {
        if (any_scalar && hint->nregs == 1u)
            return hint;
        if (non_f32 && hint->nregs == 1u && !SK_VTF32(hint))
            return hint;
        if (!any_scalar && !non_f32 && SK_VTEQ(hint, vtype))
            return hint;
    }
    return alloc_val_war(kc, vtype, 1);
}

static sk_vlp make_typed_rz(sk_kcp kc, sk_cstr vtype)
{
    sk_vlp v = KC_NEW(kc, Val);
    v->vtype = vtype;
    v->nregs = 1u;
    VR0(v) = ISA_RZ;
    return v;
}

static sk_vlp make_rz_val(sk_kcp kc)
{
    return make_typed_rz(kc, "u32");
}

static sk_vlp ensure_gpr(sk_kcp kc, sk_vlp v)
{
    if (v->nregs != 1u || VR0(v) != ISA_RZ)
        return v;
    sk_vlp d = AVAL0(kc, v->vtype, 1);
    emit_mov_i(kc, VR0(d), 0u);
    return d;
}

static sk_vlp make_lane_val(sk_kcp kc, sk_cvlp base, uint32_t idx)
{
    sk_vlp r = KC_NEW(kc, Val);
    r->vtype = strncmp(base->vtype, "f32", sizeof("f32") - 1u) == 0 ? "f32" : "u32";
    r->nregs = 1u;
    if (base->is_ureg) {
        r->is_ureg = r->is_wuni = 1u;
        r->urs[0] = base->urs[idx];
        VR0(r) = ISA_RZ;
    }
    else
        VR0(r) = base->regs[idx];
    return r;
}

static SmemEntry *smem_lookup(sk_kcp kc, sk_cexp arg)
{
    if (arg->kind != EXPR_IDENT || !SK_MH(kc->smem, arg->sval))
        KC_FAIL(kc, "E_UNDEF", "undefined shared array");
    return SK_MG(kc->smem, arg->sval);
}

static int32_t try_eval_num(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    return skl2_try_eval_meta(kc->a, e, &kc->consts, mv) && (mv->kind == META_INT || mv->kind == META_FLOAT);
}

static int32_t try_eval_int(sk_kcp kc, sk_cexp e, sk_mvp mv)
{
    return skl2_try_eval_meta(kc->a, e, &kc->consts, mv) && mv->kind == META_INT;
}

static int32_t is_wide_int(sk_cmvp mv)
{
    return mv->kind == META_INT && (mv->is_u64 || mv->ival > 0xFFFFFFFFll || mv->ival < -0x80000000ll);
}

static int32_t is_u32_const(sk_cmvp mv)
{
    return mv->kind == META_INT && !mv->is_u64 && mv->ival >= 0 && mv->ival <= 0xFFFFFFFFll;
}

static sk_vlp retype_val(sk_kcp kc, sk_vlp v, sk_cstr vt)
{
    if (SK_VTEQ(v, vt))
        return v;
    sk_vlp r = KC_NEW(kc, Val);
    *r = *v;
    r->vtype = vt;
    return r;
}

static int32_t try_val_num(sk_kcp kc, sk_cexp e, sk_mvp mv);


static int32_t is_i32_expr(sk_kcp kc, sk_cexp e)
{
    if (!e)
        return 0;
    if (e->kind == EXPR_IDENT)
        {
            sk_vlp v = lookup_var(kc, e->sval);
            if (v)
                return SK_VTI32(v);
            sk_pslp ps = SK_MG(kc->param_offsets, e->sval);
            return ps != NULL && SK_VTI32(ps);
        }
    if (e->kind == EXPR_CALL)
        return SK_SVEQ(e, "min_i32") || SK_SVEQ(e, "max_i32");
    if (e->kind == EXPR_UN)
        return !E_OPEQ(e, "!") && is_i32_expr(kc, e->a);
    if (e->kind == EXPR_BIN) {
        if (cmp_op_code(e->op) != 0u || E_OPEQ(e, "&&") || E_OPEQ(e, "||"))
            return 0;
        if (E_OPEQ(e, "<<") || E_OPEQ(e, ">>"))
            return is_i32_expr(kc, e->a);
        return is_i32_expr(kc, e->a) || is_i32_expr(kc, e->b);
    }
    return e->kind == EXPR_TERNARY && (is_i32_expr(kc, e->b) || is_i32_expr(kc, e->c));
}

