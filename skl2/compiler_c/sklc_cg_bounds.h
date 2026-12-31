#pragma once

static int32_t slots_read_scalar_only(const OpGprSlot *sl, size_t sn, uint32_t rd)
{
    int32_t hit = 0;
    for (size_t s = 0u; s < sn; ++s) {
        if (sl[s].is_wr || *sl[s].reg >= 255u)
            continue;
        if (*sl[s].reg == rd && sl[s].width == 1u)
            hit = 1;
        else if (rd >= *sl[s].reg && rd < *sl[s].reg + sl[s].width)
            return 0;
    }
    return hit;
}

static int32_t fwd_mov_read_site_ok(sk_opp u, uint32_t rd, uint32_t rs, size_t k, sk_szp slow_end)
{
    if (u->pred != ISA_PT && (OP_WR(u, rd) || OP_WR(u, rs)))
        return 0;
    OpGprSlot sl[6];
    size_t sn = op_gpr_operands(u, sl), dsn = 0u;
    int32_t slow = 0;
    opt_scalar_slots(u, &dsn, &slow);
    if (!slots_read_scalar_only(sl, sn, rd))
        return 0;
    size_t win = u->pipe == PIPE_MMA ? 20u : 8u;
    int32_t is_slow = slow || u->var_lat || !RS_EMP(u->mem_addr_reads) || u->pipe == PIPE_MMA;
    if (is_slow && k + win > *slow_end)
        *slow_end = k + win;
    return 1;
}

static int32_t fwd_mov_rs_clobber_ok(sk_ckcp kc, size_t k, size_t be, uint32_t rd, sk_i32p killed)
{
    for (size_t m = k + 1u; m < be; ++m) {
        sk_copp op = kc->ops[m];
        if (OP_RD(op, rd) || OP_MRD(op, rd))
            return 0;
        if (op->pred == ISA_PT && OP_WR(op, rd)) {
            *killed = 1;
            break;
        }
    }
    return 1;
}

static void fwd_mov_rewrite_range(sk_kcp kc, size_t i, size_t last_u, uint32_t rd, uint32_t rs)
{
    for (size_t k = i + 1u; k <= last_u; ++k) {
        sk_opp op = kc->ops[k];
        if (!OP_RD(op, rd))
            continue;
        OpGprSlot sl[6];
        size_t sn = op_gpr_operands(op, sl);
        for (size_t s = 0u; s < sn; ++s) {
            if (!sl[s].is_wr && *sl[s].reg == rd && sl[s].width == 1u)
                *sl[s].reg = rs;
        }
        if (op->kind == OP_MOV_R && op->a == rs && op->b == rs)
            opt_set_mov(op, rs);
        else
            opt_refresh_slots_rw(op, sl, sn);
    }
    opt_set_mov(kc->ops[i], rd);
}

typedef struct FwdMovScan {
    uint32_t rd, rs;
    size_t be, last_u, slow_end;
    int32_t killed;
} FwdMovScan;

static int32_t fwd_mov_step_scan(sk_ckcp kc, size_t k, FwdMovScan *fs)
{
    uint32_t rd_ = fs->rd;
    sk_opp u = kc->ops[k];
    if (u->pipe == PIPE_MMA && OP_RD(u, fs->rs) && k + 20u > fs->slow_end)
        fs->slow_end = k + 20u;
    if (OP_MRD(u, rd_) && !OP_RD(u, rd_))
        return -1;
    if (OP_RD(u, rd_)) {
        if (!fwd_mov_read_site_ok(u, rd_, fs->rs, k, &fs->slow_end))
            return -1;
        fs->last_u = k;
    }
    if (OP_WR(u, rd_)) {
        if (u->pred != ISA_PT)
            return -1;
        fs->killed = 1;
        return 1;
    }
    if (OP_WR(u, fs->rs))
        return (k <= fs->slow_end || !fwd_mov_rs_clobber_ok(kc, k, fs->be, rd_, &fs->killed)) ? -1 : 1;
    return 0;
}

static int32_t try_fwd_phys_mov(sk_kcp kc, size_t i, size_t be, sk_crsp lout)
{
    if (kc->ops[i]->pred != ISA_PT)
        return 0;
    FwdMovScan fs = { kc->ops[i]->a, kc->ops[i]->b, be, i, 0u, 0 };
    for (size_t k = i + 1u; k < be; ++k) {
        int32_t rc = fwd_mov_step_scan(kc, k, &fs);
        if (rc < 0)
            return 0;
        if (rc > 0)
            break;
    }
    if (!fs.killed && rset_has(lout, fs.rd))
        return 0;
    fwd_mov_rewrite_range(kc, i, fs.last_u, fs.rd, fs.rs);
    return 1;
}

static int32_t op_touches_reg(sk_copp op, uint32_t r)
{
    return OP_RD(op, r) || OP_WR(op, r) || OP_MRD(op, r);
}

static int32_t bwd_mov_src_dead_after(sk_ckcp kc, size_t i, size_t be, uint32_t rt, sk_crsp lout)
{
    int32_t rt_k = 0;
    for (size_t k = i + 1u; k < be; ++k) {
        sk_copp u = kc->ops[k];
        if (u->kind == OP_MOV_R && u->a == u->b && u->pred == ISA_PT)
            continue;
        if (OP_RD(u, rt))
            return 0;
        if (OP_WR(u, rt)) {
            if (u->pred != ISA_PT)
                return 0;
            rt_k = 1;
            break;
        }
    }
    return rt_k || !rset_has(lout, rt);
}

static int32_t bwd_mov_def_op_eligible(sk_copp p, uint32_t rt, uint32_t rd)
{
    if (p->pred != ISA_PT || p->forced_wait || p->is_store)
        return 0;
    if (p->var_lat && (p->forced_wr >= 0 || !RS_EMP(p->mem_addr_reads)))
        return 0;
    return (p->pwrites || p->uwrites || !is_single_gpr_wr(p) || p->a != rt) ? 0 : !OP_RD(p, rd) && !OP_MRD(p, rd);
}

static int32_t bwd_mov_prefix_safe(sk_ckcp kc, size_t bs, size_t d, uint32_t rd)
{
    int32_t vp = 0;
    for (size_t m = bs; m < d; ++m) {
        sk_copp q = kc->ops[m];
        int32_t touches = op_touches_reg(q, rd);
        if (q->is_bar || (q->pred == ISA_PT && touches))
            vp = 0;
        if (q->var_lat && OP_WR(q, rd))
            vp = 1;
        int32_t slow_q = q->var_lat || q->pipe == PIPE_MMA || !RS_EMP(q->mem_addr_reads);
        if (m + 20u >= d && slow_q && touches)
            return 0;
    }
    return !vp;
}

static int32_t bwd_mov_commit_def(sk_kcp kc, sk_opp p, sk_csz bs_d_i[3], uint32_t rd, uint32_t rt)
{
    if (!bwd_mov_def_op_eligible(p, rt, rd) || !bwd_mov_prefix_safe(kc, bs_d_i[0], bs_d_i[1], rd))
        return 0;
    p->a = rd;
    rset_del(&p->writes, rt);
    RS_ADD(p->writes, rd);
    opt_set_mov(kc->ops[bs_d_i[2]], rd);
    return 1;
}

static int32_t try_bwd_phys_mov(sk_kcp kc, size_t bs, size_t i, size_t be, sk_crsp lout)
{
    uint32_t rd = kc->ops[i]->a, rt = kc->ops[i]->b;
    if (rd >= 255u || rt >= 255u || rd == rt || !bwd_mov_src_dead_after(kc, i, be, rt, lout))
        return 0;
    for (size_t ri = i; ri > bs; --ri) {
        size_t d = ri - 1u;
        sk_opp p = kc->ops[d];
        if (p->kind == OP_MOV_R && p->a == p->b && p->pred == ISA_PT)
            continue;
        if (p->kind == OP_LABEL || p->is_bar || p->is_branch || p->is_exit)
            return 0;
        if (OP_WR(p, rt)) {
            size_t bs_d_i[3] = { bs, d, i };
            return bwd_mov_commit_def(kc, p, bs_d_i, rd, rt);
        }
        if (OP_RD(p, rt) || OP_MRD(p, rt) || op_touches_reg(p, rd))
            return 0;
    }
    return 0;
}

typedef struct SeedPhysDomCtx {
    const CfgLive *cl;
    sk_crsp bwr;
    sk_cu64p buwr;
    const sk_i16p idom;
    sk_opp (*const pd_out)[256];
    size_t b;
    CodeOp **pdef;
} SeedPhysDomCtx;

static void seed_phys_dom_ctx(const SeedPhysDomCtx *c)
{
    size_t b_ = c->b;
    if (!b_ || !c->idom || c->idom[b_] < 0)
        return;
    size_t d = (size_t)c->idom[b_];
    uint64_t uc = 0ull;
    RegSet clb = cfg_path_clobber_ex(c->cl, c->bwr, c->buwr, d, b_, &uc, NULL);
    for (uint32_t r = 0u; r < 255u; ++r) {
        sk_opp pd = c->pd_out[d][r];
        if (!RS_HAS(clb, r) && pd && (pd->ureads & uc) == 0ull && !RS_INT(pd->reads, clb))
            c->pdef[r] = pd;
    }
}

#define seed_phys_dom_pdef(cl, bwr, buwr, idom, pdo, b, pdef) \
    seed_phys_dom_ctx(&(SeedPhysDomCtx){ (cl), bwr, buwr, idom, pdo, b, (pdef) })

static void kc_build_live1(sk_kcp kc, CfgLive *cl)
{
    int32_t sm = kc->opt_mode;
    if (sm > 1)
        kc->opt_mode = 1;
    cfg_build_liveness(kc, cl);
    kc->opt_mode = sm;
}

static size_t find_mov_u_mate(sk_kcp kc, size_t i, size_t be, uint32_t bu, sk_u32p out_rd);

