#ifndef SKLC_CG_DEDUP_H
#define SKLC_CG_DEDUP_H

typedef struct DedupPassCtx {
    KernelCompiler *kc;
    CfgLive cl;
    uint64_t (*dom)[CFG_DOM_W];
    uint64_t *buwr;
    int16_t *idom;
    uint16_t *depth;
    RegSet *bwr;
    CodeOp *(*pd_out)[256];
    int32_t any;
    int32_t pany;
} DedupPassCtx;

typedef struct DedupBlkState {
    CodeOp *pdef[256];
    RegSet vpend;
    uint8_t mwar[256];
    size_t b;
} DedupBlkState;

typedef struct DedupPairInfo {
    size_t b;
    size_t i;
    size_t mp;
    uint32_t rd2;
    uint32_t k;
    size_t we;
} DedupPairInfo;

static int32_t dedup_is_self_mov(const CodeOp *op)
{
    return (op->kind == OP_MOV_R && op->a == op->b) ? 1 : 0;
}

static void dedup_init_dom(DedupPassCtx *ctx)
{
    size_t nb = ctx->cl.nb;
    ctx->dom = (uint64_t (*)[CFG_DOM_W])skl2_xcalloc(nb, sizeof(*ctx->dom));
    ctx->buwr = (uint64_t *)skl2_xcalloc(nb, sizeof(*ctx->buwr));
    ctx->idom = (int16_t *)skl2_xmalloc(nb * sizeof(*ctx->idom));
    ctx->depth = (uint16_t *)skl2_xmalloc(nb * sizeof(*ctx->depth));
    ctx->bwr = (RegSet *)skl2_xcalloc(nb, sizeof(*ctx->bwr));
    ctx->pd_out = (CodeOp *(*)[256])skl2_xcalloc(nb, sizeof(*ctx->pd_out));
    for (size_t b = 0u; b < nb; ++b)
    {
        for (size_t i = ctx->cl.bb_s[b]; i < ctx->cl.bb_e[b]; ++i)
        {
            const CodeOp *op = ctx->kc->ops[i];
            ctx->buwr[b] |= op->uwrites;
            if (!dedup_is_self_mov(op))
            {
                rset_or(&ctx->bwr[b], &op->writes);
            }
        }
    }
    cfg_compute_idom(&ctx->cl, ctx->dom, ctx->idom, ctx->depth);
}

static void dedup_free_pass(DedupPassCtx *ctx)
{
    skl2_xfree(ctx->pd_out);
    skl2_xfree(ctx->bwr);
    skl2_xfree(ctx->buwr);
    skl2_xfree(ctx->depth);
    skl2_xfree(ctx->idom);
    skl2_xfree(ctx->dom);
    cfg_free_liveness(&ctx->cl);
}

static int32_t dedup_block_clobbers(const KernelCompiler *kc, size_t s, size_t e, uint32_t r0, uint32_t w)
{
    for (size_t k = s; k < e; ++k)
    {
        for (uint32_t c = 0u; c < w; ++c)
        {
            if (rset_has(&kc->ops[k]->writes, r0 + c))
            {
                return 1;
            }
        }
    }
    return 0;
}

static int32_t dedup_succ_clobbers(const DedupPassCtx *ctx, size_t b, uint32_t r0, uint32_t w, size_t win)
{
    for (int32_t q = 0; q < 2; ++q)
    {
        if (ctx->cl.succ[b][q] < 0)
        {
            continue;
        }
        size_t sb = (size_t)ctx->cl.succ[b][q];
        size_t sb_s = ctx->cl.bb_s[sb];
        size_t sb_e = ctx->cl.bb_e[sb];
        size_t se = (sb_s + win < sb_e) ? (sb_s + win) : sb_e;
        if (dedup_block_clobbers(ctx->kc, sb_s, se, r0, w))
        {
            return 1;
        }
    }
    return 0;
}

static int32_t dedup_win_hazard(const DedupPassCtx *ctx, size_t b, size_t i, uint32_t rs0, uint32_t w)
{
    const CodeOp *op = ctx->kc->ops[i];
    size_t win = (op->pipe == PIPE_MMA) ? 20u : 8u;
    size_t bb_e = ctx->cl.bb_e[b];
    size_t end = (i + win + 1u < bb_e) ? (i + win + 1u) : bb_e;
    if (dedup_block_clobbers(ctx->kc, i + 1u, end, rs0, w))
    {
        return 1;
    }
    if (i + win < bb_e)
    {
        return 0;
    }
    return dedup_succ_clobbers(ctx, b, rs0, w, win);
}

static uint32_t dedup_wide_src(const DedupBlkState *bs, uint32_t r0, uint32_t w)
{
    if (r0 + w > 255u || (r0 & (w - 1u)) != 0u)
    {
        return 255u;
    }
    const CodeOp *pd = bs->pdef[r0];
    if (pd == NULL || pd->kind != OP_MOV_R)
    {
        return 255u;
    }
    return pd->b;
}

static int32_t dedup_wide_slot_ok(const DedupBlkState *bs, const CodeOp *op, uint32_t r0, uint32_t rs0, uint32_t w)
{
    if (rs0 == r0 || rs0 + w > 255u || (rs0 & (w - 1u)) != 0u)
    {
        return 0;
    }
    int32_t mem_ok = (w > 1u || !rset_has(&op->mem_addr_reads, r0));
    if (!mem_ok)
    {
        mem_ok = (op_mem_space(op) >= 2u || op->kind == OP_LDC);
    }
    if (!mem_ok)
    {
        return 0;
    }
    for (uint32_t c = 0u; c < w; ++c)
    {
        const CodeOp *pc = bs->pdef[r0 + c];
        if (pc == NULL || pc->kind != OP_MOV_R || pc->b != rs0 + c)
        {
            return 0;
        }
        int32_t pend = rset_has(&bs->vpend, r0 + c) || rset_has(&bs->vpend, rs0 + c);
        int32_t wr = rset_has(&op->writes, r0 + c) || rset_has(&op->writes, rs0 + c);
        if (pend || wr)
        {
            return 0;
        }
    }
    return 1;
}

static int32_t dedup_needs_win(const CodeOp *op)
{
    int32_t a = (op->pipe == PIPE_MMA || op->var_lat || op->is_store);
    int32_t b = (op->kind == OP_R2UR || !rset_empty(&op->mem_addr_reads));
    return a || b;
}

static void dedup_wide_copy_prop(DedupPassCtx *ctx, DedupBlkState *bs, size_t i)
{
    CodeOp *op = ctx->kc->ops[i];
    if (op->is_branch || op->is_exit || op->is_bar)
    {
        return;
    }
    OpGprSlot wsl[6];
    size_t wsn = op_gpr_operands(op, wsl);
    int32_t wchg = 0;
    for (size_t s = 0u; s < wsn; ++s)
    {
        uint32_t w = wsl[s].width;
        int32_t w_ok = (w == 1u || w == 2u || w == 4u);
        if (wsl[s].is_wr || !w_ok)
        {
            continue;
        }
        uint32_t r0 = *wsl[s].reg;
        uint32_t rs0 = dedup_wide_src(bs, r0, w);
        int32_t ok = dedup_wide_slot_ok(bs, op, r0, rs0, w);
        if (ok && dedup_needs_win(op) && dedup_win_hazard(ctx, bs->b, i, rs0, w))
        {
            ok = 0;
        }
        if (ok)
        {
            *wsl[s].reg = rs0;
            wchg = 1;
            ctx->pany = 1;
            ctx->any = 1;
        }
    }
    if (wchg)
    {
        opt_refresh_slots_rw(op, wsl, wsn);
    }
}

static void dedup_mark_mma_war(DedupBlkState *bs, const CodeOp *op)
{
    if (op->pipe != PIPE_MMA)
    {
        return;
    }
    uint8_t mw = (op->kind == OP_HMMA) ? 8u : 16u;
    for (uint32_t wi = 0u; wi < 4u; ++wi)
    {
        for (uint64_t m = op->reads.w[wi] | op->writes.w[wi]; m != 0u; m &= m - 1u)
        {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m);
            if (r < 255u && bs->mwar[r] < mw)
            {
                bs->mwar[r] = mw;
            }
        }
    }
}

static int32_t dedup_op_eligible(const DedupBlkState *bs, const CodeOp *op)
{
    int32_t ok1 = (op->pred == ISA_PT && op->forced_wait == 0u && !op->is_store && !op->is_bar);
    int32_t ok2 = (!op->is_branch && !op->is_exit && op->pwrites == 0u && op->uwrites == 0u);
    int32_t ok3 = (is_single_gpr_wr(op) && bs->mwar[op->a] == 0u && !rset_has(&bs->vpend, op->a));
    return ok1 && ok2 && ok3;
}

static int32_t dedup_mov_r_eq(const DedupBlkState *bs, const CodeOp *op, const CodeOp *pd)
{
    const CodeOp *pb = bs->pdef[op->b];
    if (pd != NULL && pd->kind == OP_MOV_R && pd->b == op->b)
    {
        return 1;
    }
    if (pb != NULL && pb->kind == OP_MOV_R && pb->b == op->a)
    {
        return 1;
    }
    if (pd != NULL && pb != NULL && !pd->var_lat && !pb->var_lat)
    {
        int32_t pi = (pd->kind == OP_MOV_I && pb->kind == OP_MOV_I && pd->imm == pb->imm);
        if (pi || opt_pure_cse_eq(pd, pb))
        {
            return 1;
        }
    }
    return 0;
}

static int32_t dedup_mov_eq(const DedupBlkState *bs, const CodeOp *op, const CodeOp *pd)
{
    if (op->kind == OP_MOV_I && pd != NULL && pd->kind == OP_MOV_I && pd->imm == op->imm)
    {
        return 1;
    }
    if (op->kind == OP_MOV_R && op->b < 255u && !rset_has(&bs->vpend, op->b))
    {
        if (dedup_mov_r_eq(bs, op, pd))
        {
            return 1;
        }
    }
    if (!op->var_lat && pd != NULL && !pd->var_lat && !rset_has(&op->reads, op->a))
    {
        return opt_pure_cse_eq(op, pd);
    }
    return 0;
}

static int32_t dedup_try_mov_r(DedupPassCtx *ctx, DedupBlkState *bs, size_t i)
{
    CodeOp *op = ctx->kc->ops[i];
    if (op->kind != OP_MOV_R || op->b >= 255u || rset_has(&bs->vpend, op->b))
    {
        return 0;
    }
    size_t bb_s = ctx->cl.bb_s[bs->b];
    size_t bb_e = ctx->cl.bb_e[bs->b];
    const RegSet *lout = &ctx->cl.lout[bs->b];
    if (try_fwd_phys_mov(ctx->kc, i, bb_e, lout))
    {
        ctx->pany = 1;
        ctx->any = 1;
        return 1;
    }
    uint32_t rd = op->a;
    uint32_t rt = op->b;
    if (bs->mwar[rt] == 0u && try_bwd_phys_mov(ctx->kc, bb_s, i, bb_e, lout))
    {
        bs->pdef[rd] = NULL;
        bs->pdef[rt] = NULL;
        rset_del(&bs->vpend, rd);
        rset_del(&bs->vpend, rt);
        for (uint32_t k = 0u; k < 255u; ++k)
        {
            CodeOp *pk = bs->pdef[k];
            if (pk != NULL && (rset_has(&pk->reads, rd) || rset_has(&pk->reads, rt)))
            {
                bs->pdef[k] = NULL;
            }
        }
        ctx->pany = 1;
        ctx->any = 1;
        return 1;
    }
    return 0;
}

static void dedup_pair_win_ext(const CodeOp *so, size_t s, size_t *we)
{
    int32_t mem_lat = (so->pipe == PIPE_MMA || so->var_lat || so->is_store);
    if (!mem_lat && rset_empty(&so->mem_addr_reads))
    {
        return;
    }
    size_t w = s + ((so->pipe == PIPE_MMA) ? 20u : 8u);
    if (w > *we)
    {
        *we = w;
    }
}

static int32_t dedup_pair_scan(DedupPassCtx *ctx, DedupPairInfo *pi)
{
    if (dedup_block_clobbers(ctx->kc, pi->i + 1u, pi->mp + 1u, pi->k, 2u))
    {
        return 0;
    }
    int32_t k0 = 0;
    int32_t k1 = 0;
    uint32_t l0 = 0u;
    uint32_t l1 = 0u;
    size_t bb_e = ctx->cl.bb_e[pi->b];
    pi->we = 0u;
    for (size_t s = pi->mp + 1u; s < bb_e && !(k0 && k1); ++s)
    {
        uint32_t p0 = l0;
        uint32_t p1 = l1;
        CodeOp *so = ctx->kc->ops[s];
        if (!opt_ldc64_step(so, pi->rd2, pi->k, 0, &k0, &k1, &l0, &l1))
        {
            return 0;
        }
        if (l0 != p0 || l1 != p1)
        {
            dedup_pair_win_ext(so, s, &pi->we);
        }
    }
    int32_t live0 = (k0 || !rset_has(&ctx->cl.lout[pi->b], pi->rd2));
    int32_t live1 = (k1 || !rset_has(&ctx->cl.lout[pi->b], pi->rd2 + 1u));
    return (l0 + l1 > 0u && live0 && live1) ? 1 : 0;
}

static int32_t dedup_pair_commit(DedupPassCtx *ctx, const DedupPairInfo *pi)
{
    size_t bb_e = ctx->cl.bb_e[pi->b];
    size_t we_end = (pi->we + 1u < bb_e) ? (pi->we + 1u) : bb_e;
    if (dedup_block_clobbers(ctx->kc, pi->mp + 1u, we_end, pi->k, 2u))
    {
        return 0;
    }
    if (pi->we >= bb_e && dedup_succ_clobbers(ctx, pi->b, pi->k, 2u, 20u))
    {
        return 0;
    }
    int32_t k0 = 0;
    int32_t k1 = 0;
    uint32_t l0 = 0u;
    uint32_t l1 = 0u;
    for (size_t s = pi->mp + 1u; s < bb_e && !(k0 && k1); ++s)
    {
        (void)opt_ldc64_step(ctx->kc->ops[s], pi->rd2, pi->k, 1, &k0, &k1, &l0, &l1);
    }
    opt_set_mov(ctx->kc->ops[pi->i], pi->rd2);
    opt_set_mov(ctx->kc->ops[pi->mp], pi->rd2 + 1u);
    ctx->pany = 1;
    ctx->any = 1;
    return 1;
}

static int32_t dedup_pair_match(const DedupBlkState *bs, const CodeOp *op, uint32_t k)
{
    const CodeOp *p0 = bs->pdef[k];
    const CodeOp *p1 = bs->pdef[k + 1u];
    if (p0 == NULL || p1 == NULL)
    {
        return 0;
    }
    int32_t m0 = (p0->kind == OP_MOV_U && p0->b == op->b);
    int32_t m1 = (p1->kind == OP_MOV_U && p1->b == op->b + 1u);
    int32_t pend = rset_has(&bs->vpend, k) || rset_has(&bs->vpend, k + 1u);
    return (m0 && m1 && !pend) ? 1 : 0;
}

static int32_t dedup_try_mov_u_pair(DedupPassCtx *ctx, const DedupBlkState *bs, size_t i)
{
    const CodeOp *op = ctx->kc->ops[i];
    int32_t align_ok = (op->kind == OP_MOV_U && (op->a & 1u) == 0u && op->a < 254u);
    int32_t ur_ok = ((op->b & 1u) == 0u && op->b < 62u);
    int32_t dst_ok = (!rset_has(&bs->vpend, op->a + 1u) && bs->mwar[op->a + 1u] == 0u);
    if (!align_ok || !ur_ok || !dst_ok)
    {
        return 0;
    }
    uint32_t rd2 = 0u;
    size_t bb_e = ctx->cl.bb_e[bs->b];
    size_t mp = find_mov_u_mate(ctx->kc, i, bb_e, op->b, &rd2);
    if (mp >= bb_e || rd2 != op->a)
    {
        return 0;
    }
    for (size_t q = i + 1u; q < mp; ++q)
    {
        if ((ctx->kc->ops[q]->uwrites & (3ull << op->b)) != 0ull)
        {
            return 0;
        }
    }
    DedupPairInfo pi = {bs->b, i, mp, rd2, 0u, 0u};
    for (uint32_t k = 0u; k < 254u; k += 2u)
    {
        if (k != rd2 && dedup_pair_match(bs, op, k))
        {
            pi.k = k;
            if (dedup_pair_scan(ctx, &pi) && dedup_pair_commit(ctx, &pi))
            {
                return 1;
            }
        }
    }
    return 0;
}

static int32_t dedup_try_cse_fwd(DedupPassCtx *ctx, const DedupBlkState *bs, size_t i)
{
    CodeOp *op = ctx->kc->ops[i];
    size_t bb_e = ctx->cl.bb_e[bs->b];
    const RegSet *lout = &ctx->cl.lout[bs->b];
    for (uint32_t k = 0u; k < 255u; ++k)
    {
        const CodeOp *pk = bs->pdef[k];
        if (k == op->a || pk == NULL || pk->var_lat || rset_has(&bs->vpend, k))
        {
            continue;
        }
        int32_t imm_eq = (op->kind == OP_MOV_I && pk->kind == OP_MOV_I && pk->imm == op->imm);
        if (!imm_eq && !opt_pure_cse_eq(op, pk))
        {
            continue;
        }
        CodeOp bak = *op;
        opt_set_mov(op, k);
        if (try_fwd_phys_mov(ctx->kc, i, bb_e, lout))
        {
            ctx->pany = 1;
            ctx->any = 1;
            return 1;
        }
        *op = bak;
    }
    return 0;
}

static int32_t dedup_try_fold_op(DedupPassCtx *ctx, DedupBlkState *bs, size_t i)
{
    CodeOp *op = ctx->kc->ops[i];
    if (!dedup_op_eligible(bs, op))
    {
        return 0;
    }
    if (dedup_mov_eq(bs, op, bs->pdef[op->a]))
    {
        opt_set_mov(op, op->a);
        ctx->pany = 1;
        ctx->any = 1;
        return 1;
    }
    if (dedup_try_mov_r(ctx, bs, i))
    {
        return 1;
    }
    int32_t imm_ok = (op->kind == OP_MOV_I && op->imm != 0u) || op->kind != OP_MOV_I;
    if (op->var_lat || rset_has(&op->reads, op->a) || !imm_ok)
    {
        return 0;
    }
    if (dedup_try_mov_u_pair(ctx, bs, i))
    {
        return 1;
    }
    return dedup_try_cse_fwd(ctx, bs, i);
}

static void dedup_clobber_gpr(DedupBlkState *bs, const CodeOp *op, uint32_t w)
{
    if (w >= 255u)
    {
        return;
    }
    CodeOp *pdw = bs->pdef[w];
    int32_t keep_u_or_i = (pdw != NULL && (pdw->kind == OP_MOV_U || pdw->kind == OP_MOV_I));
    CodeOp *pw = (!rset_has(&bs->vpend, w) && keep_u_or_i) ? pdw : NULL;
    bs->pdef[w] = NULL;
    for (uint32_t k = 0u; k < 255u; ++k)
    {
        CodeOp *pk = bs->pdef[k];
        if (pk != NULL && rset_has(&pk->reads, w))
        {
            int32_t fwd = (!rset_has(&op->writes, k) && pw != NULL && pk->kind == OP_MOV_R && pk->b == w);
            bs->pdef[k] = fwd ? pw : NULL;
        }
    }
}

static void dedup_clobber_pred_ur(DedupBlkState *bs, const CodeOp *op)
{
    if (!op->pwrites && !op->uwrites)
    {
        return;
    }
    for (uint32_t k = 0u; k < 255u; ++k)
    {
        CodeOp *pk = bs->pdef[k];
        if (pk != NULL && ((pk->preads & op->pwrites) || (pk->ureads & op->uwrites)))
        {
            bs->pdef[k] = NULL;
        }
    }
}

static void dedup_update_pdef(DedupBlkState *bs, CodeOp *op)
{
    if (op->pred == ISA_PT)
    {
        rset_sub(&bs->vpend, &op->reads);
        rset_sub(&bs->vpend, &op->writes);
    }
    if (op->var_lat)
    {
        rset_or(&bs->vpend, &op->writes);
    }
    if (op->kind == OP_BAR_SYNC)
    {
        rset_clear(&bs->vpend);
    }
    dedup_clobber_pred_ur(bs, op);
    for (uint32_t wi = 0u; wi < 4u; ++wi)
    {
        for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u)
        {
            uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
            dedup_clobber_gpr(bs, op, w);
        }
    }
    int32_t r1 = (op->pred == ISA_PT && !op->var_lat && !op->is_store && !op->is_bar);
    int32_t r2 = (!op->is_branch && !op->is_exit && op->kind != OP_CS2R_GT && op->kind != OP_VOTE_ANY);
    int32_t r3 = (op->pwrites == 0u && op->uwrites == 0u && is_single_gpr_wr(op) && !rset_has(&op->reads, op->a));
    if (r1 && r2 && r3)
    {
        bs->pdef[op->a] = op;
    }
}

static void dedup_save_pd_out(DedupPassCtx *ctx, const DedupBlkState *bs)
{
    if (ctx->pd_out == NULL)
    {
        return;
    }
    for (uint32_t r = 0u; r < 255u; ++r)
    {
        CodeOp *pd = bs->pdef[r];
        if (pd == NULL || rset_has(&bs->vpend, r) || rset_intersects(&pd->reads, &bs->vpend) || pd->preads != 0u)
        {
            continue;
        }
        int32_t k_mov = (pd->kind == OP_MOV_R && pd->b < 255u && pd->b != r);
        int32_t k_imm = (pd->kind == OP_MOV_I && pd->imm != 0u);
        if (pd->kind == OP_MOV_U || k_mov || k_imm || opt_pure_cse_eq(pd, pd))
        {
            ctx->pd_out[bs->b][r] = pd;
        }
    }
}

static void dedup_run_block(DedupPassCtx *ctx, size_t b)
{
    DedupBlkState bs;
    memset(&bs, 0, sizeof(bs));
    bs.b = b;
    if (ctx->pd_out != NULL)
    {
        seed_phys_dom_pdef(&ctx->cl, ctx->bwr, ctx->buwr, ctx->idom, ctx->pd_out, b, bs.pdef);
    }
    for (size_t i = ctx->cl.bb_s[b]; i < ctx->cl.bb_e[b]; ++i)
    {
        CodeOp *op = ctx->kc->ops[i];
        if (op->kind == OP_LABEL || dedup_is_self_mov(op))
        {
            continue;
        }
        for (uint32_t r = 0u; r < 255u; ++r)
        {
            if (bs.mwar[r] > 0u)
            {
                bs.mwar[r]--;
            }
        }
        dedup_wide_copy_prop(ctx, &bs, i);
        dedup_mark_mma_war(&bs, op);
        if (dedup_try_fold_op(ctx, &bs, i))
        {
            continue;
        }
        dedup_update_pdef(&bs, op);
    }
    dedup_save_pd_out(ctx, &bs);
}

static int32_t dedup_can_drop_op(const CodeOp *op, uint64_t u_used)
{
    if (dedup_is_self_mov(op) && op->forced_wait == 0u)
    {
        return 1;
    }
    int32_t ur_only = (rset_empty(&op->writes) && !op->pwrites && op->uwrites && !(op->uwrites & u_used));
    int32_t no_fx = (!op->is_store && !op->is_bar && !op->is_branch && !op->is_exit);
    int32_t no_mem = (!op->forced_wait && rset_empty(&op->mem_addr_reads));
    return (ur_only && no_fx && no_mem) ? 1 : 0;
}

static void dedup_clean_dead_ur(KernelCompiler *kc, int32_t *any)
{
    int32_t uchg = 1;
    while (uchg)
    {
        uint64_t u_used = 0ull;
        size_t uw = 0u;
        uchg = 0;
        for (size_t i = 0u; i < kc->op_len; ++i)
        {
            if (!dedup_is_self_mov(kc->ops[i]))
            {
                u_used |= kc->ops[i]->ureads;
            }
        }
        for (size_t i = 0u; i < kc->op_len; ++i)
        {
            CodeOp *op = kc->ops[i];
            if (dedup_is_self_mov(op) && op->forced_wait != 0u)
            {
                op = make_nop_op(kc->a, op->forced_wait, 1u);
                kc->ops[i] = op;
                *any = 1;
            }
            if (dedup_can_drop_op(op, u_used))
            {
                *any = 1;
                uchg = 1;
                continue;
            }
            kc->ops[uw++] = op;
        }
        kc->op_len = uw;
    }
}

static int32_t dedup_run_pass(KernelCompiler *kc, int32_t *any)
{
    DedupPassCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.kc = kc;
    kc_build_live1(kc, &ctx.cl);
    if (ctx.cl.nb > 1u && ctx.cl.nb <= CFG_DOM_MAX)
    {
        dedup_init_dom(&ctx);
    }
    size_t max_dp = (ctx.depth != NULL) ? ctx.cl.nb : 1u;
    for (size_t dp = 1u; dp <= max_dp; ++dp)
    {
        for (size_t b = 0u; b < ctx.cl.nb; ++b)
        {
            if (ctx.depth == NULL || ctx.depth[b] == dp)
            {
                dedup_run_block(&ctx, b);
            }
        }
    }
    int32_t pany = ctx.pany;
    *any |= ctx.any;
    dedup_free_pass(&ctx);
    return pany;
}

static void opt_dedup_phys(KernelCompiler *kc)
{
    if (kc->op_len == 0u)
    {
        return;
    }
    int32_t any = 0;
    for (int32_t pass = 0; pass < 6; ++pass)
    {
        if (!dedup_run_pass(kc, &any))
        {
            break;
        }
    }
    if (any)
    {
        opt_eliminate_dead_writes(kc, kc->opt_mode);
    }
    dedup_clean_dead_ur(kc, &any);
    if (any)
    {
        opt_clean_cfg(kc);
    }
}

#endif
