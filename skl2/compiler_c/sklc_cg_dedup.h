#pragma once

typedef struct DedupPassCtx {
    sk_kcp kc;
    CfgLive cl;
    uint64_t (*dom)[CFG_DOM_W];
    sk_u64p buwr;
    sk_i16p idom;
    sk_u16p depth;
    sk_rsp bwr;
    sk_opp (*pd_out)[256];
    int32_t any, pany;
} DedupPassCtx;
typedef DedupPassCtx *sk_deduppassctx_p;

typedef struct DedupBlkState {
    sk_opp pdef[256];
    RegSet vpend;
    uint8_t mwar[256];
    size_t b;
} DedupBlkState;
typedef const DedupBlkState *sk_cdedupblkstat_p;
typedef DedupBlkState *sk_dedupblkstat_p;

typedef struct DedupPairInfo {
    size_t b, i, mp, we;
    uint32_t rd2, k;
} DedupPairInfo;

static int32_t dedup_is_self_mov(sk_copp op)
{
    return (op->kind == OP_MOV_R && op->a == op->b) ? 1 : 0;
}

static void dedup_init_dom(sk_deduppassctx_p ctx)
{
    size_t nb = ctx->cl.nb;
    ctx->dom = skl2_xcalloc(nb, sizeof *ctx->dom);
    ctx->buwr = skl2_xcalloc(nb, sizeof *ctx->buwr);
    ctx->idom = skl2_xmalloc(nb * sizeof *ctx->idom);
    ctx->depth = skl2_xmalloc(nb * sizeof *ctx->depth);
    ctx->bwr = skl2_xcalloc(nb, sizeof *ctx->bwr);
    ctx->pd_out = skl2_xcalloc(nb, sizeof *ctx->pd_out);
    for (size_t b = 0u; b < nb; ++b)
    {
        for (size_t i = ctx->cl.bb_s[b]; i < ctx->cl.bb_e[b]; ++i)
        {
            sk_copp op = ctx->kc->ops[i];
            ctx->buwr[b] |= op->uwrites;
            if (!dedup_is_self_mov(op))
            {
                RS_OR(ctx->bwr[b], op->writes);
            }
        }
    }
    cfg_compute_idom(&ctx->cl, ctx->dom, ctx->idom, ctx->depth);
}



static int32_t dedup_block_clobbers(sk_ckcp kc, size_t s, size_t e, uint32_t r0, uint32_t w)
{
    for (size_t k = s; k < e; ++k)
    {
        for (uint32_t c = 0u; c < w; ++c)
        {
            if (OP_WR(kc->ops[k], r0 + c))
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
            continue;
        size_t sb = (size_t)ctx->cl.succ[b][q], sb_s = ctx->cl.bb_s[sb],
            sb_e = ctx->cl.bb_e[sb], se = (sb_s + win < sb_e) ? (sb_s + win) : sb_e;
        if (dedup_block_clobbers(ctx->kc, sb_s, se, r0, w))
        {
            return 1;
        }
    }
    return 0;
}

static int32_t dedup_win_hazard(const DedupPassCtx *ctx, size_t b, size_t i, uint32_t rs0, uint32_t w)
{
    sk_copp op = ctx->kc->ops[i];
    size_t win = (op->pipe == PIPE_MMA) ? 20u : 8u, bb_e = ctx->cl.bb_e[b],
        end = (i + win + 1u < bb_e) ? (i + win + 1u) : bb_e;
    if (dedup_block_clobbers(ctx->kc, i + 1u, end, rs0, w))
    {
        return 1;
    }
    return i + win < bb_e ? 0 : dedup_succ_clobbers(ctx, b, rs0, w, win);
}

static uint32_t dedup_wide_src(sk_cdedupblkstat_p bs, uint32_t r0, uint32_t w)
{
    if (r0 + w > 255u || (r0 & (w - 1u)) != 0u)
    {
        return 255u;
    }
    sk_copp pd = bs->pdef[r0];
    return (!pd || pd->kind != OP_MOV_R) ? 255u : pd->b;
}

static int32_t dedup_wide_slot_ok(sk_cdedupblkstat_p bs, sk_copp op, uint32_t r0, uint32_t rs0, uint32_t w)
{
    if (rs0 == r0 || rs0 + w > 255u || (rs0 & (w - 1u)) != 0u)
    {
        return 0;
    }
    int32_t mem_ok = w > 1u || !OP_MRD(op, r0);
    if (!mem_ok)
        mem_ok = op_mem_space(op) >= 2u || op->kind == OP_LDC;
    if (!mem_ok)
        return 0;
    for (uint32_t c = 0u; c < w; ++c)
    {
        sk_copp pc = bs->pdef[r0 + c];
        if (!pc || pc->kind != OP_MOV_R || pc->b != rs0 + c)
            return 0;
        int32_t pend = RS_HAS(bs->vpend, r0 + c) || RS_HAS(bs->vpend, rs0 + c),
            wr = OP_WR(op, r0 + c) || OP_WR(op, rs0 + c);
        if (pend || wr)
            return 0;
    }
    return 1;
}

static int32_t dedup_needs_win(sk_copp op)
{
    int32_t a = op->pipe == PIPE_MMA || op->var_lat || op->is_store,
        b = op->kind == OP_R2UR || !RS_EMP(op->mem_addr_reads);
    return a || b;
}

static void dedup_wide_copy_prop(sk_deduppassctx_p ctx, sk_dedupblkstat_p bs, size_t i)
{
    sk_opp op = ctx->kc->ops[i];
    if (op->is_branch || op->is_exit || op->is_bar)
        return;
    OpGprSlot wsl[6];
    size_t wsn = op_gpr_operands(op, wsl);
    int32_t wchg = 0;
    for (size_t s = 0u; s < wsn; ++s)
    {
        uint32_t w = wsl[s].width;
        if (wsl[s].is_wr || !((w == 1u || w == 2u || w == 4u)))
            continue;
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
        opt_refresh_slots_rw(op, wsl, wsn);
}

static void dedup_mark_mma_war(sk_dedupblkstat_p bs, sk_copp op)
{
    if (op->pipe != PIPE_MMA)
        return;
    uint8_t mw = (op->kind == OP_HMMA) ? 8u : 16u;
    for (uint32_t wi = 0u; wi < 4u; ++wi)
    {
        for (uint64_t m = op->reads.w[wi] | op->writes.w[wi]; m; m &= m - 1u)
        {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m);
            if (r < 255u && bs->mwar[r] < mw)
                bs->mwar[r] = mw;
        }
    }
}


static int32_t dedup_mov_r_eq(sk_cdedupblkstat_p bs, sk_copp op, sk_copp pd)
{
    sk_copp pb = bs->pdef[op->b];
    if (pd && pd->kind == OP_MOV_R && pd->b == op->b)
        return 1;
    if (pb && pb->kind == OP_MOV_R && pb->b == op->a)
        return 1;
    if (pd && pb && !pd->var_lat && !pb->var_lat)
    {
        if (((pd->kind == OP_MOV_I && pb->kind == OP_MOV_I && pd->imm == pb->imm)) || opt_pure_cse_eq(pd, pb))
        {
            return 1;
        }
    }
    return 0;
}

static int32_t dedup_mov_eq(sk_cdedupblkstat_p bs, sk_copp op, sk_copp pd)
{
    if (op->kind == OP_MOV_I && pd && pd->kind == OP_MOV_I && pd->imm == op->imm)
        return 1;
    if (op->kind == OP_MOV_R && op->b < 255u && !RS_HAS(bs->vpend, op->b))
    {
        if (dedup_mov_r_eq(bs, op, pd))
        {
            return 1;
        }
    }
    if (!op->var_lat && pd && !pd->var_lat && !OP_RD(op, op->a))
    {
        return opt_pure_cse_eq(op, pd);
    }
    return 0;
}

static int32_t dedup_try_mov_r(sk_deduppassctx_p ctx, sk_dedupblkstat_p bs, size_t i)
{
    sk_opp op = ctx->kc->ops[i];
    if (op->kind != OP_MOV_R || op->b >= 255u || RS_HAS(bs->vpend, op->b))
    {
        return 0;
    }
    size_t bb_s = ctx->cl.bb_s[bs->b], bb_e = ctx->cl.bb_e[bs->b];
    sk_crsp lout = &ctx->cl.lout[bs->b];
    if (try_fwd_phys_mov(ctx->kc, i, bb_e, lout))
    {
        ctx->pany = 1;
        ctx->any = 1;
        return 1;
    }
    uint32_t rd = op->a, rt = op->b;
    if (!bs->mwar[rt] && try_bwd_phys_mov(ctx->kc, bb_s, i, bb_e, lout))
    {
        bs->pdef[rd] = NULL;
        bs->pdef[rt] = NULL;
        rset_del(&bs->vpend, rd);
        rset_del(&bs->vpend, rt);
        for (uint32_t k = 0u; k < 255u; ++k)
        {
            sk_opp pk = bs->pdef[k];
            if (pk && (OP_RD(pk, rd) || OP_RD(pk, rt)))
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

static void dedup_pair_win_ext(sk_copp so, size_t s, sk_szp we)
{
    if (!((so->pipe == PIPE_MMA || so->var_lat || so->is_store)) && RS_EMP(so->mem_addr_reads))
    {
        return;
    }
    size_t w = s + ((so->pipe == PIPE_MMA) ? 20u : 8u);
    if (w > *we)
        *we = w;
}

static int32_t dedup_pair_scan(sk_deduppassctx_p ctx, DedupPairInfo *pi)
{
    if (dedup_block_clobbers(ctx->kc, pi->i + 1u, pi->mp + 1u, pi->k, 2u))
    {
        return 0;
    }
    int32_t k0 = 0, k1 = 0;
    uint32_t l0 = 0u, l1 = 0u;
    size_t bb_e = ctx->cl.bb_e[pi->b];
    pi->we = 0u;
    for (size_t s = pi->mp + 1u; s < bb_e && !(k0 && k1); ++s)
    {
        uint32_t p0 = l0, p1 = l1;
        sk_opp so = ctx->kc->ops[s];
        if (!opt_ldc64_step(so, pi->rd2, pi->k, 0, &k0, &k1, &l0, &l1))
        {
            return 0;
        }
        if (l0 != p0 || l1 != p1)
            dedup_pair_win_ext(so, s, &pi->we);
    }
    int32_t live0 = k0 || !RS_HAS(ctx->cl.lout[pi->b], pi->rd2),
        live1 = k1 || !RS_HAS(ctx->cl.lout[pi->b], pi->rd2 + 1u);
    return (l0 + l1 > 0u && live0 && live1) ? 1 : 0;
}

static int32_t dedup_pair_commit(sk_deduppassctx_p ctx, const DedupPairInfo *pi)
{
    sk_kcp kc_ = ctx->kc;
    size_t bb_e = ctx->cl.bb_e[pi->b], we_end = (pi->we + 1u < bb_e) ? (pi->we + 1u) : bb_e;
    if (dedup_block_clobbers(kc_, pi->mp + 1u, we_end, pi->k, 2u))
    {
        return 0;
    }
    if (pi->we >= bb_e && dedup_succ_clobbers(ctx, pi->b, pi->k, 2u, 20u))
    {
        return 0;
    }
    int32_t k0 = 0, k1 = 0;
    uint32_t l0 = 0u, l1 = 0u;
    for (size_t s = pi->mp + 1u; s < bb_e && !(k0 && k1); ++s)
    {
        opt_ldc64_step(kc_->ops[s], pi->rd2, pi->k, 1, &k0, &k1, &l0, &l1);
    }
    opt_set_mov(kc_->ops[pi->i], pi->rd2);
    opt_set_mov(kc_->ops[pi->mp], pi->rd2 + 1u);
    ctx->pany = 1;
    ctx->any = 1;
    return 1;
}

static int32_t dedup_pair_match(sk_cdedupblkstat_p bs, sk_copp op, uint32_t k)
{
    const CodeOp *p0 = bs->pdef[k], *p1 = bs->pdef[k + 1u];
    if (!p0 || !p1)
        return 0;
    int32_t m0 = p0->kind == OP_MOV_U && p0->b == op->b, m1 = p1->kind == OP_MOV_U && p1->b == op->b + 1u,
        pend = RS_HAS(bs->vpend, k) || RS_HAS(bs->vpend, k + 1u);
    return (m0 && m1 && !pend) ? 1 : 0;
}

static int32_t dedup_try_mov_u_pair(sk_deduppassctx_p ctx, sk_cdedupblkstat_p bs, size_t i)
{
    sk_copp op = ctx->kc->ops[i];
    int32_t align_ok = op->kind == OP_MOV_U && (op->a & 1u) == 0u && op->a < 254u,
        ur_ok = (op->b & 1u) == 0u && op->b < 62u;
    int32_t dst_ok = !RS_HAS(bs->vpend, op->a + 1u) && bs->mwar[op->a + 1u] == 0u;
    if (!align_ok || !ur_ok || !dst_ok)
        return 0;
    uint32_t rd2 = 0u;
    size_t bb_e = ctx->cl.bb_e[bs->b], mp = find_mov_u_mate(ctx->kc, i, bb_e, op->b, &rd2);
    if (mp >= bb_e || rd2 != op->a)
        return 0;
    for (size_t q = i + 1u; q < mp; ++q)
    {
        if ((ctx->kc->ops[q]->uwrites & (3ull << op->b)) != 0ull)
        {
            return 0;
        }
    }
    DedupPairInfo pi = {bs->b, i, mp, 0u, rd2, 0u};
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

static int32_t dedup_try_cse_fwd(sk_deduppassctx_p ctx, sk_cdedupblkstat_p bs, size_t i)
{
    sk_opp op = ctx->kc->ops[i];
    size_t bb_e = ctx->cl.bb_e[bs->b];
    sk_crsp lout = &ctx->cl.lout[bs->b];
    for (uint32_t k = 0u; k < 255u; ++k)
    {
        sk_copp pk = bs->pdef[k];
        if (k == op->a || !pk || pk->var_lat || RS_HAS(bs->vpend, k))
        {
            continue;
        }
        if (!(op->kind == OP_MOV_I && pk->kind == OP_MOV_I && pk->imm == op->imm) && !opt_pure_cse_eq(op, pk))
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

static int32_t dedup_try_fold_op(sk_deduppassctx_p ctx, sk_dedupblkstat_p bs, size_t i)
{
    sk_opp op = ctx->kc->ops[i];
    int32_t ok1 = op->pred == ISA_PT && !op->forced_wait && !op->is_store && !op->is_bar,
        ok2 = !op->is_branch && !op->is_exit && !op->pwrites && !op->uwrites;
    int32_t ok3 = is_single_gpr_wr(op) && bs->mwar[op->a] == 0u && !RS_HAS(bs->vpend, op->a);
    if (!(ok1 && ok2 && ok3))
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
    int32_t imm_ok = (op->kind == OP_MOV_I && op->imm) || op->kind != OP_MOV_I;
    if (op->var_lat || OP_RD(op, op->a) || !imm_ok)
    {
        return 0;
    }
    if (dedup_try_mov_u_pair(ctx, bs, i))
    {
        return 1;
    }
    return dedup_try_cse_fwd(ctx, bs, i);
}

static void dedup_clobber_gpr(sk_dedupblkstat_p bs, sk_copp op, uint32_t w)
{
    if (w >= 255u)
        return;
    sk_opp pdw = bs->pdef[w];
    int32_t keep_u_or_i = pdw && (pdw->kind == OP_MOV_U || pdw->kind == OP_MOV_I);
    sk_opp pw = (!RS_HAS(bs->vpend, w) && keep_u_or_i) ? pdw : NULL;
    bs->pdef[w] = NULL;
    for (uint32_t k = 0u; k < 255u; ++k)
    {
        sk_opp pk = bs->pdef[k];
        if (pk && OP_RD(pk, w))
        {
            bs->pdef[k] = ((!OP_WR(op, k) && pw && pk->kind == OP_MOV_R && pk->b == w)) ? pw : NULL;
        }
    }
}

static void dedup_clobber_pred_ur(sk_dedupblkstat_p bs, sk_copp op)
{
    if (!op->pwrites && !op->uwrites)
        return;
    for (uint32_t k = 0u; k < 255u; ++k)
    {
        sk_opp pk = bs->pdef[k];
        if (pk && ((pk->preads & op->pwrites) || (pk->ureads & op->uwrites)))
        {
            bs->pdef[k] = NULL;
        }
    }
}

static void dedup_update_pdef(sk_dedupblkstat_p bs, sk_opp op)
{
    if (op->pred == ISA_PT)
    {
        RS_SUB(bs->vpend, op->reads);
        RS_SUB(bs->vpend, op->writes);
    }
    if (op->var_lat)
        RS_OR(bs->vpend, op->writes);
    if (op->kind == OP_BAR_SYNC)
        rset_clear(&bs->vpend);
    dedup_clobber_pred_ur(bs, op);
    for (uint32_t wi = 0u; wi < 4u; ++wi)
    {
        for (uint64_t wm = op->writes.w[wi]; wm; wm &= wm - 1u)
        {
            uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
            dedup_clobber_gpr(bs, op, w);
        }
    }
    int32_t r1 = op->pred == ISA_PT && !op->var_lat && !op->is_store && !op->is_bar,
        r2 = !op->is_branch && !op->is_exit && op->kind != OP_CS2R_GT && op->kind != OP_VOTE_ANY,
        r3 = !op->pwrites && !op->uwrites && is_single_gpr_wr(op) && !OP_RD(op, op->a);
    if (r1 && r2 && r3)
        bs->pdef[op->a] = op;
}

static void dedup_save_pd_out(sk_deduppassctx_p ctx, sk_cdedupblkstat_p bs)
{
    if (!ctx->pd_out)
        return;
    for (uint32_t r = 0u; r < 255u; ++r)
    {
        sk_opp pd = bs->pdef[r];
        if (!pd || RS_HAS(bs->vpend, r) || RS_INT(pd->reads, bs->vpend) || pd->preads)
        {
            continue;
        }
        int32_t k_mov = pd->kind == OP_MOV_R && pd->b < 255u && pd->b != r,
            k_imm = pd->kind == OP_MOV_I && pd->imm;
        if (pd->kind == OP_MOV_U || k_mov || k_imm || opt_pure_cse_eq(pd, pd))
        {
            ctx->pd_out[bs->b][r] = pd;
        }
    }
}

static void dedup_run_block(sk_deduppassctx_p ctx, size_t b)
{
    DedupBlkState bs;
    SK_ZERO(bs);
    bs.b = b;
    if (ctx->pd_out)
        seed_phys_dom_pdef(&ctx->cl, ctx->bwr, ctx->buwr, ctx->idom, ctx->pd_out, b, bs.pdef);
    for (size_t i = ctx->cl.bb_s[b]; i < ctx->cl.bb_e[b]; ++i)
    {
        sk_opp op = ctx->kc->ops[i];
        if (op->kind == OP_LABEL || dedup_is_self_mov(op))
        {
            continue;
        }
        for (uint32_t r = 0u; r < 255u; ++r)
        {
            if (bs.mwar[r] > 0u)
                bs.mwar[r]--;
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

static int32_t dedup_can_drop_op(sk_copp op, uint64_t u_used)
{
    if (dedup_is_self_mov(op) && !op->forced_wait)
    {
        return 1;
    }
    int32_t ur_only = RS_EMP(op->writes) && !op->pwrites && op->uwrites && !(op->uwrites & u_used),
        no_fx = !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit,
        no_mem = !op->forced_wait && RS_EMP(op->mem_addr_reads);
    return (ur_only && no_fx && no_mem) ? 1 : 0;
}

static int32_t dedup_drop_overwritten_ur_bb(sk_kcp kc)
{
    sk_oppp ops_ = kc->ops;
    uint64_t live = ~0ull;
    int32_t hit = 0;
    for (size_t i = kc->op_len; i > 0u; --i) {
        sk_opp op = ops_[i - 1u];
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit) {
            live = ~0ull;
        } else if (dedup_can_drop_op(op, live)) {
            ops_[i - 1u] = NULL;
            hit = 1;
            continue;
        } else if (op->pred == ISA_PT) {
            live &= ~op->uwrites;
        }
        live |= op->ureads;
    }
    if (!hit)
        return 0;
    size_t uw = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        if (ops_[i])
            ops_[uw++] = ops_[i];
    }
    kc->op_len = uw;
    return 1;
}

static void dedup_clean_dead_ur(sk_kcp kc, sk_i32p any)
{
    sk_oppp ops_ = kc->ops;
    int32_t uchg = 1;
    while (uchg)
    {
        *any |= dedup_drop_overwritten_ur_bb(kc);
        uint64_t u_used = 0ull;
        size_t uw = 0u;
        uchg = 0;
        for (size_t i = 0u; i < kc->op_len; ++i)
        {
            if (!dedup_is_self_mov(ops_[i]))
            {
                u_used |= ops_[i]->ureads;
            }
        }
        for (size_t i = 0u; i < kc->op_len; ++i)
        {
            sk_opp op = ops_[i];
            if (dedup_is_self_mov(op) && op->forced_wait)
            {
                op = MKNOP1(kc, op->forced_wait);
                ops_[i] = op;
                *any = 1;
            }
            if (dedup_can_drop_op(op, u_used))
            {
                *any = 1;
                uchg = 1;
                continue;
            }
            ops_[uw++] = op;
        }
        kc->op_len = uw;
    }
}

static int32_t dedup_run_pass(sk_kcp kc, sk_i32p any)
{
    DedupPassCtx ctx;
    SK_ZERO(ctx);
    ctx.kc = kc;
    kc_build_live1(kc, &ctx.cl);
    if (ctx.cl.nb > 1u && ctx.cl.nb <= CFG_DOM_MAX)
        dedup_init_dom(&ctx);
    for (size_t dp = 1u; dp <= ((ctx.depth) ? ctx.cl.nb : 1u); ++dp)
    {
        for (size_t b = 0u; b < ctx.cl.nb; ++b)
        {
            if (!ctx.depth || ctx.depth[b] == dp)
                dedup_run_block(&ctx, b);
        }
    }
    int32_t pany = ctx.pany;
    *any |= ctx.any;
    skl2_xfree((ctx).pd_out);
    skl2_xfree((ctx).bwr);
    skl2_xfree((ctx).buwr);
    skl2_xfree((ctx).depth);
    skl2_xfree((ctx).idom);
    skl2_xfree((ctx).dom);
    cfg_free_liveness(&(ctx).cl);
    return pany;
}

static void opt_dedup_phys(sk_kcp kc)
{
    if (!kc->op_len)
        return;
    int32_t any = 0;
    for (int32_t pass = 0; pass < 6; ++pass)
    {
        if (!dedup_run_pass(kc, &any))
        {
            break;
        }
    }
    if (any)
        opt_eliminate_dead_writes(kc, kc->opt_mode);
    dedup_clean_dead_ur(kc, &any);
    if (any)
        opt_clean_cfg(kc);
}

