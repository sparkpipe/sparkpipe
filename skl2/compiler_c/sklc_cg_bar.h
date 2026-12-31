#pragma once


static int32_t blk_has_tail_bar_sync(sk_ckcp kc, const OpCfg *g, size_t sb)
{
    for (size_t i = g->blk_s[sb]; i < g->blk_e[sb]; ++i) {
        if (kc->ops[i]->kind == OP_BAR_SYNC || kc->ops[i]->kind == OP_UCGABAR_WAIT)
            return 1;
    }
    return 0;
}

static int32_t pred_diamond_has_tail_bar(sk_ckcp kc, const OpCfg *g, size_t m)
{
    for (size_t p = 0u; p < g->nb; ++p) {
        int32_t s0 = g->succ[p][0], s1 = g->succ[p][1], sb = -1;
        if (s0 == (int32_t)m)
            sb = s1;
        else if (s1 == (int32_t)m)
            sb = s0;
        if (sb >= 0 && g->succ[sb][0] == (int32_t)m && g->succ[sb][1] < 0
            && blk_has_tail_bar_sync(kc, g, (size_t)sb))
            return 1;
    }
    return 0;
}

static int32_t is_tail_bar_latch(sk_ckcp kc, const OpCfg *g, size_t lj)
{
    int32_t back0 = g->succ[lj][0] >= 0 && g->succ[lj][0] <= (int32_t)lj,
        back1 = g->succ[lj][1] >= 0 && g->succ[lj][1] <= (int32_t)lj;
    if ((!back0 && !back1) || blk_has_flagged_smem_op(kc, g, lj))
        return 0;
    for (size_t m = 0u; m < g->nb; ++m) {
        int32_t feeds_lj = m == lj || (g->succ[m][0] == (int32_t)lj && g->succ[m][1] < 0);
        if (!feeds_lj || (m != lj && blk_has_flagged_smem_op(kc, g, m)))
            continue;
        if (pred_diamond_has_tail_bar(kc, g, m))
            return 1;
    }
    return 0;
}

