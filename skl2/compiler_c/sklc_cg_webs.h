#ifndef SKLC_CG_WEBS_H
#define SKLC_CG_WEBS_H

#include <stdint.h>
#include <string.h>

typedef struct CompactWebsArgs {
    uint8_t tw;
    int32_t allow_sub;
    int32_t untangle_q;
    int32_t by_deg;
    uint32_t coal_arg;
} CompactWebsArgs;

typedef struct WebWarAct {
    uint32_t id;
    uint8_t is_w;
    uint8_t rem;
} WebWarAct;

typedef struct WebCompactCtx {
    KernelCompiler *kc;
    CompactWebsArgs args;
    uint32_t mask_u;
    uint32_t coal_lim;
    uint32_t old_lim;
    uint8_t used[256];
    uint8_t pin[256];
    uint8_t quad[256];
    uint8_t pair[256];
    uint8_t elig[256];
    OpSlotRec *sr;
    CfgLive cl;
    uint8_t *dead_pre;
    int32_t any_dvl;
    size_t uf_n;
    uint32_t *uf_p;
    uint8_t *uf_r;
    uint8_t *uf_wide;
    uint32_t (*ent_uf)[256];
    uint32_t (*exit_uf)[256];
    uint32_t (*slot_uf)[6];
    uint8_t (*slot_off)[6];
    uint32_t *uf_web;
    uint32_t nw;
    uint8_t *w_orig;
    uint8_t *orig_r;
    uint8_t sh;
    uint8_t step_l;
    uint8_t lmask;
    uint8_t war_wd;
    size_t words;
    size_t pwords;
    int32_t tp;
    uint64_t *wif;
    uint64_t *wlive;
    uint64_t *wpend;
    uint64_t *wpin_in;
    RegSet *fif;
    RegSet *pin_in;
    RegSet pend;
    int32_t (*cp_peer)[32];
    uint32_t *c_par;
    uint32_t *ord;
    int16_t *wcol;
    int32_t chg;
    int32_t abort_col;
    int32_t bwd_msc;
    uint32_t bwd_msw;
    int32_t bwd_rd_hz;
} WebCompactCtx;

static int32_t web_slot_eligible(const WebCompactCtx *ctx, uint32_t r) {
    uint8_t tw = ctx->args.tw;
    if (unit_pinned(ctx->pin, r, tw)) {
        return 0;
    }
    if (tw == 4u)
        return ctx->quad[r] != 0u;
    if (tw == 2u) {
        int32_t has_pair = (ctx->pair[r] != 0u);
        int32_t uq_quad = (ctx->args.untangle_q != 0 && ctx->quad[r & ~3u] != 0u);
        int32_t allow_q = (ctx->args.allow_sub > 1 || ctx->args.untangle_q != 0);
        int32_t ok_q = (allow_q || ctx->quad[r & ~3u] == 0u);
        return (has_pair || uq_quad) && ok_q;
    }
    int32_t is_used = (ctx->used[r] != 0u);
    int32_t no_wide = (ctx->quad[r & ~3u] == 0u && ctx->pair[r & ~1u] == 0u);
    return is_used && (ctx->args.allow_sub > 1 || no_wide);
}

static int32_t web_mark_elig(WebCompactCtx *ctx) {
    int32_t any_el = 0;
    uint32_t tw = ctx->args.tw;
    for (uint32_t r = 0u; r + tw <= 255u; r += tw) {
        if (web_slot_eligible(ctx, r)) {
            ctx->elig[r] = 1u;
            any_el = 1;
        }
    }
    return any_el;
}

static void web_mark_dead_op(WebCompactCtx *ctx, size_t i, RegSet *live) {
    CodeOp *op = ctx->kc->ops[i];
    if (op->kind == OP_MOV_R && op->a == op->b)
        return;
    int32_t has_wr = !rset_empty(&op->writes);
    int32_t hit_wr = has_wr && rset_intersects(&op->writes, live);
    if (op->var_lat && has_wr && !hit_wr) {
        ctx->dead_pre[i] |= 2u;
        ctx->any_dvl = 1;
    }
    RegSet lpre = *live;
    if (op->pred == ISA_PT) {
        rset_sub(&lpre, &op->writes);
    }
    rset_or(&lpre, &op->reads);
    if (ctx->args.tw > 1u && hit_wr && op->a < 255u) {
        if (!unit_in_rset(&lpre, op->a & ctx->mask_u, ctx->args.tw)) {
            ctx->dead_pre[i] |= 1u;
        }
    }
    *live = lpre;
}

static void web_mark_dead_pre(WebCompactCtx *ctx) {
    for (size_t b = 0u; b < ctx->cl.nb; ++b) {
        RegSet live = ctx->cl.lout[b];
        for (size_t ri = ctx->cl.bb_e[b]; ri > ctx->cl.bb_s[b]; --ri) {
            web_mark_dead_op(ctx, ri - 1u, &live);
        }
    }
}

static void web_uf_init(WebCompactCtx *ctx) {
    uint8_t tw = ctx->args.tw;
    size_t n_ent = 0u;
    for (size_t b = 0u; b < ctx->cl.nb; ++b) {
        for (uint32_t r = 0u; r < 255u; r += tw) {
            if (ctx->elig[r] && unit_in_rset(&ctx->cl.lin[b], r, tw)) {
                n_ent++;
            }
        }
    }
    size_t max_uf = 1u + n_ent + (ctx->kc->op_len << 4u);
    size_t nbz = ctx->cl.nb > 0u ? ctx->cl.nb : 1u;
    ctx->uf_n = 0u;
    ctx->uf_p = (uint32_t *)skl2_xmalloc(max_uf * sizeof(*ctx->uf_p));
    ctx->ent_uf = (uint32_t (*)[256])skl2_xcalloc(nbz, sizeof(*ctx->ent_uf));
    ctx->exit_uf = (uint32_t (*)[256])skl2_xcalloc(nbz, sizeof(*ctx->exit_uf));
    ctx->slot_uf = (uint32_t (*)[6])skl2_xcalloc(ctx->kc->op_len, sizeof(*ctx->slot_uf));
    ctx->uf_r = (uint8_t *)skl2_xmalloc(max_uf * sizeof(*ctx->uf_r));
    ctx->uf_wide = (uint8_t *)skl2_xcalloc(max_uf, 1u);
    ctx->slot_off = (uint8_t (*)[6])skl2_xcalloc(ctx->kc->op_len, sizeof(*ctx->slot_off));
    for (size_t b = 0u; b < ctx->cl.nb; ++b) {
        for (uint32_t r = 0u; r < 255u; r += tw) {
            if (ctx->elig[r] && unit_in_rset(&ctx->cl.lin[b], r, tw)) {
                ctx->ent_uf[b][r] = uf_new(&ctx->uf_n, ctx->uf_p, ctx->uf_r, r);
            }
        }
    }
}

static void web_uf_read(WebCompactCtx *ctx, size_t i, uint8_t k, uint32_t *cur) {
    const OpSlotRec *s = &ctx->sr[i];
    if (s->wr[k] || s->r[k] >= 255u)
        return;
    uint8_t tw = ctx->args.tw;
    uint32_t r = s->r[k];
    if (s->w[k] <= tw) {
        uint32_t ub = r & ctx->mask_u;
        if (!ctx->elig[ub])
            return;
        if (!cur[ub]) {
            cur[ub] = uf_new(&ctx->uf_n, ctx->uf_p, ctx->uf_r, ub);
        }
        ctx->slot_uf[i][k] = cur[ub];
        ctx->slot_off[i][k] = (uint8_t)(r - ub);
        return;
    }
    for (uint8_t off = 0u; off < s->w[k] && r + off < 255u; off += tw) {
        uint32_t wub = (r + off) & ctx->mask_u;
        if (!ctx->elig[wub])
            continue;
        if (!cur[wub]) {
            cur[wub] = uf_new(&ctx->uf_n, ctx->uf_p, ctx->uf_r, wub);
        }
        ctx->uf_wide[cur[wub]] = 1u;
    }
}

static void web_uf_write(WebCompactCtx *ctx, size_t i, uint8_t k, uint32_t *cur) {
    const OpSlotRec *s = &ctx->sr[i];
    CodeOp *op = ctx->kc->ops[i];
    if (!s->wr[k] || s->r[k] >= 255u)
        return;
    uint8_t tw = ctx->args.tw;
    uint32_t r = s->r[k];
    if (s->w[k] <= tw) {
        uint32_t ub = r & ctx->mask_u;
        if (!ctx->elig[ub])
            return;
        uint32_t u = uf_new(&ctx->uf_n, ctx->uf_p, ctx->uf_r, ub);
        int32_t full_kill = (op->pred == ISA_PT && s->w[k] == tw);
        int32_t dead_kill = ((ctx->dead_pre[i] & 1u) != 0u);
        if (!full_kill && !dead_kill && cur[ub]) {
            uf_union(ctx->uf_p, u, cur[ub]);
        }
        cur[ub] = u;
        ctx->slot_uf[i][k] = u;
        ctx->slot_off[i][k] = (uint8_t)(r - ub);
        return;
    }
    for (uint8_t off = 0u; off < s->w[k] && r + off < 255u; off += tw) {
        uint32_t wub = (r + off) & ctx->mask_u;
        if (!ctx->elig[wub])
            continue;
        uint32_t u = uf_new(&ctx->uf_n, ctx->uf_p, ctx->uf_r, wub);
        ctx->uf_wide[u] = 1u;
        if (op->pred != ISA_PT && cur[wub]) {
            uf_union(ctx->uf_p, u, cur[wub]);
        }
        cur[wub] = u;
    }
}

static void web_uf_link_succ(WebCompactCtx *ctx, size_t b, const uint32_t *cur) {
    uint8_t tw = ctx->args.tw;
    for (uint32_t r = 0u; r < 255u; r += tw) {
        if (ctx->elig[r] && unit_in_rset(&ctx->cl.lout[b], r, tw)) {
            ctx->exit_uf[b][r] = cur[r];
        }
    }
    for (int32_t m = 0; m < 2; ++m) {
        int32_t succ = ctx->cl.succ[b][m];
        if (succ < 0)
            continue;
        for (uint32_t r = 0u; r < 255u; r += tw) {
            uint32_t eu = ctx->ent_uf[succ][r];
            if (eu && cur[r]) {
                uf_union(ctx->uf_p, cur[r], eu);
            }
        }
    }
}

static void web_uf_build(WebCompactCtx *ctx) {
    uint8_t tw = ctx->args.tw;
    for (size_t b = 0u; b < ctx->cl.nb; ++b) {
        uint32_t cur[256] = {0};
        for (uint32_t r = 0u; r < 255u; r += tw) {
            cur[r] = ctx->ent_uf[b][r];
        }
        for (size_t i = ctx->cl.bb_s[b]; i < ctx->cl.bb_e[b]; ++i) {
            CodeOp *op = ctx->kc->ops[i];
            if (op->kind == OP_MOV_R && op->a == op->b)
                continue;
            uint8_t sn = ctx->sr[i].n;
            for (uint8_t k = 0u; k < sn; ++k) {
                web_uf_read(ctx, i, k, cur);
            }
            for (uint8_t k = 0u; k < sn; ++k) {
                web_uf_write(ctx, i, k, cur);
            }
        }
        web_uf_link_succ(ctx, b, cur);
    }
}

static uint32_t web_assign_ids(WebCompactCtx *ctx) {
    ctx->uf_web = (uint32_t *)skl2_xmalloc((ctx->uf_n + 1u) * sizeof(*ctx->uf_web));
    memset(ctx->uf_web, 0xFF, (ctx->uf_n + 1u) * sizeof(*ctx->uf_web));
    for (size_t u = 1u; u <= ctx->uf_n; ++u) {
        if (ctx->uf_wide[u]) {
            ctx->uf_wide[uf_find(ctx->uf_p, (uint32_t)u)] = 1u;
        }
    }
    uint32_t nw = 0u;
    for (size_t u = 1u; u <= ctx->uf_n; ++u) {
        uint32_t rt = uf_find(ctx->uf_p, (uint32_t)u);
        if (!ctx->uf_wide[rt] && ctx->uf_web[rt] == ~0u) {
            ctx->uf_web[rt] = nw++;
        }
    }
    skl2_xfree(ctx->uf_wide);
    ctx->uf_wide = NULL;
    ctx->nw = nw;
    return nw;
}

static void web_map_slots(WebCompactCtx *ctx) {
    uint32_t nw = ctx->nw;
    ctx->w_orig = (uint8_t *)skl2_xmalloc(nw * sizeof(*ctx->w_orig));
    ctx->orig_r = (uint8_t *)skl2_xmalloc(nw * sizeof(*ctx->orig_r));
    for (size_t u = 1u; u <= ctx->uf_n; ++u) {
        if (ctx->uf_p[u] == u && ctx->uf_web[u] != ~0u) {
            ctx->w_orig[ctx->uf_web[u]] = ctx->uf_r[u];
        }
    }
    memcpy(ctx->orig_r, ctx->w_orig, nw);
    for (size_t i = 0u; i < ctx->kc->op_len; ++i) {
        for (uint8_t k = 0u; k < ctx->sr[i].n; ++k) {
            if (!ctx->slot_uf[i][k])
                continue;
            uint32_t wb = ctx->uf_web[uf_find(ctx->uf_p, ctx->slot_uf[i][k])];
            ctx->slot_uf[i][k] = wb == ~0u ? 0u : wb + 1u;
        }
    }
}

static void web_init_interf(WebCompactCtx *ctx) {
    uint8_t tw = ctx->args.tw;
    uint8_t sh = 0u;
    if (ctx->args.allow_sub > 1) {
        sh = tw == 4u ? 2u : 0u;
        if (tw == 2u) {
            sh = 1u;
        }
    }
    ctx->sh = sh;
    ctx->step_l = (uint8_t)(1u << sh);
    ctx->lmask = (uint8_t)(ctx->step_l - 1u);
    ctx->words = (ctx->nw + 63u) >> 6u;
    ctx->pwords = (size_t)ctx->step_l * ctx->words;
    size_t nbz = ctx->cl.nb > 0u ? ctx->cl.nb : 1u;
    ctx->tp = (ctx->args.allow_sub != 0 || ctx->any_dvl != 0);
    ctx->wif = (uint64_t *)skl2_xcalloc(ctx->nw * ctx->words, sizeof(uint64_t));
    ctx->wlive = (uint64_t *)skl2_xmalloc(ctx->pwords * sizeof(uint64_t));
    ctx->wpend = (uint64_t *)skl2_xcalloc(ctx->pwords, sizeof(uint64_t));
    ctx->wpin_in = ctx->tp ? (uint64_t *)skl2_xcalloc(nbz * ctx->pwords, sizeof(uint64_t)) : NULL;
    ctx->fif = (RegSet *)skl2_xcalloc(ctx->nw, sizeof(RegSet));
    ctx->pin_in = ctx->tp ? (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet)) : NULL;
    if (ctx->tp) {
        build_pend_in(ctx->kc, &ctx->cl, ctx->sr, (const uint32_t (*)[6])ctx->slot_uf,
            (const uint8_t (*)[6])ctx->slot_off, ctx->step_l, ctx->sh, !ctx->args.allow_sub,
            ctx->dead_pre, ctx->words, ctx->pin_in, ctx->wpin_in);
    }
    ctx->cp_peer = (int32_t (*)[32])skl2_xmalloc(ctx->nw * sizeof(*ctx->cp_peer));
    memset(ctx->cp_peer, 0xFF, ctx->nw * sizeof(*ctx->cp_peer));
}

static void web_war_wlane_pend(WebCompactCtx *ctx, uint32_t w, uint8_t off) {
    size_t words = ctx->words;
    rset_or_lane(&ctx->fif[w], &ctx->pend, ctx->step_l, off);
    const uint64_t *wpo = &ctx->wpend[(size_t)off * words];
    for (size_t wi = 0u; wi < words; ++wi) {
        for (uint64_t m = wpo[wi]; m != 0u; m &= m - 1u) {
            uint32_t lw = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m);
            if (ctx->w_orig[lw] != ctx->w_orig[w]) {
                ctx->wif[w * words + (lw >> 6u)] |= (1ull << (lw & 63u));
            }
        }
    }
}

static void web_war_wlane(WebCompactCtx *ctx, uint32_t w, uint8_t off, const WebWarAct *act, size_t na) {
    if (ctx->tp) {
        web_war_wlane_pend(ctx, w, off);
    }
    for (size_t j = 0u; j < na; ++j) {
        if ((act[j].id & ctx->lmask) != off) {
            continue;
        }
        if (act[j].is_w) {
            uint32_t aw = act[j].id >> ctx->sh;
            if (ctx->w_orig[aw] != ctx->w_orig[w]) {
                ctx->wif[w * ctx->words + (aw >> 6u)] |= (1ull << (aw & 63u));
            }
        } else {
            rset_add(&ctx->fif[w], act[j].id);
        }
    }
}

static void web_war_flane(WebCompactCtx *ctx, uint32_t f, uint8_t off, const WebWarAct *act, size_t na) {
    for (size_t j = 0u; j < na; ++j) {
        if (act[j].is_w && (act[j].id & ctx->lmask) == off) {
            rset_add(&ctx->fif[act[j].id >> ctx->sh], f);
        }
    }
    if (!ctx->tp)
        return;
    size_t words = ctx->words;
    const uint64_t *wpo = &ctx->wpend[(size_t)off * words];
    for (size_t wi = 0u; wi < words; ++wi) {
        for (uint64_t m = wpo[wi]; m != 0u; m &= m - 1u) {
            rset_add(&ctx->fif[(wi << 6u) + (uint32_t)__builtin_ctzll(m)], f);
        }
    }
}

static void web_war_push_slot(const WebCompactCtx *ctx, size_t i, uint8_t k, WebWarAct *act, size_t *na) {
    const OpSlotRec *s = &ctx->sr[i];
    if (ctx->slot_uf[i][k]) {
        uint8_t uw = ctx->sh ? s->w[k] : 1u;
        uint32_t bw = (ctx->slot_uf[i][k] - 1u) << ctx->sh;
        for (uint8_t u = 0u; u < uw && *na < 512u; ++u) {
            act[(*na)++] = (WebWarAct){ bw + ((ctx->slot_off[i][k] + u) & ctx->lmask), 1u, ctx->war_wd };
        }
        return;
    }
    for (uint8_t u = 0u; u < s->w[k] && *na < 512u; ++u) {
        act[(*na)++] = (WebWarAct){ (uint32_t)s->r[k] + u, 0u, ctx->war_wd };
    }
}

static void web_war_add_reads(WebCompactCtx *ctx, size_t i, WebWarAct *act, size_t *na) {
    CodeOp *op = ctx->kc->ops[i];
    const OpSlotRec *s = &ctx->sr[i];
    if (!op->var_lat && op->pipe != PIPE_MMA && rset_empty(&op->mem_addr_reads)) {
        return;
    }
    uint8_t wd = 6u;
    if (op->pipe == PIPE_MMA) {
        int32_t short_m = (!ctx->args.allow_sub && ctx->args.tw < 4u);
        wd = (short_m || op->kind == OP_HMMA) ? 10u : 18u;
    }
    ctx->war_wd = wd;
    int32_t ao = !(op->var_lat || op->pipe == PIPE_MMA);
    for (uint8_t k = 0u; k < s->n; ++k) {
        if (s->wr[k] || s->r[k] >= 255u || (ao && !rset_has(&op->mem_addr_reads, s->r[k]))) {
            continue;
        }
        web_war_push_slot(ctx, i, k, act, na);
    }
}

static void web_fwd_op_writes(WebCompactCtx *ctx, size_t i, const WebWarAct *act, size_t na) {
    const OpSlotRec *s = &ctx->sr[i];
    for (uint8_t k = 0u; k < s->n; ++k) {
        if (!s->wr[k] || s->r[k] >= 255u)
            continue;
        if (ctx->slot_uf[i][k]) {
            uint32_t w = ctx->slot_uf[i][k] - 1u;
            uint8_t uw = ctx->sh ? s->w[k] : 1u;
            for (uint8_t u = 0u; u < uw; ++u) {
                web_war_wlane(ctx, w, (uint8_t)((ctx->slot_off[i][k] + u) & ctx->lmask), act, na);
            }
        } else {
            for (uint8_t u = 0u; u < s->w[k]; ++u) {
                uint32_t f = (uint32_t)s->r[k] + u;
                web_war_flane(ctx, f, (uint8_t)(f & ctx->lmask), act, na);
            }
        }
    }
}

static void web_fwd_block(WebCompactCtx *ctx, size_t b) {
    WebWarAct act[512];
    size_t na = 0u;
    rset_clear(&ctx->pend);
    if (ctx->tp) {
        ctx->pend = ctx->pin_in[b];
        memcpy(ctx->wpend, &ctx->wpin_in[b * ctx->pwords], ctx->pwords * sizeof(uint64_t));
    }
    for (size_t i = ctx->cl.bb_s[b]; i < ctx->cl.bb_e[b]; ++i) {
        CodeOp *op = ctx->kc->ops[i];
        int32_t skip_mv = (op->kind == OP_MOV_R && op->a == op->b && op->pred == ISA_PT);
        if (op->kind == OP_LABEL || skip_mv)
            continue;
        web_fwd_op_writes(ctx, i, act, na);
        size_t wa = 0u;
        for (size_t j = 0u; j < na; ++j) {
            if (--act[j].rem > 0u) {
                act[wa++] = act[j];
            }
        }
        na = wa;
        web_war_add_reads(ctx, i, act, &na);
        if (ctx->tp) {
            pend_step_op(op, &ctx->sr[i], ctx->slot_uf[i], ctx->slot_off[i], ctx->step_l, ctx->sh,
                !ctx->args.allow_sub, (uint8_t)(ctx->dead_pre[i] & 2u), &ctx->pend, ctx->wpend, ctx->words);
        }
    }
}

static void web_bwd_init_live(WebCompactCtx *ctx, size_t b, RegSet *flive) {
    *flive = ctx->cl.lout[b];
    memset(ctx->wlive, 0, ctx->pwords * sizeof(uint64_t));
    uint8_t tw = ctx->args.tw;
    for (uint32_t r = 0u; r < 255u; r += tw) {
        if (!ctx->elig[r] || !ctx->exit_uf[b][r])
            continue;
        uint32_t wb = ctx->uf_web[uf_find(ctx->uf_p, ctx->exit_uf[b][r])];
        if (wb == ~0u)
            continue;
        for (uint8_t u = 0u; u < tw; ++u) {
            if (rset_has(flive, r + u)) {
                rset_del(flive, r + u);
                ctx->wlive[(size_t)(u & ctx->lmask) * ctx->words + (wb >> 6u)] |= (1ull << (wb & 63u));
            }
        }
    }
}

static void web_bwd_wop_rk(WebCompactCtx *ctx, size_t i, uint8_t rk, uint8_t off, uint32_t w) {
    const OpSlotRec *s = &ctx->sr[i];
    uint64_t *dw = &ctx->wif[w * ctx->words];
    for (uint8_t ru = 0u; ru < s->w[rk]; ++ru) {
        if (ctx->slot_uf[i][rk]) {
            if (((ctx->slot_off[i][rk] + ru) & ctx->lmask) == off) {
                uint32_t rw = ctx->slot_uf[i][rk] - 1u;
                dw[rw >> 6u] |= (1ull << (rw & 63u));
            }
        } else if (((s->r[rk] + ru) & ctx->lmask) == off) {
            rset_add(&ctx->fif[w], (uint32_t)s->r[rk] + ru);
        }
    }
}

static void web_bwd_wop_hz(WebCompactCtx *ctx, size_t i, uint8_t k, uint8_t off) {
    const OpSlotRec *s = &ctx->sr[i];
    uint32_t w = ctx->slot_uf[i][k] - 1u;
    for (uint8_t rk = 0u; rk < s->n; ++rk) {
        int32_t is_hz = s->wr[rk] ? (rk != k) : ctx->bwd_rd_hz;
        if (s->r[rk] < 255u && is_hz) {
            web_bwd_wop_rk(ctx, i, rk, off, w);
        }
    }
}

static void web_bwd_wslot(WebCompactCtx *ctx, size_t i, uint8_t k, const RegSet *flive) {
    const OpSlotRec *s = &ctx->sr[i];
    uint32_t w = ctx->slot_uf[i][k] - 1u;
    uint64_t *dw = &ctx->wif[w * ctx->words];
    uint32_t msw = ctx->bwd_msw;
    for (uint8_t u = 0u; u < (ctx->sh ? s->w[k] : 1u); ++u) {
        uint8_t off = (uint8_t)((ctx->slot_off[i][k] + u) & ctx->lmask);
        rset_or_lane(&ctx->fif[w], flive, ctx->step_l, off);
        const uint64_t *wlo = &ctx->wlive[(size_t)off * ctx->words];
        uint64_t msw_k = ctx->bwd_msc ? (dw[msw >> 6u] & (1ull << (msw & 63u))) : 0u;
        for (size_t wi = 0u; wi < ctx->words; ++wi) {
            dw[wi] |= wlo[wi];
        }
        if (ctx->bwd_msc) {
            dw[msw >> 6u] = (dw[msw >> 6u] & ~(1ull << (msw & 63u))) | msw_k;
        }
        web_bwd_wop_hz(ctx, i, k, off);
    }
}

static void web_bwd_fslot_hz(WebCompactCtx *ctx, size_t i, uint8_t k, uint32_t f, uint8_t off) {
    const OpSlotRec *s = &ctx->sr[i];
    for (uint8_t rk = 0u; rk < s->n; ++rk) {
        int32_t is_hz = s->wr[rk] ? (rk != k) : ctx->bwd_rd_hz;
        if (!ctx->slot_uf[i][rk] || !is_hz)
            continue;
        for (uint8_t ru = 0u; ru < s->w[rk]; ++ru) {
            if (((ctx->slot_off[i][rk] + ru) & ctx->lmask) == off) {
                rset_add(&ctx->fif[ctx->slot_uf[i][rk] - 1u], f);
            }
        }
    }
}

static void web_bwd_fslot(WebCompactCtx *ctx, size_t i, uint8_t k) {
    const OpSlotRec *s = &ctx->sr[i];
    for (uint8_t u = 0u; u < s->w[k]; ++u) {
        uint32_t f = (uint32_t)s->r[k] + u;
        uint8_t off = (uint8_t)(f & ctx->lmask);
        const uint64_t *wlo = &ctx->wlive[(size_t)off * ctx->words];
        for (size_t wi = 0u; wi < ctx->words; ++wi) {
            for (uint64_t m = wlo[wi]; m != 0u; m &= m - 1u) {
                rset_add(&ctx->fif[(wi << 6u) + (uint32_t)__builtin_ctzll(m)], f);
            }
        }
        web_bwd_fslot_hz(ctx, i, k, f, off);
    }
}

static void web_bwd_kill_wslot(WebCompactCtx *ctx, size_t i, uint8_t k) {
    CodeOp *op = ctx->kc->ops[i];
    const OpSlotRec *s = &ctx->sr[i];
    uint32_t w = ctx->slot_uf[i][k] - 1u;
    uint32_t wi = w >> 6u;
    uint64_t mask = ~(1ull << (w & 63u));
    if (op->pred == ISA_PT && (ctx->sh || s->w[k] == ctx->args.tw)) {
        uint8_t uw = ctx->sh ? s->w[k] : 1u;
        for (uint8_t u = 0u; u < uw; ++u) {
            ctx->wlive[(size_t)((ctx->slot_off[i][k] + u) & ctx->lmask) * ctx->words + wi] &= mask;
        }
    }
    if ((ctx->dead_pre[i] & 1u) != 0u) {
        for (uint8_t u = 0u; u < ctx->step_l; ++u) {
            ctx->wlive[(size_t)u * ctx->words + wi] &= mask;
        }
    }
}

static void web_bwd_kill_slots(WebCompactCtx *ctx, size_t i, RegSet *flive) {
    CodeOp *op = ctx->kc->ops[i];
    const OpSlotRec *s = &ctx->sr[i];
    for (uint8_t k = 0u; k < s->n; ++k) {
        if (!s->wr[k] || s->r[k] >= 255u)
            continue;
        if (ctx->slot_uf[i][k]) {
            web_bwd_kill_wslot(ctx, i, k);
        } else if (op->pred == ISA_PT) {
            for (uint8_t u = 0u; u < s->w[k]; ++u) {
                rset_del(flive, (uint32_t)s->r[k] + u);
            }
        }
    }
}

static void web_bwd_gen_slots(WebCompactCtx *ctx, size_t i, RegSet *flive) {
    const OpSlotRec *s = &ctx->sr[i];
    for (uint8_t k = 0u; k < s->n; ++k) {
        if (s->wr[k] || s->r[k] >= 255u)
            continue;
        if (ctx->slot_uf[i][k]) {
            uint32_t w = ctx->slot_uf[i][k] - 1u;
            uint32_t wi = w >> 6u;
            uint64_t bit = 1ull << (w & 63u);
            uint8_t uw = ctx->sh ? s->w[k] : 1u;
            for (uint8_t u = 0u; u < uw; ++u) {
                ctx->wlive[(size_t)((ctx->slot_off[i][k] + u) & ctx->lmask) * ctx->words + wi] |= bit;
            }
        } else {
            for (uint8_t u = 0u; u < s->w[k]; ++u) {
                rset_add(flive, (uint32_t)s->r[k] + u);
            }
        }
    }
}

static void web_bwd_setup_op(WebCompactCtx *ctx, size_t b, size_t i) {
    CodeOp *op = ctx->kc->ops[i];
    const OpSlotRec *s = &ctx->sr[i];
    int32_t msc = 0;
    if (s->n == 2u) {
        if (ctx->sh) {
            int32_t mv = (op->kind == OP_MOV_R && op->pred == ISA_PT);
            int32_t ok_u = (ctx->slot_uf[i][0] && ctx->slot_uf[i][1]);
            msc = mv && ok_u && (ctx->slot_off[i][0] == ctx->slot_off[i][1]);
        } else {
            msc = is_unit_mov_copy(ctx->kc, ctx->cl.bb_s[b], ctx->cl.bb_e[b], i, ctx->args.tw,
                ctx->dead_pre, (const uint32_t (*)[6])ctx->slot_uf, (const uint8_t (*)[6])ctx->slot_off);
        }
    }
    ctx->bwd_msc = msc;
    ctx->bwd_msw = msc ? ctx->slot_uf[i][1] - 1u : 0u;
    uint32_t mdw = msc ? ctx->slot_uf[i][0] - 1u : 0u;
    if (msc && mdw != ctx->bwd_msw) {
        cp_add_peer(ctx->cp_peer, mdw, ctx->bwd_msw);
        cp_add_peer(ctx->cp_peer, ctx->bwd_msw, mdw);
    }
    int32_t mma_sub = (ctx->args.allow_sub && op->pipe == PIPE_MMA);
    ctx->bwd_rd_hz = (op->var_lat || mma_sub || !rset_empty(&op->mem_addr_reads));
}

static void web_bwd_block(WebCompactCtx *ctx, size_t b) {
    RegSet flive;
    web_bwd_init_live(ctx, b, &flive);
    for (size_t ri = ctx->cl.bb_e[b]; ri > ctx->cl.bb_s[b]; --ri) {
        size_t i = ri - 1u;
        CodeOp *op = ctx->kc->ops[i];
        const OpSlotRec *s = &ctx->sr[i];
        if (op->kind == OP_MOV_R && op->a == op->b)
            continue;
        web_bwd_setup_op(ctx, b, i);
        for (uint8_t k = 0u; k < s->n; ++k) {
            if (!s->wr[k] || s->r[k] >= 255u)
                continue;
            if (ctx->slot_uf[i][k]) {
                web_bwd_wslot(ctx, i, k, &flive);
            } else {
                web_bwd_fslot(ctx, i, k);
            }
        }
        web_bwd_kill_slots(ctx, i, &flive);
        web_bwd_gen_slots(ctx, i, &flive);
    }
}

static void web_sort_order(WebCompactCtx *ctx) {
    uint32_t nw = ctx->nw;
    uint32_t cnt_r[256] = {0};
    uint32_t off_r[256] = {0};
    ctx->ord = (uint32_t *)skl2_xmalloc(nw * sizeof(*ctx->ord));
    uint8_t *w_key = (uint8_t *)skl2_xmalloc(nw);
    for (uint32_t w = 0u; w < nw; ++w) {
        if (ctx->args.by_deg == 0) {
            w_key[w] = ctx->w_orig[w];
        } else if (ctx->args.by_deg == 2) {
            w_key[w] = (uint8_t)(255u - ctx->w_orig[w]);
        } else {
            uint32_t d = 0u;
            for (int32_t k = 0; k < 4; ++k) {
                d += (uint32_t)__builtin_popcountll(ctx->fif[w].w[k]);
            }
            for (size_t wi = 0u; wi < ctx->words; ++wi) {
                d += (uint32_t)__builtin_popcountll(ctx->wif[w * ctx->words + wi]) * ctx->args.tw;
            }
            w_key[w] = (uint8_t)(255u - (d > 255u ? 255u : d));
        }
        cnt_r[w_key[w]]++;
    }
    for (uint32_t r = 1u; r < 256u; ++r) {
        off_r[r] = off_r[r - 1u] + cnt_r[r - 1u];
    }
    for (uint32_t w = 0u; w < nw; ++w) {
        ctx->ord[off_r[w_key[w]]++] = w;
    }
    skl2_xfree(w_key);
}

static int32_t web_pick_peer_color(const WebCompactCtx *ctx, uint32_t w, const RegSet *blk) {
    uint8_t tw = ctx->args.tw;
    uint32_t r = ctx->w_orig[w];
    for (int32_t pk = 0; pk < 32; ++pk) {
        int32_t raw_p = ctx->cp_peer[w][pk];
        int32_t p = raw_p >= 0 ? (int32_t)uf_find(ctx->c_par, (uint32_t)raw_p) : -1;
        if (p < 0 || ctx->wcol[p] < 0 || (uint32_t)ctx->wcol[p] > r) {
            continue;
        }
        if (cand_ok_tw((uint32_t)ctx->wcol[p], tw, ctx->args.allow_sub,
                ctx->used, ctx->pin, ctx->quad, ctx->pair, blk)) {
            return ctx->wcol[p];
        }
    }
    return -1;
}

static int32_t web_pick_color(const WebCompactCtx *ctx, uint32_t w, const RegSet *blk) {
    uint8_t tw = ctx->args.tw;
    uint32_t r = ctx->w_orig[w];
    int32_t chosen = web_pick_peer_color(ctx, w, blk);
    for (uint32_t t = 0u; chosen < 0 && t <= r; t += tw) {
        if (cand_ok_tw(t, tw, ctx->args.allow_sub, ctx->used, ctx->pin, ctx->quad, ctx->pair, blk)) {
            chosen = (int32_t)t;
        }
    }
    if (chosen < 0 && ctx->args.untangle_q && ctx->quad[r & ~3u] && !unit_in_rset(blk, r, tw)) {
        chosen = (int32_t)r;
    }
    for (uint32_t t = 0u; chosen < 0 && t + tw <= ctx->old_lim; t += tw) {
        if (cand_ok_tw(t, tw, ctx->args.allow_sub, ctx->used, ctx->pin, ctx->quad, ctx->pair, blk)) {
            chosen = (int32_t)t;
        }
    }
    return chosen;
}

static void web_add_nb_color(const WebCompactCtx *ctx, uint32_t nb, RegSet *blk) {
    if (ctx->wcol[nb] < 0)
        return;
    for (uint8_t u = 0u; u < ctx->args.tw; ++u) {
        rset_add(blk, (uint32_t)ctx->wcol[nb] + u);
    }
}

static RegSet web_build_blocked(const WebCompactCtx *ctx, uint32_t w) {
    RegSet blk = ctx->fif[w];
    for (size_t wi = 0u; wi < ctx->words; ++wi) {
        for (uint64_t m = ctx->wif[w * ctx->words + wi]; m != 0u; m &= m - 1u) {
            uint32_t nb = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m);
            web_add_nb_color(ctx, nb, &blk);
        }
    }
    return blk;
}

static void web_color_all(WebCompactCtx *ctx) {
    uint32_t nw = ctx->nw;
    uint8_t tw = ctx->args.tw;
    ctx->wcol = (int16_t *)skl2_xmalloc(nw * sizeof(*ctx->wcol));
    memset(ctx->wcol, 0xFF, nw * sizeof(*ctx->wcol));
    for (uint32_t oi = 0u; oi < nw; ++oi) {
        uint32_t w = ctx->ord[oi];
        if (ctx->c_par[w] != w)
            continue;
        RegSet blk = web_build_blocked(ctx, w);
        int32_t chosen = web_pick_color(ctx, w, &blk);
        if (chosen < 0) {
            uint32_t r = ctx->w_orig[w];
            if (ctx->args.allow_sub || (ctx->args.untangle_q && unit_in_rset(&blk, r, tw))) {
                ctx->abort_col = 1;
                break;
            }
            chosen = (int32_t)r;
        }
        ctx->wcol[w] = (int16_t)chosen;
    }
}

static void web_apply_colors(WebCompactCtx *ctx) {
    for (uint32_t w = 0u; w < ctx->nw && !ctx->abort_col; ++w) {
        if (ctx->c_par[w] != w) {
            ctx->wcol[w] = ctx->wcol[uf_find(ctx->c_par, w)];
        }
        if (ctx->wcol[w] >= 0 && (uint32_t)ctx->wcol[w] != ctx->orig_r[w]) {
            ctx->chg = 1;
        }
    }
    if (!ctx->chg || ctx->abort_col)
        return;
    for (size_t i = 0u; i < ctx->kc->op_len; ++i) {
        OpGprSlot sl[6];
        size_t n = op_gpr_operands(ctx->kc->ops[i], sl);
        for (size_t k = 0u; k < n; ++k) {
            if (ctx->slot_uf[i][k]) {
                *sl[k].reg = (uint32_t)ctx->wcol[ctx->slot_uf[i][k] - 1u] + ctx->slot_off[i][k];
            }
        }
    }
    finish_op_slots(ctx->kc);
}

static void web_free_all(WebCompactCtx *ctx) {
    skl2_xfree(ctx->c_par);
    skl2_xfree(ctx->orig_r);
    skl2_xfree(ctx->pin_in);
    skl2_xfree(ctx->wpin_in);
    skl2_xfree(ctx->wpend);
    skl2_xfree(ctx->wcol);
    skl2_xfree(ctx->ord);
    skl2_xfree(ctx->cp_peer);
    skl2_xfree(ctx->fif);
    skl2_xfree(ctx->wlive);
    skl2_xfree(ctx->wif);
    skl2_xfree(ctx->w_orig);
    skl2_xfree(ctx->uf_web);
    skl2_xfree(ctx->slot_off);
    skl2_xfree(ctx->slot_uf);
    skl2_xfree(ctx->exit_uf);
    skl2_xfree(ctx->ent_uf);
    skl2_xfree(ctx->uf_r);
    skl2_xfree(ctx->uf_p);
    skl2_xfree(ctx->uf_wide);
    skl2_xfree(ctx->dead_pre);
    cfg_free_liveness(&ctx->cl);
    skl2_xfree(ctx->sr);
}

static void web_coalesce_init(WebCompactCtx *ctx) {
    symmetrize_wif(ctx->wif, ctx->nw, ctx->words);
    ctx->c_par = (uint32_t *)skl2_xmalloc(ctx->nw * sizeof(*ctx->c_par));
    for (uint32_t w = 0u; w < ctx->nw; ++w) {
        ctx->c_par[w] = w;
    }
    if (ctx->coal_lim > 0u && !ctx->args.untangle_q) {
        coalesce_web_copies(ctx->nw, ctx->words, ctx->args.tw, ctx->args.coal_arg,
            ctx->args.allow_sub, ctx->used, ctx->pin, ctx->quad, ctx->pair,
            ctx->wif, ctx->fif, ctx->cp_peer, ctx->w_orig, ctx->c_par);
    }
}

static int32_t run_compact_webs(KernelCompiler *kc, CompactWebsArgs args) {
    if (kc->op_len == 0u)
        return 0;
    WebCompactCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.kc = kc;
    ctx.args = args;
    ctx.mask_u = ~(uint32_t)(args.tw - 1u);
    ctx.sr = (OpSlotRec *)skl2_xmalloc(kc->op_len * sizeof(*ctx.sr));
    scan_slots_widths(kc, ctx.sr, ctx.used, ctx.pin, ctx.quad, ctx.pair);
    if (!web_mark_elig(&ctx)) {
        skl2_xfree(ctx.sr);
        return 0;
    }
    ctx.coal_lim = args.coal_arg & 0xFFFFu;
    int32_t need_lim = (!args.by_deg && (args.allow_sub || args.untangle_q));
    ctx.old_lim = ctx.coal_lim > 0u ? ctx.coal_lim : (need_lim ? max_used_gpr_lim(kc) : 255u);
    cfg_build_liveness(kc, &ctx.cl);
    ctx.dead_pre = (uint8_t *)skl2_xcalloc(kc->op_len, 1u);
    web_mark_dead_pre(&ctx);
    web_uf_init(&ctx);
    web_uf_build(&ctx);
    if (web_assign_ids(&ctx) == 0u) {
        web_free_all(&ctx);
        return 0;
    }
    web_map_slots(&ctx);
    web_init_interf(&ctx);
    for (size_t b = 0u; b < ctx.cl.nb; ++b) {
        web_fwd_block(&ctx, b);
        web_bwd_block(&ctx, b);
    }
    web_coalesce_init(&ctx);
    web_sort_order(&ctx);
    web_color_all(&ctx);
    web_apply_colors(&ctx);
    int32_t result = (ctx.chg && !ctx.abort_col);
    web_free_all(&ctx);
    return result;
}

#define opt_compact_webs(kc, tw, asub, uq, bdeg, carg) \
    run_compact_webs((kc), (CompactWebsArgs){ \
        (uint8_t)(tw), (int32_t)(asub), (int32_t)(uq), (int32_t)(bdeg), (uint32_t)(carg) })

#endif
