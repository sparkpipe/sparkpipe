#pragma once

typedef struct OpCfg {
    size_t nb, *blk_s, *blk_e;
    int32_t (*succ)[2];
    Skl2Map lbl_blk;
} OpCfg;

static void op_cfg_set_one_succ(sk_copp last, int32_t ft, const sk_mpp lbl_blk, int32_t succ[2])
{
    succ[0] = -1;
    succ[1] = -1;
    if (last->is_exit) {
        if (last->pred != ISA_PT)
            succ[0] = ft;
    } else if (last->kind == OP_BRA) {
        int32_t tb = (int32_t)(intptr_t)skl2_map_get(lbl_blk, last->target_label) - 1;
        succ[0] = last->pred == ISA_PT ? tb : ft;
        if (last->pred != ISA_PT)
            succ[1] = tb;
    }
    else
        succ[0] = ft;
}


static void op_cfg_build(CodeOp *const *ops, size_t len, OpCfg *g)
{
    g->blk_s = skl2_xmalloc((len + 1u) * sizeof(size_t));
    g->blk_e = skl2_xmalloc((len + 1u) * sizeof(size_t));
    skl2_map_init(&g->lbl_blk);
    size_t nb = 0u, cur_s = 0u;
    int32_t seen_real = 0;
    for (size_t i = 0u; i < len; ++i) {
        sk_copp op = ops[i];
        if (op->kind == OP_LABEL) {
            if (seen_real) {
                g->blk_s[nb] = cur_s;
                g->blk_e[nb++] = i;
                cur_s = i;
                seen_real = 0;
            }
            SK_MS(g->lbl_blk, op->label, (sk_vp)(intptr_t)(nb + 1u));
            continue;
        }
        seen_real = 1;
        if ((op->kind == OP_BRA || op->kind == OP_BSYNC || op->is_exit) && i + 1u < len) {
            g->blk_s[nb] = cur_s;
            g->blk_e[nb++] = i + 1u;
            cur_s = i + 1u;
            seen_real = 0;
        }
    }
    if (cur_s < len) {
        g->blk_s[nb] = cur_s;
        g->blk_e[nb++] = len;
    }
    g->nb = nb;
    g->succ = skl2_xmalloc((g->nb > 0u ? g->nb : 1u) * sizeof *g->succ);
    for (size_t b = 0u; b < g->nb; ++b) {
        int32_t ft = (b + 1u < g->nb) ? (int32_t)(b + 1u) : -1;
        op_cfg_set_one_succ(ops[g->blk_e[b] - 1u], ft, &g->lbl_blk, g->succ[b]);
    }
}

static void op_cfg_free(OpCfg *g)
{
    skl2_xfree(g->blk_s);
    skl2_xfree(g->blk_e);
    skl2_xfree(g->succ);
    SK_MF(g->lbl_blk);
}

typedef struct BarState {
    uint8_t wr_bar[256], rd_bar[256], uwr_bar[SKL2_UREG_LIMIT];
    uint8_t live_mask, acq_mask, store_mask, has_bar_batch[SKL2_BAR_COUNT];
    uint16_t bar_count[SKL2_BAR_COUNT];
    uint32_t bar_batch[SKL2_BAR_COUNT];
} BarState;
typedef const BarState *sk_cbarstate_p;
typedef BarState *sk_barstate_p;

static void bar_clear_mask(sk_barstate_p bs, uint8_t mask)
{
    uint8_t inv = (uint8_t)~mask;
    for (int32_t r = 0; r < 255; ++r) {
        bs->wr_bar[r] &= inv;
        bs->rd_bar[r] &= inv;
    }
    for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
        bs->uwr_bar[u] &= inv;
    bs->live_mask &= inv;
    bs->acq_mask &= inv;
    bs->store_mask &= inv;
    for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b) {
        if ((mask & (1u << b)) != 0u) {
            bs->has_bar_batch[b] = 0u;
            bs->bar_batch[b] = 0u;
            bs->bar_count[b] = 0u;
        }
    }
}

static int32_t bar_or_byte(sk_u8p dst, uint8_t src)
{
    uint8_t v = (uint8_t)(*dst | src);
    if (v == *dst)
        return 0;
    *dst = v;
    return 1;
}


static int32_t bar_meet(sk_barstate_p dst, sk_cbarstate_p src, uint16_t cap)
{
    sk_u16p bar_count_ = dst->bar_count;
    int32_t ch = 0, ch_ = 0;
    for (int32_t r = 0; r < 255; ++r) {
        ch |= bar_or_byte(&dst->wr_bar[r], src->wr_bar[r]);
        ch |= bar_or_byte(&dst->rd_bar[r], src->rd_bar[r]);
    }
    for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
        ch |= bar_or_byte(&dst->uwr_bar[u], src->uwr_bar[u]);
    ch |= bar_or_byte(&dst->live_mask, src->live_mask);
    ch |= bar_or_byte(&dst->acq_mask, src->acq_mask);
    ch |= bar_or_byte(&dst->store_mask, src->store_mask);
    for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b) {
        uint16_t sc = src->bar_count[b] > cap ? cap : src->bar_count[b];
        if (!sc)
            continue;
        if (!bar_count_[b]) {
            bar_count_[b] = sc;
            dst->has_bar_batch[b] = src->has_bar_batch[b];
            dst->bar_batch[b] = src->bar_batch[b];
            ch_ = 1;
            continue;
        }
        if (sc > bar_count_[b]) {
            bar_count_[b] = sc;
            ch_ = 1;
        }
        if (dst->has_bar_batch[b] && (!src->has_bar_batch[b] || dst->bar_batch[b] != src->bar_batch[b])) {
            dst->has_bar_batch[b] = 0u;
            dst->bar_batch[b] = 0u;
            ch_ = 1;
        }
    }
    ch |= ch_;
    return ch;
}

#define SD_INF 64

typedef struct SchedState {
    int32_t ready_r_has[256], ready_r_cyc[256], ready_r_lat[256], war_ready_r[256];
    int32_t ready_ur_has[64], ready_ur_cyc[64], ready_ur_lat[64], war_ready_ur[64];
    int32_t ready_p[SKL2_PRED_LIMIT], war_ready_p[SKL2_PRED_LIMIT];
    uint8_t ready_r_i32[256];
    PipeKind ready_r_pipe[256];
} SchedState;

typedef struct SchedDist {
    int8_t rd[256], wr[256], urd[64], uwr[64], prd[SKL2_PRED_LIMIT], pwr[SKL2_PRED_LIMIT], sb[SKL2_BAR_COUNT];
} SchedDist;
typedef const SchedDist *sk_cscheddist_p;

static void sched_min_bytes(sk_i8p dst, const sk_i8p src, size_t n)
{
    for (size_t i = 0u; i < n; ++i) {
        if (src[i] < dst[i])
            dst[i] = src[i];
    }
}


static void sched_clear_pt_kills(sk_copp op, SchedDist *cur)
{
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
            if (r < 255u)
                cur->rd[r] = SD_INF;
        }
    }
    for (uint32_t u = 0u; u < 64u; ++u) {
        if ((op->uwrites & (1ull << u)) != 0u)
            cur->urd[u] = SD_INF;
    }
    for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
        if ((op->pwrites & (1u << p)) != 0u)
            cur->prd[p] = SD_INF;
    }
}

static int32_t sched_read_extra_lat(sk_copp op, uint32_t r)
{
    if (op->pipe == PIPE_INT64 || op->pipe == PIPE_MMA)
        return 3;
    return RS_HAS(op->mem_addr_reads, r) ? 1 : 0;
}

static void sched_mark_gpr_dist(sk_copp op, SchedDist *cur)
{
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
            if (r < 255u)
                cur->wr[r] = 0;
        }
        for (uint64_t rm = op->reads.w[wi] | op->mem_addr_reads.w[wi]; rm != 0u; rm &= rm - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(rm);
            if (r >= 255u)
                continue;
            int32_t neg_ex = -sched_read_extra_lat(op, r);
            if (neg_ex < (int32_t)cur->rd[r])
                cur->rd[r] = (int8_t)neg_ex;
        }
    }
}

static void sched_mark_pred_bar_dist(sk_copp op, SchedDist *cur)
{
    int32_t slk = op_fast_pred_read(op) ? 8 : 0;
    for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
        if ((op->pwrites & (1u << p)) != 0u)
            cur->pwr[p] = 0;
        if ((op->preads & (1u << p)) != 0u && slk < (int32_t)cur->prd[p])
            cur->prd[p] = (int8_t)slk;
    }
    for (uint32_t s = 0u; op->wait != 0u && s < SKL2_BAR_COUNT; ++s) {
        if ((op->wait & (1u << s)) != 0u)
            cur->sb[s] = 0;
    }
    if (op->kind == OP_DEPBAR_LE)
        cur->sb[0] = 0;
}

static void sched_mark_up_bar_dist(sk_copp op, SchedDist *cur)
{
    int32_t u_neg = op->pipe == PIPE_MMA ? -3 : 0;
    for (uint32_t u = 0u; u < 64u; ++u) {
        if ((op->uwrites & (1ull << u)) != 0u)
            cur->uwr[u] = 0;
        if ((op->ureads & (1ull << u)) != 0u && u_neg < (int32_t)cur->urd[u])
            cur->urd[u] = (int8_t)u_neg;
    }
    sched_mark_pred_bar_dist(op, cur);
}

static void sched_step_back(CodeOp *const *ops, size_t bs, size_t be, sk_cscheddist_p out_d, SchedDist *in_d)
{
    SchedDist cur = *out_d;
    for (size_t ri = be; ri > bs; --ri) {
        sk_copp op = ops[ri - 1u];
        if (op->kind == OP_LABEL)
            continue;
        sk_i8p p_ = (sk_i8p)&cur;
        size_t n_ = sizeof cur;
        int32_t step_ = imax(op_base_stall(op), (int32_t)op->min_stall);
        for (size_t i = 0u; i < n_; ++i) {
            if (p_[i] < SD_INF) {
                int32_t v = (int32_t)p_[i] + step_;
                p_[i] = (int8_t)(v > SD_INF ? SD_INF : v);
            }
        }
        if (op->pred == ISA_PT)
            sched_clear_pt_kills(op, &cur);
        sched_mark_gpr_dist(op, &cur);
        sched_mark_up_bar_dist(op, &cur);
    }
    *in_d = cur;
}

static int32_t sched_need_succ_gprs(const SchedState *ss, sk_cscheddist_p sd, int32_t mr)
{
    for (int32_t r = 0; r < 255; ++r) {
        if (ss->ready_r_has[r] && sd->rd[r] < SD_INF)
            mr = imax(mr, ss->ready_r_cyc[r] + ss->ready_r_lat[r] - (int32_t)sd->rd[r]);
        if (sd->wr[r] < SD_INF)
            mr = imax(mr, ss->war_ready_r[r] - (int32_t)sd->wr[r]);
    }
    for (uint32_t u = 0u; u < 64u; ++u) {
        if (ss->ready_ur_has[u] && sd->urd[u] < SD_INF)
            mr = imax(mr, ss->ready_ur_cyc[u] + ss->ready_ur_lat[u] - (int32_t)sd->urd[u]);
        if (sd->uwr[u] < SD_INF)
            mr = imax(mr, ss->war_ready_ur[u] - (int32_t)sd->uwr[u]);
    }
    return mr;
}

static int32_t sched_need_succ(const SchedState *ss, sk_ci32 bar_has[SKL2_BAR_COUNT],
    sk_ci32 bar_cyc[SKL2_BAR_COUNT], int32_t cur_cycle, sk_cscheddist_p sd)
{
    int32_t mr = sched_need_succ_gprs(ss, sd, cur_cycle);
    for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
        if (sd->prd[p] < SD_INF)
            mr = imax(mr, ss->ready_p[p] - (int32_t)sd->prd[p]);
        if (sd->pwr[p] < SD_INF)
            mr = imax(mr, ss->war_ready_p[p] - (int32_t)sd->pwr[p]);
    }
    for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b) {
        if (bar_has[b] && sd->sb[b] < SD_INF)
            mr = imax(mr, bar_cyc[b] + 5 - (int32_t)sd->sb[b]);
    }
    return mr;
}

static void drain_stall_gap(sk_arp a, sk_vcp sched_ops, sk_oppp last_real, sk_i32p cur_cycle, int32_t gap)
{
    if (gap > 0 && *last_real != NULL) {
        int32_t room = 15 - (int32_t)(*last_real)->stall;
        int32_t add = gap < room ? gap : room;
        (*last_real)->stall = (uint8_t)((int32_t)(*last_real)->stall + add);
        *cur_cycle += add;
        gap -= add;
    }
    while (gap > 0) {
        int32_t ns = gap < 15 ? gap : 15;
        sk_opp nop = make_nop_op(a, 0u, (uint8_t)ns);
        skl2_vec_push(sched_ops, nop);
        *cur_cycle += ns;
        gap -= ns;
        *last_real = nop;
    }
}

static int32_t can_piggyback_on_op(sk_copp op)
{
    if (!op || op->kind == OP_LABEL || op->pred != ISA_PT)
        return 0;
    return !op->is_branch && !op->is_exit && op->kind != OP_BAR_SYNC;
}

static int32_t try_piggyback_wait(sk_vcp real_ops, uint8_t mask)
{
    sk_opp prev = real_ops->len > 0u ? (sk_opp)real_ops->items[real_ops->len - 1u] : NULL;
    if (!can_piggyback_on_op(prev))
        return 0;
    uint8_t pu = (uint8_t)((prev->wr < 6u ? (1u << prev->wr) : 0u) | (prev->rd < 6u ? (1u << prev->rd) : 0u));
    if ((mask & pu))
        return 0;
    prev->wait |= mask;
    return 1;
}

static void attach_or_emit_wait(sk_vcp real_ops, sk_arp a, uint8_t mask)
{
    if (!try_piggyback_wait(real_ops, mask))
        skl2_vec_push(real_ops, make_nop_op(a, mask, 1u));
}

typedef struct BarPassCfg {
    uint32_t min_wr, wr_bars, rd_slot, next_bar;
    uint16_t bar_cap;
    uint8_t dyn_mask;
    int32_t assign_bars;
} BarPassCfg;

static int32_t op_is_sync_store(sk_copp op)
{
    OpKind kind_ = op->kind;
    if (kind_ == OP_STS || kind_ == OP_STG || kind_ == OP_STG256)
        return 1;
    if (kind_ == OP_ATOMG_U32 || kind_ == OP_ATOMG_CAS_U64)
        return 1;
    return kind_ == OP_ATOMG_FP || kind_ == OP_REDG_FP;
}

static int32_t op_uses_rd_bar(sk_copp op)
{
    return op->need_rd != 0u;
}


static int32_t mem_addrs_readonly_before(sk_copp op, size_t idx, sk_cu32 wr_cnt[256],
    sk_cu32 wr_b0[256])
{
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t m = op->mem_addr_reads.w[wi]; m != 0u; m &= m - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m);
            if (r >= 255u)
                continue;
            if (!(!wr_cnt[r] || (wr_cnt[r] == 1u && wr_b0[r] > 0u && wr_b0[r] - 1u < idx)))
                return 0;
        }
    }
    return 1;
}

static uint8_t scan_op_needs_rd_bar(sk_ckcp kc, sk_copp op, size_t start, size_t end)
{
    for (size_t k = start; k < end; ++k) {
        sk_copp u = kc->ops[k];
        if (RS_INT(u->writes, op->mem_addr_reads))
            return 1u;
        if (u->pred != ISA_PT)
            continue;
        int32_t uses_wr = RS_INT(u->reads, op->writes) || RS_INT(u->writes, op->writes),
            sync_bar = u->is_bar && !((u->kind == OP_LDGDEPBAR || u->kind == OP_DEPBAR_LE || u->kind
                == OP_NANOSLEEP || u->kind == OP_CS2R_GT) || (u->kind == OP_BSYNC || u->kind == OP_WARPSYNC_ALL
                || u->kind == OP_CCTL_IVALL));
        if (uses_wr || u->is_exit || sync_bar)
            return 0u;
    }
    return 1u;
}

static void add_op_write_counts(sk_copp op, uint32_t b0_tag, uint32_t wr_cnt[256], uint32_t wr_b0[256])
{
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t m = op->writes.w[wi]; m != 0u; m &= m - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m);
            if (r < 255u) {
                wr_cnt[r]++;
                if (b0_tag > 0u)
                    wr_b0[r] = b0_tag;
            }
        }
    }
}

static void count_gpr_write_sites(sk_ckcp kc, const OpCfg *g, uint32_t wr_cnt[256], uint32_t wr_b0[256])
{
    int32_t b0_clean = g->nb > 0u && kc->ops[g->blk_s[0]]->kind != OP_LABEL;
    for (size_t b = 0u; b < g->nb; ++b) {
        for (size_t i = g->blk_s[b]; i < g->blk_e[b]; ++i)
            add_op_write_counts(kc->ops[i], (!b && b0_clean) ? (uint32_t)(i + 1u) : 0u, wr_cnt, wr_b0);
    }
}

static void mark_needed_rd_bars(sk_kcp kc, const OpCfg *g)
{
    uint32_t wr_cnt[256] = {0}, wr_b0[256] = {0};
    count_gpr_write_sites(kc, g, wr_cnt, wr_b0);
    for (size_t b = 0u; b < g->nb; ++b) {
        for (size_t i = g->blk_s[b]; i < g->blk_e[b]; ++i) {
            sk_opp op = kc->ops[i];
            op->need_rd = 0u;
            op->rd = 7u;
            if (op_is_sync_store(op) || (!op->var_lat && !rset_empty(&op->mem_addr_reads))) {
                op->need_rd = 1u;
                continue;
            }
            if (!op->var_lat || rset_empty(&op->mem_addr_reads))
                continue;
            if (!mem_addrs_readonly_before(op, i, wr_cnt, wr_b0))
                op->need_rd = scan_op_needs_rd_bar(kc, op, i + 1u, g->blk_e[b]);
        }
    }
}

typedef struct BarStepReq {
    sk_kcp kc;
    size_t bs_idx, be_idx;
    BarState *bs;
    BarPassCfg *cfg;
    uint8_t back_gen;
    const BarState *hdr_in;
    sk_vcp real_ops;
} BarStepReq;
typedef const BarStepReq *sk_cbarstepreq_p;

static uint8_t bar_collect_rw_wait(sk_copp op, sk_cbarstate_p bs)
{
    uint8_t wait_mask = op->forced_wait;
    RegSet rw = op->reads;
    rset_or(&rw, &op->writes);
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t m = rw.w[wi]; m != 0u; m &= m - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m);
            if (r < 255u)
                wait_mask |= bs->wr_bar[r];
        }
        for (uint64_t m = op->writes.w[wi]; m != 0u; m &= m - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m);
            if (r < 255u)
                wait_mask |= bs->rd_bar[r];
        }
    }
    for (uint64_t um = op->ureads | op->uwrites; um != 0u; um &= um - 1u) {
        uint32_t u = (uint32_t)__builtin_ctzll(um);
        if (u < SKL2_UREG_LIMIT)
            wait_mask |= bs->uwr_bar[u];
    }
    return wait_mask;
}

static uint8_t bar_op_drain_mask(sk_copp op, sk_cbarstate_p bs, uint8_t dyn_mask)
{
    OpKind kind_ = op->kind;
    if (kind_ == OP_CCTL_IVALL && op->flags == 1)
        return bs->acq_mask;
    if (kind_ == OP_WARPSYNC_ALL)
        return (uint8_t)((!op->flags ? bs->live_mask : bs->store_mask) & dyn_mask);
    if (kind_ == OP_BSYNC)
        return (uint8_t)(bs->store_mask & dyn_mask);
    int32_t light = kind_ == OP_LDGDEPBAR || kind_ == OP_DEPBAR_LE
        || kind_ == OP_NANOSLEEP || kind_ == OP_CS2R_GT;
    return light ? 0u : bs->live_mask;
}

static uint8_t bar_collect_sync_wait(sk_copp op, sk_cbarstepreq_p req)
{
    sk_barstate_p bs = req->bs;
    if (op->is_bar)
        return bar_op_drain_mask(op, bs, req->cfg->dyn_mask);
    if (op->is_exit)
        return bs->live_mask;
    if (op->kind == OP_BRA && req->back_gen) {
        uint8_t pb = (uint8_t)(bs->live_mask & req->cfg->dyn_mask & req->back_gen);
        if (op->pred == ISA_PT)
            return pb;
        if (pb) {
            if (req->real_ops)
                attach_or_emit_wait(req->real_ops, req->kc->a, pb);
            bar_clear_mask(bs, pb);
        }
    }
    return 0u;
}

static uint32_t bar_pick_dyn_wr_slot(sk_copp op, sk_cbarstepreq_p req, sk_u8p wait_mask)
{
    BarPassCfg *cfg = req->cfg;
    sk_cbarstate_p bs = req->bs;
    uint32_t span = cfg->wr_bars - cfg->min_wr, win_m = ((1u << cfg->wr_bars) - 1u) & ~((1u << cfg->min_wr) - 1u);
    uint8_t hm = (req->hdr_in && op->a < 255u) ? (uint8_t)(req->hdr_in->wr_bar[op->a] & win_m) : 0u;
    if (hm && (hm & (hm - 1u)) == 0u && ((bs->live_mask | *wait_mask) & hm) == 0u)
        return (uint32_t)__builtin_ctz(hm);
    for (uint32_t step = 0u; step < span; ++step) {
        uint32_t cand = cfg->min_wr + ((cfg->next_bar - cfg->min_wr + step) % span);
        if (((bs->live_mask | *wait_mask) & (1u << cand)) == 0u) {
            cfg->next_bar = cfg->min_wr + ((cand - cfg->min_wr + 1u) % span);
            return cand;
        }
    }
    for (uint32_t cand = cfg->wr_bars; cand > cfg->min_wr; --cand) {
        if (bs->bar_count[cand - 1u] < cfg->bar_cap && (*wait_mask & (1u << (cand - 1u))) == 0u)
            return cand - 1u;
    }
    uint32_t w = cfg->next_bar;
    cfg->next_bar = cfg->min_wr + ((cfg->next_bar - cfg->min_wr + 1u) % span);
    *wait_mask |= (uint8_t)(1u << w);
    return w;
}

static void bar_assign_wr_slot(sk_opp op, sk_cbarstepreq_p req, sk_u8p wait_mask)
{
    BarPassCfg *cfg = req->cfg;
    sk_cbarstate_p bs = req->bs;
    uint32_t w = op->wr;
    if (op->forced_wr >= 0) {
        w = (uint32_t)op->forced_wr;
        if (!(op->batch_id != 0u && bs->has_bar_batch[w] && bs->bar_batch[w] == op->batch_id)
            && (bs->live_mask & (1u << w)) != 0u)
            *wait_mask |= (uint8_t)(1u << w);
    } else if (cfg->assign_bars) {
        w = bar_pick_dyn_wr_slot(op, req, wait_mask);
    } else if (bs->bar_count[w] >= cfg->bar_cap) {
        *wait_mask |= (uint8_t)(1u << w);
    }
    if (cfg->assign_bars)
        op->wr = (uint8_t)w;
}


static void bar_or_rset_mask(sk_cu64 words[4], uint8_t dst[256], uint8_t mask, int32_t replace)
{
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t m = words[wi]; m != 0u; m &= m - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m);
            if (r < 255u)
                dst[r] = replace ? mask : (uint8_t)(dst[r] | mask);
        }
    }
}


static void bar_bump_slot_masks(sk_copp op, sk_barstate_p bs, uint8_t bit, uint8_t slot, uint16_t cap)
{
    bs->live_mask |= bit;
    if (op_is_sync_store(op))
        bs->store_mask |= bit;
    if ((op->kind == OP_LDG || op->kind == OP_LDG256) && op->flags == 1)
        bs->acq_mask |= bit;
    if (bs->bar_count[slot] < cap)
        bs->bar_count[slot]++;
}

static void bar_record_issued_op(sk_copp op, sk_barstate_p bs, const BarPassCfg *cfg)
{
    uint8_t rd_ = op->rd, wr_ = op->wr;
    sk_u8p has_bar_batch_ = bs->has_bar_batch;
    if (op->var_lat) {
        uint8_t wm = (uint8_t)(1u << wr_);
        bar_or_rset_mask(op->writes.w, bs->wr_bar, wm, op->pred == ISA_PT);
        if (!op_uses_rd_bar(op)) {
            uint64_t ro_w[4] = {
                op->reads.w[0] & ~op->writes.w[0], op->reads.w[1] & ~op->writes.w[1],
                op->reads.w[2] & ~op->writes.w[2], op->reads.w[3] & ~op->writes.w[3]
            };
            bar_or_rset_mask(ro_w, bs->rd_bar, wm, 0);
        }
        for (uint64_t um = op->uwrites; um != 0u; um &= um - 1u) {
            uint32_t u = (uint32_t)__builtin_ctzll(um);
            if (u < SKL2_UREG_LIMIT)
                bs->uwr_bar[u] = op->pred == ISA_PT ? wm : (uint8_t)(bs->uwr_bar[u] | wm);
        }
        int32_t keep_b = !bs->bar_count[wr_]
            || (has_bar_batch_[wr_] && bs->bar_batch[wr_] == op->batch_id);
        has_bar_batch_[wr_] = (uint8_t)(op->batch_id && keep_b);
        bs->bar_batch[wr_] = has_bar_batch_[wr_] ? op->batch_id : 0u;
        bar_bump_slot_masks(op, bs, wm, wr_, cfg->bar_cap);
    }
    if (!op_uses_rd_bar(op))
        return;
    uint8_t rm = (uint8_t)(1u << rd_);
    bar_or_rset_mask(op->mem_addr_reads.w, bs->rd_bar, rm, 0);
    has_bar_batch_[rd_] = 0u;
    bs->bar_batch[rd_] = 0u;
    bar_bump_slot_masks(op, bs, rm, rd_, cfg->bar_cap);
}

static void bar_step_one_real_op(sk_opp op, sk_cbarstepreq_p req)
{
    sk_vcp real_ops_ = req->real_ops;
    sk_barstate_p bs_ = req->bs;
    uint8_t wait_mask = (uint8_t)(bar_collect_rw_wait(op, bs_) | bar_collect_sync_wait(op, req)), self_c = 0u;
    sk_u8p wait_mask_ = &wait_mask;
    if (op->var_lat)
        bar_assign_wr_slot(op, req, wait_mask_);
    if (op_uses_rd_bar(op)) {
        if (req->cfg->assign_bars)
            op->rd = (uint8_t)req->cfg->rd_slot;
        if (bs_->bar_count[op->rd] >= req->cfg->bar_cap)
            *wait_mask_ |= (uint8_t)(1u << op->rd);
    }
    if (op->var_lat)
        self_c |= (uint8_t)(wait_mask & (1u << op->wr));
    if (op_uses_rd_bar(op))
        self_c |= (uint8_t)(wait_mask & (1u << op->rd));
    if (self_c) {
        if (real_ops_)
            attach_or_emit_wait(real_ops_, req->kc->a, self_c);
        wait_mask &= (uint8_t)~self_c;
        bar_clear_mask(bs_, self_c);
    }
    if (real_ops_)
        op->wait = wait_mask;
    if (wait_mask && op->pred == ISA_PT)
        bar_clear_mask(bs_, wait_mask);
    bar_record_issued_op(op, bs_, req->cfg);
    if (real_ops_)
        skl2_vec_push(real_ops_, op);
}

static void bar_step_blk_ctx(sk_cbarstepreq_p req)
{
    for (size_t i = req->bs_idx; i < req->be_idx; ++i) {
        sk_opp op = req->kc->ops[i];
        if (op->kind != OP_LABEL)
            bar_step_one_real_op(op, req);
        else if (req->real_ops)
            skl2_vec_push(req->real_ops, op);
    }
}

#define bar_step_block(kc, bsi, bei, bs, cfg, bg, hi, ro) \
    bar_step_blk_ctx(&(BarStepReq){ (kc), (bsi), (bei), (bs), (cfg), (bg), (hi), (ro) })

