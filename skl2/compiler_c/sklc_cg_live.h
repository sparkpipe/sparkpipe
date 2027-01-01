#pragma once

typedef struct HoistImmCand {
    uint8_t kind, fr;
    uint32_t key, cnt, lcnt, sc;
} HoistImmCand;
typedef const HoistImmCand *sk_choistimmcand_p;

static void hoist_mark_backedge_loops(sk_ckcp kc, sk_u8p in_loop)
{
    sk_oppp ops_ = kc->ops;
    Skl2Map lbl_pos;
    skl2_map_init(&lbl_pos);
    for (size_t i = 0u; i < kc->op_len; ++i) {
        if (ops_[i]->kind == OP_LABEL) {
            SK_MS(lbl_pos, ops_[i]->label, (sk_vp)(uintptr_t)(i + 1u));
            continue;
        }
        if (ops_[i]->kind != OP_BRA || ops_[i]->target_label == NULL)
            continue;
        size_t lp = (size_t)(uintptr_t)SK_MG(lbl_pos, ops_[i]->target_label);
        if (lp > 0u && lp - 1u < i) {
            for (size_t k = lp - 1u; k <= i; ++k)
                in_loop[k] = 1u;
        }
    }
    SK_MF(lbl_pos);
}

static int32_t is_immut_mov_u_op(sk_copp op, uint64_t body_uwr)
{
    if (!op || op->kind != OP_MOV_U || op->pred != ISA_PT)
        return 0;
    return !op->forced_wait && op->a < 255u && op->b < 63u && (body_uwr & (1ull << op->b)) == 0u;
}

static int32_t is_immut_mov_u_pair(sk_copp ok, sk_copp on, uint64_t body_uwr)
{
    if (!is_immut_mov_u_op(on, body_uwr) || ok->a >= 254u || (ok->a & 1u))
        return 0;
    return on->a == ok->a + 1u && (ok->b & 1u) == 0u && on->b == ok->b + 1u;
}

typedef struct HoistScanArrays {
    uint64_t body_uwr;
    sk_cu32p tot_reads;
    sk_u8p elig;
    sk_szp bend;
} HoistScanArrays;

static void hoist_scan_block_range(sk_kcp kc, size_t start, size_t end, const HoistScanArrays *sa)
{
    sk_u8p elig_ = sa->elig;
    for (size_t k = start; k < end; ++k) {
        sk_opp ok = kc->ops[k];
        sa->bend[k] = end;
        if (!is_immut_mov_u_op(ok, sa->body_uwr)) {
            elig_[k] = opt_const_hoist_kind(kc, k, end, sa->tot_reads);
            continue;
        }
        sk_opp on = (k + 1u < end) ? kc->ops[k + 1u] : NULL;
        if (is_immut_mov_u_pair(ok, on, sa->body_uwr)) {
            elig_[k] = 4u;
            sa->bend[k + 1u] = end;
            elig_[++k] = 0u;
        }
        else
            elig_[k] = 3u;
    }
}

static void hoist_scan_all_elig(sk_kcp kc, size_t ins_pos, sk_cu32 tot_reads[256],
    sk_u8p elig, sk_szp bend)
{
    HoistScanArrays sa = { kc_mutable_urs(kc, ins_pos), tot_reads, elig, bend };
    size_t bs = 0u;
    for (size_t i = 0u; i <= kc->op_len; ++i) {
        if (i < kc->op_len) {
            sk_copp op = kc->ops[i];
            int32_t is_cut = op->kind == OP_LABEL || op->kind == OP_BRA || op->is_exit || op->kind == OP_BSYNC;
            if (!is_cut)
                continue;
        }
        int32_t inc_end = i < kc->op_len && (kc->ops[i]->kind == OP_BRA || kc->ops[i]->kind == OP_EXIT);
        size_t end = inc_end ? (i + 1u) : i;
        hoist_scan_block_range(kc, bs > ins_pos ? bs : ins_pos, end, &sa);
        bs = i + 1u;
    }
}

static void hoist_tally_one_cand(HoistImmCand tab[80], sk_szp nt, uint8_t kd, uint32_t kv, uint8_t in_lp)
{
    size_t ti = *nt;
    for (size_t t = 0u; t < *nt; ++t) {
        if (tab[t].kind == kd && tab[t].key == kv) {
            ti = t;
            break;
        }
    }
    if (ti == *nt) {
        if (*nt >= 80u)
            return;
        tab[(*nt)++] = (HoistImmCand){ kd, 0xFFu, kv, 0u, 0u, 0u };
    }
    tab[ti].cnt++;
    if (in_lp)
        tab[ti].lcnt++;
}

static size_t hoist_score_and_sort_tab(HoistImmCand tab[80], size_t nt)
{
    static sk_cu32 kKindW[5] = { 3u, 4u, 6u, 3u, 6u };
    size_t cand_n = 0u;
    for (size_t t = 0u; t < nt; ++t) {
        if (tab[t].lcnt == 0u && tab[t].cnt < 2u)
            continue;
        uint32_t w = kKindW[tab[t].kind];
        tab[cand_n] = tab[t];
        tab[cand_n++].sc = w * tab[t].cnt + 4u * w * tab[t].lcnt;
    }
    for (size_t a = 0u; a < cand_n; ++a) {
        for (size_t b = a + 1u; b < cand_n; ++b) {
            if (tab[b].sc > tab[a].sc) {
                HoistImmCand tmp = tab[a];
                tab[a] = tab[b];
                tab[b] = tmp;
            }
        }
    }
    return cand_n;
}

static size_t hoist_collect_and_sort(sk_ckcp kc, size_t ins_pos, sk_cu8p elig,
    sk_cu8p in_loop, HoistImmCand tab[80])
{
    size_t nt = 0u;
    for (size_t i = ins_pos; i < kc->op_len; ++i) {
        if (!elig[i])
            continue;
        uint8_t kd = elig[i] >= 2u ? elig[i] : (uint8_t)(kc->ops[i]->kind == OP_LDC ? 1u : 0u);
        hoist_tally_one_cand(tab, &nt, kd, kd ? kc->ops[i]->b : kc->ops[i]->imm, in_loop[i]);
    }
    return hoist_score_and_sort_tab(tab, nt);
}

static int32_t hoist_ur_covered_by_pair(uint32_t key, sk_choistimmcand_p tab, size_t sel)
{
    for (size_t s = 0u; s < sel; ++s) {
        if (tab[s].kind == 4u && (key == tab[s].key || key == tab[s].key + 1u))
            return 1;
    }
    return 0;
}

static uint32_t hoist_alloc_free_reg(sk_rsp used_r, uint32_t cap, uint32_t step)
{
    for (uint32_t r = 0u; r + step <= cap; r += step) {
        if (!rset_has(used_r, r) && (step == 1u || !rset_has(used_r, r + 1u))) {
            rset_add(used_r, r);
            if (step == 2u)
                rset_add(used_r, r + 1u);
            return r;
        }
    }
    return 255u;
}

static size_t hoist_select_candidates(HoistImmCand *tab, size_t cand_n, sk_rsp used_r,
    sk_csz lims[3], uint32_t cap)
{
    size_t max_sel = lims[0], max_imm = lims[1], max_ldc = lims[2], sel = 0u, ldc_sel = 0u;
    for (size_t t = 0u; t < cand_n && sel < max_imm; ++t) {
        int32_t is_ldc = tab[t].kind == 1u || tab[t].kind == 2u;
        if ((tab[t].kind >= 3u && sel >= max_sel) || (is_ldc && ldc_sel >= max_ldc))
            continue;
        if (tab[t].kind == 3u && hoist_ur_covered_by_pair(tab[t].key, tab, sel))
            continue;
        static sk_cu32 kStepW[5] = { 1u, 1u, 2u, 1u, 2u };
        uint32_t step = kStepW[tab[t].kind], chosen = hoist_alloc_free_reg(used_r, cap, step);
        if (chosen >= 255u)
            continue;
        if (is_ldc)
            ldc_sel++;
        tab[sel] = tab[t];
        tab[sel++].fr = (uint8_t)chosen;
    }
    return sel;
}

static void hoist_apply_ur_pair_cand(sk_kcp kc, size_t i, size_t bend_i, uint8_t fr,
    sk_cu32 tot_reads[256])
{
    sk_oppp ops_ = kc->ops;
    sk_opp op = ops_[i];
    int32_t k0 = 0, k1 = 0, ok64 = 1;
    uint32_t lr0 = 0u, lr1 = 0u, rd = op->a;
    for (size_t k = i + 2u; ok64 && k < bend_i && !(k0 && k1); ++k)
        ok64 = opt_ldc64_step(ops_[k], rd, 255u, 0, &k0, &k1, &lr0, &lr1);
    int32_t full_cov = (k0 || lr0 == tot_reads[rd]) && (k1 || lr1 == tot_reads[rd + 1u]);
    if (ok64 && lr0 + lr1 > 0u && full_cov) {
        k0 = k1 = 0;
        for (size_t k = i + 2u; k < bend_i && !(k0 && k1); ++k)
            opt_ldc64_step(ops_[k], rd, fr, 1, &k0, &k1, &lr0, &lr1);
        opt_set_mov(op, rd);
        opt_set_mov(ops_[i + 1u], rd + 1u);
    } else {
        opt_set_mov(op, fr);
        opt_set_mov(ops_[i + 1u], fr + 1u);
    }
}

typedef struct HoistRewriteCtx {
    sk_cu8p elig;
    sk_csz *bend;
    const HoistImmCand *tab;
    size_t sel;
    sk_cu32p tot_reads;
} HoistRewriteCtx;
typedef const HoistRewriteCtx *sk_choistrewrite_p;

static void hoist_rewrite_one_ur_lane(sk_opp oh, sk_choistimmcand_p tab, size_t sel)
{
    for (size_t c = 0u; c < sel; ++c) {
        int32_t hit3 = tab[c].kind == 3u && tab[c].key == oh->b,
            hit4 = tab[c].kind == 4u && (oh->b == tab[c].key || oh->b == tab[c].key + 1u);
        if (hit3 || hit4) {
            opt_set_mov(oh, tab[c].fr + (oh->b - tab[c].key));
            return;
        }
    }
}

static void hoist_rewrite_ur_site(sk_kcp kc, sk_szp ip, sk_choistrewrite_p rc)
{
    size_t i = *ip;
    uint8_t ek = rc->elig[i];
    if (ek == 4u) {
        for (size_t c = 0u; c < rc->sel; ++c) {
            if (rc->tab[c].kind == 4u && rc->tab[c].key == kc->ops[i]->b) {
                hoist_apply_ur_pair_cand(kc, i, rc->bend[i], rc->tab[c].fr, rc->tot_reads);
                *ip = i + 1u;
                return;
            }
        }
    }
    for (uint8_t h = 0u; h < (ek == 4u ? 2u : 1u); ++h)
        hoist_rewrite_one_ur_lane(kc->ops[i + h], rc->tab, rc->sel);
    if (ek == 4u)
        *ip = i + 1u;
}

static int32_t is_extra_ldc_scalar_site(sk_copp op)
{
    if (op->kind != OP_LDC || op->c != 32u || op->d != ISA_RZ)
        return 0;
    return op->pred == ISA_PT && !op->forced_wait && op->a < 255u;
}

static void hoist_rewrite_ldc_pair_site(sk_kcp kc, size_t i, sk_choistrewrite_p rc)
{
    sk_opp op = kc->ops[i];
    for (size_t c = 0u; c < rc->sel; ++c) {
        if (rc->tab[c].kind != 2u || rc->tab[c].key != op->b)
            continue;
        int32_t k0 = 0, k1 = 0;
        uint32_t d0 = 0u, d1 = 0u, rd = op->a;
        for (size_t k = i + 1u; k < rc->bend[i] && !(k0 && k1); ++k)
            opt_ldc64_step(kc->ops[k], rd, rc->tab[c].fr, 1, &k0, &k1, &d0, &d1);
        opt_set_mov(op, rd);
        return;
    }
}

static void hoist_rewrite_scalar_site(sk_opp op, sk_choistrewrite_p rc)
{
    uint8_t kd = (uint8_t)(op->kind == OP_LDC ? 1u : 0u);
    uint32_t kv = kd ? op->b : op->imm;
    for (size_t c = 0u; c < rc->sel; ++c) {
        if (rc->tab[c].kind == kd && rc->tab[c].key == kv) {
            opt_set_mov(op, rc->tab[c].fr);
            return;
        }
    }
}


static sk_opp hoist_build_prol_op(sk_arp a, sk_choistimmcand_p cand, uint8_t w)
{
    uint32_t key_ = cand->key;
    uint8_t kind_ = cand->kind;
    sk_opp cm = alloc_code_op(a, (kind_ >= 3u ? OP_MOV_U : (kind_ ? OP_LDC : OP_MOV_I)));
    cm->a = cand->fr + w;
    if (kind_ >= 3u) {
        cm->b = key_ + w;
        OP_UR1(cm, key_ + w);
    } else if (kind_) {
        cm->b = key_;
        cm->c = kind_ == 2u ? 64u : 32u;
        cm->d = ISA_RZ;
        cm->var_lat = 1u;
    }
    else
        cm->imm = key_;
    op_add_r(&cm->writes, (cand->fr + w));
    if (kind_ == 2u)
        op_add_r(&cm->writes, (cand->fr + 1u));
    return cm;
}

static void hoist_rewrite_all_sites(sk_kcp kc, size_t ins_pos, sk_choistrewrite_p rc, sk_choistimmcand_p tab,
    size_t sel) {
    sk_cu8p elig_ = rc->elig;
    for (size_t i = ins_pos; i < kc->op_len; ++i) {
        sk_opp op = kc->ops[i];
        if (elig_[i] == 2u)
            hoist_rewrite_ldc_pair_site(kc, i, rc);
        else if (elig_[i] == 4u || elig_[i] == 3u)
            hoist_rewrite_ur_site(kc, &i, rc);
        else if (elig_[i] == 1u || is_extra_ldc_scalar_site(op))
            hoist_rewrite_scalar_site(op, rc);
    }
    sk_opp cms[88];
    size_t cm_n = 0u;
    for (size_t c = 0u; c < sel; ++c) {
        for (uint8_t w = 0u; w < (tab[c].kind == 4u ? 2u : 1u); ++w)
            cms[cm_n++] = hoist_build_prol_op(kc->a, &tab[c], w);
    }
    insert_ops_at(kc, ins_pos, cms, cm_n);
}

static void opt_hoist_const_movs(sk_kcp kc, sk_cu32 tot_reads[256], int32_t mode)
{
    size_t op_len_ = kc->op_len, ins_pos = 1u;
    if (op_len_ < 3u || kc->ops[0]->is_exit || kc->ops[0]->is_branch || kc->ops[0]->kind == OP_LABEL)
        return;
    RegSet used_r;
    uint32_t cap = opt_cliff_reg_cap(kc, &used_r, mode), cur_need = kc_used_regs(kc, NULL);
    size_t max_sel = cur_need >= 216u ? 10u : 44u;
    if (cur_need >= 184u && cur_need < 216u)
        max_sel = 20u;
    size_t lims[3] = { max_sel, (mode >= 3 && cur_need >= 200u) ? 28u : max_sel, mode >= 3 ? 24u : 8u };
    sk_u8p in_loop = SK_Z1(op_len_), elig = SK_Z1(op_len_);
    sk_szp bend = skl2_xcalloc(op_len_, sizeof(size_t));
    hoist_mark_backedge_loops(kc, in_loop);
    while (ins_pos < op_len_ && is_prol_uni_op(kc->ops[ins_pos]->kind))
        ins_pos++;
    hoist_scan_all_elig(kc, ins_pos, tot_reads, elig, bend);
    HoistImmCand tab[80];
    size_t cand_n = hoist_collect_and_sort(kc, ins_pos, elig, in_loop, tab),
        sel = hoist_select_candidates(tab, cand_n, &used_r, lims, cap);
    if (sel > 0u) {
        HoistRewriteCtx rc = { elig, bend, tab, sel, tot_reads };
        hoist_rewrite_all_sites(kc, ins_pos, &rc, tab, sel);
    }
    skl2_xfree(in_loop);
    skl2_xfree(elig);
    skl2_xfree(bend);
}

enum { CFG_DOM_MAX = 1024, CFG_DOM_W = CFG_DOM_MAX / 64 };

static int32_t idom_step_reach(const CfgLive *cl, size_t nb, uint8_t reach[CFG_DOM_MAX])
{
    int32_t chg = 0;
    for (size_t p = 0u; p < nb; ++p) {
        if (!reach[p])
            continue;
        for (int32_t k = 0; k < 2; ++k) {
            int32_t s = cl->succ[p][k];
            if (s >= 0 && (size_t)s < nb && !reach[s]) {
                reach[s] = 1u;
                chg = 1;
            }
        }
    }
    return chg;
}

static int32_t idom_step_block_dom(const CfgLive *cl, sk_csz nb_nw_b[3],
    sk_cu8 reach[CFG_DOM_MAX], uint64_t dom[][CFG_DOM_W])
{
    size_t nb = nb_nw_b[0], nw = nb_nw_b[1], b = nb_nw_b[2];
    uint64_t nd[CFG_DOM_W];
    for (size_t w = 0u; w < nw; ++w)
        nd[w] = ~0ull;
    for (size_t p = 0u; p < nb; ++p) {
        if (!reach[p] || (cl->succ[p][0] != (int32_t)b && cl->succ[p][1] != (int32_t)b))
            continue;
        for (size_t w = 0u; w < nw; ++w)
            nd[w] &= dom[p][w];
    }
    nd[b >> 6u] |= (1ull << (b & 63u));
    if (memcmp(nd, dom[b], nw * sizeof(uint64_t)) == 0)
        return 0;
    memcpy(dom[b], nd, nw * sizeof(uint64_t));
    return 1;
}

static void idom_extract_tree(sk_csz nb_nw[2], sk_cu8 reach[CFG_DOM_MAX],
    uint64_t (*const dom)[CFG_DOM_W], sk_i16p idom, sk_u16p depth)
{
    size_t nb = nb_nw[0], nw = nb_nw[1];
    for (size_t b = 0u; b < nb; ++b) {
        if (!reach[b])
            continue;
        for (size_t w = 0u; w < nw; ++w)
            depth[b] = (uint16_t)(depth[b] + (uint16_t)__builtin_popcountll(dom[b][w]));
    }
    for (size_t b = 1u; b < nb; ++b) {
        if (depth[b] < 2u)
            continue;
        for (size_t d = 0u; d < nb; ++d) {
            if (d != b && (dom[b][d >> 6u] & (1ull << (d & 63u))) != 0u && depth[d] + 1u == depth[b]) {
                idom[b] = (int16_t)d;
                break;
            }
        }
    }
}

static void cfg_compute_idom(const CfgLive *cl, uint64_t dom[][CFG_DOM_W], sk_i16p idom, sk_u16p depth)
{
    size_t nb = cl->nb <= CFG_DOM_MAX ? cl->nb : 0u, nw = (nb + 63u) >> 6u;
    for (size_t b = 0u; b < cl->nb; ++b) {
        idom[b] = -1;
        depth[b] = 0u;
    }
    if (!nb)
        return;
    uint8_t reach[CFG_DOM_MAX] = { 1u };
    memset(dom, 0, nb * sizeof *dom);
    dom[0][0] = 1ull;
    for (size_t b = 1u; b < nb; ++b) {
        for (size_t w = 0u; w < nw; ++w)
            dom[b][w] = ~0ull;
    }
    for (int32_t chg = 1; chg;) {
        chg = idom_step_reach(cl, nb, reach);
        for (size_t b = 1u; b < nb; ++b) {
            size_t nb_nw_b[3] = { nb, nw, b };
            if (reach[b])
                chg |= idom_step_block_dom(cl, nb_nw_b, reach, dom);
        }
    }
    size_t nb_nw[2] = { nb, nw };
    idom_extract_tree(nb_nw, reach, dom, idom, depth);
}

typedef struct PathClobCtx {
    const CfgLive *cl;
    sk_crsp bwr;
    sk_cu64p buwr;
    size_t d, b;
    sk_u64p out_uc;
    sk_i32p out_lp;
} PathClobCtx;

typedef struct ClobBfsQueue {
    uint8_t vis[CFG_DOM_MAX];
    uint16_t q[CFG_DOM_MAX];
    size_t qt, nb, d;
} ClobBfsQueue;

static void enqueue_clob_preds(const CfgLive *cl, size_t target, ClobBfsQueue *bq)
{
    for (size_t p = 0u; p < bq->nb; ++p) {
        int32_t edge = cl->succ[p][0] == (int32_t)target || cl->succ[p][1] == (int32_t)target;
        if (p != bq->d && edge && !bq->vis[p]) {
            bq->vis[p] = 1u;
            bq->q[bq->qt++] = (uint16_t)p;
        }
    }
}

static RegSet cfg_path_clobber_ctx(const PathClobCtx *c)
{
    RegSet clob;
    rset_clear(&clob);
    uint64_t uc = 0ull;
    ClobBfsQueue bq;
    SK_ZERO(bq);
    bq.nb = c->cl->nb <= CFG_DOM_MAX ? c->cl->nb : 0u;
    bq.d = c->d;
    size_t qh = 0u;
    enqueue_clob_preds(c->cl, c->b, &bq);
    while (qh < bq.qt) {
        size_t x = bq.q[qh++];
        rset_or(&clob, &c->bwr[x]);
        if (c->buwr)
            uc |= c->buwr[x];
        enqueue_clob_preds(c->cl, x, &bq);
    }
    if (c->out_uc)
        *c->out_uc = uc;
    if (c->out_lp)
        *c->out_lp = (int32_t)bq.vis[c->b];
    return clob;
}

#define cfg_path_clobber_ex(cl, bwr, buwr, d, b, ouc, olp) \
    cfg_path_clobber_ctx(&(PathClobCtx){ (cl), (bwr), (buwr), (d), (b), (ouc), (olp) })


typedef struct RwUsesCtx {
    size_t idx, be;
    sk_crsp lout;
    uint32_t fr;
    int32_t rw;
} RwUsesCtx;

static int32_t rw_uses_check_slot(const OpGprSlot *sl, uint32_t rd, uint32_t fr, int32_t rw)
{
    if (sl->is_wr || *sl->reg >= 255u)
        return 0;
    if (*sl->reg == rd && sl->width == 1u) {
        if (rw)
            *sl->reg = fr;
        return 1;
    }
    return (rd >= *sl->reg && rd < *sl->reg + sl->width) ? -1 : 0;
}

static int32_t rw_uses_step_reads(sk_opp u, uint32_t rd, uint32_t fr, int32_t rw)
{
    if (!RS_HAS(u->reads, rd))
        return 0;
    if (u->pred != ISA_PT && RS_HAS(u->writes, rd))
        return -1;
    OpGprSlot sl[6];
    size_t sn = op_gpr_operands(u, sl);
    int32_t hit = 0;
    for (size_t s = 0u; s < sn; ++s) {
        int32_t rc = rw_uses_check_slot(&sl[s], rd, fr, rw);
        if (rc < 0)
            return -1;
        hit |= rc;
    }
    if (!hit)
        return -1;
    if (rw)
        opt_refresh_slots_rw(u, sl, sn);
    return 1;
}

static int32_t opt_try_rw_uses_ctx(sk_kcp kc, const RwUsesCtx *c)
{
    uint32_t rd = kc->ops[c->idx]->a, lr = 0u;
    int32_t killed = 0;
    for (size_t k = c->idx + 1u; k < c->be; ++k) {
        sk_opp u = kc->ops[k];
        int32_t rr = rw_uses_step_reads(u, rd, c->fr, c->rw);
        if (rr < 0)
            return 0;
        lr += (uint32_t)rr;
        if (u->pred != ISA_PT && RS_HAS(u->writes, rd))
            return 0;
        if (u->pred == ISA_PT && (RS_HAS(u->writes, rd) || u->is_exit)) {
            killed = 1;
            break;
        }
    }
    if (!lr || (!killed && rset_has(c->lout, rd)))
        return 0;
    if (c->rw)
        opt_set_mov(kc->ops[c->idx], rd);
    return 1;
}

#define opt_try_rw_uses(kc, idx, be, lout, fr, rw) \
    opt_try_rw_uses_ctx((kc), &(RwUsesCtx){ (idx), (be), (lout), (fr), (rw) })

