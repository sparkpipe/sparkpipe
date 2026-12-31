#pragma once

typedef struct OptBlkReq {
    CodeOp **blk;
    size_t n;
    sk_cu32p tot_reads;
    uint32_t blk_threads;
    const EntryDom *ed;
    sk_crsp kin, bwr, lin, lout;
    int32_t mode;
} OptBlkReq;
typedef const OptBlkReq *sk_coptblkreq_p;

typedef struct BlkOptState {
    sk_rsp wr_sub, rd_sub;
    sk_u32p def_uses;
    uint32_t def_uc[256], kz[256];
    sk_opp def_op[256], wide_def[256], ip_shf[256], pdef[7];
    CodeOp r_bsetp[256];
    int32_t wide_disp[256];
    uint8_t mov_imm_eq[256], wide_eq[256], wide_base[256], r_bool_p[256], r_bool_inv[256], r_bhas[256], p_inv[8];
    uint8_t can_cse[256], ur_of[256];
    WideUrDef wur[128];
    uint32_t r_bool_nz[256], r_bool_ver[256], ip_mask[256], p_ver[8], p_alias_ver[8];
    int8_t p_src[8];
} BlkOptState;
typedef const BlkOptState *sk_cblkoptstate_p;
typedef BlkOptState *sk_blkoptstate_p;

static void blk_compute_sub_sets(sk_coptblkreq_p req, sk_rsp wr_sub, sk_rsp rd_sub)
{
    RegSet cur_ws, cur_rs = *req->lout;
    rset_clear(&cur_ws);
    for (size_t ri = req->n; ri > 0u; --ri) {
        size_t i = ri - 1u;
        if (req->blk[i]->is_bar)
            rset_clear(&cur_ws);
        wr_sub[i] = cur_ws;
        rd_sub[i] = cur_rs;
        rset_or(&cur_ws, &req->blk[i]->writes);
        if (req->blk[i]->pred == ISA_PT)
            rset_sub(&cur_rs, &req->blk[i]->writes);
        rset_or(&cur_rs, &req->blk[i]->reads);
    }
}

static void blk_count_word_uses(sk_copp op, size_t idx, uint32_t wi, size_t cur_def[256],
    sk_u32p def_uses)
{
    for (uint64_t rm = op->reads.w[wi]; rm != 0u; rm &= rm - 1u) {
        uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(rm);
        if (r < 255u && cur_def[r] > 0u)
            def_uses[cur_def[r] - 1u]++;
    }
    (void)idx;
}

static void blk_track_word_defs(sk_copp op, size_t idx, uint32_t wi, size_t cur_def[256],
    sk_u8p def_killed)
{
    for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) {
        uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
        if (r >= 255u)
            continue;
        if (op->pred != ISA_PT) {
            cur_def[r] = 0u;
            continue;
        }
        if (cur_def[r] > 0u)
            def_killed[cur_def[r] - 1u] = 1u;
        cur_def[r] = idx + 1u;
    }
}

static void blk_compute_def_uses(sk_coptblkreq_p req, sk_u32p def_uses)
{
    size_t n_ = req->n;
    sk_oppp blk_ = req->blk;
    size_t cur_def[256] = {0};
    uint32_t blk_reads[256] = {0};
    sk_u8p def_killed = SK_Z1(n_ > 0u ? n_ : 1u);
    for (size_t i = 0u; i < n_; ++i) {
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            for (uint64_t rm = blk_[i]->reads.w[wi]; rm != 0u; rm &= rm - 1u) {
                uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(rm);
                if (r < 255u)
                    blk_reads[r]++;
            }
            blk_count_word_uses(blk_[i], i, wi, cur_def, def_uses);
            blk_track_word_defs(blk_[i], i, wi, cur_def, def_killed);
        }
    }
    for (size_t i = 0u; i < n_; ++i) {
        sk_opp op = blk_[i];
        if (!def_killed[i] && op->a < 255u && RS_HAS(op->writes, op->a))
            def_uses[i] += req->tot_reads[op->a] - blk_reads[op->a];
    }
    skl2_xfree(def_killed);
}

static void blk_init_opt_state(sk_blkoptstate_p st, sk_coptblkreq_p req)
{
    memset(st, 0, sizeof *st);
    size_t alloc_n = req->n > 0u ? req->n : 1u;
    st->def_uses = skl2_xcalloc(alloc_n, sizeof(uint32_t));
    st->wr_sub = skl2_xcalloc(alloc_n, sizeof(RegSet));
    st->rd_sub = skl2_xcalloc(alloc_n, sizeof(RegSet));
    blk_compute_sub_sets(req, st->wr_sub, st->rd_sub);
    blk_compute_def_uses(req, st->def_uses);
    memset(st->mov_imm_eq, 0xFF, sizeof st->mov_imm_eq);
    memset(st->wide_eq, 0xFF, sizeof st->wide_eq);
    memset(st->wide_base, 0xFF, sizeof st->wide_base);
    memset(st->r_bool_p, 0xFF, sizeof st->r_bool_p);
    memset(st->p_src, 0xFF, sizeof st->p_src);
    memset(st->can_cse, 1, sizeof st->can_cse);
    memset(st->ur_of, 0xFF, sizeof st->ur_of);
    for (uint32_t m = 0u; m < 128u; ++m)
        st->wur[m].ur = 0xFFu;
    opt_seed_entry_dom(req->ed, req->kin, req->bwr, req->lin, req->lout, req->mode,
        st->def_op, st->wide_def, st->wide_base, st->wide_disp, st->def_uc, st->kz, st->can_cse);
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (st->def_op[r] && st->def_op[r]->kind == OP_MOV_U && st->def_op[r]->b < 63u)
            st->ur_of[r] = (uint8_t)st->def_op[r]->b;
    }
}

static int32_t blk_fold_const_pred_guard(sk_opp op, sk_cblkoptstate_p st)
{
    if (op->pred >= 7u || st->pdef[op->pred] == NULL)
        return 0;
    sk_opp pd = st->pdef[op->pred];
    if (pd->kind != OP_ISETP_I || pd->b != ISA_RZ)
        return 0;
    if (pd->c < 1u || pd->c > 6u)
        return 0;
    int32_t pv = opt_eval_icmp(0u, pd->imm, pd->c, pd->flags != 0) ^ (op->pred_neg != 0);
    if (pv && op->kind != OP_LDGSTS128 && op->kind != OP_LDGSTS32) {
        op->preads &= (uint8_t)~(1u << op->pred);
        op->pred = ISA_PT;
        op->pred_neg = 0;
        return 0;
    }
    int32_t keep_sync = op->kind != OP_BRA && (op->is_bar || op->is_exit);
    if (pv || op->forced_wait || keep_sync)
        return 0;
    opt_clear_nop_mov(op);
    op->is_branch = 0u;
    op->is_store = 0u;
    op->var_lat = 0u;
    op->uwrites = 0u;
    op->target_label = NULL;
    rset_clear(&op->mem_addr_reads);
    return 1;
}

static void blk_prop_pred_mov(sk_opp op, sk_crsp wr_after, sk_cblkoptstate_p st)
{
    if (op->pred >= 7u || op->kind != OP_MOV_R || op->b >= 255u)
        return;
    sk_opp db = st->def_op[op->b];
    if (db && db->kind == OP_MOV_I) {
        if (!db->imm)
            op->b = ISA_RZ;
        else {
            op->kind = OP_MOV_I;
            op->imm = db->imm;
        }
        rset_clear(&op->reads);
        return;
    }
    int32_t db_mov = db != NULL && db->kind == OP_MOV_R && db->b != op->a;
    if (db_mov && (db->b == ISA_RZ || !rset_has(wr_after, db->b))) {
        op->b = db->b;
        opt_refresh_scalar_reads(op);
        return;
    }
    uint8_t eq_r = st->mov_imm_eq[op->b];
    if (eq_r < 255u && eq_r != op->a && !rset_has(wr_after, eq_r)) {
        op->b = eq_r;
        opt_refresh_scalar_reads(op);
    }
}

static int32_t blk_prop_one_scalar_slot(sk_copp op, sk_u32p slot, int32_t slow, sk_crsp wr_after,
    sk_cblkoptstate_p st)
{
    uint32_t r = *slot;
    if (r >= 255u)
        return 0;
    int32_t rz_mem_ok = !slow || op->kind == OP_STG || op->kind == OP_STS || op->kind == OP_LDS_W;
    sk_opp dr = st->def_op[r];
    if (dr && dr->kind == OP_MOV_I && !dr->imm && rz_mem_ok) {
        *slot = ISA_RZ;
        return 1;
    }
    if (dr && dr->kind == OP_MOV_R) {
        uint32_t src = dr->b;
        int32_t src_ok = !slow || (src == ISA_RZ ? rz_mem_ok : !rset_has(wr_after, src));
        if (src_ok) {
            *slot = src;
            return 1;
        }
        return 0;
    }
    if (st->mov_imm_eq[r] < 255u && (!slow || !rset_has(wr_after, st->mov_imm_eq[r]))) {
        *slot = st->mov_imm_eq[r];
        return 1;
    }
    uint8_t weq = st->wide_eq[r & ~1u];
    if (weq < 254u && (!slow || !rset_has(wr_after, (uint32_t)weq + (r & 1u)))) {
        *slot = (uint32_t)weq + (r & 1u);
        return 1;
    }
    return 0;
}

static int32_t blk_try_self_scalar_cse(sk_opp op, sk_cblkoptstate_p st)
{
    sk_opp da = st->def_op[op->a];
    if (!da || RS_HAS(op->reads, op->a))
        return 0;
    if (!(op->kind == OP_MOV_I && da->kind == OP_MOV_I && op->imm == da->imm) && !opt_pure_cse_eq(op, da))
        return 0;
    opt_set_mov(op, op->a);
    return 1;
}

static void blk_cse_pt_scalar(sk_opp op, sk_blkoptstate_p st, int32_t mode)
{
    uint32_t a_ = op->a;
    if (a_ >= 255u || !RS_HAS(op->writes, a_) || blk_try_self_scalar_cse(op, st))
        return;
    for (uint32_t k = 0u; k < 255u; ++k) {
        if (k == a_ || !st->def_op[k] || !st->can_cse[k])
            continue;
        if (op->kind == OP_MOV_I && st->def_op[k]->kind == OP_MOV_I && op->imm == st->def_op[k]->imm && op->imm) {
            st->mov_imm_eq[a_] = (uint8_t)k;
            return;
        }
        if ((mode >= 1 || (op->kind != OP_SEL_I && op->kind != OP_SEL_R)) && opt_pure_cse_eq(op, st->def_op[k])) {
            opt_set_mov(op, k);
            return;
        }
    }
}

static void blk_run_pt_alu(sk_opp op, sk_crsp wr_after, sk_blkoptstate_p st, sk_coptblkreq_p req)
{
    sk_u32p kz_ = st->kz, def_uc_ = st->def_uc;
    size_t sn = 0u;
    int32_t slow = 0, changed = 0;
    sk_u32p sl = opt_scalar_slots(op, &sn, &slow);
    for (size_t s = 0u; s < sn; ++s) {
        if (blk_prop_one_scalar_slot(op, &sl[s], slow, wr_after, st))
            changed = 1;
    }
    if (changed) {
        if (op->kind == OP_MOV_R && op->b == ISA_RZ)
            SMOV_RZ(op);
        else
            opt_refresh_scalar_reads(op);
    }
    if (op->kind == OP_SHF_R_I && op->flags && (reg_kz(kz_, op->c) & 0x80000000u) != 0u)
        op->flags = 0;
    opt_fold_ip_shf(op, st->ip_shf, st->ip_mask);
    opt_peephole_alu(op, st->def_op, def_uc_, kz_, st->pdef, st->can_cse, req->mode);
    opt_apply_kz(op, kz_, st->def_op, def_uc_, req->blk_threads);
    opt_try_fuse_int_add(op, st->def_op, def_uc_, kz_);
    opt_try_fuse_lop3(op, st->def_op, def_uc_);
    blk_cse_pt_scalar(op, st, req->mode);
}

typedef struct WideStepRes {
    int32_t w_op, is_w64, new_weq, new_wb, new_wd;
    WideUrDef nwur;
} WideStepRes;

static int32_t is_wide_def_candidate(sk_copp op)
{
    OpKind kind_ = op->kind;
    if (op->pred != ISA_PT || op->a >= 254u || (op->a & 1u))
        return 0;
    if (kind_ == OP_IMAD_WIDE_I || kind_ == OP_IMAD_WIDE_R || kind_ == OP_IADD64)
        return 1;
    return kind_ == OP_LDC && op->c == 64u;
}

static void blk_match_wide_cse(sk_opp op, sk_blkoptstate_p st, WideStepRes *wr)
{
    uint32_t a_ = op->a;
    sk_opp wa = st->wide_def[a_];
    int32_t zero_mul = op->kind == OP_IMAD_WIDE_I && (op->b == ISA_RZ || !op->imm);
    if (zero_mul && op->c < 254u && op->c != a_) {
        wr->new_weq = (int32_t)op->c;
        return;
    }
    if (wa && opt_wide_cse_eq(wa, op)) {
        opt_set_mov(op, a_);
        wr->is_w64 = 0;
        return;
    }
    for (uint32_t k = 0u; k < 254u; k += 2u) {
        if (k != a_ && st->wide_def[k] && opt_wide_cse_eq(st->wide_def[k], op)) {
            wr->new_weq = (int32_t)k;
            return;
        }
    }
}

static void blk_analyze_wide_op(size_t idx, sk_coptblkreq_p req, sk_blkoptstate_p st, WideStepRes *wr)
{
    sk_opp op = req->blk[idx];
    wr->w_op = is_wide_def_candidate(op);
    wr->is_w64 = wr->w_op && !unit_in_rset(&op->reads, op->a, 2u);
    wr->new_weq = -1;
    wr->new_wb = -1;
    wr->new_wd = 0;
    wr->nwur = (WideUrDef){ 0xFFu, 0u, 0u, 0ll };
    int32_t is_inp = req->mode >= 1 && wr->w_op && op->kind == OP_IMAD_WIDE_I && op->c == op->a;
    if (wr->w_op)
        opt_match_wide_disp(op, st->def_op, st->kz, st->wide_def, st->wide_base, st->wide_disp,
            req->mode, (wr->is_w64 && req->mode >= 1) || is_inp, &wr->new_wb, &wr->new_wd);
    if (wr->w_op && req->mode >= 1)
        opt_match_wide_ur(op, st->def_op, st->kz, st->ur_of, st->wur, st->wide_base, st->wide_disp,
            wr->is_w64, wr->is_w64 || is_inp, &wr->new_weq, &wr->new_wb, &wr->new_wd);
    if ((wr->is_w64 || is_inp) && wr->new_wb == (int32_t)op->a) {
        if (opt_try_fold_inplace_wide(req->blk, idx, req->n, req->lout, wr->new_wd))
            wr->is_w64 = 0;
        wr->new_wb = -1;
    }
    if (wr->is_w64 && wr->new_weq < 0)
        blk_match_wide_cse(op, st, wr);
}

static void blk_build_wide_ur_def(sk_copp op, sk_cblkoptstate_p st, WideStepRes *wr)
{
    uint32_t c_ = op->c;
    if (!wr->is_w64 || wr->new_weq >= 0 || op->kind != OP_IMAD_WIDE_I)
        return;
    if (c_ >= 254u || (c_ & 1u))
        return;
    uint8_t cu = st->ur_of[c_];
    if (cu >= 62u || (cu & 1u) || st->ur_of[c_ + 1u] != cu + 1u)
        return;
    opt_canon_wide_idx(op->b, op->imm, st->def_op, st->kz, &wr->nwur.idx, &wr->nwur.sc, &wr->nwur.off);
    if (wr->nwur.idx != op->a && wr->nwur.idx != op->a + 1u)
        wr->nwur.ur = cu;
}

static void blk_bump_written_preds(uint8_t pwrites, sk_blkoptstate_p st)
{
    for (uint32_t p = 0u; p < 7u; ++p) {
        if ((pwrites & (1u << p)) == 0u)
            continue;
        st->p_ver[p]++;
        st->p_src[p] = -1;
        st->pdef[p] = NULL;
    }
}

static void blk_kill_wur_tags(uint64_t uwrites, sk_blkoptstate_p st, sk_u8p new_ur)
{
    for (uint32_t m = 0u; m < 127u; ++m) {
        if (st->wur[m].ur < 62u && (uwrites & (3ull << st->wur[m].ur)) != 0u)
            st->wur[m].ur = 0xFFu;
    }
    if (*new_ur < 64u && (uwrites & (1ull << *new_ur)) != 0u)
        *new_ur = 0xFFu;
}

static void blk_kill_pred_ureg_defs(sk_copp op, sk_blkoptstate_p st, sk_u8p new_ur)
{
    if (op->pwrites)
        blk_bump_written_preds(op->pwrites, st);
    if (!op->pwrites && !op->uwrites)
        return;
    for (uint32_t k = 0u; k < 255u; ++k) {
        sk_opp dk = st->def_op[k];
        if (dk && ((dk->preads & op->pwrites) != 0u || (dk->ureads & op->uwrites)))
            st->def_op[k] = NULL;
        if (st->ur_of[k] < 64u && (op->uwrites & (1ull << st->ur_of[k])) != 0u)
            st->ur_of[k] = 0xFFu;
    }
    blk_kill_wur_tags(op->uwrites, st, new_ur);
}

static void blk_kill_scalar_dependents(uint32_t w, sk_blkoptstate_p st)
{
    for (uint32_t k = 0u; k < 255u; ++k) {
        if (st->r_bhas[k] && rset_has(&st->r_bsetp[k].reads, w))
            st->r_bhas[k] = 0u;
        if (st->def_op[k] && rset_has(&st->def_op[k]->reads, w))
            st->def_op[k] = NULL;
        if (st->mov_imm_eq[k] == w)
            st->mov_imm_eq[k] = 0xFFu;
    }
}

static void blk_kill_wide_dependents(uint32_t w, sk_blkoptstate_p st)
{
    blk_kill_scalar_dependents(w, st);
    for (uint32_t k = 0u; k < 254u; k += 2u) {
        if (st->wide_def[k] && rset_has(&st->wide_def[k]->reads, w))
            st->wide_def[k] = NULL;
        if (st->wide_eq[k] == (w & ~1u))
            st->wide_eq[k] = 0xFFu;
        if (st->wide_base[k] == (w & ~1u))
            st->wide_base[k] = 0xFFu;
    }
}

static void blk_kill_single_gpr_write(uint32_t w, sk_blkoptstate_p st)
{
    st->def_op[w] = NULL;
    st->def_uc[w] = 0u;
    st->kz[w] = 0u;
    st->mov_imm_eq[w] = 0xFFu;
    st->r_bool_p[w] = 0xFFu;
    st->r_bhas[w] = 0u;
    st->can_cse[w] = 1u;
    st->ur_of[w] = 0xFFu;
    st->wide_def[w & ~1u] = NULL;
    st->wide_eq[w & ~1u] = 0xFFu;
    st->wide_base[w & ~1u] = 0xFFu;
    st->wur[w >> 1u].ur = 0xFFu;
    for (uint32_t m = 0u; m < 127u; ++m) {
        if (st->wur[m].ur < 62u && st->wur[m].idx == w)
            st->wur[m].ur = 0xFFu;
    }
    for (uint32_t p = 0u; p < 7u; ++p) {
        if (st->pdef[p] && rset_has(&st->pdef[p]->reads, w))
            st->pdef[p] = NULL;
    }
    blk_kill_wide_dependents(w, st);
}


static void blk_record_bool_sel(sk_copp op, sk_blkoptstate_p st)
{
    uint32_t c_ = op->c;
    uint32_t a_ = op->a;
    if (op->kind != OP_SEL_I || op->b != ISA_RZ || !op->imm || c_ >= 7u)
        return;
    st->r_bool_p[a_] = (uint8_t)c_;
    st->r_bool_inv[a_] = (uint8_t)(op->flags ? 0u : 1u);
    st->r_bool_nz[a_] = op->imm;
    st->r_bool_ver[a_] = st->p_ver[c_];
    sk_opp bp = st->pdef[c_];
    if (!bp || bp->forced_wait)
        return;
    int32_t ic_ok = bp->kind == OP_ISETP_I && bp->c >= 1u && bp->c <= 6u,
        rc_ok = bp->kind == OP_ISETP_R && bp->d >= 1u && bp->d <= 6u;
    if (ic_ok || rc_ok) {
        st->r_bsetp[a_] = *bp;
        st->r_bhas[a_] = 1u;
    }
}

static void blk_record_scalar_def(sk_opp op, size_t idx, uint32_t new_kz, uint8_t new_ur, sk_blkoptstate_p st)
{
    uint32_t a_ = op->a;
    if (op->pred != ISA_PT || op->is_store || op->is_bar)
        return;
    if (op->is_branch || op->is_exit || !is_single_gpr_wr(op))
        return;
    int32_t can_def = !op->var_lat || (op->kind == OP_LDC && op->c == 32u) || op->kind == OP_S2R;
    st->kz[a_] = new_kz;
    st->can_cse[a_] = 1u;
    st->ur_of[a_] = new_ur;
    if (can_def && !RS_HAS(op->reads, a_)) {
        st->def_op[a_] = op;
        st->def_uc[a_] = st->def_uses[idx];
        blk_record_bool_sel(op, st);
    }
}

static uint8_t blk_next_ureg_tag(sk_copp op, sk_cblkoptstate_p st)
{
    if (op->pred != ISA_PT)
        return 0xFFu;
    if (op->kind == OP_MOV_U && op->b < 63u)
        return (uint8_t)op->b;
    return (op->kind == OP_MOV_R && op->b < 255u) ? st->ur_of[op->b] : 0xFFu;
}

static void blk_commit_wide_res(sk_opp op, sk_blkoptstate_p st, const WideStepRes *wr)
{
    uint32_t a_ = op->a;
    if (!wr->is_w64 && !(wr->w_op && wr->new_wb >= 0 && wr->new_wb != (int32_t)a_))
        return;
    if (wr->new_wb >= 0) {
        st->wide_base[a_] = (uint8_t)wr->new_wb;
        st->wide_disp[a_] = wr->new_wd;
    }
    if (!wr->is_w64)
        return;
    if (wr->new_weq >= 0)
        st->wide_eq[a_] = (uint8_t)wr->new_weq;
    else {
        st->wide_def[a_] = op;
        st->wur[a_ >> 1u] = wr->nwur;
    }
}

static void blk_finish_op_state(size_t i, sk_cu32 pinfo[3], WideStepRes *wr,
    sk_coptblkreq_p req, sk_blkoptstate_p st)
{
    sk_opp op = req->blk[i];
    int32_t pcse = (int32_t)pinfo[0];
    uint32_t new_kz = op->pred == ISA_PT ? opt_op_kz(op, st->kz, req->blk_threads) : 0u,
        new_pd = op->a, new_pver = pcse == 1 ? st->p_ver[pinfo[1]] : 0u;
    blk_build_wide_ur_def(op, st, wr);
    uint8_t new_ur = blk_next_ureg_tag(op, st);
    blk_kill_pred_ureg_defs(op, st, &new_ur);
    if (pcse == 1) {
        st->p_src[new_pd] = (int8_t)pinfo[1];
        st->p_inv[new_pd] = (uint8_t)pinfo[2];
        st->p_alias_ver[new_pd] = new_pver;
    }
    opt_update_ip_shf(op, st->def_op, st->ip_shf, st->ip_mask);
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) {
            uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
            if (w < 255u)
                blk_kill_single_gpr_write(w, st);
        }
    }
    if (opt_is_setp_op(op) && !pcse)
        st->pdef[op->a] = op;
    blk_commit_wide_res(op, st, wr);
    blk_record_scalar_def(op, i, new_kz, new_ur, st);
}

static void blk_step_one_op(size_t i, sk_coptblkreq_p req, sk_blkoptstate_p st)
{
    sk_opp op = req->blk[i];
    if (op->kind == OP_LABEL || op->kind == OP_BSSY)
        return;
    opt_rewrite_pred_alias(op, st->p_src, st->p_inv, st->p_ver, st->p_alias_ver);
    if (blk_fold_const_pred_guard(op, st))
        return;
    opt_wide_peephole(op, &st->wr_sub[i], &st->rd_sub[i], st->def_op, st->wide_def, st->def_uc, req->tot_reads,
        st->mov_imm_eq, st->wide_base, st->wide_disp, st->wide_eq, st->kz, req->mode);
    blk_prop_pred_mov(op, &st->wr_sub[i], st);
    if (op->pred == ISA_PT)
        blk_run_pt_alu(op, &st->wr_sub[i], st, req);
    WideStepRes wr;
    blk_analyze_wide_op(i, req, st, &wr);
    uint32_t new_psrc = 0u;
    uint8_t new_pinv = 0u;
    int32_t pcse = opt_try_pred_cse(op, st->pdef, st->r_bool_p, st->r_bool_inv, st->r_bool_nz, st->r_bool_ver,
        st->p_ver, st->r_bhas, st->r_bsetp, &new_psrc, &new_pinv);
    if (op->pred == ISA_PT && op->kind == OP_MOV_R && op->a == op->b) {
        if (op->a < 255u && st->def_op[op->a] != NULL)
            st->def_uc[op->a] += st->def_uses[i];
        return;
    }
    uint32_t pinfo[3] = { (uint32_t)pcse, new_psrc, new_pinv };
    blk_finish_op_state(i, pinfo, &wr, req, st);
}

static void opt_process_blk_ctx(sk_coptblkreq_p req)
{
    BlkOptState st;
    blk_init_opt_state(&st, req);
    for (size_t i = 0u; i < req->n; ++i)
        blk_step_one_op(i, req, &st);
    skl2_xfree(st.rd_sub);
    skl2_xfree(st.wr_sub);
    skl2_xfree(st.def_uses);
}

#define opt_process_block(blk, n, tr, bt, ed, kin, bwr, lin, lout, mode) \
    opt_process_blk_ctx(&(OptBlkReq){ (blk), (n), (tr), (bt), (ed), (kin), (bwr), (lin), (lout), (mode) })

static sk_opp bra_target_first_op(sk_ckcp kc, const sk_mpp lbl_pos, sk_cstr lbl)
{
    size_t lp = (size_t)(uintptr_t)skl2_map_get(lbl_pos, lbl);
    if (!lp)
        return NULL;
    size_t j = lp - 1u;
    while (j < kc->op_len && kc->ops[j]->kind == OP_LABEL)
        j++;
    return j < kc->op_len ? kc->ops[j] : NULL;
}

static int32_t seen_has_target(sk_cstr const *seen, int32_t count, sk_cstr lbl)
{
    for (int32_t s = 0; s <= count; ++s) {
        if (skl2_streq(seen[s], lbl))
            return 1;
    }
    return 0;
}

static void opt_thread_bra(sk_kcp kc, const sk_mpp lbl_pos, sk_opp op)
{
    sk_cstr seen[8];
    for (int32_t h = 0; h < 8 && op->kind == OP_BRA && op->target_label != NULL; ++h) {
        seen[h] = op->target_label;
        sk_opp t = bra_target_first_op(kc, lbl_pos, op->target_label);
        if (!t)
            break;
        int32_t t_plain = t->pred == ISA_PT && !t->forced_wait;
        if (t->kind == OP_BRA && t_plain && t->target_label) {
            if (!seen_has_target(seen, h, t->target_label)) {
                op->target_label = t->target_label;
                continue;
            }
        } else if (t->kind == OP_EXIT && t_plain && op->pred == ISA_PT && !op->forced_wait) {
            op->kind = OP_EXIT;
            op->target_label = NULL;
            op->is_branch = 0u;
            op->is_exit = 1u;
        }
        break;
    }
}


static void cfg_push_live_idx(sk_u8p live, sk_szp q, sk_szp qt, size_t idx)
{
    if (!live[idx]) {
        live[idx] = 1u;
        q[(*qt)++] = idx;
    }
}


static void cfg_mark_reachable(sk_ckcp kc, const sk_mpp lbl_pos, sk_csz *bsync_of,
    sk_u8p dead)
{
    size_t op_len_ = kc->op_len;
    sk_szp q = skl2_xmalloc(op_len_ * sizeof(size_t));
    sk_u8p live = SK_Z1(op_len_);
    size_t qh = 0u, qt = 0u;
    cfg_push_live_idx(live, q, &qt, 0u);
    while (qh < qt) {
        size_t i = q[qh++];
        sk_opp op = kc->ops[i];
        if (op->kind == OP_BSSY && bsync_of[i] < op_len_)
            cfg_push_live_idx(live, q, &qt, bsync_of[i]);
        if (!(op->kind != OP_BRA || !op->target_label)) {
            size_t lp = (size_t)(uintptr_t)skl2_map_get(lbl_pos, op->target_label);
            if (lp > 0u)
                cfg_push_live_idx(live, q, (&qt), lp - 1u);
        }
        if (!((op->kind == OP_BRA || op->kind == OP_EXIT) && op->pred == ISA_PT) && i + 1u < op_len_)
            cfg_push_live_idx(live, q, &qt, i + 1u);
    }
    for (size_t i = 0u; i < op_len_; ++i)
        dead[i] = (uint8_t)(!live[i]);
    skl2_xfree(live);
    skl2_xfree(q);
}

static void cfg_drop_fallthrough_bra(sk_ckcp kc, sk_u8p dead)
{
    for (size_t i = 0u; i < kc->op_len; ++i) {
        sk_opp op = kc->ops[i];
        if (dead[i] || op->kind != OP_BRA || op->forced_wait)
            continue;
        for (size_t j = i + 1u; j < kc->op_len; ++j) {
            if (dead[j])
                continue;
            if (kc->ops[j]->kind != OP_LABEL)
                break;
            if (skl2_streq(kc->ops[j]->label, op->target_label)) {
                dead[i] = 1u;
                break;
            }
        }
    }
}

static void cfg_compact_live_ops(sk_kcp kc, sk_cu8p dead)
{
    Skl2Map used_lbl;
    skl2_map_init(&used_lbl);
    for (size_t i = 0u; i < kc->op_len; ++i) {
        if (!dead[i] && kc->ops[i]->is_branch && kc->ops[i]->target_label != NULL)
            SK_MS(used_lbl, kc->ops[i]->target_label, (sk_vp)1);
    }
    size_t w = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        if (dead[i])
            continue;
        if (kc->ops[i]->kind == OP_LABEL && !SK_MH(used_lbl, kc->ops[i]->label))
            continue;
        kc->ops[w++] = kc->ops[i];
    }
    kc->op_len = w;
    SK_MF(used_lbl);
}

static void opt_clean_cfg(sk_kcp kc)
{
    for (int32_t pass = 0; pass < 2 && kc->op_len > 0u; ++pass) {
        Skl2Map lbl_pos;
        skl2_map_init(&lbl_pos);
        sk_szp bsync_of = skl2_xmalloc(kc->op_len * sizeof(size_t));
        sk_u8p dead = SK_Z1(kc->op_len);
        size_t open_b[SKL2_BSSY_MAX_DEPTH] = {0};
        for (size_t i = 0u; i < kc->op_len; ++i) {
            bsync_of[i] = kc->op_len;
            sk_opp op = kc->ops[i];
            if (op->kind == OP_LABEL)
                skl2_map_set((&lbl_pos), op->label, (sk_vp)(uintptr_t)(i + 1u));
            else if (op->kind == OP_BSSY && op->a < SKL2_BSSY_MAX_DEPTH)
                open_b[op->a] = i + 1u;
            else if (op->kind == OP_BSYNC && op->a < SKL2_BSSY_MAX_DEPTH && open_b[op->a] > 0u) {
                bsync_of[open_b[op->a] - 1u] = i;
                open_b[op->a] = 0u;
            }
        }
        for (size_t i = 0u; i < kc->op_len; ++i)
            opt_thread_bra(kc, &lbl_pos, kc->ops[i]);
        cfg_mark_reachable(kc, &lbl_pos, bsync_of, dead);
        cfg_drop_fallthrough_bra(kc, dead);
        cfg_compact_live_ops(kc, dead);
        SK_MF(lbl_pos);
        skl2_xfree(bsync_of);
        skl2_xfree(dead);
    }
}

typedef struct CfgLive {
    size_t nb, *bb_s, *bb_e;
    int32_t (*succ)[2];
    RegSet *lin, *lout;
    sk_u8p plout;
} CfgLive;

