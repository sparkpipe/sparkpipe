#pragma once

typedef struct CallFind {
    sk_cstr n1, n2;
    int32_t found;
} CallFind;

static void find_call_expr_cb(sk_cexp e, sk_vp ctx)
{
    CallFind *cf = (CallFind *)ctx;
    if (e->kind == EXPR_CALL && (SK_SVEQ(e, cf->n1) || SK_SVEQ(e, cf->n2)))
        cf->found = 1;
}

static int32_t find_call_stmt_cb(sk_cstp st, sk_vp ctx)
{
    skl2_walk_stmt_exprs(st, 0, find_call_expr_cb, ctx);
    return ((CallFind *)ctx)->found;
}

static int32_t body_has_call(sk_cslp stmts, sk_cstr n1, sk_cstr n2)
{
    CallFind cf = { n1, n2, 0 };
    return skl2_walk_stmts(stmts, find_call_stmt_cb, &cf);
}

static int32_t op_is_int32_pipe(sk_copp op)
{
    switch (op->kind) {
    case OP_IADD3_R:
    case OP_IADD3_I:
    case OP_LOP3_R:
    case OP_LOP3_I:
    case OP_SHF_R_I:
    case OP_SHF_R_R:
    case OP_SHF_L_I:
    case OP_SHF_L_R:
        return 1;
    default:
        return 0;
    }
}

static uint8_t op_mem_space(sk_copp op)
{
    switch (op->kind) {
    case OP_LDG:
    case OP_LDG256:
    case OP_STG:
    case OP_STG256:
    case OP_ATOMG_U32:
    case OP_ATOMG_CAS_U64:
    case OP_ATOMG_FP:
    case OP_REDG_FP:
        return 1u;
    case OP_LDS_W:
    case OP_LDSM_X4:
    case OP_LDSM_X2:
    case OP_STS:
    case OP_SYNCS_EXCH64:
    case OP_SYNCS_ARRIVE_TX:
    case OP_SYNCS_TRYWAIT:
        return 2u;
    case OP_LDGSTS128:
    case OP_LDGSTS32:
    case OP_LD_GEN32:
    case OP_UTMALDG_2D:
        return 3u;
    default:
        return 0u;
    }
}

static int32_t op_reuse_slots(sk_copp op, uint32_t s[3])
{
    uint32_t b_ = op->b, c_ = op->c;
    s[0] = ISA_RZ;
    s[1] = ISA_RZ;
    s[2] = ISA_RZ;
    if (op->pred != ISA_PT)
        return 0;
    switch (op->kind) {
    case OP_FFMA_R: case OP_IADD3_R: case OP_IMAD_R: case OP_LOP3_R: case OP_SHF_L_R:
        s[0] = b_;
        s[1] = c_;
        s[2] = op->d;
        return 1;
    case OP_FFMA_I: case OP_IADD3_I: case OP_IMAD_I: case OP_LOP3_I: case OP_SHF_L_I: case OP_PRMT_I: case OP_FADD_R:
        s[0] = b_;
        s[2] = c_;
        return 1;
    case OP_SHF_R_R:
        s[1] = b_;
        s[2] = c_;
        return 1;
    case OP_SHF_R_I:
        s[2] = c_;
        return 1;
    case OP_IMAD_WIDE_R: case OP_ISETP_R: case OP_FSETP_R: case OP_SEL_R: case OP_FMUL_R: case OP_FMNMX_R:
    case OP_F2FP_BF16_PACK: case OP_F2FP_E4M3_PACK: case OP_F2FP_E2M1_PACK: case OP_HMUL2_BF16_R:
        s[0] = b_;
        s[1] = c_;
        return 1;
    case OP_IMAD_WIDE_I: case OP_ISETP_I: case OP_FSETP_I: case OP_SEL_I: case OP_FADD_I: case OP_FMUL_I:
    case OP_HMUL2_BF16_I:
        s[0] = b_;
        return 1;
    case OP_F2FP_E2M1_UNPACK: case OP_F2FP_E4M3_UNPACK:
        s[1] = b_;
        return 1;
    case OP_HADD2_F32_HALF:
        s[2] = b_;
        return 1;
    default:
        return 0;
    }
}

static int32_t is_zero_gpr_uni_mov(sk_copp m)
{
    OpKind kind_ = m->kind;
    if (m->var_lat || m->pred != ISA_PT)
        return 0;
    if (kind_ == OP_MOV_U || kind_ == OP_MOV_I || is_prol_uni_op(kind_))
        return 1;
    return kind_ == OP_UISETP_R || kind_ == OP_UISETP_I;
}

static uint32_t perm_lop3_lut(uint32_t lut, int32_t p0, int32_t p1, int32_t p2)
{
    uint32_t r = 0u;
    for (int32_t m = 0; m < 8; ++m) {
        int32_t v[3];
        v[p0] = (m >> 2) & 1;
        v[p1] = (m >> 1) & 1;
        v[p2] = m & 1;
        if ((lut >> ((v[0] << 2) | (v[1] << 1) | v[2])) & 1u)
            r |= 1u << m;
    }
    return r;
}

static int32_t count_reuse_s(sk_cu32 ls[3], sk_crsp lwr, sk_cu32 s[3])
{
    int32_t h = 0;
    for (int32_t k = 0; k < 3; ++k) {
        if (s[k] < 255u && s[k] == ls[k] && !rset_has(lwr, s[k]))
            h++;
    }
    return h;
}

static int32_t commute_tri_reuse(sk_opp op, sk_cu32 ls[3], sk_crsp lwr, int32_t apply, int32_t best)
{
    static sk_cu8 kP[5][3] = { {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0} };
    uint32_t o[3] = { op->b, op->c, op->d };
    int32_t ng[3] = { op->flags & 1, (op->flags >> 1) & 1, 0 }, bi = -1;
    for (int32_t p = 0; p < 5; ++p) {
        if (op->kind == OP_IADD3_R && ng[kP[p][2]])
            continue;
        uint32_t t[3] = { o[kP[p][0]], o[kP[p][1]], o[kP[p][2]] };
        int32_t h = count_reuse_s(ls, lwr, t);
        if (h > best) {
            best = h;
            bi = p;
        }
    }
    if (apply && bi >= 0) {
        op->b = o[kP[bi][0]];
        op->c = o[kP[bi][1]];
        op->d = o[kP[bi][2]];
        if (op->kind == OP_LOP3_R)
            op->e = perm_lop3_lut(op->e, kP[bi][0], kP[bi][1], kP[bi][2]);
        else
            op->flags = ng[kP[bi][0]] | (ng[kP[bi][1]] << 1);
    }
    return best;
}

static int32_t op_swap_slot_idx(sk_copp op)
{
    int32_t flags_ = op->flags;
    switch (op->kind) {
    case OP_FFMA_R: case OP_FMUL_R: case OP_IMAD_R: case OP_IMAD_WIDE_R:
    case OP_HMUL2_BF16_R: case OP_ISETP_R: case OP_FSETP_R: case OP_SEL_R:
        return 1;
    case OP_FMNMX_R:
        return (flags_ & 6) == 0 ? 1 : 0;
    case OP_FADD_R:
        return ((flags_ & 7) == 0 || (flags_ & 7) == 3) ? 2 : 0;
    case OP_IADD3_I:
        return !flags_ ? 2 : 0;
    case OP_IMAD_I:
        return op->imm == 1u ? 2 : 0;
    case OP_LOP3_I:
        return 2;
    default:
        return 0;
    }
}

static int32_t op_commute_reuse(sk_opp op, sk_cu32 ls[3], sk_crsp lwr, int32_t apply)
{
    OpKind kind_ = op->kind;
    uint32_t s[3];
    if (!op_reuse_slots(op, s))
        return 0;
    int32_t best = count_reuse_s(ls, lwr, s);
    if ((kind_ == OP_IADD3_R && (op->flags & ~3) == 0) || kind_ == OP_LOP3_R)
        return commute_tri_reuse(op, ls, lwr, apply, best);
    int32_t q = op_swap_slot_idx(op);
    if (!q)
        return best;
    uint32_t t[3] = { s[0], s[1], s[2] }, tmp = t[0];
    t[0] = t[q];
    t[q] = tmp;
    int32_t h = count_reuse_s(ls, lwr, t);
    if (h > best) {
        best = h;
        if (apply) {
            uint32_t r = op->b;
            op->b = op->c;
            op->c = r;
            if (kind_ == OP_ISETP_R || kind_ == OP_FSETP_R)
                op->d = commute_cmp_code(op->d);
            else if (kind_ == OP_SEL_R)
                op->flags ^= 1;
            else if (kind_ == OP_LOP3_I)
                op->d = perm_lop3_lut(op->d, 2, 1, 0);
        }
    }
    return best;
}


static int32_t op_fast_pred_read(sk_copp op)
{
    OpKind kind_ = op->kind;
    if (op->pred != ISA_PT)
        return 0;
    if (kind_ == OP_SEL_I || kind_ == OP_SEL_R)
        return 1;
    return kind_ == OP_ISETP_R || kind_ == OP_ISETP_I;
}

static int32_t op_base_stall(sk_copp op)
{
    if (op->kind == OP_LDGDEPBAR)
        return 1;
    return (op->is_exit || op->is_branch || op->is_bar) ? 5 : 1;
}

typedef struct SchedEdge {
    size_t to;
    int32_t lat;
    struct SchedEdge *next;
} SchedEdge;
typedef SchedEdge *sk_schededge_p;

typedef struct SchedBlkReq {
    CodeOp **block;
    size_t n;
    CodeOp **out;
    sk_copp term;
    int32_t allow_reuse, post_phys;
} SchedBlkReq;

typedef struct SchedQueueCtx {
    CodeOp **block;
    sk_ci32p earliest, height;
    uint32_t last_s[3];
    RegSet last_wr;
    int32_t cur_cycle, allow_reuse, has_ls, min_l, max_h, hwin;
} SchedQueueCtx;

static int32_t sched_raw_dep_lat(sk_copp oi, sk_copp oj)
{
    int32_t raw_g = RS_INT(oi->writes, oj->reads) || RS_INT(oi->writes, oj->mem_addr_reads);
    if (!raw_g && (oi->uwrites & oj->ureads) == 0u)
        return 0;
    if (oi->var_lat) {
        if (oi->kind == OP_LDG || oi->kind == OP_LDG256)
            return 36;
        return !RS_EMP(oi->mem_addr_reads) ? 20 : 14;
    }
    if (RS_INT(oj->mem_addr_reads, oi->writes))
        return (int32_t)oi->fixed_lat + 1;
    int32_t same_fp = oi->pipe == PIPE_FP32 && oj->pipe == PIPE_FP32;
    if (same_fp || (op_is_int32_pipe(oi) && op_is_int32_pipe(oj)))
        return 4;
    if (oj->pipe == PIPE_MMA && oi->pipe != PIPE_MMA)
        return (int32_t)oi->fixed_lat + 3;
    return (int32_t)oi->fixed_lat;
}

static int32_t sched_war_dep_lat(sk_copp oi, sk_copp oj)
{
    int32_t g_war = RS_INT(oi->reads, oj->writes) || RS_INT(oi->mem_addr_reads, oj->writes),
        u_war = (oi->ureads & oj->uwrites) != 0u, p_war = (oi->preads & oj->pwrites) != 0u;
    if (!g_war && !u_war && !p_war)
        return 0;
    int32_t slow_r = (oi->var_lat || oi->kind == OP_R2UR) && RS_INT(oi->reads, oj->writes),
        slow_p = (oi->var_lat || !RS_EMP(oi->mem_addr_reads)) && p_war,
        hi_w = RS_INT(oi->mem_addr_reads, oj->writes) || u_war || slow_r || slow_p, war = hi_w ? 6 : 1;
    if (oi->pipe == PIPE_MMA && (RS_INT(oi->reads, oj->writes) || u_war))
        war = oi->kind == OP_HMMA ? 10 : 18;
    return war;
}

static int32_t sched_pair_lat(sk_copp oi, uint8_t msi, sk_copp oj)
{
    int32_t lat = sched_raw_dep_lat(oi, oj);
    if ((oi->pwrites & oj->preads))
        lat = imax(lat, op_fast_pred_read(oj) ? 5 : 13);
    lat = imax(lat, sched_war_dep_lat(oi, oj));
    int32_t waw = RS_INT(oi->writes, oj->writes) || (oi->uwrites & oj->uwrites) != 0u;
    if ((oi->pwrites & oj->pwrites))
        waw = 1;
    int32_t mem_ord = (oi->is_store || oj->is_store) && (msi & op_mem_space(oj)) != 0u,
        wr_ord = oi->forced_wr >= 0 && oj->forced_wr >= 0 && oi->forced_wr != oj->forced_wr;
    if (waw || mem_ord || wr_ord)
        lat = imax(lat, 1);
    return lat;
}

static int32_t sched_is_short_op(sk_copp op)
{
    if (op->var_lat && !op->is_store)
        return 0;
    return op->kind != OP_LDGSTS128 && op->kind != OP_LDGSTS32;
}

static int32_t sched_term_height_floor(sk_copp oi, sk_copp term, int32_t post_phys)
{
    if (!term)
        return 0;
    int32_t h = 0, tp = (oi->pwrites & term->preads) != 0u || (term->kind == OP_BSSY && oi->pwrites);
    if (tp || (oi->uwrites & term->ureads))
        h = post_phys ? 26 : (term->kind == OP_BSSY ? 10 : 14);
    int32_t tr = RS_INT(oi->writes, term->reads) || RS_INT(oi->writes, term->mem_addr_reads);
    if (post_phys && tr)
        h = imax(h, (int32_t)oi->fixed_lat + 2);
    return h;
}

static int32_t sched_base_node_height(sk_copp oi, sk_copp term, int32_t post_phys)
{
    OpKind kind_ = oi->kind;
    int32_t h = 1;
    if (kind_ == OP_LDGSTS128 || kind_ == OP_LDGSTS32)
        h = 24;
    else if (post_phys) {
        int32_t vh = (kind_ == OP_LDG || kind_ == OP_LDG256) ? 32 : (!RS_EMP(oi->mem_addr_reads) ? 18
            : 10);
        if (oi->pwrites)
            h = 13;
        else if (!oi->is_store)
            h = oi->var_lat ? vh : (int32_t)oi->fixed_lat;
    }
    return imax(h, sched_term_height_floor(oi, term, post_phys));
}


static int32_t sched_cand_reuse(const SchedQueueCtx *q, size_t idx, int32_t w, int32_t l)
{
    if (!q->allow_reuse || !q->has_ls || w)
        return 0;
    if (l != q->min_l || q->max_h - q->height[idx] > q->hwin)
        return 0;
    CodeOp cp = *(q->block[idx]);
    return op_commute_reuse(&cp, q->last_s, (&q->last_wr), 0);
}

static int32_t sched_cand_better(const SchedQueueCtx *q, size_t ci, size_t bi)
{
    sk_ci32p height_ = q->height;
    int32_t cw = imax(0, q->earliest[ci] - q->cur_cycle), bw = imax(0, q->earliest[bi] - q->cur_cycle);
    if (cw != bw)
        return cw < bw;
    int32_t cl = sched_is_short_op(q->block[ci]), bl = sched_is_short_op(q->block[bi]);
    if (cl != bl)
        return cl < bl;
    int32_t cr = sched_cand_reuse(q, ci, cw, cl), br = sched_cand_reuse(q, bi, bw, bl);
    if (cr != br)
        return cr > br;
    if (height_[ci] != height_[bi])
        return height_[ci] > height_[bi];
    return ci < bi;
}

static size_t sched_pick_ready_pos(SchedQueueCtx *q, sk_csz *ready, size_t rlen)
{
    q->min_l = 2;
    q->max_h = -1;
    int32_t min_w = 1 << 30;
    for (size_t pos = 0u; pos < rlen; ++pos) {
        size_t xi = ready[pos];
        int32_t xw = imax(0, q->earliest[xi] - q->cur_cycle), xl = sched_is_short_op(q->block[xi]);
        if (xw < min_w || (xw == min_w && xl < q->min_l)) {
            min_w = xw;
            q->min_l = xl;
            q->max_h = q->height[xi];
        } else if (xw == min_w && xl == q->min_l && q->height[xi] > q->max_h) {
            q->max_h = q->height[xi];
        }
    }
    size_t best_pos = 0u;
    for (size_t pos = 1u; pos < rlen; ++pos) {
        if (sched_cand_better(q, ready[pos], ready[best_pos]))
            best_pos = pos;
    }
    return best_pos;
}

static void sched_track_issued_reuse(SchedQueueCtx *q, sk_copp op, sk_i32p uni_gap)
{
    if (op_reuse_slots(op, q->last_s)) {
        q->has_ls = 1;
        *uni_gap = 0;
        q->last_wr = op->writes;
    } else if (q->has_ls && is_zero_gpr_uni_mov(op) && ++(*uni_gap) <= 6) {
        RS_OR(q->last_wr, op->writes);
    }
    else
        q->has_ls = 0;
}

static void sched_drain_ready_queue(const SchedBlkReq *r, SchedEdge *const *adj, sk_i32p indeg,
    sk_i32p earliest, sk_ci32p height)
{
    sk_szp ready = skl2_xmalloc(r->n * sizeof(size_t));
    size_t rlen = 0u, out_n = 0u;
    for (size_t i = 0u; i < r->n; ++i) {
        if (!indeg[i])
            ready[rlen++] = i;
    }
    int32_t reuse_win = r->post_phys ? 6 : 4, uni_gap = 0;
    SchedQueueCtx q = {
        r->block, earliest, height, { ISA_RZ, ISA_RZ, ISA_RZ }, {{0}},
        0, r->allow_reuse, 0, 2, -1, reuse_win
    };
    while (rlen > 0u) {
        size_t pos = sched_pick_ready_pos(&q, ready, rlen), chosen = ready[pos];
        if (pos + 1u < rlen)
            memmove(&ready[pos], &ready[pos + 1u], (rlen - pos - 1u) * sizeof(size_t));
        rlen--;
        r->out[out_n++] = r->block[chosen];
        sched_track_issued_reuse(&q, r->block[chosen], &uni_gap);
        int32_t cyc = imax(q.cur_cycle, earliest[chosen]);
        for (sk_schededge_p e = adj[chosen]; e; e = e->next) {
            earliest[e->to] = imax(earliest[e->to], cyc + e->lat);
            if (--indeg[e->to] == 0)
                ready[rlen++] = e->to;
        }
        q.cur_cycle = cyc + 1;
    }
    skl2_xfree(ready);
}

static void list_schedule_blk(const SchedBlkReq *r)
{
    sk_oppp block_ = r->block;
    size_t n_ = r->n, eused = 0u;
    if (n_ <= 2u) {
        for (size_t i = 0u; i < n_; ++i)
            r->out[i] = block_[i];
        return;
    }
    size_t max_edges = n_ * (n_ - 1u) / 2u;
    SchedEdge **adj = skl2_xcalloc(n_, sizeof(sk_schededge_p));
    sk_schededge_p epool = skl2_xmalloc((max_edges > 0u ? max_edges : 1u) * sizeof(SchedEdge));
    sk_i32p indeg = SK_ZNEW(n_, int32_t), earliest = SK_ZNEW(n_, int32_t);
    sk_i32p height = skl2_xmalloc(n_ * sizeof(int32_t));
    for (size_t i = 0u; i < n_; ++i) {
        sk_copp oi = block_[i];
        uint8_t msi = op_mem_space(oi);
        for (size_t j = i + 1u; j < n_; ++j) {
            int32_t lat = sched_pair_lat(oi, msi, block_[j]);
            if (lat <= 0)
                continue;
            sk_schededge_p e = &epool[eused++];
            e->to = j;
            e->lat = lat;
            e->next = adj[i];
            adj[i] = e;
            indeg[j]++;
        }
    }
    for (size_t i = n_; i > 0u; --i) {
        int32_t h = sched_base_node_height(block_[i - 1u], r->term, r->post_phys);
        for (sk_schededge_p e = adj[i - 1u]; e; e = e->next)
            h = imax(h, e->lat + height[e->to]);
        height[i - 1u] = h;
    }
    sched_drain_ready_queue(r, adj, indeg, earliest, height);
    skl2_xfree(adj);
    skl2_xfree(epool);
    skl2_xfree(indeg);
    skl2_xfree(height);
    skl2_xfree(earliest);
}

#define list_schedule_block(b, n, o, ar, tm, pp) \
    list_schedule_blk(&(SchedBlkReq){ (b), n, o, tm, ar, (pp) })

static sk_u32p opt_scalar_slots(sk_opp op, sk_szp out_n, sk_i32p out_slow)
{
    static _Thread_local uint32_t dummy;
    *out_slow = 0;
    *out_n = 0u;
    switch (op->kind) {
    case OP_MOV_R: case OP_ISETP_I: case OP_FSETP_I: case OP_SEL_I: case OP_I2FP_U32:
    case OP_FADD_I: case OP_FMUL_I: case OP_F2FP_E2M1_UNPACK: case OP_F2FP_E4M3_UNPACK:
    case OP_HADD2_F32_HALF: case OP_HMUL2_BF16_I:
        *out_n = 1u;
        return &op->b;
    case OP_SHF_R_I:
        *out_n = 1u;
        return &op->c;
    case OP_IADD3_I: case OP_IMAD_I: case OP_SHF_L_I: case OP_LOP3_I: case OP_PRMT_I: case OP_FFMA_I:
    case OP_FADD_R: case OP_FMUL_R: case OP_FMNMX_R: case OP_F2FP_BF16_PACK: case OP_F2FP_E4M3_PACK:
    case OP_F2FP_E2M1_PACK: case OP_HMUL2_BF16_R: case OP_ISETP_R: case OP_FSETP_R: case OP_SEL_R: case OP_SHF_R_R:
        *out_n = 2u;
        return &op->b;
    case OP_IADD3_R: case OP_IMAD_R: case OP_SHF_L_R: case OP_LOP3_R: case OP_FFMA_R:
        *out_n = 3u;
        return &op->b;
    case OP_MUFU: case OP_POPC: case OP_BREV: case OP_FLO_U32_SH: case OP_R2UR:
    case OP_SYNCS_ARRIVE_TX: case OP_SYNCS_TRYWAIT: case OP_SHFL_BFLY: case OP_SHFL_DOWN: case OP_SHFL_UP:
    case OP_LDS_W:
        *out_slow = 1;
        *out_n = 1u;
        return &op->b;
    case OP_SHFL_IDX:
        *out_slow = 1;
        *out_n = 2u;
        return &op->b;
    case OP_STG:
        if (op->d != ISA_STG_W_64 && op->d != ISA_STG_W_128) {
            *out_slow = 1;
            *out_n = 1u;
            return &op->b;
        }
        break;
    case OP_STS:
        *out_slow = 1;
        *out_n = !op->flags ? 2u : 1u;
        return &op->a;
    default:
        break;
    }
    return &dummy;
}

static void opt_refresh_scalar_reads(sk_opp op)
{
    OpKind kind_ = op->kind;
    size_t n = 0u;
    int32_t slow = 0;
    sk_u32p sl = opt_scalar_slots(op, &n, &slow);
    if (!n)
        return;
    rset_clear(&op->reads);
    if (!RS_EMP(op->mem_addr_reads))
        rset_clear(&op->mem_addr_reads);
    if (kind_ == OP_STG) {
        OP_ADD_RD(op, op->a);
        OP_ADD_RD(op, op->a + 1u);
        OP_ADD_RD(op, op->b);
        OP_MR1(op, op->a);
        OP_MR1(op, op->a + 1u);
        OP_MR1(op, op->b);
        return;
    }
    if (kind_ == OP_STS && op->flags) {
        uint8_t vn = op->flags == 2 ? 4u : 2u;
        OP_ADD_RD(op, op->a);
        OP_MR1(op, op->a);
        for (uint8_t k = 0u; k < vn; ++k) {
            OP_ADD_RD(op, op->b + k);
            OP_MR1(op, op->b + k);
        }
        return;
    }
    for (size_t i = 0u; i < n; ++i) {
        OP_ADD_RD(op, sl[i]);
        if (kind_ == OP_STS || kind_ == OP_LDS_W)
            OP_MR1(op, sl[i]);
    }
}

static void opt_set_mov_i(sk_opp op, uint32_t imm)
{
    op->kind = OP_MOV_I;
    op->imm = imm;
    op->flags = 0;
    op->preads = 0u;
    op->ureads = 0u;
    op->var_lat = 0u;
    op->pipe = PIPE_GEN;
    op->fixed_lat = 5u;
    rset_clear(&op->reads);
}

static void opt_set_mov(sk_opp op, uint32_t src_r)
{
    if (src_r == ISA_RZ) {
        opt_set_mov_i(op, 0u);
        return;
    }
    op->flags = 0;
    op->preads = 0u;
    op->ureads = 0u;
    op->var_lat = 0u;
    op->pipe = PIPE_GEN;
    op->fixed_lat = 5u;
    rset_clear(&op->reads);
    op->kind = OP_MOV_R;
    op->b = src_r;
    OP_ADD_RD(op, src_r);
}

