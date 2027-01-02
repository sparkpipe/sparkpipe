#pragma once

static void rset_clear(RegSet *s)
{
    sk_u64p w_ = s->w;
    w_[0] = w_[1] = w_[2] = w_[3] = 0u;
}

static void rset_add(RegSet *s, uint32_t r)
{
    if (r < 255u)
        s->w[r >> 6u] |= 1ull << (r & 63u);
}

static void rset_del(RegSet *s, uint32_t r)
{
    if (r < 255u)
        s->w[r >> 6u] &= ~(1ull << (r & 63u));
}

static int32_t rset_has(const RegSet *s, uint32_t r)
{
    return r < 255u && (s->w[r >> 6u] & (1ull << (r & 63u))) != 0u;
}

static int32_t rset_intersects(const RegSet *a, const RegSet *b)
{
    sk_cu64p w_ = a->w;
    uint64_t hit = (w_[0] & b->w[0]) | (w_[1] & b->w[1]) | (w_[2] & b->w[2]) | (w_[3] & b->w[3]);
    return hit != 0u;
}

static void rset_or(RegSet *dst, const RegSet *src)
{
    sk_cu64p w_ = src->w;
    sk_u64p w__ = dst->w;
    w__[0] |= w_[0];
    w__[1] |= w_[1];
    w__[2] |= w_[2];
    w__[3] |= w_[3];
}

static void rset_or_lane(RegSet *dst, const RegSet *src, uint8_t step_l, uint8_t off)
{
    uint64_t m = ~0ull;
    if (step_l != 1u) {
        uint64_t base = step_l == 2u ? 0x5555555555555555ull : 0x1111111111111111ull;
        m = base << (off & 63u);
    }
    for (int32_t k = 0; k < 4; ++k) {
        uint64_t km = k == 3 ? m & 0x7fffffffffffffffULL : m;
        dst->w[k] |= src->w[k] & km;
    }
}

static int32_t rset_max_reg(const RegSet *s)
{
    for (int32_t k = 3; k >= 0; --k) {
        uint64_t u = k == 3 ? (s->w[3] & 0x7fffffffffffffffULL) : s->w[k];
        if (u)
            return k * 64 + 63 - __builtin_clzll(u);
    }
    return -1;
}

static void rset_sub(RegSet *dst, const RegSet *src)
{
    sk_cu64p w_ = src->w;
    sk_u64p w__ = dst->w;
    w__[0] &= ~w_[0];
    w__[1] &= ~w_[1];
    w__[2] &= ~w_[2];
    w__[3] &= ~w_[3];
}

static int32_t rset_eq(const RegSet *a, const RegSet *b)
{
    sk_cu64p w_ = b->w;
    return a->w[0] == w_[0] && a->w[1] == w_[1] && a->w[2] == w_[2] && a->w[3] == w_[3];
}

static int32_t rset_empty(const RegSet *s)
{
    sk_cu64p w_ = s->w;
    return (w_[0] | w_[1] | w_[2] | w_[3]) == 0u;
}

static int32_t imax(int32_t a, int32_t b)
{
    return a > b ? a : b;
}

static int32_t is_single_gpr_wr(const CodeOp *op)
{
    uint32_t wi = op->a >> 6u;
    return op->a < 255u && op->writes.w[wi] == (1ull << (op->a & 63u)) && !(op->writes.w[(wi + 1u) & 3u]
        | op->writes.w[(wi + 2u) & 3u] | op->writes.w[(wi + 3u) & 3u]);
}

typedef struct Val {
    sk_ch *vtype, *xtid_base;
    Skl2MetaVal cval;
    uint32_t inv_max, wslice_s, tlin_s, ver, wuni_mask;
    uint8_t regs[SKL2_MAX_REGS_PER_VAL], urs[2], nregs, is_ureg, is_temp, unset_mask, has_cval, is_wuni;
    uint8_t is_tidx, is_wid, is_lane, is_wdiv, smem_sym, pp_id, pp_src, tlin_sh, is_mut_alias;
} Val;
typedef const Val *sk_cval_p;

typedef struct RegAlloc {
    uint32_t max_regs, peak, tick, free_tick[256];
    uint8_t used[256];
} RegAlloc;
typedef const RegAlloc *sk_cregalloc_p;

typedef struct SmemEntry {
    uint32_t offset, elem_bytes, count, sym_id;
    sk_cstr vtype;
} SmemEntry;

typedef struct ParamSlot {
    uint32_t c_off, pbytes;
    uint8_t is_ptr;
    sk_cstr vtype;
} ParamSlot;

typedef struct ValSnap {
    Val *val, s;
} ValSnap;

typedef struct LoadSpec {
    sk_ch *name, *vtype;
    int32_t is_256, is_acq;
    uint32_t wbits, cbits;
} LoadSpec;

typedef struct StgSpec {
    sk_cstr name;
    uint32_t wbits, cbits;
} StgSpec;

typedef struct UniSlot {
    uint8_t kind, ur, width;
    uint32_t key;
} UniSlot;

typedef struct KernelCompiler {
    sk_arp a;
    sk_erp err;
    const Skl2LoweredKernel *kdef;
    Skl2Map consts, scopes[64], smem, cached_sr, param_offsets, param_loaded, assigned_vars;
    int32_t strict_reg_budget, cur_line, has_preexit, opt_mode, in_for_init_bar, ctx_sgn;
    sk_ch *file, *epilogue_label, *loop_end_stack[64], *bssy_end_lbl[SKL2_BSSY_MAX_DEPTH];
    sk_ch *lt_lhs[8], *lt_rhs[8], *for_iv_name;
    sk_cexp for_iv_init;
    sk_cslp cur_stmts;
    size_t cur_stmt_idx, cur_decl_last;
    RegAlloc alloc;
    CodeOp **ops;
    uint8_t bssy_has_brk[SKL2_BSSY_MAX_DEPTH], loop_bssy_base[64], loop_used_brk[64], loop_brk_reg[64];
    size_t op_len, op_cap, scope_depth, param_count, temp_depth, loop_depth, prologue_end_op, unrolled_stmts;
    uint32_t smem_bytes, barriers, bssy_depth, div_depth, wdiv_depth, single_lane_depth, cta_ret_div,
        warp_ret_div, swarp_id, tid_lt, lt_depth, pp_seq, tsh_seq, val_ver, label_counter, batch_counter;
    uint32_t zpred, ifconv_pred, ur_desc, ur_mma_sel, ur_cga, param_total_bytes, mma_sel_imms[16], war_until[256];
    uint64_t ur_used, ur_ever, ur_pinned, temp_ur_stack[64];
    UniSlot uni_slots[58];
    uint8_t mma_sel_ur[16], mma_sel_urs[16], mma_sel_count, uni_count, ur_min_prol, ur_reserve, ur_scratch;
    uint8_t void_call, aliased_mut, ur_tma4, ur_tma2, uses_dyn_smem, pred_store;
    Skl2ParamMeta *param_meta;
    Skl2Vec temp_stack[64];
} KernelCompiler;
typedef KernelCompiler *sk_kernelcompil_p;

static int32_t is_prol_uni_op(OpKind k)
{
    return k == OP_LDCU || k == OP_S2UR || k == OP_UMOV_I || k == OP_UMOV_R || k == OP_ULEA_SHL
        || k == OP_UIADD3_R || k == OP_UIADD3_I || k == OP_UIMAD_R || k == OP_UIMAD_I
        || k == OP_USHF_L_I || k == OP_USHF_R_I || k == OP_ULOP3_R || k == OP_ULOP3_I;
}

static uint8_t type_regs(sk_cstr t)
{
    if (skl2_streq(t, "u64") || skl2_streq(t, "u32x2") || skl2_streq(t, "f32x2"))
        return 2u;
    if (skl2_streq(t, "u32x4") || skl2_streq(t, "f32x4"))
        return 4u;
    return skl2_streq(t, "u32x8") ? 8u : 1u;
}

static uint32_t type_align(sk_cstr t)
{
    uint8_t n = type_regs(t);
    return n >= 4u ? 4u : n;
}


static int32_t ra_any_used(sk_cregalloc_p ra, uint32_t base, uint32_t width)
{
    uint8_t acc = 0u;
    for (uint32_t i = 0u; i < width; ++i)
        acc |= ra->used[base + i];
    return acc != 0u;
}

static int32_t ra_partial_score(sk_cregalloc_p ra, uint32_t r, uint32_t count)
{
    uint32_t q = r & ~3u, o = r & ~7u;
    int32_t qp = (count <= 2u && q + 3u < 256u && ra_any_used(ra, q, 4u)) ? 2 : 0,
        op = (count <= 4u && o + 7u < 256u && ra_any_used(ra, o, 8u)) ? 1 : 0;
    return qp + op;
}

typedef struct {
    uint32_t count, align;
    int32_t prefer_lru;
    const RegSet *avoid;
} RaReq;
typedef const RaReq *sk_crareq_p;

typedef struct {
    int32_t valid, av, pq, cold;
    uint32_t tick, reg;
} RaCand;

static void ra_claim_span(RegAlloc *ra, uint32_t r, uint32_t count, uint8_t out_regs[SKL2_MAX_REGS_PER_VAL])
{
    for (uint32_t k = 0u; k < count && k < SKL2_MAX_REGS_PER_VAL; ++k) {
        ra->used[r + k] = 1u;
        out_regs[k] = SK_U8(r + k);
    }
}

static int32_t ra_scan_span(sk_cregalloc_p ra, sk_crareq_p req, uint32_t r, sk_i32p out_av, sk_u32p out_mt)
{
    int32_t av = 0;
    uint32_t mt = 0u;
    for (uint32_t k = 0u; k < req->count; ++k) {
        if (ra->used[r + k])
            return 0;
        if (req->avoid && rset_has(req->avoid, r + k))
            av = 1;
        if (ra->free_tick[r + k] > mt)
            mt = ra->free_tick[r + k];
    }
    *out_av = av;
    *out_mt = mt;
    return 1;
}

static int32_t ra_cand_better(const RaCand *c, const RaCand *b)
{
    if (!b->valid || c->av != b->av)
        return !b->valid || c->av < b->av;
    if (c->pq != b->pq)
        return c->pq > b->pq;
    if (c->cold != b->cold)
        return c->cold > b->cold;
    if (c->tick != b->tick)
        return c->tick < b->tick;
    return c->reg < b->reg;
}

static void ra_eval_lru_pos(sk_cregalloc_p ra, sk_crareq_p req, const uint32_t win[2], uint32_t r, RaCand *best)
{
    if (r >= ra->peak && (!win[0] || r < win[0]))
        return;
    int32_t av = 0;
    uint32_t mt = 0u;
    if (!ra_scan_span(ra, req, r, &av, &mt))
        return;
    int32_t in_top = win[0] > 0u && r >= win[0] && r + req->count <= win[1],
        pq = in_top ? 3 : ra_partial_score(ra, r, req->count), cold = (!mt || ra->tick >= mt + 6u) ? 1 : 0;
    RaCand cand = { 1, av, pq, cold, mt, r };
    if (ra_cand_better(&cand, best))
        *best = cand;
}

static int32_t ra_try_lru(RegAlloc *ra, sk_crareq_p req, uint8_t out_regs[SKL2_MAX_REGS_PER_VAL])
{
    uint32_t count_ = req->count, max_regs_ = ra->max_regs;
    uint32_t bank = max_regs_ >= 76u ? 8u : 4u,
        top_hi = max_regs_ >= bank + 10u ? ((max_regs_ - 2u) & ~(bank - 1u)) : 0u;
    uint32_t top_lo = (count_ <= 2u && top_hi >= bank * 2u && top_hi > ra->peak) ? (top_hi - bank) : 0u,
        lim = top_lo > 0u ? top_hi : ra->peak;
    if (lim > max_regs_)
        lim = max_regs_;
    const uint32_t win[2] = { top_lo, top_hi };
    RaCand best = { 0, 2, -1, -1, 0u, 0u };
    for (uint32_t r = 0u; r + count_ <= lim; r += req->align)
        ra_eval_lru_pos(ra, req, win, r, &best);
    if (!best.valid || (best.av && ra->peak + count_ + 12u <= max_regs_))
        return 0;
    ra_claim_span(ra, best.reg, count_, out_regs);
    if (best.reg + count_ > ra->peak && (!top_lo || best.reg < top_lo))
        ra->peak = best.reg + count_;
    return 1;
}

static int32_t ra_try_tier(RegAlloc *ra, sk_crareq_p req, int32_t want_pq, uint8_t out_regs[SKL2_MAX_REGS_PER_VAL])
{
    uint32_t count_ = req->count;
    for (uint32_t r = 0u; r + count_ <= (want_pq > 0 ? ra->peak : ra->max_regs); r += req->align) {
        if (want_pq > 0 && ra_partial_score(ra, r, count_) < want_pq)
            continue;
        int32_t av = 0;
        uint32_t mt = 0u;
        if (!ra_scan_span(ra, req, r, &av, &mt) || av)
            continue;
        ra_claim_span(ra, r, count_, out_regs);
        if (r + count_ > ra->peak)
            ra->peak = r + count_;
        return 1;
    }
    return 0;
}

static int32_t ra_alloc_req(RegAlloc *ra, sk_crareq_p req, uint8_t out_regs[SKL2_MAX_REGS_PER_VAL])
{
    uint32_t count_ = req->count;
    if (!count_ || count_ > SKL2_MAX_REGS_PER_VAL)
        return 0;
    if (req->prefer_lru && ra_try_lru(ra, req, out_regs))
        return 1;
    int32_t start_pq = 0;
    if (count_ <= 2u)
        start_pq = 3;
    else if (count_ <= 4u)
        start_pq = 1;
    for (int32_t want_pq = start_pq; want_pq >= 0; --want_pq) {
        if (ra_try_tier(ra, req, want_pq, out_regs))
            return 1;
    }
    if (req->avoid && !rset_empty(req->avoid)) {
        RaReq plain = { count_, req->align, 0, NULL };
        return ra_alloc_req(ra, &plain, out_regs);
    }
    return 0;
}
#define ra_alloc(ra, cnt, al, lru, av, out) \
    ra_alloc_req(ra, &(RaReq){ (cnt), al, lru, (av) }, out)

static void ra_free_regs(RegAlloc *ra, sk_cu8p regs, uint8_t n)
{
    if (!n)
        return;
    ra->tick++;
    for (uint8_t i = 0u; i < n; ++i) {
        if (regs[i] < 255u) {
            ra->used[regs[i]] = 0u;
            ra->free_tick[regs[i]] = ra->tick;
        }
    }
}

#define str_in skl2_str_in_list
#define meta_truthy skl2_meta_truthy

static const LoadSpec kLoadSpecs[] = {
    {"ldg256_stream", "u32x8", 1, 0, 0u, ISA_LDG256_POL_EF},
    {"ldg256_persist", "u32x8", 1, 0, 0u, ISA_LDG256_POL_EL},
    {"ldg256_default", "u32x8", 1, 0, 0u, ISA_LDG256_POL_DEFAULT},
    {"ldg256_sys", "u32x8", 1, 0, 0u, ISA_LDG256_POL_STRONG_SYS},
    {"ldg128_stream", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_EF},
    {"ldg128_persist", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_CONSTANT},
    {"ldg128_sys", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_STRONG_SYS},
    {"ldg64_stream", "u32x2", 0, 0, ISA_LDG_W_64, ISA_CACHE_EF},
    {"ldg64_persist", "u32x2", 0, 0, ISA_LDG_W_64, ISA_CACHE_CONSTANT},
    {"ldg64_u64", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_EF},
    {"ldg64_sys", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_STRONG_SYS},
    {"ldg64_gpu", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_STRONG_GPU},
    {"ldg64_acq_sys", "u64", 0, 1, ISA_LDG_W_64, ISA_CACHE_STRONG_SYS},
    {"ldg64_acq_gpu", "u64", 0, 1, ISA_LDG_W_64, ISA_CACHE_STRONG_GPU},
    {"ldg32_stream", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_EF},
    {"ldg32_persist", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_CONSTANT},
    {"ldg32_sys", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_STRONG_SYS},
    {"ldg32_acq_sys", "u32", 0, 1, ISA_LDG_W_32, ISA_CACHE_STRONG_SYS},
    {"ldg16_stream", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_EF},
    {"ldg16_persist", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_CONSTANT},
    {"ldg16_sys", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_STRONG_SYS},
    {"ldg8_stream", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_EF},
    {"ldg8_persist", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_CONSTANT},
    {"ldg8_sys", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_STRONG_SYS}
};

static const LoadSpec *find_load_spec(sk_cstr name)
{
    for (size_t i = 0u; i < ARRAY_LEN(kLoadSpecs); ++i) {
        if (skl2_streq(kLoadSpecs[i].name, name))
            return &kLoadSpecs[i];
    }
    return NULL;
}

static const StgSpec kStgSpecs[] = {
    {"stg128", ISA_STG_W_128, ISA_STG_CACHE_DEFAULT},
    {"stg128_stream", ISA_STG_W_128, ISA_STG_CACHE_EF},
    {"stg128_sys", ISA_STG_W_128, ISA_STG_CACHE_STRONG_SYS},
    {"stg64", ISA_STG_W_64, ISA_STG_CACHE_DEFAULT},
    {"stg64_sys", ISA_STG_W_64, ISA_STG_CACHE_STRONG_SYS},
    {"stg64_gpu", ISA_STG_W_64, ISA_STG_CACHE_STRONG_GPU},
    {"stg32", ISA_STG_W_32, ISA_STG_CACHE_DEFAULT},
    {"stg32_stream", ISA_STG_W_32, ISA_STG_CACHE_EF},
    {"stg32_sys", ISA_STG_W_32, ISA_STG_CACHE_STRONG_SYS},
    {"stg16", ISA_STG_W_U16, ISA_STG_CACHE_DEFAULT},
    {"stg16_sys", ISA_STG_W_U16, ISA_STG_CACHE_STRONG_SYS},
    {"stg8", ISA_STG_W_U8, ISA_STG_CACHE_DEFAULT},
    {"stg8_sys", ISA_STG_W_U8, ISA_STG_CACHE_STRONG_SYS}
};

static const StgSpec *find_stg_spec(sk_cstr name)
{
    for (size_t i = 0u; i < ARRAY_LEN(kStgSpecs); ++i) {
        if (skl2_streq(kStgSpecs[i].name, name))
            return &kStgSpecs[i];
    }
    return NULL;
}

static int32_t is_store_intrinsic(sk_cstr name)
{
    static sk_cstr const kEx[] = {
        "stg256", "stg256_sys", "sts32", "sts64", "sts128",
        "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128"
    };
    return find_stg_spec(name) != NULL || str_in(name, kEx, ARRAY_LEN(kEx));
}

static int32_t is_ldgsts_intrinsic(sk_cstr name)
{
    static sk_cstr const kLs[] = { "ldgsts128", "ldgsts128_z", "ldgsts128_addr", "ldgsts32" };
    return str_in(name, kLs, ARRAY_LEN(kLs));
}

static sk_cstr const kSrCalls[] = {
    "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id",
    "ntid_x", "ntid_y", "grid_x", "grid_y", "warp_id"
};

static int32_t is_sr_call(sk_cstr name)
{
    return str_in(name, kSrCalls, ARRAY_LEN(kSrCalls));
}

static uint32_t cmp_op_code(sk_cstr op)
{
    static const struct {
        sk_cstr s;
        uint32_t c;
    } kCmp[] = {
        {"<", ISA_CMP_LT}, {"==", ISA_CMP_EQ}, {"<=", ISA_CMP_LE},
        {">", ISA_CMP_GT}, {"!=", ISA_CMP_NE}, {">=", ISA_CMP_GE}
    };
    for (size_t i = 0u; i < 6u; ++i) {
        if (skl2_streq(op, kCmp[i].s))
            return kCmp[i].c;
    }
    return 0u;
}

static uint32_t bit_lut(sk_cstr op)
{
    if (skl2_streq(op, "&"))
        return 0xC0u;
    if (skl2_streq(op, "|"))
        return 0xFCu;
    return skl2_streq(op, "^") ? 0x3Cu : 0u;
}

static sk_cstr const kArity0[] = {
    "pdl_wait", "acqbulk", "pdl_release", "preexit", "membar_sys",
    "membar_all_sys", "membar_all_gpu", "membar_gpu", "errbar", "cctl_ivall",
    "globaltimer_u64", "ldgdepbar", "cluster_sync", "barrier", "warpsync", "dyn_smem_base"
};

static sk_cstr const kArity1[] = {
    "ballot", "popc", "brev", "ctz", "bswap32", "bswap64", "nanosleep", "u64_lo",
    "u64_hi", "u32_to_u64", "ldsm_x4", "ldsm_x4_t", "ldsm_x2", "lds32_addr", "lds8_addr", "lds128_addr",
    "depbar_le", "dyn_lds32", "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128", "dyn_lds128_f32",
    "lo_u32x2", "hi_u32x2", "smem_base", "fabsf", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz",
    "cos_ftz", "expf_fast", "silu", "u32_to_f32", "u32_as_f32", "f32_as_u32", "bf16_lo", "bf16_to_f32",
    "bf16_hi", "f32_to_bf16", "cvt_e2m1x2_f32x2", "cvt_f32x4_e2m1x4", "cvt_e4m3x4_f32x4",
    "cvt_e4m3x4_bf16x4", "e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32", "pow2_ceil_e8m0_bits",
    "warp_sum", "warp_max", "oct_sum", "oct_max", "quad_max", "quad_sum",
    "warp_sum_u32", "warp_max_u32", "warp_min_u32", "warp_or_u32", "warp_and_u32"
};

static sk_cstr const kArity2[] = {
    "stg256", "stg256_sys", "stg64_rel_sys", "stg64_rel_gpu", "stg32_rel_sys",
    "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128", "atomg_add_u64", "atomg_max_u64",
    "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_f32", "atomg_add_bf16x2",
    "redg_add_f32", "redg_add_bf16x2", "mbar_init", "mbar_arrive_tx", "mbar_wait_parity", "u64_pack",
    "mul_wide_u32", "shfl_idx_u64", "shfl_xor_u64", "ldgsts128_addr", "ldgsts32", "param_u32",
    "param_f32", "param_u64", "lds128", "lds64", "lds32", "maxf", "minf", "fmul_rz", "pack_bf16x2",
    "hmul2_bf16", "cvt_f32x2_e4m3x2", "cvt_f32x2_e2m1x2", "cvt_e4m3x2_bf16x2", "pack_u16x2",
    "cvt_e2m1x4_f32x4", "pack_u32x2", "shfl_xor", "shfl_down", "shfl_up", "shfl_idx"
};

static sk_cstr const kArity3[] = {
    "sts32", "sts64", "sts128", "atomg_cas_u64", "ldgsts128", "ldgsts128_z",
    "prmt_i", "hmma16816_bf16", "hmma1688_tf32", "cluster_lds32", "ptr_add", "fma"
};

static int32_t find_arity_bounds(sk_cstr name, sk_szp out_lo, sk_szp out_hi)
{
    if (is_sr_call(name) || str_in(name, kArity0, ARRAY_LEN(kArity0))) {
        *out_lo = *out_hi = 0u;
        return 1;
    }
    if (find_load_spec(name) != NULL || str_in(name, kArity1, ARRAY_LEN(kArity1))) {
        *out_lo = *out_hi = 1u;
        return 1;
    }
    if (find_stg_spec(name) != NULL || str_in(name, kArity2, ARRAY_LEN(kArity2))) {
        *out_lo = *out_hi = 2u;
        return 1;
    }
    if (str_in(name, kArity3, ARRAY_LEN(kArity3))) {
        *out_lo = *out_hi = 3u;
        return 1;
    }
    static const struct {
        sk_cstr nm;
        uint8_t lo, hi;
    } kVar[] = {
        {"pack_u32x4", 4u, 4u}, {"pack_f32x4", 4u, 4u}, {"tma_load_2d", 5u, 5u},
        {"pack_u32x8", 8u, 8u}, {"qmma_mxf8_e4m3", 5u, 7u}, {"qmma_mxf8_e2m1", 5u, 7u},
        {"omma_mxf4", 5u, 7u}, {"prefetch_l2", 1u, 3u}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kVar); ++i) {
        if (skl2_streq(name, kVar[i].nm)) {
            *out_lo = kVar[i].lo;
            *out_hi = kVar[i].hi;
            return 1;
        }
    }
    return 0;
}

static void check_arity(sk_kernelcompil_p kc, sk_cstr name, size_t n)
{
    size_t lo = 0u, hi = 0u;
    if (!find_arity_bounds(name, &lo, &hi))
        skl2_fail(kc->err, "E_INTRINSIC", kc->file, kc->cur_line, "unknown intrinsic '%s'", name);
    if (n < lo || n > hi)
        skl2_fail(kc->err, "E_ARG_COUNT", kc->file, kc->cur_line,
            "intrinsic %s() expects %zu..%zu args, got %zu", name, lo, hi, n);
}

static CodeOp *alloc_code_op(sk_arp a, OpKind kind)
{
    CodeOp *op = skl2_arena_alloc(a, sizeof(CodeOp));
    op->kind = kind;
    op->pred = ISA_PT;
    op->fixed_lat = 5u;
    op->pipe = PIPE_GEN;
    op->forced_wr = -1;
    op->wr = 7u;
    op->rd = 7u;
    op->stall = 1u;
    return op;
}

static CodeOp *emit_op(sk_kernelcompil_p kc, OpKind kind)
{
    CodeOp *op = alloc_code_op(kc->a, kind);
    if (kc->op_len >= kc->op_cap) {
        kc->op_cap = kc->op_cap ? kc->op_cap * 2u : 128u;
        kc->ops = skl2_xrealloc(kc->ops, kc->op_cap * sizeof(CodeOp *));
    }
    kc->ops[kc->op_len++] = op;
    return op;
}
static inline CodeOp *emit_ab(sk_kernelcompil_p kc, OpKind k, uint32_t a, uint32_t b) {
    CodeOp *o = emit_op(kc, k);
    o->a = a;
    o->b = b;
    return o;
}
static inline CodeOp *emit_abc(sk_kernelcompil_p kc, OpKind k, uint32_t a, uint32_t b, uint32_t c) {
    CodeOp *o = emit_ab(kc, k, a, b);
    o->c = c;
    return o;
}
#define OP_WV(o, v) op_add_val(&(o)->writes, (v))
#define OP_RV(o, v) op_add_val(&(o)->reads, (v))


static void insert_ops_at(sk_kernelcompil_p kc, size_t pos, CodeOp *const *ins, size_t count)
{
    size_t old_len = kc->op_len;
    for (size_t k = 0u; k < count; ++k)
        emit_op(kc, OP_NOP);
    memmove(&kc->ops[pos + count], &kc->ops[pos], (old_len - pos) * sizeof(CodeOp *));
    memcpy(&kc->ops[pos], ins, count * sizeof(CodeOp *));
}

static void emit_label(sk_kernelcompil_p kc, sk_cstr lbl)
{
    emit_op(kc, OP_LABEL)->label = lbl;
}

static sk_cstr new_label(sk_kernelcompil_p kc, sk_cstr pfx)
{
    return skl2_arena_sprintf(kc->a, "%s_%u", pfx, ++kc->label_counter);
}

static void op_add_r(RegSet *rs, uint32_t r)
{
    rset_add(rs, r);
}

static void op_add_val(RegSet *rs, sk_cval_p v)
{
    for (uint8_t i = 0u; i < v->nregs; ++i)
        rset_add(rs, v->regs[i]);
}

static void op_add_ur(sk_u64p m, uint32_t u)
{
    if (u < SKL2_UREG_LIMIT)
        *m |= 1ull << u;
}

static void op_add_pr(sk_u8p m, uint32_t p)
{
    if (p < ISA_PT)
        *m |= SK_U8(1u << p);
}

static void op_add_rmem(CodeOp *op, sk_cval_p v)
{
    op_add_val(&op->reads, v);
    op_add_val(&op->mem_addr_reads, v);
}

static void op_add_gptr(CodeOp *op, sk_cval_p ptr, uint32_t ur)
{
    sk_cu8p regs_ = ptr->regs;
    op_add_r(&op->reads, regs_[0]);
    op_add_r(&op->reads, regs_[1]);
    op_add_r(&op->mem_addr_reads, regs_[0]);
    op_add_r(&op->mem_addr_reads, regs_[1]);
    op_add_ur(&op->ureads, ur);
    op_add_ur(&op->ureads, ur + 1u);
}

static void mark_war_r(sk_kernelcompil_p kc, uint32_t r, uint32_t dist)
{
    if (r < 255u) {
        uint32_t u = (uint32_t)kc->op_len + dist;
        if (u > kc->war_until[r])
            kc->war_until[r] = u;
    }
}

static void mark_war_val(sk_kernelcompil_p kc, sk_cval_p v, uint32_t dist)
{
    for (uint8_t i = 0u; i < v->nregs; ++i)
        mark_war_r(kc, v->regs[i], dist);
}

static void set_recent_ptr(sk_kernelcompil_p kc, sk_cval_p ptr)
{
    mark_war_r(kc, ptr->regs[0], 8u);
    mark_war_r(kc, ptr->regs[1], 8u);
}

static CodeOp *emit_bar_op(sk_kernelcompil_p kc, OpKind kind, uint32_t a, uint8_t min_stall, uint8_t yld)
{
    CodeOp *op = emit_op(kc, kind);
    op->a = a;
    op->is_bar = 1u;
    op->min_stall = min_stall;
    op->yield_flag = yld;
    return op;
}

static CodeOp *emit_bra(sk_kernelcompil_p kc, sk_cstr target, uint32_t pred, int32_t neg)
{
    CodeOp *op = emit_op(kc, OP_BRA);
    op->pred = pred;
    op->pred_neg = neg;
    op->is_branch = 1u;
    op->target_label = target;
    op_add_pr(&op->preads, pred);
    return op;
}

static CodeOp *emit_bra_ureg(sk_kernelcompil_p kc, sk_cstr target, uint32_t upred, int32_t uneg)
{
    CodeOp *op = emit_op(kc, OP_BRA);
    op->pred = 8u + upred;
    op->pred_neg = uneg;
    op->is_branch = 1u;
    op->target_label = target;
    op_add_ur(&op->ureads, 63u);
    return op;
}
#define emit_bra_u emit_bra_ureg

static CodeOp *emit_mov_imm(sk_kernelcompil_p kc, uint32_t rd, uint32_t imm)
{
    CodeOp *op = emit_op(kc, OP_MOV_I);
    op->a = rd;
    op->imm = imm;
    op_add_r(&op->writes, rd);
    return op;
}
#define emit_mov_i emit_mov_imm

static CodeOp *emit_mov_ureg(sk_kernelcompil_p kc, uint32_t rd, uint32_t ur)
{
    CodeOp *op = emit_op(kc, OP_MOV_U);
    op->a = rd;
    op->b = ur;
    op_add_ur(&op->ureads, ur);
    op_add_r(&op->writes, rd);
    return op;
}
#define emit_mov_u emit_mov_ureg

static int32_t kc_claim_ur(sk_kernelcompil_p kc, uint64_t busy, uint32_t u, uint8_t width, int32_t pin_ever)
{
    uint64_t m = ((1ull << width) - 1ull) << u;
    if ((busy & m))
        return 0;
    kc->ur_used |= m;
    kc->ur_ever |= m;
    if (pin_ever > 0)
        kc->ur_pinned |= m;
    return 1;
}

static int32_t kc_alloc_ur(sk_kernelcompil_p kc, uint8_t width, uint8_t align, uint32_t min_ur, int32_t pin_ever)
{
    uint64_t busy = pin_ever > 0 ? (kc->ur_used | kc->ur_ever) : kc->ur_used;
    uint32_t lo = (min_ur + align - 1u) & ~SK_U32(align - 1u), hi = (63u - width) & ~SK_U32(align - 1u);
    if (width > 63u || lo > hi)
        return -1;
    if (pin_ever < 0) {
        for (int32_t u = (int32_t)hi; u >= (int32_t)lo; u -= (int32_t)align) {
            if (kc_claim_ur(kc, busy, (uint32_t)u, width, pin_ever))
                return u;
        }
        return -1;
    }
    for (uint32_t u = lo; u <= hi; u += align) {
        if (kc_claim_ur(kc, busy, u, width, pin_ever))
            return (int32_t)u;
    }
    return -1;
}


typedef KernelCompiler *sk_kcp;
typedef const KernelCompiler *sk_ckcp;
typedef CodeOp *sk_opp;
typedef const CodeOp *sk_copp;
typedef Val *sk_vlp;
typedef const Val *sk_cvlp;
typedef RegSet *sk_rsp;
typedef const RegSet *sk_crsp;
typedef ParamSlot *sk_pslp;
#define KC_FAIL(k, c, ...) skl2_fail((k)->err, (c), (k)->file, (k)->cur_line, __VA_ARGS__)
#define KC_NEW(k, T) ((T *)skl2_arena_alloc((k)->a, sizeof(T)))
#define VR0(v) ((v)->regs[0])
#define VR1(v) ((v)->regs[1])
#define RS_HAS(s, r) rset_has(&(s), (r))
#define RS_ADD(s, r) rset_add(&(s), (r))
#define RS_OR(d, s) rset_or(&(d), &(s))
#define RS_SUB(d, s) rset_sub(&(d), &(s))
#define RS_EMP(s) rset_empty(&(s))
#define OP_RD(o, r) rset_has(&(o)->reads, (r))
#define OP_WR(o, r) rset_has(&(o)->writes, (r))
#define OP_MRD(o, r) rset_has(&(o)->mem_addr_reads, (r))
#define OP_ADD_WR(o, r) op_add_r(&(o)->writes, (r))
#define OP_ADD_RD(o, r) op_add_r(&(o)->reads, (r))
#define OP_ADD_UWR(o, r) op_add_ur(&(o)->uwrites, (r))
#define OP_ADD_URD(o, r) op_add_ur(&(o)->ureads, (r))

#define EV0(k, e) ((void)0, eval_expr((k), (e), NULL))
#define EVA0(k, a) eval_expr((k), (a)[0], NULL)
#define EVA1(k, a) eval_expr((k), (a)[1], NULL)
#define TMP_U32(k) tmp_r((k), "u32")
#define DST00(k, t, h) dst_for((k), (t), (h), 0, 0)
#define AVAL0(k, t, n) alloc_val((k), (t), (n), NULL)
#define POPT0(k) pop_temps((k), NULL)
#define OP_MR1(o, r) op_add_r(&(o)->mem_addr_reads, (r))
#define OP_PR1(o, p) op_add_pr(&(o)->preads, (p))
#define OP_UR1(o, u) op_add_ur(&(o)->ureads, (u))
#define RS_INT(a, b) rset_intersects(&(a), &(b))


#define GSA0(o, r) make_gpr_slot(&(o)->a, (r), 0u)
#define GSB0(o, r) make_gpr_slot(&(o)->b, (r), 0u)
#define GSC0(o, r) make_gpr_slot(&(o)->c, (r), 0u)
#define GSA1(o, r) make_gpr_slot(&(o)->a, (r), 1u)
#define ERI_RZ(k, kd, d, a, im) emit_ri((k), (kd), (d), (a), (im), ISA_RZ)
#define EBRA0(k, t, p) emit_bra((k), (t), (p), 0)
#define EBAR0(k, kd, b, c) ((void)0, emit_bar_op((k), (kd), (b), (c), 0u))
#define SMOV_RZ(o) opt_set_mov((o), ISA_RZ)
#define DST01(k, t, h) dst_for((k), (t), (h), 0, 1)
#define DST10(k, t, h) dst_for((k), (t), (h), 1, 0)
#define MKNOP1(x, l) make_nop_op((x)->a, (l), 1u)
#define CWEBS0(k, tw, as, uq) opt_compact_webs((k), (tw), (as), (uq), 0, 0u)
#define TMP_F32(k) tmp_r((k), "f32")
