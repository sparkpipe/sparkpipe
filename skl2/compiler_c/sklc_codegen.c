#include "sklc_isa_sm121.h"

typedef struct RegSet { uint64_t w[4]; } RegSet;

static void rset_clear(RegSet *s) { s->w[0] = s->w[1] = s->w[2] = s->w[3] = 0u; }
static void rset_add(RegSet *s, uint32_t r) { if (r < 255u) s->w[r >> 6u] |= (1ull << (r & 63u)); }
static int rset_has(const RegSet *s, uint32_t r) { return r < 255u && (s->w[r >> 6u] & (1ull << (r & 63u))) != 0u; }
static int rset_intersects(const RegSet *a, const RegSet *b) {
    return ((a->w[0] & b->w[0]) | (a->w[1] & b->w[1]) | (a->w[2] & b->w[2]) | (a->w[3] & b->w[3])) != 0u;
}
static void rset_or(RegSet *dst, const RegSet *src) {
    dst->w[0] |= src->w[0]; dst->w[1] |= src->w[1]; dst->w[2] |= src->w[2]; dst->w[3] |= src->w[3];
}
static int rset_empty(const RegSet *s) { return (s->w[0] | s->w[1] | s->w[2] | s->w[3]) == 0u; }
static int imax(int a, int b) { return a > b ? a : b; }

typedef enum PipeKind { PIPE_GEN = 0, PIPE_FP32, PIPE_INT64, PIPE_LOP3, PIPE_MMA } PipeKind;

typedef enum OpKind {
    OP_LABEL = 0, OP_NOP, OP_EXIT, OP_BRA, OP_BAR_SYNC, OP_WARPSYNC_ALL, OP_BSSY, OP_BSYNC,
    OP_ACQBULK, OP_PREEXIT, OP_S2R, OP_S2UR, OP_LDC, OP_LDCU, OP_MOV_R, OP_MOV_I, OP_MOV_U,
    OP_CS2R_GT, OP_VOTE_ANY, OP_POPC, OP_BREV, OP_FLO_U32_SH, OP_NANOSLEEP, OP_UMOV_I, OP_ULEA_SHL,
    OP_IADD3_R, OP_IADD3_I, OP_IADD64, OP_IMAD_I, OP_IMAD_R, OP_IMAD_WIDE_I, OP_IMAD_WIDE_R,
    OP_SHF_R_I, OP_SHF_R_R, OP_SHF_L_I, OP_SHF_L_R, OP_LOP3_I, OP_LOP3_R, OP_PRMT_I,
    OP_ISETP_R, OP_ISETP_I, OP_FSETP_R, OP_FSETP_I, OP_SEL_I, OP_SEL_R, OP_I2FP_U32,
    OP_FFMA_R, OP_FFMA_I, OP_FADD_R, OP_FADD_I, OP_FMUL_R, OP_FMUL_I, OP_FMNMX_R, OP_MUFU,
    OP_F2FP_BF16_PACK, OP_F2FP_E4M3_PACK, OP_F2FP_E2M1_UNPACK, OP_F2FP_E4M3_UNPACK, OP_HADD2_F32_HALF,
    OP_SHFL_BFLY, OP_SHFL_DOWN, OP_SHFL_UP, OP_SHFL_IDX,
    OP_LDG, OP_LDG256, OP_STG, OP_STG256, OP_LDS_W, OP_STS, OP_LDSM_X4, OP_LDSM_X2,
    OP_HMMA, OP_QMMA_SF, OP_OMMA_SF, OP_LDGSTS128, OP_LDGSTS32, OP_LDGDEPBAR, OP_DEPBAR_LE,
    OP_MEMBAR, OP_ERRBAR, OP_CGAERRBAR, OP_UCGABAR_ARV, OP_UCGABAR_WAIT,
    OP_LD_GEN32, OP_CCTL_IVALL, OP_ATOMG_U32, OP_ATOMG_CAS_U64
} OpKind;

typedef struct CodeOp {
    OpKind kind;
    uint32_t a, b, c, d, e, f, imm, pred, batch_id;
    int32_t offset;
    double fval;
    int flags, pred_neg;
    RegSet reads, writes, mem_addr_reads;
    uint64_t ureads, uwrites;
    uint8_t preads, pwrites, var_lat, is_branch, is_exit, is_bar, is_store;
    uint8_t min_stall, fixed_lat, forced_wait, wr, rd, wait, stall, yield_flag;
    PipeKind pipe;
    int8_t forced_wr;
    const char *label, *target_label;
} CodeOp;

typedef struct Val {
    const char *vtype;
    uint8_t regs[SKL2_MAX_REGS_PER_VAL];
    uint8_t nregs, is_temp, unset_mask;
} Val;

typedef struct RegAlloc {
    uint32_t max_regs, peak, tick, free_tick[256];
    uint8_t used[256];
} RegAlloc;

typedef struct SmemEntry { uint32_t offset, elem_bytes, count; const char *vtype; } SmemEntry;
typedef struct ParamSlot { uint32_t c_off, pbytes; const char *vtype; } ParamSlot;
typedef struct UnsetSnap { Val *val; uint8_t mask; } UnsetSnap;
typedef struct LoadSpec { const char *name, *vtype; int is_256, is_acq; uint32_t wbits, cbits; } LoadSpec;
typedef struct StgSpec { const char *name; uint32_t wbits, cbits; } StgSpec;

typedef struct KernelCompiler {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2LoweredKernel *kdef;
    Skl2Map consts, scopes[64], smem, cached_sr, param_offsets, param_loaded, assigned_vars;
    int strict_reg_budget, cur_line, has_preexit;
    const char *file, *epilogue_label, *loop_end_stack[64];
    RegAlloc alloc;
    CodeOp **ops;
    size_t op_len, op_cap, scope_depth, param_count, temp_depth, loop_depth;
    uint32_t smem_bytes, barriers, bssy_depth, label_counter, batch_counter, zpred;
    uint32_t ur_desc, ur_mma_sel, ur_cga, param_total_bytes;
    Skl2ParamMeta *param_meta;
    Skl2Vec temp_stack[64];
    RegSet recent_mem_addr;
} KernelCompiler;

static uint8_t type_regs(const char *t) {
    if (strcmp(t, "u64") == 0 || strcmp(t, "u32x2") == 0 || strcmp(t, "f32x2") == 0) return 2u;
    if (strcmp(t, "u32x4") == 0 || strcmp(t, "f32x4") == 0) return 4u;
    return strcmp(t, "u32x8") == 0 ? 8u : 1u;
}
static uint32_t type_align(const char *t) {
    if (strcmp(t, "u64") == 0 || strcmp(t, "u32x2") == 0 || strcmp(t, "f32x2") == 0) return 2u;
    if (strcmp(t, "u32x4") == 0 || strcmp(t, "f32x4") == 0 || strcmp(t, "u32x8") == 0) return 4u;
    return 1u;
}
static void ra_init(RegAlloc *ra) { memset(ra, 0, sizeof(*ra)); ra->max_regs = SKL2_REG_LIMIT; }

static int ra_alloc(RegAlloc *ra, uint32_t count, uint32_t align, int prefer_lru, const RegSet *avoid, uint8_t out_regs[SKL2_MAX_REGS_PER_VAL]) {
    if (prefer_lru && ra->peak >= count) {
        int has_best = 0, best_av = 2;
        uint32_t best_tick = 0u, best_r = 0u;
        for (uint32_t r = 0u; r + count <= ra->peak; r += align) {
            int ok = 1, av = 0;
            uint32_t mt = 0u;
            for (uint32_t k = 0u; k < count; ++k) {
                if (ra->used[r + k]) { ok = 0; break; }
                if (avoid != NULL && rset_has(avoid, r + k)) av = 1;
                if (ra->free_tick[r + k] > mt) mt = ra->free_tick[r + k];
            }
            if (ok && (!has_best || av < best_av || (av == best_av && (mt < best_tick || (mt == best_tick && r < best_r))))) {
                has_best = 1; best_av = av; best_tick = mt; best_r = r;
            }
        }
        if (has_best && (best_av == 0 || ra->peak + count > ra->max_regs)) {
            for (uint32_t k = 0u; k < count; ++k) { ra->used[best_r + k] = 1u; out_regs[k] = (uint8_t)(best_r + k); }
            return 1;
        }
    }
    for (uint32_t r = 0u; r + count <= ra->max_regs; r += align) {
        int ok = 1;
        for (uint32_t k = 0u; k < count; ++k)
            if (ra->used[r + k] || (avoid != NULL && rset_has(avoid, r + k))) { ok = 0; break; }
        if (!ok) continue;
        for (uint32_t k = 0u; k < count; ++k) { ra->used[r + k] = 1u; out_regs[k] = (uint8_t)(r + k); }
        if (r + count > ra->peak) ra->peak = r + count;
        return 1;
    }
    return (avoid != NULL && !rset_empty(avoid)) ? ra_alloc(ra, count, align, 0, NULL, out_regs) : 0;
}

static void ra_free_regs(RegAlloc *ra, const uint8_t *regs, uint8_t n) {
    if (n == 0u) return;
    ra->tick++;
    for (uint8_t i = 0u; i < n; ++i)
        if (regs[i] < 255u) { ra->used[regs[i]] = 0u; ra->free_tick[regs[i]] = ra->tick; }
}

#define str_in skl2_str_in_list
#define meta_truthy skl2_meta_truthy

static const LoadSpec *find_load_spec(const char *name) {
    static const LoadSpec kLoads[] = {
        {"ldg256_stream", "u32x8", 1, 0, 0u, ISA_LDG256_POL_EF}, {"ldg256_persist", "u32x8", 1, 0, 0u, ISA_LDG256_POL_EL},
        {"ldg256_default", "u32x8", 1, 0, 0u, ISA_LDG256_POL_DEFAULT}, {"ldg256_sys", "u32x8", 1, 0, 0u, ISA_LDG256_POL_STRONG_SYS},
        {"ldg128_stream", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_EF}, {"ldg128_persist", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_CONSTANT},
        {"ldg128_sys", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_STRONG_SYS}, {"ldg64_stream", "u32x2", 0, 0, ISA_LDG_W_64, ISA_CACHE_EF},
        {"ldg64_persist", "u32x2", 0, 0, ISA_LDG_W_64, ISA_CACHE_CONSTANT}, {"ldg64_u64", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_EF},
        {"ldg64_sys", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_STRONG_SYS}, {"ldg64_gpu", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_STRONG_GPU},
        {"ldg64_acq_sys", "u64", 0, 1, ISA_LDG_W_64, ISA_CACHE_STRONG_SYS}, {"ldg64_acq_gpu", "u64", 0, 1, ISA_LDG_W_64, ISA_CACHE_STRONG_GPU},
        {"ldg32_stream", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_EF}, {"ldg32_persist", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_CONSTANT},
        {"ldg32_sys", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_STRONG_SYS}, {"ldg32_acq_sys", "u32", 0, 1, ISA_LDG_W_32, ISA_CACHE_STRONG_SYS},
        {"ldg16_stream", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_EF}, {"ldg16_persist", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_CONSTANT},
        {"ldg16_sys", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_STRONG_SYS}, {"ldg8_stream", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_EF},
        {"ldg8_persist", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_CONSTANT}, {"ldg8_sys", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_STRONG_SYS}
    };
    for (size_t i = 0u; i < sizeof(kLoads) / sizeof(kLoads[0]); ++i)
        if (strcmp(kLoads[i].name, name) == 0) return &kLoads[i];
    return NULL;
}

static const StgSpec *find_stg_spec(const char *name) {
    static const StgSpec kStgs[] = {
        {"stg128", ISA_STG_W_128, ISA_STG_CACHE_DEFAULT}, {"stg128_stream", ISA_STG_W_128, ISA_STG_CACHE_EF},
        {"stg128_sys", ISA_STG_W_128, ISA_STG_CACHE_STRONG_SYS}, {"stg64", ISA_STG_W_64, ISA_STG_CACHE_DEFAULT},
        {"stg64_sys", ISA_STG_W_64, ISA_STG_CACHE_STRONG_SYS}, {"stg64_gpu", ISA_STG_W_64, ISA_STG_CACHE_STRONG_GPU},
        {"stg32", ISA_STG_W_32, ISA_STG_CACHE_DEFAULT}, {"stg32_stream", ISA_STG_W_32, ISA_STG_CACHE_EF},
        {"stg32_sys", ISA_STG_W_32, ISA_STG_CACHE_STRONG_SYS}, {"stg16", ISA_STG_W_U16, ISA_STG_CACHE_DEFAULT},
        {"stg16_sys", ISA_STG_W_U16, ISA_STG_CACHE_STRONG_SYS}, {"stg8", ISA_STG_W_U8, ISA_STG_CACHE_DEFAULT},
        {"stg8_sys", ISA_STG_W_U8, ISA_STG_CACHE_STRONG_SYS}
    };
    for (size_t i = 0u; i < sizeof(kStgs) / sizeof(kStgs[0]); ++i)
        if (strcmp(kStgs[i].name, name) == 0) return &kStgs[i];
    return NULL;
}

static int is_store_intrinsic(const char *name) {
    static const char *const kEx[] = { "stg256", "stg256_sys", "sts32", "sts64", "sts128", "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128" };
    return find_stg_spec(name) != NULL || str_in(name, kEx, sizeof(kEx) / sizeof(kEx[0]));
}

static const char *const kSrCalls[] = { "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "ntid_x", "ntid_y", "grid_x", "grid_y", "warp_id" };
static int is_sr_call(const char *name) { return str_in(name, kSrCalls, sizeof(kSrCalls) / sizeof(kSrCalls[0])); }

static uint32_t cmp_op_code(const char *op) {
    static const struct { const char *s; uint32_t c; } kCmp[] = {
        {"<", ISA_CMP_LT}, {"==", ISA_CMP_EQ}, {"<=", ISA_CMP_LE}, {">", ISA_CMP_GT}, {"!=", ISA_CMP_NE}, {">=", ISA_CMP_GE}
    };
    for (size_t i = 0u; i < 6u; ++i) if (strcmp(op, kCmp[i].s) == 0) return kCmp[i].c;
    return 0u;
}

static uint32_t bit_lut(const char *op) {
    return strcmp(op, "&") == 0 ? 0xC0u : (strcmp(op, "|") == 0 ? 0xFCu : (strcmp(op, "^") == 0 ? 0x3Cu : 0u));
}

static void check_arity(KernelCompiler *kc, const char *name, size_t n) {
    size_t lo = 99u, hi = 0u;
    if (is_sr_call(name)) lo = hi = 0u;
    else if (find_load_spec(name) != NULL) lo = hi = 1u;
    else if (find_stg_spec(name) != NULL) lo = hi = 2u;
    else {
        static const char *const kA0[] = {
            "pdl_wait", "acqbulk", "pdl_release", "preexit", "membar_sys", "membar_all_sys", "membar_all_gpu",
            "membar_gpu", "errbar", "cctl_ivall", "globaltimer_u64", "ldgdepbar", "cluster_sync", "barrier", "warpsync", "dyn_smem_base"
        };
        static const char *const kA1[] = {
            "ballot", "popc", "brev", "ctz", "bswap32", "bswap64", "nanosleep", "u64_lo", "u64_hi", "u32_to_u64",
            "ldsm_x4", "ldsm_x4_t", "ldsm_x2", "lds32_addr", "lds8_addr", "lds128_addr", "depbar_le", "dyn_lds32",
            "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128", "dyn_lds128_f32", "lo_u32x2", "hi_u32x2", "smem_base",
            "fabsf", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast", "silu", "u32_to_f32",
            "u32_as_f32", "f32_as_u32", "bf16_lo", "bf16_to_f32", "bf16_hi", "f32_to_bf16", "cvt_e2m1x2_f32x2",
            "cvt_e4m3x4_f32x4", "e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32", "pow2_ceil_e8m0_bits",
            "warp_sum", "warp_max", "oct_sum", "oct_max", "quad_max", "quad_sum"
        };
        static const char *const kA2[] = {
            "stg256", "stg256_sys", "stg64_rel_sys", "stg64_rel_gpu", "stg32_rel_sys", "sts32_addr", "sts128_addr",
            "dyn_sts32", "dyn_sts128", "atomg_add_u64", "atomg_max_u64", "atomg_add_u32", "atomg_max_u32",
            "atomg_exch_u32", "u64_pack", "mul_wide_u32", "shfl_idx_u64", "shfl_xor_u64", "ldgsts128_addr", "ldgsts32",
            "param_u32", "param_f32", "param_u64", "lds128", "lds64", "lds32", "maxf", "minf", "fmul_rz", "pack_bf16x2",
            "cvt_f32x2_e4m3x2", "pack_u16x2", "cvt_e2m1x4_f32x4", "pack_u32x2", "shfl_xor", "shfl_down", "shfl_up", "shfl_idx"
        };
        static const char *const kA3[] = {
            "sts32", "sts64", "sts128", "atomg_cas_u64", "ldgsts128", "ldgsts128_z", "prmt_i",
            "hmma16816_bf16", "hmma1688_tf32", "cluster_lds32", "ptr_add", "fma"
        };
        if (str_in(name, kA0, sizeof(kA0) / sizeof(kA0[0]))) lo = hi = 0u;
        else if (str_in(name, kA1, sizeof(kA1) / sizeof(kA1[0]))) lo = hi = 1u;
        else if (str_in(name, kA2, sizeof(kA2) / sizeof(kA2[0]))) lo = hi = 2u;
        else if (str_in(name, kA3, sizeof(kA3) / sizeof(kA3[0]))) lo = hi = 3u;
        else if (strcmp(name, "pack_u32x4") == 0 || strcmp(name, "pack_f32x4") == 0) lo = hi = 4u;
        else if (strcmp(name, "pack_u32x8") == 0) lo = hi = 8u;
        else if (strcmp(name, "qmma_mxf8_e4m3") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0 || strcmp(name, "omma_mxf4") == 0) { lo = 5u; hi = 7u; }
        else if (strcmp(name, "prefetch_l2") == 0) { lo = 1u; hi = 3u; }
    }
    if (lo == 99u) skl2_fail(kc->err, "E_INTRINSIC", kc->file, kc->cur_line, "unknown intrinsic '%s'", name);
    if (n < lo || n > hi) skl2_fail(kc->err, "E_ARG_COUNT", kc->file, kc->cur_line, "intrinsic %s() expects %zu..%zu args, got %zu", name, lo, hi, n);
}

static CodeOp *emit_op(KernelCompiler *kc, OpKind kind) {
    CodeOp *op = (CodeOp *)skl2_arena_alloc(kc->a, sizeof(CodeOp));
    op->kind = kind; op->pred = ISA_PT; op->fixed_lat = 5u; op->pipe = PIPE_GEN;
    op->forced_wr = -1; op->wr = 7u; op->rd = 7u; op->stall = 1u;
    if (kc->op_len >= kc->op_cap) {
        size_t ncap = kc->op_cap > 0u ? kc->op_cap + kc->op_cap : 128u;
        kc->ops = (CodeOp **)skl2_xrealloc(kc->ops, ncap * sizeof(CodeOp *));
        kc->op_cap = ncap;
    }
    kc->ops[kc->op_len++] = op;
    return op;
}

static void emit_label(KernelCompiler *kc, const char *lbl) { emit_op(kc, OP_LABEL)->label = lbl; }
static const char *new_label(KernelCompiler *kc, const char *pfx) { return skl2_arena_sprintf(kc->a, "%s_%u", pfx, ++kc->label_counter); }
static void op_add_r(RegSet *rs, uint32_t r) { rset_add(rs, r); }
static void op_add_val(RegSet *rs, const Val *v) { for (uint8_t i = 0u; i < v->nregs; ++i) rset_add(rs, v->regs[i]); }
static void op_add_ur(uint64_t *m, uint32_t u) { if (u < SKL2_UREG_LIMIT) *m |= (1ull << u); }
static void op_add_pr(uint8_t *m, uint32_t p) { if (p < ISA_PT) *m |= (uint8_t)(1u << p); }
static void op_add_rmem(CodeOp *op, const Val *v) { op_add_val(&op->reads, v); op_add_val(&op->mem_addr_reads, v); }
static void op_add_gptr(CodeOp *op, const Val *ptr, uint32_t ur) {
    op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]);
    op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]);
    op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
}
static void set_recent_ptr(KernelCompiler *kc, const Val *ptr) {
    rset_clear(&kc->recent_mem_addr); rset_add(&kc->recent_mem_addr, ptr->regs[0]); rset_add(&kc->recent_mem_addr, ptr->regs[1]);
}

static CodeOp *emit_bar_op(KernelCompiler *kc, OpKind kind, uint32_t a, uint8_t min_stall, uint8_t yld) {
    CodeOp *op = emit_op(kc, kind); op->a = a; op->is_bar = 1u; op->min_stall = min_stall; op->yield_flag = yld; return op;
}
static CodeOp *emit_bra(KernelCompiler *kc, const char *target, uint32_t pred, int neg) {
    CodeOp *op = emit_op(kc, OP_BRA); op->pred = pred; op->pred_neg = neg; op->is_branch = 1u; op->target_label = target;
    op_add_pr(&op->preads, pred); return op;
}
static CodeOp *emit_mov_i(KernelCompiler *kc, uint32_t rd, uint32_t imm) {
    CodeOp *op = emit_op(kc, OP_MOV_I); op->a = rd; op->imm = imm; op_add_r(&op->writes, rd); return op;
}
static CodeOp *emit_r1(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, int flags, int var_lat, PipeKind pipe) {
    CodeOp *op = emit_op(kc, kind); op->a = rd; op->b = ra; op->flags = flags; op->var_lat = (uint8_t)var_lat; op->pipe = pipe;
    op_add_r(&op->reads, ra); op_add_r(&op->writes, rd); return op;
}
static CodeOp *emit_mov_r(KernelCompiler *kc, uint32_t rd, uint32_t rs) { return emit_r1(kc, OP_MOV_R, rd, rs, 0, 0, PIPE_GEN); }
static CodeOp *emit_mufu(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t mop) {
    CodeOp *op = emit_r1(kc, OP_MUFU, rd, ra, 0, 1, PIPE_GEN); op->c = mop; return op;
}
static CodeOp *emit_r2(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, uint32_t rb, int flags, PipeKind pipe) {
    CodeOp *op = emit_op(kc, kind); op->a = rd; op->b = ra; op->c = rb; op->flags = flags; op->pipe = pipe;
    op_add_r(&op->reads, ra); op_add_r(&op->reads, rb); op_add_r(&op->writes, rd); return op;
}
static CodeOp *emit_r3(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, int flags, PipeKind pipe) {
    CodeOp *op = emit_r2(kc, kind, rd, ra, rb, flags, pipe); op->d = rc; op_add_r(&op->reads, rc); return op;
}
static CodeOp *emit_ri(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, uint32_t imm, uint32_t rc) {
    CodeOp *op = emit_r2(kc, kind, rd, ra, rc, 0, PIPE_GEN); op->imm = imm; return op;
}
static CodeOp *emit_shf_r_i(KernelCompiler *kc, uint32_t rd, uint32_t sh, uint32_t rc, int sgn) {
    CodeOp *op = emit_op(kc, OP_SHF_R_I); op->a = rd; op->b = sh; op->c = rc; op->flags = sgn;
    op_add_r(&op->reads, rc); op_add_r(&op->writes, rd); return op;
}
static CodeOp *emit_lop3_i(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t imm, uint32_t lut, PipeKind pipe) {
    CodeOp *op = emit_ri(kc, OP_LOP3_I, rd, ra, imm, ISA_RZ); op->d = lut; op->pipe = pipe; return op;
}
static CodeOp *emit_lop3_r(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t lut) {
    CodeOp *op = emit_r3(kc, OP_LOP3_R, rd, ra, rb, rc, 0, PIPE_GEN); op->e = lut; return op;
}
static CodeOp *emit_fp_i(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, double fv, uint32_t rc, int flags, PipeKind pipe) {
    CodeOp *op = emit_r2(kc, kind, rd, ra, rc, flags, pipe); op->fval = fv; return op;
}
static CodeOp *emit_isetp_i(KernelCompiler *kc, uint32_t pred, uint32_t ra, uint32_t imm, uint32_t cmp, int is_u, uint8_t lat) {
    CodeOp *op = emit_op(kc, OP_ISETP_I); op->a = pred; op->b = ra; op->imm = imm; op->c = cmp; op->flags = is_u; op->fixed_lat = lat;
    op_add_r(&op->reads, ra); op_add_pr(&op->pwrites, pred); return op;
}
static CodeOp *emit_setp_r(KernelCompiler *kc, OpKind kind, uint32_t pred, uint32_t ra, uint32_t rb, uint32_t cmp, int is_u) {
    CodeOp *op = emit_op(kc, kind); op->a = pred; op->b = ra; op->c = rb; op->d = cmp; op->flags = is_u; op->fixed_lat = 13u;
    op_add_r(&op->reads, ra); op_add_r(&op->reads, rb); op_add_pr(&op->pwrites, pred); return op;
}
static CodeOp *emit_fsetp_i(KernelCompiler *kc, uint32_t pred, uint32_t ra, double fv, uint32_t cmp, uint8_t lat) {
    CodeOp *op = emit_op(kc, OP_FSETP_I); op->a = pred; op->b = ra; op->fval = fv; op->c = cmp; op->fixed_lat = lat;
    op_add_r(&op->reads, ra); op_add_pr(&op->pwrites, pred); return op;
}
static CodeOp *emit_sel_i(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t imm, uint32_t pred, int neg) {
    CodeOp *op = emit_r1(kc, OP_SEL_I, rd, ra, neg, 0, PIPE_GEN); op->imm = imm; op->c = pred; op_add_pr(&op->preads, pred); return op;
}
static CodeOp *emit_sel_r(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t rb, uint32_t pred) {
    CodeOp *op = emit_r2(kc, OP_SEL_R, rd, ra, rb, 0, PIPE_GEN); op->d = pred; op_add_pr(&op->preads, pred); return op;
}
static CodeOp *emit_shfl(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, uint32_t lane, int lane_is_reg) {
    CodeOp *op = emit_r1(kc, kind, rd, ra, 0, 1, PIPE_GEN); op->c = lane; if (lane_is_reg) op_add_r(&op->reads, lane); return op;
}
static CodeOp *emit_iadd64(KernelCompiler *kc, const Val *d, const Val *lhs, const Val *rhs, int flags) {
    CodeOp *op = emit_op(kc, OP_IADD64); op->a = d->regs[0]; op->b = lhs ? lhs->regs[0] : ISA_RZ; op->c = rhs->regs[0]; op->flags = flags;
    if (lhs) op_add_val(&op->reads, lhs);
    op_add_val(&op->reads, rhs); op_add_val(&op->writes, d); op->fixed_lat = 8u; op->pipe = PIPE_INT64; return op;
}
static CodeOp *emit_imad_wide(KernelCompiler *kc, const Val *d, uint32_t ra, uint32_t b_or_imm, int is_imm, const Val *acc) {
    CodeOp *op = emit_op(kc, is_imm ? OP_IMAD_WIDE_I : OP_IMAD_WIDE_R);
    uint32_t acc_r = acc ? acc->regs[0] : ISA_RZ; op->a = d->regs[0]; op->b = ra;
    if (is_imm) { op->imm = b_or_imm; op->c = acc_r; } else { op->c = b_or_imm; op->d = acc_r; op_add_r(&op->reads, b_or_imm); }
    op_add_r(&op->reads, ra); if (acc) op_add_val(&op->reads, acc);
    op_add_val(&op->writes, d); op->fixed_lat = 8u; op->pipe = PIPE_INT64; return op;
}
static CodeOp *emit_ldc(KernelCompiler *kc, const Val *d, uint32_t c_off, uint32_t width) {
    CodeOp *op = emit_op(kc, OP_LDC); op->a = d->regs[0]; op->b = c_off; op->c = width; op->var_lat = 1u; op_add_val(&op->writes, d); return op;
}
static CodeOp *emit_stg_op(KernelCompiler *kc, const Val *ptr, const Val *val, uint32_t wbits, uint32_t cbits, int32_t off, uint32_t pred) {
    CodeOp *op = emit_op(kc, OP_STG);
    op->a = ptr->regs[0]; op->b = val->regs[0]; op->c = kc->ur_desc; op->d = wbits; op->e = cbits;
    op->offset = off; op->pred = pred; op->is_store = 1u;
    op_add_gptr(op, ptr, kc->ur_desc); op_add_rmem(op, val); op_add_pr(&op->preads, pred); return op;
}
static void emit_ldgsts(KernelCompiler *kc, OpKind kind, uint32_t rsm, const Val *ptr, int32_t goff, uint32_t zp) {
    set_recent_ptr(kc, ptr); rset_add(&kc->recent_mem_addr, rsm);
    CodeOp *op = emit_op(kc, kind);
    op->a = rsm; op->b = ptr->regs[0]; op->c = kc->ur_desc; op->d = zp; op->offset = goff; op->is_store = 1u;
    op_add_gptr(op, ptr, kc->ur_desc); op_add_r(&op->reads, rsm); op_add_r(&op->mem_addr_reads, rsm); op_add_pr(&op->preads, zp);
}

static void add_map_live(RegSet *live, const Skl2Map *m) {
    for (size_t i = 0u; i < m->len; ++i) {
        Val *v = (Val *)skl2_map_get(m, m->order[i]);
        if (v != NULL) op_add_val(live, v);
    }
}
static RegSet all_live_regs(KernelCompiler *kc) {
    RegSet live;
    rset_clear(&live);
    for (size_t s = 0u; s < kc->scope_depth; ++s) add_map_live(&live, &kc->scopes[s]);
    add_map_live(&live, &kc->param_loaded);
    add_map_live(&live, &kc->cached_sr);
    for (size_t t = 0u; t < kc->temp_depth; ++t)
        for (size_t i = 0u; i < kc->temp_stack[t].len; ++i)
            if (kc->temp_stack[t].items[i] != NULL) op_add_val(&live, (Val *)kc->temp_stack[t].items[i]);
    return live;
}
static void free_dead_val(RegAlloc *ra, const RegSet *live, const Val *v) {
    uint8_t dead[SKL2_MAX_REGS_PER_VAL], dn = 0u;
    for (uint8_t i = 0u; i < v->nregs; ++i)
        if (!rset_has(live, v->regs[i])) dead[dn++] = v->regs[i];
    if (dn > 0u) ra_free_regs(ra, dead, dn);
}
static void free_if_unreferenced(KernelCompiler *kc, const Val *v) { RegSet live = all_live_regs(kc); free_dead_val(&kc->alloc, &live, v); }
static void push_temps(KernelCompiler *kc) {
    if (kc->temp_depth >= 64u) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "expression nesting exceeds 64");
    skl2_vec_init(&kc->temp_stack[kc->temp_depth++]);
}
static void pop_temps(KernelCompiler *kc, const Val *keep) {
    Skl2Vec popped = kc->temp_stack[--kc->temp_depth];
    if (popped.len > 0u) {
        RegSet live = all_live_regs(kc);
        if (keep != NULL) op_add_val(&live, keep);
        for (size_t i = 0u; i < popped.len; ++i) free_dead_val(&kc->alloc, &live, (Val *)popped.items[i]);
    }
    skl2_vec_free(&popped);
}
static void push_scope(KernelCompiler *kc) {
    if (kc->scope_depth >= 64u) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "scope nesting exceeds 64");
    skl2_map_init(&kc->scopes[kc->scope_depth++]);
}
static void pop_scope(KernelCompiler *kc) {
    Skl2Map frame = kc->scopes[--kc->scope_depth];
    for (size_t i = 0u; i < frame.len; ++i) {
        Val *v = (Val *)skl2_map_get(&frame, frame.order[i]);
        if (v != NULL) free_if_unreferenced(kc, v);
    }
    skl2_map_free(&frame);
}
static Val *lookup_var(KernelCompiler *kc, const char *name) {
    for (size_t s = kc->scope_depth; s > 0u; --s) {
        Val *v = (Val *)skl2_map_get(&kc->scopes[s - 1u], name);
        if (v != NULL) return v;
    }
    return NULL;
}
static void bind_var(KernelCompiler *kc, const char *name, Val *v) { skl2_map_set(&kc->scopes[kc->scope_depth - 1u], name, v); }

static Val *alloc_val(KernelCompiler *kc, const char *vtype, int temp, const RegSet *avoid) {
    Val *v = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
    v->vtype = vtype; v->nregs = type_regs(vtype); v->is_temp = (uint8_t)(temp ? 1u : 0u);
    if (!ra_alloc(&kc->alloc, v->nregs, type_align(vtype), temp, avoid, v->regs))
        skl2_fail(kc->err, "E_REG_SPILL", kc->file, kc->cur_line, "register allocator exhausted (need %u aligned %u, peak %u)", v->nregs, type_align(vtype), kc->alloc.peak);
    if (temp) skl2_vec_push(&kc->temp_stack[kc->temp_depth - 1u], v);
    return v;
}
static uint32_t tmp_r(KernelCompiler *kc, const char *vtype) { return alloc_val(kc, vtype, 1, NULL)->regs[0]; }
static Val *dst_for(KernelCompiler *kc, const char *vtype, Val *hint, int any_scalar, int non_f32) {
    if (hint != NULL) {
        if (any_scalar && hint->nregs == 1u) return hint;
        if (non_f32 && hint->nregs == 1u && strcmp(hint->vtype, "f32") != 0) return hint;
        if (!any_scalar && !non_f32 && strcmp(hint->vtype, vtype) == 0) return hint;
    }
    return alloc_val(kc, vtype, 1, NULL);
}
static Val *make_rz_val(KernelCompiler *kc) {
    Val *v = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
    v->vtype = "u32"; v->nregs = 1u; v->regs[0] = ISA_RZ; return v;
}
static Val *make_lane_val(KernelCompiler *kc, const Val *base, uint32_t idx) {
    Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
    r->vtype = strncmp(base->vtype, "f32", sizeof("f32") - 1u) == 0 ? "f32" : "u32";
    r->nregs = 1u; r->regs[0] = base->regs[idx]; return r;
}
static int try_eval_num(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) {
    return skl2_try_eval_meta(kc->a, e, &kc->consts, mv) && (mv->kind == META_INT || mv->kind == META_FLOAT);
}
static int try_eval_int(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) {
    return skl2_try_eval_meta(kc->a, e, &kc->consts, mv) && mv->kind == META_INT;
}
static int is_wide_int(const Skl2MetaVal *mv) {
    return mv->kind == META_INT && (mv->is_u64 || mv->ival > 0xFFFFFFFFll || mv->ival < -0x80000000ll);
}
static int64_t const_int(KernelCompiler *kc, const Skl2Expr *e, const char *what) {
    Skl2MetaVal mv;
    if (!try_eval_int(kc, e, &mv))
        skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s must be a compile-time integer constant", what);
    return mv.ival;
}
static int64_t const_int_range(KernelCompiler *kc, const Skl2Expr *e, int64_t lo, int64_t hi, const char *what) {
    Skl2MetaVal mv;
    if (!try_eval_int(kc, e, &mv))
        skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s must be a compile-time integer constant", what);
    if (mv.is_u64 || mv.ival < lo || mv.ival > hi)
        skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s %" PRId64 " out of range %" PRId64 "..%" PRId64, what, mv.ival, lo, hi);
    return mv.ival;
}
static SmemEntry *smem_lookup(KernelCompiler *kc, const Skl2Expr *arg) {
    if (arg->kind != EXPR_IDENT || !skl2_map_has(&kc->smem, arg->sval))
        skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined shared array");
    return (SmemEntry *)skl2_map_get(&kc->smem, arg->sval);
}

static void check_undef(KernelCompiler *kc, const char *name) {
    const char *du = strstr(name, "__");
    if (du != NULL) {
        const char *last = du;
        while ((du = strstr(last + 2, "__")) != NULL) last = du;
        char *base = skl2_arena_strndup(kc->a, name, (size_t)(last - name));
        int64_t *n = (int64_t *)skl2_map_get(&kc->kdef->reg_arrays, base);
        if (n != NULL)
            skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "register array %s index %s out of range 0..%" PRId64, base, last + 2, *n - 1);
    }
    skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined identifier '%s'", name);
}

static void fail_uninit(KernelCompiler *kc, const char *name) {
    char nm[256];
    const char *p = name;
    if (p[0] == '_' && p[1] == '_' && p[2] == 'm' && isdigit((unsigned char)p[3])) {
        const char *q = p + 3; while (isdigit((unsigned char)*q)) q++;
        if (*q == '_') p = q + 1;
    }
    const char *du = strstr(p, "__");
    if (du != NULL && isdigit((unsigned char)du[2])) {
        const char *q = du + 2; while (isdigit((unsigned char)*q)) q++;
        if (*q == '\0') { snprintf(nm, sizeof(nm), "%.*s[%s]", (int)(du - p), p, du + 2); goto fail; }
    }
    snprintf(nm, sizeof(nm), "%s", p);
fail:
    skl2_fail(kc->err, "E_UNINIT", kc->file, kc->cur_line, "register '%s' is read before it is assigned", nm);
}

static CodeOp *make_nop_op(Skl2Arena *a, uint8_t wait, uint8_t stall) {
    CodeOp *nop = (CodeOp *)skl2_arena_alloc(a, sizeof(CodeOp));
    nop->kind = OP_NOP; nop->pred = ISA_PT; nop->wr = 7u; nop->rd = 7u;
    nop->wait = wait; nop->forced_wait = wait; nop->stall = stall; nop->yield_flag = 1u;
    return nop;
}

static void require_nregs(KernelCompiler *kc, const Val *v, uint8_t need, const char *what) {
    if (v->nregs != need)
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "%s expects %u-reg value, got %s (%u regs)", what, (unsigned)need, v->vtype, (unsigned)v->nregs);
}

static Val *get_param(KernelCompiler *kc, const char *name) {
    Val *ex = (Val *)skl2_map_get(&kc->param_loaded, name);
    if (ex != NULL) return ex;
    ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, name);
    Val *v = alloc_val(kc, ps->vtype, 0, NULL);
    if (ps->pbytes < 4u) {
        uint32_t bit_off = (ps->c_off & 3u) * 8u, mask = ps->pbytes == 1u ? 0xFFu : 0xFFFFu;
        emit_ldc(kc, v, ps->c_off & ~3u, 32u);
        if (bit_off != 0u) emit_shf_r_i(kc, v->regs[0], bit_off, v->regs[0], 0);
        emit_lop3_i(kc, v->regs[0], v->regs[0], mask, 0xC0u, PIPE_GEN);
    } else emit_ldc(kc, v, ps->c_off, ps->pbytes == 8u ? 64u : 32u);
    skl2_map_set(&kc->param_loaded, name, v);
    return v;
}

static Val *get_sr(KernelCompiler *kc, const char *key) {
    Val *ex = (Val *)skl2_map_get(&kc->cached_sr, key);
    if (ex != NULL) return ex;
    static const struct { const char *k; uint32_t id; int is_c0; } kSr[] = {
        {"ctaid_x", ISA_SR_CTAID_X, 0}, {"ctaid_y", ISA_SR_CTAID_Y, 0}, {"ctaid_z", ISA_SR_CTAID_Z, 0},
        {"tid_x", ISA_SR_TID_X, 0}, {"lane_id", ISA_SR_LANEID, 0}, {"ntid_x", ISA_C0_NTID_X, 1},
        {"ntid_y", ISA_C0_NTID_Y, 1}, {"grid_x", ISA_C0_NCTAID_X, 1}, {"grid_y", ISA_C0_NCTAID_Y, 1}
    };
    Val *v = NULL;
    for (size_t i = 0u; i < sizeof(kSr) / sizeof(kSr[0]); ++i) {
        if (strcmp(key, kSr[i].k) == 0) {
            v = alloc_val(kc, "u32", 0, NULL);
            if (kSr[i].is_c0) emit_ldc(kc, v, kSr[i].id, 32u);
            else { CodeOp *op = emit_op(kc, OP_S2R); op->a = v->regs[0]; op->b = kSr[i].id; op_add_val(&op->writes, v); op->var_lat = 1u; }
            break;
        }
    }
    if (v == NULL && strcmp(key, "warp_id") == 0) {
        Val *tid = get_sr(kc, "tid_x");
        v = alloc_val(kc, "u32", 0, NULL);
        emit_shf_r_i(kc, v->regs[0], 5u, tid->regs[0], 0);
    }
    skl2_map_set(&kc->cached_sr, key, v);
    return v;
}

static Val *eval_expr(KernelCompiler *kc, const Skl2Expr *e, Val *hint);
static Val *eval_into(KernelCompiler *kc, const Skl2Expr *e, Val *dst);
static uint32_t eval_cond(KernelCompiler *kc, const Skl2Expr *e, uint32_t pred);
static uint32_t eval_cmp_val(KernelCompiler *kc, Val *lhs_v, const Skl2Expr *rhs_e, const char *op_str, uint32_t pred);
static void compile_stmt(KernelCompiler *kc, const Skl2Stmt *st);
static void compile_scoped_stmts(KernelCompiler *kc, const Skl2StmtList *stmts);
static void emit_store(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, uint32_t pred);
static void emit_load_call(KernelCompiler *kc, const char *fn_name, Skl2Expr *const *args, Val *dst, int8_t forced_wr, uint32_t batch_id);

static Val *as_u64(KernelCompiler *kc, Val *v) {
    if (strcmp(v->vtype, "u64") == 0 || v->nregs == 2u) return v;
    Val *d = alloc_val(kc, "u64", 1, NULL);
    emit_mov_r(kc, d->regs[0], v->regs[0]);
    if (strcmp(v->vtype, "i32") == 0) emit_shf_r_i(kc, d->regs[1], 31u, v->regs[0], 1);
    else emit_mov_i(kc, d->regs[1], 0u);
    return d;
}

static Val *const_u64(KernelCompiler *kc, int64_t val) {
    Val *d = alloc_val(kc, "u64", 1, NULL);
    emit_mov_i(kc, d->regs[0], (uint32_t)((uint64_t)val & 0xFFFFFFFFu));
    emit_mov_i(kc, d->regs[1], (uint32_t)(((uint64_t)val >> 32u) & 0xFFFFFFFFu));
    return d;
}

static Val *emit_u64_shift_const(KernelCompiler *kc, Val *lhs, int64_t sh, Val *dst, int is_shl) {
    if (sh == 0) return lhs;
    Val *d = dst != NULL ? dst : alloc_val(kc, "u64", 1, NULL);
    if (sh >= 32) {
        if (is_shl) {
            if (sh == 32) emit_mov_r(kc, d->regs[1], lhs->regs[0]);
            else emit_ri(kc, OP_SHF_L_I, d->regs[1], lhs->regs[0], (uint32_t)(sh - 32), ISA_RZ);
            emit_mov_i(kc, d->regs[0], 0u);
        } else {
            if (sh == 32) emit_mov_r(kc, d->regs[0], lhs->regs[1]);
            else emit_shf_r_i(kc, d->regs[0], (uint32_t)(sh - 32), lhs->regs[1], 0);
            emit_mov_i(kc, d->regs[1], 0u);
        }
    } else {
        uint32_t t0 = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32");
        emit_shf_r_i(kc, t0, (uint32_t)(is_shl ? 32 - sh : sh), lhs->regs[0], 0);
        emit_ri(kc, OP_SHF_L_I, t1, lhs->regs[1], (uint32_t)(is_shl ? sh : 32 - sh), ISA_RZ);
        if (is_shl) { emit_lop3_r(kc, d->regs[1], t1, t0, ISA_RZ, 0xFCu); emit_ri(kc, OP_SHF_L_I, d->regs[0], lhs->regs[0], (uint32_t)sh, ISA_RZ); }
        else { emit_lop3_r(kc, d->regs[0], t0, t1, ISA_RZ, 0xFCu); emit_shf_r_i(kc, d->regs[1], (uint32_t)sh, lhs->regs[1], 0); }
    }
    return d;
}

static void has_load_cb(const Skl2Expr *e, void *ctx) {
    static const char *const kMemLoads[] = {
        "lds32", "lds64", "lds128", "lds32_addr", "lds8_addr", "lds128_addr", "ldsm_x4", "ldsm_x4_t",
        "ldsm_x2", "cluster_lds32", "dyn_lds32", "dyn_lds128", "dyn_lds32_f32", "dyn_lds32_bf32",
        "dyn_lds128_f32", "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_u64",
        "atomg_max_u64", "atomg_cas_u64", "globaltimer_u64"
    };
    if (e->kind == EXPR_CALL && (find_load_spec(e->sval) != NULL || str_in(e->sval, kMemLoads, sizeof(kMemLoads) / sizeof(kMemLoads[0]))))
        *(int *)ctx = 1;
}
static int expr_has_load(const Skl2Expr *e) { int f = 0; skl2_walk_expr(e, has_load_cb, &f); return f; }

static void begin_bssy(KernelCompiler *kc, uint32_t *out_bar, const char **out_lbl) {
    if (kc->bssy_depth >= SKL2_BSSY_MAX_DEPTH)
        skl2_fail(kc->err, "E_SYNC_DEPTH", kc->file, kc->cur_line, "control-flow reconvergence depth exceeds SM121 limit (16) in kernel %s", kc->kdef->name);
    const char *lbl = new_label(kc, "RECONV");
    uint32_t bar = kc->bssy_depth++;
    CodeOp *op = emit_op(kc, OP_BSSY);
    op->a = bar; op->is_branch = 1u; op->target_label = lbl;
    *out_bar = bar; *out_lbl = lbl;
}
static void end_bssy(KernelCompiler *kc, const char *lbl_end, uint32_t bar, const char *lbl_reconv) {
    emit_label(kc, lbl_end); emit_bar_op(kc, OP_BSYNC, bar, 0u, 0u); emit_label(kc, lbl_reconv); kc->bssy_depth--;
}

static void emit_branch_cond(KernelCompiler *kc, const Skl2Expr *cond, const char *target, int branch_if_true) {
    if (cond->kind == EXPR_BIN && (strcmp(cond->op, "&&") == 0 || strcmp(cond->op, "||") == 0)) {
        int is_and = strcmp(cond->op, "&&") == 0;
        if (is_and ? !branch_if_true : branch_if_true) {
            emit_branch_cond(kc, cond->a, target, branch_if_true);
            emit_branch_cond(kc, cond->b, target, branch_if_true);
            return;
        }
        const char *skip = new_label(kc, is_and ? "SC_AND" : "SC_OR");
        emit_branch_cond(kc, cond->a, skip, !branch_if_true);
        emit_branch_cond(kc, cond->b, target, branch_if_true);
        emit_label(kc, skip);
        return;
    }
    push_temps(kc);
    emit_bra(kc, target, eval_cond(kc, cond, 0u), !branch_if_true);
    pop_temps(kc, NULL);
}

static int stmts_definitely_terminate(KernelCompiler *kc, const Skl2StmtList *stmts) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_RETURN || st->kind == STMT_BREAK) return 1;
        if (st->kind == STMT_IF) {
            Skl2MetaVal cv;
            if (skl2_try_eval_meta(kc->a, st->e1, &kc->consts, &cv)) {
                if (stmts_definitely_terminate(kc, meta_truthy(&cv) ? &st->body : &st->else_body)) return 1;
            } else if (st->else_body.len > 0u && stmts_definitely_terminate(kc, &st->body) && stmts_definitely_terminate(kc, &st->else_body)) return 1;
        }
    }
    return 0;
}

static size_t snap_unset_masks(KernelCompiler *kc, UnsetSnap **out_snaps) {
    size_t total = 0u, k = 0u;
    for (size_t s = 0u; s < kc->scope_depth; ++s) total += kc->scopes[s].len;
    if (total == 0u) { *out_snaps = NULL; return 0u; }
    UnsetSnap *arr = (UnsetSnap *)skl2_xmalloc(total * sizeof(UnsetSnap));
    for (size_t s = 0u; s < kc->scope_depth; ++s)
        for (size_t i = 0u; i < kc->scopes[s].len; ++i) {
            Val *v = (Val *)skl2_map_get(&kc->scopes[s], kc->scopes[s].order[i]);
            arr[k].val = v; arr[k].mask = v->unset_mask; k++;
        }
    *out_snaps = arr;
    return k;
}
static void restore_unset_masks(const UnsetSnap *snap, size_t n) { for (size_t i = 0u; i < n; ++i) snap[i].val->unset_mask = snap[i].mask; }
static void check_break_valid(KernelCompiler *kc) {
    if (kc->loop_depth == 0u) skl2_fail(kc->err, "E_BREAK", kc->file, kc->cur_line, "break statement outside of loop");
    if (strcmp(kc->loop_end_stack[kc->loop_depth - 1u], "__PIPELINE__") == 0)
        skl2_fail(kc->err, "E_PIPELINE_BREAK", kc->file, kc->cur_line, "break is not allowed inside pipeline for");
}

static void compile_runtime_if(KernelCompiler *kc, const Skl2Expr *cond, const Skl2StmtList *then_body, const Skl2StmtList *else_body) {
    if (then_body->len == 1u && then_body->items[0]->kind == STMT_RETURN && else_body->len == 0u) {
        if (kc->has_preexit) { emit_branch_cond(kc, cond, kc->epilogue_label, 1); return; }
        push_temps(kc);
        uint32_t pred = eval_cond(kc, cond, 0u);
        CodeOp *op = emit_op(kc, OP_EXIT);
        op->pred = pred; op->pred_neg = 0; op_add_pr(&op->preads, pred); op->is_exit = 1u;
        pop_temps(kc, NULL);
        return;
    }
    if (then_body->len == 1u && then_body->items[0]->kind == STMT_BREAK && else_body->len == 0u) {
        check_break_valid(kc);
        emit_branch_cond(kc, cond, kc->loop_end_stack[kc->loop_depth - 1u], 1);
        return;
    }
    if (else_body->len == 0u && then_body->len <= 8u) {
        int all_stores = 1;
        for (size_t i = 0u; i < then_body->len; ++i) {
            const Skl2Stmt *st = then_body->items[i];
            if (st->kind != STMT_EXPR || st->e1->kind != EXPR_CALL || !is_store_intrinsic(st->e1->sval) || expr_has_load(st->e1)) { all_stores = 0; break; }
        }
        if (all_stores) {
            push_temps(kc);
            uint32_t pred = eval_cond(kc, cond, 0u);
            pop_temps(kc, NULL);
            for (size_t i = 0u; i < then_body->len; ++i) {
                push_temps(kc);
                emit_store(kc, then_body->items[i]->e1->sval, then_body->items[i]->e1->args, then_body->items[i]->e1->arg_count, pred);
                pop_temps(kc, NULL);
            }
            return;
        }
    }
    const char *lbl_else = new_label(kc, "ELSE"), *lbl_end = new_label(kc, "ENDIF"), *lbl_reconv = NULL;
    uint32_t bar = 0u;
    begin_bssy(kc, &bar, &lbl_reconv);
    emit_branch_cond(kc, cond, else_body->len > 0u ? lbl_else : lbl_end, 0);
    UnsetSnap *snap = NULL;
    size_t snap_n = snap_unset_masks(kc, &snap);
    uint8_t *then_masks = snap_n > 0u ? (uint8_t *)skl2_xmalloc(snap_n * sizeof(uint8_t)) : NULL;
    int then_term = stmts_definitely_terminate(kc, then_body);
    int else_term = else_body->len > 0u ? stmts_definitely_terminate(kc, else_body) : 0;
    push_scope(kc); compile_scoped_stmts(kc, then_body); pop_scope(kc);
    for (size_t i = 0u; i < snap_n; ++i) then_masks[i] = snap[i].val->unset_mask;
    if (else_body->len > 0u) {
        restore_unset_masks(snap, snap_n);
        emit_bra(kc, lbl_end, ISA_PT, 0);
        emit_label(kc, lbl_else);
        push_scope(kc); compile_scoped_stmts(kc, else_body); pop_scope(kc);
        for (size_t i = 0u; i < snap_n; ++i) {
            uint8_t em = snap[i].val->unset_mask;
            snap[i].val->unset_mask = (then_term && !else_term) ? em :
                ((!then_term && else_term) ? then_masks[i] :
                ((!then_term && !else_term) ? (uint8_t)(then_masks[i] | em) : snap[i].mask));
        }
    } else restore_unset_masks(snap, snap_n);
    free(then_masks); free(snap);
    end_bssy(kc, lbl_end, bar, lbl_reconv);
}

static int32_t check_smem_off(KernelCompiler *kc, int64_t off, const char *what) {
    if (off < -0x800000ll || off > 0x7FFFFFll)
        skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s shared offset %" PRId64 " exceeds 24-bit signed range", what, off);
    return (int32_t)off;
}

static const Skl2Expr *split_smem_idx(KernelCompiler *kc, const Skl2Expr *idx_e, uint32_t elem_bytes, int64_t *out_off) {
    Skl2MetaVal mv;
    if (try_eval_int(kc, idx_e, &mv)) {
        if (!mv.is_u64 && mv.ival >= -0x800000ll && mv.ival <= 0x7FFFFFll) *out_off = mv.ival * (int64_t)elem_bytes;
        else *out_off = (mv.is_u64 || mv.ival > 0) ? 0x1000000ll : -0x1000000ll;
        return NULL;
    }
    if (idx_e->kind == EXPR_BIN && strcmp(idx_e->op, "+") == 0) {
        Skl2MetaVal c;
        int64_t o = 0;
        if (try_eval_int(kc, idx_e->b, &c) && !c.is_u64 && c.ival >= -0x800000ll && c.ival <= 0x7FFFFFll) {
            const Skl2Expr *b = split_smem_idx(kc, idx_e->a, elem_bytes, &o);
            int64_t tot = o + c.ival * (int64_t)elem_bytes;
            if (tot >= -0x800000ll && tot <= 0x7FFFFFll) { *out_off = tot; return b; }
        }
        if (try_eval_int(kc, idx_e->a, &c) && !c.is_u64 && c.ival >= -0x800000ll && c.ival <= 0x7FFFFFll) {
            const Skl2Expr *b = split_smem_idx(kc, idx_e->b, elem_bytes, &o);
            int64_t tot = o + c.ival * (int64_t)elem_bytes;
            if (tot >= -0x800000ll && tot <= 0x7FFFFFll) { *out_off = tot; return b; }
        }
    }
    *out_off = 0;
    return idx_e;
}

static uint32_t eval_smem_addr(KernelCompiler *kc, const Skl2Expr *base_e, uint32_t elem_bytes) {
    if (base_e == NULL) return ISA_RZ;
    Val *idx_v = eval_expr(kc, base_e, NULL);
    if (elem_bytes == 1u) return idx_v->regs[0];
    uint32_t ra = tmp_r(kc, "u32");
    emit_ri(kc, OP_IMAD_I, ra, idx_v->regs[0], elem_bytes, ISA_RZ);
    return ra;
}

static void emit_sts_op(KernelCompiler *kc, uint32_t ra, const Val *val, uint32_t ub, int32_t off, uint32_t pred, int flags) {
    CodeOp *op = emit_op(kc, OP_STS);
    op->a = ra; op->b = val->regs[0]; op->c = ub; op->offset = off; op->pred = pred; op->flags = flags; op->is_store = 1u;
    op_add_r(&op->reads, ra); op_add_r(&op->mem_addr_reads, ra); op_add_rmem(op, val);
    op_add_ur(&op->ureads, ub); op_add_pr(&op->preads, pred);
}

static void emit_smem_store(KernelCompiler *kc, uint32_t base_off, uint32_t elem_bytes, const Skl2Expr *idx_e, const Skl2Expr *val_e, uint32_t pred, int is_128, int is_64) {
    const char *nm = is_128 ? "sts128" : (is_64 ? "sts64" : "sts32");
    int64_t c_off = 0;
    const Skl2Expr *base_e = split_smem_idx(kc, idx_e, elem_bytes, &c_off);
    int32_t soff = check_smem_off(kc, (int64_t)base_off + c_off, nm);
    Val *val = eval_expr(kc, val_e, NULL);
    if (is_64 && val->nregs == 1u) val = as_u64(kc, val);
    require_nregs(kc, val, is_128 ? 4u : (is_64 ? 2u : 1u), nm);
    emit_sts_op(kc, eval_smem_addr(kc, base_e, elem_bytes), val, kc->ur_cga, soff, pred, is_128 ? 2 : (is_64 ? 1 : 0));
}

static Val *emit_smem_load(KernelCompiler *kc, uint32_t base_off, uint32_t elem_bytes, const Skl2Expr *idx_e, Val *dst, int is_128, int is_64) {
    const char *nm = is_128 ? "lds128" : (is_64 ? "lds64" : "lds32");
    require_nregs(kc, dst, is_128 ? 4u : (is_64 ? 2u : 1u), nm);
    int64_t c_off = 0;
    const Skl2Expr *base_e = split_smem_idx(kc, idx_e, elem_bytes, &c_off);
    int32_t soff = check_smem_off(kc, (int64_t)base_off + c_off, nm);
    uint32_t ra = eval_smem_addr(kc, base_e, elem_bytes), ub = kc->ur_cga;
    CodeOp *op = emit_op(kc, OP_LDS_W);
    op->a = dst->regs[0]; op->b = ra; op->c = ub; op->offset = soff;
    op->d = is_128 ? 0x08000C00u : (is_64 ? 0x08000A00u : 0x08000800u);
    op_add_r(&op->reads, ra); op_add_r(&op->mem_addr_reads, ra); op_add_ur(&op->ureads, ub);
    op_add_val(&op->writes, dst); op->var_lat = 1u;
    return dst;
}

static Val *eval_addr_offset(KernelCompiler *kc, const Skl2Expr *e, int is_16bit_disp, int32_t *out_off) {
    if (e->kind == EXPR_CALL && strcmp(e->sval, "ptr_add") == 0) {
        check_arity(kc, "ptr_add", e->arg_count);
        Skl2MetaVal ic, sc;
        if (try_eval_int(kc, e->args[1], &ic) && try_eval_int(kc, e->args[2], &sc)) {
            int64_t lim = is_16bit_disp ? 0x8000ll : 0x800000ll;
            if (ic.ival == 0 || sc.ival == 0) { *out_off = 0; return eval_expr(kc, e->args[0], NULL); }
            if (!ic.is_u64 && !sc.is_u64 && ic.ival >= -lim && ic.ival <= lim && sc.ival >= -lim && sc.ival <= lim) {
                int64_t bo = ic.ival * sc.ival;
                if (bo >= -lim && bo < lim) { *out_off = (int32_t)bo; return eval_expr(kc, e->args[0], NULL); }
            }
        }
    }
    *out_off = 0;
    return eval_expr(kc, e, NULL);
}

static void emit_store(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, uint32_t pred) {
    check_arity(kc, name, argc);
    if (strcmp(name, "sts32_addr") == 0 || strcmp(name, "sts128_addr") == 0) {
        int is128 = strcmp(name, "sts128_addr") == 0;
        Val *ra = eval_expr(kc, args[0], NULL), *val = eval_expr(kc, args[1], NULL);
        require_nregs(kc, ra, 1u, name); require_nregs(kc, val, is128 ? 4u : 1u, name);
        emit_sts_op(kc, ra->regs[0], val, kc->ur_cga, 0, pred, is128 ? 2 : 0);
        return;
    }
    if (strcmp(name, "dyn_sts32") == 0 || strcmp(name, "dyn_sts128") == 0) {
        emit_smem_store(kc, (kc->smem_bytes + 15u) & ~15u, 4u, args[0], args[1], pred, strcmp(name, "dyn_sts128") == 0, 0);
        return;
    }
    if (strcmp(name, "sts32") == 0 || strcmp(name, "sts64") == 0 || strcmp(name, "sts128") == 0) {
        SmemEntry *se = smem_lookup(kc, args[0]);
        emit_smem_store(kc, se->offset, se->elem_bytes, args[1], args[2], pred, strcmp(name, "sts128") == 0, strcmp(name, "sts64") == 0);
        return;
    }
    if (strcmp(name, "stg256") == 0 || strcmp(name, "stg256_sys") == 0) {
        Val *ptr = eval_expr(kc, args[0], NULL), *val = eval_expr(kc, args[1], NULL);
        require_nregs(kc, ptr, 2u, name); require_nregs(kc, val, 8u, name);
        set_recent_ptr(kc, ptr);
        CodeOp *op = emit_op(kc, OP_STG256);
        op->a = ptr->regs[0]; op->b = val->regs[0]; op->c = val->regs[4]; op->d = kc->ur_desc;
        op->flags = strcmp(name, "stg256_sys") == 0 ? 1 : 0; op->pred = pred; op->is_store = 1u;
        op_add_gptr(op, ptr, kc->ur_desc); op_add_rmem(op, val); op_add_pr(&op->preads, pred);
        return;
    }
    int32_t off = 0;
    Val *ptr = eval_addr_offset(kc, args[0], 0, &off);
    const StgSpec *ss = find_stg_spec(name);
    Val *val = eval_expr(kc, args[1], NULL);
    if (ss->wbits == ISA_STG_W_64 && val->nregs == 1u) val = as_u64(kc, val);
    require_nregs(kc, ptr, 2u, name);
    require_nregs(kc, val, ss->wbits == ISA_STG_W_128 ? 4u : (ss->wbits == ISA_STG_W_64 ? 2u : 1u), name);
    set_recent_ptr(kc, ptr);
    emit_stg_op(kc, ptr, val, ss->wbits, ss->cbits, off, pred);
}

static void emit_load_call(KernelCompiler *kc, const char *fn_name, Skl2Expr *const *args, Val *dst, int8_t forced_wr, uint32_t batch_id) {
    const LoadSpec *ls = find_load_spec(fn_name);
    require_nregs(kc, dst, type_regs(ls->vtype), fn_name);
    int32_t off = 0;
    Val *ptr = ls->is_256 ? eval_expr(kc, args[0], NULL) : eval_addr_offset(kc, args[0], 0, &off);
    require_nregs(kc, ptr, 2u, fn_name);
    set_recent_ptr(kc, ptr);
    CodeOp *op = emit_op(kc, ls->is_256 ? OP_LDG256 : OP_LDG);
    if (ls->is_256) { op->a = dst->regs[0]; op->b = dst->regs[4]; op->c = ptr->regs[0]; op->d = kc->ur_desc; op->e = ls->cbits; }
    else { op->a = dst->regs[0]; op->b = ptr->regs[0]; op->c = kc->ur_desc; op->d = ls->wbits; op->e = ls->cbits; op->offset = off; }
    op_add_gptr(op, ptr, kc->ur_desc); op_add_val(&op->writes, dst);
    op->var_lat = 1u; op->forced_wr = forced_wr; op->batch_id = batch_id;
    if (ls->is_acq) emit_bar_op(kc, OP_CCTL_IVALL, 0u, 6u, 0u);
}

static uint32_t emit_cmp_u64(KernelCompiler *kc, Val *lv64, const Skl2Expr *rhs_e, int has_rc, int64_t rc, const char *op_str, uint32_t pred, Val *rhs_v) {
    uint32_t cmp_op = cmp_op_code(op_str), alo = lv64->regs[0], ahi = lv64->regs[1];
    if (strcmp(op_str, "==") == 0 || strcmp(op_str, "!=") == 0) {
        uint32_t t = tmp_r(kc, "u32");
        if (has_rc) {
            uint32_t blo = (uint32_t)((uint64_t)rc & 0xFFFFFFFFu), bhi = (uint32_t)(((uint64_t)rc >> 32u) & 0xFFFFFFFFu);
            if (blo == 0u && bhi == 0u) emit_lop3_r(kc, t, alo, ahi, ISA_RZ, 0xFCu);
            else {
                uint32_t t0 = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32");
                if (blo == 0u) emit_mov_r(kc, t0, alo); else emit_lop3_i(kc, t0, alo, blo, 0x3Cu, PIPE_GEN);
                if (bhi == 0u) emit_mov_r(kc, t1, ahi); else emit_lop3_i(kc, t1, ahi, bhi, 0x3Cu, PIPE_GEN);
                emit_lop3_r(kc, t, t0, t1, ISA_RZ, 0xFCu);
            }
        } else {
            Val *rv64 = as_u64(kc, rhs_v != NULL ? rhs_v : eval_expr(kc, rhs_e, NULL));
            uint32_t t0 = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32");
            emit_lop3_r(kc, t0, alo, rv64->regs[0], ISA_RZ, 0x3Cu);
            emit_lop3_r(kc, t1, ahi, rv64->regs[1], ISA_RZ, 0x3Cu);
            emit_lop3_r(kc, t, t0, t1, ISA_RZ, 0xFCu);
        }
        emit_isetp_i(kc, pred, t, 0u, cmp_op, 1, 13u);
        return pred;
    }
    uint32_t strict_op = (strcmp(op_str, "<") == 0 || strcmp(op_str, "<=") == 0) ? ISA_CMP_LT : ISA_CMP_GT;
    uint32_t one = tmp_r(kc, "u32"), r_lo = tmp_r(kc, "u32"), r_eq = tmp_r(kc, "u32"), r_st = tmp_r(kc, "u32");
    emit_mov_i(kc, one, 1u);
    uint32_t blo, bhi;
    if (has_rc) { blo = (uint32_t)((uint64_t)rc & 0xFFFFFFFFu); bhi = (uint32_t)(((uint64_t)rc >> 32u) & 0xFFFFFFFFu); }
    else { Val *rv64 = as_u64(kc, rhs_v != NULL ? rhs_v : eval_expr(kc, rhs_e, NULL)); blo = rv64->regs[0]; bhi = rv64->regs[1]; }
    uint32_t lhs_r[3] = { alo, ahi, ahi }, rhs_3[3] = { blo, bhi, bhi }, ops[3] = { cmp_op, ISA_CMP_EQ, strict_op }, dst_r[3] = { r_lo, r_eq, r_st };
    for (int i = 0; i < 3; ++i) {
        if (has_rc) emit_isetp_i(kc, pred, lhs_r[i], rhs_3[i], ops[i], 1, 13u);
        else emit_setp_r(kc, OP_ISETP_R, pred, lhs_r[i], rhs_3[i], ops[i], 1);
        emit_sel_i(kc, dst_r[i], one, 0u, pred, 0);
    }
    emit_lop3_r(kc, r_st, r_st, r_eq, r_lo, 0xF8u);
    emit_isetp_i(kc, pred, r_st, 0u, ISA_CMP_NE, 1, 13u);
    return pred;
}

static uint32_t eval_cmp_val(KernelCompiler *kc, Val *lhs_v, const Skl2Expr *rhs_e, const char *op_str, uint32_t pred) {
    uint32_t cmp_op = cmp_op_code(op_str);
    int is_float = strcmp(lhs_v->vtype, "f32") == 0, is_signed = strcmp(lhs_v->vtype, "i32") == 0;
    Skl2MetaVal rc;
    int has_rc = try_eval_num(kc, rhs_e, &rc);
    if (has_rc) {
        if (is_float && rc.kind != META_FLOAT)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot compare f32 with integer constant using '%s'", op_str);
        if (!is_float && rc.kind == META_FLOAT)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot compare %s with float constant using '%s'", lhs_v->vtype, op_str);
    }
    if (strcmp(lhs_v->vtype, "u64") == 0 || (has_rc && is_wide_int(&rc)))
        return emit_cmp_u64(kc, as_u64(kc, lhs_v), rhs_e, has_rc, has_rc ? rc.ival : 0, op_str, pred, NULL);
    if (has_rc) {
        if (is_float) emit_fsetp_i(kc, pred, lhs_v->regs[0], rc.fval, cmp_op, 13u);
        else emit_isetp_i(kc, pred, lhs_v->regs[0], (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu), cmp_op, !is_signed, 13u);
        return pred;
    }
    Val *rhs_v = eval_expr(kc, rhs_e, NULL);
    if (is_float != (strcmp(rhs_v->vtype, "f32") == 0))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot compare %s and %s using '%s'", lhs_v->vtype, rhs_v->vtype, op_str);
    if (strcmp(rhs_v->vtype, "u64") == 0) return emit_cmp_u64(kc, as_u64(kc, lhs_v), rhs_e, 0, 0, op_str, pred, rhs_v);
    emit_setp_r(kc, is_float ? OP_FSETP_R : OP_ISETP_R, pred, lhs_v->regs[0], rhs_v->regs[0], cmp_op,
                is_float ? 0 : !(is_signed || strcmp(rhs_v->vtype, "i32") == 0));
    return pred;
}

static uint32_t eval_cond(KernelCompiler *kc, const Skl2Expr *e, uint32_t pred) {
    if (e->kind == EXPR_BIN && cmp_op_code(e->op) != 0u)
        return eval_cmp_val(kc, eval_expr(kc, e->a, NULL), e->b, e->op, pred);
    Val *v = eval_expr(kc, e, NULL);
    uint32_t r = v->regs[0];
    if (strcmp(v->vtype, "f32") == 0) emit_fsetp_i(kc, pred, r, 0.0, ISA_CMP_NE, 13u);
    else {
        if (strcmp(v->vtype, "u64") == 0) { r = tmp_r(kc, "u32"); emit_lop3_r(kc, r, v->regs[0], v->regs[1], ISA_RZ, 0xFCu); }
        emit_isetp_i(kc, pred, r, 0u, ISA_CMP_NE, 1, 13u);
    }
    return pred;
}

static uint32_t vec_idx(KernelCompiler *kc, const Val *base, int is_field, const char *fkey, const Skl2Expr *idx_e) {
    int64_t idx = -1;
    if (is_field) {
        const char *p = (fkey[0] != '\0' && fkey[1] == '\0') ? strchr("xyzw", fkey[0]) : NULL;
        if (p == NULL) skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "invalid vector field .%s on %s", fkey, base->vtype);
        idx = (int64_t)(p - "xyzw");
    } else idx = const_int(kc, idx_e, "vector index");
    if (idx < 0 || idx >= (int64_t)base->nregs)
        skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "vector index %" PRId64 " out of range for %s (len %u)", idx, base->vtype, base->nregs);
    return (uint32_t)idx;
}

static Val *emit_pack(KernelCompiler *kc, const char *vtype, const uint8_t *src_regs, uint8_t n, Val *hint) {
    Val *d = dst_for(kc, vtype, hint, 0, 0);
    int clobber = 0;
    for (uint8_t i = 0u; !clobber && i < n; ++i)
        for (uint8_t j = (uint8_t)(i + 1u); j < n; ++j)
            if (d->regs[i] == src_regs[j]) { clobber = 1; break; }
    if (clobber) d = alloc_val(kc, vtype, 1, NULL);
    for (uint8_t i = 0u; i < n; ++i) if (d->regs[i] != src_regs[i]) emit_mov_r(kc, d->regs[i], src_regs[i]);
    return d;
}

static void emit_hadd2_quad(KernelCompiler *kc, Val *d, uint32_t h0, uint32_t h1) {
    uint32_t hrs[4] = { h0, h0, h1, h1 };
    for (int i = 0; i < 4; ++i) emit_r1(kc, OP_HADD2_F32_HALF, d->regs[i], hrs[i], i & 1, 0, PIPE_FP32);
}

static Val *eval_bin(KernelCompiler *kc, const char *op, const Skl2Expr *lhs_e, const Skl2Expr *rhs_e, Val *hint) {
    if (cmp_op_code(op) != 0u) {
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        uint32_t pred = eval_cmp_val(kc, eval_expr(kc, lhs_e, NULL), rhs_e, op, 1u), one = tmp_r(kc, "u32");
        emit_mov_i(kc, one, 1u); emit_sel_i(kc, d->regs[0], one, 0u, pred, 0); return d;
    }
    if (strcmp(op, "&&") == 0 || strcmp(op, "||") == 0) {
        int is_and = strcmp(op, "&&") == 0;
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        if (expr_has_load(rhs_e)) {
            const char *lbl_short = new_label(kc, "SC_VAL_SHORT"), *lbl_end = new_label(kc, "SC_VAL_END"), *lbl_reconv = NULL;
            uint32_t bar = 0u;
            begin_bssy(kc, &bar, &lbl_reconv); emit_branch_cond(kc, lhs_e, lbl_short, !is_and);
            push_temps(kc);
            uint32_t p2 = eval_cond(kc, rhs_e, 1u), one = tmp_r(kc, "u32");
            emit_mov_i(kc, one, 1u); emit_sel_i(kc, d->regs[0], one, 0u, p2, 0);
            pop_temps(kc, d);
            emit_bra(kc, lbl_end, ISA_PT, 0); emit_label(kc, lbl_short); emit_mov_i(kc, d->regs[0], is_and ? 0u : 1u);
            end_bssy(kc, lbl_end, bar, lbl_reconv); return d;
        }
        uint32_t p1 = eval_cond(kc, lhs_e, 1u), t1 = tmp_r(kc, "u32"), one = tmp_r(kc, "u32");
        emit_mov_i(kc, one, 1u); emit_sel_i(kc, t1, one, 0u, p1, 0);
        uint32_t p2 = eval_cond(kc, rhs_e, 1u), t2 = tmp_r(kc, "u32");
        emit_sel_i(kc, t2, one, 0u, p2, 0); emit_lop3_r(kc, d->regs[0], t1, t2, ISA_RZ, is_and ? 0xC0u : 0xFCu);
        return d;
    }
    Val *lhs = eval_expr(kc, lhs_e, NULL);
    Skl2MetaVal rc; int has_rc = try_eval_num(kc, rhs_e, &rc);
    if (strcmp(lhs->vtype, "f32") == 0) {
        if (has_rc && rc.kind != META_FLOAT) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and integer constant with operator '%s'", op);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        if (strcmp(op, "/") == 0) {
            Val *rhs = eval_expr(kc, rhs_e, NULL);
            if (strcmp(rhs->vtype, "f32") != 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and %s with operator '/'", rhs->vtype);
            uint32_t inv = tmp_r(kc, "f32");
            emit_mufu(kc, inv, rhs->regs[0], ISA_MUFU_RCP); emit_r2(kc, OP_FMUL_R, d->regs[0], lhs->regs[0], inv, 0, PIPE_GEN); return d;
        }
        if (strcmp(op, "+") != 0 && strcmp(op, "-") != 0 && strcmp(op, "*") != 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "unsupported f32 op '%s'", op);
        if (has_rc) {
            emit_fp_i(kc, strcmp(op, "*") == 0 ? OP_FMUL_I : OP_FADD_I, d->regs[0], lhs->regs[0], strcmp(op, "-") == 0 ? -rc.fval : rc.fval, ISA_RZ, 0, PIPE_FP32);
            return d;
        }
        Val *rhs = eval_expr(kc, rhs_e, NULL);
        if (strcmp(rhs->vtype, "f32") != 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and %s with operator '%s'", rhs->vtype, op);
        emit_r2(kc, strcmp(op, "*") == 0 ? OP_FMUL_R : OP_FADD_R, d->regs[0], lhs->regs[0], rhs->regs[0], strcmp(op, "-") == 0 ? 2 : 0, PIPE_FP32);
        return d;
    }
    if (has_rc && rc.kind == META_FLOAT) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed %s and float constant with operator '%s'", lhs->vtype, op);
    Val *rhs_eval = NULL; int rc64 = has_rc && is_wide_int(&rc);
    if (strcmp(lhs->vtype, "u64") != 0 && !has_rc) {
        rhs_eval = eval_expr(kc, rhs_e, NULL);
        if (strcmp(rhs_eval->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed %s and f32 with operator '%s'", lhs->vtype, op);
    }
    uint32_t lut = bit_lut(op);
    if (strcmp(lhs->vtype, "u64") == 0 || rc64 || (rhs_eval != NULL && strcmp(rhs_eval->vtype, "u64") == 0)) {
        lhs = as_u64(kc, lhs); Val *d = dst_for(kc, "u64", hint, 0, 0);
        if (strcmp(op, "+") == 0 || strcmp(op, "-") == 0) {
            Val *rhs = has_rc ? const_u64(kc, rc.ival) : as_u64(kc, rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL));
            if (strcmp(rhs->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed u64 and f32 with operator '%s'", op);
            emit_iadd64(kc, d, lhs, rhs, strcmp(op, "-") == 0 ? 2 : 0); return d;
        }
        if (lut != 0u) {
            if (has_rc) {
                emit_lop3_i(kc, d->regs[0], lhs->regs[0], (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu), lut, PIPE_GEN);
                emit_lop3_i(kc, d->regs[1], lhs->regs[1], (uint32_t)(((uint64_t)rc.ival >> 32u) & 0xFFFFFFFFu), lut, PIPE_GEN);
            } else {
                Val *rhs = as_u64(kc, rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL));
                if (strcmp(rhs->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed u64 and f32 with operator '%s'", op);
                for (int i = 0; i < 2; ++i) emit_lop3_r(kc, d->regs[i], lhs->regs[i], rhs->regs[i], ISA_RZ, lut);
            }
            return d;
        }
        if ((strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) && has_rc) {
            if (rc.ival < 0 || rc.ival >= 64) skl2_fail(kc->err, "E_SHIFT_RANGE", kc->file, kc->cur_line, "u64 shift count %" PRId64 " out of range 0..63", rc.ival);
            return emit_u64_shift_const(kc, lhs, rc.ival, d, strcmp(op, "<<") == 0);
        }
        if (strcmp(op, "/") == 0) skl2_fail(kc->err, "E_INT_DIV", kc->file, kc->cur_line, "runtime integer division is not supported on u64");
        skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported u64 op '%s'", op);
    }
    const char *res_t = (strcmp(lhs->vtype, "i32") == 0 || (rhs_eval != NULL && strcmp(rhs_eval->vtype, "i32") == 0)) ? "i32" : "u32";
    Val *d = dst_for(kc, res_t, hint, 0, 1);
    if (strcmp(op, "+") == 0 || strcmp(op, "-") == 0 || strcmp(op, "*") == 0) {
        if (has_rc) emit_ri(kc, strcmp(op, "*") == 0 ? OP_IMAD_I : OP_IADD3_I, d->regs[0], lhs->regs[0], (uint32_t)((uint64_t)(strcmp(op, "-") == 0 ? -rc.ival : rc.ival) & 0xFFFFFFFFu), ISA_RZ);
        else emit_r3(kc, strcmp(op, "*") == 0 ? OP_IMAD_R : OP_IADD3_R, d->regs[0], lhs->regs[0], (rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL))->regs[0], ISA_RZ, strcmp(op, "-") == 0 ? 2 : 0, PIPE_GEN);
        return d;
    }
    if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) {
        int is_shl = strcmp(op, "<<") == 0, sgn = !is_shl && strcmp(lhs->vtype, "i32") == 0;
        if (has_rc) {
            if (rc.ival < 0 || rc.ival >= 32) skl2_fail(kc->err, "E_SHIFT_RANGE", kc->file, kc->cur_line, "32-bit shift count %" PRId64 " out of range 0..31", rc.ival);
            if (rc.ival == 0) return lhs;
            if (is_shl) emit_ri(kc, OP_SHF_L_I, d->regs[0], lhs->regs[0], (uint32_t)rc.ival, ISA_RZ);
            else emit_shf_r_i(kc, d->regs[0], (uint32_t)rc.ival, lhs->regs[0], sgn);
            return d;
        }
        Val *rhs = rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL);
        if (is_shl) emit_r3(kc, OP_SHF_L_R, d->regs[0], lhs->regs[0], rhs->regs[0], ISA_RZ, 0, PIPE_GEN);
        else emit_r2(kc, OP_SHF_R_R, d->regs[0], rhs->regs[0], lhs->regs[0], sgn, PIPE_GEN);
        return d;
    }
    if (lut != 0u) {
        if (has_rc) emit_lop3_i(kc, d->regs[0], lhs->regs[0], (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu), lut, PIPE_GEN);
        else emit_lop3_r(kc, d->regs[0], lhs->regs[0], (rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL))->regs[0], ISA_RZ, lut);
        return d;
    }
    if (strcmp(op, "/") == 0) skl2_fail(kc->err, "E_INT_DIV", kc->file, kc->cur_line, "runtime integer division is not supported; use bit shifts or f32");
    skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported integer op '%s'", op);
    return NULL;
}

static void emit_fma_into(KernelCompiler *kc, Skl2Expr *const *args, Val *dst, int allow_zero_c) {
    Val *a = eval_expr(kc, args[0], NULL);
    Skl2MetaVal bc, cc;
    int has_bc = try_eval_num(kc, args[1], &bc);
    if (allow_zero_c && try_eval_num(kc, args[2], &cc) && (cc.kind == META_FLOAT ? cc.fval : (double)cc.ival) == 0.0) {
        if (has_bc) emit_fp_i(kc, OP_FMUL_I, dst->regs[0], a->regs[0], bc.kind == META_FLOAT ? bc.fval : (double)bc.ival, ISA_RZ, 0, PIPE_FP32);
        else emit_r2(kc, OP_FMUL_R, dst->regs[0], a->regs[0], eval_expr(kc, args[1], NULL)->regs[0], 0, PIPE_FP32);
        return;
    }
    Val *c = eval_expr(kc, args[2], NULL);
    if (has_bc) emit_fp_i(kc, OP_FFMA_I, dst->regs[0], a->regs[0], bc.kind == META_FLOAT ? bc.fval : (double)bc.ival, c->regs[0], 0, PIPE_FP32);
    else emit_r3(kc, OP_FFMA_R, dst->regs[0], a->regs[0], eval_expr(kc, args[1], NULL)->regs[0], c->regs[0], 0, PIPE_FP32);
}

static Val *eval_ptr_add(KernelCompiler *kc, Skl2Expr *const *args, Val *hint) {
    Val *base = as_u64(kc, eval_expr(kc, args[0], NULL));
    Skl2MetaVal ic, sc;
    int has_ic = try_eval_int(kc, args[1], &ic), has_sc = try_eval_int(kc, args[2], &sc);
    if (has_ic && has_sc) {
        uint64_t ubo = (uint64_t)ic.ival * (uint64_t)sc.ival;
        int64_t bo = (int64_t)ubo;
        if (ubo == 0ull) return base;
        Val *d = (hint != NULL && strcmp(hint->vtype, "u64") == 0) ? hint : alloc_val(kc, "u64", 1, &kc->recent_mem_addr);
        if (ubo > 0xFFFFFFFFull) { emit_iadd64(kc, d, base, const_u64(kc, bo), 0); return d; }
        uint32_t tmp = tmp_r(kc, "u32");
        emit_mov_i(kc, tmp, (uint32_t)ubo); emit_imad_wide(kc, d, tmp, 1u, 1, base);
        return d;
    }
    Val *idx_v = eval_expr(kc, args[1], NULL), *str_v = has_sc ? NULL : eval_expr(kc, args[2], NULL);
    if (has_sc && sc.ival == 0) return base;
    Val *d = (hint != NULL && strcmp(hint->vtype, "u64") == 0) ? hint : alloc_val(kc, "u64", 1, &kc->recent_mem_addr);
    int str_c_wide = has_sc && (sc.is_u64 || sc.ival < 0 || sc.ival > 0xFFFFFFFFll);
    int idx_signed = strcmp(idx_v->vtype, "i32") == 0, str_signed = str_v != NULL && strcmp(str_v->vtype, "i32") == 0;
    if (strcmp(idx_v->vtype, "u64") == 0 || idx_signed || (str_v != NULL && (strcmp(str_v->vtype, "u64") == 0 || str_signed)) || str_c_wide) {
        Val *idx64 = as_u64(kc, idx_v), *prod = NULL;
        if (has_sc && sc.ival == 1) prod = idx64;
        else if (has_sc && sc.ival > 0 && ((uint64_t)sc.ival & ((uint64_t)sc.ival - 1ull)) == 0ull) {
            int64_t sh = 0;
            for (uint64_t ts = (uint64_t)sc.ival; ts > 1ull; ts >>= 1u) sh++;
            if (sh >= 64) return base;
            prod = emit_u64_shift_const(kc, idx64, sh, NULL, 1);
        } else {
            prod = alloc_val(kc, "u64", 1, NULL);
            if (has_sc) {
                uint32_t blo = (uint32_t)((uint64_t)sc.ival & 0xFFFFFFFFu), bhi = (uint32_t)(((uint64_t)sc.ival >> 32u) & 0xFFFFFFFFu);
                emit_imad_wide(kc, prod, idx64->regs[0], blo, 1, NULL);
                emit_ri(kc, OP_IMAD_I, prod->regs[1], idx64->regs[1], blo, prod->regs[1]);
                if (bhi != 0u) emit_ri(kc, OP_IMAD_I, prod->regs[1], idx64->regs[0], bhi, prod->regs[1]);
            } else {
                Val *str64 = as_u64(kc, str_v);
                emit_imad_wide(kc, prod, idx64->regs[0], str64->regs[0], 0, NULL);
                emit_r3(kc, OP_IMAD_R, prod->regs[1], idx64->regs[1], str64->regs[0], prod->regs[1], 0, PIPE_GEN);
                if (strcmp(str_v->vtype, "u64") == 0 || str_signed)
                    emit_r3(kc, OP_IMAD_R, prod->regs[1], idx64->regs[0], str64->regs[1], prod->regs[1], 0, PIPE_GEN);
            }
        }
        emit_iadd64(kc, d, base, prod, 0);
        return d;
    }
    emit_imad_wide(kc, d, idx_v->regs[0], has_sc ? (uint32_t)sc.ival : str_v->regs[0], has_sc, base);
    return d;
}

static Val *eval_fp_cvt(KernelCompiler *kc, const char *name, Skl2Expr *const *args, Val *hint) {
    if (strcmp(name, "cvt_e2m1x2_f32x2") == 0) {
        uint32_t br = eval_expr(kc, args[0], NULL)->regs[0];
        Val *d = dst_for(kc, "f32x2", hint, 0, 0);
        uint32_t h = tmp_r(kc, "u32");
        emit_r1(kc, OP_F2FP_E2M1_UNPACK, h, br, 0, 0, PIPE_GEN);
        emit_r1(kc, OP_HADD2_F32_HALF, d->regs[0], h, 0, 0, PIPE_FP32);
        emit_r1(kc, OP_HADD2_F32_HALF, d->regs[1], h, 1, 0, PIPE_FP32);
        return d;
    }
    if (strcmp(name, "cvt_e2m1x4_f32x4") == 0) {
        uint32_t wr = eval_expr(kc, args[0], NULL)->regs[0];
        uint32_t sh = (uint32_t)const_int_range(kc, args[1], 0, 16, "cvt_e2m1x4_f32x4 shift");
        Val *d = dst_for(kc, "f32x4", hint, 0, 0);
        uint32_t h0 = tmp_r(kc, "u32"), h1 = tmp_r(kc, "u32");
        uint32_t b0 = sh ? tmp_r(kc, "u32") : wr, b1 = tmp_r(kc, "u32");
        if (sh) emit_shf_r_i(kc, b0, sh, wr, 0);
        emit_shf_r_i(kc, b1, sh + 8u, wr, 0);
        emit_r1(kc, OP_F2FP_E2M1_UNPACK, h0, b0, 0, 0, PIPE_GEN);
        emit_r1(kc, OP_F2FP_E2M1_UNPACK, h1, b1, 0, 0, PIPE_GEN);
        emit_hadd2_quad(kc, d, h0, h1);
        return d;
    }
    if (strcmp(name, "cvt_e4m3x4_f32x4") == 0) {
        uint32_t wr = eval_expr(kc, args[0], NULL)->regs[0];
        Val *d = dst_for(kc, "f32x4", hint, 0, 0);
        uint32_t h0 = tmp_r(kc, "u32"), h1 = tmp_r(kc, "u32");
        emit_r1(kc, OP_F2FP_E4M3_UNPACK, h0, wr, 0, 0, PIPE_GEN);
        emit_r1(kc, OP_F2FP_E4M3_UNPACK, h1, wr, 1, 0, PIPE_GEN);
        emit_hadd2_quad(kc, d, h0, h1);
        return d;
    }
    if (strcmp(name, "e4m3_to_f32") == 0) {
        uint32_t br = eval_expr(kc, args[0], NULL)->regs[0];
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        uint32_t sign = tmp_r(kc, "u32"), absb = tmp_r(kc, "u32"), exp = tmp_r(kc, "u32"), mant = tmp_r(kc, "u32"), sub_s = tmp_r(kc, "f32");
        emit_lop3_i(kc, sign, br, 0x80u, 0xC0u, PIPE_GEN); emit_ri(kc, OP_SHF_L_I, sign, sign, 24u, ISA_RZ);
        emit_lop3_i(kc, absb, br, 0x7Fu, 0xC0u, PIPE_GEN); emit_shf_r_i(kc, exp, 3u, absb, 0);
        emit_lop3_i(kc, mant, absb, 0x07u, 0xC0u, PIPE_GEN);
        emit_r1(kc, OP_I2FP_U32, sub_s, mant, 0, 0, PIPE_GEN); emit_fp_i(kc, OP_FMUL_I, sub_s, sub_s, 1.0 / 512.0, ISA_RZ, 0, PIPE_GEN);
        emit_isetp_i(kc, 2u, exp, 0u, ISA_CMP_NE, 1, 5u);
        emit_ri(kc, OP_IADD3_I, exp, exp, 120u, ISA_RZ); emit_ri(kc, OP_SHF_L_I, exp, exp, 23u, ISA_RZ);
        emit_ri(kc, OP_SHF_L_I, mant, mant, 20u, ISA_RZ); emit_lop3_r(kc, exp, exp, mant, ISA_RZ, 0xFCu);
        emit_sel_r(kc, exp, exp, sub_s, 2u);
        emit_isetp_i(kc, 2u, absb, 0x7Fu, ISA_CMP_EQ, 1, 5u); emit_sel_i(kc, exp, exp, 0x7FC00000u, 2u, 1);
        emit_lop3_r(kc, d->regs[0], exp, sign, ISA_RZ, 0xFCu);
        return d;
    }
    if (strcmp(name, "ue4m3_to_f32") == 0) {
        uint32_t br = eval_expr(kc, args[0], NULL)->regs[0];
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        uint32_t exp = tmp_r(kc, "u32"), mant = tmp_r(kc, "u32"), e_adj = tmp_r(kc, "u32"), e_sh = tmp_r(kc, "u32");
        uint32_t m_sh = tmp_r(kc, "u32"), norm = tmp_r(kc, "u32"), sub_f = tmp_r(kc, "f32"), sub_s = tmp_r(kc, "f32");
        emit_shf_r_i(kc, exp, 3u, br, 0); emit_lop3_i(kc, exp, exp, 0x0Fu, 0xC0u, PIPE_GEN);
        emit_lop3_i(kc, mant, br, 0x07u, 0xC0u, PIPE_GEN); emit_ri(kc, OP_IADD3_I, e_adj, exp, 120u, ISA_RZ);
        emit_ri(kc, OP_SHF_L_I, e_sh, e_adj, 23u, ISA_RZ); emit_ri(kc, OP_SHF_L_I, m_sh, mant, 20u, ISA_RZ);
        emit_lop3_r(kc, norm, e_sh, m_sh, ISA_RZ, 0xFCu);
        emit_r1(kc, OP_I2FP_U32, sub_f, mant, 0, 0, PIPE_GEN); emit_fp_i(kc, OP_FMUL_I, sub_s, sub_f, 1.0 / 512.0, ISA_RZ, 0, PIPE_GEN);
        emit_isetp_i(kc, 2u, exp, 0u, ISA_CMP_NE, 1, 5u); emit_sel_r(kc, d->regs[0], norm, sub_s, 2u);
        return d;
    }
    if (strcmp(name, "ue8m0_to_f32") == 0) {
        uint32_t br = eval_expr(kc, args[0], NULL)->regs[0];
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        uint32_t eb = tmp_r(kc, "u32"), sh = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32");
        emit_lop3_i(kc, eb, br, 0xFFu, 0xC0u, PIPE_GEN); emit_ri(kc, OP_SHF_L_I, sh, eb, 23u, ISA_RZ);
        emit_isetp_i(kc, 2u, eb, 0u, ISA_CMP_EQ, 1, 5u); emit_sel_i(kc, t1, sh, 0x00400000u, 2u, 1);
        emit_isetp_i(kc, 2u, eb, 255u, ISA_CMP_EQ, 1, 5u); emit_sel_i(kc, d->regs[0], t1, 0u, 2u, 1);
        return d;
    }
    if (strcmp(name, "pow2_ceil_e8m0_bits") == 0) {
        uint32_t am = eval_expr(kc, args[0], NULL)->regs[0];
        Val *d = dst_for(kc, "u32", hint, 1, 0);
        uint32_t sc = tmp_r(kc, "f32"), b_add = tmp_r(kc, "u32"), exp = tmp_r(kc, "u32"), cl = tmp_r(kc, "u32");
        emit_fp_i(kc, OP_FMUL_I, sc, am, 1.0 / 448.0, ISA_RZ, 0, PIPE_GEN);
        emit_ri(kc, OP_IADD3_I, b_add, sc, 0x007FFFFFu, ISA_RZ); emit_shf_r_i(kc, exp, 23u, b_add, 0);
        emit_isetp_i(kc, 2u, exp, 254u, ISA_CMP_GT, 1, 5u); emit_sel_i(kc, cl, exp, 254u, 2u, 1);
        emit_fsetp_i(kc, 2u, am, 0.0, ISA_CMP_GT, 5u); emit_sel_i(kc, d->regs[0], cl, 0u, 2u, 0);
        return d;
    }
    return NULL;
}

static Val *eval_shfl_reduce(KernelCompiler *kc, const char *name, Skl2Expr *const *args, Val *hint) {
    if (strcmp(name, "shfl_idx") == 0 || strcmp(name, "shfl_idx_u64") == 0) {
        int is64 = strcmp(name, "shfl_idx_u64") == 0;
        Val *v = eval_expr(kc, args[0], NULL);
        if (is64) v = as_u64(kc, v);
        Skl2MetaVal lc;
        int is_zero = try_eval_int(kc, args[1], &lc) && lc.ival == 0;
        Val *d = dst_for(kc, is64 ? "u64" : v->vtype, hint, 0, 0);
        uint32_t lane = is_zero ? ISA_RZ : eval_expr(kc, args[1], NULL)->regs[0];
        emit_bar_op(kc, OP_WARPSYNC_ALL, 0u, 0u, 0u);
        for (int i = 0; i < (is64 ? 2 : 1); ++i) emit_shfl(kc, OP_SHFL_IDX, d->regs[i], v->regs[i], lane, !is_zero);
        return d;
    }
    if (strcmp(name, "shfl_xor_u64") == 0) {
        Val *v = as_u64(kc, eval_expr(kc, args[0], NULL));
        uint32_t mask = (uint32_t)const_int_range(kc, args[1], 0, 31, "shfl_xor_u64 mask");
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        emit_bar_op(kc, OP_WARPSYNC_ALL, 0u, 0u, 0u);
        for (int i = 0; i < 2; ++i) emit_shfl(kc, OP_SHFL_BFLY, d->regs[i], v->regs[i], mask, 0);
        return d;
    }
    static const struct { const char *n; OpKind k; } kShfl[] = { {"shfl_xor", OP_SHFL_BFLY}, {"shfl_down", OP_SHFL_DOWN}, {"shfl_up", OP_SHFL_UP} };
    for (size_t i = 0u; i < 3u; ++i)
        if (strcmp(name, kShfl[i].n) == 0) {
            Val *v = eval_expr(kc, args[0], NULL);
            uint32_t m = (uint32_t)const_int_range(kc, args[1], 0, 31, "shfl lane arg");
            Val *d = dst_for(kc, v->vtype, hint, 0, 0);
            emit_shfl(kc, kShfl[i].k, d->regs[0], v->regs[0], m, 0);
            return d;
        }
    static const struct { const char *n; size_t start; int is_max; } kRed[] = {
        {"warp_sum", 0u, 0}, {"warp_max", 0u, 1}, {"oct_sum", 2u, 0}, {"oct_max", 2u, 1}, {"quad_max", 3u, 1}, {"quad_sum", 3u, 0}
    };
    for (size_t k = 0u; k < 6u; ++k)
        if (strcmp(name, kRed[k].n) == 0) {
            static const uint32_t kWM[5] = { 16u, 8u, 4u, 2u, 1u };
            Val *d = dst_for(kc, "f32", hint, 0, 0), *v = eval_expr(kc, args[0], d);
            if (d->regs[0] != v->regs[0]) emit_mov_r(kc, d->regs[0], v->regs[0]);
            uint32_t tmp = tmp_r(kc, "f32");
            for (size_t i = kRed[k].start; i < 5u; ++i) {
                emit_shfl(kc, OP_SHFL_BFLY, tmp, d->regs[0], kWM[i], 0);
                if (kRed[k].is_max) emit_r2(kc, OP_FMNMX_R, d->regs[0], d->regs[0], tmp, 1, PIPE_GEN);
                else emit_r2(kc, OP_FADD_R, d->regs[0], d->regs[0], tmp, 0, PIPE_FP32);
            }
            return d;
        }
    return NULL;
}

static Val *eval_bar_intrinsic(KernelCompiler *kc, const char *name, Skl2Expr *const *args) {
    if (strcmp(name, "pdl_release") == 0 || strcmp(name, "preexit") == 0) { kc->has_preexit = 1; return make_rz_val(kc); }
    if (strcmp(name, "prefetch_l2") == 0) return make_rz_val(kc);
    if (strcmp(name, "ldgdepbar") == 0) { emit_bar_op(kc, OP_LDGDEPBAR, 0u, 0u, 0u)->forced_wr = 0; return make_rz_val(kc); }
    if (strcmp(name, "depbar_le") == 0) { emit_bar_op(kc, OP_DEPBAR_LE, (uint32_t)const_int_range(kc, args[0], 0, 63, "depbar_le count"), 7u, 0u); return make_rz_val(kc); }
    if (strcmp(name, "nanosleep") == 0) { emit_bar_op(kc, OP_NANOSLEEP, 0u, 5u, 0u)->imm = (uint32_t)const_int(kc, args[0], "nanosleep duration"); return make_rz_val(kc); }
    static const struct { OpKind k; uint32_t a; uint8_t st, yld; } kSteps[] = {
        {OP_ACQBULK, 0u, 0u, 0u}, {OP_MEMBAR, ISA_MEMBAR_SC_SYS, 6u, 0u}, {OP_MEMBAR, ISA_MEMBAR_ALL_SYS, 6u, 0u},
        {OP_MEMBAR, ISA_MEMBAR_SC_GPU, 6u, 0u}, {OP_CCTL_IVALL, 0u, 6u, 0u},
        {OP_WARPSYNC_ALL, 0u, 0u, 0u}, {OP_MEMBAR, ISA_MEMBAR_ALL_GPU, 6u, 0u}, {OP_ERRBAR, 0u, 6u, 0u},
        {OP_CGAERRBAR, 0u, 6u, 0u}, {OP_UCGABAR_ARV, 0u, 6u, 0u}, {OP_UCGABAR_WAIT, 0u, 6u, 0u}, {OP_CCTL_IVALL, 0u, 6u, 0u},
        {OP_WARPSYNC_ALL, 0u, 0u, 0u}, {OP_BAR_SYNC, 0u, 0u, 0u}, {OP_NOP, 0u, 1u, 1u}
    };
    static const struct { const char *n; uint8_t off, len, set_bar; } kSeq[] = {
        {"pdl_wait", 0u, 1u, 0u}, {"acqbulk", 0u, 1u, 0u}, {"membar_sys", 1u, 1u, 0u}, {"membar_all_sys", 2u, 1u, 0u},
        {"membar_gpu", 3u, 2u, 0u}, {"cctl_ivall", 4u, 1u, 0u}, {"warpsync", 5u, 1u, 0u}, {"cluster_sync", 5u, 7u, 0u},
        {"membar_all_gpu", 6u, 1u, 0u}, {"errbar", 7u, 2u, 0u}, {"barrier", 12u, 3u, 1u}
    };
    for (size_t i = 0u; i < sizeof(kSeq) / sizeof(kSeq[0]); ++i)
        if (strcmp(name, kSeq[i].n) == 0) {
            if (kSeq[i].set_bar && kc->barriers < 1u) kc->barriers = 1u;
            for (uint8_t j = 0u; j < kSeq[i].len; ++j)
                emit_bar_op(kc, kSteps[kSeq[i].off + j].k, kSteps[kSeq[i].off + j].a, kSteps[kSeq[i].off + j].st, kSteps[kSeq[i].off + j].yld);
            return make_rz_val(kc);
        }
    return NULL;
}

static Val *eval_call(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, Val *hint) {
    check_arity(kc, name, argc);
    if (is_sr_call(name)) return get_sr(kc, name);
    Val *rv = eval_bar_intrinsic(kc, name, args);
    if (rv != NULL) return rv;
    if (strcmp(name, "stg64_rel_sys") == 0 || strcmp(name, "stg64_rel_gpu") == 0 || strcmp(name, "stg32_rel_sys") == 0) {
        int32_t off = 0;
        Val *ptr = eval_addr_offset(kc, args[0], 0, &off), *val = eval_expr(kc, args[1], NULL);
        int is64 = strncmp(name, "stg64_", sizeof("stg64_") - 1u) == 0, is_sys = strcmp(name + strlen(name) - (sizeof("_sys") - 1u), "_sys") == 0;
        if (is64 && val->nregs == 1u) val = as_u64(kc, val);
        require_nregs(kc, ptr, 2u, name); require_nregs(kc, val, is64 ? 2u : 1u, name);
        set_recent_ptr(kc, ptr);
        emit_bar_op(kc, OP_MEMBAR, is_sys ? ISA_MEMBAR_ALL_SYS : ISA_MEMBAR_ALL_GPU, 6u, 0u);
        emit_bar_op(kc, OP_ERRBAR, 0u, 6u, 0u); emit_bar_op(kc, OP_CGAERRBAR, 0u, 6u, 0u);
        emit_stg_op(kc, ptr, val, is64 ? ISA_STG_W_64 : ISA_STG_W_32, is_sys ? ISA_STG_CACHE_STRONG_SYS : ISA_STG_CACHE_STRONG_GPU, off, ISA_PT)->is_bar = 1u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "globaltimer_u64") == 0) {
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        uint32_t hi2 = tmp_r(kc, "u32");
        const char *lbl_retry = new_label(kc, "GT_RETRY"), *lbl_end = new_label(kc, "GT_END"), *lbl_reconv = NULL;
        uint32_t bar = 0u;
        begin_bssy(kc, &bar, &lbl_reconv);
        emit_label(kc, lbl_retry);
        CodeOp *op_hi1 = emit_op(kc, OP_CS2R_GT); op_hi1->a = d->regs[1]; op_hi1->b = ISA_SR_GLOBALTIMERHI;
        op_add_r(&op_hi1->writes, d->regs[1]); op_hi1->fixed_lat = 15u; op_hi1->is_bar = 1u;
        CodeOp *op_lo = emit_op(kc, OP_CS2R_GT); op_lo->a = d->regs[0]; op_lo->b = ISA_SR_GLOBALTIMERLO;
        op_add_r(&op_lo->writes, d->regs[0]); op_lo->fixed_lat = 15u; op_lo->is_bar = 1u;
        CodeOp *op_hi2 = emit_op(kc, OP_CS2R_GT); op_hi2->a = hi2; op_hi2->b = ISA_SR_GLOBALTIMERHI;
        op_add_r(&op_hi2->writes, hi2); op_hi2->fixed_lat = 15u; op_hi2->is_bar = 1u;
        emit_setp_r(kc, OP_ISETP_R, 5u, d->regs[1], hi2, ISA_CMP_NE, 1);
        emit_bra(kc, lbl_retry, 5u, 0);
        end_bssy(kc, lbl_end, bar, lbl_reconv);
        return d;
    }
    static const struct { const char *n; int is64; uint32_t ob; } kAtom[] = {
        {"atomg_add_u64", 1, ISA_ATOMG_ADD_64_GPU}, {"atomg_max_u64", 1, ISA_ATOMG_MAX_64_GPU},
        {"atomg_add_u32", 0, ISA_ATOMG_ADD_GPU}, {"atomg_max_u32", 0, ISA_ATOMG_MAX_GPU}, {"atomg_exch_u32", 0, ISA_ATOMG_EXCH_GPU}
    };
    for (size_t i = 0u; i < sizeof(kAtom) / sizeof(kAtom[0]); ++i)
        if (strcmp(name, kAtom[i].n) == 0) {
            Val *ptr = eval_expr(kc, args[0], NULL), *val = eval_expr(kc, args[1], NULL);
            if (kAtom[i].is64 && val->nregs == 1u) val = as_u64(kc, val);
            require_nregs(kc, ptr, 2u, name); require_nregs(kc, val, kAtom[i].is64 ? 2u : 1u, name);
            Val *d = dst_for(kc, kAtom[i].is64 ? "u64" : "u32", hint, 0, 0);
            set_recent_ptr(kc, ptr);
            if (kAtom[i].is64) op_add_val(&kc->recent_mem_addr, val); else rset_add(&kc->recent_mem_addr, val->regs[0]);
            CodeOp *op = emit_op(kc, OP_ATOMG_U32);
            op->a = d->regs[0]; op->b = ptr->regs[0]; op->c = val->regs[0]; op->d = kc->ur_desc; op->e = kAtom[i].ob;
            op_add_gptr(op, ptr, kc->ur_desc);
            if (kAtom[i].is64) op_add_rmem(op, val); else { op_add_r(&op->reads, val->regs[0]); op_add_r(&op->mem_addr_reads, val->regs[0]); }
            op_add_val(&op->writes, d); op->var_lat = 1u; op->is_store = 1u;
            return d;
        }
    if (strcmp(name, "atomg_cas_u64") == 0) {
        int32_t off = 0;
        Val *ptr = eval_addr_offset(kc, args[0], 1, &off), *cmpv = as_u64(kc, eval_expr(kc, args[1], NULL)), *val = as_u64(kc, eval_expr(kc, args[2], NULL));
        require_nregs(kc, ptr, 2u, name);
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        rset_clear(&kc->recent_mem_addr); op_add_val(&kc->recent_mem_addr, ptr); op_add_val(&kc->recent_mem_addr, cmpv); op_add_val(&kc->recent_mem_addr, val);
        CodeOp *op = emit_op(kc, OP_ATOMG_CAS_U64);
        op->a = d->regs[0]; op->b = ptr->regs[0]; op->c = cmpv->regs[0]; op->d = val->regs[0]; op->offset = off;
        op_add_rmem(op, ptr); op_add_rmem(op, cmpv); op_add_rmem(op, val); op_add_val(&op->writes, d); op->var_lat = 1u; op->is_store = 1u;
        return d;
    }
    if (strcmp(name, "ballot") == 0) {
        uint32_t pred = eval_cond(kc, args[0], 2u);
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        emit_bar_op(kc, OP_WARPSYNC_ALL, 0u, 0u, 0u);
        CodeOp *vt = emit_op(kc, OP_VOTE_ANY);
        vt->a = d->regs[0]; vt->b = pred; op_add_pr(&vt->preads, pred); op_add_r(&vt->writes, d->regs[0]); vt->fixed_lat = 13u;
        return d;
    }
    static const struct { const char *n, *vt; OpKind k; uint32_t imm; uint8_t hm; } kUn[] = {
        {"popc", "u32", OP_POPC, 0u, 2u}, {"brev", "u32", OP_BREV, 0u, 2u}, {"bswap32", "u32", OP_PRMT_I, 0x0123u, 2u},
        {"u32_to_f32", "f32", OP_I2FP_U32, 0u, 0u}, {"bf16_lo", "f32", OP_SHF_L_I, 16u, 0u}, {"bf16_to_f32", "f32", OP_SHF_L_I, 16u, 0u},
        {"fabsf", "f32", OP_LOP3_I, 0x7FFFFFFFu, 0u}, {"bf16_hi", "f32", OP_LOP3_I, 0xFFFF0000u, 0u},
        {"f32_to_bf16", "u32", OP_F2FP_BF16_PACK, 0u, 1u}, {"rcp", "f32", OP_MUFU, ISA_MUFU_RCP, 0u},
        {"rsqrt", "f32", OP_MUFU, ISA_MUFU_RSQ, 0u}, {"exp2_ftz", "f32", OP_MUFU, ISA_MUFU_EX2, 0u},
        {"lg2_ftz", "f32", OP_MUFU, ISA_MUFU_LG2, 0u}, {"sin_ftz", "f32", OP_MUFU, ISA_MUFU_SIN, 0u}, {"cos_ftz", "f32", OP_MUFU, ISA_MUFU_COS, 0u}
    };
    for (size_t i = 0u; i < sizeof(kUn) / sizeof(kUn[0]); ++i)
        if (strcmp(name, kUn[i].n) == 0) {
            uint32_t ar = eval_expr(kc, args[0], NULL)->regs[0];
            Val *d = dst_for(kc, kUn[i].vt, hint, kUn[i].hm == 1u, kUn[i].hm == 2u);
            OpKind k = kUn[i].k;
            if (k == OP_MUFU) emit_mufu(kc, d->regs[0], ar, kUn[i].imm);
            else if (k == OP_POPC || k == OP_BREV || k == OP_I2FP_U32) emit_r1(kc, k, d->regs[0], ar, 0, k != OP_I2FP_U32, PIPE_GEN);
            else if (k == OP_LOP3_I) emit_lop3_i(kc, d->regs[0], ar, kUn[i].imm, 0xC0u, PIPE_LOP3);
            else if (k == OP_F2FP_BF16_PACK) emit_r2(kc, k, d->regs[0], ISA_RZ, ar, 0, PIPE_GEN);
            else emit_ri(kc, k, d->regs[0], ar, kUn[i].imm, ISA_RZ);
            return d;
        }
    static const struct { const char *n, *vt; OpKind k; int fl, any_s; } kBin[] = {
        {"maxf", "f32", OP_FMNMX_R, 1, 0}, {"minf", "f32", OP_FMNMX_R, 0, 0},
        {"pack_bf16x2", "u32", OP_F2FP_BF16_PACK, 0, 1}, {"cvt_f32x2_e4m3x2", "u32", OP_F2FP_E4M3_PACK, 0, 1}, {"pack_u16x2", "u32", OP_PRMT_I, 0, 1}
    };
    for (size_t i = 0u; i < sizeof(kBin) / sizeof(kBin[0]); ++i)
        if (strcmp(name, kBin[i].n) == 0) {
            uint32_t ar = eval_expr(kc, args[0], NULL)->regs[0], br = eval_expr(kc, args[1], NULL)->regs[0];
            Val *d = dst_for(kc, kBin[i].vt, hint, kBin[i].any_s, 0);
            if (kBin[i].k == OP_PRMT_I) emit_ri(kc, OP_PRMT_I, d->regs[0], ar, 0x5410u, br);
            else if (kBin[i].k == OP_FMNMX_R) emit_r2(kc, OP_FMNMX_R, d->regs[0], ar, br, kBin[i].fl, PIPE_GEN);
            else emit_r2(kc, kBin[i].k, d->regs[0], br, ar, 0, PIPE_GEN);
            return d;
        }
    if (strcmp(name, "ctz") == 0) {
        uint32_t ar = eval_expr(kc, args[0], NULL)->regs[0];
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        uint32_t tmp = tmp_r(kc, "u32");
        emit_r1(kc, OP_BREV, tmp, ar, 0, 1, PIPE_GEN); emit_r1(kc, OP_FLO_U32_SH, d->regs[0], tmp, 0, 1, PIPE_GEN); return d;
    }
    if (strcmp(name, "bswap64") == 0) {
        Val *a = as_u64(kc, eval_expr(kc, args[0], NULL)), *d = dst_for(kc, "u64", hint, 0, 0);
        uint32_t t0 = tmp_r(kc, "u32");
        emit_ri(kc, OP_PRMT_I, t0, a->regs[1], 0x0123u, ISA_RZ);
        emit_ri(kc, OP_PRMT_I, d->regs[1], a->regs[0], 0x0123u, ISA_RZ);
        emit_mov_r(kc, d->regs[0], t0); return d;
    }
    if (strcmp(name, "u64_pack") == 0) {
        uint8_t lo = eval_expr(kc, args[0], NULL)->regs[0], hi = eval_expr(kc, args[1], NULL)->regs[0];
        uint8_t sr[2] = { lo, hi };
        return emit_pack(kc, "u64", sr, 2u, hint);
    }
    if (strcmp(name, "u64_lo") == 0 || strcmp(name, "u64_hi") == 0)
        return make_lane_val(kc, as_u64(kc, eval_expr(kc, args[0], NULL)), strcmp(name, "u64_hi") == 0);
    if (strcmp(name, "u32_to_u64") == 0) return as_u64(kc, eval_expr(kc, args[0], NULL));
    if (strcmp(name, "mul_wide_u32") == 0) {
        uint32_t ar = eval_expr(kc, args[0], NULL)->regs[0];
        Skl2MetaVal bc; int has_bc = try_eval_int(kc, args[1], &bc);
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        emit_imad_wide(kc, d, ar, has_bc ? (uint32_t)((uint64_t)bc.ival & 0xFFFFFFFFu) : eval_expr(kc, args[1], NULL)->regs[0], has_bc, NULL);
        return d;
    }
    if (strcmp(name, "ldgsts128") == 0) {
        SmemEntry *se = smem_lookup(kc, args[0]);
        Skl2MetaVal ic;
        int has_ic = try_eval_int(kc, args[1], &ic);
        int32_t goff = 0;
        Val *ptr = eval_addr_offset(kc, args[2], 0, &goff);
        require_nregs(kc, ptr, 2u, name);
        uint32_t rsm = tmp_r(kc, "u32");
        if (has_ic) emit_mov_i(kc, rsm, (uint32_t)((uint64_t)se->offset + (uint64_t)ic.ival * (uint64_t)se->elem_bytes));
        else {
            emit_ri(kc, OP_IMAD_I, rsm, eval_expr(kc, args[1], NULL)->regs[0], se->elem_bytes, ISA_RZ);
            if (se->offset != 0u) emit_ri(kc, OP_IADD3_I, rsm, rsm, se->offset, ISA_RZ);
        }
        emit_ldgsts(kc, OP_LDGSTS128, rsm, ptr, goff, ISA_PT);
        return make_rz_val(kc);
    }
    if (strcmp(name, "ldgsts128_z") == 0 || strcmp(name, "ldgsts128_addr") == 0 || strcmp(name, "ldgsts32") == 0) {
        uint32_t rsm = eval_expr(kc, args[0], NULL)->regs[0], zp = ISA_PT;
        int32_t goff = 0;
        Val *ptr = eval_addr_offset(kc, args[1], 0, &goff);
        require_nregs(kc, ptr, 2u, name);
        if (strcmp(name, "ldgsts128_z") == 0) {
            Skl2MetaVal zc;
            if (!(try_eval_int(kc, args[2], &zc) && zc.ival == 1)) zp = eval_cond(kc, args[2], 1u + (kc->zpred++ & 3u));
        }
        emit_ldgsts(kc, strcmp(name, "ldgsts32") == 0 ? OP_LDGSTS32 : OP_LDGSTS128, rsm, ptr, goff, zp);
        return make_rz_val(kc);
    }
    static const struct { const char *n, *vt; OpKind k; uint32_t wb; int fl, any_s; } kLdsAddr[] = {
        {"ldsm_x4", "u32x4", OP_LDSM_X4, 0u, 0, 0}, {"ldsm_x4_t", "u32x4", OP_LDSM_X4, 0u, 1, 0},
        {"ldsm_x2", "u32x2", OP_LDSM_X2, 0u, 0, 0}, {"lds32_addr", "u32", OP_LDS_W, 0x08000800u, 0, 1},
        {"lds8_addr", "u32", OP_LDS_W, 0x08000000u, 0, 1}, {"lds128_addr", "u32x4", OP_LDS_W, 0x08000C00u, 0, 0}
    };
    for (size_t i = 0u; i < sizeof(kLdsAddr) / sizeof(kLdsAddr[0]); ++i)
        if (strcmp(name, kLdsAddr[i].n) == 0) {
            uint32_t ra = eval_expr(kc, args[0], NULL)->regs[0];
            Val *d = dst_for(kc, kLdsAddr[i].vt, hint, kLdsAddr[i].any_s, 0);
            CodeOp *op = emit_op(kc, kLdsAddr[i].k);
            op->a = d->regs[0]; op->b = ra; op->flags = kLdsAddr[i].fl;
            if (kLdsAddr[i].k == OP_LDS_W) { op->c = kc->ur_cga; op->d = kLdsAddr[i].wb; op_add_ur(&op->ureads, kc->ur_cga); }
            op_add_r(&op->reads, ra); op_add_r(&op->mem_addr_reads, ra); op_add_val(&op->writes, d); op->var_lat = 1u;
            return d;
        }
    if (strcmp(name, "prmt_i") == 0) {
        uint32_t lo = eval_expr(kc, args[0], NULL)->regs[0], hi = eval_expr(kc, args[1], NULL)->regs[0];
        uint32_t sel = (uint32_t)(const_int(kc, args[2], "prmt_i selector") & 0xFFFF);
        Val *d = dst_for(kc, "u32", hint, 1, 0);
        emit_ri(kc, OP_PRMT_I, d->regs[0], lo, sel, hi);
        return d;
    }
    if (strcmp(name, "hmma16816_bf16") == 0 || strcmp(name, "hmma1688_tf32") == 0 ||
        strcmp(name, "qmma_mxf8_e4m3") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0 || strcmp(name, "omma_mxf4") == 0) {
        int is_hmma = name[0] == 'h';
        Val *a = eval_expr(kc, args[0], NULL), *b = eval_expr(kc, args[1], NULL);
        Skl2MetaVal cmv;
        Val *c = (!is_hmma && try_eval_int(kc, args[2], &cmv) && cmv.ival == 0) ? NULL : eval_expr(kc, args[2], NULL);
        Val *sa = is_hmma ? NULL : eval_expr(kc, args[3], NULL), *sb = is_hmma ? NULL : eval_expr(kc, args[4], NULL);
        require_nregs(kc, a, 4u, name); require_nregs(kc, b, 2u, name);
        if (c != NULL) require_nregs(kc, c, 4u, name);
        uint32_t ur_s = ISA_URZ;
        if (!is_hmma) {
            require_nregs(kc, sa, 1u, name); require_nregs(kc, sb, 1u, name);
            int64_t ba = argc > 5u ? const_int_range(kc, args[5], 0, 3, "mma ba") : 0, bb = argc > 6u ? const_int_range(kc, args[6], 0, 3, "mma bb") : 0;
            uint32_t sel_imm = (uint32_t)(((bb & 3) << 3) | (ba & 3));
            if (sel_imm != 0u) {
                ur_s = kc->ur_mma_sel;
                CodeOp *um = emit_op(kc, OP_UMOV_I); um->a = ur_s; um->imm = sel_imm; op_add_ur(&um->uwrites, ur_s); um->fixed_lat = 6u;
            }
        }
        Val *d = dst_for(kc, "f32x4", hint, 0, 0);
        CodeOp *op = emit_op(kc, is_hmma ? OP_HMMA : (strcmp(name, "omma_mxf4") == 0 ? OP_OMMA_SF : OP_QMMA_SF));
        op->a = d->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->d = c ? c->regs[0] : ISA_RZ;
        op->flags = (strcmp(name, "hmma1688_tf32") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0) ? 1 : 0;
        if (!is_hmma) {
            op->e = sa->regs[0]; op->f = sb->regs[0]; op->imm = ur_s;
            op_add_r(&op->reads, sa->regs[0]); op_add_r(&op->reads, sb->regs[0]); op_add_ur(&op->ureads, ur_s);
        }
        op_add_val(&op->reads, a); op_add_val(&op->reads, b);
        if (c != NULL) op_add_val(&op->reads, c);
        op_add_val(&op->writes, d); op->fixed_lat = 28u; op->pipe = PIPE_MMA;
        return d;
    }
    if (strcmp(name, "cluster_lds32") == 0) {
        SmemEntry *se = smem_lookup(kc, args[0]);
        uint32_t rk = eval_expr(kc, args[1], NULL)->regs[0], idx = eval_expr(kc, args[2], NULL)->regs[0];
        Val *addr = alloc_val(kc, "u64", 1, NULL);
        uint32_t r_off = tmp_r(kc, "u32");
        Val *d = dst_for(kc, se->vtype, hint, 1, 0);
        emit_ri(kc, OP_IMAD_I, r_off, idx, se->elem_bytes, ISA_RZ);
        emit_ri(kc, OP_IADD3_I, r_off, r_off, se->offset, ISA_RZ);
        emit_ri(kc, OP_SHF_L_I, addr->regs[0], rk, 24u, ISA_RZ);
        emit_r3(kc, OP_IADD3_R, addr->regs[0], addr->regs[0], r_off, ISA_RZ, 0, PIPE_GEN);
        CodeOp *o4 = emit_op(kc, OP_S2UR); o4->a = 7u; o4->b = ISA_SR_SWINHI; op_add_ur(&o4->uwrites, 7u); o4->var_lat = 1u;
        CodeOp *o5 = emit_op(kc, OP_MOV_U); o5->a = addr->regs[1]; o5->b = 7u; op_add_ur(&o5->ureads, 7u); op_add_r(&o5->writes, addr->regs[1]);
        set_recent_ptr(kc, addr);
        CodeOp *o6 = emit_op(kc, OP_LD_GEN32); o6->a = d->regs[0]; o6->b = addr->regs[0]; o6->c = kc->ur_desc;
        op_add_gptr(o6, addr, kc->ur_desc); op_add_val(&o6->writes, d); o6->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "ptr_add") == 0) return eval_ptr_add(kc, args, hint);
    const LoadSpec *ls = find_load_spec(name);
    if (ls != NULL) {
        Val *d = (hint != NULL && hint->nregs == type_regs(ls->vtype)) ? hint : alloc_val(kc, ls->vtype, 1, NULL);
        emit_load_call(kc, name, args, d, -1, 0u);
        return d;
    }
    if (is_store_intrinsic(name)) { emit_store(kc, name, args, argc, ISA_PT); return make_rz_val(kc); }
    if (strcmp(name, "param_u32") == 0 || strcmp(name, "param_f32") == 0 || strcmp(name, "param_u64") == 0) {
        if (args[0]->kind != EXPR_IDENT || !skl2_map_has(&kc->param_offsets, args[0]->sval))
            skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined blob parameter");
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, args[0]->sval);
        int64_t boff = const_int(kc, args[1], "param offset");
        uint32_t width = strcmp(name, "param_u64") == 0 ? 64u : 32u, wb = width / 8u;
        if (boff < 0 || (uint64_t)boff + wb > ps->pbytes || ((uint64_t)boff % wb) != 0u)
            skl2_fail(kc->err, "E_PARAM_BOUNDS", kc->file, kc->cur_line, "%s offset %" PRId64 " out of bounds or misaligned for %s (%uB)", name, boff, args[0]->sval, ps->pbytes);
        Val *d = dst_for(kc, name + 6, hint, 0, 0);
        emit_ldc(kc, d, ps->c_off + (uint32_t)boff, width);
        return d;
    }
    static const struct { const char *n, *vt; uint32_t eb; int is128; } kDynLds[] = {
        {"dyn_lds32", "u32", 4u, 0}, {"dyn_lds32_f32", "f32", 4u, 0}, {"dyn_lds32_bf32", "u32", 1u, 0},
        {"dyn_lds128", "u32x4", 4u, 1}, {"dyn_lds128_f32", "f32x4", 4u, 1}
    };
    for (size_t i = 0u; i < 5u; ++i)
        if (strcmp(name, kDynLds[i].n) == 0)
            return emit_smem_load(kc, (kc->smem_bytes + 15u) & ~15u, kDynLds[i].eb, args[0], dst_for(kc, kDynLds[i].vt, hint, !kDynLds[i].is128, 0), kDynLds[i].is128, 0);
    if (strcmp(name, "lo_u32x2") == 0 || strcmp(name, "hi_u32x2") == 0) {
        Val *v = eval_expr(kc, args[0], NULL);
        if (v->nregs < 4u) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "%s expects >=4-reg value, got %s (%u regs)", name, v->vtype, (unsigned)v->nregs);
        Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
        int off = name[0] == 'l' ? 0 : 2;
        r->vtype = "u32x2"; r->nregs = 2u; r->regs[0] = v->regs[off]; r->regs[1] = v->regs[off + 1];
        return r;
    }
    if (strcmp(name, "smem_base") == 0 || strcmp(name, "dyn_smem_base") == 0) {
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        emit_mov_i(kc, d->regs[0], strcmp(name, "smem_base") == 0 ? smem_lookup(kc, args[0])->offset : ((kc->smem_bytes + 15u) & ~15u));
        return d;
    }
    if (strcmp(name, "lds128") == 0 || strcmp(name, "lds64") == 0 || strcmp(name, "lds32") == 0) {
        SmemEntry *se = smem_lookup(kc, args[0]);
        int is128 = strcmp(name, "lds128") == 0, is64 = strcmp(name, "lds64") == 0;
        const char *vt = is128 ? (strcmp(se->vtype, "f32") == 0 ? "f32x4" : "u32x4") : (is64 ? (strcmp(se->vtype, "u64") == 0 ? "u64" : "u32x2") : se->vtype);
        return emit_smem_load(kc, se->offset, se->elem_bytes, args[1], dst_for(kc, vt, hint, !is128 && !is64, 0), is128, is64);
    }
    if (strcmp(name, "fma") == 0) { Val *d = dst_for(kc, "f32", hint, 0, 0); emit_fma_into(kc, args, d, 0); return d; }
    if (strcmp(name, "fmul_rz") == 0) {
        Skl2MetaVal fc;
        if (!try_eval_num(kc, args[1], &fc)) skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "fmul_rz scale must be a compile-time constant");
        uint32_t ar = eval_expr(kc, args[0], NULL)->regs[0];
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        emit_fp_i(kc, OP_FMUL_I, d->regs[0], ar, fc.kind == META_FLOAT ? fc.fval : (double)fc.ival, ISA_RZ, 1, PIPE_FP32);
        return d;
    }
    if (strcmp(name, "expf_fast") == 0) {
        uint32_t ar = eval_expr(kc, args[0], NULL)->regs[0], sc = tmp_r(kc, "f32");
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        emit_fp_i(kc, OP_FMUL_I, sc, ar, 1.4426950408889634, ISA_RZ, 0, PIPE_GEN);
        emit_mufu(kc, d->regs[0], sc, ISA_MUFU_EX2);
        return d;
    }
    if (strcmp(name, "silu") == 0) {
        uint32_t xr = eval_expr(kc, args[0], NULL)->regs[0];
        uint32_t t0 = tmp_r(kc, "f32"), t1 = tmp_r(kc, "f32"), t2 = tmp_r(kc, "f32"), t3 = tmp_r(kc, "f32");
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        emit_fp_i(kc, OP_FMUL_I, t0, xr, -1.4426950408889634, ISA_RZ, 0, PIPE_GEN);
        emit_mufu(kc, t1, t0, ISA_MUFU_EX2);
        emit_fp_i(kc, OP_FADD_I, t2, t1, 1.0, ISA_RZ, 0, PIPE_GEN);
        emit_mufu(kc, t3, t2, ISA_MUFU_RCP);
        emit_r2(kc, OP_FMUL_R, d->regs[0], xr, t3, 0, PIPE_GEN);
        return d;
    }
    if (strcmp(name, "u32_as_f32") == 0 || strcmp(name, "f32_as_u32") == 0) {
        Val *v = eval_expr(kc, args[0], hint), *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
        *r = *v; r->vtype = strcmp(name, "u32_as_f32") == 0 ? "f32" : "u32";
        return r;
    }
    if ((rv = eval_fp_cvt(kc, name, args, hint)) != NULL) return rv;
    if (strcmp(name, "pack_u32x2") == 0 || strcmp(name, "pack_u32x4") == 0 || strcmp(name, "pack_f32x4") == 0 || strcmp(name, "pack_u32x8") == 0) {
        uint8_t sregs[SKL2_MAX_REGS_PER_VAL];
        for (size_t i = 0u; i < argc; ++i) sregs[i] = eval_expr(kc, args[i], NULL)->regs[0];
        return emit_pack(kc, name + 5, sregs, (uint8_t)argc, hint);
    }
    if ((rv = eval_shfl_reduce(kc, name, args, hint)) != NULL) return rv;
    skl2_fail(kc->err, "E_INTRINSIC", kc->file, kc->cur_line, "unknown intrinsic '%s'", name);
    return NULL;
}

static Val *eval_expr(KernelCompiler *kc, const Skl2Expr *e, Val *hint) {
    Skl2MetaVal cval;
    if (try_eval_num(kc, e, &cval)) {
        if (cval.kind == META_FLOAT) {
            Val *d = dst_for(kc, "f32", hint, 0, 0);
            emit_mov_i(kc, d->regs[0], isa_f32_bits(cval.fval));
            return d;
        }
        int need64 = (hint != NULL && strcmp(hint->vtype, "u64") == 0) || is_wide_int(&cval);
        Val *d = need64 ? dst_for(kc, "u64", hint, 0, 0) : dst_for(kc, "u32", hint, 0, 1);
        emit_mov_i(kc, d->regs[0], (uint32_t)((uint64_t)cval.ival & 0xFFFFFFFFu));
        if (d->nregs == 2u) emit_mov_i(kc, d->regs[1], (uint32_t)(((uint64_t)cval.ival >> 32u) & 0xFFFFFFFFu));
        return d;
    }
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval);
        if (v != NULL) { if (v->unset_mask != 0u) fail_uninit(kc, e->sval); return v; }
        if (skl2_map_has(&kc->param_offsets, e->sval)) return get_param(kc, e->sval);
        check_undef(kc, e->sval);
    }
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) {
        Val *base = e->a->kind == EXPR_IDENT ? lookup_var(kc, e->a->sval) : NULL;
        int is_var = base != NULL;
        if (!is_var) base = eval_expr(kc, e->a, NULL);
        uint32_t idx = vec_idx(kc, base, e->kind == EXPR_FIELD, e->sval, e->b);
        if (is_var && (base->unset_mask & (uint8_t)(1u << idx)) != 0u) fail_uninit(kc, e->a->sval);
        return make_lane_val(kc, base, idx);
    }
    if (e->kind == EXPR_TERNARY) {
        Skl2MetaVal cv, fc;
        if (skl2_try_eval_meta(kc->a, e->a, &kc->consts, &cv)) return eval_expr(kc, meta_truthy(&cv) ? e->b : e->c, hint);
        Val *tv = eval_expr(kc, e->b, NULL);
        int has_fc = try_eval_num(kc, e->c, &fc);
        if (has_fc) {
            if (strcmp(tv->vtype, "f32") == 0 && fc.kind != META_FLOAT) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "ternary mixes f32 and integer constant");
            if (strcmp(tv->vtype, "f32") != 0 && fc.kind == META_FLOAT) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "ternary mixes %s and float constant", tv->vtype);
        }
        int fc64 = has_fc && is_wide_int(&fc);
        if (has_fc && strcmp(tv->vtype, "u64") != 0 && !fc64 && tv->nregs == 1u) {
            Val *d = dst_for(kc, tv->vtype, hint, 0, 0);
            uint32_t pred = eval_cond(kc, e->a, 1u);
            emit_sel_i(kc, d->regs[0], tv->regs[0], strcmp(tv->vtype, "f32") == 0 ? isa_f32_bits(fc.fval) : (uint32_t)((uint64_t)fc.ival & 0xFFFFFFFFu), pred, 0);
            return d;
        }
        Val *fv = (has_fc && (strcmp(tv->vtype, "u64") == 0 || fc64)) ? const_u64(kc, fc.ival) : eval_expr(kc, e->c, NULL);
        if ((strcmp(tv->vtype, "f32") == 0) != (strcmp(fv->vtype, "f32") == 0))
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "ternary branches mix %s and %s", tv->vtype, fv->vtype);
        Val *d = NULL;
        if (strcmp(tv->vtype, "u64") == 0 || strcmp(fv->vtype, "u64") == 0) { tv = as_u64(kc, tv); fv = as_u64(kc, fv); d = dst_for(kc, "u64", hint, 0, 0); }
        else d = dst_for(kc, (strcmp(tv->vtype, "i32") == 0 || strcmp(fv->vtype, "i32") == 0) ? "i32" : tv->vtype, hint, 0, 0);
        uint32_t pred = eval_cond(kc, e->a, 1u);
        for (uint8_t i = 0u; i < d->nregs; ++i) emit_sel_r(kc, d->regs[i], tv->regs[i], fv->regs[i], pred);
        return d;
    }
    if (e->kind == EXPR_UN) {
        Val *v = eval_expr(kc, e->a, NULL), *d = dst_for(kc, v->vtype, hint, 0, 0);
        if (strcmp(e->op, "-") == 0) {
            if (strcmp(v->vtype, "f32") == 0) emit_lop3_i(kc, d->regs[0], v->regs[0], 0x80000000u, 0x3Cu, PIPE_GEN);
            else if (strcmp(v->vtype, "u64") == 0) emit_iadd64(kc, d, NULL, v, 2);
            else emit_r3(kc, OP_IADD3_R, d->regs[0], ISA_RZ, v->regs[0], ISA_RZ, 2, PIPE_GEN);
        } else if (strcmp(e->op, "~") == 0) {
            if (strcmp(v->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "bitwise '~' cannot be applied to f32");
            for (uint8_t i = 0u; i < d->nregs; ++i) emit_lop3_i(kc, d->regs[i], v->regs[i], 0u, 0x0Fu, PIPE_GEN);
        } else skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported runtime unary op '%s'", e->op);
        return d;
    }
    if (e->kind == EXPR_BIN) return eval_bin(kc, e->op, e->a, e->b, hint);
    if (e->kind == EXPR_CALL) return eval_call(kc, e->sval, e->args, e->arg_count, hint);
    skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported expr kind");
    return NULL;
}

static Val *eval_into(KernelCompiler *kc, const Skl2Expr *e, Val *dst) {
    if (e->kind == EXPR_CALL && find_load_spec(e->sval) != NULL) {
        check_arity(kc, e->sval, e->arg_count); emit_load_call(kc, e->sval, e->args, dst, -1, 0u); return dst;
    }
    if (e->kind == EXPR_CALL && strcmp(e->sval, "fma") == 0) {
        check_arity(kc, "fma", e->arg_count); emit_fma_into(kc, e->args, dst, 1); return dst;
    }
    Skl2MetaVal cval;
    if (try_eval_num(kc, e, &cval)) {
        if (strcmp(dst->vtype, "f32") == 0 && cval.kind != META_FLOAT) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign integer literal %" PRId64 " to f32", cval.ival);
        if (strcmp(dst->vtype, "f32") != 0 && cval.kind == META_FLOAT) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign float literal to %s", dst->vtype);
    }
    Val *val = eval_expr(kc, e, dst);
    int widened = strcmp(dst->vtype, "u64") == 0 && val->nregs == 1u && strcmp(val->vtype, "f32") != 0;
    if ((val->nregs != dst->nregs && !widened) ||
        (dst->nregs == 1u && val->nregs == 1u && (strcmp(dst->vtype, "f32") == 0) != (strcmp(val->vtype, "f32") == 0)))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign %s value to %s", val->vtype, dst->vtype);
    int same = (val->nregs == dst->nregs);
    for (uint8_t i = 0u; same && i < dst->nregs; ++i) if (val->regs[i] != dst->regs[i]) same = 0;
    if (!same) {
        uint8_t n = val->nregs < dst->nregs ? val->nregs : dst->nregs;
        for (uint8_t i = 0u; i < n; ++i) emit_mov_r(kc, dst->regs[i], val->regs[i]);
        if (dst->nregs == 2u && val->nregs == 1u) {
            if (strcmp(val->vtype, "i32") == 0) emit_shf_r_i(kc, dst->regs[1], 31u, val->regs[0], 1);
            else emit_mov_i(kc, dst->regs[1], 0u);
        }
    }
    return dst;
}

static Val *eval_lvalue(KernelCompiler *kc, const Skl2Expr *e, Val **out_root, int *out_lane) {
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval);
        if (v != NULL) { if (out_root) *out_root = v; if (out_lane) *out_lane = -1; return v; }
        if (skl2_map_has(&kc->param_offsets, e->sval)) skl2_fail(kc->err, "E_ASSIGN_PARAM", kc->file, kc->cur_line, "cannot assign to kernel parameter '%s'", e->sval);
        check_undef(kc, e->sval);
    }
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) {
        Val *root = NULL, *base = eval_lvalue(kc, e->a, &root, NULL);
        uint32_t idx = vec_idx(kc, base, e->kind == EXPR_FIELD, e->sval, e->b);
        if (out_root) *out_root = root;
        if (out_lane) *out_lane = (int)idx;
        return make_lane_val(kc, base, idx);
    }
    skl2_fail(kc->err, "E_SYNTAX", kc->file, kc->cur_line, "invalid lvalue");
    return NULL;
}

static void compile_assign(KernelCompiler *kc, const char *op, const Skl2Expr *lhs, const Skl2Expr *rhs) {
    Val *root = NULL;
    int lane = -1;
    Val *dst = eval_lvalue(kc, lhs, &root, &lane);
    if (strcmp(op, "=") == 0) eval_into(kc, rhs, dst);
    else {
        Skl2Expr bin;
        memset(&bin, 0, sizeof(bin));
        char bop[2] = { op[0], '\0' };
        bin.kind = EXPR_BIN; bin.op = skl2_arena_strdup(kc->a, bop); bin.a = (Skl2Expr *)lhs; bin.b = (Skl2Expr *)rhs;
        eval_into(kc, &bin, dst);
    }
    if (root != NULL) root->unset_mask = lane >= 0 ? (uint8_t)(root->unset_mask & ~(1u << (unsigned)lane)) : 0u;
}

static void mark_assign_lhs(const Skl2Stmt *st, Skl2Map *assigned) {
    const Skl2Expr *lhs = st->e1;
    while (lhs != NULL && (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD)) lhs = lhs->a;
    if (lhs != NULL && lhs->kind == EXPR_IDENT) skl2_map_set(assigned, lhs->sval, (void *)1);
}
static int collect_assigned_cb(const Skl2Stmt *st, void *ctx) {
    Skl2Map *assigned = (Skl2Map *)ctx;
    if (st->kind == STMT_ASSIGN) mark_assign_lhs(st, assigned);
    else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
        skl2_map_set(assigned, st->name, (void *)1);
        if (st->step != NULL && st->step->kind == STMT_ASSIGN) mark_assign_lhs(st->step, assigned);
    }
    return 0;
}
static void collect_assigned_stmts(const Skl2StmtList *stmts, Skl2Map *assigned) { (void)skl2_walk_stmts(stmts, collect_assigned_cb, assigned); }

typedef struct PipeDepCtx { const Skl2Map *forbid1, *forbid2; const char *forbid_nm; int bad; } PipeDepCtx;
static void pipe_dep_cb(const Skl2Expr *e, void *ctx) {
    PipeDepCtx *pd = (PipeDepCtx *)ctx;
    if (e->kind != EXPR_IDENT) return;
    if ((pd->forbid1 && skl2_map_has(pd->forbid1, e->sval)) ||
        (pd->forbid2 && skl2_map_has(pd->forbid2, e->sval)) ||
        (pd->forbid_nm && strcmp(e->sval, pd->forbid_nm) == 0)) pd->bad = 1;
}

static int can_pipeline_loop(const char *vtype, const char *var, const Skl2Expr *cond, const Skl2Stmt *step, const Skl2StmtList *body) {
    if (type_regs(vtype) != 1u || strcmp(vtype, "f32") == 0) return 0;
    if (cond->kind != EXPR_BIN || strcmp(cond->op, "<") != 0 || cond->a->kind != EXPR_IDENT || strcmp(cond->a->sval, var) != 0) return 0;
    if (step == NULL || step->kind != STMT_ASSIGN || strcmp(step->op, "+=") != 0 || step->e1->kind != EXPR_IDENT || strcmp(step->e1->sval, var) != 0) return 0;
    size_t loads = 0u;
    for (size_t i = 0u; i < body->len; ++i) {
        const Skl2Stmt *st = body->items[i];
        if (st->kind == STMT_DECL && st->e1 != NULL && st->e1->kind == EXPR_CALL && find_load_spec(st->e1->sval) != NULL) loads++;
        else break;
    }
    if (loads < 1u || loads >= body->len) return 0;
    Skl2Map body_mut = {0}, load_names = {0};
    collect_assigned_stmts(body, &body_mut);
    PipeDepCtx hc = { &body_mut, NULL, var, skl2_map_has(&body_mut, var) };
    skl2_walk_expr(cond->b, pipe_dep_cb, &hc);
    skl2_walk_expr(step->e2, pipe_dep_cb, &hc);
    for (size_t i = 0u; !hc.bad && i < loads; ++i) {
        PipeDepCtx lc = { &body_mut, &load_names, NULL, 0 };
        skl2_walk_expr(body->items[i]->e1, pipe_dep_cb, &lc);
        if (lc.bad) hc.bad = 1;
        skl2_map_set(&load_names, body->items[i]->name, (void *)1);
    }
    skl2_map_free(&body_mut); skl2_map_free(&load_names);
    return !hc.bad;
}

static void emit_step_add(KernelCompiler *kc, Val *dst_v, Val *src_v, const Skl2Expr *step_expr) {
    push_temps(kc);
    Skl2MetaVal sc;
    if (try_eval_int(kc, step_expr, &sc)) emit_ri(kc, OP_IADD3_I, dst_v->regs[0], src_v->regs[0], (uint32_t)((uint64_t)sc.ival & 0xFFFFFFFFu), ISA_RZ);
    else emit_r3(kc, OP_IADD3_R, dst_v->regs[0], src_v->regs[0], eval_expr(kc, step_expr, NULL)->regs[0], ISA_RZ, 0, PIPE_GEN);
    pop_temps(kc, NULL);
}
static void emit_pipe_loads(KernelCompiler *kc, const Skl2Stmt *st, size_t load_count, Skl2Map *bank, int8_t bar) {
    uint32_t bid = ++kc->batch_counter;
    push_temps(kc);
    for (size_t i = 0u; i < load_count; ++i) {
        const Skl2Stmt *ls = st->body.items[i]; kc->cur_line = ls->line;
        check_arity(kc, ls->e1->sval, ls->e1->arg_count);
        emit_load_call(kc, ls->e1->sval, ls->e1->args, (Val *)skl2_map_get(bank, ls->name), bar, bid);
    }
    pop_temps(kc, NULL);
}
static void compile_pipe_body(KernelCompiler *kc, const Skl2Stmt *st, size_t load_count, Skl2Map *bank, int8_t bar) {
    UnsetSnap *psnap = NULL; size_t psnap_n = snap_unset_masks(kc, &psnap);
    push_scope(kc);
    for (size_t i = 0u; i < bank->len; ++i) bind_var(kc, bank->order[i], (Val *)skl2_map_get(bank, bank->order[i]));
    push_scope(kc);
    size_t start_idx = kc->op_len;
    if (kc->loop_depth >= 64u) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "loop nesting exceeds 64");
    kc->loop_end_stack[kc->loop_depth++] = "__PIPELINE__";
    for (size_t i = load_count; i < st->body.len; ++i) compile_stmt(kc, st->body.items[i]);
    kc->loop_depth--;
    RegSet bregs; rset_clear(&bregs);
    for (size_t i = 0u; i < bank->len; ++i) op_add_val(&bregs, (Val *)skl2_map_get(bank, bank->order[i]));
    int placed = 0;
    for (size_t oi = start_idx; oi < kc->op_len; ++oi) {
        CodeOp *op = kc->ops[oi];
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar || rset_intersects(&op->reads, &bregs) || rset_intersects(&op->writes, &bregs)) {
            if (op->kind != OP_LABEL && op->pred == ISA_PT && !op->is_branch && !op->is_exit && !op->is_bar) op->forced_wait |= (uint8_t)(1u << (unsigned)bar);
            else {
                CodeOp *nop = make_nop_op(kc->a, (uint8_t)(1u << (unsigned)bar), 1u);
                emit_op(kc, OP_NOP);
                memmove(&kc->ops[oi + 1u], &kc->ops[oi], (kc->op_len - 1u - oi) * sizeof(CodeOp *));
                kc->ops[oi] = nop;
            }
            placed = 1; break;
        }
    }
    if (!placed) { emit_op(kc, OP_NOP); kc->ops[kc->op_len - 1u] = make_nop_op(kc->a, (uint8_t)(1u << (unsigned)bar), 1u); }
    pop_scope(kc); skl2_map_free(&kc->scopes[--kc->scope_depth]);
    restore_unset_masks(psnap, psnap_n); free(psnap);
}
static void compile_pipelined_for(KernelCompiler *kc, const Skl2Stmt *st) {
    size_t load_count = 0u;
    while (load_count < st->body.len) {
        const Skl2Stmt *ls = st->body.items[load_count];
        if (ls->kind == STMT_DECL && ls->e1 != NULL && ls->e1->kind == EXPR_CALL && find_load_spec(ls->e1->sval) != NULL) load_count++;
        else break;
    }
    push_scope(kc);
    Val *ivar = alloc_val(kc, st->vtype, 0, NULL), *inext = alloc_val(kc, st->vtype, 0, NULL);
    bind_var(kc, st->name, ivar);
    push_temps(kc); eval_into(kc, st->e1, ivar); pop_temps(kc, ivar);
    const Skl2Expr *limit_e = st->e2->b, *step_e = st->step->e2;
    Skl2Map bank0, bank1; skl2_map_init(&bank0); skl2_map_init(&bank1);
    for (size_t i = 0u; i < load_count; ++i) {
        const Skl2Stmt *ls = st->body.items[i];
        skl2_map_set(&bank0, ls->name, alloc_val(kc, ls->vtype, 0, NULL));
        skl2_map_set(&bank1, ls->name, alloc_val(kc, ls->vtype, 0, NULL));
    }
    const char *lbl_loop = new_label(kc, "PLOOP"), *lbl_epi0 = new_label(kc, "PEPI0"), *lbl_epi1 = new_label(kc, "PEPI1"), *lbl_end = new_label(kc, "PEND"), *lbl_reconv = NULL;
    uint32_t bar = 0u; begin_bssy(kc, &bar, &lbl_reconv);
    push_temps(kc);
    Skl2Expr var_id = { .kind = EXPR_IDENT, .sval = st->name };
    Skl2Expr init_cmp = { .kind = EXPR_BIN, .op = "<", .a = &var_id, .b = (Skl2Expr *)limit_e };
    emit_bra(kc, lbl_end, eval_cond(kc, &init_cmp, 0u), 1);
    pop_temps(kc, NULL);
    emit_pipe_loads(kc, st, load_count, &bank0, 4); emit_step_add(kc, inext, ivar, step_e); emit_label(kc, lbl_loop);
    Skl2Map *cur_banks[2] = { &bank0, &bank1 }, *nxt_banks[2] = { &bank1, &bank0 };
    int8_t cur_bars[2] = { 4, 5 }, nxt_bars[2] = { 5, 4 };
    const char *epi_lbls[2] = { lbl_epi0, lbl_epi1 };
    for (int phase = 0; phase < 2; ++phase) {
        push_temps(kc); emit_bra(kc, epi_lbls[phase], eval_cmp_val(kc, inext, limit_e, "<", 0u), 1); pop_temps(kc, NULL);
        Val *saved = (Val *)skl2_map_get(&kc->scopes[kc->scope_depth - 1u], st->name);
        skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, inext);
        emit_pipe_loads(kc, st, load_count, nxt_banks[phase], nxt_bars[phase]);
        skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, saved);
        compile_pipe_body(kc, st, load_count, cur_banks[phase], cur_bars[phase]);
        emit_mov_r(kc, ivar->regs[0], inext->regs[0]); emit_step_add(kc, inext, ivar, step_e);
    }
    emit_bra(kc, lbl_loop, ISA_PT, 0);
    for (int phase = 0; phase < 2; ++phase) {
        emit_label(kc, epi_lbls[phase]); compile_pipe_body(kc, st, load_count, cur_banks[phase], cur_bars[phase]);
        if (phase == 0) emit_bra(kc, lbl_end, ISA_PT, 0);
    }
    end_bssy(kc, lbl_end, bar, lbl_reconv);
    if (kc->op_len >= 2u && kc->ops[kc->op_len - 2u]->kind == OP_BSYNC) kc->ops[kc->op_len - 2u]->forced_wait |= 0x30u;
    for (int b = 0; b < 2; ++b) {
        for (size_t i = 0u; i < cur_banks[b]->len; ++i) { Val *v = (Val *)skl2_map_get(cur_banks[b], cur_banks[b]->order[i]); ra_free_regs(&kc->alloc, v->regs, v->nregs); }
        skl2_map_free(cur_banks[b]);
    }
    ra_free_regs(&kc->alloc, inext->regs, inext->nregs); pop_scope(kc);
}

typedef struct UseWalk { Skl2Map *idents, *srs; } UseWalk;
static void collect_use_expr_cb(const Skl2Expr *e, void *ctx) {
    UseWalk *uw = (UseWalk *)ctx;
    if (e->kind == EXPR_IDENT) skl2_map_set(uw->idents, e->sval, (void *)1);
    else if (e->kind == EXPR_CALL && is_sr_call(e->sval)) {
        skl2_map_set(uw->srs, e->sval, (void *)1);
        if (strcmp(e->sval, "warp_id") == 0) skl2_map_set(uw->srs, "tid_x", (void *)1);
    }
}
static int collect_use_stmt_cb(const Skl2Stmt *st, void *ctx) { skl2_walk_stmt_exprs(st, 0, collect_use_expr_cb, ctx); return 0; }
static void collect_stmt_uses(const Skl2Stmt *st, Skl2Map *used_idents, Skl2Map *used_srs) {
    if (st == NULL) return;
    Skl2Stmt *one = (Skl2Stmt *)st;
    Skl2StmtList sl = { &one, 1u, 1u };
    UseWalk uw = { used_idents, used_srs };
    (void)skl2_walk_stmts(&sl, collect_use_stmt_cb, &uw);
}

static void prune_dead_map(KernelCompiler *kc, Skl2Map *m, const Skl2Map *last_use, size_t cur, int le) {
    Skl2Vec del;
    skl2_vec_init(&del);
    for (size_t i = 0u; i < m->len; ++i) {
        uintptr_t lu = (uintptr_t)skl2_map_get(last_use, m->order[i]);
        if (le ? (lu <= cur) : (lu == cur)) skl2_vec_push(&del, (void *)m->order[i]);
    }
    for (size_t i = 0u; i < del.len; ++i) {
        const char *vn = (const char *)del.items[i];
        Val *v = (Val *)skl2_map_get(m, vn);
        skl2_map_del(m, vn);
        if (v != NULL) free_if_unreferenced(kc, v);
    }
    skl2_vec_free(&del);
}

static void compile_scoped_stmts(KernelCompiler *kc, const Skl2StmtList *stmts) {
    Skl2Map last_local;
    skl2_map_init(&last_local);
    for (size_t idx = 0u; idx < stmts->len; ++idx) {
        Skl2Map ui, us;
        skl2_map_init(&ui); skl2_map_init(&us);
        collect_stmt_uses(stmts->items[idx], &ui, &us);
        for (size_t i = 0u; i < ui.len; ++i) skl2_map_set(&last_local, ui.order[i], (void *)(uintptr_t)(idx + 1u));
        skl2_map_free(&ui); skl2_map_free(&us);
    }
    for (size_t idx = 0u; idx < stmts->len; ++idx) {
        compile_stmt(kc, stmts->items[idx]);
        prune_dead_map(kc, &kc->scopes[kc->scope_depth - 1u], &last_local, idx + 1u, 1);
    }
    skl2_map_free(&last_local);
}

static void compile_loop_body(KernelCompiler *kc, const Skl2StmtList *body, const char *lbl_end) {
    if (kc->loop_depth >= 64u) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "loop nesting exceeds 64");
    UnsetSnap *snap = NULL;
    size_t snap_n = snap_unset_masks(kc, &snap);
    kc->loop_end_stack[kc->loop_depth++] = lbl_end;
    push_scope(kc); compile_scoped_stmts(kc, body); pop_scope(kc);
    kc->loop_depth--;
    restore_unset_masks(snap, snap_n); free(snap);
}

static void compile_stmt(KernelCompiler *kc, const Skl2Stmt *st) {
    if (st->line > 0) kc->cur_line = st->line;
    switch (st->kind) {
    case STMT_SHARED: {
        int64_t cnt = const_int(kc, st->e1, "shared array size");
        if (cnt <= 0)
            skl2_fail(kc->err, "E_SHARED", kc->file, kc->cur_line, "shared array '%s' size must be positive (got %" PRId64 ")", st->name, cnt);
        uint32_t eb = 4u * (uint32_t)type_regs(st->vtype), align = eb > 4u ? eb : 4u;
        uint32_t off = (kc->smem_bytes + align - 1u) / align * align;
        if (off > 131072u || (uint64_t)cnt > (131072ull - (uint64_t)off) / (uint64_t)eb)
            skl2_fail(kc->err, "E_SHARED", kc->file, kc->cur_line, "static shared memory exceeds 131072 bytes at '%s'", st->name);
        SmemEntry *se = (SmemEntry *)skl2_arena_alloc(kc->a, sizeof(SmemEntry));
        se->offset = off; se->vtype = st->vtype; se->elem_bytes = eb; se->count = (uint32_t)cnt;
        skl2_map_set(&kc->smem, st->name, se);
        kc->smem_bytes = off + (uint32_t)cnt * eb;
        break;
    }
    case STMT_RETURN:
        if (kc->has_preexit) emit_bra(kc, kc->epilogue_label, ISA_PT, 0);
        else emit_op(kc, OP_EXIT)->is_exit = 1u;
        break;
    case STMT_UNROLL: {
        int64_t sv = const_int(kc, st->e1, "unroll start"), ev = const_int(kc, st->e2, "unroll end");
        int had = skl2_map_has(&kc->consts, st->name);
        void *old = skl2_map_get(&kc->consts, st->name);
        for (int64_t iv = sv; iv < ev; ++iv) {
            Skl2MetaVal *mv = (Skl2MetaVal *)skl2_arena_alloc(kc->a, sizeof(Skl2MetaVal));
            mv->kind = META_INT; mv->ival = iv;
            skl2_map_set(&kc->consts, st->name, mv);
            push_scope(kc);
            for (size_t i = 0u; i < st->body.len; ++i) compile_stmt(kc, st->body.items[i]);
            pop_scope(kc);
        }
        if (had) skl2_map_set(&kc->consts, st->name, old); else skl2_map_del(&kc->consts, st->name);
        break;
    }
    case STMT_DECL: {
        if (st->e1 != NULL && !skl2_map_has(&kc->assigned_vars, st->name) &&
            st->e1->kind == EXPR_CALL && is_sr_call(st->e1->sval) && strcmp(st->vtype, "u32") == 0) {
            check_arity(kc, st->e1->sval, st->e1->arg_count);
            bind_var(kc, st->name, get_sr(kc, st->e1->sval));
            return;
        }
        Val *v = alloc_val(kc, st->vtype, 0, NULL);
        if (st->e1 != NULL) { push_temps(kc); eval_into(kc, st->e1, v); pop_temps(kc, v); }
        else v->unset_mask = (uint8_t)((1u << v->nregs) - 1u);
        bind_var(kc, st->name, v);
        break;
    }
    case STMT_ASSIGN: push_temps(kc); compile_assign(kc, st->op, st->e1, st->e2); pop_temps(kc, NULL); break;
    case STMT_EXPR: push_temps(kc); (void)eval_expr(kc, st->e1, NULL); pop_temps(kc, NULL); break;
    case STMT_IF: {
        Skl2MetaVal cv;
        if (skl2_try_eval_meta(kc->a, st->e1, &kc->consts, &cv)) {
            push_scope(kc); compile_scoped_stmts(kc, meta_truthy(&cv) ? &st->body : &st->else_body); pop_scope(kc);
        } else compile_runtime_if(kc, st->e1, &st->body, &st->else_body);
        break;
    }
    case STMT_PIPELINE_FOR:
        if (!can_pipeline_loop(st->vtype, st->name, st->e2, st->step, &st->body))
            skl2_fail(kc->err, "E_PIPELINE_SHAPE", kc->file, kc->cur_line, "pipeline for (%s) requires cond '%s < N', step '%s += S', and >=1 leading load decl followed by compute", st->name, st->name, st->name);
        compile_pipelined_for(kc, st);
        break;
    case STMT_FOR: {
        push_scope(kc);
        Val *ivar = alloc_val(kc, st->vtype, 0, NULL);
        bind_var(kc, st->name, ivar);
        push_temps(kc); eval_into(kc, st->e1, ivar); pop_temps(kc, ivar);
        const char *lbl_head = new_label(kc, "LOOP"), *lbl_end = new_label(kc, "ENDLOOP"), *lbl_reconv = NULL;
        uint32_t bar = 0u;
        begin_bssy(kc, &bar, &lbl_reconv);
        emit_branch_cond(kc, st->e2, lbl_end, 0);
        emit_label(kc, lbl_head);
        compile_loop_body(kc, &st->body, lbl_end);
        push_temps(kc); compile_stmt(kc, st->step); pop_temps(kc, NULL);
        emit_branch_cond(kc, st->e2, lbl_head, 1);
        end_bssy(kc, lbl_end, bar, lbl_reconv);
        pop_scope(kc);
        break;
    }
    case STMT_WHILE: {
        const char *lbl_head = new_label(kc, "WLOOP"), *lbl_end = new_label(kc, "WEND"), *lbl_reconv = NULL;
        uint32_t bar = 0u;
        begin_bssy(kc, &bar, &lbl_reconv);
        Skl2MetaVal cv;
        int has_cv = skl2_try_eval_meta(kc->a, st->e1, &kc->consts, &cv);
        if (!has_cv) emit_branch_cond(kc, st->e1, lbl_end, 0);
        else if (!meta_truthy(&cv)) { end_bssy(kc, lbl_end, bar, lbl_reconv); return; }
        emit_label(kc, lbl_head);
        compile_loop_body(kc, &st->body, lbl_end);
        if (has_cv) emit_bra(kc, lbl_head, ISA_PT, 0); else emit_branch_cond(kc, st->e1, lbl_head, 1);
        end_bssy(kc, lbl_end, bar, lbl_reconv);
        break;
    }
    case STMT_BREAK: check_break_valid(kc); emit_bra(kc, kc->loop_end_stack[kc->loop_depth - 1u], ISA_PT, 0); break;
    default: skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported statement kind");
    }
}

typedef struct CallFind { const char *n1, *n2; int found; } CallFind;
static void find_call_expr_cb(const Skl2Expr *e, void *ctx) {
    CallFind *cf = (CallFind *)ctx;
    if (e->kind == EXPR_CALL && (strcmp(e->sval, cf->n1) == 0 || strcmp(e->sval, cf->n2) == 0)) cf->found = 1;
}
static int find_call_stmt_cb(const Skl2Stmt *st, void *ctx) { skl2_walk_stmt_exprs(st, 0, find_call_expr_cb, ctx); return ((CallFind *)ctx)->found; }
static int body_has_call(const Skl2StmtList *stmts, const char *n1, const char *n2) {
    CallFind cf = { n1, n2, 0 };
    return skl2_walk_stmts(stmts, find_call_stmt_cb, &cf);
}

static void list_schedule_block(CodeOp **block, size_t n, CodeOp **out) {
    if (n <= 2u) { for (size_t i = 0u; i < n; ++i) out[i] = block[i]; return; }
    typedef struct Edge { size_t to; int lat; struct Edge *next; } Edge;
    Edge **adj = (Edge **)skl2_xcalloc(n, sizeof(Edge *));
    size_t max_edges = n * (n - 1u) / 2u, eused = 0u, rlen = 0u, out_n = 0u;
    Edge *epool = (Edge *)skl2_xmalloc((max_edges > 0u ? max_edges : 1u) * sizeof(Edge));
    int *indeg = (int *)skl2_xcalloc(n, sizeof(int)), *earliest = (int *)skl2_xcalloc(n, sizeof(int)), *height = (int *)skl2_xmalloc(n * sizeof(int));
    size_t *ready = (size_t *)skl2_xmalloc(n * sizeof(size_t));
    for (size_t i = 0u; i < n; ++i) {
        const CodeOp *oi = block[i];
        for (size_t j = i + 1u; j < n; ++j) {
            const CodeOp *oj = block[j];
            int lat = 0;
            if (rset_intersects(&oi->writes, &oj->reads) || (oi->uwrites & oj->ureads) != 0u) {
                if (oi->var_lat) lat = !rset_empty(&oi->mem_addr_reads) ? 20 : 14;
                else if (oi->pipe == PIPE_FP32 && oj->pipe == PIPE_FP32) lat = 4;
                else if (rset_intersects(&oj->mem_addr_reads, &oi->writes)) lat = (int)oi->fixed_lat + 1;
                else if (oj->pipe == PIPE_MMA && oi->pipe != PIPE_MMA) lat = (int)oi->fixed_lat + 3;
                else lat = (int)oi->fixed_lat;
            }
            if ((oi->pwrites & oj->preads) != 0u) lat = imax(lat, 13);
            if (rset_intersects(&oi->reads, &oj->writes) || (oi->ureads & oj->uwrites) != 0u || (oi->preads & oj->pwrites) != 0u) {
                int war = (rset_intersects(&oi->mem_addr_reads, &oj->writes) ||
                           (oi->var_lat && (rset_intersects(&oi->reads, &oj->writes) || (oi->ureads & oj->uwrites) != 0u)) ||
                           ((oi->var_lat || !rset_empty(&oi->mem_addr_reads)) && (oi->preads & oj->pwrites) != 0u)) ? 6 : 1;
                if (oi->pipe == PIPE_MMA && (rset_intersects(&oi->reads, &oj->writes) || (oi->ureads & oj->uwrites) != 0u)) war = 18;
                lat = imax(lat, war);
            }
            if (rset_intersects(&oi->writes, &oj->writes) || (oi->uwrites & oj->uwrites) != 0u || (oi->pwrites & oj->pwrites) != 0u ||
                (oi->is_store && (oj->is_store || oj->var_lat)) || (oi->var_lat && oj->is_store) ||
                (oi->forced_wr >= 0 && oj->forced_wr >= 0 && oi->forced_wr != oj->forced_wr))
                lat = imax(lat, 1);
            if (lat > 0) { Edge *e = &epool[eused++]; e->to = j; e->lat = lat; e->next = adj[i]; adj[i] = e; indeg[j]++; }
        }
    }
    for (size_t i = n; i > 0u; --i) {
        int h = 1;
        for (Edge *e = adj[i - 1u]; e != NULL; e = e->next) h = imax(h, e->lat + height[e->to]);
        height[i - 1u] = h;
    }
    for (size_t i = 0u; i < n; ++i) if (indeg[i] == 0) ready[rlen++] = i;
    int cur_cycle = 0;
    while (rlen > 0u) {
        size_t best_pos = 0u;
        for (size_t pos = 1u; pos < rlen; ++pos) {
            size_t ci = ready[pos], bi = ready[best_pos];
            int cw = imax(0, earliest[ci] - cur_cycle), bw = imax(0, earliest[bi] - cur_cycle);
            int cl = !(block[ci]->var_lat && !block[ci]->is_store), bl = !(block[bi]->var_lat && !block[bi]->is_store);
            if (cw != bw ? cw < bw : (cl != bl ? cl < bl : (height[ci] != height[bi] ? height[ci] > height[bi] : ci < bi))) best_pos = pos;
        }
        size_t chosen = ready[best_pos];
        if (best_pos + 1u < rlen) memmove(&ready[best_pos], &ready[best_pos + 1u], (rlen - best_pos - 1u) * sizeof(size_t));
        rlen--;
        out[out_n++] = block[chosen];
        int issue_cyc = imax(cur_cycle, earliest[chosen]);
        for (Edge *e = adj[chosen]; e != NULL; e = e->next) {
            earliest[e->to] = imax(earliest[e->to], issue_cyc + e->lat);
            if (--indeg[e->to] == 0) ready[rlen++] = e->to;
        }
        cur_cycle = issue_cyc + 1;
    }
    free(adj); free(epool); free(indeg); free(height); free(ready); free(earliest);
}

static void reorder_ops(KernelCompiler *kc) {
    if (kc->op_len == 0u) return;
    CodeOp **out = (CodeOp **)skl2_xmalloc(kc->op_len * sizeof(CodeOp *));
    size_t olen = 0u, bstart = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        CodeOp *op = kc->ops[i];
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar || op->forced_wait != 0u) {
            if (i > bstart) { list_schedule_block(kc->ops + bstart, i - bstart, out + olen); olen += i - bstart; }
            out[olen++] = op; bstart = i + 1u;
        }
    }
    if (kc->op_len > bstart) { list_schedule_block(kc->ops + bstart, kc->op_len - bstart, out + olen); olen += kc->op_len - bstart; }
    memcpy(kc->ops, out, olen * sizeof(CodeOp *));
    free(out);
}

static Skl2Insn encode_one_op(const CodeOp *op, int64_t delta) {
    uint32_t st = op->stall < op->min_stall ? op->min_stall : op->stall;
    switch (op->kind) {
    case OP_NOP: return isa_encode_nop(st, op->yield_flag, op->wait);
    case OP_EXIT: return isa_encode_exit(op->pred, op->pred_neg, st, 0, op->wait);
    case OP_BRA: return isa_encode_bra(delta, op->pred, op->pred_neg, st, 0, op->wait);
    case OP_BAR_SYNC: return isa_encode_bar_sync(op->a, st, op->wait);
    case OP_WARPSYNC_ALL: return isa_encode_warpsync_all(st, op->wait);
    case OP_BSSY: return isa_encode_bssy(delta, op->a, st, op->wait);
    case OP_BSYNC: return isa_encode_bsync(op->a, st, op->wait);
    case OP_ACQBULK: return isa_encode_acqbulk(st, op->wait);
    case OP_PREEXIT: return isa_encode_preexit(st, op->wait);
    case OP_S2R: return isa_encode_s2r(op->a, op->b, op->wr, st, op->wait);
    case OP_S2UR: return isa_encode_s2ur(op->a, op->b, op->wr, st, op->wait);
    case OP_LDC: return isa_encode_ldc(op->a, op->b, op->c, op->wr, st, op->wait);
    case OP_LDCU: return isa_encode_ldcu(op->a, op->b, op->c, op->wr, st, op->wait);
    case OP_MOV_R: return isa_encode_mov_r(op->a, op->b, op->pred, op->pred_neg, st, op->wait);
    case OP_MOV_I: return isa_encode_mov_i(op->a, op->imm, op->pred, op->pred_neg, st, op->wait);
    case OP_MOV_U: return isa_encode_mov_u(op->a, op->b, op->pred, op->pred_neg, st, op->wait);
    case OP_CS2R_GT: return isa_encode_cs2r(op->a, op->b, st, op->wait);
    case OP_VOTE_ANY: return isa_encode_vote_any(op->a, op->b, 0, st, op->wait);
    case OP_POPC: return isa_encode_popc(op->a, op->b, op->wr, st, op->wait);
    case OP_BREV: return isa_encode_brev(op->a, op->b, op->wr, st, op->wait);
    case OP_FLO_U32_SH: return isa_encode_flo_u32_sh(op->a, op->b, op->wr, st, op->wait);
    case OP_NANOSLEEP: return isa_encode_nanosleep(op->imm, st, op->wait);
    case OP_UMOV_I: return isa_encode_umov_i(op->a, op->imm, st, op->wait);
    case OP_ULEA_SHL: return isa_encode_ulea_shl(op->a, op->b, op->c, op->d, st, op->wait);
    case OP_IADD3_R: return isa_encode_iadd3_r(op->a, op->b, op->c, op->d, (op->flags & 1) != 0, (op->flags & 2) != 0, op->pred, op->pred_neg, st, op->wait);
    case OP_IADD3_I: return isa_encode_iadd3_i(op->a, op->b, op->imm, op->c, (op->flags & 1) != 0, op->pred, op->pred_neg, st, op->wait);
    case OP_IADD64: return isa_encode_iadd64(op->a, op->b, op->c, (op->flags & 1) != 0, (op->flags & 2) != 0, st, op->wait);
    case OP_IMAD_I: return isa_encode_imad_i(op->a, op->b, op->imm, op->c, st, op->wait);
    case OP_IMAD_R: return isa_encode_imad_r(op->a, op->b, op->c, op->d, st, op->wait);
    case OP_IMAD_WIDE_I: return isa_encode_imad_wide_i(op->a, op->b, op->imm, op->c, st, op->wait);
    case OP_IMAD_WIDE_R: return isa_encode_imad_wide_r(op->a, op->b, op->c, op->d, st, op->wait);
    case OP_SHF_R_I: return isa_encode_shf_r_u32_hi_i(op->a, op->b, op->c, st, op->wait, op->flags);
    case OP_SHF_R_R: return isa_encode_shf_r_u32_hi_r(op->a, op->b, op->c, st, op->wait, op->flags);
    case OP_SHF_L_I: return isa_encode_shf_l_i(op->a, op->b, op->imm, op->c, st, op->wait);
    case OP_SHF_L_R: return isa_encode_shf_l_r(op->a, op->b, op->c, op->d, st, op->wait);
    case OP_LOP3_I: return isa_encode_lop3_i(op->a, op->b, op->imm, op->c, op->d, ISA_PT, st, op->wait);
    case OP_LOP3_R: return isa_encode_lop3_r(op->a, op->b, op->c, op->d, op->e, ISA_PT, st, op->wait);
    case OP_PRMT_I: return isa_encode_prmt_i(op->a, op->b, op->imm, op->c, st, op->wait);
    case OP_ISETP_R: return isa_encode_isetp_r(op->a, op->b, op->c, op->d, op->flags, 0, st, op->wait);
    case OP_ISETP_I: return isa_encode_isetp_i(op->a, op->b, op->imm, op->c, op->flags, st, op->wait);
    case OP_FSETP_R: return isa_encode_fsetp_r(op->a, op->b, op->c, op->d, st, op->wait);
    case OP_FSETP_I: return isa_encode_fsetp_i(op->a, op->b, op->fval, op->c, st, op->wait);
    case OP_SEL_I: return isa_encode_sel_i(op->a, op->b, op->imm, op->c, op->flags, st, op->wait);
    case OP_SEL_R: return isa_encode_sel_r(op->a, op->b, op->c, op->d, op->flags, st, op->wait);
    case OP_I2FP_U32: return isa_encode_i2fp_u32(op->a, op->b, st, op->wait);
    case OP_FFMA_R: return isa_encode_ffma_r(op->a, op->b, op->c, op->d, op->pred, op->pred_neg, st, op->wait, 0u);
    case OP_FFMA_I: return isa_encode_ffma_i(op->a, op->b, op->fval, op->c, op->pred, op->pred_neg, st, op->wait);
    case OP_FADD_R: return isa_encode_fadd_r(op->a, op->b, op->c, (op->flags & 1) != 0, (op->flags & 2) != 0, 0, op->pred, op->pred_neg, st, op->wait);
    case OP_FADD_I: return isa_encode_fadd_i(op->a, op->b, op->fval, 0, op->pred, op->pred_neg, st, op->wait);
    case OP_FMUL_R: return isa_encode_fmul_r(op->a, op->b, op->c, op->pred, op->pred_neg, st, op->wait);
    case OP_FMUL_I: return isa_encode_fmul_i(op->a, op->b, op->fval, op->pred, op->pred_neg, op->flags, st, op->wait);
    case OP_FMNMX_R: return isa_encode_fmnmx_r(op->a, op->b, op->c, op->flags, 0, 0, st, op->wait);
    case OP_MUFU: return isa_encode_mufu(op->a, op->b, op->c, op->wr, st, op->wait);
    case OP_F2FP_BF16_PACK: return isa_encode_f2fp_bf16_pack(op->a, op->b, op->c, st, op->wait);
    case OP_F2FP_E4M3_PACK: return isa_encode_f2fp_e4m3_pack(op->a, op->b, op->c, st, op->wait);
    case OP_F2FP_E2M1_UNPACK: return isa_encode_f2fp_e2m1_unpack(op->a, op->b, st, op->wait);
    case OP_F2FP_E4M3_UNPACK: return isa_encode_f2fp_e4m3_unpack(op->a, op->b, op->flags, st, op->wait);
    case OP_HADD2_F32_HALF: return isa_encode_hadd2_f32_half(op->a, op->b, op->flags, st, op->wait);
    case OP_SHFL_BFLY: return isa_encode_shfl_bfly(op->a, op->b, op->c, 0x1Fu, op->wr, st, op->wait);
    case OP_SHFL_DOWN: return isa_encode_shfl_down(op->a, op->b, op->c, 0x1Fu, op->wr, st, op->wait);
    case OP_SHFL_UP: return isa_encode_shfl_up(op->a, op->b, op->c, 0x00u, op->wr, st, op->wait);
    case OP_SHFL_IDX: return isa_encode_shfl_idx(op->a, op->b, op->c, 0x1Fu, op->wr, st, op->wait);
    case OP_LDG: return isa_encode_ldg(op->a, op->b, op->c, op->d, op->e, op->offset, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait);
    case OP_LDG256: return isa_encode_ldg256(op->a, op->b, op->c, op->d, op->e, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait);
    case OP_STG: return isa_encode_stg(op->a, op->b, op->c, op->d, op->e, op->offset, op->pred, op->pred_neg, op->rd, st, op->wait);
    case OP_STG256: return isa_encode_stg256(op->a, op->b, op->c, op->d, op->flags, op->pred, op->pred_neg, op->rd, st, op->wait);
    case OP_LDS_W: return isa_encode_lds_w(op->a, op->b, op->c, op->offset, op->d, op->wr, op->rd, st, op->wait);
    case OP_STS: return isa_encode_sts(op->a, op->b, op->offset, op->pred, op->pred_neg, op->flags == 2, op->flags == 1, op->c, op->rd, st, op->wait);
    case OP_LDSM_X4: return isa_encode_ldsm_x4(op->a, op->b, op->flags, 0, op->wr, op->rd, st, op->wait);
    case OP_LDSM_X2: return isa_encode_ldsm_x2(op->a, op->b, 0, op->wr, op->rd, st, op->wait);
    case OP_HMMA: return isa_encode_hmma_16816_f32_bf16(op->a, op->b, op->c, op->d, op->flags, st, op->wait);
    case OP_QMMA_SF: return isa_encode_qmma_sf(op->a, op->b, op->c, op->d, op->e, op->f, op->imm, op->flags, st, op->wait);
    case OP_OMMA_SF: return isa_encode_omma_sf_mxf4(op->a, op->b, op->c, op->d, op->e, op->f, op->imm, st, op->wait);
    case OP_LDGSTS128: return isa_encode_ldgsts128(op->a, op->b, op->c, op->offset, op->pred, op->pred_neg, op->d, op->rd, st, op->wait);
    case OP_LDGSTS32: return isa_encode_ldgsts32(op->a, op->b, op->c, op->offset, op->pred, op->pred_neg, op->d, op->rd, st, op->wait);
    case OP_LDGDEPBAR: return isa_encode_ldgdepbar(0u, st, op->wait);
    case OP_DEPBAR_LE: return isa_encode_depbar_le(op->a, st, op->wait);
    case OP_MEMBAR: return isa_encode_membar(op->a, st, op->wait);
    case OP_ERRBAR: return isa_encode_errbar(st, op->wait);
    case OP_CGAERRBAR: return isa_encode_cgaerrbar(st, op->wait);
    case OP_UCGABAR_ARV: return isa_encode_ucgabar_arv(st, op->wait);
    case OP_UCGABAR_WAIT: return isa_encode_ucgabar_wait(st, op->wait);
    case OP_LD_GEN32: return isa_encode_ld_generic_32(op->a, op->b, op->c, op->wr, op->rd, st, op->wait);
    case OP_CCTL_IVALL: return isa_encode_cctl_ivall(st, op->wait);
    case OP_ATOMG_U32: return isa_encode_atomg_u32(op->a, op->b, op->c, op->d, op->e, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait);
    case OP_ATOMG_CAS_U64: return isa_encode_atomg_cas_u64(op->a, op->b, op->c, op->d, op->offset, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait);
    default: return isa_encode_nop(st, 1, op->wait);
    }
}

typedef struct BarState {
    int8_t reg_bar[256], ureg_bar[SKL2_UREG_LIMIT];
    uint8_t rd_bar[256];
    uint32_t bar_batch[SKL2_BAR_COUNT], bar_count[SKL2_BAR_COUNT];
    int has_bar_batch[SKL2_BAR_COUNT];
} BarState;

static void bar_clear_mask(BarState *bs, uint8_t mask) {
    for (int r = 0; r < 255; ++r) {
        if (bs->reg_bar[r] >= 0 && (mask & (1u << (unsigned)bs->reg_bar[r])) != 0u) bs->reg_bar[r] = -1;
        bs->rd_bar[r] &= (uint8_t)~mask;
    }
    for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
        if (bs->ureg_bar[u] >= 0 && (mask & (1u << (unsigned)bs->ureg_bar[u])) != 0u) bs->ureg_bar[u] = -1;
    for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b)
        if ((mask & (1u << b)) != 0u) { bs->has_bar_batch[b] = 0; bs->bar_count[b] = 0u; }
}

static uint8_t bar_all_mask(const BarState *bs) {
    uint8_t m = 0u;
    for (int r = 0; r < 255; ++r) { if (bs->reg_bar[r] >= 0) m |= (uint8_t)(1u << (unsigned)bs->reg_bar[r]); m |= bs->rd_bar[r]; }
    for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u) if (bs->ureg_bar[u] >= 0) m |= (uint8_t)(1u << (unsigned)bs->ureg_bar[u]);
    return m;
}

typedef struct SchedState {
    int ready_r_has[256], ready_r_cyc[256], ready_r_lat[256], war_ready_r[256];
    PipeKind ready_r_pipe[256];
    int ready_ur_has[SKL2_UREG_LIMIT], ready_ur_cyc[SKL2_UREG_LIMIT], ready_ur_lat[SKL2_UREG_LIMIT], war_ready_ur[SKL2_UREG_LIMIT];
    int ready_p[SKL2_PRED_LIMIT], war_ready_p[SKL2_PRED_LIMIT];
} SchedState;

static int sched_max_ready(const SchedState *ss, const int bar_has[SKL2_BAR_COUNT], const int bar_cyc[SKL2_BAR_COUNT], int cur_cycle) {
    int mr = cur_cycle;
    for (int r = 0; r < 255; ++r) {
        if (ss->ready_r_has[r]) mr = imax(mr, ss->ready_r_cyc[r] + ss->ready_r_lat[r] + 3);
        mr = imax(mr, ss->war_ready_r[r]);
    }
    for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u) {
        if (ss->ready_ur_has[u]) mr = imax(mr, ss->ready_ur_cyc[u] + ss->ready_ur_lat[u] + 3);
        mr = imax(mr, ss->war_ready_ur[u]);
    }
    for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) { mr = imax(mr, ss->ready_p[p]); mr = imax(mr, ss->war_ready_p[p]); }
    for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b) if (bar_has[b]) mr = imax(mr, bar_cyc[b] + 5);
    return mr;
}

static void drain_stall_gap(Skl2Arena *a, Skl2Vec *sched_ops, CodeOp **last_real, int *cur_cycle, int gap) {
    if (gap > 0 && *last_real != NULL) {
        int add = gap < (15 - (int)(*last_real)->stall) ? gap : (15 - (int)(*last_real)->stall);
        (*last_real)->stall = (uint8_t)((int)(*last_real)->stall + add); *cur_cycle += add; gap -= add;
    }
    while (gap > 0) {
        int ns = gap < 15 ? gap : 15;
        CodeOp *nop = make_nop_op(a, 0u, (uint8_t)ns);
        skl2_vec_push(sched_ops, nop); *cur_cycle += ns; gap -= ns; *last_real = nop;
    }
}

static Skl2Insn *schedule_and_encode(KernelCompiler *kc, size_t *out_count) {
    reorder_ops(kc);
    BarState bs;
    memset(&bs, 0, sizeof(bs)); memset(bs.reg_bar, -1, sizeof(bs.reg_bar)); memset(bs.ureg_bar, -1, sizeof(bs.ureg_bar));
    int has_forced = 0, reserve_sb0 = 0;
    for (size_t i = 0u; i < kc->op_len; ++i) { if (kc->ops[i]->forced_wr >= 4) has_forced = 1; if (kc->ops[i]->forced_wr == 0) reserve_sb0 = 1; }
    uint32_t dyn_bars = has_forced ? 4u : 6u, rd_slot = dyn_bars - 1u, wr_bars = dyn_bars - 1u;
    uint32_t min_wr = reserve_sb0 ? 1u : 0u, bar_cap = 28u, next_bar = min_wr;
    uint8_t dyn_mask = has_forced ? 0x0Fu : 0x3Fu;
    Skl2Vec real_ops; skl2_vec_init(&real_ops);

    for (size_t i = 0u; i < kc->op_len; ++i) {
        CodeOp *op = kc->ops[i];
        uint8_t all_b = bar_all_mask(&bs);
        if (op->kind == OP_LABEL) {
            uint8_t pending_dyn = (uint8_t)(all_b & dyn_mask);
            if (pending_dyn != 0u) {
                CodeOp *prev = real_ops.len > 0u ? (CodeOp *)real_ops.items[real_ops.len - 1u] : NULL;
                if (prev != NULL && prev->kind != OP_LABEL && prev->pred == ISA_PT && !prev->var_lat && rset_empty(&prev->mem_addr_reads) && !prev->is_branch)
                    prev->wait |= pending_dyn;
                else skl2_vec_push(&real_ops, make_nop_op(kc->a, pending_dyn, 1u));
            }
            bar_clear_mask(&bs, dyn_mask); skl2_vec_push(&real_ops, op); continue;
        }
        uint8_t wait_mask = op->forced_wait;
        RegSet rw = op->reads; rset_or(&rw, &op->writes);
        for (int r = 0; r < 255; ++r) {
            if (bs.reg_bar[r] >= 0 && rset_has(&rw, (uint32_t)r)) wait_mask |= (uint8_t)(1u << (unsigned)bs.reg_bar[r]);
            if (bs.rd_bar[r] != 0u && rset_has(&op->writes, (uint32_t)r)) wait_mask |= bs.rd_bar[r];
        }
        uint64_t urw = op->ureads | op->uwrites;
        for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
            if (bs.ureg_bar[u] >= 0 && (urw & (1ull << u)) != 0u) wait_mask |= (uint8_t)(1u << (unsigned)bs.ureg_bar[u]);
        if (op->is_bar && op->forced_wr != 0)
            wait_mask |= (op->kind == OP_WARPSYNC_ALL || op->kind == OP_BSYNC) ? (uint8_t)(all_b & dyn_mask) : all_b;
        else if (op->is_exit) wait_mask |= all_b;
        else if (op->is_branch) {
            uint8_t pending_b = (uint8_t)(all_b & dyn_mask);
            if (op->pred == ISA_PT) wait_mask |= pending_b;
            else if (pending_b != 0u) { skl2_vec_push(&real_ops, make_nop_op(kc->a, pending_b, 1u)); bar_clear_mask(&bs, pending_b); }
        }
        if (op->var_lat) {
            uint32_t b = 0u;
            if (op->forced_wr >= 0) {
                b = (uint32_t)op->forced_wr;
                if (!(op->batch_id != 0u && bs.has_bar_batch[b] && bs.bar_batch[b] == op->batch_id) && (all_b & (1u << b)) != 0u) wait_mask |= (uint8_t)(1u << b);
            } else {
                int found = 0; uint32_t span = wr_bars - min_wr;
                for (uint32_t step = 0u; step < span; ++step) {
                    uint32_t cand = min_wr + ((next_bar - min_wr + step) % span);
                    if (bs.bar_count[cand] == 0u && (wait_mask & (1u << cand)) == 0u) { b = cand; next_bar = min_wr + ((cand - min_wr + 1u) % span); found = 1; break; }
                }
                for (uint32_t cand = wr_bars; !found && cand > min_wr; --cand)
                    if (bs.bar_count[cand - 1u] < bar_cap && (wait_mask & (1u << (cand - 1u))) == 0u) { b = cand - 1u; found = 1; break; }
                if (!found) { b = next_bar; next_bar = min_wr + ((next_bar - min_wr + 1u) % span); wait_mask |= (uint8_t)(1u << b); }
            }
            op->wr = (uint8_t)b;
        }
        if (!rset_empty(&op->mem_addr_reads)) {
            if (bs.bar_count[rd_slot] >= bar_cap && (wait_mask & (1u << rd_slot)) == 0u) wait_mask |= (uint8_t)(1u << rd_slot);
            op->rd = (uint8_t)rd_slot;
        }
        uint8_t self_conflict = (uint8_t)((op->var_lat && (wait_mask & (1u << op->wr)) ? (1u << op->wr) : 0u) |
            (!rset_empty(&op->mem_addr_reads) && (wait_mask & (1u << op->rd)) ? (1u << op->rd) : 0u));
        if (self_conflict != 0u) {
            skl2_vec_push(&real_ops, make_nop_op(kc->a, self_conflict, 1u));
            wait_mask &= (uint8_t)~self_conflict; bar_clear_mask(&bs, self_conflict);
        }
        op->wait = wait_mask;
        if (wait_mask != 0u && op->pred == ISA_PT) bar_clear_mask(&bs, wait_mask);
        if (op->var_lat) {
            for (int r = 0; r < 255; ++r) {
                if (rset_has(&op->writes, (uint32_t)r)) bs.reg_bar[r] = (int8_t)op->wr;
                if (rset_empty(&op->mem_addr_reads) && rset_has(&op->reads, (uint32_t)r)) bs.rd_bar[r] |= (uint8_t)(1u << op->wr);
            }
            for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u) if ((op->uwrites & (1ull << u)) != 0u) bs.ureg_bar[u] = (int8_t)op->wr;
            bs.bar_batch[op->wr] = op->batch_id; bs.has_bar_batch[op->wr] = op->batch_id != 0u; bs.bar_count[op->wr]++;
        }
        if (!rset_empty(&op->mem_addr_reads)) {
            for (int r = 0; r < 255; ++r) if (rset_has(&op->mem_addr_reads, (uint32_t)r)) bs.rd_bar[r] |= (uint8_t)(1u << op->rd);
            bs.bar_count[op->rd]++;
        }
        skl2_vec_push(&real_ops, op);
    }

    SchedState ss; memset(&ss, 0, sizeof(ss));
    int bar_issue_has[SKL2_BAR_COUNT], bar_issue_cyc[SKL2_BAR_COUNT], cur_cycle = 0;
    memset(bar_issue_has, 0, sizeof(bar_issue_has));
    CodeOp *last_real = NULL;
    Skl2Vec sched_ops; skl2_vec_init(&sched_ops);
    for (size_t i = 0u; i < real_ops.len; ++i) {
        CodeOp *op = (CodeOp *)real_ops.items[i];
        if (op->kind == OP_LABEL) {
            int mr = sched_max_ready(&ss, bar_issue_has, bar_issue_cyc, cur_cycle);
            if (last_real != NULL && last_real->stall < 6u) { cur_cycle += 6 - (int)last_real->stall; last_real->stall = 6u; }
            drain_stall_gap(kc->a, &sched_ops, &last_real, &cur_cycle, mr - cur_cycle);
            memset(&ss, 0, sizeof(ss)); last_real = NULL;
            skl2_vec_push(&sched_ops, op); continue;
        }
        int need = cur_cycle;
        for (int r = 0; r < 255; ++r) {
            if (ss.ready_r_has[r] && rset_has(&op->reads, (uint32_t)r)) {
                int extra = (op->pipe == PIPE_INT64 || (op->pipe == PIPE_MMA && ss.ready_r_pipe[r] != PIPE_MMA)) ? 3 : 0;
                int lat = (ss.ready_r_pipe[r] == PIPE_FP32 && op->pipe == PIPE_FP32) ? 4 : ss.ready_r_lat[r] + extra;
                need = imax(need, ss.ready_r_cyc[r] + lat);
            }
            if (rset_has(&op->writes, (uint32_t)r)) need = imax(need, ss.war_ready_r[r]);
            if (ss.ready_r_has[r] && rset_has(&op->mem_addr_reads, (uint32_t)r)) need = imax(need, ss.ready_r_cyc[r] + ss.ready_r_lat[r] + 1);
        }
        for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u) {
            if ((op->ureads & (1ull << u)) != 0u && ss.ready_ur_has[u])
                need = imax(need, ss.ready_ur_cyc[u] + ss.ready_ur_lat[u] + (op->pipe == PIPE_MMA ? 3 : 0));
            if ((op->uwrites & (1ull << u)) != 0u) need = imax(need, ss.war_ready_ur[u]);
        }
        for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
            if ((op->preads & (1u << p)) != 0u) need = imax(need, ss.ready_p[p]);
            if ((op->pwrites & (1u << p)) != 0u) need = imax(need, ss.war_ready_p[p]);
        }
        if (op->wait != 0u)
            for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b)
                if ((op->wait & (1u << b)) != 0u && bar_issue_has[b]) need = imax(need, bar_issue_cyc[b] + 5);
        int is_cf = op->kind == OP_BRA || op->kind == OP_BSYNC;
        if (is_cf) need = imax(need, sched_max_ready(&ss, bar_issue_has, bar_issue_cyc, cur_cycle) - 5);
        drain_stall_gap(kc->a, &sched_ops, &last_real, &cur_cycle, need - cur_cycle);
        op->stall = (op->is_exit || op->is_branch || op->is_bar) ? 5u : 1u;
        for (int r = 0; r < 255; ++r) {
            if (rset_has(&op->writes, (uint32_t)r)) { ss.ready_r_has[r] = 1; ss.ready_r_cyc[r] = cur_cycle; ss.ready_r_pipe[r] = op->pipe; ss.ready_r_lat[r] = op->fixed_lat; }
            if (rset_has(&op->mem_addr_reads, (uint32_t)r)) ss.war_ready_r[r] = imax(ss.war_ready_r[r], cur_cycle + 6);
            if ((op->var_lat || op->pipe == PIPE_MMA) && rset_has(&op->reads, (uint32_t)r))
                ss.war_ready_r[r] = imax(ss.war_ready_r[r], cur_cycle + (op->pipe == PIPE_MMA ? 18 : 6));
        }
        for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u) {
            if ((op->uwrites & (1ull << u)) != 0u) { ss.ready_ur_has[u] = 1; ss.ready_ur_cyc[u] = cur_cycle; ss.ready_ur_lat[u] = (int)op->fixed_lat; }
            if ((op->var_lat || op->pipe == PIPE_MMA) && (op->ureads & (1ull << u)) != 0u)
                ss.war_ready_ur[u] = imax(ss.war_ready_ur[u], cur_cycle + (op->pipe == PIPE_MMA ? 18 : 6));
        }
        for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
            if ((op->pwrites & (1u << p)) != 0u) ss.ready_p[p] = cur_cycle + 13;
            if ((op->var_lat || !rset_empty(&op->mem_addr_reads)) && (op->preads & (1u << p)) != 0u)
                ss.war_ready_p[p] = imax(ss.war_ready_p[p], cur_cycle + 6);
        }
        if (op->var_lat) { bar_issue_has[op->wr] = 1; bar_issue_cyc[op->wr] = cur_cycle; }
        if (!rset_empty(&op->mem_addr_reads)) { bar_issue_has[op->rd] = 1; bar_issue_cyc[op->rd] = cur_cycle; }
        cur_cycle += (int)op->stall; skl2_vec_push(&sched_ops, op); last_real = op;
        if (is_cf) memset(&ss, 0, sizeof(ss));
    }

    Skl2Map label_pc; skl2_map_init(&label_pc);
    int64_t pc = 0; size_t insn_n = 0u, wi = 0u;
    for (size_t i = 0u; i < sched_ops.len; ++i) {
        CodeOp *op = (CodeOp *)sched_ops.items[i];
        if (op->kind == OP_LABEL) skl2_map_set(&label_pc, op->label, (void *)(intptr_t)(pc + 1));
        else { pc += 16; insn_n++; }
    }
    Skl2Insn *insns = (Skl2Insn *)skl2_arena_alloc(kc->a, (insn_n > 0u ? insn_n : 1u) * sizeof(Skl2Insn));
    pc = 0;
    for (size_t i = 0u; i < sched_ops.len; ++i) {
        CodeOp *op = (CodeOp *)sched_ops.items[i];
        if (op->kind == OP_LABEL) continue;
        int64_t delta = op->is_branch ? ((int64_t)(intptr_t)skl2_map_get(&label_pc, op->target_label) - 1) - (pc + 16) : 0;
        insns[wi++] = encode_one_op(op, delta); pc += 16;
    }
    skl2_map_free(&label_pc); skl2_vec_free(&real_ops); skl2_vec_free(&sched_ops);
    *out_count = wi;
    return insns;
}

static Skl2KernelImage *compile_one_kernel(Skl2Arena *a, Skl2Err *err, const Skl2LoweredKernel *kdef, const Skl2Map *consts, int strict_reg_budget) {
    KernelCompiler kc; memset(&kc, 0, sizeof(kc));
    kc.a = a; kc.err = err; kc.kdef = kdef; kc.strict_reg_budget = strict_reg_budget; kc.file = kdef->file; kc.cur_line = kdef->line;
    skl2_map_init(&kc.consts);
    for (size_t i = 0u; i < consts->len; ++i) skl2_map_set(&kc.consts, consts->order[i], skl2_map_get(consts, consts->order[i]));
    ra_init(&kc.alloc); push_scope(&kc);
    skl2_map_init(&kc.smem); skl2_map_init(&kc.cached_sr); skl2_map_init(&kc.param_offsets); skl2_map_init(&kc.param_loaded); skl2_map_init(&kc.assigned_vars);
    kc.smem_bytes = kdef->has_cluster ? 0x400u : 0u;
    kc.ur_desc = 4u; kc.ur_mma_sel = 6u; kc.ur_cga = kdef->has_cluster ? 8u : ISA_URZ;
    kc.param_count = kdef->param_count;
    kc.param_meta = (Skl2ParamMeta *)skl2_arena_alloc(a, (kdef->param_count > 0u ? kdef->param_count : 1u) * sizeof(Skl2ParamMeta));
    uint32_t off = 0u;
    for (size_t i = 0u; i < kdef->param_count; ++i) {
        const Skl2LoweredParam *p = &kdef->params[i];
        const char *pkind = p->type, *vtype = p->type;
        uint32_t palign = 4u, pbytes = 4u;
        if (p->is_blob) { pkind = "b8"; palign = p->blob_align; pbytes = p->blob_bytes; vtype = "blob"; }
        else if (p->is_ptr) { pkind = "ptr"; palign = pbytes = 8u; vtype = "u64"; }
        else if (strcmp(p->type, "u8") == 0) palign = pbytes = 1u;
        else if (strcmp(p->type, "u16") == 0) palign = pbytes = 2u;
        else if (strcmp(p->type, "u64") == 0) palign = pbytes = 8u;
        off = (off + palign - 1u) / palign * palign;
        if ((uint64_t)ISA_C0_PARAM_BASE + (uint64_t)off + (uint64_t)pbytes > 0x10000ull)
            skl2_fail(err, "E_ELF", kc.file, kc.cur_line, "kernel '%s' parameter bank exceeds 64 KiB", kdef->name);
        ParamSlot *ps = (ParamSlot *)skl2_arena_alloc(a, sizeof(ParamSlot));
        ps->c_off = ISA_C0_PARAM_BASE + off; ps->vtype = vtype; ps->pbytes = pbytes;
        skl2_map_set(&kc.param_offsets, p->name, ps);
        kc.param_meta[i] = (Skl2ParamMeta){ p->name, pkind, palign, pbytes, off };
        off += pbytes;
    }
    kc.param_total_bytes = off;
    CodeOp *lddesc = emit_op(&kc, OP_LDCU);
    lddesc->a = kc.ur_desc; lddesc->b = ISA_C0_GLOBAL_DESC; lddesc->c = 64u;
    op_add_ur(&lddesc->uwrites, kc.ur_desc); op_add_ur(&lddesc->uwrites, kc.ur_desc + 1u); lddesc->var_lat = 1u;
    if (kdef->has_cluster) {
        CodeOp *s2u = emit_op(&kc, OP_S2UR); s2u->a = kc.ur_cga; s2u->b = ISA_SR_CGA_CTAID; op_add_ur(&s2u->uwrites, kc.ur_cga); s2u->var_lat = 1u;
        CodeOp *ul = emit_op(&kc, OP_ULEA_SHL); ul->a = ul->b = kc.ur_cga; ul->c = ISA_URZ; ul->d = 24u;
        op_add_ur(&ul->ureads, kc.ur_cga); op_add_ur(&ul->uwrites, kc.ur_cga); ul->fixed_lat = 6u;
    }
    kc.has_preexit = kdef->pdl || body_has_call(&kdef->body, "preexit", "pdl_release");
    if (kc.has_preexit) kc.epilogue_label = new_label(&kc, "EPILOGUE");
    collect_assigned_stmts(&kdef->body, &kc.assigned_vars);
    Skl2Map first_param, last_param, first_sr, last_sr, last_var;
    skl2_map_init(&first_param); skl2_map_init(&last_param); skl2_map_init(&first_sr); skl2_map_init(&last_sr); skl2_map_init(&last_var);
    for (size_t idx = 0u; idx < kdef->body.len; ++idx) {
        Skl2Map ui, us; skl2_map_init(&ui); skl2_map_init(&us);
        collect_stmt_uses(kdef->body.items[idx], &ui, &us);
        for (size_t i = 0u; i < ui.len; ++i) {
            const char *nm = ui.order[i];
            if (skl2_map_has(&kc.param_offsets, nm)) {
                if (!skl2_map_has(&first_param, nm)) skl2_map_set(&first_param, nm, (void *)(uintptr_t)(idx + 1u));
                skl2_map_set(&last_param, nm, (void *)(uintptr_t)(idx + 1u));
            } else skl2_map_set(&last_var, nm, (void *)(uintptr_t)(idx + 1u));
        }
        for (size_t i = 0u; i < us.len; ++i) {
            if (!skl2_map_has(&first_sr, us.order[i])) skl2_map_set(&first_sr, us.order[i], (void *)(uintptr_t)(idx + 1u));
            skl2_map_set(&last_sr, us.order[i], (void *)(uintptr_t)(idx + 1u));
        }
        skl2_map_free(&ui); skl2_map_free(&us);
    }
    for (size_t idx = 0u; idx < kdef->body.len; ++idx) {
        for (size_t p = 0u; p < kdef->param_count; ++p)
            if (!kdef->params[p].is_blob && (uintptr_t)skl2_map_get(&first_param, kdef->params[p].name) == idx + 1u) (void)get_param(&kc, kdef->params[p].name);
        for (size_t s = 0u; s < sizeof(kSrCalls) / sizeof(kSrCalls[0]); ++s)
            if ((uintptr_t)skl2_map_get(&first_sr, kSrCalls[s]) == idx + 1u) (void)get_sr(&kc, kSrCalls[s]);
        compile_stmt(&kc, kdef->body.items[idx]);
        prune_dead_map(&kc, &kc.param_loaded, &last_param, idx + 1u, 0);
        prune_dead_map(&kc, &kc.cached_sr, &last_sr, idx + 1u, 0);
        prune_dead_map(&kc, &kc.scopes[0], &last_var, idx + 1u, 1);
    }
    skl2_map_free(&first_param); skl2_map_free(&last_param); skl2_map_free(&first_sr); skl2_map_free(&last_sr); skl2_map_free(&last_var);
    if (kc.has_preexit) { emit_label(&kc, kc.epilogue_label); emit_bar_op(&kc, OP_PREEXIT, 0u, 8u, 0u); }
    emit_op(&kc, OP_EXIT)->is_exit = 1u;
    size_t insn_count = 0u;
    Skl2Insn *insns = schedule_and_encode(&kc, &insn_count);
    int max_r = -1;
    for (size_t i = 0u; i < kc.op_len; ++i) {
        RegSet rw = kc.ops[i]->reads; rset_or(&rw, &kc.ops[i]->writes);
        for (int r = 254; r > max_r; --r) if (rset_has(&rw, (uint32_t)r)) { max_r = r; break; }
    }
    uint32_t base_r = (uint32_t)(max_r + 1) + 2u, needed_regs = ((base_r > 16u ? base_r : 16u) + 1u) & ~1u;
    if (strict_reg_budget && needed_regs > kdef->regs) {
        kc.cur_line = kdef->line;
        skl2_fail(err, "E_REG_SPILL", kc.file, kc.cur_line, "kernel %s requires %u registers (peak R%d), exceeding declared budget %u",
                  kdef->name, needed_regs, max_r, kdef->regs);
    }
    uint32_t reg_count = ((kdef->regs > needed_regs ? kdef->regs : needed_regs) + 1u) & ~1u;
    Skl2KernelImage *img = (Skl2KernelImage *)skl2_arena_alloc(a, sizeof(Skl2KernelImage));
    img->name = kdef->name; img->insns = insns; img->insn_count = insn_count;
    img->params = kc.param_meta; img->param_count = kc.param_count; img->param_bytes = kc.param_total_bytes;
    img->registers = reg_count > 16u ? reg_count : 16u; img->max_threads = kdef->block; img->barriers = kc.barriers;
    img->smem_bytes = kc.smem_bytes; img->stack_bytes = 0u; img->has_cluster = kdef->has_cluster;
    for (int i = 0; i < 3; ++i) img->cluster[i] = kdef->cluster[i];
    free(kc.ops);
    while (kc.scope_depth > 0u) skl2_map_free(&kc.scopes[--kc.scope_depth]);
    skl2_map_free(&kc.consts); skl2_map_free(&kc.smem); skl2_map_free(&kc.cached_sr);
    skl2_map_free(&kc.param_offsets); skl2_map_free(&kc.param_loaded); skl2_map_free(&kc.assigned_vars);
    return img;
}

Skl2KernelImage **sklc_compile_program(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog, int strict_reg_budget, size_t *out_count) {
    Skl2KernelImage **imgs = (Skl2KernelImage **)skl2_arena_alloc(a, (prog->kernel_count > 0u ? prog->kernel_count : 1u) * sizeof(Skl2KernelImage *));
    for (size_t i = 0u; i < prog->kernel_count; ++i) imgs[i] = compile_one_kernel(a, err, prog->kernels[i], &prog->consts, strict_reg_budget);
    *out_count = prog->kernel_count;
    return imgs;
}
