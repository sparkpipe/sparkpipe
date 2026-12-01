#include "sklc_isa_sm121.h"

typedef struct RegSet
{
    uint64_t w[4];
} RegSet;

static void rset_clear(RegSet *s)
{
    s->w[0] = 0u; s->w[1] = 0u; s->w[2] = 0u; s->w[3] = 0u;
}

static void rset_add(RegSet *s, uint32_t r)
{
    if (r < 255u) s->w[r >> 6u] |= (1ull << (r & 63u));
}

static int rset_has(const RegSet *s, uint32_t r)
{
    if (r >= 255u) return 0;
    return (s->w[r >> 6u] & (1ull << (r & 63u))) != 0u;
}

static int rset_intersects(const RegSet *a, const RegSet *b)
{
    return ((a->w[0] & b->w[0]) | (a->w[1] & b->w[1]) | (a->w[2] & b->w[2]) | (a->w[3] & b->w[3])) != 0u;
}

static void rset_or(RegSet *dst, const RegSet *src)
{
    dst->w[0] |= src->w[0]; dst->w[1] |= src->w[1]; dst->w[2] |= src->w[2]; dst->w[3] |= src->w[3];
}

static int rset_empty(const RegSet *s)
{
    return (s->w[0] | s->w[1] | s->w[2] | s->w[3]) == 0u;
}

typedef enum PipeKind
{
    PIPE_GEN = 0,
    PIPE_FP32,
    PIPE_INT64,
    PIPE_LOP3,
    PIPE_MMA
} PipeKind;

typedef enum OpKind
{
    OP_LABEL = 0,
    OP_NOP,
    OP_EXIT,
    OP_BRA,
    OP_BAR_SYNC,
    OP_WARPSYNC_ALL,
    OP_BSSY,
    OP_BSYNC,
    OP_ACQBULK,
    OP_PREEXIT,
    OP_S2R,
    OP_S2UR,
    OP_LDC,
    OP_LDCU,
    OP_MOV_R,
    OP_MOV_I,
    OP_MOV_U,
    OP_CS2R_GT,
    OP_VOTE_ANY,
    OP_POPC,
    OP_BREV,
    OP_FLO_U32_SH,
    OP_NANOSLEEP,
    OP_UMOV_I,
    OP_ULEA_SHL,
    OP_IADD3_R,
    OP_IADD3_I,
    OP_IADD64,
    OP_IMAD_I,
    OP_IMAD_R,
    OP_IMAD_WIDE_I,
    OP_IMAD_WIDE_R,
    OP_SHF_R_I,
    OP_SHF_R_R,
    OP_SHF_L_I,
    OP_SHF_L_R,
    OP_LOP3_I,
    OP_LOP3_R,
    OP_PRMT_I,
    OP_ISETP_R,
    OP_ISETP_I,
    OP_FSETP_R,
    OP_FSETP_I,
    OP_SEL_I,
    OP_SEL_R,
    OP_I2FP_U32,
    OP_FFMA_R,
    OP_FFMA_I,
    OP_FADD_R,
    OP_FADD_I,
    OP_FMUL_R,
    OP_FMUL_I,
    OP_FMNMX_R,
    OP_MUFU,
    OP_F2FP_BF16_PACK,
    OP_F2FP_E4M3_PACK,
    OP_F2FP_E2M1_UNPACK,
    OP_F2FP_E4M3_UNPACK,
    OP_HADD2_F32_HALF,
    OP_SHFL_BFLY,
    OP_SHFL_DOWN,
    OP_SHFL_UP,
    OP_SHFL_IDX,
    OP_LDG,
    OP_LDG256,
    OP_STG,
    OP_STG256,
    OP_LDS_W,
    OP_STS,
    OP_LDSM_X4,
    OP_LDSM_X2,
    OP_HMMA,
    OP_QMMA_SF,
    OP_OMMA_SF,
    OP_LDGSTS128,
    OP_LDGSTS32,
    OP_LDGDEPBAR,
    OP_DEPBAR_LE,
    OP_MEMBAR,
    OP_ERRBAR,
    OP_CGAERRBAR,
    OP_UCGABAR_ARV,
    OP_UCGABAR_WAIT,
    OP_LD_GEN32,
    OP_CCTL_IVALL,
    OP_ATOMG_U32,
    OP_ATOMG_CAS_U64
} OpKind;

typedef struct CodeOp
{
    OpKind kind;
    uint32_t a, b, c, d, e, f;
    uint32_t imm;
    int32_t offset;
    double fval;
    int flags;
    uint32_t pred;
    int pred_neg;
    RegSet reads;
    RegSet writes;
    RegSet mem_addr_reads;
    uint64_t ureads;
    uint64_t uwrites;
    uint8_t preads;
    uint8_t pwrites;
    uint8_t var_lat;
    uint8_t is_branch;
    uint8_t is_exit;
    uint8_t is_bar;
    uint8_t is_store;
    uint8_t min_stall;
    uint8_t fixed_lat;
    PipeKind pipe;
    int8_t forced_wr;
    uint8_t forced_wait;
    uint32_t batch_id;
    const char *label;
    const char *target_label;
    uint8_t wr;
    uint8_t rd;
    uint8_t wait;
    uint8_t stall;
    uint8_t yield_flag;
} CodeOp;

typedef struct Val
{
    const char *vtype;
    uint8_t regs[SKL2_MAX_REGS_PER_VAL];
    uint8_t nregs;
    uint8_t is_temp;
    uint8_t unset_mask;
} Val;

typedef struct RegAlloc
{
    uint32_t max_regs;
    uint8_t used[256];
    uint32_t peak;
    uint32_t tick;
    uint32_t free_tick[256];
} RegAlloc;

typedef struct SmemEntry
{
    uint32_t offset;
    const char *vtype;
    uint32_t elem_bytes;
    uint32_t count;
} SmemEntry;

typedef struct ParamSlot
{
    uint32_t c_off;
    const char *vtype;
    uint32_t pbytes;
} ParamSlot;

typedef struct KernelCompiler
{
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2LoweredKernel *kdef;
    Skl2Map consts;
    int strict_reg_budget;
    const char *file;
    int cur_line;
    RegAlloc alloc;
    CodeOp **ops;
    size_t op_len;
    size_t op_cap;
    Skl2Map scopes[64];
    size_t scope_depth;
    Skl2Map smem;
    uint32_t smem_bytes;
    uint32_t barriers;
    uint32_t bssy_depth;
    uint32_t label_counter;
    uint32_t batch_counter;
    uint32_t zpred;
    int has_preexit;
    const char *epilogue_label;
    uint32_t ur_desc;
    uint32_t ur_mma_sel;
    uint32_t ur_cga;
    Skl2Map cached_sr;
    Skl2Map param_offsets;
    Skl2ParamMeta *param_meta;
    size_t param_count;
    uint32_t param_total_bytes;
    Skl2Map param_loaded;
    Skl2Vec temp_stack[64];
    size_t temp_depth;
    RegSet recent_mem_addr;
    Skl2Map assigned_vars;
    const char *loop_end_stack[64];
    size_t loop_depth;
} KernelCompiler;

static uint8_t type_regs(const char *t)
{
    if (strcmp(t, "u64") == 0 || strcmp(t, "u32x2") == 0 || strcmp(t, "f32x2") == 0) return 2u;
    if (strcmp(t, "u32x4") == 0 || strcmp(t, "f32x4") == 0) return 4u;
    if (strcmp(t, "u32x8") == 0) return 8u;
    return 1u;
}

static uint32_t type_align(const char *t)
{
    if (strcmp(t, "u64") == 0 || strcmp(t, "u32x2") == 0 || strcmp(t, "f32x2") == 0) return 2u;
    if (strcmp(t, "u32x4") == 0 || strcmp(t, "f32x4") == 0 || strcmp(t, "u32x8") == 0) return 4u;
    return 1u;
}

static void ra_init(RegAlloc *ra)
{
    memset(ra, 0, sizeof(*ra));
    ra->max_regs = SKL2_REG_LIMIT;
}

static int ra_alloc(RegAlloc *ra, uint32_t count, uint32_t align, int prefer_lru, const RegSet *avoid, uint8_t out_regs[SKL2_MAX_REGS_PER_VAL])
{
    if (prefer_lru && ra->peak >= count)
    {
        int has_best = 0;
        int best_av = 2;
        uint32_t best_tick = 0u;
        uint32_t best_r = 0u;
        for (uint32_t r = 0u; r + count <= ra->peak; r += align)
        {
            int ok = 1;
            int av = 0;
            uint32_t mt = 0u;
            for (uint32_t k = 0u; k < count; ++k)
            {
                if (ra->used[r + k]) { ok = 0; break; }
                if (avoid != NULL && rset_has(avoid, r + k)) av = 1;
                if (ra->free_tick[r + k] > mt) mt = ra->free_tick[r + k];
            }
            if (!ok) continue;
            if (!has_best || av < best_av || (av == best_av && (mt < best_tick || (mt == best_tick && r < best_r))))
            {
                has_best = 1; best_av = av; best_tick = mt; best_r = r;
            }
        }
        if (has_best && (best_av == 0 || ra->peak + count > ra->max_regs))
        {
            for (uint32_t k = 0u; k < count; ++k) { ra->used[best_r + k] = 1u; out_regs[k] = (uint8_t)(best_r + k); }
            return 1;
        }
    }
    for (uint32_t r = 0u; r + count <= ra->max_regs; r += align)
    {
        int ok = 1;
        for (uint32_t k = 0u; k < count; ++k)
        {
            if (ra->used[r + k] || (avoid != NULL && rset_has(avoid, r + k))) { ok = 0; break; }
        }
        if (!ok) continue;
        for (uint32_t k = 0u; k < count; ++k) { ra->used[r + k] = 1u; out_regs[k] = (uint8_t)(r + k); }
        if (r + count > ra->peak) ra->peak = r + count;
        return 1;
    }
    if (avoid != NULL && !rset_empty(avoid))
        return ra_alloc(ra, count, align, 0, NULL, out_regs);
    return 0;
}

static void ra_free_regs(RegAlloc *ra, const uint8_t *regs, uint8_t n)
{
    if (n == 0u) return;
    ra->tick++;
    for (uint8_t i = 0u; i < n; ++i)
    {
        uint8_t r = regs[i];
        if (r < 255u)
        {
            ra->used[r] = 0u;
            ra->free_tick[r] = ra->tick;
        }
    }
}

typedef struct LoadSpec
{
    const char *name;
    const char *vtype;
    int is_256;
    uint32_t wbits;
    uint32_t cbits;
    int is_acq;
} LoadSpec;

static const LoadSpec *find_load_spec(const char *name)
{
    static const LoadSpec kLoads[] = {
        {"ldg256_stream", "u32x8", 1, 0u, ISA_LDG256_POL_EF, 0},
        {"ldg256_persist", "u32x8", 1, 0u, ISA_LDG256_POL_EL, 0},
        {"ldg256_default", "u32x8", 1, 0u, ISA_LDG256_POL_DEFAULT, 0},
        {"ldg256_sys", "u32x8", 1, 0u, ISA_LDG256_POL_STRONG_SYS, 0},
        {"ldg128_stream", "u32x4", 0, ISA_LDG_W_128, ISA_CACHE_EF, 0},
        {"ldg128_persist", "u32x4", 0, ISA_LDG_W_128, ISA_CACHE_CONSTANT, 0},
        {"ldg128_sys", "u32x4", 0, ISA_LDG_W_128, ISA_CACHE_STRONG_SYS, 0},
        {"ldg64_stream", "u32x2", 0, ISA_LDG_W_64, ISA_CACHE_EF, 0},
        {"ldg64_persist", "u32x2", 0, ISA_LDG_W_64, ISA_CACHE_CONSTANT, 0},
        {"ldg64_u64", "u64", 0, ISA_LDG_W_64, ISA_CACHE_EF, 0},
        {"ldg64_sys", "u64", 0, ISA_LDG_W_64, ISA_CACHE_STRONG_SYS, 0},
        {"ldg64_gpu", "u64", 0, ISA_LDG_W_64, ISA_CACHE_STRONG_GPU, 0},
        {"ldg64_acq_sys", "u64", 0, ISA_LDG_W_64, ISA_CACHE_STRONG_SYS, 1},
        {"ldg64_acq_gpu", "u64", 0, ISA_LDG_W_64, ISA_CACHE_STRONG_GPU, 1},
        {"ldg32_stream", "u32", 0, ISA_LDG_W_32, ISA_CACHE_EF, 0},
        {"ldg32_persist", "u32", 0, ISA_LDG_W_32, ISA_CACHE_CONSTANT, 0},
        {"ldg32_sys", "u32", 0, ISA_LDG_W_32, ISA_CACHE_STRONG_SYS, 0},
        {"ldg32_acq_sys", "u32", 0, ISA_LDG_W_32, ISA_CACHE_STRONG_SYS, 1},
        {"ldg16_stream", "u32", 0, ISA_LDG_W_U16, ISA_CACHE_EF, 0},
        {"ldg16_persist", "u32", 0, ISA_LDG_W_U16, ISA_CACHE_CONSTANT, 0},
        {"ldg16_sys", "u32", 0, ISA_LDG_W_U16, ISA_CACHE_STRONG_SYS, 0},
        {"ldg8_stream", "u32", 0, ISA_LDG_W_U8, ISA_CACHE_EF, 0},
        {"ldg8_persist", "u32", 0, ISA_LDG_W_U8, ISA_CACHE_CONSTANT, 0},
        {"ldg8_sys", "u32", 0, ISA_LDG_W_U8, ISA_CACHE_STRONG_SYS, 0}
    };
    for (size_t i = 0u; i < sizeof(kLoads) / sizeof(kLoads[0]); ++i)
        if (strcmp(kLoads[i].name, name) == 0) return &kLoads[i];
    return NULL;
}

typedef struct StgSpec
{
    const char *name;
    uint32_t wbits;
    uint32_t cbits;
} StgSpec;

static const StgSpec *find_stg_spec(const char *name)
{
    static const StgSpec kStgs[] = {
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
    for (size_t i = 0u; i < sizeof(kStgs) / sizeof(kStgs[0]); ++i)
        if (strcmp(kStgs[i].name, name) == 0) return &kStgs[i];
    return NULL;
}

static int is_store_intrinsic(const char *name)
{
    if (find_stg_spec(name) != NULL) return 1;
    static const char *const kExtra[] = {
        "stg256", "stg256_sys", "sts32", "sts64", "sts128", "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128"
    };
    for (size_t i = 0u; i < sizeof(kExtra) / sizeof(kExtra[0]); ++i)
        if (strcmp(kExtra[i], name) == 0) return 1;
    return 0;
}

static const char *const kSrCalls[] = {
    "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "ntid_x", "ntid_y", "grid_x", "grid_y", "warp_id"
};

static int is_sr_call(const char *name)
{
    for (size_t i = 0u; i < sizeof(kSrCalls) / sizeof(kSrCalls[0]); ++i)
        if (strcmp(kSrCalls[i], name) == 0) return 1;
    return 0;
}

static uint32_t cmp_op_code(const char *op)
{
    if (strcmp(op, "<") == 0) return ISA_CMP_LT;
    if (strcmp(op, "==") == 0) return ISA_CMP_EQ;
    if (strcmp(op, "<=") == 0) return ISA_CMP_LE;
    if (strcmp(op, ">") == 0) return ISA_CMP_GT;
    if (strcmp(op, "!=") == 0) return ISA_CMP_NE;
    if (strcmp(op, ">=") == 0) return ISA_CMP_GE;
    return 0u;
}

static void check_arity(KernelCompiler *kc, const char *name, size_t n)
{
    size_t lo = 99u, hi = 0u;
    if (is_sr_call(name)) { lo = 0u; hi = 0u; }
    else if (find_load_spec(name) != NULL) { lo = 1u; hi = 1u; }
    else if (find_stg_spec(name) != NULL) { lo = 2u; hi = 2u; }
    else
    {
        static const char *const kA0[] = {
            "pdl_wait", "acqbulk", "pdl_release", "preexit", "membar_sys", "membar_all_sys",
            "membar_all_gpu", "membar_gpu", "errbar", "cctl_ivall", "globaltimer_u64",
            "ldgdepbar", "cluster_sync", "barrier", "dyn_smem_base"
        };
        static const char *const kA1[] = {
            "ballot", "popc", "brev", "ctz", "bswap32", "bswap64", "nanosleep", "u64_lo", "u64_hi",
            "u32_to_u64", "ldsm_x4", "ldsm_x4_t", "ldsm_x2", "lds32_addr", "lds8_addr", "lds128_addr",
            "depbar_le", "dyn_lds32", "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128", "dyn_lds128_f32",
            "lo_u32x2", "hi_u32x2", "smem_base", "fabsf", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz",
            "sin_ftz", "cos_ftz", "expf_fast", "silu", "u32_to_f32", "u32_as_f32", "f32_as_u32",
            "bf16_lo", "bf16_to_f32", "bf16_hi", "f32_to_bf16", "cvt_e2m1x2_f32x2", "cvt_e4m3x4_f32x4",
            "e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32", "pow2_ceil_e8m0_bits",
            "warp_sum", "warp_max", "oct_sum", "oct_max", "quad_max", "quad_sum"
        };
        static const char *const kA2[] = {
            "stg256", "stg256_sys", "stg64_rel_sys", "stg64_rel_gpu", "stg32_rel_sys",
            "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128",
            "atomg_add_u64", "atomg_max_u64", "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32",
            "u64_pack", "mul_wide_u32", "shfl_idx_u64", "shfl_xor_u64", "ldgsts128_addr", "ldgsts32",
            "param_u32", "param_f32", "param_u64", "lds128", "lds64", "lds32",
            "maxf", "minf", "fmul_rz", "pack_bf16x2", "cvt_f32x2_e4m3x2", "pack_u16x2",
            "cvt_e2m1x4_f32x4", "pack_u32x2", "shfl_xor", "shfl_down", "shfl_up", "shfl_idx"
        };
        static const char *const kA3[] = {
            "sts32", "sts64", "sts128", "atomg_cas_u64", "ldgsts128", "ldgsts128_z",
            "prmt_i", "hmma16816_bf16", "hmma1688_tf32", "cluster_lds32", "ptr_add", "fma"
        };
        for (size_t i = 0u; i < sizeof(kA0) / sizeof(kA0[0]); ++i) if (strcmp(kA0[i], name) == 0) { lo = 0u; hi = 0u; }
        for (size_t i = 0u; i < sizeof(kA1) / sizeof(kA1[0]); ++i) if (strcmp(kA1[i], name) == 0) { lo = 1u; hi = 1u; }
        for (size_t i = 0u; i < sizeof(kA2) / sizeof(kA2[0]); ++i) if (strcmp(kA2[i], name) == 0) { lo = 2u; hi = 2u; }
        for (size_t i = 0u; i < sizeof(kA3) / sizeof(kA3[0]); ++i) if (strcmp(kA3[i], name) == 0) { lo = 3u; hi = 3u; }
        if (strcmp(name, "pack_u32x4") == 0 || strcmp(name, "pack_f32x4") == 0) { lo = 4u; hi = 4u; }
        else if (strcmp(name, "pack_u32x8") == 0) { lo = 8u; hi = 8u; }
        else if (strcmp(name, "qmma_mxf8_e4m3") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0 || strcmp(name, "omma_mxf4") == 0) { lo = 5u; hi = 7u; }
        else if (strcmp(name, "prefetch_l2") == 0) { lo = 1u; hi = 3u; }
    }
    if (lo == 99u) skl2_fail(kc->err, "E_INTRINSIC", kc->file, kc->cur_line, "unknown intrinsic '%s'", name);
    if (n < lo || n > hi) skl2_fail(kc->err, "E_ARG_COUNT", kc->file, kc->cur_line, "intrinsic %s() expects %zu..%zu args, got %zu", name, lo, hi, n);
}

static CodeOp *emit_op(KernelCompiler *kc, OpKind kind)
{
    CodeOp *op = (CodeOp *)skl2_arena_alloc(kc->a, sizeof(CodeOp));
    op->kind = kind;
    op->pred = ISA_PT;
    op->fixed_lat = 5u;
    op->pipe = PIPE_GEN;
    op->forced_wr = -1;
    op->wr = 7u;
    op->rd = 7u;
    op->stall = 1u;
    if (kc->op_len >= kc->op_cap)
    {
        size_t ncap = kc->op_cap > 0u ? kc->op_cap + kc->op_cap : 128u;
        CodeOp **ni = (CodeOp **)realloc(kc->ops, ncap * sizeof(CodeOp *));
        if (ni == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
        kc->ops = ni;
        kc->op_cap = ncap;
    }
    kc->ops[kc->op_len++] = op;
    return op;
}

static void emit_label(KernelCompiler *kc, const char *lbl)
{
    CodeOp *op = emit_op(kc, OP_LABEL);
    op->label = lbl;
}

static const char *new_label(KernelCompiler *kc, const char *pfx)
{
    kc->label_counter++;
    return skl2_arena_sprintf(kc->a, "%s_%u", pfx, kc->label_counter);
}

static void op_add_r(RegSet *rs, uint32_t r) { rset_add(rs, r); }
static void op_add_val(RegSet *rs, const Val *v)
{
    for (uint8_t i = 0u; i < v->nregs; ++i) rset_add(rs, v->regs[i]);
}
static void op_add_ur(uint64_t *m, uint32_t u)
{
    if (u < SKL2_UREG_LIMIT) *m |= (1ull << u);
}
static void op_add_pr(uint8_t *m, uint32_t p)
{
    if (p < ISA_PT) *m |= (uint8_t)(1u << p);
}

static RegSet all_live_regs(KernelCompiler *kc)
{
    RegSet live;
    rset_clear(&live);
    for (size_t s = 0u; s < kc->scope_depth; ++s)
    {
        for (size_t i = 0u; i < kc->scopes[s].len; ++i)
        {
            Val *v = (Val *)skl2_map_get(&kc->scopes[s], kc->scopes[s].order[i]);
            if (v != NULL) op_add_val(&live, v);
        }
    }
    for (size_t i = 0u; i < kc->param_loaded.len; ++i)
    {
        Val *v = (Val *)skl2_map_get(&kc->param_loaded, kc->param_loaded.order[i]);
        if (v != NULL) op_add_val(&live, v);
    }
    for (size_t i = 0u; i < kc->cached_sr.len; ++i)
    {
        Val *v = (Val *)skl2_map_get(&kc->cached_sr, kc->cached_sr.order[i]);
        if (v != NULL) op_add_val(&live, v);
    }
    for (size_t t = 0u; t < kc->temp_depth; ++t)
    {
        for (size_t i = 0u; i < kc->temp_stack[t].len; ++i)
        {
            Val *v = (Val *)kc->temp_stack[t].items[i];
            if (v != NULL) op_add_val(&live, v);
        }
    }
    return live;
}

static void free_if_unreferenced(KernelCompiler *kc, const Val *v)
{
    RegSet live = all_live_regs(kc);
    uint8_t dead[SKL2_MAX_REGS_PER_VAL];
    uint8_t dn = 0u;
    for (uint8_t i = 0u; i < v->nregs; ++i)
    {
        if (!rset_has(&live, v->regs[i])) dead[dn++] = v->regs[i];
    }
    if (dn > 0u) ra_free_regs(&kc->alloc, dead, dn);
}

static void push_temps(KernelCompiler *kc)
{
    skl2_vec_init(&kc->temp_stack[kc->temp_depth++]);
}

static void pop_temps(KernelCompiler *kc, const Val *keep)
{
    Skl2Vec popped = kc->temp_stack[--kc->temp_depth];
    if (popped.len == 0u) { skl2_vec_free(&popped); return; }
    RegSet live = all_live_regs(kc);
    if (keep != NULL) op_add_val(&live, keep);
    for (size_t i = 0u; i < popped.len; ++i)
    {
        Val *v = (Val *)popped.items[i];
        uint8_t dead[SKL2_MAX_REGS_PER_VAL];
        uint8_t dn = 0u;
        for (uint8_t k = 0u; k < v->nregs; ++k)
            if (!rset_has(&live, v->regs[k])) dead[dn++] = v->regs[k];
        if (dn > 0u) ra_free_regs(&kc->alloc, dead, dn);
    }
    skl2_vec_free(&popped);
}

static void push_scope(KernelCompiler *kc)
{
    skl2_map_init(&kc->scopes[kc->scope_depth++]);
}

static void pop_scope(KernelCompiler *kc)
{
    Skl2Map frame = kc->scopes[--kc->scope_depth];
    for (size_t i = 0u; i < frame.len; ++i)
    {
        Val *v = (Val *)skl2_map_get(&frame, frame.order[i]);
        if (v != NULL) free_if_unreferenced(kc, v);
    }
    skl2_map_free(&frame);
}

static Val *lookup_var(KernelCompiler *kc, const char *name)
{
    for (size_t s = kc->scope_depth; s > 0u; --s)
    {
        Val *v = (Val *)skl2_map_get(&kc->scopes[s - 1u], name);
        if (v != NULL) return v;
    }
    return NULL;
}

static void bind_var(KernelCompiler *kc, const char *name, Val *v)
{
    skl2_map_set(&kc->scopes[kc->scope_depth - 1u], name, v);
}

static Val *alloc_val(KernelCompiler *kc, const char *vtype, int temp, const RegSet *avoid)
{
    Val *v = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
    v->vtype = vtype;
    v->nregs = type_regs(vtype);
    v->is_temp = (uint8_t)(temp ? 1u : 0u);
    if (!ra_alloc(&kc->alloc, v->nregs, type_align(vtype), temp, avoid, v->regs))
        skl2_fail(kc->err, "E_REG_SPILL", kc->file, kc->cur_line, "register allocator exhausted (need %u aligned %u, peak %u)", v->nregs, type_align(vtype), kc->alloc.peak);
    if (temp) skl2_vec_push(&kc->temp_stack[kc->temp_depth - 1u], v);
    return v;
}

static Val *dst_for(KernelCompiler *kc, const char *vtype, Val *hint, int any_scalar, int non_f32)
{
    if (hint != NULL)
    {
        if (any_scalar && hint->nregs == 1u) return hint;
        if (non_f32 && hint->nregs == 1u && strcmp(hint->vtype, "f32") != 0) return hint;
        if (!any_scalar && !non_f32 && strcmp(hint->vtype, vtype) == 0) return hint;
    }
    return alloc_val(kc, vtype, 1, NULL);
}

static Val *make_rz_val(KernelCompiler *kc)
{
    Val *v = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
    v->vtype = "u32"; v->nregs = 1u; v->regs[0] = ISA_RZ;
    return v;
}

static int64_t const_int(KernelCompiler *kc, const Skl2Expr *e, const char *what)
{
    Skl2MetaVal mv;
    if (!skl2_try_eval_meta(kc->a, e, &kc->consts, &mv) || mv.kind != META_INT)
        skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s must be a compile-time integer constant", what);
    return mv.ival;
}

static SmemEntry *smem_lookup(KernelCompiler *kc, const Skl2Expr *arg)
{
    if (arg->kind != EXPR_IDENT || !skl2_map_has(&kc->smem, arg->sval))
        skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined shared array");
    return (SmemEntry *)skl2_map_get(&kc->smem, arg->sval);
}

static void check_undef(KernelCompiler *kc, const char *name)
{
    const char *du = strstr(name, "__");
    if (du != NULL)
    {
        const char *last = du;
        while ((du = strstr(last + 2, "__")) != NULL) last = du;
        char *base = skl2_arena_strndup(kc->a, name, (size_t)(last - name));
        int64_t *n = (int64_t *)skl2_map_get(&kc->kdef->reg_arrays, base);
        if (n != NULL)
            skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "register array %s index %s out of range 0..%" PRId64, base, last + 2, *n - 1);
    }
    skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined identifier '%s'", name);
}

static void format_uninit_name(const char *name, char *out, size_t cap)
{
    const char *p = name;
    if (p[0] == '_' && p[1] == '_' && p[2] == 'm' && isdigit((unsigned char)p[3]))
    {
        const char *q = p + 3;
        while (isdigit((unsigned char)*q)) q++;
        if (*q == '_') p = q + 1;
    }
    const char *du = strstr(p, "__");
    if (du != NULL && isdigit((unsigned char)du[2]))
    {
        const char *q = du + 2;
        while (isdigit((unsigned char)*q)) q++;
        if (*q == '\0')
        {
            snprintf(out, cap, "%.*s[%s]", (int)(du - p), p, du + 2);
            return;
        }
    }
    snprintf(out, cap, "%s", p);
}

static Val *get_param(KernelCompiler *kc, const char *name)
{
    Val *ex = (Val *)skl2_map_get(&kc->param_loaded, name);
    if (ex != NULL) return ex;
    ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, name);
    Val *v = alloc_val(kc, ps->vtype, 0, NULL);
    CodeOp *op = emit_op(kc, OP_LDC);
    op->a = v->regs[0]; op->b = ps->c_off; op->c = ps->pbytes == 8u ? 64u : 32u;
    op_add_val(&op->writes, v);
    op->var_lat = 1u;
    skl2_map_set(&kc->param_loaded, name, v);
    return v;
}

static Val *get_sr(KernelCompiler *kc, const char *key)
{
    Val *ex = (Val *)skl2_map_get(&kc->cached_sr, key);
    if (ex != NULL) return ex;
    Val *v = NULL;
    uint32_t srid = 0xFFFFu;
    uint32_t c0off = 0xFFFFu;
    if (strcmp(key, "ctaid_x") == 0) srid = ISA_SR_CTAID_X;
    else if (strcmp(key, "ctaid_y") == 0) srid = ISA_SR_CTAID_Y;
    else if (strcmp(key, "ctaid_z") == 0) srid = ISA_SR_CTAID_Z;
    else if (strcmp(key, "tid_x") == 0) srid = ISA_SR_TID_X;
    else if (strcmp(key, "lane_id") == 0) srid = ISA_SR_LANEID;
    else if (strcmp(key, "ntid_x") == 0) c0off = ISA_C0_NTID_X;
    else if (strcmp(key, "ntid_y") == 0) c0off = ISA_C0_NTID_Y;
    else if (strcmp(key, "grid_x") == 0) c0off = ISA_C0_NCTAID_X;
    else if (strcmp(key, "grid_y") == 0) c0off = ISA_C0_NCTAID_Y;
    if (srid != 0xFFFFu)
    {
        v = alloc_val(kc, "u32", 0, NULL);
        CodeOp *op = emit_op(kc, OP_S2R);
        op->a = v->regs[0]; op->b = srid;
        op_add_val(&op->writes, v);
        op->var_lat = 1u;
    }
    else if (c0off != 0xFFFFu)
    {
        v = alloc_val(kc, "u32", 0, NULL);
        CodeOp *op = emit_op(kc, OP_LDC);
        op->a = v->regs[0]; op->b = c0off; op->c = 32u;
        op_add_val(&op->writes, v);
        op->var_lat = 1u;
    }
    else if (strcmp(key, "warp_id") == 0)
    {
        Val *tid = get_sr(kc, "tid_x");
        v = alloc_val(kc, "u32", 0, NULL);
        CodeOp *op = emit_op(kc, OP_SHF_R_I);
        op->a = v->regs[0]; op->b = 5u; op->c = tid->regs[0];
        op_add_r(&op->reads, tid->regs[0]);
        op_add_val(&op->writes, v);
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

static Val *as_u64(KernelCompiler *kc, Val *v)
{
    if (strcmp(v->vtype, "u64") == 0 || v->nregs == 2u) return v;
    Val *d = alloc_val(kc, "u64", 1, NULL);
    CodeOp *o1 = emit_op(kc, OP_MOV_R);
    o1->a = d->regs[0]; o1->b = v->regs[0];
    op_add_r(&o1->reads, v->regs[0]); op_add_r(&o1->writes, d->regs[0]);
    CodeOp *o2 = emit_op(kc, OP_MOV_I);
    o2->a = d->regs[1]; o2->imm = 0u;
    op_add_r(&o2->writes, d->regs[1]);
    return d;
}

static Val *emit_u64_shl_const(KernelCompiler *kc, Val *lhs, int64_t sh, Val *dst)
{
    if (sh == 0) return lhs;
    Val *d = dst != NULL ? dst : alloc_val(kc, "u64", 1, NULL);
    if (sh >= 32)
    {
        if (sh == 32)
        {
            CodeOp *m = emit_op(kc, OP_MOV_R);
            m->a = d->regs[1]; m->b = lhs->regs[0]; op_add_r(&m->reads, lhs->regs[0]); op_add_r(&m->writes, d->regs[1]);
        }
        else
        {
            CodeOp *s = emit_op(kc, OP_SHF_L_I);
            s->a = d->regs[1]; s->b = lhs->regs[0]; s->imm = (uint32_t)(sh - 32); s->c = ISA_RZ;
            op_add_r(&s->reads, lhs->regs[0]); op_add_r(&s->writes, d->regs[1]);
        }
        CodeOp *z = emit_op(kc, OP_MOV_I);
        z->a = d->regs[0]; z->imm = 0u; op_add_r(&z->writes, d->regs[0]);
    }
    else
    {
        Val *t0 = alloc_val(kc, "u32", 1, NULL);
        Val *t1 = alloc_val(kc, "u32", 1, NULL);
        CodeOp *o0 = emit_op(kc, OP_SHF_R_I);
        o0->a = t0->regs[0]; o0->b = (uint32_t)(32 - sh); o0->c = lhs->regs[0];
        op_add_r(&o0->reads, lhs->regs[0]); op_add_r(&o0->writes, t0->regs[0]);
        CodeOp *o1 = emit_op(kc, OP_SHF_L_I);
        o1->a = t1->regs[0]; o1->b = lhs->regs[1]; o1->imm = (uint32_t)sh; o1->c = ISA_RZ;
        op_add_r(&o1->reads, lhs->regs[1]); op_add_r(&o1->writes, t1->regs[0]);
        CodeOp *o2 = emit_op(kc, OP_LOP3_R);
        o2->a = d->regs[1]; o2->b = t1->regs[0]; o2->c = t0->regs[0]; o2->d = ISA_RZ; o2->e = 0xFCu;
        op_add_r(&o2->reads, t1->regs[0]); op_add_r(&o2->reads, t0->regs[0]); op_add_r(&o2->writes, d->regs[1]);
        CodeOp *o3 = emit_op(kc, OP_SHF_L_I);
        o3->a = d->regs[0]; o3->b = lhs->regs[0]; o3->imm = (uint32_t)sh; o3->c = ISA_RZ;
        op_add_r(&o3->reads, lhs->regs[0]); op_add_r(&o3->writes, d->regs[0]);
    }
    return d;
}

static Val *const_u64(KernelCompiler *kc, int64_t val)
{
    Val *d = alloc_val(kc, "u64", 1, NULL);
    CodeOp *o1 = emit_op(kc, OP_MOV_I);
    o1->a = d->regs[0]; o1->imm = (uint32_t)((uint64_t)val & 0xFFFFFFFFu);
    op_add_r(&o1->writes, d->regs[0]);
    CodeOp *o2 = emit_op(kc, OP_MOV_I);
    o2->a = d->regs[1]; o2->imm = (uint32_t)(((uint64_t)val >> 32u) & 0xFFFFFFFFu);
    op_add_r(&o2->writes, d->regs[1]);
    return d;
}

static int expr_has_load(const Skl2Expr *e)
{
    if (e == NULL) return 0;
    if (e->kind == EXPR_CALL)
    {
        if (find_load_spec(e->sval) != NULL) return 1;
        static const char *const kMemLoads[] = {
            "lds32", "lds64", "lds128", "lds32_addr", "lds8_addr", "lds128_addr",
            "ldsm_x4", "ldsm_x4_t", "ldsm_x2", "cluster_lds32", "dyn_lds32", "dyn_lds128",
            "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128_f32",
            "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_u64", "atomg_max_u64", "atomg_cas_u64"
        };
        for (size_t i = 0u; i < sizeof(kMemLoads) / sizeof(kMemLoads[0]); ++i)
            if (strcmp(e->sval, kMemLoads[i]) == 0) return 1;
        for (size_t i = 0u; i < e->arg_count; ++i)
            if (expr_has_load(e->args[i])) return 1;
        return 0;
    }
    return expr_has_load(e->a) || expr_has_load(e->b) || expr_has_load(e->c);
}

static void begin_bssy(KernelCompiler *kc, uint32_t *out_bar, const char **out_lbl)
{
    if (kc->bssy_depth >= SKL2_BSSY_MAX_DEPTH)
        skl2_fail(kc->err, "E_SYNC_DEPTH", kc->file, kc->cur_line, "control-flow reconvergence depth exceeds SM121 limit (16) in kernel %s", kc->kdef->name);
    const char *lbl = new_label(kc, "RECONV");
    uint32_t bar = kc->bssy_depth++;
    CodeOp *op = emit_op(kc, OP_BSSY);
    op->a = bar; op->is_branch = 1u; op->target_label = lbl;
    *out_bar = bar;
    *out_lbl = lbl;
}

static void end_bssy(KernelCompiler *kc, const char *lbl_end, uint32_t bar, const char *lbl_reconv)
{
    emit_label(kc, lbl_end);
    CodeOp *op = emit_op(kc, OP_BSYNC);
    op->a = bar; op->is_bar = 1u;
    emit_label(kc, lbl_reconv);
    kc->bssy_depth--;
}

static void emit_branch_cond(KernelCompiler *kc, const Skl2Expr *cond, const char *target, int branch_if_true)
{
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "&&") == 0)
    {
        if (!branch_if_true)
        {
            emit_branch_cond(kc, cond->a, target, 0);
            emit_branch_cond(kc, cond->b, target, 0);
            return;
        }
        const char *skip = new_label(kc, "SC_AND");
        emit_branch_cond(kc, cond->a, skip, 0);
        emit_branch_cond(kc, cond->b, target, 1);
        emit_label(kc, skip);
        return;
    }
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "||") == 0)
    {
        if (branch_if_true)
        {
            emit_branch_cond(kc, cond->a, target, 1);
            emit_branch_cond(kc, cond->b, target, 1);
            return;
        }
        const char *skip = new_label(kc, "SC_OR");
        emit_branch_cond(kc, cond->a, skip, 1);
        emit_branch_cond(kc, cond->b, target, 0);
        emit_label(kc, skip);
        return;
    }
    push_temps(kc);
    uint32_t pred = eval_cond(kc, cond, 0u);
    CodeOp *op = emit_op(kc, OP_BRA);
    op->pred = pred; op->pred_neg = !branch_if_true;
    op_add_pr(&op->preads, pred);
    op->is_branch = 1u; op->target_label = target;
    pop_temps(kc, NULL);
}

static int stmts_definitely_terminate(KernelCompiler *kc, const Skl2StmtList *stmts)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_RETURN || st->kind == STMT_BREAK) return 1;
        if (st->kind == STMT_IF)
        {
            Skl2MetaVal cv;
            if (skl2_try_eval_meta(kc->a, st->e1, &kc->consts, &cv))
            {
                int truthy = (cv.kind == META_INT && cv.ival != 0) || (cv.kind == META_FLOAT && cv.fval != 0.0);
                if (stmts_definitely_terminate(kc, truthy ? &st->body : &st->else_body))
                    return 1;
            }
            else if (st->else_body.len > 0u &&
                     stmts_definitely_terminate(kc, &st->body) &&
                     stmts_definitely_terminate(kc, &st->else_body))
            {
                return 1;
            }
        }
    }
    return 0;
}

typedef struct UnsetSnap
{
    Val *val;
    uint8_t mask;
} UnsetSnap;

static size_t snap_unset_masks(KernelCompiler *kc, UnsetSnap **out_snaps)
{
    size_t total = 0u;
    for (size_t s = 0u; s < kc->scope_depth; ++s) total += kc->scopes[s].len;
    if (total == 0u) { *out_snaps = NULL; return 0u; }
    UnsetSnap *arr = (UnsetSnap *)malloc(total * sizeof(UnsetSnap));
    size_t k = 0u;
    for (size_t s = 0u; s < kc->scope_depth; ++s)
    {
        for (size_t i = 0u; i < kc->scopes[s].len; ++i)
        {
            Val *v = (Val *)skl2_map_get(&kc->scopes[s], kc->scopes[s].order[i]);
            arr[k].val = v;
            arr[k].mask = v->unset_mask;
            k++;
        }
    }
    *out_snaps = arr;
    return k;
}

static void compile_runtime_if(KernelCompiler *kc, const Skl2Expr *cond, const Skl2StmtList *then_body, const Skl2StmtList *else_body)
{
    if (then_body->len == 1u && then_body->items[0]->kind == STMT_RETURN && else_body->len == 0u)
    {
        if (kc->has_preexit)
        {
            emit_branch_cond(kc, cond, kc->epilogue_label, 1);
            return;
        }
        push_temps(kc);
        uint32_t pred = eval_cond(kc, cond, 0u);
        CodeOp *op = emit_op(kc, OP_EXIT);
        op->pred = pred; op->pred_neg = 0; op_add_pr(&op->preads, pred); op->is_exit = 1u;
        pop_temps(kc, NULL);
        return;
    }
    if (then_body->len == 1u && then_body->items[0]->kind == STMT_BREAK && else_body->len == 0u)
    {
        if (kc->loop_depth == 0u) skl2_fail(kc->err, "E_BREAK", kc->file, kc->cur_line, "break statement outside of loop");
        if (strcmp(kc->loop_end_stack[kc->loop_depth - 1u], "__PIPELINE__") == 0)
            skl2_fail(kc->err, "E_PIPELINE_BREAK", kc->file, kc->cur_line, "break is not allowed inside pipeline for");
        emit_branch_cond(kc, cond, kc->loop_end_stack[kc->loop_depth - 1u], 1);
        return;
    }
    if (else_body->len == 0u && then_body->len <= 8u)
    {
        int all_stores = 1;
        for (size_t i = 0u; i < then_body->len; ++i)
        {
            const Skl2Stmt *st = then_body->items[i];
            if (st->kind != STMT_EXPR || st->e1->kind != EXPR_CALL || !is_store_intrinsic(st->e1->sval) || expr_has_load(st->e1))
            {
                all_stores = 0;
                break;
            }
        }
        if (all_stores)
        {
            push_temps(kc);
            uint32_t pred = eval_cond(kc, cond, 0u);
            pop_temps(kc, NULL);
            for (size_t i = 0u; i < then_body->len; ++i)
            {
                push_temps(kc);
                emit_store(kc, then_body->items[i]->e1->sval, then_body->items[i]->e1->args, then_body->items[i]->e1->arg_count, pred);
                pop_temps(kc, NULL);
            }
            return;
        }
    }
    const char *lbl_else = new_label(kc, "ELSE");
    const char *lbl_end = new_label(kc, "ENDIF");
    uint32_t bar = 0u; const char *lbl_reconv = NULL;
    begin_bssy(kc, &bar, &lbl_reconv);
    emit_branch_cond(kc, cond, else_body->len > 0u ? lbl_else : lbl_end, 0);

    UnsetSnap *snap = NULL;
    size_t snap_n = snap_unset_masks(kc, &snap);
    uint8_t *then_masks = snap_n > 0u ? (uint8_t *)malloc(snap_n * sizeof(uint8_t)) : NULL;
    int then_term = stmts_definitely_terminate(kc, then_body);
    int else_term = else_body->len > 0u ? stmts_definitely_terminate(kc, else_body) : 0;

    push_scope(kc);
    compile_scoped_stmts(kc, then_body);
    pop_scope(kc);
    for (size_t i = 0u; i < snap_n; ++i) then_masks[i] = snap[i].val->unset_mask;

    if (else_body->len > 0u)
    {
        for (size_t i = 0u; i < snap_n; ++i) snap[i].val->unset_mask = snap[i].mask;
        CodeOp *jmp = emit_op(kc, OP_BRA);
        jmp->is_branch = 1u; jmp->target_label = lbl_end;
        emit_label(kc, lbl_else);
        push_scope(kc);
        compile_scoped_stmts(kc, else_body);
        pop_scope(kc);
        for (size_t i = 0u; i < snap_n; ++i)
        {
            uint8_t em = snap[i].val->unset_mask;
            if (then_term && !else_term) snap[i].val->unset_mask = em;
            else if (!then_term && else_term) snap[i].val->unset_mask = then_masks[i];
            else if (!then_term && !else_term) snap[i].val->unset_mask = (uint8_t)(then_masks[i] | em);
            else snap[i].val->unset_mask = snap[i].mask;
        }
    }
    else
    {
        for (size_t i = 0u; i < snap_n; ++i) snap[i].val->unset_mask = snap[i].mask;
    }
    free(then_masks);
    free(snap);
    end_bssy(kc, lbl_end, bar, lbl_reconv);
}

static const Skl2Expr *split_smem_idx(KernelCompiler *kc, const Skl2Expr *idx_e, uint32_t elem_bytes, int32_t *out_off)
{
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(kc->a, idx_e, &kc->consts, &mv) && mv.kind == META_INT)
    {
        *out_off = (int32_t)(mv.ival * (int64_t)elem_bytes);
        return NULL;
    }
    if (idx_e->kind == EXPR_BIN && strcmp(idx_e->op, "+") == 0)
    {
        Skl2MetaVal lc, rc;
        int has_rc = skl2_try_eval_meta(kc->a, idx_e->b, &kc->consts, &rc) && rc.kind == META_INT;
        if (has_rc)
        {
            int32_t o = 0;
            const Skl2Expr *b = split_smem_idx(kc, idx_e->a, elem_bytes, &o);
            *out_off = o + (int32_t)(rc.ival * (int64_t)elem_bytes);
            return b;
        }
        int has_lc = skl2_try_eval_meta(kc->a, idx_e->a, &kc->consts, &lc) && lc.kind == META_INT;
        if (has_lc)
        {
            int32_t o = 0;
            const Skl2Expr *b = split_smem_idx(kc, idx_e->b, elem_bytes, &o);
            *out_off = o + (int32_t)(lc.ival * (int64_t)elem_bytes);
            return b;
        }
    }
    *out_off = 0;
    return idx_e;
}

static void emit_smem_store(KernelCompiler *kc, uint32_t base_off, uint32_t elem_bytes, const Skl2Expr *idx_e, const Skl2Expr *val_e, uint32_t pred, int is_128, int is_64)
{
    int32_t c_off = 0;
    const Skl2Expr *base_e = split_smem_idx(kc, idx_e, elem_bytes, &c_off);
    Val *val = eval_expr(kc, val_e, NULL);
    int32_t off = (int32_t)base_off + c_off;
    uint32_t ub = kc->ur_cga;
    if (is_64 && val->nregs == 1u) val = as_u64(kc, val);
    if (base_e == NULL)
    {
        CodeOp *op = emit_op(kc, OP_STS);
        op->a = ISA_RZ; op->b = val->regs[0]; op->c = ub; op->offset = off;
        op->pred = pred; op->flags = (is_128 ? 2 : (is_64 ? 1 : 0));
        op_add_val(&op->reads, val); op_add_val(&op->mem_addr_reads, val);
        if (ub != ISA_URZ) op_add_ur(&op->ureads, ub);
        op_add_pr(&op->preads, pred);
        op->is_store = 1u;
    }
    else
    {
        Val *idx_v = eval_expr(kc, base_e, NULL);
        Val *raddr = idx_v;
        if (elem_bytes != 1u)
        {
            raddr = alloc_val(kc, "u32", 1, NULL);
            CodeOp *mo = emit_op(kc, OP_IMAD_I);
            mo->a = raddr->regs[0]; mo->b = idx_v->regs[0]; mo->imm = elem_bytes; mo->c = ISA_RZ;
            op_add_r(&mo->reads, idx_v->regs[0]); op_add_r(&mo->writes, raddr->regs[0]);
        }
        CodeOp *op = emit_op(kc, OP_STS);
        op->a = raddr->regs[0]; op->b = val->regs[0]; op->c = ub; op->offset = off;
        op->pred = pred; op->flags = (is_128 ? 2 : (is_64 ? 1 : 0));
        op_add_r(&op->reads, raddr->regs[0]); op_add_val(&op->reads, val);
        op_add_r(&op->mem_addr_reads, raddr->regs[0]); op_add_val(&op->mem_addr_reads, val);
        if (ub != ISA_URZ) op_add_ur(&op->ureads, ub);
        op_add_pr(&op->preads, pred);
        op->is_store = 1u;
    }
}

static Val *emit_smem_load(KernelCompiler *kc, uint32_t base_off, uint32_t elem_bytes, const Skl2Expr *idx_e, Val *dst, int is_128, int is_64)
{
    uint32_t wbits = is_128 ? 0x08000C00u : (is_64 ? 0x08000A00u : 0x08000800u);
    int32_t c_off = 0;
    const Skl2Expr *base_e = split_smem_idx(kc, idx_e, elem_bytes, &c_off);
    int32_t off = (int32_t)base_off + c_off;
    uint32_t ub = kc->ur_cga;
    if (base_e == NULL)
    {
        CodeOp *op = emit_op(kc, OP_LDS_W);
        op->a = dst->regs[0]; op->b = ISA_RZ; op->c = ub; op->d = wbits; op->offset = off;
        if (ub != ISA_URZ) op_add_ur(&op->ureads, ub);
        op_add_val(&op->writes, dst);
        op->var_lat = 1u;
    }
    else
    {
        Val *idx_v = eval_expr(kc, base_e, NULL);
        Val *raddr = idx_v;
        if (elem_bytes != 1u)
        {
            raddr = alloc_val(kc, "u32", 1, NULL);
            CodeOp *mo = emit_op(kc, OP_IMAD_I);
            mo->a = raddr->regs[0]; mo->b = idx_v->regs[0]; mo->imm = elem_bytes; mo->c = ISA_RZ;
            op_add_r(&mo->reads, idx_v->regs[0]); op_add_r(&mo->writes, raddr->regs[0]);
        }
        CodeOp *op = emit_op(kc, OP_LDS_W);
        op->a = dst->regs[0]; op->b = raddr->regs[0]; op->c = ub; op->d = wbits; op->offset = off;
        op_add_r(&op->reads, raddr->regs[0]); op_add_r(&op->mem_addr_reads, raddr->regs[0]);
        if (ub != ISA_URZ) op_add_ur(&op->ureads, ub);
        op_add_val(&op->writes, dst);
        op->var_lat = 1u;
    }
    return dst;
}

static Val *eval_addr_offset(KernelCompiler *kc, const Skl2Expr *e, int is_16bit_disp, int32_t *out_off)
{
    if (e->kind == EXPR_CALL && strcmp(e->sval, "ptr_add") == 0)
    {
        check_arity(kc, "ptr_add", e->arg_count);
        Skl2MetaVal ic, sc;
        if (skl2_try_eval_meta(kc->a, e->args[1], &kc->consts, &ic) && ic.kind == META_INT &&
            skl2_try_eval_meta(kc->a, e->args[2], &kc->consts, &sc) && sc.kind == META_INT)
        {
            int64_t bo = ic.ival * sc.ival;
            int64_t lo = is_16bit_disp ? -0x8000ll : -0x800000ll;
            int64_t hi = is_16bit_disp ? 0x8000ll : 0x800000ll;
            if (bo >= lo && bo < hi)
            {
                *out_off = (int32_t)bo;
                return eval_expr(kc, e->args[0], NULL);
            }
        }
    }
    *out_off = 0;
    return eval_expr(kc, e, NULL);
}

static void emit_store(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, uint32_t pred)
{
    check_arity(kc, name, argc);
    if (strcmp(name, "sts32_addr") == 0 || strcmp(name, "sts128_addr") == 0)
    {
        Val *ra = eval_expr(kc, args[0], NULL);
        Val *val = eval_expr(kc, args[1], NULL);
        uint32_t ub = kc->ur_cga;
        CodeOp *op = emit_op(kc, OP_STS);
        op->a = ra->regs[0]; op->b = val->regs[0]; op->c = ub; op->offset = 0;
        op->pred = pred; op->flags = strcmp(name, "sts128_addr") == 0 ? 2 : 0;
        op_add_r(&op->reads, ra->regs[0]); op_add_val(&op->reads, val);
        op_add_r(&op->mem_addr_reads, ra->regs[0]); op_add_val(&op->mem_addr_reads, val);
        if (ub != ISA_URZ) op_add_ur(&op->ureads, ub);
        op_add_pr(&op->preads, pred);
        op->is_store = 1u;
        return;
    }
    if (strcmp(name, "dyn_sts32") == 0 || strcmp(name, "dyn_sts128") == 0)
    {
        emit_smem_store(kc, (kc->smem_bytes + 15u) & ~15u, 4u, args[0], args[1], pred, strcmp(name, "dyn_sts128") == 0, 0);
        return;
    }
    if (strcmp(name, "sts32") == 0 || strcmp(name, "sts64") == 0 || strcmp(name, "sts128") == 0)
    {
        SmemEntry *se = smem_lookup(kc, args[0]);
        emit_smem_store(kc, se->offset, se->elem_bytes, args[1], args[2], pred, strcmp(name, "sts128") == 0, strcmp(name, "sts64") == 0);
        return;
    }
    uint32_t ur = kc->ur_desc;
    if (strcmp(name, "stg256") == 0 || strcmp(name, "stg256_sys") == 0)
    {
        Val *ptr = eval_expr(kc, args[0], NULL);
        Val *val = eval_expr(kc, args[1], NULL);
        rset_clear(&kc->recent_mem_addr);
        rset_add(&kc->recent_mem_addr, ptr->regs[0]);
        rset_add(&kc->recent_mem_addr, ptr->regs[1]);
        CodeOp *op = emit_op(kc, OP_STG256);
        op->a = ptr->regs[0]; op->b = val->regs[0]; op->c = val->regs[4]; op->d = ur;
        op->flags = strcmp(name, "stg256_sys") == 0 ? 1 : 0;
        op->pred = pred;
        op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]); op_add_val(&op->reads, val);
        op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]); op_add_val(&op->mem_addr_reads, val);
        op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
        op_add_pr(&op->preads, pred);
        op->is_store = 1u;
        return;
    }
    int32_t off = 0;
    Val *ptr = eval_addr_offset(kc, args[0], 0, &off);
    const StgSpec *ss = find_stg_spec(name);
    Val *val = eval_expr(kc, args[1], NULL);
    if (ss->wbits == ISA_STG_W_64 && val->nregs == 1u) val = as_u64(kc, val);
    rset_clear(&kc->recent_mem_addr);
    rset_add(&kc->recent_mem_addr, ptr->regs[0]);
    rset_add(&kc->recent_mem_addr, ptr->regs[1]);
    CodeOp *op = emit_op(kc, OP_STG);
    op->a = ptr->regs[0]; op->b = val->regs[0]; op->c = ur; op->d = ss->wbits; op->e = ss->cbits;
    op->offset = off; op->pred = pred;
    op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]); op_add_val(&op->reads, val);
    op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]); op_add_val(&op->mem_addr_reads, val);
    op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
    op_add_pr(&op->preads, pred);
    op->is_store = 1u;
}

static void emit_load_call(KernelCompiler *kc, const char *fn_name, Skl2Expr *const *args, Val *dst, int8_t forced_wr, uint32_t batch_id)
{
    const LoadSpec *ls = find_load_spec(fn_name);
    uint32_t ur = kc->ur_desc;
    if (ls->is_256)
    {
        Val *ptr = eval_expr(kc, args[0], NULL);
        rset_clear(&kc->recent_mem_addr);
        rset_add(&kc->recent_mem_addr, ptr->regs[0]);
        rset_add(&kc->recent_mem_addr, ptr->regs[1]);
        CodeOp *op = emit_op(kc, OP_LDG256);
        op->a = dst->regs[0]; op->b = dst->regs[4]; op->c = ptr->regs[0]; op->d = ur; op->e = ls->cbits;
        op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]);
        op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]);
        op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
        op_add_val(&op->writes, dst);
        op->var_lat = 1u; op->forced_wr = forced_wr; op->batch_id = batch_id;
        return;
    }
    int32_t off = 0;
    Val *ptr = eval_addr_offset(kc, args[0], 0, &off);
    rset_clear(&kc->recent_mem_addr);
    rset_add(&kc->recent_mem_addr, ptr->regs[0]);
    rset_add(&kc->recent_mem_addr, ptr->regs[1]);
    CodeOp *op = emit_op(kc, OP_LDG);
    op->a = dst->regs[0]; op->b = ptr->regs[0]; op->c = ur; op->d = ls->wbits; op->e = ls->cbits; op->offset = off;
    op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]);
    op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]);
    op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
    op_add_val(&op->writes, dst);
    op->var_lat = 1u; op->forced_wr = forced_wr; op->batch_id = batch_id;
    if (ls->is_acq)
    {
        CodeOp *inv = emit_op(kc, OP_CCTL_IVALL);
        inv->is_bar = 1u; inv->min_stall = 6u;
    }
}

static uint32_t emit_cmp_u64(KernelCompiler *kc, Val *lv64, const Skl2Expr *rhs_e, int has_rc, int64_t rc, const char *op_str, uint32_t pred, Val *rhs_v)
{
    uint32_t cmp_op = cmp_op_code(op_str);
    uint32_t alo = lv64->regs[0], ahi = lv64->regs[1];
    if (strcmp(op_str, "==") == 0 || strcmp(op_str, "!=") == 0)
    {
        Val *t = alloc_val(kc, "u32", 1, NULL);
        if (has_rc)
        {
            uint32_t blo = (uint32_t)((uint64_t)rc & 0xFFFFFFFFu);
            uint32_t bhi = (uint32_t)(((uint64_t)rc >> 32u) & 0xFFFFFFFFu);
            if (blo == 0u && bhi == 0u)
            {
                CodeOp *o = emit_op(kc, OP_LOP3_R);
                o->a = t->regs[0]; o->b = alo; o->c = ahi; o->d = ISA_RZ; o->e = 0xFCu;
                op_add_r(&o->reads, alo); op_add_r(&o->reads, ahi); op_add_r(&o->writes, t->regs[0]);
            }
            else
            {
                Val *t0 = alloc_val(kc, "u32", 1, NULL);
                Val *t1 = alloc_val(kc, "u32", 1, NULL);
                if (blo == 0u)
                {
                    CodeOp *o = emit_op(kc, OP_MOV_R);
                    o->a = t0->regs[0]; o->b = alo; op_add_r(&o->reads, alo); op_add_r(&o->writes, t0->regs[0]);
                }
                else
                {
                    CodeOp *o = emit_op(kc, OP_LOP3_I);
                    o->a = t0->regs[0]; o->b = alo; o->imm = blo; o->c = ISA_RZ; o->d = 0x3Cu;
                    op_add_r(&o->reads, alo); op_add_r(&o->writes, t0->regs[0]);
                }
                if (bhi == 0u)
                {
                    CodeOp *o = emit_op(kc, OP_MOV_R);
                    o->a = t1->regs[0]; o->b = ahi; op_add_r(&o->reads, ahi); op_add_r(&o->writes, t1->regs[0]);
                }
                else
                {
                    CodeOp *o = emit_op(kc, OP_LOP3_I);
                    o->a = t1->regs[0]; o->b = ahi; o->imm = bhi; o->c = ISA_RZ; o->d = 0x3Cu;
                    op_add_r(&o->reads, ahi); op_add_r(&o->writes, t1->regs[0]);
                }
                CodeOp *o = emit_op(kc, OP_LOP3_R);
                o->a = t->regs[0]; o->b = t0->regs[0]; o->c = t1->regs[0]; o->d = ISA_RZ; o->e = 0xFCu;
                op_add_r(&o->reads, t0->regs[0]); op_add_r(&o->reads, t1->regs[0]); op_add_r(&o->writes, t->regs[0]);
            }
        }
        else
        {
            Val *rv64 = as_u64(kc, rhs_v != NULL ? rhs_v : eval_expr(kc, rhs_e, NULL));
            Val *t0 = alloc_val(kc, "u32", 1, NULL);
            Val *t1 = alloc_val(kc, "u32", 1, NULL);
            CodeOp *o0 = emit_op(kc, OP_LOP3_R);
            o0->a = t0->regs[0]; o0->b = alo; o0->c = rv64->regs[0]; o0->d = ISA_RZ; o0->e = 0x3Cu;
            op_add_r(&o0->reads, alo); op_add_r(&o0->reads, rv64->regs[0]); op_add_r(&o0->writes, t0->regs[0]);
            CodeOp *o1 = emit_op(kc, OP_LOP3_R);
            o1->a = t1->regs[0]; o1->b = ahi; o1->c = rv64->regs[1]; o1->d = ISA_RZ; o1->e = 0x3Cu;
            op_add_r(&o1->reads, ahi); op_add_r(&o1->reads, rv64->regs[1]); op_add_r(&o1->writes, t1->regs[0]);
            CodeOp *o2 = emit_op(kc, OP_LOP3_R);
            o2->a = t->regs[0]; o2->b = t0->regs[0]; o2->c = t1->regs[0]; o2->d = ISA_RZ; o2->e = 0xFCu;
            op_add_r(&o2->reads, t0->regs[0]); op_add_r(&o2->reads, t1->regs[0]); op_add_r(&o2->writes, t->regs[0]);
        }
        CodeOp *ci = emit_op(kc, OP_ISETP_I);
        ci->a = pred; ci->b = t->regs[0]; ci->imm = 0u; ci->c = cmp_op; ci->flags = 1;
        op_add_r(&ci->reads, t->regs[0]); op_add_pr(&ci->pwrites, pred); ci->fixed_lat = 13u;
        return pred;
    }
    uint32_t strict_op = (strcmp(op_str, "<") == 0 || strcmp(op_str, "<=") == 0) ? ISA_CMP_LT : ISA_CMP_GT;
    Val *one = alloc_val(kc, "u32", 1, NULL);
    Val *r_lo = alloc_val(kc, "u32", 1, NULL);
    Val *r_eq = alloc_val(kc, "u32", 1, NULL);
    Val *r_st = alloc_val(kc, "u32", 1, NULL);
    CodeOp *m1 = emit_op(kc, OP_MOV_I);
    m1->a = one->regs[0]; m1->imm = 1u; op_add_r(&m1->writes, one->regs[0]);
    if (has_rc)
    {
        uint32_t blo = (uint32_t)((uint64_t)rc & 0xFFFFFFFFu);
        uint32_t bhi = (uint32_t)(((uint64_t)rc >> 32u) & 0xFFFFFFFFu);
        CodeOp *c1 = emit_op(kc, OP_ISETP_I);
        c1->a = pred; c1->b = alo; c1->imm = blo; c1->c = cmp_op; c1->flags = 1;
        op_add_r(&c1->reads, alo); op_add_pr(&c1->pwrites, pred); c1->fixed_lat = 13u;
        CodeOp *s1 = emit_op(kc, OP_SEL_I);
        s1->a = r_lo->regs[0]; s1->b = one->regs[0]; s1->imm = 0u; s1->c = pred;
        op_add_r(&s1->reads, one->regs[0]); op_add_pr(&s1->preads, pred); op_add_r(&s1->writes, r_lo->regs[0]);
        CodeOp *c2 = emit_op(kc, OP_ISETP_I);
        c2->a = pred; c2->b = ahi; c2->imm = bhi; c2->c = ISA_CMP_EQ; c2->flags = 1;
        op_add_r(&c2->reads, ahi); op_add_pr(&c2->pwrites, pred); c2->fixed_lat = 13u;
        CodeOp *s2 = emit_op(kc, OP_SEL_I);
        s2->a = r_eq->regs[0]; s2->b = one->regs[0]; s2->imm = 0u; s2->c = pred;
        op_add_r(&s2->reads, one->regs[0]); op_add_pr(&s2->preads, pred); op_add_r(&s2->writes, r_eq->regs[0]);
        CodeOp *c3 = emit_op(kc, OP_ISETP_I);
        c3->a = pred; c3->b = ahi; c3->imm = bhi; c3->c = strict_op; c3->flags = 1;
        op_add_r(&c3->reads, ahi); op_add_pr(&c3->pwrites, pred); c3->fixed_lat = 13u;
        CodeOp *s3 = emit_op(kc, OP_SEL_I);
        s3->a = r_st->regs[0]; s3->b = one->regs[0]; s3->imm = 0u; s3->c = pred;
        op_add_r(&s3->reads, one->regs[0]); op_add_pr(&s3->preads, pred); op_add_r(&s3->writes, r_st->regs[0]);
    }
    else
    {
        Val *rv64 = as_u64(kc, rhs_v != NULL ? rhs_v : eval_expr(kc, rhs_e, NULL));
        uint32_t blo = rv64->regs[0], bhi = rv64->regs[1];
        CodeOp *c1 = emit_op(kc, OP_ISETP_R);
        c1->a = pred; c1->b = alo; c1->c = blo; c1->d = cmp_op; c1->flags = 1;
        op_add_r(&c1->reads, alo); op_add_r(&c1->reads, blo); op_add_pr(&c1->pwrites, pred); c1->fixed_lat = 13u;
        CodeOp *s1 = emit_op(kc, OP_SEL_I);
        s1->a = r_lo->regs[0]; s1->b = one->regs[0]; s1->imm = 0u; s1->c = pred;
        op_add_r(&s1->reads, one->regs[0]); op_add_pr(&s1->preads, pred); op_add_r(&s1->writes, r_lo->regs[0]);
        CodeOp *c2 = emit_op(kc, OP_ISETP_R);
        c2->a = pred; c2->b = ahi; c2->c = bhi; c2->d = ISA_CMP_EQ; c2->flags = 1;
        op_add_r(&c2->reads, ahi); op_add_r(&c2->reads, bhi); op_add_pr(&c2->pwrites, pred); c2->fixed_lat = 13u;
        CodeOp *s2 = emit_op(kc, OP_SEL_I);
        s2->a = r_eq->regs[0]; s2->b = one->regs[0]; s2->imm = 0u; s2->c = pred;
        op_add_r(&s2->reads, one->regs[0]); op_add_pr(&s2->preads, pred); op_add_r(&s2->writes, r_eq->regs[0]);
        CodeOp *c3 = emit_op(kc, OP_ISETP_R);
        c3->a = pred; c3->b = ahi; c3->c = bhi; c3->d = strict_op; c3->flags = 1;
        op_add_r(&c3->reads, ahi); op_add_r(&c3->reads, bhi); op_add_pr(&c3->pwrites, pred); c3->fixed_lat = 13u;
        CodeOp *s3 = emit_op(kc, OP_SEL_I);
        s3->a = r_st->regs[0]; s3->b = one->regs[0]; s3->imm = 0u; s3->c = pred;
        op_add_r(&s3->reads, one->regs[0]); op_add_pr(&s3->preads, pred); op_add_r(&s3->writes, r_st->regs[0]);
    }
    CodeOp *lp = emit_op(kc, OP_LOP3_R);
    lp->a = r_st->regs[0]; lp->b = r_st->regs[0]; lp->c = r_eq->regs[0]; lp->d = r_lo->regs[0]; lp->e = 0xF8u;
    op_add_r(&lp->reads, r_st->regs[0]); op_add_r(&lp->reads, r_eq->regs[0]); op_add_r(&lp->reads, r_lo->regs[0]);
    op_add_r(&lp->writes, r_st->regs[0]);
    CodeOp *cf = emit_op(kc, OP_ISETP_I);
    cf->a = pred; cf->b = r_st->regs[0]; cf->imm = 0u; cf->c = ISA_CMP_NE; cf->flags = 1;
    op_add_r(&cf->reads, r_st->regs[0]); op_add_pr(&cf->pwrites, pred); cf->fixed_lat = 13u;
    return pred;
}

static uint32_t eval_cmp_val(KernelCompiler *kc, Val *lhs_v, const Skl2Expr *rhs_e, const char *op_str, uint32_t pred)
{
    uint32_t cmp_op = cmp_op_code(op_str);
    int is_float = strcmp(lhs_v->vtype, "f32") == 0;
    int is_signed = strcmp(lhs_v->vtype, "i32") == 0;
    Skl2MetaVal rc;
    int has_rc = skl2_try_eval_meta(kc->a, rhs_e, &kc->consts, &rc) && (rc.kind == META_INT || rc.kind == META_FLOAT);
    if (has_rc)
    {
        if (is_float && rc.kind != META_FLOAT)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot compare f32 with integer constant using '%s'", op_str);
        if (!is_float && rc.kind == META_FLOAT)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot compare %s with float constant using '%s'", lhs_v->vtype, op_str);
    }
    int rc64 = has_rc && rc.kind == META_INT && (rc.is_u64 || rc.ival > 0xFFFFFFFFll || rc.ival < -0x80000000ll);
    if (strcmp(lhs_v->vtype, "u64") == 0 || rc64)
        return emit_cmp_u64(kc, as_u64(kc, lhs_v), rhs_e, has_rc, has_rc ? rc.ival : 0, op_str, pred, NULL);
    if (has_rc)
    {
        if (is_float)
        {
            CodeOp *op = emit_op(kc, OP_FSETP_I);
            op->a = pred; op->b = lhs_v->regs[0]; op->fval = rc.fval; op->c = cmp_op;
            op_add_r(&op->reads, lhs_v->regs[0]); op_add_pr(&op->pwrites, pred); op->fixed_lat = 13u;
        }
        else
        {
            CodeOp *op = emit_op(kc, OP_ISETP_I);
            op->a = pred; op->b = lhs_v->regs[0]; op->imm = (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu); op->c = cmp_op;
            op->flags = is_signed ? 0 : 1;
            op_add_r(&op->reads, lhs_v->regs[0]); op_add_pr(&op->pwrites, pred); op->fixed_lat = 13u;
        }
        return pred;
    }
    Val *rhs_v = eval_expr(kc, rhs_e, NULL);
    if (is_float != (strcmp(rhs_v->vtype, "f32") == 0))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot compare %s and %s using '%s'", lhs_v->vtype, rhs_v->vtype, op_str);
    if (strcmp(rhs_v->vtype, "u64") == 0)
        return emit_cmp_u64(kc, as_u64(kc, lhs_v), rhs_e, 0, 0, op_str, pred, rhs_v);
    if (is_float)
    {
        CodeOp *op = emit_op(kc, OP_FSETP_R);
        op->a = pred; op->b = lhs_v->regs[0]; op->c = rhs_v->regs[0]; op->d = cmp_op;
        op_add_r(&op->reads, lhs_v->regs[0]); op_add_r(&op->reads, rhs_v->regs[0]); op_add_pr(&op->pwrites, pred); op->fixed_lat = 13u;
    }
    else
    {
        int sgn = is_signed || strcmp(rhs_v->vtype, "i32") == 0;
        CodeOp *op = emit_op(kc, OP_ISETP_R);
        op->a = pred; op->b = lhs_v->regs[0]; op->c = rhs_v->regs[0]; op->d = cmp_op; op->flags = sgn ? 0 : 1;
        op_add_r(&op->reads, lhs_v->regs[0]); op_add_r(&op->reads, rhs_v->regs[0]); op_add_pr(&op->pwrites, pred); op->fixed_lat = 13u;
    }
    return pred;
}

static uint32_t eval_cond(KernelCompiler *kc, const Skl2Expr *e, uint32_t pred)
{
    if (e->kind == EXPR_BIN && cmp_op_code(e->op) != 0u)
        return eval_cmp_val(kc, eval_expr(kc, e->a, NULL), e->b, e->op, pred);
    Val *v = eval_expr(kc, e, NULL);
    if (strcmp(v->vtype, "u64") == 0)
    {
        Val *tmp = alloc_val(kc, "u32", 1, NULL);
        CodeOp *o1 = emit_op(kc, OP_LOP3_R);
        o1->a = tmp->regs[0]; o1->b = v->regs[0]; o1->c = v->regs[1]; o1->d = ISA_RZ; o1->e = 0xFCu;
        op_add_val(&o1->reads, v); op_add_r(&o1->writes, tmp->regs[0]);
        CodeOp *o2 = emit_op(kc, OP_ISETP_I);
        o2->a = pred; o2->b = tmp->regs[0]; o2->imm = 0u; o2->c = ISA_CMP_NE; o2->flags = 1;
        op_add_r(&o2->reads, tmp->regs[0]); op_add_pr(&o2->pwrites, pred); o2->fixed_lat = 13u;
        return pred;
    }
    CodeOp *op = emit_op(kc, OP_ISETP_I);
    op->a = pred; op->b = v->regs[0]; op->imm = 0u; op->c = ISA_CMP_NE; op->flags = 1;
    op_add_r(&op->reads, v->regs[0]); op_add_pr(&op->pwrites, pred); op->fixed_lat = 13u;
    return pred;
}

static uint32_t vec_idx(KernelCompiler *kc, const Val *base, int is_field, const char *fkey, const Skl2Expr *idx_e)
{
    int64_t idx = -1;
    if (is_field)
    {
        if (strcmp(fkey, "x") == 0) idx = 0;
        else if (strcmp(fkey, "y") == 0) idx = 1;
        else if (strcmp(fkey, "z") == 0) idx = 2;
        else if (strcmp(fkey, "w") == 0) idx = 3;
        else skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "invalid vector field .%s on %s", fkey, base->vtype);
    }
    else
    {
        idx = const_int(kc, idx_e, "vector index");
    }
    if (idx < 0 || idx >= (int64_t)base->nregs)
        skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "vector index %" PRId64 " out of range for %s (len %u)", idx, base->vtype, base->nregs);
    return (uint32_t)idx;
}

static Val *emit_pack(KernelCompiler *kc, const char *vtype, const uint8_t *src_regs, uint8_t n, Val *hint)
{
    Val *d = dst_for(kc, vtype, hint, 0, 0);
    int clobber = 0;
    for (uint8_t i = 0u; i < n; ++i)
    {
        for (uint8_t j = (uint8_t)(i + 1u); j < n; ++j)
            if (d->regs[i] == src_regs[j]) { clobber = 1; break; }
        if (clobber) break;
    }
    if (clobber) d = alloc_val(kc, vtype, 1, NULL);
    for (uint8_t i = 0u; i < n; ++i)
    {
        if (d->regs[i] != src_regs[i])
        {
            CodeOp *op = emit_op(kc, OP_MOV_R);
            op->a = d->regs[i]; op->b = src_regs[i];
            op_add_r(&op->reads, src_regs[i]); op_add_r(&op->writes, d->regs[i]);
        }
    }
    return d;
}

static void emit_hadd2_quad(KernelCompiler *kc, Val *d, Val *h0, Val *h1)
{
    uint32_t hrs[4] = { h0->regs[0], h0->regs[0], h1->regs[0], h1->regs[0] };
    int his[4] = { 0, 1, 0, 1 };
    for (int i = 0; i < 4; ++i)
    {
        CodeOp *op = emit_op(kc, OP_HADD2_F32_HALF);
        op->a = d->regs[i]; op->b = hrs[i]; op->flags = his[i];
        op_add_r(&op->reads, hrs[i]); op_add_r(&op->writes, d->regs[i]);
        op->pipe = PIPE_FP32;
    }
}

static Val *eval_bin(KernelCompiler *kc, const char *op, const Skl2Expr *lhs_e, const Skl2Expr *rhs_e, Val *hint)
{
    if (cmp_op_code(op) != 0u)
    {
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        uint32_t pred = eval_cmp_val(kc, eval_expr(kc, lhs_e, NULL), rhs_e, op, 1u);
        Val *one = alloc_val(kc, "u32", 1, NULL);
        CodeOp *m1 = emit_op(kc, OP_MOV_I);
        m1->a = one->regs[0]; m1->imm = 1u; op_add_r(&m1->writes, one->regs[0]);
        CodeOp *s1 = emit_op(kc, OP_SEL_I);
        s1->a = d->regs[0]; s1->b = one->regs[0]; s1->imm = 0u; s1->c = pred;
        op_add_r(&s1->reads, one->regs[0]); op_add_pr(&s1->preads, pred); op_add_r(&s1->writes, d->regs[0]);
        return d;
    }
    if (strcmp(op, "&&") == 0 || strcmp(op, "||") == 0)
    {
        int is_and = strcmp(op, "&&") == 0;
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        if (expr_has_load(rhs_e))
        {
            const char *lbl_short = new_label(kc, "SC_VAL_SHORT");
            const char *lbl_end = new_label(kc, "SC_VAL_END");
            uint32_t bar = 0u; const char *lbl_reconv = NULL;
            begin_bssy(kc, &bar, &lbl_reconv);
            emit_branch_cond(kc, lhs_e, lbl_short, !is_and);
            push_temps(kc);
            uint32_t p2 = eval_cond(kc, rhs_e, 1u);
            Val *one = alloc_val(kc, "u32", 1, NULL);
            CodeOp *m1 = emit_op(kc, OP_MOV_I);
            m1->a = one->regs[0]; m1->imm = 1u; op_add_r(&m1->writes, one->regs[0]);
            CodeOp *s2 = emit_op(kc, OP_SEL_I);
            s2->a = d->regs[0]; s2->b = one->regs[0]; s2->imm = 0u; s2->c = p2;
            op_add_r(&s2->reads, one->regs[0]); op_add_pr(&s2->preads, p2); op_add_r(&s2->writes, d->regs[0]);
            pop_temps(kc, d);
            CodeOp *jmp = emit_op(kc, OP_BRA); jmp->is_branch = 1u; jmp->target_label = lbl_end;
            emit_label(kc, lbl_short);
            CodeOp *sv = emit_op(kc, OP_MOV_I);
            sv->a = d->regs[0]; sv->imm = is_and ? 0u : 1u;
            op_add_r(&sv->writes, d->regs[0]);
            end_bssy(kc, lbl_end, bar, lbl_reconv);
            return d;
        }
        uint32_t p1 = eval_cond(kc, lhs_e, 1u);
        Val *t1 = alloc_val(kc, "u32", 1, NULL);
        Val *one = alloc_val(kc, "u32", 1, NULL);
        CodeOp *m1 = emit_op(kc, OP_MOV_I);
        m1->a = one->regs[0]; m1->imm = 1u; op_add_r(&m1->writes, one->regs[0]);
        CodeOp *s1 = emit_op(kc, OP_SEL_I);
        s1->a = t1->regs[0]; s1->b = one->regs[0]; s1->imm = 0u; s1->c = p1;
        op_add_r(&s1->reads, one->regs[0]); op_add_pr(&s1->preads, p1); op_add_r(&s1->writes, t1->regs[0]);
        uint32_t p2 = eval_cond(kc, rhs_e, 1u);
        Val *t2 = alloc_val(kc, "u32", 1, NULL);
        CodeOp *s2 = emit_op(kc, OP_SEL_I);
        s2->a = t2->regs[0]; s2->b = one->regs[0]; s2->imm = 0u; s2->c = p2;
        op_add_r(&s2->reads, one->regs[0]); op_add_pr(&s2->preads, p2); op_add_r(&s2->writes, t2->regs[0]);
        CodeOp *lp = emit_op(kc, OP_LOP3_R);
        lp->a = d->regs[0]; lp->b = t1->regs[0]; lp->c = t2->regs[0]; lp->d = ISA_RZ; lp->e = is_and ? 0xC0u : 0xFCu;
        op_add_r(&lp->reads, t1->regs[0]); op_add_r(&lp->reads, t2->regs[0]); op_add_r(&lp->writes, d->regs[0]);
        return d;
    }
    Val *lhs = eval_expr(kc, lhs_e, NULL);
    Skl2MetaVal rc;
    int has_rc = skl2_try_eval_meta(kc->a, rhs_e, &kc->consts, &rc) && (rc.kind == META_INT || rc.kind == META_FLOAT);
    if (strcmp(lhs->vtype, "f32") == 0)
    {
        if (has_rc && rc.kind != META_FLOAT)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and integer constant with operator '%s'", op);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        if (strcmp(op, "/") == 0)
        {
            Val *rhs = eval_expr(kc, rhs_e, NULL);
            if (strcmp(rhs->vtype, "f32") != 0)
                skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and %s with operator '/'", rhs->vtype);
            Val *inv = alloc_val(kc, "f32", 1, NULL);
            CodeOp *m = emit_op(kc, OP_MUFU);
            m->a = inv->regs[0]; m->b = rhs->regs[0]; m->c = ISA_MUFU_RCP;
            op_add_r(&m->reads, rhs->regs[0]); op_add_r(&m->writes, inv->regs[0]); m->var_lat = 1u;
            CodeOp *fm = emit_op(kc, OP_FMUL_R);
            fm->a = d->regs[0]; fm->b = lhs->regs[0]; fm->c = inv->regs[0];
            op_add_r(&fm->reads, lhs->regs[0]); op_add_r(&fm->reads, inv->regs[0]); op_add_r(&fm->writes, d->regs[0]);
            return d;
        }
        if (strcmp(op, "+") != 0 && strcmp(op, "-") != 0 && strcmp(op, "*") != 0)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "unsupported f32 op '%s'", op);
        if (has_rc)
        {
            double fv = strcmp(op, "-") == 0 ? -rc.fval : rc.fval;
            CodeOp *co = emit_op(kc, strcmp(op, "*") == 0 ? OP_FMUL_I : OP_FADD_I);
            co->a = d->regs[0]; co->b = lhs->regs[0]; co->fval = fv; co->pipe = PIPE_FP32;
            op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
            return d;
        }
        Val *rhs = eval_expr(kc, rhs_e, NULL);
        if (strcmp(rhs->vtype, "f32") != 0)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and %s with operator '%s'", rhs->vtype, op);
        CodeOp *co = emit_op(kc, strcmp(op, "*") == 0 ? OP_FMUL_R : OP_FADD_R);
        co->a = d->regs[0]; co->b = lhs->regs[0]; co->c = rhs->regs[0];
        if (strcmp(op, "-") == 0) co->flags = 2;
        co->pipe = PIPE_FP32;
        op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->reads, rhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
        return d;
    }
    if (has_rc && rc.kind == META_FLOAT)
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed %s and float constant with operator '%s'", lhs->vtype, op);
    Val *rhs_eval = NULL;
    int rc64 = has_rc && rc.kind == META_INT && (rc.is_u64 || rc.ival > 0xFFFFFFFFll || rc.ival < -0x80000000ll);
    if (strcmp(lhs->vtype, "u64") != 0 && !has_rc)
    {
        rhs_eval = eval_expr(kc, rhs_e, NULL);
        if (strcmp(rhs_eval->vtype, "f32") == 0)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed %s and f32 with operator '%s'", lhs->vtype, op);
    }
    if (strcmp(lhs->vtype, "u64") == 0 || rc64 || (rhs_eval != NULL && strcmp(rhs_eval->vtype, "u64") == 0))
    {
        lhs = as_u64(kc, lhs);
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        if (strcmp(op, "+") == 0 || strcmp(op, "-") == 0)
        {
            Val *rhs = has_rc ? const_u64(kc, rc.ival) : as_u64(kc, rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL));
            if (strcmp(rhs->vtype, "f32") == 0)
                skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed u64 and f32 with operator '%s'", op);
            CodeOp *co = emit_op(kc, OP_IADD64);
            co->a = d->regs[0]; co->b = lhs->regs[0]; co->c = rhs->regs[0];
            co->flags = strcmp(op, "-") == 0 ? 2 : 0;
            op_add_val(&co->reads, lhs); op_add_val(&co->reads, rhs); op_add_val(&co->writes, d);
            co->fixed_lat = 8u; co->pipe = PIPE_INT64;
            return d;
        }
        if (strcmp(op, "&") == 0 || strcmp(op, "|") == 0 || strcmp(op, "^") == 0)
        {
            uint32_t lut = strcmp(op, "&") == 0 ? 0xC0u : (strcmp(op, "|") == 0 ? 0xFCu : 0x3Cu);
            if (has_rc)
            {
                CodeOp *o0 = emit_op(kc, OP_LOP3_I);
                o0->a = d->regs[0]; o0->b = lhs->regs[0]; o0->imm = (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu); o0->c = ISA_RZ; o0->d = lut;
                op_add_r(&o0->reads, lhs->regs[0]); op_add_r(&o0->writes, d->regs[0]);
                CodeOp *o1 = emit_op(kc, OP_LOP3_I);
                o1->a = d->regs[1]; o1->b = lhs->regs[1]; o1->imm = (uint32_t)(((uint64_t)rc.ival >> 32u) & 0xFFFFFFFFu); o1->c = ISA_RZ; o1->d = lut;
                op_add_r(&o1->reads, lhs->regs[1]); op_add_r(&o1->writes, d->regs[1]);
            }
            else
            {
                Val *rhs = as_u64(kc, rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL));
                if (strcmp(rhs->vtype, "f32") == 0)
                    skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed u64 and f32 with operator '%s'", op);
                for (int i = 0; i < 2; ++i)
                {
                    CodeOp *o = emit_op(kc, OP_LOP3_R);
                    o->a = d->regs[i]; o->b = lhs->regs[i]; o->c = rhs->regs[i]; o->d = ISA_RZ; o->e = lut;
                    op_add_r(&o->reads, lhs->regs[i]); op_add_r(&o->reads, rhs->regs[i]); op_add_r(&o->writes, d->regs[i]);
                }
            }
            return d;
        }
        if ((strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) && has_rc)
        {
            int64_t sh = rc.ival;
            if (sh < 0 || sh >= 64) skl2_fail(kc->err, "E_SHIFT_RANGE", kc->file, kc->cur_line, "u64 shift count %" PRId64 " out of range 0..63", sh);
            if (sh == 0) return lhs;
            if (strcmp(op, "<<") == 0)
            {
                return emit_u64_shl_const(kc, lhs, sh, d);
            }
            else
            {
                if (sh >= 32)
                {
                    if (sh == 32)
                    {
                        CodeOp *m = emit_op(kc, OP_MOV_R);
                        m->a = d->regs[0]; m->b = lhs->regs[1]; op_add_r(&m->reads, lhs->regs[1]); op_add_r(&m->writes, d->regs[0]);
                    }
                    else
                    {
                        CodeOp *s = emit_op(kc, OP_SHF_R_I);
                        s->a = d->regs[0]; s->b = (uint32_t)(sh - 32); s->c = lhs->regs[1];
                        op_add_r(&s->reads, lhs->regs[1]); op_add_r(&s->writes, d->regs[0]);
                    }
                    CodeOp *z = emit_op(kc, OP_MOV_I);
                    z->a = d->regs[1]; z->imm = 0u; op_add_r(&z->writes, d->regs[1]);
                }
                else
                {
                    Val *t0 = alloc_val(kc, "u32", 1, NULL);
                    Val *t1 = alloc_val(kc, "u32", 1, NULL);
                    CodeOp *o0 = emit_op(kc, OP_SHF_R_I);
                    o0->a = t0->regs[0]; o0->b = (uint32_t)sh; o0->c = lhs->regs[0];
                    op_add_r(&o0->reads, lhs->regs[0]); op_add_r(&o0->writes, t0->regs[0]);
                    CodeOp *o1 = emit_op(kc, OP_SHF_L_I);
                    o1->a = t1->regs[0]; o1->b = lhs->regs[1]; o1->imm = (uint32_t)(32 - sh); o1->c = ISA_RZ;
                    op_add_r(&o1->reads, lhs->regs[1]); op_add_r(&o1->writes, t1->regs[0]);
                    CodeOp *o2 = emit_op(kc, OP_LOP3_R);
                    o2->a = d->regs[0]; o2->b = t0->regs[0]; o2->c = t1->regs[0]; o2->d = ISA_RZ; o2->e = 0xFCu;
                    op_add_r(&o2->reads, t0->regs[0]); op_add_r(&o2->reads, t1->regs[0]); op_add_r(&o2->writes, d->regs[0]);
                    CodeOp *o3 = emit_op(kc, OP_SHF_R_I);
                    o3->a = d->regs[1]; o3->b = (uint32_t)sh; o3->c = lhs->regs[1];
                    op_add_r(&o3->reads, lhs->regs[1]); op_add_r(&o3->writes, d->regs[1]);
                }
            }
            return d;
        }
        if (strcmp(op, "/") == 0) skl2_fail(kc->err, "E_INT_DIV", kc->file, kc->cur_line, "runtime integer division is not supported on u64");
        skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported u64 op '%s'", op);
    }
    const char *res_t = (strcmp(lhs->vtype, "i32") == 0 || (rhs_eval != NULL && strcmp(rhs_eval->vtype, "i32") == 0)) ? "i32" : "u32";
    Val *d = dst_for(kc, res_t, hint, 0, 1);
    if (strcmp(op, "+") == 0 || strcmp(op, "-") == 0 || strcmp(op, "*") == 0)
    {
        if (has_rc)
        {
            uint32_t im = (uint32_t)((uint64_t)(strcmp(op, "-") == 0 ? -rc.ival : rc.ival) & 0xFFFFFFFFu);
            CodeOp *co = emit_op(kc, strcmp(op, "*") == 0 ? OP_IMAD_I : OP_IADD3_I);
            co->a = d->regs[0]; co->b = lhs->regs[0]; co->imm = im; co->c = ISA_RZ;
            op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
            return d;
        }
        Val *rhs = rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL);
        CodeOp *co = emit_op(kc, strcmp(op, "*") == 0 ? OP_IMAD_R : OP_IADD3_R);
        co->a = d->regs[0]; co->b = lhs->regs[0]; co->c = rhs->regs[0]; co->d = ISA_RZ;
        if (strcmp(op, "-") == 0) co->flags = 2;
        op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->reads, rhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
        return d;
    }
    if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0)
    {
        int sgn = strcmp(op, ">>") == 0 && strcmp(lhs->vtype, "i32") == 0;
        if (has_rc)
        {
            int64_t sh = rc.ival;
            if (sh < 0 || sh >= 32) skl2_fail(kc->err, "E_SHIFT_RANGE", kc->file, kc->cur_line, "32-bit shift count %" PRId64 " out of range 0..31", sh);
            if (sh == 0) return lhs;
            if (strcmp(op, "<<") == 0)
            {
                CodeOp *co = emit_op(kc, OP_SHF_L_I);
                co->a = d->regs[0]; co->b = lhs->regs[0]; co->imm = (uint32_t)sh; co->c = ISA_RZ;
                op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
            }
            else
            {
                CodeOp *co = emit_op(kc, OP_SHF_R_I);
                co->a = d->regs[0]; co->b = (uint32_t)sh; co->c = lhs->regs[0]; co->flags = sgn;
                op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
            }
            return d;
        }
        Val *rhs = rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL);
        if (strcmp(op, "<<") == 0)
        {
            CodeOp *co = emit_op(kc, OP_SHF_L_R);
            co->a = d->regs[0]; co->b = lhs->regs[0]; co->c = rhs->regs[0]; co->d = ISA_RZ;
            op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->reads, rhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
        }
        else
        {
            CodeOp *co = emit_op(kc, OP_SHF_R_R);
            co->a = d->regs[0]; co->b = rhs->regs[0]; co->c = lhs->regs[0]; co->flags = sgn;
            op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->reads, rhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
        }
        return d;
    }
    if (strcmp(op, "&") == 0 || strcmp(op, "|") == 0 || strcmp(op, "^") == 0)
    {
        uint32_t lut = strcmp(op, "&") == 0 ? 0xC0u : (strcmp(op, "|") == 0 ? 0xFCu : 0x3Cu);
        if (has_rc)
        {
            CodeOp *co = emit_op(kc, OP_LOP3_I);
            co->a = d->regs[0]; co->b = lhs->regs[0]; co->imm = (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu); co->c = ISA_RZ; co->d = lut;
            op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
        }
        else
        {
            Val *rhs = rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL);
            CodeOp *co = emit_op(kc, OP_LOP3_R);
            co->a = d->regs[0]; co->b = lhs->regs[0]; co->c = rhs->regs[0]; co->d = ISA_RZ; co->e = lut;
            op_add_r(&co->reads, lhs->regs[0]); op_add_r(&co->reads, rhs->regs[0]); op_add_r(&co->writes, d->regs[0]);
        }
        return d;
    }
    if (strcmp(op, "/") == 0) skl2_fail(kc->err, "E_INT_DIV", kc->file, kc->cur_line, "runtime integer division is not supported; use bit shifts or f32");
    skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported integer op '%s'", op);
    return NULL;
}

static Val *eval_call(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, Val *hint)
{
    check_arity(kc, name, argc);
    if (is_sr_call(name)) return get_sr(kc, name);
    if (strcmp(name, "pdl_wait") == 0 || strcmp(name, "acqbulk") == 0)
    {
        CodeOp *op = emit_op(kc, OP_ACQBULK); op->is_bar = 1u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "pdl_release") == 0 || strcmp(name, "preexit") == 0)
    {
        kc->has_preexit = 1;
        return make_rz_val(kc);
    }
    if (strcmp(name, "membar_sys") == 0 || strcmp(name, "membar_all_sys") == 0 || strcmp(name, "membar_all_gpu") == 0)
    {
        CodeOp *op = emit_op(kc, OP_MEMBAR);
        op->a = strcmp(name, "membar_sys") == 0 ? ISA_MEMBAR_SC_SYS : (strcmp(name, "membar_all_sys") == 0 ? ISA_MEMBAR_ALL_SYS : ISA_MEMBAR_ALL_GPU);
        op->is_bar = 1u; op->min_stall = 6u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "errbar") == 0)
    {
        CodeOp *o1 = emit_op(kc, OP_ERRBAR); o1->is_bar = 1u; o1->min_stall = 6u;
        CodeOp *o2 = emit_op(kc, OP_CGAERRBAR); o2->is_bar = 1u; o2->min_stall = 6u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "cctl_ivall") == 0)
    {
        CodeOp *o = emit_op(kc, OP_CCTL_IVALL); o->is_bar = 1u; o->min_stall = 6u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "stg64_rel_sys") == 0 || strcmp(name, "stg64_rel_gpu") == 0 || strcmp(name, "stg32_rel_sys") == 0)
    {
        int32_t off = 0;
        Val *ptr = eval_addr_offset(kc, args[0], 0, &off);
        Val *val = eval_expr(kc, args[1], NULL);
        int is64 = strncmp(name, "stg64_", sizeof("stg64_") - 1u) == 0;
        if (is64 && val->nregs == 1u) val = as_u64(kc, val);
        int is_sys = strcmp(name + strlen(name) - 4u, "_sys") == 0;
        uint32_t ur = kc->ur_desc;
        rset_clear(&kc->recent_mem_addr);
        rset_add(&kc->recent_mem_addr, ptr->regs[0]);
        rset_add(&kc->recent_mem_addr, ptr->regs[1]);
        CodeOp *mb = emit_op(kc, OP_MEMBAR); mb->a = is_sys ? ISA_MEMBAR_ALL_SYS : ISA_MEMBAR_ALL_GPU; mb->is_bar = 1u; mb->min_stall = 6u;
        CodeOp *eb = emit_op(kc, OP_ERRBAR); eb->is_bar = 1u; eb->min_stall = 6u;
        CodeOp *cb = emit_op(kc, OP_CGAERRBAR); cb->is_bar = 1u; cb->min_stall = 6u;
        CodeOp *st = emit_op(kc, OP_STG);
        st->a = ptr->regs[0]; st->b = val->regs[0]; st->c = ur;
        st->d = is64 ? ISA_STG_W_64 : ISA_STG_W_32;
        st->e = is_sys ? ISA_STG_CACHE_STRONG_SYS : ISA_STG_CACHE_STRONG_GPU;
        st->offset = off;
        op_add_r(&st->reads, ptr->regs[0]); op_add_r(&st->reads, ptr->regs[1]); op_add_val(&st->reads, val);
        op_add_r(&st->mem_addr_reads, ptr->regs[0]); op_add_r(&st->mem_addr_reads, ptr->regs[1]); op_add_val(&st->mem_addr_reads, val);
        op_add_ur(&st->ureads, ur); op_add_ur(&st->ureads, ur + 1u);
        st->is_store = 1u; st->is_bar = 1u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "globaltimer_u64") == 0)
    {
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_CS2R_GT);
        op->a = d->regs[0]; op_add_val(&op->writes, d); op->fixed_lat = 15u;
        return d;
    }
    if (strcmp(name, "atomg_add_u64") == 0 || strcmp(name, "atomg_max_u64") == 0)
    {
        Val *ptr = eval_expr(kc, args[0], NULL);
        Val *val = as_u64(kc, eval_expr(kc, args[1], NULL));
        uint32_t ur = kc->ur_desc;
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        uint32_t ob = strcmp(name, "atomg_add_u64") == 0 ? ISA_ATOMG_ADD_64_GPU : ISA_ATOMG_MAX_64_GPU;
        rset_clear(&kc->recent_mem_addr);
        op_add_val(&kc->recent_mem_addr, ptr); op_add_val(&kc->recent_mem_addr, val);
        CodeOp *op = emit_op(kc, OP_ATOMG_U32);
        op->a = d->regs[0]; op->b = ptr->regs[0]; op->c = val->regs[0]; op->d = ur; op->e = ob;
        op_add_val(&op->reads, ptr); op_add_val(&op->reads, val);
        op_add_val(&op->mem_addr_reads, ptr); op_add_val(&op->mem_addr_reads, val);
        op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
        op_add_val(&op->writes, d);
        op->var_lat = 1u; op->is_store = 1u;
        return d;
    }
    if (strcmp(name, "atomg_cas_u64") == 0)
    {
        int32_t off = 0;
        Val *ptr = eval_addr_offset(kc, args[0], 0, &off);
        Val *cmpv = as_u64(kc, eval_expr(kc, args[1], NULL));
        Val *val = as_u64(kc, eval_expr(kc, args[2], NULL));
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        rset_clear(&kc->recent_mem_addr);
        op_add_val(&kc->recent_mem_addr, ptr); op_add_val(&kc->recent_mem_addr, cmpv); op_add_val(&kc->recent_mem_addr, val);
        CodeOp *op = emit_op(kc, OP_ATOMG_CAS_U64);
        op->a = d->regs[0]; op->b = ptr->regs[0]; op->c = cmpv->regs[0]; op->d = val->regs[0]; op->offset = off;
        op_add_val(&op->reads, ptr); op_add_val(&op->reads, cmpv); op_add_val(&op->reads, val);
        op_add_val(&op->mem_addr_reads, ptr); op_add_val(&op->mem_addr_reads, cmpv); op_add_val(&op->mem_addr_reads, val);
        op_add_val(&op->writes, d);
        op->var_lat = 1u; op->is_store = 1u;
        return d;
    }
    if (strcmp(name, "ballot") == 0)
    {
        uint32_t pred = eval_cond(kc, args[0], 2u);
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        CodeOp *ws = emit_op(kc, OP_WARPSYNC_ALL); ws->is_bar = 1u;
        CodeOp *vt = emit_op(kc, OP_VOTE_ANY);
        vt->a = d->regs[0]; vt->b = pred; op_add_pr(&vt->preads, pred); op_add_r(&vt->writes, d->regs[0]); vt->fixed_lat = 13u;
        return d;
    }
    if (strcmp(name, "popc") == 0 || strcmp(name, "brev") == 0 || strcmp(name, "ctz") == 0 || strcmp(name, "bswap32") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        if (strcmp(name, "popc") == 0)
        {
            CodeOp *op = emit_op(kc, OP_POPC); op->a = d->regs[0]; op->b = a->regs[0];
            op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]); op->var_lat = 1u;
        }
        else if (strcmp(name, "brev") == 0)
        {
            CodeOp *op = emit_op(kc, OP_BREV); op->a = d->regs[0]; op->b = a->regs[0];
            op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]); op->var_lat = 1u;
        }
        else if (strcmp(name, "ctz") == 0)
        {
            Val *tmp = alloc_val(kc, "u32", 1, NULL);
            CodeOp *o1 = emit_op(kc, OP_BREV); o1->a = tmp->regs[0]; o1->b = a->regs[0];
            op_add_r(&o1->reads, a->regs[0]); op_add_r(&o1->writes, tmp->regs[0]); o1->var_lat = 1u;
            CodeOp *o2 = emit_op(kc, OP_FLO_U32_SH); o2->a = d->regs[0]; o2->b = tmp->regs[0];
            op_add_r(&o2->reads, tmp->regs[0]); op_add_r(&o2->writes, d->regs[0]); o2->var_lat = 1u;
        }
        else
        {
            CodeOp *op = emit_op(kc, OP_PRMT_I); op->a = d->regs[0]; op->b = a->regs[0]; op->imm = 0x0123u; op->c = ISA_RZ;
            op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]);
        }
        return d;
    }
    if (strcmp(name, "bswap64") == 0)
    {
        Val *a = as_u64(kc, eval_expr(kc, args[0], NULL));
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        Val *t0 = alloc_val(kc, "u32", 1, NULL);
        CodeOp *o0 = emit_op(kc, OP_PRMT_I); o0->a = t0->regs[0]; o0->b = a->regs[1]; o0->imm = 0x0123u; o0->c = ISA_RZ;
        op_add_r(&o0->reads, a->regs[1]); op_add_r(&o0->writes, t0->regs[0]);
        CodeOp *o1 = emit_op(kc, OP_PRMT_I); o1->a = d->regs[1]; o1->b = a->regs[0]; o1->imm = 0x0123u; o1->c = ISA_RZ;
        op_add_r(&o1->reads, a->regs[0]); op_add_r(&o1->writes, d->regs[1]);
        CodeOp *o2 = emit_op(kc, OP_MOV_R); o2->a = d->regs[0]; o2->b = t0->regs[0];
        op_add_r(&o2->reads, t0->regs[0]); op_add_r(&o2->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "nanosleep") == 0)
    {
        int64_t ns = const_int(kc, args[0], "nanosleep duration");
        CodeOp *op = emit_op(kc, OP_NANOSLEEP); op->imm = (uint32_t)ns; op->is_bar = 1u; op->min_stall = 5u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "u64_pack") == 0)
    {
        Val *lo = eval_expr(kc, args[0], NULL);
        Val *hi = eval_expr(kc, args[1], NULL);
        uint8_t sr[2] = { lo->regs[0], hi->regs[0] };
        return emit_pack(kc, "u64", sr, 2u, hint);
    }
    if (strcmp(name, "u64_lo") == 0 || strcmp(name, "u64_hi") == 0)
    {
        Val *v = as_u64(kc, eval_expr(kc, args[0], NULL));
        Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
        r->vtype = "u32"; r->nregs = 1u; r->regs[0] = v->regs[strcmp(name, "u64_lo") == 0 ? 0 : 1];
        return r;
    }
    if (strcmp(name, "u32_to_u64") == 0)
        return as_u64(kc, eval_expr(kc, args[0], NULL));
    if (strcmp(name, "mul_wide_u32") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Skl2MetaVal bc;
        int has_bc = skl2_try_eval_meta(kc->a, args[1], &kc->consts, &bc) && bc.kind == META_INT;
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        if (has_bc)
        {
            CodeOp *op = emit_op(kc, OP_IMAD_WIDE_I);
            op->a = d->regs[0]; op->b = a->regs[0]; op->imm = (uint32_t)((uint64_t)bc.ival & 0xFFFFFFFFu); op->c = ISA_RZ;
            op_add_r(&op->reads, a->regs[0]); op_add_val(&op->writes, d);
            op->fixed_lat = 8u; op->pipe = PIPE_INT64;
        }
        else
        {
            Val *b = eval_expr(kc, args[1], NULL);
            CodeOp *op = emit_op(kc, OP_IMAD_WIDE_R);
            op->a = d->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->d = ISA_RZ;
            op_add_r(&op->reads, a->regs[0]); op_add_r(&op->reads, b->regs[0]); op_add_val(&op->writes, d);
            op->fixed_lat = 8u; op->pipe = PIPE_INT64;
        }
        return d;
    }
    if (strcmp(name, "shfl_idx_u64") == 0)
    {
        Val *v = as_u64(kc, eval_expr(kc, args[0], NULL));
        Skl2MetaVal lc;
        int is_zero = skl2_try_eval_meta(kc->a, args[1], &kc->consts, &lc) && lc.kind == META_INT && lc.ival == 0;
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        if (is_zero)
        {
            CodeOp *ws = emit_op(kc, OP_WARPSYNC_ALL); ws->is_bar = 1u;
            for (int i = 0; i < 2; ++i)
            {
                CodeOp *op = emit_op(kc, OP_SHFL_IDX);
                op->a = d->regs[i]; op->b = v->regs[i]; op->c = ISA_RZ;
                op_add_r(&op->reads, v->regs[i]); op_add_r(&op->writes, d->regs[i]); op->var_lat = 1u;
            }
        }
        else
        {
            Val *lv = eval_expr(kc, args[1], NULL);
            CodeOp *ws = emit_op(kc, OP_WARPSYNC_ALL); ws->is_bar = 1u;
            for (int i = 0; i < 2; ++i)
            {
                CodeOp *op = emit_op(kc, OP_SHFL_IDX);
                op->a = d->regs[i]; op->b = v->regs[i]; op->c = lv->regs[0];
                op_add_r(&op->reads, v->regs[i]); op_add_r(&op->reads, lv->regs[0]); op_add_r(&op->writes, d->regs[i]); op->var_lat = 1u;
            }
        }
        return d;
    }
    if (strcmp(name, "shfl_xor_u64") == 0)
    {
        Val *v = as_u64(kc, eval_expr(kc, args[0], NULL));
        uint32_t mask = (uint32_t)const_int(kc, args[1], "shfl_xor_u64 mask");
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        CodeOp *ws = emit_op(kc, OP_WARPSYNC_ALL); ws->is_bar = 1u;
        for (int i = 0; i < 2; ++i)
        {
            CodeOp *op = emit_op(kc, OP_SHFL_BFLY);
            op->a = d->regs[i]; op->b = v->regs[i]; op->c = mask;
            op_add_r(&op->reads, v->regs[i]); op_add_r(&op->writes, d->regs[i]); op->var_lat = 1u;
        }
        return d;
    }
    if (strcmp(name, "membar_gpu") == 0)
    {
        CodeOp *o1 = emit_op(kc, OP_MEMBAR); o1->a = ISA_MEMBAR_SC_GPU; o1->is_bar = 1u; o1->min_stall = 6u;
        CodeOp *o2 = emit_op(kc, OP_CCTL_IVALL); o2->is_bar = 1u; o2->min_stall = 6u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "atomg_add_u32") == 0 || strcmp(name, "atomg_max_u32") == 0 || strcmp(name, "atomg_exch_u32") == 0)
    {
        Val *ptr = eval_expr(kc, args[0], NULL);
        Val *val = eval_expr(kc, args[1], NULL);
        uint32_t ur = kc->ur_desc;
        Val *d = dst_for(kc, "u32", hint, 0, 0);
        uint32_t ob = strcmp(name, "atomg_add_u32") == 0 ? ISA_ATOMG_ADD_GPU : (strcmp(name, "atomg_max_u32") == 0 ? ISA_ATOMG_MAX_GPU : ISA_ATOMG_EXCH_GPU);
        rset_clear(&kc->recent_mem_addr);
        rset_add(&kc->recent_mem_addr, ptr->regs[0]); rset_add(&kc->recent_mem_addr, ptr->regs[1]); rset_add(&kc->recent_mem_addr, val->regs[0]);
        CodeOp *op = emit_op(kc, OP_ATOMG_U32);
        op->a = d->regs[0]; op->b = ptr->regs[0]; op->c = val->regs[0]; op->d = ur; op->e = ob;
        op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]); op_add_r(&op->reads, val->regs[0]);
        op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]); op_add_r(&op->mem_addr_reads, val->regs[0]);
        op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
        op_add_r(&op->writes, d->regs[0]);
        op->var_lat = 1u; op->is_store = 1u;
        return d;
    }
    if (strcmp(name, "ldgsts128") == 0)
    {
        SmemEntry *se = smem_lookup(kc, args[0]);
        Skl2MetaVal ic;
        int has_ic = skl2_try_eval_meta(kc->a, args[1], &kc->consts, &ic) && ic.kind == META_INT;
        int32_t goff = 0;
        Val *ptr = eval_addr_offset(kc, args[2], 0, &goff);
        uint32_t ur = kc->ur_desc;
        Val *rsm = alloc_val(kc, "u32", 1, NULL);
        if (has_ic)
        {
            CodeOp *mo = emit_op(kc, OP_MOV_I);
            mo->a = rsm->regs[0]; mo->imm = (uint32_t)((int64_t)se->offset + ic.ival * (int64_t)se->elem_bytes);
            op_add_r(&mo->writes, rsm->regs[0]);
        }
        else
        {
            Val *idx_v = eval_expr(kc, args[1], NULL);
            CodeOp *mo = emit_op(kc, OP_IMAD_I);
            mo->a = rsm->regs[0]; mo->b = idx_v->regs[0]; mo->imm = se->elem_bytes; mo->c = ISA_RZ;
            op_add_r(&mo->reads, idx_v->regs[0]); op_add_r(&mo->writes, rsm->regs[0]);
            if (se->offset != 0u)
            {
                CodeOp *ao = emit_op(kc, OP_IADD3_I);
                ao->a = rsm->regs[0]; ao->b = rsm->regs[0]; ao->imm = se->offset; ao->c = ISA_RZ;
                op_add_r(&ao->reads, rsm->regs[0]); op_add_r(&ao->writes, rsm->regs[0]);
            }
        }
        rset_clear(&kc->recent_mem_addr);
        rset_add(&kc->recent_mem_addr, ptr->regs[0]); rset_add(&kc->recent_mem_addr, ptr->regs[1]); rset_add(&kc->recent_mem_addr, rsm->regs[0]);
        CodeOp *op = emit_op(kc, OP_LDGSTS128);
        op->a = rsm->regs[0]; op->b = ptr->regs[0]; op->c = ur; op->d = ISA_PT; op->offset = goff;
        op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]); op_add_r(&op->reads, rsm->regs[0]);
        op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]); op_add_r(&op->mem_addr_reads, rsm->regs[0]);
        op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
        op->is_store = 1u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "ldgsts128_z") == 0 || strcmp(name, "ldgsts128_addr") == 0)
    {
        Val *rsm = eval_expr(kc, args[0], NULL);
        int32_t goff = 0;
        Val *ptr = eval_addr_offset(kc, args[1], 0, &goff);
        uint32_t ur = kc->ur_desc;
        uint32_t zp = ISA_PT;
        if (strcmp(name, "ldgsts128_z") == 0)
        {
            Skl2MetaVal zc;
            if (!(skl2_try_eval_meta(kc->a, args[2], &kc->consts, &zc) && zc.kind == META_INT && zc.ival == 1))
            {
                zp = eval_cond(kc, args[2], 1u + (kc->zpred & 3u));
                kc->zpred++;
            }
        }
        rset_clear(&kc->recent_mem_addr);
        rset_add(&kc->recent_mem_addr, ptr->regs[0]); rset_add(&kc->recent_mem_addr, ptr->regs[1]); rset_add(&kc->recent_mem_addr, rsm->regs[0]);
        CodeOp *op = emit_op(kc, OP_LDGSTS128);
        op->a = rsm->regs[0]; op->b = ptr->regs[0]; op->c = ur; op->d = zp; op->offset = goff;
        op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]); op_add_r(&op->reads, rsm->regs[0]);
        op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]); op_add_r(&op->mem_addr_reads, rsm->regs[0]);
        op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
        if (zp != ISA_PT) op_add_pr(&op->preads, zp);
        op->is_store = 1u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "ldgsts32") == 0)
    {
        Val *rsm = eval_expr(kc, args[0], NULL);
        int32_t goff = 0;
        Val *ptr = eval_addr_offset(kc, args[1], 0, &goff);
        uint32_t ur = kc->ur_desc;
        rset_clear(&kc->recent_mem_addr);
        rset_add(&kc->recent_mem_addr, ptr->regs[0]); rset_add(&kc->recent_mem_addr, ptr->regs[1]); rset_add(&kc->recent_mem_addr, rsm->regs[0]);
        CodeOp *op = emit_op(kc, OP_LDGSTS32);
        op->a = rsm->regs[0]; op->b = ptr->regs[0]; op->c = ur; op->d = ISA_PT; op->offset = goff;
        op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]); op_add_r(&op->reads, rsm->regs[0]);
        op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]); op_add_r(&op->mem_addr_reads, rsm->regs[0]);
        op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u);
        op->is_store = 1u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "ldsm_x4") == 0 || strcmp(name, "ldsm_x4_t") == 0)
    {
        Val *ra = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "u32x4", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_LDSM_X4);
        op->a = d->regs[0]; op->b = ra->regs[0]; op->flags = strcmp(name, "ldsm_x4_t") == 0 ? 1 : 0;
        op_add_r(&op->reads, ra->regs[0]); op_add_r(&op->mem_addr_reads, ra->regs[0]); op_add_val(&op->writes, d);
        op->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "ldsm_x2") == 0)
    {
        Val *ra = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "u32x2", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_LDSM_X2);
        op->a = d->regs[0]; op->b = ra->regs[0];
        op_add_r(&op->reads, ra->regs[0]); op_add_r(&op->mem_addr_reads, ra->regs[0]); op_add_val(&op->writes, d);
        op->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "lds32_addr") == 0 || strcmp(name, "lds8_addr") == 0 || strcmp(name, "lds128_addr") == 0)
    {
        Val *ra = eval_expr(kc, args[0], NULL);
        int is128 = strcmp(name, "lds128_addr") == 0;
        Val *d = dst_for(kc, is128 ? "u32x4" : "u32", hint, !is128, 0);
        uint32_t wb = strcmp(name, "lds8_addr") == 0 ? 0x08000000u : (is128 ? 0x08000C00u : 0x08000800u);
        CodeOp *op = emit_op(kc, OP_LDS_W);
        op->a = d->regs[0]; op->b = ra->regs[0]; op->c = ISA_URZ; op->d = wb; op->offset = 0;
        op_add_r(&op->reads, ra->regs[0]); op_add_r(&op->mem_addr_reads, ra->regs[0]); op_add_val(&op->writes, d);
        op->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "prmt_i") == 0)
    {
        Val *lo_v = eval_expr(kc, args[0], NULL);
        Val *hi_v = eval_expr(kc, args[1], NULL);
        uint32_t sel = (uint32_t)(const_int(kc, args[2], "prmt_i selector") & 0xFFFF);
        Val *d = dst_for(kc, "u32", hint, 1, 0);
        CodeOp *op = emit_op(kc, OP_PRMT_I);
        op->a = d->regs[0]; op->b = lo_v->regs[0]; op->imm = sel; op->c = hi_v->regs[0];
        op_add_r(&op->reads, lo_v->regs[0]); op_add_r(&op->reads, hi_v->regs[0]); op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "ldgdepbar") == 0)
    {
        CodeOp *op = emit_op(kc, OP_LDGDEPBAR); op->is_bar = 1u; op->forced_wr = 0;
        return make_rz_val(kc);
    }
    if (strcmp(name, "depbar_le") == 0)
    {
        uint32_t cnt = (uint32_t)const_int(kc, args[0], "depbar_le count");
        CodeOp *op = emit_op(kc, OP_DEPBAR_LE); op->a = cnt; op->is_bar = 1u; op->min_stall = 7u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "hmma16816_bf16") == 0 || strcmp(name, "hmma1688_tf32") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *b = eval_expr(kc, args[1], NULL);
        Val *c = eval_expr(kc, args[2], NULL);
        Val *d = dst_for(kc, "f32x4", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_HMMA);
        op->a = d->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->d = c->regs[0];
        op->flags = strcmp(name, "hmma1688_tf32") == 0 ? 1 : 0;
        op_add_val(&op->reads, a); op_add_val(&op->reads, b); op_add_val(&op->reads, c);
        op_add_val(&op->writes, d);
        op->fixed_lat = 28u; op->pipe = PIPE_MMA;
        return d;
    }
    if (strcmp(name, "qmma_mxf8_e4m3") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0 || strcmp(name, "omma_mxf4") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *b = eval_expr(kc, args[1], NULL);
        Skl2MetaVal cmv;
        int c_zero = skl2_try_eval_meta(kc->a, args[2], &kc->consts, &cmv) && cmv.kind == META_INT && cmv.ival == 0;
        Val *c = c_zero ? NULL : eval_expr(kc, args[2], NULL);
        Val *sa = eval_expr(kc, args[3], NULL);
        Val *sb = eval_expr(kc, args[4], NULL);
        int64_t ba = argc > 5u ? const_int(kc, args[5], "mma ba") : 0;
        int64_t bb = argc > 6u ? const_int(kc, args[6], "mma bb") : 0;
        uint32_t sel_imm = (uint32_t)(((bb & 3) << 3) | (ba & 3));
        uint32_t ur_s = ISA_URZ;
        if (sel_imm != 0u)
        {
            ur_s = kc->ur_mma_sel;
            CodeOp *um = emit_op(kc, OP_UMOV_I);
            um->a = ur_s; um->imm = sel_imm; op_add_ur(&um->uwrites, ur_s); um->fixed_lat = 6u;
        }
        Val *d = dst_for(kc, "f32x4", hint, 0, 0);
        CodeOp *op = emit_op(kc, strcmp(name, "omma_mxf4") == 0 ? OP_OMMA_SF : OP_QMMA_SF);
        op->a = d->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->d = c == NULL ? ISA_RZ : c->regs[0];
        op->e = sa->regs[0]; op->f = sb->regs[0]; op->imm = ur_s;
        op->flags = strcmp(name, "qmma_mxf8_e2m1") == 0 ? 1 : 0;
        op_add_val(&op->reads, a); op_add_val(&op->reads, b);
        if (c != NULL) op_add_val(&op->reads, c);
        op_add_r(&op->reads, sa->regs[0]); op_add_r(&op->reads, sb->regs[0]);
        if (ur_s != ISA_URZ) op_add_ur(&op->ureads, ur_s);
        op_add_val(&op->writes, d);
        op->fixed_lat = 28u; op->pipe = PIPE_MMA;
        return d;
    }
    if (strcmp(name, "cluster_sync") == 0)
    {
        CodeOp *o0 = emit_op(kc, OP_WARPSYNC_ALL); o0->is_bar = 1u;
        CodeOp *o1 = emit_op(kc, OP_MEMBAR); o1->a = ISA_MEMBAR_ALL_GPU; o1->is_bar = 1u; o1->min_stall = 6u;
        CodeOp *o2 = emit_op(kc, OP_ERRBAR); o2->is_bar = 1u; o2->min_stall = 6u;
        CodeOp *o3 = emit_op(kc, OP_CGAERRBAR); o3->is_bar = 1u; o3->min_stall = 6u;
        CodeOp *o4 = emit_op(kc, OP_UCGABAR_ARV); o4->is_bar = 1u; o4->min_stall = 6u;
        CodeOp *o5 = emit_op(kc, OP_UCGABAR_WAIT); o5->is_bar = 1u; o5->min_stall = 6u;
        CodeOp *o6 = emit_op(kc, OP_CCTL_IVALL); o6->is_bar = 1u; o6->min_stall = 6u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "cluster_lds32") == 0)
    {
        SmemEntry *se = smem_lookup(kc, args[0]);
        Val *rk = eval_expr(kc, args[1], NULL);
        Val *idx_v = eval_expr(kc, args[2], NULL);
        Val *addr = alloc_val(kc, "u64", 1, NULL);
        Val *r_off = alloc_val(kc, "u32", 1, NULL);
        Val *d = dst_for(kc, se->vtype, hint, 1, 0);
        uint32_t ur = kc->ur_desc, ur_sw = 7u;
        CodeOp *o0 = emit_op(kc, OP_IMAD_I); o0->a = r_off->regs[0]; o0->b = idx_v->regs[0]; o0->imm = se->elem_bytes; o0->c = ISA_RZ;
        op_add_r(&o0->reads, idx_v->regs[0]); op_add_r(&o0->writes, r_off->regs[0]);
        CodeOp *o1 = emit_op(kc, OP_IADD3_I); o1->a = r_off->regs[0]; o1->b = r_off->regs[0]; o1->imm = se->offset; o1->c = ISA_RZ;
        op_add_r(&o1->reads, r_off->regs[0]); op_add_r(&o1->writes, r_off->regs[0]);
        CodeOp *o2 = emit_op(kc, OP_SHF_L_I); o2->a = addr->regs[0]; o2->b = rk->regs[0]; o2->imm = 24u; o2->c = ISA_RZ;
        op_add_r(&o2->reads, rk->regs[0]); op_add_r(&o2->writes, addr->regs[0]);
        CodeOp *o3 = emit_op(kc, OP_IADD3_R); o3->a = addr->regs[0]; o3->b = addr->regs[0]; o3->c = r_off->regs[0]; o3->d = ISA_RZ;
        op_add_r(&o3->reads, addr->regs[0]); op_add_r(&o3->reads, r_off->regs[0]); op_add_r(&o3->writes, addr->regs[0]);
        CodeOp *o4 = emit_op(kc, OP_S2UR); o4->a = ur_sw; o4->b = ISA_SR_SWINHI; op_add_ur(&o4->uwrites, ur_sw); o4->var_lat = 1u;
        CodeOp *o5 = emit_op(kc, OP_MOV_U); o5->a = addr->regs[1]; o5->b = ur_sw; op_add_ur(&o5->ureads, ur_sw); op_add_r(&o5->writes, addr->regs[1]);
        rset_clear(&kc->recent_mem_addr);
        rset_add(&kc->recent_mem_addr, addr->regs[0]); rset_add(&kc->recent_mem_addr, addr->regs[1]);
        CodeOp *o6 = emit_op(kc, OP_LD_GEN32); o6->a = d->regs[0]; o6->b = addr->regs[0]; o6->c = ur;
        op_add_r(&o6->reads, addr->regs[0]); op_add_r(&o6->reads, addr->regs[1]);
        op_add_r(&o6->mem_addr_reads, addr->regs[0]); op_add_r(&o6->mem_addr_reads, addr->regs[1]);
        op_add_ur(&o6->ureads, ur); op_add_ur(&o6->ureads, ur + 1u);
        op_add_val(&o6->writes, d); o6->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "barrier") == 0)
    {
        if (kc->barriers < 1u) kc->barriers = 1u;
        CodeOp *o0 = emit_op(kc, OP_WARPSYNC_ALL); o0->is_bar = 1u;
        CodeOp *o1 = emit_op(kc, OP_BAR_SYNC); o1->a = 0u; o1->is_bar = 1u;
        CodeOp *o2 = emit_op(kc, OP_NOP); o2->is_bar = 1u; o2->min_stall = 1u; o2->yield_flag = 1u;
        return make_rz_val(kc);
    }
    if (strcmp(name, "prefetch_l2") == 0) return make_rz_val(kc);
    if (strcmp(name, "ptr_add") == 0)
    {
        Val *base = as_u64(kc, eval_expr(kc, args[0], NULL));
        Skl2MetaVal ic, sc;
        int has_ic = skl2_try_eval_meta(kc->a, args[1], &kc->consts, &ic) && ic.kind == META_INT;
        int has_sc = skl2_try_eval_meta(kc->a, args[2], &kc->consts, &sc) && sc.kind == META_INT;
        if (has_ic && has_sc)
        {
            int64_t bo = ic.ival * sc.ival;
            if (bo == 0) return base;
            Val *d = (hint != NULL && strcmp(hint->vtype, "u64") == 0) ? hint : alloc_val(kc, "u64", 1, &kc->recent_mem_addr);
            if (bo < 0 || bo > 0xFFFFFFFFll)
            {
                Val *off64 = const_u64(kc, bo);
                CodeOp *op = emit_op(kc, OP_IADD64);
                op->a = d->regs[0]; op->b = base->regs[0]; op->c = off64->regs[0];
                op_add_val(&op->reads, base); op_add_val(&op->reads, off64); op_add_val(&op->writes, d);
                op->fixed_lat = 8u; op->pipe = PIPE_INT64;
                return d;
            }
            Val *tmp = alloc_val(kc, "u32", 1, NULL);
            CodeOp *mo = emit_op(kc, OP_MOV_I);
            mo->a = tmp->regs[0]; mo->imm = (uint32_t)bo; op_add_r(&mo->writes, tmp->regs[0]);
            CodeOp *wo = emit_op(kc, OP_IMAD_WIDE_I);
            wo->a = d->regs[0]; wo->b = tmp->regs[0]; wo->imm = 1u; wo->c = base->regs[0];
            op_add_r(&wo->reads, tmp->regs[0]); op_add_val(&wo->reads, base); op_add_val(&wo->writes, d);
            wo->fixed_lat = 8u; wo->pipe = PIPE_INT64;
            return d;
        }
        Val *idx_v = eval_expr(kc, args[1], NULL);
        Val *str_v = has_sc ? NULL : eval_expr(kc, args[2], NULL);
        if (has_sc && sc.ival == 0) return base;
        Val *d = (hint != NULL && strcmp(hint->vtype, "u64") == 0) ? hint : alloc_val(kc, "u64", 1, &kc->recent_mem_addr);
        int str_c_wide = has_sc && (sc.is_u64 || sc.ival < 0 || sc.ival > 0xFFFFFFFFll);
        if (strcmp(idx_v->vtype, "u64") == 0 || (str_v != NULL && strcmp(str_v->vtype, "u64") == 0) || str_c_wide)
        {
            Val *idx64 = as_u64(kc, idx_v);
            Val *prod = NULL;
            if (has_sc && sc.ival == 1)
            {
                prod = idx64;
            }
            else if (has_sc && sc.ival > 0 && ((uint64_t)sc.ival & ((uint64_t)sc.ival - 1ull)) == 0ull)
            {
                int64_t sh = 0;
                uint64_t tmp_s = (uint64_t)sc.ival;
                while (tmp_s > 1ull) { tmp_s >>= 1u; sh++; }
                if (sh >= 64) return base;
                prod = emit_u64_shl_const(kc, idx64, sh, NULL);
            }
            else
            {
                prod = alloc_val(kc, "u64", 1, NULL);
                if (has_sc)
                {
                    uint32_t blo = (uint32_t)((uint64_t)sc.ival & 0xFFFFFFFFu);
                    uint32_t bhi = (uint32_t)(((uint64_t)sc.ival >> 32u) & 0xFFFFFFFFu);
                    CodeOp *wo = emit_op(kc, OP_IMAD_WIDE_I);
                    wo->a = prod->regs[0]; wo->b = idx64->regs[0]; wo->imm = blo; wo->c = ISA_RZ;
                    op_add_r(&wo->reads, idx64->regs[0]); op_add_val(&wo->writes, prod);
                    wo->fixed_lat = 8u; wo->pipe = PIPE_INT64;
                    CodeOp *hi1 = emit_op(kc, OP_IMAD_I);
                    hi1->a = prod->regs[1]; hi1->b = idx64->regs[1]; hi1->imm = blo; hi1->c = prod->regs[1];
                    op_add_r(&hi1->reads, idx64->regs[1]); op_add_r(&hi1->reads, prod->regs[1]); op_add_r(&hi1->writes, prod->regs[1]);
                    if (bhi != 0u)
                    {
                        CodeOp *hi2 = emit_op(kc, OP_IMAD_I);
                        hi2->a = prod->regs[1]; hi2->b = idx64->regs[0]; hi2->imm = bhi; hi2->c = prod->regs[1];
                        op_add_r(&hi2->reads, idx64->regs[0]); op_add_r(&hi2->reads, prod->regs[1]); op_add_r(&hi2->writes, prod->regs[1]);
                    }
                }
                else
                {
                    Val *str64 = as_u64(kc, str_v);
                    CodeOp *wo = emit_op(kc, OP_IMAD_WIDE_R);
                    wo->a = prod->regs[0]; wo->b = idx64->regs[0]; wo->c = str64->regs[0]; wo->d = ISA_RZ;
                    op_add_r(&wo->reads, idx64->regs[0]); op_add_r(&wo->reads, str64->regs[0]); op_add_val(&wo->writes, prod);
                    wo->fixed_lat = 8u; wo->pipe = PIPE_INT64;
                    CodeOp *hi1 = emit_op(kc, OP_IMAD_R);
                    hi1->a = prod->regs[1]; hi1->b = idx64->regs[1]; hi1->c = str64->regs[0]; hi1->d = prod->regs[1];
                    op_add_r(&hi1->reads, idx64->regs[1]); op_add_r(&hi1->reads, str64->regs[0]); op_add_r(&hi1->reads, prod->regs[1]); op_add_r(&hi1->writes, prod->regs[1]);
                    if (strcmp(str_v->vtype, "u64") == 0)
                    {
                        CodeOp *hi2 = emit_op(kc, OP_IMAD_R);
                        hi2->a = prod->regs[1]; hi2->b = idx64->regs[0]; hi2->c = str64->regs[1]; hi2->d = prod->regs[1];
                        op_add_r(&hi2->reads, idx64->regs[0]); op_add_r(&hi2->reads, str64->regs[1]); op_add_r(&hi2->reads, prod->regs[1]); op_add_r(&hi2->writes, prod->regs[1]);
                    }
                }
            }
            CodeOp *add = emit_op(kc, OP_IADD64);
            add->a = d->regs[0]; add->b = base->regs[0]; add->c = prod->regs[0];
            op_add_val(&add->reads, base); op_add_val(&add->reads, prod); op_add_val(&add->writes, d);
            add->fixed_lat = 8u; add->pipe = PIPE_INT64;
            return d;
        }
        if (has_sc)
        {
            CodeOp *wo = emit_op(kc, OP_IMAD_WIDE_I);
            wo->a = d->regs[0]; wo->b = idx_v->regs[0]; wo->imm = (uint32_t)sc.ival; wo->c = base->regs[0];
            op_add_r(&wo->reads, idx_v->regs[0]); op_add_val(&wo->reads, base); op_add_val(&wo->writes, d);
            wo->fixed_lat = 8u; wo->pipe = PIPE_INT64;
            return d;
        }
        CodeOp *wo = emit_op(kc, OP_IMAD_WIDE_R);
        wo->a = d->regs[0]; wo->b = idx_v->regs[0]; wo->c = str_v->regs[0]; wo->d = base->regs[0];
        op_add_r(&wo->reads, idx_v->regs[0]); op_add_r(&wo->reads, str_v->regs[0]); op_add_val(&wo->reads, base); op_add_val(&wo->writes, d);
        wo->fixed_lat = 8u; wo->pipe = PIPE_INT64;
        return d;
    }
    const LoadSpec *ls = find_load_spec(name);
    if (ls != NULL)
    {
        Val *d = (hint != NULL && hint->nregs == type_regs(ls->vtype)) ? hint : alloc_val(kc, ls->vtype, 1, NULL);
        emit_load_call(kc, name, args, d, -1, 0u);
        return d;
    }
    if (is_store_intrinsic(name))
    {
        emit_store(kc, name, args, argc, ISA_PT);
        return make_rz_val(kc);
    }
    if (strcmp(name, "param_u32") == 0 || strcmp(name, "param_f32") == 0 || strcmp(name, "param_u64") == 0)
    {
        if (args[0]->kind != EXPR_IDENT || !skl2_map_has(&kc->param_offsets, args[0]->sval))
            skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined blob parameter");
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, args[0]->sval);
        int64_t boff = const_int(kc, args[1], "param offset");
        uint32_t width = strcmp(name, "param_u64") == 0 ? 64u : 32u;
        uint32_t wb = width / 8u;
        if (boff < 0 || (uint64_t)boff + wb > ps->pbytes || ((uint64_t)boff % wb) != 0u)
            skl2_fail(kc->err, "E_PARAM_BOUNDS", kc->file, kc->cur_line, "%s offset %" PRId64 " out of bounds or misaligned for %s (%uB)", name, boff, args[0]->sval, ps->pbytes);
        const char *vt = strcmp(name, "param_u64") == 0 ? "u64" : (strcmp(name, "param_f32") == 0 ? "f32" : "u32");
        Val *d = dst_for(kc, vt, hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_LDC);
        op->a = d->regs[0]; op->b = ps->c_off + (uint32_t)boff; op->c = width;
        op_add_val(&op->writes, d); op->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "dyn_lds32") == 0 || strcmp(name, "dyn_lds32_f32") == 0 || strcmp(name, "dyn_lds32_bf32") == 0 ||
        strcmp(name, "dyn_lds128") == 0 || strcmp(name, "dyn_lds128_f32") == 0)
    {
        int is128 = strstr(name, "128") != NULL;
        uint32_t eb = strcmp(name, "dyn_lds32_bf32") == 0 ? 1u : 4u;
        int is_f32 = strcmp(name + strlen(name) - 3u, "f32") == 0 && strcmp(name, "dyn_lds32_bf32") != 0;
        const char *vt = is_f32 ? (is128 ? "f32x4" : "f32") : (is128 ? "u32x4" : "u32");
        return emit_smem_load(kc, (kc->smem_bytes + 15u) & ~15u, eb, args[0], dst_for(kc, vt, hint, !is128, 0), is128, 0);
    }
    if (strcmp(name, "lo_u32x2") == 0 || strcmp(name, "hi_u32x2") == 0)
    {
        Val *v = eval_expr(kc, args[0], NULL);
        Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
        r->vtype = "u32x2"; r->nregs = 2u;
        int off = name[0] == 'l' ? 0 : 2;
        r->regs[0] = v->regs[off]; r->regs[1] = v->regs[off + 1];
        return r;
    }
    if (strcmp(name, "smem_base") == 0 || strcmp(name, "dyn_smem_base") == 0)
    {
        Val *d = dst_for(kc, "u32", hint, 0, 1);
        uint32_t bo = strcmp(name, "smem_base") == 0 ? smem_lookup(kc, args[0])->offset : ((kc->smem_bytes + 15u) & ~15u);
        CodeOp *op = emit_op(kc, OP_MOV_I); op->a = d->regs[0]; op->imm = bo; op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "lds128") == 0 || strcmp(name, "lds64") == 0 || strcmp(name, "lds32") == 0)
    {
        SmemEntry *se = smem_lookup(kc, args[0]);
        if (strcmp(name, "lds128") == 0)
            return emit_smem_load(kc, se->offset, se->elem_bytes, args[1], dst_for(kc, strcmp(se->vtype, "f32") == 0 ? "f32x4" : "u32x4", hint, 0, 0), 1, 0);
        if (strcmp(name, "lds64") == 0)
            return emit_smem_load(kc, se->offset, se->elem_bytes, args[1], dst_for(kc, strcmp(se->vtype, "u64") == 0 ? "u64" : "u32x2", hint, 0, 0), 0, 1);
        return emit_smem_load(kc, se->offset, se->elem_bytes, args[1], dst_for(kc, se->vtype, hint, 1, 0), 0, 0);
    }
    if (strcmp(name, "fma") == 0)
    {
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        Val *a = eval_expr(kc, args[0], NULL);
        Skl2MetaVal bc;
        int has_bc = skl2_try_eval_meta(kc->a, args[1], &kc->consts, &bc) && (bc.kind == META_INT || bc.kind == META_FLOAT);
        Val *c = eval_expr(kc, args[2], NULL);
        if (has_bc)
        {
            double fv = bc.kind == META_FLOAT ? bc.fval : (double)bc.ival;
            CodeOp *op = emit_op(kc, OP_FFMA_I);
            op->a = d->regs[0]; op->b = a->regs[0]; op->fval = fv; op->c = c->regs[0]; op->pipe = PIPE_FP32;
            op_add_r(&op->reads, a->regs[0]); op_add_r(&op->reads, c->regs[0]); op_add_r(&op->writes, d->regs[0]);
        }
        else
        {
            Val *b = eval_expr(kc, args[1], NULL);
            CodeOp *op = emit_op(kc, OP_FFMA_R);
            op->a = d->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->d = c->regs[0]; op->pipe = PIPE_FP32;
            op_add_r(&op->reads, a->regs[0]); op_add_r(&op->reads, b->regs[0]); op_add_r(&op->reads, c->regs[0]); op_add_r(&op->writes, d->regs[0]);
        }
        return d;
    }
    if (strcmp(name, "maxf") == 0 || strcmp(name, "minf") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *b = eval_expr(kc, args[1], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_FMNMX_R);
        op->a = d->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->flags = strcmp(name, "maxf") == 0 ? 1 : 0;
        op_add_r(&op->reads, a->regs[0]); op_add_r(&op->reads, b->regs[0]); op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "fmul_rz") == 0)
    {
        Skl2MetaVal fc;
        if (!skl2_try_eval_meta(kc->a, args[1], &kc->consts, &fc) || (fc.kind != META_INT && fc.kind != META_FLOAT))
            skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "fmul_rz scale must be a compile-time constant");
        Val *a = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_FMUL_I);
        op->a = d->regs[0]; op->b = a->regs[0]; op->fval = fc.kind == META_FLOAT ? fc.fval : (double)fc.ival; op->flags = 1; op->pipe = PIPE_FP32;
        op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "fabsf") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_LOP3_I);
        op->a = d->regs[0]; op->b = a->regs[0]; op->imm = 0x7FFFFFFFu; op->c = ISA_RZ; op->d = 0xC0u; op->pipe = PIPE_LOP3;
        op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "rcp") == 0 || strcmp(name, "rsqrt") == 0 || strcmp(name, "exp2_ftz") == 0 ||
        strcmp(name, "lg2_ftz") == 0 || strcmp(name, "sin_ftz") == 0 || strcmp(name, "cos_ftz") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        uint32_t mop = ISA_MUFU_RCP;
        if (strcmp(name, "rsqrt") == 0) mop = ISA_MUFU_RSQ;
        else if (strcmp(name, "exp2_ftz") == 0) mop = ISA_MUFU_EX2;
        else if (strcmp(name, "lg2_ftz") == 0) mop = ISA_MUFU_LG2;
        else if (strcmp(name, "sin_ftz") == 0) mop = ISA_MUFU_SIN;
        else if (strcmp(name, "cos_ftz") == 0) mop = ISA_MUFU_COS;
        CodeOp *op = emit_op(kc, OP_MUFU);
        op->a = d->regs[0]; op->b = a->regs[0]; op->c = mop;
        op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]); op->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "expf_fast") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *scaled = alloc_val(kc, "f32", 1, NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        CodeOp *o0 = emit_op(kc, OP_FMUL_I);
        o0->a = scaled->regs[0]; o0->b = a->regs[0]; o0->fval = 1.4426950408889634;
        op_add_r(&o0->reads, a->regs[0]); op_add_r(&o0->writes, scaled->regs[0]);
        CodeOp *o1 = emit_op(kc, OP_MUFU);
        o1->a = d->regs[0]; o1->b = scaled->regs[0]; o1->c = ISA_MUFU_EX2;
        op_add_r(&o1->reads, scaled->regs[0]); op_add_r(&o1->writes, d->regs[0]); o1->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "silu") == 0)
    {
        Val *x = eval_expr(kc, args[0], NULL);
        Val *t0 = alloc_val(kc, "f32", 1, NULL), *t1 = alloc_val(kc, "f32", 1, NULL);
        Val *t2 = alloc_val(kc, "f32", 1, NULL), *t3 = alloc_val(kc, "f32", 1, NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        CodeOp *o0 = emit_op(kc, OP_FMUL_I); o0->a = t0->regs[0]; o0->b = x->regs[0]; o0->fval = -1.4426950408889634;
        op_add_r(&o0->reads, x->regs[0]); op_add_r(&o0->writes, t0->regs[0]);
        CodeOp *o1 = emit_op(kc, OP_MUFU); o1->a = t1->regs[0]; o1->b = t0->regs[0]; o1->c = ISA_MUFU_EX2; o1->var_lat = 1u;
        op_add_r(&o1->reads, t0->regs[0]); op_add_r(&o1->writes, t1->regs[0]);
        CodeOp *o2 = emit_op(kc, OP_FADD_I); o2->a = t2->regs[0]; o2->b = t1->regs[0]; o2->fval = 1.0;
        op_add_r(&o2->reads, t1->regs[0]); op_add_r(&o2->writes, t2->regs[0]);
        CodeOp *o3 = emit_op(kc, OP_MUFU); o3->a = t3->regs[0]; o3->b = t2->regs[0]; o3->c = ISA_MUFU_RCP; o3->var_lat = 1u;
        op_add_r(&o3->reads, t2->regs[0]); op_add_r(&o3->writes, t3->regs[0]);
        CodeOp *o4 = emit_op(kc, OP_FMUL_R); o4->a = d->regs[0]; o4->b = x->regs[0]; o4->c = t3->regs[0];
        op_add_r(&o4->reads, x->regs[0]); op_add_r(&o4->reads, t3->regs[0]); op_add_r(&o4->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "u32_to_f32") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_I2FP_U32); op->a = d->regs[0]; op->b = a->regs[0];
        op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "u32_as_f32") == 0 || strcmp(name, "f32_as_u32") == 0)
    {
        Val *v = eval_expr(kc, args[0], hint);
        Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
        *r = *v;
        r->vtype = strcmp(name, "u32_as_f32") == 0 ? "f32" : "u32";
        return r;
    }
    if (strcmp(name, "bf16_lo") == 0 || strcmp(name, "bf16_to_f32") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_SHF_L_I); op->a = d->regs[0]; op->b = a->regs[0]; op->imm = 16u; op->c = ISA_RZ;
        op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "bf16_hi") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_LOP3_I); op->a = d->regs[0]; op->b = a->regs[0]; op->imm = 0xFFFF0000u; op->c = ISA_RZ; op->d = 0xC0u; op->pipe = PIPE_LOP3;
        op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "f32_to_bf16") == 0)
    {
        Val *a = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "u32", hint, 1, 0);
        CodeOp *op = emit_op(kc, OP_F2FP_BF16_PACK); op->a = d->regs[0]; op->b = ISA_RZ; op->c = a->regs[0];
        op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "pack_bf16x2") == 0 || strcmp(name, "cvt_f32x2_e4m3x2") == 0 || strcmp(name, "pack_u16x2") == 0)
    {
        Val *lo = eval_expr(kc, args[0], NULL);
        Val *hi = eval_expr(kc, args[1], NULL);
        Val *d = dst_for(kc, "u32", hint, 1, 0);
        if (strcmp(name, "pack_u16x2") == 0)
        {
            CodeOp *op = emit_op(kc, OP_PRMT_I); op->a = d->regs[0]; op->b = lo->regs[0]; op->imm = 0x5410u; op->c = hi->regs[0];
            op_add_r(&op->reads, lo->regs[0]); op_add_r(&op->reads, hi->regs[0]); op_add_r(&op->writes, d->regs[0]);
        }
        else
        {
            CodeOp *op = emit_op(kc, strcmp(name, "pack_bf16x2") == 0 ? OP_F2FP_BF16_PACK : OP_F2FP_E4M3_PACK);
            op->a = d->regs[0]; op->b = hi->regs[0]; op->c = lo->regs[0];
            op_add_r(&op->reads, hi->regs[0]); op_add_r(&op->reads, lo->regs[0]); op_add_r(&op->writes, d->regs[0]);
        }
        return d;
    }
    if (strcmp(name, "cvt_e2m1x2_f32x2") == 0)
    {
        Val *b = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32x2", hint, 0, 0);
        Val *fp16x2 = alloc_val(kc, "u32", 1, NULL);
        CodeOp *o0 = emit_op(kc, OP_F2FP_E2M1_UNPACK); o0->a = fp16x2->regs[0]; o0->b = b->regs[0];
        op_add_r(&o0->reads, b->regs[0]); op_add_r(&o0->writes, fp16x2->regs[0]);
        CodeOp *o1 = emit_op(kc, OP_HADD2_F32_HALF); o1->a = d->regs[0]; o1->b = fp16x2->regs[0]; o1->flags = 0; o1->pipe = PIPE_FP32;
        op_add_r(&o1->reads, fp16x2->regs[0]); op_add_r(&o1->writes, d->regs[0]);
        CodeOp *o2 = emit_op(kc, OP_HADD2_F32_HALF); o2->a = d->regs[1]; o2->b = fp16x2->regs[0]; o2->flags = 1; o2->pipe = PIPE_FP32;
        op_add_r(&o2->reads, fp16x2->regs[0]); op_add_r(&o2->writes, d->regs[1]);
        return d;
    }
    if (strcmp(name, "cvt_e2m1x4_f32x4") == 0)
    {
        Val *w = eval_expr(kc, args[0], NULL);
        uint32_t sh = (uint32_t)const_int(kc, args[1], "cvt_e2m1x4_f32x4 shift");
        Val *d = dst_for(kc, "f32x4", hint, 0, 0);
        Val *h0 = alloc_val(kc, "u32", 1, NULL), *h1 = alloc_val(kc, "u32", 1, NULL);
        if (sh == 0u)
        {
            Val *b1 = alloc_val(kc, "u32", 1, NULL);
            CodeOp *s1 = emit_op(kc, OP_SHF_R_I); s1->a = b1->regs[0]; s1->b = 8u; s1->c = w->regs[0];
            op_add_r(&s1->reads, w->regs[0]); op_add_r(&s1->writes, b1->regs[0]);
            CodeOp *u0 = emit_op(kc, OP_F2FP_E2M1_UNPACK); u0->a = h0->regs[0]; u0->b = w->regs[0];
            op_add_r(&u0->reads, w->regs[0]); op_add_r(&u0->writes, h0->regs[0]);
            CodeOp *u1 = emit_op(kc, OP_F2FP_E2M1_UNPACK); u1->a = h1->regs[0]; u1->b = b1->regs[0];
            op_add_r(&u1->reads, b1->regs[0]); op_add_r(&u1->writes, h1->regs[0]);
        }
        else
        {
            Val *b0 = alloc_val(kc, "u32", 1, NULL), *b1 = alloc_val(kc, "u32", 1, NULL);
            CodeOp *s0 = emit_op(kc, OP_SHF_R_I); s0->a = b0->regs[0]; s0->b = sh; s0->c = w->regs[0];
            op_add_r(&s0->reads, w->regs[0]); op_add_r(&s0->writes, b0->regs[0]);
            CodeOp *s1 = emit_op(kc, OP_SHF_R_I); s1->a = b1->regs[0]; s1->b = sh + 8u; s1->c = w->regs[0];
            op_add_r(&s1->reads, w->regs[0]); op_add_r(&s1->writes, b1->regs[0]);
            CodeOp *u0 = emit_op(kc, OP_F2FP_E2M1_UNPACK); u0->a = h0->regs[0]; u0->b = b0->regs[0];
            op_add_r(&u0->reads, b0->regs[0]); op_add_r(&u0->writes, h0->regs[0]);
            CodeOp *u1 = emit_op(kc, OP_F2FP_E2M1_UNPACK); u1->a = h1->regs[0]; u1->b = b1->regs[0];
            op_add_r(&u1->reads, b1->regs[0]); op_add_r(&u1->writes, h1->regs[0]);
        }
        emit_hadd2_quad(kc, d, h0, h1);
        return d;
    }
    if (strcmp(name, "cvt_e4m3x4_f32x4") == 0)
    {
        Val *w = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32x4", hint, 0, 0);
        Val *h0 = alloc_val(kc, "u32", 1, NULL), *h1 = alloc_val(kc, "u32", 1, NULL);
        CodeOp *u0 = emit_op(kc, OP_F2FP_E4M3_UNPACK); u0->a = h0->regs[0]; u0->b = w->regs[0]; u0->flags = 0;
        op_add_r(&u0->reads, w->regs[0]); op_add_r(&u0->writes, h0->regs[0]);
        CodeOp *u1 = emit_op(kc, OP_F2FP_E4M3_UNPACK); u1->a = h1->regs[0]; u1->b = w->regs[0]; u1->flags = 1;
        op_add_r(&u1->reads, w->regs[0]); op_add_r(&u1->writes, h1->regs[0]);
        emit_hadd2_quad(kc, d, h0, h1);
        return d;
    }
    if (strcmp(name, "e4m3_to_f32") == 0)
    {
        Val *b = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        Val *sign = alloc_val(kc, "u32", 1, NULL), *absb = alloc_val(kc, "u32", 1, NULL);
        Val *exp = alloc_val(kc, "u32", 1, NULL), *mant = alloc_val(kc, "u32", 1, NULL), *sub_s = alloc_val(kc, "f32", 1, NULL);
        CodeOp *o;
        o = emit_op(kc, OP_LOP3_I); o->a = sign->regs[0]; o->b = b->regs[0]; o->imm = 0x80u; o->c = ISA_RZ; o->d = 0xC0u; op_add_r(&o->reads, b->regs[0]); op_add_r(&o->writes, sign->regs[0]);
        o = emit_op(kc, OP_SHF_L_I); o->a = sign->regs[0]; o->b = sign->regs[0]; o->imm = 24u; o->c = ISA_RZ; op_add_r(&o->reads, sign->regs[0]); op_add_r(&o->writes, sign->regs[0]);
        o = emit_op(kc, OP_LOP3_I); o->a = absb->regs[0]; o->b = b->regs[0]; o->imm = 0x7Fu; o->c = ISA_RZ; o->d = 0xC0u; op_add_r(&o->reads, b->regs[0]); op_add_r(&o->writes, absb->regs[0]);
        o = emit_op(kc, OP_SHF_R_I); o->a = exp->regs[0]; o->b = 3u; o->c = absb->regs[0]; op_add_r(&o->reads, absb->regs[0]); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_LOP3_I); o->a = mant->regs[0]; o->b = absb->regs[0]; o->imm = 0x07u; o->c = ISA_RZ; o->d = 0xC0u; op_add_r(&o->reads, absb->regs[0]); op_add_r(&o->writes, mant->regs[0]);
        o = emit_op(kc, OP_I2FP_U32); o->a = sub_s->regs[0]; o->b = mant->regs[0]; op_add_r(&o->reads, mant->regs[0]); op_add_r(&o->writes, sub_s->regs[0]);
        o = emit_op(kc, OP_FMUL_I); o->a = sub_s->regs[0]; o->b = sub_s->regs[0]; o->fval = 1.0 / 512.0; op_add_r(&o->reads, sub_s->regs[0]); op_add_r(&o->writes, sub_s->regs[0]);
        o = emit_op(kc, OP_ISETP_I); o->a = 2u; o->b = exp->regs[0]; o->imm = 0u; o->c = ISA_CMP_NE; o->flags = 1; op_add_r(&o->reads, exp->regs[0]); op_add_pr(&o->pwrites, 2u);
        o = emit_op(kc, OP_IADD3_I); o->a = exp->regs[0]; o->b = exp->regs[0]; o->imm = 120u; o->c = ISA_RZ; op_add_r(&o->reads, exp->regs[0]); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_SHF_L_I); o->a = exp->regs[0]; o->b = exp->regs[0]; o->imm = 23u; o->c = ISA_RZ; op_add_r(&o->reads, exp->regs[0]); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_SHF_L_I); o->a = mant->regs[0]; o->b = mant->regs[0]; o->imm = 20u; o->c = ISA_RZ; op_add_r(&o->reads, mant->regs[0]); op_add_r(&o->writes, mant->regs[0]);
        o = emit_op(kc, OP_LOP3_R); o->a = exp->regs[0]; o->b = exp->regs[0]; o->c = mant->regs[0]; o->d = ISA_RZ; o->e = 0xFCu; op_add_r(&o->reads, exp->regs[0]); op_add_r(&o->reads, mant->regs[0]); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_SEL_R); o->a = exp->regs[0]; o->b = exp->regs[0]; o->c = sub_s->regs[0]; o->d = 2u; op_add_r(&o->reads, exp->regs[0]); op_add_r(&o->reads, sub_s->regs[0]); op_add_pr(&o->preads, 2u); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_ISETP_I); o->a = 2u; o->b = absb->regs[0]; o->imm = 0x7Fu; o->c = ISA_CMP_EQ; o->flags = 1; op_add_r(&o->reads, absb->regs[0]); op_add_pr(&o->pwrites, 2u);
        o = emit_op(kc, OP_SEL_I); o->a = exp->regs[0]; o->b = exp->regs[0]; o->imm = 0x7FC00000u; o->c = 2u; o->flags = 1; op_add_r(&o->reads, exp->regs[0]); op_add_pr(&o->preads, 2u); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_LOP3_R); o->a = d->regs[0]; o->b = exp->regs[0]; o->c = sign->regs[0]; o->d = ISA_RZ; o->e = 0xFCu; op_add_r(&o->reads, exp->regs[0]); op_add_r(&o->reads, sign->regs[0]); op_add_r(&o->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "ue4m3_to_f32") == 0)
    {
        Val *b = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        Val *exp = alloc_val(kc, "u32", 1, NULL), *mant = alloc_val(kc, "u32", 1, NULL);
        Val *e_adj = alloc_val(kc, "u32", 1, NULL), *e_sh = alloc_val(kc, "u32", 1, NULL), *m_sh = alloc_val(kc, "u32", 1, NULL);
        Val *norm_bits = alloc_val(kc, "u32", 1, NULL), *sub_f = alloc_val(kc, "f32", 1, NULL), *sub_s = alloc_val(kc, "f32", 1, NULL);
        CodeOp *o;
        o = emit_op(kc, OP_SHF_R_I); o->a = exp->regs[0]; o->b = 3u; o->c = b->regs[0]; op_add_r(&o->reads, b->regs[0]); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_LOP3_I); o->a = exp->regs[0]; o->b = exp->regs[0]; o->imm = 0x0Fu; o->c = ISA_RZ; o->d = 0xC0u; op_add_r(&o->reads, exp->regs[0]); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_LOP3_I); o->a = mant->regs[0]; o->b = b->regs[0]; o->imm = 0x07u; o->c = ISA_RZ; o->d = 0xC0u; op_add_r(&o->reads, b->regs[0]); op_add_r(&o->writes, mant->regs[0]);
        o = emit_op(kc, OP_IADD3_I); o->a = e_adj->regs[0]; o->b = exp->regs[0]; o->imm = 120u; o->c = ISA_RZ; op_add_r(&o->reads, exp->regs[0]); op_add_r(&o->writes, e_adj->regs[0]);
        o = emit_op(kc, OP_SHF_L_I); o->a = e_sh->regs[0]; o->b = e_adj->regs[0]; o->imm = 23u; o->c = ISA_RZ; op_add_r(&o->reads, e_adj->regs[0]); op_add_r(&o->writes, e_sh->regs[0]);
        o = emit_op(kc, OP_SHF_L_I); o->a = m_sh->regs[0]; o->b = mant->regs[0]; o->imm = 20u; o->c = ISA_RZ; op_add_r(&o->reads, mant->regs[0]); op_add_r(&o->writes, m_sh->regs[0]);
        o = emit_op(kc, OP_LOP3_R); o->a = norm_bits->regs[0]; o->b = e_sh->regs[0]; o->c = m_sh->regs[0]; o->d = ISA_RZ; o->e = 0xFCu; op_add_r(&o->reads, e_sh->regs[0]); op_add_r(&o->reads, m_sh->regs[0]); op_add_r(&o->writes, norm_bits->regs[0]);
        o = emit_op(kc, OP_I2FP_U32); o->a = sub_f->regs[0]; o->b = mant->regs[0]; op_add_r(&o->reads, mant->regs[0]); op_add_r(&o->writes, sub_f->regs[0]);
        o = emit_op(kc, OP_FMUL_I); o->a = sub_s->regs[0]; o->b = sub_f->regs[0]; o->fval = 1.0 / 512.0; op_add_r(&o->reads, sub_f->regs[0]); op_add_r(&o->writes, sub_s->regs[0]);
        o = emit_op(kc, OP_ISETP_I); o->a = 2u; o->b = exp->regs[0]; o->imm = 0u; o->c = ISA_CMP_NE; o->flags = 1; op_add_r(&o->reads, exp->regs[0]); op_add_pr(&o->pwrites, 2u);
        o = emit_op(kc, OP_SEL_R); o->a = d->regs[0]; o->b = norm_bits->regs[0]; o->c = sub_s->regs[0]; o->d = 2u; op_add_r(&o->reads, norm_bits->regs[0]); op_add_r(&o->reads, sub_s->regs[0]); op_add_pr(&o->preads, 2u); op_add_r(&o->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "ue8m0_to_f32") == 0)
    {
        Val *b = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        Val *eb = alloc_val(kc, "u32", 1, NULL), *sh = alloc_val(kc, "u32", 1, NULL), *t1 = alloc_val(kc, "u32", 1, NULL);
        CodeOp *o;
        o = emit_op(kc, OP_LOP3_I); o->a = eb->regs[0]; o->b = b->regs[0]; o->imm = 0xFFu; o->c = ISA_RZ; o->d = 0xC0u; op_add_r(&o->reads, b->regs[0]); op_add_r(&o->writes, eb->regs[0]);
        o = emit_op(kc, OP_SHF_L_I); o->a = sh->regs[0]; o->b = eb->regs[0]; o->imm = 23u; o->c = ISA_RZ; op_add_r(&o->reads, eb->regs[0]); op_add_r(&o->writes, sh->regs[0]);
        o = emit_op(kc, OP_ISETP_I); o->a = 2u; o->b = eb->regs[0]; o->imm = 0u; o->c = ISA_CMP_EQ; o->flags = 1; op_add_r(&o->reads, eb->regs[0]); op_add_pr(&o->pwrites, 2u);
        o = emit_op(kc, OP_SEL_I); o->a = t1->regs[0]; o->b = sh->regs[0]; o->imm = 0x00400000u; o->c = 2u; o->flags = 1; op_add_r(&o->reads, sh->regs[0]); op_add_pr(&o->preads, 2u); op_add_r(&o->writes, t1->regs[0]);
        o = emit_op(kc, OP_ISETP_I); o->a = 2u; o->b = eb->regs[0]; o->imm = 255u; o->c = ISA_CMP_EQ; o->flags = 1; op_add_r(&o->reads, eb->regs[0]); op_add_pr(&o->pwrites, 2u);
        o = emit_op(kc, OP_SEL_I); o->a = d->regs[0]; o->b = t1->regs[0]; o->imm = 0u; o->c = 2u; o->flags = 1; op_add_r(&o->reads, t1->regs[0]); op_add_pr(&o->preads, 2u); op_add_r(&o->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "pow2_ceil_e8m0_bits") == 0)
    {
        Val *amax = eval_expr(kc, args[0], NULL);
        Val *d = dst_for(kc, "u32", hint, 1, 0);
        Val *sc = alloc_val(kc, "f32", 1, NULL), *b_add = alloc_val(kc, "u32", 1, NULL);
        Val *exp = alloc_val(kc, "u32", 1, NULL), *cl = alloc_val(kc, "u32", 1, NULL);
        CodeOp *o;
        o = emit_op(kc, OP_FMUL_I); o->a = sc->regs[0]; o->b = amax->regs[0]; o->fval = 1.0 / 448.0; op_add_r(&o->reads, amax->regs[0]); op_add_r(&o->writes, sc->regs[0]);
        o = emit_op(kc, OP_IADD3_I); o->a = b_add->regs[0]; o->b = sc->regs[0]; o->imm = 0x007FFFFFu; o->c = ISA_RZ; op_add_r(&o->reads, sc->regs[0]); op_add_r(&o->writes, b_add->regs[0]);
        o = emit_op(kc, OP_SHF_R_I); o->a = exp->regs[0]; o->b = 23u; o->c = b_add->regs[0]; op_add_r(&o->reads, b_add->regs[0]); op_add_r(&o->writes, exp->regs[0]);
        o = emit_op(kc, OP_ISETP_I); o->a = 2u; o->b = exp->regs[0]; o->imm = 254u; o->c = ISA_CMP_GT; o->flags = 1; op_add_r(&o->reads, exp->regs[0]); op_add_pr(&o->pwrites, 2u);
        o = emit_op(kc, OP_SEL_I); o->a = cl->regs[0]; o->b = exp->regs[0]; o->imm = 254u; o->c = 2u; o->flags = 1; op_add_r(&o->reads, exp->regs[0]); op_add_pr(&o->preads, 2u); op_add_r(&o->writes, cl->regs[0]);
        o = emit_op(kc, OP_FSETP_I); o->a = 2u; o->b = amax->regs[0]; o->fval = 0.0; o->c = ISA_CMP_GT; op_add_r(&o->reads, amax->regs[0]); op_add_pr(&o->pwrites, 2u);
        o = emit_op(kc, OP_SEL_I); o->a = d->regs[0]; o->b = cl->regs[0]; o->imm = 0u; o->c = 2u; o->flags = 0; op_add_r(&o->reads, cl->regs[0]); op_add_pr(&o->preads, 2u); op_add_r(&o->writes, d->regs[0]);
        return d;
    }
    if (strcmp(name, "pack_u32x2") == 0 || strcmp(name, "pack_u32x4") == 0 || strcmp(name, "pack_f32x4") == 0 || strcmp(name, "pack_u32x8") == 0)
    {
        uint8_t sregs[SKL2_MAX_REGS_PER_VAL];
        for (size_t i = 0u; i < argc; ++i) sregs[i] = eval_expr(kc, args[i], NULL)->regs[0];
        return emit_pack(kc, name + 5, sregs, (uint8_t)argc, hint);
    }
    if (strcmp(name, "shfl_xor") == 0 || strcmp(name, "shfl_down") == 0 || strcmp(name, "shfl_up") == 0)
    {
        Val *v = eval_expr(kc, args[0], NULL);
        uint32_t m = (uint32_t)const_int(kc, args[1], "shfl lane arg");
        Val *d = dst_for(kc, v->vtype, hint, 0, 0);
        OpKind ok = strcmp(name, "shfl_xor") == 0 ? OP_SHFL_BFLY : (strcmp(name, "shfl_down") == 0 ? OP_SHFL_DOWN : OP_SHFL_UP);
        CodeOp *op = emit_op(kc, ok);
        op->a = d->regs[0]; op->b = v->regs[0]; op->c = m;
        op_add_r(&op->reads, v->regs[0]); op_add_r(&op->writes, d->regs[0]); op->var_lat = 1u;
        return d;
    }
    if (strcmp(name, "shfl_idx") == 0)
    {
        Val *v = eval_expr(kc, args[0], NULL);
        Skl2MetaVal lc;
        int is_zero = skl2_try_eval_meta(kc->a, args[1], &kc->consts, &lc) && lc.kind == META_INT && lc.ival == 0;
        Val *d = dst_for(kc, v->vtype, hint, 0, 0);
        if (is_zero)
        {
            CodeOp *ws = emit_op(kc, OP_WARPSYNC_ALL); ws->is_bar = 1u;
            CodeOp *op = emit_op(kc, OP_SHFL_IDX); op->a = d->regs[0]; op->b = v->regs[0]; op->c = ISA_RZ;
            op_add_r(&op->reads, v->regs[0]); op_add_r(&op->writes, d->regs[0]); op->var_lat = 1u;
        }
        else
        {
            Val *lv = eval_expr(kc, args[1], NULL);
            CodeOp *ws = emit_op(kc, OP_WARPSYNC_ALL); ws->is_bar = 1u;
            CodeOp *op = emit_op(kc, OP_SHFL_IDX); op->a = d->regs[0]; op->b = v->regs[0]; op->c = lv->regs[0];
            op_add_r(&op->reads, v->regs[0]); op_add_r(&op->reads, lv->regs[0]); op_add_r(&op->writes, d->regs[0]); op->var_lat = 1u;
        }
        return d;
    }
    if (strcmp(name, "warp_sum") == 0 || strcmp(name, "warp_max") == 0 ||
        strcmp(name, "oct_sum") == 0 || strcmp(name, "oct_max") == 0 ||
        strcmp(name, "quad_max") == 0 || strcmp(name, "quad_sum") == 0)
    {
        Val *d = dst_for(kc, "f32", hint, 0, 0);
        Val *v = eval_expr(kc, args[0], d);
        if (d->regs[0] != v->regs[0])
        {
            CodeOp *mv = emit_op(kc, OP_MOV_R); mv->a = d->regs[0]; mv->b = v->regs[0];
            op_add_r(&mv->reads, v->regs[0]); op_add_r(&mv->writes, d->regs[0]);
        }
        Val *tmp = alloc_val(kc, "f32", 1, NULL);
        static const uint32_t kWM[5] = { 16u, 8u, 4u, 2u, 1u };
        size_t start = strncmp(name, "warp_", sizeof("warp_") - 1u) == 0 ? 0u : (strncmp(name, "oct_", sizeof("oct_") - 1u) == 0 ? 2u : 3u);
        int is_max = strstr(name, "_max") != NULL;
        for (size_t i = start; i < 5u; ++i)
        {
            CodeOp *sh = emit_op(kc, OP_SHFL_BFLY); sh->a = tmp->regs[0]; sh->b = d->regs[0]; sh->c = kWM[i];
            op_add_r(&sh->reads, d->regs[0]); op_add_r(&sh->writes, tmp->regs[0]); sh->var_lat = 1u;
            if (is_max)
            {
                CodeOp *mx = emit_op(kc, OP_FMNMX_R); mx->a = d->regs[0]; mx->b = d->regs[0]; mx->c = tmp->regs[0]; mx->flags = 1;
                op_add_r(&mx->reads, d->regs[0]); op_add_r(&mx->reads, tmp->regs[0]); op_add_r(&mx->writes, d->regs[0]);
            }
            else
            {
                CodeOp *ad = emit_op(kc, OP_FADD_R); ad->a = d->regs[0]; ad->b = d->regs[0]; ad->c = tmp->regs[0]; ad->pipe = PIPE_FP32;
                op_add_r(&ad->reads, d->regs[0]); op_add_r(&ad->reads, tmp->regs[0]); op_add_r(&ad->writes, d->regs[0]);
            }
        }
        return d;
    }
    skl2_fail(kc->err, "E_INTRINSIC", kc->file, kc->cur_line, "unknown intrinsic '%s'", name);
    return NULL;
}

static Val *eval_expr(KernelCompiler *kc, const Skl2Expr *e, Val *hint)
{
    Skl2MetaVal cval;
    if (skl2_try_eval_meta(kc->a, e, &kc->consts, &cval) && (cval.kind == META_INT || cval.kind == META_FLOAT))
    {
        if (cval.kind == META_FLOAT)
        {
            Val *d = dst_for(kc, "f32", hint, 0, 0);
            CodeOp *op = emit_op(kc, OP_MOV_I); op->a = d->regs[0]; op->imm = isa_f32_bits(cval.fval);
            op_add_r(&op->writes, d->regs[0]);
            return d;
        }
        int64_t iv = cval.ival;
        int need64 = (hint != NULL && strcmp(hint->vtype, "u64") == 0) || cval.is_u64 || iv > 0xFFFFFFFFll || iv < -0x80000000ll;
        Val *d = need64 ? dst_for(kc, "u64", hint, 0, 0) : dst_for(kc, "u32", hint, 0, 1);
        CodeOp *o0 = emit_op(kc, OP_MOV_I); o0->a = d->regs[0]; o0->imm = (uint32_t)((uint64_t)iv & 0xFFFFFFFFu);
        op_add_r(&o0->writes, d->regs[0]);
        if (d->nregs == 2u)
        {
            CodeOp *o1 = emit_op(kc, OP_MOV_I); o1->a = d->regs[1]; o1->imm = (uint32_t)(((uint64_t)iv >> 32u) & 0xFFFFFFFFu);
            op_add_r(&o1->writes, d->regs[1]);
        }
        return d;
    }
    if (e->kind == EXPR_IDENT)
    {
        Val *v = lookup_var(kc, e->sval);
        if (v != NULL)
        {
            if (v->unset_mask != 0u)
            {
                char nm[256]; format_uninit_name(e->sval, nm, sizeof(nm));
                skl2_fail(kc->err, "E_UNINIT", kc->file, kc->cur_line, "register '%s' is read before it is assigned", nm);
            }
            return v;
        }
        if (skl2_map_has(&kc->param_offsets, e->sval)) return get_param(kc, e->sval);
        check_undef(kc, e->sval);
    }
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD)
    {
        if (e->a->kind == EXPR_IDENT)
        {
            Val *v = lookup_var(kc, e->a->sval);
            if (v != NULL)
            {
                uint32_t idx = vec_idx(kc, v, e->kind == EXPR_FIELD, e->sval, e->b);
                if ((v->unset_mask & (uint8_t)(1u << idx)) != 0u)
                {
                    char nm[256]; format_uninit_name(e->a->sval, nm, sizeof(nm));
                    skl2_fail(kc->err, "E_UNINIT", kc->file, kc->cur_line, "register '%s' is read before it is assigned", nm);
                }
                Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
                r->vtype = strncmp(v->vtype, "f32", sizeof("f32") - 1u) == 0 ? "f32" : "u32";
                r->nregs = 1u; r->regs[0] = v->regs[idx];
                return r;
            }
        }
        Val *base = eval_expr(kc, e->a, NULL);
        uint32_t idx = vec_idx(kc, base, e->kind == EXPR_FIELD, e->sval, e->b);
        Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
        r->vtype = strncmp(base->vtype, "f32", sizeof("f32") - 1u) == 0 ? "f32" : "u32";
        r->nregs = 1u; r->regs[0] = base->regs[idx];
        return r;
    }
    if (e->kind == EXPR_TERNARY)
    {
        Skl2MetaVal cv;
        if (skl2_try_eval_meta(kc->a, e->a, &kc->consts, &cv))
        {
            int truthy = (cv.kind == META_INT && cv.ival != 0) || (cv.kind == META_FLOAT && cv.fval != 0.0);
            return eval_expr(kc, truthy ? e->b : e->c, hint);
        }
        Val *tv = eval_expr(kc, e->b, NULL);
        Skl2MetaVal fc;
        int has_fc = skl2_try_eval_meta(kc->a, e->c, &kc->consts, &fc) && (fc.kind == META_INT || fc.kind == META_FLOAT);
        if (has_fc)
        {
            if (strcmp(tv->vtype, "f32") == 0 && fc.kind != META_FLOAT)
                skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "ternary mixes f32 and integer constant");
            if (strcmp(tv->vtype, "f32") != 0 && fc.kind == META_FLOAT)
                skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "ternary mixes %s and float constant", tv->vtype);
        }
        int fc64 = has_fc && fc.kind == META_INT && (fc.is_u64 || fc.ival > 0xFFFFFFFFll || fc.ival < -0x80000000ll);
        if (has_fc && strcmp(tv->vtype, "u64") != 0 && !fc64 && tv->nregs == 1u)
        {
            Val *d = dst_for(kc, tv->vtype, hint, 0, 0);
            uint32_t pred = eval_cond(kc, e->a, 1u);
            uint32_t imm = strcmp(tv->vtype, "f32") == 0 ? isa_f32_bits(fc.fval) : (uint32_t)((uint64_t)fc.ival & 0xFFFFFFFFu);
            CodeOp *op = emit_op(kc, OP_SEL_I);
            op->a = d->regs[0]; op->b = tv->regs[0]; op->imm = imm; op->c = pred;
            op_add_r(&op->reads, tv->regs[0]); op_add_pr(&op->preads, pred); op_add_r(&op->writes, d->regs[0]);
            return d;
        }
        Val *fv = (has_fc && (strcmp(tv->vtype, "u64") == 0 || fc64)) ? const_u64(kc, fc.ival) : eval_expr(kc, e->c, NULL);
        if ((strcmp(tv->vtype, "f32") == 0) != (strcmp(fv->vtype, "f32") == 0))
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "ternary branches mix %s and %s", tv->vtype, fv->vtype);
        Val *d = NULL;
        if (strcmp(tv->vtype, "u64") == 0 || strcmp(fv->vtype, "u64") == 0)
        {
            tv = as_u64(kc, tv); fv = as_u64(kc, fv);
            d = dst_for(kc, "u64", hint, 0, 0);
        }
        else
        {
            const char *dt = (strcmp(tv->vtype, "i32") == 0 || strcmp(fv->vtype, "i32") == 0) ? "i32" : tv->vtype;
            d = dst_for(kc, dt, hint, 0, 0);
        }
        uint32_t pred = eval_cond(kc, e->a, 1u);
        for (uint8_t i = 0u; i < d->nregs; ++i)
        {
            CodeOp *op = emit_op(kc, OP_SEL_R);
            op->a = d->regs[i]; op->b = tv->regs[i]; op->c = fv->regs[i]; op->d = pred;
            op_add_r(&op->reads, tv->regs[i]); op_add_r(&op->reads, fv->regs[i]); op_add_pr(&op->preads, pred); op_add_r(&op->writes, d->regs[i]);
        }
        return d;
    }
    if (e->kind == EXPR_UN)
    {
        Val *v = eval_expr(kc, e->a, NULL);
        Val *d = dst_for(kc, v->vtype, hint, 0, 0);
        if (strcmp(e->op, "-") == 0)
        {
            if (strcmp(v->vtype, "f32") == 0)
            {
                CodeOp *op = emit_op(kc, OP_LOP3_I); op->a = d->regs[0]; op->b = v->regs[0]; op->imm = 0x80000000u; op->c = ISA_RZ; op->d = 0x3Cu;
                op_add_r(&op->reads, v->regs[0]); op_add_r(&op->writes, d->regs[0]);
            }
            else if (strcmp(v->vtype, "u64") == 0)
            {
                CodeOp *op = emit_op(kc, OP_IADD64); op->a = d->regs[0]; op->b = ISA_RZ; op->c = v->regs[0]; op->flags = 2;
                op_add_val(&op->reads, v); op_add_val(&op->writes, d); op->fixed_lat = 8u; op->pipe = PIPE_INT64;
            }
            else
            {
                CodeOp *op = emit_op(kc, OP_IADD3_R); op->a = d->regs[0]; op->b = ISA_RZ; op->c = v->regs[0]; op->d = ISA_RZ; op->flags = 2;
                op_add_r(&op->reads, v->regs[0]); op_add_r(&op->writes, d->regs[0]);
            }
        }
        else if (strcmp(e->op, "~") == 0)
        {
            if (strcmp(v->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "bitwise '~' cannot be applied to f32");
            for (uint8_t i = 0u; i < d->nregs; ++i)
            {
                CodeOp *op = emit_op(kc, OP_LOP3_I); op->a = d->regs[i]; op->b = v->regs[i]; op->imm = 0u; op->c = ISA_RZ; op->d = 0x0Fu;
                op_add_r(&op->reads, v->regs[i]); op_add_r(&op->writes, d->regs[i]);
            }
        }
        else
            skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported runtime unary op '%s'", e->op);
        return d;
    }
    if (e->kind == EXPR_BIN) return eval_bin(kc, e->op, e->a, e->b, hint);
    if (e->kind == EXPR_CALL) return eval_call(kc, e->sval, e->args, e->arg_count, hint);
    skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported expr kind");
    return NULL;
}

static Val *eval_into(KernelCompiler *kc, const Skl2Expr *e, Val *dst)
{
    if (e->kind == EXPR_CALL && find_load_spec(e->sval) != NULL)
    {
        check_arity(kc, e->sval, e->arg_count);
        emit_load_call(kc, e->sval, e->args, dst, -1, 0u);
        return dst;
    }
    if (e->kind == EXPR_CALL && strcmp(e->sval, "fma") == 0)
    {
        check_arity(kc, "fma", e->arg_count);
        Val *a = eval_expr(kc, e->args[0], NULL);
        Skl2MetaVal bc, cc;
        int has_bc = skl2_try_eval_meta(kc->a, e->args[1], &kc->consts, &bc) && (bc.kind == META_INT || bc.kind == META_FLOAT);
        int has_cc = skl2_try_eval_meta(kc->a, e->args[2], &kc->consts, &cc) && (cc.kind == META_INT || cc.kind == META_FLOAT);
        double cf = has_cc ? (cc.kind == META_FLOAT ? cc.fval : (double)cc.ival) : 1.0;
        if (has_cc && cf == 0.0)
        {
            if (has_bc)
            {
                double bf = bc.kind == META_FLOAT ? bc.fval : (double)bc.ival;
                CodeOp *op = emit_op(kc, OP_FMUL_I); op->a = dst->regs[0]; op->b = a->regs[0]; op->fval = bf; op->pipe = PIPE_FP32;
                op_add_r(&op->reads, a->regs[0]); op_add_r(&op->writes, dst->regs[0]);
            }
            else
            {
                Val *b = eval_expr(kc, e->args[1], NULL);
                CodeOp *op = emit_op(kc, OP_FMUL_R); op->a = dst->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->pipe = PIPE_FP32;
                op_add_r(&op->reads, a->regs[0]); op_add_r(&op->reads, b->regs[0]); op_add_r(&op->writes, dst->regs[0]);
            }
            return dst;
        }
        Val *c = eval_expr(kc, e->args[2], NULL);
        if (has_bc)
        {
            double bf = bc.kind == META_FLOAT ? bc.fval : (double)bc.ival;
            CodeOp *op = emit_op(kc, OP_FFMA_I); op->a = dst->regs[0]; op->b = a->regs[0]; op->fval = bf; op->c = c->regs[0]; op->pipe = PIPE_FP32;
            op_add_r(&op->reads, a->regs[0]); op_add_r(&op->reads, c->regs[0]); op_add_r(&op->writes, dst->regs[0]);
        }
        else
        {
            Val *b = eval_expr(kc, e->args[1], NULL);
            CodeOp *op = emit_op(kc, OP_FFMA_R); op->a = dst->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->d = c->regs[0]; op->pipe = PIPE_FP32;
            op_add_r(&op->reads, a->regs[0]); op_add_r(&op->reads, b->regs[0]); op_add_r(&op->reads, c->regs[0]); op_add_r(&op->writes, dst->regs[0]);
        }
        return dst;
    }
    Skl2MetaVal cval;
    if (skl2_try_eval_meta(kc->a, e, &kc->consts, &cval) && (cval.kind == META_INT || cval.kind == META_FLOAT))
    {
        if (strcmp(dst->vtype, "f32") == 0 && cval.kind != META_FLOAT)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign integer literal %" PRId64 " to f32", cval.ival);
        if (strcmp(dst->vtype, "f32") != 0 && cval.kind == META_FLOAT)
            skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign float literal to %s", dst->vtype);
    }
    Val *val = eval_expr(kc, e, dst);
    int widened = strcmp(dst->vtype, "u64") == 0 && val->nregs == 1u && strcmp(val->vtype, "f32") != 0;
    if ((val->nregs != dst->nregs && !widened) ||
        (dst->nregs == 1u && val->nregs == 1u && (strcmp(dst->vtype, "f32") == 0) != (strcmp(val->vtype, "f32") == 0)))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign %s value to %s", val->vtype, dst->vtype);
    int same = (val->nregs == dst->nregs);
    for (uint8_t i = 0u; same && i < dst->nregs; ++i)
        if (val->regs[i] != dst->regs[i]) same = 0;
    if (!same)
    {
        uint8_t n = val->nregs < dst->nregs ? val->nregs : dst->nregs;
        for (uint8_t i = 0u; i < n; ++i)
        {
            CodeOp *op = emit_op(kc, OP_MOV_R); op->a = dst->regs[i]; op->b = val->regs[i];
            op_add_r(&op->reads, val->regs[i]); op_add_r(&op->writes, dst->regs[i]);
        }
        if (dst->nregs == 2u && val->nregs == 1u)
        {
            CodeOp *op = emit_op(kc, OP_MOV_I); op->a = dst->regs[1]; op->imm = 0u;
            op_add_r(&op->writes, dst->regs[1]);
        }
    }
    return dst;
}

static Val *eval_lvalue(KernelCompiler *kc, const Skl2Expr *e, Val **out_root, int *out_lane)
{
    if (e->kind == EXPR_IDENT)
    {
        Val *v = lookup_var(kc, e->sval);
        if (v != NULL) { if (out_root != NULL) *out_root = v; if (out_lane != NULL) *out_lane = -1; return v; }
        if (skl2_map_has(&kc->param_offsets, e->sval))
            skl2_fail(kc->err, "E_ASSIGN_PARAM", kc->file, kc->cur_line, "cannot assign to kernel parameter '%s'", e->sval);
        check_undef(kc, e->sval);
    }
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD)
    {
        Val *root = NULL;
        Val *base = eval_lvalue(kc, e->a, &root, NULL);
        uint32_t idx = vec_idx(kc, base, e->kind == EXPR_FIELD, e->sval, e->b);
        if (out_root != NULL) *out_root = root;
        if (out_lane != NULL) *out_lane = (int)idx;
        Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
        r->vtype = strncmp(base->vtype, "f32", sizeof("f32") - 1u) == 0 ? "f32" : "u32";
        r->nregs = 1u; r->regs[0] = base->regs[idx];
        return r;
    }
    skl2_fail(kc->err, "E_SYNTAX", kc->file, kc->cur_line, "invalid lvalue");
    return NULL;
}

static void compile_assign(KernelCompiler *kc, const char *op, const Skl2Expr *lhs, const Skl2Expr *rhs)
{
    Val *root = NULL;
    int lane = -1;
    Val *dst = eval_lvalue(kc, lhs, &root, &lane);
    if (strcmp(op, "=") == 0)
    {
        eval_into(kc, rhs, dst);
    }
    else
    {
        Skl2Expr bin;
        memset(&bin, 0, sizeof(bin));
        bin.kind = EXPR_BIN;
        char bop[2] = { op[0], '\0' };
        bin.op = skl2_arena_strdup(kc->a, bop);
        bin.a = (Skl2Expr *)lhs;
        bin.b = (Skl2Expr *)rhs;
        eval_into(kc, &bin, dst);
    }
    if (root != NULL)
    {
        if (lane >= 0) root->unset_mask &= (uint8_t)~(1u << (unsigned)lane);
        else root->unset_mask = 0u;
    }
}

static int can_pipeline_loop(const char *var, const Skl2Expr *cond, const Skl2Stmt *step, const Skl2StmtList *body)
{
    if (cond->kind != EXPR_BIN || strcmp(cond->op, "<") != 0 || cond->a->kind != EXPR_IDENT || strcmp(cond->a->sval, var) != 0)
        return 0;
    if (step == NULL || step->kind != STMT_ASSIGN || strcmp(step->op, "+=") != 0 ||
        step->e1->kind != EXPR_IDENT || strcmp(step->e1->sval, var) != 0)
        return 0;
    size_t loads = 0u;
    for (size_t i = 0u; i < body->len; ++i)
    {
        const Skl2Stmt *st = body->items[i];
        if (st->kind == STMT_DECL && st->e1 != NULL && st->e1->kind == EXPR_CALL && find_load_spec(st->e1->sval) != NULL)
            loads++;
        else break;
    }
    return loads >= 1u && loads < body->len;
}

static void emit_step_add(KernelCompiler *kc, Val *dst_v, Val *src_v, const Skl2Expr *step_expr)
{
    push_temps(kc);
    Skl2MetaVal sc;
    if (skl2_try_eval_meta(kc->a, step_expr, &kc->consts, &sc) && sc.kind == META_INT)
    {
        CodeOp *op = emit_op(kc, OP_IADD3_I);
        op->a = dst_v->regs[0]; op->b = src_v->regs[0]; op->imm = (uint32_t)((uint64_t)sc.ival & 0xFFFFFFFFu); op->c = ISA_RZ;
        op_add_r(&op->reads, src_v->regs[0]); op_add_r(&op->writes, dst_v->regs[0]);
    }
    else
    {
        Val *sv = eval_expr(kc, step_expr, NULL);
        CodeOp *op = emit_op(kc, OP_IADD3_R);
        op->a = dst_v->regs[0]; op->b = src_v->regs[0]; op->c = sv->regs[0]; op->d = ISA_RZ;
        op_add_r(&op->reads, src_v->regs[0]); op_add_r(&op->reads, sv->regs[0]); op_add_r(&op->writes, dst_v->regs[0]);
    }
    pop_temps(kc, NULL);
}

static void compile_pipelined_for(KernelCompiler *kc, const Skl2Stmt *st)
{
    size_t load_count = 0u;
    while (load_count < st->body.len)
    {
        const Skl2Stmt *ls = st->body.items[load_count];
        if (ls->kind == STMT_DECL && ls->e1 != NULL && ls->e1->kind == EXPR_CALL && find_load_spec(ls->e1->sval) != NULL)
            load_count++;
        else break;
    }
    push_scope(kc);
    Val *ivar = alloc_val(kc, st->vtype, 0, NULL);
    Val *inext = alloc_val(kc, st->vtype, 0, NULL);
    bind_var(kc, st->name, ivar);
    push_temps(kc);
    eval_into(kc, st->e1, ivar);
    pop_temps(kc, ivar);
    const Skl2Expr *limit_e = st->e2->b;
    const Skl2Expr *step_e = st->step->e2;
    Skl2Map bank0, bank1;
    skl2_map_init(&bank0);
    skl2_map_init(&bank1);
    for (size_t i = 0u; i < load_count; ++i)
    {
        const Skl2Stmt *ls = st->body.items[i];
        skl2_map_set(&bank0, ls->name, alloc_val(kc, ls->vtype, 0, NULL));
        skl2_map_set(&bank1, ls->name, alloc_val(kc, ls->vtype, 0, NULL));
    }
    const char *lbl_loop = new_label(kc, "PLOOP");
    const char *lbl_epi0 = new_label(kc, "PEPI0");
    const char *lbl_epi1 = new_label(kc, "PEPI1");
    const char *lbl_end = new_label(kc, "PEND");
    uint32_t bar = 0u; const char *lbl_reconv = NULL;
    begin_bssy(kc, &bar, &lbl_reconv);
    push_temps(kc);
    Skl2Expr init_cmp;
    memset(&init_cmp, 0, sizeof(init_cmp));
    Skl2Expr var_id;
    memset(&var_id, 0, sizeof(var_id));
    var_id.kind = EXPR_IDENT; var_id.sval = st->name;
    init_cmp.kind = EXPR_BIN; init_cmp.op = "<"; init_cmp.a = &var_id; init_cmp.b = (Skl2Expr *)limit_e;
    uint32_t p_init = eval_cond(kc, &init_cmp, 0u);
    CodeOp *b0 = emit_op(kc, OP_BRA);
    b0->pred = p_init; b0->pred_neg = 1; op_add_pr(&b0->preads, p_init); b0->is_branch = 1u; b0->target_label = lbl_end;
    pop_temps(kc, NULL);

    kc->batch_counter++;
    uint32_t bid0 = kc->batch_counter;
    push_temps(kc);
    for (size_t i = 0u; i < load_count; ++i)
    {
        const Skl2Stmt *ls = st->body.items[i];
        kc->cur_line = ls->line;
        check_arity(kc, ls->e1->sval, ls->e1->arg_count);
        emit_load_call(kc, ls->e1->sval, ls->e1->args, (Val *)skl2_map_get(&bank0, ls->name), 4, bid0);
    }
    pop_temps(kc, NULL);
    emit_step_add(kc, inext, ivar, step_e);
    emit_label(kc, lbl_loop);

    Skl2Map *cur_banks[2] = { &bank0, &bank1 };
    Skl2Map *nxt_banks[2] = { &bank1, &bank0 };
    int8_t cur_bars[2] = { 4, 5 };
    int8_t nxt_bars[2] = { 5, 4 };
    const char *epi_lbls[2] = { lbl_epi0, lbl_epi1 };
    for (int phase = 0; phase < 2; ++phase)
    {
        push_temps(kc);
        uint32_t p_chk = eval_cmp_val(kc, inext, limit_e, "<", 0u);
        CodeOp *be = emit_op(kc, OP_BRA);
        be->pred = p_chk; be->pred_neg = 1; op_add_pr(&be->preads, p_chk); be->is_branch = 1u; be->target_label = epi_lbls[phase];
        pop_temps(kc, NULL);

        kc->batch_counter++;
        uint32_t bid = kc->batch_counter;
        Val *saved = (Val *)skl2_map_get(&kc->scopes[kc->scope_depth - 1u], st->name);
        skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, inext);
        push_temps(kc);
        for (size_t i = 0u; i < load_count; ++i)
        {
            const Skl2Stmt *ls = st->body.items[i];
            kc->cur_line = ls->line;
            check_arity(kc, ls->e1->sval, ls->e1->arg_count);
            emit_load_call(kc, ls->e1->sval, ls->e1->args, (Val *)skl2_map_get(nxt_banks[phase], ls->name), nxt_bars[phase], bid);
        }
        pop_temps(kc, NULL);
        skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, saved);

        UnsetSnap *psnap = NULL;
        size_t psnap_n = snap_unset_masks(kc, &psnap);
        push_scope(kc);
        for (size_t i = 0u; i < cur_banks[phase]->len; ++i)
        {
            const char *nm = cur_banks[phase]->order[i];
            bind_var(kc, nm, (Val *)skl2_map_get(cur_banks[phase], nm));
        }
        push_scope(kc);
        size_t start_idx = kc->op_len;
        kc->loop_end_stack[kc->loop_depth++] = "__PIPELINE__";
        for (size_t i = load_count; i < st->body.len; ++i) compile_stmt(kc, st->body.items[i]);
        kc->loop_depth--;
        RegSet bregs; rset_clear(&bregs);
        for (size_t i = 0u; i < cur_banks[phase]->len; ++i)
            op_add_val(&bregs, (Val *)skl2_map_get(cur_banks[phase], cur_banks[phase]->order[i]));
        for (size_t oi = start_idx; oi < kc->op_len; ++oi)
        {
            if (kc->ops[oi]->kind != OP_LABEL && rset_intersects(&kc->ops[oi]->reads, &bregs))
            {
                kc->ops[oi]->forced_wait |= (uint8_t)(1u << (unsigned)cur_bars[phase]);
                break;
            }
        }
        pop_scope(kc);
        skl2_map_free(&kc->scopes[--kc->scope_depth]);
        for (size_t i = 0u; i < psnap_n; ++i) psnap[i].val->unset_mask = psnap[i].mask;
        free(psnap);

        CodeOp *mv = emit_op(kc, OP_MOV_R);
        mv->a = ivar->regs[0]; mv->b = inext->regs[0];
        op_add_r(&mv->reads, inext->regs[0]); op_add_r(&mv->writes, ivar->regs[0]);
        emit_step_add(kc, inext, ivar, step_e);
    }
    CodeOp *bl = emit_op(kc, OP_BRA); bl->is_branch = 1u; bl->target_label = lbl_loop;

    for (int phase = 0; phase < 2; ++phase)
    {
        emit_label(kc, epi_lbls[phase]);
        UnsetSnap *psnap = NULL;
        size_t psnap_n = snap_unset_masks(kc, &psnap);
        push_scope(kc);
        for (size_t i = 0u; i < cur_banks[phase]->len; ++i)
        {
            const char *nm = cur_banks[phase]->order[i];
            bind_var(kc, nm, (Val *)skl2_map_get(cur_banks[phase], nm));
        }
        push_scope(kc);
        size_t start_idx = kc->op_len;
        kc->loop_end_stack[kc->loop_depth++] = "__PIPELINE__";
        for (size_t i = load_count; i < st->body.len; ++i) compile_stmt(kc, st->body.items[i]);
        kc->loop_depth--;
        RegSet bregs; rset_clear(&bregs);
        for (size_t i = 0u; i < cur_banks[phase]->len; ++i)
            op_add_val(&bregs, (Val *)skl2_map_get(cur_banks[phase], cur_banks[phase]->order[i]));
        for (size_t oi = start_idx; oi < kc->op_len; ++oi)
        {
            if (kc->ops[oi]->kind != OP_LABEL && rset_intersects(&kc->ops[oi]->reads, &bregs))
            {
                kc->ops[oi]->forced_wait |= (uint8_t)(1u << (unsigned)cur_bars[phase]);
                break;
            }
        }
        pop_scope(kc);
        skl2_map_free(&kc->scopes[--kc->scope_depth]);
        for (size_t i = 0u; i < psnap_n; ++i) psnap[i].val->unset_mask = psnap[i].mask;
        free(psnap);
        if (phase == 0)
        {
            CodeOp *be = emit_op(kc, OP_BRA); be->is_branch = 1u; be->target_label = lbl_end;
        }
    }
    end_bssy(kc, lbl_end, bar, lbl_reconv);
    for (size_t i = 0u; i < bank0.len; ++i)
    {
        Val *v0 = (Val *)skl2_map_get(&bank0, bank0.order[i]);
        ra_free_regs(&kc->alloc, v0->regs, v0->nregs);
    }
    for (size_t i = 0u; i < bank1.len; ++i)
    {
        Val *v1 = (Val *)skl2_map_get(&bank1, bank1.order[i]);
        ra_free_regs(&kc->alloc, v1->regs, v1->nregs);
    }
    ra_free_regs(&kc->alloc, inext->regs, inext->nregs);
    skl2_map_free(&bank0);
    skl2_map_free(&bank1);
    pop_scope(kc);
}

static void collect_stmt_uses(const Skl2Stmt *st, Skl2Map *used_idents, Skl2Map *used_srs);

static void collect_expr_uses(const Skl2Expr *e, Skl2Map *used_idents, Skl2Map *used_srs)
{
    if (e == NULL) return;
    if (e->kind == EXPR_IDENT)
    {
        skl2_map_set(used_idents, e->sval, (void *)1);
        return;
    }
    if (e->kind == EXPR_CALL)
    {
        if (is_sr_call(e->sval))
        {
            skl2_map_set(used_srs, e->sval, (void *)1);
            if (strcmp(e->sval, "warp_id") == 0) skl2_map_set(used_srs, "tid_x", (void *)1);
        }
        for (size_t i = 0u; i < e->arg_count; ++i) collect_expr_uses(e->args[i], used_idents, used_srs);
        return;
    }
    collect_expr_uses(e->a, used_idents, used_srs);
    collect_expr_uses(e->b, used_idents, used_srs);
    collect_expr_uses(e->c, used_idents, used_srs);
}

static void collect_stmt_uses(const Skl2Stmt *st, Skl2Map *used_idents, Skl2Map *used_srs)
{
    if (st == NULL) return;
    collect_expr_uses(st->e1, used_idents, used_srs);
    collect_expr_uses(st->e2, used_idents, used_srs);
    collect_expr_uses(st->e3, used_idents, used_srs);
    if (st->step != NULL) collect_stmt_uses(st->step, used_idents, used_srs);
    for (size_t i = 0u; i < st->body.len; ++i) collect_stmt_uses(st->body.items[i], used_idents, used_srs);
    for (size_t i = 0u; i < st->else_body.len; ++i) collect_stmt_uses(st->else_body.items[i], used_idents, used_srs);
}

static void compile_scoped_stmts(KernelCompiler *kc, const Skl2StmtList *stmts)
{
    Skl2Map last_local;
    skl2_map_init(&last_local);
    for (size_t idx = 0u; idx < stmts->len; ++idx)
    {
        Skl2Map ui, us;
        skl2_map_init(&ui); skl2_map_init(&us);
        collect_stmt_uses(stmts->items[idx], &ui, &us);
        for (size_t i = 0u; i < ui.len; ++i)
            skl2_map_set(&last_local, ui.order[i], (void *)(uintptr_t)(idx + 1u));
        skl2_map_free(&ui); skl2_map_free(&us);
    }
    for (size_t idx = 0u; idx < stmts->len; ++idx)
    {
        compile_stmt(kc, stmts->items[idx]);
        Skl2Map *frame = &kc->scopes[kc->scope_depth - 1u];
        Skl2Vec to_del; skl2_vec_init(&to_del);
        for (size_t i = 0u; i < frame->len; ++i)
        {
            const char *vn = frame->order[i];
            uintptr_t last = (uintptr_t)skl2_map_get(&last_local, vn);
            if (last <= idx + 1u) skl2_vec_push(&to_del, (void *)vn);
        }
        for (size_t i = 0u; i < to_del.len; ++i)
        {
            const char *vn = (const char *)to_del.items[i];
            Val *v = (Val *)skl2_map_get(frame, vn);
            skl2_map_del(frame, vn);
            if (v != NULL) free_if_unreferenced(kc, v);
        }
        skl2_vec_free(&to_del);
    }
    skl2_map_free(&last_local);
}

static void compile_stmt(KernelCompiler *kc, const Skl2Stmt *st)
{
    if (st->line > 0) kc->cur_line = st->line;
    if (st->kind == STMT_SHARED)
    {
        int64_t cnt = const_int(kc, st->e1, "shared array size");
        uint32_t eb = 4u * (uint32_t)type_regs(st->vtype);
        uint32_t align = eb > 4u ? eb : 4u;
        uint32_t off = (kc->smem_bytes + align - 1u) / align * align;
        SmemEntry *se = (SmemEntry *)skl2_arena_alloc(kc->a, sizeof(SmemEntry));
        se->offset = off; se->vtype = st->vtype; se->elem_bytes = eb; se->count = (uint32_t)cnt;
        skl2_map_set(&kc->smem, st->name, se);
        kc->smem_bytes = off + (uint32_t)cnt * eb;
    }
    else if (st->kind == STMT_RETURN)
    {
        if (kc->has_preexit)
        {
            CodeOp *op = emit_op(kc, OP_BRA); op->is_branch = 1u; op->target_label = kc->epilogue_label;
        }
        else
        {
            CodeOp *op = emit_op(kc, OP_EXIT); op->is_exit = 1u;
        }
    }
    else if (st->kind == STMT_UNROLL)
    {
        int64_t sv = const_int(kc, st->e1, "unroll start");
        int64_t ev = const_int(kc, st->e2, "unroll end");
        int had = skl2_map_has(&kc->consts, st->name);
        void *old = skl2_map_get(&kc->consts, st->name);
        for (int64_t iv = sv; iv < ev; ++iv)
        {
            Skl2MetaVal *mv = (Skl2MetaVal *)skl2_arena_alloc(kc->a, sizeof(Skl2MetaVal));
            mv->kind = META_INT; mv->ival = iv;
            skl2_map_set(&kc->consts, st->name, mv);
            push_scope(kc);
            for (size_t i = 0u; i < st->body.len; ++i) compile_stmt(kc, st->body.items[i]);
            pop_scope(kc);
        }
        if (had) skl2_map_set(&kc->consts, st->name, old);
        else skl2_map_del(&kc->consts, st->name);
    }
    else if (st->kind == STMT_DECL)
    {
        if (st->e1 != NULL && !skl2_map_has(&kc->assigned_vars, st->name) &&
            st->e1->kind == EXPR_CALL && is_sr_call(st->e1->sval) && strcmp(st->vtype, "u32") == 0)
        {
            check_arity(kc, st->e1->sval, st->e1->arg_count);
            bind_var(kc, st->name, get_sr(kc, st->e1->sval));
            return;
        }
        Val *v = alloc_val(kc, st->vtype, 0, NULL);
        v->unset_mask = st->e1 == NULL ? (uint8_t)((1u << v->nregs) - 1u) : 0u;
        bind_var(kc, st->name, v);
        if (st->e1 != NULL)
        {
            push_temps(kc);
            eval_into(kc, st->e1, v);
            pop_temps(kc, v);
        }
    }
    else if (st->kind == STMT_ASSIGN)
    {
        push_temps(kc);
        compile_assign(kc, st->op, st->e1, st->e2);
        pop_temps(kc, NULL);
    }
    else if (st->kind == STMT_EXPR)
    {
        push_temps(kc);
        (void)eval_expr(kc, st->e1, NULL);
        pop_temps(kc, NULL);
    }
    else if (st->kind == STMT_IF)
    {
        Skl2MetaVal cv;
        if (skl2_try_eval_meta(kc->a, st->e1, &kc->consts, &cv))
        {
            int truthy = (cv.kind == META_INT && cv.ival != 0) || (cv.kind == META_FLOAT && cv.fval != 0.0);
            push_scope(kc);
            compile_scoped_stmts(kc, truthy ? &st->body : &st->else_body);
            pop_scope(kc);
        }
        else
        {
            compile_runtime_if(kc, st->e1, &st->body, &st->else_body);
        }
    }
    else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
    {
        if (st->kind == STMT_PIPELINE_FOR)
        {
            if (!can_pipeline_loop(st->name, st->e2, st->step, &st->body))
                skl2_fail(kc->err, "E_PIPELINE_SHAPE", kc->file, kc->cur_line, "pipeline for (%s) requires cond '%s < N', step '%s += S', and >=1 leading load decl followed by compute", st->name, st->name, st->name);
            compile_pipelined_for(kc, st);
            return;
        }
        push_scope(kc);
        Val *ivar = alloc_val(kc, st->vtype, 0, NULL);
        bind_var(kc, st->name, ivar);
        push_temps(kc);
        eval_into(kc, st->e1, ivar);
        pop_temps(kc, ivar);
        const char *lbl_head = new_label(kc, "LOOP");
        const char *lbl_end = new_label(kc, "ENDLOOP");
        uint32_t bar = 0u; const char *lbl_reconv = NULL;
        begin_bssy(kc, &bar, &lbl_reconv);
        emit_branch_cond(kc, st->e2, lbl_end, 0);
        emit_label(kc, lbl_head);
        UnsetSnap *snap = NULL;
        size_t snap_n = snap_unset_masks(kc, &snap);
        kc->loop_end_stack[kc->loop_depth++] = lbl_end;
        push_scope(kc);
        compile_scoped_stmts(kc, &st->body);
        pop_scope(kc);
        kc->loop_depth--;
        for (size_t i = 0u; i < snap_n; ++i) snap[i].val->unset_mask = snap[i].mask;
        free(snap);
        push_temps(kc);
        compile_stmt(kc, st->step);
        pop_temps(kc, NULL);
        emit_branch_cond(kc, st->e2, lbl_head, 1);
        end_bssy(kc, lbl_end, bar, lbl_reconv);
        pop_scope(kc);
    }
    else if (st->kind == STMT_WHILE)
    {
        const char *lbl_head = new_label(kc, "WLOOP");
        const char *lbl_end = new_label(kc, "WEND");
        uint32_t bar = 0u; const char *lbl_reconv = NULL;
        begin_bssy(kc, &bar, &lbl_reconv);
        Skl2MetaVal cv;
        int has_cv = skl2_try_eval_meta(kc->a, st->e1, &kc->consts, &cv);
        int truthy = has_cv && ((cv.kind == META_INT && cv.ival != 0) || (cv.kind == META_FLOAT && cv.fval != 0.0));
        if (!has_cv) emit_branch_cond(kc, st->e1, lbl_end, 0);
        else if (!truthy) { end_bssy(kc, lbl_end, bar, lbl_reconv); return; }
        emit_label(kc, lbl_head);
        UnsetSnap *snap = NULL;
        size_t snap_n = snap_unset_masks(kc, &snap);
        kc->loop_end_stack[kc->loop_depth++] = lbl_end;
        push_scope(kc);
        compile_scoped_stmts(kc, &st->body);
        pop_scope(kc);
        kc->loop_depth--;
        for (size_t i = 0u; i < snap_n; ++i) snap[i].val->unset_mask = snap[i].mask;
        free(snap);
        if (has_cv)
        {
            CodeOp *b = emit_op(kc, OP_BRA); b->is_branch = 1u; b->target_label = lbl_head;
        }
        else emit_branch_cond(kc, st->e1, lbl_head, 1);
        end_bssy(kc, lbl_end, bar, lbl_reconv);
    }
    else if (st->kind == STMT_BREAK)
    {
        if (kc->loop_depth == 0u) skl2_fail(kc->err, "E_BREAK", kc->file, kc->cur_line, "break statement outside of loop");
        if (strcmp(kc->loop_end_stack[kc->loop_depth - 1u], "__PIPELINE__") == 0)
            skl2_fail(kc->err, "E_PIPELINE_BREAK", kc->file, kc->cur_line, "break is not allowed inside pipeline for");
        CodeOp *b = emit_op(kc, OP_BRA); b->is_branch = 1u; b->target_label = kc->loop_end_stack[kc->loop_depth - 1u];
    }
    else
    {
        skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported statement kind");
    }
}

static int body_has_call(const Skl2StmtList *stmts, const char *n1, const char *n2);

static int expr_has_call_2(const Skl2Expr *e, const char *n1, const char *n2)
{
    if (e == NULL) return 0;
    if (e->kind == EXPR_CALL)
    {
        if (strcmp(e->sval, n1) == 0 || strcmp(e->sval, n2) == 0) return 1;
        for (size_t i = 0u; i < e->arg_count; ++i) if (expr_has_call_2(e->args[i], n1, n2)) return 1;
        return 0;
    }
    return expr_has_call_2(e->a, n1, n2) || expr_has_call_2(e->b, n1, n2) || expr_has_call_2(e->c, n1, n2);
}

static int body_has_call(const Skl2StmtList *stmts, const char *n1, const char *n2)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        if (expr_has_call_2(st->e1, n1, n2) || expr_has_call_2(st->e2, n1, n2) || expr_has_call_2(st->e3, n1, n2)) return 1;
        if (body_has_call(&st->body, n1, n2) || body_has_call(&st->else_body, n1, n2)) return 1;
    }
    return 0;
}

static void collect_assigned_stmts(const Skl2StmtList *stmts, Skl2Map *assigned)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_ASSIGN)
        {
            const Skl2Expr *lhs = st->e1;
            while (lhs != NULL && (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD)) lhs = lhs->a;
            if (lhs != NULL && lhs->kind == EXPR_IDENT) skl2_map_set(assigned, lhs->sval, (void *)1);
        }
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            skl2_map_set(assigned, st->name, (void *)1);
        }
        collect_assigned_stmts(&st->body, assigned);
        collect_assigned_stmts(&st->else_body, assigned);
    }
}

static void list_schedule_block(CodeOp **block, size_t n, CodeOp **out)
{
    if (n <= 2u)
    {
        for (size_t i = 0u; i < n; ++i) out[i] = block[i];
        return;
    }
    typedef struct Edge { size_t to; int lat; struct Edge *next; } Edge;
    Edge **adj = (Edge **)calloc(n, sizeof(Edge *));
    size_t max_edges = n * (n - 1u) / 2u;
    Edge *epool = (Edge *)malloc((max_edges > 0u ? max_edges : 1u) * sizeof(Edge));
    size_t eused = 0u;
    int *indeg = (int *)calloc(n, sizeof(int));
    for (size_t i = 0u; i < n; ++i)
    {
        const CodeOp *oi = block[i];
        for (size_t j = i + 1u; j < n; ++j)
        {
            const CodeOp *oj = block[j];
            int lat = 0;
            if (rset_intersects(&oi->writes, &oj->reads) || (oi->uwrites & oj->ureads) != 0u)
            {
                if (oi->var_lat) lat = !rset_empty(&oi->mem_addr_reads) ? 20 : 14;
                else if (oi->pipe == PIPE_FP32 && oj->pipe == PIPE_FP32) lat = 4;
                else if (rset_intersects(&oj->mem_addr_reads, &oi->writes)) lat = (int)oi->fixed_lat + 1;
                else if (oj->pipe == PIPE_MMA && oi->pipe != PIPE_MMA) lat = (int)oi->fixed_lat + 3;
                else lat = (int)oi->fixed_lat;
            }
            if ((oi->pwrites & oj->preads) != 0u && lat < 13) lat = 13;
            if (rset_intersects(&oi->reads, &oj->writes) || (oi->ureads & oj->uwrites) != 0u || (oi->preads & oj->pwrites) != 0u)
            {
                int w = (rset_intersects(&oi->mem_addr_reads, &oj->writes) || (oi->var_lat && rset_intersects(&oi->reads, &oj->writes))) ? 6 : 1;
                if (w > lat) lat = w;
            }
            if (rset_intersects(&oi->writes, &oj->writes) || (oi->uwrites & oj->uwrites) != 0u || (oi->pwrites & oj->pwrites) != 0u)
                if (lat < 1) lat = 1;
            if ((oi->is_store && (oj->is_store || oj->var_lat)) || (oi->var_lat && oj->is_store))
                if (lat < 1) lat = 1;
            if (oi->forced_wr >= 0 && oj->forced_wr >= 0 && oi->forced_wr != oj->forced_wr)
                if (lat < 1) lat = 1;
            if (lat > 0)
            {
                Edge *e = &epool[eused++];
                e->to = j; e->lat = lat; e->next = adj[i]; adj[i] = e;
                indeg[j]++;
            }
        }
    }
    int *height = (int *)malloc(n * sizeof(int));
    for (size_t i = n; i > 0u; --i)
    {
        size_t idx = i - 1u;
        int h = 1;
        for (Edge *e = adj[idx]; e != NULL; e = e->next)
            if (e->lat + height[e->to] > h) h = e->lat + height[e->to];
        height[idx] = h;
    }
    size_t *ready = (size_t *)malloc(n * sizeof(size_t));
    size_t rlen = 0u;
    int *earliest = (int *)calloc(n, sizeof(int));
    for (size_t i = 0u; i < n; ++i) if (indeg[i] == 0) ready[rlen++] = i;
    int cur_cycle = 0;
    size_t out_n = 0u;
    while (rlen > 0u)
    {
        size_t best_pos = 0u;
        for (size_t pos = 1u; pos < rlen; ++pos)
        {
            size_t ci = ready[pos], bi = ready[best_pos];
            int cw = earliest[ci] > cur_cycle ? earliest[ci] - cur_cycle : 0;
            int bw = earliest[bi] > cur_cycle ? earliest[bi] - cur_cycle : 0;
            int cl = (block[ci]->var_lat && !block[ci]->is_store) ? 0 : 1;
            int bl = (block[bi]->var_lat && !block[bi]->is_store) ? 0 : 1;
            int better = 0;
            if (cw != bw) better = cw < bw;
            else if (cl != bl) better = cl < bl;
            else if (height[ci] != height[bi]) better = height[ci] > height[bi];
            else better = ci < bi;
            if (better) best_pos = pos;
        }
        size_t chosen = ready[best_pos];
        if (best_pos + 1u < rlen) memmove(&ready[best_pos], &ready[best_pos + 1u], (rlen - best_pos - 1u) * sizeof(size_t));
        rlen--;
        out[out_n++] = block[chosen];
        int issue_cyc = cur_cycle > earliest[chosen] ? cur_cycle : earliest[chosen];
        for (Edge *e = adj[chosen]; e != NULL; e = e->next)
        {
            if (issue_cyc + e->lat > earliest[e->to]) earliest[e->to] = issue_cyc + e->lat;
            indeg[e->to]--;
            if (indeg[e->to] == 0) ready[rlen++] = e->to;
        }
        cur_cycle = issue_cyc + 1;
    }
    free(adj); free(epool); free(indeg); free(height); free(ready); free(earliest);
}

static void reorder_ops(KernelCompiler *kc)
{
    if (kc->op_len == 0u) return;
    CodeOp **out = (CodeOp **)malloc(kc->op_len * sizeof(CodeOp *));
    size_t olen = 0u, bstart = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i)
    {
        CodeOp *op = kc->ops[i];
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar || op->forced_wait != 0u)
        {
            if (i > bstart)
            {
                list_schedule_block(kc->ops + bstart, i - bstart, out + olen);
                olen += i - bstart;
            }
            out[olen++] = op;
            bstart = i + 1u;
        }
    }
    if (kc->op_len > bstart)
    {
        list_schedule_block(kc->ops + bstart, kc->op_len - bstart, out + olen);
        olen += kc->op_len - bstart;
    }
    memcpy(kc->ops, out, olen * sizeof(CodeOp *));
    free(out);
}

static Skl2Insn encode_one_op(const CodeOp *op, int64_t delta)
{
    uint32_t st = op->stall < op->min_stall ? op->min_stall : op->stall;
    switch (op->kind)
    {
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
    case OP_CS2R_GT: return isa_encode_cs2r_globaltimer(op->a, st, op->wait);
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

static CodeOp *make_nop_op(Skl2Arena *a, uint8_t wait, uint8_t stall)
{
    CodeOp *nop = (CodeOp *)skl2_arena_alloc(a, sizeof(CodeOp));
    nop->kind = OP_NOP; nop->pred = ISA_PT; nop->wr = 7u; nop->rd = 7u;
    nop->wait = wait; nop->forced_wait = wait; nop->stall = stall; nop->yield_flag = 1u;
    return nop;
}

static Skl2Insn *schedule_and_encode(KernelCompiler *kc, size_t *out_count)
{
    reorder_ops(kc);
    int8_t reg_bar[256];
    int8_t ureg_bar[SKL2_UREG_LIMIT];
    uint8_t rd_bar[256];
    uint32_t bar_batch[SKL2_BAR_COUNT];
    int has_bar_batch[SKL2_BAR_COUNT];
    uint32_t bar_count[SKL2_BAR_COUNT];
    for (int i = 0; i < 256; ++i) { reg_bar[i] = -1; rd_bar[i] = 0u; }
    for (uint32_t i = 0u; i < SKL2_UREG_LIMIT; ++i) ureg_bar[i] = -1;
    for (uint32_t i = 0u; i < SKL2_BAR_COUNT; ++i) { bar_batch[i] = 0u; has_bar_batch[i] = 0; bar_count[i] = 0u; }

    int has_forced = 0, reserve_sb0 = 0;
    for (size_t i = 0u; i < kc->op_len; ++i)
    {
        if (kc->ops[i]->forced_wr >= 4) has_forced = 1;
        if (kc->ops[i]->forced_wr == 0) reserve_sb0 = 1;
    }
    uint32_t dyn_bars = has_forced ? 4u : 6u;
    uint32_t rd_slot = dyn_bars - 1u;
    uint32_t wr_bars = dyn_bars - 1u;
    uint32_t min_wr = reserve_sb0 ? 1u : 0u;
    uint32_t bar_cap = 28u;
    uint32_t next_bar = min_wr;

    Skl2Vec real_ops;
    skl2_vec_init(&real_ops);

    for (size_t i = 0u; i < kc->op_len; ++i)
    {
        CodeOp *op = kc->ops[i];
        uint8_t all_b = 0u;
        for (int r = 0; r < 255; ++r)
        {
            if (reg_bar[r] >= 0) all_b |= (uint8_t)(1u << (unsigned)reg_bar[r]);
            all_b |= rd_bar[r];
        }
        for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
            if (ureg_bar[u] >= 0) all_b |= (uint8_t)(1u << (unsigned)ureg_bar[u]);

        if (op->kind == OP_LABEL)
        {
            uint8_t pending_dyn = (uint8_t)(all_b & (has_forced ? 0x0Fu : 0x3Fu));
            if (pending_dyn != 0u)
            {
                CodeOp *prev = real_ops.len > 0u ? (CodeOp *)real_ops.items[real_ops.len - 1u] : NULL;
                if (prev != NULL && prev->kind != OP_LABEL && prev->preads == 0u && !prev->var_lat && rset_empty(&prev->mem_addr_reads) && !prev->is_branch)
                    prev->wait |= pending_dyn;
                else
                    skl2_vec_push(&real_ops, make_nop_op(kc->a, pending_dyn, 1u));
            }
            uint8_t cmask = has_forced ? 0x0Fu : 0x3Fu;
            for (int r = 0; r < 255; ++r)
            {
                if (reg_bar[r] >= 0 && (cmask & (1u << (unsigned)reg_bar[r])) != 0u) reg_bar[r] = -1;
                rd_bar[r] &= (uint8_t)~cmask;
            }
            for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
                if (ureg_bar[u] >= 0 && (cmask & (1u << (unsigned)ureg_bar[u])) != 0u) ureg_bar[u] = -1;
            for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b)
                if ((cmask & (1u << b)) != 0u) { has_bar_batch[b] = 0; bar_count[b] = 0u; }
            skl2_vec_push(&real_ops, op);
            continue;
        }
        uint8_t wait_mask = op->forced_wait;
        RegSet rw = op->reads;
        rset_or(&rw, &op->writes);
        for (int r = 0; r < 255; ++r)
        {
            if (reg_bar[r] >= 0 && rset_has(&rw, (uint32_t)r)) wait_mask |= (uint8_t)(1u << (unsigned)reg_bar[r]);
            if (rd_bar[r] != 0u && rset_has(&op->writes, (uint32_t)r)) wait_mask |= rd_bar[r];
        }
        uint64_t urw = op->ureads | op->uwrites;
        for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
            if (ureg_bar[u] >= 0 && (urw & (1ull << u)) != 0u) wait_mask |= (uint8_t)(1u << (unsigned)ureg_bar[u]);
        if ((op->is_bar && op->forced_wr != 0) || (op->is_exit && op->preads == 0u))
        {
            wait_mask |= all_b;
        }
        else if (op->is_branch)
        {
            uint8_t pending_b = (uint8_t)(all_b & (has_forced ? 0x0Fu : 0x3Fu));
            if (op->preads == 0u) wait_mask |= pending_b;
            else if (pending_b != 0u)
            {
                skl2_vec_push(&real_ops, make_nop_op(kc->a, pending_b, 1u));
                for (int r = 0; r < 255; ++r)
                {
                    if (reg_bar[r] >= 0 && (pending_b & (1u << (unsigned)reg_bar[r])) != 0u) reg_bar[r] = -1;
                    rd_bar[r] &= (uint8_t)~pending_b;
                }
                for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
                    if (ureg_bar[u] >= 0 && (pending_b & (1u << (unsigned)ureg_bar[u])) != 0u) ureg_bar[u] = -1;
                for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b)
                    if ((pending_b & (1u << b)) != 0u) { has_bar_batch[b] = 0; bar_count[b] = 0u; }
            }
        }
        if (op->var_lat)
        {
            uint32_t b = 0u;
            if (op->forced_wr >= 0)
            {
                b = (uint32_t)op->forced_wr;
                if (!(op->batch_id != 0u && has_bar_batch[b] && bar_batch[b] == op->batch_id) && (all_b & (1u << b)) != 0u)
                    wait_mask |= (uint8_t)(1u << b);
            }
            else
            {
                int found = 0;
                uint32_t span = wr_bars - min_wr;
                for (uint32_t step = 0u; step < span; ++step)
                {
                    uint32_t cand = min_wr + ((next_bar - min_wr + step) % span);
                    if (bar_count[cand] == 0u && (wait_mask & (1u << cand)) == 0u)
                    {
                        b = cand; next_bar = min_wr + ((cand - min_wr + 1u) % span); found = 1; break;
                    }
                }
                if (!found)
                {
                    for (uint32_t cand = wr_bars; cand > min_wr; --cand)
                    {
                        uint32_t c = cand - 1u;
                        if (bar_count[c] < bar_cap && (wait_mask & (1u << c)) == 0u)
                        {
                            b = c; found = 1; break;
                        }
                    }
                }
                if (!found)
                {
                    b = next_bar; next_bar = min_wr + ((next_bar - min_wr + 1u) % span);
                    wait_mask |= (uint8_t)(1u << b);
                }
            }
            op->wr = (uint8_t)b;
        }
        if (!rset_empty(&op->mem_addr_reads))
        {
            if (bar_count[rd_slot] >= bar_cap && (wait_mask & (1u << rd_slot)) == 0u)
                wait_mask |= (uint8_t)(1u << rd_slot);
            op->rd = (uint8_t)rd_slot;
        }
        uint8_t self_conflict = 0u;
        if (op->var_lat && (wait_mask & (1u << op->wr)) != 0u) self_conflict |= (uint8_t)(1u << op->wr);
        if (!rset_empty(&op->mem_addr_reads) && (wait_mask & (1u << op->rd)) != 0u) self_conflict |= (uint8_t)(1u << op->rd);
        if (self_conflict != 0u)
        {
            skl2_vec_push(&real_ops, make_nop_op(kc->a, self_conflict, 1u));
            wait_mask &= (uint8_t)~self_conflict;
            for (int r = 0; r < 255; ++r)
            {
                if (reg_bar[r] >= 0 && (self_conflict & (1u << (unsigned)reg_bar[r])) != 0u) reg_bar[r] = -1;
                rd_bar[r] &= (uint8_t)~self_conflict;
            }
            for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
                if (ureg_bar[u] >= 0 && (self_conflict & (1u << (unsigned)ureg_bar[u])) != 0u) ureg_bar[u] = -1;
            for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b)
                if ((self_conflict & (1u << b)) != 0u) { has_bar_batch[b] = 0; bar_count[b] = 0u; }
        }
        op->wait = wait_mask;
        if (wait_mask != 0u && op->preads == 0u)
        {
            for (int r = 0; r < 255; ++r)
            {
                if (reg_bar[r] >= 0 && (wait_mask & (1u << (unsigned)reg_bar[r])) != 0u) reg_bar[r] = -1;
                rd_bar[r] &= (uint8_t)~wait_mask;
            }
            for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
                if (ureg_bar[u] >= 0 && (wait_mask & (1u << (unsigned)ureg_bar[u])) != 0u) ureg_bar[u] = -1;
            for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b)
                if ((wait_mask & (1u << b)) != 0u) { has_bar_batch[b] = 0; bar_count[b] = 0u; }
        }
        if (op->var_lat)
        {
            for (int r = 0; r < 255; ++r)
            {
                if (rset_has(&op->writes, (uint32_t)r)) reg_bar[r] = (int8_t)op->wr;
                if (rset_empty(&op->mem_addr_reads) && rset_has(&op->reads, (uint32_t)r))
                    rd_bar[r] |= (uint8_t)(1u << op->wr);
            }
            for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
                if ((op->uwrites & (1ull << u)) != 0u) ureg_bar[u] = (int8_t)op->wr;
            bar_batch[op->wr] = op->batch_id;
            has_bar_batch[op->wr] = op->batch_id != 0u ? 1 : 0;
            bar_count[op->wr]++;
        }
        if (!rset_empty(&op->mem_addr_reads))
        {
            for (int r = 0; r < 255; ++r)
                if (rset_has(&op->mem_addr_reads, (uint32_t)r)) rd_bar[r] |= (uint8_t)(1u << op->rd);
            bar_count[op->rd]++;
        }
        skl2_vec_push(&real_ops, op);
    }

    int ready_r_has[256], ready_r_cyc[256], ready_r_lat[256];
    PipeKind ready_r_pipe[256];
    int war_ready_r[256];
    int ready_ur_has[SKL2_UREG_LIMIT], ready_ur_cyc[SKL2_UREG_LIMIT], ready_ur_lat[SKL2_UREG_LIMIT];
    int war_ready_ur[SKL2_UREG_LIMIT];
    int ready_p[SKL2_PRED_LIMIT];
    int bar_issue_has[SKL2_BAR_COUNT], bar_issue_cyc[SKL2_BAR_COUNT];
    memset(ready_r_has, 0, sizeof(ready_r_has));
    memset(war_ready_r, 0, sizeof(war_ready_r));
    memset(ready_ur_has, 0, sizeof(ready_ur_has));
    memset(war_ready_ur, 0, sizeof(war_ready_ur));
    memset(ready_p, 0, sizeof(ready_p));
    memset(bar_issue_has, 0, sizeof(bar_issue_has));
    int cur_cycle = 0;
    CodeOp *last_real = NULL;
    Skl2Vec sched_ops;
    skl2_vec_init(&sched_ops);

    for (size_t i = 0u; i < real_ops.len; ++i)
    {
        CodeOp *op = (CodeOp *)real_ops.items[i];
        if (op->kind == OP_LABEL)
        {
            if (last_real != NULL && last_real->stall < 6u) last_real->stall = 6u;
            memset(ready_r_has, 0, sizeof(ready_r_has));
            memset(war_ready_r, 0, sizeof(war_ready_r));
            memset(ready_ur_has, 0, sizeof(ready_ur_has));
            memset(war_ready_ur, 0, sizeof(war_ready_ur));
            memset(ready_p, 0, sizeof(ready_p));
            cur_cycle += 6;
            last_real = NULL;
            skl2_vec_push(&sched_ops, op);
            continue;
        }
        int need = cur_cycle;
        for (int r = 0; r < 255; ++r)
        {
            if (ready_r_has[r] && rset_has(&op->reads, (uint32_t)r))
            {
                int extra = (op->pipe == PIPE_INT64 || (op->pipe == PIPE_MMA && ready_r_pipe[r] != PIPE_MMA)) ? 3 : 0;
                int lat = (ready_r_pipe[r] == PIPE_FP32 && op->pipe == PIPE_FP32) ? 4 : ready_r_lat[r] + extra;
                if (ready_r_cyc[r] + lat > need) need = ready_r_cyc[r] + lat;
            }
            if (war_ready_r[r] > need && rset_has(&op->writes, (uint32_t)r)) need = war_ready_r[r];
            if (ready_r_has[r] && rset_has(&op->mem_addr_reads, (uint32_t)r))
            {
                int v = ready_r_cyc[r] + ready_r_lat[r] + 1;
                if (v > need) need = v;
            }
        }
        for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
        {
            if ((op->ureads & (1ull << u)) != 0u && ready_ur_has[u])
            {
                int v = ready_ur_cyc[u] + ready_ur_lat[u];
                if (v > need) need = v;
            }
            if ((op->uwrites & (1ull << u)) != 0u && war_ready_ur[u] > need)
                need = war_ready_ur[u];
        }
        for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p)
        {
            if ((op->preads & (1u << p)) != 0u && ready_p[p] > need) need = ready_p[p];
        }
        if (op->wait != 0u)
        {
            for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b)
                if ((op->wait & (1u << b)) != 0u && bar_issue_has[b] && bar_issue_cyc[b] + 5 > need)
                    need = bar_issue_cyc[b] + 5;
        }
        int gap = need - cur_cycle;
        if (gap > 0 && last_real != NULL)
        {
            int add = gap < (15 - (int)last_real->stall) ? gap : (15 - (int)last_real->stall);
            last_real->stall = (uint8_t)((int)last_real->stall + add);
            cur_cycle += add;
            gap -= add;
        }
        while (gap > 0)
        {
            int ns = gap < 15 ? gap : 15;
            skl2_vec_push(&sched_ops, make_nop_op(kc->a, 0u, (uint8_t)ns));
            cur_cycle += ns;
            gap -= ns;
        }
        op->stall = (op->is_exit || op->is_branch || op->is_bar) ? 5u : 1u;
        for (int r = 0; r < 255; ++r)
        {
            if (rset_has(&op->writes, (uint32_t)r))
            {
                ready_r_has[r] = 1; ready_r_cyc[r] = cur_cycle; ready_r_pipe[r] = op->pipe; ready_r_lat[r] = op->fixed_lat;
            }
            if (rset_has(&op->mem_addr_reads, (uint32_t)r))
                if (cur_cycle + 6 > war_ready_r[r]) war_ready_r[r] = cur_cycle + 6;
            if ((op->var_lat || op->pipe == PIPE_MMA) && rset_has(&op->reads, (uint32_t)r))
            {
                int w = cur_cycle + (op->pipe == PIPE_MMA ? 18 : 6);
                if (w > war_ready_r[r]) war_ready_r[r] = w;
            }
        }
        for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u)
        {
            if ((op->uwrites & (1ull << u)) != 0u)
            {
                ready_ur_has[u] = 1;
                ready_ur_cyc[u] = cur_cycle;
                ready_ur_lat[u] = (int)op->fixed_lat;
            }
            if ((op->var_lat || op->pipe == PIPE_MMA) && (op->ureads & (1ull << u)) != 0u)
            {
                if (cur_cycle + 6 > war_ready_ur[u]) war_ready_ur[u] = cur_cycle + 6;
            }
        }
        for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p)
            if ((op->pwrites & (1u << p)) != 0u) ready_p[p] = cur_cycle + 13;
        if (op->var_lat) { bar_issue_has[op->wr] = 1; bar_issue_cyc[op->wr] = cur_cycle; }
        if (!rset_empty(&op->mem_addr_reads)) { bar_issue_has[op->rd] = 1; bar_issue_cyc[op->rd] = cur_cycle; }
        cur_cycle += (int)op->stall;
        skl2_vec_push(&sched_ops, op);
        last_real = op;
    }

    Skl2Map label_pc;
    skl2_map_init(&label_pc);
    int64_t pc = 0;
    size_t insn_n = 0u;
    for (size_t i = 0u; i < sched_ops.len; ++i)
    {
        CodeOp *op = (CodeOp *)sched_ops.items[i];
        if (op->kind == OP_LABEL)
            skl2_map_set(&label_pc, op->label, (void *)(intptr_t)(pc + 1));
        else
        {
            pc += 16;
            insn_n++;
        }
    }
    Skl2Insn *insns = (Skl2Insn *)skl2_arena_alloc(kc->a, (insn_n > 0u ? insn_n : 1u) * sizeof(Skl2Insn));
    size_t wi = 0u;
    pc = 0;
    for (size_t i = 0u; i < sched_ops.len; ++i)
    {
        CodeOp *op = (CodeOp *)sched_ops.items[i];
        if (op->kind == OP_LABEL) continue;
        int64_t delta = 0;
        if (op->is_branch)
        {
            int64_t tpc = (int64_t)(intptr_t)skl2_map_get(&label_pc, op->target_label) - 1;
            delta = tpc - (pc + 16);
        }
        insns[wi++] = encode_one_op(op, delta);
        pc += 16;
    }
    skl2_map_free(&label_pc);
    skl2_vec_free(&real_ops);
    skl2_vec_free(&sched_ops);
    *out_count = wi;
    return insns;
}

static Skl2KernelImage *compile_one_kernel(Skl2Arena *a, Skl2Err *err, const Skl2LoweredKernel *kdef, const Skl2Map *consts, int strict_reg_budget)
{
    KernelCompiler kc;
    memset(&kc, 0, sizeof(kc));
    kc.a = a; kc.err = err; kc.kdef = kdef; kc.strict_reg_budget = strict_reg_budget;
    kc.file = kdef->file; kc.cur_line = kdef->line;
    skl2_map_init(&kc.consts);
    for (size_t i = 0u; i < consts->len; ++i)
        skl2_map_set(&kc.consts, consts->order[i], skl2_map_get(consts, consts->order[i]));
    ra_init(&kc.alloc);
    push_scope(&kc);
    skl2_map_init(&kc.smem);
    skl2_map_init(&kc.cached_sr);
    skl2_map_init(&kc.param_offsets);
    skl2_map_init(&kc.param_loaded);
    skl2_map_init(&kc.assigned_vars);
    kc.smem_bytes = kdef->has_cluster ? 0x400u : 0u;
    kc.ur_desc = 4u;
    kc.ur_mma_sel = 6u;
    kc.ur_cga = kdef->has_cluster ? 8u : ISA_URZ;

    kc.param_count = kdef->param_count;
    kc.param_meta = (Skl2ParamMeta *)skl2_arena_alloc(a, (kdef->param_count > 0u ? kdef->param_count : 1u) * sizeof(Skl2ParamMeta));
    uint32_t off = 0u;
    for (size_t i = 0u; i < kdef->param_count; ++i)
    {
        const Skl2LoweredParam *p = &kdef->params[i];
        const char *pkind = p->type, *vtype = p->type;
        uint32_t palign = 4u, pbytes = 4u;
        if (p->is_blob) { pkind = "b8"; palign = p->blob_align; pbytes = p->blob_bytes; vtype = "blob"; }
        else if (p->is_ptr) { pkind = "ptr"; palign = 8u; pbytes = 8u; vtype = "u64"; }
        else if (strcmp(p->type, "u8") == 0) { palign = 1u; pbytes = 1u; }
        else if (strcmp(p->type, "u16") == 0) { palign = 2u; pbytes = 2u; }
        else if (strcmp(p->type, "u64") == 0) { palign = 8u; pbytes = 8u; }
        off = (off + palign - 1u) / palign * palign;
        ParamSlot *ps = (ParamSlot *)skl2_arena_alloc(a, sizeof(ParamSlot));
        ps->c_off = ISA_C0_PARAM_BASE + off; ps->vtype = vtype; ps->pbytes = pbytes;
        skl2_map_set(&kc.param_offsets, p->name, ps);
        kc.param_meta[i].name = p->name; kc.param_meta[i].kind = pkind;
        kc.param_meta[i].align = palign; kc.param_meta[i].bytes = pbytes; kc.param_meta[i].offset = off;
        off += pbytes;
    }
    kc.param_total_bytes = off;

    CodeOp *lddesc = emit_op(&kc, OP_LDCU);
    lddesc->a = kc.ur_desc; lddesc->b = ISA_C0_GLOBAL_DESC; lddesc->c = 64u;
    op_add_ur(&lddesc->uwrites, kc.ur_desc); op_add_ur(&lddesc->uwrites, kc.ur_desc + 1u);
    lddesc->var_lat = 1u;
    if (kdef->has_cluster)
    {
        CodeOp *s2u = emit_op(&kc, OP_S2UR);
        s2u->a = kc.ur_cga; s2u->b = ISA_SR_CGA_CTAID; op_add_ur(&s2u->uwrites, kc.ur_cga); s2u->var_lat = 1u;
        CodeOp *ul = emit_op(&kc, OP_ULEA_SHL);
        ul->a = kc.ur_cga; ul->b = kc.ur_cga; ul->c = ISA_URZ; ul->d = 24u;
        op_add_ur(&ul->ureads, kc.ur_cga); op_add_ur(&ul->uwrites, kc.ur_cga); ul->fixed_lat = 6u;
    }
    kc.has_preexit = kdef->pdl || body_has_call(&kdef->body, "preexit", "pdl_release");
    if (kc.has_preexit) kc.epilogue_label = new_label(&kc, "EPILOGUE");
    collect_assigned_stmts(&kdef->body, &kc.assigned_vars);

    Skl2Map first_param, last_param, first_sr, last_sr, last_var;
    skl2_map_init(&first_param); skl2_map_init(&last_param);
    skl2_map_init(&first_sr); skl2_map_init(&last_sr); skl2_map_init(&last_var);
    for (size_t idx = 0u; idx < kdef->body.len; ++idx)
    {
        Skl2Map ui, us;
        skl2_map_init(&ui); skl2_map_init(&us);
        collect_stmt_uses(kdef->body.items[idx], &ui, &us);
        for (size_t i = 0u; i < ui.len; ++i)
        {
            const char *nm = ui.order[i];
            if (skl2_map_has(&kc.param_offsets, nm))
            {
                if (!skl2_map_has(&first_param, nm)) skl2_map_set(&first_param, nm, (void *)(uintptr_t)(idx + 1u));
                skl2_map_set(&last_param, nm, (void *)(uintptr_t)(idx + 1u));
            }
            else skl2_map_set(&last_var, nm, (void *)(uintptr_t)(idx + 1u));
        }
        for (size_t i = 0u; i < us.len; ++i)
        {
            const char *sr = us.order[i];
            if (!skl2_map_has(&first_sr, sr)) skl2_map_set(&first_sr, sr, (void *)(uintptr_t)(idx + 1u));
            skl2_map_set(&last_sr, sr, (void *)(uintptr_t)(idx + 1u));
        }
        skl2_map_free(&ui); skl2_map_free(&us);
    }

    for (size_t idx = 0u; idx < kdef->body.len; ++idx)
    {
        for (size_t p = 0u; p < kdef->param_count; ++p)
        {
            if (!kdef->params[p].is_blob && (uintptr_t)skl2_map_get(&first_param, kdef->params[p].name) == idx + 1u)
                (void)get_param(&kc, kdef->params[p].name);
        }
        for (size_t s = 0u; s < sizeof(kSrCalls) / sizeof(kSrCalls[0]); ++s)
        {
            if ((uintptr_t)skl2_map_get(&first_sr, kSrCalls[s]) == idx + 1u)
                (void)get_sr(&kc, kSrCalls[s]);
        }
        compile_stmt(&kc, kdef->body.items[idx]);
        Skl2Vec del; skl2_vec_init(&del);
        for (size_t i = 0u; i < kc.param_loaded.len; ++i)
            if ((uintptr_t)skl2_map_get(&last_param, kc.param_loaded.order[i]) == idx + 1u)
                skl2_vec_push(&del, (void *)kc.param_loaded.order[i]);
        for (size_t i = 0u; i < del.len; ++i)
        {
            const char *nm = (const char *)del.items[i];
            Val *v = (Val *)skl2_map_get(&kc.param_loaded, nm);
            skl2_map_del(&kc.param_loaded, nm);
            free_if_unreferenced(&kc, v);
        }
        del.len = 0u;
        for (size_t i = 0u; i < kc.cached_sr.len; ++i)
            if ((uintptr_t)skl2_map_get(&last_sr, kc.cached_sr.order[i]) == idx + 1u)
                skl2_vec_push(&del, (void *)kc.cached_sr.order[i]);
        for (size_t i = 0u; i < del.len; ++i)
        {
            const char *nm = (const char *)del.items[i];
            Val *v = (Val *)skl2_map_get(&kc.cached_sr, nm);
            skl2_map_del(&kc.cached_sr, nm);
            free_if_unreferenced(&kc, v);
        }
        del.len = 0u;
        for (size_t i = 0u; i < kc.scopes[0].len; ++i)
        {
            const char *nm = kc.scopes[0].order[i];
            if ((uintptr_t)skl2_map_get(&last_var, nm) <= idx + 1u)
                skl2_vec_push(&del, (void *)nm);
        }
        for (size_t i = 0u; i < del.len; ++i)
        {
            const char *nm = (const char *)del.items[i];
            Val *v = (Val *)skl2_map_get(&kc.scopes[0], nm);
            skl2_map_del(&kc.scopes[0], nm);
            free_if_unreferenced(&kc, v);
        }
        skl2_vec_free(&del);
    }
    skl2_map_free(&first_param); skl2_map_free(&last_param);
    skl2_map_free(&first_sr); skl2_map_free(&last_sr); skl2_map_free(&last_var);

    if (kc.has_preexit)
    {
        emit_label(&kc, kc.epilogue_label);
        CodeOp *pe = emit_op(&kc, OP_PREEXIT); pe->is_bar = 1u; pe->min_stall = 8u;
    }
    CodeOp *ex = emit_op(&kc, OP_EXIT); ex->is_exit = 1u;

    size_t insn_count = 0u;
    Skl2Insn *insns = schedule_and_encode(&kc, &insn_count);
    int max_r = -1;
    for (size_t i = 0u; i < kc.op_len; ++i)
    {
        RegSet rw = kc.ops[i]->reads;
        rset_or(&rw, &kc.ops[i]->writes);
        for (int r = 254; r > max_r; --r)
            if (rset_has(&rw, (uint32_t)r)) { max_r = r; break; }
    }
    uint32_t base_r = (uint32_t)(max_r + 1) + 2u;
    uint32_t needed_regs = ((base_r > 16u ? base_r : 16u) + 1u) & ~1u;
    if (strict_reg_budget && needed_regs > kdef->regs)
    {
        kc.cur_line = kdef->line;
        skl2_fail(err, "E_REG_SPILL", kc.file, kc.cur_line, "kernel %s requires %u registers (peak R%d), exceeding declared budget %u",
                  kdef->name, needed_regs, max_r, kdef->regs);
    }
    uint32_t reg_count = ((kdef->regs > needed_regs ? kdef->regs : needed_regs) + 1u) & ~1u;

    Skl2KernelImage *img = (Skl2KernelImage *)skl2_arena_alloc(a, sizeof(Skl2KernelImage));
    img->name = kdef->name;
    img->insns = insns;
    img->insn_count = insn_count;
    img->params = kc.param_meta;
    img->param_count = kc.param_count;
    img->param_bytes = kc.param_total_bytes;
    img->registers = reg_count > 16u ? reg_count : 16u;
    img->max_threads = kdef->block;
    img->barriers = kc.barriers;
    img->smem_bytes = kc.smem_bytes;
    img->stack_bytes = 0u;
    img->has_cluster = kdef->has_cluster;
    for (int i = 0; i < 3; ++i) img->cluster[i] = kdef->cluster[i];

    free(kc.ops);
    while (kc.scope_depth > 0u) skl2_map_free(&kc.scopes[--kc.scope_depth]);
    skl2_map_free(&kc.consts);
    skl2_map_free(&kc.smem);
    skl2_map_free(&kc.cached_sr);
    skl2_map_free(&kc.param_offsets);
    skl2_map_free(&kc.param_loaded);
    skl2_map_free(&kc.assigned_vars);
    return img;
}

Skl2KernelImage **sklc_compile_program(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog, int strict_reg_budget, size_t *out_count)
{
    Skl2KernelImage **imgs = (Skl2KernelImage **)skl2_arena_alloc(a, (prog->kernel_count > 0u ? prog->kernel_count : 1u) * sizeof(Skl2KernelImage *));
    for (size_t i = 0u; i < prog->kernel_count; ++i)
        imgs[i] = compile_one_kernel(a, err, prog->kernels[i], &prog->consts, strict_reg_budget);
    *out_count = prog->kernel_count;
    return imgs;
}
