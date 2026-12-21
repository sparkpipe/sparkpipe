#include "sklc_isa_sm121.h"
#include <pthread.h>
typedef struct RegSet { uint64_t w[4]; } RegSet;
static void rset_clear(RegSet *s) { s->w[0] = s->w[1] = s->w[2] = s->w[3] = 0u; }
static void rset_add(RegSet *s, uint32_t r) { if (r < 255u) s->w[r >> 6u] |= (1ull << (r & 63u)); }
static void rset_del(RegSet *s, uint32_t r) { if (r < 255u) s->w[r >> 6u] &= ~(1ull << (r & 63u)); }
static int rset_has(const RegSet *s, uint32_t r) { return r < 255u && (s->w[r >> 6u] & (1ull << (r & 63u))) != 0u; }
static int rset_intersects(const RegSet *a, const RegSet *b) { return ((a->w[0] & b->w[0]) | (a->w[1] & b->w[1]) | (a->w[2] & b->w[2]) | (a->w[3] & b->w[3])) != 0u; }
static void rset_or(RegSet *dst, const RegSet *src) { dst->w[0] |= src->w[0]; dst->w[1] |= src->w[1]; dst->w[2] |= src->w[2]; dst->w[3] |= src->w[3]; }
static void rset_or_lane(RegSet *dst, const RegSet *src, uint8_t step_l, uint8_t off) { uint64_t m = step_l == 1u ? ~0ull : ((step_l == 2u ? 0x5555555555555555ull : 0x1111111111111111ull) << off); for (int k = 0; k < 4; ++k) dst->w[k] |= src->w[k] & (k == 3 ? (m & ~(1ull << 63u)) : m); }
static int rset_max_reg(const RegSet *s) { for (int k = 3; k >= 0; --k) { uint64_t u = k == 3 ? (s->w[3] & ~(1ull << 63u)) : s->w[k]; if (u != 0u) return (k << 6) + 63 - __builtin_clzll(u); } return -1; }
static void rset_sub(RegSet *dst, const RegSet *src) { dst->w[0] &= ~src->w[0]; dst->w[1] &= ~src->w[1]; dst->w[2] &= ~src->w[2]; dst->w[3] &= ~src->w[3]; }
static int rset_eq(const RegSet *a, const RegSet *b) { return a->w[0] == b->w[0] && a->w[1] == b->w[1] && a->w[2] == b->w[2] && a->w[3] == b->w[3]; }
static int rset_empty(const RegSet *s) { return (s->w[0] | s->w[1] | s->w[2] | s->w[3]) == 0u; }
static int imax(int a, int b) { return a > b ? a : b; }
typedef enum PipeKind { PIPE_GEN = 0, PIPE_FP32, PIPE_INT64, PIPE_LOP3, PIPE_MMA } PipeKind;
typedef enum OpKind {
    OP_LABEL = 0, OP_NOP, OP_EXIT, OP_BRA, OP_BAR_SYNC, OP_WARPSYNC_ALL, OP_BSSY, OP_BSYNC, OP_ACQBULK, OP_PREEXIT, OP_S2R, OP_S2UR, OP_LDC, OP_LDCU,
    OP_MOV_R, OP_MOV_I, OP_MOV_U, OP_CS2R_GT, OP_VOTE_ANY, OP_POPC, OP_BREV, OP_FLO_U32_SH, OP_NANOSLEEP, OP_UMOV_I, OP_ULEA_SHL, OP_IADD3_R, OP_IADD3_I,
    OP_IADD64, OP_IMAD_I, OP_IMAD_R, OP_IMAD_WIDE_I, OP_IMAD_WIDE_R, OP_SHF_R_I, OP_SHF_R_R, OP_SHF_L_I, OP_SHF_L_R, OP_LOP3_I, OP_LOP3_R, OP_PRMT_I,
    OP_ISETP_R, OP_ISETP_I, OP_FSETP_R, OP_FSETP_I, OP_SEL_I, OP_SEL_R, OP_I2FP_U32, OP_FFMA_R, OP_FFMA_I, OP_FADD_R, OP_FADD_I, OP_FMUL_R, OP_FMUL_I,
    OP_FMNMX_R, OP_MUFU, OP_F2FP_BF16_PACK, OP_F2FP_E4M3_PACK, OP_F2FP_E2M1_UNPACK, OP_F2FP_E4M3_UNPACK, OP_HADD2_F32_HALF, OP_HMUL2_BF16_I, OP_HMUL2_BF16_R,
    OP_SHFL_BFLY, OP_SHFL_DOWN, OP_SHFL_UP, OP_SHFL_IDX, OP_LDG, OP_LDG256, OP_STG, OP_STG256, OP_LDS_W, OP_STS, OP_LDSM_X4, OP_LDSM_X2, OP_HMMA, OP_QMMA_SF,
    OP_OMMA_SF, OP_LDGSTS128, OP_LDGSTS32, OP_LDGDEPBAR, OP_DEPBAR_LE, OP_MEMBAR, OP_ERRBAR, OP_CGAERRBAR, OP_UCGABAR_ARV, OP_UCGABAR_WAIT, OP_LD_GEN32,
    OP_CCTL_IVALL, OP_ATOMG_U32, OP_ATOMG_CAS_U64,
    OP_UMOV_R, OP_R2UR, OP_UIADD3_R, OP_UIADD3_I, OP_UIMAD_R, OP_UIMAD_I, OP_USHF_L_I, OP_USHF_R_I,
    OP_ULOP3_R, OP_ULOP3_I, OP_UISETP_R, OP_UISETP_I, OP_F2FP_E2M1_PACK, OP_ATOMG_FP, OP_REDG_FP,
    OP_UTMALDG_2D, OP_SYNCS_EXCH64, OP_SYNCS_ARRIVE_TX, OP_SYNCS_TRYWAIT } OpKind;
typedef struct CodeOp {
    OpKind kind; PipeKind pipe; int8_t forced_wr; int32_t offset; double fval; int flags, pred_neg; uint32_t a, b, c, d, e, f, imm, pred, batch_id;
    RegSet reads, writes, mem_addr_reads; uint64_t ureads, uwrites; const char *label, *target_label;
    uint8_t preads, pwrites, var_lat, is_branch, is_exit, is_bar, is_store, need_rd, min_stall, fixed_lat, forced_wait, wr, rd, wait, stall, yield_flag; } CodeOp;
static int is_single_gpr_wr(const CodeOp *op) { uint32_t wi = op->a >> 6u; return op->a < 255u && op->writes.w[wi] == (1ull << (op->a & 63u)) && (op->writes.w[(wi + 1u) & 3u] | op->writes.w[(wi + 2u) & 3u] | op->writes.w[(wi + 3u) & 3u]) == 0u; }
typedef struct Val { const char *vtype, *xtid_base; Skl2MetaVal cval; uint32_t inv_max, wslice_s, tlin_s, ver, wuni_mask; uint8_t regs[SKL2_MAX_REGS_PER_VAL], urs[2], nregs, is_ureg, is_temp, unset_mask, has_cval, is_wuni, is_tidx, is_wid, is_lane, is_wdiv, smem_sym, pp_id, pp_src, tlin_sh, is_mut_alias; } Val;
typedef struct RegAlloc { uint32_t max_regs, peak, tick, free_tick[256]; uint8_t used[256]; } RegAlloc;
typedef struct SmemEntry { uint32_t offset, elem_bytes, count, sym_id; const char *vtype; } SmemEntry;
typedef struct ParamSlot { uint32_t c_off, pbytes; uint8_t is_ptr; const char *vtype; } ParamSlot;
typedef struct ValSnap { Val *val, s; } ValSnap;
typedef struct LoadSpec { const char *name, *vtype; int is_256, is_acq; uint32_t wbits, cbits; } LoadSpec;
typedef struct StgSpec { const char *name; uint32_t wbits, cbits; } StgSpec;
typedef struct UniSlot { uint8_t kind, ur, width; uint32_t key; } UniSlot;
typedef struct KernelCompiler {
    Skl2Arena *a; Skl2Err *err; const Skl2LoweredKernel *kdef;
    Skl2Map consts, scopes[64], smem, cached_sr, param_offsets, param_loaded, assigned_vars;
    int strict_reg_budget, cur_line, has_preexit, opt_mode, in_for_init_bar, ctx_sgn; const char *file, *epilogue_label, *loop_end_stack[64], *bssy_end_lbl[SKL2_BSSY_MAX_DEPTH], *lt_lhs[8], *lt_rhs[8], *for_iv_name;
    const Skl2Expr *for_iv_init; const Skl2StmtList *cur_stmts; size_t cur_stmt_idx, cur_decl_last; RegAlloc alloc; CodeOp **ops; uint8_t bssy_has_brk[SKL2_BSSY_MAX_DEPTH], loop_bssy_base[64], loop_used_brk[64], loop_brk_reg[64];
    size_t op_len, op_cap, scope_depth, param_count, temp_depth, loop_depth, prologue_end_op, unrolled_stmts;
    uint32_t smem_bytes, sm_num, barriers, bssy_depth, div_depth, wdiv_depth, single_lane_depth, cta_ret_div, warp_ret_div, swarp_id, tid_lt, lt_depth, pp_seq, tsh_seq, val_ver, label_counter, batch_counter, zpred, ifconv_pred;
    uint32_t ur_desc, ur_mma_sel, ur_cga, param_total_bytes, mma_sel_imms[16], war_until[256];
    uint64_t ur_used, ur_ever, ur_pinned, temp_ur_stack[64]; UniSlot uni_slots[58]; uint8_t mma_sel_ur[16], mma_sel_urs[16], mma_sel_count, uni_count, ur_min_prol, ur_reserve, ur_scratch, void_call, aliased_mut, ur_tma4, ur_tma2, uses_dyn_smem, pred_store; Skl2ParamMeta *param_meta; Skl2Vec temp_stack[64];
} KernelCompiler;
static int is_prol_uni_op(OpKind k) { return k == OP_LDCU || k == OP_S2UR || k == OP_UMOV_I || k == OP_UMOV_R || k == OP_ULEA_SHL || k == OP_UIADD3_R || k == OP_UIADD3_I || k == OP_UIMAD_R || k == OP_UIMAD_I || k == OP_USHF_L_I || k == OP_USHF_R_I || k == OP_ULOP3_R || k == OP_ULOP3_I; }
static uint8_t type_regs(const char *t) { return (strcmp(t, "u64") == 0 || strcmp(t, "u32x2") == 0 || strcmp(t, "f32x2") == 0) ? 2u : ((strcmp(t, "u32x4") == 0 || strcmp(t, "f32x4") == 0) ? 4u : (strcmp(t, "u32x8") == 0 ? 8u : 1u)); }
static uint32_t type_align(const char *t) { uint8_t n = type_regs(t); return n >= 4u ? 4u : n; }
static void ra_init(RegAlloc *ra) { memset(ra, 0, sizeof(*ra)); ra->max_regs = SKL2_REG_LIMIT; }
static int ra_partial_score(const RegAlloc *ra, uint32_t r, uint32_t count) {
    uint32_t q = r & ~3u, o = r & ~7u;
    int qp = (count <= 2u && q + 3u < 256u && (ra->used[q] | ra->used[q + 1u] | ra->used[q + 2u] | ra->used[q + 3u]) != 0u) ? 2 : 0;
    return qp + ((count <= 4u && o + 7u < 256u) ? ((ra->used[o] | ra->used[o + 1u] | ra->used[o + 2u] | ra->used[o + 3u] | ra->used[o + 4u] | ra->used[o + 5u] | ra->used[o + 6u] | ra->used[o + 7u]) != 0u) : 0); }
static int ra_alloc(RegAlloc *ra, uint32_t count, uint32_t align, int prefer_lru, const RegSet *avoid, uint8_t out_regs[SKL2_MAX_REGS_PER_VAL]) {
    if (count == 0u || count > SKL2_MAX_REGS_PER_VAL) return 0;
    if (prefer_lru) {
        uint32_t bank = ra->max_regs >= 76u ? 8u : 4u, top_hi = ra->max_regs >= bank + 10u ? ((ra->max_regs - 2u) & ~(bank - 1u)) : 0u;
        uint32_t top_lo = (count <= 2u && top_hi >= bank * 2u && top_hi > ra->peak) ? (top_hi - bank) : 0u, lim = top_lo > 0u ? top_hi : ra->peak, best_tick = 0u, best_r = 0u;
        if (lim > ra->max_regs) lim = ra->max_regs;
        int has_best = 0, best_av = 2, best_pq = -1, best_cold = -1;
        for (uint32_t r = 0u; r + count <= lim; r += align) {
            if (r >= ra->peak && (top_lo == 0u || r < top_lo)) continue;
            int ok = 1, av = 0, pq = (top_lo > 0u && r >= top_lo && r + count <= top_hi) ? 3 : ra_partial_score(ra, r, count); uint32_t mt = 0u;
            for (uint32_t k = 0u; k < count; ++k) { if (ra->used[r + k]) { ok = 0; break; } if (avoid != NULL && rset_has(avoid, r + k)) av = 1; if (ra->free_tick[r + k] > mt) mt = ra->free_tick[r + k]; }
            if (!ok) continue;
            int cold = (mt == 0u || ra->tick >= mt + 6u) ? 1 : 0;
            if (!has_best || av < best_av || (av == best_av && (pq > best_pq || (pq == best_pq && (cold > best_cold || (cold == best_cold && (mt < best_tick || (mt == best_tick && r < best_r)))))))) { has_best = 1; best_av = av; best_pq = pq; best_cold = cold; best_tick = mt; best_r = r; } }
        if (has_best && (best_av == 0 || ra->peak + count + 12u > ra->max_regs)) {
            for (uint32_t k = 0u; k < count && k < SKL2_MAX_REGS_PER_VAL; ++k) { ra->used[best_r + k] = 1u; out_regs[k] = (uint8_t)(best_r + k); }
            if (best_r + count > ra->peak && (top_lo == 0u || best_r < top_lo)) ra->peak = best_r + count;
            return 1; } }
    for (int want_pq = (count <= 2u ? 3 : (count <= 4u ? 1 : 0)); want_pq >= 0; --want_pq) {
        uint32_t lim = want_pq > 0 ? ra->peak : ra->max_regs;
        for (uint32_t r = 0u; r + count <= lim; r += align) {
            if (want_pq > 0 && ra_partial_score(ra, r, count) < want_pq) continue;
            int ok = 1; for (uint32_t k = 0u; k < count; ++k) if (ra->used[r + k] || (avoid != NULL && rset_has(avoid, r + k))) { ok = 0; break; }
            if (!ok) continue;
            for (uint32_t k = 0u; k < count && k < SKL2_MAX_REGS_PER_VAL; ++k) { ra->used[r + k] = 1u; out_regs[k] = (uint8_t)(r + k); }
            if (r + count > ra->peak) ra->peak = r + count;
            return 1; } }
    return (avoid != NULL && !rset_empty(avoid)) ? ra_alloc(ra, count, align, 0, NULL, out_regs) : 0; }
static void ra_free_regs(RegAlloc *ra, const uint8_t *regs, uint8_t n) { if (n == 0u) return; ra->tick++; for (uint8_t i = 0u; i < n; ++i) if (regs[i] < 255u) { ra->used[regs[i]] = 0u; ra->free_tick[regs[i]] = ra->tick; } }
#define str_in skl2_str_in_list
#define meta_truthy skl2_meta_truthy
static const LoadSpec *find_load_spec(const char *name) {
    static const LoadSpec kLoads[] = {
        {"ldg256_stream", "u32x8", 1, 0, 0u, ISA_LDG256_POL_EF}, {"ldg256_persist", "u32x8", 1, 0, 0u, ISA_LDG256_POL_EL}, {"ldg256_default", "u32x8", 1, 0, 0u, ISA_LDG256_POL_DEFAULT},
        {"ldg256_sys", "u32x8", 1, 0, 0u, ISA_LDG256_POL_STRONG_SYS}, {"ldg128_stream", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_EF}, {"ldg128_persist", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_CONSTANT},
        {"ldg128_sys", "u32x4", 0, 0, ISA_LDG_W_128, ISA_CACHE_STRONG_SYS}, {"ldg64_stream", "u32x2", 0, 0, ISA_LDG_W_64, ISA_CACHE_EF}, {"ldg64_persist", "u32x2", 0, 0, ISA_LDG_W_64, ISA_CACHE_CONSTANT},
        {"ldg64_u64", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_EF}, {"ldg64_sys", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_STRONG_SYS}, {"ldg64_gpu", "u64", 0, 0, ISA_LDG_W_64, ISA_CACHE_STRONG_GPU},
        {"ldg64_acq_sys", "u64", 0, 1, ISA_LDG_W_64, ISA_CACHE_STRONG_SYS}, {"ldg64_acq_gpu", "u64", 0, 1, ISA_LDG_W_64, ISA_CACHE_STRONG_GPU}, {"ldg32_stream", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_EF},
        {"ldg32_persist", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_CONSTANT}, {"ldg32_sys", "u32", 0, 0, ISA_LDG_W_32, ISA_CACHE_STRONG_SYS}, {"ldg32_acq_sys", "u32", 0, 1, ISA_LDG_W_32, ISA_CACHE_STRONG_SYS},
        {"ldg16_stream", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_EF}, {"ldg16_persist", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_CONSTANT}, {"ldg16_sys", "u32", 0, 0, ISA_LDG_W_U16, ISA_CACHE_STRONG_SYS},
        {"ldg8_stream", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_EF}, {"ldg8_persist", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_CONSTANT}, {"ldg8_sys", "u32", 0, 0, ISA_LDG_W_U8, ISA_CACHE_STRONG_SYS} };
    for (size_t i = 0u; i < sizeof(kLoads) / sizeof(kLoads[0]); ++i) if (strcmp(kLoads[i].name, name) == 0) return &kLoads[i];
    return NULL; }
static const StgSpec *find_stg_spec(const char *name) {
    static const StgSpec kStgs[] = {
        {"stg128", ISA_STG_W_128, ISA_STG_CACHE_DEFAULT}, {"stg128_stream", ISA_STG_W_128, ISA_STG_CACHE_EF}, {"stg128_sys", ISA_STG_W_128, ISA_STG_CACHE_STRONG_SYS},
        {"stg64", ISA_STG_W_64, ISA_STG_CACHE_DEFAULT}, {"stg64_sys", ISA_STG_W_64, ISA_STG_CACHE_STRONG_SYS}, {"stg64_gpu", ISA_STG_W_64, ISA_STG_CACHE_STRONG_GPU},
        {"stg32", ISA_STG_W_32, ISA_STG_CACHE_DEFAULT}, {"stg32_stream", ISA_STG_W_32, ISA_STG_CACHE_EF}, {"stg32_sys", ISA_STG_W_32, ISA_STG_CACHE_STRONG_SYS},
        {"stg16", ISA_STG_W_U16, ISA_STG_CACHE_DEFAULT}, {"stg16_sys", ISA_STG_W_U16, ISA_STG_CACHE_STRONG_SYS}, {"stg8", ISA_STG_W_U8, ISA_STG_CACHE_DEFAULT}, {"stg8_sys", ISA_STG_W_U8, ISA_STG_CACHE_STRONG_SYS} };
    for (size_t i = 0u; i < sizeof(kStgs) / sizeof(kStgs[0]); ++i) if (strcmp(kStgs[i].name, name) == 0) return &kStgs[i];
    return NULL; }
static int is_store_intrinsic(const char *name) { static const char *const kEx[] = { "stg256", "stg256_sys", "sts32", "sts64", "sts128", "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128" }; return find_stg_spec(name) != NULL || str_in(name, kEx, sizeof(kEx) / sizeof(kEx[0])); }
static int is_ldgsts_intrinsic(const char *name) { static const char *const kLs[] = { "ldgsts128", "ldgsts128_z", "ldgsts128_addr", "ldgsts32" }; return str_in(name, kLs, sizeof(kLs) / sizeof(kLs[0])); }
static const char *const kSrCalls[] = { "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "ntid_x", "ntid_y", "grid_x", "grid_y", "warp_id" };
static int is_sr_call(const char *name) { return str_in(name, kSrCalls, sizeof(kSrCalls) / sizeof(kSrCalls[0])); }
static uint32_t cmp_op_code(const char *op) { static const struct { const char *s; uint32_t c; } kCmp[] = { {"<", ISA_CMP_LT}, {"==", ISA_CMP_EQ}, {"<=", ISA_CMP_LE}, {">", ISA_CMP_GT}, {"!=", ISA_CMP_NE}, {">=", ISA_CMP_GE} }; for (size_t i = 0u; i < 6u; ++i) { if (strcmp(op, kCmp[i].s) == 0) return kCmp[i].c; } return 0u; }
static uint32_t bit_lut(const char *op) { return strcmp(op, "&") == 0 ? 0xC0u : (strcmp(op, "|") == 0 ? 0xFCu : (strcmp(op, "^") == 0 ? 0x3Cu : 0u)); }
static void check_arity(KernelCompiler *kc, const char *name, size_t n) {
    size_t lo = 99u, hi = 0u;
    if (is_sr_call(name)) lo = hi = 0u; else if (find_load_spec(name) != NULL) lo = hi = 1u; else if (find_stg_spec(name) != NULL) lo = hi = 2u;
    else {
        static const char *const kA0[] = { "pdl_wait", "acqbulk", "pdl_release", "preexit", "membar_sys", "membar_all_sys", "membar_all_gpu", "membar_gpu", "errbar", "cctl_ivall", "globaltimer_u64", "ldgdepbar", "cluster_sync", "barrier", "warpsync", "dyn_smem_base" };
        static const char *const kA1[] = { "ballot", "popc", "brev", "ctz", "bswap32", "bswap64", "nanosleep", "u64_lo", "u64_hi", "u32_to_u64", "ldsm_x4", "ldsm_x4_t", "ldsm_x2", "lds32_addr", "lds8_addr", "lds128_addr", "depbar_le", "dyn_lds32", "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128", "dyn_lds128_f32", "lo_u32x2", "hi_u32x2", "smem_base", "fabsf", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast", "silu", "u32_to_f32", "u32_as_f32", "f32_as_u32", "bf16_lo", "bf16_to_f32", "bf16_hi", "f32_to_bf16", "cvt_e2m1x2_f32x2", "cvt_f32x4_e2m1x4", "cvt_e4m3x4_f32x4", "cvt_e4m3x4_bf16x4", "e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32", "pow2_ceil_e8m0_bits", "warp_sum", "warp_max", "oct_sum", "oct_max", "quad_max", "quad_sum" };
        static const char *const kA2[] = { "stg256", "stg256_sys", "stg64_rel_sys", "stg64_rel_gpu", "stg32_rel_sys", "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128", "atomg_add_u64", "atomg_max_u64", "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_f32", "atomg_add_bf16x2", "redg_add_f32", "redg_add_bf16x2", "mbar_init", "mbar_arrive_tx", "mbar_wait_parity", "u64_pack", "mul_wide_u32", "shfl_idx_u64", "shfl_xor_u64", "ldgsts128_addr", "ldgsts32", "param_u32", "param_f32", "param_u64", "lds128", "lds64", "lds32", "maxf", "minf", "fmul_rz", "pack_bf16x2", "hmul2_bf16", "cvt_f32x2_e4m3x2", "cvt_f32x2_e2m1x2", "cvt_e4m3x2_bf16x2", "pack_u16x2", "cvt_e2m1x4_f32x4", "pack_u32x2", "shfl_xor", "shfl_down", "shfl_up", "shfl_idx" };
        static const char *const kA3[] = { "sts32", "sts64", "sts128", "atomg_cas_u64", "ldgsts128", "ldgsts128_z", "prmt_i", "hmma16816_bf16", "hmma1688_tf32", "cluster_lds32", "ptr_add", "fma" };
        if (str_in(name, kA0, sizeof(kA0) / sizeof(kA0[0]))) { lo = hi = 0u; } else if (str_in(name, kA1, sizeof(kA1) / sizeof(kA1[0]))) { lo = hi = 1u; }
        else if (str_in(name, kA2, sizeof(kA2) / sizeof(kA2[0]))) { lo = hi = 2u; } else if (str_in(name, kA3, sizeof(kA3) / sizeof(kA3[0]))) { lo = hi = 3u; }
        else if (strcmp(name, "pack_u32x4") == 0 || strcmp(name, "pack_f32x4") == 0) { lo = hi = 4u; }
        else if (strcmp(name, "tma_load_2d") == 0) { lo = hi = 5u; }
        else if (strcmp(name, "pack_u32x8") == 0) { lo = hi = 8u; }
        else if (strcmp(name, "qmma_mxf8_e4m3") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0 || strcmp(name, "omma_mxf4") == 0) { lo = 5u; hi = 7u; }
        else if (strcmp(name, "prefetch_l2") == 0) { lo = 1u; hi = 3u; } }
    if (lo == 99u) skl2_fail(kc->err, "E_INTRINSIC", kc->file, kc->cur_line, "unknown intrinsic '%s'", name);
    if (n < lo || n > hi) skl2_fail(kc->err, "E_ARG_COUNT", kc->file, kc->cur_line, "intrinsic %s() expects %zu..%zu args, got %zu", name, lo, hi, n); }
static CodeOp *alloc_code_op(Skl2Arena *a, OpKind kind) { CodeOp *op = (CodeOp *)skl2_arena_alloc(a, sizeof(CodeOp)); op->kind = kind; op->pred = ISA_PT; op->fixed_lat = 5u; op->pipe = PIPE_GEN; op->forced_wr = -1; op->wr = 7u; op->rd = 7u; op->stall = 1u; return op; }
static CodeOp *emit_op(KernelCompiler *kc, OpKind kind) { CodeOp *op = alloc_code_op(kc->a, kind); if (kc->op_len >= kc->op_cap) { kc->op_cap = kc->op_cap ? kc->op_cap * 2u : 128u; kc->ops = (CodeOp **)skl2_xrealloc(kc->ops, kc->op_cap * sizeof(CodeOp *)); } kc->ops[kc->op_len++] = op; return op; }
static void insert_ops_at(KernelCompiler *kc, size_t pos, CodeOp *const *ins, size_t count) { size_t old_len = kc->op_len; for (size_t k = 0u; k < count; ++k) (void)emit_op(kc, OP_NOP); memmove(&kc->ops[pos + count], &kc->ops[pos], (old_len - pos) * sizeof(CodeOp *)); memcpy(&kc->ops[pos], ins, count * sizeof(CodeOp *)); }
static void emit_label(KernelCompiler *kc, const char *lbl) { emit_op(kc, OP_LABEL)->label = lbl; }
static const char *new_label(KernelCompiler *kc, const char *pfx) { return skl2_arena_sprintf(kc->a, "%s_%u", pfx, ++kc->label_counter); }
static void op_add_r(RegSet *rs, uint32_t r) { rset_add(rs, r); }
static void op_add_val(RegSet *rs, const Val *v) { for (uint8_t i = 0u; i < v->nregs; ++i) rset_add(rs, v->regs[i]); }
static void op_add_ur(uint64_t *m, uint32_t u) { if (u <= SKL2_UREG_LIMIT) *m |= (1ull << u); }
static void op_add_pr(uint8_t *m, uint32_t p) { if (p < ISA_PT) *m |= (uint8_t)(1u << p); }
static void op_add_rmem(CodeOp *op, const Val *v) { op_add_val(&op->reads, v); op_add_val(&op->mem_addr_reads, v); }
static void op_add_gptr(CodeOp *op, const Val *ptr, uint32_t ur) { op_add_r(&op->reads, ptr->regs[0]); op_add_r(&op->reads, ptr->regs[1]); op_add_r(&op->mem_addr_reads, ptr->regs[0]); op_add_r(&op->mem_addr_reads, ptr->regs[1]); op_add_ur(&op->ureads, ur); op_add_ur(&op->ureads, ur + 1u); }
static void mark_war_r(KernelCompiler *kc, uint32_t r, uint32_t dist) { if (r < 255u) { uint32_t u = (uint32_t)kc->op_len + dist; if (u > kc->war_until[r]) kc->war_until[r] = u; } }
static void mark_war_val(KernelCompiler *kc, const Val *v, uint32_t dist) { for (uint8_t i = 0u; i < v->nregs; ++i) mark_war_r(kc, v->regs[i], dist); }
static void set_recent_ptr(KernelCompiler *kc, const Val *ptr) { mark_war_r(kc, ptr->regs[0], 8u); mark_war_r(kc, ptr->regs[1], 8u); }
static CodeOp *emit_bar_op(KernelCompiler *kc, OpKind kind, uint32_t a, uint8_t min_stall, uint8_t yld) { CodeOp *op = emit_op(kc, kind); op->a = a; op->is_bar = 1u; op->min_stall = min_stall; op->yield_flag = yld; return op; }
static CodeOp *emit_bra(KernelCompiler *kc, const char *target, uint32_t pred, int neg) { CodeOp *op = emit_op(kc, OP_BRA); op->pred = pred; op->pred_neg = neg; op->is_branch = 1u; op->target_label = target; op_add_pr(&op->preads, pred); return op; }
static CodeOp *emit_bra_u(KernelCompiler *kc, const char *target, uint32_t upred, int uneg) { CodeOp *op = emit_op(kc, OP_BRA); op->pred = 8u + upred; op->pred_neg = uneg; op->is_branch = 1u; op->target_label = target; op_add_ur(&op->ureads, 63u); return op; }
static CodeOp *emit_mov_i(KernelCompiler *kc, uint32_t rd, uint32_t imm) { CodeOp *op = emit_op(kc, OP_MOV_I); op->a = rd; op->imm = imm; op_add_r(&op->writes, rd); return op; }
static CodeOp *emit_mov_u(KernelCompiler *kc, uint32_t rd, uint32_t ur) { CodeOp *op = emit_op(kc, OP_MOV_U); op->a = rd; op->b = ur; op_add_ur(&op->ureads, ur); op_add_r(&op->writes, rd); return op; }
static int kc_alloc_ur(KernelCompiler *kc, uint8_t width, uint8_t align, uint32_t min_ur, int pin_ever) {
    uint64_t busy = pin_ever > 0 ? (kc->ur_used | kc->ur_ever) : kc->ur_used;
    uint32_t lo = (min_ur + align - 1u) & ~(uint32_t)(align - 1u), hi = (63u - width) & ~(uint32_t)(align - 1u);
    if (width > 63u || lo > hi) return -1;
    if (pin_ever < 0) { for (int u = (int)hi; u >= (int)lo; u -= (int)align) { uint64_t m = ((1ull << width) - 1ull) << (uint32_t)u; if ((busy & m) == 0ull) { kc->ur_used |= m; kc->ur_ever |= m; return u; } } }
    else { for (uint32_t u = lo; u <= hi; u += align) { uint64_t m = ((1ull << width) - 1ull) << u; if ((busy & m) == 0ull) { kc->ur_used |= m; kc->ur_ever |= m; if (pin_ever > 0) kc->ur_pinned |= m; return (int)u; } } }
    return -1; }
static int kc_get_uni(KernelCompiler *kc, uint8_t kind, uint32_t key, uint8_t width) {
    for (uint8_t i = 0u; i < kc->uni_count; ++i) {
        const UniSlot *s = &kc->uni_slots[i];
        if (s->kind == kind && s->key == key && s->width >= width) return (int)s->ur;
        if (kind == 1u && width == 1u && s->kind == 1u && s->width == 2u && s->key + 4u == key) return (int)(s->ur + 1u); }
    if (kc->uni_count >= 57u || __builtin_popcountll(~(kc->ur_used | kc->ur_ever) & 0x7FFFFFFFFFFFFE00ull) < (int)width + (int)kc->ur_reserve) return -1;
    int ur = kc_alloc_ur(kc, width, width, kc->ur_min_prol, 1); if (ur < 0) return -1;
    kc->uni_slots[kc->uni_count++] = (UniSlot){ kind, (uint8_t)ur, width, key }; return ur; }
static CodeOp *emit_r1(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, int flags, int var_lat, PipeKind pipe) { CodeOp *op = emit_op(kc, kind); op->a = rd; op->b = ra; op->flags = flags; op->var_lat = (uint8_t)var_lat; op->pipe = pipe; op_add_r(&op->reads, ra); op_add_r(&op->writes, rd); return op; }
static CodeOp *emit_mov_r(KernelCompiler *kc, uint32_t rd, uint32_t rs) { return emit_r1(kc, OP_MOV_R, rd, rs, 0, 0, PIPE_GEN); }
static void emit_mov_lane(KernelCompiler *kc, uint32_t rd, uint32_t rs) { if (rd != rs) { if (rs == ISA_RZ) emit_mov_i(kc, rd, 0u); else emit_mov_r(kc, rd, rs); } }
static CodeOp *emit_mufu(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t mop) { CodeOp *op = emit_r1(kc, OP_MUFU, rd, ra, 0, 1, PIPE_GEN); op->c = mop; return op; }
static CodeOp *emit_r2(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, uint32_t rb, int flags, PipeKind pipe) { CodeOp *op = emit_op(kc, kind); op->a = rd; op->b = ra; op->c = rb; op->flags = flags; op->pipe = pipe; op_add_r(&op->reads, ra); op_add_r(&op->reads, rb); op_add_r(&op->writes, rd); return op; }
static CodeOp *emit_r3(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, int flags, PipeKind pipe) { CodeOp *op = emit_r2(kc, kind, rd, ra, rb, flags, pipe); op->d = rc; op_add_r(&op->reads, rc); return op; }
static CodeOp *emit_ri(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, uint32_t imm, uint32_t rc) { CodeOp *op = emit_r2(kc, kind, rd, ra, rc, 0, PIPE_GEN); op->imm = imm; return op; }
static CodeOp *emit_iadd3_i(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t imm, uint32_t rc, int neg_a) { CodeOp *op = emit_r2(kc, OP_IADD3_I, rd, ra, rc, neg_a ? 1 : 0, PIPE_GEN); op->imm = imm; return op; }
static void emit_mul_u32_const(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t c) {
    if (c == 0u || ra == ISA_RZ) emit_mov_i(kc, rd, 0u); else if (c == 1u) { if (rd != ra) emit_mov_r(kc, rd, ra); }
    else if (c == 2u) emit_r3(kc, OP_IADD3_R, rd, ra, ra, ISA_RZ, 0, PIPE_GEN); else if (c == 0xFFFFFFFFu) emit_r3(kc, OP_IADD3_R, rd, ISA_RZ, ra, ISA_RZ, 2, PIPE_GEN);
    else if ((c & (c - 1u)) == 0u) { uint32_t sh = 0u; for (uint32_t t = c; t > 1u; t >>= 1u) sh++; emit_ri(kc, OP_SHF_L_I, rd, ra, sh, ISA_RZ); } else emit_ri(kc, OP_IMAD_I, rd, ra, c, ISA_RZ); }
static CodeOp *emit_shf_r_i(KernelCompiler *kc, uint32_t rd, uint32_t sh, uint32_t rc, int sgn) { CodeOp *op = emit_op(kc, OP_SHF_R_I); op->a = rd; op->b = sh; op->c = rc; op->flags = sgn; op_add_r(&op->reads, rc); op_add_r(&op->writes, rd); return op; }
static CodeOp *emit_lop3_i(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t imm, uint32_t lut, PipeKind pipe) { CodeOp *op = emit_ri(kc, OP_LOP3_I, rd, ra, imm, ISA_RZ); op->d = lut; op->pipe = pipe; return op; }
static CodeOp *emit_lop3_ic(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t imm, uint32_t rc, uint32_t lut) { CodeOp *op = emit_ri(kc, OP_LOP3_I, rd, ra, imm, rc); op->d = lut; return op; }
static CodeOp *emit_lop3_r(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t lut) { CodeOp *op = emit_r3(kc, OP_LOP3_R, rd, ra, rb, rc, 0, PIPE_GEN); op->e = lut; return op; }
static CodeOp *emit_fp_i(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, double fv, uint32_t rc, int flags, PipeKind pipe) { CodeOp *op = emit_r2(kc, kind, rd, ra, rc, flags, pipe); op->fval = fv; return op; }
static CodeOp *emit_isetp_i(KernelCompiler *kc, uint32_t pred, uint32_t ra, uint32_t imm, uint32_t cmp, int is_u, uint8_t lat) { CodeOp *op = emit_op(kc, OP_ISETP_I); op->a = pred; op->b = ra; op->imm = imm; op->c = cmp; op->flags = is_u; op->fixed_lat = lat; op_add_r(&op->reads, ra); op_add_pr(&op->pwrites, pred); return op; }
static CodeOp *emit_setp_r(KernelCompiler *kc, OpKind kind, uint32_t pred, uint32_t ra, uint32_t rb, uint32_t cmp, int is_u) { CodeOp *op = emit_op(kc, kind); op->a = pred; op->b = ra; op->c = rb; op->d = cmp; op->flags = is_u; op->fixed_lat = 13u; op_add_r(&op->reads, ra); op_add_r(&op->reads, rb); op_add_pr(&op->pwrites, pred); return op; }
static CodeOp *emit_fsetp_i(KernelCompiler *kc, uint32_t pred, uint32_t ra, double fv, uint32_t cmp, uint8_t lat) { CodeOp *op = emit_op(kc, OP_FSETP_I); op->a = pred; op->b = ra; op->fval = fv; op->c = cmp; op->fixed_lat = lat; op_add_r(&op->reads, ra); op_add_pr(&op->pwrites, pred); return op; }
static CodeOp *emit_sel_i(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t imm, uint32_t pred, int neg) { CodeOp *op = emit_r1(kc, OP_SEL_I, rd, ra, neg, 0, PIPE_GEN); op->imm = imm; op->c = pred; op_add_pr(&op->preads, pred); return op; }
static CodeOp *emit_sel_r(KernelCompiler *kc, uint32_t rd, uint32_t ra, uint32_t rb, uint32_t pred) { CodeOp *op = emit_r2(kc, OP_SEL_R, rd, ra, rb, 0, PIPE_GEN); op->d = pred; op_add_pr(&op->preads, pred); return op; }
static CodeOp *emit_shfl(KernelCompiler *kc, OpKind kind, uint32_t rd, uint32_t ra, uint32_t lane, int lane_is_reg) { CodeOp *op = emit_r1(kc, kind, rd, ra, 0, 1, PIPE_GEN); op->c = lane; if (lane_is_reg) op_add_r(&op->reads, lane); return op; }
static CodeOp *emit_iadd64(KernelCompiler *kc, const Val *d, const Val *lhs, const Val *rhs, int flags) {
    CodeOp *op = emit_op(kc, OP_IADD64); op->a = d->regs[0]; op->b = lhs ? lhs->regs[0] : ISA_RZ; op->c = rhs->regs[0]; op->flags = flags;
    if (lhs) { op_add_val(&op->reads, lhs); } op_add_val(&op->reads, rhs); op_add_val(&op->writes, d); op->fixed_lat = 8u; op->pipe = PIPE_INT64; return op; }
static CodeOp *emit_imad_wide(KernelCompiler *kc, const Val *d, uint32_t ra, uint32_t b_or_imm, int is_imm, const Val *acc) {
    CodeOp *op = emit_op(kc, is_imm ? OP_IMAD_WIDE_I : OP_IMAD_WIDE_R); uint32_t acc_r = acc ? acc->regs[0] : ISA_RZ; op->a = d->regs[0]; op->b = ra;
    if (is_imm) { op->imm = b_or_imm; op->c = acc_r; } else { op->c = b_or_imm; op->d = acc_r; op_add_r(&op->reads, b_or_imm); }
    op_add_r(&op->reads, ra); if (acc) { op_add_val(&op->reads, acc); } op_add_val(&op->writes, d); op->fixed_lat = 8u; op->pipe = PIPE_INT64; return op; }
static CodeOp *emit_stg_op(KernelCompiler *kc, const Val *ptr, const Val *val, uint32_t wbits, uint32_t cbits, int32_t off, uint32_t pred) {
    CodeOp *op = emit_op(kc, OP_STG); op->a = ptr->regs[0]; op->b = val->regs[0]; op->c = kc->ur_desc; op->d = wbits; op->e = cbits; op->offset = off; op->pred = pred; op->is_store = 1u;
    op_add_gptr(op, ptr, kc->ur_desc); op_add_rmem(op, val); op_add_pr(&op->preads, pred); return op; }
static CodeOp *emit_ldgsts(KernelCompiler *kc, OpKind kind, uint32_t rsm, const Val *ptr, int32_t goff, uint32_t zp) {
    uint32_t pred = kc->pred_store ? (uint32_t)(kc->pred_store - 1u) : ISA_PT;
    set_recent_ptr(kc, ptr); mark_war_r(kc, rsm, 8u);
    CodeOp *op = emit_op(kc, kind); op->a = rsm; op->b = ptr->regs[0]; op->c = kc->ur_desc; op->d = zp; op->offset = goff; op->pred = pred; op->is_store = 1u;
    op_add_gptr(op, ptr, kc->ur_desc); op_add_r(&op->reads, rsm); op_add_r(&op->mem_addr_reads, rsm); op_add_pr(&op->preads, zp); op_add_pr(&op->preads, pred); return op; }
static void add_map_live(RegSet *live, const Skl2Map *m) { for (size_t i = 0u; i < m->len; ++i) { Val *v = (Val *)skl2_map_get(m, m->order[i]); if (v != NULL) op_add_val(live, v); } }
static RegSet all_live_regs(KernelCompiler *kc) {
    RegSet live; rset_clear(&live); for (size_t s = 0u; s < kc->scope_depth; ++s) add_map_live(&live, &kc->scopes[s]);
    add_map_live(&live, &kc->param_loaded); add_map_live(&live, &kc->cached_sr);
    for (size_t t = 0u; t < kc->temp_depth; ++t) for (size_t i = 0u; i < kc->temp_stack[t].len; ++i) if (kc->temp_stack[t].items[i] != NULL) op_add_val(&live, (Val *)kc->temp_stack[t].items[i]);
    return live; }
static uint64_t all_live_urs(const KernelCompiler *kc) {
    uint64_t m = 0ull;
    for (size_t s = 0u; s < kc->scope_depth; ++s) for (size_t i = 0u; i < kc->scopes[s].len; ++i) {
        const Val *v = (const Val *)skl2_map_get(&kc->scopes[s], kc->scopes[s].order[i]);
        if (v != NULL && v->is_ureg) for (uint8_t k = 0u; k < v->nregs; ++k) if (v->urs[k] < 63u) m |= (1ull << v->urs[k]); }
    return m; }
static void free_dead_val(RegAlloc *ra, const RegSet *live, const Val *v) { uint8_t dead[SKL2_MAX_REGS_PER_VAL], dn = 0u; for (uint8_t i = 0u; i < v->nregs; ++i) { if (!rset_has(live, v->regs[i])) dead[dn++] = v->regs[i]; } if (dn > 0u) ra_free_regs(ra, dead, dn); }
static void free_if_unreferenced(KernelCompiler *kc, const Val *v) {
    if (v->is_ureg) { uint64_t lu = all_live_urs(kc); for (uint8_t k = 0u; k < v->nregs; ++k) if (v->urs[k] < 63u && (lu & (1ull << v->urs[k])) == 0ull) kc->ur_used &= ~((1ull << v->urs[k]) & ~kc->ur_pinned); return; }
    RegSet live = all_live_regs(kc); free_dead_val(&kc->alloc, &live, v); }
static void push_temps(KernelCompiler *kc) { if (kc->temp_depth >= 64u) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "expression nesting exceeds 64"); kc->temp_ur_stack[kc->temp_depth] = 0ull; skl2_vec_init(&kc->temp_stack[kc->temp_depth++]); }
static void pop_temps(KernelCompiler *kc, const Val *keep) {
    Skl2Vec popped = kc->temp_stack[--kc->temp_depth]; uint64_t tu = kc->temp_ur_stack[kc->temp_depth];
    if (tu != 0ull) { uint64_t ku = all_live_urs(kc); if (keep != NULL && keep->is_ureg) for (uint8_t k = 0u; k < keep->nregs; ++k) if (keep->urs[k] < 63u) ku |= (1ull << keep->urs[k]); kc->ur_used &= ~(tu & ~ku & ~kc->ur_pinned); }
    if (popped.len > 0u) { RegSet live = all_live_regs(kc); if (keep != NULL) op_add_val(&live, keep); for (size_t i = 0u; i < popped.len; ++i) free_dead_val(&kc->alloc, &live, (Val *)popped.items[i]); }
    skl2_vec_free(&popped); }
static void push_scope(KernelCompiler *kc) { if (kc->scope_depth >= 64u) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "scope nesting exceeds 64"); skl2_map_init(&kc->scopes[kc->scope_depth++]); }
static void pop_scope(KernelCompiler *kc) { Skl2Map frame = kc->scopes[--kc->scope_depth]; for (size_t i = 0u; i < frame.len; ++i) { Val *v = (Val *)skl2_map_get(&frame, frame.order[i]); if (v != NULL) free_if_unreferenced(kc, v); } skl2_map_free(&frame); }
static Val *lookup_var(KernelCompiler *kc, const char *name) { for (size_t s = kc->scope_depth; s > 0u; --s) { Val *v = (Val *)skl2_map_get(&kc->scopes[s - 1u], name); if (v != NULL) return v; } return NULL; }
static void bind_var(KernelCompiler *kc, const char *name, Val *v) { skl2_map_set(&kc->scopes[kc->scope_depth - 1u], name, v); }
static Val *alloc_val(KernelCompiler *kc, const char *vtype, int temp, const RegSet *avoid) {
    Val *v = (Val *)skl2_arena_alloc(kc->a, sizeof(Val));
    v->vtype = vtype; v->nregs = type_regs(vtype); v->is_temp = (uint8_t)(temp ? 1u : 0u);
    if (!ra_alloc(&kc->alloc, v->nregs, type_align(vtype), temp || kc->alloc.max_regs >= 80u, avoid, v->regs)) {
        uint32_t saved = kc->alloc.max_regs; kc->alloc.max_regs = SKL2_REG_LIMIT;
        int ok = saved < SKL2_REG_LIMIT && ra_alloc(&kc->alloc, v->nregs, type_align(vtype), temp, avoid, v->regs);
        if (!ok) skl2_fail(kc->err, "E_REG_SPILL", kc->file, kc->cur_line, "register allocator exhausted (need %u aligned %u, peak %u)", v->nregs, type_align(vtype), kc->alloc.peak); }
    if (temp) skl2_vec_push(&kc->temp_stack[kc->temp_depth - 1u], v);
    return v; }
static Val *alloc_val_war(KernelCompiler *kc, const char *vtype, int temp) {
    RegSet av; rset_clear(&av); uint32_t cur = (uint32_t)kc->op_len + (kc->alloc.max_regs < 80u ? 6u : 0u);
    for (uint32_t r = 0u; r < 255u; ++r) if (kc->war_until[r] > cur) rset_add(&av, r);
    return alloc_val(kc, vtype, temp, &av); }
static uint32_t tmp_r(KernelCompiler *kc, const char *vtype) { return alloc_val_war(kc, vtype, 1)->regs[0]; }
static void emit_ldc_raw(KernelCompiler *kc, uint32_t dst_r, uint32_t width, uint32_t c_off, uint32_t raddr) {
    Val *tv = NULL;
    if (c_off > 0x7FFCu) { tv = alloc_val_war(kc, "u32", 0); if (raddr == ISA_RZ) { emit_mov_i(kc, tv->regs[0], c_off); } else { emit_iadd3_i(kc, tv->regs[0], raddr, c_off, ISA_RZ, 0); } c_off = 0u; raddr = tv->regs[0]; }
    CodeOp *op = emit_op(kc, OP_LDC); op->a = dst_r; op->b = c_off; op->c = width; op->d = raddr; op->var_lat = 1u;
    if (raddr < 255u) { op_add_r(&op->reads, raddr); op_add_r(&op->mem_addr_reads, raddr); }
    op_add_r(&op->writes, dst_r); if (width == 64u) { op_add_r(&op->writes, dst_r + 1u); } if (tv != NULL) { ra_free_regs(&kc->alloc, tv->regs, 1u); } }
static void emit_ldc32(KernelCompiler *kc, uint32_t dst_r, uint32_t c_off, uint32_t raddr) {
    uint32_t rem = c_off & 3u, al = c_off & ~3u; if (rem == 0u) { emit_ldc_raw(kc, dst_r, 32u, c_off, raddr); return; }
    Val *w0 = alloc_val_war(kc, "u32", 0), *w1 = alloc_val_war(kc, "u32", 0); emit_ldc_raw(kc, w0->regs[0], 32u, al, raddr); emit_ldc_raw(kc, w1->regs[0], 32u, al + 4u, raddr);
    emit_ri(kc, OP_PRMT_I, dst_r, w0->regs[0], 0x3210u + rem * 0x1111u, w1->regs[0]); ra_free_regs(&kc->alloc, w0->regs, 1u); ra_free_regs(&kc->alloc, w1->regs, 1u); }
static void emit_ldc(KernelCompiler *kc, const Val *d, uint32_t c_off, uint32_t width, uint32_t raddr, int align8) {
    if (width == 64u && (c_off & 7u) == 0u && align8) { emit_ldc_raw(kc, d->regs[0], 64u, c_off, raddr); return; }
    if (width == 64u) { int hi1 = raddr == d->regs[0]; emit_ldc32(kc, d->regs[hi1], c_off + (hi1 ? 4u : 0u), raddr); emit_ldc32(kc, d->regs[1 - hi1], c_off + (hi1 ? 0u : 4u), raddr); } else { emit_ldc32(kc, d->regs[0], c_off, raddr); } }
static Val *dst_for(KernelCompiler *kc, const char *vtype, Val *hint, int any_scalar, int non_f32) {
    if (hint != NULL) {
        if ((any_scalar && hint->nregs == 1u) || (non_f32 && hint->nregs == 1u && strcmp(hint->vtype, "f32") != 0)) return hint;
        if (!any_scalar && !non_f32 && strcmp(hint->vtype, vtype) == 0) return hint; }
    return alloc_val_war(kc, vtype, 1); }
static Val *make_typed_rz(KernelCompiler *kc, const char *vtype) { Val *v = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); v->vtype = vtype; v->nregs = 1u; v->regs[0] = ISA_RZ; return v; }
static Val *make_rz_val(KernelCompiler *kc) { return make_typed_rz(kc, "u32"); }
static Val *ensure_gpr(KernelCompiler *kc, Val *v) { if (v->nregs != 1u || v->regs[0] != ISA_RZ) return v; Val *d = alloc_val(kc, v->vtype, 1, NULL); emit_mov_i(kc, d->regs[0], 0u); return d; }
static Val *make_lane_val(KernelCompiler *kc, const Val *base, uint32_t idx) { Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); r->vtype = strncmp(base->vtype, "f32", sizeof("f32") - 1u) == 0 ? "f32" : "u32"; r->nregs = 1u; if (base->is_ureg) { r->is_ureg = r->is_wuni = 1u; r->urs[0] = base->urs[idx]; r->regs[0] = ISA_RZ; } else r->regs[0] = base->regs[idx]; return r; }
static SmemEntry *smem_lookup(KernelCompiler *kc, const Skl2Expr *arg) { if (arg->kind != EXPR_IDENT || !skl2_map_has(&kc->smem, arg->sval)) skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined shared array"); return (SmemEntry *)skl2_map_get(&kc->smem, arg->sval); }
static int try_eval_num(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) { return skl2_try_eval_meta(kc->a, e, &kc->consts, mv) && (mv->kind == META_INT || mv->kind == META_FLOAT); }
static int try_eval_int(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) { return skl2_try_eval_meta(kc->a, e, &kc->consts, mv) && mv->kind == META_INT; }
static int is_wide_int(const Skl2MetaVal *mv) { return mv->kind == META_INT && (mv->is_u64 || mv->ival > 0xFFFFFFFFll || mv->ival < -0x80000000ll); }
static int is_u32_const(const Skl2MetaVal *mv) { return mv->kind == META_INT && !mv->is_u64 && mv->ival >= 0 && mv->ival <= 0xFFFFFFFFll; }
static Val *retype_val(KernelCompiler *kc, Val *v, const char *vt) { if (strcmp(v->vtype, vt) == 0) { return v; } Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); *r = *v; r->vtype = vt; return r; }
static int try_val_num(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv);
static int is_i32_expr(KernelCompiler *kc, const Skl2Expr *e) {
    if (e == NULL) return 0;
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); if (v != NULL) return strcmp(v->vtype, "i32") == 0; ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval); return ps != NULL && strcmp(ps->vtype, "i32") == 0; }
    if (e->kind == EXPR_CALL) return strcmp(e->sval, "min_i32") == 0 || strcmp(e->sval, "max_i32") == 0;
    if (e->kind == EXPR_UN) return strcmp(e->op, "!") != 0 && is_i32_expr(kc, e->a);
    if (e->kind == EXPR_BIN) return cmp_op_code(e->op) == 0u && strcmp(e->op, "&&") != 0 && strcmp(e->op, "||") != 0 && ((strcmp(e->op, "<<") == 0 || strcmp(e->op, ">>") == 0) ? is_i32_expr(kc, e->a) : (is_i32_expr(kc, e->a) || is_i32_expr(kc, e->b)));
    return e->kind == EXPR_TERNARY && (is_i32_expr(kc, e->b) || is_i32_expr(kc, e->c)); }
static int is_f32_expr(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal mv; if (e == NULL) return 0;
    if (e->kind == EXPR_FLOAT || (try_val_num(kc, e, &mv) && mv.kind == META_FLOAT)) return 1;
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); if (v != NULL) return strncmp(v->vtype, "f32", sizeof("f32") - 1u) == 0; ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval); return ps != NULL && strncmp(ps->vtype, "f32", sizeof("f32") - 1u) == 0; }
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD || e->kind == EXPR_UN) return (e->kind != EXPR_UN || strcmp(e->op, "!") != 0) && is_f32_expr(kc, e->a);
    if (e->kind == EXPR_TERNARY) return is_f32_expr(kc, e->b) || is_f32_expr(kc, e->c);
    if (e->kind == EXPR_BIN) return cmp_op_code(e->op) == 0u && strcmp(e->op, "&&") != 0 && strcmp(e->op, "||") != 0 && (is_f32_expr(kc, e->a) || is_f32_expr(kc, e->b));
    if (e->kind == EXPR_CALL) { static const char *const kF[] = { "u32_to_f32", "i32_to_f32", "u32_as_f32", "bf16_lo", "bf16_hi", "bf16_to_f32", "fabsf", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast", "silu", "maxf", "minf", "fma", "fmul_rz", "param_f32", "e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32", "warp_sum", "warp_max", "oct_sum", "oct_max", "quad_max", "quad_sum", "dyn_lds32_f32" }; return str_in(e->sval, kF, sizeof(kF) / sizeof(kF[0])); }
    return 0; }
static int expr_touches_ureg(KernelCompiler *kc, const Skl2Expr *e) {
    if (e == NULL) return 0;
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); return v != NULL && v->is_ureg != 0u; }
    if (expr_touches_ureg(kc, e->a) || expr_touches_ureg(kc, e->b) || expr_touches_ureg(kc, e->c)) return 1;
    for (size_t i = 0u; i < e->arg_count; ++i) if (expr_touches_ureg(kc, e->args[i])) return 1;
    return 0; }
static Skl2Expr meta_leaf_expr(const Skl2MetaVal *mv) { return mv->kind == META_FLOAT ? (Skl2Expr){ .kind = EXPR_FLOAT, .fval = mv->fval } : (Skl2Expr){ .kind = EXPR_INT, .ival = mv->ival, .is_u64 = mv->is_u64, .explicit_u = mv->explicit_u }; }
static int eval_meta_bin_vals(Skl2Arena *a, const char *op, const Skl2MetaVal *lv, const Skl2MetaVal *rv, Skl2MetaVal *mv) { Skl2Expr le = meta_leaf_expr(lv), re = meta_leaf_expr(rv), be = { .kind = EXPR_BIN, .op = op, .a = &le, .b = &re }; return skl2_try_eval_meta(a, &be, NULL, mv) && (mv->kind == META_INT || mv->kind == META_FLOAT); }
static int try_val_call_const_inner(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) {
    if (strcmp(e->sval, "smem_base") == 0 && e->arg_count == 1u && e->args[0]->kind == EXPR_IDENT && skl2_map_has(&kc->smem, e->args[0]->sval)) { memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->ival = (int64_t)smem_lookup(kc, e->args[0])->offset; return 1; }
    if (strcmp(e->sval, "dyn_smem_base") == 0 && e->arg_count == 0u) { kc->uses_dyn_smem = 1u; memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->ival = (int64_t)((kc->smem_bytes + 15u) & ~15u); return 1; }
    if (strcmp(e->sval, "warp_id") == 0 && e->arg_count == 0u && kc->kdef->block > 0u && kc->kdef->block <= 32u) { memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->explicit_u = 1u; return 1; }
    if (strcmp(e->sval, "mul_wide_u32") == 0 && e->arg_count == 2u) {
        Skl2MetaVal a0, a1; if (!try_val_num(kc, e->args[0], &a0) || !try_val_num(kc, e->args[1], &a1) || !is_u32_const(&a0) || !is_u32_const(&a1)) return 0;
        memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->ival = (int64_t)((uint64_t)(uint32_t)a0.ival * (uint64_t)(uint32_t)a1.ival); mv->is_u64 = mv->explicit_u = 1u; return 1; }
    if (e->arg_count != 1u) return 0;
    if (strcmp(e->sval, "const_p2") == 0) { Skl2MetaVal pv; uint32_t px; int ok = try_val_num(kc, e->args[0], &pv) && pv.kind == META_INT && !is_wide_int(&pv) && (px = (uint32_t)pv.ival) != 0u && (px & (px - 1u)) == 0u; memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->ival = ok ? 1 : 0; mv->explicit_u = 1u; return 1; }
    Skl2MetaVal av; if (!try_val_num(kc, e->args[0], &av)) return 0;
    memset(mv, 0, sizeof(*mv));
    if (strcmp(e->sval, "f32_as_u32") == 0 && av.kind == META_FLOAT) { mv->kind = META_INT; mv->ival = (int64_t)isa_f32_bits(av.fval); mv->explicit_u = 1u; return 1; }
    if (av.kind != META_INT || is_wide_int(&av)) return 0;
    uint32_t x = (uint32_t)av.ival;
    if (strcmp(e->sval, "u32_to_u64") == 0 && !is_i32_expr(kc, e->args[0])) { mv->kind = META_INT; mv->ival = (int64_t)x; mv->is_u64 = mv->explicit_u = 1u; return 1; }
    if (strcmp(e->sval, "u32_as_f32") == 0) { float f = 0.0f; memcpy(&f, &x, sizeof(f)); mv->kind = META_FLOAT; mv->fval = (double)f; return 1; }
    if (strcmp(e->sval, "u32_to_f32") == 0 && !is_i32_expr(kc, e->args[0])) { mv->kind = META_FLOAT; mv->fval = (double)(float)x; return 1; }
    if (strcmp(e->sval, "ctz") == 0 && x != 0u) { mv->kind = META_INT; mv->ival = __builtin_ctz(x); mv->explicit_u = 1u; return 1; }
    if (strcmp(e->sval, "popc") == 0) { mv->kind = META_INT; mv->ival = __builtin_popcount(x); mv->explicit_u = 1u; return 1; }
    if (strcmp(e->sval, "bswap32") == 0) { mv->kind = META_INT; mv->ival = (int64_t)__builtin_bswap32(x); mv->explicit_u = 1u; return 1; }
    return 0; }
static int try_val_call_const(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) { int prev_cs = kc->ctx_sgn; kc->ctx_sgn = -1; int r = try_val_call_const_inner(kc, e, mv); kc->ctx_sgn = prev_cs; return r; }
static int is_neg_lit_expr(const Skl2Expr *e) { return e != NULL && ((e->kind == EXPR_INT && !e->is_u64 && e->ival < 0 && e->sval == NULL) || (e->kind == EXPR_UN && strcmp(e->op, "-") == 0)); }
static int try_val_bin_const(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) {
    Skl2MetaVal lv, rv; int prev_cs = kc->ctx_sgn, is_cmp = cmp_op_code(e->op) != 0u, is_bool = is_cmp || strcmp(e->op, "&&") == 0 || strcmp(e->op, "||") == 0;
    if (is_bool) kc->ctx_sgn = -1;
    if (!try_val_num(kc, e->a, &lv)) { kc->ctx_sgn = prev_cs; return 0; }
    if (strcmp(e->op, "&&") == 0 || strcmp(e->op, "||") == 0) {
        int is_or = e->op[0] == '|', a = meta_truthy(&lv) != 0;
        if (a == is_or) { kc->ctx_sgn = prev_cs; memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->ival = is_or; return 1; }
        int ok_r = try_val_num(kc, e->b, &rv); kc->ctx_sgn = prev_cs; if (!ok_r) return 0;
        memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->ival = meta_truthy(&rv) ? 1 : 0; return 1; }
    int ok_b = try_val_num(kc, e->b, &rv); kc->ctx_sgn = prev_cs; if (!ok_b) return 0;
    if (lv.kind == META_FLOAT && rv.kind == META_FLOAT) {
        Skl2MetaVal fv = lv, gv = rv; fv.fval = (double)(float)lv.fval; gv.fval = (double)(float)rv.fval;
        if (!eval_meta_bin_vals(kc->a, e->op, &fv, &gv, mv)) return 0;
        if (mv->kind == META_FLOAT) mv->fval = (double)(float)mv->fval;
        return 1; }
    if (lv.kind != META_INT || rv.kind != META_INT) return 0;
    if (is_wide_int(&lv) || is_wide_int(&rv) || (strcmp(e->op, "<<") == 0 && rv.ival >= 32 && rv.ival < 64)) return eval_meta_bin_vals(kc->a, e->op, &lv, &rv, mv);
    uint32_t x = (uint32_t)lv.ival, y = (uint32_t)rv.ival, r = 0u;
    int i32_op = is_i32_expr(kc, e->a) || is_i32_expr(kc, e->b), exp_u = !i32_op && (lv.explicit_u || rv.explicit_u);
    int neg_s = !i32_op && !exp_u && (lv.ival < 0 || rv.ival < 0) && lv.ival < 0x80000000ll && rv.ival < 0x80000000ll;
    int sgn = i32_op || (!exp_u && (kc->ctx_sgn >= 0 ? (kc->ctx_sgn == 1 || ((is_cmp || strcmp(e->op, "/") == 0) && neg_s)) : neg_s));
    if (is_cmp) {
        int32_t sx = (int32_t)x, sy = (int32_t)y;
        int c = strcmp(e->op, "==") == 0 ? (x == y) : (strcmp(e->op, "!=") == 0 ? (x != y) : (strcmp(e->op, "<") == 0 ? (sgn ? sx < sy : x < y) : (strcmp(e->op, "<=") == 0 ? (sgn ? sx <= sy : x <= y) : (strcmp(e->op, ">") == 0 ? (sgn ? sx > sy : x > y) : (sgn ? sx >= sy : x >= y)))));
        memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->ival = c; return 1; }
    int sh_op = strcmp(e->op, "<<") == 0 || strcmp(e->op, ">>") == 0, sh_neg = is_neg_lit_expr(e->a) && lv.ival < 0 && lv.ival < 0x80000000ll;
    int sh_sgn = is_i32_expr(kc, e->a) || (!lv.explicit_u && (kc->ctx_sgn >= 0 ? (kc->ctx_sgn == 1 || sh_neg) : lv.ival < 0));
    if (strcmp(e->op, "+") == 0) r = x + y; else if (strcmp(e->op, "-") == 0) r = x - y; else if (strcmp(e->op, "*") == 0) r = x * y;
    else if (strcmp(e->op, "/") == 0 && y != 0u) r = sgn ? (uint32_t)(((int32_t)x == INT32_MIN && (int32_t)y == -1) ? INT32_MIN : ((int32_t)x / (int32_t)y)) : (x / y);
    else if (strcmp(e->op, "&") == 0) r = x & y; else if (strcmp(e->op, "|") == 0) r = x | y; else if (strcmp(e->op, "^") == 0) r = x ^ y;
    else if (strcmp(e->op, "<<") == 0 && rv.ival >= 0 && rv.ival < 32) r = x << (unsigned)rv.ival;
    else if (strcmp(e->op, ">>") == 0 && rv.ival >= 0 && rv.ival < 32) r = sh_sgn ? (uint32_t)((int32_t)x >> (unsigned)rv.ival) : (x >> (unsigned)rv.ival);
    else return 0;
    memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->explicit_u = (uint8_t)(sh_op ? (!is_i32_expr(kc, e->a) && lv.explicit_u) : exp_u);
    if ((sh_op ? sh_sgn : sgn) || (!mv->explicit_u && (strcmp(e->op, "-") == 0 || strcmp(e->op, "+") == 0 || strcmp(e->op, "*") == 0) && lv.ival >= -0x80000000ll && lv.ival <= 0x7FFFFFFFll && rv.ival >= -0x80000000ll && rv.ival <= 0x7FFFFFFFll)) {
        int64_t s64 = strcmp(e->op, "+") == 0 ? lv.ival + rv.ival : (strcmp(e->op, "-") == 0 ? lv.ival - rv.ival : (strcmp(e->op, "*") == 0 ? lv.ival * rv.ival : (int64_t)(int32_t)r));
        if ((sh_op ? sh_sgn : sgn) || (s64 >= -0x80000000ll && s64 <= 0x7FFFFFFFll)) { mv->ival = (sh_op ? sh_sgn : sgn) ? (int64_t)(int32_t)r : s64; return 1; } }
    mv->ival = (int64_t)r; return 1; }
static int try_val_num(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) {
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); if (v != NULL) { if (v->unset_mask == 0u && v->has_cval) { *mv = v->cval; return 1; } return 0; } if (skl2_map_has(&kc->param_offsets, e->sval)) return 0; }
    if (e->kind == EXPR_CALL) return try_val_call_const(kc, e, mv);
    if (e->kind == EXPR_UN) {
        Skl2MetaVal av; if (!try_val_num(kc, e->a, &av)) return 0;
        if (is_wide_int(&av)) { Skl2Expr ae = meta_leaf_expr(&av), ue = { .kind = EXPR_UN, .op = e->op, .a = &ae }; return skl2_try_eval_meta(kc->a, &ue, NULL, mv); }
        if (strcmp(e->op, "-") == 0 && av.kind == META_FLOAT) { *mv = av; mv->fval = (double)(-(float)av.fval); return 1; }
        if (strcmp(e->op, "!") == 0) { memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->ival = meta_truthy(&av) ? 0 : 1; return 1; }
        if (av.kind != META_INT) return 0;
        int i32_a = is_i32_expr(kc, e->a), sgn = i32_a || !av.explicit_u; uint32_t x = (uint32_t)av.ival;
        memset(mv, 0, sizeof(*mv)); mv->kind = META_INT; mv->explicit_u = (uint8_t)(!i32_a && av.explicit_u);
        if (strcmp(e->op, "-") == 0) { if (!i32_a && !av.explicit_u && av.ival >= 0 && av.ival <= 0x80000000ll) { mv->ival = -av.ival; return 1; } x = 0u - x; }
        else if (strcmp(e->op, "~") == 0) x = ~x; else return 0;
        mv->ival = sgn ? (int64_t)(int32_t)x : (int64_t)x; return 1; }
    if (e->kind == EXPR_TERNARY) { Skl2MetaVal cv; return try_val_num(kc, e->a, &cv) && try_val_num(kc, meta_truthy(&cv) ? e->b : e->c, mv); }
    return e->kind == EXPR_BIN ? try_val_bin_const(kc, e, mv) : try_eval_num(kc, e, mv); }
static int try_val_int(KernelCompiler *kc, const Skl2Expr *e, Skl2MetaVal *mv) { return try_val_num(kc, e, mv) && mv->kind == META_INT; }
static const char *flip_cmp_op(const char *op) { return strcmp(op, "<") == 0 ? ">" : (strcmp(op, ">") == 0 ? "<" : (strcmp(op, "<=") == 0 ? ">=" : (strcmp(op, ">=") == 0 ? "<=" : op))); }
static int scope_uses_regs(KernelCompiler *kc, const Val *d) {
    RegSet live; rset_clear(&live); for (size_t s = 0u; s < kc->scope_depth; ++s) add_map_live(&live, &kc->scopes[s]);
    add_map_live(&live, &kc->param_loaded); add_map_live(&live, &kc->cached_sr);
    for (uint8_t i = 0u; i < d->nregs; ++i) { if (rset_has(&live, d->regs[i])) return 1; } return 0; }
static int64_t const_int(KernelCompiler *kc, const Skl2Expr *e, const char *what) { Skl2MetaVal mv; if (!try_eval_int(kc, e, &mv) || mv.is_u64) skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s must be a signed 64-bit compile-time integer constant", what); return mv.ival; }
static int64_t const_int_range(KernelCompiler *kc, const Skl2Expr *e, int64_t lo, int64_t hi, const char *what) {
    Skl2MetaVal mv; if (!try_eval_int(kc, e, &mv)) skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s must be a compile-time integer constant", what);
    if (mv.is_u64 || mv.ival < lo || mv.ival > hi) skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s %" PRId64 " out of range %" PRId64 "..%" PRId64, what, mv.ival, lo, hi);
    return mv.ival; }
static const char *strip_synth_pfx(const char *p) {
    while (p[0] == '_' && p[1] == '_') {
        const char *q = p[2] == 'm' ? (p + 3) : ((p[2] == 'r' && p[3] == 'a') ? (p + 4) : NULL);
        if (q == NULL || !isdigit((unsigned char)*q)) break;
        while (isdigit((unsigned char)*q)) q++;
        if (*q != '_') break;
        p = q + 1; }
    return p; }
static void check_undef(KernelCompiler *kc, const char *name) {
    const char *du = strstr(name, "__");
    if (du != NULL) {
        const char *last = du; while ((du = strstr(last + 2, "__")) != NULL) last = du;
        char *base = skl2_arena_strndup(kc->a, name, (size_t)(last - name)); int64_t *n = (int64_t *)skl2_map_get(&kc->kdef->reg_arrays, base);
        if (n != NULL) skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "register array %s index %s out of range 0..%" PRId64, strip_synth_pfx(base), last + 2, *n - 1); }
    skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined identifier '%s'", name); }
static void fail_uninit(KernelCompiler *kc, const char *name) {
    char nm[256]; const char *p = strip_synth_pfx(name), *du = strstr(p, "__");
    if (du != NULL && isdigit((unsigned char)du[2])) { const char *q = du + 2; while (isdigit((unsigned char)*q)) q++; if (*q == '\0') { snprintf(nm, sizeof(nm), "%.*s[%s]", (int)(du - p), p, du + 2); goto fail; } }
    snprintf(nm, sizeof(nm), "%s", p);
fail: skl2_fail(kc->err, "E_UNINIT", kc->file, kc->cur_line, "register '%s' is read before it is assigned", nm); }
static CodeOp *make_nop_op(Skl2Arena *a, uint8_t wait, uint8_t stall) { CodeOp *nop = alloc_code_op(a, OP_NOP); nop->wait = nop->forced_wait = wait; nop->stall = stall; nop->yield_flag = 1u; return nop; }
static void check_f32_const_mix(KernelCompiler *kc, const char *vt, const Skl2MetaVal *c, const char *what) { if ((strcmp(vt, "f32") == 0) != (c->kind == META_FLOAT)) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed %s and %s constant in %s", vt, c->kind == META_FLOAT ? "float" : "integer", what); }
static void require_nregs(KernelCompiler *kc, const Val *v, uint8_t need, const char *what) { if (v->nregs != need) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "%s expects %u-reg value, got %s (%u regs)", what, (unsigned)need, v->vtype, (unsigned)v->nregs); }
static Val *get_param(KernelCompiler *kc, const char *name, Val *hint) {
    Val *ex = (Val *)skl2_map_get(&kc->param_loaded, name);
    if (ex != NULL) return ex;
    ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, name); uint8_t nr = type_regs(ps->vtype);
    int can_ur = kc->kdef->regs >= 16u && (kc->kdef->regs >= 56u || ps->is_ptr || ps->pbytes == 4u) && ps->c_off < 0x8000u &&
                 ((ps->pbytes == 4u && nr == 1u && (ps->c_off & 3u) == 0u) || (ps->pbytes == 8u && nr == 2u && (ps->c_off & 7u) == 0u));
    int ur = can_ur ? kc_get_uni(kc, 1u, ps->c_off, nr) : -1;
    if (ur >= 0 && kc->temp_depth > 0u && kc->kdef->regs >= 56u) {
        Val *tv = dst_for(kc, ps->vtype, hint, 0, 0); if (tv != hint) { tv->is_wuni = 1u; }
        for (uint8_t k = 0u; k < nr; ++k) { emit_mov_u(kc, tv->regs[k], (uint32_t)ur + k); }
        return tv; }
    Val *v = alloc_val(kc, ps->vtype, 0, NULL); v->is_wuni = 1u;
    if (ur >= 0) { for (uint8_t k = 0u; k < nr; ++k) { emit_mov_u(kc, v->regs[k], (uint32_t)ur + k); } }
    else if (ps->pbytes < 4u) {
        uint32_t bit_off = (ps->c_off & 3u) * 8u, mask = ps->pbytes == 1u ? 0xFFu : 0xFFFFu;
        emit_ldc(kc, v, ps->c_off & ~3u, 32u, ISA_RZ, 1);
        if (bit_off != 0u) { emit_shf_r_i(kc, v->regs[0], bit_off, v->regs[0], 0); }
        if (bit_off + ps->pbytes * 8u < 32u) { emit_lop3_i(kc, v->regs[0], v->regs[0], mask, 0xC0u, PIPE_GEN); }
    } else if (v->nregs == 1u) { emit_ldc(kc, v, ps->c_off, 32u, ISA_RZ, 1); }
    else { for (uint8_t k = 0u; k < v->nregs; k += 2u) { emit_ldc_raw(kc, v->regs[k], 64u, ps->c_off + k * 4u, ISA_RZ); } }
    skl2_map_set(&kc->param_loaded, name, v); return v; }
static Val *get_sr(KernelCompiler *kc, const char *key, Val *hint) {
    Val *ex = (Val *)skl2_map_get(&kc->cached_sr, key);
    if (ex != NULL) return ex;
    static const struct { const char *k; uint32_t id; int is_c0; } kSr[] = {
        {"ctaid_x", ISA_SR_CTAID_X, 0}, {"ctaid_y", ISA_SR_CTAID_Y, 0}, {"ctaid_z", ISA_SR_CTAID_Z, 0}, {"tid_x", ISA_SR_TID_X, 0},
        {"lane_id", ISA_SR_LANEID, 0}, {"ntid_x", ISA_C0_NTID_X, 1}, {"ntid_y", ISA_C0_NTID_Y, 1}, {"grid_x", ISA_C0_NCTAID_X, 1}, {"grid_y", ISA_C0_NCTAID_Y, 1} };
    Val *v = NULL;
    for (size_t i = 0u; i < sizeof(kSr) / sizeof(kSr[0]); ++i) if (strcmp(key, kSr[i].k) == 0) {
        int ur = (kc->kdef->regs >= 16u && i != 3u && i != 4u) ? kc_get_uni(kc, kSr[i].is_c0 ? 1u : 2u, kSr[i].id, 1u) : -1;
        if (ur >= 0 && kc->temp_depth > 0u && kc->kdef->regs >= 56u) {
            Val *tv = dst_for(kc, "u32", hint, 0, 1); if (tv != hint) { tv->is_wuni = 1u; } emit_mov_u(kc, tv->regs[0], (uint32_t)ur); return tv; }
        v = alloc_val(kc, "u32", 0, NULL);
        if (ur >= 0) { emit_mov_u(kc, v->regs[0], (uint32_t)ur); }
        else if (kSr[i].is_c0) { emit_ldc(kc, v, kSr[i].id, 32u, ISA_RZ, 1); }
        else { CodeOp *op = emit_op(kc, OP_S2R); op->a = v->regs[0]; op->b = kSr[i].id; op_add_val(&op->writes, v); op->var_lat = 1u; }
        if (strcmp(key, "tid_x") == 0) { v->is_tidx = v->is_wdiv = 1u; v->wuni_mask = ~31u; if (kc->kdef->block > 0u) v->inv_max = ~(kc->kdef->block - 1u); }
        else if (strcmp(key, "lane_id") == 0) { v->is_lane = 1u; v->inv_max = ~31u; }
        else v->is_wuni = 1u;
        break; }
    if (v == NULL && strcmp(key, "warp_id") == 0) { Val *tid = get_sr(kc, "tid_x", NULL); v = alloc_val(kc, "u32", 0, NULL); v->is_wuni = v->is_wdiv = v->is_wid = 1u; v->wslice_s = 1u; if (kc->kdef->block > 0u) v->inv_max = ~((kc->kdef->block - 1u) >> 5u); emit_shf_r_i(kc, v->regs[0], 5u, tid->regs[0], 0); }
    skl2_map_set(&kc->cached_sr, key, v); return v; }
static Val *eval_expr(KernelCompiler *kc, const Skl2Expr *e, Val *hint); static Val *eval_into(KernelCompiler *kc, const Skl2Expr *e, Val *dst);
static uint32_t eval_cond(KernelCompiler *kc, const Skl2Expr *e, uint32_t pred); static uint32_t eval_cmp_val(KernelCompiler *kc, Val *lhs_v, const Skl2Expr *rhs_e, const char *op_str, uint32_t pred);
static void compile_stmt(KernelCompiler *kc, const Skl2Stmt *st); static void compile_scoped_stmts(KernelCompiler *kc, const Skl2StmtList *stmts);
static void emit_store(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, uint32_t pred); static void emit_load_call(KernelCompiler *kc, const char *fn_name, Skl2Expr *const *args, Val *dst, int8_t forced_wr, uint32_t batch_id);
static Val *eval_addr_offset(KernelCompiler *kc, const Skl2Expr *e, int disp_mode, int32_t *out_off); static void push_cond_bounds(KernelCompiler *kc, const Skl2Expr *e);
static Val *as_u64(KernelCompiler *kc, Val *v) {
    if (strcmp(v->vtype, "u64") == 0 || v->nregs == 2u) return v;
    Val *d = alloc_val(kc, "u64", 1, NULL);
    if (v->regs[0] == ISA_RZ) { emit_mov_i(kc, d->regs[0], 0u); emit_mov_i(kc, d->regs[1], 0u); return d; }
    emit_mov_r(kc, d->regs[0], v->regs[0]); if (strcmp(v->vtype, "i32") == 0) emit_shf_r_i(kc, d->regs[1], 31u, v->regs[0], 1); else emit_mov_i(kc, d->regs[1], 0u); return d; }
static Val *const_u64(KernelCompiler *kc, int64_t val) { Val *d = alloc_val(kc, "u64", 1, NULL); emit_mov_i(kc, d->regs[0], (uint32_t)((uint64_t)val & 0xFFFFFFFFu)); emit_mov_i(kc, d->regs[1], (uint32_t)(((uint64_t)val >> 32u) & 0xFFFFFFFFu)); return d; }
static const char *const kFastAluCalls[] = { "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "ntid_x", "ntid_y", "grid_x", "grid_y", "warp_id", "u32_to_f32", "i32_to_f32", "bf16_lo", "bf16_to_f32", "fabsf", "bf16_hi", "f32_to_bf16", "maxf", "minf", "min_u32", "max_u32", "min_i32", "max_i32", "ctz", "brev", "popc", "pack_bf16x2", "hmul2_bf16", "cvt_f32x2_e4m3x2", "cvt_f32x2_e2m1x2", "cvt_f32x4_e2m1x4", "cvt_e4m3x2_bf16x2", "cvt_e4m3x4_bf16x4", "pack_u16x2", "prmt_i", "u64_pack", "u64_lo", "u64_hi", "u32_to_u64", "i32_to_u64", "mul_wide_u32", "bswap32", "bswap64", "fma", "fmul_rz", "u32_as_f32", "f32_as_u32", "lo_u32x2", "hi_u32x2", "smem_base", "dyn_smem_base", "pack_u32x2", "pack_u32x4", "pack_f32x4", "pack_u32x8", "cvt_e2m1x2_f32x2", "cvt_e2m1x4_f32x4", "cvt_e4m3x4_f32x4", "e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32", "pow2_ceil_e8m0_bits" };
static int is_const_param_call(KernelCompiler *kc, const Skl2Expr *e) {
    if ((strcmp(e->sval, "param_u32") != 0 && strcmp(e->sval, "param_f32") != 0 && strcmp(e->sval, "param_u64") != 0) || e->arg_count != 2u || e->args[0]->kind != EXPR_IDENT) { return 0; }
    ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->args[0]->sval); Skl2MetaVal omv; uint32_t wb = strcmp(e->sval, "param_u64") == 0 ? 8u : 4u;
    return ps != NULL && try_val_int(kc, e->args[1], &omv) && !omv.is_u64 && omv.ival >= 0 && (uint64_t)omv.ival + wb <= ps->pbytes && ((uint64_t)omv.ival % wb) == 0u; }
typedef struct HasLoadCtx { KernelCompiler *kc; int f; } HasLoadCtx;
static void has_load_cb(const Skl2Expr *e, void *ctx) {
    HasLoadCtx *hc = (HasLoadCtx *)ctx;
    static const char *const kPureSpec[] = { "ptr_add", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast", "silu" };
    if (hc->f || e->kind != EXPR_CALL || str_in(e->sval, kFastAluCalls, sizeof(kFastAluCalls) / sizeof(kFastAluCalls[0])) || str_in(e->sval, kPureSpec, sizeof(kPureSpec) / sizeof(kPureSpec[0])) || is_const_param_call(hc->kc, e)) { return; }
    hc->f = 1; }
static int expr_has_load(KernelCompiler *kc, const Skl2Expr *e) { HasLoadCtx hc = { kc, 0 }; skl2_walk_expr(e, has_load_cb, &hc); return hc.f; }
static uint32_t sm121_cta_occ(uint32_t threads, uint32_t regs, uint32_t smem_bytes);
static void emit_branch_cond(KernelCompiler *kc, const Skl2Expr *cond, const char *target, int branch_if_true);
static Val *emit_u64_shift_const(KernelCompiler *kc, Val *lhs, int64_t sh, Val *dst, int is_shl) {
    if (sh == 0) return lhs;
    Val *d = dst != NULL ? dst : alloc_val(kc, "u64", 1, NULL);
    if (sh >= 32) {
        if (is_shl) { if (sh == 32) emit_mov_r(kc, d->regs[1], lhs->regs[0]); else emit_ri(kc, OP_SHF_L_I, d->regs[1], lhs->regs[0], (uint32_t)(sh - 32), ISA_RZ); emit_mov_i(kc, d->regs[0], 0u); }
        else { if (sh == 32) emit_mov_r(kc, d->regs[0], lhs->regs[1]); else emit_shf_r_i(kc, d->regs[0], (uint32_t)(sh - 32), lhs->regs[1], 0); emit_mov_i(kc, d->regs[1], 0u); }
        return d; }
    uint32_t alo = lhs->regs[0], ahi = lhs->regs[1];
    if (is_shl) { emit_ri(kc, OP_SHF_L_I, d->regs[1], alo, (uint32_t)sh, ahi)->flags = 1; emit_ri(kc, OP_SHF_L_I, d->regs[0], alo, (uint32_t)sh, ISA_RZ); }
    else { emit_ri(kc, OP_SHF_L_I, d->regs[0], alo, (uint32_t)(32 - sh), ahi)->flags = 1; emit_shf_r_i(kc, d->regs[1], (uint32_t)sh, ahi, 0); }
    return d; }
static void begin_bssy(KernelCompiler *kc, const char *lbl_end, uint32_t *out_bar, const char **out_lbl) {
    if (kc->bssy_depth >= SKL2_BSSY_MAX_DEPTH) skl2_fail(kc->err, "E_SYNC_DEPTH", kc->file, kc->cur_line, "control-flow reconvergence depth exceeds SM121 limit (16) in kernel %s", kc->kdef->name);
    const char *lbl = new_label(kc, "RECONV"); uint32_t bar = kc->bssy_depth++; kc->bssy_end_lbl[bar] = lbl_end; kc->bssy_has_brk[bar] = 0u;
    CodeOp *op = emit_op(kc, OP_BSSY); op->a = bar; op->is_branch = 1u; op->target_label = lbl; *out_bar = bar; *out_lbl = lbl; }
static void end_bssy(KernelCompiler *kc, const char *lbl_end, uint32_t bar, const char *lbl_reconv) { emit_label(kc, lbl_end); emit_bar_op(kc, OP_BSYNC, bar, 0u, 0u); emit_label(kc, lbl_reconv); kc->bssy_depth--; }
static int expr_is_fast_alu(KernelCompiler *kc, const Skl2Expr *e);
static uint32_t commute_cmp_code(uint32_t c) { return (c & 8u) | ((c & 1u) << 2u) | (c & 2u) | ((c >> 2u) & 1u); }
static void emit_u64_cmp_step(KernelCompiler *kc, uint32_t pred, uint32_t a, uint32_t b, uint32_t cmp, int is_imm) { if (is_imm) emit_isetp_i(kc, pred, a, b, cmp, 1, 13u); else emit_setp_r(kc, OP_ISETP_R, pred, a, b, cmp, 1); }
static void emit_cond_sel(KernelCompiler *kc, const Skl2Expr *cond, const uint8_t *rd, uint8_t n, int t_imm, const uint8_t *tr, uint32_t ti, int f_imm, const uint8_t *fr, uint32_t fi) {
    if (n == 1u && !t_imm && tr[0] == ISA_RZ) { t_imm = 1; ti = 0u; }
    if (n == 1u && !f_imm && fr[0] == ISA_RZ) { f_imm = 1; fi = 0u; }
    if (n == 1u && cond->kind == EXPR_BIN && (strcmp(cond->op, "&&") == 0 || strcmp(cond->op, "||") == 0) && !expr_has_load(kc, cond->b)) {
        uint8_t t = (uint8_t)tmp_r(kc, "u32");
        emit_cond_sel(kc, cond->a, &t, 1u, t_imm, tr, ti, f_imm, fr, fi);
        emit_cond_sel(kc, cond->b, rd, 1u, cond->op[0] == '&' ? 0 : t_imm, cond->op[0] == '&' ? &t : tr, ti, cond->op[0] == '&' ? f_imm : 0, cond->op[0] == '&' ? fr : &t, fi);
        return; }
    uint32_t pred = eval_cond(kc, cond, 1u + (kc->ifconv_pred++ % 6u));
    if (t_imm && (!f_imm || fi == 0u)) emit_sel_i(kc, rd[0], f_imm ? ISA_RZ : fr[0], ti, pred, 1);
    else if (f_imm && (!t_imm || ti == 0u)) emit_sel_i(kc, rd[0], t_imm ? ISA_RZ : tr[0], fi, pred, 0);
    else for (uint8_t i = 0u; i < n; ++i) if (rd[i] != tr[i] || rd[i] != fr[i]) { if (tr[i] == fr[i]) emit_mov_lane(kc, rd[i], tr[i]); else emit_sel_r(kc, rd[i], tr[i], fr[i], pred); } }
static int try_emit_rel_branch_inner(KernelCompiler *kc, const Skl2Expr *cond, const char *target, int branch_if_true) {
    uint32_t raw_c = cond->kind == EXPR_BIN ? cmp_op_code(cond->op) : 0u;
    if (raw_c == 0u || raw_c == ISA_CMP_EQ || raw_c == ISA_CMP_NE) { return 0; }
    const Skl2Expr *le = cond->a, *re = cond->b; const char *op = cond->op;
    Skl2MetaVal lc, rc; int has_lc = try_val_num(kc, le, &lc), has_rc = try_val_num(kc, re, &rc);
    if (has_lc && has_rc) return 0;
    if (has_lc) { const Skl2Expr *t = le; le = re; re = t; op = flip_cmp_op(op); rc = lc; has_rc = 1; }
    push_temps(kc); Val *lv = eval_expr(kc, le, NULL), *rv = has_rc ? NULL : eval_expr(kc, re, NULL);
    if (has_rc) check_f32_const_mix(kc, lv->vtype, &rc, op);
    else if ((strcmp(lv->vtype, "f32") == 0) != (strcmp(rv->vtype, "f32") == 0)) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot compare %s and %s using '%s'", lv->vtype, rv->vtype, op);
    if (strcmp(lv->vtype, "u64") != 0 && !(has_rc ? is_wide_int(&rc) : strcmp(rv->vtype, "u64") == 0)) {
        uint32_t c = cmp_op_code(op); int is_f = strcmp(lv->vtype, "f32") == 0;
        if (has_rc) { if (is_f) emit_fsetp_i(kc, 0u, lv->regs[0], rc.fval, c, 13u); else emit_isetp_i(kc, 0u, lv->regs[0], (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu), c, strcmp(lv->vtype, "i32") != 0, 13u); }
        else emit_setp_r(kc, is_f ? OP_FSETP_R : OP_ISETP_R, 0u, lv->regs[0], rv->regs[0], c, is_f ? 0 : !(strcmp(lv->vtype, "i32") == 0 || strcmp(rv->vtype, "i32") == 0));
        emit_bra(kc, target, 0u, !branch_if_true); pop_temps(kc, NULL); return 1; }
    uint32_t cmp = cmp_op_code(op) ^ (branch_if_true ? 0u : 7u), blo = 0u, bhi = 0u;
    if (!has_rc && lv->nregs == 1u && (lv->regs[0] == ISA_RZ || strcmp(lv->vtype, "i32") != 0) && !(rv->nregs == 1u && (rv->regs[0] == ISA_RZ || strcmp(rv->vtype, "i32") != 0))) { Val *t = lv; lv = rv; rv = t; cmp = commute_cmp_code(cmp); }
    Val *lv64 = as_u64(kc, lv); uint32_t alo = lv64->regs[0], ahi = lv64->regs[1]; int bhi_z = 0, is_lt = cmp == ISA_CMP_LT || cmp == ISA_CMP_LE;
    if (has_rc) { blo = (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu); bhi = (uint32_t)(((uint64_t)rc.ival >> 32u) & 0xFFFFFFFFu); bhi_z = bhi == 0u; }
    else if (rv->nregs == 1u && (rv->regs[0] == ISA_RZ || strcmp(rv->vtype, "i32") != 0)) { blo = rv->regs[0]; bhi_z = 1; }
    else { Val *rv64 = as_u64(kc, rv); blo = rv64->regs[0]; bhi = rv64->regs[1]; bhi_z = bhi == ISA_RZ; }
    if (has_rc && ((blo == 0u && (cmp == ISA_CMP_LT || cmp == ISA_CMP_GE)) || (blo == 0xFFFFFFFFu && (cmp == ISA_CMP_LE || cmp == ISA_CMP_GT)))) {
        emit_isetp_i(kc, 0u, ahi, bhi, cmp, 1, 13u); emit_bra(kc, target, 0u, 0);
    } else if (bhi_z) {
        emit_isetp_i(kc, 5u, ahi, 0u, is_lt ? ISA_CMP_EQ : ISA_CMP_NE, 1, 13u); emit_u64_cmp_step(kc, 0u, alo, blo, cmp, has_rc);
        if (is_lt) { const char *sk = new_label(kc, "U64_SK"); emit_bra(kc, sk, 5u, 1); emit_bra(kc, target, 0u, 0); emit_label(kc, sk); }
        else { emit_bra(kc, target, 5u, 0); emit_bra(kc, target, 0u, 0); }
    } else {
        const char *sk = new_label(kc, "U64_SK");
        emit_u64_cmp_step(kc, 5u, ahi, bhi, is_lt ? ISA_CMP_LT : ISA_CMP_GT, has_rc); emit_u64_cmp_step(kc, 6u, ahi, bhi, ISA_CMP_NE, has_rc); emit_u64_cmp_step(kc, 0u, alo, blo, cmp, has_rc);
        emit_bra(kc, target, 5u, 0); emit_bra(kc, sk, 6u, 0); emit_bra(kc, target, 0u, 0); emit_label(kc, sk); }
    pop_temps(kc, NULL); return 1; }
static int try_emit_ureg_branch(KernelCompiler *kc, const Skl2Expr *cond, const char *target, int branch_if_true);
static int try_emit_rel_branch(KernelCompiler *kc, const Skl2Expr *cond, const char *target, int branch_if_true) { int prev_cs = kc->ctx_sgn; kc->ctx_sgn = -1; int r = try_emit_rel_branch_inner(kc, cond, target, branch_if_true); kc->ctx_sgn = prev_cs; return r; }
static void emit_branch_cond(KernelCompiler *kc, const Skl2Expr *cond, const char *target, int branch_if_true) {
    if (cond->kind == EXPR_BIN && (strcmp(cond->op, "&&") == 0 || strcmp(cond->op, "||") == 0)) {
        uint32_t pk = kc->alloc.peak > 16u ? kc->alloc.peak : 16u;
        if (!expr_touches_ureg(kc, cond) && expr_is_fast_alu(kc, cond) && pk + 16u <= kc->alloc.max_regs && sm121_cta_occ(kc->kdef->block, pk + 8u, kc->smem_bytes) == sm121_cta_occ(kc->kdef->block, pk, kc->smem_bytes)) {
            push_temps(kc); uint8_t r = (uint8_t)tmp_r(kc, "u32"); emit_cond_sel(kc, cond, &r, 1u, 1, NULL, 1u, 1, NULL, 0u);
            emit_isetp_i(kc, 0u, r, 0u, ISA_CMP_NE, 1, 13u); emit_bra(kc, target, 0u, !branch_if_true); pop_temps(kc, NULL); return; }
        int is_and = strcmp(cond->op, "&&") == 0;
        if (is_and ? !branch_if_true : branch_if_true) { emit_branch_cond(kc, cond->a, target, branch_if_true); emit_branch_cond(kc, cond->b, target, branch_if_true); return; }
        const char *skip = new_label(kc, is_and ? "SC_AND" : "SC_OR"); emit_branch_cond(kc, cond->a, skip, !branch_if_true); emit_branch_cond(kc, cond->b, target, branch_if_true); emit_label(kc, skip); return; }
    if (try_emit_ureg_branch(kc, cond, target, branch_if_true) || try_emit_rel_branch(kc, cond, target, branch_if_true)) return;
    push_temps(kc); emit_bra(kc, target, eval_cond(kc, cond, 0u), !branch_if_true); pop_temps(kc, NULL); }
static void emit_div_bssy_cond(KernelCompiler *kc, const Skl2Expr *cond, const char *lbl_end, const char *target, uint32_t *out_bar, const char **out_lbl) {
    if (expr_is_fast_alu(kc, cond)) {
        uint32_t pk = kc->alloc.peak > 16u ? kc->alloc.peak : 16u;
        int is_lg = cond->kind == EXPR_BIN && (strcmp(cond->op, "&&") == 0 || strcmp(cond->op, "||") == 0);
        if (!is_lg || (pk + 16u <= kc->alloc.max_regs && sm121_cta_occ(kc->kdef->block, pk + 8u, kc->smem_bytes) == sm121_cta_occ(kc->kdef->block, pk, kc->smem_bytes))) {
            uint32_t p = 1u + (kc->ifconv_pred++ % 6u); push_temps(kc);
            if (is_lg) { uint8_t r = (uint8_t)tmp_r(kc, "u32"); emit_cond_sel(kc, cond, &r, 1u, 1, NULL, 1u, 1, NULL, 0u); emit_isetp_i(kc, p, r, 0u, ISA_CMP_NE, 1, 13u); }
            else { p = eval_cond(kc, cond, p); }
            pop_temps(kc, NULL); begin_bssy(kc, lbl_end, out_bar, out_lbl); emit_bra(kc, target, p, 1); return; } }
    begin_bssy(kc, lbl_end, out_bar, out_lbl); emit_branch_cond(kc, cond, target, 0); }
static int stmts_definitely_terminate(KernelCompiler *kc, const Skl2StmtList *stmts) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i]; Skl2MetaVal cv;
        if (st->kind == STMT_RETURN || st->kind == STMT_BREAK) return 1;
        if (st->kind == STMT_IF && (try_val_num(kc, st->e1, &cv) ? stmts_definitely_terminate(kc, meta_truthy(&cv) ? &st->body : &st->else_body) : (st->else_body.len > 0u && stmts_definitely_terminate(kc, &st->body) && stmts_definitely_terminate(kc, &st->else_body)))) return 1; }
    return 0; }
static size_t snap_vals(KernelCompiler *kc, ValSnap **out_snaps) {
    size_t total = 0u, k = 0u;
    for (size_t s = 0u; s < kc->scope_depth; ++s) { total += kc->scopes[s].len; }
    if (total == 0u) { *out_snaps = NULL; return 0u; }
    ValSnap *arr = (ValSnap *)skl2_xmalloc(total * sizeof(ValSnap));
    for (size_t s = 0u; s < kc->scope_depth; ++s) { for (size_t i = 0u; i < kc->scopes[s].len; ++i) { Val *v = (Val *)skl2_map_get(&kc->scopes[s], kc->scopes[s].order[i]); arr[k++] = (ValSnap){v, *v}; } }
    *out_snaps = arr; return k; }
static uint32_t val_wuni_m(const Val *v) { return v == NULL ? 0u : (v->is_wuni ? ~0u : v->wuni_mask); }
static uint32_t kc_cur_regs(const KernelCompiler *kc) { uint32_t n = 0u; for (uint32_t r = 0u; r < SKL2_REG_LIMIT; ++r) n += kc->alloc.used[r] != 0u; return n; }
static int kc_can_if_regs(const KernelCompiler *kc, uint32_t need_r) {
    uint32_t rlim = (kc->kdef->regs >= 4u && kc->kdef->regs - 2u < SKL2_REG_LIMIT) ? kc->kdef->regs - 2u : SKL2_REG_LIMIT;
    uint32_t cur = kc_cur_regs(kc), pk = kc->alloc.peak > 16u ? kc->alloc.peak : 16u;
    return cur + need_r <= rlim && sm121_cta_occ(kc->kdef->block, cur + need_r, kc->smem_bytes) >= sm121_cta_occ(kc->kdef->block, pk, kc->smem_bytes); }
static void join_val_prov(KernelCompiler *kc, Val *dst, const Val *a, const Val *b, int keep_wu, int c_wdiv) {
    if (a->ver == b->ver) { uint8_t ps = a->pp_src ? a->pp_src : b->pp_src, rg[SKL2_MAX_REGS_PER_VAL], ur0 = dst->urs[0], ur1 = dst->urs[1], tmp = dst->is_temp, ma = dst->is_mut_alias, iu = dst->is_ureg; memcpy(rg, dst->regs, sizeof(rg)); *dst = *a; memcpy(dst->regs, rg, sizeof(rg)); dst->urs[0] = ur0; dst->urs[1] = ur1; dst->is_ureg = iu; dst->is_temp = tmp; dst->is_mut_alias = ma; dst->pp_src = ps; return; }
    uint32_t wm = val_wuni_m(a) & val_wuni_m(b);
    dst->ver = ++kc->val_ver; dst->unset_mask = (uint8_t)(a->unset_mask | b->unset_mask); dst->inv_max = a->inv_max < b->inv_max ? a->inv_max : b->inv_max;
    dst->is_wuni = (uint8_t)((keep_wu ? (a->is_wuni & b->is_wuni) : (wm == ~0u)) ? 1u : 0u); dst->wuni_mask = dst->is_wuni ? ~0u : wm;
    dst->is_wdiv = (uint8_t)((c_wdiv || a->is_wdiv || b->is_wdiv) ? 1u : 0u);
    dst->is_lane = (uint8_t)((!dst->is_wdiv && a->is_lane && b->is_lane) ? 1u : 0u); dst->is_tidx = (uint8_t)(a->is_tidx & b->is_tidx); dst->is_wid = (uint8_t)(a->is_wid & b->is_wid);
    dst->wslice_s = (keep_wu && a->wslice_s == b->wslice_s) ? a->wslice_s : 0u; dst->tlin_s = (a->tlin_s == b->tlin_s && a->tlin_sh == b->tlin_sh) ? a->tlin_s : 0u;
    dst->tlin_sh = dst->tlin_s ? a->tlin_sh : 0u; dst->smem_sym = (a->smem_sym == b->smem_sym) ? a->smem_sym : 0u;
    dst->pp_id = (keep_wu && a->pp_id == b->pp_id) ? a->pp_id : 0u; dst->pp_src = 0u;
    dst->xtid_base = (a->xtid_base != NULL && b->xtid_base != NULL && strcmp(a->xtid_base, b->xtid_base) == 0) ? a->xtid_base : NULL;
    dst->has_cval = (uint8_t)(a->has_cval && b->has_cval && a->cval.kind == b->cval.kind && (a->cval.kind == META_FLOAT ? isa_f32_bits(a->cval.fval) == isa_f32_bits(b->cval.fval) : (a->cval.ival == b->cval.ival && a->cval.is_u64 == b->cval.is_u64 && a->cval.explicit_u == b->cval.explicit_u)));
    if (dst->has_cval) { dst->cval = a->cval; } }
static void check_break_valid(KernelCompiler *kc) {
    if (kc->loop_depth == 0u) skl2_fail(kc->err, "E_BREAK", kc->file, kc->cur_line, "break statement outside of loop");
    if (strcmp(kc->loop_end_stack[kc->loop_depth - 1u], "__PIPELINE__") == 0) skl2_fail(kc->err, "E_PIPELINE_BREAK", kc->file, kc->cur_line, "break is not allowed inside pipeline for"); }
static void fast_alu_expr_cb(const Skl2Expr *e, void *ctx) {
    HasLoadCtx *fc = (HasLoadCtx *)ctx; Skl2MetaVal umv; if (fc->f) { return; }
    if (e->kind == EXPR_STR || (e->kind == EXPR_UN && strcmp(e->op, "-") != 0 && strcmp(e->op, "~") != 0 && !(strcmp(e->op, "!") == 0 && try_val_num(fc->kc, e, &umv))) ||
        (e->kind == EXPR_BIN && (strcmp(e->op, "/") == 0 || strcmp(e->op, "%") == 0)) ||
        (e->kind == EXPR_CALL && strcmp(e->sval, "ptr_add") != 0 && !is_const_param_call(fc->kc, e) && !str_in(e->sval, kFastAluCalls, sizeof(kFastAluCalls) / sizeof(kFastAluCalls[0])))) { fc->f = 1; } }
static int expr_is_fast_alu(KernelCompiler *kc, const Skl2Expr *e) { HasLoadCtx fc = { kc, 0 }; skl2_walk_expr(e, fast_alu_expr_cb, &fc); return !fc.f; }
static int find_outer_var(KernelCompiler *kc, const char *nm, size_t *out_s, Val **out_v) { for (size_t s = kc->scope_depth; s > 0u; --s) { Val *v = (Val *)skl2_map_get(&kc->scopes[s - 1u], nm); if (v != NULL) { *out_s = s - 1u; *out_v = v; return 1; } } return 0; }
static int check_ifconv_stmts(KernelCompiler *kc, const Skl2StmtList *stmts, Skl2Map *locals, Skl2Map *mut_out, int *cost) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_DECL) { if (st->e1 == NULL || !expr_is_fast_alu(kc, st->e1) || ++(*cost) > 14) return 0; skl2_map_set(locals, st->name, (void *)1); }
        else if (st->kind == STMT_ASSIGN) {
            if (!expr_is_fast_alu(kc, st->e1) || !expr_is_fast_alu(kc, st->e2) || ++(*cost) > 14) return 0;
            const Skl2Expr *lhs = st->e1; while (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD) lhs = lhs->a;
            if (lhs->kind != EXPR_IDENT) return 0;
            if (!skl2_map_has(locals, lhs->sval)) { size_t si = 0u; Val *ov = NULL; if (!find_outer_var(kc, lhs->sval, &si, &ov) || ov->unset_mask != 0u || ov->is_ureg) return 0; skl2_map_set(mut_out, lhs->sval, (void *)(uintptr_t)(si + 1u)); }
        } else if (st->kind == STMT_IF) {
            Skl2MetaVal cv; int hc = try_val_num(kc, st->e1, &cv); if (!hc && (!expr_is_fast_alu(kc, st->e1) || ++(*cost) > 14)) return 0;
            for (int b = 0; b < 2; ++b) {
                const Skl2StmtList *bl = b == 0 ? &st->body : &st->else_body; if ((hc && (b == 0) != (meta_truthy(&cv) != 0)) || bl->len == 0u) continue;
                Skl2Map sub_l; skl2_map_init(&sub_l); for (size_t k = 0u; k < locals->len; ++k) skl2_map_set(&sub_l, locals->order[k], (void *)1);
                int ok = check_ifconv_stmts(kc, bl, &sub_l, mut_out, cost); skl2_map_free(&sub_l); if (!ok) return 0; }
        } else return 0; }
    return 1; }
static int expr_is_warp_uniform(KernelCompiler *kc, const Skl2Expr *e); static int expr_is_warp_divergent_id(KernelCompiler *kc, const Skl2Expr *e);
typedef struct IdFind { const char *nm; int f; } IdFind;
static void id_find_cb(const Skl2Expr *e, void *ctx) { IdFind *c = (IdFind *)ctx; if (e->kind == EXPR_IDENT && strcmp(e->sval, c->nm) == 0) c->f = 1; }
static int try_pred_load_if(KernelCompiler *kc, const Skl2Expr *cond, const Skl2StmtList *then_b, const Skl2StmtList *else_b) {
    size_t nd = 0u, si = 0u;
    if (else_b->len != 0u || then_b->len == 0u || then_b->len > 6u || !expr_is_fast_alu(kc, cond)) return 0;
    for (; nd < then_b->len && nd < 2u && then_b->items[nd]->kind == STMT_DECL; ++nd) {
        const Skl2Stmt *ds = then_b->items[nd]; if (ds->e1 == NULL || (ds->storage != NULL && strcmp(ds->storage, "ureg") == 0) || !expr_is_fast_alu(kc, ds->e1)) return 0; }
    int raw_wu = expr_is_warp_uniform(kc, cond); size_t nl = then_b->len - nd;
    if (nl == 0u || nl > 4u || !kc_can_if_regs(kc, (uint32_t)(nl * 2u + nd * 2u + 4u))) return 0;
    Val *ovs[4] = {0}, *ptrs[4] = {0}; const Skl2Expr *lds[4] = {0}; const LoadSpec *lss[4] = {0}; int32_t offs[4] = {0}; uint8_t lidx[4] = {0}, lvec[4] = {0};
    for (size_t k = 0u; k < nl; ++k) {
        const Skl2Stmt *st = then_b->items[nd + k]; int cast_f = 0; const char *vnm = NULL; Skl2MetaVal imv;
        if (st->kind != STMT_ASSIGN || strcmp(st->op, "=") != 0) return 0;
        if (st->e1->kind == EXPR_IDENT) vnm = st->e1->sval;
        else if (st->e1->kind == EXPR_INDEX && st->e1->a->kind == EXPR_IDENT && try_val_int(kc, st->e1->b, &imv) && imv.ival >= 0 && imv.ival < 8) { vnm = st->e1->a->sval; lidx[k] = (uint8_t)imv.ival; lvec[k] = 1u; }
        else return 0;
        for (size_t d = 0u; d < nd; ++d) if (strcmp(vnm, then_b->items[d]->name) == 0) return 0;
        if (!find_outer_var(kc, vnm, &si, &ovs[k]) || ovs[k]->unset_mask != 0u || ovs[k]->is_mut_alias || ovs[k]->is_ureg) return 0;
        const Skl2Expr *ce = st->e2; if (ce->kind == EXPR_CALL && strcmp(ce->sval, "u32_as_f32") == 0 && ce->arg_count == 1u) { ce = ce->args[0]; cast_f = 1; }
        const LoadSpec *ls = ce->kind == EXPR_CALL ? find_load_spec(ce->sval) : NULL; if (ls == NULL || ls->is_256 || ls->is_acq || ce->arg_count != 1u || !expr_is_fast_alu(kc, ce->args[0])) return 0;
        if (lvec[k] ? (lidx[k] >= ovs[k]->nregs || type_regs(ls->vtype) != 1u || (cast_f ? strncmp(ovs[k]->vtype, "f32", sizeof("f32") - 1u) != 0 : ((strncmp(ovs[k]->vtype, "f32", sizeof("f32") - 1u) == 0) != (strcmp(ls->vtype, "f32") == 0)))) : (ovs[k]->nregs != type_regs(ls->vtype) || (cast_f ? (strcmp(ovs[k]->vtype, "f32") != 0 || ovs[k]->nregs != 1u) : ((strcmp(ovs[k]->vtype, "f32") == 0) != (strcmp(ls->vtype, "f32") == 0))))) return 0;
        for (size_t m = 0u; m < k; ++m) { const Skl2Expr *me = then_b->items[nd + m]->e1; IdFind idf = { me->kind == EXPR_IDENT ? me->sval : me->a->sval, 0 }; skl2_walk_expr(ce->args[0], id_find_cb, &idf); if ((ovs[k] == ovs[m] && (!lvec[k] || !lvec[m] || lidx[k] == lidx[m])) || idf.f) return 0; }
        lds[k] = ce; lss[k] = ls; }
    int keep_wu = kc->div_depth == 0u && raw_wu, c_wd = kc->wdiv_depth > 0u || expr_is_warp_divergent_id(kc, cond);
    push_temps(kc); uint32_t pred = eval_cond(kc, cond, 0u), stlt = kc->tid_lt, sltd = kc->lt_depth; pop_temps(kc, NULL);
    kc->div_depth += !raw_wu; kc->wdiv_depth += c_wd; push_scope(kc); push_cond_bounds(kc, cond);
    for (size_t d = 0u; d < nd; ++d) compile_stmt(kc, then_b->items[d]);
    push_temps(kc); for (size_t k = 0u; k < nl; ++k) { ptrs[k] = eval_addr_offset(kc, lds[k]->args[0], 0, &offs[k]); require_nregs(kc, ptrs[k], 2u, lds[k]->sval); }
    kc->tid_lt = stlt; kc->lt_depth = sltd;
    for (size_t k = 0u; k < nl; ++k) {
        set_recent_ptr(kc, ptrs[k]); CodeOp *op = emit_op(kc, OP_LDG); op->a = ovs[k]->regs[lidx[k]]; op->b = ptrs[k]->regs[0]; op->c = kc->ur_desc; op->d = lss[k]->wbits; op->e = lss[k]->cbits; op->offset = offs[k];
        op->pred = pred; op->var_lat = 1u; op->forced_wr = -1; op_add_gptr(op, ptrs[k], kc->ur_desc); op_add_pr(&op->preads, pred); if (lvec[k]) { op_add_r(&op->reads, op->a); op_add_r(&op->writes, op->a); } else op_add_val(&op->writes, ovs[k]);
        if (!(keep_wu && expr_is_warp_uniform(kc, lds[k]->args[0]))) { ovs[k]->is_wuni = 0u; ovs[k]->wuni_mask = 0u; ovs[k]->is_wdiv = 1u; }
        if (c_wd || expr_is_warp_divergent_id(kc, lds[k]->args[0])) ovs[k]->is_wdiv = 1u;
        ovs[k]->ver = ++kc->val_ver; ovs[k]->xtid_base = NULL; ovs[k]->pp_id = ovs[k]->pp_src = 0u;
        ovs[k]->has_cval = ovs[k]->is_tidx = ovs[k]->is_lane = ovs[k]->is_wid = 0u; ovs[k]->wslice_s = ovs[k]->tlin_s = ovs[k]->inv_max = 0u; ovs[k]->tlin_sh = ovs[k]->smem_sym = 0u; }
    pop_temps(kc, NULL); pop_scope(kc); kc->wdiv_depth -= c_wd; kc->div_depth -= !raw_wu; return 1; }
static int try_if_convert(KernelCompiler *kc, const Skl2Expr *cond, const Skl2StmtList *then_b, const Skl2StmtList *else_b) {
    uint32_t rlim = (kc->kdef->regs >= 4u && kc->kdef->regs - 2u < SKL2_REG_LIMIT) ? kc->kdef->regs - 2u : SKL2_REG_LIMIT;
    if (!kc_can_if_regs(kc, 4u) || !expr_is_fast_alu(kc, cond)) return 0;
    Skl2Map loc_t, loc_e, mut_t, mut_e, mut_all; skl2_map_init(&loc_t); skl2_map_init(&loc_e); skl2_map_init(&mut_t); skl2_map_init(&mut_e); skl2_map_init(&mut_all);
    int cost = 0, ok = check_ifconv_stmts(kc, then_b, &loc_t, &mut_t, &cost) && check_ifconv_stmts(kc, else_b, &loc_e, &mut_e, &cost);
    skl2_map_free(&loc_t); skl2_map_free(&loc_e);
    for (size_t i = 0u; i < mut_t.len; ++i) skl2_map_set(&mut_all, mut_t.order[i], skl2_map_get(&mut_t, mut_t.order[i]));
    for (size_t i = 0u; i < mut_e.len; ++i) skl2_map_set(&mut_all, mut_e.order[i], skl2_map_get(&mut_e, mut_e.order[i]));
    int c_wu = kc->div_depth == 0u && expr_is_warp_uniform(kc, cond), c_wd = !c_wu || kc->wdiv_depth > 0u || expr_is_warp_divergent_id(kc, cond);
    uint32_t mut_r = 0u, need_r; int tight = kc->alloc.peak + 16u > rlim;
    for (size_t i = 0u; ok && i < mut_all.len; ++i) { size_t si = (size_t)(uintptr_t)skl2_map_get(&mut_all, mut_all.order[i]) - 1u; Val *ov = (Val *)skl2_map_get(&kc->scopes[si], mut_all.order[i]); mut_r += ov->nregs * ((uint32_t)skl2_map_has(&mut_t, mut_all.order[i]) + (uint32_t)skl2_map_has(&mut_e, mut_all.order[i])); }
    need_r = mut_r + (uint32_t)(cost > 8 ? 12 : (cost > 4 ? 8 : 4));
    if (!ok || cost == 0 || mut_all.len == 0u || mut_all.len > 8u || (tight && c_wu && cost > 6) || !kc_can_if_regs(kc, need_r + (cost > 8 && rlim < 80u ? 8u : 0u))) { skl2_map_free(&mut_t); skl2_map_free(&mut_e); skl2_map_free(&mut_all); return 0; }
    typedef struct IfMut { const char *nm; size_t si; Val *orig, *tv, *fv; } IfMut;
    IfMut ms[8]; size_t mn = mut_all.len;
    for (size_t i = 0u; i < mn; ++i) { ms[i].nm = mut_all.order[i]; ms[i].si = (size_t)(uintptr_t)skl2_map_get(&mut_all, ms[i].nm) - 1u; ms[i].orig = (Val *)skl2_map_get(&kc->scopes[ms[i].si], ms[i].nm); ms[i].tv = ms[i].fv = ms[i].orig; }
    for (size_t i = 0u; i < mn; ++i) if (skl2_map_has(&mut_t, ms[i].nm)) {
        Val *nv = alloc_val(kc, ms[i].orig->vtype, 0, NULL); uint8_t rg[SKL2_MAX_REGS_PER_VAL]; memcpy(rg, nv->regs, sizeof(rg)); *nv = *ms[i].orig; memcpy(nv->regs, rg, sizeof(rg)); nv->is_temp = 0u; ms[i].tv = nv;
        for (uint8_t k = 0u; k < ms[i].orig->nregs; ++k) emit_mov_r(kc, ms[i].tv->regs[k], ms[i].orig->regs[k]);
        skl2_map_set(&kc->scopes[ms[i].si], ms[i].nm, ms[i].tv); }
    if (!c_wu) kc->div_depth++;
    if (c_wd) kc->wdiv_depth++;
    push_scope(kc); compile_scoped_stmts(kc, then_b); pop_scope(kc);
    for (size_t i = 0u; i < mn; ++i) skl2_map_set(&kc->scopes[ms[i].si], ms[i].nm, ms[i].orig);
    if (else_b->len > 0u) {
        for (size_t i = 0u; i < mn; ++i) if (skl2_map_has(&mut_e, ms[i].nm)) {
            Val *nv = alloc_val(kc, ms[i].orig->vtype, 0, NULL); uint8_t rg[SKL2_MAX_REGS_PER_VAL]; memcpy(rg, nv->regs, sizeof(rg)); *nv = *ms[i].orig; memcpy(nv->regs, rg, sizeof(rg)); nv->is_temp = 0u; ms[i].fv = nv;
            for (uint8_t k = 0u; k < ms[i].orig->nregs; ++k) emit_mov_r(kc, ms[i].fv->regs[k], ms[i].orig->regs[k]);
            skl2_map_set(&kc->scopes[ms[i].si], ms[i].nm, ms[i].fv); }
        push_scope(kc); compile_scoped_stmts(kc, else_b); pop_scope(kc);
        for (size_t i = 0u; i < mn; ++i) skl2_map_set(&kc->scopes[ms[i].si], ms[i].nm, ms[i].orig); }
    if (c_wd) kc->wdiv_depth--;
    if (!c_wu) kc->div_depth--;
    if (mn == 1u) { push_temps(kc); emit_cond_sel(kc, cond, ms[0].orig->regs, ms[0].orig->nregs, 0, ms[0].tv->regs, 0u, 0, ms[0].fv->regs, 0u); pop_temps(kc, NULL); }
    else {
        uint32_t pred = 3u + (kc->ifconv_pred++ & 3u); push_temps(kc); pred = eval_cond(kc, cond, pred); pop_temps(kc, NULL);
        for (size_t i = 0u; i < mn; ++i) for (uint8_t k = 0u; k < ms[i].orig->nregs; ++k) if (ms[i].tv->regs[k] != ms[i].fv->regs[k]) emit_sel_r(kc, ms[i].orig->regs[k], ms[i].tv->regs[k], ms[i].fv->regs[k], pred); }
    for (size_t i = 0u; i < mn; ++i) { Val tv = *ms[i].tv, fv = *ms[i].fv; join_val_prov(kc, ms[i].orig, &tv, &fv, c_wu, c_wd); if (ms[i].tv != ms[i].orig) free_if_unreferenced(kc, ms[i].tv); if (ms[i].fv != ms[i].orig) free_if_unreferenced(kc, ms[i].fv); }
    skl2_map_free(&mut_t); skl2_map_free(&mut_e); skl2_map_free(&mut_all); return 1; }
static int is_early_return_body(const Skl2StmtList *b, int *sets_preexit) {
    *sets_preexit = 0; if (b->len == 1u && b->items[0]->kind == STMT_RETURN) return 1;
    if (b->len == 2u && b->items[1]->kind == STMT_RETURN && b->items[0]->kind == STMT_EXPR && b->items[0]->e1->kind == EXPR_CALL && b->items[0]->e1->arg_count == 0u && (strcmp(b->items[0]->e1->sval, "preexit") == 0 || strcmp(b->items[0]->e1->sval, "pdl_release") == 0)) { *sets_preexit = 1; return 1; }
    return 0; }
static int has_lt_pair(const KernelCompiler *kc, const char *lhs, const char *rhs) { for (uint32_t i = 0u; i < kc->lt_depth; ++i) if (strcmp(kc->lt_lhs[i], lhs) == 0 && strcmp(kc->lt_rhs[i], rhs) == 0) return 1; return 0; }
static int expr_is_tidx(KernelCompiler *kc, const Skl2Expr *e) {
    if (e == NULL) return 0;
    if (e->kind == EXPR_CALL && strcmp(e->sval, "tid_x") == 0 && e->arg_count == 0u) return 1;
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); return v != NULL && (v->is_tidx != 0u || (v->xtid_base != NULL && has_lt_pair(kc, v->xtid_base, e->sval))); }
    return 0; }
static int expr_is_warp_divergent_id(KernelCompiler *kc, const Skl2Expr *e); static void collect_assigned_stmts(const Skl2StmtList *stmts, Skl2Map *assigned);
static int expr_is_cta_uni(KernelCompiler *kc, const Skl2Expr *e) { return expr_is_warp_uniform(kc, e) && !expr_is_warp_divergent_id(kc, e); }
static uint32_t expr_max_u32(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c; if (e == NULL) return ~0u;
    if (try_val_int(kc, e, &c) && !c.is_u64 && c.ival >= 0 && c.ival <= 0xFFFFFFFFll) return (uint32_t)c.ival;
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); if (v == NULL || strcmp(v->vtype, "u32") != 0) return ~0u; uint32_t m = ~v->inv_max; if (v->is_tidx && kc->tid_lt > 0u && kc->tid_lt - 1u < m) m = kc->tid_lt - 1u; return m; }
    if (e->kind == EXPR_CALL) {
        if (strcmp(e->sval, "lane_id") == 0) return 31u;
        if (strcmp(e->sval, "tid_x") == 0) return kc->tid_lt > 0u ? kc->tid_lt - 1u : ~0u;
        if (strcmp(e->sval, "warp_id") == 0) return kc->kdef->block > 0u ? ((kc->kdef->block - 1u) >> 5u) : ~0u;
        if (strcmp(e->sval, "ctz") == 0 || strcmp(e->sval, "popc") == 0) return 32u;
        if (strncmp(e->sval, "shfl_", sizeof("shfl_") - 1u) == 0 && e->arg_count >= 1u) return expr_max_u32(kc, e->args[0]);
        return ~0u; }
    if (e->kind == EXPR_TERNARY) {
        uint32_t a = expr_max_u32(kc, e->b), b = expr_max_u32(kc, e->c);
        if (e->a != NULL && e->a->kind == EXPR_BIN) {
            const Skl2Expr *cl = e->a->a, *cr = e->a->b; const char *cop = e->a->op;
            if (strcmp(cop, ">") == 0 || strcmp(cop, ">=") == 0) { cl = e->a->b; cr = e->a->a; cop = flip_cmp_op(cop); }
            if ((strcmp(cop, "<") == 0 || strcmp(cop, "<=") == 0) && !is_i32_expr(kc, cl) && !is_i32_expr(kc, cr) && cl->kind == EXPR_IDENT && e->b->kind == EXPR_IDENT && strcmp(cl->sval, e->b->sval) == 0) {
                uint32_t cm = expr_max_u32(kc, cr), cb = cop[1] == '=' ? cm : (cm > 0u ? cm - 1u : 0u); if (cm < ~0u && cb < a) a = cb; } }
        return a > b ? a : b; }
    if (e->kind != EXPR_BIN) return ~0u;
    uint32_t ma = expr_max_u32(kc, e->a), mb = expr_max_u32(kc, e->b);
    if (strcmp(e->op, "&") == 0) return ma < mb ? ma : mb;
    if (strcmp(e->op, ">>") == 0 && !is_i32_expr(kc, e->a) && try_val_int(kc, e->b, &c) && c.ival >= 0 && c.ival < 32) return ma >> (uint32_t)c.ival;
    if (strcmp(e->op, "<<") == 0 && try_val_int(kc, e->b, &c) && c.ival >= 0 && c.ival < 32 && ((uint64_t)ma << (uint32_t)c.ival) <= 0xFFFFFFFFull) return ma << (uint32_t)c.ival;
    if (strcmp(e->op, "+") == 0 && (uint64_t)ma + (uint64_t)mb <= 0xFFFFFFFFull) return ma + mb;
    if ((strcmp(e->op, "|") == 0 || strcmp(e->op, "^") == 0) && ma < ~0u && mb < ~0u) { uint32_t u = ma | mb, k = 0u; while (k < 32u && (u >> k) != 0u) k++; return k == 32u ? ~0u : ((1u << k) - 1u); }
    return ~0u; }
static int expr_lt_ident(KernelCompiler *kc, const Skl2Expr *e, const char *sym) {
    for (uint32_t i = 0u; i < kc->lt_depth; ++i) if (strcmp(kc->lt_rhs[i], sym) == 0) {
        if (e->kind == EXPR_IDENT && strcmp(e->sval, kc->lt_lhs[i]) == 0) return 1;
        if (expr_is_tidx(kc, e)) { Val *lv = lookup_var(kc, kc->lt_lhs[i]); if ((lv != NULL && lv->is_tidx) || strcmp(kc->lt_lhs[i], "$tid") == 0) return 1; } }
    return 0; }
static int expr_is_wid(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c; if (e == NULL) return 0;
    if ((e->kind == EXPR_CALL && strcmp(e->sval, "warp_id") == 0 && e->arg_count == 0u) || (e->kind == EXPR_IDENT && lookup_var(kc, e->sval) != NULL && lookup_var(kc, e->sval)->is_wid != 0u)) return 1;
    return e->kind == EXPR_BIN && strcmp(e->op, ">>") == 0 && expr_is_tidx(kc, e->a) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival == 5; }
static int is_wid_mul_ident(KernelCompiler *kc, const Skl2Expr *m, const Skl2Expr *r) {
    if (m == NULL || m->kind != EXPR_BIN || strcmp(m->op, "*") != 0) return 0;
    const Skl2Expr *id = expr_is_wid(kc, m->a) ? m->b : (expr_is_wid(kc, m->b) ? m->a : NULL);
    return id != NULL && id->kind == EXPR_IDENT && expr_is_cta_uni(kc, id) && expr_lt_ident(kc, r, id->sval); }
static uint32_t expr_wslice_stride(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c; uint32_t s; if (expr_is_wid(kc, e)) return 1u;
    if (e != NULL && e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); return v != NULL ? v->wslice_s : 0u; }
    if (e == NULL || e->kind != EXPR_BIN) return 0u;
    if (strcmp(e->op, ">>") == 0 && expr_is_tidx(kc, e->a) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 1 && c.ival <= 5) return 1u;
    if ((strcmp(e->op, "<<") == 0 || strcmp(e->op, "*") == 0) && (((s = expr_wslice_stride(kc, e->a)) > 0u && try_val_int(kc, e->b, &c) && c.ival > 0) || (e->op[0] == '*' && (s = expr_wslice_stride(kc, e->b)) > 0u && try_val_int(kc, e->a, &c) && c.ival > 0))) {
        uint64_t ns = e->op[0] == '<' ? (c.ival < 30 ? ((uint64_t)s << (uint32_t)c.ival) : (uint64_t)s) : ((uint64_t)c.ival <= 0x100000ull ? (uint64_t)s * (uint64_t)c.ival : (uint64_t)s);
        return ns > 0x7FFFFFFFull ? 0x7FFFFFFFu : (uint32_t)ns; }
    if (strcmp(e->op, "+") == 0 || strcmp(e->op, "|") == 0) {
        if (e->op[0] == '+' && (is_wid_mul_ident(kc, e->a, e->b) || is_wid_mul_ident(kc, e->b, e->a))) return 1u;
        const Skl2Expr *r = (s = expr_wslice_stride(kc, e->a)) > 0u ? e->b : ((s = expr_wslice_stride(kc, e->b)) > 0u ? e->a : NULL);
        if (r != NULL) { uint32_t rm = expr_max_u32(kc, r); if (rm < s && (e->op[0] == '+' || (s & (s - 1u)) == 0u)) return s - rm; if (e->op[0] == '+' && expr_is_cta_uni(kc, r)) return s; } }
    return 0u; }
static const char *expr_xtid_base(KernelCompiler *kc, const Skl2Expr *e) {
    if (e == NULL || e->kind != EXPR_BIN || strcmp(e->op, "^") != 0) return NULL;
    if (e->a->kind == EXPR_IDENT && expr_is_tidx(kc, e->a) && expr_is_cta_uni(kc, e->b)) return e->a->sval;
    return (e->b->kind == EXPR_IDENT && expr_is_tidx(kc, e->b) && expr_is_cta_uni(kc, e->a)) ? e->b->sval : NULL; }
static uint32_t expr_smem_sym(KernelCompiler *kc, const Skl2Expr *e) {
    if (e == NULL) return 0u;
    if (e->kind == EXPR_CALL && strcmp(e->sval, "smem_base") == 0 && e->arg_count == 1u && e->args[0]->kind == EXPR_IDENT && skl2_map_has(&kc->smem, e->args[0]->sval)) return smem_lookup(kc, e->args[0])->sym_id;
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); return v != NULL ? v->smem_sym : 0u; }
    uint32_t s = expr_smem_sym(kc, e->a); if (!s) s = expr_smem_sym(kc, e->b); if (!s) s = expr_smem_sym(kc, e->c);
    for (size_t i = 0u; !s && i < e->arg_count; ++i) s = expr_smem_sym(kc, e->args[i]);
    return s; }
static int expr_is_blk_mult(KernelCompiler *kc, const Skl2Expr *e, const Skl2Expr *te) {
    Skl2MetaVal c; uint32_t blk = kc->tid_lt > 0u ? kc->tid_lt : kc->kdef->block; if (e == NULL || blk == 0u) return 0;
    if (te != NULL && e->kind == EXPR_IDENT && expr_is_cta_uni(kc, e) && expr_lt_ident(kc, te, e->sval)) return 1;
    if (try_val_int(kc, e, &c) && !c.is_u64 && c.ival >= 0 && (uint64_t)c.ival % blk == 0u) return 1;
    if (e->kind != EXPR_BIN) return 0;
    if (strcmp(e->op, "*") == 0 && ((try_val_int(kc, e->b, &c) && c.ival > 0 && (uint64_t)c.ival % blk == 0u) || (try_val_int(kc, e->a, &c) && c.ival > 0 && (uint64_t)c.ival % blk == 0u) || expr_is_blk_mult(kc, e->a, te) || expr_is_blk_mult(kc, e->b, te))) return 1;
    if (strcmp(e->op, "<<") == 0 && try_val_int(kc, e->b, &c) && c.ival >= 0 && c.ival < 32 && (1ull << c.ival) % blk == 0u) return 1;
    return strcmp(e->op, "+") == 0 && expr_is_blk_mult(kc, e->a, te) && expr_is_blk_mult(kc, e->b, te); }
static int64_t expr_tlin_stride(KernelCompiler *kc, const Skl2Expr *e, int *sh) {
    Skl2MetaVal c; int64_t s; if (expr_is_tidx(kc, e)) return 1;
    if (e != NULL && e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); if (v != NULL && v->tlin_s > 0u) { if ((int)v->tlin_sh > *sh) *sh = (int)v->tlin_sh; return (int64_t)v->tlin_s; } return 0; }
    if (e == NULL || e->kind != EXPR_BIN) return 0;
    if ((strcmp(e->op, "<<") == 0 || strcmp(e->op, "*") == 0) && (((s = expr_tlin_stride(kc, e->a, sh)) > 0 && try_val_int(kc, e->b, &c) && c.ival > 0) || (e->op[0] == '*' && (s = expr_tlin_stride(kc, e->b, sh)) > 0 && try_val_int(kc, e->a, &c) && c.ival > 0))) return e->op[0] == '<' ? (c.ival < 30 ? (s << c.ival) : s) : (c.ival < 1024 ? s * c.ival : s);
    if (strcmp(e->op, "+") == 0 || strcmp(e->op, "|") == 0) {
        if (e->op[0] == '+' && ((s = expr_tlin_stride(kc, e->a, sh)) > 0 && expr_is_blk_mult(kc, e->b, e->a))) return s;
        if (e->op[0] == '+' && ((s = expr_tlin_stride(kc, e->b, sh)) > 0 && expr_is_blk_mult(kc, e->a, e->b))) return s;
        if (((s = expr_tlin_stride(kc, e->a, sh)) > 0 && try_val_int(kc, e->b, &c)) || ((s = expr_tlin_stride(kc, e->b, sh)) > 0 && try_val_int(kc, e->a, &c))) {
            if (!(c.ival >= 0 && c.ival < s && (e->op[0] == '+' || (s & (s - 1)) == 0))) *sh = 1;
            return s; }
        if (e->op[0] == '+' && (((s = expr_tlin_stride(kc, e->a, sh)) > 0 && expr_is_cta_uni(kc, e->b)) || ((s = expr_tlin_stride(kc, e->b, sh)) > 0 && expr_is_cta_uni(kc, e->a)))) {
            if (*sh < 2) { *sh = 2; }
            return s; } }
    return 0; }
static uint32_t expr_smem_priv_n(KernelCompiler *kc, const Skl2Expr *e, uint32_t min_s) {
    int sh = 0; int64_t ts = expr_tlin_stride(kc, e, &sh);
    if (ts >= (int64_t)min_s) return sh ? 3u : 1u;
    return expr_wslice_stride(kc, e) >= min_s ? 2u : 0u; }
static uint32_t expr_smem_priv(KernelCompiler *kc, const Skl2Expr *e) { return expr_smem_priv_n(kc, e, 1u); }
static int is_exact_lane(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c; Val *lv = (Val *)skl2_map_get(&kc->cached_sr, "lane_id");
    if (e == NULL) return 0;
    if (e->kind == EXPR_CALL && strcmp(e->sval, "lane_id") == 0 && e->arg_count == 0u) return 1;
    if (e->kind == EXPR_IDENT && lv != NULL && lookup_var(kc, e->sval) == lv) return 1;
    return e->kind == EXPR_BIN && strcmp(e->op, "&") == 0 && ((expr_is_tidx(kc, e->a) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival == 31) ||
        (expr_is_tidx(kc, e->b) && try_val_int(kc, e->a, &c) && !c.is_u64 && c.ival == 31)); }
static int expr_is_single_lane(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c;
    if (e == NULL || e->kind != EXPR_BIN) return 0;
    if (strcmp(e->op, "&&") == 0) return expr_is_single_lane(kc, e->a) || expr_is_single_lane(kc, e->b);
    int la = expr_is_tidx(kc, e->a) || is_exact_lane(kc, e->a), lb = expr_is_tidx(kc, e->b) || is_exact_lane(kc, e->b);
    if (strcmp(e->op, "==") == 0) return (la && expr_is_warp_uniform(kc, e->b)) || (lb && expr_is_warp_uniform(kc, e->a));
    if (la && try_val_int(kc, e->b, &c) && !c.is_u64) return (strcmp(e->op, "<") == 0 && c.ival <= 1) || (strcmp(e->op, "<=") == 0 && c.ival <= 0);
    if (lb && try_val_int(kc, e->a, &c) && !c.is_u64) return (strcmp(e->op, ">") == 0 && c.ival <= 1) || (strcmp(e->op, ">=") == 0 && c.ival <= 0);
    return 0; }
static void push_cond_bounds(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c;
    if (e == NULL || e->kind != EXPR_BIN) return;
    if (strcmp(e->op, "&&") == 0) { push_cond_bounds(kc, e->a); push_cond_bounds(kc, e->b); return; }
    const Skl2Expr *l = e->a, *r = e->b; const char *op = e->op;
    if (strcmp(op, ">") == 0 || strcmp(op, ">=") == 0) { l = e->b; r = e->a; op = flip_cmp_op(op); }
    if (strcmp(op, "<") != 0 && strcmp(op, "<=") != 0) { return; }
    if (is_i32_expr(kc, l) || is_i32_expr(kc, r)) { return; }
    if (expr_is_tidx(kc, l)) {
        uint32_t rmax = expr_max_u32(kc, r), lim = 0u;
        if (try_val_int(kc, r, &c) && !c.is_u64 && c.ival >= 0 && c.ival < 1024) { lim = (uint32_t)c.ival + (op[1] == '=' ? 1u : 0u); }
        else if (rmax < 1024u) { lim = rmax + (op[1] == '=' ? 1u : 0u); }
        if (lim > 0u && (kc->tid_lt == 0u || lim < kc->tid_lt)) { kc->tid_lt = lim; } }
    if (op[1] == '\0' && r->kind == EXPR_IDENT && kc->lt_depth < 8u && (l->kind == EXPR_IDENT || expr_is_tidx(kc, l))) {
        kc->lt_lhs[kc->lt_depth] = l->kind == EXPR_IDENT ? l->sval : "$tid"; kc->lt_rhs[kc->lt_depth++] = r->sval; }
}
static uint32_t expr_single_warp_id(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c; uint32_t s;
    if (e == NULL || e->kind != EXPR_BIN) return 0u;
    if (strcmp(e->op, "&&") == 0) { s = expr_single_warp_id(kc, e->a); return s ? s : expr_single_warp_id(kc, e->b); }
    if (expr_is_wid(kc, e->a) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 0 && c.ival < 32)
        return strcmp(e->op, "==") == 0 ? ((uint32_t)c.ival + 1u) : (((strcmp(e->op, "<") == 0 && c.ival <= 1) || (strcmp(e->op, "<=") == 0 && c.ival <= 0)) ? 1u : 0u);
    if (expr_is_tidx(kc, e->a) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 0 && c.ival < 1024)
        return strcmp(e->op, "==") == 0 ? (((uint32_t)c.ival >> 5u) + 1u) : (((strcmp(e->op, "<") == 0 && c.ival <= 32) || (strcmp(e->op, "<=") == 0 && c.ival <= 31)) ? 1u : 0u);
    if (strcmp(e->op, "==") == 0 && try_val_int(kc, e->a, &c) && !c.is_u64 && c.ival >= 0 && c.ival < 1024)
        return expr_is_wid(kc, e->b) && c.ival < 32 ? ((uint32_t)c.ival + 1u) : (expr_is_tidx(kc, e->b) ? (((uint32_t)c.ival >> 5u) + 1u) : 0u);
    if (strcmp(e->op, "==") == 0) {
        const Skl2Expr *u = expr_is_wid(kc, e->a) ? e->b : (expr_is_wid(kc, e->b) ? e->a : NULL);
        if (u != NULL && u->kind == EXPR_IDENT && !skl2_map_has(&kc->assigned_vars, u->sval) && expr_is_cta_uni(kc, u)) {
            uint32_t h = 2166136261u; for (const char *p = u->sval; *p; ++p) h = (h ^ (uint8_t)*p) * 16777619u;
            return 33u + (h % 223u); } }
    return 0u; }
static uint8_t expr_pp_id(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c;
    if (e == NULL) return 0u;
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); return v != NULL ? v->pp_id : 0u; }
    if (e->kind != EXPR_BIN) return 0u;
    if (strcmp(e->op, "&") == 0 && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival == 1 && e->a->kind == EXPR_IDENT && !expr_is_tidx(kc, e->a) && !is_exact_lane(kc, e->a) && !expr_is_wid(kc, e->a)) {
        Val *iv = lookup_var(kc, e->a->sval);
        if (iv != NULL && iv->is_wuni && !iv->is_wdiv) { if (!iv->pp_src) { iv->pp_src = (uint8_t)((((++kc->pp_seq) & 63u) << 1u) | 2u); } return iv->pp_src; } }
    if (strcmp(e->op, "^") == 0 && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival == 1) { uint8_t p = expr_pp_id(kc, e->a); return p ? (uint8_t)(p ^ 1u) : 0u; }
    if ((strcmp(e->op, "<<") == 0 || strcmp(e->op, "*") == 0) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival > 0) return expr_pp_id(kc, e->a);
    if (strcmp(e->op, "*") == 0 && try_val_int(kc, e->a, &c) && !c.is_u64 && c.ival > 0) return expr_pp_id(kc, e->b);
    if (strcmp(e->op, "+") == 0 || strcmp(e->op, "|") == 0) { uint8_t pa = expr_pp_id(kc, e->a), pb = expr_pp_id(kc, e->b); return (pa && !pb) ? pa : ((!pa && pb) ? pb : 0u); }
    return 0u; }
static uint32_t pack_smem_f_n(KernelCompiler *kc, uint32_t sym, uint32_t priv, const Skl2Expr *idx_e, int is_raw, uint32_t nb, int64_t co) {
    if (!sym) { return 0u; }
    uint32_t sw = kc->swarp_id ? kc->swarp_id : (kc->tid_lt > 0u && kc->tid_lt <= 32u ? 1u : 0u), pp = expr_pp_id(kc, idx_e), tsh = 0u;
    const SmemEntry *se = (const SmemEntry *)skl2_map_get(&kc->smem, kc->smem.order[sym - 1u]);
    if (!sw && idx_e != NULL && idx_e->kind == EXPR_BIN && strcmp(idx_e->op, "+") == 0) {
        int sh = 0; int64_t ts = expr_tlin_stride(kc, idx_e->a, &sh); const Skl2Expr *re = idx_e->b;
        if (ts <= 0) { sh = 0; ts = expr_tlin_stride(kc, idx_e->b, &sh); re = idx_e->a; }
        uint64_t lim = is_raw ? (uint64_t)se->count * (uint64_t)se->elem_bytes : (uint64_t)se->count;
        if (ts > 0 && !sh && !is_i32_expr(kc, re) && (uint64_t)ts * 32ull >= lim) { sw = 1u; } }
    if (priv == 3u && !is_raw && idx_e != NULL) {
        int sh = 0; int64_t ts = expr_tlin_stride(kc, idx_e, &sh);
        if (sh >= 2 && ts > 0 && co >= 0 && (uint64_t)co + (uint64_t)nb <= (uint64_t)ts * (uint64_t)se->elem_bytes) { tsh = (uint32_t)sh & 0xFFu; } }
    return (tsh << 24u) | (pp << 16u) | (sw << 8u) | (sym << 2u) | priv; }
static uint32_t pack_smem_f(KernelCompiler *kc, uint32_t sym, uint32_t priv, const Skl2Expr *idx_e, int is_raw) { return pack_smem_f_n(kc, sym, priv, idx_e, is_raw, 16u, -1); }
static uint32_t expr_wuni_mask(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal c; if (e == NULL) return 0u;
    if (try_val_int(kc, e, &c) && !c.is_u64) return ~0u;
    if (e->kind == EXPR_IDENT) {
        if (skl2_map_has(&kc->consts, e->sval) || skl2_map_has(&kc->param_offsets, e->sval) || skl2_map_has(&kc->smem, e->sval)) return ~0u;
        Val *v = lookup_var(kc, e->sval); return (v != NULL && v->nregs == 1u && strcmp(v->vtype, "f32") != 0) ? val_wuni_m(v) : 0u; }
    if (e->kind == EXPR_CALL) return (strcmp(e->sval, "tid_x") == 0 && e->arg_count == 0u) ? ~31u : (expr_is_warp_uniform(kc, e) ? ~0u : 0u);
    if (e->kind == EXPR_UN && strcmp(e->op, "~") == 0) return expr_wuni_mask(kc, e->a);
    if (e->kind == EXPR_TERNARY) return expr_is_warp_uniform(kc, e->a) ? (expr_wuni_mask(kc, e->b) & expr_wuni_mask(kc, e->c)) : 0u;
    if (e->kind != EXPR_BIN) return 0u;
    if (strcmp(e->op, "<<") == 0 && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 0 && c.ival < 32) { uint32_t sh = (uint32_t)c.ival, ma = expr_wuni_mask(kc, e->a); return sh == 0u ? ma : ((ma << sh) | ((1u << sh) - 1u)); }
    if (strcmp(e->op, ">>") == 0 && !is_i32_expr(kc, e->a) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 0 && c.ival < 32) { uint32_t sh = (uint32_t)c.ival, ma = expr_wuni_mask(kc, e->a); return sh == 0u ? ma : ((ma >> sh) | (~0u << (32u - sh))); }
    if (strcmp(e->op, "&") == 0) { uint32_t ma = expr_wuni_mask(kc, e->a), mb = expr_wuni_mask(kc, e->b), z = (try_val_int(kc, e->b, &c) && !c.is_u64 ? ~(uint32_t)c.ival : 0u) | (try_val_int(kc, e->a, &c) && !c.is_u64 ? ~(uint32_t)c.ival : 0u); return (ma & mb) | z; }
    if (strcmp(e->op, "|") == 0) { uint32_t ma = expr_wuni_mask(kc, e->a), mb = expr_wuni_mask(kc, e->b), o = (try_val_int(kc, e->b, &c) && !c.is_u64 ? (uint32_t)c.ival : 0u) | (try_val_int(kc, e->a, &c) && !c.is_u64 ? (uint32_t)c.ival : 0u); return (ma & mb) | o; }
    if (strcmp(e->op, "^") == 0) return expr_wuni_mask(kc, e->a) & expr_wuni_mask(kc, e->b);
    return (expr_is_warp_uniform(kc, e->a) && expr_is_warp_uniform(kc, e->b)) ? ~0u : 0u; }
static uint32_t expr_keep_bits(KernelCompiler *kc, const char *vnm, const Skl2Expr *rhs) {
    Skl2MetaVal c; if (rhs == NULL || rhs->kind != EXPR_BIN || vnm == NULL || vnm[0] == '\0') return 0u;
    const Skl2Expr *ot = (rhs->a->kind == EXPR_IDENT && strcmp(rhs->a->sval, vnm) == 0) ? rhs->b : ((rhs->b->kind == EXPR_IDENT && strcmp(rhs->b->sval, vnm) == 0) ? rhs->a : NULL);
    if (ot == NULL || !try_val_int(kc, ot, &c) || c.is_u64) return 0u;
    return strcmp(rhs->op, "&") == 0 ? (uint32_t)c.ival : ((strcmp(rhs->op, "|") == 0 || strcmp(rhs->op, "^") == 0) ? ~(uint32_t)c.ival : 0u); }
static int expr_is_warp_uniform(KernelCompiler *kc, const Skl2Expr *e) {
    if (e == NULL) return 0;
    if (e->kind == EXPR_INT || e->kind == EXPR_FLOAT) return 1;
    if (e->kind == EXPR_IDENT) {
        if (skl2_map_has(&kc->consts, e->sval) || skl2_map_has(&kc->param_offsets, e->sval) || skl2_map_has(&kc->smem, e->sval)) return 1;
        Val *v = lookup_var(kc, e->sval); return v != NULL && v->is_wuni != 0u; }
    if (e->kind == EXPR_UN || e->kind == EXPR_FIELD) return expr_is_warp_uniform(kc, e->a);
    if (e->kind == EXPR_INDEX) return expr_is_warp_uniform(kc, e->a) && expr_is_warp_uniform(kc, e->b);
    if (e->kind == EXPR_TERNARY) return expr_is_warp_uniform(kc, e->a) && expr_is_warp_uniform(kc, e->b) && expr_is_warp_uniform(kc, e->c);
    if (e->kind == EXPR_BIN) {
        if (expr_is_warp_uniform(kc, e->a) && expr_is_warp_uniform(kc, e->b)) return 1;
        Skl2MetaVal c;
        if (expr_is_tidx(kc, e->a) && try_val_int(kc, e->b, &c) && !c.is_u64 && c.ival >= 0) {
            if (strcmp(e->op, ">>") == 0 && c.ival >= 5 && c.ival < 32) return 1;
            if ((strcmp(e->op, "<") == 0 || strcmp(e->op, ">=") == 0) && (c.ival & 31) == 0) return 1;
            if ((strcmp(e->op, "<=") == 0 || strcmp(e->op, ">") == 0) && ((c.ival + 1) & 31) == 0) return 1; }
        if (expr_is_tidx(kc, e->b) && try_val_int(kc, e->a, &c) && !c.is_u64 && c.ival >= 0) {
            if ((strcmp(e->op, ">") == 0 || strcmp(e->op, "<=") == 0) && (c.ival & 31) == 0) return 1;
            if ((strcmp(e->op, ">=") == 0 || strcmp(e->op, "<") == 0) && ((c.ival + 1) & 31) == 0) return 1; }
        if ((strcmp(e->op, "&") == 0 || strcmp(e->op, "|") == 0 || strcmp(e->op, "^") == 0 || strcmp(e->op, "<<") == 0 || strcmp(e->op, ">>") == 0) && expr_wuni_mask(kc, e) == ~0u) return 1;
        return 0; }
    if (e->kind == EXPR_CALL) {
        static const char *const kWuni0[] = { "ctaid_x", "ctaid_y", "ctaid_z", "ntid_x", "ntid_y", "grid_x", "grid_y", "warp_id", "dyn_smem_base", "globaltimer_u64" };
        static const char *const kWuniPure[] = { "u32_to_u64", "i32_to_u64", "u64_lo", "u64_hi", "u64_pack", "f32_as_u32", "u32_as_f32", "u32_to_f32", "i32_to_f32", "ctz", "popc", "bswap32", "bswap64", "min_u32", "max_u32", "min_i32", "max_i32", "maxf", "minf", "fma", "rcp", "rsqrt", "ptr_add", "mul_wide_u32", "lds32", "lds64", "lds128", "dyn_lds32", "dyn_lds32_f32" };
        if (str_in(e->sval, kWuni0, sizeof(kWuni0) / sizeof(kWuni0[0])) || strcmp(e->sval, "smem_base") == 0 || strcmp(e->sval, "ballot") == 0) return 1;
        if (strcmp(e->sval, "param_u32") == 0 || strcmp(e->sval, "param_f32") == 0 || strcmp(e->sval, "param_u64") == 0)
            return e->arg_count == 2u && expr_is_warp_uniform(kc, e->args[1]);
        if (strcmp(e->sval, "shfl_idx") == 0 && e->arg_count == 2u) return expr_is_warp_uniform(kc, e->args[1]);
        if (!str_in(e->sval, kWuniPure, sizeof(kWuniPure) / sizeof(kWuniPure[0])) && find_load_spec(e->sval) == NULL) return 0;
        for (size_t i = 0u; i < e->arg_count; ++i) if (!expr_is_warp_uniform(kc, e->args[i])) return 0;
        return 1; }
    return 0; }
static Skl2Expr *mk_bin_e(Skl2Arena *a, const char *op, const Skl2Expr *l, const Skl2Expr *r) { Skl2Expr *e = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr)); e->kind = EXPR_BIN; e->op = op; e->a = (Skl2Expr *)l; e->b = (Skl2Expr *)r; return e; }
static int check_pred_store_stmts(KernelCompiler *kc, const Skl2StmtList *stmts, Skl2Map *locals, int *n_st, int *n_alu) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i]; Skl2MetaVal cv, sv, ev, mv;
        if (st->kind == STMT_EXPR) {
            if (st->e1->kind != EXPR_CALL || (!is_store_intrinsic(st->e1->sval) && !is_ldgsts_intrinsic(st->e1->sval)) || ++(*n_st) > 8) return 0;
            for (size_t j = 0u; j < st->e1->arg_count; ++j) if (expr_has_load(kc, st->e1->args[j])) return 0;
        } else if (st->kind == STMT_DECL) {
            if (st->e1 == NULL || (st->storage != NULL && strcmp(st->storage, "ureg") == 0) || !expr_is_fast_alu(kc, st->e1) || ++(*n_alu) > 12) return 0;
            skl2_map_set(locals, st->name, (void *)1);
        } else if (st->kind == STMT_ASSIGN) {
            const Skl2Expr *lhs = st->e1; while (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD) lhs = lhs->a;
            if (lhs->kind != EXPR_IDENT || !skl2_map_has(locals, lhs->sval) || !expr_is_fast_alu(kc, st->e1) || !expr_is_fast_alu(kc, st->e2) || ++(*n_alu) > 12) return 0;
        } else if (st->kind == STMT_IF && try_val_num(kc, st->e1, &cv)) {
            const Skl2StmtList *bl = meta_truthy(&cv) ? &st->body : &st->else_body;
            if (bl->len > 0u) { Skl2Map sub_l; skl2_map_init(&sub_l); for (size_t k = 0u; k < locals->len; ++k) skl2_map_set(&sub_l, locals->order[k], (void *)1); int ok = check_pred_store_stmts(kc, bl, &sub_l, n_st, n_alu); skl2_map_free(&sub_l); if (!ok) return 0; }
        } else if (st->kind == STMT_UNROLL && try_val_int(kc, st->e1, &sv) && try_val_int(kc, st->e2, &ev) && ev.ival - sv.ival <= 8) {
            int had = skl2_map_has(&kc->consts, st->name), ok = 1; void *old = skl2_map_get(&kc->consts, st->name); memset(&mv, 0, sizeof(mv)); mv.kind = META_INT;
            for (int64_t iv = sv.ival; ok && iv < ev.ival; ++iv) { mv.ival = iv; skl2_map_set(&kc->consts, st->name, &mv); Skl2Map sub_l; skl2_map_init(&sub_l); for (size_t k = 0u; k < locals->len; ++k) skl2_map_set(&sub_l, locals->order[k], (void *)1); ok = check_pred_store_stmts(kc, &st->body, &sub_l, n_st, n_alu); skl2_map_free(&sub_l); }
            if (had) skl2_map_set(&kc->consts, st->name, old); else skl2_map_del(&kc->consts, st->name);
            if (!ok) return 0;
        } else return 0; }
    return 1; }
static int is_pred_store_if(KernelCompiler *kc, const Skl2Expr *cond, const Skl2StmtList *then_b, const Skl2StmtList *else_b) {
    if (kc->pred_store != 0u || else_b->len != 0u || then_b->len == 0u) return 0;
    Skl2Map loc; skl2_map_init(&loc); int n_st = 0, n_alu = 0, ok = check_pred_store_stmts(kc, then_b, &loc, &n_st, &n_alu); skl2_map_free(&loc);
    return ok && n_st > 0 && !(n_alu > 0 && (expr_has_load(kc, cond) || !kc_can_if_regs(kc, (uint32_t)(n_alu + 6)) || (expr_is_warp_uniform(kc, cond) && n_alu > 4))); }
static int expr_is_lane_id(KernelCompiler *kc, const Skl2Expr *e) { return e != NULL && ((e->kind == EXPR_CALL && strcmp(e->sval, "lane_id") == 0 && e->arg_count == 0u) || (e->kind == EXPR_IDENT && lookup_var(kc, e->sval) != NULL && lookup_var(kc, e->sval)->is_lane != 0u)); }
static int expr_is_warp_divergent_id(KernelCompiler *kc, const Skl2Expr *e) {
    if (e == NULL || e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR) return 0;
    if (e->kind == EXPR_IDENT) {
        if (skl2_map_has(&kc->consts, e->sval) || skl2_map_has(&kc->param_offsets, e->sval) || skl2_map_has(&kc->smem, e->sval)) return 0;
        Val *v = lookup_var(kc, e->sval); return v == NULL || v->is_wdiv != 0u || (v->is_wuni == 0u && v->is_lane == 0u); }
    if (e->kind == EXPR_CALL) {
        static const char *const kCtaSr[] = { "lane_id", "ctaid_x", "ctaid_y", "ctaid_z", "ntid_x", "ntid_y", "grid_x", "grid_y" };
        if (strcmp(e->sval, "tid_x") == 0 || strcmp(e->sval, "warp_id") == 0 || strncmp(e->sval, "atomg_", sizeof("atomg_") - 1u) == 0 || strcmp(e->sval, "globaltimer_u64") == 0) return 1;
        if (str_in(e->sval, kCtaSr, sizeof(kCtaSr) / sizeof(kCtaSr[0]))) return 0; }
    Skl2MetaVal mc;
    if (e->kind == EXPR_BIN && strcmp(e->op, "&") == 0 && ((expr_is_tidx(kc, e->a) && try_val_int(kc, e->b, &mc) && !mc.is_u64 && (mc.ival & ~31ll) == 0) || (expr_is_tidx(kc, e->b) && try_val_int(kc, e->a, &mc) && !mc.is_u64 && (mc.ival & ~31ll) == 0))) return 0;
    if (expr_is_warp_divergent_id(kc, e->a) || expr_is_warp_divergent_id(kc, e->b) || expr_is_warp_divergent_id(kc, e->c)) return 1;
    for (size_t i = 0u; i < e->arg_count; ++i) if (expr_is_warp_divergent_id(kc, e->args[i])) return 1;
    return 0; }
static void compile_runtime_if(KernelCompiler *kc, const Skl2Expr *cond, const Skl2StmtList *then_body, const Skl2StmtList *else_body) {
    Skl2MetaVal cv; int sets_pe = 0;
    if (try_val_num(kc, cond, &cv)) { const Skl2StmtList *b = meta_truthy(&cv) ? then_body : else_body; if (b->len > 0u) { push_scope(kc); compile_scoped_stmts(kc, b); pop_scope(kc); } return; }
    while (else_body->len == 0u && then_body->len == 1u && then_body->items[0]->kind == STMT_IF && then_body->items[0]->else_body.len == 0u) {
        const Skl2Stmt *in = then_body->items[0];
        if (try_val_num(kc, in->e1, &cv)) { if (meta_truthy(&cv)) { then_body = &in->body; continue; } if (expr_is_fast_alu(kc, cond)) return; break; }
        int term_in = (is_early_return_body(&in->body, &sets_pe) && (kc->has_preexit || sets_pe)) || (in->body.len == 1u && in->body.items[0]->kind == STMT_BREAK);
        if (!term_in || !expr_is_fast_alu(kc, in->e1)) break;
        cond = mk_bin_e(kc->a, "&&", cond, in->e1); then_body = &in->body; }
    if (else_body->len == 0u && is_early_return_body(then_body, &sets_pe)) {
        if (sets_pe) kc->has_preexit = 1;
        if (kc->div_depth > 0u || kc->wdiv_depth > 0u || !expr_is_cta_uni(kc, cond)) kc->cta_ret_div = 1u;
        if (kc->div_depth > 0u || !expr_is_warp_uniform(kc, cond)) kc->warp_ret_div = 1u;
        if (kc->has_preexit && kc->bssy_depth == 0u) { emit_branch_cond(kc, cond, kc->epilogue_label, 1); return; }
        if (kc->has_preexit) { const char *sk = new_label(kc, "RET_SK"); emit_branch_cond(kc, cond, sk, 0); emit_bar_op(kc, OP_PREEXIT, 0u, 8u, 0u); emit_op(kc, OP_EXIT)->is_exit = 1u; emit_label(kc, sk); return; }
        push_temps(kc); uint32_t pred = eval_cond(kc, cond, 0u); CodeOp *op = emit_op(kc, OP_EXIT); op->pred = pred; op->pred_neg = 0; op_add_pr(&op->preads, pred); op->is_exit = 1u; pop_temps(kc, NULL); return; }
    if (then_body->len == 1u && then_body->items[0]->kind == STMT_BREAK && else_body->len == 0u) {
        check_break_valid(kc);
        if (kc->bssy_depth == kc->loop_bssy_base[kc->loop_depth - 1u]) emit_branch_cond(kc, cond, kc->loop_end_stack[kc->loop_depth - 1u], 1);
        else { const char *sk = new_label(kc, "BRK_SK"); emit_branch_cond(kc, cond, sk, 0); compile_stmt(kc, then_body->items[0]); emit_label(kc, sk); }
        return; }
    while (else_body->len == 0u && then_body->len == 1u && then_body->items[0]->kind == STMT_IF && then_body->items[0]->else_body.len == 0u && !expr_is_warp_uniform(kc, cond) && expr_is_fast_alu(kc, cond) && expr_is_fast_alu(kc, then_body->items[0]->e1) && !try_val_num(kc, then_body->items[0]->e1, &cv)) {
        cond = mk_bin_e(kc->a, "&&", cond, then_body->items[0]->e1); then_body = &then_body->items[0]->body; }
    if (is_pred_store_if(kc, cond, then_body, else_body)) {
        int rwu = expr_is_warp_uniform(kc, cond), wd = expr_is_warp_divergent_id(kc, cond);
        push_temps(kc); uint32_t pred = eval_cond(kc, cond, 0u), ssw = kc->swarp_id, stlt = kc->tid_lt, sltd = kc->lt_depth; pop_temps(kc, NULL);
        if (!kc->swarp_id) kc->swarp_id = expr_single_warp_id(kc, cond);
        kc->div_depth += !rwu; kc->wdiv_depth += wd; kc->pred_store = (uint8_t)(pred + 1u); push_cond_bounds(kc, cond);
        push_scope(kc); compile_scoped_stmts(kc, then_body); pop_scope(kc);
        kc->pred_store = 0u; kc->wdiv_depth -= wd; kc->div_depth -= !rwu; kc->swarp_id = ssw; kc->tid_lt = stlt; kc->lt_depth = sltd; return; }
    if (try_pred_load_if(kc, cond, then_body, else_body) || try_if_convert(kc, cond, then_body, else_body)) return;
    while (else_body->len == 0u && then_body->len == 1u && then_body->items[0]->kind == STMT_IF && then_body->items[0]->else_body.len == 0u) {
        const Skl2Stmt *in = then_body->items[0]; Skl2Map lt, mt; int ic = 0;
        if (!expr_is_fast_alu(kc, in->e1) || (expr_is_warp_uniform(kc, cond) && !expr_is_warp_uniform(kc, in->e1)) || try_val_num(kc, in->e1, &cv) || is_pred_store_if(kc, in->e1, &in->body, &in->else_body)) break;
        skl2_map_init(&lt); skl2_map_init(&mt); int can_ic = expr_is_fast_alu(kc, in->e1) && check_ifconv_stmts(kc, &in->body, &lt, &mt, &ic) && mt.len > 0u && mt.len <= 8u;
        skl2_map_free(&lt); skl2_map_free(&mt); if (can_ic) break;
        cond = mk_bin_e(kc->a, "&&", cond, in->e1); then_body = &in->body; }
    int raw_wu = expr_is_warp_uniform(kc, cond), wuni = raw_wu || kc->single_lane_depth > 0u, wdiv = expr_is_warp_divergent_id(kc, cond), slane = expr_is_single_lane(kc, cond);
    const char *lbl_else = new_label(kc, "ELSE"), *lbl_end = new_label(kc, "ENDIF"), *lbl_reconv = NULL; uint32_t bar = 0u;
    if (!wuni) emit_div_bssy_cond(kc, cond, lbl_end, else_body->len > 0u ? lbl_else : lbl_end, &bar, &lbl_reconv);
    else emit_branch_cond(kc, cond, else_body->len > 0u ? lbl_else : lbl_end, 0);
    ValSnap *snap = NULL; size_t snap_n = snap_vals(kc, &snap); Val *then_v = snap_n > 0u ? (Val *)skl2_xmalloc(snap_n * sizeof(Val)) : NULL;
    int then_term = stmts_definitely_terminate(kc, then_body), else_term = else_body->len > 0u ? stmts_definitely_terminate(kc, else_body) : 0;
    int is_fib = kc->for_iv_name != NULL && kc->for_iv_init != NULL && else_body->len == 0u && then_body->len == 1u && then_body->items[0]->kind == STMT_EXPR && then_body->items[0]->e1->kind == EXPR_CALL && strcmp(then_body->items[0]->e1->sval, "barrier") == 0 && cond->kind == EXPR_BIN && ((strcmp(cond->op, "!=") == 0 || strcmp(cond->op, ">") == 0) && cond->a->kind == EXPR_IDENT && strcmp(cond->a->sval, kc->for_iv_name) == 0 && skl2_expr_equal(cond->b, kc->for_iv_init));
    uint32_t saved_sw = kc->swarp_id, saved_tlt = kc->tid_lt, saved_ltd = kc->lt_depth; int saved_fib = kc->in_for_init_bar; kc->in_for_init_bar = is_fib;
    if (!raw_wu) kc->div_depth++;
    if (wdiv) kc->wdiv_depth++;
    if (slane) kc->single_lane_depth++;
    if (!kc->swarp_id) kc->swarp_id = expr_single_warp_id(kc, cond);
    push_cond_bounds(kc, cond); push_scope(kc); compile_scoped_stmts(kc, then_body); pop_scope(kc);
    kc->in_for_init_bar = saved_fib; kc->swarp_id = saved_sw; kc->tid_lt = saved_tlt; kc->lt_depth = saved_ltd;
    if (slane) kc->single_lane_depth--;
    for (size_t i = 0u; i < snap_n; ++i) then_v[i] = *snap[i].val;
    if (else_body->len > 0u) {
        for (size_t i = 0u; i < snap_n; ++i) { *snap[i].val = snap[i].s; if (then_v[i].ver == snap[i].s.ver && then_v[i].pp_src != 0u) snap[i].val->pp_src = then_v[i].pp_src; }
        emit_bra(kc, lbl_end, ISA_PT, 0); emit_label(kc, lbl_else); push_scope(kc); compile_scoped_stmts(kc, else_body); pop_scope(kc); }
    if (wdiv) kc->wdiv_depth--;
    if (!raw_wu) kc->div_depth--;
    int keep_wu = raw_wu && kc->div_depth == 0u, c_wdiv = !keep_wu || wdiv || kc->wdiv_depth > 0u;
    if (else_body->len > 0u) {
        for (size_t i = 0u; i < snap_n; ++i) {
            Val ev = *snap[i].val;
            if (then_term && else_term) *snap[i].val = snap[i].s; else if (then_term) *snap[i].val = ev; else if (else_term) *snap[i].val = then_v[i]; else join_val_prov(kc, snap[i].val, &then_v[i], &ev, keep_wu, c_wdiv); }
    } else {
        for (size_t i = 0u; i < snap_n; ++i) { if (then_term) { *snap[i].val = snap[i].s; if (!keep_wu) snap[i].val->is_wuni &= then_v[i].is_wuni; } else join_val_prov(kc, snap[i].val, &snap[i].s, &then_v[i], keep_wu, c_wdiv); } }
    skl2_xfree(then_v); skl2_xfree(snap);
    if (!wuni) {
        end_bssy(kc, lbl_end, bar, lbl_reconv);
        if (kc->bssy_has_brk[bar] && kc->loop_depth > 0u) { size_t ld = kc->loop_depth - 1u; emit_isetp_i(kc, 0u, kc->loop_brk_reg[ld], 0u, ISA_CMP_NE, 1, 13u); emit_bra(kc, kc->bssy_depth > kc->loop_bssy_base[ld] ? kc->bssy_end_lbl[kc->bssy_depth - 1u] : kc->loop_end_stack[ld], 0u, 0); }
    } else emit_label(kc, lbl_end); }
static int32_t check_smem_off(KernelCompiler *kc, int64_t off, const char *what) { if (off < -0x800000ll || off > 0x7FFFFFll) skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "%s shared offset %" PRId64 " exceeds 24-bit signed range", what, off); return (int32_t)off; }
static const Skl2Expr *split_smem_idx(KernelCompiler *kc, const Skl2Expr *idx_e, uint32_t elem_bytes, int64_t *out_off) {
    Skl2MetaVal mv, c;
    if (try_val_int(kc, idx_e, &mv)) {
        *out_off = (!mv.is_u64 && mv.ival >= -0x800000ll && mv.ival <= 0x7FFFFFll) ? mv.ival * (int64_t)elem_bytes : ((mv.is_u64 || mv.ival > 0) ? 0x1000000ll : -0x1000000ll);
        return NULL; }
    if (idx_e->kind == EXPR_BIN && (strcmp(idx_e->op, "+") == 0 || strcmp(idx_e->op, "-") == 0)) {
        int is_sub = idx_e->op[0] == '-'; int64_t lo = 0, ro = 0;
        const Skl2Expr *la = split_smem_idx(kc, idx_e->a, elem_bytes, &lo), *ra = split_smem_idx(kc, idx_e->b, elem_bytes, &ro);
        int64_t tot = (lo >= -0x800000ll && lo <= 0x7FFFFFll && ro >= -0x800000ll && ro <= 0x7FFFFFll) ? (lo + (is_sub ? -ro : ro)) : 0x1000000ll;
        if (tot >= -0x800000ll && tot <= 0x7FFFFFll) {
            if (ra == NULL) { *out_off = tot; return la; }
            if (!is_sub && la == NULL) { *out_off = tot; return ra; }
            if (la != NULL && tot != 0) { *out_off = tot; return mk_bin_e(kc->a, idx_e->op, la, ra); } }
    } else if (idx_e->kind == EXPR_BIN && (strcmp(idx_e->op, "<<") == 0 || strcmp(idx_e->op, "*") == 0)) {
        int hb = try_val_int(kc, idx_e->b, &c), ha = (!hb && idx_e->op[0] == '*') ? try_val_int(kc, idx_e->a, &c) : 0;
        int64_t mul = (hb || ha) && !c.is_u64 ? (idx_e->op[0] == '<' ? ((c.ival >= 0 && c.ival <= 20) ? (1ll << c.ival) : 0ll) : c.ival) : 0ll, o = 0;
        if (mul > 0 && mul <= 0x100000ll && (int64_t)elem_bytes * mul <= 0x100000ll) {
            const Skl2Expr *b = split_smem_idx(kc, hb ? idx_e->a : idx_e->b, (uint32_t)((int64_t)elem_bytes * mul), &o);
            if (o != 0 && o >= -0x800000ll && o <= 0x7FFFFFll) { *out_off = o; return b == NULL ? NULL : mk_bin_e(kc->a, idx_e->op, hb ? b : idx_e->a, hb ? idx_e->b : b); } } }
    *out_off = 0; return idx_e;
}
static uint32_t eval_smem_addr(KernelCompiler *kc, const Skl2Expr *base_e, uint32_t elem_bytes) {
    if (base_e == NULL) return ISA_RZ;
    Val *idx_v = eval_expr(kc, base_e, NULL);
    if (elem_bytes == 1u || idx_v->regs[0] == ISA_RZ) return idx_v->regs[0];
    uint32_t ra = tmp_r(kc, "u32"); emit_mul_u32_const(kc, ra, idx_v->regs[0], elem_bytes); return ra; }
static CodeOp *emit_sts_op(KernelCompiler *kc, uint32_t ra, const Val *val, uint32_t ub, int32_t off, uint32_t pred, int flags) {
    CodeOp *op = emit_op(kc, OP_STS); op->a = ra; op->b = val->regs[0]; op->c = ub; op->offset = off; op->pred = pred; op->flags = flags; op->is_store = 1u;
    op_add_r(&op->reads, ra); op_add_r(&op->mem_addr_reads, ra); op_add_rmem(op, val); op_add_ur(&op->ureads, ub); op_add_pr(&op->preads, pred); return op; }
static void emit_smem_store(KernelCompiler *kc, uint32_t base_off, uint32_t elem_bytes, uint32_t sym_id, const Skl2Expr *idx_e, const Skl2Expr *val_e, uint32_t pred, int is_128, int is_64) {
    const char *nm = is_128 ? "sts128" : (is_64 ? "sts64" : "sts32"); int64_t c_off = 0; const Skl2Expr *base_e = split_smem_idx(kc, idx_e, elem_bytes, &c_off);
    int32_t soff = check_smem_off(kc, (int64_t)base_off + c_off, nm); Val *val = eval_expr(kc, val_e, NULL);
    if (is_64 && val->nregs == 1u) val = as_u64(kc, val);
    require_nregs(kc, val, is_128 ? 4u : (is_64 ? 2u : 1u), nm);
    uint32_t nb = is_128 ? 16u : (is_64 ? 8u : 4u), min_s = nb / (elem_bytes > 0u ? elem_bytes : 1u);
    emit_sts_op(kc, eval_smem_addr(kc, base_e, elem_bytes), val, kc->ur_cga, soff, pred, is_128 ? 2 : (is_64 ? 1 : 0))->f = pack_smem_f_n(kc, sym_id, expr_smem_priv_n(kc, idx_e, min_s > 0u ? min_s : 1u), idx_e, 0, nb, c_off); }
static Val *emit_smem_load(KernelCompiler *kc, uint32_t base_off, uint32_t elem_bytes, uint32_t sym_id, const Skl2Expr *idx_e, Val *dst, int is_128, int is_64) {
    const char *nm = is_128 ? "lds128" : (is_64 ? "lds64" : "lds32"); require_nregs(kc, dst, is_128 ? 4u : (is_64 ? 2u : 1u), nm);
    uint32_t nb = is_128 ? 16u : (is_64 ? 8u : 4u), min_s = nb / (elem_bytes > 0u ? elem_bytes : 1u), priv = expr_smem_priv_n(kc, idx_e, min_s > 0u ? min_s : 1u);
    int64_t c_off = 0; const Skl2Expr *base_e = split_smem_idx(kc, idx_e, elem_bytes, &c_off);
    int32_t soff = check_smem_off(kc, (int64_t)base_off + c_off, nm); uint32_t ra = eval_smem_addr(kc, base_e, elem_bytes), ub = kc->ur_cga;
    CodeOp *op = emit_op(kc, OP_LDS_W); op->a = dst->regs[0]; op->b = ra; op->c = ub; op->offset = soff; op->f = pack_smem_f_n(kc, sym_id, priv, idx_e, 0, nb, c_off);
    op->d = is_128 ? 0x08000C00u : (is_64 ? 0x08000A00u : 0x08000800u); op_add_r(&op->reads, ra); op_add_r(&op->mem_addr_reads, ra); op_add_ur(&op->ureads, ub); op_add_val(&op->writes, dst); op->var_lat = 1u; return dst; }
static int64_t op_disp_lim(OpKind k) { return (k == OP_LDGSTS128 || k == OP_LDGSTS32) ? 0x800ll : (k == OP_ATOMG_CAS_U64 ? 0x8000ll : 0x800000ll); }
static Val *eval_addr_offset(KernelCompiler *kc, const Skl2Expr *e, int disp_mode, int32_t *out_off) {
    int64_t lim = disp_mode == 2 ? 0x800ll : (disp_mode == 1 ? 0x8000ll : 0x800000ll), acc = 0;
    const Skl2Expr *cur = e;
    while (cur->kind == EXPR_CALL && strcmp(cur->sval, "ptr_add") == 0) {
        check_arity(kc, "ptr_add", cur->arg_count);
        Skl2MetaVal ic, sc;
        if (!try_val_int(kc, cur->args[1], &ic) || !try_val_int(kc, cur->args[2], &sc)) break;
        if (ic.ival == 0 || sc.ival == 0) { cur = cur->args[0]; continue; }
        if (ic.is_u64 || sc.is_u64 || ic.ival < -lim || ic.ival > lim || sc.ival < -lim || sc.ival > lim) break;
        int64_t bo = ic.ival * sc.ival;
        if (bo < -lim || bo >= lim || acc + bo < -lim || acc + bo >= lim) break;
        acc += bo; cur = cur->args[0]; }
    *out_off = (int32_t)acc;
    return eval_expr(kc, cur, NULL);
}
static uint32_t eval_raw_smem_addr(KernelCompiler *kc, const Skl2Expr *arg, const char *nm, int32_t *out_soff) {
    int64_t c_off = 0; const Skl2Expr *be = split_smem_idx(kc, arg, 1u, &c_off);
    *out_soff = 0;
    if (c_off >= -0x800000ll && c_off <= 0x7FFFFFll) { *out_soff = (int32_t)c_off; if (be == NULL) return ISA_RZ; arg = be; }
    Val *ra = ensure_gpr(kc, eval_expr(kc, arg, NULL)); if (nm != NULL) require_nregs(kc, ra, 1u, nm);
    return ra->regs[0]; }
static void emit_store(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, uint32_t pred) {
    check_arity(kc, name, argc);
    if (strcmp(name, "sts32_addr") == 0 || strcmp(name, "sts128_addr") == 0) {
        int is128 = strcmp(name, "sts128_addr") == 0; int32_t soff = 0; uint32_t sym = expr_smem_sym(kc, args[0]), priv = expr_smem_priv_n(kc, args[0], is128 ? 16u : 4u);
        uint32_t raddr = eval_raw_smem_addr(kc, args[0], name, &soff);
        Val *val = eval_expr(kc, args[1], NULL); require_nregs(kc, val, is128 ? 4u : 1u, name);
        emit_sts_op(kc, raddr, val, kc->ur_cga, soff, pred, is128 ? 2 : 0)->f = pack_smem_f(kc, sym, priv, args[0], 1);
        return; }
    if (strcmp(name, "dyn_sts32") == 0 || strcmp(name, "dyn_sts128") == 0) {
        kc->uses_dyn_smem = 1u; emit_smem_store(kc, (kc->smem_bytes + 15u) & ~15u, 4u, 0u, args[0], args[1], pred, strcmp(name, "dyn_sts128") == 0, 0);
        return; }
    if (strcmp(name, "sts32") == 0 || strcmp(name, "sts64") == 0 || strcmp(name, "sts128") == 0) {
        SmemEntry *se = smem_lookup(kc, args[0]);
        emit_smem_store(kc, se->offset, se->elem_bytes, se->sym_id, args[1], args[2], pred, strcmp(name, "sts128") == 0, strcmp(name, "sts64") == 0);
        return; }
    if (strcmp(name, "stg256") == 0 || strcmp(name, "stg256_sys") == 0) {
        Val *ptr = eval_expr(kc, args[0], NULL), *val = eval_expr(kc, args[1], NULL);
        require_nregs(kc, ptr, 2u, name); require_nregs(kc, val, 8u, name);
        set_recent_ptr(kc, ptr);
        CodeOp *op = emit_op(kc, OP_STG256);
        op->a = ptr->regs[0]; op->b = val->regs[0]; op->c = val->regs[4]; op->d = kc->ur_desc;
        op->flags = strcmp(name, "stg256_sys") == 0 ? 1 : 0; op->pred = pred; op->is_store = 1u;
        op_add_gptr(op, ptr, kc->ur_desc); op_add_rmem(op, val); op_add_pr(&op->preads, pred);
        return; }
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
    int prev_cs = kc->ctx_sgn; kc->ctx_sgn = -1;
    const LoadSpec *ls = find_load_spec(fn_name); require_nregs(kc, dst, type_regs(ls->vtype), fn_name);
    int32_t off = 0; Val *ptr = ls->is_256 ? eval_expr(kc, args[0], NULL) : eval_addr_offset(kc, args[0], 0, &off);
    kc->ctx_sgn = prev_cs;
    require_nregs(kc, ptr, 2u, fn_name); set_recent_ptr(kc, ptr); CodeOp *op = emit_op(kc, ls->is_256 ? OP_LDG256 : OP_LDG);
    if (ls->is_256) { op->a = dst->regs[0]; op->b = dst->regs[4]; op->c = ptr->regs[0]; op->d = kc->ur_desc; op->e = ls->cbits; }
    else { op->a = dst->regs[0]; op->b = ptr->regs[0]; op->c = kc->ur_desc; op->d = ls->wbits; op->e = ls->cbits; op->offset = off; }
    op_add_gptr(op, ptr, kc->ur_desc); op_add_val(&op->writes, dst); op->var_lat = 1u; op->forced_wr = forced_wr; op->batch_id = batch_id; op->flags = ls->is_acq ? 1 : 0;
    if (ls->is_acq) { emit_bar_op(kc, OP_CCTL_IVALL, 0u, 6u, 0u)->flags = 1; } }
static uint32_t emit_cmp_u64(KernelCompiler *kc, Val *lv64, const Skl2Expr *rhs_e, int has_rc, int64_t rc, const char *op_str, uint32_t pred, Val *rhs_v) {
    uint32_t cmp_op = cmp_op_code(op_str), alo = lv64->regs[0], ahi = lv64->regs[1];
    if (strcmp(op_str, "==") == 0 || strcmp(op_str, "!=") == 0) {
        uint32_t t = tmp_r(kc, "u32");
        if (has_rc) {
            uint32_t blo = (uint32_t)((uint64_t)rc & 0xFFFFFFFFu), bhi = (uint32_t)(((uint64_t)rc >> 32u) & 0xFFFFFFFFu);
            if (blo == 0u && bhi == 0u) { emit_lop3_r(kc, t, alo, ahi, ISA_RZ, 0xFCu); } else if (bhi == 0u) { emit_lop3_ic(kc, t, alo, blo, ahi, 0xBEu); } else if (blo == 0u) { emit_lop3_ic(kc, t, ahi, bhi, alo, 0xBEu); }
            else { uint32_t t0 = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32"); emit_lop3_i(kc, t0, alo, blo, 0x3Cu, PIPE_GEN); emit_lop3_i(kc, t1, ahi, bhi, 0x3Cu, PIPE_GEN); emit_lop3_r(kc, t, t0, t1, ISA_RZ, 0xFCu); }
        } else {
            Val *rv = rhs_v != NULL ? rhs_v : eval_expr(kc, rhs_e, NULL);
            if (rv->nregs == 1u && (rv->regs[0] == ISA_RZ || strcmp(rv->vtype, "i32") != 0)) { emit_lop3_r(kc, t, alo, rv->regs[0], ahi, 0xBEu); }
            else { Val *rv64 = as_u64(kc, rv); uint32_t t0 = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32"); emit_lop3_r(kc, t0, alo, rv64->regs[0], ISA_RZ, 0x3Cu); emit_lop3_r(kc, t1, ahi, rv64->regs[1], ISA_RZ, 0x3Cu); emit_lop3_r(kc, t, t0, t1, ISA_RZ, 0xFCu); } }
        emit_isetp_i(kc, pred, t, 0u, cmp_op, 1, 13u); return pred; }
    uint32_t blo = 0u, bhi = 0u; int bhi_z = 0;
    if (has_rc) {
        blo = (uint32_t)((uint64_t)rc & 0xFFFFFFFFu); bhi = (uint32_t)(((uint64_t)rc >> 32u) & 0xFFFFFFFFu); bhi_z = bhi == 0u;
        if ((blo == 0u && (cmp_op == ISA_CMP_LT || cmp_op == ISA_CMP_GE)) || (blo == 0xFFFFFFFFu && (cmp_op == ISA_CMP_LE || cmp_op == ISA_CMP_GT))) { emit_isetp_i(kc, pred, ahi, bhi, cmp_op, 1, 13u); return pred; }
    } else {
        Val *rv = rhs_v != NULL ? rhs_v : eval_expr(kc, rhs_e, NULL);
        if (rv->nregs == 1u && (rv->regs[0] == ISA_RZ || strcmp(rv->vtype, "i32") != 0)) { blo = rv->regs[0]; bhi_z = 1; } else { Val *rv64 = as_u64(kc, rv); blo = rv64->regs[0]; bhi = rv64->regs[1]; bhi_z = bhi == ISA_RZ; } }
    int is_lt = cmp_op == ISA_CMP_LT || cmp_op == ISA_CMP_LE; uint32_t r_lo = tmp_r(kc, "u32"), p_eq = pred == 5u ? 1u : 5u, p_st = pred == 6u ? 2u : 6u;
    emit_u64_cmp_step(kc, pred, alo, blo, cmp_op, has_rc); emit_u64_cmp_step(kc, p_eq, ahi, bhi_z ? 0u : bhi, ISA_CMP_EQ, has_rc || bhi_z);
    if (!bhi_z) { emit_u64_cmp_step(kc, p_st, ahi, bhi, is_lt ? ISA_CMP_LT : ISA_CMP_GT, has_rc); }
    emit_sel_i(kc, r_lo, ISA_RZ, 1u, pred, 1); emit_sel_i(kc, r_lo, r_lo, (bhi_z && !is_lt) ? 1u : 0u, p_eq, 0);
    if (!bhi_z) { emit_sel_i(kc, r_lo, r_lo, 1u, p_st, 1); } emit_isetp_i(kc, pred, r_lo, 0u, ISA_CMP_NE, 1, 13u); return pred; }
static uint32_t eval_cmp_val(KernelCompiler *kc, Val *lhs_v, const Skl2Expr *rhs_e, const char *op_str, uint32_t pred) {
    uint32_t cmp_op = cmp_op_code(op_str); int is_float = strcmp(lhs_v->vtype, "f32") == 0, is_signed = strcmp(lhs_v->vtype, "i32") == 0; Skl2MetaVal rc; int has_rc = try_val_num(kc, rhs_e, &rc);
    uint32_t fcmp = (is_float && cmp_op == ISA_CMP_NE) ? ISA_CMP_NEU : cmp_op;
    if (has_rc) { check_f32_const_mix(kc, lhs_v->vtype, &rc, op_str); }
    if (strcmp(lhs_v->vtype, "u64") == 0 || (has_rc && is_wide_int(&rc))) { return emit_cmp_u64(kc, as_u64(kc, lhs_v), rhs_e, has_rc, has_rc ? rc.ival : 0, op_str, pred, NULL); }
    if (has_rc) { if (is_float) { emit_fsetp_i(kc, pred, lhs_v->regs[0], rc.fval, fcmp, 13u); } else { emit_isetp_i(kc, pred, lhs_v->regs[0], (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu), cmp_op, !is_signed, 13u); } return pred; }
    Val *rhs_v = eval_expr(kc, rhs_e, NULL);
    if (is_float != (strcmp(rhs_v->vtype, "f32") == 0)) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot compare %s and %s using '%s'", lhs_v->vtype, rhs_v->vtype, op_str); }
    if (strcmp(rhs_v->vtype, "u64") == 0) { return emit_cmp_u64(kc, as_u64(kc, lhs_v), rhs_e, 0, 0, op_str, pred, rhs_v); }
    emit_setp_r(kc, is_float ? OP_FSETP_R : OP_ISETP_R, pred, lhs_v->regs[0], rhs_v->regs[0], fcmp, is_float ? 0 : !(is_signed || strcmp(rhs_v->vtype, "i32") == 0)); return pred; }
static uint32_t eval_cmp_expr_inner(KernelCompiler *kc, const Skl2Expr *lhs_e, const Skl2Expr *rhs_e, const char *op, uint32_t pred) {
    Skl2MetaVal lc, rc;
    int has_lc = try_val_num(kc, lhs_e, &lc), has_rc = try_val_num(kc, rhs_e, &rc);
    if (has_lc && !has_rc) return eval_cmp_val(kc, eval_expr(kc, rhs_e, NULL), lhs_e, flip_cmp_op(op), pred);
    if (has_rc && rc.kind == META_INT && !is_wide_int(&rc) && rc.ival == 0 && (strcmp(op, "==") == 0 || strcmp(op, "!=") == 0)) {
        Skl2MetaVal shc, mc;
        if (lhs_e->kind == EXPR_BIN && strcmp(lhs_e->op, ">>") == 0 && try_val_int(kc, lhs_e->b, &shc) && shc.ival > 0 && shc.ival < 32) {
            Val *xv = eval_expr(kc, lhs_e->a, NULL);
            if (xv->nregs == 1u && strcmp(xv->vtype, "i32") != 0 && strcmp(xv->vtype, "f32") != 0) {
                emit_isetp_i(kc, pred, xv->regs[0], 1u << (uint32_t)shc.ival, strcmp(op, "==") == 0 ? ISA_CMP_LT : ISA_CMP_GE, 1, 13u);
                return pred; }
            uint32_t tr = tmp_r(kc, "u32");
            if (strcmp(xv->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and constant with operator '>>'");
            if (xv->nregs == 2u) return eval_cmp_val(kc, emit_u64_shift_const(kc, xv, shc.ival, NULL, 0), rhs_e, op, pred);
            emit_shf_r_i(kc, tr, (uint32_t)shc.ival, xv->regs[0], 1);
            emit_isetp_i(kc, pred, tr, 0u, cmp_op_code(op), 0, 13u);
            return pred; }
        if (lhs_e->kind == EXPR_BIN && strcmp(lhs_e->op, "&") == 0 && lhs_e->a->kind == EXPR_BIN && strcmp(lhs_e->a->op, ">>") == 0 &&
            try_val_int(kc, lhs_e->a->b, &shc) && shc.ival > 0 && shc.ival < 32 && try_val_int(kc, lhs_e->b, &mc) && !is_wide_int(&mc)) {
            Val *xv = eval_expr(kc, lhs_e->a->a, NULL);
            if (xv->nregs == 1u && strcmp(xv->vtype, "i32") != 0 && strcmp(xv->vtype, "f32") != 0) {
                uint32_t msh = ((uint32_t)mc.ival) << (uint32_t)shc.ival;
                if (msh == 0x80000000u) emit_isetp_i(kc, pred, xv->regs[0], msh, strcmp(op, "==") == 0 ? ISA_CMP_LT : ISA_CMP_GE, 1, 13u);
                else { uint32_t tr = tmp_r(kc, "u32"); emit_lop3_i(kc, tr, xv->regs[0], msh, 0xC0u, PIPE_GEN); emit_isetp_i(kc, pred, tr, 0u, cmp_op_code(op), 1, 13u); }
                return pred; }
            if (strcmp(xv->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and constant with operator '>>'");
            if (xv->nregs == 2u) {
                Val *sv = emit_u64_shift_const(kc, xv, shc.ival, NULL, 0), *mv = alloc_val(kc, "u64", 1, NULL);
                emit_lop3_i(kc, mv->regs[0], sv->regs[0], (uint32_t)mc.ival, 0xC0u, PIPE_GEN);
                if (!mc.is_u64 && !mc.explicit_u && mc.ival < 0) { emit_mov_r(kc, mv->regs[1], sv->regs[1]); } else { emit_mov_i(kc, mv->regs[1], 0u); }
                return eval_cmp_val(kc, mv, rhs_e, op, pred); }
            uint32_t t0 = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32");
            emit_shf_r_i(kc, t0, (uint32_t)shc.ival, xv->regs[0], 1);
            emit_lop3_i(kc, t1, t0, (uint32_t)mc.ival, 0xC0u, PIPE_GEN);
            emit_isetp_i(kc, pred, t1, 0u, cmp_op_code(op), 0, 13u);
            return pred; } }
    return eval_cmp_val(kc, eval_expr(kc, lhs_e, NULL), rhs_e, op, pred);
}
static uint32_t eval_cmp_expr(KernelCompiler *kc, const Skl2Expr *lhs_e, const Skl2Expr *rhs_e, const char *op, uint32_t pred) {
    int prev_cs = kc->ctx_sgn; kc->ctx_sgn = -1;
    uint32_t r = eval_cmp_expr_inner(kc, lhs_e, rhs_e, op, pred);
    kc->ctx_sgn = prev_cs; return r;
}
static uint32_t eval_cond(KernelCompiler *kc, const Skl2Expr *e, uint32_t pred) {
    if (e->kind == EXPR_BIN && cmp_op_code(e->op) != 0u) { return eval_cmp_expr(kc, e->a, e->b, e->op, pred); }
    Val *v = eval_expr(kc, e, NULL); uint32_t r = v->regs[0];
    if (strcmp(v->vtype, "f32") == 0) { emit_fsetp_i(kc, pred, r, 0.0, ISA_CMP_NEU, 13u); }
    else { if (strcmp(v->vtype, "u64") == 0) { r = tmp_r(kc, "u32"); emit_lop3_r(kc, r, v->regs[0], v->regs[1], ISA_RZ, 0xFCu); } emit_isetp_i(kc, pred, r, 0u, ISA_CMP_NE, 1, 13u); }
    return pred; }
static uint32_t vec_idx(KernelCompiler *kc, const Val *base, int is_field, const char *fkey, const Skl2Expr *idx_e) {
    int64_t idx = -1;
    if (is_field) { const char *p = (fkey[0] != '\0' && fkey[1] == '\0') ? strchr("xyzw", fkey[0]) : NULL; if (p == NULL) { skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "invalid vector field .%s on %s", fkey, base->vtype); } idx = (int64_t)(p - "xyzw"); }
    else { idx = const_int(kc, idx_e, "vector index"); }
    if (idx < 0 || idx >= (int64_t)base->nregs) { skl2_fail(kc->err, "E_VEC_INDEX", kc->file, kc->cur_line, "vector index %" PRId64 " out of range for %s (len %u)", idx, base->vtype, base->nregs); }
    return (uint32_t)idx; }
static Val *emit_pack(KernelCompiler *kc, const char *vtype, const uint8_t *src_regs, uint8_t n, Val *hint) {
    Val *d = dst_for(kc, vtype, hint, 0, 0); int clobber = 0;
    for (uint8_t i = 0u; !clobber && i < n; ++i) { for (uint8_t j = (uint8_t)(i + 1u); j < n; ++j) { if (d->regs[i] == src_regs[j]) { clobber = 1; break; } } }
    if (clobber) { d = alloc_val(kc, vtype, 1, NULL); }
    for (uint8_t i = 0u; i < n; ++i) { emit_mov_lane(kc, d->regs[i], src_regs[i]); }
    return d; }
static int var_immut_for_decl(KernelCompiler *kc, const char *name) {
    Val *v = lookup_var(kc, name);
    if (v != NULL && v->is_mut_alias) return 0;
    if (!skl2_map_has(&kc->assigned_vars, name)) return 1;
    if (kc->cur_stmts == NULL) return 0;
    size_t lo = kc->cur_stmt_idx + 1u, hi = kc->cur_decl_last;
    if (hi <= lo) { kc->aliased_mut = 1u; return 1; }
    if (hi - lo > 6u) return 0;
    Skl2StmtList rem = { &kc->cur_stmts->items[lo], (hi <= kc->cur_stmts->len ? hi : kc->cur_stmts->len) - lo, 0u };
    Skl2Map mut = {0}; collect_assigned_stmts(&rem, &mut); int ok = !skl2_map_has(&mut, name); skl2_map_free(&mut);
    if (ok) { kc->aliased_mut = 1u; } return ok; }
static int try_peek_lane_reg(KernelCompiler *kc, const Skl2Expr *e, int req_immut, uint8_t *out_r) {
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval);
        if (!v || v->is_ureg || v->unset_mask != 0u || v->nregs != 1u || v->regs[0] >= 255u || !kc->alloc.used[v->regs[0]] || (req_immut && !var_immut_for_decl(kc, e->sval))) return 0;
        *out_r = v->regs[0]; return 1; }
    if ((e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) && e->a->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->a->sval);
        if (!v || v->is_ureg || (req_immut && !var_immut_for_decl(kc, e->a->sval))) return 0;
        uint32_t idx = vec_idx(kc, v, e->kind == EXPR_FIELD, e->sval, e->b);
        if ((v->unset_mask & (uint8_t)(1u << idx)) != 0u || v->regs[idx] >= 255u || !kc->alloc.used[v->regs[idx]]) return 0;
        *out_r = v->regs[idx]; return 1; }
    if (e->kind == EXPR_CALL && e->arg_count == 1u) {
        if (strcmp(e->sval, "u32_as_f32") == 0 || strcmp(e->sval, "f32_as_u32") == 0) return try_peek_lane_reg(kc, e->args[0], req_immut, out_r);
        if ((strcmp(e->sval, "u64_lo") == 0 || strcmp(e->sval, "u64_hi") == 0) && e->args[0]->kind == EXPR_IDENT) {
            Val *v = lookup_var(kc, e->args[0]->sval); uint32_t idx = strcmp(e->sval, "u64_hi") == 0 ? 1u : 0u;
            if (!v || v->is_ureg || v->nregs != 2u || v->unset_mask != 0u || v->regs[idx] >= 255u || !kc->alloc.used[v->regs[idx]] || (req_immut && !var_immut_for_decl(kc, e->args[0]->sval))) return 0;
            *out_r = v->regs[idx]; return 1; } }
    return 0; }
static Val *try_alias_pack(KernelCompiler *kc, const char *vtype, Skl2Expr *const *args, uint8_t n, int req_immut) {
    uint8_t r0 = 0u, ri = 0u; if (!try_peek_lane_reg(kc, args[0], req_immut, &r0) || (r0 & (type_align(vtype) - 1u)) != 0u) return NULL;
    for (uint8_t i = 1u; i < n; ++i) if (!try_peek_lane_reg(kc, args[i], req_immut, &ri) || ri != (uint8_t)(r0 + i)) return NULL;
    Val *av = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); av->vtype = vtype; av->nregs = n;
    for (uint8_t i = 0u; i < n; ++i) av->regs[i] = (uint8_t)(r0 + i);
    return av; }
static int pack_lane_reg_clobbers(const Val *h, uint8_t lane, uint8_t r) { for (uint8_t k = 0u; k < lane; ++k) if (h->regs[k] == r) return 1; return 0; }
static int pack_lane_expr_unsafe(KernelCompiler *kc, const Skl2Expr *e, const Val *h, uint8_t lane) {
    if (!e || e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR) return 0;
    if (e->kind == EXPR_INDEX) {
        Skl2MetaVal im, lm;
        Val *v = e->a->kind == EXPR_IDENT ? lookup_var(kc, e->a->sval) : (e->a->kind == EXPR_INDEX && e->a->a->kind == EXPR_IDENT && skl2_try_eval_meta(kc->a, e->a->b, &kc->consts, &im) && im.kind == META_INT && !im.is_u64 ? lookup_var(kc, skl2_arena_sprintf(kc->a, "%s__%" PRId64, e->a->a->sval, im.ival)) : NULL);
        if (v && !v->is_ureg && skl2_try_eval_meta(kc->a, e->b, &kc->consts, &lm) && lm.kind == META_INT && !lm.is_u64 && lm.ival >= 0 && lm.ival < (int64_t)v->nregs) return pack_lane_reg_clobbers(h, lane, v->regs[lm.ival]);
        return pack_lane_expr_unsafe(kc, e->a, h, lane) || pack_lane_expr_unsafe(kc, e->b, h, lane); }
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); for (uint8_t j = 0u; v && !v->is_ureg && j < v->nregs; ++j) if (pack_lane_reg_clobbers(h, lane, v->regs[j])) return 1; return 0; }
    if (pack_lane_expr_unsafe(kc, e->a, h, lane) || pack_lane_expr_unsafe(kc, e->b, h, lane) || pack_lane_expr_unsafe(kc, e->c, h, lane)) { return 1; }
    for (size_t i = 0u; i < e->arg_count; ++i) { if (pack_lane_expr_unsafe(kc, e->args[i], h, lane)) { return 1; } }
    return 0; }
static int pack_args_safe_inplace(KernelCompiler *kc, Skl2Expr *const *args, uint8_t n, const Val *h) { for (uint8_t i = 1u; i < n; ++i) { if (pack_lane_expr_unsafe(kc, args[i], h, i)) { return 0; } } return 1; }
static Val *emit_pack_args(KernelCompiler *kc, const char *vtype, Skl2Expr *const *args, uint8_t n, Val *hint, const char *fn_name) {
    if (hint == NULL) { Val *av = try_alias_pack(kc, vtype, args, n, 0); if (av != NULL) { return av; } }
    if (hint == NULL || (strcmp(hint->vtype, vtype) == 0 && (!scope_uses_regs(kc, hint) || pack_args_safe_inplace(kc, args, n, hint)))) {
        Val *d = dst_for(kc, vtype, hint, 0, 0);
        for (uint8_t i = 0u; i < n; ++i) { Val *lv = make_lane_val(kc, d, i), *sv = eval_expr(kc, args[i], lv); require_nregs(kc, sv, 1u, fn_name); emit_mov_lane(kc, d->regs[i], sv->regs[0]); }
        return d; }
    uint8_t sregs[SKL2_MAX_REGS_PER_VAL];
    for (uint8_t i = 0u; i < n; ++i) { Val *sv = eval_expr(kc, args[i], NULL); require_nregs(kc, sv, 1u, fn_name); sregs[i] = sv->regs[0]; }
    return emit_pack(kc, vtype, sregs, n, hint); }
static void emit_hadd2_quad(KernelCompiler *kc, Val *d, uint32_t h0, uint32_t h1) { uint32_t hrs[4] = { h0, h0, h1, h1 }; for (int i = 0; i < 4; ++i) { emit_r1(kc, OP_HADD2_F32_HALF, d->regs[i], hrs[i], i & 1, 0, PIPE_FP32); } }
static Val *eval_bin_f32(KernelCompiler *kc, const char *op, Val *lhs, const Skl2Expr *rhs_e, Val *rhs_pre, int has_rc, const Skl2MetaVal *rc, Val *hint) {
    if (has_rc) { check_f32_const_mix(kc, "f32", rc, op); } Val *d = dst_for(kc, "f32", hint, 0, 0);
    if (strcmp(op, "/") == 0) {
        Val *rhs = rhs_pre != NULL ? rhs_pre : eval_expr(kc, rhs_e, NULL);
        if (strcmp(rhs->vtype, "f32") != 0) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and %s with operator '/'", rhs->vtype); }
        uint32_t inv = tmp_r(kc, "f32"); emit_mufu(kc, inv, rhs->regs[0], ISA_MUFU_RCP); emit_r2(kc, OP_FMUL_R, d->regs[0], lhs->regs[0], inv, 0, PIPE_FP32); return d; }
    if (strcmp(op, "+") != 0 && strcmp(op, "-") != 0 && strcmp(op, "*") != 0) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "unsupported f32 op '%s'", op); }
    if (has_rc) { emit_fp_i(kc, strcmp(op, "*") == 0 ? OP_FMUL_I : OP_FADD_I, d->regs[0], lhs->regs[0], strcmp(op, "-") == 0 ? -rc->fval : rc->fval, ISA_RZ, 0, PIPE_FP32); return d; }
    Val *rhs = rhs_pre != NULL ? rhs_pre : eval_expr(kc, rhs_e, NULL);
    if (strcmp(rhs->vtype, "f32") != 0) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed f32 and %s with operator '%s'", rhs->vtype, op); }
    emit_r2(kc, strcmp(op, "*") == 0 ? OP_FMUL_R : OP_FADD_R, d->regs[0], lhs->regs[0], rhs->regs[0], strcmp(op, "-") == 0 ? 2 : 0, PIPE_FP32); return d; }
static Val *emit_mul_u64(KernelCompiler *kc, Val *idx64, Val *str_v, int has_sc, int64_t sc_val, Val *dst) {
    uint64_t usc = (uint64_t)sc_val;
    if (has_sc && usc == 0ull) { return const_u64(kc, 0); } if (has_sc && usc == 1ull) { return idx64; }
    if (has_sc && (usc & (usc - 1ull)) == 0ull) { return emit_u64_shift_const(kc, idx64, (int64_t)__builtin_ctzll(usc), dst, 1); }
    Val *str64 = has_sc ? NULL : as_u64(kc, str_v), *p = (dst != NULL && dst->regs[0] != idx64->regs[0] && (str64 == NULL || dst->regs[0] != str64->regs[0])) ? dst : alloc_val(kc, "u64", 1, NULL);
    if (has_sc) {
        uint32_t blo = (uint32_t)(usc & 0xFFFFFFFFu), bhi = (uint32_t)((usc >> 32u) & 0xFFFFFFFFu); emit_imad_wide(kc, p, idx64->regs[0], blo, 1, NULL);
        if (blo != 0u) { emit_ri(kc, OP_IMAD_I, p->regs[1], idx64->regs[1], blo, p->regs[1]); } if (bhi != 0u) { emit_ri(kc, OP_IMAD_I, p->regs[1], idx64->regs[0], bhi, p->regs[1]); }
    } else {
        emit_imad_wide(kc, p, idx64->regs[0], str64->regs[0], 0, NULL); emit_r3(kc, OP_IMAD_R, p->regs[1], idx64->regs[1], str64->regs[0], p->regs[1], 0, PIPE_GEN);
        if (strcmp(str_v->vtype, "u64") == 0 || strcmp(str_v->vtype, "i32") == 0) { emit_r3(kc, OP_IMAD_R, p->regs[1], idx64->regs[0], str64->regs[1], p->regs[1], 0, PIPE_GEN); } }
    return p; }
static Val *eval_bin_u64(KernelCompiler *kc, const char *op, Val *lhs, const Skl2Expr *rhs_e, Val *rhs_eval, int has_rc, const Skl2MetaVal *rc, uint32_t lut, Val *hint) {
    lhs = as_u64(kc, lhs); Val *d = dst_for(kc, "u64", hint, 0, 0);
    if (strcmp(op, "+") == 0 || strcmp(op, "-") == 0) {
        if (has_rc && rc->ival == 0) return lhs;
        Val *rhs = has_rc ? const_u64(kc, rc->ival) : as_u64(kc, rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL));
        if (strcmp(rhs->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed u64 and f32 with operator '%s'", op);
        emit_iadd64(kc, d, lhs, rhs, strcmp(op, "-") == 0 ? 2 : 0); return d; }
    if (strcmp(op, "*") == 0) {
        Val *rhs = has_rc ? NULL : (rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL));
        if (rhs != NULL && strcmp(rhs->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed u64 and f32 with operator '*'");
        return emit_mul_u64(kc, lhs, rhs, has_rc, has_rc ? rc->ival : 0, d); }
    if (lut != 0u) {
        if (has_rc) {
            emit_lop3_i(kc, d->regs[0], lhs->regs[0], (uint32_t)((uint64_t)rc->ival & 0xFFFFFFFFu), lut, PIPE_GEN);
            emit_lop3_i(kc, d->regs[1], lhs->regs[1], (uint32_t)(((uint64_t)rc->ival >> 32u) & 0xFFFFFFFFu), lut, PIPE_GEN);
        } else {
            Val *rhs = as_u64(kc, rhs_eval != NULL ? rhs_eval : eval_expr(kc, rhs_e, NULL));
            if (strcmp(rhs->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed u64 and f32 with operator '%s'", op);
            for (int i = 0; i < 2; ++i) emit_lop3_r(kc, d->regs[i], lhs->regs[i], rhs->regs[i], ISA_RZ, lut); }
        return d; }
    if ((strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) && has_rc) {
        if (rc->ival < 0 || rc->ival >= 64) skl2_fail(kc->err, "E_SHIFT_RANGE", kc->file, kc->cur_line, "u64 shift count %" PRId64 " out of range 0..63", rc->ival);
        return emit_u64_shift_const(kc, lhs, rc->ival, d, strcmp(op, "<<") == 0); }
    if (strcmp(op, "/") == 0) skl2_fail(kc->err, "E_INT_DIV", kc->file, kc->cur_line, "runtime integer division is not supported on u64");
    skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported u64 op '%s'", op);
    return NULL;
}
static uint32_t eval_u32_int(KernelCompiler *kc, const Skl2Expr *e, const char *what) {
    Val *v = eval_expr(kc, e, NULL); require_nregs(kc, v, 1u, what);
    if (strcmp(v->vtype, "f32") == 0) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "%s expects 32-bit integer operand, got f32", what); }
    return v->regs[0]; }
static uint32_t eval_f32_arg(KernelCompiler *kc, const Skl2Expr *e, const char *what) {
    Val *v = eval_expr(kc, e, NULL); require_nregs(kc, v, 1u, what);
    if (strcmp(v->vtype, "f32") != 0) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "%s expects f32 operand, got %s", what, v->vtype); }
    return v->regs[0]; }
static int expr_u32_exact(KernelCompiler *kc, const Skl2Expr *e) {
    Skl2MetaVal mv;
    if (e == NULL) return 0;
    if (try_val_num(kc, e, &mv)) return mv.kind == META_INT && !is_wide_int(&mv) && (mv.explicit_u || mv.ival >= 0);
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval); if (v != NULL) return v->nregs == 1u && strcmp(v->vtype, "u32") == 0;
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval); return ps != NULL && strcmp(ps->vtype, "u32") == 0; }
    if (e->kind == EXPR_CALL) {
        static const char *const kU32[] = { "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "ntid_x", "ntid_y", "grid_x", "grid_y", "warp_id", "u64_lo", "u64_hi", "ctz", "popc", "brev", "bswap32", "f32_as_u32" };
        return str_in(e->sval, kU32, sizeof(kU32) / sizeof(kU32[0])); }
    if (e->kind == EXPR_BIN && (strcmp(e->op, "+") == 0 || strcmp(e->op, "-") == 0 || strcmp(e->op, "*") == 0 || strcmp(e->op, "<<") == 0 || strcmp(e->op, ">>") == 0 || bit_lut(e->op) != 0u))
        return expr_u32_exact(kc, e->a) && expr_u32_exact(kc, e->b);
    return 0; }
static int unpack_mul_wide(KernelCompiler *kc, const Skl2Expr *e, const Skl2Expr **o0, const Skl2Expr **o1) {
    Skl2MetaVal mv;
    if (e == NULL || try_val_num(kc, e, &mv)) return 0;
    if (e->kind == EXPR_CALL && strcmp(e->sval, "mul_wide_u32") == 0 && e->arg_count == 2u) { *o0 = e->args[0]; *o1 = e->args[1]; return 1; }
    if (e->kind == EXPR_BIN && strcmp(e->op, "*") == 0) {
        const Skl2Expr *l = e->a, *r = e->b;
        int lu = l->kind == EXPR_CALL && strcmp(l->sval, "u32_to_u64") == 0 && l->arg_count == 1u && expr_u32_exact(kc, l->args[0]);
        int ru = r->kind == EXPR_CALL && strcmp(r->sval, "u32_to_u64") == 0 && r->arg_count == 1u && expr_u32_exact(kc, r->args[0]);
        if (lu && (ru || expr_u32_exact(kc, r))) { *o0 = l->args[0]; *o1 = ru ? r->args[0] : r; return 1; }
        if (ru && expr_u32_exact(kc, l)) { *o0 = l; *o1 = r->args[0]; return 1; } }
    return 0; }
static int expr_known_u64(KernelCompiler *kc, const Skl2Expr *e) {
    const Skl2Expr *t0, *t1; Skl2MetaVal mv;
    if (e == NULL) return 0;
    if (unpack_mul_wide(kc, e, &t0, &t1)) return 1;
    if (try_val_num(kc, e, &mv)) return mv.kind == META_INT && mv.is_u64;
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval); if (v != NULL) return strcmp(v->vtype, "u64") == 0;
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval); return ps != NULL && strcmp(ps->vtype, "u64") == 0; }
    if (e->kind == EXPR_CALL) return strcmp(e->sval, "u32_to_u64") == 0 || strcmp(e->sval, "u64_pack") == 0 || strcmp(e->sval, "ptr_add") == 0;
    if (e->kind == EXPR_BIN && (strcmp(e->op, "+") == 0 || strcmp(e->op, "-") == 0 || strcmp(e->op, "*") == 0))
        return (expr_known_u64(kc, e->a) && (expr_known_u64(kc, e->b) || expr_u32_exact(kc, e->b))) || (expr_known_u64(kc, e->b) && expr_u32_exact(kc, e->a));
    if (e->kind == EXPR_BIN && strcmp(e->op, "<<") == 0) return expr_known_u64(kc, e->a) && expr_u32_exact(kc, e->b);
    return 0; }
static Val *try_eval_mul_wide_pair(KernelCompiler *kc, const Skl2Expr *e0, const Skl2Expr *e1, uint64_t sc, const Val *acc, Val *hint) {
    Skl2MetaVal mc; int has_mc = try_val_int(kc, e1, &mc);
    if (!has_mc && try_val_int(kc, e0, &mc)) { const Skl2Expr *t = e0; e0 = e1; e1 = t; has_mc = 1; }
    if (has_mc) {
        Skl2MetaVal c0;
        if (!is_u32_const(&mc) || (uint64_t)mc.ival > 0xFFFFFFFFull / sc || (try_val_int(kc, e0, &c0) && !is_u32_const(&c0))) { return NULL; }
        uint32_t ar = eval_u32_int(kc, e0, "mul_wide_u32"), imm = (uint32_t)((uint64_t)mc.ival * sc);
        if (imm == 0u || ar == ISA_RZ) { return acc != NULL ? (Val *)acc : const_u64(kc, 0); }
        Val *d = dst_for(kc, "u64", hint, 0, 0); emit_imad_wide(kc, d, ar, imm, 1, acc); return d; }
    if (!has_mc) {
        uint64_t m0 = expr_max_u32(kc, e0), m1 = expr_max_u32(kc, e1);
        if (sc == 1ull || m0 <= 0xFFFFFFFFull / sc || m1 <= 0xFFFFFFFFull / sc) {
            uint32_t ar = eval_u32_int(kc, e0, "mul_wide_u32"), br = eval_u32_int(kc, e1, "mul_wide_u32");
            if (sc > 1ull) { uint32_t sr = tmp_r(kc, "u32"); if (m0 <= 0xFFFFFFFFull / sc) { emit_mul_u32_const(kc, sr, ar, (uint32_t)sc); ar = sr; } else { emit_mul_u32_const(kc, sr, br, (uint32_t)sc); br = sr; } }
            Val *d = dst_for(kc, "u64", hint, 0, 0); emit_imad_wide(kc, d, ar, br, 0, acc); return d; }
        if (sc == 2ull) {
            uint32_t ar = eval_u32_int(kc, e0, "mul_wide_u32"), br = eval_u32_int(kc, e1, "mul_wide_u32");
            Val *d = (hint != NULL && strcmp(hint->vtype, "u64") == 0 && hint->regs[0] != ar && hint->regs[1] != ar && hint->regs[0] != br && hint->regs[1] != br) ? hint : alloc_val_war(kc, "u64", 1);
            emit_imad_wide(kc, d, ar, br, 0, acc); emit_imad_wide(kc, d, ar, br, 0, d); return d; } }
    return NULL; }
static Val *eval_bin(KernelCompiler *kc, const char *op, const Skl2Expr *lhs_e, const Skl2Expr *rhs_e, Val *hint) {
    if (cmp_op_code(op) != 0u) { Val *d = dst_for(kc, "u32", hint, 0, 1); uint32_t pred = eval_cmp_expr(kc, lhs_e, rhs_e, op, 1u + (kc->ifconv_pred++ % 6u)); emit_sel_i(kc, d->regs[0], ISA_RZ, 1u, pred, 1); return d; }
    if (strcmp(op, "&&") == 0 || strcmp(op, "||") == 0) {
        int is_and = strcmp(op, "&&") == 0; Val *d = dst_for(kc, "u32", hint, 0, 1);
        if (expr_has_load(kc, rhs_e)) {
            const char *lbl_short = new_label(kc, "SC_VAL_SHORT"), *lbl_end = new_label(kc, "SC_VAL_END"), *lbl_reconv = NULL; uint32_t bar = 0u;
            int rwu = expr_is_warp_uniform(kc, lhs_e), wu = rwu || kc->single_lane_depth > 0u, wd = expr_is_warp_divergent_id(kc, lhs_e);
            if (!wu) begin_bssy(kc, lbl_end, &bar, &lbl_reconv);
            emit_branch_cond(kc, lhs_e, lbl_short, !is_and); kc->div_depth += !rwu; kc->wdiv_depth += wd;
            push_temps(kc); emit_sel_i(kc, d->regs[0], ISA_RZ, 1u, eval_cond(kc, rhs_e, 1u), 1); pop_temps(kc, d);
            kc->wdiv_depth -= wd; kc->div_depth -= !rwu;
            emit_bra(kc, lbl_end, ISA_PT, 0); emit_label(kc, lbl_short); emit_mov_i(kc, d->regs[0], is_and ? 0u : 1u);
            if (!wu) end_bssy(kc, lbl_end, bar, lbl_reconv); else emit_label(kc, lbl_end);
            return d; }
        emit_cond_sel(kc, &(Skl2Expr){.kind = EXPR_BIN, .op = op, .a = (Skl2Expr *)lhs_e, .b = (Skl2Expr *)rhs_e}, d->regs, 1u, 1, NULL, 1u, 1, NULL, 0u); return d; }
    uint32_t lut = bit_lut(op); Skl2MetaVal lc, rc; int has_lc = try_val_num(kc, lhs_e, &lc), has_rc = try_val_num(kc, rhs_e, &rc); const Skl2Expr *mw0 = NULL, *mw1 = NULL;
    if (strcmp(op, "*") == 0 && unpack_mul_wide(kc, &(Skl2Expr){.kind = EXPR_BIN, .op = "*", .a = (Skl2Expr *)lhs_e, .b = (Skl2Expr *)rhs_e}, &mw0, &mw1)) { Val *mw = try_eval_mul_wide_pair(kc, mw0, mw1, 1ull, NULL, hint); if (mw != NULL) return mw; }
    if (strcmp(op, "+") == 0 && (unpack_mul_wide(kc, lhs_e, &mw0, &mw1) || unpack_mul_wide(kc, rhs_e, &mw0, &mw1))) {
        int lm = unpack_mul_wide(kc, lhs_e, &mw0, &mw1), hoc = lm ? has_rc : has_lc; const Skl2Expr *oe = lm ? rhs_e : lhs_e; const Skl2MetaVal *oc = lm ? &rc : &lc;
        if (!lm) (void)unpack_mul_wide(kc, rhs_e, &mw0, &mw1);
        if (hoc) { check_f32_const_mix(kc, "u64", oc, "+"); Val *mw = try_eval_mul_wide_pair(kc, mw0, mw1, 1ull, oc->ival == 0 ? NULL : const_u64(kc, oc->ival), hint); if (mw != NULL) return mw; }
        else { Val *ov = eval_expr(kc, oe, NULL); if (strcmp(ov->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed u64 and f32 with operator '+'"); Val *mw = try_eval_mul_wide_pair(kc, mw0, mw1, 1ull, as_u64(kc, ov), hint); if (mw != NULL) return mw; } }
    Val *lhs = NULL, *rhs_eval = NULL;
    if (has_lc && !has_rc) {
        rhs_eval = eval_expr(kc, rhs_e, NULL);
        check_f32_const_mix(kc, rhs_eval->vtype, &lc, op);
        if (strcmp(rhs_eval->vtype, "f32") == 0) {
            if (strcmp(op, "+") == 0 || strcmp(op, "*") == 0) return eval_bin_f32(kc, op, rhs_eval, lhs_e, NULL, 1, &lc, hint);
            if (strcmp(op, "-") == 0 && isa_f32_bits(lc.fval) == 0u) {
                Val *d = dst_for(kc, "f32", hint, 0, 0);
                emit_r2(kc, OP_FADD_R, d->regs[0], ISA_RZ, rhs_eval->regs[0], 2, PIPE_FP32); return d; }
        } else if (strcmp(rhs_eval->vtype, "u64") != 0 && !is_wide_int(&lc)) {
            if (strcmp(op, "+") == 0 || strcmp(op, "*") == 0 || lut != 0u) { lhs = rhs_eval; rhs_eval = NULL; rc = lc; has_rc = 1; }
            else if (strcmp(op, "-") == 0) {
                Val *d = dst_for(kc, (strcmp(rhs_eval->vtype, "i32") == 0 || is_i32_expr(kc, lhs_e)) ? "i32" : "u32", hint, 0, 1);
                uint32_t imm = (uint32_t)((uint64_t)lc.ival & 0xFFFFFFFFu);
                if (imm == 0u) emit_r3(kc, OP_IADD3_R, d->regs[0], ISA_RZ, rhs_eval->regs[0], ISA_RZ, 2, PIPE_GEN);
                else emit_iadd3_i(kc, d->regs[0], rhs_eval->regs[0], imm, ISA_RZ, 1);
                return d; }
        } else if (strcmp(op, "+") == 0 || strcmp(op, "*") == 0 || lut != 0u) { lhs = rhs_eval; rhs_eval = NULL; rc = lc; has_rc = 1; } }
    if (lhs == NULL) lhs = eval_expr(kc, lhs_e, NULL);
    if (strcmp(lhs->vtype, "f32") == 0) return eval_bin_f32(kc, op, lhs, rhs_e, rhs_eval, has_rc, &rc, hint);
    if (has_rc) check_f32_const_mix(kc, lhs->vtype, &rc, op);
    int rc64 = has_rc && is_wide_int(&rc);
    if (strcmp(lhs->vtype, "u64") != 0 && !has_rc && rhs_eval == NULL) {
        rhs_eval = eval_expr(kc, rhs_e, NULL);
        if (strcmp(rhs_eval->vtype, "f32") == 0) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mixed %s and f32 with operator '%s'", lhs->vtype, op); }
    if (strcmp(lhs->vtype, "u64") == 0 || rc64 || (rhs_eval != NULL && strcmp(rhs_eval->vtype, "u64") == 0))
        return eval_bin_u64(kc, op, lhs, rhs_e, rhs_eval, has_rc, &rc, lut, hint);
    int is_sh = strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0;
    const char *res_t = (strcmp(lhs->vtype, "i32") == 0 || (!is_sh && ((rhs_eval != NULL && strcmp(rhs_eval->vtype, "i32") == 0) || is_i32_expr(kc, lhs_e) || is_i32_expr(kc, rhs_e)))) ? "i32" : "u32";
    if (has_rc) {
        uint32_t imm = (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu);
        if (((strcmp(op, "+") == 0 || strcmp(op, "-") == 0 || strcmp(op, "|") == 0 || strcmp(op, "^") == 0) && imm == 0u) ||
            (strcmp(op, "*") == 0 && imm == 1u) || (strcmp(op, "&") == 0 && imm == 0xFFFFFFFFu)) { return retype_val(kc, lhs, res_t); }
        if ((strcmp(op, "*") == 0 || strcmp(op, "&") == 0) && imm == 0u) {
            if (hint == NULL) return make_typed_rz(kc, res_t);
            Val *d = dst_for(kc, res_t, hint, 0, 1); emit_mov_i(kc, d->regs[0], 0u); return d; }
        if (strcmp(op, "|") == 0 && imm == 0xFFFFFFFFu) {
            Val *d = dst_for(kc, res_t, hint, 0, 1); emit_mov_i(kc, d->regs[0], 0xFFFFFFFFu); return d; } }
    Val *d = dst_for(kc, res_t, hint, 0, 1);
    if (strcmp(op, "+") == 0 || strcmp(op, "-") == 0 || strcmp(op, "*") == 0) {
        if (has_rc) {
            uint32_t imm = (uint32_t)((uint64_t)(strcmp(op, "-") == 0 ? -rc.ival : rc.ival) & 0xFFFFFFFFu);
            if (strcmp(op, "*") == 0) emit_mul_u32_const(kc, d->regs[0], lhs->regs[0], imm);
            else emit_ri(kc, OP_IADD3_I, d->regs[0], lhs->regs[0], imm, ISA_RZ);
        } else emit_r3(kc, strcmp(op, "*") == 0 ? OP_IMAD_R : OP_IADD3_R, d->regs[0], lhs->regs[0], rhs_eval->regs[0], ISA_RZ, strcmp(op, "-") == 0 ? 2 : 0, PIPE_GEN);
        return d; }
    if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) {
        int is_shl = strcmp(op, "<<") == 0, sgn = !is_shl && strcmp(lhs->vtype, "i32") == 0;
        if (has_rc) {
            if (rc.ival < 0 || rc.ival >= 32) { skl2_fail(kc->err, "E_SHIFT_RANGE", kc->file, kc->cur_line, "32-bit shift count %" PRId64 " out of range 0..31", rc.ival); }
            if (rc.ival == 0) { return retype_val(kc, lhs, res_t); }
            if (is_shl) emit_ri(kc, OP_SHF_L_I, d->regs[0], lhs->regs[0], (uint32_t)rc.ival, ISA_RZ);
            else emit_shf_r_i(kc, d->regs[0], (uint32_t)rc.ival, lhs->regs[0], sgn);
            return d; }
        if (is_shl) emit_r3(kc, OP_SHF_L_R, d->regs[0], lhs->regs[0], rhs_eval->regs[0], ISA_RZ, 0, PIPE_GEN);
        else emit_r2(kc, OP_SHF_R_R, d->regs[0], rhs_eval->regs[0], lhs->regs[0], sgn, PIPE_GEN);
        return d; }
    if (lut != 0u) {
        if (has_rc) emit_lop3_i(kc, d->regs[0], lhs->regs[0], (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu), lut, PIPE_GEN);
        else emit_lop3_r(kc, d->regs[0], lhs->regs[0], rhs_eval->regs[0], ISA_RZ, lut);
        return d; }
    if (strcmp(op, "/") == 0) skl2_fail(kc->err, "E_INT_DIV", kc->file, kc->cur_line, "runtime integer division is not supported; use bit shifts or f32");
    skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported integer op '%s'", op);
    return NULL;
}
static void emit_fma_into(KernelCompiler *kc, Skl2Expr *const *args, Val *dst, int allow_zero_c) {
    int prev_cs = kc->ctx_sgn; kc->ctx_sgn = -1;
    const Skl2Expr *ea = args[0], *eb = args[1]; Skl2MetaVal ac, bc, cc; int has_bc = try_val_num(kc, eb, &bc);
    if (!has_bc && try_val_num(kc, ea, &ac)) { const Skl2Expr *t = ea; ea = eb; eb = t; bc = ac; has_bc = 1; }
    Val *a = eval_expr(kc, ea, NULL);
    if (allow_zero_c && try_val_num(kc, args[2], &cc) && isa_f32_bits(cc.kind == META_FLOAT ? cc.fval : (double)cc.ival) == 0u) {
        if (has_bc) { emit_fp_i(kc, OP_FMUL_I, dst->regs[0], a->regs[0], bc.kind == META_FLOAT ? bc.fval : (double)bc.ival, ISA_RZ, 0, PIPE_FP32); }
        else { emit_r2(kc, OP_FMUL_R, dst->regs[0], a->regs[0], eval_expr(kc, eb, NULL)->regs[0], 0, PIPE_FP32); }
        kc->ctx_sgn = prev_cs; return; }
    Val *c = eval_expr(kc, args[2], NULL);
    if (has_bc) { emit_fp_i(kc, OP_FFMA_I, dst->regs[0], a->regs[0], bc.kind == META_FLOAT ? bc.fval : (double)bc.ival, c->regs[0], 0, PIPE_FP32); }
    else { emit_r3(kc, OP_FFMA_R, dst->regs[0], a->regs[0], eval_expr(kc, eb, NULL)->regs[0], c->regs[0], 0, PIPE_FP32); }
    kc->ctx_sgn = prev_cs; }
static Val *eval_ptr_add_const(KernelCompiler *kc, Val *base, uint64_t ubo, Val *hint) {
    if (ubo == 0ull) return base;
    Val *d = (hint != NULL && strcmp(hint->vtype, "u64") == 0) ? hint : alloc_val_war(kc, "u64", 1);
    if (ubo > 0xFFFFFFFFull) { emit_iadd64(kc, d, base, const_u64(kc, (int64_t)ubo), 0); return d; }
    uint32_t tmp = tmp_r(kc, "u32"); emit_mov_i(kc, tmp, 1u); emit_imad_wide(kc, d, tmp, (uint32_t)ubo, 1, base); return d; }
static Val *eval_ptr_add_idx(KernelCompiler *kc, Val *base, const Skl2Expr *idx_e, const Skl2Expr *str_e, int has_sc, const Skl2MetaVal *sc, Val *hint) {
    Skl2MetaVal ic; int has_ic = try_val_int(kc, idx_e, &ic);
    if (has_ic && has_sc) return eval_ptr_add_const(kc, base, (uint64_t)ic.ival * (uint64_t)sc->ival, hint);
    if (has_sc && sc->ival == 0) return base;
    if (has_sc && !sc->is_u64 && sc->ival > 0) {
        const Skl2Expr *mw0 = NULL, *mw1 = NULL; Skl2MetaVal shc;
        if (idx_e->kind == EXPR_BIN && strcmp(idx_e->op, "<<") == 0 && try_val_int(kc, idx_e->b, &shc) && !shc.is_u64 && shc.ival >= 0 && shc.ival < 31 &&
            (uint64_t)sc->ival <= (0x7FFFFFFFull >> (uint32_t)shc.ival) && expr_known_u64(kc, idx_e->a)) {
            Skl2MetaVal nsc = *sc; nsc.ival = (int64_t)((uint64_t)sc->ival << (uint32_t)shc.ival);
            return eval_ptr_add_idx(kc, base, idx_e->a, str_e, 1, &nsc, hint); }
        if (unpack_mul_wide(kc, idx_e, &mw0, &mw1)) { Val *r = try_eval_mul_wide_pair(kc, mw0, mw1, (uint64_t)sc->ival, base, hint); if (r != NULL) return r; }
        if (idx_e->kind == EXPR_BIN && strcmp(idx_e->op, "+") == 0 && (unpack_mul_wide(kc, idx_e->a, &mw0, &mw1) || unpack_mul_wide(kc, idx_e->b, &mw0, &mw1))) {
            int lm = unpack_mul_wide(kc, idx_e->a, &mw0, &mw1); const Skl2Expr *mw = lm ? idx_e->a : idx_e->b, *oe = lm ? idx_e->b : idx_e->a; Skl2MetaVal oc;
            if (!lm) (void)unpack_mul_wide(kc, idx_e->b, &mw0, &mw1);
            if (try_val_int(kc, oe, &oc)) { Val *b1 = try_eval_mul_wide_pair(kc, mw0, mw1, (uint64_t)sc->ival, base, NULL); if (b1 != NULL) return eval_ptr_add_const(kc, b1, (uint64_t)oc.ival * (uint64_t)sc->ival, hint); }
            else { Val *b1 = eval_ptr_add_idx(kc, base, oe, str_e, 1, sc, NULL), *r = try_eval_mul_wide_pair(kc, mw0, mw1, (uint64_t)sc->ival, b1, hint); return r != NULL ? r : eval_ptr_add_idx(kc, b1, mw, str_e, 1, sc, hint); } } }
    Val *idx_v = NULL;
    if (idx_e->kind == EXPR_CALL && strcmp(idx_e->sval, "u32_to_u64") == 0 && idx_e->arg_count == 1u) {
        Val *inner = eval_expr(kc, idx_e->args[0], NULL);
        idx_v = (inner->nregs == 1u && strcmp(inner->vtype, "i32") != 0 && strcmp(inner->vtype, "f32") != 0) ? inner : as_u64(kc, inner);
    } else idx_v = eval_expr(kc, idx_e, NULL);
    Val *str_v = has_sc ? NULL : eval_expr(kc, str_e, NULL);
    if (strcmp(idx_v->vtype, "f32") == 0 || (str_v != NULL && strcmp(str_v->vtype, "f32") == 0)) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "ptr_add expects integer index and stride");
    Val *d = (hint != NULL && strcmp(hint->vtype, "u64") == 0) ? hint : alloc_val_war(kc, "u64", 1);
    int str_c_wide = has_sc && (sc->is_u64 || sc->ival < 0 || sc->ival > 0xFFFFFFFFll);
    int idx_signed = strcmp(idx_v->vtype, "i32") == 0, str_signed = str_v != NULL && strcmp(str_v->vtype, "i32") == 0;
    if (strcmp(idx_v->vtype, "u64") == 0 || idx_signed || (str_v != NULL && (strcmp(str_v->vtype, "u64") == 0 || str_signed)) || str_c_wide) {
        if (has_sc && !sc->is_u64 && sc->ival == 2) {
            Val *i64 = as_u64(kc, idx_v), *t = d->regs[0] != i64->regs[0] ? d : alloc_val_war(kc, "u64", 1);
            emit_iadd64(kc, t, base, i64, 0); emit_iadd64(kc, d, t, i64, 0); return d; }
        emit_iadd64(kc, d, base, emit_mul_u64(kc, as_u64(kc, idx_v), str_v, has_sc, has_sc ? sc->ival : 0, NULL), 0); return d; }
    emit_imad_wide(kc, d, idx_v->regs[0], has_sc ? (uint32_t)sc->ival : str_v->regs[0], has_sc, base); return d; }
static Val *eval_ptr_add(KernelCompiler *kc, Skl2Expr *const *args, Val *hint) {
    Skl2MetaVal sc; int has_sc = try_val_int(kc, args[2], &sc);
    return eval_ptr_add_idx(kc, as_u64(kc, eval_expr(kc, args[0], NULL)), args[1], args[2], has_sc, &sc, hint); }
static Val *eval_fp_cvt(KernelCompiler *kc, const char *name, Skl2Expr *const *args, Val *hint) {
    if (strcmp(name, "cvt_e2m1x2_f32x2") == 0) {
        uint32_t br = eval_u32_int(kc, args[0], name), h = tmp_r(kc, "u32"); Val *d = dst_for(kc, "f32x2", hint, 0, 0);
        emit_r1(kc, OP_F2FP_E2M1_UNPACK, h, br, 0, 0, PIPE_GEN); emit_r1(kc, OP_HADD2_F32_HALF, d->regs[0], h, 0, 0, PIPE_FP32);
        emit_r1(kc, OP_HADD2_F32_HALF, d->regs[1], h, 1, 0, PIPE_FP32); return d; }
    if (strcmp(name, "cvt_e2m1x4_f32x4") == 0) {
        uint32_t wr = eval_u32_int(kc, args[0], name), sh = (uint32_t)const_int_range(kc, args[1], 0, 16, "cvt_e2m1x4_f32x4 shift");
        Val *d = dst_for(kc, "f32x4", hint, 0, 0); uint32_t h0 = tmp_r(kc, "u32"), h1 = tmp_r(kc, "u32"), b0 = sh ? tmp_r(kc, "u32") : wr, b1 = tmp_r(kc, "u32");
        if (sh) emit_shf_r_i(kc, b0, sh, wr, 0);
        emit_shf_r_i(kc, b1, sh + 8u, wr, 0); emit_r1(kc, OP_F2FP_E2M1_UNPACK, h0, b0, 0, 0, PIPE_GEN);
        emit_r1(kc, OP_F2FP_E2M1_UNPACK, h1, b1, 0, 0, PIPE_GEN); emit_hadd2_quad(kc, d, h0, h1); return d; }
    if (strcmp(name, "cvt_e4m3x4_f32x4") == 0) {
        uint32_t wr = eval_u32_int(kc, args[0], name), h0 = tmp_r(kc, "u32"), h1 = tmp_r(kc, "u32"); Val *d = dst_for(kc, "f32x4", hint, 0, 0);
        emit_r1(kc, OP_F2FP_E4M3_UNPACK, h0, wr, 0, 0, PIPE_GEN); emit_r1(kc, OP_F2FP_E4M3_UNPACK, h1, wr, 1, 0, PIPE_GEN); emit_hadd2_quad(kc, d, h0, h1); return d; }
    if (strcmp(name, "cvt_e4m3x2_bf16x2") == 0 || strcmp(name, "cvt_e4m3x4_bf16x4") == 0) {
        uint32_t wr = eval_u32_int(kc, args[0], name); int is4 = name[9] == '4';
        uint32_t s0 = is4 ? 0x1404u : (uint32_t)const_int_range(kc, args[1], 0, 0xFFFF, "cvt_e4m3x2_bf16x2 sel");
        Val *d = dst_for(kc, is4 ? "u32x2" : "u32", hint, is4 ? 0 : 1, 0);
        for (int i = 0; i < (is4 ? 2 : 1); ++i) {
            uint32_t p = tmp_r(kc, "u32"), sh = tmp_r(kc, "u32"), b = tmp_r(kc, "u32"), t = tmp_r(kc, "u32");
            emit_ri(kc, OP_PRMT_I, p, wr, i == 0 ? s0 : 0x3424u, ISA_RZ); emit_shf_r_i(kc, sh, 4u, p, 0); emit_lop3_i(kc, b, sh, 0x07F007F0u, 0xC0u, PIPE_GEN);
            emit_ri(kc, OP_IADD3_I, t, b, 0x00100010u, ISA_RZ); emit_lop3_i(kc, t, t, 0x08000800u, 0xC0u, PIPE_GEN);
            emit_lop3_ic(kc, b, b, 0x80008000u, p, 0xF8u); emit_ri(kc, OP_IMAD_I, b, t, 15u, b); emit_r1(kc, OP_HMUL2_BF16_I, d->regs[i], b, 0, 0, PIPE_FP32)->imm = 0x7B807B80u; }
        return d; }
    if (strcmp(name, "hmul2_bf16") == 0) {
        uint32_t a = eval_u32_int(kc, args[0], name); Skl2MetaVal mv; Val *d = dst_for(kc, "u32", hint, 1, 0);
        if (try_val_int(kc, args[1], &mv) && !mv.is_u64) emit_r1(kc, OP_HMUL2_BF16_I, d->regs[0], a, 0, 0, PIPE_FP32)->imm = (uint32_t)mv.ival;
        else emit_r2(kc, OP_HMUL2_BF16_R, d->regs[0], a, eval_u32_int(kc, args[1], name), 0, PIPE_FP32);
        return d; }
    if (strcmp(name, "e4m3_to_f32") == 0) {
        uint32_t br = eval_u32_int(kc, args[0], name), sign = tmp_r(kc, "u32"), absb = tmp_r(kc, "u32"), exp = tmp_r(kc, "u32"), mant = tmp_r(kc, "u32"), sub_s = tmp_r(kc, "f32");
        uint32_t p0 = 1u + (kc->ifconv_pred++ % 6u), p1 = 1u + (kc->ifconv_pred++ % 6u); Val *d = dst_for(kc, "f32", hint, 0, 0);
        emit_lop3_i(kc, sign, br, 0x80u, 0xC0u, PIPE_GEN); emit_ri(kc, OP_SHF_L_I, sign, sign, 24u, ISA_RZ);
        emit_lop3_i(kc, absb, br, 0x7Fu, 0xC0u, PIPE_GEN); emit_shf_r_i(kc, exp, 3u, absb, 0); emit_lop3_i(kc, mant, absb, 0x07u, 0xC0u, PIPE_GEN);
        emit_r1(kc, OP_I2FP_U32, sub_s, mant, 0, 0, PIPE_GEN); emit_fp_i(kc, OP_FMUL_I, sub_s, sub_s, 1.0 / 512.0, ISA_RZ, 0, PIPE_FP32);
        emit_isetp_i(kc, p0, exp, 0u, ISA_CMP_NE, 1, 5u); emit_ri(kc, OP_IADD3_I, exp, exp, 120u, ISA_RZ); emit_ri(kc, OP_SHF_L_I, exp, exp, 23u, ISA_RZ);
        emit_ri(kc, OP_SHF_L_I, mant, mant, 20u, ISA_RZ); emit_lop3_r(kc, exp, exp, mant, ISA_RZ, 0xFCu); emit_sel_r(kc, exp, exp, sub_s, p0);
        emit_isetp_i(kc, p1, absb, 0x7Fu, ISA_CMP_EQ, 1, 5u); emit_sel_i(kc, exp, exp, 0x7FC00000u, p1, 1); emit_lop3_r(kc, d->regs[0], exp, sign, ISA_RZ, 0xFCu); return d; }
    if (strcmp(name, "ue4m3_to_f32") == 0) {
        uint32_t br = eval_u32_int(kc, args[0], name), exp = tmp_r(kc, "u32"), mant = tmp_r(kc, "u32"), e_adj = tmp_r(kc, "u32"), e_sh = tmp_r(kc, "u32");
        uint32_t m_sh = tmp_r(kc, "u32"), norm = tmp_r(kc, "u32"), sub_f = tmp_r(kc, "f32"), sub_s = tmp_r(kc, "f32"), p0 = 1u + (kc->ifconv_pred++ % 6u); Val *d = dst_for(kc, "f32", hint, 0, 0);
        emit_shf_r_i(kc, exp, 3u, br, 0); emit_lop3_i(kc, exp, exp, 0x0Fu, 0xC0u, PIPE_GEN); emit_lop3_i(kc, mant, br, 0x07u, 0xC0u, PIPE_GEN);
        emit_ri(kc, OP_IADD3_I, e_adj, exp, 120u, ISA_RZ); emit_ri(kc, OP_SHF_L_I, e_sh, e_adj, 23u, ISA_RZ); emit_ri(kc, OP_SHF_L_I, m_sh, mant, 20u, ISA_RZ);
        emit_lop3_r(kc, norm, e_sh, m_sh, ISA_RZ, 0xFCu); emit_r1(kc, OP_I2FP_U32, sub_f, mant, 0, 0, PIPE_GEN); emit_fp_i(kc, OP_FMUL_I, sub_s, sub_f, 1.0 / 512.0, ISA_RZ, 0, PIPE_FP32);
        emit_isetp_i(kc, p0, exp, 0u, ISA_CMP_NE, 1, 5u); emit_sel_r(kc, d->regs[0], norm, sub_s, p0); return d; }
    if (strcmp(name, "ue8m0_to_f32") == 0) {
        uint32_t br = eval_u32_int(kc, args[0], name), eb = tmp_r(kc, "u32"), sh = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32");
        uint32_t p0 = 1u + (kc->ifconv_pred++ % 6u), p1 = 1u + (kc->ifconv_pred++ % 6u); Val *d = dst_for(kc, "f32", hint, 0, 0);
        emit_lop3_i(kc, eb, br, 0xFFu, 0xC0u, PIPE_GEN); emit_ri(kc, OP_SHF_L_I, sh, eb, 23u, ISA_RZ);
        emit_isetp_i(kc, p0, eb, 0u, ISA_CMP_EQ, 1, 5u); emit_sel_i(kc, t1, sh, 0x00400000u, p0, 1);
        emit_isetp_i(kc, p1, eb, 255u, ISA_CMP_EQ, 1, 5u); emit_sel_i(kc, d->regs[0], t1, 0u, p1, 1); return d; }
    if (strcmp(name, "pow2_ceil_e8m0_bits") == 0) {
        uint32_t am = eval_f32_arg(kc, args[0], name), sc = tmp_r(kc, "f32"), b_add = tmp_r(kc, "u32"), exp = tmp_r(kc, "u32"), cl = tmp_r(kc, "u32");
        uint32_t p0 = 1u + (kc->ifconv_pred++ % 6u), p1 = 1u + (kc->ifconv_pred++ % 6u);
        Val *d = dst_for(kc, "u32", hint, 1, 0); emit_fp_i(kc, OP_FMUL_I, sc, am, 1.0 / 448.0, ISA_RZ, 0, PIPE_FP32);
        emit_ri(kc, OP_IADD3_I, b_add, sc, 0x007FFFFFu, ISA_RZ); emit_shf_r_i(kc, exp, 23u, b_add, 0);
        emit_isetp_i(kc, p0, exp, 254u, ISA_CMP_GT, 1, 5u); emit_sel_i(kc, cl, exp, 254u, p0, 1);
        emit_fsetp_i(kc, p1, am, 0.0, ISA_CMP_GT, 5u); emit_sel_i(kc, d->regs[0], cl, 0u, p1, 0); return d; }
    return NULL; }
static Val *eval_shfl_reduce(KernelCompiler *kc, const char *name, Skl2Expr *const *args, Val *hint) {
    if (strcmp(name, "shfl_idx") == 0 || strcmp(name, "shfl_idx_u64") == 0) {
        int is64 = strcmp(name, "shfl_idx_u64") == 0; Val *v = eval_expr(kc, args[0], NULL); Skl2MetaVal lc;
        if (is64) v = as_u64(kc, v);
        int is_zero = try_eval_int(kc, args[1], &lc) && lc.ival == 0;
        uint32_t lane = is_zero ? ISA_RZ : eval_expr(kc, args[1], NULL)->regs[0]; Val *d = dst_for(kc, is64 ? "u64" : v->vtype, hint, 0, 0);
        if (is64 && ((!is_zero && d->regs[0] == lane) || d->regs[0] == v->regs[1])) { d = alloc_val(kc, "u64", 1, NULL); }
        if (kc->div_depth == 0u && !(kc->warp_ret_div != 0u && kc->has_preexit)) { emit_bar_op(kc, OP_WARPSYNC_ALL, 0u, 0u, 0u)->flags = 1; }
        for (int i = 0; i < (is64 ? 2 : 1); ++i) { emit_shfl(kc, OP_SHFL_IDX, d->regs[i], v->regs[i], lane, !is_zero); }
        return d; }
    if (strcmp(name, "shfl_xor_u64") == 0) {
        Val *v = as_u64(kc, eval_expr(kc, args[0], NULL)), *d = dst_for(kc, "u64", hint, 0, 0);
        uint32_t mask = (uint32_t)const_int_range(kc, args[1], 0, 31, "shfl_xor_u64 mask");
        if (d->regs[0] == v->regs[1]) { d = alloc_val(kc, "u64", 1, NULL); }
        if (kc->div_depth == 0u && !(kc->warp_ret_div != 0u && kc->has_preexit)) { emit_bar_op(kc, OP_WARPSYNC_ALL, 0u, 0u, 0u)->flags = 1; }
        for (int i = 0; i < 2; ++i) emit_shfl(kc, OP_SHFL_BFLY, d->regs[i], v->regs[i], mask, 0);
        return d; }
    static const struct { const char *n; OpKind k; } kShfl[] = { {"shfl_xor", OP_SHFL_BFLY}, {"shfl_down", OP_SHFL_DOWN}, {"shfl_up", OP_SHFL_UP} };
    for (size_t i = 0u; i < 3u; ++i) if (strcmp(name, kShfl[i].n) == 0) {
        Val *v = eval_expr(kc, args[0], NULL), *d = dst_for(kc, v->vtype, hint, 0, 0);
        emit_shfl(kc, kShfl[i].k, d->regs[0], v->regs[0], (uint32_t)const_int_range(kc, args[1], 0, 31, "shfl lane arg"), 0); return d; }
    static const struct { const char *n; size_t start; int is_max; } kRed[] = {
        {"warp_sum", 0u, 0}, {"warp_max", 0u, 1}, {"oct_sum", 2u, 0}, {"oct_max", 2u, 1}, {"quad_max", 3u, 1}, {"quad_sum", 3u, 0} };
    for (size_t k = 0u; k < 6u; ++k) if (strcmp(name, kRed[k].n) == 0) {
        static const uint32_t kWM[5] = { 16u, 8u, 4u, 2u, 1u };
        Val *d = dst_for(kc, "f32", hint, 0, 0), *v = eval_expr(kc, args[0], d); uint32_t tmp = tmp_r(kc, "f32");
        if (d->regs[0] != v->regs[0]) emit_mov_r(kc, d->regs[0], v->regs[0]);
        for (size_t i = kRed[k].start; i < 5u; ++i) {
            emit_shfl(kc, OP_SHFL_BFLY, tmp, d->regs[0], kWM[i], 0);
            emit_r2(kc, kRed[k].is_max ? OP_FMNMX_R : OP_FADD_R, d->regs[0], d->regs[0], tmp, kRed[k].is_max ? 1 : 0, kRed[k].is_max ? PIPE_GEN : PIPE_FP32); }
        return d; }
    return NULL; }
static Val *eval_bar_intrinsic(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc) {
    if (strcmp(name, "pdl_release") == 0 || strcmp(name, "preexit") == 0) { kc->has_preexit = 1; return make_rz_val(kc); }
    if (strcmp(name, "prefetch_l2") == 0) {
        if (kc->sm_num == 120u && argc >= 1u) {
            int32_t off = 0; Skl2MetaVal bc;
            Val *ptr = eval_addr_offset(kc, args[0], 0, &off); require_nregs(kc, ptr, 2u, name); set_recent_ptr(kc, ptr);
            uint32_t bytes = (argc >= 2u && try_val_int(kc, args[1], &bc) && !bc.is_u64 && bc.ival > 0) ? (uint32_t)(bc.ival > 512 ? 512 : bc.ival) : 128u;
            uint32_t lines = (bytes + 127u) >> 7u;
            for (uint32_t ln = 0u; ln < lines; ++ln) {
                if ((int64_t)off + (int64_t)(ln * 128u) > 0x7FFFFFll) break;
                CodeOp *op = emit_op(kc, OP_LDG); op->a = ISA_RZ; op->b = ptr->regs[0]; op->c = kc->ur_desc;
                op->d = ISA_LDG_W_32; op->e = ISA_CACHE_EF; op->offset = off + (int32_t)(ln * 128u);
                op->var_lat = 1u; op->forced_wr = -1; op_add_gptr(op, ptr, kc->ur_desc); } }
        return make_rz_val(kc); }
    if (strcmp(name, "ldgdepbar") == 0) { emit_bar_op(kc, OP_LDGDEPBAR, 0u, 0u, 0u)->forced_wr = 0; return make_rz_val(kc); }
    if (strcmp(name, "depbar_le") == 0) { emit_bar_op(kc, OP_DEPBAR_LE, (uint32_t)const_int_range(kc, args[0], 0, 63, "depbar_le count"), 7u, 0u); return make_rz_val(kc); }
    if (strcmp(name, "nanosleep") == 0) { emit_bar_op(kc, OP_NANOSLEEP, 0u, 5u, 0u)->imm = (uint32_t)const_int(kc, args[0], "nanosleep duration"); return make_rz_val(kc); }
    static const struct { OpKind k; uint32_t a; uint8_t st, yld; } kSteps[] = {
        {OP_ACQBULK, 0u, 0u, 0u}, {OP_MEMBAR, ISA_MEMBAR_SC_SYS, 6u, 0u}, {OP_MEMBAR, ISA_MEMBAR_ALL_SYS, 6u, 0u}, {OP_MEMBAR, ISA_MEMBAR_SC_GPU, 6u, 0u}, {OP_CCTL_IVALL, 0u, 6u, 0u},
        {OP_WARPSYNC_ALL, 0u, 0u, 0u}, {OP_MEMBAR, ISA_MEMBAR_ALL_GPU, 6u, 0u}, {OP_ERRBAR, 0u, 6u, 0u}, {OP_CGAERRBAR, 0u, 6u, 0u}, {OP_UCGABAR_ARV, 0u, 6u, 0u},
        {OP_UCGABAR_WAIT, 0u, 6u, 0u}, {OP_CCTL_IVALL, 0u, 6u, 0u}, {OP_WARPSYNC_ALL, 0u, 0u, 0u}, {OP_BAR_SYNC, 0u, 0u, 0u}, {OP_NOP, 0u, 1u, 1u} };
    static const struct { const char *n; uint8_t off, len, set_bar; } kSeq[] = {
        {"pdl_wait", 0u, 1u, 0u}, {"acqbulk", 0u, 1u, 0u}, {"membar_sys", 1u, 1u, 0u}, {"membar_all_sys", 2u, 1u, 0u}, {"membar_gpu", 3u, 2u, 0u}, {"cctl_ivall", 4u, 1u, 0u},
        {"warpsync", 5u, 1u, 0u}, {"cluster_sync", 5u, 7u, 0u}, {"membar_all_gpu", 6u, 1u, 0u}, {"errbar", 7u, 2u, 0u}, {"barrier", 12u, 3u, 1u} };
    for (size_t i = 0u; i < sizeof(kSeq) / sizeof(kSeq[0]); ++i) if (strcmp(name, kSeq[i].n) == 0) {
        if (strcmp(name, "cluster_sync") == 0 && !kc->kdef->has_cluster) skl2_fail(kc->err, "E_ATTR", kc->file, kc->cur_line, "cluster_sync() requires @cluster(...) on kernel '%s'", kc->kdef->name);
        if ((strcmp(name, "barrier") == 0 || strcmp(name, "cluster_sync") == 0) && (kc->div_depth > 0u || kc->wdiv_depth > 0u || kc->cta_ret_div != 0u)) skl2_fail(kc->err, "E_SYNC_DEPTH", kc->file, kc->cur_line, "%s() inside non-CTA-uniform control flow in kernel '%s'", name, kc->kdef->name);
        if (strcmp(name, "warpsync") == 0 && (kc->div_depth > 0u || kc->warp_ret_div != 0u)) skl2_fail(kc->err, "E_SYNC_DEPTH", kc->file, kc->cur_line, "warpsync() inside lane-divergent control flow in kernel '%s'", kc->kdef->name);
        if (kSeq[i].set_bar && kc->barriers < 1u) kc->barriers = 1u;
        for (uint8_t j = 0u; j < kSeq[i].len; ++j) {
            CodeOp *bop = emit_bar_op(kc, kSteps[kSeq[i].off + j].k, kSteps[kSeq[i].off + j].a, kSteps[kSeq[i].off + j].st, kSteps[kSeq[i].off + j].yld);
            if (bop->kind == OP_BAR_SYNC && kc->in_for_init_bar) bop->flags = 2; }
        return make_rz_val(kc); }
    return NULL; }
static void kc_ensure_tma_urs(KernelCompiler *kc) {
    if (kc->ur_tma4 != 0u) return;
    int u4 = kc_alloc_ur(kc, 4u, 4u, 12u, 1), u2 = u4 >= 0 ? kc_alloc_ur(kc, 2u, 2u, 12u, 1) : -1;
    if (u2 < 0) skl2_fail(kc->err, "E_REG_SPILL", kc->file, kc->cur_line, "insufficient uniform registers for TMA/mbarrier in '%s'", kc->kdef->name);
    kc->ur_tma4 = (uint8_t)u4; kc->ur_tma2 = (uint8_t)u2; }
static uint32_t tmp_ur(KernelCompiler *kc) {
    int u = kc_alloc_ur(kc, 1u, 1u, 9u, -1); if (u < 0) skl2_fail(kc->err, "E_REG_SPILL", kc->file, kc->cur_line, "uniform register allocator exhausted");
    kc->temp_ur_stack[kc->temp_depth - 1u] |= (1ull << (uint32_t)u); return (uint32_t)u; }
static void rel_ur(KernelCompiler *kc, uint32_t u) { if (u < 63u) { uint64_t m = 1ull << u; kc->ur_used &= ~m; kc->temp_ur_stack[kc->temp_depth - 1u] &= ~m; } }
static CodeOp *emit_umov_i(KernelCompiler *kc, uint32_t urd, uint32_t imm) { CodeOp *u = emit_op(kc, OP_UMOV_I); u->a = urd; u->imm = imm; u->fixed_lat = 6u; op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_umov_r(KernelCompiler *kc, uint32_t urd, uint32_t urs) { if (urs == ISA_URZ) return emit_umov_i(kc, urd, 0u); CodeOp *u = emit_op(kc, OP_UMOV_R); u->a = urd; u->b = urs; u->fixed_lat = 6u; op_add_ur(&u->ureads, urs); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_r2ur(KernelCompiler *kc, uint32_t urd, uint32_t rs) { if (rs == ISA_RZ) return emit_umov_i(kc, urd, 0u); CodeOp *u = emit_op(kc, OP_R2UR); u->a = urd; u->b = rs; u->fixed_lat = 15u; op_add_r(&u->reads, rs); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_uiadd3_r(KernelCompiler *kc, uint32_t urd, uint32_t ua, uint32_t ub, uint32_t uc, int fl) { CodeOp *u = emit_op(kc, OP_UIADD3_R); u->a = urd; u->b = ua; u->c = ub; u->d = uc; u->flags = fl; u->fixed_lat = 6u; op_add_ur(&u->ureads, ua); op_add_ur(&u->ureads, ub); op_add_ur(&u->ureads, uc); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_uiadd3_i(KernelCompiler *kc, uint32_t urd, uint32_t ua, uint32_t imm, uint32_t uc, int fl) { CodeOp *u = emit_op(kc, OP_UIADD3_I); u->a = urd; u->b = ua; u->imm = imm; u->c = uc; u->flags = fl; u->fixed_lat = 6u; op_add_ur(&u->ureads, ua); op_add_ur(&u->ureads, uc); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_uimad_r(KernelCompiler *kc, uint32_t urd, uint32_t ua, uint32_t ub, uint32_t uc) { CodeOp *u = emit_op(kc, OP_UIMAD_R); u->a = urd; u->b = ua; u->c = ub; u->d = uc; u->fixed_lat = 6u; op_add_ur(&u->ureads, ua); op_add_ur(&u->ureads, ub); op_add_ur(&u->ureads, uc); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_uimad_i(KernelCompiler *kc, uint32_t urd, uint32_t ua, uint32_t imm, uint32_t uc) { CodeOp *u = emit_op(kc, OP_UIMAD_I); u->a = urd; u->b = ua; u->imm = imm; u->c = uc; u->fixed_lat = 6u; op_add_ur(&u->ureads, ua); op_add_ur(&u->ureads, uc); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_ushf_l_i(KernelCompiler *kc, uint32_t urd, uint32_t ua, uint32_t sh, uint32_t uc) { CodeOp *u = emit_op(kc, OP_USHF_L_I); u->a = urd; u->b = ua; u->imm = sh; u->c = uc; u->fixed_lat = 6u; op_add_ur(&u->ureads, ua); op_add_ur(&u->ureads, uc); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_ushf_r_i(KernelCompiler *kc, uint32_t urd, uint32_t sh, uint32_t uc, int sgn) { CodeOp *u = emit_op(kc, OP_USHF_R_I); u->a = urd; u->b = sh; u->c = uc; u->flags = sgn; u->fixed_lat = 6u; op_add_ur(&u->ureads, uc); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_ulop3_r(KernelCompiler *kc, uint32_t urd, uint32_t ua, uint32_t ub, uint32_t uc, uint32_t lut) { CodeOp *u = emit_op(kc, OP_ULOP3_R); u->a = urd; u->b = ua; u->c = ub; u->d = uc; u->e = lut; u->fixed_lat = 6u; op_add_ur(&u->ureads, ua); op_add_ur(&u->ureads, ub); op_add_ur(&u->ureads, uc); op_add_ur(&u->uwrites, urd); return u; }
static CodeOp *emit_ulop3_i(KernelCompiler *kc, uint32_t urd, uint32_t ua, uint32_t imm, uint32_t uc, uint32_t lut) { CodeOp *u = emit_op(kc, OP_ULOP3_I); u->a = urd; u->b = ua; u->imm = imm; u->c = uc; u->d = lut; u->fixed_lat = 6u; op_add_ur(&u->ureads, ua); op_add_ur(&u->ureads, uc); op_add_ur(&u->uwrites, urd); return u; }
static void emit_uisetp_i(KernelCompiler *kc, uint32_t up, uint32_t ua, uint32_t imm, uint32_t cmp, int is_u) { CodeOp *u = emit_op(kc, OP_UISETP_I); u->a = up; u->b = ua; u->imm = imm; u->c = cmp; u->flags = is_u; u->fixed_lat = 12u; op_add_ur(&u->ureads, ua); op_add_ur(&u->uwrites, 63u); }
static void emit_uisetp_r(KernelCompiler *kc, uint32_t up, uint32_t ua, uint32_t ub, uint32_t cmp, int is_u) { CodeOp *u = emit_op(kc, OP_UISETP_R); u->a = up; u->b = ua; u->c = ub; u->d = cmp; u->flags = is_u; u->fixed_lat = 12u; op_add_ur(&u->ureads, ua); op_add_ur(&u->ureads, ub); op_add_ur(&u->uwrites, 63u); }
static void emit_umul64_u32(KernelCompiler *kc, uint32_t ua, uint32_t ub, uint32_t *olo, uint32_t *ohi) {
    uint32_t a0 = tmp_ur(kc), a1 = tmp_ur(kc), b0 = tmp_ur(kc), b1 = tmp_ur(kc); *olo = tmp_ur(kc); *ohi = tmp_ur(kc); emit_uimad_r(kc, *olo, ua, ub, ISA_URZ);
    emit_ulop3_i(kc, a0, ua, 0xFFFFu, ISA_URZ, 0xC0u); emit_ushf_r_i(kc, a1, 16u, ua, 0); emit_ulop3_i(kc, b0, ub, 0xFFFFu, ISA_URZ, 0xC0u); emit_ushf_r_i(kc, b1, 16u, ub, 0);
    emit_uimad_r(kc, *ohi, a0, b0, ISA_URZ); emit_ushf_r_i(kc, *ohi, 16u, *ohi, 0); emit_uimad_r(kc, *ohi, a1, b0, *ohi);
    emit_ulop3_i(kc, b0, *ohi, 0xFFFFu, ISA_URZ, 0xC0u); emit_ushf_r_i(kc, *ohi, 16u, *ohi, 0); emit_uimad_r(kc, a0, a0, b1, b0);
    emit_ushf_r_i(kc, a0, 16u, a0, 0); emit_uimad_r(kc, *ohi, a1, b1, *ohi); emit_uiadd3_r(kc, *ohi, *ohi, a0, ISA_URZ, 0);
    rel_ur(kc, a0); rel_ur(kc, a1); rel_ur(kc, b0); rel_ur(kc, b1); }
static void emit_uadd64_ur(KernelCompiler *kc, uint32_t dlo, uint32_t dhi, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, int is_sub) {
    uint32_t slo = tmp_ur(kc), cy = tmp_ur(kc); emit_uiadd3_r(kc, slo, alo, blo, ISA_URZ, is_sub ? 2 : 0);
    emit_ulop3_r(kc, cy, alo, blo, slo, is_sub ? 0x8Eu : 0xD4u); emit_ushf_r_i(kc, cy, 31u, cy, 0);
    if (is_sub) emit_uiadd3_r(kc, dhi, bhi, cy, ahi, 3); else emit_uiadd3_r(kc, dhi, ahi, bhi, cy, 0);
    emit_umov_r(kc, dlo, slo); rel_ur(kc, slo); rel_ur(kc, cy); }
static int is_u64_expr(KernelCompiler *kc, const Skl2Expr *e) {
    const Skl2Expr *t0, *t1; Skl2MetaVal mv; if (e == NULL) return 0;
    if (unpack_mul_wide(kc, e, &t0, &t1) || (try_val_num(kc, e, &mv) && is_wide_int(&mv))) return 1;
    if (e->kind == EXPR_IDENT) { Val *v = lookup_var(kc, e->sval); if (v != NULL) return strcmp(v->vtype, "u64") == 0; ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval); return ps != NULL && strcmp(ps->vtype, "u64") == 0; }
    if (e->kind == EXPR_UN) return strcmp(e->op, "!") != 0 && is_u64_expr(kc, e->a);
    if (e->kind == EXPR_TERNARY) return is_u64_expr(kc, e->b) || is_u64_expr(kc, e->c);
    if (e->kind == EXPR_BIN) return cmp_op_code(e->op) == 0u && strcmp(e->op, "&&") != 0 && strcmp(e->op, "||") != 0 && ((strcmp(e->op, "<<") == 0 || strcmp(e->op, ">>") == 0) ? is_u64_expr(kc, e->a) : (is_u64_expr(kc, e->a) || is_u64_expr(kc, e->b)));
    if (e->kind == EXPR_CALL) { const LoadSpec *ls = find_load_spec(e->sval); return (ls != NULL && strcmp(ls->vtype, "u64") == 0) || strcmp(e->sval, "ptr_add") == 0 || strcmp(e->sval, "u32_to_u64") == 0 || strcmp(e->sval, "i32_to_u64") == 0 || strcmp(e->sval, "u64_pack") == 0 || strcmp(e->sval, "param_u64") == 0 || strcmp(e->sval, "bswap64") == 0 || strcmp(e->sval, "globaltimer_u64") == 0 || strstr(e->sval, "_u64") != NULL; }
    return 0; }
static void eval_ureg_32(KernelCompiler *kc, const Skl2Expr *e, uint32_t urd);
static void eval_ureg_64(KernelCompiler *kc, const Skl2Expr *e, uint32_t ulo, uint32_t uhi);
static int eval_ureg_cond(KernelCompiler *kc, const Skl2Expr *cond, int *out_uneg) {
    if (cond->kind == EXPR_UN && strcmp(cond->op, "!") == 0) { if (!eval_ureg_cond(kc, cond->a, out_uneg)) return 0; *out_uneg = !*out_uneg; return 1; }
    if (cond->kind == EXPR_BIN && cmp_op_code(cond->op) != 0u) {
        const Skl2Expr *le = cond->a, *re = cond->b; const char *op = cond->op;
        if (is_f32_expr(kc, le) || is_f32_expr(kc, re)) return 0;
        if (is_u64_expr(kc, le) || is_u64_expr(kc, re)) {
            if (strcmp(op, "==") != 0 && strcmp(op, "!=") != 0) return 0;
            uint32_t alo = tmp_ur(kc), ahi = tmp_ur(kc); eval_ureg_64(kc, le, alo, ahi);
            uint32_t blo = tmp_ur(kc), bhi = tmp_ur(kc); eval_ureg_64(kc, re, blo, bhi);
            emit_ulop3_r(kc, alo, alo, blo, ISA_URZ, 0x3Cu); emit_ulop3_r(kc, ahi, ahi, bhi, ISA_URZ, 0x3Cu); emit_ulop3_r(kc, alo, alo, ahi, ISA_URZ, 0xFCu);
            emit_uisetp_i(kc, 0u, alo, 0u, cmp_op_code(op), 1); rel_ur(kc, alo); rel_ur(kc, ahi); rel_ur(kc, blo); rel_ur(kc, bhi); *out_uneg = 0; return 1; }
        int pcs = kc->ctx_sgn; kc->ctx_sgn = -1; Skl2MetaVal lc, rc; int hlc = try_val_int(kc, le, &lc), hrc = try_val_int(kc, re, &rc); kc->ctx_sgn = pcs;
        if (hlc && !hrc) { const Skl2Expr *t = le; le = re; re = t; op = flip_cmp_op(op); rc = lc; hrc = 1; }
        int is_u = !(is_i32_expr(kc, le) || is_i32_expr(kc, re)); uint32_t ua = tmp_ur(kc); eval_ureg_32(kc, le, ua);
        if (hrc) emit_uisetp_i(kc, 0u, ua, (uint32_t)((uint64_t)rc.ival & 0xFFFFFFFFu), cmp_op_code(op), is_u);
        else { uint32_t ub = tmp_ur(kc); eval_ureg_32(kc, re, ub); emit_uisetp_r(kc, 0u, ua, ub, cmp_op_code(op), is_u); rel_ur(kc, ub); }
        rel_ur(kc, ua); *out_uneg = 0; return 1; }
    if (is_f32_expr(kc, cond) || (cond->kind == EXPR_BIN && (strcmp(cond->op, "&&") == 0 || strcmp(cond->op, "||") == 0))) return 0;
    if (is_u64_expr(kc, cond)) { uint32_t alo = tmp_ur(kc), ahi = tmp_ur(kc); eval_ureg_64(kc, cond, alo, ahi); emit_ulop3_r(kc, alo, alo, ahi, ISA_URZ, 0xFCu); emit_uisetp_i(kc, 0u, alo, 0u, ISA_CMP_NE, 1); rel_ur(kc, alo); rel_ur(kc, ahi); }
    else { uint32_t ua = tmp_ur(kc); eval_ureg_32(kc, cond, ua); emit_uisetp_i(kc, 0u, ua, 0u, ISA_CMP_NE, 1); rel_ur(kc, ua); }
    *out_uneg = 0; return 1; }
static int try_emit_ureg_branch(KernelCompiler *kc, const Skl2Expr *cond, const char *target, int branch_if_true) {
    if (kc->div_depth > 0u || !expr_is_warp_uniform(kc, cond) || !expr_touches_ureg(kc, cond)) return 0;
    int uneg = 0; push_temps(kc);
    if (!eval_ureg_cond(kc, cond, &uneg)) { pop_temps(kc, NULL); return 0; }
    emit_bra_u(kc, target, 0u, branch_if_true ? uneg : !uneg); pop_temps(kc, NULL); return 1; }
static void emit_up0_sel_i(KernelCompiler *kc, uint32_t urd, uint32_t val, int is_imm, int uneg) {
    CodeOp *po = is_imm ? emit_uiadd3_i(kc, urd, ISA_URZ, val, ISA_URZ, 0) : emit_uiadd3_r(kc, urd, val, ISA_URZ, ISA_URZ, 0);
    po->pred = 8u; po->pred_neg = uneg; op_add_ur(&po->ureads, 63u); op_add_ur(&po->ureads, urd); }
static void eval_ureg_32(KernelCompiler *kc, const Skl2Expr *e, uint32_t urd) {
    Skl2MetaVal mv, ca, cb;
    if (try_val_num(kc, e, &mv)) {
        if (mv.kind == META_FLOAT) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign float constant to integer ureg");
        emit_umov_i(kc, urd, (uint32_t)((uint64_t)mv.ival & 0xFFFFFFFFu)); return; }
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval);
        if (v != NULL) {
            if (v->unset_mask != 0u) fail_uninit(kc, e->sval);
            if (strcmp(v->vtype, "f32") == 0 || v->nregs != 1u) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign %s to 32-bit ureg", v->vtype);
            if (v->is_ureg) { if (urd != v->urs[0]) emit_umov_r(kc, urd, v->urs[0]); return; } }
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval);
        if (ps != NULL && strcmp(ps->vtype, "f32") != 0 && ps->pbytes == 4u && ps->c_off < 0x8000u && (ps->c_off & 3u) == 0u) {
            int ur = kc_get_uni(kc, 1u, ps->c_off, 1u); if (ur >= 0) { if (urd != (uint32_t)ur) emit_umov_r(kc, urd, (uint32_t)ur); return; } } }
    if ((e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) && e->a->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->a->sval);
        if (v != NULL && v->is_ureg) {
            uint32_t idx = vec_idx(kc, v, e->kind == EXPR_FIELD, e->sval, e->b);
            if ((v->unset_mask & (uint8_t)(1u << idx)) != 0u) fail_uninit(kc, e->a->sval);
            if (urd != v->urs[idx]) emit_umov_r(kc, urd, v->urs[idx]);
            return; } }
    if (e->kind == EXPR_UN && !is_f32_expr(kc, e->a)) {
        if (strcmp(e->op, "-") == 0) { uint32_t ua = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); emit_uiadd3_r(kc, urd, ISA_URZ, ua, ISA_URZ, 2); return; }
        if (strcmp(e->op, "~") == 0) { uint32_t ua = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); emit_ulop3_i(kc, urd, ua, 0u, ISA_URZ, 0x0Fu); return; }
        if (strcmp(e->op, "!") == 0) { int un = 0; if (eval_ureg_cond(kc, e->a, &un)) { emit_umov_i(kc, urd, 0u); emit_up0_sel_i(kc, urd, 1u, 1, !un); return; } } }
    if (e->kind == EXPR_TERNARY && !is_f32_expr(kc, e)) {
        int ht = try_val_int(kc, e->b, &ca) && !is_wide_int(&ca), hf = try_val_int(kc, e->c, &cb) && !is_wide_int(&cb), un = 0;
        uint32_t ut = ht ? (uint32_t)ca.ival : tmp_ur(kc), uf = hf ? (uint32_t)cb.ival : tmp_ur(kc);
        if (!ht) eval_ureg_32(kc, e->b, ut);
        if (!hf) eval_ureg_32(kc, e->c, uf);
        if (eval_ureg_cond(kc, e->a, &un)) { if (hf) emit_umov_i(kc, urd, uf); else if (uf != urd) emit_umov_r(kc, urd, uf); emit_up0_sel_i(kc, urd, ut, ht, un); return; } }
    if (e->kind == EXPR_CALL) {
        static const struct { const char *k; uint32_t id; uint8_t kd; } kUsr[] = { {"ctaid_x", ISA_SR_CTAID_X, 2u}, {"ctaid_y", ISA_SR_CTAID_Y, 2u}, {"ctaid_z", ISA_SR_CTAID_Z, 2u}, {"ntid_x", ISA_C0_NTID_X, 1u}, {"ntid_y", ISA_C0_NTID_Y, 1u}, {"grid_x", ISA_C0_NCTAID_X, 1u}, {"grid_y", ISA_C0_NCTAID_Y, 1u} };
        for (size_t i = 0u; e->arg_count == 0u && i < sizeof(kUsr) / sizeof(kUsr[0]); ++i) if (strcmp(e->sval, kUsr[i].k) == 0) { int ur = kc_get_uni(kc, kUsr[i].kd, kUsr[i].id, 1u); if (ur >= 0) { if (urd != (uint32_t)ur) emit_umov_r(kc, urd, (uint32_t)ur); return; } }
        if ((strcmp(e->sval, "u64_lo") == 0 || strcmp(e->sval, "u64_hi") == 0) && e->arg_count == 1u) { uint32_t tl = tmp_ur(kc), th = tmp_ur(kc); eval_ureg_64(kc, e->args[0], tl, th); emit_umov_r(kc, urd, e->sval[4] == 'h' ? th : tl); return; }
        if (strcmp(e->sval, "param_u32") == 0 && is_const_param_call(kc, e)) {
            ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->args[0]->sval); (void)try_val_int(kc, e->args[1], &ca); uint32_t coff = ps->c_off + (uint32_t)ca.ival;
            if (coff < 0x8000u && (coff & 3u) == 0u) { int ur = kc_get_uni(kc, 1u, coff, 1u); if (ur >= 0) { if (urd != (uint32_t)ur) emit_umov_r(kc, urd, (uint32_t)ur); return; } } } }
    if (e->kind == EXPR_BIN && !is_f32_expr(kc, e->a) && !is_f32_expr(kc, e->b)) {
        if (cmp_op_code(e->op) != 0u) { int un = 0; if (eval_ureg_cond(kc, e, &un)) { emit_umov_i(kc, urd, 0u); emit_up0_sel_i(kc, urd, 1u, 1, un); return; } }
        if (!is_u64_expr(kc, e->a) && !is_u64_expr(kc, e->b) && strcmp(e->op, "/") != 0) {
            int ha = try_val_int(kc, e->a, &ca) && !is_wide_int(&ca), hb = try_val_int(kc, e->b, &cb) && !is_wide_int(&cb); uint32_t lut = bit_lut(e->op);
            if (strcmp(e->op, "<<") == 0 && hb && cb.ival >= 0 && cb.ival < 32) { uint32_t ua = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); if (cb.ival == 0) emit_umov_r(kc, urd, ua); else emit_ushf_l_i(kc, urd, ua, (uint32_t)cb.ival, ISA_URZ); return; }
            if (strcmp(e->op, ">>") == 0 && hb && cb.ival >= 0 && cb.ival < 32) { uint32_t ua = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); if (cb.ival == 0) emit_umov_r(kc, urd, ua); else emit_ushf_r_i(kc, urd, (uint32_t)cb.ival, ua, is_i32_expr(kc, e->a)); return; }
            if (strcmp(e->op, "+") == 0) {
                if (ha || hb) { uint32_t imm = (uint32_t)(hb ? cb.ival : ca.ival), ua = tmp_ur(kc); eval_ureg_32(kc, hb ? e->a : e->b, ua); if (imm == 0u) emit_umov_r(kc, urd, ua); else emit_uiadd3_i(kc, urd, ua, imm, ISA_URZ, 0); return; }
                uint32_t ua = tmp_ur(kc), ub = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); eval_ureg_32(kc, e->b, ub); emit_uiadd3_r(kc, urd, ua, ub, ISA_URZ, 0); return; }
            if (strcmp(e->op, "-") == 0) {
                if (hb) { uint32_t imm = (uint32_t)cb.ival, ua = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); if (imm == 0u) emit_umov_r(kc, urd, ua); else emit_uiadd3_i(kc, urd, ua, 0u - imm, ISA_URZ, 0); return; }
                if (ha) { uint32_t imm = (uint32_t)ca.ival, ub = tmp_ur(kc); eval_ureg_32(kc, e->b, ub); if (imm == 0u) emit_uiadd3_r(kc, urd, ISA_URZ, ub, ISA_URZ, 2); else emit_uiadd3_i(kc, urd, ub, imm, ISA_URZ, 1); return; }
                uint32_t ua = tmp_ur(kc), ub = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); eval_ureg_32(kc, e->b, ub); emit_uiadd3_r(kc, urd, ua, ub, ISA_URZ, 2); return; }
            if (strcmp(e->op, "*") == 0) {
                if (ha || hb) { uint32_t imm = (uint32_t)(hb ? cb.ival : ca.ival); if (imm == 0u) { emit_umov_i(kc, urd, 0u); return; } uint32_t ua = tmp_ur(kc); eval_ureg_32(kc, hb ? e->a : e->b, ua); if (imm == 1u) emit_umov_r(kc, urd, ua); else if ((imm & (imm - 1u)) == 0u) emit_ushf_l_i(kc, urd, ua, (uint32_t)__builtin_ctz(imm), ISA_URZ); else emit_uimad_i(kc, urd, ua, imm, ISA_URZ); return; }
                uint32_t ua = tmp_ur(kc), ub = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); eval_ureg_32(kc, e->b, ub); emit_uimad_r(kc, urd, ua, ub, ISA_URZ); return; }
            if (lut != 0u) {
                if (ha || hb) { uint32_t imm = (uint32_t)(hb ? cb.ival : ca.ival), ua = tmp_ur(kc); eval_ureg_32(kc, hb ? e->a : e->b, ua); emit_ulop3_i(kc, urd, ua, imm, ISA_URZ, lut); return; }
                uint32_t ua = tmp_ur(kc), ub = tmp_ur(kc); eval_ureg_32(kc, e->a, ua); eval_ureg_32(kc, e->b, ub); emit_ulop3_r(kc, urd, ua, ub, ISA_URZ, lut); return; } } }
    emit_r2ur(kc, urd, eval_u32_int(kc, e, "ureg")); }
static void eval_ureg_64(KernelCompiler *kc, const Skl2Expr *e, uint32_t ulo, uint32_t uhi) {
    Skl2MetaVal mv, ic, sc; const Skl2Expr *mw0, *mw1;
    if (try_val_num(kc, e, &mv)) {
        if (mv.kind == META_FLOAT) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign float constant to u64 ureg");
        emit_umov_i(kc, ulo, (uint32_t)((uint64_t)mv.ival & 0xFFFFFFFFu)); emit_umov_i(kc, uhi, (uint32_t)(((uint64_t)mv.ival >> 32u) & 0xFFFFFFFFu)); return; }
    if (!is_u64_expr(kc, e)) { eval_ureg_32(kc, e, ulo); if (is_i32_expr(kc, e)) emit_ushf_r_i(kc, uhi, 31u, ulo, 1); else emit_umov_i(kc, uhi, 0u); return; }
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval);
        if (v != NULL) {
            if (v->unset_mask != 0u) fail_uninit(kc, e->sval);
            if (v->is_ureg && v->nregs == 2u) { uint32_t t0 = v->urs[0], t1 = v->urs[1]; if (ulo == t1) { uint32_t s = tmp_ur(kc); emit_umov_r(kc, s, t1); emit_umov_r(kc, ulo, t0); emit_umov_r(kc, uhi, s); } else { if (ulo != t0) emit_umov_r(kc, ulo, t0); if (uhi != t1) emit_umov_r(kc, uhi, t1); } return; } }
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval);
        if (ps != NULL && strcmp(ps->vtype, "u64") == 0 && ps->pbytes == 8u && ps->c_off < 0x8000u && (ps->c_off & 7u) == 0u) {
            int ur = kc_get_uni(kc, 1u, ps->c_off, 2u); if (ur >= 0) { if (ulo != (uint32_t)ur) emit_umov_r(kc, ulo, (uint32_t)ur); if (uhi != (uint32_t)ur + 1u) emit_umov_r(kc, uhi, (uint32_t)ur + 1u); return; } } }
    if (unpack_mul_wide(kc, e, &mw0, &mw1)) { uint32_t ua = tmp_ur(kc), ub = tmp_ur(kc), pl, ph; eval_ureg_32(kc, mw0, ua); eval_ureg_32(kc, mw1, ub); emit_umul64_u32(kc, ua, ub, &pl, &ph); emit_umov_r(kc, ulo, pl); emit_umov_r(kc, uhi, ph); return; }
    if (e->kind == EXPR_CALL) {
        if ((strcmp(e->sval, "u32_to_u64") == 0 || strcmp(e->sval, "i32_to_u64") == 0) && e->arg_count == 1u) {
            eval_ureg_32(kc, e->args[0], ulo); if (e->sval[0] == 'i' || is_i32_expr(kc, e->args[0])) emit_ushf_r_i(kc, uhi, 31u, ulo, 1); else emit_umov_i(kc, uhi, 0u); return; }
        if (strcmp(e->sval, "u64_pack") == 0 && e->arg_count == 2u) { uint32_t tl = tmp_ur(kc); eval_ureg_32(kc, e->args[0], tl); eval_ureg_32(kc, e->args[1], uhi); emit_umov_r(kc, ulo, tl); return; }
        if (strcmp(e->sval, "param_u64") == 0 && is_const_param_call(kc, e)) {
            ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->args[0]->sval); (void)try_val_int(kc, e->args[1], &ic); uint32_t coff = ps->c_off + (uint32_t)ic.ival;
            if (coff < 0x8000u && (coff & 7u) == 0u) { int ur = kc_get_uni(kc, 1u, coff, 2u); if (ur >= 0) { if (ulo != (uint32_t)ur) emit_umov_r(kc, ulo, (uint32_t)ur); if (uhi != (uint32_t)ur + 1u) emit_umov_r(kc, uhi, (uint32_t)ur + 1u); return; } } }
        if (strcmp(e->sval, "ptr_add") == 0 && e->arg_count == 3u && !is_f32_expr(kc, e->args[1]) && !is_f32_expr(kc, e->args[2])) {
            uint32_t blo = tmp_ur(kc), bhi = tmp_ur(kc), plo = ISA_URZ, phi = ISA_URZ; eval_ureg_64(kc, e->args[0], blo, bhi);
            int hic = try_val_int(kc, e->args[1], &ic), hsc = try_val_int(kc, e->args[2], &sc);
            if ((hic && ic.ival == 0) || (hsc && sc.ival == 0)) { emit_umov_r(kc, ulo, blo); emit_umov_r(kc, uhi, bhi); return; }
            if (hic && hsc) {
                uint64_t bo = (uint64_t)ic.ival * (uint64_t)sc.ival; plo = tmp_ur(kc); emit_umov_i(kc, plo, (uint32_t)bo);
                if ((bo >> 32u) != 0ull) { phi = tmp_ur(kc); emit_umov_i(kc, phi, (uint32_t)(bo >> 32u)); }
            } else if (!is_i32_expr(kc, e->args[1]) && !is_u64_expr(kc, e->args[1]) && (hsc ? (!sc.is_u64 && sc.ival > 0 && sc.ival <= 0xFFFFFFFFll) : (!is_i32_expr(kc, e->args[2]) && !is_u64_expr(kc, e->args[2])))) {
                uint32_t ui = tmp_ur(kc), sv = hsc ? (uint32_t)sc.ival : 0u; eval_ureg_32(kc, e->args[1], ui);
                uint64_t mx = (uint64_t)expr_max_u32(kc, e->args[1]) * (uint64_t)(hsc ? sv : expr_max_u32(kc, e->args[2]));
                if (hsc && sv == 1u) { plo = ui; ui = ISA_URZ; }
                else if (hsc && (sv & (sv - 1u)) == 0u) { uint32_t sh = (uint32_t)__builtin_ctz(sv); plo = tmp_ur(kc); phi = tmp_ur(kc); emit_ushf_l_i(kc, plo, ui, sh, ISA_URZ); emit_ushf_r_i(kc, phi, 32u - sh, ui, 0); }
                else if (mx <= 0xFFFFFFFFull) { plo = tmp_ur(kc); if (hsc) emit_uimad_i(kc, plo, ui, sv, ISA_URZ); else { uint32_t us = tmp_ur(kc); eval_ureg_32(kc, e->args[2], us); emit_uimad_r(kc, plo, ui, us, ISA_URZ); rel_ur(kc, us); } }
                else { uint32_t us = tmp_ur(kc); if (hsc) emit_umov_i(kc, us, sv); else eval_ureg_32(kc, e->args[2], us); emit_umul64_u32(kc, ui, us, &plo, &phi); rel_ur(kc, us); }
                rel_ur(kc, ui);
            } else {
                uint32_t ilo = tmp_ur(kc), ihi = tmp_ur(kc), slo = tmp_ur(kc), shi = tmp_ur(kc);
                eval_ureg_64(kc, e->args[1], ilo, ihi); eval_ureg_64(kc, e->args[2], slo, shi);
                emit_umul64_u32(kc, ilo, slo, &plo, &phi); emit_uimad_r(kc, phi, ilo, shi, phi); emit_uimad_r(kc, phi, ihi, slo, phi);
                rel_ur(kc, ilo); rel_ur(kc, ihi); rel_ur(kc, slo); rel_ur(kc, shi); }
            emit_uadd64_ur(kc, ulo, uhi, blo, bhi, plo, phi, 0); rel_ur(kc, blo); rel_ur(kc, bhi); rel_ur(kc, plo); rel_ur(kc, phi); return; } }
    if (e->kind == EXPR_TERNARY && !is_f32_expr(kc, e)) {
        uint32_t tl = tmp_ur(kc), th = tmp_ur(kc); int un = 0; eval_ureg_64(kc, e->b, tl, th);
        uint32_t fl = tmp_ur(kc), fh = tmp_ur(kc); eval_ureg_64(kc, e->c, fl, fh);
        if (eval_ureg_cond(kc, e->a, &un)) { emit_umov_r(kc, ulo, fl); emit_umov_r(kc, uhi, fh); emit_up0_sel_i(kc, ulo, tl, 0, un); emit_up0_sel_i(kc, uhi, th, 0, un); rel_ur(kc, tl); rel_ur(kc, th); rel_ur(kc, fl); rel_ur(kc, fh); return; } }
    if (e->kind == EXPR_UN && !is_f32_expr(kc, e->a)) {
        uint32_t alo = tmp_ur(kc), ahi = tmp_ur(kc); eval_ureg_64(kc, e->a, alo, ahi);
        if (strcmp(e->op, "-") == 0) { emit_uadd64_ur(kc, ulo, uhi, ISA_URZ, ISA_URZ, alo, ahi, 1); return; }
        if (strcmp(e->op, "~") == 0) { emit_ulop3_i(kc, ulo, alo, 0u, ISA_URZ, 0x0Fu); emit_ulop3_i(kc, uhi, ahi, 0u, ISA_URZ, 0x0Fu); return; } }
    if (e->kind == EXPR_BIN && !is_f32_expr(kc, e->a) && !is_f32_expr(kc, e->b)) {
        uint32_t lut = bit_lut(e->op);
        if (strcmp(e->op, "+") == 0 || strcmp(e->op, "-") == 0) { uint32_t al = tmp_ur(kc), ah = tmp_ur(kc); eval_ureg_64(kc, e->a, al, ah); uint32_t bl = tmp_ur(kc), bh = tmp_ur(kc); eval_ureg_64(kc, e->b, bl, bh); emit_uadd64_ur(kc, ulo, uhi, al, ah, bl, bh, e->op[0] == '-'); rel_ur(kc, al); rel_ur(kc, ah); rel_ur(kc, bl); rel_ur(kc, bh); return; }
        if (strcmp(e->op, "*") == 0) { uint32_t al = tmp_ur(kc), ah = tmp_ur(kc); eval_ureg_64(kc, e->a, al, ah); uint32_t bl = tmp_ur(kc), bh = tmp_ur(kc), pl, ph; eval_ureg_64(kc, e->b, bl, bh); emit_umul64_u32(kc, al, bl, &pl, &ph); emit_uimad_r(kc, ph, al, bh, ph); emit_uimad_r(kc, uhi, ah, bl, ph); emit_umov_r(kc, ulo, pl); rel_ur(kc, al); rel_ur(kc, ah); rel_ur(kc, bl); rel_ur(kc, bh); rel_ur(kc, pl); rel_ur(kc, ph); return; }
        if (lut != 0u) { uint32_t al = tmp_ur(kc), ah = tmp_ur(kc); eval_ureg_64(kc, e->a, al, ah); uint32_t bl = tmp_ur(kc), bh = tmp_ur(kc); eval_ureg_64(kc, e->b, bl, bh); emit_ulop3_r(kc, ulo, al, bl, ISA_URZ, lut); emit_ulop3_r(kc, uhi, ah, bh, ISA_URZ, lut); rel_ur(kc, al); rel_ur(kc, ah); rel_ur(kc, bl); rel_ur(kc, bh); return; }
        if ((strcmp(e->op, "<<") == 0 || strcmp(e->op, ">>") == 0) && try_val_int(kc, e->b, &sc) && sc.ival >= 0 && sc.ival < 64) {
            uint32_t al = tmp_ur(kc), ah = tmp_ur(kc), sh = (uint32_t)sc.ival; eval_ureg_64(kc, e->a, al, ah);
            if (sh == 0u) { emit_umov_r(kc, ulo, al); emit_umov_r(kc, uhi, ah); rel_ur(kc, al); rel_ur(kc, ah); return; }
            if (e->op[0] == '<') {
                if (sh >= 32u) { emit_umov_i(kc, ulo, 0u); if (sh == 32u) emit_umov_r(kc, uhi, al); else emit_ushf_l_i(kc, uhi, al, sh - 32u, ISA_URZ); }
                else { uint32_t t0 = tmp_ur(kc), t1 = tmp_ur(kc); emit_ushf_l_i(kc, t0, ah, sh, ISA_URZ); emit_ushf_r_i(kc, t1, 32u - sh, al, 0); emit_ushf_l_i(kc, ulo, al, sh, ISA_URZ); emit_ulop3_r(kc, uhi, t0, t1, ISA_URZ, 0xFCu); rel_ur(kc, t0); rel_ur(kc, t1); }
            } else {
                if (sh >= 32u) { emit_umov_i(kc, uhi, 0u); if (sh == 32u) emit_umov_r(kc, ulo, ah); else emit_ushf_r_i(kc, ulo, sh - 32u, ah, 0); }
                else { uint32_t t0 = tmp_ur(kc), t1 = tmp_ur(kc); emit_ushf_r_i(kc, t0, sh, al, 0); emit_ushf_l_i(kc, t1, ah, 32u - sh, ISA_URZ); emit_ulop3_r(kc, ulo, t0, t1, ISA_URZ, 0xFCu); emit_ushf_r_i(kc, uhi, sh, ah, 0); rel_ur(kc, t0); rel_ur(kc, t1); } }
            rel_ur(kc, al); rel_ur(kc, ah); return; } }
    Val *gv = as_u64(kc, eval_expr(kc, e, NULL)); emit_r2ur(kc, ulo, gv->regs[0]); emit_r2ur(kc, uhi, gv->regs[1]); }
static Val *materialize_ureg(KernelCompiler *kc, const Val *v, Val *hint) {
    Val *d = (hint != NULL && !hint->is_ureg && strcmp(hint->vtype, v->vtype) == 0) ? hint : alloc_val_war(kc, v->vtype, 1);
    for (uint8_t k = 0u; k < v->nregs; ++k) emit_mov_u(kc, d->regs[k], v->urs[k]);
    d->is_wuni = 1u; d->inv_max = v->inv_max; d->smem_sym = v->smem_sym; return d; }
static void emit_u32_to_ur(KernelCompiler *kc, const Skl2Expr *e, uint32_t ur, const char *who) {
    if (kc->div_depth == 0u && expr_is_warp_uniform(kc, e) && !is_f32_expr(kc, e) && !is_u64_expr(kc, e)) { eval_ureg_32(kc, e, ur); return; }
    Skl2MetaVal mv; if (try_val_int(kc, e, &mv)) { emit_umov_i(kc, ur, (uint32_t)mv.ival); return; }
    emit_r2ur(kc, ur, eval_u32_int(kc, e, who)); }
static Val *eval_train_tma_intrinsic(KernelCompiler *kc, const char *name, Skl2Expr *const *args, Val *hint, int is_void) {
    if (strcmp(name, "atomg_add_f32") == 0 || strcmp(name, "atomg_add_bf16x2") == 0 || strcmp(name, "redg_add_f32") == 0 || strcmp(name, "redg_add_bf16x2") == 0) {
        int is_bf = strstr(name, "bf16x2") != NULL, is_red = name[0] == 'r' || (is_void && is_bf);
        Val *ptr = eval_expr(kc, args[0], NULL); require_nregs(kc, ptr, 2u, name);
        uint32_t vr = is_bf ? eval_u32_int(kc, args[1], name) : eval_f32_arg(kc, args[1], name);
        set_recent_ptr(kc, ptr); mark_war_r(kc, vr, 8u);
        if (is_red) {
            CodeOp *op = emit_op(kc, OP_REDG_FP); op->a = ptr->regs[0]; op->b = vr; op->c = kc->ur_desc; op->e = (uint32_t)is_bf;
            op_add_gptr(op, ptr, kc->ur_desc); op_add_r(&op->reads, vr); op_add_r(&op->mem_addr_reads, vr); op->is_store = 1u; return make_rz_val(kc); }
        Val *d = dst_for(kc, is_bf ? "u32" : "f32", hint, 0, 0);
        CodeOp *op = emit_op(kc, OP_ATOMG_FP); op->a = d->regs[0]; op->b = ptr->regs[0]; op->c = vr; op->d = kc->ur_desc; op->e = (uint32_t)is_bf;
        op_add_gptr(op, ptr, kc->ur_desc); op_add_r(&op->reads, vr); op_add_r(&op->mem_addr_reads, vr); op_add_val(&op->writes, d);
        op->var_lat = 1u; op->is_store = 1u; return d; }
    if (strcmp(name, "cvt_f32x4_e2m1x4") == 0) {
        Val *v = eval_expr(kc, args[0], NULL); require_nregs(kc, v, 4u, name); uint32_t t0 = tmp_r(kc, "u32"), t1 = tmp_r(kc, "u32"); Val *d = dst_for(kc, "u32", hint, 1, 0);
        emit_r2(kc, OP_F2FP_E2M1_PACK, t0, v->regs[1], v->regs[0], 0, PIPE_GEN); emit_r2(kc, OP_F2FP_E2M1_PACK, t1, v->regs[3], v->regs[2], 0, PIPE_GEN); emit_ri(kc, OP_PRMT_I, d->regs[0], t0, 0x7640u, t1); return d; }
    if (strcmp(name, "mbar_init") == 0) {
        kc_ensure_tma_urs(kc); uint32_t umb = (uint32_t)kc->ur_tma4 + 1u, uv = kc->ur_tma2;
        emit_u32_to_ur(kc, args[0], umb, name); emit_u32_to_ur(kc, args[1], uv, name);
        emit_uiadd3_i(kc, uv, uv, 0x100000u, ISA_URZ, 1); emit_ushf_l_i(kc, uv + 1u, uv, 11u, ISA_URZ); emit_ushf_l_i(kc, uv, uv, 1u, ISA_URZ);
        CodeOp *sy = emit_bar_op(kc, OP_SYNCS_EXCH64, umb, 6u, 0u); sy->b = uv; op_add_ur(&sy->ureads, umb); op_add_ur(&sy->ureads, uv); op_add_ur(&sy->ureads, uv + 1u); return make_rz_val(kc); }
    if (strcmp(name, "mbar_arrive_tx") == 0) {
        kc_ensure_tma_urs(kc); uint32_t umb = (uint32_t)kc->ur_tma4 + 1u, rtx = ensure_gpr(kc, eval_expr(kc, args[1], NULL))->regs[0];
        emit_u32_to_ur(kc, args[0], umb, name); mark_war_r(kc, rtx, 8u);
        CodeOp *sy = emit_bar_op(kc, OP_SYNCS_ARRIVE_TX, umb, 6u, 0u); sy->b = rtx; op_add_ur(&sy->ureads, umb); op_add_r(&sy->reads, rtx); op_add_r(&sy->mem_addr_reads, rtx); return make_rz_val(kc); }
    if (strcmp(name, "mbar_wait_parity") == 0) {
        kc_ensure_tma_urs(kc); uint32_t umb = (uint32_t)kc->ur_tma4 + 1u, rp = eval_u32_int(kc, args[1], name), rp31 = tmp_r(kc, "u32");
        emit_u32_to_ur(kc, args[0], umb, name); emit_ri(kc, OP_SHF_L_I, rp31, rp, 31u, ISA_RZ);
        const char *lw = new_label(kc, "MB_WAIT"); emit_label(kc, lw);
        CodeOp *tw = emit_bar_op(kc, OP_SYNCS_TRYWAIT, 5u, 6u, 1u); tw->b = rp31; tw->c = umb; tw->var_lat = 1u;
        op_add_ur(&tw->ureads, umb); op_add_r(&tw->reads, rp31); op_add_r(&tw->mem_addr_reads, rp31); op_add_pr(&tw->pwrites, 5u);
        emit_bra(kc, lw, 5u, 1); return make_rz_val(kc); }
    if (strcmp(name, "tma_load_2d") == 0) {
        kc_ensure_tma_urs(kc); uint32_t u4 = kc->ur_tma4, u2 = kc->ur_tma2;
        if (kc->div_depth == 0u && expr_is_warp_uniform(kc, args[1]) && is_u64_expr(kc, args[1])) eval_ureg_64(kc, args[1], u2, u2 + 1u);
        else { Val *tp = eval_expr(kc, args[1], NULL); require_nregs(kc, tp, 2u, name); emit_r2ur(kc, u2, tp->regs[0]); emit_r2ur(kc, u2 + 1u, tp->regs[1]); }
        emit_u32_to_ur(kc, args[0], u4, name); emit_u32_to_ur(kc, args[4], u4 + 1u, name); emit_u32_to_ur(kc, args[2], u4 + 2u, name); emit_u32_to_ur(kc, args[3], u4 + 3u, name);
        CodeOp *tm = emit_bar_op(kc, OP_UTMALDG_2D, u4, 6u, 0u); tm->b = u2; tm->is_store = 1u;
        for (uint32_t k = 0u; k < 4u; ++k) op_add_ur(&tm->ureads, u4 + k);
        op_add_ur(&tm->ureads, u2); op_add_ur(&tm->ureads, u2 + 1u); return make_rz_val(kc); }
    return NULL; }
static Val *eval_call_inner(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, Val *hint) {
    int is_void = kc->void_call != 0u; kc->void_call = 0u;
    check_arity(kc, name, argc);
    if (is_sr_call(name)) return get_sr(kc, name, hint);
    Val *rv = eval_bar_intrinsic(kc, name, args, argc);
    if (rv != NULL || (rv = eval_train_tma_intrinsic(kc, name, args, hint, is_void)) != NULL) return rv;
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
        return make_rz_val(kc); }
    if (strcmp(name, "globaltimer_u64") == 0) {
        Val *d = dst_for(kc, "u64", hint, 0, 0);
        uint32_t hi2 = tmp_r(kc, "u32"), r3[3] = { d->regs[1], d->regs[0], hi2 }, sr3[3] = { ISA_SR_GLOBALTIMERHI, ISA_SR_GLOBALTIMERLO, ISA_SR_GLOBALTIMERHI };
        const char *lbl_retry = new_label(kc, "GT_RETRY");
        emit_label(kc, lbl_retry);
        for (int i = 0; i < 3; ++i) { CodeOp *gt = emit_bar_op(kc, OP_CS2R_GT, r3[i], 0u, 0u); gt->b = sr3[i]; gt->fixed_lat = 15u; op_add_r(&gt->writes, r3[i]); }
        emit_setp_r(kc, OP_ISETP_R, 5u, d->regs[1], hi2, ISA_CMP_NE, 1); emit_bra(kc, lbl_retry, 5u, 0);
        return d; }
    static const struct { const char *n; int is64; uint32_t ob; } kAtom[] = {
        {"atomg_add_u64", 1, ISA_ATOMG_ADD_64_GPU}, {"atomg_max_u64", 1, ISA_ATOMG_MAX_64_GPU},
        {"atomg_add_u32", 0, ISA_ATOMG_ADD_GPU}, {"atomg_max_u32", 0, ISA_ATOMG_MAX_GPU}, {"atomg_exch_u32", 0, ISA_ATOMG_EXCH_GPU}
    };
    for (size_t i = 0u; i < sizeof(kAtom) / sizeof(kAtom[0]); ++i) if (strcmp(name, kAtom[i].n) == 0) {
        Val *ptr = eval_expr(kc, args[0], NULL), *val = eval_expr(kc, args[1], NULL);
        if (kAtom[i].is64 && val->nregs == 1u) val = as_u64(kc, val);
        require_nregs(kc, ptr, 2u, name); require_nregs(kc, val, kAtom[i].is64 ? 2u : 1u, name);
        Val *d = dst_for(kc, kAtom[i].is64 ? "u64" : "u32", hint, 0, 0); set_recent_ptr(kc, ptr);
        if (kAtom[i].is64) mark_war_val(kc, val, 8u); else mark_war_r(kc, val->regs[0], 8u);
        CodeOp *op = emit_op(kc, OP_ATOMG_U32); op->a = d->regs[0]; op->b = ptr->regs[0]; op->c = val->regs[0]; op->d = kc->ur_desc; op->e = kAtom[i].ob;
        op_add_gptr(op, ptr, kc->ur_desc);
        if (kAtom[i].is64) op_add_rmem(op, val); else { op_add_r(&op->reads, val->regs[0]); op_add_r(&op->mem_addr_reads, val->regs[0]); }
        op_add_val(&op->writes, d); op->var_lat = 1u; op->is_store = 1u; return d; }
    if (strcmp(name, "atomg_cas_u64") == 0) {
        int32_t off = 0; Val *ptr = eval_addr_offset(kc, args[0], 1, &off), *cmpv = as_u64(kc, eval_expr(kc, args[1], NULL)), *val = as_u64(kc, eval_expr(kc, args[2], NULL));
        require_nregs(kc, ptr, 2u, name); Val *d = dst_for(kc, "u64", hint, 0, 0);
        mark_war_val(kc, ptr, 8u); mark_war_val(kc, cmpv, 8u); mark_war_val(kc, val, 8u);
        CodeOp *op = emit_op(kc, OP_ATOMG_CAS_U64); op->a = d->regs[0]; op->b = ptr->regs[0]; op->c = cmpv->regs[0]; op->d = val->regs[0]; op->offset = off;
        op_add_rmem(op, ptr); op_add_rmem(op, cmpv); op_add_rmem(op, val); op_add_val(&op->writes, d); op->var_lat = 1u; op->is_store = 1u; return d; }
    if (strcmp(name, "ballot") == 0) {
        uint32_t pred = eval_cond(kc, args[0], 2u); Val *d = dst_for(kc, "u32", hint, 0, 1);
        if (kc->div_depth == 0u && !(kc->warp_ret_div != 0u && kc->has_preexit)) { emit_bar_op(kc, OP_WARPSYNC_ALL, 0u, 0u, 0u)->flags = 1; }
        CodeOp *vt = emit_op(kc, OP_VOTE_ANY);
        vt->a = d->regs[0]; vt->b = pred; op_add_pr(&vt->preads, pred); op_add_r(&vt->writes, d->regs[0]); vt->fixed_lat = 13u; return d; }
    static const struct { const char *n, *vt; OpKind k; uint32_t imm; uint8_t hm, inf; } kUn[] = {
        {"popc", "u32", OP_POPC, 0u, 2u, 0u}, {"brev", "u32", OP_BREV, 0u, 2u, 0u}, {"bswap32", "u32", OP_PRMT_I, 0x0123u, 2u, 0u},
        {"u32_to_f32", "f32", OP_I2FP_U32, 0u, 0u, 0u}, {"bf16_lo", "f32", OP_SHF_L_I, 16u, 0u, 0u}, {"bf16_to_f32", "f32", OP_SHF_L_I, 16u, 0u, 0u},
        {"fabsf", "f32", OP_LOP3_I, 0x7FFFFFFFu, 0u, 1u}, {"bf16_hi", "f32", OP_LOP3_I, 0xFFFF0000u, 0u, 0u},
        {"f32_to_bf16", "u32", OP_F2FP_BF16_PACK, 0u, 1u, 1u}, {"rcp", "f32", OP_MUFU, ISA_MUFU_RCP, 0u, 1u},
        {"rsqrt", "f32", OP_MUFU, ISA_MUFU_RSQ, 0u, 1u}, {"exp2_ftz", "f32", OP_MUFU, ISA_MUFU_EX2, 0u, 1u},
        {"lg2_ftz", "f32", OP_MUFU, ISA_MUFU_LG2, 0u, 1u}, {"sin_ftz", "f32", OP_MUFU, ISA_MUFU_SIN, 0u, 1u}, {"cos_ftz", "f32", OP_MUFU, ISA_MUFU_COS, 0u, 1u} };
    for (size_t i = 0u; i < sizeof(kUn) / sizeof(kUn[0]); ++i) { if (strcmp(name, kUn[i].n) == 0) {
        uint32_t ar = kUn[i].inf ? eval_f32_arg(kc, args[0], name) : eval_u32_int(kc, args[0], name); Val *d = dst_for(kc, kUn[i].vt, hint, kUn[i].hm == 1u, kUn[i].hm == 2u); OpKind k = kUn[i].k;
        if (k == OP_MUFU) { emit_mufu(kc, d->regs[0], ar, kUn[i].imm); }
        else if (k == OP_POPC || k == OP_BREV || k == OP_I2FP_U32) { emit_r1(kc, k, d->regs[0], ar, 0, k != OP_I2FP_U32, PIPE_GEN); }
        else if (k == OP_LOP3_I) { emit_lop3_i(kc, d->regs[0], ar, kUn[i].imm, 0xC0u, PIPE_LOP3); }
        else if (k == OP_F2FP_BF16_PACK) { emit_r2(kc, k, d->regs[0], ISA_RZ, ar, 0, PIPE_GEN); }
        else { emit_ri(kc, k, d->regs[0], ar, kUn[i].imm, ISA_RZ); }
        return d; } }
    static const struct { const char *n, *vt; OpKind k; int fl, any_s; } kBin[] = {
        {"maxf", "f32", OP_FMNMX_R, 1, 0}, {"minf", "f32", OP_FMNMX_R, 0, 0},
        {"pack_bf16x2", "u32", OP_F2FP_BF16_PACK, 0, 1}, {"cvt_f32x2_e4m3x2", "u32", OP_F2FP_E4M3_PACK, 0, 1}, {"cvt_f32x2_e2m1x2", "u32", OP_F2FP_E2M1_PACK, 0, 1}, {"pack_u16x2", "u32", OP_PRMT_I, 0, 1} };
    for (size_t i = 0u; i < sizeof(kBin) / sizeof(kBin[0]); ++i) { if (strcmp(name, kBin[i].n) == 0) {
        int inf = kBin[i].k != OP_PRMT_I;
        uint32_t ar = inf ? eval_f32_arg(kc, args[0], name) : eval_u32_int(kc, args[0], name), br = inf ? eval_f32_arg(kc, args[1], name) : eval_u32_int(kc, args[1], name);
        Val *d = dst_for(kc, kBin[i].vt, hint, kBin[i].any_s, 0);
        if (kBin[i].k == OP_PRMT_I) { emit_ri(kc, OP_PRMT_I, d->regs[0], ar, 0x5410u, br); }
        else if (kBin[i].k == OP_FMNMX_R) { emit_r2(kc, OP_FMNMX_R, d->regs[0], ar, br, kBin[i].fl, PIPE_GEN); }
        else { emit_r2(kc, kBin[i].k, d->regs[0], br, ar, 0, PIPE_GEN); }
        return d; } }
    if (strcmp(name, "ctz") == 0) {
        uint32_t ar = eval_u32_int(kc, args[0], name), tmp = tmp_r(kc, "u32"); Val *d = dst_for(kc, "u32", hint, 0, 1);
        emit_r1(kc, OP_BREV, tmp, ar, 0, 1, PIPE_GEN); emit_r1(kc, OP_FLO_U32_SH, d->regs[0], tmp, 0, 1, PIPE_GEN); return d; }
    if (strcmp(name, "bswap64") == 0) {
        Val *a = as_u64(kc, eval_expr(kc, args[0], NULL)), *d = dst_for(kc, "u64", hint, 0, 0); uint32_t t0 = tmp_r(kc, "u32");
        emit_ri(kc, OP_PRMT_I, t0, a->regs[1], 0x0123u, ISA_RZ); emit_ri(kc, OP_PRMT_I, d->regs[1], a->regs[0], 0x0123u, ISA_RZ); emit_mov_r(kc, d->regs[0], t0); return d; }
    if (strcmp(name, "u64_pack") == 0) return emit_pack_args(kc, "u64", args, 2u, hint, name);
    if (strcmp(name, "u64_lo") == 0 || strcmp(name, "u64_hi") == 0) return make_lane_val(kc, as_u64(kc, eval_expr(kc, args[0], NULL)), strcmp(name, "u64_hi") == 0);
    if (strcmp(name, "u32_to_u64") == 0) return as_u64(kc, eval_expr(kc, args[0], NULL));
    if (strcmp(name, "mul_wide_u32") == 0) {
        Val *mw = try_eval_mul_wide_pair(kc, args[0], args[1], 1ull, NULL, hint);
        if (mw == NULL) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "mul_wide_u32 expects 32-bit unsigned operands"); }
        return mw; }
    if (strcmp(name, "ldgsts128") == 0) {
        SmemEntry *se = smem_lookup(kc, args[0]); Skl2MetaVal ic; int has_ic = try_val_int(kc, args[1], &ic), goff = 0;
        Val *ptr = eval_addr_offset(kc, args[2], 2, &goff); require_nregs(kc, ptr, 2u, name); uint32_t rsm = tmp_r(kc, "u32");
        if (has_ic) {
            uint64_t cap_b = (uint64_t)se->count * (uint64_t)se->elem_bytes;
            if (ic.is_u64 || ic.ival < 0 || cap_b < 16ull || (uint64_t)ic.ival > (cap_b - 16ull) / (uint64_t)se->elem_bytes) { skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "ldgsts128 shared index %" PRId64 " out of bounds for '%s'", ic.ival, args[0]->sval); }
            emit_mov_i(kc, rsm, (uint32_t)check_smem_off(kc, (int64_t)se->offset + ic.ival * (int64_t)se->elem_bytes, name));
        } else { emit_mul_u32_const(kc, rsm, eval_expr(kc, args[1], NULL)->regs[0], se->elem_bytes); if (se->offset != 0u) { emit_ri(kc, OP_IADD3_I, rsm, rsm, se->offset, ISA_RZ); } }
        emit_ldgsts(kc, OP_LDGSTS128, rsm, ptr, goff, ISA_PT)->f = pack_smem_f(kc, se->sym_id, expr_smem_priv(kc, args[1]), args[1], 0); return make_rz_val(kc); }
    if (strcmp(name, "ldgsts128_z") == 0 || strcmp(name, "ldgsts128_addr") == 0 || strcmp(name, "ldgsts32") == 0) {
        int is32 = strcmp(name, "ldgsts32") == 0, goff = 0; uint32_t sym = expr_smem_sym(kc, args[0]), priv = expr_smem_priv_n(kc, args[0], is32 ? 4u : 16u);
        uint32_t rsm = ensure_gpr(kc, eval_expr(kc, args[0], NULL))->regs[0], zp = ISA_PT; Val *ptr = eval_addr_offset(kc, args[1], 2, &goff); require_nregs(kc, ptr, 2u, name);
        if (strcmp(name, "ldgsts128_z") == 0) { Skl2MetaVal zc; if (!(try_val_int(kc, args[2], &zc) && zc.ival == 1)) { zp = eval_cond(kc, args[2], 1u + (kc->zpred++ & 3u)); } }
        emit_ldgsts(kc, is32 ? OP_LDGSTS32 : OP_LDGSTS128, rsm, ptr, goff, zp)->f = pack_smem_f(kc, sym, priv, args[0], 1); return make_rz_val(kc); }
    static const struct { const char *n, *vt; OpKind k; uint32_t wb; int fl, any_s; } kLdsAddr[] = {
        {"ldsm_x4", "u32x4", OP_LDSM_X4, 0u, 0, 0}, {"ldsm_x4_t", "u32x4", OP_LDSM_X4, 0u, 1, 0}, {"ldsm_x2", "u32x2", OP_LDSM_X2, 0u, 0, 0},
        {"lds32_addr", "u32", OP_LDS_W, 0x08000800u, 0, 1}, {"lds8_addr", "u32", OP_LDS_W, 0x08000000u, 0, 1}, {"lds128_addr", "u32x4", OP_LDS_W, 0x08000C00u, 0, 0} };
    for (size_t i = 0u; i < sizeof(kLdsAddr) / sizeof(kLdsAddr[0]); ++i) {
        if (strcmp(name, kLdsAddr[i].n) == 0) {
            uint32_t nb = kLdsAddr[i].wb == 0x08000800u ? 4u : (kLdsAddr[i].wb == 0x08000000u ? 1u : 16u), sym = expr_smem_sym(kc, args[0]), priv = kLdsAddr[i].k == OP_LDS_W ? expr_smem_priv_n(kc, args[0], nb) : 0u;
            int32_t soff = 0; uint32_t ra = eval_raw_smem_addr(kc, args[0], NULL, &soff); Val *d = dst_for(kc, kLdsAddr[i].vt, hint, kLdsAddr[i].any_s, 0);
            CodeOp *op = emit_op(kc, kLdsAddr[i].k); op->a = d->regs[0]; op->b = ra; op->flags = kLdsAddr[i].fl; op->offset = soff; op->f = pack_smem_f(kc, sym, priv, args[0], 1);
            if (kLdsAddr[i].k == OP_LDS_W) { op->c = kc->ur_cga; op->d = kLdsAddr[i].wb; op_add_ur(&op->ureads, kc->ur_cga); }
            op_add_r(&op->reads, ra); op_add_r(&op->mem_addr_reads, ra); op_add_val(&op->writes, d); op->var_lat = 1u; mark_war_r(kc, ra, 8u); return d; } }
    if (strcmp(name, "prmt_i") == 0) {
        uint32_t lo = eval_u32_int(kc, args[0], name), hi = eval_u32_int(kc, args[1], name), sel = (uint32_t)(const_int(kc, args[2], "prmt_i selector") & 0xFFFF);
        Val *d = dst_for(kc, "u32", hint, 1, 0); emit_ri(kc, OP_PRMT_I, d->regs[0], lo, sel, hi); return d; }
    if (strcmp(name, "hmma16816_bf16") == 0 || strcmp(name, "hmma1688_tf32") == 0 || strcmp(name, "qmma_mxf8_e4m3") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0 || strcmp(name, "omma_mxf4") == 0) {
        int is_hmma = name[0] == 'h'; Val *a = eval_expr(kc, args[0], NULL), *b = eval_expr(kc, args[1], NULL); Skl2MetaVal cmv;
        Val *c = (!is_hmma && try_val_int(kc, args[2], &cmv) && cmv.ival == 0) ? NULL : eval_expr(kc, args[2], NULL);
        Val *sa = is_hmma ? NULL : ensure_gpr(kc, eval_expr(kc, args[3], NULL)), *sb = is_hmma ? NULL : ensure_gpr(kc, eval_expr(kc, args[4], NULL));
        require_nregs(kc, a, 4u, name); require_nregs(kc, b, 2u, name); if (c != NULL) { require_nregs(kc, c, 4u, name); }
        uint32_t ur_s = ISA_URZ;
        if (!is_hmma) {
            require_nregs(kc, sa, 1u, name); require_nregs(kc, sb, 1u, name);
            int64_t ba = argc > 5u ? const_int_range(kc, args[5], 0, 3, "mma ba") : 0, bb = argc > 6u ? const_int_range(kc, args[6], 0, 3, "mma bb") : 0;
            uint32_t sel_imm = (uint32_t)(((bb & 3) << 3) | (ba & 3)), slot = (uint32_t)(((bb & 3) << 2) | (ba & 3));
            if (sel_imm != 0u) { if (kc->mma_sel_ur[slot] == 0u) { int su = kc_alloc_ur(kc, 1u, 1u, 6u, 1); if (su < 0) skl2_fail(kc->err, "E_REG_SPILL", kc->file, kc->cur_line, "uniform register exhausted for mma_sel"); uint32_t idx = kc->mma_sel_count++; kc->mma_sel_ur[slot] = kc->mma_sel_urs[idx] = (uint8_t)su; kc->mma_sel_imms[idx] = sel_imm; } ur_s = kc->mma_sel_ur[slot]; } }
        Val *d = dst_for(kc, "f32x4", hint, 0, 0); CodeOp *op = emit_op(kc, is_hmma ? OP_HMMA : (strcmp(name, "omma_mxf4") == 0 ? OP_OMMA_SF : OP_QMMA_SF));
        op->a = d->regs[0]; op->b = a->regs[0]; op->c = b->regs[0]; op->d = c ? c->regs[0] : ISA_RZ; op->flags = (strcmp(name, "hmma1688_tf32") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0) ? 1 : 0;
        if (!is_hmma) { op->e = sa->regs[0]; op->f = sb->regs[0]; op->imm = ur_s; op_add_r(&op->reads, sa->regs[0]); op_add_r(&op->reads, sb->regs[0]); op_add_ur(&op->ureads, ur_s); }
        op_add_val(&op->reads, a); op_add_val(&op->reads, b); if (c != NULL) { op_add_val(&op->reads, c); }
        op_add_val(&op->writes, d); op->fixed_lat = 28u; op->pipe = PIPE_MMA; mark_war_val(kc, a, is_hmma ? 12u : 20u); mark_war_val(kc, b, is_hmma ? 12u : 20u);
        if (!is_hmma) { mark_war_r(kc, sa->regs[0], 20u); mark_war_r(kc, sb->regs[0], 20u); } return d; }
    if (strcmp(name, "cluster_lds32") == 0) {
        if (!kc->kdef->has_cluster) { skl2_fail(kc->err, "E_ATTR", kc->file, kc->cur_line, "cluster_lds32() requires @cluster(...) on kernel '%s'", kc->kdef->name); }
        SmemEntry *se = smem_lookup(kc, args[0]); if (se->elem_bytes != 4u) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cluster_lds32 expects 32-bit shared array element, got %s", se->vtype); }
        uint32_t rk = eval_expr(kc, args[1], NULL)->regs[0], idx = eval_expr(kc, args[2], NULL)->regs[0], r_off = tmp_r(kc, "u32");
        Val *addr = alloc_val(kc, "u64", 1, NULL), *d = dst_for(kc, se->vtype, hint, 1, 0);
        emit_mul_u32_const(kc, r_off, idx, se->elem_bytes); if (se->offset != 0u) { emit_ri(kc, OP_IADD3_I, r_off, r_off, se->offset, ISA_RZ); }
        emit_ri(kc, OP_SHF_L_I, addr->regs[0], rk, 24u, ISA_RZ); emit_r3(kc, OP_IADD3_R, addr->regs[0], addr->regs[0], r_off, ISA_RZ, 0, PIPE_GEN);
        CodeOp *o4 = emit_op(kc, OP_S2UR); o4->a = 7u; o4->b = ISA_SR_SWINHI; op_add_ur(&o4->uwrites, 7u); o4->var_lat = 1u;
        CodeOp *o5 = emit_op(kc, OP_MOV_U); o5->a = addr->regs[1]; o5->b = 7u; op_add_ur(&o5->ureads, 7u); op_add_r(&o5->writes, addr->regs[1]);
        set_recent_ptr(kc, addr); CodeOp *o6 = emit_op(kc, OP_LD_GEN32); o6->a = d->regs[0]; o6->b = addr->regs[0]; o6->c = kc->ur_desc;
        op_add_gptr(o6, addr, kc->ur_desc); op_add_val(&o6->writes, d); o6->var_lat = 1u; return d; }
    if (strcmp(name, "ptr_add") == 0) { return eval_ptr_add(kc, args, hint); }
    const LoadSpec *ls = find_load_spec(name); if (ls != NULL) { Val *d = (hint != NULL && hint->nregs == type_regs(ls->vtype)) ? hint : alloc_val(kc, ls->vtype, 1, NULL); emit_load_call(kc, name, args, d, -1, 0u); return d; }
    if (is_store_intrinsic(name)) { emit_store(kc, name, args, argc, kc->pred_store ? (uint32_t)(kc->pred_store - 1u) : ISA_PT); return make_rz_val(kc); }
    if (strcmp(name, "param_u32") == 0 || strcmp(name, "param_f32") == 0 || strcmp(name, "param_u64") == 0) {
        if (args[0]->kind != EXPR_IDENT || !skl2_map_has(&kc->param_offsets, args[0]->sval)) { skl2_fail(kc->err, "E_UNDEF", kc->file, kc->cur_line, "undefined blob parameter"); }
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, args[0]->sval);
        uint32_t width = strcmp(name, "param_u64") == 0 ? 64u : 32u, wb = width / 8u, coff = ps->c_off, raddr = ISA_RZ; int align8 = 1; Skl2MetaVal omv;
        if (try_val_num(kc, args[1], &omv) || args[1]->kind == EXPR_STR) {
            int64_t boff = const_int(kc, args[1], "param offset");
            if (boff < 0 || (uint64_t)boff + wb > ps->pbytes || ((uint64_t)boff % wb) != 0u) { skl2_fail(kc->err, "E_PARAM_BOUNDS", kc->file, kc->cur_line, "%s offset %" PRId64 " out of bounds or misaligned for %s (%uB)", name, boff, args[0]->sval, ps->pbytes); }
            coff += (uint32_t)boff;
        } else {
            int64_t c_off = 0; const Skl2Expr *be = split_smem_idx(kc, args[1], 1u, &c_off);
            if (be != NULL && c_off >= 0 && ((uint64_t)c_off % 4u) == 0u && (uint64_t)c_off + wb <= ps->pbytes && coff + (uint32_t)c_off + wb <= 0x10000u) { coff += (uint32_t)c_off; } else { be = args[1]; }
            const Skl2Expr *ae = be->kind == EXPR_TERNARY ? (try_val_int(kc, be->b, &omv) && (omv.ival & 7) == 0 ? be->c : (try_val_int(kc, be->c, &omv) && (omv.ival & 7) == 0 ? be->b : NULL)) : be;
            align8 = ae != NULL && ae->kind == EXPR_BIN && ((strcmp(ae->op, "<<") == 0 && try_val_int(kc, ae->b, &omv) && omv.ival >= 3) || (strcmp(ae->op, "*") == 0 && ((try_val_int(kc, ae->a, &omv) && (omv.ival & 7) == 0) || (try_val_int(kc, ae->b, &omv) && (omv.ival & 7) == 0))));
            Val *ov = eval_expr(kc, be, NULL); if (ov->nregs != 1u || strcmp(ov->vtype, "f32") == 0) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "%s dynamic offset must be 32-bit integer", name); }
            raddr = ov->regs[0]; }
        Val *d = dst_for(kc, name + 6, hint, 0, 0);
        int ur = (kc->kdef->regs >= 16u && raddr == ISA_RZ && align8 && coff < 0x8000u && ((width == 32u && (coff & 3u) == 0u) || (width == 64u && (coff & 7u) == 0u))) ? kc_get_uni(kc, 1u, coff, (uint8_t)(width >> 5u)) : -1;
        if (ur >= 0) { for (uint8_t k = 0u; k < d->nregs; ++k) { emit_mov_u(kc, d->regs[k], (uint32_t)ur + k); } } else { emit_ldc(kc, d, coff, width, raddr, align8); }
        return d; }
    static const struct { const char *n, *vt; uint32_t eb; int is128; } kDynLds[] = {
        {"dyn_lds32", "u32", 4u, 0}, {"dyn_lds32_f32", "f32", 4u, 0}, {"dyn_lds32_bf32", "u32", 1u, 0}, {"dyn_lds128", "u32x4", 4u, 1}, {"dyn_lds128_f32", "f32x4", 4u, 1} };
    for (size_t i = 0u; i < 5u; ++i) { if (strcmp(name, kDynLds[i].n) == 0) { kc->uses_dyn_smem = 1u; return emit_smem_load(kc, (kc->smem_bytes + 15u) & ~15u, kDynLds[i].eb, 0u, args[0], dst_for(kc, kDynLds[i].vt, hint, !kDynLds[i].is128, 0), kDynLds[i].is128, 0); } }
    if (strcmp(name, "lo_u32x2") == 0 || strcmp(name, "hi_u32x2") == 0) {
        Val *v = eval_expr(kc, args[0], NULL); if (v->nregs < 4u) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "%s expects >=4-reg value, got %s (%u regs)", name, v->vtype, (unsigned)v->nregs); }
        Val *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); int off = name[0] == 'l' ? 0 : 2; r->vtype = "u32x2"; r->nregs = 2u; r->regs[0] = v->regs[off]; r->regs[1] = v->regs[off + 1]; return r; }
    if (strcmp(name, "smem_base") == 0 || strcmp(name, "dyn_smem_base") == 0) {
        int is_dyn = strcmp(name, "dyn_smem_base") == 0; if (is_dyn) kc->uses_dyn_smem = 1u;
        Val *d = dst_for(kc, "u32", hint, 0, 1); emit_mov_i(kc, d->regs[0], !is_dyn ? smem_lookup(kc, args[0])->offset : ((kc->smem_bytes + 15u) & ~15u)); return d; }
    if (strcmp(name, "lds128") == 0 || strcmp(name, "lds64") == 0 || strcmp(name, "lds32") == 0) {
        SmemEntry *se = smem_lookup(kc, args[0]); int is128 = strcmp(name, "lds128") == 0, is64 = strcmp(name, "lds64") == 0;
        const char *vt = is128 ? (strcmp(se->vtype, "f32") == 0 ? "f32x4" : "u32x4") : (is64 ? (strcmp(se->vtype, "u64") == 0 ? "u64" : "u32x2") : se->vtype);
        return emit_smem_load(kc, se->offset, se->elem_bytes, se->sym_id, args[1], dst_for(kc, vt, hint, !is128 && !is64, 0), is128, is64); }
    if (strcmp(name, "fma") == 0) { Val *d = dst_for(kc, "f32", hint, 0, 0); emit_fma_into(kc, args, d, 0); return d; }
    if (strcmp(name, "fmul_rz") == 0) {
        Skl2MetaVal fc; if (!try_eval_num(kc, args[1], &fc)) { skl2_fail(kc->err, "E_CONST", kc->file, kc->cur_line, "fmul_rz scale must be a compile-time constant"); }
        Val *d = dst_for(kc, "f32", hint, 0, 0); emit_fp_i(kc, OP_FMUL_I, d->regs[0], eval_expr(kc, args[0], NULL)->regs[0], fc.kind == META_FLOAT ? fc.fval : (double)fc.ival, ISA_RZ, 1, PIPE_FP32); return d; }
    if (strcmp(name, "expf_fast") == 0) {
        uint32_t ar = eval_expr(kc, args[0], NULL)->regs[0], sc = tmp_r(kc, "f32"); Val *d = dst_for(kc, "f32", hint, 0, 0);
        emit_fp_i(kc, OP_FMUL_I, sc, ar, 1.4426950408889634, ISA_RZ, 0, PIPE_FP32); emit_mufu(kc, d->regs[0], sc, ISA_MUFU_EX2); return d; }
    if (strcmp(name, "silu") == 0) {
        uint32_t xr = eval_expr(kc, args[0], NULL)->regs[0], t0 = tmp_r(kc, "f32"), t1 = tmp_r(kc, "f32"), t2 = tmp_r(kc, "f32"), t3 = tmp_r(kc, "f32"); Val *d = dst_for(kc, "f32", hint, 0, 0);
        emit_fp_i(kc, OP_FMUL_I, t0, xr, -1.4426950408889634, ISA_RZ, 0, PIPE_FP32); emit_mufu(kc, t1, t0, ISA_MUFU_EX2);
        emit_fp_i(kc, OP_FADD_I, t2, t1, 1.0, ISA_RZ, 0, PIPE_FP32); emit_mufu(kc, t3, t2, ISA_MUFU_RCP); emit_r2(kc, OP_FMUL_R, d->regs[0], xr, t3, 0, PIPE_FP32); return d; }
    if (strcmp(name, "u32_as_f32") == 0 || strcmp(name, "f32_as_u32") == 0) {
        Val ih; if (hint != NULL && hint->nregs == 1u) { ih = *hint; ih.vtype = strcmp(name, "u32_as_f32") == 0 ? "u32" : "f32"; hint = &ih; }
        Val *v = eval_expr(kc, args[0], hint), *r = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); *r = *v; r->vtype = strcmp(name, "u32_as_f32") == 0 ? "f32" : "u32"; return r; }
    if ((rv = eval_fp_cvt(kc, name, args, hint)) != NULL) { return rv; }
    if (strcmp(name, "pack_u32x2") == 0 || strcmp(name, "pack_u32x4") == 0 || strcmp(name, "pack_f32x4") == 0 || strcmp(name, "pack_u32x8") == 0) { return emit_pack_args(kc, name + 5, args, (uint8_t)argc, hint, name); }
    if ((rv = eval_shfl_reduce(kc, name, args, hint)) != NULL) { return rv; }
    skl2_fail(kc->err, "E_INTRINSIC", kc->file, kc->cur_line, "unknown intrinsic '%s'", name); return NULL; }
static Val *eval_call(KernelCompiler *kc, const char *name, Skl2Expr *const *args, size_t argc, Val *hint) {
    int prev_cs = kc->ctx_sgn; kc->ctx_sgn = -1;
    Val *r = eval_call_inner(kc, name, args, argc, hint);
    kc->ctx_sgn = prev_cs; return r; }
static Val *eval_ternary(KernelCompiler *kc, const Skl2Expr *e, Val *hint) {
    Skl2MetaVal cv, tc, fc;
    if (skl2_try_eval_meta(kc->a, e->a, &kc->consts, &cv) ||
        (try_val_num(kc, e->a, &cv) && expr_is_fast_alu(kc, e->b) && expr_is_fast_alu(kc, e->c)))
        return eval_expr(kc, meta_truthy(&cv) ? e->b : e->c, hint);
    int has_tc = try_val_num(kc, e->b, &tc), has_fc = try_val_num(kc, e->c, &fc);
    if (has_tc && !is_wide_int(&tc) && (!has_fc || (!is_wide_int(&fc) && ((fc.kind == META_FLOAT ? isa_f32_bits(fc.fval) : (uint32_t)fc.ival) == 0u)))) {
        Val *fv = eval_expr(kc, e->c, NULL); check_f32_const_mix(kc, fv->vtype, &tc, "ternary");
        if (strcmp(fv->vtype, "u64") != 0 && fv->nregs == 1u) {
            const char *rt = (has_fc && fv->regs[0] == ISA_RZ && tc.kind == META_FLOAT) ? "f32" : ((strcmp(fv->vtype, "f32") != 0 && (is_i32_expr(kc, e->b) || (tc.kind == META_INT && !tc.explicit_u && tc.ival < 0))) ? "i32" : fv->vtype);
            Val *d = dst_for(kc, rt, hint, 0, 0);
            emit_cond_sel(kc, e->a, d->regs, 1u, 1, NULL, strcmp(rt, "f32") == 0 ? isa_f32_bits(tc.fval) : (uint32_t)((uint64_t)tc.ival & 0xFFFFFFFFu), 0, fv->regs, 0u);
            return d; }
        Val *tv = tc.kind == META_FLOAT ? eval_expr(kc, e->b, NULL) : const_u64(kc, tc.ival), *d = dst_for(kc, "u64", hint, 0, 0);
        fv = as_u64(kc, fv); emit_cond_sel(kc, e->a, d->regs, d->nregs, 0, tv->regs, 0u, 0, fv->regs, 0u); return d; }
    Val *tv = eval_expr(kc, e->b, NULL);
    if (has_fc) { check_f32_const_mix(kc, tv->vtype, &fc, "ternary"); }
    int fc64 = has_fc && is_wide_int(&fc);
    if (has_fc && strcmp(tv->vtype, "u64") != 0 && !fc64 && tv->nregs == 1u) {
        const char *rt = (strcmp(tv->vtype, "f32") != 0 && (is_i32_expr(kc, e->c) || (fc.kind == META_INT && !fc.explicit_u && fc.ival < 0))) ? "i32" : tv->vtype;
        Val *d = dst_for(kc, rt, hint, 0, 0);
        emit_cond_sel(kc, e->a, d->regs, 1u, 0, tv->regs, 0u, 1, NULL, strcmp(rt, "f32") == 0 ? isa_f32_bits(fc.fval) : (uint32_t)((uint64_t)fc.ival & 0xFFFFFFFFu));
        return d; }
    Val *fv = (has_fc && (strcmp(tv->vtype, "u64") == 0 || fc64)) ? const_u64(kc, fc.ival) : eval_expr(kc, e->c, NULL);
    if ((strcmp(tv->vtype, "f32") == 0) != (strcmp(fv->vtype, "f32") == 0))
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "ternary branches mix %s and %s", tv->vtype, fv->vtype);
    Val *d = (strcmp(tv->vtype, "u64") == 0 || strcmp(fv->vtype, "u64") == 0) ? (tv = as_u64(kc, tv), fv = as_u64(kc, fv), dst_for(kc, "u64", hint, 0, 0))
                                                                                : dst_for(kc, (strcmp(tv->vtype, "i32") == 0 || strcmp(fv->vtype, "i32") == 0) ? "i32" : tv->vtype, hint, 0, 0);
    emit_cond_sel(kc, e->a, d->regs, d->nregs, 0, tv->regs, 0u, 0, fv->regs, 0u);
    return d;
}
static Val *eval_expr(KernelCompiler *kc, const Skl2Expr *e, Val *hint) {
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval);
        if (v != NULL) {
            if (v->unset_mask != 0u) fail_uninit(kc, e->sval);
            if (hint == NULL && v->nregs == 1u && v->has_cval && (strcmp(v->vtype, "f32") == 0 ? (v->cval.kind == META_FLOAT && isa_f32_bits(v->cval.fval) == 0u) : (v->cval.kind == META_INT && v->cval.ival == 0))) return make_typed_rz(kc, v->vtype);
            return v->is_ureg ? materialize_ureg(kc, v, hint) : v; }
        if (skl2_map_has(&kc->param_offsets, e->sval)) return get_param(kc, e->sval, hint); }
    Skl2MetaVal cval;
    if (try_val_num(kc, e, &cval)) {
        if (cval.kind == META_FLOAT) {
            uint32_t fb = isa_f32_bits(cval.fval);
            if (hint == NULL && fb == 0u) return make_typed_rz(kc, "f32");
            Val *d = dst_for(kc, "f32", hint, 0, 0); emit_mov_i(kc, d->regs[0], fb); return d; }
        int need64 = (hint != NULL && strcmp(hint->vtype, "u64") == 0) || is_wide_int(&cval);
        uint32_t lo = (uint32_t)((uint64_t)cval.ival & 0xFFFFFFFFu);
        if (!need64 && hint == NULL && lo == 0u) return make_typed_rz(kc, "u32");
        Val *d = need64 ? dst_for(kc, "u64", hint, 0, 0) : dst_for(kc, "u32", hint, 0, 1);
        emit_mov_i(kc, d->regs[0], lo);
        if (d->nregs == 2u) emit_mov_i(kc, d->regs[1], (uint32_t)(((uint64_t)cval.ival >> 32u) & 0xFFFFFFFFu));
        return d; }
    if (e->kind == EXPR_IDENT) check_undef(kc, e->sval);
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) {
        Val *base = e->a->kind == EXPR_IDENT ? lookup_var(kc, e->a->sval) : NULL; int is_var = base != NULL;
        if (!is_var) base = eval_expr(kc, e->a, NULL);
        uint32_t idx = vec_idx(kc, base, e->kind == EXPR_FIELD, e->sval, e->b);
        if (is_var && (base->unset_mask & (uint8_t)(1u << idx)) != 0u) fail_uninit(kc, e->a->sval);
        Val *lv = make_lane_val(kc, base, idx); return lv->is_ureg ? materialize_ureg(kc, lv, hint) : lv; }
    if (e->kind == EXPR_TERNARY) { return eval_ternary(kc, e, hint); }
    if (e->kind == EXPR_UN) {
        Val *v = eval_expr(kc, e->a, NULL), *d = dst_for(kc, v->vtype, hint, 0, 0);
        if (strcmp(e->op, "-") == 0) {
            if (strcmp(v->vtype, "f32") == 0) { emit_lop3_i(kc, d->regs[0], v->regs[0], 0x80000000u, 0x3Cu, PIPE_GEN); }
            else if (strcmp(v->vtype, "u64") == 0) { emit_iadd64(kc, d, NULL, v, 2); }
            else { emit_r3(kc, OP_IADD3_R, d->regs[0], ISA_RZ, v->regs[0], ISA_RZ, 2, PIPE_GEN); }
        } else if (strcmp(e->op, "~") == 0) {
            if (strcmp(v->vtype, "f32") == 0) { skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "bitwise '~' cannot be applied to f32"); }
            for (uint8_t i = 0u; i < d->nregs; ++i) { emit_lop3_i(kc, d->regs[i], v->regs[i], 0u, 0x0Fu, PIPE_GEN); }
        } else { skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported runtime unary op '%s'", e->op); }
        return d; }
    if (e->kind == EXPR_BIN) { return eval_bin(kc, e->op, e->a, e->b, hint); }
    if (e->kind == EXPR_CALL) { return eval_call(kc, e->sval, e->args, e->arg_count, hint); }
    skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported expr kind"); return NULL; }
static Val *eval_into(KernelCompiler *kc, const Skl2Expr *e, Val *dst) {
    if (dst->is_ureg) {
        Skl2MetaVal uc; if (try_val_num(kc, e, &uc)) check_f32_const_mix(kc, dst->vtype, &uc, "assignment");
        if (is_f32_expr(kc, e) || (dst->nregs == 1u && is_u64_expr(kc, e))) skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign incompatible value to %s ureg", dst->vtype);
        if (dst->nregs == 2u) eval_ureg_64(kc, e, dst->urs[0], dst->urs[1]); else eval_ureg_32(kc, e, dst->urs[0]);
        return dst; }
    if (e->kind == EXPR_CALL && find_load_spec(e->sval) != NULL) { check_arity(kc, e->sval, e->arg_count); emit_load_call(kc, e->sval, e->args, dst, -1, 0u); return dst; }
    if (e->kind == EXPR_CALL && strcmp(e->sval, "fma") == 0) { check_arity(kc, "fma", e->arg_count); emit_fma_into(kc, e->args, dst, 1); return dst; }
    Skl2MetaVal cval; if (try_val_num(kc, e, &cval)) { check_f32_const_mix(kc, dst->vtype, &cval, "assignment"); }
    Val *val = eval_expr(kc, e, dst);
    int widened = strcmp(dst->vtype, "u64") == 0 && val->nregs == 1u && strcmp(val->vtype, "f32") != 0, same = (val->nregs == dst->nregs);
    if ((val->nregs != dst->nregs && !widened) || (dst->nregs == 1u && val->nregs == 1u && (strcmp(dst->vtype, "f32") == 0) != (strcmp(val->vtype, "f32") == 0))) {
        skl2_fail(kc->err, "E_TYPE", kc->file, kc->cur_line, "cannot assign %s value to %s", val->vtype, dst->vtype); }
    for (uint8_t i = 0u; same && i < dst->nregs; ++i) { if (val->regs[i] != dst->regs[i]) { same = 0; } }
    if (!same) {
        uint8_t n = val->nregs < dst->nregs ? val->nregs : dst->nregs;
        for (uint8_t i = 0u; i < n; ++i) { emit_mov_lane(kc, dst->regs[i], val->regs[i]); }
        if (dst->nregs == 2u && val->nregs == 1u) {
            if (strcmp(val->vtype, "i32") == 0 && val->regs[0] != ISA_RZ) { emit_shf_r_i(kc, dst->regs[1], 31u, val->regs[0], 1); } else { emit_mov_i(kc, dst->regs[1], 0u); } } }
    return dst; }
static Val *eval_lvalue(KernelCompiler *kc, const Skl2Expr *e, Val **out_root, int *out_lane) {
    if (e->kind == EXPR_IDENT) {
        Val *v = lookup_var(kc, e->sval);
        if (v != NULL) { if (out_root) { *out_root = v; } if (out_lane) { *out_lane = -1; } return v; }
        if (skl2_map_has(&kc->param_offsets, e->sval)) { skl2_fail(kc->err, "E_ASSIGN_PARAM", kc->file, kc->cur_line, "cannot assign to kernel parameter '%s'", e->sval); }
        check_undef(kc, e->sval); }
    if (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) {
        Val *root = NULL, *base = eval_lvalue(kc, e->a, &root, NULL);
        uint32_t idx = vec_idx(kc, base, e->kind == EXPR_FIELD, e->sval, e->b);
        if (out_root) { *out_root = root; } if (out_lane) { *out_lane = (int)idx; }
        return make_lane_val(kc, base, idx); }
    skl2_fail(kc->err, "E_SYNTAX", kc->file, kc->cur_line, "invalid lvalue"); return NULL; }
static void compile_assign(KernelCompiler *kc, const char *op, const Skl2Expr *lhs, const Skl2Expr *rhs) {
    Val *root = NULL; int lane = -1; Val *dst = eval_lvalue(kc, lhs, &root, &lane);
    Skl2Expr bin = {0}; char bop[2] = { op[0], '\0' }; const Skl2Expr *full_rhs = rhs;
    if (strcmp(op, "=") != 0) { bin.kind = EXPR_BIN; bin.op = skl2_arena_strdup(kc->a, bop); bin.a = (Skl2Expr *)lhs; bin.b = (Skl2Expr *)rhs; full_rhs = &bin; }
    int in_div = kc->div_depth > 0u, in_wd = in_div || kc->wdiv_depth > 0u;
    int rhs_wu = !in_div && expr_is_warp_uniform(kc, full_rhs), rhs_wd = in_wd || expr_is_warp_divergent_id(kc, full_rhs), rhs_ln = !in_wd && !rhs_wd && expr_is_lane_id(kc, full_rhs);
    uint32_t pre_wm = val_wuni_m(root), keep_m = (root != NULL && lane < 0 && lhs->kind == EXPR_IDENT) ? expr_keep_bits(kc, lhs->sval, full_rhs) : 0u;
    uint32_t rhs_wm = (root != NULL && lane < 0 && root->nregs == 1u && strcmp(root->vtype, "f32") != 0) ? ((in_div ? 0u : expr_wuni_mask(kc, full_rhs)) | (pre_wm & keep_m)) : 0u;
    uint32_t rhs_sm = expr_smem_sym(kc, full_rhs), rhs_ws = !in_div ? expr_wslice_stride(kc, full_rhs) : 0u, rhs_mx = expr_max_u32(kc, full_rhs);
    int rhs_ti = !in_div && expr_is_tidx(kc, full_rhs), rhs_wi = !in_div && expr_is_wid(kc, full_rhs);
    int prev_cs = kc->ctx_sgn; kc->ctx_sgn = strcmp(dst->vtype, "i32") == 0 ? 1 : (strcmp(dst->vtype, "u32") == 0 ? 0 : -1);
    eval_into(kc, full_rhs, dst); kc->ctx_sgn = prev_cs;
    if (root != NULL) {
        root->ver = ++kc->val_ver; root->has_cval = root->pp_id = root->pp_src = 0u; root->xtid_base = NULL;
        root->unset_mask = lane >= 0 ? (uint8_t)(root->unset_mask & ~(1u << (unsigned)lane)) : 0u;
        if (lane < 0 && strcmp(op, "=") == 0) {
            int u32_r = strcmp(root->vtype, "u32") == 0;
            root->is_wuni = (uint8_t)((rhs_wu || rhs_wm == ~0u) ? 1u : 0u); root->wuni_mask = root->is_wuni ? ~0u : rhs_wm; root->is_lane = (uint8_t)(rhs_ln ? 1u : 0u); root->is_wdiv = (uint8_t)(rhs_wd ? 1u : 0u);
            root->is_tidx = (uint8_t)(u32_r && rhs_ti); root->is_wid = (uint8_t)(u32_r && rhs_wi); root->wslice_s = u32_r ? rhs_ws : 0u; root->tlin_s = 0u; root->tlin_sh = 0u; root->inv_max = u32_r ? ~rhs_mx : 0u; root->smem_sym = (uint8_t)rhs_sm;
        } else { if (!rhs_wu && rhs_wm != ~0u) { root->is_wuni = 0u; root->wuni_mask = rhs_wm; } root->is_tidx = root->is_lane = root->is_wid = 0u; root->wslice_s = root->tlin_s = root->inv_max = 0u; root->tlin_sh = 0u; if (rhs_wd) { root->is_wdiv = 1u; } if (root->smem_sym != rhs_sm) { root->smem_sym = 0u; } } } }
static void clear_mut_wuni(KernelCompiler *kc, const Skl2Map *mut, const char *skip) {
    for (size_t i = 0u; i < mut->len; ++i) {
        if (skip != NULL && strcmp(mut->order[i], skip) == 0) { continue; }
        Val *v = lookup_var(kc, mut->order[i]);
        if (v != NULL) { v->ver = ++kc->val_ver; v->has_cval = v->pp_id = v->pp_src = 0u; v->xtid_base = NULL; v->is_wuni = v->is_tidx = v->is_lane = v->is_wid = 0u; v->wslice_s = v->tlin_s = v->inv_max = v->wuni_mask = 0u; v->tlin_sh = 0u; v->is_wdiv = 1u; } }
}
static uint32_t for_iv_inv_max(KernelCompiler *kc, const Skl2Stmt *st, int iv_clean) {
    Skl2MetaVal sc, lc;
    if (!iv_clean || strcmp(st->vtype, "u32") != 0 || strcmp(st->step->op, "+=") != 0 || !try_val_int(kc, st->step->e2, &sc) || sc.ival <= 0 || st->e2 == NULL || st->e2->kind != EXPR_BIN) return 0u;
    if ((strcmp(st->e2->op, "<") != 0 && strcmp(st->e2->op, "<=") != 0) || st->e2->a->kind != EXPR_IDENT || strcmp(st->e2->a->sval, st->name) != 0) return 0u;
    if (!try_val_int(kc, st->e2->b, &lc) || lc.is_u64 || lc.ival <= 0 || lc.ival > 0x7FFFFFFFll) return 0u;
    return ~((uint32_t)lc.ival - (st->e2->op[1] == '=' ? 0u : 1u)); }
static void scan_loop_uni(KernelCompiler *kc, const Skl2StmtList *sl, int in_div, int in_wdiv, int *ldiv, int *lwdiv, int *rdiv, int *rwdiv, int *chg) {
    for (size_t i = 0u; i < sl->len; ++i) {
        const Skl2Stmt *st = sl->items[i]; Skl2MetaVal cv;
        if (st->kind == STMT_DECL) {
            Val *dv = (Val *)skl2_map_get(&kc->scopes[kc->scope_depth - 1u], st->name);
            if (dv == NULL) { dv = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); dv->vtype = st->vtype; dv->is_wuni = dv->is_lane = 1u; dv->wuni_mask = dv->inv_max = ~0u; skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, dv); }
            if (st->e1 != NULL) {
                int wu = !in_div && !*ldiv && expr_is_warp_uniform(kc, st->e1), wd = in_wdiv || *lwdiv || expr_is_warp_divergent_id(kc, st->e1);
                uint32_t wm = (!in_div && !*ldiv && strcmp(st->vtype, "f32") != 0) ? expr_wuni_mask(kc, st->e1) : 0u, ni = strcmp(st->vtype, "u32") == 0 ? ~expr_max_u32(kc, st->e1) : 0u;
                uint32_t nwm = val_wuni_m(dv) & (wu ? ~0u : wm);
                if (nwm != val_wuni_m(dv)) { dv->is_wuni = (uint8_t)(nwm == ~0u); dv->wuni_mask = nwm; *chg = 1; }
                if (wd && !dv->is_wdiv) { dv->is_wdiv = 1u; dv->is_lane = 0u; *chg = 1; }
                if (ni < dv->inv_max) { dv->inv_max = ni; *chg = 1; } }
        } else if (st->kind == STMT_ASSIGN) {
            const Skl2Expr *lhs = st->e1; while (lhs != NULL && (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD)) lhs = lhs->a;
            Val *tv = lhs != NULL && lhs->kind == EXPR_IDENT ? lookup_var(kc, lhs->sval) : NULL;
            if (tv != NULL) {
                int cmpd = strcmp(st->op, "=") != 0 || lhs != st->e1;
                int wu = !in_div && !*ldiv && expr_is_warp_uniform(kc, st->e2) && (!cmpd || expr_is_warp_uniform(kc, st->e1));
                int wd = in_wdiv || *lwdiv || expr_is_warp_divergent_id(kc, st->e2) || (cmpd && expr_is_warp_divergent_id(kc, st->e1));
                uint32_t km = (!cmpd && lhs->kind == EXPR_IDENT) ? expr_keep_bits(kc, lhs->sval, st->e2) : 0u;
                uint32_t wm = (tv->nregs == 1u && strcmp(tv->vtype, "f32") != 0) ? (((!in_div && !*ldiv && !cmpd) ? expr_wuni_mask(kc, st->e2) : 0u) | (val_wuni_m(tv) & km)) : 0u;
                uint32_t nwm = val_wuni_m(tv) & (wu ? ~0u : wm), ni = (!cmpd && strcmp(tv->vtype, "u32") == 0) ? ~expr_max_u32(kc, st->e2) : 0u;
                if (nwm != val_wuni_m(tv)) { tv->is_wuni = (uint8_t)(nwm == ~0u); tv->wuni_mask = nwm; *chg = 1; }
                if (wd && !tv->is_wdiv) { tv->is_wdiv = 1u; tv->is_lane = 0u; *chg = 1; }
                if (ni < tv->inv_max) { tv->inv_max = ni; *chg = 1; } }
        } else if (st->kind == STMT_RETURN) {
            if ((in_div || *ldiv) && !*rdiv) { *rdiv = 1; *chg = 1; }
            if ((in_wdiv || *lwdiv) && !*rwdiv) { *rwdiv = 1; *chg = 1; }
        } else if (st->kind == STMT_BREAK) {
            if (in_div && !*ldiv) { *ldiv = 1; *chg = 1; }
            if (in_wdiv && !*lwdiv) { *lwdiv = 1; *chg = 1; }
        } else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            if (try_val_num(kc, st->e1, &cv)) scan_loop_uni(kc, meta_truthy(&cv) ? &st->body : &st->else_body, in_div, in_wdiv, ldiv, lwdiv, rdiv, rwdiv, chg);
            else {
                int nd = in_div || !expr_is_warp_uniform(kc, st->e1), nwd = in_wdiv || expr_is_warp_divergent_id(kc, st->e1);
                scan_loop_uni(kc, &st->body, nd, nwd, ldiv, lwdiv, rdiv, rwdiv, chg); scan_loop_uni(kc, &st->else_body, nd, nwd, ldiv, lwdiv, rdiv, rwdiv, chg); }
        } else if (st->kind == STMT_UNROLL) {
            int had = skl2_map_has(&kc->consts, st->name); void *old = skl2_map_get(&kc->consts, st->name);
            Skl2MetaVal dm = { .kind = META_INT, .ival = 0 }; skl2_map_set(&kc->consts, st->name, &dm);
            scan_loop_uni(kc, &st->body, in_div, in_wdiv, ldiv, lwdiv, rdiv, rwdiv, chg);
            if (had) skl2_map_set(&kc->consts, st->name, old); else skl2_map_del(&kc->consts, st->name);
        } else if (st->kind == STMT_FOR || st->kind == STMT_WHILE || st->kind == STMT_PIPELINE_FOR) {
            int hd = in_div || *ldiv || (st->e1 && !expr_is_warp_uniform(kc, st->e1));
            int hwd = in_wdiv || *lwdiv || (st->e1 && expr_is_warp_divergent_id(kc, st->e1));
            if (st->kind != STMT_WHILE && st->name != NULL) {
                Skl2Map imut = {0}; collect_assigned_stmts(&st->body, &imut);
                int ic = !skl2_map_has(&imut, st->name) && st->step != NULL && st->step->kind == STMT_ASSIGN && st->step->e1->kind == EXPR_IDENT && strcmp(st->step->e1->sval, st->name) == 0;
                skl2_map_free(&imut);
                Val *iv = (Val *)skl2_map_get(&kc->scopes[kc->scope_depth - 1u], st->name);
                if (iv == NULL) { iv = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); iv->vtype = st->vtype; iv->is_wuni = (uint8_t)(!hd); iv->is_wdiv = (uint8_t)hwd; iv->is_lane = (uint8_t)(!hwd); iv->inv_max = for_iv_inv_max(kc, st, ic); skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, iv); }
                else { if (hd && iv->is_wuni) { iv->is_wuni = 0u; *chg = 1; } if (hwd && !iv->is_wdiv) { iv->is_wdiv = 1u; iv->is_lane = 0u; *chg = 1; } } }
            if (st->e2 && !expr_is_warp_uniform(kc, st->e2)) hd = 1;
            if (st->e2 && expr_is_warp_divergent_id(kc, st->e2)) hwd = 1;
            int idiv = hd, iwdiv = hwd;
            scan_loop_uni(kc, &st->body, idiv, iwdiv, &idiv, &iwdiv, rdiv, rwdiv, chg);
            if (idiv != hd || iwdiv != hwd) scan_loop_uni(kc, &st->body, idiv, iwdiv, &idiv, &iwdiv, rdiv, rwdiv, chg);
            if (st->step != NULL) { Skl2Stmt *sp = st->step; Skl2StmtList ssl = { &sp, 1u, 1u }; scan_loop_uni(kc, &ssl, idiv, iwdiv, &idiv, &iwdiv, rdiv, rwdiv, chg); } }
    }
}
static void refine_loop_mut(KernelCompiler *kc, const Skl2Expr *cond_e, int has_cv, const Skl2StmtList *body, const Skl2Stmt *step_st, const char *skip, int *out_ldiv, int *out_lwdiv) {
    Skl2Map bmut = {0}; collect_assigned_stmts(body, &bmut);
    for (size_t i = 0u; i < bmut.len; ++i) {
        if (skip != NULL && strcmp(bmut.order[i], skip) == 0) { continue; }
        Val *v = lookup_var(kc, bmut.order[i]);
        if (v != NULL) { v->ver = ++kc->val_ver; v->pp_id = v->pp_src = 0u; v->xtid_base = NULL; v->is_tidx = v->is_lane = v->is_wid = v->has_cval = 0u; v->wslice_s = v->tlin_s = 0u; v->tlin_sh = 0u; if (kc->div_depth > 0u) { v->is_wuni = 0u; v->wuni_mask = 0u; } if (kc->div_depth > 0u || kc->wdiv_depth > 0u) { v->is_wdiv = 1u; } } }
    int ldiv = kc->div_depth > 0u, lwdiv = kc->wdiv_depth > 0u;
    push_scope(kc);
    for (int pass = 0, chg = 1; pass < 8 && chg; ++pass) {
        chg = 0;
        if (!has_cv && cond_e != NULL) {
            if (!ldiv && !expr_is_warp_uniform(kc, cond_e)) { ldiv = 1; chg = 1; }
            if (!lwdiv && expr_is_warp_divergent_id(kc, cond_e)) { lwdiv = 1; chg = 1; } }
        scan_loop_uni(kc, body, kc->div_depth > 0u, kc->wdiv_depth > 0u, &ldiv, &lwdiv, &ldiv, &lwdiv, &chg);
        if (step_st != NULL && skip == NULL) { Skl2Stmt *sp = (Skl2Stmt *)step_st; Skl2StmtList ssl = { &sp, 1u, 1u }; scan_loop_uni(kc, &ssl, kc->div_depth > 0u, kc->wdiv_depth > 0u, &ldiv, &lwdiv, &ldiv, &lwdiv, &chg); } }
    skl2_map_free(&kc->scopes[--kc->scope_depth]); skl2_map_free(&bmut);
    *out_ldiv = ldiv; *out_lwdiv = lwdiv;
}
static int stmts_have_nested_break(const Skl2StmtList *sl, int in_if) {
    for (size_t i = 0u; i < sl->len; ++i) {
        const Skl2Stmt *st = sl->items[i];
        if (st->kind == STMT_BREAK && in_if) return 1;
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            if (!in_if && st->kind == STMT_IF && st->else_body.len == 0u && st->body.len == 1u && st->body.items[0]->kind == STMT_BREAK) continue;
            if (stmts_have_nested_break(&st->body, 1) || stmts_have_nested_break(&st->else_body, 1)) return 1; }
        if (st->kind == STMT_UNROLL && stmts_have_nested_break(&st->body, in_if)) return 1; }
    return 0;
}
static void mark_assign_lhs(const Skl2Stmt *st, Skl2Map *assigned) {
    const Skl2Expr *lhs = st->e1; while (lhs != NULL && (lhs->kind == EXPR_INDEX || lhs->kind == EXPR_FIELD)) { lhs = lhs->a; }
    if (lhs != NULL && lhs->kind == EXPR_IDENT) { skl2_map_set(assigned, lhs->sval, (void *)1); } }
static int collect_assigned_cb(const Skl2Stmt *st, void *ctx) {
    Skl2Map *assigned = (Skl2Map *)ctx;
    if (st->kind == STMT_ASSIGN) { mark_assign_lhs(st, assigned); }
    else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) { skl2_map_set(assigned, st->name, (void *)1); if (st->step != NULL && st->step->kind == STMT_ASSIGN) { mark_assign_lhs(st->step, assigned); } }
    return 0; }
static void collect_assigned_stmts(const Skl2StmtList *stmts, Skl2Map *assigned) { (void)skl2_walk_stmts(stmts, collect_assigned_cb, assigned); }
typedef struct PipeDepCtx { const Skl2Map *forbid1, *forbid2; const char *forbid_nm; int bad; } PipeDepCtx;
static void pipe_dep_cb(const Skl2Expr *e, void *ctx) {
    PipeDepCtx *pd = (PipeDepCtx *)ctx;
    if (e->kind == EXPR_IDENT && ((pd->forbid1 && skl2_map_has(pd->forbid1, e->sval)) || (pd->forbid2 && skl2_map_has(pd->forbid2, e->sval)) || (pd->forbid_nm && strcmp(e->sval, pd->forbid_nm) == 0))) { pd->bad = 1; } }
static int can_pipeline_loop(const char *vtype, const char *var, const Skl2Expr *cond, const Skl2Stmt *step, const Skl2StmtList *body) {
    if (type_regs(vtype) != 1u || strcmp(vtype, "f32") == 0) { return 0; }
    if (cond->kind != EXPR_BIN || strcmp(cond->op, "<") != 0 || cond->a->kind != EXPR_IDENT || strcmp(cond->a->sval, var) != 0) { return 0; }
    if (step == NULL || step->kind != STMT_ASSIGN || strcmp(step->op, "+=") != 0 || step->e1->kind != EXPR_IDENT || strcmp(step->e1->sval, var) != 0) { return 0; }
    size_t loads = 0u;
    for (size_t i = 0u; i < body->len; ++i) {
        const Skl2Stmt *st = body->items[i];
        if (st->kind == STMT_DECL && st->e1 != NULL && st->e1->kind == EXPR_CALL && find_load_spec(st->e1->sval) != NULL) { loads++; } else { break; } }
    if (loads < 1u || loads >= body->len) { return 0; }
    Skl2Map body_mut = {0}, load_names = {0}; collect_assigned_stmts(body, &body_mut);
    PipeDepCtx hc = { &body_mut, NULL, var, skl2_map_has(&body_mut, var) };
    skl2_walk_expr(cond->b, pipe_dep_cb, &hc); skl2_walk_expr(step->e2, pipe_dep_cb, &hc);
    for (size_t i = 0u; !hc.bad && i < loads; ++i) {
        PipeDepCtx lc = { &body_mut, &load_names, NULL, 0 }; skl2_walk_expr(body->items[i]->e1, pipe_dep_cb, &lc);
        if (lc.bad) { hc.bad = 1; } skl2_map_set(&load_names, body->items[i]->name, (void *)1); }
    skl2_map_free(&body_mut); skl2_map_free(&load_names); return !hc.bad; }
static void emit_step_add(KernelCompiler *kc, Val *dst_v, Val *src_v, const Skl2Expr *step_expr) {
    push_temps(kc); Skl2MetaVal sc;
    if (try_eval_int(kc, step_expr, &sc)) { emit_ri(kc, OP_IADD3_I, dst_v->regs[0], src_v->regs[0], (uint32_t)((uint64_t)sc.ival & 0xFFFFFFFFu), ISA_RZ); }
    else { emit_r3(kc, OP_IADD3_R, dst_v->regs[0], src_v->regs[0], eval_expr(kc, step_expr, NULL)->regs[0], ISA_RZ, 0, PIPE_GEN); }
    pop_temps(kc, NULL); }
static void emit_pipe_loads(KernelCompiler *kc, const Skl2Stmt *st, size_t load_count, Skl2Map *bank, int8_t bar) {
    uint32_t bid = ++kc->batch_counter; push_temps(kc);
    for (size_t i = 0u; i < load_count; ++i) {
        const Skl2Stmt *ls = st->body.items[i]; kc->cur_line = ls->line;
        check_arity(kc, ls->e1->sval, ls->e1->arg_count); emit_load_call(kc, ls->e1->sval, ls->e1->args, (Val *)skl2_map_get(bank, ls->name), bar, bid); }
    pop_temps(kc, NULL); }
static void compile_pipe_body(KernelCompiler *kc, const Skl2Stmt *st, size_t load_count, Skl2Map *bank, int8_t bar) {
    ValSnap *psnap = NULL; size_t psnap_n = snap_vals(kc, &psnap);
    push_scope(kc); for (size_t i = 0u; i < bank->len; ++i) { bind_var(kc, bank->order[i], (Val *)skl2_map_get(bank, bank->order[i])); }
    push_scope(kc); size_t start_idx = kc->op_len;
    if (kc->loop_depth >= 64u) { skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "loop nesting exceeds 64"); }
    kc->loop_end_stack[kc->loop_depth++] = "__PIPELINE__";
    for (size_t i = load_count; i < st->body.len; ++i) { compile_stmt(kc, st->body.items[i]); }
    kc->loop_depth--; RegSet bregs; rset_clear(&bregs);
    for (size_t i = 0u; i < bank->len; ++i) { op_add_val(&bregs, (Val *)skl2_map_get(bank, bank->order[i])); }
    int placed = 0;
    for (size_t oi = start_idx; oi < kc->op_len; ++oi) {
        CodeOp *op = kc->ops[oi];
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar || rset_intersects(&op->reads, &bregs) || rset_intersects(&op->writes, &bregs)) {
            if (op->kind != OP_LABEL && op->pred == ISA_PT && !op->is_branch && !op->is_exit && !op->is_bar) { op->forced_wait |= (uint8_t)(1u << (unsigned)bar); }
            else { CodeOp *nop = make_nop_op(kc->a, (uint8_t)(1u << (unsigned)bar), 1u); insert_ops_at(kc, oi, &nop, 1u); }
            placed = 1; break; } }
    if (!placed) { emit_op(kc, OP_NOP); kc->ops[kc->op_len - 1u] = make_nop_op(kc->a, (uint8_t)(1u << (unsigned)bar), 1u); }
    pop_scope(kc); skl2_map_free(&kc->scopes[--kc->scope_depth]);
    for (size_t i = 0u; i < psnap_n; ++i) { Val pv = *psnap[i].val; join_val_prov(kc, psnap[i].val, &psnap[i].s, &pv, kc->div_depth == 0u, kc->div_depth > 0u || kc->wdiv_depth > 0u); }
    skl2_xfree(psnap); }
static int stmts_have_loop_exit(const Skl2StmtList *sl, int inner) {
    for (size_t i = 0u; i < sl->len; ++i) {
        const Skl2Stmt *st = sl->items[i];
        if (st->kind == STMT_RETURN || (!inner && st->kind == STMT_BREAK)) { return 1; }
        if ((st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) && (stmts_have_loop_exit(&st->body, inner) || stmts_have_loop_exit(&st->else_body, inner))) { return 1; }
        if (st->kind == STMT_UNROLL && stmts_have_loop_exit(&st->body, inner)) { return 1; }
        if ((st->kind == STMT_FOR || st->kind == STMT_WHILE || st->kind == STMT_PIPELINE_FOR) && stmts_have_loop_exit(&st->body, 1)) { return 1; } }
    return 0; }
static void compile_pipelined_for(KernelCompiler *kc, const Skl2Stmt *st) {
    int stages = st->e3 != NULL ? (int)const_int_range(kc, st->e3, 2, 4, "pipeline stages") : 2;
    if (stages < 2 || stages > 4) return;
    size_t load_count = 0u;
    while (load_count < st->body.len) {
        const Skl2Stmt *ls = st->body.items[load_count];
        if (ls->kind == STMT_DECL && ls->e1 != NULL && ls->e1->kind == EXPR_CALL && find_load_spec(ls->e1->sval) != NULL) load_count++;
        else break; }
    push_scope(kc);
    Val *ivar = alloc_val(kc, st->vtype, 0, NULL), *inext = alloc_val(kc, st->vtype, 0, NULL);
    bind_var(kc, st->name, ivar);
    push_temps(kc); eval_into(kc, st->e1, ivar); pop_temps(kc, ivar);
    const Skl2Expr *limit_e = st->e2->b, *step_e = st->step->e2;
    Skl2Map bmut = {0}; collect_assigned_stmts(&st->body, &bmut); clear_mut_wuni(kc, &bmut, st->name); skl2_map_free(&bmut);
    int raw_wu = kc->div_depth == 0u && expr_is_warp_uniform(kc, st->e1) && expr_is_warp_uniform(kc, limit_e) && expr_is_warp_uniform(kc, step_e) && !stmts_have_loop_exit(&st->body, 0);
    int wuni = raw_wu || kc->single_lane_depth > 0u, wdiv = kc->div_depth > 0u || kc->wdiv_depth > 0u || expr_is_warp_divergent_id(kc, st->e1) || expr_is_warp_divergent_id(kc, limit_e) || expr_is_warp_divergent_id(kc, step_e);
    if (raw_wu) { ivar->is_wuni = 1u; inext->is_wuni = 1u; }
    if (expr_is_warp_divergent_id(kc, st->e1) || expr_is_warp_divergent_id(kc, step_e)) { ivar->is_wdiv = 1u; inext->is_wdiv = 1u; }
    Skl2Map banks[4]; int8_t bars[4]; const char *epi_lbl[4][3];
    for (int s = 0; s < stages; ++s) { skl2_map_init(&banks[s]); bars[s] = (int8_t)(6 - stages + s); }
    for (size_t i = 0u; i < load_count; ++i) {
        const Skl2Stmt *ls = st->body.items[i];
        for (int s = 0; s < stages; ++s) skl2_map_set(&banks[s], ls->name, alloc_val(kc, ls->vtype, 0, NULL)); }
    const char *lbl_loop = new_label(kc, "PLOOP"), *lbl_end = new_label(kc, "PEND"), *lbl_reconv = NULL;
    for (int p = 0; p < stages; ++p) for (int d = 0; d < stages - 1; ++d) epi_lbl[p][d] = new_label(kc, "PEPI");
    uint32_t bar = 0u, ip = 0u; int pre_ip = !wuni && expr_is_fast_alu(kc, limit_e);
    Skl2Expr var_id = { .kind = EXPR_IDENT, .sval = st->name };
    Skl2Expr init_cmp = { .kind = EXPR_BIN, .op = "<", .a = &var_id, .b = (Skl2Expr *)limit_e };
    if (pre_ip) { push_temps(kc); ip = eval_cond(kc, &init_cmp, 1u + (kc->ifconv_pred++ % 6u)); pop_temps(kc, NULL); }
    if (!wuni) { begin_bssy(kc, lbl_end, &bar, &lbl_reconv); }
    if (!raw_wu) { kc->div_depth++; }
    if (wdiv) { kc->wdiv_depth++; }
    if (pre_ip) { emit_bra(kc, lbl_end, ip, 1); }
    else { push_temps(kc); emit_bra(kc, lbl_end, eval_cond(kc, &init_cmp, 0u), 1); pop_temps(kc, NULL); }
    emit_pipe_loads(kc, st, load_count, &banks[0], bars[0]); emit_step_add(kc, inext, ivar, step_e);
    for (int s = 1; s < stages - 1; ++s) {
        push_temps(kc); emit_bra(kc, epi_lbl[(s + 1) % stages][stages - 1 - s], eval_cmp_val(kc, inext, limit_e, "<", 0u), 1); pop_temps(kc, NULL);
        Val *saved = (Val *)skl2_map_get(&kc->scopes[kc->scope_depth - 1u], st->name);
        skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, inext);
        emit_pipe_loads(kc, st, load_count, &banks[s], bars[s]);
        skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, saved);
        emit_step_add(kc, inext, inext, step_e); }
    emit_label(kc, lbl_loop);
    for (int phase = 0; phase < stages; ++phase) {
        int nxt = (phase + stages - 1) % stages;
        push_temps(kc); emit_bra(kc, epi_lbl[phase][0], eval_cmp_val(kc, inext, limit_e, "<", 0u), 1); pop_temps(kc, NULL);
        Val *saved = (Val *)skl2_map_get(&kc->scopes[kc->scope_depth - 1u], st->name);
        skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, inext);
        emit_pipe_loads(kc, st, load_count, &banks[nxt], bars[nxt]);
        skl2_map_set(&kc->scopes[kc->scope_depth - 1u], st->name, saved);
        compile_pipe_body(kc, st, load_count, &banks[phase], bars[phase]);
        if (stages == 2) emit_mov_r(kc, ivar->regs[0], inext->regs[0]);
        else emit_step_add(kc, ivar, ivar, step_e);
        emit_step_add(kc, inext, inext, step_e); }
    emit_bra(kc, lbl_loop, ISA_PT, 0);
    for (int phase = 0; phase < stages; ++phase) {
        for (int d = 0; d < stages - 1; ++d) {
            int b = (phase + d) % stages;
            emit_label(kc, epi_lbl[phase][d]); compile_pipe_body(kc, st, load_count, &banks[b], bars[b]);
            if (d + 1 < stages - 1) emit_step_add(kc, ivar, ivar, step_e); }
        if (phase + 1 < stages) emit_bra(kc, lbl_end, ISA_PT, 0); }
    uint8_t pipe_mask = (uint8_t)(0x3Fu & ~((1u << (unsigned)(6 - stages)) - 1u));
    if (wdiv) kc->wdiv_depth--;
    if (!raw_wu) kc->div_depth--;
    if (!wuni) {
        end_bssy(kc, lbl_end, bar, lbl_reconv);
        if (kc->op_len >= 2u && kc->ops[kc->op_len - 2u]->kind == OP_BSYNC) kc->ops[kc->op_len - 2u]->forced_wait |= pipe_mask;
    } else { emit_label(kc, lbl_end); (void)emit_op(kc, OP_NOP); kc->ops[kc->op_len - 1u] = make_nop_op(kc->a, pipe_mask, 1u); }
    for (int s = 0; s < stages; ++s) {
        for (size_t i = 0u; i < banks[s].len; ++i) { Val *v = (Val *)skl2_map_get(&banks[s], banks[s].order[i]); ra_free_regs(&kc->alloc, v->regs, v->nregs); }
        skl2_map_free(&banks[s]); }
    ra_free_regs(&kc->alloc, inext->regs, inext->nregs); pop_scope(kc);
}
typedef struct UseWalk { Skl2Map *idents, *srs; } UseWalk;
static void collect_use_expr_cb(const Skl2Expr *e, void *ctx) {
    UseWalk *uw = (UseWalk *)ctx;
    if (e->kind == EXPR_IDENT) skl2_map_set(uw->idents, e->sval, (void *)1);
    else if (e->kind == EXPR_CALL && is_sr_call(e->sval)) {
        skl2_map_set(uw->srs, e->sval, (void *)1);
        if (strcmp(e->sval, "warp_id") == 0) skl2_map_set(uw->srs, "tid_x", (void *)1); }
}
static int collect_use_stmt_cb(const Skl2Stmt *st, void *ctx) { skl2_walk_stmt_exprs(st, 0, collect_use_expr_cb, ctx); return 0; }
static void collect_stmt_uses(const Skl2Stmt *st, Skl2Map *used_idents, Skl2Map *used_srs) {
    if (st == NULL) return;
    Skl2Stmt *one = (Skl2Stmt *)st; Skl2StmtList sl = { &one, 1u, 1u }; UseWalk uw = { used_idents, used_srs };
    (void)skl2_walk_stmts(&sl, collect_use_stmt_cb, &uw); }
static void prune_dead_map(KernelCompiler *kc, Skl2Map *m, const Skl2Map *last_use, size_t cur, int le) {
    Skl2Vec del; skl2_vec_init(&del);
    for (size_t i = 0u; i < m->len; ++i) { uintptr_t lu = (uintptr_t)skl2_map_get(last_use, m->order[i]); if (le ? (lu <= cur) : (lu == cur)) skl2_vec_push(&del, (void *)m->order[i]); }
    for (size_t i = 0u; i < del.len; ++i) { const char *vn = (const char *)del.items[i]; Val *v = (Val *)skl2_map_get(m, vn); skl2_map_del(m, vn); if (v != NULL) free_if_unreferenced(kc, v); }
    skl2_vec_free(&del); }
static void compile_scoped_stmts(KernelCompiler *kc, const Skl2StmtList *stmts) {
    Skl2Map last_local; skl2_map_init(&last_local);
    for (size_t idx = 0u; idx < stmts->len; ++idx) {
        Skl2Map ui, us; skl2_map_init(&ui); skl2_map_init(&us); collect_stmt_uses(stmts->items[idx], &ui, &us);
        for (size_t i = 0u; i < ui.len; ++i) skl2_map_set(&last_local, ui.order[i], (void *)(uintptr_t)(idx + 1u));
        skl2_map_free(&ui); skl2_map_free(&us); }
    for (size_t idx = 0u; idx < stmts->len; ++idx) {
        const Skl2Stmt *st = stmts->items[idx];
        if (st->kind == STMT_DECL) { kc->cur_stmts = stmts; kc->cur_stmt_idx = idx; kc->cur_decl_last = (size_t)(uintptr_t)skl2_map_get(&last_local, st->name); }
        compile_stmt(kc, st); kc->cur_stmts = NULL;
        prune_dead_map(kc, &kc->scopes[kc->scope_depth - 1u], &last_local, idx + 1u, 1); }
    skl2_map_free(&last_local); }
static Val *try_alias_immut(KernelCompiler *kc, const Skl2Expr *e, const char *want_vt) {
    uint8_t want_n = type_regs(want_vt); int want_f = strcmp(want_vt, "f32") == 0;
    if (e->kind == EXPR_IDENT) {
        Val *sv = lookup_var(kc, e->sval);
        if (sv != NULL) {
            if (sv->is_ureg || !var_immut_for_decl(kc, e->sval) || sv->unset_mask != 0u || sv->nregs != want_n || (want_n == 1u && (strcmp(sv->vtype, "f32") == 0) != want_f)) return NULL;
            Val *av = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); *av = *sv; av->vtype = want_vt; av->is_temp = 0u;
            if (strcmp(sv->vtype, want_vt) != 0 || skl2_map_has(&kc->assigned_vars, e->sval)) av->has_cval = 0u;
            return av; }
        if (kc->kdef->regs < 56u && skl2_map_has(&kc->param_offsets, e->sval)) {
            ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval); if (strcmp(ps->vtype, "blob") == 0) return NULL;
            Val *pv = get_param(kc, e->sval, NULL); if (pv->nregs != want_n || (want_n == 1u && (strcmp(pv->vtype, "f32") == 0) != want_f)) return NULL;
            Val *av = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); *av = *pv; av->vtype = want_vt; av->is_temp = 0u; return av; }
        return NULL; }
    if ((e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) && want_n == 1u && e->a->kind == EXPR_IDENT) {
        Val *sv = lookup_var(kc, e->a->sval);
        if (sv == NULL || sv->is_ureg || !var_immut_for_decl(kc, e->a->sval) || sv->unset_mask != 0u || (strncmp(sv->vtype, "f32", sizeof("f32") - 1u) == 0) != want_f) return NULL;
        Val *av = make_lane_val(kc, sv, vec_idx(kc, sv, e->kind == EXPR_FIELD, e->sval, e->b)); av->vtype = want_vt; return av; }
    if (e->kind == EXPR_CALL && e->arg_count == 1u) {
        if ((strcmp(e->sval, "u32_as_f32") == 0 && want_f && want_n == 1u) || (strcmp(e->sval, "f32_as_u32") == 0 && !want_f && want_n == 1u)) {
            Val *sv = try_alias_immut(kc, e->args[0], want_f ? "u32" : "f32"); if (sv != NULL) { sv->vtype = want_vt; sv->has_cval = 0u; return sv; }
        } else if ((strcmp(e->sval, "lo_u32x2") == 0 || strcmp(e->sval, "hi_u32x2") == 0) && strcmp(want_vt, "u32x2") == 0 && e->args[0]->kind == EXPR_IDENT) {
            Val *sv = lookup_var(kc, e->args[0]->sval);
            if (sv != NULL && !sv->is_ureg && var_immut_for_decl(kc, e->args[0]->sval) && sv->unset_mask == 0u && sv->nregs >= 4u) {
                Val *av = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); int o = e->sval[0] == 'l' ? 0 : 2;
                av->vtype = "u32x2"; av->nregs = 2u; av->regs[0] = sv->regs[o]; av->regs[1] = sv->regs[o + 1]; return av; }
        } else if ((strcmp(e->sval, "u64_lo") == 0 || strcmp(e->sval, "u64_hi") == 0) && !want_f && want_n == 1u) {
            Val *sv = try_alias_immut(kc, e->args[0], "u64");
            if (sv != NULL) { Val *av = make_lane_val(kc, sv, strcmp(e->sval, "u64_hi") == 0); av->vtype = want_vt; return av; } } }
    if (e->kind == EXPR_CALL && want_n >= 2u && e->arg_count == want_n && ((strcmp(e->sval, "u64_pack") == 0 && strcmp(want_vt, "u64") == 0) || (strncmp(e->sval, "pack_", sizeof("pack_") - 1u) == 0 && strcmp(e->sval + 5, want_vt) == 0)))
        return try_alias_pack(kc, want_vt, e->args, want_n, 1);
    return NULL; }
static int try_direct_uni_ur(KernelCompiler *kc, const Skl2Expr *e, uint8_t unr, int alloc) {
    Skl2MetaVal mv;
    if (e->kind == EXPR_IDENT) {
        Val *v = alloc ? lookup_var(kc, e->sval) : NULL;
        if (v != NULL && v->is_ureg && v->nregs == unr && v->unset_mask == 0u && !skl2_map_has(&kc->assigned_vars, e->sval)) return (int)v->urs[0];
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval);
        if (ps != NULL && strcmp(ps->vtype, "blob") != 0 && strcmp(ps->vtype, "f32") != 0 && ps->pbytes == (uint32_t)unr * 4u && ps->c_off < 0x8000u && (ps->c_off & (ps->pbytes - 1u)) == 0u) return alloc ? kc_get_uni(kc, 1u, ps->c_off, unr) : 1; }
    if (e->kind == EXPR_CALL) {
        static const struct { const char *k; uint32_t id; uint8_t kd; } kU[] = { {"ctaid_x", ISA_SR_CTAID_X, 2u}, {"ctaid_y", ISA_SR_CTAID_Y, 2u}, {"ctaid_z", ISA_SR_CTAID_Z, 2u}, {"ntid_x", ISA_C0_NTID_X, 1u}, {"ntid_y", ISA_C0_NTID_Y, 1u}, {"grid_x", ISA_C0_NCTAID_X, 1u}, {"grid_y", ISA_C0_NCTAID_Y, 1u} };
        for (size_t i = 0u; unr == 1u && e->arg_count == 0u && i < sizeof(kU) / sizeof(kU[0]); ++i) if (strcmp(e->sval, kU[i].k) == 0) return alloc ? kc_get_uni(kc, kU[i].kd, kU[i].id, 1u) : 1;
        if (((unr == 1u && strcmp(e->sval, "param_u32") == 0) || (unr == 2u && strcmp(e->sval, "param_u64") == 0)) && is_const_param_call(kc, e)) {
            ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->args[0]->sval); (void)try_val_int(kc, e->args[1], &mv); uint32_t coff = ps->c_off + (uint32_t)mv.ival;
            if (coff < 0x8000u && (coff & (unr * 4u - 1u)) == 0u) return alloc ? kc_get_uni(kc, 1u, coff, unr) : 1; } }
    return -1; }
static int can_promote_ureg_decl(KernelCompiler *kc, const Skl2Stmt *st, int is_immut) {
    if (st->storage == NULL || strcmp(st->storage, "ureg") != 0 || kc->div_depth > 0u || kc->warp_ret_div != 0u) return 0;
    if (strcmp(st->vtype, "u32") != 0 && strcmp(st->vtype, "i32") != 0 && strcmp(st->vtype, "u64") != 0) return 0;
    if (st->e1 != NULL && !expr_is_warp_uniform(kc, st->e1)) return 0;
    if (is_immut) return 1;
    if (kc->cur_stmts == NULL || kc->cur_stmt_idx + 1u >= kc->cur_stmts->len) return kc->cur_stmts != NULL;
    Skl2StmtList rem = { &kc->cur_stmts->items[kc->cur_stmt_idx + 1u], kc->cur_stmts->len - (kc->cur_stmt_idx + 1u), 0u };
    Val dv; memset(&dv, 0, sizeof(dv)); dv.vtype = st->vtype; dv.is_wuni = dv.is_lane = 1u; dv.inv_max = ~0u;
    push_scope(kc); bind_var(kc, st->name, &dv); int rd = 0, rwd = 0;
    for (int p = 0, chg = 1; p < 4 && chg && dv.is_wuni && !rd; ++p) { chg = 0; scan_loop_uni(kc, &rem, 0, kc->wdiv_depth > 0u, &rd, &rwd, &rd, &rwd, &chg); }
    skl2_map_free(&kc->scopes[--kc->scope_depth]); return dv.is_wuni != 0u && !rd; }
static void compile_loop_body(KernelCompiler *kc, const Skl2StmtList *body, const char *lbl_end, Val *brk_v) {
    if (kc->loop_depth >= 64u) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "loop nesting exceeds 64");
    ValSnap *snap = NULL; size_t snap_n = snap_vals(kc, &snap), d = kc->loop_depth;
    kc->loop_end_stack[d] = lbl_end; kc->loop_bssy_base[d] = (uint8_t)kc->bssy_depth; kc->loop_used_brk[d] = 0u; kc->loop_brk_reg[d] = brk_v ? brk_v->regs[0] : ISA_RZ; kc->loop_depth++;
    push_scope(kc); compile_scoped_stmts(kc, body); pop_scope(kc); kc->loop_depth--;
    if (brk_v != NULL) ra_free_regs(&kc->alloc, brk_v->regs, 1u);
    for (size_t i = 0u; i < snap_n; ++i) { Val lv = *snap[i].val; join_val_prov(kc, snap[i].val, &snap[i].s, &lv, kc->div_depth == 0u, kc->div_depth > 0u || kc->wdiv_depth > 0u); }
    skl2_xfree(snap); }
static void compile_stmt(KernelCompiler *kc, const Skl2Stmt *st) {
    if (st->line > 0) kc->cur_line = st->line;
    switch (st->kind) {
    case STMT_SHARED: {
        int64_t cnt = const_int(kc, st->e1, "shared array size");
        if (cnt <= 0) skl2_fail(kc->err, "E_SHARED", kc->file, kc->cur_line, "shared array '%s' size must be positive (got %" PRId64 ")", st->name, cnt);
        uint32_t eb = 4u * (uint32_t)type_regs(st->vtype), align = eb > 4u ? eb : 4u, off = (kc->smem_bytes + align - 1u) / align * align;
        if (off > 131072u || (uint64_t)cnt > (131072ull - (uint64_t)off) / (uint64_t)eb) skl2_fail(kc->err, "E_SHARED", kc->file, kc->cur_line, "static shared memory exceeds 131072 bytes at '%s'", st->name);
        SmemEntry *se = (SmemEntry *)skl2_arena_alloc(kc->a, sizeof(SmemEntry));
        se->offset = off; se->vtype = st->vtype; se->elem_bytes = eb; se->count = (uint32_t)cnt; se->sym_id = (uint32_t)(kc->smem.len + 1u);
        skl2_map_set(&kc->smem, st->name, se); kc->smem_bytes = off + (uint32_t)cnt * eb; break; }
    case STMT_RETURN:
        if (kc->div_depth > 0u || kc->wdiv_depth > 0u) kc->cta_ret_div = 1u;
        if (kc->div_depth > 0u) kc->warp_ret_div = 1u;
        if (kc->has_preexit && kc->bssy_depth == 0u) emit_bra(kc, kc->epilogue_label, ISA_PT, 0);
        else { if (kc->has_preexit) emit_bar_op(kc, OP_PREEXIT, 0u, 8u, 0u); emit_op(kc, OP_EXIT)->is_exit = 1u; }
        break;
    case STMT_UNROLL: {
        int64_t sv = const_int(kc, st->e1, "unroll start"), ev = const_int(kc, st->e2, "unroll end");
        if (ev > sv && (uint64_t)ev - (uint64_t)sv > 256ull) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "unroll trip count exceeds max 256");
        int had = skl2_map_has(&kc->consts, st->name); void *old = skl2_map_get(&kc->consts, st->name);
        for (int64_t iv = sv; iv < ev; ++iv) {
            kc->unrolled_stmts += st->body.len;
            if (kc->unrolled_stmts > 16384u) skl2_fail(kc->err, "E_COMPLEXITY", kc->file, kc->cur_line, "unrolled statement count exceeds 16384");
            Skl2MetaVal *mv = (Skl2MetaVal *)skl2_arena_alloc(kc->a, sizeof(Skl2MetaVal)); mv->kind = META_INT; mv->ival = iv; skl2_map_set(&kc->consts, st->name, mv);
            push_scope(kc);
            for (size_t i = 0u; i < st->body.len; ++i) {
                const Skl2Stmt *ust = st->body.items[i];
                if (ust->kind == STMT_DECL) { kc->cur_stmts = &st->body; kc->cur_stmt_idx = i; kc->cur_decl_last = st->body.len; }
                compile_stmt(kc, ust); kc->cur_stmts = NULL; }
            pop_scope(kc); }
        if (had) skl2_map_set(&kc->consts, st->name, old); else skl2_map_del(&kc->consts, st->name);
        break; }
    case STMT_DECL: {
        int is_immut = st->e1 != NULL && !skl2_map_has(&kc->assigned_vars, st->name), want_ur = can_promote_ureg_decl(kc, st, is_immut);
        uint8_t unr = type_regs(st->vtype); int dir_ur = (want_ur && is_immut && st->e1 != NULL) ? try_direct_uni_ur(kc, st->e1, unr, 1) : -1;
        int ur_slot = dir_ur >= 0 ? dir_ur : ((want_ur && __builtin_popcountll(~kc->ur_used & 0x7FFFFFFFFFFFFE00ull) >= (int)unr + (unr > 1u ? ((st->e1 != NULL && st->e1->kind == EXPR_TERNARY) ? 15 : 9) : 4)) ? kc_alloc_ur(kc, unr, unr, 9u, 0) : -1);
        if (dir_ur < 0 && ur_slot >= 0 && kc->ur_reserve > kc->ur_scratch) kc->ur_reserve = kc->ur_reserve > kc->ur_scratch + unr ? (uint8_t)(kc->ur_reserve - unr) : kc->ur_scratch;
        if (ur_slot < 0 && is_immut && st->e1->kind == EXPR_CALL && is_sr_call(st->e1->sval) && strcmp(st->vtype, "u32") == 0 &&
            (kc->kdef->regs < 56u || strcmp(st->e1->sval, "tid_x") == 0 || strcmp(st->e1->sval, "lane_id") == 0 || strcmp(st->e1->sval, "warp_id") == 0)) {
            kc->cur_stmts = NULL; check_arity(kc, st->e1->sval, st->e1->arg_count); bind_var(kc, st->name, get_sr(kc, st->e1->sval, NULL)); return; }
        if (ur_slot < 0 && is_immut) {
            kc->aliased_mut = 0u; Val *av = try_alias_immut(kc, st->e1, st->vtype); kc->cur_stmts = NULL;
            if (av != NULL) {
                if (kc->aliased_mut) av->is_mut_alias = 1u;
                if (expr_is_warp_uniform(kc, st->e1)) { av->is_wuni = 1u; av->wuni_mask = ~0u; }
                else if (av->nregs == 1u && strcmp(av->vtype, "f32") != 0) av->wuni_mask = expr_wuni_mask(kc, st->e1);
                if (expr_is_warp_divergent_id(kc, st->e1)) { av->is_wdiv = 1u; av->is_lane = 0u; }
                if (strcmp(av->vtype, "u32") == 0) {
                    int tsh = 0; int64_t ts = expr_tlin_stride(kc, st->e1, &tsh);
                    if (expr_is_tidx(kc, st->e1)) av->is_tidx = 1u;
                    av->xtid_base = expr_xtid_base(kc, st->e1); if (expr_is_wid(kc, st->e1)) av->is_wid = 1u;
                    if (tsh == 2) tsh = (int)(2u + ((++kc->tsh_seq) % 253u));
                    av->wslice_s = expr_wslice_stride(kc, st->e1); av->tlin_s = ts > 0 ? (ts > 0x7FFFFFFFll ? 0x7FFFFFFFu : (uint32_t)ts) : 0u; av->tlin_sh = (uint8_t)tsh;
                    av->inv_max = ~expr_max_u32(kc, st->e1); av->pp_id = expr_pp_id(kc, st->e1); }
                av->smem_sym = (uint8_t)expr_smem_sym(kc, st->e1); bind_var(kc, st->name, av); return; } }
        kc->cur_stmts = NULL; Val *v = NULL;
        if (ur_slot >= 0) {
            v = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); v->vtype = st->vtype; v->nregs = unr; v->is_ureg = 1u;
            for (uint8_t k = 0u; k < unr; ++k) { v->urs[k] = (uint8_t)(ur_slot + k); v->regs[k] = ISA_RZ; }
        } else v = alloc_val_war(kc, st->vtype, 0);
        if (st->e1 != NULL) {
            int e_wd = expr_is_warp_divergent_id(kc, st->e1), e_wu = kc->div_depth == 0u && expr_is_warp_uniform(kc, st->e1), e_ln = (is_immut || kc->div_depth == 0u) && !e_wd, e_tsh = 0;
            int64_t e_ts = is_immut ? expr_tlin_stride(kc, st->e1, &e_tsh) : 0;
            uint32_t e_wm = (kc->div_depth == 0u && v->nregs == 1u && strcmp(st->vtype, "f32") != 0) ? expr_wuni_mask(kc, st->e1) : 0u;
            uint32_t e_sm = expr_smem_sym(kc, st->e1), e_ws = (is_immut || kc->div_depth == 0u) ? expr_wslice_stride(kc, st->e1) : 0u, e_mx = expr_max_u32(kc, st->e1);
            uint8_t e_pp = is_immut ? expr_pp_id(kc, st->e1) : 0u; int e_wi = expr_is_wid(kc, st->e1), prev_cs = kc->ctx_sgn;
            kc->ctx_sgn = strcmp(st->vtype, "i32") == 0 ? 1 : (strcmp(st->vtype, "u32") == 0 ? 0 : -1);
            push_temps(kc); eval_into(kc, st->e1, v); pop_temps(kc, v);
            v->is_wuni = (uint8_t)((e_wu || e_wm == ~0u) ? 1u : 0u); v->wuni_mask = v->is_wuni ? ~0u : e_wm; v->is_lane = (uint8_t)(e_ln ? 1u : 0u); v->is_wdiv = (uint8_t)(e_wd ? 1u : 0u); v->smem_sym = (uint8_t)e_sm;
            if (strcmp(v->vtype, "u32") == 0) {
                v->inv_max = ~e_mx;
                if (is_immut) {
                    if (e_tsh == 2) e_tsh = (int)(2u + ((++kc->tsh_seq) % 253u));
                    if (expr_is_tidx(kc, st->e1)) v->is_tidx = 1u;
                    v->xtid_base = expr_xtid_base(kc, st->e1); if (e_wi) v->is_wid = 1u; v->wslice_s = e_ws; v->tlin_s = e_ts > 0 ? (e_ts > 0x7FFFFFFFll ? 0x7FFFFFFFu : (uint32_t)e_ts) : 0u; v->tlin_sh = (uint8_t)e_tsh; v->pp_id = e_pp; } }
            Skl2MetaVal cv;
            if (is_immut && v->nregs == 1u && try_val_num(kc, st->e1, &cv)) {
                if (strcmp(v->vtype, "f32") == 0 && cv.kind == META_FLOAT) { v->has_cval = 1u; v->cval.kind = META_FLOAT; v->cval.fval = (double)(float)cv.fval; }
                else if (strcmp(v->vtype, "f32") != 0 && cv.kind == META_INT && !is_wide_int(&cv)) {
                    v->has_cval = 1u; v->cval.kind = META_INT; v->cval.is_u64 = 0u; v->cval.explicit_u = (uint8_t)(strcmp(v->vtype, "i32") != 0);
                    v->cval.ival = strcmp(v->vtype, "i32") == 0 ? (int64_t)(int32_t)(uint32_t)cv.ival : (int64_t)(uint32_t)cv.ival; } }
            kc->ctx_sgn = prev_cs;
        } else { v->unset_mask = (uint8_t)((1u << v->nregs) - 1u); v->is_wuni = 1u; }
        bind_var(kc, st->name, v); break; }
    case STMT_ASSIGN: push_temps(kc); compile_assign(kc, st->op, st->e1, st->e2); pop_temps(kc, NULL); break;
    case STMT_EXPR: push_temps(kc); kc->void_call = (uint8_t)(st->e1->kind == EXPR_CALL); (void)eval_expr(kc, st->e1, NULL); kc->void_call = 0u; pop_temps(kc, NULL); break;
    case STMT_IF: {
        Skl2MetaVal cv;
        if (try_val_num(kc, st->e1, &cv)) { push_scope(kc); compile_scoped_stmts(kc, meta_truthy(&cv) ? &st->body : &st->else_body); pop_scope(kc); }
        else compile_runtime_if(kc, st->e1, &st->body, &st->else_body);
        break; }
    case STMT_PIPELINE_FOR:
        if (!can_pipeline_loop(st->vtype, st->name, st->e2, st->step, &st->body))
            skl2_fail(kc->err, "E_PIPELINE_SHAPE", kc->file, kc->cur_line, "pipeline for (%s) requires cond '%s < N', step '%s += S', and >=1 leading load decl followed by compute", st->name, st->name, st->name);
        compile_pipelined_for(kc, st); break;
    case STMT_FOR: {
        push_scope(kc); Val *ivar = (Val *)skl2_arena_alloc(kc->a, sizeof(Val)); ivar->vtype = st->vtype; ivar->nregs = type_regs(st->vtype); bind_var(kc, st->name, ivar);
        int init_wu = kc->div_depth == 0u && expr_is_warp_uniform(kc, st->e1), init_ti = kc->div_depth == 0u && strcmp(st->vtype, "u32") == 0 && expr_is_tidx(kc, st->e1), init_wi = kc->div_depth == 0u && strcmp(st->vtype, "u32") == 0 && expr_is_wid(kc, st->e1);
        Skl2MetaVal init_cv, cond_cv, step_cv; int known_cond = 0, cond_true = 0;
        if (ivar->nregs == 1u && strcmp(ivar->vtype, "f32") != 0 && try_val_int(kc, st->e1, &init_cv) && !is_wide_int(&init_cv)) {
            ivar->has_cval = 1u; ivar->cval.kind = META_INT; ivar->cval.explicit_u = (uint8_t)(strcmp(ivar->vtype, "i32") != 0);
            ivar->cval.ival = strcmp(ivar->vtype, "i32") == 0 ? (int64_t)(int32_t)(uint32_t)init_cv.ival : (int64_t)(uint32_t)init_cv.ival;
            if (try_val_num(kc, st->e2, &cond_cv)) { known_cond = 1; cond_true = meta_truthy(&cond_cv) != 0; }
            ivar->has_cval = 0u; }
        if (known_cond && !cond_true) { Val *gv = alloc_val(kc, st->vtype, 0, NULL); memcpy(ivar->regs, gv->regs, sizeof(ivar->regs)); push_temps(kc); eval_into(kc, st->e1, ivar); pop_temps(kc, ivar); pop_scope(kc); break; }
        Skl2Map bmut = {0}; collect_assigned_stmts(&st->body, &bmut);
        int iv_clean = !skl2_map_has(&bmut, st->name) && st->step != NULL && st->step->kind == STMT_ASSIGN && st->step->e1->kind == EXPR_IDENT && strcmp(st->step->e1->sval, st->name) == 0;
        skl2_map_free(&bmut); int init_wd0 = expr_is_warp_divergent_id(kc, st->e1);
        if (iv_clean && init_wu) ivar->is_wuni = 1u;
        if (iv_clean && !init_wd0) ivar->is_lane = 1u; else ivar->is_wdiv = 1u;
        if (iv_clean && strcmp(st->step->op, "+=") == 0 && try_val_int(kc, st->step->e2, &step_cv) && step_cv.ival > 0) {
            ivar->inv_max = for_iv_inv_max(kc, st, iv_clean);
            if (init_ti && (uint64_t)step_cv.ival % kc->kdef->block == 0u) ivar->is_tidx = 1u;
            if (init_wi && (kc->kdef->block >> 5u) > 0u && (uint64_t)step_cv.ival % (kc->kdef->block >> 5u) == 0u) ivar->is_wid = ivar->wslice_s = 1u; }
        int ldiv = 0, lwdiv = 0; refine_loop_mut(kc, st->e2, 0, &st->body, st->step, iv_clean ? st->name : NULL, &ldiv, &lwdiv);
        if (iv_clean && st->step->e2 != NULL) {
            if (!expr_is_warp_uniform(kc, st->step->e2)) ivar->is_wuni = 0u;
            if (expr_is_warp_divergent_id(kc, st->step->e2)) { ivar->is_wdiv = 1u; ivar->is_lane = 0u; } }
        if (!ivar->is_wuni || !expr_is_warp_uniform(kc, st->e2)) ldiv = 1;
        if (ivar->is_wdiv || expr_is_warp_divergent_id(kc, st->e2)) lwdiv = 1;
        int raw_wu = kc->div_depth == 0u && !ldiv, wuni = raw_wu || kc->single_lane_depth > 0u;
        int want_ur = raw_wu && iv_clean && !kc->warp_ret_div && st->storage != NULL && strcmp(st->storage, "ureg") == 0 && (strcmp(st->vtype, "u32") == 0 || strcmp(st->vtype, "i32") == 0 || strcmp(st->vtype, "u64") == 0);
        int ur_iv = (want_ur && __builtin_popcountll(~kc->ur_used & 0x7FFFFFFFFFFFFE00ull) >= (int)ivar->nregs + (ivar->nregs > 1u ? ((st->e1 != NULL && st->e1->kind == EXPR_TERNARY) ? 15 : 9) : 4)) ? kc_alloc_ur(kc, ivar->nregs, ivar->nregs, 9u, 0) : -1;
        if (ur_iv >= 0 && kc->ur_reserve > kc->ur_scratch) kc->ur_reserve = kc->ur_reserve > kc->ur_scratch + ivar->nregs ? (uint8_t)(kc->ur_reserve - ivar->nregs) : kc->ur_scratch;
        if (ur_iv >= 0) { ivar->is_ureg = 1u; for (uint8_t k = 0u; k < ivar->nregs; ++k) { ivar->urs[k] = (uint8_t)(ur_iv + k); ivar->regs[k] = ISA_RZ; } }
        else { Val *gv = alloc_val(kc, st->vtype, 0, NULL); memcpy(ivar->regs, gv->regs, sizeof(ivar->regs)); }
        push_temps(kc); eval_into(kc, st->e1, ivar); pop_temps(kc, ivar);
        Val *brk_v = (kc->single_lane_depth == 0u && stmts_have_nested_break(&st->body, 0)) ? alloc_val(kc, "u32", 0, NULL) : NULL;
        if (brk_v != NULL) emit_mov_i(kc, brk_v->regs[0], 0u);
        const char *lbl_head = new_label(kc, "LOOP"), *lbl_end = new_label(kc, "ENDLOOP"), *lbl_reconv = NULL;
        uint32_t bar = 0u, saved_tlt = kc->tid_lt, saved_ltd = kc->lt_depth; int pre_f = !wuni && !known_cond && expr_is_fast_alu(kc, st->e2);
        if (pre_f) emit_div_bssy_cond(kc, st->e2, lbl_end, lbl_end, &bar, &lbl_reconv); else if (!wuni) begin_bssy(kc, lbl_end, &bar, &lbl_reconv);
        if (!raw_wu) kc->div_depth++;
        if (lwdiv) kc->wdiv_depth++;
        if (!known_cond && !pre_f) emit_branch_cond(kc, st->e2, lbl_end, 0);
        emit_label(kc, lbl_head);
        const char *saved_ivn = kc->for_iv_name; const Skl2Expr *saved_ivi = kc->for_iv_init;
        kc->for_iv_name = (iv_clean && strcmp(st->step->op, "+=") == 0 && try_val_int(kc, st->step->e2, &step_cv) && step_cv.ival > 0) ? st->name : NULL;
        kc->for_iv_init = st->e1; push_cond_bounds(kc, st->e2); compile_loop_body(kc, &st->body, lbl_end, brk_v);
        kc->for_iv_name = saved_ivn; kc->for_iv_init = saved_ivi; kc->tid_lt = saved_tlt; kc->lt_depth = saved_ltd;
        push_temps(kc); compile_stmt(kc, st->step); pop_temps(kc, NULL); emit_branch_cond(kc, st->e2, lbl_head, 1);
        if (lwdiv) kc->wdiv_depth--;
        if (!raw_wu) kc->div_depth--;
        if (!wuni) end_bssy(kc, lbl_end, bar, lbl_reconv); else emit_label(kc, lbl_end);
        pop_scope(kc); break; }
    case STMT_WHILE: {
        Skl2MetaVal cv, vcv; int has_cv = skl2_try_eval_meta(kc->a, st->e1, &kc->consts, &cv);
        if ((has_cv && !meta_truthy(&cv)) || (!has_cv && try_val_num(kc, st->e1, &vcv) && !meta_truthy(&vcv))) break;
        int ldiv = 0, lwdiv = 0; refine_loop_mut(kc, st->e1, has_cv, &st->body, NULL, NULL, &ldiv, &lwdiv);
        int raw_wu = kc->div_depth == 0u && !ldiv, wuni = raw_wu || kc->single_lane_depth > 0u;
        Val *brk_v = (kc->single_lane_depth == 0u && stmts_have_nested_break(&st->body, 0)) ? alloc_val(kc, "u32", 0, NULL) : NULL;
        if (brk_v != NULL) emit_mov_i(kc, brk_v->regs[0], 0u);
        const char *lbl_head = new_label(kc, "WLOOP"), *lbl_end = new_label(kc, "WEND"), *lbl_reconv = NULL;
        uint32_t bar = 0u, saved_tlt = kc->tid_lt, saved_ltd = kc->lt_depth; int pre_w = !wuni && !has_cv && expr_is_fast_alu(kc, st->e1);
        if (pre_w) emit_div_bssy_cond(kc, st->e1, lbl_end, lbl_end, &bar, &lbl_reconv); else if (!wuni) begin_bssy(kc, lbl_end, &bar, &lbl_reconv);
        if (!raw_wu) kc->div_depth++;
        if (lwdiv) kc->wdiv_depth++;
        if (!has_cv && !pre_w) emit_branch_cond(kc, st->e1, lbl_end, 0);
        emit_label(kc, lbl_head); if (!has_cv) push_cond_bounds(kc, st->e1);
        compile_loop_body(kc, &st->body, lbl_end, brk_v); kc->tid_lt = saved_tlt; kc->lt_depth = saved_ltd;
        if (has_cv) emit_bra(kc, lbl_head, ISA_PT, 0); else emit_branch_cond(kc, st->e1, lbl_head, 1);
        if (lwdiv) kc->wdiv_depth--;
        if (!raw_wu) kc->div_depth--;
        if (!wuni) end_bssy(kc, lbl_end, bar, lbl_reconv); else emit_label(kc, lbl_end);
        break; }
    case STMT_BREAK: {
        check_break_valid(kc); size_t ld = kc->loop_depth - 1u;
        if (kc->bssy_depth == kc->loop_bssy_base[ld]) emit_bra(kc, kc->loop_end_stack[ld], ISA_PT, 0);
        else { kc->loop_used_brk[ld] = 1u; for (uint32_t b = kc->loop_bssy_base[ld]; b < kc->bssy_depth; ++b) kc->bssy_has_brk[b] = 1u; emit_mov_i(kc, kc->loop_brk_reg[ld], 1u); emit_bra(kc, kc->bssy_end_lbl[kc->bssy_depth - 1u], ISA_PT, 0); }
        break; }
    default: skl2_fail(kc->err, "E_UNSUPPORTED_OP", kc->file, kc->cur_line, "unsupported statement kind"); } }
typedef struct CallFind { const char *n1, *n2; int found; } CallFind;
static void find_call_expr_cb(const Skl2Expr *e, void *ctx) { CallFind *cf = (CallFind *)ctx; if (e->kind == EXPR_CALL && (strcmp(e->sval, cf->n1) == 0 || strcmp(e->sval, cf->n2) == 0)) cf->found = 1; }
static int find_call_stmt_cb(const Skl2Stmt *st, void *ctx) { skl2_walk_stmt_exprs(st, 0, find_call_expr_cb, ctx); return ((CallFind *)ctx)->found; }
static int body_has_call(const Skl2StmtList *stmts, const char *n1, const char *n2) { CallFind cf = { n1, n2, 0 }; return skl2_walk_stmts(stmts, find_call_stmt_cb, &cf); }
static int op_is_int32_pipe(const CodeOp *op) { switch (op->kind) { case OP_IADD3_R: case OP_IADD3_I: case OP_LOP3_R: case OP_LOP3_I: case OP_SHF_R_I: case OP_SHF_R_R: case OP_SHF_L_I: case OP_SHF_L_R: return 1; default: return 0; } }
static uint8_t op_mem_space(const CodeOp *op) {
    switch (op->kind) {
    case OP_LDG: case OP_LDG256: case OP_STG: case OP_STG256: case OP_ATOMG_U32: case OP_ATOMG_CAS_U64: case OP_ATOMG_FP: case OP_REDG_FP: return 1u;
    case OP_LDS_W: case OP_LDSM_X4: case OP_LDSM_X2: case OP_STS: case OP_SYNCS_EXCH64: case OP_SYNCS_ARRIVE_TX: case OP_SYNCS_TRYWAIT: return 2u;
    case OP_LDGSTS128: case OP_LDGSTS32: case OP_LD_GEN32: case OP_UTMALDG_2D: return 3u;
    default: return 0u; } }
static int op_reuse_slots(const CodeOp *op, uint32_t s[3]) {
    s[0] = s[1] = s[2] = ISA_RZ; if (op->pred != ISA_PT) return 0;
    switch (op->kind) {
    case OP_FFMA_R: case OP_IADD3_R: case OP_IMAD_R: case OP_LOP3_R: case OP_SHF_L_R: s[0] = op->b; s[1] = op->c; s[2] = op->d; return 1;
    case OP_FFMA_I: case OP_IADD3_I: case OP_IMAD_I: case OP_LOP3_I: case OP_SHF_L_I: case OP_PRMT_I: case OP_FADD_R: s[0] = op->b; s[2] = op->c; return 1;
    case OP_SHF_R_R: s[1] = op->b; s[2] = op->c; return 1; case OP_SHF_R_I: s[2] = op->c; return 1;
    case OP_IMAD_WIDE_R: case OP_ISETP_R: case OP_FSETP_R: case OP_SEL_R: case OP_FMUL_R: case OP_FMNMX_R: case OP_F2FP_BF16_PACK: case OP_F2FP_E4M3_PACK: case OP_F2FP_E2M1_PACK: case OP_HMUL2_BF16_R: s[0] = op->b; s[1] = op->c; return 1;
    case OP_IMAD_WIDE_I: case OP_ISETP_I: case OP_FSETP_I: case OP_SEL_I: case OP_FADD_I: case OP_FMUL_I: case OP_HMUL2_BF16_I: s[0] = op->b; return 1;
    case OP_F2FP_E2M1_UNPACK: case OP_F2FP_E4M3_UNPACK: s[1] = op->b; return 1; case OP_HADD2_F32_HALF: s[2] = op->b; return 1;
    default: return 0; } }
static int is_zero_gpr_uni_mov(const CodeOp *m) { return !m->var_lat && m->pred == ISA_PT && (m->kind == OP_MOV_U || m->kind == OP_MOV_I || m->kind == OP_UISETP_R || m->kind == OP_UISETP_I || is_prol_uni_op(m->kind)); }
static uint32_t perm_lop3_lut(uint32_t lut, int p0, int p1, int p2) {
    uint32_t r = 0u;
    for (int m = 0; m < 8; ++m) { int v[3]; v[p0] = (m >> 2) & 1; v[p1] = (m >> 1) & 1; v[p2] = m & 1; if ((lut >> ((v[0] << 2) | (v[1] << 1) | v[2])) & 1u) r |= 1u << m; }
    return r; }
static int count_reuse_s(const uint32_t ls[3], const RegSet *lwr, const uint32_t s[3]) { int h = 0; for (int k = 0; k < 3; ++k) if (s[k] < 255u && s[k] == ls[k] && !rset_has(lwr, s[k])) h++; return h; }
static int op_commute_reuse(CodeOp *op, const uint32_t ls[3], const RegSet *lwr, int apply) {
    uint32_t s[3]; if (!op_reuse_slots(op, s)) return 0; int best = count_reuse_s(ls, lwr, s);
    if ((op->kind == OP_IADD3_R && (op->flags & ~3) == 0) || op->kind == OP_LOP3_R) {
        static const uint8_t kP[5][3] = {{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}}; uint32_t o[3] = { op->b, op->c, op->d }; int ng[3] = { op->flags & 1, (op->flags >> 1) & 1, 0 }, bi = -1;
        for (int p = 0; p < 5; ++p) { if (op->kind == OP_IADD3_R && ng[kP[p][2]]) continue; uint32_t t[3] = { o[kP[p][0]], o[kP[p][1]], o[kP[p][2]] }; int h = count_reuse_s(ls, lwr, t); if (h > best) { best = h; bi = p; } }
        if (apply && bi >= 0) { op->b = o[kP[bi][0]]; op->c = o[kP[bi][1]]; op->d = o[kP[bi][2]]; if (op->kind == OP_LOP3_R) op->e = perm_lop3_lut(op->e, kP[bi][0], kP[bi][1], kP[bi][2]); else op->flags = ng[kP[bi][0]] | (ng[kP[bi][1]] << 1); }
        return best; }
    int sw01 = op->kind == OP_FFMA_R || op->kind == OP_FMUL_R || op->kind == OP_IMAD_R || op->kind == OP_IMAD_WIDE_R || op->kind == OP_HMUL2_BF16_R || (op->kind == OP_FMNMX_R && (op->flags & 6) == 0) || op->kind == OP_ISETP_R || op->kind == OP_FSETP_R || op->kind == OP_SEL_R;
    int sw02 = (op->kind == OP_FADD_R && ((op->flags & 7) == 0 || (op->flags & 7) == 3)) || (op->kind == OP_IADD3_I && op->flags == 0) || (op->kind == OP_IMAD_I && op->imm == 1u) || op->kind == OP_LOP3_I;
    if (sw01 || sw02) {
        uint32_t t[3] = { s[0], s[1], s[2] }; int q = sw01 ? 1 : 2; uint32_t tmp = t[0]; t[0] = t[q]; t[q] = tmp; int h = count_reuse_s(ls, lwr, t);
        if (h > best) { best = h; if (apply) { uint32_t r = op->b; op->b = op->c; op->c = r; if (op->kind == OP_ISETP_R || op->kind == OP_FSETP_R) op->d = commute_cmp_code(op->d); else if (op->kind == OP_SEL_R) op->flags ^= 1; else if (op->kind == OP_LOP3_I) op->d = perm_lop3_lut(op->d, 2, 1, 0); } } }
    return best; }
static int op_reuse_hits(const CodeOp *op, const uint32_t ls[3], const RegSet *lwr) { CodeOp cp = *op; return op_commute_reuse(&cp, ls, lwr, 0); }
static int op_fast_pred_read(const CodeOp *op) { return op->pred == ISA_PT && (op->kind == OP_SEL_I || op->kind == OP_SEL_R || op->kind == OP_ISETP_R || op->kind == OP_ISETP_I); }
static int op_base_stall(const CodeOp *op) { return op->kind == OP_LDGDEPBAR ? 1 : ((op->is_exit || op->is_branch || op->is_bar) ? 5 : 1); }
static void list_schedule_block(CodeOp **block, size_t n, CodeOp **out, int allow_reuse, const CodeOp *term, int post_phys, uint32_t sm_num) {
    if (n <= 2u) { for (size_t i = 0u; i < n; ++i) { out[i] = block[i]; } return; }
    typedef struct Edge { size_t to; int lat; struct Edge *next; } Edge;
    int gddr7_pp = (sm_num == 120u && post_phys);
    size_t max_edges = n * (n - 1u) / 2u, eused = 0u, rlen = 0u, out_n = 0u, *ready = (size_t *)skl2_xmalloc(n * sizeof(size_t));
    Edge **adj = (Edge **)skl2_xcalloc(n, sizeof(Edge *)), *epool = (Edge *)skl2_xmalloc((max_edges > 0u ? max_edges : 1u) * sizeof(Edge));
    int *indeg = (int *)skl2_xcalloc(n, sizeof(int)), *earliest = (int *)skl2_xcalloc(n, sizeof(int)), *height = (int *)skl2_xmalloc(n * sizeof(int));
    for (size_t i = 0u; i < n; ++i) {
        const CodeOp *oi = block[i]; uint8_t msi = op_mem_space(oi);
        for (size_t j = i + 1u; j < n; ++j) {
            const CodeOp *oj = block[j]; int lat = 0;
            if (rset_intersects(&oi->writes, &oj->reads) || rset_intersects(&oi->writes, &oj->mem_addr_reads) || (oi->uwrites & oj->ureads) != 0u) {
                if (oi->var_lat) lat = (oi->kind == OP_LDG || oi->kind == OP_LDG256) ? (gddr7_pp ? 124 : (sm_num == 120u ? 52 : 36)) : (!rset_empty(&oi->mem_addr_reads) ? (gddr7_pp ? 42 : 20) : (gddr7_pp ? 18 : 14));
                else if (rset_intersects(&oj->mem_addr_reads, &oi->writes)) lat = (int)oi->fixed_lat + 1;
                else if ((oi->pipe == PIPE_FP32 && oj->pipe == PIPE_FP32) || (op_is_int32_pipe(oi) && op_is_int32_pipe(oj))) lat = 4;
                else if (oj->pipe == PIPE_MMA && oi->pipe != PIPE_MMA) lat = (int)oi->fixed_lat + 3;
                else lat = (int)oi->fixed_lat; }
            if ((oi->pwrites & oj->preads) != 0u) { lat = imax(lat, op_fast_pred_read(oj) ? 5 : 13); }
            if (rset_intersects(&oi->reads, &oj->writes) || rset_intersects(&oi->mem_addr_reads, &oj->writes) || (oi->ureads & oj->uwrites) != 0u || (oi->preads & oj->pwrites) != 0u) {
                int war = (rset_intersects(&oi->mem_addr_reads, &oj->writes) || (oi->ureads & oj->uwrites) != 0u ||
                           ((oi->var_lat || oi->kind == OP_R2UR) && rset_intersects(&oi->reads, &oj->writes)) ||
                           ((oi->var_lat || !rset_empty(&oi->mem_addr_reads)) && (oi->preads & oj->pwrites) != 0u)) ? 6 : 1;
                if (oi->pipe == PIPE_MMA && (rset_intersects(&oi->reads, &oj->writes) || (oi->ureads & oj->uwrites) != 0u)) war = oi->kind == OP_HMMA ? 10 : 18;
                lat = imax(lat, war); }
            if (rset_intersects(&oi->writes, &oj->writes) || (oi->uwrites & oj->uwrites) != 0u || (oi->pwrites & oj->pwrites) != 0u ||
                ((oi->is_store || oj->is_store) && (msi & op_mem_space(oj)) != 0u) ||
                (oi->forced_wr >= 0 && oj->forced_wr >= 0 && oi->forced_wr != oj->forced_wr))
                lat = imax(lat, 1);
            if (lat > 0) { Edge *e = &epool[eused++]; e->to = j; e->lat = lat; e->next = adj[i]; adj[i] = e; indeg[j]++; } } }
    for (size_t i = n; i > 0u; --i) {
        const CodeOp *oi = block[i - 1u]; int is_ls = oi->kind == OP_LDGSTS128 || oi->kind == OP_LDGSTS32;
        int vh = (oi->kind == OP_LDG || oi->kind == OP_LDG256) ? (gddr7_pp ? 104 : (sm_num == 120u ? 46 : 32)) : (!rset_empty(&oi->mem_addr_reads) ? (gddr7_pp ? 34 : 18) : (gddr7_pp ? 14 : 10));
        int h = is_ls ? (gddr7_pp ? 44 : 24) : (post_phys ? (oi->pwrites != 0u ? 13 : (oi->is_store ? 1 : (oi->var_lat ? vh : (int)oi->fixed_lat))) : 1);
        if (term != NULL && ((oi->pwrites & term->preads) != 0u || (oi->uwrites & term->ureads) != 0ull || (term->kind == OP_BSSY && oi->pwrites != 0u))) { h = imax(h, post_phys ? 26 : (term->kind == OP_BSSY ? 10 : 14)); }
        if (post_phys && term != NULL && (rset_intersects(&oi->writes, &term->reads) || rset_intersects(&oi->writes, &term->mem_addr_reads))) { h = imax(h, (int)oi->fixed_lat + 2); }
        for (Edge *e = adj[i - 1u]; e != NULL; e = e->next) { h = imax(h, e->lat + height[e->to]); }
        height[i - 1u] = h; }
    for (size_t i = 0u; i < n; ++i) { if (indeg[i] == 0) { ready[rlen++] = i; } }
    int cur_cycle = 0, has_ls = 0, uni_gap = 0, hwin = post_phys ? 6 : 4; uint32_t last_s[3] = { ISA_RZ, ISA_RZ, ISA_RZ }; RegSet last_wr; rset_clear(&last_wr);
    while (rlen > 0u) {
        int min_w = 1 << 30, min_l = 2, max_h = -1;
        for (size_t pos = 0u; pos < rlen; ++pos) {
            size_t xi = ready[pos]; int xw = imax(0, earliest[xi] - cur_cycle), xl = !((block[xi]->var_lat && !block[xi]->is_store) || block[xi]->kind == OP_LDGSTS128 || block[xi]->kind == OP_LDGSTS32);
            if (xw < min_w || (xw == min_w && xl < min_l)) { min_w = xw; min_l = xl; max_h = height[xi]; }
            else if (xw == min_w && xl == min_l && height[xi] > max_h) max_h = height[xi]; }
        size_t best_pos = 0u;
        for (size_t pos = 1u; pos < rlen; ++pos) {
            size_t ci = ready[pos], bi = ready[best_pos];
            int cw = imax(0, earliest[ci] - cur_cycle), bw = imax(0, earliest[bi] - cur_cycle);
            int cl = !((block[ci]->var_lat && !block[ci]->is_store) || block[ci]->kind == OP_LDGSTS128 || block[ci]->kind == OP_LDGSTS32);
            int bl = !((block[bi]->var_lat && !block[bi]->is_store) || block[bi]->kind == OP_LDGSTS128 || block[bi]->kind == OP_LDGSTS32);
            int cr = (allow_reuse && has_ls && cw == 0 && cl == min_l && max_h - height[ci] <= hwin) ? op_reuse_hits(block[ci], last_s, &last_wr) : 0;
            int br = (allow_reuse && has_ls && bw == 0 && bl == min_l && max_h - height[bi] <= hwin) ? op_reuse_hits(block[bi], last_s, &last_wr) : 0;
            if (cw != bw ? cw < bw : (cl != bl ? cl < bl : (cr != br ? cr > br : (height[ci] != height[bi] ? height[ci] > height[bi] : ci < bi)))) { best_pos = pos; } }
        size_t chosen = ready[best_pos];
        if (best_pos + 1u < rlen) memmove(&ready[best_pos], &ready[best_pos + 1u], (rlen - best_pos - 1u) * sizeof(size_t));
        rlen--; out[out_n++] = block[chosen];
        if (op_reuse_slots(block[chosen], last_s)) { has_ls = 1; uni_gap = 0; last_wr = block[chosen]->writes; }
        else if (has_ls && is_zero_gpr_uni_mov(block[chosen]) && ++uni_gap <= 6) rset_or(&last_wr, &block[chosen]->writes);
        else has_ls = 0;
        int issue_cyc = imax(cur_cycle, earliest[chosen]);
        for (Edge *e = adj[chosen]; e != NULL; e = e->next) {
            earliest[e->to] = imax(earliest[e->to], issue_cyc + e->lat);
            if (--indeg[e->to] == 0) ready[rlen++] = e->to; }
        cur_cycle = issue_cyc + 1; }
    skl2_xfree(adj); skl2_xfree(epool); skl2_xfree(indeg); skl2_xfree(height); skl2_xfree(ready); skl2_xfree(earliest);
}
static uint32_t *opt_scalar_slots(CodeOp *op, size_t *out_n, int *out_slow) {
    static _Thread_local uint32_t dummy; *out_slow = 0; *out_n = 0u;
    switch (op->kind) {
    case OP_MOV_R: case OP_ISETP_I: case OP_FSETP_I: case OP_SEL_I: case OP_I2FP_U32:
    case OP_FADD_I: case OP_FMUL_I: case OP_F2FP_E2M1_UNPACK: case OP_F2FP_E4M3_UNPACK: case OP_HADD2_F32_HALF: case OP_HMUL2_BF16_I: *out_n = 1u; return &op->b;
    case OP_SHF_R_I: *out_n = 1u; return &op->c;
    case OP_IADD3_I: case OP_IMAD_I: case OP_SHF_L_I: case OP_LOP3_I: case OP_PRMT_I: case OP_FFMA_I:
    case OP_FADD_R: case OP_FMUL_R: case OP_FMNMX_R: case OP_F2FP_BF16_PACK: case OP_F2FP_E4M3_PACK: case OP_F2FP_E2M1_PACK: case OP_HMUL2_BF16_R:
    case OP_ISETP_R: case OP_FSETP_R: case OP_SEL_R: case OP_SHF_R_R: *out_n = 2u; return &op->b;
    case OP_IADD3_R: case OP_IMAD_R: case OP_SHF_L_R: case OP_LOP3_R: case OP_FFMA_R: *out_n = 3u; return &op->b;
    case OP_MUFU: case OP_POPC: case OP_BREV: case OP_FLO_U32_SH: case OP_R2UR: case OP_SYNCS_ARRIVE_TX: case OP_SYNCS_TRYWAIT:
    case OP_SHFL_BFLY: case OP_SHFL_DOWN: case OP_SHFL_UP: case OP_LDS_W: *out_slow = 1; *out_n = 1u; return &op->b;
    case OP_SHFL_IDX: *out_slow = 1; *out_n = 2u; return &op->b;
    case OP_STG: if (op->d != ISA_STG_W_64 && op->d != ISA_STG_W_128) { *out_slow = 1; *out_n = 1u; return &op->b; } break;
    case OP_STS: *out_slow = 1; *out_n = op->flags == 0 ? 2u : 1u; return &op->a;
    default: break; }
    return &dummy; }
static void opt_refresh_scalar_reads(CodeOp *op) {
    size_t n = 0u; int slow = 0;
    uint32_t *sl = opt_scalar_slots(op, &n, &slow);
    if (n == 0u) return;
    rset_clear(&op->reads);
    if (!rset_empty(&op->mem_addr_reads)) rset_clear(&op->mem_addr_reads);
    if (op->kind == OP_STG) {
        op_add_r(&op->reads, op->a); op_add_r(&op->reads, op->a + 1u); op_add_r(&op->reads, op->b);
        op_add_r(&op->mem_addr_reads, op->a); op_add_r(&op->mem_addr_reads, op->a + 1u); op_add_r(&op->mem_addr_reads, op->b);
        return; }
    if (op->kind == OP_STS && op->flags != 0) {
        uint8_t vn = op->flags == 2 ? 4u : 2u;
        op_add_r(&op->reads, op->a); op_add_r(&op->mem_addr_reads, op->a);
        for (uint8_t k = 0u; k < vn; ++k) { op_add_r(&op->reads, op->b + k); op_add_r(&op->mem_addr_reads, op->b + k); }
        return; }
    for (size_t i = 0u; i < n; ++i) {
        op_add_r(&op->reads, sl[i]);
        if (op->kind == OP_STS || op->kind == OP_LDS_W) op_add_r(&op->mem_addr_reads, sl[i]); }
}
static void opt_set_mov_i(CodeOp *op, uint32_t imm) {
    op->kind = OP_MOV_I; op->imm = imm; op->flags = 0; op->preads = 0u; op->ureads = 0u; op->var_lat = 0u; op->pipe = PIPE_GEN; op->fixed_lat = 5u; rset_clear(&op->reads); }
static void opt_set_mov(CodeOp *op, uint32_t src_r) {
    if (src_r == ISA_RZ) { opt_set_mov_i(op, 0u); return; }
    op->flags = 0; op->preads = 0u; op->ureads = 0u; op->var_lat = 0u; op->pipe = PIPE_GEN; op->fixed_lat = 5u; rset_clear(&op->reads);
    op->kind = OP_MOV_R; op->b = src_r; op_add_r(&op->reads, src_r); }
static void opt_try_fuse_lop3(CodeOp *op, CodeOp *const def_op[256], const uint32_t use_cnt[256]) {
    if (op->kind != OP_LOP3_R && op->kind != OP_LOP3_I) return;
    int outer_imm = op->kind == OP_LOP3_I;
    uint32_t ox[3] = { op->b, outer_imm ? ISA_RZ : op->c, outer_imm ? op->c : op->d }, olut = outer_imm ? op->d : op->e;
    for (int s = 0; s < 3; ++s) {
        if ((outer_imm && s == 1) || ox[s] >= 255u || def_op[ox[s]] == NULL) continue;
        uint32_t rx = ox[s]; CodeOp *df = def_op[rx];
        if (df->kind != OP_LOP3_R && df->kind != OP_LOP3_I) continue;
        if (use_cnt[rx] > 1u && (outer_imm ? op->c != ISA_RZ : op->d != ISA_RZ)) continue;
        int inner_imm = df->kind == OP_LOP3_I, has_imm = outer_imm || inner_imm;
        if (outer_imm && inner_imm && op->imm != df->imm) continue;
        uint32_t imm_v = outer_imm ? op->imm : df->imm, regs[6], nr = 0u, rp = 0u;
        uint32_t ix[3] = { df->b, inner_imm ? ISA_RZ : df->c, inner_imm ? df->c : df->d }, ilut = inner_imm ? df->d : df->e;
        for (int k = 0; k < 3; ++k) {
            if ((outer_imm && k == 1) || k == s || ox[k] == ISA_RZ) continue;
            int seen = 0; for (uint32_t j = 0u; j < nr; ++j) if (regs[j] == ox[k]) seen = 1;
            if (!seen) regs[nr++] = ox[k]; }
        for (int k = 0; k < 3; ++k) {
            if ((inner_imm && k == 1) || ix[k] == ISA_RZ) continue;
            int seen = 0; for (uint32_t j = 0u; j < nr; ++j) if (regs[j] == ix[k]) seen = 1;
            if (!seen) regs[nr++] = ix[k]; }
        if (nr + (uint32_t)has_imm > 3u) continue;
        uint32_t sl_r[3] = { ISA_RZ, ISA_RZ, ISA_RZ }; int sl_is_imm[3] = { 0, 0, 0 };
        if (has_imm) { sl_is_imm[1] = 1; if (rp < nr) sl_r[0] = regs[rp++]; if (rp < nr) sl_r[2] = regs[rp++]; }
        else for (uint32_t j = 0u; j < nr; ++j) sl_r[j] = regs[j];
        static const uint8_t kT[3] = { 0xF0u, 0xCCu, 0xAAu };
        uint8_t it[3] = { 0u, 0u, 0u }, ot[3] = { 0u, 0u, 0u }, td = 0u, tn = 0u;
        for (int k = 0; k < 3; ++k) {
            if (inner_imm && k == 1) it[k] = kT[1];
            else if (ix[k] != ISA_RZ) for (int m = 0; m < 3; ++m) if (!sl_is_imm[m] && sl_r[m] == ix[k]) it[k] = kT[m]; }
        for (int bit = 0; bit < 8; ++bit)
            if ((ilut >> ((((it[0] >> bit) & 1u) << 2) | (((it[1] >> bit) & 1u) << 1) | ((it[2] >> bit) & 1u))) & 1u) td |= (uint8_t)(1u << bit);
        for (int k = 0; k < 3; ++k) {
            if (k == s) ot[k] = td; else if (outer_imm && k == 1) ot[k] = kT[1];
            else if (ox[k] != ISA_RZ) for (int m = 0; m < 3; ++m) if (!sl_is_imm[m] && sl_r[m] == ox[k]) ot[k] = kT[m]; }
        for (int bit = 0; bit < 8; ++bit)
            if ((olut >> ((((ot[0] >> bit) & 1u) << 2) | (((ot[1] >> bit) & 1u) << 1) | ((ot[2] >> bit) & 1u))) & 1u) tn |= (uint8_t)(1u << bit);
        if (tn == 0u || tn == 0xFFu) { opt_set_mov_i(op, tn ? 0xFFFFFFFFu : 0u); return; }
        for (int m = 0; m < 3; ++m) if (tn == kT[m]) { if (sl_is_imm[m]) opt_set_mov_i(op, imm_v); else opt_set_mov(op, sl_r[m]); return; }
        if (has_imm) { op->kind = OP_LOP3_I; op->b = sl_r[0]; op->imm = imm_v; op->c = sl_r[2]; op->d = tn; }
        else { op->kind = OP_LOP3_R; op->b = sl_r[0]; op->c = sl_r[1]; op->d = sl_r[2]; op->e = tn; }
        opt_refresh_scalar_reads(op); return; }
}
static uint32_t reg_kz(const uint32_t kz[256], uint32_t r) { return r == ISA_RZ ? ~0u : (r < 255u ? kz[r] : 0u); }
static int opt_as_uadd_i(const CodeOp *df, const uint32_t kz[256], uint32_t *out_r, uint32_t *out_imm) {
    if (df == NULL || df->c != ISA_RZ) return 0;
    if (df->kind == OP_IADD3_I && df->flags == 0) { *out_r = df->b; *out_imm = df->imm; return 1; }
    if (df->kind == OP_LOP3_I && (df->d == 0xFCu || df->d == 0x3Cu) && (reg_kz(kz, df->b) & df->imm) == df->imm) { *out_r = df->b; *out_imm = df->imm; return 1; }
    return 0;
}
static void opt_try_fuse_int_add(CodeOp *op, CodeOp *const def_op[256], const uint32_t use_cnt[256], const uint32_t kz[256]) {
    uint32_t dr = 0u, di = 0u;
    if (op->kind == OP_IADD3_R && op->d == ISA_RZ) {
        uint32_t rs[2] = { op->b, op->c }; int sgn[2] = { (op->flags & 1) ? -1 : 1, (op->flags & 2) ? -1 : 1 };
        for (int s = 0; s < 2; ++s) {
            uint32_t rx = rs[s], ro = rs[1 - s]; int sx = sgn[s], so = sgn[1 - s];
            if (rx >= 255u || def_op[rx] == NULL) continue;
            CodeOp *df = def_op[rx];
            if (so > 0 && sx > 0 && df->kind == OP_IMAD_R && df->d == ISA_RZ) {
                op->kind = OP_IMAD_R; op->b = df->b; op->c = df->c; op->d = ro; op->flags = 0; opt_refresh_scalar_reads(op); return; }
            if (so > 0 && ((df->kind == OP_IMAD_I && df->c == ISA_RZ) || (df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm < 32u && use_cnt[rx] <= 1u))) {
                uint32_t mc = df->kind == OP_SHF_L_I ? (1u << df->imm) : df->imm;
                op->kind = OP_IMAD_I; op->b = df->b; op->imm = sx > 0 ? mc : (0u - mc); op->c = ro; op->flags = 0; opt_refresh_scalar_reads(op); return; }
            if (sx > 0 && so < 0 && df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm == 1u && use_cnt[rx] <= 1u) {
                op->b = ro; op->c = df->b; op->d = df->b; op->flags = 1; opt_refresh_scalar_reads(op); return; }
            if (df->kind == OP_IADD3_R && df->d == ISA_RZ) {
                uint32_t tr[3] = { df->b, df->c, ro };
                int ts[3] = { sx * ((df->flags & 1) ? -1 : 1), sx * ((df->flags & 2) ? -1 : 1), so }, pi = -1, negs = 0;
                for (int k = 0; k < 3; ++k) { if (ts[k] > 0) pi = k; else ++negs; }
                if (pi >= 0 && negs <= 1) {
                    int i0 = (pi + 1) % 3, i1 = (pi + 2) % 3;
                    op->b = tr[i0]; op->c = tr[i1]; op->d = tr[pi]; op->flags = (ts[i0] < 0 ? 1 : 0) | (ts[i1] < 0 ? 2 : 0);
                    opt_refresh_scalar_reads(op); return; } }
            if ((df->kind == OP_IADD3_I && df->c == ISA_RZ) || (use_cnt[rx] <= 1u && opt_as_uadd_i(df, kz, &dr, &di))) {
                uint32_t fb = df->kind == OP_IADD3_I ? df->b : dr, fi = df->kind == OP_IADD3_I ? df->imm : di;
                int sd = sx * ((df->kind == OP_IADD3_I && (df->flags & 1)) ? -1 : 1); uint32_t imm = sx > 0 ? fi : (0u - fi);
                if (so > 0 || sd > 0) {
                    op->kind = OP_IADD3_I;
                    if (so > 0) { op->b = fb; op->c = ro; op->flags = sd < 0 ? 1 : 0; } else { op->b = ro; op->c = fb; op->flags = 1; }
                    op->imm = imm; opt_refresh_scalar_reads(op); return; } } }
    } else if (op->c == ISA_RZ && (op->kind == OP_IADD3_I || (op->kind == OP_LOP3_I && (op->d == 0xFCu || op->d == 0x3Cu) && (reg_kz(kz, op->b) & op->imm) == op->imm)) && op->b < 255u && def_op[op->b] != NULL) {
        CodeOp *df = def_op[op->b]; int sa = (op->kind == OP_IADD3_I && (op->flags & 1)) ? -1 : 1;
        if ((df->kind == OP_IADD3_I && df->c == ISA_RZ) || (use_cnt[op->b] <= 1u && opt_as_uadd_i(df, kz, &dr, &di))) {
            uint32_t fb = df->kind == OP_IADD3_I ? df->b : dr, fi = df->kind == OP_IADD3_I ? df->imm : di;
            op->kind = OP_IADD3_I; op->b = fb; op->imm += sa > 0 ? fi : (0u - fi); op->flags = (sa * ((df->kind == OP_IADD3_I && (df->flags & 1)) ? -1 : 1)) < 0 ? 1 : 0; opt_refresh_scalar_reads(op);
        } else if (df->kind == OP_IADD3_I && df->c != ISA_RZ && sa > 0) {
            op->kind = OP_IADD3_I; op->b = df->b; op->c = df->c; op->imm += df->imm; op->flags = df->flags; opt_refresh_scalar_reads(op);
        } else if (sa > 0 && df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm == 1u && use_cnt[op->b] <= 1u) {
            op->kind = OP_IADD3_I; op->b = df->b; op->c = df->b; op->flags = 0; opt_refresh_scalar_reads(op);
        } else if (df->kind == OP_IADD3_R && df->d == ISA_RZ) {
            int s0 = sa * ((df->flags & 1) ? -1 : 1), s1 = sa * ((df->flags & 2) ? -1 : 1);
            if (s0 > 0) { op->kind = OP_IADD3_I; op->b = df->c; op->c = df->b; op->flags = s1 < 0 ? 1 : 0; opt_refresh_scalar_reads(op); }
            else if (s1 > 0) { op->kind = OP_IADD3_I; op->b = df->b; op->c = df->c; op->flags = s0 < 0 ? 1 : 0; opt_refresh_scalar_reads(op); } }
    } else if (op->kind == OP_IADD3_I && op->c != ISA_RZ) {
        if (op->c < 255u && def_op[op->c] != NULL && ((def_op[op->c]->kind == OP_IADD3_I && def_op[op->c]->c == ISA_RZ && (def_op[op->c]->flags == 0 || (op->flags & 1) == 0)) || (use_cnt[op->c] <= 1u && opt_as_uadd_i(def_op[op->c], kz, &dr, &di)))) {
            CodeOp *df = def_op[op->c];
            if (df->kind == OP_IADD3_I && (df->flags & 1) != 0) { op->c = op->b; op->b = df->b; op->imm += df->imm; op->flags = 1; }
            else { op->c = df->kind == OP_IADD3_I ? df->b : dr; op->imm += df->kind == OP_IADD3_I ? df->imm : di; }
            opt_refresh_scalar_reads(op);
        } else if (op->b < 255u && def_op[op->b] != NULL && ((def_op[op->b]->kind == OP_IADD3_I && def_op[op->b]->c == ISA_RZ) || (use_cnt[op->b] <= 1u && opt_as_uadd_i(def_op[op->b], kz, &dr, &di)))) {
            CodeOp *df = def_op[op->b]; int sa = (op->flags & 1) ? -1 : 1, sb = (df->kind == OP_IADD3_I && (df->flags & 1)) ? -1 : 1;
            uint32_t fi = df->kind == OP_IADD3_I ? df->imm : di;
            op->b = df->kind == OP_IADD3_I ? df->b : dr; op->imm += sa > 0 ? fi : (0u - fi); op->flags = (sa * sb) < 0 ? 1 : 0; opt_refresh_scalar_reads(op); } }
}
static int opt_pure_cse_eq(const CodeOp *x, const CodeOp *y) {
    if (x->kind != y->kind || x->imm != y->imm) return 0;
    if (x->flags == y->flags && x->b == y->b && x->c == y->c && x->d == y->d && x->e == y->e) {
        if (x->kind == OP_FADD_I || x->kind == OP_FMUL_I || x->kind == OP_FFMA_I) return isa_f32_bits(x->fval) == isa_f32_bits(y->fval);
        switch (x->kind) {
        case OP_LDC: return x->c == 32u;
        case OP_MOV_U: case OP_IADD3_R: case OP_IADD3_I: case OP_IMAD_I: case OP_IMAD_R: case OP_SHF_R_I: case OP_SHF_R_R:
        case OP_SHF_L_I: case OP_SHF_L_R: case OP_LOP3_I: case OP_LOP3_R: case OP_PRMT_I: case OP_I2FP_U32:
        case OP_SEL_I: case OP_SEL_R: case OP_FFMA_R: case OP_FADD_R: case OP_FMUL_R: case OP_FMNMX_R: case OP_S2R:
        case OP_F2FP_BF16_PACK: case OP_F2FP_E4M3_PACK: case OP_F2FP_E2M1_PACK: case OP_F2FP_E2M1_UNPACK: case OP_F2FP_E4M3_UNPACK: case OP_HADD2_F32_HALF: case OP_HMUL2_BF16_I: case OP_HMUL2_BF16_R: return 1;
        default: return 0; } }
    if (x->kind == OP_IMAD_R || x->kind == OP_FFMA_R) return x->flags == y->flags && x->d == y->d && x->b == y->c && x->c == y->b;
    if (x->kind == OP_FMUL_R || x->kind == OP_HMUL2_BF16_R) return x->flags == y->flags && x->b == y->c && x->c == y->b;
    if (x->kind == OP_FADD_R) return (x->flags & 4) == 0 && (y->flags & 4) == 0 && (((x->flags & 1) << 1) | ((x->flags & 2) >> 1)) == (y->flags & 3) && x->b == y->c && x->c == y->b;
    if (x->kind == OP_FMNMX_R) return (x->flags & 1) == (y->flags & 1) && (((x->flags & 2) << 1) | ((x->flags & 4) >> 1)) == (y->flags & 6) && x->b == y->c && x->c == y->b;
    if (x->kind == OP_SEL_R) return x->d == y->d && ((x->flags ^ y->flags) & 1) == 1 && x->b == y->c && x->c == y->b;
    if (x->kind == OP_IADD3_I) return x->flags == 0 && y->flags == 0 && x->b == y->c && x->c == y->b;
    if (x->kind == OP_IADD3_R && x->flags == 0 && y->flags == 0)
        return (x->b == y->c && x->c == y->b && x->d == y->d) || (x->b == y->d && x->c == y->c && x->d == y->b) || (x->b == y->b && x->c == y->d && x->d == y->c) ||
               (x->b == y->c && x->c == y->d && x->d == y->b) || (x->b == y->d && x->c == y->b && x->d == y->c);
    if (x->kind == OP_IADD3_R && (x->flags & ~3) == (y->flags & ~3)) return x->d == y->d && x->b == y->c && x->c == y->b && (((x->flags & 1) << 1) | ((x->flags & 2) >> 1)) == (y->flags & 3);
    if (x->kind == OP_LOP3_R) return x->flags == y->flags && x->d == y->d && x->b == y->c && x->c == y->b && (((x->e & 0xC3u) | ((x->e & 0x0Cu) << 2u) | ((x->e & 0x30u) >> 2u)) == y->e);
    return 0; }
static int opt_try_const_reg(uint32_t r, CodeOp *const def_op[256], uint32_t *out_imm) { return (r == ISA_RZ || (r < 255u && def_op[r] != NULL && def_op[r]->kind == OP_MOV_I)) ? (*out_imm = r == ISA_RZ ? 0u : def_op[r]->imm, 1) : 0; }
static int opt_bits_to_fval(uint32_t bits, double *out_fv) { float f = 0.0f; memcpy(&f, &bits, sizeof(f)); return isa_f32_bits((double)f) == bits ? (*out_fv = (double)f, 1) : 0; }
static void opt_fold_1var_lop3(CodeOp *op, CodeOp *df) {
    uint8_t codes[32], uniq[4] = {0}, nu = 0u;
    for (uint32_t b = 0u; b < 32u; ++b) {
        uint32_t m1 = (df->imm >> b) & 1u, m2 = (op->imm >> b) & 1u, c = 0u;
        for (uint32_t x = 0u; x < 2u; ++x) c |= (((op->d >> ((((df->d >> ((x << 2u) | (m1 << 1u))) & 1u) << 2u) | (m2 << 1u))) & 1u) << x);
        codes[b] = (uint8_t)c; int seen = 0;
        for (uint8_t k = 0u; k < nu; ++k) if (uniq[k] == c) seen = 1;
        if (!seen) { if (nu >= 2u) return; uniq[nu++] = (uint8_t)c; } }
    if (nu == 1u && uniq[0] != 1u) { if (uniq[0] == 2u) opt_set_mov(op, df->b); else opt_set_mov_i(op, uniq[0] == 3u ? 0xFFFFFFFFu : 0u); return; }
    uint8_t c0 = uniq[0], c1 = nu > 1u ? uniq[1] : uniq[0]; uint32_t imm_n = 0u, lut_n = 0u;
    for (uint32_t b = 0u; b < 32u; ++b) if (codes[b] == c1) imm_n |= (1u << b);
    for (uint32_t idx = 0u; idx < 8u; ++idx) if ((((idx >> 1u) & 1u ? c1 : c0) >> ((idx >> 2u) & 1u)) & 1u) lut_n |= (1u << idx);
    op->b = df->b; op->imm = imm_n; op->c = ISA_RZ; op->d = lut_n; opt_refresh_scalar_reads(op); }
static int opt_is_fabsf(const CodeOp *df) { return df != NULL && df->kind == OP_LOP3_I && df->imm == 0x7FFFFFFFu && df->c == ISA_RZ && df->d == 0xC0u; }
static int opt_is_fnabsf(const CodeOp *df) { return df != NULL && df->kind == OP_LOP3_I && df->imm == 0x80000000u && df->c == ISA_RZ && df->d == 0xFCu; }
static int opt_is_fneg(const CodeOp *df) { return df != NULL && df->kind == OP_LOP3_I && df->imm == 0x80000000u && df->c == ISA_RZ && df->d == 0x3Cu; }
static uint32_t eval_prmt_const(uint32_t b, uint32_t c, uint32_t sel) {
    uint64_t pair = (uint64_t)b | ((uint64_t)c << 32u); uint32_t out = 0u;
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t s = (sel >> (j * 4u)) & 0xFu, byte = (uint32_t)((pair >> ((s & 7u) * 8u)) & 0xFFu);
        if ((s & 8u) != 0u) byte = (byte & 0x80u) ? 0xFFu : 0u;
        out |= byte << (j * 8u); }
    return out; }
static int opt_eval_icmp(uint32_t a, uint32_t b, uint32_t cmp, int is_u) {
    int lt = is_u ? (a < b) : ((int32_t)a < (int32_t)b), gt = is_u ? (a > b) : ((int32_t)a > (int32_t)b);
    return ((cmp & 1u) && lt) || ((cmp & 2u) && a == b) || ((cmp & 4u) && gt); }
static void opt_set_sel_z(CodeOp *op, uint32_t imm, uint32_t sp, int neg) {
    if (imm == 0u) { opt_set_mov(op, ISA_RZ); return; }
    op->kind = OP_SEL_I; op->b = ISA_RZ; op->imm = imm; op->c = sp; op->flags = neg & 1;
    op->pipe = PIPE_GEN; op->fixed_lat = 5u; op->preads = (uint8_t)(1u << sp); rset_clear(&op->reads); }
static void opt_sel_fold_isetp_i(CodeOp *op, const CodeOp *pd, uint32_t sp) {
    uint32_t cmp = pd->c, kv = pd->imm; int zeq = pd->flags && ((kv == 1u && (cmp == ISA_CMP_LT || cmp == ISA_CMP_GE)) || (kv == 0u && (cmp == ISA_CMP_LE || cmp == ISA_CMP_GT)));
    if (!(cmp == ISA_CMP_EQ || cmp == ISA_CMP_NE || zeq)) return;
    if (zeq) kv = 0u;
    int eq_b = (cmp == ISA_CMP_EQ || cmp == ISA_CMP_LT || cmp == ISA_CMP_LE) == ((op->flags & 1) == 0);
    if (op->kind == OP_SEL_I && op->b == pd->b) {
        if (op->imm == kv) { if (eq_b) opt_set_mov_i(op, kv); else opt_set_mov(op, pd->b); }
        else if (eq_b && kv == 0u) opt_set_sel_z(op, op->imm, sp, op->flags);
        else if (eq_b && op->imm == 0u) opt_set_sel_z(op, kv, sp, op->flags ^ 1);
    } else if (op->kind == OP_SEL_R) {
        if (eq_b && op->b == pd->b) { if (kv == 0u) { op->b = ISA_RZ; if (op->c == ISA_RZ) opt_set_mov(op, ISA_RZ); else opt_refresh_scalar_reads(op); } else { op->kind = OP_SEL_I; op->b = op->c; op->imm = kv; op->c = sp; op->flags ^= 1; opt_refresh_scalar_reads(op); } }
        else if (!eq_b && op->c == pd->b) { if (op->b == ISA_RZ) opt_set_sel_z(op, kv, sp, op->flags); else { op->kind = OP_SEL_I; op->imm = kv; op->c = sp; opt_refresh_scalar_reads(op); } } } }
static void opt_peephole_sel(CodeOp *op, CodeOp *const def_op[256], const uint32_t use_cnt[256], CodeOp *const pdef[7]) {
    uint32_t sp = op->kind == OP_SEL_R ? op->d : op->c, imm = 0u;
    if (op->b < 255u && use_cnt[op->b] <= 1u && def_op[op->b] != NULL && (def_op[op->b]->kind == OP_SEL_R || def_op[op->b]->kind == OP_SEL_I) &&
        (def_op[op->b]->kind == OP_SEL_R ? def_op[op->b]->d : def_op[op->b]->c) == sp) {
        CodeOp *df = def_op[op->b];
        if ((df->flags & 1) == (op->flags & 1)) { op->b = df->b; opt_refresh_scalar_reads(op); }
        else if (df->kind == OP_SEL_R) { op->b = df->c; opt_refresh_scalar_reads(op); }
        else if (op->kind == OP_SEL_R) { op->kind = OP_SEL_I; op->b = op->c; op->imm = df->imm; op->c = sp; op->flags ^= 1; opt_refresh_scalar_reads(op); }
        else if (df->imm == op->imm) { opt_set_mov_i(op, df->imm); return; } }
    if (op->kind == OP_SEL_R && op->c < 255u && use_cnt[op->c] <= 1u && def_op[op->c] != NULL && (def_op[op->c]->kind == OP_SEL_R || def_op[op->c]->kind == OP_SEL_I) &&
        (def_op[op->c]->kind == OP_SEL_R ? def_op[op->c]->d : def_op[op->c]->c) == sp) {
        CodeOp *df = def_op[op->c];
        if ((df->flags & 1) != (op->flags & 1)) { op->c = df->b; opt_refresh_scalar_reads(op); }
        else if (df->kind == OP_SEL_R) { op->c = df->c; opt_refresh_scalar_reads(op); }
        else { op->kind = OP_SEL_I; op->imm = df->imm; op->c = sp; opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_SEL_R) {
        if (op->b == op->c) { opt_set_mov(op, op->b); return; }
        if (opt_try_const_reg(op->c, def_op, &imm) && !(op->c == ISA_RZ && opt_try_const_reg(op->b, def_op, &imm))) {
            (void)opt_try_const_reg(op->c, def_op, &imm); op->kind = OP_SEL_I; op->imm = imm; op->c = op->d; opt_refresh_scalar_reads(op);
        } else if (opt_try_const_reg(op->b, def_op, &imm)) { op->kind = OP_SEL_I; op->b = op->c; op->imm = imm; op->c = op->d; op->flags ^= 1; opt_refresh_scalar_reads(op); }
    } else if (op->kind == OP_SEL_I && opt_try_const_reg(op->b, def_op, &imm) && imm == op->imm) { opt_set_mov_i(op, op->imm); return; }
    sp = op->kind == OP_SEL_R ? op->d : op->c;
    if (sp < 7u && pdef[sp] != NULL && (pdef[sp]->kind == OP_ISETP_R || pdef[sp]->kind == OP_ISETP_I)) {
        CodeOp *pd = pdef[sp]; uint32_t cmp = pd->kind == OP_ISETP_R ? pd->d : pd->c;
        if (pd->kind == OP_ISETP_I && pd->b == ISA_RZ && cmp >= 1u && cmp <= 6u) {
            int pv = opt_eval_icmp(0u, pd->imm, cmp, pd->flags != 0) ^ (op->flags & 1);
            if (pv) opt_set_mov(op, op->b); else if (op->kind == OP_SEL_R) opt_set_mov(op, op->c); else opt_set_mov_i(op, op->imm);
            return; }
        if (pd->kind == OP_ISETP_I) opt_sel_fold_isetp_i(op, pd, sp);
        else if ((cmp == ISA_CMP_EQ || cmp == ISA_CMP_NE) && op->kind == OP_SEL_R) {
            int eq_b = (cmp == ISA_CMP_EQ) == ((op->flags & 1) == 0); uint32_t ae = eq_b ? op->b : op->c, an = eq_b ? op->c : op->b;
            if ((ae == pd->b && an == pd->c) || (ae == pd->c && an == pd->b)) { opt_set_mov(op, an); return; }
            if (ae < 255u && def_op[ae] && def_op[ae]->kind == OP_SEL_R && (an == pd->b || an == pd->c) &&
                (def_op[ae]->b == pd->b || def_op[ae]->b == pd->c) && (def_op[ae]->c == pd->b || def_op[ae]->c == pd->c)) opt_set_mov(op, an); } } }
static int opt_try_fold_sel_z(CodeOp *op, CodeOp *const def_op[256], const uint32_t use_cnt[256]) {
    uint32_t r = op->kind == OP_SHF_R_I ? op->c : op->b;
    CodeOp *df = r < 255u ? def_op[r] : NULL;
    if (df == NULL || df->kind != OP_SEL_I || df->b != ISA_RZ || df->c >= 7u) return 0;
    if (op->kind == OP_IMAD_I && op->c == ISA_RZ) { opt_set_sel_z(op, df->imm * op->imm, df->c, df->flags); return 1; }
    if (use_cnt[r] > 1u) return 0;
    if (op->kind == OP_SHF_L_I && op->flags == 0 && op->c == ISA_RZ && op->imm < 32u) { opt_set_sel_z(op, df->imm << op->imm, df->c, df->flags); return 1; }
    if (op->kind == OP_SHF_R_I && op->b < 32u) { opt_set_sel_z(op, op->b == 0u ? df->imm : ((op->flags && (df->imm & 0x80000000u)) ? ((df->imm >> op->b) | (~0u << (32u - op->b))) : (df->imm >> op->b)), df->c, df->flags); return 1; }
    if (op->kind == OP_IADD3_I && op->c == ISA_RZ && op->flags == 1 && (op->imm == 0u || op->imm == df->imm)) { opt_set_sel_z(op, op->imm == 0u ? (0u - df->imm) : df->imm, df->c, df->flags ^ (op->imm == df->imm)); return 1; }
    if (op->kind == OP_I2FP_U32) { opt_set_sel_z(op, isa_f32_bits((double)df->imm), df->c, df->flags); return 1; }
    if (op->kind == OP_PRMT_I && op->c == ISA_RZ && (op->imm & 0x8888u) == 0u) { opt_set_sel_z(op, eval_prmt_const(df->imm, 0u, op->imm), df->c, df->flags); return 1; }
    if (op->kind == OP_LOP3_I && op->c == ISA_RZ) {
        uint32_t y0 = ((op->d & 4u) ? op->imm : 0u) | ((op->d & 1u) ? ~op->imm : 0u);
        uint32_t yv = ((op->d & 0x40u) ? (df->imm & op->imm) : 0u) | ((op->d & 0x10u) ? (df->imm & ~op->imm) : 0u) | ((op->d & 4u) ? (~df->imm & op->imm) : 0u) | ((op->d & 1u) ? (~df->imm & ~op->imm) : 0u);
        if (y0 == yv) { opt_set_mov_i(op, y0); return 1; }
        if (y0 == 0u || yv == 0u) { opt_set_sel_z(op, y0 == 0u ? yv : y0, df->c, df->flags ^ (yv == 0u)); return 1; } }
    return 0;
}
static void opt_set_const_isetp(CodeOp *op, int val) { op->b = ISA_RZ; op->imm = val ? 0u : 1u; op->c = ISA_CMP_EQ; op->flags = 1; opt_refresh_scalar_reads(op); }
static void opt_peephole_isetp_i(CodeOp *op, CodeOp *const def_op[256], const uint32_t use_cnt[256], const uint32_t kz[256]) {
    int eq = op->c == ISA_CMP_EQ || op->c == ISA_CMP_NE; uint32_t kb = reg_kz(kz, op->b);
    if (eq && (op->imm & kb) != 0u) { opt_set_const_isetp(op, op->c == ISA_CMP_NE); return; }
    if (op->flags && op->c >= 1u && op->c <= 6u) {
        if (~kb == 0u) { opt_set_const_isetp(op, opt_eval_icmp(0u, op->imm, op->c, 1)); return; }
        if (~kb < op->imm || (op->imm == 0u && (op->c == ISA_CMP_LT || op->c == ISA_CMP_GE)) || (op->imm == ~0u && (op->c == ISA_CMP_LE || op->c == ISA_CMP_GT))) {
            opt_set_const_isetp(op, ~kb < op->imm ? opt_eval_icmp(0u, 1u, op->c, 1) : (op->c == ISA_CMP_GE || op->c == ISA_CMP_LE)); return; } }
    CodeOp *df = def_op[op->b];
    if (df == NULL || use_cnt[op->b] > 1u) return;
    if (df->kind == OP_IADD3_I && df->c == ISA_RZ) {
        if (eq) { op->b = df->b; op->imm = df->flags ? (df->imm - op->imm) : (op->imm - df->imm); opt_refresh_scalar_reads(op); return; }
        if (op->flags && !df->flags && op->imm >= df->imm && (uint64_t)(~reg_kz(kz, df->b)) + (uint64_t)df->imm <= 0xFFFFFFFFull) {
            op->b = df->b; op->imm -= df->imm; opt_refresh_scalar_reads(op); return; } }
    if (eq && df->kind == OP_LOP3_I && df->c == ISA_RZ && df->d == 0x3Cu) { op->b = df->b; op->imm ^= df->imm; opt_refresh_scalar_reads(op); return; }
    if (op->flags && df->kind == OP_LOP3_I && df->c == ISA_RZ && df->d == 0xC0u) {
        uint32_t kbx = reg_kz(kz, df->b), lc = ~(df->imm | kbx);
        if ((lc & (lc + 1u)) == 0u) {
            if (eq && op->imm == 0u && lc < ~0u) { op->b = df->b; op->imm = lc + 1u; op->c = op->c == ISA_CMP_EQ ? ISA_CMP_LT : ISA_CMP_GE; opt_refresh_scalar_reads(op); return; }
            if (eq && (~kbx & (~kbx + 1u)) == 0u && op->imm == (~kbx & df->imm)) { op->b = df->b; op->c = op->c == ISA_CMP_EQ ? ISA_CMP_GE : ISA_CMP_LT; opt_refresh_scalar_reads(op); return; }
            if ((op->c == ISA_CMP_LT || op->c == ISA_CMP_GE) && (op->imm & lc) == 0u) { op->b = df->b; opt_refresh_scalar_reads(op); return; } } }
    if (op->flags && df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm > 0u && df->imm < 32u && (reg_kz(kz, df->b) >> (32u - df->imm)) == ((1u << df->imm) - 1u)) {
        uint32_t lm = (1u << df->imm) - 1u, rem = op->imm & lm;
        if (!eq || rem == 0u) { op->b = df->b; op->imm >>= df->imm; if (rem != 0u) op->c = (op->c == ISA_CMP_LT || op->c == ISA_CMP_LE) ? ISA_CMP_LE : ISA_CMP_GT; opt_refresh_scalar_reads(op); return; } }
    if (op->flags && (op->c == ISA_CMP_LT || op->c == ISA_CMP_GE) && df->kind == OP_SHF_R_I && !df->flags && df->b < 32u && ((uint64_t)op->imm << df->b) <= 0xFFFFFFFFull) {
        op->b = df->c; op->imm <<= df->b; opt_refresh_scalar_reads(op); }
}
static int opt_peephole_int_id(CodeOp *op, CodeOp *const def_op[256]) {
    uint32_t imm = 0u;
    if (op->kind == OP_IMAD_R) {
        if (opt_try_const_reg(op->c, def_op, &imm)) { op->kind = OP_IMAD_I; op->imm = imm; op->c = op->d; opt_refresh_scalar_reads(op); }
        else if (opt_try_const_reg(op->b, def_op, &imm)) { op->kind = OP_IMAD_I; op->b = op->c; op->imm = imm; op->c = op->d; opt_refresh_scalar_reads(op); }
        else if (op->b == ISA_RZ || op->c == ISA_RZ) { opt_set_mov(op, op->d); return 1; } }
    if (op->kind == OP_IMAD_I) {
        if (op->c == op->b && op->b != ISA_RZ) { op->imm += 1u; op->c = ISA_RZ; opt_refresh_scalar_reads(op); }
        if (op->b == ISA_RZ || op->imm == 0u) { opt_set_mov(op, op->c); return 1; }
        if (op->imm == 1u) { if (op->c == ISA_RZ) opt_set_mov(op, op->b); else { op->kind = OP_IADD3_R; op->d = ISA_RZ; op->flags = 0; opt_refresh_scalar_reads(op); } return 1; }
        if (opt_try_const_reg(op->b, def_op, &imm)) {
            if (op->c == ISA_RZ) opt_set_mov_i(op, op->imm * imm); else { op->kind = OP_IADD3_I; op->b = op->c; op->imm *= imm; op->c = ISA_RZ; op->flags = 0; opt_refresh_scalar_reads(op); }
            return 1; } }
    if (op->kind == OP_IADD3_I) {
        if ((op->flags & 1) != 0 && op->b == op->c) { opt_set_mov_i(op, op->imm); return 1; }
        if (op->imm == 0u && op->c == ISA_RZ && op->flags == 0) { opt_set_mov(op, op->b); return 1; }
        if (op->b == ISA_RZ && op->c == ISA_RZ) { opt_set_mov_i(op, op->imm); return 1; }
        if (op->b == ISA_RZ && op->c != ISA_RZ) { op->b = op->c; op->c = ISA_RZ; op->flags = 0; opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_IADD3_R) {
        if (op->b == ISA_RZ && op->c == ISA_RZ) { opt_set_mov(op, op->d); return 1; }
        if (op->c == ISA_RZ && op->d == ISA_RZ && (op->flags & 1) == 0) { opt_set_mov(op, op->b); return 1; }
        if (op->b == ISA_RZ && op->d == ISA_RZ && (op->flags & 2) == 0) { opt_set_mov(op, op->c); return 1; }
        if (op->b == op->c && ((op->flags & 3) == 1 || (op->flags & 3) == 2)) { opt_set_mov(op, op->d); return 1; }
        if ((op->flags & 1) != 0 && op->b == op->d) { if ((op->flags & 2) == 0) opt_set_mov(op, op->c); else { op->b = op->c; op->c = op->d = ISA_RZ; op->flags = 1; opt_refresh_scalar_reads(op); } return 1; }
        if ((op->flags & 2) != 0 && op->c == op->d) { if ((op->flags & 1) == 0) opt_set_mov(op, op->b); else { op->c = op->d = ISA_RZ; op->flags = 1; opt_refresh_scalar_reads(op); } return 1; }
        if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm)) { op->kind = OP_IADD3_I; op->b = op->c; op->imm = (op->flags & 1) ? (0u - imm) : imm; op->c = op->d; op->flags = (op->flags & 2) ? 1 : 0; opt_refresh_scalar_reads(op); return 1; }
        if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm)) { op->kind = OP_IADD3_I; op->imm = (op->flags & 2) ? (0u - imm) : imm; op->c = op->d; op->flags &= 1; opt_refresh_scalar_reads(op); return 1; }
        if (op->d < 255u && (op->flags & 3) != 3 && opt_try_const_reg(op->d, def_op, &imm)) {
            if ((op->flags & 2) != 0) { uint32_t tb = op->b; op->b = op->c; op->c = tb; op->flags = 1; }
            op->kind = OP_IADD3_I; op->imm = imm; opt_refresh_scalar_reads(op); return 1; } }
    return 0;
}
static void opt_peephole_alu(CodeOp *op, CodeOp *const def_op[256], const uint32_t use_cnt[256], const uint32_t kz[256], CodeOp *const pdef[7], const uint8_t can_cse[256], int mode) {
    uint32_t imm = 0u; double fv = 0.0;
    if ((op->kind == OP_HMMA || op->kind == OP_QMMA_SF || op->kind == OP_OMMA_SF) && op->d < 252u) {
        int all_z = 1;
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (reg_kz(kz, op->d + k) != ~0u && (def_op[op->d + k] == NULL || def_op[op->d + k]->kind != OP_MOV_I || def_op[op->d + k]->imm != 0u)) { all_z = 0; break; } }
        if (all_z) {
            op->d = ISA_RZ; rset_clear(&op->reads);
            for (uint32_t k = 0u; k < 4u; ++k) op_add_r(&op->reads, op->b + k);
            for (uint32_t k = 0u; k < 2u; ++k) op_add_r(&op->reads, op->c + k);
            if (op->kind != OP_HMMA) { op_add_r(&op->reads, op->e); op_add_r(&op->reads, op->f); } }
        return; }
    if ((op->kind == OP_LDS_W || op->kind == OP_STS) && (op->kind == OP_LDS_W ? op->b : op->a) < 255u) {
        uint32_t *rp = op->kind == OP_LDS_W ? &op->b : &op->a, ar = 0u, ai = 0u; int ch = 0;
        for (int stp = 0; stp < 4 && *rp < 255u && opt_as_uadd_i(def_op[*rp], kz, &ar, &ai) && ai <= 0x40000u && op->offset >= 0 && op->offset + (int32_t)ai <= 0x7FFFFF; ++stp) {
            *rp = ar; op->offset += (int32_t)ai; ch = 1; }
        if (*rp < 255u && opt_try_const_reg(*rp, def_op, &ai) && ai <= 0x40000u && op->offset >= 0 && op->offset + (int32_t)ai <= 0x7FFFFF) {
            *rp = ISA_RZ; op->offset += (int32_t)ai; ch = 1; }
        if (ch) opt_refresh_scalar_reads(op);
        return; }
    if (op->kind == OP_SEL_R || op->kind == OP_SEL_I) { opt_peephole_sel(op, def_op, use_cnt, pdef); return; }
    if (opt_try_fold_sel_z(op, def_op, use_cnt) || (mode >= 1 && opt_peephole_int_id(op, def_op))) return;
    if (op->kind == OP_ISETP_R) {
        if (op->b == op->c) { op->kind = OP_ISETP_I; opt_set_const_isetp(op, (op->d & 2u) != 0u); return; }
        if (opt_try_const_reg(op->c, def_op, &imm)) { op->kind = OP_ISETP_I; op->imm = imm; op->c = op->d; opt_refresh_scalar_reads(op); }
        else if (opt_try_const_reg(op->b, def_op, &imm)) { op->kind = OP_ISETP_I; op->b = op->c; op->imm = imm; op->c = commute_cmp_code(op->d); opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_ISETP_I && op->b < 255u) { opt_peephole_isetp_i(op, def_op, use_cnt, kz); return; }
    if (op->kind == OP_FSETP_R) {
        if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm) && opt_bits_to_fval(imm, &fv)) { op->kind = OP_FSETP_I; op->fval = fv; op->c = op->d; opt_refresh_scalar_reads(op); }
        else if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm) && opt_bits_to_fval(imm, &fv)) { op->kind = OP_FSETP_I; op->b = op->c; op->fval = fv; op->c = commute_cmp_code(op->d); opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_FSETP_I && op->b < 255u && opt_is_fneg(def_op[op->b]) && opt_bits_to_fval(isa_f32_bits(op->fval) ^ 0x80000000u, &fv)) {
        op->b = def_op[op->b]->b; op->fval = fv; op->c = commute_cmp_code(op->c); opt_refresh_scalar_reads(op); return; }
    if (op->kind == OP_F2FP_BF16_PACK) {
        if (op->b < 255u && def_op[op->b] && def_op[op->b]->kind == OP_F2FP_BF16_PACK && def_op[op->b]->c == ISA_RZ) {
            if (op->c == ISA_RZ) { opt_set_mov(op, op->b); return; }
            op->b = def_op[op->b]->b; opt_refresh_scalar_reads(op); }
        if (op->c < 255u && def_op[op->c] && def_op[op->c]->kind == OP_F2FP_BF16_PACK && def_op[op->c]->c == ISA_RZ) {
            op->c = def_op[op->c]->b; opt_refresh_scalar_reads(op); }
        if (op->b == ISA_RZ && op->c == ISA_RZ) opt_set_mov(op, ISA_RZ);
        return; }
    if (op->kind == OP_PRMT_I) {
        uint32_t ib = 0u, ic = 0u;
        if ((op->imm & 0xFFFFu) == 0x3210u) { opt_set_mov(op, op->b); return; }
        if ((op->imm & 0xFFFFu) == 0x7654u) { opt_set_mov(op, op->c); return; }
        if (opt_try_const_reg(op->b, def_op, &ib) && opt_try_const_reg(op->c, def_op, &ic)) { opt_set_mov_i(op, eval_prmt_const(ib, ic, op->imm)); return; }
        if (op->c == ISA_RZ && (op->imm & 0x8888u) == 0u && op->b < 255u && def_op[op->b] != NULL) {
            CodeOp *df = def_op[op->b]; int is_l = df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && (df->imm == 8u || df->imm == 16u || df->imm == 24u);
            int is_r = df->kind == OP_SHF_R_I && df->flags == 0 && (df->b == 8u || df->b == 16u || df->b == 24u);
            if (is_l || is_r) {
                uint32_t sb = (is_l ? df->imm : df->b) >> 3u, nsel = 0u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t s = (op->imm >> (j * 4u)) & 7u, ns = s >= 4u ? 4u : (is_l ? (s >= sb ? s - sb : 4u) : (s + sb < 4u ? s + sb : 4u));
                    nsel |= ns << (j * 4u); }
                op->b = is_l ? df->b : df->c; op->imm = nsel; opt_refresh_scalar_reads(op); return; } }
        return; }
    if (op->kind == OP_FFMA_R) {
        if (op->b < 255u && op->c < 255u && opt_is_fneg(def_op[op->b]) && opt_is_fneg(def_op[op->c])) { op->b = def_op[op->b]->b; op->c = def_op[op->c]->b; opt_refresh_scalar_reads(op); }
        if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm) && opt_bits_to_fval(imm, &fv)) { op->kind = OP_FFMA_I; op->c = op->d; op->fval = fv; opt_refresh_scalar_reads(op); }
        else if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm) && opt_bits_to_fval(imm, &fv)) { op->kind = OP_FFMA_I; op->b = op->c; op->c = op->d; op->fval = fv; opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_FFMA_I) {
        uint32_t fb = isa_f32_bits(op->fval);
        if (op->b < 255u && opt_is_fneg(def_op[op->b]) && (fb & 0x7FFFFFFFu) <= 0x7F800000u && opt_bits_to_fval(fb ^ 0x80000000u, &fv)) { op->b = def_op[op->b]->b; op->fval = fv; fb ^= 0x80000000u; opt_refresh_scalar_reads(op); }
        if (fb == 0x3F800000u || fb == 0xBF800000u) { op->kind = OP_FADD_R; op->fval = 0.0; op->flags = fb == 0xBF800000u ? 1 : 0; opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_FMUL_R && op->flags == 0) {
        if (op->b < 255u && op->c < 255u && opt_is_fneg(def_op[op->b]) && opt_is_fneg(def_op[op->c])) { op->b = def_op[op->b]->b; op->c = def_op[op->c]->b; opt_refresh_scalar_reads(op); }
        if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm) && opt_bits_to_fval(imm, &fv)) { op->kind = OP_FMUL_I; op->c = ISA_RZ; op->fval = fv; opt_refresh_scalar_reads(op); }
        else if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm) && opt_bits_to_fval(imm, &fv)) { op->kind = OP_FMUL_I; op->b = op->c; op->c = ISA_RZ; op->fval = fv; opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_FMUL_I && op->flags == 0) {
        uint32_t fb = isa_f32_bits(op->fval);
        if (op->b < 255u && opt_is_fneg(def_op[op->b]) && (fb & 0x7FFFFFFFu) <= 0x7F800000u && opt_bits_to_fval(fb ^ 0x80000000u, &fv)) { op->b = def_op[op->b]->b; op->fval = fv; fb ^= 0x80000000u; opt_refresh_scalar_reads(op); }
        if (fb == 0x3F800000u) { opt_set_mov(op, op->b); return; } }
    if (op->kind == OP_FMNMX_R) {
        if (op->b < 255u && opt_is_fabsf(def_op[op->b])) { op->b = def_op[op->b]->b; op->flags |= 2; opt_refresh_scalar_reads(op); }
        if (op->c < 255u && opt_is_fabsf(def_op[op->c])) { op->c = def_op[op->c]->b; op->flags |= 4; opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_FADD_R) {
        if (op->b < 255u && (opt_is_fabsf(def_op[op->b]) || opt_is_fnabsf(def_op[op->b]))) {
            int fn = opt_is_fnabsf(def_op[op->b]); op->b = def_op[op->b]->b; if (fn && (op->flags & 4) == 0) op->flags ^= 1;
            op->flags |= 4; opt_refresh_scalar_reads(op);
        } else if ((op->flags & 4) == 0 && op->c < 255u && (opt_is_fabsf(def_op[op->c]) || opt_is_fnabsf(def_op[op->c]))) {
            int fn = opt_is_fnabsf(def_op[op->c]); uint32_t tb = op->b; op->b = def_op[op->c]->b; op->c = tb;
            op->flags = 4 | (((op->flags & 2) >> 1) ^ fn) | ((op->flags & 1) << 1); opt_refresh_scalar_reads(op); }
        if (op->b < 255u && opt_is_fneg(def_op[op->b])) { op->b = def_op[op->b]->b; if ((op->flags & 4) == 0) op->flags ^= 1; opt_refresh_scalar_reads(op); }
        if (op->c < 255u && opt_is_fneg(def_op[op->c])) { op->c = def_op[op->c]->b; op->flags ^= 2; opt_refresh_scalar_reads(op); }
        if ((op->flags & 1) == 0 && op->c < 255u && opt_try_const_reg(op->c, def_op, &imm) && opt_bits_to_fval(imm ^ ((op->flags & 2) ? 0x80000000u : 0u), &fv)) { op->kind = OP_FADD_I; op->c = ISA_RZ; op->flags &= 4; op->fval = fv; opt_refresh_scalar_reads(op); }
        else if ((op->flags & 2) == 0 && op->b < 255u && opt_try_const_reg(op->b, def_op, &imm) && opt_bits_to_fval((imm & ((op->flags & 4) ? 0x7FFFFFFFu : ~0u)) ^ ((op->flags & 1) ? 0x80000000u : 0u), &fv)) { op->kind = OP_FADD_I; op->b = op->c; op->c = ISA_RZ; op->flags = 0; op->fval = fv; opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_FADD_I) {
        if (op->b < 255u && opt_is_fabsf(def_op[op->b])) { op->b = def_op[op->b]->b; op->flags |= 4; opt_refresh_scalar_reads(op); }
        if ((op->flags & 4) != 0 && op->b < 255u && opt_is_fneg(def_op[op->b])) { op->b = def_op[op->b]->b; opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_SHF_L_I && op->flags == 0 && op->c == ISA_RZ && op->imm < 32u && op->b < 255u && def_op[op->b]) {
        CodeOp *df = def_op[op->b];
        uint32_t sh = op->imm, keep = sh == 0u ? ~0u : ((1u << (32u - sh)) - 1u);
        if (df->kind == OP_F2FP_BF16_PACK && sh == 16u) {
            if (df->c == ISA_RZ) opt_set_mov(op, ISA_RZ);
            else { op->kind = OP_F2FP_BF16_PACK; op->b = df->c; op->c = ISA_RZ; op->imm = 0u; op->flags = 0; opt_refresh_scalar_reads(op); }
            return; }
        if (df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm < 32u) { if (df->imm + sh >= 32u) opt_set_mov(op, ISA_RZ); else { op->b = df->b; op->imm = df->imm + sh; opt_refresh_scalar_reads(op); } return; }
        if (df->kind == OP_LOP3_I && df->c == ISA_RZ && df->d == 0xC0u) {
            if ((df->imm & keep) == keep) { op->b = df->b; opt_refresh_scalar_reads(op); return; }
            if (df->b < 255u && def_op[df->b] && def_op[df->b]->kind == OP_SHF_R_I && def_op[df->b]->flags == 0 && def_op[df->b]->b == sh) { op->kind = OP_LOP3_I; op->b = def_op[df->b]->c; op->imm = df->imm << sh; op->c = ISA_RZ; op->d = 0xC0u; opt_refresh_scalar_reads(op); return; }
        }
        if (df->kind == OP_SHF_R_I && df->flags == 0 && df->b == sh) { op->kind = OP_LOP3_I; op->b = df->c; op->imm = ~0u << sh; op->c = ISA_RZ; op->d = 0xC0u; opt_refresh_scalar_reads(op); return; }
        uint32_t ar = 0u, ai = 0u;
        if (mode >= 1 && sh > 0u && opt_as_uadd_i(df, kz, &ar, &ai)) {
            uint32_t tb = ar, tsh = sh;
            if (ar < 255u && def_op[ar] && def_op[ar]->kind == OP_SHF_L_I && def_op[ar]->flags == 0 && def_op[ar]->c == ISA_RZ && def_op[ar]->imm + sh < 32u) { tb = def_op[ar]->b; tsh += def_op[ar]->imm; }
            for (uint32_t k = 0u; k < 255u; ++k) if (can_cse[k] && def_op[k] && def_op[k]->kind == OP_SHF_L_I && def_op[k]->flags == 0 && def_op[k]->c == ISA_RZ && def_op[k]->b == tb && def_op[k]->imm == tsh) {
                op->kind = OP_IADD3_I; op->b = k; op->imm = ai << sh; op->c = ISA_RZ; op->flags = 0; opt_refresh_scalar_reads(op); return; } }
    }
    if (op->kind == OP_SHF_R_I && op->b < 32u && op->c < 255u && def_op[op->c]) {
        CodeOp *df = def_op[op->c]; uint32_t keep = op->b == 0u ? ~0u : (~0u << op->b);
        if (df->kind == OP_SHF_R_I && df->flags == op->flags && df->b < 32u) { if (!op->flags && df->b + op->b >= 32u) opt_set_mov(op, ISA_RZ); else { op->c = df->c; op->b = (op->flags && df->b + op->b > 31u) ? 31u : (df->b + op->b); opt_refresh_scalar_reads(op); } return; }
        if (!op->flags && df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm == op->b) { op->kind = OP_LOP3_I; op->b = df->b; op->imm = ~0u >> df->imm; op->c = ISA_RZ; op->d = 0xC0u; op->flags = 0; opt_refresh_scalar_reads(op); return; }
        if (!op->flags && df->kind == OP_LOP3_I && df->c == ISA_RZ && df->d == 0xC0u) {
            if ((df->imm & keep) == keep) { op->c = df->b; opt_refresh_scalar_reads(op); return; }
            if (df->b < 255u && def_op[df->b] && def_op[df->b]->kind == OP_SHF_L_I && def_op[df->b]->flags == 0 && def_op[df->b]->c == ISA_RZ && def_op[df->b]->imm == op->b) {
                op->kind = OP_LOP3_I; op->imm = df->imm >> op->b; op->b = def_op[df->b]->b; op->c = ISA_RZ; op->d = 0xC0u; op->flags = 0; opt_refresh_scalar_reads(op); return; } }
    }
    if (op->kind == OP_IMAD_I) {
        if (op->b < 255u && def_op[op->b] != NULL && ((def_op[op->b]->kind == OP_SHF_L_I && def_op[op->b]->flags == 0 && def_op[op->b]->c == ISA_RZ && def_op[op->b]->imm < 32u) || (def_op[op->b]->kind == OP_IMAD_I && def_op[op->b]->c == ISA_RZ))) {
            CodeOp *df = def_op[op->b]; op->b = df->b; op->imm = df->kind == OP_SHF_L_I ? (op->imm << df->imm) : (op->imm * df->imm); opt_refresh_scalar_reads(op); }
        if (op->imm > 1u && (op->imm & (op->imm - 1u)) == 0u && op->c < 255u && use_cnt[op->c] <= 1u && def_op[op->c] != NULL) {
            uint32_t sh = (uint32_t)__builtin_ctz(op->imm); CodeOp *dc = def_op[op->c];
            if (dc->kind == OP_SHF_R_I && dc->flags == 0 && dc->b == 32u - sh) {
                uint32_t hi_r = op->b; op->kind = OP_SHF_L_I; op->b = dc->c; op->imm = sh; op->c = hi_r; op->flags = 1; opt_refresh_scalar_reads(op); return; } }
        uint32_t ar = 0u, ai = 0u;
        if (mode >= 1 && op->b < 255u && opt_as_uadd_i(def_op[op->b], kz, &ar, &ai)) {
            for (uint32_t k = 0u; k < 255u; ++k) if (can_cse[k] && def_op[k] && def_op[k]->kind == OP_IMAD_I && def_op[k]->b == ar && def_op[k]->imm == op->imm && def_op[k]->c == op->c) {
                op->kind = OP_IADD3_I; op->b = k; op->imm = ai * op->imm; op->c = ISA_RZ; op->flags = 0; opt_refresh_scalar_reads(op); return; } } }
    if (op->kind == OP_LOP3_R) {
        if (op->c < 255u && opt_try_const_reg(op->c, def_op, &imm)) { op->kind = OP_LOP3_I; op->imm = imm; op->c = op->d; op->d = op->e; opt_refresh_scalar_reads(op); }
        else if (op->b < 255u && opt_try_const_reg(op->b, def_op, &imm)) { op->kind = OP_LOP3_I; op->b = op->c; op->imm = imm; op->c = op->d; op->d = (op->e & 0xC3u) | ((op->e & 0x0Cu) << 2u) | ((op->e & 0x30u) >> 2u); opt_refresh_scalar_reads(op); }
        else if (op->d < 255u && opt_try_const_reg(op->d, def_op, &imm)) { op->kind = OP_LOP3_I; op->imm = imm; op->d = (op->e & 0x99u) | ((op->e & 0x22u) << 1u) | ((op->e & 0x44u) >> 1u); opt_refresh_scalar_reads(op); } }
    if (op->kind == OP_LOP3_R && op->d == ISA_RZ && (op->e == 0xFCu || op->e == 0x3Cu) && op->b < 255u && op->c < 255u && def_op[op->b] && def_op[op->c]) {
        for (int s = 0; s < 2; ++s) {
            uint32_t rl = s ? op->c : op->b, rr = s ? op->b : op->c; CodeOp *dl = def_op[rl], *dr = def_op[rr];
            if (use_cnt[rl] <= 1u && use_cnt[rr] <= 1u && dl->kind == OP_SHF_L_I && dl->flags == 0 && dl->c == ISA_RZ && dl->imm > 0u && dl->imm < 32u && dr->kind == OP_SHF_R_I && dr->flags == 0 && dr->b == 32u - dl->imm) {
                op->kind = OP_SHF_L_I; op->b = dr->c; op->imm = dl->imm; op->c = dl->b; op->flags = 1; opt_refresh_scalar_reads(op); return; } } }
    if (op->kind == OP_LOP3_I && op->c == ISA_RZ && op->b < 255u && def_op[op->b] != NULL) {
        CodeOp *df = def_op[op->b];
        if (op->d == 0xC0u && op->imm == 0xFFFF0000u && df->kind == OP_F2FP_BF16_PACK) {
            if (df->b == ISA_RZ) opt_set_mov(op, ISA_RZ);
            else { op->kind = OP_F2FP_BF16_PACK; op->b = df->b; op->c = ISA_RZ; op->imm = 0u; op->d = 0u; op->flags = 0; op->pipe = PIPE_GEN; opt_refresh_scalar_reads(op); }
            return; }
        if (df->kind == OP_LOP3_I && df->c == ISA_RZ) opt_fold_1var_lop3(op, df);
    }
}
typedef struct OpGprSlot { uint32_t *reg; uint8_t width, is_wr; } OpGprSlot;
static size_t op_wide_gpr_operands(CodeOp *op, OpGprSlot o[6]) {
    uint8_t aw = (op->e == ISA_ATOMG_ADD_64_GPU || op->e == ISA_ATOMG_MAX_64_GPU) ? 2u : 1u;
    switch (op->kind) {
    case OP_LDC: o[0] = (OpGprSlot){&op->a, op->c > 32u ? 2u : 1u, 1u}; if (op->d < 255u) { o[1] = (OpGprSlot){&op->d, 1u, 0u}; return 2u; } return 1u;
    case OP_IADD64: o[0] = (OpGprSlot){&op->a, 2u, 1u}; o[1] = (OpGprSlot){&op->b, 2u, 0u}; o[2] = (OpGprSlot){&op->c, 2u, 0u}; return 3u;
    case OP_IMAD_WIDE_I: o[0] = (OpGprSlot){&op->a, 2u, 1u}; o[1] = (OpGprSlot){&op->b, 1u, 0u}; o[2] = (OpGprSlot){&op->c, 2u, 0u}; return 3u;
    case OP_IMAD_WIDE_R: o[0] = (OpGprSlot){&op->a, 2u, 1u}; o[1] = (OpGprSlot){&op->b, 1u, 0u}; o[2] = (OpGprSlot){&op->c, 1u, 0u}; o[3] = (OpGprSlot){&op->d, 2u, 0u}; return 4u;
    case OP_LDG: o[0] = (OpGprSlot){&op->a, op->d == ISA_LDG_W_128 ? 4u : (op->d == ISA_LDG_W_64 ? 2u : 1u), 1u}; o[1] = (OpGprSlot){&op->b, 2u, 0u}; return 2u;
    case OP_LDG256: o[0] = (OpGprSlot){&op->a, 4u, 1u}; o[1] = (OpGprSlot){&op->b, 4u, 1u}; o[2] = (OpGprSlot){&op->c, 2u, 0u}; return 3u;
    case OP_STG: o[0] = (OpGprSlot){&op->a, 2u, 0u}; o[1] = (OpGprSlot){&op->b, op->d == ISA_STG_W_128 ? 4u : (op->d == ISA_STG_W_64 ? 2u : 1u), 0u}; return 2u;
    case OP_STG256: o[0] = (OpGprSlot){&op->a, 2u, 0u}; o[1] = (OpGprSlot){&op->b, 4u, 0u}; o[2] = (OpGprSlot){&op->c, 4u, 0u}; return 3u;
    case OP_LDS_W: o[0] = (OpGprSlot){&op->a, (op->d & 0xF00u) == 0xC00u ? 4u : ((op->d & 0xF00u) == 0xA00u ? 2u : 1u), 1u}; o[1] = (OpGprSlot){&op->b, 1u, 0u}; return 2u;
    case OP_STS: o[0] = (OpGprSlot){&op->a, 1u, 0u}; o[1] = (OpGprSlot){&op->b, op->flags == 2 ? 4u : (op->flags == 1 ? 2u : 1u), 0u}; return 2u;
    case OP_LDSM_X4: case OP_LDSM_X2: o[0] = (OpGprSlot){&op->a, op->kind == OP_LDSM_X4 ? 4u : 2u, 1u}; o[1] = (OpGprSlot){&op->b, 1u, 0u}; return 2u;
    case OP_HMMA: case OP_QMMA_SF: case OP_OMMA_SF:
        o[0] = (OpGprSlot){&op->a, 4u, 1u}; o[1] = (OpGprSlot){&op->b, 4u, 0u}; o[2] = (OpGprSlot){&op->c, 2u, 0u}; o[3] = (OpGprSlot){&op->d, 4u, 0u};
        if (op->kind == OP_HMMA) return 4u;
        o[4] = (OpGprSlot){&op->e, 1u, 0u}; o[5] = (OpGprSlot){&op->f, 1u, 0u}; return 6u;
    case OP_LDGSTS128: case OP_LDGSTS32: o[0] = (OpGprSlot){&op->a, 1u, 0u}; o[1] = (OpGprSlot){&op->b, 2u, 0u}; return 2u;
    case OP_LD_GEN32: o[0] = (OpGprSlot){&op->a, 1u, 1u}; o[1] = (OpGprSlot){&op->b, 2u, 0u}; return 2u;
    case OP_ATOMG_U32: o[0] = (OpGprSlot){&op->a, aw, 1u}; o[1] = (OpGprSlot){&op->b, 2u, 0u}; o[2] = (OpGprSlot){&op->c, aw, 0u}; return 3u;
    case OP_ATOMG_FP: o[0] = (OpGprSlot){&op->a, 1u, 1u}; o[1] = (OpGprSlot){&op->b, 2u, 0u}; o[2] = (OpGprSlot){&op->c, 1u, 0u}; return 3u;
    case OP_REDG_FP: o[0] = (OpGprSlot){&op->a, 2u, 0u}; o[1] = (OpGprSlot){&op->b, 1u, 0u}; return 2u;
    case OP_ATOMG_CAS_U64: o[0] = (OpGprSlot){&op->a, 2u, 1u}; o[1] = (OpGprSlot){&op->b, 2u, 0u}; o[2] = (OpGprSlot){&op->c, 2u, 0u}; o[3] = (OpGprSlot){&op->d, 2u, 0u}; return 4u;
    default: return 0u;
    }
}
static size_t op_gpr_operands(CodeOp *op, OpGprSlot o[6]) {
    size_t n = op_wide_gpr_operands(op, o), sn = 0u; int slow = 0; if (n > 0u) return n;
    if (!rset_empty(&op->writes)) o[n++] = (OpGprSlot){&op->a, 1u, 1u};
    uint32_t *sl = opt_scalar_slots(op, &sn, &slow); for (size_t k = 0u; k < sn && n < 6u; ++k) o[n++] = (OpGprSlot){&sl[k], 1u, 0u};
    return n; }
static void opt_refresh_slots_rw(CodeOp *op, const OpGprSlot *sl, size_t n) {
    if (n == 0u) return;
    rset_clear(&op->reads); rset_clear(&op->writes); rset_clear(&op->mem_addr_reads);
    for (size_t k = 0u; k < n; ++k) if (*sl[k].reg < 255u) for (uint8_t w = 0u; w < sl[k].width; ++w) rset_add(sl[k].is_wr ? &op->writes : &op->reads, *sl[k].reg + w);
    if (op_mem_space(op) != 0u || op->kind == OP_LDC) op->mem_addr_reads = op->reads; }
static int unit_in_rset(const RegSet *s, uint32_t u, uint8_t tw) { for (uint8_t w = 0u; w < tw; ++w) if (rset_has(s, u + w)) return 1; return 0; }
static uint32_t opt_wide_mov_src(const OpGprSlot *sl, CodeOp *const def_op[256], const uint8_t wide_eq[256]) {
    uint32_t r0 = *sl->reg, w = sl->width;
    if (sl->is_wr || (w != 2u && w != 4u) || r0 + w > 255u) return 255u;
    if (w == 2u && wide_eq[r0] < 254u && (wide_eq[r0] & 1u) == 0u) return wide_eq[r0];
    if (def_op[r0] == NULL || def_op[r0]->kind != OP_MOV_R) return 255u;
    uint32_t s0 = def_op[r0]->b; if (s0 + w > 255u || (s0 & (w - 1u)) != 0u) return 255u;
    for (uint32_t u = 1u; u < w; ++u) if (def_op[r0 + u] == NULL || def_op[r0 + u]->kind != OP_MOV_R || def_op[r0 + u]->b != s0 + u) return 255u;
    return s0; }
static void opt_refresh_wide_rw(CodeOp *op) { OpGprSlot sl[6]; opt_refresh_slots_rw(op, sl, op_wide_gpr_operands(op, sl)); }
static void opt_wide_peephole(CodeOp *op, const RegSet *wr_after, const RegSet *rd_after, CodeOp *const def_op[256], CodeOp *const wide_def[256], const uint32_t use_cnt[256], const uint32_t tot_reads[256], const uint8_t mov_imm_eq[256], const uint8_t wide_base[256], const int32_t wide_disp[256], const uint8_t wide_eq[256], const uint32_t kz[256], int mode) {
    OpGprSlot wsl[6]; size_t wn = op_wide_gpr_operands(op, wsl);
    if (wn == 0u) return;
    int chg = 0, need_st = op->var_lat || op->pipe == PIPE_MMA || op_mem_space(op) != 0u;
    if (op->pred == ISA_PT && op->kind == OP_LDC && op->d < 255u) {
        uint32_t ci = 0u, ar = 0u, ai = 0u, am = op->c == 64u ? 7u : 3u;
        if (opt_try_const_reg(op->d, def_op, &ci) && (ci & am) == 0u && op->b + ci <= 0x7FFCu) { op->b += ci; op->d = ISA_RZ; chg = 1; }
        else if (def_op[op->d] && def_op[op->d]->kind == OP_MOV_R && (def_op[op->d]->b == ISA_RZ || (!rset_has(wr_after, def_op[op->d]->b) && !rset_has(&op->writes, def_op[op->d]->b)))) { op->d = def_op[op->d]->b; chg = 1; }
        else if (mov_imm_eq[op->d] < 255u && !rset_has(wr_after, mov_imm_eq[op->d]) && !rset_has(&op->writes, mov_imm_eq[op->d])) { op->d = mov_imm_eq[op->d]; chg = 1; }
        else if (opt_as_uadd_i(def_op[op->d], kz, &ar, &ai) && (ai & am) == 0u && op->b + ai <= 0x7FFCu && (ar == ISA_RZ || (!rset_has(wr_after, ar) && !rset_has(&op->writes, ar)))) { op->d = ar; op->b += ai; chg = 1; }
        wn = op_wide_gpr_operands(op, wsl); }
    if (op->pred == ISA_PT && op->kind == OP_IADD64 && op->flags == 0 && op->b < 254u && op->c < 254u) {
        if (reg_kz(kz, op->c + 1u) == ~0u) { uint32_t lb = op->b; op->kind = OP_IMAD_WIDE_I; op->b = op->c; op->imm = 1u; op->c = lb; chg = 1; wn = op_wide_gpr_operands(op, wsl); }
        else if (reg_kz(kz, op->b + 1u) == ~0u) { op->kind = OP_IMAD_WIDE_I; op->imm = 1u; chg = 1; wn = op_wide_gpr_operands(op, wsl); }
        else if (op->b != op->c) for (int s = 0; s < 2; ++s) {
            uint32_t rw = s ? op->c : op->b, ro = s ? op->b : op->c; CodeOp *wk = wide_def[rw];
            if (wk == NULL || tot_reads[rw] != 1u || tot_reads[rw + 1u] != 1u) continue;
            if (wk->kind == OP_IMAD_WIDE_I && wk->c == ISA_RZ) { op->kind = OP_IMAD_WIDE_I; op->b = wk->b; op->imm = wk->imm; op->c = ro; chg = 1; wn = op_wide_gpr_operands(op, wsl); break; }
            if (wk->kind == OP_IMAD_WIDE_R && wk->d == ISA_RZ) { op->kind = OP_IMAD_WIDE_R; op->b = wk->b; op->c = wk->c; op->d = ro; chg = 1; wn = op_wide_gpr_operands(op, wsl); break; } } }
    if (op->pred == ISA_PT) {
        for (size_t k = 0u; k < wn; ++k) {
            uint32_t r = *wsl[k].reg;
            if (wsl[k].is_wr || wsl[k].width != 1u || r >= 255u) continue;
            int is_iw = op->kind == OP_IMAD_WIDE_I || op->kind == OP_IMAD_WIDE_R;
            if (def_op[r] && def_op[r]->kind == OP_MOV_I && def_op[r]->imm == 0u && (is_iw || (op->kind == OP_ATOMG_U32 && k == 2u))) { *wsl[k].reg = ISA_RZ; chg = 1; }
            else if (def_op[r] && def_op[r]->kind == OP_MOV_R && (is_iw || (def_op[r]->b < 255u && !rset_has(wr_after, def_op[r]->b) && !rset_has(&op->writes, def_op[r]->b)))) { *wsl[k].reg = def_op[r]->b; chg = 1; }
            else if (mov_imm_eq[r] < 255u && (is_iw || (!rset_has(wr_after, mov_imm_eq[r]) && !rset_has(&op->writes, mov_imm_eq[r])))) { *wsl[k].reg = mov_imm_eq[r]; chg = 1; } }
    }
    if (op->pred == ISA_PT && (op->kind == OP_IMAD_WIDE_I || op->kind == OP_IMAD_WIDE_R)) {
        uint32_t c_imm = 0u;
        if (op->kind == OP_IMAD_WIDE_R && (opt_try_const_reg(op->c, def_op, &c_imm) || opt_try_const_reg(op->b, def_op, &c_imm))) {
            if (!opt_try_const_reg(op->c, def_op, &c_imm)) op->b = op->c;
            op->kind = OP_IMAD_WIDE_I; op->imm = c_imm; op->c = op->d; chg = 1; wn = op_wide_gpr_operands(op, wsl); }
        if (op->kind == OP_IMAD_WIDE_I && op->c < 254u && wide_base[op->c] < 254u && opt_try_const_reg(op->b, def_op, &c_imm) && c_imm > 0u) {
            uint32_t wb = wide_base[op->c]; uint64_t prod = (uint64_t)c_imm * (uint64_t)op->imm; int64_t nimm = prod <= 0x17FFFFFFFull ? (int64_t)prod + (int64_t)wide_disp[op->c] : -1ll;
            if ((mode >= 1 || rset_has(rd_after, wb)) && nimm >= 0ll && nimm <= 0xFFFFFFFFll && (c_imm == 1u || ((uint64_t)nimm % c_imm) == 0u) && !rset_has(&op->writes, wb) && !rset_has(&op->writes, wb + 1u)) {
                op->c = wb; op->imm = (uint32_t)((uint64_t)nimm / c_imm); if (op->imm == 0u) op->b = ISA_RZ; chg = 1; wn = op_wide_gpr_operands(op, wsl); } }
        if (op->kind == OP_IMAD_WIDE_I && op->b < 255u && def_op[op->b] && (use_cnt[op->b] <= 1u || (mode >= 1 && rset_has(rd_after, def_op[op->b]->b)))) {
            CodeOp *df = def_op[op->b];
            if (df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm > 0u && df->imm < 32u && ((uint64_t)op->imm << df->imm) <= 0xFFFFFFFFull && (reg_kz(kz, df->b) >> (32u - df->imm)) == ((1u << df->imm) - 1u)) { op->b = df->b; op->imm <<= df->imm; chg = 1; }
            else if (df->kind == OP_IMAD_I && df->c == ISA_RZ && (uint64_t)(~reg_kz(kz, df->b)) * (uint64_t)df->imm <= 0xFFFFFFFFull && (uint64_t)df->imm * (uint64_t)op->imm <= 0xFFFFFFFFull) { op->b = df->b; op->imm *= df->imm; chg = 1; } } }
    for (size_t k = 0u; k < wn; ++k) {
        uint32_t eq = opt_wide_mov_src(&wsl[k], def_op, wide_eq), w = wsl[k].width;
        int wr_ok = eq < 255u && (!unit_in_rset(&op->writes, eq, (uint8_t)w) || (op->pipe == PIPE_MMA && k == 3u && eq == op->a));
        if (wr_ok && (!need_st || !unit_in_rset(wr_after, eq, (uint8_t)w))) { *wsl[k].reg = eq; chg = 1; } }
    if (op->kind == OP_LDG || op->kind == OP_STG || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32 || op->kind == OP_ATOMG_CAS_U64) {
        uint32_t *rp = op->kind == OP_STG ? &op->a : &op->b;
        if (*rp < 254u && wide_base[*rp] < 254u) {
            uint32_t wb = wide_base[*rp]; int64_t noff = (int64_t)op->offset + (int64_t)wide_disp[*rp], lim = op_disp_lim(op->kind);
            if (noff >= -lim && noff < lim && !rset_has(wr_after, wb) && !rset_has(wr_after, wb + 1u) && !rset_has(&op->writes, wb) && !rset_has(&op->writes, wb + 1u)) { *rp = wb; op->offset = (int32_t)noff; chg = 1; } } }
        if (chg) opt_refresh_wide_rw(op); }
static uint32_t opt_bound_kz(uint64_t mv, uint32_t nz) {
    if (mv == 0ull) return ~0u;
    uint32_t lo = nz == 0u ? ~0u : ((nz & (0u - nz)) - 1u);
    if (mv > 0xFFFFFFFFull) return lo;
    uint32_t ldz = (uint32_t)__builtin_clzll(mv) - 32u;
    return lo | (ldz == 0u ? 0u : (~0u << (32u - ldz))); }
static uint32_t opt_op_kz(const CodeOp *op, const uint32_t kz[256], uint32_t blk_threads) {
    uint32_t kb = reg_kz(kz, op->b), kc0 = reg_kz(kz, op->c);
    switch (op->kind) {
    case OP_MOV_I: return ~op->imm;
    case OP_MOV_R: return kb;
    case OP_S2R:
        if (op->b == ISA_SR_LANEID) return ~0x1Fu;
        if (op->b == ISA_SR_TID_X && blk_threads > 0u && blk_threads <= 1024u) { uint32_t m = 0u; while ((1u << m) < blk_threads) m++; return m == 0u ? ~0u : (~0u << m); }
        return 0u;
    case OP_IADD3_R: return op->flags == 0 ? opt_bound_kz((uint64_t)(~kb) + (uint64_t)(~kc0) + (uint64_t)(~reg_kz(kz, op->d)), (~kb) | (~kc0) | (~reg_kz(kz, op->d))) : 0u;
    case OP_IADD3_I: return op->flags == 0 ? opt_bound_kz((uint64_t)(~kb) + (uint64_t)op->imm + (uint64_t)(~kc0), (~kb) | op->imm | (~kc0)) : 0u;
    case OP_SHF_L_I:
        if (op->imm >= 32u) return 0u;
        return op->flags != 0 ? (op->imm == 0u ? kc0 : ((kc0 << op->imm) | (kb >> (32u - op->imm)))) : (op->imm == 0u ? kb : ((kb << op->imm) | ((1u << op->imm) - 1u)));
    case OP_SHF_R_I:
        if (op->b >= 32u) return 0u;
        return (op->flags == 0 || (kc0 & 0x80000000u) != 0u) ? (op->b == 0u ? kc0 : ((kc0 >> op->b) | (~0u << (32u - op->b)))) : (kc0 >> op->b);
    case OP_IMAD_I: {
        uint32_t nb = ~kb, pl = (nb != 0u && op->imm != 0u) ? (uint32_t)((uint64_t)(nb & (0u - nb)) * (uint64_t)(op->imm & (0u - op->imm))) : 0u;
        return opt_bound_kz((uint64_t)nb * (uint64_t)op->imm + (uint64_t)(~kc0), pl | (~kc0)); }
    case OP_LOP3_I: case OP_LOP3_R: {
        uint32_t k1 = op->kind == OP_LOP3_I ? ~op->imm : kc0, k2 = op->kind == OP_LOP3_I ? kc0 : reg_kz(kz, op->d), lut = op->kind == OP_LOP3_I ? op->d : op->e, p1 = 0u;
        for (uint32_t m = 0u; m < 8u; ++m) if ((lut >> m) & 1u) p1 |= ((m & 4u) ? ~kb : ~0u) & ((m & 2u) ? ~k1 : ~0u) & ((m & 1u) ? ~k2 : ~0u);
        return ~p1; }
    case OP_SEL_I: return kb & ~op->imm;
    case OP_SEL_R: return kb & kc0;
    case OP_POPC: return ~0x3Fu;
    case OP_LDG: return op->d == ISA_LDG_W_U8 ? ~0xFFu : (op->d == ISA_LDG_W_U16 ? ~0xFFFFu : 0u);
    case OP_LDS_W: return (op->d & 0xF00u) == 0u ? ~0xFFu : 0u;
    case OP_F2FP_BF16_PACK: return (op->b == ISA_RZ ? 0xFFFF0000u : 0u) | (op->c == ISA_RZ ? 0x0000FFFFu : 0u);
    case OP_PRMT_I: {
        uint32_t m = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) { uint32_t s = (op->imm >> (j * 4u)) & 0xFu; if ((s & 8u) == 0u) m |= ((s < 4u ? (kb >> (s * 8u)) : (kc0 >> ((s - 4u) * 8u))) & 0xFFu) << (j * 8u); }
        return m; }
    default: return 0u; } }
static void opt_apply_kz(CodeOp *op, const uint32_t kz[256], CodeOp *const def_op[256], const uint32_t use_cnt[256], uint32_t blk_threads) {
    uint32_t kb = reg_kz(kz, op->b), kc0 = reg_kz(kz, op->c);
    if (op->kind == OP_SHF_L_I && op->flags == 0 && op->c == ISA_RZ && op->imm < 32u && (kb | (op->imm == 0u ? 0u : (~0u << (32u - op->imm)))) == ~0u) { opt_set_mov(op, ISA_RZ); return; }
    if (op->kind == OP_SHF_R_I && op->b < 32u && (kc0 | (op->b == 0u ? 0u : ((1u << op->b) - 1u))) == ~0u) { opt_set_mov(op, ISA_RZ); return; }
    if (op->kind == OP_LOP3_I && op->c == ISA_RZ) {
        if (op->d == 0xC0u && (op->imm & ~kb) == 0u) { opt_set_mov(op, ISA_RZ); return; }
        if (op->d == 0xC0u && (op->imm | kb) == ~0u) { opt_set_mov(op, op->b); return; }
        if ((op->d == 0xFCu || op->d == 0x3Cu) && (op->imm & ~kb) == 0u && op->imm == 0u) { opt_set_mov(op, op->b); return; } }
    if (op->kind == OP_LOP3_R && op->d == ISA_RZ && (op->e == 0xFCu || op->e == 0x3Cu) && (kb | kc0) == ~0u) {
        uint32_t rs[2] = { op->b, op->c };
        for (int s = 0; s < 2; ++s) {
            uint32_t rx = rs[s], ro = rs[1 - s]; CodeOp *df = rx < 255u ? def_op[rx] : NULL;
            if (df == NULL || use_cnt[rx] > 1u) continue;
            if (df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm < 32u) { op->kind = OP_IMAD_I; op->b = df->b; op->imm = 1u << df->imm; op->c = ro; op->flags = 0; op->pipe = PIPE_GEN; opt_refresh_scalar_reads(op); return; }
            if (df->kind == OP_IMAD_I && df->c == ISA_RZ) { op->kind = OP_IMAD_I; op->b = df->b; op->imm = df->imm; op->c = ro; op->flags = 0; op->pipe = PIPE_GEN; opt_refresh_scalar_reads(op); return; } } }
    if (!op->var_lat && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && op->pwrites == 0u && op->uwrites == 0u &&
        op->kind != OP_MOV_I && is_single_gpr_wr(op) && opt_op_kz(op, kz, blk_threads) == ~0u)
        opt_set_mov(op, ISA_RZ); }
static void opt_rewrite_pred_alias(CodeOp *op, const int8_t p_src[8], const uint8_t p_inv[8], const uint32_t p_ver[8], const uint32_t p_alias_ver[8]) {
    if (op->pred < 7u && op->kind != OP_LDGSTS128 && op->kind != OP_LDGSTS32 && op->preads == (uint8_t)(1u << op->pred) &&
        p_src[op->pred] >= 0 && p_ver[(uint32_t)p_src[op->pred]] == p_alias_ver[op->pred]) {
        uint32_t oq = op->pred, np = (uint32_t)p_src[oq]; op->pred = np; op->pred_neg ^= p_inv[oq]; op->preads = (uint8_t)(1u << np); return; }
    if (op->pred != ISA_PT) return;
    uint32_t *ps = op->kind == OP_SEL_I ? &op->c : (op->kind == OP_SEL_R ? &op->d :
                   (op->kind == OP_VOTE_ANY ? &op->b : ((op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32) ? &op->d : NULL)));
    if (ps == NULL || *ps >= 7u || p_src[*ps] < 0 || p_ver[(uint32_t)p_src[*ps]] != p_alias_ver[*ps]) return;
    uint32_t oq = *ps, np = (uint32_t)p_src[oq];
    if ((op->kind == OP_VOTE_ANY || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32) && p_inv[oq] != 0u) return;
    *ps = np; if (op->kind == OP_SEL_I || op->kind == OP_SEL_R) op->flags ^= p_inv[oq];
    op->preads = (uint8_t)(1u << np); }
static int opt_is_setp_op(const CodeOp *op) { return op->pred == ISA_PT && op->a < 7u && (op->kind == OP_ISETP_I || op->kind == OP_ISETP_R || op->kind == OP_FSETP_I || op->kind == OP_FSETP_R); }
static int opt_setp_match(const CodeOp *x, const CodeOp *y, uint8_t *out_inv) {
    if (x->kind != y->kind || x->flags != y->flags) return 0;
    if (x->kind == OP_ISETP_I) {
        if (x->b != y->b || x->imm != y->imm || x->c < 1u || x->c > 6u || (x->c != y->c && (x->c ^ 7u) != y->c)) return 0;
        *out_inv = (uint8_t)(x->c != y->c); return 1; }
    if (x->kind == OP_FSETP_I) {
        if (x->b != y->b || isa_f32_bits(x->fval) != isa_f32_bits(y->fval) || x->c < 1u || x->c > 14u || (x->c != y->c && (x->c ^ 15u) != y->c)) return 0;
        *out_inv = (uint8_t)(x->c != y->c); return 1; }
    uint32_t cmp = (x->b == y->b && x->c == y->c) ? x->d : ((x->b == y->c && x->c == y->b) ? commute_cmp_code(x->d) : 0u), inv_m = x->kind == OP_ISETP_R ? 7u : 15u;
    if (cmp < 1u || cmp > (x->kind == OP_ISETP_R ? 6u : 14u) || (cmp != y->d && (cmp ^ inv_m) != y->d)) return 0;
    *out_inv = (uint8_t)(cmp != y->d); return 1; }
static int opt_clear_nop_mov(CodeOp *op) { op->kind = OP_MOV_R; op->a = op->b = ISA_RZ; op->flags = 0; op->preads = op->pwrites = 0u; rset_clear(&op->reads); rset_clear(&op->writes); return 2; }
static int opt_try_pred_cse(CodeOp *op, CodeOp *const pdef[7], const uint8_t r_bool_p[256], const uint8_t r_bool_inv[256], const uint32_t r_bool_nz[256], const uint32_t r_bool_ver[256], const uint32_t p_ver[8], const uint8_t r_bhas[256], const CodeOp r_bsetp[256], uint32_t *out_sp, uint8_t *out_inv) {
    uint8_t inv = 0u;
    if (op->pred == ISA_PT && op->forced_wait == 0u && op->kind == OP_ISETP_I && op->c >= 1u && op->c <= 6u && op->b < 255u && r_bool_p[op->b] < 7u) {
        int c0 = opt_eval_icmp(0u, op->imm, op->c, op->flags != 0), c1 = opt_eval_icmp(r_bool_nz[op->b], op->imm, op->c, op->flags != 0);
        if (c0 == c1) opt_set_const_isetp(op, c0);
        else {
            uint32_t sp = r_bool_p[op->b]; inv = (uint8_t)(r_bool_inv[op->b] ^ (c0 ? 1u : 0u));
            if (p_ver[sp] == r_bool_ver[op->b]) {
                if (sp == op->a && inv == 0u) return opt_clear_nop_mov(op);
                if (sp != op->a) { *out_sp = sp; *out_inv = inv; return 1; } }
            if (r_bhas[op->b]) {
                uint32_t pd = op->a; *op = r_bsetp[op->b]; op->a = pd; op->pwrites = (uint8_t)(1u << pd);
                if (inv) { if (op->kind == OP_ISETP_I) op->c ^= 7u; else op->d ^= 7u; } } } }
    if (!opt_is_setp_op(op)) return 0;
    if (pdef[op->a] != NULL && opt_setp_match(op, pdef[op->a], &inv) && inv == 0u) return opt_clear_nop_mov(op);
    for (uint32_t sp = 0u; sp < 7u; ++sp) if (sp != op->a && pdef[sp] != NULL && opt_setp_match(op, pdef[sp], &inv)) { *out_sp = sp; *out_inv = inv; return 1; }
    return 0; }
typedef struct EntryDom { CodeOp *def[256], *wdef[256]; uint32_t kz[256]; int32_t wdisp[256]; uint8_t wbase[256]; } EntryDom;
static void opt_canon_wide_idx(uint32_t r, uint32_t sc, CodeOp *const def_op[256], const uint32_t kz[256], uint32_t *out_r, uint64_t *out_sc, int64_t *out_off) {
    uint32_t ar = r, ai = 0u, br = 0u, bi = 0u; uint64_t nsc = sc; *out_off = 0ll; CodeOp *d0 = r < 255u ? def_op[r] : NULL;
    if (d0 != NULL && d0->kind == OP_IADD3_I && d0->flags == 0 && d0->c == d0->b && (nsc << 1u) <= 0xFFFFFFFFull && 2ull * (uint64_t)(~reg_kz(kz, d0->b)) + (uint64_t)d0->imm <= 0xFFFFFFFFull) { *out_r = d0->b; *out_sc = nsc << 1u; *out_off = (int64_t)d0->imm * (int64_t)sc; return; }
    if (r < 255u && opt_as_uadd_i(d0, kz, &ar, &ai) && (uint64_t)(~reg_kz(kz, ar)) + (uint64_t)ai <= 0xFFFFFFFFull) *out_off = (int64_t)ai * (int64_t)sc; else ar = r;
    CodeOp *df = ar < 255u ? def_op[ar] : NULL;
    if (df != NULL && df->kind == OP_SHF_L_I && df->flags == 0 && df->c == ISA_RZ && df->imm > 0u && df->imm < 32u && (nsc << df->imm) <= 0xFFFFFFFFull && (reg_kz(kz, df->b) >> (32u - df->imm)) == ((1u << df->imm) - 1u)) { ar = df->b; nsc <<= df->imm; }
    else if (df != NULL && df->kind == OP_IMAD_I && df->c == ISA_RZ && (uint64_t)(~reg_kz(kz, df->b)) * (uint64_t)df->imm <= 0xFFFFFFFFull && (uint64_t)df->imm * nsc <= 0xFFFFFFFFull) { ar = df->b; nsc *= df->imm; }
    if (*out_off == 0ll && ar < 255u && opt_as_uadd_i(def_op[ar], kz, &br, &bi) && (uint64_t)(~reg_kz(kz, br)) + (uint64_t)bi <= 0xFFFFFFFFull && nsc <= 0x7FFFFFull && (uint64_t)bi * nsc <= 0x7FFFFFull) { ar = br; *out_off = (int64_t)((uint64_t)bi * nsc); }
    *out_r = ar; *out_sc = nsc; }
typedef struct WideUrDef { uint8_t ur; uint32_t idx; uint64_t sc; int64_t off; } WideUrDef;
static void opt_match_wide_ur(const CodeOp *op, CodeOp *const def_op[256], const uint32_t kz[256], const uint8_t ur_of[256], const WideUrDef wur[128], const uint8_t wide_base[256], const int32_t wide_disp[256], int is_w64, int allow_self, int *new_weq, int *new_wb, int32_t *new_wd) {
    if (op->kind != OP_IMAD_WIDE_I || op->c >= 254u || (op->c & 1u) != 0u || op->c == op->a) { return; }
    uint8_t cu = ur_of[op->c]; if (cu >= 62u || (cu & 1u) != 0u || ur_of[op->c + 1u] != cu + 1u) { return; }
    uint32_t ar = 0u; uint64_t asc = 0u; int64_t aoff = 0ll; opt_canon_wide_idx(op->b, op->imm, def_op, kz, &ar, &asc, &aoff);
    for (uint32_t m = 0u; m < 127u; ++m) {
        uint32_t k = m << 1u; if ((!allow_self && k == op->a) || wur[m].ur != cu || wur[m].idx != ar || wur[m].sc != asc) { continue; }
        if (aoff == wur[m].off && is_w64 && k != op->a) { *new_weq = (int)k; return; }
        if (*new_wb < 0) {
            uint32_t tb = wide_base[k] < 254u ? wide_base[k] : k;
            int64_t td = (wide_base[k] < 254u ? (int64_t)wide_disp[k] : 0ll) + (aoff - wur[m].off);
            if ((allow_self || tb != op->a) && td >= -0x400000ll && td <= 0x400000ll) { *new_wb = (int)tb; *new_wd = (int32_t)td; return; } } } }
static int opt_wide_cse_eq(const CodeOp *x, const CodeOp *y) {
    if (x->kind != y->kind || x->flags != y->flags || x->imm != y->imm) return 0;
    return (x->b == y->b && x->c == y->c && x->d == y->d) || (x->kind == OP_IMAD_WIDE_R ? (x->d == y->d && x->b == y->c && x->c == y->b) : (x->kind == OP_IADD64 && x->flags == 0 && x->b == y->c && x->c == y->b)); }
static void opt_match_wide_disp(const CodeOp *op, CodeOp *const def_op[256], const uint32_t kz[256], CodeOp *const wide_def[256], const uint8_t wide_base[256], const int32_t wide_disp[256], int mode, int allow_self, int *out_wb, int32_t *out_wd) {
    uint32_t cidx = 0u, ar = 0u; uint64_t asc = 0u; int64_t aoff = 0ll;
    if ((op->kind == OP_IMAD_WIDE_R || (op->kind == OP_IADD64 && op->flags == 0)) && mode >= 1) {
        int is_r = op->kind == OP_IMAD_WIDE_R;
        for (int s = 0; s < (is_r ? 1 : 2); ++s) {
            uint32_t acc = is_r ? op->d : (s ? op->b : op->c), stp = s ? op->c : op->b;
            if (acc >= 254u || (acc & 1u) != 0u || acc == op->a || (!is_r && (stp >= 254u || (stp & 1u) != 0u || stp == op->a))) continue;
            uint32_t cb = wide_base[acc] < 254u ? wide_base[acc] : acc; int64_t cd = wide_base[acc] < 254u ? (int64_t)wide_disp[acc] : 0ll;
            for (uint32_t k = 0u; k < 254u; k += 2u) {
                CodeOp *wk = wide_def[k];
                if ((!allow_self && k == op->a) || wk == NULL || wk->kind != op->kind || wk->flags != op->flags) continue;
                if (is_r && !((wk->b == op->b && wk->c == op->c) || (wk->b == op->c && wk->c == op->b))) continue;
                if (!is_r && wk->b != stp && wk->c != stp) continue;
                uint32_t wacc = is_r ? wk->d : (wk->b == stp ? wk->c : wk->b);
                if (wacc >= 254u || (wacc & 1u) != 0u || (wide_base[wacc] < 254u ? wide_base[wacc] : wacc) != cb) continue;
                uint32_t tb = wide_base[k] < 254u ? wide_base[k] : k;
                int64_t td = (wide_base[k] < 254u ? (int64_t)wide_disp[k] : 0ll) + cd - (wide_base[wacc] < 254u ? (int64_t)wide_disp[wacc] : 0ll);
                if ((allow_self || tb != op->a) && td >= -0x400000ll && td <= 0x400000ll) { *out_wb = (int)tb; *out_wd = (int32_t)td; return; } } }
        return; }
    if (op->kind != OP_IMAD_WIDE_I || op->c >= 254u || (op->c & 1u) != 0u || (op->c == op->a && !allow_self)) return;
    uint32_t cb = op->c == op->a ? op->a : (wide_base[op->c] < 254u ? wide_base[op->c] : op->c);
    int64_t cd = op->c != op->a && wide_base[op->c] < 254u ? (int64_t)wide_disp[op->c] : 0ll;
    if (opt_try_const_reg(op->b, def_op, &cidx) && (uint64_t)cidx * (uint64_t)op->imm <= 0x7FFFFFull) {
        int64_t wd = cd + (int64_t)((uint64_t)cidx * (uint64_t)op->imm);
        if ((allow_self || cb != op->a) && wd >= -0x400000ll && wd <= 0x7FFFFFll) { *out_wb = (int)cb; *out_wd = (int32_t)wd; }
        return; }
    if (mode < 1 || op->c == op->a) return;
    opt_canon_wide_idx(op->b, op->imm, def_op, kz, &ar, &asc, &aoff);
    for (uint32_t k = 0u; k < 254u; k += 2u) {
        CodeOp *wk = wide_def[k]; uint32_t kr = 0u; uint64_t ksc = 0u; int64_t koff = 0ll;
        if ((!allow_self && k == op->a) || wk == NULL || wk->kind != OP_IMAD_WIDE_I || wk->c >= 254u || (wk->c & 1u) != 0u) continue;
        uint32_t kb0 = wide_base[wk->c] < 254u ? wide_base[wk->c] : wk->c;
        int64_t kd0 = wide_base[wk->c] < 254u ? (int64_t)wide_disp[wk->c] : 0ll;
        if (kb0 != cb) continue;
        opt_canon_wide_idx(wk->b, wk->imm, def_op, kz, &kr, &ksc, &koff);
        if (kr != ar || ksc != asc) continue;
        uint32_t tb = wide_base[k] < 254u ? wide_base[k] : k;
        int64_t td = (wide_base[k] < 254u ? (int64_t)wide_disp[k] : 0ll) + (cd - kd0) + (aoff - koff);
        if ((allow_self || tb != op->a) && td >= -0x400000ll && td <= 0x400000ll) { *out_wb = (int)tb; *out_wd = (int32_t)td; return; } }
}
static int opt_try_fold_inplace_wide(CodeOp **blk, size_t idx, size_t n, const RegSet *lout, int32_t td) {
    uint32_t a = blk[idx]->a; size_t end = n; int killed = 0;
    for (size_t j = idx + 1u; j < n; ++j) {
        CodeOp *u = blk[j];
        int rd = rset_has(&u->reads, a) || rset_has(&u->reads, a + 1u), wr = rset_has(&u->writes, a) || rset_has(&u->writes, a + 1u);
        if (!rd && !wr) continue;
        if (rd) {
            if (u->kind != OP_LDG && u->kind != OP_STG && u->kind != OP_LDGSTS128 && u->kind != OP_LDGSTS32 && u->kind != OP_ATOMG_CAS_U64) return 0;
            uint32_t ar = u->kind == OP_STG ? u->a : u->b, sw = u->d == ISA_STG_W_128 ? 4u : (u->d == ISA_STG_W_64 ? 2u : 1u);
            int64_t noff = (int64_t)u->offset + (int64_t)td, lim = op_disp_lim(u->kind);
            if (ar != a || noff < -lim || noff >= lim) return 0;
            if (u->kind == OP_STG && a + 1u >= u->b && a < u->b + sw) return 0;
            if (u->kind == OP_ATOMG_CAS_U64 && ((a + 1u >= u->c && a <= u->c + 1u) || (a + 1u >= u->d && a <= u->d + 1u))) return 0;
            if ((u->kind == OP_LDGSTS128 || u->kind == OP_LDGSTS32) && (u->a == a || u->a == a + 1u)) return 0; }
        if (wr) {
            if (u->pred == ISA_PT && rset_has(&u->writes, a) && rset_has(&u->writes, a + 1u)) { killed = 1; end = rd ? (j + 1u) : j; break; }
            return 0; } }
    if (!killed && (rset_has(lout, a) || rset_has(lout, a + 1u))) return 0;
    for (size_t j = idx + 1u; j < end; ++j) if (rset_has(&blk[j]->reads, a)) blk[j]->offset = (int32_t)((int64_t)blk[j]->offset + (int64_t)td);
    opt_set_mov(blk[idx], a); return 1;
}
static void opt_seed_entry_dom(const EntryDom *ed, const RegSet *kin, const RegSet *bwr, const RegSet *lin, const RegSet *lout, int mode, CodeOp *def_op[256], CodeOp *wide_def[256], uint8_t wide_base[256], int32_t wide_disp[256], uint32_t def_uc[256], uint32_t kz[256], uint8_t can_cse[256]) {
    if (ed == NULL) return;
    for (uint32_t r = 0u; r < 255u; ++r) {
        if (rset_has(kin, r)) continue;
        kz[r] = ed->kz[r]; CodeOp *d = ed->def[r];
        if (d != NULL && rset_has(lin, r)) {
            int ok = 1;
            for (uint32_t q = 0u; ok && q < 255u; ++q) if (rset_has(&d->reads, q) && (rset_has(kin, q) || rset_has(bwr, q) || !(rset_has(lout, q) || (mode >= 2 && rset_has(lin, q))))) ok = 0;
            if (ok) { def_op[r] = d; def_uc[r] = 2u; can_cse[r] = (uint8_t)(!rset_has(bwr, r) && (rset_has(lout, r) || mode >= 2)); } }
        if ((r & 1u) != 0u || r >= 254u || rset_has(kin, r + 1u) || rset_has(bwr, r) || rset_has(bwr, r + 1u)) continue;
        CodeOp *w = ed->wdef[r];
        if (w != NULL && rset_has(lin, r) && rset_has(lin, r + 1u) && ((rset_has(lout, r) && rset_has(lout, r + 1u)) || mode >= 2)) {
            int ok = 1;
            for (uint32_t q = 0u; ok && q < 255u; ++q) if (rset_has(&w->reads, q) && (rset_has(kin, q) || rset_has(bwr, q) || !(rset_has(lout, q) || (mode >= 2 && rset_has(lin, q))))) ok = 0;
            if (ok) wide_def[r] = w; }
        uint8_t wb = ed->wbase[r];
        if (wb < 254u && rset_has(lin, r) && rset_has(lin, r + 1u) && rset_has(lin, wb) && rset_has(lin, wb + 1u) &&
            !rset_has(kin, wb) && !rset_has(kin, wb + 1u) && !rset_has(bwr, wb) && !rset_has(bwr, wb + 1u)) { wide_base[r] = wb; wide_disp[r] = ed->wdisp[r]; } }
}
static void opt_fold_ip_shf(CodeOp *op, CodeOp *const ip_shf[256], const uint32_t ip_mask[256]) {
    if (op->kind == OP_SHF_R_I && !op->flags && op->b < 32u && op->c < 255u && ip_shf[op->c] != NULL && ip_shf[op->c]->kind == OP_SHF_L_I && ip_shf[op->c]->flags == 0 && ip_shf[op->c]->c == ISA_RZ && ip_shf[op->c]->imm == op->b) {
        op->kind = OP_LOP3_I; op->imm = ip_mask[op->c] >> op->b; op->b = ip_shf[op->c]->b; op->c = ISA_RZ; op->d = 0xC0u; op->flags = 0; opt_refresh_scalar_reads(op);
    } else if (op->kind == OP_SHF_L_I && op->flags == 0 && op->c == ISA_RZ && op->imm < 32u && op->b < 255u && ip_shf[op->b] != NULL && ip_shf[op->b]->kind == OP_SHF_R_I && ip_shf[op->b]->flags == 0 && ip_shf[op->b]->b == op->imm) {
        op->kind = OP_LOP3_I; op->imm = ip_mask[op->b] << op->imm; op->b = ip_shf[op->b]->c; op->c = ISA_RZ; op->d = 0xC0u; opt_refresh_scalar_reads(op); } }
static void opt_update_ip_shf(const CodeOp *op, CodeOp *const def_op[256], CodeOp *ip_shf[256], uint32_t ip_mask[256]) {
    CodeOp *pre = NULL; uint32_t msk = 0u;
    if (op->pred == ISA_PT && op->kind == OP_LOP3_I && op->c == ISA_RZ && op->d == 0xC0u && op->a < 255u && op->b == op->a) {
        if (def_op[op->a] != NULL) { pre = def_op[op->a]; msk = op->imm; } else if (ip_shf[op->a] != NULL) { pre = ip_shf[op->a]; msk = ip_mask[op->a] & op->imm; } }
    for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) {
        uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm);
        if (w < 255u) { ip_shf[w] = NULL; for (uint32_t k = 0u; k < 255u; ++k) if (ip_shf[k] != NULL && rset_has(&ip_shf[k]->reads, w)) ip_shf[k] = NULL; } }
    if (pre != NULL && !rset_has(&pre->reads, op->a) && (pre->kind == OP_SHF_L_I || pre->kind == OP_SHF_R_I)) { ip_shf[op->a] = pre; ip_mask[op->a] = msk; } }
static void opt_process_block(CodeOp **blk, size_t n, const uint32_t tot_reads[256], uint32_t blk_threads, const EntryDom *ed, const RegSet *kin, const RegSet *bwr, const RegSet *lin, const RegSet *lout, int mode) {
    size_t cur_def[256] = {0}; uint32_t blk_reads[256] = {0}, def_uc[256] = {0}, kz[256] = {0};
    uint32_t *def_uses = (uint32_t *)skl2_xcalloc(n > 0u ? n : 1u, sizeof(uint32_t)); uint8_t *def_killed = (uint8_t *)skl2_xcalloc(n > 0u ? n : 1u, 1u);
    RegSet *wr_sub = (RegSet *)skl2_xcalloc(n > 0u ? n : 1u, sizeof(RegSet)), *rd_sub = (RegSet *)skl2_xcalloc(n > 0u ? n : 1u, sizeof(RegSet)), cur_ws, cur_rs = *lout;
    rset_clear(&cur_ws);
    for (size_t ri = n; ri > 0u; --ri) {
        size_t i = ri - 1u; if (blk[i]->is_bar) rset_clear(&cur_ws);
        wr_sub[i] = cur_ws; rd_sub[i] = cur_rs; rset_or(&cur_ws, &blk[i]->writes);
        if (blk[i]->pred == ISA_PT) rset_sub(&cur_rs, &blk[i]->writes);
        rset_or(&cur_rs, &blk[i]->reads); }
    for (size_t i = 0u; i < n; ++i) for (uint32_t wi = 0u; wi < 4u; ++wi) {
        for (uint64_t rm = blk[i]->reads.w[wi]; rm != 0u; rm &= rm - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(rm); if (r < 255u) { blk_reads[r]++; if (cur_def[r] > 0u) def_uses[cur_def[r] - 1u]++; } }
        for (uint64_t wm = blk[i]->writes.w[wi]; wm != 0u; wm &= wm - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(wm); if (r < 255u) { if (blk[i]->pred == ISA_PT) { if (cur_def[r] > 0u) def_killed[cur_def[r] - 1u] = 1u; cur_def[r] = i + 1u; } else cur_def[r] = 0u; } } }
    for (size_t i = 0u; i < n; ++i) if (!def_killed[i] && blk[i]->a < 255u && rset_has(&blk[i]->writes, blk[i]->a)) def_uses[i] += tot_reads[blk[i]->a] - blk_reads[blk[i]->a];
    CodeOp *def_op[256] = {0}, *wide_def[256] = {0}, *ip_shf[256] = {0}, *pdef[7] = {0}, r_bsetp[256]; int32_t wide_disp[256] = {0};
    uint8_t mov_imm_eq[256], wide_eq[256], wide_base[256], r_bool_p[256], r_bool_inv[256], r_bhas[256] = {0}, p_inv[8] = {0}, can_cse[256], ur_of[256];
    WideUrDef wur[128]; uint32_t r_bool_nz[256] = {0}, r_bool_ver[256] = {0}, ip_mask[256] = {0}, p_ver[8] = {0}, p_alias_ver[8] = {0}; int8_t p_src[8];
    memset(mov_imm_eq, 0xFF, sizeof(mov_imm_eq)); memset(wide_eq, 0xFF, sizeof(wide_eq)); memset(wide_base, 0xFF, sizeof(wide_base));
    memset(r_bool_p, 0xFF, sizeof(r_bool_p)); memset(r_bool_inv, 0, sizeof(r_bool_inv)); memset(p_src, 0xFF, sizeof(p_src)); memset(can_cse, 1, sizeof(can_cse));
    memset(ur_of, 0xFF, sizeof(ur_of)); for (uint32_t m = 0u; m < 128u; ++m) wur[m].ur = 0xFFu;
    opt_seed_entry_dom(ed, kin, bwr, lin, lout, mode, def_op, wide_def, wide_base, wide_disp, def_uc, kz, can_cse);
    for (uint32_t r = 0u; r < 255u; ++r) if (def_op[r] != NULL && def_op[r]->kind == OP_MOV_U && def_op[r]->b < 63u) ur_of[r] = (uint8_t)def_op[r]->b;
    for (size_t i = 0u; i < n; ++i) {
        CodeOp *op = blk[i]; if (op->kind == OP_LABEL || op->kind == OP_BSSY) continue;
        opt_rewrite_pred_alias(op, p_src, p_inv, p_ver, p_alias_ver);
        if (op->pred < 7u && pdef[op->pred] != NULL && pdef[op->pred]->kind == OP_ISETP_I && pdef[op->pred]->b == ISA_RZ && pdef[op->pred]->c >= 1u && pdef[op->pred]->c <= 6u) {
            int pv = opt_eval_icmp(0u, pdef[op->pred]->imm, pdef[op->pred]->c, pdef[op->pred]->flags != 0) ^ (op->pred_neg != 0);
            if (pv && op->kind != OP_LDGSTS128 && op->kind != OP_LDGSTS32) { op->preads &= (uint8_t)~(1u << op->pred); op->pred = ISA_PT; op->pred_neg = 0; }
            else if (!pv && op->forced_wait == 0u && (op->kind == OP_BRA || (!op->is_bar && !op->is_exit))) {
                (void)opt_clear_nop_mov(op); op->is_branch = op->is_store = op->var_lat = 0u; op->uwrites = 0u; op->target_label = NULL; rset_clear(&op->mem_addr_reads); continue; } }
        opt_wide_peephole(op, &wr_sub[i], &rd_sub[i], def_op, wide_def, def_uc, tot_reads, mov_imm_eq, wide_base, wide_disp, wide_eq, kz, mode);
        if (op->pred < 7u && op->kind == OP_MOV_R && op->b < 255u) {
            if (def_op[op->b] && def_op[op->b]->kind == OP_MOV_I) { if (def_op[op->b]->imm == 0u) op->b = ISA_RZ; else { op->kind = OP_MOV_I; op->imm = def_op[op->b]->imm; } rset_clear(&op->reads); }
            else if (def_op[op->b] && def_op[op->b]->kind == OP_MOV_R && def_op[op->b]->b != op->a && (def_op[op->b]->b == ISA_RZ || !rset_has(&wr_sub[i], def_op[op->b]->b))) { op->b = def_op[op->b]->b; opt_refresh_scalar_reads(op); }
            else if (mov_imm_eq[op->b] < 255u && mov_imm_eq[op->b] != op->a && !rset_has(&wr_sub[i], mov_imm_eq[op->b])) { op->b = mov_imm_eq[op->b]; opt_refresh_scalar_reads(op); } }
        if (op->pred == ISA_PT) {
            size_t sn = 0u; int slow = 0, changed = 0; uint32_t *sl = opt_scalar_slots(op, &sn, &slow);
            for (size_t s = 0u; s < sn; ++s) {
                uint32_t r = sl[s]; if (r >= 255u) continue;
                if (def_op[r] != NULL && def_op[r]->kind == OP_MOV_I && def_op[r]->imm == 0u && (!slow || op->kind == OP_STG || op->kind == OP_STS || op->kind == OP_LDS_W)) { sl[s] = ISA_RZ; changed = 1; }
                else if (def_op[r] != NULL && def_op[r]->kind == OP_MOV_R) {
                    uint32_t src = def_op[r]->b;
                    if (!slow || (src == ISA_RZ ? (op->kind == OP_STG || op->kind == OP_STS || op->kind == OP_LDS_W) : !rset_has(&wr_sub[i], src))) { sl[s] = src; changed = 1; }
                } else if (mov_imm_eq[r] < 255u && (!slow || !rset_has(&wr_sub[i], mov_imm_eq[r]))) { sl[s] = mov_imm_eq[r]; changed = 1; }
                else if (wide_eq[r & ~1u] < 254u && (!slow || !rset_has(&wr_sub[i], (uint32_t)wide_eq[r & ~1u] + (r & 1u)))) { sl[s] = (uint32_t)wide_eq[r & ~1u] + (r & 1u); changed = 1; } }
            if (changed) { if (op->kind == OP_MOV_R && op->b == ISA_RZ) opt_set_mov(op, ISA_RZ); else opt_refresh_scalar_reads(op); }
            if (op->kind == OP_SHF_R_I && op->flags != 0 && (reg_kz(kz, op->c) & 0x80000000u) != 0u) op->flags = 0;
            opt_fold_ip_shf(op, ip_shf, ip_mask); opt_peephole_alu(op, def_op, def_uc, kz, pdef, can_cse, mode);
            opt_apply_kz(op, kz, def_op, def_uc, blk_threads); opt_try_fuse_int_add(op, def_op, def_uc, kz); opt_try_fuse_lop3(op, def_op, def_uc);
            if (op->a < 255u && rset_has(&op->writes, op->a)) {
                if (def_op[op->a] != NULL && !rset_has(&op->reads, op->a) && ((op->kind == OP_MOV_I && def_op[op->a]->kind == OP_MOV_I && op->imm == def_op[op->a]->imm) || opt_pure_cse_eq(op, def_op[op->a]))) opt_set_mov(op, op->a);
                else for (uint32_t k = 0u; k < 255u; ++k) {
                    if (k == op->a || def_op[k] == NULL || !can_cse[k]) continue;
                    if (op->kind == OP_MOV_I && def_op[k]->kind == OP_MOV_I && op->imm == def_op[k]->imm && op->imm != 0u) { mov_imm_eq[op->a] = (uint8_t)k; break; }
                    if ((mode >= 1 || (op->kind != OP_SEL_I && op->kind != OP_SEL_R)) && opt_pure_cse_eq(op, def_op[k])) { opt_set_mov(op, k); break; } } } }
        int new_weq = -1, new_wb = -1; int32_t new_wd = 0;
        int w_op = op->pred == ISA_PT && (op->kind == OP_IMAD_WIDE_I || op->kind == OP_IMAD_WIDE_R || op->kind == OP_IADD64 || (op->kind == OP_LDC && op->c == 64u)) && op->a < 254u && (op->a & 1u) == 0u;
        int is_w64 = w_op && !rset_has(&op->reads, op->a) && !rset_has(&op->reads, op->a + 1u), is_inp = mode >= 1 && w_op && op->kind == OP_IMAD_WIDE_I && op->c == op->a;
        if (w_op) opt_match_wide_disp(op, def_op, kz, wide_def, wide_base, wide_disp, mode, (is_w64 && mode >= 1) || is_inp, &new_wb, &new_wd);
        if (w_op && mode >= 1) opt_match_wide_ur(op, def_op, kz, ur_of, wur, wide_base, wide_disp, is_w64, is_w64 || is_inp, &new_weq, &new_wb, &new_wd);
        if ((is_w64 || is_inp) && new_wb == (int)op->a) { if (opt_try_fold_inplace_wide(blk, i, n, lout, new_wd)) is_w64 = 0; new_wb = -1; }
        if (is_w64 && new_weq < 0) {
            CodeOp *wa = wide_def[op->a];
            if (op->kind == OP_IMAD_WIDE_I && (op->b == ISA_RZ || op->imm == 0u) && op->c < 254u && op->c != op->a) new_weq = (int)op->c;
            else if (wa != NULL && opt_wide_cse_eq(wa, op)) { opt_set_mov(op, op->a); is_w64 = 0; }
            else for (uint32_t k = 0u; k < 254u; k += 2u) if (k != op->a && wide_def[k] != NULL && opt_wide_cse_eq(wide_def[k], op)) { new_weq = (int)k; break; } }
        uint32_t new_psrc = 0u; uint8_t new_pinv = 0u;
        int pcse = opt_try_pred_cse(op, pdef, r_bool_p, r_bool_inv, r_bool_nz, r_bool_ver, p_ver, r_bhas, r_bsetp, &new_psrc, &new_pinv);
        if (op->pred == ISA_PT && op->kind == OP_MOV_R && op->a == op->b) { if (op->a < 255u && def_op[op->a] != NULL) def_uc[op->a] += def_uses[i]; continue; }
        uint32_t new_kz = op->pred == ISA_PT ? opt_op_kz(op, kz, blk_threads) : 0u, new_pd = op->a, new_pver = pcse == 1 ? p_ver[new_psrc] : 0u;
        WideUrDef nwur = { 0xFFu, 0u, 0u, 0ll };
        if (is_w64 && new_weq < 0 && op->kind == OP_IMAD_WIDE_I && op->c < 254u && (op->c & 1u) == 0u && ur_of[op->c] < 62u && (ur_of[op->c] & 1u) == 0u && ur_of[op->c + 1u] == ur_of[op->c] + 1u) {
            opt_canon_wide_idx(op->b, op->imm, def_op, kz, &nwur.idx, &nwur.sc, &nwur.off);
            if (nwur.idx != op->a && nwur.idx != op->a + 1u) nwur.ur = ur_of[op->c]; }
        uint8_t new_ur = (op->pred == ISA_PT && op->kind == OP_MOV_U && op->b < 63u) ? (uint8_t)op->b : (op->pred == ISA_PT && op->kind == OP_MOV_R && op->b < 255u ? ur_of[op->b] : 0xFFu);
        if (op->pwrites != 0u) for (uint32_t p = 0u; p < 7u; ++p) if ((op->pwrites & (1u << p)) != 0u) { p_ver[p]++; p_src[p] = -1; pdef[p] = NULL; }
        if (op->pwrites != 0u || op->uwrites != 0u) {
            for (uint32_t k = 0u; k < 255u; ++k) {
                if (def_op[k] != NULL && ((def_op[k]->preads & op->pwrites) != 0u || (def_op[k]->ureads & op->uwrites) != 0u)) def_op[k] = NULL;
                if (ur_of[k] < 64u && (op->uwrites & (1ull << ur_of[k])) != 0u) ur_of[k] = 0xFFu; }
            for (uint32_t m = 0u; m < 127u; ++m) if (wur[m].ur < 62u && (op->uwrites & (3ull << wur[m].ur)) != 0u) wur[m].ur = 0xFFu;
            if (new_ur < 64u && (op->uwrites & (1ull << new_ur)) != 0u) new_ur = 0xFFu; }
        if (pcse == 1) { p_src[new_pd] = (int8_t)new_psrc; p_inv[new_pd] = new_pinv; p_alias_ver[new_pd] = new_pver; }
        opt_update_ip_shf(op, def_op, ip_shf, ip_mask);
        for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) {
            uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm); if (w >= 255u) continue;
            def_op[w] = NULL; def_uc[w] = 0u; kz[w] = 0u; mov_imm_eq[w] = 0xFFu; r_bool_p[w] = 0xFFu; r_bhas[w] = 0u; can_cse[w] = 1u; ur_of[w] = 0xFFu;
            wide_def[w & ~1u] = NULL; wide_eq[w & ~1u] = 0xFFu; wide_base[w & ~1u] = 0xFFu; wur[w >> 1u].ur = 0xFFu;
            for (uint32_t m = 0u; m < 127u; ++m) if (wur[m].ur < 62u && wur[m].idx == w) wur[m].ur = 0xFFu;
            for (uint32_t p = 0u; p < 7u; ++p) if (pdef[p] != NULL && rset_has(&pdef[p]->reads, w)) pdef[p] = NULL;
            for (uint32_t k = 0u; k < 255u; ++k) {
                if (r_bhas[k] && rset_has(&r_bsetp[k].reads, w)) r_bhas[k] = 0u;
                if (def_op[k] != NULL && rset_has(&def_op[k]->reads, w)) def_op[k] = NULL;
                if (mov_imm_eq[k] == w) mov_imm_eq[k] = 0xFFu;
                if ((k & 1u) == 0u && k < 254u) {
                    if (wide_def[k] != NULL && rset_has(&wide_def[k]->reads, w)) wide_def[k] = NULL;
                    if (wide_eq[k] == (w & ~1u)) wide_eq[k] = 0xFFu;
                    if (wide_base[k] == (w & ~1u)) wide_base[k] = 0xFFu; } } }
        if (opt_is_setp_op(op) && pcse == 0) pdef[op->a] = op;
        if (is_w64 || (w_op && new_wb >= 0 && new_wb != (int)op->a)) {
            if (new_wb >= 0) { wide_base[op->a] = (uint8_t)new_wb; wide_disp[op->a] = new_wd; }
            if (is_w64) { if (new_weq >= 0) wide_eq[op->a] = (uint8_t)new_weq; else { wide_def[op->a] = op; wur[op->a >> 1u] = nwur; } } }
        if (op->pred == ISA_PT && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && is_single_gpr_wr(op)) {
            int can_def = !op->var_lat || (op->kind == OP_LDC && op->c == 32u) || op->kind == OP_S2R;
            kz[op->a] = new_kz; can_cse[op->a] = 1u; ur_of[op->a] = new_ur;
            if (can_def && !rset_has(&op->reads, op->a)) {
                def_op[op->a] = op; def_uc[op->a] = def_uses[i];
                if (op->kind == OP_SEL_I && op->b == ISA_RZ && op->imm != 0u && op->c < 7u) {
                    r_bool_p[op->a] = (uint8_t)op->c; r_bool_inv[op->a] = (uint8_t)(op->flags ? 0u : 1u); r_bool_nz[op->a] = op->imm; r_bool_ver[op->a] = p_ver[op->c];
                    CodeOp *bp = pdef[op->c];
                    if (bp != NULL && bp->forced_wait == 0u && ((bp->kind == OP_ISETP_I && bp->c >= 1u && bp->c <= 6u) || (bp->kind == OP_ISETP_R && bp->d >= 1u && bp->d <= 6u))) { r_bsetp[op->a] = *bp; r_bhas[op->a] = 1u; } } } } }
    skl2_xfree(rd_sub); skl2_xfree(wr_sub); skl2_xfree(def_uses); skl2_xfree(def_killed); }
static void opt_thread_bra(KernelCompiler *kc, const Skl2Map *lbl_pos, CodeOp *op) {
    const char *seen[8];
    for (int h = 0; h < 8 && op->kind == OP_BRA && op->target_label != NULL; ++h) {
        seen[h] = op->target_label; size_t lp = (size_t)(uintptr_t)skl2_map_get(lbl_pos, op->target_label); if (lp == 0u) break;
        size_t j = lp - 1u; while (j < kc->op_len && kc->ops[j]->kind == OP_LABEL) j++;
        if (j >= kc->op_len) break;
        CodeOp *t = kc->ops[j];
        if (t->kind == OP_BRA && t->pred == ISA_PT && t->forced_wait == 0u && t->target_label != NULL) {
            int cyc = 0; for (int s = 0; s <= h; ++s) if (strcmp(seen[s], t->target_label) == 0) cyc = 1;
            if (!cyc) { op->target_label = t->target_label; continue; }
        } else if (t->kind == OP_EXIT && t->pred == ISA_PT && t->forced_wait == 0u && op->pred == ISA_PT && op->forced_wait == 0u) {
            op->kind = OP_EXIT; op->target_label = NULL; op->is_branch = 0u; op->is_exit = 1u; }
        break; } }
static void opt_clean_cfg(KernelCompiler *kc) {
    for (int pass = 0; pass < 2 && kc->op_len > 0u; ++pass) {
        Skl2Map lbl_pos, used_lbl; skl2_map_init(&lbl_pos); skl2_map_init(&used_lbl);
        size_t *bsync_of = (size_t *)skl2_xmalloc(kc->op_len * sizeof(size_t)), *q = (size_t *)skl2_xmalloc(kc->op_len * sizeof(size_t)), open_b[SKL2_BSSY_MAX_DEPTH] = {0}, qh = 0u, qt = 0u, w = 0u;
        for (size_t i = 0u; i < kc->op_len; ++i) {
            bsync_of[i] = kc->op_len;
            if (kc->ops[i]->kind == OP_LABEL) skl2_map_set(&lbl_pos, kc->ops[i]->label, (void *)(uintptr_t)(i + 1u));
            else if (kc->ops[i]->kind == OP_BSSY && kc->ops[i]->a < SKL2_BSSY_MAX_DEPTH) open_b[kc->ops[i]->a] = i + 1u;
            else if (kc->ops[i]->kind == OP_BSYNC && kc->ops[i]->a < SKL2_BSSY_MAX_DEPTH && open_b[kc->ops[i]->a] > 0u) { bsync_of[open_b[kc->ops[i]->a] - 1u] = i; open_b[kc->ops[i]->a] = 0u; } }
        for (size_t i = 0u; i < kc->op_len; ++i) opt_thread_bra(kc, &lbl_pos, kc->ops[i]);
        uint8_t *live = (uint8_t *)skl2_xcalloc(kc->op_len, 1u), *dead = (uint8_t *)skl2_xcalloc(kc->op_len, 1u); live[0] = 1u; q[qt++] = 0u;
        while (qh < qt) {
            size_t i = q[qh++]; CodeOp *op = kc->ops[i];
            if (op->kind == OP_BSSY && bsync_of[i] < kc->op_len && !live[bsync_of[i]]) { live[bsync_of[i]] = 1u; q[qt++] = bsync_of[i]; }
            if (op->kind == OP_BRA && op->target_label != NULL) { size_t lp = (size_t)(uintptr_t)skl2_map_get(&lbl_pos, op->target_label); if (lp > 0u && !live[lp - 1u]) { live[lp - 1u] = 1u; q[qt++] = lp - 1u; } }
            if (!((op->kind == OP_BRA || op->kind == OP_EXIT) && op->pred == ISA_PT) && i + 1u < kc->op_len && !live[i + 1u]) { live[i + 1u] = 1u; q[qt++] = i + 1u; } }
        for (size_t i = 0u; i < kc->op_len; ++i) if (!live[i]) dead[i] = 1u;
        for (size_t i = 0u; i < kc->op_len; ++i) {
            CodeOp *op = kc->ops[i]; if (dead[i] || op->kind != OP_BRA || op->forced_wait != 0u) continue;
            for (size_t j = i + 1u; j < kc->op_len; ++j) { if (dead[j]) continue; if (kc->ops[j]->kind != OP_LABEL) break; if (strcmp(kc->ops[j]->label, op->target_label) == 0) { dead[i] = 1u; break; } } }
        for (size_t i = 0u; i < kc->op_len; ++i) if (!dead[i] && kc->ops[i]->is_branch && kc->ops[i]->target_label != NULL) skl2_map_set(&used_lbl, kc->ops[i]->target_label, (void *)1);
        for (size_t i = 0u; i < kc->op_len; ++i) if (!dead[i] && !(kc->ops[i]->kind == OP_LABEL && !skl2_map_has(&used_lbl, kc->ops[i]->label))) kc->ops[w++] = kc->ops[i];
        kc->op_len = w; skl2_map_free(&lbl_pos); skl2_map_free(&used_lbl); skl2_xfree(bsync_of); skl2_xfree(q); skl2_xfree(live); skl2_xfree(dead); } }
typedef struct CfgLive { size_t nb, *bb_s, *bb_e; int (*succ)[2]; RegSet *lin, *lout; uint8_t *plout; } CfgLive;
static void cfg_build_liveness(KernelCompiler *kc, CfgLive *cl) {
    cl->bb_s = (size_t *)skl2_xmalloc((kc->op_len + 1u) * sizeof(size_t)); cl->bb_e = (size_t *)skl2_xmalloc((kc->op_len + 1u) * sizeof(size_t));
    size_t nb = 0u, cur_s = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        CodeOp *op = kc->ops[i]; if (op->kind == OP_MOV_R && op->a == op->b) { if (op->forced_wait == 0u) continue; op = make_nop_op(kc->a, op->forced_wait, 1u); }
        if (op->kind == OP_LABEL && i > cur_s) { cl->bb_s[nb] = cur_s; cl->bb_e[nb++] = i; cur_s = i; }
        if ((kc->opt_mode >= 2 ? op->kind == OP_BRA : op->is_branch) || op->is_exit || op->kind == OP_BSYNC) { cl->bb_s[nb] = cur_s; cl->bb_e[nb++] = i + 1u; cur_s = i + 1u; } }
    if (cur_s < kc->op_len) { cl->bb_s[nb] = cur_s; cl->bb_e[nb++] = kc->op_len; }
    cl->nb = nb; Skl2Map lbl_bb; skl2_map_init(&lbl_bb);
    for (size_t b = 0u; b < nb; ++b) for (size_t i = cl->bb_s[b]; i < cl->bb_e[b] && kc->ops[i]->kind == OP_LABEL; ++i) skl2_map_set(&lbl_bb, kc->ops[i]->label, (void *)(uintptr_t)(b + 1u));
    size_t nbz = nb > 0u ? nb : 1u; cl->succ = (int (*)[2])skl2_xmalloc(nbz * sizeof(*cl->succ));
    RegSet *use = (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet)), *def = (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet));
    cl->lin = (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet)); cl->lout = (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet)); cl->plout = (uint8_t *)skl2_xcalloc(nbz, 1u);
    uint8_t *puse = (uint8_t *)skl2_xcalloc(nbz, 1u), *pdef = (uint8_t *)skl2_xcalloc(nbz, 1u), *plin = (uint8_t *)skl2_xcalloc(nbz, 1u);
    for (size_t b = 0u; b < nb; ++b) {
        cl->succ[b][0] = cl->succ[b][1] = -1; CodeOp *last = kc->ops[cl->bb_e[b] - 1u]; int ft = (b + 1u < nb) ? (int)(b + 1u) : -1;
        int tb = ((kc->opt_mode >= 2 ? last->kind == OP_BRA : last->is_branch) && last->target_label != NULL) ? (int)(uintptr_t)skl2_map_get(&lbl_bb, last->target_label) - 1 : -1;
        if (last->kind == OP_EXIT && last->pred == ISA_PT) cl->succ[b][0] = -1;
        else if (last->kind == OP_BRA && last->pred == ISA_PT) cl->succ[b][0] = tb;
        else if (last->kind == OP_BRA || (kc->opt_mode < 2 && last->kind == OP_BSSY)) { cl->succ[b][0] = ft; cl->succ[b][1] = tb; }
        else cl->succ[b][0] = ft;
        for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i) {
            CodeOp *op = kc->ops[i]; if (op->kind == OP_MOV_R && op->a == op->b) continue;
            RegSet nr = op->reads; rset_sub(&nr, &def[b]); rset_or(&use[b], &nr); puse[b] |= (uint8_t)(op->preads & (uint8_t)~pdef[b]);
            if (op->pred == ISA_PT) { rset_or(&def[b], &op->writes); pdef[b] |= op->pwrites; } } }
    for (int chg = 1; chg;) {
        chg = 0;
        for (size_t rb = nb; rb > 0u; --rb) {
            size_t b = rb - 1u; RegSet no, ni; rset_clear(&no); uint8_t pno = 0u;
            for (int k = 0; k < 2; ++k) if (cl->succ[b][k] >= 0) { rset_or(&no, &cl->lin[cl->succ[b][k]]); pno |= plin[cl->succ[b][k]]; }
            ni = no; rset_sub(&ni, &def[b]); rset_or(&ni, &use[b]); uint8_t pni = (uint8_t)((pno & (uint8_t)~pdef[b]) | puse[b]);
            cl->lout[b] = no; cl->plout[b] = pno; if (!rset_eq(&ni, &cl->lin[b]) || pni != plin[b]) { cl->lin[b] = ni; plin[b] = pni; chg = 1; } } }
    skl2_map_free(&lbl_bb); skl2_xfree(use); skl2_xfree(def); skl2_xfree(puse); skl2_xfree(pdef); skl2_xfree(plin); }
static void cfg_free_liveness(CfgLive *cl) { skl2_xfree(cl->bb_s); skl2_xfree(cl->bb_e); skl2_xfree(cl->succ); skl2_xfree(cl->lin); skl2_xfree(cl->lout); skl2_xfree(cl->plout); }
static void opt_eliminate_dead_writes(KernelCompiler *kc, int mode) {
    for (int chg = 1; chg && kc->op_len > 0u;) {
        chg = 0; CfgLive cl; cfg_build_liveness(kc, &cl); uint8_t *dead = (uint8_t *)skl2_xcalloc(kc->op_len, 1u); size_t w = 0u;
        for (size_t b = 0u; b < cl.nb; ++b) {
            RegSet live = cl.lout[b]; uint8_t plive = cl.plout[b];
            for (size_t ri = cl.bb_e[b]; ri > cl.bb_s[b]; --ri) {
                size_t i = ri - 1u; CodeOp *op = kc->ops[i];
                if (op->kind == OP_MOV_R && op->a == op->b) { if (op->forced_wait != 0u) kc->ops[i] = make_nop_op(kc->a, op->forced_wait, 1u); else dead[i] = 1u; continue; }
                int pwr = !rset_empty(&op->writes) && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && op->pwrites == 0u && op->uwrites == 0u && rset_empty(&op->mem_addr_reads);
                int ppr = rset_empty(&op->writes) && op->pwrites != 0u && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && op->uwrites == 0u && !op->var_lat && rset_empty(&op->mem_addr_reads);
                if ((pwr && !rset_intersects(&op->writes, &live)) || (ppr && (op->pwrites & plive) == 0u)) { if (op->forced_wait != 0u) kc->ops[i] = make_nop_op(kc->a, op->forced_wait, 1u); else dead[i] = 1u; chg = 1; continue; }
                if (mode >= 2 && op->kind == OP_LDC && op->c == 64u && op->d == ISA_RZ && op->pred == ISA_PT && op->a < 254u && rset_has(&live, op->a) != rset_has(&live, op->a + 1u)) {
                    int l1 = rset_has(&live, op->a + 1u); op->c = 32u; if (l1) { op->a += 1u; op->b += 4u; } opt_refresh_wide_rw(op); rset_sub(&live, &op->writes); chg = 1; continue; }
                if (op->pred == ISA_PT) { rset_sub(&live, &op->writes); plive &= (uint8_t)~op->pwrites; }
                rset_or(&live, &op->reads); plive |= op->preads; } }
        for (size_t i = 0u; i < kc->op_len; ++i) if (!dead[i]) kc->ops[w++] = kc->ops[i];
        kc->op_len = w; cfg_free_liveness(&cl); skl2_xfree(dead); } }
typedef struct OpSlotRec { uint8_t n, r[6], w[6], wr[6]; } OpSlotRec;
static void scan_slots_widths(KernelCompiler *kc, OpSlotRec *sr, uint8_t used[256], uint8_t pin[256], uint8_t quad_lo[256], uint8_t pair_lo[256]) {
    for (size_t i = 0u; i < kc->op_len; ++i) {
        OpGprSlot sl[6]; uint8_t n = (uint8_t)op_gpr_operands(kc->ops[i], sl);
        if (sr != NULL) sr[i].n = n;
        for (uint8_t k = 0u; k < n; ++k) {
            uint32_t b = *sl[k].reg; uint8_t wd = sl[k].width;
            if (sr != NULL) { sr[i].r[k] = (uint8_t)(b < 255u ? b : 255u); sr[i].w[k] = wd; sr[i].wr[k] = sl[k].is_wr; }
            if (b >= 255u) continue;
            for (uint8_t w = 0u; w < wd && b + w < 255u; ++w) used[b + w] = 1u;
            if (wd == 4u) { if ((b & 3u) != 0u) for (uint8_t w = 0u; w < 4u && b + w < 255u; ++w) pin[b + w] = 1u; else quad_lo[b] = 1u; }
            else if (wd > 4u) { for (uint8_t w = 0u; w < wd && b + w < 255u; ++w) pin[b + w] = 1u; }
            else if (wd == 2u) { if ((b & 1u) != 0u) { pin[b] = 1u; if (b + 1u < 255u) pin[b + 1u] = 1u; } else pair_lo[b] = 1u; } } } }
static void scan_gpr_widths(KernelCompiler *kc, uint8_t used[256], uint8_t pin[256], uint8_t quad_lo[256], uint8_t pair_lo[256]) { scan_slots_widths(kc, NULL, used, pin, quad_lo, pair_lo); }
static uint32_t uf_find(uint32_t *p, uint32_t x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
static void uf_union(uint32_t *p, uint32_t a, uint32_t b) { a = uf_find(p, a); b = uf_find(p, b); if (a != b) p[b] = a; }
static void web_add_if(uint64_t *wif, size_t words, uint32_t a, uint32_t b) { if (a != b) { wif[a * words + (b >> 6u)] |= (1ull << (b & 63u)); wif[b * words + (a >> 6u)] |= (1ull << (a & 63u)); } }
static void symmetrize_wif(uint64_t *wif, uint32_t nw, size_t words) {
    for (uint32_t w = 0u; w < nw; ++w) wif[w * words + (w >> 6u)] &= ~(1ull << (w & 63u));
    for (uint32_t w = 0u; w < nw; ++w) for (size_t wi = 0u; wi < words; ++wi)
        for (uint64_t m = wif[w * words + wi]; m != 0u; m &= m - 1u) { uint32_t lw = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m); wif[lw * words + (w >> 6u)] |= (1ull << (w & 63u)); } }
static void cp_add_peer(int32_t (*cp)[32], uint32_t a, uint32_t b) { for (int k = 0; k < 32; ++k) { if (cp[a][k] == (int32_t)b) { return; } if (cp[a][k] < 0) { cp[a][k] = (int32_t)b; return; } } }
static void finish_op_slots(KernelCompiler *kc) {
    size_t out_w = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        CodeOp *op = kc->ops[i];
        if (op->kind == OP_MOV_R && op->a == op->b) { if (op->forced_wait == 0u) { continue; } op = make_nop_op(kc->a, op->forced_wait, 1u); } OpGprSlot sl[6]; opt_refresh_slots_rw(op, sl, op_gpr_operands(op, sl));
        if (op->kind == OP_MOV_R && op->a == op->b && op->pred == ISA_PT) { if (op->forced_wait != 0u) kc->ops[out_w++] = make_nop_op(kc->a, op->forced_wait, 1u); }
        else kc->ops[out_w++] = op; }
    kc->op_len = out_w; }
static uint32_t max_used_gpr_lim(const KernelCompiler *kc) {
    RegSet u = {{0}};
    for (size_t i = 0u; i < kc->op_len; ++i) { rset_or(&u, &kc->ops[i]->reads); rset_or(&u, &kc->ops[i]->writes); }
    return (uint32_t)(rset_max_reg(&u) + 1); }
static void pend_step_op(CodeOp *op, const OpSlotRec *s, const uint32_t slot_w[6], const uint8_t slot_off[6], uint8_t step_l, uint8_t sh, int only_dvl, uint8_t is_dvl, RegSet *pend, uint64_t *wpend, size_t words) {
    if ((op->is_bar && op->kind != OP_LDGDEPBAR && op->kind != OP_DEPBAR_LE && op->kind != OP_NANOSLEEP && op->kind != OP_CS2R_GT && op->kind != OP_BSYNC) || op->is_exit) {
        rset_clear(pend); memset(wpend, 0, (size_t)step_l * words * sizeof(uint64_t)); return; }
    if (op->pred == ISA_PT) {
        rset_sub(pend, &op->reads); rset_sub(pend, &op->writes);
        for (uint8_t k = 0u; k < s->n; ++k) if (slot_w[k]) { uint32_t w = slot_w[k] - 1u, wi = w >> 6u; uint64_t mask = ~(1ull << (w & 63u)); for (uint8_t u = 0u; u < step_l; ++u) wpend[(size_t)u * words + wi] &= mask; } }
    if (op->var_lat && (!only_dvl || is_dvl))
        for (uint8_t k = 0u; k < s->n; ++k) if (s->wr[k] && s->r[k] < 255u) {
            if (slot_w[k]) { uint32_t w = slot_w[k] - 1u, wi = w >> 6u; uint64_t bit = 1ull << (w & 63u); for (uint8_t u = 0u; u < (sh ? s->w[k] : 1u); ++u) wpend[(size_t)((slot_off[k] + u) & (step_l - 1u)) * words + wi] |= bit; }
            else for (uint8_t u = 0u; u < s->w[k]; ++u) rset_add(pend, (uint32_t)s->r[k] + u); } }
static void build_pend_in(KernelCompiler *kc, const CfgLive *cl, const OpSlotRec *sr, const uint32_t (*slot_w)[6], const uint8_t (*slot_off)[6], uint8_t step_l, uint8_t sh, int only_dvl, const uint8_t *dvl, size_t words, RegSet *pin_in, uint64_t *wpin_in) {
    size_t pwords = (size_t)step_l * words; uint64_t *wp = (uint64_t *)skl2_xmalloc(pwords * sizeof(uint64_t));
    for (int chg = 1; chg;) {
        chg = 0;
        for (size_t b = 0u; b < cl->nb; ++b) {
            RegSet p = pin_in[b]; memcpy(wp, &wpin_in[b * pwords], pwords * sizeof(uint64_t));
            for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i) {
                CodeOp *op = kc->ops[i];
                if (op->kind != OP_LABEL && !(op->kind == OP_MOV_R && op->a == op->b && op->pred == ISA_PT))
                    pend_step_op(op, &sr[i], slot_w[i], slot_off[i], step_l, sh, only_dvl, (uint8_t)(dvl[i] & 2u), &p, wp, words); }
            for (int m = 0; m < 2; ++m) if (cl->succ[b][m] >= 0) {
                size_t sb = (size_t)cl->succ[b][m]; RegSet u = pin_in[sb]; rset_or(&u, &p);
                if (!rset_eq(&u, &pin_in[sb])) { pin_in[sb] = u; chg = 1; }
                for (size_t wi = 0u; wi < pwords; ++wi) {
                    uint64_t nw = wpin_in[sb * pwords + wi] | wp[wi];
                    if (nw != wpin_in[sb * pwords + wi]) { wpin_in[sb * pwords + wi] = nw; chg = 1; } } } } }
    skl2_xfree(wp); }
static int unit_pinned(const uint8_t pin[256], uint32_t b, uint32_t step) {
    for (uint32_t w = 0u; w < step; ++w) if (pin[b + w]) return 1;
    return 0; }
static int cand_ok_tw(uint32_t t, uint8_t tw, int allow_sub, const uint8_t used[256], const uint8_t pin[256], const uint8_t quad[256], const uint8_t pair[256], const RegSet *blk) {
    if ((t & (tw - 1u)) != 0u || t + tw > 255u || unit_pinned(pin, t, tw) || unit_in_rset(blk, t, tw)) return 0;
    if (tw == 4u) return allow_sub || quad[t] || !(used[t] | used[t + 1u] | used[t + 2u] | used[t + 3u]);
    return tw == 2u ? (allow_sub || !quad[t & ~3u]) : (allow_sub || (!quad[t & ~3u] && !pair[t & ~1u])); }
static int is_unit_mov_copy(const KernelCompiler *kc, size_t bs, size_t be, size_t i, uint8_t tw, const uint8_t *dead_pre, const uint32_t (*slot_uf)[6], const uint8_t (*slot_off)[6]) {
    if (kc->ops[i]->kind != OP_MOV_R || kc->ops[i]->pred != ISA_PT || !slot_uf[i][0] || !slot_uf[i][1]) return 0;
    if (tw == 1u) return 1;
    size_t off = slot_off[i][0];
    if (i < bs + off || i - off + tw > be || (dead_pre[i - off] & 1u) == 0u) return 0;
    size_t p0 = i - off;
    for (uint8_t m = 0u; m < tw; ++m)
        if (kc->ops[p0 + m]->kind != OP_MOV_R || kc->ops[p0 + m]->pred != ISA_PT || slot_off[p0 + m][0] != m || slot_off[p0 + m][1] != m ||
            slot_uf[p0 + m][0] != slot_uf[p0][0] || slot_uf[p0 + m][1] != slot_uf[p0][1]) return 0;
    return 1; }
static void coalesce_web_copies(uint32_t nw, size_t words, uint8_t tw, uint32_t coal_arg, int allow_sub, const uint8_t used[256], const uint8_t pin[256],
                                const uint8_t quad[256], const uint8_t pair[256], uint64_t *wif, RegSet *fif, int32_t (*cp_peer)[32], uint8_t *w_orig, uint32_t *c_par) {
    uint32_t coal_lim = coal_arg & 0xFFFFu; int briggs = (coal_arg & 0x10000u) != 0u;
    for (int pass = 0; pass < 4; ++pass) {
    for (uint32_t u0 = 0u; u0 < nw; ++u0) {
        for (int pk = 0; pk < 32; ++pk) {
            if (cp_peer[u0][pk] < 0) { continue; }
            uint32_t u = uf_find(c_par, u0), p = uf_find(c_par, (uint32_t)cp_peer[u0][pk]), avail = 0u, deg = 0u;
            if (u == p || (wif[u * words + (p >> 6u)] & (1ull << (p & 63u))) != 0u) continue;
            RegSet cf = fif[u]; rset_or(&cf, &fif[p]);
            for (uint32_t t = 0u; t + tw <= coal_lim; t += tw) if (cand_ok_tw(t, tw, allow_sub, used, pin, quad, pair, &cf)) avail++;
            for (size_t wi = 0u; wi < words; ++wi) {
                uint64_t mu = wif[u * words + wi] | wif[p * words + wi], mb = wif[u * words + wi] & wif[p * words + wi];
                if (!briggs) { deg += (uint32_t)__builtin_popcountll(mu); continue; }
                for (uint64_t m = mu; m != 0u; m &= m - 1u) {
                    uint32_t nb = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m), anb = 0u, dnb = 0u;
                    for (uint32_t t = 0u; t + tw <= coal_lim; t += tw) if (cand_ok_tw(t, tw, allow_sub, used, pin, quad, pair, &fif[nb])) anb++;
                    for (size_t wj = 0u; wj < words; ++wj) dnb += (uint32_t)__builtin_popcountll(wif[nb * words + wj]);
                    if ((mb & (m & (0ull - m))) != 0u && dnb > 0u) dnb--;
                    if (dnb >= anb) deg++; } }
            if (deg >= avail) continue;
            c_par[p] = u; fif[u] = cf; if (w_orig[p] > w_orig[u]) w_orig[u] = w_orig[p];
            for (size_t wi = 0u; wi < words; ++wi) for (uint64_t m = wif[p * words + wi]; m != 0u; m &= m - 1u) {
                uint32_t nb = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m);
                wif[nb * words + (p >> 6u)] &= ~(1ull << (p & 63u)); web_add_if(wif, words, u, nb); }
            memset(&wif[p * words], 0, words * sizeof(uint64_t));
            for (int qk = 0; qk < 32; ++qk) { if (cp_peer[p][qk] >= 0) { cp_add_peer(cp_peer, u, (uint32_t)cp_peer[p][qk]); } } } } } }
static uint32_t uf_new(size_t *uf_n, uint32_t *uf_p, uint8_t *uf_r, uint32_t r) { uint32_t u = (uint32_t)++(*uf_n); uf_p[u] = u; uf_r[u] = (uint8_t)r; return u; }
static int opt_compact_webs(KernelCompiler *kc, uint8_t tw, int allow_sub, int untangle_q, int by_deg, uint32_t coal_arg) {
    if (kc->op_len == 0u) return 0;
    uint8_t used[256] = {0}, pin[256] = {0}, quad[256] = {0}, pair[256] = {0}, elig[256] = {0};
    OpSlotRec *sr = (OpSlotRec *)skl2_xmalloc(kc->op_len * sizeof(*sr)); scan_slots_widths(kc, sr, used, pin, quad, pair);
    int any_el = 0; uint32_t mask_u = ~(uint32_t)(tw - 1u);
    for (uint32_t r = 0u; r + tw <= 255u; r += tw) if (!unit_pinned(pin, r, tw) && (tw == 4u ? quad[r] : (tw == 2u ? ((pair[r] || (untangle_q && quad[r & ~3u])) && (allow_sub > 1 || untangle_q || !quad[r & ~3u])) : (used[r] && (allow_sub > 1 || (!quad[r & ~3u] && !pair[r & ~1u])))))) { elig[r] = 1u; any_el = 1; }
    if (!any_el) { skl2_xfree(sr); return 0; }
    uint32_t coal_lim = coal_arg & 0xFFFFu, old_lim = coal_lim > 0u ? coal_lim : ((!by_deg && (allow_sub || untangle_q)) ? max_used_gpr_lim(kc) : 255u);
    CfgLive cl; cfg_build_liveness(kc, &cl); uint8_t *dead_pre = (uint8_t *)skl2_xcalloc(kc->op_len, 1u); int any_dvl = 0; size_t n_ent = 0u;
    for (size_t b = 0u; b < cl.nb; ++b) {
        RegSet live = cl.lout[b];
        for (size_t ri = cl.bb_e[b]; ri > cl.bb_s[b]; --ri) {
            size_t i = ri - 1u; CodeOp *op = kc->ops[i]; if (op->kind == OP_MOV_R && op->a == op->b) continue;
            if (op->var_lat && !rset_empty(&op->writes) && !rset_intersects(&op->writes, &live)) { dead_pre[i] |= 2u; any_dvl = 1; }
            RegSet lpre = live; if (op->pred == ISA_PT) rset_sub(&lpre, &op->writes); rset_or(&lpre, &op->reads);
            if (tw > 1u && !rset_empty(&op->writes) && rset_intersects(&op->writes, &live) && op->a < 255u && !unit_in_rset(&lpre, op->a & mask_u, tw)) dead_pre[i] |= 1u;
            live = lpre; } }
    for (size_t b = 0u; b < cl.nb; ++b) for (uint32_t r = 0u; r < 255u; r += tw) if (elig[r] && unit_in_rset(&cl.lin[b], r, tw)) n_ent++;
    size_t max_uf = 1u + n_ent + (kc->op_len << 4u), uf_n = 0u, nbz0 = cl.nb > 0u ? cl.nb : 1u;
    uint32_t *uf_p = (uint32_t *)skl2_xmalloc(max_uf * sizeof(*uf_p)), (*ent_uf)[256] = (uint32_t (*)[256])skl2_xcalloc(nbz0, sizeof(*ent_uf)), (*exit_uf)[256] = (uint32_t (*)[256])skl2_xcalloc(nbz0, sizeof(*exit_uf)), (*slot_uf)[6] = (uint32_t (*)[6])skl2_xcalloc(kc->op_len, sizeof(*slot_uf));
    uint8_t *uf_r = (uint8_t *)skl2_xmalloc(max_uf * sizeof(*uf_r)), *uf_wide = (uint8_t *)skl2_xcalloc(max_uf, 1u), (*slot_off)[6] = (uint8_t (*)[6])skl2_xcalloc(kc->op_len, sizeof(*slot_off));
    for (size_t b = 0u; b < cl.nb; ++b) for (uint32_t r = 0u; r < 255u; r += tw) if (elig[r] && unit_in_rset(&cl.lin[b], r, tw)) ent_uf[b][r] = uf_new(&uf_n, uf_p, uf_r, r);
    for (size_t b = 0u; b < cl.nb; ++b) {
        uint32_t cur[256] = {0}; for (uint32_t r = 0u; r < 255u; r += tw) cur[r] = ent_uf[b][r];
        for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i) {
            CodeOp *op = kc->ops[i]; const OpSlotRec *s = &sr[i]; if (op->kind == OP_MOV_R && op->a == op->b) continue;
            for (uint8_t k = 0u; k < s->n; ++k) if (!s->wr[k] && s->r[k] < 255u) {
                uint32_t r = s->r[k], ub = r & mask_u;
                if (s->w[k] <= tw) { if (elig[ub]) { if (!cur[ub]) cur[ub] = uf_new(&uf_n, uf_p, uf_r, ub); slot_uf[i][k] = cur[ub]; slot_off[i][k] = (uint8_t)(r - ub); } }
                else for (uint8_t off = 0u; off < s->w[k] && r + off < 255u; off += tw) { uint32_t wub = (r + off) & mask_u; if (elig[wub]) { if (!cur[wub]) cur[wub] = uf_new(&uf_n, uf_p, uf_r, wub); uf_wide[cur[wub]] = 1u; } } }
            for (uint8_t k = 0u; k < s->n; ++k) if (s->wr[k] && s->r[k] < 255u) {
                uint32_t r = s->r[k], ub = r & mask_u;
                if (s->w[k] <= tw) { if (elig[ub]) { uint32_t u = uf_new(&uf_n, uf_p, uf_r, ub); if (!((op->pred == ISA_PT && s->w[k] == tw) || (dead_pre[i] & 1u) != 0u) && cur[ub]) uf_union(uf_p, u, cur[ub]); cur[ub] = u; slot_uf[i][k] = u; slot_off[i][k] = (uint8_t)(r - ub); } }
                else for (uint8_t off = 0u; off < s->w[k] && r + off < 255u; off += tw) { uint32_t wub = (r + off) & mask_u; if (elig[wub]) { uint32_t u = uf_new(&uf_n, uf_p, uf_r, wub); uf_wide[u] = 1u; if (op->pred != ISA_PT && cur[wub]) uf_union(uf_p, u, cur[wub]); cur[wub] = u; } } } }
        for (uint32_t r = 0u; r < 255u; r += tw) if (elig[r] && unit_in_rset(&cl.lout[b], r, tw)) exit_uf[b][r] = cur[r];
        for (int m = 0; m < 2; ++m) if (cl.succ[b][m] >= 0) for (uint32_t r = 0u; r < 255u; r += tw) if (ent_uf[cl.succ[b][m]][r] && cur[r]) uf_union(uf_p, cur[r], ent_uf[cl.succ[b][m]][r]); }
    uint32_t *uf_web = (uint32_t *)skl2_xmalloc((uf_n + 1u) * sizeof(*uf_web)), nw = 0u; memset(uf_web, 0xFF, (uf_n + 1u) * sizeof(*uf_web));
    for (size_t u = 1u; u <= uf_n; ++u) if (uf_wide[u]) uf_wide[uf_find(uf_p, (uint32_t)u)] = 1u;
    for (size_t u = 1u; u <= uf_n; ++u) { uint32_t rt = uf_find(uf_p, (uint32_t)u); if (!uf_wide[rt] && uf_web[rt] == ~0u) uf_web[rt] = nw++; }
    skl2_xfree(uf_wide);
    if (nw == 0u) { skl2_xfree(uf_web); skl2_xfree(slot_off); skl2_xfree(slot_uf); skl2_xfree(exit_uf); skl2_xfree(ent_uf); skl2_xfree(uf_r); skl2_xfree(uf_p); skl2_xfree(dead_pre); cfg_free_liveness(&cl); skl2_xfree(sr); return 0; }
    uint8_t *w_orig = (uint8_t *)skl2_xmalloc(nw * sizeof(*w_orig)), *orig_r = (uint8_t *)skl2_xmalloc(nw * sizeof(*orig_r));
    for (size_t u = 1u; u <= uf_n; ++u) if (uf_p[u] == u && uf_web[u] != ~0u) w_orig[uf_web[u]] = uf_r[u];
    memcpy(orig_r, w_orig, nw);
    for (size_t i = 0u; i < kc->op_len; ++i)
        for (uint8_t k = 0u; k < sr[i].n; ++k) if (slot_uf[i][k]) { uint32_t wb = uf_web[uf_find(uf_p, slot_uf[i][k])]; slot_uf[i][k] = wb == ~0u ? 0u : wb + 1u; }
    uint8_t sh = allow_sub > 1 ? (tw == 4u ? 2u : (tw == 2u ? 1u : 0u)) : 0u, step_l = (uint8_t)(1u << sh), lmask = (uint8_t)(step_l - 1u);
    size_t words = (nw + 63u) >> 6u, pwords = (size_t)step_l * words, nbz = cl.nb > 0u ? cl.nb : 1u; int tp = allow_sub || any_dvl;
    uint64_t *wif = (uint64_t *)skl2_xcalloc(nw * words, sizeof(uint64_t)), *wlive = (uint64_t *)skl2_xmalloc(pwords * sizeof(uint64_t));
    uint64_t *wpend = (uint64_t *)skl2_xcalloc(pwords, sizeof(uint64_t)), *wpin_in = tp ? (uint64_t *)skl2_xcalloc(nbz * pwords, sizeof(uint64_t)) : NULL;
    RegSet *fif = (RegSet *)skl2_xcalloc(nw, sizeof(RegSet)), *pin_in = tp ? (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet)) : NULL;
    if (tp) build_pend_in(kc, &cl, sr, (const uint32_t (*)[6])slot_uf, (const uint8_t (*)[6])slot_off, step_l, sh, !allow_sub, dead_pre, words, pin_in, wpin_in);
    int32_t (*cp_peer)[32] = (int32_t (*)[32])skl2_xmalloc(nw * sizeof(*cp_peer));
    memset(cp_peer, 0xFF, nw * sizeof(*cp_peer));
    for (size_t b = 0u; b < cl.nb; ++b) {
        typedef struct { uint32_t id; uint8_t is_w, rem; } WarAct;
        WarAct act[512]; size_t na = 0u;
        RegSet pend; rset_clear(&pend);
        if (tp) { pend = pin_in[b]; memcpy(wpend, &wpin_in[b * pwords], pwords * sizeof(uint64_t)); }
        for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i) {
            CodeOp *op = kc->ops[i]; const OpSlotRec *s = &sr[i];
            if (op->kind == OP_LABEL || (op->kind == OP_MOV_R && op->a == op->b && op->pred == ISA_PT)) continue;
            for (uint8_t k = 0u; k < s->n; ++k) {
                if (!s->wr[k] || s->r[k] >= 255u) continue;
                if (slot_uf[i][k]) {
                    uint32_t w = slot_uf[i][k] - 1u; uint8_t uw = sh ? s->w[k] : 1u;
                    for (uint8_t u = 0u; u < uw; ++u) {
                        uint8_t off = (uint8_t)((slot_off[i][k] + u) & lmask);
                        if (tp) {
                            rset_or_lane(&fif[w], &pend, step_l, off);
                            const uint64_t *wpo = &wpend[(size_t)off * words];
                            for (size_t wi = 0u; wi < words; ++wi) for (uint64_t m = wpo[wi]; m != 0u; m &= m - 1u) {
                                uint32_t lw = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m);
                                if (w_orig[lw] != w_orig[w]) wif[w * words + (lw >> 6u)] |= (1ull << (lw & 63u)); } }
                        for (size_t j = 0u; j < na; ++j) {
                            if (act[j].is_w) { if ((act[j].id & lmask) == off && w_orig[act[j].id >> sh] != w_orig[w]) wif[w * words + ((act[j].id >> sh) >> 6u)] |= (1ull << ((act[j].id >> sh) & 63u)); }
                            else if ((act[j].id & lmask) == off) rset_add(&fif[w], act[j].id); } }
                } else for (uint8_t u = 0u; u < s->w[k]; ++u) {
                    uint32_t f = (uint32_t)s->r[k] + u; uint8_t off = (uint8_t)(f & lmask);
                    for (size_t j = 0u; j < na; ++j) if (act[j].is_w && (act[j].id & lmask) == off) rset_add(&fif[act[j].id >> sh], f);
                    if (tp) { const uint64_t *wpo = &wpend[(size_t)off * words];
                        for (size_t wi = 0u; wi < words; ++wi) for (uint64_t m = wpo[wi]; m != 0u; m &= m - 1u) rset_add(&fif[(wi << 6u) + (uint32_t)__builtin_ctzll(m)], f); } } }
            size_t wa = 0u;
            for (size_t j = 0u; j < na; ++j) if (--act[j].rem > 0u) act[wa++] = act[j];
            na = wa;
            if (op->var_lat || op->pipe == PIPE_MMA || !rset_empty(&op->mem_addr_reads)) {
                uint8_t wd = op->pipe == PIPE_MMA ? (((!allow_sub && tw < 4u) || op->kind == OP_HMMA) ? 10u : 18u) : 6u;
                int ao = !(op->var_lat || op->pipe == PIPE_MMA);
                for (uint8_t k = 0u; k < s->n; ++k) {
                    if (s->wr[k] || s->r[k] >= 255u || (ao && !rset_has(&op->mem_addr_reads, s->r[k]))) continue;
                    if (slot_uf[i][k]) for (uint8_t u = 0u; u < (sh ? s->w[k] : 1u) && na < 512u; ++u) act[na++] = (WarAct){((slot_uf[i][k] - 1u) << sh) + ((slot_off[i][k] + u) & lmask), 1u, wd};
                    else for (uint8_t u = 0u; u < s->w[k] && na < 512u; ++u) act[na++] = (WarAct){(uint32_t)s->r[k] + u, 0u, wd}; } }
            if (tp) pend_step_op(op, s, slot_uf[i], slot_off[i], step_l, sh, !allow_sub, (uint8_t)(dead_pre[i] & 2u), &pend, wpend, words); }
        RegSet flive = cl.lout[b]; memset(wlive, 0, pwords * sizeof(uint64_t));
        for (uint32_t r = 0u; r < 255u; r += tw)
            if (elig[r] && exit_uf[b][r]) {
                uint32_t wb = uf_web[uf_find(uf_p, exit_uf[b][r])];
                if (wb != ~0u) for (uint8_t u = 0u; u < tw; ++u) if (rset_has(&flive, r + u)) {
                    rset_del(&flive, r + u); wlive[(size_t)(u & lmask) * words + (wb >> 6u)] |= (1ull << (wb & 63u)); } }
        for (size_t ri = cl.bb_e[b]; ri > cl.bb_s[b]; --ri) {
            size_t i = ri - 1u; CodeOp *op = kc->ops[i]; const OpSlotRec *s = &sr[i];
            if (op->kind == OP_MOV_R && op->a == op->b) { continue; }
            int msc = s->n == 2u && (sh ? (op->kind == OP_MOV_R && op->pred == ISA_PT && slot_uf[i][0] && slot_uf[i][1] && slot_off[i][0] == slot_off[i][1])
                                        : is_unit_mov_copy(kc, cl.bb_s[b], cl.bb_e[b], i, tw, dead_pre, (const uint32_t (*)[6])slot_uf, (const uint8_t (*)[6])slot_off));
            uint32_t mdw = msc ? slot_uf[i][0] - 1u : 0u, msw = msc ? slot_uf[i][1] - 1u : 0u;
            if (msc && mdw != msw) { cp_add_peer(cp_peer, mdw, msw); cp_add_peer(cp_peer, msw, mdw); }
            int rd_hz = op->var_lat || (allow_sub && op->pipe == PIPE_MMA) || !rset_empty(&op->mem_addr_reads);
            for (uint8_t k = 0u; k < s->n; ++k) {
                if (!s->wr[k] || s->r[k] >= 255u) continue;
                if (slot_uf[i][k]) {
                    uint32_t w = slot_uf[i][k] - 1u; uint8_t uw = sh ? s->w[k] : 1u; uint64_t *dw = &wif[w * words];
                    for (uint8_t u = 0u; u < uw; ++u) {
                        uint8_t off = (uint8_t)((slot_off[i][k] + u) & lmask);
                        rset_or_lane(&fif[w], &flive, step_l, off);
                        const uint64_t *wlo = &wlive[(size_t)off * words];
                        uint64_t msw_k = msc ? (dw[msw >> 6u] & (1ull << (msw & 63u))) : 0u;
                        for (size_t wi = 0u; wi < words; ++wi) dw[wi] |= wlo[wi];
                        if (msc) dw[msw >> 6u] = (dw[msw >> 6u] & ~(1ull << (msw & 63u))) | msw_k;
                        for (uint8_t rk = 0u; rk < s->n; ++rk) if (s->r[rk] < 255u && (s->wr[rk] ? rk != k : rd_hz))
                            for (uint8_t ru = 0u; ru < s->w[rk]; ++ru) {
                                if (slot_uf[i][rk]) { if (((slot_off[i][rk] + ru) & lmask) == off) dw[(slot_uf[i][rk] - 1u) >> 6u] |= (1ull << ((slot_uf[i][rk] - 1u) & 63u)); }
                                else if (((s->r[rk] + ru) & lmask) == off) rset_add(&fif[w], (uint32_t)s->r[rk] + ru); } }
                } else for (uint8_t u = 0u; u < s->w[k]; ++u) {
                    uint32_t f = (uint32_t)s->r[k] + u; uint8_t off = (uint8_t)(f & lmask);
                    const uint64_t *wlo = &wlive[(size_t)off * words];
                    for (size_t wi = 0u; wi < words; ++wi) for (uint64_t m = wlo[wi]; m != 0u; m &= m - 1u) rset_add(&fif[(wi << 6u) + (uint32_t)__builtin_ctzll(m)], f);
                    for (uint8_t rk = 0u; rk < s->n; ++rk) if (slot_uf[i][rk] && (s->wr[rk] ? rk != k : rd_hz))
                        for (uint8_t ru = 0u; ru < s->w[rk]; ++ru) if (((slot_off[i][rk] + ru) & lmask) == off) rset_add(&fif[slot_uf[i][rk] - 1u], f); } }
            for (uint8_t k = 0u; k < s->n; ++k) if (s->wr[k] && s->r[k] < 255u) {
                if (slot_uf[i][k]) {
                    uint32_t w = slot_uf[i][k] - 1u, wi = w >> 6u; uint64_t mask = ~(1ull << (w & 63u));
                    if (op->pred == ISA_PT && (sh || s->w[k] == tw))
                        for (uint8_t u = 0u; u < (sh ? s->w[k] : 1u); ++u) wlive[(size_t)((slot_off[i][k] + u) & lmask) * words + wi] &= mask;
                    if ((dead_pre[i] & 1u) != 0u) for (uint8_t u = 0u; u < step_l; ++u) wlive[(size_t)u * words + wi] &= mask;
                } else if (op->pred == ISA_PT) for (uint8_t u = 0u; u < s->w[k]; ++u) rset_del(&flive, (uint32_t)s->r[k] + u); }
            for (uint8_t k = 0u; k < s->n; ++k) if (!s->wr[k] && s->r[k] < 255u) {
                if (slot_uf[i][k]) { uint32_t w = slot_uf[i][k] - 1u, wi = w >> 6u; uint64_t bit = 1ull << (w & 63u);
                    for (uint8_t u = 0u; u < (sh ? s->w[k] : 1u); ++u) wlive[(size_t)((slot_off[i][k] + u) & lmask) * words + wi] |= bit; }
                else for (uint8_t u = 0u; u < s->w[k]; ++u) rset_add(&flive, (uint32_t)s->r[k] + u); } } }
    symmetrize_wif(wif, nw, words);
    uint32_t *c_par = (uint32_t *)skl2_xmalloc(nw * sizeof(*c_par));
    for (uint32_t w = 0u; w < nw; ++w) c_par[w] = w;
    if (coal_lim > 0u && !untangle_q) coalesce_web_copies(nw, words, tw, coal_arg, allow_sub, used, pin, quad, pair, wif, fif, cp_peer, w_orig, c_par);
    uint32_t cnt_r[256] = {0}, off_r[256] = {0}, *ord = (uint32_t *)skl2_xmalloc(nw * sizeof(*ord));
    uint8_t *w_key = (uint8_t *)skl2_xmalloc(nw);
    for (uint32_t w = 0u; w < nw; ++w) {
        if (by_deg == 0) w_key[w] = w_orig[w];
        else if (by_deg == 2) w_key[w] = (uint8_t)(255u - w_orig[w]);
        else { uint32_t d = 0u; for (int k = 0; k < 4; ++k) d += (uint32_t)__builtin_popcountll(fif[w].w[k]); for (size_t wi = 0u; wi < words; ++wi) d += (uint32_t)__builtin_popcountll(wif[w * words + wi]) * tw; w_key[w] = (uint8_t)(255u - (d > 255u ? 255u : d)); }
        cnt_r[w_key[w]]++; }
    for (uint32_t r = 1u; r < 256u; ++r) off_r[r] = off_r[r - 1u] + cnt_r[r - 1u];
    for (uint32_t w = 0u; w < nw; ++w) ord[off_r[w_key[w]]++] = w;
    skl2_xfree(w_key); int16_t *wcol = (int16_t *)skl2_xmalloc(nw * sizeof(*wcol)); memset(wcol, 0xFF, nw * sizeof(*wcol)); int chg = 0, abort_col = 0;
    for (uint32_t oi = 0u; oi < nw; ++oi) {
        uint32_t w = ord[oi], r = w_orig[w]; if (c_par[w] != w) continue;
        RegSet blk = fif[w]; int chosen = -1;
        for (size_t wi = 0u; wi < words; ++wi) for (uint64_t m = wif[w * words + wi]; m != 0u; m &= m - 1u) { uint32_t nb = (uint32_t)(wi << 6u) + (uint32_t)__builtin_ctzll(m); if (wcol[nb] >= 0) for (uint8_t u = 0u; u < tw; ++u) rset_add(&blk, (uint32_t)wcol[nb] + u); }
        for (int pk = 0; pk < 32 && chosen < 0; ++pk) { int32_t p = cp_peer[w][pk] >= 0 ? (int32_t)uf_find(c_par, (uint32_t)cp_peer[w][pk]) : -1; if (p >= 0 && wcol[p] >= 0 && (uint32_t)wcol[p] <= r && cand_ok_tw((uint32_t)wcol[p], tw, allow_sub, used, pin, quad, pair, &blk)) chosen = wcol[p]; }
        for (uint32_t t = 0u; chosen < 0 && t <= r; t += tw) if (cand_ok_tw(t, tw, allow_sub, used, pin, quad, pair, &blk)) chosen = (int)t;
        if (chosen < 0 && untangle_q && quad[r & ~3u] && !unit_in_rset(&blk, r, tw)) chosen = (int)r;
        for (uint32_t t = 0u; chosen < 0 && t + tw <= old_lim; t += tw) if (cand_ok_tw(t, tw, allow_sub, used, pin, quad, pair, &blk)) chosen = (int)t;
        if (chosen < 0) { if (allow_sub || (untangle_q && unit_in_rset(&blk, r, tw))) { abort_col = 1; break; } chosen = (int)r; }
        wcol[w] = (int16_t)chosen; }
    for (uint32_t w = 0u; w < nw && !abort_col; ++w) { if (c_par[w] != w) wcol[w] = wcol[uf_find(c_par, w)]; if (wcol[w] >= 0 && (uint32_t)wcol[w] != orig_r[w]) chg = 1; }
    if (chg && !abort_col) { for (size_t i = 0u; i < kc->op_len; ++i) { OpGprSlot sl[6]; size_t n = op_gpr_operands(kc->ops[i], sl); for (size_t k = 0u; k < n; ++k) if (slot_uf[i][k]) *sl[k].reg = (uint32_t)wcol[slot_uf[i][k] - 1u] + slot_off[i][k]; } finish_op_slots(kc); }
    skl2_xfree(c_par); skl2_xfree(orig_r); skl2_xfree(pin_in); skl2_xfree(wpin_in); skl2_xfree(wpend); skl2_xfree(wcol); skl2_xfree(ord); skl2_xfree(cp_peer); skl2_xfree(fif); skl2_xfree(wlive); skl2_xfree(wif);
    skl2_xfree(w_orig); skl2_xfree(uf_web); skl2_xfree(slot_off); skl2_xfree(slot_uf); skl2_xfree(exit_uf); skl2_xfree(ent_uf); skl2_xfree(uf_r); skl2_xfree(uf_p); skl2_xfree(dead_pre); cfg_free_liveness(&cl); skl2_xfree(sr); return chg && !abort_col; }
static void apply_gpr_remap(KernelCompiler *kc, const uint8_t remap[256]) {
    for (size_t i = 0u; i < kc->op_len; ++i) { OpGprSlot sl[6]; size_t n = op_gpr_operands(kc->ops[i], sl); for (size_t k = 0u; k < n; ++k) if (*sl[k].reg < 255u) *sl[k].reg = remap[*sl[k].reg]; }
    finish_op_slots(kc); }
static int opt_defrag_units(KernelCompiler *kc, uint32_t step) {
    uint8_t u0[256] = {0}, pin[256] = {0}, q0[256] = {0}, pr0[256] = {0}, remap[256]; int moved = 0;
    for (uint32_t r = 0u; r < 256u; ++r) remap[r] = (uint8_t)r;
    scan_gpr_widths(kc, u0, pin, q0, pr0);
    for (uint32_t t = 0u, q = 256u - step; t < q; q -= step) {
        if (!(step == 4u ? q0[q] : (pr0[q] && !q0[q & ~3u])) || unit_pinned(pin, q, step)) continue;
        while (t < q && (q0[t & ~3u] || (step == 2u && pr0[t]) || unit_pinned(pin, t, step))) t += step;
        if (t >= q) break;
        for (uint32_t w = 0u; w < step; ++w) { remap[q + w] = (uint8_t)(t + w); remap[t + w] = (uint8_t)(q + w); }
        t += step; moved = 1; }
    if (moved) apply_gpr_remap(kc, remap);
    return moved; }
typedef struct OpSnap { CodeOp **p, *o; size_t len; uint64_t ur_used, ur_ever; } OpSnap;
static OpSnap snap_ops(const KernelCompiler *kc) { size_t n = kc->op_len > 0u ? kc->op_len : 1u; OpSnap s = { (CodeOp **)skl2_xmalloc(n * sizeof(CodeOp *)), (CodeOp *)skl2_xmalloc(n * sizeof(CodeOp)), kc->op_len, kc->ur_used, kc->ur_ever }; for (size_t i = 0u; i < kc->op_len; ++i) { s.p[i] = kc->ops[i]; s.o[i] = *kc->ops[i]; } return s; }
static void restore_ops(KernelCompiler *kc, const OpSnap *s) { kc->op_len = s->len; kc->ur_used = s->ur_used; kc->ur_ever = s->ur_ever; for (size_t i = 0u; i < s->len; ++i) { *s->p[i] = s->o[i]; kc->ops[i] = s->p[i]; } }
static uint64_t kc_mutable_urs(const KernelCompiler *kc, size_t ins_pos) {
    uint64_t u1 = 0ull, u2 = 0ull, bw = 0ull;
    for (size_t i = 0u; i < kc->op_len; ++i) { u2 |= u1 & kc->ops[i]->uwrites; u1 |= kc->ops[i]->uwrites; if (i >= ins_pos) bw |= kc->ops[i]->uwrites; }
    return bw | u2; }
static void free_snap(OpSnap *s) { skl2_xfree(s->p); skl2_xfree(s->o); }
static int ops_eq(const KernelCompiler *kc, const OpSnap *s) { if (kc->op_len != s->len) return 0; for (size_t i = 0u; i < s->len; ++i) { if (memcmp(kc->ops[i], &s->o[i], sizeof(CodeOp)) != 0) return 0; } return 1; }
static uint32_t kc_used_regs(const KernelCompiler *kc, int *out_mr) { int mr = (int)max_used_gpr_lim(kc) - 1; if (out_mr != NULL) { *out_mr = mr; } uint32_t br = (uint32_t)(mr + 1) + 2u; return ((br > 16u ? br : 16u) + 1u) & ~1u; }
static uint32_t sm121_cta_occ(uint32_t threads, uint32_t regs, uint32_t smem_bytes) {
    uint32_t warps = (threads + 31u) / 32u, blocks = 48u / (warps ? warps : 1u) < 24u ? 48u / (warps ? warps : 1u) : 24u;
    if (threads == 0u || warps > 48u) return 0u;
    if (regs != 0u) { uint32_t pw = ((regs * 32u) + 255u) & ~255u, rb = 65536u / pw / warps; if (rb < blocks) blocks = rb; }
    if (smem_bytes != 0u) { uint32_t pb = (smem_bytes + 127u) & ~127u, sb = pb <= 101376u ? 101376u / pb : 0u; if (sb < blocks) blocks = sb; }
    return blocks; }
static void opt_compact_regs(KernelCompiler *kc, int allow_sub) {
    if (kc->op_len == 0u) return;
    if (allow_sub) {
        OpSnap s0 = snap_ops(kc); uint8_t su[256] = {0}, spin[256] = {0}, sq0[256] = {0}, spr0[256] = {0}; int any_q = 0;
        scan_gpr_widths(kc, su, spin, sq0, spr0);
        for (uint32_t q = 0u; q < 252u; q += 4u) if (sq0[q] && !unit_pinned(spin, q, 4u)) any_q = 1;
        for (int it = 0; it < 2; ++it) { int c = opt_compact_webs(kc, 2u, 1, 0, 0, 0u); c |= opt_compact_webs(kc, 1u, 1, 0, 0, 0u); if (!c) break; }
        uint32_t r0 = kc_used_regs(kc, NULL);
        if (r0 > 16u) {
            OpSnap sb = snap_ops(kc), sq = {0}, sp = {0}; restore_ops(kc, &s0);
            int hq = opt_defrag_units(kc, 4u), hp;
            if (hq) { (void)opt_compact_webs(kc, 4u, 0, 0, 0, 0u); sq = snap_ops(kc); }
            hp = opt_defrag_units(kc, 2u); if (hp) sp = snap_ops(kc);
            for (int b = 0; b < 3; ++b) {
                if ((b == 1 && !hq) || (b == 2 && !hp)) continue;
                int near = r0 > kc->kdef->regs || sm121_cta_occ(kc->kdef->block, 16u, kc->smem_bytes) > sm121_cta_occ(kc->kdef->block, r0, kc->smem_bytes);
                if (b == 2 && !near) break;
                const OpSnap *bs = b == 0 ? &s0 : (b == 1 ? &sq : &sp);
                for (int as = 1; as <= 2; ++as)
                    for (int md = b ? 0 : 1; md <= (b == 1 && !near ? 0 : 2); ++md) {
                        restore_ops(kc, bs);
                        if (md > 0) { (void)opt_compact_webs(kc, 2u, as, 0, md, 0u); (void)opt_compact_webs(kc, 1u, as, 0, md, 0u); }
                        int do_qt = near && any_q; OpSnap sa = do_qt ? snap_ops(kc) : (OpSnap){0}, sb0 = {0};
                        int cr0 = opt_compact_webs(kc, 2u, as, 0, 0, 0u); cr0 |= opt_compact_webs(kc, 1u, as, 0, 0, 0u);
                        if (do_qt && cr0) sb0 = snap_ops(kc);
                        if (cr0) { (void)opt_compact_webs(kc, 2u, as, 0, 0, 0u); (void)opt_compact_webs(kc, 1u, as, 0, 0, 0u); }
                        uint32_t rm = kc_used_regs(kc, NULL);
                        if (rm < r0) { free_snap(&sb); sb = snap_ops(kc); r0 = rm; }
                        if (!do_qt) continue;
                        int qch = 0;
                        if (md > 0) { restore_ops(kc, bs); qch = opt_compact_webs(kc, 4u, as, 0, md, 0u); if (qch) { (void)opt_compact_webs(kc, 2u, as, 0, md, 0u); (void)opt_compact_webs(kc, 1u, as, 0, md, 0u); } }
                        if (!qch) restore_ops(kc, &sa);
                        int cq = opt_compact_webs(kc, 4u, as, 0, 0, 0u); qch |= cq;
                        if (qch) {
                            int cr = opt_compact_webs(kc, 2u, as, 0, 0, 0u); cr |= opt_compact_webs(kc, 1u, as, 0, 0, 0u);
                            if (cq | cr) { (void)opt_compact_webs(kc, 4u, as, 0, 0, 0u); (void)opt_compact_webs(kc, 2u, as, 0, 0, 0u); (void)opt_compact_webs(kc, 1u, as, 0, 0, 0u); }
                        } else if (cr0) {
                            restore_ops(kc, &sb0); qch = opt_compact_webs(kc, 4u, as, 0, 0, 0u);
                            if (qch) { (void)opt_compact_webs(kc, 2u, as, 0, 0, 0u); (void)opt_compact_webs(kc, 1u, as, 0, 0, 0u); } }
                        if (qch) { rm = kc_used_regs(kc, NULL); if (rm < r0) { free_snap(&sb); sb = snap_ops(kc); r0 = rm; } }
                        free_snap(&sa); if (cr0) free_snap(&sb0); } }
            if (hq) free_snap(&sq);
            if (hp) free_snap(&sp);
            restore_ops(kc, &sb); free_snap(&sb); }
        if (kc->opt_mode >= 2) {
            uint32_t occ0 = sm121_cta_occ(kc->kdef->block, r0, kc->smem_bytes), gcap = r0 >= 128u ? 255u : (r0 + 8u), rmax = r0, cap_r = gcap < (kc->kdef->regs > r0 ? kc->kdef->regs : r0) ? gcap : (kc->kdef->regs > r0 ? kc->kdef->regs : r0);
            for (uint32_t r = r0 + 2u; r <= cap_r && r <= SKL2_REG_LIMIT; r += 2u) { if (sm121_cta_occ(kc->kdef->block, r, kc->smem_bytes) < occ0) break; rmax = r; }
            uint32_t clim = rmax >= 4u ? rmax - 2u : 0u;
            if (clim > 0u) {
                OpSnap sbase = snap_ops(kc), sbest = snap_ops(kc); size_t best_mv = 0u; uint32_t best_r = r0;
                for (size_t i = 0u; i < kc->op_len; ++i) if (kc->ops[i]->kind == OP_MOV_R && kc->ops[i]->a != kc->ops[i]->b) best_mv++;
                for (int md = 0; md < 3 && best_mv > 0u; ++md) {
                    uint32_t ca = clim | (md > 0 ? 0x10000u : 0u); int bd = md == 2 ? 1 : 0; restore_ops(kc, &sbase);
                    (void)opt_compact_webs(kc, 4u, 2, 0, bd, ca); (void)opt_compact_webs(kc, 2u, 2, 0, bd, ca); (void)opt_compact_webs(kc, 1u, 2, 0, bd, ca);
                    uint32_t rc = kc_used_regs(kc, NULL); size_t mv = 0u;
                    for (size_t i = 0u; i < kc->op_len; ++i) if (kc->ops[i]->kind == OP_MOV_R && kc->ops[i]->a != kc->ops[i]->b) mv++;
                    if (rc <= rmax && sm121_cta_occ(kc->kdef->block, rc, kc->smem_bytes) >= occ0 && (r0 >= 128u || rc <= r0 || (mv < best_mv && best_mv - mv >= (size_t)((rc - r0) >> 1u))) && (mv < best_mv || (mv == best_mv && rc < best_r))) { free_snap(&sbest); sbest = snap_ops(kc); best_mv = mv; best_r = rc; } }
                restore_ops(kc, &sbest); free_snap(&sbest); free_snap(&sbase); } }
        free_snap(&s0); return; }
    (void)opt_compact_webs(kc, 2u, 0, 0, 0, 0u); (void)opt_compact_webs(kc, 1u, 0, 0, 0, 0u);
    uint8_t u0[256] = {0}, p0[256] = {0}, q0[256] = {0}, pr0[256] = {0}; int any_qp = 0; scan_gpr_widths(kc, u0, p0, q0, pr0);
    for (uint32_t q = 0u; q < 252u; q += 4u) if (q0[q] && (pr0[q] || pr0[q + 2u])) any_qp = 1;
    if (!any_qp) return;
    uint32_t lim0 = max_used_gpr_lim(kc); OpSnap sn = snap_ops(kc); (void)opt_compact_webs(kc, 2u, 0, 1, 0, 0u);
    int ok = opt_compact_webs(kc, 4u, 0, 0, 0, 0u); if (ok) { (void)opt_compact_webs(kc, 2u, 0, 0, 0, 0u); (void)opt_compact_webs(kc, 1u, 0, 0, 0, 0u); }
    if (!ok || max_used_gpr_lim(kc) >= lim0) restore_ops(kc, &sn);
    free_snap(&sn); }
static int opt_mov_i_hoistable(KernelCompiler *kc, size_t i, size_t be, const uint32_t tot_reads[256]) {
    CodeOp *op = kc->ops[i]; int killed = 0; uint32_t rd = op->a, lr = 0u;
    int ok_k = (op->kind == OP_MOV_I && op->imm != 0u) || (op->kind == OP_LDC && op->c == 32u && op->d == ISA_RZ);
    if (!ok_k || op->pred != ISA_PT || op->forced_wait != 0u || op->a >= 255u) return 0;
    for (size_t k = i + 1u; k < be; ++k) {
        CodeOp *u = kc->ops[k];
        if (rset_has(&u->reads, rd)) {
            if (u->pred != ISA_PT && rset_has(&u->writes, rd)) return 0;
            OpGprSlot sl[6]; size_t sn = op_gpr_operands(u, sl); int hit = 0, bad = 0;
            for (size_t s = 0u; s < sn; ++s) if (!sl[s].is_wr && *sl[s].reg < 255u) {
                if (*sl[s].reg == rd && sl[s].width == 1u) hit = 1;
                else if (rd >= *sl[s].reg && rd < *sl[s].reg + sl[s].width) bad = 1; }
            if (!hit || bad) return 0;
            lr++; }
        if (rset_has(&u->writes, rd)) { if (u->pred != ISA_PT) return 0; killed = 1; break; }
        if (u->is_exit && u->pred == ISA_PT) { killed = 1; break; } }
    return lr >= 1u && (op->kind != OP_MOV_I || killed || lr == tot_reads[rd]); }
static int opt_ldc64_step(CodeOp *u, uint32_t rd, uint32_t fr, int do_rw, int *k0, int *k1, uint32_t *lr0, uint32_t *lr1) {
    OpGprSlot sl[6]; size_t sn = op_gpr_operands(u, sl);
    if (fr < 254u && (rset_has(&u->writes, fr) || rset_has(&u->writes, fr + 1u))) return 0;
    if (u->pred != ISA_PT && (rset_has(&u->writes, rd) || rset_has(&u->writes, rd + 1u))) return 0;
    if (rset_has(&u->reads, rd) || rset_has(&u->reads, rd + 1u)) {
        int m0 = 0, m1 = 0;
        for (size_t s = 0u; s < sn; ++s) {
            if (sl[s].is_wr || *sl[s].reg >= 255u) continue;
            uint32_t r = *sl[s].reg, w = sl[s].width;
            if (r == rd && w == 2u && !*k0 && !*k1) { m0 = m1 = 1; (*lr0)++; (*lr1)++; if (do_rw) *sl[s].reg = fr; }
            else if (r == rd && w == 1u && !*k0) { m0 = 1; (*lr0)++; if (do_rw) *sl[s].reg = fr; }
            else if (r == rd + 1u && w == 1u && !*k1) { m1 = 1; (*lr1)++; if (do_rw) *sl[s].reg = fr + 1u; }
            else if (r < rd + 2u && r + w > rd && !((r == rd && *k0 && (w == 1u || *k1)) || (r == rd + 1u && w == 1u && *k1))) return 0; }
        if ((!*k0 && rset_has(&u->reads, rd) && !m0) || (!*k1 && rset_has(&u->reads, rd + 1u) && !m1)) return 0;
        if (do_rw) opt_refresh_slots_rw(u, sl, sn); }
    if (rset_has(&u->writes, rd)) { if (u->pred != ISA_PT) return 0; *k0 = 1; }
    if (rset_has(&u->writes, rd + 1u)) { if (u->pred != ISA_PT) return 0; *k1 = 1; }
    return 1; }
static uint8_t opt_const_hoist_kind(KernelCompiler *kc, size_t i, size_t be, const uint32_t tot_reads[256]) {
    CodeOp *op = kc->ops[i];
    if (op->kind == OP_LDC && op->c == 64u && op->d == ISA_RZ && op->pred == ISA_PT && op->forced_wait == 0u && op->a < 254u && (op->a & 1u) == 0u) {
        int k0 = 0, k1 = 0; uint32_t lr0 = 0u, lr1 = 0u, rd = op->a;
        for (size_t k = i + 1u; k < be && !(k0 && k1); ++k) if (!opt_ldc64_step(kc->ops[k], rd, 255u, 0, &k0, &k1, &lr0, &lr1)) return 0u;
        return (lr0 + lr1 > 0u && (k0 || lr0 == tot_reads[rd]) && (k1 || lr1 == tot_reads[rd + 1u])) ? 2u : 0u; }
    return opt_mov_i_hoistable(kc, i, be, tot_reads) ? 1u : 0u; }
static uint32_t opt_cliff_reg_cap(KernelCompiler *kc, RegSet *used_r, int mode) {
    rset_clear(used_r);
    for (size_t i = 0u; i < kc->op_len; ++i) { rset_or(used_r, &kc->ops[i]->reads); rset_or(used_r, &kc->ops[i]->writes); }
    uint32_t need = kc_used_regs(kc, NULL), max_bud = ((kc->kdef->regs > need ? kc->kdef->regs : need) + 1u) & ~1u;
    uint32_t occ0 = sm121_cta_occ(kc->kdef->block, need, kc->smem_bytes), bud = need, dmax = mode >= 2 ? 2u : 24u, lo = need > 16u + dmax ? need - dmax : 16u;
    if (need > 16u && sm121_cta_occ(kc->kdef->block, lo, kc->smem_bytes) > occ0) {
        for (uint32_t r = need - 2u; r >= lo; r -= 2u) if (sm121_cta_occ(kc->kdef->block, r, kc->smem_bytes) > occ0) { bud = r; break; }
    } else for (uint32_t r = need + 2u; r <= max_bud; r += 2u) { if (sm121_cta_occ(kc->kdef->block, r, kc->smem_bytes) < occ0) break; bud = r; }
    return bud >= 4u ? (bud - 2u < SKL2_REG_LIMIT ? bud - 2u : SKL2_REG_LIMIT) : 0u; }
static void opt_hoist_const_movs(KernelCompiler *kc, const uint32_t tot_reads[256], int mode) {
    if (kc->op_len < 3u || kc->ops[0]->is_exit || kc->ops[0]->is_branch || kc->ops[0]->kind == OP_LABEL) return;
    RegSet used_r; uint32_t cap = opt_cliff_reg_cap(kc, &used_r, mode), cur_need = kc_used_regs(kc, NULL);
    size_t max_sel = cur_need >= 216u ? 10u : (cur_need >= 184u ? 20u : 44u), max_imm = (mode >= 3 && cur_need >= 200u) ? 28u : max_sel;
    uint8_t *in_loop = (uint8_t *)skl2_xcalloc(kc->op_len, 1u), *elig = (uint8_t *)skl2_xcalloc(kc->op_len, 1u);
    size_t *bend = (size_t *)skl2_xcalloc(kc->op_len, sizeof(size_t));
    Skl2Map lbl_pos; skl2_map_init(&lbl_pos);
    for (size_t i = 0u; i < kc->op_len; ++i) {
        if (kc->ops[i]->kind == OP_LABEL) skl2_map_set(&lbl_pos, kc->ops[i]->label, (void *)(uintptr_t)(i + 1u));
        else if (kc->ops[i]->kind == OP_BRA && kc->ops[i]->target_label != NULL) {
            size_t lp = (size_t)(uintptr_t)skl2_map_get(&lbl_pos, kc->ops[i]->target_label);
            if (lp > 0u && lp - 1u < i) for (size_t k = lp - 1u; k <= i; ++k) in_loop[k] = 1u; } }
    size_t ins_pos = 1u, bs = 0u;
    while (ins_pos < kc->op_len && is_prol_uni_op(kc->ops[ins_pos]->kind)) ins_pos++;
    uint64_t body_uwr = kc_mutable_urs(kc, ins_pos);
    for (size_t i = 0u; i <= kc->op_len; ++i) {
        if (i < kc->op_len && kc->ops[i]->kind != OP_LABEL && kc->ops[i]->kind != OP_BRA && !kc->ops[i]->is_exit && kc->ops[i]->kind != OP_BSYNC) { continue; }
        size_t end = (i < kc->op_len && (kc->ops[i]->kind == OP_BRA || kc->ops[i]->kind == OP_EXIT)) ? (i + 1u) : i;
        for (size_t k = bs > ins_pos ? bs : ins_pos; k < end; ++k) {
            CodeOp *ok = kc->ops[k]; bend[k] = end;
            if (ok->kind == OP_MOV_U && ok->pred == ISA_PT && ok->forced_wait == 0u && ok->a < 255u && ok->b < 63u && (body_uwr & (1ull << ok->b)) == 0u) {
                CodeOp *on = (k + 1u < end) ? kc->ops[k + 1u] : NULL;
                if (on != NULL && on->kind == OP_MOV_U && on->pred == ISA_PT && on->forced_wait == 0u && ok->a < 254u && (ok->a & 1u) == 0u && on->a == ok->a + 1u && (ok->b & 1u) == 0u && on->b == ok->b + 1u && (body_uwr & (1ull << on->b)) == 0u) {
                    elig[k] = 4u; bend[k + 1u] = end; elig[++k] = 0u;
                } else { elig[k] = 3u; }
            } else { elig[k] = opt_const_hoist_kind(kc, k, end, tot_reads); } }
        bs = i + 1u; }
    typedef struct { uint8_t kind, fr; uint32_t key, cnt, lcnt, sc; } ImmCand;
    ImmCand tab[80]; size_t nt = 0u;
    for (size_t i = ins_pos; i < kc->op_len; ++i) {
        if (!elig[i]) { continue; }
        uint8_t kd = elig[i] >= 2u ? elig[i] : (uint8_t)(kc->ops[i]->kind == OP_LDC ? 1u : 0u);
        uint32_t kv = kd ? kc->ops[i]->b : kc->ops[i]->imm; size_t ti = nt;
        for (size_t t = 0u; t < nt; ++t) { if (tab[t].kind == kd && tab[t].key == kv) { ti = t; break; } }
        if (ti == nt) { if (nt >= 80u) { continue; } tab[nt++] = (ImmCand){kd, 0xFFu, kv, 0u, 0u, 0u}; }
        tab[ti].cnt++; if (in_loop[i]) { tab[ti].lcnt++; } }
    size_t cand_n = 0u, sel = 0u;
    for (size_t t = 0u; t < nt; ++t) {
        if (tab[t].lcnt == 0u && tab[t].cnt < 2u) { continue; }
        uint32_t w = (tab[t].kind == 2u || tab[t].kind == 4u) ? 6u : (tab[t].kind == 1u ? 4u : 3u);
        tab[cand_n] = tab[t]; tab[cand_n++].sc = w * tab[t].cnt + 4u * w * tab[t].lcnt; }
    for (size_t a = 0u; a < cand_n; ++a) { for (size_t b = a + 1u; b < cand_n; ++b) { if (tab[b].sc > tab[a].sc) { ImmCand tmp = tab[a]; tab[a] = tab[b]; tab[b] = tmp; } } }
    size_t ldc_sel = 0u;
    for (size_t t = 0u; t < cand_n && sel < max_imm; ++t) {
        if (tab[t].kind >= 3u && sel >= max_sel) { continue; }
        if ((tab[t].kind == 1u || tab[t].kind == 2u) && ldc_sel >= (mode >= 3 ? 24u : 8u)) { continue; }
        int cov = 0; if (tab[t].kind == 3u) { for (size_t s = 0u; s < sel; ++s) { if (tab[s].kind == 4u && (tab[t].key == tab[s].key || tab[t].key == tab[s].key + 1u)) { cov = 1; } } }
        if (cov) { continue; }
        uint32_t step = (tab[t].kind == 2u || tab[t].kind == 4u) ? 2u : 1u, need_w = step, chosen = 255u;
        for (uint32_t r = 0u; r + need_w <= cap; r += step) { if (!rset_has(&used_r, r) && (need_w == 1u || !rset_has(&used_r, r + 1u))) { chosen = r; break; } }
        if (chosen >= 255u) { continue; }
        rset_add(&used_r, chosen); if (need_w == 2u) { rset_add(&used_r, chosen + 1u); }
        if (tab[t].kind == 1u || tab[t].kind == 2u) { ldc_sel++; }
        tab[sel] = tab[t]; tab[sel++].fr = (uint8_t)chosen; }
    if (sel > 0u) {
        size_t old_len = kc->op_len, cm_n = 0u;
        for (size_t i = ins_pos; i < old_len; ++i) {
            CodeOp *op = kc->ops[i];
            if (elig[i] == 2u) {
                for (size_t c = 0u; c < sel; ++c) { if (tab[c].kind == 2u && tab[c].key == op->b) {
                    int k0 = 0, k1 = 0; uint32_t d0 = 0u, d1 = 0u, rd = op->a;
                    for (size_t k = i + 1u; k < bend[i] && !(k0 && k1); ++k) { (void)opt_ldc64_step(kc->ops[k], rd, tab[c].fr, 1, &k0, &k1, &d0, &d1); }
                    opt_set_mov(op, rd); break; } }
            } else if (elig[i] == 4u || elig[i] == 3u) {
                int hit_p = 0;
                if (elig[i] == 4u) { for (size_t c = 0u; c < sel; ++c) { if (tab[c].kind == 4u && tab[c].key == op->b) {
                    int k0 = 0, k1 = 0, ok64 = 1; uint32_t lr0 = 0u, lr1 = 0u, rd = op->a;
                    for (size_t k = i + 2u; ok64 && k < bend[i] && !(k0 && k1); ++k) ok64 = opt_ldc64_step(kc->ops[k], rd, 255u, 0, &k0, &k1, &lr0, &lr1);
                    if (ok64 && lr0 + lr1 > 0u && (k0 || lr0 == tot_reads[rd]) && (k1 || lr1 == tot_reads[rd + 1u])) {
                        k0 = k1 = 0; for (size_t k = i + 2u; k < bend[i] && !(k0 && k1); ++k) (void)opt_ldc64_step(kc->ops[k], rd, tab[c].fr, 1, &k0, &k1, &lr0, &lr1);
                        opt_set_mov(op, rd); opt_set_mov(kc->ops[i + 1u], rd + 1u);
                    } else { opt_set_mov(op, tab[c].fr); opt_set_mov(kc->ops[i + 1u], tab[c].fr + 1u); }
                    ++i; hit_p = 1; break; } } }
                if (!hit_p) { for (uint8_t h = 0u; h < (elig[i] == 4u ? 2u : 1u); ++h) {
                    CodeOp *oh = kc->ops[i + h];
                    for (size_t c = 0u; c < sel; ++c) {
                        if ((tab[c].kind == 3u && tab[c].key == oh->b) || (tab[c].kind == 4u && (oh->b == tab[c].key || oh->b == tab[c].key + 1u))) { opt_set_mov(oh, tab[c].fr + (oh->b - tab[c].key)); break; } } }
                    if (elig[i] == 4u) { ++i; } }
            } else if (elig[i] == 1u || ((op->kind == OP_LDC && op->c == 32u && op->d == ISA_RZ) && op->pred == ISA_PT && op->forced_wait == 0u && op->a < 255u)) {
                uint8_t kd = (uint8_t)(op->kind == OP_LDC ? 1u : 0u); uint32_t kv = kd ? op->b : op->imm;
                for (size_t c = 0u; c < sel; ++c) { if (tab[c].kind == kd && tab[c].key == kv) { opt_set_mov(op, tab[c].fr); break; } } } }
        CodeOp *cms[88];
        for (size_t c = 0u; c < sel; ++c) for (uint8_t w = 0u; w < (tab[c].kind == 4u ? 2u : 1u); ++w) {
            CodeOp *cm = alloc_code_op(kc->a, tab[c].kind >= 3u ? OP_MOV_U : (tab[c].kind ? OP_LDC : OP_MOV_I)); cm->a = tab[c].fr + w;
            if (tab[c].kind >= 3u) { cm->b = tab[c].key + w; op_add_ur(&cm->ureads, tab[c].key + w); } else if (tab[c].kind) { cm->b = tab[c].key; cm->c = tab[c].kind == 2u ? 64u : 32u; cm->d = ISA_RZ; cm->var_lat = 1u; } else cm->imm = tab[c].key;
            op_add_r(&cm->writes, tab[c].fr + w); if (tab[c].kind == 2u) op_add_r(&cm->writes, tab[c].fr + 1u);
            cms[cm_n++] = cm; }
        insert_ops_at(kc, ins_pos, cms, cm_n); }
    skl2_map_free(&lbl_pos); skl2_xfree(in_loop); skl2_xfree(elig); skl2_xfree(bend); }
enum { CFG_DOM_MAX = 1024, CFG_DOM_W = CFG_DOM_MAX / 64 };
static void cfg_compute_idom(const CfgLive *cl, uint64_t dom[][CFG_DOM_W], int16_t *idom, uint16_t *depth) {
    size_t nb = cl->nb <= CFG_DOM_MAX ? cl->nb : 0u, nw = (nb + 63u) >> 6u; for (size_t b = 0u; b < cl->nb; ++b) { idom[b] = -1; depth[b] = 0u; }
    if (nb == 0u) return;
    uint8_t reach[CFG_DOM_MAX] = {1u}; memset(dom, 0, nb * sizeof(*dom)); dom[0][0] = 1ull;
    for (size_t b = 1u; b < nb; ++b) for (size_t w = 0u; w < nw; ++w) dom[b][w] = ~0ull;
    for (int chg = 1; chg;) {
        chg = 0;
        for (size_t p = 0u; p < nb; ++p) if (reach[p]) for (int k = 0; k < 2; ++k) if (cl->succ[p][k] >= 0 && (size_t)cl->succ[p][k] < nb && !reach[cl->succ[p][k]]) { reach[cl->succ[p][k]] = 1u; chg = 1; }
        for (size_t b = 1u; b < nb; ++b) if (reach[b]) {
            uint64_t nd[CFG_DOM_W]; for (size_t w = 0u; w < nw; ++w) nd[w] = ~0ull;
            for (size_t p = 0u; p < nb; ++p) if (reach[p] && (cl->succ[p][0] == (int)b || cl->succ[p][1] == (int)b)) for (size_t w = 0u; w < nw; ++w) nd[w] &= dom[p][w];
            nd[b >> 6u] |= (1ull << (b & 63u)); if (memcmp(nd, dom[b], nw * sizeof(uint64_t)) != 0) { memcpy(dom[b], nd, nw * sizeof(uint64_t)); chg = 1; } } }
    for (size_t b = 0u; b < nb; ++b) if (reach[b]) for (size_t w = 0u; w < nw; ++w) depth[b] = (uint16_t)(depth[b] + (uint16_t)__builtin_popcountll(dom[b][w]));
    for (size_t b = 1u; b < nb; ++b) if (depth[b] >= 2u) for (size_t d = 0u; d < nb; ++d) if (d != b && (dom[b][d >> 6u] & (1ull << (d & 63u))) != 0u && depth[d] + 1u == depth[b]) { idom[b] = (int16_t)d; break; } }
static RegSet cfg_path_clobber_ex(const CfgLive *cl, const RegSet *bwr, const uint64_t *buwr, size_t d, size_t b, uint64_t *out_uc, int *out_lp) {
    RegSet clob; rset_clear(&clob); uint64_t uc = 0ull; uint8_t vis[CFG_DOM_MAX] = {0}; uint16_t q[CFG_DOM_MAX]; size_t qh = 0u, qt = 0u, nb = cl->nb <= CFG_DOM_MAX ? cl->nb : 0u;
    for (size_t p = 0u; p < nb; ++p) if (p != d && (cl->succ[p][0] == (int)b || cl->succ[p][1] == (int)b) && !vis[p]) { vis[p] = 1u; q[qt++] = (uint16_t)p; }
    while (qh < qt) { size_t x = q[qh++]; rset_or(&clob, &bwr[x]); if (buwr) uc |= buwr[x]; for (size_t p = 0u; p < nb; ++p) if (p != d && (cl->succ[p][0] == (int)x || cl->succ[p][1] == (int)x) && !vis[p]) { vis[p] = 1u; q[qt++] = (uint16_t)p; } }
    if (out_uc) *out_uc = uc;
    if (out_lp) *out_lp = (int)vis[b];
    return clob; }
static RegSet cfg_path_clobber(const CfgLive *cl, const RegSet *bwr, size_t d, size_t b) { return cfg_path_clobber_ex(cl, bwr, NULL, d, b, NULL, NULL); }
static int opt_try_rw_uses(KernelCompiler *kc, size_t idx, size_t be, const RegSet *lout, uint32_t fr, int rw) {
    uint32_t rd = kc->ops[idx]->a, lr = 0u; int killed = 0;
    for (size_t k = idx + 1u; k < be; ++k) {
        CodeOp *u = kc->ops[k];
        if (rset_has(&u->reads, rd)) {
            if (u->pred != ISA_PT && rset_has(&u->writes, rd)) return 0;
            OpGprSlot sl[6]; size_t sn = op_gpr_operands(u, sl); int hit = 0, bad = 0;
            for (size_t s = 0u; s < sn; ++s) if (!sl[s].is_wr && *sl[s].reg < 255u) {
                if (*sl[s].reg == rd && sl[s].width == 1u) { hit = 1; if (rw) *sl[s].reg = fr; }
                else if (rd >= *sl[s].reg && rd < *sl[s].reg + sl[s].width) bad = 1; }
            if (!hit || bad) return 0;
            if (rw) opt_refresh_slots_rw(u, sl, sn);
            lr++; }
        if ((rset_has(&u->writes, rd) || u->is_exit) && u->pred != ISA_PT && rset_has(&u->writes, rd)) return 0;
        if ((rset_has(&u->writes, rd) || u->is_exit) && u->pred == ISA_PT) { killed = 1; break; } }
    if (lr == 0u || (!killed && rset_has(lout, rd))) return 0;
    if (rw) opt_set_mov(kc->ops[idx], rd);
    return 1; }
static void opt_hoist_dom_alu(KernelCompiler *kc, int mode) {
    CfgLive cl; cfg_build_liveness(kc, &cl); if (cl.nb < 2u || cl.nb > CFG_DOM_MAX) { cfg_free_liveness(&cl); return; }
    RegSet used_r, *bwr = (RegSet *)skl2_xcalloc(cl.nb, sizeof(RegSet)); uint32_t cap = opt_cliff_reg_cap(kc, &used_r, mode);
    uint64_t (*dom)[CFG_DOM_W] = (uint64_t (*)[CFG_DOM_W])skl2_xcalloc(cl.nb, sizeof(*dom)), *buwr = (uint64_t *)skl2_xcalloc(cl.nb, sizeof(uint64_t));
    int16_t *idom = (int16_t *)skl2_xmalloc(cl.nb * sizeof(*idom)); uint16_t *depth = (uint16_t *)skl2_xmalloc(cl.nb * sizeof(*depth)); cfg_compute_idom(&cl, dom, idom, depth);
    for (size_t b = 0u; b < cl.nb; ++b) for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i) {
        buwr[b] |= kc->ops[i]->uwrites; if (!(kc->ops[i]->pred == ISA_PT && kc->ops[i]->kind == OP_MOV_R && kc->ops[i]->a == kc->ops[i]->b)) rset_or(&bwr[b], &kc->ops[i]->writes); }
    typedef struct { CodeOp *proto; size_t idx[16]; uint16_t blk[16]; uint8_t ldg[16], cnt; } DomCand;
    DomCand cands[160]; size_t nc = 0u;
    for (size_t b = 1u; b < cl.nb; ++b) if (depth[b] >= 2u) {
        RegSet wcur; rset_clear(&wcur); uint64_t wucur = 0ull; uint8_t saw_ldg = 0u;
        for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i) {
            CodeOp *op = kc->ops[i]; if (op->kind == OP_LDG || op->kind == OP_LDG256 || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32) saw_ldg = 1u;
            int is_mu = op->kind == OP_MOV_U && op->b < 63u && (op->ureads & wucur) == 0ull;
            int elig = op->pred == ISA_PT && op->forced_wait == 0u && !op->var_lat && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && op->preads == 0u && op->pwrites == 0u && op->uwrites == 0u && is_single_gpr_wr(op) &&
                       (is_mu || (op->ureads == 0u && !rset_empty(&op->reads) &&
                       (op->kind == OP_SHF_L_I || op->kind == OP_SHF_R_I || op->kind == OP_LOP3_I || op->kind == OP_IADD3_I || op->kind == OP_IMAD_I || op->kind == OP_IMAD_R || op->kind == OP_PRMT_I ||
                        op->kind == OP_F2FP_E4M3_UNPACK || op->kind == OP_F2FP_E2M1_UNPACK || op->kind == OP_F2FP_BF16_PACK || op->kind == OP_F2FP_E4M3_PACK || op->kind == OP_F2FP_E2M1_PACK || op->kind == OP_HADD2_F32_HALF ||
                        op->kind == OP_HMUL2_BF16_I || op->kind == OP_HMUL2_BF16_R || op->kind == OP_I2FP_U32 || op->kind == OP_IADD3_R || op->kind == OP_LOP3_R ||
                        op->kind == OP_FADD_I || op->kind == OP_FADD_R || op->kind == OP_FMUL_I || op->kind == OP_FMUL_R || op->kind == OP_FFMA_I || op->kind == OP_FFMA_R || op->kind == OP_FMNMX_R)));
            if (elig && !rset_intersects(&op->reads, &wcur)) {
                size_t ci = nc; for (size_t c = 0u; c < nc; ++c) if (opt_pure_cse_eq(op, cands[c].proto)) { ci = c; break; }
                if (ci == nc && nc < 160u) cands[nc++] = (DomCand){op, {0}, {0}, {0}, 0u};
                if (ci < nc && cands[ci].cnt < 16u && (cands[ci].cnt == 0u || cands[ci].blk[cands[ci].cnt - 1u] != b)) {
                    uint8_t k = cands[ci].cnt++; cands[ci].idx[k] = i; cands[ci].blk[k] = (uint16_t)b; cands[ci].ldg[k] = saw_ldg; } }
            rset_or(&wcur, &op->writes); wucur |= op->uwrites; } }
    typedef struct { size_t pos; CodeOp *op; } InsItem;
    InsItem ins[64]; size_t nins = 0u, nw = (cl.nb + 63u) >> 6u;
    for (size_t c = 0u; c < nc && nins < 64u; ++c) {
        CodeOp *pr = cands[c].proto; if (cands[c].cnt < 2u) continue;
        int rw_ok = 1;
        for (uint8_t k = 0u; k < cands[c].cnt; ++k) {
            if (!opt_pure_cse_eq(kc->ops[cands[c].idx[k]], pr)) { rw_ok = -1; break; }
            if (!opt_try_rw_uses(kc, cands[c].idx[k], cl.bb_e[cands[c].blk[k]], &cl.lout[cands[c].blk[k]], 0u, 0)) rw_ok = 0; }
        if (rw_ok < 0 || (pr->kind == OP_MOV_U && !rw_ok)) continue;
        uint64_t cd[CFG_DOM_W]; for (size_t w = 0u; w < nw; ++w) cd[w] = ~0ull; uint8_t any_ldg = 0u;
        for (uint8_t k = 0u; k < cands[c].cnt; ++k) { uint16_t bk = cands[c].blk[k]; any_ldg |= cands[c].ldg[k]; for (size_t w = 0u; w < nw; ++w) cd[w] &= dom[bk][w]; cd[bk >> 6u] &= ~(1ull << (bk & 63u)); }
        int d0 = -1, best_d = -1; uint16_t best_dp = 0u; size_t best_pos = 0u;
        for (size_t x = 0u; x < cl.nb; ++x) if ((cd[x >> 6u] & (1ull << (x & 63u))) != 0u && depth[x] > best_dp) { best_dp = depth[x]; d0 = (int)x; }
        for (int cur = d0; cur >= 0; cur = idom[cur]) {
            int ok = 1, any_lp = 0;
            for (uint32_t r = 0u; ok && r < 255u; ++r) if (rset_has(&pr->reads, r) && !rset_has(&cl.lout[cur], r)) ok = 0;
            for (uint8_t k = 0u; ok && k < cands[c].cnt; ++k) {
                uint64_t uc = 0ull; int lp = 0; RegSet clb = cfg_path_clobber_ex(&cl, bwr, buwr, (size_t)cur, cands[c].blk[k], &uc, &lp);
                if (rset_intersects(&pr->reads, &clb) || (pr->ureads & uc) != 0ull) ok = 0;
                any_lp |= lp; }
            if (!ok || any_lp) break;
            if (cl.bb_e[cur] <= cl.bb_s[cur]) continue;
            CodeOp *lc = kc->ops[cl.bb_e[cur] - 1u]; if (lc->kind != OP_BRA || lc->pred == ISA_PT || cl.bb_e[cur] < 2u) continue;
            size_t pos = cl.bb_e[cur] - 1u;
            if (any_ldg) {
                RegSet vpend; rset_clear(&vpend);
                for (size_t i = cl.bb_s[cur]; i < pos; ++i) { if (kc->ops[i]->pred == ISA_PT) rset_sub(&vpend, &kc->ops[i]->reads); if (kc->ops[i]->var_lat) rset_or(&vpend, &kc->ops[i]->writes); }
                if (rset_intersects(&pr->reads, &vpend)) continue; }
            best_d = cur; best_pos = pos; break; }
        if (best_d < 0) continue;
        uint32_t fr = 255u; for (uint32_t r = 0u; r < cap; ++r) if (!rset_has(&used_r, r)) { fr = r; break; }
        if (fr >= 255u) break;
        rset_add(&used_r, fr); CodeOp *ho = (CodeOp *)skl2_arena_alloc(kc->a, sizeof(CodeOp));
        *ho = *pr; ho->a = fr; rset_clear(&ho->writes); op_add_r(&ho->writes, fr); ins[nins++] = (InsItem){ best_pos, ho };
        for (uint8_t k = 0u; k < cands[c].cnt; ++k) if (rw_ok) (void)opt_try_rw_uses(kc, cands[c].idx[k], cl.bb_e[cands[c].blk[k]], &cl.lout[cands[c].blk[k]], fr, 1); else opt_set_mov(kc->ops[cands[c].idx[k]], fr);
        cands[c].cnt = 0u; }
    for (size_t a = 0u; a < nins; ++a) { insert_ops_at(kc, ins[a].pos, &ins[a].op, 1u); for (size_t b = a + 1u; b < nins; ++b) if (ins[b].pos >= ins[a].pos) ins[b].pos++; }
    skl2_xfree(depth); skl2_xfree(idom); skl2_xfree(buwr); skl2_xfree(dom); skl2_xfree(bwr); cfg_free_liveness(&cl); }
static void opt_sim_dom_block(KernelCompiler *kc, CodeOp *snap, size_t bs, size_t be, EntryDom *ed, int mode) {
    for (size_t i = bs; i < be; ++i) {
        CodeOp *op = &snap[i];
        if (op->kind == OP_LABEL || op->kind == OP_BSSY || op->kind == OP_BSYNC) { continue; }
        if (op->kind == OP_BRA || op->is_exit) { break; }
        if (op->pred == ISA_PT && op->kind == OP_MOV_R && op->a == op->b) { continue; }
        uint32_t nkz = (op->pred == ISA_PT && !op->is_store && !op->is_bar) ? opt_op_kz(op, ed->kz, kc->kdef->block) : 0u;
        int nwb = -1, rd_ok = op->preads == 0u && (op->ureads == 0u || (op->kind == OP_MOV_U && op->b < 63u)); int32_t nwd = 0;
        int w_op = op->pred == ISA_PT && !op->is_store && !op->is_bar && op->pwrites == 0u && op->uwrites == 0u &&
                   (op->kind == OP_IMAD_WIDE_I || op->kind == OP_IMAD_WIDE_R || op->kind == OP_IADD64 || (op->kind == OP_LDC && op->c == 64u)) && op->a < 254u && (op->a & 1u) == 0u;
        int w64 = w_op && !rset_has(&op->reads, op->a) && !rset_has(&op->reads, op->a + 1u);
        if (w_op && rd_ok) { opt_match_wide_disp(op, ed->def, ed->kz, ed->wdef, ed->wbase, ed->wdisp, mode, 0, &nwb, &nwd); }
        if (op->uwrites != 0u) { for (uint32_t k = 0u; k < 255u; ++k) { if (ed->def[k] != NULL && (ed->def[k]->ureads & op->uwrites) != 0u) { ed->def[k] = NULL; } } }
        for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) {
            uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm); if (w >= 255u) continue;
            ed->kz[w] = 0u; ed->def[w] = NULL; ed->wdef[w & ~1u] = NULL; ed->wbase[w & ~1u] = 0xFFu;
            for (uint32_t k = 0u; k < 255u; ++k) {
                if (ed->def[k] != NULL && rset_has(&ed->def[k]->reads, w)) ed->def[k] = NULL;
                if ((k & 1u) == 0u && k < 254u) {
                    if (ed->wdef[k] != NULL && rset_has(&ed->wdef[k]->reads, w)) ed->wdef[k] = NULL;
                    if (ed->wbase[k] == (w & ~1u)) ed->wbase[k] = 0xFFu; } } }
        if (op->pred != ISA_PT || op->is_store || op->is_bar || op->pwrites != 0u || op->uwrites != 0u) continue;
        if (w_op) { if (rd_ok) { if (w64) ed->wdef[op->a] = op; if (nwb >= 0) { ed->wbase[op->a] = (uint8_t)nwb; ed->wdisp[op->a] = nwd; } } continue; }
        if (is_single_gpr_wr(op)) {
            int can_def = !op->var_lat || (op->kind == OP_LDC && op->c == 32u) || op->kind == OP_S2R;
            ed->kz[op->a] = nkz; if (can_def && rd_ok && !rset_has(&op->reads, op->a)) ed->def[op->a] = op; } }
}
static void opt_build_cfg_dom(KernelCompiler *kc, CodeOp *snap, const CfgLive *cl, EntryDom *bd_in, RegSet *bwr, int mode) {
    for (size_t b = 0u; b < cl->nb; ++b) {
        memset(bd_in[b].wbase, 0xFF, sizeof(bd_in[b].wbase));
        for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i) if (!(kc->ops[i]->pred == ISA_PT && kc->ops[i]->kind == OP_MOV_R && kc->ops[i]->a == kc->ops[i]->b)) rset_or(&bwr[b], &kc->ops[i]->writes); }
    if (cl->nb == 0u || cl->nb > CFG_DOM_MAX) return;
    uint64_t (*dom)[CFG_DOM_W] = (uint64_t (*)[CFG_DOM_W])skl2_xcalloc(cl->nb, sizeof(*dom)), *buwr = (uint64_t *)skl2_xcalloc(cl->nb, sizeof(uint64_t));
    int16_t *idom = (int16_t *)skl2_xmalloc(cl->nb * sizeof(*idom)); uint16_t *depth = (uint16_t *)skl2_xmalloc(cl->nb * sizeof(*depth));
    for (size_t b = 0u; b < cl->nb; ++b) for (size_t i = cl->bb_s[b]; i < cl->bb_e[b]; ++i) buwr[b] |= kc->ops[i]->uwrites;
    cfg_compute_idom(cl, dom, idom, depth); EntryDom *bd_out = (EntryDom *)skl2_xcalloc(cl->nb, sizeof(EntryDom));
    for (size_t dp = 1u; dp <= cl->nb; ++dp) for (size_t b = 0u; b < cl->nb; ++b) if (depth[b] == dp) {
        if (b > 0u && idom[b] >= 0) {
            size_t d = (size_t)idom[b]; uint64_t uclb = 0ull; RegSet clb = cfg_path_clobber_ex(cl, bwr, buwr, d, b, &uclb, NULL); const EntryDom *src = &bd_out[d];
            for (uint32_t r = 0u; r < 255u; ++r) if (!rset_has(&clb, r)) {
                bd_in[b].kz[r] = src->kz[r];
                if (src->def[r] != NULL && (mode >= 3 || d == 0u || src->def[r]->kind == OP_MOV_I || src->def[r]->kind == OP_MOV_U) && !rset_intersects(&src->def[r]->reads, &clb) && (src->def[r]->ureads & uclb) == 0ull) bd_in[b].def[r] = src->def[r];
                if ((r & 1u) == 0u && r < 254u && !rset_has(&clb, r + 1u)) {
                    if ((mode >= 3 || d == 0u) && src->wdef[r] != NULL && !rset_intersects(&src->wdef[r]->reads, &clb)) bd_in[b].wdef[r] = src->wdef[r];
                    if (src->wbase[r] < 254u && !rset_has(&clb, src->wbase[r]) && !rset_has(&clb, src->wbase[r] + 1u)) { bd_in[b].wbase[r] = src->wbase[r]; bd_in[b].wdisp[r] = src->wdisp[r]; } } } }
        bd_out[b] = bd_in[b]; opt_sim_dom_block(kc, snap, cl->bb_s[b], cl->bb_e[b], &bd_out[b], mode); }
    skl2_xfree(bd_out); skl2_xfree(depth); skl2_xfree(idom); skl2_xfree(buwr); skl2_xfree(dom); }
static void opt_run_span(KernelCompiler *kc, size_t s, size_t e, const uint32_t use_cnt[256], const CfgLive *cl, const EntryDom *bd_in, const RegSet *bwr, int mode) {
    if (e <= s || cl->nb == 0u) return;
    size_t b0 = 0u, b1; while (b0 + 1u < cl->nb && cl->bb_e[b0] <= s) b0++;
    b1 = b0; while (b1 + 1u < cl->nb && cl->bb_s[b1 + 1u] < e) b1++;
    RegSet ubw = bwr[b0], empty_k; rset_clear(&empty_k); for (size_t b = b0 + 1u; b <= b1; ++b) rset_or(&ubw, &bwr[b]);
    opt_process_block(kc->ops + s, e - s, use_cnt, kc->kdef->block, (bd_in != NULL && s > 0u && b0 > 0u) ? &bd_in[b0] : NULL, &empty_k, &ubw, &cl->lin[b0], &cl->lout[b1], mode); }
static void opt_lower_uniform_alu(KernelCompiler *kc);
static void optimize_ops(KernelCompiler *kc, int mode) {
    kc->opt_mode = mode; opt_clean_cfg(kc);
    for (int pass = 0; pass < 4; ++pass) {
        uint32_t use_cnt[256] = {0};
        if (pass == 2) opt_lower_uniform_alu(kc);
        if (pass == 1 || pass == 2) opt_compact_regs(kc, 0);
        if (pass == 2 && mode >= 3) opt_hoist_dom_alu(kc, mode);
        for (size_t i = 0u; i < kc->op_len; ++i) for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t m = kc->ops[i]->reads.w[wi]; m != 0u; m &= m - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u) use_cnt[r]++; }
        if (pass == 2 && mode >= 3) {
            opt_hoist_const_movs(kc, use_cnt, mode); memset(use_cnt, 0, sizeof(use_cnt));
            for (size_t i = 0u; i < kc->op_len; ++i) for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t m = kc->ops[i]->reads.w[wi]; m != 0u; m &= m - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u) use_cnt[r]++; } }
        CfgLive cl; cfg_build_liveness(kc, &cl); size_t nbz = cl.nb > 0u ? cl.nb : 1u, bs = 0u;
        CodeOp *dom_snap = (CodeOp *)skl2_xmalloc((kc->op_len > 0u ? kc->op_len : 1u) * sizeof(CodeOp));
        EntryDom *bd_in = (EntryDom *)skl2_xcalloc(nbz, sizeof(EntryDom)); RegSet *bwr = (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet));
        for (size_t i = 0u; i < kc->op_len; ++i) dom_snap[i] = *kc->ops[i];
        opt_build_cfg_dom(kc, dom_snap, &cl, bd_in, bwr, mode);
        for (size_t i = 0u; i < kc->op_len; ++i) { CodeOp *op = kc->ops[i]; if (op->kind == OP_LABEL || op->kind == OP_BRA || op->is_exit || op->kind == OP_BSYNC) { opt_run_span(kc, bs, (op->kind == OP_BRA || op->kind == OP_EXIT) ? (i + 1u) : i, use_cnt, &cl, bd_in, bwr, mode); bs = i + 1u; } }
        opt_run_span(kc, bs, kc->op_len, use_cnt, &cl, bd_in, bwr, mode);
        skl2_xfree(dom_snap); skl2_xfree(bd_in); skl2_xfree(bwr); cfg_free_liveness(&cl); opt_eliminate_dead_writes(kc, mode); opt_clean_cfg(kc); }
    opt_compact_regs(kc, 0); opt_clean_cfg(kc); }
static void reorder_ops(KernelCompiler *kc, int allow_reuse, int post_phys) {
    if (kc->op_len == 0u) return;
    int wconv = 1; size_t wout = 0u, olen = 0u, bstart = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        CodeOp *op = kc->ops[i]; if (op->kind == OP_MOV_R && op->a == op->b) { if (op->forced_wait == 0u) continue; op = make_nop_op(kc->a, op->forced_wait, 1u); }
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->kind == OP_BSSY || op->is_store) wconv = 0;
        else if (op->kind == OP_BAR_SYNC || op->kind == OP_BSYNC || (op->kind == OP_WARPSYNC_ALL && op->flags == 0)) wconv = 1;
        else if (op->kind == OP_WARPSYNC_ALL && op->flags == 1) { if (wconv && op->forced_wait == 0u) continue; wconv = 1; }
        kc->ops[wout++] = op; }
    kc->op_len = wout; CodeOp **out = (CodeOp **)skl2_xmalloc(kc->op_len * sizeof(CodeOp *));
    for (size_t i = 0u; i < kc->op_len; ++i) {
        CodeOp *op = kc->ops[i]; if (op->kind == OP_MOV_R && op->a == op->b) { if (op->forced_wait == 0u) continue; op = make_nop_op(kc->a, op->forced_wait, 1u); }
        if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar || op->forced_wait != 0u) {
            if (i > bstart) { list_schedule_block(kc->ops + bstart, i - bstart, out + olen, allow_reuse, op, post_phys, kc->sm_num); olen += i - bstart; }
            out[olen++] = op; bstart = i + 1u; } }
    if (kc->op_len > bstart) { list_schedule_block(kc->ops + bstart, kc->op_len - bstart, out + olen, allow_reuse, NULL, post_phys, kc->sm_num); olen += kc->op_len - bstart; }
    memcpy(kc->ops, out, olen * sizeof(CodeOp *)); skl2_xfree(out); }
static Skl2Insn encode_one_op(const CodeOp *op, int64_t delta, uint32_t reuse) {
    uint32_t st = op->stall < op->min_stall ? op->min_stall : op->stall;
    switch (op->kind) {
    case OP_NOP: return isa_encode_nop(st, op->yield_flag, op->wait); case OP_EXIT: return isa_encode_exit(op->pred, op->pred_neg, st, 0, op->wait); case OP_BAR_SYNC: return isa_encode_bar_sync(op->a, st, op->wait);
    case OP_BRA: return op->pred >= 8u ? isa_encode_bra_u(delta, op->pred - 8u, op->pred_neg, st, 0, op->wait) : isa_encode_bra(delta, op->pred, op->pred_neg, st, 0, op->wait);
    case OP_WARPSYNC_ALL: return isa_encode_warpsync_all(st, op->wait); case OP_BSSY: return isa_encode_bssy(delta, op->a, st, op->wait); case OP_BSYNC: return isa_encode_bsync(op->a, st, op->wait);
    case OP_ACQBULK: return isa_encode_acqbulk(st, op->wait); case OP_PREEXIT: return isa_encode_preexit(st, op->wait); case OP_CS2R_GT: return isa_encode_cs2r(op->a, op->b, st, op->wait);
    case OP_S2R: return isa_encode_s2r(op->a, op->b, op->wr, st, op->wait); case OP_S2UR: return isa_encode_s2ur(op->a, op->b, op->wr, st, op->wait); case OP_VOTE_ANY: return isa_encode_vote_any(op->a, op->b, 0, st, op->wait);
    case OP_LDC: return isa_encode_ldc(op->a, op->d, op->b, op->c, op->wr, op->rd, st, op->wait); case OP_LDCU: return isa_encode_ldcu(op->a, op->b, op->c, op->wr, st, op->wait);
    case OP_MOV_R: return isa_encode_mov_r(op->a, op->b, op->pred, op->pred_neg, st, op->wait); case OP_MOV_I: return isa_encode_mov_i(op->a, op->imm, op->pred, op->pred_neg, st, op->wait); case OP_MOV_U: return isa_encode_mov_u(op->a, op->b, op->pred, op->pred_neg, st, op->wait);
    case OP_POPC: return isa_encode_popc(op->a, op->b, op->wr, st, op->wait); case OP_BREV: return isa_encode_brev(op->a, op->b, op->wr, st, op->wait); case OP_FLO_U32_SH: return isa_encode_flo_u32_sh(op->a, op->b, op->wr, st, op->wait);
    case OP_NANOSLEEP: return isa_encode_nanosleep(op->imm, st, op->wait); case OP_UMOV_I: return isa_encode_umov_i(op->a, op->imm, st, op->wait); case OP_UMOV_R: return isa_encode_umov_r(op->a, op->b, st, op->wait);
    case OP_R2UR: return isa_encode_r2ur(op->a, op->b, op->pred, op->pred_neg, st, op->wait); case OP_ULEA_SHL: return isa_encode_ulea_shl(op->a, op->b, op->c, op->d, st, op->wait); case OP_PRMT_I: return isa_encode_prmt_i(op->a, op->b, op->imm, op->c, st, op->wait, reuse);
    case OP_UIADD3_R: return isa_encode_uiadd3_r(op->a, op->b, op->c, op->d, (op->flags & 1) != 0, (op->flags & 2) != 0, op->pred >= 8u ? (op->pred - 8u) : ISA_PT, op->pred >= 8u ? op->pred_neg : 0, st, op->wait);
    case OP_UIADD3_I: return isa_encode_uiadd3_i(op->a, op->b, op->imm, op->c, (op->flags & 1) != 0, op->pred >= 8u ? (op->pred - 8u) : ISA_PT, op->pred >= 8u ? op->pred_neg : 0, st, op->wait);
    case OP_UIMAD_R: return isa_encode_uimad_r(op->a, op->b, op->c, op->d, st, op->wait); case OP_UIMAD_I: return isa_encode_uimad_i(op->a, op->b, op->imm, op->c, st, op->wait);
    case OP_USHF_L_I: return isa_encode_ushf_l_i(op->a, op->b, op->imm, op->c, st, op->wait); case OP_USHF_R_I: return isa_encode_ushf_r_i(op->a, op->b, op->c, op->flags, st, op->wait);
    case OP_ULOP3_R: return isa_encode_ulop3_r(op->a, op->b, op->c, op->d, op->e, st, op->wait); case OP_ULOP3_I: return isa_encode_ulop3_i(op->a, op->b, op->imm, op->c, op->d, st, op->wait);
    case OP_UISETP_R: return isa_encode_uisetp_r(op->a, op->b, op->c, op->d, op->flags, st, op->wait); case OP_UISETP_I: return isa_encode_uisetp_i(op->a, op->b, op->imm, op->c, op->flags, st, op->wait);
    case OP_IADD3_R: return isa_encode_iadd3_r(op->a, op->b, op->c, op->d, (op->flags & 1) != 0, (op->flags & 2) != 0, op->pred, op->pred_neg, st, op->wait, reuse);
    case OP_IADD3_I: return isa_encode_iadd3_i(op->a, op->b, op->imm, op->c, (op->flags & 1) != 0, op->pred, op->pred_neg, st, op->wait, reuse);
    case OP_IADD64: return isa_encode_iadd64(op->a, op->b, op->c, (op->flags & 1) != 0, (op->flags & 2) != 0, st, op->wait); case OP_I2FP_U32: return isa_encode_i2fp_u32(op->a, op->b, st, op->wait);
    case OP_IMAD_I: return isa_encode_imad_i(op->a, op->b, op->imm, op->c, st, op->wait, reuse); case OP_IMAD_R: return isa_encode_imad_r(op->a, op->b, op->c, op->d, st, op->wait, reuse);
    case OP_IMAD_WIDE_I: return isa_encode_imad_wide_i(op->a, op->b, op->imm, op->c, st, op->wait, reuse); case OP_IMAD_WIDE_R: return isa_encode_imad_wide_r(op->a, op->b, op->c, op->d, st, op->wait, reuse);
    case OP_SHF_R_I: return isa_encode_shf_r_u32_hi_i(op->a, op->b, op->c, st, op->wait, op->flags, reuse); case OP_SHF_R_R: return isa_encode_shf_r_u32_hi_r(op->a, op->b, op->c, st, op->wait, op->flags, reuse);
    case OP_SHF_L_I: return isa_encode_shf_l_i(op->a, op->b, op->imm, op->c, op->flags, st, op->wait, reuse); case OP_SHF_L_R: return isa_encode_shf_l_r(op->a, op->b, op->c, op->d, st, op->wait, reuse);
    case OP_LOP3_I: return isa_encode_lop3_i(op->a, op->b, op->imm, op->c, op->d, ISA_PT, st, op->wait, reuse); case OP_LOP3_R: return isa_encode_lop3_r(op->a, op->b, op->c, op->d, op->e, ISA_PT, st, op->wait, reuse);
    case OP_ISETP_R: return isa_encode_isetp_r(op->a, op->b, op->c, op->d, op->flags, st, op->wait, reuse); case OP_ISETP_I: return isa_encode_isetp_i(op->a, op->b, op->imm, op->c, op->flags, st, op->wait, reuse);
    case OP_FSETP_R: return isa_encode_fsetp_r(op->a, op->b, op->c, op->d, st, op->wait, reuse); case OP_FSETP_I: return isa_encode_fsetp_i(op->a, op->b, op->fval, op->c, st, op->wait, reuse);
    case OP_SEL_I: return isa_encode_sel_i(op->a, op->b, op->imm, op->c, op->flags, st, op->wait, reuse); case OP_SEL_R: return isa_encode_sel_r(op->a, op->b, op->c, op->d, op->flags, st, op->wait, reuse);
    case OP_FFMA_R: return isa_encode_ffma_r(op->a, op->b, op->c, op->d, op->pred, op->pred_neg, st, op->wait, reuse); case OP_FFMA_I: return isa_encode_ffma_i(op->a, op->b, op->fval, op->c, op->pred, op->pred_neg, st, op->wait, reuse);
    case OP_FADD_R: return isa_encode_fadd_r(op->a, op->b, op->c, (op->flags & 1) != 0, (op->flags & 2) != 0, (op->flags & 4) != 0, op->pred, op->pred_neg, st, op->wait, reuse); case OP_FADD_I: return isa_encode_fadd_i(op->a, op->b, op->fval, (op->flags & 4) != 0, op->pred, op->pred_neg, st, op->wait, reuse);
    case OP_FMUL_R: return isa_encode_fmul_r(op->a, op->b, op->c, op->pred, op->pred_neg, st, op->wait, reuse); case OP_FMUL_I: return isa_encode_fmul_i(op->a, op->b, op->fval, op->pred, op->pred_neg, op->flags, st, op->wait, reuse);
    case OP_FMNMX_R: return isa_encode_fmnmx_r(op->a, op->b, op->c, (op->flags & 1) != 0, (op->flags & 2) != 0, (op->flags & 4) != 0, st, op->wait, reuse); case OP_MUFU: return isa_encode_mufu(op->a, op->b, op->c, op->wr, st, op->wait);
    case OP_F2FP_BF16_PACK: return isa_encode_f2fp_bf16_pack(op->a, op->b, op->c, st, op->wait, reuse); case OP_F2FP_E4M3_PACK: return isa_encode_f2fp_e4m3_pack(op->a, op->b, op->c, st, op->wait, reuse); case OP_F2FP_E2M1_PACK: return isa_encode_f2fp_e2m1_pack(op->a, op->b, op->c, st, op->wait, reuse);
    case OP_F2FP_E2M1_UNPACK: return isa_encode_f2fp_e2m1_unpack(op->a, op->b, st, op->wait, reuse); case OP_F2FP_E4M3_UNPACK: return isa_encode_f2fp_e4m3_unpack(op->a, op->b, op->flags, st, op->wait, reuse);
    case OP_HADD2_F32_HALF: return isa_encode_hadd2_f32_half(op->a, op->b, op->flags, st, op->wait, reuse); case OP_CCTL_IVALL: return isa_encode_cctl_ivall(st, op->wait);
    case OP_HMUL2_BF16_I: return isa_encode_hmul2_bf16_i(op->a, op->b, op->imm, st, op->wait, reuse); case OP_HMUL2_BF16_R: return isa_encode_hmul2_bf16_r(op->a, op->b, op->c, st, op->wait, reuse);
    case OP_SHFL_BFLY: return isa_encode_shfl_bfly(op->a, op->b, op->c, 0x1Fu, op->wr, st, op->wait); case OP_SHFL_DOWN: return isa_encode_shfl_down(op->a, op->b, op->c, 0x1Fu, op->wr, st, op->wait);
    case OP_SHFL_UP: return isa_encode_shfl_up(op->a, op->b, op->c, 0x00u, op->wr, st, op->wait); case OP_SHFL_IDX: return isa_encode_shfl_idx(op->a, op->b, op->c, 0x1Fu, op->wr, st, op->wait);
    case OP_LDG: return isa_encode_ldg(op->a, op->b, op->c, op->d, op->e, op->offset, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait); case OP_LDG256: return isa_encode_ldg256(op->a, op->b, op->c, op->d, op->e, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait);
    case OP_STG: return isa_encode_stg(op->a, op->b, op->c, op->d, op->e, op->offset, op->pred, op->pred_neg, op->rd, st, op->wait); case OP_STG256: return isa_encode_stg256(op->a, op->b, op->c, op->d, op->flags, op->pred, op->pred_neg, op->rd, st, op->wait);
    case OP_LDS_W: return isa_encode_lds_w(op->a, op->b, op->c, op->offset, op->d, op->wr, op->rd, st, op->wait); case OP_STS: return isa_encode_sts(op->a, op->b, op->offset, op->pred, op->pred_neg, op->flags == 2, op->flags == 1, op->c, op->rd, st, op->wait);
    case OP_LDSM_X4: return isa_encode_ldsm_x4(op->a, op->b, op->flags, op->offset, op->wr, op->rd, st, op->wait); case OP_LDSM_X2: return isa_encode_ldsm_x2(op->a, op->b, op->offset, op->wr, op->rd, st, op->wait);
    case OP_HMMA: return isa_encode_hmma_16816_f32_bf16(op->a, op->b, op->c, op->d, op->flags, st, op->wait); case OP_QMMA_SF: return isa_encode_qmma_sf(op->a, op->b, op->c, op->d, op->e, op->f, op->imm, op->flags, st, op->wait);
    case OP_OMMA_SF: return isa_encode_omma_sf_mxf4(op->a, op->b, op->c, op->d, op->e, op->f, op->imm, st, op->wait); case OP_LDGSTS128: return isa_encode_ldgsts128(op->a, op->b, op->c, op->offset, op->pred, op->pred_neg, op->d, op->rd, st, op->wait);
    case OP_LDGSTS32: return isa_encode_ldgsts32(op->a, op->b, op->c, op->offset, op->pred, op->pred_neg, op->d, op->rd, st, op->wait); case OP_LDGDEPBAR: return isa_encode_ldgdepbar(0u, st, op->wait);
    case OP_DEPBAR_LE: return isa_encode_depbar_le(op->a, st, op->wait); case OP_MEMBAR: return isa_encode_membar(op->a, st, op->wait); case OP_ERRBAR: return isa_encode_errbar(st, op->wait);
    case OP_CGAERRBAR: return isa_encode_cgaerrbar(st, op->wait); case OP_UCGABAR_ARV: return isa_encode_ucgabar_arv(st, op->wait); case OP_UCGABAR_WAIT: return isa_encode_ucgabar_wait(st, op->wait);
    case OP_LD_GEN32: return isa_encode_ld_generic_32(op->a, op->b, op->c, op->wr, op->rd, st, op->wait); case OP_ATOMG_U32: return isa_encode_atomg_u32(op->a, op->b, op->c, op->d, op->e, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait);
    case OP_ATOMG_FP: return isa_encode_atomg_fp_add(op->a, op->b, op->c, op->d, (int)op->e, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait); case OP_REDG_FP: return isa_encode_redg_fp_add(op->a, op->b, op->c, (int)op->e, op->pred, op->pred_neg, op->rd, st, op->wait);
    case OP_UTMALDG_2D: return isa_encode_utmaldg_2d(op->a, op->b, op->pred, op->pred_neg, op->rd, st, op->wait); case OP_SYNCS_EXCH64: return isa_encode_syncs_exch64(op->a, op->b, op->rd, st, op->wait);
    case OP_SYNCS_ARRIVE_TX: return isa_encode_syncs_arrive_tx(op->a, op->b, op->pred, op->pred_neg, op->rd, st, op->wait); case OP_SYNCS_TRYWAIT: return isa_encode_syncs_trywait(op->a, op->c, op->b, op->wr, op->rd, st, op->wait);
    case OP_ATOMG_CAS_U64: return isa_encode_atomg_cas_u64(op->a, op->b, op->c, op->d, op->offset, op->pred, op->pred_neg, op->wr, op->rd, st, op->wait); default: return isa_encode_nop(st, 1, op->wait); } }
typedef struct OpCfg { size_t nb, *blk_s, *blk_e; int (*succ)[2]; Skl2Map lbl_blk; } OpCfg;
static void op_cfg_build(CodeOp *const *ops, size_t len, OpCfg *g) {
    g->blk_s = (size_t *)skl2_xmalloc((len + 1u) * sizeof(size_t)); g->blk_e = (size_t *)skl2_xmalloc((len + 1u) * sizeof(size_t)); skl2_map_init(&g->lbl_blk);
    size_t nb = 0u, cur_s = 0u; int seen_real = 0;
    for (size_t i = 0u; i < len; ++i) {
        const CodeOp *op = ops[i];
        if (op->kind == OP_LABEL) { if (seen_real) { g->blk_s[nb] = cur_s; g->blk_e[nb++] = i; cur_s = i; seen_real = 0; } skl2_map_set(&g->lbl_blk, op->label, (void *)(intptr_t)(nb + 1u)); }
        else { seen_real = 1; if ((op->kind == OP_BRA || op->kind == OP_BSYNC || op->is_exit) && i + 1u < len) { g->blk_s[nb] = cur_s; g->blk_e[nb++] = i + 1u; cur_s = i + 1u; seen_real = 0; } } }
    if (cur_s < len) { g->blk_s[nb] = cur_s; g->blk_e[nb++] = len; }
    g->nb = nb; g->succ = (int (*)[2])skl2_xmalloc((nb > 0u ? nb : 1u) * sizeof(*g->succ));
    for (size_t b = 0u; b < nb; ++b) {
        const CodeOp *last = ops[g->blk_e[b] - 1u]; int ft = (b + 1u < nb) ? (int)(b + 1u) : -1; g->succ[b][0] = g->succ[b][1] = -1;
        if (last->is_exit) { if (last->pred != ISA_PT) g->succ[b][0] = ft; }
        else if (last->kind == OP_BRA) { int tb = (int)(intptr_t)skl2_map_get(&g->lbl_blk, last->target_label) - 1; if (last->pred == ISA_PT) g->succ[b][0] = tb; else { g->succ[b][0] = ft; g->succ[b][1] = tb; } }
        else g->succ[b][0] = ft; } }
static void op_cfg_free(OpCfg *g) { skl2_xfree(g->blk_s); skl2_xfree(g->blk_e); skl2_xfree(g->succ); skl2_map_free(&g->lbl_blk); }
typedef struct BarState {
    uint8_t wr_bar[256], rd_bar[256], uwr_bar[SKL2_UREG_LIMIT], live_mask, acq_mask, store_mask, has_bar_batch[SKL2_BAR_COUNT];
    uint16_t bar_count[SKL2_BAR_COUNT]; uint32_t bar_batch[SKL2_BAR_COUNT];
} BarState;
static void bar_clear_mask(BarState *bs, uint8_t mask) {
    uint8_t inv = (uint8_t)~mask;
    for (int r = 0; r < 255; ++r) { bs->wr_bar[r] &= inv; bs->rd_bar[r] &= inv; }
    for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u) bs->uwr_bar[u] &= inv;
    bs->live_mask &= inv; bs->acq_mask &= inv; bs->store_mask &= inv;
    for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b)
        if ((mask & (1u << b)) != 0u) { bs->has_bar_batch[b] = 0u; bs->bar_batch[b] = 0u; bs->bar_count[b] = 0u; }
}
static int bar_meet(BarState *dst, const BarState *src, uint16_t cap) {
    int ch = 0;
    for (int r = 0; r < 255; ++r) {
        uint8_t nw = (uint8_t)(dst->wr_bar[r] | src->wr_bar[r]), nr = (uint8_t)(dst->rd_bar[r] | src->rd_bar[r]);
        if (nw != dst->wr_bar[r]) { dst->wr_bar[r] = nw; ch = 1; }
        if (nr != dst->rd_bar[r]) { dst->rd_bar[r] = nr; ch = 1; } }
    for (uint32_t u = 0u; u < SKL2_UREG_LIMIT; ++u) { uint8_t nu = (uint8_t)(dst->uwr_bar[u] | src->uwr_bar[u]); if (nu != dst->uwr_bar[u]) { dst->uwr_bar[u] = nu; ch = 1; } }
    uint8_t nl = (uint8_t)(dst->live_mask | src->live_mask), na = (uint8_t)(dst->acq_mask | src->acq_mask), ns = (uint8_t)(dst->store_mask | src->store_mask);
    if (nl != dst->live_mask) { dst->live_mask = nl; ch = 1; } if (na != dst->acq_mask) { dst->acq_mask = na; ch = 1; } if (ns != dst->store_mask) { dst->store_mask = ns; ch = 1; }
    for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b) {
        uint16_t sc = src->bar_count[b] > cap ? cap : src->bar_count[b];
        if (dst->bar_count[b] == 0u && sc > 0u) { dst->bar_count[b] = sc; dst->has_bar_batch[b] = src->has_bar_batch[b]; dst->bar_batch[b] = src->bar_batch[b]; ch = 1; }
        else if (dst->bar_count[b] > 0u && sc > 0u) {
            if (sc > dst->bar_count[b]) { dst->bar_count[b] = sc; ch = 1; }
            if (dst->has_bar_batch[b] && (!src->has_bar_batch[b] || dst->bar_batch[b] != src->bar_batch[b])) { dst->has_bar_batch[b] = 0u; dst->bar_batch[b] = 0u; ch = 1; } } }
    return ch; }
#define SD_INF 64
typedef struct SchedState {
    int ready_r_has[256], ready_r_cyc[256], ready_r_lat[256], war_ready_r[256], ready_ur_has[64], ready_ur_cyc[64], ready_ur_lat[64], war_ready_ur[64], ready_p[SKL2_PRED_LIMIT], war_ready_p[SKL2_PRED_LIMIT];
    uint8_t ready_r_i32[256]; PipeKind ready_r_pipe[256]; } SchedState;
typedef struct SchedDist { int8_t rd[256], wr[256], urd[64], uwr[64], prd[SKL2_PRED_LIMIT], pwr[SKL2_PRED_LIMIT], sb[SKL2_BAR_COUNT]; } SchedDist;
static void sched_min_bytes(int8_t *dst, const int8_t *src, size_t n) { for (size_t i = 0u; i < n; ++i) if (src[i] < dst[i]) dst[i] = src[i]; }
static void sched_adv_bytes(int8_t *p, size_t n, int step) { for (size_t i = 0u; i < n; ++i) if (p[i] < SD_INF) { int v = (int)p[i] + step; p[i] = (int8_t)(v > SD_INF ? SD_INF : v); } }
static void sched_step_back(CodeOp *const *ops, size_t bs, size_t be, const SchedDist *out_d, SchedDist *in_d) {
    SchedDist cur = *out_d;
    for (size_t ri = be; ri > bs; --ri) {
        const CodeOp *op = ops[ri - 1u]; if (op->kind == OP_LABEL) continue;
        sched_adv_bytes((int8_t *)&cur, sizeof(cur), imax(op_base_stall(op), (int)op->min_stall));
        if (op->pred == ISA_PT) {
            for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(wm); if (r < 255u) cur.rd[r] = SD_INF; }
            for (uint32_t u = 0u; u < 64u; ++u) if ((op->uwrites & (1ull << u)) != 0u) cur.urd[u] = SD_INF;
            for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) if ((op->pwrites & (1u << p)) != 0u) cur.prd[p] = SD_INF; }
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(wm); if (r < 255u) cur.wr[r] = 0; }
            for (uint64_t rm = op->reads.w[wi] | op->mem_addr_reads.w[wi]; rm != 0u; rm &= rm - 1u) {
                uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(rm);
                if (r < 255u) { int ex = (op->pipe == PIPE_INT64 || op->pipe == PIPE_MMA) ? 3 : (rset_has(&op->mem_addr_reads, r) ? 1 : 0); if (-ex < (int)cur.rd[r]) cur.rd[r] = (int8_t)(-ex); } } }
        for (uint32_t u = 0u; u < 64u; ++u) {
            if ((op->uwrites & (1ull << u)) != 0u) cur.uwr[u] = 0;
            if ((op->ureads & (1ull << u)) != 0u) { int ex = op->pipe == PIPE_MMA ? 3 : 0; if (-ex < (int)cur.urd[u]) cur.urd[u] = (int8_t)(-ex); } }
        int sel_p = op_fast_pred_read(op);
        for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
            if ((op->pwrites & (1u << p)) != 0u) cur.pwr[p] = 0;
            if ((op->preads & (1u << p)) != 0u) { int slk = sel_p ? 8 : 0; if (slk < (int)cur.prd[p]) cur.prd[p] = (int8_t)slk; } }
        if (op->wait != 0u) for (uint32_t s = 0u; s < SKL2_BAR_COUNT; ++s) if ((op->wait & (1u << s)) != 0u) cur.sb[s] = 0;
        if (op->kind == OP_DEPBAR_LE) cur.sb[0] = 0; }
    *in_d = cur; }
static int sched_need_succ(const SchedState *ss, const int bar_has[SKL2_BAR_COUNT], const int bar_cyc[SKL2_BAR_COUNT], int cur_cycle, const SchedDist *sd) {
    int mr = cur_cycle;
    for (int r = 0; r < 255; ++r) {
        if (ss->ready_r_has[r] && sd->rd[r] < SD_INF) mr = imax(mr, ss->ready_r_cyc[r] + ss->ready_r_lat[r] - (int)sd->rd[r]);
        if (sd->wr[r] < SD_INF) mr = imax(mr, ss->war_ready_r[r] - (int)sd->wr[r]); }
    for (uint32_t u = 0u; u < 64u; ++u) {
        if (ss->ready_ur_has[u] && sd->urd[u] < SD_INF) mr = imax(mr, ss->ready_ur_cyc[u] + ss->ready_ur_lat[u] - (int)sd->urd[u]);
        if (sd->uwr[u] < SD_INF) mr = imax(mr, ss->war_ready_ur[u] - (int)sd->uwr[u]); }
    for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
        if (sd->prd[p] < SD_INF) mr = imax(mr, ss->ready_p[p] - (int)sd->prd[p]);
        if (sd->pwr[p] < SD_INF) mr = imax(mr, ss->war_ready_p[p] - (int)sd->pwr[p]); }
    for (uint32_t b = 0u; b < SKL2_BAR_COUNT; ++b) if (bar_has[b] && sd->sb[b] < SD_INF) mr = imax(mr, bar_cyc[b] + 5 - (int)sd->sb[b]);
    return mr; }
static void drain_stall_gap(Skl2Arena *a, Skl2Vec *sched_ops, CodeOp **last_real, int *cur_cycle, int gap) {
    if (gap > 0 && *last_real != NULL) { int add = gap < (15 - (int)(*last_real)->stall) ? gap : (15 - (int)(*last_real)->stall); (*last_real)->stall = (uint8_t)((int)(*last_real)->stall + add); *cur_cycle += add; gap -= add; }
    while (gap > 0) { int ns = gap < 15 ? gap : 15; CodeOp *nop = make_nop_op(a, 0u, (uint8_t)ns); skl2_vec_push(sched_ops, nop); *cur_cycle += ns; gap -= ns; *last_real = nop; } }
static int try_piggyback_wait(Skl2Vec *real_ops, uint8_t mask) {
    CodeOp *prev = real_ops->len > 0u ? (CodeOp *)real_ops->items[real_ops->len - 1u] : NULL;
    if (prev == NULL || prev->kind == OP_LABEL || prev->pred != ISA_PT || prev->is_branch || prev->is_exit || prev->kind == OP_BAR_SYNC) return 0;
    uint8_t pu = (uint8_t)((prev->wr < 6u ? (1u << prev->wr) : 0u) | (prev->rd < 6u ? (1u << prev->rd) : 0u));
    if ((mask & pu) != 0u) return 0;
    prev->wait |= mask; return 1; }
static void attach_or_emit_wait(Skl2Vec *real_ops, Skl2Arena *a, uint8_t mask) { if (!try_piggyback_wait(real_ops, mask)) skl2_vec_push(real_ops, make_nop_op(a, mask, 1u)); }
typedef struct BarPassCfg { uint32_t min_wr, wr_bars, rd_slot, next_bar; uint16_t bar_cap; uint8_t dyn_mask; int assign_bars; } BarPassCfg;
static int op_is_sync_store(const CodeOp *op) { return op->kind == OP_STS || op->kind == OP_STG || op->kind == OP_STG256 || op->kind == OP_ATOMG_U32 || op->kind == OP_ATOMG_CAS_U64 || op->kind == OP_ATOMG_FP || op->kind == OP_REDG_FP; }
static int op_uses_rd_bar(const CodeOp *op) { return op->need_rd != 0u; }
static void mark_needed_rd_bars(KernelCompiler *kc, const OpCfg *g) {
    uint32_t wr_cnt[256] = {0}, wr_b0[256] = {0}; int b0_clean = g->nb > 0u && kc->ops[g->blk_s[0]]->kind != OP_LABEL;
    for (size_t b = 0u; b < g->nb; ++b) for (size_t i = g->blk_s[b]; i < g->blk_e[b]; ++i)
        for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t m = kc->ops[i]->writes.w[wi]; m != 0u; m &= m - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u) { wr_cnt[r]++; if (b == 0u && b0_clean) wr_b0[r] = (uint32_t)(i + 1u); } }
    for (size_t b = 0u; b < g->nb; ++b) for (size_t i = g->blk_s[b]; i < g->blk_e[b]; ++i) {
        CodeOp *op = kc->ops[i]; op->need_rd = 0u; op->rd = 7u;
        if (op_is_sync_store(op) || (!op->var_lat && !rset_empty(&op->mem_addr_reads))) { op->need_rd = 1u; continue; }
        if (!op->var_lat || rset_empty(&op->mem_addr_reads)) continue;
        int all_ro = 1; uint8_t need = 1u;
        for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t m = op->mem_addr_reads.w[wi]; m != 0u; m &= m - 1u) {
            uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u && !(wr_cnt[r] == 0u || (wr_cnt[r] == 1u && wr_b0[r] > 0u && wr_b0[r] - 1u < i))) all_ro = 0; }
        if (all_ro) continue;
        for (size_t k = i + 1u; k < g->blk_e[b]; ++k) {
            CodeOp *u = kc->ops[k]; if (rset_intersects(&u->writes, &op->mem_addr_reads)) break;
            if (u->pred == ISA_PT && (rset_intersects(&u->reads, &op->writes) || rset_intersects(&u->writes, &op->writes) || u->is_exit ||
                (u->is_bar && u->kind != OP_LDGDEPBAR && u->kind != OP_DEPBAR_LE && u->kind != OP_NANOSLEEP && u->kind != OP_CS2R_GT && u->kind != OP_BSYNC && u->kind != OP_WARPSYNC_ALL && u->kind != OP_CCTL_IVALL))) { need = 0u; break; } }
        op->need_rd = need; } }
static void bar_step_block(KernelCompiler *kc, size_t bs_idx, size_t be_idx, BarState *bs, BarPassCfg *cfg, uint8_t back_gen, const BarState *hdr_in, Skl2Vec *real_ops) {
    for (size_t i = bs_idx; i < be_idx; ++i) {
        CodeOp *op = kc->ops[i];
        if (op->kind == OP_LABEL) { if (real_ops != NULL) skl2_vec_push(real_ops, op); continue; }
        uint8_t wait_mask = op->forced_wait; RegSet rw = op->reads; rset_or(&rw, &op->writes);
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            for (uint64_t m = rw.w[wi]; m != 0u; m &= m - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u) wait_mask |= bs->wr_bar[r]; }
            for (uint64_t m = op->writes.w[wi]; m != 0u; m &= m - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u) wait_mask |= bs->rd_bar[r]; } }
        for (uint64_t um = op->ureads | op->uwrites; um != 0u; um &= um - 1u) { uint32_t u = (uint32_t)__builtin_ctzll(um); if (u < SKL2_UREG_LIMIT) wait_mask |= bs->uwr_bar[u]; }
        if (op->is_bar) {
            if (op->kind == OP_CCTL_IVALL && op->flags == 1) wait_mask |= bs->acq_mask;
            else if (op->kind == OP_WARPSYNC_ALL) wait_mask |= (uint8_t)((op->flags == 0 ? bs->live_mask : bs->store_mask) & cfg->dyn_mask);
            else if (op->kind == OP_BSYNC) wait_mask |= (uint8_t)(bs->store_mask & cfg->dyn_mask);
            else if (op->kind != OP_LDGDEPBAR && op->kind != OP_DEPBAR_LE && op->kind != OP_NANOSLEEP && op->kind != OP_CS2R_GT) wait_mask |= bs->live_mask;
        } else if (op->is_exit) wait_mask |= bs->live_mask;
        else if (op->kind == OP_BRA && back_gen != 0u) {
            uint8_t pb = (uint8_t)(bs->live_mask & cfg->dyn_mask & back_gen);
            if (op->pred == ISA_PT) wait_mask |= pb;
            else if (pb != 0u) { if (real_ops != NULL) attach_or_emit_wait(real_ops, kc->a, pb); bar_clear_mask(bs, pb); } }
        if (op->var_lat) {
            uint32_t w = op->wr;
            if (op->forced_wr >= 0) {
                w = (uint32_t)op->forced_wr;
                if (!(op->batch_id != 0u && bs->has_bar_batch[w] && bs->bar_batch[w] == op->batch_id) && (bs->live_mask & (1u << w)) != 0u) wait_mask |= (uint8_t)(1u << w);
            } else if (cfg->assign_bars) {
                int found = 0; uint32_t span = cfg->wr_bars - cfg->min_wr;
                uint8_t hm = (hdr_in != NULL && op->a < 255u) ? (uint8_t)(hdr_in->wr_bar[op->a] & (((1u << cfg->wr_bars) - 1u) & ~((1u << cfg->min_wr) - 1u))) : 0u;
                if (hm != 0u && (hm & (hm - 1u)) == 0u && ((bs->live_mask | wait_mask) & hm) == 0u) { w = (uint32_t)__builtin_ctz(hm); found = 1; }
                for (uint32_t step = 0u; !found && step < span; ++step) {
                    uint32_t cand = cfg->min_wr + ((cfg->next_bar - cfg->min_wr + step) % span);
                    if ((bs->live_mask & (1u << cand)) == 0u && (wait_mask & (1u << cand)) == 0u) { w = cand; cfg->next_bar = cfg->min_wr + ((cand - cfg->min_wr + 1u) % span); found = 1; break; } }
                for (uint32_t cand = cfg->wr_bars; !found && cand > cfg->min_wr; --cand)
                    if (bs->bar_count[cand - 1u] < cfg->bar_cap && (wait_mask & (1u << (cand - 1u))) == 0u) { w = cand - 1u; found = 1; break; }
                if (!found) { w = cfg->next_bar; cfg->next_bar = cfg->min_wr + ((cfg->next_bar - cfg->min_wr + 1u) % span); wait_mask |= (uint8_t)(1u << w); }
            } else if (bs->bar_count[w] >= cfg->bar_cap) wait_mask |= (uint8_t)(1u << w);
            if (cfg->assign_bars) op->wr = (uint8_t)w; }
        if (op_uses_rd_bar(op)) { if (cfg->assign_bars) op->rd = (uint8_t)cfg->rd_slot; if (bs->bar_count[op->rd] >= cfg->bar_cap) wait_mask |= (uint8_t)(1u << op->rd); }
        uint8_t self_conflict = (uint8_t)((op->var_lat && (wait_mask & (1u << op->wr)) ? (1u << op->wr) : 0u) | (op_uses_rd_bar(op) && (wait_mask & (1u << op->rd)) ? (1u << op->rd) : 0u));
        if (self_conflict != 0u) { if (real_ops != NULL) attach_or_emit_wait(real_ops, kc->a, self_conflict); wait_mask &= (uint8_t)~self_conflict; bar_clear_mask(bs, self_conflict); }
        if (real_ops != NULL) op->wait = wait_mask;
        if (wait_mask != 0u && op->pred == ISA_PT) bar_clear_mask(bs, wait_mask);
        if (op->var_lat) {
            uint8_t wm = (uint8_t)(1u << op->wr);
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                for (uint64_t m = op->writes.w[wi]; m != 0u; m &= m - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u) { if (op->pred == ISA_PT) bs->wr_bar[r] = wm; else bs->wr_bar[r] |= wm; } }
                if (!op_uses_rd_bar(op)) for (uint64_t m = op->reads.w[wi] & ~op->writes.w[wi]; m != 0u; m &= m - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u) bs->rd_bar[r] |= wm; } }
            for (uint64_t um = op->uwrites; um != 0u; um &= um - 1u) { uint32_t u = (uint32_t)__builtin_ctzll(um); if (u < SKL2_UREG_LIMIT) { if (op->pred == ISA_PT) bs->uwr_bar[u] = wm; else bs->uwr_bar[u] |= wm; } }
            bs->live_mask |= wm; if (op_is_sync_store(op)) bs->store_mask |= wm;
            if ((op->kind == OP_LDG || op->kind == OP_LDG256) && op->flags == 1) bs->acq_mask |= wm;
            bs->has_bar_batch[op->wr] = (uint8_t)(op->batch_id != 0u && (bs->bar_count[op->wr] == 0u || (bs->has_bar_batch[op->wr] && bs->bar_batch[op->wr] == op->batch_id)) ? 1u : 0u);
            bs->bar_batch[op->wr] = bs->has_bar_batch[op->wr] ? op->batch_id : 0u;
            if (bs->bar_count[op->wr] < cfg->bar_cap) bs->bar_count[op->wr]++; }
        if (op_uses_rd_bar(op)) {
            uint8_t rm = (uint8_t)(1u << op->rd);
            for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t m = op->mem_addr_reads.w[wi]; m != 0u; m &= m - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u) bs->rd_bar[r] |= rm; }
            bs->live_mask |= rm; if (op_is_sync_store(op)) bs->store_mask |= rm;
            if ((op->kind == OP_LDG || op->kind == OP_LDG256) && op->flags == 1) bs->acq_mask |= rm;
            bs->has_bar_batch[op->rd] = 0u; bs->bar_batch[op->rd] = 0u;
            if (bs->bar_count[op->rd] < cfg->bar_cap) bs->bar_count[op->rd]++; }
        if (real_ops != NULL) skl2_vec_push(real_ops, op); } }
static void fold_forward_wait_nops(Skl2Vec *ops) {
    size_t w = 0u;
    for (size_t i = 0u; i < ops->len; ++i) {
        CodeOp *op = (CodeOp *)ops->items[i], *prev = w > 0u ? (CodeOp *)ops->items[w - 1u] : NULL, *nxt = i + 1u < ops->len ? (CodeOp *)ops->items[i + 1u] : NULL;
        if (op->kind == OP_NOP && op->wait != 0u && (prev == NULL || prev->kind != OP_BAR_SYNC) && nxt != NULL && nxt->kind != OP_LABEL && nxt->pred == ISA_PT && !nxt->is_branch && !nxt->is_exit && nxt->kind != OP_BAR_SYNC) {
            uint8_t nu = (uint8_t)((nxt->wr < 6u ? (1u << nxt->wr) : 0u) | (nxt->rd < 6u ? (1u << nxt->rd) : 0u));
            if ((op->wait & nu) == 0u) { nxt->wait |= op->wait; continue; } }
        ops->items[w++] = op; }
    ops->len = w; }
static void resolve_scoreboards(KernelCompiler *kc, Skl2Vec *real_ops) {
    if (kc->op_len == 0u) return;
    int min_forced = 6, reserve_sb0 = 0;
    for (size_t i = 0u; i < kc->op_len; ++i) { int8_t fw = kc->ops[i]->forced_wr; if (fw == 0) reserve_sb0 = 1; else if (fw > 0 && fw < min_forced) min_forced = fw; }
    uint32_t dyn_bars = (uint32_t)min_forced, min_wr = reserve_sb0 ? 1u : 0u;
    if (dyn_bars <= min_wr + 1u) skl2_fail(kc->err, "E_PIPELINE_SHAPE", kc->file, kc->cur_line, "pipeline stage count leaves no dynamic scoreboard when ldgdepbar reserves SB0");
    BarPassCfg cfg = { min_wr, dyn_bars - 1u, dyn_bars - 1u, min_wr, 32u, (uint8_t)((1u << dyn_bars) - 1u), 1 };
    OpCfg g; op_cfg_build(kc->ops, kc->op_len, &g); mark_needed_rd_bars(kc, &g);
    uint8_t *back_gen = (uint8_t *)skl2_xcalloc(g.nb, sizeof(uint8_t)); int *hdr_of = (int *)skl2_xmalloc((g.nb > 0u ? g.nb : 1u) * sizeof(int));
    for (size_t b = 0u; b < g.nb; ++b) hdr_of[b] = -1;
    for (size_t eb = 0u; eb < g.nb; ++eb) for (int k = 0; k < 2; ++k) if (g.succ[eb][k] >= 0 && g.succ[eb][k] <= (int)eb)
        for (size_t m = (size_t)g.succ[eb][k]; m <= eb; ++m) if (g.succ[eb][k] > hdr_of[m]) hdr_of[m] = g.succ[eb][k];
    BarState *in_a = (BarState *)skl2_xcalloc(g.nb, sizeof(BarState));
    for (size_t b = 0u; b < g.nb; ++b) {
        BarState cur = in_a[b]; bar_step_block(kc, g.blk_s[b], g.blk_e[b], &cur, &cfg, 0u, hdr_of[b] >= 0 ? &in_a[hdr_of[b]] : NULL, NULL);
        for (int k = 0; k < 2; ++k) if (g.succ[b][k] > (int)b) (void)bar_meet(&in_a[g.succ[b][k]], &cur, cfg.bar_cap); }
    skl2_xfree(in_a); skl2_xfree(hdr_of); cfg.assign_bars = 0;
    BarState *in_b = (BarState *)skl2_xcalloc(g.nb, sizeof(BarState));
    for (int round = 0; round < 2; ++round) {
        if (round == 1) memset(in_b, 0, g.nb * sizeof(BarState));
        for (int changed = 1; changed;) {
            changed = 0;
            for (size_t b = 0u; b < g.nb; ++b) {
                BarState cur = in_b[b]; bar_step_block(kc, g.blk_s[b], g.blk_e[b], &cur, &cfg, back_gen[b], NULL, NULL);
                for (int k = 0; k < 2; ++k) if (g.succ[b][k] >= 0 && bar_meet(&in_b[g.succ[b][k]], &cur, cfg.bar_cap)) changed = 1; } }
        if (round == 1) break;
        int need_bg = 0;
        for (size_t b = 0u; b < g.nb; ++b) {
            CodeOp *last = kc->ops[g.blk_e[b] - 1u]; if (last->kind != OP_BRA) continue;
            int tb = (int)(intptr_t)skl2_map_get(&g.lbl_blk, last->target_label) - 1; if (tb < 0 || tb > (int)b) continue;
            uint8_t bg = 0u, sat = 0u;
            for (size_t k = g.blk_s[tb]; k < g.blk_e[b]; ++k) { if (kc->ops[k]->var_lat) bg |= (uint8_t)(1u << kc->ops[k]->wr); if (op_uses_rd_bar(kc->ops[k])) bg |= (uint8_t)(1u << kc->ops[k]->rd); }
            for (uint32_t s = 0u; s < SKL2_BAR_COUNT; ++s) if (in_b[tb].bar_count[s] >= cfg.bar_cap) sat |= (uint8_t)(1u << s);
            back_gen[b] = (uint8_t)(bg & sat & cfg.dyn_mask); if (back_gen[b] != 0u) need_bg = 1; }
        if (!need_bg) break; }
    for (size_t b = 0u; b < g.nb; ++b) { BarState cur = in_b[b]; bar_step_block(kc, g.blk_s[b], g.blk_e[b], &cur, &cfg, back_gen[b], NULL, real_ops); }
    fold_forward_wait_nops(real_ops); skl2_xfree(in_b); skl2_xfree(back_gen); op_cfg_free(&g); }
typedef struct SmemRd { uint8_t n, pp[8]; uint32_t lo[8], hi[8]; } SmemRd;
static int smem_rd_add(SmemRd *r, uint32_t lo, uint32_t hi, uint8_t pp) {
    for (uint8_t i = 0u; i < r->n; ++i) { if (r->pp[i] == pp && lo >= r->lo[i] && hi <= r->hi[i]) { return 0; } }
    for (uint8_t i = 0u; i < r->n; ++i) { if (r->pp[i] == pp && lo <= r->hi[i] && hi >= r->lo[i]) { if (lo < r->lo[i]) { r->lo[i] = lo; } if (hi > r->hi[i]) { r->hi[i] = hi; } return 1; } }
    if (r->n == 8u) { r->lo[7] = 0u; r->hi[7] = 0x3FFFFFFFu; r->pp[7] = 0u; return 1; }
    r->lo[r->n] = lo; r->hi[r->n] = hi; r->pp[r->n++] = pp; return 1; }
static int smem_rd_hit(const SmemRd *r, uint32_t lo, uint32_t hi, uint8_t wr_pp) {
    for (uint8_t i = 0u; i < r->n; ++i) { if (lo <= r->hi[i] && hi >= r->lo[i] && !(r->pp[i] != 0u && wr_pp == (uint8_t)(r->pp[i] ^ 1u))) { return 1; } }
    return 0; }
static uint32_t ur_b_lo(uint32_t u, const uint32_t mn[320], const uint32_t mx[320]) { return u == ISA_URZ ? 0u : (u < 63u && mn[256u + u] <= mx[256u + u] ? mn[256u + u] : 0u); }
static uint32_t ur_b_hi(uint32_t u, const uint32_t mn[320], const uint32_t mx[320], const uint32_t kz[320]) { return u == ISA_URZ ? 0u : (u < 63u && mn[256u + u] <= mx[256u + u] ? mx[256u + u] : ~(u < 63u ? kz[256u + u] : 0u)); }
static void opt_op_bounds(const CodeOp *op, const uint32_t mn[320], const uint32_t mx[320], const uint32_t kz[320], const int8_t pv[8], uint32_t blk_t, uint32_t nk, uint32_t *out_mn, uint32_t *out_mx) {
    uint32_t lb = op->b == ISA_RZ ? 0u : (op->b < 255u && mn[op->b] <= mx[op->b] ? mn[op->b] : 0u), hb = op->b == ISA_RZ ? 0u : (op->b < 255u && mn[op->b] <= mx[op->b] ? mx[op->b] : ~reg_kz(kz, op->b));
    uint32_t lc = op->c == ISA_RZ ? 0u : (op->c < 255u && mn[op->c] <= mx[op->c] ? mn[op->c] : 0u), hc = op->c == ISA_RZ ? 0u : (op->c < 255u && mn[op->c] <= mx[op->c] ? mx[op->c] : ~reg_kz(kz, op->c)), lo = 0u, hi = ~nk;
    if (op->kind == OP_MOV_I) { lo = hi = op->imm; } else if (op->kind == OP_MOV_R) { lo = lb; hi = hb; } else if (op->kind == OP_MOV_U) { lo = ur_b_lo(op->b, mn, mx); hi = ur_b_hi(op->b, mn, mx, kz); }
    else if (op->kind == OP_S2R && (op->b == ISA_SR_LANEID || (op->b == ISA_SR_TID_X && blk_t > 0u))) { hi = op->b == ISA_SR_LANEID ? 31u : (blk_t - 1u); }
    else if (op->kind == OP_SHF_R_I && op->flags == 0 && op->b < 32u) { lo = lc >> op->b; hi = hc >> op->b; }
    else if (op->kind == OP_SHF_L_I && op->flags == 0 && op->c == ISA_RZ && op->imm < 32u && ((uint64_t)hb << op->imm) <= 0x7FFFFFFFull) { lo = lb << op->imm; hi = hb << op->imm; }
    else if (op->kind == OP_IADD3_I && op->flags == 0 && (uint64_t)hb + op->imm + hc <= 0x7FFFFFFFull) { lo = lb + op->imm + lc; hi = hb + op->imm + hc; }
    else if (op->kind == OP_IADD3_R && op->flags == 0) {
        uint32_t ld = op->d == ISA_RZ ? 0u : (op->d < 255u && mn[op->d] <= mx[op->d] ? mn[op->d] : 0u), hd = op->d == ISA_RZ ? 0u : (op->d < 255u && mn[op->d] <= mx[op->d] ? mx[op->d] : ~reg_kz(kz, op->d));
        if ((uint64_t)hb + hc + hd <= 0x7FFFFFFFull) { lo = lb + lc + ld; hi = hb + hc + hd; } }
    else if (op->kind == OP_IMAD_I && op->flags == 0 && (uint64_t)hb * op->imm + hc <= 0x7FFFFFFFull) { lo = lb * op->imm + lc; hi = hb * op->imm + hc; }
    else if (op->kind == OP_LOP3_I && op->c == ISA_RZ && op->d == 0xFCu) { lo = lb | op->imm; hi = hb | op->imm; }
    else if (op->kind == OP_LOP3_I && op->c == ISA_RZ && op->d == 0xC0u) { hi = hb < op->imm ? hb : op->imm; }
    else if (op->kind == OP_LOP3_I && op->c == ISA_RZ && op->d == 0x3Cu && lb == hb) { lo = hi = lb ^ op->imm; }
    else if (op->kind == OP_SEL_I && op->c < 8u) { int8_t p = op->c == 7u ? 1 : pv[op->c]; if (p >= 0) { int cb = p ^ (op->flags & 1); lo = cb ? lb : op->imm; hi = cb ? hb : op->imm; } else { lo = lb < op->imm ? lb : op->imm; hi = hb > op->imm ? hb : op->imm; } }
    else if (op->kind == OP_SEL_R && op->d < 8u) { int8_t p = op->d == 7u ? 1 : pv[op->d]; if (p >= 0) { int cb = p ^ (op->flags & 1); lo = cb ? lb : lc; hi = cb ? hb : hc; } else { lo = lb < lc ? lb : lc; hi = hb > hc ? hb : hc; } }
    *out_mn = lo; *out_mx = hi < ~nk ? hi : ~nk; }
static void war_eval_setp(uint32_t lb, uint32_t hb, uint32_t rb, uint32_t rh, uint32_t cmp, int is_u, int8_t *out_p) {
    if (cmp >= 1u && cmp <= 6u && lb == hb && rb == rh) *out_p = (int8_t)opt_eval_icmp(lb, rb, cmp, is_u);
    else if (cmp >= 1u && cmp <= 6u && is_u && rb == rh && lb <= hb && (cmp == ISA_CMP_EQ || cmp == ISA_CMP_NE) && (rb < lb || rb > hb)) *out_p = (int8_t)(cmp == ISA_CMP_NE);
    else *out_p = -1; }
static void war_step_op_state(const CodeOp *op, uint32_t kz[320], uint32_t mn[320], uint32_t mx[320], int8_t pv[8], uint32_t blk_t) {
    if (op->pred == ISA_PT && is_single_gpr_wr(op)) { uint32_t nk = op->kind == OP_MOV_U ? (op->b == ISA_URZ ? ~0u : (op->b < 63u ? kz[256u + op->b] : 0u)) : opt_op_kz(op, kz, blk_t); opt_op_bounds(op, mn, mx, kz, pv, blk_t, nk, &mn[op->a], &mx[op->a]); kz[op->a] = nk; }
    else for (uint32_t w = 0u; w < 255u; ++w) if (rset_has(&op->writes, w)) { kz[w] = mn[w] = 0u; mx[w] = ~0u; }
    if (op->pred == ISA_PT && (op->kind == OP_ISETP_I || op->kind == OP_ISETP_R) && op->a < 7u) {
        uint32_t lb = op->b == ISA_RZ ? 0u : (op->b < 255u && mn[op->b] <= mx[op->b] ? mn[op->b] : 0u), hb = op->b == ISA_RZ ? 0u : (op->b < 255u && mn[op->b] <= mx[op->b] ? mx[op->b] : ~reg_kz(kz, op->b));
        uint32_t rb = op->kind == OP_ISETP_I ? op->imm : (op->c == ISA_RZ ? 0u : (op->c < 255u && mn[op->c] <= mx[op->c] ? mn[op->c] : 0u)), rh = op->kind == OP_ISETP_I ? op->imm : (op->c == ISA_RZ ? 0u : (op->c < 255u && mn[op->c] <= mx[op->c] ? mx[op->c] : ~reg_kz(kz, op->c)));
        war_eval_setp(lb, hb, rb, rh, op->kind == OP_ISETP_I ? op->c : op->d, op->flags != 0, &pv[op->a]);
    } else if (op->pwrites != 0u) for (uint32_t p = 0u; p < 7u; ++p) if ((op->pwrites & (1u << p)) != 0u) pv[p] = -1;
    if (op->pred == ISA_PT && (op->kind == OP_UISETP_I || op->kind == OP_UISETP_R) && op->a == 0u)
        war_eval_setp(ur_b_lo(op->b, mn, mx), ur_b_hi(op->b, mn, mx, kz), op->kind == OP_UISETP_I ? op->imm : ur_b_lo(op->c, mn, mx), op->kind == OP_UISETP_I ? op->imm : ur_b_hi(op->c, mn, mx, kz), op->kind == OP_UISETP_I ? op->c : op->d, op->flags != 0, &pv[7]);
    else if ((op->uwrites >> 63u) != 0ull) pv[7] = -1;
    if ((op->uwrites & ((1ull << 63u) - 1ull)) != 0ull) {
        uint32_t lb = ur_b_lo(op->b, mn, mx), hb = ur_b_hi(op->b, mn, mx, kz), lc = ur_b_lo(op->c, mn, mx), hc = ur_b_hi(op->c, mn, mx, kz), ld = ur_b_lo(op->d, mn, mx), hd = ur_b_hi(op->d, mn, mx, kz), ulo = 0u, uhi = ~0u, unk = 0u; int ok = 1;
        if (op->kind == OP_UMOV_I) ulo = uhi = op->imm;
        else if (op->kind == OP_UMOV_R) { ulo = lb; uhi = hb; unk = op->b == ISA_URZ ? ~0u : (op->b < 63u ? kz[256u + op->b] : 0u); }
        else if (op->kind == OP_R2UR) { ulo = op->b == ISA_RZ ? 0u : (op->b < 255u && mn[op->b] <= mx[op->b] ? mn[op->b] : 0u); uhi = op->b == ISA_RZ ? 0u : (op->b < 255u && mn[op->b] <= mx[op->b] ? mx[op->b] : ~reg_kz(kz, op->b)); unk = reg_kz(kz, op->b); }
        else if (op->kind == OP_UIADD3_I && op->flags == 0 && (uint64_t)hb + op->imm + hc <= 0x7FFFFFFFull) { ulo = lb + op->imm + lc; uhi = hb + op->imm + hc; }
        else if (op->kind == OP_UIADD3_R && op->flags == 0 && (uint64_t)hb + hc + hd <= 0x7FFFFFFFull) { ulo = lb + lc + ld; uhi = hb + hc + hd; }
        else if (op->kind == OP_UIMAD_I && (uint64_t)hb * op->imm + hc <= 0x7FFFFFFFull) { ulo = lb * op->imm + lc; uhi = hb * op->imm + hc; }
        else if (op->kind == OP_USHF_L_I && op->c == ISA_URZ && op->imm < 32u && ((uint64_t)hb << op->imm) <= 0x7FFFFFFFull) { ulo = lb << op->imm; uhi = hb << op->imm; }
        else if (op->kind == OP_USHF_R_I && op->flags == 0 && op->b < 32u) { ulo = lc >> op->b; uhi = hc >> op->b; }
        else if (op->kind == OP_ULOP3_I && op->c == ISA_URZ && (op->d == 0xFCu || op->d == 0xC0u || (op->d == 0x3Cu && lb == hb))) { if (op->d == 0xFCu) { ulo = lb | op->imm; uhi = hb | op->imm; } else if (op->d == 0xC0u) { uhi = hb < op->imm ? hb : op->imm; } else { ulo = uhi = lb ^ op->imm; } }
        else ok = 0;
        if (ok && op->a < 63u && (op->pred == ISA_PT || op->pred == 8u)) {
            if (ulo == uhi) unk = ~ulo;
            uint32_t u = 256u + op->a;
            if (op->pred == ISA_PT) { mn[u] = ulo; mx[u] = uhi; kz[u] = unk; }
            else if (pv[7] >= 0) { if (pv[7] ^ (op->pred_neg & 1)) { mn[u] = ulo; mx[u] = uhi; kz[u] = unk; } }
            else { uint32_t ol = ur_b_lo(op->a, mn, mx), oh = ur_b_hi(op->a, mn, mx, kz); mn[u] = ol < ulo ? ol : ulo; mx[u] = oh > uhi ? oh : uhi; kz[u] &= unk; }
        } else for (uint64_t m = op->uwrites & ((1ull << 63u) - 1ull); m != 0ull; m &= m - 1ull) { uint32_t u = 256u + (uint32_t)__builtin_ctzll(m); kz[u] = mn[u] = 0u; mx[u] = ~0u; } } }
static int smem_op_span(const KernelCompiler *kc, const uint32_t kz[320], const uint32_t mn[320], const uint32_t mx[320], const CodeOp *op, uint32_t sym, uint32_t *w0, uint32_t *w1) {
    const SmemEntry *se = (const SmemEntry *)skl2_map_get(&kc->smem, kc->smem.order[sym - 1u]); uint64_t seb = (uint64_t)se->count * (uint64_t)se->elem_bytes;
    uint32_t ra = (op->kind == OP_STS || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32) ? op->a : op->b; int32_t disp = (op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32) ? 0 : op->offset;
    uint32_t nb = op->kind == OP_STS ? (op->flags == 2 ? 16u : (op->flags == 1 ? 8u : 4u)) : (op->kind == OP_LDS_W ? (op->d == 0x08000C00u ? 16u : (op->d == 0x08000A00u ? 8u : 4u)) : (op->kind == OP_LDGSTS32 ? 4u : 16u));
    uint32_t ka = reg_kz(kz, ra), lo_a = ra == ISA_RZ ? 0u : (ra < 255u && mn[ra] <= mx[ra] ? mn[ra] : 0u), hi_a = ra == ISA_RZ ? 0u : (ra < 255u && mn[ra] <= mx[ra] && mx[ra] < ~ka ? mx[ra] : ~ka);
    if (hi_a >= 0x40000000u) { *w0 = 0u; *w1 = seb > 4ull ? (uint32_t)((seb - 1ull) >> 2u) : 0u; return 1; }
    int64_t lo_b = (int64_t)lo_a + disp - (int64_t)se->offset, hi_b = (int64_t)hi_a + disp - (int64_t)se->offset + (int64_t)nb - 1;
    if (hi_b < 0 || lo_b >= (int64_t)seb) { *w0 = 0u; *w1 = 0u; return 0; }
    if (lo_b < 0) { lo_b = 0; } if ((uint64_t)hi_b >= seb && seb > 0ull) { hi_b = (int64_t)(seb - 1ull); }
    *w0 = (uint32_t)((uint64_t)lo_b >> 2u); *w1 = (uint64_t)hi_b >> 2u > 0x3FFFFFFFull ? 0x3FFFFFFFu : (uint32_t)((uint64_t)hi_b >> 2u); return 1; }
static int is_head_bar_hdr(const KernelCompiler *kc, const OpCfg *g, size_t hb) {
    uint8_t vis[512] = {0}; size_t q[64], qh = 0u, qt = 0u; if (hb >= 512u) return 0;
    for (q[qt++] = hb, vis[hb] = 1u; qh < qt;) {
        size_t b = q[qh++]; int s0 = g->succ[b][0], s1 = g->succ[b][1], bs[2] = { s0, s1 };
        for (size_t i = g->blk_s[b]; i < g->blk_e[b]; ++i) if (((kc->ops[i]->f >> 2u) & 63u) != 0u) return 0;
        if (s0 >= 0 && s1 >= 0) for (int k = 0; k < 2; ++k) { size_t tb = (size_t)bs[k], jb = (size_t)bs[1 - k]; if (g->succ[tb][0] == (int)jb && g->succ[tb][1] < 0) for (size_t i = g->blk_s[tb]; i < g->blk_e[tb]; ++i) if (kc->ops[i]->kind == OP_BAR_SYNC && kc->ops[i]->flags == 2) return 1; }
        for (int k = 0; k < 2 && qt < 64u; ++k) { int nx = g->succ[b][k]; if (nx >= (int)hb && nx < 512 && !vis[nx]) { vis[nx] = 1u; q[qt++] = (size_t)nx; } } }
    return 0; }
static int is_tail_bar_latch(const KernelCompiler *kc, const OpCfg *g, size_t lj) {
    if ((g->succ[lj][0] >= 0 && g->succ[lj][0] <= (int)lj) + (g->succ[lj][1] >= 0 && g->succ[lj][1] <= (int)lj) == 0) return 0;
    for (size_t i = g->blk_s[lj]; i < g->blk_e[lj]; ++i) if (((kc->ops[i]->f >> 2u) & 63u) != 0u) return 0;
    for (size_t m = 0u; m < g->nb; ++m) if (m == lj || (g->succ[m][0] == (int)lj && g->succ[m][1] < 0)) {
        int ok = 1; for (size_t i = g->blk_s[m]; m != lj && i < g->blk_e[m]; ++i) if (((kc->ops[i]->f >> 2u) & 63u) != 0u) ok = 0;
        for (size_t p = 0u; ok && p < g->nb; ++p) { int s0 = g->succ[p][0], s1 = g->succ[p][1], sb = s0 == (int)m ? s1 : (s1 == (int)m ? s0 : -1); if (sb >= 0 && g->succ[sb][0] == (int)m && g->succ[sb][1] < 0) for (size_t i = g->blk_s[sb]; i < g->blk_e[sb]; ++i) if (kc->ops[i]->kind == OP_BAR_SYNC || kc->ops[i]->kind == OP_UCGABAR_WAIT) return 1; } }
    return 0; }
static void verify_smem_war(KernelCompiler *kc) {
    size_t ns = kc->smem.len, nb0 = 1u, nbz = 3u; if (kc->kdef->block <= 32u || ns == 0u || ns > 32u || kc->op_len == 0u) return;
    OpCfg g; op_cfg_build(kc->ops, kc->op_len, &g); if (g.nb > 0u) { nb0 = g.nb; nbz = g.nb * 3u; }
    uint8_t *bhdr = (uint8_t *)skl2_xcalloc(nb0, 1u), *bhas_bar = (uint8_t *)skl2_xcalloc(nb0, 1u), *rch = (uint8_t *)skl2_xcalloc(nbz, 1u); uint32_t *bwr_m = (uint32_t *)skl2_xcalloc(nb0, sizeof(uint32_t)); rch[0] = 1u;
    for (size_t b = 0u; b < g.nb; ++b) for (size_t i = g.blk_s[b]; i < g.blk_e[b]; ++i) { const CodeOp *op = kc->ops[i]; uint32_t sym = (op->f >> 2u) & 63u; if (op->kind == OP_BAR_SYNC || op->kind == OP_UCGABAR_WAIT) bhas_bar[b] = 1u; if ((op->kind == OP_STS || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32) && sym > 0u && sym <= ns) bwr_m[b] |= (1u << (sym - 1u)); }
    for (size_t b = 0u; b < g.nb; ++b) for (int k = 0; k < 2; ++k) if (g.succ[b][k] >= 0 && (size_t)g.succ[b][k] <= b) for (size_t m = (size_t)g.succ[b][k]; m <= b; ++m) if (bhas_bar[m]) { bhdr[(size_t)g.succ[b][k]] = 1u; break; }
    uint32_t (*in_kz)[320] = (uint32_t (*)[320])skl2_xmalloc(nbz * sizeof(*in_kz)), (*in_mn)[320] = (uint32_t (*)[320])skl2_xmalloc(nbz * sizeof(*in_mn)), (*in_mx)[320] = (uint32_t (*)[320])skl2_xcalloc(nbz, sizeof(*in_mx)); int8_t (*in_pv)[8] = (int8_t (*)[8])skl2_xmalloc(nbz * sizeof(*in_pv));
    memset(in_kz, 0xFF, nbz * sizeof(*in_kz)); memset(in_mn, 0xFF, nbz * sizeof(*in_mn)); memset(in_pv, -2, nbz * sizeof(*in_pv)); memset(in_pv[0], -1, sizeof(in_pv[0]));
    for (int chg = 1; chg;) { chg = 0; for (size_t b = 0u; b < g.nb; ++b) for (size_t ph = 0u; ph < 3u; ++ph) {
        size_t st = b * 3u + ph; if (!rch[st]) continue;
        uint32_t kz[320], mn[320], mx[320]; int8_t pv[8]; memcpy(kz, in_kz[st], sizeof(kz)); memcpy(mn, in_mn[st], sizeof(mn)); memcpy(mx, in_mx[st], sizeof(mx)); memcpy(pv, in_pv[st], sizeof(pv));
        for (size_t i = g.blk_s[b]; i < g.blk_e[b]; ++i) war_step_op_state(kc->ops[i], kz, mn, mx, pv, kc->kdef->block);
        for (int k = 0; k < 2; ++k) if (g.succ[b][k] >= 0) {
            size_t sb = (size_t)g.succ[b][k], nph = (b < sb && bhdr[sb]) ? 0u : ((sb <= b && bhdr[sb]) ? ((ph + 1u) % 3u) : ph), nst = sb * 3u + nph; if (!rch[nst]) { rch[nst] = 1u; chg = 1; }
            for (size_t p = 0u; p < 8u; ++p) { int8_t np = in_pv[nst][p] == -2 ? pv[p] : (in_pv[nst][p] == pv[p] ? pv[p] : -1); if (np != in_pv[nst][p]) { in_pv[nst][p] = np; chg = 1; } }
            for (size_t r = 0u; r < 319u; ++r) if (r != 255u) {
                if ((in_kz[nst][r] & kz[r]) != in_kz[nst][r]) { in_kz[nst][r] &= kz[r]; chg = 1; }
                if (mn[r] <= mx[r] && (in_mn[nst][r] > in_mx[nst][r] || mn[r] < in_mn[nst][r] || mx[r] > in_mx[nst][r])) { int init = in_mn[nst][r] > in_mx[nst][r]; in_mn[nst][r] = init ? mn[r] : (mn[r] < in_mn[nst][r] ? (sb <= b ? 0u : mn[r]) : in_mn[nst][r]); in_mx[nst][r] = init ? mx[r] : (mx[r] > in_mx[nst][r] ? (sb <= b ? ~0u : mx[r]) : in_mx[nst][r]); chg = 1; } } } } }
    uint8_t (*in_wr)[32] = (uint8_t (*)[32])skl2_xcalloc(nbz, sizeof(*in_wr)), *tbar = (uint8_t *)skl2_xcalloc(nb0, 1u), *hbar = (uint8_t *)skl2_xcalloc(nb0, 1u); int32_t (*in_r3)[32] = (int32_t (*)[32])skl2_xmalloc(nbz * sizeof(*in_r3)), (*in_sw)[32] = (int32_t (*)[32])skl2_xmalloc(nbz * sizeof(*in_sw));
    memset(in_r3, 0xFF, nbz * sizeof(*in_r3)); memset(in_sw, 0xFF, nbz * sizeof(*in_sw)); int64_t bspan = (int64_t)kc->kdef->block * 4ll; SmemRd (*in_rd)[4][32] = (SmemRd (*)[4][32])skl2_xcalloc(nbz, sizeof(*in_rd)), (*in_swr)[32] = (SmemRd (*)[32])skl2_xcalloc(nbz, sizeof(*in_swr));
    for (size_t b = 0u; b < g.nb; ++b) { tbar[b] = (uint8_t)is_tail_bar_latch(kc, &g, b); hbar[b] = (uint8_t)is_head_bar_hdr(kc, &g, b); }
    for (int chg = 1; chg;) { chg = 0; for (size_t b = 0u; b < g.nb; ++b) for (size_t ph = 0u; ph < 3u; ++ph) {
        size_t st = b * 3u + ph; if (!rch[st]) continue;
        uint8_t wr[32]; int32_t r3[32], rsw[32]; SmemRd rd[4][32], swr[32]; uint32_t kz[320], mn[320], mx[320]; int8_t pv[8];
        memcpy(wr, in_wr[st], sizeof(wr)); memcpy(r3, in_r3[st], sizeof(r3)); memcpy(rsw, in_sw[st], sizeof(rsw)); memcpy(rd, in_rd[st], sizeof(rd)); memcpy(swr, in_swr[st], sizeof(swr)); memcpy(kz, in_kz[st], sizeof(kz)); memcpy(mn, in_mn[st], sizeof(mn)); memcpy(mx, in_mx[st], sizeof(mx)); memcpy(pv, in_pv[st], sizeof(pv));
        for (size_t i = g.blk_s[b]; i < g.blk_e[b]; ++i) {
            const CodeOp *op = kc->ops[i]; uint8_t pp = (uint8_t)((op->f >> 16u) & 0xFFu); uint32_t tsh = (op->f >> 24u) & 0xFFu, sw = (op->f >> 8u) & 0xFFu, sym = (op->f >> 2u) & 63u, priv = op->f & 3u, w0, w1;
            int64_t se_off = (sym > 0u && sym <= ns) ? (int64_t)((const SmemEntry *)skl2_map_get(&kc->smem, kc->smem.order[sym - 1u]))->offset : 0; int32_t md = tsh >= 2u ? (0x1000000 | (int32_t)tsh) : (int32_t)(((((int64_t)op->offset - se_off) % bspan) + bspan) % bspan);
            if (priv == 3u && tsh == 0u && md == 0 && (op->kind == OP_LDS_W || op->kind == OP_STS)) priv = 1u;
            if (op->kind == OP_BAR_SYNC || op->kind == OP_UCGABAR_WAIT) { for (size_t s = 0u; s < ns; ++s) { if (wr[s]) wr[s] = 2u; rd[0][s].n = rd[1][s].n = rd[2][s].n = rd[3][s].n = swr[s].n = 0u; r3[s] = rsw[s] = -1; } }
            else if ((op->kind == OP_LDS_W || op->kind == OP_LDSM_X4 || op->kind == OP_LDSM_X2) && sym > 0u && sym <= ns && wr[sym - 1u] == 2u) {
                size_t s = sym - 1u; if (!smem_op_span(kc, kz, mn, mx, op, sym, &w0, &w1)) continue;
                if (sw > 0u) { if (rsw[s] == -1 || rsw[s] == (int32_t)sw) { rsw[s] = (int32_t)sw; (void)smem_rd_add(&swr[s], w0, w1, pp); } else { for (uint8_t j = 0u; j < swr[s].n; ++j) (void)smem_rd_add(&rd[0][s], swr[s].lo[j], swr[s].hi[j], swr[s].pp[j]); swr[s].n = 0u; rsw[s] = -2; (void)smem_rd_add(&rd[0][s], w0, w1, pp); } }
                else if (priv < 3u) (void)smem_rd_add(&rd[priv][s], w0, w1, pp);
                else if (op->kind == OP_LDS_W && r3[s] != -2 && (r3[s] == -1 || r3[s] == md)) { r3[s] = md; (void)smem_rd_add(&rd[3][s], w0, w1, pp); }
                else { r3[s] = -2; (void)smem_rd_add(&rd[0][s], w0, w1, pp); }
            } else if ((op->kind == OP_STS || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32) && sym > 0u && sym <= ns) {
                if (op->pred < 7u && pv[op->pred] == (op->pred_neg & 1)) continue;
                size_t s = sym - 1u; if (!smem_op_span(kc, kz, mn, mx, op, sym, &w0, &w1)) continue;
                if ((rsw[s] > 0 && sw != (uint32_t)rsw[s] && smem_rd_hit(&swr[s], w0, w1, pp)) || smem_rd_hit(&rd[0][s], w0, w1, pp) || (priv != 1u && smem_rd_hit(&rd[1][s], w0, w1, pp)) || (priv != 2u && smem_rd_hit(&rd[2][s], w0, w1, pp)) || (!(priv == 3u && op->kind == OP_STS && r3[s] == md) && smem_rd_hit(&rd[3][s], w0, w1, pp))) {
                    skl2_xfree(bwr_m); skl2_xfree(rch); skl2_xfree(bhas_bar); skl2_xfree(bhdr); skl2_xfree(in_pv); skl2_xfree(in_mx); skl2_xfree(in_mn); skl2_xfree(in_kz); skl2_xfree(hbar); skl2_xfree(tbar); skl2_xfree(in_swr); skl2_xfree(in_rd); skl2_xfree(in_sw); skl2_xfree(in_r3); skl2_xfree(in_wr); op_cfg_free(&g);
                    skl2_fail(kc->err, "E_SMEM_WAR", kc->file, kc->kdef->line, "shared array '%s' in kernel '%s' overwritten before barrier() after cross-warp read", strip_synth_pfx(kc->smem.order[s]), kc->kdef->name); }
                if (!wr[s]) wr[s] = 1u; }
            war_step_op_state(op, kz, mn, mx, pv, kc->kdef->block); }
        for (int k = 0; k < 2; ++k) if (g.succ[b][k] >= 0) {
            size_t sb = (size_t)g.succ[b][k], nph = (b < sb && bhdr[sb]) ? 0u : ((sb <= b && bhdr[sb]) ? ((ph + 1u) % 3u) : ph), nst = sb * 3u + nph; int back = sb <= b, clr = (tbar[b] || hbar[sb]) && back; uint32_t lwm = 0u;
            if (back) for (size_t m = sb; m <= b; ++m) lwm |= bwr_m[m];
            for (size_t s = 0u; s < ns; ++s) {
                int fpp = back && ((lwm & (1u << s)) != 0u); uint8_t nw = clr && wr[s] ? 2u : wr[s]; int32_t n3 = clr ? -1 : ((back && (r3[s] & 0x1000000) != 0) ? -2 : r3[s]), nsw = clr ? -1 : rsw[s];
                if (nsw != -1 && in_sw[nst][s] != nsw) { if (in_sw[nst][s] == -1 && nsw > 0) { in_sw[nst][s] = nsw; chg = 1; } else { for (uint8_t j = 0u; j < in_swr[nst][s].n; ++j) if (smem_rd_add(&in_rd[nst][0][s], in_swr[nst][s].lo[j], in_swr[nst][s].hi[j], in_swr[nst][s].pp[j])) chg = 1; if (!clr) for (uint8_t j = 0u; j < swr[s].n; ++j) if (smem_rd_add(&in_rd[nst][0][s], swr[s].lo[j], swr[s].hi[j], (uint8_t)(fpp && swr[s].pp[j] ? (swr[s].pp[j] ^ 1u) : swr[s].pp[j]))) chg = 1; in_swr[nst][s].n = 0u; if (in_sw[nst][s] != -2) { in_sw[nst][s] = -2; chg = 1; } } }
                else if (!clr && nsw > 0) for (uint8_t j = 0u; j < swr[s].n; ++j) if (smem_rd_add(&in_swr[nst][s], swr[s].lo[j], swr[s].hi[j], (uint8_t)(fpp && swr[s].pp[j] ? (swr[s].pp[j] ^ 1u) : swr[s].pp[j]))) chg = 1;
                if (n3 != -1 && in_r3[nst][s] != n3) { if (in_r3[nst][s] == -1 && n3 >= 0) { in_r3[nst][s] = n3; chg = 1; } else { for (uint8_t j = 0u; j < in_rd[nst][3][s].n; ++j) if (smem_rd_add(&in_rd[nst][0][s], in_rd[nst][3][s].lo[j], in_rd[nst][3][s].hi[j], in_rd[nst][3][s].pp[j])) chg = 1; if (!clr) for (uint8_t j = 0u; j < rd[3][s].n; ++j) if (smem_rd_add(&in_rd[nst][0][s], rd[3][s].lo[j], rd[3][s].hi[j], (uint8_t)(fpp && rd[3][s].pp[j] ? (rd[3][s].pp[j] ^ 1u) : rd[3][s].pp[j]))) chg = 1; in_rd[nst][3][s].n = 0u; if (in_r3[nst][s] != -2) { in_r3[nst][s] = -2; chg = 1; } } }
                if (nw > in_wr[nst][s]) { in_wr[nst][s] = nw; chg = 1; }
                if (!clr) for (int m = 0; m < 4; ++m) if (m != 3 || in_r3[nst][s] != -2) for (uint8_t j = 0u; j < rd[m][s].n; ++j) if (smem_rd_add(&in_rd[nst][m][s], rd[m][s].lo[j], rd[m][s].hi[j], (uint8_t)(fpp && rd[m][s].pp[j] ? (rd[m][s].pp[j] ^ 1u) : rd[m][s].pp[j]))) chg = 1; } } } }
    skl2_xfree(bwr_m); skl2_xfree(rch); skl2_xfree(bhas_bar); skl2_xfree(bhdr); skl2_xfree(in_pv); skl2_xfree(in_mx); skl2_xfree(in_mn); skl2_xfree(in_kz); skl2_xfree(hbar); skl2_xfree(tbar); skl2_xfree(in_swr); skl2_xfree(in_rd); skl2_xfree(in_sw); skl2_xfree(in_r3); skl2_xfree(in_wr); op_cfg_free(&g); }
static int try_fwd_phys_mov(KernelCompiler *kc, size_t i, size_t be, const RegSet *lout) {
    if (kc->ops[i]->pred != ISA_PT) return 0;
    uint32_t rd = kc->ops[i]->a, rs = kc->ops[i]->b; int killed = 0; size_t last_u = i, slow_end = 0u;
    for (size_t k = i + 1u; k < be; ++k) {
        CodeOp *u = kc->ops[k]; if (u->pipe == PIPE_MMA && rset_has(&u->reads, rs) && k + 20u > slow_end) slow_end = k + 20u;
        if (rset_has(&u->mem_addr_reads, rd) && !rset_has(&u->reads, rd)) return 0;
        if (rset_has(&u->reads, rd)) {
            if (u->pred != ISA_PT && (rset_has(&u->writes, rd) || rset_has(&u->writes, rs))) return 0;
            OpGprSlot sl[6]; size_t sn = op_gpr_operands(u, sl), dsn = 0u; int slow = 0, hit = 0, bad = 0;
            (void)opt_scalar_slots(u, &dsn, &slow); if (u->var_lat || !rset_empty(&u->mem_addr_reads)) slow = 1;
            for (size_t s = 0u; s < sn; ++s) if (!sl[s].is_wr && *sl[s].reg < 255u) { if (*sl[s].reg == rd && sl[s].width == 1u) hit = 1; else if (rd >= *sl[s].reg && rd < *sl[s].reg + sl[s].width) bad = 1; }
            if (!hit || bad) return 0;
            last_u = k; if ((slow || u->pipe == PIPE_MMA) && k + (u->pipe == PIPE_MMA ? 20u : 8u) > slow_end) slow_end = k + (u->pipe == PIPE_MMA ? 20u : 8u); }
        if (rset_has(&u->writes, rd)) { if (u->pred != ISA_PT) return 0; killed = 1; break; }
        if (rset_has(&u->writes, rs)) {
            if (k <= slow_end) return 0;
            for (size_t m = k + 1u; m < be; ++m) { if (rset_has(&kc->ops[m]->reads, rd) || rset_has(&kc->ops[m]->mem_addr_reads, rd)) return 0; if (kc->ops[m]->pred == ISA_PT && rset_has(&kc->ops[m]->writes, rd)) { killed = 1; break; } }
            break; } }
    if (!killed && rset_has(lout, rd)) return 0;
    for (size_t k = i + 1u; k <= last_u; ++k) if (rset_has(&kc->ops[k]->reads, rd)) {
        OpGprSlot sl[6]; size_t sn = op_gpr_operands(kc->ops[k], sl); for (size_t s = 0u; s < sn; ++s) if (!sl[s].is_wr && *sl[s].reg == rd && sl[s].width == 1u) *sl[s].reg = rs;
        if (kc->ops[k]->kind == OP_MOV_R && kc->ops[k]->a == rs && kc->ops[k]->b == rs) opt_set_mov(kc->ops[k], rs); else opt_refresh_slots_rw(kc->ops[k], sl, sn); }
    opt_set_mov(kc->ops[i], rd); return 1; }
static int try_bwd_phys_mov(KernelCompiler *kc, size_t bs, size_t i, size_t be, const RegSet *lout) {
    uint32_t rd = kc->ops[i]->a, rt = kc->ops[i]->b; int rt_k = 0; if (rd >= 255u || rt >= 255u || rd == rt) return 0;
    for (size_t k = i + 1u; k < be; ++k) {
        const CodeOp *u = kc->ops[k]; if (u->kind == OP_MOV_R && u->a == u->b && u->pred == ISA_PT) continue;
        if (rset_has(&u->reads, rt)) return 0;
        if (rset_has(&u->writes, rt)) { if (u->pred != ISA_PT) return 0; rt_k = 1; break; } }
    if (!rt_k && rset_has(lout, rt)) return 0;
    for (size_t ri = i; ri > bs; --ri) {
        size_t d = ri - 1u; CodeOp *p = kc->ops[d]; if (p->kind == OP_MOV_R && p->a == p->b && p->pred == ISA_PT) continue;
        if (p->kind == OP_LABEL || p->is_bar || p->is_branch || p->is_exit) return 0;
        if (rset_has(&p->writes, rt)) {
            if (p->pred != ISA_PT || (p->var_lat && (p->forced_wr >= 0 || !rset_empty(&p->mem_addr_reads))) || p->forced_wait != 0u || p->is_store || p->pwrites != 0u || p->uwrites != 0u || !is_single_gpr_wr(p) || p->a != rt || rset_has(&p->reads, rd) || rset_has(&p->mem_addr_reads, rd)) return 0;
            int vp = 0;
            for (size_t m = bs; m < d; ++m) {
                const CodeOp *q = kc->ops[m]; if (q->is_bar) vp = 0;
                if (q->pred == ISA_PT && (rset_has(&q->reads, rd) || rset_has(&q->writes, rd) || rset_has(&q->mem_addr_reads, rd))) vp = 0;
                if (q->var_lat && rset_has(&q->writes, rd)) vp = 1;
                if (m + 20u >= d && (q->var_lat || q->pipe == PIPE_MMA || !rset_empty(&q->mem_addr_reads)) && (rset_has(&q->reads, rd) || rset_has(&q->writes, rd) || rset_has(&q->mem_addr_reads, rd))) return 0; }
            if (vp) return 0;
            p->a = rd; rset_del(&p->writes, rt); rset_add(&p->writes, rd); opt_set_mov(kc->ops[i], rd); return 1; }
        if (rset_has(&p->reads, rt) || rset_has(&p->reads, rd) || rset_has(&p->writes, rd) || rset_has(&p->mem_addr_reads, rt) || rset_has(&p->mem_addr_reads, rd)) return 0; }
    return 0; }
static void seed_phys_dom_pdef(const CfgLive *cl, const RegSet *bwr, const uint64_t *buwr, const int16_t *idom, CodeOp *(* const pd_out)[256], size_t b, CodeOp *pdef[256]) {
    if (b == 0u || idom == NULL || idom[b] < 0) return;
    size_t d = (size_t)idom[b]; uint64_t uc = 0ull; RegSet clb = cfg_path_clobber_ex(cl, bwr, buwr, d, b, &uc, NULL);
    for (uint32_t r = 0u; r < 255u; ++r) if (!rset_has(&clb, r) && pd_out[d][r] != NULL && (pd_out[d][r]->ureads & uc) == 0ull && !rset_intersects(&pd_out[d][r]->reads, &clb)) pdef[r] = pd_out[d][r]; }
static void kc_build_live1(KernelCompiler *kc, CfgLive *cl) { int sm = kc->opt_mode; if (sm > 1) kc->opt_mode = 1; cfg_build_liveness(kc, cl); kc->opt_mode = sm; }
static size_t find_mov_u_mate(KernelCompiler *kc, size_t i, size_t be, uint32_t bu, uint32_t *out_rd);
static void opt_dedup_phys(KernelCompiler *kc) {
    if (kc->op_len == 0u) return;
    int any = 0;
    for (int pass = 0; pass < 6; ++pass) {
    CfgLive cl; kc_build_live1(kc, &cl); int pany = 0;
    uint64_t (*dom)[CFG_DOM_W] = NULL, *buwr = NULL; int16_t *idom = NULL; uint16_t *depth = NULL; RegSet *bwr = NULL; CodeOp *(*pd_out)[256] = NULL;
    if (cl.nb > 1u && cl.nb <= CFG_DOM_MAX) {
        dom = (uint64_t (*)[CFG_DOM_W])skl2_xcalloc(cl.nb, sizeof(*dom)); buwr = (uint64_t *)skl2_xcalloc(cl.nb, sizeof(*buwr)); idom = (int16_t *)skl2_xmalloc(cl.nb * sizeof(*idom));
        depth = (uint16_t *)skl2_xmalloc(cl.nb * sizeof(*depth)); bwr = (RegSet *)skl2_xcalloc(cl.nb, sizeof(*bwr)); pd_out = (CodeOp *(*)[256])skl2_xcalloc(cl.nb, sizeof(*pd_out));
        for (size_t b = 0u; b < cl.nb; ++b) for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i) { buwr[b] |= kc->ops[i]->uwrites; if (!(kc->ops[i]->kind == OP_MOV_R && kc->ops[i]->a == kc->ops[i]->b)) rset_or(&bwr[b], &kc->ops[i]->writes); }
        cfg_compute_idom(&cl, dom, idom, depth); }
    for (size_t dp = 1u, max_dp = depth != NULL ? cl.nb : 1u; dp <= max_dp; ++dp) for (size_t b = 0u; b < cl.nb; ++b) {
        if (depth != NULL && depth[b] != dp) continue;
        CodeOp *pdef[256] = {0}; RegSet vpend = {{0}}; uint8_t mwar[256] = {0}; if (pd_out != NULL) seed_phys_dom_pdef(&cl, bwr, buwr, idom, pd_out, b, pdef);
        for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i) {
            CodeOp *op = kc->ops[i]; if (op->kind == OP_LABEL || (op->kind == OP_MOV_R && op->a == op->b)) continue;
            for (uint32_t r = 0u; r < 255u; ++r) if (mwar[r] > 0u) mwar[r]--;
            if (!op->is_branch && !op->is_exit && !op->is_bar) {
                OpGprSlot wsl[6]; size_t wsn = op_gpr_operands(op, wsl); int wchg = 0;
                for (size_t s = 0u; s < wsn; ++s) if (!wsl[s].is_wr && (wsl[s].width == 1u || wsl[s].width == 2u || wsl[s].width == 4u)) {
                    uint32_t r0 = *wsl[s].reg, w = wsl[s].width, rs0 = (r0 + w <= 255u && (r0 & (w - 1u)) == 0u && pdef[r0] && pdef[r0]->kind == OP_MOV_R) ? pdef[r0]->b : 255u;
                    int ok = rs0 != r0 && rs0 + w <= 255u && (rs0 & (w - 1u)) == 0u && (w > 1u || !rset_has(&op->mem_addr_reads, r0) || op_mem_space(op) >= 2u || op->kind == OP_LDC);
                    for (uint32_t c = 0u; ok && c < w; ++c) if (!pdef[r0 + c] || pdef[r0 + c]->kind != OP_MOV_R || pdef[r0 + c]->b != rs0 + c || rset_has(&vpend, r0 + c) || rset_has(&vpend, rs0 + c) || rset_has(&op->writes, r0 + c) || rset_has(&op->writes, rs0 + c)) ok = 0;
                    if (ok && (op->pipe == PIPE_MMA || op->var_lat || op->is_store || op->kind == OP_R2UR || !rset_empty(&op->mem_addr_reads))) {
                        size_t win = op->pipe == PIPE_MMA ? 20u : 8u;
                        for (size_t k = i + 1u; ok && k < cl.bb_e[b] && k <= i + win; ++k) for (uint32_t c = 0u; c < w; ++c) if (rset_has(&kc->ops[k]->writes, rs0 + c)) ok = 0;
                        if (ok && i + win >= cl.bb_e[b]) for (int q = 0; q < 2; ++q) if (cl.succ[b][q] >= 0) { size_t sb = (size_t)cl.succ[b][q]; for (size_t k = cl.bb_s[sb]; ok && k < cl.bb_e[sb] && k < cl.bb_s[sb] + win; ++k) for (uint32_t c = 0u; c < w; ++c) if (rset_has(&kc->ops[k]->writes, rs0 + c)) ok = 0; } }
                    if (ok) { *wsl[s].reg = rs0; wchg = pany = any = 1; } }
                if (wchg) opt_refresh_slots_rw(op, wsl, wsn); }
            if (op->pipe == PIPE_MMA) { uint8_t mw = op->kind == OP_HMMA ? 8u : 16u; for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t m = op->reads.w[wi] | op->writes.w[wi]; m != 0u; m &= m - 1u) { uint32_t r = (wi << 6u) + (uint32_t)__builtin_ctzll(m); if (r < 255u && mwar[r] < mw) mwar[r] = mw; } }
            if (op->pred == ISA_PT && op->forced_wait == 0u && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && op->pwrites == 0u && op->uwrites == 0u && is_single_gpr_wr(op) && mwar[op->a] == 0u && !rset_has(&vpend, op->a)) {
                CodeOp *pd = pdef[op->a];
                int eq = (op->kind == OP_MOV_I && pd && pd->kind == OP_MOV_I && pd->imm == op->imm) || (op->kind == OP_MOV_R && op->b < 255u && !rset_has(&vpend, op->b) && ((pd && pd->kind == OP_MOV_R && pd->b == op->b) || (pdef[op->b] && pdef[op->b]->kind == OP_MOV_R && pdef[op->b]->b == op->a) || (pd && pdef[op->b] && !pd->var_lat && !pdef[op->b]->var_lat && ((pd->kind == OP_MOV_I && pdef[op->b]->kind == OP_MOV_I && pd->imm == pdef[op->b]->imm) || opt_pure_cse_eq(pd, pdef[op->b]))))) || (!op->var_lat && pd && !pd->var_lat && !rset_has(&op->reads, op->a) && opt_pure_cse_eq(op, pd));
                if (eq) { opt_set_mov(op, op->a); pany = any = 1; continue; }
                if (op->kind == OP_MOV_R && op->b < 255u && !rset_has(&vpend, op->b)) {
                    uint32_t rd = op->a, rt = op->b; if (try_fwd_phys_mov(kc, i, cl.bb_e[b], &cl.lout[b])) { pany = any = 1; continue; }
                    if (mwar[rt] == 0u && try_bwd_phys_mov(kc, cl.bb_s[b], i, cl.bb_e[b], &cl.lout[b])) { pdef[rd] = pdef[rt] = NULL; rset_del(&vpend, rd); rset_del(&vpend, rt); for (uint32_t k = 0u; k < 255u; ++k) if (pdef[k] && (rset_has(&pdef[k]->reads, rd) || rset_has(&pdef[k]->reads, rt))) pdef[k] = NULL; pany = any = 1; continue; } }
                if (!op->var_lat && !rset_has(&op->reads, op->a) && ((op->kind == OP_MOV_I && op->imm != 0u) || op->kind != OP_MOV_I)) {
                    int m = 0; uint32_t rd2 = 0u;
                    if (op->kind == OP_MOV_U && (op->a & 1u) == 0u && op->a < 254u && (op->b & 1u) == 0u && op->b < 62u && !rset_has(&vpend, op->a + 1u) && mwar[op->a + 1u] == 0u) {
                        size_t mp = find_mov_u_mate(kc, i, cl.bb_e[b], op->b, &rd2); int uok = mp < cl.bb_e[b] && rd2 == op->a;
                        for (size_t q = i + 1u; uok && q < mp; ++q) if ((kc->ops[q]->uwrites & (3ull << op->b)) != 0ull) uok = 0;
                        for (uint32_t k = 0u; uok && !m && k < 254u; k += 2u) if (k != rd2 && pdef[k] && pdef[k + 1u] && pdef[k]->kind == OP_MOV_U && pdef[k]->b == op->b && pdef[k + 1u]->kind == OP_MOV_U && pdef[k + 1u]->b == op->b + 1u && !rset_has(&vpend, k) && !rset_has(&vpend, k + 1u)) {
                            int k0 = 0, k1 = 0, ok = 1; uint32_t l0 = 0u, l1 = 0u; size_t we = 0u;
                            for (size_t q = i + 1u; ok && q <= mp; ++q) if (rset_has(&kc->ops[q]->writes, k) || rset_has(&kc->ops[q]->writes, k + 1u)) ok = 0;
                            for (size_t s = mp + 1u; ok && s < cl.bb_e[b] && !(k0 && k1); ++s) { uint32_t p0 = l0, p1 = l1; if (!opt_ldc64_step(kc->ops[s], rd2, k, 0, &k0, &k1, &l0, &l1)) { ok = 0; break; } if ((l0 != p0 || l1 != p1) && (kc->ops[s]->pipe == PIPE_MMA || kc->ops[s]->var_lat || kc->ops[s]->is_store || !rset_empty(&kc->ops[s]->mem_addr_reads))) { size_t w = s + (kc->ops[s]->pipe == PIPE_MMA ? 20u : 8u); if (w > we) we = w; } }
                            if (ok && l0 + l1 > 0u && (k0 || !rset_has(&cl.lout[b], rd2)) && (k1 || !rset_has(&cl.lout[b], rd2 + 1u))) {
                                for (size_t s = mp + 1u; ok && s < cl.bb_e[b] && s <= we; ++s) if (rset_has(&kc->ops[s]->writes, k) || rset_has(&kc->ops[s]->writes, k + 1u)) ok = 0;
                                if (ok && we >= cl.bb_e[b]) for (int q = 0; q < 2; ++q) if (cl.succ[b][q] >= 0) { size_t sb = (size_t)cl.succ[b][q]; for (size_t s = cl.bb_s[sb]; ok && s < cl.bb_e[sb] && s < cl.bb_s[sb] + 20u; ++s) if (rset_has(&kc->ops[s]->writes, k) || rset_has(&kc->ops[s]->writes, k + 1u)) ok = 0; }
                                if (ok) { k0 = k1 = 0; l0 = l1 = 0u; for (size_t s = mp + 1u; s < cl.bb_e[b] && !(k0 && k1); ++s) (void)opt_ldc64_step(kc->ops[s], rd2, k, 1, &k0, &k1, &l0, &l1); opt_set_mov(op, rd2); opt_set_mov(kc->ops[mp], rd2 + 1u); pany = any = m = 1; } } } }
                    for (uint32_t k = 0u; !m && k < 255u; ++k) if (k != op->a && pdef[k] && !pdef[k]->var_lat && !rset_has(&vpend, k) && ((op->kind == OP_MOV_I && pdef[k]->kind == OP_MOV_I && pdef[k]->imm == op->imm) || opt_pure_cse_eq(op, pdef[k]))) { CodeOp bak = *op; opt_set_mov(op, k); if (try_fwd_phys_mov(kc, i, cl.bb_e[b], &cl.lout[b])) { pany = any = 1; m = 1; break; } *op = bak; }
                    if (m) continue; } }
            if (op->pred == ISA_PT) { rset_sub(&vpend, &op->reads); rset_sub(&vpend, &op->writes); }
            if (op->var_lat) rset_or(&vpend, &op->writes);
            if (op->kind == OP_BAR_SYNC) rset_clear(&vpend);
            if (op->pwrites || op->uwrites) for (uint32_t k = 0u; k < 255u; ++k) if (pdef[k] && ((pdef[k]->preads & op->pwrites) || (pdef[k]->ureads & op->uwrites))) pdef[k] = NULL;
            for (uint32_t wi = 0u; wi < 4u; ++wi) for (uint64_t wm = op->writes.w[wi]; wm != 0u; wm &= wm - 1u) { uint32_t w = (wi << 6u) + (uint32_t)__builtin_ctzll(wm); if (w < 255u) { CodeOp *pw = (!rset_has(&vpend, w) && pdef[w] && (pdef[w]->kind == OP_MOV_U || pdef[w]->kind == OP_MOV_I)) ? pdef[w] : NULL; pdef[w] = NULL; for (uint32_t k = 0u; k < 255u; ++k) if (pdef[k] && rset_has(&pdef[k]->reads, w)) pdef[k] = (!rset_has(&op->writes, k) && pw && pdef[k]->kind == OP_MOV_R && pdef[k]->b == w) ? pw : NULL; } }
            if (op->pred == ISA_PT && !op->var_lat && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && op->kind != OP_CS2R_GT && op->kind != OP_VOTE_ANY && op->pwrites == 0u && op->uwrites == 0u && is_single_gpr_wr(op) && !rset_has(&op->reads, op->a)) pdef[op->a] = op; }
        if (pd_out != NULL) for (uint32_t r = 0u; r < 255u; ++r) { CodeOp *pd = pdef[r]; if (pd != NULL && !rset_has(&vpend, r) && !rset_intersects(&pd->reads, &vpend) && pd->preads == 0u && (pd->kind == OP_MOV_U || (pd->kind == OP_MOV_R && pd->b < 255u && pd->b != r) || (pd->kind == OP_MOV_I && pd->imm != 0u) || opt_pure_cse_eq(pd, pd))) pd_out[b][r] = pd; } }
    skl2_xfree(pd_out); skl2_xfree(bwr); skl2_xfree(buwr); skl2_xfree(depth); skl2_xfree(idom); skl2_xfree(dom); cfg_free_liveness(&cl); if (!pany) break; }
    if (any) opt_eliminate_dead_writes(kc, kc->opt_mode);
    for (int uchg = 1; uchg;) { uint64_t u_used = 0ull; size_t uw = 0u; uchg = 0;
        for (size_t i = 0u; i < kc->op_len; ++i) if (!(kc->ops[i]->kind == OP_MOV_R && kc->ops[i]->a == kc->ops[i]->b)) u_used |= kc->ops[i]->ureads;
        for (size_t i = 0u; i < kc->op_len; ++i) { CodeOp *op = kc->ops[i];
            if (op->kind == OP_MOV_R && op->a == op->b && op->forced_wait != 0u) { op = kc->ops[i] = make_nop_op(kc->a, op->forced_wait, 1u); any = 1; }
            if ((op->kind == OP_MOV_R && op->a == op->b && op->forced_wait == 0u) || (rset_empty(&op->writes) && !op->pwrites && op->uwrites && !(op->uwrites & u_used) && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && !op->forced_wait && rset_empty(&op->mem_addr_reads))) { any = uchg = 1; continue; }
            kc->ops[uw++] = op; }
        kc->op_len = uw; }
    if (any) opt_clean_cfg(kc); }
static size_t opt_unify_ro_mov_u(KernelCompiler *kc, size_t ins_pos, uint64_t body_uwr, const uint8_t *in_loop, RegSet *used_r, uint8_t done1[64], uint8_t done2[64], CodeOp *cms[128]) {
    uint8_t bad1[256] = {0}, bad2[256] = {0}, ur_of[256], map_r[256], kill_r[256] = {0}; uint32_t hits[256] = {0}, lhits[256] = {0}; size_t cm_n = 0u;
    memset(ur_of, 0xFF, sizeof(ur_of)); for (uint32_t r = 0u; r < 256u; ++r) map_r[r] = (uint8_t)r;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        const CodeOp *op = kc->ops[i]; OpGprSlot sl[6]; size_t sn = op_gpr_operands((CodeOp *)op, sl);
        if (i < ins_pos) { for (uint32_t r = 0u; r < 255u; ++r) if (rset_has(&op->reads, r) || rset_has(&op->writes, r) || rset_has(&op->mem_addr_reads, r)) bad1[r] = bad2[r] = 1u; continue; }
        if (op->kind == OP_MOV_U && op->pred == ISA_PT && op->forced_wait == 0u && op->a < 255u && op->b < 63u && (body_uwr & (1ull << op->b)) == 0u) {
            if (ur_of[op->a] == 0xFFu) ur_of[op->a] = (uint8_t)op->b; else if (ur_of[op->a] != (uint8_t)op->b) bad1[op->a] = bad2[op->a] = 1u;
            hits[op->a]++; if (in_loop[i]) lhits[op->a]++; continue; }
        for (uint32_t r = 0u; r < 255u; ++r) if (rset_has(&op->writes, r)) bad1[r] = bad2[r] = 1u;
        for (size_t s = 0u; s < sn; ++s) if (!sl[s].is_wr && *sl[s].reg < 255u && sl[s].width > 1u) for (uint32_t w = 0u; w < sl[s].width && *sl[s].reg + w < 255u; ++w) { bad1[*sl[s].reg + w] = 1u; if (sl[s].width != 2u || (*sl[s].reg & 1u) != 0u) bad2[*sl[s].reg + w] = 1u; } }
    for (uint32_t u = 0u; u < 62u && cm_n + 2u <= 128u; u += 2u) {
        uint32_t r0 = 255u, th = 0u, tl = 0u;
        for (uint32_t r = 0u; r < 254u; r += 2u) if (!bad2[r] && !bad2[r + 1u] && ur_of[r] == u && ur_of[r + 1u] == u + 1u && hits[r] > 0u && hits[r + 1u] > 0u) { if (r0 == 255u) r0 = r; th += hits[r]; tl += lhits[r] + lhits[r + 1u]; }
        if (r0 < 254u && (th >= 2u || tl > 0u)) {
            for (uint32_t r = 0u; r < 254u; r += 2u) if (!bad2[r] && !bad2[r + 1u] && ur_of[r] == u && ur_of[r + 1u] == u + 1u && hits[r] > 0u && hits[r + 1u] > 0u) { kill_r[r] = kill_r[r + 1u] = bad1[r] = bad1[r + 1u] = 1u; map_r[r] = (uint8_t)r0; map_r[r + 1u] = (uint8_t)(r0 + 1u); }
            done2[u] = done1[u] = done1[u + 1u] = 1u;
            for (uint32_t w = 0u; w < 2u; ++w) { rset_add(used_r, r0 + w); CodeOp *cm = alloc_code_op(kc->a, OP_MOV_U); cm->a = r0 + w; cm->b = u + w; op_add_ur(&cm->ureads, u + w); op_add_r(&cm->writes, r0 + w); cms[cm_n++] = cm; } } }
    for (uint32_t u = 0u; u < 63u && cm_n + 1u <= 128u; ++u) if (!done1[u]) {
        uint32_t r0 = 255u, th = 0u, tl = 0u;
        for (uint32_t r = 0u; r < 255u; ++r) if (!bad1[r] && ur_of[r] == u && hits[r] > 0u) { if (r0 == 255u) r0 = r; th += hits[r]; tl += lhits[r]; }
        if (r0 < 255u && (th >= 2u || tl > 0u)) {
            for (uint32_t r = 0u; r < 255u; ++r) if (!bad1[r] && ur_of[r] == u && hits[r] > 0u) { kill_r[r] = 1u; map_r[r] = (uint8_t)r0; }
            done1[u] = 1u; rset_add(used_r, r0); CodeOp *cm = alloc_code_op(kc->a, OP_MOV_U); cm->a = r0; cm->b = u; op_add_ur(&cm->ureads, u); op_add_r(&cm->writes, r0); cms[cm_n++] = cm; } }
    for (size_t i = cm_n > 0u ? ins_pos : kc->op_len; i < kc->op_len; ++i) {
        CodeOp *op = kc->ops[i]; if (op->kind == OP_MOV_U && op->a < 255u && kill_r[op->a]) { opt_set_mov(op, op->a); continue; }
        OpGprSlot sl[6]; size_t sn = op_gpr_operands(op, sl); int chg = 0;
        for (size_t s = 0u; s < sn; ++s) if (!sl[s].is_wr && *sl[s].reg < 255u && map_r[*sl[s].reg] != *sl[s].reg) { *sl[s].reg = map_r[*sl[s].reg]; chg = 1; }
        if (chg) opt_refresh_slots_rw(op, sl, sn); }
    return cm_n; }
static size_t find_mov_u_mate(KernelCompiler *kc, size_t i, size_t be, uint32_t bu, uint32_t *out_rd) {
    const CodeOp *op = kc->ops[i]; uint32_t lo = op->b == bu ? 1u : 0u;
    if ((op->b != bu && op->b != bu + 1u) || (op->a & 1u) != (1u - lo) || op->a >= 254u + (1u - lo)) return be;
    uint32_t rd = op->a & ~1u, wr = op->a ^ 1u, wu = lo ? (bu + 1u) : bu;
    for (size_t m = i + 1u; m < be && m <= i + 64u; ++m) {
        const CodeOp *om = kc->ops[m];
        if (om->kind == OP_MOV_U && om->pred == ISA_PT && om->forced_wait == 0u && om->a == wr && om->b == wu) { *out_rd = rd; return m; }
        if (om->kind == OP_LABEL || om->is_bar || om->is_branch || om->is_exit || rset_has(&om->reads, rd) || rset_has(&om->reads, rd + 1u) || rset_has(&om->writes, rd) || rset_has(&om->writes, rd + 1u) || rset_has(&om->mem_addr_reads, rd) || rset_has(&om->mem_addr_reads, rd + 1u)) break; }
    return be; }
static uint8_t *mark_loop_ops(const KernelCompiler *kc) {
    uint8_t *ilp = (uint8_t *)skl2_xcalloc(kc->op_len, 1u); Skl2Map lp; skl2_map_init(&lp);
    for (size_t i = 0u; i < kc->op_len; ++i) {
        if (kc->ops[i]->kind == OP_LABEL) skl2_map_set(&lp, kc->ops[i]->label, (void *)(uintptr_t)(i + 1u));
        else if (kc->ops[i]->kind == OP_BRA && kc->ops[i]->target_label != NULL) { size_t p = (size_t)(uintptr_t)skl2_map_get(&lp, kc->ops[i]->target_label); if (p > 0u && p - 1u < i) for (size_t k = p - 1u; k <= i; ++k) ilp[k] = 1u; } }
    skl2_map_free(&lp); return ilp; }
static void hoist_mov_u_site(KernelCompiler *kc, const CfgLive *cl, size_t flr, uint32_t cap, const uint64_t *u_ok, int trk_u, const RegSet *av, const uint8_t *ilp, RegSet *unused_r, const RegSet *pref_nt, RegSet *clm, uint8_t d1[64], uint8_t d2[64], CodeOp **cms, size_t *cm_n, size_t max_cm) {
    size_t nbz = cl->nb > 0u ? cl->nb : 1u; uint32_t (*bs1)[64] = (uint32_t (*)[64])skl2_xcalloc(nbz, sizeof(*bs1)), (*bs2)[64] = (uint32_t (*)[64])skl2_xcalloc(nbz, sizeof(*bs2)), sc1[64] = {0}, sc2[64] = {0};
    for (size_t b = 0u; b < cl->nb; ++b) if (!rset_empty(&av[b]) && u_ok[b] != 0ull) {
        uint64_t wuc = 0ull;
        for (size_t i = cl->bb_s[b] > flr ? cl->bb_s[b] : flr; i < cl->bb_e[b]; ++i) {
            const CodeOp *op = kc->ops[i]; uint32_t rd_m = 0u, w = ilp != NULL ? (ilp[i] ? 5u : 1u) : 2u; uint64_t um = u_ok[b] & ~wuc;
            if (op->kind == OP_MOV_U && op->pred == ISA_PT && op->forced_wait == 0u && op->a < 255u && op->b < 63u && (um & (1ull << op->b)) != 0ull) {
                sc1[op->b] += w; bs1[b][op->b] += w;
                if ((op->b & 1u) == 0u && op->b + 1u < 63u && (um & (1ull << (op->b + 1u))) != 0ull && find_mov_u_mate(kc, i, cl->bb_e[b], op->b, &rd_m) < cl->bb_e[b]) { sc2[op->b] += w * 2u; bs2[b][op->b] += w * 2u; }
                else if ((op->b & 1u) == 1u && (um & (1ull << (op->b - 1u))) != 0ull && find_mov_u_mate(kc, i, cl->bb_e[b], op->b - 1u, &rd_m) < cl->bb_e[b]) { sc2[op->b - 1u] += w * 2u; bs2[b][op->b - 1u] += w * 2u; } }
            if (trk_u) wuc |= op->uwrites; } }
    for (int pw = 2; pw >= 1; --pw) for (;;) {
        uint32_t bu = 64u, min_s = (ilp == NULL && pw == 2) ? 4u : 2u, bs = min_s, fr = 255u, best_rs = min_s;
        for (uint32_t u = 0u; u < 63u; u += (uint32_t)pw) { uint32_t s = pw == 2 ? sc2[u] : sc1[u]; if (!(pw == 2 ? d2[u] : d1[u]) && s > bs) { bs = s; bu = u; } }
        if (unused_r != NULL) for (uint32_t r = 0u; bu < 63u && r + (uint32_t)pw <= cap; r += (uint32_t)pw) if (!rset_has(unused_r, r) && (pw == 1 || !rset_has(unused_r, r + 1u))) { fr = r; break; }
        for (uint32_t r = 0u; bu < 63u && fr >= 255u && r + (uint32_t)pw <= cap; r += (uint32_t)pw) if (!rset_has(clm, r) && (pw == 1 || !rset_has(clm, r + 1u))) {
            uint32_t rs = 0u, bon = (pref_nt != NULL && !rset_has(pref_nt, r)) ? 1u : 0u;
            for (size_t b = 0u; b < cl->nb; ++b) if (rset_has(&av[b], r) && (pw == 1 || rset_has(&av[b], r + 1u))) rs += pw == 2 ? bs2[b][bu] : bs1[b][bu];
            if (rs > min_s && rs + bon > best_rs) { best_rs = rs + bon; fr = r; } }
        if (bu >= 63u || fr >= 255u || *cm_n + 2u > max_cm) { if (bu < 63u && *cm_n + 2u <= max_cm) { if (pw == 2) d2[bu] = 1u; else d1[bu] = 1u; continue; } break; }
        if (pw == 2) d2[bu] = 1u; else d1[bu] = 1u;
        uint32_t hits = 0u, elim = 0u, h0 = 0u, h1 = 0u; size_t s0 = cl->nb == 1u && cl->bb_s[0] < flr ? flr : cl->bb_s[0], sn = cl->nb == 1u && cl->bb_e[0] > s0 ? cl->bb_e[0] - s0 : 0u;
        CodeOp *snap = sn > 0u ? (CodeOp *)skl2_xmalloc(sn * sizeof(CodeOp)) : NULL; for (size_t k = 0u; k < sn; ++k) { snap[k] = *kc->ops[s0 + k]; }
        for (size_t b = 0u; b < cl->nb; ++b) if (rset_has(&av[b], fr) && (pw == 1 || rset_has(&av[b], fr + 1u))) {
            uint64_t wuc = 0ull;
            for (size_t i = cl->bb_s[b] > flr ? cl->bb_s[b] : flr; i < cl->bb_e[b]; ++i) {
                CodeOp *op = kc->ops[i]; uint32_t rd = 0u; uint64_t um = u_ok[b] & ~wuc, nm = pw == 2 ? (3ull << bu) : (1ull << bu);
                if (op->kind == OP_MOV_U && op->pred == ISA_PT && op->forced_wait == 0u && op->a < 255u && (!trk_u || (um & nm) == nm)) {
                    size_t mpos = pw == 2 ? find_mov_u_mate(kc, i, cl->bb_e[b], bu, &rd) : cl->bb_e[b];
                    if (mpos < cl->bb_e[b]) {
                        int k0 = 0, k1 = 0, ok = 1; uint32_t l0 = 0u, l1 = 0u;
                        for (size_t k = mpos + 1u; k < cl->bb_e[b] && !(k0 && k1); ++k) if (!opt_ldc64_step(kc->ops[k], rd, fr, 0, &k0, &k1, &l0, &l1)) { ok = 0; break; }
                        if (ok && l0 + l1 > 0u && (k0 || !rset_has(&cl->lout[b], rd)) && (k1 || !rset_has(&cl->lout[b], rd + 1u))) {
                            k0 = k1 = 0; l0 = l1 = 0u; for (size_t k = mpos + 1u; k < cl->bb_e[b] && !(k0 && k1); ++k) (void)opt_ldc64_step(kc->ops[k], rd, fr, 1, &k0, &k1, &l0, &l1);
                            opt_set_mov(op, op->a); opt_set_mov(kc->ops[mpos], kc->ops[mpos]->a); hits++; elim += 2u; if (l0) h0 = 1u; if (l1) h1 = 1u; if (trk_u) wuc |= op->uwrites; continue; } }
                    if (op->b == bu || (pw == 2 && op->b == bu + 1u)) { uint32_t tfr = fr + (op->b - bu); CodeOp bak = *op; opt_set_mov(op, tfr); if (try_fwd_phys_mov(kc, i, cl->bb_e[b], &cl->lout[b])) { hits++; elim++; if (bak.b == bu) h0 = 1u; else h1 = 1u; } else *op = bak; } }
                if (trk_u) wuc |= op->uwrites; } }
        if (snap != NULL && elim <= (h0 ? 1u : 0u) + (pw == 2 && h1 ? 1u : 0u)) { for (size_t k = 0u; k < sn; ++k) { *kc->ops[s0 + k] = snap[k]; } hits = 0u; } skl2_xfree(snap);
        if (hits > 0u) for (uint32_t w = 0u; w < (uint32_t)pw; ++w) if (w == 0u ? h0 : h1) { if (unused_r) rset_add(unused_r, fr + w); rset_add(clm, fr + w); d1[bu + w] = 1u; CodeOp *cm = alloc_code_op(kc->a, OP_MOV_U); cm->a = fr + w; cm->b = bu + w; op_add_ur(&cm->ureads, bu + w); op_add_r(&cm->writes, fr + w); cms[(*cm_n)++] = cm; } }
    skl2_xfree(bs2); skl2_xfree(bs1); }
static void kc_add_op_touch(RegSet *bt, const CodeOp *op) { if (!(op->kind == OP_MOV_R && op->a == op->b && op->pred == ISA_PT)) { rset_or(bt, &op->reads); rset_or(bt, &op->writes); rset_or(bt, &op->mem_addr_reads); } }
static uint32_t kc_slack_cap(const KernelCompiler *kc, uint32_t *out_need) {
    uint32_t need = kc_used_regs(kc, NULL), occ0 = sm121_cta_occ(kc->kdef->block, need, kc->smem_bytes), bud = need, lim = kc->kdef->regs < SKL2_REG_LIMIT ? kc->kdef->regs : SKL2_REG_LIMIT;
    if (out_need != NULL) *out_need = need;
    if (need > lim) return 0u;
    for (uint32_t r = need + 2u; r <= lim; r += 2u) { if (sm121_cta_occ(kc->kdef->block, r, kc->smem_bytes) < occ0) break; bud = r; }
    return bud >= 4u ? bud - 2u : 0u; }
static void opt_hoist_phys_slack(KernelCompiler *kc) {
    if (kc->op_len < 4u || kc->ops[0]->is_exit || kc->ops[0]->is_branch || kc->ops[0]->kind == OP_LABEL) return;
    uint32_t cap = kc_slack_cap(kc, NULL); if (cap == 0u) return;
    RegSet used_r = {{0}}; uint8_t done1[64] = {0}, done2[64] = {0}; size_t ins_pos = 1u;
    for (size_t i = 0u; i < kc->op_len; ++i) { rset_or(&used_r, &kc->ops[i]->reads); rset_or(&used_r, &kc->ops[i]->writes); rset_or(&used_r, &kc->ops[i]->mem_addr_reads); }
    for (size_t k = 0u; k < kc->op_len && kc->ops[k]->kind != OP_LABEL && !kc->ops[k]->is_branch && !kc->ops[k]->is_exit && (!kc->ops[k]->is_bar || kc->ops[k]->kind == OP_ACQBULK); ++k) if (is_prol_uni_op(kc->ops[k]->kind)) ins_pos = k + 1u;
    uint64_t body_uwr = kc_mutable_urs(kc, ins_pos); uint8_t *in_loop = mark_loop_ops(kc);
    CodeOp *cms[128]; size_t cm_n = opt_unify_ro_mov_u(kc, ins_pos, body_uwr, in_loop, &used_r, done1, done2, cms);
    CfgLive cl; kc_build_live1(kc, &cl); size_t nbz = cl.nb > 0u ? cl.nb : 1u;
    RegSet *b_touch = (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet)), *avail = (RegSet *)skl2_xcalloc(nbz, sizeof(RegSet)), claimed = {{0}};
    uint64_t *u_ro = (uint64_t *)skl2_xmalloc(nbz * sizeof(uint64_t)); for (size_t c = 0u; c < cm_n; ++c) rset_add(&claimed, cms[c]->a);
    for (size_t b = 0u; b < cl.nb; ++b) { u_ro[b] = ~body_uwr; for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i) kc_add_op_touch(&b_touch[b], kc->ops[i]); }
    for (size_t b = 0u; b < cl.nb; ++b) {
        RegSet pcl = (b > 0u && cl.nb <= CFG_DOM_MAX) ? cfg_path_clobber(&cl, b_touch, 0u, b) : (RegSet){{0}};
        for (uint32_t r = 0u; r < cap; ++r) if (!rset_has(&used_r, r) || (cl.nb <= CFG_DOM_MAX && !rset_has(&b_touch[0], r) && !rset_has(&cl.lout[0], r) && !rset_has(&b_touch[b], r) && !rset_has(&cl.lin[b], r) && !rset_has(&cl.lout[b], r) && !rset_has(&pcl, r))) rset_add(&avail[b], r); }
    hoist_mov_u_site(kc, &cl, ins_pos, cap, u_ro, 0, avail, in_loop, &used_r, NULL, &claimed, done1, done2, cms, &cm_n, 128u);
    skl2_xfree(u_ro); skl2_xfree(avail); skl2_xfree(b_touch); cfg_free_liveness(&cl); skl2_xfree(in_loop);
    int any_h = cm_n > 0u; if (cm_n > 0u) insert_ops_at(kc, ins_pos, cms, cm_n);
    uint8_t done_d[CFG_DOM_MAX] = {0};
    for (int pit = 0; pit < 40; ++pit) {
        CfgLive cl2; kc_build_live1(kc, &cl2); if (cl2.nb < 2u || cl2.nb > CFG_DOM_MAX) { cfg_free_liveness(&cl2); break; }
        uint64_t (*dom)[CFG_DOM_W] = (uint64_t (*)[CFG_DOM_W])skl2_xcalloc(cl2.nb, sizeof(*dom)), *buwr = (uint64_t *)skl2_xcalloc(cl2.nb, sizeof(uint64_t)), *u_ok = (uint64_t *)skl2_xcalloc(cl2.nb, sizeof(uint64_t));
        int16_t *idom = (int16_t *)skl2_xmalloc(cl2.nb * sizeof(*idom)); uint16_t *depth = (uint16_t *)skl2_xmalloc(cl2.nb * sizeof(*depth)); cfg_compute_idom(&cl2, dom, idom, depth);
        RegSet *bt = (RegSet *)skl2_xcalloc(cl2.nb, sizeof(RegSet)), *av = (RegSet *)skl2_xcalloc(cl2.nb, sizeof(RegSet));
        uint8_t *ilp = mark_loop_ops(kc), *bmu = (uint8_t *)skl2_xcalloc(cl2.nb, 1u), *is_pre = (uint8_t *)skl2_xcalloc(cl2.nb, 1u);
        for (size_t b = 0u; b < cl2.nb; ++b) for (size_t i = cl2.bb_s[b]; i < cl2.bb_e[b]; ++i) { const CodeOp *op = kc->ops[i]; buwr[b] |= op->uwrites; if (op->kind == OP_MOV_U && op->pred == ISA_PT) bmu[b] = 1u; kc_add_op_touch(&bt[b], op); }
        for (size_t h = 1u; h < cl2.nb; ++h) if (idom[h] >= 0 && (size_t)idom[h] < h) for (size_t bk = h; bk < cl2.nb; ++bk) if ((cl2.succ[bk][0] == (int)h || cl2.succ[bk][1] == (int)h) && (dom[bk][h >> 6u] & (1ull << (h & 63u))) != 0u) { is_pre[idom[h]] = 1u; break; }
        size_t d_pos = 0u, dcm_n = 0u; CodeOp *dcms[64];
        for (int pass = 0; pass < 3 && dcm_n == 0u; ++pass) for (size_t it = 0u; it < cl2.nb && dcm_n == 0u; ++it) {
            size_t sd = pass == 0 ? (cl2.nb - 1u - it) : it;
            if ((done_d[sd] & (1u << pass)) || cl2.bb_e[sd] <= cl2.bb_s[sd] || (pass == 0 ? !is_pre[sd] : (pass == 1 ? ilp[cl2.bb_s[sd]] : !ilp[cl2.bb_s[sd]]))) continue;
            done_d[sd] |= (uint8_t)(1u << pass);
            if (pass > 0) { uint32_t smu = 0u; for (size_t b = 0u; b < cl2.nb; ++b) if (b != sd && bmu[b] && (dom[b][sd >> 6u] & (1ull << (sd & 63u))) != 0u) smu++; if (smu < 2u) continue; }
            const CodeOp *lt = kc->ops[cl2.bb_e[sd] - 1u]; if (lt->is_exit || lt->kind == OP_BSYNC) continue;
            size_t dp = (lt->kind == OP_BRA || lt->kind == OP_BSSY) ? cl2.bb_e[sd] - 1u : cl2.bb_e[sd]; if (sd == 0u && dp <= ins_pos) continue;
            RegSet d_dead = {{0}}, clm = {{0}}; uint8_t dd1[64] = {0}, dd2[64] = {0}; memset(av, 0, cl2.nb * sizeof(RegSet)); memset(u_ok, 0, cl2.nb * sizeof(uint64_t));
            uint64_t dom_uwr = (1ull << kc->ur_desc) | (1ull << (kc->ur_desc + 1u));
            for (size_t x = 0u; x < cl2.nb; ++x) if (x != sd && (dom[sd][x >> 6u] & (1ull << (x & 63u))) != 0u) dom_uwr |= buwr[x];
            for (size_t i = cl2.bb_s[sd]; i < dp; ++i) dom_uwr |= kc->ops[i]->uwrites;
            if (dp < cl2.bb_e[sd]) dom_uwr &= ~kc->ops[dp]->uwrites;
            for (uint32_t r = 0u; r < cap; ++r) if (!rset_has(&cl2.lout[sd], r) && (dp == cl2.bb_e[sd] || (!rset_has(&kc->ops[dp]->reads, r) && !rset_has(&kc->ops[dp]->mem_addr_reads, r)))) rset_add(&d_dead, r);
            for (size_t b = 0u; b < cl2.nb; ++b) if (b != sd && (dom[b][sd >> 6u] & (1ull << (sd & 63u))) != 0u && (pass != 0 || !ilp[cl2.bb_s[sd]] || ilp[cl2.bb_s[b]])) {
                uint64_t uc = 0ull; RegSet pcl = cfg_path_clobber_ex(&cl2, bt, buwr, sd, b, &uc, NULL); u_ok[b] = dom_uwr & ~uc;
                for (uint32_t r = 0u; r < cap; ++r) if (rset_has(&d_dead, r) && !rset_has(&pcl, r) && !rset_has(&bt[b], r) && !rset_has(&cl2.lin[b], r) && !rset_has(&cl2.lout[b], r)) rset_add(&av[b], r); }
            hoist_mov_u_site(kc, &cl2, 0u, cap, u_ok, 1, av, pass == 2 ? NULL : ilp, NULL, &bt[sd], &clm, dd1, dd2, dcms, &dcm_n, 64u); d_pos = dp; }
        skl2_xfree(is_pre); skl2_xfree(bmu); skl2_xfree(depth); skl2_xfree(idom); skl2_xfree(u_ok); skl2_xfree(buwr); skl2_xfree(dom); skl2_xfree(ilp); skl2_xfree(av); skl2_xfree(bt); cfg_free_liveness(&cl2);
        if (dcm_n == 0u) break;
        insert_ops_at(kc, d_pos, dcms, dcm_n); any_h = 1; }
    for (int wp = 0, wmax = kc->sm_num == 120u ? 9 : 6; wp < wmax; ++wp) { static const size_t kWS[9] = { 0u, 640u, 640u, 260u, 260u, 88u, 88u, 38u, 38u }; CfgLive cl3; kc_build_live1(kc, &cl3);
      for (size_t rb = cl3.nb; rb > 0u; --rb) {
          size_t b = rb - 1u, s0 = (b == 0u && ins_pos > cl3.bb_s[0]) ? ins_pos : cl3.bb_s[b], be = cl3.bb_e[b]; while (s0 < be && kc->ops[s0]->kind == OP_LABEL) s0++;
          if (s0 + 2u >= be) continue;
          size_t nb_op = be - s0, step = kWS[wp] == 0u ? nb_op : kWS[wp], sh = (wp == 2 || wp == 4 || wp == 6 || wp == 8) ? (step >> 1u) : 0u; if (wp > 0 && nb_op <= step + sh + 8u) continue;
          RegSet *lv = (RegSet *)skl2_xcalloc(nb_op + 1u, sizeof(RegSet)); lv[nb_op] = cl3.lout[b];
          for (size_t k = nb_op; k > 0u; --k) { const CodeOp *op = kc->ops[s0 + k - 1u]; RegSet c = lv[k]; if (op->pred == ISA_PT) rset_sub(&c, &op->writes); else rset_or(&c, &op->writes); rset_or(&c, &op->reads); rset_or(&c, &op->mem_addr_reads); lv[k - 1u] = c; }
          for (size_t we = be - sh, ws = 0u; we > s0 + 2u; we = ws) {
              ws = we > s0 + step ? we - step : s0; size_t bn = 0u, p0 = ws > cl3.bb_s[b] + 20u ? ws - 20u : cl3.bb_s[b], p1 = we + 20u < kc->op_len ? we + 20u : kc->op_len; while (ws < we && kc->ops[ws]->kind == OP_LABEL) ws++;
              if (ws + 2u < we) { RegSet busy = lv[ws - s0], av_w = {{0}}, clm_w = {{0}}; rset_or(&busy, &lv[we - s0]);
                  for (size_t i = p0; i < p1; ++i) if ((i >= ws && i < we) || kc->ops[i]->pipe == PIPE_MMA || kc->ops[i]->var_lat || !rset_empty(&kc->ops[i]->mem_addr_reads)) kc_add_op_touch(&busy, kc->ops[i]);
                  for (uint32_t r = 0u; r < cap; ++r) if (!rset_has(&busy, r)) rset_add(&av_w, r);
                  if (!rset_empty(&av_w)) { CfgLive sub = { 1u, &ws, &we, NULL, &lv[ws - s0], &lv[we - s0], NULL }; uint64_t u_all = ~0ull; uint8_t bd1[64] = {0}, bd2[64] = {0}; CodeOp *bcms[64]; hoist_mov_u_site(kc, &sub, ws, cap, &u_all, 1, &av_w, NULL, NULL, NULL, &clm_w, bd1, bd2, bcms, &bn, 64u); if (bn > 0u) { insert_ops_at(kc, ws, bcms, bn); any_h = 1; } } }
              if (ws <= s0) break; }
          skl2_xfree(lv); }
      cfg_free_liveness(&cl3); }
    if (any_h) opt_dedup_phys(kc); }
static void opt_unalias_loads(KernelCompiler *kc) {
    uint32_t need = 0u, cap = kc->op_len >= 4u ? kc_slack_cap(kc, &need) : 0u; if (cap == 0u) return;
    CfgLive cl; kc_build_live1(kc, &cl);
    for (size_t b = 0u; b < cl.nb; ++b) {
        RegSet bt = cl.lin[b], sw = {{0}}, avail = {{0}}; rset_or(&bt, &cl.lout[b]);
        for (size_t i = cl.bb_s[b]; i < cl.bb_e[b]; ++i) kc_add_op_touch(&bt, kc->ops[i]);
        for (uint32_t r = 0u; r < cap; ++r) if (!rset_has(&bt, r)) rset_add(&avail, r);
        for (size_t i = cl.bb_s[b]; !rset_empty(&avail) && i < cl.bb_e[b]; ++i) {
            CodeOp *op = kc->ops[i]; OpGprSlot osl[6]; size_t osn = op_gpr_operands(op, osl); uint32_t rd = op->a, w = (osn >= 1u && osl[0].is_wr && *osl[0].reg == rd) ? osl[0].width : 0u;
            int pure_wr = (w == 1u || w == 2u || w == 4u || (kc->sm_num == 120u && w == 8u)) && rd + w <= 255u && (rd & (w - 1u)) == 0u && !rset_intersects(&op->reads, &op->writes) && !rset_intersects(&op->mem_addr_reads, &op->writes), any_sw = 0;
            for (size_t s = 1u; pure_wr && s < osn; ++s) if (osl[s].is_wr) pure_wr = 0;
            for (uint32_t c = 0u; pure_wr && c < w; ++c) { if (!rset_has(&op->writes, rd + c)) pure_wr = 0; if (rset_has(&sw, rd + c)) any_sw = 1; }
            if (pure_wr && any_sw && (uint32_t)(__builtin_popcountll(op->writes.w[0]) + __builtin_popcountll(op->writes.w[1]) + __builtin_popcountll(op->writes.w[2]) + __builtin_popcountll(op->writes.w[3])) == w && op->var_lat && op->pred == ISA_PT && !op->is_store && !op->is_bar && !op->is_branch && !op->is_exit && op->pwrites == 0u && op->uwrites == 0u) {
                uint32_t fr = 255u, full_m = (1u << w) - 1u, km = 0u; size_t last_u = i;
                for (uint32_t pass = 0u; pass < 2u && fr >= 255u; ++pass) { uint32_t lim_r = pass == 0u && need >= 2u && need - 2u < cap ? need - 2u : cap; for (uint32_t r = 0u; r + w <= lim_r; r += w) { int aok = 1; for (uint32_t c = 0u; c < w; ++c) if (!rset_has(&avail, r + c)) aok = 0; if (aok) { fr = r; break; } } }
                int ok = fr < 255u, used = 0;
                for (size_t k = i + 1u; ok && k < cl.bb_e[b] && km != full_m; ++k) {
                    CodeOp *u = kc->ops[k]; uint32_t rhit = 0u, rneed = 0u, whit = 0u;
                    for (uint32_t c = 0u; c < w; ++c) { if (rset_has(&u->reads, rd + c) || rset_has(&u->mem_addr_reads, rd + c)) rneed |= 1u << c; if (rset_has(&u->writes, rd + c)) whit |= 1u << c; }
                    if (rneed != 0u) {
                        if ((rneed & km) != 0u || (u->pred != ISA_PT && whit != 0u)) { ok = 0; break; }
                        OpGprSlot sl[6]; size_t sn = op_gpr_operands(u, sl);
                        for (size_t s = 0u; s < sn; ++s) if (!sl[s].is_wr && *sl[s].reg < 255u && *sl[s].reg < rd + w && *sl[s].reg + sl[s].width > rd) {
                            if (*sl[s].reg < rd || *sl[s].reg + sl[s].width > rd + w) { ok = 0; break; }
                            uint32_t sm2 = ((1u << sl[s].width) - 1u) << (*sl[s].reg - rd); if ((sm2 & km) != 0u) { ok = 0; break; } rhit |= sm2; }
                        if (!ok || rhit != rneed) { ok = 0; break; }
                        used = 1; last_u = k; }
                    if (whit != 0u) { if (u->pred != ISA_PT) { ok = 0; break; } km |= whit; } }
                for (uint32_t c = 0u; ok && c < w; ++c) if ((km & (1u << c)) == 0u && rset_has(&cl.lout[b], rd + c)) ok = 0;
                if (ok && used) {
                    for (uint32_t c = 0u; c < w; ++c) { rset_del(&avail, fr + c); rset_add(&sw, fr + c); }
                    *osl[0].reg = fr; opt_refresh_slots_rw(op, osl, osn);
                    for (size_t k = i + 1u; k <= last_u; ++k) { OpGprSlot sl[6]; size_t sn = op_gpr_operands(kc->ops[k], sl); int chg = 0; for (size_t s = 0u; s < sn; ++s) if (!sl[s].is_wr && *sl[s].reg >= rd && *sl[s].reg + sl[s].width <= rd + w) { *sl[s].reg = fr + (*sl[s].reg - rd); chg = 1; } if (chg) opt_refresh_slots_rw(kc->ops[k], sl, sn); }
                    continue; } }
            rset_or(&sw, &op->writes); } }
    cfg_free_liveness(&cl); }
static void opt_hoist_before_acqbulk(KernelCompiler *kc) {
    size_t acq = kc->op_len; RegSet sr; rset_clear(&sr); uint64_t su = 0ull;
    for (size_t i = 0u; i < kc->op_len; ++i) { const CodeOp *op = kc->ops[i]; if (op->kind == OP_ACQBULK && op->pred == ISA_PT) { acq = i; break; } if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar) return; }
    for (size_t j = acq + 1u; j < kc->op_len; ++j) {
        CodeOp *op = kc->ops[j]; if (op->kind == OP_LABEL || op->is_branch || op->is_exit || op->is_bar) break;
        if (op->pred == ISA_PT && op->forced_wait == 0u && op->preads == 0u && op->pwrites == 0u && ((op->kind == OP_LDC && op->d == ISA_RZ) || op->kind == OP_S2R || op->kind == OP_LDCU || op->kind == OP_S2UR || op->kind == OP_UMOV_I || is_prol_uni_op(op->kind)) && !rset_intersects(&op->reads, &sr) && !rset_intersects(&op->writes, &sr) && ((op->ureads | op->uwrites) & su) == 0ull) {
            for (size_t k = j; k > acq; --k) { kc->ops[k] = kc->ops[k - 1u]; } kc->ops[acq++] = op;
        } else { rset_or(&sr, &op->reads); rset_or(&sr, &op->writes); rset_or(&sr, &op->mem_addr_reads); su |= op->ureads | op->uwrites; } } }
static uint32_t tune_block_reuse(CodeOp **ops, size_t len, size_t i, uint32_t latch_r[3]) {
    CodeOp *op = ops[i], *p1 = NULL, *p2 = NULL, *p3 = NULL; uint32_t reuse = 0u, s0[3], s1[3], s2[3], s3[3], sc[3];
    if (op->is_branch || op->is_exit || op->is_bar || op->pipe == PIPE_MMA || op->var_lat || op->rd < SKL2_BAR_COUNT) { latch_r[0] = latch_r[1] = latch_r[2] = ISA_RZ; return 0u; }
    if (!op_reuse_slots(op, s0)) { if (!is_zero_gpr_uni_mov(op)) latch_r[0] = latch_r[1] = latch_r[2] = ISA_RZ; else for (uint32_t k = 0u; k < 3u; ++k) if (latch_r[k] < 255u && rset_has(&op->writes, latch_r[k])) latch_r[k] = ISA_RZ; return 0u; }
    RegSet clob = op->writes, clob2 = {{0}}, clob3 = {{0}}, nocl = {{0}};
    for (size_t j = i + 1u; j < len && j <= i + 12u; ++j) {
        CodeOp *m = ops[j]; if (m->kind == OP_LABEL || m->is_branch || m->is_exit || m->is_bar || m->pipe == PIPE_MMA || m->var_lat || m->rd < SKL2_BAR_COUNT) break;
        if (op_reuse_slots(m, sc)) { if (p1 == NULL) { p1 = m; clob2 = m->writes; } else if (p2 == NULL) { p2 = m; clob3 = m->writes; } else { p3 = m; break; } }
        else if (!is_zero_gpr_uni_mov(m)) break;
        else rset_or(p1 == NULL ? &clob : (p2 == NULL ? &clob2 : &clob3), &m->writes); }
    if (p1 != NULL && op_reuse_slots(p1, s1)) {
        int in0 = count_reuse_s(latch_r, &nocl, s0); CodeOp cp0 = *op; (void)op_commute_reuse(&cp0, s1, &clob, 1); (void)op_reuse_slots(&cp0, sc); int inc = count_reuse_s(latch_r, &nocl, sc);
        if (inc >= in0 && inc + count_reuse_s(sc, &clob, s1) > in0 + count_reuse_s(s0, &clob, s1)) { *op = cp0; memcpy(s0, sc, sizeof(s0)); }
        int h2 = p2 != NULL && op_reuse_slots(p2, s2), h3 = h2 && p3 != NULL && op_reuse_slots(p3, s3);
        if (h2 && h3) { CodeOp cp2 = *p2; (void)op_commute_reuse(&cp2, s3, &clob3, 1); (void)op_reuse_slots(&cp2, sc); if (count_reuse_s(s1, &clob2, sc) + count_reuse_s(sc, &clob3, s3) > count_reuse_s(s1, &clob2, s2) + count_reuse_s(s2, &clob3, s3)) { *p2 = cp2; memcpy(s2, sc, sizeof(s2)); } }
        int base = count_reuse_s(s0, &clob, s1) + (h2 ? count_reuse_s(s1, &clob2, s2) : 0); CodeOp cp = *p1; (void)op_commute_reuse(&cp, s0, &clob, 1); (void)op_reuse_slots(&cp, sc);
        if (count_reuse_s(s0, &clob, sc) + (h2 ? count_reuse_s(sc, &clob2, s2) : 0) > base) { *p1 = cp; memcpy(s1, sc, sizeof(s1)); }
        for (uint32_t k = 0u; k < 3u; ++k) if (s0[k] < 255u && s0[k] == s1[k] && !rset_has(&clob, s0[k])) reuse |= (1u << k); }
    for (uint32_t k = 0u; k < 3u; ++k) latch_r[k] = (reuse & (1u << k)) != 0u ? s0[k] : ISA_RZ;
    return reuse; }
static int kc_alloc_ur1(KernelCompiler *kc) { return kc_alloc_ur(kc, 1u, 1u, 6u, 1); }
static int ur_or_urz(uint32_t r, const int ur_of[256]) { return r == ISA_RZ ? (int)ISA_URZ : (r < 255u ? ur_of[r] : -1); }
static CodeOp *make_uni_op(Skl2Arena *a, OpKind k, uint32_t urd, uint32_t ub, uint32_t uc, uint32_t ud, uint32_t imm, int fl) {
    CodeOp *u = alloc_code_op(a, k); u->a = urd; u->b = ub; u->c = uc; u->d = ud; u->imm = imm; u->flags = fl; u->fixed_lat = 6u; op_add_ur(&u->uwrites, urd);
    if (k != OP_USHF_R_I && ub < SKL2_UREG_LIMIT) op_add_ur(&u->ureads, ub);
    if (uc < SKL2_UREG_LIMIT) op_add_ur(&u->ureads, uc);
    if ((k == OP_UIADD3_R || k == OP_UIMAD_R || k == OP_ULOP3_R) && ud < SKL2_UREG_LIMIT) op_add_ur(&u->ureads, ud);
    return u; }
static int try_get_or_make_uni_alu_op(KernelCompiler *kc, const CodeOp *op, const int ur_of[256], const uint8_t has_imm[256], const uint32_t imm_of[256], CodeOp *uops[64], size_t *un) {
    OpKind uk = OP_NOP; uint32_t ub = ISA_URZ, uc = ISA_URZ, ud = ISA_URZ, uimm = 0u, ue = 0u; int ufl = 0;
    if (op->kind == OP_SHF_L_I && op->flags == 0 && op->c == ISA_RZ && op->imm < 32u && op->b < 255u && ur_of[op->b] >= 0) { uk = OP_USHF_L_I; ub = (uint32_t)ur_of[op->b]; uimm = op->imm;
    } else if (op->kind == OP_SHF_R_I && op->b < 32u && op->c < 255u && ur_of[op->c] >= 0) { uk = OP_USHF_R_I; ub = op->b; uc = (uint32_t)ur_of[op->c]; ufl = op->flags;
    } else if (op->kind == OP_IADD3_I && (op->flags & ~1) == 0 && op->b < 255u && ur_of[op->b] >= 0 && ur_or_urz(op->c, ur_of) >= 0) { uk = OP_UIADD3_I; ub = (uint32_t)ur_of[op->b]; uc = (uint32_t)ur_or_urz(op->c, ur_of); uimm = op->imm; ufl = op->flags;
    } else if (op->kind == OP_IADD3_R && (op->flags & ~3) == 0) {
        int ua = op->b < 255u ? ur_of[op->b] : -1, ub0 = op->c < 255u ? ur_of[op->c] : -1, uc0 = ur_or_urz(op->d, ur_of);
        if (ua >= 0 && ub0 >= 0 && uc0 >= 0) { uk = OP_UIADD3_R; ub = (uint32_t)ua; uc = (uint32_t)ub0; ud = (uint32_t)uc0; ufl = op->flags; }
        else if (op->d == ISA_RZ && ua >= 0 && op->c < 255u && has_imm[op->c]) { uk = OP_UIADD3_I; ub = (uint32_t)ua; uimm = (op->flags & 2) ? (0u - imm_of[op->c]) : imm_of[op->c]; ufl = op->flags & 1; }
        else if (op->d == ISA_RZ && ub0 >= 0 && (op->b == ISA_RZ || (op->b < 255u && has_imm[op->b]))) { uint32_t bi = op->b == ISA_RZ ? 0u : imm_of[op->b]; uk = OP_UIADD3_I; ub = (uint32_t)ub0; uimm = (op->flags & 1) ? (0u - bi) : bi; ufl = (op->flags >> 1) & 1; }
    } else if (op->kind == OP_IMAD_I && op->b < 255u && ur_of[op->b] >= 0 && ur_or_urz(op->c, ur_of) >= 0) { uk = OP_UIMAD_I; ub = (uint32_t)ur_of[op->b]; uc = (uint32_t)ur_or_urz(op->c, ur_of); uimm = op->imm;
    } else if (op->kind == OP_IMAD_R && ur_or_urz(op->d, ur_of) >= 0) {
        int ua = op->b < 255u ? ur_of[op->b] : -1, ub0 = op->c < 255u ? ur_of[op->c] : -1, uc0 = ur_or_urz(op->d, ur_of);
        if (ua >= 0 && ub0 >= 0) { uk = OP_UIMAD_R; ub = (uint32_t)ua; uc = (uint32_t)ub0; ud = (uint32_t)uc0; }
        else if (ua >= 0 && op->c < 255u && has_imm[op->c]) { uk = OP_UIMAD_I; ub = (uint32_t)ua; uc = (uint32_t)uc0; uimm = imm_of[op->c]; }
        else if (ub0 >= 0 && op->b < 255u && has_imm[op->b]) { uk = OP_UIMAD_I; ub = (uint32_t)ub0; uc = (uint32_t)uc0; uimm = imm_of[op->b]; }
    } else if (op->kind == OP_LOP3_I && op->b < 255u && ur_of[op->b] >= 0 && ur_or_urz(op->c, ur_of) >= 0) { uk = OP_ULOP3_I; ub = (uint32_t)ur_of[op->b]; uc = (uint32_t)ur_or_urz(op->c, ur_of); ud = op->d; uimm = op->imm;
    } else if (op->kind == OP_LOP3_R && ur_or_urz(op->d, ur_of) >= 0) {
        int ua = op->b < 255u ? ur_of[op->b] : -1, ub0 = op->c < 255u ? ur_of[op->c] : -1, uc0 = ur_or_urz(op->d, ur_of);
        if (ua >= 0 && ub0 >= 0) { uk = OP_ULOP3_R; ub = (uint32_t)ua; uc = (uint32_t)ub0; ud = (uint32_t)uc0; ue = op->e; }
        else if (ua >= 0 && op->c < 255u && has_imm[op->c]) { uk = OP_ULOP3_I; ub = (uint32_t)ua; uc = (uint32_t)uc0; ud = op->e; uimm = imm_of[op->c]; } }
    if (uk == OP_NOP) return -1;
    for (size_t j = 0u; j < *un; ++j) { const CodeOp *x = uops[j]; if (x->kind == uk && x->b == ub && x->c == uc && x->d == ud && x->imm == uimm && x->e == ue && x->flags == ufl) return (int)x->a; }
    if (*un >= 64u) return -1;
    int urd = kc_alloc_ur1(kc); if (urd < 0) return -1;
    CodeOp *u = make_uni_op(kc->a, uk, (uint32_t)urd, ub, uc, ud, uimm, ufl); u->e = ue; uops[(*un)++] = u; return urd; }
static void reset_uni_bb_state(int ur_of[256], uint8_t has_imm[256], uint32_t imm_of[256], const int dom_ur[256], const uint8_t dom_hi[256], const uint32_t dom_im[256]) {
    memcpy(ur_of, dom_ur, 256u * sizeof(int)); memcpy(has_imm, dom_hi, 256u * sizeof(uint8_t)); memcpy(imm_of, dom_im, 256u * sizeof(uint32_t)); }
static void opt_lower_uniform_alu(KernelCompiler *kc) {
    if (kc->kdef->regs < 16u || kc->op_len < 4u) return;
    uint32_t wr_cnt[256] = {0}, imm_of[256] = {0}, dom_im[256] = {0}; uint8_t has_imm[256] = {0}, dom_hi[256] = {0}; int ur_of[256], dom_ur[256];
    for (size_t k = 0u; k < 256u; ++k) ur_of[k] = dom_ur[k] = -1;
    for (size_t i = 0u; i < kc->op_len; ++i) for (uint32_t wj = 0u; wj < 4u; ++wj)
        for (uint64_t wm = kc->ops[i]->writes.w[wj]; wm != 0u; wm &= wm - 1u) { uint32_t r = (wj << 6u) + (uint32_t)__builtin_ctzll(wm); if (r < 255u) wr_cnt[r]++; }
    size_t ins_pos = 1u, blk0_end = kc->op_len;
    for (size_t k = 0u; k < kc->op_len; ++k) {
        if (kc->ops[k]->kind == OP_LABEL || kc->ops[k]->is_branch || kc->ops[k]->is_exit) { blk0_end = k; break; }
        if (kc->ops[k]->kind != OP_BAR_SYNC && is_prol_uni_op(kc->ops[k]->kind)) ins_pos = k + 1u; }
    uint64_t body_uwr = kc_mutable_urs(kc, ins_pos);
    CodeOp *uops[64]; size_t un = 0u;
    for (size_t i = 0u; i < kc->op_len; ++i) {
        CodeOp *op = kc->ops[i];
        if (op->kind == OP_MOV_R && op->a == op->b) { if (op->forced_wait == 0u) continue; op = make_nop_op(kc->a, op->forced_wait, 1u); }
        if (i >= blk0_end && op->kind == OP_LABEL) { reset_uni_bb_state(ur_of, has_imm, imm_of, dom_ur, dom_hi, dom_im); continue; }
        if (i >= ins_pos && op->pred == ISA_PT && op->forced_wait == 0u && is_single_gpr_wr(op)) {
            uint32_t dst = op->a; int set_dom = i < blk0_end && wr_cnt[dst] == 1u;
            if (op->kind == OP_MOV_U && op->b < 63u && (body_uwr & (1ull << op->b)) == 0ull) { ur_of[dst] = (int)op->b; has_imm[dst] = 0u; if (set_dom) { dom_ur[dst] = (int)op->b; dom_hi[dst] = 0u; } continue; }
            if (op->kind == OP_MOV_I) { ur_of[dst] = -1; has_imm[dst] = 1u; imm_of[dst] = op->imm; if (set_dom) { dom_ur[dst] = -1; dom_hi[dst] = 1u; dom_im[dst] = op->imm; } continue; }
            if (op->kind == OP_MOV_R) {
                int nu = op->b == ISA_RZ ? -1 : (op->b < 255u ? ur_of[op->b] : -1); uint8_t nh = op->b == ISA_RZ ? 1u : (op->b < 255u ? has_imm[op->b] : 0u);
                uint32_t ni = op->b == ISA_RZ ? 0u : (op->b < 255u ? imm_of[op->b] : 0u);
                ur_of[dst] = nu; has_imm[dst] = nh; imm_of[dst] = ni; if (set_dom) { dom_ur[dst] = nu; dom_hi[dst] = nh; dom_im[dst] = ni; } continue; }
            int ureg = try_get_or_make_uni_alu_op(kc, op, ur_of, has_imm, imm_of, uops, &un);
            if (ureg >= 0) {
                opt_set_mov_i(op, 0u); op->kind = OP_MOV_U; op->b = (uint32_t)ureg; op_add_ur(&op->ureads, (uint32_t)ureg);
                ur_of[dst] = ureg; has_imm[dst] = 0u; if (set_dom) { dom_ur[dst] = ureg; dom_hi[dst] = 0u; } continue; } }
        for (uint32_t wj = 0u; wj < 4u; ++wj) for (uint64_t wm = op->writes.w[wj]; wm != 0u; wm &= wm - 1u) { uint32_t r = (wj << 6u) + (uint32_t)__builtin_ctzll(wm); if (r < 255u) { ur_of[r] = -1; has_imm[r] = 0u; } }
        if (i >= blk0_end && (op->is_branch || op->is_exit)) reset_uni_bb_state(ur_of, has_imm, imm_of, dom_ur, dom_hi, dom_im); }
    if (un > 0u) insert_ops_at(kc, ins_pos, uops, un); }
static Skl2Insn *schedule_and_encode(KernelCompiler *kc, size_t *out_count) {
    uint64_t u_s0 = (1ull << kc->ur_desc) | (1ull << (kc->ur_desc + 1u)) | 0x3Full | (kc->kdef->has_cluster ? 0x180ull : 0x80ull);
    for (size_t i = 0u; i < kc->op_len; ++i) u_s0 |= (kc->ops[i]->ureads | kc->ops[i]->uwrites) & ((1ull << 63u) - 1ull);
    kc->ur_used = kc->ur_ever = u_s0;
    OpSnap s0 = snap_ops(kc); optimize_ops(kc, 3); reorder_ops(kc, 1, 0);
    OpSnap spre = snap_ops(kc); int prev_c = 1; opt_compact_regs(kc, 1); opt_dedup_phys(kc); opt_clean_cfg(kc);
    uint32_t rbest = kc_used_regs(kc, NULL), obest = sm121_cta_occ(kc->kdef->block, rbest, kc->smem_bytes), r2 = rbest, wpc = (kc->kdef->block + 31u) / 32u;
    if (rbest > 18u && ((kc->strict_reg_budget && rbest > kc->kdef->regs) || sm121_cta_occ(kc->kdef->block, 32u, kc->smem_bytes) > obest)) {
        OpSnap sb = snap_ops(kc);
        for (int m = 2; m >= -1 && ((kc->strict_reg_budget && rbest > kc->kdef->regs) || (m >= 0 && (m > 0 || obest * wpc < 28u) && sm121_cta_occ(kc->kdef->block, m == 2 ? 32u : (r2 > 36u ? r2 - 20u : 16u), kc->smem_bytes) > obest)); --m) {
            kc->ur_used = kc->ur_ever = u_s0; restore_ops(kc, &s0); optimize_ops(kc, m > 0 ? m : 0); if (m >= 0) reorder_ops(kc, m > 0, 0);
            if ((m >= 2) == prev_c && ops_eq(kc, &spre)) continue;
            free_snap(&spre); spre = snap_ops(kc); prev_c = m >= 2;
            opt_compact_regs(kc, 1); opt_dedup_phys(kc); opt_clean_cfg(kc);
            uint32_t rm = kc_used_regs(kc, NULL), om = sm121_cta_occ(kc->kdef->block, rm, kc->smem_bytes);
            if (m == 2) r2 = rm;
            if (om > obest || (kc->strict_reg_budget && rbest > kc->kdef->regs && rm < rbest)) { free_snap(&sb); sb = snap_ops(kc); obest = om; rbest = rm; } }
        restore_ops(kc, &sb); free_snap(&sb); }
    opt_hoist_phys_slack(kc); opt_unalias_loads(kc); opt_hoist_before_acqbulk(kc); reorder_ops(kc, 1, 1);
    free_snap(&spre); verify_smem_war(kc); free_snap(&s0);
    Skl2Vec real_ops; skl2_vec_init(&real_ops);
    resolve_scoreboards(kc, &real_ops);
    OpCfg g; op_cfg_build((CodeOp *const *)real_ops.items, real_ops.len, &g);
    SchedDist *in_dist = (SchedDist *)skl2_xmalloc((g.nb > 0u ? g.nb : 1u) * sizeof(*in_dist));
    memset(in_dist, SD_INF, (g.nb > 0u ? g.nb : 1u) * sizeof(*in_dist));
    for (int chg = 1; chg;) {
        chg = 0;
        for (size_t rb = g.nb; rb > 0u; --rb) {
            size_t b = rb - 1u; SchedDist out_d, ni; memset(&out_d, SD_INF, sizeof(out_d));
            for (int k = 0; k < 2; ++k) if (g.succ[b][k] >= 0) sched_min_bytes((int8_t *)&out_d, (const int8_t *)&in_dist[g.succ[b][k]], sizeof(out_d));
            sched_step_back((CodeOp *const *)real_ops.items, g.blk_s[b], g.blk_e[b], &out_d, &ni);
            if (memcmp(&ni, &in_dist[b], sizeof(ni)) != 0) { in_dist[b] = ni; chg = 1; } } }
    SchedState ss; memset(&ss, 0, sizeof(ss));
    int bar_issue_has[SKL2_BAR_COUNT] = {0}, bar_issue_cyc[SKL2_BAR_COUNT], cur_cycle = 0;
    CodeOp *last_real = NULL; Skl2Vec sched_ops; skl2_vec_init(&sched_ops);
    for (size_t b = 0u; b < g.nb; ++b) {
        if (last_real != NULL) drain_stall_gap(kc->a, &sched_ops, &last_real, &cur_cycle, sched_need_succ(&ss, bar_issue_has, bar_issue_cyc, cur_cycle, &in_dist[b]) - cur_cycle);
        memset(&ss, 0, sizeof(ss)); memset(bar_issue_has, 0, sizeof(bar_issue_has)); last_real = NULL;
        for (size_t i = g.blk_s[b]; i < g.blk_e[b]; ++i) {
            CodeOp *op = (CodeOp *)real_ops.items[i];
            if (op->kind == OP_LABEL) { skl2_vec_push(&sched_ops, op); continue; }
            int need = cur_cycle, op_i32 = op_is_int32_pipe(op);
            for (uint32_t wj = 0u; wj < 4u; ++wj) {
                for (uint64_t rm = op->reads.w[wj]; rm != 0u; rm &= rm - 1u) {
                    int r = (int)((wj << 6u) + (uint32_t)__builtin_ctzll(rm));
                    if (r < 255 && ss.ready_r_has[r]) {
                        int extra = (op->pipe == PIPE_INT64 || (op->pipe == PIPE_MMA && ss.ready_r_pipe[r] != PIPE_MMA)) ? 3 : 0;
                        int same4 = (ss.ready_r_pipe[r] == PIPE_FP32 && op->pipe == PIPE_FP32) || (ss.ready_r_i32[r] && op_i32);
                        need = imax(need, ss.ready_r_cyc[r] + (same4 ? 4 : ss.ready_r_lat[r] + extra)); }
                    if (r < 255 && ss.ready_r_has[r] && rset_has(&op->mem_addr_reads, (uint32_t)r)) need = imax(need, ss.ready_r_cyc[r] + ss.ready_r_lat[r] + 1); }
                for (uint64_t wm = op->writes.w[wj]; wm != 0u; wm &= wm - 1u) { int r = (int)((wj << 6u) + (uint32_t)__builtin_ctzll(wm)); if (r < 255) need = imax(need, ss.war_ready_r[r]); } }
            for (uint32_t u = 0u; u < 64u; ++u) {
                if ((op->ureads & (1ull << u)) != 0u && ss.ready_ur_has[u]) need = imax(need, ss.ready_ur_cyc[u] + ss.ready_ur_lat[u] + (op->pipe == PIPE_MMA ? 3 : 0));
                if ((op->uwrites & (1ull << u)) != 0u) need = imax(need, ss.war_ready_ur[u]); }
            int sel_p = op_fast_pred_read(op);
            for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
                if ((op->preads & (1u << p)) != 0u) need = imax(need, ss.ready_p[p] - (sel_p ? 8 : 0));
                if ((op->pwrites & (1u << p)) != 0u) need = imax(need, ss.war_ready_p[p]); }
            if (op->wait != 0u) for (uint32_t sb = 0u; sb < SKL2_BAR_COUNT; ++sb) if ((op->wait & (1u << sb)) != 0u && bar_issue_has[sb]) need = imax(need, bar_issue_cyc[sb] + 5);
            if (op->kind == OP_DEPBAR_LE && bar_issue_has[0]) need = imax(need, bar_issue_cyc[0] + 5);
            int is_cf = (i + 1u == g.blk_e[b]) && (op->kind == OP_BRA || op->kind == OP_BSYNC);
            if (is_cf) for (int k = 0; k < 2; ++k) if (g.succ[b][k] >= 0) need = imax(need, sched_need_succ(&ss, bar_issue_has, bar_issue_cyc, cur_cycle, &in_dist[g.succ[b][k]]) - imax(op_base_stall(op), (int)op->min_stall));
            drain_stall_gap(kc->a, &sched_ops, &last_real, &cur_cycle, need - cur_cycle);
            op->stall = (uint8_t)op_base_stall(op);
            int mma_war = op->kind == OP_HMMA ? 10 : 18;
            for (uint32_t wj = 0u; wj < 4u; ++wj) {
                for (uint64_t wm = op->writes.w[wj]; wm != 0u; wm &= wm - 1u) { int r = (int)((wj << 6u) + (uint32_t)__builtin_ctzll(wm)); if (r < 255) { ss.ready_r_has[r] = 1; ss.ready_r_cyc[r] = cur_cycle; ss.ready_r_pipe[r] = op->pipe; ss.ready_r_lat[r] = op->fixed_lat; ss.ready_r_i32[r] = (uint8_t)op_i32; } }
                for (uint64_t mm = op->mem_addr_reads.w[wj]; mm != 0u; mm &= mm - 1u) { int r = (int)((wj << 6u) + (uint32_t)__builtin_ctzll(mm)); if (r < 255) ss.war_ready_r[r] = imax(ss.war_ready_r[r], cur_cycle + 6); }
                if (op->var_lat || op->pipe == PIPE_MMA || op->kind == OP_R2UR) for (uint64_t rm = op->reads.w[wj]; rm != 0u; rm &= rm - 1u) { int r = (int)((wj << 6u) + (uint32_t)__builtin_ctzll(rm)); if (r < 255) ss.war_ready_r[r] = imax(ss.war_ready_r[r], cur_cycle + (op->pipe == PIPE_MMA ? mma_war : 6)); } }
            for (uint32_t u = 0u; u < 64u; ++u) {
                if ((op->uwrites & (1ull << u)) != 0u) { ss.ready_ur_has[u] = 1; ss.ready_ur_cyc[u] = cur_cycle; ss.ready_ur_lat[u] = (int)op->fixed_lat; }
                if ((op->ureads & (1ull << u)) != 0u) ss.war_ready_ur[u] = imax(ss.war_ready_ur[u], cur_cycle + (op->pipe == PIPE_MMA ? mma_war : 6)); }
            for (uint32_t p = 0u; p < SKL2_PRED_LIMIT; ++p) {
                if ((op->pwrites & (1u << p)) != 0u) ss.ready_p[p] = cur_cycle + 13;
                if ((op->var_lat || !rset_empty(&op->mem_addr_reads)) && (op->preads & (1u << p)) != 0u) ss.war_ready_p[p] = imax(ss.war_ready_p[p], cur_cycle + 6); }
            if (op->var_lat) { bar_issue_has[op->wr] = 1; bar_issue_cyc[op->wr] = cur_cycle; }
            else if (op->kind == OP_LDGDEPBAR) { bar_issue_has[0] = 1; bar_issue_cyc[0] = cur_cycle; }
            if (op->rd < SKL2_BAR_COUNT) { bar_issue_has[op->rd] = 1; bar_issue_cyc[op->rd] = cur_cycle; }
            cur_cycle += imax((int)op->stall, (int)op->min_stall); skl2_vec_push(&sched_ops, op);
            last_real = (is_cf || (op->is_exit && op->pred == ISA_PT)) ? NULL : op; } }
    skl2_xfree(in_dist); op_cfg_free(&g);
    Skl2Map label_pc; skl2_map_init(&label_pc);
    int64_t pc = 0; size_t insn_n = 0u, wi = 0u;
    for (size_t i = 0u; i < sched_ops.len; ++i) {
        CodeOp *op = (CodeOp *)sched_ops.items[i];
        if (op->kind == OP_LABEL) skl2_map_set(&label_pc, op->label, (void *)(intptr_t)(pc + 1)); else { pc += 16; insn_n++; } }
    Skl2Insn *insns = (Skl2Insn *)skl2_arena_alloc(kc->a, (insn_n > 0u ? insn_n : 1u) * sizeof(Skl2Insn));
    pc = 0; uint32_t latch_r[3] = { ISA_RZ, ISA_RZ, ISA_RZ };
    for (size_t i = 0u; i < sched_ops.len; ++i) {
        CodeOp *op = (CodeOp *)sched_ops.items[i];
        if (op->kind == OP_LABEL) { latch_r[0] = latch_r[1] = latch_r[2] = ISA_RZ; continue; }
        uint32_t reuse = tune_block_reuse((CodeOp **)sched_ops.items, sched_ops.len, i, latch_r);
        int64_t delta = op->is_branch ? ((int64_t)(intptr_t)skl2_map_get(&label_pc, op->target_label) - 1) - (pc + 16) : 0;
        if (op->kind == OP_LDG || op->kind == OP_STG || op->kind == OP_LDS_W || op->kind == OP_STS || op->kind == OP_LDGSTS128 || op->kind == OP_LDGSTS32 || op->kind == OP_ATOMG_CAS_U64) {
            int64_t lim = op_disp_lim(op->kind);
            if ((int64_t)op->offset < -lim || (int64_t)op->offset >= lim) skl2_fail(kc->err, "E_CONST", kc->file, kc->kdef->line, "kernel %s displacement %d exceeds ISA range", kc->kdef->name, op->offset); }
        insns[wi++] = encode_one_op(op, delta, reuse); pc += 16; }
    skl2_map_free(&label_pc); skl2_vec_free(&real_ops); skl2_vec_free(&sched_ops);
    *out_count = wi; return insns; }
typedef struct UniCand { uint8_t kind, width, is_p, in_lp; uint32_t key, score; } UniCand;
typedef struct UniPlanCtx { KernelCompiler *kc; UniCand c[160]; uint32_t n, loop_d, umul, cur_uw, peak_uw, peak_req, u64_w; } UniPlanCtx;
static void uni_plan_add(UniPlanCtx *uc, uint8_t kd, uint32_t key, uint8_t w, uint32_t sc, uint8_t is_p) {
    uint8_t lp = uc->loop_d > 0u ? 1u : 0u;
    for (uint32_t i = 0u; i < uc->n; ++i) if (uc->c[i].kind == kd && uc->c[i].key == key && uc->c[i].width == w) { uc->c[i].in_lp |= lp; uc->c[i].score += (is_p && !lp) ? 1u : sc; return; }
    if (uc->n < 160u) uc->c[uc->n++] = (UniCand){ kd, w, is_p, lp, key, sc }; }
static void uni_plan_expr_cb(const Skl2Expr *e, void *ctx) {
    UniPlanCtx *uc = (UniPlanCtx *)ctx; KernelCompiler *kc = uc->kc; uint32_t lw = uc->loop_d >= 2u ? 24u : (uc->loop_d == 1u ? 10u : 2u);
    if (e->kind == EXPR_IDENT && skl2_map_has(&kc->param_offsets, e->sval)) {
        ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->sval); uint8_t nr = type_regs(ps->vtype);
        if (strcmp(ps->vtype, "blob") != 0 && (nr == 1u || nr == 2u) && (kc->kdef->regs >= 56u || ps->is_ptr || ps->pbytes == 4u) && ps->pbytes == (uint32_t)nr * 4u && ps->c_off < 0x8000u && (ps->c_off & (ps->pbytes - 1u)) == 0u) uni_plan_add(uc, 1u, ps->c_off, nr, lw, 1u);
    } else if (e->kind == EXPR_CALL && is_const_param_call(kc, e)) {
        uint8_t nr = strcmp(e->sval, "param_u64") == 0 ? 2u : 1u; ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc->param_offsets, e->args[0]->sval); Skl2MetaVal omv; (void)try_val_int(kc, e->args[1], &omv);
        uint32_t coff = ps->c_off + (uint32_t)omv.ival, bw = (uc->loop_d >= 2u ? 32u : (uc->loop_d == 1u ? 14u : 4u)) * uc->umul;
        if (coff < 0x8000u && (coff & (nr * 4u - 1u)) == 0u) uni_plan_add(uc, 1u, coff, nr, bw, 0u);
    } else if (e->kind == EXPR_CALL && e->arg_count == 0u) {
        static const struct { const char *k; uint32_t id; uint8_t kd; } kU[] = { {"ctaid_x", ISA_SR_CTAID_X, 2u}, {"ctaid_y", ISA_SR_CTAID_Y, 2u}, {"ctaid_z", ISA_SR_CTAID_Z, 2u}, {"ntid_x", ISA_C0_NTID_X, 1u}, {"ntid_y", ISA_C0_NTID_Y, 1u}, {"grid_x", ISA_C0_NCTAID_X, 1u}, {"grid_y", ISA_C0_NCTAID_Y, 1u} };
        for (size_t i = 0u; i < sizeof(kU) / sizeof(kU[0]); ++i) if (strcmp(e->sval, kU[i].k) == 0) { uni_plan_add(uc, kU[i].kd, kU[i].id, 1u, (uc->loop_d > 0u ? lw + 4u : 4u) * uc->umul, 0u); break; } } }
static void uni_plan_stmts(UniPlanCtx *uc, const Skl2StmtList *sl) {
    uint32_t base_uw = uc->cur_uw;
    for (size_t i = 0u; i < sl->len; ++i) {
        const Skl2Stmt *st = sl->items[i]; int is_lp = st->kind == STMT_FOR || st->kind == STMT_WHILE || st->kind == STMT_PIPELINE_FOR; uint32_t for_uw = uc->cur_uw;
        if ((st->kind == STMT_DECL || st->kind == STMT_FOR) && st->storage != NULL && strcmp(st->storage, "ureg") == 0 && (strcmp(st->vtype, "u32") == 0 || strcmp(st->vtype, "i32") == 0 || strcmp(st->vtype, "u64") == 0)) {
            uint8_t nr = type_regs(st->vtype), sc_u = nr > 1u ? ((st->e1 != NULL && st->e1->kind == EXPR_TERNARY) ? 15u : 9u) : 4u; int dir = (st->kind == STMT_DECL && st->e1 != NULL && !skl2_map_has(&uc->kc->assigned_vars, st->name)) ? (try_direct_uni_ur(uc->kc, st->e1, nr, 0) >= 0) : 0;
            if (!dir) { uc->cur_uw += nr; if (uc->cur_uw > uc->peak_uw) { uc->peak_uw = uc->cur_uw; } if (uc->cur_uw + sc_u > uc->peak_req) { uc->peak_req = uc->cur_uw + sc_u; } if (nr == 2u && sc_u > uc->u64_w) { uc->u64_w = sc_u; } } }
        if (is_lp) uc->loop_d++;
        skl2_walk_stmt_exprs(st, 0, uni_plan_expr_cb, uc);
        if (st->kind == STMT_UNROLL) { Skl2MetaVal a0, a1; uint32_t sv = uc->umul; if (try_val_int(uc->kc, st->e1, &a0) && try_val_int(uc->kc, st->e2, &a1) && a1.ival > a0.ival) { uint32_t c = (uint32_t)(a1.ival - a0.ival); uc->umul = sv * (c > 4u ? 4u : c); if (uc->umul > 8u) uc->umul = 8u; } uni_plan_stmts(uc, &st->body); uc->umul = sv; }
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) { uni_plan_stmts(uc, &st->body); uni_plan_stmts(uc, &st->else_body); }
        else if (skl2_stmt_has_body(st->kind)) uni_plan_stmts(uc, &st->body);
        if (st->kind == STMT_FOR) uc->cur_uw = for_uw;
        if (is_lp) uc->loop_d--; }
    uc->cur_uw = base_uw; }
static Skl2KernelImage *compile_one_kernel(Skl2Arena *a, Skl2Err *err, const Skl2LoweredKernel *kdef, const Skl2Map *consts, int strict_reg_budget, uint32_t sm_num) {
    KernelCompiler kc; memset(&kc, 0, sizeof(kc)); kc.a = a; kc.err = err; kc.kdef = kdef; kc.strict_reg_budget = strict_reg_budget; kc.sm_num = sm_num; kc.file = kdef->file; kc.cur_line = kdef->line; kc.ctx_sgn = -1;
    if (kdef->has_cluster) {
        uint64_t cprod = (uint64_t)kdef->cluster[0] * (uint64_t)kdef->cluster[1] * (uint64_t)kdef->cluster[2], clim = sm_num == 120u ? 8ull : 16ull;
        if (cprod == 0ull || cprod > clim) skl2_fail(err, "E_ATTR", kc.file, kc.cur_line, "kernel '%s' cluster size %" PRIu64 " exceeds sm_%u limit %" PRIu64, kdef->name, cprod, sm_num, clim); }
    skl2_map_init(&kc.consts); for (size_t i = 0u; i < consts->len; ++i) skl2_map_set(&kc.consts, consts->order[i], skl2_map_get(consts, consts->order[i]));
    ra_init(&kc.alloc); if (kdef->regs >= 4u && kdef->regs - 2u < SKL2_REG_LIMIT) kc.alloc.max_regs = kdef->regs - 2u;
    push_scope(&kc); skl2_map_init(&kc.smem); skl2_map_init(&kc.cached_sr); skl2_map_init(&kc.param_offsets); skl2_map_init(&kc.param_loaded); skl2_map_init(&kc.assigned_vars);
    kc.smem_bytes = kdef->has_cluster ? 0x400u : 0u;
    int has_qomma = body_has_call(&kdef->body, "qmma_mxf8_e4m3", "omma_mxf4") || body_has_call(&kdef->body, "qmma_mxf8_e2m1", "qmma_mxf8_e4m3");
    kc.ur_desc = 4u; kc.ur_mma_sel = 6u; kc.ur_cga = kdef->has_cluster ? 8u : ISA_URZ; kc.ur_min_prol = has_qomma ? 24u : (kdef->has_cluster ? 9u : 6u); kc.ur_used = kc.ur_ever = kc.ur_pinned = 0x3Full | ((kdef->has_cluster || has_qomma) ? 0x180ull : 0x80ull);
    kc.param_count = kdef->param_count; kc.param_meta = (Skl2ParamMeta *)skl2_arena_alloc(a, (kdef->param_count > 0u ? kdef->param_count : 1u) * sizeof(Skl2ParamMeta));
    uint32_t off = 0u;
    for (size_t i = 0u; i < kdef->param_count; ++i) {
        const Skl2LoweredParam *p = &kdef->params[i]; const char *pkind = p->type, *vtype = p->type; uint32_t nr = type_regs(p->type), palign = 4u, pbytes = nr * 4u;
        if (p->is_blob) { pkind = "b8"; palign = p->blob_align; pbytes = p->blob_bytes; vtype = "blob"; } else if (p->is_ptr) { pkind = "ptr"; palign = pbytes = 8u; vtype = "u64"; }
        else if (strcmp(p->type, "u8") == 0) palign = pbytes = 1u; else if (strcmp(p->type, "u16") == 0) palign = pbytes = 2u; else palign = pbytes > 16u ? 16u : pbytes;
        off = (off + palign - 1u) / palign * palign;
        if ((uint64_t)ISA_C0_PARAM_BASE + (uint64_t)off + (uint64_t)pbytes > 0x10000ull) skl2_fail(err, "E_ELF", kc.file, kc.cur_line, "kernel '%s' parameter bank exceeds 64 KiB", kdef->name);
        ParamSlot *ps = (ParamSlot *)skl2_arena_alloc(a, sizeof(ParamSlot)); ps->c_off = ISA_C0_PARAM_BASE + off; ps->vtype = vtype; ps->pbytes = pbytes; ps->is_ptr = (uint8_t)p->is_ptr; skl2_map_set(&kc.param_offsets, p->name, ps);
        kc.param_meta[i] = (Skl2ParamMeta){ p->name, pkind, palign, pbytes, off }; off += pbytes; }
    kc.param_total_bytes = off;
    CodeOp *lddesc = emit_op(&kc, OP_LDCU); lddesc->a = kc.ur_desc; lddesc->b = ISA_C0_GLOBAL_DESC; lddesc->c = 64u; op_add_ur(&lddesc->uwrites, kc.ur_desc); op_add_ur(&lddesc->uwrites, kc.ur_desc + 1u); lddesc->var_lat = 1u;
    if (kdef->has_cluster) {
        CodeOp *s2u = emit_op(&kc, OP_S2UR); s2u->a = kc.ur_cga; s2u->b = ISA_SR_CGA_CTAID; op_add_ur(&s2u->uwrites, kc.ur_cga); s2u->var_lat = 1u;
        CodeOp *ul = emit_op(&kc, OP_ULEA_SHL); ul->a = ul->b = kc.ur_cga; ul->c = ISA_URZ; ul->d = 24u; op_add_ur(&ul->ureads, kc.ur_cga); op_add_ur(&ul->uwrites, kc.ur_cga); ul->fixed_lat = 6u; }
    kc.prologue_end_op = kc.op_len; kc.has_preexit = kdef->pdl || body_has_call(&kdef->body, "preexit", "pdl_release");
    if (kc.has_preexit) kc.epilogue_label = new_label(&kc, "EPILOGUE");
    collect_assigned_stmts(&kdef->body, &kc.assigned_vars);
    Skl2Map first_param, last_param, first_sr, last_sr, last_var; skl2_map_init(&first_param); skl2_map_init(&last_param); skl2_map_init(&first_sr); skl2_map_init(&last_sr); skl2_map_init(&last_var);
    for (size_t idx = 0u; idx < kdef->body.len; ++idx) {
        Skl2Map ui, us; skl2_map_init(&ui); skl2_map_init(&us); collect_stmt_uses(kdef->body.items[idx], &ui, &us);
        for (size_t i = 0u; i < ui.len; ++i) { const char *nm = ui.order[i]; if (skl2_map_has(&kc.param_offsets, nm)) { if (!skl2_map_has(&first_param, nm)) skl2_map_set(&first_param, nm, (void *)(uintptr_t)(idx + 1u)); skl2_map_set(&last_param, nm, (void *)(uintptr_t)(idx + 1u)); } else skl2_map_set(&last_var, nm, (void *)(uintptr_t)(idx + 1u)); }
        for (size_t i = 0u; i < us.len; ++i) { if (!skl2_map_has(&first_sr, us.order[i])) skl2_map_set(&first_sr, us.order[i], (void *)(uintptr_t)(idx + 1u)); skl2_map_set(&last_sr, us.order[i], (void *)(uintptr_t)(idx + 1u)); }
        skl2_map_free(&ui); skl2_map_free(&us); }
    if (kdef->regs >= 16u) {
        if (body_has_call(&kdef->body, "utmaldg_1d", "utmaldg_2d") || body_has_call(&kdef->body, "mbar_init", "utmaldg_3d")) kc_ensure_tma_urs(&kc);
        UniPlanCtx up; memset(&up, 0, sizeof(up)); up.kc = &kc; up.umul = 1u; uni_plan_stmts(&up, &kdef->body);
        kc.ur_scratch = up.u64_w ? up.u64_w : (up.peak_uw ? 4u : 0u);
        uint8_t pr = (uint8_t)(up.peak_req > 40u ? 40u : up.peak_req), lres = kdef->regs > 168u ? (up.u64_w ? (uint8_t)(up.u64_w + 2u) : (up.peak_uw ? 5u : 0u)) : pr, nres = pr > lres ? pr : lres;
        for (uint32_t i = 1u; i < up.n; ++i) { UniCand x = up.c[i]; uint32_t j = i, xv = (kdef->regs > 168u && x.in_lp) ? ((uint32_t)x.width * 1024u + x.score) : ((x.score * 2u) / x.width); while (j > 0u) { UniCand y = up.c[j - 1u]; uint32_t yv = (kdef->regs > 168u && y.in_lp) ? ((uint32_t)y.width * 1024u + y.score) : ((y.score * 2u) / y.width); if (y.in_lp > x.in_lp || (y.in_lp == x.in_lp && (yv > xv || (yv == xv && y.width >= x.width)))) { break; } up.c[j] = y; --j; } up.c[j] = x; }
        uint32_t av_ur = (uint32_t)(63 - kc.ur_min_prol - __builtin_popcountll(kc.ur_used >> kc.ur_min_prol)), fit_n = 0u, lp_n = 0u, uw_sum = 0u;
        while (lp_n < up.n && up.c[lp_n].in_lp) { if (lp_n == fit_n && uw_sum + up.c[lp_n].width + lres <= av_ur) { uw_sum += up.c[fit_n++].width; } lp_n++; }
        if (kdef->regs <= 168u) { for (uint32_t i = 1u; i < lp_n; ++i) { uint32_t lo = i < fit_n ? 0u : fit_n, j = i; UniCand x = up.c[i]; while (j > lo && up.c[j - 1u].width < x.width) { up.c[j] = up.c[j - 1u]; --j; } up.c[j] = x; } }
        for (uint32_t i = 0u; i < up.n; ++i) { kc.ur_reserve = up.c[i].in_lp ? lres : nres; (void)kc_get_uni(&kc, up.c[i].kind, up.c[i].key, up.c[i].width); } kc.ur_reserve = nres; }
    for (size_t idx = 0u; idx < kdef->body.len; ++idx) {
        for (size_t p = 0u; p < kdef->param_count; ++p) { if (!kdef->params[p].is_blob && (uintptr_t)skl2_map_get(&first_param, kdef->params[p].name) == idx + 1u) {
            ParamSlot *ps = (ParamSlot *)skl2_map_get(&kc.param_offsets, kdef->params[p].name);
            if (kdef->regs < 56u || ps->pbytes < 4u || ps->pbytes > 8u || ps->c_off >= 0x8000u || kc_get_uni(&kc, 1u, ps->c_off, type_regs(ps->vtype)) < 0) { (void)get_param(&kc, kdef->params[p].name, NULL); } } }
        for (size_t s = 0u; s < sizeof(kSrCalls) / sizeof(kSrCalls[0]); ++s) { if ((uintptr_t)skl2_map_get(&first_sr, kSrCalls[s]) == idx + 1u && (kdef->regs < 56u || s == 3u || s == 4u || s == 9u)) { (void)get_sr(&kc, kSrCalls[s], NULL); } }
        const Skl2Stmt *st = kdef->body.items[idx];
        if (st->kind == STMT_DECL) { kc.cur_stmts = &kdef->body; kc.cur_stmt_idx = idx; kc.cur_decl_last = (size_t)(uintptr_t)skl2_map_get(&last_var, st->name); }
        compile_stmt(&kc, st); kc.cur_stmts = NULL;
        prune_dead_map(&kc, &kc.param_loaded, &last_param, idx + 1u, 0); prune_dead_map(&kc, &kc.cached_sr, &last_sr, idx + 1u, 0); prune_dead_map(&kc, &kc.scopes[0], &last_var, idx + 1u, 1); }
    kc.ur_reserve = 0u;
    skl2_map_free(&first_param); skl2_map_free(&last_param); skl2_map_free(&first_sr); skl2_map_free(&last_sr); skl2_map_free(&last_var);
    if (kc.uses_dyn_smem) kc.smem_bytes = (kc.smem_bytes + 15u) & ~15u;
    if (kc.has_preexit) { emit_label(&kc, kc.epilogue_label); emit_bar_op(&kc, OP_PREEXIT, 0u, 8u, 0u); }
    emit_op(&kc, OP_EXIT)->is_exit = 1u;
    if (kc.uni_count > 0u || kc.mma_sel_count > 0u) {
        CodeOp *ums[80]; size_t un = 0u;
        for (uint8_t k = 0u; k < kc.uni_count; ++k) { const UniSlot *us = &kc.uni_slots[k]; CodeOp *uo = alloc_code_op(a, us->kind == 1u ? OP_LDCU : OP_S2UR); uo->a = us->ur; uo->b = us->key; uo->c = (uint32_t)us->width * 32u; uo->var_lat = 1u; for (uint8_t w = 0u; w < us->width; ++w) { op_add_ur(&uo->uwrites, (uint32_t)us->ur + w); } ums[un++] = uo; }
        for (uint8_t k = 0u; k < kc.mma_sel_count; ++k) { uint32_t u = kc.mma_sel_urs[k]; CodeOp *um = alloc_code_op(a, OP_UMOV_I); um->a = u; um->imm = kc.mma_sel_imms[k]; um->fixed_lat = 6u; op_add_ur(&um->uwrites, u); ums[un++] = um; }
        insert_ops_at(&kc, kc.prologue_end_op, ums, un); }
    uint64_t u_live = (1ull << kc.ur_desc) | (1ull << (kc.ur_desc + 1u));
    size_t insn_count = 0u; int max_r = -1; Skl2Insn *insns = schedule_and_encode(&kc, &insn_count); uint32_t reg_count = kc_used_regs(&kc, &max_r);
    for (size_t i = 0u; i < kc.op_len; ++i) u_live |= (kc.ops[i]->ureads | kc.ops[i]->uwrites) & ((1ull << 63u) - 1ull);
    if (strict_reg_budget && reg_count > kdef->regs) { kc.cur_line = kdef->line; skl2_fail(err, "E_REG_SPILL", kc.file, kc.cur_line, "kernel %s requires %u registers (peak R%d), exceeding declared budget %u", kdef->name, reg_count, max_r, kdef->regs); }
    Skl2KernelImage *img = (Skl2KernelImage *)skl2_arena_alloc(a, sizeof(Skl2KernelImage));
    img->name = kdef->name; img->insns = insns; img->insn_count = insn_count; img->params = kc.param_meta; img->param_count = kc.param_count; img->param_bytes = kc.param_total_bytes;
    img->registers = reg_count > 16u ? reg_count : 16u; img->uregisters = (uint32_t)(64 - __builtin_clzll(u_live)); img->max_threads = kdef->block; img->barriers = kc.barriers; img->smem_bytes = kc.smem_bytes; img->stack_bytes = 0u; img->has_cluster = kdef->has_cluster;
    for (int i = 0; i < 3; ++i) img->cluster[i] = kdef->cluster[i];
    skl2_xfree(kc.ops); while (kc.scope_depth > 0u) skl2_map_free(&kc.scopes[--kc.scope_depth]);
    skl2_map_free(&kc.consts); skl2_map_free(&kc.smem); skl2_map_free(&kc.cached_sr); skl2_map_free(&kc.param_offsets); skl2_map_free(&kc.param_loaded); skl2_map_free(&kc.assigned_vars);
    return img; }
typedef struct ParCompileShared { const Skl2LoweredProg *prog; int strict_reg_budget; uint32_t sm_num; size_t next_idx, fail_idx; Skl2KernelImage **raw_imgs; Skl2Err fail_err; pthread_mutex_t mu; } ParCompileShared;
typedef struct ParCompileWorker { ParCompileShared *sh; Skl2Arena arena; } ParCompileWorker;
static void *compile_worker_main(void *arg) {
    ParCompileWorker *w = (ParCompileWorker *)arg; ParCompileShared *sh = w->sh; skl2_arena_init(&w->arena);
    for (;;) {
        size_t cur_fail = __atomic_load_n(&sh->fail_idx, __ATOMIC_RELAXED), idx = __atomic_fetch_add(&sh->next_idx, 1u, __ATOMIC_RELAXED);
        if (idx >= sh->prog->kernel_count || idx >= cur_fail) break;
        Skl2Err werr; memset(&werr, 0, sizeof(werr)); werr.has_jmp = 1;
        if (setjmp(werr.jmp) != 0) {
            pthread_mutex_lock(&sh->mu); if (idx < sh->fail_idx) { sh->fail_idx = idx; sh->fail_err = werr; __atomic_store_n(&sh->fail_idx, idx, __ATOMIC_RELAXED); } pthread_mutex_unlock(&sh->mu); break; }
        sh->raw_imgs[idx] = compile_one_kernel(&w->arena, &werr, sh->prog->kernels[idx], &sh->prog->consts, sh->strict_reg_budget, sh->sm_num); }
    return NULL; }
static Skl2KernelImage *clone_img_to_arena(Skl2Arena *a, const Skl2KernelImage *src) {
    Skl2KernelImage *dst = (Skl2KernelImage *)skl2_arena_alloc(a, sizeof(Skl2KernelImage)); *dst = *src;
    dst->insns = (Skl2Insn *)skl2_arena_alloc(a, (src->insn_count > 0u ? src->insn_count : 1u) * sizeof(Skl2Insn));
    if (src->insn_count > 0u) memcpy(dst->insns, src->insns, src->insn_count * sizeof(Skl2Insn));
    dst->params = (Skl2ParamMeta *)skl2_arena_alloc(a, (src->param_count > 0u ? src->param_count : 1u) * sizeof(Skl2ParamMeta));
    if (src->param_count > 0u) memcpy(dst->params, src->params, src->param_count * sizeof(Skl2ParamMeta));
    return dst; }
Skl2KernelImage **sklc_compile_program_arch(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog, int strict_reg_budget, uint32_t sm_num, size_t *out_count) {
    Skl2KernelImage **imgs = (Skl2KernelImage **)skl2_arena_alloc(a, (prog->kernel_count > 0u ? prog->kernel_count : 1u) * sizeof(Skl2KernelImage *));
    if (prog->kernel_count < 8u) { for (size_t i = 0u; i < prog->kernel_count; ++i) imgs[i] = compile_one_kernel(a, err, prog->kernels[i], &prog->consts, strict_reg_budget, sm_num); *out_count = prog->kernel_count; return imgs; }
    enum { K_WORKERS = 8 }; Skl2KernelImage **raw = (Skl2KernelImage **)skl2_xcalloc(prog->kernel_count, sizeof(Skl2KernelImage *));
    ParCompileShared sh; memset(&sh, 0, sizeof(sh)); sh.prog = prog; sh.strict_reg_budget = strict_reg_budget; sh.sm_num = sm_num; sh.fail_idx = prog->kernel_count; sh.raw_imgs = raw; pthread_mutex_init(&sh.mu, NULL);
    ParCompileWorker ws[K_WORKERS]; pthread_t th[K_WORKERS]; size_t nw = prog->kernel_count < (size_t)K_WORKERS ? prog->kernel_count : (size_t)K_WORKERS;
    for (size_t t = 0u; t < nw; ++t) { memset(&ws[t], 0, sizeof(ws[t])); ws[t].sh = &sh; pthread_create(&th[t], NULL, compile_worker_main, &ws[t]); }
    for (size_t t = 0u; t < nw; ++t) pthread_join(th[t], NULL);
    pthread_mutex_destroy(&sh.mu);
    if (sh.fail_idx < prog->kernel_count) { Skl2Err fe = sh.fail_err; for (size_t t = 0u; t < nw; ++t) skl2_arena_free(&ws[t].arena); skl2_xfree(raw); skl2_fail(err, fe.code, fe.file, fe.line, "%s", fe.msg); }
    for (size_t i = 0u; i < prog->kernel_count; ++i) imgs[i] = clone_img_to_arena(a, raw[i]);
    for (size_t t = 0u; t < nw; ++t) skl2_arena_free(&ws[t].arena);
    skl2_xfree(raw); *out_count = prog->kernel_count; return imgs; }
Skl2KernelImage **sklc_compile_program(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog, int strict_reg_budget, size_t *out_count) {
    return sklc_compile_program_arch(a, err, prog, strict_reg_budget, 121u, out_count); }
