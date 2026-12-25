#include "skl2_common.h"

typedef struct MslSmemSym {
    const char *vtype;
    uint32_t elem_bytes;
    uint32_t count;
    uint32_t offset;
} MslSmemSym;

typedef struct MslVar {
    const char *cname;
    const char *vtype;
} MslVar;

typedef struct MslCtx {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2LoweredKernel *kdef;
    const Skl2KernelImage *img;
    Skl2Map consts;
    Skl2Map scopes[64];
    size_t scope_depth;
    Skl2Map smem;
    Skl2Map param_types;
    Skl2Map blob_offsets;
    uint32_t smem_bytes;
    uint32_t dyn_base;
    uint32_t var_seq;
    int32_t uses_smem;
    int32_t uses_dyn_smem;
    int32_t cur_line;
    Skl2Buf *out;
} MslCtx;

static uint32_t msl_elem_bytes(const char *vt) {
    if (strcmp(vt, "u64") == 0 || strcmp(vt, "u32x2") == 0 || strcmp(vt, "f32x2") == 0) return 8u;
    if (strcmp(vt, "u32x4") == 0 || strcmp(vt, "f32x4") == 0) return 16u;
    if (strcmp(vt, "u32x8") == 0) return 32u;
    return 4u;
}

static const char *msl_type_name(const char *vt) {
    if (strcmp(vt, "i32") == 0) return "int";
    if (strcmp(vt, "f32") == 0) return "float";
    if (strcmp(vt, "u64") == 0) return "ulong";
    if (strcmp(vt, "u32x2") == 0) return "skl2_u32x2";
    if (strcmp(vt, "f32x2") == 0) return "skl2_f32x2";
    if (strcmp(vt, "u32x4") == 0) return "skl2_u32x4";
    if (strcmp(vt, "f32x4") == 0) return "skl2_f32x4";
    if (strcmp(vt, "u32x8") == 0) return "skl2_u32x8";
    return "uint";
}

static const char *msl_vec_lane_type(const char *vt) {
    if (strcmp(vt, "f32x2") == 0 || strcmp(vt, "f32x4") == 0) return "f32";
    return "u32";
}

static int32_t msl_field_idx(const char *f) {
    if (f[0] == 'x' && f[1] == '\0') return 0;
    if (f[0] == 'y' && f[1] == '\0') return 1;
    if (f[0] == 'z' && f[1] == '\0') return 2;
    if (f[0] == 'w' && f[1] == '\0') return 3;
    return 0;
}

static void msl_push_scope(MslCtx *mc) {
    skl2_map_init(&mc->scopes[mc->scope_depth++]);
}

static void msl_pop_scope(MslCtx *mc) {
    skl2_map_free(&mc->scopes[--mc->scope_depth]);
}

static const MslVar *msl_lookup(const MslCtx *mc, const char *name) {
    for (size_t s = mc->scope_depth; s > 0u; --s) {
        const MslVar *v = (const MslVar *)skl2_map_get(&mc->scopes[s - 1u], name);
        if (v != NULL) return v;
    }
    return NULL;
}

static const char *msl_bind(MslCtx *mc, const char *name, const char *vtype) {
    MslVar *v = (MslVar *)skl2_arena_alloc(mc->a, sizeof(MslVar));
    v->cname = skl2_arena_sprintf(mc->a, "v%u_%s", ++mc->var_seq, name);
    v->vtype = vtype;
    skl2_map_set(&mc->scopes[mc->scope_depth - 1u], name, v);
    return v->cname;
}

static int32_t msl_has_prefix(const char *s, const char *p) { size_t n = strlen(p); return strncmp(s, p, n) == 0; }

static void msl_scan_expr(const Skl2Expr *e, void *raw) {
    MslCtx *mc = (MslCtx *)raw;
    if (e == NULL || e->kind != EXPR_CALL) return;
    const char *n = e->sval;
    if (msl_has_prefix(n, "dyn_")) {
        mc->uses_dyn_smem = 1;
        mc->uses_smem = 1;
    } else if (msl_has_prefix(n, "lds") || msl_has_prefix(n, "sts") ||
               msl_has_prefix(n, "ldgsts") || msl_has_prefix(n, "ldsm_") ||
               msl_has_prefix(n, "mbar_") || strcmp(n, "smem_base") == 0 ||
               strcmp(n, "tma_load_2d") == 0 || strcmp(n, "cluster_lds32") == 0) {
        mc->uses_smem = 1;
    }
}

static void msl_collect_stmts(MslCtx *mc, const Skl2StmtList *stmts) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        skl2_walk_stmt_exprs(st, 0, msl_scan_expr, mc);
        if (st->kind == STMT_SHARED) {
            Skl2MetaVal mv;
            memset(&mv, 0, sizeof(mv));
            (void)skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &mv);
            uint32_t eb = msl_elem_bytes(st->vtype);
            uint32_t al = eb > 4u ? eb : 4u;
            mc->smem_bytes = (mc->smem_bytes + al - 1u) / al * al;
            MslSmemSym *sym = (MslSmemSym *)skl2_arena_alloc(mc->a, sizeof(MslSmemSym));
            sym->vtype = st->vtype;
            sym->elem_bytes = eb;
            sym->count = (uint32_t)mv.ival;
            sym->offset = mc->smem_bytes;
            skl2_map_set(&mc->smem, st->name, sym);
            mc->smem_bytes += sym->count * eb;
            mc->uses_smem = 1;
        } else if (st->kind == STMT_IF) {
            Skl2MetaVal cv;
            if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv)) {
                msl_collect_stmts(mc, skl2_meta_truthy(&cv) ? &st->body : &st->else_body);
            } else {
                msl_collect_stmts(mc, &st->body);
                msl_collect_stmts(mc, &st->else_body);
            }
        } else if (st->kind == STMT_UNROLL) {
            Skl2MetaVal sv, ev, ivm;
            if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &sv) &&
                skl2_try_eval_meta(mc->a, st->e2, &mc->consts, &ev)) {
                int32_t had = skl2_map_has(&mc->consts, st->name);
                void *old = skl2_map_get(&mc->consts, st->name);
                memset(&ivm, 0, sizeof(ivm));
                ivm.kind = META_INT;
                for (int64_t iv = sv.ival; iv < ev.ival; ++iv) {
                    ivm.ival = iv;
                    skl2_map_set(&mc->consts, st->name, &ivm);
                    msl_collect_stmts(mc, &st->body);
                }
                if (had) skl2_map_set(&mc->consts, st->name, old);
                else skl2_map_del(&mc->consts, st->name);
            }
        } else if (skl2_stmt_has_body(st->kind)) {
            msl_collect_stmts(mc, &st->body);
        }
    }
}

static void msl_emit_preamble(Skl2Buf *b) {
    skl2_buf_puts(b,
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct skl2_u32x2 { uint v[2]; };\n"
        "struct skl2_f32x2 { float v[2]; };\n"
        "struct skl2_u32x4 { uint v[4]; };\n"
        "struct skl2_f32x4 { float v[4]; };\n"
        "struct skl2_u32x8 { uint v[8]; };\n"
        "struct skl2_sim_tmap2d { ulong base_addr; uint dim_x; uint dim_y; uint stride_y_bytes; uint box_x; uint box_y; uint elem_bytes; };\n"
        "struct skl2_sm_ctx { threadgroup uchar *s; threadgroup uchar *d; device uchar *ovf; uint db; };\n"
        "inline bool skl2_sm_is_ovf(skl2_sm_ctx c, uint off) { return c.ovf != nullptr && !(c.d != nullptr && off >= c.db); }\n"
        "inline threadgroup uchar *skl2_sm_tg(skl2_sm_ctx c, uint off) { return (c.d != nullptr && off >= c.db) ? (c.d + (off - c.db)) : (c.s + off); }\n"
        "inline uint skl2_u64_get_lane(ulong x, uint idx) { return idx == 0u ? uint(x & 0xFFFFFFFFul) : uint(x >> 32u); }\n"
        "inline void skl2_u64_set_lane(thread ulong &dst, uint idx, uint v) {\n"
        "    if (idx == 0u) dst = (dst & 0xFFFFFFFF00000000ul) | ulong(v);\n"
        "    else dst = (dst & 0x00000000FFFFFFFFul) | (ulong(v) << 32u);\n"
        "}\n"
        "inline float skl2_bf16_lo(uint u) { return as_type<float>((u & 0xFFFFu) << 16u); }\n"
        "inline float skl2_bf16_hi(uint u) { return as_type<float>(u & 0xFFFF0000u); }\n"
        "inline uint skl2_f32_to_bf16(float x) {\n"
        "    uint u = as_type<uint>(x);\n"
        "    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ((u >> 16u) | 0x0040u) & 0xFFFFu;\n"
        "    return (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;\n"
        "}\n"
        "inline uint skl2_pack_bf16x2(float lo, float hi) { return (skl2_f32_to_bf16(lo) & 0xFFFFu) | (skl2_f32_to_bf16(hi) << 16u); }\n"
        "inline uint skl2_pack_u16x2(uint lo, uint hi) { return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16u); }\n"
        "inline skl2_u32x2 skl2_pack_u32x2(uint a, uint b) { skl2_u32x2 r = {{a, b}}; return r; }\n"
        "inline skl2_u32x4 skl2_pack_u32x4(uint a, uint b, uint c, uint d) { skl2_u32x4 r = {{a, b, c, d}}; return r; }\n"
        "inline skl2_f32x4 skl2_pack_f32x4(float a, float b, float c, float d) { skl2_f32x4 r = {{a, b, c, d}}; return r; }\n"
        "inline skl2_u32x8 skl2_pack_u32x8(uint a, uint b, uint c, uint d, uint e, uint f, uint g, uint h) {\n"
        "    skl2_u32x8 r = {{a, b, c, d, e, f, g, h}}; return r;\n"
        "}\n"
        "inline skl2_u32x2 skl2_lo_u32x2(skl2_u32x4 x) { skl2_u32x2 r = {{x.v[0], x.v[1]}}; return r; }\n"
        "inline skl2_u32x2 skl2_hi_u32x2(skl2_u32x4 x) { skl2_u32x2 r = {{x.v[2], x.v[3]}}; return r; }\n"
        "inline skl2_u32x2 skl2_as_u32x2(skl2_f32x2 x) { skl2_u32x2 r = {{as_type<uint>(x.v[0]), as_type<uint>(x.v[1])}}; return r; }\n"
        "inline skl2_f32x2 skl2_as_f32x2(skl2_u32x2 x) { skl2_f32x2 r = {{as_type<float>(x.v[0]), as_type<float>(x.v[1])}}; return r; }\n"
        "inline skl2_u32x4 skl2_as_u32x4(skl2_f32x4 x) { skl2_u32x4 r = {{as_type<uint>(x.v[0]), as_type<uint>(x.v[1]), as_type<uint>(x.v[2]), as_type<uint>(x.v[3])}}; return r; }\n"
        "inline skl2_f32x4 skl2_as_f32x4(skl2_u32x4 x) { skl2_f32x4 r = {{as_type<float>(x.v[0]), as_type<float>(x.v[1]), as_type<float>(x.v[2]), as_type<float>(x.v[3])}}; return r; }\n"
        "inline float skl2_fmul_rz(float a, float b) { return a * b; }\n"
        "inline float skl2_exp2_ftz(float x) { return x < -126.0f ? 0.0f : exp2(x); }\n"
        "inline float skl2_expf_fast(float x) { return skl2_exp2_ftz(x * 1.4426950408889634f); }\n"
        "inline float skl2_rcp(float x) { return 1.0f / x; }\n"
        "inline float skl2_rsqrt(float x) { return rsqrt(x); }\n"
        "inline float skl2_sin_ftz(float t) { return sin(t * 6.28318530717958647692f); }\n"
        "inline float skl2_cos_ftz(float t) { return cos(t * 6.28318530717958647692f); }\n"
        "inline float skl2_lg2_ftz(float x) { return log2(x); }\n"
        "inline float skl2_silu(float x) { return x * skl2_rcp(1.0f + skl2_exp2_ftz(x * -1.4426950408889634f)); }\n"
        "inline uint skl2_const_p2(uint x) { return (x != 0u && (x & (x - 1u)) == 0u) ? 1u : 0u; }\n"
        "inline uint skl2_bswap32(uint x) { return ((x & 0xFFu) << 24u) | ((x & 0xFF00u) << 8u) | ((x >> 8u) & 0xFF00u) | ((x >> 24u) & 0xFFu); }\n"
        "inline ulong skl2_bswap64(ulong x) { return (ulong(skl2_bswap32(uint(x & 0xFFFFFFFFul))) << 32u) | ulong(skl2_bswap32(uint(x >> 32u))); }\n");
    skl2_buf_puts(b,
        "inline float skl2_e4m3_to_f32(uint b) {\n"
        "    uint sign = (b & 0x80u) << 24u, absb = b & 0x7Fu;\n"
        "    uint bits = absb < 8u ? as_type<uint>(as_type<float>(0x3C800000u | (absb << 20u)) - 0.015625f)\n"
        "                          : (absb == 0x7Fu ? 0x7FC00000u : ((absb + 0x3C0u) << 20u));\n"
        "    return as_type<float>(sign | bits);\n"
        "}\n"
        "inline float skl2_ue4m3_to_f32(uint b) {\n"
        "    uint absb = b & 0x7Fu;\n"
        "    return absb < 8u ? (as_type<float>(0x3C800000u | (absb << 20u)) - 0.015625f) : as_type<float>((absb + 0x3C0u) << 20u);\n"
        "}\n"
        "inline float skl2_ue8m0_to_f32(uint b) {\n"
        "    uint eb = b & 0xFFu;\n"
        "    return eb == 255u ? 0.0f : (eb == 0u ? as_type<float>(0x00400000u) : as_type<float>(eb << 23u));\n"
        "}\n"
        "inline uint skl2_pow2_ceil_e8m0_bits(float amax) {\n"
        "    if (!(amax > 0.0f)) return 0u;\n"
        "    uint exp = (as_type<uint>(amax * (1.0f / 448.0f)) + 0x007FFFFFu) >> 23u;\n"
        "    return exp > 254u ? 254u : exp;\n"
        "}\n"
        "constant float skl2_e2m1_lut[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};\n"
        "inline float skl2_e2m1_nib(uint nib) { return skl2_e2m1_lut[nib & 15u]; }\n"
        "inline skl2_f32x2 skl2_cvt_e2m1x2_f32x2(uint b) { skl2_f32x2 r = {{skl2_e2m1_nib(b), skl2_e2m1_nib(b >> 4u)}}; return r; }\n"
        "inline skl2_f32x4 skl2_cvt_e2m1x4_f32x4(uint w, uint sh) {\n"
        "    uint u = w >> sh;\n"
        "    skl2_f32x4 r = {{skl2_e2m1_nib(u), skl2_e2m1_nib(u >> 4u), skl2_e2m1_nib(u >> 8u), skl2_e2m1_nib(u >> 12u)}};\n"
        "    return r;\n"
        "}\n"
        "inline skl2_f32x4 skl2_cvt_e4m3x4_f32x4(uint w) {\n"
        "    skl2_f32x4 r = {{skl2_e4m3_to_f32(w & 0xFFu), skl2_e4m3_to_f32((w >> 8u) & 0xFFu), skl2_e4m3_to_f32((w >> 16u) & 0xFFu), skl2_e4m3_to_f32((w >> 24u) & 0xFFu)}};\n"
        "    return r;\n"
        "}\n"
        "inline uint skl2_f32_to_e4m3(float x) {\n"
        "    uint u = as_type<uint>(x), sign = (u >> 24u) & 0x80u, au = u & 0x7FFFFFFFu;\n"
        "    if (au > 0x7F800000u) return sign | 0x7Fu;\n"
        "    if (au >= 0x43E00000u) return sign | 0x7Eu;\n"
        "    if (au <= 0x3A800000u) return sign;\n"
        "    if (au < 0x3C800000u) {\n"
        "        uint s = 141u - (au >> 23u), m = (au & 0x7FFFFFu) | 0x800000u;\n"
        "        return sign | ((m + ((1u << (s - 1u)) - 1u) + ((m >> s) & 1u)) >> s);\n"
        "    }\n"
        "    return sign | (((au - 0x3C000000u) + 0x7FFFFu + ((au >> 20u) & 1u)) >> 20u);\n"
        "}\n"
        "inline uint skl2_cvt_f32x2_e4m3x2(float lo, float hi) { return skl2_f32_to_e4m3(lo) | (skl2_f32_to_e4m3(hi) << 8u); }\n"
        "inline uint skl2_f32_to_e2m1(float x) {\n"
        "    if (isnan(x)) return 0u;\n"
        "    uint sign = (as_type<uint>(x) >> 28u) & 8u;\n"
        "    float ax = fabs(x);\n"
        "    uint m = ax < 1.75f ? (ax < 0.75f ? (ax <= 0.25f ? 0u : 1u) : (ax <= 1.25f ? 2u : 3u))\n"
        "                        : (ax < 3.5f ? (ax <= 2.5f ? 4u : 5u) : (ax <= 5.0f ? 6u : 7u));\n"
        "    return sign | m;\n"
        "}\n"
        "inline uint skl2_cvt_f32x2_e2m1x2(float lo, float hi) { return skl2_f32_to_e2m1(lo) | (skl2_f32_to_e2m1(hi) << 4u); }\n"
        "inline uint skl2_cvt_f32x4_e2m1x4(skl2_f32x4 v) { return skl2_cvt_f32x2_e2m1x2(v.v[0], v.v[1]) | (skl2_cvt_f32x2_e2m1x2(v.v[2], v.v[3]) << 8u); }\n"
        "inline uint skl2_prmt_i(uint a, uint c, uint sel) {\n"
        "    uint res = 0u;\n"
        "    for (uint i = 0u; i < 4u; ++i) {\n"
        "        uint s = (sel >> (i * 4u)) & 0xFu, idx = s & 7u;\n"
        "        uint b = idx < 4u ? ((a >> (idx * 8u)) & 0xFFu) : ((c >> ((idx - 4u) * 8u)) & 0xFFu);\n"
        "        if ((s & 8u) != 0u) b = (b & 0x80u) != 0u ? 0xFFu : 0x00u;\n"
        "        res |= b << (i * 8u);\n"
        "    }\n"
        "    return res;\n"
        "}\n"
        "inline uint skl2_hmul2_bf16(uint a, uint b) { return skl2_pack_bf16x2(skl2_bf16_lo(a) * skl2_bf16_lo(b), skl2_bf16_hi(a) * skl2_bf16_hi(b)); }\n"
        "inline uint skl2_cvt_e4m3x2_bf16x2(uint w, uint sel) {\n"
        "    uint p = skl2_prmt_i(w, 0u, sel), b = (p >> 4u) & 0x07F007F0u, t = (b + 0x00100010u) & 0x08000800u;\n"
        "    return skl2_hmul2_bf16((b | (p & 0x80008000u)) + t * 15u, 0x7B807B80u);\n"
        "}\n"
        "inline skl2_u32x2 skl2_cvt_e4m3x4_bf16x4(uint w) {\n"
        "    skl2_u32x2 r = {{skl2_cvt_e4m3x2_bf16x2(w, 0x1404u), skl2_cvt_e4m3x2_bf16x2(w, 0x3424u)}}; return r;\n"
        "}\n");
    skl2_buf_puts(b,
        "inline uint skl2_ldg8(ulong a) { return uint(*reinterpret_cast<const device uchar *>(a)); }\n"
        "inline uint skl2_ldg16(ulong a) { return uint(*reinterpret_cast<const device ushort *>(a)); }\n"
        "inline uint skl2_ldg32(ulong a) { return *reinterpret_cast<const device uint *>(a); }\n"
        "inline ulong skl2_ldg64_u64(ulong a) {\n"
        "    const device uint *p = reinterpret_cast<const device uint *>(a);\n"
        "    return ulong(p[0]) | (ulong(p[1]) << 32u);\n"
        "}\n"
        "inline skl2_u32x2 skl2_ldg64(ulong a) { uint2 q = *reinterpret_cast<const device uint2 *>(a); skl2_u32x2 r = {{q.x, q.y}}; return r; }\n"
        "inline skl2_u32x4 skl2_ldg128(ulong a) { uint4 q = *reinterpret_cast<const device uint4 *>(a); skl2_u32x4 r = {{q.x, q.y, q.z, q.w}}; return r; }\n"
        "inline skl2_u32x8 skl2_ldg256(ulong a) {\n"
        "    const device uint4 *p = reinterpret_cast<const device uint4 *>(a); uint4 q = p[0], t = p[1];\n"
        "    skl2_u32x8 r = {{q.x, q.y, q.z, q.w, t.x, t.y, t.z, t.w}}; return r;\n"
        "}\n"
        "inline void skl2_stg8(ulong a, uint v) { *reinterpret_cast<device uchar *>(a) = uchar(v); }\n"
        "inline void skl2_stg16(ulong a, uint v) { *reinterpret_cast<device ushort *>(a) = ushort(v); }\n"
        "inline void skl2_stg32_u32(ulong a, uint v) { *reinterpret_cast<device uint *>(a) = v; }\n"
        "inline void skl2_stg32_f32(ulong a, float v) { *reinterpret_cast<device float *>(a) = v; }\n"
        "inline void skl2_stg64_u64(ulong a, ulong v) {\n"
        "    device uint *p = reinterpret_cast<device uint *>(a);\n"
        "    p[0] = uint(v & 0xFFFFFFFFul); p[1] = uint(v >> 32u);\n"
        "}\n"
        "inline void skl2_stg64_u32x2(ulong a, skl2_u32x2 v) { *reinterpret_cast<device uint2 *>(a) = uint2(v.v[0], v.v[1]); }\n"
        "inline void skl2_stg64_f32x2(ulong a, skl2_f32x2 v) { *reinterpret_cast<device float2 *>(a) = float2(v.v[0], v.v[1]); }\n"
        "inline void skl2_stg128_u32x4(ulong a, skl2_u32x4 v) { *reinterpret_cast<device uint4 *>(a) = uint4(v.v[0], v.v[1], v.v[2], v.v[3]); }\n"
        "inline void skl2_stg128_f32x4(ulong a, skl2_f32x4 v) { *reinterpret_cast<device float4 *>(a) = float4(v.v[0], v.v[1], v.v[2], v.v[3]); }\n"
        "inline void skl2_stg256_u32x8(ulong a, skl2_u32x8 v) {\n"
        "    device uint4 *p = reinterpret_cast<device uint4 *>(a);\n"
        "    p[0] = uint4(v.v[0], v.v[1], v.v[2], v.v[3]); p[1] = uint4(v.v[4], v.v[5], v.v[6], v.v[7]);\n"
        "}\n"
        "inline uint skl2_smem_ld8(skl2_sm_ctx c, uint off) { return skl2_sm_is_ovf(c, off) ? uint(*(c.ovf + off)) : uint(*skl2_sm_tg(c, off)); }\n"
        "inline uint skl2_smem_ld16(skl2_sm_ctx c, uint off) { return skl2_sm_is_ovf(c, off) ? uint(*reinterpret_cast<device ushort *>(c.ovf + off)) : uint(*reinterpret_cast<threadgroup ushort *>(skl2_sm_tg(c, off))); }\n"
        "inline uint skl2_smem_ld32(skl2_sm_ctx c, uint off) { return skl2_sm_is_ovf(c, off) ? *reinterpret_cast<device uint *>(c.ovf + off) : *reinterpret_cast<threadgroup uint *>(skl2_sm_tg(c, off)); }\n"
        "inline float skl2_smem_ld32_f32(skl2_sm_ctx c, uint off) { return as_type<float>(skl2_smem_ld32(c, off)); }\n"
        "inline ulong skl2_smem_ld64_u64(skl2_sm_ctx c, uint off) { return ulong(skl2_smem_ld32(c, off)) | (ulong(skl2_smem_ld32(c, off + 4u)) << 32u); }\n"
        "inline skl2_u32x2 skl2_smem_ld64(skl2_sm_ctx c, uint off) { skl2_u32x2 r = {{skl2_smem_ld32(c, off), skl2_smem_ld32(c, off + 4u)}}; return r; }\n"
        "inline skl2_u32x4 skl2_smem_ld128(skl2_sm_ctx c, uint off) { uint4 q = skl2_sm_is_ovf(c, off) ? *reinterpret_cast<device uint4 *>(c.ovf + off) : *reinterpret_cast<threadgroup uint4 *>(skl2_sm_tg(c, off)); skl2_u32x4 r = {{q.x, q.y, q.z, q.w}}; return r; }\n"
        "inline skl2_f32x4 skl2_smem_ld128_f32(skl2_sm_ctx c, uint off) { float4 q = skl2_sm_is_ovf(c, off) ? *reinterpret_cast<device float4 *>(c.ovf + off) : *reinterpret_cast<threadgroup float4 *>(skl2_sm_tg(c, off)); skl2_f32x4 r = {{q.x, q.y, q.z, q.w}}; return r; }\n"
        "inline void skl2_smem_st8(skl2_sm_ctx c, uint off, uchar v) { if (skl2_sm_is_ovf(c, off)) *(c.ovf + off) = v; else *skl2_sm_tg(c, off) = v; }\n"
        "inline void skl2_smem_st32_u32(skl2_sm_ctx c, uint off, uint v) { if (skl2_sm_is_ovf(c, off)) *reinterpret_cast<device uint *>(c.ovf + off) = v; else *reinterpret_cast<threadgroup uint *>(skl2_sm_tg(c, off)) = v; }\n"
        "inline void skl2_smem_st32_f32(skl2_sm_ctx c, uint off, float v) { skl2_smem_st32_u32(c, off, as_type<uint>(v)); }\n"
        "inline void skl2_smem_st64_u64(skl2_sm_ctx c, uint off, ulong v) { skl2_smem_st32_u32(c, off, uint(v & 0xFFFFFFFFul)); skl2_smem_st32_u32(c, off + 4u, uint(v >> 32u)); }\n"
        "inline void skl2_smem_st64_u32x2(skl2_sm_ctx c, uint off, skl2_u32x2 v) { skl2_smem_st32_u32(c, off, v.v[0]); skl2_smem_st32_u32(c, off + 4u, v.v[1]); }\n"
        "inline void skl2_smem_st64_f32x2(skl2_sm_ctx c, uint off, skl2_f32x2 v) { skl2_smem_st32_f32(c, off, v.v[0]); skl2_smem_st32_f32(c, off + 4u, v.v[1]); }\n"
        "inline void skl2_smem_st128_u32x4(skl2_sm_ctx c, uint off, skl2_u32x4 v) { uint4 q = uint4(v.v[0], v.v[1], v.v[2], v.v[3]); if (skl2_sm_is_ovf(c, off)) *reinterpret_cast<device uint4 *>(c.ovf + off) = q; else *reinterpret_cast<threadgroup uint4 *>(skl2_sm_tg(c, off)) = q; }\n"
        "inline void skl2_smem_st128_f32x4(skl2_sm_ctx c, uint off, skl2_f32x4 v) { float4 q = float4(v.v[0], v.v[1], v.v[2], v.v[3]); if (skl2_sm_is_ovf(c, off)) *reinterpret_cast<device float4 *>(c.ovf + off) = q; else *reinterpret_cast<threadgroup float4 *>(skl2_sm_tg(c, off)) = q; }\n"
        "inline void skl2_ldgsts128_fn(skl2_sm_ctx c, uint off, ulong ga, uint pred) {\n"
        "    uint4 q = pred != 0u ? *reinterpret_cast<const device uint4 *>(ga) : uint4(0u);\n"
        "    if (skl2_sm_is_ovf(c, off)) *reinterpret_cast<device uint4 *>(c.ovf + off) = q; else *reinterpret_cast<threadgroup uint4 *>(skl2_sm_tg(c, off)) = q;\n"
        "}\n"
        "inline void skl2_ldgsts32_fn(skl2_sm_ctx c, uint off, ulong ga) { skl2_smem_st32_u32(c, off, *reinterpret_cast<const device uint *>(ga)); }\n");
    skl2_buf_puts(b,
        "inline uint skl2_atomg_add_u32(ulong a, uint v) { return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(a), v, memory_order_relaxed); }\n"
        "inline uint skl2_atomg_max_u32(ulong a, uint v) { return atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint *>(a), v, memory_order_relaxed); }\n"
        "inline uint skl2_atomg_exch_u32(ulong a, uint v) { return atomic_exchange_explicit(reinterpret_cast<device atomic_uint *>(a), v, memory_order_relaxed); }\n"
        "inline float skl2_atomg_add_f32(ulong a, float v) {\n"
        "    device atomic_uint *p = reinterpret_cast<device atomic_uint *>(a);\n"
        "    uint old_b = atomic_load_explicit(p, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        uint new_b = as_type<uint>(as_type<float>(old_b) + v);\n"
        "        if (atomic_compare_exchange_weak_explicit(p, &old_b, new_b, memory_order_relaxed, memory_order_relaxed)) return as_type<float>(old_b);\n"
        "    }\n"
        "}\n"
        "inline uint skl2_atomg_add_bf16x2(ulong a, uint v) {\n"
        "    device atomic_uint *p = reinterpret_cast<device atomic_uint *>(a);\n"
        "    uint old_b = atomic_load_explicit(p, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        uint new_b = skl2_pack_bf16x2(skl2_bf16_lo(old_b) + skl2_bf16_lo(v), skl2_bf16_hi(old_b) + skl2_bf16_hi(v));\n"
        "        if (atomic_compare_exchange_weak_explicit(p, &old_b, new_b, memory_order_relaxed, memory_order_relaxed)) return old_b;\n"
        "    }\n"
        "}\n"
        "inline ulong skl2_atomg_add_u64(ulong a, ulong v) {\n"
        "    device atomic_uint *p = reinterpret_cast<device atomic_uint *>(a);\n"
        "    uint vlo = uint(v & 0xFFFFFFFFul), olo = atomic_fetch_add_explicit(p, vlo, memory_order_relaxed);\n"
        "    uint vhi = uint(v >> 32u) + ((olo + vlo < olo) ? 1u : 0u);\n"
        "    uint ohi = vhi != 0u ? atomic_fetch_add_explicit(p + 1, vhi, memory_order_relaxed) : atomic_load_explicit(p + 1, memory_order_relaxed);\n"
        "    return ulong(olo) | (ulong(ohi) << 32u);\n"
        "}\n"
        "inline ulong skl2_atomg_max_u64(ulong a, ulong v) {\n"
        "    device atomic_uint *p = reinterpret_cast<device atomic_uint *>(a);\n"
        "    uint vlo = uint(v & 0xFFFFFFFFul), vhi = uint(v >> 32u);\n"
        "    uint ohi = atomic_fetch_max_explicit(p + 1, vhi, memory_order_relaxed);\n"
        "    uint olo = (vhi > ohi) ? atomic_exchange_explicit(p, vlo, memory_order_relaxed)\n"
        "                           : ((vhi == ohi) ? atomic_fetch_max_explicit(p, vlo, memory_order_relaxed) : atomic_load_explicit(p, memory_order_relaxed));\n"
        "    return ulong(olo) | (ulong(ohi) << 32u);\n"
        "}\n"
        "inline ulong skl2_atomg_cas_u64(ulong a, ulong c, ulong v) {\n"
        "    device atomic_uint *p = reinterpret_cast<device atomic_uint *>(a);\n"
        "    uint clo = uint(c & 0xFFFFFFFFul), chi = uint(c >> 32u), vlo = uint(v & 0xFFFFFFFFul), vhi = uint(v >> 32u);\n"
        "    if (vlo != clo) {\n"
        "        uint ohi = atomic_load_explicit(p + 1, memory_order_relaxed);\n"
        "        if (ohi != chi) return ulong(atomic_load_explicit(p, memory_order_relaxed)) | (ulong(ohi) << 32u);\n"
        "        uint olo = clo;\n"
        "        if (!atomic_compare_exchange_weak_explicit(p, &olo, vlo, memory_order_relaxed, memory_order_relaxed))\n"
        "            return ulong(olo) | (ulong(atomic_load_explicit(p + 1, memory_order_relaxed)) << 32u);\n"
        "        atomic_store_explicit(p + 1, vhi, memory_order_relaxed);\n"
        "        return c;\n"
        "    }\n"
        "    uint olo = atomic_load_explicit(p, memory_order_relaxed);\n"
        "    if (olo != clo) return ulong(olo) | (ulong(atomic_load_explicit(p + 1, memory_order_relaxed)) << 32u);\n"
        "    uint ohi = chi;\n"
        "    if (!atomic_compare_exchange_weak_explicit(p + 1, &ohi, vhi, memory_order_relaxed, memory_order_relaxed)) return ulong(olo) | (ulong(ohi) << 32u);\n"
        "    return c;\n"
        "}\n");
    skl2_buf_puts(b,
        "inline void skl2_mbar_init(skl2_sm_ctx c, uint off, uint cnt) {\n"
        "    (void)cnt;\n"
        "    if (skl2_sm_is_ovf(c, off)) { device atomic_uint *mb = reinterpret_cast<device atomic_uint *>(c.ovf + off); atomic_store_explicit(mb, 0u, memory_order_relaxed); atomic_store_explicit(mb + 1, 0u, memory_order_relaxed); }\n"
        "    else { threadgroup atomic_uint *mb = reinterpret_cast<threadgroup atomic_uint *>(skl2_sm_tg(c, off)); atomic_store_explicit(mb, 0u, memory_order_relaxed); atomic_store_explicit(mb + 1, 0u, memory_order_relaxed); }\n"
        "}\n"
        "inline void skl2_mbar_sub_or_xor(skl2_sm_ctx c, uint off, int delta) {\n"
        "    if (skl2_sm_is_ovf(c, off)) {\n"
        "        device atomic_uint *mb = reinterpret_cast<device atomic_uint *>(c.ovf + off);\n"
        "        if (delta == 0) atomic_fetch_xor_explicit(mb, 1u, memory_order_relaxed);\n"
        "        else { uint prev = atomic_fetch_add_explicit(mb + 1, uint(delta), memory_order_relaxed); if (prev + uint(delta) == 0u) atomic_fetch_xor_explicit(mb, 1u, memory_order_relaxed); }\n"
        "    } else {\n"
        "        threadgroup atomic_uint *mb = reinterpret_cast<threadgroup atomic_uint *>(skl2_sm_tg(c, off));\n"
        "        if (delta == 0) atomic_fetch_xor_explicit(mb, 1u, memory_order_relaxed);\n"
        "        else { uint prev = atomic_fetch_add_explicit(mb + 1, uint(delta), memory_order_relaxed); if (prev + uint(delta) == 0u) atomic_fetch_xor_explicit(mb, 1u, memory_order_relaxed); }\n"
        "    }\n"
        "}\n"
        "inline void skl2_mbar_arrive_tx(skl2_sm_ctx c, uint off, uint tx) { skl2_mbar_sub_or_xor(c, off, int(tx)); }\n"
        "inline void skl2_mbar_wait_parity(skl2_sm_ctx c, uint off, uint par) {\n"
        "    uint want = par & 1u;\n"
        "    if (skl2_sm_is_ovf(c, off)) { device atomic_uint *mb = reinterpret_cast<device atomic_uint *>(c.ovf + off); while ((atomic_load_explicit(mb, memory_order_relaxed) & 1u) == want) { threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); } }\n"
        "    else { threadgroup atomic_uint *mb = reinterpret_cast<threadgroup atomic_uint *>(skl2_sm_tg(c, off)); while ((atomic_load_explicit(mb, memory_order_relaxed) & 1u) == want) { threadgroup_barrier(mem_flags::mem_threadgroup); } }\n"
        "}\n"
        "inline void skl2_tma_load_2d(skl2_sm_ctx c, uint sm_off, ulong tp, uint cx, uint cy, uint mb_off) {\n"
        "    const device skl2_sim_tmap2d *tm = reinterpret_cast<const device skl2_sim_tmap2d *>(tp);\n"
        "    uint eb = tm->elem_bytes != 0u ? tm->elem_bytes : 1u, rb = tm->box_x * eb;\n"
        "    for (uint y = 0u; y < tm->box_y; ++y) {\n"
        "        uint row_off = sm_off + y * rb;\n"
        "        if (cy + y < tm->dim_y && cx < tm->dim_x) {\n"
        "            uint vx = (cx + tm->box_x <= tm->dim_x) ? tm->box_x : (tm->dim_x - cx);\n"
        "            const device uchar *src = reinterpret_cast<const device uchar *>(tm->base_addr + ulong(cy + y) * tm->stride_y_bytes + ulong(cx) * eb);\n"
        "            for (uint i = 0u; i < vx * eb; ++i) skl2_smem_st8(c, row_off + i, src[i]);\n"
        "            for (uint i = vx * eb; i < rb; ++i) skl2_smem_st8(c, row_off + i, 0u);\n"
        "        } else { for (uint i = 0u; i < rb; ++i) skl2_smem_st8(c, row_off + i, 0u); }\n"
        "    }\n"
        "    skl2_mbar_sub_or_xor(c, mb_off, -int(tm->box_y * rb));\n"
        "}\ninline ulong skl2_shfl_u64(ulong v, uint src) {\n"
        "    uint lo = simd_shuffle(uint(v & 0xFFFFFFFFul), ushort(src & 31u));\n"
        "    uint hi = simd_shuffle(uint(v >> 32u), ushort(src & 31u));\n"
        "    return ulong(lo) | (ulong(hi) << 32u);\n}\n"
        "inline float skl2_maxf(float a, float b) { return isfinite(a) ? (isfinite(b) ? fmax(a, b) : a) : b; }\n"
        "inline float skl2_minf(float a, float b) { return isfinite(a) ? (isfinite(b) ? fmin(a, b) : a) : b; }\n"
        "inline threadgroup uchar *msl_sm32(threadgroup uchar *tg, uint off) { return tg + (off & 32767u); }\n"
        "inline float skl2_subwarp_reduce(float val, uint max_mask, bool is_max) {\n"
        "    for (uint m = max_mask; m >= 1u; m >>= 1u) {\n"
        "        float o = simd_shuffle_xor(val, ushort(m));\n"
        "        val = is_max ? skl2_maxf(val, o) : (val + o);\n"
        "    }\n"
        "    return val;\n}\n"
        "inline skl2_u32x4 skl2_ldsm_x4(skl2_sm_ctx c, uint lane, uint sm_addr, bool trans) {\n"
        "    uint gid = lane >> 2u, tg = lane & 3u, t4 = tg << 2u;\n"
        "    skl2_u32x4 out;\n"
        "    if (!trans) {\n"
        "        for (uint m = 0u; m < 4u; ++m) out.v[m] = skl2_smem_ld32(c, simd_shuffle(sm_addr, ushort((m << 3u) | gid)) + t4);\n"
        "    } else {\n"
        "        uint g2 = gid << 1u, t2 = tg << 1u;\n"
        "        for (uint m = 0u; m < 4u; ++m) {\n"
        "            uint b = (m << 3u) | t2;\n"
        "            out.v[m] = skl2_smem_ld16(c, simd_shuffle(sm_addr, ushort(b)) + g2) | (skl2_smem_ld16(c, simd_shuffle(sm_addr, ushort(b + 1u)) + g2) << 16u);\n"
        "        }\n"
        "    }\n"
        "    return out;\n"
        "}\n"
        "inline skl2_u32x2 skl2_ldsm_x2(skl2_sm_ctx c, uint lane, uint sm_addr) {\n"
        "    uint gid = lane >> 2u, t4 = (lane & 3u) << 2u;\n"
        "    skl2_u32x2 out = {{skl2_smem_ld32(c, simd_shuffle(sm_addr, ushort(gid)) + t4), skl2_smem_ld32(c, simd_shuffle(sm_addr, ushort(8u | gid)) + t4)}};\n"
        "    return out;\n"
        "}\n");
    skl2_buf_puts(b,
        "inline skl2_f32x4 skl2_hmma16816_bf16(uint lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c) {\n"
        "    uint ra = (lane >> 2u) << 2u, rb0 = (lane & 3u) << 3u, rb1 = rb0 + 4u;\n"
        "    skl2_f32x4 d = c;\n"
        "    for (uint t = 0u; t < 4u; ++t) {\n"
        "        uint a0 = simd_shuffle(a.v[0], ushort(ra | t)), a1 = simd_shuffle(a.v[1], ushort(ra | t));\n"
        "        uint a2 = simd_shuffle(a.v[2], ushort(ra | t)), a3 = simd_shuffle(a.v[3], ushort(ra | t));\n"
        "        uint b00 = simd_shuffle(b.v[0], ushort(rb0 | t)), b01 = simd_shuffle(b.v[1], ushort(rb0 | t));\n"
        "        uint b10 = simd_shuffle(b.v[0], ushort(rb1 | t)), b11 = simd_shuffle(b.v[1], ushort(rb1 | t));\n"
        "        float a0l = skl2_bf16_lo(a0), a0h = skl2_bf16_hi(a0), a1l = skl2_bf16_lo(a1), a1h = skl2_bf16_hi(a1);\n"
        "        float a2l = skl2_bf16_lo(a2), a2h = skl2_bf16_hi(a2), a3l = skl2_bf16_lo(a3), a3h = skl2_bf16_hi(a3);\n"
        "        float b00l = skl2_bf16_lo(b00), b00h = skl2_bf16_hi(b00), b01l = skl2_bf16_lo(b01), b01h = skl2_bf16_hi(b01);\n"
        "        float b10l = skl2_bf16_lo(b10), b10h = skl2_bf16_hi(b10), b11l = skl2_bf16_lo(b11), b11h = skl2_bf16_hi(b11);\n"
        "        d.v[0] = fma(a2h, b01h, fma(a2l, b01l, fma(a0h, b00h, fma(a0l, b00l, d.v[0]))));\n"
        "        d.v[1] = fma(a2h, b11h, fma(a2l, b11l, fma(a0h, b10h, fma(a0l, b10l, d.v[1]))));\n"
        "        d.v[2] = fma(a3h, b01h, fma(a3l, b01l, fma(a1h, b00h, fma(a1l, b00l, d.v[2]))));\n"
        "        d.v[3] = fma(a3h, b11h, fma(a3l, b11l, fma(a1h, b10h, fma(a1l, b10l, d.v[3]))));\n"
        "    }\n"
        "    return d;\n"
        "}\n"
        "inline skl2_f32x4 skl2_hmma1688_tf32(uint lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c) {\n"
        "    uint ra = (lane >> 2u) << 2u, rb0 = (lane & 3u) << 3u, rb1 = rb0 + 4u;\n"
        "    skl2_f32x4 d = c;\n"
        "    for (uint t = 0u; t < 4u; ++t) {\n"
        "        float a0 = as_type<float>(simd_shuffle(a.v[0], ushort(ra | t)) & 0xFFFFE000u);\n"
        "        float a1 = as_type<float>(simd_shuffle(a.v[1], ushort(ra | t)) & 0xFFFFE000u);\n"
        "        float a2 = as_type<float>(simd_shuffle(a.v[2], ushort(ra | t)) & 0xFFFFE000u);\n"
        "        float a3 = as_type<float>(simd_shuffle(a.v[3], ushort(ra | t)) & 0xFFFFE000u);\n"
        "        float b00 = as_type<float>(simd_shuffle(b.v[0], ushort(rb0 | t)) & 0xFFFFE000u);\n"
        "        float b01 = as_type<float>(simd_shuffle(b.v[1], ushort(rb0 | t)) & 0xFFFFE000u);\n"
        "        float b10 = as_type<float>(simd_shuffle(b.v[0], ushort(rb1 | t)) & 0xFFFFE000u);\n"
        "        float b11 = as_type<float>(simd_shuffle(b.v[1], ushort(rb1 | t)) & 0xFFFFE000u);\n"
        "        d.v[0] = fma(a2, b01, fma(a0, b00, d.v[0])); d.v[1] = fma(a2, b11, fma(a0, b10, d.v[1]));\n"
        "        d.v[2] = fma(a3, b01, fma(a1, b00, d.v[2])); d.v[3] = fma(a3, b11, fma(a1, b10, d.v[3]));\n"
        "    }\n"
        "    return d;\n"
        "}\n"
        "inline skl2_f32x4 skl2_qmma_mxf8(uint lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c, uint sa, uint sb, uint ba, uint bb, bool fp4_b) {\n"
        "    uint ra = (lane >> 2u) << 2u, rb0 = (lane & 3u) << 3u, rb1 = rb0 + 4u;\n"
        "    uint sa_b = (sa >> ((ba & 3u) << 3u)) & 0xFFu, sb_b = (sb >> ((bb & 3u) << 3u)) & 0xFFu;\n"
        "    float sca0 = skl2_ue8m0_to_f32(simd_shuffle(sa_b, ushort(ra + 2u))), sca1 = skl2_ue8m0_to_f32(simd_shuffle(sa_b, ushort(ra + 3u)));\n"
        "    float scb0 = skl2_ue8m0_to_f32(simd_shuffle(sb_b, ushort(rb0))), scb1 = skl2_ue8m0_to_f32(simd_shuffle(sb_b, ushort(rb1)));\n"
        "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "    for (uint t = 0u; t < 4u; ++t) {\n"
        "        uint a0 = simd_shuffle(a.v[0], ushort(ra | t)), a1 = simd_shuffle(a.v[1], ushort(ra | t));\n"
        "        uint a2 = simd_shuffle(a.v[2], ushort(ra | t)), a3 = simd_shuffle(a.v[3], ushort(ra | t));\n"
        "        uint b00 = simd_shuffle(b.v[0], ushort(rb0 | t)), b01 = simd_shuffle(b.v[1], ushort(rb0 | t));\n"
        "        uint b10 = simd_shuffle(b.v[0], ushort(rb1 | t)), b11 = simd_shuffle(b.v[1], ushort(rb1 | t));\n"
        "        for (uint j = 0u; j < 4u; ++j) {\n"
        "            float fa0 = skl2_e4m3_to_f32(a0), fa1 = skl2_e4m3_to_f32(a1), fa2 = skl2_e4m3_to_f32(a2), fa3 = skl2_e4m3_to_f32(a3);\n"
        "            float fb00 = fp4_b ? skl2_e2m1_nib(b00 >> 2u) : skl2_e4m3_to_f32(b00), fb01 = fp4_b ? skl2_e2m1_nib(b01 >> 2u) : skl2_e4m3_to_f32(b01);\n"
        "            float fb10 = fp4_b ? skl2_e2m1_nib(b10 >> 2u) : skl2_e4m3_to_f32(b10), fb11 = fp4_b ? skl2_e2m1_nib(b11 >> 2u) : skl2_e4m3_to_f32(b11);\n"
        "            acc0 = fma(fa2, fb01, fma(fa0, fb00, acc0)); acc1 = fma(fa2, fb11, fma(fa0, fb10, acc1));\n"
        "            acc2 = fma(fa3, fb01, fma(fa1, fb00, acc2)); acc3 = fma(fa3, fb11, fma(fa1, fb10, acc3));\n"
        "            a0 >>= 8u; a1 >>= 8u; a2 >>= 8u; a3 >>= 8u; b00 >>= 8u; b01 >>= 8u; b10 >>= 8u; b11 >>= 8u;\n"
        "        }\n"
        "    }\n"
        "    skl2_f32x4 d = {{fma(acc0, sca0 * scb0, c.v[0]), fma(acc1, sca0 * scb1, c.v[1]), fma(acc2, sca1 * scb0, c.v[2]), fma(acc3, sca1 * scb1, c.v[3])}};\n"
        "    return d;\n"
        "}\n"
        "inline skl2_f32x4 skl2_omma_mxf4(uint lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c, uint sa, uint sb, uint ba, uint bb) {\n"
        "    uint ra = (lane >> 2u) << 2u, rb0 = (lane & 3u) << 3u, rb1 = rb0 + 4u;\n"
        "    uint sa_b = (sa >> ((ba & 3u) << 3u)) & 0xFFu, sb_b = (sb >> ((bb & 3u) << 3u)) & 0xFFu;\n"
        "    float sca0 = skl2_ue8m0_to_f32(simd_shuffle(sa_b, ushort(ra + 2u))), sca1 = skl2_ue8m0_to_f32(simd_shuffle(sa_b, ushort(ra + 3u)));\n"
        "    float scb0 = skl2_ue8m0_to_f32(simd_shuffle(sb_b, ushort(rb0))), scb1 = skl2_ue8m0_to_f32(simd_shuffle(sb_b, ushort(rb1)));\n"
        "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "    for (uint t = 0u; t < 4u; ++t) {\n"
        "        uint a0 = simd_shuffle(a.v[0], ushort(ra | t)), a1 = simd_shuffle(a.v[1], ushort(ra | t));\n"
        "        uint a2 = simd_shuffle(a.v[2], ushort(ra | t)), a3 = simd_shuffle(a.v[3], ushort(ra | t));\n"
        "        uint b00 = simd_shuffle(b.v[0], ushort(rb0 | t)), b01 = simd_shuffle(b.v[1], ushort(rb0 | t));\n"
        "        uint b10 = simd_shuffle(b.v[0], ushort(rb1 | t)), b11 = simd_shuffle(b.v[1], ushort(rb1 | t));\n"
        "        for (uint j = 0u; j < 8u; ++j) {\n"
        "            float fa0 = skl2_e2m1_nib(a0), fa1 = skl2_e2m1_nib(a1), fa2 = skl2_e2m1_nib(a2), fa3 = skl2_e2m1_nib(a3);\n"
        "            float fb00 = skl2_e2m1_nib(b00), fb01 = skl2_e2m1_nib(b01), fb10 = skl2_e2m1_nib(b10), fb11 = skl2_e2m1_nib(b11);\n"
        "            acc0 = fma(fa2, fb01, fma(fa0, fb00, acc0)); acc1 = fma(fa2, fb11, fma(fa0, fb10, acc1));\n"
        "            acc2 = fma(fa3, fb01, fma(fa1, fb00, acc2)); acc3 = fma(fa3, fb11, fma(fa1, fb10, acc3));\n"
        "            a0 >>= 4u; a1 >>= 4u; a2 >>= 4u; a3 >>= 4u; b00 >>= 4u; b01 >>= 4u; b10 >>= 4u; b11 >>= 4u;\n"
        "        }\n"
        "    }\n"
        "    skl2_f32x4 d = {{fma(acc0, sca0 * scb0, c.v[0]), fma(acc1, sca0 * scb1, c.v[1]), fma(acc2, sca1 * scb0, c.v[2]), fma(acc3, sca1 * scb1, c.v[3])}};\n"
        "    return d;\n"
        "}\n");
}

static const char *msl_emit_expr(MslCtx *mc, const Skl2Expr *e, const char **out_vt);

static const char *msl_fmt_int(Skl2Arena *a, int64_t iv, uint8_t is_u64, const char **out_vt) {
    if (is_u64 || (uint64_t)iv > 0xFFFFFFFFull) {
        if (out_vt) *out_vt = "u64";
        return skl2_arena_sprintf(a, "ulong(0x%" PRIx64 "ul)", (uint64_t)iv);
    }
    if (iv < 0) {
        if (iv < -0x80000000ll) {
            if (out_vt) *out_vt = "u64";
            return skl2_arena_sprintf(a, "ulong(0x%" PRIx64 "ul)", (uint64_t)iv);
        }
        if (out_vt) *out_vt = "i32";
        return skl2_arena_sprintf(a, "int(%" PRId64 ")", iv);
    }
    if (out_vt) *out_vt = "u32";
    return skl2_arena_sprintf(a, "uint(%" PRIu32 "u)", (uint32_t)iv);
}

static const char *msl_fmt_float(Skl2Arena *a, double fv, const char **out_vt) {
    if (out_vt) *out_vt = "f32";
    if (isnan(fv)) return "NAN";
    if (isinf(fv)) return fv < 0.0 ? "(-INFINITY)" : "INFINITY";
    uint32_t bits = 0u;
    float f = (float)fv;
    memcpy(&bits, &f, sizeof(bits));
    return skl2_arena_sprintf(a, "as_type<float>(0x%08" PRIx32 "u)", bits);
}

static const char *msl_as_u64(MslCtx *mc, const Skl2Expr *e) {
    const char *vt = NULL;
    const char *c = msl_emit_expr(mc, e, &vt);
    if (strcmp(vt, "u32x2") == 0) return skl2_arena_sprintf(mc->a, "((static_cast<ulong>(%s.v[1]) << 32u) | static_cast<ulong>(%s.v[0]))", c, c);
    if (strcmp(vt, "i32") == 0) return skl2_arena_sprintf(mc->a, "static_cast<ulong>(static_cast<long>(static_cast<int>(%s)))", c);
    return skl2_arena_sprintf(mc->a, "static_cast<ulong>(%s)", c);
}

static const char *msl_call_sr_sync(MslCtx *mc, const char *name, const char **out_vt) {
    static const struct { const char *n, *code, *vt; } kMap[] = {
        {"ctaid_x", "_gid.x", "u32"}, {"ctaid_y", "_gid.y", "u32"}, {"ctaid_z", "_gid.z", "u32"},
        {"tid_x", "_tid", "u32"}, {"lane_id", "_lane", "u32"}, {"warp_id", "_wid", "u32"},
        {"ntid_x", "_ntid", "u32"}, {"ntid_y", "1u", "u32"}, {"grid_x", "_ngr.x", "u32"}, {"grid_y", "_ngr.y", "u32"},
        {"globaltimer_u64", "0ul", "u64"}, {"dyn_smem_base", "_dyn_base", "u32"},
        {"barrier", "(threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup), 0u)", "u32"},
        {"cluster_sync", "(threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup), 0u)", "u32"},
        {"warpsync", "(simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup), 0u)", "u32"},
        {"membar_sys", "(atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device), 0u)", "u32"},
        {"membar_all_sys", "(atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device), 0u)", "u32"},
        {"membar_all_gpu", "(atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device), 0u)", "u32"},
        {"membar_gpu", "(atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device), 0u)", "u32"},
        {"acqbulk", "0u", "u32"}, {"pdl_wait", "0u", "u32"}, {"preexit", "0u", "u32"}, {"pdl_release", "0u", "u32"},
        {"ldgdepbar", "0u", "u32"}, {"depbar_le", "0u", "u32"}, {"prefetch_l2", "0u", "u32"},
        {"errbar", "0u", "u32"}, {"cctl_ivall", "0u", "u32"}, {"nanosleep", "0u", "u32"}
    };
    (void)mc;
    for (size_t i = 0u; i < sizeof(kMap) / sizeof(kMap[0]); ++i) {
        if (strcmp(name, kMap[i].n) == 0) {
            *out_vt = kMap[i].vt;
            return kMap[i].code;
        }
    }
    return NULL;
}

static const char *msl_call_global_mem(MslCtx *mc, const char *name, Skl2Expr *const *args, size_t argc, const char **out_vt) {
    if (strcmp(name, "ptr_add") == 0 && argc == 3u) {
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "(%s + %s * %s)", msl_as_u64(mc, args[0]), msl_as_u64(mc, args[1]), msl_as_u64(mc, args[2]));
    }
    static const struct { const char *n, *fn, *vt; } kLoads[] = {
        {"ldg256_stream", "skl2_ldg256", "u32x8"}, {"ldg256_persist", "skl2_ldg256", "u32x8"},
        {"ldg256_default", "skl2_ldg256", "u32x8"}, {"ldg256_sys", "skl2_ldg256", "u32x8"},
        {"ldg128_stream", "skl2_ldg128", "u32x4"}, {"ldg128_persist", "skl2_ldg128", "u32x4"}, {"ldg128_sys", "skl2_ldg128", "u32x4"},
        {"ldg64_stream", "skl2_ldg64", "u32x2"}, {"ldg64_persist", "skl2_ldg64", "u32x2"},
        {"ldg64_u64", "skl2_ldg64_u64", "u64"}, {"ldg64_sys", "skl2_ldg64_u64", "u64"}, {"ldg64_gpu", "skl2_ldg64_u64", "u64"},
        {"ldg64_acq_sys", "skl2_ldg64_u64", "u64"}, {"ldg64_acq_gpu", "skl2_ldg64_u64", "u64"},
        {"ldg32_stream", "skl2_ldg32", "u32"}, {"ldg32_persist", "skl2_ldg32", "u32"},
        {"ldg32_sys", "skl2_ldg32", "u32"}, {"ldg32_acq_sys", "skl2_ldg32", "u32"},
        {"ldg16_stream", "skl2_ldg16", "u32"}, {"ldg16_persist", "skl2_ldg16", "u32"}, {"ldg16_sys", "skl2_ldg16", "u32"},
        {"ldg8_stream", "skl2_ldg8", "u32"}, {"ldg8_persist", "skl2_ldg8", "u32"}, {"ldg8_sys", "skl2_ldg8", "u32"}
    };
    for (size_t i = 0u; i < sizeof(kLoads) / sizeof(kLoads[0]); ++i) {
        if (strcmp(name, kLoads[i].n) == 0) {
            *out_vt = kLoads[i].vt;
            return skl2_arena_sprintf(mc->a, "%s(%s)", kLoads[i].fn, msl_as_u64(mc, args[0]));
        }
    }
    static const struct { const char *n; uint32_t nb; } kStores[] = {
        {"stg256", 32u}, {"stg256_sys", 32u}, {"stg128", 16u}, {"stg128_stream", 16u}, {"stg128_sys", 16u},
        {"stg64", 8u}, {"stg64_sys", 8u}, {"stg64_gpu", 8u}, {"stg64_rel_sys", 8u}, {"stg64_rel_gpu", 8u},
        {"stg32", 4u}, {"stg32_stream", 4u}, {"stg32_sys", 4u}, {"stg32_rel_sys", 4u},
        {"stg16", 2u}, {"stg16_sys", 2u}, {"stg8", 1u}, {"stg8_sys", 1u}
    };
    for (size_t i = 0u; i < sizeof(kStores) / sizeof(kStores[0]); ++i) {
        if (strcmp(name, kStores[i].n) == 0) {
            const char *ac = msl_as_u64(mc, args[0]), *vt = NULL, *vc = msl_emit_expr(mc, args[1], &vt);
            uint32_t nb = kStores[i].nb;
            *out_vt = "u32";
            if (nb == 1u) return skl2_arena_sprintf(mc->a, "(skl2_stg8(%s, uint(%s)), 0u)", ac, vc);
            if (nb == 2u) return skl2_arena_sprintf(mc->a, "(skl2_stg16(%s, uint(%s)), 0u)", ac, vc);
            if (nb == 4u) return skl2_arena_sprintf(mc->a, "(%s(%s, %s), 0u)", strcmp(vt, "f32") == 0 ? "skl2_stg32_f32" : "skl2_stg32_u32", ac, strcmp(vt, "f32") == 0 ? vc : skl2_arena_sprintf(mc->a, "uint(%s)", vc));
            if (nb == 8u) {
                if (strcmp(vt, "u32x2") == 0) return skl2_arena_sprintf(mc->a, "(skl2_stg64_u32x2(%s, %s), 0u)", ac, vc);
                if (strcmp(vt, "f32x2") == 0) return skl2_arena_sprintf(mc->a, "(skl2_stg64_f32x2(%s, %s), 0u)", ac, vc);
                return skl2_arena_sprintf(mc->a, "(skl2_stg64_u64(%s, %s), 0u)", ac, msl_as_u64(mc, args[1]));
            }
            if (nb == 16u) return skl2_arena_sprintf(mc->a, "(%s(%s, %s), 0u)", strcmp(vt, "f32x4") == 0 ? "skl2_stg128_f32x4" : "skl2_stg128_u32x4", ac, vc);
            return skl2_arena_sprintf(mc->a, "(skl2_stg256_u32x8(%s, %s), 0u)", ac, vc);
        }
    }
    if (strcmp(name, "param_u32") == 0 || strcmp(name, "param_f32") == 0 || strcmp(name, "param_u64") == 0) {
        uint32_t boff = (uint32_t)(uintptr_t)skl2_map_get(&mc->blob_offsets, args[0]->sval) - 1u;
        const char *ot = NULL, *oc = msl_emit_expr(mc, args[1], &ot);
        if (strcmp(name, "param_u32") == 0) { *out_vt = "u32"; return skl2_arena_sprintf(mc->a, "(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s)))", boff, oc); }
        if (strcmp(name, "param_f32") == 0) { *out_vt = "f32"; return skl2_arena_sprintf(mc->a, "(*reinterpret_cast<constant float *>(_pbuf + %uu + uint(%s)))", boff, oc); }
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "(ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s))) | (ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s) + 4u)) << 32u))", boff, oc, boff, oc);
    }
    return NULL;
}

static const char *msl_call_smem(MslCtx *mc, const char *name, Skl2Expr *const *args, const char **out_vt) {
    if (strcmp(name, "smem_base") == 0) {
        const MslSmemSym *sym = (const MslSmemSym *)skl2_map_get(&mc->smem, args[0]->sval);
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "uint(%uu)", sym->offset);
    }
    if (strcmp(name, "lds32") == 0 || strcmp(name, "lds64") == 0 || strcmp(name, "lds128") == 0 || strcmp(name, "cluster_lds32") == 0) {
        const MslSmemSym *sym = (const MslSmemSym *)skl2_map_get(&mc->smem, args[0]->sval);
        const char *it = NULL, *ic = msl_emit_expr(mc, args[strcmp(name, "cluster_lds32") == 0 ? 2 : 1], &it);
        const char *off = skl2_arena_sprintf(mc->a, "(%uu + uint(%s) * %uu)", sym->offset, ic, sym->elem_bytes);
        if (strcmp(name, "lds32") == 0 || strcmp(name, "cluster_lds32") == 0) {
            *out_vt = sym->vtype;
            if (strcmp(sym->vtype, "f32") == 0) return skl2_arena_sprintf(mc->a, "skl2_smem_ld32_f32(_sm, %s)", off);
            if (strcmp(sym->vtype, "i32") == 0) return skl2_arena_sprintf(mc->a, "int(skl2_smem_ld32(_sm, %s))", off);
            return skl2_arena_sprintf(mc->a, "skl2_smem_ld32(_sm, %s)", off);
        }
        if (strcmp(name, "lds64") == 0) {
            *out_vt = strcmp(sym->vtype, "u64") == 0 ? "u64" : "u32x2";
            return skl2_arena_sprintf(mc->a, "%s(_sm, %s)", strcmp(*out_vt, "u64") == 0 ? "skl2_smem_ld64_u64" : "skl2_smem_ld64", off);
        }
        *out_vt = strcmp(sym->vtype, "f32") == 0 ? "f32x4" : "u32x4";
        return skl2_arena_sprintf(mc->a, "%s(_sm, %s)", strcmp(*out_vt, "f32x4") == 0 ? "skl2_smem_ld128_f32" : "skl2_smem_ld128", off);
    }
    if (strcmp(name, "sts32") == 0 || strcmp(name, "sts64") == 0 || strcmp(name, "sts128") == 0) {
        const MslSmemSym *sym = (const MslSmemSym *)skl2_map_get(&mc->smem, args[0]->sval);
        const char *it = NULL, *vt = NULL, *ic = msl_emit_expr(mc, args[1], &it), *vc = msl_emit_expr(mc, args[2], &vt);
        const char *off = skl2_arena_sprintf(mc->a, "(%uu + uint(%s) * %uu)", sym->offset, ic, sym->elem_bytes);
        *out_vt = "u32";
        if (strcmp(name, "sts32") == 0) return skl2_arena_sprintf(mc->a, "(%s(_sm, %s, %s), 0u)", strcmp(vt, "f32") == 0 ? "skl2_smem_st32_f32" : "skl2_smem_st32_u32", off, strcmp(vt, "f32") == 0 ? vc : skl2_arena_sprintf(mc->a, "uint(%s)", vc));
        if (strcmp(name, "sts64") == 0) {
            if (strcmp(vt, "u32x2") == 0) return skl2_arena_sprintf(mc->a, "(skl2_smem_st64_u32x2(_sm, %s, %s), 0u)", off, vc);
            if (strcmp(vt, "f32x2") == 0) return skl2_arena_sprintf(mc->a, "(skl2_smem_st64_f32x2(_sm, %s, %s), 0u)", off, vc);
            return skl2_arena_sprintf(mc->a, "(skl2_smem_st64_u64(_sm, %s, %s), 0u)", off, msl_as_u64(mc, args[2]));
        }
        return skl2_arena_sprintf(mc->a, "(%s(_sm, %s, %s), 0u)", strcmp(vt, "f32x4") == 0 ? "skl2_smem_st128_f32x4" : "skl2_smem_st128_u32x4", off, vc);
    }
    if (strcmp(name, "lds8_addr") == 0 || strcmp(name, "lds32_addr") == 0 || strcmp(name, "lds128_addr") == 0) {
        const char *at = NULL, *ac = msl_emit_expr(mc, args[0], &at);
        if (strcmp(name, "lds128_addr") == 0) { *out_vt = "u32x4"; return skl2_arena_sprintf(mc->a, "skl2_smem_ld128(_sm, uint(%s))", ac); }
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "%s(_sm, uint(%s))", strcmp(name, "lds8_addr") == 0 ? "skl2_smem_ld8" : "skl2_smem_ld32", ac);
    }
    if (strcmp(name, "sts32_addr") == 0 || strcmp(name, "sts128_addr") == 0) {
        const char *at = NULL, *vt = NULL, *ac = msl_emit_expr(mc, args[0], &at), *vc = msl_emit_expr(mc, args[1], &vt);
        *out_vt = "u32";
        if (strcmp(name, "sts32_addr") == 0) return skl2_arena_sprintf(mc->a, "(%s(_sm, uint(%s), %s), 0u)", strcmp(vt, "f32") == 0 ? "skl2_smem_st32_f32" : "skl2_smem_st32_u32", ac, strcmp(vt, "f32") == 0 ? vc : skl2_arena_sprintf(mc->a, "uint(%s)", vc));
        return skl2_arena_sprintf(mc->a, "(%s(_sm, uint(%s), %s), 0u)", strcmp(vt, "f32x4") == 0 ? "skl2_smem_st128_f32x4" : "skl2_smem_st128_u32x4", ac, vc);
    }
    if (msl_has_prefix(name, "dyn_lds")) {
        const char *it = NULL, *ic = msl_emit_expr(mc, args[0], &it);
        uint32_t eb = strcmp(name, "dyn_lds32_bf32") == 0 ? 1u : 4u;
        const char *off = skl2_arena_sprintf(mc->a, "(_dyn_base + uint(%s) * %uu)", ic, eb);
        if (strcmp(name, "dyn_lds128") == 0) { *out_vt = "u32x4"; return skl2_arena_sprintf(mc->a, "skl2_smem_ld128(_sm, %s)", off); }
        if (strcmp(name, "dyn_lds128_f32") == 0) { *out_vt = "f32x4"; return skl2_arena_sprintf(mc->a, "skl2_smem_ld128_f32(_sm, %s)", off); }
        if (strcmp(name, "dyn_lds32_f32") == 0) { *out_vt = "f32"; return skl2_arena_sprintf(mc->a, "skl2_smem_ld32_f32(_sm, %s)", off); }
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "skl2_smem_ld32(_sm, %s)", off);
    }
    if (strcmp(name, "dyn_sts32") == 0 || strcmp(name, "dyn_sts128") == 0) {
        const char *it = NULL, *vt = NULL, *ic = msl_emit_expr(mc, args[0], &it), *vc = msl_emit_expr(mc, args[1], &vt);
        const char *off = skl2_arena_sprintf(mc->a, "(_dyn_base + uint(%s) * 4u)", ic);
        *out_vt = "u32";
        if (strcmp(name, "dyn_sts32") == 0) return skl2_arena_sprintf(mc->a, "(%s(_sm, %s, %s), 0u)", strcmp(vt, "f32") == 0 ? "skl2_smem_st32_f32" : "skl2_smem_st32_u32", off, strcmp(vt, "f32") == 0 ? vc : skl2_arena_sprintf(mc->a, "uint(%s)", vc));
        return skl2_arena_sprintf(mc->a, "(%s(_sm, %s, %s), 0u)", strcmp(vt, "f32x4") == 0 ? "skl2_smem_st128_f32x4" : "skl2_smem_st128_u32x4", off, vc);
    }
    return NULL;
}

static const char *msl_call_async_mma(MslCtx *mc, const char *name, Skl2Expr *const *args, size_t argc, const char **out_vt) {
    const char *t0 = NULL, *t1 = NULL, *t2 = NULL, *t3 = NULL, *t4 = NULL;
    if (strcmp(name, "ldgsts128") == 0) {
        const MslSmemSym *sym = (const MslSmemSym *)skl2_map_get(&mc->smem, args[0]->sval);
        const char *ic = msl_emit_expr(mc, args[1], &t0);
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_ldgsts128_fn(_sm, %uu + uint(%s) * %uu, %s, 1u), 0u)", sym->offset, ic, sym->elem_bytes, msl_as_u64(mc, args[2]));
    }
    if (strcmp(name, "ldgsts128_addr") == 0 || strcmp(name, "ldgsts128_z") == 0) {
        const char *sc = msl_emit_expr(mc, args[0], &t0), *pc = argc > 2u ? msl_emit_expr(mc, args[2], &t1) : "1u";
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_ldgsts128_fn(_sm, uint(%s), %s, uint(%s)), 0u)", sc, msl_as_u64(mc, args[1]), pc);
    }
    if (strcmp(name, "ldgsts32") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_ldgsts32_fn(_sm, uint(%s), %s), 0u)", msl_emit_expr(mc, args[0], &t0), msl_as_u64(mc, args[1]));
    }
    if (strcmp(name, "ldsm_x4") == 0 || strcmp(name, "ldsm_x4_t") == 0) {
        *out_vt = "u32x4";
        return skl2_arena_sprintf(mc->a, "skl2_ldsm_x4(_sm, _lane, uint(%s), %s)", msl_emit_expr(mc, args[0], &t0), strcmp(name, "ldsm_x4_t") == 0 ? "true" : "false");
    }
    if (strcmp(name, "ldsm_x2") == 0) {
        *out_vt = "u32x2";
        return skl2_arena_sprintf(mc->a, "skl2_ldsm_x2(_sm, _lane, uint(%s))", msl_emit_expr(mc, args[0], &t0));
    }
    if (strcmp(name, "mbar_init") == 0 || strcmp(name, "mbar_arrive_tx") == 0 || strcmp(name, "mbar_wait_parity") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_%s(_sm, uint(%s), uint(%s)), 0u)", name, msl_emit_expr(mc, args[0], &t0), msl_emit_expr(mc, args[1], &t1));
    }
    if (strcmp(name, "tma_load_2d") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_tma_load_2d(_sm, uint(%s), %s, uint(%s), uint(%s), uint(%s)), 0u)",
            msl_emit_expr(mc, args[0], &t0), msl_as_u64(mc, args[1]), msl_emit_expr(mc, args[2], &t2), msl_emit_expr(mc, args[3], &t3), msl_emit_expr(mc, args[4], &t4));
    }
    if (strcmp(name, "hmma16816_bf16") == 0 || strcmp(name, "hmma1688_tf32") == 0) {
        *out_vt = "f32x4";
        return skl2_arena_sprintf(mc->a, "skl2_%s(_lane, %s, %s, %s)", name, msl_emit_expr(mc, args[0], &t0), msl_emit_expr(mc, args[1], &t1), msl_emit_expr(mc, args[2], &t2));
    }
    if (strcmp(name, "qmma_mxf8_e4m3") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0 || strcmp(name, "omma_mxf4") == 0) {
        Skl2MetaVal cmv, bamv, bbmv;
        int32_t cz = skl2_try_eval_meta(mc->a, args[2], &mc->consts, &cmv) && cmv.kind == META_INT && cmv.ival == 0;
        const char *cc = cz ? "skl2_pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f)" : msl_emit_expr(mc, args[2], &t2);
        uint32_t ba = (argc > 5u && skl2_try_eval_meta(mc->a, args[5], &mc->consts, &bamv)) ? (uint32_t)bamv.ival : 0u;
        uint32_t bb = (argc > 6u && skl2_try_eval_meta(mc->a, args[6], &mc->consts, &bbmv)) ? (uint32_t)bbmv.ival : 0u;
        *out_vt = "f32x4";
        if (strcmp(name, "omma_mxf4") == 0) {
            return skl2_arena_sprintf(mc->a, "skl2_omma_mxf4(_lane, %s, %s, %s, uint(%s), uint(%s), %uu, %uu)",
                msl_emit_expr(mc, args[0], &t0), msl_emit_expr(mc, args[1], &t1), cc, msl_emit_expr(mc, args[3], &t3), msl_emit_expr(mc, args[4], &t4), ba, bb);
        }
        return skl2_arena_sprintf(mc->a, "skl2_qmma_mxf8(_lane, %s, %s, %s, uint(%s), uint(%s), %uu, %uu, %s)",
            msl_emit_expr(mc, args[0], &t0), msl_emit_expr(mc, args[1], &t1), cc, msl_emit_expr(mc, args[3], &t3), msl_emit_expr(mc, args[4], &t4),
            ba, bb, strcmp(name, "qmma_mxf8_e2m1") == 0 ? "true" : "false");
    }
    return NULL;
}

static const char *msl_call_simd_atom(MslCtx *mc, const char *name, Skl2Expr *const *args, const char **out_vt) {
    const char *t0 = NULL, *t1 = NULL;
    if (strcmp(name, "ballot") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "simd_or(bool(%s) ? (1u << _lane) : 0u)", msl_emit_expr(mc, args[0], &t0));
    }
    if (strcmp(name, "shfl_xor") == 0 || strcmp(name, "shfl_down") == 0 || strcmp(name, "shfl_up") == 0 || strcmp(name, "shfl_idx") == 0) {
        const char *vc = msl_emit_expr(mc, args[0], &t0), *ac = msl_emit_expr(mc, args[1], &t1);
        *out_vt = t0;
        const char *fn = strcmp(name, "shfl_xor") == 0 ? "simd_shuffle_xor" : (strcmp(name, "shfl_down") == 0 ? "simd_shuffle_down" : (strcmp(name, "shfl_up") == 0 ? "simd_shuffle_up" : "simd_shuffle"));
        return skl2_arena_sprintf(mc->a, "%s(%s, ushort(uint(%s) & 31u))", fn, vc, ac);
    }
    if (strcmp(name, "shfl_idx_u64") == 0 || strcmp(name, "shfl_xor_u64") == 0) {
        const char *vc = msl_as_u64(mc, args[0]), *ac = msl_emit_expr(mc, args[1], &t1);
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "skl2_shfl_u64(%s, %s)", vc, strcmp(name, "shfl_xor_u64") == 0 ? skl2_arena_sprintf(mc->a, "(_lane ^ uint(%s))", ac) : skl2_arena_sprintf(mc->a, "uint(%s)", ac));
    }
    if (strcmp(name, "warp_sum") == 0 || strcmp(name, "warp_max") == 0) {
        *out_vt = "f32";
        return skl2_arena_sprintf(mc->a, "%s(float(%s))", strcmp(name, "warp_max") == 0 ? "simd_max" : "simd_sum", msl_emit_expr(mc, args[0], &t0));
    }
    if (strcmp(name, "oct_sum") == 0 || strcmp(name, "oct_max") == 0 || strcmp(name, "quad_sum") == 0 || strcmp(name, "quad_max") == 0) {
        *out_vt = "f32";
        uint32_t mm = msl_has_prefix(name, "oct_") ? 4u : 2u;
        return skl2_arena_sprintf(mc->a, "skl2_subwarp_reduce(float(%s), %uu, %s)", msl_emit_expr(mc, args[0], &t0), mm, strstr(name, "_max") != NULL ? "true" : "false");
    }
    if (strcmp(name, "atomg_add_u32") == 0 || strcmp(name, "atomg_max_u32") == 0 || strcmp(name, "atomg_exch_u32") == 0 || strcmp(name, "atomg_add_bf16x2") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "skl2_%s(%s, uint(%s))", name, msl_as_u64(mc, args[0]), msl_emit_expr(mc, args[1], &t1));
    }
    if (strcmp(name, "atomg_add_f32") == 0) {
        *out_vt = "f32";
        return skl2_arena_sprintf(mc->a, "skl2_atomg_add_f32(%s, float(%s))", msl_as_u64(mc, args[0]), msl_emit_expr(mc, args[1], &t1));
    }
    if (strcmp(name, "redg_add_f32") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_atomg_add_f32(%s, float(%s)), 0u)", msl_as_u64(mc, args[0]), msl_emit_expr(mc, args[1], &t1));
    }
    if (strcmp(name, "redg_add_bf16x2") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_atomg_add_bf16x2(%s, uint(%s)), 0u)", msl_as_u64(mc, args[0]), msl_emit_expr(mc, args[1], &t1));
    }
    if (strcmp(name, "atomg_add_u64") == 0 || strcmp(name, "atomg_max_u64") == 0) {
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "skl2_%s(%s, %s)", name, msl_as_u64(mc, args[0]), msl_as_u64(mc, args[1]));
    }
    if (strcmp(name, "atomg_cas_u64") == 0) {
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "skl2_atomg_cas_u64(%s, %s, %s)", msl_as_u64(mc, args[0]), msl_as_u64(mc, args[1]), msl_as_u64(mc, args[2]));
    }
    return NULL;
}

static const char *msl_call_alu(MslCtx *mc, const char *name, Skl2Expr *const *args, size_t argc, const char **out_vt) {
    const char *t0 = NULL, *t1 = NULL, *t2 = NULL;
    static const struct { const char *n, *tpl, *vt; int32_t arg_f; } kUn[] = {
        {"fabsf", "fabs(float(%s))", "f32", 1}, {"rcp", "skl2_rcp(float(%s))", "f32", 1},
        {"rsqrt", "skl2_rsqrt(float(%s))", "f32", 1}, {"exp2_ftz", "skl2_exp2_ftz(float(%s))", "f32", 1},
        {"lg2_ftz", "skl2_lg2_ftz(float(%s))", "f32", 1}, {"sin_ftz", "skl2_sin_ftz(float(%s))", "f32", 1},
        {"cos_ftz", "skl2_cos_ftz(float(%s))", "f32", 1}, {"expf_fast", "skl2_expf_fast(float(%s))", "f32", 1},
        {"silu", "skl2_silu(float(%s))", "f32", 1}, {"u32_to_f32", "float(uint(%s))", "f32", 0},
        {"i32_to_f32", "float(int(%s))", "f32", 0}, {"u32_as_f32", "as_type<float>(uint(%s))", "f32", 0},
        {"f32_as_u32", "as_type<uint>(float(%s))", "u32", 1}, {"bf16_lo", "skl2_bf16_lo(uint(%s))", "f32", 0},
        {"bf16_to_f32", "skl2_bf16_lo(uint(%s))", "f32", 0}, {"bf16_hi", "skl2_bf16_hi(uint(%s))", "f32", 0},
        {"f32_to_bf16", "skl2_f32_to_bf16(float(%s))", "u32", 1}, {"cvt_f32x4_e2m1x4", "skl2_cvt_f32x4_e2m1x4(%s)", "u32", 0},
        {"lo_u32x2", "skl2_lo_u32x2(%s)", "u32x2", 0}, {"hi_u32x2", "skl2_hi_u32x2(%s)", "u32x2", 0},
        {"u32_to_u64", "static_cast<ulong>(static_cast<uint>(%s))", "u64", 0}, {"i32_to_u64", "static_cast<ulong>(static_cast<long>(static_cast<int>(%s)))", "u64", 0},
        {"e4m3_to_f32", "skl2_e4m3_to_f32(uint(%s))", "f32", 0}, {"ue4m3_to_f32", "skl2_ue4m3_to_f32(uint(%s))", "f32", 0},
        {"ue8m0_to_f32", "skl2_ue8m0_to_f32(uint(%s))", "f32", 0}, {"pow2_ceil_e8m0_bits", "skl2_pow2_ceil_e8m0_bits(float(%s))", "u32", 1},
        {"cvt_e2m1x2_f32x2", "skl2_cvt_e2m1x2_f32x2(uint(%s))", "f32x2", 0},
        {"cvt_e4m3x4_f32x4", "skl2_cvt_e4m3x4_f32x4(uint(%s))", "f32x4", 0},
        {"cvt_e4m3x4_bf16x4", "skl2_cvt_e4m3x4_bf16x4(uint(%s))", "u32x2", 0},
        {"const_p2", "skl2_const_p2(uint(%s))", "u32", 0}, {"popc", "uint(popcount(uint(%s)))", "u32", 0},
        {"brev", "uint(reverse_bits(uint(%s)))", "u32", 0}, {"ctz", "uint(ctz(uint(%s)))", "u32", 0},
        {"bswap32", "skl2_bswap32(uint(%s))", "u32", 0}
    };
    if (argc == 1u) {
        if (strcmp(name, "u64_lo") == 0) { *out_vt = "u32"; return skl2_arena_sprintf(mc->a, "static_cast<uint>((%s) & 0xFFFFFFFFul)", msl_as_u64(mc, args[0])); }
        if (strcmp(name, "u64_hi") == 0) { *out_vt = "u32"; return skl2_arena_sprintf(mc->a, "static_cast<uint>((%s) >> 32u)", msl_as_u64(mc, args[0])); }
        if (strcmp(name, "bswap64") == 0) { *out_vt = "u64"; return skl2_arena_sprintf(mc->a, "skl2_bswap64(%s)", msl_as_u64(mc, args[0])); }
        for (size_t i = 0u; i < sizeof(kUn) / sizeof(kUn[0]); ++i) {
            if (strcmp(name, kUn[i].n) == 0) {
                *out_vt = kUn[i].vt;
                return skl2_arena_sprintf(mc->a, kUn[i].tpl, msl_emit_expr(mc, args[0], &t0));
            }
        }
    }
    static const struct { const char *n, *tpl, *vt; } kBin[] = {
        {"maxf", "skl2_maxf(float(%s), float(%s))", "f32"}, {"minf", "skl2_minf(float(%s), float(%s))", "f32"},
        {"min_u32", "min(uint(%s), uint(%s))", "u32"}, {"max_u32", "max(uint(%s), uint(%s))", "u32"},
        {"min_i32", "min(int(%s), int(%s))", "i32"}, {"max_i32", "max(int(%s), int(%s))", "i32"},
        {"fmul_rz", "skl2_fmul_rz(float(%s), float(%s))", "f32"},
        {"pack_bf16x2", "skl2_pack_bf16x2(float(%s), float(%s))", "u32"},
        {"cvt_f32x2_e4m3x2", "skl2_cvt_f32x2_e4m3x2(float(%s), float(%s))", "u32"},
        {"cvt_f32x2_e2m1x2", "skl2_cvt_f32x2_e2m1x2(float(%s), float(%s))", "u32"},
        {"pack_u16x2", "skl2_pack_u16x2(uint(%s), uint(%s))", "u32"},
        {"u64_pack", "(ulong(uint(%s)) | (ulong(uint(%s)) << 32u))", "u64"},
        {"mul_wide_u32", "(ulong(uint(%s)) * ulong(uint(%s)))", "u64"},
        {"cvt_e2m1x4_f32x4", "skl2_cvt_e2m1x4_f32x4(uint(%s), uint(%s))", "f32x4"},
        {"cvt_e4m3x2_bf16x2", "skl2_cvt_e4m3x2_bf16x2(uint(%s), uint(%s))", "u32"},
        {"hmul2_bf16", "skl2_hmul2_bf16(uint(%s), uint(%s))", "u32"},
        {"pack_u32x2", "skl2_pack_u32x2(uint(%s), uint(%s))", "u32x2"}
    };
    if (argc == 2u) {
        for (size_t i = 0u; i < sizeof(kBin) / sizeof(kBin[0]); ++i) {
            if (strcmp(name, kBin[i].n) == 0) {
                *out_vt = kBin[i].vt;
                return skl2_arena_sprintf(mc->a, kBin[i].tpl, msl_emit_expr(mc, args[0], &t0), msl_emit_expr(mc, args[1], &t1));
            }
        }
    }
    if (strcmp(name, "fma") == 0 && argc == 3u) {
        *out_vt = "f32";
        return skl2_arena_sprintf(mc->a, "fma(float(%s), float(%s), float(%s))", msl_emit_expr(mc, args[0], &t0), msl_emit_expr(mc, args[1], &t1), msl_emit_expr(mc, args[2], &t2));
    }
    if (strcmp(name, "prmt_i") == 0 && argc == 3u) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "skl2_prmt_i(uint(%s), uint(%s), uint(%s))", msl_emit_expr(mc, args[0], &t0), msl_emit_expr(mc, args[1], &t1), msl_emit_expr(mc, args[2], &t2));
    }
    if (strcmp(name, "pack_u32x4") == 0 || strcmp(name, "pack_f32x4") == 0 || strcmp(name, "pack_u32x8") == 0) {
        const char *vt = name + 5, *cast = strcmp(vt, "f32x4") == 0 ? "float" : "uint";
        Skl2Buf sb;
        skl2_buf_init(&sb);
        skl2_buf_printf(&sb, "skl2_%s(", name);
        for (size_t i = 0u; i < argc; ++i) {
            if (i > 0u) skl2_buf_puts(&sb, ", ");
            skl2_buf_printf(&sb, "%s(%s)", cast, msl_emit_expr(mc, args[i], &t0));
        }
        skl2_buf_push_u8(&sb, ')');
        char *res = skl2_arena_strndup(mc->a, (const char *)sb.data, sb.len);
        skl2_buf_free(&sb);
        *out_vt = vt;
        return res;
    }
    return NULL;
}

static const char *msl_emit_call(MslCtx *mc, const char *name, Skl2Expr *const *args, size_t argc, const char **out_vt) {
    const char *r = msl_call_sr_sync(mc, name, out_vt);
    if (r != NULL) return r;
    if ((r = msl_call_global_mem(mc, name, args, argc, out_vt)) != NULL) return r;
    if ((r = msl_call_smem(mc, name, args, out_vt)) != NULL) return r;
    if ((r = msl_call_async_mma(mc, name, args, argc, out_vt)) != NULL) return r;
    if ((r = msl_call_simd_atom(mc, name, args, out_vt)) != NULL) return r;
    if ((r = msl_call_alu(mc, name, args, argc, out_vt)) != NULL) return r;
    skl2_fail(mc->err, "E_INTRINSIC", mc->kdef->file, mc->cur_line, "unsupported Metal intrinsic '%s'", name);
    return "0u";
}

static const char *msl_emit_bin(MslCtx *mc, const Skl2Expr *e, const char **out_vt) {
    const char *lt = NULL, *rt = NULL;
    const char *lc = msl_emit_expr(mc, e->a, &lt), *rc = msl_emit_expr(mc, e->b, &rt), *op = e->op;
    int32_t is_cmp = strcmp(op, "<") == 0 || strcmp(op, "<=") == 0 || strcmp(op, ">") == 0 ||
                 strcmp(op, ">=") == 0 || strcmp(op, "==") == 0 || strcmp(op, "!=") == 0;
    if (is_cmp) {
        *out_vt = "u32";
        const char *ct = (strcmp(lt, "f32") == 0 || strcmp(rt, "f32") == 0) ? "float"
                       : ((strcmp(lt, "u64") == 0 || strcmp(rt, "u64") == 0) ? "ulong"
                       : ((strcmp(lt, "i32") == 0 || strcmp(rt, "i32") == 0) ? "int" : "uint"));
        if (strcmp(ct, "ulong") == 0) { lc = msl_as_u64(mc, e->a); rc = msl_as_u64(mc, e->b); }
        return skl2_arena_sprintf(mc->a, "static_cast<uint>((%s(%s) %s %s(%s)) ? 1u : 0u)", ct, lc, op, ct, rc);
    }
    if (strcmp(op, "&&") == 0 || strcmp(op, "||") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "static_cast<uint>((bool(%s) %s bool(%s)) ? 1u : 0u)", lc, op, rc);
    }
    if (strcmp(lt, "f32") == 0 || strcmp(rt, "f32") == 0) {
        *out_vt = "f32";
        if (strcmp(op, "/") == 0) return skl2_arena_sprintf(mc->a, "(float(%s) * skl2_rcp(float(%s)))", lc, rc);
        return skl2_arena_sprintf(mc->a, "float(float(%s) %s float(%s))", lc, op, rc);
    }
    if (strcmp(lt, "u64") == 0 || (strcmp(op, "<<") != 0 && strcmp(op, ">>") != 0 && strcmp(rt, "u64") == 0)) {
        *out_vt = "u64";
        const char *lu = msl_as_u64(mc, e->a);
        if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) return skl2_arena_sprintf(mc->a, "ulong(%s %s uint(%s))", lu, op, rc);
        return skl2_arena_sprintf(mc->a, "ulong(%s %s %s)", lu, op, msl_as_u64(mc, e->b));
    }
    if (strcmp(op, ">>") == 0 && strcmp(lt, "i32") == 0) {
        *out_vt = "i32";
        return skl2_arena_sprintf(mc->a, "int(int(%s) >> uint(%s))", lc, rc);
    }
    if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) {
        *out_vt = strcmp(lt, "i32") == 0 ? "i32" : "u32";
        return skl2_arena_sprintf(mc->a, "%s(uint(%s) %s uint(%s))", msl_type_name(*out_vt), lc, op, rc);
    }
    *out_vt = (strcmp(lt, "i32") == 0 || strcmp(rt, "i32") == 0) ? "i32" : "u32";
    if (strcmp(*out_vt, "i32") == 0 && (strcmp(op, "/") == 0 || strcmp(op, "%") == 0))
        return skl2_arena_sprintf(mc->a, "int(int(%s) %s int(%s))", lc, op, rc);
    return skl2_arena_sprintf(mc->a, "%s(uint(%s) %s uint(%s))", msl_type_name(*out_vt), lc, op, rc);
}

static const char *msl_emit_expr(MslCtx *mc, const Skl2Expr *e, const char **out_vt) {
    Skl2MetaVal mv;
    if (e->kind == EXPR_INT) return msl_fmt_int(mc->a, e->ival, e->is_u64, out_vt);
    if (e->kind == EXPR_FLOAT) return msl_fmt_float(mc->a, e->fval, out_vt);
    if (e->kind == EXPR_IDENT) {
        const MslVar *v = msl_lookup(mc, e->sval);
        if (v != NULL) { *out_vt = v->vtype; return v->cname; }
        const char *pt = (const char *)skl2_map_get(&mc->param_types, e->sval);
        if (pt != NULL) { *out_vt = pt; return skl2_arena_sprintf(mc->a, "p_%s", e->sval); }
        if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv)) {
            return mv.kind == META_FLOAT ? msl_fmt_float(mc->a, mv.fval, out_vt) : msl_fmt_int(mc->a, mv.ival, mv.is_u64, out_vt);
        }
    }
    if (e->kind == EXPR_FIELD || e->kind == EXPR_INDEX) {
        const char *bt = NULL, *bc = msl_emit_expr(mc, e->a, &bt);
        const char *ic = e->kind == EXPR_FIELD ? skl2_arena_sprintf(mc->a, "%du", msl_field_idx(e->sval))
                                               : skl2_arena_sprintf(mc->a, "uint(%s)", msl_emit_expr(mc, e->b, &mv.sval));
        if (strcmp(bt, "u64") == 0) { *out_vt = "u32"; return skl2_arena_sprintf(mc->a, "skl2_u64_get_lane(%s, %s)", bc, ic); }
        *out_vt = msl_vec_lane_type(bt);
        return skl2_arena_sprintf(mc->a, "(%s.v[%s])", bc, ic);
    }
    if (e->kind == EXPR_UN) {
        const char *vt = NULL, *vc = msl_emit_expr(mc, e->a, &vt);
        if (strcmp(e->op, "!") == 0) { *out_vt = "u32"; return skl2_arena_sprintf(mc->a, "uint(bool(%s) ? 0u : 1u)", vc); }
        *out_vt = vt;
        if (strcmp(e->op, "~") == 0) return skl2_arena_sprintf(mc->a, "(~(%s))", vc);
        if (strcmp(vt, "f32") == 0) return skl2_arena_sprintf(mc->a, "(-float(%s))", vc);
        if (strcmp(vt, "u64") == 0) return skl2_arena_sprintf(mc->a, "ulong(0ul - ulong(%s))", vc);
        return skl2_arena_sprintf(mc->a, "%s(0u - uint(%s))", msl_type_name(vt), vc);
    }
    if (e->kind == EXPR_TERNARY) {
        if (skl2_try_eval_meta(mc->a, e->a, &mc->consts, &mv)) return msl_emit_expr(mc, skl2_meta_truthy(&mv) ? e->b : e->c, out_vt);
        const char *ct = NULL, *tt = NULL, *ft = NULL;
        const char *cc = msl_emit_expr(mc, e->a, &ct), *tc = msl_emit_expr(mc, e->b, &tt), *fc = msl_emit_expr(mc, e->c, &ft);
        if (strcmp(tt, "u64") == 0 || strcmp(ft, "u64") == 0) {
            *out_vt = "u64";
            return skl2_arena_sprintf(mc->a, "(bool(%s) ? %s : %s)", cc, msl_as_u64(mc, e->b), msl_as_u64(mc, e->c));
        }
        *out_vt = strcmp(tt, ft) == 0 ? tt : ((strcmp(tt, "f32") == 0 || strcmp(ft, "f32") == 0) ? "f32" : ((strcmp(tt, "i32") == 0 || strcmp(ft, "i32") == 0) ? "i32" : tt));
        const char *mt = msl_type_name(*out_vt);
        return skl2_arena_sprintf(mc->a, "(bool(%s) ? %s(%s) : %s(%s))", cc, mt, tc, mt, fc);
    }
    if (e->kind == EXPR_BIN) return msl_emit_bin(mc, e, out_vt);
    if (e->kind == EXPR_CALL) return msl_emit_call(mc, e->sval, e->args, e->arg_count, out_vt);
    *out_vt = "u32";
    return "0u";
}

static const char *msl_cast_to(MslCtx *mc, const Skl2Expr *rhs, const char *dst_vt) {
    if (strcmp(dst_vt, "u64") == 0) return msl_as_u64(mc, rhs);
    const char *rvt = NULL, *rc = msl_emit_expr(mc, rhs, &rvt);
    if (strcmp(dst_vt, rvt) == 0) return rc;
    if (strcmp(dst_vt, "u32x4") == 0 && strcmp(rvt, "f32x4") == 0) return skl2_arena_sprintf(mc->a, "skl2_as_u32x4(%s)", rc);
    if (strcmp(dst_vt, "f32x4") == 0 && strcmp(rvt, "u32x4") == 0) return skl2_arena_sprintf(mc->a, "skl2_as_f32x4(%s)", rc);
    if (strcmp(dst_vt, "u32x2") == 0 && strcmp(rvt, "f32x2") == 0) return skl2_arena_sprintf(mc->a, "skl2_as_u32x2(%s)", rc);
    if (strcmp(dst_vt, "f32x2") == 0 && strcmp(rvt, "u32x2") == 0) return skl2_arena_sprintf(mc->a, "skl2_as_f32x2(%s)", rc);
    return skl2_arena_sprintf(mc->a, "static_cast<%s>(%s)", msl_type_name(dst_vt), rc);
}

static void msl_emit_assign(MslCtx *mc, const Skl2Stmt *st, const char *ind) {
    const char *op = st->op;
    if (st->e1->kind == EXPR_FIELD || st->e1->kind == EXPR_INDEX) {
        const char *bt = NULL, *bc = msl_emit_expr(mc, st->e1->a, &bt);
        if (strcmp(bt, "u64") == 0) {
            const char *it = NULL, *rt = NULL;
            const char *ic = st->e1->kind == EXPR_FIELD ? skl2_arena_sprintf(mc->a, "%du", msl_field_idx(st->e1->sval))
                                                        : skl2_arena_sprintf(mc->a, "uint(%s)", msl_emit_expr(mc, st->e1->b, &it));
            const char *rc = msl_emit_expr(mc, st->e2, &rt);
            if (strcmp(op, "=") == 0) {
                skl2_buf_printf(mc->out, "%sskl2_u64_set_lane(%s, %s, uint(%s));\n", ind, bc, ic, rc);
            } else {
                char bop[4] = {0};
                memcpy(bop, op, strlen(op) - 1u);
                skl2_buf_printf(mc->out, "%sskl2_u64_set_lane(%s, %s, uint(skl2_u64_get_lane(%s, %s) %s uint(%s)));\n", ind, bc, ic, bc, ic, bop, rc);
            }
            return;
        }
    }
    const char *lt = NULL, *lc = msl_emit_expr(mc, st->e1, &lt);
    if (strcmp(op, "=") == 0) {
        skl2_buf_printf(mc->out, "%s%s = %s;\n", ind, lc, msl_cast_to(mc, st->e2, lt));
        return;
    }
    char bop[4] = {0};
    memcpy(bop, op, strlen(op) - 1u);
    Skl2Expr bin_e;
    memset(&bin_e, 0, sizeof(bin_e));
    bin_e.kind = EXPR_BIN;
    bin_e.op = bop;
    bin_e.a = st->e1;
    bin_e.b = st->e2;
    skl2_buf_printf(mc->out, "%s%s = %s;\n", ind, lc, msl_cast_to(mc, &bin_e, lt));
}

static void msl_emit_stmts(MslCtx *mc, const Skl2StmtList *stmts, const char *ind) {
    char sub[128];
    snprintf(sub, sizeof(sub), "%s    ", ind);
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        mc->cur_line = st->line;
        if (st->kind == STMT_SHARED) continue;
        if (st->kind == STMT_DECL) {
            const char *cn = msl_bind(mc, st->name, st->vtype), *mt = msl_type_name(st->vtype);
            if (st->e1 == NULL) skl2_buf_printf(mc->out, "%s%s %s = {};\n", ind, mt, cn);
            else skl2_buf_printf(mc->out, "%s%s %s = %s;\n", ind, mt, cn, msl_cast_to(mc, st->e1, st->vtype));
        } else if (st->kind == STMT_ASSIGN) {
            msl_emit_assign(mc, st, ind);
        } else if (st->kind == STMT_EXPR) {
            const char *vt = NULL;
            skl2_buf_printf(mc->out, "%s(void)(%s);\n", ind, msl_emit_expr(mc, st->e1, &vt));
        } else if (st->kind == STMT_RETURN) {
            skl2_buf_printf(mc->out, "%sreturn;\n", ind);
        } else if (st->kind == STMT_BREAK) {
            skl2_buf_printf(mc->out, "%sbreak;\n", ind);
        } else if (st->kind == STMT_IF) {
            Skl2MetaVal cv;
            if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv)) {
                const Skl2StmtList *br = skl2_meta_truthy(&cv) ? &st->body : &st->else_body;
                if (br->len > 0u) {
                    skl2_buf_printf(mc->out, "%s{\n", ind);
                    msl_push_scope(mc);
                    msl_emit_stmts(mc, br, sub);
                    msl_pop_scope(mc);
                    skl2_buf_printf(mc->out, "%s}\n", ind);
                }
            } else {
                const char *ct = NULL;
                skl2_buf_printf(mc->out, "%sif (bool(%s)) {\n", ind, msl_emit_expr(mc, st->e1, &ct));
                msl_push_scope(mc);
                msl_emit_stmts(mc, &st->body, sub);
                msl_pop_scope(mc);
                if (st->else_body.len > 0u) {
                    skl2_buf_printf(mc->out, "%s} else {\n", ind);
                    msl_push_scope(mc);
                    msl_emit_stmts(mc, &st->else_body, sub);
                    msl_pop_scope(mc);
                }
                skl2_buf_printf(mc->out, "%s}\n", ind);
            }
        } else if (st->kind == STMT_WHILE) {
            const char *ct = NULL;
            skl2_buf_printf(mc->out, "%swhile (bool(%s)) {\n", ind, msl_emit_expr(mc, st->e1, &ct));
            msl_push_scope(mc);
            msl_emit_stmts(mc, &st->body, sub);
            msl_pop_scope(mc);
            skl2_buf_printf(mc->out, "%s}\n", ind);
        } else if (st->kind == STMT_UNROLL) {
            Skl2MetaVal sv, ev, ivm;
            (void)skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &sv);
            (void)skl2_try_eval_meta(mc->a, st->e2, &mc->consts, &ev);
            int32_t had = skl2_map_has(&mc->consts, st->name);
            void *old = skl2_map_get(&mc->consts, st->name);
            memset(&ivm, 0, sizeof(ivm));
            ivm.kind = META_INT;
            for (int64_t iv = sv.ival; iv < ev.ival; ++iv) {
                ivm.ival = iv;
                skl2_map_set(&mc->consts, st->name, &ivm);
                skl2_buf_printf(mc->out, "%s{\n", ind);
                msl_push_scope(mc);
                msl_emit_stmts(mc, &st->body, sub);
                msl_pop_scope(mc);
                skl2_buf_printf(mc->out, "%s}\n", ind);
            }
            if (had) skl2_map_set(&mc->consts, st->name, old);
            else skl2_map_del(&mc->consts, st->name);
        } else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
            char sub2[136];
            snprintf(sub2, sizeof(sub2), "%s    ", sub);
            skl2_buf_printf(mc->out, "%s{\n", ind);
            msl_push_scope(mc);
            const char *cn = msl_bind(mc, st->name, st->vtype), *ct = NULL;
            skl2_buf_printf(mc->out, "%s%s %s = %s;\n", sub, msl_type_name(st->vtype), cn, msl_cast_to(mc, st->e1, st->vtype));
            skl2_buf_printf(mc->out, "%swhile (bool(%s)) {\n", sub, msl_emit_expr(mc, st->e2, &ct));
            msl_push_scope(mc);
            msl_emit_stmts(mc, &st->body, sub2);
            msl_pop_scope(mc);
            msl_emit_assign(mc, st->step, sub2);
            skl2_buf_printf(mc->out, "%s}\n%s}\n", sub, ind);
            msl_pop_scope(mc);
        }
    }
}

static void msl_emit_param_load(Skl2Buf *b, const Skl2LoweredParam *lp, const Skl2ParamMeta *pm) {
    if (lp->is_blob) return;
    const char *vt = lp->is_ptr ? "u64" : lp->type;
    const char *mt = msl_type_name(vt);
    uint32_t off = pm->offset;
    if (strcmp(vt, "u8") == 0) {
        skl2_buf_printf(b, "    uint p_%s = uint(*reinterpret_cast<constant uchar *>(_pbuf + %uu)); (void)p_%s;\n", lp->name, off, lp->name);
    } else if (strcmp(vt, "u16") == 0) {
        skl2_buf_printf(b, "    uint p_%s = uint(*reinterpret_cast<constant ushort *>(_pbuf + %uu)); (void)p_%s;\n", lp->name, off, lp->name);
    } else if (strcmp(vt, "u64") == 0) {
        skl2_buf_printf(b, "    ulong p_%s = ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu)) | (ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu)) << 32u); (void)p_%s;\n",
                        lp->name, off, off + 4u, lp->name);
    } else if (strcmp(vt, "u32") == 0 || strcmp(vt, "i32") == 0 || strcmp(vt, "f32") == 0) {
        skl2_buf_printf(b, "    %s p_%s = *reinterpret_cast<constant %s *>(_pbuf + %uu); (void)p_%s;\n", mt, lp->name, mt, off, lp->name);
    } else {
        uint32_t lanes = msl_elem_bytes(vt) / 4u;
        const char *lt = msl_has_prefix(vt, "f32") ? "float" : "uint";
        skl2_buf_printf(b, "    %s p_%s = {{", mt, lp->name);
        for (uint32_t j = 0u; j < lanes; ++j) {
            if (j > 0u) skl2_buf_puts(b, ", ");
            skl2_buf_printf(b, "*reinterpret_cast<constant %s *>(_pbuf + %uu)", lt, off + j * 4u);
        }
        skl2_buf_printf(b, "}}; (void)p_%s;\n", lp->name);
    }
}

static void msl_emit_kernel(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog, const Skl2LoweredKernel *kdef, const Skl2KernelImage *img, Skl2Buf *out) {
    MslCtx mc;
    memset(&mc, 0, sizeof(mc));
    mc.a = a;
    mc.err = err;
    mc.kdef = kdef;
    mc.img = img;
    mc.out = out;
    mc.smem_bytes = kdef->has_cluster ? 0x400u : 0u;
    skl2_map_init(&mc.consts);
    for (size_t i = 0u; i < prog->consts.len; ++i) {
        const char *ck = prog->consts.order[i];
        skl2_map_set(&mc.consts, ck, skl2_map_get(&prog->consts, ck));
    }
    skl2_map_init(&mc.smem);
    skl2_map_init(&mc.param_types);
    skl2_map_init(&mc.blob_offsets);
    for (size_t p = 0u; p < kdef->param_count; ++p) {
        if (kdef->params[p].is_blob) skl2_map_set(&mc.blob_offsets, kdef->params[p].name, (void *)(uintptr_t)(img->params[p].offset + 1u));
        else skl2_map_set(&mc.param_types, kdef->params[p].name, (void *)(kdef->params[p].is_ptr ? "u64" : kdef->params[p].type));
    }
    msl_collect_stmts(&mc, &kdef->body);
    mc.dyn_base = (mc.smem_bytes + 15u) & ~15u;
    int32_t use_spill = mc.dyn_base > 24576u;
    char sn[65];
    sklc_nvrm_short_name(kdef->name, sn);
    if (img->max_threads > 0u) skl2_buf_printf(out, "[[max_total_threads_per_threadgroup(%u)]]\n", img->max_threads);
    skl2_buf_printf(out, "kernel void %s(", sn);
    int32_t need_comma = 0;
    if (kdef->param_count > 0u) {
        skl2_buf_puts(out, "constant uchar *_pbuf [[buffer(0)]]");
        need_comma = 1;
    }
    if (use_spill) {
        if (need_comma) skl2_buf_puts(out, ", ");
        skl2_buf_puts(out, "device uchar *_smem_spill [[buffer(1)]]");
        need_comma = 1;
    }
    if (mc.uses_dyn_smem) {
        if (need_comma) skl2_buf_puts(out, ", ");
        skl2_buf_puts(out, "threadgroup uchar *_smem_d [[threadgroup(0)]]");
        need_comma = 1;
    }
    if (need_comma) skl2_buf_puts(out, ", ");
    skl2_buf_puts(out, "uint3 _gid [[threadgroup_position_in_grid]], uint3 _ngr [[threadgroups_per_grid]], "
        "uint _tid [[thread_index_in_threadgroup]], uint3 _ntid3 [[threads_per_threadgroup]], "
        "uint _lane [[thread_index_in_simdgroup]], uint _wid [[simdgroup_index_in_threadgroup]]) {\n"
        "    const uint _ntid = _ntid3.x; (void)_gid; (void)_ngr; (void)_tid; (void)_ntid; (void)_lane; (void)_wid;\n");
    if (!mc.uses_dyn_smem) skl2_buf_puts(out, "    threadgroup uchar *_smem_d = nullptr;\n");
    if (use_spill) {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = nullptr;\n");
        skl2_buf_printf(out, "    device uchar *_smem_ovf = _smem_spill + ulong((_gid.z * _ngr.y + _gid.y) * _ngr.x + _gid.x) * %uu;\n", mc.dyn_base);
    } else if (mc.uses_smem || mc.dyn_base > 0u) {
        uint32_t nvec = mc.dyn_base > 0u ? (mc.dyn_base / 16u) : 1u;
        skl2_buf_printf(out, "    threadgroup uint4 _smem_sv[%uu];\n", nvec);
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = reinterpret_cast<threadgroup uchar *>(_smem_sv);\n");
        skl2_buf_puts(out, "    device uchar *_smem_ovf = nullptr;\n");
    } else {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = nullptr;\n");
        skl2_buf_puts(out, "    device uchar *_smem_ovf = nullptr;\n");
    }
    skl2_buf_printf(out, "    const uint _dyn_base = %uu; skl2_sm_ctx _sm = {_smem_s, _smem_d, _smem_ovf, _dyn_base}; (void)_sm;\n", mc.dyn_base);
    if (kdef->param_count > 0u) skl2_buf_puts(out, "    (void)_pbuf;\n");
    for (size_t p = 0u; p < kdef->param_count; ++p) msl_emit_param_load(out, &kdef->params[p], &img->params[p]);
    msl_push_scope(&mc);
    msl_emit_stmts(&mc, &kdef->body, "    ");
    msl_pop_scope(&mc);
    skl2_buf_puts(out, "}\n");
    skl2_map_free(&mc.blob_offsets);
    skl2_map_free(&mc.param_types);
    skl2_map_free(&mc.smem);
    skl2_map_free(&mc.consts);
}

Skl2KernelImage **sklc_compile_metal_program(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog, Skl2Buf *out_msl, size_t *out_count) {
    Skl2KernelImage **images = sklc_compile_program(a, err, prog, 0, out_count);
    msl_emit_preamble(out_msl);
    for (size_t i = 0u; i < prog->kernel_count; ++i) {
        msl_emit_kernel(a, err, prog, prog->kernels[i], images[i], out_msl);
    }
    return images;
}
