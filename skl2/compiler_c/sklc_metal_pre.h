static int32_t msl_is_smem_call(sk_cstr n) {
    static sk_ch *const kExact[] = {
        "smem_base", "tma_load_2d", "cluster_lds32"
    };
    static sk_ch *const kPfx[] = {
        "lds", "sts", "ldgsts", "ldsm_", "mbar_"
    };
    for (size_t i = 0u; i < ARRAY_LEN(kExact); ++i) {
        if (skl2_streq(n, kExact[i]))
            return 1;
    }
    for (size_t i = 0u; i < ARRAY_LEN(kPfx); ++i) {
        if (msl_has_prefix(n, kPfx[i]))
            return 1;
    }
    return 0;
}

static void msl_scan_expr(sk_cexp e, sk_vp raw) {
    MslCtx *mc = (MslCtx *)raw;
    if (!e || e->kind != EXPR_CALL)
        return;
    if (msl_has_prefix(e->sval, "dyn_")) {
        mc->uses_dyn_smem = 1;
        mc->uses_smem = 1;
    } else if (msl_is_smem_call(e->sval)) {
        mc->uses_smem = 1;
    }
    if (skl2_pipe_has("|hmma16816_bf16|qmma_mxf8_e4m3|qmma_mxf8_e2m1|omma_mxf4|", e->sval))
        mc->uses_mma = 1;
}

static void msl_collect_stmts(MslCtx *, sk_cslp );

static void msl_collect_shared(MslCtx *mc, sk_cstp st) {
    Skl2MetaVal mv;
    SK_ZERO(mv);
    skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &mv);
    uint32_t eb = msl_elem_bytes(st->vtype), al = eb > 4u ? eb : 4u;
    mc->smem_bytes = (mc->smem_bytes + al - 1u) / al * al;
    MslSmemSym *sym = ARENA_NEW(mc->a, MslSmemSym);
    sym->vtype = st->vtype;
    sym->elem_bytes = eb;
    sym->count = (uint32_t)mv.ival;
    sym->offset = mc->smem_bytes;
    SK_MS(mc->smem, st->name, sym);
    mc->smem_bytes += sym->count * eb;
    mc->uses_smem = 1;
}

static void msl_collect_unroll(MslCtx *mc, sk_cstp st) {
    Skl2MetaVal sv, ev, ivm;
    if (!skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &sv) ||
        !skl2_try_eval_meta(mc->a, st->e2, &mc->consts, &ev)) {
        return;
    }
    int32_t had = SK_MH(mc->consts, st->name);
    sk_vp old = SK_MG(mc->consts, st->name);
    SK_ZERO(ivm);
    ivm.kind = META_INT;
    for (int64_t iv = sv.ival; iv < ev.ival; ++iv) {
        ivm.ival = iv;
        SK_MS(mc->consts, st->name, &ivm);
        msl_collect_stmts(mc, &st->body);
    }
    if (had)
        SK_MS(mc->consts, st->name, old); else {
        skl2_map_del(&mc->consts, st->name);
    }
}

static void msl_collect_stmts(MslCtx *mc, sk_cslp stmts) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        sk_cstp st = stmts->items[i];
        skl2_walk_stmt_exprs(st, 0, msl_scan_expr, mc);
        if (st->kind == STMT_SHARED)
            msl_collect_shared(mc, st); else if (st->kind == STMT_IF) {
            Skl2MetaVal cv;
            if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv))
                msl_collect_stmts(mc, skl2_meta_truthy(&cv) ? &st->body : &st->else_body);
            else {
                msl_collect_stmts(mc, &st->body);
                msl_collect_stmts(mc, &st->else_body);
            }
        } else if (st->kind == STMT_UNROLL)
            msl_collect_unroll(mc, st); else if (skl2_stmt_has_body(st->kind)) {
            msl_collect_stmts(mc, &st->body);
        }
    }
}

static void msl_pre_types(sk_bfp b) {
    skl2_buf_puts(b,
        "#include <metal_stdlib>\n"
        "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310\n"
        "#include <metal_simdgroup_matrix>\n"
        "#endif\n"
        "using namespace metal;\nstruct skl2_u32x2 { uint "
        "v[2]; };\nstruct skl2_f32x2 { float v[2]; };\nstruct skl2_u32x4 { uint v[4"
        "]; };\nstruct skl2_f32x4 { float v[4]; };\nstruct skl2_u32x8 { uint v[8]; "
        "};\nstruct skl2_sim_tmap2d { ulong base_addr; uint dim_x; uint dim_y; uin"
        "t stride_y_bytes; uint box_x; uint box_y; uint elem_bytes; };\nstruct skl"
        "2_sm_ctx { threadgroup uchar *s; threadgroup uchar *d; device uchar *ovf"
        "; uint db; };\ninline bool skl2_sm_is_ovf(skl2_sm_ctx c, uint off) { retu"
        "rn c.ovf != nullptr && !(c.d != nullptr && off >= c.db); }\ninline thread"
        "group uchar *skl2_sm_tg(skl2_sm_ctx c, uint off) { return (c.d != nullpt"
        "r && off >= c.db) ? (c.d + (off - c.db)) : (c.s + off); }\ninline uint sk"
        "l2_u64_get_lane(ulong x, uint idx) { return idx == 0u ? uint(x & 0xFFFFF"
        "FFFul) : uint(x >> 32u); }\ninline void skl2_u64_set_lane(thread ulong &d"
        "st, uint idx, uint v) {\n    if (idx == 0u) dst = (dst & 0xFFFFFFFF000000"
        "00ul) | ulong(v);\n    else dst = (dst & 0x00000000FFFFFFFFul) | (ulong(v"
        ") << 32u);\n}\ninline float skl2_bf16_lo(uint u) { return as_type<float>(("
        "u & 0xFFFFu) << 16u); }\ninline float skl2_bf16_hi(uint u) { return as_ty"
        "pe<float>(u & 0xFFFF0000u); }\ninline uint skl2_f32_to_bf16(float x) {\n  "
        "  uint u = as_type<uint>(x);\n    if ((u & 0x7FFFFFFFu) > 0x7F800000u) re"
        "turn ((u >> 16u) | 0x0040u) & 0xFFFFu;\n    return (u + 0x7FFFu + ((u >> "
        "16u) & 1u)) >> 16u;\n}\ninline uint skl2_pack_bf16x2(float lo, float hi) {"
        " return (skl2_f32_to_bf16(lo) & 0xFFFFu) | (skl2_f32_to_bf16(hi) << 16u)"
        "; }\ninline uint skl2_pack_u16x2(uint lo, uint hi) { return (lo & 0xFFFFu"
        ") | ((hi & 0xFFFFu) << 16u); }\ninline skl2_u32x2 skl2_pack_u32x2(uint a,"
        " uint b) { skl2_u32x2 r = {{a, b}}; return r; }\ninline skl2_u32x4 skl2_p"
        "ack_u32x4(uint a, uint b, uint c, uint d) { skl2_u32x4 r = {{a, b, c, d}"
        "}; return r; }\ninline skl2_f32x4 skl2_pack_f32x4(float a, float b, float"
        " c, float d) { skl2_f32x4 r = {{a, b, c, d}}; return r; }\ninline skl2_u3"
        "2x8 skl2_pack_u32x8(uint a, uint b, uint c, uint d, uint e, uint f, uint");
}

static void msl_pre_bf_pack(sk_bfp b) {
    skl2_buf_puts(b,
        " g, uint h) {\n    skl2_u32x8 r = {{a, b, c, d, e, f, g, h}}; return r;\n}"
        "\ninline skl2_u32x2 skl2_lo_u32x2(skl2_u32x4 x) { skl2_u32x2 r = {{x.v[0]"
        ", x.v[1]}}; return r; }\ninline skl2_u32x2 skl2_hi_u32x2(skl2_u32x4 x) { "
        "skl2_u32x2 r = {{x.v[2], x.v[3]}}; return r; }\ninline skl2_u32x2 skl2_as"
        "_u32x2(skl2_f32x2 x) { skl2_u32x2 r = {{as_type<uint>(x.v[0]), as_type<u"
        "int>(x.v[1])}}; return r; }\ninline skl2_f32x2 skl2_as_f32x2(skl2_u32x2 x"
        ") { skl2_f32x2 r = {{as_type<float>(x.v[0]), as_type<float>(x.v[1])}}; r"
        "eturn r; }\ninline skl2_u32x4 skl2_as_u32x4(skl2_f32x4 x) { skl2_u32x4 r "
        "= {{as_type<uint>(x.v[0]), as_type<uint>(x.v[1]), as_type<uint>(x.v[2]),"
        " as_type<uint>(x.v[3])}}; return r; }\ninline skl2_f32x4 skl2_as_f32x4(sk"
        "l2_u32x4 x) { skl2_f32x4 r = {{as_type<float>(x.v[0]), as_type<float>(x."
        "v[1]), as_type<float>(x.v[2]), as_type<float>(x.v[3])}}; return r; }\ninl"
        "ine float skl2_fmul_rz(float a, float b) { return a * b; }\ninline float "
        "skl2_exp2_ftz(float x) { return x < -126.0f ? 0.0f : exp2(x); }\ninline f"
        "loat skl2_expf_fast(float x) { return skl2_exp2_ftz(x * 1.44269504088896"
        "34f); }\ninline float skl2_rcp(float x) { return 1.0f / x; }\ninline float"
        " skl2_rsqrt(float x) { return rsqrt(x); }\ninline float skl2_sin_ftz(floa"
        "t t) { return sin(t * 6.28318530717958647692f); }\ninline float skl2_cos_"
        "ftz(float t) { return cos(t * 6.28318530717958647692f); }\ninline float s"
        "kl2_lg2_ftz(float x) { return log2(x); }\ninline float skl2_silu(float x)"
        " { return x * skl2_rcp(1.0f + skl2_exp2_ftz(x * -1.4426950408889634f)); "
        "}\ninline uint skl2_const_p2(uint x) { return (x != 0u && (x & (x - 1u)) "
        "== 0u) ? 1u : 0u; }\ninline uint skl2_bswap32(uint x) { return ((x & 0xFF"
        "u) << 24u) | ((x & 0xFF00u) << 8u) | ((x >> 8u) & 0xFF00u) | ((x >> 24u)"
        " & 0xFFu); }\ninline ulong skl2_bswap64(ulong x) { return (ulong(skl2_bsw"
        "ap32(uint(x & 0xFFFFFFFFul))) << 32u) | ulong(skl2_bswap32(uint(x >> 32u"
        "))); }\ninline float skl2_e4m3_to_f32(uint b) {\n    uint sign = (b & 0x80"
        "u) << 24u, absb = b & 0x7Fu;\n    uint bits = absb < 8u ? as_type<uint>(a");
}

static void msl_pre_fp_conv(sk_bfp b) {
    skl2_buf_puts(b,
        "s_type<float>(0x3C800000u | (absb << 20u)) - 0.015625f)\n                "
        "          : (absb == 0x7Fu ? 0x7FC00000u : ((absb + 0x3C0u) << 20u));\n  "
        "  return as_type<float>(sign | bits);\n}\ninline float skl2_ue4m3_to_f32(u"
        "int b) {\n    uint absb = b & 0x7Fu;\n    return absb < 8u ? (as_type<floa"
        "t>(0x3C800000u | (absb << 20u)) - 0.015625f) : as_type<float>((absb + 0x"
        "3C0u) << 20u);\n}\ninline float skl2_ue8m0_to_f32(uint b) {\n    uint eb = "
        "b & 0xFFu;\n    return eb == 255u ? 0.0f : (eb == 0u ? as_type<float>(0x0"
        "0400000u) : as_type<float>(eb << 23u));\n}\ninline uint skl2_pow2_ceil_e8m"
        "0_bits(float amax) {\n    if (!(amax > 0.0f)) return 0u;\n    uint exp = ("
        "as_type<uint>(amax * (1.0f / 448.0f)) + 0x007FFFFFu) >> 23u;\n    return "
        "exp > 254u ? 254u : exp;\n}\nconstant float skl2_e2m1_lut[16] = {0.0f, 0.5"
        "f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f"
        ", -3.0f, -4.0f, -6.0f};\ninline float skl2_e2m1_nib(uint nib) { return sk"
        "l2_e2m1_lut[nib & 15u]; }\ninline skl2_f32x2 skl2_cvt_e2m1x2_f32x2(uint b"
        ") { skl2_f32x2 r = {{skl2_e2m1_nib(b), skl2_e2m1_nib(b >> 4u)}}; return "
        "r; }\ninline skl2_f32x4 skl2_cvt_e2m1x4_f32x4(uint w, uint sh) {\n    uint"
        " u = w >> sh;\n    skl2_f32x4 r = {{skl2_e2m1_nib(u), skl2_e2m1_nib(u >> "
        "4u), skl2_e2m1_nib(u >> 8u), skl2_e2m1_nib(u >> 12u)}};\n    return r;\n}\n"
        "inline skl2_f32x4 skl2_cvt_e4m3x4_f32x4(uint w) {\n    skl2_f32x4 r = {{s"
        "kl2_e4m3_to_f32(w & 0xFFu), skl2_e4m3_to_f32((w >> 8u) & 0xFFu), skl2_e4"
        "m3_to_f32((w >> 16u) & 0xFFu), skl2_e4m3_to_f32((w >> 24u) & 0xFFu)}};\n "
        "   return r;\n}\ninline uint skl2_f32_to_e4m3(float x) {\n    uint u = as_t"
        "ype<uint>(x), sign = (u >> 24u) & 0x80u, au = u & 0x7FFFFFFFu;\n    if (a"
        "u > 0x7F800000u) return sign | 0x7Fu;\n    if (au >= 0x43E00000u) return "
        "sign | 0x7Eu;\n    if (au <= 0x3A800000u) return sign;\n    if (au < 0x3C8"
        "00000u) {\n        uint s = 141u - (au >> 23u), m = (au & 0x7FFFFFu) | 0x"
        "800000u;\n        return sign | ((m + ((1u << (s - 1u)) - 1u) + ((m >> s)"
        " & 1u)) >> s);\n    }\n    return sign | (((au - 0x3C000000u) + 0x7FFFFu +");
}

static void msl_pre_fp_vec(sk_bfp b) {
    skl2_buf_puts(b,
        " ((au >> 20u) & 1u)) >> 20u);\n}\ninline uint skl2_cvt_f32x2_e4m3x2(float "
        "lo, float hi) { return skl2_f32_to_e4m3(lo) | (skl2_f32_to_e4m3(hi) << 8"
        "u); }\ninline uint skl2_f32_to_e2m1(float x) {\n    if (isnan(x)) return 0"
        "u;\n    uint sign = (as_type<uint>(x) >> 28u) & 8u;\n    float ax = fabs(x"
        ");\n    uint m = ax < 1.75f ? (ax < 0.75f ? (ax <= 0.25f ? 0u : 1u) : (ax"
        " <= 1.25f ? 2u : 3u))\n                        : (ax < 3.5f ? (ax <= 2.5f"
        " ? 4u : 5u) : (ax <= 5.0f ? 6u : 7u));\n    return sign | m;\n}\ninline uin"
        "t skl2_cvt_f32x2_e2m1x2(float lo, float hi) { return skl2_f32_to_e2m1(lo"
        ") | (skl2_f32_to_e2m1(hi) << 4u); }\ninline uint skl2_cvt_f32x4_e2m1x4(sk"
        "l2_f32x4 v) { return skl2_cvt_f32x2_e2m1x2(v.v[0], v.v[1]) | (skl2_cvt_f"
        "32x2_e2m1x2(v.v[2], v.v[3]) << 8u); }\ninline uint skl2_prmt_i(uint a, ui"
        "nt c, uint sel) {\n    uint res = 0u;\n    for (uint i = 0u; i < 4u; ++i) "
        "{\n        uint s = (sel >> (i * 4u)) & 0xFu, idx = s & 7u;\n        uint "
        "b = idx < 4u ? ((a >> (idx * 8u)) & 0xFFu) : ((c >> ((idx - 4u) * 8u)) &"
        " 0xFFu);\n        if ((s & 8u) != 0u) b = (b & 0x80u) != 0u ? 0xFFu : 0x0"
        "0u;\n        res |= b << (i * 8u);\n    }\n    return res;\n}\ninline uint sk"
        "l2_hmul2_bf16(uint a, uint b) { return skl2_pack_bf16x2(skl2_bf16_lo(a) "
        "* skl2_bf16_lo(b), skl2_bf16_hi(a) * skl2_bf16_hi(b)); }\ninline uint skl"
        "2_cvt_e4m3x2_bf16x2(uint w, uint sel) {\n    uint p = skl2_prmt_i(w, 0u, "
        "sel), b = (p >> 4u) & 0x07F007F0u, t = (b + 0x00100010u) & 0x08000800u;\n"
        "    return skl2_hmul2_bf16((b | (p & 0x80008000u)) + t * 15u, 0x7B807B80"
        "u);\n}\ninline skl2_u32x2 skl2_cvt_e4m3x4_bf16x4(uint w) {\n    skl2_u32x2 "
        "r = {{skl2_cvt_e4m3x2_bf16x2(w, 0x1404u), skl2_cvt_e4m3x2_bf16x2(w, 0x34"
        "24u)}}; return r;\n}\ninline uint skl2_ldg8(ulong a) { return uint(*reinte"
        "rpret_cast<const device uchar *>(a)); }\ninline uint skl2_ldg16(ulong a) "
        "{ return uint(*reinterpret_cast<const device ushort *>(a)); }\ninline uin"
        "t skl2_ldg32(ulong a) { return *reinterpret_cast<const device uint *>(a)"
        "; }\ninline ulong skl2_ldg64_u64(ulong a) {\n    const device uint *p = re");
}

static void msl_pre_math_ops(sk_bfp b) {
    skl2_buf_puts(b,
        "interpret_cast<const device uint *>(a);\n    return ulong(p[0]) | (ulong("
        "p[1]) << 32u);\n}\ninline skl2_u32x2 skl2_ldg64(ulong a) { uint2 q = *rein"
        "terpret_cast<const device uint2 *>(a); skl2_u32x2 r = {{q.x, q.y}}; retu"
        "rn r; }\ninline skl2_u32x4 skl2_ldg128(ulong a) { uint4 q = *reinterpret_"
        "cast<const device uint4 *>(a); skl2_u32x4 r = {{q.x, q.y, q.z, q.w}}; re"
        "turn r; }\ninline skl2_u32x8 skl2_ldg256(ulong a) {\n    const device uint"
        "4 *p = reinterpret_cast<const device uint4 *>(a); uint4 q = p[0], t = p["
        "1];\n    skl2_u32x8 r = {{q.x, q.y, q.z, q.w, t.x, t.y, t.z, t.w}}; retur"
        "n r;\n}\ninline void skl2_stg8(ulong a, uint v) { *reinterpret_cast<device"
        " uchar *>(a) = uchar(v); }\ninline void skl2_stg16(ulong a, uint v) { *re"
        "interpret_cast<device ushort *>(a) = ushort(v); }\ninline void skl2_stg32"
        "_u32(ulong a, uint v) { *reinterpret_cast<device uint *>(a) = v; }\ninlin"
        "e void skl2_stg32_f32(ulong a, float v) { *reinterpret_cast<device float"
        " *>(a) = v; }\ninline void skl2_stg64_u64(ulong a, ulong v) {\n    device "
        "uint *p = reinterpret_cast<device uint *>(a);\n    p[0] = uint(v & 0xFFFF"
        "FFFFul); p[1] = uint(v >> 32u);\n}\ninline void skl2_stg64_u32x2(ulong a, "
        "skl2_u32x2 v) { *reinterpret_cast<device uint2 *>(a) = uint2(v.v[0], v.v"
        "[1]); }\ninline void skl2_stg64_f32x2(ulong a, skl2_f32x2 v) { *reinterpr"
        "et_cast<device float2 *>(a) = float2(v.v[0], v.v[1]); }\ninline void skl2"
        "_stg128_u32x4(ulong a, skl2_u32x4 v) { *reinterpret_cast<device uint4 *>"
        "(a) = uint4(v.v[0], v.v[1], v.v[2], v.v[3]); }\ninline void skl2_stg128_f"
        "32x4(ulong a, skl2_f32x4 v) { *reinterpret_cast<device float4 *>(a) = fl"
        "oat4(v.v[0], v.v[1], v.v[2], v.v[3]); }\ninline void skl2_stg256_u32x8(ul"
        "ong a, skl2_u32x8 v) {\n    device uint4 *p = reinterpret_cast<device uin"
        "t4 *>(a);\n    p[0] = uint4(v.v[0], v.v[1], v.v[2], v.v[3]); p[1] = uint4"
        "(v.v[4], v.v[5], v.v[6], v.v[7]);\n}\ninline uint skl2_smem_ld8(skl2_sm_ct"
        "x c, uint off) { return skl2_sm_is_ovf(c, off) ? uint(*(c.ovf + off)) : "
        "uint(*skl2_sm_tg(c, off)); }\ninline uint skl2_smem_ld16(skl2_sm_ctx c, u");
}

static void msl_pre_gmem_ld(sk_bfp b) {
    skl2_buf_puts(b,
        "int off) { return skl2_sm_is_ovf(c, off) ? uint(*reinterpret_cast<device"
        " ushort *>(c.ovf + off)) : uint(*reinterpret_cast<threadgroup ushort *>("
        "skl2_sm_tg(c, off))); }\ninline uint skl2_smem_ld32(skl2_sm_ctx c, uint o"
        "ff) { return skl2_sm_is_ovf(c, off) ? *reinterpret_cast<device uint *>(c"
        ".ovf + off) : *reinterpret_cast<threadgroup uint *>(skl2_sm_tg(c, off));"
        " }\ninline float skl2_smem_ld32_f32(skl2_sm_ctx c, uint off) { return as_"
        "type<float>(skl2_smem_ld32(c, off)); }\ninline ulong skl2_smem_ld64_u64(s"
        "kl2_sm_ctx c, uint off) { return ulong(skl2_smem_ld32(c, off)) | (ulong("
        "skl2_smem_ld32(c, off + 4u)) << 32u); }\ninline skl2_u32x2 skl2_smem_ld64"
        "(skl2_sm_ctx c, uint off) { skl2_u32x2 r = {{skl2_smem_ld32(c, off), skl"
        "2_smem_ld32(c, off + 4u)}}; return r; }\ninline skl2_u32x4 skl2_smem_ld12"
        "8(skl2_sm_ctx c, uint off) { uint4 q = skl2_sm_is_ovf(c, off) ? *reinter"
        "pret_cast<device uint4 *>(c.ovf + off) : *reinterpret_cast<threadgroup u"
        "int4 *>(skl2_sm_tg(c, off)); skl2_u32x4 r = {{q.x, q.y, q.z, q.w}}; retu"
        "rn r; }\ninline skl2_f32x4 skl2_smem_ld128_f32(skl2_sm_ctx c, uint off) {"
        " float4 q = skl2_sm_is_ovf(c, off) ? *reinterpret_cast<device float4 *>("
        "c.ovf + off) : *reinterpret_cast<threadgroup float4 *>(skl2_sm_tg(c, off"
        ")); skl2_f32x4 r = {{q.x, q.y, q.z, q.w}}; return r; }\ninline void skl2_"
        "smem_st8(skl2_sm_ctx c, uint off, uchar v) { if (skl2_sm_is_ovf(c, off))"
        " *(c.ovf + off) = v; else *skl2_sm_tg(c, off) = v; }\ninline void skl2_sm"
        "em_st32_u32(skl2_sm_ctx c, uint off, uint v) { if (skl2_sm_is_ovf(c, off"
        ")) *reinterpret_cast<device uint *>(c.ovf + off) = v; else *reinterpret_"
        "cast<threadgroup uint *>(skl2_sm_tg(c, off)) = v; }\ninline void skl2_sme"
        "m_st32_f32(skl2_sm_ctx c, uint off, float v) { skl2_smem_st32_u32(c, off"
        ", as_type<uint>(v)); }\ninline void skl2_smem_st64_u64(skl2_sm_ctx c, uin"
        "t off, ulong v) { skl2_smem_st32_u32(c, off, uint(v & 0xFFFFFFFFul)); sk"
        "l2_smem_st32_u32(c, off + 4u, uint(v >> 32u)); }\ninline void skl2_smem_s"
        "t64_u32x2(skl2_sm_ctx c, uint off, skl2_u32x2 v) { skl2_smem_st32_u32(c,");
}

static void msl_pre_gmem_st(sk_bfp b) {
    skl2_buf_puts(b,
        " off, v.v[0]); skl2_smem_st32_u32(c, off + 4u, v.v[1]); }\ninline void sk"
        "l2_smem_st64_f32x2(skl2_sm_ctx c, uint off, skl2_f32x2 v) { skl2_smem_st"
        "32_f32(c, off, v.v[0]); skl2_smem_st32_f32(c, off + 4u, v.v[1]); }\ninlin"
        "e void skl2_smem_st128_u32x4(skl2_sm_ctx c, uint off, skl2_u32x4 v) { ui"
        "nt4 q = uint4(v.v[0], v.v[1], v.v[2], v.v[3]); if (skl2_sm_is_ovf(c, off"
        ")) *reinterpret_cast<device uint4 *>(c.ovf + off) = q; else *reinterpret"
        "_cast<threadgroup uint4 *>(skl2_sm_tg(c, off)) = q; }\ninline void skl2_s"
        "mem_st128_f32x4(skl2_sm_ctx c, uint off, skl2_f32x4 v) { float4 q = floa"
        "t4(v.v[0], v.v[1], v.v[2], v.v[3]); if (skl2_sm_is_ovf(c, off)) *reinter"
        "pret_cast<device float4 *>(c.ovf + off) = q; else *reinterpret_cast<thre"
        "adgroup float4 *>(skl2_sm_tg(c, off)) = q; }\ninline void skl2_ldgsts128_"
        "fn(skl2_sm_ctx c, uint off, ulong ga, uint pred) {\n    uint4 q = pred !="
        " 0u ? *reinterpret_cast<const device uint4 *>(ga) : uint4(0u);\n    if (s"
        "kl2_sm_is_ovf(c, off)) *reinterpret_cast<device uint4 *>(c.ovf + off) = "
        "q; else *reinterpret_cast<threadgroup uint4 *>(skl2_sm_tg(c, off)) = q;\n"
        "}\ninline void skl2_ldgsts32_fn(skl2_sm_ctx c, uint off, ulong ga) { skl2"
        "_smem_st32_u32(c, off, *reinterpret_cast<const device uint *>(ga)); }\nin"
        "line uint skl2_atomg_add_u32(ulong a, uint v) { return atomic_fetch_add_"
        "explicit(reinterpret_cast<device atomic_uint *>(a), v, memory_order_rela"
        "xed); }\ninline uint skl2_atomg_max_u32(ulong a, uint v) { return atomic_"
        "fetch_max_explicit(reinterpret_cast<device atomic_uint *>(a), v, memory_"
        "order_relaxed); }\ninline uint skl2_atomg_exch_u32(ulong a, uint v) { ret"
        "urn atomic_exchange_explicit(reinterpret_cast<device atomic_uint *>(a), "
        "v, memory_order_relaxed); }\ninline float skl2_atomg_add_f32(ulong a, flo"
        "at v) {\n    device atomic_uint *p = reinterpret_cast<device atomic_uint "
        "*>(a);\n    uint old_b = atomic_load_explicit(p, memory_order_relaxed);\n "
        "   for (;;) {\n        uint new_b = as_type<uint>(as_type<float>(old_b) +"
        " v);\n        if (atomic_compare_exchange_weak_explicit(p, &old_b, new_b,");
}

static void msl_pre_smem_ops(sk_bfp b) {
    skl2_buf_puts(b,
        " memory_order_relaxed, memory_order_relaxed)) return as_type<float>(old_"
        "b);\n    }\n}\ninline uint skl2_atomg_add_bf16x2(ulong a, uint v) {\n    dev"
        "ice atomic_uint *p = reinterpret_cast<device atomic_uint *>(a);\n    uint"
        " old_b = atomic_load_explicit(p, memory_order_relaxed);\n    for (;;) {\n "
        "       uint new_b = skl2_pack_bf16x2(skl2_bf16_lo(old_b) + skl2_bf16_lo("
        "v), skl2_bf16_hi(old_b) + skl2_bf16_hi(v));\n        if (atomic_compare_e"
        "xchange_weak_explicit(p, &old_b, new_b, memory_order_relaxed, memory_ord"
        "er_relaxed)) return old_b;\n    }\n}\ninline ulong skl2_atomg_add_u64(ulong"
        " a, ulong v) {\n    device atomic_uint *p = reinterpret_cast<device atomi"
        "c_uint *>(a);\n    uint vlo = uint(v & 0xFFFFFFFFul), olo = atomic_fetch_"
        "add_explicit(p, vlo, memory_order_relaxed);\n    uint vhi = uint(v >> 32u"
        ") + ((olo + vlo < olo) ? 1u : 0u);\n    uint ohi = vhi != 0u ? atomic_fet"
        "ch_add_explicit(p + 1, vhi, memory_order_relaxed) : atomic_load_explicit"
        "(p + 1, memory_order_relaxed);\n    return ulong(olo) | (ulong(ohi) << 32"
        "u);\n}\ninline ulong skl2_atomg_max_u64(ulong a, ulong v) {\n    device ato"
        "mic_uint *p = reinterpret_cast<device atomic_uint *>(a);\n    uint vlo = "
        "uint(v & 0xFFFFFFFFul), vhi = uint(v >> 32u);\n    uint ohi = atomic_fetc"
        "h_max_explicit(p + 1, vhi, memory_order_relaxed);\n    uint olo = (vhi > "
        "ohi) ? atomic_exchange_explicit(p, vlo, memory_order_relaxed)\n          "
        "                 : ((vhi == ohi) ? atomic_fetch_max_explicit(p, vlo, mem"
        "ory_order_relaxed) : atomic_load_explicit(p, memory_order_relaxed));\n   "
        " return ulong(olo) | (ulong(ohi) << 32u);\n}\ninline ulong skl2_atomg_cas_"
        "u64(ulong a, ulong c, ulong v) {\n    device atomic_uint *p = reinterpret"
        "_cast<device atomic_uint *>(a);\n    uint clo = uint(c & 0xFFFFFFFFul), c"
        "hi = uint(c >> 32u), vlo = uint(v & 0xFFFFFFFFul), vhi = uint(v >> 32u);"
        "\n    if (vlo != clo) {\n        uint ohi = atomic_load_explicit(p + 1, me"
        "mory_order_relaxed);\n        if (ohi != chi) return ulong(atomic_load_ex"
        "plicit(p, memory_order_relaxed)) | (ulong(ohi) << 32u);\n        uint olo");
}

static void msl_pre_async_ops(sk_bfp b) {
    skl2_buf_puts(b,
        " = clo;\n        if (!atomic_compare_exchange_weak_explicit(p, &olo, vlo,"
        " memory_order_relaxed, memory_order_relaxed))\n            return ulong(o"
        "lo) | (ulong(atomic_load_explicit(p + 1, memory_order_relaxed)) << 32u);"
        "\n        atomic_store_explicit(p + 1, vhi, memory_order_relaxed);\n      "
        "  return c;\n    }\n    uint olo = atomic_load_explicit(p, memory_order_re"
        "laxed);\n    if (olo != clo) return ulong(olo) | (ulong(atomic_load_expli"
        "cit(p + 1, memory_order_relaxed)) << 32u);\n    uint ohi = chi;\n    if (!"
        "atomic_compare_exchange_weak_explicit(p + 1, &ohi, vhi, memory_order_rel"
        "axed, memory_order_relaxed)) return ulong(olo) | (ulong(ohi) << 32u);\n  "
        "    return c;\n}\ninline void skl2_mbar_fence() {\n    atomic_thread_fenc"
        "e(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cs"
        "t, thread_scope_device);\n}\ntemplate <typename P> inline void skl2_mbar_"
        "flip_p(P mb) {\n    skl2_mbar_fence();\n    uint cur = atomic_load_explic"
        "it(mb, memory_order_relaxed);\n    while ((cur & 0xFFFFu) == 0u) {\n     "
        "   skl2_mbar_fence();\n        if (atomic_load_explicit(mb + 1, memory_or"
        "der_relaxed) != 0u) break;\n        uint ic = (cur >> 16u) & 0x7FFFu;\n  "
        "      uint nxt = (cur ^ 0x80000000u) | (ic != 0u ? ic : 1u);\n        if "
        "(atomic_compare_exchange_weak_explicit(mb, &cur, nxt, memory_order_relaxe"
        "d, memory_order_relaxed)) { skl2_mbar_fence(); break; }\n    }\n}\ntempla"
        "te <typename P> inline void skl2_mbar_init_p(P mb, uint cnt) {\n    uint "
        "ic = cnt == 0u ? 1u : (cnt > 0x7FFFu ? 0x7FFFu : cnt);\n    atomic_store_"
        "explicit(mb + 1, 0u, memory_order_relaxed);\n    skl2_mbar_fence();\n    "
        "atomic_store_explicit(mb, (ic << 16u) | ic, memory_order_relaxed);\n    s"
        "kl2_mbar_fence();\n}\ntemplate <typename P> inline void skl2_mbar_arr_p(P"
        " mb, uint tx) {\n    if (tx != 0u) { atomic_fetch_add_explicit(mb + 1, tx"
        ", memory_order_relaxed); skl2_mbar_fence(); }\n    uint cur = atomic_load"
        "_explicit(mb, memory_order_relaxed);\n    for (;;) {\n        uint nxt = "
        "(cur & 0xFFFFu) != 0u ? (cur - 1u) : cur;\n        if (atomic_compare_exc"
        "hange_weak_explicit(mb, &cur, nxt, memory_order_relaxed, memory_order_rel"
        "axed)) break;\n    }\n    skl2_mbar_fence();\n    skl2_mbar_flip_p(mb);\n"
        "}\ntemplate <typename P> inline void skl2_mbar_tx_done_p(P mb, uint nb) {"
        "\n    skl2_mbar_fence();\n    if (nb != 0u) {\n        uint prev = atomic"
        "_fetch_sub_explicit(mb + 1, nb, memory_order_relaxed);\n        skl2_mbar"
        "_fence();\n        if (prev == nb) skl2_mbar_flip_p(mb);\n    } else skl2"
        "_mbar_flip_p(mb);\n}\n");
}

static void msl_pre_hmma_ops(sk_bfp b) {
    skl2_buf_puts(b,
        "inline void skl2_mbar_init(skl2_sm_ctx c, uint off, uint cnt) {\n    if ("
        "skl2_sm_is_ovf(c, off)) skl2_mbar_init_p(reinterpret_cast<device atomic_"
        "uint *>(c.ovf + off), cnt);\n    else skl2_mbar_init_p(reinterpret_cast<t"
        "hreadgroup atomic_uint *>(skl2_sm_tg(c, off)), cnt);\n}\ninline void skl2"
        "_mbar_arrive_tx(skl2_sm_ctx c, uint off, uint tx) {\n    if (skl2_sm_is_o"
        "vf(c, off)) skl2_mbar_arr_p(reinterpret_cast<device atomic_uint *>(c.ovf"
        " + off), tx);\n    else skl2_mbar_arr_p(reinterpret_cast<threadgroup atom"
        "ic_uint *>(skl2_sm_tg(c, off)), tx);\n}\ninline void skl2_mbar_complete_t"
        "x(skl2_sm_ctx c, uint off, uint nb) {\n    if (skl2_sm_is_ovf(c, off)) sk"
        "l2_mbar_tx_done_p(reinterpret_cast<device atomic_uint *>(c.ovf + off), n"
        "b);\n    else skl2_mbar_tx_done_p(reinterpret_cast<threadgroup atomic_uin"
        "t *>(skl2_sm_tg(c, off)), nb);\n}\ninline void skl2_mbar_wait_parity(skl2"
        "_sm_ctx c, uint off, uint par) {\n    uint want = par & 1u;\n    if (skl2"
        "_sm_is_ovf(c, off)) { device atomic_uint *mb = reinterpret_cast<device a"
        "tomic_uint *>(c.ovf + off); while (((atomic_load_explicit(mb, memory_ord"
        "er_relaxed) >> 31u) & 1u) == want) { threadgroup_barrier(mem_flags::mem_"
        "device | mem_flags::mem_threadgroup); } }\n    else { threadgroup atomic_"
        "uint *mb = reinterpret_cast<threadgroup atomic_uint *>(skl2_sm_tg(c, off"
        ")); while (((atomic_load_explicit(mb, memory_order_relaxed) >> 31u) & 1u"
        ") == want) { threadgroup_barrier(mem_flags::mem_threadgroup); } }\n    sk"
        "l2_mbar_fence();\n    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n}\ninl"
        "ine void skl2_tma_load_2d(skl2_sm_ctx c, uint sm_off, ulong tp, uint cx,"
        " uint cy, uint mb_off) {\n    const device skl2_sim_tmap2d *tm = reinterp"
        "ret_cast<const device skl2_sim_tmap2d *>(tp);\n    uint eb = tm->elem_byt"
        "es != 0u ? tm->elem_bytes : 1u, rb = tm->box_x * eb;\n    for (uint y = 0"
        "u; y < tm->box_y; ++y) {\n        uint row_off = sm_off + y * rb;\n      "
        "  if (cy + y < tm->dim_y && cx < tm->dim_x) {\n            uint vx = (cx "
        "+ tm->box_x <= tm->dim_x) ? tm->box_x : (tm->dim_x - cx);\n            co"
        "nst device uchar *src = reinterpret_cast<const device uchar *>(tm->base_"
        "addr + ulong(cy + y) * tm->stride_y_bytes + ulong(cx) * eb);\n           "
        " for (uint i = 0u; i < vx * eb; ++i) skl2_smem_st8(c, row_off + i, src[i"
        "]);\n            for (uint i = vx * eb; i < rb; ++i) skl2_smem_st8(c, row"
        "_off + i, 0u);\n        } else { for (uint i = 0u; i < rb; ++i) skl2_smem"
        "_st8(c, row_off + i, 0u); }\n    }\n    skl2_mbar_complete_tx(c, mb_off, "
        "tm->box_y * rb);\n}\ninline ulong skl2_shfl_u64(ulong v, uint src) {\n "
        "   uint lo = simd_shuffle(uint(v & 0xFFFFFFFFul), ushort(src & 31u));\n  "
        "  uint hi = simd_shuffle(uint(v >> 32u), ushort(src & 31u));\n    return "
        "ulong(lo) | (ulong(hi) << 32u);\n}\ninline float skl2_maxf(float a, float "
        "b) { return (a == a) ? ((b == b) ? fmax(a, b) : a) : b; }\ninline f");
}

static void msl_pre_sg_mma(sk_bfp b) {
    skl2_buf_puts(b,
        "#if (defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310) || defined(SKL2_TEST_SIMDGROUP_MATRIX)\n"
        "inline skl2_f32x4 skl2_sg_mma16816_bf16(uint lane, skl2_u32x4 a, skl2_u32x2 b,\n"
        "    skl2_f32x4 c, threadgroup uint *tg) {\n"
        "    uint g = lane >> 2u, t = lane & 3u;\n"
        "    threadgroup float *sc = reinterpret_cast<threadgroup float *>(tg + 192u);\n"
        "    sc[g * 8u + 2u * t] = c.v[0]; sc[g * 8u + 2u * t + 1u] = c.v[1];\n"
        "    sc[(g + 8u) * 8u + 2u * t] = c.v[2]; sc[(g + 8u) * 8u + 2u * t + 1u] = c.v[3];\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_float8x8 d0, d1;\n"
        "    simdgroup_load(d0, sc, 8u); simdgroup_load(d1, sc + 64u, 8u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup bfloat *sa = reinterpret_cast<threadgroup bfloat *>(tg);\n"
        "    threadgroup bfloat *sb = reinterpret_cast<threadgroup bfloat *>(tg + 128u);\n"
        "    tg[g * 8u + t] = a.v[0]; tg[(g + 8u) * 8u + t] = a.v[1];\n"
        "    tg[g * 8u + 4u + t] = a.v[2]; tg[(g + 8u) * 8u + 4u + t] = a.v[3];\n"
        "    bfloat2 b0p = as_type<bfloat2>(b.v[0]), b1p = as_type<bfloat2>(b.v[1]);\n"
        "    sb[(2u * t) * 8u + g] = b0p.x; sb[(2u * t + 1u) * 8u + g] = b0p.y;\n"
        "    sb[(8u + 2u * t) * 8u + g] = b1p.x; sb[(8u + 2u * t + 1u) * 8u + g] = b1p.y;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_bfloat8x8 a00, a01, a10, a11, b0, b1;\n"
        "    simdgroup_load(a00, sa, 16u); simdgroup_load(a01, sa + 8u, 16u);\n"
        "    simdgroup_load(a10, sa + 128u, 16u); simdgroup_load(a11, sa + 136u, 16u);\n"
        "    simdgroup_load(b0, sb, 8u); simdgroup_load(b1, sb + 64u, 8u);\n"
        "    simdgroup_multiply_accumulate(d0, a00, b0, d0);\n"
        "    simdgroup_multiply_accumulate(d0, a01, b1, d0);\n"
        "    simdgroup_multiply_accumulate(d1, a10, b0, d1);\n"
        "    simdgroup_multiply_accumulate(d1, a11, b1, d1);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_store(d0, sc, 8u); simdgroup_store(d1, sc + 64u, 8u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    skl2_f32x4 d = {{sc[g * 8u + 2u * t], sc[g * 8u + 2u * t + 1u],\n"
        "        sc[(g + 8u) * 8u + 2u * t], sc[(g + 8u) * 8u + 2u * t + 1u]}};\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return d;\n"
        "}\n"
        "#endif\n");
}

static void msl_pre_qmma_ops(sk_bfp b) {
    skl2_buf_puts(b,
        "loat skl2_minf(float a, float b) { return (a == a) ? ((b == b) ? f"
        "min(a, b) : a) : b; }\ninline threadgroup uchar *msl_sm32(threadgroup uch"
        "ar *tg, uint off) { return tg + (off & 32767u); }\ninline float skl2_subw"
        "arp_reduce(float val, uint max_mask, bool is_max) {\n    for (uint m = ma"
        "x_mask; m >= 1u; m >>= 1u) {\n        float o = simd_shuffle_xor(val, ush"
        "ort(m));\n        val = is_max ? skl2_maxf(val, o) : (val + o);\n    }\n   "
        " return val;\n}\ninline skl2_u32x4 skl2_ldsm_x4(skl2_sm_ctx c, uint lane, "
        "uint sm_addr, bool trans) {\n    uint gid = lane >> 2u, tg = lane & 3u, t"
        "4 = tg << 2u;\n    skl2_u32x4 out;\n    if (!trans) {\n        for (uint m "
        "= 0u; m < 4u; ++m) out.v[m] = skl2_smem_ld32(c, simd_shuffle(sm_addr, us"
        "hort((m << 3u) | gid)) + t4);\n    } else {\n        uint g2 = gid << 1u, "
        "t2 = tg << 1u;\n        for (uint m = 0u; m < 4u; ++m) {\n            uint"
        " b = (m << 3u) | t2;\n            out.v[m] = skl2_smem_ld16(c, simd_shuff"
        "le(sm_addr, ushort(b)) + g2) | (skl2_smem_ld16(c, simd_shuffle(sm_addr, "
        "ushort(b + 1u)) + g2) << 16u);\n        }\n    }\n    return out;\n}\ninline "
        "skl2_u32x2 skl2_ldsm_x2(skl2_sm_ctx c, uint lane, uint sm_addr) {\n    ui"
        "nt gid = lane >> 2u, t4 = (lane & 3u) << 2u;\n    skl2_u32x2 out = {{skl2"
        "_smem_ld32(c, simd_shuffle(sm_addr, ushort(gid)) + t4), skl2_smem_ld32(c"
        ", simd_shuffle(sm_addr, ushort(8u | gid)) + t4)}};\n    return out;\n}\n");
    msl_pre_sg_mma(b);
    skl2_buf_puts(b,
        "inline skl2_f32x4 skl2_hmma16816_bf16(uint lane, skl2_u32x4 a, skl2_u32x2 b"
        ", skl2_f32x4 c, threadgroup uint *tg = nullptr) {\n"
        "#if (defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310) || defined(SKL2_TEST_SIMDGROUP_MATRIX)\n"
        "    if (tg != nullptr)\n"
        "        return skl2_sg_mma16816_bf16(lane, a, b, c, tg);\n"
        "#endif\n"
        "    uint ra = (lane >> 2u) << 2u, rb0 = (lane & 3u) <<"
        " 3u, rb1 = rb0 + 4u;\n    skl2_f32x4 d = c;\n    for (uint t = 0u; t < 4u;"
        " ++t) {\n        uint a0 = simd_shuffle(a.v[0], ushort(ra | t)), a1 = sim"
        "d_shuffle(a.v[1], ushort(ra | t));\n        uint a2 = simd_shuffle(a.v[2]"
        ", ushort(ra | t)), a3 = simd_shuffle(a.v[3], ushort(ra | t));\n        ui"
        "nt b00 = simd_shuffle(b.v[0], ushort(rb0 | t)), b01 = simd_shuffle(b.v[1"
        "], ushort(rb0 | t));\n        uint b10 = simd_shuffle(b.v[0], ushort(rb1 "
        "| t)), b11 = simd_shuffle(b.v[1], ushort(rb1 | t));\n        float a0l = ");
}

static void msl_pre_omma_ops(sk_bfp b) {
    skl2_buf_puts(b,
        "skl2_bf16_lo(a0), a0h = skl2_bf16_hi(a0), a1l = skl2_bf16_lo(a1), a1h = "
        "skl2_bf16_hi(a1);\n        float a2l = skl2_bf16_lo(a2), a2h = skl2_bf16_"
        "hi(a2), a3l = skl2_bf16_lo(a3), a3h = skl2_bf16_hi(a3);\n        float b0"
        "0l = skl2_bf16_lo(b00), b00h = skl2_bf16_hi(b00), b01l = skl2_bf16_lo(b0"
        "1), b01h = skl2_bf16_hi(b01);\n        float b10l = skl2_bf16_lo(b10), b1"
        "0h = skl2_bf16_hi(b10), b11l = skl2_bf16_lo(b11), b11h = skl2_bf16_hi(b1"
        "1);\n        d.v[0] = fma(a2h, b01h, fma(a2l, b01l, fma(a0h, b00h, fma(a0"
        "l, b00l, d.v[0]))));\n        d.v[1] = fma(a2h, b11h, fma(a2l, b11l, fma("
        "a0h, b10h, fma(a0l, b10l, d.v[1]))));\n        d.v[2] = fma(a3h, b01h, fm"
        "a(a3l, b01l, fma(a1h, b00h, fma(a1l, b00l, d.v[2]))));\n        d.v[3] = "
        "fma(a3h, b11h, fma(a3l, b11l, fma(a1h, b10h, fma(a1l, b10l, d.v[3]))));\n"
        "    }\n    return d;\n}\ninline skl2_f32x4 skl2_hmma1688_tf32(uint lane, sk"
        "l2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c) {\n    uint ra = (lane >> 2u) << "
        "2u, rb0 = (lane & 3u) << 3u, rb1 = rb0 + 4u;\n    skl2_f32x4 d = c;\n    f"
        "or (uint t = 0u; t < 4u; ++t) {\n        float a0 = as_type<float>(simd_s"
        "huffle(a.v[0], ushort(ra | t)) & 0xFFFFE000u);\n        float a1 = as_typ"
        "e<float>(simd_shuffle(a.v[1], ushort(ra | t)) & 0xFFFFE000u);\n        fl"
        "oat a2 = as_type<float>(simd_shuffle(a.v[2], ushort(ra | t)) & 0xFFFFE00"
        "0u);\n        float a3 = as_type<float>(simd_shuffle(a.v[3], ushort(ra | "
        "t)) & 0xFFFFE000u);\n        float b00 = as_type<float>(simd_shuffle(b.v["
        "0], ushort(rb0 | t)) & 0xFFFFE000u);\n        float b01 = as_type<float>("
        "simd_shuffle(b.v[1], ushort(rb0 | t)) & 0xFFFFE000u);\n        float b10 "
        "= as_type<float>(simd_shuffle(b.v[0], ushort(rb1 | t)) & 0xFFFFE000u);\n "
        "       float b11 = as_type<float>(simd_shuffle(b.v[1], ushort(rb1 | t)) "
        "& 0xFFFFE000u);\n        d.v[0] = fma(a2, b01, fma(a0, b00, d.v[0])); d.v"
        "[1] = fma(a2, b11, fma(a0, b10, d.v[1]));\n        d.v[2] = fma(a3, b01, "
        "fma(a1, b00, d.v[2])); d.v[3] = fma(a3, b11, fma(a1, b10, d.v[3]));\n    "
        "}\n    return d;\n}\ninline skl2_f32x4 skl2_qmma_mxf8(uint lane, skl2_u32x4");
}

static void msl_pre_atom_ops(sk_bfp b) {
    skl2_buf_puts(b,
        " a, skl2_u32x2 b, skl2_f32x4 c, uint sa, uint sb, uint ba, uint bb, bool"
        " fp4_b, threadgroup uint *tg = nullptr) {\n    uint ra = (lane >> 2u) << 2u, rb0 = (lane & 3u) << 3u, rb1"
        " = rb0 + 4u;\n    uint sa_b = (sa >> ((ba & 3u) << 3u)) & 0xFFu, sb_b = ("
        "sb >> ((bb & 3u) << 3u)) & 0xFFu;\n    float sca0 = skl2_ue8m0_to_f32(sim"
        "d_shuffle(sa_b, ushort(ra + 2u))), sca1 = skl2_ue8m0_to_f32(simd_shuffle"
        "(sa_b, ushort(ra + 3u)));\n    float scb0 = skl2_ue8m0_to_f32(simd_shuffl"
        "e(sb_b, ushort(rb0))), scb1 = skl2_ue8m0_to_f32(simd_shuffle(sb_b, ushor"
        "t(rb1)));\n"
        "#if (defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310) || defined(SKL2_TEST_SIMDGROUP_MATRIX)\n"
        "    if (tg != nullptr) {\n"
        "        skl2_f32x4 acc = {{0.0f, 0.0f, 0.0f, 0.0f}};\n"
        "        for (uint h = 0u; h < 2u; ++h) {\n"
        "            uint sh = h * 16u;\n"
        "            skl2_u32x4 ab = {{\n"
        "                skl2_pack_bf16x2(skl2_e4m3_to_f32(a.v[0] >> sh), skl2_e4m3_to_f32(a.v[0] >> (sh + 8u))),\n"
        "                skl2_pack_bf16x2(skl2_e4m3_to_f32(a.v[1] >> sh), skl2_e4m3_to_f32(a.v[1] >> (sh + 8u))),\n"
        "                skl2_pack_bf16x2(skl2_e4m3_to_f32(a.v[2] >> sh), skl2_e4m3_to_f32(a.v[2] >> (sh + 8u))),\n"
        "                skl2_pack_bf16x2(skl2_e4m3_to_f32(a.v[3] >> sh), skl2_e4m3_to_f32(a.v[3] >> (sh + 8u)))}};\n"
        "            float b0l = fp4_b ? skl2_e2m1_nib(b.v[0] >> (sh + 2u)) : skl2_e4m3_to_f32(b.v[0] >> sh);\n"
        "            float b0h = fp4_b ? skl2_e2m1_nib(b.v[0] >> (sh + 10u)) : skl2_e4m3_to_f32(b.v[0] >> (sh + 8u));\n"
        "            float b1l = fp4_b ? skl2_e2m1_nib(b.v[1] >> (sh + 2u)) : skl2_e4m3_to_f32(b.v[1] >> sh);\n"
        "            float b1h = fp4_b ? skl2_e2m1_nib(b.v[1] >> (sh + 10u)) : skl2_e4m3_to_f32(b.v[1] >> (sh + 8u));\n"
        "            skl2_u32x2 bb2 = {{skl2_pack_bf16x2(b0l, b0h), skl2_pack_bf16x2(b1l, b1h)}};\n"
        "            acc = skl2_sg_mma16816_bf16(lane, ab, bb2, acc, tg);\n"
        "        }\n"
        "        skl2_f32x4 d = {{fma(acc.v[0], sca0 * scb0, c.v[0]), fma(acc.v[1], sca0 * scb1, c.v[1]),\n"
        "                         fma(acc.v[2], sca1 * scb0, c.v[2]), fma(acc.v[3], sca1 * scb1, c.v[3])}};\n"
        "        return d;\n"
        "    }\n"
        "#endif\n"
        "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "    for (uint t = 0u; t < 4u; ++t) {\n        uint a0 = simd_shuffle(a.v["
        "0], ushort(ra | t)), a1 = simd_shuffle(a.v[1], ushort(ra | t));\n        "
        "uint a2 = simd_shuffle(a.v[2], ushort(ra | t)), a3 = simd_shuffle(a.v[3]"
        ", ushort(ra | t));\n        uint b00 = simd_shuffle(b.v[0], ushort(rb0 | "
        "t)), b01 = simd_shuffle(b.v[1], ushort(rb0 | t));\n        uint b10 = sim"
        "d_shuffle(b.v[0], ushort(rb1 | t)), b11 = simd_shuffle(b.v[1], ushort(rb"
        "1 | t));\n        for (uint j = 0u; j < 4u; ++j) {\n            float fa0 "
        "= skl2_e4m3_to_f32(a0), fa1 = skl2_e4m3_to_f32(a1), fa2 = skl2_e4m3_to_f"
        "32(a2), fa3 = skl2_e4m3_to_f32(a3);\n            float fb00 = fp4_b ? skl"
        "2_e2m1_nib(b00 >> 2u) : skl2_e4m3_to_f32(b00), fb01 = fp4_b ? skl2_e2m1_"
        "nib(b01 >> 2u) : skl2_e4m3_to_f32(b01);\n            float fb10 = fp4_b ?"
        " skl2_e2m1_nib(b10 >> 2u) : skl2_e4m3_to_f32(b10), fb11 = fp4_b ? skl2_e"
        "2m1_nib(b11 >> 2u) : skl2_e4m3_to_f32(b11);\n            acc0 = fma(fa2, "
        "fb01, fma(fa0, fb00, acc0)); acc1 = fma(fa2, fb11, fma(fa0, fb10, acc1))"
        ";\n            acc2 = fma(fa3, fb01, fma(fa1, fb00, acc2)); acc3 = fma(fa"
        "3, fb11, fma(fa1, fb10, acc3));\n            a0 >>= 8u; a1 >>= 8u; a2 >>="
        " 8u; a3 >>= 8u; b00 >>= 8u; b01 >>= 8u; b10 >>= 8u; b11 >>= 8u;\n        "
        "}\n    }\n    skl2_f32x4 d = {{fma(acc0, sca0 * scb0, c.v[0]), fma(acc1, s"
        "ca0 * scb1, c.v[1]), fma(acc2, sca1 * scb0, c.v[2]), fma(acc3, sca1 * sc"
        "b1, c.v[3])}};\n    return d;\n}\ninline skl2_f32x4 skl2_omma_mxf4(uint lan");
}

static void msl_pre_tail_ops(sk_bfp b) {
    skl2_buf_puts(b,
        "e, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c, uint sa, uint sb, uint ba, "
        "uint bb, threadgroup uint *tg = nullptr) {\n    uint ra = (lane >> 2u) << 2u, rb0 = (lane & 3u) << 3u, rb"
        "1 = rb0 + 4u;\n    uint sa_b = (sa >> ((ba & 3u) << 3u)) & 0xFFu, sb_b = "
        "(sb >> ((bb & 3u) << 3u)) & 0xFFu;\n    float sca0 = skl2_ue8m0_to_f32(si"
        "md_shuffle(sa_b, ushort(ra + 2u))), sca1 = skl2_ue8m0_to_f32(simd_shuffl"
        "e(sa_b, ushort(ra + 3u)));\n    float scb0 = skl2_ue8m0_to_f32(simd_shuff"
        "le(sb_b, ushort(rb0))), scb1 = skl2_ue8m0_to_f32(simd_shuffle(sb_b, usho"
        "rt(rb1)));\n"
        "#if (defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310) || defined(SKL2_TEST_SIMDGROUP_MATRIX)\n"
        "    if (tg != nullptr) {\n"
        "        skl2_f32x4 acc = {{0.0f, 0.0f, 0.0f, 0.0f}};\n"
        "        for (uint q = 0u; q < 4u; ++q) {\n"
        "            uint sh = q * 8u;\n"
        "            skl2_u32x4 ab = {{\n"
        "                skl2_pack_bf16x2(skl2_e2m1_nib(a.v[0] >> sh), skl2_e2m1_nib(a.v[0] >> (sh + 4u))),\n"
        "                skl2_pack_bf16x2(skl2_e2m1_nib(a.v[1] >> sh), skl2_e2m1_nib(a.v[1] >> (sh + 4u))),\n"
        "                skl2_pack_bf16x2(skl2_e2m1_nib(a.v[2] >> sh), skl2_e2m1_nib(a.v[2] >> (sh + 4u))),\n"
        "                skl2_pack_bf16x2(skl2_e2m1_nib(a.v[3] >> sh), skl2_e2m1_nib(a.v[3] >> (sh + 4u)))}};\n"
        "            skl2_u32x2 bb2 = {{\n"
        "                skl2_pack_bf16x2(skl2_e2m1_nib(b.v[0] >> sh), skl2_e2m1_nib(b.v[0] >> (sh + 4u))),\n"
        "                skl2_pack_bf16x2(skl2_e2m1_nib(b.v[1] >> sh), skl2_e2m1_nib(b.v[1] >> (sh + 4u)))}};\n"
        "            acc = skl2_sg_mma16816_bf16(lane, ab, bb2, acc, tg);\n"
        "        }\n"
        "        skl2_f32x4 d = {{fma(acc.v[0], sca0 * scb0, c.v[0]), fma(acc.v[1], sca0 * scb1, c.v[1]),\n"
        "                         fma(acc.v[2], sca1 * scb0, c.v[2]), fma(acc.v[3], sca1 * scb1, c.v[3])}};\n"
        "        return d;\n"
        "    }\n"
        "#endif\n"
        "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "    for (uint t = 0u; t < 4u; ++t) {\n        uint a0 = simd_shuffle(a.v"
        "[0], ushort(ra | t)), a1 = simd_shuffle(a.v[1], ushort(ra | t));\n       "
        " uint a2 = simd_shuffle(a.v[2], ushort(ra | t)), a3 = simd_shuffle(a.v[3"
        "], ushort(ra | t));\n        uint b00 = simd_shuffle(b.v[0], ushort(rb0 |"
        " t)), b01 = simd_shuffle(b.v[1], ushort(rb0 | t));\n        uint b10 = si"
        "md_shuffle(b.v[0], ushort(rb1 | t)), b11 = simd_shuffle(b.v[1], ushort(r"
        "b1 | t));\n        for (uint j = 0u; j < 8u; ++j) {\n            float fa0"
        " = skl2_e2m1_nib(a0), fa1 = skl2_e2m1_nib(a1), fa2 = skl2_e2m1_nib(a2), "
        "fa3 = skl2_e2m1_nib(a3);\n            float fb00 = skl2_e2m1_nib(b00), fb"
        "01 = skl2_e2m1_nib(b01), fb10 = skl2_e2m1_nib(b10), fb11 = skl2_e2m1_nib"
        "(b11);\n            acc0 = fma(fa2, fb01, fma(fa0, fb00, acc0)); acc1 = f"
        "ma(fa2, fb11, fma(fa0, fb10, acc1));\n            acc2 = fma(fa3, fb01, f"
        "ma(fa1, fb00, acc2)); acc3 = fma(fa3, fb11, fma(fa1, fb10, acc3));\n     "
        "       a0 >>= 4u; a1 >>= 4u; a2 >>= 4u; a3 >>= 4u; b00 >>= 4u; b01 >>= 4"
        "u; b10 >>= 4u; b11 >>= 4u;\n        }\n    }\n    skl2_f32x4 d = {{fma(acc0"
        ", sca0 * scb0, c.v[0]), fma(acc1, sca0 * scb1, c.v[1]), fma(acc2, sca1 *"
        " scb0, c.v[2]), fma(acc3, sca1 * scb1, c.v[3])}};\n    return d;\n}\n");
}

