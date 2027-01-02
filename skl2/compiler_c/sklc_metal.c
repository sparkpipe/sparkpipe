#include "skl2_common.h"

typedef struct MslSmemSym {
    sk_ch *vtype;
    uint32_t elem_bytes, count, offset;
} MslSmemSym;

typedef struct MslVar {
    sk_ch *cname, *vtype;
    int32_t is_uniform;
} MslVar;
typedef const MslVar *sk_cmslvar_p;

typedef struct MslCtx {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ct31 *kdef;
    sk_ct35 *img;
    Skl2Map consts;
    Skl2Map scopes[64];
    size_t scope_depth;
    Skl2Map smem, param_types, blob_offsets;
    uint32_t smem_bytes, dyn_base, var_seq;
    int32_t uses_smem, uses_dyn_smem, uses_mma, cur_line, div_depth, div_sticky;
    Skl2Buf *out;
} MslCtx;
typedef MslCtx *sk_mslctx_p;

static uint32_t msl_elem_bytes(sk_cstr vt) {
    static const struct {
        sk_ch *k;
        uint32_t b;
    } kSz[] = {
        {"u64", 8u}, {"u32x2", 8u}, {"f32x2", 8u},
        {"u32x4", 16u}, {"f32x4", 16u}, {"u32x8", 32u}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kSz); ++i) {
        if (skl2_streq(vt, kSz[i].k))
            return kSz[i].b;
    }
    return 4u;
}

static sk_cstr msl_type_name(sk_cstr vt) {
    static const struct {
        sk_ch *k, *v;
    } kTypes[] = {
        {"i32", "int"}, {"f32", "float"}, {"u64", "ulong"},
        {"u32x2", "skl2_u32x2"}, {"f32x2", "skl2_f32x2"},
        {"u32x4", "skl2_u32x4"}, {"f32x4", "skl2_f32x4"},
        {"u32x8", "skl2_u32x8"}
    };
    for (size_t i = 0u; i < ARRAY_LEN(kTypes); ++i) {
        if (skl2_streq(vt, kTypes[i].k))
            return kTypes[i].v;
    }
    return "uint";
}

static sk_cstr msl_vec_lane_type(sk_cstr vt) {
    return skl2_pipe_has("|f32x2|f32x4|", vt) ? "f32" : "u32";
}

static int32_t msl_field_idx(sk_cstr f) {
    if (f[0] != '\0' && f[1] == '\0') {
        if (f[0] == 'y')
            return 1;
        if (f[0] == 'z')
            return 2;
        if (f[0] == 'w')
            return 3;
    }
    return 0;
}

static void msl_push_scope(sk_mslctx_p mc) {
    if (mc->scope_depth >= 64u)
        skl2_fail(mc->err, "E_COMPLEXITY", mc->kdef->file, mc->cur_line,
            "Metal scope nesting exceeds 64 levels");
    skl2_map_init(&mc->scopes[mc->scope_depth++]);
}

static void msl_pop_scope(sk_mslctx_p mc) {
    SK_MF(mc->scopes[--mc->scope_depth]);
}

static sk_cmslvar_p msl_lookup(const MslCtx *mc, sk_cstr name) {
    for (size_t s = mc->scope_depth; s > 0u; --s) {
        sk_cmslvar_p v = SK_MG(mc->scopes[s - 1u], name);
        if (v)
            return v;
    }
    return NULL;
}

static int32_t msl_expr_is_uniform(const MslCtx *mc, sk_cexp e) {
    if (!e)
        return 1;
    if (e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR)
        return 1;
    if (e->kind == EXPR_IDENT) {
        if (SK_MH(mc->param_types, e->sval) || SK_MH(mc->consts, e->sval))
            return 1;
        sk_cmslvar_p v = msl_lookup(mc, e->sval);
        return v ? v->is_uniform : 0;
    }
    if (e->kind == EXPR_UN)
        return msl_expr_is_uniform(mc, e->a);
    if (e->kind == EXPR_BIN)
        return msl_expr_is_uniform(mc, e->a) && msl_expr_is_uniform(mc, e->b);
    if (e->kind == EXPR_TERNARY)
        return msl_expr_is_uniform(mc, e->a) && msl_expr_is_uniform(mc, e->b) && msl_expr_is_uniform(mc, e->c);
    if (e->kind == EXPR_CALL && e->arg_count == 0u)
        return skl2_pipe_has(
            "|ctaid_x|ctaid_y|ctaid_z|nctaid_x|nctaid_y|nctaid_z|ntid_x|ntid_y|ntid_z|warp_id|",
            e->sval);
    return 0;
}

static sk_cstr msl_bind(sk_mslctx_p mc, sk_cstr name, sk_cstr vtype, int32_t is_uniform) {
    MslVar *v = ARENA_NEW(mc->a, MslVar);
    v->cname = SKL2_ASPF(mc, "v%u_%s", ++mc->var_seq, name);
    v->vtype = vtype;
    v->is_uniform = is_uniform;
    SK_MS(mc->scopes[mc->scope_depth - 1u], name, v);
    return v->cname;
}

static int32_t msl_has_prefix(sk_cstr s, sk_cstr p) {
    return strncmp(s, p, strlen(p)) == 0;
}

static sk_cstr msl_emit_expr(sk_mslctx_p , sk_cexp , sk_cstrp);

static sk_cstr msl_fmt_int_u(
    sk_arp a, int64_t iv, uint8_t is_u64, uint8_t explicit_u, sk_cstrp out_vt) {
    int32_t wide_hi = iv > (int64_t)0xFFFFFFFFull, wide_lo = iv < -(int64_t)0x80000000ull;
    if (is_u64 || wide_hi || wide_lo) {
        if (out_vt)
            *out_vt = "u64";
        return skl2_arena_sprintf(a, "ulong(0x%" PRIx64 "ul)", (uint64_t)iv);
    }
    if (iv < 0 && !explicit_u) {
        if (out_vt)
            *out_vt = "i32";
        return skl2_arena_sprintf(a, "as_type<int>(0x%08" PRIx32 "u)", (uint32_t)iv);
    }
    if (out_vt)
        *out_vt = "u32";
    if (iv < 0)
        return skl2_arena_sprintf(a, "uint(0x%08" PRIx32 "u)", (uint32_t)iv);
    return skl2_arena_sprintf(a, "uint(%" PRIu32 "u)", (uint32_t)iv);
}

static sk_cstr msl_fmt_float(sk_arp a, double fv, sk_cstrp out_vt) {
    if (out_vt)
        *out_vt = "f32";
    if (isnan(fv))
        return "NAN";
    if (isinf(fv))
        return fv < 0.0 ? "(-INFINITY)" : "INFINITY";
    uint32_t bits = 0u;
    float f = (float)fv;
    memcpy(&bits, &f, sizeof bits);
    return skl2_arena_sprintf(a, "as_type<float>(0x%08" PRIx32 "u)", bits);
}

static sk_cstr msl_as_u64(sk_mslctx_p mc, sk_cexp e) {
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv) && mv.kind == META_INT) {
        uint64_t uv = (!mv.is_u64 && mv.explicit_u && mv.ival < 0)
            ? (uint64_t)(uint32_t)mv.ival : (uint64_t)mv.ival;
        return SKL2_ASPF(mc, "ulong(0x%" PRIx64 "ul)", uv);
    }
    sk_ch *vt = NULL, *c = msl_emit_expr(mc, e, &vt);
    if (skl2_streq(vt, "u32x2"))
        return SKL2_ASPF(mc,
            "((static_cast<ulong>(%s.v[1]) << 32u) | static_cast<ulong>(%s.v[0]))", c, c);
    if (SK_ISI32(vt))
        return SKL2_ASPF(mc, "static_cast<ulong>(static_cast<long>(static_cast<int>(%s)))", c);
    return SKL2_ASPF(mc, "static_cast<ulong>(%s)", c);
}

#define MSL_OUT(m, ...) do { skl2_buf_printf((m)->out, __VA_ARGS__); } while (0)
#include "sklc_metal_pre.h"
static sk_cstr msl_cond(sk_mslctx_p , sk_cexp);
#include "sklc_metal_calls.h"

static sk_cstr msl_emit_call(sk_mslctx_p mc, sk_cmslcall_p cl, sk_cstrp out_vt) {
    sk_cstr r = msl_call_sr_sync(mc, cl->name, out_vt);
    if (r)
        return r;
    r = msl_call_global_mem(mc, cl, out_vt);
    if (r)
        return r;
    r = msl_call_smem(mc, cl, out_vt);
    if (r)
        return r;
    r = msl_call_async_mma(mc, cl, out_vt);
    if (r)
        return r;
    r = msl_call_simd_atom(mc, cl, out_vt);
    if (r)
        return r;
    r = msl_call_alu(mc, cl, out_vt);
    if (r)
        return r;
    skl2_fail(mc->err, "E_INTRINSIC", mc->kdef->file, mc->cur_line, "unsupported Metal intrinsic '%s'", cl->name);
    return "0u";
}


static sk_cstr msl_cmp_cast_type(sk_cstr lt, sk_cstr rt) {
    if (SK_ISF32(lt) || SK_ISF32(rt))
        return "float";
    if (SK_ISU64(lt) || SK_ISU64(rt))
        return "ulong";
    return (SK_ISI32(lt) || SK_ISI32(rt)) ? "int" : "uint";
}

static sk_cstr msl_emit_bin_int(sk_mslctx_p mc, sk_cstr op, sk_cstr lt,
    sk_cstr rt, sk_cstrp out_vt) {
    (void)mc;
    if (skl2_streq(op, ">>") && SK_ISI32(lt)) {
        *out_vt = "i32";
        return "int(int(%s) >> uint(%s))";
    }
    if (skl2_pipe_has("|<<|>>|", op)) {
        *out_vt = SK_ISI32(lt) ? "i32" : "u32";
        return SK_ISI32(*out_vt) ? "int(uint(%s) %s uint(%s))" : "uint(uint(%s) %s uint(%s))";
    }
    *out_vt = (SK_ISI32(lt) || SK_ISI32(rt)) ? "i32" : "u32";
    if (SK_ISI32(*out_vt) && (skl2_pipe_has("|/|%|", op)))
        return "int(int(%s) %s int(%s))";
    return SK_ISI32(*out_vt) ? "int(uint(%s) %s uint(%s))" : "uint(uint(%s) %s uint(%s))";
}

static sk_cstr msl_emit_bin(sk_mslctx_p mc, sk_cexp e, sk_cstrp out_vt) {
    sk_ch *lt = NULL, *rt = NULL, *lc = msl_emit_expr(mc, e->a, &lt), *rc = msl_emit_expr(mc, e->b, &rt);
    sk_cstr op = e->op;
    static sk_ch *const kCmp[] = { "<", "<=", ">", ">=", "==", "!=" };
    if ((skl2_str_in_list(op, kCmp, ARRAY_LEN(kCmp)))) {
        *out_vt = "u32";
        sk_cstr ct = msl_cmp_cast_type(lt, rt);
        if (skl2_streq(ct, "ulong")) {
            lc = msl_as_u64(mc, e->a);
            rc = msl_as_u64(mc, e->b);
        }
        return SKL2_ASPF(mc, "static_cast<uint>((%s(%s) %s %s(%s)) ? 1u : 0u)", ct, lc, op, ct, rc);
    }
    if (skl2_streq(op, "&&") || skl2_streq(op, "||")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "static_cast<uint>((%s %s %s) ? 1u : 0u)",
            msl_cond(mc, e->a), op, msl_cond(mc, e->b));
    }
    if (SK_ISF32(lt) || SK_ISF32(rt)) {
        *out_vt = "f32";
        if (skl2_streq(op, "/"))
            return SKL2_ASPF(mc, "((float)(%s) * skl2_rcp((float)(%s)))", lc, rc);
        return SKL2_ASPF(mc, "(float)((float)(%s) %s (float)(%s))", lc, op, rc);
    }
    int32_t is_shf = skl2_pipe_has("|<<|>>|", op);
    if (SK_ISU64(lt) || (!is_shf && SK_ISU64(rt))) {
        *out_vt = "u64";
        sk_cstr lu = msl_as_u64(mc, e->a);
        if (is_shf)
            return SKL2_ASPF(mc, "ulong(%s %s uint(%s))", lu, op, rc);
        return SKL2_ASPF(mc, "ulong(%s %s %s)", lu, op, msl_as_u64(mc, e->b));
    }
    sk_cstr tpl = msl_emit_bin_int(mc, op, lt, rt, out_vt);
    if (skl2_streq(tpl, "int(int(%s) >> uint(%s))"))
        return SKL2_ASPF(mc, tpl, lc, rc);
    return SKL2_ASPF(mc, tpl, lc, op, rc);
}

static sk_cstr msl_cond(sk_mslctx_p mc, sk_cexp e) {
    sk_ch *vt = NULL, *s = msl_emit_expr(mc, e, &vt), *z = "0u";
    if (SK_ISF32(vt))
        z = "0.0f";
    else if (SK_ISU64(vt))
        z = "0ul";
    else if (SK_ISI32(vt))
        z = "0";
    return SKL2_ASPF(mc, "((%s) != %s)", s, z);
}

static sk_cstr msl_merge_tern_vt(sk_cstr tt, sk_cstr ft) {
    if (skl2_streq(tt, ft))
        return tt;
    if (SK_ISF32(tt) || SK_ISF32(ft))
        return "f32";
    return (SK_ISI32(tt) || SK_ISI32(ft)) ? "i32" : tt;
}

static sk_cstr msl_emit_tern(sk_mslctx_p mc, sk_cexp e, sk_cstrp out_vt) {
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e->a, &mc->consts, &mv))
        return msl_emit_expr(mc, skl2_meta_truthy(&mv) ? e->b : e->c, out_vt);
    sk_ch *tt = NULL, *ft = NULL, *cc = msl_cond(mc, e->a), *tc = msl_emit_expr(mc, e->b, &tt);
    sk_cstr fc = msl_emit_expr(mc, e->c, &ft);
    if (SK_ISU64(tt) || SK_ISU64(ft)) {
        *out_vt = "u64";
        return SKL2_ASPF(mc, "(%s ? %s : %s)", cc, msl_as_u64(mc, e->b), msl_as_u64(mc, e->c));
    }
    *out_vt = msl_merge_tern_vt(tt, ft);
    sk_cstr mt = msl_type_name(*out_vt);
    return SKL2_ASPF(mc, "(%s ? %s(%s) : %s(%s))", cc, mt, tc, mt, fc);
}

static sk_cstr msl_emit_un_or_acc(sk_mslctx_p mc, sk_cexp e, sk_cstrp out_vt) {
    if (e->kind == EXPR_FIELD || e->kind == EXPR_INDEX) {
        sk_ch *bt = NULL, *it = NULL, *bc = msl_emit_expr(mc, e->a, &bt);
        sk_cstr ic = e->kind == EXPR_FIELD
            ? SKL2_ASPF(mc, "%du", msl_field_idx(e->sval))
            : SKL2_ASPF(mc, "uint(%s)", msl_emit_expr(mc, e->b, &it));
        if (SK_ISU64(bt)) {
            *out_vt = "u32";
            return SKL2_ASPF(mc, "skl2_u64_get_lane(%s, %s)", bc, ic);
        }
        *out_vt = msl_vec_lane_type(bt);
        return SKL2_ASPF(mc, "(%s.v[%s])", bc, ic);
    }
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv))
        return mv.kind == META_FLOAT ? msl_fmt_float(mc->a, mv.fval, out_vt)
                                     : msl_fmt_int_u(mc->a, mv.ival, mv.is_u64, mv.explicit_u, out_vt);
    sk_ch *vt = NULL, *vc = msl_emit_expr(mc, e->a, &vt);
    if (E_OPEQ(e, "!")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "uint(%s ? 0u : 1u)", msl_cond(mc, e->a));
    }
    *out_vt = vt;
    if (E_OPEQ(e, "~"))
        return SKL2_ASPF(mc, "(~(%s))", vc);
    if (SK_ISF32(vt))
        return SKL2_ASPF(mc, "(-(float)(%s))", vc);
    if (SK_ISU64(vt))
        return SKL2_ASPF(mc, "ulong(0ul - ulong(%s))", vc);
    return SKL2_ASPF(mc, "%s(0u - uint(%s))", msl_type_name(vt), vc);
}

static sk_cstr msl_emit_ident(sk_mslctx_p mc, sk_cexp e, sk_cstrp out_vt) {
    sk_cmslvar_p v = msl_lookup(mc, e->sval);
    if (v) {
        *out_vt = v->vtype;
        return v->cname;
    }
    sk_cstr pt = SK_MG(mc->param_types, e->sval);
    if (pt) {
        *out_vt = pt;
        return SKL2_ASPF(mc, "p_%s", e->sval);
    }
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv))
        return mv.kind == META_FLOAT ? msl_fmt_float(mc->a, mv.fval, out_vt)
                                     : msl_fmt_int_u(mc->a, mv.ival, mv.is_u64, mv.explicit_u, out_vt);
    return NULL;
}

static sk_cstr msl_emit_expr(sk_mslctx_p mc, sk_cexp e, sk_cstrp out_vt) {
    if (e->kind == EXPR_INT)
        return msl_fmt_int_u(mc->a, e->ival, e->is_u64, e->explicit_u, out_vt);
    if (e->kind == EXPR_FLOAT)
        return msl_fmt_float(mc->a, e->fval, out_vt);
    if (e->kind == EXPR_IDENT) {
        sk_cstr id_c = msl_emit_ident(mc, e, out_vt);
        if (id_c)
            return id_c;
    }
    if (e->kind == EXPR_FIELD || e->kind == EXPR_INDEX || e->kind == EXPR_UN)
        return msl_emit_un_or_acc(mc, e, out_vt);
    if (e->kind == EXPR_TERNARY)
        return msl_emit_tern(mc, e, out_vt);
    if (e->kind == EXPR_BIN)
        return msl_emit_bin(mc, e, out_vt);
    if (e->kind == EXPR_CALL) {
        MslCall cl = { e->sval, e->args, e->arg_count };
        return msl_emit_call(mc, &cl, out_vt);
    }
    *out_vt = "u32";
    return "0u";
}

static sk_cstr msl_cast_to(sk_mslctx_p mc, sk_cexp rhs, sk_cstr dst_vt) {
    if (SK_ISU64(dst_vt))
        return msl_as_u64(mc, rhs);
    sk_ch *rvt = NULL, *rc = msl_emit_expr(mc, rhs, &rvt);
    if (skl2_streq(dst_vt, rvt))
        return rc;
    if (skl2_streq(dst_vt, "u32x4") && skl2_streq(rvt, "f32x4"))
        return SKL2_ASPF(mc, "skl2_as_u32x4(%s)", rc);
    if (skl2_streq(dst_vt, "f32x4") && skl2_streq(rvt, "u32x4"))
        return SKL2_ASPF(mc, "skl2_as_f32x4(%s)", rc);
    if (skl2_streq(dst_vt, "u32x2") && skl2_streq(rvt, "f32x2"))
        return SKL2_ASPF(mc, "skl2_as_u32x2(%s)", rc);
    if (skl2_streq(dst_vt, "f32x2") && skl2_streq(rvt, "u32x2"))
        return SKL2_ASPF(mc, "skl2_as_f32x2(%s)", rc);
    return SKL2_ASPF(mc, "static_cast<%s>(%s)", msl_type_name(dst_vt), rc);
}

static int32_t msl_try_wide_lane(sk_mslctx_p mc, sk_cstp st, sk_cstr ind) {
    if (st->e1->kind != EXPR_FIELD && st->e1->kind != EXPR_INDEX)
        return 0;
    sk_ch *bt = NULL, *bc = msl_emit_expr(mc, st->e1->a, &bt);
    if (!SK_ISU64(bt))
        return 0;
    sk_ch *it = NULL, *rt = NULL;
    sk_cstr ic = st->e1->kind == EXPR_FIELD
        ? SKL2_ASPF(mc, "%du", msl_field_idx(st->e1->sval))
        : SKL2_ASPF(mc, "uint(%s)", msl_emit_expr(mc, st->e1->b, &it));
    sk_cstr rc = msl_emit_expr(mc, st->e2, &rt);
    if (E_OPEQ(st, "=")) {
        MSL_OUT(mc, "%sskl2_u64_set_lane(%s, %s, uint(%s));\n", ind, bc, ic, rc);
        return 1;
    }
    char bop[4] = {0};
    memcpy(bop, st->op, strlen(st->op) - 1u);
    MSL_OUT(mc, "%sskl2_u64_set_lane(%s, %s, uint(skl2_u64_get_lane(%s, %s) %s uint(%s)));\n",
        ind, bc, ic, bc, ic, bop, rc);
    return 1;
}

static void msl_mark_assign_uniform(sk_mslctx_p mc, sk_cstp st) {
    sk_cexp lhs = st->e1;
    while (lhs && (lhs->kind == EXPR_FIELD || lhs->kind == EXPR_INDEX))
        lhs = lhs->a;
    if (!lhs || lhs->kind != EXPR_IDENT)
        return;
    MslVar *v = (MslVar *)msl_lookup(mc, lhs->sval);
    if (v && (mc->div_depth > 0 || mc->div_sticky > 0 || !msl_expr_is_uniform(mc, st->e2)))
        v->is_uniform = 0;
}

static void msl_emit_assign(sk_mslctx_p mc, sk_cstp st, sk_cstr ind) {
    msl_mark_assign_uniform(mc, st);
    if (msl_try_wide_lane(mc, st, ind))
        return;
    sk_ch *lt = NULL, *lc = msl_emit_expr(mc, st->e1, &lt);
    if (E_OPEQ(st, "=")) {
        MSL_OUT(mc, "%s%s = %s;\n", ind, lc, msl_cast_to(mc, st->e2, lt));
        return;
    }
    char bop[4] = {0};
    memcpy(bop, st->op, strlen(st->op) - 1u);
    Skl2Expr bin_e;
    SK_ZERO(bin_e);
    bin_e.kind = EXPR_BIN;
    bin_e.op = bop;
    bin_e.a = st->e1;
    bin_e.b = st->e2;
    MSL_OUT(mc, "%s%s = %s;\n", ind, lc, msl_cast_to(mc, &bin_e, lt));
}

static void msl_emit_stmts(sk_mslctx_p , sk_cslp , sk_cstr);

static void msl_emit_scoped_body(sk_mslctx_p mc, sk_cslp body, sk_cstr sub) {
    msl_push_scope(mc);
    msl_emit_stmts(mc, body, sub);
    msl_pop_scope(mc);
}

static void msl_emit_if_stmt(sk_mslctx_p mc, sk_cstp st, sk_cstr ind, sk_cstr sub) {
    Skl2MetaVal cv;
    if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv)) {
        sk_cslp br = skl2_meta_truthy(&cv) ? &st->body : &st->else_body;
        if (br->len > 0u) {
            MSL_OUT(mc, "%s{\n", ind);
            msl_emit_scoped_body(mc, br, sub);
            MSL_OUT(mc, "%s}\n", ind);
        }
        return;
    }
    int32_t div = !msl_expr_is_uniform(mc, st->e1);
    MSL_OUT(mc, "%sif (%s) {\n", ind, msl_cond(mc, st->e1));
    if (div)
        ++mc->div_depth;
    msl_emit_scoped_body(mc, &st->body, sub);
    if (st->else_body.len > 0u) {
        MSL_OUT(mc, "%s} else {\n", ind);
        msl_emit_scoped_body(mc, &st->else_body, sub);
    }
    if (div)
        --mc->div_depth;
    MSL_OUT(mc, "%s}\n", ind);
}

static void msl_emit_unroll_stmt(sk_mslctx_p mc, sk_cstp st, sk_cstr ind, sk_cstr sub) {
    Skl2MetaVal sv, ev, ivm;
    skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &sv);
    skl2_try_eval_meta(mc->a, st->e2, &mc->consts, &ev);
    int32_t had = SK_MH(mc->consts, st->name);
    sk_vp old = SK_MG(mc->consts, st->name);
    SK_ZERO(ivm);
    ivm.kind = META_INT;
    for (int64_t iv = sv.ival; iv < ev.ival; ++iv) {
        ivm.ival = iv;
        SK_MS(mc->consts, st->name, &ivm);
        MSL_OUT(mc, "%s{\n", ind);
        msl_emit_scoped_body(mc, &st->body, sub);
        MSL_OUT(mc, "%s}\n", ind);
    }
    if (had)
        SK_MS(mc->consts, st->name, old); else {
        skl2_map_del(&mc->consts, st->name);
    }
}



static int32_t msl_emit_leaf_stmt(sk_mslctx_p mc, sk_cstp st, sk_cstr ind) {
    if (st->kind == STMT_DECL) {
        int32_t uni = mc->div_depth == 0 && mc->div_sticky == 0 &&
            ((st->storage && skl2_streq(st->storage, "ureg")) || msl_expr_is_uniform(mc, st->e1));
        sk_ch *cn = msl_bind(mc, st->name, st->vtype, uni), *mt = msl_type_name(st->vtype);
        if (!st->e1) {
            MSL_OUT(mc, "%s%s %s = {};\n", ind, mt, cn);
        } else {
            MSL_OUT(mc, "%s%s %s = %s;\n", ind, mt, cn, msl_cast_to(mc, st->e1, st->vtype));
        }
        return 1;
    }
    if (st->kind == STMT_ASSIGN) {
        msl_emit_assign(mc, st, ind);
        return 1;
    }
    if (st->kind == STMT_EXPR) {
        sk_cstr vt = NULL;
        MSL_OUT(mc, "%s(void)(%s);\n", ind, msl_emit_expr(mc, st->e1, &vt));
        return 1;
    }
    if (st->kind == STMT_RETURN || st->kind == STMT_BREAK) {
        if (mc->div_depth > 0)
            mc->div_sticky = 1;
        MSL_OUT(mc, "%s%s;\n", ind, st->kind == STMT_RETURN ? "return" : "break");
        return 1;
    }
    return 0;
}

static void msl_emit_while_stmt(sk_mslctx_p mc, sk_cstp st, sk_cstr ind, sk_cstr sub) {
    int32_t div = !msl_expr_is_uniform(mc, st->e1);
    MSL_OUT(mc, "%swhile (%s) {\n", ind, msl_cond(mc, st->e1));
    mc->div_depth += div;
    msl_emit_scoped_body(mc, &st->body, sub);
    mc->div_depth -= div;
    MSL_OUT(mc, "%s}\n", ind);
}

static void msl_emit_for_stmt(sk_mslctx_p mc, sk_cstp st, sk_cstr ind, sk_cstr sub) {
    char sub2[136];
    snprintf(sub2, sizeof sub2, "%s    ", sub);
    MSL_OUT(mc, "%s{\n", ind);
    msl_push_scope(mc);
    int32_t l_uni = mc->div_depth == 0 && mc->div_sticky == 0 &&
        msl_expr_is_uniform(mc, st->e1) && (!st->step || msl_expr_is_uniform(mc, st->step->e2));
    sk_cstr vn = msl_bind(mc, st->name, st->vtype, l_uni);
    MSL_OUT(mc, "%s%s %s = %s;\n", sub, msl_type_name(st->vtype), vn, msl_cast_to(mc, st->e1, st->vtype));
    int32_t div = !msl_expr_is_uniform(mc, st->e2);
    MSL_OUT(mc, "%swhile (%s) {\n", sub, msl_cond(mc, st->e2));
    mc->div_depth += div;
    msl_emit_scoped_body(mc, &st->body, sub2);
    msl_emit_assign(mc, st->step, sub2);
    mc->div_depth -= div;
    MSL_OUT(mc, "%s}\n%s}\n", sub, ind);
    msl_pop_scope(mc);
}

static void msl_emit_stmts(sk_mslctx_p mc, sk_cslp stmts, sk_cstr ind) {
    char sub[128];
    snprintf(sub, sizeof sub, "%s    ", ind);
    for (size_t i = 0u; i < stmts->len; ++i) {
        sk_cstp st = stmts->items[i];
        mc->cur_line = st->line;
        if (st->kind == STMT_SHARED || msl_emit_leaf_stmt(mc, st, ind))
            continue;
        if (st->kind == STMT_IF)
            msl_emit_if_stmt(mc, st, ind, sub);
        else if (st->kind == STMT_WHILE)
            msl_emit_while_stmt(mc, st, ind, sub);
        else if (st->kind == STMT_UNROLL)
            msl_emit_unroll_stmt(mc, st, ind, sub);
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
            msl_emit_for_stmt(mc, st, ind, sub);
    }
}

static void msl_emit_param_load(sk_bfp b, sk_clparp lp, sk_cpmp pm) {
    sk_cstr name_ = lp->name;
    if (lp->is_blob)
        return;
    sk_ch *vt = lp->is_ptr ? "u64" : lp->type, *mt = msl_type_name(vt);
    uint32_t off = pm->offset;
    if (skl2_streq(vt, "u8")) {
        skl2_buf_printf(b, "    uint p_%s = uint(*reinterpret_cast<constant uchar *>(_pbuf + %uu)); (void)p_%s;\n",
            name_, off, name_);
    } else if (skl2_streq(vt, "u16")) {
        skl2_buf_printf(b, "    uint p_%s = uint(*reinterpret_cast<constant ushort *>(_pbuf + %uu)); (void)p_%s;\n",
            name_, off, name_);
    } else if (SK_ISU64(vt)) {
        skl2_buf_printf(b,
            "    ulong p_%s = ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu)) | "
            "(ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu)) << 32u); (void)p_%s;\n",
            name_, off, off + 4u, name_);
    } else if (skl2_pipe_has("|u32|i32|", vt) || SK_ISF32(vt)) {
        skl2_buf_printf(b, "    %s p_%s = *reinterpret_cast<constant %s *>(_pbuf + %uu); (void)p_%s;\n",
            mt, name_, mt, off, name_);
    } else {
        uint32_t lanes = msl_elem_bytes(vt) / 4u;
        sk_cstr lt = msl_has_prefix(vt, "f32") ? "float" : "uint";
        skl2_buf_printf(b, "    %s p_%s = {{", mt, name_);
        for (uint32_t j = 0u; j < lanes; ++j) {
            if (j > 0u)
                skl2_buf_puts(b, ", ");
            skl2_buf_printf(b, "*reinterpret_cast<constant %s *>(_pbuf + %uu)", lt, off + j * 4u);
        }
        skl2_buf_printf(b, "}}; (void)p_%s;\n", name_);
    }
}

static void msl_emit_kern_sig(const MslCtx *mc, int32_t use_spill, sk_bfp out) {
    char sn[65];
    sklc_nvrm_short_name(mc->kdef->name, sn);
    if (mc->img->max_threads > 0u)
        skl2_buf_printf(out, "[[max_total_threads_per_threadgroup(%u)]]\n", mc->img->max_threads);
    skl2_buf_printf(out, "kernel void %s(", sn);
    int32_t need_comma = 0;
    if (mc->kdef->param_count > 0u) {
        skl2_buf_puts(out, "constant uchar *_pbuf [[buffer(0)]]");
        need_comma = 1;
    }
    if (use_spill) {
        if (need_comma) { skl2_buf_puts(out, ", "); }
        skl2_buf_puts(out, "device uchar *_smem_spill [[buffer(1)]]");
        need_comma = 1;
    }
    if (mc->uses_dyn_smem) {
        if (need_comma) { skl2_buf_puts(out, ", "); }
        skl2_buf_puts(out, "threadgroup uchar *_smem_d [[threadgroup(0)]]");
        need_comma = 1;
    }
    if (need_comma)
        skl2_buf_puts(out, ", ");
    skl2_buf_puts(out,
        "uint3 _gid [[threadgroup_position_in_grid]], uint3 _ngr [[threadgroups_per_grid]], "
        "uint _tid [[thread_index_in_threadgroup]], uint3 _ntid3 [[threads_per_threadgroup]], "
        "uint _lane [[thread_index_in_simdgroup]], uint _wid [[simdgroup_index_in_threadgroup]]) {\n"
        "    const uint _ntid = _ntid3.x; (void)_gid; (void)_ngr; (void)_tid; (void)_ntid; "
        "(void)_lane; (void)_wid;\n");
}



typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ct32 *prog;
    Skl2Buf *out;
} MslProgJob;

static void msl_init_kern_ctx(sk_mslctx_p mc, const MslProgJob *job,
    sk_clkp kdef, sk_ckip img) {
    memset(mc, 0, sizeof *mc);
    mc->a = job->a;
    mc->err = job->err;
    mc->kdef = kdef;
    mc->img = img;
    mc->out = job->out;
    mc->smem_bytes = kdef->has_cluster ? 0x400u : 0u;
    skl2_map_init(&mc->consts);
    for (size_t i = 0u; i < job->prog->consts.len; ++i) {
        sk_cstr ck = job->prog->consts.order[i];
        SK_MS(mc->consts, ck, SK_MG(job->prog->consts, ck));
    }
    skl2_map_init(&mc->smem);
    skl2_map_init(&mc->param_types);
    skl2_map_init(&mc->blob_offsets);
    for (size_t p = 0u; p < kdef->param_count; ++p) {
        if (kdef->params[p].is_blob) {
            uintptr_t enc = (uintptr_t)(img->params[p].offset + 1u);
            SK_MS(mc->blob_offsets, kdef->params[p].name, (sk_vp)enc);
        } else {
            sk_cstr pt = kdef->params[p].is_ptr ? "u64" : kdef->params[p].type;
            SK_MS(mc->param_types, kdef->params[p].name, (sk_vp)pt);
        }
    }
}
static uint32_t msl_mma_tg_bytes(const MslCtx *mc, int32_t use_spill) {
    if (!mc->uses_mma || use_spill || mc->uses_dyn_smem)
        return 0u;
    uint32_t max_t = mc->img->max_threads > 0u ? mc->img->max_threads : 256u;
    if (max_t < 32u || (max_t & 31u) != 0u)
        return 0u;
    uint32_t mw = max_t / 32u;
    uint32_t need = mw * 1280u;
    uint32_t mma_base = (mc->dyn_base + 15u) & ~15u;
    return mma_base + need <= 24576u ? need : 0u;
}

static void msl_emit_mma_tg(const MslCtx *mc, uint32_t mma_bytes, sk_bfp out) {
    if (mma_bytes > 0u) {
        uint32_t max_t = mc->img->max_threads > 0u ? mc->img->max_threads : 256u;
        uint32_t mw = max_t / 32u;
        uint32_t mma_base = (mc->dyn_base + 15u) & ~15u;
        skl2_buf_printf(out,
            "#if (defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310)"
            " || defined(SKL2_TEST_SIMDGROUP_MATRIX)\n"
            "    const uint _mma_nt = _ntid3.x * _ntid3.y * _ntid3.z;\n"
            "    threadgroup uint *_mma_tg = (_wid < %uu && _mma_nt <= %uu && "
            "_mma_nt >= 32u && (_mma_nt & 31u) == 0u) ? "
            "(reinterpret_cast<threadgroup uint *>(_smem_s + %uu) + _wid * 320u) : nullptr;\n"
            "#else\n"
            "    threadgroup uint *_mma_tg = nullptr;\n"
            "#endif\n"
            "    (void)_mma_tg;\n",
            mw, max_t, mma_base);
    } else {
        skl2_buf_puts(out, "    threadgroup uint *_mma_tg = nullptr; (void)_mma_tg;\n");
    }
}

static void msl_emit_kernel(const MslProgJob *job, sk_clkp kdef, sk_ckip img) {
    sk_bfp out = job->out;
    MslCtx mc;
    msl_init_kern_ctx(&mc, job, kdef, img);
    msl_collect_stmts(&mc, &kdef->body);
    mc.dyn_base = (mc.smem_bytes + 15u) & ~15u;
    int32_t use_spill = mc.dyn_base > 24576u;
    msl_emit_kern_sig(&mc, use_spill, out);
    {
if (!(mc).uses_dyn_smem) {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_d = nullptr;\n");
    }
    uint32_t mma_b = msl_mma_tg_bytes(&mc, use_spill);
    if (use_spill) {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = nullptr;\n");
        skl2_buf_printf(out,
            "    device uchar *_smem_ovf = _smem_spill + "
            "ulong((_gid.z * _ngr.y + _gid.y) * _ngr.x + _gid.x) * %uu;\n",
            (mc).dyn_base);
    } else if ((mc).uses_smem || (mc).dyn_base > 0u || mma_b > 0u) {
        uint32_t mma_base = ((mc).dyn_base + 15u) & ~15u;
        uint32_t tot_b = mma_base + mma_b;
        skl2_buf_printf(out, "    threadgroup uint4 _smem_sv[%uu];\n", tot_b > 0u ? (tot_b + 15u) / 16u : 1u);
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = reinterpret_cast<threadgroup uchar *>(_smem_sv);\n");
        skl2_buf_puts(out, "    device uchar *_smem_ovf = nullptr;\n");
    } else {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = nullptr;\n    device uchar *_smem_ovf = nullptr;\n");
    }
    skl2_buf_printf(out,
        "    const uint _dyn_base = %uu; skl2_sm_ctx _sm = {_smem_s, _smem_d, _smem_ovf, _dyn_base}; (void)_sm;\n",
        (mc).dyn_base);
    if (mc.uses_mma)
        msl_emit_mma_tg(&mc, mma_b, out);
}
    if (kdef->param_count > 0u) {
        skl2_buf_puts(out, "    (void)_pbuf;\n");
    }
    for (size_t p = 0u; p < kdef->param_count; ++p)
        msl_emit_param_load(out, &kdef->params[p], &img->params[p]);
    msl_emit_scoped_body(&mc, &kdef->body, "    ");
    skl2_buf_puts(out, "}\n");
    SK_MF(mc.blob_offsets);
    SK_MF(mc.param_types);
    SK_MF(mc.smem);
    SK_MF(mc.consts);
}
sk_kipp sklc_compile_metal_program(sk_arp a, sk_erp err, sk_clprp prog,
    sk_bfp out_msl, sk_szp out_count) {
    *out_count = 0u;
    sk_kipp images = prog->kernel_count > 0u ? sklc_compile_program(a, err, prog, 0, out_count) : NULL;
    msl_pre_types(out_msl);
    msl_pre_bf_pack(out_msl);
    msl_pre_fp_conv(out_msl);
    msl_pre_fp_vec(out_msl);
    msl_pre_math_ops(out_msl);
    msl_pre_gmem_ld(out_msl);
    msl_pre_gmem_st(out_msl);
    msl_pre_smem_ops(out_msl);
    msl_pre_async_ops(out_msl);
    msl_pre_hmma_ops(out_msl);
    msl_pre_qmma_ops(out_msl);
    msl_pre_omma_ops(out_msl);
    msl_pre_atom_ops(out_msl);
    msl_pre_tail_ops(out_msl);
    MslProgJob job = { a, err, prog, out_msl };
    for (size_t i = 0u; i < prog->kernel_count; ++i)
        msl_emit_kernel(&job, prog->kernels[i], images[i]);
    return images;
}
