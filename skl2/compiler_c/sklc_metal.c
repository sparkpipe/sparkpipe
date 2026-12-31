#include "skl2_common.h"

typedef struct MslSmemSym {
    sk_ch *vtype;
    uint32_t elem_bytes, count, offset;
} MslSmemSym;

typedef struct MslVar {
    sk_ch *cname, *vtype;
} MslVar;

typedef struct MslCtx {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ct31 *kdef;
    sk_ct35 *img;
    Skl2Map consts;
    Skl2Map scopes[64];
    size_t scope_depth;
    Skl2Map smem, param_types;
    Skl2Map blob_offsets;
    uint32_t smem_bytes, dyn_base, var_seq;
    int32_t uses_smem, uses_dyn_smem, cur_line;
    Skl2Buf *out;
} MslCtx;

static uint32_t msl_elem_bytes(sk_ch *vt) {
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

static sk_ch *msl_type_name(sk_ch *vt) {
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

static sk_ch *msl_vec_lane_type(sk_ch *vt) {
    if (skl2_pipe_has("|f32x2|f32x4|", vt))
        return "f32";
    return "u32";
}

static int32_t msl_field_idx(sk_ch *f) {
    if (f[0] != '\0' && f[1] == '\0') {
        if (f[0] == 'y') { return 1; }
        if (f[0] == 'z') { return 2; }
        if (f[0] == 'w') { return 3; }
    }
    return 0;
}

static void msl_push_scope(MslCtx *mc) {
    if (mc->scope_depth >= 64u) {
        skl2_fail(mc->err, "E_COMPLEXITY", mc->kdef->file, mc->cur_line,
            "Metal scope nesting exceeds 64 levels");
    }
    skl2_map_init(&mc->scopes[mc->scope_depth++]);
}

static void msl_pop_scope(MslCtx *mc) {
    skl2_map_free(&mc->scopes[--mc->scope_depth]);
}

static const MslVar *msl_lookup(const MslCtx *mc, sk_ch *name) {
    for (size_t s = mc->scope_depth; s > 0u; --s) {
        const MslVar *v = skl2_map_get(&mc->scopes[s - 1u], name);
        if (v)
            return v;
    }
    return NULL;
}

static sk_ch *msl_bind(MslCtx *mc, sk_ch *name, sk_ch *vtype) {
    MslVar *v = ARENA_NEW(mc->a, MslVar);
    v->cname = SKL2_ASPF(mc, "v%u_%s", ++mc->var_seq, name);
    v->vtype = vtype;
    skl2_map_set(&mc->scopes[mc->scope_depth - 1u], name, v);
    return v->cname;
}

static int32_t msl_has_prefix(sk_ch *s, sk_ch *p) {
    return strncmp(s, p, strlen(p)) == 0;
}

static sk_ch *msl_emit_expr(MslCtx *, const Skl2Expr *, sk_ch **);

static sk_ch *msl_fmt_int_u(
    Skl2Arena *a, int64_t iv, uint8_t is_u64, uint8_t explicit_u, sk_ch **out_vt) {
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

static sk_ch *msl_fmt_float(Skl2Arena *a, double fv, sk_ch **out_vt) {
    if (out_vt)
        *out_vt = "f32";
    if (isnan(fv))
        return "NAN";
    if (isinf(fv))
        return fv < 0.0 ? "(-INFINITY)" : "INFINITY";
    uint32_t bits = 0u;
    float f = (float)fv;
    memcpy(&bits, &f, sizeof(bits));
    return skl2_arena_sprintf(a, "as_type<float>(0x%08" PRIx32 "u)", bits);
}

static sk_ch *msl_as_u64(MslCtx *mc, const Skl2Expr *e) {
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv) && mv.kind == META_INT) {
        uint64_t uv = (!mv.is_u64 && mv.explicit_u && mv.ival < 0)
            ? (uint64_t)(uint32_t)mv.ival : (uint64_t)mv.ival;
        return SKL2_ASPF(mc, "ulong(0x%" PRIx64 "ul)", uv);
    }
    sk_ch *vt = NULL, *c = msl_emit_expr(mc, e, &vt);
    if (skl2_streq(vt, "u32x2")) {
        return SKL2_ASPF(mc,
            "((static_cast<ulong>(%s.v[1]) << 32u) | static_cast<ulong>(%s.v[0]))", c, c);
    }
    if (skl2_streq(vt, "i32"))
        return SKL2_ASPF(mc, "static_cast<ulong>(static_cast<long>(static_cast<int>(%s)))", c);
    return SKL2_ASPF(mc, "static_cast<ulong>(%s)", c);
}

#define MSL_P(m, s) skl2_buf_puts((m)->out, s)
#define MSL_OUT(m, ...) do { skl2_buf_printf((m)->out, __VA_ARGS__); } while (0)
#include "sklc_metal_pre.h"
static sk_ch *msl_cond(MslCtx *, const Skl2Expr *);
#include "sklc_metal_calls.h"

static sk_ch *msl_emit_call(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *r = msl_call_sr_sync(mc, cl->name, out_vt);
    if (r) { return r; }
    r = msl_call_global_mem(mc, cl, out_vt);
    if (r) { return r; }
    r = msl_call_smem(mc, cl, out_vt);
    if (r) { return r; }
    r = msl_call_async_mma(mc, cl, out_vt);
    if (r) { return r; }
    r = msl_call_simd_atom(mc, cl, out_vt);
    if (r) { return r; }
    r = msl_call_alu(mc, cl, out_vt);
    if (r) { return r; }
    skl2_fail(mc->err, "E_INTRINSIC", mc->kdef->file, mc->cur_line, "unsupported Metal intrinsic '%s'", cl->name);
    return "0u";
}

static int32_t msl_is_cmp_op(sk_ch *op) {
    static sk_ch *const kCmp[] = { "<", "<=", ">", ">=", "==", "!=" };
    return skl2_str_in_list(op, kCmp, ARRAY_LEN(kCmp));
}

static sk_ch *msl_cmp_cast_type(sk_ch *lt, sk_ch *rt) {
    if (skl2_streq(lt, "f32") || skl2_streq(rt, "f32"))
        return "float";
    if (skl2_streq(lt, "u64") || skl2_streq(rt, "u64"))
        return "ulong";
    if (skl2_streq(lt, "i32") || skl2_streq(rt, "i32"))
        return "int";
    return "uint";
}

static sk_ch *msl_emit_bin_int(MslCtx *mc, sk_ch *op, sk_ch *lt,
    sk_ch *rt, sk_ch **out_vt) {
    (void)mc;
    if (skl2_streq(op, ">>") && skl2_streq(lt, "i32")) {
        *out_vt = "i32";
        return "int(int(%s) >> uint(%s))";
    }
    if (skl2_pipe_has("|<<|>>|", op)) {
        *out_vt = skl2_streq(lt, "i32") ? "i32" : "u32";
        return skl2_streq(*out_vt, "i32") ? "int(uint(%s) %s uint(%s))" : "uint(uint(%s) %s uint(%s))";
    }
    *out_vt = (skl2_streq(lt, "i32") || skl2_streq(rt, "i32")) ? "i32" : "u32";
    if (skl2_streq(*out_vt, "i32") && (skl2_pipe_has("|/|%|", op)))
        return "int(int(%s) %s int(%s))";
    return skl2_streq(*out_vt, "i32") ? "int(uint(%s) %s uint(%s))" : "uint(uint(%s) %s uint(%s))";
}

static sk_ch *msl_emit_bin(MslCtx *mc, const Skl2Expr *e, sk_ch **out_vt) {
    sk_ch *lt = NULL, *rt = NULL, *lc = msl_emit_expr(mc, e->a, &lt), *rc = msl_emit_expr(mc, e->b, &rt);
    sk_ch *op = e->op;
    if (msl_is_cmp_op(op)) {
        *out_vt = "u32";
        sk_ch *ct = msl_cmp_cast_type(lt, rt);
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
    if (skl2_streq(lt, "f32") || skl2_streq(rt, "f32")) {
        *out_vt = "f32";
        if (skl2_streq(op, "/"))
            return SKL2_ASPF(mc, "(float(%s) * skl2_rcp(float(%s)))", lc, rc);
        return SKL2_ASPF(mc, "float(float(%s) %s float(%s))", lc, op, rc);
    }
    int32_t is_shf = skl2_pipe_has("|<<|>>|", op);
    if (skl2_streq(lt, "u64") || (!is_shf && skl2_streq(rt, "u64"))) {
        *out_vt = "u64";
        sk_ch *lu = msl_as_u64(mc, e->a);
        if (is_shf)
            return SKL2_ASPF(mc, "ulong(%s %s uint(%s))", lu, op, rc);
        return SKL2_ASPF(mc, "ulong(%s %s %s)", lu, op, msl_as_u64(mc, e->b));
    }
    sk_ch *tpl = msl_emit_bin_int(mc, op, lt, rt, out_vt);
    if (skl2_streq(tpl, "int(int(%s) >> uint(%s))"))
        return SKL2_ASPF(mc, tpl, lc, rc);
    return SKL2_ASPF(mc, tpl, lc, op, rc);
}

static sk_ch *msl_cond(MslCtx *mc, const Skl2Expr *e) {
    sk_ch *vt = NULL, *s = msl_emit_expr(mc, e, &vt), *z = "0u";
    if (skl2_streq(vt, "f32"))
        z = "0.0f";
    else if (skl2_streq(vt, "u64"))
        z = "0ul";
    else if (skl2_streq(vt, "i32"))
        z = "0";
    return SKL2_ASPF(mc, "((%s) != %s)", s, z);
}

static sk_ch *msl_merge_tern_vt(sk_ch *tt, sk_ch *ft) {
    if (skl2_streq(tt, ft))
        return tt;
    if (skl2_streq(tt, "f32") || skl2_streq(ft, "f32"))
        return "f32";
    if (skl2_streq(tt, "i32") || skl2_streq(ft, "i32"))
        return "i32";
    return tt;
}

static sk_ch *msl_emit_tern(MslCtx *mc, const Skl2Expr *e, sk_ch **out_vt) {
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e->a, &mc->consts, &mv))
        return msl_emit_expr(mc, skl2_meta_truthy(&mv) ? e->b : e->c, out_vt);
    sk_ch *tt = NULL, *ft = NULL, *cc = msl_cond(mc, e->a), *tc = msl_emit_expr(mc, e->b, &tt);
    sk_ch *fc = msl_emit_expr(mc, e->c, &ft);
    if (skl2_streq(tt, "u64") || skl2_streq(ft, "u64")) {
        *out_vt = "u64";
        return SKL2_ASPF(mc, "(%s ? %s : %s)", cc, msl_as_u64(mc, e->b), msl_as_u64(mc, e->c));
    }
    *out_vt = msl_merge_tern_vt(tt, ft);
    sk_ch *mt = msl_type_name(*out_vt);
    return SKL2_ASPF(mc, "(%s ? %s(%s) : %s(%s))", cc, mt, tc, mt, fc);
}

static sk_ch *msl_emit_un_or_acc(MslCtx *mc, const Skl2Expr *e, sk_ch **out_vt) {
    if (e->kind == EXPR_FIELD || e->kind == EXPR_INDEX) {
        sk_ch *bt = NULL, *it = NULL, *bc = msl_emit_expr(mc, e->a, &bt);
        sk_ch *ic = e->kind == EXPR_FIELD
            ? SKL2_ASPF(mc, "%du", msl_field_idx(e->sval))
            : SKL2_ASPF(mc, "uint(%s)", msl_emit_expr(mc, e->b, &it));
        if (skl2_streq(bt, "u64")) {
            *out_vt = "u32";
            return SKL2_ASPF(mc, "skl2_u64_get_lane(%s, %s)", bc, ic);
        }
        *out_vt = msl_vec_lane_type(bt);
        return SKL2_ASPF(mc, "(%s.v[%s])", bc, ic);
    }
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv)) {
        return mv.kind == META_FLOAT ? msl_fmt_float(mc->a, mv.fval, out_vt)
                                     : msl_fmt_int_u(mc->a, mv.ival, mv.is_u64, mv.explicit_u, out_vt);
    }
    sk_ch *vt = NULL, *vc = msl_emit_expr(mc, e->a, &vt);
    if (skl2_streq(e->op, "!")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "uint(%s ? 0u : 1u)", msl_cond(mc, e->a));
    }
    *out_vt = vt;
    if (skl2_streq(e->op, "~"))
        return SKL2_ASPF(mc, "(~(%s))", vc);
    if (skl2_streq(vt, "f32"))
        return SKL2_ASPF(mc, "(-float(%s))", vc);
    if (skl2_streq(vt, "u64"))
        return SKL2_ASPF(mc, "ulong(0ul - ulong(%s))", vc);
    return SKL2_ASPF(mc, "%s(0u - uint(%s))", msl_type_name(vt), vc);
}

static sk_ch *msl_emit_ident(MslCtx *mc, const Skl2Expr *e, sk_ch **out_vt) {
    const MslVar *v = msl_lookup(mc, e->sval);
    if (v) {
        *out_vt = v->vtype;
        return v->cname;
    }
    sk_ch *pt = skl2_map_get(&mc->param_types, e->sval);
    if (pt) {
        *out_vt = pt;
        return SKL2_ASPF(mc, "p_%s", e->sval);
    }
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv)) {
        return mv.kind == META_FLOAT ? msl_fmt_float(mc->a, mv.fval, out_vt)
                                     : msl_fmt_int_u(mc->a, mv.ival, mv.is_u64, mv.explicit_u, out_vt);
    }
    return NULL;
}

static sk_ch *msl_emit_expr(MslCtx *mc, const Skl2Expr *e, sk_ch **out_vt) {
    if (e->kind == EXPR_INT)
        return msl_fmt_int_u(mc->a, e->ival, e->is_u64, e->explicit_u, out_vt);
    if (e->kind == EXPR_FLOAT)
        return msl_fmt_float(mc->a, e->fval, out_vt);
    if (e->kind == EXPR_IDENT) {
        sk_ch *id_c = msl_emit_ident(mc, e, out_vt);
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

static sk_ch *msl_cast_to(MslCtx *mc, const Skl2Expr *rhs, sk_ch *dst_vt) {
    if (skl2_streq(dst_vt, "u64"))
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

static int32_t msl_try_wide_lane(MslCtx *mc, const Skl2Stmt *st, sk_ch *ind) {
    if (st->e1->kind != EXPR_FIELD && st->e1->kind != EXPR_INDEX)
        return 0;
    sk_ch *bt = NULL, *bc = msl_emit_expr(mc, st->e1->a, &bt);
    if (!skl2_streq(bt, "u64"))
        return 0;
    sk_ch *it = NULL, *rt = NULL;
    sk_ch *ic = st->e1->kind == EXPR_FIELD
        ? SKL2_ASPF(mc, "%du", msl_field_idx(st->e1->sval))
        : SKL2_ASPF(mc, "uint(%s)", msl_emit_expr(mc, st->e1->b, &it));
    sk_ch *rc = msl_emit_expr(mc, st->e2, &rt);
    if (skl2_streq(st->op, "=")) {
        MSL_OUT(mc, "%sskl2_u64_set_lane(%s, %s, uint(%s));\n", ind, bc, ic, rc);
        return 1;
    }
    char bop[4] = {0};
    memcpy(bop, st->op, strlen(st->op) - 1u);
    MSL_OUT(mc, "%sskl2_u64_set_lane(%s, %s, uint(skl2_u64_get_lane(%s, %s) %s uint(%s)));\n",
        ind, bc, ic, bc, ic, bop, rc);
    return 1;
}

static void msl_emit_assign(MslCtx *mc, const Skl2Stmt *st, sk_ch *ind) {
    if (msl_try_wide_lane(mc, st, ind))
        return;
    sk_ch *lt = NULL, *lc = msl_emit_expr(mc, st->e1, &lt);
    if (skl2_streq(st->op, "=")) {
        MSL_OUT(mc, "%s%s = %s;\n", ind, lc, msl_cast_to(mc, st->e2, lt));
        return;
    }
    char bop[4] = {0};
    memcpy(bop, st->op, strlen(st->op) - 1u);
    Skl2Expr bin_e;
    memset(&bin_e, 0, sizeof(bin_e));
    bin_e.kind = EXPR_BIN;
    bin_e.op = bop;
    bin_e.a = st->e1;
    bin_e.b = st->e2;
    MSL_OUT(mc, "%s%s = %s;\n", ind, lc, msl_cast_to(mc, &bin_e, lt));
}

static void msl_emit_stmts(MslCtx *, sk_ct11 *, sk_ch *);

static void msl_emit_scoped_body(MslCtx *mc, sk_ct11 *body, sk_ch *sub) {
    msl_push_scope(mc);
    msl_emit_stmts(mc, body, sub);
    msl_pop_scope(mc);
}

static void msl_emit_if_stmt(MslCtx *mc, const Skl2Stmt *st, sk_ch *ind, sk_ch *sub) {
    Skl2MetaVal cv;
    if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv)) {
        sk_ct11 *br = skl2_meta_truthy(&cv) ? &st->body : &st->else_body;
        if (br->len > 0u) {
            MSL_OUT(mc, "%s{\n", ind);
            msl_emit_scoped_body(mc, br, sub);
            MSL_OUT(mc, "%s}\n", ind);
        }
        return;
    }
    MSL_OUT(mc, "%sif (%s) {\n", ind, msl_cond(mc, st->e1));
    msl_emit_scoped_body(mc, &st->body, sub);
    if (st->else_body.len > 0u) {
        MSL_OUT(mc, "%s} else {\n", ind);
        msl_emit_scoped_body(mc, &st->else_body, sub);
    }
    MSL_OUT(mc, "%s}\n", ind);
}

static void msl_emit_unroll_stmt(MslCtx *mc, const Skl2Stmt *st, sk_ch *ind, sk_ch *sub) {
    Skl2MetaVal sv, ev;
    Skl2MetaVal ivm;
    (void)skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &sv);
    (void)skl2_try_eval_meta(mc->a, st->e2, &mc->consts, &ev);
    int32_t had = skl2_map_has(&mc->consts, st->name);
    void *old = skl2_map_get(&mc->consts, st->name);
    memset(&ivm, 0, sizeof(ivm));
    ivm.kind = META_INT;
    for (int64_t iv = sv.ival; iv < ev.ival; ++iv) {
        ivm.ival = iv;
        skl2_map_set(&mc->consts, st->name, &ivm);
        MSL_OUT(mc, "%s{\n", ind);
        msl_emit_scoped_body(mc, &st->body, sub);
        MSL_OUT(mc, "%s}\n", ind);
    }
    if (had)
        skl2_map_set(&mc->consts, st->name, old); else {
        skl2_map_del(&mc->consts, st->name);
    }
}



static int32_t msl_emit_leaf_stmt(MslCtx *mc, const Skl2Stmt *st, sk_ch *ind) {
    if (st->kind == STMT_DECL) {
        sk_ch *cn = msl_bind(mc, st->name, st->vtype), *mt = msl_type_name(st->vtype);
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
        sk_ch *vt = NULL;
        MSL_OUT(mc, "%s(void)(%s);\n", ind, msl_emit_expr(mc, st->e1, &vt));
        return 1;
    }
    if (st->kind == STMT_RETURN || st->kind == STMT_BREAK) {
        MSL_OUT(mc, "%s%s;\n", ind, st->kind == STMT_RETURN ? "return" : "break");
        return 1;
    }
    return 0;
}

static void msl_emit_stmts(MslCtx *mc, sk_ct11 *stmts, sk_ch *ind) {
    char sub[128];
    snprintf(sub, sizeof(sub), "%s    ", ind);
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        mc->cur_line = st->line;
        if (st->kind == STMT_SHARED)
            continue;
        if (msl_emit_leaf_stmt(mc, st, ind))
            continue;
        if (st->kind == STMT_IF)
            msl_emit_if_stmt(mc, st, ind, sub); else if (st->kind == STMT_WHILE) {
            MSL_OUT(mc, "%swhile (%s) {\n", ind, msl_cond(mc, st->e1));
            msl_emit_scoped_body(mc, &st->body, sub);
            MSL_OUT(mc, "%s}\n", ind);
        } else if (st->kind == STMT_UNROLL)
            msl_emit_unroll_stmt(mc, st, ind, sub); else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
            {
char _i105_sub2[136];
    snprintf(_i105_sub2, sizeof(_i105_sub2), "%s    ", sub);
    MSL_OUT(mc, "%s{\n", ind);
    msl_push_scope(mc);
    sk_ch *_i105_cn = msl_bind(mc, st->name, st->vtype);
    MSL_OUT(mc, "%s%s %s = %s;\n", sub, msl_type_name(st->vtype), _i105_cn,
        msl_cast_to(mc, st->e1, st->vtype));
    MSL_OUT(mc, "%swhile (%s) {\n", sub, msl_cond(mc, st->e2));
    msl_emit_scoped_body(mc, &st->body, _i105_sub2);
    msl_emit_assign(mc, st->step, _i105_sub2);
    MSL_OUT(mc, "%s}\n%s}\n", sub, ind);
    msl_pop_scope(mc);
}
    }
}

static void msl_emit_param_load(Skl2Buf *b, sk_ct30 *lp, sk_ct33 *pm) {
    if (lp->is_blob)
        return;
    sk_ch *vt = lp->is_ptr ? "u64" : lp->type, *mt = msl_type_name(vt);
    uint32_t off = pm->offset;
    if (skl2_streq(vt, "u8")) {
        skl2_buf_printf(b, "    uint p_%s = uint(*reinterpret_cast<constant uchar *>(_pbuf + %uu)); (void)p_%s;\n",
            lp->name, off, lp->name);
    } else if (skl2_streq(vt, "u16")) {
        skl2_buf_printf(b, "    uint p_%s = uint(*reinterpret_cast<constant ushort *>(_pbuf + %uu)); (void)p_%s;\n",
            lp->name, off, lp->name);
    } else if (skl2_streq(vt, "u64")) {
        skl2_buf_printf(b,
            "    ulong p_%s = ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu)) | "
            "(ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu)) << 32u); (void)p_%s;\n",
            lp->name, off, off + 4u, lp->name);
    } else if (skl2_pipe_has("|u32|i32|", vt) || skl2_streq(vt, "f32")) {
        skl2_buf_printf(b, "    %s p_%s = *reinterpret_cast<constant %s *>(_pbuf + %uu); (void)p_%s;\n",
            mt, lp->name, mt, off, lp->name);
    } else {
        uint32_t lanes = msl_elem_bytes(vt) / 4u;
        sk_ch *lt = msl_has_prefix(vt, "f32") ? "float" : "uint";
        skl2_buf_printf(b, "    %s p_%s = {{", mt, lp->name);
        for (uint32_t j = 0u; j < lanes; ++j) {
            if (j > 0u)
                skl2_buf_puts(b, ", ");
            skl2_buf_printf(b, "*reinterpret_cast<constant %s *>(_pbuf + %uu)", lt, off + j * 4u);
        }
        skl2_buf_printf(b, "}}; (void)p_%s;\n", lp->name);
    }
}

static void msl_emit_kern_sig(const MslCtx *mc, int32_t use_spill, Skl2Buf *out) {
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

static void msl_init_kern_ctx(MslCtx *mc, const MslProgJob *job,
    sk_ct31 *kdef, sk_ct35 *img) {
    memset(mc, 0, sizeof(*mc));
    mc->a = job->a;
    mc->err = job->err;
    mc->kdef = kdef;
    mc->img = img;
    mc->out = job->out;
    mc->smem_bytes = kdef->has_cluster ? 0x400u : 0u;
    skl2_map_init(&mc->consts);
    for (size_t i = 0u; i < job->prog->consts.len; ++i) {
        sk_ch *ck = job->prog->consts.order[i];
        skl2_map_set(&mc->consts, ck, skl2_map_get(&job->prog->consts, ck));
    }
    skl2_map_init(&mc->smem);
    skl2_map_init(&mc->param_types);
    skl2_map_init(&mc->blob_offsets);
    for (size_t p = 0u; p < kdef->param_count; ++p) {
        if (kdef->params[p].is_blob) {
            uintptr_t enc = (uintptr_t)(img->params[p].offset + 1u);
            skl2_map_set(&mc->blob_offsets, kdef->params[p].name, (void *)enc);
        } else {
            sk_ch *pt = kdef->params[p].is_ptr ? "u64" : kdef->params[p].type;
            skl2_map_set(&mc->param_types, kdef->params[p].name, (void *)pt);
        }
    }
}

static void msl_emit_kernel(const MslProgJob *job, sk_ct31 *kdef, sk_ct35 *img) {
    Skl2Buf *out = job->out;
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
    if (use_spill) {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = nullptr;\n");
        skl2_buf_printf(out,
            "    device uchar *_smem_ovf = _smem_spill + "
            "ulong((_gid.z * _ngr.y + _gid.y) * _ngr.x + _gid.x) * %uu;\n",
            (mc).dyn_base);
    } else if ((mc).uses_smem || (mc).dyn_base > 0u) {
        uint32_t _i108_nvec = (mc).dyn_base > 0u ? ((mc).dyn_base / 16u) : 1u;
        skl2_buf_printf(out, "    threadgroup uint4 _smem_sv[%uu];\n", _i108_nvec);
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = reinterpret_cast<threadgroup uchar *>(_smem_sv);\n");
        skl2_buf_puts(out, "    device uchar *_smem_ovf = nullptr;\n");
    } else {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = nullptr;\n    device uchar *_smem_ovf = nullptr;\n");
    }
    skl2_buf_printf(out,
        "    const uint _dyn_base = %uu; skl2_sm_ctx _sm = {_smem_s, _smem_d, _smem_ovf, _dyn_base}; (void)_sm;\n",
        (mc).dyn_base);
}
    if (kdef->param_count > 0u) {
        skl2_buf_puts(out, "    (void)_pbuf;\n");
    }
    for (size_t p = 0u; p < kdef->param_count; ++p)
        msl_emit_param_load(out, &kdef->params[p], &img->params[p]);
    msl_emit_scoped_body(&mc, &kdef->body, "    ");
    skl2_buf_puts(out, "}\n");
    skl2_map_free(&mc.blob_offsets);
    skl2_map_free(&mc.param_types);
    skl2_map_free(&mc.smem);
    skl2_map_free(&mc.consts);
}

Skl2KernelImage **sklc_compile_metal_program(Skl2Arena *a, Skl2Err *err, sk_ct32 *prog,
    Skl2Buf *out_msl, size_t *out_count) {
    *out_count = 0u;
    Skl2KernelImage **images = prog->kernel_count > 0u ? sklc_compile_program(a, err, prog, 0, out_count) : NULL;
    msl_emit_preamble(out_msl);
    MslProgJob job = { a, err, prog, out_msl };
    for (size_t i = 0u; i < prog->kernel_count; ++i)
        msl_emit_kernel(&job, prog->kernels[i], images[i]);
    return images;
}
