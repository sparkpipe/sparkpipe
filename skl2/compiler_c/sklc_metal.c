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
    static const struct {
        const char *k;
        uint32_t b;
    } kSz[] = {
        {"u64", 8u}, {"u32x2", 8u}, {"f32x2", 8u},
        {"u32x4", 16u}, {"f32x4", 16u}, {"u32x8", 32u}
    };
    for (size_t i = 0u; i < sizeof(kSz) / sizeof(kSz[0]); ++i) {
        if (strcmp(vt, kSz[i].k) == 0) {
            return kSz[i].b;
        }
    }
    return 4u;
}

static const char *msl_type_name(const char *vt) {
    static const struct {
        const char *k;
        const char *v;
    } kTypes[] = {
        {"i32", "int"}, {"f32", "float"}, {"u64", "ulong"},
        {"u32x2", "skl2_u32x2"}, {"f32x2", "skl2_f32x2"},
        {"u32x4", "skl2_u32x4"}, {"f32x4", "skl2_f32x4"},
        {"u32x8", "skl2_u32x8"}
    };
    for (size_t i = 0u; i < sizeof(kTypes) / sizeof(kTypes[0]); ++i) {
        if (strcmp(vt, kTypes[i].k) == 0) {
            return kTypes[i].v;
        }
    }
    return "uint";
}

static const char *msl_vec_lane_type(const char *vt) {
    if (strcmp(vt, "f32x2") == 0 || strcmp(vt, "f32x4") == 0) {
        return "f32";
    }
    return "u32";
}

static int32_t msl_field_idx(const char *f) {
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

static const MslVar *msl_lookup(const MslCtx *mc, const char *name) {
    for (size_t s = mc->scope_depth; s > 0u; --s) {
        const MslVar *v = (const MslVar *)skl2_map_get(&mc->scopes[s - 1u], name);
        if (v != NULL) {
            return v;
        }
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

static int32_t msl_has_prefix(const char *s, const char *p) {
    return strncmp(s, p, strlen(p)) == 0;
}

static const char *msl_emit_expr(MslCtx *mc, const Skl2Expr *e, const char **out_vt);

static const char *msl_fmt_int_u(
    Skl2Arena *a, int64_t iv, uint8_t is_u64, uint8_t explicit_u, const char **out_vt) {
    int32_t wide_hi = iv > (int64_t)0xFFFFFFFFull;
    int32_t wide_lo = iv < -(int64_t)0x80000000ull;
    if (is_u64 || wide_hi || wide_lo) {
        if (out_vt != NULL) {
            *out_vt = "u64";
        }
        return skl2_arena_sprintf(a, "ulong(0x%" PRIx64 "ul)", (uint64_t)iv);
    }
    if (iv < 0 && !explicit_u) {
        if (out_vt != NULL) {
            *out_vt = "i32";
        }
        return skl2_arena_sprintf(a, "as_type<int>(0x%08" PRIx32 "u)", (uint32_t)iv);
    }
    if (out_vt != NULL) {
        *out_vt = "u32";
    }
    if (iv < 0) {
        return skl2_arena_sprintf(a, "uint(0x%08" PRIx32 "u)", (uint32_t)iv);
    }
    return skl2_arena_sprintf(a, "uint(%" PRIu32 "u)", (uint32_t)iv);
}

static const char *msl_fmt_float(Skl2Arena *a, double fv, const char **out_vt) {
    if (out_vt != NULL) {
        *out_vt = "f32";
    }
    if (isnan(fv)) {
        return "NAN";
    }
    if (isinf(fv)) {
        return fv < 0.0 ? "(-INFINITY)" : "INFINITY";
    }
    uint32_t bits = 0u;
    float f = (float)fv;
    memcpy(&bits, &f, sizeof(bits));
    return skl2_arena_sprintf(a, "as_type<float>(0x%08" PRIx32 "u)", bits);
}

static const char *msl_as_u64(MslCtx *mc, const Skl2Expr *e) {
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv) && mv.kind == META_INT) {
        uint64_t uv = (!mv.is_u64 && mv.explicit_u && mv.ival < 0)
            ? (uint64_t)(uint32_t)mv.ival : (uint64_t)mv.ival;
        return skl2_arena_sprintf(mc->a, "ulong(0x%" PRIx64 "ul)", uv);
    }
    const char *vt = NULL;
    const char *c = msl_emit_expr(mc, e, &vt);
    if (strcmp(vt, "u32x2") == 0) {
        return skl2_arena_sprintf(mc->a,
            "((static_cast<ulong>(%s.v[1]) << 32u) | static_cast<ulong>(%s.v[0]))", c, c);
    }
    if (strcmp(vt, "i32") == 0) {
        return skl2_arena_sprintf(mc->a, "static_cast<ulong>(static_cast<long>(static_cast<int>(%s)))", c);
    }
    return skl2_arena_sprintf(mc->a, "static_cast<ulong>(%s)", c);
}

#include "sklc_metal_pre.h"
#include "sklc_metal_calls.h"

static const char *msl_emit_call(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    const char *r = msl_call_sr_sync(mc, cl->name, out_vt);
    if (r != NULL) { return r; }
    r = msl_call_global_mem(mc, cl, out_vt);
    if (r != NULL) { return r; }
    r = msl_call_smem(mc, cl, out_vt);
    if (r != NULL) { return r; }
    r = msl_call_async_mma(mc, cl, out_vt);
    if (r != NULL) { return r; }
    r = msl_call_simd_atom(mc, cl, out_vt);
    if (r != NULL) { return r; }
    r = msl_call_alu(mc, cl, out_vt);
    if (r != NULL) { return r; }
    skl2_fail(mc->err, "E_INTRINSIC", mc->kdef->file, mc->cur_line, "unsupported Metal intrinsic '%s'", cl->name);
    return "0u";
}

static int32_t msl_is_cmp_op(const char *op) {
    static const char *const kCmp[] = { "<", "<=", ">", ">=", "==", "!=" };
    return skl2_str_in_list(op, kCmp, sizeof(kCmp) / sizeof(kCmp[0]));
}

static const char *msl_cmp_cast_type(const char *lt, const char *rt) {
    if (strcmp(lt, "f32") == 0 || strcmp(rt, "f32") == 0) {
        return "float";
    }
    if (strcmp(lt, "u64") == 0 || strcmp(rt, "u64") == 0) {
        return "ulong";
    }
    if (strcmp(lt, "i32") == 0 || strcmp(rt, "i32") == 0) {
        return "int";
    }
    return "uint";
}

static const char *msl_emit_bin_int(MslCtx *mc, const char *op, const char *lt,
    const char *rt, const char **out_vt) {
    (void)mc;
    if (strcmp(op, ">>") == 0 && strcmp(lt, "i32") == 0) {
        *out_vt = "i32";
        return "int(int(%s) >> uint(%s))";
    }
    if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) {
        *out_vt = strcmp(lt, "i32") == 0 ? "i32" : "u32";
        return strcmp(*out_vt, "i32") == 0 ? "int(uint(%s) %s uint(%s))" : "uint(uint(%s) %s uint(%s))";
    }
    *out_vt = (strcmp(lt, "i32") == 0 || strcmp(rt, "i32") == 0) ? "i32" : "u32";
    if (strcmp(*out_vt, "i32") == 0 && (strcmp(op, "/") == 0 || strcmp(op, "%") == 0)) {
        return "int(int(%s) %s int(%s))";
    }
    return strcmp(*out_vt, "i32") == 0 ? "int(uint(%s) %s uint(%s))" : "uint(uint(%s) %s uint(%s))";
}

static const char *msl_emit_bin(MslCtx *mc, const Skl2Expr *e, const char **out_vt) {
    const char *lt = NULL;
    const char *rt = NULL;
    const char *lc = msl_emit_expr(mc, e->a, &lt);
    const char *rc = msl_emit_expr(mc, e->b, &rt);
    const char *op = e->op;
    if (msl_is_cmp_op(op)) {
        *out_vt = "u32";
        const char *ct = msl_cmp_cast_type(lt, rt);
        if (strcmp(ct, "ulong") == 0) {
            lc = msl_as_u64(mc, e->a);
            rc = msl_as_u64(mc, e->b);
        }
        return skl2_arena_sprintf(mc->a, "static_cast<uint>((%s(%s) %s %s(%s)) ? 1u : 0u)", ct, lc, op, ct, rc);
    }
    if (strcmp(op, "&&") == 0 || strcmp(op, "||") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "static_cast<uint>((bool(%s) %s bool(%s)) ? 1u : 0u)", lc, op, rc);
    }
    if (strcmp(lt, "f32") == 0 || strcmp(rt, "f32") == 0) {
        *out_vt = "f32";
        if (strcmp(op, "/") == 0) {
            return skl2_arena_sprintf(mc->a, "(float(%s) * skl2_rcp(float(%s)))", lc, rc);
        }
        return skl2_arena_sprintf(mc->a, "float(float(%s) %s float(%s))", lc, op, rc);
    }
    int32_t is_shf = strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0;
    if (strcmp(lt, "u64") == 0 || (!is_shf && strcmp(rt, "u64") == 0)) {
        *out_vt = "u64";
        const char *lu = msl_as_u64(mc, e->a);
        if (is_shf) {
            return skl2_arena_sprintf(mc->a, "ulong(%s %s uint(%s))", lu, op, rc);
        }
        return skl2_arena_sprintf(mc->a, "ulong(%s %s %s)", lu, op, msl_as_u64(mc, e->b));
    }
    const char *tpl = msl_emit_bin_int(mc, op, lt, rt, out_vt);
    if (strcmp(tpl, "int(int(%s) >> uint(%s))") == 0) {
        return skl2_arena_sprintf(mc->a, tpl, lc, rc);
    }
    return skl2_arena_sprintf(mc->a, tpl, lc, op, rc);
}

static const char *msl_merge_tern_vt(const char *tt, const char *ft) {
    if (strcmp(tt, ft) == 0) {
        return tt;
    }
    if (strcmp(tt, "f32") == 0 || strcmp(ft, "f32") == 0) {
        return "f32";
    }
    if (strcmp(tt, "i32") == 0 || strcmp(ft, "i32") == 0) {
        return "i32";
    }
    return tt;
}

static const char *msl_emit_tern(MslCtx *mc, const Skl2Expr *e, const char **out_vt) {
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e->a, &mc->consts, &mv)) {
        return msl_emit_expr(mc, skl2_meta_truthy(&mv) ? e->b : e->c, out_vt);
    }
    const char *ct = NULL;
    const char *tt = NULL;
    const char *ft = NULL;
    const char *cc = msl_emit_expr(mc, e->a, &ct);
    const char *tc = msl_emit_expr(mc, e->b, &tt);
    const char *fc = msl_emit_expr(mc, e->c, &ft);
    if (strcmp(tt, "u64") == 0 || strcmp(ft, "u64") == 0) {
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "(bool(%s) ? %s : %s)", cc, msl_as_u64(mc, e->b), msl_as_u64(mc, e->c));
    }
    *out_vt = msl_merge_tern_vt(tt, ft);
    const char *mt = msl_type_name(*out_vt);
    return skl2_arena_sprintf(mc->a, "(bool(%s) ? %s(%s) : %s(%s))", cc, mt, tc, mt, fc);
}

static const char *msl_emit_un_or_acc(MslCtx *mc, const Skl2Expr *e, const char **out_vt) {
    if (e->kind == EXPR_FIELD || e->kind == EXPR_INDEX) {
        const char *bt = NULL;
        const char *it = NULL;
        const char *bc = msl_emit_expr(mc, e->a, &bt);
        const char *ic = e->kind == EXPR_FIELD
            ? skl2_arena_sprintf(mc->a, "%du", msl_field_idx(e->sval))
            : skl2_arena_sprintf(mc->a, "uint(%s)", msl_emit_expr(mc, e->b, &it));
        if (strcmp(bt, "u64") == 0) {
            *out_vt = "u32";
            return skl2_arena_sprintf(mc->a, "skl2_u64_get_lane(%s, %s)", bc, ic);
        }
        *out_vt = msl_vec_lane_type(bt);
        return skl2_arena_sprintf(mc->a, "(%s.v[%s])", bc, ic);
    }
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv)) {
        return mv.kind == META_FLOAT ? msl_fmt_float(mc->a, mv.fval, out_vt)
                                     : msl_fmt_int_u(mc->a, mv.ival, mv.is_u64, mv.explicit_u, out_vt);
    }
    const char *vt = NULL;
    const char *vc = msl_emit_expr(mc, e->a, &vt);
    if (strcmp(e->op, "!") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "uint(bool(%s) ? 0u : 1u)", vc);
    }
    *out_vt = vt;
    if (strcmp(e->op, "~") == 0) {
        return skl2_arena_sprintf(mc->a, "(~(%s))", vc);
    }
    if (strcmp(vt, "f32") == 0) {
        return skl2_arena_sprintf(mc->a, "(-float(%s))", vc);
    }
    if (strcmp(vt, "u64") == 0) {
        return skl2_arena_sprintf(mc->a, "ulong(0ul - ulong(%s))", vc);
    }
    return skl2_arena_sprintf(mc->a, "%s(0u - uint(%s))", msl_type_name(vt), vc);
}

static const char *msl_emit_ident(MslCtx *mc, const Skl2Expr *e, const char **out_vt) {
    const MslVar *v = msl_lookup(mc, e->sval);
    if (v != NULL) {
        *out_vt = v->vtype;
        return v->cname;
    }
    const char *pt = (const char *)skl2_map_get(&mc->param_types, e->sval);
    if (pt != NULL) {
        *out_vt = pt;
        return skl2_arena_sprintf(mc->a, "p_%s", e->sval);
    }
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv)) {
        return mv.kind == META_FLOAT ? msl_fmt_float(mc->a, mv.fval, out_vt)
                                     : msl_fmt_int_u(mc->a, mv.ival, mv.is_u64, mv.explicit_u, out_vt);
    }
    return NULL;
}

static const char *msl_emit_expr(MslCtx *mc, const Skl2Expr *e, const char **out_vt) {
    if (e->kind == EXPR_INT) {
        return msl_fmt_int_u(mc->a, e->ival, e->is_u64, e->explicit_u, out_vt);
    }
    if (e->kind == EXPR_FLOAT) {
        return msl_fmt_float(mc->a, e->fval, out_vt);
    }
    if (e->kind == EXPR_IDENT) {
        const char *id_c = msl_emit_ident(mc, e, out_vt);
        if (id_c != NULL) {
            return id_c;
        }
    }
    if (e->kind == EXPR_FIELD || e->kind == EXPR_INDEX || e->kind == EXPR_UN) {
        return msl_emit_un_or_acc(mc, e, out_vt);
    }
    if (e->kind == EXPR_TERNARY) {
        return msl_emit_tern(mc, e, out_vt);
    }
    if (e->kind == EXPR_BIN) {
        return msl_emit_bin(mc, e, out_vt);
    }
    if (e->kind == EXPR_CALL) {
        MslCall cl = { e->sval, e->args, e->arg_count };
        return msl_emit_call(mc, &cl, out_vt);
    }
    *out_vt = "u32";
    return "0u";
}

static const char *msl_cast_to(MslCtx *mc, const Skl2Expr *rhs, const char *dst_vt) {
    if (strcmp(dst_vt, "u64") == 0) {
        return msl_as_u64(mc, rhs);
    }
    const char *rvt = NULL;
    const char *rc = msl_emit_expr(mc, rhs, &rvt);
    if (strcmp(dst_vt, rvt) == 0) {
        return rc;
    }
    if (strcmp(dst_vt, "u32x4") == 0 && strcmp(rvt, "f32x4") == 0) {
        return skl2_arena_sprintf(mc->a, "skl2_as_u32x4(%s)", rc);
    }
    if (strcmp(dst_vt, "f32x4") == 0 && strcmp(rvt, "u32x4") == 0) {
        return skl2_arena_sprintf(mc->a, "skl2_as_f32x4(%s)", rc);
    }
    if (strcmp(dst_vt, "u32x2") == 0 && strcmp(rvt, "f32x2") == 0) {
        return skl2_arena_sprintf(mc->a, "skl2_as_u32x2(%s)", rc);
    }
    if (strcmp(dst_vt, "f32x2") == 0 && strcmp(rvt, "u32x2") == 0) {
        return skl2_arena_sprintf(mc->a, "skl2_as_f32x2(%s)", rc);
    }
    return skl2_arena_sprintf(mc->a, "static_cast<%s>(%s)", msl_type_name(dst_vt), rc);
}

static int32_t msl_try_wide_lane(MslCtx *mc, const Skl2Stmt *st, const char *ind) {
    if (st->e1->kind != EXPR_FIELD && st->e1->kind != EXPR_INDEX) {
        return 0;
    }
    const char *bt = NULL;
    const char *bc = msl_emit_expr(mc, st->e1->a, &bt);
    if (strcmp(bt, "u64") != 0) {
        return 0;
    }
    const char *it = NULL;
    const char *rt = NULL;
    const char *ic = st->e1->kind == EXPR_FIELD
        ? skl2_arena_sprintf(mc->a, "%du", msl_field_idx(st->e1->sval))
        : skl2_arena_sprintf(mc->a, "uint(%s)", msl_emit_expr(mc, st->e1->b, &it));
    const char *rc = msl_emit_expr(mc, st->e2, &rt);
    if (strcmp(st->op, "=") == 0) {
        skl2_buf_printf(mc->out, "%sskl2_u64_set_lane(%s, %s, uint(%s));\n", ind, bc, ic, rc);
        return 1;
    }
    char bop[4] = {0};
    memcpy(bop, st->op, strlen(st->op) - 1u);
    skl2_buf_printf(mc->out, "%sskl2_u64_set_lane(%s, %s, uint(skl2_u64_get_lane(%s, %s) %s uint(%s)));\n",
        ind, bc, ic, bc, ic, bop, rc);
    return 1;
}

static void msl_emit_assign(MslCtx *mc, const Skl2Stmt *st, const char *ind) {
    if (msl_try_wide_lane(mc, st, ind)) {
        return;
    }
    const char *lt = NULL;
    const char *lc = msl_emit_expr(mc, st->e1, &lt);
    if (strcmp(st->op, "=") == 0) {
        skl2_buf_printf(mc->out, "%s%s = %s;\n", ind, lc, msl_cast_to(mc, st->e2, lt));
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
    skl2_buf_printf(mc->out, "%s%s = %s;\n", ind, lc, msl_cast_to(mc, &bin_e, lt));
}

static void msl_emit_stmts(MslCtx *mc, const Skl2StmtList *stmts, const char *ind);

static void msl_emit_scoped_body(MslCtx *mc, const Skl2StmtList *body, const char *sub) {
    msl_push_scope(mc);
    msl_emit_stmts(mc, body, sub);
    msl_pop_scope(mc);
}

static void msl_emit_if_stmt(MslCtx *mc, const Skl2Stmt *st, const char *ind, const char *sub) {
    Skl2MetaVal cv;
    if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv)) {
        const Skl2StmtList *br = skl2_meta_truthy(&cv) ? &st->body : &st->else_body;
        if (br->len > 0u) {
            skl2_buf_printf(mc->out, "%s{\n", ind);
            msl_emit_scoped_body(mc, br, sub);
            skl2_buf_printf(mc->out, "%s}\n", ind);
        }
        return;
    }
    const char *ct = NULL;
    skl2_buf_printf(mc->out, "%sif (bool(%s)) {\n", ind, msl_emit_expr(mc, st->e1, &ct));
    msl_emit_scoped_body(mc, &st->body, sub);
    if (st->else_body.len > 0u) {
        skl2_buf_printf(mc->out, "%s} else {\n", ind);
        msl_emit_scoped_body(mc, &st->else_body, sub);
    }
    skl2_buf_printf(mc->out, "%s}\n", ind);
}

static void msl_emit_unroll_stmt(MslCtx *mc, const Skl2Stmt *st, const char *ind, const char *sub) {
    Skl2MetaVal sv;
    Skl2MetaVal ev;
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
        skl2_buf_printf(mc->out, "%s{\n", ind);
        msl_emit_scoped_body(mc, &st->body, sub);
        skl2_buf_printf(mc->out, "%s}\n", ind);
    }
    if (had) {
        skl2_map_set(&mc->consts, st->name, old);
    } else {
        skl2_map_del(&mc->consts, st->name);
    }
}

static void msl_emit_for_stmt(MslCtx *mc, const Skl2Stmt *st, const char *ind, const char *sub) {
    char sub2[136];
    snprintf(sub2, sizeof(sub2), "%s    ", sub);
    skl2_buf_printf(mc->out, "%s{\n", ind);
    msl_push_scope(mc);
    const char *cn = msl_bind(mc, st->name, st->vtype);
    const char *ct = NULL;
    skl2_buf_printf(mc->out, "%s%s %s = %s;\n", sub, msl_type_name(st->vtype), cn,
        msl_cast_to(mc, st->e1, st->vtype));
    skl2_buf_printf(mc->out, "%swhile (bool(%s)) {\n", sub, msl_emit_expr(mc, st->e2, &ct));
    msl_emit_scoped_body(mc, &st->body, sub2);
    msl_emit_assign(mc, st->step, sub2);
    skl2_buf_printf(mc->out, "%s}\n%s}\n", sub, ind);
    msl_pop_scope(mc);
}

static int32_t msl_emit_leaf_stmt(MslCtx *mc, const Skl2Stmt *st, const char *ind) {
    if (st->kind == STMT_DECL) {
        const char *cn = msl_bind(mc, st->name, st->vtype);
        const char *mt = msl_type_name(st->vtype);
        if (st->e1 == NULL) {
            skl2_buf_printf(mc->out, "%s%s %s = {};\n", ind, mt, cn);
        } else {
            skl2_buf_printf(mc->out, "%s%s %s = %s;\n", ind, mt, cn, msl_cast_to(mc, st->e1, st->vtype));
        }
        return 1;
    }
    if (st->kind == STMT_ASSIGN) {
        msl_emit_assign(mc, st, ind);
        return 1;
    }
    if (st->kind == STMT_EXPR) {
        const char *vt = NULL;
        skl2_buf_printf(mc->out, "%s(void)(%s);\n", ind, msl_emit_expr(mc, st->e1, &vt));
        return 1;
    }
    if (st->kind == STMT_RETURN || st->kind == STMT_BREAK) {
        skl2_buf_printf(mc->out, "%s%s;\n", ind, st->kind == STMT_RETURN ? "return" : "break");
        return 1;
    }
    return 0;
}

static void msl_emit_stmts(MslCtx *mc, const Skl2StmtList *stmts, const char *ind) {
    char sub[128];
    snprintf(sub, sizeof(sub), "%s    ", ind);
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        mc->cur_line = st->line;
        if (st->kind == STMT_SHARED) {
            continue;
        }
        if (msl_emit_leaf_stmt(mc, st, ind)) {
            continue;
        }
        if (st->kind == STMT_IF) {
            msl_emit_if_stmt(mc, st, ind, sub);
        } else if (st->kind == STMT_WHILE) {
            const char *ct = NULL;
            skl2_buf_printf(mc->out, "%swhile (bool(%s)) {\n", ind, msl_emit_expr(mc, st->e1, &ct));
            msl_emit_scoped_body(mc, &st->body, sub);
            skl2_buf_printf(mc->out, "%s}\n", ind);
        } else if (st->kind == STMT_UNROLL) {
            msl_emit_unroll_stmt(mc, st, ind, sub);
        } else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
            msl_emit_for_stmt(mc, st, ind, sub);
        }
    }
}

static void msl_emit_param_load(Skl2Buf *b, const Skl2LoweredParam *lp, const Skl2ParamMeta *pm) {
    if (lp->is_blob) {
        return;
    }
    const char *vt = lp->is_ptr ? "u64" : lp->type;
    const char *mt = msl_type_name(vt);
    uint32_t off = pm->offset;
    if (strcmp(vt, "u8") == 0) {
        skl2_buf_printf(b, "    uint p_%s = uint(*reinterpret_cast<constant uchar *>(_pbuf + %uu)); (void)p_%s;\n",
            lp->name, off, lp->name);
    } else if (strcmp(vt, "u16") == 0) {
        skl2_buf_printf(b, "    uint p_%s = uint(*reinterpret_cast<constant ushort *>(_pbuf + %uu)); (void)p_%s;\n",
            lp->name, off, lp->name);
    } else if (strcmp(vt, "u64") == 0) {
        skl2_buf_printf(b,
            "    ulong p_%s = ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu)) | "
            "(ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu)) << 32u); (void)p_%s;\n",
            lp->name, off, off + 4u, lp->name);
    } else if (strcmp(vt, "u32") == 0 || strcmp(vt, "i32") == 0 || strcmp(vt, "f32") == 0) {
        skl2_buf_printf(b, "    %s p_%s = *reinterpret_cast<constant %s *>(_pbuf + %uu); (void)p_%s;\n",
            mt, lp->name, mt, off, lp->name);
    } else {
        uint32_t lanes = msl_elem_bytes(vt) / 4u;
        const char *lt = msl_has_prefix(vt, "f32") ? "float" : "uint";
        skl2_buf_printf(b, "    %s p_%s = {{", mt, lp->name);
        for (uint32_t j = 0u; j < lanes; ++j) {
            if (j > 0u) {
                skl2_buf_puts(b, ", ");
            }
            skl2_buf_printf(b, "*reinterpret_cast<constant %s *>(_pbuf + %uu)", lt, off + j * 4u);
        }
        skl2_buf_printf(b, "}}; (void)p_%s;\n", lp->name);
    }
}

static void msl_emit_kern_sig(const MslCtx *mc, int32_t use_spill, Skl2Buf *out) {
    char sn[65];
    sklc_nvrm_short_name(mc->kdef->name, sn);
    if (mc->img->max_threads > 0u) {
        skl2_buf_printf(out, "[[max_total_threads_per_threadgroup(%u)]]\n", mc->img->max_threads);
    }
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
    if (need_comma) {
        skl2_buf_puts(out, ", ");
    }
    skl2_buf_puts(out,
        "uint3 _gid [[threadgroup_position_in_grid]], uint3 _ngr [[threadgroups_per_grid]], "
        "uint _tid [[thread_index_in_threadgroup]], uint3 _ntid3 [[threads_per_threadgroup]], "
        "uint _lane [[thread_index_in_simdgroup]], uint _wid [[simdgroup_index_in_threadgroup]]) {\n"
        "    const uint _ntid = _ntid3.x; (void)_gid; (void)_ngr; (void)_tid; (void)_ntid; "
        "(void)_lane; (void)_wid;\n");
}

static void msl_emit_kern_smem(const MslCtx *mc, int32_t use_spill, Skl2Buf *out) {
    if (!mc->uses_dyn_smem) {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_d = nullptr;\n");
    }
    if (use_spill) {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = nullptr;\n");
        skl2_buf_printf(out,
            "    device uchar *_smem_ovf = _smem_spill + "
            "ulong((_gid.z * _ngr.y + _gid.y) * _ngr.x + _gid.x) * %uu;\n",
            mc->dyn_base);
    } else if (mc->uses_smem || mc->dyn_base > 0u) {
        uint32_t nvec = mc->dyn_base > 0u ? (mc->dyn_base / 16u) : 1u;
        skl2_buf_printf(out, "    threadgroup uint4 _smem_sv[%uu];\n", nvec);
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = reinterpret_cast<threadgroup uchar *>(_smem_sv);\n");
        skl2_buf_puts(out, "    device uchar *_smem_ovf = nullptr;\n");
    } else {
        skl2_buf_puts(out, "    threadgroup uchar *_smem_s = nullptr;\n");
        skl2_buf_puts(out, "    device uchar *_smem_ovf = nullptr;\n");
    }
    skl2_buf_printf(out,
        "    const uint _dyn_base = %uu; skl2_sm_ctx _sm = {_smem_s, _smem_d, _smem_ovf, _dyn_base}; (void)_sm;\n",
        mc->dyn_base);
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2LoweredProg *prog;
    Skl2Buf *out;
} MslProgJob;

static void msl_init_kern_ctx(MslCtx *mc, const MslProgJob *job,
    const Skl2LoweredKernel *kdef, const Skl2KernelImage *img) {
    memset(mc, 0, sizeof(*mc));
    mc->a = job->a;
    mc->err = job->err;
    mc->kdef = kdef;
    mc->img = img;
    mc->out = job->out;
    mc->smem_bytes = kdef->has_cluster ? 0x400u : 0u;
    skl2_map_init(&mc->consts);
    for (size_t i = 0u; i < job->prog->consts.len; ++i) {
        const char *ck = job->prog->consts.order[i];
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
            const char *pt = kdef->params[p].is_ptr ? "u64" : kdef->params[p].type;
            skl2_map_set(&mc->param_types, kdef->params[p].name, (void *)pt);
        }
    }
}

static void msl_emit_kernel(const MslProgJob *job, const Skl2LoweredKernel *kdef, const Skl2KernelImage *img) {
    Skl2Buf *out = job->out;
    MslCtx mc;
    msl_init_kern_ctx(&mc, job, kdef, img);
    msl_collect_stmts(&mc, &kdef->body);
    mc.dyn_base = (mc.smem_bytes + 15u) & ~15u;
    int32_t use_spill = mc.dyn_base > 24576u;
    msl_emit_kern_sig(&mc, use_spill, out);
    msl_emit_kern_smem(&mc, use_spill, out);
    if (kdef->param_count > 0u) {
        skl2_buf_puts(out, "    (void)_pbuf;\n");
    }
    for (size_t p = 0u; p < kdef->param_count; ++p) {
        msl_emit_param_load(out, &kdef->params[p], &img->params[p]);
    }
    msl_emit_scoped_body(&mc, &kdef->body, "    ");
    skl2_buf_puts(out, "}\n");
    skl2_map_free(&mc.blob_offsets);
    skl2_map_free(&mc.param_types);
    skl2_map_free(&mc.smem);
    skl2_map_free(&mc.consts);
}

Skl2KernelImage **sklc_compile_metal_program(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog,
    Skl2Buf *out_msl, size_t *out_count) {
    *out_count = 0u;
    Skl2KernelImage **images = prog->kernel_count > 0u ? sklc_compile_program(a, err, prog, 0, out_count) : NULL;
    msl_emit_preamble(out_msl);
    MslProgJob job = { a, err, prog, out_msl };
    for (size_t i = 0u; i < prog->kernel_count; ++i) {
        msl_emit_kernel(&job, prog->kernels[i], images[i]);
    }
    return images;
}
