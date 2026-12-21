#include "skl2_common.h"
typedef struct MslSmem { const char *elem_t; uint32_t elem_bytes, count, offset; int first, last, pinned; } MslSmem; typedef struct MslVar { const char *vtype, *cname; int uni, ssa; } MslVar;
typedef struct MslScope { Skl2Map vars; uint32_t regs; } MslScope; typedef struct MslVal { const char *code, *vtype; } MslVal;
typedef struct MslCompiler {
    Skl2Arena *a; Skl2Err *err; const Skl2LoweredKernel *kdef; Skl2Map consts, smem, blobs, seen_vars, zero_vars, nonuni; MslScope scopes[64]; size_t scope_depth;
    uint32_t smem_bytes, dyn_base, barriers, op_count, next_id, cur_regs, peak_regs, has_mma; int uses_dyn_smem, seen_dev_sync, line, stg_n, stg_ind, vwr_n, vwr_len, vwr_ind;
    const char *stg_base, *stg_addr[4], *stg_val[4], *vwr_var, *vwr_vt, *vwr_val[4]; uint64_t stg_off; Skl2Buf body;
} MslCompiler;
static void msl_flush_stg(MslCompiler *mc); static void msl_flush_vwr(MslCompiler *mc); static void msl_split_addr_off(Skl2Arena *a, const char *s, const char **ob, uint64_t *oo); static const Skl2Expr *msl_unwrap_ldg32(const MslCompiler *mc, const Skl2Expr *e, int f32, int *sys); static Skl2StmtList msl_flat_stmts(Skl2Arena *a, const Skl2Map *consts, const Skl2StmtList *sl);
static uint32_t msl_type_regs(const char *t) { return (strcmp(t, "u64") == 0 || strcmp(t, "u32x2") == 0 || strcmp(t, "f32x2") == 0) ? 2u : ((strcmp(t, "u32x4") == 0 || strcmp(t, "f32x4") == 0) ? 4u : (strcmp(t, "u32x8") == 0 ? 8u : 1u)); }
static const char *msl_ctype(const char *vt) {
    static const struct { const char *k, *v; } kMap[] = { { "u8", "uint" }, { "u16", "uint" }, { "u32", "uint" }, { "i32", "int" }, { "f32", "float" }, { "u64", "ulong" }, { "u32x2", "skl2_u32x2" }, { "f32x2", "skl2_f32x2" }, { "u32x4", "skl2_u32x4" }, { "f32x4", "skl2_f32x4" }, { "u32x8", "skl2_u32x8" }, { "void", "void" } };
    for (size_t i = 0u; i < sizeof(kMap) / sizeof(kMap[0]); ++i) if (strcmp(vt, kMap[i].k) == 0) return kMap[i].v;
    return "uint";
}
static const char *msl_vec_elem(const char *vt) { return (strcmp(vt, "f32x2") == 0 || strcmp(vt, "f32x4") == 0) ? "f32" : "u32"; }
static int msl_field_idx(const char *s) { const char *p = (s != NULL && s[0] != '\0' && s[1] == '\0') ? strchr("xyzw", s[0]) : NULL; return p != NULL ? (int)(p - "xyzw") : -1; }
static void msl_push_scope(MslCompiler *mc) { if (mc->scope_depth >= 64u) skl2_fail(mc->err, "E_COMPLEXITY", mc->kdef->file, mc->line, "MSL scope nesting exceeds 64"); mc->scopes[mc->scope_depth].regs = 0u; skl2_map_init(&mc->scopes[mc->scope_depth++].vars); }
static void msl_pop_scope(MslCompiler *mc) { if (mc->scope_depth > 0u) { if (mc->scopes[mc->scope_depth - 1u].vars.len > 0u) msl_flush_stg(mc); --mc->scope_depth; mc->cur_regs -= mc->scopes[mc->scope_depth].regs; skl2_map_free(&mc->scopes[mc->scope_depth].vars); } }
static const char *msl_bind_var(MslCompiler *mc, const char *name, const char *vtype, int uni) {
    const char *cn = skl2_map_has(&mc->seen_vars, name) ? skl2_arena_sprintf(mc->a, "v_%s_%u", name, ++mc->next_id) : skl2_arena_sprintf(mc->a, "v_%s", name);
    skl2_map_set(&mc->seen_vars, name, (void *)1); MslVar *mv = (MslVar *)skl2_arena_alloc(mc->a, sizeof(MslVar)); *mv = (MslVar){ vtype, cn, uni, 0 };
    if (!uni) { uint32_t vr = msl_type_regs(vtype); mc->scopes[mc->scope_depth - 1u].regs += vr; mc->cur_regs += vr; if (mc->cur_regs > mc->peak_regs) mc->peak_regs = mc->cur_regs; }
    skl2_map_set(&mc->scopes[mc->scope_depth - 1u].vars, name, mv); return cn;
}
static const MslVar *msl_lookup_var(const MslCompiler *mc, const char *name) { for (size_t i = mc->scope_depth; i > 0u; --i) { const MslVar *mv = (const MslVar *)skl2_map_get(&mc->scopes[i - 1u].vars, name); if (mv != NULL) return mv; } return NULL; }
static int msl_is_dev_sync(const char *n) { return strncmp(n, "atomg_", 6u) == 0 || strncmp(n, "redg_", 5u) == 0 || strncmp(n, "membar_", 7u) == 0 || strstr(n, "_sys") != NULL || strstr(n, "_gpu") != NULL || strstr(n, "_acq_") != NULL || strstr(n, "_rel_") != NULL; }
static void msl_sync_expr_cb(const Skl2Expr *e, void *ctx) { if (e->kind == EXPR_CALL && e->sval != NULL && msl_is_dev_sync(e->sval)) *(int *)ctx = 1; }
static int msl_sync_stmt_cb(const Skl2Stmt *st, void *ctx) { skl2_walk_stmt_exprs(st, 0, msl_sync_expr_cb, ctx); return *(int *)ctx; }
static int msl_loop_sync_begin(MslCompiler *mc, Skl2Stmt *const *sp, int *pds) { *pds = mc->seen_dev_sync; int bds = 0; Skl2StmtList one = { (Skl2Stmt **)sp, 1u, 0u }; (void)skl2_walk_stmts(&one, msl_sync_stmt_cb, &bds); if (bds) mc->seen_dev_sync = 1; return bds; }
static void msl_loop_sync_end(MslCompiler *mc, int pds, int bds) { mc->seen_dev_sync = pds || bds || mc->seen_dev_sync; }
static void msl_scan_expr_cb(const Skl2Expr *e, void *ctx) { MslCompiler *mc = (MslCompiler *)ctx; if (e->kind != EXPR_CALL || e->sval == NULL) return; if (strncmp(e->sval, "dyn_", 4u) == 0) mc->uses_dyn_smem = 1; if ((strcmp(e->sval, "barrier") == 0 || strcmp(e->sval, "cluster_sync") == 0) && mc->barriers < 1u) mc->barriers = 1u; }
static int msl_scan_stmt_cb(const Skl2Stmt *st, void *ctx) { ((MslCompiler *)ctx)->op_count++; skl2_walk_stmt_exprs(st, 0, msl_scan_expr_cb, ctx); return 0; }
static void msl_collect_shared(MslCompiler *mc, const Skl2StmtList *stmts) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_SHARED) {
            Skl2MetaVal mv;
            if (!skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &mv) || mv.kind != META_INT || mv.ival <= 0) skl2_fail(mc->err, "E_CONST", mc->kdef->file, st->line, "shared array '%s' size must be positive constant", st->name);
            if (!skl2_map_has(&mc->smem, st->name)) {
                uint32_t eb = msl_type_regs(st->vtype) * 4u, al = eb > 16u ? 16u : (eb > 4u ? eb : 4u); mc->smem_bytes = (mc->smem_bytes + al - 1u) / al * al;
                MslSmem *ms = (MslSmem *)skl2_arena_alloc(mc->a, sizeof(MslSmem)); *ms = (MslSmem){ st->vtype, eb, (uint32_t)mv.ival, mc->smem_bytes, -1, -1, 0 };
                skl2_map_set(&mc->smem, st->name, ms); mc->smem_bytes += ms->count * eb;
            }
        } else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) { Skl2MetaVal cv; if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv)) msl_collect_shared(mc, skl2_meta_truthy(&cv) ? &st->body : &st->else_body); else { msl_collect_shared(mc, &st->body); msl_collect_shared(mc, &st->else_body); } }
        else if (st->kind == STMT_UNROLL) {
            Skl2MetaVal sv, ev; int had = skl2_map_has(&mc->consts, st->name); void *old = skl2_map_get(&mc->consts, st->name);
            if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &sv) && skl2_try_eval_meta(mc->a, st->e2, &mc->consts, &ev) && sv.kind == META_INT && ev.kind == META_INT && ev.ival > sv.ival) { Skl2MetaVal iv = { .kind = META_INT, .ival = sv.ival }; skl2_map_set(&mc->consts, st->name, &iv); msl_collect_shared(mc, &st->body); }
            else msl_collect_shared(mc, &st->body);
            if (had) skl2_map_set(&mc->consts, st->name, old); else skl2_map_del(&mc->consts, st->name);
        } else if (skl2_stmt_has_body(st->kind)) msl_collect_shared(mc, &st->body);
    }
}
typedef struct MslSmemUse { Skl2Map *smem; int idx, addr; } MslSmemUse;
static void msl_smem_use_ec(const Skl2Expr *e, void *ctx) { MslSmemUse *u = (MslSmemUse *)ctx; if (e->kind == EXPR_CALL && e->sval != NULL && (strstr(e->sval, "_addr") != NULL || strcmp(e->sval, "ldgsts128_z") == 0 || strcmp(e->sval, "ldgsts32") == 0 || strncmp(e->sval, "ldsm_", 5u) == 0 || strcmp(e->sval, "tma_load_2d") == 0)) u->addr = 1; if (e->kind == EXPR_CALL && e->sval != NULL && strcmp(e->sval, "smem_base") == 0 && e->arg_count == 1u && e->args[0]->kind == EXPR_IDENT) { MslSmem *ms = (MslSmem *)skl2_map_get(u->smem, e->args[0]->sval); if (ms != NULL) ms->pinned = 1; } if (e->kind == EXPR_IDENT && e->sval != NULL) { MslSmem *ms = (MslSmem *)skl2_map_get(u->smem, e->sval); if (ms != NULL) { if (ms->first < 0) ms->first = u->idx; ms->last = u->idx; } } }
static int msl_smem_use_sc(const Skl2Stmt *st, void *ctx) { skl2_walk_stmt_exprs(st, 0, msl_smem_use_ec, ctx); return 0; }
static int msl_has_exit_sc(const Skl2Stmt *st, void *ctx) { if (st->kind == STMT_BREAK || st->kind == STMT_RETURN) { *(int *)ctx = 1; return 1; } return 0; }
static int msl_is_bar_st(const Skl2Stmt *st) { return st->kind == STMT_EXPR && st->e1 != NULL && st->e1->kind == EXPR_CALL && st->e1->sval != NULL && (strcmp(st->e1->sval, "barrier") == 0 || strcmp(st->e1->sval, "cluster_sync") == 0); }
static int msl_stmt_ends_bar(const Skl2Stmt *st) { if (msl_is_bar_st(st)) return 1; if ((st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR || st->kind == STMT_WHILE || st->kind == STMT_UNROLL) && st->body.len > 0u && msl_is_bar_st(st->body.items[st->body.len - 1u])) { int ex = 0; (void)skl2_walk_stmts(&st->body, msl_has_exit_sc, &ex); return !ex; } return 0; }
static void msl_pack_shared(MslCompiler *mc, const Skl2StmtList *stmts) {
    if (mc->smem.len == 0u) return;
    uint32_t *bc = (uint32_t *)skl2_arena_alloc(mc->a, (stmts->len + 1u) * sizeof(uint32_t)), peak = 0u; int npin = 0, af = -1, alst = -1; bc[0] = 0u;
    for (size_t k = 0u; k < stmts->len; ++k) { bc[k + 1u] = bc[k] + (uint32_t)msl_stmt_ends_bar(stmts->items[k]); MslSmemUse u = { &mc->smem, (int)k, 0 }; Skl2StmtList one = { stmts->items + k, 1u, 0u }; (void)skl2_walk_stmts(&one, msl_smem_use_sc, &u); if (u.addr) { if (af < 0) af = (int)k; alst = (int)k; } }
    for (size_t i = 0u; i < mc->smem.len; ++i) { MslSmem *ms = (MslSmem *)skl2_map_get(&mc->smem, mc->smem.order[i]); if (ms->pinned) { ++npin; if (af >= 0 && (ms->first < 0 || af < ms->first)) ms->first = af; if (alst > ms->last) ms->last = alst; } }
    if (npin > 1) return;
    MslSmem **ord = (MslSmem **)skl2_arena_alloc(mc->a, mc->smem.len * sizeof(MslSmem *)); size_t live = 0u;
    for (size_t i = 0u; i < mc->smem.len; ++i) { MslSmem *ms = (MslSmem *)skl2_map_get(&mc->smem, mc->smem.order[i]); if (ms->first < 0) ms->offset = 0u; else ord[live++] = ms; }
    for (size_t i = 1u; i < live; ++i) { MslSmem *cur = ord[i]; uint32_t cb = cur->count * cur->elem_bytes; size_t j = i; while (j > 0u && !ord[j - 1u]->pinned && (cur->pinned || ord[j - 1u]->count * ord[j - 1u]->elem_bytes < cb)) { ord[j] = ord[j - 1u]; --j; } ord[j] = cur; }
    for (size_t i = 0u; i < live; ++i) {
        MslSmem *u = ord[i]; uint32_t ub = u->count * u->elem_bytes, al = u->elem_bytes > 16u ? 16u : (u->elem_bytes > 4u ? u->elem_bytes : 4u), off = 0u;
        for (int moved = 1; moved;) {
            moved = 0; off = (off + al - 1u) / al * al;
            for (size_t j = 0u; j < i; ++j) {
                MslSmem *v = ord[j]; uint32_t vb = v->count * v->elem_bytes;
                if ((u->last < v->first && bc[v->first] > bc[u->last]) || (v->last < u->first && bc[u->first] > bc[v->last])) continue;
                if (off < v->offset + vb && v->offset < off + ub) { off = v->offset + vb; moved = 1; break; }
            }
        }
        u->offset = off; if (off + ub > peak) peak = off + ub;
    }
    mc->smem_bytes = peak;
}
static const char *msl_fmt_float(Skl2Arena *a, double val) {
    float fv = (float)val; uint32_t bits = 0u; memcpy(&bits, &fv, sizeof(bits));
    if (!isfinite(fv) || (bits & 0x7F800000u) == 0u) return bits == 0u ? "0.0f" : skl2_arena_sprintf(a, "as_type<float>(0x%08xu)", bits);
    char buf[64]; snprintf(buf, sizeof(buf), "%.9g", (double)fv);
    return (strchr(buf, '.') == NULL && strchr(buf, 'e') == NULL && strchr(buf, 'E') == NULL) ? skl2_arena_sprintf(a, "%s.0f", buf) : skl2_arena_sprintf(a, "%sf", buf);
}
static MslVal msl_fmt_int(Skl2Arena *a, int64_t iv, int is_u64, int explicit_u) {
    (void)explicit_u; if (is_u64) return (MslVal){ skl2_arena_sprintf(a, "%" PRIu64 "ul", (uint64_t)iv), "u64" };
    if (iv < 0) return iv < -0x80000000ll ? (iv == INT64_MIN ? (MslVal){ "0x8000000000000000ul", "u64" } : (MslVal){ skl2_arena_sprintf(a, "ulong(%" PRId64 "l)", iv), "u64" }) : (iv == -0x80000000ll ? (MslVal){ "(-2147483647 - 1)", "i32" } : (MslVal){ skl2_arena_sprintf(a, "(%" PRId64 ")", iv), "i32" });
    return iv > 0xFFFFFFFFll ? (MslVal){ skl2_arena_sprintf(a, "%" PRIu64 "ul", (uint64_t)iv), "u64" } : (MslVal){ skl2_arena_sprintf(a, "%" PRIu64 "u", (uint64_t)iv), "u32" };
}
static int msl_is_u32_lit(const char *s, size_t *out_k) { size_t n = strlen(s), k = 0u; while (k + 1u < n && s[k] >= '0' && s[k] <= '9') ++k; if (n >= 2u && k + 1u == n && s[k] == 'u') { *out_k = k; return 1; } return 0; }
static const char *msl_as_u64(Skl2Arena *a, MslVal v) {
    if (strcmp(v.vtype, "u64") == 0) return v.code; if (strcmp(v.vtype, "u32x2") == 0) return skl2_arena_sprintf(a, "skl2_u32x2_to_u64(%s)", v.code); if (strcmp(v.vtype, "i32") == 0) return skl2_arena_sprintf(a, "ulong(long(%s))", v.code);
    size_t k = 0u; if (strcmp(v.vtype, "u32") == 0 && msl_is_u32_lit(v.code, &k)) return skl2_arena_sprintf(a, "%.*sul", (int)k, v.code);
    return strcmp(msl_ctype(v.vtype), "uint") == 0 ? skl2_arena_sprintf(a, "ulong(%s)", v.code) : skl2_arena_sprintf(a, "ulong(uint(%s))", v.code);
}
static const char *msl_as_ct(Skl2Arena *a, MslVal v, const char *ct) {
    if (strcmp(msl_ctype(v.vtype), ct) == 0) return v.code; if (strncmp(ct, "skl2_", 5u) == 0) return skl2_arena_sprintf(a, "skl2_to_%s(%s)", ct + 5u, v.code);
    size_t k = 0u; if (strcmp(ct, "float") == 0 && strcmp(v.vtype, "u32") == 0 && msl_is_u32_lit(v.code, &k) && k <= 7u) return skl2_arena_sprintf(a, "%.*s.0f", (int)k, v.code);
    return strcmp(ct, "ulong") == 0 ? msl_as_u64(a, v) : skl2_arena_sprintf(a, "%s(%s)", ct, v.code);
}
static const char *msl_cast(Skl2Arena *a, MslVal v, const char *dst_vt) { return msl_as_ct(a, v, msl_ctype(dst_vt)); }
static const Skl2Expr *msl_u32_in_u64(const Skl2Expr *e) { return (e->kind == EXPR_CALL && e->arg_count == 1u && strcmp(e->sval, "u32_to_u64") == 0) ? e->args[0] : NULL; }
static MslVal msl_emit_expr(MslCompiler *mc, const Skl2Expr *e); static int msl_is_pure(const MslCompiler *mc, const Skl2Expr *e);
static const char *msl_u64_side(MslCompiler *mc, const Skl2Expr *e, MslVal v, int other_u64) { if (other_u64) { const Skl2Expr *inner = msl_u32_in_u64(e); if (inner != NULL) { MslVal iv = msl_emit_expr(mc, inner); if (strcmp(msl_ctype(iv.vtype), "uint") == 0) return iv.code; } if (strcmp(msl_ctype(v.vtype), "uint") == 0) return v.code; } return msl_as_u64(mc->a, v); }
static const char *msl_emit_cond(MslCompiler *mc, const Skl2Expr *e) {
    if (e->kind == EXPR_UN && strcmp(e->op, "!") == 0) return skl2_arena_sprintf(mc->a, "(!%s)", msl_emit_cond(mc, e->a));
    if (e->kind == EXPR_BIN) {
        const char *op = e->op;
        if (strcmp(op, "&&") == 0 || strcmp(op, "||") == 0) return skl2_arena_sprintf(mc->a, "(%s %s %s)", msl_emit_cond(mc, e->a), op, msl_emit_cond(mc, e->b));
        if (strcmp(op, "<") == 0 || strcmp(op, "<=") == 0 || strcmp(op, ">") == 0 || strcmp(op, ">=") == 0 || strcmp(op, "==") == 0 || strcmp(op, "!=") == 0) {
            MslVal l = msl_emit_expr(mc, e->a), r = msl_emit_expr(mc, e->b);
            const char *ct = (strcmp(l.vtype, "f32") == 0 || strcmp(r.vtype, "f32") == 0) ? "float" : ((strcmp(l.vtype, "u64") == 0 || strcmp(r.vtype, "u64") == 0) ? "ulong" : ((strcmp(l.vtype, "i32") == 0 || strcmp(r.vtype, "i32") == 0) ? "int" : "uint"));
            if (strcmp(ct, "ulong") == 0) {
                int lu = strcmp(l.vtype, "u64") == 0 && msl_u32_in_u64(e->a) == NULL, ru = strcmp(r.vtype, "u64") == 0 && msl_u32_in_u64(e->b) == NULL;
                return skl2_arena_sprintf(mc->a, "(%s %s %s)", msl_u64_side(mc, e->a, l, ru), op, msl_u64_side(mc, e->b, r, lu || !ru));
            }
            return skl2_arena_sprintf(mc->a, "(%s %s %s)", msl_as_ct(mc->a, l, ct), op, msl_as_ct(mc->a, r, ct));
        }
    }
    return skl2_arena_sprintf(mc->a, "((%s) != 0)", msl_emit_expr(mc, e).code);
}
static MslVal msl_emit_bin(MslCompiler *mc, const Skl2Expr *e) {
    const char *op = e->op;
    if (strcmp(op, "<") == 0 || strcmp(op, "<=") == 0 || strcmp(op, ">") == 0 || strcmp(op, ">=") == 0 || strcmp(op, "==") == 0 || strcmp(op, "!=") == 0 || strcmp(op, "&&") == 0 || strcmp(op, "||") == 0)
        return (MslVal){ skl2_arena_sprintf(mc->a, "uint%s", msl_emit_cond(mc, e)), "u32" };
    MslVal l = msl_emit_expr(mc, e->a), r = msl_emit_expr(mc, e->b);
    if (strcmp(l.vtype, "f32") == 0 || strcmp(r.vtype, "f32") == 0) {
        const char *lc = msl_as_ct(mc->a, l, "float"), *rc = msl_as_ct(mc->a, r, "float");
        if (strcmp(op, "/") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, "(%s * skl2_rcp(%s))", lc, rc), "f32" };
        if (strcmp(op, "+") == 0 || strcmp(op, "-") == 0) {
            int sub = op[0] == '-';
            if (e->a->kind == EXPR_BIN && strcmp(e->a->op, "*") == 0 && strcmp(l.vtype, "f32") == 0)
                return (MslVal){ skl2_arena_sprintf(mc->a, "fma(%s, %s, %s%s)", msl_as_ct(mc->a, msl_emit_expr(mc, e->a->a), "float"), msl_as_ct(mc->a, msl_emit_expr(mc, e->a->b), "float"), sub ? "-" : "", rc), "f32" };
            if (e->b->kind == EXPR_BIN && strcmp(e->b->op, "*") == 0 && strcmp(r.vtype, "f32") == 0)
                return (MslVal){ skl2_arena_sprintf(mc->a, "fma(%s%s, %s, %s)", sub ? "-" : "", msl_as_ct(mc->a, msl_emit_expr(mc, e->b->a), "float"), msl_as_ct(mc->a, msl_emit_expr(mc, e->b->b), "float"), lc), "f32" };
        }
        return (MslVal){ skl2_arena_sprintf(mc->a, "(%s %s %s)", lc, op, rc), "f32" };
    }
    if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) {
        Skl2MetaVal smv;
        int u64 = strcmp(l.vtype, "u64") == 0, cs = skl2_try_eval_meta(mc->a, e->b, &mc->consts, &smv) && smv.kind == META_INT;
        if (cs && ((uint32_t)smv.ival & (u64 ? 63u : 31u)) == 0u) return u64 ? l : (strcmp(op, ">>") == 0 && strcmp(l.vtype, "i32") == 0 ? l : (MslVal){ msl_as_ct(mc->a, l, "uint"), "u32" });
        const char *rc = cs ? skl2_arena_sprintf(mc->a, u64 ? "%uul" : "%uu", (uint32_t)smv.ival & (u64 ? 63u : 31u)) : (u64 ? skl2_arena_sprintf(mc->a, "ulong(%s & 63u)", msl_as_ct(mc->a, r, "uint")) : skl2_arena_sprintf(mc->a, "(%s & 31u)", msl_as_ct(mc->a, r, "uint")));
        if (u64) return (MslVal){ skl2_arena_sprintf(mc->a, "(%s %s %s)", l.code, op, rc), "u64" };
        if (strcmp(op, ">>") == 0 && strcmp(l.vtype, "i32") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, "(%s >> %s)", l.code, rc), "i32" };
        return (MslVal){ skl2_arena_sprintf(mc->a, "(%s %s %s)", msl_as_ct(mc->a, l, "uint"), op, rc), "u32" };
    }
    if (strcmp(l.vtype, "u64") == 0 || strcmp(r.vtype, "u64") == 0) {
        int lu = strcmp(l.vtype, "u64") == 0 && msl_u32_in_u64(e->a) == NULL, ru = strcmp(r.vtype, "u64") == 0 && msl_u32_in_u64(e->b) == NULL;
        const char *lc = msl_u64_side(mc, e->a, l, ru), *rc = msl_u64_side(mc, e->b, r, lu || !ru);
        if ((strcmp(op, "+") == 0 || strcmp(op, "|") == 0 || strcmp(op, "^") == 0) && (strcmp(rc, "0ul") == 0 || strcmp(rc, "0u") == 0)) return (MslVal){ msl_as_u64(mc->a, l), "u64" };
        if (strcmp(op, "*") == 0 && (strcmp(rc, "1ul") == 0 || strcmp(rc, "1u") == 0)) return (MslVal){ msl_as_u64(mc->a, l), "u64" };
        return (MslVal){ skl2_arena_sprintf(mc->a, "(%s %s %s)", lc, op, rc), "u64" };
    }
    if (strcmp(l.vtype, "i32") == 0 || strcmp(r.vtype, "i32") == 0) {
        if (strcmp(op, "+") == 0 || strcmp(op, "-") == 0 || strcmp(op, "*") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, "int(%s %s %s)", msl_as_ct(mc->a, l, "uint"), op, msl_as_ct(mc->a, r, "uint")), "i32" };
        return (MslVal){ skl2_arena_sprintf(mc->a, "(%s %s %s)", msl_as_ct(mc->a, l, "int"), op, msl_as_ct(mc->a, r, "int")), "i32" };
    }
    const char *lc = msl_as_ct(mc->a, l, "uint"), *rc = msl_as_ct(mc->a, r, "uint");
    if ((strcmp(op, "+") == 0 || strcmp(op, "-") == 0 || strcmp(op, "|") == 0 || strcmp(op, "^") == 0) && strcmp(rc, "0u") == 0) return (MslVal){ lc, "u32" };
    if ((strcmp(op, "+") == 0 || strcmp(op, "|") == 0 || strcmp(op, "^") == 0) && strcmp(lc, "0u") == 0) return (MslVal){ rc, "u32" };
    if (strcmp(op, "*") == 0) { if (strcmp(rc, "1u") == 0) return (MslVal){ lc, "u32" }; if (strcmp(lc, "1u") == 0) return (MslVal){ rc, "u32" }; if ((strcmp(rc, "0u") == 0 && msl_is_pure(mc, e->a)) || (strcmp(lc, "0u") == 0 && msl_is_pure(mc, e->b))) return (MslVal){ "0u", "u32" }; }
    return (MslVal){ skl2_arena_sprintf(mc->a, "(%s %s %s)", lc, op, rc), "u32" };
}
static int msl_try_sr_or_bar_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, size_t argc, MslVal *out) {
    (void)args;
    static const struct { const char *n, *c, *t; } kZeroArg[] = {
        { "ctaid_x", "_gid.x", "u32" }, { "ctaid_y", "_gid.y", "u32" }, { "ctaid_z", "_gid.z", "u32" }, { "tid_x", "_tid", "u32" }, { "lane_id", "_lane", "u32" }, { "warp_id", "_wid", "u32" },
        { "ntid_x", "_ntid.x", "u32" }, { "ntid_y", "_ntid.y", "u32" }, { "grid_x", "_ngroups.x", "u32" }, { "grid_y", "_ngroups.y", "u32" }, { "globaltimer_u64", "0ul", "u64" }, { "dyn_smem_base", "_dbase", "u32" } };
    for (size_t i = 0u; argc == 0u && i < sizeof(kZeroArg) / sizeof(kZeroArg[0]); ++i)
        if (strcmp(name, kZeroArg[i].n) == 0) { *out = (MslVal){ kZeroArg[i].c, kZeroArg[i].t }; return 1; }
    static const char *const kNoops[] = { "acqbulk", "pdl_wait", "preexit", "pdl_release", "ldgdepbar", "depbar_le", "prefetch_l2", "errbar", "cctl_ivall", "nanosleep" };
    if (skl2_str_in_list(name, kNoops, sizeof(kNoops) / sizeof(kNoops[0]))) { for (size_t a = 0u; a < argc; ++a) (void)msl_emit_expr(mc, args[a]); *out = (MslVal){ "0u", "u32" }; return 1; }
    if (strcmp(name, "warpsync") == 0) { *out = (MslVal){ "(simdgroup_barrier(mem_flags::mem_threadgroup), 0u)", "u32" }; return 1; }
    if (strcmp(name, "barrier") == 0 || strcmp(name, "cluster_sync") == 0) {
        int dev = mc->seen_dev_sync || strcmp(name, "cluster_sync") == 0; if (dev) mc->seen_dev_sync = 0;
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "(threadgroup_barrier(%s), 0u)", dev ? "mem_flags::mem_threadgroup | mem_flags::mem_device" : "mem_flags::mem_threadgroup"), "u32" }; return 1;
    }
    if (strncmp(name, "membar_", 7u) == 0) { *out = (MslVal){ "(skl2_fence_dev(), 0u)", "u32" }; return 1; }
    return 0;
}
static int msl_try_gmem_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, MslVal *out) {
    static const struct { const char *n, *vt, *fn; int acq; } kLoads[] = {
        { "ldg256_stream", "u32x8", "skl2_ldg256", 0 }, { "ldg256_persist", "u32x8", "skl2_ldg256", 0 }, { "ldg256_default", "u32x8", "skl2_ldg256", 0 }, { "ldg256_sys", "u32x8", "skl2_ldg256", 0 }, { "ldg128_stream", "u32x4", "skl2_ldg128", 0 }, { "ldg128_persist", "u32x4", "skl2_ldg128", 0 }, { "ldg128_sys", "u32x4", "skl2_ldg128", 0 }, { "ldg64_stream", "u32x2", "skl2_ldg64", 0 },
        { "ldg64_persist", "u32x2", "skl2_ldg64", 0 }, { "ldg64_u64", "u64", "skl2_ldg64_u64", 0 }, { "ldg64_sys", "u64", "skl2_ldg64_u64", 0 }, { "ldg64_gpu", "u64", "skl2_ldg64_u64", 0 }, { "ldg64_acq_sys", "u64", "skl2_ldg64_acq", 1 }, { "ldg64_acq_gpu", "u64", "skl2_ldg64_acq", 1 }, { "ldg32_stream", "u32", "skl2_ldg32", 0 }, { "ldg32_persist", "u32", "skl2_ldg32", 0 },
        { "ldg32_sys", "u32", "skl2_ldg32", 0 }, { "ldg32_acq_sys", "u32", "skl2_ldg32_acq", 1 }, { "ldg16_stream", "u32", "skl2_ldg16", 0 }, { "ldg16_persist", "u32", "skl2_ldg16", 0 }, { "ldg16_sys", "u32", "skl2_ldg16", 0 }, { "ldg8_stream", "u32", "skl2_ldg8", 0 }, { "ldg8_persist", "u32", "skl2_ldg8", 0 }, { "ldg8_sys", "u32", "skl2_ldg8", 0 } };
    for (size_t i = 0u; i < sizeof(kLoads) / sizeof(kLoads[0]); ++i)
        if (strcmp(name, kLoads[i].n) == 0) { *out = (MslVal){ skl2_arena_sprintf(mc->a, "%s(%s)", kLoads[i].fn, msl_as_u64(mc->a, msl_emit_expr(mc, args[0]))), kLoads[i].vt }; return 1; }
    static const struct { const char *n; uint32_t nb; int rel; } kStores[] = {
        { "stg256", 32u, 0 }, { "stg256_sys", 32u, 0 }, { "stg128", 16u, 0 }, { "stg128_stream", 16u, 0 }, { "stg128_sys", 16u, 0 }, { "stg64", 8u, 0 }, { "stg64_sys", 8u, 0 }, { "stg64_gpu", 8u, 0 }, { "stg64_rel_sys", 8u, 1 },
        { "stg64_rel_gpu", 8u, 1 }, { "stg32", 4u, 0 }, { "stg32_stream", 4u, 0 }, { "stg32_sys", 4u, 0 }, { "stg32_rel_sys", 4u, 1 }, { "stg16", 2u, 0 }, { "stg16_sys", 2u, 0 }, { "stg8", 1u, 0 }, { "stg8_sys", 1u, 0 } };
    for (size_t i = 0u; i < sizeof(kStores) / sizeof(kStores[0]); ++i)
        if (strcmp(name, kStores[i].n) == 0) {
            const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, args[0])), *rel = kStores[i].rel ? "skl2_fence_dev(), " : "", *call = NULL;
            MslVal v = msl_emit_expr(mc, args[1]);
            if (kStores[i].nb == 1u) call = skl2_arena_sprintf(mc->a, "skl2_stg8(%s, %s)", ac, msl_as_ct(mc->a, v, "uint"));
            else if (kStores[i].nb == 2u) call = skl2_arena_sprintf(mc->a, "skl2_stg16(%s, %s)", ac, msl_as_ct(mc->a, v, "uint"));
            else if (kStores[i].nb == 4u) call = strcmp(v.vtype, "f32") == 0 ? skl2_arena_sprintf(mc->a, "skl2_stg32_f32(%s, %s)", ac, v.code) : skl2_arena_sprintf(mc->a, "skl2_stg32_u32(%s, %s)", ac, msl_as_ct(mc->a, v, "uint"));
            else if (kStores[i].nb == 8u) call = strcmp(v.vtype, "u32x2") == 0 ? skl2_arena_sprintf(mc->a, "skl2_stg64_u32x2(%s, %s)", ac, v.code) : (strcmp(v.vtype, "f32x2") == 0 ? skl2_arena_sprintf(mc->a, "skl2_stg64_f32x2(%s, %s)", ac, v.code) : skl2_arena_sprintf(mc->a, "skl2_stg64_u64(%s, %s)", ac, msl_as_u64(mc->a, v)));
            else if (kStores[i].nb == 16u) call = strcmp(v.vtype, "f32x4") == 0 ? skl2_arena_sprintf(mc->a, "skl2_stg128_f32x4(%s, %s)", ac, v.code) : skl2_arena_sprintf(mc->a, "skl2_stg128_u32x4(%s, %s)", ac, v.code);
            else call = skl2_arena_sprintf(mc->a, "skl2_stg256_u32x8(%s, %s)", ac, v.code);
            *out = (MslVal){ skl2_arena_sprintf(mc->a, "(%s%s, 0u)", rel, call), "u32" }; return 1;
        }
    return 0;
}
static MslSmem *msl_req_smem(MslCompiler *mc, const Skl2Expr *arg, const char *op) {
    MslSmem *ms = (arg != NULL && arg->kind == EXPR_IDENT) ? (MslSmem *)skl2_map_get(&mc->smem, arg->sval) : NULL;
    if (ms == NULL) skl2_fail(mc->err, "E_UNDEF", mc->kdef->file, mc->line, "%s expects shared array name", op);
    return ms;
}
static int msl_try_smem_named_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, MslVal *out) {
    if (strcmp(name, "smem_base") == 0) { MslSmem *ms = msl_req_smem(mc, args[0], name); *out = (MslVal){ skl2_arena_sprintf(mc->a, "%uu", ms->offset), "u32" }; return 1; }
    if (strcmp(name, "cluster_lds32") == 0) {
        MslSmem *ms = msl_req_smem(mc, args[0], name);
        const char *rk = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint"), *ic = msl_as_ct(mc->a, msl_emit_expr(mc, args[2]), "uint"), *ct = msl_ctype(ms->elem_t);
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "((%s == 0u) ? (*(threadgroup %s *)(_sm_st + (%uu + %s * %uu))) : %s(0))", rk, ct, ms->offset, ic, ms->elem_bytes, ct), ms->elem_t }; return 1;
    }
    if (strcmp(name, "lds32") == 0 || strcmp(name, "lds64") == 0 || strcmp(name, "lds128") == 0) {
        MslSmem *ms = msl_req_smem(mc, args[0], name);
        const char *ic = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint");
        const char *vt = strcmp(name, "lds32") == 0 ? ms->elem_t : (strcmp(name, "lds64") == 0 ? (strcmp(ms->elem_t, "u64") == 0 ? "u64" : "u32x2") : (strcmp(ms->elem_t, "f32") == 0 ? "f32x4" : "u32x4"));
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup %s *)(_sm_st + (%uu + %s * %uu)))", msl_ctype(vt), ms->offset, ic, ms->elem_bytes), vt }; return 1;
    }
    if (strcmp(name, "sts32") == 0 || strcmp(name, "sts64") == 0 || strcmp(name, "sts128") == 0) {
        MslSmem *ms = msl_req_smem(mc, args[0], name);
        const char *ic = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint"); MslVal v = msl_emit_expr(mc, args[2]);
        if (strcmp(name, "sts64") == 0 && msl_type_regs(v.vtype) == 1u) { *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup ulong *)(_sm_st + (%uu + %s * %uu)) = %s, 0u)", ms->offset, ic, ms->elem_bytes, msl_as_u64(mc->a, v)), "u32" }; return 1; }
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup %s *)(_sm_st + (%uu + %s * %uu)) = %s, 0u)", msl_ctype(v.vtype), ms->offset, ic, ms->elem_bytes, v.code), "u32" }; return 1;
    }
    if (strcmp(name, "ldgsts128") == 0) {
        MslSmem *ms = msl_req_smem(mc, args[0], name); const char *ic = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint"), *gc = msl_as_u64(mc->a, msl_emit_expr(mc, args[2]));
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "(skl2_ldgsts128(_sm_st + (%uu + %s * %uu), %s, 1u), 0u)", ms->offset, ic, ms->elem_bytes, gc), "u32" }; return 1;
    }
    return 0;
}
static int msl_try_smem_addr_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, MslVal *out) {
    if (strcmp(name, "lds8_addr") == 0 || strcmp(name, "lds32_addr") == 0 || strcmp(name, "lds128_addr") == 0) {
        const char *ptr = skl2_arena_sprintf(mc->a, "skl2_smem_at(_sm_st, _sm_dy, %s, _dbase)", msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "uint"));
        if (strcmp(name, "lds8_addr") == 0) *out = (MslVal){ skl2_arena_sprintf(mc->a, "uint(*(threadgroup uchar *)(%s))", ptr), "u32" };
        else if (strcmp(name, "lds32_addr") == 0) *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup uint *)(%s))", ptr), "u32" };
        else *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup skl2_u32x4 *)(%s))", ptr), "u32x4" };
        return 1;
    }
    if (strcmp(name, "sts32_addr") == 0 || strcmp(name, "sts128_addr") == 0) {
        const char *ac = msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "uint"); MslVal v = msl_emit_expr(mc, args[1]);
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup %s *)skl2_smem_at(_sm_st, _sm_dy, %s, _dbase) = %s, 0u)", msl_ctype(v.vtype), ac, v.code), "u32" }; return 1;
    }
    if (strcmp(name, "dyn_lds32") == 0 || strcmp(name, "dyn_lds32_f32") == 0 || strcmp(name, "dyn_lds32_bf32") == 0 || strcmp(name, "dyn_lds128") == 0 || strcmp(name, "dyn_lds128_f32") == 0) {
        const char *ic = msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "uint");
        uint32_t eb = strcmp(name, "dyn_lds32_bf32") == 0 ? 1u : 4u;
        int is128 = strstr(name, "128") != NULL, isf = strlen(name) >= 3u && strcmp(name + strlen(name) - 3u, "f32") == 0 && strcmp(name, "dyn_lds32_bf32") != 0;
        const char *vt = is128 ? (isf ? "f32x4" : "u32x4") : (isf ? "f32" : "u32");
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup %s *)(_sm_dy + %s * %uu))", msl_ctype(vt), ic, eb), vt }; return 1;
    }
    if (strcmp(name, "dyn_sts32") == 0 || strcmp(name, "dyn_sts128") == 0) {
        const char *ic = msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "uint"); MslVal v = msl_emit_expr(mc, args[1]);
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup %s *)(_sm_dy + %s * 4u) = %s, 0u)", msl_ctype(v.vtype), ic, v.code), "u32" }; return 1;
    }
    if (strcmp(name, "ldgsts128_addr") == 0 || strcmp(name, "ldgsts128_z") == 0 || strcmp(name, "ldgsts32") == 0) {
        const char *ptr = skl2_arena_sprintf(mc->a, "skl2_smem_at(_sm_st, _sm_dy, %s, _dbase)", msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "uint")), *gc = msl_as_u64(mc->a, msl_emit_expr(mc, args[1]));
        if (strcmp(name, "ldgsts32") == 0) *out = (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup uint *)(%s) = skl2_ldg32(%s), 0u)", ptr, gc), "u32" };
        else *out = (MslVal){ skl2_arena_sprintf(mc->a, "(skl2_ldgsts128(%s, %s, %s), 0u)", ptr, gc, strcmp(name, "ldgsts128_z") == 0 ? msl_as_ct(mc->a, msl_emit_expr(mc, args[2]), "uint") : "1u"), "u32" };
        return 1;
    }
    return 0;
}
static int msl_try_mma_tma_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, size_t argc, MslVal *out) {
    if (strcmp(name, "ldsm_x4") == 0 || strcmp(name, "ldsm_x4_t") == 0 || strcmp(name, "ldsm_x2") == 0) {
        const char *sc = msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "uint");
        *out = strcmp(name, "ldsm_x2") == 0 ? (MslVal){ skl2_arena_sprintf(mc->a, "skl2_ldsm_x2(_sm_st, _sm_dy, _dbase, _lane, %s)", sc), "u32x2" }
                                            : (MslVal){ skl2_arena_sprintf(mc->a, "skl2_ldsm_x4(_sm_st, _sm_dy, _dbase, _lane, %s, %d)", sc, strcmp(name, "ldsm_x4_t") == 0 ? 1 : 0), "u32x4" };
        return 1;
    }
    if (strcmp(name, "hmma16816_bf16") == 0 || strcmp(name, "hmma1688_tf32") == 0) {
        mc->has_mma = 1u; MslVal a = msl_emit_expr(mc, args[0]), b = msl_emit_expr(mc, args[1]), c = msl_emit_expr(mc, args[2]);
        const char *cc = strcmp(c.vtype, "f32x4") == 0 ? c.code : "skl2_pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f)";
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "skl2_%s(_lane, %s, %s, %s)", name, a.code, b.code, cc), "f32x4" }; return 1;
    }
    if (strcmp(name, "qmma_mxf8_e4m3") == 0 || strcmp(name, "qmma_mxf8_e2m1") == 0 || strcmp(name, "omma_mxf4") == 0) {
        mc->has_mma = 1u; MslVal a = msl_emit_expr(mc, args[0]), b = msl_emit_expr(mc, args[1]); Skl2MetaVal cz;
        int is_z = skl2_try_eval_meta(mc->a, args[2], &mc->consts, &cz) && cz.kind == META_INT && cz.ival == 0;
        const char *cc = is_z ? "skl2_pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f)" : msl_emit_expr(mc, args[2]).code;
        const char *sa = msl_as_ct(mc->a, msl_emit_expr(mc, args[3]), "uint"), *sb = msl_as_ct(mc->a, msl_emit_expr(mc, args[4]), "uint");
        const char *ba = argc > 5u ? msl_as_ct(mc->a, msl_emit_expr(mc, args[5]), "uint") : "0u", *bb = argc > 6u ? msl_as_ct(mc->a, msl_emit_expr(mc, args[6]), "uint") : "0u";
        *out = strcmp(name, "omma_mxf4") == 0 ? (MslVal){ skl2_arena_sprintf(mc->a, "skl2_omma_mxf4(_lane, %s, %s, %s, %s, %s, %s, %s)", a.code, b.code, cc, sa, sb, ba, bb), "f32x4" }
                                              : (MslVal){ skl2_arena_sprintf(mc->a, "skl2_qmma_mxf8(_lane, %s, %s, %s, %s, %s, %s, %s, %d)", a.code, b.code, cc, sa, sb, ba, bb, strcmp(name, "qmma_mxf8_e2m1") == 0 ? 1 : 0), "f32x4" };
        return 1;
    }
    if (strcmp(name, "mbar_init") == 0 || strcmp(name, "mbar_arrive_tx") == 0 || strcmp(name, "mbar_wait_parity") == 0) {
        (void)msl_emit_expr(mc, args[0]); (void)msl_emit_expr(mc, args[1]);
        *out = (MslVal){ "(threadgroup_barrier(mem_flags::mem_threadgroup), 0u)", "u32" }; return 1;
    }
    if (strcmp(name, "tma_load_2d") == 0 || strncmp(name, "utmaldg_", 8u) == 0) {
        if (strcmp(name, "tma_load_2d") == 0 && argc == 5u) {
            const char *sc = msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "uint"), *tp = msl_as_u64(mc->a, msl_emit_expr(mc, args[1]));
            const char *cx = msl_as_ct(mc->a, msl_emit_expr(mc, args[2]), "uint"), *cy = msl_as_ct(mc->a, msl_emit_expr(mc, args[3]), "uint");
            (void)msl_emit_expr(mc, args[4]);
            *out = (MslVal){ skl2_arena_sprintf(mc->a, "(skl2_tma_load_2d(skl2_smem_at(_sm_st, _sm_dy, %s, _dbase), %s, %s, %s, _tid), 0u)", sc, tp, cx, cy), "u32" }; return 1;
        }
        for (size_t i = 0u; i < argc; ++i) (void)msl_emit_expr(mc, args[i]);
        *out = (MslVal){ "0u", "u32" }; return 1;
    }
    return 0;
}
static int msl_try_ptr_param_atom_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, MslVal *out) {
    if (strcmp(name, "ptr_add") == 0) {
        Skl2MetaVal imv, smv;
        int hi = skl2_try_eval_meta(mc->a, args[1], &mc->consts, &imv) && imv.kind == META_INT;
        int hs = skl2_try_eval_meta(mc->a, args[2], &mc->consts, &smv) && smv.kind == META_INT;
        const char *bc = msl_as_u64(mc->a, msl_emit_expr(mc, args[0]));
        if ((hi && imv.ival == 0) || (hs && smv.ival == 0)) { *out = (MslVal){ bc, "u64" }; return 1; }
        if (hi && hs && imv.ival >= 0 && smv.ival >= 0) { uint64_t o = (uint64_t)imv.ival * (uint64_t)smv.ival; *out = (MslVal){ o ? skl2_arena_sprintf(mc->a, "(%s + %" PRIu64 "ul)", bc, o) : bc, "u64" }; return 1; }
        MslVal iv = msl_emit_expr(mc, args[1]); int iu = strcmp(msl_ctype(iv.vtype), "uint") == 0;
        const char *ic = iu ? iv.code : msl_as_u64(mc->a, iv);
        if (hs && smv.ival == 1) { *out = (MslVal){ skl2_arena_sprintf(mc->a, "(%s + %s)", bc, ic), "u64" }; return 1; }
        if (hs && smv.ival > 0) { *out = (MslVal){ skl2_arena_sprintf(mc->a, "(%s + %s * %" PRIu64 "ul)", bc, ic, (uint64_t)smv.ival), "u64" }; return 1; }
        MslVal sv = msl_emit_expr(mc, args[2]); int su = strcmp(msl_ctype(sv.vtype), "uint") == 0;
        *out = (MslVal){ (iu && su) ? skl2_arena_sprintf(mc->a, "(%s + skl2_mul_wide_u32(%s, %s))", bc, iv.code, sv.code) : skl2_arena_sprintf(mc->a, "(%s + %s * %s)", bc, ic, su ? sv.code : msl_as_u64(mc->a, sv)), "u64" }; return 1;
    }
    if (strcmp(name, "param_u32") == 0 || strcmp(name, "param_f32") == 0 || strcmp(name, "param_u64") == 0) {
        if (args[0]->kind != EXPR_IDENT || !skl2_map_has(&mc->blobs, args[0]->sval)) skl2_fail(mc->err, "E_UNDEF", mc->kdef->file, mc->line, "%s expects blob parameter", name);
        uint32_t boff = (uint32_t)(uintptr_t)skl2_map_get(&mc->blobs, args[0]->sval) - 1u;
        const char *oc = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint");
        if (strcmp(name, "param_u32") == 0) *out = (MslVal){ skl2_arena_sprintf(mc->a, "skl2_param_u32(_kparams, %uu + %s)", boff, oc), "u32" };
        else if (strcmp(name, "param_f32") == 0) *out = (MslVal){ skl2_arena_sprintf(mc->a, "as_type<float>(skl2_param_u32(_kparams, %uu + %s))", boff, oc), "f32" };
        else *out = (MslVal){ skl2_arena_sprintf(mc->a, "skl2_param_u64(_kparams, %uu + %s)", boff, oc), "u64" };
        return 1;
    }
    if (strcmp(name, "atomg_add_u32") == 0 || strcmp(name, "atomg_max_u32") == 0 || strcmp(name, "atomg_exch_u32") == 0 || strcmp(name, "atomg_add_bf16x2") == 0) {
        const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, args[0])), *vc = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint");
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "skl2_%s(%s, %s)", name, ac, vc), "u32" }; return 1;
    }
    if (strcmp(name, "atomg_add_f32") == 0 || strcmp(name, "redg_add_f32") == 0) {
        const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, args[0])), *vc = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "float");
        *out = name[0] == 'r' ? (MslVal){ skl2_arena_sprintf(mc->a, "(skl2_atomg_add_f32(%s, %s), 0u)", ac, vc), "u32" } : (MslVal){ skl2_arena_sprintf(mc->a, "skl2_atomg_add_f32(%s, %s)", ac, vc), "f32" }; return 1;
    }
    if (strcmp(name, "redg_add_bf16x2") == 0) {
        const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, args[0])), *vc = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint");
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "(skl2_atomg_add_bf16x2(%s, %s), 0u)", ac, vc), "u32" }; return 1;
    }
    if (strcmp(name, "atomg_add_u64") == 0 || strcmp(name, "atomg_max_u64") == 0) {
        const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, args[0])), *vc = msl_as_u64(mc->a, msl_emit_expr(mc, args[1]));
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "skl2_%s(%s, %s)", name, ac, vc), "u64" }; return 1;
    }
    if (strcmp(name, "atomg_cas_u64") == 0) {
        const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, args[0])), *cc = msl_as_u64(mc->a, msl_emit_expr(mc, args[1])), *vc = msl_as_u64(mc->a, msl_emit_expr(mc, args[2]));
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "skl2_atomg_cas_u64(%s, %s, %s)", ac, cc, vc), "u64" }; return 1;
    }
    return 0;
}
static int msl_try_warp_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, MslVal *out) {
    if (strcmp(name, "ballot") == 0) { *out = (MslVal){ skl2_arena_sprintf(mc->a, "uint(ulong(simd_vote::vote_t(simd_ballot(%s))))", msl_emit_cond(mc, args[0])), "u32" }; return 1; }
    if (strcmp(name, "shfl_xor") == 0 || strcmp(name, "shfl_idx") == 0) {
        MslVal v = msl_emit_expr(mc, args[0]); const char *ac = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint");
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "%s(%s, ushort((%s) & 31u))", name[5] == 'x' ? "simd_shuffle_xor" : "simd_shuffle", v.code, ac), v.vtype }; return 1;
    }
    if (strcmp(name, "shfl_down") == 0 || strcmp(name, "shfl_up") == 0) {
        MslVal v = msl_emit_expr(mc, args[0]); const char *ac = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint");
        const char *fn = strcmp(v.vtype, "f32") == 0 ? "skl2_shfl_f32" : (strcmp(v.vtype, "i32") == 0 ? "skl2_shfl_i32" : "skl2_shfl_u32");
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "%s(_lane, %s, %s, %d)", fn, v.code, ac, name[5] == 'd' ? 1 : 2), v.vtype }; return 1;
    }
    if (strcmp(name, "shfl_idx_u64") == 0 || strcmp(name, "shfl_xor_u64") == 0) {
        const char *vc = msl_as_u64(mc->a, msl_emit_expr(mc, args[0])), *ac = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint");
        int mode = strcmp(name, "shfl_xor_u64") == 0 ? 0 : 3;
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "skl2_shfl_u64(_lane, %s, %s, %d)", vc, ac, mode), "u64" }; return 1;
    }
    if (strcmp(name, "warp_sum") == 0 || strcmp(name, "warp_max") == 0 || strcmp(name, "oct_sum") == 0 || strcmp(name, "oct_max") == 0 || strcmp(name, "quad_sum") == 0 || strcmp(name, "quad_max") == 0) {
        const char *vc = msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "float"); int is_max = strcmp(name + strlen(name) - 4u, "_max") == 0 ? 1 : 0;
        *out = (MslVal){ name[0] == 'w' ? skl2_arena_sprintf(mc->a, "%s(%s)", is_max ? "simd_max" : "simd_sum", vc) : skl2_arena_sprintf(mc->a, "skl2_subwarp_red(%s, %uu, %d)", vc, name[0] == 'o' ? 4u : 2u, is_max), "f32" }; return 1;
    }
    return 0;
}
static int msl_try_math_conv_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, size_t argc, MslVal *out) {
    if (strcmp(name, "fma") == 0) {
        const char *a = msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "float"), *b = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "float"), *c = msl_as_ct(mc->a, msl_emit_expr(mc, args[2]), "float");
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "fma(%s, %s, %s)", a, b, c), "f32" }; return 1;
    }
    if (strcmp(name, "prmt_i") == 0) {
        const char *a = msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), "uint"), *b = msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), "uint"), *s = msl_as_ct(mc->a, msl_emit_expr(mc, args[2]), "uint");
        *out = (MslVal){ skl2_arena_sprintf(mc->a, "skl2_prmt_i(%s, %s, %s)", a, b, s), "u32" }; return 1;
    }
    if (strncmp(name, "pack_", 5u) == 0 && (strcmp(name, "pack_u32x2") == 0 || strcmp(name, "pack_u32x4") == 0 || strcmp(name, "pack_f32x4") == 0 || strcmp(name, "pack_u32x8") == 0)) {
        const char *vt = name + 5u, *et = strcmp(vt, "f32x4") == 0 ? "float" : "uint";
        if (argc == 2u || argc == 4u) {
            const char *b0 = NULL, *a0 = NULL; uint64_t o0 = 0ull; int ok = 1, sys = 0, isf = strcmp(vt, "f32x4") == 0;
            for (size_t i = 0u; i < argc && ok; ++i) { const Skl2Expr *ae = msl_unwrap_ldg32(mc, args[i], isf, &sys); if (ae == NULL) { ok = 0; break; } const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, ae)), *bi = NULL; uint64_t oi = 0ull; msl_split_addr_off(mc->a, ac, &bi, &oi); if (i == 0u) { b0 = bi; o0 = oi; a0 = ac; } else if (strcmp(bi, b0) != 0 || oi != o0 + (uint64_t)i * 4ull) ok = 0; }
            if (ok) { if (sys) mc->seen_dev_sync = 1; *out = (MslVal){ skl2_arena_sprintf(mc->a, isf ? "skl2_to_f32x4(skl2_ldg128(%s))" : (argc == 4u ? "skl2_ldg128(%s)" : "skl2_ldg64(%s)"), a0), vt }; return 1; }
        }
        Skl2Buf sb; skl2_buf_init(&sb); skl2_buf_printf(&sb, "skl2_%s(", name); for (size_t i = 0u; i < argc; ++i) skl2_buf_printf(&sb, "%s%s", i ? ", " : "", msl_as_ct(mc->a, msl_emit_expr(mc, args[i]), et));
        skl2_buf_push_u8(&sb, ')'); skl2_buf_push_u8(&sb, '\0'); *out = (MslVal){ skl2_arena_strdup(mc->a, (const char *)sb.data), vt }; skl2_buf_free(&sb); return 1;
    }
    static const struct { const char *n, *fn, *at, *rt; } kUnary[] = {
        { "fabsf", "fabs", "float", "f32" }, { "rcp", "skl2_rcp", "float", "f32" }, { "rsqrt", "rsqrt", "float", "f32" }, { "exp2_ftz", "skl2_exp2_ftz", "float", "f32" }, { "lg2_ftz", "log2", "float", "f32" }, { "sin_ftz", "skl2_sin_ftz", "float", "f32" }, { "cos_ftz", "skl2_cos_ftz", "float", "f32" }, { "expf_fast", "skl2_expf_fast", "float", "f32" }, { "silu", "skl2_silu", "float", "f32" },
        { "u32_to_f32", "float", "uint", "f32" }, { "i32_to_f32", "float", "int", "f32" }, { "u32_as_f32", "as_type<float>", "uint", "f32" }, { "f32_as_u32", "as_type<uint>", "float", "u32" }, { "bf16_lo", "skl2_bf16_lo", "uint", "f32" }, { "bf16_to_f32", "skl2_bf16_lo", "uint", "f32" }, { "bf16_hi", "skl2_bf16_hi", "uint", "f32" }, { "f32_to_bf16", "skl2_f32_to_bf16", "float", "u32" }, { "u32_to_u64", "ulong", "uint", "u64" },
        { "i32_to_u64", "skl2_i32_to_u64", "int", "u64" }, { "u64_lo", "skl2_u64_lo", "ulong", "u32" }, { "u64_hi", "skl2_u64_hi", "ulong", "u32" }, { "e4m3_to_f32", "skl2_e4m3_to_f32", "uint", "f32" }, { "ue4m3_to_f32", "skl2_ue4m3_to_f32", "uint", "f32" }, { "ue8m0_to_f32", "skl2_ue8m0_to_f32", "uint", "f32" }, { "pow2_ceil_e8m0_bits", "skl2_pow2_ceil_e8m0_bits", "float", "u32" }, { "cvt_e2m1x2_f32x2", "skl2_cvt_e2m1x2_f32x2", "uint", "f32x2" }, { "cvt_e4m3x4_f32x4", "skl2_cvt_e4m3x4_f32x4", "uint", "f32x4" },
        { "cvt_e4m3x4_bf16x4", "skl2_cvt_e4m3x4_bf16x4", "uint", "u32x2" }, { "cvt_f32x4_e2m1x4", "skl2_cvt_f32x4_e2m1x4", "skl2_f32x4", "u32" }, { "lo_u32x2", "skl2_lo_u32x2", "skl2_u32x4", "u32x2" }, { "hi_u32x2", "skl2_hi_u32x2", "skl2_u32x4", "u32x2" }, { "const_p2", "skl2_const_p2", "uint", "u32" }, { "popc", "popcount", "uint", "u32" }, { "brev", "reverse_bits", "uint", "u32" }, { "ctz", "ctz", "uint", "u32" }, { "bswap32", "skl2_bswap32", "uint", "u32" }, { "bswap64", "skl2_bswap64", "ulong", "u64" } };
    for (size_t i = 0u; argc == 1u && i < sizeof(kUnary) / sizeof(kUnary[0]); ++i)
        if (strcmp(name, kUnary[i].n) == 0) { MslVal av = msl_emit_expr(mc, args[0]); *out = strcmp(kUnary[i].fn, "ulong") == 0 ? (MslVal){ msl_as_u64(mc->a, av), "u64" } : (strcmp(kUnary[i].fn, "float") == 0 ? (MslVal){ msl_as_ct(mc->a, av, "float"), "f32" } : (MslVal){ skl2_arena_sprintf(mc->a, "%s(%s)", kUnary[i].fn, msl_as_ct(mc->a, av, kUnary[i].at)), kUnary[i].rt }); return 1; }
    static const struct { const char *n, *fn, *at, *bt, *rt; } kBin[] = {
        { "maxf", "skl2_maxf", "float", "float", "f32" }, { "minf", "skl2_minf", "float", "float", "f32" }, { "fmul_rz", "skl2_fmul_rz", "float", "float", "f32" }, { "max_u32", "max", "uint", "uint", "u32" }, { "min_u32", "min", "uint", "uint", "u32" }, { "max_i32", "max", "int", "int", "i32" }, { "min_i32", "min", "int", "int", "i32" }, { "pack_bf16x2", "skl2_pack_bf16x2", "float", "float", "u32" },
        { "cvt_f32x2_e4m3x2", "skl2_cvt_f32x2_e4m3x2", "float", "float", "u32" }, { "cvt_f32x2_e2m1x2", "skl2_cvt_f32x2_e2m1x2", "float", "float", "u32" }, { "pack_u16x2", "skl2_pack_u16x2", "uint", "uint", "u32" }, { "u64_pack", "skl2_u64_pack", "uint", "uint", "u64" }, { "mul_wide_u32", "skl2_mul_wide_u32", "uint", "uint", "u64" }, { "cvt_e2m1x4_f32x4", "skl2_cvt_e2m1x4_f32x4", "uint", "uint", "f32x4" }, { "cvt_e4m3x2_bf16x2", "skl2_cvt_e4m3x2_bf16x2", "uint", "uint", "u32" }, { "hmul2_bf16", "skl2_hmul2_bf16", "uint", "uint", "u32" } };
    for (size_t i = 0u; argc == 2u && i < sizeof(kBin) / sizeof(kBin[0]); ++i)
        if (strcmp(name, kBin[i].n) == 0) { *out = (MslVal){ skl2_arena_sprintf(mc->a, "%s(%s, %s)", kBin[i].fn, msl_as_ct(mc->a, msl_emit_expr(mc, args[0]), kBin[i].at), msl_as_ct(mc->a, msl_emit_expr(mc, args[1]), kBin[i].bt)), kBin[i].rt }; return 1; }
    return 0;
}
static MslVal msl_emit_call(MslCompiler *mc, const char *name, Skl2Expr *const *args, size_t argc) {
    MslVal out = { "0u", "u32" }; if (msl_is_dev_sync(name)) mc->seen_dev_sync = 1;
    if (msl_try_sr_or_bar_call(mc, name, args, argc, &out) || msl_try_gmem_call(mc, name, args, &out) || msl_try_smem_named_call(mc, name, args, &out) || msl_try_smem_addr_call(mc, name, args, &out) || msl_try_mma_tma_call(mc, name, args, argc, &out) || msl_try_ptr_param_atom_call(mc, name, args, &out) || msl_try_warp_call(mc, name, args, &out) || msl_try_math_conv_call(mc, name, args, argc, &out)) return out;
    skl2_fail(mc->err, "E_UNDEF", mc->kdef->file, mc->line, "unsupported Metal intrinsic '%s' in kernel '%s'", name, mc->kdef->name); return out;
}
static MslVal msl_emit_expr(MslCompiler *mc, const Skl2Expr *e) {
    if (e->kind == EXPR_INT) return msl_fmt_int(mc->a, e->ival, e->is_u64, e->explicit_u);
    if (e->kind == EXPR_FLOAT) return (MslVal){ msl_fmt_float(mc->a, e->fval), "f32" };
    if (e->kind == EXPR_IDENT) {
        const MslVar *lv = msl_lookup_var(mc, e->sval);
        if (lv != NULL) return (MslVal){ lv->cname, lv->vtype };
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_map_get(&mc->consts, e->sval);
        if (mv != NULL && mv->kind == META_INT) return msl_fmt_int(mc->a, mv->ival, mv->is_u64, mv->explicit_u);
        if (mv != NULL && mv->kind == META_FLOAT) return (MslVal){ msl_fmt_float(mc->a, mv->fval), "f32" };
        skl2_fail(mc->err, "E_UNDEF", mc->kdef->file, mc->line, "undefined identifier '%s' in kernel '%s'", e->sval, mc->kdef->name);
    }
    if (e->kind == EXPR_FIELD) {
        MslVal b = msl_emit_expr(mc, e->a); int fi = msl_field_idx(e->sval);
        if (fi < 0) skl2_fail(mc->err, "E_SYNTAX", mc->kdef->file, mc->line, "unknown field '%s'", e->sval);
        if (strcmp(b.vtype, "u64") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, fi == 0 ? "skl2_u64_lo(%s)" : "skl2_u64_hi(%s)", b.code), "u32" };
        return (MslVal){ skl2_arena_sprintf(mc->a, "(%s.v[%d])", b.code, fi), msl_vec_elem(b.vtype) };
    }
    if (e->kind == EXPR_INDEX) {
        if (e->a->kind == EXPR_IDENT && skl2_map_has(&mc->smem, e->a->sval)) {
            MslSmem *ms = (MslSmem *)skl2_map_get(&mc->smem, e->a->sval);
            const char *ic = msl_as_ct(mc->a, msl_emit_expr(mc, e->b), "uint");
            return (MslVal){ skl2_arena_sprintf(mc->a, "(*(threadgroup %s *)(_sm_st + (%uu + %s * %uu)))", msl_ctype(ms->elem_t), ms->offset, ic, ms->elem_bytes), ms->elem_t };
        }
        MslVal b = msl_emit_expr(mc, e->a); const char *ic = msl_as_ct(mc->a, msl_emit_expr(mc, e->b), "uint");
        if (strcmp(b.vtype, "u64") == 0) {
            Skl2MetaVal imv; if (skl2_try_eval_meta(mc->a, e->b, &mc->consts, &imv) && imv.kind == META_INT)
                return (MslVal){ skl2_arena_sprintf(mc->a, imv.ival == 0 ? "skl2_u64_lo(%s)" : "skl2_u64_hi(%s)", b.code), "u32" };
            return (MslVal){ skl2_arena_sprintf(mc->a, "((%s == 0u) ? skl2_u64_lo(%s) : skl2_u64_hi(%s))", ic, b.code, b.code), "u32" };
        }
        return (MslVal){ skl2_arena_sprintf(mc->a, "(%s.v[%s])", b.code, ic), msl_vec_elem(b.vtype) };
    }
    if (e->kind == EXPR_UN) {
        MslVal v = msl_emit_expr(mc, e->a);
        if (strcmp(e->op, "-") == 0) {
            if (strcmp(v.vtype, "f32") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, "(-(%s))", v.code), "f32" };
            if (strcmp(v.vtype, "u64") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, "(0ul - %s)", v.code), "u64" };
            if (strcmp(v.vtype, "i32") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, "int(0u - uint(%s))", v.code), "i32" };
            return (MslVal){ skl2_arena_sprintf(mc->a, "(0u - %s)", msl_as_ct(mc->a, v, "uint")), "u32" };
        }
        if (strcmp(e->op, "~") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, "(~(%s))", v.code), v.vtype };
        if (strcmp(e->op, "!") == 0) return (MslVal){ skl2_arena_sprintf(mc->a, "uint((%s) == 0)", v.code), "u32" };
    }
    if (e->kind == EXPR_TERNARY) {
        Skl2MetaVal cv; if (skl2_try_eval_meta(mc->a, e->a, &mc->consts, &cv)) return msl_emit_expr(mc, skl2_meta_truthy(&cv) ? e->b : e->c);
        const char *cc = msl_emit_cond(mc, e->a); MslVal t = msl_emit_expr(mc, e->b), f = msl_emit_expr(mc, e->c);
        const char *rt = strcmp(t.vtype, f.vtype) == 0 ? t.vtype : ((strcmp(t.vtype, "u64") == 0 || strcmp(f.vtype, "u64") == 0) ? "u64" : ((strcmp(t.vtype, "f32") == 0 || strcmp(f.vtype, "f32") == 0) ? "f32" : ((strcmp(t.vtype, "i32") == 0 || strcmp(f.vtype, "i32") == 0) ? "i32" : t.vtype)));
        return (MslVal){ skl2_arena_sprintf(mc->a, "(%s ? %s : %s)", cc, msl_cast(mc->a, t, rt), msl_cast(mc->a, f, rt)), rt };
    }
    if (e->kind == EXPR_BIN) return msl_emit_bin(mc, e);
    if (e->kind == EXPR_CALL) return msl_emit_call(mc, e->sval, e->args, e->arg_count);
    skl2_fail(mc->err, "E_SYNTAX", mc->kdef->file, mc->line, "unsupported expression kind in Metal codegen");
    return (MslVal){ "0u", "u32" };
}
static int msl_is_pure_call(const char *s, int rd) {
    static const char *const kOk[] = { "ptr_add", "smem_base", "param_u32", "param_u64", "param_f32", "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "warp_id", "ntid_x", "ntid_y", "grid_x", "grid_y", "dyn_smem_base", "f32_as_u32", "u32_as_f32", "u32_to_f32", "i32_to_f32", "u32_to_u64", "i32_to_u64", "u64_lo", "u64_hi", "u64_pack", "mul_wide_u32", "bf16_lo", "bf16_hi", "bf16_to_f32", "f32_to_bf16", "pack_bf16x2", "pack_u16x2", "pack_u32x2", "pack_u32x4", "pack_f32x4", "pack_u32x8", "lo_u32x2", "hi_u32x2", "hmul2_bf16", "fma", "fabsf", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast", "silu", "fmul_rz", "maxf", "minf", "max_u32", "min_u32", "max_i32", "min_i32", "e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32", "pow2_ceil_e8m0_bits", "cvt_e2m1x2_f32x2", "cvt_e4m3x4_f32x4", "cvt_e4m3x4_bf16x4", "cvt_f32x4_e2m1x4", "cvt_f32x2_e4m3x2", "cvt_f32x2_e2m1x2", "cvt_e2m1x4_f32x4", "cvt_e4m3x2_bf16x2", "prmt_i", "popc", "brev", "ctz", "bswap32", "bswap64", "const_p2" };
    return skl2_str_in_list(s, kOk, sizeof(kOk) / sizeof(kOk[0])) || (rd >= 1 && (strncmp(s, "lds", 3u) == 0 || strncmp(s, "dyn_lds", 7u) == 0)) || (rd >= 2 && strncmp(s, "ldg", 3u) == 0 && s[3] >= '0' && s[3] <= '9') || (rd >= 3 && (strncmp(s, "ldsm_", 5u) == 0 || strncmp(s, "shfl_", 5u) == 0 || strncmp(s, "warp_", 5u) == 0 || strncmp(s, "oct_", 4u) == 0 || strncmp(s, "quad_", 5u) == 0 || strcmp(s, "ballot") == 0));
}
static int msl_is_pure_ex(const MslCompiler *mc, const Skl2Expr *e, int rd) {
    if (e == NULL || e->kind == EXPR_INT || e->kind == EXPR_FLOAT) return 1;
    if (e->kind == EXPR_IDENT) { const MslVar *lv = msl_lookup_var(mc, e->sval); return lv == NULL || lv->ssa != 4 || rd >= 3; }
    if (e->kind == EXPR_UN || e->kind == EXPR_FIELD) return msl_is_pure_ex(mc, e->a, rd);
    if (e->kind == EXPR_BIN || (e->kind == EXPR_INDEX && (rd || !(e->a->kind == EXPR_IDENT && skl2_map_has(&mc->smem, e->a->sval))))) return (e->kind == EXPR_INDEX || (strcmp(e->op, "/") != 0 && strcmp(e->op, "%") != 0)) && msl_is_pure_ex(mc, e->a, rd) && msl_is_pure_ex(mc, e->b, rd);
    if (e->kind == EXPR_TERNARY) return msl_is_pure_ex(mc, e->a, rd) && msl_is_pure_ex(mc, e->b, rd) && msl_is_pure_ex(mc, e->c, rd);
    if (e->kind == EXPR_CALL && e->sval != NULL && msl_is_pure_call(e->sval, rd)) { for (size_t i = 0u; i < e->arg_count; ++i) if (!msl_is_pure_ex(mc, e->args[i], rd)) return 0; return 1; }
    return 0;
}
static int msl_is_pure(const MslCompiler *mc, const Skl2Expr *e) { return msl_is_pure_ex(mc, e, 0); }
static int msl_is_zero_str(const char *s) { return strcmp(s, "{}") == 0 || strcmp(s, "0.0f") == 0 || strcmp(s, "0u") == 0 || strcmp(s, "0ul") == 0 || strcmp(s, "0") == 0 || strcmp(s, "skl2_pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f)") == 0; }
static void msl_clear_zeros(MslCompiler *mc) { skl2_map_free(&mc->zero_vars); skl2_map_init(&mc->zero_vars); }
static int msl_is_idch(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; }
static int msl_body_uses_id(const char *bs, const char *id) { size_t n = strlen(id); if (n == 0u) return 0; for (const char *p = strstr(bs, id); p != NULL; p = strstr(p + 1, id)) if ((p == bs || !msl_is_idch(p[-1])) && !msl_is_idch(p[n])) return 1; return 0; }
static int msl_uses_other_lane(const char *s, const char *id, int lane) {
    size_t n = strlen(id);
    for (const char *p = strstr(s, id); p != NULL; p = strstr(p + 1, id))
        if ((p == s || !msl_is_idch(p[-1])) && !msl_is_idch(p[n])) { const char *q = p + n; if (strncmp(q, ".v[", 3u) != 0 || q[3] != (char)('0' + lane) || (q[4] != ']' && (q[4] != 'u' || q[5] != ']'))) return 1; }
    return 0;
}
static int msl_try_vwr(MslCompiler *mc, const Skl2Stmt *st, MslVal base, const char *val, int ind) {
    int vlen = (strcmp(base.vtype, "f32x4") == 0 || strcmp(base.vtype, "u32x4") == 0) ? 4 : (strcmp(base.vtype, "u32x2") == 0 ? 2 : 0), lane = -1;
    if (vlen == 0) return 0;
    if (st->e1->kind == EXPR_FIELD) lane = msl_field_idx(st->e1->sval);
    else { Skl2MetaVal mv; if (skl2_try_eval_meta(mc->a, st->e1->b, &mc->consts, &mv) && mv.kind == META_INT && mv.ival >= 0 && mv.ival < vlen) lane = (int)mv.ival; }
    if (lane < 0 || strstr(val, "barrier") != NULL || strstr(val, "skl2_stg") != NULL || strstr(val, "skl2_atomg") != NULL || strstr(val, "skl2_fence") != NULL || msl_uses_other_lane(val, base.code, lane)) return 0;
    if (mc->vwr_n > 0 && (mc->vwr_ind != ind || strcmp(mc->vwr_var, base.code) != 0 || lane != mc->vwr_n)) msl_flush_vwr(mc);
    if (lane != mc->vwr_n) return 0;
    if (mc->vwr_n == 0) { mc->vwr_var = base.code; mc->vwr_vt = base.vtype; mc->vwr_len = vlen; mc->vwr_ind = ind; }
    mc->vwr_val[mc->vwr_n++] = val; if (mc->vwr_n == mc->vwr_len) msl_flush_vwr(mc); return 1;
}
static void msl_emit_assign(MslCompiler *mc, const Skl2Stmt *st, int ind) {
    int is_ve = (st->e1->kind == EXPR_INDEX || st->e1->kind == EXPR_FIELD) && !(st->e1->kind == EXPR_INDEX && st->e1->a->kind == EXPR_IDENT && skl2_map_has(&mc->smem, st->e1->a->sval));
    MslVal base = { NULL, NULL };
    if (is_ve) {
        base = msl_emit_expr(mc, st->e1->a); if (st->e1->a->kind == EXPR_IDENT) skl2_map_del(&mc->zero_vars, base.code);
        if (strcmp(base.vtype, "u64") == 0) {
            msl_flush_vwr(mc); const char *ic = st->e1->kind == EXPR_FIELD ? skl2_arena_sprintf(mc->a, "%du", msl_field_idx(st->e1->sval)) : msl_as_ct(mc->a, msl_emit_expr(mc, st->e1->b), "uint");
            const char *rc = msl_as_ct(mc->a, msl_emit_expr(mc, st->e2), "uint");
            if (strcmp(st->op, "=") == 0) skl2_buf_printf(&mc->body, "%*s%s = skl2_u64_set_lane(%s, %s, %s);\n", ind, "", base.code, base.code, ic, rc);
            else { char bop[8] = {0}; snprintf(bop, sizeof(bop), "%.*s", (int)(strlen(st->op) - 1u), st->op); skl2_buf_printf(&mc->body, "%*s{ uint _ln = %s; uint _cv = (_ln == 0u) ? skl2_u64_lo(%s) : skl2_u64_hi(%s); %s = skl2_u64_set_lane(%s, _ln, _cv %s %s); }\n", ind, "", ic, base.code, base.code, base.code, base.code, bop, rc); }
            return;
        }
    }
    if (st->e1->kind == EXPR_IDENT && strcmp(st->op, "=") == 0) { MslVar *lv = (MslVar *)msl_lookup_var(mc, st->e1->sval); if (lv != NULL && lv->ssa) { lv->cname = msl_cast(mc->a, msl_emit_expr(mc, st->e2), lv->vtype); return; } }
    MslVal lhs = msl_emit_expr(mc, st->e1), rhs = msl_emit_expr(mc, st->e2); const char *val = NULL;
    if (strcmp(st->op, "=") == 0) {
        val = strcmp(lhs.vtype, "u64") == 0 ? msl_u64_side(mc, st->e2, rhs, 1) : msl_cast(mc->a, rhs, lhs.vtype);
        if (st->e1->kind == EXPR_IDENT && skl2_map_has(&mc->zero_vars, lhs.code) && msl_is_pure(mc, st->e2) && msl_is_zero_str(val)) return;
        if (st->e1->kind == EXPR_IDENT) { if (msl_is_zero_str(val)) skl2_map_set(&mc->zero_vars, lhs.code, (void *)1); else skl2_map_del(&mc->zero_vars, lhs.code); }
    } else {
        if (st->e1->kind == EXPR_IDENT) skl2_map_del(&mc->zero_vars, lhs.code);
        char bop[8] = {0}; snprintf(bop, sizeof(bop), "%.*s", (int)(strlen(st->op) - 1u), st->op);
        if (strcmp(lhs.vtype, "f32") == 0 && (strcmp(st->op, "+=") == 0 || strcmp(st->op, "-=") == 0) && st->e2->kind == EXPR_BIN && strcmp(st->e2->op, "*") == 0 && strcmp(rhs.vtype, "f32") == 0) val = skl2_arena_sprintf(mc->a, "fma(%s%s, %s, %s)", st->op[0] == '-' ? "-" : "", msl_as_ct(mc->a, msl_emit_expr(mc, st->e2->a), "float"), msl_as_ct(mc->a, msl_emit_expr(mc, st->e2->b), "float"), lhs.code);
        else if (strcmp(lhs.vtype, "f32") == 0) val = skl2_arena_sprintf(mc->a, "%s %s %s", lhs.code, bop, msl_as_ct(mc->a, rhs, "float"));
        else if (strcmp(lhs.vtype, "u64") == 0) val = skl2_arena_sprintf(mc->a, "%s %s %s", lhs.code, bop, msl_u64_side(mc, st->e2, rhs, 1));
        else if (strcmp(lhs.vtype, "i32") == 0 && strcmp(bop, ">>") == 0) val = skl2_arena_sprintf(mc->a, "%s >> (%s & 31u)", lhs.code, msl_as_ct(mc->a, rhs, "uint"));
        else if (strcmp(msl_ctype(lhs.vtype), "uint") == 0) val = skl2_arena_sprintf(mc->a, "%s %s %s", lhs.code, bop, msl_as_ct(mc->a, rhs, "uint"));
        else val = skl2_arena_sprintf(mc->a, "%s(%s %s %s)", msl_ctype(lhs.vtype), msl_as_ct(mc->a, lhs, "uint"), bop, msl_as_ct(mc->a, rhs, "uint"));
    }
    if (is_ve && st->e1->a->kind == EXPR_IDENT && msl_try_vwr(mc, st, base, val, ind)) return;
    msl_flush_vwr(mc); skl2_buf_printf(&mc->body, "%*s%s = %s;\n", ind, "", lhs.code, val);
}
static int msl_has_decl(const Skl2StmtList *s) { for (size_t i = 0u; i < s->len; ++i) if (s->items[i]->kind == STMT_DECL || ((s->items[i]->kind == STMT_IF || s->items[i]->kind == STMT_IF_CONSTEXPR || s->items[i]->kind == STMT_UNROLL) && (msl_has_decl(&s->items[i]->body) || msl_has_decl(&s->items[i]->else_body)))) return 1; return 0; }
static const char *msl_simple_stmt(const Skl2StmtList *sl, const char *s) { while (*s == ' ') ++s; const char *nl = strchr(s, '\n'); return (!msl_has_decl(sl) && nl != NULL && nl[1] == '\0' && strchr(s, '{') == NULL && strncmp(s, "if ", 3u) != 0 && strncmp(s, "for ", 4u) != 0 && strncmp(s, "while ", 6u) != 0) ? s : NULL; }
static void msl_emit_stmts(MslCompiler *mc, const Skl2StmtList *stmts, int ind);
static int msl_try_pure_if_select(MslCompiler *mc, const Skl2Stmt *st, const char *cc, int ind) {
    if (st->else_body.len != 0u || st->body.len < 2u || st->body.len > 4u) return 0;
    for (size_t k = 0u; k < st->body.len; ++k) {
        const Skl2Stmt *s = st->body.items[k];
        const MslVar *lv = (s->kind == STMT_ASSIGN && strcmp(s->op, "=") == 0 && s->e1->kind == EXPR_IDENT && msl_is_pure(mc, s->e2)) ? msl_lookup_var(mc, s->e1->sval) : NULL;
        if (lv == NULL || (k + 1u < st->body.len && msl_body_uses_id(cc, lv->cname))) return 0;
    }
    for (size_t k = 0u; k < st->body.len; ++k) {
        MslVal lhs = msl_emit_expr(mc, st->body.items[k]->e1); skl2_map_del(&mc->zero_vars, lhs.code);
        skl2_buf_printf(&mc->body, "%*s%s = %s ? %s : %s;\n", ind, "", lhs.code, cc, msl_cast(mc->a, msl_emit_expr(mc, st->body.items[k]->e2), lhs.vtype), lhs.code);
    }
    return 1;
}
static void msl_emit_if(MslCompiler *mc, const Skl2Stmt *st, int ind) {
    Skl2MetaVal cv;
    if (skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv)) {
        const Skl2StmtList *ch = skl2_meta_truthy(&cv) ? &st->body : &st->else_body;
        if (ch->len > 0u) { msl_push_scope(mc); msl_emit_stmts(mc, ch, ind); msl_pop_scope(mc); }
        return;
    }
    const char *cc = msl_emit_cond(mc, st->e1); int cpure = msl_is_pure(mc, st->e1);
    while (st->else_body.len == 0u && st->body.len == 1u && (st->body.items[0]->kind == STMT_IF || st->body.items[0]->kind == STMT_IF_CONSTEXPR) &&
           st->body.items[0]->else_body.len == 0u && !skl2_try_eval_meta(mc->a, st->body.items[0]->e1, &mc->consts, &cv)) {
        st = st->body.items[0]; cc = skl2_arena_sprintf(mc->a, "(%s && %s)", cc, msl_emit_cond(mc, st->e1)); cpure = cpure && msl_is_pure(mc, st->e1);
    }
    if (st->body.len == 1u && st->else_body.len == 1u && st->body.items[0]->kind == STMT_ASSIGN && st->else_body.items[0]->kind == STMT_ASSIGN &&
        strcmp(st->body.items[0]->op, "=") == 0 && strcmp(st->else_body.items[0]->op, "=") == 0 && st->body.items[0]->e1->kind == EXPR_IDENT &&
        st->else_body.items[0]->e1->kind == EXPR_IDENT && strcmp(st->body.items[0]->e1->sval, st->else_body.items[0]->e1->sval) == 0 &&
        msl_is_pure(mc, st->body.items[0]->e2) && msl_is_pure(mc, st->else_body.items[0]->e2)) {
        MslVal lhs = msl_emit_expr(mc, st->body.items[0]->e1); skl2_map_del(&mc->zero_vars, lhs.code);
        skl2_buf_printf(&mc->body, "%*s%s = %s ? %s : %s;\n", ind, "", lhs.code, cc, msl_cast(mc->a, msl_emit_expr(mc, st->body.items[0]->e2), lhs.vtype), msl_cast(mc->a, msl_emit_expr(mc, st->else_body.items[0]->e2), lhs.vtype));
        return;
    }
    if (cpure && msl_try_pure_if_select(mc, st, cc, ind)) return;
    msl_flush_stg(mc); msl_flush_vwr(mc); msl_clear_zeros(mc); Skl2Buf sv = mc->body, tb, eb; skl2_buf_init(&tb); skl2_buf_init(&eb);
    int ei = st->else_body.len == 1u && (st->else_body.items[0]->kind == STMT_IF || st->else_body.items[0]->kind == STMT_IF_CONSTEXPR) && !skl2_try_eval_meta(mc->a, st->else_body.items[0]->e1, &mc->consts, &cv);
    int pds = mc->seen_dev_sync; mc->body = tb; msl_push_scope(mc); msl_emit_stmts(mc, &st->body, ind + 2); msl_flush_stg(mc); msl_flush_vwr(mc); msl_pop_scope(mc); tb = mc->body; msl_clear_zeros(mc);
    int tds = mc->seen_dev_sync; mc->seen_dev_sync = pds;
    if (st->else_body.len > 0u) { mc->body = eb; msl_push_scope(mc); msl_emit_stmts(mc, &st->else_body, ei ? ind : ind + 2); msl_flush_stg(mc); msl_flush_vwr(mc); msl_pop_scope(mc); eb = mc->body; msl_clear_zeros(mc); }
    mc->seen_dev_sync = tds || mc->seen_dev_sync; mc->body = sv;
    if (tb.len > 0u || eb.len > 0u) {
        skl2_buf_push_u8(&tb, '\0'); skl2_buf_push_u8(&eb, '\0');
        const char *ts = tb.len > 1u ? msl_simple_stmt(&st->body, (const char *)tb.data) : NULL, *es = eb.len > 1u ? msl_simple_stmt(&st->else_body, (const char *)eb.data) : NULL, *ep = (const char *)eb.data;
        while (*ep == ' ') ++ep;
        if (eb.len <= 1u) { if (ts != NULL) skl2_buf_printf(&mc->body, "%*sif %s %s", ind, "", cc, ts); else skl2_buf_printf(&mc->body, "%*sif %s {\n%s%*s}\n", ind, "", cc, (const char *)tb.data, ind, ""); }
        else if (tb.len <= 1u) { if (es != NULL) skl2_buf_printf(&mc->body, "%*sif (!%s) %s", ind, "", cc, es); else skl2_buf_printf(&mc->body, "%*sif (!%s) {\n%s%*s}\n", ind, "", cc, (const char *)eb.data, ind, ""); }
        else if (ts != NULL && es != NULL) skl2_buf_printf(&mc->body, "%*sif %s %.*s else %s", ind, "", cc, (int)(strlen(ts) - 1u), ts, es);
        else if (ei && strncmp(ep, "if ", 3u) == 0) { if (ts != NULL) skl2_buf_printf(&mc->body, "%*sif %s %.*s else %s", ind, "", cc, (int)(strlen(ts) - 1u), ts, ep); else skl2_buf_printf(&mc->body, "%*sif %s {\n%s%*s} else %s", ind, "", cc, (const char *)tb.data, ind, "", ep); }
        else skl2_buf_printf(&mc->body, "%*sif %s {\n%s%*s} else {\n%s%*s}\n", ind, "", cc, (const char *)tb.data, ind, "", (const char *)eb.data, ind, "");
    }
    skl2_buf_free(&tb); skl2_buf_free(&eb);
}
typedef struct MslRefCnt { const char *name; int count, written; } MslRefCnt;
static void msl_ref_expr_cb(const Skl2Expr *e, void *ctx) { MslRefCnt *rc = (MslRefCnt *)ctx; if (e->kind == EXPR_IDENT && e->sval != NULL && strcmp(e->sval, rc->name) == 0) rc->count++; }
static int msl_ref_stmt_cb(const Skl2Stmt *st, void *ctx) {
    MslRefCnt *rc = (MslRefCnt *)ctx; const Skl2Stmt *as = st->kind == STMT_ASSIGN ? st : st->step;
    if (as != NULL && as->kind == STMT_ASSIGN && as->e1 != NULL) { const Skl2Expr *t = as->e1; while (t->kind == EXPR_FIELD || t->kind == EXPR_INDEX) t = t->a; if (t->kind == EXPR_IDENT && strcmp(t->sval, rc->name) == 0) rc->written = 1; }
    skl2_walk_stmt_exprs(st, 0, msl_ref_expr_cb, rc); return 0;
}
static const char *const kMslBop[] = { "+", "-", "<<", ">>", "&", "|", "^", "*" };
static int msl_is_imm_expr(const Skl2Expr *e) { static const char *const kImm[] = { "ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "warp_id", "ntid_x", "ntid_y", "grid_x", "grid_y", "dyn_smem_base" }; return e != NULL && (e->kind == EXPR_INT || e->kind == EXPR_FLOAT || (e->kind == EXPR_CALL && ((e->arg_count == 0u && skl2_str_in_list(e->sval, kImm, sizeof(kImm) / sizeof(kImm[0]))) || (e->arg_count == 1u && strcmp(e->sval, "smem_base") == 0)))); }
static int msl_is_imm_tree(const MslCompiler *mc, const Skl2Expr *e, int d) { if (e == NULL) return 0; if (msl_is_imm_expr(e)) return 1; Skl2MetaVal mv; if (skl2_try_eval_meta(mc->a, e, &mc->consts, &mv)) return 1; if (e->kind == EXPR_IDENT) { const MslVar *sv = msl_lookup_var(mc, e->sval); return sv != NULL && sv->ssa == 3 && strlen(sv->cname) < 128u && (strcmp(sv->vtype, "u32") == 0 || strcmp(sv->vtype, "i32") == 0); } return d > 0 && e->kind == EXPR_BIN && skl2_str_in_list(e->op, kMslBop, 8u) && msl_is_imm_tree(mc, e->a, d - 1) && msl_is_imm_tree(mc, e->b, d - 1); }
static int msl_is_uni_expr(const MslCompiler *mc, const Skl2Expr *e) {
    if (e == NULL || e->kind == EXPR_INT || e->kind == EXPR_FLOAT) return 1;
    if (e->kind == EXPR_IDENT) return !skl2_map_has(&mc->nonuni, e->sval);
    if (e->kind == EXPR_UN || e->kind == EXPR_FIELD) return msl_is_uni_expr(mc, e->a);
    if (e->kind == EXPR_BIN || e->kind == EXPR_INDEX) return msl_is_uni_expr(mc, e->a) && msl_is_uni_expr(mc, e->b);
    if (e->kind == EXPR_TERNARY) return msl_is_uni_expr(mc, e->a) && msl_is_uni_expr(mc, e->b) && msl_is_uni_expr(mc, e->c);
    if (e->kind != EXPR_CALL || e->sval == NULL || strcmp(e->sval, "tid_x") == 0 || strcmp(e->sval, "lane_id") == 0) return 0;
    if (strcmp(e->sval, "warp_sum") == 0 || strcmp(e->sval, "warp_max") == 0 || strcmp(e->sval, "ballot") == 0 || ((strcmp(e->sval, "shfl_idx") == 0 || strcmp(e->sval, "shfl_idx_u64") == 0) && e->arg_count == 2u && msl_is_uni_expr(mc, e->args[1]))) return 1;
    if (!msl_is_pure_call(e->sval, 2)) return 0;
    for (size_t i = 0u; i < e->arg_count; ++i) if (!msl_is_uni_expr(mc, e->args[i])) return 0;
    return 1;
}
static void msl_mark_nu(MslCompiler *mc, const char *nm, int *chg) { if (nm != NULL && !skl2_map_has(&mc->smem, nm) && !skl2_map_has(&mc->nonuni, nm)) { skl2_map_set(&mc->nonuni, nm, (void *)1); *chg = 1; } }
static void msl_rec_dd(Skl2Map *dd, const char *nm, int div_d) { uintptr_t v = (uintptr_t)(div_d + 1), cur = (uintptr_t)skl2_map_get(dd, nm); if (nm != NULL && (cur == 0u || v < cur)) skl2_map_set(dd, nm, (void *)v); }
static void msl_analyze_uni(MslCompiler *mc, Skl2Map *dd, const Skl2StmtList *sl, int div_d, int lp_d, int *chg, int *div_brk) {
    for (size_t k = 0u; k < sl->len; ++k) {
        const Skl2Stmt *s = sl->items[k];
        if (s->kind == STMT_DECL) { msl_rec_dd(dd, s->name, div_d); if (s->e1 != NULL && !msl_is_uni_expr(mc, s->e1)) msl_mark_nu(mc, s->name, chg); }
        else if (s->kind == STMT_ASSIGN) {
            const Skl2Expr *t = s->e1; int iu = 1; while (t->kind == EXPR_FIELD || t->kind == EXPR_INDEX) { if (t->kind == EXPR_INDEX && !msl_is_uni_expr(mc, t->b)) iu = 0; t = t->a; }
            uintptr_t td = t->kind == EXPR_IDENT ? (uintptr_t)skl2_map_get(dd, t->sval) : 0u;
            if (t->kind == EXPR_IDENT && ((td > 0u ? (int)(td - 1u) : 0) < div_d || !iu || !msl_is_uni_expr(mc, s->e2))) msl_mark_nu(mc, t->sval, chg);
        } else if (s->kind == STMT_BREAK) { if (lp_d >= 0 && div_d > lp_d) *div_brk = 1; }
        else if (s->kind == STMT_IF || s->kind == STMT_IF_CONSTEXPR) {
            Skl2MetaVal cv; if (skl2_try_eval_meta(mc->a, s->e1, &mc->consts, &cv)) msl_analyze_uni(mc, dd, skl2_meta_truthy(&cv) ? &s->body : &s->else_body, div_d, lp_d, chg, div_brk);
            else { int nd = div_d + (msl_is_uni_expr(mc, s->e1) ? 0 : 1); msl_analyze_uni(mc, dd, &s->body, nd, lp_d, chg, div_brk); msl_analyze_uni(mc, dd, &s->else_body, nd, lp_d, chg, div_brk); }
        } else if (s->kind == STMT_WHILE || s->kind == STMT_FOR || s->kind == STMT_PIPELINE_FOR) {
            int db = 0, nd = div_d + (msl_is_uni_expr(mc, s->e1) ? 0 : 1);
            if (s->kind != STMT_WHILE) { msl_rec_dd(dd, s->name, div_d); if (!msl_is_uni_expr(mc, s->e1) || (s->step != NULL && s->step->kind == STMT_ASSIGN && !msl_is_uni_expr(mc, s->step->e2))) msl_mark_nu(mc, s->name, chg); if (skl2_map_has(&mc->nonuni, s->name) || !msl_is_uni_expr(mc, s->e2)) nd = div_d + 1; }
            msl_analyze_uni(mc, dd, &s->body, nd, div_d, chg, &db); if (db && nd == div_d) { if (s->kind != STMT_WHILE) msl_mark_nu(mc, s->name, chg); msl_analyze_uni(mc, dd, &s->body, div_d + 1, div_d, chg, &db); }
        } else if (s->kind == STMT_UNROLL) {
            Skl2MetaVal sv, ev;
            if (skl2_try_eval_meta(mc->a, s->e1, &mc->consts, &sv) && skl2_try_eval_meta(mc->a, s->e2, &mc->consts, &ev) && sv.kind == META_INT && ev.kind == META_INT) {
                if (ev.ival > sv.ival) { int had = skl2_map_has(&mc->consts, s->name); void *old = skl2_map_get(&mc->consts, s->name); for (int64_t iv = sv.ival; iv < ev.ival; ++iv) { Skl2MetaVal imv = { .kind = META_INT, .ival = iv }; skl2_map_set(&mc->consts, s->name, &imv); msl_analyze_uni(mc, dd, &s->body, div_d, lp_d, chg, div_brk); } if (had) skl2_map_set(&mc->consts, s->name, old); else skl2_map_del(&mc->consts, s->name); }
            } else { int db = 0, nd = div_d + ((msl_is_uni_expr(mc, s->e1) && msl_is_uni_expr(mc, s->e2)) ? 0 : 1); msl_rec_dd(dd, s->name, div_d); if (nd > div_d) msl_mark_nu(mc, s->name, chg); msl_analyze_uni(mc, dd, &s->body, nd, div_d, chg, &db); if (db && nd == div_d) { msl_mark_nu(mc, s->name, chg); msl_analyze_uni(mc, dd, &s->body, div_d + 1, div_d, chg, &db); } }
        }
    }
}
static int msl_decl_uni(const MslCompiler *mc, const Skl2StmtList *stmts, size_t i, const char *nm, const Skl2Expr *ie) {
    if (!skl2_map_has(&mc->nonuni, nm)) return 1;
    if (ie == NULL || !msl_is_uni_expr(mc, ie)) return 0;
    for (size_t k = i + 1u; k < stmts->len; ++k) {
        if (stmts->items[k]->kind == STMT_DECL && strcmp(stmts->items[k]->name, nm) == 0) break;
        MslRefCnt rc = { nm, 0, 0 }; Skl2StmtList one = { stmts->items + k, 1u, 0u }; (void)skl2_walk_stmts(&one, msl_ref_stmt_cb, &rc); if (rc.written) return 0;
    } return 1;
}
static const Skl2Stmt **msl_compute_sinks(MslCompiler *mc, const Skl2StmtList *stmts) {
    const Skl2Stmt **sink = (const Skl2Stmt **)skl2_arena_alloc(mc->a, stmts->len * sizeof(const Skl2Stmt *)); memset(sink, 0, stmts->len * sizeof(const Skl2Stmt *));
    for (size_t i = 0u; i + 1u < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i]; if (st->kind != STMT_DECL || (st->e1 != NULL && !msl_is_pure(mc, st->e1))) continue;
        for (size_t k = i + 1u; k < stmts->len; ++k) {
            const Skl2Stmt *sk = stmts->items[k];
            if (sk->kind == STMT_ASSIGN && strcmp(sk->op, "=") == 0 && sk->e1->kind == EXPR_IDENT && strcmp(sk->e1->sval, st->name) == 0) { MslRefCnt e2r = { st->name, 0, 0 }; skl2_walk_expr(sk->e2, msl_ref_expr_cb, &e2r); if (e2r.count == 0) { sink[i] = st; sink[k] = st; } break; }
            if (sk->kind == STMT_DECL && strcmp(sk->name, st->name) == 0) break;
            MslRefCnt rc = { st->name, 0, 0 }; Skl2StmtList one = { stmts->items + k, 1u, 0u }; (void)skl2_walk_stmts(&one, msl_ref_stmt_cb, &rc); if (rc.count > 0 || rc.written) break;
        }
    } return sink;
}
static int msl_is_simple_id(const char *s) { if (s == NULL || *s == '\0') return 0; for (const char *p = s; *p != '\0'; ++p) if (!msl_is_idch(*p) && *p != '.') return 0; return 1; }
static size_t msl_last_use(const Skl2StmtList *stmts, size_t from, const char *name) {
    size_t last = from; for (size_t k = from + 1u; k < stmts->len; ++k) { MslRefCnt rc = { name, 0, 0 }; Skl2StmtList one = { stmts->items + k, 1u, 0u };
        if (stmts->items[k]->kind == STMT_DECL && strcmp(stmts->items[k]->name, name) == 0) { if (stmts->items[k]->e1 != NULL) skl2_walk_expr(stmts->items[k]->e1, msl_ref_expr_cb, &rc); if (rc.count > 0) last = k; break; }
        (void)skl2_walk_stmts(&one, msl_ref_stmt_cb, &rc); if (rc.count > 0 || rc.written) last = k; } return last;
}
static void msl_release_dead(MslCompiler *mc, const uint32_t *dead, size_t a, size_t b) { uint32_t r = 0u; for (size_t k = a; dead != NULL && k <= b; ++k) r += dead[k]; if (r > 0u) { mc->cur_regs -= r; mc->scopes[mc->scope_depth - 1u].regs -= r; } }
static int msl_try_ssa_elide(MslCompiler *mc, const Skl2StmtList *stmts, const Skl2Stmt *const *sink, uint32_t *dead, size_t i, const char *name, const char *vt, const Skl2Expr *init) {
    if (strcmp(vt, "f32") != 0 && strcmp(vt, "u32") != 0 && strcmp(vt, "i32") != 0) return 0; const Skl2Expr *ex[10]; size_t wk[8], uk = 0u; int ne = 0, nw = 0; ex[ne++] = init; const char *rhs = msl_cast(mc->a, msl_emit_expr(mc, init), vt);
    for (size_t k = i + 1u; k < stmts->len; ++k) { const Skl2Stmt *nx = stmts->items[k]; if (sink != NULL && sink[k] == nx) continue;
        if (nx->kind == STMT_ASSIGN && strcmp(nx->op, "=") == 0 && nx->e1->kind == EXPR_IDENT && strcmp(nx->e1->sval, name) == 0) { MslRefCnt er = { name, 0, 0 }; skl2_walk_expr(nx->e2, msl_ref_expr_cb, &er); if (nw >= 8 || !msl_is_pure(mc, nx->e2) || er.count > 1) return 0; ex[ne++] = nx->e2; wk[nw++] = k; continue; }
        MslRefCnt nr = { name, 0, 0 }; Skl2StmtList one = { stmts->items + k, 1u, 0u }; (void)skl2_walk_stmts(&one, msl_ref_stmt_cb, &nr); if (nr.written) return 0; if (nr.count > 0) { if (nr.count != 1 || nw == 0 || (nx->kind != STMT_ASSIGN && nx->kind != STMT_EXPR && !(nx->kind == STMT_DECL && strcmp(nx->name, name) != 0))) return 0; MslRefCnt tr = { name, 0, 0 }; Skl2StmtList rest = { stmts->items + k + 1u, stmts->len - k - 1u, 0u }; (void)skl2_walk_stmts(&rest, msl_ref_stmt_cb, &tr); if (tr.count > 0 || tr.written) return 0; uk = k; break; }
        if (nx->kind == STMT_SHARED || (nx->kind == STMT_DECL && (nx->e1 == NULL || msl_is_pure_ex(mc, nx->e1, 2)))) continue; if (nx->kind == STMT_ASSIGN && nx->e1 != NULL && msl_is_pure_ex(mc, nx->e2, 2)) { const Skl2Expr *t = nx->e1; while (t->kind == EXPR_FIELD || t->kind == EXPR_INDEX) t = t->a; const MslVar *wv = t->kind == EXPR_IDENT ? msl_lookup_var(mc, t->sval) : NULL; int hit = (t->kind == EXPR_IDENT && skl2_map_has(&mc->smem, t->sval)) || (wv != NULL && msl_body_uses_id(rhs, wv->cname)); for (int j = 0; !hit && t->kind == EXPR_IDENT && j < ne; ++j) { MslRefCnt wr = { t->sval, 0, 0 }; skl2_walk_expr(ex[j], msl_ref_expr_cb, &wr); if (wr.count > 0) hit = 1; } if (!hit) continue; } return 0;
    } if (uk == 0u) return 0; if (dead != NULL) { if (dead[i] > 0u && uk > i) { dead[uk] += dead[i]; dead[i] = 0u; } for (int j = 0; j < nw; ++j) if (dead[wk[j]] > 0u) { dead[uk] += dead[wk[j]]; dead[wk[j]] = 0u; } } MslVar *mv = (MslVar *)skl2_arena_alloc(mc->a, sizeof(MslVar)); *mv = (MslVar){ vt, rhs, msl_is_uni_expr(mc, init), 1 }; skl2_map_set(&mc->scopes[mc->scope_depth - 1u].vars, name, mv); return 1; }
static const char *msl_fold_decl_if(MslCompiler *mc, const Skl2StmtList *stmts, size_t *ip, const char *nm, const char *vt, const Skl2Expr *ie, int *out_mrd) {
    if (ie == NULL || !msl_is_pure(mc, ie) || *ip + 1u >= stmts->len) return NULL;
    const Skl2Stmt *nx = stmts->items[*ip + 1u], *cs[4]; int nc = 0, ds = 0, mr = 0; Skl2MetaVal cv;
    while ((nx->kind == STMT_IF || nx->kind == STMT_IF_CONSTEXPR) && nx->else_body.len == 0u && nx->body.len == 1u && nc < 4 && !skl2_try_eval_meta(mc->a, nx->e1, &mc->consts, &cv)) { cs[nc++] = nx; nx = nx->body.items[0]; }
    if (nc == 0 || nx->kind != STMT_ASSIGN || strcmp(nx->op, "=") != 0 || nx->e1->kind != EXPR_IDENT || strcmp(nx->e1->sval, nm) != 0 || !msl_is_pure_ex(mc, nx->e2, 2)) return NULL;
    MslRefCnt rc = { nm, 0, 0 }; for (int j = 0; j < nc; ++j) { if (!msl_is_pure_ex(mc, cs[j]->e1, 2)) return NULL; skl2_walk_expr(cs[j]->e1, msl_ref_expr_cb, &rc); if (out_mrd != NULL) { skl2_walk_expr(cs[j]->e1, msl_sync_expr_cb, &ds); if (!msl_is_pure(mc, cs[j]->e1)) mr = 1; } }
    skl2_walk_expr(nx->e2, msl_ref_expr_cb, &rc); if (out_mrd != NULL) { skl2_walk_expr(nx->e2, msl_sync_expr_cb, &ds); if (!msl_is_pure(mc, nx->e2)) mr = 1; }
    if (rc.count > 0 || ds) return NULL; if (out_mrd != NULL) *out_mrd = mr;
    const char *cc = msl_emit_cond(mc, cs[0]->e1); for (int j = 1; j < nc; ++j) cc = skl2_arena_sprintf(mc->a, "(%s && %s)", cc, msl_emit_cond(mc, cs[j]->e1));
    (*ip)++; return skl2_arena_sprintf(mc->a, "(%s ? %s : %s)", cc, msl_cast(mc->a, msl_emit_expr(mc, nx->e2), vt), msl_cast(mc->a, msl_emit_expr(mc, ie), vt));
}
static void msl_find_imm_init(MslCompiler *mc, const Skl2StmtList *sl, const char *name, int *found, int *bad) {
    msl_push_scope(mc); for (size_t k = 0u; k < sl->len && !*bad; ++k) {
        const Skl2Stmt *s = sl->items[k]; Skl2MetaVal cv, sv, ev;
        if (s->kind == STMT_DECL && strcmp(s->name, name) == 0) { MslRefCnt r = { name, 0, 0 }; if (s->e1 != NULL) skl2_walk_expr(s->e1, msl_ref_expr_cb, &r); if (!*found && r.count > 0) *bad = 1; break; }
        if (s->kind == STMT_DECL && s->e1 != NULL && (strcmp(s->vtype, "u32") == 0 || strcmp(s->vtype, "i32") == 0) && msl_is_imm_tree(mc, s->e1, 8)) { MslRefCnt dr = { s->name, 0, 0 }; Skl2StmtList rt = { sl->items + k + 1u, sl->len - k - 1u, 0u }; (void)skl2_walk_stmts(&rt, msl_ref_stmt_cb, &dr); if (!dr.written) { MslVar *mv = (MslVar *)skl2_arena_alloc(mc->a, sizeof(MslVar)); *mv = (MslVar){ s->vtype, "0u", 0, 3 }; skl2_map_set(&mc->scopes[mc->scope_depth - 1u].vars, s->name, mv); } }
        if (s->kind == STMT_ASSIGN && strcmp(s->op, "=") == 0 && s->e1->kind == EXPR_IDENT && strcmp(s->e1->sval, name) == 0) { MslRefCnt r = { name, 0, 0 }; skl2_walk_expr(s->e2, msl_ref_expr_cb, &r); if (*found || r.count > 0 || !msl_is_imm_tree(mc, s->e2, 8)) *bad = 1; else *found = 1; continue; }
        if ((s->kind == STMT_IF || s->kind == STMT_IF_CONSTEXPR) && skl2_try_eval_meta(mc->a, s->e1, &mc->consts, &cv)) { msl_find_imm_init(mc, skl2_meta_truthy(&cv) ? &s->body : &s->else_body, name, found, bad); continue; }
        if (s->kind == STMT_UNROLL && skl2_try_eval_meta(mc->a, s->e1, &mc->consts, &sv) && skl2_try_eval_meta(mc->a, s->e2, &mc->consts, &ev) && sv.kind == META_INT && ev.kind == META_INT) { if (ev.ival > sv.ival) { int had = skl2_map_has(&mc->consts, s->name); void *old = skl2_map_get(&mc->consts, s->name); for (int64_t iv = sv.ival; iv < ev.ival && !*bad; ++iv) { Skl2MetaVal imv = { .kind = META_INT, .ival = iv }; skl2_map_set(&mc->consts, s->name, &imv); msl_find_imm_init(mc, &s->body, name, found, bad); } if (had) skl2_map_set(&mc->consts, s->name, old); else skl2_map_del(&mc->consts, s->name); } continue; }
        MslRefCnt r = { name, 0, 0 }; Skl2StmtList one = { sl->items + k, 1u, 0u }; (void)skl2_walk_stmts(&one, msl_ref_stmt_cb, &r); if (r.written || (!*found && r.count > 0)) *bad = 1;
    } msl_pop_scope(mc);
}
static void msl_br_expr_cb(const Skl2Expr *e, void *ctx) { if (e->kind == EXPR_TERNARY || (e->kind == EXPR_BIN && (strcmp(e->op, "&&") == 0 || strcmp(e->op, "||") == 0))) *(int *)ctx = 1; }
static int msl_is_pure_stg(const MslCompiler *mc, const Skl2Stmt *s) { return s->kind == STMT_EXPR && s->e1 != NULL && s->e1->kind == EXPR_CALL && s->e1->sval != NULL && strncmp(s->e1->sval, "stg", 3u) == 0 && !msl_is_dev_sync(s->e1->sval) && s->e1->arg_count == 2u && msl_is_pure_ex(mc, s->e1->args[0], 2) && msl_is_pure_ex(mc, s->e1->args[1], 2); }
static int msl_find_single_use(const MslCompiler *mc, const Skl2StmtList *stmts, const Skl2Stmt *const *sink, size_t start, const char *name, const char *rhs, int mrd, size_t *out_uk) {
    int prd = mrd == 2 ? 3 : 2;
    for (size_t k = start; k < stmts->len; ++k) {
        const Skl2Stmt *nx = stmts->items[k]; Skl2MetaVal cv; if (sink != NULL && sink[k] == nx) continue;
        if ((nx->kind == STMT_IF || nx->kind == STMT_IF_CONSTEXPR) && skl2_try_eval_meta(mc->a, nx->e1, &mc->consts, &cv)) {
            const Skl2StmtList *cb = skl2_meta_truthy(&cv) ? &nx->body : &nx->else_body; MslRefCnt cr = { name, 0, 0 }; size_t sub = 0u;
            if (*name != '\0') (void)skl2_walk_stmts(cb, msl_ref_stmt_cb, &cr);
            if (*name != '\0' && cr.count == 1) { if (msl_find_single_use(mc, cb, NULL, 0u, name, rhs, mrd, &sub)) { *out_uk = k; return 1; } return 0; }
            if (cr.count == 0 && msl_find_single_use(mc, cb, NULL, 0u, "", rhs, mrd, &sub) == 2) continue;
            return 0;
        }
        if (*name != '\0') {
            MslRefCnt nr = { name, 0, 0 };
            if (nx->kind == STMT_DECL && strcmp(nx->name, name) != 0 && nx->e1 != NULL) skl2_walk_expr(nx->e1, msl_ref_expr_cb, &nr);
            else if (nx->kind == STMT_ASSIGN || nx->kind == STMT_EXPR) skl2_walk_stmt_exprs(nx, 0, msl_ref_expr_cb, &nr);
            else if (mrd != 2 && (nx->kind == STMT_IF || nx->kind == STMT_IF_CONSTEXPR || nx->kind == STMT_FOR || nx->kind == STMT_PIPELINE_FOR) && nx->e1 != NULL) skl2_walk_expr(nx->e1, msl_ref_expr_cb, &nr);
            if (nr.count == 1) { int br = 0; if (mrd == 2) skl2_walk_stmt_exprs(nx, 0, msl_br_expr_cb, &br); if (!br) { *out_uk = k; return 1; } return 0; }
        }
        if (nx->kind == STMT_SHARED || (nx->kind == STMT_DECL && (*name == '\0' || strcmp(nx->name, name) != 0) && (!mrd || nx->e1 == NULL || msl_is_pure_ex(mc, nx->e1, prd))) || (!mrd && nx->kind == STMT_EXPR) || (mrd == 3 && msl_is_pure_stg(mc, nx))) continue;
        if (nx->kind == STMT_ASSIGN && nx->e1 != NULL && (!mrd || msl_is_pure_ex(mc, nx->e2, prd))) { const Skl2Expr *t = nx->e1; while (t->kind == EXPR_FIELD || t->kind == EXPR_INDEX) t = t->a; const MslVar *wv = t->kind == EXPR_IDENT ? msl_lookup_var(mc, t->sval) : NULL; if ((!mrd || t->kind != EXPR_IDENT || !skl2_map_has(&mc->smem, t->sval)) && (wv == NULL || !msl_body_uses_id(rhs, wv->cname))) continue; }
        return 0;
    } return *name == '\0' ? 2 : 0;
}
static int msl_try_elide_decl(MslCompiler *mc, const Skl2StmtList *stmts, const Skl2Stmt *const *sink, uint32_t *dead, size_t *ip, int allow_mem) {
    size_t i = *ip, fi = i; const Skl2Stmt *st = stmts->items[i], *sk = sink != NULL ? sink[i] : NULL; if (sk == NULL && st->kind != STMT_DECL) return 0;
    const char *name = sk != NULL ? sk->name : st->name, *vt = sk != NULL ? sk->vtype : st->vtype, *frhs = NULL; const Skl2Expr *init = sk != NULL ? st->e2 : st->e1;
    Skl2MetaVal lmv; int is_lane = init != NULL && (init->kind == EXPR_FIELD || (init->kind == EXPR_INDEX && skl2_try_eval_meta(mc->a, init->b, &mc->consts, &lmv) && lmv.kind == META_INT)) && init->a->kind == EXPR_IDENT && !skl2_map_has(&mc->smem, init->a->sval);
    int pure = init == NULL || is_lane || msl_is_pure(mc, init) || msl_is_imm_expr(init), mrd = 0;
    if (!pure) { int ds = 0; if (!allow_mem || !msl_is_pure_ex(mc, init, 3)) return 0; skl2_walk_expr(init, msl_sync_expr_cb, &ds); if (ds) return 0; mrd = msl_is_pure_ex(mc, init, 1) ? 3 : (msl_is_pure_ex(mc, init, 2) ? 1 : 2); }
    MslRefCnt rc = { name, 0, 0 }; Skl2StmtList tail = { stmts->items + i + 1u, stmts->len - i - 1u, 0u }; (void)skl2_walk_stmts(&tail, msl_ref_stmt_cb, &rc);
    if (rc.count == 0) return pure;
    if (init == NULL) {
        if ((strcmp(vt, "u32") != 0 && strcmp(vt, "i32") != 0) || rc.count > 16) return 0; int found = 0, bad = 0; msl_find_imm_init(mc, &tail, name, &found, &bad); if (!found || bad) return 0;
        MslVar *mv = (MslVar *)skl2_arena_alloc(mc->a, sizeof(MslVar)); *mv = (MslVar){ vt, "0u", 0, 3 }; skl2_map_set(&mc->scopes[mc->scope_depth - 1u].vars, name, mv); return 1; }
    if (rc.written) {
        if (pure && msl_try_ssa_elide(mc, stmts, sink, dead, i, name, vt, init)) return 1;
        if (!pure || i + 1u >= stmts->len) return 0;
        MslRefCnt rc2 = { name, 0, 0 }; Skl2StmtList t2 = { stmts->items + i + 2u, stmts->len - i - 2u, 0u }; (void)skl2_walk_stmts(&t2, msl_ref_stmt_cb, &rc2);
        if (rc2.written || rc2.count > 1 || (frhs = msl_fold_decl_if(mc, stmts, &fi, name, vt, init, &mrd)) == NULL || (mrd && !allow_mem)) return 0;
        if (rc2.count == 0) { if (mrd) return 0; *ip = fi; return 1; } rc = rc2;
    }
    int ok = frhs == NULL && msl_is_imm_expr(init), is_bin = 0, is_immb = ok; size_t uk = stmts->len - 1u; const char *bn = (frhs == NULL && !ok && init->kind == EXPR_IDENT) ? init->sval : ((frhs == NULL && !ok && is_lane) ? init->a->sval : NULL);
    if (frhs == NULL && !ok && bn == NULL && init->kind == EXPR_BIN && (strcmp(vt, "u32") == 0 || strcmp(vt, "i32") == 0) && skl2_str_in_list(init->op, kMslBop, 8u)) { int ia = msl_is_imm_tree(mc, init->a, 8), ib = msl_is_imm_tree(mc, init->b, 8); if (ia && ib) { ok = 1; is_immb = 1; uk = i; } else if ((ia || ib) && rc.count <= 4) { const Skl2Expr *v = ia ? init->b : init->a; if (v->kind == EXPR_IDENT) { bn = v->sval; is_bin = 1; } } }
    if (bn != NULL) {
        const MslVar *sv = msl_lookup_var(mc, bn);
        if (!is_lane && !is_bin && (sv == NULL || (sv->ssa == 3 && strcmp(sv->vtype, vt) == 0))) { ok = 1; is_immb = sv != NULL; uk = i; }
        else if (sv != NULL && !sv->ssa && msl_is_simple_id(sv->cname) && (!is_lane ? strcmp(sv->vtype, vt) == 0 : (strcmp(sv->vtype, "u64") != 0 && msl_type_regs(sv->vtype) >= 2u && strcmp(msl_vec_elem(sv->vtype), vt) == 0))) {
            size_t lu = msl_last_use(stmts, i, name); MslRefCnt sr = { bn, 0, 0 }; Skl2StmtList win = { stmts->items + i + 1u, lu > i ? lu - i : 0u, 0u };
            (void)skl2_walk_stmts(&win, msl_ref_stmt_cb, &sr); if (lu > i && !sr.written) { ok = 1; uk = lu; }
        }
    }
    const char *rhs = frhs != NULL ? frhs : (ok || rc.count == 1 ? msl_cast(mc->a, msl_emit_expr(mc, init), vt) : NULL);
    if (!ok && rc.count == 1 && msl_find_single_use(mc, stmts, sink, fi + 1u, name, rhs, mrd, &uk) == 1) ok = 1;
    if (!ok) return 0; if (mrd == 1 || mrd == 2) msl_flush_stg(mc); *ip = fi;
    if (dead != NULL) for (size_t dk = i; dk <= fi; ++dk) if (dead[dk] > 0u && uk > dk) { dead[uk] += dead[dk]; dead[dk] = 0u; }
    MslVar *mv = (MslVar *)skl2_arena_alloc(mc->a, sizeof(MslVar)); *mv = (MslVar){ vt, rhs, frhs != NULL ? 0 : msl_is_uni_expr(mc, init), mrd == 2 ? 4 : (is_immb ? 3 : 2) };
    skl2_map_set(&mc->scopes[mc->scope_depth - 1u].vars, name, mv); return 1;
}
static int msl_is_early_ret(MslCompiler *mc, const Skl2Stmt *st) { Skl2MetaVal cv; return (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) && st->else_body.len == 0u && st->body.len == 1u && st->body.items[0]->kind == STMT_RETURN && !skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &cv); }
static void msl_flush_stg(MslCompiler *mc) {
    int n = mc->stg_n, ind = mc->stg_ind, i = 0; if (n == 0) return; else mc->stg_n = 0;
    if (n == 4) { skl2_buf_printf(&mc->body, "%*sskl2_stg128_u32x4(%s, skl2_pack_u32x4(%s, %s, %s, %s));\n", ind, "", mc->stg_addr[0], mc->stg_val[0], mc->stg_val[1], mc->stg_val[2], mc->stg_val[3]); return; }
    if (n >= 2) { skl2_buf_printf(&mc->body, "%*sskl2_stg64_u32x2(%s, skl2_pack_u32x2(%s, %s));\n", ind, "", mc->stg_addr[0], mc->stg_val[0], mc->stg_val[1]); i = 2; } for (; i < n; ++i) skl2_buf_printf(&mc->body, "%*sskl2_stg32_u32(%s, %s);\n", ind, "", mc->stg_addr[i], mc->stg_val[i]);
}
static void msl_flush_vwr(MslCompiler *mc) {
    int n = mc->vwr_n, ind = mc->vwr_ind; if (n == 0) return; else mc->vwr_n = 0;
    if (n == mc->vwr_len) { if (n == 4) skl2_buf_printf(&mc->body, "%*s%s = skl2_pack_%s(%s, %s, %s, %s);\n", ind, "", mc->vwr_var, mc->vwr_vt, mc->vwr_val[0], mc->vwr_val[1], mc->vwr_val[2], mc->vwr_val[3]); else skl2_buf_printf(&mc->body, "%*s%s = skl2_pack_u32x2(%s, %s);\n", ind, "", mc->vwr_var, mc->vwr_val[0], mc->vwr_val[1]); return; }
    for (int i = 0; i < n; ++i) skl2_buf_printf(&mc->body, "%*s(%s.v[%du]) = %s;\n", ind, "", mc->vwr_var, i, mc->vwr_val[i]); }
static void msl_strip_parens(const char **sp, size_t *np) {
    const char *s = *sp; size_t n = *np; while (n >= 2u && s[0] == '(' && s[n - 1u] == ')') {
        int d = 0, ok = 1; for (size_t i = 0u; i + 1u < n; ++i) { d += (s[i] == '(') - (s[i] == ')'); if (d == 0) { ok = 0; break; } }
        if (!ok) break; else { ++s; n -= 2u; } } *sp = s; *np = n; }
static size_t msl_rfind_add(const char *s, size_t n) { int d = 0; for (size_t i = n; i >= 3u; --i) { d += (s[i - 1u] == ')') - (s[i - 1u] == '('); if (d == 0 && memcmp(s + i - 3u, " + ", 3u) == 0) return i; } return 0u; }
static int msl_peel_add_u32(Skl2Arena *a, const char *s, size_t n, const char **ob, uint64_t *ok) {
    msl_strip_parens(&s, &n); size_t p = n > 4u && s[n - 1u] == 'u' ? n - 1u : 0u;
    while (p > 0u && s[p - 1u] >= '0' && s[p - 1u] <= '9') --p;
    if (p > 0u && p < n - 1u && p >= 3u && memcmp(s + p - 3u, " + ", 3u) == 0) { const char *b = s; size_t bl = p - 3u; msl_strip_parens(&b, &bl); *ob = skl2_arena_sprintf(a, "%.*s", (int)bl, b); *ok = strtoull(s + p, NULL, 10); return 1; }
    size_t sp = msl_rfind_add(s, n); const char *rb = NULL; uint64_t rk = 0ull;
    if (sp >= 3u && s[sp] == '(' && s[n - 1u] == ')' && msl_peel_add_u32(a, s + sp, n - sp, &rb, &rk)) { *ob = skl2_arena_sprintf(a, "%.*s + %s", (int)(sp - 3u), s, rb); *ok = rk; return 1; }
    *ob = skl2_arena_sprintf(a, "%.*s", (int)n, s); *ok = 0ull; return 0;
}
static void msl_split_addr_off(Skl2Arena *a, const char *s, const char **ob, uint64_t *oo) {
    size_t n = strlen(s); msl_strip_parens(&s, &n); size_t p = n > 5u && s[n - 2u] == 'u' && s[n - 1u] == 'l' ? n - 2u : 0u;
    while (p > 0u && s[p - 1u] >= '0' && s[p - 1u] <= '9') --p;
    if (p > 0u && p < n - 2u && p >= 3u && memcmp(s + p - 3u, " + ", 3u) == 0) { const char *b = s; size_t bl = p - 3u; msl_strip_parens(&b, &bl); *ob = skl2_arena_sprintf(a, "%.*s", (int)bl, b); *oo = strtoull(s + p, NULL, 10); return; }
    if (n > 6u && memcmp(s + n - 6u, " * 4ul", 6u) == 0) {
        size_t e = n - 6u, sp = msl_rfind_add(s, e);
        if (sp >= 3u) { const char *ib = NULL, *pb = s; size_t pl = sp - 3u; uint64_t ik = 0ull; msl_strip_parens(&pb, &pl); (void)msl_peel_add_u32(a, s + sp, e - sp, &ib, &ik); *ob = skl2_arena_sprintf(a, "%.*s+(%s)*4", (int)pl, pb, ib); *oo = ik * 4ull; return; }
    }
    *ob = skl2_arena_sprintf(a, "%.*s", (int)n, s); *oo = 0ull;
}
static const Skl2Expr *msl_unwrap_ldg32(const MslCompiler *mc, const Skl2Expr *e, int f32, int *sys) {
    if (e == NULL || (f32 && (e->kind != EXPR_CALL || e->arg_count != 1u || strcmp(e->sval, "u32_as_f32") != 0))) return NULL; if (f32) e = e->args[0];
    if (e->kind != EXPR_CALL || e->arg_count != 1u || (strcmp(e->sval, "ldg32_stream") != 0 && strcmp(e->sval, "ldg32_persist") != 0 && strcmp(e->sval, "ldg32_sys") != 0) || !msl_is_pure_ex(mc, e->args[0], 1)) return NULL;
    if (strcmp(e->sval, "ldg32_sys") == 0) *sys = 1; return e->args[0]; }
static int msl_try_coalesce_ldg32(MslCompiler *mc, const Skl2StmtList *stmts, const Skl2Stmt *const *sink, uint32_t *dead, size_t *ip, int ind) {
    size_t idx[4]; int isd[4], syss[4], uni[4], n = 0; const char *nms[4], *vts[4], *cns[4], *b0 = NULL, *a0 = NULL; uint64_t o0 = 0ull;
    for (size_t k = *ip; k < stmts->len && n < 4; ++k) {
        const Skl2Stmt *s = stmts->items[k], *sk = sink != NULL ? sink[k] : NULL; if (s->kind == STMT_SHARED || sk == s) continue;
        int d = s->kind == STMT_DECL || sk != NULL, sys = 0, dep = 0; const char *nm, *vt, *cn = NULL; const Skl2Expr *ie;
        if (d) { nm = sk != NULL ? sk->name : s->name; vt = sk != NULL ? sk->vtype : s->vtype; ie = sk != NULL ? s->e2 : s->e1; }
        else if (s->kind == STMT_ASSIGN && strcmp(s->op, "=") == 0 && s->e1->kind == EXPR_IDENT) { const MslVar *lv = msl_lookup_var(mc, s->e1->sval); if (lv == NULL) break; nm = s->e1->sval; vt = lv->vtype; cn = lv->cname; ie = s->e2; }
        else break;
        if (strcmp(vt, "u32") != 0 && strcmp(vt, "f32") != 0 && strcmp(vt, "i32") != 0) break;
        const Skl2Expr *ae = msl_unwrap_ldg32(mc, ie, strcmp(vt, "f32") == 0, &sys); if (ae == NULL) break;
        for (int j = 0; j < n && !dep; ++j) { MslRefCnt rc = { nms[j], 0, 0 }; skl2_walk_expr(ae, msl_ref_expr_cb, &rc); if (strcmp(nms[j], nm) == 0 || rc.count > 0) dep = 1; }
        if (dep) break;
        const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, ae)), *bi = NULL; uint64_t oi = 0ull; msl_split_addr_off(mc->a, ac, &bi, &oi);
        if (n == 0) { b0 = bi; o0 = oi; a0 = ac; } else if (strcmp(bi, b0) != 0 || oi != o0 + (uint64_t)n * 4ull) break;
        idx[n] = k; isd[n] = d; syss[n] = sys; uni[n] = d ? msl_decl_uni(mc, stmts, k, nm, ie) : 0; nms[n] = nm; vts[n] = vt; cns[n++] = cn;
    }
    if (n < 2) return 0;
    msl_flush_stg(mc); msl_flush_vwr(mc); int use = n == 4 ? 4 : 2; uint32_t lid = ++mc->next_id; skl2_buf_printf(&mc->body, "%*sskl2_u32x%d _lv%u = skl2_ldg%d(%s);\n", ind, "", use, lid, use * 32, a0);
    for (int j = 0; j < use; ++j) {
        if (syss[j]) mc->seen_dev_sync = 1;
        const char *ev = strcmp(vts[j], "f32") == 0 ? skl2_arena_sprintf(mc->a, "as_type<float>(_lv%u.v[%d])", lid, j) : (strcmp(vts[j], "i32") == 0 ? skl2_arena_sprintf(mc->a, "int(_lv%u.v[%d])", lid, j) : skl2_arena_sprintf(mc->a, "_lv%u.v[%d]", lid, j));
        if (isd[j]) { if (dead != NULL && dead[idx[j]] > 0u) { msl_release_dead(mc, dead, idx[j], idx[j]); dead[idx[j]] = 0u; } const char *cn = msl_bind_var(mc, nms[j], vts[j], uni[j]); if (!uni[j] && dead != NULL) dead[msl_last_use(stmts, idx[j], nms[j])] += msl_type_regs(vts[j]); if (j == 0 || !isd[j - 1] || strcmp(msl_ctype(vts[j]), msl_ctype(vts[j - 1])) != 0) skl2_buf_printf(&mc->body, "%*s%s %s = %s", ind, "", msl_ctype(vts[j]), cn, ev); else skl2_buf_printf(&mc->body, ", %s = %s", cn, ev); if (j + 1 == use || !isd[j + 1] || strcmp(msl_ctype(vts[j + 1]), msl_ctype(vts[j])) != 0) skl2_buf_puts(&mc->body, ";\n"); }
        else { skl2_map_del(&mc->zero_vars, cns[j]); skl2_buf_printf(&mc->body, "%*s%s = %s;\n", ind, "", cns[j], ev); }
    }
    *ip = idx[use - 1]; return 1;
}
static int msl_try_coalesce_stg32(MslCompiler *mc, const Skl2Expr *e, int ind) {
    if (e->kind != EXPR_CALL || e->arg_count != 2u || (strcmp(e->sval, "stg32") != 0 && strcmp(e->sval, "stg32_stream") != 0 && strcmp(e->sval, "stg32_sys") != 0) || !msl_is_pure_ex(mc, e->args[0], 1) || !msl_is_pure_ex(mc, e->args[1], 1)) return 0;
    msl_flush_vwr(mc); if (strcmp(e->sval, "stg32_sys") == 0) mc->seen_dev_sync = 1;
    const char *ac = msl_as_u64(mc->a, msl_emit_expr(mc, e->args[0])), *base = NULL; uint64_t off = 0ull;
    MslVal v = msl_emit_expr(mc, e->args[1]); const char *vc = strcmp(v.vtype, "f32") == 0 ? skl2_arena_sprintf(mc->a, "as_type<uint>(%s)", v.code) : msl_as_ct(mc->a, v, "uint");
    msl_split_addr_off(mc->a, ac, &base, &off);
    if (mc->stg_n > 0 && (mc->stg_ind != ind || mc->stg_n >= 4 || strcmp(mc->stg_base, base) != 0 || off != mc->stg_off + (uint64_t)mc->stg_n * 4ull)) msl_flush_stg(mc);
    if (mc->stg_n == 0) { mc->stg_base = base; mc->stg_off = off; mc->stg_ind = ind; }
    mc->stg_addr[mc->stg_n] = ac; mc->stg_val[mc->stg_n++] = vc; if (mc->stg_n == 4) msl_flush_stg(mc);
    return 1;
}
static void msl_emit_stmts(MslCompiler *mc, const Skl2StmtList *stmts, int ind) {
    const Skl2Stmt **sink = stmts->len > 1u ? msl_compute_sinks(mc, stmts) : NULL;
    uint32_t *dead = stmts->len > 1u ? (uint32_t *)skl2_arena_alloc(mc->a, stmts->len * sizeof(uint32_t)) : NULL; if (dead != NULL) memset(dead, 0, stmts->len * sizeof(uint32_t));
    for (size_t i = 0u; i < stmts->len; ++i) {
        size_t i0 = i; const Skl2Stmt *st = stmts->items[i]; mc->line = st->line;
        if (st->kind == STMT_SHARED || (sink != NULL && sink[i] == st) || (st->kind == STMT_EXPR && msl_try_coalesce_stg32(mc, st->e1, ind)) || msl_try_coalesce_ldg32(mc, stmts, sink, dead, &i, ind) || ((st->kind == STMT_DECL || (sink != NULL && sink[i] != NULL)) && msl_try_elide_decl(mc, stmts, sink, dead, &i, 1))) {}
        else {
            if (st->kind != STMT_UNROLL) { msl_flush_stg(mc); if (st->kind != STMT_ASSIGN) msl_flush_vwr(mc); }
            if (st->kind == STMT_DECL || (sink != NULL && sink[i] != NULL)) {
                const char *ct = msl_ctype((sink != NULL && sink[i] != NULL) ? sink[i]->vtype : st->vtype); skl2_buf_printf(&mc->body, "%*s%s ", ind, "", ct);
                for (int first = 1;; first = 0) {
                    const Skl2Stmt *sk = sink != NULL ? sink[i] : NULL; const char *nm = sk != NULL ? sk->name : st->name, *vt = sk != NULL ? sk->vtype : st->vtype;
                    const Skl2Expr *ie = sk != NULL ? st->e2 : st->e1; int uni = msl_decl_uni(mc, stmts, i, nm, ie); size_t di = i;
                    const char *rhs = msl_fold_decl_if(mc, stmts, &i, nm, vt, ie, NULL); if (rhs == NULL) rhs = ie == NULL ? "{}" : (strcmp(vt, "u64") == 0 ? msl_u64_side(mc, ie, msl_emit_expr(mc, ie), 1) : msl_cast(mc->a, msl_emit_expr(mc, ie), vt));
                    if (dead != NULL) { msl_release_dead(mc, dead, di, i); for (size_t k = di; k <= i; ++k) dead[k] = 0u; } const char *cn = msl_bind_var(mc, nm, vt, uni); if (!uni && dead != NULL) dead[msl_last_use(stmts, i, nm)] += msl_type_regs(vt);
                    if (msl_is_zero_str(rhs)) skl2_map_set(&mc->zero_vars, cn, (void *)1); skl2_buf_printf(&mc->body, "%s%s = %s", first ? "" : ", ", cn, rhs);
                    for (size_t ni; i + 1u < stmts->len; i = ni) { ni = i + 1u; if ((sink != NULL && sink[ni] == stmts->items[ni]) || ((stmts->items[ni]->kind == STMT_DECL || (sink != NULL && sink[ni] != NULL)) && msl_try_elide_decl(mc, stmts, sink, dead, &ni, 1))) continue; break; }
                    if (i + 1u >= stmts->len) break;
                    const Skl2Stmt *nx = stmts->items[i + 1u], *nsk = sink != NULL ? sink[i + 1u] : NULL;
                    if ((nx->kind != STMT_DECL && nsk == NULL) || strcmp(msl_ctype(nsk != NULL ? nsk->vtype : nx->vtype), ct) != 0) break;
                    st = stmts->items[++i]; mc->line = st->line;
                }
                skl2_buf_puts(&mc->body, ";\n");
            } else if (st->kind == STMT_ASSIGN) msl_emit_assign(mc, st, ind);
            else if (st->kind == STMT_EXPR) { const char *ec = msl_emit_expr(mc, st->e1).code; if (strcmp(ec, "0u") != 0) skl2_buf_printf(&mc->body, "%*s(void)(%s);\n", ind, "", ec); }
            else if (st->kind == STMT_RETURN || st->kind == STMT_BREAK) skl2_buf_printf(&mc->body, "%*s%s;\n", ind, "", st->kind == STMT_RETURN ? "return" : "break");
            else if (msl_is_early_ret(mc, st) && i + 1u < stmts->len && msl_is_early_ret(mc, stmts->items[i + 1u])) {
                const char *cc = msl_emit_cond(mc, st->e1);
                while (i + 1u < stmts->len && msl_is_early_ret(mc, stmts->items[i + 1u])) { ++i; cc = skl2_arena_sprintf(mc->a, "(%s || %s)", cc, msl_emit_cond(mc, stmts->items[i]->e1)); }
                skl2_buf_printf(&mc->body, "%*sif %s return;\n", ind, "", cc);
            } else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) msl_emit_if(mc, st, ind); else if (st->kind == STMT_WHILE) {
                int pds, bds = msl_loop_sync_begin(mc, stmts->items + i, &pds); msl_clear_zeros(mc);
                skl2_buf_printf(&mc->body, "%*swhile %s {\n", ind, "", msl_emit_cond(mc, st->e1));
                msl_push_scope(mc); msl_emit_stmts(mc, &st->body, ind + 2); msl_flush_stg(mc); msl_flush_vwr(mc); msl_pop_scope(mc);
                msl_loop_sync_end(mc, pds, bds); msl_clear_zeros(mc); skl2_buf_printf(&mc->body, "%*s}\n", ind, "");
            } else if (st->kind == STMT_UNROLL) {
                Skl2MetaVal sv, ev;
                if (!skl2_try_eval_meta(mc->a, st->e1, &mc->consts, &sv) || !skl2_try_eval_meta(mc->a, st->e2, &mc->consts, &ev) || sv.kind != META_INT || ev.kind != META_INT) {
                    msl_flush_stg(mc); msl_flush_vwr(mc); int pds, bds = msl_loop_sync_begin(mc, stmts->items + i, &pds), uu = msl_is_uni_expr(mc, st->e1) && msl_is_uni_expr(mc, st->e2); msl_clear_zeros(mc);
                    const char *s0 = msl_as_ct(mc->a, msl_emit_expr(mc, st->e1), "int"), *s1 = msl_as_ct(mc->a, msl_emit_expr(mc, st->e2), "int");
                    msl_push_scope(mc); const char *cn = msl_bind_var(mc, st->name, "i32", uu);
                    skl2_buf_printf(&mc->body, "%*sfor (int %s = %s; %s < %s; ++%s) {\n", ind, "", cn, s0, cn, s1, cn);
                    msl_emit_stmts(mc, &st->body, ind + 2); msl_flush_stg(mc); msl_flush_vwr(mc); msl_pop_scope(mc);
                    msl_loop_sync_end(mc, pds, bds); msl_clear_zeros(mc); skl2_buf_printf(&mc->body, "%*s}\n", ind, "");
                } else if (ev.ival > sv.ival) {
                    int had = skl2_map_has(&mc->consts, st->name); void *old = skl2_map_get(&mc->consts, st->name);
                    for (int64_t iv = sv.ival; iv < ev.ival; ++iv) {
                        Skl2MetaVal *imv = (Skl2MetaVal *)skl2_arena_alloc(mc->a, sizeof(Skl2MetaVal)); *imv = (Skl2MetaVal){ .kind = META_INT, .ival = iv };
                        skl2_map_set(&mc->consts, st->name, imv); Skl2StmtList ub = msl_flat_stmts(mc->a, &mc->consts, &st->body); msl_push_scope(mc); msl_emit_stmts(mc, &ub, ind); msl_pop_scope(mc);
                    }
                    if (had) skl2_map_set(&mc->consts, st->name, old); else skl2_map_del(&mc->consts, st->name);
                }
            } else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
                int pds, bds = msl_loop_sync_begin(mc, stmts->items + i, &pds), fu = msl_is_uni_expr(mc, st->e1); msl_clear_zeros(mc);
                MslRefCnt fr = { st->name, 0, 0 }; if (fu) { (void)skl2_walk_stmts(&st->body, msl_ref_stmt_cb, &fr); if (fr.written) fu = 0; }
                const char *ic = msl_cast(mc->a, msl_emit_expr(mc, st->e1), st->vtype), *sh = "";
                msl_push_scope(mc); const char *cn = msl_bind_var(mc, st->name, st->vtype, fu && (st->step == NULL || (st->step->kind == STMT_ASSIGN && msl_is_uni_expr(mc, st->step->e2))));
                Skl2Buf sb; skl2_buf_init(&sb);
                if (st->step != NULL) {
                    Skl2Buf sv = mc->body; mc->body = sb; msl_emit_assign(mc, st->step, 0); msl_flush_vwr(mc); sb = mc->body; mc->body = sv;
                    if (sb.len > 2u && sb.data[0] != '{' && sb.data[sb.len - 2u] == ';' && sb.data[sb.len - 1u] == '\n') { sb.data[sb.len - 2u] = '\0'; sh = (const char *)sb.data; }
                }
                skl2_buf_printf(&mc->body, "%*sfor (%s %s = %s; %s; %s) {\n", ind, "", msl_ctype(st->vtype), cn, ic, msl_emit_cond(mc, st->e2), sh);
                msl_push_scope(mc); msl_emit_stmts(mc, &st->body, ind + 2); msl_flush_stg(mc); msl_flush_vwr(mc); msl_pop_scope(mc);
                if (st->step != NULL && sh[0] == '\0') { msl_emit_assign(mc, st->step, ind + 2); msl_flush_vwr(mc); }
                skl2_buf_free(&sb); msl_loop_sync_end(mc, pds, bds); msl_clear_zeros(mc); skl2_buf_printf(&mc->body, "%*s}\n", ind, ""); msl_pop_scope(mc);
            }
        }
        msl_release_dead(mc, dead, i0, i);
    }
}
static void msl_emit_preamble(Skl2Buf *out) {
    static const char *const kPreamble[] = {
        "#include <metal_stdlib>\nusing namespace metal;\nstruct skl2_u32x2 { uint v[2]; };\nstruct skl2_f32x2 { float v[2]; };\nstruct skl2_u32x4 { uint v[4]; };\nstruct skl2_f32x4 { float v[4]; };\nstruct skl2_u32x8 { uint v[8]; };\nstruct skl2_sim_tmap2d_t { ulong base_addr; uint dim_x, dim_y, stride_y_bytes, box_x, box_y, elem_bytes; };\n",
        "static inline threadgroup uchar *skl2_smem_at(threadgroup uchar *st, threadgroup uchar *dy, uint off, uint dbase) { return off < dbase ? (st + off) : (dy + (off - dbase)); }\nstatic inline uint skl2_param_u32(constant uchar *kp, uint off) { return ((off & 3u) == 0u) ? *(constant uint *)(kp + off) : (uint(kp[off]) | (uint(kp[off + 1u]) << 8u) | (uint(kp[off + 2u]) << 16u) | (uint(kp[off + 3u]) << 24u)); }\nstatic inline ulong skl2_param_u64(constant uchar *kp, uint off) { return ulong(skl2_param_u32(kp, off)) | (ulong(skl2_param_u32(kp, off + 4u)) << 32u); }\n",
        "static inline uint skl2_u64_lo(ulong x) { return uint(x & 0xFFFFFFFFul); }\nstatic inline uint skl2_u64_hi(ulong x) { return uint(x >> 32u); }\nstatic inline ulong skl2_u64_pack(uint lo, uint hi) { return ulong(lo) | (ulong(hi) << 32u); }\nstatic inline ulong skl2_u32x2_to_u64(skl2_u32x2 x) { return skl2_u64_pack(x.v[0], x.v[1]); }\nstatic inline ulong skl2_i32_to_u64(int x) { return ulong(long(x)); }\nstatic inline ulong skl2_mul_wide_u32(uint a, uint b) { return ulong(a) * ulong(b); }\nstatic inline ulong skl2_u64_set_lane(ulong base, uint lane, uint val) { return (lane == 0u) ? ((base & 0xFFFFFFFF00000000ul) | ulong(val)) : ((base & 0x00000000FFFFFFFFul) | (ulong(val) << 32u)); }\n",
        "static inline float skl2_bf16_lo(uint u) { return as_type<float>((u & 0xFFFFu) << 16u); }\nstatic inline float skl2_bf16_hi(uint u) { return as_type<float>(u & 0xFFFF0000u); }\nstatic inline uint skl2_f32_to_bf16(float x) { uint u = as_type<uint>(x); if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ((u >> 16u) | 0x0040u) & 0xFFFFu; return (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u; }\nstatic inline uint skl2_pack_bf16x2(float lo, float hi) { return (skl2_f32_to_bf16(lo) & 0xFFFFu) | ((skl2_f32_to_bf16(hi) & 0xFFFFu) << 16u); }\nstatic inline uint skl2_pack_u16x2(uint lo, uint hi) { return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16u); }\nstatic inline uint skl2_hmul2_bf16(uint a, uint b) { return skl2_pack_bf16x2(skl2_bf16_lo(a) * skl2_bf16_lo(b), skl2_bf16_hi(a) * skl2_bf16_hi(b)); }\n",
        "static inline skl2_u32x2 skl2_pack_u32x2(uint a, uint b) { skl2_u32x2 r = {{a, b}}; return r; }\nstatic inline skl2_u32x4 skl2_pack_u32x4(uint a, uint b, uint c, uint d) { skl2_u32x4 r = {{a, b, c, d}}; return r; }\nstatic inline skl2_f32x4 skl2_pack_f32x4(float a, float b, float c, float d) { skl2_f32x4 r = {{a, b, c, d}}; return r; }\nstatic inline skl2_u32x8 skl2_pack_u32x8(uint a, uint b, uint c, uint d, uint e, uint f, uint g, uint h) { skl2_u32x8 r = {{a, b, c, d, e, f, g, h}}; return r; }\nstatic inline skl2_u32x2 skl2_lo_u32x2(skl2_u32x4 x) { skl2_u32x2 r = {{x.v[0], x.v[1]}}; return r; }\nstatic inline skl2_u32x2 skl2_hi_u32x2(skl2_u32x4 x) { skl2_u32x2 r = {{x.v[2], x.v[3]}}; return r; }\nstatic inline skl2_u32x2 skl2_to_u32x2(skl2_f32x2 x) { return skl2_pack_u32x2(as_type<uint>(x.v[0]), as_type<uint>(x.v[1])); }\nstatic inline skl2_f32x2 skl2_to_f32x2(skl2_u32x2 x) { skl2_f32x2 r = {{as_type<float>(x.v[0]), as_type<float>(x.v[1])}}; return r; }\nstatic inline skl2_u32x4 skl2_to_u32x4(skl2_f32x4 x) { return skl2_pack_u32x4(as_type<uint>(x.v[0]), as_type<uint>(x.v[1]), as_type<uint>(x.v[2]), as_type<uint>(x.v[3])); }\nstatic inline skl2_f32x4 skl2_to_f32x4(skl2_u32x4 x) { return skl2_pack_f32x4(as_type<float>(x.v[0]), as_type<float>(x.v[1]), as_type<float>(x.v[2]), as_type<float>(x.v[3])); }\n",
        "static inline float skl2_maxf(float a, float b) { return isnan(a) ? b : (isnan(b) ? a : fmax(a, b)); }\nstatic inline float skl2_minf(float a, float b) { return isnan(a) ? b : (isnan(b) ? a : fmin(a, b)); }\nstatic inline float skl2_rcp(float x) { return 1.0f / x; }\nstatic inline float skl2_exp2_ftz(float x) { return (x < -126.0f) ? 0.0f : exp2(x); }\nstatic inline float skl2_expf_fast(float x) { return skl2_exp2_ftz(x * 1.44269504f); }\nstatic inline float skl2_silu(float x) { return x * skl2_rcp(1.0f + skl2_exp2_ftz(x * -1.44269504f)); }\nstatic inline float skl2_sin_ftz(float turns) { float ft = turns - floor(turns); return precise::sin(ft * 6.283185307f); }\nstatic inline float skl2_cos_ftz(float turns) { float ft = turns - floor(turns); return precise::cos(ft * 6.283185307f); }\nstatic inline float skl2_fmul_rz(float a, float b) { float p = a * b; if (!isfinite(p)) return p; float err = precise::fma(a, b, -p); if ((p > 0.0f && err < 0.0f) || (p < 0.0f && err > 0.0f)) { uint u = as_type<uint>(p); if ((u & 0x7FFFFFFFu) != 0u) p = as_type<float>(u - 1u); } return p; }\n",
        "static inline uint skl2_const_p2(uint a) { return (a != 0u && ((a & (a - 1u)) == 0u)) ? 1u : 0u; }\nstatic inline uint skl2_bswap32(uint x) { return ((x & 0xFFu) << 24u) | ((x & 0xFF00u) << 8u) | ((x >> 8u) & 0xFF00u) | ((x >> 24u) & 0xFFu); }\nstatic inline ulong skl2_bswap64(ulong x) { return (ulong(skl2_bswap32(uint(x))) << 32u) | ulong(skl2_bswap32(uint(x >> 32u))); }\nstatic inline uint skl2_prmt_i(uint a, uint c, uint sel) { uint out = 0u; for (uint i = 0u; i < 4u; ++i) { uint s = (sel >> (i * 4u)) & 0xFu; uint idx = s & 7u; uint src = idx < 4u ? a : c; uint b = (src >> ((idx & 3u) * 8u)) & 0xFFu; if ((s & 8u) != 0u) b = (b & 0x80u) != 0u ? 0xFFu : 0u; out |= b << (i * 8u); } return out; }\n",
        "static inline float skl2_e4m3_to_f32(uint b) { uint sign = (b & 0x80u) << 24u; uint absb = b & 0x7Fu; if (absb == 0x7Fu) return as_type<float>(sign | 0x7FC00000u); uint exp = absb >> 3u; uint mant = absb & 7u; if (exp == 0u) return as_type<float>(sign | as_type<uint>(float(mant) * (1.0f / 512.0f))); return as_type<float>(sign | ((exp + 120u) << 23u) | (mant << 20u)); }\nstatic inline float skl2_ue4m3_to_f32(uint b) { uint exp = (b >> 3u) & 0xFu; uint mant = b & 7u; return (exp == 0u) ? (float(mant) * (1.0f / 512.0f)) : as_type<float>(((exp + 120u) << 23u) | (mant << 20u)); }\nstatic inline float skl2_ue8m0_to_f32(uint b) { uint eb = b & 0xFFu; return (eb == 255u) ? 0.0f : ((eb == 0u) ? as_type<float>(0x00400000u) : as_type<float>(eb << 23u)); }\nstatic inline uint skl2_pow2_ceil_e8m0_bits(float amax) { if (!(amax > 0.0f)) return 0u; float sc = amax * (1.0f / 448.0f); uint exp = (as_type<uint>(sc) + 0x007FFFFFu) >> 23u; return exp > 254u ? 254u : exp; }\nstatic inline float skl2_e2m1_nib(uint nib) { uint m = nib & 7u; float v = (m == 0u) ? 0.0f : ((m == 1u) ? 0.5f : ((m == 2u) ? 1.0f : ((m == 3u) ? 1.5f : ((m == 4u) ? 2.0f : ((m == 5u) ? 3.0f : ((m == 6u) ? 4.0f : 6.0f)))))); return ((nib & 8u) != 0u) ? -v : v; }\n",
        "static inline skl2_f32x2 skl2_cvt_e2m1x2_f32x2(uint b) { skl2_f32x2 r = {{skl2_e2m1_nib(b & 0xFu), skl2_e2m1_nib((b >> 4u) & 0xFu)}}; return r; }\nstatic inline skl2_f32x4 skl2_cvt_e2m1x4_f32x4(uint w, uint sh) { uint u = w >> (sh & 31u); skl2_f32x4 r = {{skl2_e2m1_nib(u & 0xFu), skl2_e2m1_nib((u >> 4u) & 0xFu), skl2_e2m1_nib((u >> 8u) & 0xFu), skl2_e2m1_nib((u >> 12u) & 0xFu)}}; return r; }\nstatic inline skl2_f32x4 skl2_cvt_e4m3x4_f32x4(uint w) { skl2_f32x4 r = {{skl2_e4m3_to_f32(w & 0xFFu), skl2_e4m3_to_f32((w >> 8u) & 0xFFu), skl2_e4m3_to_f32((w >> 16u) & 0xFFu), skl2_e4m3_to_f32((w >> 24u) & 0xFFu)}}; return r; }\nstatic inline uint skl2_cvt_e4m3x2_bf16x2(uint w, uint sel) { uint p = skl2_prmt_i(w, 0u, sel); uint b = (p >> 4u) & 0x07F007F0u; uint t = (b + 0x00100010u) & 0x08000800u; uint bits = (b | (p & 0x80008000u)) + t * 15u; return skl2_hmul2_bf16(bits, 0x7B807B80u); }\nstatic inline skl2_u32x2 skl2_cvt_e4m3x4_bf16x4(uint w) { skl2_u32x2 r = {{skl2_cvt_e4m3x2_bf16x2(w, 0x1404u), skl2_cvt_e4m3x2_bf16x2(w, 0x3424u)}}; return r; }\n",
        "static inline uint skl2_f32_to_e4m3(float x) { uint u = as_type<uint>(x); uint sign = (u >> 24u) & 0x80u; float ax = fabs(x); if (isnan(x)) return sign | 0x7Fu; if (ax >= 448.0f) return sign | 0x7Eu; if (ax < (1.0f / 1024.0f)) return sign; if (ax < (1.0f / 64.0f)) { float s = ax * 512.0f; uint m = uint(s); float f = s - float(m); if (f > 0.5f || (f == 0.5f && ((m & 1u) != 0u))) m++; return (m >= 8u) ? (sign | 0x08u) : (sign | m); } uint au = as_type<uint>(ax); int e = int(au >> 23u) - 120; if (e <= 0) return sign | 0x08u; uint mant = (au >> 20u) & 7u; uint rem = au & 0xFFFFFu; if (rem > 0x80000u || (rem == 0x80000u && ((mant & 1u) != 0u))) { mant++; if (mant == 8u) { mant = 0u; e++; } } if (e > 15 || (e == 15 && mant >= 7u)) return sign | 0x7Eu; return sign | (uint(e) << 3u) | mant; }\n"
        "static inline uint skl2_cvt_f32x2_e4m3x2(float lo, float hi) { return skl2_f32_to_e4m3(lo) | (skl2_f32_to_e4m3(hi) << 8u); }\n"
        "static inline uint skl2_f32_to_e2m1(float x) { uint sign = (as_type<uint>(x) >> 28u) & 8u; if (isnan(x)) return 0u; float ax = fabs(x); uint c = (ax <= 0.25f) ? 0u : ((ax < 0.75f) ? 1u : ((ax <= 1.25f) ? 2u : ((ax < 1.75f) ? 3u : ((ax <= 2.5f) ? 4u : ((ax < 3.5f) ? 5u : ((ax <= 5.0f) ? 6u : 7u)))))); return sign | c; }\n"
        "static inline uint skl2_cvt_f32x2_e2m1x2(float lo, float hi) { return skl2_f32_to_e2m1(lo) | (skl2_f32_to_e2m1(hi) << 4u); }\n"
        "static inline uint skl2_cvt_f32x4_e2m1x4(skl2_f32x4 v) { return skl2_cvt_f32x2_e2m1x2(v.v[0], v.v[1]) | (skl2_cvt_f32x2_e2m1x2(v.v[2], v.v[3]) << 8u); }\n",
        "#if __METAL_VERSION__ >= 320\nstatic inline void skl2_fence_dev() { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }\n#else\nstatic inline void skl2_fence_dev() {}\n#endif\n"
        "static inline uint skl2_ldg8(ulong a) { return uint(*(const device uchar *)(uintptr_t)a); }\n"
        "static inline uint skl2_ldg16(ulong a) { if ((a & 1ul) == 0ul) return uint(*(const device ushort *)(uintptr_t)a); const device uchar *p = (const device uchar *)(uintptr_t)a; return uint(p[0]) | (uint(p[1]) << 8u); }\n"
        "static inline uint skl2_ldg32(ulong a) { if ((a & 3ul) == 0ul) return *(const device uint *)(uintptr_t)a; const device uchar *p = (const device uchar *)(uintptr_t)a; return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u); }\n"
        "static inline uint skl2_ldg32_acq(ulong a) { uint v = skl2_ldg32(a); skl2_fence_dev(); return v; }\n"
        "static inline skl2_u32x2 skl2_ldg64(ulong a) { if ((a & 3ul) == 0ul) { packed_uint2 p = *(const device packed_uint2 *)(uintptr_t)a; return skl2_pack_u32x2(p[0], p[1]); } return skl2_pack_u32x2(skl2_ldg32(a), skl2_ldg32(a + 4ul)); }\n"
        "static inline ulong skl2_ldg64_u64(ulong a) { if ((a & 7ul) == 0ul) return *(const device ulong *)(uintptr_t)a; skl2_u32x2 p = skl2_ldg64(a); return skl2_u32x2_to_u64(p); }\n"
        "static inline ulong skl2_ldg64_acq(ulong a) { ulong v = skl2_ldg64_u64(a); skl2_fence_dev(); return v; }\n"
        "static inline skl2_u32x4 skl2_ldg128(ulong a) { if ((a & 15ul) == 0ul) { uint4 v = *(const device uint4 *)(uintptr_t)a; return skl2_pack_u32x4(v.x, v.y, v.z, v.w); } if ((a & 3ul) == 0ul) { packed_uint4 v = *(const device packed_uint4 *)(uintptr_t)a; return skl2_pack_u32x4(v[0], v[1], v[2], v[3]); } return skl2_pack_u32x4(skl2_ldg32(a), skl2_ldg32(a + 4ul), skl2_ldg32(a + 8ul), skl2_ldg32(a + 12ul)); }\n"
        "static inline skl2_u32x8 skl2_ldg256(ulong a) { skl2_u32x4 l = skl2_ldg128(a), h = skl2_ldg128(a + 16ul); return skl2_pack_u32x8(l.v[0], l.v[1], l.v[2], l.v[3], h.v[0], h.v[1], h.v[2], h.v[3]); }\n",
        "static inline void skl2_stg8(ulong a, uint v) { *(device uchar *)(uintptr_t)a = uchar(v); }\nstatic inline void skl2_stg16(ulong a, uint v) { if ((a & 1ul) == 0ul) { *(device ushort *)(uintptr_t)a = ushort(v); return; } device uchar *p = (device uchar *)(uintptr_t)a; p[0] = uchar(v); p[1] = uchar(v >> 8u); }\nstatic inline void skl2_stg32_u32(ulong a, uint v) { if ((a & 3ul) == 0ul) { *(device uint *)(uintptr_t)a = v; return; } device uchar *p = (device uchar *)(uintptr_t)a; p[0] = uchar(v); p[1] = uchar(v >> 8u); p[2] = uchar(v >> 16u); p[3] = uchar(v >> 24u); }\nstatic inline void skl2_stg32_f32(ulong a, float v) { skl2_stg32_u32(a, as_type<uint>(v)); }\nstatic inline void skl2_stg64_u32x2(ulong a, skl2_u32x2 v) { if ((a & 3ul) == 0ul) { *(device packed_uint2 *)(uintptr_t)a = packed_uint2(v.v[0], v.v[1]); return; } skl2_stg32_u32(a, v.v[0]); skl2_stg32_u32(a + 4ul, v.v[1]); }\nstatic inline void skl2_stg64_f32x2(ulong a, skl2_f32x2 v) { skl2_stg64_u32x2(a, skl2_pack_u32x2(as_type<uint>(v.v[0]), as_type<uint>(v.v[1]))); }\nstatic inline void skl2_stg64_u64(ulong a, ulong v) { if ((a & 7ul) == 0ul) { *(device ulong *)(uintptr_t)a = v; return; } skl2_stg64_u32x2(a, skl2_pack_u32x2(uint(v), uint(v >> 32u))); }\nstatic inline void skl2_stg128_u32x4(ulong a, skl2_u32x4 v) { if ((a & 15ul) == 0ul) { *(device uint4 *)(uintptr_t)a = uint4(v.v[0], v.v[1], v.v[2], v.v[3]); return; } if ((a & 3ul) == 0ul) { *(device packed_uint4 *)(uintptr_t)a = packed_uint4(v.v[0], v.v[1], v.v[2], v.v[3]); return; } for (uint i = 0u; i < 4u; ++i) skl2_stg32_u32(a + ulong(i * 4u), v.v[i]); }\nstatic inline void skl2_stg128_f32x4(ulong a, skl2_f32x4 v) { skl2_stg128_u32x4(a, skl2_pack_u32x4(as_type<uint>(v.v[0]), as_type<uint>(v.v[1]), as_type<uint>(v.v[2]), as_type<uint>(v.v[3]))); }\nstatic inline void skl2_stg256_u32x8(ulong a, skl2_u32x8 v) { skl2_stg128_u32x4(a, skl2_pack_u32x4(v.v[0], v.v[1], v.v[2], v.v[3])); skl2_stg128_u32x4(a + 16ul, skl2_pack_u32x4(v.v[4], v.v[5], v.v[6], v.v[7])); }\nstatic inline void skl2_ldgsts128(threadgroup uchar *dst, ulong g_addr, uint pred) { *(threadgroup skl2_u32x4 *)dst = (pred != 0u) ? skl2_ldg128(g_addr) : skl2_pack_u32x4(0u, 0u, 0u, 0u); }\n",
        "static inline uint skl2_atomg_add_u32(ulong a, uint v) { return atomic_fetch_add_explicit((device atomic_uint *)(uintptr_t)a, v, memory_order_relaxed); }\nstatic inline uint skl2_atomg_exch_u32(ulong a, uint v) { return atomic_exchange_explicit((device atomic_uint *)(uintptr_t)a, v, memory_order_relaxed); }\nstatic inline uint skl2_atomg_max_u32(ulong a, uint v) { return atomic_fetch_max_explicit((device atomic_uint *)(uintptr_t)a, v, memory_order_relaxed); }\nstatic inline float skl2_atomg_add_f32(ulong a, float v) { return atomic_fetch_add_explicit((device atomic_float *)(uintptr_t)a, v, memory_order_relaxed); }\nstatic inline uint skl2_atomg_add_bf16x2(ulong a, uint v) { device atomic_uint *p = (device atomic_uint *)(uintptr_t)a; uint old_b = atomic_load_explicit(p, memory_order_relaxed); for (;;) { uint nb = skl2_pack_bf16x2(skl2_bf16_lo(old_b) + skl2_bf16_lo(v), skl2_bf16_hi(old_b) + skl2_bf16_hi(v)); if (atomic_compare_exchange_weak_explicit(p, &old_b, nb, memory_order_relaxed, memory_order_relaxed)) return old_b; } }\nstatic inline ulong skl2_atomg_add_u64(ulong a, ulong v) { device atomic_uint *p = (device atomic_uint *)(uintptr_t)a; uint vlo = uint(v), vhi = uint(v >> 32u); uint olo = atomic_fetch_add_explicit(p, vlo, memory_order_relaxed); uint c = (olo + vlo < olo) ? 1u : 0u; uint ohi = (vhi + c != 0u) ? atomic_fetch_add_explicit(p + 1, vhi + c, memory_order_relaxed) : atomic_load_explicit(p + 1, memory_order_relaxed); return skl2_u64_pack(olo, ohi); }\nstatic inline ulong skl2_atomg_max_u64(ulong a, ulong v) { device atomic_uint *p = (device atomic_uint *)(uintptr_t)a; uint vlo = uint(v), vhi = uint(v >> 32u); uint ohi = atomic_fetch_max_explicit(p + 1, vhi, memory_order_relaxed); uint olo = (vhi >= ohi) ? atomic_fetch_max_explicit(p, vlo, memory_order_relaxed) : atomic_load_explicit(p, memory_order_relaxed); return skl2_u64_pack(olo, ohi); }\nstatic inline ulong skl2_atomg_cas_u64(ulong a, ulong cmp, ulong val) { device atomic_uint *p = (device atomic_uint *)(uintptr_t)a; uint clo = uint(cmp), chi = uint(cmp >> 32u), vlo = uint(val), vhi = uint(val >> 32u); if (clo != vlo) { uint ohi = atomic_load_explicit(p + 1, memory_order_relaxed); if (ohi != chi) return skl2_u64_pack(atomic_load_explicit(p, memory_order_relaxed), ohi); uint exp = clo; if (atomic_compare_exchange_weak_explicit(p, &exp, vlo, memory_order_relaxed, memory_order_relaxed)) { if (vhi != chi) atomic_store_explicit(p + 1, vhi, memory_order_relaxed); return cmp; } return skl2_u64_pack(exp, atomic_load_explicit(p + 1, memory_order_relaxed)); } uint olo = atomic_load_explicit(p, memory_order_relaxed); if (olo != clo) return skl2_u64_pack(olo, atomic_load_explicit(p + 1, memory_order_relaxed)); uint exp_hi = chi; if (atomic_compare_exchange_weak_explicit(p + 1, &exp_hi, vhi, memory_order_relaxed, memory_order_relaxed)) return cmp; return skl2_u64_pack(olo, exp_hi); }\n",
        "static inline uint skl2_shfl_lane(uint lane, uint a, int mode) { if (mode == 0) return (lane ^ a) & 31u; if (mode == 1) return (lane + a < 32u) ? (lane + a) : lane; if (mode == 2) return (lane >= a) ? (lane - a) : lane; return a & 31u; }\nstatic inline uint skl2_shfl_u32(uint lane, uint v, uint a, int mode) { return simd_shuffle(v, ushort(skl2_shfl_lane(lane, a, mode))); }\nstatic inline int skl2_shfl_i32(uint lane, int v, uint a, int mode) { return as_type<int>(skl2_shfl_u32(lane, as_type<uint>(v), a, mode)); }\nstatic inline float skl2_shfl_f32(uint lane, float v, uint a, int mode) { return simd_shuffle(v, ushort(skl2_shfl_lane(lane, a, mode))); }\nstatic inline ulong skl2_shfl_u64(uint lane, ulong v, uint a, int mode) { ushort sl = ushort(skl2_shfl_lane(lane, a, mode)); return skl2_u64_pack(simd_shuffle(uint(v), sl), simd_shuffle(uint(v >> 32u), sl)); }\nstatic inline float skl2_subwarp_red(float val, uint max_mask, int is_max) { float acc = val; for (uint m = max_mask; m >= 1u; m >>= 1u) { float o = simd_shuffle_xor(acc, ushort(m)); acc = is_max ? skl2_maxf(acc, o) : (acc + o); } return acc; }\n",
        "static inline skl2_u32x4 skl2_ldsm_x4(threadgroup uchar *st, threadgroup uchar *dy, uint dbase, uint lane, uint sm_addr, int trans) { uint gid = lane >> 2u, tg = lane & 3u; skl2_u32x4 out; if (trans == 0) { for (uint m = 0u; m < 4u; ++m) { uint sa = simd_shuffle(sm_addr, ushort(m * 8u + gid)) + tg * 4u; out.v[m] = *(threadgroup uint *)skl2_smem_at(st, dy, sa, dbase); } } else { for (uint m = 0u; m < 4u; ++m) { uint a0 = simd_shuffle(sm_addr, ushort(m * 8u + 2u * tg)) + gid * 2u; uint a1 = simd_shuffle(sm_addr, ushort(m * 8u + 2u * tg + 1u)) + gid * 2u; ushort lo = *(threadgroup ushort *)skl2_smem_at(st, dy, a0, dbase); ushort hi = *(threadgroup ushort *)skl2_smem_at(st, dy, a1, dbase); out.v[m] = uint(lo) | (uint(hi) << 16u); } } return out; }\nstatic inline skl2_u32x2 skl2_ldsm_x2(threadgroup uchar *st, threadgroup uchar *dy, uint dbase, uint lane, uint sm_addr) { uint gid = lane >> 2u, tg = lane & 3u; skl2_u32x2 out; for (uint m = 0u; m < 2u; ++m) { uint sa = simd_shuffle(sm_addr, ushort(m * 8u + gid)) + tg * 4u; out.v[m] = *(threadgroup uint *)skl2_smem_at(st, dy, sa, dbase); } return out; }\nstatic inline void skl2_tma_load_2d(threadgroup uchar *dst_base, ulong tmap_ptr, uint cx, uint cy, uint tid) { if (tid != 0u) return; const device skl2_sim_tmap2d_t *tm = (const device skl2_sim_tmap2d_t *)(uintptr_t)tmap_ptr; uint eb = tm->elem_bytes != 0u ? tm->elem_bytes : 1u; uint row_b = tm->box_x * eb; for (uint y = 0u; y < tm->box_y; ++y) { threadgroup uchar *dst = dst_base + y * row_b; for (uint x = 0u; x < tm->box_x; ++x) { bool ok = (cy + y < tm->dim_y) && (cx + x < tm->dim_x); const device uchar *src = (const device uchar *)(uintptr_t)(tm->base_addr + ulong(cy + y) * ulong(tm->stride_y_bytes) + ulong(cx + x) * ulong(eb)); for (uint b = 0u; b < eb; ++b) dst[x * eb + b] = ok ? src[b] : uchar(0u); } } }\n",
        "static inline float2 skl2_bf16x2_vec(uint u) { return float2(skl2_bf16_lo(u), skl2_bf16_hi(u)); }\nstatic inline float4 skl2_e4m3x4_vec(uint w) { return float4(skl2_e4m3_to_f32(w & 0xFFu), skl2_e4m3_to_f32((w >> 8u) & 0xFFu), skl2_e4m3_to_f32((w >> 16u) & 0xFFu), skl2_e4m3_to_f32((w >> 24u) & 0xFFu)); }\nstatic inline float4 skl2_qmma_fp4b_vec(uint w) { return float4(skl2_e2m1_nib((w >> 2u) & 0xFu), skl2_e2m1_nib((w >> 10u) & 0xFu), skl2_e2m1_nib((w >> 18u) & 0xFu), skl2_e2m1_nib((w >> 26u) & 0xFu)); }\nstatic inline float4 skl2_e2m1x4_vec(uint w, uint sh) { uint u = w >> sh; return float4(skl2_e2m1_nib(u & 0xFu), skl2_e2m1_nib((u >> 4u) & 0xFu), skl2_e2m1_nib((u >> 8u) & 0xFu), skl2_e2m1_nib((u >> 12u) & 0xFu)); }\nstatic inline float skl2_fma4(float4 a, float4 b, float c) { return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, c)))); }\n",
        "static inline skl2_f32x4 skl2_hmma16816_bf16(uint lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c) { float2 a0 = skl2_bf16x2_vec(a.v[0]), a1 = skl2_bf16x2_vec(a.v[1]), a2 = skl2_bf16x2_vec(a.v[2]), a3 = skl2_bf16x2_vec(a.v[3]); float2 b0 = skl2_bf16x2_vec(b.v[0]), b1 = skl2_bf16x2_vec(b.v[1]); uint gid = lane >> 2u, tg = lane & 3u; float d0 = c.v[0], d1 = c.v[1], d2 = c.v[2], d3 = c.v[3]; float2 ra0[4], ra1[4], ra2[4], ra3[4], cb00[4], cb01[4], cb10[4], cb11[4]; for (uint kq = 0u; kq < 4u; ++kq) { ushort la = ushort((gid << 2u) | kq), lb0 = ushort(((2u * tg) << 2u) | kq), lb1 = ushort(((2u * tg + 1u) << 2u) | kq); ra0[kq] = simd_shuffle(a0, la); ra1[kq] = simd_shuffle(a1, la); ra2[kq] = simd_shuffle(a2, la); ra3[kq] = simd_shuffle(a3, la); cb00[kq] = simd_shuffle(b0, lb0); cb01[kq] = simd_shuffle(b1, lb0); cb10[kq] = simd_shuffle(b0, lb1); cb11[kq] = simd_shuffle(b1, lb1); } for (uint kq = 0u; kq < 4u; ++kq) { d0 = fma(ra0[kq].y, cb00[kq].y, fma(ra0[kq].x, cb00[kq].x, d0)); d1 = fma(ra0[kq].y, cb10[kq].y, fma(ra0[kq].x, cb10[kq].x, d1)); d2 = fma(ra1[kq].y, cb00[kq].y, fma(ra1[kq].x, cb00[kq].x, d2)); d3 = fma(ra1[kq].y, cb10[kq].y, fma(ra1[kq].x, cb10[kq].x, d3)); } for (uint kq = 0u; kq < 4u; ++kq) { d0 = fma(ra2[kq].y, cb01[kq].y, fma(ra2[kq].x, cb01[kq].x, d0)); d1 = fma(ra2[kq].y, cb11[kq].y, fma(ra2[kq].x, cb11[kq].x, d1)); d2 = fma(ra3[kq].y, cb01[kq].y, fma(ra3[kq].x, cb01[kq].x, d2)); d3 = fma(ra3[kq].y, cb11[kq].y, fma(ra3[kq].x, cb11[kq].x, d3)); } return skl2_pack_f32x4(d0, d1, d2, d3); }\n",
        "static inline skl2_f32x4 skl2_hmma1688_tf32(uint lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c) { float a0 = as_type<float>(a.v[0] & 0xFFFFE000u), a1 = as_type<float>(a.v[1] & 0xFFFFE000u), a2 = as_type<float>(a.v[2] & 0xFFFFE000u), a3 = as_type<float>(a.v[3] & 0xFFFFE000u); float b0 = as_type<float>(b.v[0] & 0xFFFFE000u), b1 = as_type<float>(b.v[1] & 0xFFFFE000u); uint gid = lane >> 2u, tg = lane & 3u; float d0 = c.v[0], d1 = c.v[1], d2 = c.v[2], d3 = c.v[3]; float ra0[4], ra1[4], ra2[4], ra3[4], cb00[4], cb01[4], cb10[4], cb11[4]; for (uint kq = 0u; kq < 4u; ++kq) { ushort la = ushort((gid << 2u) | kq), lb0 = ushort(((2u * tg) << 2u) | kq), lb1 = ushort(((2u * tg + 1u) << 2u) | kq); ra0[kq] = simd_shuffle(a0, la); ra1[kq] = simd_shuffle(a1, la); ra2[kq] = simd_shuffle(a2, la); ra3[kq] = simd_shuffle(a3, la); cb00[kq] = simd_shuffle(b0, lb0); cb01[kq] = simd_shuffle(b1, lb0); cb10[kq] = simd_shuffle(b0, lb1); cb11[kq] = simd_shuffle(b1, lb1); } for (uint kq = 0u; kq < 4u; ++kq) { d0 = fma(ra0[kq], cb00[kq], d0); d1 = fma(ra0[kq], cb10[kq], d1); d2 = fma(ra1[kq], cb00[kq], d2); d3 = fma(ra1[kq], cb10[kq], d3); } for (uint kq = 0u; kq < 4u; ++kq) { d0 = fma(ra2[kq], cb01[kq], d0); d1 = fma(ra2[kq], cb11[kq], d1); d2 = fma(ra3[kq], cb01[kq], d2); d3 = fma(ra3[kq], cb11[kq], d3); } return skl2_pack_f32x4(d0, d1, d2, d3); }\n",
        "static inline skl2_f32x4 skl2_qmma_mxf8(uint lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c, uint sa, uint sb, uint ba, uint bb, int fp4_b) { float4 a0 = skl2_e4m3x4_vec(a.v[0]), a1 = skl2_e4m3x4_vec(a.v[1]), a2 = skl2_e4m3x4_vec(a.v[2]), a3 = skl2_e4m3x4_vec(a.v[3]); float4 b0 = (fp4_b != 0) ? skl2_qmma_fp4b_vec(b.v[0]) : skl2_e4m3x4_vec(b.v[0]); float4 b1 = (fp4_b != 0) ? skl2_qmma_fp4b_vec(b.v[1]) : skl2_e4m3x4_vec(b.v[1]); float saf = skl2_ue8m0_to_f32((sa >> ((ba & 3u) * 8u)) & 0xFFu), sbf = skl2_ue8m0_to_f32((sb >> ((bb & 3u) * 8u)) & 0xFFu); uint gid = lane >> 2u, tg = lane & 3u; float sa_lo = simd_shuffle(saf, ushort((gid << 2u) | 2u)), sa_hi = simd_shuffle(saf, ushort((gid << 2u) | 3u)); float sb0 = simd_shuffle(sbf, ushort((2u * tg) << 2u)), sb1 = simd_shuffle(sbf, ushort((2u * tg + 1u) << 2u)); float4 ra0[4], ra1[4], ra2[4], ra3[4], cb00[4], cb01[4], cb10[4], cb11[4]; for (uint kq = 0u; kq < 4u; ++kq) { ushort la = ushort((gid << 2u) | kq), lb0 = ushort(((2u * tg) << 2u) | kq), lb1 = ushort(((2u * tg + 1u) << 2u) | kq); ra0[kq] = simd_shuffle(a0, la); ra1[kq] = simd_shuffle(a1, la); ra2[kq] = simd_shuffle(a2, la); ra3[kq] = simd_shuffle(a3, la); cb00[kq] = simd_shuffle(b0, lb0); cb01[kq] = simd_shuffle(b1, lb0); cb10[kq] = simd_shuffle(b0, lb1); cb11[kq] = simd_shuffle(b1, lb1); } float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f; for (uint kq = 0u; kq < 4u; ++kq) { s0 = skl2_fma4(ra0[kq], cb00[kq], s0); s1 = skl2_fma4(ra0[kq], cb10[kq], s1); s2 = skl2_fma4(ra1[kq], cb00[kq], s2); s3 = skl2_fma4(ra1[kq], cb10[kq], s3); } for (uint kq = 0u; kq < 4u; ++kq) { s0 = skl2_fma4(ra2[kq], cb01[kq], s0); s1 = skl2_fma4(ra2[kq], cb11[kq], s1); s2 = skl2_fma4(ra3[kq], cb01[kq], s2); s3 = skl2_fma4(ra3[kq], cb11[kq], s3); } return skl2_pack_f32x4(c.v[0] + s0 * sa_lo * sb0, c.v[1] + s1 * sa_lo * sb1, c.v[2] + s2 * sa_hi * sb0, c.v[3] + s3 * sa_hi * sb1); }\n",
        "static inline skl2_f32x4 skl2_omma_mxf4(uint lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c, uint sa, uint sb, uint ba, uint bb) { float4 a0l = skl2_e2m1x4_vec(a.v[0], 0u), a0h = skl2_e2m1x4_vec(a.v[0], 16u), a1l = skl2_e2m1x4_vec(a.v[1], 0u), a1h = skl2_e2m1x4_vec(a.v[1], 16u); float4 a2l = skl2_e2m1x4_vec(a.v[2], 0u), a2h = skl2_e2m1x4_vec(a.v[2], 16u), a3l = skl2_e2m1x4_vec(a.v[3], 0u), a3h = skl2_e2m1x4_vec(a.v[3], 16u); float4 b0l = skl2_e2m1x4_vec(b.v[0], 0u), b0h = skl2_e2m1x4_vec(b.v[0], 16u), b1l = skl2_e2m1x4_vec(b.v[1], 0u), b1h = skl2_e2m1x4_vec(b.v[1], 16u); float saf = skl2_ue8m0_to_f32((sa >> ((ba & 3u) * 8u)) & 0xFFu), sbf = skl2_ue8m0_to_f32((sb >> ((bb & 3u) * 8u)) & 0xFFu); uint gid = lane >> 2u, tg = lane & 3u; float sa_lo = simd_shuffle(saf, ushort((gid << 2u) | 2u)), sa_hi = simd_shuffle(saf, ushort((gid << 2u) | 3u)); float sb0 = simd_shuffle(sbf, ushort((2u * tg) << 2u)), sb1 = simd_shuffle(sbf, ushort((2u * tg + 1u) << 2u)); float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f; for (uint half_k = 0u; half_k < 2u; ++half_k) { float4 cal = (half_k == 0u) ? a0l : a2l, cah = (half_k == 0u) ? a0h : a2h, cbl = (half_k == 0u) ? a1l : a3l, cbh = (half_k == 0u) ? a1h : a3h; float4 cxl = (half_k == 0u) ? b0l : b1l, cxh = (half_k == 0u) ? b0h : b1h; for (uint kq = 0u; kq < 4u; ++kq) { ushort la = ushort((gid << 2u) | kq), lb0 = ushort(((2u * tg) << 2u) | kq), lb1 = ushort(((2u * tg + 1u) << 2u) | kq); float4 r0l = simd_shuffle(cal, la), r0h = simd_shuffle(cah, la), r1l = simd_shuffle(cbl, la), r1h = simd_shuffle(cbh, la); float4 x0l = simd_shuffle(cxl, lb0), x0h = simd_shuffle(cxh, lb0), x1l = simd_shuffle(cxl, lb1), x1h = simd_shuffle(cxh, lb1); s0 = skl2_fma4(r0h, x0h, skl2_fma4(r0l, x0l, s0)); s1 = skl2_fma4(r0h, x1h, skl2_fma4(r0l, x1l, s1)); s2 = skl2_fma4(r1h, x0h, skl2_fma4(r1l, x0l, s2)); s3 = skl2_fma4(r1h, x1h, skl2_fma4(r1l, x1l, s3)); } } return skl2_pack_f32x4(c.v[0] + s0 * sa_lo * sb0, c.v[1] + s1 * sa_lo * sb1, c.v[2] + s2 * sa_hi * sb0, c.v[3] + s3 * sa_hi * sb1); }\n\n"
    };
    for (size_t i = 0u; i < sizeof(kPreamble) / sizeof(kPreamble[0]); ++i) skl2_buf_puts(out, kPreamble[i]);
}
static Skl2StmtList msl_flat_stmts(Skl2Arena *a, const Skl2Map *consts, const Skl2StmtList *sl) {
    size_t cap = sl->len + 8u; Skl2StmtList out = { (Skl2Stmt **)skl2_arena_alloc(a, cap * sizeof(Skl2Stmt *)), 0u, cap };
    for (size_t k = 0u; k < sl->len; ++k) {
        Skl2Stmt *s = sl->items[k]; Skl2MetaVal cv;
        if ((s->kind == STMT_IF || s->kind == STMT_IF_CONSTEXPR) && skl2_try_eval_meta(a, s->e1, consts, &cv)) {
            Skl2StmtList ch = msl_flat_stmts(a, consts, skl2_meta_truthy(&cv) ? &s->body : &s->else_body);
            if (ch.len == 0u) continue;
            if (!msl_has_decl(&ch)) {
                if (out.len + ch.len > out.cap) { size_t nc = (out.len + ch.len) * 2u; Skl2Stmt **ni = (Skl2Stmt **)skl2_arena_alloc(a, nc * sizeof(Skl2Stmt *)); memcpy(ni, out.items, out.len * sizeof(Skl2Stmt *)); out.items = ni; out.cap = nc; }
                for (size_t j = 0u; j < ch.len; ++j) out.items[out.len++] = ch.items[j];
                continue;
            }
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(a, sizeof(Skl2Stmt)); *ns = *s;
            if (skl2_meta_truthy(&cv)) { ns->body = ch; ns->else_body = (Skl2StmtList){ NULL, 0u, 0u }; } else { ns->else_body = ch; ns->body = (Skl2StmtList){ NULL, 0u, 0u }; }
            s = ns;
        } else if (s->kind == STMT_IF || s->kind == STMT_IF_CONSTEXPR || s->kind == STMT_WHILE || ((s->kind == STMT_UNROLL || s->kind == STMT_FOR || s->kind == STMT_PIPELINE_FOR) && !skl2_map_has(consts, s->name))) {
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(a, sizeof(Skl2Stmt)); *ns = *s; ns->body = msl_flat_stmts(a, consts, &s->body);
            if (s->else_body.len > 0u) ns->else_body = msl_flat_stmts(a, consts, &s->else_body);
            s = ns;
        }
        if (out.len >= out.cap) { size_t nc = out.cap * 2u + 8u; Skl2Stmt **ni = (Skl2Stmt **)skl2_arena_alloc(a, nc * sizeof(Skl2Stmt *)); memcpy(ni, out.items, out.len * sizeof(Skl2Stmt *)); out.items = ni; out.cap = nc; }
        out.items[out.len++] = s;
    } return out;
}
static Skl2KernelImage *msl_compile_one(Skl2Arena *a, Skl2Err *err, const Skl2LoweredKernel *kdef, const Skl2Map *consts, Skl2Buf *out_msl) {
    MslCompiler mc; memset(&mc, 0, sizeof(mc)); mc.a = a; mc.err = err; mc.kdef = kdef; mc.line = kdef->line;
    skl2_map_init(&mc.consts); skl2_map_init(&mc.smem); skl2_map_init(&mc.blobs); skl2_map_init(&mc.seen_vars); skl2_map_init(&mc.zero_vars); skl2_map_init(&mc.nonuni); skl2_buf_init(&mc.body);
    for (size_t i = 0u; i < consts->len; ++i) skl2_map_set(&mc.consts, consts->order[i], skl2_map_get(consts, consts->order[i]));
    Skl2StmtList kbody = msl_flat_stmts(a, &mc.consts, &kdef->body); msl_push_scope(&mc);
    (void)skl2_walk_stmts(&kbody, msl_scan_stmt_cb, &mc); msl_collect_shared(&mc, &kbody); msl_pack_shared(&mc, &kbody);
    mc.dyn_base = (mc.smem_bytes + 15u) & ~15u; if (mc.uses_dyn_smem) mc.smem_bytes = mc.dyn_base;
    Skl2ParamMeta *pmeta = (Skl2ParamMeta *)skl2_arena_alloc(a, (kdef->param_count > 0u ? kdef->param_count : 1u) * sizeof(Skl2ParamMeta)); uint32_t off = 0u;
    for (size_t i = 0u; i < kdef->param_count; ++i) {
        const Skl2LoweredParam *p = &kdef->params[i]; const char *pkind = p->type, *vtype = p->type; uint32_t pbytes = msl_type_regs(p->type) * 4u, palign = 4u;
        if (p->is_blob) { pkind = "b8"; palign = p->blob_align; pbytes = p->blob_bytes; vtype = "blob"; }
        else if (p->is_ptr) { pkind = "ptr"; palign = pbytes = 8u; vtype = "u64"; }
        else if (strcmp(p->type, "u8") == 0) palign = pbytes = 1u; else if (strcmp(p->type, "u16") == 0) palign = pbytes = 2u;
        else palign = pbytes > 16u ? 16u : pbytes;
        off = (off + palign - 1u) / palign * palign; pmeta[i] = (Skl2ParamMeta){ p->name, pkind, palign, pbytes, off };
        if (p->is_blob) skl2_map_set(&mc.blobs, p->name, (void *)(uintptr_t)(off + 1u)); else { MslRefCnt pr = { p->name, 0, 0 }; (void)skl2_walk_stmts(&kbody, msl_ref_stmt_cb, &pr); (void)msl_bind_var(&mc, p->name, vtype, !pr.written); }
        off += pbytes;
    }
    Skl2Map dd; skl2_map_init(&dd); for (int chg = 1, db = 0; chg;) { chg = 0; db = 0; msl_analyze_uni(&mc, &dd, &kbody, 0, -1, &chg, &db); } skl2_map_free(&dd);
    mc.cur_regs = 0u; mc.peak_regs = 0u; mc.scopes[0].regs = 0u; msl_emit_stmts(&mc, &kbody, 2); msl_flush_stg(&mc); msl_flush_vwr(&mc);
    size_t body_len = mc.body.len; skl2_buf_push_u8(&mc.body, '\0'); const char *bs = (const char *)mc.body.data; char sn[65]; sklc_nvrm_short_name(kdef->name, sn);
    skl2_buf_printf(out_msl, "[[max_total_threads_per_threadgroup(%u)]]\nkernel void %s(constant uchar *_kparams [[buffer(0)]], threadgroup uchar *_sm_dy [[threadgroup(0)]],\n  uint3 _gid [[threadgroup_position_in_grid]], uint3 _ngroups [[threadgroups_per_grid]],\n  uint3 _ntid [[threads_per_threadgroup]], uint _tid [[thread_index_in_threadgroup]],\n  uint _lane [[thread_index_in_simdgroup]], uint _wid [[simdgroup_index_in_threadgroup]]) {\n  alignas(16) threadgroup uchar _sm_st[%uu]; const uint _dbase = %uu;\n  (void)_kparams; (void)_sm_dy; (void)_sm_st; (void)_dbase; (void)_gid; (void)_ngroups; (void)_ntid; (void)_tid; (void)_lane; (void)_wid;\n", kdef->block, sn, mc.dyn_base > 0u ? mc.dyn_base : 16u, mc.dyn_base);
    static const char *const kParamCts[] = { "ulong", "uint", "int", "float", "skl2_u32x2", "skl2_f32x2", "skl2_u32x4", "skl2_f32x4", "skl2_u32x8" }; uint32_t pregs = 0u;
    for (size_t ci = 0u; ci < sizeof(kParamCts) / sizeof(kParamCts[0]); ++ci) for (int ro = 1, any = 0; ro >= 0; --ro, any = 0) {
        for (size_t i = 0u; i < kdef->param_count; ++i) {
            const Skl2LoweredParam *p = &kdef->params[i]; if (p->is_blob || strcmp(msl_ctype(p->is_ptr ? "u64" : p->type), kParamCts[ci]) != 0) continue;
            char pn[128]; snprintf(pn, sizeof(pn), "v_%s", p->name); if (!msl_body_uses_id(bs, pn)) continue;
            MslRefCnt pr = { p->name, 0, 0 }; (void)skl2_walk_stmts(&kbody, msl_ref_stmt_cb, &pr); if ((!pr.written && pmeta[i].bytes >= 4u) != ro) continue;
            if (!ro) pregs += msl_type_regs(p->is_ptr ? "u64" : p->type);
            if (!any) { skl2_buf_printf(out_msl, ro ? "  constant %s " : "  %s ", kParamCts[ci]); any = 1; } else skl2_buf_puts(out_msl, ", ");
            if (pmeta[i].bytes == 1u) skl2_buf_printf(out_msl, "%s = uint(_kparams[%uu])", pn, pmeta[i].offset);
            else if (pmeta[i].bytes == 2u) skl2_buf_printf(out_msl, "%s = uint(*(constant ushort *)(_kparams + %uu))", pn, pmeta[i].offset);
            else skl2_buf_printf(out_msl, ro ? "&%s = *(constant %s *)(_kparams + %uu)" : "%s = *(constant %s *)(_kparams + %uu)", pn, kParamCts[ci], pmeta[i].offset);
        }
        if (any) skl2_buf_puts(out_msl, ";\n");
    }
    if (body_len > 0u) skl2_buf_push(out_msl, mc.body.data, body_len); skl2_buf_puts(out_msl, "}\n\n");
    Skl2KernelImage *img = (Skl2KernelImage *)skl2_arena_alloc(a, sizeof(Skl2KernelImage)); memset(img, 0, sizeof(*img));
    img->name = kdef->name; img->insn_count = mc.op_count > 0u ? mc.op_count : 1u; img->params = pmeta; img->param_count = kdef->param_count; img->param_bytes = off;
    uint32_t er = (pregs + mc.peak_regs + (mc.has_mma ? 24u : 8u) + 7u) & ~7u; if (er < 16u) er = 16u; if (kdef->regs > 0u && er > kdef->regs) er = kdef->regs;
    img->registers = er; img->max_threads = kdef->block; img->barriers = mc.barriers; img->smem_bytes = mc.smem_bytes; img->has_cluster = kdef->has_cluster;
    for (int i = 0; i < 3; ++i) img->cluster[i] = kdef->cluster[i];
    skl2_buf_free(&mc.body); while (mc.scope_depth > 0u) msl_pop_scope(&mc);
    skl2_map_free(&mc.consts); skl2_map_free(&mc.smem); skl2_map_free(&mc.blobs); skl2_map_free(&mc.seen_vars); skl2_map_free(&mc.zero_vars); skl2_map_free(&mc.nonuni); return img;
}
Skl2KernelImage **sklc_compile_metal(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog, size_t *out_count, Skl2Buf *out_msl) {
    Skl2KernelImage **imgs = (Skl2KernelImage **)skl2_arena_alloc(a, (prog->kernel_count > 0u ? prog->kernel_count : 1u) * sizeof(Skl2KernelImage *));
    msl_emit_preamble(out_msl); for (size_t i = 0u; i < prog->kernel_count; ++i) imgs[i] = msl_compile_one(a, err, prog->kernels[i], &prog->consts, out_msl);
    *out_count = prog->kernel_count; return imgs;
}
