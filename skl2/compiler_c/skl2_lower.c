#include "skl2_common.h"
#include <float.h>
#include <dirent.h>
#include <sys/stat.h>
#define ARRAY_LEN(x) (sizeof(x) / sizeof((x)[0]))
#define ARENA_NEW(a, T) ((T *)skl2_arena_alloc((a), sizeof(T)))
#define ARENA_ARR(a, T, n) ((T *)skl2_arena_alloc((a), (n) * sizeof(T)))
#define VEC_PUSHF(a, v, ...) skl2_vec_push((v), skl2_arena_sprintf((a), __VA_ARGS__))
#define is_in_list skl2_str_in_list
#define stmt_has_body skl2_stmt_has_body
#define split_ver_spec skl2_split_ver_spec
#define walk_expr skl2_walk_expr
#define walk_stmt_exprs skl2_walk_stmt_exprs
#define walk_stmts skl2_walk_stmts
#define sl_append skl2_stmt_list_push
static const char *const kCompilerVersion = "skl2c-1.2";
static int str_starts_with(const char *s, const char *pfx) { return strncmp(s, pfx, strlen(pfx)) == 0; }
static int is_pdl_wait(const char *s) { return strcmp(s, "pdl_wait") == 0 || strcmp(s, "acqbulk") == 0; }
static int is_pdl_release(const char *s) { return strcmp(s, "pdl_release") == 0 || strcmp(s, "preexit") == 0; }
static int has_prefix_in(const char *s, const char *const *l, size_t n) {
    for (size_t i = 0u; i < n; ++i) if (str_starts_with(s, l[i])) return 1;
    return 0; }
static int is_store_call(const char *s) {
    static const char *const kStores[] = {
        "stg256", "stg256_sys", "stg128", "stg128_stream", "stg128_sys",
        "stg64", "stg64_sys", "stg64_gpu", "stg64_rel_sys", "stg64_rel_gpu",
        "stg32", "stg32_stream", "stg32_sys", "stg32_rel_sys", "stg16", "stg16_sys", "stg8", "stg8_sys",
        "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_u64", "atomg_max_u64", "atomg_cas_u64",
        "atomg_add_f32", "atomg_add_bf16x2", "redg_add_f32", "redg_add_bf16x2"
    }; return is_in_list(s, kStores, ARRAY_LEN(kStores)); }
static int is_mem_call_prefix(const char *s) {
    static const char *const kPfx[] = { "ldg", "lds", "stg", "sts", "dyn_lds", "dyn_sts", "atomg", "redg_", "tma_load", "ldsm_", "cluster_lds32" };
    return has_prefix_in(s, kPfx, ARRAY_LEN(kPfx)); }
static int is_load_call_prefix(const char *s) {
    static const char *const kPfx[] = { "ldg", "lds", "dyn_lds", "atomg", "tma_load", "ldsm_", "cluster_lds32" };
    return !str_starts_with(s, "ldgsts") && has_prefix_in(s, kPfx, ARRAY_LEN(kPfx)); }
static const char **map_sorted_keys(const Skl2Map *m, int skip_priv, size_t *out_n) {
    size_t n = 0u; const char **ks = m->len ? (const char **)skl2_xmalloc(m->len * sizeof(*ks)) : NULL;
    for (size_t i = 0u; i < m->len; ++i) if (!skip_priv || m->order[i][0] != '_') ks[n++] = m->order[i];
    if (n > 1u) qsort(ks, n, sizeof(*ks), skl2_str_cmp_ptr);
    *out_n = n; return ks; }
static void map_copy_keys(const Skl2Map *src, Skl2Map *dst) {
    for (size_t i = 0u; i < src->len; ++i) skl2_map_set(dst, src->order[i], (void *)1);
} static void map_copy_vals(const Skl2Map *src, Skl2Map *dst, const char *skip) {
    for (size_t i = 0u; i < src->len; ++i)
        if (!skip || strcmp(src->order[i], skip) != 0) skl2_map_set(dst, src->order[i], skl2_map_get(src, src->order[i]));
} static void map_add_strs(Skl2Map *dst, const char *const *strs, size_t n) {
    for (size_t i = 0u; i < n; ++i) skl2_map_set(dst, strs[i], (void *)1);
} static void vec_push_unique_str(Skl2Vec *v, const char *s) {
    for (size_t i = 0u; i < v->len; ++i) if (strcmp((const char *)v->items[i], s) == 0) return;
    skl2_vec_push(v, (void *)s); }
static void vec_sort_dedup(Skl2Vec *v) {
    if (v->len <= 1u) return;
    qsort(v->items, v->len, sizeof(void *), skl2_str_cmp_ptr); size_t w = 1u;
    for (size_t i = 1u; i < v->len; ++i)
        if (strcmp((const char *)v->items[i], (const char *)v->items[w - 1u]) != 0) v->items[w++] = v->items[i];
    v->len = w; }
static char *str_lower(Skl2Arena *a, const char *s) {
    size_t n = strlen(s); char *o = ARENA_ARR(a, char, n + 1u);
    for (size_t i = 0u; i < n; ++i) o[i] = (char)tolower((unsigned char)s[i]);
    o[n] = '\0'; return o; }
typedef struct {
    const char *name, *file; int line, is_macro; const Skl2StmtList *body; const Skl2KernelDef *kd;
    const Skl2MacroDef *md;
} UnitOwner; static int unit_owner_at(const Skl2Unit *u, size_t idx, UnitOwner *o) {
    if (idx < u->macros.len) {
        const Skl2MacroDef *md = (const Skl2MacroDef *)skl2_map_get(&u->macros, u->macros.order[idx]);
        *o = (UnitOwner){ u->macros.order[idx], md->file, md->line, 1, &md->body, NULL, md }; return 1; }
    idx -= u->macros.len;
    if (idx < u->templates.len) {
        const Skl2KernelDef *kd = (const Skl2KernelDef *)skl2_map_get(&u->templates, u->templates.order[idx]);
        *o = (UnitOwner){ kd->name, kd->file, kd->line, 0, &kd->body, kd, NULL }; return 1; }
    idx -= u->templates.len;
    if (idx < u->kernels.len) {
        const Skl2KernelDef *kd = (const Skl2KernelDef *)u->kernels.items[idx];
        *o = (UnitOwner){ kd->name, kd->file, kd->line, 0, &kd->body, kd, NULL }; return 1; }
    return 0; }
typedef struct { Skl2Vec *rv, *cv; Skl2Map *rs, *cs; } RefCtx; static void ref_expr_cb(const Skl2Expr *e, void *ctx) {
    RefCtx *rc = (RefCtx *)ctx;
    if (e->kind == EXPR_IDENT) {
        if (rc->rv) skl2_vec_push(rc->rv, (void *)e->sval);
        if (rc->rs) skl2_map_set(rc->rs, e->sval, (void *)1);
    } else if (e->kind == EXPR_CALL) {
        if (rc->cv) skl2_vec_push(rc->cv, (void *)e->sval);
        if (rc->cs) skl2_map_set(rc->cs, e->sval, (void *)1);
    } }
static void walk_expr_refs(const Skl2Expr *e, Skl2Vec *rv, Skl2Map *rs, Skl2Vec *cv, Skl2Map *cs) {
    RefCtx rc = { rv, cv, rs, cs }; walk_expr(e, ref_expr_cb, &rc); }
static int collect_refs_cb(const Skl2Stmt *st, void *ctx) { walk_stmt_exprs(st, 1, ref_expr_cb, ctx); return 0; }
static void collect_refs_and_calls(const Skl2StmtList *stmts, Skl2Map *refs, Skl2Map *calls) {
    RefCtx rc = { NULL, NULL, refs, calls }; walk_stmts(stmts, collect_refs_cb, &rc); }
static int count_stmts_cb(const Skl2Stmt *st, void *ctx) { if (st->kind != STMT_UNROLL) (*(size_t *)ctx)++; return 0; }
static size_t count_stmts(const Skl2StmtList *stmts) { size_t n = 0u; walk_stmts(stmts, count_stmts_cb, &n); return n; }
static int flat_stmts_cb(const Skl2Stmt *st, void *ctx) { skl2_vec_push((Skl2Vec *)ctx, (void *)st); return 0; }
static void flat_stmts(const Skl2StmtList *stmts, Skl2Vec *out) { walk_stmts(stmts, flat_stmts_cb, out); }
static void ccn_expr_cb(const Skl2Expr *e, void *ctx) {
    if (e->kind == EXPR_TERNARY ||
        (e->kind == EXPR_BIN && (strcmp(e->op, "&&") == 0 || strcmp(e->op, "||") == 0))) (*(int *)ctx)++; }
static int expr_ccn(const Skl2Expr *e) { int c = 0; walk_expr(e, ccn_expr_cb, &c); return c; }
static void ccn_and_depth(const Skl2StmtList *stmts, int depth, int *out_ccn, int *out_maxd) {
    int ccn = 0, maxd = depth;
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i]; int c1 = 0, d1 = depth, c2 = 0, d2 = depth;
        if (st->kind == STMT_IF) {
            ccn_and_depth(&st->body, depth + 1, &c1, &d1); ccn += 1 + expr_ccn(st->e1) + c1;
            if (st->else_body.len > 0u) {
                int ed = (st->else_body.len == 1u &&
                          (st->else_body.items[0]->kind == STMT_IF || st->else_body.items[0]->kind == STMT_IF_CONSTEXPR))
                             ? depth : depth + 1;
                ccn_and_depth(&st->else_body, ed, &c2, &d2); ccn += c2; }
        } else if (st->kind == STMT_IF_CONSTEXPR || st->kind == STMT_UNROLL) {
            ccn_and_depth(&st->body, depth, &c1, &d1);
            if (st->kind == STMT_IF_CONSTEXPR && st->else_body.len > 0u) ccn_and_depth(&st->else_body, depth, &c2, &d2);
            ccn += c1 + c2;
        } else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR || st->kind == STMT_WHILE) {
            ccn_and_depth(&st->body, depth + 1, &c1, &d1);
            ccn += 1 + expr_ccn(st->kind == STMT_WHILE ? st->e1 : st->e2) + c1;
        } else if (st->kind == STMT_DECL || st->kind == STMT_EXPR) ccn += expr_ccn(st->e1);
        else if (st->kind == STMT_ASSIGN) ccn += expr_ccn(st->e1) + expr_ccn(st->e2);
        if (d1 > maxd) maxd = d1;
        if (d2 > maxd) maxd = d2;
    } *out_ccn = ccn; *out_maxd = maxd; }
static const char *vmap_get(Skl2Arena *a, Skl2Map *vmap, const char *name) {
    const char *v = (const char *)skl2_map_get(vmap, name);
    if (v) return v;
    char *nv = skl2_arena_sprintf(a, "$%zu", vmap->len); skl2_map_set(vmap, name, nv); return nv; }
static void norm_expr(Skl2Arena *a, const Skl2Expr *e, Skl2Map *vmap, int nc, Skl2Buf *out) {
    if (!e) return;
    switch (e->kind) {
    case EXPR_INT: if (nc) skl2_buf_puts(out, "#I"); else skl2_buf_printf(out, "int:%" PRId64, e->ival); break;
    case EXPR_FLOAT: if (nc) skl2_buf_puts(out, "#F"); else skl2_buf_printf(out, "float:%.17g", e->fval); break;
    case EXPR_STR: if (nc) skl2_buf_puts(out, "#S"); else skl2_buf_printf(out, "str:%s", e->sval); break;
    case EXPR_IDENT: skl2_buf_puts(out, vmap_get(a, vmap, e->sval)); break;
    case EXPR_UN: skl2_buf_printf(out, "(%s", e->op); norm_expr(a, e->a, vmap, nc, out); skl2_buf_push_u8(out, ')'); break;
    case EXPR_BIN:
        skl2_buf_push_u8(out, '('); norm_expr(a, e->a, vmap, nc, out);
        skl2_buf_puts(out, e->op); norm_expr(a, e->b, vmap, nc, out); skl2_buf_push_u8(out, ')'); break;
    case EXPR_TERNARY:
        skl2_buf_push_u8(out, '('); norm_expr(a, e->a, vmap, nc, out); skl2_buf_push_u8(out, '?');
        norm_expr(a, e->b, vmap, nc, out); skl2_buf_push_u8(out, ':'); norm_expr(a, e->c, vmap, nc, out); skl2_buf_push_u8(out, ')');
        break;
    case EXPR_CALL:
        skl2_buf_printf(out, "%s(", e->sval);
        for (size_t i = 0u; i < e->arg_count; ++i) { if (i) skl2_buf_push_u8(out, ','); norm_expr(a, e->args[i], vmap, nc, out); }
        skl2_buf_push_u8(out, ')'); break;
    case EXPR_INDEX:
        norm_expr(a, e->a, vmap, nc, out); skl2_buf_push_u8(out, '['); norm_expr(a, e->b, vmap, nc, out); skl2_buf_push_u8(out, ']');
        break;
    case EXPR_FIELD: norm_expr(a, e->a, vmap, nc, out); skl2_buf_printf(out, ".%s", e->sval); break; } }
static void norm_stmt(Skl2Arena *a, const Skl2Stmt *st, Skl2Map *vmap, int nc, Skl2Buf *out);
static void norm_stmt_block(Skl2Arena *a, const Skl2StmtList *list, Skl2Map *vmap, int nc, Skl2Buf *out) {
    skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < list->len; ++i) { if (i) skl2_buf_push_u8(out, ';'); norm_stmt(a, list->items[i], vmap, nc, out); }
    skl2_buf_push_u8(out, '}'); }
static void norm_stmt(Skl2Arena *a, const Skl2Stmt *st, Skl2Map *vmap, int nc, Skl2Buf *out) {
    switch (st->kind) { case STMT_SHARED: case STMT_REG_ARRAY:
        skl2_buf_printf(out, "%s %s %s[", st->kind == STMT_SHARED ? "shared" : st->storage, st->vtype, vmap_get(a, vmap, st->name));
        norm_expr(a, st->e1, vmap, nc, out); skl2_buf_push_u8(out, ']'); break;
    case STMT_DECL:
        skl2_buf_printf(out, "%s %s %s=", st->storage, st->vtype, vmap_get(a, vmap, st->name));
        norm_expr(a, st->e1, vmap, nc, out); break;
    case STMT_RETURN: case STMT_BREAK: skl2_buf_puts(out, st->kind == STMT_RETURN ? "ret" : "brk"); break;
    case STMT_ASSIGN: norm_expr(a, st->e1, vmap, nc, out); skl2_buf_puts(out, st->op); norm_expr(a, st->e2, vmap, nc, out); break;
    case STMT_EXPR: norm_expr(a, st->e1, vmap, nc, out); break; case STMT_WHILE:
        skl2_buf_puts(out, "while("); norm_expr(a, st->e1, vmap, nc, out); skl2_buf_push_u8(out, ')');
        norm_stmt_block(a, &st->body, vmap, nc, out); break;
    case STMT_IF: case STMT_IF_CONSTEXPR:
        skl2_buf_printf(out, "%s(", st->kind == STMT_IF ? "if" : "if_constexpr");
        norm_expr(a, st->e1, vmap, nc, out); skl2_buf_push_u8(out, ')'); norm_stmt_block(a, &st->body, vmap, nc, out);
        skl2_buf_puts(out, "else"); norm_stmt_block(a, &st->else_body, vmap, nc, out);
        break;
    case STMT_UNROLL:
        skl2_buf_printf(out, "unroll(%s=", vmap_get(a, vmap, st->name));
        norm_expr(a, st->e1, vmap, nc, out); skl2_buf_puts(out, ".."); norm_expr(a, st->e2, vmap, nc, out);
        skl2_buf_push_u8(out, ')'); norm_stmt_block(a, &st->body, vmap, nc, out); break;
    case STMT_FOR: case STMT_PIPELINE_FOR:
        skl2_buf_puts(out, st->kind == STMT_FOR ? "for" : "pipeline_for");
        if (st->e3) { skl2_buf_push_u8(out, '['); norm_expr(a, st->e3, vmap, nc, out); skl2_buf_push_u8(out, ']'); }
        skl2_buf_printf(out, "(%s %s=", st->vtype, vmap_get(a, vmap, st->name));
        norm_expr(a, st->e1, vmap, nc, out); skl2_buf_push_u8(out, ';');
        norm_expr(a, st->e2, vmap, nc, out); skl2_buf_push_u8(out, ';');
        if (st->step) norm_stmt(a, st->step, vmap, nc, out);
        skl2_buf_push_u8(out, ')'); norm_stmt_block(a, &st->body, vmap, nc, out); break; } }
typedef struct { const char *owner, *file; const Skl2StmtList *stmts; } DupItem;
typedef struct { const char *owner, *file; int line; size_t idx; } DupSeen;
static void push_dup_item(Skl2Arena *a, Skl2Vec *out, const char *owner, const char *file, const Skl2StmtList *stmts) {
    DupItem *di = ARENA_NEW(a, DupItem); *di = (DupItem){ owner, file, stmts }; skl2_vec_push(out, di); }
static int is_trivial_decl_stmt(const Skl2Stmt *st) {
    if (st->kind == STMT_REG_ARRAY || st->kind == STMT_SHARED) return 1;
    if (st->kind == STMT_DECL) {
        if (!st->e1 || st->e1->kind == EXPR_INT || st->e1->kind == EXPR_FLOAT) return 1;
        if (st->e1->kind == EXPR_CALL && st->e1->arg_count == 0u &&
            (strcmp(st->e1->sval, "tid_x") == 0 || strcmp(st->e1->sval, "warp_id") == 0 ||
             strcmp(st->e1->sval, "lane_id") == 0 || strncmp(st->e1->sval, "ctaid_", sizeof("ctaid_") - 1u) == 0)) return 1; }
    if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && st->e1->arg_count == 0u &&
        strcmp(st->e1->sval, "acqbulk") == 0) return 1;
    return 0; }
static void scan_dup_subtrees(Skl2Arena *a, Skl2Err *err, const Skl2Vec *items, size_t window, int nc,
                              size_t *out_total, size_t *out_cross, Skl2Map *dup_pairs) {
    Skl2Map seen = {0};
    for (size_t ii = 0u; ii < items->len; ++ii) {
        const DupItem *di = (const DupItem *)items->items[ii]; Skl2Vec flat = {0}; flat_stmts(di->stmts, &flat);
        for (size_t i = 0u; i + window <= flat.len; ++i) {
            int all_triv = 1;
            for (size_t w = 0u; w < window; ++w)
                if (!is_trivial_decl_stmt((const Skl2Stmt *)flat.items[i + w])) { all_triv = 0; break; }
            if (all_triv) continue;
            Skl2Map vmap = {0}; Skl2Buf nb = {0};
            for (size_t w = 0u; w < window; ++w) {
                if (w) skl2_buf_push_u8(&nb, '\n');
                norm_stmt(a, (const Skl2Stmt *)flat.items[i + w], &vmap, nc, &nb); }
            char hex[SKL2_SHA256_HEX_LEN]; skl2_sha256_hex(nb.data ? nb.data : (const uint8_t *)"", nb.len, hex);
            hex[16] = '\0'; skl2_buf_free(&nb); skl2_map_free(&vmap); DupSeen *prev = (DupSeen *)skl2_map_get(&seen, hex);
            if (!prev) {
                DupSeen *ds = ARENA_NEW(a, DupSeen);
                *ds = (DupSeen){ di->owner, di->file, ((const Skl2Stmt *)flat.items[i])->line, i };
                skl2_map_set(&seen, skl2_arena_strdup(a, hex), ds); continue; }
            size_t diff = i > prev->idx ? i - prev->idx : prev->idx - i;
            if (strcmp(prev->owner, di->owner) == 0 && diff < window) continue;
            if (err) {
                int ln = ((const Skl2Stmt *)flat.items[i])->line; skl2_vec_free(&flat); skl2_map_free(&seen);
                skl2_fail(err, "E_DUP_SUBTREE", di->file, ln,
                          "duplicated %zu-statement subtree in %s matches %s at %s:%d; extract a macro or template",
                          window, di->owner, prev->owner, prev->file, prev->line); }
            if (out_total) (*out_total)++;
            if (out_cross && strcmp(prev->file, di->file) != 0) (*out_cross)++;
            if (dup_pairs) {
                int ord = strcmp(prev->file, di->file) <= 0;
                char *pair = skl2_arena_sprintf(a, "%s <-> %s", ord ? prev->file : di->file, ord ? di->file : prev->file);
                size_t *cnt = (size_t *)skl2_map_get(dup_pairs, pair);
                if (!cnt) { cnt = ARENA_NEW(a, size_t); skl2_map_set(dup_pairs, pair, cnt); }
                (*cnt)++; } }
        skl2_vec_free(&flat); }
    skl2_map_free(&seen); }
static int dead_walk(Skl2Err *err, const Skl2StmtList *block, const Skl2Map *refs, const Skl2Map *mparams,
                     const char *owner, const char *file) {
    int terminated = 0;
    for (size_t i = 0u; i < block->len; ++i) {
        const Skl2Stmt *st = block->items[i];
        if (terminated) skl2_fail(err, "E_DEAD_CODE", file, st->line, "unreachable statement after return in %s", owner);
        if (st->kind == STMT_RETURN) terminated = 1;
        else if (st->kind == STMT_SHARED && !skl2_map_has(refs, st->name))
            skl2_fail(err, "E_DEAD_CODE", file, st->line, "unused shared array '%s' in %s", st->name, owner);
        else if ((st->kind == STMT_DECL || st->kind == STMT_REG_ARRAY) &&
                 !skl2_map_has(refs, st->name) && (!mparams || !skl2_map_has(mparams, st->name)))
            skl2_fail(err, "E_DEAD_CODE", file, st->line, "unused local register '%s' in %s", st->name, owner);
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            int t1 = dead_walk(err, &st->body, refs, mparams, owner, file);
            int t2 = st->else_body.len ? dead_walk(err, &st->else_body, refs, mparams, owner, file) : 0;
            if (t1 && t2) terminated = 1;
        } else if (stmt_has_body(st->kind)) dead_walk(err, &st->body, refs, mparams, owner, file);
    } return terminated; }
typedef struct { Skl2Err *err; const Skl2Map *consts; const char *owner, *file; int ln; } TernCtx;
static void tern_expr_cb(const Skl2Expr *e, void *ctx) {
    if (e->kind != EXPR_TERNARY) return;
    TernCtx *tc = (TernCtx *)ctx; Skl2Vec cr = {0}, cc = {0}; walk_expr_refs(e->a, &cr, NULL, &cc, NULL);
    int is_rt = cc.len > 0u;
    for (size_t i = 0u; !is_rt && i < cr.len; ++i)
        if (!skl2_map_has(tc->consts, (const char *)cr.items[i])) is_rt = 1;
    skl2_vec_free(&cr); skl2_vec_free(&cc);
    if (!is_rt) return;
    Skl2Vec bc = {0}; walk_expr_refs(e->b, NULL, NULL, &bc, NULL); walk_expr_refs(e->c, NULL, NULL, &bc, NULL);
    for (size_t i = 0u; i < bc.len; ++i) {
        const char *cn = (const char *)bc.items[i];
        if (is_mem_call_prefix(cn)) {
            skl2_vec_free(&bc); skl2_fail(tc->err, "E_EAGER_TERNARY_MEM", tc->file, tc->ln,
                      "runtime ternary evaluates memory op %s() eagerly in %s; use an if statement", cn, tc->owner);
        } }
    skl2_vec_free(&bc); }
static void walk_stmt_tern(Skl2Err *err, const Skl2StmtList *stmts, Skl2Map *consts, const char *owner, const char *file) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i]; TernCtx tc = { err, consts, owner, file, st->line };
        walk_stmt_exprs(st, 0, tern_expr_cb, &tc);
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            walk_stmt_tern(err, &st->body, consts, owner, file); walk_stmt_tern(err, &st->else_body, consts, owner, file);
        } else if (st->kind == STMT_UNROLL) {
            int had = skl2_map_has(consts, st->name); skl2_map_set(consts, st->name, (void *)1);
            walk_stmt_tern(err, &st->body, consts, owner, file);
            if (!had) skl2_map_del(consts, st->name);
        } else if (stmt_has_body(st->kind)) walk_stmt_tern(err, &st->body, consts, owner, file);
    } }
typedef struct { const Skl2MacroDef *m; int *counts; int weight; } ParamUseCtx;
static void param_use_expr_cb(const Skl2Expr *e, void *ctx) {
    if (e->kind != EXPR_IDENT) return;
    ParamUseCtx *pc = (ParamUseCtx *)ctx;
    for (size_t p = 0u; p < pc->m->param_count; ++p)
        if (strcmp(e->sval, pc->m->params[p]) == 0) pc->counts[p] += pc->weight;
} static void count_macro_param_uses(const Skl2StmtList *stmts, const Skl2Unit *unit, const Skl2Map *macro_uses,
                                   const Skl2MacroDef *m, int *counts, int weight) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(&unit->macros, st->e1->sval)) {
            int *cc = (int *)skl2_map_get(macro_uses, st->e1->sval);
            Skl2MacroDef * sub = (Skl2MacroDef *)skl2_map_get(&unit->macros, st->e1->sval);
            size_t lim = sub->param_count < st->e1->arg_count ? sub->param_count : st->e1->arg_count;
            for (size_t a = 0u; a < st->e1->arg_count; ++a) {
                int aw = (a < lim && cc != NULL) ? weight * cc[a] : weight; ParamUseCtx pc = { m, counts, aw };
                walk_expr(st->e1->args[a], param_use_expr_cb, &pc); }
            continue; }
        int sub_w = (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR || st->kind == STMT_WHILE || st->kind == STMT_UNROLL) ? weight * 2 : weight;
        if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
            ParamUseCtx p1 = { m, counts, weight }, p2 = { m, counts, sub_w };
            walk_expr(st->e1, param_use_expr_cb, &p1);
            if (st->e3) walk_expr(st->e3, param_use_expr_cb, &p1);
            walk_expr(st->e2, param_use_expr_cb, &p2);
            if (st->step) walk_stmt_exprs(st->step, 0, param_use_expr_cb, &p2);
        } else {
            ParamUseCtx pc = { m, counts, (st->kind == STMT_WHILE) ? sub_w : weight };
            walk_stmt_exprs(st, 0, param_use_expr_cb, &pc);
        }
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            int cw = st->kind == STMT_IF_CONSTEXPR ? weight * 2 : weight;
            count_macro_param_uses(&st->body, unit, macro_uses, m, counts, cw);
            count_macro_param_uses(&st->else_body, unit, macro_uses, m, counts, cw);
        } else if (stmt_has_body(st->kind)) { count_macro_param_uses(&st->body, unit, macro_uses, m, counts, sub_w); }
    } }
typedef struct { Skl2Err *err; const Skl2Unit *unit; const Skl2Map *macro_uses; const char *owner, *file; } MeCtx;
static int check_me_stmt_cb(const Skl2Stmt *st, void *ctx) {
    MeCtx *mc = (MeCtx *)ctx;
    if (st->kind != STMT_EXPR || st->e1->kind != EXPR_CALL || !skl2_map_has(&mc->unit->macros, st->e1->sval)) { return 0; }
    const char *mn = st->e1->sval; Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&mc->unit->macros, mn);
    int *counts = (int *)skl2_map_get(mc->macro_uses, mn);
    size_t lim = md->param_count < st->e1->arg_count ? md->param_count : st->e1->arg_count;
    for (size_t p = 0u; p < lim; ++p) {
        if (counts != NULL && counts[p] == 1) { continue; }
        Skl2Vec cs = {0}; walk_expr_refs(st->e1->args[p], NULL, NULL, &cs, NULL);
        for (size_t c = 0u; c < cs.len; ++c) {
            const char *cn = (const char *)cs.items[c];
            if (is_load_call_prefix(cn) || is_store_call(cn)) {
                int uc = counts != NULL ? counts[p] : 0;
                skl2_vec_free(&cs); skl2_fail(mc->err, "E_MACRO_MULTI_EVAL", mc->file, st->line,
                          "passing memory op %s() to %s-use param '%s' (%dx) of macro %s in %s; bind to a reg first",
                          cn, uc == 0 ? "zero" : "multi", md->params[p], uc, mn, mc->owner); } }
        skl2_vec_free(&cs); }
    return 0; }
static void check_ternary_and_macros(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit) {
    Skl2Map const_base = {0}, macro_uses = {0}; map_copy_keys(&unit->consts, &const_base);
    map_copy_keys(&unit->codecs, &const_base); map_copy_keys(&unit->epilogues, &const_base);
    for (size_t i = 0u; i < unit->macros.len; ++i) {
        const char *mn = unit->macros.order[i]; Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
        int *cnt = ARENA_ARR(a, int, md->param_count ? md->param_count : 1u); skl2_map_set(&macro_uses, mn, cnt); }
    for (size_t pass = 0u; pass < 4u; ++pass) {
        for (size_t i = 0u; i < unit->macros.len; ++i) {
            const char *mn = unit->macros.order[i]; Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
            int *cnt = (int *)skl2_map_get(&macro_uses, mn);
            memset(cnt, 0, (md->param_count ? md->param_count : 1u) * sizeof(int));
            count_macro_param_uses(&md->body, unit, &macro_uses, md, cnt, 1); } }
    UnitOwner o;
    for (size_t oi = 0u; unit_owner_at(unit, oi, &o); ++oi) {
        Skl2Map cm = {0}; map_copy_keys(&const_base, &cm);
        if (o.is_macro) map_add_strs(&cm, o.md->params, o.md->param_count);
        else if (o.kd->tparam_count) map_add_strs(&cm, o.kd->tparams, o.kd->tparam_count);
        char *owner = skl2_arena_sprintf(a, "%s %s", o.is_macro ? "macro" : "kernel", o.name);
        walk_stmt_tern(err, o.body, &cm, owner, o.file); MeCtx mc = { err, unit, &macro_uses, owner, o.file };
        walk_stmts(o.body, check_me_stmt_cb, &mc); skl2_map_free(&cm); }
    skl2_map_free(&const_base); skl2_map_free(&macro_uses); }
typedef struct { uint64_t bits; } OutDeclMask; static const char *find_unbound_ref(const Skl2Vec *rs, const Skl2Map *bd) {
    for (size_t r = 0u; r < rs->len; ++r)
        if (!skl2_map_has(bd, (const char *)rs->items[r])) return (const char *)rs->items[r];
    return NULL; }
static void hygiene_walk(Skl2Err *err, const Skl2StmtList *stmts, const char *owner, const char *file,
                         const Skl2Map *consts, const Skl2Map *out_decls,
                         const Skl2Map *init_scope, const Skl2Map *init_bound,
                         const int *loop_stack, size_t loop_depth, int check_free, Skl2Map *out_bound) {
    Skl2Map sc = {0}, bd = {0};
    if (init_scope) map_copy_keys(init_scope, &sc);
    if (init_bound) map_copy_keys(init_bound, &bd);
#define HYG_FAIL(code, ...) do { skl2_map_free(&sc); skl2_map_free(&bd); skl2_fail(err, code, file, ln, __VA_ARGS__); } while (0)
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i]; int ln = st->line;
        if (check_free) {
            Skl2Vec rs = {0};
            if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(out_decls, st->e1->sval)) {
                OutDeclMask *odm = (OutDeclMask *)skl2_map_get(out_decls, st->e1->sval);
                for (size_t ai = 0u; ai < st->e1->arg_count; ++ai) {
                    if (ai < 64u && (odm->bits & (1ull << ai)) && st->e1->args[ai]->kind == EXPR_IDENT)
                        skl2_map_set(&bd, st->e1->args[ai]->sval, (void *)1);
                    else walk_expr_refs(st->e1->args[ai], &rs, NULL, NULL, NULL);
                }
            } else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
                walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
                if (st->e3) walk_expr_refs(st->e3, &rs, NULL, NULL, NULL);
            }
            else walk_stmt_exprs(st, 0, ref_expr_cb, &(RefCtx){ &rs, NULL, NULL, NULL });
            const char *bad = find_unbound_ref(&rs, &bd); skl2_vec_free(&rs);
            if (bad) HYG_FAIL("E_MACRO_HYGIENE", "%s references free variable '%s'; pass it as a parameter", owner, bad);
        }
        if (st->kind == STMT_SHARED || st->kind == STMT_REG_ARRAY || st->kind == STMT_DECL) {
            if (skl2_map_has(consts, st->name)) HYG_FAIL("E_CONST_SHADOW", "local '%s' shadows const '%s' in %s", st->name, st->name, owner);
            if (skl2_map_has(&sc, st->name)) HYG_FAIL("E_REDECL", "redeclaration of '%s' in same scope in %s", st->name, owner);
            skl2_map_set(&sc, st->name, (void *)1);
            if (check_free) skl2_map_set(&bd, st->name, (void *)1);
        } else if (st->kind == STMT_BREAK) {
            if (!loop_depth && !check_free) HYG_FAIL("E_BREAK", "break statement outside of loop in %s", owner);
            else if (loop_depth && loop_stack[loop_depth - 1u] == STMT_PIPELINE_FOR)
                HYG_FAIL("E_PIPELINE_BREAK", "break is not allowed inside pipeline for in %s", owner);
        } else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            Skl2Map b1 = {0}, b2 = {0};
            hygiene_walk(err, &st->body, owner, file, consts, out_decls, NULL, check_free ? &bd : NULL, loop_stack, loop_depth, check_free, &b1);
            hygiene_walk(err, &st->else_body, owner, file, consts, out_decls, NULL, check_free ? &bd : NULL, loop_stack, loop_depth, check_free, &b2);
            if (st->kind == STMT_IF_CONSTEXPR && check_free) { map_copy_keys(&b1, &bd); map_copy_keys(&b2, &bd); }
            skl2_map_free(&b1); skl2_map_free(&b2);
        } else if (stmt_has_body(st->kind)) {
            int has_var = st->kind != STMT_WHILE, ls[64];
            if (has_var && skl2_map_has(consts, st->name))
                HYG_FAIL("E_CONST_SHADOW", "%s var '%s' shadows const '%s' in %s",
                         st->kind == STMT_UNROLL ? "unroll" : "loop", st->name, st->name, owner);
            Skl2Map lsc = {0}, lbd = {0};
            if (has_var) {
                skl2_map_set(&lsc, st->name, (void *)1);
                if (check_free) { map_copy_keys(&bd, &lbd); skl2_map_set(&lbd, st->name, (void *)1); }
                if ((st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) && check_free) {
                    Skl2Vec rs = {0}; walk_expr_refs(st->e2, &rs, NULL, NULL, NULL);
                    if (st->step) walk_stmt_exprs(st->step, 0, ref_expr_cb, &(RefCtx){ &rs, NULL, NULL, NULL });
                    const char *bad = find_unbound_ref(&rs, &lbd); skl2_vec_free(&rs);
                    if (bad) { skl2_map_free(&lsc); skl2_map_free(&lbd); HYG_FAIL("E_MACRO_HYGIENE", "%s references free variable '%s'; pass it as a parameter", owner, bad); }
                } }
            const int *next_ls = loop_stack; size_t next_d = loop_depth;
            if (st->kind != STMT_UNROLL) {
                if (loop_depth >= 63u) { skl2_map_free(&lsc); skl2_map_free(&lbd); HYG_FAIL("E_COMPLEXITY", "loop nesting exceeds limit in %s", owner); }
                if (loop_depth) memcpy(ls, loop_stack, loop_depth * sizeof(*ls));
                ls[loop_depth] = (int)st->kind; next_ls = ls; next_d = loop_depth + 1u; }
            hygiene_walk(err, &st->body, owner, file, consts, out_decls, has_var ? &lsc : NULL,
                         check_free ? (has_var ? &lbd : &bd) : NULL, next_ls, next_d, check_free, NULL);
            skl2_map_free(&lsc); skl2_map_free(&lbd); } }
#undef HYG_FAIL
    if (out_bound && check_free) map_copy_keys(&bd, out_bound);
    skl2_map_free(&sc); skl2_map_free(&bd); }
static int collect_decl_names_cb(const Skl2Stmt *st, void *ctx) {
    if (st->kind == STMT_DECL || st->kind == STMT_REG_ARRAY) skl2_map_set((Skl2Map *)ctx, st->name, (void *)1);
    return 0; }
static void check_hygiene(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit) {
    Skl2Map consts = {0}, globals_ok = {0}, out_decls = {0}; map_copy_keys(&unit->consts, &consts);
    map_copy_keys(&unit->consts, &globals_ok); map_copy_keys(&unit->codecs, &globals_ok);
    map_copy_keys(&unit->epilogues, &globals_ok);
    for (size_t i = 0u; i < unit->macros.len; ++i) {
        const char *mn = unit->macros.order[i]; Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
        Skl2Map decls = {0}; walk_stmts(&md->body, collect_decl_names_cb, &decls); uint64_t bits = 0u;
        for (size_t p = 0u; p < md->param_count && p < 64u; ++p)
            if (skl2_map_has(&decls, md->params[p])) bits |= (1ull << p);
        if (bits) { OutDeclMask *odm = ARENA_NEW(a, OutDeclMask); odm->bits = bits; skl2_map_set(&out_decls, mn, odm); }
        skl2_map_free(&decls); }
    UnitOwner o;
    for (size_t oi = 0u; unit_owner_at(unit, oi, &o); ++oi) {
        Skl2Map sc = {0}, bd = {0};
        if (o.is_macro) {
            map_copy_keys(&globals_ok, &bd); map_add_strs(&sc, o.md->params, o.md->param_count);
            map_add_strs(&bd, o.md->params, o.md->param_count);
        } else for (size_t p = 0u; p < o.kd->param_count; ++p) skl2_map_set(&sc, o.kd->params[p].name, (void *)1);
        hygiene_walk(err, o.body, skl2_arena_sprintf(a, "%s %s", o.is_macro ? "macro" : "kernel", o.name),
                     o.file, &consts, &out_decls, &sc, o.is_macro ? &bd : NULL, NULL, 0u, o.is_macro, NULL);
        skl2_map_free(&sc); skl2_map_free(&bd); }
    skl2_map_free(&consts); skl2_map_free(&globals_ok); skl2_map_free(&out_decls); }
void skl2_check_anti_slop(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, int allow_unused_lib) {
    check_hygiene(a, err, unit); check_ternary_and_macros(a, err, unit); Skl2Vec dup_vec = {0};
    Skl2Map all_calls = {0}, used_tpl = {0};
    for (size_t i = 0u; i < unit->instantiations.len; ++i)
        skl2_map_set(&used_tpl, ((Skl2InstDef *)unit->instantiations.items[i])->tpl_name, (void *)1);
    UnitOwner o;
    for (size_t oi = 0u; unit_owner_at(unit, oi, &o); ++oi) {
        const char *kind = o.is_macro ? "macro" : "kernel";
        if (!o.is_macro) {
            size_t sc = count_stmts(o.body);
            if (sc > SKL2_MAX_KERNEL_STMTS)
                skl2_fail(err, "E_KERNEL_TOO_LONG", o.file, o.line,
                          "kernel %s has %zu statements (max %u); compose with macro/codec/epilogue",
                          o.name, sc, SKL2_MAX_KERNEL_STMTS); }
        int ccn = 0, depth = 0; ccn_and_depth(o.body, 0, &ccn, &depth);
        if ((unsigned)(ccn + 1) > SKL2_MAX_CCN || (unsigned)depth > SKL2_MAX_NESTING)
            skl2_fail(err, "E_COMPLEXITY", o.file, o.line, "%s %s has CCN=%d (max %u) and nesting=%d (max %u)",
                      kind, o.name, ccn + 1, SKL2_MAX_CCN, depth, SKL2_MAX_NESTING);
        char *owner = skl2_arena_sprintf(a, "%s %s", kind, o.name); Skl2Map refs = {0}, mp = {0};
        collect_refs_and_calls(o.body, &refs, &all_calls);
        if (o.is_macro) map_add_strs(&mp, o.md->params, o.md->param_count);
        dead_walk(err, o.body, &refs, o.is_macro ? &mp : NULL, owner, o.file); skl2_map_free(&refs); skl2_map_free(&mp);
        push_dup_item(a, &dup_vec, owner, o.file, o.body); }
    scan_dup_subtrees(a, err, &dup_vec, SKL2_DUP_WINDOW, 1, NULL, NULL, NULL);
    if (!allow_unused_lib) {
        for (size_t i = 0u; i < unit->macros.len; ++i) {
            const char *mn = unit->macros.order[i]; Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
            if (!skl2_map_has(&all_calls, mn) && !md->attrs.has_export)
                skl2_fail(err, "E_DEAD_CODE", md->file, md->line, "unused macro '%s'", mn); }
        for (size_t i = 0u; i < unit->templates.len; ++i) {
            const char *tn = unit->templates.order[i];
            Skl2KernelDef *k = (Skl2KernelDef *)skl2_map_get(&unit->templates, tn);
            if (!skl2_map_has(&used_tpl, tn) && !k->attrs.has_export)
                skl2_fail(err, "E_DEAD_CODE", k->file, k->line, "uninstantiated template kernel '%s'", tn); }
        for (size_t i = 0u; i < unit->kernels.len; ++i) {
            Skl2KernelDef *k = (Skl2KernelDef *)unit->kernels.items[i];
            if (k->is_private) skl2_fail(err, "E_DEAD_CODE", k->file, k->line, "uninstantiated private kernel '%s'", k->name);
        } }
    skl2_vec_free(&dup_vec); skl2_map_free(&all_calls); skl2_map_free(&used_tpl); }
static void walk_dir_skl2(Skl2Arena *a, const char *dir, Skl2Vec *out) {
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char *full = skl2_arena_sprintf(a, "%s/%s", dir, de->d_name); struct stat st;
        if (stat(full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) walk_dir_skl2(a, full, out);
        else if (S_ISREG(st.st_mode)) {
            size_t n = strlen(de->d_name);
            if (n > 5u && strcmp(de->d_name + n - 5u, ".skl2") == 0) skl2_vec_push(out, full);
        } }
    closedir(dp); }
typedef struct { const char *pair; size_t count; } PairCount; static int cmp_pair_desc(const void *a, const void *b) {
    const PairCount *pa = (const PairCount *)a, *pb = (const PairCount *)b;
    return pa->count != pb->count ? (pa->count > pb->count ? -1 : 1) : strcmp(pa->pair, pb->pair); }
static void json_escape(Skl2Buf *out, const char *s) {
    skl2_buf_push_u8(out, '"');
    for (const char *p = s; p && *p; ++p) {
        if (*p == '"' || *p == '\\') { skl2_buf_push_u8(out, '\\'); skl2_buf_push_u8(out, (uint8_t)*p); }
        else if (*p == '\n') skl2_buf_puts(out, "\\n");
        else if (*p == '\r') skl2_buf_puts(out, "\\r");
        else if (*p == '\t') skl2_buf_puts(out, "\\t");
        else skl2_buf_push_u8(out, (uint8_t)*p);
    } skl2_buf_push_u8(out, '"'); }
static void json_str_vec_pretty(Skl2Buf *out, const Skl2Vec *v, int indent) {
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < v->len; ++i) {
        skl2_buf_printf(out, "%s\n%*s", i ? "," : "", indent + 2, ""); json_escape(out, (const char *)v->items[i]); }
    if (v->len) skl2_buf_printf(out, "\n%*s]", indent, "");
    else skl2_buf_push_u8(out, ']');
} static void json_str_map_pretty(Skl2Buf *out, const Skl2Map *m, int indent) {
    size_t n = 0u; const char **ks = map_sorted_keys(m, 0, &n); skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < n; ++i) {
        skl2_buf_printf(out, "%s\n%*s", i ? "," : "", indent + 2, "");
        json_escape(out, ks[i]); skl2_buf_puts(out, ": "); json_escape(out, (const char *)skl2_map_get(m, ks[i])); }
    if (n) skl2_buf_printf(out, "\n%*s}", indent, "");
    else skl2_buf_push_u8(out, '}');
    skl2_xfree(ks); }
void skl2_audit_repo(Skl2Arena *a, Skl2Err *err, const char *root_dir, Skl2Buf *out_json) {
    static const char *const kModelPfx[] = {
        "dsv41_", "k3_", "glm5next_", "glm52_", "ling_", "gemma4_", "hy4_", "mimo26_", "motif_"
    }; Skl2Vec paths = {0}, items = {0}, model_files = {0}; walk_dir_skl2(a, root_dir, &paths);
    if (paths.len > 1u) { qsort(paths.items, paths.len, sizeof(void *), skl2_str_cmp_ptr); }
    size_t total_lines = 0u, train_lines = 0u, root_len = strlen(root_dir);
    while (root_len > 0u && root_dir[root_len - 1u] == '/') { root_len--; }
    for (size_t i = 0u; i < paths.len; ++i) {
        const char *p = (const char *)paths.items[i]; size_t n = 0u, flines = 0u; char *txt = skl2_read_file(p, &n);
        if (!txt) { continue; }
        for (size_t k = 0u; k < n; ++k) { if (txt[k] == '\n') { flines++; } }
        if (n && txt[n - 1u] != '\n') { flines++; }
        const char *rel = (strlen(p) > root_len && p[root_len] == '/') ? p + root_len + 1u : p, *base = strrchr(p, '/');
        if (str_starts_with(rel, "train/")) { train_lines += flines; } else { total_lines += flines; }
        if (has_prefix_in(base ? base + 1 : p, kModelPfx, ARRAY_LEN(kModelPfx))) { skl2_vec_push(&model_files, (void *)rel); }
        Skl2Unit *u = skl2_parse_file(a, err, txt, p); skl2_xfree(txt); UnitOwner o;
        for (size_t oi = 0u; unit_owner_at(u, oi, &o); ++oi)
            push_dup_item(a, &items, skl2_arena_sprintf(a, "%s %s", o.is_macro ? "macro" : "kernel", o.name), rel, o.body);
    } Skl2Map dup_pairs = {0}; size_t dup_total = 0u, dup_cross = 0u;
    scan_dup_subtrees(a, NULL, &items, SKL2_DUP_WINDOW, 1, &dup_total, &dup_cross, &dup_pairs);
    PairCount *pcs = dup_pairs.len ? ARENA_ARR(a, PairCount, dup_pairs.len) : NULL;
    for (size_t i = 0u; i < dup_pairs.len; ++i)
        pcs[i] = (PairCount){ dup_pairs.order[i], *(size_t *)skl2_map_get(&dup_pairs, dup_pairs.order[i]) };
    if (dup_pairs.len > 1u) qsort(pcs, dup_pairs.len, sizeof(*pcs), cmp_pair_desc);
    if (model_files.len > 1u) qsort(model_files.items, model_files.len, sizeof(void *), skl2_str_cmp_ptr);
    skl2_buf_printf(out_json, "{\n  \"dup_cross\": %zu,\n  \"dup_total\": %zu,\n  \"files\": %zu,\n  \"model_files\": ",
                    dup_cross, dup_total, paths.len);
    json_str_vec_pretty(out_json, &model_files, 2); skl2_buf_puts(out_json, ",\n  \"top_dup_pairs\": [");
    size_t top_n = dup_pairs.len < 12u ? dup_pairs.len : 12u;
    for (size_t i = 0u; i < top_n; ++i) {
        skl2_buf_puts(out_json, i ? ",\n    [\n      " : "\n    [\n      "); json_escape(out_json, pcs[i].pair);
        skl2_buf_printf(out_json, ",\n      %zu\n    ]", pcs[i].count); }
    skl2_buf_printf(out_json, "%s,\n  \"total_lines\": %zu,\n  \"train_lines\": %zu\n}\n", top_n ? "\n  ]" : "]", total_lines, train_lines);
    skl2_vec_free(&paths); skl2_vec_free(&items); skl2_vec_free(&model_files); skl2_map_free(&dup_pairs); }
static int64_t policy_tag_val(const char *tag) {
    if (strcmp(tag, "SKL2_TAG_NONE") == 0) return 0;
    char hex[SKL2_SHA256_HEX_LEN]; skl2_sha256_hex(tag, strlen(tag), hex); hex[16] = '\0';
    uint64_t h = strtoull(hex, NULL, 16) & 0x7FFFFFFFFFFFFFFFull;
    return (int64_t)(h ? h : 1ull); }
static char *policy_c_expr_u(Skl2Arena *a, Skl2Err *err, const Skl2Expr *e, Skl2Vec *params, Skl2Vec *tags, Skl2Map *tag_src, const char *file, int line, int *out_u) {
    static const char *const kVars[] = { "msg_bytes", "ranks", "topology", "batch", "mixer", "head_codec", "fuse_rope", "fuse_residual" };
    static const char *const kBin[] = { "&&", "||", "==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "&", "|", "^", "<<", ">>" };
    static const char *const kUn[] = { "-", "!", "~" }; *out_u = 0; switch (e->kind) {
    case EXPR_INT:
        if (e->is_u64 || e->explicit_u) { *out_u = 1; return skl2_arena_sprintf(a, "%" PRIu64 "ull", (uint64_t)e->ival); }
        if (e->ival == INT64_MIN) return skl2_arena_strdup(a, "(-9223372036854775807ll - 1ll)");
        return skl2_arena_sprintf(a, "%" PRId64 "ll", e->ival);
    case EXPR_STR: {
        char cid[128]; skl2_cid_upper(e->sval, cid, sizeof(cid)); char *tag = skl2_arena_sprintf(a, "SKL2_TAG_%s", cid);
        if (tag_src) {
            const char *prev = (const char *)skl2_map_get(tag_src, tag);
            if (prev && strcmp(prev, e->sval) != 0) skl2_fail(err, "E_DUP_DEF", file, line, "C tag collision on %s ('%s' vs '%s')", tag, prev, e->sval);
            skl2_map_set(tag_src, tag, (void *)e->sval);
        }
        vec_push_unique_str(tags, tag); return tag; }
    case EXPR_IDENT:
        if (!is_in_list(e->sval, kVars, ARRAY_LEN(kVars))) skl2_fail(err, "E_POLICY_EXPR", file, line, "unknown policy variable '%s'", e->sval);
        vec_push_unique_str(params, e->sval); return skl2_arena_strdup(a, e->sval);
    case EXPR_UN: {
        int au = 0;
        if (!is_in_list(e->op, kUn, ARRAY_LEN(kUn))) skl2_fail(err, "E_POLICY_EXPR", file, line, "unsupported unary op '%s' in policy expression", e->op);
        char * inner = policy_c_expr_u(a, err, e->a, params, tags, tag_src, file, line, &au);
        *out_u = strcmp(e->op, "!") == 0 ? 0 : au;
        if (strcmp(e->op, "-") == 0 && !au) return skl2_arena_sprintf(a, "((int64_t)(0ull - (uint64_t)%s))", inner);
        return skl2_arena_sprintf(a, "(%s%s)", e->op, inner); }
    case EXPR_BIN: {
        int lu = 0, ru = 0;
        if (!is_in_list(e->op, kBin, ARRAY_LEN(kBin))) skl2_fail(err, "E_POLICY_EXPR", file, line, "unsupported binary op '%s' in policy expression", e->op);
        char *l = policy_c_expr_u(a, err, e->a, params, tags, tag_src, file, line, &lu);
        char *r = policy_c_expr_u(a, err, e->b, params, tags, tag_src, file, line, &ru);
        if (strcmp(e->op, "&&") == 0 || strcmp(e->op, "||") == 0) return skl2_arena_sprintf(a, "(%s %s %s)", l, e->op, r);
        if (strcmp(e->op, "<<") == 0 || strcmp(e->op, ">>") == 0) {
            *out_u = lu;
            if (strcmp(e->op, "<<") == 0) { return lu ? skl2_arena_sprintf(a, "((uint64_t)%s << ((uint64_t)%s & 63u))", l, r) : skl2_arena_sprintf(a, "((int64_t)((uint64_t)%s << ((uint64_t)%s & 63u)))", l, r); }
            return lu ? skl2_arena_sprintf(a, "((uint64_t)%s >> ((uint64_t)%s & 63u))", l, r) : skl2_arena_sprintf(a, "((int64_t)%s >> ((uint64_t)%s & 63u))", l, r); }
        int is_cmp = strcmp(e->op, "==") == 0 || strcmp(e->op, "!=") == 0 || strcmp(e->op, "<") == 0 || strcmp(e->op, "<=") == 0 || strcmp(e->op, ">") == 0 || strcmp(e->op, ">=") == 0;
        int is_u = lu || ru; *out_u = is_cmp ? 0 : is_u;
        if (is_u) return skl2_arena_sprintf(a, "((uint64_t)%s %s (uint64_t)%s)", l, e->op, r);
        if (strcmp(e->op, "+") == 0 || strcmp(e->op, "-") == 0 || strcmp(e->op, "*") == 0)
            return skl2_arena_sprintf(a, "((int64_t)((uint64_t)%s %s (uint64_t)%s))", l, e->op, r);
        return skl2_arena_sprintf(a, "(%s %s %s)", l, e->op, r); }
    default: skl2_fail(err, "E_POLICY_EXPR", file, line, "unsupported policy expression kind"); return ""; } }
static char *policy_c_expr(Skl2Arena *a, Skl2Err *err, const Skl2Expr *e, Skl2Vec *params, Skl2Vec *tags, Skl2Map *tag_src, const char *file, int line) {
    int u = 0; return policy_c_expr_u(a, err, e, params, tags, tag_src, file, line, &u); }
static void validate_policy(Skl2Arena *a, Skl2Err *err, const Skl2Policy *pol, const Skl2KvVal *vars, const char *file, int line) {
    Skl2Vec tp = {0}, tt = {0}; Skl2Map ts = {0};
    for (size_t r = 0u; r < pol->rule_count; ++r) {
        (void)policy_c_expr(a, err, pol->rules[r].cond, &tp, &tt, &ts, file, line);
        if (vars && vars->kind == KV_BLOCK && vars->block->fields.len && !skl2_map_has(&vars->block->fields, pol->rules[r].target)) {
            skl2_vec_free(&tp); skl2_vec_free(&tt); skl2_map_free(&ts);
            skl2_fail(err, "E_POLICY_EXPR", file, line, "unknown policy target variant '%s'", pol->rules[r].target); } }
    if (pol->default_target && vars && vars->kind == KV_BLOCK && vars->block->fields.len && !skl2_map_has(&vars->block->fields, pol->default_target)) {
        skl2_vec_free(&tp); skl2_vec_free(&tt); skl2_map_free(&ts);
        skl2_fail(err, "E_POLICY_EXPR", file, line, "unknown policy default variant '%s'", pol->default_target); }
    skl2_vec_free(&tp); skl2_vec_free(&tt); skl2_map_free(&ts); }
static void add_kv_dicts_to_env(Skl2Arena *a, const Skl2Map *src, Skl2Map *env) {
    for (size_t i = 0u; i < src->len; ++i) {
        const char *k = src->order[i]; Skl2KvBlock *blk = (Skl2KvBlock *)skl2_map_get(src, k);
        Skl2Map *d = ARENA_NEW(a, Skl2Map);
        for (size_t j = 0u; j < blk->fields.len; ++j) {
            const char *fk = blk->fields.order[j];
            if (fk[0] == '_') continue;
            Skl2KvVal *fv = (Skl2KvVal *)skl2_map_get(&blk->fields, fk); Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal);
            if (fv->kind == KV_INT) *mv = (Skl2MetaVal){ .kind = META_INT, .ival = fv->ival, .is_u64 = fv->is_u64 };
            else if (fv->kind == KV_BOOL) *mv = (Skl2MetaVal){ .kind = META_INT, .ival = fv->bval };
            else if (fv->kind == KV_FLOAT) *mv = (Skl2MetaVal){ .kind = META_FLOAT, .fval = fv->fval };
            else if (fv->kind == KV_STR) *mv = (Skl2MetaVal){ .kind = META_STR, .sval = fv->sval };
            else continue;
            skl2_map_set(d, fk, mv); }
        Skl2MetaVal *nm = ARENA_NEW(a, Skl2MetaVal), *dm = ARENA_NEW(a, Skl2MetaVal);
        *nm = (Skl2MetaVal){ .kind = META_STR, .sval = k }; skl2_map_set(d, "name", nm);
        *dm = (Skl2MetaVal){ .kind = META_DICT, .dict = d }; skl2_map_set(env, k, dm); } }
static void resolve_consts(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, Skl2Map *env) {
    skl2_map_init(env); add_kv_dicts_to_env(a, &unit->codecs, env); add_kv_dicts_to_env(a, &unit->epilogues, env);
    for (size_t i = 0u; i < unit->consts.len; ++i) {
        const char *nm = unit->consts.order[i]; Skl2ConstDef *cd = (Skl2ConstDef *)skl2_map_get(&unit->consts, nm);
        Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal); char ebuf[256] = "";
        if (!skl2_eval_meta(a, cd->expr, env, mv, ebuf, sizeof(ebuf)))
            skl2_fail(err, "E_CONST", cd->file, cd->line, "cannot evaluate const %s: %s", nm, ebuf);
        skl2_map_set(env, nm, mv); } }
static int eval_meta_int(Skl2Arena *a, const Skl2Expr *e, const Skl2Map *env, int64_t *out, char *ebuf, size_t ecap) {
    Skl2MetaVal mv;
    if (!skl2_eval_meta(a, e, env, &mv, ebuf, ecap) || mv.kind != META_INT) return 0;
    if (mv.is_u64) { if (ebuf) snprintf(ebuf, ecap, "value exceeds signed 64-bit range"); return 0; }
    *out = mv.ival; return 1; }
typedef struct {
    Skl2Arena *a; Skl2Err *err; const Skl2Map *macros; Skl2Map *env; const char *file;
    uint32_t uid; size_t expanded_stmts; Skl2Map active_arrays, all_arrays; const char *mstack[64]; size_t mdepth;
} Expander;
static Skl2Expr *mk_int(Skl2Arena *a, int64_t v, uint8_t u) { Skl2Expr *e = ARENA_NEW(a, Skl2Expr); *e = (Skl2Expr){ .kind = EXPR_INT, .ival = v, .is_u64 = u }; return e; }
static Skl2Expr *mk_float(Skl2Arena *a, double v) { Skl2Expr *e = ARENA_NEW(a, Skl2Expr); *e = (Skl2Expr){ .kind = EXPR_FLOAT, .fval = v }; return e; }
static Skl2Expr *mk_sval(Skl2Arena *a, Skl2ExprKind k, const char *s) { Skl2Expr *e = ARENA_NEW(a, Skl2Expr); *e = (Skl2Expr){ .kind = k, .sval = s }; return e; }
static Skl2Expr *mk_bin(Skl2Arena *a, const char *op, Skl2Expr *l, Skl2Expr *r) { Skl2Expr *e = ARENA_NEW(a, Skl2Expr); *e = (Skl2Expr){ .kind = EXPR_BIN, .op = op, .a = l, .b = r }; return e; }
static Skl2Stmt *mk_stmt(Skl2Arena *a, Skl2StmtKind k, int ln) { Skl2Stmt *s = ARENA_NEW(a, Skl2Stmt); s->kind = k; s->line = ln; return s; }
static Skl2Expr *meta_to_expr(Skl2Arena *a, const Skl2MetaVal *mv, int allow_str) {
    if (mv->kind == META_INT) { Skl2Expr *e = mk_int(a, mv->ival, mv->is_u64); e->explicit_u = mv->explicit_u; return e; }
    if (mv->kind == META_FLOAT) return mk_float(a, mv->fval);
    return (allow_str && mv->kind == META_STR) ? mk_sval(a, EXPR_STR, mv->sval) : NULL; }
static int is_const_leaf(const Skl2Expr *e) { return e && (e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR); }
static int sub_can_fold_meta(Skl2ExprKind orig_k, const Skl2Expr *out, const Skl2MetaVal *mv) {
    if (orig_k == EXPR_FIELD) return 1;
    if (out->kind == EXPR_UN) {
        if (!is_const_leaf(out->a)) return 0;
        if (out->a->kind != EXPR_INT || out->a->is_u64 || strcmp(out->op, "!") == 0) return 1;
        return strcmp(out->op, "-") == 0 && !out->a->explicit_u && !mv->is_u64 && mv->ival >= -0x80000000ll; }
    if (out->kind != EXPR_BIN || !is_const_leaf(out->a) || !is_const_leaf(out->b)) { return 0; }
    if (out->a->kind != EXPR_INT || out->b->kind != EXPR_INT || out->a->is_u64 || out->b->is_u64) { return 1; }
    if (strcmp(out->op, "-") == 0 && (out->a->explicit_u || out->b->explicit_u) && out->a->ival < out->b->ival) { return 0; }
    if (strcmp(out->op, ">>") == 0 && !out->a->explicit_u && (out->a->ival < 0 || out->a->ival >= 0x80000000ll)) { return 0; }
    if (strcmp(out->op, "/") == 0 && !out->a->explicit_u && !out->b->explicit_u && (out->a->ival < 0 || out->a->ival >= 0x80000000ll || out->b->ival < 0 || out->b->ival >= 0x80000000ll)) { return 0; }
    return !mv->is_u64 && mv->ival >= -0x80000000ll && mv->ival <= 0xFFFFFFFFll;
}
static Skl2Expr *sub_expr(Expander *ex, const Skl2Expr *e, const Skl2Map *rename, int line) {
    if (!e) return NULL;
    Skl2Arena *a = ex->a;
    if (e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR) {
        Skl2Expr *c = ARENA_NEW(a, Skl2Expr); *c = *e; return c; }
    if (e->kind == EXPR_IDENT) {
        Skl2Expr *rep = (Skl2Expr *)skl2_map_get(rename, e->sval);
        if (rep) return rep;
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_map_get(ex->env, e->sval);
        Skl2Expr *me = mv ? meta_to_expr(a, mv, 0) : NULL;
        if (me != NULL && me->kind == EXPR_INT) { me->sval = e->sval; }
        return me ? me : mk_sval(a, EXPR_IDENT, e->sval); }
    if (e->kind == EXPR_TERNARY) {
        Skl2Expr *c = sub_expr(ex, e->a, rename, line); Skl2MetaVal cv;
        if (is_const_leaf(c) && skl2_try_eval_meta(a, c, ex->env, &cv))
            return sub_expr(ex, skl2_meta_truthy(&cv) ? e->b : e->c, rename, line);
        Skl2Expr *out = ARENA_NEW(a, Skl2Expr);
        *out = (Skl2Expr){ .kind = EXPR_TERNARY, .a = c, .b = sub_expr(ex, e->b, rename, line), .c = sub_expr(ex, e->c, rename, line) };
        return out; }
    Skl2Expr *out = ARENA_NEW(a, Skl2Expr); out->kind = e->kind; switch (e->kind) {
    case EXPR_FIELD: out->a = sub_expr(ex, e->a, rename, line); out->sval = e->sval; break;
    case EXPR_UN: out->op = e->op; out->a = sub_expr(ex, e->a, rename, line); break;
    case EXPR_BIN: out->op = e->op; out->a = sub_expr(ex, e->a, rename, line); out->b = sub_expr(ex, e->b, rename, line); break;
    case EXPR_CALL:
        out->sval = e->sval; out->arg_count = e->arg_count;
        if (e->arg_count) {
            out->args = ARENA_ARR(a, Skl2Expr *, e->arg_count);
            for (size_t i = 0u; i < e->arg_count; ++i) out->args[i] = sub_expr(ex, e->args[i], rename, line);
        } break;
    case EXPR_INDEX: {
        Skl2Expr *base = sub_expr(ex, e->a, rename, line), *idx = sub_expr(ex, e->b, rename, line);
        const char *pfx = base->kind == EXPR_IDENT ? (const char *)skl2_map_get(&ex->active_arrays, base->sval) : NULL;
        if (pfx != NULL) {
            Skl2MetaVal iv;
            if (!skl2_try_eval_meta(a, idx, ex->env, &iv) || iv.kind != META_INT || iv.is_u64)
                skl2_fail(ex->err, "E_CONST", ex->file, line, "register array %s index must be compile-time integer constant", base->sval);
            return mk_sval(a, EXPR_IDENT, skl2_arena_sprintf(a, "%s__%" PRId64, pfx, iv.ival)); }
        out->a = base; out->b = idx; break; }
    default: break; } Skl2MetaVal mv;
    Skl2Expr *me = (skl2_try_eval_meta(a, out, ex->env, &mv) && sub_can_fold_meta(e->kind, out, &mv)) ? meta_to_expr(a, &mv, e->kind == EXPR_FIELD) : NULL;
    return me ? me : out; }
static const char *ren_name(const Skl2Map *rename, const char *nm) {
    Skl2Expr *rep = (Skl2Expr *)skl2_map_get(rename, nm); return (rep && rep->kind == EXPR_IDENT) ? rep->sval : nm; }
static void sl_extend(Skl2StmtList *dst, const Skl2StmtList *src) { for (size_t i = 0u; i < src->len; ++i) sl_append(dst, src->items[i]); }
static void sl_consume(Skl2StmtList *dst, Skl2StmtList src) { sl_extend(dst, &src); skl2_xfree(src.items); }
static void sl_append_maybe_wrap(Skl2Arena *a, Skl2StmtList *dst, Skl2StmtList sub, int allow_wrap, int ln) {
    int has_decl = 0;
    for (size_t i = 0u; allow_wrap && i < sub.len; ++i) if (sub.items[i]->kind == STMT_DECL) { has_decl = 1; break; }
    if (has_decl) {
        Skl2Stmt *wrap = mk_stmt(a, STMT_IF, ln); wrap->e1 = mk_int(a, 1, 0u); wrap->body = sub; sl_append(dst, wrap);
    } else sl_consume(dst, sub);
} static int collect_locals_cb(const Skl2Stmt *st, void *ctx) {
    if (st->kind == STMT_DECL || st->kind == STMT_REG_ARRAY || st->kind == STMT_SHARED ||
        st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR || st->kind == STMT_UNROLL)
        skl2_map_set((Skl2Map *)ctx, st->name, (void *)1);
    return 0; }
static int has_macro_or_constexpr_cb(const Skl2Stmt *st, void *ctx) {
    return st->kind == STMT_IF_CONSTEXPR || st->kind == STMT_REG_ARRAY ||
           (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(((Expander *)ctx)->macros, st->e1->sval));
} static Skl2StmtList lower_cond_if(Expander *ex, Skl2Expr *cond, Skl2StmtList tb, Skl2StmtList eb, int ln);
static Skl2StmtList lower_short_circuit_flag(Expander *ex, Skl2Expr *cond, const char *fn, int ln) {
    Skl2StmtList empty = {0}, out = {0};
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "&&") == 0)
        return lower_cond_if(ex, cond->a, lower_short_circuit_flag(ex, cond->b, fn, ln), empty, ln);
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "||") == 0) {
        out = lower_short_circuit_flag(ex, cond->a, fn, ln);
        Skl2Expr *eq0 = mk_bin(ex->a, "==", mk_sval(ex->a, EXPR_IDENT, fn), mk_int(ex->a, 0, 0u));
        sl_consume(&out, lower_cond_if(ex, eq0, lower_short_circuit_flag(ex, cond->b, fn, ln), empty, ln)); return out; }
    Skl2Stmt *asg = mk_stmt(ex->a, STMT_ASSIGN, ln), *ifs = mk_stmt(ex->a, STMT_IF, ln);
    asg->op = "="; asg->e1 = mk_sval(ex->a, EXPR_IDENT, fn); asg->e2 = mk_int(ex->a, 1, 0u);
    ifs->e1 = cond; sl_append(&ifs->body, asg); sl_append(&out, ifs); return out; }
static char *emit_sc_flag(Expander *ex, Skl2Expr *cond, int ln, Skl2StmtList *out) {
    char *fn = skl2_arena_sprintf(ex->a, "__sc_%u", ++ex->uid); Skl2Stmt *decl = mk_stmt(ex->a, STMT_DECL, ln);
    decl->storage = "reg"; decl->vtype = "u32"; decl->name = fn; decl->e1 = mk_int(ex->a, 0, 0u); sl_append(out, decl);
    sl_consume(out, lower_short_circuit_flag(ex, cond, fn, ln)); return fn; }
static Skl2StmtList lower_cond_if(Expander *ex, Skl2Expr *cond, Skl2StmtList tb, Skl2StmtList eb, int ln) {
    Skl2StmtList empty = {0}, out = {0};
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "&&") == 0 && !eb.len)
        return lower_cond_if(ex, cond->a, lower_cond_if(ex, cond->b, tb, empty, ln), empty, ln);
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "||") == 0 && !eb.len &&
        tb.len > 0u && tb.len <= 3u && tb.items[tb.len - 1u]->kind == STMT_RETURN) {
        Skl2StmtList tb2 = {0}; sl_extend(&tb2, &tb); Skl2StmtList p1 = lower_cond_if(ex, cond->a, tb, empty, ln);
        sl_consume(&p1, lower_cond_if(ex, cond->b, tb2, empty, ln)); return p1; }
    Skl2Stmt *ifs = mk_stmt(ex->a, STMT_IF, ln); ifs->body = tb; ifs->else_body = eb;
    if (cond->kind == EXPR_BIN && (strcmp(cond->op, "&&") == 0 || strcmp(cond->op, "||") == 0))
        ifs->e1 = mk_bin(ex->a, "!=", mk_sval(ex->a, EXPR_IDENT, emit_sc_flag(ex, cond, ln, &out)), mk_int(ex->a, 0, 0u));
    else ifs->e1 = cond;
    sl_append(&out, ifs); return out; }
static void lower_loop_cond(Expander *ex, Skl2Expr **cond_io, Skl2StmtList *body_io, int ln) {
    Skl2Expr *cond = *cond_io;
    if (cond->kind != EXPR_BIN || (strcmp(cond->op, "&&") != 0 && strcmp(cond->op, "||") != 0)) return;
    Skl2StmtList nb = {0}; Skl2Stmt *ifs = mk_stmt(ex->a, STMT_IF, ln);
    ifs->e1 = mk_bin(ex->a, "==", mk_sval(ex->a, EXPR_IDENT, emit_sc_flag(ex, cond, ln, &nb)), mk_int(ex->a, 0, 0u));
    sl_append(&ifs->body, mk_stmt(ex->a, STMT_BREAK, ln)); sl_append(&nb, ifs); sl_consume(&nb, *body_io);
    *body_io = nb; *cond_io = mk_int(ex->a, 1, 0u); }
static Skl2StmtList expand_stmts(Expander *ex, const Skl2StmtList *stmts, const Skl2Map *rename);
static Skl2StmtList expand_scoped_stmts(Expander *ex, const Skl2StmtList *stmts, const Skl2Map *rename, const char *shadow) {
    Skl2Map saved = {0}; map_copy_vals(&ex->active_arrays, &saved, NULL);
    if (shadow) skl2_map_del(&ex->active_arrays, shadow);
    Skl2StmtList res = expand_stmts(ex, stmts, rename);
    skl2_map_free(&ex->active_arrays); ex->active_arrays = saved; return res;
}
static int lval_const_lane(const Skl2Expr *e) {
    if (e->kind == EXPR_INDEX && e->b != NULL && e->b->kind == EXPR_INT && !e->b->is_u64 && e->b->ival >= 0 && e->b->ival < 16) { return (int)e->b->ival; }
    if (e->kind == EXPR_FIELD && e->sval != NULL && e->sval[0] != '\0' && e->sval[1] == '\0') {
        const char *p = strchr("xyzw", e->sval[0]); if (p != NULL) { return (int)(p - "xyzw"); }
    }
    return -1;
}
static const char *lval_root_ident_lane(const Skl2Expr *e, int *out_lane) {
    int lane = -1;
    if (e != NULL && (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) && e->a != NULL && e->a->kind == EXPR_IDENT) {
        lane = lval_const_lane(e);
    }
    while (e != NULL && (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD)) { e = e->a; }
    if (out_lane != NULL) { *out_lane = lane; }
    return (e != NULL && e->kind == EXPR_IDENT) ? e->sval : NULL;
}
static const char *lval_root_ident(const Skl2Expr *e) { return lval_root_ident_lane(e, NULL); }
typedef struct { const char *id; int lane, hit; } AliasHitCtx;
static void expr_alias_walk(const Skl2Expr *e, AliasHitCtx *ac) {
    if (e == NULL || ac->hit) { return; }
    if ((e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) && e->a != NULL && e->a->kind == EXPR_IDENT && strcmp(e->a->sval, ac->id) == 0) {
        int ln = lval_const_lane(e);
        if (ac->lane < 0 || ln < 0 || ac->lane == ln) { ac->hit = 1; }
        if (e->b != NULL) { expr_alias_walk(e->b, ac); }
        return;
    }
    if (e->kind == EXPR_IDENT && strcmp(e->sval, ac->id) == 0) { ac->hit = 1; return; }
    expr_alias_walk(e->a, ac); expr_alias_walk(e->b, ac); expr_alias_walk(e->c, ac);
    for (size_t i = 0u; i < e->arg_count; ++i) { expr_alias_walk(e->args[i], ac); }
}
static int param_idx_of(const Skl2MacroDef *md, const char *nm) {
    if (nm == NULL) { return -1; }
    for (size_t p = 0u; p < md->param_count && p < 64u; ++p) { if (strcmp(md->params[p], nm) == 0) { return (int)p; } }
    return -1;
}
typedef struct { Expander *ex; const Skl2MacroDef *md; const Skl2Map *sub_ren; Skl2Expr *const *sargs; const uint64_t *alias_of; uint64_t wmask; int ln; } WbrCtx;
static void wbr_expr_cb(const Skl2Expr *e, void *ctx) {
    if (e->kind != EXPR_IDENT) { return; }
    WbrCtx *wc = (WbrCtx *)ctx; int pr = param_idx_of(wc->md, e->sval);
    if (pr >= 0 && (wc->alias_of[pr] & wc->wmask) != 0ull) {
        int pw = __builtin_ctzll(wc->alias_of[pr] & wc->wmask);
        skl2_fail(wc->ex->err, "E_MACRO_ALIAS", wc->ex->file, wc->ln,
                  "macro %s writes param '%s' before reading aliased arg '%s' in param '%s'; snapshot to a local reg first",
                  wc->md->name, wc->md->params[pw], lval_root_ident(wc->sargs[pw]), wc->md->params[pr]);
    }
}
static int stmt_assigns_id_cb(const Skl2Stmt *st, void *ctx) {
    const char *nm = (const char *)ctx;
    if (st->kind == STMT_ASSIGN) { const char *id = lval_root_ident(st->e1); return id != NULL && strcmp(id, nm) == 0; }
    return 0;
}
static void check_macro_wbr_stmts(WbrCtx *wc, const Skl2StmtList *stmts) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_ASSIGN) {
            if (strcmp(st->op, "=") != 0) { walk_expr(st->e1, wbr_expr_cb, wc); }
            else if (st->e1->kind == EXPR_INDEX) { walk_expr(st->e1->b, wbr_expr_cb, wc); }
            walk_expr(st->e2, wbr_expr_cb, wc);
            int pw = param_idx_of(wc->md, lval_root_ident(st->e1));
            if (pw >= 0) { wc->wmask |= (1ull << (unsigned)pw); }
        } else if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(wc->ex->macros, st->e1->sval)) {
            Skl2MacroDef *sub = (Skl2MacroDef *)skl2_map_get(wc->ex->macros, st->e1->sval); uint64_t add_w = 0ull;
            for (size_t a = 0u; a < st->e1->arg_count && a < sub->param_count; ++a) {
                int sub_wr = walk_stmts(&sub->body, stmt_assigns_id_cb, (void *)sub->params[a]);
                if (!sub_wr) { walk_expr(st->e1->args[a], wbr_expr_cb, wc); }
                else { int pw = param_idx_of(wc->md, lval_root_ident(st->e1->args[a])); if (pw >= 0) { add_w |= (1ull << (unsigned)pw); } }
            }
            wc->wmask |= add_w;
        } else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            Skl2MetaVal cv;
            if (st->kind == STMT_IF_CONSTEXPR && skl2_try_eval_meta(wc->ex->a, sub_expr(wc->ex, st->e1, wc->sub_ren, wc->ln), wc->ex->env, &cv)) {
                check_macro_wbr_stmts(wc, skl2_meta_truthy(&cv) ? &st->body : &st->else_body);
                continue;
            }
            walk_expr(st->e1, wbr_expr_cb, wc); uint64_t w0 = wc->wmask, w1 = w0, w2 = w0;
            wc->wmask = w1; check_macro_wbr_stmts(wc, &st->body); w1 = wc->wmask;
            wc->wmask = w2; check_macro_wbr_stmts(wc, &st->else_body); w2 = wc->wmask;
            wc->wmask = w1 | w2;
        } else if (stmt_has_body(st->kind)) {
            walk_stmt_exprs(st, 0, wbr_expr_cb, wc); check_macro_wbr_stmts(wc, &st->body);
            if (st->step != NULL) { walk_stmt_exprs(st->step, 0, wbr_expr_cb, wc); }
        } else { walk_stmt_exprs(st, 0, wbr_expr_cb, wc); }
    }
}
static void check_macro_arg_aliasing(Expander *ex, const Skl2MacroDef *md, const Skl2Map *sub_ren, Skl2Expr *const *sargs, int ln) {
    if (md->param_count <= 1u || md->param_count > 64u) { return; }
    uint64_t alias_of[64] = {0}, any = 0ull;
    for (size_t pw = 0u; pw < md->param_count; ++pw) {
        int lane_w = -1; const char *id_w = lval_root_ident_lane(sargs[pw], &lane_w);
        if (id_w == NULL || !walk_stmts(&md->body, stmt_assigns_id_cb, (void *)md->params[pw])) { continue; }
        for (size_t pr = 0u; pr < md->param_count; ++pr) {
            if (pr == pw) { continue; }
            AliasHitCtx ac = { id_w, lane_w, 0 }; expr_alias_walk(sargs[pr], &ac);
            if (ac.hit) { alias_of[pr] |= (1ull << (unsigned)pw); any = 1ull; }
        }
    }
    if (any != 0ull) { WbrCtx wc = { ex, md, sub_ren, sargs, alias_of, 0ull, ln }; check_macro_wbr_stmts(&wc, &md->body); }
}
static Skl2StmtList expand_stmts(Expander *ex, const Skl2StmtList *stmts, const Skl2Map *rename) {
    Skl2StmtList out = {0};
    ex->expanded_stmts += stmts->len;
    if (ex->expanded_stmts > 16384u) { skl2_fail(ex->err, "E_COMPLEXITY", ex->file, stmts->len ? stmts->items[0]->line : 1, "expanded statement count exceeds 16384"); }
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i]; int ln = st->line;
        if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(ex->macros, st->e1->sval)) {
            const char *mn = st->e1->sval;
            if (is_in_list(mn, ex->mstack, ex->mdepth)) { skl2_fail(ex->err, "E_MACRO_RECURSION", ex->file, ln, "recursive macro expansion: %s", mn); }
            Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(ex->macros, mn);
            if (st->e1->arg_count != md->param_count) {
                skl2_fail(ex->err, "E_MACRO_ARITY", ex->file, ln, "macro %s expects %zu args, got %zu", mn, md->param_count, st->e1->arg_count); }
            ex->uid++; Skl2Map sub_ren = {0}, m_locals = {0}; map_copy_vals(rename, &sub_ren, NULL);
            Skl2Expr **sargs = ARENA_ARR(ex->a, Skl2Expr *, md->param_count ? md->param_count : 1u);
            for (size_t p = 0u; p < md->param_count; ++p) {
                sargs[p] = sub_expr(ex, st->e1->args[p], rename, ln);
                skl2_map_set(&sub_ren, md->params[p], sargs[p]); }
            check_macro_arg_aliasing(ex, md, &sub_ren, sargs, ln);
            walk_stmts(&md->body, collect_locals_cb, &m_locals);
            for (size_t l = 0u; l < m_locals.len; ++l)
                if (!is_in_list(m_locals.order[l], md->params, md->param_count))
                    skl2_map_set(&sub_ren, m_locals.order[l], mk_sval(ex->a, EXPR_IDENT, skl2_arena_sprintf(ex->a, "__m%u_%s", ex->uid, m_locals.order[l])));
            skl2_map_free(&m_locals);
            if (ex->mdepth >= 63u) skl2_fail(ex->err, "E_MACRO_RECURSION", ex->file, ln, "macro recursion too deep");
            ex->mstack[ex->mdepth++] = mn; sl_consume(&out, expand_stmts(ex, &md->body, &sub_ren)); ex->mdepth--;
            skl2_map_free(&sub_ren);
        } else if (st->kind == STMT_REG_ARRAY) {
            const char *nm = ren_name(rename, st->name); int64_t szv = 0; char ebuf[256] = "";
            if (!eval_meta_int(ex->a, sub_expr(ex, st->e1, rename, ln), ex->env, &szv, ebuf, sizeof(ebuf)))
                skl2_fail(ex->err, "E_CONST", ex->file, ln, "register array %s size must be compile-time constant: %s", nm, ebuf);
            if (szv <= 0 || szv > 248)
                skl2_fail(ex->err, "E_VEC_INDEX", ex->file, ln, "register array %s size %" PRId64 " out of range 1..248", nm, szv);
            const char *pfx = skl2_map_has(&ex->all_arrays, nm) ? skl2_arena_sprintf(ex->a, "__ra%u_%s", ++ex->uid, nm) : nm;
            int64_t *nptr = ARENA_NEW(ex->a, int64_t); *nptr = szv;
            skl2_map_set(&ex->active_arrays, nm, (void *)pfx); skl2_map_set(&ex->all_arrays, pfx, nptr);
            for (int64_t k = 0; k < szv; ++k) {
                Skl2Stmt *ns = mk_stmt(ex->a, STMT_DECL, ln);
                ns->storage = st->storage; ns->vtype = st->vtype; ns->name = skl2_arena_sprintf(ex->a, "%s__%" PRId64, pfx, k);
                sl_append(&out, ns); }
        } else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            Skl2Expr *cond = sub_expr(ex, st->e1, rename, ln); Skl2MetaVal cv;
            if ((st->kind == STMT_IF_CONSTEXPR || is_const_leaf(cond)) && skl2_try_eval_meta(ex->a, cond, ex->env, &cv)) {
                const Skl2StmtList *chosen = skl2_meta_truthy(&cv) ? &st->body : &st->else_body;
                sl_append_maybe_wrap(ex->a, &out, st->kind == STMT_IF ? expand_scoped_stmts(ex, chosen, rename, NULL) : expand_stmts(ex, chosen, rename), st->kind == STMT_IF, ln);
            } else if (st->kind == STMT_IF_CONSTEXPR) skl2_fail(ex->err, "E_CONST", ex->file, ln, "if constexpr condition is not compile-time constant");
            else sl_consume(&out, lower_cond_if(ex, cond, expand_scoped_stmts(ex, &st->body, rename, NULL), expand_scoped_stmts(ex, &st->else_body, rename, NULL), ln));
        } else if (st->kind == STMT_UNROLL) {
            const char *var = ren_name(rename, st->name);
            Skl2Expr *se = sub_expr(ex, st->e1, rename, ln), *ee = sub_expr(ex, st->e2, rename, ln); Skl2MetaVal sv, ev;
            Skl2Map sub_ren = {0}; map_copy_vals(rename, &sub_ren, st->name);
            int const_bounds = skl2_try_eval_meta(ex->a, se, ex->env, &sv) && skl2_try_eval_meta(ex->a, ee, ex->env, &ev) && sv.kind == META_INT && ev.kind == META_INT;
            if (const_bounds && (sv.is_u64 || ev.is_u64)) skl2_fail(ex->err, "E_CONST", ex->file, ln, "unroll bounds exceed signed 64-bit range");
            if (const_bounds && ev.ival <= sv.ival) { skl2_map_free(&sub_ren); continue; }
            if (const_bounds && (uint64_t)ev.ival - (uint64_t)sv.ival > 256ull)
                skl2_fail(ex->err, "E_COMPLEXITY", ex->file, ln, "unroll trip count exceeds max 256");
            if (const_bounds && (walk_stmts(&st->body, has_macro_or_constexpr_cb, ex) || ex->active_arrays.len > 0u)) {
                int had = skl2_map_has(ex->env, var); void *old = skl2_map_get(ex->env, var);
                for (int64_t iv = sv.ival; iv < ev.ival; ++iv) {
                    Skl2MetaVal *imv = ARENA_NEW(ex->a, Skl2MetaVal);
                    *imv = (Skl2MetaVal){ .kind = META_INT, .ival = iv }; skl2_map_set(ex->env, var, imv);
                    skl2_map_set(&sub_ren, st->name, mk_int(ex->a, iv, 0u));
                    sl_append_maybe_wrap(ex->a, &out, expand_scoped_stmts(ex, &st->body, &sub_ren, var), 1, ln); }
                if (had) skl2_map_set(ex->env, var, old); else skl2_map_del(ex->env, var);
            } else {
                skl2_map_set(&sub_ren, st->name, mk_sval(ex->a, EXPR_IDENT, var));
                Skl2Stmt *ns = mk_stmt(ex->a, STMT_UNROLL, ln);
                ns->name = var; ns->e1 = se; ns->e2 = ee; ns->body = expand_scoped_stmts(ex, &st->body, &sub_ren, var);
                sl_append(&out, ns); }
            skl2_map_free(&sub_ren);
        } else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) {
            const char *vname = ren_name(rename, st->name); Skl2Map sub_ren = {0}; map_copy_vals(rename, &sub_ren, NULL);
            skl2_map_set(&sub_ren, st->name, mk_sval(ex->a, EXPR_IDENT, vname));
            Skl2Stmt *ns = mk_stmt(ex->a, st->kind, ln);
            ns->storage = st->storage; ns->vtype = st->vtype; ns->name = vname;
            ns->e1 = sub_expr(ex, st->e1, rename, ln);
            Skl2Map saved_a = {0}; map_copy_vals(&ex->active_arrays, &saved_a, NULL); skl2_map_del(&ex->active_arrays, vname);
            ns->e2 = sub_expr(ex, st->e2, &sub_ren, ln);
            ns->e3 = st->e3 ? sub_expr(ex, st->e3, rename, ln) : NULL;
            ns->step = mk_stmt(ex->a, STMT_ASSIGN, ln); ns->step->op = st->step->op;
            ns->step->e1 = sub_expr(ex, st->step->e1, &sub_ren, ln); ns->step->e2 = sub_expr(ex, st->step->e2, &sub_ren, ln);
            ns->body = expand_stmts(ex, &st->body, &sub_ren);
            skl2_map_free(&ex->active_arrays); ex->active_arrays = saved_a;
            if (st->kind == STMT_FOR) lower_loop_cond(ex, &ns->e2, &ns->body, ln);
            skl2_map_free(&sub_ren); sl_append(&out, ns);
        } else {
            Skl2Stmt *ns = mk_stmt(ex->a, st->kind, ln);
            ns->storage = st->storage; ns->vtype = st->vtype; ns->op = st->op;
            if (st->name) ns->name = ren_name(rename, st->name);
            if (st->e1) ns->e1 = sub_expr(ex, st->e1, rename, ln);
            if (st->e2) ns->e2 = sub_expr(ex, st->e2, rename, ln);
            if (st->kind == STMT_DECL || st->kind == STMT_SHARED) skl2_map_del(&ex->active_arrays, ns->name);
            if (st->kind == STMT_WHILE) { ns->body = expand_scoped_stmts(ex, &st->body, rename, NULL); lower_loop_cond(ex, &ns->e1, &ns->body, ln); }
            sl_append(&out, ns); } }
    return out; }
typedef struct { int acq, rel, may_rel, exited, brk, brk_noacq, brk_may_rel; } PdlState;
static void pdl_scan_expr_calls(const Skl2Expr *e, Skl2Err *err, const char *kname, const char *file, int ln, PdlState *cur) {
    if (e == NULL) { return; }
    Skl2Vec calls = {0}; walk_expr_refs(e, NULL, NULL, &calls, NULL);
    for (size_t c = 0u; c < calls.len; ++c) {
        const char *cn = (const char *)calls.items[c];
        if (is_pdl_wait(cn)) { cur->acq = 1; }
        else if (is_pdl_release(cn)) { cur->rel = 1; cur->may_rel = 1; }
        else if (is_store_call(cn) && (!cur->acq || cur->may_rel)) {
            skl2_vec_free(&calls);
            skl2_fail(err, "E_PDL_HAZARD", file, ln, "PDL kernel %s performs global write %s() %s", kname, cn, !cur->acq ? "before acqbulk()/pdl_wait()" : "after preexit()/pdl_release()"); } }
    skl2_vec_free(&calls); }
static PdlState pdl_step_lowered(Skl2Arena *a, Skl2Err *err, const Skl2StmtList *stmts, const Skl2Map *env, const char *kname, const char *file, PdlState cur) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        pdl_scan_expr_calls(st->e1, err, kname, file, st->line, &cur); pdl_scan_expr_calls(st->e2, err, kname, file, st->line, &cur); pdl_scan_expr_calls(st->e3, err, kname, file, st->line, &cur);
        if (st->kind == STMT_RETURN) {
            if (!cur.rel) { skl2_fail(err, "E_PDL_HAZARD", file, st->line, "PDL kernel %s returns without calling preexit()/pdl_release()", kname); }
            cur.exited = 1; return cur; }
        if (st->kind == STMT_BREAK) { cur.brk = 1; if (!cur.acq) { cur.brk_noacq = 1; } if (cur.may_rel) { cur.brk_may_rel = 1; } cur.exited = 1; return cur; }
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            Skl2MetaVal cv;
            if (skl2_try_eval_meta(a, st->e1, env, &cv)) {
                cur = pdl_step_lowered(a, err, skl2_meta_truthy(&cv) ? &st->body : &st->else_body, env, kname, file, cur);
                if (cur.exited) { return cur; }
            } else {
                PdlState s1 = pdl_step_lowered(a, err, &st->body, env, kname, file, cur), s2 = st->else_body.len ? pdl_step_lowered(a, err, &st->else_body, env, kname, file, cur) : cur;
                int ba = s1.brk || s2.brk, bna = s1.brk_noacq || s2.brk_noacq || (s1.brk && !s2.acq) || (s2.brk && !s1.acq), bmr = s1.brk_may_rel || s2.brk_may_rel || (s1.brk && s2.may_rel) || (s2.brk && s1.may_rel);
                if (s1.exited && s2.exited) { return (PdlState){ s1.acq && s2.acq, s1.rel && s2.rel, s1.may_rel || s2.may_rel, 1, ba, bna, bmr }; }
                cur.acq = s1.exited ? s2.acq : (s2.exited ? s1.acq : (s1.acq && s2.acq));
                cur.rel = s1.exited ? s2.rel : (s2.exited ? s1.rel : (s1.rel && s2.rel));
                cur.may_rel = s1.exited ? s2.may_rel : (s2.exited ? s1.may_rel : (s1.may_rel || s2.may_rel));
                cur.brk |= ba; cur.brk_noacq |= bna; cur.brk_may_rel |= bmr; }
        } else if (st->kind == STMT_UNROLL) {
            Skl2MetaVal sv, ev;
            int cb = skl2_try_eval_meta(a, st->e1, env, &sv) && skl2_try_eval_meta(a, st->e2, env, &ev) && sv.kind == META_INT && ev.kind == META_INT;
            if (cb && ev.ival <= sv.ival) { continue; }
            int trips = (!cb || ev.ival - sv.ival > 1) ? 2 : 1;
            for (int t = 0; t < trips; ++t) { cur = pdl_step_lowered(a, err, &st->body, env, kname, file, cur); if (cur.exited) { return cur; } }
        } else if (stmt_has_body(st->kind)) {
            PdlState sub = pdl_step_lowered(a, err, &st->body, env, kname, file, (PdlState){ cur.acq, cur.rel, cur.may_rel, 0, 0, 0, 0 });
            if (!sub.exited && st->step) { pdl_scan_expr_calls(st->step->e1, err, kname, file, st->line, &sub); pdl_scan_expr_calls(st->step->e2, err, kname, file, st->line, &sub); }
            if (!sub.exited && sub.may_rel) {
                (void)pdl_step_lowered(a, err, &st->body, env, kname, file, sub);
                pdl_scan_expr_calls(st->e1, err, kname, file, st->line, &sub); pdl_scan_expr_calls(st->e2, err, kname, file, st->line, &sub);
                cur.may_rel = 1; }
            if (sub.brk_noacq) { cur.acq = 0; }
            if (sub.brk_may_rel) { cur.may_rel = 1; } }
    } return cur; }
static void check_pdl_lowered(Skl2Arena *a, Skl2Err *err, const Skl2LoweredKernel *lk, const Skl2Map *env) {
    Skl2Map refs = {0}, calls = {0}; collect_refs_and_calls(&lk->body, &refs, &calls);
    int has_pdl = lk->pdl;
    for (size_t i = 0u; i < calls.len && !has_pdl; ++i)
        if (is_pdl_wait(calls.order[i]) || is_pdl_release(calls.order[i])) has_pdl = 1;
    skl2_map_free(&refs); skl2_map_free(&calls);
    if (!has_pdl) return;
    PdlState end = pdl_step_lowered(a, err, &lk->body, env, lk->name, lk->file, (PdlState){0});
    if (!end.exited && !end.rel) skl2_fail(err, "E_PDL_HAZARD", lk->file, lk->line, "PDL kernel %s exits without calling preexit()/pdl_release()", lk->name);
}
static Skl2LoweredKernel *lower_kernel(Skl2Arena *a, Skl2Err *err, const Skl2KernelDef *kdef, const char *name, Skl2Map *env, const Skl2Map *macros) {
    Skl2LoweredKernel *lk = ARENA_NEW(a, Skl2LoweredKernel);
    lk->name = name; lk->file = kdef->file; lk->line = kdef->line;
    lk->pdl = kdef->attrs.has_pdl; lk->has_cluster = kdef->attrs.has_cluster;
    for (int i = 0; i < 3; ++i) lk->cluster[i] = (uint32_t)kdef->attrs.cluster[i];
    if (kdef->param_count) lk->params = ARENA_ARR(a, Skl2LoweredParam, kdef->param_count);
    char ebuf[256] = "";
    for (size_t i = 0u; i < kdef->param_count; ++i) {
        const Skl2ParamDef *pd = &kdef->params[i];
        if (pd->cond) {
            Skl2MetaVal cv;
            if (!skl2_eval_meta(a, pd->cond, env, &cv, ebuf, sizeof(ebuf)))
                skl2_fail(err, "E_CONST", kdef->file, kdef->line, "kernel %s header const eval failed: %s", name, ebuf);
            if ((cv.kind == META_INT && cv.ival == 0) || (cv.kind == META_FLOAT && cv.fval == 0.0)) continue;
        } Skl2LoweredParam lp = { pd->name, pd->type, pd->is_ptr, pd->is_blob, 0u, 0u };
        if (pd->is_blob) {
            int64_t bb = 0, ba = 0;
            if (!eval_meta_int(a, pd->blob_bytes, env, &bb, ebuf, sizeof(ebuf)) ||
                !eval_meta_int(a, pd->blob_align, env, &ba, ebuf, sizeof(ebuf)))
                skl2_fail(err, "E_CONST", kdef->file, kdef->line, "kernel %s blob param const eval failed: %s", name, ebuf);
            if (bb <= 0 || ba <= 0 || ba > 128 || (ba & (ba - 1)) != 0)
                skl2_fail(err, "E_PARAM_BOUNDS", kdef->file, kdef->line, "kernel %s blob %s invalid size/align (%" PRId64 ", %" PRId64 ")", name, pd->name, bb, ba);
            if (bb > 0x3FFF)
                skl2_fail(err, "E_ELF", kdef->file, kdef->line, "kernel %s blob %s exceeds 16383 bytes (%" PRId64 ")", name, pd->name, bb);
            lp.blob_bytes = (uint32_t)bb; lp.blob_align = (uint32_t)ba; }
        lk->params[lk->param_count++] = lp; }
    int64_t bv = 0, rv = 0;
    if (!eval_meta_int(a, kdef->block_expr, env, &bv, ebuf, sizeof(ebuf)) ||
        !eval_meta_int(a, kdef->regs_expr, env, &rv, ebuf, sizeof(ebuf)))
        skl2_fail(err, "E_CONST", kdef->file, kdef->line, "kernel %s header const eval failed: %s", name, ebuf);
    if (bv < 32 || bv > 1024 || (bv % 32) != 0 || rv < 1 || rv > 255)
        skl2_fail(err, "E_SYNTAX", kdef->file, kdef->line, "kernel %s invalid launch bounds [%" PRId64 ", %" PRId64 "]", name, bv, rv);
    lk->block = (uint32_t)bv; lk->regs = (uint32_t)rv;
    Expander ex = { .a = a, .err = err, .macros = macros, .env = env, .file = kdef->file }; Skl2Map empty_ren = {0};
    lk->body = expand_stmts(&ex, &kdef->body, &empty_ren); skl2_map_free(&ex.active_arrays); lk->reg_arrays = ex.all_arrays; Skl2Map tern_consts = {0};
    map_copy_keys(env, &tern_consts);
    walk_stmt_tern(err, &lk->body, &tern_consts, skl2_arena_sprintf(a, "kernel %s", name), kdef->file);
    skl2_map_free(&tern_consts); check_pdl_lowered(a, err, lk, env); return lk; }
Skl2LoweredProg *skl2_lower_unit(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const Skl2Map *only_set, const Skl2Map *renames, int allow_unused_lib) {
    skl2_check_anti_slop(a, err, unit, allow_unused_lib);
    for (size_t i = 0u; i < unit->primitives.len; ++i) {
        Skl2Map *vers = (Skl2Map *)skl2_map_get(&unit->primitives, unit->primitives.order[i]);
        for (size_t j = 0u; j < vers->len; ++j) {
            Skl2PrimDef *pd = (Skl2PrimDef *)skl2_map_get(vers, vers->order[j]);
            Skl2KvVal *pv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
            Skl2KvVal *vv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
            if (pv && pv->kind == KV_POLICY && pv->policy) validate_policy(a, err, pv->policy, vv, pd->file, pd->line);
        } }
    Skl2Map base_env, seen_out = {0}; resolve_consts(a, err, unit, &base_env); Skl2Vec lowered = {0};
    size_t total = unit->instantiations.len + unit->kernels.len;
    for (size_t idx = 0u; idx < total; ++idx) {
        int is_inst = idx < unit->instantiations.len;
        const Skl2InstDef *inst = is_inst ? (const Skl2InstDef *)unit->instantiations.items[idx] : NULL;
        const Skl2KernelDef *kd = is_inst ? (const Skl2KernelDef *)skl2_map_get(&unit->templates, inst->tpl_name)
                                          : (const Skl2KernelDef *)unit->kernels.items[idx - unit->instantiations.len];
        const char *raw_name = is_inst ? inst->name : kd->name;
        if (is_inst) {
            if (!kd) skl2_fail(err, "E_TEMPLATE", inst->file, inst->line, "unknown template '%s'", inst->tpl_name);
            if (inst->arg_count != kd->tparam_count)
                skl2_fail(err, "E_TEMPLATE", inst->file, inst->line, "template %s expects %zu args, got %zu", inst->tpl_name, kd->tparam_count, inst->arg_count);
        }
        if (only_set && only_set->len && !skl2_map_has(only_set, raw_name)) continue;
        Skl2Map env = {0}; map_copy_vals(&base_env, &env, NULL);
        if (is_inst) {
            char ebuf[256] = "";
            for (size_t p = 0u; p < kd->tparam_count; ++p) {
                Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal);
                if (!skl2_eval_meta(a, inst->args[p], &base_env, mv, ebuf, sizeof(ebuf))) {
                    skl2_map_free(&env); skl2_vec_free(&lowered);
                    skl2_fail(err, "E_CONST", inst->file, inst->line, "template arg %s for %s: %s", kd->tparams[p], inst->name, ebuf);
                } skl2_map_set(&env, kd->tparams[p], mv); } }
        const char *kname = (renames && skl2_map_has(renames, raw_name)) ? (const char *)skl2_map_get(renames, raw_name) : raw_name;
        if (skl2_map_has(&seen_out, kname)) {
            skl2_map_free(&env); skl2_map_free(&seen_out); skl2_map_free(&base_env); skl2_vec_free(&lowered);
            skl2_fail(err, "E_DUP_DEF", is_inst ? inst->file : kd->file, is_inst ? inst->line : kd->line, "duplicate lowered kernel symbol '%s'", kname);
        } skl2_map_set(&seen_out, kname, (void *)1);
        skl2_vec_push(&lowered, lower_kernel(a, err, kd, kname, &env, &unit->macros)); skl2_map_free(&env); }
    skl2_map_free(&seen_out); Skl2LoweredProg *prog = ARENA_NEW(a, Skl2LoweredProg);
    for (size_t e = 0u; e < base_env.len; ++e) {
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_map_get(&base_env, base_env.order[e]);
        if (mv->kind == META_INT || mv->kind == META_FLOAT) skl2_map_set(&prog->consts, base_env.order[e], mv);
    } skl2_map_free(&base_env); prog->kernel_count = lowered.len;
    if (lowered.len) {
        prog->kernels = ARENA_ARR(a, Skl2LoweredKernel *, lowered.len);
        memcpy(prog->kernels, lowered.items, lowered.len * sizeof(Skl2LoweredKernel *)); }
    skl2_vec_free(&lowered); return prog; }
static int parse_ver_num(Skl2Err *err, const char *v, uint64_t *out_num) {
    if (!v || v[0] != 'v' || !v[1]) return 0;
    for (size_t i = 1u; v[i]; ++i) if (!isdigit((unsigned char)v[i])) return 0;
    char *end = NULL; errno = 0; uint64_t n = strtoull(v + 1, &end, 10);
    if (errno == ERANGE || !end || *end != '\0') skl2_fail(err, "E_VERSION", "<input>", 1, "version '%s' exceeds 64-bit range", v);
    *out_num = n; return 1; }
static int ver_gt(Skl2Err *err, const char *a, const char *b) {
    uint64_t na = 0u, nb = 0u; int ia = parse_ver_num(err, a, &na), ib = parse_ver_num(err, b, &nb);
    return ia != ib ? (ia > ib) : ((ia && na != nb) ? (na > nb) : (strcmp(a, b) > 0)); }
const char *skl2_resolve_version(Skl2Err *err, const Skl2Map *table, const char *name, const char *version, const char *kind, void **out_obj) {
    Skl2Map *vers = (Skl2Map *)skl2_map_get(table, name);
    if (!vers || !vers->len) skl2_fail(err, "E_REF", "<input>", 1, "unknown %s '%s'", kind, name);
    const char *pick = version; uint64_t vdummy = 0u;
    if (!version || strcmp(version, "latest") == 0) {
        pick = vers->order[0]; (void)parse_ver_num(err, pick, &vdummy);
        for (size_t i = 1u; i < vers->len; ++i) if (ver_gt(err, vers->order[i], pick)) pick = vers->order[i];
    } else {
        (void)parse_ver_num(err, version, &vdummy);
        if (!skl2_map_has(vers, version)) skl2_fail(err, "E_VERSION", "<input>", 1, "%s %s@%s not found", kind, name, version);
    }
    if (out_obj) *out_obj = skl2_map_get(vers, pick);
    return pick; }
void skl2_match_bundle_patterns(const Skl2Map *avail, Skl2KvVal *const *patterns, size_t pat_count, Skl2Map *out_picked) {
    for (size_t i = 0u; i < avail->len; ++i) {
        const char *nm = avail->order[i]; int inc = 0, exc = 0;
        for (size_t p = 0u; p < pat_count; ++p) {
            if (patterns[p]->kind != KV_STR || !patterns[p]->sval) continue;
            const char *pat = patterns[p]->sval;
            if (pat[0] == '!') { if (skl2_fnmatch(pat + 1, nm)) exc = 1; }
            else if (skl2_fnmatch(pat, nm)) inc = 1;
        }
        if (inc && !exc) skl2_map_set(out_picked, nm, (void *)1);
    } }
static void add_kernel_val(const Skl2KvVal *v, const Skl2Map *avail, Skl2Map *om, Skl2Vec *ov) {
    if (!v || v->kind != KV_STR || (avail && !skl2_map_has(avail, v->sval))) return;
    if (om) skl2_map_set(om, v->sval, (void *)1);
    if (ov) skl2_vec_push(ov, (void *)v->sval);
}
static void collect_variant_kernels(const Skl2KvBlock *vs, const Skl2Map *avail, Skl2Map *om, Skl2Vec *ov, int include_list) {
    if (!vs) return;
    add_kernel_val((const Skl2KvVal *)skl2_map_get(&vs->fields, "kernel"), avail, om, ov);
    if (!include_list) return;
    Skl2KvVal *kns = (Skl2KvVal *)skl2_map_get(&vs->fields, "kernels");
    if (kns && kns->kind == KV_LIST) for (size_t j = 0u; j < kns->count; ++j) add_kernel_val(kns->items[j], avail, om, ov);
}
void skl2_select_primitive_kernels(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char **prim_specs, size_t spec_count, const Skl2Map *avail, Skl2Map *out_picked) {
    for (size_t i = 0u; i < spec_count; ++i) {
        const char *pname, *pver; split_ver_spec(a, prim_specs[i], &pname, &pver); void *obj_p = NULL;
        skl2_resolve_version(err, &unit->primitives, pname, pver, "primitive", &obj_p);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
        Skl2KvVal *bs = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "bundle_select");
        if (bs && bs->kind == KV_LIST) skl2_match_bundle_patterns(avail, bs->items, bs->count, out_picked);
        Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
        if (vars && vars->kind == KV_BLOCK) {
            for (size_t v = 0u; v < vars->block->fields.len; ++v) {
                Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars->block->fields, vars->block->fields.order[v]);
                if (vs && vs->kind == KV_BLOCK) collect_variant_kernels(vs->block, avail, out_picked, NULL, 1);
            } } } }
static Skl2KvBlock *deep_merge_block(Skl2Arena *a, const Skl2KvBlock *base, const Skl2KvBlock *delta) {
    Skl2KvBlock *res = ARENA_NEW(a, Skl2KvBlock);
    if (base) map_copy_vals(&base->fields, &res->fields, NULL);
    if (!delta) return res;
    for (size_t i = 0u; i < delta->fields.len; ++i) {
        const char *k = delta->fields.order[i]; Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&delta->fields, k);
        if (strcmp(k, "overrides") == 0 && v->kind == KV_BLOCK) res = deep_merge_block(a, res, v->block);
        else if (strcmp(k, "fusions") == 0 && v->kind == KV_FUSIONS) {
            Skl2KvVal *old = (Skl2KvVal *)skl2_map_get(&res->fields, "fusions"), *nv = ARENA_NEW(a, Skl2KvVal);
            size_t old_n = (old && old->kind == KV_FUSIONS) ? old->fusion_count : 0u;
            nv->kind = KV_FUSIONS; nv->fusion_count = old_n + v->fusion_count;
            nv->fusions = ARENA_ARR(a, Skl2Fusion, nv->fusion_count);
            if (old_n) memcpy(nv->fusions, old->fusions, old_n * sizeof(Skl2Fusion));
            if (v->fusion_count) memcpy(nv->fusions + old_n, v->fusions, v->fusion_count * sizeof(Skl2Fusion));
            skl2_map_set(&res->fields, "fusions", nv);
        } else if (strcmp(k, "uses") == 0 && v->kind == KV_USES) {
            Skl2Map by_ref = {0};
            Skl2KvVal *old = (Skl2KvVal *)skl2_map_get(&res->fields, "uses"), *nv = ARENA_NEW(a, Skl2KvVal);
            if (old && old->kind == KV_USES)
                for (size_t u = 0u; u < old->use_count; ++u) skl2_map_set(&by_ref, old->uses[u].ref, (void *)old->uses[u].version);
            for (size_t u = 0u; u < v->use_count; ++u) skl2_map_set(&by_ref, v->uses[u].ref, (void *)v->uses[u].version);
            nv->kind = KV_USES; nv->use_count = by_ref.len; nv->uses = ARENA_ARR(a, Skl2UseDef, by_ref.len);
            for (size_t u = 0u; u < by_ref.len; ++u)
                nv->uses[u] = (Skl2UseDef){ .ref = by_ref.order[u], .version = (const char *)skl2_map_get(&by_ref, by_ref.order[u]) };
            skl2_map_free(&by_ref); skl2_map_set(&res->fields, "uses", nv);
        } else if (v->kind == KV_BLOCK) {
            Skl2KvVal *old = (Skl2KvVal *)skl2_map_get(&res->fields, k);
            if (old && old->kind == KV_BLOCK) {
                Skl2KvVal *nv = ARENA_NEW(a, Skl2KvVal);
                nv->kind = KV_BLOCK; nv->block = deep_merge_block(a, old->block, v->block);
                skl2_map_set(&res->fields, k, nv);
            } else skl2_map_set(&res->fields, k, v);
        } else skl2_map_set(&res->fields, k, v);
    } return res; }
static uint32_t count_leaf_fields(const Skl2KvBlock *blk) {
    uint32_t total = 0u;
    if (!blk) return 0u;
    for (size_t i = 0u; i < blk->fields.len; ++i) {
        Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, blk->fields.order[i]);
        if (v->kind == KV_FUSIONS) total += (uint32_t)v->fusion_count;
        else if (v->kind == KV_USES) total += (uint32_t)v->use_count;
        else if (v->kind == KV_BLOCK) total += count_leaf_fields(v->block);
        else total += 1u;
    } return total; }
static const char *kv_str_or(const Skl2KvBlock *blk, const char *k, const char *def) {
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, k); return (v && v->kind == KV_STR) ? v->sval : def; }
static int64_t kv_int_or(const Skl2KvBlock *blk, const char *k, int64_t def) {
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, k);
    return (v && v->kind == KV_INT) ? v->ival : ((v && v->kind == KV_BOOL) ? v->bval : def); }
static int kv_bool_or(const Skl2KvBlock *blk, const char *k, int def) {
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, k);
    return (v && v->kind == KV_BOOL) ? v->bval : ((v && v->kind == KV_INT) ? (v->ival != 0) : def); }
static void map_set_meta_int(Skl2Arena *a, Skl2Map *m, const char *k, int64_t v) {
    Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal); *mv = (Skl2MetaVal){ .kind = META_INT, .ival = v }; skl2_map_set(m, k, mv);
} static void map_set_meta_str(Skl2Arena *a, Skl2Map *m, const char *k, const char *v) {
    Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal); *mv = (Skl2MetaVal){ .kind = META_STR, .sval = v }; skl2_map_set(m, k, mv);
}
static const char *select_prim_variant(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *pname, const char *ver,
                                       const Skl2Map *ctx, const char **out_ver, Skl2KvBlock **out_vspec) {
    void *obj_p = NULL;
    const char *actual_v = skl2_resolve_version(err, &unit->primitives, pname, ver, "primitive", &obj_p);
    Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
    if (out_ver) *out_ver = actual_v;
    const char *chosen = NULL; Skl2KvVal *pol_v = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
    Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
    if (pol_v && pol_v->kind == KV_POLICY && pol_v->policy) {
        validate_policy(a, err, pol_v->policy, vars, pd->file, pd->line);
        for (size_t r = 0u; r < pol_v->policy->rule_count; ++r) {
            Skl2MetaVal mv;
            if (skl2_try_eval_meta(a, pol_v->policy->rules[r].cond, ctx, &mv) && skl2_meta_truthy(&mv)) {
                chosen = pol_v->policy->rules[r].target; break; } }
        if (!chosen) chosen = pol_v->policy->default_target;
    }
    if (!chosen && vars && vars->kind == KV_BLOCK && vars->block->fields.len) chosen = vars->block->fields.order[0];
    if (out_vspec) {
        *out_vspec = NULL;
        if (chosen && vars && vars->kind == KV_BLOCK) {
            Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars->block->fields, chosen);
            if (vs && vs->kind == KV_BLOCK) *out_vspec = vs->block;
        } }
    return chosen; }
static const char *resolve_prim_use(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, Skl2ResolvedModel *rm,
                                    const Skl2Map *ctx, const char *ref, const char *ver, int only_if_missing, int include_list) {
    if (!skl2_map_has(&unit->primitives, ref)) return NULL;
    const char *pv = NULL; Skl2KvBlock *vs = NULL;
    const char *var = select_prim_variant(a, err, unit, ref, ver, ctx, &pv, &vs);
    if (!only_if_missing || !skl2_map_has(&rm->resolved_primitives, ref))
        skl2_map_set(&rm->resolved_primitives, ref, skl2_arena_sprintf(a, "%s:%s", pv, var ? var : ""));
    collect_variant_kernels(vs, NULL, NULL, &rm->compiled_kernels, include_list); return var; }
static Skl2KvBlock *resolve_model_rec(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *name, const char *ver,
                                      const char **stack, size_t depth, Skl2Vec *chain_out) {
    if (is_in_list(name, stack, depth)) skl2_fail(err, "E_CYCLE", "<input>", 1, "cyclic model inheritance involving '%s'", name);
    void *obj_p = NULL; const char *actual_v = skl2_resolve_version(err, &unit->models, name, ver, "model", &obj_p);
    Skl2ModelDef *md = (Skl2ModelDef *)obj_p; VEC_PUSHF(a, chain_out, "%s@%s", name, actual_v);
    if (md->extends) {
        const char *ns[64];
        if (depth >= 63u) skl2_fail(err, "E_CYCLE", "<input>", 1, "model inheritance too deep");
        if (depth) memcpy(ns, stack, depth * sizeof(*ns));
        ns[depth] = name;
        return deep_merge_block(a, resolve_model_rec(a, err, unit, md->extends, md->extends_version, ns, depth + 1u, chain_out), md->spec);
    } return deep_merge_block(a, NULL, md->spec); }
Skl2ModelPlan *skl2_resolve_models(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char **model_names, size_t model_count) {
    Skl2Vec targets = {0};
    if (model_names && model_count) for (size_t i = 0u; i < model_count; ++i) skl2_vec_push(&targets, (void *)model_names[i]);
    else for (size_t i = 0u; i < unit->models.len; ++i)
        if (!str_starts_with(unit->models.order[i], "Reference")) skl2_vec_push(&targets, (void *)unit->models.order[i]);
    Skl2ModelPlan *plan = ARENA_NEW(a, Skl2ModelPlan); Skl2Map kernel_reg = {0}; size_t total_slots = 0u;
    for (size_t t = 0u; t < targets.len; ++t) {
        const char *mname, *mver; split_ver_spec(a, (const char *)targets.items[t], &mname, &mver);
        Skl2ResolvedModel *rm = ARENA_NEW(a, Skl2ResolvedModel); rm->name = mname;
        rm->spec = resolve_model_rec(a, err, unit, mname, mver, NULL, 0u, &rm->inheritance); void *mobj = NULL;
        rm->version = skl2_resolve_version(err, &unit->models, mname, mver, "model", &mobj);
        rm->resolved_fields = count_leaf_fields(rm->spec);
        rm->diff_fields = count_leaf_fields(((Skl2ModelDef *)mobj)->spec);
        const char *codec = kv_str_or(rm->spec, "weight_codec", "BF16"), *act = kv_str_or(rm->spec, "act_dtype", "bf16");
        const char *norm = kv_str_or(rm->spec, "norm", "rmsnorm"), *mixer = kv_str_or(rm->spec, "mixer", "gqa"), *ffn = kv_str_or(rm->spec, "ffn", "swiglu");
        Skl2Map fused_tags = {0}, ar_ctx = {0}; Skl2KvVal *fuv = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, "fusions");
        if (fuv && fuv->kind == KV_FUSIONS) {
            for (size_t fi = 0u; fi < fuv->fusion_count; ++fi) {
                skl2_map_set(&fused_tags, fuv->fusions[fi].rhs, (void *)1); Skl2Buf fb = {0};
                for (size_t li = 0u; li < fuv->fusions[fi].lhs_count; ++li) {
                    if (li) skl2_buf_push_u8(&fb, '+');
                    skl2_buf_puts(&fb, fuv->fusions[fi].lhs[li]); }
                skl2_buf_printf(&fb, "->%s", fuv->fusions[fi].rhs);
                skl2_vec_push(&rm->fusions, skl2_arena_strdup(a, (const char *)fb.data)); skl2_buf_free(&fb); } }
        map_set_meta_int(a, &ar_ctx, "msg_bytes", kv_int_or(rm->spec, "hidden", 4096) * 2);
        map_set_meta_int(a, &ar_ctx, "ranks", kv_int_or(rm->spec, "tp_degree", 16));
        map_set_meta_str(a, &ar_ctx, "topology", kv_str_or(rm->spec, "topology", "hybrid_mode0"));
        map_set_meta_str(a, &ar_ctx, "mixer", mixer);
        map_set_meta_str(a, &ar_ctx, "head_codec", kv_str_or(rm->spec, "head_codec", "FP8_E4M3"));
        map_set_meta_int(a, &ar_ctx, "batch", 1); map_set_meta_int(a, &ar_ctx, "fuse_rope", 0); map_set_meta_int(a, &ar_ctx, "fuse_residual", 1);
        for (size_t ui = 0u; ui < unit->uses.len; ++ui) {
            Skl2UseDef *u = (Skl2UseDef *)unit->uses.items[ui];
            resolve_prim_use(a, err, unit, rm, &ar_ctx, u->ref, u->version, 0, 1); }
        Skl2KvVal *su = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, "uses");
        if (su && su->kind == KV_USES)
            for (size_t ui = 0u; ui < su->use_count; ++ui)
                resolve_prim_use(a, err, unit, rm, &ar_ctx, su->uses[ui].ref, su->uses[ui].version, 0, 1);
        const char *tp = kv_str_or(rm->spec, "tp_collective", NULL);
        if (!tp) tp = resolve_prim_use(a, err, unit, rm, &ar_ctx, "std.allreduce", "latest", 1, 0);
        if (!tp) tp = "hybrid_inline_128";
        char *codec_l = str_lower(a, codec); VEC_PUSHF(a, &rm->kernels, "linear.skinny_gemv.%s_%s", codec_l, act);
        VEC_PUSHF(a, &rm->kernels, "linear.mma_gemm.%s_%s", codec_l, act);
        VEC_PUSHF(a, &rm->kernels, skl2_map_has(&fused_tags, "fused_residual_rmsnorm")
                                       ? "norm_rope.fused_residual_%s_%s" : "norm_rope.%s_%s", norm, act);
        if (kv_bool_or(rm->spec, "rope", 1))
            VEC_PUSHF(a, &rm->kernels, "norm_rope.rope_%s_%s", kv_str_or(rm->spec, "rope_mode", "neox"), act);
        if (strcmp(mixer, "mla") == 0 || strcmp(mixer, "mla_sparse") == 0) {
            VEC_PUSHF(a, &rm->kernels, "attention.mla_%s", act);
            if (strcmp(mixer, "mla_sparse") == 0 || kv_bool_or(rm->spec, "sparse_indexer", 0))
                skl2_vec_push(&rm->kernels, (void *)"route_topk.sparse_indexer_topk");
        } else if (strcmp(mixer, "hybrid_gdn") == 0 || strcmp(mixer, "hybrid_kda") == 0) {
            VEC_PUSHF(a, &rm->kernels, "recurrent.%s_decode_%s", strchr(mixer, '_') + 1, act);
            skl2_vec_push(&rm->kernels, (void *)"recurrent.causal_conv1d_swish");
            VEC_PUSHF(a, &rm->kernels, "attention.gqa_%s", act);
        } else VEC_PUSHF(a, &rm->kernels, "attention.%s_%s", mixer, act);
        int64_t moe_e = kv_int_or(rm->spec, "moe_experts", 0);
        if (moe_e) {
            VEC_PUSHF(a, &rm->kernels, "route_topk.moe_router_e%" PRId64 "_k%" PRId64, moe_e, kv_int_or(rm->spec, "moe_topk", 8));
            VEC_PUSHF(a, &rm->kernels, "moe.grouped_linear_%s_%s", str_lower(a, kv_str_or(rm->spec, "moe_codec", codec)), act);
        }
        if (skl2_map_has(&fused_tags, "swiglu_linear") || strcmp(ffn, "swiglu") == 0) VEC_PUSHF(a, &rm->kernels, "epilogue.swiglu_%s", act);
        else if (strcmp(ffn, "situ") == 0) VEC_PUSHF(a, &rm->kernels, "epilogue.situ_%s", act);
        VEC_PUSHF(a, &rm->kernels, "head.certified_%s", str_lower(a, kv_str_or(rm->spec, "head_codec", "FP8_E4M3")));
        if (skl2_map_has(&fused_tags, "ar_rmsnorm")) VEC_PUSHF(a, &rm->kernels, "allreduce.%s_fused_%s", tp, norm);
        else VEC_PUSHF(a, &rm->kernels, "allreduce.%s", tp);
        vec_sort_dedup(&rm->kernels); vec_sort_dedup(&rm->compiled_kernels);
        for (size_t ki = 0u; ki < rm->kernels.len; ++ki) {
            const char *kn = (const char *)rm->kernels.items[ki]; Skl2Vec *ml = (Skl2Vec *)skl2_map_get(&kernel_reg, kn);
            if (!ml) { ml = ARENA_NEW(a, Skl2Vec); skl2_map_set(&kernel_reg, kn, ml); }
            skl2_vec_push(ml, (void *)mname); }
        total_slots += rm->kernels.len; skl2_map_set(&plan->models, mname, rm);
        skl2_map_free(&fused_tags); skl2_map_free(&ar_ctx); }
    skl2_vec_free(&targets); size_t un = 0u; const char **uks = map_sorted_keys(&kernel_reg, 0, &un);
    for (size_t i = 0u; i < un; ++i) {
        skl2_vec_push(&plan->unique_kernels, (void *)uks[i]); Skl2Vec *ml = (Skl2Vec *)skl2_map_get(&kernel_reg, uks[i]);
        if (ml->len > 1u) skl2_map_set(&plan->shared_kernels, uks[i], ml);
    } skl2_xfree(uks); double raw = 1.0 - ((double)plan->unique_kernels.len / (double)(total_slots ? total_slots : 1u));
    plan->dedup_ratio = floor(raw * 10000.0 + 0.5) / 10000.0; skl2_map_free(&kernel_reg); return plan; }
static void canon_expr_json(const Skl2Expr *e, Skl2Buf *out);
static void canon_stmt_json(const Skl2Stmt *st, Skl2Buf *out, int with_line);
static void canon_stmts_json(const Skl2StmtList *list, Skl2Buf *out, int with_line);
static void canon_kv_block_json(const Skl2KvBlock *blk, Skl2Buf *out);
static void canon_attrs_json(const Skl2Attr *at, Skl2Buf *out);
static void canon_params_json(const Skl2ParamDef *ps, size_t n, Skl2Buf *out);
static void canon_double_json(double v, Skl2Buf *out) {
    char buf[64]; uint64_t bits = 0u;
    if (!isfinite(v)) { memcpy(&bits, &v, sizeof(bits)); skl2_buf_printf(out, "\"0x%016" PRIx64 "\"", bits); return; }
    for (int prec = 15; prec <= 17; ++prec) { snprintf(buf, sizeof(buf), "%.*g", prec, v); if (strtod(buf, NULL) == v) break; }
    if (!strchr(buf, '.') && !strchr(buf, 'e') && !strchr(buf, 'E')) skl2_buf_printf(out, "%s.0", buf);
    else skl2_buf_puts(out, buf);
} static void json_str_list(Skl2Buf *out, const char *const *ss, size_t n) {
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < n; ++i) { if (i) skl2_buf_push_u8(out, ','); json_escape(out, ss[i]); }
    skl2_buf_push_u8(out, ']'); }
static void canon_fmt(Skl2Buf *out, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    for (; *fmt; ++fmt) {
        if (*fmt != '%') { skl2_buf_push_u8(out, (uint8_t)*fmt); continue; }
        switch (*++fmt) { case 's': json_escape(out, va_arg(ap, const char *)); break;
        case 'r': skl2_buf_puts(out, va_arg(ap, const char *)); break;
        case 'e': canon_expr_json(va_arg(ap, const Skl2Expr *), out); break;
        case 't': { const Skl2Stmt *s = va_arg(ap, const Skl2Stmt *); int wl = va_arg(ap, int); canon_stmt_json(s, out, wl); break; }
        case 'L': { const Skl2StmtList *l = va_arg(ap, const Skl2StmtList *); int wl = va_arg(ap, int); canon_stmts_json(l, out, wl); break; }
        case 'A': canon_attrs_json(va_arg(ap, const Skl2Attr *), out); break;
        case 'P': { const Skl2ParamDef *ps = va_arg(ap, const Skl2ParamDef *); size_t n = va_arg(ap, size_t); canon_params_json(ps, n, out); break; }
        case 'S': { const char *const *ss = va_arg(ap, const char *const *); size_t n = va_arg(ap, size_t); json_str_list(out, ss, n); break; }
        case 'd': canon_double_json(va_arg(ap, double), out); break; default: skl2_buf_push_u8(out, (uint8_t)*fmt); break;
        } }
    va_end(ap); }
static void canon_kv_val_json(const Skl2KvVal *v, Skl2Buf *out) {
    if (!v || v->kind == KV_NULL) { skl2_buf_puts(out, "null"); return; }
    switch (v->kind) { case KV_BOOL: skl2_buf_puts(out, v->bval ? "true" : "false"); break;
    case KV_INT: if (v->is_u64) skl2_buf_printf(out, "%" PRIu64, (uint64_t)v->ival); else skl2_buf_printf(out, "%" PRId64, v->ival); break;
    case KV_FLOAT: canon_double_json(v->fval, out); break;
    case KV_STR: json_escape(out, v->sval); break; case KV_BLOCK: canon_kv_block_json(v->block, out); break;
    case KV_LIST: case KV_CALL:
        if (v->kind == KV_CALL) skl2_buf_puts(out, "{\"args\":");
        skl2_buf_push_u8(out, '[');
        for (size_t i = 0u; i < v->count; ++i) { if (i) skl2_buf_push_u8(out, ','); canon_kv_val_json(v->items[i], out); }
        skl2_buf_push_u8(out, ']');
        if (v->kind == KV_CALL) canon_fmt(out, ",\"call\":%s}", v->sval);
        break;
    case KV_POLICY:
        skl2_buf_puts(out, "{\"default\":");
        if (v->policy->default_target) json_escape(out, v->policy->default_target); else skl2_buf_puts(out, "null");
        skl2_buf_puts(out, ",\"rules\":[");
        for (size_t i = 0u; i < v->policy->rule_count; ++i) {
            if (i) skl2_buf_push_u8(out, ',');
            canon_fmt(out, "{\"cond\":%e,\"target\":%s}", v->policy->rules[i].cond, v->policy->rules[i].target); }
        skl2_buf_puts(out, "]}"); break;
    case KV_USES:
        skl2_buf_push_u8(out, '[');
        for (size_t i = 0u; i < v->use_count; ++i) { if (i) skl2_buf_push_u8(out, ','); canon_fmt(out, "{\"ref\":%s,\"version\":%s}", v->uses[i].ref, v->uses[i].version); }
        skl2_buf_push_u8(out, ']'); break;
    case KV_FUSIONS:
        skl2_buf_push_u8(out, '[');
        for (size_t i = 0u; i < v->fusion_count; ++i) { if (i) skl2_buf_push_u8(out, ','); canon_fmt(out, "[%S,%s]", v->fusions[i].lhs, v->fusions[i].lhs_count, v->fusions[i].rhs); }
        skl2_buf_push_u8(out, ']'); break;
    default: skl2_buf_puts(out, "null"); break; } }
static void canon_kv_block_json(const Skl2KvBlock *blk, Skl2Buf *out) {
    size_t kn = 0u; const char **keys = map_sorted_keys(&blk->fields, 1, &kn); skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < kn; ++i) {
        if (i) skl2_buf_push_u8(out, ',');
        json_escape(out, keys[i]); skl2_buf_push_u8(out, ':');
        canon_kv_val_json((const Skl2KvVal *)skl2_map_get(&blk->fields, keys[i]), out); }
    skl2_buf_push_u8(out, '}'); skl2_xfree(keys); }
static void canon_expr_json(const Skl2Expr *e, Skl2Buf *out) {
    if (!e) { skl2_buf_puts(out, "null"); return; }
    switch (e->kind) { case EXPR_INT:
        if (e->is_u64) skl2_buf_printf(out, "[\"int\",%" PRIu64 "]", (uint64_t)e->ival);
        else skl2_buf_printf(out, "[\"int\",%" PRId64 "]", e->ival);
        break;
    case EXPR_FLOAT: canon_fmt(out, "[\"float\",%d]", e->fval); break;
    case EXPR_STR: case EXPR_IDENT: canon_fmt(out, "[%s,%s]", e->kind == EXPR_STR ? "str" : "ident", e->sval); break;
    case EXPR_UN: canon_fmt(out, "[\"un\",%s,%e]", e->op, e->a); break;
    case EXPR_BIN: canon_fmt(out, "[\"bin\",%s,%e,%e]", e->op, e->a, e->b); break;
    case EXPR_TERNARY: canon_fmt(out, "[\"ternary\",%e,%e,%e]", e->a, e->b, e->c); break;
    case EXPR_INDEX: canon_fmt(out, "[\"index\",%e,%e]", e->a, e->b); break;
    case EXPR_FIELD: canon_fmt(out, "[\"field\",%e,%s]", e->a, e->sval); break; case EXPR_CALL:
        canon_fmt(out, "[\"call\",%s,[", e->sval);
        for (size_t i = 0u; i < e->arg_count; ++i) { if (i) skl2_buf_push_u8(out, ','); canon_expr_json(e->args[i], out); }
        skl2_buf_puts(out, "]]"); break; } }
static void canon_stmts_json(const Skl2StmtList *list, Skl2Buf *out, int with_line) {
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < list->len; ++i) { if (i) skl2_buf_push_u8(out, ','); canon_stmt_json(list->items[i], out, with_line); }
    skl2_buf_push_u8(out, ']'); }
static void canon_stmt_json(const Skl2Stmt *st, Skl2Buf *out, int with_line) {
    const char *stg = st->storage ? st->storage : "reg"; switch (st->kind) {
    case STMT_SHARED: canon_fmt(out, "[\"shared\",%s,%s,%e", st->vtype, st->name, st->e1); break;
    case STMT_REG_ARRAY: case STMT_DECL:
        canon_fmt(out, "[%s,%s,%s,%s,%e", st->kind == STMT_DECL ? "decl" : "reg_array", stg, st->vtype, st->name, st->e1);
        break;
    case STMT_RETURN: case STMT_BREAK: skl2_buf_puts(out, st->kind == STMT_RETURN ? "[\"return\"" : "[\"break\""); break;
    case STMT_WHILE: canon_fmt(out, "[\"while\",%e,%L", st->e1, &st->body, with_line); break;
    case STMT_ASSIGN: canon_fmt(out, "[\"assign\",%s,%e,%e", st->op, st->e1, st->e2); break;
    case STMT_EXPR: canon_fmt(out, "[\"expr\",%e", st->e1); break; case STMT_IF: case STMT_IF_CONSTEXPR:
        canon_fmt(out, "[%s,%e,%L,%L", st->kind == STMT_IF ? "if" : "if_constexpr", st->e1, &st->body, with_line, &st->else_body, with_line);
        break;
    case STMT_UNROLL: canon_fmt(out, "[\"unroll\",%s,%e,%e,%L", st->name, st->e1, st->e2, &st->body, with_line); break;
    case STMT_FOR: case STMT_PIPELINE_FOR:
        canon_fmt(out, "[%s,%s,%s,%s,%e,%e,%t,%L", st->kind == STMT_FOR ? "for" : "pipeline_for",
                  stg, st->vtype, st->name, st->e1, st->e2, st->step, with_line, &st->body, with_line);
        if (st->e3) canon_fmt(out, ",%e", st->e3);
        break; }
    if (with_line) skl2_buf_printf(out, ",%d]", st->line);
    else skl2_buf_push_u8(out, ']');
} static void canon_attrs_json(const Skl2Attr *at, Skl2Buf *out) {
    skl2_buf_push_u8(out, '{'); int first = 1;
    if (at->has_cluster) { skl2_buf_printf(out, "\"cluster\":[\"%d\",\"%d\",\"%d\"]", at->cluster[0], at->cluster[1], at->cluster[2]); first = 0; }
    if (at->concept_name) { if (!first) skl2_buf_push_u8(out, ','); canon_fmt(out, "\"concept\":[%s]", at->concept_name); first = 0; }
    if (at->has_export) { skl2_buf_puts(out, first ? "\"export\":true" : ",\"export\":true"); first = 0; }
    if (at->has_pdl) skl2_buf_puts(out, first ? "\"pdl\":true" : ",\"pdl\":true");
    skl2_buf_push_u8(out, '}'); }
static void canon_params_json(const Skl2ParamDef *ps, size_t n, Skl2Buf *out) {
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < n; ++i) {
        if (i) skl2_buf_push_u8(out, ',');
        if (ps[i].is_blob)
            canon_fmt(out, "{\"blob_align\":%e,\"blob_bytes\":%e,\"cond\":%e,\"is_ptr\":false,\"name\":%s,\"type\":\"blob\"}",
                      ps[i].blob_align, ps[i].blob_bytes, ps[i].cond, ps[i].name);
        else
            canon_fmt(out, "{\"cond\":%e,\"is_ptr\":%r,\"name\":%s,\"type\":%s}",
                      ps[i].cond, ps[i].is_ptr ? "true" : "false", ps[i].name, ps[i].type); }
    skl2_buf_push_u8(out, ']'); }
static void canon_sha256_kv_block(const Skl2KvBlock *blk, char out[SKL2_SHA256_HEX_LEN]) {
    Skl2Buf b = {0}; canon_kv_block_json(blk, &b); skl2_sha256_hex(b.data ? b.data : (const uint8_t *)"", b.len, out);
    skl2_buf_free(&b); }
static void emit_sorted_kv_sha_map(const Skl2Map *m, int kind, Skl2Buf *out) {
    size_t n = 0u; const char **keys = map_sorted_keys(m, 0, &n); skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < n; ++i) {
        char hex[SKL2_SHA256_HEX_LEN]; Skl2Buf cb = {0}; const void *val = skl2_map_get(m, keys[i]);
        if (kind == 0) canon_kv_block_json((const Skl2KvBlock *)val, &cb);
        else if (kind == 1) canon_expr_json(((const Skl2ConstDef *)val)->expr, &cb);
        else if (kind == 2) {
            const Skl2MacroDef *md = (const Skl2MacroDef *)val;
            canon_fmt(&cb, "{\"attrs\":%A,\"body\":%L,\"params\":%S}", &md->attrs, &md->body, 0, md->params, md->param_count);
        } else if (kind == 3 || kind == 5) {
            const Skl2KernelDef *kd = (const Skl2KernelDef *)val;
            canon_fmt(&cb, "{\"attrs\":%A,\"block\":%e,\"body\":%L,\"params\":%P,\"regs\":%e",
                      &kd->attrs, kd->block_expr, &kd->body, 0, kd->params, kd->param_count, kd->regs_expr);
            if (kind == 3) canon_fmt(&cb, ",\"tparams\":%S", kd->tparams, kd->tparam_count);
            skl2_buf_push_u8(&cb, '}');
        } else if (kind == 4) {
            const Skl2InstDef *id = (const Skl2InstDef *)val; skl2_buf_puts(&cb, "{\"args\":[");
            for (size_t j = 0u; j < id->arg_count; ++j) { if (j) skl2_buf_push_u8(&cb, ','); canon_expr_json(id->args[j], &cb); }
            canon_fmt(&cb, "],\"template\":%s}", id->tpl_name); }
        skl2_sha256_hex(cb.data ? cb.data : (const uint8_t *)"", cb.len, hex); skl2_buf_free(&cb);
        skl2_buf_puts(out, i ? ",\n    " : "\n    ");
        json_escape(out, keys[i]); skl2_buf_puts(out, ": "); json_escape(out, hex); }
    skl2_buf_puts(out, n ? "\n  }" : "}"); skl2_xfree(keys); }
static void emit_versioned_lock_map(Skl2Arena *a, Skl2Err *err, const Skl2Map *tbl, const char *kind, int is_model, Skl2Buf *out) {
    size_t n = 0u; const char **ks = map_sorted_keys(tbl, 0, &n); skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < n; ++i) {
        void *obj = NULL; const char *v = skl2_resolve_version(err, tbl, ks[i], "latest", kind, &obj);
        char hex[SKL2_SHA256_HEX_LEN];
        canon_sha256_kv_block(is_model ? ((Skl2ModelDef *)obj)->spec : ((Skl2PrimDef *)obj)->spec, hex);
        skl2_buf_puts(out, i ? ",\n    " : "\n    "); json_escape(out, ks[i]); skl2_buf_puts(out, ": {");
        if (is_model) {
            Skl2ModelDef *md = (Skl2ModelDef *)obj; skl2_buf_puts(out, "\n      \"extends\": ");
            if (md->extends) json_escape(out, skl2_arena_sprintf(a, "%s@%s", md->extends, md->extends_version));
            else skl2_buf_puts(out, "null");
            skl2_buf_push_u8(out, ','); }
        skl2_buf_puts(out, "\n      \"sha256\": "); json_escape(out, hex);
        skl2_buf_puts(out, ",\n      \"version\": "); json_escape(out, v);
        Skl2Map *vers = (Skl2Map *)skl2_map_get(tbl, ks[i]);
        if (vers && vers->len > 1u) {
            size_t vn = 0u; const char **vks = map_sorted_keys(vers, 0, &vn);
            skl2_buf_puts(out, ",\n      \"versions\": {");
            for (size_t j = 0u; j < vn; ++j) {
                void *vo = skl2_map_get(vers, vks[j]); char vhex[SKL2_SHA256_HEX_LEN];
                canon_sha256_kv_block(is_model ? ((Skl2ModelDef *)vo)->spec : ((Skl2PrimDef *)vo)->spec, vhex);
                skl2_buf_puts(out, j ? ", " : " ");
                json_escape(out, vks[j]); skl2_buf_puts(out, ": "); json_escape(out, vhex); }
            skl2_buf_puts(out, " }"); skl2_xfree(vks); }
        skl2_buf_puts(out, "\n    }"); }
    skl2_buf_puts(out, n ? "\n  }" : "}"); skl2_xfree(ks); }
void skl2_build_lockfile_json(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char **model_names, size_t model_count, Skl2Buf *out_json) {
    Skl2ModelPlan *plan = unit->models.len ? skl2_resolve_models(a, err, unit, model_names, model_count) : NULL;
    skl2_buf_puts(out_json, "{\n  \"codecs\": "); emit_sorted_kv_sha_map(&unit->codecs, 0, out_json);
    skl2_buf_printf(out_json, ",\n  \"compiler\": \"%s\",\n  \"consts\": ", kCompilerVersion); emit_sorted_kv_sha_map(&unit->consts, 1, out_json);
    skl2_buf_puts(out_json, ",\n  \"epilogues\": "); emit_sorted_kv_sha_map(&unit->epilogues, 0, out_json);
    Skl2Map imap = {0}, kmap = {0};
    for (size_t i = 0u; i < unit->instantiations.len; ++i) skl2_map_set(&imap, ((Skl2InstDef *)unit->instantiations.items[i])->name, unit->instantiations.items[i]);
    for (size_t i = 0u; i < unit->kernels.len; ++i) skl2_map_set(&kmap, ((Skl2KernelDef *)unit->kernels.items[i])->name, unit->kernels.items[i]);
    skl2_buf_puts(out_json, ",\n  \"instantiations\": "); emit_sorted_kv_sha_map(&imap, 4, out_json);
    skl2_buf_puts(out_json, ",\n  \"kernels\": "); emit_sorted_kv_sha_map(&kmap, 5, out_json);
    skl2_map_free(&imap); skl2_map_free(&kmap);
    skl2_buf_puts(out_json, ",\n  \"macros\": "); emit_sorted_kv_sha_map(&unit->macros, 2, out_json);
    skl2_buf_puts(out_json, ",\n  \"models\": "); emit_versioned_lock_map(a, err, &unit->models, "model", 1, out_json);
    skl2_buf_puts(out_json, ",\n  \"primitives\": "); emit_versioned_lock_map(a, err, &unit->primitives, "primitive", 0, out_json);
    if (plan) {
        size_t rn = 0u; const char **rmk = map_sorted_keys(&plan->models, 0, &rn);
        skl2_buf_puts(out_json, ",\n  \"resolved_models\": {");
        for (size_t i = 0u; i < rn; ++i) {
            Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, rmk[i]);
            skl2_buf_puts(out_json, i ? ",\n    " : "\n    "); json_escape(out_json, rmk[i]);
            skl2_buf_puts(out_json, ": {\n      \"inheritance\": "); json_str_vec_pretty(out_json, &rm->inheritance, 6);
            skl2_buf_puts(out_json, ",\n      \"kernels\": "); json_str_vec_pretty(out_json, &rm->kernels, 6);
            skl2_buf_puts(out_json, ",\n      \"resolved_primitives\": "); json_str_map_pretty(out_json, &rm->resolved_primitives, 6);
            skl2_buf_puts(out_json, "\n    }"); }
        skl2_buf_puts(out_json, rn ? "\n  }" : "}"); skl2_xfree(rmk); }
    skl2_buf_puts(out_json, ",\n  \"schema\": \"skl2.lock.v1\",\n  \"templates\": ");
    emit_sorted_kv_sha_map(&unit->templates, 3, out_json); skl2_buf_puts(out_json, "\n}\n"); }
static void strip_json_ws(const char *src, Skl2Buf *out) {
    int in_str = 0;
    for (const char *p = src; *p; ++p) {
        if (in_str) {
            skl2_buf_push_u8(out, (uint8_t)*p);
            if (*p == '\\' && p[1]) skl2_buf_push_u8(out, (uint8_t)*++p);
            else if (*p == '"') in_str = 0;
        } else if (*p == '"') { in_str = 1; skl2_buf_push_u8(out, (uint8_t)*p); }
        else if (!isspace((unsigned char)*p)) skl2_buf_push_u8(out, (uint8_t)*p);
    } }
void skl2_verify_lockfile(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *lock_json_text) {
    Skl2Buf cur = {0}, c_norm = {0}, e_norm = {0}; skl2_build_lockfile_json(a, err, unit, NULL, 0u, &cur);
    strip_json_ws((const char *)cur.data, &c_norm); strip_json_ws(lock_json_text, &e_norm);
    int same = c_norm.len == e_norm.len && (!c_norm.len || memcmp(c_norm.data, e_norm.data, c_norm.len) == 0);
    skl2_buf_free(&cur); skl2_buf_free(&c_norm); skl2_buf_free(&e_norm);
    if (!same) skl2_fail(err, "E_LOCK_MISMATCH", "<lockfile>", 1, "lockfile does not match current source unit");
} void skl2_emit_model_plan_json(Skl2Arena *a, const Skl2ModelPlan *plan, Skl2Buf *out_json) {
    (void)a; size_t mn = 0u; const char **mk = map_sorted_keys(&plan->models, 0, &mn);
    skl2_buf_printf(out_json, "{\n  \"dedup_ratio\": %.4g,\n  \"models\": {", plan->dedup_ratio);
    for (size_t i = 0u; i < mn; ++i) {
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, mk[i]);
        skl2_buf_puts(out_json, i ? ",\n    " : "\n    "); json_escape(out_json, mk[i]);
        skl2_buf_puts(out_json, ": {\n      \"compiled_kernels\": "); json_str_vec_pretty(out_json, &rm->compiled_kernels, 6);
        skl2_buf_printf(out_json, ",\n      \"diff_fields\": %u,\n      \"fusions\": ", rm->diff_fields); json_str_vec_pretty(out_json, &rm->fusions, 6);
        skl2_buf_puts(out_json, ",\n      \"inheritance\": "); json_str_vec_pretty(out_json, &rm->inheritance, 6);
        skl2_buf_puts(out_json, ",\n      \"kernels\": "); json_str_vec_pretty(out_json, &rm->kernels, 6);
        skl2_buf_printf(out_json, ",\n      \"resolved_fields\": %u,\n      \"resolved_primitives\": ", rm->resolved_fields);
        json_str_map_pretty(out_json, &rm->resolved_primitives, 6);
        skl2_buf_puts(out_json, ",\n      \"version\": "); json_escape(out_json, rm->version);
        skl2_buf_puts(out_json, "\n    }"); }
    skl2_xfree(mk); skl2_buf_puts(out_json, mn ? "\n  },\n  \"shared_kernels\": {" : "},\n  \"shared_kernels\": {");
    for (size_t i = 0u; i < plan->shared_kernels.len; ++i) {
        const char *kn = plan->shared_kernels.order[i]; skl2_buf_puts(out_json, i ? ",\n    " : "\n    ");
        json_escape(out_json, kn); skl2_buf_puts(out_json, ": ");
        json_str_vec_pretty(out_json, (const Skl2Vec *)skl2_map_get(&plan->shared_kernels, kn), 4); }
    skl2_buf_puts(out_json, plan->shared_kernels.len ? "\n  },\n  \"unique_kernels\": " : "},\n  \"unique_kernels\": ");
    json_str_vec_pretty(out_json, &plan->unique_kernels, 2); skl2_buf_puts(out_json, "\n}\n"); }
static void collect_pinned_prims(Skl2Arena *a, const Skl2ModelPlan *plan, Skl2Map *pinned) {
    if (!plan || plan->models.len != 1u) return;
    Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, plan->models.order[0]);
    for (size_t i = 0u; i < rm->resolved_primitives.len; ++i) {
        const char *pn = rm->resolved_primitives.order[i], *pv = (const char *)skl2_map_get(&rm->resolved_primitives, pn), *col = strchr(pv, ':');
        skl2_map_set(pinned, pn, col ? skl2_arena_strndup(a, pv, (size_t)(col - pv)) : (void *)pv); } }
static const char *resolve_pinned_prim(Skl2Err *err, const Skl2Unit *unit, const Skl2Map *pinned,
                                       const char *pn, const char *def_ver, void **out_obj) {
    const char *pver = skl2_map_has(pinned, pn) ? (const char *)skl2_map_get(pinned, pn) : def_ver;
    return skl2_resolve_version(err, &unit->primitives, pn, pver, "primitive", out_obj); }
static void emit_kv_defines(Skl2Arena *a, Skl2Err *err, Skl2Buf *out, const Skl2KvBlock *blk, const char *pfx, int skip_priv, int is_policy) {
    size_t fn = 0u; const char **fks = map_sorted_keys(&blk->fields, skip_priv, &fn); Skl2Map seen = {0};
    for (size_t i = 0u; i < fn; ++i) {
        Skl2KvVal *fv = (Skl2KvVal *)skl2_map_get(&blk->fields, fks[i]);
        if (fv->kind != KV_BOOL && fv->kind != KV_INT && (is_policy || fv->kind != KV_FLOAT)) continue;
        char fk_u[128]; skl2_cid_upper(fks[i], fk_u, sizeof(fk_u));
        if (skl2_map_has(&seen, fk_u)) skl2_fail(err, "E_DUP_DEF", blk->file ? blk->file : "<header>", blk->line, "C define collision on SKL2_%s_%s ('%s')", pfx, fk_u, fks[i]);
        skl2_map_set(&seen, skl2_arena_strdup(a, fk_u), (void *)1);
        if (fv->kind == KV_BOOL) skl2_buf_printf(out, "#define SKL2_%s_%s %du\n", pfx, fk_u, fv->bval ? 1 : 0);
        else if (fv->kind == KV_INT) {
            if (fv->is_u64) skl2_buf_printf(out, "#define SKL2_%s_%s %" PRIu64 "ull\n", pfx, fk_u, (uint64_t)fv->ival);
            else if (fv->ival == INT64_MIN) skl2_buf_printf(out, "#define SKL2_%s_%s (-9223372036854775807ll - 1ll)\n", pfx, fk_u);
            else if (fv->ival < 0) skl2_buf_printf(out, "#define SKL2_%s_%s %" PRId64 "%s\n", pfx, fk_u, fv->ival, fv->ival < INT32_MIN ? "ll" : "");
            else skl2_buf_printf(out, "#define SKL2_%s_%s %" PRId64 "%s\n", pfx, fk_u, fv->ival, (fv->ival > 0xFFFFFFFFll || (is_policy && strstr(fks[i], "bytes"))) ? "ull" : "u");
        } else {
            if (!isfinite(fv->fval) || fabs(fv->fval) > (double)FLT_MAX) skl2_fail(err, "E_CONST", blk->file ? blk->file : "<header>", blk->line, "non-finite or overflowing float define '%s'", fks[i]);
            skl2_buf_printf(out, "#define SKL2_%s_%s %.9gf\n", pfx, fk_u, fv->fval); }
    } skl2_map_free(&seen); skl2_xfree(fks); }
static void emit_policy_c99(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const Skl2ModelPlan *plan,
                            const Skl2Map *img_cids, const char *version, const char **prims, size_t prim_count, Skl2Buf *out) {
    if (!unit || !unit->primitives.len) return;
    Skl2Map pinned = {0}, seen_con = {0}, tag_src = {0}; collect_pinned_prims(a, plan, &pinned); size_t pn_cnt = prim_count;
    const char **plist = (prims && prim_count) ? prims : map_sorted_keys(&unit->primitives, 0, &pn_cnt);
    Skl2Vec tags = {0}; Skl2Buf body = {0}; skl2_vec_push(&tags, (void *)"SKL2_TAG_NONE");
    for (size_t i = 0u; i < pn_cnt; ++i) {
        const char *pn = plist[i]; void *obj_p = NULL; resolve_pinned_prim(err, unit, &pinned, pn, version, &obj_p);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
        Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
        Skl2KvVal *polv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
        if (!vars || vars->kind != KV_BLOCK || !vars->block->fields.len || !polv || polv->kind != KV_POLICY || !polv->policy) continue;
        validate_policy(a, err, polv->policy, vars, pd->file, pd->line);
        const char *dot = strrchr(pn, '.'), *con_raw = kv_str_or(pd->spec, "concept", dot ? dot + 1 : pn);
        char con[128], con_u[128]; skl2_cid(con_raw, con, sizeof(con)); skl2_cid_upper(con_raw, con_u, sizeof(con_u));
        if (skl2_map_has(&seen_con, con_u)) skl2_fail(err, "E_DUP_DEF", pd->file, pd->line, "C policy concept collision on '%s'", con_u);
        skl2_map_set(&seen_con, skl2_arena_strdup(a, con_u), (void *)1);
        Skl2Map vmap = {0}, seen_var = {0}; skl2_buf_printf(&body, "typedef enum Skl2Variant_%s { ", con);
        for (size_t v = 0u; v < vars->block->fields.len; ++v) {
            const char *vn = vars->block->fields.order[v]; char vn_u[128]; skl2_cid_upper(vn, vn_u, sizeof(vn_u));
            if (skl2_map_has(&seen_var, vn_u)) skl2_fail(err, "E_DUP_DEF", pd->file, pd->line, "C variant collision on '%s' ('%s')", vn_u, vn);
            skl2_map_set(&seen_var, skl2_arena_strdup(a, vn_u), (void *)1);
            char *en = skl2_arena_sprintf(a, "SKL2_VAR_%s_%s", con_u, vn_u); skl2_map_set(&vmap, vn, en);
            skl2_buf_printf(&body, "%s%s = %zu", v ? ", " : "", en, v); }
        skl2_map_free(&seen_var);
        skl2_buf_printf(&body, " } Skl2Variant_%s;\n", con); Skl2Vec params = {0}, rule_c = {0};
        for (size_t r = 0u; r < polv->policy->rule_count; ++r)
            skl2_vec_push(&rule_c, policy_c_expr(a, err, polv->policy->rules[r].cond, &params, &tags, &tag_src, pd->file, pd->line));
        skl2_buf_printf(&body, "SKL2_INLINE Skl2Variant_%s Skl2Select_%s(", con, con);
        if (!params.len) skl2_buf_puts(&body, "void");
        else for (size_t p = 0u; p < params.len; ++p) skl2_buf_printf(&body, "%sint64_t %s", p ? ", " : "", (const char *)params.items[p]);
        skl2_buf_puts(&body, ") { ");
        for (size_t r = 0u; r < rule_c.len; ++r) {
            const char *cs = (const char *)rule_c.items[r], *ts = (const char *)skl2_map_get(&vmap, polv->policy->rules[r].target);
            skl2_buf_printf(&body, cs[0] == '(' ? "if %s return %s; " : "if (%s) return %s; ", cs, ts);
        } const char *dflt = polv->policy->default_target ? polv->policy->default_target : vars->block->fields.order[0];
        skl2_buf_printf(&body, "return %s; }\n", (const char *)skl2_map_get(&vmap, dflt));
        if (img_cids && img_cids->len) {
            Skl2Buf kcases = {0};
            for (size_t v = 0u; v < vars->block->fields.len; ++v) {
                const char *vn = vars->block->fields.order[v];
                Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars->block->fields, vn);
                if (!vs || vs->kind != KV_BLOCK) continue;
                char kcid[256]; skl2_cid(kv_str_or(vs->block, "kernel", ""), kcid, sizeof(kcid));
                if (skl2_map_has(img_cids, kcid))
                    skl2_buf_printf(&kcases, "case %s: return SKL2_ORD_%s; ", (const char *)skl2_map_get(&vmap, vn), kcid);
            }
            if (kcases.len)
                skl2_buf_printf(&body, "SKL2_INLINE Skl2KernelOrdinal Skl2Ordinal_%s(Skl2Variant_%s v) { switch (v) { %sdefault: return SKL2_ORD_COUNT; } }\n",
                                con, con, (const char *)kcases.data);
            skl2_buf_free(&kcases); }
        skl2_vec_free(&params); skl2_vec_free(&rule_c); skl2_map_free(&vmap); }
    skl2_buf_puts(out, "#ifndef SKL2_POLICY_TAG_T\n#define SKL2_POLICY_TAG_T\ntypedef int64_t Skl2PolicyTag;\n#endif\n");
    int64_t *tvals = ARENA_ARR(a, int64_t, tags.len ? tags.len : 1u);
    for (size_t i = 0u; i < tags.len; ++i) {
        const char *tn = (const char *)tags.items[i]; int64_t tv = policy_tag_val(tn); tvals[i] = tv;
        for (size_t j = 0u; j < i; ++j)
            if (tvals[j] == tv) skl2_fail(err, "E_DUP_DEF", "policy", 0, "C policy tag hash collision between %s and %s", (const char *)tags.items[j], tn);
        skl2_buf_printf(out, "#define %s %" PRId64 "ll\n", tn, tv); }
    if (body.len) skl2_buf_push(out, body.data, body.len);
    skl2_buf_free(&body); skl2_vec_free(&tags); skl2_map_free(&seen_con); skl2_map_free(&tag_src);
    if (!prims || !prim_count) skl2_xfree((void *)plist);
    skl2_map_free(&pinned); }
void skl2_emit_policy_header(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *prim_name,
                             const char *version, const Skl2ModelPlan *plan, const char *fallback_include, Skl2Buf *out) {
    size_t pcount = 1u; const char **prims = prim_name ? &prim_name : map_sorted_keys(&unit->primitives, 0, &pcount);
    Skl2Map pinned = {0}; collect_pinned_prims(a, plan, &pinned); int all_latest = 1;
    for (size_t i = 0u; i < pcount; ++i) {
        const char *v1 = resolve_pinned_prim(err, unit, &pinned, prims[i], version, NULL);
        const char *vl = skl2_resolve_version(err, &unit->primitives, prims[i], "latest", "primitive", NULL);
        if (strcmp(v1, vl) != 0) all_latest = 0;
    }
    if (fallback_include && all_latest) {
        skl2_buf_printf(out, "#include \"%s\"\n", fallback_include);
    } else {
        char guard[128]; skl2_cid_upper(pcount == 1u ? prims[0] : "ALL", guard, sizeof(guard)); skl2_buf_printf(out,
            "#ifndef SKL2_POLICY_%s_H\n#define SKL2_POLICY_%s_H\n#include <stdint.h>\n"
            "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
            "#ifndef SKL2_INLINE\n#if defined(__GNUC__) || defined(__clang__)\n"
            "#define SKL2_INLINE static inline __attribute__((unused))\n#else\n"
            "#define SKL2_INLINE static inline\n#endif\n#endif\n", guard, guard);
        Skl2Map seen_hdr_con = {0};
        for (size_t i = 0u; i < pcount; ++i) {
            const char *pn = prims[i], *dot = strrchr(pn, '.'); void *obj_p = NULL;
            const char *ver = resolve_pinned_prim(err, unit, &pinned, pn, version, &obj_p);
            Skl2PrimDef *pd = (Skl2PrimDef *)obj_p; char con_u[128], hex[SKL2_SHA256_HEX_LEN];
            skl2_cid_upper(kv_str_or(pd->spec, "concept", dot ? dot + 1 : pn), con_u, sizeof(con_u));
            if (skl2_map_has(&seen_hdr_con, con_u)) skl2_fail(err, "E_DUP_DEF", pd->file, pd->line, "C policy concept collision on '%s'", con_u);
            skl2_map_set(&seen_hdr_con, skl2_arena_strdup(a, con_u), (void *)1);
            canon_sha256_kv_block(pd->spec, hex); hex[16] = '\0';
            skl2_buf_printf(out, "#define SKL2_%s_VERSION \"%s\"\n#define SKL2_%s_SHA256 \"%s\"\n", con_u, ver, con_u, hex);
            Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
            if (vars && vars->kind == KV_BLOCK && vars->block->fields.len) {
                Skl2KvVal *v0 = (Skl2KvVal *)skl2_map_get(&vars->block->fields, vars->block->fields.order[0]);
                if (v0 && v0->kind == KV_BLOCK) emit_kv_defines(a, err, out, v0->block, con_u, 1, 1);
            } }
        skl2_map_free(&seen_hdr_con);
        emit_policy_c99(a, err, unit, plan, NULL, version, prims, pcount, out);
        skl2_buf_puts(out, "#ifdef __cplusplus\n}\n#endif\n#endif\n"); }
    if (!prim_name) skl2_xfree((void *)prims);
    skl2_map_free(&pinned); }
typedef struct { const char *kind, *ctype, *arg_pfx, *arg_sfx; } ParamTypeInfo;
static const ParamTypeInfo kParamTypes[] = {
    { "ptr", "SparkDeviceAddress", "SparkGpuArgP(p_", ")" }, { "u64", "uint64_t", "SparkGpuArgU64(p_", ")" },
    { "u32", "uint32_t", "SparkGpuArgU32(p_", ")" }, { "i32", "int32_t", "SparkGpuArgU32((uint32_t)p_", ")" },
    { "f32", "float", "SparkGpuArgF32(p_", ")" }, { "u16", "uint16_t", "SparkGpuArgBuf(&p_", ", 2u, 2u)" },
    { "u8", "uint8_t", "SparkGpuArgU8(p_", ")" }
}; static const ParamTypeInfo *find_param_type(const char *pk) {
    for (size_t i = 0u; i < ARRAY_LEN(kParamTypes); ++i) if (strcmp(pk, kParamTypes[i].kind) == 0) return &kParamTypes[i];
    return NULL; }
static const char *c99_param_type(const char *pk) { const ParamTypeInfo *pt = find_param_type(pk); return pt ? pt->ctype : "const void *"; }
static void check_unique_cids(Skl2Arena *a, Skl2Err *err, Skl2KernelImage *const *images, size_t count, char **out_cids, Skl2Map *out_map) {
    for (size_t i = 0u; i < count; ++i) {
        char tmp[256]; skl2_cid(images[i]->name, tmp, sizeof(tmp));
        if (skl2_map_has(out_map, tmp)) skl2_fail(err, "E_DUP_DEF", "<header>", 1, "C identifier collision on kernel '%s' ('%s')", images[i]->name, tmp);
        char *dup = skl2_arena_strdup(a, tmp); skl2_map_set(out_map, dup, (void *)1); if (out_cids) out_cids[i] = dup; } }
static void emit_name_array(Skl2Buf *out, const char *attr_pfx, const char *arr_name, Skl2KernelImage *const *images, size_t count) {
    skl2_buf_printf(out, "static const char *const %s%s[%zu] = { ", attr_pfx, arr_name, count ? count : 1u);
    for (size_t i = 0u; i < count; ++i) skl2_buf_printf(out, "%s\"%s\"", i ? ", " : "", images[i]->name);
    skl2_buf_puts(out, " };\n"); }
void skl2_emit_c_header(Skl2Arena *a, Skl2Err *err, Skl2KernelImage *const *images, size_t count,
                        const Skl2ModelPlan *plan, const char *arch, const Skl2Unit *unit, Skl2Buf *out) {
    char guard[128] = "LAUNCH"; Skl2Buf mdefs = {0};
    if (plan && plan->models.len == 1u) {
        const char *mn = plan->models.order[0]; skl2_cid_upper(mn, guard, sizeof(guard));
        emit_kv_defines(a, err, &mdefs, ((Skl2ResolvedModel *)skl2_map_get(&plan->models, mn))->spec, guard, 0, 0); }
    Skl2Map img_cids = {0}; char **cids = ARENA_ARR(a, char *, count ? count : 1u);
    check_unique_cids(a, err, images, count, cids, &img_cids);
    skl2_buf_printf(out, "#ifndef SKL2_%s_H\n#define SKL2_%s_H\n#include <stdint.h>\n#include <string.h>\n#include \"sparkpipe/spark_device.h\"\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n#if defined(__GNUC__) || defined(__clang__)\n#define SKL2_INLINE static inline __attribute__((unused))\n#else\n#define SKL2_INLINE static inline\n#endif\n#define SKL2_%s_ARCH \"%s\"\n", guard, guard, guard, arch);
    if (mdefs.len) skl2_buf_push(out, mdefs.data, mdefs.len);
    skl2_buf_free(&mdefs); skl2_buf_puts(out, "typedef enum Skl2KernelOrdinal { ");
    for (size_t i = 0u; i < count; ++i) skl2_buf_printf(out, "SKL2_ORD_%s = %zu, ", cids[i], i);
    skl2_buf_printf(out, "SKL2_ORD_COUNT = %zu } Skl2KernelOrdinal;\n"
                         "typedef struct Skl2Module { SparkDeviceLibrary *library; SparkDeviceKernel *kernels[%zu]; } Skl2Module;\n",
                    count, count ? count : 1u);
    emit_name_array(out, "", "kSkl2KernelNames", images, count);
    emit_policy_c99(a, err, unit, plan, &img_cids, "latest", NULL, 0u, out); skl2_map_free(&img_cids);
    Skl2Buf layout_cases = {0}, launch_fns = {0};
    for (size_t i = 0u; i < count; ++i) {
        const Skl2KernelImage *k = images[i]; const char *cid = cids[i];
        skl2_buf_printf(out, "static const SparkDeviceParameter kSkl2Layout_%s[%zu] = { ", cid, k->param_count ? k->param_count : 1u);
        if (!k->param_count) skl2_buf_puts(out, "{ 0u, 0u, 1u }");
        else for (size_t p = 0u; p < k->param_count; ++p)
            skl2_buf_printf(out, "%s{ %uu, %uu, %uu }", p ? ", " : "", k->params[p].offset, k->params[p].bytes, k->params[p].align);
        skl2_buf_printf(out, " };\n#define SKL2_PARAM_BYTES_%s %uu\n#define SKL2_BLOCK_THREADS_%s %uu\n#define SKL2_STATIC_SMEM_%s %uu\n",
                        cid, k->param_bytes, cid, k->max_threads, cid, k->smem_bytes);
        skl2_buf_printf(&layout_cases, "\tcase SKL2_ORD_%s: *count = %zuu; *bytes = %uu; return kSkl2Layout_%s;\n",
                        cid, k->param_count, k->param_bytes, cid);
        skl2_buf_printf(&launch_fns, "SKL2_INLINE SparkStatus Skl2Launch_%s(SparkDeviceQueue *queue, const Skl2Module *mod, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t shared_bytes, uint32_t dependent", cid);
        Skl2Buf copies = {0};
        for (size_t p = 0u; p < k->param_count; ++p) {
            char pnm[128]; skl2_cid(k->params[p].name, pnm, sizeof(pnm));
            const char *ct = c99_param_type(k->params[p].kind);
            skl2_buf_printf(&launch_fns, ct[strlen(ct) - 1u] == '*' ? ", %sp_%s_%zu" : ", %s p_%s_%zu", ct, pnm, p);
            skl2_buf_printf(&copies, "\tmemcpy(buf + %uu, %sp_%s_%zu, %uu);\n",
                            k->params[p].offset, find_param_type(k->params[p].kind) == NULL ? "" : "&", pnm, p, k->params[p].bytes);
        }
        skl2_buf_printf(&launch_fns, ") {\n\tuint8_t buf[%u]; SparkDeviceLaunch launch; memset(buf, 0, sizeof(buf));\n", k->param_bytes ? k->param_bytes : 1u);
        if (copies.len) skl2_buf_push(&launch_fns, copies.data, copies.len);
        skl2_buf_free(&copies); skl2_buf_printf(&launch_fns,
            "\tmemset(&launch, 0, sizeof(launch)); launch.groups.x = gx; launch.groups.y = gy; launch.groups.z = gz;\n"
            "\tlaunch.threads.x = SKL2_BLOCK_THREADS_%s; launch.threads.y = 1u; launch.threads.z = 1u;\n"
            "\tlaunch.shared_bytes = shared_bytes; launch.constant_bytes = %uu; launch.constants = %s; launch.dependent = dependent;\n"
            "\treturn SparkDeviceKernelLaunch(queue, mod->kernels[SKL2_ORD_%s], &launch); }\n",
            cid, k->param_bytes, k->param_bytes ? "buf" : "0", cid); }
    skl2_buf_puts(out,
        "SKL2_INLINE void Skl2ModuleUnload(Skl2Module *mod) { uint32_t i; if (mod == 0) return; for (i = 0u; i < (uint32_t)SKL2_ORD_COUNT; ++i) { if (mod->kernels[i] != 0) SparkDeviceKernelDestroy(mod->kernels[i]); mod->kernels[i] = 0; } if (mod->library != 0) SparkDeviceLibraryUnload(mod->library); mod->library = 0; }\n"
        "SKL2_INLINE SparkStatus Skl2ModuleLoad(Skl2Module *mod, const char *cubin_path, const char *owner) { SparkStatus st; uint32_t i; if (mod == 0 || cubin_path == 0) return SPARK_STATUS_INVALID_ARGUMENT; memset(mod, 0, sizeof(*mod)); st = SparkDeviceLibraryLoad(&mod->library, cubin_path, owner); if (st != SPARK_STATUS_OK) return st; for (i = 0u; i < (uint32_t)SKL2_ORD_COUNT; ++i) { st = SparkDeviceKernelCreate(&mod->kernels[i], mod->library, kSkl2KernelNames[i]); if (st != SPARK_STATUS_OK) { Skl2ModuleUnload(mod); return st; } } return SPARK_STATUS_OK; }\n"
        "SKL2_INLINE const SparkDeviceParameter *Skl2KernelLayout(Skl2KernelOrdinal ord, uint32_t *count, uint32_t *bytes) { switch (ord) {\n");
    if (layout_cases.len) skl2_buf_push(out, layout_cases.data, layout_cases.len);
    skl2_buf_puts(out, "\tdefault: *count = 0u; *bytes = 0u; return 0; } }\n");
    if (launch_fns.len) skl2_buf_push(out, launch_fns.data, launch_fns.len);
    skl2_buf_puts(out, "#ifdef __cplusplus\n}\n#endif\n#endif\n");
    skl2_buf_free(&layout_cases); skl2_buf_free(&launch_fns); }
static void emit_hex_decl(Skl2Buf *out, const char *u, const char *prefix, const char *suffix, const uint8_t *data, size_t len, int add_nul) {
    size_t total = len + (size_t)add_nul;
    skl2_buf_printf(out, "static const uint8_t %sk%s%s[%zu] = {\n", u, prefix, suffix, total);
    for (size_t i = 0u; i < total; i += 24u) {
        skl2_buf_push_u8(out, '\t'); size_t lim = i + 24u < total ? i + 24u : total;
        for (size_t j = i; j < lim; ++j) skl2_buf_printf(out, "%s0x%02x", j > i ? "," : "", j < len ? data[j] : 0u);
        skl2_buf_puts(out, ",\n"); }
    skl2_buf_puts(out, "};\n"); }
static void emit_abi_check_fn(Skl2Buf *out, const char *prefix, Skl2KernelImage *const *images, size_t count) {
    skl2_buf_printf(out, "#ifndef SPARK_GPU_AI\n#define SPARK_GPU_AI static inline\n#endif\nSPARK_GPU_AI void %sCheckArgs(uint32_t id, const SparkGpuArg *a, uint32_t n) {\n#ifdef SPARK_GPU_ABI_ACTIVE\n(void)a; if (!__builtin_constant_p(id)) return;\nswitch (id) {\n", prefix);
    for (size_t i = 0u; i < count; ++i) {
        const Skl2KernelImage *k = images[i]; skl2_buf_printf(out, "case %zuu: if (__builtin_constant_p(n)) { if (n != %zuu) SparkGpuAbiCountFail();", i, k->param_count);
        if (k->param_count) {
            skl2_buf_puts(out, " else { "); uint32_t prev = 0u;
            for (size_t p = 0u; p < k->param_count; ++p) { skl2_buf_printf(out, "SPARK_GPU_ABI_P(a, %zu, %uu, %uu, %uu); ", p, prev, k->params[p].bytes, k->params[p].offset); prev = k->params[p].offset + k->params[p].bytes; }
            skl2_buf_puts(out, "}"); }
        skl2_buf_puts(out, " } break;\n"); }
    skl2_buf_puts(out, "default: SparkGpuAbiIdFail(); break; }\n#else\n(void)id; (void)a; (void)n;\n#endif\n}\n"); }
void skl2_emit_embedded_c_header(Skl2Arena *a, Skl2Err *err, Skl2KernelImage *const *images, size_t count, const uint8_t *cubin, size_t cubin_len,
                                 const char *manifest, size_t manifest_len, const char *prefix, const char *arch, Skl2Buf *out) {
    const char *canon_arch = arch ? arch : "sm_121a"; (void)sklc_arch_info(arch, NULL, &canon_arch, NULL);
    char up[128], names_id[160]; skl2_cid_upper(prefix, up, sizeof(up));
    snprintf(names_id, sizeof(names_id), "k%sNames", prefix); const char *u = "SKL2_UNUSED ";
    Skl2Map seen_cid = {0}; char **cids = ARENA_ARR(a, char *, count ? count : 1u);
    check_unique_cids(a, err, images, count, cids, &seen_cid); skl2_map_free(&seen_cid);
    skl2_buf_printf(out, "#ifndef %s_EMBEDDED_H\n#define %s_EMBEDDED_H\n#include <stddef.h>\n#include <stdint.h>\n"
        "#ifndef SKL2_UNUSED\n#if defined(__GNUC__) || defined(__clang__)\n#define SKL2_UNUSED __attribute__((unused))\n#else\n#define SKL2_UNUSED\n#endif\n#endif\nenum %sId { ", up, up, prefix);
    for (size_t i = 0u; i < count; ++i) skl2_buf_printf(out, "%s_%s = %zu, ", up, cids[i], i);
    skl2_buf_printf(out, "%s_COUNT = %zu };\n", up, count); emit_name_array(out, u, names_id, images, count);
    emit_hex_decl(out, u, prefix, "Cubin", cubin, cubin_len, 0);
    emit_hex_decl(out, u, prefix, "Manifest", (const uint8_t *)manifest, manifest_len, 1);
    skl2_buf_puts(out, "#ifdef SPARKPIPE_SPARK_GPU_H\n"); emit_abi_check_fn(out, prefix, images, count); skl2_buf_printf(out,
        "#ifdef SPARKPIPE_DEVICE_NVRM\nstruct SparkNvrmBundle;\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "struct SparkNvrmBundle *SparkNvrmBundleAcquireEmbedded(const char *prefix, const char *arch, const char *const *names, uint32_t kernel_count, const void **key_io, const uint8_t **cubin_io, uint64_t *cubin_bytes_io, const char **manifest_io, uint64_t *manifest_bytes_io);\n"
        "void SparkNvrmBundleRelease(struct SparkNvrmBundle *bundle);\n#ifdef __cplusplus\n}\n#endif\n#endif\n"
        "SPARK_GPU_AI SparkGpuError %sLaunchArgs(uint32_t id, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t dep, size_t sh, SparkGpuStream s, const SparkGpuArg *a, uint32_t n) { %sCheckArgs(id, a, n); const void *k = k%sCubin; const uint8_t *c = k%sCubin; uint64_t cb = (uint64_t)sizeof(k%sCubin); const char *m = (const char *)k%sManifest; uint64_t mb = (uint64_t)sizeof(k%sManifest) - 1u;\n"
        "#ifdef SPARKPIPE_DEVICE_NVRM\nstruct SparkNvrmBundle *b = SparkNvrmBundleAcquireEmbedded(\"%s\", \"%s\", k%sNames, (uint32_t)%s_COUNT, &k, &c, &cb, &m, &mb);\n"
        "SparkGpuError e = SparkGpuLaunchArgs(k, c, cb, m, mb, k%sNames, (uint32_t)%s_COUNT, id, gx, gy, gz, bx, 1u, 1u, dep, sh, s, a, n);\n"
        "if (b != 0) SparkNvrmBundleRelease(b);\nreturn e; }\n#else\n"
        "return SparkGpuLaunchArgs(k, c, cb, m, mb, k%sNames, (uint32_t)%s_COUNT, id, gx, gy, gz, bx, 1u, 1u, dep, sh, s, a, n); }\n#endif\n"
        "#define %s_LAUNCH(id, gx, gy, gz, bx, dep, sh, s, ...) %sLaunchArgs((id), (gx), (gy), (gz), (bx), (dep), (sh), (s), (const SparkGpuArg[]){ __VA_ARGS__ }, (uint32_t)(sizeof((const SparkGpuArg[]){ __VA_ARGS__ }) / sizeof(SparkGpuArg)))\n",
        prefix, prefix, prefix, prefix, prefix, prefix, prefix, prefix, canon_arch, prefix, up, prefix, up, prefix, up, up, prefix);
    for (size_t i = 0u; i < count; ++i) {
        const Skl2KernelImage *k = images[i]; const char *cid = cids[i];
        skl2_buf_printf(out, "static inline %sSparkGpuError %s_%s(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s", u, prefix, cid);
        for (size_t p = 0u; p < k->param_count; ++p) {
            const char *ct = strcmp(k->params[p].kind, "ptr") == 0 ? "const void *" : c99_param_type(k->params[p].kind);
            skl2_buf_printf(out, ct[strlen(ct) - 1u] == '*' ? ", %sp_%zu" : ", %s p_%zu", ct, p); }
        skl2_buf_puts(out, ") { ");
        if (!k->param_count) {
            skl2_buf_printf(out, "return %sLaunchArgs((uint32_t)%s_%s, gx, gy, gz, %uu, dep, sh, s, 0, 0u); }\n", prefix, up, cid, k->max_threads);
        } else {
            skl2_buf_printf(out, "const SparkGpuArg a[%zu] = { ", k->param_count);
            for (size_t p = 0u; p < k->param_count; ++p) {
                const ParamTypeInfo *pt = find_param_type(k->params[p].kind);
                if (p) skl2_buf_puts(out, ", ");
                if (pt) skl2_buf_printf(out, "%s%zu%s", pt->arg_pfx, p, pt->arg_sfx);
                else skl2_buf_printf(out, "SparkGpuArgBuf(p_%zu, %uu, %uu)", p, k->params[p].bytes, k->params[p].align);
            } skl2_buf_printf(out, " }; return %sLaunchArgs((uint32_t)%s_%s, gx, gy, gz, %uu, dep, sh, s, a, %zuu); }\n",
                            prefix, up, cid, k->max_threads, k->param_count); } }
    skl2_buf_puts(out, "#endif\n#endif\n"); }
void skl2_dump_ir_json(const Skl2LoweredProg *prog, Skl2Buf *out) {
    skl2_buf_puts(out, "{\"consts\":{");
    for (size_t i = 0u; i < prog->consts.len; ++i) {
        const char *k = prog->consts.order[i];
        const Skl2MetaVal *mv = (const Skl2MetaVal *)skl2_map_get(&prog->consts, k);
        if (i) skl2_buf_push_u8(out, ',');
        json_escape(out, k); skl2_buf_push_u8(out, ':');
        if (mv->kind == META_FLOAT) canon_double_json(mv->fval, out);
        else if (mv->is_u64) skl2_buf_printf(out, "%" PRIu64, (uint64_t)mv->ival);
        else skl2_buf_printf(out, "%" PRId64, mv->ival);
    } skl2_buf_puts(out, "},\"kernels\":[");
    for (size_t i = 0u; i < prog->kernel_count; ++i) {
        const Skl2LoweredKernel *k = prog->kernels[i];
        if (i) skl2_buf_push_u8(out, ',');
        skl2_buf_puts(out, "{\"name\":"); json_escape(out, k->name);
        skl2_buf_printf(out, ",\"block\":%u,\"regs\":%u,\"pdl\":%s,\"cluster\":", k->block, k->regs, k->pdl ? "true" : "false");
        if (k->has_cluster) skl2_buf_printf(out, "[%u,%u,%u]", k->cluster[0], k->cluster[1], k->cluster[2]);
        else skl2_buf_puts(out, "null");
        skl2_buf_puts(out, ",\"params\":[");
        for (size_t p = 0u; p < k->param_count; ++p) {
            const Skl2LoweredParam *lp = &k->params[p];
            if (p) skl2_buf_push_u8(out, ',');
            skl2_buf_puts(out, "{\"name\":"); json_escape(out, lp->name);
            skl2_buf_puts(out, ",\"type\":"); json_escape(out, lp->is_blob ? "blob" : lp->type);
            skl2_buf_printf(out, ",\"is_ptr\":%s,\"blob_bytes\":%u,\"blob_align\":%u}", lp->is_ptr ? "true" : "false", lp->blob_bytes, lp->blob_align);
        } skl2_buf_puts(out, "],\"body\":"); canon_stmts_json(&k->body, out, 1); skl2_buf_push_u8(out, '}'); }
    skl2_buf_puts(out, "]}\n"); }
