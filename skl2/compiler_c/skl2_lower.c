#include "skl2_common.h"

#include <dirent.h>
#include <sys/stat.h>

static const char *const kCompilerVersion = "skl2c-1.2";

static int str_cmp_ptr(const void *a, const void *b)
{
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static int str_starts_with(const char *s, const char *pfx)
{
    size_t n = strlen(pfx);
    return strncmp(s, pfx, n) == 0;
}

static int is_in_list(const char *s, const char *const *list, size_t n)
{
    for (size_t i = 0u; i < n; ++i)
    {
        if (strcmp(s, list[i]) == 0) return 1;
    }
    return 0;
}

static int is_store_call(const char *s)
{
    static const char *const kStores[] = {
        "stg256", "stg256_sys", "stg128", "stg128_stream", "stg128_sys",
        "stg64", "stg64_sys", "stg64_gpu", "stg64_rel_sys", "stg64_rel_gpu",
        "stg32", "stg32_stream", "stg32_sys", "stg32_rel_sys", "stg16", "stg16_sys", "stg8", "stg8_sys",
        "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_u64", "atomg_max_u64", "atomg_cas_u64"
    };
    return is_in_list(s, kStores, sizeof(kStores) / sizeof(kStores[0]));
}

static int is_pdl_wait(const char *s)
{
    return strcmp(s, "pdl_wait") == 0 || strcmp(s, "acqbulk") == 0;
}

static int is_pdl_release(const char *s)
{
    return strcmp(s, "pdl_release") == 0 || strcmp(s, "preexit") == 0;
}

static int is_mem_call_prefix(const char *s)
{
    static const char *const kPfx[] = {
        "ldg", "lds", "stg", "sts", "dyn_lds", "dyn_sts", "atomg", "ldsm_", "cluster_lds32"
    };
    for (size_t i = 0u; i < sizeof(kPfx) / sizeof(kPfx[0]); ++i)
    {
        if (str_starts_with(s, kPfx[i])) return 1;
    }
    return 0;
}

static int is_load_call_prefix(const char *s)
{
    static const char *const kPfx[] = {
        "ldg", "lds", "dyn_lds", "atomg", "ldsm_", "cluster_lds32"
    };
    if (str_starts_with(s, "ldgsts")) return 0;
    for (size_t i = 0u; i < sizeof(kPfx) / sizeof(kPfx[0]); ++i)
    {
        if (str_starts_with(s, kPfx[i])) return 1;
    }
    return 0;
}

static void walk_expr_refs(const Skl2Expr *e, Skl2Vec *refs_vec, Skl2Map *refs_set, Skl2Vec *calls_vec, Skl2Map *calls_set)
{
    if (e == NULL) return;
    switch (e->kind)
    {
    case EXPR_IDENT:
        if (refs_vec != NULL) skl2_vec_push(refs_vec, (void *)e->sval);
        if (refs_set != NULL) skl2_map_set(refs_set, e->sval, (void *)1);
        break;
    case EXPR_CALL:
        if (calls_vec != NULL) skl2_vec_push(calls_vec, (void *)e->sval);
        if (calls_set != NULL) skl2_map_set(calls_set, e->sval, (void *)1);
        for (size_t i = 0u; i < e->arg_count; ++i)
            walk_expr_refs(e->args[i], refs_vec, refs_set, calls_vec, calls_set);
        break;
    case EXPR_UN:
    case EXPR_FIELD:
        walk_expr_refs(e->a, refs_vec, refs_set, calls_vec, calls_set);
        break;
    case EXPR_BIN:
    case EXPR_INDEX:
        walk_expr_refs(e->a, refs_vec, refs_set, calls_vec, calls_set);
        walk_expr_refs(e->b, refs_vec, refs_set, calls_vec, calls_set);
        break;
    case EXPR_TERNARY:
        walk_expr_refs(e->a, refs_vec, refs_set, calls_vec, calls_set);
        walk_expr_refs(e->b, refs_vec, refs_set, calls_vec, calls_set);
        walk_expr_refs(e->c, refs_vec, refs_set, calls_vec, calls_set);
        break;
    default:
        break;
    }
}

static void collect_refs_and_calls(const Skl2StmtList *stmts, Skl2Map *refs, Skl2Map *calls)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        switch (st->kind)
        {
        case STMT_SHARED:
        case STMT_REG_ARRAY:
            walk_expr_refs(st->e1, NULL, refs, NULL, calls);
            break;
        case STMT_DECL:
            if (st->e1 != NULL) walk_expr_refs(st->e1, NULL, refs, NULL, calls);
            break;
        case STMT_ASSIGN:
            if (strcmp(st->op, "=") != 0 || st->e1->kind != EXPR_IDENT)
                walk_expr_refs(st->e1, NULL, refs, NULL, calls);
            walk_expr_refs(st->e2, NULL, refs, NULL, calls);
            break;
        case STMT_EXPR:
            walk_expr_refs(st->e1, NULL, refs, NULL, calls);
            break;
        case STMT_IF:
        case STMT_IF_CONSTEXPR:
            walk_expr_refs(st->e1, NULL, refs, NULL, calls);
            collect_refs_and_calls(&st->body, refs, calls);
            collect_refs_and_calls(&st->else_body, refs, calls);
            break;
        case STMT_WHILE:
            walk_expr_refs(st->e1, NULL, refs, NULL, calls);
            collect_refs_and_calls(&st->body, refs, calls);
            break;
        case STMT_UNROLL:
            walk_expr_refs(st->e1, NULL, refs, NULL, calls);
            walk_expr_refs(st->e2, NULL, refs, NULL, calls);
            collect_refs_and_calls(&st->body, refs, calls);
            break;
        case STMT_FOR:
        case STMT_PIPELINE_FOR:
            walk_expr_refs(st->e1, NULL, refs, NULL, calls);
            walk_expr_refs(st->e2, NULL, refs, NULL, calls);
            if (st->step != NULL)
            {
                Skl2Stmt *sp = st->step;
                Skl2StmtList one = { &sp, 1u, 1u };
                collect_refs_and_calls(&one, refs, calls);
            }
            collect_refs_and_calls(&st->body, refs, calls);
            break;
        default:
            break;
        }
    }
}

static size_t count_stmts(const Skl2StmtList *stmts)
{
    size_t total = 0u;
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind != STMT_UNROLL) total += 1u;
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
            total += count_stmts(&st->body) + count_stmts(&st->else_body);
        else if (st->kind == STMT_WHILE || st->kind == STMT_UNROLL || st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
            total += count_stmts(&st->body);
    }
    return total;
}

static int expr_ccn(const Skl2Expr *e)
{
    if (e == NULL) return 0;
    if (e->kind == EXPR_TERNARY) return 1 + expr_ccn(e->a) + expr_ccn(e->b) + expr_ccn(e->c);
    if (e->kind == EXPR_BIN)
        return ((strcmp(e->op, "&&") == 0 || strcmp(e->op, "||") == 0) ? 1 : 0) + expr_ccn(e->a) + expr_ccn(e->b);
    if (e->kind == EXPR_CALL)
    {
        int s = 0;
        for (size_t i = 0u; i < e->arg_count; ++i) s += expr_ccn(e->args[i]);
        return s;
    }
    if (e->kind == EXPR_INDEX) return expr_ccn(e->a) + expr_ccn(e->b);
    if (e->kind == EXPR_UN || e->kind == EXPR_FIELD) return expr_ccn(e->a);
    return 0;
}

static void ccn_and_depth(const Skl2StmtList *stmts, int depth, int *out_ccn, int *out_maxd)
{
    int ccn = 0, maxd = depth;
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        int c1 = 0, d1 = depth, c2 = 0, d2 = depth;
        if (st->kind == STMT_IF)
        {
            ccn_and_depth(&st->body, depth + 1, &c1, &d1);
            ccn += 1 + expr_ccn(st->e1) + c1;
            if (d1 > maxd) maxd = d1;
            if (st->else_body.len > 0u)
            {
                int ed = (st->else_body.len == 1u &&
                          (st->else_body.items[0]->kind == STMT_IF || st->else_body.items[0]->kind == STMT_IF_CONSTEXPR))
                             ? depth
                             : depth + 1;
                ccn_and_depth(&st->else_body, ed, &c2, &d2);
                ccn += c2;
                if (d2 > maxd) maxd = d2;
            }
        }
        else if (st->kind == STMT_IF_CONSTEXPR)
        {
            ccn_and_depth(&st->body, depth, &c1, &d1);
            if (st->else_body.len > 0u) ccn_and_depth(&st->else_body, depth, &c2, &d2);
            ccn += c1 + c2;
            if (d1 > maxd) maxd = d1;
            if (d2 > maxd) maxd = d2;
        }
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            ccn_and_depth(&st->body, depth + 1, &c1, &d1);
            ccn += 1 + expr_ccn(st->e2) + c1;
            if (d1 > maxd) maxd = d1;
        }
        else if (st->kind == STMT_WHILE)
        {
            ccn_and_depth(&st->body, depth + 1, &c1, &d1);
            ccn += 1 + expr_ccn(st->e1) + c1;
            if (d1 > maxd) maxd = d1;
        }
        else if (st->kind == STMT_UNROLL)
        {
            ccn_and_depth(&st->body, depth, &c1, &d1);
            ccn += c1;
            if (d1 > maxd) maxd = d1;
        }
        else if (st->kind == STMT_DECL && st->e1 != NULL) ccn += expr_ccn(st->e1);
        else if (st->kind == STMT_ASSIGN) ccn += expr_ccn(st->e1) + expr_ccn(st->e2);
        else if (st->kind == STMT_EXPR) ccn += expr_ccn(st->e1);
    }
    *out_ccn = ccn;
    *out_maxd = maxd;
}

static void flat_stmts(const Skl2StmtList *stmts, Skl2Vec *out)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        Skl2Stmt *st = stmts->items[i];
        skl2_vec_push(out, st);
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            flat_stmts(&st->body, out);
            flat_stmts(&st->else_body, out);
        }
        else if (st->kind == STMT_WHILE || st->kind == STMT_UNROLL || st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            flat_stmts(&st->body, out);
        }
    }
}

static const char *vmap_get(Skl2Arena *a, Skl2Map *vmap, const char *name)
{
    const char *v = (const char *)skl2_map_get(vmap, name);
    if (v != NULL) return v;
    char *nv = skl2_arena_sprintf(a, "$%zu", vmap->len);
    skl2_map_set(vmap, name, nv);
    return nv;
}

static void norm_expr(Skl2Arena *a, const Skl2Expr *e, Skl2Map *vmap, int norm_consts, Skl2Buf *out)
{
    if (e == NULL) return;
    switch (e->kind)
    {
    case EXPR_INT:
        if (norm_consts) skl2_buf_puts(out, "#I");
        else skl2_buf_printf(out, "int:%" PRId64, e->ival);
        break;
    case EXPR_FLOAT:
        if (norm_consts) skl2_buf_puts(out, "#F");
        else skl2_buf_printf(out, "float:%.17g", e->fval);
        break;
    case EXPR_STR:
        if (norm_consts) skl2_buf_puts(out, "#S");
        else skl2_buf_printf(out, "str:%s", e->sval);
        break;
    case EXPR_IDENT:
        skl2_buf_puts(out, vmap_get(a, vmap, e->sval));
        break;
    case EXPR_UN:
        skl2_buf_printf(out, "(%s", e->op);
        norm_expr(a, e->a, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ')');
        break;
    case EXPR_BIN:
        skl2_buf_push_u8(out, '(');
        norm_expr(a, e->a, vmap, norm_consts, out);
        skl2_buf_puts(out, e->op);
        norm_expr(a, e->b, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ')');
        break;
    case EXPR_TERNARY:
        skl2_buf_push_u8(out, '(');
        norm_expr(a, e->a, vmap, norm_consts, out);
        skl2_buf_push_u8(out, '?');
        norm_expr(a, e->b, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ':');
        norm_expr(a, e->c, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ')');
        break;
    case EXPR_CALL:
        skl2_buf_printf(out, "%s(", e->sval);
        for (size_t i = 0u; i < e->arg_count; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ',');
            norm_expr(a, e->args[i], vmap, norm_consts, out);
        }
        skl2_buf_push_u8(out, ')');
        break;
    case EXPR_INDEX:
        norm_expr(a, e->a, vmap, norm_consts, out);
        skl2_buf_push_u8(out, '[');
        norm_expr(a, e->b, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ']');
        break;
    case EXPR_FIELD:
        norm_expr(a, e->a, vmap, norm_consts, out);
        skl2_buf_printf(out, ".%s", e->sval);
        break;
    }
}

static void norm_stmt(Skl2Arena *a, const Skl2Stmt *st, Skl2Map *vmap, int norm_consts, Skl2Buf *out)
{
    switch (st->kind)
    {
    case STMT_SHARED:
        skl2_buf_printf(out, "shared %s %s[", st->vtype, vmap_get(a, vmap, st->name));
        norm_expr(a, st->e1, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ']');
        break;
    case STMT_REG_ARRAY:
        skl2_buf_printf(out, "%s %s %s[", st->storage, st->vtype, vmap_get(a, vmap, st->name));
        norm_expr(a, st->e1, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ']');
        break;
    case STMT_DECL:
        skl2_buf_printf(out, "%s %s %s=", st->storage, st->vtype, vmap_get(a, vmap, st->name));
        if (st->e1 != NULL) norm_expr(a, st->e1, vmap, norm_consts, out);
        break;
    case STMT_RETURN:
        skl2_buf_puts(out, "ret");
        break;
    case STMT_BREAK:
        skl2_buf_puts(out, "brk");
        break;
    case STMT_WHILE:
        skl2_buf_puts(out, "while(");
        norm_expr(a, st->e1, vmap, norm_consts, out);
        skl2_buf_puts(out, "){");
        for (size_t i = 0u; i < st->body.len; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ';');
            norm_stmt(a, st->body.items[i], vmap, norm_consts, out);
        }
        skl2_buf_push_u8(out, '}');
        break;
    case STMT_ASSIGN:
        norm_expr(a, st->e1, vmap, norm_consts, out);
        skl2_buf_puts(out, st->op);
        norm_expr(a, st->e2, vmap, norm_consts, out);
        break;
    case STMT_EXPR:
        norm_expr(a, st->e1, vmap, norm_consts, out);
        break;
    case STMT_IF:
    case STMT_IF_CONSTEXPR:
        skl2_buf_printf(out, "%s(", st->kind == STMT_IF ? "if" : "if_constexpr");
        norm_expr(a, st->e1, vmap, norm_consts, out);
        skl2_buf_puts(out, "){");
        for (size_t i = 0u; i < st->body.len; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ';');
            norm_stmt(a, st->body.items[i], vmap, norm_consts, out);
        }
        skl2_buf_puts(out, "}else{");
        for (size_t i = 0u; i < st->else_body.len; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ';');
            norm_stmt(a, st->else_body.items[i], vmap, norm_consts, out);
        }
        skl2_buf_push_u8(out, '}');
        break;
    case STMT_UNROLL:
        skl2_buf_printf(out, "unroll(%s=", vmap_get(a, vmap, st->name));
        norm_expr(a, st->e1, vmap, norm_consts, out);
        skl2_buf_puts(out, "..");
        norm_expr(a, st->e2, vmap, norm_consts, out);
        skl2_buf_puts(out, "){");
        for (size_t i = 0u; i < st->body.len; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ';');
            norm_stmt(a, st->body.items[i], vmap, norm_consts, out);
        }
        skl2_buf_push_u8(out, '}');
        break;
    case STMT_FOR:
    case STMT_PIPELINE_FOR:
        skl2_buf_printf(out, "%s(%s %s=", st->kind == STMT_FOR ? "for" : "pipeline_for", st->vtype, vmap_get(a, vmap, st->name));
        norm_expr(a, st->e1, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ';');
        norm_expr(a, st->e2, vmap, norm_consts, out);
        skl2_buf_push_u8(out, ';');
        if (st->step != NULL) norm_stmt(a, st->step, vmap, norm_consts, out);
        skl2_buf_puts(out, "){");
        for (size_t i = 0u; i < st->body.len; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ';');
            norm_stmt(a, st->body.items[i], vmap, norm_consts, out);
        }
        skl2_buf_push_u8(out, '}');
        break;
    }
}

typedef struct DupItem
{
    const char *owner;
    const char *file;
    const Skl2StmtList *stmts;
} DupItem;

typedef struct DupSeen
{
    const char *owner;
    const char *file;
    int line;
    size_t idx;
} DupSeen;

static void check_dup_subtrees(Skl2Arena *a, Skl2Err *err, const DupItem *items, size_t count, size_t window, int norm_consts)
{
    Skl2Map seen;
    skl2_map_init(&seen);
    for (size_t ii = 0u; ii < count; ++ii)
    {
        Skl2Vec flat;
        skl2_vec_init(&flat);
        flat_stmts(items[ii].stmts, &flat);
        if (flat.len >= window)
        {
            for (size_t i = 0u; i + window <= flat.len; ++i)
            {
                Skl2Map vmap;
                skl2_map_init(&vmap);
                Skl2Buf nb;
                skl2_buf_init(&nb);
                for (size_t w = 0u; w < window; ++w)
                {
                    if (w > 0u) skl2_buf_push_u8(&nb, '\n');
                    norm_stmt(a, (const Skl2Stmt *)flat.items[i + w], &vmap, norm_consts, &nb);
                }
                char hex[SKL2_SHA256_HEX_LEN];
                skl2_sha256_hex(nb.data != NULL ? nb.data : (const uint8_t *)"", nb.len, hex);
                hex[16] = '\0';
                skl2_buf_free(&nb);
                skl2_map_free(&vmap);
                DupSeen *prev = (DupSeen *)skl2_map_get(&seen, hex);
                if (prev != NULL)
                {
                    size_t diff = i > prev->idx ? i - prev->idx : prev->idx - i;
                    if (strcmp(prev->owner, items[ii].owner) != 0 || diff >= window)
                    {
                        int ln = ((const Skl2Stmt *)flat.items[i])->line;
                        skl2_vec_free(&flat);
                        skl2_map_free(&seen);
                        skl2_fail(err, "E_DUP_SUBTREE", items[ii].file, ln,
                                  "duplicated %zu-statement subtree in %s matches %s at %s:%d; extract a macro or template",
                                  window, items[ii].owner, prev->owner, prev->file, prev->line);
                    }
                }
                else
                {
                    DupSeen *ds = (DupSeen *)skl2_arena_alloc(a, sizeof(DupSeen));
                    ds->owner = items[ii].owner;
                    ds->file = items[ii].file;
                    ds->line = ((const Skl2Stmt *)flat.items[i])->line;
                    ds->idx = i;
                    skl2_map_set(&seen, skl2_arena_strdup(a, hex), ds);
                }
            }
        }
        skl2_vec_free(&flat);
    }
    skl2_map_free(&seen);
}

static int dead_walk(Skl2Err *err, const Skl2StmtList *block, const Skl2Map *refs, const Skl2Map *mparams, const char *owner, const char *file)
{
    int terminated = 0;
    for (size_t i = 0u; i < block->len; ++i)
    {
        const Skl2Stmt *st = block->items[i];
        if (terminated)
            skl2_fail(err, "E_DEAD_CODE", file, st->line, "unreachable statement after return in %s", owner);
        if (st->kind == STMT_RETURN) terminated = 1;
        else if (st->kind == STMT_SHARED && !skl2_map_has(refs, st->name))
            skl2_fail(err, "E_DEAD_CODE", file, st->line, "unused shared array '%s' in %s", st->name, owner);
        else if ((st->kind == STMT_DECL || st->kind == STMT_REG_ARRAY) &&
                 !skl2_map_has(refs, st->name) && (mparams == NULL || !skl2_map_has(mparams, st->name)))
            skl2_fail(err, "E_DEAD_CODE", file, st->line, "unused local register '%s' in %s", st->name, owner);
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            int t1 = dead_walk(err, &st->body, refs, mparams, owner, file);
            int t2 = st->else_body.len > 0u ? dead_walk(err, &st->else_body, refs, mparams, owner, file) : 0;
            if (t1 && t2) terminated = 1;
        }
        else if (st->kind == STMT_UNROLL || st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR || st->kind == STMT_WHILE)
        {
            dead_walk(err, &st->body, refs, mparams, owner, file);
        }
    }
    return terminated;
}

static void check_dead_locals(Skl2Err *err, const Skl2StmtList *stmts, const char *owner, const char *file, const Skl2Map *mparams)
{
    Skl2Map refs, calls;
    skl2_map_init(&refs);
    skl2_map_init(&calls);
    collect_refs_and_calls(stmts, &refs, &calls);
    dead_walk(err, stmts, &refs, mparams, owner, file);
    skl2_map_free(&refs);
    skl2_map_free(&calls);
}

typedef struct PdlState
{
    int acq;
    int rel;
    int exited;
} PdlState;

static PdlState pdl_step(Skl2Err *err, const Skl2StmtList *stmts, const Skl2Map *macros,
                         const char *kname, const char *file, int acq, int rel,
                         const char **mstack, size_t mdepth)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(macros, st->e1->sval))
        {
            const char *cm = st->e1->sval;
            for (size_t d = 0u; d < mdepth; ++d)
            {
                if (strcmp(mstack[d], cm) == 0)
                    skl2_fail(err, "E_MACRO_RECURSION", file, st->line, "recursive macro expansion: %s", cm);
            }
            const char *next_stack[64];
            if (mdepth >= 63u) skl2_fail(err, "E_MACRO_RECURSION", file, st->line, "macro nesting too deep: %s", cm);
            if (mdepth > 0u) memcpy(next_stack, mstack, mdepth * sizeof(const char *));
            next_stack[mdepth] = cm;
            Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(macros, cm);
            PdlState sub = pdl_step(err, &md->body, macros, kname, file, acq, rel, next_stack, mdepth + 1u);
            acq = sub.acq;
            rel = sub.rel;
            if (sub.exited) return sub;
            continue;
        }
        Skl2Vec calls;
        skl2_vec_init(&calls);
        if (st->kind == STMT_EXPR) walk_expr_refs(st->e1, NULL, NULL, &calls, NULL);
        else if (st->kind == STMT_DECL && st->e1 != NULL) walk_expr_refs(st->e1, NULL, NULL, &calls, NULL);
        else if (st->kind == STMT_ASSIGN) walk_expr_refs(st->e2, NULL, NULL, &calls, NULL);
        for (size_t c = 0u; c < calls.len; ++c)
        {
            const char *cn = (const char *)calls.items[c];
            if (is_pdl_wait(cn)) acq = 1;
            else if (is_pdl_release(cn)) rel = 1;
            else if (is_store_call(cn) && !acq)
            {
                skl2_vec_free(&calls);
                skl2_fail(err, "E_PDL_HAZARD", file, st->line, "PDL kernel %s performs global write %s() before acqbulk()/pdl_wait()", kname, cn);
            }
        }
        skl2_vec_free(&calls);
        if (st->kind == STMT_RETURN)
        {
            if (!rel) skl2_fail(err, "E_PDL_HAZARD", file, st->line, "PDL kernel %s returns without calling preexit()/pdl_release()", kname);
            PdlState ret = { acq, rel, 1 };
            return ret;
        }
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            PdlState s1 = pdl_step(err, &st->body, macros, kname, file, acq, rel, mstack, mdepth);
            if (st->else_body.len > 0u)
            {
                PdlState s2 = pdl_step(err, &st->else_body, macros, kname, file, acq, rel, mstack, mdepth);
                if (s1.exited && s2.exited)
                {
                    PdlState ret = { s1.acq && s2.acq, s1.rel && s2.rel, 1 };
                    return ret;
                }
                if (s1.exited) { acq = s2.acq; rel = s2.rel; }
                else if (s2.exited) { acq = s1.acq; rel = s1.rel; }
                else { acq = s1.acq && s2.acq; rel = s1.rel && s2.rel; }
            }
            else if (!s1.exited)
            {
                acq = acq && s1.acq;
                rel = rel && s1.rel;
            }
        }
        else if (st->kind == STMT_UNROLL)
        {
            PdlState sub = pdl_step(err, &st->body, macros, kname, file, acq, rel, mstack, mdepth);
            acq = sub.acq;
            rel = sub.rel;
            if (sub.exited) return sub;
        }
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR || st->kind == STMT_WHILE)
        {
            (void)pdl_step(err, &st->body, macros, kname, file, acq, rel, mstack, mdepth);
        }
    }
    PdlState ret = { acq, rel, 0 };
    return ret;
}

static void check_pdl(Skl2Err *err, const Skl2KernelDef *k, const Skl2Map *macros)
{
    Skl2Map all_calls, refs, seen_m;
    skl2_map_init(&all_calls);
    skl2_map_init(&refs);
    skl2_map_init(&seen_m);
    collect_refs_and_calls(&k->body, &refs, &all_calls);
    Skl2Vec queue;
    skl2_vec_init(&queue);
    for (size_t i = 0u; i < all_calls.len; ++i)
    {
        if (skl2_map_has(macros, all_calls.order[i])) skl2_vec_push(&queue, (void *)all_calls.order[i]);
    }
    while (queue.len > 0u)
    {
        const char *mn = (const char *)queue.items[--queue.len];
        if (skl2_map_has(&seen_m, mn)) continue;
        skl2_map_set(&seen_m, mn, (void *)1);
        Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(macros, mn);
        Skl2Map mc;
        skl2_map_init(&mc);
        collect_refs_and_calls(&md->body, &refs, &mc);
        for (size_t i = 0u; i < mc.len; ++i)
        {
            const char *c = mc.order[i];
            skl2_map_set(&all_calls, c, (void *)1);
            if (skl2_map_has(macros, c) && !skl2_map_has(&seen_m, c))
                skl2_vec_push(&queue, (void *)c);
        }
        skl2_map_free(&mc);
    }
    int has_pdl_call = k->attrs.has_pdl;
    for (size_t i = 0u; i < all_calls.len; ++i)
    {
        if (is_pdl_wait(all_calls.order[i]) || is_pdl_release(all_calls.order[i]))
            has_pdl_call = 1;
    }
    skl2_vec_free(&queue);
    skl2_map_free(&all_calls);
    skl2_map_free(&refs);
    skl2_map_free(&seen_m);
    if (!has_pdl_call) return;
    PdlState end = pdl_step(err, &k->body, macros, k->name, k->file, 0, 0, NULL, 0u);
    if (!end.exited && !end.rel)
        skl2_fail(err, "E_PDL_HAZARD", k->file, k->line, "PDL kernel %s exits without calling preexit()/pdl_release()", k->name);
}

static void check_tern_expr(Skl2Err *err, const Skl2Expr *e, const Skl2Map *consts, const char *owner, const char *file, int ln)
{
    if (e == NULL) return;
    if (e->kind == EXPR_TERNARY)
    {
        Skl2Vec cr, cc;
        skl2_vec_init(&cr);
        skl2_vec_init(&cc);
        walk_expr_refs(e->a, &cr, NULL, &cc, NULL);
        int is_runtime = cc.len > 0u;
        for (size_t i = 0u; !is_runtime && i < cr.len; ++i)
        {
            if (!skl2_map_has(consts, (const char *)cr.items[i])) is_runtime = 1;
        }
        skl2_vec_free(&cr);
        skl2_vec_free(&cc);
        if (is_runtime)
        {
            Skl2Vec bc;
            skl2_vec_init(&bc);
            walk_expr_refs(e->b, NULL, NULL, &bc, NULL);
            walk_expr_refs(e->c, NULL, NULL, &bc, NULL);
            for (size_t i = 0u; i < bc.len; ++i)
            {
                const char *cn = (const char *)bc.items[i];
                if (is_mem_call_prefix(cn))
                {
                    skl2_vec_free(&bc);
                    skl2_fail(err, "E_EAGER_TERNARY_MEM", file, ln, "runtime ternary evaluates memory op %s() eagerly in %s; use an if statement", cn, owner);
                }
            }
            skl2_vec_free(&bc);
        }
        check_tern_expr(err, e->a, consts, owner, file, ln);
        check_tern_expr(err, e->b, consts, owner, file, ln);
        check_tern_expr(err, e->c, consts, owner, file, ln);
    }
    else if (e->kind == EXPR_CALL)
    {
        for (size_t i = 0u; i < e->arg_count; ++i) check_tern_expr(err, e->args[i], consts, owner, file, ln);
    }
    else if (e->kind == EXPR_UN || e->kind == EXPR_FIELD) check_tern_expr(err, e->a, consts, owner, file, ln);
    else if (e->kind == EXPR_BIN || e->kind == EXPR_INDEX)
    {
        check_tern_expr(err, e->a, consts, owner, file, ln);
        check_tern_expr(err, e->b, consts, owner, file, ln);
    }
}

static void walk_stmt_tern(Skl2Err *err, const Skl2StmtList *stmts, Skl2Map *consts, const char *owner, const char *file)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        int ln = st->line;
        if (st->kind == STMT_SHARED || st->kind == STMT_REG_ARRAY) check_tern_expr(err, st->e1, consts, owner, file, ln);
        else if (st->kind == STMT_DECL && st->e1 != NULL) check_tern_expr(err, st->e1, consts, owner, file, ln);
        else if (st->kind == STMT_ASSIGN) { check_tern_expr(err, st->e1, consts, owner, file, ln); check_tern_expr(err, st->e2, consts, owner, file, ln); }
        else if (st->kind == STMT_EXPR) check_tern_expr(err, st->e1, consts, owner, file, ln);
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            check_tern_expr(err, st->e1, consts, owner, file, ln);
            walk_stmt_tern(err, &st->body, consts, owner, file);
            walk_stmt_tern(err, &st->else_body, consts, owner, file);
        }
        else if (st->kind == STMT_WHILE)
        {
            check_tern_expr(err, st->e1, consts, owner, file, ln);
            walk_stmt_tern(err, &st->body, consts, owner, file);
        }
        else if (st->kind == STMT_UNROLL)
        {
            check_tern_expr(err, st->e1, consts, owner, file, ln);
            check_tern_expr(err, st->e2, consts, owner, file, ln);
            int had = skl2_map_has(consts, st->name);
            skl2_map_set(consts, st->name, (void *)1);
            walk_stmt_tern(err, &st->body, consts, owner, file);
            if (!had) skl2_map_del(consts, st->name);
        }
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            check_tern_expr(err, st->e1, consts, owner, file, ln);
            check_tern_expr(err, st->e2, consts, owner, file, ln);
            if (st->step != NULL)
            {
                check_tern_expr(err, st->step->e1, consts, owner, file, ln);
                check_tern_expr(err, st->step->e2, consts, owner, file, ln);
            }
            walk_stmt_tern(err, &st->body, consts, owner, file);
        }
    }
}

static void count_param_uses_stmts(const Skl2StmtList *stmts, const Skl2MacroDef *m, int *counts)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        Skl2Vec rs;
        skl2_vec_init(&rs);
        if (st->kind == STMT_SHARED || st->kind == STMT_REG_ARRAY || (st->kind == STMT_DECL && st->e1 != NULL) || st->kind == STMT_EXPR)
            walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
        else if (st->kind == STMT_ASSIGN) { walk_expr_refs(st->e1, &rs, NULL, NULL, NULL); walk_expr_refs(st->e2, &rs, NULL, NULL, NULL); }
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            count_param_uses_stmts(&st->body, m, counts);
            count_param_uses_stmts(&st->else_body, m, counts);
        }
        else if (st->kind == STMT_WHILE)
        {
            walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            count_param_uses_stmts(&st->body, m, counts);
        }
        else if (st->kind == STMT_UNROLL)
        {
            walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            walk_expr_refs(st->e2, &rs, NULL, NULL, NULL);
            count_param_uses_stmts(&st->body, m, counts);
        }
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            walk_expr_refs(st->e2, &rs, NULL, NULL, NULL);
            if (st->step != NULL)
            {
                walk_expr_refs(st->step->e1, &rs, NULL, NULL, NULL);
                walk_expr_refs(st->step->e2, &rs, NULL, NULL, NULL);
            }
            count_param_uses_stmts(&st->body, m, counts);
        }
        for (size_t r = 0u; r < rs.len; ++r)
        {
            const char *nm = (const char *)rs.items[r];
            for (size_t p = 0u; p < m->param_count; ++p)
            {
                if (strcmp(nm, m->params[p]) == 0) counts[p]++;
            }
        }
        skl2_vec_free(&rs);
    }
}

static void check_me_stmts(Skl2Err *err, const Skl2StmtList *stmts, const Skl2Unit *unit, const Skl2Map *macro_uses, const char *owner, const char *file)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(&unit->macros, st->e1->sval))
        {
            const char *mn = st->e1->sval;
            Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
            int *counts = (int *)skl2_map_get(macro_uses, mn);
            size_t lim = md->param_count < st->e1->arg_count ? md->param_count : st->e1->arg_count;
            for (size_t p = 0u; p < lim; ++p)
            {
                if (counts != NULL && counts[p] > 1)
                {
                    Skl2Vec cs;
                    skl2_vec_init(&cs);
                    walk_expr_refs(st->e1->args[p], NULL, NULL, &cs, NULL);
                    for (size_t c = 0u; c < cs.len; ++c)
                    {
                        const char *cn = (const char *)cs.items[c];
                        if (is_load_call_prefix(cn))
                        {
                            skl2_vec_free(&cs);
                            skl2_fail(err, "E_MACRO_MULTI_EVAL", file, st->line,
                                      "passing memory load %s() to multi-use param '%s' (%dx) of macro %s in %s; bind to a reg first",
                                      cn, md->params[p], counts[p], mn, owner);
                        }
                    }
                    skl2_vec_free(&cs);
                }
            }
        }
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            check_me_stmts(err, &st->body, unit, macro_uses, owner, file);
            check_me_stmts(err, &st->else_body, unit, macro_uses, owner, file);
        }
        else if (st->kind == STMT_WHILE || st->kind == STMT_UNROLL || st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            check_me_stmts(err, &st->body, unit, macro_uses, owner, file);
        }
    }
}

static void check_ternary_and_macros(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit)
{
    Skl2Map const_base, macro_uses;
    skl2_map_init(&const_base);
    skl2_map_init(&macro_uses);
    for (size_t i = 0u; i < unit->consts.len; ++i) skl2_map_set(&const_base, unit->consts.order[i], (void *)1);
    for (size_t i = 0u; i < unit->codecs.len; ++i) skl2_map_set(&const_base, unit->codecs.order[i], (void *)1);
    for (size_t i = 0u; i < unit->epilogues.len; ++i) skl2_map_set(&const_base, unit->epilogues.order[i], (void *)1);
    for (size_t i = 0u; i < unit->macros.len; ++i)
    {
        const char *mn = unit->macros.order[i];
        Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
        int *cnt = (int *)skl2_arena_alloc(a, (md->param_count > 0u ? md->param_count : 1u) * sizeof(int));
        count_param_uses_stmts(&md->body, md, cnt);
        skl2_map_set(&macro_uses, mn, cnt);
    }
    for (size_t i = 0u; i < unit->macros.len; ++i)
    {
        const char *mn = unit->macros.order[i];
        Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
        Skl2Map cm;
        skl2_map_init(&cm);
        for (size_t j = 0u; j < const_base.len; ++j) skl2_map_set(&cm, const_base.order[j], (void *)1);
        for (size_t j = 0u; j < md->param_count; ++j) skl2_map_set(&cm, md->params[j], (void *)1);
        char *owner = skl2_arena_sprintf(a, "macro %s", mn);
        walk_stmt_tern(err, &md->body, &cm, owner, md->file);
        check_me_stmts(err, &md->body, unit, &macro_uses, owner, md->file);
        skl2_map_free(&cm);
    }
    for (size_t i = 0u; i < unit->templates.len; ++i)
    {
        Skl2KernelDef *k = (Skl2KernelDef *)skl2_map_get(&unit->templates, unit->templates.order[i]);
        Skl2Map cm;
        skl2_map_init(&cm);
        for (size_t j = 0u; j < const_base.len; ++j) skl2_map_set(&cm, const_base.order[j], (void *)1);
        for (size_t j = 0u; j < k->tparam_count; ++j) skl2_map_set(&cm, k->tparams[j], (void *)1);
        char *owner = skl2_arena_sprintf(a, "kernel %s", k->name);
        walk_stmt_tern(err, &k->body, &cm, owner, k->file);
        check_me_stmts(err, &k->body, unit, &macro_uses, owner, k->file);
        skl2_map_free(&cm);
    }
    for (size_t i = 0u; i < unit->kernels.len; ++i)
    {
        Skl2KernelDef *k = (Skl2KernelDef *)unit->kernels.items[i];
        Skl2Map cm;
        skl2_map_init(&cm);
        for (size_t j = 0u; j < const_base.len; ++j) skl2_map_set(&cm, const_base.order[j], (void *)1);
        char *owner = skl2_arena_sprintf(a, "kernel %s", k->name);
        walk_stmt_tern(err, &k->body, &cm, owner, k->file);
        check_me_stmts(err, &k->body, unit, &macro_uses, owner, k->file);
        skl2_map_free(&cm);
    }
    skl2_map_free(&const_base);
    skl2_map_free(&macro_uses);
}

static void map_copy_keys(const Skl2Map *src, Skl2Map *dst)
{
    for (size_t i = 0u; i < src->len; ++i)
        skl2_map_set(dst, src->order[i], (void *)1);
}

typedef struct OutDeclMask
{
    uint64_t bits;
} OutDeclMask;

static void hygiene_walk(Skl2Err *err, const Skl2StmtList *stmts, const char *owner, const char *file,
                         const Skl2Map *consts, const Skl2Map *out_decls,
                         const Skl2Map *init_scope, const Skl2Map *init_bound,
                         const int *loop_stack, size_t loop_depth, int check_free, Skl2Map *out_bound)
{
    Skl2Map sc, bd;
    skl2_map_init(&sc);
    skl2_map_init(&bd);
    if (init_scope != NULL) map_copy_keys(init_scope, &sc);
    if (init_bound != NULL) map_copy_keys(init_bound, &bd);
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        int ln = st->line;
        if (check_free)
        {
            Skl2Vec rs;
            skl2_vec_init(&rs);
            if (st->kind == STMT_SHARED || st->kind == STMT_REG_ARRAY) walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            else if (st->kind == STMT_DECL && st->e1 != NULL) walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            else if (st->kind == STMT_ASSIGN) { walk_expr_refs(st->e1, &rs, NULL, NULL, NULL); walk_expr_refs(st->e2, &rs, NULL, NULL, NULL); }
            else if (st->kind == STMT_EXPR)
            {
                OutDeclMask *odm = (st->e1->kind == EXPR_CALL) ? (OutDeclMask *)skl2_map_get(out_decls, st->e1->sval) : NULL;
                if (odm != NULL)
                {
                    for (size_t ai = 0u; ai < st->e1->arg_count; ++ai)
                    {
                        if (ai < 64u && (odm->bits & (1ull << ai)) != 0u && st->e1->args[ai]->kind == EXPR_IDENT)
                            skl2_map_set(&bd, st->e1->args[ai]->sval, (void *)1);
                        else
                            walk_expr_refs(st->e1->args[ai], &rs, NULL, NULL, NULL);
                    }
                }
                else
                    walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            }
            else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR || st->kind == STMT_WHILE)
                walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            else if (st->kind == STMT_UNROLL)
            {
                walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
                walk_expr_refs(st->e2, &rs, NULL, NULL, NULL);
            }
            else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
                walk_expr_refs(st->e1, &rs, NULL, NULL, NULL);
            for (size_t r = 0u; r < rs.len; ++r)
            {
                const char *nm = (const char *)rs.items[r];
                if (!skl2_map_has(&bd, nm))
                {
                    skl2_vec_free(&rs);
                    skl2_map_free(&sc);
                    skl2_map_free(&bd);
                    skl2_fail(err, "E_MACRO_HYGIENE", file, ln, "%s references free variable '%s'; pass it as a parameter", owner, nm);
                }
            }
            skl2_vec_free(&rs);
        }
        if (st->kind == STMT_SHARED || st->kind == STMT_REG_ARRAY || st->kind == STMT_DECL)
        {
            if (skl2_map_has(consts, st->name))
            {
                skl2_map_free(&sc); skl2_map_free(&bd);
                skl2_fail(err, "E_CONST_SHADOW", file, ln, "local '%s' shadows const '%s' in %s", st->name, st->name, owner);
            }
            if (skl2_map_has(&sc, st->name))
            {
                skl2_map_free(&sc); skl2_map_free(&bd);
                skl2_fail(err, "E_REDECL", file, ln, "redeclaration of '%s' in same scope in %s", st->name, owner);
            }
            skl2_map_set(&sc, st->name, (void *)1);
            if (check_free) skl2_map_set(&bd, st->name, (void *)1);
        }
        else if (st->kind == STMT_BREAK)
        {
            if (loop_depth == 0u)
            {
                if (!check_free)
                {
                    skl2_map_free(&sc); skl2_map_free(&bd);
                    skl2_fail(err, "E_BREAK", file, ln, "break statement outside of loop in %s", owner);
                }
            }
            else if (loop_stack[loop_depth - 1u] == STMT_PIPELINE_FOR)
            {
                skl2_map_free(&sc); skl2_map_free(&bd);
                skl2_fail(err, "E_PIPELINE_BREAK", file, ln, "break is not allowed inside pipeline for in %s", owner);
            }
        }
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            Skl2Map b1, b2;
            skl2_map_init(&b1);
            skl2_map_init(&b2);
            hygiene_walk(err, &st->body, owner, file, consts, out_decls, NULL, check_free ? &bd : NULL, loop_stack, loop_depth, check_free, &b1);
            hygiene_walk(err, &st->else_body, owner, file, consts, out_decls, NULL, check_free ? &bd : NULL, loop_stack, loop_depth, check_free, &b2);
            if (st->kind == STMT_IF_CONSTEXPR && check_free)
            {
                map_copy_keys(&b1, &bd);
                map_copy_keys(&b2, &bd);
            }
            skl2_map_free(&b1);
            skl2_map_free(&b2);
        }
        else if (st->kind == STMT_WHILE)
        {
            int ls[64];
            if (loop_depth > 0u) memcpy(ls, loop_stack, loop_depth * sizeof(int));
            ls[loop_depth < 63u ? loop_depth : 63u] = STMT_WHILE;
            hygiene_walk(err, &st->body, owner, file, consts, out_decls, NULL, check_free ? &bd : NULL, ls, loop_depth + 1u, check_free, NULL);
        }
        else if (st->kind == STMT_UNROLL)
        {
            if (skl2_map_has(consts, st->name))
            {
                skl2_map_free(&sc); skl2_map_free(&bd);
                skl2_fail(err, "E_CONST_SHADOW", file, ln, "unroll var '%s' shadows const '%s' in %s", st->name, st->name, owner);
            }
            Skl2Map usc, ubd;
            skl2_map_init(&usc);
            skl2_map_init(&ubd);
            skl2_map_set(&usc, st->name, (void *)1);
            if (check_free) { map_copy_keys(&bd, &ubd); skl2_map_set(&ubd, st->name, (void *)1); }
            hygiene_walk(err, &st->body, owner, file, consts, out_decls, &usc, check_free ? &ubd : NULL, loop_stack, loop_depth, check_free, NULL);
            skl2_map_free(&usc);
            skl2_map_free(&ubd);
        }
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            if (skl2_map_has(consts, st->name))
            {
                skl2_map_free(&sc); skl2_map_free(&bd);
                skl2_fail(err, "E_CONST_SHADOW", file, ln, "loop var '%s' shadows const '%s' in %s", st->name, st->name, owner);
            }
            Skl2Map fsc, fbd;
            skl2_map_init(&fsc);
            skl2_map_init(&fbd);
            skl2_map_set(&fsc, st->name, (void *)1);
            if (check_free)
            {
                map_copy_keys(&bd, &fbd);
                skl2_map_set(&fbd, st->name, (void *)1);
                Skl2Vec rs;
                skl2_vec_init(&rs);
                walk_expr_refs(st->e2, &rs, NULL, NULL, NULL);
                if (st->step != NULL)
                {
                    walk_expr_refs(st->step->e1, &rs, NULL, NULL, NULL);
                    walk_expr_refs(st->step->e2, &rs, NULL, NULL, NULL);
                }
                for (size_t r = 0u; r < rs.len; ++r)
                {
                    if (!skl2_map_has(&fbd, (const char *)rs.items[r]))
                    {
                        const char *nm = (const char *)rs.items[r];
                        skl2_vec_free(&rs); skl2_map_free(&fsc); skl2_map_free(&fbd); skl2_map_free(&sc); skl2_map_free(&bd);
                        skl2_fail(err, "E_MACRO_HYGIENE", file, ln, "%s references free variable '%s'; pass it as a parameter", owner, nm);
                    }
                }
                skl2_vec_free(&rs);
            }
            int ls[64];
            if (loop_depth > 0u) memcpy(ls, loop_stack, loop_depth * sizeof(int));
            ls[loop_depth < 63u ? loop_depth : 63u] = (int)st->kind;
            hygiene_walk(err, &st->body, owner, file, consts, out_decls, &fsc, check_free ? &fbd : NULL, ls, loop_depth + 1u, check_free, NULL);
            skl2_map_free(&fsc);
            skl2_map_free(&fbd);
        }
    }
    if (out_bound != NULL && check_free) map_copy_keys(&bd, out_bound);
    skl2_map_free(&sc);
    skl2_map_free(&bd);
}

static void check_hygiene(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit)
{
    Skl2Map consts, globals_ok, out_decls;
    skl2_map_init(&consts);
    skl2_map_init(&globals_ok);
    skl2_map_init(&out_decls);
    for (size_t i = 0u; i < unit->consts.len; ++i)
    {
        skl2_map_set(&consts, unit->consts.order[i], (void *)1);
        skl2_map_set(&globals_ok, unit->consts.order[i], (void *)1);
    }
    for (size_t i = 0u; i < unit->codecs.len; ++i) skl2_map_set(&globals_ok, unit->codecs.order[i], (void *)1);
    for (size_t i = 0u; i < unit->epilogues.len; ++i) skl2_map_set(&globals_ok, unit->epilogues.order[i], (void *)1);
    for (size_t i = 0u; i < unit->macros.len; ++i)
    {
        const char *mn = unit->macros.order[i];
        Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
        Skl2Vec flat;
        skl2_vec_init(&flat);
        flat_stmts(&md->body, &flat);
        Skl2Map decls;
        skl2_map_init(&decls);
        for (size_t j = 0u; j < flat.len; ++j)
        {
            Skl2Stmt *s = (Skl2Stmt *)flat.items[j];
            if (s->kind == STMT_DECL || s->kind == STMT_REG_ARRAY) skl2_map_set(&decls, s->name, (void *)1);
        }
        uint64_t bits = 0u;
        for (size_t p = 0u; p < md->param_count && p < 64u; ++p)
        {
            if (skl2_map_has(&decls, md->params[p])) bits |= (1ull << p);
        }
        if (bits != 0u)
        {
            OutDeclMask *odm = (OutDeclMask *)skl2_arena_alloc(a, sizeof(OutDeclMask));
            odm->bits = bits;
            skl2_map_set(&out_decls, mn, odm);
        }
        skl2_map_free(&decls);
        skl2_vec_free(&flat);
    }
    for (size_t i = 0u; i < unit->macros.len; ++i)
    {
        const char *mn = unit->macros.order[i];
        Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
        Skl2Map sc, bd;
        skl2_map_init(&sc);
        skl2_map_init(&bd);
        map_copy_keys(&globals_ok, &bd);
        for (size_t p = 0u; p < md->param_count; ++p)
        {
            skl2_map_set(&sc, md->params[p], (void *)1);
            skl2_map_set(&bd, md->params[p], (void *)1);
        }
        char *owner = skl2_arena_sprintf(a, "macro %s", mn);
        hygiene_walk(err, &md->body, owner, md->file, &consts, &out_decls, &sc, &bd, NULL, 0u, 1, NULL);
        skl2_map_free(&sc);
        skl2_map_free(&bd);
    }
    for (size_t i = 0u; i < unit->templates.len; ++i)
    {
        Skl2KernelDef *k = (Skl2KernelDef *)skl2_map_get(&unit->templates, unit->templates.order[i]);
        Skl2Map sc;
        skl2_map_init(&sc);
        for (size_t p = 0u; p < k->param_count; ++p) skl2_map_set(&sc, k->params[p].name, (void *)1);
        char *owner = skl2_arena_sprintf(a, "kernel %s", k->name);
        hygiene_walk(err, &k->body, owner, k->file, &consts, &out_decls, &sc, NULL, NULL, 0u, 0, NULL);
        skl2_map_free(&sc);
    }
    for (size_t i = 0u; i < unit->kernels.len; ++i)
    {
        Skl2KernelDef *k = (Skl2KernelDef *)unit->kernels.items[i];
        Skl2Map sc;
        skl2_map_init(&sc);
        for (size_t p = 0u; p < k->param_count; ++p) skl2_map_set(&sc, k->params[p].name, (void *)1);
        char *owner = skl2_arena_sprintf(a, "kernel %s", k->name);
        hygiene_walk(err, &k->body, owner, k->file, &consts, &out_decls, &sc, NULL, NULL, 0u, 0, NULL);
        skl2_map_free(&sc);
    }
    skl2_map_free(&consts);
    skl2_map_free(&globals_ok);
    skl2_map_free(&out_decls);
}

void skl2_check_anti_slop(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, int allow_unused_lib)
{
    check_hygiene(a, err, unit);
    check_ternary_and_macros(a, err, unit);
    Skl2Vec dup_vec;
    skl2_vec_init(&dup_vec);
    Skl2Map all_calls, used_tpl, dummy_refs;
    skl2_map_init(&all_calls);
    skl2_map_init(&used_tpl);
    skl2_map_init(&dummy_refs);
    for (size_t i = 0u; i < unit->instantiations.len; ++i)
    {
        Skl2InstDef *inst = (Skl2InstDef *)unit->instantiations.items[i];
        skl2_map_set(&used_tpl, inst->tpl_name, (void *)1);
    }
    for (size_t i = 0u; i < unit->macros.len; ++i)
    {
        const char *mn = unit->macros.order[i];
        Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
        int ccn = 0, depth = 0;
        ccn_and_depth(&md->body, 0, &ccn, &depth);
        if ((unsigned)(ccn + 1) > SKL2_MAX_CCN || (unsigned)depth > SKL2_MAX_NESTING)
            skl2_fail(err, "E_COMPLEXITY", md->file, md->line, "macro %s has CCN=%d (max %u) and nesting=%d (max %u)", mn, ccn + 1, SKL2_MAX_CCN, depth, SKL2_MAX_NESTING);
        Skl2Map mp;
        skl2_map_init(&mp);
        for (size_t p = 0u; p < md->param_count; ++p) skl2_map_set(&mp, md->params[p], (void *)1);
        char *owner = skl2_arena_sprintf(a, "macro %s", mn);
        check_dead_locals(err, &md->body, owner, md->file, &mp);
        skl2_map_free(&mp);
        DupItem *di = (DupItem *)skl2_arena_alloc(a, sizeof(DupItem));
        di->owner = owner; di->file = md->file; di->stmts = &md->body;
        skl2_vec_push(&dup_vec, di);
        collect_refs_and_calls(&md->body, &dummy_refs, &all_calls);
    }
    for (size_t pass = 0u; pass < 2u; ++pass)
    {
        size_t n = pass == 0u ? unit->templates.len : unit->kernels.len;
        for (size_t i = 0u; i < n; ++i)
        {
            Skl2KernelDef *k = pass == 0u
                ? (Skl2KernelDef *)skl2_map_get(&unit->templates, unit->templates.order[i])
                : (Skl2KernelDef *)unit->kernels.items[i];
            size_t sc = count_stmts(&k->body);
            if (sc > SKL2_MAX_KERNEL_STMTS)
                skl2_fail(err, "E_KERNEL_TOO_LONG", k->file, k->line, "kernel %s has %zu statements (max %u); compose with macro/codec/epilogue", k->name, sc, SKL2_MAX_KERNEL_STMTS);
            int ccn = 0, depth = 0;
            ccn_and_depth(&k->body, 0, &ccn, &depth);
            if ((unsigned)(ccn + 1) > SKL2_MAX_CCN || (unsigned)depth > SKL2_MAX_NESTING)
                skl2_fail(err, "E_COMPLEXITY", k->file, k->line, "kernel %s has CCN=%d (max %u) and nesting=%d (max %u)", k->name, ccn + 1, SKL2_MAX_CCN, depth, SKL2_MAX_NESTING);
            char *owner = skl2_arena_sprintf(a, "kernel %s", k->name);
            check_dead_locals(err, &k->body, owner, k->file, NULL);
            check_pdl(err, k, &unit->macros);
            collect_refs_and_calls(&k->body, &dummy_refs, &all_calls);
            DupItem *di = (DupItem *)skl2_arena_alloc(a, sizeof(DupItem));
            di->owner = owner; di->file = k->file; di->stmts = &k->body;
            skl2_vec_push(&dup_vec, di);
        }
    }
    DupItem *darr = dup_vec.len > 0u ? (DupItem *)skl2_arena_alloc(a, dup_vec.len * sizeof(DupItem)) : NULL;
    for (size_t i = 0u; i < dup_vec.len; ++i) darr[i] = *(DupItem *)dup_vec.items[i];
    check_dup_subtrees(a, err, darr, dup_vec.len, SKL2_DUP_WINDOW, 1);
    if (!allow_unused_lib)
    {
        for (size_t i = 0u; i < unit->macros.len; ++i)
        {
            const char *mn = unit->macros.order[i];
            Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&unit->macros, mn);
            if (!skl2_map_has(&all_calls, mn) && !md->attrs.has_export)
                skl2_fail(err, "E_DEAD_CODE", md->file, md->line, "unused macro '%s'", mn);
        }
        for (size_t i = 0u; i < unit->templates.len; ++i)
        {
            const char *tn = unit->templates.order[i];
            Skl2KernelDef *k = (Skl2KernelDef *)skl2_map_get(&unit->templates, tn);
            if (!skl2_map_has(&used_tpl, tn) && !k->attrs.has_export)
                skl2_fail(err, "E_DEAD_CODE", k->file, k->line, "uninstantiated template kernel '%s'", tn);
        }
        for (size_t i = 0u; i < unit->kernels.len; ++i)
        {
            Skl2KernelDef *k = (Skl2KernelDef *)unit->kernels.items[i];
            if (k->is_private)
                skl2_fail(err, "E_DEAD_CODE", k->file, k->line, "uninstantiated private kernel '%s'", k->name);
        }
    }
    skl2_vec_free(&dup_vec);
    skl2_map_free(&all_calls);
    skl2_map_free(&used_tpl);
    skl2_map_free(&dummy_refs);
}

static void walk_dir_skl2(Skl2Arena *a, const char *dir, Skl2Vec *out)
{
    DIR *dp = opendir(dir);
    if (dp == NULL) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL)
    {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char *full = skl2_arena_sprintf(a, "%s/%s", dir, de->d_name);
        struct stat st;
        if (stat(full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) walk_dir_skl2(a, full, out);
        else if (S_ISREG(st.st_mode))
        {
            size_t n = strlen(de->d_name);
            if (n > 5u && strcmp(de->d_name + n - 5u, ".skl2") == 0)
                skl2_vec_push(out, full);
        }
    }
    closedir(dp);
}

typedef struct PairCount
{
    const char *pair;
    size_t count;
} PairCount;

static int cmp_pair_desc(const void *a, const void *b)
{
    const PairCount *pa = (const PairCount *)a;
    const PairCount *pb = (const PairCount *)b;
    if (pa->count != pb->count) return pa->count > pb->count ? -1 : 1;
    return strcmp(pa->pair, pb->pair);
}

static void json_escape(Skl2Buf *out, const char *s)
{
    skl2_buf_push_u8(out, '"');
    for (const char *p = s; p != NULL && *p != '\0'; ++p)
    {
        if (*p == '"' || *p == '\\') { skl2_buf_push_u8(out, '\\'); skl2_buf_push_u8(out, (uint8_t)*p); }
        else if (*p == '\n') skl2_buf_puts(out, "\\n");
        else if (*p == '\r') skl2_buf_puts(out, "\\r");
        else if (*p == '\t') skl2_buf_puts(out, "\\t");
        else skl2_buf_push_u8(out, (uint8_t)*p);
    }
    skl2_buf_push_u8(out, '"');
}

void skl2_audit_repo(Skl2Arena *a, Skl2Err *err, const char *root_dir, Skl2Buf *out_json)
{
    static const char *const kModelPfx[] = {
        "dsv41_", "k3_", "glm5next_", "glm52_", "ling_", "gemma4_", "hy4_", "mimo26_", "motif_"
    };
    Skl2Vec paths, items, model_files;
    skl2_vec_init(&paths);
    skl2_vec_init(&items);
    skl2_vec_init(&model_files);
    walk_dir_skl2(a, root_dir, &paths);
    if (paths.len > 1u) qsort(paths.items, paths.len, sizeof(void *), str_cmp_ptr);
    size_t total_lines = 0u;
    size_t root_len = strlen(root_dir);
    while (root_len > 0u && root_dir[root_len - 1u] == '/') root_len--;
    for (size_t i = 0u; i < paths.len; ++i)
    {
        const char *p = (const char *)paths.items[i];
        FILE *f = fopen(p, "rb");
        if (f == NULL) continue;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        size_t n = sz > 0 ? (size_t)sz : 0u;
        char *txt = (char *)malloc(n + 1u);
        if (n > 0u && fread(txt, 1u, n, f) != n) { free(txt); fclose(f); continue; }
        txt[n] = '\0';
        fclose(f);
        size_t nl = 0u;
        for (size_t k = 0u; k < n; ++k) if (txt[k] == '\n') nl++;
        if (n > 0u && txt[n - 1u] != '\n') nl++;
        total_lines += nl;
        const char *rel = (strlen(p) > root_len && p[root_len] == '/') ? p + root_len + 1u : p;
        const char *base = strrchr(p, '/');
        base = base != NULL ? base + 1 : p;
        for (size_t mp = 0u; mp < sizeof(kModelPfx) / sizeof(kModelPfx[0]); ++mp)
        {
            if (str_starts_with(base, kModelPfx[mp]))
            {
                skl2_vec_push(&model_files, (void *)rel);
                break;
            }
        }
        Skl2Unit *u = skl2_parse_file(a, err, txt, p);
        free(txt);
        for (size_t m = 0u; m < u->macros.len; ++m)
        {
            Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(&u->macros, u->macros.order[m]);
            DupItem *di = (DupItem *)skl2_arena_alloc(a, sizeof(DupItem));
            di->owner = skl2_arena_sprintf(a, "macro %s", md->name);
            di->file = rel;
            di->stmts = &md->body;
            skl2_vec_push(&items, di);
        }
        for (size_t t = 0u; t < u->templates.len; ++t)
        {
            Skl2KernelDef *kd = (Skl2KernelDef *)skl2_map_get(&u->templates, u->templates.order[t]);
            DupItem *di = (DupItem *)skl2_arena_alloc(a, sizeof(DupItem));
            di->owner = skl2_arena_sprintf(a, "kernel %s", kd->name);
            di->file = rel;
            di->stmts = &kd->body;
            skl2_vec_push(&items, di);
        }
        for (size_t k = 0u; k < u->kernels.len; ++k)
        {
            Skl2KernelDef *kd = (Skl2KernelDef *)u->kernels.items[k];
            DupItem *di = (DupItem *)skl2_arena_alloc(a, sizeof(DupItem));
            di->owner = skl2_arena_sprintf(a, "kernel %s", kd->name);
            di->file = rel;
            di->stmts = &kd->body;
            skl2_vec_push(&items, di);
        }
    }
    Skl2Map seen, dup_pairs;
    skl2_map_init(&seen);
    skl2_map_init(&dup_pairs);
    size_t dup_total = 0u, dup_cross = 0u;
    for (size_t ii = 0u; ii < items.len; ++ii)
    {
        DupItem *di = (DupItem *)items.items[ii];
        Skl2Vec flat;
        skl2_vec_init(&flat);
        flat_stmts(di->stmts, &flat);
        if (flat.len >= SKL2_DUP_WINDOW)
        {
            for (size_t i = 0u; i + SKL2_DUP_WINDOW <= flat.len; ++i)
            {
                Skl2Map vmap;
                skl2_map_init(&vmap);
                Skl2Buf nb;
                skl2_buf_init(&nb);
                for (size_t w = 0u; w < SKL2_DUP_WINDOW; ++w)
                {
                    if (w > 0u) skl2_buf_push_u8(&nb, '\n');
                    norm_stmt(a, (const Skl2Stmt *)flat.items[i + w], &vmap, 1, &nb);
                }
                char hex[SKL2_SHA256_HEX_LEN];
                skl2_sha256_hex(nb.data != NULL ? nb.data : (const uint8_t *)"", nb.len, hex);
                hex[16] = '\0';
                skl2_buf_free(&nb);
                skl2_map_free(&vmap);
                DupSeen *prev = (DupSeen *)skl2_map_get(&seen, hex);
                if (prev != NULL)
                {
                    size_t diff = i > prev->idx ? i - prev->idx : prev->idx - i;
                    if (strcmp(prev->owner, di->owner) != 0 || diff >= SKL2_DUP_WINDOW)
                    {
                        dup_total++;
                        if (strcmp(prev->file, di->file) != 0) dup_cross++;
                        const char *f1 = strcmp(prev->file, di->file) <= 0 ? prev->file : di->file;
                        const char *f2 = strcmp(prev->file, di->file) <= 0 ? di->file : prev->file;
                        char *pair = skl2_arena_sprintf(a, "%s <-> %s", f1, f2);
                        size_t *cnt = (size_t *)skl2_map_get(&dup_pairs, pair);
                        if (cnt == NULL)
                        {
                            cnt = (size_t *)skl2_arena_alloc(a, sizeof(size_t));
                            skl2_map_set(&dup_pairs, pair, cnt);
                        }
                        (*cnt)++;
                    }
                }
                else
                {
                    DupSeen *ds = (DupSeen *)skl2_arena_alloc(a, sizeof(DupSeen));
                    ds->owner = di->owner; ds->file = di->file; ds->idx = i;
                    skl2_map_set(&seen, skl2_arena_strdup(a, hex), ds);
                }
            }
        }
        skl2_vec_free(&flat);
    }
    PairCount *pcs = dup_pairs.len > 0u ? (PairCount *)skl2_arena_alloc(a, dup_pairs.len * sizeof(PairCount)) : NULL;
    for (size_t i = 0u; i < dup_pairs.len; ++i)
    {
        pcs[i].pair = dup_pairs.order[i];
        pcs[i].count = *(size_t *)skl2_map_get(&dup_pairs, dup_pairs.order[i]);
    }
    if (dup_pairs.len > 1u) qsort(pcs, dup_pairs.len, sizeof(PairCount), cmp_pair_desc);
    if (model_files.len > 1u) qsort(model_files.items, model_files.len, sizeof(void *), str_cmp_ptr);
    skl2_buf_printf(out_json, "{\n  \"dup_cross\": %zu,\n  \"dup_total\": %zu,\n  \"files\": %zu,\n  \"model_files\": [", dup_cross, dup_total, paths.len);
    for (size_t i = 0u; i < model_files.len; ++i)
    {
        skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
        json_escape(out_json, (const char *)model_files.items[i]);
    }
    skl2_buf_puts(out_json, model_files.len > 0u ? "\n  ],\n" : "],\n");
    skl2_buf_puts(out_json, "  \"top_dup_pairs\": [");
    size_t top_n = dup_pairs.len < 12u ? dup_pairs.len : 12u;
    for (size_t i = 0u; i < top_n; ++i)
    {
        skl2_buf_puts(out_json, i == 0u ? "\n    [\n      " : ",\n    [\n      ");
        json_escape(out_json, pcs[i].pair);
        skl2_buf_printf(out_json, ",\n      %zu\n    ]", pcs[i].count);
    }
    skl2_buf_puts(out_json, top_n > 0u ? "\n  ],\n" : "],\n");
    skl2_buf_printf(out_json, "  \"total_lines\": %zu\n}\n", total_lines);
    skl2_vec_free(&paths);
    skl2_vec_free(&items);
    skl2_vec_free(&model_files);
    skl2_map_free(&seen);
    skl2_map_free(&dup_pairs);
}

static int is_policy_var(const char *s)
{
    static const char *const kVars[] = {
        "msg_bytes", "ranks", "topology", "batch", "mixer", "head_codec", "fuse_rope", "fuse_residual"
    };
    return is_in_list(s, kVars, sizeof(kVars) / sizeof(kVars[0]));
}

static int is_policy_bin_op(const char *s)
{
    static const char *const kOps[] = {
        "&&", "||", "==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "&", "|", "^", "<<", ">>"
    };
    return is_in_list(s, kOps, sizeof(kOps) / sizeof(kOps[0]));
}

static int is_policy_un_op(const char *s)
{
    return strcmp(s, "-") == 0 || strcmp(s, "!") == 0 || strcmp(s, "~") == 0;
}

static char *policy_c_expr(Skl2Arena *a, Skl2Err *err, const Skl2Expr *e, Skl2Vec *params, Skl2Vec *tags, const char *file, int line)
{
    if (e->kind == EXPR_INT)
        return skl2_arena_sprintf(a, "%" PRId64 "u", e->ival);
    if (e->kind == EXPR_STR)
    {
        char cid[128];
        skl2_cid_upper(e->sval, cid, sizeof(cid));
        char *tag = skl2_arena_sprintf(a, "SKL2_TAG_%s", cid);
        int found = 0;
        for (size_t i = 0u; i < tags->len; ++i)
        {
            if (strcmp((const char *)tags->items[i], tag) == 0) { found = 1; break; }
        }
        if (!found) skl2_vec_push(tags, tag);
        return tag;
    }
    if (e->kind == EXPR_IDENT)
    {
        if (!is_policy_var(e->sval))
            skl2_fail(err, "E_POLICY_EXPR", file, line, "unknown policy variable '%s'", e->sval);
        int found = 0;
        for (size_t i = 0u; i < params->len; ++i)
        {
            if (strcmp((const char *)params->items[i], e->sval) == 0) { found = 1; break; }
        }
        if (!found) skl2_vec_push(params, (void *)e->sval);
        return skl2_arena_strdup(a, e->sval);
    }
    if (e->kind == EXPR_UN)
    {
        if (!is_policy_un_op(e->op))
            skl2_fail(err, "E_POLICY_EXPR", file, line, "unsupported unary op '%s' in policy expression", e->op);
        char *sub = policy_c_expr(a, err, e->a, params, tags, file, line);
        return skl2_arena_sprintf(a, "(%s%s)", e->op, sub);
    }
    if (e->kind == EXPR_BIN)
    {
        if (!is_policy_bin_op(e->op))
            skl2_fail(err, "E_POLICY_EXPR", file, line, "unsupported binary op '%s' in policy expression", e->op);
        char *l = policy_c_expr(a, err, e->a, params, tags, file, line);
        char *r = policy_c_expr(a, err, e->b, params, tags, file, line);
        return skl2_arena_sprintf(a, "(%s %s %s)", l, e->op, r);
    }
    skl2_fail(err, "E_POLICY_EXPR", file, line, "unsupported policy expression kind");
    return "";
}

static void kv_block_to_meta_dict(Skl2Arena *a, const char *name, const Skl2KvBlock *blk, Skl2Map *out_dict)
{
    skl2_map_init(out_dict);
    for (size_t i = 0u; i < blk->fields.len; ++i)
    {
        const char *fk = blk->fields.order[i];
        if (fk[0] == '_') continue;
        Skl2KvVal *fv = (Skl2KvVal *)skl2_map_get(&blk->fields, fk);
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        if (fv->kind == KV_INT) { mv->kind = META_INT; mv->ival = fv->ival; }
        else if (fv->kind == KV_BOOL) { mv->kind = META_INT; mv->ival = fv->bval; }
        else if (fv->kind == KV_FLOAT) { mv->kind = META_FLOAT; mv->fval = fv->fval; }
        else if (fv->kind == KV_STR) { mv->kind = META_STR; mv->sval = fv->sval; }
        else continue;
        skl2_map_set(out_dict, fk, mv);
    }
    Skl2MetaVal *nm = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
    nm->kind = META_STR;
    nm->sval = name;
    skl2_map_set(out_dict, "name", nm);
}

static void resolve_consts(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, Skl2Map *env)
{
    skl2_map_init(env);
    for (size_t i = 0u; i < unit->codecs.len; ++i)
    {
        const char *k = unit->codecs.order[i];
        Skl2KvBlock *blk = (Skl2KvBlock *)skl2_map_get(&unit->codecs, k);
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv->kind = META_DICT;
        mv->dict = (Skl2Map *)skl2_arena_alloc(a, sizeof(Skl2Map));
        kv_block_to_meta_dict(a, k, blk, mv->dict);
        skl2_map_set(env, k, mv);
    }
    for (size_t i = 0u; i < unit->epilogues.len; ++i)
    {
        const char *k = unit->epilogues.order[i];
        Skl2KvBlock *blk = (Skl2KvBlock *)skl2_map_get(&unit->epilogues, k);
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv->kind = META_DICT;
        mv->dict = (Skl2Map *)skl2_arena_alloc(a, sizeof(Skl2Map));
        kv_block_to_meta_dict(a, k, blk, mv->dict);
        skl2_map_set(env, k, mv);
    }
    for (size_t i = 0u; i < unit->consts.len; ++i)
    {
        const char *nm = unit->consts.order[i];
        Skl2ConstDef *cd = (Skl2ConstDef *)skl2_map_get(&unit->consts, nm);
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        char ebuf[256];
        if (!skl2_eval_meta(a, cd->expr, env, mv, ebuf, sizeof(ebuf)))
            skl2_fail(err, "E_CONST", cd->file, cd->line, "cannot evaluate const %s: %s", nm, ebuf);
        skl2_map_set(env, nm, mv);
    }
}

typedef struct Expander
{
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2Map *macros;
    Skl2Map *env;
    const char *file;
    uint32_t uid;
    Skl2Map reg_arrays;
    const char *mstack[64];
    size_t mdepth;
} Expander;

static Skl2Expr *make_int_expr(Skl2Arena *a, int64_t v)
{
    Skl2Expr *e = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
    e->kind = EXPR_INT;
    e->ival = v;
    return e;
}

static Skl2Expr *make_meta_int_expr(Skl2Arena *a, const Skl2MetaVal *mv)
{
    Skl2Expr *e = make_int_expr(a, mv->ival);
    e->is_u64 = mv->is_u64;
    return e;
}

static Skl2Expr *make_float_expr(Skl2Arena *a, double v)
{
    Skl2Expr *e = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
    e->kind = EXPR_FLOAT;
    e->fval = v;
    return e;
}

static Skl2Expr *make_str_expr(Skl2Arena *a, const char *s)
{
    Skl2Expr *e = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
    e->kind = EXPR_STR;
    e->sval = s;
    return e;
}

static Skl2Expr *make_ident_expr(Skl2Arena *a, const char *s)
{
    Skl2Expr *e = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
    e->kind = EXPR_IDENT;
    e->sval = s;
    return e;
}

static Skl2Expr *make_bin_expr(Skl2Arena *a, const char *op, Skl2Expr *l, Skl2Expr *r)
{
    Skl2Expr *e = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
    e->kind = EXPR_BIN;
    e->op = op;
    e->a = l;
    e->b = r;
    return e;
}

static Skl2Expr *sub_expr(Expander *ex, const Skl2Expr *e, const Skl2Map *rename, int line)
{
    if (e == NULL) return NULL;
    Skl2Arena *a = ex->a;
    if (e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR)
    {
        Skl2Expr *c = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
        *c = *e;
        return c;
    }
    if (e->kind == EXPR_IDENT)
    {
        Skl2Expr *rep = (Skl2Expr *)skl2_map_get(rename, e->sval);
        if (rep != NULL) return rep;
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_map_get(ex->env, e->sval);
        if (mv != NULL && mv->kind == META_INT) return make_meta_int_expr(a, mv);
        if (mv != NULL && mv->kind == META_FLOAT) return make_float_expr(a, mv->fval);
        return make_ident_expr(a, e->sval);
    }
    if (e->kind == EXPR_FIELD)
    {
        Skl2Expr *out = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
        out->kind = EXPR_FIELD;
        out->a = sub_expr(ex, e->a, rename, line);
        out->sval = e->sval;
        Skl2MetaVal mv;
        if (skl2_try_eval_meta(a, out, ex->env, &mv))
        {
            if (mv.kind == META_INT) return make_meta_int_expr(a, &mv);
            if (mv.kind == META_FLOAT) return make_float_expr(a, mv.fval);
            if (mv.kind == META_STR) return make_str_expr(a, mv.sval);
        }
        return out;
    }
    Skl2Expr *out = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
    if (e->kind == EXPR_UN)
    {
        out->kind = EXPR_UN;
        out->op = e->op;
        out->a = sub_expr(ex, e->a, rename, line);
    }
    else if (e->kind == EXPR_BIN)
    {
        out->kind = EXPR_BIN;
        out->op = e->op;
        out->a = sub_expr(ex, e->a, rename, line);
        out->b = sub_expr(ex, e->b, rename, line);
    }
    else if (e->kind == EXPR_TERNARY)
    {
        Skl2Expr *c = sub_expr(ex, e->a, rename, line);
        Skl2MetaVal cv;
        if (skl2_try_eval_meta(a, c, ex->env, &cv))
        {
            int truthy = (cv.kind == META_INT && cv.ival != 0) || (cv.kind == META_FLOAT && cv.fval != 0.0) || (cv.kind == META_STR && cv.sval[0] != '\0');
            return sub_expr(ex, truthy ? e->b : e->c, rename, line);
        }
        out->kind = EXPR_TERNARY;
        out->a = c;
        out->b = sub_expr(ex, e->b, rename, line);
        out->c = sub_expr(ex, e->c, rename, line);
        return out;
    }
    else if (e->kind == EXPR_CALL)
    {
        out->kind = EXPR_CALL;
        out->sval = e->sval;
        out->arg_count = e->arg_count;
        if (e->arg_count > 0u)
        {
            out->args = (Skl2Expr **)skl2_arena_alloc(a, e->arg_count * sizeof(Skl2Expr *));
            for (size_t i = 0u; i < e->arg_count; ++i)
                out->args[i] = sub_expr(ex, e->args[i], rename, line);
        }
    }
    else if (e->kind == EXPR_INDEX)
    {
        Skl2Expr *base = sub_expr(ex, e->a, rename, line);
        Skl2Expr *idx = sub_expr(ex, e->b, rename, line);
        if (base->kind == EXPR_IDENT && skl2_map_has(&ex->reg_arrays, base->sval))
        {
            Skl2MetaVal iv;
            if (!skl2_try_eval_meta(a, idx, ex->env, &iv) || iv.kind != META_INT)
                skl2_fail(ex->err, "E_CONST", ex->file, line, "register array %s index must be compile-time integer constant", base->sval);
            return make_ident_expr(a, skl2_arena_sprintf(a, "%s__%" PRId64, base->sval, iv.ival));
        }
        out->kind = EXPR_INDEX;
        out->a = base;
        out->b = idx;
    }
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(a, out, ex->env, &mv))
    {
        if (mv.kind == META_INT) return make_meta_int_expr(a, &mv);
        if (mv.kind == META_FLOAT) return make_float_expr(a, mv.fval);
    }
    return out;
}

static const char *ren_name(const Skl2Map *rename, const char *nm)
{
    Skl2Expr *rep = (Skl2Expr *)skl2_map_get(rename, nm);
    if (rep != NULL && rep->kind == EXPR_IDENT) return rep->sval;
    return nm;
}

static void sl_append(Skl2StmtList *dst, Skl2Stmt *st)
{
    if (dst->len >= dst->cap)
    {
        size_t ncap = dst->cap > 0u ? dst->cap + dst->cap : 8u;
        Skl2Stmt **ni = (Skl2Stmt **)realloc(dst->items, ncap * sizeof(Skl2Stmt *));
        if (ni == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
        dst->items = ni;
        dst->cap = ncap;
    }
    dst->items[dst->len++] = st;
}

static void sl_extend(Skl2StmtList *dst, const Skl2StmtList *src)
{
    for (size_t i = 0u; i < src->len; ++i) sl_append(dst, src->items[i]);
}

static void collect_locals(const Skl2StmtList *stmts, Skl2Map *out)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_DECL || st->kind == STMT_REG_ARRAY || st->kind == STMT_SHARED)
            skl2_map_set(out, st->name, (void *)1);
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            collect_locals(&st->body, out);
            collect_locals(&st->else_body, out);
        }
        else if (st->kind == STMT_WHILE || st->kind == STMT_UNROLL)
            collect_locals(&st->body, out);
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            skl2_map_set(out, st->name, (void *)1);
            collect_locals(&st->body, out);
        }
    }
}

static int has_macro_or_constexpr(Expander *ex, const Skl2StmtList *stmts)
{
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        if (st->kind == STMT_IF_CONSTEXPR) return 1;
        if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(ex->macros, st->e1->sval)) return 1;
        if ((st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) &&
            (has_macro_or_constexpr(ex, &st->body) || has_macro_or_constexpr(ex, &st->else_body))) return 1;
        if ((st->kind == STMT_WHILE || st->kind == STMT_UNROLL || st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR) &&
            has_macro_or_constexpr(ex, &st->body)) return 1;
    }
    return 0;
}

static Skl2StmtList lower_cond_if(Expander *ex, Skl2Expr *cond, Skl2StmtList tb, Skl2StmtList eb, int ln);

static Skl2StmtList lower_short_circuit_flag(Expander *ex, Skl2Expr *cond, const char *flag_name, int ln)
{
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "&&") == 0)
    {
        Skl2StmtList sub = lower_short_circuit_flag(ex, cond->b, flag_name, ln);
        Skl2StmtList empty; memset(&empty, 0, sizeof(empty));
        return lower_cond_if(ex, cond->a, sub, empty, ln);
    }
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "||") == 0)
    {
        Skl2StmtList out = lower_short_circuit_flag(ex, cond->a, flag_name, ln);
        Skl2StmtList sub = lower_short_circuit_flag(ex, cond->b, flag_name, ln);
        Skl2StmtList empty; memset(&empty, 0, sizeof(empty));
        Skl2Expr *eq0 = make_bin_expr(ex->a, "==", make_ident_expr(ex->a, flag_name), make_int_expr(ex->a, 0));
        Skl2StmtList part2 = lower_cond_if(ex, eq0, sub, empty, ln);
        sl_extend(&out, &part2);
        free(part2.items);
        return out;
    }
    Skl2Stmt *asg = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
    asg->kind = STMT_ASSIGN; asg->line = ln; asg->op = "=";
    asg->e1 = make_ident_expr(ex->a, flag_name);
    asg->e2 = make_int_expr(ex->a, 1);
    Skl2Stmt *ifs = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
    ifs->kind = STMT_IF; ifs->line = ln; ifs->e1 = cond;
    sl_append(&ifs->body, asg);
    Skl2StmtList out; memset(&out, 0, sizeof(out));
    sl_append(&out, ifs);
    return out;
}

static Skl2StmtList lower_cond_if(Expander *ex, Skl2Expr *cond, Skl2StmtList tb, Skl2StmtList eb, int ln)
{
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "&&") == 0 && eb.len == 0u)
    {
        Skl2StmtList empty; memset(&empty, 0, sizeof(empty));
        Skl2StmtList inner = lower_cond_if(ex, cond->b, tb, empty, ln);
        return lower_cond_if(ex, cond->a, inner, empty, ln);
    }
    if (cond->kind == EXPR_BIN && strcmp(cond->op, "||") == 0 && eb.len == 0u &&
        tb.len > 0u && tb.len <= 3u && tb.items[tb.len - 1u]->kind == STMT_RETURN)
    {
        Skl2StmtList empty; memset(&empty, 0, sizeof(empty));
        Skl2StmtList tb2; memset(&tb2, 0, sizeof(tb2));
        sl_extend(&tb2, &tb);
        Skl2StmtList p1 = lower_cond_if(ex, cond->a, tb, empty, ln);
        Skl2StmtList p2 = lower_cond_if(ex, cond->b, tb2, empty, ln);
        sl_extend(&p1, &p2);
        free(p2.items);
        return p1;
    }
    if (cond->kind == EXPR_BIN && (strcmp(cond->op, "&&") == 0 || strcmp(cond->op, "||") == 0))
    {
        ex->uid++;
        char *fn = skl2_arena_sprintf(ex->a, "__sc_%u", ex->uid);
        Skl2Stmt *decl = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
        decl->kind = STMT_DECL; decl->line = ln; decl->storage = "reg"; decl->vtype = "u32"; decl->name = fn;
        decl->e1 = make_int_expr(ex->a, 0);
        Skl2StmtList out; memset(&out, 0, sizeof(out));
        sl_append(&out, decl);
        Skl2StmtList fl = lower_short_circuit_flag(ex, cond, fn, ln);
        sl_extend(&out, &fl);
        free(fl.items);
        Skl2Stmt *ifs = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
        ifs->kind = STMT_IF; ifs->line = ln;
        ifs->e1 = make_bin_expr(ex->a, "!=", make_ident_expr(ex->a, fn), make_int_expr(ex->a, 0));
        ifs->body = tb;
        ifs->else_body = eb;
        sl_append(&out, ifs);
        return out;
    }
    Skl2Stmt *ifs = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
    ifs->kind = STMT_IF; ifs->line = ln; ifs->e1 = cond; ifs->body = tb; ifs->else_body = eb;
    Skl2StmtList out; memset(&out, 0, sizeof(out));
    sl_append(&out, ifs);
    return out;
}

static void lower_loop_cond(Expander *ex, Skl2Expr **cond_io, Skl2StmtList *body_io, int ln)
{
    Skl2Expr *cond = *cond_io;
    if (cond->kind != EXPR_BIN || (strcmp(cond->op, "&&") != 0 && strcmp(cond->op, "||") != 0)) return;
    ex->uid++;
    char *fn = skl2_arena_sprintf(ex->a, "__sc_%u", ex->uid);
    Skl2Stmt *decl = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
    decl->kind = STMT_DECL; decl->line = ln; decl->storage = "reg"; decl->vtype = "u32"; decl->name = fn;
    decl->e1 = make_int_expr(ex->a, 0);
    Skl2Stmt *brk = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
    brk->kind = STMT_BREAK; brk->line = ln;
    Skl2Stmt *ifs = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
    ifs->kind = STMT_IF; ifs->line = ln;
    ifs->e1 = make_bin_expr(ex->a, "==", make_ident_expr(ex->a, fn), make_int_expr(ex->a, 0));
    sl_append(&ifs->body, brk);
    Skl2StmtList nb; memset(&nb, 0, sizeof(nb));
    sl_append(&nb, decl);
    Skl2StmtList fl = lower_short_circuit_flag(ex, cond, fn, ln);
    sl_extend(&nb, &fl);
    free(fl.items);
    sl_append(&nb, ifs);
    sl_extend(&nb, body_io);
    free(body_io->items);
    *body_io = nb;
    *cond_io = make_int_expr(ex->a, 1);
}

static Skl2StmtList expand_stmts(Expander *ex, const Skl2StmtList *stmts, const Skl2Map *rename)
{
    Skl2StmtList out;
    memset(&out, 0, sizeof(out));
    for (size_t i = 0u; i < stmts->len; ++i)
    {
        const Skl2Stmt *st = stmts->items[i];
        int ln = st->line;
        if (st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL && skl2_map_has(ex->macros, st->e1->sval))
        {
            const char *mn = st->e1->sval;
            for (size_t d = 0u; d < ex->mdepth; ++d)
            {
                if (strcmp(ex->mstack[d], mn) == 0)
                    skl2_fail(ex->err, "E_MACRO_RECURSION", ex->file, ln, "recursive macro expansion: %s", mn);
            }
            Skl2MacroDef *md = (Skl2MacroDef *)skl2_map_get(ex->macros, mn);
            if (st->e1->arg_count != md->param_count)
                skl2_fail(ex->err, "E_MACRO_ARITY", ex->file, ln, "macro %s expects %zu args, got %zu", mn, md->param_count, st->e1->arg_count);
            ex->uid++;
            Skl2Map sub_ren;
            skl2_map_init(&sub_ren);
            for (size_t r = 0u; r < rename->len; ++r)
                skl2_map_set(&sub_ren, rename->order[r], skl2_map_get(rename, rename->order[r]));
            for (size_t p = 0u; p < md->param_count; ++p)
                skl2_map_set(&sub_ren, md->params[p], sub_expr(ex, st->e1->args[p], rename, ln));
            Skl2Map m_locals;
            skl2_map_init(&m_locals);
            collect_locals(&md->body, &m_locals);
            for (size_t l = 0u; l < m_locals.len; ++l)
            {
                const char *loc = m_locals.order[l];
                int is_p = 0;
                for (size_t p = 0u; p < md->param_count; ++p)
                    if (strcmp(loc, md->params[p]) == 0) { is_p = 1; break; }
                if (!is_p)
                    skl2_map_set(&sub_ren, loc, make_ident_expr(ex->a, skl2_arena_sprintf(ex->a, "__m%u_%s", ex->uid, loc)));
            }
            skl2_map_free(&m_locals);
            if (ex->mdepth >= 63u) skl2_fail(ex->err, "E_MACRO_RECURSION", ex->file, ln, "macro recursion too deep");
            ex->mstack[ex->mdepth++] = mn;
            Skl2StmtList sub = expand_stmts(ex, &md->body, &sub_ren);
            ex->mdepth--;
            skl2_map_free(&sub_ren);
            sl_extend(&out, &sub);
            free(sub.items);
        }
        else if (st->kind == STMT_SHARED)
        {
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
            ns->kind = STMT_SHARED; ns->line = ln; ns->vtype = st->vtype;
            ns->name = ren_name(rename, st->name);
            ns->e1 = sub_expr(ex, st->e1, rename, ln);
            sl_append(&out, ns);
        }
        else if (st->kind == STMT_REG_ARRAY)
        {
            const char *nm = ren_name(rename, st->name);
            Skl2Expr *sze = sub_expr(ex, st->e1, rename, ln);
            Skl2MetaVal mv;
            char ebuf[256];
            if (!skl2_eval_meta(ex->a, sze, ex->env, &mv, ebuf, sizeof(ebuf)) || mv.kind != META_INT)
                skl2_fail(ex->err, "E_CONST", ex->file, ln, "register array %s size must be compile-time constant: %s", nm, ebuf);
            int64_t *nptr = (int64_t *)skl2_arena_alloc(ex->a, sizeof(int64_t));
            *nptr = mv.ival;
            skl2_map_set(&ex->reg_arrays, nm, nptr);
            for (int64_t k = 0; k < mv.ival; ++k)
            {
                Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
                ns->kind = STMT_DECL; ns->line = ln; ns->storage = st->storage; ns->vtype = st->vtype;
                ns->name = skl2_arena_sprintf(ex->a, "%s__%" PRId64, nm, k);
                ns->e1 = NULL;
                sl_append(&out, ns);
            }
        }
        else if (st->kind == STMT_DECL)
        {
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
            ns->kind = STMT_DECL; ns->line = ln; ns->storage = st->storage; ns->vtype = st->vtype;
            ns->name = ren_name(rename, st->name);
            ns->e1 = st->e1 != NULL ? sub_expr(ex, st->e1, rename, ln) : NULL;
            sl_append(&out, ns);
        }
        else if (st->kind == STMT_RETURN || st->kind == STMT_BREAK)
        {
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
            ns->kind = st->kind; ns->line = ln;
            sl_append(&out, ns);
        }
        else if (st->kind == STMT_WHILE)
        {
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
            ns->kind = STMT_WHILE; ns->line = ln;
            ns->e1 = sub_expr(ex, st->e1, rename, ln);
            ns->body = expand_stmts(ex, &st->body, rename);
            lower_loop_cond(ex, &ns->e1, &ns->body, ln);
            sl_append(&out, ns);
        }
        else if (st->kind == STMT_ASSIGN)
        {
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
            ns->kind = STMT_ASSIGN; ns->line = ln; ns->op = st->op;
            ns->e1 = sub_expr(ex, st->e1, rename, ln);
            ns->e2 = sub_expr(ex, st->e2, rename, ln);
            sl_append(&out, ns);
        }
        else if (st->kind == STMT_EXPR)
        {
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
            ns->kind = STMT_EXPR; ns->line = ln;
            ns->e1 = sub_expr(ex, st->e1, rename, ln);
            sl_append(&out, ns);
        }
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
        {
            Skl2Expr *cond = sub_expr(ex, st->e1, rename, ln);
            Skl2MetaVal cv;
            if (skl2_try_eval_meta(ex->a, cond, ex->env, &cv))
            {
                int truthy = (cv.kind == META_INT && cv.ival != 0) || (cv.kind == META_FLOAT && cv.fval != 0.0);
                Skl2StmtList chosen = expand_stmts(ex, truthy ? &st->body : &st->else_body, rename);
                int has_decl = 0;
                for (size_t c = 0u; c < chosen.len; ++c)
                    if (chosen.items[c]->kind == STMT_DECL) { has_decl = 1; break; }
                if (st->kind == STMT_IF && has_decl)
                {
                    Skl2Stmt *wrap = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
                    wrap->kind = STMT_IF; wrap->line = ln; wrap->e1 = make_int_expr(ex->a, 1);
                    wrap->body = chosen;
                    sl_append(&out, wrap);
                }
                else
                {
                    sl_extend(&out, &chosen);
                    free(chosen.items);
                }
            }
            else if (st->kind == STMT_IF_CONSTEXPR)
            {
                skl2_fail(ex->err, "E_CONST", ex->file, ln, "if constexpr condition is not compile-time constant");
            }
            else
            {
                Skl2StmtList tb = expand_stmts(ex, &st->body, rename);
                Skl2StmtList eb = expand_stmts(ex, &st->else_body, rename);
                Skl2StmtList lowered = lower_cond_if(ex, cond, tb, eb, ln);
                sl_extend(&out, &lowered);
                free(lowered.items);
            }
        }
        else if (st->kind == STMT_UNROLL)
        {
            const char *var = st->name;
            Skl2Expr *se = sub_expr(ex, st->e1, rename, ln);
            Skl2Expr *ee = sub_expr(ex, st->e2, rename, ln);
            Skl2MetaVal sv, ev;
            Skl2Map sub_ren;
            skl2_map_init(&sub_ren);
            for (size_t r = 0u; r < rename->len; ++r)
            {
                if (strcmp(rename->order[r], var) != 0)
                    skl2_map_set(&sub_ren, rename->order[r], skl2_map_get(rename, rename->order[r]));
            }
            if (skl2_try_eval_meta(ex->a, se, ex->env, &sv) && skl2_try_eval_meta(ex->a, ee, ex->env, &ev) &&
                sv.kind == META_INT && ev.kind == META_INT &&
                (has_macro_or_constexpr(ex, &st->body) || ex->reg_arrays.len > 0u))
            {
                int had = skl2_map_has(ex->env, var);
                void *old = skl2_map_get(ex->env, var);
                for (int64_t iv = sv.ival; iv < ev.ival; ++iv)
                {
                    Skl2MetaVal *imv = (Skl2MetaVal *)skl2_arena_alloc(ex->a, sizeof(Skl2MetaVal));
                    imv->kind = META_INT; imv->ival = iv;
                    skl2_map_set(ex->env, var, imv);
                    Skl2StmtList ib = expand_stmts(ex, &st->body, &sub_ren);
                    int has_decl = 0;
                    for (size_t c = 0u; c < ib.len; ++c)
                        if (ib.items[c]->kind == STMT_DECL) { has_decl = 1; break; }
                    if (has_decl)
                    {
                        Skl2Stmt *wrap = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
                        wrap->kind = STMT_IF; wrap->line = ln; wrap->e1 = make_int_expr(ex->a, 1);
                        wrap->body = ib;
                        sl_append(&out, wrap);
                    }
                    else
                    {
                        sl_extend(&out, &ib);
                        free(ib.items);
                    }
                }
                if (had) skl2_map_set(ex->env, var, old);
                else skl2_map_del(ex->env, var);
            }
            else
            {
                Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
                ns->kind = STMT_UNROLL; ns->line = ln; ns->name = var; ns->e1 = se; ns->e2 = ee;
                ns->body = expand_stmts(ex, &st->body, &sub_ren);
                sl_append(&out, ns);
            }
            skl2_map_free(&sub_ren);
        }
        else if (st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR)
        {
            const char *var = st->name;
            const char *vname = ren_name(rename, var);
            Skl2Map sub_ren;
            skl2_map_init(&sub_ren);
            for (size_t r = 0u; r < rename->len; ++r)
                skl2_map_set(&sub_ren, rename->order[r], skl2_map_get(rename, rename->order[r]));
            skl2_map_set(&sub_ren, var, make_ident_expr(ex->a, vname));
            Skl2Stmt *ns = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
            ns->kind = st->kind; ns->line = ln; ns->storage = st->storage; ns->vtype = st->vtype; ns->name = vname;
            ns->e1 = sub_expr(ex, st->e1, rename, ln);
            ns->e2 = sub_expr(ex, st->e2, &sub_ren, ln);
            ns->step = (Skl2Stmt *)skl2_arena_alloc(ex->a, sizeof(Skl2Stmt));
            ns->step->kind = STMT_ASSIGN; ns->step->line = ln; ns->step->op = st->step->op;
            ns->step->e1 = sub_expr(ex, st->step->e1, &sub_ren, ln);
            ns->step->e2 = sub_expr(ex, st->step->e2, &sub_ren, ln);
            ns->body = expand_stmts(ex, &st->body, &sub_ren);
            if (st->kind == STMT_FOR) lower_loop_cond(ex, &ns->e2, &ns->body, ln);
            skl2_map_free(&sub_ren);
            sl_append(&out, ns);
        }
    }
    return out;
}

static Skl2LoweredKernel *lower_kernel(Skl2Arena *a, Skl2Err *err, const Skl2KernelDef *kdef, const char *name, Skl2Map *env, const Skl2Map *macros)
{
    Skl2LoweredKernel *lk = (Skl2LoweredKernel *)skl2_arena_alloc(a, sizeof(Skl2LoweredKernel));
    lk->name = name;
    lk->file = kdef->file;
    lk->line = kdef->line;
    lk->pdl = kdef->attrs.has_pdl;
    lk->has_cluster = kdef->attrs.has_cluster;
    for (int i = 0; i < 3; ++i) lk->cluster[i] = (uint32_t)kdef->attrs.cluster[i];
    Skl2Vec pvec;
    skl2_vec_init(&pvec);
    char ebuf[256];
    for (size_t i = 0u; i < kdef->param_count; ++i)
    {
        const Skl2ParamDef *pd = &kdef->params[i];
        if (pd->cond != NULL)
        {
            Skl2MetaVal cv;
            if (!skl2_eval_meta(a, pd->cond, env, &cv, ebuf, sizeof(ebuf)))
            {
                skl2_vec_free(&pvec);
                skl2_fail(err, "E_CONST", kdef->file, kdef->line, "kernel %s header const eval failed: %s", name, ebuf);
            }
            if ((cv.kind == META_INT && cv.ival == 0) || (cv.kind == META_FLOAT && cv.fval == 0.0)) continue;
        }
        Skl2LoweredParam *lp = (Skl2LoweredParam *)skl2_arena_alloc(a, sizeof(Skl2LoweredParam));
        lp->name = pd->name;
        lp->type = pd->type;
        lp->is_ptr = pd->is_ptr;
        lp->is_blob = pd->is_blob;
        if (pd->is_blob)
        {
            Skl2MetaVal bb, ba;
            if (!skl2_eval_meta(a, pd->blob_bytes, env, &bb, ebuf, sizeof(ebuf)) || bb.kind != META_INT ||
                !skl2_eval_meta(a, pd->blob_align, env, &ba, ebuf, sizeof(ebuf)) || ba.kind != META_INT)
            {
                skl2_vec_free(&pvec);
                skl2_fail(err, "E_CONST", kdef->file, kdef->line, "kernel %s blob param const eval failed: %s", name, ebuf);
            }
            lp->blob_bytes = (uint32_t)bb.ival;
            lp->blob_align = (uint32_t)ba.ival;
        }
        skl2_vec_push(&pvec, lp);
    }
    Skl2MetaVal bmv, rmv;
    if (!skl2_eval_meta(a, kdef->block_expr, env, &bmv, ebuf, sizeof(ebuf)) || bmv.kind != META_INT ||
        !skl2_eval_meta(a, kdef->regs_expr, env, &rmv, ebuf, sizeof(ebuf)) || rmv.kind != META_INT)
    {
        skl2_vec_free(&pvec);
        skl2_fail(err, "E_CONST", kdef->file, kdef->line, "kernel %s header const eval failed: %s", name, ebuf);
    }
    lk->block = (uint32_t)bmv.ival;
    lk->regs = (uint32_t)rmv.ival;
    lk->param_count = pvec.len;
    if (pvec.len > 0u)
    {
        lk->params = (Skl2LoweredParam *)skl2_arena_alloc(a, pvec.len * sizeof(Skl2LoweredParam));
        for (size_t i = 0u; i < pvec.len; ++i) lk->params[i] = *(Skl2LoweredParam *)pvec.items[i];
    }
    skl2_vec_free(&pvec);
    Expander ex;
    memset(&ex, 0, sizeof(ex));
    ex.a = a; ex.err = err; ex.macros = macros; ex.env = env; ex.file = kdef->file;
    skl2_map_init(&ex.reg_arrays);
    Skl2Map empty_ren;
    skl2_map_init(&empty_ren);
    lk->body = expand_stmts(&ex, &kdef->body, &empty_ren);
    skl2_map_free(&empty_ren);
    lk->reg_arrays = ex.reg_arrays;
    return lk;
}

Skl2LoweredProg *skl2_lower_unit(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const Skl2Map *only_set, const Skl2Map *renames, int allow_unused_lib)
{
    skl2_check_anti_slop(a, err, unit, allow_unused_lib);
    for (size_t i = 0u; i < unit->primitives.len; ++i)
    {
        Skl2Map *vers = (Skl2Map *)skl2_map_get(&unit->primitives, unit->primitives.order[i]);
        for (size_t j = 0u; j < vers->len; ++j)
        {
            Skl2PrimDef *pd = (Skl2PrimDef *)skl2_map_get(vers, vers->order[j]);
            Skl2KvVal *pv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
            if (pv != NULL && pv->kind == KV_POLICY && pv->policy != NULL)
            {
                Skl2Vec tp, tt;
                skl2_vec_init(&tp); skl2_vec_init(&tt);
                for (size_t r = 0u; r < pv->policy->rule_count; ++r)
                    (void)policy_c_expr(a, err, pv->policy->rules[r].cond, &tp, &tt, pd->file, pd->line);
                skl2_vec_free(&tp); skl2_vec_free(&tt);
            }
        }
    }
    Skl2Map base_env;
    resolve_consts(a, err, unit, &base_env);
    Skl2Vec lowered;
    skl2_vec_init(&lowered);
    for (size_t i = 0u; i < unit->instantiations.len; ++i)
    {
        Skl2InstDef *inst = (Skl2InstDef *)unit->instantiations.items[i];
        Skl2KernelDef *tpl = (Skl2KernelDef *)skl2_map_get(&unit->templates, inst->tpl_name);
        if (tpl == NULL)
            skl2_fail(err, "E_TEMPLATE", inst->file, inst->line, "unknown template '%s'", inst->tpl_name);
        if (inst->arg_count != tpl->tparam_count)
            skl2_fail(err, "E_TEMPLATE", inst->file, inst->line, "template %s expects %zu args, got %zu", inst->tpl_name, tpl->tparam_count, inst->arg_count);
        if (only_set != NULL && only_set->len > 0u && !skl2_map_has(only_set, inst->name)) continue;
        Skl2Map env;
        skl2_map_init(&env);
        for (size_t e = 0u; e < base_env.len; ++e)
            skl2_map_set(&env, base_env.order[e], skl2_map_get(&base_env, base_env.order[e]));
        char ebuf[256];
        for (size_t p = 0u; p < tpl->tparam_count; ++p)
        {
            Skl2MetaVal *mv = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
            if (!skl2_eval_meta(a, inst->args[p], &base_env, mv, ebuf, sizeof(ebuf)))
            {
                skl2_map_free(&env); skl2_vec_free(&lowered);
                skl2_fail(err, "E_CONST", inst->file, inst->line, "template arg %s for %s: %s", tpl->tparams[p], inst->name, ebuf);
            }
            skl2_map_set(&env, tpl->tparams[p], mv);
        }
        const char *kname = inst->name;
        if (renames != NULL && skl2_map_has(renames, kname))
            kname = (const char *)skl2_map_get(renames, kname);
        skl2_vec_push(&lowered, lower_kernel(a, err, tpl, kname, &env, &unit->macros));
        skl2_map_free(&env);
    }
    for (size_t i = 0u; i < unit->kernels.len; ++i)
    {
        Skl2KernelDef *k = (Skl2KernelDef *)unit->kernels.items[i];
        if (only_set != NULL && only_set->len > 0u && !skl2_map_has(only_set, k->name)) continue;
        Skl2Map env;
        skl2_map_init(&env);
        for (size_t e = 0u; e < base_env.len; ++e)
            skl2_map_set(&env, base_env.order[e], skl2_map_get(&base_env, base_env.order[e]));
        const char *kname = k->name;
        if (renames != NULL && skl2_map_has(renames, kname))
            kname = (const char *)skl2_map_get(renames, kname);
        skl2_vec_push(&lowered, lower_kernel(a, err, k, kname, &env, &unit->macros));
        skl2_map_free(&env);
    }
    Skl2LoweredProg *prog = (Skl2LoweredProg *)skl2_arena_alloc(a, sizeof(Skl2LoweredProg));
    skl2_map_init(&prog->consts);
    for (size_t e = 0u; e < base_env.len; ++e)
    {
        Skl2MetaVal *mv = (Skl2MetaVal *)skl2_map_get(&base_env, base_env.order[e]);
        if (mv->kind == META_INT || mv->kind == META_FLOAT)
            skl2_map_set(&prog->consts, base_env.order[e], mv);
    }
    skl2_map_free(&base_env);
    prog->kernel_count = lowered.len;
    if (lowered.len > 0u)
    {
        prog->kernels = (Skl2LoweredKernel **)skl2_arena_alloc(a, lowered.len * sizeof(Skl2LoweredKernel *));
        memcpy(prog->kernels, lowered.items, lowered.len * sizeof(Skl2LoweredKernel *));
    }
    skl2_vec_free(&lowered);
    return prog;
}

static int parse_ver_num(const char *v, int *out_num)
{
    if (v == NULL || v[0] != 'v' || v[1] == '\0') return 0;
    for (size_t i = 1u; v[i] != '\0'; ++i)
        if (!isdigit((unsigned char)v[i])) return 0;
    *out_num = atoi(v + 1);
    return 1;
}

static int ver_gt(const char *a, const char *b)
{
    int na = 0, nb = 0;
    int ia = parse_ver_num(a, &na);
    int ib = parse_ver_num(b, &nb);
    if (ia != ib) return ia > ib;
    if (ia && na != nb) return na > nb;
    return strcmp(a, b) > 0;
}

const char *skl2_resolve_version(Skl2Err *err, const Skl2Map *table, const char *name, const char *version, const char *kind, void **out_obj)
{
    Skl2Map *vers = (Skl2Map *)skl2_map_get(table, name);
    if (vers == NULL || vers->len == 0u)
        skl2_fail(err, "E_REF", "<input>", 1, "unknown %s '%s'", kind, name);
    if (version == NULL || strcmp(version, "latest") == 0)
    {
        const char *best = vers->order[0];
        for (size_t i = 1u; i < vers->len; ++i)
        {
            if (ver_gt(vers->order[i], best)) best = vers->order[i];
        }
        if (out_obj != NULL) *out_obj = skl2_map_get(vers, best);
        return best;
    }
    if (!skl2_map_has(vers, version))
        skl2_fail(err, "E_VERSION", "<input>", 1, "%s %s@%s not found", kind, name, version);
    if (out_obj != NULL) *out_obj = skl2_map_get(vers, version);
    return version;
}

void skl2_match_bundle_patterns(const Skl2Map *avail, Skl2KvVal *const *patterns, size_t pat_count, Skl2Map *out_picked)
{
    for (size_t i = 0u; i < avail->len; ++i)
    {
        const char *nm = avail->order[i];
        int inc = 0, exc = 0;
        for (size_t p = 0u; p < pat_count; ++p)
        {
            if (patterns[p]->kind != KV_STR || patterns[p]->sval == NULL) continue;
            const char *pat = patterns[p]->sval;
            if (pat[0] == '!')
            {
                if (skl2_fnmatch(pat + 1, nm)) exc = 1;
            }
            else
            {
                if (skl2_fnmatch(pat, nm)) inc = 1;
            }
        }
        if (inc && !exc) skl2_map_set(out_picked, nm, (void *)1);
    }
}

void skl2_select_primitive_kernels(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char **prim_specs, size_t spec_count, const Skl2Map *avail, Skl2Map *out_picked)
{
    for (size_t i = 0u; i < spec_count; ++i)
    {
        const char *spec = prim_specs[i];
        const char *at = strchr(spec, '@');
        const char *pname = at != NULL ? skl2_arena_strndup(a, spec, (size_t)(at - spec)) : spec;
        const char *pver = at != NULL ? at + 1 : "latest";
        void *obj_p = NULL;
        skl2_resolve_version(err, &unit->primitives, pname, pver, "primitive", &obj_p);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
        Skl2KvVal *bs = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "bundle_select");
        if (bs != NULL && bs->kind == KV_LIST)
            skl2_match_bundle_patterns(avail, bs->items, bs->count, out_picked);
        Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
        if (vars != NULL && vars->kind == KV_BLOCK)
        {
            for (size_t v = 0u; v < vars->block->fields.len; ++v)
            {
                Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars->block->fields, vars->block->fields.order[v]);
                if (vs == NULL || vs->kind != KV_BLOCK) continue;
                Skl2KvVal *kn = (Skl2KvVal *)skl2_map_get(&vs->block->fields, "kernel");
                if (kn != NULL && kn->kind == KV_STR && skl2_map_has(avail, kn->sval))
                    skl2_map_set(out_picked, kn->sval, (void *)1);
                Skl2KvVal *kns = (Skl2KvVal *)skl2_map_get(&vs->block->fields, "kernels");
                if (kns != NULL && kns->kind == KV_LIST)
                {
                    for (size_t j = 0u; j < kns->count; ++j)
                        if (kns->items[j]->kind == KV_STR && skl2_map_has(avail, kns->items[j]->sval))
                            skl2_map_set(out_picked, kns->items[j]->sval, (void *)1);
                }
            }
        }
    }
}

static Skl2KvBlock *deep_merge_block(Skl2Arena *a, const Skl2KvBlock *base, const Skl2KvBlock *delta)
{
    Skl2KvBlock *res = (Skl2KvBlock *)skl2_arena_alloc(a, sizeof(Skl2KvBlock));
    skl2_map_init(&res->fields);
    if (base != NULL)
    {
        for (size_t i = 0u; i < base->fields.len; ++i)
        {
            const char *k = base->fields.order[i];
            skl2_map_set(&res->fields, k, skl2_map_get(&base->fields, k));
        }
    }
    if (delta == NULL) return res;
    for (size_t i = 0u; i < delta->fields.len; ++i)
    {
        const char *k = delta->fields.order[i];
        Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&delta->fields, k);
        if (strcmp(k, "overrides") == 0 && v->kind == KV_BLOCK)
        {
            res = deep_merge_block(a, res, v->block);
        }
        else if (strcmp(k, "fusions") == 0 && v->kind == KV_FUSIONS)
        {
            Skl2KvVal *old = (Skl2KvVal *)skl2_map_get(&res->fields, "fusions");
            size_t old_n = (old != NULL && old->kind == KV_FUSIONS) ? old->fusion_count : 0u;
            Skl2KvVal *nv = (Skl2KvVal *)skl2_arena_alloc(a, sizeof(Skl2KvVal));
            nv->kind = KV_FUSIONS;
            nv->fusion_count = old_n + v->fusion_count;
            nv->fusions = (Skl2Fusion *)skl2_arena_alloc(a, nv->fusion_count * sizeof(Skl2Fusion));
            if (old_n > 0u) memcpy(nv->fusions, old->fusions, old_n * sizeof(Skl2Fusion));
            if (v->fusion_count > 0u) memcpy(nv->fusions + old_n, v->fusions, v->fusion_count * sizeof(Skl2Fusion));
            skl2_map_set(&res->fields, "fusions", nv);
        }
        else if (strcmp(k, "uses") == 0 && v->kind == KV_USES)
        {
            Skl2Map by_ref;
            skl2_map_init(&by_ref);
            Skl2KvVal *old = (Skl2KvVal *)skl2_map_get(&res->fields, "uses");
            if (old != NULL && old->kind == KV_USES)
                for (size_t u = 0u; u < old->use_count; ++u) skl2_map_set(&by_ref, old->uses[u].ref, (void *)old->uses[u].version);
            for (size_t u = 0u; u < v->use_count; ++u) skl2_map_set(&by_ref, v->uses[u].ref, (void *)v->uses[u].version);
            Skl2KvVal *nv = (Skl2KvVal *)skl2_arena_alloc(a, sizeof(Skl2KvVal));
            nv->kind = KV_USES;
            nv->use_count = by_ref.len;
            nv->uses = (Skl2UseDef *)skl2_arena_alloc(a, by_ref.len * sizeof(Skl2UseDef));
            for (size_t u = 0u; u < by_ref.len; ++u)
            {
                nv->uses[u].ref = by_ref.order[u];
                nv->uses[u].version = (const char *)skl2_map_get(&by_ref, by_ref.order[u]);
            }
            skl2_map_free(&by_ref);
            skl2_map_set(&res->fields, "uses", nv);
        }
        else if (v->kind == KV_BLOCK)
        {
            Skl2KvVal *old = (Skl2KvVal *)skl2_map_get(&res->fields, k);
            if (old != NULL && old->kind == KV_BLOCK)
            {
                Skl2KvVal *nv = (Skl2KvVal *)skl2_arena_alloc(a, sizeof(Skl2KvVal));
                nv->kind = KV_BLOCK;
                nv->block = deep_merge_block(a, old->block, v->block);
                skl2_map_set(&res->fields, k, nv);
            }
            else skl2_map_set(&res->fields, k, v);
        }
        else
        {
            skl2_map_set(&res->fields, k, v);
        }
    }
    return res;
}

static uint32_t count_leaf_fields(const Skl2KvBlock *blk)
{
    uint32_t total = 0u;
    if (blk == NULL) return 0u;
    for (size_t i = 0u; i < blk->fields.len; ++i)
    {
        const char *k = blk->fields.order[i];
        Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, k);
        if (v->kind == KV_FUSIONS) total += (uint32_t)v->fusion_count;
        else if (v->kind == KV_USES) total += (uint32_t)v->use_count;
        else if (v->kind == KV_BLOCK) total += count_leaf_fields(v->block);
        else total += 1u;
    }
    return total;
}

static const char *kv_str_or(const Skl2KvBlock *blk, const char *key, const char *def)
{
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, key);
    if (v != NULL && v->kind == KV_STR) return v->sval;
    return def;
}

static int64_t kv_int_or(const Skl2KvBlock *blk, const char *key, int64_t def)
{
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, key);
    if (v != NULL && v->kind == KV_INT) return v->ival;
    if (v != NULL && v->kind == KV_BOOL) return v->bval;
    return def;
}

static int kv_bool_or(const Skl2KvBlock *blk, const char *key, int def)
{
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, key);
    if (v != NULL && v->kind == KV_BOOL) return v->bval;
    if (v != NULL && v->kind == KV_INT) return v->ival != 0;
    return def;
}

static char *str_lower(Skl2Arena *a, const char *s)
{
    size_t n = strlen(s);
    char *o = (char *)skl2_arena_alloc(a, n + 1u);
    for (size_t i = 0u; i < n; ++i) o[i] = (char)tolower((unsigned char)s[i]);
    o[n] = '\0';
    return o;
}

static const char *select_prim_variant(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *pname, const char *ver, const Skl2Map *ctx, const char **out_ver, Skl2KvBlock **out_vspec)
{
    void *obj_p = NULL;
    const char *actual_v = skl2_resolve_version(err, &unit->primitives, pname, ver, "primitive", &obj_p);
    Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
    if (out_ver != NULL) *out_ver = actual_v;
    const char *chosen = NULL;
    Skl2KvVal *pol_v = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
    if (pol_v != NULL && pol_v->kind == KV_POLICY && pol_v->policy != NULL)
    {
        Skl2Vec tp, tt; skl2_vec_init(&tp); skl2_vec_init(&tt);
        for (size_t r = 0u; r < pol_v->policy->rule_count; ++r)
            (void)policy_c_expr(a, err, pol_v->policy->rules[r].cond, &tp, &tt, pd->file, pd->line);
        skl2_vec_free(&tp); skl2_vec_free(&tt);
        for (size_t r = 0u; r < pol_v->policy->rule_count; ++r)
        {
            Skl2MetaVal mv;
            if (skl2_try_eval_meta(a, pol_v->policy->rules[r].cond, ctx, &mv) &&
                ((mv.kind == META_INT && mv.ival != 0) || (mv.kind == META_FLOAT && mv.fval != 0.0)))
            {
                chosen = pol_v->policy->rules[r].target;
                break;
            }
        }
        if (chosen == NULL) chosen = pol_v->policy->default_target;
    }
    Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
    if (chosen == NULL && vars != NULL && vars->kind == KV_BLOCK && vars->block->fields.len > 0u)
        chosen = vars->block->fields.order[0];
    if (out_vspec != NULL)
    {
        *out_vspec = NULL;
        if (chosen != NULL && vars != NULL && vars->kind == KV_BLOCK)
        {
            Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars->block->fields, chosen);
            if (vs != NULL && vs->kind == KV_BLOCK) *out_vspec = vs->block;
        }
    }
    return chosen;
}

static Skl2KvBlock *resolve_model_rec(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *name, const char *ver,
                                      const char **stack, size_t depth, Skl2Vec *chain_out)
{
    for (size_t i = 0u; i < depth; ++i)
    {
        if (strcmp(stack[i], name) == 0)
            skl2_fail(err, "E_CYCLE", "<input>", 1, "cyclic model inheritance involving '%s'", name);
    }
    void *obj_p = NULL;
    const char *actual_v = skl2_resolve_version(err, &unit->models, name, ver, "model", &obj_p);
    Skl2ModelDef *md = (Skl2ModelDef *)obj_p;
    skl2_vec_push(chain_out, skl2_arena_sprintf(a, "%s@%s", name, actual_v));
    if (md->extends != NULL)
    {
        const char *ns[64];
        if (depth >= 63u) skl2_fail(err, "E_CYCLE", "<input>", 1, "model inheritance too deep");
        if (depth > 0u) memcpy(ns, stack, depth * sizeof(const char *));
        ns[depth] = name;
        Skl2KvBlock *p_spec = resolve_model_rec(a, err, unit, md->extends, md->extends_version, ns, depth + 1u, chain_out);
        return deep_merge_block(a, p_spec, md->spec);
    }
    return deep_merge_block(a, NULL, md->spec);
}

static void vec_sort_dedup(Skl2Vec *v)
{
    if (v->len <= 1u) return;
    qsort(v->items, v->len, sizeof(void *), str_cmp_ptr);
    size_t w = 1u;
    for (size_t i = 1u; i < v->len; ++i)
    {
        if (strcmp((const char *)v->items[i], (const char *)v->items[w - 1u]) != 0)
            v->items[w++] = v->items[i];
    }
    v->len = w;
}

Skl2ModelPlan *skl2_resolve_models(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char **model_names, size_t model_count)
{
    Skl2Vec targets;
    skl2_vec_init(&targets);
    if (model_names != NULL && model_count > 0u)
    {
        for (size_t i = 0u; i < model_count; ++i) skl2_vec_push(&targets, (void *)model_names[i]);
    }
    else
    {
        for (size_t i = 0u; i < unit->models.len; ++i)
        {
            if (!str_starts_with(unit->models.order[i], "Reference"))
                skl2_vec_push(&targets, (void *)unit->models.order[i]);
        }
    }
    Skl2ModelPlan *plan = (Skl2ModelPlan *)skl2_arena_alloc(a, sizeof(Skl2ModelPlan));
    skl2_map_init(&plan->models);
    skl2_vec_init(&plan->unique_kernels);
    skl2_map_init(&plan->shared_kernels);
    Skl2Map kernel_reg;
    skl2_map_init(&kernel_reg);
    size_t total_slots = 0u;
    for (size_t t = 0u; t < targets.len; ++t)
    {
        const char *spec_nm = (const char *)targets.items[t];
        const char *at = strchr(spec_nm, '@');
        const char *mname = at != NULL ? skl2_arena_strndup(a, spec_nm, (size_t)(at - spec_nm)) : spec_nm;
        const char *mver = at != NULL ? at + 1 : "latest";
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_arena_alloc(a, sizeof(Skl2ResolvedModel));
        rm->name = mname;
        skl2_vec_init(&rm->inheritance);
        skl2_map_init(&rm->resolved_primitives);
        skl2_vec_init(&rm->fusions);
        skl2_vec_init(&rm->kernels);
        skl2_vec_init(&rm->compiled_kernels);
        rm->spec = resolve_model_rec(a, err, unit, mname, mver, NULL, 0u, &rm->inheritance);
        void *mobj = NULL;
        rm->version = skl2_resolve_version(err, &unit->models, mname, mver, "model", &mobj);
        Skl2ModelDef *md = (Skl2ModelDef *)mobj;
        rm->resolved_fields = count_leaf_fields(rm->spec);
        rm->diff_fields = count_leaf_fields(md->spec);
        const char *codec = kv_str_or(rm->spec, "weight_codec", "BF16");
        const char *act = kv_str_or(rm->spec, "act_dtype", "bf16");
        const char *norm = kv_str_or(rm->spec, "norm", "rmsnorm");
        const char *mixer = kv_str_or(rm->spec, "mixer", "gqa");
        const char *ffn = kv_str_or(rm->spec, "ffn", "swiglu");
        Skl2Map fused_tags;
        skl2_map_init(&fused_tags);
        Skl2KvVal *fuv = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, "fusions");
        if (fuv != NULL && fuv->kind == KV_FUSIONS)
        {
            for (size_t fi = 0u; fi < fuv->fusion_count; ++fi)
            {
                skl2_map_set(&fused_tags, fuv->fusions[fi].rhs, (void *)1);
                Skl2Buf fb; skl2_buf_init(&fb);
                for (size_t li = 0u; li < fuv->fusions[fi].lhs_count; ++li)
                {
                    if (li > 0u) skl2_buf_push_u8(&fb, '+');
                    skl2_buf_puts(&fb, fuv->fusions[fi].lhs[li]);
                }
                skl2_buf_printf(&fb, "->%s", fuv->fusions[fi].rhs);
                skl2_vec_push(&rm->fusions, skl2_arena_strdup(a, (const char *)fb.data));
                skl2_buf_free(&fb);
            }
        }
        Skl2Map ar_ctx;
        skl2_map_init(&ar_ctx);
        Skl2MetaVal *mv_mb = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv_mb->kind = META_INT; mv_mb->ival = kv_int_or(rm->spec, "hidden", 4096) * 2;
        skl2_map_set(&ar_ctx, "msg_bytes", mv_mb);
        Skl2MetaVal *mv_rk = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv_rk->kind = META_INT; mv_rk->ival = kv_int_or(rm->spec, "tp_degree", 16);
        skl2_map_set(&ar_ctx, "ranks", mv_rk);
        Skl2MetaVal *mv_top = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv_top->kind = META_STR; mv_top->sval = kv_str_or(rm->spec, "topology", "hybrid_mode0");
        skl2_map_set(&ar_ctx, "topology", mv_top);
        Skl2MetaVal *mv_mx = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv_mx->kind = META_STR; mv_mx->sval = mixer;
        skl2_map_set(&ar_ctx, "mixer", mv_mx);
        Skl2MetaVal *mv_hc = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv_hc->kind = META_STR; mv_hc->sval = kv_str_or(rm->spec, "head_codec", "FP8_E4M3");
        skl2_map_set(&ar_ctx, "head_codec", mv_hc);
        Skl2MetaVal *mv_b = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv_b->kind = META_INT; mv_b->ival = 1;
        skl2_map_set(&ar_ctx, "batch", mv_b);
        Skl2MetaVal *mv_fr = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv_fr->kind = META_INT; mv_fr->ival = 0;
        skl2_map_set(&ar_ctx, "fuse_rope", mv_fr);
        Skl2MetaVal *mv_fres = (Skl2MetaVal *)skl2_arena_alloc(a, sizeof(Skl2MetaVal));
        mv_fres->kind = META_INT; mv_fres->ival = 1;
        skl2_map_set(&ar_ctx, "fuse_residual", mv_fres);
        Skl2Vec all_uses;
        skl2_vec_init(&all_uses);
        for (size_t ui = 0u; ui < unit->uses.len; ++ui) skl2_vec_push(&all_uses, unit->uses.items[ui]);
        Skl2KvVal *su = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, "uses");
        if (su != NULL && su->kind == KV_USES)
            for (size_t ui = 0u; ui < su->use_count; ++ui) skl2_vec_push(&all_uses, &su->uses[ui]);
        for (size_t ui = 0u; ui < all_uses.len; ++ui)
        {
            Skl2UseDef *u = (Skl2UseDef *)all_uses.items[ui];
            if (!skl2_map_has(&unit->primitives, u->ref)) continue;
            const char *pv = NULL;
            Skl2KvBlock *vs = NULL;
            const char *var = select_prim_variant(a, err, unit, u->ref, u->version, &ar_ctx, &pv, &vs);
            skl2_map_set(&rm->resolved_primitives, u->ref, skl2_arena_sprintf(a, "%s:%s", pv, var != NULL ? var : ""));
            if (vs != NULL)
            {
                Skl2KvVal *kn = (Skl2KvVal *)skl2_map_get(&vs->fields, "kernel");
                if (kn != NULL && kn->kind == KV_STR) skl2_vec_push(&rm->compiled_kernels, (void *)kn->sval);
                Skl2KvVal *kns = (Skl2KvVal *)skl2_map_get(&vs->fields, "kernels");
                if (kns != NULL && kns->kind == KV_LIST)
                    for (size_t ki = 0u; ki < kns->count; ++ki)
                        if (kns->items[ki]->kind == KV_STR) skl2_vec_push(&rm->compiled_kernels, (void *)kns->items[ki]->sval);
            }
        }
        skl2_vec_free(&all_uses);
        const char *tp = kv_str_or(rm->spec, "tp_collective", NULL);
        if (tp == NULL && skl2_map_has(&unit->primitives, "std.allreduce"))
        {
            const char *pv = NULL;
            Skl2KvBlock *vs = NULL;
            tp = select_prim_variant(a, err, unit, "std.allreduce", "latest", &ar_ctx, &pv, &vs);
            if (!skl2_map_has(&rm->resolved_primitives, "std.allreduce"))
                skl2_map_set(&rm->resolved_primitives, "std.allreduce", skl2_arena_sprintf(a, "%s:%s", pv, tp != NULL ? tp : ""));
            if (vs != NULL)
            {
                Skl2KvVal *kn = (Skl2KvVal *)skl2_map_get(&vs->fields, "kernel");
                if (kn != NULL && kn->kind == KV_STR) skl2_vec_push(&rm->compiled_kernels, (void *)kn->sval);
            }
        }
        if (tp == NULL) tp = "hybrid_inline_128";
        char *codec_l = str_lower(a, codec);
        skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "linear.skinny_gemv.%s_%s", codec_l, act));
        skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "linear.mma_gemm.%s_%s", codec_l, act));
        if (skl2_map_has(&fused_tags, "fused_residual_rmsnorm"))
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "norm_rope.fused_residual_%s_%s", norm, act));
        else
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "norm_rope.%s_%s", norm, act));
        if (kv_bool_or(rm->spec, "rope", 1))
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "norm_rope.rope_%s_%s", kv_str_or(rm->spec, "rope_mode", "neox"), act));
        if (strcmp(mixer, "mla") == 0 || strcmp(mixer, "mla_sparse") == 0)
        {
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "attention.mla_%s", act));
            if (strcmp(mixer, "mla_sparse") == 0 || kv_bool_or(rm->spec, "sparse_indexer", 0))
                skl2_vec_push(&rm->kernels, (void *)"route_topk.sparse_indexer_topk");
        }
        else if (strcmp(mixer, "hybrid_gdn") == 0 || strcmp(mixer, "hybrid_kda") == 0)
        {
            const char *sub = strchr(mixer, '_') + 1;
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "recurrent.%s_decode_%s", sub, act));
            skl2_vec_push(&rm->kernels, (void *)"recurrent.causal_conv1d_swish");
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "attention.gqa_%s", act));
        }
        else
        {
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "attention.%s_%s", mixer, act));
        }
        int64_t moe_e = kv_int_or(rm->spec, "moe_experts", 0);
        if (moe_e != 0)
        {
            int64_t topk = kv_int_or(rm->spec, "moe_topk", 8);
            char *mc = str_lower(a, kv_str_or(rm->spec, "moe_codec", codec));
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "route_topk.moe_router_e%" PRId64 "_k%" PRId64, moe_e, topk));
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "moe.grouped_linear_%s_%s", mc, act));
        }
        if (skl2_map_has(&fused_tags, "swiglu_linear") || strcmp(ffn, "swiglu") == 0)
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "epilogue.swiglu_%s", act));
        else if (strcmp(ffn, "situ") == 0)
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "epilogue.situ_%s", act));
        char *hc_l = str_lower(a, kv_str_or(rm->spec, "head_codec", "FP8_E4M3"));
        skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "head.certified_%s", hc_l));
        if (skl2_map_has(&fused_tags, "ar_rmsnorm"))
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "allreduce.%s_fused_%s", tp, norm));
        else
            skl2_vec_push(&rm->kernels, skl2_arena_sprintf(a, "allreduce.%s", tp));
        vec_sort_dedup(&rm->kernels);
        vec_sort_dedup(&rm->compiled_kernels);
        for (size_t ki = 0u; ki < rm->kernels.len; ++ki)
        {
            const char *kn = (const char *)rm->kernels.items[ki];
            Skl2Vec *ml = (Skl2Vec *)skl2_map_get(&kernel_reg, kn);
            if (ml == NULL)
            {
                ml = (Skl2Vec *)skl2_arena_alloc(a, sizeof(Skl2Vec));
                skl2_vec_init(ml);
                skl2_map_set(&kernel_reg, kn, ml);
            }
            skl2_vec_push(ml, (void *)mname);
        }
        total_slots += rm->kernels.len;
        skl2_map_set(&plan->models, mname, rm);
        skl2_map_free(&fused_tags);
        skl2_map_free(&ar_ctx);
    }
    skl2_vec_free(&targets);
    for (size_t i = 0u; i < kernel_reg.len; ++i)
        skl2_vec_push(&plan->unique_kernels, (void *)kernel_reg.order[i]);
    if (plan->unique_kernels.len > 1u)
        qsort(plan->unique_kernels.items, plan->unique_kernels.len, sizeof(void *), str_cmp_ptr);
    for (size_t i = 0u; i < plan->unique_kernels.len; ++i)
    {
        const char *kn = (const char *)plan->unique_kernels.items[i];
        Skl2Vec *ml = (Skl2Vec *)skl2_map_get(&kernel_reg, kn);
        if (ml->len > 1u) skl2_map_set(&plan->shared_kernels, kn, ml);
    }
    size_t denom = total_slots > 0u ? total_slots : 1u;
    double raw = 1.0 - ((double)plan->unique_kernels.len / (double)denom);
    plan->dedup_ratio = floor(raw * 10000.0 + 0.5) / 10000.0;
    skl2_map_free(&kernel_reg);
    return plan;
}

static void canon_expr_json(const Skl2Expr *e, Skl2Buf *out);
static void canon_stmt_json(const Skl2Stmt *st, Skl2Buf *out);
static void canon_kv_block_json(const Skl2KvBlock *blk, Skl2Buf *out);

static void canon_double_json(double v, Skl2Buf *out)
{
    char buf[64];
    for (int prec = 15; prec <= 17; ++prec)
    {
        snprintf(buf, sizeof(buf), "%.*g", prec, v);
        if (strtod(buf, NULL) == v) break;
    }
    if (strchr(buf, '.') == NULL && strchr(buf, 'e') == NULL && strchr(buf, 'E') == NULL)
        skl2_buf_printf(out, "%s.0", buf);
    else
        skl2_buf_puts(out, buf);
}

static void canon_kv_val_json(const Skl2KvVal *v, Skl2Buf *out)
{
    if (v == NULL || v->kind == KV_NULL) { skl2_buf_puts(out, "null"); return; }
    switch (v->kind)
    {
    case KV_BOOL: skl2_buf_puts(out, v->bval ? "true" : "false"); break;
    case KV_INT: skl2_buf_printf(out, "%" PRId64, v->ival); break;
    case KV_FLOAT: canon_double_json(v->fval, out); break;
    case KV_STR: json_escape(out, v->sval); break;
    case KV_LIST:
        skl2_buf_push_u8(out, '[');
        for (size_t i = 0u; i < v->count; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ',');
            canon_kv_val_json(v->items[i], out);
        }
        skl2_buf_push_u8(out, ']');
        break;
    case KV_BLOCK:
        canon_kv_block_json(v->block, out);
        break;
    case KV_CALL:
        skl2_buf_puts(out, "{\"args\":[");
        for (size_t i = 0u; i < v->count; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ',');
            canon_kv_val_json(v->items[i], out);
        }
        skl2_buf_puts(out, "],\"call\":");
        json_escape(out, v->sval);
        skl2_buf_push_u8(out, '}');
        break;
    case KV_POLICY:
        skl2_buf_puts(out, "{\"default\":");
        if (v->policy->default_target != NULL) json_escape(out, v->policy->default_target);
        else skl2_buf_puts(out, "null");
        skl2_buf_puts(out, ",\"rules\":[");
        for (size_t i = 0u; i < v->policy->rule_count; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ',');
            skl2_buf_puts(out, "{\"cond\":");
            canon_expr_json(v->policy->rules[i].cond, out);
            skl2_buf_puts(out, ",\"target\":");
            json_escape(out, v->policy->rules[i].target);
            skl2_buf_push_u8(out, '}');
        }
        skl2_buf_puts(out, "]}");
        break;
    case KV_USES:
        skl2_buf_push_u8(out, '[');
        for (size_t i = 0u; i < v->use_count; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ',');
            skl2_buf_puts(out, "{\"ref\":");
            json_escape(out, v->uses[i].ref);
            skl2_buf_puts(out, ",\"version\":");
            json_escape(out, v->uses[i].version);
            skl2_buf_push_u8(out, '}');
        }
        skl2_buf_push_u8(out, ']');
        break;
    case KV_FUSIONS:
        skl2_buf_push_u8(out, '[');
        for (size_t i = 0u; i < v->fusion_count; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ',');
            skl2_buf_puts(out, "[[");
            for (size_t j = 0u; j < v->fusions[i].lhs_count; ++j)
            {
                if (j > 0u) skl2_buf_push_u8(out, ',');
                json_escape(out, v->fusions[i].lhs[j]);
            }
            skl2_buf_puts(out, "],");
            json_escape(out, v->fusions[i].rhs);
            skl2_buf_push_u8(out, ']');
        }
        skl2_buf_push_u8(out, ']');
        break;
    default:
        skl2_buf_puts(out, "null");
        break;
    }
}

static void canon_kv_block_json(const Skl2KvBlock *blk, Skl2Buf *out)
{
    const char **keys = blk->fields.len > 0u ? (const char **)malloc(blk->fields.len * sizeof(const char *)) : NULL;
    size_t kn = 0u;
    for (size_t i = 0u; i < blk->fields.len; ++i)
        if (blk->fields.order[i][0] != '_') keys[kn++] = blk->fields.order[i];
    if (kn > 1u) qsort(keys, kn, sizeof(const char *), str_cmp_ptr);
    skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < kn; ++i)
    {
        if (i > 0u) skl2_buf_push_u8(out, ',');
        json_escape(out, keys[i]);
        skl2_buf_push_u8(out, ':');
        canon_kv_val_json((const Skl2KvVal *)skl2_map_get(&blk->fields, keys[i]), out);
    }
    skl2_buf_push_u8(out, '}');
    free(keys);
}

static void canon_expr_json(const Skl2Expr *e, Skl2Buf *out)
{
    if (e == NULL) { skl2_buf_puts(out, "null"); return; }
    switch (e->kind)
    {
    case EXPR_INT:
        if (e->is_u64) skl2_buf_printf(out, "[\"int\",%" PRIu64 "]", (uint64_t)e->ival);
        else skl2_buf_printf(out, "[\"int\",%" PRId64 "]", e->ival);
        break;
    case EXPR_FLOAT:
        skl2_buf_puts(out, "[\"float\",");
        canon_double_json(e->fval, out);
        skl2_buf_push_u8(out, ']');
        break;
    case EXPR_STR: skl2_buf_puts(out, "[\"str\","); json_escape(out, e->sval); skl2_buf_push_u8(out, ']'); break;
    case EXPR_IDENT: skl2_buf_puts(out, "[\"ident\","); json_escape(out, e->sval); skl2_buf_push_u8(out, ']'); break;
    case EXPR_UN: skl2_buf_puts(out, "[\"un\","); json_escape(out, e->op); skl2_buf_push_u8(out, ','); canon_expr_json(e->a, out); skl2_buf_push_u8(out, ']'); break;
    case EXPR_BIN: skl2_buf_puts(out, "[\"bin\","); json_escape(out, e->op); skl2_buf_push_u8(out, ','); canon_expr_json(e->a, out); skl2_buf_push_u8(out, ','); canon_expr_json(e->b, out); skl2_buf_push_u8(out, ']'); break;
    case EXPR_TERNARY: skl2_buf_puts(out, "[\"ternary\","); canon_expr_json(e->a, out); skl2_buf_push_u8(out, ','); canon_expr_json(e->b, out); skl2_buf_push_u8(out, ','); canon_expr_json(e->c, out); skl2_buf_push_u8(out, ']'); break;
    case EXPR_INDEX: skl2_buf_puts(out, "[\"index\","); canon_expr_json(e->a, out); skl2_buf_push_u8(out, ','); canon_expr_json(e->b, out); skl2_buf_push_u8(out, ']'); break;
    case EXPR_FIELD: skl2_buf_puts(out, "[\"field\","); canon_expr_json(e->a, out); skl2_buf_push_u8(out, ','); json_escape(out, e->sval); skl2_buf_push_u8(out, ']'); break;
    case EXPR_CALL:
        skl2_buf_puts(out, "[\"call\","); json_escape(out, e->sval); skl2_buf_puts(out, ",[");
        for (size_t i = 0u; i < e->arg_count; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(out, ',');
            canon_expr_json(e->args[i], out);
        }
        skl2_buf_puts(out, "]]");
        break;
    }
}

static void canon_stmts_json(const Skl2StmtList *list, Skl2Buf *out)
{
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < list->len; ++i)
    {
        if (i > 0u) skl2_buf_push_u8(out, ',');
        canon_stmt_json(list->items[i], out);
    }
    skl2_buf_push_u8(out, ']');
}

static void canon_stmt_json(const Skl2Stmt *st, Skl2Buf *out)
{
    switch (st->kind)
    {
    case STMT_SHARED:
        skl2_buf_puts(out, "[\"shared\","); json_escape(out, st->vtype); skl2_buf_push_u8(out, ',');
        json_escape(out, st->name); skl2_buf_push_u8(out, ','); canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ']');
        break;
    case STMT_REG_ARRAY:
        skl2_buf_puts(out, "[\"reg_array\","); json_escape(out, st->storage); skl2_buf_push_u8(out, ',');
        json_escape(out, st->vtype); skl2_buf_push_u8(out, ','); json_escape(out, st->name); skl2_buf_push_u8(out, ',');
        canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ']');
        break;
    case STMT_DECL:
        skl2_buf_puts(out, "[\"decl\","); json_escape(out, st->storage); skl2_buf_push_u8(out, ',');
        json_escape(out, st->vtype); skl2_buf_push_u8(out, ','); json_escape(out, st->name); skl2_buf_push_u8(out, ',');
        canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ']');
        break;
    case STMT_RETURN: skl2_buf_puts(out, "[\"return\"]"); break;
    case STMT_BREAK: skl2_buf_puts(out, "[\"break\"]"); break;
    case STMT_WHILE:
        skl2_buf_puts(out, "[\"while\","); canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ',');
        canon_stmts_json(&st->body, out); skl2_buf_push_u8(out, ']');
        break;
    case STMT_ASSIGN:
        skl2_buf_puts(out, "[\"assign\","); json_escape(out, st->op); skl2_buf_push_u8(out, ',');
        canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ','); canon_expr_json(st->e2, out); skl2_buf_push_u8(out, ']');
        break;
    case STMT_EXPR:
        skl2_buf_puts(out, "[\"expr\","); canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ']');
        break;
    case STMT_IF:
    case STMT_IF_CONSTEXPR:
        skl2_buf_printf(out, "[\"%s\",", st->kind == STMT_IF ? "if" : "if_constexpr");
        canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ',');
        canon_stmts_json(&st->body, out); skl2_buf_push_u8(out, ',');
        canon_stmts_json(&st->else_body, out); skl2_buf_push_u8(out, ']');
        break;
    case STMT_UNROLL:
        skl2_buf_puts(out, "[\"unroll\","); json_escape(out, st->name); skl2_buf_push_u8(out, ',');
        canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ','); canon_expr_json(st->e2, out); skl2_buf_push_u8(out, ',');
        canon_stmts_json(&st->body, out); skl2_buf_push_u8(out, ']');
        break;
    case STMT_FOR:
    case STMT_PIPELINE_FOR:
        skl2_buf_printf(out, "[\"%s\",", st->kind == STMT_FOR ? "for" : "pipeline_for");
        json_escape(out, st->storage); skl2_buf_push_u8(out, ','); json_escape(out, st->vtype); skl2_buf_push_u8(out, ',');
        json_escape(out, st->name); skl2_buf_push_u8(out, ','); canon_expr_json(st->e1, out); skl2_buf_push_u8(out, ',');
        canon_expr_json(st->e2, out); skl2_buf_push_u8(out, ','); canon_stmt_json(st->step, out); skl2_buf_push_u8(out, ',');
        canon_stmts_json(&st->body, out); skl2_buf_push_u8(out, ']');
        break;
    }
}

static void canon_attrs_json(const Skl2Attr *at, Skl2Buf *out)
{
    skl2_buf_push_u8(out, '{');
    int first = 1;
    if (at->has_cluster)
    {
        skl2_buf_printf(out, "\"cluster\":[\"%d\",\"%d\",\"%d\"]", at->cluster[0], at->cluster[1], at->cluster[2]);
        first = 0;
    }
    if (at->concept_name != NULL)
    {
        if (!first) skl2_buf_push_u8(out, ',');
        skl2_buf_puts(out, "\"concept\":["); json_escape(out, at->concept_name); skl2_buf_push_u8(out, ']');
        first = 0;
    }
    if (at->has_export)
    {
        if (!first) skl2_buf_push_u8(out, ',');
        skl2_buf_puts(out, "\"export\":true");
        first = 0;
    }
    if (at->has_pdl)
    {
        if (!first) skl2_buf_push_u8(out, ',');
        skl2_buf_puts(out, "\"pdl\":true");
    }
    skl2_buf_push_u8(out, '}');
}

static void canon_params_json(const Skl2ParamDef *ps, size_t n, Skl2Buf *out)
{
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < n; ++i)
    {
        if (i > 0u) skl2_buf_push_u8(out, ',');
        skl2_buf_push_u8(out, '{');
        if (ps[i].is_blob)
        {
            skl2_buf_puts(out, "\"blob_align\":"); canon_expr_json(ps[i].blob_align, out);
            skl2_buf_puts(out, ",\"blob_bytes\":"); canon_expr_json(ps[i].blob_bytes, out);
            skl2_buf_puts(out, ",\"cond\":"); canon_expr_json(ps[i].cond, out);
            skl2_buf_puts(out, ",\"is_ptr\":false,\"name\":"); json_escape(out, ps[i].name);
            skl2_buf_puts(out, ",\"type\":\"blob\"}");
        }
        else
        {
            skl2_buf_puts(out, "\"cond\":"); canon_expr_json(ps[i].cond, out);
            skl2_buf_printf(out, ",\"is_ptr\":%s,\"name\":", ps[i].is_ptr ? "true" : "false");
            json_escape(out, ps[i].name);
            skl2_buf_puts(out, ",\"type\":"); json_escape(out, ps[i].type);
            skl2_buf_push_u8(out, '}');
        }
    }
    skl2_buf_push_u8(out, ']');
}

static void canon_sha256_kv_block(const Skl2KvBlock *blk, char out[SKL2_SHA256_HEX_LEN])
{
    Skl2Buf b;
    skl2_buf_init(&b);
    canon_kv_block_json(blk, &b);
    skl2_sha256_hex(b.data != NULL ? b.data : (const uint8_t *)"", b.len, out);
    skl2_buf_free(&b);
}

static void emit_sorted_kv_sha_map(const Skl2Map *m, int kind, Skl2Buf *out)
{
    const char **keys = m->len > 0u ? (const char **)malloc(m->len * sizeof(const char *)) : NULL;
    for (size_t i = 0u; i < m->len; ++i) keys[i] = m->order[i];
    if (m->len > 1u) qsort(keys, m->len, sizeof(const char *), str_cmp_ptr);
    skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < m->len; ++i)
    {
        char hex[SKL2_SHA256_HEX_LEN];
        Skl2Buf cb; skl2_buf_init(&cb);
        if (kind == 0) canon_kv_block_json((const Skl2KvBlock *)skl2_map_get(m, keys[i]), &cb);
        else if (kind == 1) canon_expr_json(((const Skl2ConstDef *)skl2_map_get(m, keys[i]))->expr, &cb);
        else if (kind == 2)
        {
            const Skl2MacroDef *md = (const Skl2MacroDef *)skl2_map_get(m, keys[i]);
            skl2_buf_puts(&cb, "{\"attrs\":"); canon_attrs_json(&md->attrs, &cb);
            skl2_buf_puts(&cb, ",\"body\":"); canon_stmts_json(&md->body, &cb);
            skl2_buf_puts(&cb, ",\"params\":[");
            for (size_t p = 0u; p < md->param_count; ++p)
            {
                if (p > 0u) skl2_buf_push_u8(&cb, ',');
                json_escape(&cb, md->params[p]);
            }
            skl2_buf_puts(&cb, "]}");
        }
        else if (kind == 3)
        {
            const Skl2KernelDef *kd = (const Skl2KernelDef *)skl2_map_get(m, keys[i]);
            skl2_buf_puts(&cb, "{\"attrs\":"); canon_attrs_json(&kd->attrs, &cb);
            skl2_buf_puts(&cb, ",\"block\":"); canon_expr_json(kd->block_expr, &cb);
            skl2_buf_puts(&cb, ",\"body\":"); canon_stmts_json(&kd->body, &cb);
            skl2_buf_puts(&cb, ",\"params\":"); canon_params_json(kd->params, kd->param_count, &cb);
            skl2_buf_puts(&cb, ",\"regs\":"); canon_expr_json(kd->regs_expr, &cb);
            skl2_buf_puts(&cb, ",\"tparams\":[");
            for (size_t p = 0u; p < kd->tparam_count; ++p)
            {
                if (p > 0u) skl2_buf_push_u8(&cb, ',');
                json_escape(&cb, kd->tparams[p]);
            }
            skl2_buf_puts(&cb, "]}");
        }
        skl2_sha256_hex(cb.data != NULL ? cb.data : (const uint8_t *)"", cb.len, hex);
        skl2_buf_free(&cb);
        skl2_buf_puts(out, i == 0u ? "\n    " : ",\n    ");
        json_escape(out, keys[i]);
        skl2_buf_puts(out, ": ");
        json_escape(out, hex);
    }
    skl2_buf_puts(out, m->len > 0u ? "\n  }" : "}");
    free(keys);
}

void skl2_build_lockfile_json(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char **model_names, size_t model_count, Skl2Buf *out_json)
{
    Skl2ModelPlan *plan = unit->models.len > 0u ? skl2_resolve_models(a, err, unit, model_names, model_count) : NULL;
    skl2_buf_puts(out_json, "{\n  \"codecs\": ");
    emit_sorted_kv_sha_map(&unit->codecs, 0, out_json);
    skl2_buf_printf(out_json, ",\n  \"compiler\": \"%s\",\n  \"consts\": ", kCompilerVersion);
    emit_sorted_kv_sha_map(&unit->consts, 1, out_json);
    skl2_buf_puts(out_json, ",\n  \"epilogues\": ");
    emit_sorted_kv_sha_map(&unit->epilogues, 0, out_json);
    skl2_buf_puts(out_json, ",\n  \"instantiations\": {");
    Skl2Map imap; skl2_map_init(&imap);
    for (size_t i = 0u; i < unit->instantiations.len; ++i)
    {
        Skl2InstDef *id = (Skl2InstDef *)unit->instantiations.items[i];
        skl2_map_set(&imap, id->name, id);
    }
    const char **ik = imap.len > 0u ? (const char **)malloc(imap.len * sizeof(const char *)) : NULL;
    for (size_t i = 0u; i < imap.len; ++i) ik[i] = imap.order[i];
    if (imap.len > 1u) qsort(ik, imap.len, sizeof(const char *), str_cmp_ptr);
    for (size_t i = 0u; i < imap.len; ++i)
    {
        Skl2InstDef *id = (Skl2InstDef *)skl2_map_get(&imap, ik[i]);
        Skl2Buf cb; skl2_buf_init(&cb);
        skl2_buf_puts(&cb, "{\"args\":[");
        for (size_t j = 0u; j < id->arg_count; ++j)
        {
            if (j > 0u) skl2_buf_push_u8(&cb, ',');
            canon_expr_json(id->args[j], &cb);
        }
        skl2_buf_puts(&cb, "],\"template\":"); json_escape(&cb, id->tpl_name); skl2_buf_push_u8(&cb, '}');
        char hex[SKL2_SHA256_HEX_LEN];
        skl2_sha256_hex(cb.data, cb.len, hex);
        skl2_buf_free(&cb);
        skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
        json_escape(out_json, ik[i]);
        skl2_buf_puts(out_json, ": ");
        json_escape(out_json, hex);
    }
    skl2_buf_puts(out_json, imap.len > 0u ? "\n  },\n  \"kernels\": {" : "},\n  \"kernels\": {");
    free(ik); skl2_map_free(&imap);

    Skl2Map kmap; skl2_map_init(&kmap);
    for (size_t i = 0u; i < unit->kernels.len; ++i)
    {
        Skl2KernelDef *kd = (Skl2KernelDef *)unit->kernels.items[i];
        skl2_map_set(&kmap, kd->name, kd);
    }
    const char **kk = kmap.len > 0u ? (const char **)malloc(kmap.len * sizeof(const char *)) : NULL;
    for (size_t i = 0u; i < kmap.len; ++i) kk[i] = kmap.order[i];
    if (kmap.len > 1u) qsort(kk, kmap.len, sizeof(const char *), str_cmp_ptr);
    for (size_t i = 0u; i < kmap.len; ++i)
    {
        Skl2KernelDef *kd = (Skl2KernelDef *)skl2_map_get(&kmap, kk[i]);
        Skl2Buf cb; skl2_buf_init(&cb);
        skl2_buf_puts(&cb, "{\"attrs\":"); canon_attrs_json(&kd->attrs, &cb);
        skl2_buf_puts(&cb, ",\"block\":"); canon_expr_json(kd->block_expr, &cb);
        skl2_buf_puts(&cb, ",\"body\":"); canon_stmts_json(&kd->body, &cb);
        skl2_buf_puts(&cb, ",\"params\":"); canon_params_json(kd->params, kd->param_count, &cb);
        skl2_buf_puts(&cb, ",\"regs\":"); canon_expr_json(kd->regs_expr, &cb);
        skl2_buf_push_u8(&cb, '}');
        char hex[SKL2_SHA256_HEX_LEN];
        skl2_sha256_hex(cb.data, cb.len, hex);
        skl2_buf_free(&cb);
        skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
        json_escape(out_json, kk[i]);
        skl2_buf_puts(out_json, ": ");
        json_escape(out_json, hex);
    }
    skl2_buf_puts(out_json, kmap.len > 0u ? "\n  },\n  \"macros\": " : "},\n  \"macros\": ");
    free(kk); skl2_map_free(&kmap);

    emit_sorted_kv_sha_map(&unit->macros, 2, out_json);

    skl2_buf_puts(out_json, ",\n  \"models\": {");
    const char **mk = unit->models.len > 0u ? (const char **)malloc(unit->models.len * sizeof(const char *)) : NULL;
    for (size_t i = 0u; i < unit->models.len; ++i) mk[i] = unit->models.order[i];
    if (unit->models.len > 1u) qsort(mk, unit->models.len, sizeof(const char *), str_cmp_ptr);
    for (size_t i = 0u; i < unit->models.len; ++i)
    {
        void *obj = NULL;
        const char *v = skl2_resolve_version(err, &unit->models, mk[i], "latest", "model", &obj);
        Skl2ModelDef *md = (Skl2ModelDef *)obj;
        char hex[SKL2_SHA256_HEX_LEN];
        canon_sha256_kv_block(md->spec, hex);
        skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
        json_escape(out_json, mk[i]);
        skl2_buf_puts(out_json, ": {\n      \"extends\": ");
        if (md->extends != NULL)
        {
            char *ex = skl2_arena_sprintf(a, "%s@%s", md->extends, md->extends_version);
            json_escape(out_json, ex);
        }
        else skl2_buf_puts(out_json, "null");
        skl2_buf_puts(out_json, ",\n      \"sha256\": "); json_escape(out_json, hex);
        skl2_buf_puts(out_json, ",\n      \"version\": "); json_escape(out_json, v);
        skl2_buf_puts(out_json, "\n    }");
    }
    skl2_buf_puts(out_json, unit->models.len > 0u ? "\n  },\n  \"primitives\": {" : "},\n  \"primitives\": {");
    free(mk);

    const char **pk = unit->primitives.len > 0u ? (const char **)malloc(unit->primitives.len * sizeof(const char *)) : NULL;
    for (size_t i = 0u; i < unit->primitives.len; ++i) pk[i] = unit->primitives.order[i];
    if (unit->primitives.len > 1u) qsort(pk, unit->primitives.len, sizeof(const char *), str_cmp_ptr);
    for (size_t i = 0u; i < unit->primitives.len; ++i)
    {
        void *obj = NULL;
        const char *v = skl2_resolve_version(err, &unit->primitives, pk[i], "latest", "primitive", &obj);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj;
        char hex[SKL2_SHA256_HEX_LEN];
        canon_sha256_kv_block(pd->spec, hex);
        skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
        json_escape(out_json, pk[i]);
        skl2_buf_puts(out_json, ": {\n      \"sha256\": "); json_escape(out_json, hex);
        skl2_buf_puts(out_json, ",\n      \"version\": "); json_escape(out_json, v);
        skl2_buf_puts(out_json, "\n    }");
    }
    skl2_buf_puts(out_json, unit->primitives.len > 0u ? "\n  }" : "}");
    free(pk);

    if (plan != NULL)
    {
        skl2_buf_puts(out_json, ",\n  \"resolved_models\": {");
        const char **rmk = plan->models.len > 0u ? (const char **)malloc(plan->models.len * sizeof(const char *)) : NULL;
        for (size_t i = 0u; i < plan->models.len; ++i) rmk[i] = plan->models.order[i];
        if (plan->models.len > 1u) qsort(rmk, plan->models.len, sizeof(const char *), str_cmp_ptr);
        for (size_t i = 0u; i < plan->models.len; ++i)
        {
            Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, rmk[i]);
            skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
            json_escape(out_json, rmk[i]);
            skl2_buf_puts(out_json, ": {\n      \"inheritance\": [");
            for (size_t j = 0u; j < rm->inheritance.len; ++j)
            {
                skl2_buf_puts(out_json, j == 0u ? "\n        " : ",\n        ");
                json_escape(out_json, (const char *)rm->inheritance.items[j]);
            }
            skl2_buf_puts(out_json, rm->inheritance.len > 0u ? "\n      ],\n      \"kernels\": [" : "],\n      \"kernels\": [");
            for (size_t j = 0u; j < rm->kernels.len; ++j)
            {
                skl2_buf_puts(out_json, j == 0u ? "\n        " : ",\n        ");
                json_escape(out_json, (const char *)rm->kernels.items[j]);
            }
            skl2_buf_puts(out_json, rm->kernels.len > 0u ? "\n      ],\n      \"resolved_primitives\": {" : "],\n      \"resolved_primitives\": {");
            const char **rpk = rm->resolved_primitives.len > 0u ? (const char **)malloc(rm->resolved_primitives.len * sizeof(const char *)) : NULL;
            for (size_t j = 0u; j < rm->resolved_primitives.len; ++j) rpk[j] = rm->resolved_primitives.order[j];
            if (rm->resolved_primitives.len > 1u) qsort(rpk, rm->resolved_primitives.len, sizeof(const char *), str_cmp_ptr);
            for (size_t j = 0u; j < rm->resolved_primitives.len; ++j)
            {
                skl2_buf_puts(out_json, j == 0u ? "\n        " : ",\n        ");
                json_escape(out_json, rpk[j]);
                skl2_buf_puts(out_json, ": ");
                json_escape(out_json, (const char *)skl2_map_get(&rm->resolved_primitives, rpk[j]));
            }
            skl2_buf_puts(out_json, rm->resolved_primitives.len > 0u ? "\n      }\n    }" : "}\n    }");
            free(rpk);
        }
        skl2_buf_puts(out_json, plan->models.len > 0u ? "\n  }" : "}");
        free(rmk);
    }
    skl2_buf_puts(out_json, ",\n  \"schema\": \"skl2.lock.v1\",\n  \"templates\": ");
    emit_sorted_kv_sha_map(&unit->templates, 3, out_json);
    skl2_buf_puts(out_json, "\n}\n");
}

static void strip_json_ws(const char *src, Skl2Buf *out)
{
    int in_str = 0;
    for (const char *p = src; *p != '\0'; ++p)
    {
        if (in_str)
        {
            skl2_buf_push_u8(out, (uint8_t)*p);
            if (*p == '\\' && p[1] != '\0') { p++; skl2_buf_push_u8(out, (uint8_t)*p); }
            else if (*p == '"') in_str = 0;
        }
        else
        {
            if (*p == '"') { in_str = 1; skl2_buf_push_u8(out, (uint8_t)*p); }
            else if (!isspace((unsigned char)*p)) skl2_buf_push_u8(out, (uint8_t)*p);
        }
    }
}

void skl2_verify_lockfile(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *lock_json_text)
{
    Skl2Buf cur, c_norm, e_norm;
    skl2_buf_init(&cur);
    skl2_buf_init(&c_norm);
    skl2_buf_init(&e_norm);
    skl2_build_lockfile_json(a, err, unit, NULL, 0u, &cur);
    strip_json_ws((const char *)cur.data, &c_norm);
    strip_json_ws(lock_json_text, &e_norm);
    int same = (c_norm.len == e_norm.len) && (c_norm.len == 0u || memcmp(c_norm.data, e_norm.data, c_norm.len) == 0);
    skl2_buf_free(&cur);
    skl2_buf_free(&c_norm);
    skl2_buf_free(&e_norm);
    if (!same)
        skl2_fail(err, "E_LOCK_MISMATCH", "<lockfile>", 1, "lockfile does not match current source unit");
}

void skl2_emit_model_plan_json(Skl2Arena *a, const Skl2ModelPlan *plan, Skl2Buf *out_json)
{
    (void)a;
    skl2_buf_printf(out_json, "{\n  \"dedup_ratio\": %.4g,\n  \"models\": {", plan->dedup_ratio);
    const char **mk = plan->models.len > 0u ? (const char **)malloc(plan->models.len * sizeof(const char *)) : NULL;
    for (size_t i = 0u; i < plan->models.len; ++i) mk[i] = plan->models.order[i];
    if (plan->models.len > 1u) qsort(mk, plan->models.len, sizeof(const char *), str_cmp_ptr);
    for (size_t i = 0u; i < plan->models.len; ++i)
    {
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, mk[i]);
        skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
        json_escape(out_json, mk[i]);
        skl2_buf_puts(out_json, ": {\n      \"compiled_kernels\": [");
        for (size_t j = 0u; j < rm->compiled_kernels.len; ++j)
        {
            skl2_buf_puts(out_json, j == 0u ? "\n        " : ",\n        ");
            json_escape(out_json, (const char *)rm->compiled_kernels.items[j]);
        }
        skl2_buf_printf(out_json, "%s,\n      \"diff_fields\": %u,\n      \"fusions\": [",
                        rm->compiled_kernels.len > 0u ? "\n      ]" : "]", rm->diff_fields);
        for (size_t j = 0u; j < rm->fusions.len; ++j)
        {
            skl2_buf_puts(out_json, j == 0u ? "\n        " : ",\n        ");
            json_escape(out_json, (const char *)rm->fusions.items[j]);
        }
        skl2_buf_puts(out_json, rm->fusions.len > 0u ? "\n      ],\n      \"inheritance\": [" : "],\n      \"inheritance\": [");
        for (size_t j = 0u; j < rm->inheritance.len; ++j)
        {
            skl2_buf_puts(out_json, j == 0u ? "\n        " : ",\n        ");
            json_escape(out_json, (const char *)rm->inheritance.items[j]);
        }
        skl2_buf_puts(out_json, rm->inheritance.len > 0u ? "\n      ],\n      \"kernels\": [" : "],\n      \"kernels\": [");
        for (size_t j = 0u; j < rm->kernels.len; ++j)
        {
            skl2_buf_puts(out_json, j == 0u ? "\n        " : ",\n        ");
            json_escape(out_json, (const char *)rm->kernels.items[j]);
        }
        skl2_buf_printf(out_json, "%s,\n      \"resolved_fields\": %u,\n      \"resolved_primitives\": {",
                        rm->kernels.len > 0u ? "\n      ]" : "]", rm->resolved_fields);
        const char **rpk = rm->resolved_primitives.len > 0u ? (const char **)malloc(rm->resolved_primitives.len * sizeof(const char *)) : NULL;
        for (size_t j = 0u; j < rm->resolved_primitives.len; ++j) rpk[j] = rm->resolved_primitives.order[j];
        if (rm->resolved_primitives.len > 1u) qsort(rpk, rm->resolved_primitives.len, sizeof(const char *), str_cmp_ptr);
        for (size_t j = 0u; j < rm->resolved_primitives.len; ++j)
        {
            skl2_buf_puts(out_json, j == 0u ? "\n        " : ",\n        ");
            json_escape(out_json, rpk[j]);
            skl2_buf_puts(out_json, ": ");
            json_escape(out_json, (const char *)skl2_map_get(&rm->resolved_primitives, rpk[j]));
        }
        free(rpk);
        skl2_buf_puts(out_json, rm->resolved_primitives.len > 0u ? "\n      },\n      \"version\": " : "},\n      \"version\": ");
        json_escape(out_json, rm->version);
        skl2_buf_puts(out_json, "\n    }");
    }
    free(mk);
    skl2_buf_puts(out_json, plan->models.len > 0u ? "\n  },\n  \"shared_kernels\": {" : "},\n  \"shared_kernels\": {");
    for (size_t i = 0u; i < plan->shared_kernels.len; ++i)
    {
        const char *kn = plan->shared_kernels.order[i];
        Skl2Vec *ml = (Skl2Vec *)skl2_map_get(&plan->shared_kernels, kn);
        skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
        json_escape(out_json, kn);
        skl2_buf_puts(out_json, ": [");
        for (size_t j = 0u; j < ml->len; ++j)
        {
            skl2_buf_puts(out_json, j == 0u ? "\n      " : ",\n      ");
            json_escape(out_json, (const char *)ml->items[j]);
        }
        skl2_buf_puts(out_json, "\n    ]");
    }
    skl2_buf_puts(out_json, plan->shared_kernels.len > 0u ? "\n  },\n  \"unique_kernels\": [" : "},\n  \"unique_kernels\": [");
    for (size_t i = 0u; i < plan->unique_kernels.len; ++i)
    {
        skl2_buf_puts(out_json, i == 0u ? "\n    " : ",\n    ");
        json_escape(out_json, (const char *)plan->unique_kernels.items[i]);
    }
    skl2_buf_puts(out_json, plan->unique_kernels.len > 0u ? "\n  ]\n}\n" : "]\n}\n");
}

static void emit_policy_c99(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const Skl2ModelPlan *plan,
                            const Skl2Map *img_cids, const char *version, const char **prims, size_t prim_count, Skl2Buf *out)
{
    if (unit == NULL || unit->primitives.len == 0u) return;
    Skl2Map pinned;
    skl2_map_init(&pinned);
    if (plan != NULL && plan->models.len == 1u)
    {
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, plan->models.order[0]);
        for (size_t i = 0u; i < rm->resolved_primitives.len; ++i)
        {
            const char *pn = rm->resolved_primitives.order[i];
            const char *pv = (const char *)skl2_map_get(&rm->resolved_primitives, pn);
            const char *col = strchr(pv, ':');
            skl2_map_set(&pinned, pn, col != NULL ? skl2_arena_strndup(a, pv, (size_t)(col - pv)) : (void *)pv);
        }
    }
    const char **plist = NULL;
    size_t pn_cnt = 0u;
    if (prims != NULL && prim_count > 0u)
    {
        plist = prims;
        pn_cnt = prim_count;
    }
    else
    {
        pn_cnt = unit->primitives.len;
        plist = (const char **)malloc(pn_cnt * sizeof(const char *));
        for (size_t i = 0u; i < pn_cnt; ++i) plist[i] = unit->primitives.order[i];
        if (pn_cnt > 1u) qsort(plist, pn_cnt, sizeof(const char *), str_cmp_ptr);
    }
    Skl2Vec tags;
    skl2_vec_init(&tags);
    skl2_vec_push(&tags, (void *)"SKL2_TAG_NONE");
    Skl2Buf body;
    skl2_buf_init(&body);
    for (size_t i = 0u; i < pn_cnt; ++i)
    {
        const char *pn = plist[i];
        const char *pver = skl2_map_has(&pinned, pn) ? (const char *)skl2_map_get(&pinned, pn) : version;
        void *obj_p = NULL;
        skl2_resolve_version(err, &unit->primitives, pn, pver, "primitive", &obj_p);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
        Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
        Skl2KvVal *polv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
        if (vars == NULL || vars->kind != KV_BLOCK || vars->block->fields.len == 0u ||
            polv == NULL || polv->kind != KV_POLICY || polv->policy == NULL) continue;
        const char *dot = strrchr(pn, '.');
        const char *con_raw = kv_str_or(pd->spec, "concept", dot != NULL ? dot + 1 : pn);
        char con[128], con_u[128];
        skl2_cid(con_raw, con, sizeof(con));
        skl2_cid_upper(con_raw, con_u, sizeof(con_u));
        Skl2Map vmap;
        skl2_map_init(&vmap);
        skl2_buf_printf(&body, "typedef enum Skl2Variant_%s { ", con);
        for (size_t v = 0u; v < vars->block->fields.len; ++v)
        {
            const char *vn = vars->block->fields.order[v];
            char vn_u[128];
            skl2_cid_upper(vn, vn_u, sizeof(vn_u));
            char *en = skl2_arena_sprintf(a, "SKL2_VAR_%s_%s", con_u, vn_u);
            skl2_map_set(&vmap, vn, en);
            skl2_buf_printf(&body, "%s%s = %zu", v > 0u ? ", " : "", en, v);
        }
        skl2_buf_printf(&body, " } Skl2Variant_%s;\n", con);
        Skl2Vec params, rule_c, rule_t;
        skl2_vec_init(&params); skl2_vec_init(&rule_c); skl2_vec_init(&rule_t);
        for (size_t r = 0u; r < polv->policy->rule_count; ++r)
        {
            skl2_vec_push(&rule_c, policy_c_expr(a, err, polv->policy->rules[r].cond, &params, &tags, pd->file, pd->line));
            skl2_vec_push(&rule_t, skl2_map_get(&vmap, polv->policy->rules[r].target));
        }
        skl2_buf_printf(&body, "SKL2_INLINE Skl2Variant_%s Skl2Select_%s(", con, con);
        if (params.len == 0u) skl2_buf_puts(&body, "void");
        else
        {
            for (size_t p = 0u; p < params.len; ++p)
                skl2_buf_printf(&body, "%suint32_t %s", p > 0u ? ", " : "", (const char *)params.items[p]);
        }
        skl2_buf_puts(&body, ") { ");
        for (size_t r = 0u; r < rule_c.len; ++r)
        {
            const char *cs = (const char *)rule_c.items[r];
            const char *ts = (const char *)rule_t.items[r];
            if (cs[0] == '(') skl2_buf_printf(&body, "if %s return %s; ", cs, ts);
            else skl2_buf_printf(&body, "if (%s) return %s; ", cs, ts);
        }
        const char *dflt_vn = polv->policy->default_target != NULL ? polv->policy->default_target : vars->block->fields.order[0];
        skl2_buf_printf(&body, "return %s; }\n", (const char *)skl2_map_get(&vmap, dflt_vn));
        if (img_cids != NULL && img_cids->len > 0u)
        {
            Skl2Buf kcases;
            skl2_buf_init(&kcases);
            for (size_t v = 0u; v < vars->block->fields.len; ++v)
            {
                const char *vn = vars->block->fields.order[v];
                Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars->block->fields, vn);
                if (vs == NULL || vs->kind != KV_BLOCK) continue;
                const char *kn = kv_str_or(vs->block, "kernel", "");
                char kcid[256];
                skl2_cid(kn, kcid, sizeof(kcid));
                if (skl2_map_has(img_cids, kcid))
                    skl2_buf_printf(&kcases, "case %s: return SKL2_ORD_%s; ", (const char *)skl2_map_get(&vmap, vn), kcid);
            }
            if (kcases.len > 0u)
                skl2_buf_printf(&body, "SKL2_INLINE Skl2KernelOrdinal Skl2Ordinal_%s(Skl2Variant_%s v) { switch (v) { %sdefault: return SKL2_ORD_COUNT; } }\n",
                                con, con, (const char *)kcases.data);
            skl2_buf_free(&kcases);
        }
        skl2_vec_free(&params); skl2_vec_free(&rule_c); skl2_vec_free(&rule_t);
        skl2_map_free(&vmap);
    }
    skl2_buf_puts(out, "typedef enum Skl2PolicyTag { ");
    for (size_t i = 0u; i < tags.len; ++i)
        skl2_buf_printf(out, "%s%s = %zu", i > 0u ? ", " : "", (const char *)tags.items[i], i);
    skl2_buf_puts(out, " } Skl2PolicyTag;\n");
    if (body.len > 0u) skl2_buf_push(out, body.data, body.len);
    skl2_buf_free(&body);
    skl2_vec_free(&tags);
    if (prims == NULL || prim_count == 0u) free((void *)plist);
    skl2_map_free(&pinned);
}

void skl2_emit_policy_header(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *prim_name,
                             const char *version, const Skl2ModelPlan *plan, const char *fallback_include, Skl2Buf *out)
{
    const char **prims = NULL;
    size_t pcount = 0u;
    if (prim_name != NULL)
    {
        pcount = 1u;
        prims = &prim_name;
    }
    else
    {
        pcount = unit->primitives.len;
        prims = pcount > 0u ? (const char **)malloc(pcount * sizeof(const char *)) : NULL;
        for (size_t i = 0u; i < pcount; ++i) prims[i] = unit->primitives.order[i];
        if (pcount > 1u) qsort(prims, pcount, sizeof(const char *), str_cmp_ptr);
    }
    Skl2Map pinned;
    skl2_map_init(&pinned);
    if (plan != NULL && plan->models.len == 1u)
    {
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, plan->models.order[0]);
        for (size_t i = 0u; i < rm->resolved_primitives.len; ++i)
        {
            const char *pn = rm->resolved_primitives.order[i];
            const char *pv = (const char *)skl2_map_get(&rm->resolved_primitives, pn);
            const char *col = strchr(pv, ':');
            skl2_map_set(&pinned, pn, col != NULL ? skl2_arena_strndup(a, pv, (size_t)(col - pv)) : (void *)pv);
        }
    }
    int all_latest = 1;
    for (size_t i = 0u; i < pcount; ++i)
    {
        const char *pver = skl2_map_has(&pinned, prims[i]) ? (const char *)skl2_map_get(&pinned, prims[i]) : version;
        const char *v1 = skl2_resolve_version(err, &unit->primitives, prims[i], pver, "primitive", NULL);
        const char *vl = skl2_resolve_version(err, &unit->primitives, prims[i], "latest", "primitive", NULL);
        if (strcmp(v1, vl) != 0) all_latest = 0;
    }
    if (fallback_include != NULL && all_latest)
    {
        skl2_buf_printf(out, "#include \"%s\"\n", fallback_include);
        if (prim_name == NULL) free((void *)prims);
        skl2_map_free(&pinned);
        return;
    }
    char guard[128];
    skl2_cid_upper(pcount == 1u ? prims[0] : "ALL", guard, sizeof(guard));
    skl2_buf_printf(out,
        "#ifndef SKL2_POLICY_%s_H\n#define SKL2_POLICY_%s_H\n#include <stdint.h>\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "#ifndef SKL2_INLINE\n#if defined(__GNUC__) || defined(__clang__)\n"
        "#define SKL2_INLINE static inline __attribute__((unused))\n#else\n"
        "#define SKL2_INLINE static inline\n#endif\n#endif\n", guard, guard);
    for (size_t i = 0u; i < pcount; ++i)
    {
        const char *pn = prims[i];
        const char *pver = skl2_map_has(&pinned, pn) ? (const char *)skl2_map_get(&pinned, pn) : version;
        void *obj_p = NULL;
        const char *ver = skl2_resolve_version(err, &unit->primitives, pn, pver, "primitive", &obj_p);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
        const char *dot = strrchr(pn, '.');
        char con_u[128];
        skl2_cid_upper(kv_str_or(pd->spec, "concept", dot != NULL ? dot + 1 : pn), con_u, sizeof(con_u));
        char hex[SKL2_SHA256_HEX_LEN];
        canon_sha256_kv_block(pd->spec, hex);
        hex[16] = '\0';
        skl2_buf_printf(out, "#define SKL2_%s_VERSION \"%s\"\n#define SKL2_%s_SHA256 \"%s\"\n", con_u, ver, con_u, hex);
        Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
        if (vars != NULL && vars->kind == KV_BLOCK && vars->block->fields.len > 0u)
        {
            Skl2KvVal *v0 = (Skl2KvVal *)skl2_map_get(&vars->block->fields, vars->block->fields.order[0]);
            if (v0 != NULL && v0->kind == KV_BLOCK)
            {
                const char **fks = v0->block->fields.len > 0u ? (const char **)malloc(v0->block->fields.len * sizeof(const char *)) : NULL;
                for (size_t j = 0u; j < v0->block->fields.len; ++j) fks[j] = v0->block->fields.order[j];
                if (v0->block->fields.len > 1u) qsort(fks, v0->block->fields.len, sizeof(const char *), str_cmp_ptr);
                for (size_t j = 0u; j < v0->block->fields.len; ++j)
                {
                    if (fks[j][0] == '_') continue;
                    Skl2KvVal *fv = (Skl2KvVal *)skl2_map_get(&v0->block->fields, fks[j]);
                    char fk_u[128];
                    skl2_cid_upper(fks[j], fk_u, sizeof(fk_u));
                    if (fv->kind == KV_BOOL)
                        skl2_buf_printf(out, "#define SKL2_%s_%s %du\n", con_u, fk_u, fv->bval ? 1 : 0);
                    else if (fv->kind == KV_INT)
                    {
                        int is_ull = fv->ival > 0xFFFFFFFFll || strstr(fks[j], "bytes") != NULL;
                        skl2_buf_printf(out, "#define SKL2_%s_%s %" PRId64 "%s\n", con_u, fk_u, fv->ival, is_ull ? "ull" : "u");
                    }
                }
                free(fks);
            }
        }
    }
    emit_policy_c99(a, err, unit, plan, NULL, version, prims, pcount, out);
    skl2_buf_puts(out, "#ifdef __cplusplus\n}\n#endif\n#endif\n");
    if (prim_name == NULL) free((void *)prims);
    skl2_map_free(&pinned);
}

static const char *c99_param_type(const char *pkind)
{
    if (strcmp(pkind, "ptr") == 0) return "SparkDeviceAddress";
    if (strcmp(pkind, "u64") == 0) return "uint64_t";
    if (strcmp(pkind, "u32") == 0) return "uint32_t";
    if (strcmp(pkind, "i32") == 0) return "int32_t";
    if (strcmp(pkind, "f32") == 0) return "float";
    if (strcmp(pkind, "u16") == 0) return "uint16_t";
    if (strcmp(pkind, "u8") == 0) return "uint8_t";
    return "const void *";
}

void skl2_emit_c_header(Skl2Arena *a, Skl2Err *err, Skl2KernelImage *const *images, size_t count,
                        const Skl2ModelPlan *plan, const char *arch, const Skl2Unit *unit, Skl2Buf *out)
{
    char guard[128];
    snprintf(guard, sizeof(guard), "LAUNCH");
    Skl2Buf mdefs;
    skl2_buf_init(&mdefs);
    if (plan != NULL && plan->models.len == 1u)
    {
        const char *mn = plan->models.order[0];
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, mn);
        skl2_cid_upper(mn, guard, sizeof(guard));
        const char **fks = rm->spec->fields.len > 0u ? (const char **)malloc(rm->spec->fields.len * sizeof(const char *)) : NULL;
        for (size_t i = 0u; i < rm->spec->fields.len; ++i) fks[i] = rm->spec->fields.order[i];
        if (rm->spec->fields.len > 1u) qsort(fks, rm->spec->fields.len, sizeof(const char *), str_cmp_ptr);
        for (size_t i = 0u; i < rm->spec->fields.len; ++i)
        {
            Skl2KvVal *fv = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, fks[i]);
            char mk[128]; skl2_cid_upper(fks[i], mk, sizeof(mk));
            if (fv->kind == KV_BOOL) skl2_buf_printf(&mdefs, "#define SKL2_%s_%s %du\n", guard, mk, fv->bval ? 1 : 0);
            else if (fv->kind == KV_INT) skl2_buf_printf(&mdefs, "#define SKL2_%s_%s %" PRId64 "u\n", guard, mk, fv->ival);
            else if (fv->kind == KV_FLOAT) skl2_buf_printf(&mdefs, "#define SKL2_%s_%s %.9gf\n", guard, mk, fv->fval);
        }
        free(fks);
    }
    Skl2Map img_cids;
    skl2_map_init(&img_cids);
    char **cids = (char **)skl2_arena_alloc(a, (count > 0u ? count : 1u) * sizeof(char *));
    for (size_t i = 0u; i < count; ++i)
    {
        char tmp[256];
        skl2_cid(images[i]->name, tmp, sizeof(tmp));
        cids[i] = skl2_arena_strdup(a, tmp);
        skl2_map_set(&img_cids, cids[i], (void *)1);
    }
    skl2_buf_printf(out,
        "#ifndef SKL2_%s_H\n#define SKL2_%s_H\n#include <stdint.h>\n#include <string.h>\n#include \"sparkpipe/spark_device.h\"\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "#if defined(__GNUC__) || defined(__clang__)\n#define SKL2_INLINE static inline __attribute__((unused))\n#else\n#define SKL2_INLINE static inline\n#endif\n"
        "#define SKL2_%s_ARCH \"%s\"\n", guard, guard, guard, arch);
    if (mdefs.len > 0u) skl2_buf_push(out, mdefs.data, mdefs.len);
    skl2_buf_free(&mdefs);
    skl2_buf_puts(out, "typedef enum Skl2KernelOrdinal { ");
    for (size_t i = 0u; i < count; ++i)
        skl2_buf_printf(out, "SKL2_ORD_%s = %zu, ", cids[i], i);
    skl2_buf_printf(out, "SKL2_ORD_COUNT = %zu } Skl2KernelOrdinal;\n", count);
    skl2_buf_printf(out, "typedef struct Skl2Module { SparkDeviceLibrary *library; SparkDeviceKernel *kernels[%zu]; } Skl2Module;\n", count > 0u ? count : 1u);
    skl2_buf_printf(out, "static const char *const kSkl2KernelNames[%zu] = { ", count > 0u ? count : 1u);
    for (size_t i = 0u; i < count; ++i)
        skl2_buf_printf(out, "%s\"%s\"", i > 0u ? ", " : "", images[i]->name);
    skl2_buf_puts(out, " };\n");
    emit_policy_c99(a, err, unit, plan, &img_cids, "latest", NULL, 0u, out);
    skl2_map_free(&img_cids);
    Skl2Buf layout_cases, launch_fns;
    skl2_buf_init(&layout_cases);
    skl2_buf_init(&launch_fns);
    for (size_t i = 0u; i < count; ++i)
    {
        const Skl2KernelImage *k = images[i];
        const char *cid = cids[i];
        skl2_buf_printf(out, "static const SparkDeviceParameter kSkl2Layout_%s[%zu] = { ", cid, k->param_count > 0u ? k->param_count : 1u);
        if (k->param_count == 0u) skl2_buf_puts(out, "{ 0u, 0u, 1u }");
        else
        {
            for (size_t p = 0u; p < k->param_count; ++p)
                skl2_buf_printf(out, "%s{ %uu, %uu, %uu }", p > 0u ? ", " : "", k->params[p].offset, k->params[p].bytes, k->params[p].align);
        }
        skl2_buf_printf(out, " };\n#define SKL2_PARAM_BYTES_%s %uu\n#define SKL2_BLOCK_THREADS_%s %uu\n#define SKL2_STATIC_SMEM_%s %uu\n",
                        cid, k->param_bytes, cid, k->max_threads, cid, k->smem_bytes);
        skl2_buf_printf(&layout_cases, "\tcase SKL2_ORD_%s: *count = %zuu; *bytes = %uu; return kSkl2Layout_%s;\n",
                        cid, k->param_count, k->param_bytes, cid);
        skl2_buf_printf(&launch_fns, "SKL2_INLINE SparkStatus Skl2Launch_%s(SparkDeviceQueue *queue, const Skl2Module *mod, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t shared_bytes, uint32_t dependent", cid);
        Skl2Buf copies; skl2_buf_init(&copies);
        for (size_t p = 0u; p < k->param_count; ++p)
        {
            char pnm[128]; skl2_cid(k->params[p].name, pnm, sizeof(pnm));
            const char *ct = c99_param_type(k->params[p].kind);
            int ends_star = ct[strlen(ct) - 1u] == '*';
            skl2_buf_printf(&launch_fns, ends_star ? ", %sp_%s_%zu" : ", %s p_%s_%zu", ct, pnm, p);
            int is_b8 = strcmp(k->params[p].kind, "b8") == 0;
            skl2_buf_printf(&copies, "\tmemcpy(buf + %uu, %sp_%s_%zu, %uu);\n", k->params[p].offset, is_b8 ? "" : "&", pnm, p, k->params[p].bytes);
        }
        skl2_buf_printf(&launch_fns, ") {\n\tuint8_t buf[%u]; SparkDeviceLaunch launch; memset(buf, 0, sizeof(buf));\n", k->param_bytes > 0u ? k->param_bytes : 1u);
        if (copies.len > 0u) skl2_buf_push(&launch_fns, copies.data, copies.len);
        skl2_buf_free(&copies);
        skl2_buf_printf(&launch_fns,
            "\tmemset(&launch, 0, sizeof(launch)); launch.groups.x = gx; launch.groups.y = gy; launch.groups.z = gz;\n"
            "\tlaunch.threads.x = SKL2_BLOCK_THREADS_%s; launch.threads.y = 1u; launch.threads.z = 1u;\n"
            "\tlaunch.shared_bytes = shared_bytes; launch.constant_bytes = %uu; launch.constants = %s; launch.dependent = dependent;\n"
            "\treturn SparkDeviceKernelLaunch(queue, mod->kernels[SKL2_ORD_%s], &launch); }\n",
            cid, k->param_bytes, k->param_bytes > 0u ? "buf" : "0", cid);
    }
    skl2_buf_puts(out,
        "SKL2_INLINE void Skl2ModuleUnload(Skl2Module *mod) { uint32_t i; if (mod == 0) return; for (i = 0u; i < (uint32_t)SKL2_ORD_COUNT; ++i) { if (mod->kernels[i] != 0) SparkDeviceKernelDestroy(mod->kernels[i]); mod->kernels[i] = 0; } if (mod->library != 0) SparkDeviceLibraryUnload(mod->library); mod->library = 0; }\n"
        "SKL2_INLINE SparkStatus Skl2ModuleLoad(Skl2Module *mod, const char *cubin_path, const char *owner) { SparkStatus st; uint32_t i; if (mod == 0 || cubin_path == 0) return SPARK_STATUS_INVALID_ARGUMENT; memset(mod, 0, sizeof(*mod)); st = SparkDeviceLibraryLoad(&mod->library, cubin_path, owner); if (st != SPARK_STATUS_OK) return st; for (i = 0u; i < (uint32_t)SKL2_ORD_COUNT; ++i) { st = SparkDeviceKernelCreate(&mod->kernels[i], mod->library, kSkl2KernelNames[i]); if (st != SPARK_STATUS_OK) { Skl2ModuleUnload(mod); return st; } } return SPARK_STATUS_OK; }\n"
        "SKL2_INLINE const SparkDeviceParameter *Skl2KernelLayout(Skl2KernelOrdinal ord, uint32_t *count, uint32_t *bytes) { switch (ord) {\n");
    if (layout_cases.len > 0u) skl2_buf_push(out, layout_cases.data, layout_cases.len);
    skl2_buf_puts(out, "\tdefault: *count = 0u; *bytes = 0u; return 0; } }\n");
    if (launch_fns.len > 0u) skl2_buf_push(out, launch_fns.data, launch_fns.len);
    skl2_buf_puts(out, "#ifdef __cplusplus\n}\n#endif\n#endif\n");
    skl2_buf_free(&layout_cases);
    skl2_buf_free(&launch_fns);
}

static void emit_hex_array(const uint8_t *data, size_t len, Skl2Buf *out)
{
    for (size_t i = 0u; i < len; i += 24u)
    {
        skl2_buf_push_u8(out, '\t');
        size_t lim = i + 24u < len ? i + 24u : len;
        for (size_t j = i; j < lim; ++j)
            skl2_buf_printf(out, "%s0x%02x", j > i ? "," : "", data[j]);
        skl2_buf_puts(out, ",\n");
    }
}

void skl2_emit_embedded_c_header(Skl2KernelImage *const *images, size_t count, const uint8_t *cubin, size_t cubin_len,
                                 const char *manifest, size_t manifest_len, const char *prefix, Skl2Buf *out)
{
    char up[128];
    skl2_cid_upper(prefix, up, sizeof(up));
    const char *u = "__attribute__((unused)) ";
    skl2_buf_printf(out, "#ifndef %s_EMBEDDED_H\n#define %s_EMBEDDED_H\n#include <stdint.h>\nenum %sId { ", up, up, prefix);
    for (size_t i = 0u; i < count; ++i)
    {
        char cid[256]; skl2_cid(images[i]->name, cid, sizeof(cid));
        skl2_buf_printf(out, "%s_%s = %zu, ", up, cid, i);
    }
    skl2_buf_printf(out, "%s_COUNT = %zu };\n", up, count);
    skl2_buf_printf(out, "static const char *const %sk%sNames[%zu] = { ", u, prefix, count > 0u ? count : 1u);
    for (size_t i = 0u; i < count; ++i)
        skl2_buf_printf(out, "%s\"%s\"", i > 0u ? ", " : "", images[i]->name);
    skl2_buf_puts(out, " };\n");
    skl2_buf_printf(out, "static const uint8_t %sk%sCubin[%zu] = {\n", u, prefix, cubin_len);
    emit_hex_array(cubin, cubin_len, out);
    skl2_buf_puts(out, "};\n");
    uint8_t *mb = (uint8_t *)malloc(manifest_len + 1u);
    if (manifest_len > 0u) memcpy(mb, manifest, manifest_len);
    mb[manifest_len] = 0u;
    skl2_buf_printf(out, "static const uint8_t %sk%sManifest[%zu] = {\n", u, prefix, manifest_len + 1u);
    emit_hex_array(mb, manifest_len + 1u, out);
    free(mb);
    skl2_buf_printf(out,
        "};\n#ifdef SPARKPIPE_SPARK_GPU_H\n"
        "static inline %sSparkGpuError %sLaunchArgs(uint32_t id, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t dep, size_t sh, SparkGpuStream s, const SparkGpuArg *a, uint32_t n) { return SparkGpuLaunchArgs(k%sCubin, k%sCubin, (uint64_t)sizeof(k%sCubin), (const char *)k%sManifest, (uint64_t)sizeof(k%sManifest) - 1u, k%sNames, (uint32_t)%s_COUNT, id, gx, gy, gz, bx, 1u, 1u, dep, sh, s, a, n); }\n",
        u, prefix, prefix, prefix, prefix, prefix, prefix, prefix, up);
    for (size_t i = 0u; i < count; ++i)
    {
        const Skl2KernelImage *k = images[i];
        char cid[256]; skl2_cid(k->name, cid, sizeof(cid));
        skl2_buf_printf(out, "static inline %sSparkGpuError %s_%s(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s", u, prefix, cid);
        for (size_t p = 0u; p < k->param_count; ++p)
        {
            const char *pk = k->params[p].kind;
            if (strcmp(pk, "ptr") == 0) skl2_buf_printf(out, ", const void *p_%zu", p);
            else
            {
                const char *ct = c99_param_type(pk);
                int ends_star = ct[strlen(ct) - 1u] == '*';
                skl2_buf_printf(out, ends_star ? ", %sp_%zu" : ", %s p_%zu", ct, p);
            }
        }
        skl2_buf_puts(out, ") { ");
        if (k->param_count == 0u)
        {
            skl2_buf_printf(out, "return %sLaunchArgs((uint32_t)%s_%s, gx, gy, gz, %uu, dep, sh, s, 0, 0u); }\n",
                            prefix, up, cid, k->max_threads);
        }
        else
        {
            skl2_buf_printf(out, "const SparkGpuArg a[%zu] = { ", k->param_count);
            for (size_t p = 0u; p < k->param_count; ++p)
            {
                const char *pk = k->params[p].kind;
                if (p > 0u) skl2_buf_puts(out, ", ");
                if (strcmp(pk, "ptr") == 0) skl2_buf_printf(out, "SparkGpuArgP(p_%zu)", p);
                else if (strcmp(pk, "u64") == 0) skl2_buf_printf(out, "SparkGpuArgU64(p_%zu)", p);
                else if (strcmp(pk, "u32") == 0) skl2_buf_printf(out, "SparkGpuArgU32(p_%zu)", p);
                else if (strcmp(pk, "i32") == 0) skl2_buf_printf(out, "SparkGpuArgU32((uint32_t)p_%zu)", p);
                else if (strcmp(pk, "f32") == 0) skl2_buf_printf(out, "SparkGpuArgF32(p_%zu)", p);
                else if (strcmp(pk, "u8") == 0) skl2_buf_printf(out, "SparkGpuArgU8(p_%zu)", p);
                else if (strcmp(pk, "u16") == 0) skl2_buf_printf(out, "SparkGpuArgBuf(&p_%zu, 2u, 2u)", p);
                else skl2_buf_printf(out, "SparkGpuArgBuf(p_%zu, %uu, %uu)", p, k->params[p].bytes, k->params[p].align);
            }
            skl2_buf_printf(out, " }; return %sLaunchArgs((uint32_t)%s_%s, gx, gy, gz, %uu, dep, sh, s, a, %zuu); }\n",
                            prefix, up, cid, k->max_threads, k->param_count);
        }
    }
    skl2_buf_puts(out, "#endif\n#endif\n");
}
