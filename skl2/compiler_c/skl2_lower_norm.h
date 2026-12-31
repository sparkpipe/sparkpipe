static int32_t str_starts_with(sk_ch *s, sk_ch *pfx) {
    return strncmp(s, pfx, strlen(pfx)) == 0;
}

static int32_t is_pdl_wait(sk_ch *s) {
    return skl2_pipe_has("|pdl_wait|acqbulk|", s);
}

static int32_t is_pdl_release(sk_ch *s) {
    return skl2_pipe_has("|pdl_release|preexit|", s);
}

static int32_t has_prefix_in(sk_ch *s, sk_ch *const *l, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        if (str_starts_with(s, l[i]))
            return 1;
    }
    return 0;
}

static int32_t is_store_call(sk_ch *s) {
    return skl2_pipe_has(
        "|stg256|stg256_sys|stg128|stg128_stream|stg128_sys|stg64|stg64_sys|stg64_gpu|stg64_rel_sys|stg64"
        "_rel_gpu|stg32|stg32_stream|stg32_sys|stg32_rel_sys|stg16|stg16_sys|stg8|stg8_sys|atomg_add_u32|"
        "atomg_max_u32|atomg_exch_u32|atomg_add_u64|atomg_max_u64|atomg_cas_u64|atomg_add_f32|atomg_add_b"
        "f16x2|redg_add_f32|redg_add_bf16x2|", s);
}

static int32_t is_mem_call_prefix(sk_ch *s) {
    static sk_ch *const kPfx[] = {
        "ldg", "lds", "stg", "sts", "dyn_lds", "dyn_sts",
        "atomg", "redg_", "tma_load", "ldsm_", "cluster_lds32"
    };
    return has_prefix_in(s, kPfx, ARRAY_LEN(kPfx));
}

static int32_t is_load_call_prefix(sk_ch *s) {
    static sk_ch *const kPfx[] = {
        "ldg", "lds", "dyn_lds", "atomg", "tma_load", "ldsm_", "cluster_lds32"
    };
    return !str_starts_with(s, "ldgsts") && has_prefix_in(s, kPfx, ARRAY_LEN(kPfx));
}

static sk_ch **map_sorted_keys(sk_ct5 *m, int32_t skip_priv, size_t *out_n) {
    size_t n = 0u;
    sk_ch **ks = m->len ? (sk_ch **)skl2_xmalloc(m->len * sizeof(*ks)) : NULL;
    for (size_t i = 0u; i < m->len; ++i) {
        if (!skip_priv || m->order[i][0] != '_')
            ks[n++] = m->order[i];
    }
    if (n > 1u)
        qsort(ks, n, sizeof(*ks), skl2_str_cmp_ptr);
    *out_n = n;
    return ks;
}

static void map_copy_keys(sk_ct5 *src, Skl2Map *dst) {
    for (size_t i = 0u; i < src->len; ++i)
        skl2_map_set(dst, src->order[i], (void *)1);
}

static void map_copy_vals(sk_ct5 *src, Skl2Map *dst, sk_ch *skip) {
    for (size_t i = 0u; i < src->len; ++i) {
        if (!skip || !skl2_streq(src->order[i], skip)) {
            skl2_map_set(dst, src->order[i], skl2_map_get(src, src->order[i]));
        }
    }
}

static void map_add_strs(Skl2Map *dst, sk_ch *const *strs, size_t n) {
    for (size_t i = 0u; i < n; ++i)
        skl2_map_set(dst, strs[i], (void *)1);
}

static void vec_push_unique_str(Skl2Vec *v, sk_ch *s) {
    for (size_t i = 0u; i < v->len; ++i) {
        if (strcmp((sk_ch *)v->items[i], s) == 0)
            return;
    }
    skl2_vec_push(v, (void *)s);
}

static void vec_sort_dedup(Skl2Vec *v) {
    if (v->len <= 1u)
        return;
    qsort(v->items, v->len, sizeof(void *), skl2_str_cmp_ptr);
    size_t w = 1u;
    for (size_t i = 1u; i < v->len; ++i) {
        if (strcmp((sk_ch *)v->items[i], (sk_ch *)v->items[w - 1u]) != 0) {
            v->items[w++] = v->items[i];
        }
    }
    v->len = w;
}

static char *str_lower(Skl2Arena *a, sk_ch *s) {
    size_t n = strlen(s);
    char *o = ARENA_ARR(a, char, n + 1u);
    for (size_t i = 0u; i < n; ++i)
        o[i] = (char)tolower((uint8_t)s[i]);
    o[n] = '\0';
    return o;
}

typedef struct {
    sk_ch *name, *file;
    int32_t line, is_macro;
    sk_ct11 *body;
    sk_ct14 *kd;
    sk_ct15 *md;
} UnitOwner;

static int32_t unit_owner_at(sk_ct27 *u, size_t idx, UnitOwner *o) {
    if (idx < u->macros.len) {
        sk_ct15 *md = skl2_map_get(&u->macros, u->macros.order[idx]);
        *o = (UnitOwner){ u->macros.order[idx], md->file, md->line, 1, &md->body, NULL, md };
        return 1;
    }
    idx -= u->macros.len;
    if (idx < u->templates.len) {
        sk_ct14 *kd = skl2_map_get(&u->templates, u->templates.order[idx]);
        *o = (UnitOwner){ kd->name, kd->file, kd->line, 0, &kd->body, kd, NULL };
        return 1;
    }
    idx -= u->templates.len;
    if (idx < u->kernels.len) {
        sk_ct14 *kd = (sk_ct14 *)u->kernels.items[idx];
        *o = (UnitOwner){ kd->name, kd->file, kd->line, 0, &kd->body, kd, NULL };
        return 1;
    }
    return 0;
}

typedef struct {
    Skl2Vec *rv, *cv;
    Skl2Map *rs, *cs;
} RefCtx;

static void ref_expr_cb(const Skl2Expr *e, void *ctx) {
    RefCtx *rc = (RefCtx *)ctx;
    if (e->kind == EXPR_IDENT) {
        if (rc->rv)
            skl2_vec_push(rc->rv, (void *)e->sval);
        if (rc->rs)
            skl2_map_set(rc->rs, e->sval, (void *)1);
    } else if (e->kind == EXPR_CALL) {
        if (rc->cv)
            skl2_vec_push(rc->cv, (void *)e->sval);
        if (rc->cs)
            skl2_map_set(rc->cs, e->sval, (void *)1);
    }
}

static void walk_expr_refs(const Skl2Expr *e, Skl2Vec *rv, Skl2Map *rs, Skl2Vec *cv, Skl2Map *cs) {
    RefCtx rc = { rv, cv, rs, cs };
    walk_expr(e, ref_expr_cb, &rc);
}

static int32_t collect_refs_cb(const Skl2Stmt *st, void *ctx) {
    walk_stmt_exprs(st, 1, ref_expr_cb, ctx);
    return 0;
}

static void collect_refs_and_calls(sk_ct11 *stmts, Skl2Map *refs, Skl2Map *calls) {
    RefCtx rc = { NULL, NULL, refs, calls };
    walk_stmts(stmts, collect_refs_cb, &rc);
}

static int32_t count_stmts_cb(const Skl2Stmt *st, void *ctx) {
    if (st->kind != STMT_UNROLL)
        (*(size_t *)ctx)++;
    return 0;
}

static size_t count_stmts(sk_ct11 *stmts) {
    size_t n = 0u;
    walk_stmts(stmts, count_stmts_cb, &n);
    return n;
}

static int32_t flat_stmts_cb(const Skl2Stmt *st, void *ctx) {
    skl2_vec_push((Skl2Vec *)ctx, (void *)st);
    return 0;
}



static void ccn_expr_cb(const Skl2Expr *e, void *ctx) {
    int32_t is_logic = e->kind == EXPR_BIN && (skl2_streq(e->op, "&&") || skl2_streq(e->op, "||"));
    if (e->kind == EXPR_TERNARY || is_logic)
        (*(int32_t *)ctx)++;
}

static int32_t expr_ccn(const Skl2Expr *e) {
    int32_t c = 0;
    walk_expr(e, ccn_expr_cb, &c);
    return c;
}

static void ccn_and_depth(sk_ct11 *, int32_t, int32_t *, int32_t *);

static void ccn_if_stmt(const Skl2Stmt *st, int32_t depth, int32_t *ccn, int32_t *maxd) {
    int32_t c1 = 0, d1 = depth;
    ccn_and_depth(&st->body, depth + 1, &c1, &d1);
    *ccn += 1 + expr_ccn(st->e1) + c1;
    if (d1 > *maxd)
        *maxd = d1;
    if (!st->else_body.len)
        return;
    Skl2StmtKind ek = st->else_body.items[0]->kind;
    int32_t is_elif = st->else_body.len == 1u && (ek == STMT_IF || ek == STMT_IF_CONSTEXPR), c2 = 0, d2 = depth;
    ccn_and_depth(&st->else_body, is_elif ? depth : depth + 1, &c2, &d2);
    *ccn += c2;
    if (d2 > *maxd)
        *maxd = d2;
}

static void ccn_one_stmt(const Skl2Stmt *st, int32_t depth, int32_t *ccn, int32_t *maxd) {
    int32_t c1 = 0, d1 = depth, c2 = 0, d2 = depth;
    switch (st->kind) {
    case STMT_IF:
        ccn_if_stmt(st, depth, ccn, maxd);
        return;
    case STMT_IF_CONSTEXPR:
    case STMT_UNROLL:
        ccn_and_depth(&st->body, depth, &c1, &d1);
        if (st->kind == STMT_IF_CONSTEXPR && st->else_body.len > 0u)
            ccn_and_depth(&st->else_body, depth, &c2, &d2);
        *ccn += c1 + c2;
        break;
    case STMT_FOR:
    case STMT_PIPELINE_FOR:
    case STMT_WHILE:
        ccn_and_depth(&st->body, depth + 1, &c1, &d1);
        *ccn += 1 + expr_ccn(st->kind == STMT_WHILE ? st->e1 : st->e2) + c1;
        break;
    case STMT_DECL:
    case STMT_EXPR:
        *ccn += expr_ccn(st->e1);
        break;
    case STMT_ASSIGN:
        *ccn += expr_ccn(st->e1) + expr_ccn(st->e2);
        break;
    default:
        break;
    }
    if (d1 > *maxd)
        *maxd = d1;
    if (d2 > *maxd)
        *maxd = d2;
}

static void ccn_and_depth(sk_ct11 *stmts, int32_t depth, int32_t *out_ccn, int32_t *out_maxd) {
    int32_t ccn = 0, maxd = depth;
    for (size_t i = 0u; i < stmts->len; ++i)
        ccn_one_stmt(stmts->items[i], depth, &ccn, &maxd);
    *out_ccn = ccn;
    *out_maxd = maxd;
}

typedef struct {
    Skl2Arena *a;
    Skl2Map *vmap;
    int32_t nc;
    Skl2Buf *out;
} NormCtx;

static sk_ch *vmap_get(Skl2Arena *a, Skl2Map *vmap, sk_ch *name) {
    sk_ch *v = skl2_map_get(vmap, name);
    if (v)
        return v;
    char *nv = skl2_arena_sprintf(a, "$%zu", vmap->len);
    skl2_map_set(vmap, name, nv);
    return nv;
}

static void norm_expr(NormCtx *, const Skl2Expr *);

static void norm_expr_compound(NormCtx *nx, const Skl2Expr *e) {
    Skl2Buf *out = nx->out;
    if (e->kind == EXPR_UN) {
        skl2_buf_printf(out, "(%s", e->op);
        norm_expr(nx, e->a);
        skl2_buf_push_u8(out, ')');
    } else if (e->kind == EXPR_BIN) {
        skl2_buf_push_u8(out, '(');
        norm_expr(nx, e->a);
        skl2_buf_puts(out, e->op);
        norm_expr(nx, e->b);
        skl2_buf_push_u8(out, ')');
    } else if (e->kind == EXPR_TERNARY) {
        skl2_buf_push_u8(out, '(');
        norm_expr(nx, e->a);
        skl2_buf_push_u8(out, '?');
        norm_expr(nx, e->b);
        skl2_buf_push_u8(out, ':');
        norm_expr(nx, e->c);
        skl2_buf_push_u8(out, ')');
    } else if (e->kind == EXPR_CALL) {
        skl2_buf_printf(out, "%s(", e->sval);
        for (size_t i = 0u; i < e->arg_count; ++i) {
            if (i)
                skl2_buf_push_u8(out, ',');
            norm_expr(nx, e->args[i]);
        }
        skl2_buf_push_u8(out, ')');
    } else if (e->kind == EXPR_INDEX) {
        norm_expr(nx, e->a);
        skl2_buf_push_u8(out, '[');
        norm_expr(nx, e->b);
        skl2_buf_push_u8(out, ']');
    } else if (e->kind == EXPR_FIELD) {
        norm_expr(nx, e->a);
        skl2_buf_printf(out, ".%s", e->sval);
    }
}

static void norm_expr(NormCtx *nx, const Skl2Expr *e) {
    if (!e)
        return;
    if (e->kind == EXPR_INT) {
        if (nx->nc)
            skl2_buf_puts(nx->out, "#I"); else {
            skl2_buf_printf(nx->out, "int:%" PRId64, e->ival);
        }
    } else if (e->kind == EXPR_FLOAT) {
        if (nx->nc)
            skl2_buf_puts(nx->out, "#F"); else {
            skl2_buf_printf(nx->out, "float:%.17g", e->fval);
        }
    } else if (e->kind == EXPR_STR) {
        if (nx->nc)
            skl2_buf_puts(nx->out, "#S"); else {
            skl2_buf_printf(nx->out, "str:%s", e->sval);
        }
    } else if (e->kind == EXPR_IDENT)
        skl2_buf_puts(nx->out, vmap_get(nx->a, nx->vmap, e->sval)); else {
        norm_expr_compound(nx, e);
    }
}

static void norm_stmt(NormCtx *, const Skl2Stmt *);

static void norm_stmt_block(NormCtx *nx, sk_ct11 *list) {
    skl2_buf_push_u8(nx->out, '{');
    for (size_t i = 0u; i < list->len; ++i) {
        if (i) {
            skl2_buf_push_u8(nx->out, ';');
        }
        norm_stmt(nx, list->items[i]);
    }
    skl2_buf_push_u8(nx->out, '}');
}

static void norm_loop_stmt(NormCtx *nx, const Skl2Stmt *st) {
    Skl2Buf *out = nx->out;
    if (st->kind == STMT_UNROLL) {
        skl2_buf_printf(out, "unroll(%s=", vmap_get(nx->a, nx->vmap, st->name));
        norm_expr(nx, st->e1);
        skl2_buf_puts(out, "..");
        norm_expr(nx, st->e2);
        skl2_buf_push_u8(out, ')');
        norm_stmt_block(nx, &st->body);
        return;
    }
    skl2_buf_puts(out, st->kind == STMT_FOR ? "for" : "pipeline_for");
    if (st->e3) {
        skl2_buf_push_u8(out, '[');
        norm_expr(nx, st->e3);
        skl2_buf_push_u8(out, ']');
    }
    skl2_buf_printf(out, "(%s %s=", st->vtype, vmap_get(nx->a, nx->vmap, st->name));
    norm_expr(nx, st->e1);
    skl2_buf_push_u8(out, ';');
    norm_expr(nx, st->e2);
    skl2_buf_push_u8(out, ';');
    if (st->step)
        norm_stmt(nx, st->step);
    skl2_buf_push_u8(out, ')');
    norm_stmt_block(nx, &st->body);
}

static void norm_stmt(NormCtx *nx, const Skl2Stmt *st) {
    Skl2Buf *out = nx->out;
    switch (st->kind) {
    case STMT_SHARED:
    case STMT_REG_ARRAY:
        skl2_buf_printf(out, "%s %s %s[", st->kind == STMT_SHARED ? "shared" : st->storage,
            st->vtype, vmap_get(nx->a, nx->vmap, st->name));
        norm_expr(nx, st->e1);
        skl2_buf_push_u8(out, ']');
        break;
    case STMT_DECL:
        skl2_buf_printf(out, "%s %s %s=", st->storage, st->vtype, vmap_get(nx->a, nx->vmap, st->name));
        norm_expr(nx, st->e1);
        break;
    case STMT_RETURN:
    case STMT_BREAK:
        skl2_buf_puts(out, st->kind == STMT_RETURN ? "ret" : "brk");
        break;
    case STMT_ASSIGN:
        norm_expr(nx, st->e1);
        skl2_buf_puts(out, st->op);
        norm_expr(nx, st->e2);
        break;
    case STMT_EXPR:
        norm_expr(nx, st->e1);
        break;
    case STMT_WHILE:
        skl2_buf_puts(out, "while(");
        norm_expr(nx, st->e1);
        skl2_buf_push_u8(out, ')');
        norm_stmt_block(nx, &st->body);
        break;
    case STMT_IF:
    case STMT_IF_CONSTEXPR:
        skl2_buf_printf(out, "%s(", st->kind == STMT_IF ? "if" : "if_constexpr");
        norm_expr(nx, st->e1);
        skl2_buf_push_u8(out, ')');
        norm_stmt_block(nx, &st->body);
        skl2_buf_puts(out, "else");
        norm_stmt_block(nx, &st->else_body);
        break;
    default:
        norm_loop_stmt(nx, st);
        break;
    }
}

typedef struct {
    sk_ch *owner, *file;
    sk_ct11 *stmts;
} DupItem;

typedef struct {
    sk_ch *owner, *file;
    int32_t line;
    size_t idx;
} DupSeen;

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    size_t window;
    int32_t nc;
    size_t *out_total, *out_cross;
    Skl2Map *dup_pairs, seen;
} DupScanCtx;

static void push_dup_item(Skl2Arena *a, Skl2Vec *out, sk_ch *owner, sk_ch *file, sk_ct11 *stmts) {
    DupItem *di = ARENA_NEW(a, DupItem);
    *di = (DupItem){ owner, file, stmts };
    skl2_vec_push(out, di);
}

static int32_t is_triv_sr_call(const Skl2Expr *e) {
    if (!e || e->kind != EXPR_CALL || e->arg_count != 0u)
        return 0;
    static sk_ch *const kTriv[] = { "tid_x", "warp_id", "lane_id" };
    return is_in_list(e->sval, kTriv, ARRAY_LEN(kTriv)) || str_starts_with(e->sval, "ctaid_");
}

static int32_t is_trivial_decl_stmt(const Skl2Stmt *st) {
    if (st->kind == STMT_REG_ARRAY || st->kind == STMT_SHARED)
        return 1;
    if (st->kind == STMT_DECL) {
        if (!st->e1 || st->e1->kind == EXPR_INT || st->e1->kind == EXPR_FLOAT)
            return 1;
        return is_triv_sr_call(st->e1);
    }
    return st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL &&
           st->e1->arg_count == 0u && skl2_streq(st->e1->sval, "acqbulk");
}

static void record_dup_hit(DupScanCtx *dc, const DupItem *di, const DupSeen *prev) {
    if (dc->out_total)
        (*dc->out_total)++;
    if (dc->out_cross && !skl2_streq(prev->file, di->file)) {
        (*dc->out_cross)++;
    }
    if (!dc->dup_pairs)
        return;
    int32_t ord = strcmp(prev->file, di->file) <= 0;
    sk_ch *f0 = ord ? prev->file : di->file, *f1 = ord ? di->file : prev->file;
    char *pair = SKL2_ASPF(dc, "%s <-> %s", f0, f1);
    size_t *cnt = skl2_map_get(dc->dup_pairs, pair);
    if (!cnt) {
        cnt = ARENA_NEW(dc->a, size_t);
        skl2_map_set(dc->dup_pairs, pair, cnt);
    }
    (*cnt)++;
}

static int32_t window_is_trivial(sk_ct3 *flat, size_t base, size_t win) {
    for (size_t w = 0u; w < win; ++w) {
        if (!is_trivial_decl_stmt((const Skl2Stmt *)flat->items[base + w]))
            return 0;
    }
    return 1;
}

static void hash_stmt_window(DupScanCtx *dc, sk_ct3 *flat, size_t base, char hex[SKL2_SHA256_HEX_LEN]) {
    Skl2Map vmap = {0};
    Skl2Buf nb = {0};
    NormCtx nx = { dc->a, &vmap, dc->nc, &nb };
    for (size_t w = 0u; w < dc->window; ++w) {
        if (w)
            skl2_buf_push_u8(&nb, '\n');
        norm_stmt(&nx, (const Skl2Stmt *)flat->items[base + w]);
    }
    skl2_sha256_hex(nb.data ? nb.data : (sk_cu8 *)"", nb.len, hex);
    hex[16] = '\0';
    skl2_buf_free(&nb);
    skl2_map_free(&vmap);
}

static void scan_dup_one_item(DupScanCtx *dc, const DupItem *di) {
    Skl2Vec flat = {0};
    walk_stmts((di->stmts), flat_stmts_cb, (&flat));
    for (size_t i = 0u; i + dc->window <= flat.len; ++i) {
        if (window_is_trivial(&flat, i, dc->window))
            continue;
        char hex[SKL2_SHA256_HEX_LEN];
        hash_stmt_window(dc, &flat, i, hex);
        DupSeen *prev = skl2_map_get(&dc->seen, hex);
        int32_t ln = ((const Skl2Stmt *)flat.items[i])->line;
        if (!prev) {
            DupSeen *ds = ARENA_NEW(dc->a, DupSeen);
            *ds = (DupSeen){ di->owner, di->file, ln, i };
            skl2_map_set(&dc->seen, skl2_arena_strdup(dc->a, hex), ds);
            continue;
        }
        size_t diff = i > prev->idx ? (i - prev->idx) : (prev->idx - i);
        if (skl2_streq(prev->owner, di->owner) && diff < dc->window)
            continue;
        if (dc->err) {
            skl2_vec_free(&flat);
            skl2_map_free(&dc->seen);
            skl2_fail(dc->err, "E_DUP_SUBTREE", di->file, ln,
                "duplicated %zu-statement subtree in %s matches %s at %s:%d; extract a macro or template",
                dc->window, di->owner, prev->owner, prev->file, prev->line);
        }
        record_dup_hit(dc, di, prev);
    }
    skl2_vec_free(&flat);
}

static void scan_dup_subtrees(DupScanCtx *dc, sk_ct3 *items) {
    for (size_t ii = 0u; ii < items->len; ++ii)
        scan_dup_one_item(dc, (const DupItem *)items->items[ii]);
    skl2_map_free(&dc->seen);
}

