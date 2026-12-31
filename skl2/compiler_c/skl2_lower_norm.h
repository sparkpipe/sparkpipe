static int32_t str_starts_with(sk_cstr s, sk_cstr pfx) {
    return strncmp(s, pfx, strlen(pfx)) == 0;
}

static int32_t is_pdl_wait(sk_cstr s) {
    return skl2_pipe_has("|pdl_wait|acqbulk|", s);
}

static int32_t is_pdl_release(sk_cstr s) {
    return skl2_pipe_has("|pdl_release|preexit|", s);
}

static int32_t has_prefix_in(sk_cstr s, sk_ch *const *l, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        if (str_starts_with(s, l[i]))
            return 1;
    }
    return 0;
}

static int32_t is_store_call(sk_cstr s) {
    return skl2_pipe_has(
        "|stg256|stg256_sys|stg128|stg128_stream|stg128_sys|stg64|stg64_sys|stg64_gpu|stg64_rel_sys|stg64"
        "_rel_gpu|stg32|stg32_stream|stg32_sys|stg32_rel_sys|stg16|stg16_sys|stg8|stg8_sys|atomg_add_u32|"
        "atomg_max_u32|atomg_exch_u32|atomg_add_u64|atomg_max_u64|atomg_cas_u64|atomg_add_f32|atomg_add_b"
        "f16x2|redg_add_f32|redg_add_bf16x2|", s);
}


static int32_t is_load_call_prefix(sk_cstr s) {
    static sk_ch *const kPfx[] = {
        "ldg", "lds", "dyn_lds", "atomg", "tma_load", "ldsm_", "cluster_lds32"
    };
    return !str_starts_with(s, "ldgsts") && has_prefix_in(s, kPfx, ARRAY_LEN(kPfx));
}

static sk_cstrp map_sorted_keys(sk_cmpp m, int32_t skip_priv, sk_szp out_n) {
    size_t n = 0u;
    sk_cstrp ks = m->len ? skl2_xmalloc(m->len * sizeof *ks) : NULL;
    for (size_t i = 0u; i < m->len; ++i) {
        if (!skip_priv || m->order[i][0] != '_')
            ks[n++] = m->order[i];
    }
    if (n > 1u)
        qsort(ks, n, sizeof *ks, skl2_str_cmp_ptr);
    *out_n = n;
    return ks;
}

static void map_copy_keys(sk_cmpp src, sk_mpp dst) {
    for (size_t i = 0u; i < src->len; ++i)
        skl2_map_set(dst, src->order[i], (sk_vp)1);
}

static void map_copy_vals(sk_cmpp src, sk_mpp dst, sk_cstr skip) {
    for (size_t i = 0u; i < src->len; ++i) {
        if (!skip || !skl2_streq(src->order[i], skip))
            skl2_map_set(dst, src->order[i], skl2_map_get(src, src->order[i]));
    }
}

static void map_add_strs(sk_mpp dst, sk_ch *const *strs, size_t n) {
    for (size_t i = 0u; i < n; ++i)
        skl2_map_set(dst, strs[i], (sk_vp)1);
}

static void vec_push_unique_str(sk_vcp v, sk_cstr s) {
    for (size_t i = 0u; i < v->len; ++i) {
        if (skl2_streq((sk_cstr)v->items[i], s))
            return;
    }
    skl2_vec_push(v, (sk_vp)s);
}

static void vec_sort_dedup(sk_vcp v) {
    sk_vpp items_ = v->items;
    if (v->len <= 1u)
        return;
    qsort(items_, v->len, sizeof(sk_vp), skl2_str_cmp_ptr);
    size_t w = 1u;
    for (size_t i = 1u; i < v->len; ++i) {
        if (!skl2_streq((sk_cstr)items_[i], (sk_cstr)items_[w - 1u]))
            items_[w++] = items_[i];
    }
    v->len = w;
}

static sk_str str_lower(sk_arp a, sk_cstr s) {
    size_t n = strlen(s);
    sk_str o = ARENA_ARR(a, char, n + 1u);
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

static int32_t unit_owner_at(sk_cunp u, size_t idx, UnitOwner *o) {
    if (idx < u->macros.len) {
        sk_cmdp md = SK_MG(u->macros, u->macros.order[idx]);
        *o = (UnitOwner){ u->macros.order[idx], md->file, md->line, 1, &md->body, NULL, md };
        return 1;
    }
    idx -= u->macros.len;
    if (idx < u->templates.len) {
        sk_ckdp kd = SK_MG(u->templates, u->templates.order[idx]);
        *o = (UnitOwner){ kd->name, kd->file, kd->line, 0, &kd->body, kd, NULL };
        return 1;
    }
    idx -= u->templates.len;
    if (idx < u->kernels.len) {
        sk_ckdp kd = (sk_ckdp)u->kernels.items[idx];
        *o = (UnitOwner){ kd->name, kd->file, kd->line, 0, &kd->body, kd, NULL };
        return 1;
    }
    return 0;
}

typedef struct {
    Skl2Vec *rv, *cv;
    Skl2Map *rs, *cs;
} RefCtx;

static void ref_expr_cb(sk_cexp e, sk_vp ctx) {
    RefCtx *rc = (RefCtx *)ctx;
    if (e->kind == EXPR_IDENT) {
        if (rc->rv)
            skl2_vec_push(rc->rv, (sk_vp)e->sval);
        if (rc->rs)
            skl2_map_set(rc->rs, e->sval, (sk_vp)1);
    } else if (e->kind == EXPR_CALL) {
        if (rc->cv)
            skl2_vec_push(rc->cv, (sk_vp)e->sval);
        if (rc->cs)
            skl2_map_set(rc->cs, e->sval, (sk_vp)1);
    }
}

static void walk_expr_refs(sk_cexp e, sk_vcp rv, sk_mpp rs, sk_vcp cv, sk_mpp cs) {
    RefCtx rc = { rv, cv, rs, cs };
    walk_expr(e, ref_expr_cb, &rc);
}

static int32_t collect_refs_cb(sk_cstp st, sk_vp ctx) {
    walk_stmt_exprs(st, 1, ref_expr_cb, ctx);
    return 0;
}

static void collect_refs_and_calls(sk_cslp stmts, sk_mpp refs, sk_mpp calls) {
    RefCtx rc = { NULL, NULL, refs, calls };
    walk_stmts(stmts, collect_refs_cb, &rc);
}

static int32_t count_stmts_cb(sk_cstp st, sk_vp ctx) {
    if (st->kind != STMT_UNROLL)
        (*(sk_szp)ctx)++;
    return 0;
}

static size_t count_stmts(sk_cslp stmts) {
    size_t n = 0u;
    walk_stmts(stmts, count_stmts_cb, &n);
    return n;
}

static int32_t flat_stmts_cb(sk_cstp st, sk_vp ctx) {
    skl2_vec_push((sk_vcp)ctx, (sk_vp)st);
    return 0;
}



static void ccn_expr_cb(sk_cexp e, sk_vp ctx) {
    int32_t is_logic = e->kind == EXPR_BIN && (E_OPEQ(e, "&&") || E_OPEQ(e, "||"));
    if (e->kind == EXPR_TERNARY || is_logic)
        (*(sk_i32p)ctx)++;
}

static int32_t expr_ccn(sk_cexp e) {
    int32_t c = 0;
    walk_expr(e, ccn_expr_cb, &c);
    return c;
}

static void ccn_and_depth(sk_cslp , int32_t, sk_i32p , sk_i32p);

static void ccn_if_stmt(sk_cstp st, int32_t depth, sk_i32p ccn, sk_i32p maxd) {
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

static void ccn_one_stmt(sk_cstp st, int32_t depth, sk_i32p ccn, sk_i32p maxd) {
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

static void ccn_and_depth(sk_cslp stmts, int32_t depth, sk_i32p out_ccn, sk_i32p out_maxd) {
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
typedef NormCtx *sk_normctx_p;

static sk_cstr vmap_get(sk_arp a, sk_mpp vmap, sk_cstr name) {
    sk_cstr v = skl2_map_get(vmap, name);
    if (v)
        return v;
    sk_str nv = skl2_arena_sprintf(a, "$%zu", vmap->len);
    skl2_map_set(vmap, name, nv);
    return nv;
}

static void norm_expr(sk_normctx_p , sk_cexp);

static void norm_expr_compound(sk_normctx_p nx, sk_cexp e) {
    sk_bfp out = nx->out;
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

static void norm_expr(sk_normctx_p nx, sk_cexp e) {
    sk_bfp out_ = nx->out;
    if (!e)
        return;
    if (e->kind == EXPR_INT) {
        if (nx->nc)
            skl2_buf_puts(out_, "#I"); else {
            skl2_buf_printf(out_, "int:%" PRId64, e->ival);
        }
    } else if (e->kind == EXPR_FLOAT) {
        if (nx->nc)
            skl2_buf_puts(out_, "#F"); else {
            skl2_buf_printf(out_, "float:%.17g", e->fval);
        }
    } else if (e->kind == EXPR_STR) {
        if (nx->nc)
            skl2_buf_puts(out_, "#S"); else {
            skl2_buf_printf(out_, "str:%s", e->sval);
        }
    } else if (e->kind == EXPR_IDENT)
        skl2_buf_puts(out_, vmap_get(nx->a, nx->vmap, e->sval)); else {
        norm_expr_compound(nx, e);
    }
}

static void norm_stmt(sk_normctx_p , sk_cstp);

static void norm_stmt_block(sk_normctx_p nx, sk_cslp list) {
    skl2_buf_push_u8(nx->out, '{');
    for (size_t i = 0u; i < list->len; ++i) {
        if (i) {
            skl2_buf_push_u8(nx->out, ';');
        }
        norm_stmt(nx, list->items[i]);
    }
    skl2_buf_push_u8(nx->out, '}');
}

static void norm_loop_stmt(sk_normctx_p nx, sk_cstp st) {
    sk_bfp out = nx->out;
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

static void norm_stmt(sk_normctx_p nx, sk_cstp st) {
    sk_bfp out = nx->out;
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
typedef const DupItem *sk_cdupitem_p;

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

static void push_dup_item(sk_arp a, sk_vcp out, sk_cstr owner, sk_cstr file, sk_cslp stmts) {
    DupItem *di = ARENA_NEW(a, DupItem);
    *di = (DupItem){ owner, file, stmts };
    skl2_vec_push(out, di);
}


static int32_t is_trivial_decl_stmt(sk_cstp st) {
    if (st->kind == STMT_REG_ARRAY || st->kind == STMT_SHARED)
        return 1;
    if (st->kind == STMT_DECL) {
        if (!st->e1 || st->e1->kind == EXPR_INT || st->e1->kind == EXPR_FLOAT)
            return 1;
        {
            if (!st->e1 || st->e1->kind != EXPR_CALL || st->e1->arg_count)
                return 0;
            static sk_ch *const kTriv[] = { "tid_x", "warp_id", "lane_id" };
            return is_in_list(st->e1->sval, kTriv, ARRAY_LEN(kTriv)) || str_starts_with(st->e1->sval, "ctaid_");
        }
    }
    return st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL &&
           !st->e1->arg_count && SK_SVEQ(st->e1, "acqbulk");
}

static void record_dup_hit(DupScanCtx *dc, sk_cdupitem_p di, const DupSeen *prev) {
    sk_cstr file_ = prev->file, file__ = di->file;
    if (dc->out_total)
        (*dc->out_total)++;
    if (dc->out_cross && !skl2_streq(file_, file__))
        (*dc->out_cross)++;
    if (!dc->dup_pairs)
        return;
    int32_t ord = strcmp(file_, file__) <= 0;
    sk_ch *f0 = ord ? file_ : file__, *f1 = ord ? file__ : file_;
    sk_str pair = SKL2_ASPF(dc, "%s <-> %s", f0, f1);
    sk_szp cnt = skl2_map_get(dc->dup_pairs, pair);
    if (!cnt) {
        cnt = ARENA_NEW(dc->a, size_t);
        skl2_map_set(dc->dup_pairs, pair, cnt);
    }
    (*cnt)++;
}

static int32_t window_is_trivial(sk_cvcp flat, size_t base, size_t win) {
    for (size_t w = 0u; w < win; ++w) {
        if (!is_trivial_decl_stmt((sk_cstp)flat->items[base + w]))
            return 0;
    }
    return 1;
}

static void hash_stmt_window(DupScanCtx *dc, sk_cvcp flat, size_t base, char hex[SKL2_SHA256_HEX_LEN]) {
    Skl2Map vmap = {0};
    Skl2Buf nb = {0};
    NormCtx nx = { dc->a, &vmap, dc->nc, &nb };
    for (size_t w = 0u; w < dc->window; ++w) {
        if (w)
            skl2_buf_push_u8(&nb, '\n');
        norm_stmt(&nx, (sk_cstp)flat->items[base + w]);
    }
    skl2_sha256_hex(nb.data ? nb.data : (sk_cu8p)"", nb.len, hex);
    hex[16] = '\0';
    skl2_buf_free(&nb);
    SK_MF(vmap);
}

static void scan_dup_one_item(DupScanCtx *dc, sk_cdupitem_p di) {
    size_t window_ = dc->window;
    Skl2Vec flat = {0};
    walk_stmts(di->stmts, flat_stmts_cb, (&flat));
    for (size_t i = 0u; i + window_ <= flat.len; ++i) {
        if (window_is_trivial(&flat, i, window_))
            continue;
        char hex[SKL2_SHA256_HEX_LEN];
        hash_stmt_window(dc, &flat, i, hex);
        DupSeen *prev = SK_MG(dc->seen, hex);
        int32_t ln = ((sk_cstp)flat.items[i])->line;
        if (!prev) {
            DupSeen *ds = ARENA_NEW(dc->a, DupSeen);
            *ds = (DupSeen){ di->owner, di->file, ln, i };
            SK_MS(dc->seen, skl2_arena_strdup(dc->a, hex), ds);
            continue;
        }
        size_t diff = i > prev->idx ? (i - prev->idx) : (prev->idx - i);
        if (skl2_streq(prev->owner, di->owner) && diff < window_)
            continue;
        if (dc->err) {
            SK_VF(flat);
            SK_MF(dc->seen);
            skl2_fail(dc->err, "E_DUP_SUBTREE", di->file, ln,
                "duplicated %zu-statement subtree in %s matches %s at %s:%d; extract a macro or template",
                window_, di->owner, prev->owner, prev->file, prev->line);
        }
        record_dup_hit(dc, di, prev);
    }
    SK_VF(flat);
}

static void scan_dup_subtrees(DupScanCtx *dc, sk_cvcp items) {
    for (size_t ii = 0u; ii < items->len; ++ii)
        scan_dup_one_item(dc, (sk_cdupitem_p)items->items[ii]);
    SK_MF(dc->seen);
}

