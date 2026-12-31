static int64_t policy_tag_val(sk_ch *tag) {
    if (skl2_streq(tag, "SKL2_TAG_NONE"))
        return 0;
    char hex[SKL2_SHA256_HEX_LEN];
    skl2_sha256_hex(tag, strlen(tag), hex);
    hex[16] = '\0';
    uint64_t h = strtoull(hex, NULL, 16) & 0x7FFFFFFFFFFFFFFFull;
    return (int64_t)(h ? h : 1ull);
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    Skl2Vec *params, *tags;
    Skl2Map *tag_src;
    sk_ch *file;
    int32_t line;
} PolExprCtx;

static char *policy_c_expr_u(PolExprCtx *, const Skl2Expr *, int32_t *);

static char *policy_c_str_tag(PolExprCtx *px, const Skl2Expr *e) {
    char cid[128];
    skl2_cid_upper(e->sval, cid, sizeof(cid));
    char *tag = SKL2_ASPF(px, "SKL2_TAG_%s", cid);
    if (px->tag_src) {
        sk_ch *prev = skl2_map_get(px->tag_src, tag);
        if (prev && !skl2_streq(prev, e->sval)) {
            SKL2_CFAIL(px, "E_DUP_DEF", px->line,
                "C tag collision on %s ('%s' vs '%s')", tag, prev, e->sval);
        }
        skl2_map_set(px->tag_src, tag, (void *)e->sval);
    }
    vec_push_unique_str(px->tags, tag);
    return tag;
}

static char *policy_c_un(PolExprCtx *px, const Skl2Expr *e, int32_t *out_u) {
    static sk_ch *const kUn[] = { "-", "!", "~" };
    if (!is_in_list(e->op, kUn, ARRAY_LEN(kUn))) {
        SKL2_CFAIL(px, "E_POLICY_EXPR", px->line,
            "unsupported unary op '%s' in policy expression", e->op);
    }
    int32_t au = 0;
    char *inner = policy_c_expr_u(px, e->a, &au);
    *out_u = skl2_streq(e->op, "!") ? 0 : au;
    if (skl2_streq(e->op, "-") && !au)
        return SKL2_ASPF(px, "((int64_t)(0ull - (uint64_t)%s))", inner);
    return SKL2_ASPF(px, "(%s%s)", e->op, inner);
}

static char *policy_c_shift(Skl2Arena *a, sk_ch *op, sk_ch *l, sk_ch *r, int32_t lu) {
    if (skl2_streq(op, "<<")) {
        return lu ? skl2_arena_sprintf(a, "((uint64_t)%s << ((uint64_t)%s & 63u))", l, r)
                  : skl2_arena_sprintf(a, "((int64_t)((uint64_t)%s << ((uint64_t)%s & 63u)))", l, r);
    }
    return lu ? skl2_arena_sprintf(a, "((uint64_t)%s >> ((uint64_t)%s & 63u))", l, r)
              : skl2_arena_sprintf(a, "((int64_t)%s >> ((uint64_t)%s & 63u))", l, r);
}

static char *policy_c_bin(PolExprCtx *px, const Skl2Expr *e, int32_t *out_u) {
    static sk_ch *const kBin[] = {
        "&&", "||", "==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "&", "|", "^", "<<", ">>"
    };
    static sk_ch *const kCmp[] = { "==", "!=", "<", "<=", ">", ">=" };
    static sk_ch *const kArith[] = { "+", "-", "*" };
    if (!is_in_list(e->op, kBin, ARRAY_LEN(kBin))) {
        SKL2_CFAIL(px, "E_POLICY_EXPR", px->line,
            "unsupported binary op '%s' in policy expression", e->op);
    }
    int32_t lu = 0, ru = 0;
    char *l = policy_c_expr_u(px, e->a, &lu), *r = policy_c_expr_u(px, e->b, &ru);
    if (skl2_streq(e->op, "&&") || skl2_streq(e->op, "||"))
        return SKL2_ASPF(px, "(%s %s %s)", l, e->op, r);
    if (skl2_pipe_has("|<<|>>|", e->op)) {
        *out_u = lu;
        return policy_c_shift(px->a, e->op, l, r, lu);
    }
    int32_t is_cmp = is_in_list(e->op, kCmp, ARRAY_LEN(kCmp)), is_u = lu || ru;
    *out_u = is_cmp ? 0 : is_u;
    if (is_u)
        return SKL2_ASPF(px, "((uint64_t)%s %s (uint64_t)%s)", l, e->op, r);
    if (is_in_list(e->op, kArith, ARRAY_LEN(kArith)))
        return SKL2_ASPF(px, "((int64_t)((uint64_t)%s %s (uint64_t)%s))", l, e->op, r);
    return SKL2_ASPF(px, "(%s %s %s)", l, e->op, r);
}

static char *policy_c_expr_u(PolExprCtx *px, const Skl2Expr *e, int32_t *out_u) {
    static sk_ch *const kVars[] = {
        "msg_bytes", "ranks", "topology", "batch", "mixer", "head_codec", "fuse_rope", "fuse_residual"
    };
    *out_u = 0;
    if (e->kind == EXPR_INT) {
        if (e->is_u64 || e->explicit_u) {
            *out_u = 1;
            return SKL2_ASPF(px, "%" PRIu64 "ull", (uint64_t)e->ival);
        }
        if (e->ival == INT64_MIN)
            return skl2_arena_strdup(px->a, "(-9223372036854775807ll - 1ll)");
        return SKL2_ASPF(px, "%" PRId64 "ll", e->ival);
    }
    if (e->kind == EXPR_STR)
        return policy_c_str_tag(px, e);
    if (e->kind == EXPR_IDENT) {
        if (!is_in_list(e->sval, kVars, ARRAY_LEN(kVars))) {
            SKL2_CFAIL(px, "E_POLICY_EXPR", px->line, "unknown policy variable '%s'", e->sval);
        }
        vec_push_unique_str(px->params, e->sval);
        return skl2_arena_strdup(px->a, e->sval);
    }
    if (e->kind == EXPR_UN)
        return policy_c_un(px, e, out_u);
    if (e->kind == EXPR_BIN)
        return policy_c_bin(px, e, out_u);
    SKL2_CFAIL(px, "E_POLICY_EXPR", px->line, "unsupported policy expression kind");
    return "";
}

static char *policy_c_expr(PolExprCtx *px, const Skl2Expr *e) {
    int32_t u = 0;
    return policy_c_expr_u(px, e, &u);
}

static int32_t policy_missing_target(const Skl2KvVal *vars, sk_ch *target) {
    if (!target || !vars || vars->kind != KV_BLOCK || !vars->block->fields.len)
        return 0;
    return !skl2_map_has(&vars->block->fields, target);
}

static void validate_policy(Skl2Arena *a, Skl2Err *err, sk_ct24 *pd,
    sk_ct20 *pol, const Skl2KvVal *vars) {
    Skl2Vec tp = {0}, tt = {0};
    Skl2Map ts = {0};
    PolExprCtx px = { a, err, &tp, &tt, &ts, pd->file, pd->line };
    for (size_t r = 0u; r < pol->rule_count; ++r) {
        (void)policy_c_expr(&px, pol->rules[r].cond);
        if (policy_missing_target(vars, pol->rules[r].target)) {
            skl2_vec_free(&tp);
            skl2_vec_free(&tt);
            skl2_map_free(&ts);
            skl2_fail(err, "E_POLICY_EXPR", pd->file, pd->line,
                "unknown policy target variant '%s'", pol->rules[r].target);
        }
    }
    if (policy_missing_target(vars, pol->default_target)) {
        skl2_vec_free(&tp);
        skl2_vec_free(&tt);
        skl2_map_free(&ts);
        skl2_fail(err, "E_POLICY_EXPR", pd->file, pd->line,
            "unknown policy default variant '%s'", pol->default_target);
    }
    skl2_vec_free(&tp);
    skl2_vec_free(&tt);
    skl2_map_free(&ts);
}

static int32_t kv_field_to_meta(const Skl2KvVal *fv, Skl2MetaVal *mv) {
    if (fv->kind == KV_INT) {
        *mv = (Skl2MetaVal){ .kind = META_INT, .ival = fv->ival, .is_u64 = fv->is_u64 };
        return 1;
    }
    if (fv->kind == KV_BOOL) {
        *mv = (Skl2MetaVal){ .kind = META_INT, .ival = fv->bval };
        return 1;
    }
    if (fv->kind == KV_FLOAT) {
        *mv = (Skl2MetaVal){ .kind = META_FLOAT, .fval = fv->fval };
        return 1;
    }
    if (fv->kind == KV_STR) {
        *mv = (Skl2MetaVal){ .kind = META_STR, .sval = fv->sval };
        return 1;
    }
    return 0;
}

static void add_kv_dicts_to_env(Skl2Arena *a, sk_ct5 *src, Skl2Map *env) {
    for (size_t i = 0u; i < src->len; ++i) {
        sk_ch *k = src->order[i];
        Skl2KvBlock *blk = skl2_map_get(src, k);
        Skl2Map *d = ARENA_NEW(a, Skl2Map);
        for (size_t j = 0u; j < blk->fields.len; ++j) {
            sk_ch *fk = blk->fields.order[j];
            Skl2MetaVal tmp = {0};
            if (fk[0] != '_' && kv_field_to_meta((Skl2KvVal *)skl2_map_get(&blk->fields, fk), &tmp)) {
                Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal);
                *mv = tmp;
                skl2_map_set(d, fk, mv);
            }
        }
        Skl2MetaVal *nm = ARENA_NEW(a, Skl2MetaVal);
        Skl2MetaVal *dm = ARENA_NEW(a, Skl2MetaVal);
        *nm = (Skl2MetaVal){ .kind = META_STR, .sval = k };
        skl2_map_set(d, "name", nm);
        *dm = (Skl2MetaVal){ .kind = META_DICT, .dict = d };
        skl2_map_set(env, k, dm);
    }
}

static void resolve_consts(Skl2Arena *a, Skl2Err *err, sk_ct27 *unit, Skl2Map *env) {
    skl2_map_init(env);
    add_kv_dicts_to_env(a, &unit->codecs, env);
    add_kv_dicts_to_env(a, &unit->epilogues, env);
    for (size_t i = 0u; i < unit->consts.len; ++i) {
        sk_ch *nm = unit->consts.order[i];
        Skl2ConstDef *cd = skl2_map_get(&unit->consts, nm);
        Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal);
        char ebuf[256] = "";
        if (!skl2_eval_meta(a, cd->expr, env, mv, ebuf, sizeof(ebuf))) {
            skl2_fail(err, "E_CONST", cd->file, cd->line, "cannot evaluate const %s: %s", nm, ebuf);
        }
        skl2_map_set(env, nm, mv);
    }
}

static int32_t eval_meta_int_eb(Skl2Arena *a, const Skl2Expr *e, sk_ct5 *env, int64_t *out, Skl2ErrBuf eb) {
    Skl2MetaVal mv;
    if (!skl2_eval_meta_buf(a, e, env, &mv, eb) || mv.kind != META_INT)
        return 0;
    if (mv.is_u64) {
        if (eb.buf)
            snprintf(eb.buf, eb.cap, "value exceeds signed 64-bit range");
        return 0;
    }
    *out = mv.ival;
    return 1;
}

#define eval_meta_int(a, e, env, out, b, c) \
    eval_meta_int_eb((a), (e), (env), (out), (Skl2ErrBuf){ (b), (c) })

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ct5 *macros;
    Skl2Map *env;
    sk_ch *file;
    uint32_t uid, expr_depth, stmt_depth, in_macro_arg;
    size_t expanded_stmts;
    Skl2Map active_arrays, all_arrays;
    sk_ch *mstack[64];
    size_t mdepth;
} Expander;

static Skl2Expr *mk_int(Skl2Arena *a, int64_t v, uint8_t u) {
    Skl2Expr *e = ARENA_NEW(a, Skl2Expr);
    *e = (Skl2Expr){ .kind = EXPR_INT, .ival = v, .is_u64 = u };
    return e;
}

static Skl2Expr *mk_float(Skl2Arena *a, double v) {
    Skl2Expr *e = ARENA_NEW(a, Skl2Expr);
    *e = (Skl2Expr){ .kind = EXPR_FLOAT, .fval = v };
    return e;
}

static Skl2Expr *mk_sval(Skl2Arena *a, Skl2ExprKind k, sk_ch *s) {
    Skl2Expr *e = ARENA_NEW(a, Skl2Expr);
    *e = (Skl2Expr){ .kind = k, .sval = s };
    return e;
}

static Skl2Expr *mk_bin(Skl2Arena *a, sk_ch *op, Skl2Expr *l, Skl2Expr *r) {
    Skl2Expr *e = ARENA_NEW(a, Skl2Expr);
    *e = (Skl2Expr){ .kind = EXPR_BIN, .op = op, .a = l, .b = r };
    return e;
}

static Skl2Stmt *mk_stmt(Skl2Arena *a, Skl2StmtKind k, int32_t ln) {
    Skl2Stmt *s = ARENA_NEW(a, Skl2Stmt);
    s->kind = k;
    s->line = ln;
    return s;
}

static Skl2Expr *meta_to_expr(Skl2Arena *a, sk_ct29 *mv, int32_t allow_str) {
    if (mv->kind == META_INT) {
        Skl2Expr *e = mk_int(a, mv->ival, mv->is_u64);
        e->explicit_u = mv->explicit_u;
        return e;
    }
    if (mv->kind == META_FLOAT)
        return mk_float(a, mv->fval);
    return (allow_str && mv->kind == META_STR) ? mk_sval(a, EXPR_STR, mv->sval) : NULL;
}

static int32_t is_const_leaf(const Skl2Expr *e) {
    return e && (e->kind == EXPR_INT || e->kind == EXPR_FLOAT || e->kind == EXPR_STR);
}

static int32_t is_i32_nonneg_leaf(const Skl2Expr *e) {
    return !e->explicit_u && e->ival >= 0 && e->ival < 0x80000000ll;
}

static int32_t sub_can_fold_bin(const Skl2Expr *out, sk_ct29 *mv) {
    const Skl2Expr *la = out->a, *rb = out->b;
    if (la->kind != EXPR_INT || rb->kind != EXPR_INT || la->is_u64 || rb->is_u64)
        return 1;
    int32_t exp_u = la->explicit_u || rb->explicit_u;
    if (skl2_streq(out->op, "-") && exp_u && la->ival < rb->ival)
        return 0;
    if (skl2_streq(out->op, ">>") && !is_i32_nonneg_leaf(la))
        return la->explicit_u != 0u;
    if (skl2_streq(out->op, "/") && !exp_u) {
        if (!is_i32_nonneg_leaf(la) || !is_i32_nonneg_leaf(rb))
            return 0;
    }
    return !mv->is_u64 && mv->ival >= -0x80000000ll && mv->ival <= 0xFFFFFFFFll;
}

static int32_t sub_can_fold_meta(Skl2ExprKind orig_k, const Skl2Expr *out, sk_ct29 *mv) {
    if (orig_k == EXPR_FIELD)
        return 1;
    if (out->kind == EXPR_UN) {
        if (!is_const_leaf(out->a))
            return 0;
        if (out->a->kind != EXPR_INT || out->a->is_u64 || skl2_streq(out->op, "!"))
            return 1;
        return skl2_streq(out->op, "-") && !out->a->explicit_u && !mv->is_u64 && mv->ival >= -0x80000000ll;
    }
    if (out->kind != EXPR_BIN || !is_const_leaf(out->a) || !is_const_leaf(out->b))
        return 0;
    return sub_can_fold_bin(out, mv);
}

typedef struct {
    Expander *ex;
    int32_t line;
} OobChkCtx;

static void oob_chk_cb(const Skl2Expr *e, void *ctx) {
    if (e->kind != EXPR_IDENT || !str_starts_with(e->sval, "@oob$"))
        return;
    OobChkCtx *oc = (OobChkCtx *)ctx;
    sk_ch *p1 = e->sval + 5, *s1 = strchr(p1, '$'), *s2 = s1 ? strchr(s1 + 1, '$') : NULL;
    char nm[128] = "";
    size_t nlen = s1 ? (size_t)(s1 - p1) : 0u;
    if (nlen >= sizeof(nm)) {
        nlen = sizeof(nm) - 1u;
    }
    if (nlen > 0u)
        memcpy(nm, p1, nlen);
    nm[nlen] = '\0';
    int64_t idx = s1 ? strtoll(s1 + 1, NULL, 10) : -1, len = s2 ? strtoll(s2 + 1, NULL, 10) : 0;
    skl2_fail(oc->ex->err, "E_VEC_INDEX", oc->ex->file, oc->line,
        "register array %s index %" PRId64 " out of range 0..%" PRId64, nm, idx, len - 1);
}



static Skl2Expr *sub_expr(Expander *, const Skl2Expr *, sk_ct5 *, int32_t);

static Skl2Expr *sub_expr_ident(Expander *ex, const Skl2Expr *e, sk_ct5 *rename, int32_t line) {
    Skl2Expr *rep = skl2_map_get(rename, e->sval);
    if (rep) {
        if (!ex->in_macro_arg)
            {
OobChkCtx _i27_oc = { ex, line };
    walk_expr(rep, oob_chk_cb, &_i27_oc);
}
        return rep;
    }
    Skl2MetaVal *mv = skl2_map_get(ex->env, e->sval);
    Skl2Expr *me = mv ? meta_to_expr(ex->a, mv, 0) : NULL;
    if (me && me->kind == EXPR_INT)
        me->sval = e->sval;
    return me ? me : mk_sval(ex->a, EXPR_IDENT, e->sval);
}

static Skl2Expr *sub_expr_index(Expander *ex, const Skl2Expr *e, sk_ct5 *rename, int32_t line) {
    Skl2Expr *base = sub_expr(ex, e->a, rename, line), *idx = sub_expr(ex, e->b, rename, line);
    sk_ct41 *rai = base->kind == EXPR_IDENT
        ? (sk_ct41 *)skl2_map_get(&ex->active_arrays, base->sval) : NULL;
    if (rai) {
        Skl2MetaVal iv;
        if (!skl2_try_eval_meta(ex->a, idx, ex->env, &iv) || iv.kind != META_INT || iv.is_u64) {
            SKL2_CFAIL(ex, "E_CONST", line,
                "register array %s index must be compile-time integer constant", base->sval);
        }
        if (iv.ival < 0 || iv.ival >= rai->len) {
            if (ex->in_macro_arg > 0u) {
                char *tok = SKL2_ASPF(ex, "@oob$%s$%" PRId64 "$%" PRId64, base->sval, iv.ival, rai->len);
                return mk_sval(ex->a, EXPR_IDENT, tok);
            }
            SKL2_CFAIL(ex, "E_VEC_INDEX", line,
                "register array %s index %" PRId64 " out of range 0..%" PRId64, base->sval, iv.ival, rai->len - 1);
        }
        return mk_sval(ex->a, EXPR_IDENT, SKL2_ASPF(ex, "%s__%" PRId64, rai->pfx, iv.ival));
    }
    Skl2Expr *out = ARENA_NEW(ex->a, Skl2Expr);
    *out = (Skl2Expr){ .kind = EXPR_INDEX, .a = base, .b = idx };
    return out;
}

static int32_t is_prmt_half_call(const Skl2Expr *e, int64_t *out_sel) {
    if (!e || e->kind != EXPR_CALL || e->arg_count != 3u)
        return 0;
    if (!skl2_streq(e->sval, "prmt_i") || e->args[2]->kind != EXPR_INT)
        return 0;
    int64_t sel = e->args[2]->ival & 0xFFFFll;
    if (sel != 0x5410ll && sel != 0x7632ll)
        return 0;
    *out_sel = sel;
    return 1;
}

static Skl2Expr *mk_u32_leaf(Skl2Arena *a, int64_t v) {
    Skl2Expr *e = ARENA_NEW(a, Skl2Expr);
    e->kind = EXPR_INT;
    e->ival = v;
    e->explicit_u = 1u;
    return e;
}

static Skl2Expr *mk_rsh_bin(Skl2Arena *a, Skl2Expr *lhs, Skl2Expr *rhs) {
    Skl2Expr *e = ARENA_NEW(a, Skl2Expr);
    e->kind = EXPR_BIN;
    e->op = ">>";
    e->a = lhs;
    e->b = rhs;
    return e;
}

static Skl2Expr *try_fold_prmt_tern(Skl2Arena *a, Skl2Expr *t) {
    int64_t sb = 0, sc = 0;
    if (t->a->kind == EXPR_TERNARY || !is_prmt_half_call(t->b, &sb) || !is_prmt_half_call(t->c, &sc) || sb == sc)
        return t;
    if (!skl2_expr_equal(t->b->args[0], t->c->args[0]) || !skl2_expr_equal(t->b->args[1], t->c->args[1]))
        return t;
    Skl2Expr *sh = ARENA_NEW(a, Skl2Expr);
    sh->kind = EXPR_TERNARY;
    sh->a = t->a;
    sh->b = mk_u32_leaf(a, sb == 0x7632ll ? 16 : 0);
    sh->c = mk_u32_leaf(a, sc == 0x7632ll ? 16 : 0);
    Skl2Expr *call = ARENA_NEW(a, Skl2Expr);
    call->kind = EXPR_CALL;
    call->sval = "prmt_i";
    call->arg_count = 3u;
    call->args = ARENA_ARR(a, Skl2Expr *, 3u);
    call->args[0] = mk_rsh_bin(a, t->b->args[0], sh);
    call->args[1] = mk_rsh_bin(a, t->b->args[1], sh);
    call->args[2] = mk_u32_leaf(a, 0x5410ll);
    return call;
}

static Skl2Expr *sub_expr_ternary(Expander *ex, const Skl2Expr *e, sk_ct5 *rename, int32_t line) {
    Skl2Expr *c = sub_expr(ex, e->a, rename, line);
    Skl2MetaVal cv;
    if (is_const_leaf(c) && skl2_try_eval_meta(ex->a, c, ex->env, &cv))
        return sub_expr(ex, skl2_meta_truthy(&cv) ? e->b : e->c, rename, line);
    Skl2Expr *t = ARENA_NEW(ex->a, Skl2Expr);
    t->kind = EXPR_TERNARY;
    t->a = c;
    t->b = sub_expr(ex, e->b, rename, line);
    t->c = sub_expr(ex, e->c, rename, line);
    return try_fold_prmt_tern(ex->a, t);
}

static Skl2Expr *sub_expr_compound(Expander *ex, const Skl2Expr *e, sk_ct5 *rename, int32_t line) {
    Skl2Expr *out = ARENA_NEW(ex->a, Skl2Expr);
    out->kind = e->kind;
    out->op = e->op;
    out->sval = e->sval;
    if (e->kind == EXPR_FIELD || e->kind == EXPR_UN || e->kind == EXPR_BIN) {
        out->a = sub_expr(ex, e->a, rename, line);
        out->b = e->kind == EXPR_BIN ? sub_expr(ex, e->b, rename, line) : NULL;
    } else if (e->kind == EXPR_CALL && e->arg_count) {
        out->arg_count = e->arg_count;
        out->args = ARENA_ARR(ex->a, Skl2Expr *, e->arg_count);
        for (size_t i = 0u; i < e->arg_count; ++i)
            out->args[i] = sub_expr(ex, e->args[i], rename, line);
    }
    Skl2MetaVal mv;
    if (skl2_try_eval_meta(ex->a, out, ex->env, &mv) && sub_can_fold_meta(e->kind, out, &mv)) {
        Skl2Expr *me = meta_to_expr(ex->a, &mv, e->kind == EXPR_FIELD);
        if (me)
            return me;
    }
    return out;
}

static Skl2Expr *sub_expr_inner(Expander *ex, const Skl2Expr *e, sk_ct5 *rename, int32_t line) {
    if (is_const_leaf(e)) {
        Skl2Expr *c = ARENA_NEW(ex->a, Skl2Expr);
        *c = *e;
        return c;
    }
    if (e->kind == EXPR_IDENT)
        return sub_expr_ident(ex, e, rename, line);
    if (e->kind == EXPR_TERNARY)
        return sub_expr_ternary(ex, e, rename, line);
    if (e->kind == EXPR_INDEX)
        return sub_expr_index(ex, e, rename, line);
    return sub_expr_compound(ex, e, rename, line);
}

static Skl2Expr *sub_expr(Expander *ex, const Skl2Expr *e, sk_ct5 *rename, int32_t line) {
    if (!e)
        return NULL;
    if (++ex->expr_depth > SKL2_MAX_AST_DEPTH)
        SKL2_CFAIL(ex, "E_COMPLEXITY", line, "expression nesting exceeds 128 levels");
    Skl2Expr *res = sub_expr_inner(ex, e, rename, line);
    ex->expr_depth--;
    return res;
}

static sk_ch *ren_name(sk_ct5 *rename, sk_ch *nm) {
    Skl2Expr *rep = skl2_map_get(rename, nm);
    return (rep && rep->kind == EXPR_IDENT) ? rep->sval : nm;
}

static void sl_extend(Skl2StmtList *dst, sk_ct11 *src) {
    for (size_t i = 0u; i < src->len; ++i)
        sl_append(dst, src->items[i]);
}

static void sl_consume(Skl2StmtList *dst, Skl2StmtList src) {
    sl_extend(dst, &src);
    skl2_xfree(src.items);
}

static void sl_append_maybe_wrap(Skl2Arena *a, Skl2StmtList *dst, Skl2StmtList sub, int32_t allow_wrap, int32_t ln) {
    int32_t has_decl = 0;
    for (size_t i = 0u; allow_wrap && i < sub.len; ++i) {
        if (sub.items[i]->kind == STMT_DECL) {
            has_decl = 1;
            break;
        }
    }
    if (has_decl) {
        Skl2Stmt *wrap = mk_stmt(a, STMT_IF, ln);
        wrap->e1 = mk_int(a, 1, 0u);
        wrap->body = sub;
        sl_append(dst, wrap);
    } else
        sl_consume(dst, sub);
}

static int32_t collect_locals_cb(const Skl2Stmt *st, void *ctx) {
    int32_t is_d = st->kind == STMT_DECL || st->kind == STMT_REG_ARRAY || st->kind == STMT_SHARED;
    int32_t is_l = st->kind == STMT_FOR || st->kind == STMT_PIPELINE_FOR || st->kind == STMT_UNROLL;
    if (is_d || is_l)
        skl2_map_set((Skl2Map *)ctx, st->name, (void *)1);
    return 0;
}

static int32_t has_macro_or_constexpr_cb(const Skl2Stmt *st, void *ctx) {
    if (st->kind == STMT_IF_CONSTEXPR || st->kind == STMT_REG_ARRAY)
        return 1;
    return st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL &&
           skl2_map_has(((Expander *)ctx)->macros, st->e1->sval);
}

static Skl2StmtList lower_cond_if(Expander *, Skl2Expr *, Skl2StmtList, Skl2StmtList, int32_t);

static Skl2StmtList lower_short_circuit_flag(Expander *ex, Skl2Expr *cond, sk_ch *fn, int32_t ln) {
    Skl2StmtList empty = {0}, out = {0};
    if (cond->kind == EXPR_BIN && skl2_streq(cond->op, "&&"))
        return lower_cond_if(ex, cond->a, lower_short_circuit_flag(ex, cond->b, fn, ln), empty, ln);
    if (cond->kind == EXPR_BIN && skl2_streq(cond->op, "||")) {
        out = lower_short_circuit_flag(ex, cond->a, fn, ln);
        Skl2Expr *eq0 = mk_bin(ex->a, "==", mk_sval(ex->a, EXPR_IDENT, fn), mk_int(ex->a, 0, 0u));
        sl_consume(&out, lower_cond_if(ex, eq0, lower_short_circuit_flag(ex, cond->b, fn, ln), empty, ln));
        return out;
    }
    Skl2Stmt *asg = mk_stmt(ex->a, STMT_ASSIGN, ln), *ifs = mk_stmt(ex->a, STMT_IF, ln);
    asg->op = "=";
    asg->e1 = mk_sval(ex->a, EXPR_IDENT, fn);
    asg->e2 = mk_int(ex->a, 1, 0u);
    ifs->e1 = cond;
    sl_append(&ifs->body, asg);
    sl_append(&out, ifs);
    return out;
}

static char *emit_sc_flag(Expander *ex, Skl2Expr *cond, int32_t ln, Skl2StmtList *out) {
    char *fn = SKL2_ASPF(ex, "__sc_%u", ++ex->uid);
    Skl2Stmt *decl = mk_stmt(ex->a, STMT_DECL, ln);
    decl->storage = "reg";
    decl->vtype = "u32";
    decl->name = fn;
    decl->e1 = mk_int(ex->a, 0, 0u);
    sl_append(out, decl);
    sl_consume(out, lower_short_circuit_flag(ex, cond, fn, ln));
    return fn;
}

static int32_t is_short_ret_guard(const Skl2Expr *cond, sk_ct11 *tb, sk_ct11 *eb) {
    if (cond->kind != EXPR_BIN || !skl2_streq(cond->op, "||") || eb->len != 0u)
        return 0;
    return tb->len > 0u && tb->len <= 3u && tb->items[tb->len - 1u]->kind == STMT_RETURN;
}

static Skl2StmtList lower_cond_if(Expander *ex, Skl2Expr *cond, Skl2StmtList tb, Skl2StmtList eb, int32_t ln) {
    Skl2StmtList empty = {0}, out = {0};
    if (cond->kind == EXPR_BIN && skl2_streq(cond->op, "&&") && !eb.len)
        return lower_cond_if(ex, cond->a, lower_cond_if(ex, cond->b, tb, empty, ln), empty, ln);
    if (is_short_ret_guard(cond, &tb, &eb)) {
        Skl2StmtList tb2 = {0};
        sl_extend(&tb2, &tb);
        Skl2StmtList p1 = lower_cond_if(ex, cond->a, tb, empty, ln);
        sl_consume(&p1, lower_cond_if(ex, cond->b, tb2, empty, ln));
        return p1;
    }
    Skl2Stmt *ifs = mk_stmt(ex->a, STMT_IF, ln);
    ifs->body = tb;
    ifs->else_body = eb;
    int32_t is_sc = cond->kind == EXPR_BIN && (skl2_streq(cond->op, "&&") || skl2_streq(cond->op, "||"));
    if (is_sc) {
        char *fn = emit_sc_flag(ex, cond, ln, &out);
        ifs->e1 = mk_bin(ex->a, "!=", mk_sval(ex->a, EXPR_IDENT, fn), mk_int(ex->a, 0, 0u));
    } else
        ifs->e1 = cond;
    sl_append(&out, ifs);
    return out;
}

static void lower_loop_cond(Expander *ex, Skl2Expr **cond_io, Skl2StmtList *body_io, int32_t ln) {
    Skl2Expr *cond = *cond_io;
    if (cond->kind != EXPR_BIN || (!skl2_streq(cond->op, "&&") && !skl2_streq(cond->op, "||")))
        return;
    Skl2StmtList nb = {0};
    Skl2Stmt *ifs = mk_stmt(ex->a, STMT_IF, ln);
    char *fn = emit_sc_flag(ex, cond, ln, &nb);
    ifs->e1 = mk_bin(ex->a, "==", mk_sval(ex->a, EXPR_IDENT, fn), mk_int(ex->a, 0, 0u));
    sl_append(&ifs->body, mk_stmt(ex->a, STMT_BREAK, ln));
    sl_append(&nb, ifs);
    sl_consume(&nb, *body_io);
    *body_io = nb;
    *cond_io = mk_int(ex->a, 1, 0u);
}

static Skl2StmtList expand_stmts(Expander *, sk_ct11 *, sk_ct5 *);

static Skl2StmtList expand_scoped_stmts(Expander *ex, sk_ct11 *stmts,
    sk_ct5 *rename, sk_ch *shadow) {
    Skl2Map saved = {0};
    map_copy_vals(&ex->active_arrays, &saved, NULL);
    if (shadow)
        skl2_map_del(&ex->active_arrays, shadow);
    Skl2StmtList res = expand_stmts(ex, stmts, rename);
    skl2_map_free(&ex->active_arrays);
    ex->active_arrays = saved;
    return res;
}

static int32_t lval_const_lane(const Skl2Expr *e) {
    if (e->kind == EXPR_INDEX && e->b && e->b->kind == EXPR_INT) {
        if (!e->b->is_u64 && e->b->ival >= 0 && e->b->ival < 16)
            return (int32_t)e->b->ival;
    }
    if (e->kind == EXPR_FIELD && e->sval && e->sval[0] != '\0' && e->sval[1] == '\0') {
        sk_ch *p = strchr("xyzw", e->sval[0]);
        if (p)
            return (int32_t)(p - "xyzw");
    }
    return -1;
}

static sk_ch *lval_root_ident_lane(const Skl2Expr *e, int32_t *out_lane) {
    int32_t lane = -1, is_acc = e && (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD);
    if (is_acc && e->a && e->a->kind == EXPR_IDENT)
        lane = lval_const_lane(e);
    while (e && (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD)) {
        e = e->a;
    }
    if (out_lane)
        *out_lane = lane;
    return (e && e->kind == EXPR_IDENT) ? e->sval : NULL;
}

static sk_ch *lval_root_ident(const Skl2Expr *e) {
    return lval_root_ident_lane(e, NULL);
}

typedef struct {
    sk_ch *id;
    int32_t lane, hit;
} AliasHitCtx;

static void expr_alias_walk(const Skl2Expr *e, AliasHitCtx *ac) {
    if (!e || ac->hit)
        return;
    int32_t is_acc = (e->kind == EXPR_INDEX || e->kind == EXPR_FIELD) && e->a;
    if (is_acc && e->a->kind == EXPR_IDENT && skl2_streq(e->a->sval, ac->id)) {
        int32_t ln = lval_const_lane(e);
        if (ac->lane < 0 || ln < 0 || ac->lane == ln)
            ac->hit = 1;
        if (e->b)
            expr_alias_walk(e->b, ac);
        return;
    }
    if (e->kind == EXPR_IDENT && skl2_streq(e->sval, ac->id)) {
        ac->hit = 1;
        return;
    }
    expr_alias_walk(e->a, ac);
    expr_alias_walk(e->b, ac);
    expr_alias_walk(e->c, ac);
    for (size_t i = 0u; i < e->arg_count; ++i)
        expr_alias_walk(e->args[i], ac);
}

static int32_t param_idx_of(sk_ct15 *md, sk_ch *nm) {
    if (!nm)
        return -1;
    for (size_t p = 0u; p < md->param_count && p < 64u; ++p) {
        if (skl2_streq(md->params[p], nm))
            return (int32_t)p;
    }
    return -1;
}

typedef struct {
    Expander *ex;
    sk_ct15 *md;
    sk_ct5 *sub_ren;
    Skl2Expr *const *sargs;
    sk_cu64 *alias_of;
    uint64_t wmask;
    int32_t ln;
} WbrCtx;

static void wbr_expr_cb(const Skl2Expr *e, void *ctx) {
    if (e->kind != EXPR_IDENT)
        return;
    WbrCtx *wc = (WbrCtx *)ctx;
    int32_t pr = param_idx_of(wc->md, e->sval);
    if (pr >= 0 && (wc->alias_of[pr] & wc->wmask) != 0ull) {
        int32_t pw = __builtin_ctzll(wc->alias_of[pr] & wc->wmask);
        skl2_fail(wc->ex->err, "E_MACRO_ALIAS", wc->ex->file, wc->ln,
            "macro %s writes param '%s' before reading aliased arg '%s' in param '%s'; snapshot to a local reg first",
            wc->md->name, wc->md->params[pw], lval_root_ident(wc->sargs[pw]), wc->md->params[pr]);
    }
}

static int32_t stmt_assigns_id_cb(const Skl2Stmt *st, void *ctx) {
    sk_ch *nm = (sk_ch *)ctx;
    if (st->kind == STMT_ASSIGN) {
        sk_ch *id = lval_root_ident(st->e1);
        return id && skl2_streq(id, nm);
    }
    return 0;
}

static void check_macro_wbr_stmts(WbrCtx *, sk_ct11 *);

static void wbr_step_submacro(WbrCtx *wc, const Skl2Expr *ce) {
    Skl2MacroDef *sub = skl2_map_get(wc->ex->macros, ce->sval);
    uint64_t add_w = 0ull;
    for (size_t a = 0u; a < ce->arg_count && a < sub->param_count; ++a) {
        int32_t sub_wr = walk_stmts(&sub->body, stmt_assigns_id_cb, (void *)sub->params[a]);
        if (!sub_wr)
            walk_expr(ce->args[a], wbr_expr_cb, wc); else {
            int32_t pw = param_idx_of(wc->md, lval_root_ident(ce->args[a]));
            if (pw >= 0)
                add_w |= (1ull << (uint32_t)pw);
        }
    }
    wc->wmask |= add_w;
}

static void wbr_step_if(WbrCtx *wc, const Skl2Stmt *st) {
    Skl2MetaVal cv;
    if (st->kind == STMT_IF_CONSTEXPR) {
        Skl2Expr *ce = sub_expr(wc->ex, st->e1, wc->sub_ren, wc->ln);
        if (skl2_try_eval_meta(wc->ex->a, ce, wc->ex->env, &cv)) {
            check_macro_wbr_stmts(wc, skl2_meta_truthy(&cv) ? &st->body : &st->else_body);
            return;
        }
    }
    walk_expr(st->e1, wbr_expr_cb, wc);
    uint64_t w0 = wc->wmask;
    wc->wmask = w0;
    check_macro_wbr_stmts(wc, &st->body);
    uint64_t w1 = wc->wmask;
    wc->wmask = w0;
    check_macro_wbr_stmts(wc, &st->else_body);
    wc->wmask |= w1;
}

static void wbr_step_assign(WbrCtx *wc, const Skl2Stmt *st) {
    if (!skl2_streq(st->op, "=")) {
        walk_expr(st->e1, wbr_expr_cb, wc);
    } else if (st->e1->kind == EXPR_INDEX)
        walk_expr(st->e1->b, wbr_expr_cb, wc);
    walk_expr(st->e2, wbr_expr_cb, wc);
    int32_t pw = param_idx_of(wc->md, lval_root_ident(st->e1));
    if (pw >= 0)
        wc->wmask |= (1ull << (uint32_t)pw);
}

static void check_macro_wbr_stmts(WbrCtx *wc, sk_ct11 *stmts) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        int32_t is_mc = st->kind == STMT_EXPR && st->e1->kind == EXPR_CALL &&
            skl2_map_has(wc->ex->macros, st->e1->sval);
        if (st->kind == STMT_ASSIGN)
            wbr_step_assign(wc, st); else if (is_mc)
            wbr_step_submacro(wc, st->e1); else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR)
            wbr_step_if(wc, st); else if (stmt_has_body(st->kind)) {
            walk_stmt_exprs(st, 0, wbr_expr_cb, wc);
            check_macro_wbr_stmts(wc, &st->body);
            if (st->step)
                walk_stmt_exprs(st->step, 0, wbr_expr_cb, wc);
        } else
            walk_stmt_exprs(st, 0, wbr_expr_cb, wc);
    }
}

static void check_macro_arg_aliasing(Expander *ex, sk_ct15 *md,
    sk_ct5 *sub_ren, Skl2Expr *const *sargs, int32_t ln) {
    if (md->param_count <= 1u || md->param_count > 64u)
        return;
    uint64_t alias_of[64] = {0};
    uint64_t any = 0ull;
    for (size_t pw = 0u; pw < md->param_count; ++pw) {
        int32_t lane_w = -1;
        sk_ch *id_w = lval_root_ident_lane(sargs[pw], &lane_w);
        if (!id_w || !walk_stmts(&md->body, stmt_assigns_id_cb, (void *)md->params[pw]))
            continue;
        for (size_t pr = 0u; pr < md->param_count; ++pr) {
            AliasHitCtx ac = { id_w, lane_w, 0 };
            if (pr != pw)
                expr_alias_walk(sargs[pr], &ac);
            if (ac.hit) {
                alias_of[pr] |= (1ull << (uint32_t)pw);
                any = 1ull;
            }
        }
    }
    if (any != 0ull) {
        WbrCtx wc = { ex, md, sub_ren, sargs, alias_of, 0ull, ln };
        check_macro_wbr_stmts(&wc, &md->body);
    }
}

