#include "skl2_parse_priv.h"
#include <float.h>

sk_ct8 *skl2_p_cur(Skl2Parser *p) {
    size_t idx = p->idx < p->count ? p->idx : (p->count - 1u);
    return &p->toks[idx];
}

int32_t skl2_p_is(Skl2Parser *p, Skl2TokKind kind, sk_ch *val) {
    sk_ct8 *t = skl2_p_cur(p);
    if (t->kind != kind)
        return 0;
    return !val || skl2_streq(t->val, val);
}

sk_ct8 *skl2_p_eat_any(Skl2Parser *p) {
    sk_ct8 *t = skl2_p_cur(p);
    if (p->idx + 1u < p->count)
        p->idx++;
    return t;
}

sk_ct8 *skl2_p_eat(Skl2Parser *p, Skl2TokKind kind, sk_ch *val) {
    sk_ct8 *t = skl2_p_cur(p);
    if (t->kind != kind)
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "unexpected token '%s'", t->val);
    if (val && !skl2_streq(t->val, val)) {
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "expected '%s', got '%s'", val, t->val);
    }
    if (p->idx + 1u < p->count)
        p->idx++;
    return t;
}

sk_ct8 *skl2_p_eat_word(Skl2Parser *p) {
    sk_ct8 *t = skl2_p_cur(p);
    int32_t ok = (t->kind == TOK_IDENT) || (t->kind == TOK_KW) || (t->kind == TOK_TYPE);
    if (!ok)
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "expected identifier, got '%s'", t->val);
    if (p->idx + 1u < p->count)
        p->idx++;
    return t;
}

int32_t skl2_p_match(Skl2Parser *p, Skl2TokKind kind, sk_ch *val) {
    if (!skl2_p_is(p, kind, val))
        return 0;
    if (p->idx + 1u < p->count)
        p->idx++;
    return 1;
}

static char decode_esc_char(char esc) {
    if (esc == 'n')
        return '\n';
    if (esc == 'r')
        return '\r';
    if (esc == 't')
        return '\t';
    return esc;
}

sk_ch *skl2_unquote_tok(Skl2Arena *a, sk_ch *s) {
    size_t n = strlen(s);
    if (n < 2u || s[0] != '"' || s[n - 1u] != '"')
        return skl2_arena_strdup(a, s);
    char *out = skl2_arena_alloc(a, n - 1u);
    size_t w = 0u;
    for (size_t i = 1u; i + 1u < n; ++i) {
        if (s[i] == '\\' && i + 2u < n) {
            i++;
            out[w++] = decode_esc_char(s[i]);
        } else
            out[w++] = s[i];
    }
    out[w] = '\0';
    return out;
}

void *skl2_copy_ptrs(Skl2Arena *a, Skl2Vec *v, size_t *out_n) {
    void *dst = NULL;
    *out_n = v->len;
    if (v->len > 0u) {
        dst = skl2_arena_alloc(a, v->len * sizeof(void *));
        memcpy(dst, v->items, v->len * sizeof(void *));
    }
    skl2_vec_free(v);
    return dst;
}

void *skl2_copy_structs(Skl2Arena *a, Skl2Vec *v, size_t sz, size_t *out_n) {
    uint8_t *dst = NULL;
    *out_n = v->len;
    if (v->len > 0u) {
        dst = skl2_arena_alloc(a, v->len * sz);
        for (size_t i = 0u; i < v->len; ++i)
            memcpy(dst + i * sz, v->items[i], sz);
    }
    skl2_vec_free(v);
    return dst;
}

Skl2Expr *skl2_new_expr(Skl2Arena *a, Skl2ExprKind kind) {
    Skl2Expr *e = ARENA_NEW(a, Skl2Expr);
    e->kind = kind;
    return e;
}

Skl2KvVal *skl2_new_kv(Skl2Arena *a, Skl2KvKind kind) {
    Skl2KvVal *kv = ARENA_NEW(a, Skl2KvVal);
    kv->kind = kind;
    return kv;
}

Skl2Stmt *skl2_new_stmt(Skl2Arena *a, Skl2StmtKind kind, int32_t line) {
    Skl2Stmt *s = ARENA_NEW(a, Skl2Stmt);
    s->kind = kind;
    s->line = line;
    return s;
}

static int32_t op_in_level(int32_t lvl, sk_ch *op) {
    static sk_ch *const kOps[10][4] = {
        {"||"}, {"&&"}, {"|"}, {"^"}, {"&"},
        {"==", "!="}, {"<", ">", "<=", ">="}, {"<<", ">>"}, {"+", "-"}, {"*", "/"}
    };
    if (lvl < 0 || lvl >= 10)
        return 0;
    for (int32_t i = 0; i < 4 && kOps[lvl][i] != NULL; ++i) {
        if (skl2_streq(op, kOps[lvl][i]))
            return 1;
    }
    return 0;
}

static int64_t parse_int_lit_expr(Skl2Parser *p, sk_ct8 *t, Skl2Expr *e) {
    size_t n = strlen(t->val);
    uint8_t exp_u = 0u;
    if (n > 0u && (t->val[n - 1u] == 'u' || t->val[n - 1u] == 'U')) {
        n--;
        exp_u = 1u;
    }
    char *buf = skl2_arena_strndup(p->a, t->val, n), *end = NULL;
    int32_t base = t->kind == TOK_HEX ? 16 : 10;
    errno = 0;
    uint64_t uv = strtoull(buf, &end, base);
    if (errno == ERANGE || !end || *end != '\0')
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "integer literal out of 64-bit range: '%s'", t->val);
    e->is_u64 = uv > (uint64_t)INT64_MAX ? 1u : 0u;
    e->explicit_u = exp_u;
    return (int64_t)uv;
}

static double parse_float_literal(Skl2Parser *p, sk_ct8 *t) {
    size_t n = strlen(t->val);
    if (n > 0u && (t->val[n - 1u] == 'f' || t->val[n - 1u] == 'F')) {
        n--;
    }
    char *buf = skl2_arena_strndup(p->a, t->val, n), *end = NULL;
    errno = 0;
    double dv = strtod(buf, &end);
    int32_t bad = !isfinite(dv) || fabs(dv) > (double)FLT_MAX;
    if (bad || !end || *end != '\0')
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "invalid or overflowing float literal: '%s'", t->val);
    return dv;
}

static int32_t is_bool_kw(sk_ct8 *t) {
    if (t->kind != TOK_KW)
        return 0;
    return skl2_pipe_has("|true|false|", t->val);
}

static Skl2Expr *parse_primary(Skl2Parser *p) {
    sk_ct8 *t = skl2_p_cur(p);
    if (t->kind == TOK_INT || t->kind == TOK_HEX) {
        skl2_p_eat_any(p);
        Skl2Expr *e = skl2_new_expr(p->a, EXPR_INT);
        e->ival = parse_int_lit_expr(p, t, e);
        return e;
    }
    if (t->kind == TOK_FLOAT) {
        skl2_p_eat_any(p);
        Skl2Expr *e = skl2_new_expr(p->a, EXPR_FLOAT);
        e->fval = parse_float_literal(p, t);
        return e;
    }
    if (t->kind == TOK_STRING) {
        skl2_p_eat_any(p);
        Skl2Expr *e = skl2_new_expr(p->a, EXPR_STR);
        e->sval = skl2_unquote_tok(p->a, t->val);
        return e;
    }
    if (is_bool_kw(t)) {
        skl2_p_eat_any(p);
        Skl2Expr *e = skl2_new_expr(p->a, EXPR_INT);
        e->ival = skl2_streq(t->val, "true") ? 1 : 0;
        return e;
    }
    if (t->kind == TOK_IDENT) {
        skl2_p_eat_any(p);
        Skl2Expr *e = skl2_new_expr(p->a, EXPR_IDENT);
        e->sval = t->val;
        return e;
    }
    if (SKL2_PM1(p, "(")) {
        Skl2Expr *e = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
        return e;
    }
    SKL2_CFAIL(p, "E_SYNTAX", t->line, "unexpected token in expression: '%s'", t->val);
    return NULL;
}

static Skl2Expr *parse_call_suffix(Skl2Parser *p, Skl2Expr *node) {
    Skl2Vec args;
    skl2_vec_init(&args);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            skl2_vec_push(&args, skl2_parse_expr(p));
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    if (node->kind != EXPR_IDENT) {
        skl2_vec_free(&args);
        SKL2_CFAIL(p, "E_SYNTAX", skl2_p_cur(p)->line, "call target must be identifier");
    }
    Skl2Expr *call = skl2_new_expr(p->a, EXPR_CALL);
    call->sval = node->sval;
    call->args = (Skl2Expr **)skl2_copy_ptrs(p->a, &args, &call->arg_count);
    return call;
}

static Skl2Expr *parse_postfix(Skl2Parser *p) {
    Skl2Expr *node = parse_primary(p);
    uint32_t chain = 0u;
    for (;;) {
        int32_t ln = skl2_p_cur(p)->line;
        if (SKL2_PM1(p, "(")) {
            node = parse_call_suffix(p, node);
        } else if (SKL2_PM1(p, "[")) {
            Skl2Expr *e = skl2_new_expr(p->a, EXPR_INDEX);
            e->a = node;
            e->b = skl2_parse_expr(p);
            SKL2_PE1(p, "]");
            node = e;
        } else if (SKL2_PM1(p, ".")) {
            Skl2Expr *e = skl2_new_expr(p->a, EXPR_FIELD);
            e->a = node;
            e->sval = skl2_p_eat_word(p)->val;
            node = e;
        } else
            return node;
        if (++chain + p->depth > SKL2_MAX_AST_DEPTH)
            SKL2_CFAIL(p, "E_COMPLEXITY", ln, "AST nesting exceeds 128 levels");
    }
}

static Skl2Expr *parse_unary(Skl2Parser *p) {
    sk_ct8 *t = skl2_p_cur(p);
    int32_t is_op = skl2_pipe_has("|-|!|", t->val) || skl2_streq(t->val, "~"), is_un = t->kind == TOK_OP1 && is_op;
    if (is_un) {
        skl2_p_enter(p, t->line);
        skl2_p_eat_any(p);
        Skl2Expr *e = skl2_new_expr(p->a, EXPR_UN);
        e->op = t->val;
        e->a = parse_unary(p);
        skl2_p_leave(p);
        return e;
    }
    return parse_postfix(p);
}

Skl2Expr *skl2_parse_bin(Skl2Parser *p, int32_t lvl) {
    if (lvl >= 10)
        return parse_unary(p);
    Skl2Expr *node = skl2_parse_bin(p, lvl + 1);
    uint32_t chain = 0u;
    for (;;) {
        sk_ct8 *ct = skl2_p_cur(p);
        int32_t is_op = (ct->kind == TOK_OP1) || (ct->kind == TOK_OP2);
        if (!is_op || !op_in_level(lvl, ct->val))
            break;
        if (++chain + p->depth > SKL2_MAX_AST_DEPTH)
            SKL2_CFAIL(p, "E_COMPLEXITY", ct->line, "AST nesting exceeds 128 levels");
        Skl2Expr *bin = skl2_new_expr(p->a, EXPR_BIN);
        bin->op = skl2_p_eat_any(p)->val;
        bin->a = node;
        bin->b = skl2_parse_bin(p, lvl + 1);
        node = bin;
    }
    return node;
}

Skl2Expr *skl2_parse_expr(Skl2Parser *p) {
    skl2_p_enter(p, skl2_p_cur(p)->line);
    Skl2Expr *c = skl2_parse_bin(p, 0);
    if (!SKL2_PM1(p, "?")) {
        skl2_p_leave(p);
        return c;
    }
    Skl2Expr *e = skl2_new_expr(p->a, EXPR_TERNARY);
    e->a = c;
    e->b = skl2_parse_expr(p);
    SKL2_PE1(p, ":");
    e->c = skl2_parse_expr(p);
    skl2_p_leave(p);
    return e;
}

sk_ch *skl2_parse_dotted_name(Skl2Parser *p) {
    sk_ch *res = skl2_p_eat_word(p)->val;
    while (SKL2_PM1(p, ".") || skl2_p_match(p, TOK_COLON2, NULL)) {
        res = SKL2_ASPF(p, "%s.%s", res, skl2_p_eat_word(p)->val);
    }
    return res;
}

void skl2_parse_versioned_ref(Skl2Parser *p, sk_ch **out_name, sk_ch **out_ver) {
    *out_name = skl2_parse_dotted_name(p);
    *out_ver = SKL2_PM1(p, "@") ? skl2_p_eat(p, TOK_IDENT, NULL)->val : "latest";
}

static Skl2KvVal *parse_kv_value(Skl2Parser *);

static Skl2KvVal *parse_kv_list(Skl2Parser *p) {
    Skl2Vec items;
    skl2_vec_init(&items);
    if (!skl2_p_is(p, TOK_OP1, "]")) {
        do {
            skl2_vec_push(&items, parse_kv_value(p));
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, "]");
    Skl2KvVal *kv = skl2_new_kv(p->a, KV_LIST);
    kv->items = (Skl2KvVal **)skl2_copy_ptrs(p->a, &items, &kv->count);
    return kv;
}

static Skl2KvVal *parse_kv_num(Skl2Parser *p, int32_t line) {
    Skl2Expr *ex = skl2_parse_expr(p);
    Skl2Map empty;
    skl2_map_init(&empty);
    Skl2MetaVal mv;
    char ebuf[256];
    int32_t ok = skl2_eval_meta(p->a, ex, &empty, &mv, ebuf, sizeof(ebuf));
    skl2_map_free(&empty);
    if (!ok)
        SKL2_CFAIL(p, "E_CONST", line, "cannot evaluate kv expr: %s", ebuf);
    Skl2KvVal *kv = skl2_new_kv(p->a, mv.kind == META_FLOAT ? KV_FLOAT : KV_INT);
    if (mv.kind == META_FLOAT)
        kv->fval = mv.fval; else {
        kv->ival = mv.ival;
        kv->is_u64 = mv.is_u64;
    }
    return kv;
}

static Skl2KvVal *parse_kv_word_or_call(Skl2Parser *p) {
    sk_ch *name = skl2_parse_dotted_name(p);
    if (!SKL2_PM1(p, "(")) {
        Skl2KvVal *kv = skl2_new_kv(p->a, KV_STR);
        kv->sval = name;
        return kv;
    }
    Skl2Vec args;
    skl2_vec_init(&args);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            skl2_vec_push(&args, parse_kv_value(p));
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    Skl2KvVal *kv = skl2_new_kv(p->a, KV_CALL);
    kv->sval = name;
    kv->items = (Skl2KvVal **)skl2_copy_ptrs(p->a, &args, &kv->count);
    return kv;
}

static int32_t is_kv_num_start(sk_ct8 *t) {
    if (t->kind == TOK_INT || t->kind == TOK_HEX || t->kind == TOK_FLOAT)
        return 1;
    return t->kind == TOK_OP1 && skl2_streq(t->val, "-");
}

static Skl2KvVal *parse_kv_value(Skl2Parser *p) {
    sk_ct8 *t = skl2_p_cur(p);
    if (t->kind == TOK_STRING) {
        skl2_p_eat_any(p);
        Skl2KvVal *kv = skl2_new_kv(p->a, KV_STR);
        kv->sval = skl2_unquote_tok(p->a, t->val);
        return kv;
    }
    if (is_bool_kw(t)) {
        skl2_p_eat_any(p);
        Skl2KvVal *kv = skl2_new_kv(p->a, KV_BOOL);
        kv->bval = skl2_streq(t->val, "true") ? 1 : 0;
        return kv;
    }
    if (SKL2_PM1(p, "["))
        return parse_kv_list(p);
    if (skl2_p_is(p, TOK_OP1, "{")) {
        Skl2KvVal *kv = skl2_new_kv(p->a, KV_BLOCK);
        kv->block = skl2_parse_kv_block(p);
        return kv;
    }
    if (is_kv_num_start(t))
        return parse_kv_num(p, t->line);
    if (t->kind == TOK_IDENT || t->kind == TOK_TYPE || t->kind == TOK_KW)
        return parse_kv_word_or_call(p);
    SKL2_CFAIL(p, "E_SYNTAX", t->line, "unexpected value token '%s'", t->val);
    return NULL;
}

static Skl2Policy *parse_policy_block(Skl2Parser *p) {
    SKL2_PE1(p, "{");
    Skl2Policy *pol = ARENA_NEW(p->a, Skl2Policy);
    Skl2Vec rules;
    skl2_vec_init(&rules);
    while (!skl2_p_is(p, TOK_OP1, "}")) {
        if (SKL2_PMK(p, "when")) {
            Skl2PolicyRule *r = ARENA_NEW(p->a, Skl2PolicyRule);
            r->cond = skl2_parse_expr(p);
            skl2_p_eat(p, TOK_FATARROW, NULL);
            r->target = skl2_p_eat_word(p)->val;
            SKL2_PE1(p, ";");
            skl2_vec_push(&rules, r);
        } else if (SKL2_PMK(p, "default")) {
            skl2_p_eat(p, TOK_FATARROW, NULL);
            pol->default_target = skl2_p_eat_word(p)->val;
            SKL2_PE1(p, ";");
        } else {
            skl2_vec_free(&rules);
            sk_ct8 *ct = skl2_p_cur(p);
            SKL2_CFAIL(p, "E_SYNTAX", ct->line,
                "expected 'when' or 'default' in policy, got '%s'", ct->val);
        }
    }
    SKL2_PE1(p, "}");
    pol->rules = (Skl2PolicyRule *)skl2_copy_structs(p->a, &rules, sizeof(Skl2PolicyRule), &pol->rule_count);
    return pol;
}

static Skl2KvBlock *ensure_kv_subblock(Skl2Arena *a, Skl2KvBlock *blk, sk_ch *key) {
    Skl2KvVal *v = skl2_map_get(&blk->fields, key);
    if (!v) {
        v = skl2_new_kv(a, KV_BLOCK);
        v->block = ARENA_NEW(a, Skl2KvBlock);
        skl2_map_set(&blk->fields, key, v);
    }
    return v->block;
}

static void parse_fuse_entries(Skl2Parser *p, Skl2Vec *fusions_vec) {
    SKL2_PE1(p, "{");
    while (!skl2_p_is(p, TOK_OP1, "}")) {
        Skl2Vec lhs;
        skl2_vec_init(&lhs);
        do {
            skl2_vec_push(&lhs, (void *)skl2_p_eat_word(p)->val);
        } while (SKL2_PM1(p, "+"));
        skl2_p_eat(p, TOK_ARROW, NULL);
        Skl2Fusion *fu = ARENA_NEW(p->a, Skl2Fusion);
        fu->rhs = skl2_p_eat_word(p)->val;
        SKL2_PE1(p, ";");
        fu->lhs = (sk_ch **)skl2_copy_ptrs(p->a, &lhs, &fu->lhs_count);
        skl2_vec_push(fusions_vec, fu);
    }
    SKL2_PE1(p, "}");
}



static void parse_kv_item(Skl2Parser *p, Skl2KvBlock *blk, Skl2Vec *uses_vec, Skl2Vec *fusions_vec) {
    if (SKL2_PMK(p, "use")) {
        Skl2UseDef *u = ARENA_NEW(p->a, Skl2UseDef);
        skl2_parse_versioned_ref(p, &u->ref, &u->version);
        SKL2_PE1(p, ";");
        skl2_vec_push(uses_vec, u);
        return;
    }
    if (SKL2_PMK(p, "variant")) {
        sk_ch *vname = skl2_p_eat_word(p)->val;
        Skl2KvVal *vval = skl2_new_kv(p->a, KV_BLOCK);
        vval->block = skl2_parse_kv_block(p);
        skl2_map_set(&ensure_kv_subblock(p->a, blk, "variants")->fields, vname, vval);
        return;
    }
    if (SKL2_PMK(p, "policy")) {
        Skl2KvVal *pv = skl2_new_kv(p->a, KV_POLICY);
        pv->policy = parse_policy_block(p);
        skl2_map_set(&blk->fields, "policy", pv);
        return;
    }
    if (SKL2_PMK(p, "fuse")) {
        parse_fuse_entries(p, fusions_vec);
        return;
    }
    if (SKL2_PMK(p, "override")) {
        Skl2KvBlock *ov = skl2_parse_kv_block(p);
        Skl2KvBlock *dst = ensure_kv_subblock(p->a, blk, "overrides");
        for (size_t i = 0u; i < ov->fields.len; ++i)
            skl2_map_set(&dst->fields, ov->fields.order[i], skl2_map_get(&ov->fields, ov->fields.order[i]));
        return;
    }
    {
sk_ch *_i40_k = skl2_p_eat_word(p)->val;
    if (SKL2_PM1(p, "=")) {
        Skl2KvVal *_i40_val = parse_kv_value(p);
        SKL2_PE1(p, ";");
        skl2_map_set(&blk->fields, _i40_k, _i40_val);
    } else if (skl2_p_is(p, TOK_OP1, "{")) {
        Skl2KvVal *_i40_val = skl2_new_kv(p->a, KV_BLOCK);
        _i40_val->block = skl2_parse_kv_block(p);
        skl2_map_set(&blk->fields, _i40_k, _i40_val);
    } else {
        SKL2_CFAIL(p, "E_SYNTAX", skl2_p_cur(p)->line, "expected '=' or '{' after '%s'", _i40_k);
    }
}
}

Skl2KvBlock *skl2_parse_kv_block(Skl2Parser *p) {
    sk_ct8 *bt = SKL2_PE1(p, "{");
    skl2_p_enter(p, bt->line);
    Skl2KvBlock *blk = ARENA_NEW(p->a, Skl2KvBlock);
    Skl2Vec uses_vec, fusions_vec;
    skl2_vec_init(&uses_vec);
    skl2_vec_init(&fusions_vec);
    while (!skl2_p_is(p, TOK_OP1, "}")) {
        parse_kv_item(p, blk, &uses_vec, &fusions_vec);
    }
    SKL2_PE1(p, "}");
    skl2_p_leave(p);
    if (uses_vec.len > 0u) {
        Skl2KvVal *uv = skl2_new_kv(p->a, KV_USES);
        uv->uses = (Skl2UseDef *)skl2_copy_structs(p->a, &uses_vec, sizeof(Skl2UseDef), &uv->use_count);
        skl2_map_set(&blk->fields, "uses", uv);
    } else
        skl2_vec_free(&uses_vec);
    if (fusions_vec.len > 0u) {
        Skl2KvVal *fv = skl2_new_kv(p->a, KV_FUSIONS);
        fv->fusions = (Skl2Fusion *)skl2_copy_structs(p->a, &fusions_vec, sizeof(Skl2Fusion), &fv->fusion_count);
        skl2_map_set(&blk->fields, "fusions", fv);
    } else
        skl2_vec_free(&fusions_vec);
    return blk;
}

static int32_t expr_equal_d(const Skl2Expr *, const Skl2Expr *, uint32_t);

static int32_t expr_call_equal(const Skl2Expr *a, const Skl2Expr *b, uint32_t nd) {
    if (!skl2_streq(a->sval, b->sval) || a->arg_count != b->arg_count)
        return 0;
    for (size_t i = 0u; i < a->arg_count; ++i) {
        if (!expr_equal_d(a->args[i], b->args[i], nd))
            return 0;
    }
    return 1;
}

static int32_t expr_compound_equal(const Skl2Expr *a, const Skl2Expr *b, uint32_t nd) {
    if (a->kind == EXPR_UN)
        return skl2_streq(a->op, b->op) && expr_equal_d(a->a, b->a, nd);
    if (a->kind == EXPR_BIN)
        return skl2_streq(a->op, b->op) && expr_equal_d(a->a, b->a, nd) && expr_equal_d(a->b, b->b, nd);
    if (a->kind == EXPR_TERNARY)
        return expr_equal_d(a->a, b->a, nd) && expr_equal_d(a->b, b->b, nd) && expr_equal_d(a->c, b->c, nd);
    if (a->kind == EXPR_INDEX)
        return expr_equal_d(a->a, b->a, nd) && expr_equal_d(a->b, b->b, nd);
    if (a->kind == EXPR_FIELD)
        return skl2_streq(a->sval, b->sval) && expr_equal_d(a->a, b->a, nd);
    if (a->kind == EXPR_CALL)
        return expr_call_equal(a, b, nd);
    return 0;
}

static int32_t expr_equal_d(const Skl2Expr *a, const Skl2Expr *b, uint32_t d) {
    if (a == b)
        return 1;
    if (!a || !b || a->kind != b->kind || d > SKL2_MAX_WALK_DEPTH)
        return 0;
    if (a->kind == EXPR_INT)
        return a->ival == b->ival && a->is_u64 == b->is_u64;
    if (a->kind == EXPR_FLOAT)
        return a->fval == b->fval;
    if (a->kind == EXPR_STR || a->kind == EXPR_IDENT)
        return skl2_streq(a->sval, b->sval);
    return expr_compound_equal(a, b, d + 1u);
}

int32_t skl2_expr_equal(const Skl2Expr *a, const Skl2Expr *b) {
    return expr_equal_d(a, b, 0u);
}

static int32_t cmp_op_id(sk_ch *op) {
    static sk_ch *const kCmp[6] = { "==", "!=", "<", "<=", ">", ">=" };
    for (int32_t i = 0; i < 6; ++i) {
        if (skl2_streq(op, kCmp[i]))
            return i;
    }
    return -1;
}

static int32_t eval_cmp_i64(int32_t cid, int64_t x, int64_t y) {
    if (!cid) { return x == y; }
    if (cid == 1) { return x != y; }
    if (cid == 2) { return x < y; }
    if (cid == 3) { return x <= y; }
    if (cid == 4) { return x > y; }
    return x >= y;
}

static int32_t eval_cmp_u64(int32_t cid, uint64_t x, uint64_t y) {
    if (!cid) { return x == y; }
    if (cid == 1) { return x != y; }
    if (cid == 2) { return x < y; }
    if (cid == 3) { return x <= y; }
    if (cid == 4) { return x > y; }
    return x >= y;
}

static int32_t eval_cmp_f64(int32_t cid, double x, double y) {
    if (!cid) { return x == y; }
    if (cid == 1) { return x != y; }
    if (cid == 2) { return x < y; }
    if (cid == 3) { return x <= y; }
    if (cid == 4) { return x > y; }
    return x >= y;
}

#define EVAL_CMP(cid, x, y) \
    (_Generic((x), uint64_t: eval_cmp_u64, double: eval_cmp_f64, default: eval_cmp_i64)((cid), (x), (y)))
#include "skl2_parse_meta.h"

int32_t skl2_eval_meta_buf(Skl2Arena *a, const Skl2Expr *e, sk_ct5 *env,
    Skl2MetaVal *out, Skl2ErrBuf eb) {
    char *errbuf = eb.buf;
    size_t errcap = eb.cap;
    MetaEvalCtx ctx = { a, env, errbuf, errcap, 0u };
    return (int32_t)eval_meta_ctx(&ctx, e, out);
}

int32_t skl2_try_eval_meta(Skl2Arena *a, const Skl2Expr *e, sk_ct5 *env, Skl2MetaVal *out) {
    return skl2_eval_meta(a, e, env, out, NULL, 0u);
}
