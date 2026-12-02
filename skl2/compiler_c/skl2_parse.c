#include "skl2_common.h"

#include <sys/stat.h>
#include <unistd.h>

typedef struct Skl2Parser {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2Tok *toks;
    size_t count, idx;
    const char *file;
} Skl2Parser;

static const Skl2Tok *p_cur(Skl2Parser *p) { return &p->toks[p->idx < p->count ? p->idx : p->count - 1u]; }

static int p_is(Skl2Parser *p, Skl2TokKind kind, const char *val) {
    const Skl2Tok *t = p_cur(p);
    return t->kind == kind && (val == NULL || strcmp(t->val, val) == 0);
}

static const Skl2Tok *p_eat_any(Skl2Parser *p) {
    const Skl2Tok *t = p_cur(p);
    if (p->idx + 1u < p->count) p->idx++;
    return t;
}

static const Skl2Tok *p_eat(Skl2Parser *p, Skl2TokKind kind, const char *val) {
    const Skl2Tok *t = p_cur(p);
    if (t->kind != kind) skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "unexpected token '%s'", t->val);
    if (val != NULL && strcmp(t->val, val) != 0) skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "expected '%s', got '%s'", val, t->val);
    if (p->idx + 1u < p->count) p->idx++;
    return t;
}

static int p_match(Skl2Parser *p, Skl2TokKind kind, const char *val) {
    if (!p_is(p, kind, val)) return 0;
    if (p->idx + 1u < p->count) p->idx++;
    return 1;
}

static const char *unquote_tok(Skl2Arena *a, const char *s) {
    size_t n = strlen(s);
    return (n >= 2u && s[0] == '"' && s[n - 1u] == '"') ? skl2_arena_strndup(a, s + 1u, n - 2u) : skl2_arena_strdup(a, s);
}

static void *copy_ptrs(Skl2Arena *a, Skl2Vec *v, size_t *out_n) {
    void *dst = NULL;
    *out_n = v->len;
    if (v->len > 0u) {
        dst = skl2_arena_alloc(a, v->len * sizeof(void *));
        memcpy(dst, v->items, v->len * sizeof(void *));
    }
    skl2_vec_free(v);
    return dst;
}

static void stmt_list_push(Skl2StmtList *list, Skl2Stmt *st) {
    if (list->len >= list->cap) {
        size_t ncap = list->cap > 0u ? list->cap + list->cap : 8u;
        Skl2Stmt **ni = (Skl2Stmt **)realloc(list->items, ncap * sizeof(Skl2Stmt *));
        if (ni == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
        list->items = ni; list->cap = ncap;
    }
    list->items[list->len++] = st;
}

static Skl2Expr *parse_expr(Skl2Parser *p);
static Skl2Expr *parse_bin(Skl2Parser *p, int lvl);
static Skl2StmtList parse_block(Skl2Parser *p);
static Skl2Stmt *parse_stmt(Skl2Parser *p);
static Skl2Stmt *parse_if(Skl2Parser *p);
static Skl2KvBlock *parse_kv_block(Skl2Parser *p);

static int op_in_level(int lvl, const char *op) {
    static const char *const kOps[10][4] = {
        {"||"}, {"&&"}, {"|"}, {"^"}, {"&"},
        {"==", "!="}, {"<", ">", "<=", ">="}, {"<<", ">>"}, {"+", "-"}, {"*", "/"}
    };
    if (lvl < 0 || lvl >= 10) return 0;
    for (int i = 0; i < 4 && kOps[lvl][i] != NULL; ++i)
        if (strcmp(op, kOps[lvl][i]) == 0) return 1;
    return 0;
}

static Skl2Expr *new_expr(Skl2Arena *a, Skl2ExprKind kind) {
    Skl2Expr *e = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
    e->kind = kind;
    return e;
}

static Skl2KvVal *new_kv(Skl2Arena *a, Skl2KvKind kind) {
    Skl2KvVal *kv = (Skl2KvVal *)skl2_arena_alloc(a, sizeof(Skl2KvVal));
    kv->kind = kind;
    return kv;
}

static Skl2Stmt *new_stmt(Skl2Arena *a, Skl2StmtKind kind, int line) {
    Skl2Stmt *s = (Skl2Stmt *)skl2_arena_alloc(a, sizeof(Skl2Stmt));
    s->kind = kind; s->line = line;
    return s;
}

static void strip_suffix_copy(const char *s, char suffix, char buf[128]) {
    size_t n = strlen(s);
    if (n >= 128u) n = 127u;
    memcpy(buf, s, n);
    buf[n] = '\0';
    if (n > 0u && buf[n - 1u] == suffix) buf[n - 1u] = '\0';
}

static int64_t parse_int_literal(const char *s, int base, uint8_t *out_is_u64) {
    char buf[128];
    strip_suffix_copy(s, 'u', buf);
    uint64_t uv = strtoull(buf, NULL, base);
    if (out_is_u64 != NULL) *out_is_u64 = uv > (uint64_t)INT64_MAX ? 1u : 0u;
    return (int64_t)uv;
}

static double parse_float_literal(const char *s) {
    char buf[128];
    strip_suffix_copy(s, 'f', buf);
    return strtod(buf, NULL);
}

static Skl2Expr *parse_primary(Skl2Parser *p) {
    const Skl2Tok *t = p_cur(p);
    if (t->kind == TOK_INT || t->kind == TOK_HEX) {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_INT);
        e->ival = parse_int_literal(t->val, t->kind == TOK_HEX ? 16 : 10, &e->is_u64);
        return e;
    }
    if (t->kind == TOK_FLOAT) { p_eat_any(p); Skl2Expr *e = new_expr(p->a, EXPR_FLOAT); e->fval = parse_float_literal(t->val); return e; }
    if (t->kind == TOK_STRING) { p_eat_any(p); Skl2Expr *e = new_expr(p->a, EXPR_STR); e->sval = unquote_tok(p->a, t->val); return e; }
    if (t->kind == TOK_KW && (strcmp(t->val, "true") == 0 || strcmp(t->val, "false") == 0)) {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_INT);
        e->ival = strcmp(t->val, "true") == 0 ? 1 : 0;
        return e;
    }
    if (t->kind == TOK_IDENT) { p_eat_any(p); Skl2Expr *e = new_expr(p->a, EXPR_IDENT); e->sval = t->val; return e; }
    if (p_match(p, TOK_OP1, "(")) { Skl2Expr *e = parse_expr(p); p_eat(p, TOK_OP1, ")"); return e; }
    skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "unexpected token in expression: '%s'", t->val);
    return NULL;
}

static Skl2Expr *parse_postfix(Skl2Parser *p) {
    Skl2Expr *node = parse_primary(p);
    for (;;) {
        if (p_match(p, TOK_OP1, "(")) {
            Skl2Vec args; skl2_vec_init(&args);
            if (!p_is(p, TOK_OP1, ")")) {
                do { skl2_vec_push(&args, parse_expr(p)); } while (p_match(p, TOK_OP1, ","));
            }
            p_eat(p, TOK_OP1, ")");
            if (node->kind != EXPR_IDENT) {
                skl2_vec_free(&args);
                skl2_fail(p->err, "E_SYNTAX", p->file, p_cur(p)->line, "call target must be identifier");
            }
            Skl2Expr *call = new_expr(p->a, EXPR_CALL);
            call->sval = node->sval;
            call->args = (Skl2Expr **)copy_ptrs(p->a, &args, &call->arg_count);
            node = call;
        } else if (p_match(p, TOK_OP1, "[")) {
            Skl2Expr *e = new_expr(p->a, EXPR_INDEX);
            e->a = node; e->b = parse_expr(p);
            p_eat(p, TOK_OP1, "]");
            node = e;
        } else if (p_match(p, TOK_OP1, ".")) {
            Skl2Expr *e = new_expr(p->a, EXPR_FIELD);
            e->a = node; e->sval = p_eat_any(p)->val;
            node = e;
        } else return node;
    }
}

static Skl2Expr *parse_unary(Skl2Parser *p) {
    const Skl2Tok *t = p_cur(p);
    if (t->kind == TOK_OP1 && (strcmp(t->val, "-") == 0 || strcmp(t->val, "!") == 0 || strcmp(t->val, "~") == 0)) {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_UN);
        e->op = t->val; e->a = parse_unary(p);
        return e;
    }
    return parse_postfix(p);
}

static Skl2Expr *parse_bin(Skl2Parser *p, int lvl) {
    if (lvl >= 10) return parse_unary(p);
    Skl2Expr *node = parse_bin(p, lvl + 1);
    while ((p_cur(p)->kind == TOK_OP1 || p_cur(p)->kind == TOK_OP2) && op_in_level(lvl, p_cur(p)->val)) {
        Skl2Expr *bin = new_expr(p->a, EXPR_BIN);
        bin->op = p_eat_any(p)->val; bin->a = node; bin->b = parse_bin(p, lvl + 1);
        node = bin;
    }
    return node;
}

static Skl2Expr *parse_expr(Skl2Parser *p) {
    Skl2Expr *c = parse_bin(p, 0);
    if (!p_match(p, TOK_OP1, "?")) return c;
    Skl2Expr *e = new_expr(p->a, EXPR_TERNARY);
    e->a = c; e->b = parse_expr(p);
    p_eat(p, TOK_OP1, ":");
    e->c = parse_expr(p);
    return e;
}

static const char *parse_dotted_name(Skl2Parser *p) {
    Skl2Buf nm; skl2_buf_init(&nm);
    skl2_buf_puts(&nm, p_eat_any(p)->val);
    while (p_match(p, TOK_OP1, ".") || p_match(p, TOK_COLON2, NULL)) {
        skl2_buf_push_u8(&nm, '.');
        skl2_buf_puts(&nm, p_eat_any(p)->val);
    }
    const char *res = skl2_arena_strdup(p->a, (const char *)nm.data);
    skl2_buf_free(&nm);
    return res;
}

static void parse_versioned_ref(Skl2Parser *p, const char **out_name, const char **out_ver) {
    *out_name = parse_dotted_name(p);
    *out_ver = p_match(p, TOK_OP1, "@") ? p_eat_any(p)->val : "latest";
}

static Skl2KvVal *parse_kv_value(Skl2Parser *p) {
    const Skl2Tok *t = p_cur(p);
    if (t->kind == TOK_STRING) { p_eat_any(p); Skl2KvVal *kv = new_kv(p->a, KV_STR); kv->sval = unquote_tok(p->a, t->val); return kv; }
    if (t->kind == TOK_KW && (strcmp(t->val, "true") == 0 || strcmp(t->val, "false") == 0)) {
        p_eat_any(p);
        Skl2KvVal *kv = new_kv(p->a, KV_BOOL);
        kv->bval = strcmp(t->val, "true") == 0 ? 1 : 0;
        return kv;
    }
    if (p_match(p, TOK_OP1, "[")) {
        Skl2Vec items; skl2_vec_init(&items);
        if (!p_is(p, TOK_OP1, "]")) {
            do { skl2_vec_push(&items, parse_kv_value(p)); } while (p_match(p, TOK_OP1, ","));
        }
        p_eat(p, TOK_OP1, "]");
        Skl2KvVal *kv = new_kv(p->a, KV_LIST);
        kv->items = (Skl2KvVal **)copy_ptrs(p->a, &items, &kv->count);
        return kv;
    }
    if (p_is(p, TOK_OP1, "{")) { Skl2KvVal *kv = new_kv(p->a, KV_BLOCK); kv->block = parse_kv_block(p); return kv; }
    if (t->kind == TOK_INT || t->kind == TOK_HEX || t->kind == TOK_FLOAT || (t->kind == TOK_OP1 && strcmp(t->val, "-") == 0)) {
        Skl2Expr *ex = parse_expr(p);
        Skl2Map empty; skl2_map_init(&empty);
        Skl2MetaVal mv;
        char ebuf[256];
        int ok = skl2_eval_meta(p->a, ex, &empty, &mv, ebuf, sizeof(ebuf));
        skl2_map_free(&empty);
        if (!ok) skl2_fail(p->err, "E_CONST", p->file, t->line, "cannot evaluate kv expr: %s", ebuf);
        Skl2KvVal *kv = new_kv(p->a, mv.kind == META_FLOAT ? KV_FLOAT : KV_INT);
        if (mv.kind == META_FLOAT) kv->fval = mv.fval; else kv->ival = mv.ival;
        return kv;
    }
    if (t->kind == TOK_IDENT || t->kind == TOK_TYPE || t->kind == TOK_KW) {
        const char *name = parse_dotted_name(p);
        if (p_match(p, TOK_OP1, "(")) {
            Skl2Vec args; skl2_vec_init(&args);
            if (!p_is(p, TOK_OP1, ")")) {
                do { skl2_vec_push(&args, parse_kv_value(p)); } while (p_match(p, TOK_OP1, ","));
            }
            p_eat(p, TOK_OP1, ")");
            Skl2KvVal *kv = new_kv(p->a, KV_CALL);
            kv->sval = name;
            kv->items = (Skl2KvVal **)copy_ptrs(p->a, &args, &kv->count);
            return kv;
        }
        Skl2KvVal *kv = new_kv(p->a, KV_STR);
        kv->sval = name;
        return kv;
    }
    skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "unexpected value token '%s'", t->val);
    return NULL;
}

static Skl2Policy *parse_policy_block(Skl2Parser *p) {
    p_eat(p, TOK_OP1, "{");
    Skl2Policy *pol = (Skl2Policy *)skl2_arena_alloc(p->a, sizeof(Skl2Policy));
    Skl2Vec rules; skl2_vec_init(&rules);
    while (!p_is(p, TOK_OP1, "}")) {
        if (p_match(p, TOK_KW, "when")) {
            Skl2PolicyRule *r = (Skl2PolicyRule *)skl2_arena_alloc(p->a, sizeof(Skl2PolicyRule));
            r->cond = parse_expr(p);
            p_eat(p, TOK_FATARROW, NULL);
            r->target = p_eat_any(p)->val;
            p_eat(p, TOK_OP1, ";");
            skl2_vec_push(&rules, r);
        } else if (p_match(p, TOK_KW, "default")) {
            p_eat(p, TOK_FATARROW, NULL);
            pol->default_target = p_eat_any(p)->val;
            p_eat(p, TOK_OP1, ";");
        } else {
            skl2_vec_free(&rules);
            skl2_fail(p->err, "E_SYNTAX", p->file, p_cur(p)->line, "expected 'when' or 'default' in policy, got '%s'", p_cur(p)->val);
        }
    }
    p_eat(p, TOK_OP1, "}");
    pol->rule_count = rules.len;
    if (rules.len > 0u) {
        pol->rules = (Skl2PolicyRule *)skl2_arena_alloc(p->a, rules.len * sizeof(Skl2PolicyRule));
        for (size_t i = 0u; i < rules.len; ++i) pol->rules[i] = *(Skl2PolicyRule *)rules.items[i];
    }
    skl2_vec_free(&rules);
    return pol;
}

static Skl2KvBlock *ensure_kv_subblock(Skl2Arena *a, Skl2KvBlock *blk, const char *key) {
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, key);
    if (v == NULL) {
        v = new_kv(a, KV_BLOCK);
        v->block = (Skl2KvBlock *)skl2_arena_alloc(a, sizeof(Skl2KvBlock));
        skl2_map_set(&blk->fields, key, v);
    }
    return v->block;
}

static Skl2KvBlock *parse_kv_block(Skl2Parser *p) {
    p_eat(p, TOK_OP1, "{");
    Skl2KvBlock *blk = (Skl2KvBlock *)skl2_arena_alloc(p->a, sizeof(Skl2KvBlock));
    Skl2Vec uses_vec, fusions_vec;
    skl2_vec_init(&uses_vec); skl2_vec_init(&fusions_vec);
    while (!p_is(p, TOK_OP1, "}")) {
        if (p_match(p, TOK_KW, "use")) {
            Skl2UseDef *u = (Skl2UseDef *)skl2_arena_alloc(p->a, sizeof(Skl2UseDef));
            parse_versioned_ref(p, &u->ref, &u->version);
            p_eat(p, TOK_OP1, ";");
            skl2_vec_push(&uses_vec, u);
        } else if (p_match(p, TOK_KW, "variant")) {
            const char *vname = p_eat_any(p)->val;
            Skl2KvVal *vval = new_kv(p->a, KV_BLOCK);
            vval->block = parse_kv_block(p);
            skl2_map_set(&ensure_kv_subblock(p->a, blk, "variants")->fields, vname, vval);
        } else if (p_match(p, TOK_KW, "policy")) {
            Skl2KvVal *pv = new_kv(p->a, KV_POLICY);
            pv->policy = parse_policy_block(p);
            skl2_map_set(&blk->fields, "policy", pv);
        } else if (p_match(p, TOK_KW, "fuse")) {
            p_eat(p, TOK_OP1, "{");
            while (!p_is(p, TOK_OP1, "}")) {
                Skl2Vec lhs; skl2_vec_init(&lhs);
                do { skl2_vec_push(&lhs, (void *)p_eat_any(p)->val); } while (p_match(p, TOK_OP1, "+"));
                p_eat(p, TOK_ARROW, NULL);
                Skl2Fusion *fu = (Skl2Fusion *)skl2_arena_alloc(p->a, sizeof(Skl2Fusion));
                fu->rhs = p_eat_any(p)->val;
                p_eat(p, TOK_OP1, ";");
                fu->lhs = (const char **)copy_ptrs(p->a, &lhs, &fu->lhs_count);
                skl2_vec_push(&fusions_vec, fu);
            }
            p_eat(p, TOK_OP1, "}");
        } else if (p_match(p, TOK_KW, "override")) {
            Skl2KvBlock *ov = parse_kv_block(p), *dst = ensure_kv_subblock(p->a, blk, "overrides");
            for (size_t i = 0u; i < ov->fields.len; ++i)
                skl2_map_set(&dst->fields, ov->fields.order[i], skl2_map_get(&ov->fields, ov->fields.order[i]));
        } else {
            const char *k = p_eat_any(p)->val;
            if (p_match(p, TOK_OP1, "=")) {
                Skl2KvVal *val = parse_kv_value(p);
                p_eat(p, TOK_OP1, ";");
                skl2_map_set(&blk->fields, k, val);
            } else if (p_is(p, TOK_OP1, "{")) {
                Skl2KvVal *val = new_kv(p->a, KV_BLOCK);
                val->block = parse_kv_block(p);
                skl2_map_set(&blk->fields, k, val);
            } else skl2_fail(p->err, "E_SYNTAX", p->file, p_cur(p)->line, "expected '=' or '{' after '%s'", k);
        }
    }
    p_eat(p, TOK_OP1, "}");
    if (uses_vec.len > 0u) {
        Skl2KvVal *uv = new_kv(p->a, KV_USES);
        uv->use_count = uses_vec.len;
        uv->uses = (Skl2UseDef *)skl2_arena_alloc(p->a, uses_vec.len * sizeof(Skl2UseDef));
        for (size_t i = 0u; i < uses_vec.len; ++i) uv->uses[i] = *(Skl2UseDef *)uses_vec.items[i];
        skl2_map_set(&blk->fields, "uses", uv);
    }
    if (fusions_vec.len > 0u) {
        Skl2KvVal *fv = new_kv(p->a, KV_FUSIONS);
        fv->fusion_count = fusions_vec.len;
        fv->fusions = (Skl2Fusion *)skl2_arena_alloc(p->a, fusions_vec.len * sizeof(Skl2Fusion));
        for (size_t i = 0u; i < fusions_vec.len; ++i) fv->fusions[i] = *(Skl2Fusion *)fusions_vec.items[i];
        skl2_map_set(&blk->fields, "fusions", fv);
    }
    skl2_vec_free(&uses_vec); skl2_vec_free(&fusions_vec);
    return blk;
}

static Skl2Attr parse_attrs(Skl2Parser *p) {
    Skl2Attr attrs; memset(&attrs, 0, sizeof(attrs));
    while (p_match(p, TOK_OP1, "@")) {
        const Skl2Tok *at = p_eat_any(p);
        const char *name = at->val;
        int ln = at->line;
        int is_pdl = strcmp(name, "pdl") == 0, is_exp = strcmp(name, "export") == 0;
        int is_clu = strcmp(name, "cluster") == 0, is_con = strcmp(name, "concept") == 0;
        if (!is_pdl && !is_exp && !is_clu && !is_con)
            skl2_fail(p->err, "E_ATTR", p->file, ln, "unknown attribute @%s (allowed: cluster, concept, export, pdl)", name);
        if (p_match(p, TOK_OP1, "(")) {
            Skl2Vec args; skl2_vec_init(&args);
            if (!p_is(p, TOK_OP1, ")")) {
                do { skl2_vec_push(&args, (void *)p_eat_any(p)->val); } while (p_match(p, TOK_OP1, ","));
            }
            p_eat(p, TOK_OP1, ")");
            if (is_pdl || is_exp) { skl2_vec_free(&args); skl2_fail(p->err, "E_ATTR", p->file, ln, "attribute @%s takes no arguments", name); }
            if (is_clu) {
                int ok = args.len == 3u;
                for (size_t i = 0u; ok && i < 3u; ++i) {
                    const char *s = (const char *)args.items[i];
                    if (s[0] == '\0') ok = 0;
                    for (size_t j = 0u; ok && s[j] != '\0'; ++j) if (!isdigit((unsigned char)s[j])) ok = 0;
                    if (ok) attrs.cluster[i] = atoi(s);
                }
                if (!ok) { skl2_vec_free(&args); skl2_fail(p->err, "E_ATTR", p->file, ln, "@cluster expects 3 integer dimensions"); }
                attrs.has_cluster = 1;
            } else if (is_con) {
                if (args.len != 1u) { skl2_vec_free(&args); skl2_fail(p->err, "E_ATTR", p->file, ln, "@concept expects 1 argument, got %zu", args.len); }
                attrs.concept_name = (const char *)args.items[0];
            }
            skl2_vec_free(&args);
        } else {
            if (is_clu || is_con) skl2_fail(p->err, "E_ATTR", p->file, ln, "attribute @%s requires arguments", name);
            if (is_pdl) attrs.has_pdl = 1;
            if (is_exp) attrs.has_export = 1;
        }
    }
    return attrs;
}

static Skl2StmtList parse_block(Skl2Parser *p) {
    p_eat(p, TOK_OP1, "{");
    Skl2StmtList stmts; memset(&stmts, 0, sizeof(stmts));
    while (!p_is(p, TOK_OP1, "}")) stmt_list_push(&stmts, parse_stmt(p));
    p_eat(p, TOK_OP1, "}");
    return stmts;
}

static Skl2Stmt *parse_if(Skl2Parser *p) {
    const Skl2Tok *t = p_eat(p, TOK_KW, "if");
    int is_ce = p_match(p, TOK_KW, "constexpr");
    p_eat(p, TOK_OP1, "(");
    Skl2Expr *cond = parse_expr(p);
    p_eat(p, TOK_OP1, ")");
    Skl2Stmt *st = new_stmt(p->a, is_ce ? STMT_IF_CONSTEXPR : STMT_IF, t->line);
    st->e1 = cond; st->body = parse_block(p);
    if (p_match(p, TOK_KW, "else")) {
        if (p_is(p, TOK_KW, "if")) stmt_list_push(&st->else_body, parse_if(p));
        else st->else_body = parse_block(p);
    }
    return st;
}

static Skl2Stmt *parse_stmt(Skl2Parser *p) {
    const Skl2Tok *t = p_cur(p);
    int ln = t->line;
    if (p_match(p, TOK_KW, "shared")) {
        Skl2Stmt *st = new_stmt(p->a, STMT_SHARED, ln);
        st->vtype = p_eat(p, TOK_TYPE, NULL)->val;
        st->name = p_eat(p, TOK_IDENT, NULL)->val;
        p_eat(p, TOK_OP1, "["); st->e1 = parse_expr(p); p_eat(p, TOK_OP1, "]"); p_eat(p, TOK_OP1, ";");
        return st;
    }
    if (t->kind == TOK_KW && (strcmp(t->val, "reg") == 0 || strcmp(t->val, "ureg") == 0)) {
        const char *storage = p_eat(p, TOK_KW, NULL)->val;
        const char *vtype = p_eat(p, TOK_TYPE, NULL)->val;
        const char *name = p_eat(p, TOK_IDENT, NULL)->val;
        int is_arr = p_match(p, TOK_OP1, "[");
        Skl2Stmt *st = new_stmt(p->a, is_arr ? STMT_REG_ARRAY : STMT_DECL, ln);
        st->storage = storage; st->vtype = vtype; st->name = name;
        if (is_arr) { st->e1 = parse_expr(p); p_eat(p, TOK_OP1, "]"); }
        else st->e1 = p_match(p, TOK_OP1, "=") ? parse_expr(p) : NULL;
        p_eat(p, TOK_OP1, ";");
        return st;
    }
    if (p_match(p, TOK_KW, "return")) { p_eat(p, TOK_OP1, ";"); return new_stmt(p->a, STMT_RETURN, ln); }
    if (p_match(p, TOK_KW, "break")) { p_eat(p, TOK_OP1, ";"); return new_stmt(p->a, STMT_BREAK, ln); }
    if (p_match(p, TOK_KW, "while")) {
        Skl2Stmt *st = new_stmt(p->a, STMT_WHILE, ln);
        p_eat(p, TOK_OP1, "("); st->e1 = parse_expr(p); p_eat(p, TOK_OP1, ")");
        st->body = parse_block(p);
        return st;
    }
    if (p_is(p, TOK_KW, "if")) return parse_if(p);
    if (p_match(p, TOK_KW, "unroll")) {
        Skl2Stmt *st = new_stmt(p->a, STMT_UNROLL, ln);
        p_eat(p, TOK_OP1, "("); st->name = p_eat(p, TOK_IDENT, NULL)->val; p_eat(p, TOK_OP1, "=");
        st->e1 = parse_expr(p); p_eat(p, TOK_DOTDOT, NULL); st->e2 = parse_expr(p); p_eat(p, TOK_OP1, ")");
        st->body = parse_block(p);
        return st;
    }
    if (t->kind == TOK_KW && (strcmp(t->val, "for") == 0 || strcmp(t->val, "pipeline") == 0)) {
        int is_pipe = p_match(p, TOK_KW, "pipeline");
        p_eat(p, TOK_KW, "for"); p_eat(p, TOK_OP1, "(");
        const char *storage = "reg";
        if (p_cur(p)->kind == TOK_KW && (strcmp(p_cur(p)->val, "reg") == 0 || strcmp(p_cur(p)->val, "ureg") == 0))
            storage = p_eat(p, TOK_KW, NULL)->val;
        Skl2Stmt *st = new_stmt(p->a, is_pipe ? STMT_PIPELINE_FOR : STMT_FOR, ln);
        st->storage = storage;
        st->vtype = p_eat(p, TOK_TYPE, NULL)->val;
        st->name = p_eat(p, TOK_IDENT, NULL)->val;
        p_eat(p, TOK_OP1, "="); st->e1 = parse_expr(p); p_eat(p, TOK_OP1, ";");
        st->e2 = parse_expr(p); p_eat(p, TOK_OP1, ";");
        Skl2Stmt *step = new_stmt(p->a, STMT_ASSIGN, ln);
        step->e1 = parse_expr(p); step->op = p_eat_any(p)->val; step->e2 = parse_expr(p);
        p_eat(p, TOK_OP1, ")");
        st->step = step; st->body = parse_block(p);
        return st;
    }
    Skl2Expr *lhs = parse_expr(p);
    const Skl2Tok *nt = p_cur(p);
    if ((nt->kind == TOK_OP1 || nt->kind == TOK_OP2) &&
        (strcmp(nt->val, "=") == 0 || strcmp(nt->val, "+=") == 0 || strcmp(nt->val, "-=") == 0 ||
         strcmp(nt->val, "*=") == 0 || strcmp(nt->val, "&=") == 0 || strcmp(nt->val, "|=") == 0)) {
        Skl2Stmt *st = new_stmt(p->a, STMT_ASSIGN, ln);
        st->op = p_eat_any(p)->val; st->e1 = lhs; st->e2 = parse_expr(p);
        p_eat(p, TOK_OP1, ";");
        return st;
    }
    p_eat(p, TOK_OP1, ";");
    Skl2Stmt *st = new_stmt(p->a, STMT_EXPR, ln);
    st->e1 = lhs;
    return st;
}

static Skl2MacroDef *parse_macro(Skl2Parser *p, Skl2Attr attrs) {
    const Skl2Tok *t = p_eat(p, TOK_KW, "macro");
    Skl2MacroDef *m = (Skl2MacroDef *)skl2_arena_alloc(p->a, sizeof(Skl2MacroDef));
    m->name = p_eat(p, TOK_IDENT, NULL)->val;
    p_eat(p, TOK_OP1, "(");
    Skl2Vec params; skl2_vec_init(&params);
    if (!p_is(p, TOK_OP1, ")")) {
        do { skl2_vec_push(&params, (void *)p_eat(p, TOK_IDENT, NULL)->val); } while (p_match(p, TOK_OP1, ","));
    }
    p_eat(p, TOK_OP1, ")");
    m->params = (const char **)copy_ptrs(p->a, &params, &m->param_count);
    m->body = parse_block(p); m->attrs = attrs; m->file = p->file; m->line = t->line;
    return m;
}

static Skl2InstDef *parse_instantiate(Skl2Parser *p) {
    const Skl2Tok *t = p_eat(p, TOK_KW, "instantiate");
    Skl2InstDef *inst = (Skl2InstDef *)skl2_arena_alloc(p->a, sizeof(Skl2InstDef));
    inst->tpl_name = p_eat(p, TOK_IDENT, NULL)->val;
    Skl2Vec targs; skl2_vec_init(&targs);
    if (p_match(p, TOK_OP1, "<")) {
        if (!p_is(p, TOK_OP1, ">")) {
            do { skl2_vec_push(&targs, parse_bin(p, 7)); } while (p_match(p, TOK_OP1, ","));
        }
        p_eat(p, TOK_OP1, ">");
    }
    p_eat(p, TOK_KW, "as");
    inst->name = p_eat(p, TOK_IDENT, NULL)->val;
    p_eat(p, TOK_OP1, ";");
    inst->args = (Skl2Expr **)copy_ptrs(p->a, &targs, &inst->arg_count);
    inst->file = p->file; inst->line = t->line;
    return inst;
}

static Skl2KernelDef *parse_kernel(Skl2Parser *p, Skl2Attr attrs, int is_template, int is_private) {
    const Skl2Tok *t = p_eat(p, TOK_KW, "kernel");
    Skl2KernelDef *k = (Skl2KernelDef *)skl2_arena_alloc(p->a, sizeof(Skl2KernelDef));
    p_eat(p, TOK_OP1, "["); k->block_expr = parse_expr(p); p_eat(p, TOK_OP1, ","); k->regs_expr = parse_expr(p); p_eat(p, TOK_OP1, "]");
    k->name = p_eat(p, TOK_IDENT, NULL)->val;
    Skl2Vec tparams, params;
    skl2_vec_init(&tparams); skl2_vec_init(&params);
    if (is_template) {
        p_eat(p, TOK_OP1, "<");
        do { skl2_vec_push(&tparams, (void *)p_eat(p, TOK_IDENT, NULL)->val); } while (p_match(p, TOK_OP1, ","));
        p_eat(p, TOK_OP1, ">");
    }
    p_eat(p, TOK_OP1, "(");
    if (!p_is(p, TOK_OP1, ")")) {
        do {
            Skl2ParamDef *pd = (Skl2ParamDef *)skl2_arena_alloc(p->a, sizeof(Skl2ParamDef));
            if (p_match(p, TOK_KW, "if")) { p_eat(p, TOK_OP1, "("); pd->cond = parse_expr(p); p_eat(p, TOK_OP1, ")"); }
            if (p_match(p, TOK_IDENT, "blob")) {
                p_eat(p, TOK_OP1, "["); pd->blob_bytes = parse_expr(p); p_eat(p, TOK_OP1, ",");
                pd->blob_align = parse_expr(p); p_eat(p, TOK_OP1, "]");
                pd->name = p_eat(p, TOK_IDENT, NULL)->val; pd->type = "blob"; pd->is_blob = 1;
            } else {
                int is_global = p_match(p, TOK_KW, "global");
                pd->type = p_eat(p, TOK_TYPE, NULL)->val;
                pd->is_ptr = p_match(p, TOK_OP1, "*") || is_global;
                pd->name = p_eat(p, TOK_IDENT, NULL)->val;
            }
            skl2_vec_push(&params, pd);
        } while (p_match(p, TOK_OP1, ","));
    }
    p_eat(p, TOK_OP1, ")");
    k->tparams = (const char **)copy_ptrs(p->a, &tparams, &k->tparam_count);
    k->param_count = params.len;
    if (params.len > 0u) {
        k->params = (Skl2ParamDef *)skl2_arena_alloc(p->a, params.len * sizeof(Skl2ParamDef));
        for (size_t i = 0u; i < params.len; ++i) k->params[i] = *(Skl2ParamDef *)params.items[i];
    }
    skl2_vec_free(&params);
    k->body = parse_block(p); k->attrs = attrs; k->is_template = is_template;
    k->is_private = is_private; k->file = p->file; k->line = t->line;
    return k;
}

static Skl2Map *get_ver_map(Skl2Arena *a, Skl2Map *table, const char *name) {
    Skl2Map *vers = (Skl2Map *)skl2_map_get(table, name);
    if (vers == NULL) {
        vers = (Skl2Map *)skl2_arena_alloc(a, sizeof(Skl2Map));
        skl2_map_set(table, name, vers);
    }
    return vers;
}

Skl2Unit *skl2_parse_file(Skl2Arena *a, Skl2Err *err, const char *src, const char *file) {
    size_t tok_count = 0u;
    Skl2Tok *toks = skl2_tokenize(a, err, src, file, &tok_count);
    Skl2Parser p = { a, err, toks, tok_count, 0u, file };
    Skl2Unit *u = (Skl2Unit *)skl2_arena_alloc(a, sizeof(Skl2Unit));
    Skl2Map seen_k; skl2_map_init(&seen_k);
    while (p_cur(&p)->kind != TOK_EOF) {
        Skl2Attr attrs = parse_attrs(&p);
        const Skl2Tok *t = p_cur(&p);
        if (t->kind != TOK_KW) { skl2_map_free(&seen_k); skl2_fail(err, "E_SYNTAX", file, t->line, "unexpected top-level token '%s'", t->val); }
        const char *kw = t->val;
        if (strcmp(kw, "import") == 0) {
            p_eat(&p, TOK_KW, "import");
            Skl2Import *imp = (Skl2Import *)skl2_arena_alloc(a, sizeof(Skl2Import));
            imp->path = unquote_tok(a, p_eat(&p, TOK_STRING, NULL)->val); imp->line = t->line;
            p_eat(&p, TOK_OP1, ";");
            skl2_vec_push(&u->imports, imp);
        } else if (strcmp(kw, "use") == 0) {
            p_eat(&p, TOK_KW, "use");
            Skl2UseDef *ud = (Skl2UseDef *)skl2_arena_alloc(a, sizeof(Skl2UseDef));
            parse_versioned_ref(&p, &ud->ref, &ud->version);
            p_eat(&p, TOK_OP1, ";");
            ud->file = file; ud->line = t->line;
            skl2_vec_push(&u->uses, ud);
        } else if (strcmp(kw, "const") == 0) {
            p_eat(&p, TOK_KW, "const");
            const char *name = p_eat(&p, TOK_IDENT, NULL)->val;
            if (skl2_map_has(&u->consts, name)) { skl2_map_free(&seen_k); skl2_fail(err, "E_DUP_DEF", file, t->line, "duplicate const definition '%s'", name); }
            p_eat(&p, TOK_OP1, "=");
            Skl2ConstDef *cd = (Skl2ConstDef *)skl2_arena_alloc(a, sizeof(Skl2ConstDef));
            cd->name = name; cd->expr = parse_expr(&p); cd->file = file; cd->line = t->line;
            p_eat(&p, TOK_OP1, ";");
            skl2_map_set(&u->consts, name, cd);
        } else if (strcmp(kw, "codec") == 0 || strcmp(kw, "epilogue") == 0 || strcmp(kw, "concept") == 0) {
            p_eat(&p, TOK_KW, kw);
            const char *name = p_eat_any(&p)->val;
            Skl2Map *dst = strcmp(kw, "codec") == 0 ? &u->codecs : (strcmp(kw, "epilogue") == 0 ? &u->epilogues : &u->concepts);
            if (skl2_map_has(dst, name)) { skl2_map_free(&seen_k); skl2_fail(err, "E_DUP_DEF", file, t->line, "duplicate %s definition '%s'", kw, name); }
            Skl2KvBlock *blk = parse_kv_block(&p);
            blk->file = file; blk->line = t->line;
            skl2_map_set(dst, name, blk);
        } else if (strcmp(kw, "primitive") == 0 || strcmp(kw, "model") == 0) {
            int is_model = strcmp(kw, "model") == 0;
            p_eat(&p, TOK_KW, kw);
            const char *nm = NULL, *ver = NULL;
            parse_versioned_ref(&p, &nm, &ver);
            if (strcmp(ver, "latest") == 0) ver = "v1";
            Skl2Map *vers = get_ver_map(a, is_model ? &u->models : &u->primitives, nm);
            if (skl2_map_has(vers, ver)) { skl2_map_free(&seen_k); skl2_fail(err, "E_DUP_DEF", file, t->line, "duplicate %s definition %s@%s", kw, nm, ver); }
            const char *parent = NULL, *parent_ver = "latest";
            if (is_model && p_match(&p, TOK_KW, "extends")) parse_versioned_ref(&p, &parent, &parent_ver);
            Skl2KvBlock *blk = parse_kv_block(&p);
            blk->file = file; blk->line = t->line;
            if (is_model) {
                Skl2ModelDef *md = (Skl2ModelDef *)skl2_arena_alloc(a, sizeof(Skl2ModelDef));
                *md = (Skl2ModelDef){ nm, ver, parent, parent_ver, blk, file, t->line };
                skl2_map_set(vers, ver, md);
            } else {
                Skl2PrimDef *pd = (Skl2PrimDef *)skl2_arena_alloc(a, sizeof(Skl2PrimDef));
                *pd = (Skl2PrimDef){ nm, ver, blk, file, t->line };
                skl2_map_set(vers, ver, pd);
            }
        } else if (strcmp(kw, "macro") == 0) {
            Skl2MacroDef *m = parse_macro(&p, attrs);
            if (skl2_map_has(&u->macros, m->name)) { skl2_map_free(&seen_k); skl2_fail(err, "E_DUP_DEF", file, m->line, "duplicate macro definition '%s'", m->name); }
            skl2_map_set(&u->macros, m->name, m);
        } else if (strcmp(kw, "template") == 0) {
            p_eat(&p, TOK_KW, "template");
            Skl2KernelDef *k = parse_kernel(&p, attrs, 1, 0);
            if (skl2_map_has(&u->templates, k->name)) { skl2_map_free(&seen_k); skl2_fail(err, "E_DUP_DEF", file, k->line, "duplicate template definition '%s'", k->name); }
            skl2_map_set(&u->templates, k->name, k);
        } else if (strcmp(kw, "instantiate") == 0) {
            Skl2InstDef *inst = parse_instantiate(&p);
            if (skl2_map_has(&seen_k, inst->name)) { skl2_map_free(&seen_k); skl2_fail(err, "E_DUP_DEF", file, inst->line, "duplicate kernel definition '%s'", inst->name); }
            skl2_map_set(&seen_k, inst->name, (void *)1);
            skl2_vec_push(&u->instantiations, inst);
        } else if (strcmp(kw, "kernel") == 0 || strcmp(kw, "private") == 0) {
            int is_priv = p_match(&p, TOK_KW, "private");
            Skl2KernelDef *k = parse_kernel(&p, attrs, 0, is_priv);
            if (skl2_map_has(&seen_k, k->name)) { skl2_map_free(&seen_k); skl2_fail(err, "E_DUP_DEF", file, k->line, "duplicate kernel definition '%s'", k->name); }
            skl2_map_set(&seen_k, k->name, (void *)1);
            skl2_vec_push(&u->kernels, k);
        } else {
            skl2_map_free(&seen_k);
            skl2_fail(err, "E_SYNTAX", file, t->line, "unexpected top-level token '%s'", kw);
        }
    }
    skl2_map_free(&seen_k);
    return u;
}

int skl2_expr_equal(const Skl2Expr *a, const Skl2Expr *b) {
    if (a == b) return 1;
    if (a == NULL || b == NULL || a->kind != b->kind) return 0;
    switch (a->kind) {
    case EXPR_INT: return a->ival == b->ival;
    case EXPR_FLOAT: return a->fval == b->fval;
    case EXPR_STR: case EXPR_IDENT: return strcmp(a->sval, b->sval) == 0;
    case EXPR_UN: return strcmp(a->op, b->op) == 0 && skl2_expr_equal(a->a, b->a);
    case EXPR_BIN: return strcmp(a->op, b->op) == 0 && skl2_expr_equal(a->a, b->a) && skl2_expr_equal(a->b, b->b);
    case EXPR_TERNARY: return skl2_expr_equal(a->a, b->a) && skl2_expr_equal(a->b, b->b) && skl2_expr_equal(a->c, b->c);
    case EXPR_INDEX: return skl2_expr_equal(a->a, b->a) && skl2_expr_equal(a->b, b->b);
    case EXPR_FIELD: return strcmp(a->sval, b->sval) == 0 && skl2_expr_equal(a->a, b->a);
    case EXPR_CALL:
        if (strcmp(a->sval, b->sval) != 0 || a->arg_count != b->arg_count) return 0;
        for (size_t i = 0u; i < a->arg_count; ++i) if (!skl2_expr_equal(a->args[i], b->args[i])) return 0;
        return 1;
    }
    return 0;
}

static int meta_truthy(const Skl2MetaVal *v) {
    if (v->kind == META_INT) return v->ival != 0;
    if (v->kind == META_FLOAT) return v->fval != 0.0;
    if (v->kind == META_STR) return v->sval != NULL && v->sval[0] != '\0';
    return v->kind == META_DICT;
}

static int cmp_op_id(const char *op) {
    static const char *const kCmp[6] = { "==", "!=", "<", "<=", ">", ">=" };
    for (int i = 0; i < 6; ++i) if (strcmp(op, kCmp[i]) == 0) return i;
    return -1;
}

static int64_t eval_cmp_i(int cid, int64_t x, int64_t y) {
    switch (cid) {
    case 0: return x == y; case 1: return x != y; case 2: return x < y;
    case 3: return x <= y; case 4: return x > y; default: return x >= y;
    }
}

static int64_t eval_cmp_u(int cid, uint64_t x, uint64_t y) {
    switch (cid) {
    case 0: return x == y; case 1: return x != y; case 2: return x < y;
    case 3: return x <= y; case 4: return x > y; default: return x >= y;
    }
}

static int64_t eval_cmp_f(int cid, double x, double y) {
    switch (cid) {
    case 0: return x == y; case 1: return x != y; case 2: return x < y;
    case 3: return x <= y; case 4: return x > y; default: return x >= y;
    }
}

int skl2_eval_meta(Skl2Arena *a, const Skl2Expr *e, const Skl2Map *env, Skl2MetaVal *out, char *errbuf, size_t errcap) {
    memset(out, 0, sizeof(*out));
    if (e == NULL) { if (errbuf) snprintf(errbuf, errcap, "null expr"); return 0; }
    switch (e->kind) {
    case EXPR_INT: out->kind = META_INT; out->ival = e->ival; out->is_u64 = e->is_u64; return 1;
    case EXPR_FLOAT: out->kind = META_FLOAT; out->fval = e->fval; return 1;
    case EXPR_STR: out->kind = META_STR; out->sval = e->sval; return 1;
    case EXPR_IDENT: {
        Skl2MetaVal *v = env != NULL ? (Skl2MetaVal *)skl2_map_get(env, e->sval) : NULL;
        if (v != NULL && v->kind != META_NONE) { *out = *v; return 1; }
        if (errbuf) snprintf(errbuf, errcap, "not const: %s", e->sval);
        return 0;
    }
    case EXPR_FIELD: {
        Skl2MetaVal base;
        if (!skl2_eval_meta(a, e->a, env, &base, errbuf, errcap)) return 0;
        if (base.kind == META_DICT && base.dict != NULL) {
            Skl2MetaVal *fv = (Skl2MetaVal *)skl2_map_get(base.dict, e->sval);
            if (fv != NULL && fv->kind != META_NONE) { *out = *fv; return 1; }
        }
        if (errbuf) snprintf(errbuf, errcap, "missing field %s", e->sval);
        return 0;
    }
    case EXPR_UN: {
        Skl2MetaVal v;
        if (!skl2_eval_meta(a, e->a, env, &v, errbuf, errcap)) return 0;
        if (strcmp(e->op, "-") == 0) {
            if (v.kind == META_FLOAT) { out->kind = META_FLOAT; out->fval = -v.fval; return 1; }
            if (v.kind == META_INT) { out->kind = META_INT; out->ival = (int64_t)(0ull - (uint64_t)v.ival); out->is_u64 = v.is_u64; return 1; }
        } else if (strcmp(e->op, "~") == 0) {
            if (v.kind == META_INT) { out->kind = META_INT; out->ival = ~v.ival; out->is_u64 = v.is_u64; return 1; }
            if (v.kind == META_FLOAT) { out->kind = META_INT; out->ival = ~(int64_t)v.fval; return 1; }
        } else if (strcmp(e->op, "!") == 0) { out->kind = META_INT; out->ival = meta_truthy(&v) ? 0 : 1; return 1; }
        if (errbuf) snprintf(errbuf, errcap, "bad unary op %s", e->op);
        return 0;
    }
    case EXPR_TERNARY: {
        Skl2MetaVal cv;
        if (!skl2_eval_meta(a, e->a, env, &cv, errbuf, errcap)) return 0;
        return skl2_eval_meta(a, meta_truthy(&cv) ? e->b : e->c, env, out, errbuf, errcap);
    }
    case EXPR_BIN: {
        Skl2MetaVal lv, rv;
        if (!skl2_eval_meta(a, e->a, env, &lv, errbuf, errcap)) return 0;
        const char *op = e->op;
        if (strcmp(op, "&&") == 0) {
            out->kind = META_INT;
            if (!meta_truthy(&lv)) { out->ival = 0; return 1; }
            if (!skl2_eval_meta(a, e->b, env, &rv, errbuf, errcap)) return 0;
            out->ival = meta_truthy(&rv) ? 1 : 0; return 1;
        }
        if (strcmp(op, "||") == 0) {
            out->kind = META_INT;
            if (meta_truthy(&lv)) { out->ival = 1; return 1; }
            if (!skl2_eval_meta(a, e->b, env, &rv, errbuf, errcap)) return 0;
            out->ival = meta_truthy(&rv) ? 1 : 0; return 1;
        }
        if (!skl2_eval_meta(a, e->b, env, &rv, errbuf, errcap)) return 0;
        if (lv.kind == META_STR && rv.kind == META_STR) {
            if (strcmp(op, "==") == 0 || strcmp(op, "!=") == 0) {
                out->kind = META_INT; out->ival = (strcmp(lv.sval, rv.sval) == 0) ^ (op[0] == '!'); return 1;
            }
            if (errbuf) snprintf(errbuf, errcap, "bad string op %s", op);
            return 0;
        }
        int cid = cmp_op_id(op);
        if (lv.kind == META_INT && rv.kind == META_INT) {
            int64_t x = lv.ival, y = rv.ival;
            int is_u = lv.is_u64 || rv.is_u64;
            if (cid >= 0) {
                if (is_u) { out->kind = META_INT; out->ival = eval_cmp_u(cid, (uint64_t)x, (uint64_t)y); return 1; }
                int64_t lo = x < y ? x : y, hi = x > y ? x : y;
                if (lo < 0 && hi >= 0x80000000ll) {
                    if (errbuf) snprintf(errbuf, errcap, "comparing %" PRId64 " with %" PRId64 " disagrees on 32-bit registers", x, y);
                    return 0;
                }
                out->kind = META_INT; out->ival = eval_cmp_i(cid, x, y); return 1;
            }
            out->kind = META_INT; out->is_u64 = is_u;
            if (strcmp(op, "+") == 0) { out->ival = (int64_t)((uint64_t)x + (uint64_t)y); return 1; }
            if (strcmp(op, "-") == 0) { out->ival = (int64_t)((uint64_t)x - (uint64_t)y); return 1; }
            if (strcmp(op, "*") == 0) { out->ival = (int64_t)((uint64_t)x * (uint64_t)y); return 1; }
            if (strcmp(op, "/") == 0) {
                if (y == 0) { if (errbuf) snprintf(errbuf, errcap, "division by zero"); return 0; }
                out->ival = is_u ? (int64_t)((uint64_t)x / (uint64_t)y) : (x / y); return 1;
            }
            if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) {
                if (y < 0 || y >= 64) { if (errbuf) snprintf(errbuf, errcap, "invalid shift"); return 0; }
                out->ival = op[0] == '<' ? (int64_t)((uint64_t)x << (unsigned)y) : (is_u ? (int64_t)((uint64_t)x >> (unsigned)y) : (x >> (unsigned)y));
                return 1;
            }
            if (strcmp(op, "&") == 0) { out->ival = x & y; return 1; }
            if (strcmp(op, "|") == 0) { out->ival = x | y; return 1; }
            if (strcmp(op, "^") == 0) { out->ival = x ^ y; return 1; }
            return 0;
        }
        if ((lv.kind == META_INT || lv.kind == META_FLOAT) && (rv.kind == META_INT || rv.kind == META_FLOAT)) {
            double x = lv.kind == META_FLOAT ? lv.fval : (double)lv.ival;
            double y = rv.kind == META_FLOAT ? rv.fval : (double)rv.ival;
            if (cid >= 0) { out->kind = META_INT; out->ival = eval_cmp_f(cid, x, y); return 1; }
            out->kind = META_FLOAT;
            if (strcmp(op, "+") == 0) { out->fval = x + y; return 1; }
            if (strcmp(op, "-") == 0) { out->fval = x - y; return 1; }
            if (strcmp(op, "*") == 0) { out->fval = x * y; return 1; }
            if (strcmp(op, "/") == 0) { if (y == 0.0) { if (errbuf) snprintf(errbuf, errcap, "division by zero"); return 0; } out->fval = x / y; return 1; }
        }
        if (errbuf) snprintf(errbuf, errcap, "non-const bin op %s", op);
        return 0;
    }
    default:
        if (errbuf) snprintf(errbuf, errcap, "non-const expr");
        return 0;
    }
}

int skl2_try_eval_meta(Skl2Arena *a, const Skl2Expr *e, const Skl2Map *env, Skl2MetaVal *out) {
    return skl2_eval_meta(a, e, env, out, NULL, 0u);
}

static char *read_entire_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n + 1u);
    if (buf == NULL) { fclose(f); return NULL; }
    if (n > 0u && fread(buf, 1u, n, f) != n) { free(buf); fclose(f); return NULL; }
    buf[n] = '\0'; fclose(f);
    return buf;
}

static void dir_of_path(const char *path, char *out, size_t cap) {
    const char *slash = strrchr(path, '/');
    if (slash == NULL) { snprintf(out, cap, "."); return; }
    size_t len = (size_t)(slash - path);
    if (len == 0u) len = 1u;
    if (len >= cap) len = cap - 1u;
    memcpy(out, path, len); out[len] = '\0';
}

static int try_resolve_file(const char *cand, char *out, size_t cap) {
    struct stat st;
    if (stat(cand, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    char resolved[SKL2_PATH_CAP];
    snprintf(out, cap, "%s", realpath(cand, resolved) != NULL ? resolved : cand);
    return 1;
}

static int resolve_import_path(const char *path, const char *from_dir, const char **roots, size_t root_count, char *out, size_t cap) {
    char cand[SKL2_PATH_CAP];
    if (from_dir != NULL && path[0] != '/') {
        snprintf(cand, sizeof(cand), "%s/%s", from_dir, path);
        if (try_resolve_file(cand, out, cap)) return 1;
    }
    if (try_resolve_file(path, out, cap)) return 1;
    for (size_t i = 0u; i < root_count; ++i) {
        if (roots[i] == NULL) continue;
        snprintf(cand, sizeof(cand), "%s/%s", roots[i], path);
        if (try_resolve_file(cand, out, cap)) return 1;
    }
    return 0;
}

#define MERGE_MAP(dst, src, T, kind) do { \
    for (size_t _i = 0u; _i < (src)->len; ++_i) { \
        const char *_nm = (src)->order[_i]; \
        T *_obj = (T *)skl2_map_get((src), _nm); \
        if (skl2_map_has((dst), _nm)) skl2_fail(err, "E_DUP_DEF", _obj->file, _obj->line, "duplicate " kind " definition '%s'", _nm); \
        skl2_map_set((dst), _nm, _obj); \
    } \
} while (0)

#define MERGE_VER(dst, src, T, kind) do { \
    for (size_t _i = 0u; _i < (src)->len; ++_i) { \
        const char *_k = (src)->order[_i]; \
        Skl2Map *_sv = (Skl2Map *)skl2_map_get((src), _k), *_dv = get_ver_map(a, (dst), _k); \
        for (size_t _j = 0u; _j < _sv->len; ++_j) { \
            const char *_v = _sv->order[_j]; \
            T *_obj = (T *)skl2_map_get(_sv, _v); \
            if (skl2_map_has(_dv, _v)) skl2_fail(err, "E_DUP_DEF", _obj->file, _obj->line, "duplicate " kind " definition %s@%s", _k, _v); \
            skl2_map_set(_dv, _v, _obj); \
        } \
    } \
} while (0)

#define MERGE_KERN(dst, src, T) do { \
    for (size_t _i = 0u; _i < (src)->len; ++_i) { \
        T *_obj = (T *)(src)->items[_i]; \
        if (skl2_map_has(seen_k, _obj->name)) skl2_fail(err, "E_DUP_DEF", _obj->file, _obj->line, "duplicate kernel definition '%s'", _obj->name); \
        skl2_map_set(seen_k, _obj->name, (void *)1); \
        skl2_vec_push((dst), _obj); \
    } \
} while (0)

static void load_one(Skl2Arena *a, Skl2Err *err, Skl2Unit *merged, Skl2Map *visited, Skl2Map *seen_k,
                     const char *path, const char *from_dir, const char *from_file, int from_line,
                     const char **roots, size_t root_count) {
    char resolved_buf[SKL2_PATH_CAP];
    if (!resolve_import_path(path, from_dir, roots, root_count, resolved_buf, sizeof(resolved_buf)))
        skl2_fail(err, "E_IMPORT", from_file, from_line, "cannot resolve import '%s'", path);
    if (skl2_map_has(visited, resolved_buf)) return;
    const char *resolved = skl2_arena_strdup(a, resolved_buf);
    skl2_map_set(visited, resolved, (void *)1);
    char *src = read_entire_file(resolved);
    if (src == NULL) skl2_fail(err, "E_IMPORT", from_file, from_line, "cannot read file '%s'", resolved);
    Skl2Unit *u = skl2_parse_file(a, err, src, resolved);
    free(src);
    char cur_dir[SKL2_PATH_CAP];
    dir_of_path(resolved, cur_dir, sizeof(cur_dir));
    for (size_t i = 0u; i < u->imports.len; ++i) {
        Skl2Import *imp = (Skl2Import *)u->imports.items[i];
        load_one(a, err, merged, visited, seen_k, imp->path, cur_dir, resolved, imp->line, roots, root_count);
    }
    skl2_vec_push(&merged->files, (void *)resolved);
    for (size_t i = 0u; i < u->uses.len; ++i) skl2_vec_push(&merged->uses, u->uses.items[i]);
    for (size_t i = 0u; i < u->consts.len; ++i) {
        const char *nm = u->consts.order[i];
        Skl2ConstDef *cv = (Skl2ConstDef *)skl2_map_get(&u->consts, nm);
        Skl2ConstDef *ex = (Skl2ConstDef *)skl2_map_get(&merged->consts, nm);
        if (ex != NULL && !skl2_expr_equal(ex->expr, cv->expr))
            skl2_fail(err, "E_DUP_DEF", cv->file, cv->line, "conflicting const definition '%s'", nm);
        skl2_map_set(&merged->consts, nm, cv);
    }
    MERGE_MAP(&merged->codecs, &u->codecs, Skl2KvBlock, "codec");
    MERGE_MAP(&merged->epilogues, &u->epilogues, Skl2KvBlock, "epilogue");
    MERGE_MAP(&merged->concepts, &u->concepts, Skl2KvBlock, "concept");
    MERGE_MAP(&merged->macros, &u->macros, Skl2MacroDef, "macro");
    MERGE_MAP(&merged->templates, &u->templates, Skl2KernelDef, "template");
    MERGE_VER(&merged->primitives, &u->primitives, Skl2PrimDef, "primitive");
    MERGE_VER(&merged->models, &u->models, Skl2ModelDef, "model");
    MERGE_KERN(&merged->instantiations, &u->instantiations, Skl2InstDef);
    MERGE_KERN(&merged->kernels, &u->kernels, Skl2KernelDef);
}

Skl2Unit *skl2_load_unit(Skl2Arena *a, Skl2Err *err, const char **paths, size_t path_count, const char **search_roots, size_t root_count) {
    Skl2Unit *merged = (Skl2Unit *)skl2_arena_alloc(a, sizeof(Skl2Unit));
    Skl2Map visited, seen_k;
    skl2_map_init(&visited); skl2_map_init(&seen_k);
    for (size_t i = 0u; i < path_count; ++i)
        load_one(a, err, merged, &visited, &seen_k, paths[i], NULL, "<cli>", 1, search_roots, root_count);
    skl2_map_free(&visited); skl2_map_free(&seen_k);
    return merged;
}
