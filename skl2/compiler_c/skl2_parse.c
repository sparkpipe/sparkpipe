#include "skl2_common.h"

#include <sys/stat.h>
#include <unistd.h>

typedef struct Skl2Parser
{
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2Tok *toks;
    size_t count;
    size_t idx;
    const char *file;
} Skl2Parser;

static const Skl2Tok *p_cur(Skl2Parser *p)
{
    return &p->toks[p->idx < p->count ? p->idx : p->count - 1u];
}

static int p_is(Skl2Parser *p, Skl2TokKind kind, const char *val)
{
    const Skl2Tok *t = p_cur(p);
    if (t->kind != kind) return 0;
    if (val != NULL && strcmp(t->val, val) != 0) return 0;
    return 1;
}

static const Skl2Tok *p_eat_any(Skl2Parser *p)
{
    const Skl2Tok *t = p_cur(p);
    if (p->idx + 1u < p->count) p->idx++;
    return t;
}

static const Skl2Tok *p_eat(Skl2Parser *p, Skl2TokKind kind, const char *val)
{
    const Skl2Tok *t = p_cur(p);
    if (t->kind != kind)
        skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "unexpected token '%s'", t->val);
    if (val != NULL && strcmp(t->val, val) != 0)
        skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "expected '%s', got '%s'", val, t->val);
    if (p->idx + 1u < p->count) p->idx++;
    return t;
}

static int p_match(Skl2Parser *p, Skl2TokKind kind, const char *val)
{
    if (!p_is(p, kind, val)) return 0;
    if (p->idx + 1u < p->count) p->idx++;
    return 1;
}

static const char *unquote_tok(Skl2Arena *a, const char *s)
{
    size_t n = strlen(s);
    if (n >= 2u && s[0] == '"' && s[n - 1u] == '"')
        return skl2_arena_strndup(a, s + 1u, n - 2u);
    return skl2_arena_strdup(a, s);
}

static void stmt_list_push(Skl2StmtList *list, Skl2Stmt *st)
{
    if (list->len >= list->cap)
    {
        size_t ncap = list->cap > 0u ? list->cap + list->cap : 8u;
        Skl2Stmt **ni = (Skl2Stmt **)realloc(list->items, ncap * sizeof(Skl2Stmt *));
        if (ni == NULL)
        {
            fprintf(stderr, "skl2c: out of memory\n");
            exit(1);
        }
        list->items = ni;
        list->cap = ncap;
    }
    list->items[list->len++] = st;
}

static Skl2Expr *parse_expr(Skl2Parser *p);
static Skl2Expr *parse_bin(Skl2Parser *p, int lvl);
static Skl2StmtList parse_block(Skl2Parser *p);
static Skl2Stmt *parse_stmt(Skl2Parser *p);
static Skl2Stmt *parse_if(Skl2Parser *p);
static Skl2KvBlock *parse_kv_block(Skl2Parser *p);

static int op_in_level(int lvl, const char *op)
{
    switch (lvl)
    {
    case 0: return strcmp(op, "||") == 0;
    case 1: return strcmp(op, "&&") == 0;
    case 2: return strcmp(op, "|") == 0;
    case 3: return strcmp(op, "^") == 0;
    case 4: return strcmp(op, "&") == 0;
    case 5: return strcmp(op, "==") == 0 || strcmp(op, "!=") == 0;
    case 6: return strcmp(op, "<") == 0 || strcmp(op, ">") == 0 || strcmp(op, "<=") == 0 || strcmp(op, ">=") == 0;
    case 7: return strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0;
    case 8: return strcmp(op, "+") == 0 || strcmp(op, "-") == 0;
    case 9: return strcmp(op, "*") == 0 || strcmp(op, "/") == 0;
    default: return 0;
    }
}

static Skl2Expr *new_expr(Skl2Arena *a, Skl2ExprKind kind)
{
    Skl2Expr *e = (Skl2Expr *)skl2_arena_alloc(a, sizeof(Skl2Expr));
    e->kind = kind;
    return e;
}

static int64_t parse_int_literal(const char *s, int base, uint8_t *out_is_u64)
{
    char buf[128];
    size_t n = strlen(s);
    if (n >= sizeof(buf)) n = sizeof(buf) - 1u;
    memcpy(buf, s, n);
    buf[n] = '\0';
    if (n > 0u && buf[n - 1u] == 'u') buf[n - 1u] = '\0';
    uint64_t uv = strtoull(buf, NULL, base);
    if (out_is_u64 != NULL) *out_is_u64 = uv > (uint64_t)INT64_MAX ? 1u : 0u;
    return (int64_t)uv;
}

static double parse_float_literal(const char *s)
{
    char buf[128];
    size_t n = strlen(s);
    if (n >= sizeof(buf)) n = sizeof(buf) - 1u;
    memcpy(buf, s, n);
    buf[n] = '\0';
    if (n > 0u && buf[n - 1u] == 'f') buf[n - 1u] = '\0';
    return strtod(buf, NULL);
}

static Skl2Expr *parse_primary(Skl2Parser *p)
{
    const Skl2Tok *t = p_cur(p);
    if (t->kind == TOK_INT)
    {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_INT);
        e->ival = parse_int_literal(t->val, 10, &e->is_u64);
        return e;
    }
    if (t->kind == TOK_HEX)
    {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_INT);
        e->ival = parse_int_literal(t->val, 16, &e->is_u64);
        return e;
    }
    if (t->kind == TOK_FLOAT)
    {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_FLOAT);
        e->fval = parse_float_literal(t->val);
        return e;
    }
    if (t->kind == TOK_STRING)
    {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_STR);
        e->sval = unquote_tok(p->a, t->val);
        return e;
    }
    if (t->kind == TOK_KW && (strcmp(t->val, "true") == 0 || strcmp(t->val, "false") == 0))
    {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_INT);
        e->ival = strcmp(t->val, "true") == 0 ? 1 : 0;
        return e;
    }
    if (t->kind == TOK_IDENT)
    {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_IDENT);
        e->sval = t->val;
        return e;
    }
    if (p_match(p, TOK_OP1, "("))
    {
        Skl2Expr *e = parse_expr(p);
        p_eat(p, TOK_OP1, ")");
        return e;
    }
    skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "unexpected token in expression: '%s'", t->val);
    return NULL;
}

static Skl2Expr *parse_postfix(Skl2Parser *p)
{
    Skl2Expr *node = parse_primary(p);
    for (;;)
    {
        if (p_match(p, TOK_OP1, "("))
        {
            Skl2Vec args;
            skl2_vec_init(&args);
            if (!p_is(p, TOK_OP1, ")"))
            {
                for (;;)
                {
                    skl2_vec_push(&args, parse_expr(p));
                    if (!p_match(p, TOK_OP1, ",")) break;
                }
            }
            p_eat(p, TOK_OP1, ")");
            if (node->kind != EXPR_IDENT)
            {
                skl2_vec_free(&args);
                skl2_fail(p->err, "E_SYNTAX", p->file, p_cur(p)->line, "call target must be identifier");
            }
            Skl2Expr *call = new_expr(p->a, EXPR_CALL);
            call->sval = node->sval;
            call->arg_count = args.len;
            if (args.len > 0u)
            {
                call->args = (Skl2Expr **)skl2_arena_alloc(p->a, args.len * sizeof(Skl2Expr *));
                memcpy(call->args, args.items, args.len * sizeof(Skl2Expr *));
            }
            skl2_vec_free(&args);
            node = call;
        }
        else if (p_match(p, TOK_OP1, "["))
        {
            Skl2Expr *idx = parse_expr(p);
            p_eat(p, TOK_OP1, "]");
            Skl2Expr *e = new_expr(p->a, EXPR_INDEX);
            e->a = node;
            e->b = idx;
            node = e;
        }
        else if (p_match(p, TOK_OP1, "."))
        {
            const Skl2Tok *fld = p_eat_any(p);
            Skl2Expr *e = new_expr(p->a, EXPR_FIELD);
            e->a = node;
            e->sval = fld->val;
            node = e;
        }
        else
        {
            return node;
        }
    }
}

static Skl2Expr *parse_unary(Skl2Parser *p)
{
    const Skl2Tok *t = p_cur(p);
    if (t->kind == TOK_OP1 && (strcmp(t->val, "-") == 0 || strcmp(t->val, "!") == 0 || strcmp(t->val, "~") == 0))
    {
        p_eat_any(p);
        Skl2Expr *e = new_expr(p->a, EXPR_UN);
        e->op = t->val;
        e->a = parse_unary(p);
        return e;
    }
    return parse_postfix(p);
}

static Skl2Expr *parse_bin(Skl2Parser *p, int lvl)
{
    if (lvl >= 10) return parse_unary(p);
    Skl2Expr *node = parse_bin(p, lvl + 1);
    while ((p_cur(p)->kind == TOK_OP1 || p_cur(p)->kind == TOK_OP2) && op_in_level(lvl, p_cur(p)->val))
    {
        const Skl2Tok *op = p_eat_any(p);
        Skl2Expr *rhs = parse_bin(p, lvl + 1);
        Skl2Expr *bin = new_expr(p->a, EXPR_BIN);
        bin->op = op->val;
        bin->a = node;
        bin->b = rhs;
        node = bin;
    }
    return node;
}

static Skl2Expr *parse_expr(Skl2Parser *p)
{
    Skl2Expr *c = parse_bin(p, 0);
    if (p_match(p, TOK_OP1, "?"))
    {
        Skl2Expr *t = parse_expr(p);
        p_eat(p, TOK_OP1, ":");
        Skl2Expr *f = parse_expr(p);
        Skl2Expr *e = new_expr(p->a, EXPR_TERNARY);
        e->a = c;
        e->b = t;
        e->c = f;
        return e;
    }
    return c;
}

static void parse_versioned_ref(Skl2Parser *p, const char **out_name, const char **out_ver)
{
    Skl2Buf name;
    skl2_buf_init(&name);
    skl2_buf_puts(&name, p_eat_any(p)->val);
    while (p_match(p, TOK_OP1, ".") || p_match(p, TOK_COLON2, NULL))
    {
        skl2_buf_push_u8(&name, '.');
        skl2_buf_puts(&name, p_eat_any(p)->val);
    }
    *out_name = skl2_arena_strdup(p->a, (const char *)name.data);
    skl2_buf_free(&name);
    if (p_match(p, TOK_OP1, "@"))
        *out_ver = p_eat_any(p)->val;
    else
        *out_ver = "latest";
}

static Skl2KvVal *parse_kv_value(Skl2Parser *p)
{
    const Skl2Tok *t = p_cur(p);
    Skl2KvVal *kv = (Skl2KvVal *)skl2_arena_alloc(p->a, sizeof(Skl2KvVal));
    if (t->kind == TOK_STRING)
    {
        p_eat_any(p);
        kv->kind = KV_STR;
        kv->sval = unquote_tok(p->a, t->val);
        return kv;
    }
    if (t->kind == TOK_KW && (strcmp(t->val, "true") == 0 || strcmp(t->val, "false") == 0))
    {
        p_eat_any(p);
        kv->kind = KV_BOOL;
        kv->bval = strcmp(t->val, "true") == 0 ? 1 : 0;
        return kv;
    }
    if (t->kind == TOK_OP1 && strcmp(t->val, "[") == 0)
    {
        p_eat(p, TOK_OP1, "[");
        Skl2Vec items;
        skl2_vec_init(&items);
        if (!p_is(p, TOK_OP1, "]"))
        {
            for (;;)
            {
                skl2_vec_push(&items, parse_kv_value(p));
                if (!p_match(p, TOK_OP1, ",")) break;
            }
        }
        p_eat(p, TOK_OP1, "]");
        kv->kind = KV_LIST;
        kv->count = items.len;
        if (items.len > 0u)
        {
            kv->items = (Skl2KvVal **)skl2_arena_alloc(p->a, items.len * sizeof(Skl2KvVal *));
            memcpy(kv->items, items.items, items.len * sizeof(Skl2KvVal *));
        }
        skl2_vec_free(&items);
        return kv;
    }
    if (t->kind == TOK_OP1 && strcmp(t->val, "{") == 0)
    {
        kv->kind = KV_BLOCK;
        kv->block = parse_kv_block(p);
        return kv;
    }
    if (t->kind == TOK_INT || t->kind == TOK_HEX || t->kind == TOK_FLOAT ||
        (t->kind == TOK_OP1 && strcmp(t->val, "-") == 0))
    {
        Skl2Expr *ex = parse_expr(p);
        Skl2Map empty;
        skl2_map_init(&empty);
        Skl2MetaVal mv;
        char ebuf[256];
        if (!skl2_eval_meta(p->a, ex, &empty, &mv, ebuf, sizeof(ebuf)))
        {
            skl2_map_free(&empty);
            skl2_fail(p->err, "E_CONST", p->file, t->line, "cannot evaluate kv expr: %s", ebuf);
        }
        skl2_map_free(&empty);
        if (mv.kind == META_FLOAT)
        {
            kv->kind = KV_FLOAT;
            kv->fval = mv.fval;
        }
        else
        {
            kv->kind = KV_INT;
            kv->ival = mv.ival;
        }
        return kv;
    }
    if (t->kind == TOK_IDENT || t->kind == TOK_TYPE || t->kind == TOK_KW)
    {
        Skl2Buf nm;
        skl2_buf_init(&nm);
        skl2_buf_puts(&nm, p_eat_any(p)->val);
        while (p_match(p, TOK_OP1, ".") || p_match(p, TOK_COLON2, NULL))
        {
            skl2_buf_push_u8(&nm, '.');
            skl2_buf_puts(&nm, p_eat_any(p)->val);
        }
        const char *name = skl2_arena_strdup(p->a, (const char *)nm.data);
        skl2_buf_free(&nm);
        if (p_match(p, TOK_OP1, "("))
        {
            Skl2Vec args;
            skl2_vec_init(&args);
            if (!p_is(p, TOK_OP1, ")"))
            {
                for (;;)
                {
                    skl2_vec_push(&args, parse_kv_value(p));
                    if (!p_match(p, TOK_OP1, ",")) break;
                }
            }
            p_eat(p, TOK_OP1, ")");
            kv->kind = KV_CALL;
            kv->sval = name;
            kv->count = args.len;
            if (args.len > 0u)
            {
                kv->items = (Skl2KvVal **)skl2_arena_alloc(p->a, args.len * sizeof(Skl2KvVal *));
                memcpy(kv->items, args.items, args.len * sizeof(Skl2KvVal *));
            }
            skl2_vec_free(&args);
            return kv;
        }
        kv->kind = KV_STR;
        kv->sval = name;
        return kv;
    }
    skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "unexpected value token '%s'", t->val);
    return NULL;
}

static Skl2Policy *parse_policy_block(Skl2Parser *p)
{
    p_eat(p, TOK_OP1, "{");
    Skl2Policy *pol = (Skl2Policy *)skl2_arena_alloc(p->a, sizeof(Skl2Policy));
    Skl2Vec rules;
    skl2_vec_init(&rules);
    while (!p_is(p, TOK_OP1, "}"))
    {
        if (p_match(p, TOK_KW, "when"))
        {
            Skl2PolicyRule *r = (Skl2PolicyRule *)skl2_arena_alloc(p->a, sizeof(Skl2PolicyRule));
            r->cond = parse_expr(p);
            p_eat(p, TOK_FATARROW, NULL);
            r->target = p_eat_any(p)->val;
            p_eat(p, TOK_OP1, ";");
            skl2_vec_push(&rules, r);
        }
        else if (p_match(p, TOK_KW, "default"))
        {
            p_eat(p, TOK_FATARROW, NULL);
            pol->default_target = p_eat_any(p)->val;
            p_eat(p, TOK_OP1, ";");
        }
        else
        {
            skl2_vec_free(&rules);
            skl2_fail(p->err, "E_SYNTAX", p->file, p_cur(p)->line, "expected 'when' or 'default' in policy, got '%s'", p_cur(p)->val);
        }
    }
    p_eat(p, TOK_OP1, "}");
    pol->rule_count = rules.len;
    if (rules.len > 0u)
    {
        pol->rules = (Skl2PolicyRule *)skl2_arena_alloc(p->a, rules.len * sizeof(Skl2PolicyRule));
        for (size_t i = 0u; i < rules.len; ++i)
            pol->rules[i] = *(Skl2PolicyRule *)rules.items[i];
    }
    skl2_vec_free(&rules);
    return pol;
}

static Skl2KvBlock *parse_kv_block(Skl2Parser *p)
{
    p_eat(p, TOK_OP1, "{");
    Skl2KvBlock *blk = (Skl2KvBlock *)skl2_arena_alloc(p->a, sizeof(Skl2KvBlock));
    skl2_map_init(&blk->fields);
    Skl2Vec uses_vec;
    Skl2Vec fusions_vec;
    skl2_vec_init(&uses_vec);
    skl2_vec_init(&fusions_vec);
    while (!p_is(p, TOK_OP1, "}"))
    {
        if (p_match(p, TOK_KW, "use"))
        {
            Skl2UseDef *u = (Skl2UseDef *)skl2_arena_alloc(p->a, sizeof(Skl2UseDef));
            parse_versioned_ref(p, &u->ref, &u->version);
            p_eat(p, TOK_OP1, ";");
            skl2_vec_push(&uses_vec, u);
        }
        else if (p_match(p, TOK_KW, "variant"))
        {
            const char *vname = p_eat_any(p)->val;
            Skl2KvBlock *vblk = parse_kv_block(p);
            Skl2KvVal *variants = (Skl2KvVal *)skl2_map_get(&blk->fields, "variants");
            if (variants == NULL)
            {
                variants = (Skl2KvVal *)skl2_arena_alloc(p->a, sizeof(Skl2KvVal));
                variants->kind = KV_BLOCK;
                variants->block = (Skl2KvBlock *)skl2_arena_alloc(p->a, sizeof(Skl2KvBlock));
                skl2_map_init(&variants->block->fields);
                skl2_map_set(&blk->fields, "variants", variants);
            }
            Skl2KvVal *vval = (Skl2KvVal *)skl2_arena_alloc(p->a, sizeof(Skl2KvVal));
            vval->kind = KV_BLOCK;
            vval->block = vblk;
            skl2_map_set(&variants->block->fields, vname, vval);
        }
        else if (p_match(p, TOK_KW, "policy"))
        {
            Skl2KvVal *pv = (Skl2KvVal *)skl2_arena_alloc(p->a, sizeof(Skl2KvVal));
            pv->kind = KV_POLICY;
            pv->policy = parse_policy_block(p);
            skl2_map_set(&blk->fields, "policy", pv);
        }
        else if (p_match(p, TOK_KW, "fuse"))
        {
            p_eat(p, TOK_OP1, "{");
            while (!p_is(p, TOK_OP1, "}"))
            {
                Skl2Vec lhs;
                skl2_vec_init(&lhs);
                skl2_vec_push(&lhs, (void *)p_eat_any(p)->val);
                while (p_match(p, TOK_OP1, "+"))
                    skl2_vec_push(&lhs, (void *)p_eat_any(p)->val);
                p_eat(p, TOK_ARROW, NULL);
                const char *rhs = p_eat_any(p)->val;
                p_eat(p, TOK_OP1, ";");
                Skl2Fusion *fu = (Skl2Fusion *)skl2_arena_alloc(p->a, sizeof(Skl2Fusion));
                fu->lhs_count = lhs.len;
                fu->lhs = (const char **)skl2_arena_alloc(p->a, lhs.len * sizeof(const char *));
                for (size_t i = 0u; i < lhs.len; ++i) fu->lhs[i] = (const char *)lhs.items[i];
                fu->rhs = rhs;
                skl2_vec_free(&lhs);
                skl2_vec_push(&fusions_vec, fu);
            }
            p_eat(p, TOK_OP1, "}");
        }
        else if (p_match(p, TOK_KW, "override"))
        {
            Skl2KvBlock *ov = parse_kv_block(p);
            Skl2KvVal *ovv = (Skl2KvVal *)skl2_map_get(&blk->fields, "overrides");
            if (ovv == NULL)
            {
                ovv = (Skl2KvVal *)skl2_arena_alloc(p->a, sizeof(Skl2KvVal));
                ovv->kind = KV_BLOCK;
                ovv->block = (Skl2KvBlock *)skl2_arena_alloc(p->a, sizeof(Skl2KvBlock));
                skl2_map_init(&ovv->block->fields);
                skl2_map_set(&blk->fields, "overrides", ovv);
            }
            for (size_t i = 0u; i < ov->fields.len; ++i)
            {
                const char *k = ov->fields.order[i];
                skl2_map_set(&ovv->block->fields, k, skl2_map_get(&ov->fields, k));
            }
        }
        else
        {
            const char *k = p_eat_any(p)->val;
            if (p_match(p, TOK_OP1, "="))
            {
                Skl2KvVal *val = parse_kv_value(p);
                p_eat(p, TOK_OP1, ";");
                skl2_map_set(&blk->fields, k, val);
            }
            else if (p_is(p, TOK_OP1, "{"))
            {
                Skl2KvVal *val = (Skl2KvVal *)skl2_arena_alloc(p->a, sizeof(Skl2KvVal));
                val->kind = KV_BLOCK;
                val->block = parse_kv_block(p);
                skl2_map_set(&blk->fields, k, val);
            }
            else
            {
                skl2_fail(p->err, "E_SYNTAX", p->file, p_cur(p)->line, "expected '=' or '{' after '%s'", k);
            }
        }
    }
    p_eat(p, TOK_OP1, "}");
    if (uses_vec.len > 0u)
    {
        Skl2KvVal *uv = (Skl2KvVal *)skl2_arena_alloc(p->a, sizeof(Skl2KvVal));
        uv->kind = KV_USES;
        uv->use_count = uses_vec.len;
        uv->uses = (Skl2UseDef *)skl2_arena_alloc(p->a, uses_vec.len * sizeof(Skl2UseDef));
        for (size_t i = 0u; i < uses_vec.len; ++i) uv->uses[i] = *(Skl2UseDef *)uses_vec.items[i];
        skl2_map_set(&blk->fields, "uses", uv);
    }
    if (fusions_vec.len > 0u)
    {
        Skl2KvVal *fv = (Skl2KvVal *)skl2_arena_alloc(p->a, sizeof(Skl2KvVal));
        fv->kind = KV_FUSIONS;
        fv->fusion_count = fusions_vec.len;
        fv->fusions = (Skl2Fusion *)skl2_arena_alloc(p->a, fusions_vec.len * sizeof(Skl2Fusion));
        for (size_t i = 0u; i < fusions_vec.len; ++i) fv->fusions[i] = *(Skl2Fusion *)fusions_vec.items[i];
        skl2_map_set(&blk->fields, "fusions", fv);
    }
    skl2_vec_free(&uses_vec);
    skl2_vec_free(&fusions_vec);
    return blk;
}

static Skl2Attr parse_attrs(Skl2Parser *p)
{
    Skl2Attr attrs;
    memset(&attrs, 0, sizeof(attrs));
    while (p_match(p, TOK_OP1, "@"))
    {
        const Skl2Tok *at = p_eat_any(p);
        const char *name = at->val;
        int ln = at->line;
        int is_valid = strcmp(name, "concept") == 0 || strcmp(name, "pdl") == 0 ||
                       strcmp(name, "cluster") == 0 || strcmp(name, "export") == 0;
        if (!is_valid)
            skl2_fail(p->err, "E_ATTR", p->file, ln, "unknown attribute @%s (allowed: cluster, concept, export, pdl)", name);
        if (p_match(p, TOK_OP1, "("))
        {
            Skl2Vec args;
            skl2_vec_init(&args);
            if (!p_is(p, TOK_OP1, ")"))
            {
                for (;;)
                {
                    skl2_vec_push(&args, (void *)p_eat_any(p)->val);
                    if (!p_match(p, TOK_OP1, ",")) break;
                }
            }
            p_eat(p, TOK_OP1, ")");
            if (strcmp(name, "pdl") == 0 || strcmp(name, "export") == 0)
            {
                skl2_vec_free(&args);
                skl2_fail(p->err, "E_ATTR", p->file, ln, "attribute @%s takes no arguments", name);
            }
            if (strcmp(name, "cluster") == 0)
            {
                if (args.len != 3u)
                {
                    skl2_vec_free(&args);
                    skl2_fail(p->err, "E_ATTR", p->file, ln, "@cluster expects 3 integer dimensions");
                }
                for (size_t i = 0u; i < 3u; ++i)
                {
                    const char *s = (const char *)args.items[i];
                    if (s[0] == '\0')
                    {
                        skl2_vec_free(&args);
                        skl2_fail(p->err, "E_ATTR", p->file, ln, "@cluster expects 3 integer dimensions");
                    }
                    for (size_t j = 0u; s[j] != '\0'; ++j)
                    {
                        if (!isdigit((unsigned char)s[j]))
                        {
                            skl2_vec_free(&args);
                            skl2_fail(p->err, "E_ATTR", p->file, ln, "@cluster expects 3 integer dimensions");
                        }
                    }
                    attrs.cluster[i] = atoi(s);
                }
                attrs.has_cluster = 1;
            }
            else if (strcmp(name, "concept") == 0)
            {
                if (args.len != 1u)
                {
                    skl2_vec_free(&args);
                    skl2_fail(p->err, "E_ATTR", p->file, ln, "@concept expects 1 argument, got %zu", args.len);
                }
                attrs.concept_name = (const char *)args.items[0];
            }
            skl2_vec_free(&args);
        }
        else
        {
            if (strcmp(name, "cluster") == 0 || strcmp(name, "concept") == 0)
                skl2_fail(p->err, "E_ATTR", p->file, ln, "attribute @%s requires arguments", name);
            if (strcmp(name, "pdl") == 0) attrs.has_pdl = 1;
            if (strcmp(name, "export") == 0) attrs.has_export = 1;
        }
    }
    return attrs;
}

static Skl2StmtList parse_block(Skl2Parser *p)
{
    p_eat(p, TOK_OP1, "{");
    Skl2StmtList stmts;
    memset(&stmts, 0, sizeof(stmts));
    while (!p_is(p, TOK_OP1, "}"))
    {
        stmt_list_push(&stmts, parse_stmt(p));
    }
    p_eat(p, TOK_OP1, "}");
    return stmts;
}

static Skl2Stmt *new_stmt(Skl2Arena *a, Skl2StmtKind kind, int line)
{
    Skl2Stmt *s = (Skl2Stmt *)skl2_arena_alloc(a, sizeof(Skl2Stmt));
    s->kind = kind;
    s->line = line;
    return s;
}

static Skl2Stmt *parse_if(Skl2Parser *p)
{
    const Skl2Tok *t = p_eat(p, TOK_KW, "if");
    int is_ce = p_match(p, TOK_KW, "constexpr");
    p_eat(p, TOK_OP1, "(");
    Skl2Expr *cond = parse_expr(p);
    p_eat(p, TOK_OP1, ")");
    Skl2Stmt *st = new_stmt(p->a, is_ce ? STMT_IF_CONSTEXPR : STMT_IF, t->line);
    st->e1 = cond;
    st->body = parse_block(p);
    if (p_match(p, TOK_KW, "else"))
    {
        if (p_is(p, TOK_KW, "if"))
            stmt_list_push(&st->else_body, parse_if(p));
        else
            st->else_body = parse_block(p);
    }
    return st;
}

static Skl2Stmt *parse_stmt(Skl2Parser *p)
{
    const Skl2Tok *t = p_cur(p);
    int ln = t->line;
    if (p_match(p, TOK_KW, "shared"))
    {
        const char *vtype = p_eat(p, TOK_TYPE, NULL)->val;
        const char *name = p_eat(p, TOK_IDENT, NULL)->val;
        p_eat(p, TOK_OP1, "[");
        Skl2Expr *sz = parse_expr(p);
        p_eat(p, TOK_OP1, "]");
        p_eat(p, TOK_OP1, ";");
        Skl2Stmt *st = new_stmt(p->a, STMT_SHARED, ln);
        st->vtype = vtype;
        st->name = name;
        st->e1 = sz;
        return st;
    }
    if (t->kind == TOK_KW && (strcmp(t->val, "reg") == 0 || strcmp(t->val, "ureg") == 0))
    {
        const char *storage = p_eat(p, TOK_KW, NULL)->val;
        const char *vtype = p_eat(p, TOK_TYPE, NULL)->val;
        const char *name = p_eat(p, TOK_IDENT, NULL)->val;
        if (p_match(p, TOK_OP1, "["))
        {
            Skl2Expr *sz = parse_expr(p);
            p_eat(p, TOK_OP1, "]");
            p_eat(p, TOK_OP1, ";");
            Skl2Stmt *st = new_stmt(p->a, STMT_REG_ARRAY, ln);
            st->storage = storage;
            st->vtype = vtype;
            st->name = name;
            st->e1 = sz;
            return st;
        }
        Skl2Expr *init = p_match(p, TOK_OP1, "=") ? parse_expr(p) : NULL;
        p_eat(p, TOK_OP1, ";");
        Skl2Stmt *st = new_stmt(p->a, STMT_DECL, ln);
        st->storage = storage;
        st->vtype = vtype;
        st->name = name;
        st->e1 = init;
        return st;
    }
    if (p_match(p, TOK_KW, "return"))
    {
        p_eat(p, TOK_OP1, ";");
        return new_stmt(p->a, STMT_RETURN, ln);
    }
    if (p_match(p, TOK_KW, "break"))
    {
        p_eat(p, TOK_OP1, ";");
        return new_stmt(p->a, STMT_BREAK, ln);
    }
    if (p_match(p, TOK_KW, "while"))
    {
        p_eat(p, TOK_OP1, "(");
        Skl2Expr *cond = parse_expr(p);
        p_eat(p, TOK_OP1, ")");
        Skl2Stmt *st = new_stmt(p->a, STMT_WHILE, ln);
        st->e1 = cond;
        st->body = parse_block(p);
        return st;
    }
    if (p_is(p, TOK_KW, "if")) return parse_if(p);
    if (p_match(p, TOK_KW, "unroll"))
    {
        p_eat(p, TOK_OP1, "(");
        const char *var = p_eat(p, TOK_IDENT, NULL)->val;
        p_eat(p, TOK_OP1, "=");
        Skl2Expr *s = parse_expr(p);
        p_eat(p, TOK_DOTDOT, NULL);
        Skl2Expr *e = parse_expr(p);
        p_eat(p, TOK_OP1, ")");
        Skl2Stmt *st = new_stmt(p->a, STMT_UNROLL, ln);
        st->name = var;
        st->e1 = s;
        st->e2 = e;
        st->body = parse_block(p);
        return st;
    }
    if (t->kind == TOK_KW && (strcmp(t->val, "for") == 0 || strcmp(t->val, "pipeline") == 0))
    {
        int is_pipe = p_match(p, TOK_KW, "pipeline");
        p_eat(p, TOK_KW, "for");
        p_eat(p, TOK_OP1, "(");
        const char *storage = "reg";
        if (p_cur(p)->kind == TOK_KW && (strcmp(p_cur(p)->val, "reg") == 0 || strcmp(p_cur(p)->val, "ureg") == 0))
            storage = p_eat(p, TOK_KW, NULL)->val;
        const char *vtype = p_eat(p, TOK_TYPE, NULL)->val;
        const char *var = p_eat(p, TOK_IDENT, NULL)->val;
        p_eat(p, TOK_OP1, "=");
        Skl2Expr *init = parse_expr(p);
        p_eat(p, TOK_OP1, ";");
        Skl2Expr *cond = parse_expr(p);
        p_eat(p, TOK_OP1, ";");
        Skl2Expr *lhs = parse_expr(p);
        const char *op = p_eat_any(p)->val;
        Skl2Expr *rhs = parse_expr(p);
        p_eat(p, TOK_OP1, ")");
        Skl2Stmt *step = new_stmt(p->a, STMT_ASSIGN, ln);
        step->op = op;
        step->e1 = lhs;
        step->e2 = rhs;
        Skl2Stmt *st = new_stmt(p->a, is_pipe ? STMT_PIPELINE_FOR : STMT_FOR, ln);
        st->storage = storage;
        st->vtype = vtype;
        st->name = var;
        st->e1 = init;
        st->e2 = cond;
        st->step = step;
        st->body = parse_block(p);
        return st;
    }
    Skl2Expr *lhs = parse_expr(p);
    const Skl2Tok *nt = p_cur(p);
    if ((nt->kind == TOK_OP1 || nt->kind == TOK_OP2) &&
        (strcmp(nt->val, "=") == 0 || strcmp(nt->val, "+=") == 0 || strcmp(nt->val, "-=") == 0 ||
         strcmp(nt->val, "*=") == 0 || strcmp(nt->val, "&=") == 0 || strcmp(nt->val, "|=") == 0))
    {
        const char *op = p_eat_any(p)->val;
        Skl2Expr *rhs = parse_expr(p);
        p_eat(p, TOK_OP1, ";");
        Skl2Stmt *st = new_stmt(p->a, STMT_ASSIGN, ln);
        st->op = op;
        st->e1 = lhs;
        st->e2 = rhs;
        return st;
    }
    p_eat(p, TOK_OP1, ";");
    Skl2Stmt *st = new_stmt(p->a, STMT_EXPR, ln);
    st->e1 = lhs;
    return st;
}

static Skl2MacroDef *parse_macro(Skl2Parser *p, Skl2Attr attrs)
{
    const Skl2Tok *t = p_eat(p, TOK_KW, "macro");
    const char *name = p_eat(p, TOK_IDENT, NULL)->val;
    p_eat(p, TOK_OP1, "(");
    Skl2Vec params;
    skl2_vec_init(&params);
    if (!p_is(p, TOK_OP1, ")"))
    {
        for (;;)
        {
            skl2_vec_push(&params, (void *)p_eat(p, TOK_IDENT, NULL)->val);
            if (!p_match(p, TOK_OP1, ",")) break;
        }
    }
    p_eat(p, TOK_OP1, ")");
    Skl2MacroDef *m = (Skl2MacroDef *)skl2_arena_alloc(p->a, sizeof(Skl2MacroDef));
    m->name = name;
    m->param_count = params.len;
    if (params.len > 0u)
    {
        m->params = (const char **)skl2_arena_alloc(p->a, params.len * sizeof(const char *));
        for (size_t i = 0u; i < params.len; ++i) m->params[i] = (const char *)params.items[i];
    }
    skl2_vec_free(&params);
    m->body = parse_block(p);
    m->attrs = attrs;
    m->file = p->file;
    m->line = t->line;
    return m;
}

static Skl2InstDef *parse_instantiate(Skl2Parser *p)
{
    const Skl2Tok *t = p_eat(p, TOK_KW, "instantiate");
    const char *tpl = p_eat(p, TOK_IDENT, NULL)->val;
    Skl2Vec targs;
    skl2_vec_init(&targs);
    if (p_match(p, TOK_OP1, "<"))
    {
        if (!p_is(p, TOK_OP1, ">"))
        {
            for (;;)
            {
                skl2_vec_push(&targs, parse_bin(p, 7));
                if (!p_match(p, TOK_OP1, ",")) break;
            }
        }
        p_eat(p, TOK_OP1, ">");
    }
    p_eat(p, TOK_KW, "as");
    const char *alias = p_eat(p, TOK_IDENT, NULL)->val;
    p_eat(p, TOK_OP1, ";");
    Skl2InstDef *inst = (Skl2InstDef *)skl2_arena_alloc(p->a, sizeof(Skl2InstDef));
    inst->tpl_name = tpl;
    inst->arg_count = targs.len;
    if (targs.len > 0u)
    {
        inst->args = (Skl2Expr **)skl2_arena_alloc(p->a, targs.len * sizeof(Skl2Expr *));
        memcpy(inst->args, targs.items, targs.len * sizeof(Skl2Expr *));
    }
    skl2_vec_free(&targs);
    inst->name = alias;
    inst->file = p->file;
    inst->line = t->line;
    return inst;
}

static Skl2KernelDef *parse_kernel(Skl2Parser *p, Skl2Attr attrs, int is_template, int is_private)
{
    const Skl2Tok *t = p_eat(p, TOK_KW, "kernel");
    p_eat(p, TOK_OP1, "[");
    Skl2Expr *blk = parse_expr(p);
    p_eat(p, TOK_OP1, ",");
    Skl2Expr *regs = parse_expr(p);
    p_eat(p, TOK_OP1, "]");
    const char *name = p_eat(p, TOK_IDENT, NULL)->val;
    Skl2Vec tparams;
    skl2_vec_init(&tparams);
    if (is_template)
    {
        p_eat(p, TOK_OP1, "<");
        for (;;)
        {
            skl2_vec_push(&tparams, (void *)p_eat(p, TOK_IDENT, NULL)->val);
            if (!p_match(p, TOK_OP1, ",")) break;
        }
        p_eat(p, TOK_OP1, ">");
    }
    p_eat(p, TOK_OP1, "(");
    Skl2Vec params;
    skl2_vec_init(&params);
    if (!p_is(p, TOK_OP1, ")"))
    {
        for (;;)
        {
            Skl2ParamDef *pd = (Skl2ParamDef *)skl2_arena_alloc(p->a, sizeof(Skl2ParamDef));
            if (p_match(p, TOK_KW, "if"))
            {
                p_eat(p, TOK_OP1, "(");
                pd->cond = parse_expr(p);
                p_eat(p, TOK_OP1, ")");
            }
            if (p_is(p, TOK_IDENT, "blob"))
            {
                p_eat(p, TOK_IDENT, "blob");
                p_eat(p, TOK_OP1, "[");
                pd->blob_bytes = parse_expr(p);
                p_eat(p, TOK_OP1, ",");
                pd->blob_align = parse_expr(p);
                p_eat(p, TOK_OP1, "]");
                pd->name = p_eat(p, TOK_IDENT, NULL)->val;
                pd->type = "blob";
                pd->is_blob = 1;
            }
            else
            {
                int is_global = p_match(p, TOK_KW, "global");
                pd->type = p_eat(p, TOK_TYPE, NULL)->val;
                int is_ptr = p_match(p, TOK_OP1, "*");
                pd->is_ptr = is_ptr || is_global;
                pd->name = p_eat(p, TOK_IDENT, NULL)->val;
            }
            skl2_vec_push(&params, pd);
            if (!p_match(p, TOK_OP1, ",")) break;
        }
    }
    p_eat(p, TOK_OP1, ")");
    Skl2KernelDef *k = (Skl2KernelDef *)skl2_arena_alloc(p->a, sizeof(Skl2KernelDef));
    k->name = name;
    k->tparam_count = tparams.len;
    if (tparams.len > 0u)
    {
        k->tparams = (const char **)skl2_arena_alloc(p->a, tparams.len * sizeof(const char *));
        for (size_t i = 0u; i < tparams.len; ++i) k->tparams[i] = (const char *)tparams.items[i];
    }
    skl2_vec_free(&tparams);
    k->block_expr = blk;
    k->regs_expr = regs;
    k->param_count = params.len;
    if (params.len > 0u)
    {
        k->params = (Skl2ParamDef *)skl2_arena_alloc(p->a, params.len * sizeof(Skl2ParamDef));
        for (size_t i = 0u; i < params.len; ++i) k->params[i] = *(Skl2ParamDef *)params.items[i];
    }
    skl2_vec_free(&params);
    k->body = parse_block(p);
    k->attrs = attrs;
    k->is_template = is_template;
    k->is_private = is_private;
    k->file = p->file;
    k->line = t->line;
    return k;
}

static Skl2Unit *new_unit(Skl2Arena *a)
{
    Skl2Unit *u = (Skl2Unit *)skl2_arena_alloc(a, sizeof(Skl2Unit));
    skl2_vec_init(&u->files);
    skl2_vec_init(&u->imports);
    skl2_vec_init(&u->uses);
    skl2_map_init(&u->consts);
    skl2_map_init(&u->codecs);
    skl2_map_init(&u->epilogues);
    skl2_map_init(&u->concepts);
    skl2_map_init(&u->primitives);
    skl2_map_init(&u->macros);
    skl2_map_init(&u->templates);
    skl2_vec_init(&u->instantiations);
    skl2_vec_init(&u->kernels);
    skl2_map_init(&u->models);
    return u;
}

Skl2Unit *skl2_parse_file(Skl2Arena *a, Skl2Err *err, const char *src, const char *file)
{
    size_t tok_count = 0u;
    Skl2Tok *toks = skl2_tokenize(a, err, src, file, &tok_count);
    Skl2Parser p;
    p.a = a;
    p.err = err;
    p.toks = toks;
    p.count = tok_count;
    p.idx = 0u;
    p.file = file;
    Skl2Unit *u = new_unit(a);
    Skl2Map seen_k;
    skl2_map_init(&seen_k);
    while (p_cur(&p)->kind != TOK_EOF)
    {
        Skl2Attr attrs = parse_attrs(&p);
        const Skl2Tok *t = p_cur(&p);
        if (t->kind != TOK_KW)
        {
            skl2_map_free(&seen_k);
            skl2_fail(err, "E_SYNTAX", file, t->line, "unexpected top-level token '%s'", t->val);
        }
        const char *kw = t->val;
        if (strcmp(kw, "import") == 0)
        {
            p_eat(&p, TOK_KW, "import");
            const char *path = unquote_tok(a, p_eat(&p, TOK_STRING, NULL)->val);
            p_eat(&p, TOK_OP1, ";");
            Skl2Import *imp = (Skl2Import *)skl2_arena_alloc(a, sizeof(Skl2Import));
            imp->path = path;
            imp->line = t->line;
            skl2_vec_push(&u->imports, imp);
        }
        else if (strcmp(kw, "use") == 0)
        {
            p_eat(&p, TOK_KW, "use");
            Skl2UseDef *ud = (Skl2UseDef *)skl2_arena_alloc(a, sizeof(Skl2UseDef));
            parse_versioned_ref(&p, &ud->ref, &ud->version);
            p_eat(&p, TOK_OP1, ";");
            ud->file = file;
            ud->line = t->line;
            skl2_vec_push(&u->uses, ud);
        }
        else if (strcmp(kw, "const") == 0)
        {
            p_eat(&p, TOK_KW, "const");
            const char *name = p_eat(&p, TOK_IDENT, NULL)->val;
            if (skl2_map_has(&u->consts, name))
            {
                skl2_map_free(&seen_k);
                skl2_fail(err, "E_DUP_DEF", file, t->line, "duplicate const definition '%s'", name);
            }
            p_eat(&p, TOK_OP1, "=");
            Skl2ConstDef *cd = (Skl2ConstDef *)skl2_arena_alloc(a, sizeof(Skl2ConstDef));
            cd->name = name;
            cd->expr = parse_expr(&p);
            cd->file = file;
            cd->line = t->line;
            p_eat(&p, TOK_OP1, ";");
            skl2_map_set(&u->consts, name, cd);
        }
        else if (strcmp(kw, "codec") == 0 || strcmp(kw, "epilogue") == 0 || strcmp(kw, "concept") == 0)
        {
            p_eat(&p, TOK_KW, kw);
            const char *name = p_eat_any(&p)->val;
            Skl2Map *dst = strcmp(kw, "codec") == 0 ? &u->codecs : (strcmp(kw, "epilogue") == 0 ? &u->epilogues : &u->concepts);
            if (skl2_map_has(dst, name))
            {
                skl2_map_free(&seen_k);
                skl2_fail(err, "E_DUP_DEF", file, t->line, "duplicate %s definition '%s'", kw, name);
            }
            Skl2KvBlock *blk = parse_kv_block(&p);
            blk->file = file;
            blk->line = t->line;
            skl2_map_set(dst, name, blk);
        }
        else if (strcmp(kw, "primitive") == 0)
        {
            p_eat(&p, TOK_KW, "primitive");
            const char *pname = NULL, *pver = NULL;
            parse_versioned_ref(&p, &pname, &pver);
            if (strcmp(pver, "latest") == 0) pver = "v1";
            Skl2Map *vers = (Skl2Map *)skl2_map_get(&u->primitives, pname);
            if (vers == NULL)
            {
                vers = (Skl2Map *)skl2_arena_alloc(a, sizeof(Skl2Map));
                skl2_map_init(vers);
                skl2_map_set(&u->primitives, pname, vers);
            }
            if (skl2_map_has(vers, pver))
            {
                skl2_map_free(&seen_k);
                skl2_fail(err, "E_DUP_DEF", file, t->line, "duplicate primitive definition %s@%s", pname, pver);
            }
            Skl2KvBlock *blk = parse_kv_block(&p);
            blk->file = file;
            blk->line = t->line;
            Skl2PrimDef *pd = (Skl2PrimDef *)skl2_arena_alloc(a, sizeof(Skl2PrimDef));
            pd->name = pname;
            pd->version = pver;
            pd->spec = blk;
            pd->file = file;
            pd->line = t->line;
            skl2_map_set(vers, pver, pd);
        }
        else if (strcmp(kw, "model") == 0)
        {
            p_eat(&p, TOK_KW, "model");
            const char *mname = NULL, *mver = NULL;
            parse_versioned_ref(&p, &mname, &mver);
            if (strcmp(mver, "latest") == 0) mver = "v1";
            Skl2Map *vers = (Skl2Map *)skl2_map_get(&u->models, mname);
            if (vers == NULL)
            {
                vers = (Skl2Map *)skl2_arena_alloc(a, sizeof(Skl2Map));
                skl2_map_init(vers);
                skl2_map_set(&u->models, mname, vers);
            }
            if (skl2_map_has(vers, mver))
            {
                skl2_map_free(&seen_k);
                skl2_fail(err, "E_DUP_DEF", file, t->line, "duplicate model definition %s@%s", mname, mver);
            }
            const char *parent = NULL, *parent_ver = "latest";
            if (p_match(&p, TOK_KW, "extends"))
                parse_versioned_ref(&p, &parent, &parent_ver);
            Skl2KvBlock *blk = parse_kv_block(&p);
            blk->file = file;
            blk->line = t->line;
            Skl2ModelDef *md = (Skl2ModelDef *)skl2_arena_alloc(a, sizeof(Skl2ModelDef));
            md->name = mname;
            md->version = mver;
            md->extends = parent;
            md->extends_version = parent_ver;
            md->spec = blk;
            md->file = file;
            md->line = t->line;
            skl2_map_set(vers, mver, md);
        }
        else if (strcmp(kw, "macro") == 0)
        {
            Skl2MacroDef *m = parse_macro(&p, attrs);
            if (skl2_map_has(&u->macros, m->name))
            {
                skl2_map_free(&seen_k);
                skl2_fail(err, "E_DUP_DEF", file, m->line, "duplicate macro definition '%s'", m->name);
            }
            skl2_map_set(&u->macros, m->name, m);
        }
        else if (strcmp(kw, "template") == 0)
        {
            p_eat(&p, TOK_KW, "template");
            Skl2KernelDef *k = parse_kernel(&p, attrs, 1, 0);
            if (skl2_map_has(&u->templates, k->name))
            {
                skl2_map_free(&seen_k);
                skl2_fail(err, "E_DUP_DEF", file, k->line, "duplicate template definition '%s'", k->name);
            }
            skl2_map_set(&u->templates, k->name, k);
        }
        else if (strcmp(kw, "instantiate") == 0)
        {
            Skl2InstDef *inst = parse_instantiate(&p);
            if (skl2_map_has(&seen_k, inst->name))
            {
                skl2_map_free(&seen_k);
                skl2_fail(err, "E_DUP_DEF", file, inst->line, "duplicate kernel definition '%s'", inst->name);
            }
            skl2_map_set(&seen_k, inst->name, (void *)1);
            skl2_vec_push(&u->instantiations, inst);
        }
        else if (strcmp(kw, "kernel") == 0 || strcmp(kw, "private") == 0)
        {
            int is_priv = p_match(&p, TOK_KW, "private");
            Skl2KernelDef *k = parse_kernel(&p, attrs, 0, is_priv);
            if (skl2_map_has(&seen_k, k->name))
            {
                skl2_map_free(&seen_k);
                skl2_fail(err, "E_DUP_DEF", file, k->line, "duplicate kernel definition '%s'", k->name);
            }
            skl2_map_set(&seen_k, k->name, (void *)1);
            skl2_vec_push(&u->kernels, k);
        }
        else
        {
            skl2_map_free(&seen_k);
            skl2_fail(err, "E_SYNTAX", file, t->line, "unexpected top-level token '%s'", kw);
        }
    }
    skl2_map_free(&seen_k);
    return u;
}

int skl2_expr_equal(const Skl2Expr *a, const Skl2Expr *b)
{
    if (a == b) return 1;
    if (a == NULL || b == NULL) return 0;
    if (a->kind != b->kind) return 0;
    switch (a->kind)
    {
    case EXPR_INT: return a->ival == b->ival;
    case EXPR_FLOAT: return a->fval == b->fval;
    case EXPR_STR:
    case EXPR_IDENT: return strcmp(a->sval, b->sval) == 0;
    case EXPR_UN: return strcmp(a->op, b->op) == 0 && skl2_expr_equal(a->a, b->a);
    case EXPR_BIN: return strcmp(a->op, b->op) == 0 && skl2_expr_equal(a->a, b->a) && skl2_expr_equal(a->b, b->b);
    case EXPR_TERNARY: return skl2_expr_equal(a->a, b->a) && skl2_expr_equal(a->b, b->b) && skl2_expr_equal(a->c, b->c);
    case EXPR_INDEX: return skl2_expr_equal(a->a, b->a) && skl2_expr_equal(a->b, b->b);
    case EXPR_FIELD: return strcmp(a->sval, b->sval) == 0 && skl2_expr_equal(a->a, b->a);
    case EXPR_CALL:
        if (strcmp(a->sval, b->sval) != 0 || a->arg_count != b->arg_count) return 0;
        for (size_t i = 0u; i < a->arg_count; ++i)
        {
            if (!skl2_expr_equal(a->args[i], b->args[i])) return 0;
        }
        return 1;
    }
    return 0;
}

static int meta_truthy(const Skl2MetaVal *v)
{
    if (v->kind == META_INT) return v->ival != 0;
    if (v->kind == META_FLOAT) return v->fval != 0.0;
    if (v->kind == META_STR) return v->sval != NULL && v->sval[0] != '\0';
    return v->kind == META_DICT;
}

int skl2_eval_meta(Skl2Arena *a, const Skl2Expr *e, const Skl2Map *env, Skl2MetaVal *out, char *errbuf, size_t errcap)
{
    memset(out, 0, sizeof(*out));
    if (e == NULL)
    {
        if (errbuf != NULL) snprintf(errbuf, errcap, "null expr");
        return 0;
    }
    if (e->kind == EXPR_INT)
    {
        out->kind = META_INT;
        out->ival = e->ival;
        out->is_u64 = e->is_u64;
        return 1;
    }
    if (e->kind == EXPR_FLOAT)
    {
        out->kind = META_FLOAT;
        out->fval = e->fval;
        return 1;
    }
    if (e->kind == EXPR_STR)
    {
        out->kind = META_STR;
        out->sval = e->sval;
        return 1;
    }
    if (e->kind == EXPR_IDENT)
    {
        Skl2MetaVal *v = env != NULL ? (Skl2MetaVal *)skl2_map_get(env, e->sval) : NULL;
        if (v != NULL && v->kind != META_NONE)
        {
            *out = *v;
            return 1;
        }
        if (errbuf != NULL) snprintf(errbuf, errcap, "not const: %s", e->sval);
        return 0;
    }
    if (e->kind == EXPR_FIELD)
    {
        Skl2MetaVal base;
        if (!skl2_eval_meta(a, e->a, env, &base, errbuf, errcap)) return 0;
        if (base.kind == META_DICT && base.dict != NULL)
        {
            Skl2MetaVal *fv = (Skl2MetaVal *)skl2_map_get(base.dict, e->sval);
            if (fv != NULL && fv->kind != META_NONE)
            {
                *out = *fv;
                return 1;
            }
        }
        if (errbuf != NULL) snprintf(errbuf, errcap, "missing field %s", e->sval);
        return 0;
    }
    if (e->kind == EXPR_UN)
    {
        Skl2MetaVal v;
        if (!skl2_eval_meta(a, e->a, env, &v, errbuf, errcap)) return 0;
        if (strcmp(e->op, "-") == 0)
        {
            if (v.kind == META_FLOAT) { out->kind = META_FLOAT; out->fval = -v.fval; return 1; }
            if (v.kind == META_INT) { out->kind = META_INT; out->ival = -v.ival; return 1; }
        }
        else if (strcmp(e->op, "~") == 0)
        {
            if (v.kind == META_INT) { out->kind = META_INT; out->ival = ~v.ival; return 1; }
            if (v.kind == META_FLOAT) { out->kind = META_INT; out->ival = ~(int64_t)v.fval; return 1; }
        }
        else if (strcmp(e->op, "!") == 0)
        {
            out->kind = META_INT;
            out->ival = meta_truthy(&v) ? 0 : 1;
            return 1;
        }
        if (errbuf != NULL) snprintf(errbuf, errcap, "bad unary op %s", e->op);
        return 0;
    }
    if (e->kind == EXPR_TERNARY)
    {
        Skl2MetaVal cv;
        if (!skl2_eval_meta(a, e->a, env, &cv, errbuf, errcap)) return 0;
        return skl2_eval_meta(a, meta_truthy(&cv) ? e->b : e->c, env, out, errbuf, errcap);
    }
    if (e->kind == EXPR_BIN)
    {
        Skl2MetaVal lv, rv;
        if (!skl2_eval_meta(a, e->a, env, &lv, errbuf, errcap)) return 0;
        if (!skl2_eval_meta(a, e->b, env, &rv, errbuf, errcap)) return 0;
        const char *op = e->op;
        if (strcmp(op, "&&") == 0) { out->kind = META_INT; out->ival = (meta_truthy(&lv) && meta_truthy(&rv)) ? 1 : 0; return 1; }
        if (strcmp(op, "||") == 0) { out->kind = META_INT; out->ival = (meta_truthy(&lv) || meta_truthy(&rv)) ? 1 : 0; return 1; }
        if (lv.kind == META_STR && rv.kind == META_STR)
        {
            if (strcmp(op, "==") == 0) { out->kind = META_INT; out->ival = strcmp(lv.sval, rv.sval) == 0 ? 1 : 0; return 1; }
            if (strcmp(op, "!=") == 0) { out->kind = META_INT; out->ival = strcmp(lv.sval, rv.sval) != 0 ? 1 : 0; return 1; }
            if (errbuf != NULL) snprintf(errbuf, errcap, "bad string op %s", op);
            return 0;
        }
        if (lv.kind == META_INT && rv.kind == META_INT)
        {
            int64_t x = lv.ival, y = rv.ival;
            if (strcmp(op, "==") == 0 || strcmp(op, "!=") == 0 || strcmp(op, "<") == 0 ||
                strcmp(op, "<=") == 0 || strcmp(op, ">") == 0 || strcmp(op, ">=") == 0)
            {
                int64_t lo = x < y ? x : y;
                int64_t hi = x > y ? x : y;
                if (lo < 0 && hi >= 0x80000000ll)
                {
                    if (errbuf != NULL) snprintf(errbuf, errcap, "comparing %" PRId64 " with %" PRId64 " disagrees on 32-bit registers", x, y);
                    return 0;
                }
                out->kind = META_INT;
                if (strcmp(op, "==") == 0) out->ival = x == y;
                else if (strcmp(op, "!=") == 0) out->ival = x != y;
                else if (strcmp(op, "<") == 0) out->ival = x < y;
                else if (strcmp(op, "<=") == 0) out->ival = x <= y;
                else if (strcmp(op, ">") == 0) out->ival = x > y;
                else out->ival = x >= y;
                return 1;
            }
            out->kind = META_INT;
            if (strcmp(op, "+") == 0) { out->ival = x + y; return 1; }
            if (strcmp(op, "-") == 0) { out->ival = x - y; return 1; }
            if (strcmp(op, "*") == 0) { out->ival = x * y; return 1; }
            if (strcmp(op, "/") == 0)
            {
                if (y == 0) { if (errbuf != NULL) snprintf(errbuf, errcap, "division by zero"); return 0; }
                out->ival = x / y;
                return 1;
            }
            if (strcmp(op, "<<") == 0)
            {
                if (y < 0 || y >= 64) { if (errbuf != NULL) snprintf(errbuf, errcap, "invalid shift"); return 0; }
                out->ival = (int64_t)((uint64_t)x << (unsigned)y);
                return 1;
            }
            if (strcmp(op, ">>") == 0)
            {
                if (y < 0 || y >= 64) { if (errbuf != NULL) snprintf(errbuf, errcap, "invalid shift"); return 0; }
                out->ival = x >> (unsigned)y;
                return 1;
            }
            if (strcmp(op, "&") == 0) { out->ival = x & y; return 1; }
            if (strcmp(op, "|") == 0) { out->ival = x | y; return 1; }
            if (strcmp(op, "^") == 0) { out->ival = x ^ y; return 1; }
            return 0;
        }
        if ((lv.kind == META_INT || lv.kind == META_FLOAT) && (rv.kind == META_INT || rv.kind == META_FLOAT))
        {
            double x = lv.kind == META_FLOAT ? lv.fval : (double)lv.ival;
            double y = rv.kind == META_FLOAT ? rv.fval : (double)rv.ival;
            if (strcmp(op, "+") == 0) { out->kind = META_FLOAT; out->fval = x + y; return 1; }
            if (strcmp(op, "-") == 0) { out->kind = META_FLOAT; out->fval = x - y; return 1; }
            if (strcmp(op, "*") == 0) { out->kind = META_FLOAT; out->fval = x * y; return 1; }
            if (strcmp(op, "/") == 0)
            {
                if (y == 0.0) { if (errbuf != NULL) snprintf(errbuf, errcap, "division by zero"); return 0; }
                out->kind = META_FLOAT;
                out->fval = x / y;
                return 1;
            }
            out->kind = META_INT;
            if (strcmp(op, "==") == 0) { out->ival = x == y; return 1; }
            if (strcmp(op, "!=") == 0) { out->ival = x != y; return 1; }
            if (strcmp(op, "<") == 0) { out->ival = x < y; return 1; }
            if (strcmp(op, "<=") == 0) { out->ival = x <= y; return 1; }
            if (strcmp(op, ">") == 0) { out->ival = x > y; return 1; }
            if (strcmp(op, ">=") == 0) { out->ival = x >= y; return 1; }
        }
        if (errbuf != NULL) snprintf(errbuf, errcap, "non-const bin op %s", op);
        return 0;
    }
    if (errbuf != NULL) snprintf(errbuf, errcap, "non-const expr");
    return 0;
}

int skl2_try_eval_meta(Skl2Arena *a, const Skl2Expr *e, const Skl2Map *env, Skl2MetaVal *out)
{
    return skl2_eval_meta(a, e, env, out, NULL, 0u);
}

static int is_regular_file(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    return S_ISREG(st.st_mode);
}

static char *read_entire_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n + 1u);
    if (buf == NULL) { fclose(f); return NULL; }
    if (n > 0u && fread(buf, 1u, n, f) != n)
    {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[n] = '\0';
    fclose(f);
    if (out_len != NULL) *out_len = n;
    return buf;
}

static void dir_of_path(const char *path, char *out, size_t cap)
{
    const char *slash = strrchr(path, '/');
    if (slash == NULL)
    {
        snprintf(out, cap, ".");
        return;
    }
    size_t len = (size_t)(slash - path);
    if (len == 0u) len = 1u;
    if (len >= cap) len = cap - 1u;
    memcpy(out, path, len);
    out[len] = '\0';
}

static int resolve_import_path(const char *path, const char *from_dir, const char **roots, size_t root_count, char *out, size_t cap)
{
    char cand[SKL2_PATH_CAP];
    char resolved[SKL2_PATH_CAP];
    if (from_dir != NULL && path[0] != '/')
    {
        snprintf(cand, sizeof(cand), "%s/%s", from_dir, path);
        if (is_regular_file(cand))
        {
            if (realpath(cand, resolved) != NULL)
            {
                snprintf(out, cap, "%s", resolved);
                return 1;
            }
            snprintf(out, cap, "%s", cand);
            return 1;
        }
    }
    if (is_regular_file(path))
    {
        if (realpath(path, resolved) != NULL)
        {
            snprintf(out, cap, "%s", resolved);
            return 1;
        }
        snprintf(out, cap, "%s", path);
        return 1;
    }
    for (size_t i = 0u; i < root_count; ++i)
    {
        if (roots[i] == NULL) continue;
        snprintf(cand, sizeof(cand), "%s/%s", roots[i], path);
        if (is_regular_file(cand))
        {
            if (realpath(cand, resolved) != NULL)
            {
                snprintf(out, cap, "%s", resolved);
                return 1;
            }
            snprintf(out, cap, "%s", cand);
            return 1;
        }
    }
    return 0;
}

static void load_one(Skl2Arena *a, Skl2Err *err, Skl2Unit *merged, Skl2Map *visited, Skl2Map *seen_k,
                     const char *path, const char *from_dir, const char *from_file, int from_line,
                     const char **roots, size_t root_count)
{
    char resolved_buf[SKL2_PATH_CAP];
    if (!resolve_import_path(path, from_dir, roots, root_count, resolved_buf, sizeof(resolved_buf)))
        skl2_fail(err, "E_IMPORT", from_file, from_line, "cannot resolve import '%s'", path);
    if (skl2_map_has(visited, resolved_buf)) return;
    const char *resolved = skl2_arena_strdup(a, resolved_buf);
    skl2_map_set(visited, resolved, (void *)1);
    char *src = read_entire_file(resolved, NULL);
    if (src == NULL)
        skl2_fail(err, "E_IMPORT", from_file, from_line, "cannot read file '%s'", resolved);
    Skl2Unit *u = skl2_parse_file(a, err, src, resolved);
    free(src);
    char cur_dir[SKL2_PATH_CAP];
    dir_of_path(resolved, cur_dir, sizeof(cur_dir));
    for (size_t i = 0u; i < u->imports.len; ++i)
    {
        Skl2Import *imp = (Skl2Import *)u->imports.items[i];
        load_one(a, err, merged, visited, seen_k, imp->path, cur_dir, resolved, imp->line, roots, root_count);
    }
    skl2_vec_push(&merged->files, (void *)resolved);
    for (size_t i = 0u; i < u->uses.len; ++i)
        skl2_vec_push(&merged->uses, u->uses.items[i]);
    for (size_t i = 0u; i < u->consts.len; ++i)
    {
        const char *nm = u->consts.order[i];
        Skl2ConstDef *cv = (Skl2ConstDef *)skl2_map_get(&u->consts, nm);
        Skl2ConstDef *ex = (Skl2ConstDef *)skl2_map_get(&merged->consts, nm);
        if (ex != NULL && !skl2_expr_equal(ex->expr, cv->expr))
            skl2_fail(err, "E_DUP_DEF", cv->file, cv->line, "conflicting const definition '%s'", nm);
        skl2_map_set(&merged->consts, nm, cv);
    }
    for (size_t i = 0u; i < u->codecs.len; ++i)
    {
        const char *nm = u->codecs.order[i];
        Skl2KvBlock *obj = (Skl2KvBlock *)skl2_map_get(&u->codecs, nm);
        if (skl2_map_has(&merged->codecs, nm))
            skl2_fail(err, "E_DUP_DEF", obj->file, obj->line, "duplicate codec definition '%s'", nm);
        skl2_map_set(&merged->codecs, nm, obj);
    }
    for (size_t i = 0u; i < u->epilogues.len; ++i)
    {
        const char *nm = u->epilogues.order[i];
        Skl2KvBlock *obj = (Skl2KvBlock *)skl2_map_get(&u->epilogues, nm);
        if (skl2_map_has(&merged->epilogues, nm))
            skl2_fail(err, "E_DUP_DEF", obj->file, obj->line, "duplicate epilogue definition '%s'", nm);
        skl2_map_set(&merged->epilogues, nm, obj);
    }
    for (size_t i = 0u; i < u->concepts.len; ++i)
    {
        const char *nm = u->concepts.order[i];
        Skl2KvBlock *obj = (Skl2KvBlock *)skl2_map_get(&u->concepts, nm);
        if (skl2_map_has(&merged->concepts, nm))
            skl2_fail(err, "E_DUP_DEF", obj->file, obj->line, "duplicate concept definition '%s'", nm);
        skl2_map_set(&merged->concepts, nm, obj);
    }
    for (size_t i = 0u; i < u->macros.len; ++i)
    {
        const char *nm = u->macros.order[i];
        Skl2MacroDef *obj = (Skl2MacroDef *)skl2_map_get(&u->macros, nm);
        if (skl2_map_has(&merged->macros, nm))
            skl2_fail(err, "E_DUP_DEF", obj->file, obj->line, "duplicate macro definition '%s'", nm);
        skl2_map_set(&merged->macros, nm, obj);
    }
    for (size_t i = 0u; i < u->templates.len; ++i)
    {
        const char *nm = u->templates.order[i];
        Skl2KernelDef *obj = (Skl2KernelDef *)skl2_map_get(&u->templates, nm);
        if (skl2_map_has(&merged->templates, nm))
            skl2_fail(err, "E_DUP_DEF", obj->file, obj->line, "duplicate template definition '%s'", nm);
        skl2_map_set(&merged->templates, nm, obj);
    }
    for (size_t i = 0u; i < u->primitives.len; ++i)
    {
        const char *k = u->primitives.order[i];
        Skl2Map *src_vers = (Skl2Map *)skl2_map_get(&u->primitives, k);
        Skl2Map *dst_vers = (Skl2Map *)skl2_map_get(&merged->primitives, k);
        if (dst_vers == NULL)
        {
            dst_vers = (Skl2Map *)skl2_arena_alloc(a, sizeof(Skl2Map));
            skl2_map_init(dst_vers);
            skl2_map_set(&merged->primitives, k, dst_vers);
        }
        for (size_t j = 0u; j < src_vers->len; ++j)
        {
            const char *ver = src_vers->order[j];
            Skl2PrimDef *obj = (Skl2PrimDef *)skl2_map_get(src_vers, ver);
            if (skl2_map_has(dst_vers, ver))
                skl2_fail(err, "E_DUP_DEF", obj->file, obj->line, "duplicate primitive definition %s@%s", k, ver);
            skl2_map_set(dst_vers, ver, obj);
        }
    }
    for (size_t i = 0u; i < u->models.len; ++i)
    {
        const char *k = u->models.order[i];
        Skl2Map *src_vers = (Skl2Map *)skl2_map_get(&u->models, k);
        Skl2Map *dst_vers = (Skl2Map *)skl2_map_get(&merged->models, k);
        if (dst_vers == NULL)
        {
            dst_vers = (Skl2Map *)skl2_arena_alloc(a, sizeof(Skl2Map));
            skl2_map_init(dst_vers);
            skl2_map_set(&merged->models, k, dst_vers);
        }
        for (size_t j = 0u; j < src_vers->len; ++j)
        {
            const char *ver = src_vers->order[j];
            Skl2ModelDef *obj = (Skl2ModelDef *)skl2_map_get(src_vers, ver);
            if (skl2_map_has(dst_vers, ver))
                skl2_fail(err, "E_DUP_DEF", obj->file, obj->line, "duplicate model definition %s@%s", k, ver);
            skl2_map_set(dst_vers, ver, obj);
        }
    }
    for (size_t i = 0u; i < u->instantiations.len; ++i)
    {
        Skl2InstDef *inst = (Skl2InstDef *)u->instantiations.items[i];
        if (skl2_map_has(seen_k, inst->name))
            skl2_fail(err, "E_DUP_DEF", inst->file, inst->line, "duplicate kernel definition '%s'", inst->name);
        skl2_map_set(seen_k, inst->name, (void *)1);
        skl2_vec_push(&merged->instantiations, inst);
    }
    for (size_t i = 0u; i < u->kernels.len; ++i)
    {
        Skl2KernelDef *k = (Skl2KernelDef *)u->kernels.items[i];
        if (skl2_map_has(seen_k, k->name))
            skl2_fail(err, "E_DUP_DEF", k->file, k->line, "duplicate kernel definition '%s'", k->name);
        skl2_map_set(seen_k, k->name, (void *)1);
        skl2_vec_push(&merged->kernels, k);
    }
}

Skl2Unit *skl2_load_unit(Skl2Arena *a, Skl2Err *err, const char **paths, size_t path_count, const char **search_roots, size_t root_count)
{
    Skl2Unit *merged = new_unit(a);
    Skl2Map visited, seen_k;
    skl2_map_init(&visited);
    skl2_map_init(&seen_k);
    for (size_t i = 0u; i < path_count; ++i)
    {
        load_one(a, err, merged, &visited, &seen_k, paths[i], NULL, "<cli>", 1, search_roots, root_count);
    }
    skl2_map_free(&visited);
    skl2_map_free(&seen_k);
    return merged;
}
