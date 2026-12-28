#include "skl2_parse_priv.h"
#include <sys/stat.h>
#include <unistd.h>

static Skl2Stmt *parse_stmt(Skl2Parser *p);
static Skl2Stmt *parse_if(Skl2Parser *p);

void skl2_p_enter(Skl2Parser *p, int32_t ln) {
    if (++p->depth > SKL2_MAX_AST_DEPTH) {
        skl2_fail(p->err, "E_COMPLEXITY", p->file, ln, "AST nesting exceeds 128 levels");
    }
}

void skl2_p_leave(Skl2Parser *p) {
    p->depth--;
}

static Skl2StmtList parse_block(Skl2Parser *p) {
    const Skl2Tok *bt = skl2_p_eat(p, TOK_OP1, "{");
    skl2_p_enter(p, bt->line);
    Skl2StmtList stmts;
    memset(&stmts, 0, sizeof(stmts));
    while (!skl2_p_is(p, TOK_OP1, "}")) {
        skl2_stmt_list_push(&stmts, parse_stmt(p));
    }
    skl2_p_eat(p, TOK_OP1, "}");
    skl2_p_leave(p);
    return stmts;
}

static void parse_cluster_attr(Skl2Parser *p, int32_t ln, Skl2Vec *args, Skl2Attr *attrs) {
    int32_t ok = args->len == 3u;
    for (size_t i = 0u; ok && i < 3u; ++i) {
        const char *s = (const char *)args->items[i];
        char *end = NULL;
        int32_t has_d = s[0] != '\0' && isdigit((uint8_t)s[0]);
        uint64_t cv = has_d ? strtoul(s, &end, 10) : 0ul;
        if (end == NULL || *end != '\0' || cv == 0ul || cv > 16ul) {
            ok = 0;
        } else {
            attrs->cluster[i] = (int32_t)cv;
        }
    }
    if (!ok) {
        skl2_vec_free(args);
        skl2_fail(p->err, "E_ATTR", p->file, ln, "@cluster expects 3 dimensions in 1..16");
    }
    attrs->has_cluster = 1;
}

static void parse_attr_args(Skl2Parser *p, const Skl2Tok *at, int32_t kind, Skl2Attr *attrs) {
    Skl2Vec args;
    skl2_vec_init(&args);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            skl2_vec_push(&args, (void *)skl2_p_eat_any(p)->val);
        } while (skl2_p_match(p, TOK_OP1, ","));
    }
    skl2_p_eat(p, TOK_OP1, ")");
    if (kind <= 2) {
        skl2_vec_free(&args);
        skl2_fail(p->err, "E_ATTR", p->file, at->line, "attribute @%s takes no arguments", at->val);
    }
    if (kind == 3) {
        parse_cluster_attr(p, at->line, &args, attrs);
    } else if (args.len != 1u) {
        size_t n = args.len;
        skl2_vec_free(&args);
        skl2_fail(p->err, "E_ATTR", p->file, at->line, "@concept expects 1 argument, got %zu", n);
    } else {
        attrs->concept_name = (const char *)args.items[0];
    }
    skl2_vec_free(&args);
}

static int32_t classify_attr_name(const char *name) {
    if (strcmp(name, "pdl") == 0) { return 1; }
    if (strcmp(name, "export") == 0) { return 2; }
    if (strcmp(name, "cluster") == 0) { return 3; }
    if (strcmp(name, "concept") == 0) { return 4; }
    return 0;
}

static Skl2Attr parse_attrs(Skl2Parser *p) {
    Skl2Attr attrs;
    memset(&attrs, 0, sizeof(attrs));
    while (skl2_p_match(p, TOK_OP1, "@")) {
        const Skl2Tok *at = skl2_p_eat_word(p);
        int32_t kind = classify_attr_name(at->val);
        if (kind == 0) {
            skl2_fail(p->err, "E_ATTR", p->file, at->line,
                "unknown attribute @%s (allowed: cluster, concept, export, pdl)", at->val);
        }
        if (skl2_p_match(p, TOK_OP1, "(")) {
            parse_attr_args(p, at, kind, &attrs);
        } else if (kind >= 3) {
            skl2_fail(p->err, "E_ATTR", p->file, at->line, "attribute @%s requires arguments", at->val);
        } else if (kind == 1) {
            attrs.has_pdl = 1;
        } else {
            attrs.has_export = 1;
        }
    }
    return attrs;
}

static Skl2Stmt *parse_if(Skl2Parser *p) {
    const Skl2Tok *t = skl2_p_eat(p, TOK_KW, "if");
    skl2_p_enter(p, t->line);
    int32_t is_ce = skl2_p_match(p, TOK_KW, "constexpr");
    skl2_p_eat(p, TOK_OP1, "(");
    Skl2Expr *cond = skl2_parse_expr(p);
    skl2_p_eat(p, TOK_OP1, ")");
    Skl2Stmt *st = skl2_new_stmt(p->a, is_ce ? STMT_IF_CONSTEXPR : STMT_IF, t->line);
    st->e1 = cond;
    st->body = parse_block(p);
    if (skl2_p_match(p, TOK_KW, "else")) {
        if (skl2_p_is(p, TOK_KW, "if")) {
            skl2_stmt_list_push(&st->else_body, parse_if(p));
        } else {
            st->else_body = parse_block(p);
        }
    }
    skl2_p_leave(p);
    return st;
}

static int32_t is_asg_op(const char *val) {
    static const char *const kAsgOps[] = { "=", "+=", "-=", "*=", "&=", "|=" };
    return skl2_str_in_list(val, kAsgOps, 6u);
}

static Skl2Stmt *parse_reg_decl(Skl2Parser *p, int32_t ln) {
    const char *storage = skl2_p_eat(p, TOK_KW, NULL)->val;
    const char *vtype = skl2_p_eat(p, TOK_TYPE, NULL)->val;
    const char *name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    int32_t is_arr = skl2_p_match(p, TOK_OP1, "[");
    Skl2Stmt *st = skl2_new_stmt(p->a, is_arr ? STMT_REG_ARRAY : STMT_DECL, ln);
    st->storage = storage;
    st->vtype = vtype;
    st->name = name;
    if (is_arr) {
        st->e1 = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, "]");
    } else {
        st->e1 = skl2_p_match(p, TOK_OP1, "=") ? skl2_parse_expr(p) : NULL;
    }
    skl2_p_eat(p, TOK_OP1, ";");
    return st;
}

static Skl2Stmt *parse_for_stmt(Skl2Parser *p, int32_t ln) {
    int32_t is_pipe = skl2_p_match(p, TOK_KW, "pipeline");
    Skl2Expr *stages = NULL;
    if (is_pipe && skl2_p_match(p, TOK_OP1, "(")) {
        stages = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, ")");
    }
    skl2_p_eat(p, TOK_KW, "for");
    skl2_p_eat(p, TOK_OP1, "(");
    const char *storage = "reg";
    const Skl2Tok *ct = skl2_p_cur(p);
    if (ct->kind == TOK_KW && (strcmp(ct->val, "reg") == 0 || strcmp(ct->val, "ureg") == 0)) {
        storage = skl2_p_eat(p, TOK_KW, NULL)->val;
    }
    Skl2Stmt *st = skl2_new_stmt(p->a, is_pipe ? STMT_PIPELINE_FOR : STMT_FOR, ln);
    st->storage = storage;
    st->vtype = skl2_p_eat(p, TOK_TYPE, NULL)->val;
    st->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    skl2_p_eat(p, TOK_OP1, "=");
    st->e1 = skl2_parse_expr(p);
    skl2_p_eat(p, TOK_OP1, ";");
    st->e2 = skl2_parse_expr(p);
    skl2_p_eat(p, TOK_OP1, ";");
    Skl2Stmt *step = skl2_new_stmt(p->a, STMT_ASSIGN, ln);
    step->e1 = skl2_parse_expr(p);
    const Skl2Tok *sopt = skl2_p_eat_any(p);
    if (!is_asg_op(sopt->val)) {
        skl2_fail(p->err, "E_SYNTAX", p->file, sopt->line,
            "expected assignment operator in for step, got '%s'", sopt->val);
    }
    step->op = sopt->val;
    step->e2 = skl2_parse_expr(p);
    skl2_p_eat(p, TOK_OP1, ")");
    st->e3 = stages;
    st->step = step;
    st->body = parse_block(p);
    return st;
}

static Skl2Stmt *parse_shared_or_loop(Skl2Parser *p, const Skl2Tok *t) {
    int32_t ln = t->line;
    if (skl2_p_match(p, TOK_KW, "shared")) {
        Skl2Stmt *st = skl2_new_stmt(p->a, STMT_SHARED, ln);
        st->vtype = skl2_p_eat(p, TOK_TYPE, NULL)->val;
        st->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
        skl2_p_eat(p, TOK_OP1, "[");
        st->e1 = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, "]");
        skl2_p_eat(p, TOK_OP1, ";");
        return st;
    }
    if (skl2_p_match(p, TOK_KW, "while")) {
        Skl2Stmt *st = skl2_new_stmt(p->a, STMT_WHILE, ln);
        skl2_p_eat(p, TOK_OP1, "(");
        st->e1 = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, ")");
        st->body = parse_block(p);
        return st;
    }
    if (skl2_p_match(p, TOK_KW, "unroll")) {
        Skl2Stmt *st = skl2_new_stmt(p->a, STMT_UNROLL, ln);
        skl2_p_eat(p, TOK_OP1, "(");
        st->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
        skl2_p_eat(p, TOK_OP1, "=");
        st->e1 = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_DOTDOT, NULL);
        st->e2 = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, ")");
        st->body = parse_block(p);
        return st;
    }
    return NULL;
}

static Skl2Stmt *parse_stmt(Skl2Parser *p) {
    const Skl2Tok *t = skl2_p_cur(p);
    int32_t ln = t->line;
    Skl2Stmt *sl = parse_shared_or_loop(p, t);
    if (sl != NULL) {
        return sl;
    }
    if (t->kind == TOK_KW && (strcmp(t->val, "reg") == 0 || strcmp(t->val, "ureg") == 0)) {
        return parse_reg_decl(p, ln);
    }
    if (skl2_p_match(p, TOK_KW, "return")) {
        skl2_p_eat(p, TOK_OP1, ";");
        return skl2_new_stmt(p->a, STMT_RETURN, ln);
    }
    if (skl2_p_match(p, TOK_KW, "break")) {
        skl2_p_eat(p, TOK_OP1, ";");
        return skl2_new_stmt(p->a, STMT_BREAK, ln);
    }
    if (skl2_p_is(p, TOK_KW, "if")) {
        return parse_if(p);
    }
    if (t->kind == TOK_KW && (strcmp(t->val, "for") == 0 || strcmp(t->val, "pipeline") == 0)) {
        return parse_for_stmt(p, ln);
    }
    Skl2Expr *lhs = skl2_parse_expr(p);
    const Skl2Tok *nt = skl2_p_cur(p);
    if ((nt->kind == TOK_OP1 || nt->kind == TOK_OP2) && is_asg_op(nt->val)) {
        Skl2Stmt *st = skl2_new_stmt(p->a, STMT_ASSIGN, ln);
        st->op = skl2_p_eat_any(p)->val;
        st->e1 = lhs;
        st->e2 = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, ";");
        return st;
    }
    skl2_p_eat(p, TOK_OP1, ";");
    Skl2Stmt *st = skl2_new_stmt(p->a, STMT_EXPR, ln);
    st->e1 = lhs;
    return st;
}

static Skl2MacroDef *parse_macro(Skl2Parser *p, Skl2Attr attrs) {
    const Skl2Tok *t = skl2_p_eat(p, TOK_KW, "macro");
    Skl2MacroDef *m = (Skl2MacroDef *)skl2_arena_alloc(p->a, sizeof(Skl2MacroDef));
    m->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    skl2_p_eat(p, TOK_OP1, "(");
    Skl2Vec params;
    skl2_vec_init(&params);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            skl2_vec_push(&params, (void *)skl2_p_eat(p, TOK_IDENT, NULL)->val);
        } while (skl2_p_match(p, TOK_OP1, ","));
    }
    skl2_p_eat(p, TOK_OP1, ")");
    m->params = (const char **)skl2_copy_ptrs(p->a, &params, &m->param_count);
    m->body = parse_block(p);
    m->attrs = attrs;
    m->file = p->file;
    m->line = t->line;
    return m;
}

static Skl2InstDef *parse_instantiate(Skl2Parser *p) {
    const Skl2Tok *t = skl2_p_eat(p, TOK_KW, "instantiate");
    Skl2InstDef *inst = (Skl2InstDef *)skl2_arena_alloc(p->a, sizeof(Skl2InstDef));
    inst->tpl_name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    Skl2Vec targs;
    skl2_vec_init(&targs);
    if (skl2_p_match(p, TOK_OP1, "<")) {
        if (!skl2_p_is(p, TOK_OP1, ">")) {
            do {
                skl2_vec_push(&targs, skl2_parse_bin(p, 7));
            } while (skl2_p_match(p, TOK_OP1, ","));
        }
        skl2_p_eat(p, TOK_OP1, ">");
    }
    skl2_p_eat(p, TOK_KW, "as");
    inst->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    skl2_p_eat(p, TOK_OP1, ";");
    inst->args = (Skl2Expr **)skl2_copy_ptrs(p->a, &targs, &inst->arg_count);
    inst->file = p->file;
    inst->line = t->line;
    return inst;
}

static Skl2ParamDef *parse_one_kparam(Skl2Parser *p) {
    Skl2ParamDef *pd = (Skl2ParamDef *)skl2_arena_alloc(p->a, sizeof(Skl2ParamDef));
    if (skl2_p_match(p, TOK_KW, "if")) {
        skl2_p_eat(p, TOK_OP1, "(");
        pd->cond = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, ")");
    }
    if (skl2_p_match(p, TOK_IDENT, "blob")) {
        skl2_p_eat(p, TOK_OP1, "[");
        pd->blob_bytes = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, ",");
        pd->blob_align = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_OP1, "]");
        pd->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
        pd->type = "blob";
        pd->is_blob = 1;
    } else {
        int32_t is_global = skl2_p_match(p, TOK_KW, "global");
        pd->type = skl2_p_eat(p, TOK_TYPE, NULL)->val;
        pd->is_ptr = skl2_p_match(p, TOK_OP1, "*") || is_global;
        pd->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    }
    return pd;
}

static Skl2KernelDef *parse_kernel(Skl2Parser *p, Skl2Attr attrs, int32_t is_template, int32_t is_private) {
    const Skl2Tok *t = skl2_p_eat(p, TOK_KW, "kernel");
    Skl2KernelDef *k = (Skl2KernelDef *)skl2_arena_alloc(p->a, sizeof(Skl2KernelDef));
    skl2_p_eat(p, TOK_OP1, "[");
    k->block_expr = skl2_parse_expr(p);
    skl2_p_eat(p, TOK_OP1, ",");
    k->regs_expr = skl2_parse_expr(p);
    skl2_p_eat(p, TOK_OP1, "]");
    k->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    Skl2Vec tparams;
    Skl2Vec params;
    skl2_vec_init(&tparams);
    skl2_vec_init(&params);
    if (is_template) {
        skl2_p_eat(p, TOK_OP1, "<");
        do {
            skl2_vec_push(&tparams, (void *)skl2_p_eat(p, TOK_IDENT, NULL)->val);
        } while (skl2_p_match(p, TOK_OP1, ","));
        skl2_p_eat(p, TOK_OP1, ">");
    }
    skl2_p_eat(p, TOK_OP1, "(");
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            skl2_vec_push(&params, parse_one_kparam(p));
        } while (skl2_p_match(p, TOK_OP1, ","));
    }
    skl2_p_eat(p, TOK_OP1, ")");
    k->tparams = (const char **)skl2_copy_ptrs(p->a, &tparams, &k->tparam_count);
    k->params = (Skl2ParamDef *)skl2_copy_structs(p->a, &params, sizeof(Skl2ParamDef), &k->param_count);
    k->body = parse_block(p);
    k->attrs = attrs;
    k->is_template = is_template;
    k->is_private = is_private;
    k->file = p->file;
    k->line = t->line;
    return k;
}

Skl2Map *skl2_get_ver_map(Skl2Arena *a, Skl2Map *table, const char *name) {
    Skl2Map *vers = (Skl2Map *)skl2_map_get(table, name);
    if (vers == NULL) {
        vers = (Skl2Map *)skl2_arena_alloc(a, sizeof(Skl2Map));
        skl2_map_set(table, name, vers);
    }
    return vers;
}

static void parse_top_prim_or_model(Skl2Parser *p, Skl2Unit *u, Skl2Map *seen_k, const Skl2Tok *t) {
    const char *kw = t->val;
    int32_t is_model = strcmp(kw, "model") == 0;
    skl2_p_eat(p, TOK_KW, kw);
    const char *nm = NULL;
    const char *ver = NULL;
    skl2_parse_versioned_ref(p, &nm, &ver);
    if (strcmp(ver, "latest") == 0) {
        ver = "v1";
    }
    Skl2Map *vers = skl2_get_ver_map(p->a, is_model ? &u->models : &u->primitives, nm);
    if (skl2_map_has(vers, ver)) {
        skl2_map_free(seen_k);
        skl2_fail(p->err, "E_DUP_DEF", p->file, t->line, "duplicate %s definition %s@%s", kw, nm, ver);
    }
    const char *parent = NULL;
    const char *parent_ver = "latest";
    if (is_model && skl2_p_match(p, TOK_KW, "extends")) {
        skl2_parse_versioned_ref(p, &parent, &parent_ver);
    }
    Skl2KvBlock *blk = skl2_parse_kv_block(p);
    blk->file = p->file;
    blk->line = t->line;
    if (is_model) {
        Skl2ModelDef *md = (Skl2ModelDef *)skl2_arena_alloc(p->a, sizeof(Skl2ModelDef));
        *md = (Skl2ModelDef){ nm, ver, parent, parent_ver, blk, p->file, t->line };
        skl2_map_set(vers, ver, md);
    } else {
        Skl2PrimDef *pd = (Skl2PrimDef *)skl2_arena_alloc(p->a, sizeof(Skl2PrimDef));
        *pd = (Skl2PrimDef){ nm, ver, blk, p->file, t->line };
        skl2_map_set(vers, ver, pd);
    }
}

static int32_t parse_top_imp_or_use(Skl2Parser *p, Skl2Unit *u, const Skl2Tok *t) {
    if (strcmp(t->val, "import") == 0) {
        skl2_p_eat(p, TOK_KW, "import");
        Skl2Import *imp = (Skl2Import *)skl2_arena_alloc(p->a, sizeof(Skl2Import));
        imp->path = skl2_unquote_tok(p->a, skl2_p_eat(p, TOK_STRING, NULL)->val);
        imp->line = t->line;
        skl2_p_eat(p, TOK_OP1, ";");
        skl2_vec_push(&u->imports, imp);
        return 1;
    }
    if (strcmp(t->val, "use") == 0) {
        skl2_p_eat(p, TOK_KW, "use");
        Skl2UseDef *ud = (Skl2UseDef *)skl2_arena_alloc(p->a, sizeof(Skl2UseDef));
        skl2_parse_versioned_ref(p, &ud->ref, &ud->version);
        skl2_p_eat(p, TOK_OP1, ";");
        ud->file = p->file;
        ud->line = t->line;
        skl2_vec_push(&u->uses, ud);
        return 1;
    }
    return 0;
}

static int32_t parse_top_meta_decl(Skl2Parser *p, Skl2Unit *u, Skl2Map *seen_k, const Skl2Tok *t) {
    const char *kw = t->val;
    if (parse_top_imp_or_use(p, u, t)) {
        return 1;
    }
    if (strcmp(kw, "const") == 0) {
        skl2_p_eat(p, TOK_KW, "const");
        const char *name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
        if (skl2_map_has(&u->consts, name)) {
            skl2_map_free(seen_k);
            skl2_fail(p->err, "E_DUP_DEF", p->file, t->line, "duplicate const definition '%s'", name);
        }
        skl2_p_eat(p, TOK_OP1, "=");
        Skl2ConstDef *cd = (Skl2ConstDef *)skl2_arena_alloc(p->a, sizeof(Skl2ConstDef));
        cd->name = name;
        cd->expr = skl2_parse_expr(p);
        cd->file = p->file;
        cd->line = t->line;
        skl2_p_eat(p, TOK_OP1, ";");
        skl2_map_set(&u->consts, name, cd);
        return 1;
    }
    if (strcmp(kw, "codec") == 0 || strcmp(kw, "epilogue") == 0 || strcmp(kw, "concept") == 0) {
        skl2_p_eat(p, TOK_KW, kw);
        const char *name = skl2_p_eat_word(p)->val;
        Skl2Map *dst = &u->concepts;
        if (strcmp(kw, "codec") == 0) { dst = &u->codecs; }
        if (strcmp(kw, "epilogue") == 0) { dst = &u->epilogues; }
        if (skl2_map_has(dst, name)) {
            skl2_map_free(seen_k);
            skl2_fail(p->err, "E_DUP_DEF", p->file, t->line, "duplicate %s definition '%s'", kw, name);
        }
        Skl2KvBlock *blk = skl2_parse_kv_block(p);
        blk->file = p->file;
        blk->line = t->line;
        skl2_map_set(dst, name, blk);
        return 1;
    }
    return 0;
}

static void reg_unique_kern(Skl2Parser *p, Skl2Map *seen_k, const char *nm, int32_t line) {
    if (skl2_map_has(seen_k, nm)) {
        skl2_map_free(seen_k);
        skl2_fail(p->err, "E_DUP_DEF", p->file, line, "duplicate kernel definition '%s'", nm);
    }
    skl2_map_set(seen_k, nm, (void *)1);
}

static void parse_top_code_decl(Skl2Parser *p, Skl2Unit *u, Skl2Map *seen_k, Skl2Attr attrs, const Skl2Tok *t) {
    const char *kw = t->val;
    if (strcmp(kw, "primitive") == 0 || strcmp(kw, "model") == 0) {
        parse_top_prim_or_model(p, u, seen_k, t);
    } else if (strcmp(kw, "macro") == 0) {
        Skl2MacroDef *m = parse_macro(p, attrs);
        if (skl2_map_has(&u->macros, m->name)) {
            skl2_map_free(seen_k);
            skl2_fail(p->err, "E_DUP_DEF", p->file, m->line, "duplicate macro definition '%s'", m->name);
        }
        skl2_map_set(&u->macros, m->name, m);
    } else if (strcmp(kw, "template") == 0) {
        skl2_p_eat(p, TOK_KW, "template");
        Skl2KernelDef *k = parse_kernel(p, attrs, 1, 0);
        if (skl2_map_has(&u->templates, k->name)) {
            skl2_map_free(seen_k);
            skl2_fail(p->err, "E_DUP_DEF", p->file, k->line, "duplicate template definition '%s'", k->name);
        }
        skl2_map_set(&u->templates, k->name, k);
    } else if (strcmp(kw, "instantiate") == 0) {
        Skl2InstDef *inst = parse_instantiate(p);
        reg_unique_kern(p, seen_k, inst->name, inst->line);
        skl2_vec_push(&u->instantiations, inst);
    } else if (strcmp(kw, "kernel") == 0 || strcmp(kw, "private") == 0) {
        int32_t is_priv = skl2_p_match(p, TOK_KW, "private");
        Skl2KernelDef *k = parse_kernel(p, attrs, 0, is_priv);
        reg_unique_kern(p, seen_k, k->name, k->line);
        skl2_vec_push(&u->kernels, k);
    } else {
        skl2_map_free(seen_k);
        skl2_fail(p->err, "E_SYNTAX", p->file, t->line, "unexpected top-level token '%s'", kw);
    }
}

Skl2Unit *skl2_parse_slice(Skl2Arena *a, Skl2Err *err, Skl2SrcSlice src, const char *file) {
    size_t tok_count = 0u;
    Skl2Tok *toks = skl2_tokenize_slice(a, err, src, file, &tok_count);
    Skl2Parser p = { a, err, toks, tok_count, 0u, file, 0u };
    Skl2Unit *u = (Skl2Unit *)skl2_arena_alloc(a, sizeof(Skl2Unit));
    Skl2Map seen_k;
    skl2_map_init(&seen_k);
    while (skl2_p_cur(&p)->kind != TOK_EOF) {
        Skl2Attr attrs = parse_attrs(&p);
        const Skl2Tok *t = skl2_p_cur(&p);
        if (t->kind != TOK_KW) {
            skl2_map_free(&seen_k);
            skl2_fail(err, "E_SYNTAX", file, t->line, "unexpected top-level token '%s'", t->val);
        }
        if (!parse_top_meta_decl(&p, u, &seen_k, t)) {
            parse_top_code_decl(&p, u, &seen_k, attrs, t);
        }
    }
    skl2_map_free(&seen_k);
    return u;
}

Skl2Unit *skl2_parse_file(Skl2Arena *a, Skl2Err *err, const char *src, const char *file) {
    return skl2_parse_slice(a, err, (Skl2SrcSlice){ src, strlen(src) }, file);
}

static void dir_of_path(const char *path, char *out, size_t cap) {
    const char *slash = strrchr(path, '/');
    if (slash == NULL) {
        snprintf(out, cap, ".");
        return;
    }
    size_t len = (size_t)(slash - path);
    if (len == 0u) {
        len = 1u;
    }
    if (len >= cap) {
        len = cap - 1u;
    }
    memcpy(out, path, len);
    out[len] = '\0';
}

static int32_t has_skl2_ext(const char *p) {
    size_t n = strlen(p);
    return n > 5u && strcmp(p + n - 5u, ".skl2") == 0;
}

static int32_t path_under_root(const char *rp, const char *root) {
    char rroot[SKL2_PATH_CAP];
    if (root == NULL || realpath(root, rroot) == NULL) {
        return 0;
    }
    size_t rl = strlen(rroot);
    while (rl > 1u && rroot[rl - 1u] == '/') {
        rroot[--rl] = '\0';
    }
    if (rl == 1u && rroot[0] == '/') {
        return rp[0] == '/';
    }
    return strncmp(rp, rroot, rl) == 0 && rp[rl] == '/';
}

static int32_t import_root_allowed(const Skl2LoadCtx *ctx, const char *rp) {
    if (ctx == NULL || ctx->roots == NULL || ctx->root_count == 0u) {
        return 0;
    }
    for (size_t i = 0u; i < ctx->root_count; ++i) {
        if (path_under_root(rp, ctx->roots[i])) {
            return 1;
        }
    }
    return 0;
}

static int32_t try_resolve_file(const char *cand, char *out, char *id_out) {
    struct stat st;
    char resolved[SKL2_PATH_CAP];
    if (stat(cand, &st) != 0 || !S_ISREG(st.st_mode) || realpath(cand, resolved) == NULL) {
        return 0;
    }
    const char *rp = resolved;
    if (!has_skl2_ext(rp)) {
        return 0;
    }
    int32_t nw = snprintf(out, SKL2_PATH_CAP, "%s", rp);
    if (nw < 0 || (size_t)nw >= (size_t)SKL2_PATH_CAP) {
        return 0;
    }
    int32_t ni = 0;
    if (st.st_ino != 0) {
        ni = snprintf(id_out, 128u, "dev:%" PRIu64 ":ino:%" PRIu64, (uint64_t)st.st_dev, (uint64_t)st.st_ino);
    } else {
        ni = snprintf(id_out, 128u, "path:%s", out);
    }
    return ni >= 0 && (size_t)ni < 128u;
}

static int32_t try_resolve_joined(
    const Skl2LoadCtx *ctx, const char *dir, const char *rel, int32_t check_root, char *out, char *id_out) {
    char cand[SKL2_PATH_CAP];
    int32_t n = snprintf(cand, sizeof(cand), "%s/%s", dir, rel);
    if (n < 0 || (size_t)n >= sizeof(cand) || !try_resolve_file(cand, out, id_out)) {
        return 0;
    }
    return !check_root || import_root_allowed(ctx, out);
}

static int32_t resolve_import_path(const Skl2LoadCtx *ctx, const Skl2ImportLoc *loc, char *out, char *id_out) {
    int32_t is_imp = loc->from_dir != NULL;
    if (!is_imp && try_resolve_file(loc->path, out, id_out)) {
        return 1;
    }
    if (loc->path[0] == '/') {
        return is_imp && try_resolve_file(loc->path, out, id_out) && import_root_allowed(ctx, out);
    }
    if (is_imp && try_resolve_joined(ctx, loc->from_dir, loc->path, 1, out, id_out)) {
        return 1;
    }
    for (size_t i = 0u; i < ctx->root_count; ++i) {
        if (ctx->roots[i] != NULL && try_resolve_joined(ctx, ctx->roots[i], loc->path, is_imp, out, id_out)) {
            return 1;
        }
    }
    return 0;
}

typedef struct Skl2FileLocHdr {
    const char *name;
    const char *file;
    int32_t line;
} Skl2FileLocHdr;

static void merge_named_map(Skl2Err *err, Skl2Map *dst, const Skl2Map *src, const char *kind, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        const char *nm = src->order[i];
        const uint8_t *obj = (const uint8_t *)skl2_map_get(src, nm);
        if (skl2_map_has(dst, nm)) {
            const char *f = *(const char *const *)(obj + file_off);
            int32_t ln = *(const int32_t *)(obj + file_off + sizeof(const char *));
            skl2_fail(err, "E_DUP_DEF", f, ln, "duplicate %s definition '%s'", kind, nm);
        }
        skl2_map_set(dst, nm, (void *)obj);
    }
}

static void merge_ver_table(Skl2LoadCtx *ctx, Skl2Map *dst, const Skl2Map *src, const char *kind, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        const char *k = src->order[i];
        const Skl2Map *sv = (const Skl2Map *)skl2_map_get(src, k);
        Skl2Map *dv = skl2_get_ver_map(ctx->a, dst, k);
        for (size_t j = 0u; j < sv->len; ++j) {
            const char *v = sv->order[j];
            const uint8_t *obj = (const uint8_t *)skl2_map_get(sv, v);
            if (skl2_map_has(dv, v)) {
                const char *f = *(const char *const *)(obj + file_off);
                int32_t ln = *(const int32_t *)(obj + file_off + sizeof(const char *));
                skl2_fail(ctx->err, "E_DUP_DEF", f, ln, "duplicate %s definition %s@%s", kind, k, v);
            }
            skl2_map_set(dv, v, (void *)obj);
        }
    }
}

static void merge_kern_vec(Skl2LoadCtx *ctx, Skl2Vec *dst, const Skl2Vec *src, size_t name_off, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        uint8_t *obj = (uint8_t *)src->items[i];
        const char *nm = *(const char *const *)(obj + name_off);
        if (skl2_map_has(ctx->seen_k, nm)) {
            const char *f = *(const char *const *)(obj + file_off);
            int32_t ln = *(const int32_t *)(obj + file_off + sizeof(const char *));
            skl2_fail(ctx->err, "E_DUP_DEF", f, ln, "duplicate kernel definition '%s'", nm);
        }
        skl2_map_set(ctx->seen_k, nm, (void *)1);
        skl2_vec_push(dst, obj);
    }
}

static void merge_unit_defs(Skl2LoadCtx *ctx, Skl2Unit *u) {
    Skl2Unit *m = ctx->merged;
    for (size_t i = 0u; i < u->uses.len; ++i) {
        skl2_vec_push(&m->uses, u->uses.items[i]);
    }
    for (size_t i = 0u; i < u->consts.len; ++i) {
        const char *nm = u->consts.order[i];
        Skl2ConstDef *cv = (Skl2ConstDef *)skl2_map_get(&u->consts, nm);
        Skl2ConstDef *ex = (Skl2ConstDef *)skl2_map_get(&m->consts, nm);
        if (ex != NULL && !skl2_expr_equal(ex->expr, cv->expr)) {
            skl2_fail(ctx->err, "E_DUP_DEF", cv->file, cv->line, "conflicting const definition '%s'", nm);
        }
        skl2_map_set(&m->consts, nm, cv);
    }
    merge_named_map(ctx->err, &m->codecs, &u->codecs, "codec", offsetof(Skl2KvBlock, file));
    merge_named_map(ctx->err, &m->epilogues, &u->epilogues, "epilogue", offsetof(Skl2KvBlock, file));
    merge_named_map(ctx->err, &m->concepts, &u->concepts, "concept", offsetof(Skl2KvBlock, file));
    merge_named_map(ctx->err, &m->macros, &u->macros, "macro", offsetof(Skl2MacroDef, file));
    merge_named_map(ctx->err, &m->templates, &u->templates, "template", offsetof(Skl2KernelDef, file));
    merge_ver_table(ctx, &m->primitives, &u->primitives, "primitive", offsetof(Skl2PrimDef, file));
    merge_ver_table(ctx, &m->models, &u->models, "model", offsetof(Skl2ModelDef, file));
    merge_kern_vec(ctx, &m->instantiations, &u->instantiations,
        offsetof(Skl2InstDef, name), offsetof(Skl2InstDef, file));
    merge_kern_vec(ctx, &m->kernels, &u->kernels, offsetof(Skl2KernelDef, name), offsetof(Skl2KernelDef, file));
}

static void load_one(Skl2LoadCtx *ctx, const Skl2ImportLoc *loc) {
    char resolved_buf[SKL2_PATH_CAP];
    char file_id[128];
    if (!resolve_import_path(ctx, loc, resolved_buf, file_id) ||
        (loc->from_dir != NULL && !import_root_allowed(ctx, resolved_buf))) {
        skl2_fail(ctx->err, "E_IMPORT", loc->from_file, loc->from_line, "cannot resolve import '%s'", loc->path);
    }
    if (skl2_map_has(ctx->visited, file_id)) {
        return;
    }
    const char *resolved = skl2_arena_strdup(ctx->a, resolved_buf);
    skl2_map_set(ctx->visited, skl2_arena_strdup(ctx->a, file_id), (void *)1);
    size_t src_len = 0u;
    char *src = skl2_read_file(resolved, &src_len);
    if (src == NULL) {
        skl2_fail(ctx->err, "E_IMPORT", loc->from_file, loc->from_line, "cannot read file '%s'", resolved);
    }
    Skl2Unit *u = skl2_parse_slice(ctx->a, ctx->err, (Skl2SrcSlice){ src, src_len }, resolved);
    skl2_xfree(src);
    char cur_dir[SKL2_PATH_CAP];
    dir_of_path(resolved, cur_dir, sizeof(cur_dir));
    for (size_t i = 0u; i < u->imports.len; ++i) {
        Skl2Import *imp = (Skl2Import *)u->imports.items[i];
        Skl2ImportLoc sub = { imp->path, cur_dir, resolved, imp->line };
        load_one(ctx, &sub);
    }
    skl2_vec_push(&ctx->merged->files, (void *)resolved);
    merge_unit_defs(ctx, u);
}

static size_t seed_entry_roots(Skl2Arena *a, const char *const *paths, size_t count, const char ***out_roots) {
    const char **seeded = (const char **)skl2_arena_alloc(a, (count ? count : 1u) * sizeof(const char *));
    size_t n = 0u;
    for (size_t i = 0u; i < count; ++i) {
        char rp[SKL2_PATH_CAP];
        char dp[SKL2_PATH_CAP];
        if (paths[i] != NULL && realpath(paths[i], rp) != NULL) {
            dir_of_path(rp, dp, sizeof(dp));
            seeded[n++] = skl2_arena_strdup(a, dp);
        }
    }
    *out_roots = seeded;
    return n;
}

Skl2Unit *skl2_load_unit_req(Skl2Arena *a, Skl2Err *err, const Skl2LoadReq *req) {
    const char **paths = req->paths;
    size_t path_count = req->path_count;
    const char **roots = req->roots;
    size_t root_count = req->root_count;
    if ((roots == NULL || root_count == 0u) && path_count > 0u) {
        root_count = seed_entry_roots(a, paths, path_count, &roots);
    }
    Skl2Unit *merged = (Skl2Unit *)skl2_arena_alloc(a, sizeof(Skl2Unit));
    Skl2Map visited;
    Skl2Map seen_k;
    skl2_map_init(&visited);
    skl2_map_init(&seen_k);
    Skl2LoadCtx ctx = { a, err, merged, &visited, &seen_k, roots, root_count };
    for (size_t i = 0u; i < path_count; ++i) {
        Skl2ImportLoc loc = { paths[i], NULL, "<cli>", 1 };
        load_one(&ctx, &loc);
    }
    skl2_map_free(&visited);
    skl2_map_free(&seen_k);
    return merged;
}

#include "skl2_parse_expr.h"
