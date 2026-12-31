#include "skl2_parse_priv.h"
#include <sys/stat.h>
#include <unistd.h>

static Skl2Stmt *parse_stmt(Skl2Parser *);
static Skl2Stmt *parse_if(Skl2Parser *);

void skl2_p_enter(Skl2Parser *p, int32_t ln) {
    if (++p->depth > SKL2_MAX_AST_DEPTH) {
        SKL2_CFAIL(p, "E_COMPLEXITY", ln, "AST nesting exceeds 128 levels");
    }
}

void skl2_p_leave(Skl2Parser *p) {
    p->depth--;
}

static Skl2StmtList parse_block(Skl2Parser *p) {
    sk_ct8 *bt = SKL2_PE1(p, "{");
    skl2_p_enter(p, bt->line);
    Skl2StmtList stmts;
    memset(&stmts, 0, sizeof(stmts));
    while (!skl2_p_is(p, TOK_OP1, "}")) {
        skl2_stmt_list_push(&stmts, parse_stmt(p));
    }
    SKL2_PE1(p, "}");
    skl2_p_leave(p);
    return stmts;
}

static void parse_cluster_attr(Skl2Parser *p, int32_t ln, Skl2Vec *args, Skl2Attr *attrs) {
    int32_t ok = args->len == 3u;
    for (size_t i = 0u; ok && i < 3u; ++i) {
        sk_ch *s = (sk_ch *)args->items[i];
        char *end = NULL;
        int32_t has_d = s[0] != '\0' && isdigit((uint8_t)s[0]);
        uint64_t cv = has_d ? strtoul(s, &end, 10) : 0ul;
        if (!end || *end != '\0' || cv == 0ul || cv > 16ul) {
            ok = 0;
        } else {
            attrs->cluster[i] = (int32_t)cv;
        }
    }
    if (!ok) {
        skl2_vec_free(args);
        SKL2_CFAIL(p, "E_ATTR", ln, "@cluster expects 3 dimensions in 1..16");
    }
    attrs->has_cluster = 1;
}

static void parse_attr_args(Skl2Parser *p, sk_ct8 *at, int32_t kind, Skl2Attr *attrs) {
    Skl2Vec args;
    skl2_vec_init(&args);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            skl2_vec_push(&args, (void *)skl2_p_eat_any(p)->val);
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    if (kind <= 2) {
        skl2_vec_free(&args);
        SKL2_CFAIL(p, "E_ATTR", at->line, "attribute @%s takes no arguments", at->val);
    }
    if (kind == 3) {
        parse_cluster_attr(p, at->line, &args, attrs);
    } else if (args.len != 1u) {
        size_t n = args.len;
        skl2_vec_free(&args);
        SKL2_CFAIL(p, "E_ATTR", at->line, "@concept expects 1 argument, got %zu", n);
    } else {
        attrs->concept_name = (sk_ch *)args.items[0];
    }
    skl2_vec_free(&args);
}

static int32_t classify_attr_name(sk_ch *name) {
    if (skl2_streq(name, "pdl")) { return 1; }
    if (skl2_streq(name, "export")) { return 2; }
    if (skl2_streq(name, "cluster")) { return 3; }
    if (skl2_streq(name, "concept")) { return 4; }
    return 0;
}

static Skl2Attr parse_attrs(Skl2Parser *p) {
    Skl2Attr attrs;
    memset(&attrs, 0, sizeof(attrs));
    while (SKL2_PM1(p, "@")) {
        sk_ct8 *at = skl2_p_eat_word(p);
        int32_t kind = classify_attr_name(at->val);
        if (!kind) {
            SKL2_CFAIL(p, "E_ATTR", at->line,
                "unknown attribute @%s (allowed: cluster, concept, export, pdl)", at->val);
        }
        if (SKL2_PM1(p, "(")) {
            parse_attr_args(p, at, kind, &attrs);
        } else if (kind >= 3) {
            SKL2_CFAIL(p, "E_ATTR", at->line, "attribute @%s requires arguments", at->val);
        } else if (kind == 1) {
            attrs.has_pdl = 1;
        } else {
            attrs.has_export = 1;
        }
    }
    return attrs;
}

static Skl2Stmt *parse_if(Skl2Parser *p) {
    sk_ct8 *t = SKL2_PEK(p, "if");
    skl2_p_enter(p, t->line);
    int32_t is_ce = SKL2_PMK(p, "constexpr");
    SKL2_PE1(p, "(");
    Skl2Expr *cond = skl2_parse_expr(p);
    SKL2_PE1(p, ")");
    Skl2Stmt *st = skl2_new_stmt(p->a, is_ce ? STMT_IF_CONSTEXPR : STMT_IF, t->line);
    st->e1 = cond;
    st->body = parse_block(p);
    if (SKL2_PMK(p, "else")) {
        if (SKL2_PIK(p, "if")) {
            skl2_stmt_list_push(&st->else_body, parse_if(p));
        } else {
            st->else_body = parse_block(p);
        }
    }
    skl2_p_leave(p);
    return st;
}

static int32_t is_asg_op(sk_ch *val) {
    static sk_ch *const kAsgOps[] = { "=", "+=", "-=", "*=", "&=", "|=" };
    return skl2_str_in_list(val, kAsgOps, 6u);
}

static Skl2Stmt *parse_reg_decl(Skl2Parser *p, int32_t ln) {
    sk_ch *storage = SKL2_PEK(p, NULL)->val, *vtype = skl2_p_eat(p, TOK_TYPE, NULL)->val;
    sk_ch *name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    int32_t is_arr = SKL2_PM1(p, "[");
    Skl2Stmt *st = skl2_new_stmt(p->a, is_arr ? STMT_REG_ARRAY : STMT_DECL, ln);
    st->storage = storage;
    st->vtype = vtype;
    st->name = name;
    if (is_arr) {
        st->e1 = skl2_parse_expr(p);
        SKL2_PE1(p, "]");
    } else {
        st->e1 = SKL2_PM1(p, "=") ? skl2_parse_expr(p) : NULL;
    }
    SKL2_PE1(p, ";");
    return st;
}

static Skl2Stmt *parse_for_stmt(Skl2Parser *p, int32_t ln) {
    int32_t is_pipe = SKL2_PMK(p, "pipeline");
    Skl2Expr *stages = NULL;
    if (is_pipe && SKL2_PM1(p, "(")) {
        stages = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
    }
    SKL2_PEK(p, "for");
    SKL2_PE1(p, "(");
    sk_ch *storage = "reg";
    sk_ct8 *ct = skl2_p_cur(p);
    if (ct->kind == TOK_KW && (skl2_pipe_has("|reg|ureg|", ct->val))) {
        storage = SKL2_PEK(p, NULL)->val;
    }
    Skl2Stmt *st = skl2_new_stmt(p->a, is_pipe ? STMT_PIPELINE_FOR : STMT_FOR, ln);
    st->storage = storage;
    st->vtype = skl2_p_eat(p, TOK_TYPE, NULL)->val;
    st->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    SKL2_PE1(p, "=");
    st->e1 = skl2_parse_expr(p);
    SKL2_PE1(p, ";");
    st->e2 = skl2_parse_expr(p);
    SKL2_PE1(p, ";");
    Skl2Stmt *step = skl2_new_stmt(p->a, STMT_ASSIGN, ln);
    step->e1 = skl2_parse_expr(p);
    sk_ct8 *sopt = skl2_p_eat_any(p);
    if (!is_asg_op(sopt->val)) {
        SKL2_CFAIL(p, "E_SYNTAX", sopt->line,
            "expected assignment operator in for step, got '%s'", sopt->val);
    }
    step->op = sopt->val;
    step->e2 = skl2_parse_expr(p);
    SKL2_PE1(p, ")");
    st->e3 = stages;
    st->step = step;
    st->body = parse_block(p);
    return st;
}

static Skl2Stmt *parse_shared_or_loop(Skl2Parser *p, sk_ct8 *t) {
    int32_t ln = t->line;
    if (SKL2_PMK(p, "shared")) {
        Skl2Stmt *st = skl2_new_stmt(p->a, STMT_SHARED, ln);
        st->vtype = skl2_p_eat(p, TOK_TYPE, NULL)->val;
        st->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
        SKL2_PE1(p, "[");
        st->e1 = skl2_parse_expr(p);
        SKL2_PE1(p, "]");
        SKL2_PE1(p, ";");
        return st;
    }
    if (SKL2_PMK(p, "while")) {
        Skl2Stmt *st = skl2_new_stmt(p->a, STMT_WHILE, ln);
        SKL2_PE1(p, "(");
        st->e1 = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
        st->body = parse_block(p);
        return st;
    }
    if (SKL2_PMK(p, "unroll")) {
        Skl2Stmt *st = skl2_new_stmt(p->a, STMT_UNROLL, ln);
        SKL2_PE1(p, "(");
        st->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
        SKL2_PE1(p, "=");
        st->e1 = skl2_parse_expr(p);
        skl2_p_eat(p, TOK_DOTDOT, NULL);
        st->e2 = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
        st->body = parse_block(p);
        return st;
    }
    return NULL;
}

static Skl2Stmt *parse_stmt(Skl2Parser *p) {
    sk_ct8 *t = skl2_p_cur(p);
    int32_t ln = t->line;
    Skl2Stmt *sl = parse_shared_or_loop(p, t);
    if (sl != NULL)
        return sl;
    if (t->kind == TOK_KW && (skl2_pipe_has("|reg|ureg|", t->val)))
        return parse_reg_decl(p, ln);
    if (SKL2_PMK(p, "return")) {
        SKL2_PE1(p, ";");
        return skl2_new_stmt(p->a, STMT_RETURN, ln);
    }
    if (SKL2_PMK(p, "break")) {
        SKL2_PE1(p, ";");
        return skl2_new_stmt(p->a, STMT_BREAK, ln);
    }
    if (SKL2_PIK(p, "if"))
        return parse_if(p);
    if (t->kind == TOK_KW && (skl2_pipe_has("|for|pipeline|", t->val)))
        return parse_for_stmt(p, ln);
    Skl2Expr *lhs = skl2_parse_expr(p);
    sk_ct8 *nt = skl2_p_cur(p);
    if ((nt->kind == TOK_OP1 || nt->kind == TOK_OP2) && is_asg_op(nt->val)) {
        Skl2Stmt *st = skl2_new_stmt(p->a, STMT_ASSIGN, ln);
        st->op = skl2_p_eat_any(p)->val;
        st->e1 = lhs;
        st->e2 = skl2_parse_expr(p);
        SKL2_PE1(p, ";");
        return st;
    }
    SKL2_PE1(p, ";");
    Skl2Stmt *st = skl2_new_stmt(p->a, STMT_EXPR, ln);
    st->e1 = lhs;
    return st;
}

static Skl2MacroDef *parse_macro(Skl2Parser *p, Skl2Attr attrs) {
    sk_ct8 *t = SKL2_PEK(p, "macro");
    Skl2MacroDef *m = ARENA_NEW(p->a, Skl2MacroDef);
    m->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    SKL2_PE1(p, "(");
    Skl2Vec params;
    skl2_vec_init(&params);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            skl2_vec_push(&params, (void *)skl2_p_eat(p, TOK_IDENT, NULL)->val);
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    m->params = (sk_ch **)skl2_copy_ptrs(p->a, &params, &m->param_count);
    m->body = parse_block(p);
    m->attrs = attrs;
    m->file = p->file;
    m->line = t->line;
    return m;
}

static Skl2InstDef *parse_instantiate(Skl2Parser *p) {
    sk_ct8 *t = SKL2_PEK(p, "instantiate");
    Skl2InstDef *inst = ARENA_NEW(p->a, Skl2InstDef);
    inst->tpl_name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    Skl2Vec targs;
    skl2_vec_init(&targs);
    if (SKL2_PM1(p, "<")) {
        if (!skl2_p_is(p, TOK_OP1, ">")) {
            do {
                skl2_vec_push(&targs, skl2_parse_bin(p, 7));
            } while (SKL2_PM1(p, ","));
        }
        SKL2_PE1(p, ">");
    }
    SKL2_PEK(p, "as");
    inst->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    SKL2_PE1(p, ";");
    inst->args = (Skl2Expr **)skl2_copy_ptrs(p->a, &targs, &inst->arg_count);
    inst->file = p->file;
    inst->line = t->line;
    return inst;
}

static Skl2ParamDef *parse_one_kparam(Skl2Parser *p) {
    Skl2ParamDef *pd = ARENA_NEW(p->a, Skl2ParamDef);
    if (SKL2_PMK(p, "if")) {
        SKL2_PE1(p, "(");
        pd->cond = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
    }
    if (skl2_p_match(p, TOK_IDENT, "blob")) {
        SKL2_PE1(p, "[");
        pd->blob_bytes = skl2_parse_expr(p);
        SKL2_PE1(p, ",");
        pd->blob_align = skl2_parse_expr(p);
        SKL2_PE1(p, "]");
        pd->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
        pd->type = "blob";
        pd->is_blob = 1;
    } else {
        int32_t is_global = SKL2_PMK(p, "global");
        pd->type = skl2_p_eat(p, TOK_TYPE, NULL)->val;
        pd->is_ptr = SKL2_PM1(p, "*") || is_global;
        pd->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    }
    return pd;
}

static Skl2KernelDef *parse_kernel(Skl2Parser *p, Skl2Attr attrs, int32_t is_template, int32_t is_private) {
    sk_ct8 *t = SKL2_PEK(p, "kernel");
    Skl2KernelDef *k = ARENA_NEW(p->a, Skl2KernelDef);
    SKL2_PE1(p, "[");
    k->block_expr = skl2_parse_expr(p);
    SKL2_PE1(p, ",");
    k->regs_expr = skl2_parse_expr(p);
    SKL2_PE1(p, "]");
    k->name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
    Skl2Vec tparams;
    Skl2Vec params;
    skl2_vec_init(&tparams);
    skl2_vec_init(&params);
    if (is_template) {
        SKL2_PE1(p, "<");
        do {
            skl2_vec_push(&tparams, (void *)skl2_p_eat(p, TOK_IDENT, NULL)->val);
        } while (SKL2_PM1(p, ","));
        SKL2_PE1(p, ">");
    }
    SKL2_PE1(p, "(");
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            skl2_vec_push(&params, parse_one_kparam(p));
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    k->tparams = (sk_ch **)skl2_copy_ptrs(p->a, &tparams, &k->tparam_count);
    k->params = (Skl2ParamDef *)skl2_copy_structs(p->a, &params, sizeof(Skl2ParamDef), &k->param_count);
    k->body = parse_block(p);
    k->attrs = attrs;
    k->is_template = is_template;
    k->is_private = is_private;
    k->file = p->file;
    k->line = t->line;
    return k;
}

Skl2Map *skl2_get_ver_map(Skl2Arena *a, Skl2Map *table, sk_ch *name) {
    Skl2Map *vers = skl2_map_get(table, name);
    if (!vers) {
        vers = ARENA_NEW(a, Skl2Map);
        skl2_map_set(table, name, vers);
    }
    return vers;
}

static void parse_top_prim_or_model(Skl2Parser *p, Skl2Unit *u, Skl2Map *seen_k, sk_ct8 *t) {
    sk_ch *kw = t->val;
    int32_t is_model = skl2_streq(kw, "model");
    SKL2_PEK(p, kw);
    sk_ch *nm = NULL, *ver = NULL;
    skl2_parse_versioned_ref(p, &nm, &ver);
    if (skl2_streq(ver, "latest")) {
        ver = "v1";
    }
    Skl2Map *vers = skl2_get_ver_map(p->a, is_model ? &u->models : &u->primitives, nm);
    if (skl2_map_has(vers, ver)) {
        skl2_map_free(seen_k);
        SKL2_CFAIL(p, "E_DUP_DEF", t->line, "duplicate %s definition %s@%s", kw, nm, ver);
    }
    sk_ch *parent = NULL, *parent_ver = "latest";
    if (is_model && SKL2_PMK(p, "extends")) {
        skl2_parse_versioned_ref(p, &parent, &parent_ver);
    }
    Skl2KvBlock *blk = skl2_parse_kv_block(p);
    blk->file = p->file;
    blk->line = t->line;
    if (is_model) {
        Skl2ModelDef *md = ARENA_NEW(p->a, Skl2ModelDef);
        *md = (Skl2ModelDef){ nm, ver, parent, parent_ver, blk, p->file, t->line };
        skl2_map_set(vers, ver, md);
    } else {
        Skl2PrimDef *pd = ARENA_NEW(p->a, Skl2PrimDef);
        *pd = (Skl2PrimDef){ nm, ver, blk, p->file, t->line };
        skl2_map_set(vers, ver, pd);
    }
}

static int32_t parse_top_imp_or_use(Skl2Parser *p, Skl2Unit *u, sk_ct8 *t) {
    if (skl2_streq(t->val, "import")) {
        SKL2_PEK(p, "import");
        Skl2Import *imp = ARENA_NEW(p->a, Skl2Import);
        imp->path = skl2_unquote_tok(p->a, skl2_p_eat(p, TOK_STRING, NULL)->val);
        imp->line = t->line;
        SKL2_PE1(p, ";");
        skl2_vec_push(&u->imports, imp);
        return 1;
    }
    if (skl2_streq(t->val, "use")) {
        SKL2_PEK(p, "use");
        Skl2UseDef *ud = ARENA_NEW(p->a, Skl2UseDef);
        skl2_parse_versioned_ref(p, &ud->ref, &ud->version);
        SKL2_PE1(p, ";");
        ud->file = p->file;
        ud->line = t->line;
        skl2_vec_push(&u->uses, ud);
        return 1;
    }
    return 0;
}

static int32_t parse_top_meta_decl(Skl2Parser *p, Skl2Unit *u, Skl2Map *seen_k, sk_ct8 *t) {
    sk_ch *kw = t->val;
    if (parse_top_imp_or_use(p, u, t))
        return 1;
    if (skl2_streq(kw, "const")) {
        SKL2_PEK(p, "const");
        sk_ch *name = skl2_p_eat(p, TOK_IDENT, NULL)->val;
        if (skl2_map_has(&u->consts, name)) {
            skl2_map_free(seen_k);
            SKL2_CFAIL(p, "E_DUP_DEF", t->line, "duplicate const definition '%s'", name);
        }
        SKL2_PE1(p, "=");
        Skl2ConstDef *cd = ARENA_NEW(p->a, Skl2ConstDef);
        cd->name = name;
        cd->expr = skl2_parse_expr(p);
        cd->file = p->file;
        cd->line = t->line;
        SKL2_PE1(p, ";");
        skl2_map_set(&u->consts, name, cd);
        return 1;
    }
    if (skl2_pipe_has("|codec|epilogue|", kw) || skl2_streq(kw, "concept")) {
        SKL2_PEK(p, kw);
        sk_ch *name = skl2_p_eat_word(p)->val;
        Skl2Map *dst = &u->concepts;
        if (skl2_streq(kw, "codec")) { dst = &u->codecs; }
        if (skl2_streq(kw, "epilogue")) { dst = &u->epilogues; }
        if (skl2_map_has(dst, name)) {
            skl2_map_free(seen_k);
            SKL2_CFAIL(p, "E_DUP_DEF", t->line, "duplicate %s definition '%s'", kw, name);
        }
        Skl2KvBlock *blk = skl2_parse_kv_block(p);
        blk->file = p->file;
        blk->line = t->line;
        skl2_map_set(dst, name, blk);
        return 1;
    }
    return 0;
}

static void reg_unique_kern(Skl2Parser *p, Skl2Map *seen_k, sk_ch *nm, int32_t line) {
    if (skl2_map_has(seen_k, nm)) {
        skl2_map_free(seen_k);
        SKL2_CFAIL(p, "E_DUP_DEF", line, "duplicate kernel definition '%s'", nm);
    }
    skl2_map_set(seen_k, nm, (void *)1);
}

static void parse_top_code_decl(Skl2Parser *p, Skl2Unit *u, Skl2Map *seen_k, Skl2Attr attrs, sk_ct8 *t) {
    sk_ch *kw = t->val;
    if (skl2_pipe_has("|primitive|model|", kw)) {
        parse_top_prim_or_model(p, u, seen_k, t);
    } else if (skl2_streq(kw, "macro")) {
        Skl2MacroDef *m = parse_macro(p, attrs);
        if (skl2_map_has(&u->macros, m->name)) {
            skl2_map_free(seen_k);
            SKL2_CFAIL(p, "E_DUP_DEF", m->line, "duplicate macro definition '%s'", m->name);
        }
        skl2_map_set(&u->macros, m->name, m);
    } else if (skl2_streq(kw, "template")) {
        SKL2_PEK(p, "template");
        Skl2KernelDef *k = parse_kernel(p, attrs, 1, 0);
        if (skl2_map_has(&u->templates, k->name)) {
            skl2_map_free(seen_k);
            SKL2_CFAIL(p, "E_DUP_DEF", k->line, "duplicate template definition '%s'", k->name);
        }
        skl2_map_set(&u->templates, k->name, k);
    } else if (skl2_streq(kw, "instantiate")) {
        Skl2InstDef *inst = parse_instantiate(p);
        reg_unique_kern(p, seen_k, inst->name, inst->line);
        skl2_vec_push(&u->instantiations, inst);
    } else if (skl2_pipe_has("|kernel|private|", kw)) {
        int32_t is_priv = SKL2_PMK(p, "private");
        Skl2KernelDef *k = parse_kernel(p, attrs, 0, is_priv);
        reg_unique_kern(p, seen_k, k->name, k->line);
        skl2_vec_push(&u->kernels, k);
    } else {
        skl2_map_free(seen_k);
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "unexpected top-level token '%s'", kw);
    }
}

Skl2Unit *skl2_parse_slice(Skl2Arena *a, Skl2Err *err, Skl2SrcSlice src, sk_ch *file) {
    size_t tok_count = 0u;
    Skl2Tok *toks = skl2_tokenize_slice(a, err, src, file, &tok_count);
    Skl2Parser p = { a, err, toks, tok_count, 0u, file, 0u };
    Skl2Unit *u = ARENA_NEW(a, Skl2Unit);
    Skl2Map seen_k;
    skl2_map_init(&seen_k);
    while (skl2_p_cur(&p)->kind != TOK_EOF) {
        Skl2Attr attrs = parse_attrs(&p);
        sk_ct8 *t = skl2_p_cur(&p);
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

Skl2Unit *skl2_parse_file(Skl2Arena *a, Skl2Err *err, sk_ch *src, sk_ch *file) {
    return skl2_parse_slice(a, err, (Skl2SrcSlice){ src, strlen(src) }, file);
}

static void dir_of_path(sk_ch *path, char *out, size_t cap) {
    sk_ch *slash = strrchr(path, '/');
    if (!slash) {
        snprintf(out, cap, ".");
        return;
    }
    size_t len = (size_t)(slash - path);
    if (!len) {
        len = 1u;
    }
    if (len >= cap) {
        len = cap - 1u;
    }
    memcpy(out, path, len);
    out[len] = '\0';
}

static int32_t has_skl2_ext(sk_ch *p) {
    size_t n = strlen(p);
    return n > 5u && skl2_streq(p + n - 5u, ".skl2");
}

static int32_t path_under_root(sk_ch *rp, sk_ch *root) {
    char rroot[SKL2_PATH_CAP];
    if (!root || realpath(root, rroot) == NULL)
        return 0;
    size_t rl = strlen(rroot);
    while (rl > 1u && rroot[rl - 1u] == '/') {
        rroot[--rl] = '\0';
    }
    if (rl == 1u && rroot[0] == '/')
        return rp[0] == '/';
    return !strncmp(rp, rroot, rl) && rp[rl] == '/';
}

static int32_t import_root_allowed(const Skl2LoadCtx *ctx, sk_ch *rp) {
    if (!ctx || !ctx->roots || ctx->root_count == 0u)
        return 0;
    for (size_t i = 0u; i < ctx->root_count; ++i) {
        if (path_under_root(rp, ctx->roots[i]))
            return 1;
    }
    return 0;
}

static int32_t try_resolve_file(sk_ch *cand, char *out, char *id_out) {
    struct stat st;
    char resolved[SKL2_PATH_CAP];
    if (stat(cand, &st) != 0 || !S_ISREG(st.st_mode) || realpath(cand, resolved) == NULL)
        return 0;
    sk_ch *rp = resolved;
    if (!has_skl2_ext(rp))
        return 0;
    int32_t nw = snprintf(out, SKL2_PATH_CAP, "%s", rp);
    if (nw < 0 || (size_t)nw >= (size_t)SKL2_PATH_CAP)
        return 0;
    int32_t ni = 0;
    if (st.st_ino) {
        ni = snprintf(id_out, 128u, "dev:%" PRIu64 ":ino:%" PRIu64, (uint64_t)st.st_dev, (uint64_t)st.st_ino);
    } else {
        ni = snprintf(id_out, 128u, "path:%s", out);
    }
    return ni >= 0 && (size_t)ni < 128u;
}

static int32_t try_resolve_joined(
    const Skl2LoadCtx *rctx, sk_ch *dir, sk_ch *rel, char *out, char *id_out) {
    char cand[SKL2_PATH_CAP];
    int32_t n = snprintf(cand, sizeof(cand), "%s/%s", dir, rel);
    if (n < 0 || (size_t)n >= sizeof(cand) || !try_resolve_file(cand, out, id_out))
        return 0;
    return !rctx || import_root_allowed(rctx, out);
}

static int32_t resolve_import_path(const Skl2LoadCtx *ctx, const Skl2ImportLoc *loc, char *out, char *id_out) {
    int32_t is_imp = loc->from_dir != NULL;
    if (!is_imp && try_resolve_file(loc->path, out, id_out))
        return 1;
    if (loc->path[0] == '/')
        return is_imp && try_resolve_file(loc->path, out, id_out) && import_root_allowed(ctx, out);
    if (is_imp && try_resolve_joined(ctx, loc->from_dir, loc->path, out, id_out))
        return 1;
    const Skl2LoadCtx *rctx = is_imp ? ctx : NULL;
    for (size_t i = 0u; i < ctx->root_count; ++i) {
        if (ctx->roots[i] != NULL && try_resolve_joined(rctx, ctx->roots[i], loc->path, out, id_out))
            return 1;
    }
    return 0;
}

typedef struct Skl2FileLocHdr {
    sk_ch *name, *file;
    int32_t line;
} Skl2FileLocHdr;

static void merge_named_map(Skl2Err *err, Skl2Map *dst, sk_ct5 *src, sk_ch *kind, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        sk_ch *nm = src->order[i];
        sk_cu8 *obj = skl2_map_get(src, nm);
        if (skl2_map_has(dst, nm)) {
            sk_ch *f = *(sk_ch *const *)(obj + file_off);
            int32_t ln = *(sk_ci32 *)(obj + file_off + sizeof(sk_ch *));
            skl2_fail(err, "E_DUP_DEF", f, ln, "duplicate %s definition '%s'", kind, nm);
        }
        skl2_map_set(dst, nm, (void *)obj);
    }
}

static void merge_ver_table(Skl2LoadCtx *ctx, Skl2Map *dst, sk_ct5 *src, sk_ch *kind, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        sk_ch *k = src->order[i];
        sk_ct5 *sv = skl2_map_get(src, k);
        Skl2Map *dv = skl2_get_ver_map(ctx->a, dst, k);
        for (size_t j = 0u; j < sv->len; ++j) {
            sk_ch *v = sv->order[j];
            sk_cu8 *obj = skl2_map_get(sv, v);
            if (skl2_map_has(dv, v)) {
                sk_ch *f = *(sk_ch *const *)(obj + file_off);
                int32_t ln = *(sk_ci32 *)(obj + file_off + sizeof(sk_ch *));
                skl2_fail(ctx->err, "E_DUP_DEF", f, ln, "duplicate %s definition %s@%s", kind, k, v);
            }
            skl2_map_set(dv, v, (void *)obj);
        }
    }
}

static void merge_kern_vec(Skl2LoadCtx *ctx, Skl2Vec *dst, sk_ct3 *src, size_t name_off, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        uint8_t *obj = (uint8_t *)src->items[i];
        sk_ch *nm = *(sk_ch *const *)(obj + name_off);
        if (skl2_map_has(ctx->seen_k, nm)) {
            sk_ch *f = *(sk_ch *const *)(obj + file_off);
            int32_t ln = *(sk_ci32 *)(obj + file_off + sizeof(sk_ch *));
            skl2_fail(ctx->err, "E_DUP_DEF", f, ln, "duplicate kernel definition '%s'", nm);
        }
        skl2_map_set(ctx->seen_k, nm, (void *)1);
        skl2_vec_push(dst, obj);
    }
}

static void merge_unit_defs(Skl2LoadCtx *ctx, Skl2Unit *u) {
    Skl2Unit *m = ctx->merged;
    for (size_t i = 0u; i < u->uses.len; ++i)
        skl2_vec_push(&m->uses, u->uses.items[i]);
    for (size_t i = 0u; i < u->consts.len; ++i) {
        sk_ch *nm = u->consts.order[i];
        Skl2ConstDef *cv = skl2_map_get(&u->consts, nm);
        Skl2ConstDef *ex = skl2_map_get(&m->consts, nm);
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
    if (skl2_map_has(ctx->visited, file_id))
        return;
    sk_ch *resolved = skl2_arena_strdup(ctx->a, resolved_buf);
    skl2_map_set(ctx->visited, skl2_arena_strdup(ctx->a, file_id), (void *)1);
    size_t src_len = 0u;
    char *src = skl2_read_file(resolved, &src_len);
    if (!src) {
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

static size_t seed_entry_roots(Skl2Arena *a, sk_ch *const *paths, size_t count, sk_ch ***out_roots) {
    sk_ch **seeded = skl2_arena_alloc(a, (count ? count : 1u) * sizeof(sk_ch *));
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

Skl2Unit *skl2_load_unit_req(Skl2Arena *a, Skl2Err *err, sk_ct42 *req) {
    sk_ch **paths = req->paths;
    size_t path_count = req->path_count;
    sk_ch **roots = req->roots;
    size_t root_count = req->root_count;
    if ((!roots || root_count == 0u) && path_count > 0u) {
        root_count = seed_entry_roots(a, paths, path_count, &roots);
    }
    Skl2Unit *merged = ARENA_NEW(a, Skl2Unit);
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
