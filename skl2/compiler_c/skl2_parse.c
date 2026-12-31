#include "skl2_parse_priv.h"
#include <sys/stat.h>
#include <unistd.h>

static sk_stp parse_stmt(sk_skl2parser_p);
static sk_stp parse_if(sk_skl2parser_p);

void skl2_p_enter(sk_skl2parser_p p, int32_t ln) {
    if (++p->depth > SKL2_MAX_AST_DEPTH)
        SKL2_CFAIL(p, "E_COMPLEXITY", ln, "AST nesting exceeds 128 levels");
}

void skl2_p_leave(sk_skl2parser_p p) {
    p->depth--;
}

static Skl2StmtList parse_block(sk_skl2parser_p p) {
    sk_ctkp bt = SKL2_PE1(p, "{");
    skl2_p_enter(p, bt->line);
    Skl2StmtList stmts;
    SK_ZERO(stmts);
    while (!skl2_p_is(p, TOK_OP1, "}"))
        skl2_stmt_list_push(&stmts, parse_stmt(p));
    SKL2_PE1(p, "}");
    skl2_p_leave(p);
    return stmts;
}

static void parse_cluster_attr(sk_skl2parser_p p, int32_t ln, sk_vcp args, Skl2Attr *attrs) {
    int32_t ok = args->len == 3u;
    for (size_t i = 0u; ok && i < 3u; ++i) {
        sk_cstr s = (sk_cstr)args->items[i];
        sk_str end = NULL;
        uint64_t cv = (s[0] != '\0' && isdigit((uint8_t)s[0])) ? strtoul(s, &end, 10) : 0ul;
        if (!end || *end != '\0' || cv == 0ul || cv > 16ul)
            ok = 0;
        else
            attrs->cluster[i] = (int32_t)cv;
    }
    if (!ok) {
        skl2_vec_free(args);
        SKL2_CFAIL(p, "E_ATTR", ln, "@cluster expects 3 dimensions in 1..16");
    }
    attrs->has_cluster = 1;
}

static void parse_attr_args(sk_skl2parser_p p, sk_ctkp at, int32_t kind, Skl2Attr *attrs) {
    Skl2Vec args;
    skl2_vec_init(&args);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            SK_VP(args, (sk_vp)skl2_p_eat_any(p)->val);
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    if (kind <= 2) {
        SK_VF(args);
        SKL2_CFAIL(p, "E_ATTR", at->line, "attribute @%s takes no arguments", at->val);
    }
    if (kind == 3)
        parse_cluster_attr(p, at->line, &args, attrs);
    else if (args.len != 1u) {
        size_t n = args.len;
        SK_VF(args);
        SKL2_CFAIL(p, "E_ATTR", at->line, "@concept expects 1 argument, got %zu", n);
    }
    else
        attrs->concept_name = (sk_cstr)args.items[0];
    SK_VF(args);
}

static int32_t classify_attr_name(sk_cstr name) {
    if (skl2_streq(name, "pdl"))
        return 1;
    if (skl2_streq(name, "export"))
        return 2;
    if (skl2_streq(name, "cluster"))
        return 3;
    return skl2_streq(name, "concept") ? 4 : 0;
}


static sk_stp parse_if(sk_skl2parser_p p) {
    sk_ctkp t = SKL2_PEK(p, "if");
    skl2_p_enter(p, t->line);
    int32_t is_ce = SKL2_PMK(p, "constexpr");
    SKL2_PE1(p, "(");
    sk_exp cond = skl2_parse_expr(p);
    SKL2_PE1(p, ")");
    sk_stp st = SK_NST(p, is_ce ? STMT_IF_CONSTEXPR : STMT_IF, t->line);
    st->e1 = cond;
    st->body = parse_block(p);
    if (SKL2_PMK(p, "else")) {
        if (skl2_p_is(p, TOK_KW, ("if")))
            skl2_stmt_list_push(&st->else_body, parse_if(p));
        else
            st->else_body = parse_block(p);
    }
    skl2_p_leave(p);
    return st;
}

static int32_t is_asg_op(sk_cstr val) {
    static sk_ch *const kAsgOps[] = { "=", "+=", "-=", "*=", "&=", "|=" };
    return skl2_str_in_list(val, kAsgOps, 6u);
}

static sk_stp parse_reg_decl(sk_skl2parser_p p, int32_t ln) {
    sk_ch *storage = SKL2_PEK(p, NULL)->val, *vtype = SK_PEAT0(p, TOK_TYPE)->val;
    sk_cstr name = SK_PEID(p)->val;
    int32_t is_arr = SKL2_PM1(p, "[");
    sk_stp st = SK_NST(p, is_arr ? STMT_REG_ARRAY : STMT_DECL, ln);
    st->storage = storage;
    st->vtype = vtype;
    st->name = name;
    if (is_arr) {
        st->e1 = skl2_parse_expr(p);
        SKL2_PE1(p, "]");
    }
    else
        st->e1 = SKL2_PM1(p, "=") ? skl2_parse_expr(p) : NULL;
    SKL2_PE1(p, ";");
    return st;
}

static sk_stp parse_for_stmt(sk_skl2parser_p p, int32_t ln) {
    int32_t is_pipe = SKL2_PMK(p, "pipeline");
    sk_exp stages = NULL;
    if (is_pipe && SKL2_PM1(p, "(")) {
        stages = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
    }
    SKL2_PEK(p, "for");
    SKL2_PE1(p, "(");
    sk_cstr storage = "reg";
    sk_ctkp ct = skl2_p_cur(p);
    if (ct->kind == TOK_KW && (skl2_pipe_has("|reg|ureg|", ct->val)))
        storage = SKL2_PEK(p, NULL)->val;
    sk_stp st = SK_NST(p, is_pipe ? STMT_PIPELINE_FOR : STMT_FOR, ln);
    st->storage = storage;
    st->vtype = SK_PEAT0(p, TOK_TYPE)->val;
    st->name = SK_PEID(p)->val;
    SKL2_PE1(p, "=");
    st->e1 = skl2_parse_expr(p);
    SKL2_PE1(p, ";");
    st->e2 = skl2_parse_expr(p);
    SKL2_PE1(p, ";");
    sk_stp step = SK_NST(p, STMT_ASSIGN, ln);
    step->e1 = skl2_parse_expr(p);
    sk_ctkp sopt = skl2_p_eat_any(p);
    if (!is_asg_op(sopt->val))
        SKL2_CFAIL(p, "E_SYNTAX", sopt->line,
            "expected assignment operator in for step, got '%s'", sopt->val);
    step->op = sopt->val;
    step->e2 = skl2_parse_expr(p);
    SKL2_PE1(p, ")");
    st->e3 = stages;
    st->step = step;
    st->body = parse_block(p);
    return st;
}

static sk_stp parse_shared_or_loop(sk_skl2parser_p p, sk_ctkp t) {
    int32_t ln = t->line;
    if (SKL2_PMK(p, "shared")) {
        sk_stp st = SK_NST(p, STMT_SHARED, ln);
        st->vtype = SK_PEAT0(p, TOK_TYPE)->val;
        st->name = SK_PEID(p)->val;
        SKL2_PE1(p, "[");
        st->e1 = skl2_parse_expr(p);
        SKL2_PE1(p, "]");
        SKL2_PE1(p, ";");
        return st;
    }
    if (SKL2_PMK(p, "while")) {
        sk_stp st = SK_NST(p, STMT_WHILE, ln);
        SKL2_PE1(p, "(");
        st->e1 = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
        st->body = parse_block(p);
        return st;
    }
    if (SKL2_PMK(p, "unroll")) {
        sk_stp st = SK_NST(p, STMT_UNROLL, ln);
        SKL2_PE1(p, "(");
        st->name = SK_PEID(p)->val;
        SKL2_PE1(p, "=");
        st->e1 = skl2_parse_expr(p);
        SK_PEAT0(p, TOK_DOTDOT);
        st->e2 = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
        st->body = parse_block(p);
        return st;
    }
    return NULL;
}

static sk_stp parse_stmt(sk_skl2parser_p p) {
    sk_ctkp t = skl2_p_cur(p);
    int32_t ln = t->line;
    sk_stp sl = parse_shared_or_loop(p, t);
    if (sl)
        return sl;
    if (t->kind == TOK_KW && (skl2_pipe_has("|reg|ureg|", t->val)))
        return parse_reg_decl(p, ln);
    if (SKL2_PMK(p, "return")) {
        SKL2_PE1(p, ";");
        return SK_NST(p, STMT_RETURN, ln);
    }
    if (SKL2_PMK(p, "break")) {
        SKL2_PE1(p, ";");
        return SK_NST(p, STMT_BREAK, ln);
    }
    if (skl2_p_is(p, TOK_KW, ("if")))
        return parse_if(p);
    if (t->kind == TOK_KW && (skl2_pipe_has("|for|pipeline|", t->val)))
        return parse_for_stmt(p, ln);
    sk_exp lhs = skl2_parse_expr(p);
    sk_ctkp nt = skl2_p_cur(p);
    if ((nt->kind == TOK_OP1 || nt->kind == TOK_OP2) && is_asg_op(nt->val)) {
        sk_stp st = SK_NST(p, STMT_ASSIGN, ln);
        st->op = skl2_p_eat_any(p)->val;
        st->e1 = lhs;
        st->e2 = skl2_parse_expr(p);
        SKL2_PE1(p, ";");
        return st;
    }
    SKL2_PE1(p, ";");
    sk_stp st = SK_NST(p, STMT_EXPR, ln);
    st->e1 = lhs;
    return st;
}

static sk_mdp parse_macro(sk_skl2parser_p p, Skl2Attr attrs) {
    sk_ctkp t = SKL2_PEK(p, "macro");
    sk_mdp m = ARENA_NEW(p->a, Skl2MacroDef);
    m->name = SK_PEID(p)->val;
    SKL2_PE1(p, "(");
    Skl2Vec params;
    skl2_vec_init(&params);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            SK_VP(params, (sk_vp)SK_PEID(p)->val);
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    m->params = (sk_cstrp)skl2_copy_ptrs(p->a, &params, &m->param_count);
    m->body = parse_block(p);
    m->attrs = attrs;
    m->file = p->file;
    m->line = t->line;
    return m;
}

static Skl2InstDef *parse_instantiate(sk_skl2parser_p p) {
    sk_ctkp t = SKL2_PEK(p, "instantiate");
    Skl2InstDef *inst = ARENA_NEW(p->a, Skl2InstDef);
    inst->tpl_name = SK_PEID(p)->val;
    Skl2Vec targs;
    skl2_vec_init(&targs);
    if (SKL2_PM1(p, "<")) {
        if (!skl2_p_is(p, TOK_OP1, ">")) {
            do {
                SK_VP(targs, skl2_parse_bin(p, 7));
            } while (SKL2_PM1(p, ","));
        }
        SKL2_PE1(p, ">");
    }
    SKL2_PEK(p, "as");
    inst->name = SK_PEID(p)->val;
    SKL2_PE1(p, ";");
    inst->args = (sk_expp)skl2_copy_ptrs(p->a, &targs, &inst->arg_count);
    inst->file = p->file;
    inst->line = t->line;
    return inst;
}

static Skl2ParamDef *parse_one_kparam(sk_skl2parser_p p) {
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
        pd->name = SK_PEID(p)->val;
        pd->type = "blob";
        pd->is_blob = 1;
    } else {
        int32_t is_global = SKL2_PMK(p, "global");
        pd->type = SK_PEAT0(p, TOK_TYPE)->val;
        pd->is_ptr = SKL2_PM1(p, "*") || is_global;
        pd->name = SK_PEID(p)->val;
    }
    return pd;
}

static sk_kdp parse_kernel(sk_skl2parser_p p, Skl2Attr attrs, int32_t is_template, int32_t is_private) {
    sk_ctkp t = SKL2_PEK(p, "kernel");
    sk_kdp k = ARENA_NEW(p->a, Skl2KernelDef);
    SKL2_PE1(p, "[");
    k->block_expr = skl2_parse_expr(p);
    SKL2_PE1(p, ",");
    k->regs_expr = skl2_parse_expr(p);
    SKL2_PE1(p, "]");
    k->name = SK_PEID(p)->val;
    Skl2Vec tparams, params;
    skl2_vec_init(&tparams);
    skl2_vec_init(&params);
    if (is_template) {
        SKL2_PE1(p, "<");
        do {
            SK_VP(tparams, (sk_vp)SK_PEID(p)->val);
        } while (SKL2_PM1(p, ","));
        SKL2_PE1(p, ">");
    }
    SKL2_PE1(p, "(");
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            SK_VP(params, parse_one_kparam(p));
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    k->tparams = (sk_cstrp)skl2_copy_ptrs(p->a, &tparams, &k->tparam_count);
    k->params = (Skl2ParamDef *)skl2_copy_structs(p->a, &params, sizeof(Skl2ParamDef), &k->param_count);
    k->body = parse_block(p);
    k->attrs = attrs;
    k->is_template = is_template;
    k->is_private = is_private;
    k->file = p->file;
    k->line = t->line;
    return k;
}

sk_mpp skl2_get_ver_map(sk_arp a, sk_mpp table, sk_cstr name) {
    sk_mpp vers = skl2_map_get(table, name);
    if (!vers) {
        vers = ARENA_NEW(a, Skl2Map);
        skl2_map_set(table, name, vers);
    }
    return vers;
}

static void parse_top_prim_or_model(sk_skl2parser_p p, sk_unp u, sk_mpp seen_k, sk_ctkp t) {
    int32_t line_ = t->line;
    sk_cstr kw = t->val;
    int32_t is_model = skl2_streq(kw, "model");
    SKL2_PEK(p, kw);
    sk_ch *nm = NULL, *ver = NULL;
    skl2_parse_versioned_ref(p, &nm, &ver);
    if (skl2_streq(ver, "latest"))
        ver = "v1";
    sk_mpp vers = skl2_get_ver_map(p->a, is_model ? &u->models : &u->primitives, nm);
    if (skl2_map_has(vers, ver)) {
        skl2_map_free(seen_k);
        SKL2_CFAIL(p, "E_DUP_DEF", line_, "duplicate %s definition %s@%s", kw, nm, ver);
    }
    sk_ch *parent = NULL, *parent_ver = "latest";
    if (is_model && SKL2_PMK(p, "extends"))
        skl2_parse_versioned_ref(p, &parent, &parent_ver);
    sk_kbp blk = skl2_parse_kv_block(p);
    blk->file = p->file;
    blk->line = line_;
    if (is_model) {
        Skl2ModelDef *md = ARENA_NEW(p->a, Skl2ModelDef);
        *md = (Skl2ModelDef){ nm, ver, parent, parent_ver, blk, p->file, line_ };
        skl2_map_set(vers, ver, md);
    } else {
        sk_pdp pd = ARENA_NEW(p->a, Skl2PrimDef);
        *pd = (Skl2PrimDef){ nm, ver, blk, p->file, line_ };
        skl2_map_set(vers, ver, pd);
    }
}

static int32_t parse_top_imp_or_use(sk_skl2parser_p p, sk_unp u, sk_ctkp t) {
    if (skl2_streq(t->val, "import")) {
        SKL2_PEK(p, "import");
        Skl2Import *imp = ARENA_NEW(p->a, Skl2Import);
        imp->path = skl2_unquote_tok(p->a, SK_PEAT0(p, TOK_STRING)->val);
        imp->line = t->line;
        SKL2_PE1(p, ";");
        SK_VP(u->imports, imp);
        return 1;
    }
    if (skl2_streq(t->val, "use")) {
        SKL2_PEK(p, "use");
        Skl2UseDef *ud = ARENA_NEW(p->a, Skl2UseDef);
        skl2_parse_versioned_ref(p, &ud->ref, &ud->version);
        SKL2_PE1(p, ";");
        ud->file = p->file;
        ud->line = t->line;
        SK_VP(u->uses, ud);
        return 1;
    }
    return 0;
}

static int32_t parse_top_meta_decl(sk_skl2parser_p p, sk_unp u, sk_mpp seen_k, sk_ctkp t) {
    int32_t line_ = t->line;
    sk_cstr kw = t->val;
    if (parse_top_imp_or_use(p, u, t))
        return 1;
    if (skl2_streq(kw, "const")) {
        SKL2_PEK(p, "const");
        sk_cstr name = SK_PEID(p)->val;
        if (SK_MH(u->consts, name)) {
            skl2_map_free(seen_k);
            SKL2_CFAIL(p, "E_DUP_DEF", line_, "duplicate const definition '%s'", name);
        }
        SKL2_PE1(p, "=");
        Skl2ConstDef *cd = ARENA_NEW(p->a, Skl2ConstDef);
        cd->name = name;
        cd->expr = skl2_parse_expr(p);
        cd->file = p->file;
        cd->line = line_;
        SKL2_PE1(p, ";");
        SK_MS(u->consts, name, cd);
        return 1;
    }
    if (skl2_pipe_has("|codec|epilogue|", kw) || skl2_streq(kw, "concept")) {
        SKL2_PEK(p, kw);
        sk_cstr name = skl2_p_eat_word(p)->val;
        sk_mpp dst = &u->concepts;
        if (skl2_streq(kw, "codec"))
            dst = &u->codecs;
        if (skl2_streq(kw, "epilogue"))
            dst = &u->epilogues;
        if (skl2_map_has(dst, name)) {
            skl2_map_free(seen_k);
            SKL2_CFAIL(p, "E_DUP_DEF", line_, "duplicate %s definition '%s'", kw, name);
        }
        sk_kbp blk = skl2_parse_kv_block(p);
        blk->file = p->file;
        blk->line = line_;
        skl2_map_set(dst, name, blk);
        return 1;
    }
    return 0;
}

static void reg_unique_kern(sk_skl2parser_p p, sk_mpp seen_k, sk_cstr nm, int32_t line) {
    if (skl2_map_has(seen_k, nm)) {
        skl2_map_free(seen_k);
        SKL2_CFAIL(p, "E_DUP_DEF", line, "duplicate kernel definition '%s'", nm);
    }
    skl2_map_set(seen_k, nm, (sk_vp)1);
}

static void parse_top_code_decl(sk_skl2parser_p p, sk_unp u, sk_mpp seen_k, Skl2Attr attrs, sk_ctkp t) {
    sk_cstr kw = t->val;
    if (skl2_pipe_has("|primitive|model|", kw))
        parse_top_prim_or_model(p, u, seen_k, t);
    else if (skl2_streq(kw, "macro")) {
        sk_mdp m = parse_macro(p, attrs);
        if (SK_MH(u->macros, m->name)) {
            skl2_map_free(seen_k);
            SKL2_CFAIL(p, "E_DUP_DEF", m->line, "duplicate macro definition '%s'", m->name);
        }
        SK_MS(u->macros, m->name, m);
    } else if (skl2_streq(kw, "template")) {
        SKL2_PEK(p, "template");
        sk_kdp k = parse_kernel(p, attrs, 1, 0);
        if (SK_MH(u->templates, k->name)) {
            skl2_map_free(seen_k);
            SKL2_CFAIL(p, "E_DUP_DEF", k->line, "duplicate template definition '%s'", k->name);
        }
        SK_MS(u->templates, k->name, k);
    } else if (skl2_streq(kw, "instantiate")) {
        Skl2InstDef *inst = parse_instantiate(p);
        reg_unique_kern(p, seen_k, inst->name, inst->line);
        SK_VP(u->instantiations, inst);
    } else if (skl2_pipe_has("|kernel|private|", kw)) {
        sk_kdp k = parse_kernel(p, attrs, 0, SKL2_PMK(p, "private"));
        reg_unique_kern(p, seen_k, k->name, k->line);
        SK_VP(u->kernels, k);
    } else {
        skl2_map_free(seen_k);
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "unexpected top-level token '%s'", kw);
    }
}

sk_unp skl2_parse_slice(sk_arp a, sk_erp err, Skl2SrcSlice src, sk_cstr file) {
    size_t tok_count = 0u;
    Skl2Parser p = { a, err, skl2_tokenize_slice(a, err, src, file, &tok_count), tok_count, 0u, file, 0u };
    sk_unp u = ARENA_NEW(a, Skl2Unit);
    Skl2Map seen_k;
    SK_MI(seen_k);
    while (skl2_p_cur(&p)->kind != TOK_EOF) {
        Skl2Attr attrs_;
        SK_ZERO(attrs_);
        while (SKL2_PM1(&p, "@")) {
            sk_ctkp at = skl2_p_eat_word(&p);
            int32_t kind_ = classify_attr_name(at->val);
            if (!kind_)
                SKL2_CFAIL(&p, "E_ATTR", at->line,
                    "unknown attribute @%s (allowed: cluster, concept, export, pdl)", at->val);
            if (SKL2_PM1(&p, "("))
                parse_attr_args(&p, at, kind_, &attrs_);
            else if (kind_ >= 3)
                SKL2_CFAIL(&p, "E_ATTR", at->line, "attribute @%s requires arguments", at->val);
            else if (kind_ == 1)
                attrs_.has_pdl = 1;
            else
                attrs_.has_export = 1;
        }
        Skl2Attr attrs = attrs_;
        sk_ctkp t = skl2_p_cur(&p);
        if (t->kind != TOK_KW) {
            SK_MF(seen_k);
            skl2_fail(err, "E_SYNTAX", file, t->line, "unexpected top-level token '%s'", t->val);
        }
        if (!parse_top_meta_decl(&p, u, &seen_k, t))
            parse_top_code_decl(&p, u, &seen_k, attrs, t);
    }
    SK_MF(seen_k);
    return u;
}

sk_unp skl2_parse_file(sk_arp a, sk_erp err, sk_cstr src, sk_cstr file) {
    return skl2_parse_slice(a, err, (Skl2SrcSlice){ src, strlen(src) }, file);
}

static void dir_of_path(sk_cstr path, sk_str out, size_t cap) {
    sk_cstr slash = strrchr(path, '/');
    if (!slash) {
        snprintf(out, cap, ".");
        return;
    }
    size_t len = SK_SZ(slash - path);
    if (!len)
        len = 1u;
    if (len >= cap)
        len = cap - 1u;
    memcpy(out, path, len);
    out[len] = '\0';
}


static int32_t path_under_root(sk_cstr rp, sk_cstr root) {
    char rroot[SKL2_PATH_CAP];
    if (!root || realpath(root, rroot) == NULL)
        return 0;
    size_t rl = strlen(rroot);
    while (rl > 1u && rroot[rl - 1u] == '/')
        rroot[--rl] = '\0';
    return (rl == 1u && rroot[0] == '/') ? rp[0] == '/' : !strncmp(rp, rroot, rl) && rp[rl] == '/';
}

static int32_t import_root_allowed(const Skl2LoadCtx *ctx, sk_cstr rp) {
    if (!ctx || !ctx->roots || !ctx->root_count)
        return 0;
    for (size_t i = 0u; i < ctx->root_count; ++i) {
        if (path_under_root(rp, ctx->roots[i]))
            return 1;
    }
    return 0;
}

static int32_t try_resolve_file(sk_cstr cand, sk_str out, sk_str id_out) {
    struct stat st;
    char resolved[SKL2_PATH_CAP];
    if (stat(cand, &st) != 0 || !S_ISREG(st.st_mode) || realpath(cand, resolved) == NULL)
        return 0;
    sk_cstr rp = resolved;
    if (!((strlen(rp)) > 5u && skl2_streq(rp + (strlen(rp)) - 5u, ".skl2")))
        return 0;
    int32_t nw = snprintf(out, SKL2_PATH_CAP, "%s", rp), ni = 0;
    if (nw < 0 || (size_t)nw >= (size_t)SKL2_PATH_CAP)
        return 0;
    if (st.st_ino)
        ni = snprintf(id_out, 128u, "dev:%" PRIu64 ":ino:%" PRIu64, (uint64_t)st.st_dev, (uint64_t)st.st_ino);
    else
        ni = snprintf(id_out, 128u, "path:%s", out);
    return ni >= 0 && (size_t)ni < 128u;
}

static int32_t try_resolve_joined(
    const Skl2LoadCtx *rctx, sk_cstr dir, sk_cstr rel, sk_str out, sk_str id_out) {
    char cand[SKL2_PATH_CAP];
    int32_t n = snprintf(cand, sizeof cand, "%s/%s", dir, rel);
    return (n < 0 || (size_t)n >= sizeof cand || !try_resolve_file(cand, out, id_out)) ? 0 : !rctx
        || import_root_allowed(rctx, out);
}

static int32_t resolve_import_path(const Skl2LoadCtx *ctx, const Skl2ImportLoc *loc, sk_str out, sk_str id_out) {
    sk_cstr path_ = loc->path;
    int32_t is_imp = loc->from_dir != NULL;
    if (!is_imp && try_resolve_file(path_, out, id_out))
        return 1;
    if (path_[0] == '/')
        return is_imp && try_resolve_file(path_, out, id_out) && import_root_allowed(ctx, out);
    if (is_imp && try_resolve_joined(ctx, loc->from_dir, path_, out, id_out))
        return 1;
    const Skl2LoadCtx *rctx = is_imp ? ctx : NULL;
    for (size_t i = 0u; i < ctx->root_count; ++i) {
        if (ctx->roots[i] && try_resolve_joined(rctx, ctx->roots[i], path_, out, id_out))
            return 1;
    }
    return 0;
}


static void merge_named_map(sk_erp err, sk_mpp dst, sk_cmpp src, sk_cstr kind, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        sk_cstr nm = src->order[i];
        sk_cu8p obj = skl2_map_get(src, nm);
        if (skl2_map_has(dst, nm)) {
            sk_cstr f = *(sk_ch *const *)(obj + file_off);
            int32_t ln = *(sk_ci32p)(obj + file_off + sizeof(sk_cstr));
            skl2_fail(err, "E_DUP_DEF", f, ln, "duplicate %s definition '%s'", kind, nm);
        }
        skl2_map_set(dst, nm, (sk_vp)obj);
    }
}

static void merge_ver_table(Skl2LoadCtx *ctx, sk_mpp dst, sk_cmpp src, sk_cstr kind, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        sk_cstr k = src->order[i];
        sk_cmpp sv = skl2_map_get(src, k);
        sk_mpp dv = skl2_get_ver_map(ctx->a, dst, k);
        for (size_t j = 0u; j < sv->len; ++j) {
            sk_cstr v = sv->order[j];
            sk_cu8p obj = skl2_map_get(sv, v);
            if (skl2_map_has(dv, v)) {
                sk_cstr f = *(sk_ch *const *)(obj + file_off);
                int32_t ln = *(sk_ci32p)(obj + file_off + sizeof(sk_cstr));
                skl2_fail(ctx->err, "E_DUP_DEF", f, ln, "duplicate %s definition %s@%s", kind, k, v);
            }
            skl2_map_set(dv, v, (sk_vp)obj);
        }
    }
}

static void merge_kern_vec(Skl2LoadCtx *ctx, sk_vcp dst, sk_cvcp src, size_t name_off, size_t file_off) {
    for (size_t i = 0u; i < src->len; ++i) {
        sk_u8p obj = (sk_u8p)src->items[i];
        sk_cstr nm = *(sk_ch *const *)(obj + name_off);
        if (skl2_map_has(ctx->seen_k, nm)) {
            sk_cstr f = *(sk_ch *const *)(obj + file_off);
            int32_t ln = *(sk_ci32p)(obj + file_off + sizeof(sk_cstr));
            skl2_fail(ctx->err, "E_DUP_DEF", f, ln, "duplicate kernel definition '%s'", nm);
        }
        skl2_map_set(ctx->seen_k, nm, (sk_vp)1);
        skl2_vec_push(dst, obj);
    }
}

static void merge_unit_defs(Skl2LoadCtx *ctx, sk_unp u) {
    sk_erp err_ = ctx->err;
    sk_unp m = ctx->merged;
    for (size_t i = 0u; i < u->uses.len; ++i)
        SK_VP(m->uses, u->uses.items[i]);
    for (size_t i = 0u; i < u->consts.len; ++i) {
        sk_cstr nm = u->consts.order[i];
        Skl2ConstDef *cv = SK_MG(u->consts, nm);
        Skl2ConstDef *ex = SK_MG(m->consts, nm);
        if (ex && !skl2_expr_equal(ex->expr, cv->expr))
            skl2_fail(err_, "E_DUP_DEF", cv->file, cv->line, "conflicting const definition '%s'", nm);
        SK_MS(m->consts, nm, cv);
    }
    merge_named_map(err_, &m->codecs, &u->codecs, "codec", offsetof(Skl2KvBlock, file));
    merge_named_map(err_, &m->epilogues, &u->epilogues, "epilogue", offsetof(Skl2KvBlock, file));
    merge_named_map(err_, &m->concepts, &u->concepts, "concept", offsetof(Skl2KvBlock, file));
    merge_named_map(err_, &m->macros, &u->macros, "macro", offsetof(Skl2MacroDef, file));
    merge_named_map(err_, &m->templates, &u->templates, "template", offsetof(Skl2KernelDef, file));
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
        (loc->from_dir && !import_root_allowed(ctx, resolved_buf))) {
        skl2_fail(ctx->err, "E_IMPORT", loc->from_file, loc->from_line, "cannot resolve import '%s'", loc->path);
    }
    if (skl2_map_has(ctx->visited, file_id))
        return;
    sk_cstr resolved = skl2_arena_strdup(ctx->a, resolved_buf);
    skl2_map_set(ctx->visited, skl2_arena_strdup(ctx->a, file_id), (sk_vp)1);
    size_t src_len = 0u;
    sk_str src = skl2_read_file(resolved, &src_len);
    if (!src)
        skl2_fail(ctx->err, "E_IMPORT", loc->from_file, loc->from_line, "cannot read file '%s'", resolved);
    sk_unp u = skl2_parse_slice(ctx->a, ctx->err, (Skl2SrcSlice){ src, src_len }, resolved);
    skl2_xfree(src);
    char cur_dir[SKL2_PATH_CAP];
    dir_of_path(resolved, cur_dir, sizeof cur_dir);
    for (size_t i = 0u; i < u->imports.len; ++i) {
        Skl2Import *imp = (Skl2Import *)u->imports.items[i];
        Skl2ImportLoc sub = { imp->path, cur_dir, resolved, imp->line };
        load_one(ctx, &sub);
    }
    SK_VP(ctx->merged->files, (sk_vp)resolved);
    merge_unit_defs(ctx, u);
}


sk_unp skl2_load_unit_req(sk_arp a, sk_erp err, sk_ct42 *req) {
    sk_cstrp paths = req->paths;
    size_t path_count = req->path_count;
    sk_cstrp roots = req->roots;
    size_t root_count = req->root_count;
    if ((!roots || !root_count) && path_count > 0u)
        {
            sk_ch *** out_roots_ = &roots;
            sk_cstrp seeded = skl2_arena_alloc(a, (path_count ? path_count : 1u) * sizeof(sk_cstr));
            size_t n = 0u;
            for (size_t i_ = 0u; i_ < path_count; ++i_) {
                char rp[SKL2_PATH_CAP];
                char dp[SKL2_PATH_CAP];
                if (paths[i_] && realpath(paths[i_], rp) != NULL) {
                    dir_of_path(rp, dp, sizeof dp);
                    seeded[n++] = skl2_arena_strdup(a, dp);
                }
            }
            *out_roots_ = seeded;
            root_count = n;
        }
    sk_unp merged = ARENA_NEW(a, Skl2Unit);
    Skl2Map visited, seen_k;
    SK_MI(visited);
    SK_MI(seen_k);
    Skl2LoadCtx ctx = { a, err, merged, &visited, &seen_k, roots, root_count };
    for (size_t i = 0u; i < path_count; ++i) {
        Skl2ImportLoc loc = { paths[i], NULL, "<cli>", 1 };
        load_one(&ctx, &loc);
    }
    SK_MF(visited);
    SK_MF(seen_k);
    return merged;
}

#include "skl2_parse_expr.h"
