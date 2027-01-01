#include "skl2_parse_priv.h"
#include <float.h>

sk_ctkp skl2_p_cur(sk_skl2parser_p p) {
    size_t idx = p->idx < p->count ? p->idx : (p->count - 1u);
    return &p->toks[idx];
}

int32_t skl2_p_is(sk_skl2parser_p p, Skl2TokKind kind, sk_cstr val) {
    sk_ctkp t = skl2_p_cur(p);
    return (t->kind != kind) ? 0 : !val || skl2_streq(t->val, val);
}

sk_ctkp skl2_p_eat_any(sk_skl2parser_p p) {
    sk_ctkp t = skl2_p_cur(p);
    if (p->idx + 1u < p->count)
        p->idx++;
    return t;
}

sk_ctkp skl2_p_eat(sk_skl2parser_p p, Skl2TokKind kind, sk_cstr val) {
    sk_ctkp t = skl2_p_cur(p);
    if (t->kind != kind)
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "unexpected token '%s'", t->val);
    if (val && !skl2_streq(t->val, val))
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "expected '%s', got '%s'", val, t->val);
    if (p->idx + 1u < p->count)
        p->idx++;
    return t;
}

sk_ctkp skl2_p_eat_word(sk_skl2parser_p p) {
    sk_ctkp t = skl2_p_cur(p);
    if (!((t->kind == TOK_IDENT) || (t->kind == TOK_KW) || (t->kind == TOK_TYPE)))
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "expected identifier, got '%s'", t->val);
    if (p->idx + 1u < p->count)
        p->idx++;
    return t;
}

int32_t skl2_p_match(sk_skl2parser_p p, Skl2TokKind kind, sk_cstr val) {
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
    return (esc == 't') ? '\t' : esc;
}

sk_cstr skl2_unquote_tok(sk_arp a, sk_cstr s) {
    size_t n = strlen(s), w = 0u;
    if (n < 2u || s[0] != '"' || s[n - 1u] != '"')
        return skl2_arena_strdup(a, s);
    sk_str out = skl2_arena_alloc(a, n - 1u);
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

sk_vp skl2_copy_ptrs(sk_arp a, sk_vcp v, sk_szp out_n) {
    sk_vp dst = NULL;
    *out_n = v->len;
    if (v->len > 0u) {
        dst = skl2_arena_alloc(a, v->len * sizeof(sk_vp));
        memcpy(dst, v->items, v->len * sizeof(sk_vp));
    }
    skl2_vec_free(v);
    return dst;
}

sk_vp skl2_copy_structs(sk_arp a, sk_vcp v, size_t sz, sk_szp out_n) {
    sk_u8p dst = NULL;
    *out_n = v->len;
    if (v->len > 0u) {
        dst = skl2_arena_alloc(a, v->len * sz);
        for (size_t i = 0u; i < v->len; ++i)
            memcpy(dst + i * sz, v->items[i], sz);
    }
    skl2_vec_free(v);
    return dst;
}

sk_exp skl2_new_expr(sk_arp a, Skl2ExprKind kind) {
    sk_exp e = ARENA_NEW(a, Skl2Expr);
    e->kind = kind;
    return e;
}

sk_kvp skl2_new_kv(sk_arp a, Skl2KvKind kind) {
    sk_kvp kv = ARENA_NEW(a, Skl2KvVal);
    kv->kind = kind;
    return kv;
}

sk_stp skl2_new_stmt(sk_arp a, Skl2StmtKind kind, int32_t line) {
    sk_stp s = ARENA_NEW(a, Skl2Stmt);
    s->kind = kind;
    s->line = line;
    return s;
}

static int32_t op_in_level(int32_t lvl, sk_cstr op) {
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

static int64_t parse_int_lit_expr(sk_skl2parser_p p, sk_ctkp t, sk_exp e) {
    sk_cstr val_ = t->val;
    size_t n = strlen(val_);
    uint8_t exp_u = 0u;
    if (n > 0u && (val_[n - 1u] == 'u' || val_[n - 1u] == 'U')) {
        n--;
        exp_u = 1u;
    }
    char *buf = skl2_arena_strndup(p->a, val_, n), *end = NULL;
    errno = 0;
    uint64_t uv = strtoull(buf, &end, (t->kind == TOK_HEX ? 16 : 10));
    if (errno == ERANGE || !end || *end != '\0')
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "integer literal out of 64-bit range: '%s'", val_);
    e->is_u64 = uv > (uint64_t)INT64_MAX ? 1u : 0u;
    e->explicit_u = exp_u;
    return (int64_t)uv;
}

static double parse_float_literal(sk_skl2parser_p p, sk_ctkp t) {
    sk_cstr val_ = t->val;
    size_t n = strlen(val_);
    if (n > 0u && (val_[n - 1u] == 'f' || val_[n - 1u] == 'F'))
        n--;
    char *buf = skl2_arena_strndup(p->a, val_, n), *end = NULL;
    errno = 0;
    double dv = strtod(buf, &end);
    if ((!isfinite(dv) || fabs(dv) > (double)FLT_MAX) || !end || *end != '\0')
        SKL2_CFAIL(p, "E_SYNTAX", t->line, "invalid or overflowing float literal: '%s'", val_);
    return dv;
}

static int32_t is_bool_kw(sk_ctkp t) {
    return (t->kind != TOK_KW) ? 0 : skl2_pipe_has("|true|false|", t->val);
}

static sk_exp parse_primary(sk_skl2parser_p p) {
    sk_ctkp t = skl2_p_cur(p);
    if (t->kind == TOK_INT || t->kind == TOK_HEX) {
        skl2_p_eat_any(p);
        sk_exp e = SK_NEX(p, EXPR_INT);
        e->ival = parse_int_lit_expr(p, t, e);
        return e;
    }
    if (t->kind == TOK_FLOAT) {
        skl2_p_eat_any(p);
        sk_exp e = SK_NEX(p, EXPR_FLOAT);
        e->fval = parse_float_literal(p, t);
        return e;
    }
    if (t->kind == TOK_STRING) {
        skl2_p_eat_any(p);
        sk_exp e = SK_NEX(p, EXPR_STR);
        e->sval = skl2_unquote_tok(p->a, t->val);
        return e;
    }
    if (is_bool_kw(t)) {
        skl2_p_eat_any(p);
        sk_exp e = SK_NEX(p, EXPR_INT);
        e->ival = skl2_streq(t->val, "true") ? 1 : 0;
        return e;
    }
    if (t->kind == TOK_IDENT) {
        skl2_p_eat_any(p);
        sk_exp e = SK_NEX(p, EXPR_IDENT);
        e->sval = t->val;
        return e;
    }
    if (SKL2_PM1(p, "(")) {
        sk_exp e = skl2_parse_expr(p);
        SKL2_PE1(p, ")");
        return e;
    }
    SKL2_CFAIL(p, "E_SYNTAX", t->line, "unexpected token in expression: '%s'", t->val);
    return NULL;
}

static sk_exp parse_call_suffix(sk_skl2parser_p p, sk_exp node) {
    Skl2Vec args;
    skl2_vec_init(&args);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            SK_VP(args, skl2_parse_expr(p));
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    if (node->kind != EXPR_IDENT) {
        SK_VF(args);
        SKL2_CFAIL(p, "E_SYNTAX", skl2_p_cur(p)->line, "call target must be identifier");
    }
    sk_exp call = SK_NEX(p, EXPR_CALL);
    call->sval = node->sval;
    call->args = (sk_expp)skl2_copy_ptrs(p->a, &args, &call->arg_count);
    return call;
}


static sk_exp parse_unary(sk_skl2parser_p p) {
    sk_ctkp t = skl2_p_cur(p);
    int32_t is_op = skl2_pipe_has("|-|!|", t->val) || skl2_streq(t->val, "~"), is_un = t->kind == TOK_OP1 && is_op;
    if (is_un) {
        skl2_p_enter(p, t->line);
        skl2_p_eat_any(p);
        sk_exp e = SK_NEX(p, EXPR_UN);
        e->op = t->val;
        e->a = parse_unary(p);
        skl2_p_leave(p);
        return e;
    }
    sk_exp node_ = parse_primary(p);
    uint32_t chain = 0u;
    for (;;) {
        int32_t ln = skl2_p_cur(p)->line;
        if (SKL2_PM1(p, "("))
            node_ = parse_call_suffix(p, node_);
        else if (SKL2_PM1(p, "[")) {
            sk_exp e_ = SK_NEX(p, EXPR_INDEX);
            e_->a = node_;
            e_->b = skl2_parse_expr(p);
            SKL2_PE1(p, "]");
            node_ = e_;
        } else if (SKL2_PM1(p, ".")) {
            sk_exp e_ = SK_NEX(p, EXPR_FIELD);
            e_->a = node_;
            e_->sval = skl2_p_eat_word(p)->val;
            node_ = e_;
        } else
            return node_;
        if (++chain + p->depth > SKL2_MAX_AST_DEPTH)
            SKL2_CFAIL(p, "E_COMPLEXITY", ln, "AST nesting exceeds 128 levels");
    }
}

sk_exp skl2_parse_bin(sk_skl2parser_p p, int32_t lvl) {
    if (lvl >= 10)
        return parse_unary(p);
    sk_exp node = skl2_parse_bin(p, lvl + 1);
    uint32_t chain = 0u;
    for (;;) {
        sk_ctkp ct = skl2_p_cur(p);
        if (!((ct->kind == TOK_OP1) || (ct->kind == TOK_OP2)) || !op_in_level(lvl, ct->val))
            break;
        if (++chain + p->depth > SKL2_MAX_AST_DEPTH)
            SKL2_CFAIL(p, "E_COMPLEXITY", ct->line, "AST nesting exceeds 128 levels");
        sk_exp bin = SK_NEX(p, EXPR_BIN);
        bin->op = skl2_p_eat_any(p)->val;
        bin->a = node;
        bin->b = skl2_parse_bin(p, lvl + 1);
        node = bin;
    }
    return node;
}

sk_exp skl2_parse_expr(sk_skl2parser_p p) {
    skl2_p_enter(p, skl2_p_cur(p)->line);
    sk_exp c = skl2_parse_bin(p, 0);
    if (!SKL2_PM1(p, "?")) {
        skl2_p_leave(p);
        return c;
    }
    sk_exp e = SK_NEX(p, EXPR_TERNARY);
    e->a = c;
    e->b = skl2_parse_expr(p);
    SKL2_PE1(p, ":");
    e->c = skl2_parse_expr(p);
    skl2_p_leave(p);
    return e;
}

sk_cstr skl2_parse_dotted_name(sk_skl2parser_p p) {
    sk_cstr res = skl2_p_eat_word(p)->val;
    while (SKL2_PM1(p, ".") || skl2_p_match(p, TOK_COLON2, NULL))
        res = SKL2_ASPF(p, "%s.%s", res, skl2_p_eat_word(p)->val);
    return res;
}

void skl2_parse_versioned_ref(sk_skl2parser_p p, sk_cstrp out_name, sk_cstrp out_ver) {
    *out_name = skl2_parse_dotted_name(p);
    *out_ver = SKL2_PM1(p, "@") ? SK_PEID(p)->val : "latest";
}

static sk_kvp parse_kv_value(sk_skl2parser_p);


static sk_kvp parse_kv_num(sk_skl2parser_p p, int32_t line) {
    sk_exp ex = skl2_parse_expr(p);
    Skl2Map empty;
    SK_MI(empty);
    Skl2MetaVal mv;
    char ebuf[256];
    int32_t ok = skl2_eval_meta(p->a, ex, &empty, &mv, ebuf, sizeof ebuf);
    SK_MF(empty);
    if (!ok)
        SKL2_CFAIL(p, "E_CONST", line, "cannot evaluate kv expr: %s", ebuf);
    sk_kvp kv = skl2_new_kv(p->a, mv.kind == META_FLOAT ? KV_FLOAT : KV_INT);
    if (mv.kind == META_FLOAT)
        kv->fval = mv.fval; else {
        kv->ival = mv.ival;
        kv->is_u64 = mv.is_u64;
    }
    return kv;
}

static sk_kvp parse_kv_word_or_call(sk_skl2parser_p p) {
    sk_cstr name = skl2_parse_dotted_name(p);
    if (!SKL2_PM1(p, "(")) {
        sk_kvp kv = skl2_new_kv(p->a, KV_STR);
        kv->sval = name;
        return kv;
    }
    Skl2Vec args;
    skl2_vec_init(&args);
    if (!skl2_p_is(p, TOK_OP1, ")")) {
        do {
            SK_VP(args, parse_kv_value(p));
        } while (SKL2_PM1(p, ","));
    }
    SKL2_PE1(p, ")");
    sk_kvp kv = skl2_new_kv(p->a, KV_CALL);
    kv->sval = name;
    kv->items = (Skl2KvVal **)skl2_copy_ptrs(p->a, &args, &kv->count);
    return kv;
}

static int32_t is_kv_num_start(sk_ctkp t) {
    Skl2TokKind kind_ = t->kind;
    if (kind_ == TOK_INT || kind_ == TOK_HEX || kind_ == TOK_FLOAT)
        return 1;
    return kind_ == TOK_OP1 && skl2_streq(t->val, "-");
}

static sk_kvp parse_kv_value(sk_skl2parser_p p) {
    sk_ctkp t = skl2_p_cur(p);
    if (t->kind == TOK_STRING) {
        skl2_p_eat_any(p);
        sk_kvp kv = skl2_new_kv(p->a, KV_STR);
        kv->sval = skl2_unquote_tok(p->a, t->val);
        return kv;
    }
    if (is_bool_kw(t)) {
        skl2_p_eat_any(p);
        sk_kvp kv = skl2_new_kv(p->a, KV_BOOL);
        kv->bval = skl2_streq(t->val, "true") ? 1 : 0;
        return kv;
    }
    if (SKL2_PM1(p, "["))
        {
            Skl2Vec items_;
            skl2_vec_init(&items_);
            if (!skl2_p_is(p, TOK_OP1, "]")) {
                do {
                    SK_VP(items_, parse_kv_value(p));
                } while (SKL2_PM1(p, ","));
            }
            SKL2_PE1(p, "]");
            sk_kvp kv_ = skl2_new_kv(p->a, KV_LIST);
            kv_->items = (Skl2KvVal **)skl2_copy_ptrs(p->a, &items_, &kv_->count);
            return kv_;
        }
    if (skl2_p_is(p, TOK_OP1, "{")) {
        sk_kvp kv = skl2_new_kv(p->a, KV_BLOCK);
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

static sk_polp parse_policy_block(sk_skl2parser_p p) {
    SKL2_PE1(p, "{");
    sk_polp pol = ARENA_NEW(p->a, Skl2Policy);
    Skl2Vec rules;
    skl2_vec_init(&rules);
    while (!skl2_p_is(p, TOK_OP1, "}")) {
        if (SKL2_PMK(p, "when")) {
            Skl2PolicyRule *r = ARENA_NEW(p->a, Skl2PolicyRule);
            r->cond = skl2_parse_expr(p);
            SK_PEAT0(p, TOK_FATARROW);
            r->target = skl2_p_eat_word(p)->val;
            SKL2_PE1(p, ";");
            SK_VP(rules, r);
        } else if (SKL2_PMK(p, "default")) {
            SK_PEAT0(p, TOK_FATARROW);
            pol->default_target = skl2_p_eat_word(p)->val;
            SKL2_PE1(p, ";");
        } else {
            SK_VF(rules);
            sk_ctkp ct = skl2_p_cur(p);
            SKL2_CFAIL(p, "E_SYNTAX", ct->line,
                "expected 'when' or 'default' in policy, got '%s'", ct->val);
        }
    }
    SKL2_PE1(p, "}");
    pol->rules = (Skl2PolicyRule *)skl2_copy_structs(p->a, &rules, sizeof(Skl2PolicyRule), &pol->rule_count);
    return pol;
}

static sk_kbp ensure_kv_subblock(sk_arp a, sk_kbp blk, sk_cstr key) {
    sk_kvp v = SK_MG(blk->fields, key);
    if (!v) {
        v = skl2_new_kv(a, KV_BLOCK);
        v->block = ARENA_NEW(a, Skl2KvBlock);
        SK_MS(blk->fields, key, v);
    }
    return v->block;
}

static void parse_fuse_entries(sk_skl2parser_p p, sk_vcp fusions_vec) {
    SKL2_PE1(p, "{");
    while (!skl2_p_is(p, TOK_OP1, "}")) {
        Skl2Vec lhs;
        skl2_vec_init(&lhs);
        do {
            SK_VP(lhs, (sk_vp)skl2_p_eat_word(p)->val);
        } while (SKL2_PM1(p, "+"));
        SK_PEAT0(p, TOK_ARROW);
        Skl2Fusion *fu = ARENA_NEW(p->a, Skl2Fusion);
        fu->rhs = skl2_p_eat_word(p)->val;
        SKL2_PE1(p, ";");
        fu->lhs = (sk_cstrp)skl2_copy_ptrs(p->a, &lhs, &fu->lhs_count);
        skl2_vec_push(fusions_vec, fu);
    }
    SKL2_PE1(p, "}");
}



static void parse_kv_item(sk_skl2parser_p p, sk_kbp blk, sk_vcp uses_vec, sk_vcp fusions_vec) {
    if (SKL2_PMK(p, "use")) {
        Skl2UseDef *u = ARENA_NEW(p->a, Skl2UseDef);
        skl2_parse_versioned_ref(p, &u->ref, &u->version);
        SKL2_PE1(p, ";");
        skl2_vec_push(uses_vec, u);
        return;
    }
    if (SKL2_PMK(p, "variant")) {
        sk_cstr vname = skl2_p_eat_word(p)->val;
        sk_kvp vval = skl2_new_kv(p->a, KV_BLOCK);
        vval->block = skl2_parse_kv_block(p);
        skl2_map_set(&ensure_kv_subblock(p->a, blk, "variants")->fields, vname, vval);
        return;
    }
    if (SKL2_PMK(p, "policy")) {
        sk_kvp pv = skl2_new_kv(p->a, KV_POLICY);
        pv->policy = parse_policy_block(p);
        SK_MS(blk->fields, "policy", pv);
        return;
    }
    if (SKL2_PMK(p, "fuse")) {
        parse_fuse_entries(p, fusions_vec);
        return;
    }
    if (SKL2_PMK(p, "override")) {
        sk_kbp ov = skl2_parse_kv_block(p), dst = ensure_kv_subblock(p->a, blk, "overrides");
        for (size_t i = 0u; i < ov->fields.len; ++i)
            SK_MS(dst->fields, ov->fields.order[i], SK_MG(ov->fields, ov->fields.order[i]));
        return;
    }
    {
sk_cstr _i40_k = skl2_p_eat_word(p)->val;
    if (SKL2_PM1(p, "=")) {
        sk_kvp _i40_val = parse_kv_value(p);
        SKL2_PE1(p, ";");
        SK_MS(blk->fields, _i40_k, _i40_val);
    } else if (skl2_p_is(p, TOK_OP1, "{")) {
        sk_kvp _i40_val = skl2_new_kv(p->a, KV_BLOCK);
        _i40_val->block = skl2_parse_kv_block(p);
        SK_MS(blk->fields, _i40_k, _i40_val);
    } else {
        SKL2_CFAIL(p, "E_SYNTAX", skl2_p_cur(p)->line, "expected '=' or '{' after '%s'", _i40_k);
    }
}
}

sk_kbp skl2_parse_kv_block(sk_skl2parser_p p) {
    sk_ctkp bt = SKL2_PE1(p, "{");
    skl2_p_enter(p, bt->line);
    sk_kbp blk = ARENA_NEW(p->a, Skl2KvBlock);
    Skl2Vec uses_vec, fusions_vec;
    skl2_vec_init(&uses_vec);
    skl2_vec_init(&fusions_vec);
    while (!skl2_p_is(p, TOK_OP1, "}"))
        parse_kv_item(p, blk, &uses_vec, &fusions_vec);
    SKL2_PE1(p, "}");
    skl2_p_leave(p);
    if (uses_vec.len > 0u) {
        sk_kvp uv = skl2_new_kv(p->a, KV_USES);
        uv->uses = (Skl2UseDef *)skl2_copy_structs(p->a, &uses_vec, sizeof(Skl2UseDef), &uv->use_count);
        SK_MS(blk->fields, "uses", uv);
    } else
        SK_VF(uses_vec);
    if (fusions_vec.len > 0u) {
        sk_kvp fv = skl2_new_kv(p->a, KV_FUSIONS);
        fv->fusions = (Skl2Fusion *)skl2_copy_structs(p->a, &fusions_vec, sizeof(Skl2Fusion), &fv->fusion_count);
        SK_MS(blk->fields, "fusions", fv);
    } else
        SK_VF(fusions_vec);
    return blk;
}

static int32_t expr_equal_d(sk_cexp , sk_cexp , uint32_t);


static int32_t expr_compound_equal(sk_cexp a, sk_cexp b, uint32_t nd) {
    if (a->kind == EXPR_UN)
        return E_OPEQ(a, b->op) && expr_equal_d(a->a, b->a, nd);
    if (a->kind == EXPR_BIN)
        return E_OPEQ(a, b->op) && expr_equal_d(a->a, b->a, nd) && expr_equal_d(a->b, b->b, nd);
    if (a->kind == EXPR_TERNARY)
        return expr_equal_d(a->a, b->a, nd) && expr_equal_d(a->b, b->b, nd) && expr_equal_d(a->c, b->c, nd);
    if (a->kind == EXPR_INDEX)
        return expr_equal_d(a->a, b->a, nd) && expr_equal_d(a->b, b->b, nd);
    if (a->kind == EXPR_FIELD)
        return SK_SVEQ(a, b->sval) && expr_equal_d(a->a, b->a, nd);
    if (a->kind == EXPR_CALL)
        {
            if (!SK_SVEQ(a, b->sval) || a->arg_count != b->arg_count)
                return 0;
            for (size_t i_ = 0u; i_ < a->arg_count; ++i_) {
                if (!expr_equal_d(a->args[i_], b->args[i_], nd))
                    return 0;
            }
            return 1;
        }
    return 0;
}

static int32_t expr_equal_d(sk_cexp a, sk_cexp b, uint32_t d) {
    if (a == b)
        return 1;
    if (!a || !b || a->kind != b->kind || d > SKL2_MAX_WALK_DEPTH)
        return 0;
    if (a->kind == EXPR_INT)
        return a->ival == b->ival && a->is_u64 == b->is_u64;
    if (a->kind == EXPR_FLOAT)
        return a->fval == b->fval;
    return (a->kind == EXPR_STR || a->kind == EXPR_IDENT) ? SK_SVEQ(a, b->sval) : expr_compound_equal(a, b,
        d + 1u);
}

int32_t skl2_expr_equal(sk_cexp a, sk_cexp b) {
    return expr_equal_d(a, b, 0u);
}

static int32_t cmp_op_id(sk_cstr op) {
    static sk_ch *const kCmp[6] = { "==", "!=", "<", "<=", ">", ">=" };
    for (int32_t i = 0; i < 6; ++i) {
        if (skl2_streq(op, kCmp[i]))
            return i;
    }
    return -1;
}

static int32_t eval_cmp_i64(int32_t cid, int64_t x, int64_t y) {
    if (!cid)
        return x == y;
    if (cid == 1)
        return x != y;
    if (cid == 2)
        return x < y;
    if (cid == 3)
        return x <= y;
    return (cid == 4) ? x > y : x >= y;
}

static int32_t eval_cmp_u64(int32_t cid, uint64_t x, uint64_t y) {
    if (!cid)
        return x == y;
    if (cid == 1)
        return x != y;
    if (cid == 2)
        return x < y;
    if (cid == 3)
        return x <= y;
    return (cid == 4) ? x > y : x >= y;
}

static int32_t eval_cmp_f64(int32_t cid, double x, double y) {
    if (!cid)
        return x == y;
    if (cid == 1)
        return x != y;
    if (cid == 2)
        return x < y;
    if (cid == 3)
        return x <= y;
    return (cid == 4) ? x > y : x >= y;
}

#define EVAL_CMP(cid, x, y) \
    (_Generic(x, uint64_t: eval_cmp_u64, double: eval_cmp_f64, default: eval_cmp_i64)(cid, x, y))
#include "skl2_parse_meta.h"

int32_t skl2_eval_meta_buf(sk_arp a, sk_cexp e, sk_cmpp env,
    sk_mvp out, Skl2ErrBuf eb) {
    MetaEvalCtx ctx = { a, env, eb.buf, eb.cap, 0u };
    return (int32_t)eval_meta_ctx(&ctx, e, out);
}

int32_t skl2_try_eval_meta(sk_arp a, sk_cexp e, sk_cmpp env, sk_mvp out) {
    return skl2_eval_meta(a, e, env, out, NULL, 0u);
}
