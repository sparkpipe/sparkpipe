static void canon_expr_json(sk_cexp , sk_bfp);
static void canon_stmt_json(sk_cstp , sk_bfp , int32_t);
static void canon_stmts_json(sk_cslp , sk_bfp , int32_t);
static void canon_kv_block_json(sk_ckbp , sk_bfp);
static void canon_attrs_json(sk_cattrp , sk_bfp);
static void canon_params_json(sk_cpdefp , size_t, sk_bfp);

static void canon_double_json(double v, sk_bfp out) {
    char buf[64];
    uint64_t bits = 0u;
    if (!isfinite(v)) {
        memcpy(&bits, &v, sizeof bits);
        skl2_buf_printf(out, "\"0x%016" PRIx64 "\"", bits);
        return;
    }
    for (int32_t prec = 15; prec <= 17; ++prec) {
        snprintf(buf, sizeof buf, "%.*g", prec, v);
        if (strtod(buf, NULL) == v)
            break;
    }
    if (!strchr(buf, '.') && !strchr(buf, 'e') && !strchr(buf, 'E'))
        skl2_buf_printf(out, "%s.0", buf);
    else
        skl2_buf_puts(out, buf);
}

static void json_str_list(sk_bfp out, sk_ch *const *ss, size_t n) {
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < n; ++i) {
        if (i)
            skl2_buf_push_u8(out, ',');
        json_escape(out, ss[i]);
    }
    skl2_buf_push_u8(out, ']');
}

static void canon_fmt(sk_bfp out, sk_cstr fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    for (; *fmt; ++fmt) {
        if (*fmt != '%') {
            skl2_buf_push_u8(out, (uint8_t)*fmt);
            continue;
        }
        char sp = *++fmt;
        if (sp == 's')
            json_escape(out, va_arg(ap, sk_cstr)); else if (sp == 'r')
            skl2_buf_puts(out, va_arg(ap, sk_cstr)); else if (sp == 'e')
            canon_expr_json(va_arg(ap, sk_cexp), out); else if (sp == 't') {
            sk_cstp s = va_arg(ap, sk_cstp);
            canon_stmt_json(s, out, va_arg(ap, int32_t));
        } else if (sp == 'L') {
            sk_cslp l = va_arg(ap, sk_cslp);
            canon_stmts_json(l, out, va_arg(ap, int32_t));
        } else if (sp == 'A')
            canon_attrs_json(va_arg(ap, sk_cattrp), out); else if (sp == 'P') {
            sk_cpdefp ps = va_arg(ap, sk_cpdefp);
            canon_params_json(ps, va_arg(ap, size_t), out);
        } else if (sp == 'S') {
            sk_ch *const *ss = va_arg(ap, sk_ch *const *);
            json_str_list(out, ss, va_arg(ap, size_t));
        } else if (sp == 'd')
            canon_double_json(va_arg(ap, double), out); else {
            skl2_buf_push_u8(out, (uint8_t)sp);
        }
    }
    va_end(ap);
}

static void canon_kv_val_json(sk_ckvp , sk_bfp);

static void canon_kv_policy_json(sk_cpolp pol, sk_bfp out) {
    skl2_buf_puts(out, "{\"default\":");
    if (pol->default_target)
        json_escape(out, pol->default_target); else {
        skl2_buf_puts(out, "null");
    }
    skl2_buf_puts(out, ",\"rules\":[");
    for (size_t i = 0u; i < pol->rule_count; ++i) {
        if (i)
            skl2_buf_push_u8(out, ',');
        canon_fmt(out, "{\"cond\":%e,\"target\":%s}", pol->rules[i].cond, pol->rules[i].target);
    }
    skl2_buf_puts(out, "]}");
}

static void canon_kv_list_or_call(sk_ckvp v, sk_bfp out) {
    if (v->kind == KV_CALL) {
        skl2_buf_puts(out, "{\"args\":");
    }
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < v->count; ++i) {
        if (i)
            skl2_buf_push_u8(out, ',');
        canon_kv_val_json(v->items[i], out);
    }
    skl2_buf_push_u8(out, ']');
    if (v->kind == KV_CALL) {
        canon_fmt(out, ",\"call\":%s}", v->sval);
    }
}

static void canon_kv_coll_json(sk_ckvp v, sk_bfp out) {
    switch (v->kind) {
    case KV_LIST:
    case KV_CALL:
        canon_kv_list_or_call(v, out);
        break;
    case KV_POLICY:
        canon_kv_policy_json(v->policy, out);
        break;
    case KV_USES:
        skl2_buf_push_u8(out, '[');
        for (size_t i = 0u; i < v->use_count; ++i) {
            if (i)
                skl2_buf_push_u8(out, ',');
            canon_fmt(out, "{\"ref\":%s,\"version\":%s}", v->uses[i].ref, v->uses[i].version);
        }
        skl2_buf_push_u8(out, ']');
        break;
    case KV_FUSIONS:
        skl2_buf_push_u8(out, '[');
        for (size_t i = 0u; i < v->fusion_count; ++i) {
            if (i)
                skl2_buf_push_u8(out, ',');
            canon_fmt(out, "[%S,%s]", v->fusions[i].lhs, v->fusions[i].lhs_count, v->fusions[i].rhs);
        }
        skl2_buf_push_u8(out, ']');
        break;
    default:
        skl2_buf_puts(out, "null");
        break;
    }
}

static void canon_kv_val_json(sk_ckvp v, sk_bfp out) {
    if (!v || v->kind == KV_NULL) {
        skl2_buf_puts(out, "null");
        return;
    }
    if (v->kind == KV_BOOL)
        skl2_buf_puts(out, v->bval ? "true" : "false"); else if (v->kind == KV_INT) {
        if (v->is_u64)
            skl2_buf_printf(out, "%" PRIu64, (uint64_t)v->ival); else {
            skl2_buf_printf(out, "%" PRId64, v->ival);
        }
    } else if (v->kind == KV_FLOAT)
        canon_double_json(v->fval, out); else if (v->kind == KV_STR)
        json_escape(out, v->sval); else if (v->kind == KV_BLOCK)
        canon_kv_block_json(v->block, out); else {
        canon_kv_coll_json(v, out);
    }
}

static void canon_kv_block_json(sk_ckbp blk, sk_bfp out) {
    size_t kn = 0u;
    sk_cstrp keys = map_sorted_keys(&blk->fields, 1, &kn);
    skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < kn; ++i) {
        if (i)
            skl2_buf_push_u8(out, ',');
        json_escape(out, keys[i]);
        skl2_buf_push_u8(out, ':');
        canon_kv_val_json((sk_ckvp)SK_MG(blk->fields, keys[i]), out);
    }
    skl2_buf_push_u8(out, '}');
    skl2_xfree(keys);
}

static void canon_expr_json(sk_cexp e, sk_bfp out) {
    if (!e) {
        skl2_buf_puts(out, "null");
        return;
    }
    switch (e->kind) {
    case EXPR_INT:
        if (e->is_u64)
            skl2_buf_printf(out, "[\"int\",%" PRIu64 "]", (uint64_t)e->ival); else {
            skl2_buf_printf(out, "[\"int\",%" PRId64 "]", e->ival);
        }
        break;
    case EXPR_FLOAT:
        canon_fmt(out, "[\"float\",%d]", e->fval);
        break;
    case EXPR_STR:
    case EXPR_IDENT:
        canon_fmt(out, "[%s,%s]", e->kind == EXPR_STR ? "str" : "ident", e->sval);
        break;
    case EXPR_UN:
        canon_fmt(out, "[\"un\",%s,%e]", e->op, e->a);
        break;
    case EXPR_BIN:
        canon_fmt(out, "[\"bin\",%s,%e,%e]", e->op, e->a, e->b);
        break;
    case EXPR_TERNARY:
        canon_fmt(out, "[\"ternary\",%e,%e,%e]", e->a, e->b, e->c);
        break;
    case EXPR_INDEX:
        canon_fmt(out, "[\"index\",%e,%e]", e->a, e->b);
        break;
    case EXPR_FIELD:
        canon_fmt(out, "[\"field\",%e,%s]", e->a, e->sval);
        break;
    case EXPR_CALL:
        canon_fmt(out, "[\"call\",%s,[", e->sval);
        for (size_t i = 0u; i < e->arg_count; ++i) {
            if (i)
                skl2_buf_push_u8(out, ',');
            canon_expr_json(e->args[i], out);
        }
        skl2_buf_puts(out, "]]");
        break;
    }
}

static void canon_stmts_json(sk_cslp list, sk_bfp out, int32_t with_line) {
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < list->len; ++i) {
        if (i)
            skl2_buf_push_u8(out, ',');
        canon_stmt_json(list->items[i], out, with_line);
    }
    skl2_buf_push_u8(out, ']');
}

static void canon_stmt_json(sk_cstp st, sk_bfp out, int32_t with_line) {
    sk_cstr stg = st->storage ? st->storage : "reg";
    switch (st->kind) {
    case STMT_SHARED:
        canon_fmt(out, "[\"shared\",%s,%s,%e", st->vtype, st->name, st->e1);
        break;
    case STMT_REG_ARRAY:
    case STMT_DECL:
        canon_fmt(out, "[%s,%s,%s,%s,%e", st->kind == STMT_DECL ? "decl" : "reg_array",
            stg, st->vtype, st->name, st->e1);
        break;
    case STMT_RETURN:
    case STMT_BREAK:
        skl2_buf_puts(out, st->kind == STMT_RETURN ? "[\"return\"" : "[\"break\"");
        break;
    case STMT_WHILE:
        canon_fmt(out, "[\"while\",%e,%L", st->e1, &st->body, with_line);
        break;
    case STMT_ASSIGN:
        canon_fmt(out, "[\"assign\",%s,%e,%e", st->op, st->e1, st->e2);
        break;
    case STMT_EXPR:
        canon_fmt(out, "[\"expr\",%e", st->e1);
        break;
    case STMT_IF:
    case STMT_IF_CONSTEXPR:
        canon_fmt(out, "[%s,%e,%L,%L", st->kind == STMT_IF ? "if" : "if_constexpr",
            st->e1, &st->body, with_line, &st->else_body, with_line);
        break;
    case STMT_UNROLL:
        canon_fmt(out, "[\"unroll\",%s,%e,%e,%L", st->name, st->e1, st->e2, &st->body, with_line);
        break;
    case STMT_FOR:
    case STMT_PIPELINE_FOR:
        canon_fmt(out, "[%s,%s,%s,%s,%e,%e,%t,%L", st->kind == STMT_FOR ? "for" : "pipeline_for",
            stg, st->vtype, st->name, st->e1, st->e2, st->step, with_line, &st->body, with_line);
        if (st->e3)
            canon_fmt(out, ",%e", st->e3);
        break;
    }
    if (with_line)
        skl2_buf_printf(out, ",%d]", st->line); else {
        skl2_buf_push_u8(out, ']');
    }
}

static void canon_attrs_json(sk_cattrp at, sk_bfp out) {
    skl2_buf_push_u8(out, '{');
    int32_t first = 1;
    if (at->has_cluster) {
        skl2_buf_printf(out, "\"cluster\":[\"%d\",\"%d\",\"%d\"]",
            at->cluster[0], at->cluster[1], at->cluster[2]);
        first = 0;
    }
    if (at->concept_name) {
        if (!first)
            skl2_buf_push_u8(out, ',');
        canon_fmt(out, "\"concept\":[%s]", at->concept_name);
        first = 0;
    }
    if (at->has_export) {
        skl2_buf_puts(out, first ? "\"export\":true" : ",\"export\":true");
        first = 0;
    }
    if (at->has_pdl)
        skl2_buf_puts(out, first ? "\"pdl\":true" : ",\"pdl\":true");
    skl2_buf_push_u8(out, '}');
}

static void canon_params_json(sk_cpdefp ps, size_t n, sk_bfp out) {
    skl2_buf_push_u8(out, '[');
    for (size_t i = 0u; i < n; ++i) {
        if (i)
            skl2_buf_push_u8(out, ',');
        if (ps[i].is_blob) {
            canon_fmt(out,
                "{\"blob_align\":%e,\"blob_bytes\":%e,\"cond\":%e,\"is_ptr\":false,\"name\":%s,\"type\":\"blob\"}",
                ps[i].blob_align, ps[i].blob_bytes, ps[i].cond, ps[i].name);
        } else {
            canon_fmt(out, "{\"cond\":%e,\"is_ptr\":%r,\"name\":%s,\"type\":%s}",
                ps[i].cond, ps[i].is_ptr ? "true" : "false", ps[i].name, ps[i].type);
        }
    }
    skl2_buf_push_u8(out, ']');
}

static void canon_sha256_kv_block(sk_ckbp blk, char out[SKL2_SHA256_HEX_LEN]) {
    Skl2Buf b = {0};
    canon_kv_block_json(blk, &b);
    skl2_sha256_hex(b.data ? b.data : (sk_cu8p)"", b.len, out);
    skl2_buf_free(&b);
}

static void canon_map_entry(sk_cvp val, int32_t kind, sk_bfp cb) {
    if (!kind)
        canon_kv_block_json((sk_ckbp)val, cb); else if (kind == 1)
        canon_expr_json(((sk_ccdp)val)->expr, cb); else if (kind == 2) {
        sk_cmdp md = (sk_cmdp)val;
        canon_fmt(cb, "{\"attrs\":%A,\"body\":%L,\"params\":%S}",
            &md->attrs, &md->body, 0, md->params, md->param_count);
    } else if (kind == 3 || kind == 5) {
        sk_ckdp kd = (sk_ckdp)val;
        canon_fmt(cb, "{\"attrs\":%A,\"block\":%e,\"body\":%L,\"params\":%P,\"regs\":%e",
            &kd->attrs, kd->block_expr, &kd->body, 0, kd->params, kd->param_count, kd->regs_expr);
        if (kind == 3)
            canon_fmt(cb, ",\"tparams\":%S", kd->tparams, kd->tparam_count);
        skl2_buf_push_u8(cb, '}');
    } else if (kind == 4) {
        sk_cidp id = (sk_cidp)val;
        skl2_buf_puts(cb, "{\"args\":[");
        for (size_t j = 0u; j < id->arg_count; ++j) {
            if (j)
                skl2_buf_push_u8(cb, ',');
            canon_expr_json(id->args[j], cb);
        }
        canon_fmt(cb, "],\"template\":%s}", id->tpl_name);
    }
}

static void emit_sorted_kv_sha_map(sk_cmpp m, int32_t kind, sk_bfp out) {
    size_t n = 0u;
    sk_cstrp keys = map_sorted_keys(m, 0, &n);
    skl2_buf_push_u8(out, '{');
    Skl2Buf cb = {0};
    for (size_t i = 0u; i < n; ++i) {
        char hex[SKL2_SHA256_HEX_LEN];
        cb.len = 0u;
        canon_map_entry(skl2_map_get(m, keys[i]), kind, &cb);
        skl2_sha256_hex(cb.data ? cb.data : (sk_cu8p)"", cb.len, hex);
        skl2_buf_puts(out, i ? ",\n    " : "\n    ");
        json_escape(out, keys[i]);
        skl2_buf_puts(out, ": ");
        json_escape(out, hex);
    }
    skl2_buf_free(&cb);
    skl2_buf_puts(out, n ? "\n  }" : "}");
    skl2_xfree(keys);
}

static void emit_extra_versions_json(sk_cmpp vers, int32_t is_model, sk_bfp out) {
    if (!vers || vers->len <= 1u)
        return;
    size_t vn = 0u;
    sk_cstrp vks = map_sorted_keys(vers, 0, &vn);
    skl2_buf_puts(out, ",\n      \"versions\": {");
    for (size_t j = 0u; j < vn; ++j) {
        sk_vp vo = skl2_map_get(vers, vks[j]);
        char vhex[SKL2_SHA256_HEX_LEN];
        canon_sha256_kv_block(is_model ? ((Skl2ModelDef *)vo)->spec : ((sk_pdp)vo)->spec, vhex);
        skl2_buf_puts(out, j ? ", " : " ");
        json_escape(out, vks[j]);
        skl2_buf_puts(out, ": ");
        json_escape(out, vhex);
    }
    skl2_buf_puts(out, " }");
    skl2_xfree(vks);
}

static void emit_versioned_lock_map(sk_arp a, sk_erp err, sk_cmpp tbl,
    int32_t is_model, sk_bfp out) {
    sk_cstr kind = is_model ? "model" : "primitive";
    size_t n = 0u;
    sk_cstrp ks = map_sorted_keys(tbl, 0, &n);
    skl2_buf_push_u8(out, '{');
    for (size_t i = 0u; i < n; ++i) {
        sk_vp obj = NULL;
        sk_cstr v = skl2_resolve_version(err, tbl, ks[i], "latest", kind, &obj);
        char hex[SKL2_SHA256_HEX_LEN];
        canon_sha256_kv_block(is_model ? ((Skl2ModelDef *)obj)->spec : ((sk_pdp)obj)->spec, hex);
        skl2_buf_puts(out, i ? ",\n    " : "\n    ");
        json_escape(out, ks[i]);
        skl2_buf_puts(out, ": {");
        if (is_model) {
            Skl2ModelDef *md = (Skl2ModelDef *)obj;
            skl2_buf_puts(out, "\n      \"extends\": ");
            if (md->extends)
                json_escape(out, skl2_arena_sprintf(a, "%s@%s", md->extends, md->extends_version)); else {
                skl2_buf_puts(out, "null");
            }
            skl2_buf_push_u8(out, ',');
        }
        skl2_buf_puts(out, "\n      \"sha256\": ");
        json_escape(out, hex);
        skl2_buf_puts(out, ",\n      \"version\": ");
        json_escape(out, v);
        emit_extra_versions_json((sk_mpp)skl2_map_get(tbl, ks[i]), is_model, out);
        skl2_buf_puts(out, "\n    }");
    }
    skl2_buf_puts(out, n ? "\n  }" : "}");
    skl2_xfree(ks);
}

static void emit_resolved_models_lock(sk_cmmp plan, sk_bfp out_json) {
    if (!plan)
        return;
    size_t rn = 0u;
    sk_cstrp rmk = map_sorted_keys(&plan->models, 0, &rn);
    skl2_buf_puts(out_json, ",\n  \"resolved_models\": {");
    for (size_t i = 0u; i < rn; ++i) {
        sk_rmp rm = SK_MG(plan->models, rmk[i]);
        skl2_buf_puts(out_json, i ? ",\n    " : "\n    ");
        json_escape(out_json, rmk[i]);
        skl2_buf_puts(out_json, ": {\n      \"inheritance\": ");
        json_str_vec_pretty(out_json, &rm->inheritance, 6);
        skl2_buf_puts(out_json, ",\n      \"kernels\": ");
        json_str_vec_pretty(out_json, &rm->kernels, 6);
        skl2_buf_puts(out_json, ",\n      \"resolved_primitives\": ");
        json_str_map_pretty(out_json, &rm->resolved_primitives, 6);
        skl2_buf_puts(out_json, "\n    }");
    }
    skl2_buf_puts(out_json, rn ? "\n  }" : "}");
    skl2_xfree(rmk);
}

void skl2_build_lock_req(sk_arp a, sk_erp err, sk_ct47 *req, sk_bfp out_json) {
    sk_cunp unit = req->unit;
    sk_mmp plan = unit->models.len
        ? skl2_resolve_models(a, err, unit, req->model_names, req->model_count) : NULL;
    skl2_buf_puts(out_json, "{\n  \"codecs\": ");
    emit_sorted_kv_sha_map(&unit->codecs, 0, out_json);
    skl2_buf_printf(out_json, ",\n  \"compiler\": \"%s\",\n  \"consts\": ", kCompilerVersion);
    emit_sorted_kv_sha_map(&unit->consts, 1, out_json);
    skl2_buf_puts(out_json, ",\n  \"epilogues\": ");
    emit_sorted_kv_sha_map(&unit->epilogues, 0, out_json);
    Skl2Map imap = {0}, kmap = {0};
    for (size_t i = 0u; i < unit->instantiations.len; ++i) {
        Skl2InstDef *id = (Skl2InstDef *)unit->instantiations.items[i];
        SK_MS(imap, id->name, id);
    }
    for (size_t i = 0u; i < unit->kernels.len; ++i) {
        sk_kdp kd = (sk_kdp)unit->kernels.items[i];
        SK_MS(kmap, kd->name, kd);
    }
    skl2_buf_puts(out_json, ",\n  \"instantiations\": ");
    emit_sorted_kv_sha_map(&imap, 4, out_json);
    skl2_buf_puts(out_json, ",\n  \"kernels\": ");
    emit_sorted_kv_sha_map(&kmap, 5, out_json);
    SK_MF(imap);
    SK_MF(kmap);
    skl2_buf_puts(out_json, ",\n  \"macros\": ");
    emit_sorted_kv_sha_map(&unit->macros, 2, out_json);
    skl2_buf_puts(out_json, ",\n  \"models\": ");
    emit_versioned_lock_map(a, err, &unit->models, 1, out_json);
    skl2_buf_puts(out_json, ",\n  \"primitives\": ");
    emit_versioned_lock_map(a, err, &unit->primitives, 0, out_json);
    emit_resolved_models_lock(plan, out_json);
    skl2_buf_puts(out_json, ",\n  \"schema\": \"skl2.lock.v1\",\n  \"templates\": ");
    emit_sorted_kv_sha_map(&unit->templates, 3, out_json);
    skl2_buf_puts(out_json, "\n}\n");
}

static sk_cstr next_json_tok_ch(sk_cstr p, sk_i32p in_str, sk_i32p esc) {
    while (*p && !*in_str && isspace((uint8_t)*p))
        ++p;
    if (!*p)
        return p;
    if (*in_str) {
        if (*esc)
            *esc = 0; else if (*p == '\\')
            *esc = 1; else if (*p == '"')
            *in_str = 0;
    } else if (*p == '"')
        *in_str = 1;
    return p;
}

static int32_t json_eq_no_ws(sk_cstr a, sk_cstr b) {
    int32_t sa = 0, ea = 0, sb = 0, eb = 0;
    for (;;) {
        a = next_json_tok_ch(a, &sa, &ea);
        b = next_json_tok_ch(b, &sb, &eb);
        if (*a != *b)
            return 0;
        if (!*a)
            return 1;
        ++a;
        ++b;
    }
}

void skl2_verify_lockfile(sk_arp a, sk_erp err, sk_cunp unit, sk_cstr lock_json_text) {
    Skl2Buf cur = {0};
    skl2_build_lockfile_json(a, err, unit, NULL, 0u, &cur);
    int32_t same = json_eq_no_ws(cur.data ? (sk_cstr)cur.data : "", lock_json_text ? lock_json_text : "");
    skl2_buf_free(&cur);
    if (!same)
        skl2_fail(err, "E_LOCK_MISMATCH", "<lockfile>", 1, "lockfile does not match current source unit");
}

void skl2_emit_plan_json(sk_arp a, sk_cmmp plan, sk_bfp out_json) {
    (void)a;
    size_t mn = 0u;
    sk_cstrp mk = map_sorted_keys(&plan->models, 0, &mn);
    skl2_buf_printf(out_json, "{\n  \"dedup_ratio\": %.4g,\n  \"models\": {", plan->dedup_ratio);
    for (size_t i = 0u; i < mn; ++i) {
        sk_rmp rm = SK_MG(plan->models, mk[i]);
        skl2_buf_puts(out_json, i ? ",\n    " : "\n    ");
        json_escape(out_json, mk[i]);
        skl2_buf_puts(out_json, ": {\n      \"compiled_kernels\": ");
        json_str_vec_pretty(out_json, &rm->compiled_kernels, 6);
        skl2_buf_printf(out_json, ",\n      \"diff_fields\": %u,\n      \"fusions\": ", rm->diff_fields);
        json_str_vec_pretty(out_json, &rm->fusions, 6);
        skl2_buf_puts(out_json, ",\n      \"inheritance\": ");
        json_str_vec_pretty(out_json, &rm->inheritance, 6);
        skl2_buf_puts(out_json, ",\n      \"kernels\": ");
        json_str_vec_pretty(out_json, &rm->kernels, 6);
        skl2_buf_printf(out_json,
            ",\n      \"resolved_fields\": %u,\n      \"resolved_primitives\": ", rm->resolved_fields);
        json_str_map_pretty(out_json, &rm->resolved_primitives, 6);
        skl2_buf_puts(out_json, ",\n      \"version\": ");
        json_escape(out_json, rm->version);
        skl2_buf_puts(out_json, "\n    }");
    }
    skl2_xfree(mk);
    skl2_buf_puts(out_json, mn ? "\n  },\n  \"shared_kernels\": {" : "},\n  \"shared_kernels\": {");
    for (size_t i = 0u; i < plan->shared_kernels.len; ++i) {
        sk_cstr kn = plan->shared_kernels.order[i];
        skl2_buf_puts(out_json, i ? ",\n    " : "\n    ");
        json_escape(out_json, kn);
        skl2_buf_puts(out_json, ": ");
        json_str_vec_pretty(out_json, (sk_cvcp)SK_MG(plan->shared_kernels, kn), 4);
    }
    skl2_buf_puts(out_json, plan->shared_kernels.len ? "\n  },\n  \"unique_kernels\": " : "},\n  \"unique_kernels\": ");
    json_str_vec_pretty(out_json, &plan->unique_kernels, 2);
    skl2_buf_puts(out_json, "\n}\n");
}
