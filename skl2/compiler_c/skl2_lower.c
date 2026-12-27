#include "skl2_common.h"
#include <float.h>
#include <dirent.h>
#include <sys/stat.h>

#define ARRAY_LEN(x) (sizeof(x) / sizeof((x)[0]))
#define ARENA_NEW(a, T) ((T *)skl2_arena_alloc((a), sizeof(T)))
#define ARENA_ARR(a, T, n) ((T *)skl2_arena_alloc((a), (n) * sizeof(T)))
#define VEC_PUSHF(a, v, ...) skl2_vec_push((v), skl2_arena_sprintf((a), __VA_ARGS__))
#define is_in_list skl2_str_in_list
#define stmt_has_body skl2_stmt_has_body
#define split_ver_spec skl2_split_ver_spec
#define walk_expr skl2_walk_expr
#define walk_stmt_exprs skl2_walk_stmt_exprs
#define walk_stmts skl2_walk_stmts
#define sl_append skl2_stmt_list_push

static const char *const kCompilerVersion = "skl2c-1.2";

#include "skl2_lower_norm.h"
#include "skl2_lower_hyg.h"
#include "skl2_lower_pol.h"
#include "skl2_lower_sub.h"
#include "skl2_lower_model.h"
#include "skl2_lower_lock.h"

static void c_escape_str(Skl2Buf *out, const char *s) {
    skl2_buf_push_u8(out, '"');
    for (const uint8_t *p = (const uint8_t *)s; p && *p; ++p) {
        if (*p == '"' || *p == '\\') {
            skl2_buf_push_u8(out, '\\');
            skl2_buf_push_u8(out, *p);
        } else if (*p == '\n') {
            skl2_buf_puts(out, "\\n");
        } else if (*p == '\r') {
            skl2_buf_puts(out, "\\r");
        } else if (*p == '\t') {
            skl2_buf_puts(out, "\\t");
        } else if (*p < 32u || *p >= 127u) {
            skl2_buf_printf(out, "\\%03o", (uint32_t)*p);
        } else {
            skl2_buf_push_u8(out, *p);
        }
    }
    skl2_buf_push_u8(out, '"');
}

static void validate_include_path(Skl2Err *err, const char *inc) {
    if (!inc || !inc[0]) {
        skl2_fail(err, "E_SYNTAX", "<header>", 1, "empty fallback include path");
    }
    for (const uint8_t *p = (const uint8_t *)inc; *p; ++p) {
        int32_t bad_ch = *p == '"' || *p == '\\' || *p == '<' || *p == '>';
        if (bad_ch || *p < 32u || *p >= 127u) {
            skl2_fail(err, "E_SYNTAX", "<header>", 1, "invalid fallback include path");
        }
    }
}

static void collect_pinned_prims(Skl2Arena *a, const Skl2ModelPlan *plan, Skl2Map *pinned) {
    if (!plan || plan->models.len != 1u) {
        return;
    }
    Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&plan->models, plan->models.order[0]);
    for (size_t i = 0u; i < rm->resolved_primitives.len; ++i) {
        const char *pn = rm->resolved_primitives.order[i];
        const char *pv = (const char *)skl2_map_get(&rm->resolved_primitives, pn);
        const char *col = strchr(pv, ':');
        skl2_map_set(pinned, pn, col ? skl2_arena_strndup(a, pv, (size_t)(col - pv)) : (void *)pv);
    }
}

static const char *resolve_pinned_prim(Skl2Err *err, const Skl2Unit *unit, const Skl2Map *pinned,
    const char *pn_ver_pair[2], void **out_obj) {
    const char *pn = pn_ver_pair[0];
    const char *pver = skl2_map_has(pinned, pn) ? (const char *)skl2_map_get(pinned, pn) : pn_ver_pair[1];
    return skl2_resolve_version(err, &unit->primitives, pn, pver, "primitive", out_obj);
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    Skl2Buf *out;
    const Skl2KvBlock *blk;
    const char *pfx;
    int32_t skip_priv;
    int32_t is_policy;
} KvDefJob;

static void fmt_kv_int_def(const KvDefJob *job, const char *fk, const char *fk_u, const Skl2KvVal *fv) {
    if (fv->is_u64) {
        skl2_buf_printf(job->out, "#define SKL2_%s_%s %" PRIu64 "ull\n", job->pfx, fk_u, (uint64_t)fv->ival);
    } else if (fv->ival == INT64_MIN) {
        skl2_buf_printf(job->out, "#define SKL2_%s_%s (-9223372036854775807ll - 1ll)\n", job->pfx, fk_u);
    } else if (fv->ival < 0) {
        const char *sfx = fv->ival < INT32_MIN ? "ll" : "";
        skl2_buf_printf(job->out, "#define SKL2_%s_%s %" PRId64 "%s\n", job->pfx, fk_u, fv->ival, sfx);
    } else {
        int32_t wide = fv->ival > 0xFFFFFFFFll || (job->is_policy && strstr(fk, "bytes") != NULL);
        const char *sfx = wide ? "ull" : "u";
        skl2_buf_printf(job->out, "#define SKL2_%s_%s %" PRId64 "%s\n", job->pfx, fk_u, fv->ival, sfx);
    }
}

static void emit_kv_defines(const KvDefJob *job) {
    size_t fn = 0u;
    const char **fks = map_sorted_keys(&job->blk->fields, job->skip_priv, &fn);
    Skl2Map seen = {0};
    const char *bfile = job->blk->file ? job->blk->file : "<header>";
    for (size_t i = 0u; i < fn; ++i) {
        Skl2KvVal *fv = (Skl2KvVal *)skl2_map_get(&job->blk->fields, fks[i]);
        int32_t ok_t = fv->kind == KV_BOOL || fv->kind == KV_INT || (!job->is_policy && fv->kind == KV_FLOAT);
        if (!ok_t) {
            continue;
        }
        char fk_u[128];
        skl2_cid_upper(fks[i], fk_u, sizeof(fk_u));
        if (skl2_map_has(&seen, fk_u)) {
            skl2_fail(job->err, "E_DUP_DEF", bfile, job->blk->line,
                "C define collision on SKL2_%s_%s ('%s')", job->pfx, fk_u, fks[i]);
        }
        skl2_map_set(&seen, skl2_arena_strdup(job->a, fk_u), (void *)1);
        if (fv->kind == KV_BOOL) {
            skl2_buf_printf(job->out, "#define SKL2_%s_%s %du\n", job->pfx, fk_u, fv->bval ? 1 : 0);
        } else if (fv->kind == KV_INT) {
            fmt_kv_int_def(job, fks[i], fk_u, fv);
        } else if (!isfinite(fv->fval) || fabs(fv->fval) > (double)FLT_MAX) {
            skl2_fail(job->err, "E_CONST", bfile, job->blk->line,
                "non-finite or overflowing float define '%s'", fks[i]);
        } else {
            skl2_buf_printf(job->out, "#define SKL2_%s_%s %.9gf\n", job->pfx, fk_u, fv->fval);
        }
    }
    skl2_map_free(&seen);
    skl2_xfree(fks);
}

static int32_t kv_policy_scalar_eq(const Skl2KvVal *a, const Skl2KvVal *b) {
    if (a->kind != b->kind) {
        return 0;
    }
    if (a->kind == KV_BOOL) {
        return (a->bval != 0) == (b->bval != 0);
    }
    return a->kind == KV_INT && a->is_u64 == b->is_u64 && a->ival == b->ival;
}

static void track_invariant_fields(const Skl2KvBlock *vblk, Skl2Map *inv_fields, Skl2Map *conflict) {
    for (size_t f = 0u; f < vblk->fields.len; ++f) {
        const char *fk = vblk->fields.order[f];
        Skl2KvVal *fv = (Skl2KvVal *)skl2_map_get(&vblk->fields, fk);
        if (fk[0] == '_' || (fv->kind != KV_BOOL && fv->kind != KV_INT)) {
            continue;
        }
        Skl2KvVal *prev = (Skl2KvVal *)skl2_map_get(inv_fields, fk);
        if (!prev && !skl2_map_has(conflict, fk)) {
            skl2_map_set(inv_fields, fk, fv);
        } else if (prev && !kv_policy_scalar_eq(prev, fv)) {
            skl2_map_del(inv_fields, fk);
            skl2_map_set(conflict, fk, (void *)1);
        }
    }
}

static void emit_policy_variant_defs(Skl2Arena *a, Skl2Err *err, const Skl2KvBlock *vars_blk,
    const char *con_u, Skl2Buf *out) {
    Skl2KvBlock inv_blk = { .file = vars_blk->file, .line = vars_blk->line };
    Skl2Map conflict = {0};
    for (size_t v = 0u; v < vars_blk->fields.len; ++v) {
        const char *vn = vars_blk->fields.order[v];
        Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars_blk->fields, vn);
        if (!vs || vs->kind != KV_BLOCK) {
            continue;
        }
        char vn_u[128];
        skl2_cid_upper(vn, vn_u, sizeof(vn_u));
        char *vpfx = skl2_arena_sprintf(a, "%s_%s", con_u, vn_u);
        KvDefJob vj = { a, err, out, vs->block, vpfx, 1, 1 };
        emit_kv_defines(&vj);
        track_invariant_fields(vs->block, &inv_blk.fields, &conflict);
    }
    if (inv_blk.fields.len > 0u) {
        KvDefJob cj = { a, err, out, &inv_blk, con_u, 1, 1 };
        emit_kv_defines(&cj);
    }
    skl2_map_free(&inv_blk.fields);
    skl2_map_free(&conflict);
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2Unit *unit;
    const Skl2ModelPlan *plan;
    const Skl2Map *img_cids;
    const char *version;
    const char **prims;
    size_t prim_count;
    Skl2Buf *out;
} PolEmitJob;

static void emit_ordinal_fn(const Skl2KvBlock *vblk, const Skl2Map *vmap,
    const Skl2Map *img_cids, const char *con, Skl2Buf *body) {
    if (!img_cids || !img_cids->len) {
        return;
    }
    Skl2Buf kcases = {0};
    for (size_t v = 0u; v < vblk->fields.len; ++v) {
        const char *vn = vblk->fields.order[v];
        Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vblk->fields, vn);
        if (!vs || vs->kind != KV_BLOCK) {
            continue;
        }
        char kcid[256];
        skl2_cid(kv_str_or(vs->block, "kernel", ""), kcid, sizeof(kcid));
        if (skl2_map_has(img_cids, kcid)) {
            skl2_buf_printf(&kcases, "case %s: return SKL2_ORD_%s; ",
                (const char *)skl2_map_get(vmap, vn), kcid);
        }
    }
    if (kcases.len) {
        skl2_buf_printf(body,
            "SKL2_INLINE Skl2KernelOrdinal Skl2Ordinal_%s(Skl2Variant_%s v) { "
            "switch (v) { %sdefault: return SKL2_ORD_COUNT; } }\n",
            con, con, (const char *)kcases.data);
    }
    skl2_buf_free(&kcases);
}

static void emit_one_prim_policy(const PolEmitJob *pj, const Skl2PrimDef *pd, const char *pn,
    Skl2Map *seen_con, Skl2Buf *body) {
    Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
    Skl2KvVal *polv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
    int32_t has_vp = vars && vars->kind == KV_BLOCK && vars->block->fields.len > 0u;
    if (!has_vp || !polv || polv->kind != KV_POLICY || !polv->policy) {
        return;
    }
    validate_policy(pj->a, pj->err, pd, polv->policy, vars);
    const char *dot = strrchr(pn, '.');
    const char *con_raw = kv_str_or(pd->spec, "concept", dot ? dot + 1 : pn);
    char con[128];
    char con_u[128];
    skl2_cid(con_raw, con, sizeof(con));
    skl2_cid_upper(con_raw, con_u, sizeof(con_u));
    if (skl2_map_has(seen_con, con_u)) {
        skl2_fail(pj->err, "E_DUP_DEF", pd->file, pd->line, "C policy concept collision on '%s'", con_u);
    }
    skl2_map_set(seen_con, skl2_arena_strdup(pj->a, con_u), (void *)1);
    Skl2Map vmap = {0};
    Skl2Map seen_var = {0};
    skl2_buf_printf(body, "typedef enum Skl2Variant_%s { ", con);
    for (size_t v = 0u; v < vars->block->fields.len; ++v) {
        const char *vn = vars->block->fields.order[v];
        char vn_u[128];
        skl2_cid_upper(vn, vn_u, sizeof(vn_u));
        if (skl2_map_has(&seen_var, vn_u)) {
            skl2_fail(pj->err, "E_DUP_DEF", pd->file, pd->line, "C variant collision on '%s' ('%s')", vn_u, vn);
        }
        skl2_map_set(&seen_var, skl2_arena_strdup(pj->a, vn_u), (void *)1);
        char *en = skl2_arena_sprintf(pj->a, "SKL2_VAR_%s_%s", con_u, vn_u);
        skl2_map_set(&vmap, vn, en);
        skl2_buf_printf(body, "%s%s = %zu", v ? ", " : "", en, v);
    }
    skl2_map_free(&seen_var);
    skl2_buf_printf(body, " } Skl2Variant_%s;\n", con);
    emit_ordinal_fn(vars->block, &vmap, pj->img_cids, con, body);
    skl2_map_free(&vmap);
}

static void emit_select_fn(const Skl2PrimDef *pd, const char *con_pair[2], PolExprCtx *px, Skl2Buf *body) {
    const char *con = con_pair[0];
    const char *con_u = con_pair[1];
    Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
    Skl2KvVal *polv = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
    Skl2Vec params = {0};
    Skl2Vec rule_c = {0};
    px->params = &params;
    px->file = pd->file;
    px->line = pd->line;
    for (size_t r = 0u; r < polv->policy->rule_count; ++r) {
        skl2_vec_push(&rule_c, policy_c_expr(px, polv->policy->rules[r].cond));
    }
    skl2_buf_printf(body, "SKL2_INLINE Skl2Variant_%s Skl2Select_%s(", con, con);
    if (!params.len) {
        skl2_buf_puts(body, "void");
    } else {
        for (size_t p = 0u; p < params.len; ++p) {
            skl2_buf_printf(body, "%sint64_t %s", p ? ", " : "", (const char *)params.items[p]);
        }
    }
    skl2_buf_puts(body, ") { ");
    for (size_t r = 0u; r < rule_c.len; ++r) {
        const char *cs = (const char *)rule_c.items[r];
        char tv_u[128];
        skl2_cid_upper(polv->policy->rules[r].target, tv_u, sizeof(tv_u));
        const char *fmt = cs[0] == '(' ? "if %s return SKL2_VAR_%s_%s; " : "if (%s) return SKL2_VAR_%s_%s; ";
        skl2_buf_printf(body, fmt, cs, con_u, tv_u);
    }
    const char *dflt = polv->policy->default_target ? polv->policy->default_target : vars->block->fields.order[0];
    char dv_u[128];
    skl2_cid_upper(dflt, dv_u, sizeof(dv_u));
    skl2_buf_printf(body, "return SKL2_VAR_%s_%s; }\n", con_u, dv_u);
    skl2_vec_free(&params);
    skl2_vec_free(&rule_c);
}

static void emit_policy_tag_defs(Skl2Arena *a, Skl2Err *err, const Skl2Vec *tags, Skl2Buf *out) {
    skl2_buf_puts(out, "#ifndef SKL2_POLICY_TAG_T\n#define SKL2_POLICY_TAG_T\n"
        "typedef int64_t Skl2PolicyTag;\n#endif\n");
    int64_t *tvals = ARENA_ARR(a, int64_t, tags->len ? tags->len : 1u);
    for (size_t i = 0u; i < tags->len; ++i) {
        const char *tn = (const char *)tags->items[i];
        int64_t tv = policy_tag_val(tn);
        tvals[i] = tv;
        for (size_t j = 0u; j < i; ++j) {
            if (tvals[j] == tv) {
                skl2_fail(err, "E_DUP_DEF", "policy", 0,
                    "C policy tag hash collision between %s and %s", (const char *)tags->items[j], tn);
            }
        }
        skl2_buf_printf(out, "#define %s %" PRId64 "ll\n", tn, tv);
    }
}

static void emit_prim_select_if_added(const Skl2PrimDef *pd, const char *pn,
    size_t added, PolExprCtx *px, Skl2Buf *body) {
    if (!added) {
        return;
    }
    const char *dot = strrchr(pn, '.');
    const char *con_raw = kv_str_or(pd->spec, "concept", dot ? dot + 1 : pn);
    char con[128];
    char con_u[128];
    skl2_cid(con_raw, con, sizeof(con));
    skl2_cid_upper(con_raw, con_u, sizeof(con_u));
    const char *cp[2] = { con, con_u };
    emit_select_fn(pd, cp, px, body);
}

static void emit_policy_c99(const PolEmitJob *pj) {
    if (!pj->unit || !pj->unit->primitives.len) {
        return;
    }
    Skl2Map pinned = {0};
    Skl2Map seen_con = {0};
    Skl2Map tag_src = {0};
    collect_pinned_prims(pj->a, pj->plan, &pinned);
    size_t pn_cnt = pj->prim_count;
    const char **plist = (pj->prims && pj->prim_count) ? pj->prims : map_sorted_keys(&pj->unit->primitives, 0, &pn_cnt);
    Skl2Vec tags = {0};
    Skl2Buf body = {0};
    skl2_vec_push(&tags, (void *)"SKL2_TAG_NONE");
    PolExprCtx px = { pj->a, pj->err, NULL, &tags, &tag_src, NULL, 0 };
    for (size_t i = 0u; i < pn_cnt; ++i) {
        const char *pn = plist[i];
        void *obj_p = NULL;
        const char *pair[2] = { pn, pj->version };
        (void)resolve_pinned_prim(pj->err, pj->unit, &pinned, pair, &obj_p);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
        size_t pre_len = seen_con.len;
        emit_one_prim_policy(pj, pd, pn, &seen_con, &body);
        emit_prim_select_if_added(pd, pn, seen_con.len - pre_len, &px, &body);
    }
    emit_policy_tag_defs(pj->a, pj->err, &tags, pj->out);
    if (body.len) {
        skl2_buf_push(pj->out, body.data, body.len);
    }
    skl2_buf_free(&body);
    skl2_vec_free(&tags);
    skl2_map_free(&seen_con);
    skl2_map_free(&tag_src);
    if (!pj->prims || !pj->prim_count) {
        skl2_xfree((void *)plist);
    }
    skl2_map_free(&pinned);
}

static void emit_one_pol_hdr_prim(Skl2Arena *a, Skl2Err *err, const Skl2PolHdrReq *req,
    const Skl2Map *pinned, Skl2Buf *out) {
    size_t pcount = 1u;
    const char *one_p = req->prim_name;
    const char **prims = one_p ? &one_p : map_sorted_keys(&req->unit->primitives, 0, &pcount);
    Skl2Map seen_hdr_con = {0};
    for (size_t i = 0u; i < pcount; ++i) {
        const char *pn = prims[i];
        const char *dot = strrchr(pn, '.');
        void *obj_p = NULL;
        const char *pair[2] = { pn, req->version };
        const char *ver = resolve_pinned_prim(err, req->unit, pinned, pair, &obj_p);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
        char con_u[128];
        char hex[SKL2_SHA256_HEX_LEN];
        skl2_cid_upper(kv_str_or(pd->spec, "concept", dot ? dot + 1 : pn), con_u, sizeof(con_u));
        if (skl2_map_has(&seen_hdr_con, con_u)) {
            skl2_fail(err, "E_DUP_DEF", pd->file, pd->line, "C policy concept collision on '%s'", con_u);
        }
        skl2_map_set(&seen_hdr_con, skl2_arena_strdup(a, con_u), (void *)1);
        canon_sha256_kv_block(pd->spec, hex);
        hex[16] = '\0';
        skl2_buf_printf(out, "#define SKL2_%s_VERSION ", con_u);
        c_escape_str(out, ver);
        skl2_buf_printf(out, "\n#define SKL2_%s_SHA256 \"%s\"\n", con_u, hex);
        Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
        if (vars && vars->kind == KV_BLOCK && vars->block->fields.len) {
            emit_policy_variant_defs(a, err, vars->block, con_u, out);
        }
    }
    skl2_map_free(&seen_hdr_con);
    PolEmitJob pj = { a, err, req->unit, req->plan, NULL, req->version, prims, pcount, out };
    emit_policy_c99(&pj);
    if (!one_p) {
        skl2_xfree((void *)prims);
    }
}

void skl2_emit_pol_hdr(Skl2Arena *a, Skl2Err *err, const Skl2PolHdrReq *req, Skl2Buf *out) {
    size_t pcount = 1u;
    const char *one_p = req->prim_name;
    const char **prims = one_p ? &one_p : map_sorted_keys(&req->unit->primitives, 0, &pcount);
    Skl2Map pinned = {0};
    collect_pinned_prims(a, req->plan, &pinned);
    int32_t all_latest = 1;
    for (size_t i = 0u; i < pcount; ++i) {
        const char *pair[2] = { prims[i], req->version };
        const char *v1 = resolve_pinned_prim(err, req->unit, &pinned, pair, NULL);
        const char *vl = skl2_resolve_version(err, &req->unit->primitives, prims[i], "latest", "primitive", NULL);
        if (strcmp(v1, vl) != 0) {
            all_latest = 0;
        }
    }
    if (req->fallback_include) {
        validate_include_path(err, req->fallback_include);
    }
    if (req->fallback_include && all_latest) {
        skl2_buf_printf(out, "#include \"%s\"\n", req->fallback_include);
    } else {
        char guard[128];
        skl2_cid_upper(pcount == 1u ? prims[0] : "ALL", guard, sizeof(guard));
        skl2_buf_printf(out,
            "#ifndef SKL2_POLICY_%s_H\n#define SKL2_POLICY_%s_H\n#include <stdint.h>\n"
            "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
            "#ifndef SKL2_INLINE\n#if defined(__GNUC__) || defined(__clang__)\n"
            "#define SKL2_INLINE static inline __attribute__((unused))\n#else\n"
            "#define SKL2_INLINE static inline\n#endif\n#endif\n", guard, guard);
        emit_one_pol_hdr_prim(a, err, req, &pinned, out);
        skl2_buf_puts(out, "#ifdef __cplusplus\n}\n#endif\n#endif\n");
    }
    if (!one_p) {
        skl2_xfree((void *)prims);
    }
    skl2_map_free(&pinned);
}

typedef struct {
    const char *kind;
    const char *ctype;
    const char *arg_pfx;
    const char *arg_sfx;
} ParamTypeInfo;

static const ParamTypeInfo kParamTypes[] = {
    { "ptr", "SparkDeviceAddress", "SparkGpuArgP(p_", ")" },
    { "u64", "uint64_t", "SparkGpuArgU64(p_", ")" },
    { "u32", "uint32_t", "SparkGpuArgU32(p_", ")" },
    { "i32", "int32_t", "SparkGpuArgU32((uint32_t)p_", ")" },
    { "f32", "float", "SparkGpuArgF32(p_", ")" },
    { "u16", "uint16_t", "SparkGpuArgBuf(&p_", ", 2u, 2u)" },
    { "u8", "uint8_t", "SparkGpuArgU8(p_", ")" }
};

static const ParamTypeInfo *find_param_type(const char *pk) {
    for (size_t i = 0u; i < ARRAY_LEN(kParamTypes); ++i) {
        if (strcmp(pk, kParamTypes[i].kind) == 0) {
            return &kParamTypes[i];
        }
    }
    return NULL;
}

static const char *c99_param_type(const char *pk) {
    const ParamTypeInfo *pt = find_param_type(pk);
    return pt ? pt->ctype : "const void *";
}

static char **build_unique_cids(Skl2Arena *a, Skl2Err *err, Skl2KernelImage *const *images,
    size_t count, Skl2Map *out_map) {
    char **cids = ARENA_ARR(a, char *, count ? count : 1u);
    for (size_t i = 0u; i < count; ++i) {
        char tmp[256];
        skl2_cid(images[i]->name, tmp, sizeof(tmp));
        if (skl2_map_has(out_map, tmp)) {
            skl2_fail(err, "E_DUP_DEF", "<header>", 1,
                "C identifier collision on kernel '%s' ('%s')", images[i]->name, tmp);
        }
        char *dup = skl2_arena_strdup(a, tmp);
        skl2_map_set(out_map, dup, (void *)1);
        cids[i] = dup;
    }
    return cids;
}

static void emit_name_array(Skl2Buf *out, const char *attr_pfx, const char *arr_name,
    Skl2KernelImage *const *images, size_t count) {
    skl2_buf_printf(out, "static const char *const %s%s[%zu] = { ", attr_pfx, arr_name, count ? count : 1u);
    for (size_t i = 0u; i < count; ++i) {
        if (i) {
            skl2_buf_puts(out, ", ");
        }
        c_escape_str(out, images[i]->name);
    }
    skl2_buf_puts(out, " };\n");
}

static void emit_one_c_hdr_kern(const Skl2KernelImage *k, const char *cid,
    Skl2Buf *out, Skl2Buf *layout_cases, Skl2Buf *launch_fns) {
    skl2_buf_printf(out, "static const SparkDeviceParameter kSkl2Layout_%s[%zu] = { ",
        cid, k->param_count ? k->param_count : 1u);
    if (!k->param_count) {
        skl2_buf_puts(out, "{ 0u, 0u, 1u }");
    } else {
        for (size_t p = 0u; p < k->param_count; ++p) {
            skl2_buf_printf(out, "%s{ %uu, %uu, %uu }", p ? ", " : "",
                k->params[p].offset, k->params[p].bytes, k->params[p].align);
        }
    }
    skl2_buf_printf(out,
        " };\n#define SKL2_PARAM_BYTES_%s %uu\n"
        "#define SKL2_BLOCK_THREADS_%s %uu\n#define SKL2_STATIC_SMEM_%s %uu\n",
        cid, k->param_bytes, cid, k->max_threads, cid, k->smem_bytes);
    skl2_buf_printf(layout_cases, "\tcase SKL2_ORD_%s: *count = %zuu; *bytes = %uu; return kSkl2Layout_%s;\n",
        cid, k->param_count, k->param_bytes, cid);
    skl2_buf_printf(launch_fns,
        "SKL2_INLINE SparkStatus Skl2Launch_%s(SparkDeviceQueue *queue, const Skl2Module *mod, "
        "uint32_t gx, uint32_t gy, uint32_t gz, uint32_t shared_bytes, uint32_t dependent", cid);
    Skl2Buf copies = {0};
    for (size_t p = 0u; p < k->param_count; ++p) {
        char pnm[128];
        skl2_cid(k->params[p].name, pnm, sizeof(pnm));
        const char *ct = c99_param_type(k->params[p].kind);
        skl2_buf_printf(launch_fns, ct[strlen(ct) - 1u] == '*' ? ", %sp_%s_%zu" : ", %s p_%s_%zu", ct, pnm, p);
        skl2_buf_printf(&copies, "\tmemcpy(buf + %uu, %sp_%s_%zu, %uu);\n",
            k->params[p].offset, find_param_type(k->params[p].kind) == NULL ? "" : "&", pnm, p, k->params[p].bytes);
    }
    skl2_buf_printf(launch_fns, ") {\n\tuint8_t buf[%u]; SparkDeviceLaunch launch; memset(buf, 0, sizeof(buf));\n",
        k->param_bytes ? k->param_bytes : 1u);
    if (copies.len) {
        skl2_buf_push(launch_fns, copies.data, copies.len);
    }
    skl2_buf_free(&copies);
    skl2_buf_printf(launch_fns,
        "\tmemset(&launch, 0, sizeof(launch)); launch.groups.x = gx; launch.groups.y = gy; launch.groups.z = gz;\n"
        "\tlaunch.threads.x = SKL2_BLOCK_THREADS_%s; launch.threads.y = 1u; launch.threads.z = 1u;\n"
        "\tlaunch.shared_bytes = shared_bytes; launch.constant_bytes = %uu;\n"
        "\tlaunch.constants = %s; launch.dependent = dependent;\n"
        "\treturn SparkDeviceKernelLaunch(queue, mod->kernels[SKL2_ORD_%s], &launch); }\n",
        cid, k->param_bytes, k->param_bytes ? "buf" : "0", cid);
}

static void emit_c_hdr_runtime_fns(Skl2Buf *out, const Skl2Buf *layout_cases, const Skl2Buf *launch_fns) {
    skl2_buf_puts(out,
        "SKL2_INLINE void Skl2ModuleUnload(Skl2Module *mod) { uint32_t i; if (mod == 0) return; "
        "for (i = 0u; i < (uint32_t)SKL2_ORD_COUNT; ++i) { "
        "if (mod->kernels[i] != 0) SparkDeviceKernelDestroy(mod->kernels[i]); mod->kernels[i] = 0; } "
        "if (mod->library != 0) SparkDeviceLibraryUnload(mod->library); mod->library = 0; }\n"
        "SKL2_INLINE SparkStatus Skl2ModuleLoad(Skl2Module *mod, const char *cubin_path, const char *owner) { "
        "SparkStatus st; uint32_t i; "
        "if (mod == 0 || cubin_path == 0) return SPARK_STATUS_INVALID_ARGUMENT; "
        "memset(mod, 0, sizeof(*mod)); st = SparkDeviceLibraryLoad(&mod->library, cubin_path, owner); "
        "if (st != SPARK_STATUS_OK) return st; "
        "for (i = 0u; i < (uint32_t)SKL2_ORD_COUNT; ++i) { "
        "st = SparkDeviceKernelCreate(&mod->kernels[i], mod->library, kSkl2KernelNames[i]); "
        "if (st != SPARK_STATUS_OK) { Skl2ModuleUnload(mod); return st; } } return SPARK_STATUS_OK; }\n"
        "SKL2_INLINE const SparkDeviceParameter *Skl2KernelLayout("
        "Skl2KernelOrdinal ord, uint32_t *count, uint32_t *bytes) { switch (ord) {\n");
    if (layout_cases->len) {
        skl2_buf_push(out, layout_cases->data, layout_cases->len);
    }
    skl2_buf_puts(out, "\tdefault: *count = 0u; *bytes = 0u; return 0; } }\n");
    if (launch_fns->len) {
        skl2_buf_push(out, launch_fns->data, launch_fns->len);
    }
    skl2_buf_puts(out, "#ifdef __cplusplus\n}\n#endif\n#endif\n");
}

void skl2_emit_c_hdr(Skl2Arena *a, Skl2Err *err, const Skl2CHdrReq *req, Skl2Buf *out) {
    char guard[128] = "LAUNCH";
    Skl2Buf mdefs = {0};
    if (req->plan && req->plan->models.len == 1u) {
        const char *mn = req->plan->models.order[0];
        skl2_cid_upper(mn, guard, sizeof(guard));
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&req->plan->models, mn);
        KvDefJob mj = { a, err, &mdefs, rm->spec, guard, 0, 0 };
        emit_kv_defines(&mj);
    }
    Skl2Map img_cids = {0};
    char **cids = build_unique_cids(a, err, req->images, req->count, &img_cids);
    skl2_buf_printf(out,
        "#ifndef SKL2_%s_H\n#define SKL2_%s_H\n#include <stdint.h>\n#include <string.h>\n"
        "#include \"sparkpipe/spark_device.h\"\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "#if defined(__GNUC__) || defined(__clang__)\n"
        "#define SKL2_INLINE static inline __attribute__((unused))\n#else\n"
        "#define SKL2_INLINE static inline\n#endif\n#define SKL2_%s_ARCH ", guard, guard, guard);
    c_escape_str(out, req->arch ? req->arch : "");
    skl2_buf_push_u8(out, '\n');
    if (mdefs.len) {
        skl2_buf_push(out, mdefs.data, mdefs.len);
    }
    skl2_buf_free(&mdefs);
    skl2_buf_puts(out, "typedef enum Skl2KernelOrdinal { ");
    for (size_t i = 0u; i < req->count; ++i) {
        skl2_buf_printf(out, "SKL2_ORD_%s = %zu, ", cids[i], i);
    }
    skl2_buf_printf(out, "SKL2_ORD_COUNT = %zu } Skl2KernelOrdinal;\n"
        "typedef struct Skl2Module { SparkDeviceLibrary *library; SparkDeviceKernel *kernels[%zu]; } Skl2Module;\n",
        req->count, req->count ? req->count : 1u);
    emit_name_array(out, "", "kSkl2KernelNames", req->images, req->count);
    PolEmitJob pj = { a, err, req->unit, req->plan, &img_cids, "latest", NULL, 0u, out };
    emit_policy_c99(&pj);
    skl2_map_free(&img_cids);
    Skl2Buf layout_cases = {0};
    Skl2Buf launch_fns = {0};
    for (size_t i = 0u; i < req->count; ++i) {
        emit_one_c_hdr_kern(req->images[i], cids[i], out, &layout_cases, &launch_fns);
    }
    emit_c_hdr_runtime_fns(out, &layout_cases, &launch_fns);
    skl2_buf_free(&layout_cases);
    skl2_buf_free(&launch_fns);
}

typedef struct {
    const char *prefix;
    const char *suffix;
    const uint8_t *data;
    size_t len;
    int32_t add_nul;
} HexDeclSpec;

static void emit_hex_decl(Skl2Buf *out, const HexDeclSpec *hs) {
    size_t total = hs->len + (size_t)hs->add_nul;
    skl2_buf_printf(out, "static const uint8_t SKL2_UNUSED k%s%s[%zu] = {\n", hs->prefix, hs->suffix, total);
    for (size_t i = 0u; i < total; i += 24u) {
        skl2_buf_push_u8(out, '\t');
        size_t lim = i + 24u < total ? i + 24u : total;
        for (size_t j = i; j < lim; ++j) {
            skl2_buf_printf(out, "%s0x%02x", j > i ? "," : "", j < hs->len ? hs->data[j] : 0u);
        }
        skl2_buf_puts(out, ",\n");
    }
    skl2_buf_puts(out, "};\n");
}

static void emit_abi_check_fn(Skl2Buf *out, const char *prefix, Skl2KernelImage *const *images, size_t count) {
    skl2_buf_printf(out,
        "#ifndef SPARK_GPU_AI\n#define SPARK_GPU_AI static inline\n#endif\n"
        "SPARK_GPU_AI void %sCheckArgs(uint32_t id, const SparkGpuArg *a, uint32_t n) {\n"
        "#ifdef SPARK_GPU_ABI_ACTIVE\n(void)a; if (!__builtin_constant_p(id)) return;\nswitch (id) {\n",
        prefix);
    for (size_t i = 0u; i < count; ++i) {
        const Skl2KernelImage *k = images[i];
        skl2_buf_printf(out, "case %zuu: if (__builtin_constant_p(n)) { if (n != %zuu) SparkGpuAbiCountFail();",
            i, k->param_count);
        if (k->param_count) {
            skl2_buf_puts(out, " else { ");
            uint32_t prev = 0u;
            for (size_t p = 0u; p < k->param_count; ++p) {
                skl2_buf_printf(out, "SPARK_GPU_ABI_P(a, %zu, %uu, %uu, %uu); ",
                    p, prev, k->params[p].bytes, k->params[p].offset);
                prev = k->params[p].offset + k->params[p].bytes;
            }
            skl2_buf_puts(out, "}");
        }
        skl2_buf_puts(out, " } break;\n");
    }
    skl2_buf_puts(out, "default: SparkGpuAbiIdFail(); break; }\n#else\n(void)id; (void)a; (void)n;\n#endif\n}\n");
}

static void emit_one_embed_wrapper(Skl2Buf *out, const Skl2KernelImage *k,
    const char *prefix, const char *up, const char *cid) {
    skl2_buf_printf(out,
        "static inline SKL2_UNUSED SparkGpuError %s_%s("
        "uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s",
        prefix, cid);
    for (size_t p = 0u; p < k->param_count; ++p) {
        const char *ct = strcmp(k->params[p].kind, "ptr") == 0 ? "const void *" : c99_param_type(k->params[p].kind);
        skl2_buf_printf(out, ct[strlen(ct) - 1u] == '*' ? ", %sp_%zu" : ", %s p_%zu", ct, p);
    }
    skl2_buf_puts(out, ") { ");
    if (!k->param_count) {
        skl2_buf_printf(out, "return %sLaunchArgs((uint32_t)%s_%s, gx, gy, gz, %uu, dep, sh, s, 0, 0u); }\n",
            prefix, up, cid, k->max_threads);
        return;
    }
    skl2_buf_printf(out, "const SparkGpuArg a[%zu] = { ", k->param_count);
    for (size_t p = 0u; p < k->param_count; ++p) {
        const ParamTypeInfo *pt = find_param_type(k->params[p].kind);
        if (p) {
            skl2_buf_puts(out, ", ");
        }
        if (pt) {
            skl2_buf_printf(out, "%s%zu%s", pt->arg_pfx, p, pt->arg_sfx);
        } else {
            skl2_buf_printf(out, "SparkGpuArgBuf(p_%zu, %uu, %uu)", p, k->params[p].bytes, k->params[p].align);
        }
    }
    skl2_buf_printf(out, " }; return %sLaunchArgs((uint32_t)%s_%s, gx, gy, gz, %uu, dep, sh, s, a, %zuu); }\n",
        prefix, up, cid, k->max_threads, k->param_count);
}

static void emit_embed_nvrm_glue(Skl2Buf *out, const char *pfx, const char *up, const char *canon_arch) {
    Skl2Buf arch_lit = {0};
    c_escape_str(&arch_lit, canon_arch);
    skl2_buf_printf(out,
        "#ifdef SPARKPIPE_DEVICE_NVRM\nstruct SparkNvrmBundle;\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "struct SparkNvrmBundle *SparkNvrmBundleAcquireEmbedded("
        "const char *prefix, const char *arch, const char *const *names, uint32_t kernel_count, "
        "const void **key_io, const uint8_t **cubin_io, uint64_t *cubin_bytes_io, "
        "const char **manifest_io, uint64_t *manifest_bytes_io);\n"
        "void SparkNvrmBundleRelease(struct SparkNvrmBundle *bundle);\n#ifdef __cplusplus\n}\n#endif\n#endif\n"
        "SPARK_GPU_AI SparkGpuError %sLaunchArgs(uint32_t id, uint32_t gx, uint32_t gy, uint32_t gz, "
        "uint32_t bx, uint32_t dep, size_t sh, SparkGpuStream s, const SparkGpuArg *a, uint32_t n) { "
        "%sCheckArgs(id, a, n); const void *k = k%sCubin; const uint8_t *c = k%sCubin; "
        "uint64_t cb = (uint64_t)sizeof(k%sCubin); const char *m = (const char *)k%sManifest; "
        "uint64_t mb = (uint64_t)sizeof(k%sManifest) - 1u;\n"
        "#ifdef SPARKPIPE_DEVICE_NVRM\nstruct SparkNvrmBundle *b = SparkNvrmBundleAcquireEmbedded("
        "\"%s\", %s, k%sNames, (uint32_t)%s_COUNT, &k, &c, &cb, &m, &mb);\n"
        "SparkGpuError e = SparkGpuLaunchArgs(k, c, cb, m, mb, k%sNames, (uint32_t)%s_COUNT, "
        "id, gx, gy, gz, bx, 1u, 1u, dep, sh, s, a, n);\n"
        "if (b != 0) SparkNvrmBundleRelease(b);\nreturn e; }\n#else\n"
        "return SparkGpuLaunchArgs(k, c, cb, m, mb, k%sNames, (uint32_t)%s_COUNT, "
        "id, gx, gy, gz, bx, 1u, 1u, dep, sh, s, a, n); }\n#endif\n"
        "#define %s_LAUNCH(id, gx, gy, gz, bx, dep, sh, s, ...) "
        "%sLaunchArgs((id), (gx), (gy), (gz), (bx), (dep), (sh), (s), "
        "(const SparkGpuArg[]){ __VA_ARGS__ }, "
        "(uint32_t)(sizeof((const SparkGpuArg[]){ __VA_ARGS__ }) / sizeof(SparkGpuArg)))\n",
        pfx, pfx, pfx, pfx, pfx, pfx, pfx,
        pfx, (const char *)arch_lit.data, pfx, up,
        pfx, up, pfx, up, up, pfx);
    skl2_buf_free(&arch_lit);
}

void skl2_emit_embed_hdr(Skl2Arena *a, Skl2Err *err, const Skl2EmbedHdrReq *req, Skl2Buf *out) {
    if (!skl2_is_c_ident(req->prefix)) {
        skl2_fail(err, "E_SYNTAX", "<header>", 1,
            "invalid embed C identifier prefix '%s'", req->prefix ? req->prefix : "");
    }
    const char *canon_arch = req->arch ? req->arch : "sm_121a";
    (void)sklc_arch_info(req->arch, NULL, &canon_arch, NULL);
    char up[128];
    char names_id[160];
    skl2_cid_upper(req->prefix, up, sizeof(up));
    snprintf(names_id, sizeof(names_id), "k%sNames", req->prefix);
    Skl2Map seen_cid = {0};
    char **cids = build_unique_cids(a, err, req->images, req->count, &seen_cid);
    skl2_map_free(&seen_cid);
    skl2_buf_printf(out,
        "#ifndef %s_EMBEDDED_H\n#define %s_EMBEDDED_H\n#include <stddef.h>\n#include <stdint.h>\n"
        "#ifndef SKL2_UNUSED\n#if defined(__GNUC__) || defined(__clang__)\n"
        "#define SKL2_UNUSED __attribute__((unused))\n#else\n#define SKL2_UNUSED\n#endif\n#endif\n"
        "enum %sId { ", up, up, req->prefix);
    for (size_t i = 0u; i < req->count; ++i) {
        skl2_buf_printf(out, "%s_%s = %zu, ", up, cids[i], i);
    }
    skl2_buf_printf(out, "%s_COUNT = %zu };\n", up, req->count);
    emit_name_array(out, "SKL2_UNUSED ", names_id, req->images, req->count);
    HexDeclSpec hc = { req->prefix, "Cubin", req->cubin, req->cubin_len, 0 };
    HexDeclSpec hm = { req->prefix, "Manifest", (const uint8_t *)req->manifest, req->manifest_len, 1 };
    emit_hex_decl(out, &hc);
    emit_hex_decl(out, &hm);
    skl2_buf_puts(out, "#ifdef SPARKPIPE_SPARK_GPU_H\n");
    emit_abi_check_fn(out, req->prefix, req->images, req->count);
    emit_embed_nvrm_glue(out, req->prefix, up, canon_arch);
    for (size_t i = 0u; i < req->count; ++i) {
        emit_one_embed_wrapper(out, req->images[i], req->prefix, up, cids[i]);
    }
    skl2_buf_puts(out, "#endif\n#endif\n");
}

static void dump_one_ir_kern(const Skl2LoweredKernel *k, Skl2Buf *out) {
    skl2_buf_puts(out, "{\"name\":");
    json_escape(out, k->name);
    skl2_buf_printf(out, ",\"block\":%u,\"regs\":%u,\"pdl\":%s,\"cluster\":",
        k->block, k->regs, k->pdl ? "true" : "false");
    if (k->has_cluster) {
        skl2_buf_printf(out, "[%u,%u,%u]", k->cluster[0], k->cluster[1], k->cluster[2]);
    } else {
        skl2_buf_puts(out, "null");
    }
    skl2_buf_puts(out, ",\"params\":[");
    for (size_t p = 0u; p < k->param_count; ++p) {
        const Skl2LoweredParam *lp = &k->params[p];
        if (p) {
            skl2_buf_push_u8(out, ',');
        }
        skl2_buf_puts(out, "{\"name\":");
        json_escape(out, lp->name);
        skl2_buf_puts(out, ",\"type\":");
        json_escape(out, lp->is_blob ? "blob" : lp->type);
        skl2_buf_printf(out, ",\"is_ptr\":%s,\"blob_bytes\":%u,\"blob_align\":%u}",
            lp->is_ptr ? "true" : "false", lp->blob_bytes, lp->blob_align);
    }
    skl2_buf_puts(out, "],\"body\":");
    canon_stmts_json(&k->body, out, 1);
    skl2_buf_push_u8(out, '}');
}

void skl2_dump_ir_json(const Skl2LoweredProg *prog, Skl2Buf *out) {
    skl2_buf_puts(out, "{\"consts\":{");
    for (size_t i = 0u; i < prog->consts.len; ++i) {
        const char *k = prog->consts.order[i];
        const Skl2MetaVal *mv = (const Skl2MetaVal *)skl2_map_get(&prog->consts, k);
        if (i) {
            skl2_buf_push_u8(out, ',');
        }
        json_escape(out, k);
        skl2_buf_push_u8(out, ':');
        if (mv->kind == META_FLOAT) {
            canon_double_json(mv->fval, out);
        } else if (mv->is_u64) {
            skl2_buf_printf(out, "%" PRIu64, (uint64_t)mv->ival);
        } else {
            skl2_buf_printf(out, "%" PRId64, mv->ival);
        }
    }
    skl2_buf_puts(out, "},\"kernels\":[");
    for (size_t i = 0u; i < prog->kernel_count; ++i) {
        if (i) {
            skl2_buf_push_u8(out, ',');
        }
        dump_one_ir_kern(prog->kernels[i], out);
    }
    skl2_buf_puts(out, "]}\n");
}
