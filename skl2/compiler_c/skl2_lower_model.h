static int32_t parse_ver_num(Skl2Err *err, const char *v, uint64_t *out_num) {
    if (!v || v[0] != 'v' || !v[1]) {
        return 0;
    }
    for (size_t i = 1u; v[i]; ++i) {
        if (!isdigit((uint8_t)v[i])) {
            return 0;
        }
    }
    char *end = NULL;
    errno = 0;
    uint64_t n = strtoull(v + 1, &end, 10);
    if (errno == ERANGE || !end || *end != '\0') {
        skl2_fail(err, "E_VERSION", "<input>", 1, "version '%s' exceeds 64-bit range", v);
    }
    *out_num = n;
    return 1;
}

static int32_t ver_gt(Skl2Err *err, const char *a, const char *b) {
    uint64_t na = 0u;
    uint64_t nb = 0u;
    int32_t ia = parse_ver_num(err, a, &na);
    int32_t ib = parse_ver_num(err, b, &nb);
    if (ia != ib) {
        return ia > ib;
    }
    if (ia && na != nb) {
        return na > nb;
    }
    return strcmp(a, b) > 0;
}

const char *skl2_resolve_ver_req(Skl2Err *err, const Skl2VerReq *req, void **out_obj) {
    Skl2Map *vers = (Skl2Map *)skl2_map_get(req->table, req->name);
    if (!vers || !vers->len) {
        skl2_fail(err, "E_REF", "<input>", 1, "unknown %s '%s'", req->kind, req->name);
    }
    const char *pick = req->version;
    uint64_t vdummy = 0u;
    if (!pick || strcmp(pick, "latest") == 0) {
        pick = vers->order[0];
        (void)parse_ver_num(err, pick, &vdummy);
        for (size_t i = 1u; i < vers->len; ++i) {
            if (ver_gt(err, vers->order[i], pick)) {
                pick = vers->order[i];
            }
        }
    } else {
        (void)parse_ver_num(err, pick, &vdummy);
        if (!skl2_map_has(vers, pick)) {
            skl2_fail(err, "E_VERSION", "<input>", 1, "%s %s@%s not found", req->kind, req->name, pick);
        }
    }
    if (out_obj) {
        *out_obj = skl2_map_get(vers, pick);
    }
    return pick;
}

static void match_one_avail(const char *nm, Skl2KvVal *const *patterns, size_t pat_count, Skl2Map *out_picked) {
    int32_t inc = 0;
    int32_t exc = 0;
    for (size_t p = 0u; p < pat_count; ++p) {
        if (patterns[p]->kind != KV_STR || !patterns[p]->sval) {
            continue;
        }
        const char *pat = patterns[p]->sval;
        if (pat[0] == '!' && skl2_fnmatch(pat + 1, nm)) {
            exc = 1;
        } else if (pat[0] != '!' && skl2_fnmatch(pat, nm)) {
            inc = 1;
        }
    }
    if (inc && !exc) {
        skl2_map_set(out_picked, nm, (void *)1);
    }
}

void skl2_match_bundle_patterns(const Skl2Map *avail, Skl2KvVal *const *patterns,
    size_t pat_count, Skl2Map *out_picked) {
    for (size_t i = 0u; i < avail->len; ++i) {
        match_one_avail(avail->order[i], patterns, pat_count, out_picked);
    }
}

static void add_kernel_val(const Skl2KvVal *v, const Skl2Map *avail, Skl2Map *om, Skl2Vec *ov) {
    if (!v || v->kind != KV_STR || (avail && !skl2_map_has(avail, v->sval))) {
        return;
    }
    if (om) {
        skl2_map_set(om, v->sval, (void *)1);
    }
    if (ov) {
        skl2_vec_push(ov, (void *)v->sval);
    }
}

static void collect_variant_kernels(const Skl2KvBlock *vs, const Skl2Map *avail,
    Skl2Map *om, Skl2Vec *ov, int32_t include_list) {
    if (!vs) {
        return;
    }
    add_kernel_val((const Skl2KvVal *)skl2_map_get(&vs->fields, "kernel"), avail, om, ov);
    if (!include_list) {
        return;
    }
    Skl2KvVal *kns = (Skl2KvVal *)skl2_map_get(&vs->fields, "kernels");
    if (kns && kns->kind == KV_LIST) {
        for (size_t j = 0u; j < kns->count; ++j) {
            add_kernel_val(kns->items[j], avail, om, ov);
        }
    }
}

void skl2_select_prim_req(Skl2Arena *a, Skl2Err *err, const Skl2PrimSelReq *req) {
    for (size_t i = 0u; i < req->spec_count; ++i) {
        const char *pname = NULL;
        const char *pver = NULL;
        split_ver_spec(a, req->prim_specs[i], &pname, &pver);
        void *obj_p = NULL;
        skl2_resolve_version(err, &req->unit->primitives, pname, pver, "primitive", &obj_p);
        Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
        Skl2KvVal *bs = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "bundle_select");
        if (bs && bs->kind == KV_LIST) {
            skl2_match_bundle_patterns(req->avail, bs->items, bs->count, req->out_picked);
        }
        Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
        if (!vars || vars->kind != KV_BLOCK) {
            continue;
        }
        for (size_t v = 0u; v < vars->block->fields.len; ++v) {
            Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars->block->fields, vars->block->fields.order[v]);
            collect_variant_kernels(vs && vs->kind == KV_BLOCK ? vs->block : NULL, req->avail, req->out_picked,
                NULL, 1);
        }
    }
}

static Skl2KvVal *merge_fusions_kv(Skl2Arena *a, const Skl2KvVal *old, const Skl2KvVal *v) {
    Skl2KvVal *nv = ARENA_NEW(a, Skl2KvVal);
    size_t old_n = (old && old->kind == KV_FUSIONS) ? old->fusion_count : 0u;
    nv->kind = KV_FUSIONS;
    nv->fusion_count = old_n + v->fusion_count;
    nv->fusions = ARENA_ARR(a, Skl2Fusion, nv->fusion_count);
    if (old_n) {
        memcpy(nv->fusions, old->fusions, old_n * sizeof(Skl2Fusion));
    }
    if (v->fusion_count) {
        memcpy(nv->fusions + old_n, v->fusions, v->fusion_count * sizeof(Skl2Fusion));
    }
    return nv;
}

static Skl2KvVal *merge_uses_kv(Skl2Arena *a, const Skl2KvVal *old, const Skl2KvVal *v) {
    Skl2Map by_ref = {0};
    Skl2KvVal *nv = ARENA_NEW(a, Skl2KvVal);
    if (old && old->kind == KV_USES) {
        for (size_t u = 0u; u < old->use_count; ++u) {
            skl2_map_set(&by_ref, old->uses[u].ref, (void *)old->uses[u].version);
        }
    }
    for (size_t u = 0u; u < v->use_count; ++u) {
        skl2_map_set(&by_ref, v->uses[u].ref, (void *)v->uses[u].version);
    }
    nv->kind = KV_USES;
    nv->use_count = by_ref.len;
    nv->uses = ARENA_ARR(a, Skl2UseDef, by_ref.len);
    for (size_t u = 0u; u < by_ref.len; ++u) {
        const char *ver = (const char *)skl2_map_get(&by_ref, by_ref.order[u]);
        nv->uses[u] = (Skl2UseDef){ .ref = by_ref.order[u], .version = ver };
    }
    skl2_map_free(&by_ref);
    return nv;
}

static Skl2KvBlock *deep_merge_block(Skl2Arena *a, const Skl2KvBlock *base, const Skl2KvBlock *delta) {
    Skl2KvBlock *res = ARENA_NEW(a, Skl2KvBlock);
    if (base) {
        map_copy_vals(&base->fields, &res->fields, NULL);
    }
    if (!delta) {
        return res;
    }
    for (size_t i = 0u; i < delta->fields.len; ++i) {
        const char *k = delta->fields.order[i];
        Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&delta->fields, k);
        Skl2KvVal *old = (Skl2KvVal *)skl2_map_get(&res->fields, k);
        if (strcmp(k, "overrides") == 0 && v->kind == KV_BLOCK) {
            res = deep_merge_block(a, res, v->block);
        } else if (strcmp(k, "fusions") == 0 && v->kind == KV_FUSIONS) {
            skl2_map_set(&res->fields, "fusions", merge_fusions_kv(a, old, v));
        } else if (strcmp(k, "uses") == 0 && v->kind == KV_USES) {
            skl2_map_set(&res->fields, "uses", merge_uses_kv(a, old, v));
        } else if (v->kind == KV_BLOCK && old && old->kind == KV_BLOCK) {
            Skl2KvVal *nv = ARENA_NEW(a, Skl2KvVal);
            nv->kind = KV_BLOCK;
            nv->block = deep_merge_block(a, old->block, v->block);
            skl2_map_set(&res->fields, k, nv);
        } else {
            skl2_map_set(&res->fields, k, v);
        }
    }
    return res;
}

static uint32_t count_leaf_fields(const Skl2KvBlock *blk) {
    uint32_t total = 0u;
    if (!blk) {
        return 0u;
    }
    for (size_t i = 0u; i < blk->fields.len; ++i) {
        Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, blk->fields.order[i]);
        if (v->kind == KV_FUSIONS) {
            total += (uint32_t)v->fusion_count;
        } else if (v->kind == KV_USES) {
            total += (uint32_t)v->use_count;
        } else if (v->kind == KV_BLOCK) {
            total += count_leaf_fields(v->block);
        } else {
            total += 1u;
        }
    }
    return total;
}

static const char *kv_str_or(const Skl2KvBlock *blk, const char *k, const char *def) {
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, k);
    return (v && v->kind == KV_STR) ? v->sval : def;
}

static int64_t kv_int_or(const Skl2KvBlock *blk, const char *k, int64_t def) {
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, k);
    if (v && v->kind == KV_INT) {
        return v->ival;
    }
    return (v && v->kind == KV_BOOL) ? v->bval : def;
}

static int32_t kv_bool_or(const Skl2KvBlock *blk, const char *k, int32_t def) {
    Skl2KvVal *v = (Skl2KvVal *)skl2_map_get(&blk->fields, k);
    if (v && v->kind == KV_BOOL) {
        return v->bval;
    }
    return (v && v->kind == KV_INT) ? (v->ival != 0) : def;
}

static void map_set_meta_int(Skl2Arena *a, Skl2Map *m, const char *k, int64_t v) {
    Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal);
    *mv = (Skl2MetaVal){ .kind = META_INT, .ival = v };
    skl2_map_set(m, k, mv);
}

static void map_set_meta_str(Skl2Arena *a, Skl2Map *m, const char *k, const char *v) {
    Skl2MetaVal *mv = ARENA_NEW(a, Skl2MetaVal);
    *mv = (Skl2MetaVal){ .kind = META_STR, .sval = v };
    skl2_map_set(m, k, mv);
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2Unit *unit;
    const Skl2Map *ctx;
} PrimEvalEnv;

static const char *eval_policy_rules(Skl2Arena *a, const Skl2Policy *pol, const Skl2Map *ctx) {
    for (size_t r = 0u; r < pol->rule_count; ++r) {
        Skl2MetaVal mv;
        if (skl2_try_eval_meta(a, pol->rules[r].cond, ctx, &mv) && skl2_meta_truthy(&mv)) {
            return pol->rules[r].target;
        }
    }
    return pol->default_target;
}

static const char *select_prim_variant(const PrimEvalEnv *pe, const char *pname, const char *ver,
    const char **out_ver, Skl2KvBlock **out_vspec) {
    void *obj_p = NULL;
    const char *actual_v = skl2_resolve_version(pe->err, &pe->unit->primitives, pname, ver, "primitive", &obj_p);
    Skl2PrimDef *pd = (Skl2PrimDef *)obj_p;
    if (out_ver) {
        *out_ver = actual_v;
    }
    const char *chosen = NULL;
    Skl2KvVal *pol_v = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "policy");
    Skl2KvVal *vars = (Skl2KvVal *)skl2_map_get(&pd->spec->fields, "variants");
    if (pol_v && pol_v->kind == KV_POLICY && pol_v->policy) {
        validate_policy(pe->a, pe->err, pd, pol_v->policy, vars);
        chosen = eval_policy_rules(pe->a, pol_v->policy, pe->ctx);
    }
    if (!chosen && vars && vars->kind == KV_BLOCK && vars->block->fields.len) {
        chosen = vars->block->fields.order[0];
    }
    if (out_vspec) {
        *out_vspec = NULL;
        if (chosen && vars && vars->kind == KV_BLOCK) {
            Skl2KvVal *vs = (Skl2KvVal *)skl2_map_get(&vars->block->fields, chosen);
            if (vs && vs->kind == KV_BLOCK) {
                *out_vspec = vs->block;
            }
        }
    }
    return chosen;
}

static const char *resolve_prim_use(const PrimEvalEnv *pe, Skl2ResolvedModel *rm,
    const char *ref, const char *ver, int32_t flags) {
    if (!skl2_map_has(&pe->unit->primitives, ref)) {
        return NULL;
    }
    const char *pv = NULL;
    Skl2KvBlock *vs = NULL;
    const char *var = select_prim_variant(pe, ref, ver, &pv, &vs);
    int32_t only_missing = (flags & 1) != 0;
    int32_t inc_list = (flags & 2) != 0;
    if (!only_missing || !skl2_map_has(&rm->resolved_primitives, ref)) {
        skl2_map_set(&rm->resolved_primitives, ref, skl2_arena_sprintf(pe->a, "%s:%s", pv, var ? var : ""));
    }
    collect_variant_kernels(vs, NULL, NULL, &rm->compiled_kernels, inc_list);
    return var;
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2Unit *unit;
    Skl2Vec *chain_out;
} ModelInhCtx;

static Skl2KvBlock *resolve_model_rec(const ModelInhCtx *mc, const char *name,
    const char *ver, const char **stack, size_t depth) {
    if (is_in_list(name, stack, depth)) {
        skl2_fail(mc->err, "E_CYCLE", "<input>", 1, "cyclic model inheritance involving '%s'", name);
    }
    void *obj_p = NULL;
    const char *actual_v = skl2_resolve_version(mc->err, &mc->unit->models, name, ver, "model", &obj_p);
    Skl2ModelDef *md = (Skl2ModelDef *)obj_p;
    VEC_PUSHF(mc->a, mc->chain_out, "%s@%s", name, actual_v);
    if (md->extends) {
        const char *ns[64];
        if (depth >= 63u) {
            skl2_fail(mc->err, "E_CYCLE", "<input>", 1, "model inheritance too deep");
        }
        if (depth) {
            memcpy(ns, stack, depth * sizeof(*ns));
        }
        ns[depth] = name;
        Skl2KvBlock *parent = resolve_model_rec(mc, md->extends, md->extends_version, ns, depth + 1u);
        return deep_merge_block(mc->a, parent, md->spec);
    }
    return deep_merge_block(mc->a, NULL, md->spec);
}

static void collect_model_fusions(Skl2Arena *a, Skl2ResolvedModel *rm, Skl2Map *fused_tags) {
    Skl2KvVal *fuv = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, "fusions");
    if (!fuv || fuv->kind != KV_FUSIONS) {
        return;
    }
    for (size_t fi = 0u; fi < fuv->fusion_count; ++fi) {
        skl2_map_set(fused_tags, fuv->fusions[fi].rhs, (void *)1);
        Skl2Buf fb = {0};
        for (size_t li = 0u; li < fuv->fusions[fi].lhs_count; ++li) {
            if (li) {
                skl2_buf_push_u8(&fb, '+');
            }
            skl2_buf_puts(&fb, fuv->fusions[fi].lhs[li]);
        }
        skl2_buf_printf(&fb, "->%s", fuv->fusions[fi].rhs);
        skl2_vec_push(&rm->fusions, skl2_arena_strdup(a, (const char *)fb.data));
        skl2_buf_free(&fb);
    }
}

static const char *resolve_model_prims(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, Skl2ResolvedModel *rm) {
    Skl2Map ar_ctx = {0};
    map_set_meta_int(a, &ar_ctx, "msg_bytes", kv_int_or(rm->spec, "hidden", 4096) * 2);
    map_set_meta_int(a, &ar_ctx, "ranks", kv_int_or(rm->spec, "tp_degree", 16));
    map_set_meta_str(a, &ar_ctx, "topology", kv_str_or(rm->spec, "topology", "hybrid_mode0"));
    map_set_meta_str(a, &ar_ctx, "mixer", kv_str_or(rm->spec, "mixer", "gqa"));
    map_set_meta_str(a, &ar_ctx, "head_codec", kv_str_or(rm->spec, "head_codec", "FP8_E4M3"));
    map_set_meta_int(a, &ar_ctx, "batch", 1);
    map_set_meta_int(a, &ar_ctx, "fuse_rope", 0);
    map_set_meta_int(a, &ar_ctx, "fuse_residual", 1);
    PrimEvalEnv pe = { a, err, unit, &ar_ctx };
    for (size_t ui = 0u; ui < unit->uses.len; ++ui) {
        Skl2UseDef *u = (Skl2UseDef *)unit->uses.items[ui];
        (void)resolve_prim_use(&pe, rm, u->ref, u->version, 2);
    }
    Skl2KvVal *su = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, "uses");
    if (su && su->kind == KV_USES) {
        for (size_t ui = 0u; ui < su->use_count; ++ui) {
            (void)resolve_prim_use(&pe, rm, su->uses[ui].ref, su->uses[ui].version, 2);
        }
    }
    const char *tp = kv_str_or(rm->spec, "tp_collective", NULL);
    if (!tp) {
        tp = resolve_prim_use(&pe, rm, "std.allreduce", "latest", 1);
    }
    skl2_map_free(&ar_ctx);
    return tp ? tp : "hybrid_inline_128";
}

static void add_mixer_kernels(Skl2Arena *a, Skl2ResolvedModel *rm, const char *mixer, const char *act) {
    if (strcmp(mixer, "mla") == 0 || strcmp(mixer, "mla_sparse") == 0) {
        VEC_PUSHF(a, &rm->kernels, "attention.mla_%s", act);
        if (strcmp(mixer, "mla_sparse") == 0 || kv_bool_or(rm->spec, "sparse_indexer", 0)) {
            skl2_vec_push(&rm->kernels, (void *)"route_topk.sparse_indexer_topk");
        }
    } else if (strcmp(mixer, "hybrid_gdn") == 0 || strcmp(mixer, "hybrid_kda") == 0) {
        VEC_PUSHF(a, &rm->kernels, "recurrent.%s_decode_%s", strchr(mixer, '_') + 1, act);
        skl2_vec_push(&rm->kernels, (void *)"recurrent.causal_conv1d_swish");
        VEC_PUSHF(a, &rm->kernels, "attention.gqa_%s", act);
    } else {
        VEC_PUSHF(a, &rm->kernels, "attention.%s_%s", mixer, act);
    }
}

static void populate_model_kernels(Skl2Arena *a, Skl2ResolvedModel *rm, const Skl2Map *fused_tags, const char *tp) {
    const char *codec = kv_str_or(rm->spec, "weight_codec", "BF16");
    const char *act = kv_str_or(rm->spec, "act_dtype", "bf16");
    const char *norm = kv_str_or(rm->spec, "norm", "rmsnorm");
    const char *mixer = kv_str_or(rm->spec, "mixer", "gqa");
    const char *ffn = kv_str_or(rm->spec, "ffn", "swiglu");
    char *codec_l = str_lower(a, codec);
    VEC_PUSHF(a, &rm->kernels, "linear.skinny_gemv.%s_%s", codec_l, act);
    VEC_PUSHF(a, &rm->kernels, "linear.mma_gemm.%s_%s", codec_l, act);
    const char *nf_tpl = skl2_map_has(fused_tags, "fused_residual_rmsnorm")
        ? "norm_rope.fused_residual_%s_%s" : "norm_rope.%s_%s";
    VEC_PUSHF(a, &rm->kernels, nf_tpl, norm, act);
    if (kv_bool_or(rm->spec, "rope", 1)) {
        VEC_PUSHF(a, &rm->kernels, "norm_rope.rope_%s_%s", kv_str_or(rm->spec, "rope_mode", "neox"), act);
    }
    add_mixer_kernels(a, rm, mixer, act);
    int64_t moe_e = kv_int_or(rm->spec, "moe_experts", 0);
    if (moe_e) {
        VEC_PUSHF(a, &rm->kernels, "route_topk.moe_router_e%" PRId64 "_k%" PRId64,
            moe_e, kv_int_or(rm->spec, "moe_topk", 8));
        VEC_PUSHF(a, &rm->kernels, "moe.grouped_linear_%s_%s",
            str_lower(a, kv_str_or(rm->spec, "moe_codec", codec)), act);
    }
    if (skl2_map_has(fused_tags, "swiglu_linear") || strcmp(ffn, "swiglu") == 0) {
        VEC_PUSHF(a, &rm->kernels, "epilogue.swiglu_%s", act);
    } else if (strcmp(ffn, "situ") == 0) {
        VEC_PUSHF(a, &rm->kernels, "epilogue.situ_%s", act);
    }
    VEC_PUSHF(a, &rm->kernels, "head.certified_%s", str_lower(a, kv_str_or(rm->spec, "head_codec", "FP8_E4M3")));
    if (skl2_map_has(fused_tags, "ar_rmsnorm")) {
        VEC_PUSHF(a, &rm->kernels, "allreduce.%s_fused_%s", tp, norm);
    } else {
        VEC_PUSHF(a, &rm->kernels, "allreduce.%s", tp);
    }
    vec_sort_dedup(&rm->kernels);
    vec_sort_dedup(&rm->compiled_kernels);
}

static Skl2ResolvedModel *resolve_single_model(Skl2Arena *a, Skl2Err *err,
    const Skl2Unit *unit, const char *spec_str) {
    const char *mname = NULL;
    const char *mver = NULL;
    split_ver_spec(a, spec_str, &mname, &mver);
    Skl2ResolvedModel *rm = ARENA_NEW(a, Skl2ResolvedModel);
    rm->name = mname;
    ModelInhCtx mc = { a, err, unit, &rm->inheritance };
    rm->spec = resolve_model_rec(&mc, mname, mver, NULL, 0u);
    void *mobj = NULL;
    rm->version = skl2_resolve_version(err, &unit->models, mname, mver, "model", &mobj);
    rm->resolved_fields = count_leaf_fields(rm->spec);
    rm->diff_fields = count_leaf_fields(((Skl2ModelDef *)mobj)->spec);
    Skl2Map fused_tags = {0};
    collect_model_fusions(a, rm, &fused_tags);
    const char *tp = resolve_model_prims(a, err, unit, rm);
    populate_model_kernels(a, rm, &fused_tags, tp);
    skl2_map_free(&fused_tags);
    return rm;
}

static void collect_target_models(const Skl2Unit *unit, const char **names, size_t count, Skl2Vec *targets) {
    if (names && count) {
        for (size_t i = 0u; i < count; ++i) {
            skl2_vec_push(targets, (void *)names[i]);
        }
        return;
    }
    for (size_t i = 0u; i < unit->models.len; ++i) {
        if (!str_starts_with(unit->models.order[i], "Reference")) {
            skl2_vec_push(targets, (void *)unit->models.order[i]);
        }
    }
}

Skl2ModelPlan *skl2_resolve_models(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit,
    const char **model_names, size_t model_count) {
    Skl2Vec targets = {0};
    collect_target_models(unit, model_names, model_count, &targets);
    Skl2ModelPlan *plan = ARENA_NEW(a, Skl2ModelPlan);
    Skl2Map kernel_reg = {0};
    size_t total_slots = 0u;
    for (size_t t = 0u; t < targets.len; ++t) {
        Skl2ResolvedModel *rm = resolve_single_model(a, err, unit, (const char *)targets.items[t]);
        for (size_t ki = 0u; ki < rm->kernels.len; ++ki) {
            const char *kn = (const char *)rm->kernels.items[ki];
            Skl2Vec *ml = (Skl2Vec *)skl2_map_get(&kernel_reg, kn);
            if (!ml) {
                ml = ARENA_NEW(a, Skl2Vec);
                skl2_map_set(&kernel_reg, kn, ml);
            }
            skl2_vec_push(ml, (void *)rm->name);
        }
        total_slots += rm->kernels.len;
        skl2_map_set(&plan->models, rm->name, rm);
    }
    skl2_vec_free(&targets);
    size_t un = 0u;
    const char **uks = map_sorted_keys(&kernel_reg, 0, &un);
    for (size_t i = 0u; i < un; ++i) {
        skl2_vec_push(&plan->unique_kernels, (void *)uks[i]);
        Skl2Vec *ml = (Skl2Vec *)skl2_map_get(&kernel_reg, uks[i]);
        if (ml->len > 1u) {
            skl2_map_set(&plan->shared_kernels, uks[i], ml);
        }
    }
    skl2_xfree(uks);
    double raw = 1.0 - ((double)plan->unique_kernels.len / (double)(total_slots ? total_slots : 1u));
    plan->dedup_ratio = floor(raw * 10000.0 + 0.5) / 10000.0;
    skl2_map_free(&kernel_reg);
    return plan;
}
