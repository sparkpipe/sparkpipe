static int32_t parse_ver_num(sk_erp err, sk_cstr v, sk_u64p out_num) {
    if (!v || v[0] != 'v' || !v[1])
        return 0;
    for (size_t i = 1u; v[i]; ++i) {
        if (!isdigit((uint8_t)v[i]))
            return 0;
    }
    sk_str end = NULL;
    errno = 0;
    uint64_t n = strtoull(v + 1, &end, 10);
    if (errno == ERANGE || !end || *end != '\0')
        skl2_fail(err, "E_VERSION", "<input>", 1, "version '%s' exceeds 64-bit range", v);
    *out_num = n;
    return 1;
}

static int32_t ver_gt(sk_erp err, sk_cstr a, sk_cstr b) {
    uint64_t na = 0u, nb = 0u;
    int32_t ia = parse_ver_num(err, a, &na), ib = parse_ver_num(err, b, &nb);
    if (ia != ib)
        return ia > ib;
    return (ia && na != nb) ? na > nb : strcmp(a, b) > 0;
}

sk_cstr skl2_resolve_ver_req(sk_erp err, sk_ct45 *req, sk_vpp out_obj) {
    sk_mpp vers = skl2_map_get(req->table, req->name);
    if (!vers || !vers->len)
        skl2_fail(err, "E_REF", "<input>", 1, "unknown %s '%s'", req->kind, req->name);
    sk_cstr pick = req->version;
    uint64_t vdummy = 0u;
    if (!pick || skl2_streq(pick, "latest")) {
        pick = vers->order[0];
        parse_ver_num(err, pick, &vdummy);
        for (size_t i = 1u; i < vers->len; ++i) {
            if (ver_gt(err, vers->order[i], pick))
                pick = vers->order[i];
        }
    } else {
        parse_ver_num(err, pick, &vdummy);
        if (!skl2_map_has(vers, pick))
            skl2_fail(err, "E_VERSION", "<input>", 1, "%s %s@%s not found", req->kind, req->name, pick);
    }
    if (out_obj)
        *out_obj = skl2_map_get(vers, pick);
    return pick;
}

static void match_one_avail(sk_cstr nm, Skl2KvVal *const *patterns, size_t pat_count, sk_mpp out_picked) {
    int32_t inc = 0, exc = 0;
    for (size_t p = 0u; p < pat_count; ++p) {
        if (patterns[p]->kind != KV_STR || !patterns[p]->sval)
            continue;
        sk_cstr pat = patterns[p]->sval;
        if (pat[0] == '!' && skl2_fnmatch(pat + 1, nm))
            exc = 1;
        else if (pat[0] != '!' && skl2_fnmatch(pat, nm))
            inc = 1;
    }
    if (inc && !exc)
        skl2_map_set(out_picked, nm, (sk_vp)1);
}

void skl2_match_bundle_patterns(sk_cmpp avail, Skl2KvVal *const *patterns,
    size_t pat_count, sk_mpp out_picked) {
    for (size_t i = 0u; i < avail->len; ++i)
        match_one_avail(avail->order[i], patterns, pat_count, out_picked);
}

static void add_kernel_val(sk_ckvp v, sk_cmpp avail, sk_mpp om, sk_vcp ov) {
    if (!v || v->kind != KV_STR || (avail && !skl2_map_has(avail, v->sval)))
        return;
    if (om)
        skl2_map_set(om, v->sval, (sk_vp)1);
    if (ov)
        skl2_vec_push(ov, (sk_vp)v->sval);
}

static void collect_variant_kernels(sk_ckbp vs, sk_cmpp avail,
    sk_mpp om, sk_vcp ov, int32_t include_list) {
    if (!vs)
        return;
    add_kernel_val((sk_ckvp)SK_MG(vs->fields, "kernel"), avail, om, ov);
    if (!include_list)
        return;
    sk_kvp kns = SK_MG(vs->fields, "kernels");
    if (kns && kns->kind == KV_LIST) {
        for (size_t j = 0u; j < kns->count; ++j)
            add_kernel_val(kns->items[j], avail, om, ov);
    }
}

void skl2_select_prim_req(sk_arp a, sk_erp err, sk_ct46 *req) {
    for (size_t i = 0u; i < req->spec_count; ++i) {
        sk_ch *pname = NULL, *pver = NULL;
        split_ver_spec(a, req->prim_specs[i], &pname, &pver);
        sk_vp obj_p = NULL;
        skl2_resolve_version(err, &req->unit->primitives, pname, pver, "primitive", &obj_p);
        sk_pdp pd = (sk_pdp)obj_p;
        sk_kvp bs = SK_MG(pd->spec->fields, "bundle_select");
        if (bs && bs->kind == KV_LIST)
            skl2_match_bundle_patterns(req->avail, bs->items, bs->count, req->out_picked);
        sk_kvp vars = SK_MG(pd->spec->fields, "variants");
        if (!vars || vars->kind != KV_BLOCK)
            continue;
        for (size_t v = 0u; v < vars->block->fields.len; ++v) {
            sk_kvp vs = SK_MG(vars->block->fields, vars->block->fields.order[v]);
            collect_variant_kernels(vs && vs->kind == KV_BLOCK ? vs->block : NULL, req->avail, req->out_picked,
                NULL, 1);
        }
    }
}

static sk_kvp merge_fusions_kv(sk_arp a, sk_ckvp old, sk_ckvp v) {
    sk_kvp nv = ARENA_NEW(a, Skl2KvVal);
    size_t old_n = (old && old->kind == KV_FUSIONS) ? old->fusion_count : 0u;
    nv->kind = KV_FUSIONS;
    nv->fusion_count = old_n + v->fusion_count;
    nv->fusions = ARENA_ARR(a, Skl2Fusion, nv->fusion_count);
    if (old_n)
        memcpy(nv->fusions, old->fusions, old_n * sizeof(Skl2Fusion));
    if (v->fusion_count)
        memcpy(nv->fusions + old_n, v->fusions, v->fusion_count * sizeof(Skl2Fusion));
    return nv;
}

static sk_kvp merge_uses_kv(sk_arp a, sk_ckvp old, sk_ckvp v) {
    Skl2Map by_ref = {0};
    sk_kvp nv = ARENA_NEW(a, Skl2KvVal);
    if (old && old->kind == KV_USES) {
        for (size_t u = 0u; u < old->use_count; ++u)
            SK_MS(by_ref, old->uses[u].ref, (sk_vp)old->uses[u].version);
    }
    for (size_t u = 0u; u < v->use_count; ++u)
        SK_MS(by_ref, v->uses[u].ref, (sk_vp)v->uses[u].version);
    nv->kind = KV_USES;
    nv->use_count = by_ref.len;
    nv->uses = ARENA_ARR(a, Skl2UseDef, by_ref.len);
    for (size_t u = 0u; u < by_ref.len; ++u) {
        sk_cstr ver = SK_MG(by_ref, by_ref.order[u]);
        nv->uses[u] = (Skl2UseDef){ .ref = by_ref.order[u], .version = ver };
    }
    SK_MF(by_ref);
    return nv;
}

static sk_kbp deep_merge_block(sk_arp a, sk_ckbp base, sk_ckbp delta) {
    sk_kbp res = ARENA_NEW(a, Skl2KvBlock);
    if (base)
        map_copy_vals(&base->fields, &res->fields, NULL);
    if (!delta)
        return res;
    for (size_t i = 0u; i < delta->fields.len; ++i) {
        sk_cstr k = delta->fields.order[i];
        sk_kvp v = SK_MG(delta->fields, k), old = SK_MG(res->fields, k);
        if (skl2_streq(k, "overrides") && v->kind == KV_BLOCK)
            res = deep_merge_block(a, res, v->block);
        else if (skl2_streq(k, "fusions") && v->kind == KV_FUSIONS)
            SK_MS(res->fields, "fusions", merge_fusions_kv(a, old, v));
        else if (skl2_streq(k, "uses") && v->kind == KV_USES)
            SK_MS(res->fields, "uses", merge_uses_kv(a, old, v));
        else if (v->kind == KV_BLOCK && old && old->kind == KV_BLOCK) {
            sk_kvp nv = ARENA_NEW(a, Skl2KvVal);
            nv->kind = KV_BLOCK;
            nv->block = deep_merge_block(a, old->block, v->block);
            SK_MS(res->fields, k, nv);
        } else
            SK_MS(res->fields, k, v);
    }
    return res;
}

static uint32_t count_leaf_fields(sk_ckbp blk) {
    uint32_t total = 0u;
    if (!blk)
        return 0u;
    for (size_t i = 0u; i < blk->fields.len; ++i) {
        sk_kvp v = SK_MG(blk->fields, blk->fields.order[i]);
        if (v->kind == KV_FUSIONS)
            total += (uint32_t)v->fusion_count; else if (v->kind == KV_USES)
            total += (uint32_t)v->use_count; else if (v->kind == KV_BLOCK)
            total += count_leaf_fields(v->block); else {
            total += 1u;
        }
    }
    return total;
}

static sk_cstr kv_str_or(sk_ckbp blk, sk_cstr k, sk_cstr def) {
    sk_kvp v = SK_MG(blk->fields, k);
    return (v && v->kind == KV_STR) ? v->sval : def;
}

static int64_t kv_int_or(sk_ckbp blk, sk_cstr k, int64_t def) {
    sk_kvp v = SK_MG(blk->fields, k);
    if (v && v->kind == KV_INT)
        return v->ival;
    return (v && v->kind == KV_BOOL) ? v->bval : def;
}

static int32_t kv_bool_or(sk_ckbp blk, sk_cstr k, int32_t def) {
    sk_kvp v = SK_MG(blk->fields, k);
    if (v && v->kind == KV_BOOL)
        return v->bval;
    return (v && v->kind == KV_INT) ? (v->ival != 0) : def;
}

static void map_set_meta_int(sk_arp a, sk_mpp m, sk_cstr k, int64_t v) {
    sk_mvp mv = ARENA_NEW(a, Skl2MetaVal);
    *mv = (Skl2MetaVal){ .kind = META_INT, .ival = v };
    skl2_map_set(m, k, mv);
}

static void map_set_meta_str(sk_arp a, sk_mpp m, sk_cstr k, sk_cstr v) {
    sk_mvp mv = ARENA_NEW(a, Skl2MetaVal);
    *mv = (Skl2MetaVal){ .kind = META_STR, .sval = v };
    skl2_map_set(m, k, mv);
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ct27 *unit;
    sk_ct5 *ctx;
} PrimEvalEnv;

static sk_cstr eval_policy_rules(sk_arp a, sk_cpolp pol, sk_cmpp ctx) {
    for (size_t r = 0u; r < pol->rule_count; ++r) {
        Skl2MetaVal mv;
        if (skl2_try_eval_meta(a, pol->rules[r].cond, ctx, &mv) && skl2_meta_truthy(&mv))
            return pol->rules[r].target;
    }
    return pol->default_target;
}

static sk_cstr select_prim_variant(const PrimEvalEnv *pe, sk_cstr pname, sk_cstr ver,
    sk_cstrp out_ver, Skl2KvBlock **out_vspec) {
    sk_vp obj_p = NULL;
    sk_cstr actual_v = skl2_resolve_version(pe->err, &pe->unit->primitives, pname, ver, "primitive", &obj_p),
        chosen = NULL;
    sk_pdp pd = (sk_pdp)obj_p;
    if (out_ver)
        *out_ver = actual_v;
    sk_kvp pol_v = SK_MG(pd->spec->fields, "policy"), vars = SK_MG(pd->spec->fields, "variants");
    if (pol_v && pol_v->kind == KV_POLICY && pol_v->policy) {
        validate_policy(pe->a, pe->err, pd, pol_v->policy, vars);
        chosen = eval_policy_rules(pe->a, pol_v->policy, pe->ctx);
    }
    if (!chosen && vars && vars->kind == KV_BLOCK && vars->block->fields.len)
        chosen = vars->block->fields.order[0];
    if (out_vspec) {
        *out_vspec = NULL;
        if (chosen && vars && vars->kind == KV_BLOCK) {
            sk_kvp vs = SK_MG(vars->block->fields, chosen);
            if (vs && vs->kind == KV_BLOCK)
                *out_vspec = vs->block;
        }
    }
    return chosen;
}

static sk_cstr resolve_prim_use(const PrimEvalEnv *pe, sk_rmp rm,
    sk_cstr ref, sk_cstr ver, int32_t flags) {
    if (!SK_MH(pe->unit->primitives, ref))
        return NULL;
    sk_cstr pv = NULL;
    sk_kbp vs = NULL;
    sk_cstr var = select_prim_variant(pe, ref, ver, &pv, &vs);
    int32_t only_missing = (flags & 1) != 0, inc_list = (flags & 2) != 0;
    if (!only_missing || !SK_MH(rm->resolved_primitives, ref))
        SK_MS(rm->resolved_primitives, ref, SKL2_ASPF(pe, "%s:%s", pv, var ? var : ""));
    collect_variant_kernels(vs, NULL, NULL, &rm->compiled_kernels, inc_list);
    return var;
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ct27 *unit;
    Skl2Vec *chain_out;
} ModelInhCtx;

static sk_kbp resolve_model_rec(const ModelInhCtx *mc, sk_cstr name,
    sk_cstr ver, sk_cstrp stack, size_t depth) {
    if (is_in_list(name, stack, depth))
        skl2_fail(mc->err, "E_CYCLE", "<input>", 1, "cyclic model inheritance involving '%s'", name);
    sk_vp obj_p = NULL;
    sk_cstr actual_v = skl2_resolve_version(mc->err, &mc->unit->models, name, ver, "model", &obj_p);
    Skl2ModelDef *md = (Skl2ModelDef *)obj_p;
    VEC_PUSHF(mc->a, mc->chain_out, "%s@%s", name, actual_v);
    if (md->extends) {
        sk_cstr ns[64];
        if (depth >= 63u)
            skl2_fail(mc->err, "E_CYCLE", "<input>", 1, "model inheritance too deep");
        if (depth)
            memcpy(ns, stack, depth * sizeof *ns);
        ns[depth] = name;
        return deep_merge_block(mc->a, resolve_model_rec(mc, md->extends, md->extends_version, ns, depth + 1u),
            md->spec);
    }
    return deep_merge_block(mc->a, NULL, md->spec);
}


static sk_cstr resolve_model_prims(sk_arp a, sk_erp err, sk_cunp unit, sk_rmp rm) {
    sk_kbp spec_ = rm->spec;
    Skl2Map ar_ctx = {0};
    map_set_meta_int(a, &ar_ctx, "msg_bytes", kv_int_or(spec_, "hidden", 4096) * 2);
    map_set_meta_int(a, &ar_ctx, "ranks", kv_int_or(spec_, "tp_degree", 16));
    map_set_meta_str(a, &ar_ctx, "topology", kv_str_or(spec_, "topology", "hybrid_mode0"));
    map_set_meta_str(a, &ar_ctx, "mixer", kv_str_or(spec_, "mixer", "gqa"));
    map_set_meta_str(a, &ar_ctx, "head_codec", kv_str_or(spec_, "head_codec", "FP8_E4M3"));
    map_set_meta_int(a, &ar_ctx, "batch", 1);
    map_set_meta_int(a, &ar_ctx, "fuse_rope", 0);
    map_set_meta_int(a, &ar_ctx, "fuse_residual", 1);
    PrimEvalEnv pe = { a, err, unit, &ar_ctx };
    for (size_t ui = 0u; ui < unit->uses.len; ++ui) {
        Skl2UseDef *u = (Skl2UseDef *)unit->uses.items[ui];
        resolve_prim_use(&pe, rm, u->ref, u->version, 2);
    }
    sk_kvp su = SK_MG(spec_->fields, "uses");
    if (su && su->kind == KV_USES) {
        for (size_t ui = 0u; ui < su->use_count; ++ui)
            resolve_prim_use(&pe, rm, su->uses[ui].ref, su->uses[ui].version, 2);
    }
    sk_cstr tp = kv_str_or(spec_, "tp_collective", NULL);
    if (!tp)
        tp = resolve_prim_use(&pe, rm, "std.allreduce", "latest", 1);
    SK_MF(ar_ctx);
    return tp ? tp : "hybrid_inline_128";
}

static void add_mixer_kernels(sk_arp a, sk_rmp rm, sk_cstr mixer, sk_cstr act) {
    if (skl2_pipe_has("|mla|mla_sparse|", mixer)) {
        VEC_PUSHF(a, &rm->kernels, "attention.mla_%s", act);
        if (skl2_streq(mixer, "mla_sparse") || kv_bool_or(rm->spec, "sparse_indexer", 0))
            SK_VP(rm->kernels, (sk_vp)"route_topk.sparse_indexer_topk");
    } else if (skl2_pipe_has("|hybrid_gdn|hybrid_kda|", mixer)) {
        VEC_PUSHF(a, &rm->kernels, "recurrent.%s_decode_%s", strchr(mixer, '_') + 1, act);
        SK_VP(rm->kernels, (sk_vp)"recurrent.causal_conv1d_swish");
        VEC_PUSHF(a, &rm->kernels, "attention.gqa_%s", act);
    } else
        VEC_PUSHF(a, &rm->kernels, "attention.%s_%s", mixer, act);
}

static void populate_model_kernels(sk_arp a, sk_rmp rm, sk_cmpp fused_tags, sk_cstr tp) {
    sk_kbp spec_ = rm->spec;
    sk_ch *codec = kv_str_or(spec_, "weight_codec", "BF16"), *act = kv_str_or(spec_, "act_dtype", "bf16");
    sk_ch *norm = kv_str_or(spec_, "norm", "rmsnorm"), *mixer = kv_str_or(spec_, "mixer", "gqa");
    sk_cstr ffn = kv_str_or(spec_, "ffn", "swiglu");
    sk_str codec_l = str_lower(a, codec);
    VEC_PUSHF(a, &rm->kernels, "linear.skinny_gemv.%s_%s", codec_l, act);
    VEC_PUSHF(a, &rm->kernels, "linear.mma_gemm.%s_%s", codec_l, act);
    sk_cstr nf_tpl = skl2_map_has(fused_tags, "fused_residual_rmsnorm")
        ? "norm_rope.fused_residual_%s_%s" : "norm_rope.%s_%s";
    VEC_PUSHF(a, &rm->kernels, nf_tpl, norm, act);
    if (kv_bool_or(spec_, "rope", 1))
        VEC_PUSHF(a, &rm->kernels, "norm_rope.rope_%s_%s", kv_str_or(spec_, "rope_mode", "neox"), act);
    add_mixer_kernels(a, rm, mixer, act);
    int64_t moe_e = kv_int_or(spec_, "moe_experts", 0);
    if (moe_e) {
        VEC_PUSHF(a, &rm->kernels, "route_topk.moe_router_e%" PRId64 "_k%" PRId64,
            moe_e, kv_int_or(spec_, "moe_topk", 8));
        VEC_PUSHF(a, &rm->kernels, "moe.grouped_linear_%s_%s",
            str_lower(a, kv_str_or(spec_, "moe_codec", codec)), act);
    }
    if (skl2_map_has(fused_tags, "swiglu_linear") || skl2_streq(ffn, "swiglu"))
        VEC_PUSHF(a, &rm->kernels, "epilogue.swiglu_%s", act);
    else if (skl2_streq(ffn, "situ"))
        VEC_PUSHF(a, &rm->kernels, "epilogue.situ_%s", act);
    VEC_PUSHF(a, &rm->kernels, "head.certified_%s", str_lower(a, kv_str_or(spec_, "head_codec", "FP8_E4M3")));
    if (skl2_map_has(fused_tags, "ar_rmsnorm"))
        VEC_PUSHF(a, &rm->kernels, "allreduce.%s_fused_%s", tp, norm);
    else
        VEC_PUSHF(a, &rm->kernels, "allreduce.%s", tp);
    vec_sort_dedup(&rm->kernels);
    vec_sort_dedup(&rm->compiled_kernels);
}

static sk_rmp resolve_single_model(sk_arp a, sk_erp err,
    sk_cunp unit, sk_cstr spec_str) {
    sk_ch *mname = NULL, *mver = NULL;
    split_ver_spec(a, spec_str, &mname, &mver);
    sk_rmp rm = ARENA_NEW(a, Skl2ResolvedModel);
    rm->name = mname;
    ModelInhCtx mc = { a, err, unit, &rm->inheritance };
    rm->spec = resolve_model_rec(&mc, mname, mver, NULL, 0u);
    sk_vp mobj = NULL;
    rm->version = skl2_resolve_version(err, &unit->models, mname, mver, "model", &mobj);
    rm->resolved_fields = count_leaf_fields(rm->spec);
    rm->diff_fields = count_leaf_fields(((Skl2ModelDef *)mobj)->spec);
    Skl2Map fused_tags = {0};
    sk_kvp fuv = SK_MG(rm->spec->fields, "fusions");
    if (!(!fuv || fuv->kind != KV_FUSIONS)) {
        for (size_t fi = 0u; fi < fuv->fusion_count; ++fi) {
            SK_MS(fused_tags, fuv->fusions[fi].rhs, (sk_vp)1);
            Skl2Buf fb = {0};
            for (size_t li = 0u; li < fuv->fusions[fi].lhs_count; ++li) {
                if (li)
                    skl2_buf_push_u8(&fb, '+');
                skl2_buf_puts(&fb, fuv->fusions[fi].lhs[li]);
            }
            skl2_buf_printf(&fb, "->%s", fuv->fusions[fi].rhs);
            SK_VP(rm->fusions, skl2_arena_strdup(a, (sk_cstr)fb.data));
            skl2_buf_free(&fb);
        }
    }
    populate_model_kernels(a, rm, &fused_tags, resolve_model_prims(a, err, unit, rm));
    SK_MF(fused_tags);
    return rm;
}

static void collect_target_models(sk_cunp unit, sk_cstrp names, size_t count, sk_vcp targets) {
    if (names && count) {
        for (size_t i = 0u; i < count; ++i)
            skl2_vec_push(targets, (sk_vp)names[i]);
        return;
    }
    for (size_t i = 0u; i < unit->models.len; ++i) {
        if (!str_starts_with(unit->models.order[i], "Reference"))
            skl2_vec_push(targets, (sk_vp)unit->models.order[i]);
    }
}

sk_mmp skl2_resolve_models(sk_arp a, sk_erp err, sk_cunp unit,
    sk_cstrp model_names, size_t model_count) {
    Skl2Vec targets = {0};
    collect_target_models(unit, model_names, model_count, &targets);
    sk_mmp plan = ARENA_NEW(a, Skl2ModelPlan);
    Skl2Map kernel_reg = {0};
    size_t total_slots = 0u, un = 0u;
    for (size_t t = 0u; t < targets.len; ++t) {
        sk_rmp rm = resolve_single_model(a, err, unit, (sk_cstr)targets.items[t]);
        for (size_t ki = 0u; ki < rm->kernels.len; ++ki) {
            sk_cstr kn = (sk_cstr)rm->kernels.items[ki];
            sk_vcp ml = SK_MG(kernel_reg, kn);
            if (!ml) {
                ml = ARENA_NEW(a, Skl2Vec);
                SK_MS(kernel_reg, kn, ml);
            }
            skl2_vec_push(ml, (sk_vp)rm->name);
        }
        total_slots += rm->kernels.len;
        SK_MS(plan->models, rm->name, rm);
    }
    SK_VF(targets);
    sk_cstrp uks = map_sorted_keys(&kernel_reg, 0, &un);
    for (size_t i = 0u; i < un; ++i) {
        SK_VP(plan->unique_kernels, (sk_vp)uks[i]);
        sk_vcp ml = SK_MG(kernel_reg, uks[i]);
        if (ml->len > 1u)
            SK_MS(plan->shared_kernels, uks[i], ml);
    }
    skl2_xfree(uks);
    plan->dedup_ratio = floor((1.0 - ((double)plan->unique_kernels.len / (double)(total_slots ? total_slots
        : 1u))) * 10000.0 + 0.5) / 10000.0;
    SK_MF(kernel_reg);
    return plan;
}
