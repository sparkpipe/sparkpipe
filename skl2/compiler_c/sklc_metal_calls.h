typedef struct {
    sk_ch *name;
    Skl2Expr *const *args;
    size_t argc;
} MslCall;

static sk_ch *msl_find_3tup(Skl2Arena *a, sk_ch *tbl, sk_ch *key, sk_ch **out_c2) {
    size_t kl = strlen(key);
    for (sk_ch *p = tbl; *p != '\0'; ) {
        sk_ch *s1 = strchr(p, '|'), *s2 = strchr(s1 + 1, '|');
        sk_ch *end = strchr(s2 + 1, ';');
        if ((size_t)(s1 - p) == kl && memcmp(p, key, kl) == 0) {
            *out_c2 = skl2_arena_strndup(a, s2 + 1, (size_t)(end - s2 - 1));
            return skl2_arena_strndup(a, s1 + 1, (size_t)(s2 - s1 - 1));
        }
        p = end + 1;
    }
    return NULL;
}

static sk_ch *msl_call_sr_sync(MslCtx *mc, sk_ch *name, sk_ch **out_vt) {
    *out_vt = "u32";
    if (skl2_streq(name, "globaltimer_u64")) {
        *out_vt = "u64";
        return "0ul";
    }
    if (skl2_pipe_has("|acqbulk|pdl_wait|preexit|pdl_release|ldgdepbar|"
        "depbar_le|prefetch_l2|errbar|cctl_ivall|nanosleep|", name))
        return "0u";
    if (skl2_pipe_has("|barrier|cluster_sync|", name))
        return "(threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup), 0u)";
    if (skl2_streq(name, "warpsync"))
        return "(simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup), 0u)";
    if (skl2_pipe_has("|membar_sys|membar_all_sys|membar_all_gpu|membar_gpu|", name))
        return "(atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, "
            "memory_order_seq_cst, thread_scope_device), 0u)";
    sk_ch *vt = NULL;
    return msl_find_3tup(mc->a,
        "ctaid_x|_gid.x|u;ctaid_y|_gid.y|u;ctaid_z|_gid.z|u;tid_x|_tid|u;lane_id|_lane|u;"
        "warp_id|_wid|u;ntid_x|_ntid|u;ntid_y|1u|u;grid_x|_ngr.x|u;grid_y|_ngr.y|u;dyn_smem_base|_dyn_base|u;",
        name, &vt);
}

static sk_ch *msl_gmem_load(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *vt = NULL;
    sk_ch *fn = msl_find_3tup(mc->a,
        "ldg256_stream|skl2_ldg256|u32x8;ldg256_persist|skl2_ldg256|u32x8;ldg256_default|skl2_ldg256|u32x"
        "8;ldg256_sys|skl2_ldg256|u32x8;ldg128_stream|skl2_ldg128|u32x4;ldg128_persist|skl2_ldg128|u32x4;"
        "ldg128_sys|skl2_ldg128|u32x4;ldg64_stream|skl2_ldg64|u32x2;ldg64_persist|skl2_ldg64|u32x2;ldg64_"
        "u64|skl2_ldg64_u64|u64;ldg64_sys|skl2_ldg64_u64|u64;ldg64_gpu|skl2_ldg64_u64|u64;ldg64_acq_sys|s"
        "kl2_ldg64_u64|u64;ldg64_acq_gpu|skl2_ldg64_u64|u64;ldg32_stream|skl2_ldg32|u32;ldg32_persist|skl"
        "2_ldg32|u32;ldg32_sys|skl2_ldg32|u32;ldg32_acq_sys|skl2_ldg32|u32;ldg16_stream|skl2_ldg16|u32;ld"
        "g16_persist|skl2_ldg16|u32;ldg16_sys|skl2_ldg16|u32;ldg8_stream|skl2_ldg8|u32;ldg8_persist|skl2_"
        "ldg8|u32;ldg8_sys|skl2_ldg8|u32;", cl->name, &vt);
    if (!fn)
        return NULL;
    *out_vt = vt;
    return SKL2_ASPF(mc, "%s(%s)", fn, msl_as_u64(mc, cl->args[0]));
}

static sk_ch *msl_fmt_stg_bytes(MslCtx *mc, uint32_t nb, sk_ch *ac, Skl2Expr *val_e) {
    sk_ch *vt = NULL, *vc = msl_emit_expr(mc, val_e, &vt);
    if (nb == 1u)
        return SKL2_ASPF(mc, "(skl2_stg8(%s, uint(%s)), 0u)", ac, vc);
    if (nb == 2u)
        return SKL2_ASPF(mc, "(skl2_stg16(%s, uint(%s)), 0u)", ac, vc);
    if (nb == 4u) {
        sk_ch *fn = skl2_streq(vt, "f32") ? "skl2_stg32_f32" : "skl2_stg32_u32";
        sk_ch *arg = skl2_streq(vt, "f32") ? vc : SKL2_ASPF(mc, "uint(%s)", vc);
        return SKL2_ASPF(mc, "(%s(%s, %s), 0u)", fn, ac, arg);
    }
    if (nb == 8u) {
        if (skl2_streq(vt, "u32x2"))
            return SKL2_ASPF(mc, "(skl2_stg64_u32x2(%s, %s), 0u)", ac, vc);
        if (skl2_streq(vt, "f32x2"))
            return SKL2_ASPF(mc, "(skl2_stg64_f32x2(%s, %s), 0u)", ac, vc);
        return SKL2_ASPF(mc, "(skl2_stg64_u64(%s, %s), 0u)", ac, msl_as_u64(mc, val_e));
    }
    if (nb == 16u) {
        sk_ch *fn = skl2_streq(vt, "f32x4") ? "skl2_stg128_f32x4" : "skl2_stg128_u32x4";
        return SKL2_ASPF(mc, "(%s(%s, %s), 0u)", fn, ac, vc);
    }
    return SKL2_ASPF(mc, "(skl2_stg256_u32x8(%s, %s), 0u)", ac, vc);
}

static sk_ch *msl_gmem_store(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    uint32_t nb = 0u;
    if (skl2_pipe_has("|stg256|stg256_sys|", cl->name))
        nb = 32u;
    else if (skl2_pipe_has("|stg128|stg128_stream|stg128_sys|", cl->name))
        nb = 16u;
    else if (skl2_pipe_has("|stg64|stg64_sys|stg64_gpu|stg64_rel_sys|stg64_rel_gpu|", cl->name))
        nb = 8u;
    else if (skl2_pipe_has("|stg32|stg32_stream|stg32_sys|stg32_rel_sys|", cl->name))
        nb = 4u;
    else if (skl2_pipe_has("|stg16|stg16_sys|", cl->name))
        nb = 2u;
    else if (skl2_pipe_has("|stg8|stg8_sys|", cl->name))
        nb = 1u;
    if (!nb)
        return NULL;
    *out_vt = "u32";
    return msl_fmt_stg_bytes(mc, nb, msl_as_u64(mc, cl->args[0]), cl->args[1]);
}

static sk_ch *msl_gmem_param(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (skl2_pipe_has("|param_u32|param_f32|", cl->name) ||
        skl2_streq(cl->name, "param_u64")) {
        uint32_t boff = (uint32_t)(uintptr_t)skl2_map_get(&mc->blob_offsets, cl->args[0]->sval) - 1u;
        sk_ch *ot = NULL;
        sk_ch *oc = msl_emit_expr(mc, cl->args[1], &ot);
        if (skl2_streq(cl->name, "param_u32")) {
            *out_vt = "u32";
            return SKL2_ASPF(mc, "(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s)))",
                boff, oc);
        }
        if (skl2_streq(cl->name, "param_f32")) {
            *out_vt = "f32";
            return SKL2_ASPF(mc, "(*reinterpret_cast<constant float *>(_pbuf + %uu + uint(%s)))",
                boff, oc);
        }
        *out_vt = "u64";
        return SKL2_ASPF(mc,
            "(ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s))) | "
            "(ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s) + 4u)) << 32u))",
            boff, oc, boff, oc);
    }
    return NULL;
}


static sk_ch *msl_call_global_mem(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (skl2_streq(cl->name, "ptr_add") && cl->argc == 3u) {
        *out_vt = "u64";
        return SKL2_ASPF(mc, "(%s + %s * %s)",
            msl_as_u64(mc, cl->args[0]), msl_as_u64(mc, cl->args[1]), msl_as_u64(mc, cl->args[2]));
    }
    sk_ch *r = msl_gmem_load(mc, cl, out_vt);
    if (r)
        return r;
    r = msl_gmem_store(mc, cl, out_vt);
    if (r)
        return r;
    return msl_gmem_param(mc, cl, out_vt);
}

static sk_ch *msl_smem_st_val(MslCtx *mc, sk_ch *off, Skl2Expr *val_e, int32_t is_wide) {
    sk_ch *vt = NULL, *vc = msl_emit_expr(mc, val_e, &vt);
    if (!is_wide) {
        sk_ch *fn = skl2_streq(vt, "f32") ? "skl2_smem_st32_f32" : "skl2_smem_st32_u32";
        sk_ch *arg = skl2_streq(vt, "f32") ? vc : SKL2_ASPF(mc, "uint(%s)", vc);
        return SKL2_ASPF(mc, "(%s(_sm, %s, %s), 0u)", fn, off, arg);
    }
    sk_ch *fn = skl2_streq(vt, "f32x4") ? "skl2_smem_st128_f32x4" : "skl2_smem_st128_u32x4";
    return SKL2_ASPF(mc, "(%s(_sm, %s, %s), 0u)", fn, off, vc);
}

static sk_ch *msl_ld32_tpl(sk_ch *vt) {
    if (skl2_streq(vt, "f32")) { return "skl2_smem_ld32_f32(_sm, %s)"; }
    if (skl2_streq(vt, "i32")) { return "int(skl2_smem_ld32(_sm, %s))"; }
    return "skl2_smem_ld32(_sm, %s)";
}

static sk_ch *msl_smem_sym_ld(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (!skl2_streq(cl->name, "lds32") && !skl2_streq(cl->name, "lds64") &&
        !skl2_streq(cl->name, "lds128") && !skl2_streq(cl->name, "cluster_lds32")) {
        return NULL;
    }
    const MslSmemSym *sym = skl2_map_get(&mc->smem, cl->args[0]->sval);
    sk_ch *it = NULL;
    size_t idx_arg = skl2_streq(cl->name, "cluster_lds32") ? 2u : 1u;
    sk_ch *ic = msl_emit_expr(mc, cl->args[idx_arg], &it);
    sk_ch *off = SKL2_ASPF(mc, "(%uu + uint(%s) * %uu)", sym->offset, ic, sym->elem_bytes);
    if (skl2_pipe_has("|lds32|cluster_lds32|", cl->name)) {
        *out_vt = sym->vtype;
        return SKL2_ASPF(mc, msl_ld32_tpl(sym->vtype), off);
    }
    if (skl2_streq(cl->name, "lds64")) {
        *out_vt = skl2_streq(sym->vtype, "u64") ? "u64" : "u32x2";
        sk_ch *fn = skl2_streq(*out_vt, "u64") ? "skl2_smem_ld64_u64" : "skl2_smem_ld64";
        return SKL2_ASPF(mc, "%s(_sm, %s)", fn, off);
    }
    *out_vt = skl2_streq(sym->vtype, "f32") ? "f32x4" : "u32x4";
    sk_ch *fn = skl2_streq(*out_vt, "f32x4") ? "skl2_smem_ld128_f32" : "skl2_smem_ld128";
    return SKL2_ASPF(mc, "%s(_sm, %s)", fn, off);
}

static sk_ch *msl_smem_sym_st(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (!skl2_streq(cl->name, "sts32") && !skl2_streq(cl->name, "sts64") &&
        !skl2_streq(cl->name, "sts128")) {
        return NULL;
    }
    const MslSmemSym *sym = skl2_map_get(&mc->smem, cl->args[0]->sval);
    sk_ch *it = NULL;
    sk_ch *ic = msl_emit_expr(mc, cl->args[1], &it);
    sk_ch *off = SKL2_ASPF(mc, "(%uu + uint(%s) * %uu)", sym->offset, ic, sym->elem_bytes);
    *out_vt = "u32";
    if (skl2_streq(cl->name, "sts64")) {
        sk_ch *vt = NULL;
        sk_ch *vc = msl_emit_expr(mc, cl->args[2], &vt);
        if (skl2_streq(vt, "u32x2"))
            return SKL2_ASPF(mc, "(skl2_smem_st64_u32x2(_sm, %s, %s), 0u)", off, vc);
        if (skl2_streq(vt, "f32x2"))
            return SKL2_ASPF(mc, "(skl2_smem_st64_f32x2(_sm, %s, %s), 0u)", off, vc);
        return SKL2_ASPF(mc, "(skl2_smem_st64_u64(_sm, %s, %s), 0u)", off, msl_as_u64(mc, cl->args[2]));
    }
    return msl_smem_st_val(mc, off, cl->args[2], skl2_streq(cl->name, "sts128"));
}

static sk_ch *msl_smem_dyn(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (msl_has_prefix(cl->name, "dyn_lds")) {
        sk_ch *it = NULL;
        sk_ch *ic = msl_emit_expr(mc, cl->args[0], &it);
        uint32_t eb = skl2_streq(cl->name, "dyn_lds32_bf32") ? 1u : 4u;
        sk_ch *off = SKL2_ASPF(mc, "(_dyn_base + uint(%s) * %uu)", ic, eb);
        if (skl2_streq(cl->name, "dyn_lds128")) {
            *out_vt = "u32x4";
            return SKL2_ASPF(mc, "skl2_smem_ld128(_sm, %s)", off);
        }
        if (skl2_streq(cl->name, "dyn_lds128_f32")) {
            *out_vt = "f32x4";
            return SKL2_ASPF(mc, "skl2_smem_ld128_f32(_sm, %s)", off);
        }
        if (skl2_streq(cl->name, "dyn_lds32_f32")) {
            *out_vt = "f32";
            return SKL2_ASPF(mc, "skl2_smem_ld32_f32(_sm, %s)", off);
        }
        *out_vt = "u32";
        return SKL2_ASPF(mc, "skl2_smem_ld32(_sm, %s)", off);
    }
    if (skl2_pipe_has("|dyn_sts32|dyn_sts128|", cl->name)) {
        sk_ch *it = NULL;
        sk_ch *off = SKL2_ASPF(mc, "(_dyn_base + uint(%s) * 4u)",
            msl_emit_expr(mc, cl->args[0], &it));
        *out_vt = "u32";
        return msl_smem_st_val(mc, off, cl->args[1], skl2_streq(cl->name, "dyn_sts128"));
    }
    return NULL;
}


static sk_ch *msl_call_smem(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (skl2_streq(cl->name, "smem_base")) {
        const MslSmemSym *sym = skl2_map_get(&mc->smem, cl->args[0]->sval);
        *out_vt = "u32";
        return SKL2_ASPF(mc, "uint(%uu)", sym->offset);
    }
    sk_ch *r = msl_smem_sym_ld(mc, cl, out_vt);
    if (r)
        return r;
    r = msl_smem_sym_st(mc, cl, out_vt);
    if (r)
        return r;
    if (skl2_pipe_has("|lds8_addr|lds32_addr|", cl->name) ||
        skl2_streq(cl->name, "lds128_addr")) {
        sk_ch *at = NULL;
        sk_ch *ac = msl_emit_expr(mc, cl->args[0], &at);
        if (skl2_streq(cl->name, "lds128_addr")) {
            *out_vt = "u32x4";
            return SKL2_ASPF(mc, "skl2_smem_ld128(_sm, uint(%s))", ac);
        }
        *out_vt = "u32";
        sk_ch *fn = skl2_streq(cl->name, "lds8_addr") ? "skl2_smem_ld8" : "skl2_smem_ld32";
        return SKL2_ASPF(mc, "%s(_sm, uint(%s))", fn, ac);
    }
    if (skl2_pipe_has("|sts32_addr|sts128_addr|", cl->name)) {
        sk_ch *at = NULL;
        sk_ch *uoff = SKL2_ASPF(mc, "uint(%s)", msl_emit_expr(mc, cl->args[0], &at));
        *out_vt = "u32";
        return msl_smem_st_val(mc, uoff, cl->args[1], skl2_streq(cl->name, "sts128_addr"));
    }
    return msl_smem_dyn(mc, cl, out_vt);
}

static sk_ch *msl_call_scaled_mma(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (!skl2_streq(cl->name, "qmma_mxf8_e4m3") && !skl2_streq(cl->name, "qmma_mxf8_e2m1") &&
        !skl2_streq(cl->name, "omma_mxf4")) {
        return NULL;
    }
    sk_ch *t0 = NULL, *t1 = NULL, *t2 = NULL, *t3 = NULL, *t4 = NULL;
    Skl2MetaVal cmv, bamv;
    Skl2MetaVal bbmv;
    int32_t cz = skl2_try_eval_meta(mc->a, cl->args[2], &mc->consts, &cmv) &&
                 cmv.kind == META_INT && cmv.ival == 0;
    sk_ch *cc_s = cz ? "skl2_pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f)"
                          : msl_emit_expr(mc, cl->args[2], &t2);
    uint32_t ba = (cl->argc > 5u && skl2_try_eval_meta(mc->a, cl->args[5], &mc->consts, &bamv))
                ? (uint32_t)bamv.ival : 0u;
    uint32_t bb = (cl->argc > 6u && skl2_try_eval_meta(mc->a, cl->args[6], &mc->consts, &bbmv))
                ? (uint32_t)bbmv.ival : 0u;
    sk_ch *a0 = msl_emit_expr(mc, cl->args[0], &t0);
    sk_ch *a1 = msl_emit_expr(mc, cl->args[1], &t1);
    sk_ch *a3 = msl_emit_expr(mc, cl->args[3], &t3);
    sk_ch *a4 = msl_emit_expr(mc, cl->args[4], &t4);
    *out_vt = "f32x4";
    if (skl2_streq(cl->name, "omma_mxf4")) {
        return SKL2_ASPF(mc, "skl2_omma_mxf4(_lane, %s, %s, %s, uint(%s), uint(%s), %uu, %uu)",
            a0, a1, cc_s, a3, a4, ba, bb);
    }
    sk_ch *e2 = skl2_streq(cl->name, "qmma_mxf8_e2m1") ? "true" : "false";
    return SKL2_ASPF(mc, "skl2_qmma_mxf8(_lane, %s, %s, %s, uint(%s), uint(%s), %uu, %uu, %s)",
        a0, a1, cc_s, a3, a4, ba, bb, e2);
}

static sk_ch *msl_call_ldsm_mma(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *t0 = NULL, *t1 = NULL, *t2 = NULL, *t3 = NULL, *t4 = NULL;
    if (skl2_pipe_has("|ldsm_x4|ldsm_x4_t|", cl->name)) {
        *out_vt = "u32x4";
        sk_ch *tr = skl2_streq(cl->name, "ldsm_x4_t") ? "true" : "false";
        return SKL2_ASPF(mc, "skl2_ldsm_x4(_sm, _lane, uint(%s), %s)",
            msl_emit_expr(mc, cl->args[0], &t0), tr);
    }
    if (skl2_streq(cl->name, "ldsm_x2")) {
        *out_vt = "u32x2";
        return SKL2_ASPF(mc, "skl2_ldsm_x2(_sm, _lane, uint(%s))",
            msl_emit_expr(mc, cl->args[0], &t0));
    }
    if (skl2_pipe_has("|mbar_init|mbar_arrive_tx|", cl->name) ||
        skl2_streq(cl->name, "mbar_wait_parity")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "(skl2_%s(_sm, uint(%s), uint(%s)), 0u)", cl->name,
            msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (skl2_streq(cl->name, "tma_load_2d")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "(skl2_tma_load_2d(_sm, uint(%s), %s, uint(%s), uint(%s), uint(%s)), 0u)",
            msl_emit_expr(mc, cl->args[0], &t0), msl_as_u64(mc, cl->args[1]),
            msl_emit_expr(mc, cl->args[2], &t2), msl_emit_expr(mc, cl->args[3], &t3),
            msl_emit_expr(mc, cl->args[4], &t4));
    }
    if (skl2_pipe_has("|hmma16816_bf16|hmma1688_tf32|", cl->name)) {
        *out_vt = "f32x4";
        return SKL2_ASPF(mc, "skl2_%s(_lane, %s, %s, %s)", cl->name,
            msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1),
            msl_emit_expr(mc, cl->args[2], &t2));
    }
    return msl_call_scaled_mma(mc, cl, out_vt);
}


static sk_ch *msl_call_async_mma(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *t0 = NULL, *t1 = NULL, *t2 = NULL, *t3 = NULL, *t4 = NULL;
    if (skl2_streq(cl->name, "ldgsts128")) {
        const MslSmemSym *sym = skl2_map_get(&mc->smem, cl->args[0]->sval);
        sk_ch *ic = msl_emit_expr(mc, cl->args[1], &t0);
        *out_vt = "u32";
        return SKL2_ASPF(mc, "(skl2_ldgsts128_fn(_sm, %uu + uint(%s) * %uu, %s, 1u), 0u)",
            sym->offset, ic, sym->elem_bytes, msl_as_u64(mc, cl->args[2]));
    }
    if (skl2_pipe_has("|ldgsts128_addr|ldgsts128_z|", cl->name)) {
        sk_ch *sc = msl_emit_expr(mc, cl->args[0], &t0);
        sk_ch *pc = cl->argc > 2u ? msl_emit_expr(mc, cl->args[2], &t1) : "1u";
        *out_vt = "u32";
        return SKL2_ASPF(mc, "(skl2_ldgsts128_fn(_sm, uint(%s), %s, uint(%s)), 0u)",
            sc, msl_as_u64(mc, cl->args[1]), pc);
    }
    if (skl2_streq(cl->name, "ldgsts32")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "(skl2_ldgsts32_fn(_sm, uint(%s), %s), 0u)",
            msl_emit_expr(mc, cl->args[0], &t0), msl_as_u64(mc, cl->args[1]));
    }
    (void)t2;
    (void)t3;
    (void)t4;
    return msl_call_ldsm_mma(mc, cl, out_vt);
}

static sk_ch *msl_shfl_fn_name(sk_ch *name) {
    if (skl2_streq(name, "shfl_xor"))
        return "simd_shuffle_xor";
    if (skl2_streq(name, "shfl_down"))
        return "simd_shuffle_down";
    if (skl2_streq(name, "shfl_up"))
        return "simd_shuffle_up";
    if (skl2_streq(name, "shfl_idx"))
        return "simd_shuffle";
    return NULL;
}

static sk_ch *msl_call_warp_red(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *t0 = NULL;
    if (skl2_pipe_has("|warp_sum|warp_max|", cl->name)) {
        *out_vt = "f32";
        sk_ch *fn = skl2_streq(cl->name, "warp_max") ? "simd_max" : "simd_sum";
        return SKL2_ASPF(mc, "%s(float(%s))", fn, msl_emit_expr(mc, cl->args[0], &t0));
    }
    if (skl2_pipe_has("|oct_sum|oct_max|", cl->name) ||
        skl2_pipe_has("|quad_sum|quad_max|", cl->name)) {
        *out_vt = "f32";
        uint32_t mm = msl_has_prefix(cl->name, "oct_") ? 4u : 2u;
        sk_ch *is_mx = strstr(cl->name, "_max") != NULL ? "true" : "false";
        return SKL2_ASPF(mc, "skl2_subwarp_reduce(float(%s), %uu, %s)",
            msl_emit_expr(mc, cl->args[0], &t0), mm, is_mx);
    }
    return NULL;
}


static sk_ch *msl_call_simd_ops(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *t0 = NULL, *t1 = NULL;
    if (skl2_streq(cl->name, "ballot")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "simd_or(%s ? (1u << _lane) : 0u)", msl_cond(mc, cl->args[0]));
    }
    sk_ch *sfn = msl_shfl_fn_name(cl->name);
    if (sfn) {
        sk_ch *vc = msl_emit_expr(mc, cl->args[0], &t0);
        sk_ch *ac = msl_emit_expr(mc, cl->args[1], &t1);
        *out_vt = t0;
        return SKL2_ASPF(mc, "%s(%s, ushort(uint(%s) & 31u))", sfn, vc, ac);
    }
    if (skl2_pipe_has("|shfl_idx_u64|shfl_xor_u64|", cl->name)) {
        sk_ch *vc = msl_as_u64(mc, cl->args[0]);
        sk_ch *ac = msl_emit_expr(mc, cl->args[1], &t1);
        *out_vt = "u64";
        sk_ch *lane_e = skl2_streq(cl->name, "shfl_xor_u64")
            ? SKL2_ASPF(mc, "(_lane ^ uint(%s))", ac)
            : SKL2_ASPF(mc, "uint(%s)", ac);
        return SKL2_ASPF(mc, "skl2_shfl_u64(%s, %s)", vc, lane_e);
    }
    return msl_call_warp_red(mc, cl, out_vt);
}

static sk_ch *msl_call_simd_atom(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *r = msl_call_simd_ops(mc, cl, out_vt);
    if (r)
        return r;
    sk_ch *t1 = NULL;
    if (skl2_pipe_has("|atomg_add_u32|atomg_max_u32|", cl->name) ||
        skl2_pipe_has("|atomg_exch_u32|atomg_add_bf16x2|", cl->name)) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "skl2_%s(%s, uint(%s))", cl->name,
            msl_as_u64(mc, cl->args[0]), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (skl2_streq(cl->name, "atomg_add_f32")) {
        *out_vt = "f32";
        return SKL2_ASPF(mc, "skl2_atomg_add_f32(%s, float(%s))",
            msl_as_u64(mc, cl->args[0]), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (skl2_streq(cl->name, "redg_add_f32")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "(skl2_atomg_add_f32(%s, float(%s)), 0u)",
            msl_as_u64(mc, cl->args[0]), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (skl2_streq(cl->name, "redg_add_bf16x2")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "(skl2_atomg_add_bf16x2(%s, uint(%s)), 0u)",
            msl_as_u64(mc, cl->args[0]), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (skl2_pipe_has("|atomg_add_u64|atomg_max_u64|", cl->name)) {
        *out_vt = "u64";
        return SKL2_ASPF(mc, "skl2_%s(%s, %s)", cl->name,
            msl_as_u64(mc, cl->args[0]), msl_as_u64(mc, cl->args[1]));
    }
    if (skl2_streq(cl->name, "atomg_cas_u64")) {
        *out_vt = "u64";
        return SKL2_ASPF(mc, "skl2_atomg_cas_u64(%s, %s, %s)",
            msl_as_u64(mc, cl->args[0]), msl_as_u64(mc, cl->args[1]), msl_as_u64(mc, cl->args[2]));
    }
    return NULL;
}

static sk_ch *msl_alu_unary_math(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *vt = NULL, *t0 = NULL;
    sk_ch *tpl = msl_find_3tup(mc->a,
        "fabsf|fabs(float(%s))|f32;rcp|skl2_rcp(float(%s))|f32;rsqrt|skl2_rsqrt(float(%s))|f32;exp2_ftz|s"
        "kl2_exp2_ftz(float(%s))|f32;lg2_ftz|skl2_lg2_ftz(float(%s))|f32;sin_ftz|skl2_sin_ftz(float(%s))|"
        "f32;cos_ftz|skl2_cos_ftz(float(%s))|f32;expf_fast|skl2_expf_fast(float(%s))|f32;silu|skl2_silu(f"
        "loat(%s))|f32;u32_to_f32|float(uint(%s))|f32;i32_to_f32|float(int(%s))|f32;u32_as_f32|as_type<fl"
        "oat>(uint(%s))|f32;f32_as_u32|as_type<uint>(float(%s))|u32;bf16_lo|skl2_bf16_lo(uint(%s))|f32;bf"
        "16_to_f32|skl2_bf16_lo(uint(%s))|f32;bf16_hi|skl2_bf16_hi(uint(%s))|f32;f32_to_bf16|skl2_f32_to_"
        "bf16(float(%s))|u32;", cl->name, &vt);
    if (!tpl)
        return NULL;
    *out_vt = vt;
    return SKL2_ASPF(mc, tpl, msl_emit_expr(mc, cl->args[0], &t0));
}

static sk_ch *msl_alu_unary(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (skl2_streq(cl->name, "u64_lo")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "static_cast<uint>((%s) & 0xFFFFFFFFul)", msl_as_u64(mc, cl->args[0]));
    }
    if (skl2_streq(cl->name, "u64_hi")) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "static_cast<uint>((%s) >> 32u)", msl_as_u64(mc, cl->args[0]));
    }
    if (skl2_streq(cl->name, "bswap64")) {
        *out_vt = "u64";
        return SKL2_ASPF(mc, "skl2_bswap64(%s)", msl_as_u64(mc, cl->args[0]));
    }
    sk_ch *r = msl_alu_unary_math(mc, cl, out_vt);
    if (r)
        return r;
    sk_ch *vt = NULL, *t0 = NULL;
    sk_ch *tpl = msl_find_3tup(mc->a,
        "cvt_f32x4_e2m1x4|skl2_cvt_f32x4_e2m1x4(%s)|u32;lo_u32x2|skl2_lo_u32x2(%s)|u32x2;hi_u32x2|skl2_hi"
        "_u32x2(%s)|u32x2;u32_to_u64|static_cast<ulong>(static_cast<uint>(%s))|u64;i32_to_u64|static_cast"
        "<ulong>(static_cast<long>(static_cast<int>(%s)))|u64;e4m3_to_f32|skl2_e4m3_to_f32(uint(%s))|f32;"
        "ue4m3_to_f32|skl2_ue4m3_to_f32(uint(%s))|f32;ue8m0_to_f32|skl2_ue8m0_to_f32(uint(%s))|f32;pow2_c"
        "eil_e8m0_bits|skl2_pow2_ceil_e8m0_bits(float(%s))|u32;cvt_e2m1x2_f32x2|skl2_cvt_e2m1x2_f32x2(uin"
        "t(%s))|f32x2;cvt_e4m3x4_f32x4|skl2_cvt_e4m3x4_f32x4(uint(%s))|f32x4;cvt_e4m3x4_bf16x4|skl2_cvt_e"
        "4m3x4_bf16x4(uint(%s))|u32x2;const_p2|skl2_const_p2(uint(%s))|u32;popc|uint(popcount(uint(%s)))|"
        "u32;brev|uint(reverse_bits(uint(%s)))|u32;ctz|uint(ctz(uint(%s)))|u32;bswap32|skl2_bswap32(uint("
        "%s))|u32;", cl->name, &vt);
    if (!tpl)
        return NULL;
    *out_vt = vt;
    return SKL2_ASPF(mc, tpl, msl_emit_expr(mc, cl->args[0], &t0));
}

static sk_ch *msl_alu_pack(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    sk_ch *t0 = NULL, *t1 = NULL, *t2 = NULL;
    if (skl2_streq(cl->name, "fma") && cl->argc == 3u) {
        *out_vt = "f32";
        return SKL2_ASPF(mc, "fma(float(%s), float(%s), float(%s))",
            msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1),
            msl_emit_expr(mc, cl->args[2], &t2));
    }
    if (skl2_streq(cl->name, "prmt_i") && cl->argc == 3u) {
        *out_vt = "u32";
        return SKL2_ASPF(mc, "skl2_prmt_i(uint(%s), uint(%s), uint(%s))",
            msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1),
            msl_emit_expr(mc, cl->args[2], &t2));
    }
    if (skl2_pipe_has("|pack_u32x4|pack_f32x4|", cl->name) ||
        skl2_streq(cl->name, "pack_u32x8")) {
        sk_ch *vt = cl->name + 5, *cast = skl2_streq(vt, "f32x4") ? "float" : "uint";
        Skl2Buf sb;
        skl2_buf_init(&sb);
        skl2_buf_printf(&sb, "skl2_%s(", cl->name);
        for (size_t i = 0u; i < cl->argc; ++i) {
            if (i > 0u)
                skl2_buf_puts(&sb, ", ");
            skl2_buf_printf(&sb, "%s(%s)", cast, msl_emit_expr(mc, cl->args[i], &t0));
        }
        skl2_buf_push_u8(&sb, ')');
        char *res = skl2_arena_strndup(mc->a, (sk_ch *)sb.data, sb.len);
        skl2_buf_free(&sb);
        *out_vt = vt;
        return res;
    }
    return NULL;
}

static sk_ch *msl_call_alu(MslCtx *mc, const MslCall *cl, sk_ch **out_vt) {
    if (cl->argc == 1u) {
        sk_ch *u = msl_alu_unary(mc, cl, out_vt);
        if (u)
            return u;
    }
    if (cl->argc == 2u) {
        sk_ch *vt = NULL, *t0 = NULL, *t1 = NULL;
        sk_ch *tpl = msl_find_3tup(mc->a,
            "maxf|skl2_maxf(float(%s), float(%s))|f32;minf|skl2_minf(float(%s), float(%s))|f32;min_u32|min(ui"
        "nt(%s), uint(%s))|u32;max_u32|max(uint(%s), uint(%s))|u32;min_i32|min(int(%s), int(%s))|i32;max_"
        "i32|max(int(%s), int(%s))|i32;fmul_rz|skl2_fmul_rz(float(%s), float(%s))|f32;pack_bf16x2|skl2_pa"
        "ck_bf16x2(float(%s), float(%s))|u32;cvt_f32x2_e4m3x2|skl2_cvt_f32x2_e4m3x2(float(%s), float(%s))"
        "|u32;cvt_f32x2_e2m1x2|skl2_cvt_f32x2_e2m1x2(float(%s), float(%s))|u32;pack_u16x2|skl2_pack_u16x2"
        "(uint(%s), uint(%s))|u32;u64_pack|(ulong(uint(%s)) + (ulong(uint(%s)) << 32u))|u64;mul_wide_u32|"
        "(ulong(uint(%s)) * ulong(uint(%s)))|u64;cvt_e2m1x4_f32x4|skl2_cvt_e2m1x4_f32x4(uint(%s), uint(%s"
        "))|f32x4;cvt_e4m3x2_bf16x2|skl2_cvt_e4m3x2_bf16x2(uint(%s), uint(%s))|u32;hmul2_bf16|skl2_hmul2_"
        "bf16(uint(%s), uint(%s))|u32;pack_u32x2|skl2_pack_u32x2(uint(%s), uint(%s))|u32x2;", cl->name, &vt);
        if (tpl) {
            *out_vt = vt;
            return SKL2_ASPF(mc, tpl,
                msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1));
        }
    }
    return msl_alu_pack(mc, cl, out_vt);
}
