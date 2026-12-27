typedef struct {
    const char *name;
    Skl2Expr *const *args;
    size_t argc;
} MslCall;

static const char *msl_call_sr_sync(MslCtx *mc, const char *name, const char **out_vt) {
    const char *tg_bar = "(threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup), 0u)";
    const char *sg_bar = "(simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup), 0u)";
    const char *dv_fnc =
        "(atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, "
        "memory_order_seq_cst, thread_scope_device), 0u)";
    const struct {
        const char *n;
        const char *code;
        const char *vt;
    } kMap[] = {
        {"ctaid_x", "_gid.x", "u32"}, {"ctaid_y", "_gid.y", "u32"}, {"ctaid_z", "_gid.z", "u32"},
        {"tid_x", "_tid", "u32"}, {"lane_id", "_lane", "u32"}, {"warp_id", "_wid", "u32"},
        {"ntid_x", "_ntid", "u32"}, {"ntid_y", "1u", "u32"}, {"grid_x", "_ngr.x", "u32"},
        {"grid_y", "_ngr.y", "u32"}, {"globaltimer_u64", "0ul", "u64"}, {"dyn_smem_base", "_dyn_base", "u32"},
        {"barrier", tg_bar, "u32"}, {"cluster_sync", tg_bar, "u32"}, {"warpsync", sg_bar, "u32"},
        {"membar_sys", dv_fnc, "u32"}, {"membar_all_sys", dv_fnc, "u32"},
        {"membar_all_gpu", dv_fnc, "u32"}, {"membar_gpu", dv_fnc, "u32"},
        {"acqbulk", "0u", "u32"}, {"pdl_wait", "0u", "u32"}, {"preexit", "0u", "u32"},
        {"pdl_release", "0u", "u32"}, {"ldgdepbar", "0u", "u32"}, {"depbar_le", "0u", "u32"},
        {"prefetch_l2", "0u", "u32"}, {"errbar", "0u", "u32"}, {"cctl_ivall", "0u", "u32"},
        {"nanosleep", "0u", "u32"}
    };
    (void)mc;
    for (size_t i = 0u; i < sizeof(kMap) / sizeof(kMap[0]); ++i) {
        if (strcmp(name, kMap[i].n) == 0) {
            *out_vt = kMap[i].vt;
            return kMap[i].code;
        }
    }
    return NULL;
}

static const char *msl_gmem_load(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    static const struct {
        const char *n;
        const char *fn;
        const char *vt;
    } kLoads[] = {
        {"ldg256_stream", "skl2_ldg256", "u32x8"}, {"ldg256_persist", "skl2_ldg256", "u32x8"},
        {"ldg256_default", "skl2_ldg256", "u32x8"}, {"ldg256_sys", "skl2_ldg256", "u32x8"},
        {"ldg128_stream", "skl2_ldg128", "u32x4"}, {"ldg128_persist", "skl2_ldg128", "u32x4"},
        {"ldg128_sys", "skl2_ldg128", "u32x4"},
        {"ldg64_stream", "skl2_ldg64", "u32x2"}, {"ldg64_persist", "skl2_ldg64", "u32x2"},
        {"ldg64_u64", "skl2_ldg64_u64", "u64"}, {"ldg64_sys", "skl2_ldg64_u64", "u64"},
        {"ldg64_gpu", "skl2_ldg64_u64", "u64"}, {"ldg64_acq_sys", "skl2_ldg64_u64", "u64"},
        {"ldg64_acq_gpu", "skl2_ldg64_u64", "u64"},
        {"ldg32_stream", "skl2_ldg32", "u32"}, {"ldg32_persist", "skl2_ldg32", "u32"},
        {"ldg32_sys", "skl2_ldg32", "u32"}, {"ldg32_acq_sys", "skl2_ldg32", "u32"},
        {"ldg16_stream", "skl2_ldg16", "u32"}, {"ldg16_persist", "skl2_ldg16", "u32"},
        {"ldg16_sys", "skl2_ldg16", "u32"},
        {"ldg8_stream", "skl2_ldg8", "u32"}, {"ldg8_persist", "skl2_ldg8", "u32"},
        {"ldg8_sys", "skl2_ldg8", "u32"}
    };
    for (size_t i = 0u; i < sizeof(kLoads) / sizeof(kLoads[0]); ++i) {
        if (strcmp(cl->name, kLoads[i].n) == 0) {
            *out_vt = kLoads[i].vt;
            return skl2_arena_sprintf(mc->a, "%s(%s)", kLoads[i].fn, msl_as_u64(mc, cl->args[0]));
        }
    }
    return NULL;
}

static const char *msl_fmt_stg_bytes(MslCtx *mc, uint32_t nb, const char *ac, Skl2Expr *val_e) {
    const char *vt = NULL;
    const char *vc = msl_emit_expr(mc, val_e, &vt);
    if (nb == 1u) {
        return skl2_arena_sprintf(mc->a, "(skl2_stg8(%s, uint(%s)), 0u)", ac, vc);
    }
    if (nb == 2u) {
        return skl2_arena_sprintf(mc->a, "(skl2_stg16(%s, uint(%s)), 0u)", ac, vc);
    }
    if (nb == 4u) {
        const char *fn = strcmp(vt, "f32") == 0 ? "skl2_stg32_f32" : "skl2_stg32_u32";
        const char *arg = strcmp(vt, "f32") == 0 ? vc : skl2_arena_sprintf(mc->a, "uint(%s)", vc);
        return skl2_arena_sprintf(mc->a, "(%s(%s, %s), 0u)", fn, ac, arg);
    }
    if (nb == 8u) {
        if (strcmp(vt, "u32x2") == 0) {
            return skl2_arena_sprintf(mc->a, "(skl2_stg64_u32x2(%s, %s), 0u)", ac, vc);
        }
        if (strcmp(vt, "f32x2") == 0) {
            return skl2_arena_sprintf(mc->a, "(skl2_stg64_f32x2(%s, %s), 0u)", ac, vc);
        }
        return skl2_arena_sprintf(mc->a, "(skl2_stg64_u64(%s, %s), 0u)", ac, msl_as_u64(mc, val_e));
    }
    if (nb == 16u) {
        const char *fn = strcmp(vt, "f32x4") == 0 ? "skl2_stg128_f32x4" : "skl2_stg128_u32x4";
        return skl2_arena_sprintf(mc->a, "(%s(%s, %s), 0u)", fn, ac, vc);
    }
    return skl2_arena_sprintf(mc->a, "(skl2_stg256_u32x8(%s, %s), 0u)", ac, vc);
}

static const char *msl_gmem_store(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    static const struct {
        const char *n;
        uint32_t nb;
    } kStores[] = {
        {"stg256", 32u}, {"stg256_sys", 32u}, {"stg128", 16u}, {"stg128_stream", 16u},
        {"stg128_sys", 16u}, {"stg64", 8u}, {"stg64_sys", 8u}, {"stg64_gpu", 8u},
        {"stg64_rel_sys", 8u}, {"stg64_rel_gpu", 8u}, {"stg32", 4u}, {"stg32_stream", 4u},
        {"stg32_sys", 4u}, {"stg32_rel_sys", 4u}, {"stg16", 2u}, {"stg16_sys", 2u},
        {"stg8", 1u}, {"stg8_sys", 1u}
    };
    for (size_t i = 0u; i < sizeof(kStores) / sizeof(kStores[0]); ++i) {
        if (strcmp(cl->name, kStores[i].n) == 0) {
            *out_vt = "u32";
            return msl_fmt_stg_bytes(mc, kStores[i].nb, msl_as_u64(mc, cl->args[0]), cl->args[1]);
        }
    }
    return NULL;
}

static const char *msl_gmem_param(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (strcmp(cl->name, "param_u32") == 0 || strcmp(cl->name, "param_f32") == 0 ||
        strcmp(cl->name, "param_u64") == 0) {
        uint32_t boff = (uint32_t)(uintptr_t)skl2_map_get(&mc->blob_offsets, cl->args[0]->sval) - 1u;
        const char *ot = NULL;
        const char *oc = msl_emit_expr(mc, cl->args[1], &ot);
        if (strcmp(cl->name, "param_u32") == 0) {
            *out_vt = "u32";
            return skl2_arena_sprintf(mc->a, "(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s)))",
                boff, oc);
        }
        if (strcmp(cl->name, "param_f32") == 0) {
            *out_vt = "f32";
            return skl2_arena_sprintf(mc->a, "(*reinterpret_cast<constant float *>(_pbuf + %uu + uint(%s)))",
                boff, oc);
        }
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a,
            "(ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s))) | "
            "(ulong(*reinterpret_cast<constant uint *>(_pbuf + %uu + uint(%s) + 4u)) << 32u))",
            boff, oc, boff, oc);
    }
    return NULL;
}


static const char *msl_call_global_mem(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (strcmp(cl->name, "ptr_add") == 0 && cl->argc == 3u) {
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "(%s + %s * %s)",
            msl_as_u64(mc, cl->args[0]), msl_as_u64(mc, cl->args[1]), msl_as_u64(mc, cl->args[2]));
    }
    const char *r = msl_gmem_load(mc, cl, out_vt);
    if (r != NULL) {
        return r;
    }
    r = msl_gmem_store(mc, cl, out_vt);
    if (r != NULL) {
        return r;
    }
    return msl_gmem_param(mc, cl, out_vt);
}

static const char *msl_smem_st_val(MslCtx *mc, const char *off, Skl2Expr *val_e, int32_t is_wide) {
    const char *vt = NULL;
    const char *vc = msl_emit_expr(mc, val_e, &vt);
    if (!is_wide) {
        const char *fn = strcmp(vt, "f32") == 0 ? "skl2_smem_st32_f32" : "skl2_smem_st32_u32";
        const char *arg = strcmp(vt, "f32") == 0 ? vc : skl2_arena_sprintf(mc->a, "uint(%s)", vc);
        return skl2_arena_sprintf(mc->a, "(%s(_sm, %s, %s), 0u)", fn, off, arg);
    }
    const char *fn = strcmp(vt, "f32x4") == 0 ? "skl2_smem_st128_f32x4" : "skl2_smem_st128_u32x4";
    return skl2_arena_sprintf(mc->a, "(%s(_sm, %s, %s), 0u)", fn, off, vc);
}

static const char *msl_ld32_tpl(const char *vt) {
    if (strcmp(vt, "f32") == 0) { return "skl2_smem_ld32_f32(_sm, %s)"; }
    if (strcmp(vt, "i32") == 0) { return "int(skl2_smem_ld32(_sm, %s))"; }
    return "skl2_smem_ld32(_sm, %s)";
}

static const char *msl_smem_sym_ld(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (strcmp(cl->name, "lds32") != 0 && strcmp(cl->name, "lds64") != 0 &&
        strcmp(cl->name, "lds128") != 0 && strcmp(cl->name, "cluster_lds32") != 0) {
        return NULL;
    }
    const MslSmemSym *sym = (const MslSmemSym *)skl2_map_get(&mc->smem, cl->args[0]->sval);
    const char *it = NULL;
    size_t idx_arg = strcmp(cl->name, "cluster_lds32") == 0 ? 2u : 1u;
    const char *ic = msl_emit_expr(mc, cl->args[idx_arg], &it);
    const char *off = skl2_arena_sprintf(mc->a, "(%uu + uint(%s) * %uu)", sym->offset, ic, sym->elem_bytes);
    if (strcmp(cl->name, "lds32") == 0 || strcmp(cl->name, "cluster_lds32") == 0) {
        *out_vt = sym->vtype;
        return skl2_arena_sprintf(mc->a, msl_ld32_tpl(sym->vtype), off);
    }
    if (strcmp(cl->name, "lds64") == 0) {
        *out_vt = strcmp(sym->vtype, "u64") == 0 ? "u64" : "u32x2";
        const char *fn = strcmp(*out_vt, "u64") == 0 ? "skl2_smem_ld64_u64" : "skl2_smem_ld64";
        return skl2_arena_sprintf(mc->a, "%s(_sm, %s)", fn, off);
    }
    *out_vt = strcmp(sym->vtype, "f32") == 0 ? "f32x4" : "u32x4";
    const char *fn = strcmp(*out_vt, "f32x4") == 0 ? "skl2_smem_ld128_f32" : "skl2_smem_ld128";
    return skl2_arena_sprintf(mc->a, "%s(_sm, %s)", fn, off);
}

static const char *msl_smem_sym_st(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (strcmp(cl->name, "sts32") != 0 && strcmp(cl->name, "sts64") != 0 &&
        strcmp(cl->name, "sts128") != 0) {
        return NULL;
    }
    const MslSmemSym *sym = (const MslSmemSym *)skl2_map_get(&mc->smem, cl->args[0]->sval);
    const char *it = NULL;
    const char *ic = msl_emit_expr(mc, cl->args[1], &it);
    const char *off = skl2_arena_sprintf(mc->a, "(%uu + uint(%s) * %uu)", sym->offset, ic, sym->elem_bytes);
    *out_vt = "u32";
    if (strcmp(cl->name, "sts64") == 0) {
        const char *vt = NULL;
        const char *vc = msl_emit_expr(mc, cl->args[2], &vt);
        if (strcmp(vt, "u32x2") == 0) {
            return skl2_arena_sprintf(mc->a, "(skl2_smem_st64_u32x2(_sm, %s, %s), 0u)", off, vc);
        }
        if (strcmp(vt, "f32x2") == 0) {
            return skl2_arena_sprintf(mc->a, "(skl2_smem_st64_f32x2(_sm, %s, %s), 0u)", off, vc);
        }
        return skl2_arena_sprintf(mc->a, "(skl2_smem_st64_u64(_sm, %s, %s), 0u)", off, msl_as_u64(mc, cl->args[2]));
    }
    return msl_smem_st_val(mc, off, cl->args[2], strcmp(cl->name, "sts128") == 0);
}

static const char *msl_smem_dyn(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (msl_has_prefix(cl->name, "dyn_lds")) {
        const char *it = NULL;
        const char *ic = msl_emit_expr(mc, cl->args[0], &it);
        uint32_t eb = strcmp(cl->name, "dyn_lds32_bf32") == 0 ? 1u : 4u;
        const char *off = skl2_arena_sprintf(mc->a, "(_dyn_base + uint(%s) * %uu)", ic, eb);
        if (strcmp(cl->name, "dyn_lds128") == 0) {
            *out_vt = "u32x4";
            return skl2_arena_sprintf(mc->a, "skl2_smem_ld128(_sm, %s)", off);
        }
        if (strcmp(cl->name, "dyn_lds128_f32") == 0) {
            *out_vt = "f32x4";
            return skl2_arena_sprintf(mc->a, "skl2_smem_ld128_f32(_sm, %s)", off);
        }
        if (strcmp(cl->name, "dyn_lds32_f32") == 0) {
            *out_vt = "f32";
            return skl2_arena_sprintf(mc->a, "skl2_smem_ld32_f32(_sm, %s)", off);
        }
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "skl2_smem_ld32(_sm, %s)", off);
    }
    if (strcmp(cl->name, "dyn_sts32") == 0 || strcmp(cl->name, "dyn_sts128") == 0) {
        const char *it = NULL;
        const char *off = skl2_arena_sprintf(mc->a, "(_dyn_base + uint(%s) * 4u)",
            msl_emit_expr(mc, cl->args[0], &it));
        *out_vt = "u32";
        return msl_smem_st_val(mc, off, cl->args[1], strcmp(cl->name, "dyn_sts128") == 0);
    }
    return NULL;
}


static const char *msl_call_smem(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (strcmp(cl->name, "smem_base") == 0) {
        const MslSmemSym *sym = (const MslSmemSym *)skl2_map_get(&mc->smem, cl->args[0]->sval);
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "uint(%uu)", sym->offset);
    }
    const char *r = msl_smem_sym_ld(mc, cl, out_vt);
    if (r != NULL) {
        return r;
    }
    r = msl_smem_sym_st(mc, cl, out_vt);
    if (r != NULL) {
        return r;
    }
    if (strcmp(cl->name, "lds8_addr") == 0 || strcmp(cl->name, "lds32_addr") == 0 ||
        strcmp(cl->name, "lds128_addr") == 0) {
        const char *at = NULL;
        const char *ac = msl_emit_expr(mc, cl->args[0], &at);
        if (strcmp(cl->name, "lds128_addr") == 0) {
            *out_vt = "u32x4";
            return skl2_arena_sprintf(mc->a, "skl2_smem_ld128(_sm, uint(%s))", ac);
        }
        *out_vt = "u32";
        const char *fn = strcmp(cl->name, "lds8_addr") == 0 ? "skl2_smem_ld8" : "skl2_smem_ld32";
        return skl2_arena_sprintf(mc->a, "%s(_sm, uint(%s))", fn, ac);
    }
    if (strcmp(cl->name, "sts32_addr") == 0 || strcmp(cl->name, "sts128_addr") == 0) {
        const char *at = NULL;
        const char *uoff = skl2_arena_sprintf(mc->a, "uint(%s)", msl_emit_expr(mc, cl->args[0], &at));
        *out_vt = "u32";
        return msl_smem_st_val(mc, uoff, cl->args[1], strcmp(cl->name, "sts128_addr") == 0);
    }
    return msl_smem_dyn(mc, cl, out_vt);
}

static const char *msl_call_scaled_mma(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (strcmp(cl->name, "qmma_mxf8_e4m3") != 0 && strcmp(cl->name, "qmma_mxf8_e2m1") != 0 &&
        strcmp(cl->name, "omma_mxf4") != 0) {
        return NULL;
    }
    const char *t0 = NULL;
    const char *t1 = NULL;
    const char *t2 = NULL;
    const char *t3 = NULL;
    const char *t4 = NULL;
    Skl2MetaVal cmv;
    Skl2MetaVal bamv;
    Skl2MetaVal bbmv;
    int32_t cz = skl2_try_eval_meta(mc->a, cl->args[2], &mc->consts, &cmv) &&
                 cmv.kind == META_INT && cmv.ival == 0;
    const char *cc_s = cz ? "skl2_pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f)"
                          : msl_emit_expr(mc, cl->args[2], &t2);
    uint32_t ba = (cl->argc > 5u && skl2_try_eval_meta(mc->a, cl->args[5], &mc->consts, &bamv))
                ? (uint32_t)bamv.ival : 0u;
    uint32_t bb = (cl->argc > 6u && skl2_try_eval_meta(mc->a, cl->args[6], &mc->consts, &bbmv))
                ? (uint32_t)bbmv.ival : 0u;
    const char *a0 = msl_emit_expr(mc, cl->args[0], &t0);
    const char *a1 = msl_emit_expr(mc, cl->args[1], &t1);
    const char *a3 = msl_emit_expr(mc, cl->args[3], &t3);
    const char *a4 = msl_emit_expr(mc, cl->args[4], &t4);
    *out_vt = "f32x4";
    if (strcmp(cl->name, "omma_mxf4") == 0) {
        return skl2_arena_sprintf(mc->a, "skl2_omma_mxf4(_lane, %s, %s, %s, uint(%s), uint(%s), %uu, %uu)",
            a0, a1, cc_s, a3, a4, ba, bb);
    }
    const char *e2 = strcmp(cl->name, "qmma_mxf8_e2m1") == 0 ? "true" : "false";
    return skl2_arena_sprintf(mc->a, "skl2_qmma_mxf8(_lane, %s, %s, %s, uint(%s), uint(%s), %uu, %uu, %s)",
        a0, a1, cc_s, a3, a4, ba, bb, e2);
}

static const char *msl_call_ldsm_mma(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    const char *t0 = NULL;
    const char *t1 = NULL;
    const char *t2 = NULL;
    const char *t3 = NULL;
    const char *t4 = NULL;
    if (strcmp(cl->name, "ldsm_x4") == 0 || strcmp(cl->name, "ldsm_x4_t") == 0) {
        *out_vt = "u32x4";
        const char *tr = strcmp(cl->name, "ldsm_x4_t") == 0 ? "true" : "false";
        return skl2_arena_sprintf(mc->a, "skl2_ldsm_x4(_sm, _lane, uint(%s), %s)",
            msl_emit_expr(mc, cl->args[0], &t0), tr);
    }
    if (strcmp(cl->name, "ldsm_x2") == 0) {
        *out_vt = "u32x2";
        return skl2_arena_sprintf(mc->a, "skl2_ldsm_x2(_sm, _lane, uint(%s))",
            msl_emit_expr(mc, cl->args[0], &t0));
    }
    if (strcmp(cl->name, "mbar_init") == 0 || strcmp(cl->name, "mbar_arrive_tx") == 0 ||
        strcmp(cl->name, "mbar_wait_parity") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_%s(_sm, uint(%s), uint(%s)), 0u)", cl->name,
            msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (strcmp(cl->name, "tma_load_2d") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_tma_load_2d(_sm, uint(%s), %s, uint(%s), uint(%s), uint(%s)), 0u)",
            msl_emit_expr(mc, cl->args[0], &t0), msl_as_u64(mc, cl->args[1]),
            msl_emit_expr(mc, cl->args[2], &t2), msl_emit_expr(mc, cl->args[3], &t3),
            msl_emit_expr(mc, cl->args[4], &t4));
    }
    if (strcmp(cl->name, "hmma16816_bf16") == 0 || strcmp(cl->name, "hmma1688_tf32") == 0) {
        *out_vt = "f32x4";
        return skl2_arena_sprintf(mc->a, "skl2_%s(_lane, %s, %s, %s)", cl->name,
            msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1),
            msl_emit_expr(mc, cl->args[2], &t2));
    }
    return msl_call_scaled_mma(mc, cl, out_vt);
}


static const char *msl_call_async_mma(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    const char *t0 = NULL;
    const char *t1 = NULL;
    const char *t2 = NULL;
    const char *t3 = NULL;
    const char *t4 = NULL;
    if (strcmp(cl->name, "ldgsts128") == 0) {
        const MslSmemSym *sym = (const MslSmemSym *)skl2_map_get(&mc->smem, cl->args[0]->sval);
        const char *ic = msl_emit_expr(mc, cl->args[1], &t0);
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_ldgsts128_fn(_sm, %uu + uint(%s) * %uu, %s, 1u), 0u)",
            sym->offset, ic, sym->elem_bytes, msl_as_u64(mc, cl->args[2]));
    }
    if (strcmp(cl->name, "ldgsts128_addr") == 0 || strcmp(cl->name, "ldgsts128_z") == 0) {
        const char *sc = msl_emit_expr(mc, cl->args[0], &t0);
        const char *pc = cl->argc > 2u ? msl_emit_expr(mc, cl->args[2], &t1) : "1u";
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_ldgsts128_fn(_sm, uint(%s), %s, uint(%s)), 0u)",
            sc, msl_as_u64(mc, cl->args[1]), pc);
    }
    if (strcmp(cl->name, "ldgsts32") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_ldgsts32_fn(_sm, uint(%s), %s), 0u)",
            msl_emit_expr(mc, cl->args[0], &t0), msl_as_u64(mc, cl->args[1]));
    }
    (void)t2;
    (void)t3;
    (void)t4;
    return msl_call_ldsm_mma(mc, cl, out_vt);
}

static const char *msl_shfl_fn_name(const char *name) {
    if (strcmp(name, "shfl_xor") == 0) {
        return "simd_shuffle_xor";
    }
    if (strcmp(name, "shfl_down") == 0) {
        return "simd_shuffle_down";
    }
    if (strcmp(name, "shfl_up") == 0) {
        return "simd_shuffle_up";
    }
    if (strcmp(name, "shfl_idx") == 0) {
        return "simd_shuffle";
    }
    return NULL;
}

static const char *msl_call_warp_red(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    const char *t0 = NULL;
    if (strcmp(cl->name, "warp_sum") == 0 || strcmp(cl->name, "warp_max") == 0) {
        *out_vt = "f32";
        const char *fn = strcmp(cl->name, "warp_max") == 0 ? "simd_max" : "simd_sum";
        return skl2_arena_sprintf(mc->a, "%s(float(%s))", fn, msl_emit_expr(mc, cl->args[0], &t0));
    }
    if (strcmp(cl->name, "oct_sum") == 0 || strcmp(cl->name, "oct_max") == 0 ||
        strcmp(cl->name, "quad_sum") == 0 || strcmp(cl->name, "quad_max") == 0) {
        *out_vt = "f32";
        uint32_t mm = msl_has_prefix(cl->name, "oct_") ? 4u : 2u;
        const char *is_mx = strstr(cl->name, "_max") != NULL ? "true" : "false";
        return skl2_arena_sprintf(mc->a, "skl2_subwarp_reduce(float(%s), %uu, %s)",
            msl_emit_expr(mc, cl->args[0], &t0), mm, is_mx);
    }
    return NULL;
}


static const char *msl_call_simd_ops(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    const char *t0 = NULL;
    const char *t1 = NULL;
    if (strcmp(cl->name, "ballot") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "simd_or(bool(%s) ? (1u << _lane) : 0u)",
            msl_emit_expr(mc, cl->args[0], &t0));
    }
    const char *sfn = msl_shfl_fn_name(cl->name);
    if (sfn != NULL) {
        const char *vc = msl_emit_expr(mc, cl->args[0], &t0);
        const char *ac = msl_emit_expr(mc, cl->args[1], &t1);
        *out_vt = t0;
        return skl2_arena_sprintf(mc->a, "%s(%s, ushort(uint(%s) & 31u))", sfn, vc, ac);
    }
    if (strcmp(cl->name, "shfl_idx_u64") == 0 || strcmp(cl->name, "shfl_xor_u64") == 0) {
        const char *vc = msl_as_u64(mc, cl->args[0]);
        const char *ac = msl_emit_expr(mc, cl->args[1], &t1);
        *out_vt = "u64";
        const char *lane_e = strcmp(cl->name, "shfl_xor_u64") == 0
            ? skl2_arena_sprintf(mc->a, "(_lane ^ uint(%s))", ac)
            : skl2_arena_sprintf(mc->a, "uint(%s)", ac);
        return skl2_arena_sprintf(mc->a, "skl2_shfl_u64(%s, %s)", vc, lane_e);
    }
    return msl_call_warp_red(mc, cl, out_vt);
}

static const char *msl_call_simd_atom(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    const char *r = msl_call_simd_ops(mc, cl, out_vt);
    if (r != NULL) {
        return r;
    }
    const char *t1 = NULL;
    if (strcmp(cl->name, "atomg_add_u32") == 0 || strcmp(cl->name, "atomg_max_u32") == 0 ||
        strcmp(cl->name, "atomg_exch_u32") == 0 || strcmp(cl->name, "atomg_add_bf16x2") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "skl2_%s(%s, uint(%s))", cl->name,
            msl_as_u64(mc, cl->args[0]), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (strcmp(cl->name, "atomg_add_f32") == 0) {
        *out_vt = "f32";
        return skl2_arena_sprintf(mc->a, "skl2_atomg_add_f32(%s, float(%s))",
            msl_as_u64(mc, cl->args[0]), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (strcmp(cl->name, "redg_add_f32") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_atomg_add_f32(%s, float(%s)), 0u)",
            msl_as_u64(mc, cl->args[0]), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (strcmp(cl->name, "redg_add_bf16x2") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "(skl2_atomg_add_bf16x2(%s, uint(%s)), 0u)",
            msl_as_u64(mc, cl->args[0]), msl_emit_expr(mc, cl->args[1], &t1));
    }
    if (strcmp(cl->name, "atomg_add_u64") == 0 || strcmp(cl->name, "atomg_max_u64") == 0) {
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "skl2_%s(%s, %s)", cl->name,
            msl_as_u64(mc, cl->args[0]), msl_as_u64(mc, cl->args[1]));
    }
    if (strcmp(cl->name, "atomg_cas_u64") == 0) {
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "skl2_atomg_cas_u64(%s, %s, %s)",
            msl_as_u64(mc, cl->args[0]), msl_as_u64(mc, cl->args[1]), msl_as_u64(mc, cl->args[2]));
    }
    return NULL;
}

static const char *msl_alu_unary_math(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    static const struct {
        const char *n;
        const char *tpl;
        const char *vt;
    } kUn[] = {
        {"fabsf", "fabs(float(%s))", "f32"}, {"rcp", "skl2_rcp(float(%s))", "f32"},
        {"rsqrt", "skl2_rsqrt(float(%s))", "f32"}, {"exp2_ftz", "skl2_exp2_ftz(float(%s))", "f32"},
        {"lg2_ftz", "skl2_lg2_ftz(float(%s))", "f32"}, {"sin_ftz", "skl2_sin_ftz(float(%s))", "f32"},
        {"cos_ftz", "skl2_cos_ftz(float(%s))", "f32"}, {"expf_fast", "skl2_expf_fast(float(%s))", "f32"},
        {"silu", "skl2_silu(float(%s))", "f32"}, {"u32_to_f32", "float(uint(%s))", "f32"},
        {"i32_to_f32", "float(int(%s))", "f32"}, {"u32_as_f32", "as_type<float>(uint(%s))", "f32"},
        {"f32_as_u32", "as_type<uint>(float(%s))", "u32"}, {"bf16_lo", "skl2_bf16_lo(uint(%s))", "f32"},
        {"bf16_to_f32", "skl2_bf16_lo(uint(%s))", "f32"}, {"bf16_hi", "skl2_bf16_hi(uint(%s))", "f32"},
        {"f32_to_bf16", "skl2_f32_to_bf16(float(%s))", "u32"}
    };
    const char *t0 = NULL;
    for (size_t i = 0u; i < sizeof(kUn) / sizeof(kUn[0]); ++i) {
        if (strcmp(cl->name, kUn[i].n) == 0) {
            *out_vt = kUn[i].vt;
            return skl2_arena_sprintf(mc->a, kUn[i].tpl, msl_emit_expr(mc, cl->args[0], &t0));
        }
    }
    return NULL;
}

static const char *msl_alu_unary(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (strcmp(cl->name, "u64_lo") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "static_cast<uint>((%s) & 0xFFFFFFFFul)", msl_as_u64(mc, cl->args[0]));
    }
    if (strcmp(cl->name, "u64_hi") == 0) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "static_cast<uint>((%s) >> 32u)", msl_as_u64(mc, cl->args[0]));
    }
    if (strcmp(cl->name, "bswap64") == 0) {
        *out_vt = "u64";
        return skl2_arena_sprintf(mc->a, "skl2_bswap64(%s)", msl_as_u64(mc, cl->args[0]));
    }
    const char *r = msl_alu_unary_math(mc, cl, out_vt);
    if (r != NULL) {
        return r;
    }
    static const struct {
        const char *n;
        const char *tpl;
        const char *vt;
    } kConv[] = {
        {"cvt_f32x4_e2m1x4", "skl2_cvt_f32x4_e2m1x4(%s)", "u32"},
        {"lo_u32x2", "skl2_lo_u32x2(%s)", "u32x2"}, {"hi_u32x2", "skl2_hi_u32x2(%s)", "u32x2"},
        {"u32_to_u64", "static_cast<ulong>(static_cast<uint>(%s))", "u64"},
        {"i32_to_u64", "static_cast<ulong>(static_cast<long>(static_cast<int>(%s)))", "u64"},
        {"e4m3_to_f32", "skl2_e4m3_to_f32(uint(%s))", "f32"},
        {"ue4m3_to_f32", "skl2_ue4m3_to_f32(uint(%s))", "f32"},
        {"ue8m0_to_f32", "skl2_ue8m0_to_f32(uint(%s))", "f32"},
        {"pow2_ceil_e8m0_bits", "skl2_pow2_ceil_e8m0_bits(float(%s))", "u32"},
        {"cvt_e2m1x2_f32x2", "skl2_cvt_e2m1x2_f32x2(uint(%s))", "f32x2"},
        {"cvt_e4m3x4_f32x4", "skl2_cvt_e4m3x4_f32x4(uint(%s))", "f32x4"},
        {"cvt_e4m3x4_bf16x4", "skl2_cvt_e4m3x4_bf16x4(uint(%s))", "u32x2"},
        {"const_p2", "skl2_const_p2(uint(%s))", "u32"}, {"popc", "uint(popcount(uint(%s)))", "u32"},
        {"brev", "uint(reverse_bits(uint(%s)))", "u32"}, {"ctz", "uint(ctz(uint(%s)))", "u32"},
        {"bswap32", "skl2_bswap32(uint(%s))", "u32"}
    };
    const char *t0 = NULL;
    for (size_t i = 0u; i < sizeof(kConv) / sizeof(kConv[0]); ++i) {
        if (strcmp(cl->name, kConv[i].n) == 0) {
            *out_vt = kConv[i].vt;
            return skl2_arena_sprintf(mc->a, kConv[i].tpl, msl_emit_expr(mc, cl->args[0], &t0));
        }
    }
    return NULL;
}

static const char *msl_alu_pack(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    const char *t0 = NULL;
    const char *t1 = NULL;
    const char *t2 = NULL;
    if (strcmp(cl->name, "fma") == 0 && cl->argc == 3u) {
        *out_vt = "f32";
        return skl2_arena_sprintf(mc->a, "fma(float(%s), float(%s), float(%s))",
            msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1),
            msl_emit_expr(mc, cl->args[2], &t2));
    }
    if (strcmp(cl->name, "prmt_i") == 0 && cl->argc == 3u) {
        *out_vt = "u32";
        return skl2_arena_sprintf(mc->a, "skl2_prmt_i(uint(%s), uint(%s), uint(%s))",
            msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1),
            msl_emit_expr(mc, cl->args[2], &t2));
    }
    if (strcmp(cl->name, "pack_u32x4") == 0 || strcmp(cl->name, "pack_f32x4") == 0 ||
        strcmp(cl->name, "pack_u32x8") == 0) {
        const char *vt = cl->name + 5;
        const char *cast = strcmp(vt, "f32x4") == 0 ? "float" : "uint";
        Skl2Buf sb;
        skl2_buf_init(&sb);
        skl2_buf_printf(&sb, "skl2_%s(", cl->name);
        for (size_t i = 0u; i < cl->argc; ++i) {
            if (i > 0u) {
                skl2_buf_puts(&sb, ", ");
            }
            skl2_buf_printf(&sb, "%s(%s)", cast, msl_emit_expr(mc, cl->args[i], &t0));
        }
        skl2_buf_push_u8(&sb, ')');
        char *res = skl2_arena_strndup(mc->a, (const char *)sb.data, sb.len);
        skl2_buf_free(&sb);
        *out_vt = vt;
        return res;
    }
    return NULL;
}

static const char *msl_call_alu(MslCtx *mc, const MslCall *cl, const char **out_vt) {
    if (cl->argc == 1u) {
        const char *u = msl_alu_unary(mc, cl, out_vt);
        if (u != NULL) {
            return u;
        }
    }
    static const struct {
        const char *n;
        const char *tpl;
        const char *vt;
    } kBin[] = {
        {"maxf", "skl2_maxf(float(%s), float(%s))", "f32"},
        {"minf", "skl2_minf(float(%s), float(%s))", "f32"},
        {"min_u32", "min(uint(%s), uint(%s))", "u32"},
        {"max_u32", "max(uint(%s), uint(%s))", "u32"},
        {"min_i32", "min(int(%s), int(%s))", "i32"},
        {"max_i32", "max(int(%s), int(%s))", "i32"},
        {"fmul_rz", "skl2_fmul_rz(float(%s), float(%s))", "f32"},
        {"pack_bf16x2", "skl2_pack_bf16x2(float(%s), float(%s))", "u32"},
        {"cvt_f32x2_e4m3x2", "skl2_cvt_f32x2_e4m3x2(float(%s), float(%s))", "u32"},
        {"cvt_f32x2_e2m1x2", "skl2_cvt_f32x2_e2m1x2(float(%s), float(%s))", "u32"},
        {"pack_u16x2", "skl2_pack_u16x2(uint(%s), uint(%s))", "u32"},
        {"u64_pack", "(ulong(uint(%s)) | (ulong(uint(%s)) << 32u))", "u64"},
        {"mul_wide_u32", "(ulong(uint(%s)) * ulong(uint(%s)))", "u64"},
        {"cvt_e2m1x4_f32x4", "skl2_cvt_e2m1x4_f32x4(uint(%s), uint(%s))", "f32x4"},
        {"cvt_e4m3x2_bf16x2", "skl2_cvt_e4m3x2_bf16x2(uint(%s), uint(%s))", "u32"},
        {"hmul2_bf16", "skl2_hmul2_bf16(uint(%s), uint(%s))", "u32"},
        {"pack_u32x2", "skl2_pack_u32x2(uint(%s), uint(%s))", "u32x2"}
    };
    if (cl->argc == 2u) {
        const char *t0 = NULL;
        const char *t1 = NULL;
        for (size_t i = 0u; i < sizeof(kBin) / sizeof(kBin[0]); ++i) {
            if (strcmp(cl->name, kBin[i].n) == 0) {
                *out_vt = kBin[i].vt;
                return skl2_arena_sprintf(mc->a, kBin[i].tpl,
                    msl_emit_expr(mc, cl->args[0], &t0), msl_emit_expr(mc, cl->args[1], &t1));
            }
        }
    }
    return msl_alu_pack(mc, cl, out_vt);
}
