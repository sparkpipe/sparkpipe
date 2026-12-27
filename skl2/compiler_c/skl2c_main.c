#include "skl2_common.h"
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
static void write_if_changed(const char *path, const void *data, size_t len) {
    size_t old_len = 0u;
    char *old = skl2_read_file(path, &old_len);
    if (old != NULL) { int32_t same = old_len == len && (len == 0u || memcmp(old, data, len) == 0);
    skl2_xfree(old);
    if (same) return; }
    char tmp_path[SKL2_PATH_CAP + 64u];
    int32_t n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path, (int64_t)getpid());
    if (n < 0 || (size_t)n >= sizeof(tmp_path)) { fprintf(stderr, "skl2c: output path too int64_t: '%s'\n", path);
    exit(1); }
    FILE *wf = fopen(tmp_path, "wb");
    if (wf == NULL) { fprintf(stderr, "skl2c: cannot write '%s': %s\n", tmp_path, strerror(errno));
    exit(1); }
    if (len > 0u && fwrite(data, 1u, len, wf) != len) { fclose(wf);
    remove(tmp_path);
    fprintf(stderr, "skl2c: short write to '%s'\n", tmp_path);
    exit(1); }
    if (fclose(wf) != 0) { remove(tmp_path);
    fprintf(stderr, "skl2c: close failed for '%s': %s\n", tmp_path, strerror(errno));
    exit(1); }
    if (rename(tmp_path, path) != 0) { remove(tmp_path);
    fprintf(stderr, "skl2c: cannot rename '%s' to '%s': %s\n", tmp_path, path, strerror(errno));
    exit(1);
    } }
static int32_t dir_exists(const char *path) { struct stat st;
return stat(path, &st) == 0 && S_ISDIR(st.st_mode); }
static int32_t try_root_cand(const char *base, const char *sub, char *out, size_t cap) {
    char cand[SKL2_PATH_CAP + 32u];
    int32_t n = snprintf(cand, sizeof(cand), "%s%s/models", base, sub);
    if (n < 0 || n >= (int32_t)sizeof(cand) || !dir_exists(cand)) {
        return 0;
    }
    int32_t w = snprintf(out, cap, "%s%s", base, sub);
    return (w >= 0 && w < (int32_t)cap) ? 1 : -1;
}

static int32_t scan_parent_roots(char *rp, char *out, size_t cap) {
    for (int32_t up = 0; up < 4; ++up) {
        char *sl = strrchr(rp, '/');
        if (sl == NULL) {
            return 0;
        }
        *sl = '\0';
        int32_t r1 = try_root_cand(rp, "/skl2", out, cap);
        if (r1 != 0) {
            return r1 > 0 ? 1 : 0;
        }
        int32_t r2 = try_root_cand(rp, "", out, cap);
        if (r2 != 0) {
            return r2 > 0 ? 1 : 0;
        }
    }
    return 0;
}

static void find_skl2_root(const char *argv0, char *out, size_t cap) {
    char rp[SKL2_PATH_CAP];
    if (dir_exists("skl2/models") && dir_exists("skl2/stdlib")) {
        snprintf(out, cap, "%s", realpath("skl2", rp) != NULL ? rp : "skl2");
        return;
    }
    if (argv0 != NULL && realpath(argv0, rp) != NULL && scan_parent_roots(rp, out, cap)) {
        return;
    }
    snprintf(out, cap, "skl2");
}

static void append_skl2_glob(Skl2Arena *a, const char *dir, Skl2Vec *out) {
    DIR *dp = opendir(dir);
    if (dp == NULL) {
        return;
    }
    Skl2Vec tmp;
    skl2_vec_init(&tmp);
    for (;;) {
        struct dirent *de = readdir(dp);
        if (de == NULL) {
            break;
        }
        size_t n = strlen(de->d_name);
        if (n > 5u && strcmp(de->d_name + n - 5u, ".skl2") == 0) {
            skl2_vec_push(&tmp, skl2_arena_sprintf(a, "%s/%s", dir, de->d_name));
        }
    }
    closedir(dp);
    if (tmp.len > 1u) {
        qsort(tmp.items, tmp.len, sizeof(void *), skl2_str_cmp_ptr);
    }
    for (size_t i = 0u; i < tmp.len; ++i) {
        skl2_vec_push(out, tmp.items[i]);
    }
    skl2_vec_free(&tmp);
}
static void emit_deps_file(const char *deps_path, const char *target, const Skl2Vec *files) {
    Skl2Buf b;
    skl2_buf_init(&b);
    skl2_buf_printf(&b, "%s:", target);
    for (size_t i = 0u; i < files->len; ++i) skl2_buf_printf(&b, " %s", (const char *)files->items[i]);
    skl2_buf_push_u8(&b, '\n');
    write_if_changed(deps_path, b.data, b.len);
    skl2_buf_free(&b); }
typedef struct {
    Skl2Arena arena;
    Skl2Err err;
    int32_t is_lock;
    int32_t check_flag;
    int32_t stats_flag;
    int32_t need_compile;
    int32_t need_lower;
    const char *output;
    const char *manifest_path;
    const char *arch;
    const char *emit_model_manifest;
    const char *emit_deps;
    const char *emit_c_header;
    const char *emit_embedded_h;
    const char *emit_policy_h;
    const char *emit_bundle;
    const char *fallback_include;
    const char *prefix;
    const char *audit_repo_dir;
    const char *verify_lock_path;
    const char *dump_ir_path;
    const char *bundle_prim_name;
    const char *bundle_prim_ver;
    Skl2Vec inputs;
    Skl2Vec only_list;
    Skl2Vec rename_list;
    Skl2Vec model_list;
    Skl2Vec prim_list;
    Skl2Map renames;
    Skl2Map only_set;
    Skl2Map avail;
    Skl2Unit *unit;
    Skl2ModelPlan *model_plan;
    char skl2_root[SKL2_PATH_CAP];
} Skl2CliCtx;

typedef struct {
    const char *a;
    const char *b;
    const char **dst;
} Skl2StrOpt;

typedef struct {
    const char *a;
    Skl2Vec *dst;
} Skl2VecOpt;

static void cli_ctx_init(Skl2CliCtx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    skl2_arena_init(&ctx->arena);
    ctx->arch = "sm121";
    ctx->prefix = "Skl2Embedded";
    ctx->bundle_prim_name = "";
    ctx->bundle_prim_ver = "";
    skl2_vec_init(&ctx->inputs);
    skl2_vec_init(&ctx->only_list);
    skl2_vec_init(&ctx->rename_list);
    skl2_vec_init(&ctx->model_list);
    skl2_vec_init(&ctx->prim_list);
    skl2_map_init(&ctx->renames);
    skl2_map_init(&ctx->only_set);
    skl2_map_init(&ctx->avail);
}

static void cli_ctx_free(Skl2CliCtx *ctx) {
    skl2_map_free(&ctx->only_set);
    skl2_map_free(&ctx->avail);
    skl2_map_free(&ctx->renames);
    skl2_vec_free(&ctx->inputs);
    skl2_vec_free(&ctx->only_list);
    skl2_vec_free(&ctx->rename_list);
    skl2_vec_free(&ctx->model_list);
    skl2_vec_free(&ctx->prim_list);
    skl2_arena_free(&ctx->arena);
}

static int32_t match_str_opt(const Skl2StrOpt *opt, const char *arg, const char *next) {
    int32_t hit = strcmp(arg, opt->a) == 0;
    if (!hit && opt->b != NULL) {
        hit = strcmp(arg, opt->b) == 0;
    }
    if (!hit || next == NULL) {
        return 0;
    }
    if (next[0] == '-' && next[1] != '\0') {
        return 0;
    }
    *opt->dst = next;
    return 1;
}

static int32_t match_any_str_opt(Skl2CliCtx *ctx, const char *arg, const char *next) {
    const Skl2StrOpt str_opts[] = {
        { "-o", "--output", &ctx->output },
        { "--manifest", NULL, &ctx->manifest_path },
        { "--arch", NULL, &ctx->arch },
        { "--emit-model-manifest", NULL, &ctx->emit_model_manifest },
        { "--emit-deps", NULL, &ctx->emit_deps },
        { "--emit-c-header", NULL, &ctx->emit_c_header },
        { "--emit-embedded-h", "--emit-header", &ctx->emit_embedded_h },
        { "--emit-policy-h", NULL, &ctx->emit_policy_h },
        { "--emit-bundle", NULL, &ctx->emit_bundle },
        { "--fallback-include", NULL, &ctx->fallback_include },
        { "--prefix", NULL, &ctx->prefix },
        { "--audit-repo", NULL, &ctx->audit_repo_dir },
        { "--verify-lock", NULL, &ctx->verify_lock_path },
        { "--dump-ir", NULL, &ctx->dump_ir_path }
    };
    size_t count = sizeof(str_opts) / sizeof(str_opts[0]);
    for (size_t i = 0u; i < count; ++i) {
        if (match_str_opt(&str_opts[i], arg, next)) {
            return 1;
        }
    }
    return 0;
}

static int32_t match_any_vec_opt(Skl2CliCtx *ctx, const char *arg, const char *next) {
    const Skl2VecOpt vec_opts[] = {
        { "--only", &ctx->only_list },
        { "--rename", &ctx->rename_list },
        { "--model", &ctx->model_list },
        { "--primitive", &ctx->prim_list }
    };
    if (next == NULL || next[0] == '-') {
        return 0;
    }
    size_t count = sizeof(vec_opts) / sizeof(vec_opts[0]);
    for (size_t i = 0u; i < count; ++i) {
        if (strcmp(arg, vec_opts[i].a) == 0) {
            skl2_vec_push(vec_opts[i].dst, (void *)next);
            return 1;
        }
    }
    return 0;
}

static int32_t parse_cli_args(Skl2CliCtx *ctx, int32_t argc, char **argv) {
    int32_t idx = 1;
    if (idx < argc && strcmp(argv[idx], "lock") == 0) {
        ctx->is_lock = 1;
        idx++;
    }
    while (idx < argc) {
        const char *arg = argv[idx++];
        const char *next = idx < argc ? argv[idx] : NULL;
        if (match_any_str_opt(ctx, arg, next) || match_any_vec_opt(ctx, arg, next)) {
            idx++;
            continue;
        }
        if (strcmp(arg, "--check") == 0) {
            ctx->check_flag = 1;
        } else if (strcmp(arg, "--stats") == 0) {
            ctx->stats_flag = 1;
        } else if (arg[0] == '-') {
            fprintf(stderr, "skl2c: unknown or incomplete option: %s\n", arg);
            return 2;
        } else {
            skl2_vec_push(&ctx->inputs, (void *)arg);
        }
    }
    return 0;
}

static int32_t validate_cli_opts(Skl2CliCtx *ctx) {
    if (!sklc_arch_info(ctx->arch, NULL, &ctx->arch, NULL)) {
        fprintf(stderr, "skl2c: invalid --arch: %s\n", ctx->arch);
        return 2;
    }
    if (!skl2_is_c_ident(ctx->prefix)) {
        fprintf(stderr, "skl2c: invalid --prefix (must be C identifier): %s\n", ctx->prefix);
        return 2;
    }
    return 0;
}

static void run_audit_repo(Skl2CliCtx *ctx) {
    Skl2Buf out_json;
    skl2_buf_init(&out_json);
    skl2_audit_repo(&ctx->arena, &ctx->err, ctx->audit_repo_dir, &out_json);
    fwrite(out_json.data, 1u, out_json.len, stdout);
    skl2_buf_free(&out_json);
}

static int32_t resolve_inputs(Skl2CliCtx *ctx) {
    if (ctx->inputs.len > 0u) {
        return 0;
    }
    if (ctx->model_list.len > 0u) {
        char *fam = skl2_arena_sprintf(&ctx->arena, "%s/models/families.skl2", ctx->skl2_root);
        skl2_vec_push(&ctx->inputs, fam);
        if (ctx->need_lower) {
            append_skl2_glob(&ctx->arena, skl2_arena_sprintf(&ctx->arena, "%s/kernels", ctx->skl2_root), &ctx->inputs);
        }
        return 0;
    }
    if (ctx->prim_list.len > 0u) {
        append_skl2_glob(&ctx->arena, skl2_arena_sprintf(&ctx->arena, "%s/stdlib", ctx->skl2_root), &ctx->inputs);
        if (ctx->need_lower) {
            append_skl2_glob(&ctx->arena, skl2_arena_sprintf(&ctx->arena, "%s/kernels", ctx->skl2_root), &ctx->inputs);
        }
        return 0;
    }
    fprintf(stderr, "skl2c: error: the following arguments are required: inputs\n");
    return 2;
}

static int32_t parse_renames(Skl2CliCtx *ctx) {
    for (size_t i = 0u; i < ctx->rename_list.len; ++i) {
        const char *spec = (const char *)ctx->rename_list.items[i];
        const char *eq = strchr(spec, '=');
        if (eq == NULL || eq == spec || eq[1] == '\0') {
            fprintf(stderr, "invalid --rename spec (expected SRC=DST): '%s'\n", spec);
            return 1;
        }
        char *key = skl2_arena_strndup(&ctx->arena, spec, (size_t)(eq - spec));
        skl2_map_set(&ctx->renames, key, (void *)(eq + 1));
    }
    return 0;
}

static void load_and_verify_unit(Skl2CliCtx *ctx) {
    const char *roots[1] = { ctx->skl2_root };
    size_t bytes = ctx->inputs.len * sizeof(const char *);
    const char **in_paths = (const char **)skl2_arena_alloc(&ctx->arena, bytes);
    for (size_t i = 0u; i < ctx->inputs.len; ++i) {
        in_paths[i] = (const char *)ctx->inputs.items[i];
    }
    ctx->unit = skl2_load_unit(&ctx->arena, &ctx->err, in_paths, ctx->inputs.len, roots, 1u);
    if (ctx->verify_lock_path == NULL) {
        return;
    }
    size_t llen = 0u;
    char *ltxt = skl2_read_file(ctx->verify_lock_path, &llen);
    if (ltxt == NULL) {
        skl2_fail(&ctx->err, "E_IO", ctx->verify_lock_path, 1, "cannot read lockfile");
    }
    if (llen > 0u && memchr(ltxt, '\0', llen) != NULL) {
        skl2_xfree(ltxt);
        skl2_fail(&ctx->err, "E_LOCKFILE", ctx->verify_lock_path, 1, "embedded NUL byte in lockfile");
    }
    skl2_verify_lockfile(&ctx->arena, &ctx->err, ctx->unit, ltxt);
    skl2_xfree(ltxt);
}

static int32_t handle_lock_or_model(Skl2CliCtx *ctx) {
    int32_t has_all_model = 0;
    for (size_t i = 0u; i < ctx->model_list.len; ++i) {
        if (strcmp((const char *)ctx->model_list.items[i], "all") == 0) {
            has_all_model = 1;
        }
    }
    int32_t use_filter = ctx->model_list.len > 0u && !has_all_model;
    const char **mfilter = use_filter ? (const char **)ctx->model_list.items : NULL;
    size_t mfilter_n = use_filter ? ctx->model_list.len : 0u;
    if (!ctx->is_lock && ctx->model_list.len == 0u && ctx->emit_model_manifest == NULL) {
        return 0;
    }
    Skl2Buf jout;
    skl2_buf_init(&jout);
    if (ctx->is_lock) {
        skl2_build_lockfile_json(&ctx->arena, &ctx->err, ctx->unit, mfilter, mfilter_n, &jout);
    } else {
        ctx->model_plan = skl2_resolve_models(&ctx->arena, &ctx->err, ctx->unit, mfilter, mfilter_n);
        skl2_emit_model_plan_json(&ctx->arena, ctx->model_plan, &jout);
    }
    const char *dst_p = ctx->is_lock ? ctx->output : ctx->emit_model_manifest;
    if (dst_p != NULL) {
        write_if_changed(dst_p, jout.data, jout.len);
    } else if (!ctx->need_lower && ctx->emit_policy_h == NULL) {
        fwrite(jout.data, 1u, jout.len, stdout);
    }
    skl2_buf_free(&jout);
    return ctx->is_lock || (!ctx->need_lower && ctx->emit_policy_h == NULL);
}

static int32_t handle_policy_header(Skl2CliCtx *ctx) {
    if (ctx->emit_policy_h == NULL) {
        return 0;
    }
    const char *p_name = NULL;
    const char *p_ver = "latest";
    if (ctx->prim_list.len > 1u) {
        skl2_fail(&ctx->err, "E_REF", "<cli>", 1, "--emit-policy-h accepts at most one --primitive");
    }
    if (ctx->prim_list.len == 1u) {
        skl2_split_ver_spec(&ctx->arena, (const char *)ctx->prim_list.items[0], &p_name, &p_ver);
    }
    Skl2Buf pout;
    skl2_buf_init(&pout);
    skl2_emit_policy_header(&ctx->arena, &ctx->err, ctx->unit, p_name, p_ver,
                            ctx->model_plan, ctx->fallback_include, &pout);
    write_if_changed(ctx->emit_policy_h, pout.data, pout.len);
    skl2_buf_free(&pout);
    if (ctx->emit_deps != NULL && !ctx->need_lower) {
        emit_deps_file(ctx->emit_deps, ctx->emit_policy_h, &ctx->unit->files);
    }
    return !ctx->need_lower;
}

static void populate_avail_and_only(Skl2CliCtx *ctx) {
    for (size_t i = 0u; i < ctx->unit->kernels.len; ++i) {
        Skl2KernelDef *kd = (Skl2KernelDef *)ctx->unit->kernels.items[i];
        skl2_map_set(&ctx->avail, kd->name, (void *)1);
    }
    for (size_t i = 0u; i < ctx->unit->instantiations.len; ++i) {
        Skl2InstDef *id = (Skl2InstDef *)ctx->unit->instantiations.items[i];
        skl2_map_set(&ctx->avail, id->name, (void *)1);
    }
    for (size_t i = 0u; i < ctx->only_list.len; ++i) {
        const char *onm = (const char *)ctx->only_list.items[i];
        if (!skl2_map_has(&ctx->avail, onm)) {
            skl2_fail(&ctx->err, "E_UNDEF", "<cli>", 1, "unknown --only kernel '%s'", onm);
        }
        skl2_map_set(&ctx->only_set, onm, (void *)1);
    }
}

static void collect_pinned_primitives(Skl2CliCtx *ctx, Skl2Map *pinned) {
    if (ctx->model_plan == NULL || ctx->model_plan->models.len != 1u) {
        return;
    }
    Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(
        &ctx->model_plan->models, ctx->model_plan->models.order[0]);
    for (size_t i = 0u; i < rm->resolved_primitives.len; ++i) {
        const char *pn = rm->resolved_primitives.order[i];
        const char *pv = (const char *)skl2_map_get(&rm->resolved_primitives, pn);
        const char *col = strchr(pv, ':');
        void *val = col != NULL ? (void *)skl2_arena_strndup(&ctx->arena, pv, (size_t)(col - pv)) : (void *)pv;
        skl2_map_set(pinned, pn, val);
    }
}

static int32_t can_emit_fallback(Skl2CliCtx *ctx, int32_t all_latest) {
    if (ctx->emit_embedded_h == NULL || ctx->fallback_include == NULL || !all_latest) {
        return 0;
    }
    if (ctx->output != NULL || ctx->emit_bundle != NULL) {
        return 0;
    }
    return ctx->emit_c_header == NULL && ctx->dump_ir_path == NULL;
}

static void emit_fallback_header(Skl2CliCtx *ctx) {
    Skl2Buf fb;
    skl2_buf_init(&fb);
    skl2_buf_printf(&fb, "#include \"%s\"\n", ctx->fallback_include);
    write_if_changed(ctx->emit_embedded_h, fb.data, fb.len);
    skl2_buf_free(&fb);
    if (ctx->emit_deps != NULL) {
        emit_deps_file(ctx->emit_deps, ctx->emit_embedded_h, &ctx->unit->files);
    }
}

static int32_t select_primitive_kernels(Skl2CliCtx *ctx) {
    Skl2Map pinned;
    skl2_map_init(&pinned);
    collect_pinned_primitives(ctx, &pinned);
    size_t bytes = ctx->prim_list.len * sizeof(const char *);
    const char **pspecs = (const char **)skl2_arena_alloc(&ctx->arena, bytes);
    int32_t all_latest = 1;
    for (size_t i = 0u; i < ctx->prim_list.len; ++i) {
        const char *s = (const char *)ctx->prim_list.items[i];
        if (strchr(s, '@') != NULL) {
            pspecs[i] = s;
        } else {
            const char *pv = skl2_map_has(&pinned, s) ? (const char *)skl2_map_get(&pinned, s) : "latest";
            pspecs[i] = skl2_arena_sprintf(&ctx->arena, "%s@%s", s, pv);
        }
        const char *at = strchr(pspecs[i], '@');
        const char *pn = skl2_arena_strndup(&ctx->arena, pspecs[i], (size_t)(at - pspecs[i]));
        const char *v1 = skl2_resolve_version(&ctx->err, &ctx->unit->primitives, pn, at + 1, "primitive", NULL);
        const char *vl = skl2_resolve_version(&ctx->err, &ctx->unit->primitives, pn, "latest", "primitive", NULL);
        if (i == 0u) {
            ctx->bundle_prim_name = pn;
            ctx->bundle_prim_ver = v1;
        }
        if (strcmp(v1, vl) != 0) {
            all_latest = 0;
        }
    }
    skl2_map_free(&pinned);
    if (can_emit_fallback(ctx, all_latest)) {
        emit_fallback_header(ctx);
        return 1;
    }
    skl2_select_primitive_kernels(&ctx->arena, &ctx->err, ctx->unit, pspecs,
                                  ctx->prim_list.len, &ctx->avail, &ctx->only_set);
    return 0;
}

static void match_model_bundle(Skl2CliCtx *ctx) {
    for (size_t i = 0u; i < ctx->model_plan->models.len; ++i) {
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(
            &ctx->model_plan->models, ctx->model_plan->models.order[i]);
        if (i == 0u) {
            ctx->bundle_prim_name = rm->name;
            ctx->bundle_prim_ver = rm->version;
        }
        Skl2KvVal *bs = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, "bundle_select");
        if (bs != NULL && bs->kind == KV_LIST) {
            skl2_match_bundle_patterns(&ctx->avail, bs->items, bs->count, &ctx->only_set);
        }
    }
}

static void select_model_kernels(Skl2CliCtx *ctx) {
    if (ctx->emit_embedded_h != NULL || ctx->emit_bundle != NULL) {
        match_model_bundle(ctx);
    }
    if (ctx->only_set.len != 0u) {
        return;
    }
    for (size_t i = 0u; i < ctx->model_plan->models.len; ++i) {
        Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(
            &ctx->model_plan->models, ctx->model_plan->models.order[i]);
        for (size_t j = 0u; j < rm->compiled_kernels.len; ++j) {
            const char *kn = (const char *)rm->compiled_kernels.items[j];
            if (skl2_map_has(&ctx->avail, kn)) {
                skl2_map_set(&ctx->only_set, kn, (void *)1);
            }
        }
    }
}

static int32_t emit_dump_ir(Skl2CliCtx *ctx, Skl2LoweredProg *prog) {
    if (ctx->dump_ir_path == NULL) {
        return 0;
    }
    Skl2Buf irb;
    skl2_buf_init(&irb);
    skl2_dump_ir_json(prog, &irb);
    if (strcmp(ctx->dump_ir_path, "-") == 0) {
        fwrite(irb.data, 1u, irb.len, stdout);
    } else {
        write_if_changed(ctx->dump_ir_path, irb.data, irb.len);
    }
    skl2_buf_free(&irb);
    return !ctx->need_compile;
}

static void collect_manifest_inputs(Skl2CliCtx *ctx, Skl2Buf *combined, Skl2Buf *src_lbl) {
    for (size_t i = 0u; i < ctx->unit->files.len; ++i) {
        if (i > 0u) {
            skl2_buf_push_u8(combined, '\n');
        }
        size_t flen = 0u;
        char *fdata = skl2_read_file((const char *)ctx->unit->files.items[i], &flen);
        if (fdata != NULL) {
            skl2_buf_push(combined, fdata, flen);
            skl2_xfree(fdata);
        }
    }
    for (size_t i = 0u; i < ctx->inputs.len; ++i) {
        if (i > 0u) {
            skl2_buf_push_u8(src_lbl, ',');
        }
        skl2_buf_puts(src_lbl, (const char *)ctx->inputs.items[i]);
    }
}

static void emit_manifest_outputs(Skl2CliCtx *ctx, Skl2KernelImage **images, size_t img_count, const Skl2Buf *cubin) {
    Skl2Buf combined;
    Skl2Buf src_lbl;
    Skl2Buf manifest;
    skl2_buf_init(&combined);
    skl2_buf_init(&src_lbl);
    skl2_buf_init(&manifest);
    collect_manifest_inputs(ctx, &combined, &src_lbl);
    sklc_build_manifest(images, img_count, cubin->data, cubin->len,
                        (const char *)src_lbl.data, combined.data, combined.len, ctx->arch, &manifest);
    if (ctx->manifest_path != NULL) {
        write_if_changed(ctx->manifest_path, manifest.data, manifest.len);
    }
    if (ctx->emit_embedded_h != NULL) {
        Skl2Buf eh;
        skl2_buf_init(&eh);
        skl2_emit_embedded_c_header(&ctx->arena, &ctx->err, images, img_count, cubin->data, cubin->len,
                                    (const char *)manifest.data, manifest.len, ctx->prefix, ctx->arch, &eh);
        write_if_changed(ctx->emit_embedded_h, eh.data, eh.len);
        skl2_buf_free(&eh);
    }
    if (ctx->emit_bundle != NULL) {
        Skl2Buf bnd;
        skl2_buf_init(&bnd);
        sklc_emit_bundle(&ctx->err, images, img_count, cubin->data, cubin->len,
                         (const char *)manifest.data, manifest.len, ctx->arch,
                         ctx->bundle_prim_name, ctx->bundle_prim_ver, &bnd);
        write_if_changed(ctx->emit_bundle, bnd.data, bnd.len);
        skl2_buf_free(&bnd);
    }
    skl2_buf_free(&manifest);
    skl2_buf_free(&src_lbl);
    skl2_buf_free(&combined);
}

static const char *pick_deps_target(const Skl2CliCtx *ctx) {
    if (ctx->emit_embedded_h != NULL) {
        return ctx->emit_embedded_h;
    }
    if (ctx->emit_bundle != NULL) {
        return ctx->emit_bundle;
    }
    if (ctx->output != NULL) {
        return ctx->output;
    }
    if (ctx->emit_c_header != NULL) {
        return ctx->emit_c_header;
    }
    if (ctx->emit_policy_h != NULL) {
        return ctx->emit_policy_h;
    }
    return "skl2.out";
}

static void print_stats(const Skl2CliCtx *ctx, Skl2KernelImage **images, size_t img_count, const Skl2Buf *cubin) {
    char hex[SKL2_SHA256_HEX_LEN];
    skl2_sha256_hex(cubin->data, cubin->len, hex);
    hex[12] = '\0';
    printf("skl2c: %zu kernels compiled for %s (%zuB, sha256=%s)\n", img_count, ctx->arch, cubin->len, hex);
    for (size_t i = 0u; i < img_count; ++i) {
        printf("  %s: insns=%zu regs=%u block=%u smem=%u barriers=%u\n",
               images[i]->name, images[i]->insn_count, images[i]->registers,
               images[i]->max_threads, images[i]->smem_bytes, images[i]->barriers);
    }
}

static int32_t can_emit_empty_metal(const Skl2CliCtx *ctx) {
    if (strcmp(ctx->arch, "metal4.0") != 0) {
        return 0;
    }
    return ctx->only_list.len == 0u && ctx->model_plan == NULL && ctx->prim_list.len == 0u;
}

static void compile_and_emit(Skl2CliCtx *ctx, Skl2LoweredProg *prog) {
    if (prog->kernel_count == 0u && !can_emit_empty_metal(ctx)) {
        skl2_fail(&ctx->err, "E_EMPTY", "<cli>", 1, "no kernels selected to compile");
    }
    size_t img_count = 0u;
    Skl2Buf cubin;
    skl2_buf_init(&cubin);
    Skl2KernelImage **images = NULL;
    if (strcmp(ctx->arch, "metal4.0") == 0) {
        images = sklc_compile_metal_program(&ctx->arena, &ctx->err, prog, &cubin, &img_count);
    } else {
        images = sklc_compile_program(&ctx->arena, &ctx->err, prog, 1, &img_count);
        sklc_build_cubin(&ctx->err, images, img_count, ctx->arch, &cubin);
    }
    if (ctx->output != NULL) {
        write_if_changed(ctx->output, cubin.data, cubin.len);
    }
    if (ctx->emit_c_header != NULL) {
        Skl2Buf ch;
        skl2_buf_init(&ch);
        skl2_emit_c_header(&ctx->arena, &ctx->err, images, img_count, ctx->model_plan, ctx->arch, ctx->unit, &ch);
        write_if_changed(ctx->emit_c_header, ch.data, ch.len);
        skl2_buf_free(&ch);
    }
    if (ctx->manifest_path != NULL || ctx->emit_embedded_h != NULL || ctx->emit_bundle != NULL) {
        emit_manifest_outputs(ctx, images, img_count, &cubin);
    }
    if (ctx->emit_deps != NULL) {
        emit_deps_file(ctx->emit_deps, pick_deps_target(ctx), &ctx->unit->files);
    }
    if (ctx->stats_flag || ctx->check_flag) {
        print_stats(ctx, images, img_count, &cubin);
    }
    skl2_buf_free(&cubin);
}

static void compute_compile_flags(Skl2CliCtx *ctx) {
    int32_t out_flag = ctx->output != NULL || ctx->check_flag || ctx->emit_c_header != NULL;
    int32_t emb_flag = ctx->emit_embedded_h != NULL || ctx->emit_bundle != NULL;
    ctx->need_compile = out_flag || emb_flag;
    ctx->need_lower = ctx->need_compile || ctx->dump_ir_path != NULL;
}

static int32_t run_pipeline(Skl2CliCtx *ctx, const char *argv0) {
    if (ctx->audit_repo_dir != NULL) {
        run_audit_repo(ctx);
        return 0;
    }
    find_skl2_root(argv0, ctx->skl2_root, sizeof(ctx->skl2_root));
    compute_compile_flags(ctx);
    int32_t rc = resolve_inputs(ctx);
    if (rc != 0) {
        return rc;
    }
    rc = parse_renames(ctx);
    if (rc != 0) {
        return rc;
    }
    load_and_verify_unit(ctx);
    if (handle_lock_or_model(ctx) || handle_policy_header(ctx)) {
        return 0;
    }
    populate_avail_and_only(ctx);
    if (ctx->only_set.len == 0u && ctx->prim_list.len > 0u) {
        if (select_primitive_kernels(ctx)) {
            return 0;
        }
    } else if (ctx->only_set.len == 0u && ctx->model_plan != NULL && ctx->emit_c_header == NULL) {
        select_model_kernels(ctx);
    }
    Skl2Map *only_arg = ctx->only_set.len > 0u ? &ctx->only_set : NULL;
    int32_t strict_sel = ctx->only_set.len > 0u || ctx->dump_ir_path != NULL;
    Skl2LoweredProg *prog = skl2_lower_unit(&ctx->arena, &ctx->err, ctx->unit, only_arg, &ctx->renames, strict_sel);
    if (emit_dump_ir(ctx, prog)) {
        return 0;
    }
    compile_and_emit(ctx, prog);
    return 0;
}

int main(int argc, char **argv) {
    Skl2CliCtx ctx;
    cli_ctx_init(&ctx);
    int32_t rc = parse_cli_args(&ctx, (int32_t)argc, argv);
    if (rc == 0) {
        rc = validate_cli_opts(&ctx);
    }
    if (rc != 0) {
        cli_ctx_free(&ctx);
        return rc;
    }
    ctx.err.has_jmp = 1;
    if (setjmp(ctx.err.jmp) != 0) {
        fprintf(stderr, "%s:%d: error[%s]: %s\n", ctx.err.file, ctx.err.line, ctx.err.code, ctx.err.msg);
        cli_ctx_free(&ctx);
        return 1;
    }
    rc = run_pipeline(&ctx, argc > 0 ? argv[0] : NULL);
    cli_ctx_free(&ctx);
    return rc;
}
