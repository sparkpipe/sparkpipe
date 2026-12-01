#include "skl2_common.h"

#include <dirent.h>
#include <sys/stat.h>

static int str_cmp_cli(const void *a, const void *b)
{
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static void write_if_changed(const char *path, const void *data, size_t len)
{
    FILE *rf = fopen(path, "rb");
    if (rf != NULL)
    {
        if (fseek(rf, 0, SEEK_END) == 0)
        {
            long sz = ftell(rf);
            if (sz >= 0 && (size_t)sz == len && fseek(rf, 0, SEEK_SET) == 0)
            {
                if (len == 0u) { fclose(rf); return; }
                uint8_t *old = (uint8_t *)malloc(len);
                if (old != NULL)
                {
                    int same = fread(old, 1u, len, rf) == len && memcmp(old, data, len) == 0;
                    free(old);
                    if (same) { fclose(rf); return; }
                }
            }
        }
        fclose(rf);
    }
    FILE *wf = fopen(path, "wb");
    if (wf == NULL)
    {
        fprintf(stderr, "skl2c: cannot write '%s': %s\n", path, strerror(errno));
        exit(1);
    }
    if (len > 0u && fwrite(data, 1u, len, wf) != len)
    {
        fclose(wf);
        fprintf(stderr, "skl2c: short write to '%s'\n", path);
        exit(1);
    }
    fclose(wf);
}

static char *read_file_all(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n + 1u);
    if (buf == NULL) { fclose(f); return NULL; }
    if (n > 0u && fread(buf, 1u, n, f) != n) { free(buf); fclose(f); return NULL; }
    buf[n] = '\0';
    fclose(f);
    if (out_len != NULL) *out_len = n;
    return buf;
}

static int dir_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static void find_skl2_root(const char *argv0, char *out, size_t cap)
{
    if (dir_exists("skl2/models") && dir_exists("skl2/stdlib"))
    {
        char rp[SKL2_PATH_CAP];
        if (realpath("skl2", rp) != NULL) { snprintf(out, cap, "%s", rp); return; }
        snprintf(out, cap, "skl2");
        return;
    }
    char rp[SKL2_PATH_CAP];
    if (argv0 != NULL && realpath(argv0, rp) != NULL)
    {
        for (int up = 0; up < 4; ++up)
        {
            char *sl = strrchr(rp, '/');
            if (sl == NULL) break;
            *sl = '\0';
            char cand[SKL2_PATH_CAP + 32u];
            if (snprintf(cand, sizeof(cand), "%s/skl2/models", rp) < (int)sizeof(cand) && dir_exists(cand))
            {
                if (snprintf(out, cap, "%s/skl2", rp) < (int)cap) return;
                break;
            }
            if (snprintf(cand, sizeof(cand), "%s/models", rp) < (int)sizeof(cand) && dir_exists(cand))
            {
                if (snprintf(out, cap, "%s", rp) < (int)cap) return;
                break;
            }
        }
    }
    snprintf(out, cap, "skl2");
}

static void append_skl2_glob(Skl2Arena *a, const char *dir, Skl2Vec *out)
{
    DIR *dp = opendir(dir);
    if (dp == NULL) return;
    Skl2Vec tmp;
    skl2_vec_init(&tmp);
    struct dirent *de;
    while ((de = readdir(dp)) != NULL)
    {
        size_t n = strlen(de->d_name);
        if (n > 5u && strcmp(de->d_name + n - 5u, ".skl2") == 0)
            skl2_vec_push(&tmp, skl2_arena_sprintf(a, "%s/%s", dir, de->d_name));
    }
    closedir(dp);
    if (tmp.len > 1u) qsort(tmp.items, tmp.len, sizeof(void *), str_cmp_cli);
    for (size_t i = 0u; i < tmp.len; ++i) skl2_vec_push(out, tmp.items[i]);
    skl2_vec_free(&tmp);
}

static const char *normalize_arch(Skl2Arena *a, const char *arch)
{
    if (strncmp(arch, "sm_", sizeof("sm_") - 1u) == 0)
        return skl2_arena_sprintf(a, "sm%s", arch + (sizeof("sm_") - 1u));
    return arch;
}

static int is_valid_arch(const char *arch)
{
    return strcmp(arch, "sm121") == 0 || strcmp(arch, "sm121a") == 0 ||
           strcmp(arch, "sm120") == 0 || strcmp(arch, "sm120a") == 0;
}

static void emit_deps_file(const char *deps_path, const char *target, const Skl2Vec *files)
{
    Skl2Buf b;
    skl2_buf_init(&b);
    skl2_buf_printf(&b, "%s:", target);
    for (size_t i = 0u; i < files->len; ++i)
        skl2_buf_printf(&b, " %s", (const char *)files->items[i]);
    skl2_buf_push_u8(&b, '\n');
    write_if_changed(deps_path, b.data, b.len);
    skl2_buf_free(&b);
}

int main(int argc, char **argv)
{
    Skl2Arena arena;
    skl2_arena_init(&arena);
    Skl2Err err;
    memset(&err, 0, sizeof(err));

    int idx = 1;
    int is_lock = 0;
    if (idx < argc && strcmp(argv[idx], "lock") == 0)
    {
        is_lock = 1;
        idx++;
    }

    const char *output = NULL;
    const char *manifest_path = NULL;
    const char *arch = "sm121";
    const char *emit_model_manifest = NULL;
    const char *emit_deps = NULL;
    const char *emit_c_header = NULL;
    const char *emit_embedded_h = NULL;
    const char *emit_policy_h = NULL;
    const char *emit_bundle = NULL;
    const char *fallback_include = NULL;
    const char *prefix = "Skl2Embedded";
    const char *audit_repo_dir = NULL;
    const char *verify_lock_path = NULL;
    int check_flag = 0;
    int stats_flag = 0;

    Skl2Vec inputs, only_list, rename_list, model_list, prim_list;
    skl2_vec_init(&inputs);
    skl2_vec_init(&only_list);
    skl2_vec_init(&rename_list);
    skl2_vec_init(&model_list);
    skl2_vec_init(&prim_list);

    while (idx < argc)
    {
        const char *arg = argv[idx++];
        if ((strcmp(arg, "-o") == 0 || strcmp(arg, "--output") == 0) && idx < argc) output = argv[idx++];
        else if (strcmp(arg, "--manifest") == 0 && idx < argc) manifest_path = argv[idx++];
        else if (strcmp(arg, "--arch") == 0 && idx < argc) arch = argv[idx++];
        else if (strcmp(arg, "--only") == 0 && idx < argc) skl2_vec_push(&only_list, argv[idx++]);
        else if (strcmp(arg, "--rename") == 0 && idx < argc) skl2_vec_push(&rename_list, argv[idx++]);
        else if (strcmp(arg, "--model") == 0 && idx < argc) skl2_vec_push(&model_list, argv[idx++]);
        else if (strcmp(arg, "--primitive") == 0 && idx < argc) skl2_vec_push(&prim_list, argv[idx++]);
        else if (strcmp(arg, "--emit-model-manifest") == 0 && idx < argc) emit_model_manifest = argv[idx++];
        else if (strcmp(arg, "--emit-deps") == 0 && idx < argc) emit_deps = argv[idx++];
        else if (strcmp(arg, "--emit-c-header") == 0 && idx < argc) emit_c_header = argv[idx++];
        else if ((strcmp(arg, "--emit-embedded-h") == 0 || strcmp(arg, "--emit-header") == 0) && idx < argc) emit_embedded_h = argv[idx++];
        else if (strcmp(arg, "--emit-policy-h") == 0 && idx < argc) emit_policy_h = argv[idx++];
        else if (strcmp(arg, "--emit-bundle") == 0 && idx < argc) emit_bundle = argv[idx++];
        else if (strcmp(arg, "--fallback-include") == 0 && idx < argc) fallback_include = argv[idx++];
        else if (strcmp(arg, "--prefix") == 0 && idx < argc) prefix = argv[idx++];
        else if (strcmp(arg, "--audit-repo") == 0 && idx < argc) audit_repo_dir = argv[idx++];
        else if (strcmp(arg, "--verify-lock") == 0 && idx < argc) verify_lock_path = argv[idx++];
        else if (strcmp(arg, "--check") == 0) check_flag = 1;
        else if (strcmp(arg, "--stats") == 0) stats_flag = 1;
        else if (arg[0] == '-')
        {
            fprintf(stderr, "skl2c: unknown or incomplete option: %s\n", arg);
            return 2;
        }
        else skl2_vec_push(&inputs, (void *)arg);
    }

    arch = normalize_arch(&arena, arch);
    if (!is_valid_arch(arch))
    {
        fprintf(stderr, "skl2c: invalid --arch: %s\n", arch);
        return 2;
    }

    err.has_jmp = 1;
    if (setjmp(err.jmp) != 0)
    {
        fprintf(stderr, "%s:%d: error[%s]: %s\n", err.file, err.line, err.code, err.msg);
        skl2_arena_free(&arena);
        return 1;
    }

    if (audit_repo_dir != NULL)
    {
        Skl2Buf out_json;
        skl2_buf_init(&out_json);
        skl2_audit_repo(&arena, &err, audit_repo_dir, &out_json);
        fwrite(out_json.data, 1u, out_json.len, stdout);
        skl2_buf_free(&out_json);
        skl2_arena_free(&arena);
        return 0;
    }

    char skl2_root[SKL2_PATH_CAP];
    find_skl2_root(argc > 0 ? argv[0] : NULL, skl2_root, sizeof(skl2_root));
    int need_compile = output != NULL || check_flag || emit_c_header != NULL || emit_embedded_h != NULL || emit_bundle != NULL;

    if (inputs.len == 0u)
    {
        if (model_list.len > 0u)
        {
            skl2_vec_push(&inputs, skl2_arena_sprintf(&arena, "%s/models/families.skl2", skl2_root));
            if (need_compile)
                append_skl2_glob(&arena, skl2_arena_sprintf(&arena, "%s/kernels", skl2_root), &inputs);
        }
        else if (prim_list.len > 0u)
        {
            append_skl2_glob(&arena, skl2_arena_sprintf(&arena, "%s/stdlib", skl2_root), &inputs);
            if (need_compile)
                append_skl2_glob(&arena, skl2_arena_sprintf(&arena, "%s/kernels", skl2_root), &inputs);
        }
        else
        {
            fprintf(stderr, "skl2c: error: the following arguments are required: inputs\n");
            return 2;
        }
    }

    Skl2Map renames;
    skl2_map_init(&renames);
    for (size_t i = 0u; i < rename_list.len; ++i)
    {
        const char *spec = (const char *)rename_list.items[i];
        const char *eq = strchr(spec, '=');
        if (eq == NULL || eq == spec || eq[1] == '\0')
        {
            fprintf(stderr, "invalid --rename spec (expected SRC=DST): '%s'\n", spec);
            return 1;
        }
        char *src = skl2_arena_strndup(&arena, spec, (size_t)(eq - spec));
        skl2_map_set(&renames, src, (void *)(eq + 1));
    }

    const char *roots[1] = { skl2_root };
    const char **in_paths = (const char **)skl2_arena_alloc(&arena, inputs.len * sizeof(const char *));
    for (size_t i = 0u; i < inputs.len; ++i) in_paths[i] = (const char *)inputs.items[i];
    Skl2Unit *unit = skl2_load_unit(&arena, &err, in_paths, inputs.len, roots, 1u);

    if (verify_lock_path != NULL)
    {
        char *ltxt = read_file_all(verify_lock_path, NULL);
        if (ltxt == NULL)
            skl2_fail(&err, "E_IO", verify_lock_path, 1, "cannot read lockfile");
        skl2_verify_lockfile(&arena, &err, unit, ltxt);
        free(ltxt);
    }

    Skl2ModelPlan *model_plan = NULL;
    int has_all_model = 0;
    for (size_t i = 0u; i < model_list.len; ++i)
        if (strcmp((const char *)model_list.items[i], "all") == 0) has_all_model = 1;
    const char **mfilter = (model_list.len > 0u && !has_all_model) ? (const char **)model_list.items : NULL;
    size_t mfilter_n = (model_list.len > 0u && !has_all_model) ? model_list.len : 0u;

    if (is_lock || model_list.len > 0u || emit_model_manifest != NULL)
    {
        Skl2Buf jout;
        skl2_buf_init(&jout);
        if (is_lock)
        {
            skl2_build_lockfile_json(&arena, &err, unit, mfilter, mfilter_n, &jout);
        }
        else
        {
            model_plan = skl2_resolve_models(&arena, &err, unit, mfilter, mfilter_n);
            skl2_emit_model_plan_json(&arena, model_plan, &jout);
        }
        const char *dst_p = is_lock ? output : emit_model_manifest;
        if (dst_p != NULL) write_if_changed(dst_p, jout.data, jout.len);
        else if (!need_compile && emit_policy_h == NULL) fwrite(jout.data, 1u, jout.len, stdout);
        skl2_buf_free(&jout);
        if (is_lock || (!need_compile && emit_policy_h == NULL))
        {
            skl2_arena_free(&arena);
            return 0;
        }
    }

    if (emit_policy_h != NULL)
    {
        const char *p_name = NULL, *p_ver = "latest";
        if (prim_list.len == 1u)
        {
            const char *s = (const char *)prim_list.items[0];
            const char *at = strchr(s, '@');
            p_name = at != NULL ? skl2_arena_strndup(&arena, s, (size_t)(at - s)) : s;
            p_ver = at != NULL ? at + 1 : "latest";
        }
        Skl2Buf pout;
        skl2_buf_init(&pout);
        skl2_emit_policy_header(&arena, &err, unit, p_name, p_ver, model_plan, fallback_include, &pout);
        write_if_changed(emit_policy_h, pout.data, pout.len);
        skl2_buf_free(&pout);
        if (emit_deps != NULL && !need_compile)
            emit_deps_file(emit_deps, emit_policy_h, &unit->files);
        if (!need_compile)
        {
            skl2_arena_free(&arena);
            return 0;
        }
    }

    Skl2Map only_set, avail;
    skl2_map_init(&only_set);
    skl2_map_init(&avail);
    for (size_t i = 0u; i < only_list.len; ++i) skl2_map_set(&only_set, (const char *)only_list.items[i], (void *)1);
    for (size_t i = 0u; i < unit->kernels.len; ++i)
        skl2_map_set(&avail, ((Skl2KernelDef *)unit->kernels.items[i])->name, (void *)1);
    for (size_t i = 0u; i < unit->instantiations.len; ++i)
        skl2_map_set(&avail, ((Skl2InstDef *)unit->instantiations.items[i])->name, (void *)1);

    const char *bundle_prim_name = "";
    const char *bundle_prim_ver = "";

    if (only_set.len == 0u && prim_list.len > 0u)
    {
        Skl2Map pinned;
        skl2_map_init(&pinned);
        if (model_plan != NULL && model_plan->models.len == 1u)
        {
            Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&model_plan->models, model_plan->models.order[0]);
            for (size_t i = 0u; i < rm->resolved_primitives.len; ++i)
            {
                const char *pn = rm->resolved_primitives.order[i];
                const char *pv = (const char *)skl2_map_get(&rm->resolved_primitives, pn);
                const char *col = strchr(pv, ':');
                skl2_map_set(&pinned, pn, col != NULL ? skl2_arena_strndup(&arena, pv, (size_t)(col - pv)) : (void *)pv);
            }
        }
        const char **pspecs = (const char **)skl2_arena_alloc(&arena, prim_list.len * sizeof(const char *));
        int all_latest = 1;
        for (size_t i = 0u; i < prim_list.len; ++i)
        {
            const char *s = (const char *)prim_list.items[i];
            if (strchr(s, '@') != NULL) pspecs[i] = s;
            else
            {
                const char *pv = skl2_map_has(&pinned, s) ? (const char *)skl2_map_get(&pinned, s) : "latest";
                pspecs[i] = skl2_arena_sprintf(&arena, "%s@%s", s, pv);
            }
            const char *at = strchr(pspecs[i], '@');
            const char *pn = skl2_arena_strndup(&arena, pspecs[i], (size_t)(at - pspecs[i]));
            const char *pv = at + 1;
            const char *v1 = skl2_resolve_version(&err, &unit->primitives, pn, pv, "primitive", NULL);
            const char *vl = skl2_resolve_version(&err, &unit->primitives, pn, "latest", "primitive", NULL);
            if (i == 0u) { bundle_prim_name = pn; bundle_prim_ver = v1; }
            if (strcmp(v1, vl) != 0) all_latest = 0;
        }
        skl2_map_free(&pinned);
        if (emit_embedded_h != NULL && fallback_include != NULL && all_latest)
        {
            Skl2Buf fb; skl2_buf_init(&fb);
            skl2_buf_printf(&fb, "#include \"%s\"\n", fallback_include);
            write_if_changed(emit_embedded_h, fb.data, fb.len);
            skl2_buf_free(&fb);
            if (emit_deps != NULL) emit_deps_file(emit_deps, emit_embedded_h, &unit->files);
            skl2_arena_free(&arena);
            return 0;
        }
        skl2_select_primitive_kernels(&arena, &err, unit, pspecs, prim_list.len, &avail, &only_set);
    }
    else if (only_set.len == 0u && model_plan != NULL && emit_c_header == NULL)
    {
        if (emit_embedded_h != NULL || emit_bundle != NULL || output != NULL || check_flag)
        {
            for (size_t i = 0u; i < model_plan->models.len; ++i)
            {
                Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&model_plan->models, model_plan->models.order[i]);
                if (i == 0u) { bundle_prim_name = rm->name; bundle_prim_ver = rm->version; }
                Skl2KvVal *bs = (Skl2KvVal *)skl2_map_get(&rm->spec->fields, "bundle_select");
                if (bs != NULL && bs->kind == KV_LIST)
                    skl2_match_bundle_patterns(&avail, bs->items, bs->count, &only_set);
            }
        }
        if (only_set.len == 0u)
        {
            for (size_t i = 0u; i < model_plan->models.len; ++i)
            {
                Skl2ResolvedModel *rm = (Skl2ResolvedModel *)skl2_map_get(&model_plan->models, model_plan->models.order[i]);
                for (size_t j = 0u; j < rm->compiled_kernels.len; ++j)
                {
                    const char *kn = (const char *)rm->compiled_kernels.items[j];
                    if (skl2_map_has(&avail, kn)) skl2_map_set(&only_set, kn, (void *)1);
                }
            }
        }
    }

    Skl2LoweredProg *prog = skl2_lower_unit(&arena, &err, unit, only_set.len > 0u ? &only_set : NULL, &renames, only_set.len > 0u);
    if (prog->kernel_count == 0u)
        skl2_fail(&err, "E_EMPTY", "<cli>", 1, "no kernels selected to compile");

    size_t img_count = 0u;
    Skl2KernelImage **images = sklc_compile_program(&arena, &err, prog, 1, &img_count);
    Skl2Buf cubin;
    skl2_buf_init(&cubin);
    sklc_build_cubin(&err, images, img_count, arch, &cubin);

    if (output != NULL) write_if_changed(output, cubin.data, cubin.len);
    if (emit_c_header != NULL)
    {
        Skl2Buf ch; skl2_buf_init(&ch);
        skl2_emit_c_header(&arena, &err, images, img_count, model_plan, arch, unit, &ch);
        write_if_changed(emit_c_header, ch.data, ch.len);
        skl2_buf_free(&ch);
    }
    if (manifest_path != NULL || emit_embedded_h != NULL || emit_bundle != NULL)
    {
        Skl2Buf combined; skl2_buf_init(&combined);
        for (size_t i = 0u; i < unit->files.len; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(&combined, '\n');
            size_t flen = 0u;
            char *fdata = read_file_all((const char *)unit->files.items[i], &flen);
            if (fdata != NULL) { skl2_buf_push(&combined, fdata, flen); free(fdata); }
        }
        Skl2Buf src_lbl; skl2_buf_init(&src_lbl);
        for (size_t i = 0u; i < inputs.len; ++i)
        {
            if (i > 0u) skl2_buf_push_u8(&src_lbl, ',');
            skl2_buf_puts(&src_lbl, (const char *)inputs.items[i]);
        }
        Skl2Buf manifest; skl2_buf_init(&manifest);
        sklc_build_manifest(images, img_count, cubin.data, cubin.len, (const char *)src_lbl.data,
                            combined.data, combined.len, arch, &manifest);
        if (manifest_path != NULL) write_if_changed(manifest_path, manifest.data, manifest.len);
        if (emit_embedded_h != NULL)
        {
            Skl2Buf eh; skl2_buf_init(&eh);
            skl2_emit_embedded_c_header(images, img_count, cubin.data, cubin.len, (const char *)manifest.data, manifest.len, prefix, &eh);
            write_if_changed(emit_embedded_h, eh.data, eh.len);
            skl2_buf_free(&eh);
        }
        if (emit_bundle != NULL)
        {
            Skl2Buf bnd; skl2_buf_init(&bnd);
            sklc_emit_bundle(&err, images, img_count, cubin.data, cubin.len, (const char *)manifest.data, manifest.len,
                             arch, bundle_prim_name, bundle_prim_ver, &bnd);
            write_if_changed(emit_bundle, bnd.data, bnd.len);
            skl2_buf_free(&bnd);
        }
        skl2_buf_free(&manifest);
        skl2_buf_free(&src_lbl);
        skl2_buf_free(&combined);
    }
    if (emit_deps != NULL)
    {
        const char *target = emit_embedded_h != NULL ? emit_embedded_h
                           : (emit_bundle != NULL ? emit_bundle
                           : (output != NULL ? output
                           : (emit_c_header != NULL ? emit_c_header
                           : (emit_policy_h != NULL ? emit_policy_h : "skl2.out"))));
        emit_deps_file(emit_deps, target, &unit->files);
    }
    if (stats_flag || check_flag)
    {
        char hex[SKL2_SHA256_HEX_LEN];
        skl2_sha256_hex(cubin.data, cubin.len, hex);
        hex[12] = '\0';
        printf("skl2c: %zu kernels compiled for %s (%zuB, sha256=%s)\n", img_count, arch, cubin.len, hex);
        for (size_t i = 0u; i < img_count; ++i)
        {
            printf("  %s: insns=%zu regs=%u block=%u smem=%u barriers=%u\n",
                   images[i]->name, images[i]->insn_count, images[i]->registers,
                   images[i]->max_threads, images[i]->smem_bytes, images[i]->barriers);
        }
    }

    skl2_buf_free(&cubin);
    skl2_map_free(&only_set);
    skl2_map_free(&avail);
    skl2_map_free(&renames);
    skl2_vec_free(&inputs);
    skl2_vec_free(&only_list);
    skl2_vec_free(&rename_list);
    skl2_vec_free(&model_list);
    skl2_vec_free(&prim_list);
    skl2_arena_free(&arena);
    return 0;
}
