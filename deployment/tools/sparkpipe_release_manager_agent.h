#ifndef SPARKPIPE_RELEASE_MANAGER_AGENT_H
#define SPARKPIPE_RELEASE_MANAGER_AGENT_H

#include "sparkpipe_release_manager_proc.h"

typedef struct SparkReleaseManagerAgentConfig {
    const char *release_directory;
    const char *release_url;
    const char *staging_directory;
    const char *install_directory;
    const char *state_directory;
    const char *role_name;
    const char *host;
    uint32_t rank;
    uint32_t rank_is_set;
    uint32_t once;
    uint32_t poll_interval_ms;
    uint32_t have_active_manifest;
    uint32_t have_active_spec;
    char active_manifest_sha256[SPARK_SHA256_HEX_BYTES];
    char active_role_spec_sha256[SPARK_SHA256_HEX_BYTES];
    char owned_staging_directory[SPARK_RELEASE_MAX_PATH_BYTES];
} SparkReleaseManagerAgentConfig;

static void SparkReleaseManagerPrintUsage(void) {
    static const char kScheme[] = "http" ":" "/" "/";
    fprintf(stderr,
        "usage:\n"
        "  sparkpipe_release_manager example --output PATH\n"
        "  sparkpipe_release_manager validate --manifest PATH\n"
        "  sparkpipe_release_manager plan --manifest PATH --host HOST --rank N [--role NAME]\n"
        "  sparkpipe_release_manager sync --manifest PATH --release-dir DIR [--install-dir DIR]\n"
        "  sparkpipe_release_manager agent (--release-dir DIR | --release-url %sHOST:PORT[/sparkpipe.json])"
        " --state-dir DIR --host HOST --rank N --role NAME [--install-dir DIR] [--once]\n"
        "  sparkpipe_release_manager serve --release-dir DIR [--bind ADDRESS] [--port PORT]\n",
        kScheme);
}

static SparkStatus rm_mkdir_private_step(const char *path) {
    if (mkdir(path, 0700) != 0 && errno != EEXIST) {
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rm_verify_private_dir(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0 || S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode)) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (st.st_uid != geteuid()) {
        return SPARK_STATUS_IO_ERROR;
    }
    if ((st.st_mode & 0077) != 0 && chmod(path, 0700) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (lstat(path, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return SPARK_STATUS_IO_ERROR;
    }
    return (st.st_uid == geteuid() && (st.st_mode & 0077) == 0)
        ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus rm_ensure_private_root(const char *root_dir) {
    struct stat st;
    if (root_dir == 0 || root_dir[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (lstat(root_dir, &st) != 0) {
        SparkStatus pst = SparkReleaseEnsureParentDirectory(root_dir);
        if (pst != SPARK_STATUS_OK) {
            return pst;
        }
        if (mkdir(root_dir, 0700) != 0 && errno != EEXIST) {
            return SPARK_STATUS_IO_ERROR;
        }
    }
    return rm_verify_private_dir(root_dir);
}

static SparkStatus rm_ensure_dir_node(const char *dir_path) {
    SparkStatus st = rm_mkdir_private_step(dir_path);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return rm_verify_private_dir(dir_path);
}

static SparkStatus rm_walk_private_dirs(char *buf, size_t start_off) {
    char *cur;
    for (cur = buf + start_off; *cur != '\0'; ++cur) {
        if (*cur == '/') {
            SparkStatus st;
            *cur = '\0';
            st = rm_ensure_dir_node(buf);
            *cur = '/';
            if (st != SPARK_STATUS_OK) {
                return st;
            }
        }
    }
    return rm_ensure_dir_node(buf);
}

static SparkStatus rm_ensure_private_subpath(const char *staging_root, const char *full_file_path) {
    char buf[SPARK_RELEASE_MAX_PATH_BYTES];
    size_t root_len = strlen(staging_root);
    char *slash;
    SparkStatus st = rm_ensure_private_root(staging_root);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (strlen(full_file_path) >= sizeof(buf) || strncmp(full_file_path, staging_root, root_len) != 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkCopyString(buf, sizeof(buf), full_file_path);
    slash = strrchr(buf, '/');
    if (slash == 0 || (size_t)(slash - buf) <= root_len) {
        return SPARK_STATUS_OK;
    }
    *slash = '\0';
    return rm_walk_private_dirs(buf, root_len + 1u);
}

static const char *rm_private_temp_parent(void) {
    const char *env = getenv("XDG_RUNTIME_DIR");
    struct stat st;
    if (env == 0 || env[0] != '/' || lstat(env, &st) != 0) {
        return "/var/tmp";
    }
    return (S_ISDIR(st.st_mode) && st.st_uid == geteuid()) ? env : "/var/tmp";
}

static SparkStatus rm_mkdtemp_staging(SparkReleaseManagerAgentConfig *cfg) {
    int32_t wr = snprintf(cfg->owned_staging_directory, sizeof(cfg->owned_staging_directory),
        "%s/sparkpipe_release_staging_XXXXXX", rm_private_temp_parent());
    if (wr < 0 || (size_t)wr >= sizeof(cfg->owned_staging_directory)) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (mkdtemp(cfg->owned_staging_directory) == 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    cfg->staging_directory = cfg->owned_staging_directory;
    return rm_verify_private_dir(cfg->staging_directory);
}

static SparkStatus rm_resolve_staging_dir(SparkReleaseManagerAgentConfig *cfg) {
    if (cfg->staging_directory == 0 && cfg->state_directory != 0) {
        int32_t wr = snprintf(cfg->owned_staging_directory, sizeof(cfg->owned_staging_directory),
            "%s/release_staging", cfg->state_directory);
        if (wr < 0 || (size_t)wr >= sizeof(cfg->owned_staging_directory)) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        cfg->staging_directory = cfg->owned_staging_directory;
    }
    if (cfg->staging_directory != 0) {
        return cfg->release_url != 0 ? rm_ensure_private_root(cfg->staging_directory) : SPARK_STATUS_OK;
    }
    return cfg->release_url != 0 ? rm_mkdtemp_staging(cfg) : SPARK_STATUS_OK;
}

static SparkStatus rm_download_one_file(const SparkReleaseManagerUrl *base,
    const SparkReleaseFile *file, const char *staging_dir) {
    char dst[SPARK_RELEASE_MAX_PATH_BYTES];
    uint32_t exact = (file->bytes != 0u || (file->flags & SPARK_RELEASE_FILE_FLAG_HAS_BYTES) != 0u) ? 1u : 0u;
    uint64_t cap = exact != 0u ? file->bytes : SPARK_RELEASE_MANAGER_MAX_UNSPEC_FILE_BYTES;
    int32_t wr = snprintf(dst, sizeof(dst), "%s/%s", staging_dir, file->path);
    SparkStatus st;
    if (wr < 0 || (size_t)wr >= sizeof(dst)) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    st = rm_ensure_private_subpath(staging_dir, dst);
    return st == SPARK_STATUS_OK ? rm_http_get_to_file(base, file->path, dst, cap, exact) : st;
}

static SparkStatus rm_download_to_staging(const char *rel_url, const SparkReleaseManifest *manifest,
    const char *staging_dir) {
    SparkReleaseManagerUrl base;
    uint32_t idx;
    SparkStatus st = rm_parse_url(rel_url, &base);
    if (st == SPARK_STATUS_OK) {
        st = rm_ensure_private_root(staging_dir);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    for (idx = 0u; idx < manifest->file_count; ++idx) {
        st = rm_download_one_file(&base, &manifest->files[idx], staging_dir);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rm_load_manifest_verified(const SparkReleaseManagerAgentConfig *cfg, const char *mpath,
    SparkReleaseManifest *manifest, char sha_out[SPARK_SHA256_HEX_BYTES]) {
    struct stat st;
    char sha_after[SPARK_SHA256_HEX_BYTES];
    SparkStatus status;
    if (cfg->release_url != 0) {
        SparkReleaseManagerUrl base;
        status = rm_parse_url(cfg->release_url, &base);
        if (status == SPARK_STATUS_OK) {
            status = rm_ensure_private_root(cfg->staging_directory);
        }
        if (status == SPARK_STATUS_OK) {
            status = rm_http_get_to_file(&base, "sparkpipe.json", mpath, SPARK_RELEASE_MANAGER_MAX_MANIFEST_BYTES, 0u);
        }
        if (status != SPARK_STATUS_OK) {
            return status;
        }
        if (lstat(mpath, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid()) {
            return SPARK_STATUS_IO_ERROR;
        }
    } else if (cfg->release_directory == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    status = SparkSha256File(mpath, sha_out);
    if (status == SPARK_STATUS_OK) {
        status = SparkReleaseManifestLoadFile(mpath, manifest);
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkSha256File(mpath, sha_after);
    }
    if (status == SPARK_STATUS_OK && strcmp(sha_out, sha_after) != 0) {
        return SPARK_STATUS_HASH_MISMATCH;
    }
    return status;
}

static void rm_hash_resolved_spec(const SparkReleaseResolvedRole *resolved,
    char hex_out[SPARK_SHA256_HEX_BYTES]) {
    SparkSha256Context ctx;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    uint8_t sep = 0u;
    uint32_t idx;
    SparkSha256Initialize(&ctx);
    SparkSha256Update(&ctx, resolved->command, strlen(resolved->command) + 1u);
    for (idx = 0u; idx < resolved->argument_count; ++idx) {
        SparkSha256Update(&ctx, resolved->arguments[idx], strlen(resolved->arguments[idx]) + 1u);
    }
    SparkSha256Update(&ctx, &sep, 1u);
    for (idx = 0u; idx < resolved->environment_count; ++idx) {
        SparkSha256Update(&ctx, resolved->environment[idx], strlen(resolved->environment[idx]) + 1u);
    }
    SparkSha256Finalize(&ctx, digest);
    SparkSha256FormatHex(digest, hex_out);
}

static uint32_t rm_role_meta_path(const SparkReleaseManagerAgentConfig *cfg, const SparkReleaseRole *role,
    const char *suffix, char *path, uint32_t cap) {
    int32_t wr;
    if (cfg == 0 || role == 0 || suffix == 0 || path == 0) {
        return 0u;
    }
    if (cap == 0u || cfg->state_directory == 0) {
        return 0u;
    }
    wr = snprintf(path, cap, "%s/run/%s.%s", cfg->state_directory, role->name, suffix);
    return (wr > 0 && (uint32_t)wr < cap) ? 1u : 0u;
}

static void rm_load_sha_slot(const char *path, char dst[SPARK_SHA256_HEX_BYTES], uint32_t *have_out) {
    char buf[128];
    size_t len = 0u;
    if (rm_read_small_stack(path, buf, sizeof(buf), &len) != SPARK_STATUS_OK) {
        return;
    }
    if (len == SPARK_SHA256_HEX_BYTES && buf[SPARK_SHA256_HEX_BYTES - 1u] == '\n') {
        buf[SPARK_SHA256_HEX_BYTES - 1u] = '\0';
    }
    if (SparkSha256HexIsValid(buf)) {
        SparkCopyString(dst, SPARK_SHA256_HEX_BYTES, buf);
        *have_out = 1u;
    }
}

static void rm_load_role_state(SparkReleaseManagerAgentConfig *cfg, const SparkReleaseRole *role) {
    char path[SPARK_RELEASE_MAX_PATH_BYTES];
    if (rm_role_meta_path(cfg, role, "manifest.sha256", path, sizeof(path)) != 0u) {
        rm_load_sha_slot(path, cfg->active_manifest_sha256, &cfg->have_active_manifest);
    }
    if (rm_role_meta_path(cfg, role, "spec.sha256", path, sizeof(path)) != 0u) {
        rm_load_sha_slot(path, cfg->active_role_spec_sha256, &cfg->have_active_spec);
    }
}

static SparkStatus rm_save_sha_slot(const char *path, const char *sha) {
    char text[SPARK_SHA256_HEX_BYTES + 1u];
    SparkStatus st = SparkReleaseEnsureParentDirectory(path);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    snprintf(text, sizeof(text), "%s\n", sha);
    return SparkWriteEntireFileAtomically(path, text, strlen(text));
}

static SparkStatus rm_save_role_state(SparkReleaseManagerAgentConfig *cfg, const SparkReleaseRole *role,
    const char *sha, const char *spec_sha) {
    char path[SPARK_RELEASE_MAX_PATH_BYTES];
    SparkStatus st = SPARK_STATUS_OK;
    SparkCopyString(cfg->active_manifest_sha256, sizeof(cfg->active_manifest_sha256), sha);
    cfg->have_active_manifest = 1u;
    SparkCopyString(cfg->active_role_spec_sha256, sizeof(cfg->active_role_spec_sha256), spec_sha);
    cfg->have_active_spec = 1u;
    if (rm_role_meta_path(cfg, role, "manifest.sha256", path, sizeof(path)) != 0u) {
        st = rm_save_sha_slot(path, sha);
    }
    if (st == SPARK_STATUS_OK && rm_role_meta_path(cfg, role, "spec.sha256", path, sizeof(path)) != 0u) {
        st = rm_save_sha_slot(path, spec_sha);
    }
    return st;
}

typedef struct RmStageWork {
    char inst_dir[SPARK_RELEASE_MAX_PATH_BYTES];
    char stage_dir[SPARK_RELEASE_MAX_PATH_BYTES];
    SparkReleaseSyncResult sync_res;
} RmStageWork;

static SparkStatus rm_stage_agent_files(const SparkReleaseManagerAgentConfig *cfg,
    const SparkReleaseManifest *manifest, const SparkReleaseNodeIdentity *id, RmStageWork *work) {
    const char *src_dir = cfg->release_directory;
    SparkStatus st;
    memset(work, 0, sizeof(*work));
    if (cfg->release_url != 0) {
        st = rm_download_to_staging(cfg->release_url, manifest, cfg->staging_directory);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        src_dir = cfg->staging_directory;
    }
    if (cfg->install_directory != 0) {
        st = SparkCopyString(work->inst_dir, sizeof(work->inst_dir), cfg->install_directory);
    } else {
        st = SparkReleaseResolveInstallRoot(manifest, id, work->inst_dir, sizeof(work->inst_dir));
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return SparkReleaseStageDirectory(manifest, src_dir, work->inst_dir, work->stage_dir, &work->sync_res);
}

typedef struct RmLaunchPlan {
    const SparkReleaseManifest *manifest;
    const SparkReleaseRole *role;
    const SparkReleaseResolvedRole *resolved;
    RmStageWork *work;
    const char *sha;
    const char *spec_sha;
    uint32_t alive;
} RmLaunchPlan;

static SparkStatus rm_activate_or_abort(RmStageWork *work) {
    SparkStatus st = SparkReleaseActivateStagedDirectory(work->stage_dir, work->inst_dir);
    if (st != SPARK_STATUS_OK) {
        (void)SparkReleaseAbortStagedDirectory(work->stage_dir);
    }
    return st;
}

static SparkStatus rm_finish_no_restart(SparkReleaseManagerAgentConfig *cfg, const RmLaunchPlan *plan) {
    SparkReleaseSyncResult *sync_res = &plan->work->sync_res;
    SparkStatus st = rm_activate_or_abort(plan->work);
    if (st == SPARK_STATUS_OK) {
        st = rm_save_role_state(cfg, plan->role, plan->sha, plan->spec_sha);
    }
    if (st == SPARK_STATUS_OK) {
        printf("sparkpipe_release_manager synced without restart role=%s"
            " generation=%" PRIu64 " files=%u changed=%u\n",
            plan->role->name, plan->manifest->generation,
            sync_res->verified_file_count, sync_res->changed_file_count);
    }
    return st;
}

static SparkStatus rm_finish_role_launch(SparkReleaseManagerAgentConfig *cfg, const RmLaunchPlan *plan) {
    char cmd_line[SPARK_RELEASE_MANAGER_COMMAND_LINE_BYTES];
    SparkReleaseSyncResult *sync_res = &plan->work->sync_res;
    SparkStatus st;
    if (cfg->have_active_manifest == 0u || strcmp(cfg->active_manifest_sha256, plan->sha) != 0) {
        sync_res->action_flags |= SPARK_RELEASE_ACTION_FLAG_MANIFEST_CHANGED;
    }
    if (cfg->have_active_spec != 0u && strcmp(cfg->active_role_spec_sha256, plan->spec_sha) != 0) {
        sync_res->action_flags |=
            (SPARK_RELEASE_ACTION_FLAG_ROLE_CHANGED | SPARK_RELEASE_ACTION_FLAG_RESTART_REQUIRED);
    }
    if (plan->alive != 0u && (sync_res->action_flags & SPARK_RELEASE_ACTION_FLAG_RESTART_REQUIRED) == 0u) {
        return rm_finish_no_restart(cfg, plan);
    }
    if (plan->alive != 0u) {
        st = rm_stop_role(plan->resolved, plan->manifest->stop_grace_ms);
        if (st != SPARK_STATUS_OK) {
            (void)SparkReleaseAbortStagedDirectory(plan->work->stage_dir);
            return st;
        }
    }
    st = rm_activate_or_abort(plan->work);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (SparkReleaseFormatResolvedCommandLine(plan->resolved, cmd_line, sizeof(cmd_line)) == SPARK_STATUS_OK) {
        printf("sparkpipe_release_manager starting role=%s generation=%" PRIu64 " command=%s\n",
            plan->role->name, plan->manifest->generation, cmd_line);
    }
    st = rm_start_role(plan->resolved, plan->manifest->stop_grace_ms);
    if (st == SPARK_STATUS_OK) {
        st = rm_save_role_state(cfg, plan->role, plan->sha, plan->spec_sha);
    }
    if (st == SPARK_STATUS_OK) {
        printf("sparkpipe_release_manager synced files=%u changed=%u cuda_packs=%u pid_file=%s\n",
            sync_res->verified_file_count, sync_res->changed_file_count,
            sync_res->cuda_pack_file_count, plan->resolved->pid_file);
    }
    return st;
}

static void rm_build_agent_identity(const SparkReleaseManagerAgentConfig *cfg,
    const SparkReleaseManifest *manifest, SparkReleaseNodeIdentity *id) {
    SparkReleaseNodeIdentityInitialize(id);
    SparkCopyString(id->host, sizeof(id->host), cfg->host == 0 ? "spark0" : cfg->host);
    id->rank = cfg->rank;
    id->rank_is_set = cfg->rank_is_set;
    id->rank_count = manifest->rank_count;
}

static SparkStatus rm_manifest_path_for_cfg(SparkReleaseManagerAgentConfig *cfg, char *mpath, size_t cap) {
    const char *mdir;
    int32_t wr;
    SparkStatus st = rm_resolve_staging_dir(cfg);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    mdir = cfg->release_url != 0 ? cfg->staging_directory : cfg->release_directory;
    if (mdir == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    wr = snprintf(mpath, cap, "%s/sparkpipe.json", mdir);
    return (wr < 0 || (size_t)wr >= cap) ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_OK;
}

static SparkStatus rm_run_agent_once(SparkReleaseManagerAgentConfig *cfg) {
    static SparkReleaseManifest manifest;
    static RmStageWork work;
    static SparkReleaseResolvedRole resolved;
    SparkReleaseNodeIdentity id;
    const SparkReleaseRole *role = 0;
    RmLaunchPlan plan;
    RmPidRecord pid_rec;
    char mpath[SPARK_RELEASE_MAX_PATH_BYTES];
    char sha[SPARK_SHA256_HEX_BYTES];
    char spec_sha[SPARK_SHA256_HEX_BYTES];
    SparkStatus st = rm_manifest_path_for_cfg(cfg, mpath, sizeof(mpath));
    if (st == SPARK_STATUS_OK) {
        st = rm_load_manifest_verified(cfg, mpath, &manifest, sha);
    }
    if (st == SPARK_STATUS_OK && cfg->install_directory != 0) {
        st = SparkCopyString(manifest.install_root, sizeof(manifest.install_root), cfg->install_directory);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    rm_build_agent_identity(cfg, &manifest, &id);
    st = SparkReleaseManifestFindRoleForNode(&manifest, &id, cfg->role_name, &role);
    if (st == SPARK_STATUS_OK) {
        st = SparkReleaseResolveRole(&manifest, &id, role, &resolved);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    rm_load_role_state(cfg, role);
    rm_hash_resolved_spec(&resolved, spec_sha);
    plan.alive = (rm_read_bound_pid_file(resolved.pid_file, &pid_rec) == SPARK_STATUS_OK &&
        rm_proc_record_alive(&pid_rec) != 0u) ? 1u : 0u;
    if (cfg->have_active_manifest != 0u && strcmp(cfg->active_manifest_sha256, sha) == 0 && plan.alive != 0u) {
        return SPARK_STATUS_OK;
    }
    st = rm_stage_agent_files(cfg, &manifest, &id, &work);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    plan.manifest = &manifest;
    plan.role = role;
    plan.resolved = &resolved;
    plan.work = &work;
    plan.sha = sha;
    plan.spec_sha = spec_sha;
    return rm_finish_role_launch(cfg, &plan);
}

#define SparkReleaseManagerRunAgentOnce rm_run_agent_once

static int32_t rm_apply_agent_kv(SparkReleaseManagerAgentConfig *cfg, const char *flag, const char *val) {
    if (strcmp(flag, "--release-dir") == 0) {
        cfg->release_directory = val;
        return 0;
    }
    if (strcmp(flag, "--release-url") == 0) {
        cfg->release_url = val;
        return 0;
    }
    if (strcmp(flag, "--staging-dir") == 0) {
        cfg->staging_directory = val;
        return 0;
    }
    if (strcmp(flag, "--install-dir") == 0) {
        cfg->install_directory = val;
        return 0;
    }
    if (strcmp(flag, "--state-dir") == 0) {
        cfg->state_directory = val;
        return 0;
    }
    if (strcmp(flag, "--role") == 0) {
        cfg->role_name = val;
        return 0;
    }
    if (strcmp(flag, "--host") == 0) {
        cfg->host = val;
        return 0;
    }
    if (strcmp(flag, "--rank") == 0) {
        if (SparkNetParseU32(val, &cfg->rank) != 0) {
            return 2;
        }
        cfg->rank_is_set = 1u;
        return 0;
    }
    if (strcmp(flag, "--poll-ms") == 0) {
        return SparkNetParseU32(val, &cfg->poll_interval_ms) == 0 ? 0 : 2;
    }
    return -1;
}

static int32_t rm_parse_agent_args(int32_t argc, char **argv, SparkReleaseManagerAgentConfig *cfg) {
    int32_t idx;
    bool has_src;
    memset(cfg, 0, sizeof(*cfg));
    cfg->poll_interval_ms = SPARK_RELEASE_MANAGER_AGENT_IDLE_SLEEP_MS;
    for (idx = 2; idx < argc; ++idx) {
        if (strcmp(argv[idx], "--once") == 0) {
            cfg->once = 1u;
            continue;
        }
        if (idx + 1 >= argc || rm_apply_agent_kv(cfg, argv[idx], argv[idx + 1]) != 0) {
            return -1;
        }
        idx += 1;
    }
    has_src = (cfg->release_directory != 0) != (cfg->release_url != 0);
    return (has_src && cfg->host != 0 && cfg->role_name != 0) ? 0 : -1;
}

static int32_t SparkReleaseManagerRunAgent(int32_t argc, char **argv) {
    static SparkReleaseManagerAgentConfig cfg;
    if (rm_parse_agent_args(argc, argv, &cfg) != 0) {
        SparkReleaseManagerPrintUsage();
        return 2;
    }
    for (;;) {
        SparkStatus st = rm_run_agent_once(&cfg);
        if (st != SPARK_STATUS_OK) {
            fprintf(stderr, "sparkpipe_release_manager agent status=%" PRId32 "\n", (int32_t)st);
            if (cfg.once != 0u) {
                return 1;
            }
        }
        if (cfg.once != 0u) {
            return st == SPARK_STATUS_OK ? 0 : 1;
        }
        rm_sleep_ms(cfg.poll_interval_ms);
    }
}

#endif
