#ifndef SPARKPIPE_RELEASE_MANAGER_AGENT_H
#define SPARKPIPE_RELEASE_MANAGER_AGENT_H

#include "sparkpipe_release_manager_http.h"

#include <signal.h>
#include <sys/wait.h>
#include <time.h>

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
    char active_manifest_sha256[SPARK_SHA256_HEX_BYTES];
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

static uint64_t rm_monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0u;
    }
    return ((uint64_t)ts.tv_sec * 1000ull) + ((uint64_t)ts.tv_nsec / 1000000ull);
}

static void rm_sleep_ms(uint32_t ms) {
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000u);
    req.tv_nsec = (time_t)(ms % 1000u) * (time_t)1000000;
    while (nanosleep(&req, &req) != 0 && errno == EINTR) {
    }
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
        char dst[SPARK_RELEASE_MAX_PATH_BYTES];
        int32_t wr = snprintf(dst, sizeof(dst), "%s/%s", staging_dir, manifest->files[idx].path);
        if (wr < 0 || (size_t)wr >= sizeof(dst)) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        st = rm_ensure_private_subpath(staging_dir, dst);
        if (st == SPARK_STATUS_OK) {
            st = rm_http_get_to_file(&base, manifest->files[idx].path, dst);
        }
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
            status = rm_http_get_to_file(&base, "sparkpipe.json", mpath);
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

static SparkStatus rm_read_small_stack(const char *path, char *buf, size_t cap, size_t *len_out) {
    struct stat st;
    int32_t fd;
    size_t used = 0u;
    if (path == 0 || buf == 0 || cap < 2u || len_out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    if (st.st_size < 0 || (size_t)st.st_size >= cap) {
        close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    while (used < (size_t)st.st_size) {
        ssize_t rd = read(fd, buf + used, (size_t)st.st_size - used);
        if (rd < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            return SPARK_STATUS_IO_ERROR;
        }
        if (rd == 0) {
            break;
        }
        used += (size_t)rd;
    }
    close(fd);
    buf[used] = '\0';
    *len_out = used;
    return SPARK_STATUS_OK;
}

static SparkStatus rm_read_pid_file(const char *pid_file, pid_t *pid_out) {
    char buf[64];
    size_t len = 0u;
    const char *p;
    uint64_t val = 0u;
    uint32_t digits = 0u;
    SparkStatus st;
    if (pid_file == 0 || pid_out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *pid_out = 0;
    st = rm_read_small_stack(pid_file, buf, sizeof(buf), &len);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    p = buf;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
        p++;
    }
    while (*p >= '0' && *p <= '9') {
        uint64_t d = (uint64_t)(*p - '0');
        if (val > ((uint64_t)INT32_MAX - d) / 10u) {
            return SPARK_STATUS_PARSE_ERROR;
        }
        val = val * 10u + d;
        digits++;
        p++;
    }
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
        p++;
    }
    if (digits == 0u || *p != '\0' || val == 0u) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    *pid_out = (pid_t)val;
    return SPARK_STATUS_OK;
}

static uint32_t rm_proc_alive(pid_t pid) {
    if (pid <= 0 || waitpid(pid, 0, WNOHANG) == pid) {
        return 0u;
    }
    if (kill(pid, 0) == 0) {
        return 1u;
    }
    return errno == EPERM ? 1u : 0u;
}

static SparkStatus rm_stop_role(const SparkReleaseResolvedRole *resolved, uint32_t grace_ms) {
    pid_t pid;
    uint64_t deadline;
    if (resolved == 0 || resolved->pid_file[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (rm_read_pid_file(resolved->pid_file, &pid) != SPARK_STATUS_OK) {
        return SPARK_STATUS_OK;
    }
    if (rm_proc_alive(pid) == 0u) {
        unlink(resolved->pid_file);
        return SPARK_STATUS_OK;
    }
    kill(pid, SIGTERM);
    deadline = rm_monotonic_ms() + grace_ms;
    while (rm_monotonic_ms() < deadline) {
        if (rm_proc_alive(pid) == 0u) {
            unlink(resolved->pid_file);
            return SPARK_STATUS_OK;
        }
        rm_sleep_ms(50u);
    }
    kill(pid, SIGKILL);
    while (waitpid(pid, 0, 0) < 0 && errno == EINTR) {
    }
    unlink(resolved->pid_file);
    return SPARK_STATUS_OK;
}

static uint32_t rm_role_state_path(const SparkReleaseManagerAgentConfig *cfg, const SparkReleaseRole *role,
    char *path, uint32_t cap) {
    int32_t wr;
    if (cfg == 0 || role == 0 || path == 0) {
        return 0u;
    }
    if (cap == 0u || cfg->state_directory == 0) {
        return 0u;
    }
    wr = snprintf(path, cap, "%s/run/%s.manifest.sha256", cfg->state_directory, role->name);
    return (wr > 0 && (uint32_t)wr < cap) ? 1u : 0u;
}

static void rm_load_role_state(SparkReleaseManagerAgentConfig *cfg, const SparkReleaseRole *role) {
    char path[SPARK_RELEASE_MAX_PATH_BYTES];
    char buf[128];
    size_t len = 0u;
    if (rm_role_state_path(cfg, role, path, sizeof(path)) == 0u ||
        rm_read_small_stack(path, buf, sizeof(buf), &len) != SPARK_STATUS_OK) {
        return;
    }
    if (len == SPARK_SHA256_HEX_BYTES && buf[SPARK_SHA256_HEX_BYTES - 1u] == '\n') {
        buf[SPARK_SHA256_HEX_BYTES - 1u] = '\0';
    }
    if (SparkSha256HexIsValid(buf)) {
        SparkCopyString(cfg->active_manifest_sha256, sizeof(cfg->active_manifest_sha256), buf);
        cfg->have_active_manifest = 1u;
    }
}

static SparkStatus rm_save_role_state(SparkReleaseManagerAgentConfig *cfg, const SparkReleaseRole *role,
    const char *sha) {
    char path[SPARK_RELEASE_MAX_PATH_BYTES];
    char text[SPARK_SHA256_HEX_BYTES + 1u];
    SparkStatus st;
    SparkCopyString(cfg->active_manifest_sha256, sizeof(cfg->active_manifest_sha256), sha);
    cfg->have_active_manifest = 1u;
    if (rm_role_state_path(cfg, role, path, sizeof(path)) == 0u) {
        return SPARK_STATUS_OK;
    }
    st = SparkReleaseEnsureParentDirectory(path);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    snprintf(text, sizeof(text), "%s\n", sha);
    return SparkWriteEntireFileAtomically(path, text, strlen(text));
}

static int32_t rm_move_above_stdio(int32_t fd) {
    if (fd >= 0 && fd <= STDERR_FILENO) {
        int32_t hi = (int32_t)fcntl(fd, F_DUPFD, STDERR_FILENO + 1);
        close(fd);
        return hi;
    }
    return fd;
}

static SparkStatus rm_open_role_fds(const SparkReleaseResolvedRole *resolved, int32_t *null_fd, int32_t *log_fd) {
    char log_path[SPARK_RELEASE_MAX_PATH_BYTES];
    int32_t wr = snprintf(log_path, sizeof(log_path), "%s.log", resolved->pid_file);
    if (wr < 0 || (size_t)wr >= sizeof(log_path)) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    *null_fd = rm_move_above_stdio((int32_t)open("/dev/null", O_RDONLY));
    if (*null_fd < 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    *log_fd = rm_move_above_stdio((int32_t)open(log_path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0644));
    if (*log_fd < 0) {
        close(*null_fd);
        *null_fd = -1;
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static void rm_child_exec_role(const SparkReleaseResolvedRole *resolved, int32_t null_fd, int32_t log_fd) {
    char *args[SPARK_RELEASE_MAX_ARGUMENTS + 2u];
    uint32_t idx;
    if (setsid() < 0 || dup2(null_fd, STDIN_FILENO) < 0 ||
        dup2(log_fd, STDOUT_FILENO) < 0 || dup2(log_fd, STDERR_FILENO) < 0) {
        _exit(126);
    }
    if (null_fd > STDERR_FILENO) {
        close(null_fd);
    }
    if (log_fd > STDERR_FILENO) {
        close(log_fd);
    }
    for (idx = 0u; idx < resolved->environment_count; ++idx) {
        char copy[SPARK_RELEASE_MAX_PATH_BYTES];
        char *eq;
        SparkCopyString(copy, sizeof(copy), resolved->environment[idx]);
        eq = strchr(copy, '=');
        if (eq != 0) {
            *eq = '\0';
            setenv(copy, eq + 1, 1);
        }
    }
    args[0] = (char *)resolved->command;
    for (idx = 0u; idx < resolved->argument_count; ++idx) {
        args[idx + 1u] = (char *)resolved->arguments[idx];
    }
    args[resolved->argument_count + 1u] = 0;
    execv(resolved->command, args);
    _exit(127);
}

static void rm_kill_orphan_child(pid_t pid) {
    kill(pid, SIGTERM);
    if (waitpid(pid, 0, WNOHANG) == pid) {
        return;
    }
    rm_sleep_ms(100u);
    if (waitpid(pid, 0, WNOHANG) == pid) {
        return;
    }
    kill(pid, SIGKILL);
    while (waitpid(pid, 0, 0) < 0 && errno == EINTR) {
    }
}

static SparkStatus rm_start_role(const SparkReleaseResolvedRole *resolved) {
    int32_t null_fd = -1;
    int32_t log_fd = -1;
    char pid_text[64];
    pid_t pid;
    SparkStatus st;
    if (resolved == 0 || resolved->command[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    st = SparkReleaseEnsureParentDirectory(resolved->pid_file);
    if (st == SPARK_STATUS_OK) {
        st = rm_open_role_fds(resolved, &null_fd, &log_fd);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    pid = fork();
    if (pid < 0) {
        close(null_fd);
        close(log_fd);
        return SPARK_STATUS_IO_ERROR;
    }
    if (pid == 0) {
        rm_child_exec_role(resolved, null_fd, log_fd);
    }
    close(null_fd);
    close(log_fd);
    snprintf(pid_text, sizeof(pid_text), "%" PRId64 "\n", (int64_t)pid);
    st = SparkWriteEntireFileAtomically(resolved->pid_file, pid_text, strlen(pid_text));
    if (st != SPARK_STATUS_OK) {
        rm_kill_orphan_child(pid);
    }
    return st;
}

static SparkStatus rm_sync_agent_files(const SparkReleaseManagerAgentConfig *cfg,
    const SparkReleaseManifest *manifest, const SparkReleaseNodeIdentity *id, SparkReleaseSyncResult *sync_out) {
    const char *src_dir = cfg->release_directory;
    char resolved_inst[SPARK_RELEASE_MAX_PATH_BYTES];
    const char *inst_dir = cfg->install_directory;
    SparkStatus st;
    if (cfg->release_url != 0) {
        st = rm_download_to_staging(cfg->release_url, manifest, cfg->staging_directory);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        src_dir = cfg->staging_directory;
    }
    if (inst_dir == 0) {
        st = SparkReleaseResolveInstallRoot(manifest, id, resolved_inst, sizeof(resolved_inst));
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        inst_dir = resolved_inst;
    }
    return SparkReleaseSyncFilesFromDirectory(manifest, src_dir, inst_dir, sync_out);
}

typedef struct RmLaunchPlan {
    const SparkReleaseManifest *manifest;
    const SparkReleaseRole *role;
    const SparkReleaseResolvedRole *resolved;
    const SparkReleaseSyncResult *sync_res;
    const char *sha;
    uint32_t alive;
} RmLaunchPlan;

static SparkStatus rm_finish_role_launch(SparkReleaseManagerAgentConfig *cfg, const RmLaunchPlan *plan) {
    char cmd_line[SPARK_RELEASE_MANAGER_COMMAND_LINE_BYTES];
    uint32_t restart_mask = SPARK_RELEASE_ROLE_FLAG_RESTART_ON_UPDATE |
        SPARK_RELEASE_ROLE_FLAG_REQUIRE_EXACT_GENERATION;
    SparkStatus st;
    if (plan->alive != 0u && (plan->role->flags & restart_mask) == 0u) {
        st = rm_save_role_state(cfg, plan->role, plan->sha);
        if (st == SPARK_STATUS_OK) {
            printf("sparkpipe_release_manager synced without restart role=%s"
                " generation=%" PRIu64 " files=%u changed=%u\n",
                plan->role->name, plan->manifest->generation,
                plan->sync_res->verified_file_count, plan->sync_res->changed_file_count);
        }
        return st;
    }
    if (plan->alive != 0u) {
        (void)rm_stop_role(plan->resolved, plan->manifest->stop_grace_ms);
    }
    if (SparkReleaseFormatResolvedCommandLine(plan->resolved, cmd_line, sizeof(cmd_line)) == SPARK_STATUS_OK) {
        printf("sparkpipe_release_manager starting role=%s generation=%" PRIu64 " command=%s\n",
            plan->role->name, plan->manifest->generation, cmd_line);
    }
    st = rm_start_role(plan->resolved);
    if (st == SPARK_STATUS_OK) {
        st = rm_save_role_state(cfg, plan->role, plan->sha);
    }
    if (st == SPARK_STATUS_OK) {
        printf("sparkpipe_release_manager synced files=%u changed=%u cuda_packs=%u pid_file=%s\n",
            plan->sync_res->verified_file_count, plan->sync_res->changed_file_count,
            plan->sync_res->cuda_pack_file_count, plan->resolved->pid_file);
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
    SparkReleaseNodeIdentity id;
    SparkReleaseResolvedRole resolved;
    const SparkReleaseRole *role = 0;
    SparkReleaseSyncResult sync_res;
    RmLaunchPlan plan;
    char mpath[SPARK_RELEASE_MAX_PATH_BYTES];
    char sha[SPARK_SHA256_HEX_BYTES];
    pid_t pid = 0;
    SparkStatus st = rm_manifest_path_for_cfg(cfg, mpath, sizeof(mpath));
    if (st == SPARK_STATUS_OK) {
        st = rm_load_manifest_verified(cfg, mpath, &manifest, sha);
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
    plan.alive = (rm_read_pid_file(resolved.pid_file, &pid) == SPARK_STATUS_OK && rm_proc_alive(pid) != 0u) ? 1u : 0u;
    if (cfg->have_active_manifest != 0u && strcmp(cfg->active_manifest_sha256, sha) == 0 && plan.alive != 0u) {
        return SPARK_STATUS_OK;
    }
    st = rm_sync_agent_files(cfg, &manifest, &id, &sync_res);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    plan.manifest = &manifest;
    plan.role = role;
    plan.resolved = &resolved;
    plan.sync_res = &sync_res;
    plan.sha = sha;
    return rm_finish_role_launch(cfg, &plan);
}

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
