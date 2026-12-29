#ifndef SPARKPIPE_RELEASE_MANAGER_PROC_H
#define SPARKPIPE_RELEASE_MANAGER_PROC_H

#include "sparkpipe_release_manager_http.h"

#include <signal.h>
#include <sys/wait.h>

typedef struct RmPidRecord {
    pid_t pid;
    uint64_t start_ticks;
    uid_t uid;
    uint32_t has_identity;
} RmPidRecord;

static uint32_t rm_ready_timeout_ms(uint32_t fallback_ms) {
    const char *env = getenv("SPARKPIPE_RELEASE_READY_TIMEOUT_MS");
    uint32_t ms = 0u;
    if (env != 0 && SparkNetParseU32(env, &ms) == 0 && ms >= 10u && ms <= 300000u) {
        return ms;
    }
    return fallback_ms != 0u ? fallback_ms : SPARK_RELEASE_DEFAULT_STOP_GRACE_MS;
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
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || (size_t)st.st_size >= cap) {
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

static SparkStatus rm_parse_u64_token(const char **cur_io, uint64_t max_val, uint64_t *val_out) {
    const char *cur = *cur_io;
    uint64_t val = 0u;
    uint32_t digits = 0u;
    while (*cur == ' ' || *cur == '\t') {
        cur++;
    }
    while (*cur >= '0' && *cur <= '9') {
        uint64_t digit = (uint64_t)(*cur - '0');
        if (val > (max_val - digit) / 10u) {
            return SPARK_STATUS_PARSE_ERROR;
        }
        val = val * 10u + digit;
        digits++;
        cur++;
    }
    if (digits == 0u) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    *cur_io = cur;
    *val_out = val;
    return SPARK_STATUS_OK;
}

static SparkStatus rm_read_proc_stat_buf(pid_t pid, char *buf, size_t cap, uid_t *uid_out) {
    char stat_path[64];
    struct stat st;
    int32_t fd;
    size_t used = 0u;
    if (pid <= 0 || snprintf(stat_path, sizeof(stat_path), "/proc/%" PRId64 "/stat", (int64_t)pid) <= 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    fd = open(stat_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return SPARK_STATUS_NOT_FOUND;
    }
    if (fstat(fd, &st) != 0) {
        close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    *uid_out = st.st_uid;
    while (used + 1u < cap) {
        ssize_t rd = read(fd, buf + used, cap - 1u - used);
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
    return used > 0u ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
}

static SparkStatus rm_query_proc_stat(pid_t pid, uint64_t *ticks_out, uid_t *uid_out, char *state_out) {
#if defined(__linux__)
    char buf[1024];
    const char *rparen;
    const char *cur;
    uint32_t field;
    SparkStatus st = rm_read_proc_stat_buf(pid, buf, sizeof(buf), uid_out);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    rparen = strrchr(buf, ')');
    if (rparen == 0 || rparen[1] != ' ' || rparen[2] == '\0') {
        return SPARK_STATUS_PARSE_ERROR;
    }
    cur = rparen + 2;
    *state_out = cur[0];
    for (field = 0u; field < 19u; ++field) {
        while (*cur != '\0' && *cur != ' ') {
            cur++;
        }
        while (*cur == ' ') {
            cur++;
        }
        if (*cur == '\0') {
            return SPARK_STATUS_PARSE_ERROR;
        }
    }
    if (rm_parse_u64_token(&cur, UINT64_MAX, ticks_out) != SPARK_STATUS_OK || *ticks_out == 0u) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    return SPARK_STATUS_OK;
#else
    if (pid <= 0 || kill(pid, 0) != 0) {
        return SPARK_STATUS_NOT_FOUND;
    }
    *uid_out = geteuid();
    *ticks_out = 1u;
    *state_out = 'S';
    return SPARK_STATUS_OK;
#endif
}

static const char *rm_skip_ws_all(const char *cur) {
    while (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n') {
        cur++;
    }
    return cur;
}

static SparkStatus rm_parse_pid_identity(const char *cur, RmPidRecord *rec_out) {
    uint64_t ticks_val = 0u;
    uint64_t uid_val = 0u;
    if (*cur != ' ' && *cur != '\t') {
        return SPARK_STATUS_PARSE_ERROR;
    }
    if (rm_parse_u64_token(&cur, UINT64_MAX, &ticks_val) != SPARK_STATUS_OK || ticks_val == 0u) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    if (*cur != ' ' && *cur != '\t') {
        return SPARK_STATUS_PARSE_ERROR;
    }
    if (rm_parse_u64_token(&cur, (uint64_t)UINT32_MAX, &uid_val) != SPARK_STATUS_OK) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    if (*rm_skip_ws_all(cur) != '\0') {
        return SPARK_STATUS_PARSE_ERROR;
    }
    rec_out->start_ticks = ticks_val;
    rec_out->uid = (uid_t)uid_val;
    rec_out->has_identity = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus rm_read_pid_record(const char *pid_file, RmPidRecord *rec_out) {
    char buf[128];
    size_t len = 0u;
    const char *cur;
    uint64_t pid_val = 0u;
    SparkStatus st;
    if (pid_file == 0 || rec_out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(rec_out, 0, sizeof(*rec_out));
    st = rm_read_small_stack(pid_file, buf, sizeof(buf), &len);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    cur = rm_skip_ws_all(buf);
    if (rm_parse_u64_token(&cur, (uint64_t)INT32_MAX, &pid_val) != SPARK_STATUS_OK || pid_val == 0u) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    rec_out->pid = (pid_t)pid_val;
    if (*rm_skip_ws_all(cur) == '\0') {
        return SPARK_STATUS_OK;
    }
    return rm_parse_pid_identity(cur, rec_out);
}

static SparkStatus rm_read_bound_pid_file(const char *pid_file, RmPidRecord *rec_out) {
    SparkStatus st = rm_read_pid_record(pid_file, rec_out);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return rec_out->has_identity != 0u ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
}

static inline SparkStatus rm_read_pid_file(const char *pid_file, pid_t *pid_out) {
    RmPidRecord rec;
    SparkStatus st;
    if (pid_file == 0 || pid_out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *pid_out = 0;
    st = rm_read_pid_record(pid_file, &rec);
    if (st == SPARK_STATUS_OK) {
        *pid_out = rec.pid;
    }
    return st;
}

static uint32_t rm_proc_record_alive(const RmPidRecord *rec) {
    uint64_t live_ticks = 0u;
    uid_t live_uid = 0u;
    char state = '\0';
    if (rec == 0 || rec->pid <= 0 || rec->has_identity == 0u) {
        return 0u;
    }
    if (rec->uid != geteuid() || waitpid(rec->pid, 0, WNOHANG) == rec->pid) {
        return 0u;
    }
    if (rm_query_proc_stat(rec->pid, &live_ticks, &live_uid, &state) != SPARK_STATUS_OK) {
        return 0u;
    }
    if (state == 'Z' || state == 'X' || state == 'x') {
        return 0u;
    }
    if (live_uid != rec->uid || live_ticks != rec->start_ticks) {
        return 0u;
    }
    return kill(rec->pid, 0) == 0 ? 1u : 0u;
}

static void rm_unlink_role_state_files(const SparkReleaseResolvedRole *resolved) {
    (void)unlink(resolved->pid_file);
    if (resolved->readiness_file[0] != '\0') {
        (void)unlink(resolved->readiness_file);
    }
}

static SparkStatus rm_stop_role(const SparkReleaseResolvedRole *resolved, uint32_t grace_ms) {
    RmPidRecord rec;
    uint64_t deadline;
    if (resolved == 0 || resolved->pid_file[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (rm_read_bound_pid_file(resolved->pid_file, &rec) != SPARK_STATUS_OK) {
        return SPARK_STATUS_OK;
    }
    if (rm_proc_record_alive(&rec) == 0u) {
        rm_unlink_role_state_files(resolved);
        return SPARK_STATUS_OK;
    }
    (void)kill(rec.pid, SIGTERM);
    deadline = rm_monotonic_ms() + grace_ms;
    while (rm_monotonic_ms() < deadline) {
        if (rm_proc_record_alive(&rec) == 0u) {
            rm_unlink_role_state_files(resolved);
            return SPARK_STATUS_OK;
        }
        rm_sleep_ms(20u);
    }
    if (rm_proc_record_alive(&rec) != 0u) {
        (void)kill(rec.pid, SIGKILL);
        while (waitpid(rec.pid, 0, 0) < 0 && errno == EINTR) {
        }
    }
    rm_unlink_role_state_files(resolved);
    return SPARK_STATUS_OK;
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

static SparkStatus rm_open_cloexec_pipe(int32_t pipe_fds[2]) {
    int32_t raw_fds[2];
    if (pipe(raw_fds) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    pipe_fds[0] = rm_move_above_stdio(raw_fds[0]);
    pipe_fds[1] = rm_move_above_stdio(raw_fds[1]);
    if (pipe_fds[0] < 0 || pipe_fds[1] < 0 ||
        fcntl(pipe_fds[0], F_SETFD, FD_CLOEXEC) != 0 || fcntl(pipe_fds[1], F_SETFD, FD_CLOEXEC) != 0) {
        if (pipe_fds[0] >= 0) {
            close(pipe_fds[0]);
        }
        if (pipe_fds[1] >= 0) {
            close(pipe_fds[1]);
        }
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static void rm_child_fail_pipe(int32_t err_fd, int32_t exit_code) {
    int32_t err_val = errno != 0 ? (int32_t)errno : EIO;
    ssize_t wr = write(err_fd, &err_val, sizeof(err_val));
    (void)wr;
    close(err_fd);
    _exit(exit_code);
}

static void rm_child_exec_role(const SparkReleaseResolvedRole *resolved,
    int32_t null_fd, int32_t log_fd, int32_t err_fd) {
    char *args[SPARK_RELEASE_MAX_ARGUMENTS + 2u];
    uint32_t idx;
    if (setsid() < 0 || dup2(null_fd, STDIN_FILENO) < 0 ||
        dup2(log_fd, STDOUT_FILENO) < 0 || dup2(log_fd, STDERR_FILENO) < 0) {
        rm_child_fail_pipe(err_fd, 126);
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
    rm_child_fail_pipe(err_fd, 127);
}

static void rm_kill_orphan_child(pid_t pid) {
    (void)kill(pid, SIGTERM);
    if (waitpid(pid, 0, WNOHANG) == pid) {
        return;
    }
    rm_sleep_ms(50u);
    if (waitpid(pid, 0, WNOHANG) == pid) {
        return;
    }
    (void)kill(pid, SIGKILL);
    while (waitpid(pid, 0, 0) < 0 && errno == EINTR) {
    }
}

static SparkStatus rm_wait_child_exec(pid_t pid, int32_t read_fd) {
    int32_t child_err = 0;
    ssize_t rd;
    do {
        rd = read(read_fd, &child_err, sizeof(child_err));
    } while (rd < 0 && errno == EINTR);
    close(read_fd);
    if (rd != 0) {
        while (waitpid(pid, 0, 0) < 0 && errno == EINTR) {
        }
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static uint32_t rm_ready_file_ok(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0 || S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) {
        return 0u;
    }
    return st.st_uid == geteuid() ? 1u : 0u;
}

static SparkStatus rm_wait_role_ready(const SparkReleaseResolvedRole *resolved,
    const RmPidRecord *rec, uint32_t timeout_ms) {
    uint64_t deadline;
    if (resolved->readiness_file[0] == '\0') {
        return SPARK_STATUS_OK;
    }
    deadline = rm_monotonic_ms() + rm_ready_timeout_ms(timeout_ms);
    for (;;) {
        uint32_t file_ok = rm_ready_file_ok(resolved->readiness_file);
        int32_t wst = 0;
        pid_t wrc = waitpid(rec->pid, &wst, WNOHANG);
        if (wrc == rec->pid) {
            if (file_ok != 0u && WIFEXITED(wst) && WEXITSTATUS(wst) == 0) {
                return SPARK_STATUS_OK;
            }
            (void)unlink(resolved->readiness_file);
            return SPARK_STATUS_IO_ERROR;
        }
        if (file_ok != 0u && rm_proc_record_alive(rec) != 0u) {
            return SPARK_STATUS_OK;
        }
        if (rm_monotonic_ms() >= deadline) {
            rm_kill_orphan_child(rec->pid);
            (void)unlink(resolved->readiness_file);
            return SPARK_STATUS_IO_ERROR;
        }
        rm_sleep_ms(10u);
    }
}

static SparkStatus rm_prep_role_files(const SparkReleaseResolvedRole *resolved) {
    SparkStatus st;
    if (resolved == 0 || resolved->command[0] == '\0' || resolved->pid_file[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    st = SparkReleaseEnsureParentDirectory(resolved->pid_file);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (resolved->readiness_file[0] != '\0') {
        st = SparkReleaseEnsureParentDirectory(resolved->readiness_file);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        if (unlink(resolved->readiness_file) != 0 && errno != ENOENT) {
            return SPARK_STATUS_IO_ERROR;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rm_open_launch_fds(const SparkReleaseResolvedRole *resolved,
    int32_t *null_fd, int32_t *log_fd, int32_t err_pipe[2]) {
    SparkStatus st = rm_prep_role_files(resolved);
    if (st == SPARK_STATUS_OK) {
        st = rm_open_role_fds(resolved, null_fd, log_fd);
    }
    if (st == SPARK_STATUS_OK) {
        st = rm_open_cloexec_pipe(err_pipe);
        if (st != SPARK_STATUS_OK) {
            close(*null_fd);
            close(*log_fd);
        }
    }
    return st;
}

static SparkStatus rm_write_bound_pid(const char *pid_file, const RmPidRecord *rec) {
    char pid_text[96];
    int32_t wr = snprintf(pid_text, sizeof(pid_text), "%" PRId64 " %" PRIu64 " %" PRIu32 "\n",
        (int64_t)rec->pid, rec->start_ticks, (uint32_t)rec->uid);
    if (wr <= 0 || (size_t)wr >= sizeof(pid_text)) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    return SparkWriteEntireFileAtomically(pid_file, pid_text, (size_t)wr);
}

static SparkStatus rm_start_role(const SparkReleaseResolvedRole *resolved, uint32_t ready_timeout_ms) {
    int32_t null_fd = -1;
    int32_t log_fd = -1;
    int32_t err_pipe[2] = {-1, -1};
    RmPidRecord rec;
    char pstate = '\0';
    pid_t pid;
    SparkStatus st = rm_open_launch_fds(resolved, &null_fd, &log_fd, err_pipe);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    pid = fork();
    if (pid < 0) {
        close(null_fd);
        close(log_fd);
        close(err_pipe[0]);
        close(err_pipe[1]);
        return SPARK_STATUS_IO_ERROR;
    }
    if (pid == 0) {
        close(err_pipe[0]);
        rm_child_exec_role(resolved, null_fd, log_fd, err_pipe[1]);
    }
    close(null_fd);
    close(log_fd);
    close(err_pipe[1]);
    if (rm_wait_child_exec(pid, err_pipe[0]) != SPARK_STATUS_OK) {
        return SPARK_STATUS_IO_ERROR;
    }
    memset(&rec, 0, sizeof(rec));
    rec.pid = pid;
    rec.has_identity = 1u;
    if (rm_query_proc_stat(pid, &rec.start_ticks, &rec.uid, &pstate) != SPARK_STATUS_OK || rec.uid != geteuid()) {
        rm_kill_orphan_child(pid);
        return SPARK_STATUS_IO_ERROR;
    }
    st = rm_wait_role_ready(resolved, &rec, ready_timeout_ms);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = rm_write_bound_pid(resolved->pid_file, &rec);
    if (st != SPARK_STATUS_OK) {
        rm_kill_orphan_child(pid);
    }
    return st;
}

#define SparkReleaseManagerOpenRoleDescriptors rm_open_role_fds
#define SparkReleaseManagerReadPidFile rm_read_pid_file
#define SparkReleaseManagerStopRole rm_stop_role

#endif
