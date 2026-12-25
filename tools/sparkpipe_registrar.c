#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define SPARK_REGISTRAR_MAX_MEMBERS 64
#define SPARK_REGISTRAR_MAX_CONNS 160
#define SPARK_REGISTRAR_MSG_MAX 256
#define SPARK_REGISTRAR_MAX_STALE 16
#define SPARK_REGISTRAR_WIRE "SPGA"
#define SPARK_REGISTRAR_GO_WIRE "SPGG"

typedef struct {
    int32_t fd;
    int32_t peer;
    int32_t is_client;
    int32_t sent_announce;
    size_t len;
    char buf[SPARK_REGISTRAR_MSG_MAX];
    int64_t deadline_ms;
} conn;

typedef struct {
    pid_t pid;
    int64_t term_deadline_ms;
    int32_t immune_logged;
    int32_t immune;
} stale_entry;

static struct {
    int32_t rank;
    int32_t member_count;
    char hosts[SPARK_REGISTRAR_MAX_MEMBERS][256];
    int32_t ports[SPARK_REGISTRAR_MAX_MEMBERS];
    uint64_t expected_mask;
    int32_t is_expected[SPARK_REGISTRAR_MAX_MEMBERS];
    int32_t leader_rank;
    int32_t port_base;
    int64_t timeout_ms;
    int64_t announce_ms;
    int64_t term_wait_ms;
    char deployment_cwd[4096];
    char daemon_name[256];
} cfg;

static struct {
    uint64_t my_view;
    pid_t my_stale_pid;
    int32_t my_stale_immune;
    uint64_t peer_view[SPARK_REGISTRAR_MAX_MEMBERS];
    int32_t peer_view_seen[SPARK_REGISTRAR_MAX_MEMBERS];
    pid_t peer_stale[SPARK_REGISTRAR_MAX_MEMBERS];
    int32_t peer_stale_immune[SPARK_REGISTRAR_MAX_MEMBERS];
    int32_t peer_stale_seen[SPARK_REGISTRAR_MAX_MEMBERS];
    uint64_t unexpected_seen;
    int32_t go_received;
    int32_t go_from;
    uint64_t go_sent;
    int32_t ready_logged;
    int32_t listen_fd;
    conn conns[SPARK_REGISTRAR_MAX_CONNS];
    stale_entry stale[SPARK_REGISTRAR_MAX_STALE];
    int32_t stale_count;
} st;

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int64_t g_log_t0 = -1;

static void log_prefix(void) {
    int64_t now = now_ms();
    if (g_log_t0 < 0) g_log_t0 = now;
    printf("[+%" PRId64 ".%03" PRId64 "] ", (now - g_log_t0) / 1000, (now - g_log_t0) % 1000);
}

static void log_line(const char *fmt, ...) {
    va_list ap;
    log_prefix();
    printf("registrar ");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    fflush(stdout);
}

static void die_usage(const char *message) {
    fprintf(stderr, "registrar fatal: %s\n", message);
    exit(2);
}

static void append_fmt(char *out, size_t out_size, size_t *used, const char *fmt, ...) {
    if (out_size == 0 || *used >= out_size) return;
    size_t rem = out_size - *used;
    va_list ap;
    va_start(ap, fmt);
    int32_t n = vsnprintf(out + *used, rem, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= rem) *used = out_size - 1;
    else *used += (size_t)n;
}

static void format_set(uint64_t mask, char *out, size_t out_size) {
    size_t used = 0;
    append_fmt(out, out_size, &used, "[");
    int32_t first = 1;
    for (int32_t r = 0; r < SPARK_REGISTRAR_MAX_MEMBERS; r++) {
        if (!(mask & ((uint64_t)1 << r))) continue;
        append_fmt(out, out_size, &used, "%s%" PRId32, first ? "" : ",", r);
        first = 0;
        if (used + 16 >= out_size) break;
    }
    append_fmt(out, out_size, &used, "]");
}

static int32_t parse_one_rank(const char **cursor, int32_t *out) {
    const char *p = *cursor;
    char *end = NULL;
    if (*p < '0' || *p > '9') return -1;
    errno = 0;
    int64_t value = strtoll(p, &end, 10);
    if (errno != 0 || end == p || value < 0 || value >= SPARK_REGISTRAR_MAX_MEMBERS) return -1;
    if (*end != '\0' && *end != ',') return -1;
    if (*end == ',' && end[1] == '\0') return -1;
    *out = (int32_t)value;
    *cursor = *end == ',' ? end + 1 : end;
    return 0;
}

static int32_t parse_rank_list(const char *csv, uint64_t *mask, int32_t *leader) {
    const char *p = csv;
    if (*p == '\0') return -1;
    while (*p) {
        int32_t value = -1;
        if (parse_one_rank(&p, &value) != 0) return -1;
        *mask |= (uint64_t)1 << value;
        if (*leader < 0 || value < *leader) *leader = value;
    }
    return 0;
}

static int64_t parse_i64_arg(const char *s, int64_t lo, int64_t hi) {
    char *end = NULL;
    if (s == NULL || s[0] < '0' || s[0] > '9') die_usage("numeric flag malformed");
    errno = 0;
    int64_t v = strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') die_usage("numeric flag out of range");
    if (v < lo || v > hi) die_usage("numeric flag out of range");
    return v;
}

typedef struct {
    const char *hosts_csv;
    const char *subset_csv;
    int32_t rank_set;
} ParsedFlags;

static int32_t parse_flag_pair(const char *flag, const char *val, ParsedFlags *out) {
    if (!strcmp(flag, "--rank")) {
        cfg.rank = (int32_t)parse_i64_arg(val, 0, SPARK_REGISTRAR_MAX_MEMBERS - 1);
        out->rank_set = 1;
    } else if (!strcmp(flag, "--hosts")) out->hosts_csv = val;
    else if (!strcmp(flag, "--port-base")) cfg.port_base = (int32_t)parse_i64_arg(val, 1, 65535);
    else if (!strcmp(flag, "--timeout-ms")) cfg.timeout_ms = parse_i64_arg(val, 1, INT64_MAX / 2);
    else if (!strcmp(flag, "--announce-ms")) cfg.announce_ms = parse_i64_arg(val, 1, INT64_MAX / 2);
    else if (!strcmp(flag, "--term-wait-ms")) cfg.term_wait_ms = parse_i64_arg(val, 0, INT64_MAX / 2);
    else if (!strcmp(flag, "--deployment-cwd")) snprintf(cfg.deployment_cwd, sizeof(cfg.deployment_cwd), "%s", val);
    else if (!strcmp(flag, "--daemon-name")) snprintf(cfg.daemon_name, sizeof(cfg.daemon_name), "%s", val);
    else if (!strcmp(flag, "--expect-subset")) out->subset_csv = val;
    else return 0;
    return 1;
}

static void parse_hosts_table(const char *hosts_csv) {
    char csv_copy[4096];
    snprintf(csv_copy, sizeof(csv_copy), "%s", hosts_csv);
    char *save = NULL;
    for (char *tok = strtok_r(csv_copy, ",", &save); tok != NULL; tok = strtok_r(NULL, ",", &save)) {
        if (cfg.member_count >= SPARK_REGISTRAR_MAX_MEMBERS) die_usage("too many hosts (max 64)");
        if (cfg.port_base + cfg.member_count > 65535) die_usage("--port-base + host count exceeds 65535");
        snprintf(cfg.hosts[cfg.member_count], sizeof(cfg.hosts[0]), "%s", tok);
        cfg.ports[cfg.member_count] = cfg.port_base + cfg.member_count;
        cfg.member_count++;
    }
    if (cfg.member_count == 0) die_usage("--hosts parsed to zero members");
    if (cfg.rank >= cfg.member_count) die_usage("--rank outside the launch table");
}

static void parse_expected_mask(const char *subset_csv) {
    cfg.expected_mask = 0;
    cfg.leader_rank = -1;
    if (subset_csv != NULL) {
        if (parse_rank_list(subset_csv, &cfg.expected_mask, &cfg.leader_rank) != 0)
            die_usage("--expect-subset malformed");
        if (!(cfg.expected_mask & ((uint64_t)1 << cfg.rank)))
            die_usage("--rank not in --expect-subset");
    } else {
        for (int32_t r = 0; r < cfg.member_count; r++) cfg.expected_mask |= (uint64_t)1 << r;
        cfg.leader_rank = 0;
    }
    for (int32_t r = 0; r < cfg.member_count; r++)
        cfg.is_expected[r] = (int32_t)((cfg.expected_mask >> r) & 1u);
}

static void parse_args(int32_t argc, char **argv) {
    ParsedFlags flags = {NULL, NULL, 0};
    cfg.port_base = 22480;
    cfg.timeout_ms = 120000;
    cfg.announce_ms = 250;
    cfg.term_wait_ms = 15000;
    snprintf(cfg.daemon_name, sizeof(cfg.daemon_name), "sparkpipe_model_residentd");
    for (int32_t i = 1; i < argc; i += 2) {
        if (i + 1 >= argc || !parse_flag_pair(argv[i], argv[i + 1], &flags)) die_usage(argv[i]);
    }
    if (!flags.rank_set) die_usage("--rank is required");
    if (flags.hosts_csv == NULL) die_usage("--hosts is required (the launch table)");
    parse_hosts_table(flags.hosts_csv);
    parse_expected_mask(flags.subset_csv);
}

static int32_t set_nonblocking(int32_t fd) {
    int32_t flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

static void open_listen(void) {
    st.listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (st.listen_fd < 0) {
        log_line("fatal socket errno=%d", errno);
        exit(2);
    }
    int32_t one = 1;
    setsockopt(st.listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons((uint16_t)cfg.ports[cfg.rank]);
    if (bind(st.listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        log_line("fatal bind port=%" PRId32 " errno=%d", cfg.ports[cfg.rank], errno);
        exit(2);
    }
    if (listen(st.listen_fd, 64) != 0) {
        perror("listen");
        exit(2);
    }
    set_nonblocking(st.listen_fd);
}

static conn *conn_slot(void) {
    for (int32_t i = 0; i < SPARK_REGISTRAR_MAX_CONNS; i++)
        if (st.conns[i].fd < 0) return &st.conns[i];
    return NULL;
}

static void conn_close(conn *c) {
    if (c->fd >= 0) close(c->fd);
    c->fd = -1;
    c->peer = -1;
    c->is_client = 0;
    c->sent_announce = 0;
    c->len = 0;
    c->deadline_ms = 0;
}

static void compose_announce(char *out, size_t out_size) {
    snprintf(out, out_size, "%s %" PRId32 " %016" PRIx64 " %" PRId64 " %" PRId32 "\n",
             SPARK_REGISTRAR_WIRE, cfg.rank, st.my_view, (int64_t)st.my_stale_pid, st.my_stale_immune);
}

static void log_peer_change(int32_t rank, uint64_t old_view, pid_t old_pid, int32_t old_imm, int32_t old_seen) {
    char text[512];
    if (!old_seen) {
        format_set(st.peer_view[rank], text, sizeof(text));
        log_line("peer_seen rank=%" PRId32 " peer=%" PRId32 " view=%s stale=%" PRId64,
                 cfg.rank, rank, text, (int64_t)st.peer_stale[rank]);
    } else if (old_view != st.peer_view[rank]) {
        format_set(st.peer_view[rank], text, sizeof(text));
        log_line("peer_view rank=%" PRId32 " peer=%" PRId32 " now=%s", cfg.rank, rank, text);
    }
    if (old_seen && (old_pid != st.peer_stale[rank] || old_imm != st.peer_stale_immune[rank]))
        log_line("peer_stale rank=%" PRId32 " peer=%" PRId32 " pid=%" PRId64 " immune=%" PRId32,
                 cfg.rank, rank, (int64_t)st.peer_stale[rank], st.peer_stale_immune[rank]);
    if (!(st.my_view & ((uint64_t)1 << rank))) {
        st.my_view |= (uint64_t)1 << rank;
        format_set(st.my_view, text, sizeof(text));
        log_line("view rank=%" PRId32 " now=%s", cfg.rank, text);
    }
}

static void merge_announce(int32_t rank, uint64_t view, pid_t stale_pid, int32_t immune, int32_t from_client_conn) {
    (void)from_client_conn;
    if (rank < 0 || rank >= cfg.member_count) return;
    if (!cfg.is_expected[rank]) {
        if (!(st.unexpected_seen & ((uint64_t)1 << rank))) {
            st.unexpected_seen |= (uint64_t)1 << rank;
            log_line("unexpected_announce rank=%" PRId32 " from_rank=%" PRId32 " not_in_expected=1",
                     cfg.rank, rank);
        }
        return;
    }
    if (rank == cfg.rank) return;
    uint64_t old_view = st.peer_view[rank];
    pid_t old_pid = st.peer_stale[rank];
    int32_t old_imm = st.peer_stale_immune[rank];
    int32_t old_seen = st.peer_view_seen[rank];
    st.peer_view[rank] = view;
    st.peer_view_seen[rank] = 1;
    st.peer_stale[rank] = stale_pid;
    st.peer_stale_immune[rank] = immune;
    st.peer_stale_seen[rank] = 1;
    log_peer_change(rank, old_view, old_pid, old_imm, old_seen);
}

static void parse_line(const char *line) {
    uint64_t view = 0;
    int32_t rank = -1;
    int32_t immune = 0;
    int64_t pid = 0;
    if (sscanf(line, SPARK_REGISTRAR_WIRE " %" SCNd32 " %" SCNx64 " %" SCNd64 " %" SCNd32,
               &rank, &view, &pid, &immune) == 4) {
        merge_announce(rank, view, (pid_t)pid, immune, 0);
        return;
    }
    int32_t from = -1;
    if (sscanf(line, SPARK_REGISTRAR_GO_WIRE " %" SCNd32, &from) == 1 && !st.go_received) {
        st.go_received = 1;
        st.go_from = from;
    }
}

static int32_t dial_peer(int32_t peer_rank, int64_t deadline_ms, conn *c) {
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char port_text[16];
    snprintf(port_text, sizeof(port_text), "%" PRId32, cfg.ports[peer_rank]);
    if (getaddrinfo(cfg.hosts[peer_rank], port_text, &hints, &res) != 0 || res == NULL) return -1;
    int32_t fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) {
        freeaddrinfo(res);
        return -1;
    }
    set_nonblocking(fd);
    int32_t rc = connect(fd, res->ai_addr, res->ai_addrlen);
    freeaddrinfo(res);
    if (rc != 0 && errno != EINPROGRESS) {
        close(fd);
        return -1;
    }
    c->fd = fd;
    c->peer = peer_rank;
    c->is_client = 1;
    c->sent_announce = 0;
    c->len = 0;
    c->deadline_ms = deadline_ms;
    return 0;
}

static int32_t proc_alive_and_matching(pid_t pid) {
    char path[64], link[PATH_MAX], state = 'R';
    snprintf(path, sizeof(path), "/proc/%" PRId64 "/stat", (int64_t)pid);
    FILE *f = fopen(path, "r");
    if (f == NULL) return 0;
    char line[1024];
    memset(line, 0, sizeof(line));
    if (fgets(line, sizeof(line), f) != NULL) {
        char *close_paren = strrchr(line, ')');
        if (close_paren != NULL && close_paren[1] != '\0' && close_paren[2] != '\0')
            state = close_paren[2];
    }
    fclose(f);
    if (state == 'Z') return 0;
    snprintf(path, sizeof(path), "/proc/%" PRId64 "/exe", (int64_t)pid);
    ssize_t n = readlink(path, link, sizeof(link) - 1);
    if (n < 0) return 0;
    link[n] = '\0';
    const char *base = strrchr(link, '/');
    base = base ? base + 1 : link;
    if (strcmp(base, cfg.daemon_name) != 0 || cfg.deployment_cwd[0] == '\0') return 0;
    snprintf(path, sizeof(path), "/proc/%" PRId64 "/cwd", (int64_t)pid);
    n = readlink(path, link, sizeof(link) - 1);
    if (n < 0) return 0;
    link[n] = '\0';
    return strcmp(link, cfg.deployment_cwd) == 0;
}

static pid_t parse_proc_pid(const char *name) {
    if (name[0] < '0' || name[0] > '9') return 0;
    char *pend = NULL;
    errno = 0;
    int64_t pv = strtoll(name, &pend, 10);
    if (errno != 0 || pend == name || *pend != '\0') return 0;
    if (pv <= 0 || pv > INT32_MAX) return 0;
    return (pid_t)pv;
}

static int32_t collect_stale_pids(pid_t *found, int32_t cap) {
    int32_t count = 0;
    DIR *dir = opendir("/proc");
    if (dir == NULL) return 0;
    for (;;) {
        struct dirent *de = readdir(dir);
        if (de == NULL) break;
        pid_t pid = parse_proc_pid(de->d_name);
        if (pid <= 0 || pid == getpid() || !proc_alive_and_matching(pid)) continue;
        if (count < cap) found[count++] = pid;
    }
    closedir(dir);
    return count;
}

static void register_stale_pids(const pid_t *found, int32_t found_count, int64_t now) {
    for (int32_t i = 0; i < found_count; i++) {
        int32_t known = 0;
        for (int32_t j = 0; j < st.stale_count; j++)
            if (st.stale[j].pid == found[i]) {
                known = 1;
                break;
            }
        if (known) continue;
        if (st.stale_count >= SPARK_REGISTRAR_MAX_STALE) break;
        stale_entry *e = &st.stale[st.stale_count++];
        e->pid = found[i];
        e->immune = 0;
        e->immune_logged = 0;
        e->term_deadline_ms = now + cfg.term_wait_ms;
        log_line("stale rank=%" PRId32 " pid=%" PRId64 " cwd=%s daemon=%s",
                 cfg.rank, (int64_t)e->pid, cfg.deployment_cwd, cfg.daemon_name);
        int32_t was_killed = kill(e->pid, SIGTERM) == 0;
        log_line("stale_term rank=%" PRId32 " pid=%" PRId64 " sent=%" PRId32,
                 cfg.rank, (int64_t)e->pid, was_killed);
    }
}

static void stale_scan(int64_t now) {
    if (cfg.deployment_cwd[0] == '\0') return;
    pid_t found[SPARK_REGISTRAR_MAX_STALE];
    int32_t found_count = collect_stale_pids(found, SPARK_REGISTRAR_MAX_STALE);
    register_stale_pids(found, found_count, now);
    for (int32_t j = st.stale_count - 1; j >= 0; j--) {
        if (!proc_alive_and_matching(st.stale[j].pid)) {
            log_line("stale_clear rank=%" PRId32 " pid=%" PRId64, cfg.rank, (int64_t)st.stale[j].pid);
            memmove(&st.stale[j], &st.stale[j + 1], sizeof(stale_entry) * (size_t)(st.stale_count - j - 1));
            st.stale_count--;
        } else if (now >= st.stale[j].term_deadline_ms) {
            st.stale[j].immune = 1;
            if (!st.stale[j].immune_logged) {
                st.stale[j].immune_logged = 1;
                log_line("stale_immune rank=%" PRId32 " pid=%" PRId64 " term_wait_ms=%" PRId64
                         " action=operator_required", cfg.rank, (int64_t)st.stale[j].pid, cfg.term_wait_ms);
            }
        }
    }
    st.my_stale_pid = st.stale_count > 0 ? st.stale[0].pid : 0;
    st.my_stale_immune = 0;
    for (int32_t j = 0; j < st.stale_count; j++)
        if (st.stale[j].immune) st.my_stale_immune = 1;
}

static int32_t three_levels_met(void) {
    if (st.my_view != cfg.expected_mask || st.my_stale_pid != 0) return 0;
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        if (!st.peer_view_seen[r] || st.peer_view[r] != cfg.expected_mask) return 0;
        if (!st.peer_stale_seen[r] || st.peer_stale[r] != 0) return 0;
    }
    return 1;
}

static int32_t poll_writable(int32_t fd, int64_t deadline_ms) {
    int64_t rem = deadline_ms - now_ms();
    if (rem <= 0) return -1;
    struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
    if (poll(&pfd, 1, (int32_t)rem) <= 0) return -1;
    if (!(pfd.revents & POLLOUT) || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return -1;
    return 0;
}

static int32_t write_all_fd(int32_t fd, const char *buf, size_t len, int64_t deadline_ms) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n > 0) {
            sent += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (poll_writable(fd, deadline_ms) != 0) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}

static int32_t send_go_once(int32_t peer_rank, int64_t deadline_ms) {
    if (st.go_sent & ((uint64_t)1 << peer_rank)) return 0;
    conn *c = conn_slot();
    if (c == NULL || dial_peer(peer_rank, deadline_ms, c) != 0) return -1;
    char msg[SPARK_REGISTRAR_MSG_MAX];
    snprintf(msg, sizeof(msg), "%s %" PRId32 "\n", SPARK_REGISTRAR_GO_WIRE, cfg.rank);
    int32_t err = 0;
    socklen_t elen = sizeof(err);
    int32_t ok = poll_writable(c->fd, deadline_ms) == 0 &&
        getsockopt(c->fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0;
    if (!ok || write_all_fd(c->fd, msg, strlen(msg), deadline_ms) != 0) {
        conn_close(c);
        return -1;
    }
    st.go_sent |= (uint64_t)1 << peer_rank;
    conn_close(c);
    return 0;
}

static int32_t go_relay_round(int64_t t) {
    int32_t sent = 0;
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        if (st.go_sent & ((uint64_t)1 << r)) continue;
        if (send_go_once(r, t + 300) == 0) sent++;
    }
    return sent;
}

static void go_relay(int64_t now) {
    int32_t sent = 0, need = 0;
    for (int32_t r = 0; r < cfg.member_count; r++)
        if (cfg.is_expected[r] && r != cfg.rank) need++;
    for (int32_t attempt = 0; attempt < 3 && sent < need; attempt++)
        sent += go_relay_round(attempt == 0 ? now : now_ms());
    log_line("relay_go rank=%" PRId32 " sent=%" PRId32 " members=%" PRId32,
             cfg.rank, sent, cfg.member_count);
}

static void fail_print_summary(int64_t elapsed, int32_t go_wait) {
    int32_t expected_count = 0, view_count = 0, peer_views = 0, stale_clear = 0;
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r]) continue;
        expected_count++;
        if (st.my_view & ((uint64_t)1 << r)) view_count++;
        uint64_t pv = r == cfg.rank ? st.my_view : (st.peer_view_seen[r] ? st.peer_view[r] : 0u);
        if (pv == cfg.expected_mask) peer_views++;
        if (r != cfg.rank && st.peer_stale_seen[r] && st.peer_stale[r] == 0) stale_clear++;
    }
    log_prefix();
    printf("REGISTRAR FAIL rank=%" PRId32 " host=%s after_ms=%" PRId64 " view=%" PRId32 "/%" PRId32
           " peer_views=%" PRId32 "/%" PRId32 " stale_clear=%" PRId32 "/%" PRId32 " go_wait=%" PRId32 "\n",
           cfg.rank, cfg.hosts[cfg.rank], elapsed, view_count, expected_count, peer_views, expected_count,
           st.my_stale_pid == 0 ? stale_clear + 1 : stale_clear, expected_count, go_wait);
    fflush(stdout);
}

static void append_partial_views(char *line, size_t cap, size_t *used) {
    int32_t partial = 0;
    char set_text[512];
    append_fmt(line, cap, used, "PARTIAL-VIEW:");
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        if (!st.peer_view_seen[r] || st.peer_view[r] == cfg.expected_mask) continue;
        format_set(st.peer_view[r], set_text, sizeof(set_text));
        append_fmt(line, cap, used, " %" PRId32 "->%s", r, set_text);
        partial = 1;
    }
    if (!partial) append_fmt(line, cap, used, " none");
}

static void append_stale_group(char *line, size_t cap, size_t *used, int32_t want_immune) {
    int32_t listed = 0;
    append_fmt(line, cap, used, want_immune ? " STALE-IMMUNE:" : " STALE:");
    if (st.my_stale_pid != 0 && (st.my_stale_immune != 0) == (want_immune != 0)) {
        append_fmt(line, cap, used, " %" PRId32 "->%" PRId64, cfg.rank, (int64_t)st.my_stale_pid);
        listed = 1;
    }
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        if (!st.peer_stale_seen[r] || (!want_immune && st.peer_stale[r] == 0)) continue;
        if ((st.peer_stale_immune[r] != 0) != (want_immune != 0)) continue;
        append_fmt(line, cap, used, " %" PRId32 "->%" PRId64, r, (int64_t)st.peer_stale[r]);
        listed = 1;
    }
    if (!listed) append_fmt(line, cap, used, " none");
}

static void fail_loud(int64_t elapsed, int32_t go_wait) {
    fail_print_summary(elapsed, go_wait);
    char line[2048], set_text[512];
    size_t used = 0;
    append_fmt(line, sizeof(line), &used, "FAIL_DIFF rank=%" PRId32 " ", cfg.rank);
    uint64_t missing = cfg.expected_mask & ~st.my_view;
    if (missing) {
        format_set(missing, set_text, sizeof(set_text));
        append_fmt(line, sizeof(line), &used, "MISSING: %s ", set_text);
    }
    append_partial_views(line, sizeof(line), &used);
    append_stale_group(line, sizeof(line), &used, 0);
    append_stale_group(line, sizeof(line), &used, 1);
    log_prefix();
    printf("REGISTRAR %s\n", line);
    fflush(stdout);
}

static void verify_cleanslate_proc(void) {
    if (cfg.deployment_cwd[0] == '\0') return;
    DIR *procd = opendir("/proc");
    if (procd == NULL) {
        log_line("fatal rank=%" PRId32 " /proc_unavailable cleanslate cannot be verified; refusing to run",
                 cfg.rank);
        exit(2);
    }
    closedir(procd);
}

static void init_registrar(int32_t argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    parse_args(argc, argv);
    memset(&st, 0, sizeof(st));
    st.listen_fd = -1;
    for (int32_t i = 0; i < SPARK_REGISTRAR_MAX_CONNS; i++) st.conns[i].fd = -1;
    open_listen();
    verify_cleanslate_proc();
    st.my_view = (uint64_t)1 << cfg.rank;
    char members_text[1024];
    format_set(cfg.expected_mask, members_text, sizeof(members_text));
    const char *cs = cfg.deployment_cwd[0] != '\0' ? "enabled" : "disabled";
    log_line("start rank=%" PRId32 " host=%s port=%" PRId32 " leader=%" PRId32 " expected=%s "
             "deployment_cwd=%s daemon=%s cleanslate=%s announce_ms=%" PRId64
             " timeout_ms=%" PRId64 " term_wait_ms=%" PRId64,
             cfg.rank, cfg.hosts[cfg.rank], cfg.ports[cfg.rank], cfg.leader_rank, members_text,
             cfg.deployment_cwd, cfg.daemon_name, cs, cfg.announce_ms, cfg.timeout_ms, cfg.term_wait_ms);
}

static int32_t has_live_client_conn(int32_t rank) {
    for (int32_t i = 0; i < SPARK_REGISTRAR_MAX_CONNS; i++) {
        conn *c = &st.conns[i];
        if (c->fd >= 0 && c->is_client && c->peer == rank) return 1;
    }
    return 0;
}

static void dial_missing_peers(int64_t now) {
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank || has_live_client_conn(r)) continue;
        conn *c = conn_slot();
        if (c != NULL) (void)dial_peer(r, now + 750, c);
    }
}

static int32_t handle_three_levels_met(int64_t now) {
    const char *cs = cfg.deployment_cwd[0] != '\0' ? "enabled" : "disabled";
    if (cfg.rank == cfg.leader_rank) {
        char text[512];
        format_set(cfg.expected_mask, text, sizeof(text));
        log_line("GO rank=%" PRId32 " leader=%" PRId32 " levels=3/3 cleanslate=%s expected=%s",
                 cfg.rank, cfg.leader_rank, cs, text);
        go_relay(now);
        log_line("exit rank=%" PRId32 " status=0", cfg.rank);
        return 0;
    }
    if (!st.ready_logged) {
        st.ready_logged = 1;
        log_line("ready rank=%" PRId32 " levels=3/3 cleanslate=%s waiting_go leader=%" PRId32,
                 cfg.rank, cs, cfg.leader_rank);
    }
    return -1;
}

static int32_t check_ready_or_exit(int64_t now, int64_t elapsed) {
    if (!st.go_received && three_levels_met()) {
        int32_t done = handle_three_levels_met(now);
        if (done >= 0) return done;
    }
    if (st.go_received) {
        log_line("GO rank=%" PRId32 " by=%" PRId32, cfg.rank, st.go_from);
        go_relay(now);
        log_line("exit rank=%" PRId32 " status=0", cfg.rank);
        return 0;
    }
    if (elapsed >= cfg.timeout_ms) {
        fail_loud(elapsed, st.ready_logged);
        log_line("exit rank=%" PRId32 " status=1", cfg.rank);
        return 1;
    }
    return -1;
}

static int32_t build_poll_set(struct pollfd *pfds, conn **mapping, int64_t now) {
    int32_t n = 0;
    pfds[n].fd = st.listen_fd;
    pfds[n].events = POLLIN;
    pfds[n].revents = 0;
    n++;
    for (int32_t i = 0; i < SPARK_REGISTRAR_MAX_CONNS; i++) {
        conn *c = &st.conns[i];
        if (c->fd < 0) continue;
        if (now >= c->deadline_ms) {
            conn_close(c);
            continue;
        }
        int16_t events = c->is_client && !c->sent_announce ? POLLOUT : POLLIN;
        pfds[n].fd = c->fd;
        pfds[n].events = (int16_t)(events | POLLHUP | POLLERR | POLLNVAL);
        pfds[n].revents = 0;
        mapping[n] = c;
        n++;
    }
    return n;
}

static void client_send_announce(conn *c) {
    int32_t err = 0;
    socklen_t elen = (socklen_t)sizeof(err);
    getsockopt(c->fd, SOL_SOCKET, SO_ERROR, &err, &elen);
    if (err != 0) {
        conn_close(c);
        return;
    }
    char msg[SPARK_REGISTRAR_MSG_MAX];
    compose_announce(msg, sizeof(msg));
    if (write_all_fd(c->fd, msg, strlen(msg), now_ms() + 300) != 0) {
        conn_close(c);
        return;
    }
    c->sent_announce = 1;
    c->len = 0;
    c->deadline_ms = now_ms() + 750;
}

static void finish_conn_line(conn *c, int32_t is_server) {
    parse_line(c->buf);
    if (is_server) {
        char reply[SPARK_REGISTRAR_MSG_MAX];
        compose_announce(reply, sizeof(reply));
        (void)write_all_fd(c->fd, reply, strlen(reply), now_ms() + 300);
    }
    conn_close(c);
}

static void read_conn_line(conn *c, int32_t is_server) {
    char chunk[SPARK_REGISTRAR_MSG_MAX];
    ssize_t r = read(c->fd, chunk, sizeof(chunk) - 1);
    if (r < 0) {
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) conn_close(c);
        return;
    }
    if (r == 0) {
        if (!is_server && c->len > 0) {
            c->buf[c->len] = '\0';
            parse_line(c->buf);
        }
        conn_close(c);
        return;
    }
    ssize_t space = (ssize_t)sizeof(c->buf) - (ssize_t)c->len - 1;
    if (r > space) r = space;
    memcpy(c->buf + c->len, chunk, (size_t)r);
    c->len += (size_t)r;
    c->buf[c->len] = '\0';
    char *nl = strchr(c->buf, '\n');
    if (nl != NULL) {
        *nl = '\0';
        finish_conn_line(c, is_server);
    } else if (c->len >= sizeof(c->buf) - 1) {
        conn_close(c);
    }
}

static void handle_client_event(conn *c, int16_t re) {
    if ((re & POLLOUT) != 0 && !c->sent_announce) {
        client_send_announce(c);
        return;
    }
    if ((re & POLLIN) != 0 && c->sent_announce) {
        read_conn_line(c, 0);
        return;
    }
    if ((re & POLLHUP) != 0) {
        if (c->sent_announce && c->len > 0) {
            c->buf[c->len] = '\0';
            parse_line(c->buf);
        }
        conn_close(c);
    }
}

static void handle_server_event(conn *c, int16_t re) {
    if ((re & POLLIN) != 0) read_conn_line(c, 1);
    else if ((re & POLLHUP) != 0) conn_close(c);
}

static void handle_conn_event(conn *c, int16_t re) {
    if (c->fd < 0) return;
    if ((re & (POLLERR | POLLNVAL)) != 0) {
        conn_close(c);
        return;
    }
    if (c->is_client) handle_client_event(c, re);
    else handle_server_event(c, re);
}

static void accept_new_conns(void) {
    for (;;) {
        int32_t fd = (int32_t)accept(st.listen_fd, NULL, NULL);
        if (fd < 0) break;
        set_nonblocking(fd);
        int32_t one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, (socklen_t)sizeof(one));
        conn *c = conn_slot();
        if (c == NULL) {
            close(fd);
            continue;
        }
        c->fd = fd;
        c->peer = -1;
        c->is_client = 0;
        c->sent_announce = 0;
        c->len = 0;
        c->deadline_ms = now_ms() + 1000;
    }
}

static void poll_step(int64_t now, int64_t next_announce) {
    struct pollfd pfds[SPARK_REGISTRAR_MAX_CONNS + 1];
    conn *mapping[SPARK_REGISTRAR_MAX_CONNS + 1];
    int32_t n = build_poll_set(pfds, mapping, now);
    int64_t wait = next_announce - now;
    if (wait > 50) wait = 50;
    if (wait < 0) wait = 0;
    int32_t rc = (int32_t)poll(pfds, (nfds_t)n, (int32_t)wait);
    if (rc < 0 && errno != EINTR) log_line("poll_error errno=%d", errno);
    for (int32_t i = 1; i < n; i++) handle_conn_event(mapping[i], (int16_t)pfds[i].revents);
    if ((pfds[0].revents & POLLIN) != 0) accept_new_conns();
}

int main(int argc, char **argv) {
    init_registrar((int32_t)argc, argv);
    int64_t t0 = now_ms(), next_announce = 0, last_stale_scan = -1000000;
    for (;;) {
        int64_t now = now_ms(), elapsed = now - t0;
        if (now - last_stale_scan >= cfg.announce_ms) {
            stale_scan(now);
            last_stale_scan = now;
        }
        if (now >= next_announce) {
            next_announce = now + cfg.announce_ms;
            dial_missing_peers(now);
        }
        int32_t exit_code = check_ready_or_exit(now, elapsed);
        if (exit_code >= 0) return exit_code;
        poll_step(now, next_announce);
    }
}
