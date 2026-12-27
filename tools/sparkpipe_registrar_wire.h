#pragma once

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

#include "sparkpipe_registrar_hmac.h"

#define SPARK_REGISTRAR_MAX_MEMBERS 64
#define SPARK_REGISTRAR_MAX_CONNS 160
#define SPARK_REGISTRAR_MSG_MAX 320
#define SPARK_REGISTRAR_MAX_STALE 16
#define SPARK_REGISTRAR_WIRE "SPGA"
#define SPARK_REGISTRAR_GO_WIRE "SPGG"

typedef struct {
    int32_t fd, peer, is_client, sent_announce;
    size_t len;
    char buf[SPARK_REGISTRAR_MSG_MAX];
    int64_t deadline_ms;
} conn;

typedef struct {
    pid_t pid;
    int64_t term_deadline_ms;
    int32_t immune_logged, immune;
} stale_entry;

static struct {
    int32_t rank, member_count;
    char hosts[SPARK_REGISTRAR_MAX_MEMBERS][256];
    int32_t ports[SPARK_REGISTRAR_MAX_MEMBERS];
    uint64_t expected_mask;
    int32_t is_expected[SPARK_REGISTRAR_MAX_MEMBERS], leader_rank, port_base;
    int64_t timeout_ms, announce_ms, term_wait_ms;
    char deployment_cwd[4096];
    char daemon_name[256];
    char bind_host[256];
    char key_file[1024];
    int32_t allow_wildcard;
    uint8_t hmac_key[32];
    size_t hmac_key_len;
} cfg;

static struct {
    uint64_t my_view;
    pid_t my_stale_pid;
    int32_t my_stale_immune;
    uint64_t peer_view[SPARK_REGISTRAR_MAX_MEMBERS];
    int32_t peer_view_seen[SPARK_REGISTRAR_MAX_MEMBERS];
    pid_t peer_stale[SPARK_REGISTRAR_MAX_MEMBERS];
    int32_t peer_stale_immune[SPARK_REGISTRAR_MAX_MEMBERS], peer_stale_seen[SPARK_REGISTRAR_MAX_MEMBERS];
    uint64_t unexpected_seen;
    int32_t go_received, go_from;
    uint64_t go_sent;
    int32_t ready_logged, auth_reject_logged, listen_fd;
    conn conns[SPARK_REGISTRAR_MAX_CONNS];
    stale_entry stale[SPARK_REGISTRAR_MAX_STALE];
    int32_t stale_count;
} st;

static int64_t now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + (int64_t)ts.tv_nsec / 1000000;
}

static int64_t g_log_t0 = -1;

static void log_prefix(void)
{
    int64_t now = now_ms(), delta;
    if (g_log_t0 < 0) g_log_t0 = now;
    delta = now - g_log_t0;
    printf("[+%" PRId64 ".%03" PRId64 "] ", delta / 1000, delta % 1000);
}

static void log_line(const char *fmt, ...)
{
    va_list ap;
    log_prefix();
    printf("registrar ");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    fflush(stdout);
}

static void die_usage(const char *message)
{
    fprintf(stderr, "registrar fatal: %s\n", message);
    exit(2);
}

static void append_fmt(
    char *out,
    size_t out_size,
    size_t *used,
    const char *fmt,
    ...)
{
    size_t rem;
    va_list ap;
    int32_t n;
    if (out_size == 0u || *used >= out_size) return;
    rem = out_size - *used;
    va_start(ap, fmt);
    n = vsnprintf(out + *used, rem, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= rem) {
        *used = out_size - 1u;
    } else
        *used += (size_t)n;
}

static void format_set(uint64_t mask, char *out, size_t out_size)
{
    size_t used = 0u;
    int32_t first = 1, r;
    append_fmt(out, out_size, &used, "[");
    for (r = 0; r < SPARK_REGISTRAR_MAX_MEMBERS; r++) {
        if ((mask & (1ULL << r)) == 0u) continue;
        append_fmt(out, out_size, &used, "%s%d", first ? "" : ",", r);
        first = 0;
        if (used + 16u >= out_size) break;
    }
    append_fmt(out, out_size, &used, "]");
}

static int32_t valid_rank_delim(const char *end, const char *start)
{
    if (end == start) return 0;
    if (*end == '\0') return 1;
    return (*end == ',' && end[1] != '\0') ? 1 : 0;
}

static const char *parse_one_rank(const char *p, int32_t *rank_out)
{
    char *end = NULL;
    int64_t val;
    if (*p < '0' || *p > '9') return NULL;
    errno = 0;
    val = (int64_t)strtoll(p, &end, 10);
    if (errno != 0 || !valid_rank_delim(end, p)) return NULL;
    if (val < 0 || val >= SPARK_REGISTRAR_MAX_MEMBERS) return NULL;
    *rank_out = (int32_t)val;
    return (*end == ',') ? end + 1 : end;
}

static int32_t parse_rank_list(const char *csv, uint64_t *mask, int32_t *leader)
{
    const char *p = csv;
    if (*p == '\0') return -1;
    while (*p != '\0') {
        int32_t val = 0;
        p = parse_one_rank(p, &val);
        if (p == NULL) return -1;
        *mask |= 1ULL << val;
        if (*leader < 0 || val < *leader) *leader = val;
    }
    return 0;
}

static int64_t parse_i64_arg(const char *s, int64_t lo, int64_t hi)
{
    char *end = NULL;
    int64_t v;
    if (s == NULL || s[0] < '0' || s[0] > '9') die_usage("numeric flag malformed");
    errno = 0;
    v = (int64_t)strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') die_usage("numeric flag out of range");
    if (v < lo || v > hi) die_usage("numeric flag out of range");
    return v;
}

typedef struct {
    const char *hosts_csv;
    const char *subset_csv;
    int32_t rank_set;
} RegistrarRawFlags;

static int32_t parse_numeric_flag(
    const char *a,
    const char *val,
    RegistrarRawFlags *raw)
{
    if (strcmp(a, "--rank") == 0) {
        cfg.rank = (int32_t)parse_i64_arg(val, 0, SPARK_REGISTRAR_MAX_MEMBERS - 1);
        raw->rank_set = 1;
        return 1;
    }
    if (strcmp(a, "--port-base") == 0) {
        cfg.port_base = (int32_t)parse_i64_arg(val, 1, 65535);
        return 1;
    }
    if (strcmp(a, "--timeout-ms") == 0) {
        cfg.timeout_ms = parse_i64_arg(val, 1, INT64_MAX / 2);
        return 1;
    }
    if (strcmp(a, "--announce-ms") == 0) {
        cfg.announce_ms = parse_i64_arg(val, 1, INT64_MAX / 2);
        return 1;
    }
    if (strcmp(a, "--term-wait-ms") == 0) {
        cfg.term_wait_ms = parse_i64_arg(val, 0, INT64_MAX / 2);
        return 1;
    }
    return 0;
}

static int32_t parse_string_flag(
    const char *a,
    const char *val,
    RegistrarRawFlags *raw)
{
    if (strcmp(a, "--hosts") == 0) {
        raw->hosts_csv = val;
        return 1;
    }
    if (strcmp(a, "--deployment-cwd") == 0) {
        snprintf(cfg.deployment_cwd, sizeof(cfg.deployment_cwd), "%s", val);
        return 1;
    }
    if (strcmp(a, "--daemon-name") == 0) {
        snprintf(cfg.daemon_name, sizeof(cfg.daemon_name), "%s", val);
        return 1;
    }
    if (strcmp(a, "--expect-subset") == 0) {
        raw->subset_csv = val;
        return 1;
    }
    if (strcmp(a, "--bind") == 0) {
        snprintf(cfg.bind_host, sizeof(cfg.bind_host), "%s", val);
        return 1;
    }
    if (strcmp(a, "--hmac-key-file") == 0) {
        snprintf(cfg.key_file, sizeof(cfg.key_file), "%s", val);
        return 1;
    }
    return 0;
}

static void populate_hosts_table(const char *hosts_csv)
{
    char csv_copy[4096];
    char *save = NULL;
    char *tok;
    snprintf(csv_copy, sizeof(csv_copy), "%s", hosts_csv);
    for (tok = strtok_r(csv_copy, ",", &save);
         tok != NULL;
         tok = strtok_r(NULL, ",", &save)) {
        if (cfg.member_count >= SPARK_REGISTRAR_MAX_MEMBERS) die_usage("too many hosts (max 64)");
        if (cfg.port_base + cfg.member_count > 65535) die_usage("--port-base + host count exceeds 65535");
        snprintf(cfg.hosts[cfg.member_count], sizeof(cfg.hosts[0]), "%s", tok);
        cfg.ports[cfg.member_count] = cfg.port_base + cfg.member_count;
        cfg.member_count++;
    }
    if (cfg.member_count == 0) die_usage("--hosts parsed to zero members");
    if (cfg.rank >= cfg.member_count) die_usage("--rank outside the launch table");
}

static void populate_expected_subset(const char *subset_csv)
{
    int32_t r;
    cfg.expected_mask = 0u;
    cfg.leader_rank = -1;
    if (subset_csv != NULL) {
        if (parse_rank_list(subset_csv, &cfg.expected_mask, &cfg.leader_rank) != 0)
            die_usage("--expect-subset malformed");
        if ((cfg.expected_mask & (1ULL << cfg.rank)) == 0u) die_usage("--rank not in --expect-subset");
    } else {
        for (r = 0; r < cfg.member_count; r++)
            cfg.expected_mask |= 1ULL << r;
        cfg.leader_rank = 0;
    }
    for (r = 0; r < cfg.member_count; r++)
        cfg.is_expected[r] = (int32_t)((cfg.expected_mask >> r) & 1u);
}

static void parse_args(int32_t argc, char **argv)
{
    RegistrarRawFlags raw = {NULL, NULL, 0};
    int32_t i;
    cfg.port_base = 22480;
    cfg.timeout_ms = 120000;
    cfg.announce_ms = 250;
    cfg.term_wait_ms = 15000;
    const char *bind_env = getenv("SPARK_REGISTRAR_BIND");
    snprintf(cfg.daemon_name, sizeof(cfg.daemon_name), "sparkpipe_model_residentd");
    if (bind_env != NULL && bind_env[0] != '\0')
        snprintf(cfg.bind_host, sizeof(cfg.bind_host), "%s", bind_env);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--allow-wildcard-bind") == 0) {
            cfg.allow_wildcard = 1;
            continue;
        }
        if (i + 1 < argc &&
            (parse_numeric_flag(a, argv[i + 1], &raw) ||
             parse_string_flag(a, argv[i + 1], &raw))) {
            i++;
            continue;
        }
        die_usage(a);
    }
    if (!raw.rank_set) die_usage("--rank is required");
    if (raw.hosts_csv == NULL) die_usage("--hosts is required (the launch table)");
    populate_hosts_table(raw.hosts_csv);
    populate_expected_subset(raw.subset_csv);
}

static int32_t set_nonblocking(int32_t fd)
{
    int32_t flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

static int32_t read_trimmed_secret(const char *path, char *out, size_t cap)
{
    FILE *fp = fopen(path, "r");
    char *got;
    size_t len;
    if (fp == NULL) return -1;
    got = fgets(out, (int32_t)cap, fp);
    fclose(fp);
    if (got == NULL) return -1;
    len = strlen(out);
    while (len > 0u && (out[len - 1u] == '\n' || out[len - 1u] == '\r' || out[len - 1u] == ' '))
        out[--len] = '\0';
    return len > 0u ? 0 : -1;
}

static void store_hmac_secret(const char *raw_secret)
{
    size_t len = strlen(raw_secret);
    cfg.hmac_key_len = len > 32u ? 32u : len;
    memset(cfg.hmac_key, 0, sizeof(cfg.hmac_key));
    memcpy(cfg.hmac_key, raw_secret, cfg.hmac_key_len);
}

static void load_hmac_key(void)
{
    char secret_buf[256];
    const char *env_key = getenv("SPARK_REGISTRAR_HMAC_KEY");
    const char *key_path = cfg.key_file[0] != '\0' ? cfg.key_file : getenv("SPARK_REGISTRAR_KEY_FILE");
    if (key_path != NULL && key_path[0] != '\0') {
        if (read_trimmed_secret(key_path, secret_buf, sizeof(secret_buf)) != 0)
            die_usage("cannot read HMAC key file");
        store_hmac_secret(secret_buf);
        return;
    }
    if (env_key != NULL && env_key[0] != '\0') {
        store_hmac_secret(env_key);
        return;
    }
    if (read_trimmed_secret("/proc/sys/kernel/random/boot_id", secret_buf, sizeof(secret_buf)) == 0 ||
        read_trimmed_secret("/etc/machine-id", secret_buf, sizeof(secret_buf)) == 0) {
        store_hmac_secret(secret_buf);
        return;
    }
    die_usage("per-boot HMAC key unavailable");
}

static void resolve_bind_addr(struct sockaddr_in *addr_out)
{
    const char *target = cfg.bind_host[0] != '\0' ? cfg.bind_host : cfg.hosts[cfg.rank];
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    char port_text[16];
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(port_text, sizeof(port_text), "%d", cfg.ports[cfg.rank]);
    if (getaddrinfo(target, port_text, &hints, &res) != 0 || res == NULL)
        die_usage("cannot resolve bind address");
    memcpy(addr_out, res->ai_addr, sizeof(*addr_out));
    freeaddrinfo(res);
    if (!cfg.allow_wildcard && ntohl(addr_out->sin_addr.s_addr) == INADDR_ANY)
        die_usage("wildcard 0.0.0.0 bind refused");
}

static void open_listen(void)
{
    int32_t one = 1;
    struct sockaddr_in addr;
    resolve_bind_addr(&addr);
    st.listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (st.listen_fd < 0) {
        log_line("fatal socket errno=%d", errno);
        exit(2);
    }
    setsockopt(st.listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(st.listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        log_line("fatal bind port=%d errno=%d",
            cfg.ports[cfg.rank], errno);
        exit(2);
    }
    if (listen(st.listen_fd, 64) != 0) {
        perror("listen");
        exit(2);
    }
    set_nonblocking(st.listen_fd);
}

static conn *conn_slot(void)
{
    int32_t i;
    for (i = 0; i < SPARK_REGISTRAR_MAX_CONNS; i++)
        if (st.conns[i].fd < 0) return &st.conns[i];
    return NULL;
}

static void conn_close(conn *c)
{
    if (c->fd >= 0) close(c->fd);
    c->fd = -1;
    c->peer = -1;
    c->is_client = 0;
    c->sent_announce = 0;
    c->len = 0u;
    c->deadline_ms = 0;
}

static void sign_and_frame(const char *payload, char *out, size_t out_size)
{
    char mac_hex[65];
    registrar_mac_hex(cfg.hmac_key, cfg.hmac_key_len, payload, strlen(payload), mac_hex);
    snprintf(out, out_size, "%s %s\n", payload, mac_hex);
}

static void compose_announce(char *out, size_t out_size)
{
    char payload[192];
    snprintf(payload, sizeof(payload),
        "%s %d %016" PRIx64 " %" PRId64 " %d",
        SPARK_REGISTRAR_WIRE, cfg.rank, st.my_view,
        (int64_t)st.my_stale_pid, st.my_stale_immune);
    sign_and_frame(payload, out, out_size);
}

static void record_peer_announce(
    int32_t rank,
    uint64_t view,
    pid_t stale_pid,
    int32_t immune)
{
    uint64_t old_view = st.peer_view[rank];
    pid_t old_pid = st.peer_stale[rank];
    int32_t old_imm = st.peer_stale_immune[rank], old_seen = st.peer_view_seen[rank];
    char text[512];
    st.peer_view[rank] = view;
    st.peer_view_seen[rank] = 1;
    st.peer_stale[rank] = stale_pid;
    st.peer_stale_immune[rank] = immune;
    st.peer_stale_seen[rank] = 1;
    if (!old_seen) {
        format_set(view, text, sizeof(text));
        log_line("peer_seen rank=%d peer=%d view=%s stale=%" PRId64,
            cfg.rank, rank, text, (int64_t)stale_pid);
    } else if (old_view != view) {
        format_set(view, text, sizeof(text));
        log_line("peer_view rank=%d peer=%d now=%s",
            cfg.rank, rank, text);
    }
    if (old_seen && (old_pid != stale_pid || old_imm != immune)) {
        log_line("peer_stale rank=%d peer=%d pid=%" PRId64 " immune=%d",
            cfg.rank, rank, (int64_t)stale_pid, immune);
    }
    if ((st.my_view & (1ULL << rank)) == 0u) {
        st.my_view |= 1ULL << rank;
        format_set(st.my_view, text, sizeof(text));
        log_line("view rank=%d now=%s", cfg.rank, text);
    }
}

static void merge_announce(
    int32_t rank,
    uint64_t view,
    pid_t stale_pid,
    int32_t immune)
{
    if (rank < 0 || rank >= cfg.member_count) return;
    if (!cfg.is_expected[rank]) {
        if ((st.unexpected_seen & (1ULL << rank)) == 0u) {
            st.unexpected_seen |= 1ULL << rank;
            log_line("unexpected_announce rank=%d from_rank=%d"
                     " not_in_expected=1", cfg.rank, rank);
        }
        return;
    }
    if (rank != cfg.rank) record_peer_announce(rank, view, stale_pid, immune);
}

static void log_auth_reject_once(const char *reason)
{
    if (st.auth_reject_logged) return;
    st.auth_reject_logged = 1;
    log_line("auth_reject rank=%d reason=%s", cfg.rank, reason);
}

static void dispatch_verified_line(const char *payload)
{
    uint64_t view = 0u;
    int32_t rank = -1, immune = 0, from = -1;
    int64_t pid = 0;
    char extra = '\0';
    if (sscanf(payload,
            SPARK_REGISTRAR_WIRE " %d %" SCNx64 " %" SCNd64 " %d%c",
            &rank, &view, &pid, &immune, &extra) == 4) {
        merge_announce(rank, view, (pid_t)pid, immune);
        return;
    }
    if (sscanf(payload, SPARK_REGISTRAR_GO_WIRE " %d%c", &from, &extra) == 1) {
        if (!st.go_received) {
            st.go_received = 1;
            st.go_from = from;
        }
    }
}

static void parse_line(const char *line)
{
    const char *sep = strrchr(line, ' ');
    size_t payload_len = (sep != NULL && sep > line) ? (size_t)(sep - line) : 0u;
    char expected_mac[65];
    char payload[224];
    if (payload_len == 0u || payload_len >= sizeof(payload) || strlen(sep + 1) != 64u) {
        log_auth_reject_once("missing_hmac");
        return;
    }
    registrar_mac_hex(cfg.hmac_key, cfg.hmac_key_len, line, payload_len, expected_mac);
    if (!registrar_verify_mac(sep + 1, expected_mac)) {
        log_auth_reject_once("invalid_hmac");
        return;
    }
    memcpy(payload, line, payload_len);
    payload[payload_len] = '\0';
    dispatch_verified_line(payload);
}

static int32_t dial_peer(int32_t peer_rank, int64_t deadline_ms, conn *c)
{
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    char port_text[16];
    int32_t fd, rc;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(port_text, sizeof(port_text), "%d", cfg.ports[peer_rank]);
    if (getaddrinfo(cfg.hosts[peer_rank], port_text, &hints, &res) != 0 || res == NULL) return -1;
    fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) {
        freeaddrinfo(res);
        return -1;
    }
    set_nonblocking(fd);
    rc = connect(fd, res->ai_addr, res->ai_addrlen);
    freeaddrinfo(res);
    if (rc != 0 && errno != EINPROGRESS) {
        close(fd);
        return -1;
    }
    c->fd = fd;
    c->peer = peer_rank;
    c->is_client = 1;
    c->sent_announce = 0;
    c->len = 0u;
    c->deadline_ms = deadline_ms;
    return 0;
}

