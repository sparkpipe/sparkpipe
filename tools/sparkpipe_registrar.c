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
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#define REG_MAX_MEMBERS 64
#define REG_MAX_CONNS 160
#define REG_MSG_MAX 320
#define REG_MAX_STALE 16
typedef struct {
    int32_t fd, peer, is_client, sent_announce;
    size_t len;
    char buf[REG_MSG_MAX];
    int64_t deadline_ms;
} conn;
typedef struct {
    pid_t pid;
    int64_t term_deadline_ms;
    int32_t immune_logged, immune;
} stale_entry;
typedef struct {
    uint32_t h[8];
    uint32_t t0, t1;
    uint8_t buf[64];
    size_t buflen;
} blake2s_ctx;
static struct {
    int32_t rank, member_count;
    char hosts[REG_MAX_MEMBERS][256];
    char bind_host[256];
    char key_file[1024];
    int32_t allow_wildcard;
    int32_t ports[REG_MAX_MEMBERS];
    uint64_t expected_mask;
    int32_t is_expected[REG_MAX_MEMBERS];
    int32_t leader_rank, port_base;
    int64_t timeout_ms, announce_ms, term_wait_ms;
    char deployment_cwd[4096];
    char daemon_name[256];
    uint8_t hmac_key[32];
    size_t hmac_key_len;
} cfg;
static struct {
    uint64_t my_view;
    pid_t my_stale_pid;
    int32_t my_stale_immune;
    uint64_t peer_view[REG_MAX_MEMBERS];
    int32_t peer_seen[REG_MAX_MEMBERS];
    pid_t peer_stale[REG_MAX_MEMBERS];
    int32_t peer_immune[REG_MAX_MEMBERS];
    uint64_t unexpected_seen;
    int32_t go_received, go_from;
    uint64_t go_sent;
    int32_t ready_logged, auth_reject_logged, listen_fd;
    conn conns[REG_MAX_CONNS];
    stale_entry stale[REG_MAX_STALE];
    int32_t stale_count;
} st;
static const uint32_t B2S_IV[8] = {
    0x6A09E667u, 0xBB67AE85, 0x3C6EF372, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};
static const uint64_t B2S_SIGMA[10] = {
    0xFEDCBA9876543210ULL, 0x357B20C16DF984AEULL, 0x491763EADF250C8BULL, 0x8F04A562EBCD1397ULL, 0xD386CB1EFA427509ULL,
    0x91EF57D438B0A6C2ULL, 0xB8293670A4DEF15CULL, 0xA2684F05931CE7BDULL, 0x5A417D2C803B9EF6ULL, 0x0DC3E9BF5167482AULL
};
#define ROTR32(w, c) (((w) >> (c)) | ((w) << (32 - (c))))
static void b2s_g(uint32_t *v, uint32_t q, uint32_t x, uint32_t y) {
    uint32_t *a = &v[q & 15], *b = &v[(q >> 4) & 15], *c = &v[(q >> 8) & 15], *d = &v[(q >> 12) & 15];
    *a += *b + x;
    *d = ROTR32(*d ^ *a, 16);
    *c += *d;
    *b = ROTR32(*b ^ *c, 12);
    *a += *b + y;
    *d = ROTR32(*d ^ *a, 8);
    *c += *d;
    *b = ROTR32(*b ^ *c, 7u);
}
static void b2s_compress(blake2s_ctx *ctx, uint32_t last_flag) {
    static const uint32_t LANES[8] = {
        0xC840, 0xD951, 0xEA62, 0xFB73, 0xFA50, 0xCB61, 0xD872, 0xE943
    };
    uint32_t m[16];
    uint32_t v[16];
    memcpy(m, ctx->buf, 64);
    for (size_t i = 0; i < 8; i++) {
        v[i] = ctx->h[i];
        v[i + 8] = B2S_IV[i];
    }
    v[12] ^= ctx->t0;
    v[13] ^= ctx->t1;
    v[14] ^= last_flag;
    for (size_t r = 0; r < 10; r++) {
        uint64_t sig = B2S_SIGMA[r];
        for (uint32_t i = 0; i < 8; i++) {
            b2s_g(v, LANES[i], m[(sig >> (i * 8)) & 15], m[(sig >> (i * 8 + 4)) & 15]);
        }
    }
    for (size_t i = 0; i < 8; i++) ctx->h[i] ^= v[i] ^ v[i + 8];
}
static void b2s_init_mac(blake2s_ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    memcpy(ctx->h, B2S_IV, sizeof(B2S_IV));
    ctx->h[0] ^= 0x01010020 ^ ((uint32_t)cfg.hmac_key_len << 8);
    memcpy(ctx->buf, cfg.hmac_key, cfg.hmac_key_len);
    ctx->buflen = 64;
}
static void b2s_update(blake2s_ctx *ctx, const uint8_t *in, size_t inlen) {
    for (size_t i = 0; i < inlen; i++) {
        if (ctx->buflen == 64) {
            ctx->t0 += 64;
            if (ctx->t0 < 64) ctx->t1++;
            b2s_compress(ctx, 0);
            ctx->buflen = 0;
        }
        ctx->buf[ctx->buflen++] = in[i];
    }
}
static void b2s_final(blake2s_ctx *ctx, uint8_t *out32) {
    ctx->t0 += (uint32_t)ctx->buflen;
    if (ctx->t0 < (uint32_t)ctx->buflen) ctx->t1++;
    while (ctx->buflen < 64) ctx->buf[ctx->buflen++] = 0;
    b2s_compress(ctx, 0xffffffffu);
    memcpy(out32, ctx->h, 32);
}
static void hmac_blake2s_hex(const char *msg, size_t msg_len, char *hex65) {
    static const char HEX[] = "0123456789abcdef";
    uint8_t digest[32];
    blake2s_ctx c;
    b2s_init_mac(&c);
    b2s_update(&c, (const uint8_t *)msg, msg_len);
    b2s_final(&c, digest);
    for (size_t i = 0; i < 32; i++) {
        hex65[i * 2] = HEX[(digest[i] >> 4) & 15];
        hex65[i * 2 + 1] = HEX[digest[i] & 15];
    }
    hex65[64] = '\0';
}
static int32_t verify_mac_ct(const char *got, const char *want) {
    uint32_t diff = 0;
    for (size_t i = 0; i < 64; i++) {
        if (got[i] == '\0') return 0;
        diff |= (uint32_t)((uint8_t)got[i] ^ (uint8_t)want[i]);
    }
    return (got[64] == '\0' && diff == 0) ? 1 : 0;
}
static int32_t read_trimmed_file(const char *path, char *out, size_t cap) {
    FILE *f = fopen(path, "r");
    if (f == NULL) return -1;
    char *ok = fgets(out, cap, f);
    fclose(f);
    if (ok == NULL) return -1;
    size_t len = strlen(out);
    while (len > 0 && (out[len - 1] == '\n' || out[len - 1] == '\r' || out[len - 1] == ' ')) out[--len] = '\0';
    return len > 0 ? 0 : -1;
}
static void set_raw_hmac_key(const char *raw) {
    size_t len = strlen(raw);
    cfg.hmac_key_len = len > 32 ? 32 : len;
    memset(cfg.hmac_key, 0, sizeof(cfg.hmac_key));
    memcpy(cfg.hmac_key, raw, cfg.hmac_key_len);
}
static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + (int64_t)ts.tv_nsec / 1000000;
}
static int64_t g_log_t0 = -1;
static void log_prefix(void) {
    int64_t now = now_ms();
    if (g_log_t0 < 0) g_log_t0 = now;
    int64_t dt = now - g_log_t0;
    printf("[+%" PRId64 ".%03" PRId64 "] ", dt / 1000, dt % 1000);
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
static void load_hmac_key(void) {
    char buf[256];
    const char *ek = getenv("SPARK_REGISTRAR_HMAC_KEY");
    const char *kf = cfg.key_file[0] ? cfg.key_file : getenv("SPARK_REGISTRAR_KEY_FILE");
    if (kf && kf[0]) {
        if (read_trimmed_file(kf, buf, sizeof(buf))) die_usage("cannot read HMAC key file");
        set_raw_hmac_key(buf);
    } else if (ek && ek[0]) set_raw_hmac_key(ek);
    else if (!read_trimmed_file("/proc/sys/kernel/random/boot_id", buf, sizeof(buf)) ||
             !read_trimmed_file("/etc/machine-id", buf, sizeof(buf))) set_raw_hmac_key(buf);
    else die_usage("per-boot HMAC key unavailable");
}
static void append_fmt(char *out, size_t out_size, size_t *used, const char *fmt, ...) {
    if (out_size == 0 || *used >= out_size) return;
    size_t rem = out_size - *used;
    va_list ap;
    va_start(ap, fmt);
    int32_t n = vsnprintf(out + *used, rem, fmt, ap);
    va_end(ap);
    if (n >= 0) *used = ((size_t)n >= rem) ? (out_size - 1) : (*used + (size_t)n);
}
static void format_set(uint64_t mask, char *out, size_t out_size) {
    size_t used = 0;
    append_fmt(out, out_size, &used, "[");
    int32_t first = 1;
    for (int32_t r = 0; r < REG_MAX_MEMBERS && used + 16 < out_size; r++) {
        if (!(mask & (1ULL << r))) continue;
        append_fmt(out, out_size, &used, "%s%d", first ? "" : ",", r);
        first = 0;
    }
    append_fmt(out, out_size, &used, "]");
}
static int32_t parse_rank_token(const char **cursor) {
    const char *p = *cursor;
    if (*p < '0' || *p > '9') return -1;
    char *end = NULL;
    errno = 0;
    int64_t val = strtoll(p, &end, 10);
    int32_t tail_ok = (*end == '\0') || (*end == ',' && end[1]);
    if (errno != 0 || end == p || !tail_ok) return -1;
    if (val < 0 || val >= REG_MAX_MEMBERS) return -1;
    *cursor = (*end == ',') ? (end + 1) : end;
    return (int32_t)val;
}
static int32_t parse_rank_list(const char *csv, uint64_t *mask, int32_t *leader) {
    const char *p = csv;
    if (*p == '\0') return -1;
    while (*p) {
        int32_t val = parse_rank_token(&p);
        if (val < 0) return -1;
        *mask |= 1ULL << val;
        if (*leader < 0 || val < *leader) *leader = val;
    }
    return 0;
}
static int64_t parse_i64_arg(const char *s, int64_t lo, int64_t hi) {
    if (s == NULL || s[0] < '0' || s[0] > '9') die_usage("numeric flag malformed");
    char *end = NULL;
    errno = 0;
    int64_t v = strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end) die_usage("numeric flag malformed");
    if (v < lo || v > hi) die_usage("numeric flag out of range");
    return v;
}
static void parse_hosts_csv(const char *hosts_csv) {
    char csv_copy[4096];
    snprintf(csv_copy, sizeof(csv_copy), "%s", hosts_csv);
    char *save = NULL;
    for (char *tok = strtok_r(csv_copy, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        if (cfg.member_count >= REG_MAX_MEMBERS) die_usage("too many hosts (max 64)");
        if (cfg.port_base + cfg.member_count > 65535) die_usage("--port-base + host count exceeds 65535");
        snprintf(cfg.hosts[cfg.member_count], sizeof(cfg.hosts[0]), "%s", tok);
        cfg.ports[cfg.member_count] = cfg.port_base + cfg.member_count;
        cfg.member_count++;
    }
    if (cfg.member_count == 0 || cfg.rank >= cfg.member_count) die_usage("--rank outside launch table");
}
static void finalize_expected_set(const char *subset_csv) {
    cfg.expected_mask = 0;
    cfg.leader_rank = -1;
    if (subset_csv) {
        if (parse_rank_list(subset_csv, &cfg.expected_mask, &cfg.leader_rank)) {
            die_usage("--expect-subset malformed");
        }
        if (!(cfg.expected_mask & (1ULL << cfg.rank))) die_usage("--rank not in --expect-subset");
    } else {
        for (int32_t r = 0; r < cfg.member_count; r++) cfg.expected_mask |= 1ULL << r;
        cfg.leader_rank = 0;
    }
    for (int32_t r = 0; r < cfg.member_count; r++) cfg.is_expected[r] = (int32_t)((cfg.expected_mask >> r) & 1ULL);
}
static int32_t consume_flag(const char *a, const char *v, const char **h, const char **s, int32_t *rset) {
    int64_t hi = INT64_MAX / 2;
    if (!strcmp(a, "--rank")) {
        cfg.rank = (int32_t)parse_i64_arg(v, 0, REG_MAX_MEMBERS - 1);
        *rset = 1;
    } else if (!strcmp(a, "--hosts")) *h = v;
    else if (!strcmp(a, "--expect-subset")) *s = v;
    else if (!strcmp(a, "--port-base")) cfg.port_base = (int32_t)parse_i64_arg(v, 1, 65535);
    else if (!strcmp(a, "--timeout-ms")) cfg.timeout_ms = parse_i64_arg(v, 1, hi);
    else if (!strcmp(a, "--announce-ms")) cfg.announce_ms = parse_i64_arg(v, 1, hi);
    else if (!strcmp(a, "--term-wait-ms")) cfg.term_wait_ms = parse_i64_arg(v, 0, hi);
    else if (!strcmp(a, "--deployment-cwd")) snprintf(cfg.deployment_cwd, sizeof(cfg.deployment_cwd), "%s", v);
    else if (!strcmp(a, "--daemon-name")) snprintf(cfg.daemon_name, sizeof(cfg.daemon_name), "%s", v);
    else if (!strcmp(a, "--bind")) snprintf(cfg.bind_host, sizeof(cfg.bind_host), "%s", v);
    else if (!strcmp(a, "--hmac-key-file")) snprintf(cfg.key_file, sizeof(cfg.key_file), "%s", v);
    else return 0;
    return 1;
}
static void parse_args(int32_t argc, char **argv) {
    const char *hosts_csv = NULL, *subset_csv = NULL;
    int32_t rank_set = 0;
    cfg.port_base = 22480;
    cfg.timeout_ms = 120000;
    cfg.announce_ms = 250;
    cfg.term_wait_ms = 15000;
    snprintf(cfg.daemon_name, sizeof(cfg.daemon_name), "sparkpipe_model_residentd");
    const char *eb = getenv("SPARK_REGISTRAR_BIND");
    if (eb && eb[0]) snprintf(cfg.bind_host, sizeof(cfg.bind_host), "%s", eb);
    for (int32_t i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--allow-wildcard-bind")) {
            cfg.allow_wildcard = 1;
            continue;
        }
        if (i + 1 >= argc) die_usage(argv[i]);
        const char *a = argv[i];
        const char *v = argv[++i];
        if (!consume_flag(a, v, &hosts_csv, &subset_csv, &rank_set)) die_usage(a);
    }
    if (!rank_set || hosts_csv == NULL) die_usage("--rank and --hosts are required");
    parse_hosts_csv(hosts_csv);
    finalize_expected_set(subset_csv);
}
static int32_t set_nonblocking(int32_t fd) {
    int32_t flags = fcntl(fd, F_GETFL, 0);
    return flags < 0 ? -1 : fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}
static void open_listen(void) {
    const char *target = cfg.bind_host[0] ? cfg.bind_host : cfg.hosts[cfg.rank];
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char port_text[16];
    snprintf(port_text, sizeof(port_text), "%d", cfg.ports[cfg.rank]);
    if (getaddrinfo(target, port_text, &hints, &res) != 0 || res == NULL) die_usage("cannot resolve bind address");
    struct sockaddr_in addr;
    memcpy(&addr, res->ai_addr, sizeof(addr));
    freeaddrinfo(res);
    if (!cfg.allow_wildcard && ntohl(addr.sin_addr.s_addr) == INADDR_ANY) die_usage("wildcard 0.0.0.0 bind refused");
    st.listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (st.listen_fd < 0) exit(2);
    int32_t one = 1;
    setsockopt(st.listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(st.listen_fd, (struct sockaddr *)&addr, sizeof(addr))) {
        log_line("fatal bind port=%d errno=%d", cfg.ports[cfg.rank], errno);
        exit(2);
    }
    if (listen(st.listen_fd, 64)) exit(2);
    (void)set_nonblocking(st.listen_fd);
}
static conn *conn_slot(void) {
    for (int32_t i = 0; i < REG_MAX_CONNS; i++) {
        if (st.conns[i].fd < 0) return &st.conns[i];
    }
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
static void sign_and_frame(const char *payload, char *out, size_t out_size) {
    char mac[65];
    hmac_blake2s_hex(payload, strlen(payload), mac);
    snprintf(out, out_size, "%s %s\n", payload, mac);
}
static void compose_announce(char *out, size_t out_size) {
    char payload[192];
    snprintf(payload, sizeof(payload), "SPGA %d %016" PRIx64 " %d %d",
             cfg.rank, st.my_view, st.my_stale_pid, st.my_stale_immune);
    sign_and_frame(payload, out, out_size);
}
static void log_peer_transition(int32_t r, int32_t seen, uint64_t ov, pid_t op, int32_t oi) {
    char text[512];
    if (!seen) {
        format_set(st.peer_view[r], text, sizeof(text));
        log_line("peer_seen rank=%d peer=%d view=%s stale=%d",
                 cfg.rank, r, text, st.peer_stale[r]);
        return;
    }
    if (ov != st.peer_view[r]) {
        format_set(st.peer_view[r], text, sizeof(text));
        log_line("peer_view rank=%d peer=%d now=%s", cfg.rank, r, text);
    }
    if (op != st.peer_stale[r] || oi != st.peer_immune[r]) {
        log_line("peer_stale rank=%d peer=%d pid=%d  immune=%d",
                 cfg.rank, r, st.peer_stale[r], st.peer_immune[r]);
    }
}
static void merge_announce(int32_t rank, uint64_t view, pid_t stale_pid, int32_t immune) {
    if (rank < 0 || rank >= cfg.member_count) return;
    if (!cfg.is_expected[rank]) {
        if (!(st.unexpected_seen & (1ULL << rank))) {
            st.unexpected_seen |= 1ULL << rank;
            log_line("unexpected_announce rank=%d from_rank=%d not_in_expected=1", cfg.rank, rank);
        }
        return;
    }
    if (rank == cfg.rank) return;
    uint64_t ov = st.peer_view[rank];
    pid_t op = st.peer_stale[rank];
    int32_t oi = st.peer_immune[rank];
    int32_t seen = st.peer_seen[rank];
    st.peer_view[rank] = view;
    st.peer_seen[rank] = 1;
    st.peer_stale[rank] = stale_pid;
    st.peer_immune[rank] = immune;
    log_peer_transition(rank, seen, ov, op, oi);
    if (!(st.my_view & (1ULL << rank))) {
        st.my_view |= 1ULL << rank;
        char text[512];
        format_set(st.my_view, text, sizeof(text));
        log_line("view rank=%d now=%s", cfg.rank, text);
    }
}
static int32_t parse_tok_u64(const char **p, int32_t base, uint64_t *out, int32_t is_signed) {
    while (**p == ' ') (*p)++;
    if (**p == '\0') return -1;
    char *end = NULL;
    errno = 0;
    uint64_t v = is_signed ? (uint64_t)strtoll(*p, &end, base) : strtoull(*p, &end, base);
    if (errno != 0 || end == *p || (*end != ' ' && *end)) return -1;
    *out = v;
    *p = end;
    return 0;
}
static void handle_verified_payload(const char *payload) {
    if (!strncmp(payload, "SPGA ", 5)) {
        const char *p = payload + 5;
        uint64_t rk = 0, vw = 0, pd = 0, im = 0;
        int32_t ok = (!parse_tok_u64(&p, 10, &rk, 1) && !parse_tok_u64(&p, 16, &vw, 0));
        if (ok && !parse_tok_u64(&p, 10, &pd, 1) && !parse_tok_u64(&p, 10, &im, 1) && *p == '\0') {
            merge_announce((int32_t)(int64_t)rk, vw, (pid_t)(int64_t)pd, (int32_t)(int64_t)im);
        }
        return;
    }
    if (!strncmp(payload, "SPGG ", 5)) {
        const char *p = payload + 5;
        uint64_t from = 0;
        if (!parse_tok_u64(&p, 10, &from, 1) && *p == '\0' && !st.go_received) {
            st.go_received = 1;
            st.go_from = (int32_t)(int64_t)from;
        }
    }
}
static void parse_line(const char *line) {
    const char *sp = strrchr(line, ' ');
    size_t plen = (sp && sp > line) ? (size_t)(sp - line) : 0;
    if (plen == 0 || plen >= 224 || strlen(sp + 1) != 64) {
        if (!st.auth_reject_logged) {
            st.auth_reject_logged = 1;
            log_line("auth_reject rank=%d reason=missing_hmac", cfg.rank);
        }
        return;
    }
    char mac[65];
    hmac_blake2s_hex(line, plen, mac);
    if (!verify_mac_ct(sp + 1, mac)) {
        if (!st.auth_reject_logged) {
            st.auth_reject_logged = 1;
            log_line("auth_reject rank=%d reason=invalid_hmac", cfg.rank);
        }
        return;
    }
    char payload[224];
    memcpy(payload, line, plen);
    payload[plen] = '\0';
    handle_verified_payload(payload);
}
static int32_t dial_peer(int32_t peer_rank, int64_t deadline_ms, conn *c) {
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char port_text[16];
    snprintf(port_text, sizeof(port_text), "%d", cfg.ports[peer_rank]);
    if (getaddrinfo(cfg.hosts[peer_rank], port_text, &hints, &res) != 0 || res == NULL) return -1;
    int32_t fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) {
        freeaddrinfo(res);
        return -1;
    }
    (void)set_nonblocking(fd);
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
static int32_t proc_is_zombie(pid_t pid) {
    char path[64];
    char line[1024];
    snprintf(path, sizeof(path), "/proc/%d/stat", pid);
    FILE *f = fopen(path, "r");
    if (f == NULL) return 1;
    char state = 'R';
    if (fgets(line, sizeof(line), f)) {
        char *cp = strrchr(line, ')');
        if (cp && cp[1] && cp[2]) state = cp[2];
    }
    fclose(f);
    return state == 'Z' ? 1 : 0;
}
static int32_t proc_alive_and_matching(pid_t pid) {
    if (cfg.deployment_cwd[0] == '\0' || proc_is_zombie(pid)) return 0;
    char path[64];
    char link[PATH_MAX];
    snprintf(path, sizeof(path), "/proc/%d/exe", pid);
    ssize_t n = readlink(path, link, sizeof(link) - 1);
    if (n < 0) return 0;
    link[n] = '\0';
    const char *base = strrchr(link, '/');
    if (strcmp(base ? (base + 1) : link, cfg.daemon_name) != 0) return 0;
    snprintf(path, sizeof(path), "/proc/%d/cwd", pid);
    n = readlink(path, link, sizeof(link) - 1);
    if (n < 0) return 0;
    link[n] = '\0';
    return !strcmp(link, cfg.deployment_cwd) ? 1 : 0;
}
static pid_t parse_proc_pid(const char *name) {
    if (name[0] < '0' || name[0] > '9') return 0;
    char *pend = NULL;
    errno = 0;
    int64_t pv = strtoll(name, &pend, 10);
    if (errno != 0 || pend == name || *pend) return 0;
    return (pv > 0 && pv <= INT32_MAX) ? (pid_t)pv : 0;
}
static int32_t collect_matching_pids(pid_t *found) {
    DIR *dir = opendir("/proc");
    if (dir == NULL) return 0;
    int32_t count = 0;
    for (;;) {
        struct dirent *de = readdir(dir);
        if (de == NULL) break;
        pid_t pid = parse_proc_pid(de->d_name);
        if (pid > 0 && pid != getpid() && proc_alive_and_matching(pid) && count < REG_MAX_STALE) found[count++] = pid;
    }
    closedir(dir);
    return count;
}
static void register_new_stale(pid_t pid, int64_t now) {
    for (int32_t j = 0; j < st.stale_count; j++) {
        if (st.stale[j].pid == pid) return;
    }
    if (st.stale_count >= REG_MAX_STALE) return;
    stale_entry *e = &st.stale[st.stale_count++];
    e->pid = pid;
    e->immune = 0;
    e->immune_logged = 0;
    e->term_deadline_ms = now + cfg.term_wait_ms;
    log_line("stale rank=%d pid=%d  cwd=%s daemon=%s",
             cfg.rank, pid, cfg.deployment_cwd, cfg.daemon_name);
    log_line("stale_term rank=%d pid=%d  sent=%d",
             cfg.rank, pid, !kill(pid, SIGTERM));
}
static void stale_scan(int64_t now) {
    if (cfg.deployment_cwd[0] == '\0') return;
    pid_t found[REG_MAX_STALE];
    int32_t found_count = collect_matching_pids(found);
    for (int32_t i = 0; i < found_count; i++) register_new_stale(found[i], now);
    for (int32_t j = st.stale_count - 1; j >= 0; j--) {
        if (!proc_alive_and_matching(st.stale[j].pid)) {
            log_line("stale_clear rank=%d pid=%" PRId64, cfg.rank, (int32_t)st.stale[j].pid);
            size_t tail = (size_t)(st.stale_count - j - 1);
            memmove(&st.stale[j], &st.stale[j + 1], sizeof(stale_entry) * tail);
            st.stale_count--;
        } else if (now >= st.stale[j].term_deadline_ms) {
            st.stale[j].immune = 1;
            if (!st.stale[j].immune_logged) {
                st.stale[j].immune_logged = 1;
                log_line("stale_immune rank=%d pid=%d  term_wait_ms=%" PRId64
                         " action=operator_required",
                         cfg.rank, (int32_t)st.stale[j].pid, cfg.term_wait_ms);
            }
        }
    }
    st.my_stale_pid = st.stale_count > 0 ? st.stale[0].pid : 0;
    st.my_stale_immune = 0;
    for (int32_t j = 0; j < st.stale_count; j++) {
        if (st.stale[j].immune) st.my_stale_immune = 1;
    }
}
static int32_t three_levels_met(void) {
    if (st.my_view != cfg.expected_mask || st.my_stale_pid != 0) return 0;
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        if (!st.peer_seen[r] || st.peer_view[r] != cfg.expected_mask || st.peer_stale[r] != 0) return 0;
    }
    return 1;
}
static int32_t poll_writable_until(int32_t fd, int64_t deadline_ms) {
    int64_t rem = deadline_ms - now_ms();
    if (rem <= 0) return -1;
    struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
    if (poll(&pfd, 1, rem) <= 0) return -1;
    return ((pfd.revents & POLLOUT) != 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0) ? 0 : -1;
}
static int32_t write_all_fd(int32_t fd, const char *buf, size_t len, int64_t deadline_ms) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n > 0) {
            sent += n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && !poll_writable_until(fd, deadline_ms)) continue;
        return -1;
    }
    return 0;
}
static int32_t send_go_once(int32_t peer_rank, int64_t deadline_ms) {
    if ((st.go_sent & (1ULL << peer_rank)) != 0) return 0;
    conn *c = conn_slot();
    if (c == NULL || dial_peer(peer_rank, deadline_ms, c)) return -1;
    char payload[64];
    char msg[REG_MSG_MAX];
    snprintf(payload, sizeof(payload), "SPGG %d", cfg.rank);
    sign_and_frame(payload, msg, sizeof(msg));
    int32_t err = 0;
    socklen_t elen = sizeof(err);
    int32_t ok = (!poll_writable_until(c->fd, deadline_ms) &&
                  !getsockopt(c->fd, SOL_SOCKET, SO_ERROR, &err, &elen) && err == 0);
    if (!ok || write_all_fd(c->fd, msg, strlen(msg), deadline_ms)) {
        conn_close(c);
        return -1;
    }
    st.go_sent |= 1ULL << peer_rank;
    conn_close(c);
    return 0;
}
static int32_t relay_go_pass(int64_t t) {
    int32_t sent = 0;
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (cfg.is_expected[r] && r != cfg.rank && (st.go_sent & (1ULL << r)) == 0) {
            if (!send_go_once(r, t + 300)) sent++;
        }
    }
    return sent;
}
static void go_relay(int64_t now) {
    int32_t sent = 0, need = 0;
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (cfg.is_expected[r] && r != cfg.rank) need++;
    }
    for (int32_t a = 0; a < 3 && sent < need; a++) sent += relay_go_pass(a == 0 ? now : now_ms());
    log_line("relay_go rank=%d sent=%d members=%d", cfg.rank, sent, cfg.member_count);
}
static void append_partial_views(char *line, size_t cap, size_t *used) {
    char set_text[512];
    int32_t partial = 0;
    append_fmt(line, cap, used, "PARTIAL-VIEW:");
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank || !st.peer_seen[r]) continue;
        if (st.peer_view[r] == cfg.expected_mask) continue;
        format_set(st.peer_view[r], set_text, sizeof(set_text));
        append_fmt(line, cap, used, " %d->%s", r, set_text);
        partial = 1;
    }
    if (!partial) append_fmt(line, cap, used, " none");
}
static void append_stale_diff(char *line, size_t cap, size_t *used, int32_t want_imm) {
    int32_t listed = 0;
    append_fmt(line, cap, used, want_imm ? " STALE-IMMUNE:" : " STALE:");
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || (r != cfg.rank && !st.peer_seen[r])) continue;
        int64_t sp = (r == cfg.rank) ? st.my_stale_pid : st.peer_stale[r];
        int32_t im = (r == cfg.rank) ? st.my_stale_immune : st.peer_immune[r];
        if (sp && im == want_imm) {
            append_fmt(line, cap, used, " %d->%d", r, sp);
            listed = 1;
        }
    }
    if (!listed) append_fmt(line, cap, used, " none");
}
static void print_fail_summary(int64_t elapsed, int32_t go_wait) {
    int32_t exp_cnt = 0, view_cnt = 0, peer_views = 0;
    int32_t stale_clear = st.my_stale_pid == 0 ? 1 : 0;
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r]) continue;
        exp_cnt++;
        if ((st.my_view & (1ULL << r)) != 0) view_cnt++;
        int32_t full = (r == cfg.rank) ? (st.my_view == cfg.expected_mask)
                                       : (st.peer_seen[r] && st.peer_view[r] == cfg.expected_mask);
        if (full) peer_views++;
        if (r != cfg.rank && st.peer_seen[r] && st.peer_stale[r] == 0) stale_clear++;
    }
    log_prefix();
    printf("REGISTRAR FAIL rank=%d host=%s after_ms=%" PRId64 " view=%d/%d peer_views=%d/%d "
           "stale_clear=%d/%d go_wait=%d\n",
           cfg.rank, cfg.hosts[cfg.rank], elapsed, view_cnt, exp_cnt,
           peer_views, exp_cnt, stale_clear, exp_cnt, go_wait);
    fflush(stdout);
}
static void fail_loud(int64_t elapsed, int32_t go_wait) {
    print_fail_summary(elapsed, go_wait);
    char line[2048];
    char set_text[512];
    size_t used = 0;
    append_fmt(line, sizeof(line), &used, "FAIL_DIFF rank=%d ", cfg.rank);
    uint64_t missing = cfg.expected_mask & ~st.my_view;
    if (missing != 0) {
        format_set(missing, set_text, sizeof(set_text));
        append_fmt(line, sizeof(line), &used, "MISSING: %s ", set_text);
    }
    append_partial_views(line, sizeof(line), &used);
    append_stale_diff(line, sizeof(line), &used, 0);
    append_stale_diff(line, sizeof(line), &used, 1);
    log_prefix();
    printf("REGISTRAR %s\n", line);
    fflush(stdout);
}
static void init_registrar(int32_t argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    parse_args(argc, argv);
    load_hmac_key();
    memset(&st, 0, sizeof(st));
    st.listen_fd = -1;
    for (int32_t i = 0; i < REG_MAX_CONNS; i++) st.conns[i].fd = -1;
    open_listen();
    if (cfg.deployment_cwd[0]) {
        DIR *procd = opendir("/proc");
        if (procd == NULL) exit(2);
        closedir(procd);
    }
    st.my_view = 1ULL << cfg.rank;
    char members_text[1024];
    format_set(cfg.expected_mask, members_text, sizeof(members_text));
    const char *cs = cfg.deployment_cwd[0] ? "enabled" : "disabled";
    log_line("start rank=%d host=%s port=%d leader=%d expected=%s deployment_cwd=%s daemon=%s "
             "cleanslate=%s announce_ms=%" PRId64 " timeout_ms=%" PRId64 " term_wait_ms=%" PRId64,
             cfg.rank, cfg.hosts[cfg.rank], cfg.ports[cfg.rank], cfg.leader_rank, members_text,
             cfg.deployment_cwd, cfg.daemon_name, cs,
             cfg.announce_ms, cfg.timeout_ms, cfg.term_wait_ms);
}
static void dial_missing_peers(int64_t now) {
    for (int32_t r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        int32_t live = 0;
        for (int32_t i = 0; i < REG_MAX_CONNS; i++) {
            if (st.conns[i].fd >= 0 && st.conns[i].is_client && st.conns[i].peer == r) {
                live = 1;
                break;
            }
        }
        conn *c = live ? NULL : conn_slot();
        if (c) (void)dial_peer(r, now + 750, c);
    }
}
static int32_t check_ready_or_exit(int64_t now, int64_t elapsed) {
    const char *cs = cfg.deployment_cwd[0] ? "enabled" : "disabled";
    if (!st.go_received && three_levels_met()) {
        if (cfg.rank == cfg.leader_rank) {
            char text[512];
            format_set(cfg.expected_mask, text, sizeof(text));
            log_line("GO rank=%d leader=%d levels=3/3 cleanslate=%s expected=%s",
                     cfg.rank, cfg.leader_rank, cs, text);
            go_relay(now);
            log_line("exit rank=%d status=0", cfg.rank);
            return 0;
        }
        if (!st.ready_logged) {
            st.ready_logged = 1;
            log_line("ready rank=%d levels=3/3 cleanslate=%s waiting_go leader=%d",
                     cfg.rank, cs, cfg.leader_rank);
        }
    }
    if (st.go_received) {
        log_line("GO rank=%d by=%d", cfg.rank, st.go_from);
        go_relay(now);
        log_line("exit rank=%d status=0", cfg.rank);
        return 0;
    }
    if (elapsed >= cfg.timeout_ms) {
        fail_loud(elapsed, st.ready_logged);
        log_line("exit rank=%d status=1", cfg.rank);
        return 1;
    }
    return -1;
}
static void client_send_announce(conn *c) {
    int32_t err = 0;
    socklen_t elen = sizeof(err);
    getsockopt(c->fd, SOL_SOCKET, SO_ERROR, &err, &elen);
    char msg[REG_MSG_MAX];
    compose_announce(msg, sizeof(msg));
    if (err != 0 || write_all_fd(c->fd, msg, strlen(msg), now_ms() + 300)) {
        conn_close(c);
        return;
    }
    c->sent_announce = 1;
    c->len = 0;
    c->deadline_ms = now_ms() + 750;
}
static void read_conn_line(conn *c, int32_t is_server) {
    char chunk[REG_MSG_MAX];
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
    memcpy(c->buf + c->len, chunk, r);
    c->len += r;
    c->buf[c->len] = '\0';
    char *nl = strchr(c->buf, '\n');
    if (nl) {
        *nl = '\0';
        parse_line(c->buf);
        if (is_server) {
            char reply[REG_MSG_MAX];
            compose_announce(reply, sizeof(reply));
            (void)write_all_fd(c->fd, reply, strlen(reply), now_ms() + 300);
        }
        conn_close(c);
    } else if (c->len >= sizeof(c->buf) - 1) {
        conn_close(c);
    }
}
static void handle_conn_event(conn *c, int16_t re) {
    if (c->fd < 0) return;
    if ((re & (POLLERR | POLLNVAL)) != 0) {
        conn_close(c);
        return;
    }
    if (c->is_client) {
        if ((re & POLLOUT) != 0 && !c->sent_announce) client_send_announce(c);
        else if ((re & POLLIN) != 0 && c->sent_announce) read_conn_line(c, 0);
        else if ((re & POLLHUP) != 0) {
            if (c->sent_announce && c->len > 0) {
                c->buf[c->len] = '\0';
                parse_line(c->buf);
            }
            conn_close(c);
        }
        return;
    }
    if ((re & POLLIN) != 0) read_conn_line(c, 1);
    else if ((re & POLLHUP) != 0) conn_close(c);
}
static void accept_new_conns(void) {
    for (;;) {
        int32_t fd = accept(st.listen_fd, NULL, NULL);
        if (fd < 0) break;
        (void)set_nonblocking(fd);
        int32_t one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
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
    struct pollfd pfds[REG_MAX_CONNS + 1];
    conn *mapping[REG_MAX_CONNS + 1];
    int32_t n = 0;
    pfds[n++] = (struct pollfd){ .fd = st.listen_fd, .events = POLLIN, .revents = 0 };
    for (int32_t i = 0; i < REG_MAX_CONNS; i++) {
        conn *c = &st.conns[i];
        if (c->fd < 0) continue;
        if (now >= c->deadline_ms) {
            conn_close(c);
            continue;
        }
        int16_t ev = (c->is_client && !c->sent_announce) ? POLLOUT : POLLIN;
        pfds[n] = (struct pollfd){
            .fd = c->fd,
            .events = (int16_t)(ev | POLLHUP | POLLERR | POLLNVAL),
            .revents = 0
        };
        mapping[n++] = c;
    }
    int64_t wait = next_announce - now;
    if (wait > 50) wait = 50;
    if (wait < 0) wait = 0;
    if (poll(pfds, n, wait) < 0 && errno != EINTR) log_line("poll_error errno=%d", errno);
    for (int32_t i = 1; i < n; i++) handle_conn_event(mapping[i], pfds[i].revents);
    if ((pfds[0].revents & POLLIN) != 0) accept_new_conns();
}
int main(int argc, char **argv) {
    init_registrar(argc, argv);
    int64_t t0 = now_ms();
    int64_t next_announce = 0, last_stale_scan = -1000000;
    for (;;) {
        int64_t now = now_ms();
        if (now - last_stale_scan >= cfg.announce_ms) {
            stale_scan(now);
            last_stale_scan = now;
        }
        if (now >= next_announce) {
            next_announce = now + cfg.announce_ms;
            dial_missing_peers(now);
        }
        int32_t exit_code = check_ready_or_exit(now, now - t0);
        if (exit_code >= 0) return exit_code;
        poll_step(now, next_announce);
    }
}
