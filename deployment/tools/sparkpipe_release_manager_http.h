#ifndef SPARKPIPE_RELEASE_MANAGER_HTTP_H
#define SPARKPIPE_RELEASE_MANAGER_HTTP_H

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_release.h"
#include "spark_filesystem.h"
#include "runtime/net.h"

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

#ifndef AT_SYMLINK_NOFOLLOW
#define AT_SYMLINK_NOFOLLOW 0x100
#endif

#define SPARK_RELEASE_MANAGER_BUFFER_BYTES 65536u
#define SPARK_RELEASE_MANAGER_DEFAULT_PORT 55420u
#define SPARK_RELEASE_MANAGER_MAX_URL_BYTES 4096u
#define SPARK_RELEASE_MANAGER_HTTP_HEADER_BYTES 4096u
#define SPARK_RELEASE_MANAGER_COMMAND_LINE_BYTES 8192u
#define SPARK_RELEASE_MANAGER_AGENT_IDLE_SLEEP_MS 1000u
#define SPARK_RELEASE_MANAGER_HTTP_TIMEOUT_MS 15000u
#define SPARK_RELEASE_MANAGER_MAX_MANIFEST_BYTES (16ull * 1024ull * 1024ull)
#define SPARK_RELEASE_MANAGER_MAX_UNSPEC_FILE_BYTES (256ull * 1024ull * 1024ull)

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

static uint32_t rm_http_timeout_ms(void) {
    const char *env = getenv("SPARKPIPE_RELEASE_HTTP_TIMEOUT_MS");
    uint32_t ms = 0u;
    if (env != 0 && SparkNetParseU32(env, &ms) == 0 && ms >= 10u && ms <= 300000u) {
        return ms;
    }
    return SPARK_RELEASE_MANAGER_HTTP_TIMEOUT_MS;
}

static const char kRmHttpHdrEnd[] = "\r\n\r\n";
static const char kRmHttp10Ok[] = "HTTP/1.0 200";
static const char kRmHttp11Ok[] = "HTTP/1.1 200";
static const char kRmHttpScheme[] = "http" ":" "/" "/";

typedef struct SparkReleaseManagerUrl {
    char host[512];
    char path[2048];
    uint32_t port;
} SparkReleaseManagerUrl;

static int32_t rm_has_ctl_chars(const char *text, size_t len) {
    size_t idx;
    for (idx = 0u; idx < len; ++idx) {
        uint8_t ch = (uint8_t)text[idx];
        if (ch <= 0x20u || ch == 0x7Fu) {
            return 1;
        }
    }
    return 0;
}

static SparkStatus rm_parse_host_port(const char *host_start, const char *host_end, SparkReleaseManagerUrl *out) {
    const char *colon = memchr(host_start, ':', (size_t)(host_end - host_start));
    uint32_t host_bytes = (uint32_t)(host_end - host_start);
    if (colon != 0) {
        char port_text[32];
        uint32_t port_bytes = (uint32_t)(host_end - colon - 1);
        uint32_t port = 0u;
        host_bytes = (uint32_t)(colon - host_start);
        if (port_bytes == 0u || port_bytes >= sizeof(port_text)) {
            return SPARK_STATUS_INVALID_ARGUMENT;
        }
        memcpy(port_text, colon + 1u, port_bytes);
        port_text[port_bytes] = '\0';
        if (SparkNetParseU32(port_text, &port) != 0 || port == 0u || port > 65535u) {
            return SPARK_STATUS_INVALID_ARGUMENT;
        }
        out->port = port;
    }
    if (host_bytes == 0u || host_bytes >= sizeof(out->host)) {
        return host_bytes == 0u ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (rm_has_ctl_chars(host_start, host_bytes)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memcpy(out->host, host_start, host_bytes);
    out->host[host_bytes] = '\0';
    return SPARK_STATUS_OK;
}

static SparkStatus rm_parse_url(const char *url, SparkReleaseManagerUrl *out) {
    size_t scheme_len = sizeof(kRmHttpScheme) - 1u;
    const char *cursor;
    const char *path_start;
    const char *host_end;
    if (url == 0 || out == 0 || strncmp(url, kRmHttpScheme, scheme_len) != 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(out, 0, sizeof(*out));
    out->port = SPARK_RELEASE_MANAGER_DEFAULT_PORT;
    cursor = url + scheme_len;
    path_start = strchr(cursor, '/');
    if (path_start == 0) {
        host_end = url + strlen(url);
        SparkCopyString(out->path, sizeof(out->path), "/");
    } else {
        size_t path_len = strlen(path_start);
        host_end = path_start;
        if (path_len >= sizeof(out->path)) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        if (rm_has_ctl_chars(path_start, path_len)) {
            return SPARK_STATUS_INVALID_ARGUMENT;
        }
        memcpy(out->path, path_start, path_len + 1u);
    }
    return rm_parse_host_port(cursor, host_end, out);
}

static uint32_t rm_url_is_manifest(const char *path) {
    static const char kManifest[] = "sparkpipe.json";
    size_t plen;
    size_t mlen = sizeof(kManifest) - 1u;
    if (path == 0) {
        return 0u;
    }
    plen = strlen(path);
    if (plen < mlen || strcmp(path + plen - mlen, kManifest) != 0) {
        return 0u;
    }
    return (plen == mlen || path[plen - mlen - 1u] == '/') ? 1u : 0u;
}

static SparkStatus rm_build_url_path(const SparkReleaseManagerUrl *base, const char *rel,
    char *path, uint32_t cap) {
    const char *bp;
    int32_t wr;
    if (base == 0 || rel == 0 || path == 0 || cap == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    bp = base->path[0] == '\0' ? "/" : base->path;
    if (rm_url_is_manifest(bp) != 0u) {
        const char *slash = strrchr(bp, '/');
        if (strcmp(rel, "sparkpipe.json") == 0) {
            wr = snprintf(path, cap, "%s", bp);
        } else if (slash == 0 || slash == bp) {
            wr = snprintf(path, cap, "/%s", rel);
        } else {
            wr = snprintf(path, cap, "%.*s/%s", (int32_t)(slash - bp), bp, rel);
        }
    } else if (bp[strlen(bp) - 1u] == '/') {
        wr = snprintf(path, cap, "%s%s", bp, rel);
    } else {
        wr = snprintf(path, cap, "%s/%s", bp, rel);
    }
    return (wr < 0 || (uint32_t)wr >= cap) ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_OK;
}

static SparkStatus rm_set_sock_timeouts(int32_t fd, uint32_t timeout_ms) {
    struct timeval tv;
    tv.tv_sec = (time_t)(timeout_ms / 1000u);
    tv.tv_usec = (suseconds_t)((timeout_ms % 1000u) * 1000u);
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0 ||
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static int32_t rm_poll_connect_done(int32_t fd, uint32_t timeout_ms) {
    uint64_t deadline = rm_monotonic_ms() + timeout_ms;
    for (;;) {
        struct pollfd pfd;
        uint64_t now = rm_monotonic_ms();
        int32_t wait_ms;
        int32_t prc;
        if (now >= deadline) {
            return -1;
        }
        wait_ms = (int32_t)((deadline - now) > (uint64_t)INT32_MAX ? (uint64_t)INT32_MAX : (deadline - now));
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        prc = (int32_t)poll(&pfd, 1u, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (prc == 0) {
            return -1;
        }
        {
            int32_t so_err = 0;
            socklen_t slen = (socklen_t)sizeof(so_err);
            return (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) ? 0 : -1;
        }
    }
}

static int32_t rm_connect_addr_timed(const struct addrinfo *cur, uint32_t timeout_ms) {
    int32_t fd = (int32_t)socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol);
    int32_t fl;
    if (fd < 0) {
        return -1;
    }
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    fl = (int32_t)fcntl(fd, F_GETFL, 0);
    if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0) {
        close(fd);
        return -1;
    }
    if (connect(fd, cur->ai_addr, cur->ai_addrlen) != 0) {
        if (errno != EINPROGRESS || rm_poll_connect_done(fd, timeout_ms) != 0) {
            close(fd);
            return -1;
        }
    }
    if (fcntl(fd, F_SETFL, fl) != 0 || rm_set_sock_timeouts(fd, timeout_ms) != SPARK_STATUS_OK) {
        close(fd);
        return -1;
    }
    return fd;
}

static int32_t rm_connect_tcp(const char *host, uint32_t port) {
    struct addrinfo hints;
    struct addrinfo *res = 0;
    struct addrinfo *cur;
    char svc[32];
    uint32_t timeout_ms = rm_http_timeout_ms();
    int32_t fd = -1;
    memset(&hints, 0, sizeof(hints));
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    snprintf(svc, sizeof(svc), "%u", port);
    if (getaddrinfo(host, svc, &hints, &res) != 0) {
        return -1;
    }
    for (cur = res; cur != 0; cur = cur->ai_next) {
        fd = rm_connect_addr_timed(cur, timeout_ms);
        if (fd >= 0) {
            break;
        }
    }
    freeaddrinfo(res);
    return fd;
}

static SparkStatus rm_send_all(int32_t fd, const void *data, size_t bytes) {
    const uint8_t *cur = (const uint8_t *)data;
    size_t rem = bytes;
    while (rem != 0u) {
        ssize_t wr = send(fd, cur, rem, 0);
        if (wr <= 0) {
            if (wr < 0 && errno == EINTR) {
                continue;
            }
            return SPARK_STATUS_IO_ERROR;
        }
        cur += (size_t)wr;
        rem -= (size_t)wr;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rm_write_fd_all(int32_t fd, const uint8_t *data, size_t bytes) {
    size_t off = 0u;
    while (off < bytes) {
        ssize_t wr = write(fd, data + off, bytes - off);
        if (wr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return SPARK_STATUS_IO_ERROR;
        }
        if (wr == 0) {
            return SPARK_STATUS_IO_ERROR;
        }
        off += (size_t)wr;
    }
    return SPARK_STATUS_OK;
}

static uint32_t rm_ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (uint32_t)(c - 'A' + 'a') : (uint32_t)(uint8_t)c;
}

static SparkStatus rm_parse_cl_value(const char *p, uint64_t *val_out) {
    uint64_t val = 0u;
    uint32_t digits = 0u;
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    while (*p >= '0' && *p <= '9') {
        uint64_t d = (uint64_t)(*p - '0');
        if (val > (UINT64_MAX - d) / 10u) {
            return SPARK_STATUS_PARSE_ERROR;
        }
        val = val * 10u + d;
        digits++;
        p++;
    }
    while (*p == ' ' || *p == '\t' || *p == '\r') {
        p++;
    }
    if (digits == 0u || (*p != '\n' && *p != '\0')) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    *val_out = val;
    return SPARK_STATUS_OK;
}

static SparkStatus rm_parse_content_len(const char *hdr, uint32_t hdr_bytes,
    uint32_t *has_len, uint64_t *len_out) {
    static const char kPrefix[] = "content-length:";
    size_t plen = sizeof(kPrefix) - 1u;
    const char *line;
    if (memchr(hdr, '\0', hdr_bytes) != 0) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    *has_len = 0u;
    *len_out = 0u;
    line = strchr(hdr, '\n');
    while (line != 0 && *line != '\0') {
        size_t idx = 0u;
        line++;
        while (idx < plen && line[idx] != '\0' && rm_ascii_lower(line[idx]) == (uint32_t)kPrefix[idx]) {
            idx++;
        }
        if (idx == plen) {
            uint64_t val = 0u;
            if (rm_parse_cl_value(line + plen, &val) != SPARK_STATUS_OK) {
                return SPARK_STATUS_PARSE_ERROR;
            }
            if (*has_len != 0u && *len_out != val) {
                return SPARK_STATUS_PARSE_ERROR;
            }
            *has_len = 1u;
            *len_out = val;
        }
        line = strchr(line, '\n');
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rm_open_staged_temp(const char *out_path, int32_t *dir_fd_out,
    int32_t *tmp_fd_out, char *tmp_name, char *base_name) {
    static uint64_t rm_seq;
    char dir_path[SPARK_RELEASE_MAX_PATH_BYTES];
    const char *slash = strrchr(out_path, '/');
    struct stat dir_st;
    struct stat dst_st;
    uint64_t seq = __atomic_add_fetch(&rm_seq, 1u, __ATOMIC_RELAXED);
    int32_t dir_fd;
    int32_t tmp_fd;
    if (slash == 0) {
        SparkCopyString(dir_path, sizeof(dir_path), ".");
        SparkCopyString(base_name, SPARK_RELEASE_MAX_STRING_BYTES, out_path);
    } else {
        size_t dlen = slash == out_path ? 1u : (size_t)(slash - out_path);
        if (dlen >= sizeof(dir_path) || strlen(slash + 1u) >= SPARK_RELEASE_MAX_STRING_BYTES) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        memcpy(dir_path, out_path, dlen);
        dir_path[dlen] = '\0';
        SparkCopyString(base_name, SPARK_RELEASE_MAX_STRING_BYTES, slash + 1u);
    }
    if (base_name[0] == '\0' || strcmp(base_name, ".") == 0 || strcmp(base_name, "..") == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    dir_fd = open(dir_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dir_fd < 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (fstat(dir_fd, &dir_st) != 0 || !S_ISDIR(dir_st.st_mode) || dir_st.st_uid != geteuid()) {
        close(dir_fd);
        return SPARK_STATUS_IO_ERROR;
    }
    if (fstatat(dir_fd, base_name, &dst_st, AT_SYMLINK_NOFOLLOW) == 0 && !S_ISREG(dst_st.st_mode)) {
        close(dir_fd);
        return SPARK_STATUS_IO_ERROR;
    }
    if (snprintf(tmp_name, SPARK_RELEASE_MAX_STRING_BYTES, ".%s.tmp.%" PRId64 ".%" PRIu64,
            base_name, (int64_t)getpid(), seq) >= (int32_t)SPARK_RELEASE_MAX_STRING_BYTES) {
        close(dir_fd);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    tmp_fd = openat(dir_fd, tmp_name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (tmp_fd < 0) {
        close(dir_fd);
        return SPARK_STATUS_IO_ERROR;
    }
    *dir_fd_out = dir_fd;
    *tmp_fd_out = tmp_fd;
    return SPARK_STATUS_OK;
}

typedef struct RmHttpRx {
    char hdr[SPARK_RELEASE_MANAGER_HTTP_HEADER_BYTES];
    uint32_t hdr_bytes;
    uint32_t hdr_done;
    uint32_t has_cl;
    uint32_t exact_bytes;
    uint64_t cl;
    uint64_t max_bytes;
    uint64_t body_bytes;
    uint64_t hdr_deadline_ms;
} RmHttpRx;

static SparkStatus rm_validate_http_cl(const RmHttpRx *rx) {
    if (rx->has_cl == 0u) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (rx->cl > rx->max_bytes) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (rx->exact_bytes != 0u && rx->cl != rx->max_bytes) {
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rm_finish_http_hdr(RmHttpRx *rx) {
    bool ok10 = strncmp(rx->hdr, kRmHttp10Ok, sizeof(kRmHttp10Ok) - 1u) == 0;
    bool ok11 = strncmp(rx->hdr, kRmHttp11Ok, sizeof(kRmHttp11Ok) - 1u) == 0;
    SparkStatus st;
    rx->hdr_done = 1u;
    if (!ok10 && !ok11) {
        return SPARK_STATUS_NOT_FOUND;
    }
    st = rm_parse_content_len(rx->hdr, rx->hdr_bytes, &rx->has_cl, &rx->cl);
    return st == SPARK_STATUS_OK ? rm_validate_http_cl(rx) : st;
}

static SparkStatus rm_consume_hdr_bytes(RmHttpRx *rx, const uint8_t *buf, uint32_t len, uint32_t *off_io) {
    size_t end_len = sizeof(kRmHttpHdrEnd) - 1u;
    while (*off_io < len && rx->hdr_done == 0u) {
        uint8_t byte = buf[(*off_io)++];
        if (byte == 0u) {
            return SPARK_STATUS_PARSE_ERROR;
        }
        if (rx->hdr_bytes + 1u >= sizeof(rx->hdr)) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        rx->hdr[rx->hdr_bytes++] = (char)byte;
        rx->hdr[rx->hdr_bytes] = '\0';
        if (rx->hdr_bytes >= end_len &&
            memcmp(rx->hdr + rx->hdr_bytes - end_len, kRmHttpHdrEnd, end_len) == 0) {
            return rm_finish_http_hdr(rx);
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rm_append_body_slice(int32_t tmp_fd, RmHttpRx *rx, const uint8_t *buf, uint32_t chunk) {
    if ((uint64_t)chunk > rx->max_bytes - rx->body_bytes) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    rx->body_bytes += chunk;
    if (rx->has_cl == 0u || rx->body_bytes > rx->cl) {
        return SPARK_STATUS_IO_ERROR;
    }
    return rm_write_fd_all(tmp_fd, buf, chunk);
}

static SparkStatus rm_process_http_chunk(int32_t tmp_fd, RmHttpRx *rx, const uint8_t *buf, uint32_t rd) {
    uint32_t off = 0u;
    if (rx->hdr_done == 0u) {
        SparkStatus st = rm_consume_hdr_bytes(rx, buf, rd, &off);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    if (rx->hdr_done != 0u && off < rd) {
        return rm_append_body_slice(tmp_fd, rx, buf + off, rd - off);
    }
    return SPARK_STATUS_OK;
}

static bool rm_hdr_timed_out(const RmHttpRx *rx) {
    return rx->hdr_done == 0u && rm_monotonic_ms() > rx->hdr_deadline_ms;
}

static SparkStatus rm_stream_http_body(int32_t sock_fd, int32_t tmp_fd, RmHttpRx *rx) {
    uint8_t buf[SPARK_RELEASE_MANAGER_BUFFER_BYTES];
    uint32_t timeout_ms = rm_http_timeout_ms();
    (void)rm_set_sock_timeouts(sock_fd, timeout_ms);
    rx->hdr_deadline_ms = rm_monotonic_ms() + timeout_ms;
    for (;;) {
        ssize_t rd;
        if (rm_hdr_timed_out(rx)) {
            return SPARK_STATUS_IO_ERROR;
        }
        rd = recv(sock_fd, buf, sizeof(buf), 0);
        if (rd < 0) {
            if (errno == EINTR) {
                continue;
            }
            return SPARK_STATUS_IO_ERROR;
        }
        if (rd == 0) {
            break;
        }
        {
            SparkStatus st = rm_process_http_chunk(tmp_fd, rx, buf, (uint32_t)rd);
            if (st != SPARK_STATUS_OK) {
                return st;
            }
        }
    }
    return (rx->hdr_done != 0u && rx->body_bytes == rx->cl) ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus rm_read_http_to_file(int32_t sock_fd, const char *output_path,
    uint64_t max_bytes, uint32_t exact_bytes) {
    int32_t dir_fd = -1;
    int32_t tmp_fd = -1;
    char tmp_name[SPARK_RELEASE_MAX_STRING_BYTES];
    char base_name[SPARK_RELEASE_MAX_STRING_BYTES];
    RmHttpRx rx;
    SparkStatus st = rm_open_staged_temp(output_path, &dir_fd, &tmp_fd, tmp_name, base_name);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    memset(&rx, 0, sizeof(rx));
    rx.max_bytes = max_bytes;
    rx.exact_bytes = exact_bytes;
    st = rm_stream_http_body(sock_fd, tmp_fd, &rx);
    if (close(tmp_fd) != 0 && st == SPARK_STATUS_OK) {
        st = SPARK_STATUS_IO_ERROR;
    }
    if (st != SPARK_STATUS_OK || renameat(dir_fd, tmp_name, dir_fd, base_name) != 0) {
        unlinkat(dir_fd, tmp_name, 0);
        close(dir_fd);
        return st != SPARK_STATUS_OK ? st : SPARK_STATUS_IO_ERROR;
    }
    close(dir_fd);
    return SPARK_STATUS_OK;
}

static SparkStatus rm_http_get_to_file(const SparkReleaseManagerUrl *base, const char *rel,
    const char *out_path, uint64_t max_bytes, uint32_t exact_bytes) {
    char url_path[SPARK_RELEASE_MANAGER_MAX_URL_BYTES];
    char req[SPARK_RELEASE_MANAGER_MAX_URL_BYTES + 512u];
    int32_t sock_fd;
    int32_t wr;
    SparkStatus st = rm_build_url_path(base, rel, url_path, sizeof(url_path));
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    sock_fd = rm_connect_tcp(base->host, base->port);
    if (sock_fd < 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    wr = snprintf(req, sizeof(req), "GET %s HTTP/1.0\r\nHost: %s\r\nConnection: close\r\n\r\n", url_path, base->host);
    if (wr < 0 || (size_t)wr >= sizeof(req)) {
        close(sock_fd);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    st = rm_send_all(sock_fd, req, (size_t)wr);
    if (st == SPARK_STATUS_OK) {
        st = rm_read_http_to_file(sock_fd, out_path, max_bytes, exact_bytes);
    }
    close(sock_fd);
    return st;
}

#define SparkReleaseManagerConnectTcp rm_connect_tcp
#define SparkReleaseManagerReadHttpResponseToFile(fd, out) \
    rm_read_http_to_file((fd), (out), SPARK_RELEASE_MANAGER_MAX_MANIFEST_BYTES, 0u)
static int32_t rm_bind_tcp(const char *bind_addr, uint32_t port) {
    struct addrinfo hints;
    struct addrinfo *res = 0;
    struct addrinfo *cur;
    char svc[32];
    const char *node;
    int32_t lfd = -1;
    if (port == 0u || port > 65535u) {
        return -1;
    }
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    snprintf(svc, sizeof(svc), "%u", port);
    node = (bind_addr != 0 && bind_addr[0] != '\0') ? bind_addr : "0.0.0.0";
    if (getaddrinfo(node, svc, &hints, &res) != 0) {
        return -1;
    }
    for (cur = res; cur != 0; cur = cur->ai_next) {
        int32_t one = 1;
        lfd = (int32_t)socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol);
        if (lfd < 0) {
            continue;
        }
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(lfd, cur->ai_addr, cur->ai_addrlen) == 0 && listen(lfd, 64) == 0) {
            break;
        }
        close(lfd);
        lfd = -1;
    }
    freeaddrinfo(res);
    return lfd;
}

static int32_t rm_recv_http_req(int32_t cfd, char *req, size_t cap, int32_t *uri_too_long) {
    size_t used = 0u;
    *uri_too_long = 0;
    while (used + 1u < cap) {
        ssize_t rd = recv(cfd, req + used, cap - 1u - used, 0);
        if (rd < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (rd == 0) {
            break;
        }
        if (memchr(req + used, '\0', (size_t)rd) != 0) {
            return -1;
        }
        used += (size_t)rd;
        req[used] = '\0';
        if (strstr(req, "\r\n\r\n") != 0 || strstr(req, "\n\n") != 0) {
            return (int32_t)used;
        }
    }
    if (used + 1u >= cap) {
        *uri_too_long = 1;
    }
    return -1;
}

static int32_t rm_is_within_root(const char *canon_root, size_t root_len, const char *canon_file) {
    if (root_len == 1u && canon_root[0] == '/') {
        return canon_file[0] == '/' && canon_file[1] != '\0' ? 1 : 0;
    }
    if (strncmp(canon_file, canon_root, root_len) != 0) {
        return 0;
    }
    return canon_file[root_len] == '/' ? 1 : 0;
}

static void rm_serve_file_fd(int32_t cfd, int32_t ffd, uint64_t fsize) {
    char hdr[256];
    uint8_t buf[SPARK_RELEASE_MANAGER_BUFFER_BYTES];
    int32_t hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.0 200 OK\r\nContent-Length: %" PRIu64 "\r\nConnection: close\r\n\r\n", fsize);
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr) || rm_send_all(cfd, hdr, (size_t)hlen) != SPARK_STATUS_OK) {
        return;
    }
    for (;;) {
        ssize_t rd = read(ffd, buf, sizeof(buf));
        if (rd < 0) {
            if (errno == EINTR) {
                continue;
            }
            shutdown(cfd, SHUT_RDWR);
            return;
        }
        if (rd == 0) {
            return;
        }
        if (rm_send_all(cfd, buf, (size_t)rd) != SPARK_STATUS_OK) {
            return;
        }
    }
}

static void rm_send_status_line(int32_t cfd, int32_t code) {
    static const char k400[] = "HTTP/1.0 400 Bad Request\r\nConnection: close\r\n\r\n";
    static const char k404[] = "HTTP/1.0 404 Not Found\r\nConnection: close\r\n\r\n";
    static const char k414[] = "HTTP/1.0 414 URI Too Long\r\nConnection: close\r\n\r\n";
    if (code == 414) {
        (void)rm_send_all(cfd, k414, sizeof(k414) - 1u);
    } else if (code == 404) {
        (void)rm_send_all(cfd, k404, sizeof(k404) - 1u);
    } else {
        (void)rm_send_all(cfd, k400, sizeof(k400) - 1u);
    }
}

static int32_t rm_open_served_file(const char *canon_root, size_t root_len, const char *url_path,
    uint64_t *size_out, int32_t *err_code) {
    char local_path[SPARK_RELEASE_MAX_PATH_BYTES];
    char canon_file[PATH_MAX];
    struct stat st;
    int32_t wr = (root_len == 1u && canon_root[0] == '/')
        ? snprintf(local_path, sizeof(local_path), "/%s", url_path + 1u)
        : snprintf(local_path, sizeof(local_path), "%s/%s", canon_root, url_path + 1u);
    int32_t ffd;
    if (wr < 0 || (size_t)wr >= sizeof(local_path)) {
        *err_code = 414;
        return -1;
    }
    *err_code = 404;
    if (realpath(local_path, canon_file) == 0 || !rm_is_within_root(canon_root, root_len, canon_file)) {
        return -1;
    }
    ffd = open(canon_file, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (ffd < 0) {
        return -1;
    }
    if (fstat(ffd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(ffd);
        return -1;
    }
    *size_out = (uint64_t)st.st_size;
    return ffd;
}

static void rm_handle_http_client(int32_t cfd, const char *canon_root, size_t root_len) {
    char req[SPARK_RELEASE_MANAGER_HTTP_HEADER_BYTES];
    char method[16];
    char url_path[2048];
    uint64_t fsize = 0u;
    int32_t too_long = 0;
    int32_t err_code = 400;
    int32_t ffd;
    if (rm_recv_http_req(cfd, req, sizeof(req), &too_long) < 0) {
        rm_send_status_line(cfd, too_long != 0 ? 414 : 400);
        return;
    }
    method[0] = '\0';
    url_path[0] = '\0';
    if (sscanf(req, "%15s %2047s", method, url_path) != 2 || strcmp(method, "GET") != 0) {
        rm_send_status_line(cfd, 400);
        return;
    }
    if (url_path[0] != '/' || strstr(url_path, "..") != 0) {
        rm_send_status_line(cfd, 400);
        return;
    }
    ffd = rm_open_served_file(canon_root, root_len, url_path, &fsize, &err_code);
    if (ffd < 0) {
        rm_send_status_line(cfd, err_code);
        return;
    }
    rm_serve_file_fd(cfd, ffd, fsize);
    close(ffd);
}

static int32_t SparkReleaseManagerServe(const char *release_dir, const char *bind_addr, uint32_t port) {
    char canon_root[PATH_MAX];
    size_t root_len;
    int32_t lfd;
    if (release_dir == 0 || realpath(release_dir, canon_root) == 0) {
        return 1;
    }
    root_len = strlen(canon_root);
    lfd = rm_bind_tcp(bind_addr, port);
    if (lfd < 0) {
        return 1;
    }
    printf("sparkpipe_release_manager serving %s on %s:%u\n", canon_root,
        (bind_addr != 0 && bind_addr[0] != '\0') ? bind_addr : "0.0.0.0", port);
    for (;;) {
        struct timeval tv;
        int32_t cfd = (int32_t)accept(lfd, 0, 0);
        if (cfd < 0) {
            continue;
        }
        tv.tv_sec = 15;
        tv.tv_usec = 0;
        (void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        rm_handle_http_client(cfd, canon_root, root_len);
        close(cfd);
    }
}

#endif
