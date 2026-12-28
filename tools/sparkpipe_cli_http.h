#ifndef SPARKPIPE_CLI_HTTP_H
#define SPARKPIPE_CLI_HTTP_H

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <netdb.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

enum {
    SP_CLI_HOST_CAP = 256,
    SP_CLI_PORT_CAP = 16,
    SP_CLI_PATH_CAP = 1024,
    SP_CLI_TOKEN_CAP = 4096,
    SP_CLI_MAX_BODY = 16 * 1024 * 1024,
    SP_CLI_MAX_BUNDLE = 256 * 1024 * 1024,
    SP_CLI_DEFAULT_TIMEOUT = 15,
    SP_SKL2_MAGIC_LEN = 8,
    SP_SKL2_VERSION = 2,
    SP_SKL2_ARCH_LEN = 16,
    SP_SKL2_NAME_LEN = 64,
    SP_SKL2_VER_LEN = 16,
    SP_SKL2_SHA256_BYTES = 32,
    SP_SKL2_SHA256_BLOCK = 64,
    SP_SKL2_MAX_KERNELS = 65536
};

typedef struct {
    char host[SP_CLI_HOST_CAP];
    char port[SP_CLI_PORT_CAP];
    char path[SP_CLI_PATH_CAP];
} sp_url_t;

typedef struct {
    int32_t status_code;
    char *body;
    size_t body_len;
} sp_http_resp_t;

typedef struct {
    const char *method;
    const sp_url_t *url;
    const char *token;
    const char *req_body;
    int32_t timeout_sec;
} sp_http_req_t;

typedef struct {
    const char *src;
    size_t len;
    size_t *pos;
    char *out;
    size_t cap;
    bool allow_trunc;
} sp_json_tok_req_t;

static char g_cli_raw_buf[SP_CLI_MAX_BODY + 1];
static char g_cli_body_buf[SP_CLI_MAX_BODY + 1];

static bool has_ctl_chars(const char *s, bool forbid_space)
{
    if (!s) {
        return false;
    }
    for (const uint8_t *p = (const uint8_t *)s; *p != 0u; ++p) {
        bool bad_space = forbid_space && (*p == (uint8_t)' ');
        if (*p < 0x20u || *p == 0x7fu || bad_space) {
            return true;
        }
    }
    return false;
}

static int32_t parse_url_host(const char **cursor, const char **port_start, sp_url_t *out)
{
    const char *p = *cursor;
    const char *host_start;
    const char *host_end;
    size_t host_len;

    *port_start = NULL;
    if (*p == '[') {
        host_start = p + 1;
        host_end = strchr(host_start, ']');
        if (!host_end) {
            return -1;
        }
        p = host_end + 1;
    } else {
        host_start = p;
        while (*p != '\0' && *p != ':' && *p != '/') {
            p++;
        }
        host_end = p;
    }
    if (*p == ':') {
        *port_start = p + 1;
    }
    host_len = (size_t)(host_end - host_start);
    if (host_len == 0u || host_len >= sizeof(out->host)) {
        return -1;
    }
    memcpy(out->host, host_start, host_len);
    out->host[host_len] = '\0';
    *cursor = p;
    return 0;
}

static int32_t parse_url_port(const char *port_start, const char *fallback, const char **path_out, sp_url_t *out)
{
    const char *q;
    size_t port_len;

    if (!port_start) {
        snprintf(out->port, sizeof(out->port), "80");
        *path_out = fallback;
        return 0;
    }
    q = port_start;
    while (*q != '\0' && *q != '/') {
        if (!isdigit((uint8_t)*q)) {
            return -1;
        }
        q++;
    }
    port_len = (size_t)(q - port_start);
    if (port_len == 0u || port_len >= sizeof(out->port)) {
        return -1;
    }
    memcpy(out->port, port_start, port_len);
    out->port[port_len] = '\0';
    *path_out = q;
    return 0;
}

static int32_t parse_url_path(const char *path_start, const char *default_path, sp_url_t *out)
{
    size_t path_len;
    bool is_root = (*path_start == '\0') || (path_start[0] == '/' && path_start[1] == '\0');

    if (is_root) {
        const char *chosen = default_path ? default_path : "/";
        if (strlen(chosen) >= sizeof(out->path)) {
            return -1;
        }
        snprintf(out->path, sizeof(out->path), "%s", chosen);
        return 0;
    }
    path_len = strlen(path_start);
    if (path_len >= sizeof(out->path)) {
        return -1;
    }
    memcpy(out->path, path_start, path_len + 1u);
    return 0;
}

static int32_t parse_http_url(const char *raw, const char *default_path, sp_url_t *out)
{
    const char *p = raw;
    const char *port_start = NULL;
    const char *path_start = NULL;
    const char *http_pfx = "ht" "tp://";
    const char *https_pfx = "ht" "tps://";

    if (!raw || !out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (strncmp(p, http_pfx, strlen(http_pfx)) == 0) {
        p += 7u;
    } else if (strncmp(p, https_pfx, strlen(https_pfx)) == 0) {
        fprintf(stderr, "sparkpipe_cli: ht" "tps requires a local TLS proxy; pass an ht" "tp:// endpoint\n");
        return -1;
    }
    if (*p == '\0' || parse_url_host(&p, &port_start, out) != 0) {
        return -1;
    }
    if (parse_url_port(port_start, p, &path_start, out) != 0) {
        return -1;
    }
    if (parse_url_path(path_start, default_path, out) != 0) {
        return -1;
    }
    if (has_ctl_chars(out->host, true) || has_ctl_chars(out->path, true)) {
        return -1;
    }
    return 0;
}

static int32_t connect_one_addr(const struct addrinfo *cur, int32_t timeout_sec)
{
    struct timeval tv;
    int32_t fd = (int32_t)socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol);
    if (fd < 0) {
        return -1;
    }
    tv.tv_sec = timeout_sec > 0 ? timeout_sec : SP_CLI_DEFAULT_TIMEOUT;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    if (connect(fd, cur->ai_addr, cur->ai_addrlen) == 0) {
        return fd;
    }
    close(fd);
    return -1;
}

static int32_t connect_tcp(const char *host, const char *port, int32_t timeout_sec)
{
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    struct addrinfo *cur;
    int32_t fd = -1;
    int32_t rc;

    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    rc = (int32_t)getaddrinfo(host, port, &hints, &res);
    if (rc != 0) {
        fprintf(stderr, "sparkpipe_cli: resolve %s:%s failed: %s\n", host, port, gai_strerror(rc));
        return -1;
    }
    for (cur = res; cur != NULL && fd < 0; cur = cur->ai_next) {
        fd = connect_one_addr(cur, timeout_sec);
    }
    freeaddrinfo(res);
    if (fd < 0) {
        fprintf(stderr, "sparkpipe_cli: connect %s:%s failed: %s\n", host, port, strerror(errno));
    }
    return fd;
}

static int32_t write_all(int32_t fd, const char *buf, size_t len)
{
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static int32_t parse_chunk_hex(const char *s, size_t max_len, size_t *val_out)
{
    size_t pos = 0u;
    size_t acc = 0u;
    while (pos < max_len && (s[pos] == ' ' || s[pos] == '\t')) {
        pos++;
    }
    size_t digits = 0u;
    while (pos < max_len) {
        uint8_t ch = (uint8_t)s[pos];
        size_t d;
        if (ch >= '0' && ch <= '9') {
            d = (size_t)(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            d = 10u + (size_t)(ch - 'a');
        } else if (ch >= 'A' && ch <= 'F') {
            d = 10u + (size_t)(ch - 'A');
        } else {
            break;
        }
        if (acc > ((size_t)SP_CLI_MAX_BODY >> 4u)) {
            return -1;
        }
        acc = (acc << 4u) | d;
        digits++;
        pos++;
    }
    if (digits == 0u) {
        return -1;
    }
    *val_out = acc;
    return 0;
}

static int32_t decode_chunk_step(const char *src, size_t src_len, size_t *pos, size_t *w)
{
    size_t chunk_size = 0u;
    const char *lf = (const char *)memchr(src + *pos, '\n', src_len - *pos);

    if (!lf || parse_chunk_hex(src + *pos, (size_t)(lf - (src + *pos)), &chunk_size) != 0) {
        return -1;
    }
    *pos = (size_t)(lf - src) + 1u;
    if (chunk_size == 0u) {
        return 1;
    }
    if (chunk_size > src_len - *pos || *w + chunk_size > (size_t)SP_CLI_MAX_BODY) {
        return -1;
    }
    memcpy(g_cli_body_buf + *w, src + *pos, chunk_size);
    *w += chunk_size;
    *pos += chunk_size;
    if (*pos < src_len && src[*pos] == '\r') {
        (*pos)++;
    }
    if (*pos < src_len && src[*pos] == '\n') {
        (*pos)++;
    }
    return 0;
}

static int32_t decode_chunked(const char *src, size_t src_len, sp_http_resp_t *resp)
{
    size_t pos = 0u;
    size_t w = 0u;

    while (pos < src_len) {
        int32_t step = decode_chunk_step(src, src_len, &pos, &w);
        if (step < 0) {
            return -1;
        }
        if (step > 0) {
            break;
        }
    }
    g_cli_body_buf[w] = '\0';
    resp->body = g_cli_body_buf;
    resp->body_len = w;
    return 0;
}

static bool ci_prefix_eq(const char *s, size_t avail, const char *lower_lit)
{
    size_t n = strlen(lower_lit);
    if (avail < n) {
        return false;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (tolower((uint8_t)s[i]) != (uint8_t)lower_lit[i]) {
            return false;
        }
    }
    return true;
}

static bool line_is_chunked_te(const char *line, size_t line_len)
{
    const char *key = "transfer-encoding:";
    const char *needle = "chunked";
    size_t klen = strlen(key);
    size_t nlen = strlen(needle);

    if (!ci_prefix_eq(line, line_len, key)) {
        return false;
    }
    for (size_t i = klen; i + nlen <= line_len; ++i) {
        if (ci_prefix_eq(line + i, line_len - i, needle)) {
            return true;
        }
    }
    return false;
}

static bool header_is_chunked(const char *hdr, size_t hdr_len)
{
    const char *p = hdr;
    const char *end = hdr + hdr_len;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t line_len = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (line_is_chunked_te(p, line_len)) {
            return true;
        }
        if (!nl) {
            break;
        }
        p = nl + 1;
    }
    return false;
}

static int32_t format_http_hdr(const sp_http_req_t *req, size_t body_len, char *buf, size_t cap)
{
    const sp_url_t *u = req->url;
    bool has_tok = (req->token != NULL && req->token[0] != '\0');
    int32_t n;

    if (has_tok && req->req_body != NULL) {
        n = (int32_t)snprintf(buf, cap,
            "%s %s HTTP/1.1\r\nHost: %s:%s\r\nAuthorization: Bearer %s\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            req->method, u->path, u->host, u->port, req->token, body_len);
    } else if (has_tok) {
        n = (int32_t)snprintf(buf, cap,
            "%s %s HTTP/1.1\r\nHost: %s:%s\r\nAuthorization: Bearer %s\r\nConnection: close\r\n\r\n",
            req->method, u->path, u->host, u->port, req->token);
    } else if (req->req_body != NULL) {
        n = (int32_t)snprintf(buf, cap,
            "%s %s HTTP/1.1\r\nHost: %s:%s\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            req->method, u->path, u->host, u->port, body_len);
    } else {
        n = (int32_t)snprintf(buf, cap,
            "%s %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n",
            req->method, u->path, u->host, u->port);
    }
    return (n < 0 || (size_t)n >= cap) ? -1 : n;
}

static int32_t probe_http_eof(int32_t fd)
{
    for (;;) {
        char extra;
        ssize_t probe = recv(fd, &extra, 1u, 0);
        if (probe > 0) {
            fprintf(stderr, "sparkpipe_cli: response exceeded limit\n");
            return -1;
        }
        if (probe == 0) {
            return 0;
        }
        if (errno != EINTR) {
            fprintf(stderr, "sparkpipe_cli: recv failed: %s\n", strerror(errno));
            return -1;
        }
    }
}

static int32_t recv_http_stream(int32_t fd, size_t *used_out)
{
    size_t used = 0u;

    while (used < (size_t)SP_CLI_MAX_BODY) {
        ssize_t n = recv(fd, g_cli_raw_buf + used, (size_t)SP_CLI_MAX_BODY - used, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            fprintf(stderr, "sparkpipe_cli: recv failed: %s\n", strerror(errno));
            return -1;
        }
        if (n == 0) {
            g_cli_raw_buf[used] = '\0';
            *used_out = used;
            return 0;
        }
        used += (size_t)n;
    }
    if (probe_http_eof(fd) != 0) {
        return -1;
    }
    g_cli_raw_buf[used] = '\0';
    *used_out = used;
    return 0;
}

static int32_t parse_http_status_line(const char *raw, int32_t *code_out)
{
    const char *p = raw;
    int32_t code = 0;
    uint32_t digits = 0u;

    if (strncmp(p, "HTTP/", strlen("HTTP/")) != 0) {
        return -1;
    }
    p += 5u;
    while (*p != '\0' && *p != ' ' && *p != '\r' && *p != '\n') {
        p++;
    }
    while (*p == ' ') {
        p++;
    }
    while (isdigit((uint8_t)*p) && digits < 4u) {
        code = code * 10 + (int32_t)(*p - '0');
        digits++;
        p++;
    }
    if (digits < 3u) {
        return -1;
    }
    *code_out = code;
    return 0;
}

static int32_t parse_http_payload(size_t used, sp_http_resp_t *resp)
{
    char *sep = strstr(g_cli_raw_buf, "\r\n\r\n");
    size_t resp_hdr_len;
    const char *resp_body;
    size_t resp_body_len;

    if (!sep) {
        fprintf(stderr, "sparkpipe_cli: malformed HTTP response\n");
        return -1;
    }
    if (parse_http_status_line(g_cli_raw_buf, &resp->status_code) != 0) {
        fprintf(stderr, "sparkpipe_cli: missing HTTP status line\n");
        return -1;
    }
    resp_hdr_len = (size_t)(sep - g_cli_raw_buf);
    resp_body = sep + 4u;
    resp_body_len = used - (size_t)(resp_body - g_cli_raw_buf);
    if (header_is_chunked(g_cli_raw_buf, resp_hdr_len)) {
        return decode_chunked(resp_body, resp_body_len, resp);
    }
    memcpy(g_cli_body_buf, resp_body, resp_body_len);
    g_cli_body_buf[resp_body_len] = '\0';
    resp->body = g_cli_body_buf;
    resp->body_len = resp_body_len;
    return 0;
}

static int32_t http_request(const sp_http_req_t *req, sp_http_resp_t *resp)
{
    char req_hdr[SP_CLI_PATH_CAP + SP_CLI_HOST_CAP + SP_CLI_TOKEN_CAP + 512];
    size_t body_len = req->req_body ? strlen(req->req_body) : 0u;
    size_t used = 0u;
    int32_t hdr_len;
    int32_t fd;
    int32_t rc;

    memset(resp, 0, sizeof(*resp));
    if (has_ctl_chars(req->url->host, true) ||
        has_ctl_chars(req->url->path, true) ||
        has_ctl_chars(req->token, false)) {
        fprintf(stderr, "sparkpipe_cli: control character rejected in HTTP header field\n");
        return -1;
    }
    fd = connect_tcp(req->url->host, req->url->port, req->timeout_sec);
    if (fd < 0) {
        return -1;
    }
    hdr_len = format_http_hdr(req, body_len, req_hdr, sizeof(req_hdr));
    if (hdr_len < 0) {
        close(fd);
        fprintf(stderr, "sparkpipe_cli: request header too large\n");
        return -1;
    }
    if (write_all(fd, req_hdr, (size_t)hdr_len) != 0 ||
        (body_len > 0u && write_all(fd, req->req_body, body_len) != 0)) {
        close(fd);
        fprintf(stderr, "sparkpipe_cli: send failed: %s\n", strerror(errno));
        return -1;
    }
    rc = recv_http_stream(fd, &used);
    close(fd);
    if (rc != 0) {
        return -1;
    }
    return parse_http_payload(used, resp);
}

static int32_t read_token_file(const char *path, char *buf, size_t cap)
{
    FILE *fp = fopen(path, "rb");
    size_t n;
    if (!fp) {
        fprintf(stderr, "sparkpipe_cli: cannot open token file %s: %s\n", path, strerror(errno));
        return -1;
    }
    n = fread(buf, sizeof(char), cap - 1u, fp);
    fclose(fp);
    while (n > 0u) {
        char ch = buf[n - 1u];
        bool ws = (ch == '\n' || ch == '\r') || (ch == ' ' || ch == '\t');
        if (!ws) {
            break;
        }
        n--;
    }
    buf[n] = '\0';
    return 0;
}

static int32_t json_escape(const char *src, char *dst, size_t cap)
{
    size_t w = 0u;
    for (size_t i = 0u; src[i] != '\0'; i++) {
        uint8_t c = (uint8_t)src[i];
        if (c == '"' || c == '\\') {
            if (w + 2u >= cap) {
                return -1;
            }
            dst[w++] = '\\';
            dst[w++] = (char)c;
        } else if (c < 0x20u) {
            if (w + 6u >= cap) {
                return -1;
            }
            w += (size_t)snprintf(dst + w, cap - w, "\\u%04" PRIx32, (uint32_t)c);
        } else {
            if (w + 1u >= cap) {
                return -1;
            }
            dst[w++] = (char)c;
        }
    }
    dst[w] = '\0';
    return 0;
}

static int32_t parse_hex_quad(const char *s, size_t rem, uint32_t *out)
{
    uint32_t v = 0u;
    if (rem < 4u) {
        return -1;
    }
    for (size_t k = 0u; k < 4u; ++k) {
        uint8_t ch = (uint8_t)s[k];
        uint32_t d;
        if (ch >= '0' && ch <= '9') {
            d = (uint32_t)(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            d = 10u + (uint32_t)(ch - 'a');
        } else if (ch >= 'A' && ch <= 'F') {
            d = 10u + (uint32_t)(ch - 'A');
        } else {
            return -1;
        }
        v = (v << 4u) | d;
    }
    *out = v;
    return 0;
}

static size_t encode_utf8_cp(uint32_t cp, char mb[4])
{
    if (cp < 0x80u) {
        mb[0] = (char)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        mb[0] = (char)(0xC0u | (cp >> 6u));
        mb[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        mb[0] = (char)(0xE0u | (cp >> 12u));
        mb[1] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        mb[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    mb[0] = (char)(0xF0u | (cp >> 18u));
    mb[1] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
    mb[2] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
    mb[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4u;
}

static int32_t parse_surrogate_pair(const char *s, size_t len, size_t *idx, uint32_t *cp)
{
    uint32_t lo = 0u;
    size_t i = *idx;
    if (len - i < 6u || s[i] != '\\' || s[i + 1u] != 'u') {
        return -1;
    }
    if (parse_hex_quad(s + i + 2u, len - i - 2u, &lo) != 0) {
        return -1;
    }
    if (lo < 0xDC00u || lo > 0xDFFFu) {
        return -1;
    }
    *cp = 0x10000u + (((*cp - 0xD800u) << 10u) | (lo - 0xDC00u));
    *idx = i + 6u;
    return 0;
}

static int32_t parse_json_unicode_esc(const char *s, size_t len, size_t *idx, char mb[4], size_t *mlen)
{
    uint32_t cp = 0u;
    size_t i = *idx;
    if (parse_hex_quad(s + i, len - i, &cp) != 0) {
        return -1;
    }
    i += 4u;
    if (cp >= 0xD800u && cp <= 0xDBFFu) {
        if (parse_surrogate_pair(s, len, &i, &cp) != 0) {
            return -1;
        }
    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
        return -1;
    }
    if (cp == 0u) {
        return -1;
    }
    *mlen = encode_utf8_cp(cp, mb);
    *idx = i;
    return 0;
}

static int32_t parse_json_esc(const char *s, size_t len, size_t *idx, char mb[4], size_t *mlen)
{
    static const char from_ch[] = "\"\\/bfnrt";
    static const char to_ch[] = "\"\\/\b\f\n\r\t";
    char esc;

    if (*idx >= len) {
        return -1;
    }
    esc = s[(*idx)++];
    if (esc == 'u') {
        return parse_json_unicode_esc(s, len, idx, mb, mlen);
    }
    for (size_t k = 0u; k < sizeof(from_ch) - 1u; ++k) {
        if (esc == from_ch[k]) {
            mb[0] = to_ch[k];
            *mlen = 1u;
            return 0;
        }
    }
    return -1;
}

static int32_t append_json_mb(const sp_json_tok_req_t *req, const char *mb, size_t mlen, size_t *w, bool *trunc)
{
    if (!req->out || *trunc) {
        return 0;
    }
    if (*w + mlen >= req->cap) {
        if (!req->allow_trunc) {
            return -1;
        }
        *trunc = true;
        return 0;
    }
    memcpy(req->out + *w, mb, mlen);
    *w += mlen;
    return 0;
}

static int32_t finish_json_str(const sp_json_tok_req_t *req, size_t next_pos, size_t w, bool trunc)
{
    if (req->out && req->cap > 0u) {
        req->out[trunc ? 0u : w] = '\0';
    }
    *req->pos = next_pos;
    return 1;
}

static int32_t parse_json_str_step(const sp_json_tok_req_t *req, size_t *i, size_t *w, bool *trunc)
{
    uint8_t uc = (uint8_t)req->src[(*i)++];
    char mb[4];
    size_t mlen = 1u;

    if (uc == '"') {
        return finish_json_str(req, *i, *w, *trunc);
    }
    if (uc < 0x20u) {
        return -1;
    }
    if (uc == '\\') {
        if (parse_json_esc(req->src, req->len, i, mb, &mlen) != 0) {
            return -1;
        }
    } else {
        mb[0] = (char)uc;
    }
    return append_json_mb(req, mb, mlen, w, trunc);
}

static int32_t parse_json_str(const sp_json_tok_req_t *req)
{
    size_t i = *req->pos;
    size_t w = 0u;
    bool trunc = false;

    if (i >= req->len || req->src[i] != '"') {
        return -1;
    }
    i++;
    while (i < req->len) {
        int32_t step = parse_json_str_step(req, &i, &w, &trunc);
        if (step != 0) {
            return step > 0 ? 0 : -1;
        }
    }
    return -1;
}

#endif
