#define _POSIX_C_SOURCE 200809L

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
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

enum {
    SP_CLI_HOST_CAP = 256, SP_CLI_PORT_CAP = 16, SP_CLI_PATH_CAP = 1024,
    SP_CLI_TOKEN_CAP = 4096, SP_CLI_MAX_BODY = 16 * 1024 * 1024,
    SP_CLI_MAX_BUNDLE = 256 * 1024 * 1024, SP_CLI_DEFAULT_TIMEOUT = 15,
    SP_SKL2_MAGIC_LEN = 8, SP_SKL2_VERSION = 2, SP_SKL2_ARCH_LEN = 16,
    SP_SKL2_NAME_LEN = 64, SP_SKL2_VER_LEN = 16, SP_SKL2_SHA256_BYTES = 32,
    SP_SKL2_SHA256_BLOCK = 64, SP_SKL2_MAX_KERNELS = 65536
};

typedef struct {
    uint8_t magic[SP_SKL2_MAGIC_LEN];
    uint32_t version, header_bytes;
    char arch[SP_SKL2_ARCH_LEN], primitive_name[SP_SKL2_NAME_LEN], primitive_version[SP_SKL2_VER_LEN];
    uint8_t sha256[SP_SKL2_SHA256_BYTES];
    uint32_t kernel_count, kernel_table_bytes;
    uint64_t manifest_bytes, cubin_bytes;
} sp_skl2_header_t;

typedef struct {
    char host[SP_CLI_HOST_CAP], port[SP_CLI_PORT_CAP], path[SP_CLI_PATH_CAP];
} sp_url_t;

typedef struct {
    const char *method, *token, *body;
    const sp_url_t *url;
    int32_t timeout_sec;
} sp_http_req_t;

typedef struct {
    int32_t status_code;
    char *body;
    size_t body_len;
} sp_http_resp_t;

typedef struct {
    char *out;
    size_t cap;
    bool allow_trunc;
} sp_str_dst_t;

typedef struct {
    char *token;
    size_t token_cap;
    int32_t timeout_sec;
    bool metrics, force, allow_metrics, allow_force, allow_dir;
    const char *bundle_dir;
} sp_cli_opts_t;

static bool has_ctl_chars(const char *s, bool forbid_space) {
    if (!s) return false;
    for (const uint8_t *p = (const uint8_t *)s; *p; ++p)
        if (*p < 0x20u || *p == 0x7fu || (forbid_space && *p == ' ')) return true;
    return false;
}

static int32_t parse_url_port(const char *p, sp_url_t *out, const char **path_out) {
    if (*p != ':') {
        snprintf(out->port, sizeof(out->port), "80");
        *path_out = p;
        return 0;
    }
    const char *port_start = p + 1, *q = port_start;
    while (*q && *q != '/') {
        if (!isdigit((uint8_t)*q)) return -1;
        q++;
    }
    size_t port_len = (size_t)(q - port_start);
    if (!port_len || port_len >= sizeof(out->port)) return -1;
    memcpy(out->port, port_start, port_len);
    out->port[port_len] = '\0';
    *path_out = q;
    return 0;
}

static int32_t parse_url_host_port(const char *p, sp_url_t *out, const char **path_out) {
    const char *host_start, *host_end;
    if (*p == '[') {
        host_start = p + 1;
        host_end = strchr(host_start, ']');
        if (!host_end) return -1;
        p = host_end + 1;
    } else {
        host_start = p;
        while (*p && *p != ':' && *p != '/') p++;
        host_end = p;
    }
    size_t host_len = (size_t)(host_end - host_start);
    if (!host_len || host_len >= sizeof(out->host)) return -1;
    memcpy(out->host, host_start, host_len);
    out->host[host_len] = '\0';
    return parse_url_port(p, out, path_out);
}

static int32_t copy_url_path(const char *path_start, const char *default_path, sp_url_t *out) {
    const char *chosen = path_start;
    if (!*path_start || (path_start[0] == '/' && !path_start[1]))
        chosen = default_path ? default_path : "/";
    size_t len = strlen(chosen);
    if (len >= sizeof(out->path)) return -1;
    memcpy(out->path, chosen, len + 1u);
    return 0;
}

static int32_t parse_http_url(const char *raw, const char *default_path, sp_url_t *out) {
    const char *p = raw, *path_start;
    if (!raw || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (!strncmp(p, "http://", sizeof("http://") - 1u)) p += sizeof("http://") - 1u;
    else if (!strncmp(p, "https://", sizeof("https://") - 1u)) {
        fprintf(stderr, "sparkpipe_cli: https requires a local TLS proxy; pass an http:// endpoint\n");
        return -1;
    }
    if (!*p || parse_url_host_port(p, out, &path_start)) return -1;
    if (copy_url_path(path_start, default_path, out)) return -1;
    return (has_ctl_chars(out->host, true) || has_ctl_chars(out->path, true)) ? -1 : 0;
}

static int32_t connect_tcp(const char *host, const char *port, int32_t timeout_sec) {
    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM};
    struct addrinfo *res = NULL, *cur;
    int32_t fd = -1, rc = getaddrinfo(host, port, &hints, &res);
    if (rc) {
        fprintf(stderr, "sparkpipe_cli: resolve %s:%s failed: %s\n", host, port, gai_strerror(rc));
        return -1;
    }
    for (cur = res; cur; cur = cur->ai_next) {
        struct timeval tv = {timeout_sec > 0 ? timeout_sec : SP_CLI_DEFAULT_TIMEOUT, 0};
        fd = socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol);
        if (fd < 0) continue;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (!connect(fd, cur->ai_addr, cur->ai_addrlen)) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) fprintf(stderr, "sparkpipe_cli: connect %s:%s failed: %s\n", host, port, strerror(errno));
    return fd;
}

static int32_t write_all(int32_t fd, const char *buf, size_t len) {
    for (size_t sent = 0; sent < len;) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int32_t next_chunk_hdr(const char *src, size_t src_len, size_t *pos, uint64_t *size_out) {
    char *endptr = NULL;
    const char *crlf = (const char *)memchr(src + *pos, '\n', src_len - *pos);
    if (!crlf) return -1;
    uint64_t sz = strtoul(src + *pos, &endptr, 16);
    if (endptr == src + *pos) return -1;
    *pos = (size_t)(crlf - src) + 1u;
    if (sz > src_len - *pos) return -1;
    *size_out = sz;
    return 0;
}

static int32_t decode_chunked(const char *src, size_t src_len, char **out_buf, size_t *out_len) {
    char *dst = (char *)malloc(src_len + 1u);
    size_t pos = 0u, w = 0u;
    if (!dst) return -1;
    while (pos < src_len) {
        uint64_t sz = 0u;
        if (next_chunk_hdr(src, src_len, &pos, &sz)) {
            free(dst);
            return -1;
        }
        if (!sz) break;
        memcpy(dst + w, src + pos, (size_t)sz);
        w += (size_t)sz;
        pos += (size_t)sz;
        if (pos < src_len && src[pos] == '\r') pos++;
        if (pos < src_len && src[pos] == '\n') pos++;
    }
    dst[w] = '\0';
    *out_buf = dst;
    *out_len = w;
    return 0;
}

static bool ci_match_at(const char *s, const char *needle, size_t nlen) {
    for (size_t i = 0; i < nlen; ++i)
        if (tolower((uint8_t)s[i]) != needle[i]) return false;
    return true;
}

static bool ci_line_has_chunked(const char *line, size_t len) {
    const size_t klen = 18u, nlen = 7u;
    if (len < klen + nlen || !ci_match_at(line, "transfer-encoding:", klen)) return false;
    for (size_t i = klen; i + nlen <= len; ++i)
        if (ci_match_at(line + i, "chunked", nlen)) return true;
    return false;
}

static int32_t header_is_chunked(const char *hdr, size_t hdr_len) {
    const char *p = hdr, *end = hdr + hdr_len;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t line_len = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (ci_line_has_chunked(p, line_len)) return 1;
        if (!nl) break;
        p = nl + 1;
    }
    return 0;
}

static int32_t http_format_header(const sp_http_req_t *req, size_t body_len, char *buf, size_t cap) {
    const sp_url_t *u = req->url;
    bool has_tok = req->token && req->token[0] != '\0';
    if (has_tok && req->body)
        return snprintf(buf, cap, "%s %s HTTP/1.1\r\nHost: %s:%s\r\nAuthorization: Bearer %s\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            req->method, u->path, u->host, u->port, req->token, body_len);
    if (has_tok)
        return snprintf(buf, cap, "%s %s HTTP/1.1\r\nHost: %s:%s\r\nAuthorization: Bearer %s\r\n"
            "Connection: close\r\n\r\n", req->method, u->path, u->host, u->port, req->token);
    if (req->body)
        return snprintf(buf, cap, "%s %s HTTP/1.1\r\nHost: %s:%s\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            req->method, u->path, u->host, u->port, body_len);
    return snprintf(buf, cap, "%s %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n",
        req->method, u->path, u->host, u->port);
}

static char *grow_recv_buf(char *raw, size_t *cap) {
    size_t next_cap = *cap * 2u;
    if (next_cap > (size_t)SP_CLI_MAX_BODY) {
        fprintf(stderr, "sparkpipe_cli: response exceeded limit\n");
        free(raw);
        return NULL;
    }
    char *grown = (char *)realloc(raw, next_cap);
    if (!grown) {
        free(raw);
        return NULL;
    }
    *cap = next_cap;
    return grown;
}

static char *http_recv_all(int32_t fd, size_t *used_out) {
    size_t cap = 4096u, used = 0u;
    char *raw = (char *)malloc(cap);
    if (!raw) return NULL;
    for (;;) {
        if (used + 1u >= cap) {
            raw = grow_recv_buf(raw, &cap);
            if (!raw) return NULL;
        }
        ssize_t n = recv(fd, raw + used, cap - used - 1u, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) {
            fprintf(stderr, "sparkpipe_cli: recv failed: %s\n", strerror(errno));
            free(raw);
            return NULL;
        }
        if (!n) break;
        used += (size_t)n;
    }
    raw[used] = '\0';
    *used_out = used;
    return raw;
}

static int32_t http_parse_response(const char *raw, size_t used, sp_http_resp_t *resp) {
    const char *sep = strstr(raw, "\r\n\r\n");
    int32_t status_code = 0;
    if (!sep) {
        fprintf(stderr, "sparkpipe_cli: malformed HTTP response\n");
        return -1;
    }
    if (sscanf(raw, "HTTP/%*d.%*d %d", &status_code) != 1) {
        fprintf(stderr, "sparkpipe_cli: missing HTTP status line\n");
        return -1;
    }
    size_t hdr_len = (size_t)(sep - raw);
    const char *body = sep + 4u;
    size_t body_len = used - (size_t)(body - raw);
    resp->status_code = status_code;
    if (header_is_chunked(raw, hdr_len))
        return decode_chunked(body, body_len, &resp->body, &resp->body_len);
    resp->body = (char *)malloc(body_len + 1);
    if (!resp->body) return -1;
    memcpy(resp->body, body, body_len);
    resp->body[body_len] = '\0';
    resp->body_len = body_len;
    return 0;
}

static int32_t http_request(const sp_http_req_t *req, sp_http_resp_t *resp) {
    char req_hdr[SP_CLI_PATH_CAP + SP_CLI_HOST_CAP + SP_CLI_TOKEN_CAP + 512];
    size_t body_len = req->body ? strlen(req->body) : 0, used = 0;
    memset(resp, 0, sizeof(*resp));
    if (has_ctl_chars(req->url->host, true) || has_ctl_chars(req->url->path, true) ||
        has_ctl_chars(req->token, false)) {
        fprintf(stderr, "sparkpipe_cli: control character rejected in HTTP header field\n");
        return -1;
    }
    int32_t fd = connect_tcp(req->url->host, req->url->port, req->timeout_sec);
    if (fd < 0) return -1;
    int32_t hdr_len = http_format_header(req, body_len, req_hdr, sizeof(req_hdr));
    if (hdr_len < 0 || (size_t)hdr_len >= sizeof(req_hdr)) {
        close(fd);
        fprintf(stderr, "sparkpipe_cli: request header too large\n");
        return -1;
    }
    if (write_all(fd, req_hdr, (size_t)hdr_len) || (body_len && write_all(fd, req->body, body_len))) {
        close(fd);
        fprintf(stderr, "sparkpipe_cli: send failed: %s\n", strerror(errno));
        return -1;
    }
    char *raw = http_recv_all(fd, &used);
    close(fd);
    if (!raw) return -1;
    int32_t rc = http_parse_response(raw, used, resp);
    free(raw);
    return rc;
}

static bool is_trim_ws(char c) {
    return c == '\n' || c == '\r' || c == ' ' || c == '\t';
}

static int32_t read_token_file(const char *path, char *buf, size_t cap) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "sparkpipe_cli: cannot open token file %s: %s\n", path, strerror(errno));
        return -1;
    }
    size_t n = fread(buf, sizeof(char), cap - 1u, fp);
    fclose(fp);
    while (n > 0u && is_trim_ws(buf[n - 1u])) n--;
    buf[n] = '\0';
    return 0;
}

static int32_t json_escape(const char *src, char *dst, size_t cap) {
    size_t w = 0;
    for (size_t i = 0; src[i]; i++) {
        uint8_t c = (uint8_t)src[i];
        if (c == '"' || c == '\\') {
            if (w + 2 >= cap) return -1;
            dst[w++] = '\\';
            dst[w++] = (char)c;
        } else if (c < 0x20) {
            if (w + 6 >= cap) return -1;
            w += (size_t)snprintf(dst + w, cap - w, "\\u%04x", (uint32_t)c);
        } else {
            if (w + 1 >= cap) return -1;
            dst[w++] = (char)c;
        }
    }
    dst[w] = '\0';
    return 0;
}

static int32_t parse_hex4(const char *s, size_t rem, uint32_t *out) {
    uint32_t v = 0u;
    if (rem < 4u) return -1;
    for (size_t k = 0u; k < 4u; ++k) {
        uint8_t ch = (uint8_t)s[k];
        uint32_t d = 16u;
        if (ch >= '0' && ch <= '9') d = (uint32_t)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = 10u + (uint32_t)(ch - 'a');
        else if (ch >= 'A' && ch <= 'F') d = 10u + (uint32_t)(ch - 'A');
        if (d > 15u) return -1;
        v = (v << 4u) | d;
    }
    *out = v;
    return 0;
}

static size_t encode_utf8_cp(uint32_t cp, char mb[4]) {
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

static int32_t parse_json_unicode_esc(const char *s, size_t len, size_t *idx, char mb[4], size_t *mlen) {
    uint32_t cp = 0u, lo = 0u;
    size_t i = *idx;
    if (parse_hex4(s + i, len - i, &cp)) return -1;
    i += 4u;
    if (cp >= 0xD800u && cp <= 0xDBFFu) {
        if (len - i < 6u || s[i] != '\\' || s[i + 1u] != 'u') return -1;
        if (parse_hex4(s + i + 2u, len - i - 2u, &lo) || lo < 0xDC00u || lo > 0xDFFFu) return -1;
        i += 6u;
        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) return -1;
    if (!cp) return -1;
    *mlen = encode_utf8_cp(cp, mb);
    *idx = i;
    return 0;
}

static int32_t parse_json_esc(const char *s, size_t len, size_t *idx, char mb[4], size_t *mlen) {
    if (*idx >= len) return -1;
    char esc = s[(*idx)++];
    if (esc == 'u') return parse_json_unicode_esc(s, len, idx, mb, mlen);
    *mlen = 1u;
    static const char from[] = "\"\\/bfnrt", to[] = "\"\\/\b\f\n\r\t";
    const char *hit = strchr(from, esc);
    if (!hit) return -1;
    mb[0] = to[hit - from];
    return 0;
}

static int32_t append_json_mb(const sp_str_dst_t *dst, size_t *w, bool *trunc, const char *mb, size_t mlen) {
    if (!dst->out || *trunc) return 0;
    if (*w + mlen >= dst->cap) {
        if (!dst->allow_trunc) return -1;
        *trunc = true;
        return 0;
    }
    memcpy(dst->out + *w, mb, mlen);
    *w += mlen;
    return 0;
}

static int32_t decode_json_char(const char *s, size_t len, size_t *idx, char mb[4], size_t *mlen) {
    uint8_t uc = (uint8_t)s[(*idx)++];
    if (uc < 0x20u) return -1;
    if (uc == '\\') return parse_json_esc(s, len, idx, mb, mlen);
    mb[0] = (char)uc;
    *mlen = 1u;
    return 0;
}

static void finish_json_str(const sp_str_dst_t *dst, size_t w, bool trunc) {
    if (dst->out && dst->cap) dst->out[trunc ? 0u : w] = '\0';
}

static int32_t parse_json_string_token(const char *s, size_t len, size_t *pos, const sp_str_dst_t *dst) {
    size_t i = *pos, w = 0u;
    bool trunc = false;
    if (i >= len || s[i] != '"') return -1;
    i++;
    while (i < len) {
        char mb[4];
        size_t mlen = 1u;
        if (s[i] == '"') {
            finish_json_str(dst, w, trunc);
            *pos = i + 1u;
            return 0;
        }
        if (decode_json_char(s, len, &i, mb, &mlen)) return -1;
        if (append_json_mb(dst, &w, &trunc, mb, mlen)) return -1;
    }
    return -1;
}

static char *read_text_file(const char *path, size_t max_bytes, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "sparkpipe_cli: cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    int64_t fsize = fseek(fp, 0, SEEK_END) ? -1 : ftell(fp);
    if (fsize < 0 || (uint64_t)fsize > max_bytes) {
        fclose(fp);
        fprintf(stderr, "sparkpipe_cli: invalid file size for %s\n", path);
        return NULL;
    }
    rewind(fp);
    char *buf = (char *)malloc((size_t)fsize + 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t nread = fread(buf, sizeof(char), (size_t)fsize, fp);
    fclose(fp);
    buf[nread] = '\0';
    *len_out = nread;
    return buf;
}

static size_t skip_json_ws(const char *buf, size_t nread, size_t pos) {
    while (pos < nread && isspace((uint8_t)buf[pos])) pos++;
    return pos;
}

static int32_t find_stage_pack_path(const char *buf, size_t nread, const char *json_path, char val[4096]) {
    size_t pos = 0u;
    char key[256];
    const sp_str_dst_t kdst = {key, sizeof(key), true}, vdst = {val, 4096u, false};
    while (pos < nread) {
        if (buf[pos] != '"') {
            pos++;
            continue;
        }
        if (parse_json_string_token(buf, nread, &pos, &kdst)) {
            fprintf(stderr, "sparkpipe_cli: malformed JSON string in %s\n", json_path);
            return 1;
        }
        pos = skip_json_ws(buf, nread, pos);
        if (pos >= nread || buf[pos] != ':') continue;
        pos = skip_json_ws(buf, nread, pos + 1u);
        if (strcmp(key, "stage_pack_path")) continue;
        if (parse_json_string_token(buf, nread, &pos, &vdst) || !val[0]) {
            fprintf(stderr, "sparkpipe_cli: stage_pack_path is not a non-empty string in %s\n", json_path);
            return 1;
        }
        return 0;
    }
    fprintf(stderr, "sparkpipe_cli: stage_pack_path not found in %s\n", json_path);
    return 1;
}

static int32_t cmd_pack_path(const char *json_path) {
    size_t nread = 0u;
    char val[4096];
    char *buf = read_text_file(json_path, SP_CLI_MAX_BODY, &nread);
    if (!buf) return 1;
    int32_t rc = find_stage_pack_path(buf, nread, json_path, val);
    free(buf);
    if (!rc) printf("%s\n", val);
    return rc;
}

typedef struct {
    uint32_t state[8];
    uint64_t bit_len;
    uint8_t block[SP_SKL2_SHA256_BLOCK];
    size_t block_len;
} sp_sha256_t;

static uint32_t sp_rotr32(uint32_t x, uint32_t n) {
    return (x >> (n & 31u)) | (x << ((0u - n) & 31u));
}

static void sp_sha256_schedule(const uint8_t block[SP_SKL2_SHA256_BLOCK], uint32_t w[64]) {
    for (uint32_t i = 0u; i < 16u; ++i) {
        size_t o = (size_t)i * sizeof(uint32_t);
        w[i] = ((uint32_t)block[o] << 24u) | ((uint32_t)block[o + 1u] << 16u) |
            ((uint32_t)block[o + 2u] << 8u) | (uint32_t)block[o + 3u];
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        uint32_t s0 = sp_rotr32(w[i - 15u], 7u) ^ sp_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = sp_rotr32(w[i - 2u], 17u) ^ sp_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
}

static void sp_sha256_round(uint32_t s[8], uint32_t ki, uint32_t wi) {
    uint32_t s1 = sp_rotr32(s[4], 6u) ^ sp_rotr32(s[4], 11u) ^ sp_rotr32(s[4], 25u);
    uint32_t t1 = s[7] + s1 + ((s[4] & s[5]) ^ ((~s[4]) & s[6])) + ki + wi;
    uint32_t s0 = sp_rotr32(s[0], 2u) ^ sp_rotr32(s[0], 13u) ^ sp_rotr32(s[0], 22u);
    uint32_t t2 = s0 + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
    for (uint32_t j = 7u; j > 0u; --j) s[j] = s[j - 1u];
    s[4] += t1;
    s[0] = t1 + t2;
}

static void sp_sha256_transform(sp_sha256_t *ctx, const uint8_t block[SP_SKL2_SHA256_BLOCK]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64], s[8];
    sp_sha256_schedule(block, w);
    memcpy(s, ctx->state, sizeof(s));
    for (uint32_t i = 0u; i < 64u; ++i) sp_sha256_round(s, k[i], w[i]);
    for (uint32_t i = 0u; i < 8u; ++i) ctx->state[i] += s[i];
}

static void sp_sha256_compute(const uint8_t *data, size_t len, uint8_t digest[SP_SKL2_SHA256_BYTES]) {
    static const uint32_t iv[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    sp_sha256_t ctx;
    size_t pos = 0u;
    memcpy(ctx.state, iv, sizeof(iv));
    ctx.bit_len = (uint64_t)len * 8u;
    while (pos + SP_SKL2_SHA256_BLOCK <= len) {
        sp_sha256_transform(&ctx, data + pos);
        pos += SP_SKL2_SHA256_BLOCK;
    }
    ctx.block_len = len - pos;
    if (ctx.block_len) memcpy(ctx.block, data + pos, ctx.block_len);
    ctx.block[ctx.block_len++] = 0x80u;
    if (ctx.block_len > SP_SKL2_SHA256_BLOCK - sizeof(uint64_t)) {
        memset(ctx.block + ctx.block_len, 0, SP_SKL2_SHA256_BLOCK - ctx.block_len);
        sp_sha256_transform(&ctx, ctx.block);
        ctx.block_len = 0u;
    }
    memset(ctx.block + ctx.block_len, 0, SP_SKL2_SHA256_BLOCK - sizeof(uint64_t) - ctx.block_len);
    for (uint32_t i = 0u; i < 8u; ++i)
        ctx.block[SP_SKL2_SHA256_BLOCK - 1u - i] = (uint8_t)(ctx.bit_len >> (i * 8u));
    sp_sha256_transform(&ctx, ctx.block);
    for (uint32_t i = 0u; i < 8u; ++i) {
        size_t o = (size_t)i * 4u;
        digest[o] = (uint8_t)(ctx.state[i] >> 24u);
        digest[o + 1u] = (uint8_t)(ctx.state[i] >> 16u);
        digest[o + 2u] = (uint8_t)(ctx.state[i] >> 8u);
        digest[o + 3u] = (uint8_t)ctx.state[i];
    }
}

static uint32_t sp_read_le_word(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static uint64_t sp_read_le_wide(const uint8_t *p) {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) v |= ((uint64_t)p[i]) << (i * 8u);
    return v;
}

static uint8_t *sp_read_bundle_bytes(const char *path, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "sparkpipe_cli: cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    int64_t fsize = fseek(fp, 0, SEEK_END) ? -1 : ftell(fp);
    if (fsize < 0 || fsize > SP_CLI_MAX_BUNDLE) {
        fclose(fp);
        fprintf(stderr, "sparkpipe_cli: invalid bundle size for %s\n", path);
        return NULL;
    }
    rewind(fp);
    size_t n = (size_t)fsize;
    if (n < sizeof(sp_skl2_header_t)) {
        fclose(fp);
        fprintf(stderr, "FAIL %s: truncated header (%zu < %zu)\n", path, n, sizeof(sp_skl2_header_t));
        return NULL;
    }
    uint8_t *raw = (uint8_t *)malloc(n);
    if (!raw || fread(raw, 1u, n, fp) != n) {
        free(raw);
        fclose(fp);
        fprintf(stderr, "sparkpipe_cli: read failed for %s\n", path);
        return NULL;
    }
    fclose(fp);
    *len_out = n;
    return raw;
}

static void sp_take_bytes(const uint8_t *raw, size_t *off, void *dst, size_t n) {
    memcpy(dst, raw + *off, n);
    *off += n;
}

static uint32_t sp_take_le_word(const uint8_t *raw, size_t *off) {
    uint32_t v = sp_read_le_word(raw + *off);
    *off += 4u;
    return v;
}

static uint64_t sp_take_le_wide(const uint8_t *raw, size_t *off) {
    uint64_t v = sp_read_le_wide(raw + *off);
    *off += 8u;
    return v;
}

static size_t sp_unpack_skl2_hdr(const uint8_t *raw, sp_skl2_header_t *hdr) {
    size_t off = 0u, sha_off;
    memset(hdr, 0, sizeof(*hdr));
    sp_take_bytes(raw, &off, hdr->magic, sizeof(hdr->magic));
    hdr->version = sp_take_le_word(raw, &off);
    hdr->header_bytes = sp_take_le_word(raw, &off);
    sp_take_bytes(raw, &off, hdr->arch, sizeof(hdr->arch));
    sp_take_bytes(raw, &off, hdr->primitive_name, sizeof(hdr->primitive_name));
    sp_take_bytes(raw, &off, hdr->primitive_version, sizeof(hdr->primitive_version));
    sha_off = off;
    sp_take_bytes(raw, &off, hdr->sha256, sizeof(hdr->sha256));
    hdr->kernel_count = sp_take_le_word(raw, &off);
    hdr->kernel_table_bytes = sp_take_le_word(raw, &off);
    hdr->manifest_bytes = sp_take_le_wide(raw, &off);
    hdr->cubin_bytes = sp_take_le_wide(raw, &off);
    return sha_off;
}

static int32_t sp_validate_kernel_table(const char *path, const char *kt_ptr, size_t kt, uint32_t count) {
    size_t cursor = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const void *nul = cursor < kt ? memchr(kt_ptr + cursor, '\0', kt - cursor) : NULL;
        if (!nul || (const char *)nul == kt_ptr + cursor) {
            fprintf(stderr, "FAIL %s: malformed kernel name table\n", path);
            return 1;
        }
        cursor = (size_t)((const char *)nul - kt_ptr) + 1u;
    }
    if (cursor != kt) {
        fprintf(stderr, "FAIL %s: trailing bytes in kernel name table\n", path);
        return 1;
    }
    return 0;
}

static int32_t sp_validate_skl2_hdr(const char *path, const uint8_t *raw, size_t n, const sp_skl2_header_t *hdr) {
    static const uint8_t expected_magic[SP_SKL2_MAGIC_LEN] = {'S', 'K', 'L', '2', 'B', 'I', 'N', '\0'};
    uint64_t kt = (uint64_t)hdr->kernel_table_bytes, mb = hdr->manifest_bytes, cb = hdr->cubin_bytes;
    if (memcmp(hdr->magic, expected_magic, sizeof(expected_magic)) ||
        hdr->version != (uint32_t)SP_SKL2_VERSION || hdr->header_bytes != (uint32_t)sizeof(sp_skl2_header_t)) {
        fprintf(stderr, "FAIL %s: bad header magic/version/bytes\n", path);
        return 1;
    }
    if (!memchr(hdr->arch, '\0', sizeof(hdr->arch)) ||
        !memchr(hdr->primitive_name, '\0', sizeof(hdr->primitive_name)) ||
        !memchr(hdr->primitive_version, '\0', sizeof(hdr->primitive_version))) {
        fprintf(stderr, "FAIL %s: invalid header strings or kernel_count\n", path);
        return 1;
    }
    if (!hdr->kernel_count || hdr->kernel_count > (uint32_t)SP_SKL2_MAX_KERNELS) {
        fprintf(stderr, "FAIL %s: invalid header strings or kernel_count\n", path);
        return 1;
    }
    uint64_t rem = (uint64_t)n - (uint64_t)hdr->header_bytes;
    if (kt > rem || mb > rem - kt || cb != rem - kt - mb) {
        fprintf(stderr, "FAIL %s: payload section bounds mismatch\n", path);
        return 1;
    }
    if (mb < 2u || !cb) {
        fprintf(stderr, "FAIL %s: payload section bounds mismatch\n", path);
        return 1;
    }
    if (memchr(raw + hdr->header_bytes + (size_t)kt, '\0', (size_t)mb) !=
        raw + hdr->header_bytes + (size_t)kt + (size_t)mb - 1u) {
        fprintf(stderr, "FAIL %s: manifest not NUL-terminated\n", path);
        return 1;
    }
    return sp_validate_kernel_table(path, (const char *)(raw + hdr->header_bytes), (size_t)kt, hdr->kernel_count);
}

static int32_t cmd_verify_bundle(const char *path) {
    size_t n = 0u;
    uint8_t *raw = sp_read_bundle_bytes(path, &n);
    sp_skl2_header_t hdr;
    uint8_t digest[SP_SKL2_SHA256_BYTES];
    if (!raw) return 1;
    size_t sha_off = sp_unpack_skl2_hdr(raw, &hdr);
    if (sp_validate_skl2_hdr(path, raw, n, &hdr)) {
        free(raw);
        return 1;
    }
    memset(raw + sha_off, 0, sizeof(hdr.sha256));
    sp_sha256_compute(raw, n, digest);
    free(raw);
    if (memcmp(digest, hdr.sha256, sizeof(digest))) {
        fprintf(stderr, "FAIL %s: SHA-256 mismatch\n", path);
        return 1;
    }
    printf("PASS %s: version=%u arch=%s primitive=%s@%s kernels=%u manifest=%" PRIu64 "B cubin=%" PRIu64 "B sha256=",
        path, hdr.version, hdr.arch, hdr.primitive_name, hdr.primitive_version,
        hdr.kernel_count, (uint64_t)(hdr.manifest_bytes - 1u), (uint64_t)hdr.cubin_bytes);
    for (size_t i = 0u; i < sizeof(digest); ++i) printf("%02x", (uint32_t)digest[i]);
    fputc('\n', stdout);
    return 0;
}

static void print_usage(FILE *fp) {
    fprintf(fp,
        "usage:\n"
        "  sparkpipe_cli status <url> [--metrics] [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli swap <hub_url> <model_id> [--force] [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli models <url> [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli reload-kernels <url> [--dir <bundle_dir>] [--token <tok> | --token-file <path>] "
        "[--timeout <sec>]\n"
        "  sparkpipe_cli verify-bundle <file.skl2bin>\n"
        "  sparkpipe_cli pack-path <adapter.json>\n");
}

static int32_t usage_err(void) {
    print_usage(stderr);
    return 2;
}

static int32_t parse_timeout_arg(const char *ts, int32_t *timeout_sec) {
    char *tend = (char *)ts;
    errno = 0;
    int64_t tv = (ts[0] >= '0' && ts[0] <= '9') ? strtol(ts, &tend, 10) : -1L;
    if (errno || tend == ts || *tend) {
        fprintf(stderr, "sparkpipe_cli: invalid --timeout %s\n", ts);
        return -1;
    }
    if (tv < 1L || tv > 86400L) {
        fprintf(stderr, "sparkpipe_cli: invalid --timeout %s\n", ts);
        return -1;
    }
    *timeout_sec = (int32_t)tv;
    return 0;
}

static int32_t parse_one_flag(int32_t argc, char **argv, int32_t *idx, sp_cli_opts_t *o) {
    const char *arg = argv[*idx];
    bool has_next = (*idx + 1) < argc;
    if (!strcmp(arg, "--token") && has_next) {
        snprintf(o->token, o->token_cap, "%s", argv[++(*idx)]);
        return 0;
    }
    if (!strcmp(arg, "--token-file") && has_next) return read_token_file(argv[++(*idx)], o->token, o->token_cap);
    if (!strcmp(arg, "--timeout") && has_next) return parse_timeout_arg(argv[++(*idx)], &o->timeout_sec);
    if (o->allow_metrics && !strcmp(arg, "--metrics")) {
        o->metrics = true;
        return 0;
    }
    if (o->allow_force && !strcmp(arg, "--force")) {
        o->force = true;
        return 0;
    }
    if (o->allow_dir && !strcmp(arg, "--dir") && has_next) {
        o->bundle_dir = argv[++(*idx)];
        return 0;
    }
    fprintf(stderr, "sparkpipe_cli: unknown option %s\n", arg);
    return -1;
}

static int32_t parse_common_flags(int32_t argc, char **argv, int32_t start, sp_cli_opts_t *o) {
    for (int32_t i = start; i < argc; i++) {
        if (parse_one_flag(argc, argv, &i, o)) return -1;
    }
    return 0;
}

static int32_t emit_response(const sp_http_resp_t *resp) {
    if (resp->body_len) {
        (void)fwrite(resp->body, 1u, resp->body_len, stdout);
        if (resp->body[resp->body_len - 1] != '\n') fputc('\n', stdout);
    }
    if (resp->status_code < 200 || resp->status_code >= 300) {
        fprintf(stderr, "sparkpipe_cli: HTTP %d\n", resp->status_code);
        return 1;
    }
    return 0;
}

static int32_t run_http_cmd(const char *method, const char *raw_url, const char *default_path,
    const char *payload, const sp_cli_opts_t *o) {
    sp_url_t url;
    sp_http_resp_t resp;
    if (parse_http_url(raw_url, default_path, &url)) {
        fprintf(stderr, "sparkpipe_cli: invalid url %s\n", raw_url);
        return 2;
    }
    const sp_http_req_t req = {method, o->token, payload, &url, o->timeout_sec};
    if (http_request(&req, &resp)) return 1;
    int32_t rc = emit_response(&resp);
    free(resp.body);
    return rc;
}

static int32_t cmd_reload_kernels(int32_t argc, char **argv, sp_cli_opts_t *o) {
    char escaped[SP_CLI_PATH_CAP * 2], payload[SP_CLI_PATH_CAP * 2 + 64];
    o->allow_dir = true;
    if (argc < 3) return usage_err();
    if (parse_common_flags(argc, argv, 3, o)) return 2;
    if (o->bundle_dir && o->bundle_dir[0]) {
        if (json_escape(o->bundle_dir, escaped, sizeof(escaped))) {
            fprintf(stderr, "sparkpipe_cli: bundle dir too long\n");
            return 2;
        }
        snprintf(payload, sizeof(payload), "{\"dir\":\"%s\"}", escaped);
    } else snprintf(payload, sizeof(payload), "{}");
    return run_http_cmd("POST", argv[2], "/v1/admin/reload_kernels", payload, o);
}

static int32_t cmd_swap(int32_t argc, char **argv, sp_cli_opts_t *o) {
    char escaped[512], payload[640];
    o->allow_force = true;
    if (argc < 4) return usage_err();
    if (parse_common_flags(argc, argv, 4, o)) return 2;
    if (json_escape(argv[3], escaped, sizeof(escaped))) {
        fprintf(stderr, "sparkpipe_cli: model_id too long\n");
        return 2;
    }
    if (o->force) snprintf(payload, sizeof(payload), "{\"model\":\"%s\",\"force\":true}", escaped);
    else snprintf(payload, sizeof(payload), "{\"model\":\"%s\"}", escaped);
    return run_http_cmd("POST", argv[2], "/swap", payload, o);
}

static int32_t cmd_status(int32_t argc, char **argv, sp_cli_opts_t *o) {
    o->allow_metrics = true;
    if (argc < 3) return usage_err();
    if (parse_common_flags(argc, argv, 3, o)) return 2;
    return run_http_cmd("GET", argv[2], o->metrics ? "/metrics" : "/health", NULL, o);
}

static int32_t cmd_models(int32_t argc, char **argv, sp_cli_opts_t *o) {
    if (argc < 3) return usage_err();
    if (parse_common_flags(argc, argv, 3, o)) return 2;
    return run_http_cmd("GET", argv[2], "/v1/models", NULL, o);
}

int main(int argc, char **argv) {
    char token[SP_CLI_TOKEN_CAP] = "";
    sp_cli_opts_t o = {.token = token, .token_cap = sizeof(token), .timeout_sec = SP_CLI_DEFAULT_TIMEOUT};
    signal(SIGPIPE, SIG_IGN);
    if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        print_usage(argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }
    const char *cmd = argv[1];
    if (!strcmp(cmd, "pack-path")) return argc == 3 ? cmd_pack_path(argv[2]) : usage_err();
    if (!strcmp(cmd, "verify-bundle")) return argc == 3 ? cmd_verify_bundle(argv[2]) : usage_err();
    if (!strcmp(cmd, "reload-kernels")) return cmd_reload_kernels(argc, argv, &o);
    if (!strcmp(cmd, "swap")) return cmd_swap(argc, argv, &o);
    if (!strcmp(cmd, "status")) return cmd_status(argc, argv, &o);
    if (!strcmp(cmd, "models")) return cmd_models(argc, argv, &o);
    fprintf(stderr, "sparkpipe_cli: unknown command %s\n", cmd);
    return usage_err();
}
