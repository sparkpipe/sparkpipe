#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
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
    uint8_t magic[SP_SKL2_MAGIC_LEN];
    uint32_t version;
    uint32_t header_bytes;
    char arch[SP_SKL2_ARCH_LEN];
    char primitive_name[SP_SKL2_NAME_LEN];
    char primitive_version[SP_SKL2_VER_LEN];
    uint8_t sha256[SP_SKL2_SHA256_BYTES];
    uint32_t kernel_count;
    uint32_t kernel_table_bytes;
    uint64_t manifest_bytes;
    uint64_t cubin_bytes;
} sp_skl2_header_t;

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

static bool has_ctl_chars(const char *s, bool forbid_space) {
    if (!s) {
        return false;
    }
    for (const uint8_t *p = (const uint8_t *)s; *p != '\0'; ++p) {
        if (*p < 0x20u || *p == 0x7fu || (forbid_space && *p == ' ')) {
            return true;
        }
    }
    return false;
}

static int32_t parse_http_url(const char *raw, const char *default_path, sp_url_t *out) {
    const char *p = raw;
    const char *host_start;
    const char *host_end;
    const char *port_start = NULL;
    const char *path_start;
    size_t host_len;
    size_t port_len;
    size_t path_len;

    if (!raw || !out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (strncmp(p, "http://", sizeof("http://") - 1) == 0) {
        p += sizeof("http://") - 1;
    } else if (strncmp(p, "https://", sizeof("https://") - 1) == 0) {
        fprintf(stderr, "sparkpipe_cli: https requires a local TLS proxy; pass an http:// endpoint\n");
        return -1;
    }
    if (*p == '\0') {
        return -1;
    }

    if (*p == '[') {
        host_start = p + 1;
        host_end = strchr(host_start, ']');
        if (!host_end) {
            return -1;
        }
        p = host_end + 1;
        if (*p == ':') {
            port_start = p + 1;
        }
    } else {
        host_start = p;
        while (*p && *p != ':' && *p != '/') {
            p++;
        }
        host_end = p;
        if (*p == ':') {
            port_start = p + 1;
        }
    }

    host_len = (size_t)(host_end - host_start);
    if (host_len == 0 || host_len >= sizeof(out->host)) {
        return -1;
    }
    memcpy(out->host, host_start, host_len);
    out->host[host_len] = '\0';

    if (port_start) {
        const char *q = port_start;
        while (*q && *q != '/') {
            if (!isdigit((uint8_t)*q)) {
                return -1;
            }
            q++;
        }
        port_len = (size_t)(q - port_start);
        if (port_len == 0 || port_len >= sizeof(out->port)) {
            return -1;
        }
        memcpy(out->port, port_start, port_len);
        out->port[port_len] = '\0';
        path_start = q;
    } else {
        snprintf(out->port, sizeof(out->port), "80");
        path_start = p;
    }

    if (*path_start == '\0' || (path_start[0] == '/' && path_start[1] == '\0')) {
        const char *chosen = default_path ? default_path : "/";
        if (strlen(chosen) >= sizeof(out->path)) {
            return -1;
        }
        snprintf(out->path, sizeof(out->path), "%s", chosen);
    } else {
        path_len = strlen(path_start);
        if (path_len >= sizeof(out->path)) {
            return -1;
        }
        memcpy(out->path, path_start, path_len + 1);
    }
    if (has_ctl_chars(out->host, true) || has_ctl_chars(out->path, true)) {
        return -1;
    }
    return 0;
}

static int32_t connect_tcp(const char *host, const char *port, int32_t timeout_sec) {
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    struct addrinfo *cur;
    int32_t fd = -1;
    int32_t rc;

    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    rc = getaddrinfo(host, port, &hints, &res);
    if (rc != 0) {
        fprintf(stderr, "sparkpipe_cli: resolve %s:%s failed: %s\n", host, port, gai_strerror(rc));
        return -1;
    }

    for (cur = res; cur != NULL; cur = cur->ai_next) {
        struct timeval tv;
        fd = socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol);
        if (fd < 0) {
            continue;
        }
        tv.tv_sec = timeout_sec > 0 ? timeout_sec : SP_CLI_DEFAULT_TIMEOUT;
        tv.tv_usec = 0;
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, cur->ai_addr, cur->ai_addrlen) == 0) {
            break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        fprintf(stderr, "sparkpipe_cli: connect %s:%s failed: %s\n", host, port, strerror(errno));
    }
    return fd;
}

static int32_t write_all(int32_t fd, const char *buf, size_t len) {
    size_t sent = 0;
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

static int32_t decode_chunked(const char *src, size_t src_len, char **out_buf, size_t *out_len) {
    char *dst = (char *)malloc(src_len + 1);
    size_t pos = 0;
    size_t w = 0;

    if (!dst) {
        return -1;
    }
    while (pos < src_len) {
        char *endptr = NULL;
        uint64_t chunk_size;
        const char *crlf = (const char *)memchr(src + pos, '\n', src_len - pos);
        if (!crlf) {
            free(dst);
            return -1;
        }
        chunk_size = strtoul(src + pos, &endptr, 16);
        if (endptr == src + pos) {
            free(dst);
            return -1;
        }
        pos = (size_t)(crlf - src) + 1;
        if (chunk_size == 0) {
            break;
        }
        if (chunk_size > src_len - pos) {
            free(dst);
            return -1;
        }
        memcpy(dst + w, src + pos, chunk_size);
        w += chunk_size;
        pos += chunk_size;
        if (pos < src_len && src[pos] == '\r') {
            pos++;
        }
        if (pos < src_len && src[pos] == '\n') {
            pos++;
        }
    }
    dst[w] = '\0';
    *out_buf = dst;
    *out_len = w;
    return 0;
}

static int32_t header_is_chunked(const char *hdr, size_t hdr_len) {
    const char *p = hdr;
    const char *end = hdr + hdr_len;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t line_len = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (line_len > sizeof("transfer-encoding:") - 1) {
            bool match = true;
            const char *key = "transfer-encoding:";
            size_t klen = strlen(key);
            for (size_t i = 0; i < klen; i++) {
                if (tolower((uint8_t)p[i]) != key[i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                for (size_t i = klen; i + sizeof("chunked") - 1 <= line_len; i++) {
                    bool c = true;
                    const char *needle = "chunked";
                    for (size_t j = 0; j < sizeof("chunked") - 1; j++) {
                        if (tolower((uint8_t)p[i + j]) != needle[j]) {
                            c = false;
                            break;
                        }
                    }
                    if (c) {
                        return 1;
                    }
                }
            }
        }
        if (!nl) {
            break;
        }
        p = nl + 1;
    }
    return 0;
}

static int32_t http_request(const char *method, const sp_url_t *u, const char *token,
                        const char *req_body, int32_t timeout_sec, sp_http_resp_t *resp) {
    int32_t fd;
    char req_hdr[SP_CLI_PATH_CAP + SP_CLI_HOST_CAP + SP_CLI_TOKEN_CAP + 512];
    int32_t hdr_len;
    size_t body_len = req_body ? strlen(req_body) : 0;
    size_t cap = 4096;
    size_t used = 0;
    char *raw = NULL;
    char *sep;
    size_t resp_hdr_len;
    const char *resp_body;
    size_t resp_body_len;
    int32_t status_code = 0;

    memset(resp, 0, sizeof(*resp));
    if (has_ctl_chars(u->host, true) || has_ctl_chars(u->path, true) || has_ctl_chars(token, false)) {
        fprintf(stderr, "sparkpipe_cli: control character rejected in HTTP header field\n");
        return -1;
    }
    fd = connect_tcp(u->host, u->port, timeout_sec);
    if (fd < 0) {
        return -1;
    }

    if (token && token[0] != '\0') {
        if (req_body) {
            hdr_len = snprintf(req_hdr, sizeof(req_hdr),
                "%s %s HTTP/1.1\r\nHost: %s:%s\r\nAuthorization: Bearer %s\r\n"
                "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                method, u->path, u->host, u->port, token, body_len);
        } else {
            hdr_len = snprintf(req_hdr, sizeof(req_hdr),
                "%s %s HTTP/1.1\r\nHost: %s:%s\r\nAuthorization: Bearer %s\r\n"
                "Connection: close\r\n\r\n",
                method, u->path, u->host, u->port, token);
        }
    } else if (req_body) {
        hdr_len = snprintf(req_hdr, sizeof(req_hdr),
            "%s %s HTTP/1.1\r\nHost: %s:%s\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            method, u->path, u->host, u->port, body_len);
    } else {
        hdr_len = snprintf(req_hdr, sizeof(req_hdr),
            "%s %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n",
            method, u->path, u->host, u->port);
    }

    if (hdr_len < 0 || (size_t)hdr_len >= sizeof(req_hdr)) {
        close(fd);
        fprintf(stderr, "sparkpipe_cli: request header too large\n");
        return -1;
    }
    if (write_all(fd, req_hdr, (size_t)hdr_len) != 0 ||
        (body_len > 0 && write_all(fd, req_body, body_len) != 0)) {
        close(fd);
        fprintf(stderr, "sparkpipe_cli: send failed: %s\n", strerror(errno));
        return -1;
    }

    raw = (char *)malloc(cap);
    if (!raw) {
        close(fd);
        return -1;
    }
    for (;;) {
        ssize_t n;
        if (used + 1 >= cap) {
            size_t next_cap = cap * 2;
            char *grown;
            if (next_cap > (size_t)SP_CLI_MAX_BODY) {
                free(raw);
                close(fd);
                fprintf(stderr, "sparkpipe_cli: response exceeded limit\n");
                return -1;
            }
            grown = (char *)realloc(raw, next_cap);
            if (!grown) {
                free(raw);
                close(fd);
                return -1;
            }
            raw = grown;
            cap = next_cap;
        }
        n = recv(fd, raw + used, cap - used - 1, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(raw);
            close(fd);
            fprintf(stderr, "sparkpipe_cli: recv failed: %s\n", strerror(errno));
            return -1;
        }
        if (n == 0) {
            break;
        }
        used += (size_t)n;
    }
    close(fd);
    raw[used] = '\0';

    sep = strstr(raw, "\r\n\r\n");
    if (!sep) {
        free(raw);
        fprintf(stderr, "sparkpipe_cli: malformed HTTP response\n");
        return -1;
    }
    if (sscanf(raw, "HTTP/%*d.%*d %d", &status_code) != 1) {
        free(raw);
        fprintf(stderr, "sparkpipe_cli: missing HTTP status line\n");
        return -1;
    }
    resp_hdr_len = (size_t)(sep - raw);
    resp_body = sep + sizeof("\r\n\r\n") - 1;
    resp_body_len = used - (size_t)(resp_body - raw);
    resp->status_code = status_code;

    if (header_is_chunked(raw, resp_hdr_len)) {
        int32_t dec_rc = decode_chunked(resp_body, resp_body_len, &resp->body, &resp->body_len);
        free(raw);
        return dec_rc;
    }
    resp->body = (char *)malloc(resp_body_len + 1);
    if (!resp->body) {
        free(raw);
        return -1;
    }
    memcpy(resp->body, resp_body, resp_body_len);
    resp->body[resp_body_len] = '\0';
    resp->body_len = resp_body_len;
    free(raw);
    return 0;
}

static int32_t read_token_file(const char *path, char *buf, size_t cap) {
    FILE *fp = fopen(path, "rb");
    size_t n;
    if (!fp) {
        fprintf(stderr, "sparkpipe_cli: cannot open token file %s: %s\n", path, strerror(errno));
        return -1;
    }
    n = fread(buf, sizeof(char), cap - 1, fp);
    fclose(fp);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ' || buf[n - 1] == '\t')) {
        n--;
    }
    buf[n] = '\0';
    return 0;
}

static int32_t json_escape(const char *src, char *dst, size_t cap) {
    size_t w = 0;
    for (size_t i = 0; src[i] != '\0'; i++) {
        uint8_t c = (uint8_t)src[i];
        if (c == '"' || c == '\\') {
            if (w + 2 >= cap) {
                return -1;
            }
            dst[w++] = '\\';
            dst[w++] = (char)c;
        } else if (c < 0x20) {
            if (w + 6 >= cap) {
                return -1;
            }
            w += (size_t)snprintf(dst + w, cap - w, "\\u%04x", (uint32_t)c);
        } else {
            if (w + 1 >= cap) {
                return -1;
            }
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
        uint32_t d = (ch >= '0' && ch <= '9') ? (uint32_t)(ch - '0') : (ch >= 'a' && ch <= 'f') ? (10u + (uint32_t)(ch -
            'a')) : (ch >= 'A' && ch <= 'F') ? (10u + (uint32_t)(ch - 'A')) : 16u;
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
    uint32_t cp = 0u;
    uint32_t lo = 0u;
    size_t i = *idx;
    if (parse_hex4(s + i, len - i, &cp) != 0) {
        return -1;
    }
    i += 4u;
    if (cp >= 0xD800u && cp <= 0xDBFFu) {
        if (len - i < 6u || s[i] != '\\' || s[i + 1u] != 'u' ||
            parse_hex4(s + i + 2u, len - i - 2u, &lo) != 0 ||
            lo < 0xDC00u || lo > 0xDFFFu) {
            return -1;
        }
        i += 6u;
        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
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

static int32_t parse_json_esc(const char *s, size_t len, size_t *idx, char mb[4], size_t *mlen) {
    char esc;
    if (*idx >= len) {
        return -1;
    }
    esc = s[(*idx)++];
    if (esc == 'u') {
        return parse_json_unicode_esc(s, len, idx, mb, mlen);
    }
    *mlen = 1u;
    switch (esc) {
        case '"': mb[0] = '"';
            return 0;
        case '\\': mb[0] = '\\';
            return 0;
        case '/': mb[0] = '/';
            return 0;
        case 'b': mb[0] = '\b';
            return 0;
        case 'f': mb[0] = '\f';
            return 0;
        case 'n': mb[0] = '\n';
            return 0;
        case 'r': mb[0] = '\r';
            return 0;
        case 't': mb[0] = '\t';
            return 0;
        default: return -1;
    }
}

static int32_t parse_json_string_token(
    const char *s,
    size_t len,
    size_t *pos,
    char *out,
    size_t cap,
    bool allow_trunc)
{
    size_t i = *pos;
    size_t w = 0u;
    bool trunc = false;
    if (i >= len || s[i] != '"') {
        return -1;
    }
    i++;
    while (i < len) {
        uint8_t uc = (uint8_t)s[i++];
        char mb[4];
        size_t mlen = 1u;
        if (uc == '"') {
            if (out && cap > 0u) {
                out[trunc ? 0u : w] = '\0';
            }
            *pos = i;
            return 0;
        }
        if (uc < 0x20u) {
            return -1;
        }
        if (uc == '\\') {
            if (parse_json_esc(s, len, &i, mb, &mlen) != 0) {
                return -1;
            }
        } else {
            mb[0] = (char)uc;
        }
        if (out && !trunc) {
            if (w + mlen >= cap) {
                if (!allow_trunc) {
                    return -1;
                }
                trunc = true;
            } else {
                memcpy(out + w, mb, mlen);
                w += mlen;
            }
        }
    }
    return -1;
}

static int32_t cmd_pack_path(const char *json_path) {
    FILE *fp = fopen(json_path, "rb");
    int64_t fsize;
    char *buf;
    size_t nread;
    size_t pos = 0;
    char key[256], val[4096];

    if (!fp) {
        fprintf(stderr, "sparkpipe_cli: cannot open %s: %s\n", json_path, strerror(errno));
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0 || (fsize = ftell(fp)) < 0 || fsize > SP_CLI_MAX_BODY) {
        fclose(fp);
        fprintf(stderr, "sparkpipe_cli: invalid file size for %s\n", json_path);
        return 1;
    }
    rewind(fp);
    buf = (char *)malloc((size_t)fsize + 1);
    if (!buf) {
        fclose(fp);
        return 1;
    }
    nread = fread(buf, sizeof(char), (size_t)fsize, fp);
    fclose(fp);
    buf[nread] = '\0';

    while (pos < nread) {
        if (buf[pos] != '"') {
            pos++;
            continue;
        }
        if (parse_json_string_token(buf, nread, &pos, key, sizeof(key), true) != 0) {
            free(buf);
            fprintf(stderr, "sparkpipe_cli: malformed JSON string in %s\n", json_path);
            return 1;
        }
        while (pos < nread && isspace((uint8_t)buf[pos])) pos++;
        if (pos < nread && buf[pos] == ':') {
            pos++;
            while (pos < nread && isspace((uint8_t)buf[pos])) pos++;
            if (strcmp(key, "stage_pack_path") == 0) {
                if (parse_json_string_token(buf, nread, &pos, val, sizeof(val), false) != 0 || val[0] == '\0') {
                    free(buf);
                    fprintf(stderr, "sparkpipe_cli: stage_pack_path is not a non-empty string in %s\n", json_path);
                    return 1;
                }
                printf("%s\n", val);
                free(buf);
                return 0;
            }
        }
    }

    free(buf);
    fprintf(stderr, "sparkpipe_cli: stage_pack_path not found in %s\n", json_path);
    return 1;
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
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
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
    a = ctx->state[0];
        b = ctx->state[1];
        c = ctx->state[2];
        d = ctx->state[3];
    e = ctx->state[4];
        f = ctx->state[5];
        g = ctx->state[6];
        h = ctx->state[7];
    for (uint32_t i = 0u; i < 64u; ++i) {
        uint32_t s1 = sp_rotr32(e, 6u) ^ sp_rotr32(e, 11u) ^ sp_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = sp_rotr32(a, 2u) ^ sp_rotr32(a, 13u) ^ sp_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g;
            g = f;
            f = e;
            e = d + t1;
        d = c;
            c = b;
            b = a;
            a = t1 + t2;
    }
    ctx->state[0] += a;
        ctx->state[1] += b;
        ctx->state[2] += c;
        ctx->state[3] += d;
    ctx->state[4] += e;
        ctx->state[5] += f;
        ctx->state[6] += g;
        ctx->state[7] += h;
}

static void sp_sha256_compute(const uint8_t *data, size_t len, uint8_t digest[SP_SKL2_SHA256_BYTES]) {
    sp_sha256_t ctx;
    static const uint32_t iv[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t pos = 0u;
    memcpy(ctx.state, iv, sizeof(iv));
    ctx.bit_len = (uint64_t)len * 8u;
    ctx.block_len = 0u;
    while (pos + SP_SKL2_SHA256_BLOCK <= len) {
        sp_sha256_transform(&ctx, data + pos);
        pos += SP_SKL2_SHA256_BLOCK;
    }
    ctx.block_len = len - pos;
    if (ctx.block_len > 0u) {
        memcpy(ctx.block, data + pos, ctx.block_len);
    }
    ctx.block[ctx.block_len++] = 0x80u;
    if (ctx.block_len > SP_SKL2_SHA256_BLOCK - sizeof(uint64_t)) {
        memset(ctx.block + ctx.block_len, 0, SP_SKL2_SHA256_BLOCK - ctx.block_len);
        sp_sha256_transform(&ctx, ctx.block);
        ctx.block_len = 0u;
    }
    memset(ctx.block + ctx.block_len, 0, SP_SKL2_SHA256_BLOCK - sizeof(uint64_t) - ctx.block_len);
    for (uint32_t i = 0u; i < (uint32_t)sizeof(uint64_t); ++i) {
        ctx.block[SP_SKL2_SHA256_BLOCK - 1u - i] = (uint8_t)(ctx.bit_len >> (i * 8u));
    }
    sp_sha256_transform(&ctx, ctx.block);
    for (uint32_t i = 0u; i < 8u; ++i) {
        size_t o = (size_t)i * sizeof(uint32_t);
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
    for (uint32_t i = 0u; i < (uint32_t)sizeof(uint64_t); ++i) {
        v |= ((uint64_t)p[i]) << (i * 8u);
    }
    return v;
}

static uint8_t *sp_read_bundle_bytes(const char *path, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    int64_t fsize;
    size_t n;
    uint8_t *raw;
    if (!fp) {
        fprintf(stderr, "sparkpipe_cli: cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0 || (fsize = ftell(fp)) < 0 || fsize > SP_CLI_MAX_BUNDLE) {
        fclose(fp);
        fprintf(stderr, "sparkpipe_cli: invalid bundle size for %s\n", path);
        return NULL;
    }
    rewind(fp);
    n = (size_t)fsize;
    if (n < sizeof(sp_skl2_header_t)) {
        fclose(fp);
        fprintf(stderr, "FAIL %s: truncated header (%zu < %zu)\n",
            path, n, sizeof(sp_skl2_header_t));
        return NULL;
    }
    raw = (uint8_t *)malloc(n);
    if (!raw || fread(raw, sizeof(uint8_t), n, fp) != n) {
        free(raw);
        fclose(fp);
        fprintf(stderr, "sparkpipe_cli: read failed for %s\n", path);
        return NULL;
    }
    fclose(fp);
    *len_out = n;
    return raw;
}

static size_t sp_unpack_skl2_hdr(const uint8_t *raw, sp_skl2_header_t *hdr) {
    size_t off = 0u;
    size_t sha_off;
    memset(hdr, 0, sizeof(*hdr));
    memcpy(hdr->magic, raw + off, sizeof(hdr->magic));
    off += sizeof(hdr->magic);
    hdr->version = sp_read_le_word(raw + off);
    off += sizeof(uint32_t);
    hdr->header_bytes = sp_read_le_word(raw + off);
    off += sizeof(uint32_t);
    memcpy(hdr->arch, raw + off, sizeof(hdr->arch));
    off += sizeof(hdr->arch);
    memcpy(hdr->primitive_name, raw + off, sizeof(hdr->primitive_name));
    off += sizeof(hdr->primitive_name);
    memcpy(hdr->primitive_version, raw + off, sizeof(hdr->primitive_version));
    off += sizeof(hdr->primitive_version);
    sha_off = off;
    memcpy(hdr->sha256, raw + off, sizeof(hdr->sha256));
    off += sizeof(hdr->sha256);
    hdr->kernel_count = sp_read_le_word(raw + off);
    off += sizeof(uint32_t);
    hdr->kernel_table_bytes = sp_read_le_word(raw + off);
    off += sizeof(uint32_t);
    hdr->manifest_bytes = sp_read_le_wide(raw + off);
    off += sizeof(uint64_t);
    hdr->cubin_bytes = sp_read_le_wide(raw + off);
    return sha_off;
}

static int32_t sp_validate_skl2_hdr(const char *path, const uint8_t *raw, size_t n, const sp_skl2_header_t *hdr) {
    static const uint8_t expected_magic[SP_SKL2_MAGIC_LEN] = {'S', 'K', 'L', '2', 'B', 'I', 'N', '\0'};
    uint64_t rem;
    uint64_t kt = (uint64_t)hdr->kernel_table_bytes;
    uint64_t mb = hdr->manifest_bytes;
    uint64_t cb = hdr->cubin_bytes;
    const char *kt_ptr;
    size_t cursor = 0u;
    if (memcmp(hdr->magic, expected_magic, sizeof(expected_magic)) != 0 ||
        hdr->version != (uint32_t)SP_SKL2_VERSION ||
        hdr->header_bytes != (uint32_t)sizeof(sp_skl2_header_t)) {
        fprintf(stderr, "FAIL %s: bad header magic/version/bytes\n", path);
        return 1;
    }
    if (memchr(hdr->arch, '\0', sizeof(hdr->arch)) == NULL ||
        memchr(hdr->primitive_name, '\0', sizeof(hdr->primitive_name)) == NULL ||
        memchr(hdr->primitive_version, '\0', sizeof(hdr->primitive_version)) == NULL ||
        hdr->kernel_count == 0u || hdr->kernel_count > (uint32_t)SP_SKL2_MAX_KERNELS) {
        fprintf(stderr, "FAIL %s: invalid header strings or kernel_count\n", path);
        return 1;
    }
    rem = (uint64_t)n - (uint64_t)hdr->header_bytes;
    if (kt > rem || mb > rem - kt || cb != rem - kt - mb || mb < 2u || cb == 0u) {
        fprintf(stderr, "FAIL %s: payload section bounds mismatch\n", path);
        return 1;
    }
    if (memchr(raw + hdr->header_bytes + (size_t)kt, '\0', (size_t)mb) !=
        raw + hdr->header_bytes + (size_t)kt + (size_t)mb - 1u) {
        fprintf(stderr, "FAIL %s: manifest not NUL-terminated\n", path);
        return 1;
    }
    kt_ptr = (const char *)(raw + hdr->header_bytes);
    for (uint32_t i = 0u; i < hdr->kernel_count; ++i) {
        const void *nul = cursor < (size_t)kt
            ? memchr(kt_ptr + cursor, '\0', (size_t)kt - cursor) : NULL;
        if (nul == NULL || (const char *)nul == kt_ptr + cursor) {
            fprintf(stderr, "FAIL %s: malformed kernel name table\n", path);
            return 1;
        }
        cursor = (size_t)((const char *)nul - kt_ptr) + 1u;
    }
    if (cursor != (size_t)kt) {
        fprintf(stderr, "FAIL %s: trailing bytes in kernel name table\n", path);
        return 1;
    }
    return 0;
}

static int32_t cmd_verify_bundle(const char *path) {
    size_t n = 0u;
    uint8_t *raw = sp_read_bundle_bytes(path, &n);
    sp_skl2_header_t hdr;
    size_t sha_off;
    uint8_t digest[SP_SKL2_SHA256_BYTES];
    if (!raw) {
        return 1;
    }
    sha_off = sp_unpack_skl2_hdr(raw, &hdr);
    if (sp_validate_skl2_hdr(path, raw, n, &hdr) != 0) {
        free(raw);
        return 1;
    }
    memset(raw + sha_off, 0, sizeof(hdr.sha256));
    sp_sha256_compute(raw, n, digest);
    free(raw);
    if (memcmp(digest, hdr.sha256, sizeof(digest)) != 0) {
        fprintf(stderr, "FAIL %s: SHA-256 mismatch\n", path);
        return 1;
    }
    printf("PASS %s: version=%u arch=%s primitive=%s@%s kernels=%u "
        "manifest=%lluB cubin=%lluB sha256=",
        path, hdr.version, hdr.arch, hdr.primitive_name, hdr.primitive_version,
        hdr.kernel_count, (uint64_t)(hdr.manifest_bytes - 1u),
        (uint64_t)hdr.cubin_bytes);
    for (size_t i = 0u; i < sizeof(digest); ++i) {
        printf("%02x", (uint32_t)digest[i]);
    }
    fputc('\n', stdout);
    return 0;
}

static void print_usage(FILE *fp) {
    fprintf(fp,
        "usage:\n"
        "  sparkpipe_cli status <url> [--metrics] [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli swap <hub_url> <model_id> [--force] [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli models <url> [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli reload-kernels <url> [--dir <bundle_dir>] [--token <tok> | --token-file <path>] [--timeout <s"
            "ec>]\n"
        "  sparkpipe_cli verify-bundle <file.skl2bin>\n"
        "  sparkpipe_cli pack-path <adapter.json>\n");
}

static int32_t parse_common_flags(int32_t argc, char **argv, int32_t start, char *token, size_t token_cap,
                              int32_t *timeout_sec, bool *metrics, bool *force, const char **bundle_dir) {
    for (int32_t i = start; i < argc; i++) {
        if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) {
            snprintf(token, token_cap, "%s", argv[++i]);
        } else if (strcmp(argv[i], "--token-file") == 0 && i + 1 < argc) {
            if (read_token_file(argv[++i], token, token_cap) != 0) {
                return -1;
            }
        } else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) {
            const char *ts = argv[++i];
            char *tend = (char *)ts;
            errno = 0;
            int64_t tv = (ts[0] >= '0' && ts[0] <= '9') ? strtol(ts, &tend, 10) : -1L;
            if (errno != 0 || tend == ts || *tend != '\0' || tv < 1L || tv > 86400L) {
                fprintf(stderr, "sparkpipe_cli: invalid --timeout %s\n", ts);
                return -1;
            }
            *timeout_sec = (int32_t)tv;
        } else if (metrics && strcmp(argv[i], "--metrics") == 0) {
            *metrics = true;
        } else if (force && strcmp(argv[i], "--force") == 0) {
            *force = true;
        } else if (bundle_dir && strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            *bundle_dir = argv[++i];
        } else {
            fprintf(stderr, "sparkpipe_cli: unknown option %s\n", argv[i]);
            return -1;
        }
    }
    return 0;
}

static int32_t emit_response(const sp_http_resp_t *resp) {
    if (resp->body_len > 0) {
        (void)fwrite(resp->body, sizeof(char), resp->body_len, stdout);
        if (resp->body[resp->body_len - 1] != '\n') {
            fputc('\n', stdout);
        }
    }
    if (resp->status_code < 200 || resp->status_code >= 300) {
        fprintf(stderr, "sparkpipe_cli: HTTP %d\n", resp->status_code);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *cmd;
    char token[SP_CLI_TOKEN_CAP];
    int32_t timeout_sec = SP_CLI_DEFAULT_TIMEOUT;
    sp_url_t url;
    sp_http_resp_t resp;

    signal(SIGPIPE, SIG_IGN);
    token[0] = '\0';
    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        print_usage(argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }

    cmd = argv[1];
    if (strcmp(cmd, "pack-path") == 0) {
        if (argc != 3) {
            print_usage(stderr);
            return 2;
        }
        return cmd_pack_path(argv[2]);
    }

    if (strcmp(cmd, "verify-bundle") == 0) {
        if (argc != 3) {
            print_usage(stderr);
            return 2;
        }
        return cmd_verify_bundle(argv[2]);
    }

    if (strcmp(cmd, "reload-kernels") == 0) {
        const char *bundle_dir = NULL;
        char escaped[SP_CLI_PATH_CAP * 2];
        char payload[SP_CLI_PATH_CAP * 2 + 64];
        int32_t rc;
        if (argc < 3) {
            print_usage(stderr);
            return 2;
        }
        if (parse_common_flags(argc, argv, 3, token, sizeof(token), &timeout_sec, NULL, NULL, &bundle_dir) != 0) {
            return 2;
        }
        if (parse_http_url(argv[2], "/v1/admin/reload_kernels", &url) != 0) {
            fprintf(stderr, "sparkpipe_cli: invalid url %s\n", argv[2]);
            return 2;
        }
        if (bundle_dir && bundle_dir[0] != '\0') {
            if (json_escape(bundle_dir, escaped, sizeof(escaped)) != 0) {
                fprintf(stderr, "sparkpipe_cli: bundle dir too long\n");
                return 2;
            }
            snprintf(payload, sizeof(payload), "{\"dir\":\"%s\"}", escaped);
        } else {
            snprintf(payload, sizeof(payload), "{}");
        }
        if (http_request("POST", &url, token, payload, timeout_sec, &resp) != 0) {
            return 1;
        }
        rc = emit_response(&resp);
        free(resp.body);
        return rc;
    }

    if (strcmp(cmd, "status") == 0) {
        bool metrics = false;
        int32_t rc;
        if (argc < 3) {
            print_usage(stderr);
            return 2;
        }
        if (parse_common_flags(argc, argv, 3, token, sizeof(token), &timeout_sec, &metrics, NULL, NULL) != 0) {
            return 2;
        }
        if (parse_http_url(argv[2], metrics ? "/metrics" : "/health", &url) != 0) {
            fprintf(stderr, "sparkpipe_cli: invalid url %s\n", argv[2]);
            return 2;
        }
        if (http_request("GET", &url, token, NULL, timeout_sec, &resp) != 0) {
            return 1;
        }
        rc = emit_response(&resp);
        free(resp.body);
        return rc;
    }

    if (strcmp(cmd, "models") == 0) {
        int32_t rc;
        if (argc < 3) {
            print_usage(stderr);
            return 2;
        }
        if (parse_common_flags(argc, argv, 3, token, sizeof(token), &timeout_sec, NULL, NULL, NULL) != 0) {
            return 2;
        }
        if (parse_http_url(argv[2], "/v1/models", &url) != 0) {
            fprintf(stderr, "sparkpipe_cli: invalid url %s\n", argv[2]);
            return 2;
        }
        if (http_request("GET", &url, token, NULL, timeout_sec, &resp) != 0) {
            return 1;
        }
        rc = emit_response(&resp);
        free(resp.body);
        return rc;
    }

    if (strcmp(cmd, "swap") == 0) {
        bool force = false;
        char escaped[512];
        char payload[640];
        int32_t rc;
        if (argc < 4) {
            print_usage(stderr);
            return 2;
        }
        if (parse_common_flags(argc, argv, 4, token, sizeof(token), &timeout_sec, NULL, &force, NULL) != 0) {
            return 2;
        }
        if (parse_http_url(argv[2], "/swap", &url) != 0) {
            fprintf(stderr, "sparkpipe_cli: invalid url %s\n", argv[2]);
            return 2;
        }
        if (json_escape(argv[3], escaped, sizeof(escaped)) != 0) {
            fprintf(stderr, "sparkpipe_cli: model_id too long\n");
            return 2;
        }
        if (force) {
            snprintf(payload, sizeof(payload), "{\"model\":\"%s\",\"force\":true}", escaped);
        } else {
            snprintf(payload, sizeof(payload), "{\"model\":\"%s\"}", escaped);
        }
        if (http_request("POST", &url, token, payload, timeout_sec, &resp) != 0) {
            return 1;
        }
        rc = emit_response(&resp);
        free(resp.body);
        return rc;
    }

    fprintf(stderr, "sparkpipe_cli: unknown command %s\n", cmd);
    print_usage(stderr);
    return 2;
}
