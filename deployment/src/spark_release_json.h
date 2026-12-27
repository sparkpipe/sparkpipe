#ifndef SPARKPIPE_SPARK_RELEASE_JSON_H
#define SPARKPIPE_SPARK_RELEASE_JSON_H

#include "sparkpipe/spark_release.h"
#include "spark_filesystem.h"
#include "sparkpipe/spark_json.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#ifdef MAP_ANON
#define MAP_ANONYMOUS MAP_ANON
#else
#define MAP_ANONYMOUS 0x20
#endif
#endif

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

typedef struct RelMappedText {
    char *data;
    size_t mapped_bytes;
    uint32_t text_bytes;
} RelMappedText;

static SparkStatus rel_copy_field(char *dst, uint32_t dst_bytes, const char *src) {
    return SparkCopyString(dst, dst_bytes, src == 0 ? "" : src);
}

static int32_t rel_hex_nibble(char ch) {
    if (ch >= '0' && ch <= '9') {
        return (int32_t)(ch - '0');
    }
    if (ch >= 'a' && ch <= 'f') {
        return (int32_t)(ch - 'a') + 10;
    }
    if (ch >= 'A' && ch <= 'F') {
        return (int32_t)(ch - 'A') + 10;
    }
    return -1;
}

static int32_t rel_parse_u16_hex(const char *src, uint32_t avail, uint32_t *code_out) {
    uint32_t val = 0u;
    uint32_t idx;
    if (avail < 4u) {
        return 0;
    }
    for (idx = 0u; idx < 4u; ++idx) {
        int32_t nib = rel_hex_nibble(src[idx]);
        if (nib < 0) {
            return 0;
        }
        val = (val << 4u) | (uint32_t)nib;
    }
    *code_out = val;
    return 1;
}

static SparkStatus rel_emit_utf8(uint32_t cp, char *dst, uint32_t cap, uint32_t *out_len) {
    if (cp == 0u || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    if (cp <= 0x7Fu) {
        if (*out_len + 1u >= cap) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        dst[(*out_len)++] = (char)cp;
        return SPARK_STATUS_OK;
    }
    if (cp <= 0x7FFu) {
        if (*out_len + 2u >= cap) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        dst[(*out_len)++] = (char)(0xC0u | (cp >> 6u));
        dst[(*out_len)++] = (char)(0x80u | (cp & 0x3Fu));
        return SPARK_STATUS_OK;
    }
    if (cp <= 0xFFFFu) {
        if (*out_len + 3u >= cap) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        dst[(*out_len)++] = (char)(0xE0u | (cp >> 12u));
        dst[(*out_len)++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        dst[(*out_len)++] = (char)(0x80u | (cp & 0x3Fu));
        return SPARK_STATUS_OK;
    }
    if (*out_len + 4u >= cap) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    dst[(*out_len)++] = (char)(0xF0u | (cp >> 18u));
    dst[(*out_len)++] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
    dst[(*out_len)++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
    dst[(*out_len)++] = (char)(0x80u | (cp & 0x3Fu));
    return SPARK_STATUS_OK;
}

static SparkStatus rel_decode_unicode_esc(const char *raw, uint32_t raw_len, uint32_t *pos,
    char *dst, uint32_t cap) {
    uint32_t hi = 0u;
    uint32_t lo = 0u;
    uint32_t out_len = (uint32_t)strlen(dst);
    SparkStatus st;
    if (!rel_parse_u16_hex(raw + *pos, raw_len - *pos, &hi)) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    *pos += 4u;
    if (hi >= 0xD800u && hi <= 0xDBFFu) {
        if (raw_len - *pos < 6u || raw[*pos] != '\\' || raw[*pos + 1u] != 'u') {
            return SPARK_STATUS_PARSE_ERROR;
        }
        *pos += 2u;
        if (!rel_parse_u16_hex(raw + *pos, raw_len - *pos, &lo) || lo < 0xDC00u || lo > 0xDFFFu) {
            return SPARK_STATUS_PARSE_ERROR;
        }
        *pos += 4u;
        hi = 0x10000u + (((hi - 0xD800u) << 10u) | (lo - 0xDC00u));
    }
    st = rel_emit_utf8(hi, dst, cap, &out_len);
    dst[out_len] = '\0';
    return st;
}

static int32_t rel_simple_esc(char esc, char *out_ch) {
    switch (esc) {
    case '"':
    case '\\':
    case '/':
        *out_ch = esc;
        return 1;
    case 'b':
        *out_ch = '\b';
        return 1;
    case 'f':
        *out_ch = '\f';
        return 1;
    case 'n':
        *out_ch = '\n';
        return 1;
    case 'r':
        *out_ch = '\r';
        return 1;
    case 't':
        *out_ch = '\t';
        return 1;
    default:
        return 0;
    }
}

static SparkStatus rel_append_char(char ch, char *dst, uint32_t cap, uint32_t *out) {
    if (*out + 1u >= cap) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    dst[(*out)++] = ch;
    dst[*out] = '\0';
    return SPARK_STATUS_OK;
}

static SparkStatus rel_unescape_esc(const char *raw, uint32_t raw_len, uint32_t *pos,
    char *dst, uint32_t cap) {
    char ch;
    char decoded = '\0';
    uint32_t out;
    if (*pos >= raw_len) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    ch = raw[(*pos)++];
    if (ch == 'u') {
        return rel_decode_unicode_esc(raw, raw_len, pos, dst, cap);
    }
    if (!rel_simple_esc(ch, &decoded)) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    out = (uint32_t)strlen(dst);
    return rel_append_char(decoded, dst, cap, &out);
}

static SparkStatus rel_unescape_slice(const char *raw, uint32_t raw_len, char *dst, uint32_t cap) {
    uint32_t pos = 0u;
    uint32_t out = 0u;
    dst[0] = '\0';
    while (pos < raw_len) {
        char ch = raw[pos++];
        SparkStatus st;
        if (ch == '\0') {
            return SPARK_STATUS_PARSE_ERROR;
        }
        if (ch != '\\') {
            st = rel_append_char(ch, dst, cap, &out);
        } else {
            st = rel_unescape_esc(raw, raw_len, &pos, dst, cap);
            out = (uint32_t)strlen(dst);
        }
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rel_copy_json_str(const SparkJsonDocument *doc, int32_t tok_idx, char *dst, uint32_t cap) {
    const SparkJsonToken *tok;
    if (dst == 0 || cap == 0u || doc == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    dst[0] = '\0';
    if (tok_idx < 0) {
        return SPARK_STATUS_NOT_FOUND;
    }
    if ((uint32_t)tok_idx >= doc->token_count || !SparkJsonTokenIsType(doc, tok_idx, SPARK_JSON_TOKEN_STRING)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    tok = &doc->tokens[tok_idx];
    if (tok->start < 0 || tok->end < tok->start || (size_t)tok->end > doc->text_bytes) {
        return SPARK_STATUS_PARSE_ERROR;
    }
    return rel_unescape_slice(doc->text + tok->start, (uint32_t)(tok->end - tok->start), dst, cap);
}

static SparkStatus rel_opt_str(const SparkJsonDocument *doc, int32_t obj_idx, const char *name,
    char *dst, uint32_t cap) {
    int32_t val_idx = SparkJsonFindObjectMember(doc, obj_idx, name);
    if (val_idx < 0) {
        dst[0] = '\0';
        return SPARK_STATUS_OK;
    }
    return rel_copy_json_str(doc, val_idx, dst, cap);
}

static SparkStatus rel_opt_str_def(const SparkJsonDocument *doc, int32_t obj_idx, const char *name,
    const char *fallback, char dst[SPARK_RELEASE_MAX_STRING_BYTES]) {
    int32_t val_idx = SparkJsonFindObjectMember(doc, obj_idx, name);
    if (val_idx < 0) {
        return rel_copy_field(dst, SPARK_RELEASE_MAX_STRING_BYTES, fallback);
    }
    return rel_copy_json_str(doc, val_idx, dst, SPARK_RELEASE_MAX_STRING_BYTES);
}

static SparkStatus rel_opt_word(const SparkJsonDocument *doc, int32_t obj_idx, const char *name,
    uint32_t def_val, uint32_t *out) {
    int32_t val_idx;
    if (out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    val_idx = SparkJsonFindObjectMember(doc, obj_idx, name);
    if (val_idx < 0) {
        *out = def_val;
        return SPARK_STATUS_OK;
    }
    return SparkJsonGetUInt32(doc, val_idx, out);
}

static SparkStatus rel_opt_wide(const SparkJsonDocument *doc, int32_t obj_idx, const char *name,
    uint64_t def_val, uint64_t *out) {
    int32_t val_idx;
    if (out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    val_idx = SparkJsonFindObjectMember(doc, obj_idx, name);
    if (val_idx < 0) {
        *out = def_val;
        return SPARK_STATUS_OK;
    }
    return SparkJsonGetUInt64(doc, val_idx, out);
}

static SparkStatus rel_opt_bool(const SparkJsonDocument *doc, int32_t obj_idx, const char *name,
    bool def_val, bool *out) {
    int32_t val_idx;
    if (out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    val_idx = SparkJsonFindObjectMember(doc, obj_idx, name);
    if (val_idx < 0) {
        *out = def_val;
        return SPARK_STATUS_OK;
    }
    return SparkJsonGetBoolean(doc, val_idx, out);
}

static SparkStatus rel_opt_flag(const SparkJsonDocument *doc, int32_t obj_idx, const char *name,
    uint32_t mask, uint32_t *flags_io) {
    bool def_val = (mask & (SPARK_RELEASE_FILE_FLAG_COMMON | SPARK_RELEASE_FILE_FLAG_RESTART_ON_CHANGE)) != 0u;
    bool val = false;
    SparkStatus st = rel_opt_bool(doc, obj_idx, name, def_val, &val);
    if (st == SPARK_STATUS_OK && val) {
        *flags_io |= mask;
    }
    return st;
}

static SparkStatus rel_map_file_ro(const char *path, RelMappedText *out) {
    struct stat st;
    int32_t fd;
    size_t map_bytes;
    void *region;
    size_t done = 0u;
    memset(out, 0, sizeof(*out));
    fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    if ((uint64_t)st.st_size > (uint64_t)UINT32_MAX) {
        close(fd);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    map_bytes = (size_t)st.st_size + 1u;
    region = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) {
        close(fd);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    while (done < (size_t)st.st_size) {
        ssize_t got = read(fd, (uint8_t *)region + done, (size_t)st.st_size - done);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            munmap(region, map_bytes);
            close(fd);
            return SPARK_STATUS_IO_ERROR;
        }
        if (got == 0) {
            break;
        }
        done += (size_t)got;
    }
    close(fd);
    if (done != (size_t)st.st_size) {
        munmap(region, map_bytes);
        return SPARK_STATUS_IO_ERROR;
    }
    ((char *)region)[done] = '\0';
    out->data = (char *)region;
    out->mapped_bytes = map_bytes;
    out->text_bytes = (uint32_t)done;
    return SPARK_STATUS_OK;
}

static void rel_unmap_file_ro(RelMappedText *mapped) {
    if (mapped->data != NULL && mapped->mapped_bytes != 0u) {
        (void)munmap(mapped->data, mapped->mapped_bytes);
    }
    memset(mapped, 0, sizeof(*mapped));
}

#endif
