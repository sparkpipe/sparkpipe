#ifndef SPARKPIPE_SPARK_RELEASE_CONFINEMENT_H
#define SPARKPIPE_SPARK_RELEASE_CONFINEMENT_H

#include "spark_release_sync.h"

static bool rel_ident_char_ok(char ch) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
        return true;
    }
    return (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
}

static bool rel_token_is_safe(const char *s, bool allow_braces) {
    uint32_t idx;
    if (s == 0 || s[0] == '\0' || strcmp(s, ".") == 0 || strstr(s, "..") != 0) {
        return false;
    }
    for (idx = 0u; s[idx] != '\0'; ++idx) {
        char ch = s[idx];
        if (!rel_ident_char_ok(ch) && (!allow_braces || (ch != '{' && ch != '}'))) {
            return false;
        }
    }
    return true;
}

static bool rel_seg_is_dotdot(const char *seg, uint32_t len) {
    return len == 2u && seg[0] == '.' && seg[1] == '.';
}

static uint32_t rel_next_seg(const char *raw, uint32_t *pos, uint32_t *start_out) {
    uint32_t cur = *pos;
    while (raw[cur] == '/') {
        ++cur;
    }
    *start_out = cur;
    while (raw[cur] != '\0' && raw[cur] != '/') {
        ++cur;
    }
    *pos = cur;
    return cur - *start_out;
}

static bool rel_has_dotdot_seg(const char *path) {
    uint32_t pos = 0u;
    if (path == 0 || path[0] == '\0' || strchr(path, '\\') != 0) {
        return true;
    }
    while (path[pos] != '\0') {
        uint32_t start = 0u;
        uint32_t len = rel_next_seg(path, &pos, &start);
        if (rel_seg_is_dotdot(path + start, len)) {
            return true;
        }
    }
    return false;
}

static SparkStatus rel_emit_canon_seg(RelTextOut *out, const char *seg, uint32_t len, bool need_slash) {
    char tmp[SPARK_RELEASE_MAX_PATH_BYTES];
    SparkStatus st;
    if (len >= sizeof(tmp)) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (need_slash) {
        st = rel_buf_put(out, "/");
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    memcpy(tmp, seg, len);
    tmp[len] = '\0';
    return rel_buf_put(out, tmp);
}

static SparkStatus rel_canonicalize_path(const char *raw, char *out_buf, uint32_t cap) {
    RelTextOut out;
    uint32_t pos = 0u;
    uint32_t count = 0u;
    if (raw == 0 || raw[0] == '\0' || strchr(raw, '\\') != 0) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    if (out_buf == 0 || cap < 2u) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    out_buf[0] = '\0';
    out.dst = out_buf;
    out.cap = cap;
    out.off = 0u;
    while (raw[pos] != '\0') {
        uint32_t start = 0u;
        uint32_t len = rel_next_seg(raw, &pos, &start);
        if (len == 0u || (len == 1u && raw[start] == '.')) {
            continue;
        }
        if (rel_seg_is_dotdot(raw + start, len)) {
            return SPARK_STATUS_SCHEMA_ERROR;
        }
        if (rel_emit_canon_seg(&out, raw + start, len, raw[0] == '/' || count > 0u) != SPARK_STATUS_OK) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        ++count;
    }
    return count > 0u ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

static bool rel_path_within_root(const char *canon_path, const char *canon_root) {
    size_t rlen;
    if (canon_path == 0 || canon_root == 0 || canon_root[0] == '\0') {
        return false;
    }
    rlen = strlen(canon_root);
    if (strncmp(canon_path, canon_root, rlen) != 0) {
        return false;
    }
    return canon_path[rlen] == '/' && canon_path[rlen + 1u] != '\0';
}

#endif
