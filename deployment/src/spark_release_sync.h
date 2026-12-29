#ifndef SPARKPIPE_SPARK_RELEASE_SYNC_H
#define SPARKPIPE_SPARK_RELEASE_SYNC_H

#include "spark_release_json.h"

#if defined(__linux__)
#include <sys/syscall.h>
#endif
#ifndef AT_FDCWD
#define AT_FDCWD (-100)
#endif

#define REL_STREAM_CHUNK_BYTES 65536u

typedef struct RelExpandCtx {
    const SparkReleaseManifest *manifest;
    const SparkReleaseNodeIdentity *identity;
    const SparkReleaseRole *role;
    uint32_t depth;
} RelExpandCtx;

typedef struct RelTextOut {
    char *dst;
    uint32_t cap, off;
} RelTextOut;

static SparkStatus rel_buf_put(RelTextOut *out, const char *text) {
    uint32_t idx = 0u;
    if (out == 0 || out->dst == 0 || text == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    while (text[idx] != '\0') {
        if (out->off + 1u >= out->cap) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        out->dst[out->off++] = text[idx++];
    }
    out->dst[out->off] = '\0';
    return SPARK_STATUS_OK;
}

static SparkStatus rel_buf_put_word(RelTextOut *out, uint32_t val) {
    char num[32];
    snprintf(num, sizeof(num), "%u", val);
    return rel_buf_put(out, num);
}

static SparkStatus rel_buf_put_hex(RelTextOut *out, uint32_t val) {
    char num[16];
    snprintf(num, sizeof(num), "%x", val);
    return rel_buf_put(out, num);
}

static SparkStatus rel_buf_put_wide(RelTextOut *out, uint64_t val) {
    char num[32];
    snprintf(num, sizeof(num), "%" PRIu64, val);
    return rel_buf_put(out, num);
}

static SparkStatus rel_expand_ctx(const char *src, const RelExpandCtx *ctx, char *dst, uint32_t cap);

static SparkStatus rel_expand_nested(const char *nested_src, const RelExpandCtx *ctx, RelTextOut *out) {
    RelExpandCtx sub = *ctx;
    SparkStatus st;
    sub.depth = ctx->depth + 1u;
    st = rel_expand_ctx(nested_src, &sub, out->dst + out->off, out->cap - out->off);
    if (st == SPARK_STATUS_OK) {
        out->off = (uint32_t)strlen(out->dst);
    }
    return st;
}

static int32_t rel_match_tag(const char *cursor, const char *tag, uint32_t *advance) {
    size_t len = strlen(tag);
    if (strncmp(cursor, tag, len) == 0) {
        *advance = (uint32_t)len;
        return 1;
    }
    return 0;
}

static SparkStatus rel_expand_token(const char *cursor, const RelExpandCtx *ctx,
    RelTextOut *out, uint32_t *advance) {
    uint32_t rc_val = ctx->identity->rank_count != 0u ? ctx->identity->rank_count : ctx->manifest->rank_count;
    if (rel_match_tag(cursor, "{install_root}", advance)) {
        return rel_expand_nested(ctx->manifest->install_root, ctx, out);
    }
    if (rel_match_tag(cursor, "{state_root}", advance)) {
        return rel_expand_nested(ctx->manifest->state_root, ctx, out);
    }
    if (rel_match_tag(cursor, "{host}", advance)) {
        return rel_buf_put(out, ctx->identity->host);
    }
    if (rel_match_tag(cursor, "{rank}", advance)) {
        return rel_buf_put_word(out, ctx->identity->rank);
    }
    if (rel_match_tag(cursor, "{rank_hex}", advance)) {
        return rel_buf_put_hex(out, ctx->identity->rank);
    }
    if (rel_match_tag(cursor, "{rank_count}", advance)) {
        return rel_buf_put_word(out, rc_val);
    }
    if (rel_match_tag(cursor, "{max_active}", advance)) {
        return rel_buf_put_word(out, ctx->manifest->max_active_sequence_count);
    }
    if (rel_match_tag(cursor, "{release_id}", advance)) {
        return rel_buf_put(out, ctx->manifest->release_id);
    }
    if (rel_match_tag(cursor, "{generation}", advance)) {
        return rel_buf_put_wide(out, ctx->manifest->generation);
    }
    if (rel_match_tag(cursor, "{role}", advance)) {
        return rel_buf_put(out, ctx->role == 0 ? "sparkpipe" : ctx->role->name);
    }
    *advance = 1u;
    return rel_buf_put(out, "{");
}

static SparkStatus rel_expand_ctx(const char *src, const RelExpandCtx *ctx, char *dst, uint32_t cap) {
    RelTextOut out;
    uint32_t idx = 0u;
    if (src == 0 || ctx == 0 || dst == 0 || cap == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (ctx->manifest == 0 || ctx->identity == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (ctx->depth > 8u) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    dst[0] = '\0';
    out.dst = dst;
    out.cap = cap;
    out.off = 0u;
    while (src[idx] != '\0') {
        SparkStatus st;
        if (src[idx] != '{') {
            char ch_str[2];
            ch_str[0] = src[idx++];
            ch_str[1] = '\0';
            st = rel_buf_put(&out, ch_str);
        } else {
            uint32_t adv = 0u;
            st = rel_expand_token(src + idx, ctx, &out, &adv);
            idx += adv;
        }
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rel_write_fd_all(int32_t fd, const uint8_t *buf, size_t count) {
    size_t off = 0u;
    while (off < count) {
        ssize_t wr = write(fd, buf + off, count - off);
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

static SparkStatus rel_stream_fds(int32_t src_fd, int32_t dst_fd, uint64_t expected_bytes) {
    uint8_t chunk[REL_STREAM_CHUNK_BYTES];
    uint64_t total = 0u;
    for (;;) {
        ssize_t rd = read(src_fd, chunk, sizeof(chunk));
        if (rd < 0) {
            if (errno == EINTR) {
                continue;
            }
            return SPARK_STATUS_IO_ERROR;
        }
        if (rd == 0) {
            break;
        }
        if (rel_write_fd_all(dst_fd, chunk, (size_t)rd) != SPARK_STATUS_OK) {
            return SPARK_STATUS_IO_ERROR;
        }
        total += (uint64_t)rd;
    }
    return total == expected_bytes ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus rel_stream_copy_atomic(const char *src_path, const char *dst_path) {
    static uint64_t rel_temp_seq;
    char tmp_path[SPARK_RELEASE_MAX_PATH_BYTES];
    struct stat src_st;
    uint64_t seq;
    int32_t written;
    int32_t src_fd;
    int32_t dst_fd;
    SparkStatus st;
    if (src_path == 0 || dst_path == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    src_fd = open(src_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (src_fd < 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (fstat(src_fd, &src_st) != 0 || !S_ISREG(src_st.st_mode) || src_st.st_size < 0) {
        close(src_fd);
        return SPARK_STATUS_IO_ERROR;
    }
    seq = __atomic_add_fetch(&rel_temp_seq, 1u, __ATOMIC_RELAXED);
    written = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%" PRId64 ".%" PRIu64,
        dst_path, (int64_t)getpid(), seq);
    if (written < 0 || (size_t)written >= sizeof(tmp_path)) {
        close(src_fd);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    dst_fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (dst_fd < 0) {
        close(src_fd);
        return SPARK_STATUS_IO_ERROR;
    }
    st = rel_stream_fds(src_fd, dst_fd, (uint64_t)src_st.st_size);
    if (close(dst_fd) != 0 && st == SPARK_STATUS_OK) {
        st = SPARK_STATUS_IO_ERROR;
    }
    close(src_fd);
    if (st != SPARK_STATUS_OK || rename(tmp_path, dst_path) != 0) {
        unlink(tmp_path);
        return st != SPARK_STATUS_OK ? st : SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rel_verify_file_digest(const char *path, const SparkReleaseFile *file) {
    char digest[SPARK_SHA256_HEX_BYTES];
    struct stat st;
    bool check_bytes = file->bytes != 0u || (file->flags & SPARK_RELEASE_FILE_FLAG_HAS_BYTES) != 0u;
    SparkStatus status;
    if (lstat(path, &st) != 0 || S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) {
        return SPARK_STATUS_IO_ERROR;
    }
    status = SparkSha256File(path, digest);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (strcmp(digest, file->sha256) != 0) {
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (check_bytes && (st.st_size < 0 || (uint64_t)st.st_size != file->bytes)) {
        return SPARK_STATUS_HASH_MISMATCH;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rel_join_two(const char *left, const char *right, char *out, uint32_t cap) {
    int32_t wr;
    if (left == 0 || right == 0 || out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    wr = snprintf(out, cap, "%s/%s", left, right);
    return (wr < 0 || (uint32_t)wr >= cap) ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_OK;
}

static SparkStatus rel_clean_dir_path(const char *src, char *dst, uint32_t cap) {
    size_t len;
    SparkStatus st = rel_copy_field(dst, cap, src);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    len = strlen(dst);
    while (len > 1u && dst[len - 1u] == '/') {
        dst[--len] = '\0';
    }
    if (len == 0u || strcmp(dst, "/") == 0 || strcmp(dst, ".") == 0 || strcmp(dst, "..") == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SPARK_STATUS_OK;
}

static uint64_t rel_next_stage_seq(void) {
    static uint64_t rel_stage_seq;
    return __atomic_add_fetch(&rel_stage_seq, 1u, __ATOMIC_RELAXED);
}

static SparkStatus rel_swap_dir_fallback(const char *stage_dir, const char *clean_inst) {
    char prev_dir[SPARK_RELEASE_MAX_PATH_BYTES];
    int32_t wr = snprintf(prev_dir, sizeof(prev_dir), "%s.prev.%" PRId64 ".%" PRIu64,
        clean_inst, (int64_t)getpid(), rel_next_stage_seq());
    if (wr < 0 || (size_t)wr >= sizeof(prev_dir)) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (rename(clean_inst, prev_dir) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (rename(stage_dir, clean_inst) != 0) {
        (void)rename(prev_dir, clean_inst);
        return SPARK_STATUS_IO_ERROR;
    }
    (void)SparkRemoveDirectoryTree(prev_dir);
    return SPARK_STATUS_OK;
}

static SparkStatus rel_create_stage_dir(const char *clean_inst, uint64_t generation, char *stage_dir, uint32_t cap) {
    char parent_buf[SPARK_RELEASE_MAX_PATH_BYTES];
    struct stat ist;
    char *slash;
    int32_t wr;
    SparkStatus st;
    if (lstat(clean_inst, &ist) == 0 && (S_ISLNK(ist.st_mode) || !S_ISDIR(ist.st_mode))) {
        return SPARK_STATUS_IO_ERROR;
    }
    st = SparkReleaseEnsureParentDirectory(clean_inst);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    SparkCopyString(parent_buf, sizeof(parent_buf), clean_inst);
    slash = strrchr(parent_buf, '/');
    if (slash == 0) {
        wr = snprintf(stage_dir, cap, ".%s.gen.%" PRIu64 ".%" PRId64 ".%" PRIu64,
            parent_buf, generation, (int64_t)getpid(), rel_next_stage_seq());
    } else if (slash == parent_buf) {
        wr = snprintf(stage_dir, cap, "/.%s.gen.%" PRIu64 ".%" PRId64 ".%" PRIu64,
            slash + 1, generation, (int64_t)getpid(), rel_next_stage_seq());
    } else {
        *slash = '\0';
        wr = snprintf(stage_dir, cap, "%s/.%s.gen.%" PRIu64 ".%" PRId64 ".%" PRIu64,
            parent_buf, slash + 1, generation, (int64_t)getpid(), rel_next_stage_seq());
    }
    if (wr < 0 || (uint32_t)wr >= cap) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    return mkdir(stage_dir, 0755) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

#endif
