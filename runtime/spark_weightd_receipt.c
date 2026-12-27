#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#include "sparkpipe/spark_weightd_receipt.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define RECEIPT_HEADER "sparkpipe-pack-receipt 1\n"
#define RECEIPT_SEAL "seal "
#define STREAM_SLOT_EMPTY 0u
#define STREAM_SLOT_FULL 1u

typedef struct StreamSlot {
    uint8_t *buffer;
    uint64_t chunk;
    uint64_t length;
    uint32_t state;
    SparkStatus status;
} StreamSlot;

typedef struct StreamState {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    StreamSlot slots[SPARK_WEIGHTD_STREAM_DEPTH];
    uint64_t bytes;
    uint64_t chunks;
    uint32_t readers;
    uint32_t slot_count;
    uint32_t allocated;
    uint32_t launched;
    int32_t fd;
    int32_t direct;
    int32_t stop;
} StreamState;

typedef struct StreamReaderArg {
    StreamState *state;
    uint32_t index;
} StreamReaderArg;

uint64_t SparkWeightdPackMtimeNs(const struct stat *status)
{
#if defined(__APPLE__)
    return (uint64_t)status->st_mtimespec.tv_sec * UINT64_C(1000000000)
        + (uint64_t)status->st_mtimespec.tv_nsec;
#else
    return (uint64_t)status->st_mtim.tv_sec * UINT64_C(1000000000)
        + (uint64_t)status->st_mtim.tv_nsec;
#endif
}

uint64_t SparkWeightdPackCtimeNs(const struct stat *status)
{
#if defined(__APPLE__)
    return (uint64_t)status->st_ctimespec.tv_sec * UINT64_C(1000000000)
        + (uint64_t)status->st_ctimespec.tv_nsec;
#else
    return (uint64_t)status->st_ctim.tv_sec * UINT64_C(1000000000)
        + (uint64_t)status->st_ctim.tv_nsec;
#endif
}

int32_t SparkWeightdPackStatSame(const struct stat *before, const struct stat *after)
{
    if (before->st_dev != after->st_dev || before->st_ino != after->st_ino) {
        return 0;
    }
    if (before->st_size != after->st_size) {
        return 0;
    }
    return SparkWeightdPackMtimeNs(before) == SparkWeightdPackMtimeNs(after)
        && SparkWeightdPackCtimeNs(before) == SparkWeightdPackCtimeNs(after);
}

static uint64_t receipt_now(clockid_t clock)
{
    struct timespec now;
    if (clock_gettime(clock, &now) != 0) {
        return 0u;
    }
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static int32_t receipt_hex_valid(const char *hex, size_t length)
{
    if (hex == 0 || strlen(hex) != length) {
        return 0;
    }
    for (size_t i = 0u; i < length; i++) {
        const char ch = hex[i];
        const int32_t is_num = (ch >= '0' && ch <= '9');
        const int32_t is_hex = (ch >= 'a' && ch <= 'f');
        if (!is_num && !is_hex) {
            return 0;
        }
    }
    return 1;
}

static int32_t receipt_digest_field(const char *field, size_t length)
{
    return strcmp(field, "-") == 0 || receipt_hex_valid(field, length) != 0;
}

static SparkStatus receipt_state_dir(char *out, size_t bytes)
{
    const char *state = getenv("XDG_STATE_HOME");
    const char *home = getenv("HOME");
    int32_t written;
    if (state != 0 && state[0] == '/') {
        written = (int32_t)snprintf(out, bytes, "%s/sparkpipe/verified", state);
    } else if (home != 0 && home[0] == '/') {
        written = (int32_t)snprintf(out, bytes, "%s/.local/state/sparkpipe/verified", home);
    } else {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (written <= 0 || (size_t)written >= bytes) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

static int32_t receipt_sep_char(char ch)
{
    return ch == ' ' || ch == '\t' || ch == '\n';
}

SparkStatus SparkWeightdPackDigestRead(const char *pack_path, char hex[65])
{
    char path[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
    char text[SPARK_SHA256_HEX_BYTES];
    size_t count;
    FILE *file;
    int32_t written;
    if (pack_path == 0 || hex == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    written = (int32_t)snprintf(path, sizeof(path), "%s.sha256", pack_path);
    if (written <= 0 || (size_t)written >= sizeof(path)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    file = fopen(path, "rb");
    if (file == 0) {
        return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
    }
    count = fread(text, 1u, sizeof(text), file);
    (void)fclose(file);
    if (count < sizeof(text) - 1u) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    if (count == sizeof(text) && !receipt_sep_char(text[64])) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    text[64] = 0;
    if (receipt_hex_valid(text, 64u) == 0) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    memcpy(hex, text, sizeof(text));
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdReceiptLocate(
    const char *pack_path,
    const struct stat *pack,
    char primary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES],
    char fallback[SPARK_WEIGHTD_RECEIPT_PATH_BYTES])
{
    char resolved[PATH_MAX];
    char state[SPARK_WEIGHTD_RECEIPT_PATH_BYTES - 64u];
    int32_t written;
    if (pack_path == 0 || pack == 0 || primary == 0 || fallback == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    primary[0] = 0;
    fallback[0] = 0;
    if (realpath(pack_path, resolved) == 0) {
        return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
    }
    written = (int32_t)snprintf(
        primary, SPARK_WEIGHTD_RECEIPT_PATH_BYTES, "%s%s", resolved, SPARK_WEIGHTD_RECEIPT_SUFFIX);
    if (written <= 0 || (size_t)written >= SPARK_WEIGHTD_RECEIPT_PATH_BYTES) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (receipt_state_dir(state, sizeof(state)) == SPARK_STATUS_OK) {
        (void)snprintf(
            fallback,
            SPARK_WEIGHTD_RECEIPT_PATH_BYTES,
            "%s/%" PRIu64 "-%" PRIu64 "%s",
            state,
            (uint64_t)pack->st_dev,
            (uint64_t)pack->st_ino,
            SPARK_WEIGHTD_RECEIPT_SUFFIX);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus receipt_render(
    const SparkWeightdReceipt *receipt,
    char *text,
    size_t capacity,
    size_t *bytes)
{
    char seal[SPARK_SHA256_HEX_BYTES];
    const char *sha = receipt->sha256[0] != 0 ? receipt->sha256 : "-";
    const char *ck = receipt->ck128[0] != 0 ? receipt->ck128 : "-";
    int32_t body;
    int32_t sealed;
    body = (int32_t)snprintf(
        text,
        capacity,
        RECEIPT_HEADER
        "device %" PRIu64 "\n"
        "inode %" PRIu64 "\n"
        "size %" PRIu64 "\n"
        "mtime_ns %" PRIu64 "\n"
        "ctime_ns %" PRIu64 "\n"
        "sha256 %s\n"
        "ck128 %s\n"
        "verifier %s\n"
        "verified_unix_ns %" PRIu64 "\n",
        receipt->device,
        receipt->inode,
        receipt->size,
        receipt->mtime_ns,
        receipt->ctime_ns,
        sha,
        ck,
        receipt->verifier,
        receipt->verified_unix_ns);
    if (body <= 0 || (size_t)body >= capacity) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (SparkSha256Bytes(text, (size_t)body, seal) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    sealed = (int32_t)snprintf(
        text + body, capacity - (size_t)body, RECEIPT_SEAL "%s\n", seal);
    if (sealed <= 0 || (size_t)sealed >= capacity - (size_t)body) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *bytes = (size_t)body + (size_t)sealed;
    return SPARK_STATUS_OK;
}

static int32_t receipt_take_prefix(const char **cur, const char *end, const char *pfx)
{
    const char *p = *cur;
    while (*pfx != '\0') {
        if (p >= end || *p != *pfx) {
            return 0;
        }
        p++;
        pfx++;
    }
    *cur = p;
    return 1;
}

static int32_t receipt_take_u64_line(
    const char **cur,
    const char *end,
    const char *key,
    uint64_t *val)
{
    const char *p;
    uint64_t acc = 0u;
    uint32_t digits = 0u;
    if (!receipt_take_prefix(cur, end, key)) {
        return 0;
    }
    p = *cur;
    while (p < end && *p >= '0' && *p <= '9') {
        const uint64_t d = (uint64_t)(*p - '0');
        if (acc > (UINT64_MAX - d) / 10u) {
            return 0;
        }
        acc = acc * 10u + d;
        digits++;
        p++;
    }
    if (digits == 0u || p >= end || *p != '\n') {
        return 0;
    }
    *val = acc;
    *cur = p + 1;
    return 1;
}

static int32_t receipt_take_str_line(
    const char **cur,
    const char *end,
    const char *key,
    char *dst,
    size_t dst_cap)
{
    const char *p;
    size_t len = 0u;
    if (!receipt_take_prefix(cur, end, key)) {
        return 0;
    }
    p = *cur;
    while (p < end && *p != '\n') {
        if (len + 1u >= dst_cap) {
            return 0;
        }
        dst[len++] = *p++;
    }
    if (len == 0u || p >= end || *p != '\n') {
        return 0;
    }
    dst[len] = '\0';
    *cur = p + 1;
    return 1;
}

static int32_t receipt_parse_fields(
    const char *text,
    size_t bytes,
    SparkWeightdReceipt *out,
    char sha[80],
    char ck[80])
{
    const char *cur = text;
    const char *end = text + bytes;
    if (!receipt_take_prefix(&cur, end, RECEIPT_HEADER)) {
        return 0;
    }
    if (!receipt_take_u64_line(&cur, end, "device ", &out->device) ||
        !receipt_take_u64_line(&cur, end, "inode ", &out->inode) ||
        !receipt_take_u64_line(&cur, end, "size ", &out->size)) {
        return 0;
    }
    if (!receipt_take_u64_line(&cur, end, "mtime_ns ", &out->mtime_ns) ||
        !receipt_take_u64_line(&cur, end, "ctime_ns ", &out->ctime_ns)) {
        return 0;
    }
    if (!receipt_take_str_line(&cur, end, "sha256 ", sha, 80u) ||
        !receipt_take_str_line(&cur, end, "ck128 ", ck, 80u) ||
        !receipt_take_str_line(&cur, end, "verifier ", out->verifier, sizeof(out->verifier))) {
        return 0;
    }
    return receipt_take_u64_line(&cur, end, "verified_unix_ns ", &out->verified_unix_ns);
}

static SparkStatus receipt_parse(const char *text, size_t bytes, SparkWeightdReceipt *out)
{
    char canonical[SPARK_WEIGHTD_RECEIPT_BYTES_MAX + 1u];
    char sha[80];
    char ck[80];
    size_t rendered = 0u;
    memset(out, 0, sizeof(*out));
    if (bytes == 0u || bytes > SPARK_WEIGHTD_RECEIPT_BYTES_MAX || memchr(text, 0, bytes) != 0) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    if (!receipt_parse_fields(text, bytes, out, sha, ck)) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    if (!receipt_digest_field(sha, 64u) || !receipt_digest_field(ck, 32u)) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    if (sha[0] == '-' && ck[0] == '-') {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    if (sha[0] != '-') {
        memcpy(out->sha256, sha, sizeof(out->sha256));
    }
    if (ck[0] != '-') {
        memcpy(out->ck128, ck, sizeof(out->ck128));
    }
    if (receipt_render(out, canonical, sizeof(canonical), &rendered) != SPARK_STATUS_OK ||
        rendered != bytes ||
        memcmp(canonical, text, bytes) != 0) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    return SPARK_STATUS_OK;
}

static int32_t receipt_stat_trusted(const struct stat *info)
{
    const uid_t euid = geteuid();
    if (!S_ISREG(info->st_mode)) {
        return 0;
    }
    if (info->st_uid != euid && info->st_uid != 0u) {
        return 0;
    }
    return (info->st_mode & (S_IWGRP | S_IWOTH)) == 0;
}

static SparkStatus receipt_read_fd(int32_t fd, size_t expected, char *text, size_t cap)
{
    size_t done = 0u;
    while (done < cap) {
        const ssize_t count = read(fd, text + done, cap - done);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            break;
        }
        done += (size_t)count;
    }
    if (done != expected || done >= cap) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    text[done] = '\0';
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdReceiptLoad(const char *receipt_path, SparkWeightdReceipt *out)
{
    char text[SPARK_WEIGHTD_RECEIPT_BYTES_MAX + 1u];
    struct stat info;
    SparkStatus st;
    int32_t fd;
    if (receipt_path == 0 || receipt_path[0] == 0 || out == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    fd = open(receipt_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
    }
    if (fstat(fd, &info) != 0 || !receipt_stat_trusted(&info)) {
        (void)close(fd);
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    if (info.st_size <= 0 || (uint64_t)info.st_size > SPARK_WEIGHTD_RECEIPT_BYTES_MAX) {
        (void)close(fd);
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    st = receipt_read_fd(fd, (size_t)info.st_size, text, sizeof(text));
    (void)close(fd);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return receipt_parse(text, (size_t)info.st_size, out);
}

static int32_t receipt_matches_stat(const SparkWeightdReceipt *r, const struct stat *pack)
{
    if (r->device != (uint64_t)pack->st_dev || r->inode != (uint64_t)pack->st_ino) {
        return 0;
    }
    if (r->size != (uint64_t)pack->st_size) {
        return 0;
    }
    return r->mtime_ns == SparkWeightdPackMtimeNs(pack)
        && r->ctime_ns == SparkWeightdPackCtimeNs(pack);
}

static int32_t receipt_matches_digest(
    const SparkWeightdReceipt *r,
    const char *sha256_hex,
    const char *ck128_hex)
{
    const int32_t sha_ok = (sha256_hex != 0 && r->sha256[0] != 0
        && strcmp(r->sha256, sha256_hex) == 0);
    const int32_t ck_ok = (ck128_hex != 0 && r->ck128[0] != 0
        && strcmp(r->ck128, ck128_hex) == 0);
    return sha_ok || ck_ok;
}

static SparkStatus receipt_check_one(
    const char *path,
    const struct stat *pack,
    const char *sha256_hex,
    const char *ck128_hex,
    const char **reason)
{
    SparkWeightdReceipt receipt;
    const SparkStatus status = SparkWeightdReceiptLoad(path, &receipt);
    if (status == SPARK_STATUS_NOT_FOUND) {
        *reason = "absent";
        return status;
    }
    if (status != SPARK_STATUS_OK) {
        *reason = status == SPARK_STATUS_VALIDATION_FAILED
            ? "untrusted owner or mode"
            : "unreadable or malformed";
        return status;
    }
    if (!receipt_matches_stat(&receipt, pack)) {
        *reason = "stale: the pack changed since it was verified";
        return SPARK_STATUS_HASH_MISMATCH;
    }
    if (receipt_matches_digest(&receipt, sha256_hex, ck128_hex)) {
        *reason = "valid";
        return SPARK_STATUS_OK;
    }
    *reason = "digest differs from the expected digest";
    return SPARK_STATUS_HASH_MISMATCH;
}

static int32_t receipt_digests_args_ok(const char *sha256_hex, const char *ck128_hex)
{
    if (sha256_hex == 0 && ck128_hex == 0) {
        return 0;
    }
    if (sha256_hex != 0 && !receipt_hex_valid(sha256_hex, 64u)) {
        return 0;
    }
    if (ck128_hex != 0 && !receipt_hex_valid(ck128_hex, 32u)) {
        return 0;
    }
    return 1;
}

SparkStatus SparkWeightdReceiptCheck(
    const char *pack_path,
    int32_t fd,
    const char *sha256_hex,
    const char *ck128_hex,
    const char **reason)
{
    char primary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
    char fallback[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
    const char *first = "absent";
    const char *second = "absent";
    const char *ignored;
    struct stat pack;
    SparkStatus status;
    SparkStatus other;
    if (reason == 0) {
        reason = &ignored;
    }
    *reason = "invalid request";
    if (pack_path == 0 || fd < 0 || !receipt_digests_args_ok(sha256_hex, ck128_hex)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *reason = "pack stat failed";
    if (fstat(fd, &pack) != 0 || S_ISREG(pack.st_mode) == 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    status = SparkWeightdReceiptLocate(pack_path, &pack, primary, fallback);
    if (status != SPARK_STATUS_OK) {
        *reason = "receipt path unresolved";
        return status;
    }
    status = receipt_check_one(primary, &pack, sha256_hex, ck128_hex, &first);
    if (status == SPARK_STATUS_OK || fallback[0] == 0) {
        *reason = first;
        return status;
    }
    other = receipt_check_one(fallback, &pack, sha256_hex, ck128_hex, &second);
    if (other == SPARK_STATUS_OK || status == SPARK_STATUS_NOT_FOUND) {
        *reason = second;
        return other;
    }
    *reason = first;
    return status;
}

static size_t receipt_write_loop(int32_t fd, const char *text, size_t bytes)
{
    size_t done = 0u;
    while (done < bytes) {
        const ssize_t count = write(fd, text + done, bytes - done);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            break;
        }
        done += (size_t)count;
    }
    return done;
}

static SparkStatus receipt_write_atomic(const char *path, const char *text, size_t bytes)
{
    char temporary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES + 16u];
    size_t done;
    int32_t fd;
    int32_t ok;
    const int32_t written = (int32_t)snprintf(
        temporary, sizeof(temporary), "%s.tmp.XXXXXX", path);
    if (written <= 0 || (size_t)written >= sizeof(temporary)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    fd = mkstemp(temporary);
    if (fd < 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    done = receipt_write_loop(fd, text, bytes);
    ok = (done == bytes && fchmod(fd, 0644) == 0 && fsync(fd) == 0);
    if (close(fd) != 0 || !ok || rename(temporary, path) != 0) {
        (void)unlink(temporary);
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus receipt_make_state_dir(const char *fallback)
{
    char path[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
    char *cursor;
    const size_t length = strlen(fallback);
    if (length >= sizeof(path)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    memcpy(path, fallback, length + 1u);
    cursor = strrchr(path, '/');
    if (cursor == 0 || cursor == path) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *cursor = 0;
    for (cursor = path + 1; *cursor != 0; cursor++) {
        if (*cursor != '/') {
            continue;
        }
        *cursor = 0;
        if (mkdir(path, 0700) != 0 && errno != EEXIST) {
            return SPARK_STATUS_IO_ERROR;
        }
        *cursor = '/';
    }
    if (mkdir(path, 0700) != 0 && errno != EEXIST) {
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static void receipt_verifier(char *out, const char *role)
{
    char host[64];
    if (gethostname(host, sizeof(host)) != 0) {
        (void)snprintf(host, sizeof(host), "unknown");
    }
    host[sizeof(host) - 1u] = 0;
    (void)snprintf(
        out,
        SPARK_WEIGHTD_RECEIPT_VERIFIER_BYTES,
        "%s host=%s pid=%" PRId64,
        role,
        host,
        (int64_t)getpid());
    for (size_t i = 0u; out[i] != 0; i++) {
        if (out[i] < 0x20 || out[i] > 0x7e) {
            out[i] = '_';
        }
    }
}

static int32_t receipt_settled(const struct stat *current, uint64_t now)
{
    if (now < SPARK_WEIGHTD_RECEIPT_SETTLE_NS) {
        return 0;
    }
    const uint64_t cutoff = now - SPARK_WEIGHTD_RECEIPT_SETTLE_NS;
    return SparkWeightdPackMtimeNs(current) <= cutoff
        && SparkWeightdPackCtimeNs(current) <= cutoff;
}

static void receipt_fill(
    SparkWeightdReceipt *r,
    const struct stat *current,
    uint64_t now,
    const SparkWeightdReceiptRecordCtx *ctx)
{
    memset(r, 0, sizeof(*r));
    r->device = (uint64_t)current->st_dev;
    r->inode = (uint64_t)current->st_ino;
    r->size = (uint64_t)current->st_size;
    r->mtime_ns = SparkWeightdPackMtimeNs(current);
    r->ctime_ns = SparkWeightdPackCtimeNs(current);
    r->verified_unix_ns = now;
    if (ctx->sha256_hex != 0) {
        memcpy(r->sha256, ctx->sha256_hex, sizeof(r->sha256));
    }
    if (ctx->ck128_hex != 0) {
        memcpy(r->ck128, ctx->ck128_hex, sizeof(r->ck128));
    }
    receipt_verifier(r->verifier, ctx->role);
}

SparkStatus SparkWeightdReceiptWrite(const SparkWeightdReceiptRecordCtx *ctx)
{
    char primary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
    char fallback[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
    char text[SPARK_WEIGHTD_RECEIPT_BYTES_MAX + 1u];
    SparkWeightdReceipt receipt;
    struct stat current;
    SparkStatus status;
    uint64_t now;
    size_t bytes = 0u;
    if (ctx == 0 || ctx->pack_path == 0 || ctx->fd < 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ctx->verified == 0 || ctx->role == 0 || !receipt_digests_args_ok(ctx->sha256_hex, ctx->ck128_hex)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (fstat(ctx->fd, &current) != 0 ||
        S_ISREG(current.st_mode) == 0 ||
        SparkWeightdPackStatSame(ctx->verified, &current) == 0) {
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    now = receipt_now(CLOCK_REALTIME);
    if (!receipt_settled(&current, now)) {
        return SPARK_STATUS_BUSY;
    }
    receipt_fill(&receipt, &current, now, ctx);
    status = receipt_render(&receipt, text, sizeof(text), &bytes);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    status = SparkWeightdReceiptLocate(ctx->pack_path, &current, primary, fallback);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    if (receipt_write_atomic(primary, text, bytes) == SPARK_STATUS_OK) {
        return SPARK_STATUS_OK;
    }
    if (fallback[0] == 0 || receipt_make_state_dir(fallback) != SPARK_STATUS_OK) {
        return SPARK_STATUS_IO_ERROR;
    }
    return receipt_write_atomic(fallback, text, bytes);
}

static SparkStatus stream_read(
    StreamState *state,
    uint8_t *buffer,
    uint64_t offset,
    uint64_t want)
{
    uint64_t request = want;
    uint64_t done = 0u;
    if (state->direct != 0) {
        request = (want + SPARK_WEIGHTD_STREAM_ALIGN - 1u)
            & ~(uint64_t)(SPARK_WEIGHTD_STREAM_ALIGN - 1u);
    }
    while (done < want) {
        const ssize_t count = pread(
            state->fd,
            buffer + done,
            (size_t)(request - done),
            (off_t)(offset + done));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        done += (uint64_t)count;
    }
    return SPARK_STATUS_OK;
}

static int32_t stream_wait_empty(StreamState *state, StreamSlot *slot)
{
    (void)pthread_mutex_lock(&state->lock);
    while (state->stop == 0 && slot->state != STREAM_SLOT_EMPTY) {
        (void)pthread_cond_wait(&state->changed, &state->lock);
    }
    if (state->stop != 0) {
        (void)pthread_mutex_unlock(&state->lock);
        return 0;
    }
    (void)pthread_mutex_unlock(&state->lock);
    return 1;
}

static void *stream_reader(void *argument)
{
    StreamReaderArg *arg = (StreamReaderArg *)argument;
    StreamState *state = arg->state;
    for (uint64_t index = arg->index; index < state->chunks; index += state->readers) {
        StreamSlot *slot = &state->slots[index % SPARK_WEIGHTD_STREAM_DEPTH];
        uint64_t offset;
        uint64_t want;
        SparkStatus status;
        if (!stream_wait_empty(state, slot)) {
            return 0;
        }
        offset = index * SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
        want = state->bytes - offset < SPARK_WEIGHTD_STREAM_CHUNK_BYTES
            ? state->bytes - offset
            : SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
        status = stream_read(state, slot->buffer, offset, want);
        (void)pthread_mutex_lock(&state->lock);
        slot->chunk = index;
        slot->length = want;
        slot->status = status;
        slot->state = STREAM_SLOT_FULL;
        (void)pthread_cond_broadcast(&state->changed);
        (void)pthread_mutex_unlock(&state->lock);
        if (status != SPARK_STATUS_OK) {
            return 0;
        }
    }
    return 0;
}

static void stream_stop_broadcast(StreamState *state)
{
    (void)pthread_mutex_lock(&state->lock);
    state->stop = 1;
    (void)pthread_cond_broadcast(&state->changed);
    (void)pthread_mutex_unlock(&state->lock);
}

static SparkStatus stream_consume(StreamState *state, const SparkWeightdPackStreamCtx *ctx)
{
    SparkStatus status = SPARK_STATUS_OK;
    for (uint64_t index = 0u; index < state->chunks && status == SPARK_STATUS_OK; index++) {
        StreamSlot *slot = &state->slots[index % SPARK_WEIGHTD_STREAM_DEPTH];
        uint64_t mark = receipt_now(CLOCK_MONOTONIC);
        (void)pthread_mutex_lock(&state->lock);
        while (!(slot->state == STREAM_SLOT_FULL && slot->chunk == index)) {
            (void)pthread_cond_wait(&state->changed, &state->lock);
        }
        status = slot->status;
        (void)pthread_mutex_unlock(&state->lock);
        ctx->stats->wait_ns += receipt_now(CLOCK_MONOTONIC) - mark;
        if (status == SPARK_STATUS_OK) {
            mark = receipt_now(CLOCK_MONOTONIC);
            status = ctx->sink(
                ctx->context,
                slot->buffer,
                index * SPARK_WEIGHTD_STREAM_CHUNK_BYTES,
                slot->length);
            ctx->stats->sink_ns += receipt_now(CLOCK_MONOTONIC) - mark;
        }
        (void)pthread_mutex_lock(&state->lock);
        if (status == SPARK_STATUS_OK) {
            ctx->stats->bytes += slot->length;
        } else {
            state->stop = 1;
        }
        slot->state = STREAM_SLOT_EMPTY;
        (void)pthread_cond_broadcast(&state->changed);
        (void)pthread_mutex_unlock(&state->lock);
    }
    stream_stop_broadcast(state);
    return status;
}

static SparkStatus stream_open(StreamState *state, const char *pack_path, int32_t fd)
{
    struct stat shared;
    struct stat direct;
    state->fd = fd;
    state->direct = 0;
#if defined(O_DIRECT)
    {
        const int32_t direct_fd = open(pack_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (direct_fd < 0) {
            return errno == EINVAL ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
        }
        const int32_t st_ok = (fstat(fd, &shared) == 0 && fstat(direct_fd, &direct) == 0);
        if (!st_ok || shared.st_dev != direct.st_dev || shared.st_ino != direct.st_ino) {
            (void)close(direct_fd);
            SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
        }
        state->fd = direct_fd;
        state->direct = 1;
    }
#else
    (void)pack_path;
    (void)shared;
    (void)direct;
#endif
    return SPARK_STATUS_OK;
}

static SparkStatus stream_open_slots(StreamState *state)
{
    for (uint32_t i = 0u; i < state->slot_count; i++) {
        void *mem = 0;
        if (posix_memalign(
                &mem,
                SPARK_WEIGHTD_STREAM_ALIGN,
                (size_t)SPARK_WEIGHTD_STREAM_CHUNK_BYTES) != 0) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        state->slots[i].buffer = (uint8_t *)mem;
        state->allocated++;
    }
    return SPARK_STATUS_OK;
}

static void stream_free_slots(StreamState *state)
{
    for (uint32_t i = 0u; i < state->allocated; i++) {
        free(state->slots[i].buffer);
        state->slots[i].buffer = 0;
    }
}

static SparkStatus stream_run_threads(StreamState *state, const SparkWeightdPackStreamCtx *ctx)
{
    StreamReaderArg args[SPARK_WEIGHTD_STREAM_READERS];
    pthread_t readers[SPARK_WEIGHTD_STREAM_READERS];
    SparkStatus status = SPARK_STATUS_OK;
    if (pthread_mutex_init(&state->lock, 0) != 0) {
        return SPARK_STATUS_INTERNAL_ERROR;
    }
    if (pthread_cond_init(&state->changed, 0) != 0) {
        (void)pthread_mutex_destroy(&state->lock);
        return SPARK_STATUS_INTERNAL_ERROR;
    }
    for (uint32_t i = 0u; i < state->readers; i++) {
        args[i].state = state;
        args[i].index = i;
        if (pthread_create(&readers[i], 0, stream_reader, &args[i]) != 0) {
            status = SPARK_STATUS_INTERNAL_ERROR;
            break;
        }
        state->launched++;
    }
    if (status == SPARK_STATUS_OK) {
        status = stream_consume(state, ctx);
    } else {
        stream_stop_broadcast(state);
    }
    for (uint32_t i = 0u; i < state->launched; i++) {
        (void)pthread_join(readers[i], 0);
    }
    (void)pthread_cond_destroy(&state->changed);
    (void)pthread_mutex_destroy(&state->lock);
    return status;
}

SparkStatus SparkWeightdStreamRun(const SparkWeightdPackStreamCtx *ctx)
{
    StreamState state;
    SparkStatus status;
    uint64_t start;
    if (ctx == 0 || ctx->pack_path == 0 || ctx->fd < 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ctx->bytes == 0u || ctx->sink == 0 || ctx->stats == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(ctx->stats, 0, sizeof(*ctx->stats));
    memset(&state, 0, sizeof(state));
    state.bytes = ctx->bytes;
    state.chunks = (ctx->bytes + SPARK_WEIGHTD_STREAM_CHUNK_BYTES - 1u)
        / SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
    state.readers = state.chunks < SPARK_WEIGHTD_STREAM_READERS
        ? (uint32_t)state.chunks
        : SPARK_WEIGHTD_STREAM_READERS;
    state.slot_count = state.chunks < SPARK_WEIGHTD_STREAM_DEPTH
        ? (uint32_t)state.chunks
        : SPARK_WEIGHTD_STREAM_DEPTH;
    start = receipt_now(CLOCK_MONOTONIC);
    status = stream_open(&state, ctx->pack_path, ctx->fd);
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    ctx->stats->direct = (uint32_t)state.direct;
    status = stream_open_slots(&state);
    if (status == SPARK_STATUS_OK) {
        status = stream_run_threads(&state, ctx);
    }
    stream_free_slots(&state);
    if (state.direct != 0) {
        (void)close(state.fd);
    }
    ctx->stats->elapsed_ns = receipt_now(CLOCK_MONOTONIC) - start;
    if (status == SPARK_STATUS_OK && ctx->stats->bytes != ctx->bytes) {
        status = SPARK_STATUS_IO_ERROR;
    }
    SPARK_RETURN(status);
}
