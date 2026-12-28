#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_error_site.h"

#define SPARK_KV_PURGE_BUCKET_SECONDS UINT64_C(60)
#define SPARK_KV_PURGE_BUCKETS 4096u

typedef void (*KvPurgeVisitor)(
    void *ctx, const char *path, const char *name, const struct stat *info);

typedef struct KvPurgeTally {
    SparkKvSnapshotPurgeResult *result;
    uint64_t now_seconds, remaining_bytes, oldest_seconds, freed_bytes, cutoff_budget;
    uint32_t cutoff_bucket;
    uint64_t *bucket_bytes;
} KvPurgeTally;

static uint32_t kv_ends_with(const char *name, const char *sfx)
{
    size_t n = strlen(name), m = strlen(sfx);
    return n > m && !strcmp(name + n - m, sfx);
}

static uint32_t kv_is_temp_name(const char *name)
{
    return !strncmp(name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX,
        sizeof(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX) - 1u);
}

uint32_t SparkKvIsCacheFile(const char *name)
{
    return name != 0 && (kv_ends_with(name, SPARK_KV_SNAPSHOT_SUFFIX) ||
        kv_ends_with(name, SPARK_KV_SNAPSHOT_STATE_SUFFIX) || kv_is_temp_name(name));
}

uint32_t SparkKvIsShardName(const char *name)
{
    static const char hex[] = "0123456789abcdef";
    return name && name[0] && name[1] && !name[2] &&
        strchr(hex, name[0]) && strchr(hex, name[1]);
}

static uint32_t kv_join_path(char *dst, size_t cap, const char *dir, const char *name)
{
    int32_t n = snprintf(dst, cap, "%s/%s", dir, name);
    return n >= 0 && (size_t)n < cap;
}

static void kv_visit_dir_files(const char *dir, KvPurgeVisitor visitor, void *ctx)
{
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
    struct stat info;
    DIR *d = opendir(dir);
    if (!d)
        return;
    for (struct dirent *it = readdir(d); it; it = readdir(d)) {
        if (SparkKvIsCacheFile(it->d_name) &&
            kv_join_path(path, sizeof(path), dir, it->d_name) &&
            !lstat(path, &info) && S_ISREG(info.st_mode))
            visitor(ctx, path, it->d_name, &info);
    }
    closedir(d);
}

static SparkStatus kv_visit_store(const char *dir, KvPurgeVisitor visitor, void *ctx)
{
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
    struct stat info;
    DIR *d = opendir(dir);
    if (!d)
        SPARK_FAIL(errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR);
    for (struct dirent *it = readdir(d); it; it = readdir(d)) {
        if (SparkKvIsShardName(it->d_name) &&
            kv_join_path(path, sizeof(path), dir, it->d_name) &&
            !lstat(path, &info) && S_ISDIR(info.st_mode))
            kv_visit_dir_files(path, visitor, ctx);
    }
    closedir(d);
    kv_visit_dir_files(dir, visitor, ctx);
    return SPARK_STATUS_OK;
}

static SparkStatus kv_lock_store(const char *dir, int32_t *lock_out)
{
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
    *lock_out = -1;
    if (!kv_join_path(path, sizeof(path), dir, SPARK_KV_SNAPSHOT_LOCK_NAME))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    int32_t fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0)
        SPARK_FAIL(errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR);
    if (flock(fd, LOCK_EX | LOCK_NB)) {
        int32_t err = errno;
        close(fd);
        if (err != EWOULDBLOCK)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        return SPARK_STATUS_BUSY;
    }
    *lock_out = fd;
    return SPARK_STATUS_OK;
}

static void kv_tally_keep(KvPurgeTally *t, const struct stat *info)
{
    t->remaining_bytes += (uint64_t)info->st_size;
    if ((uint64_t)info->st_mtime < t->oldest_seconds)
        t->oldest_seconds = (uint64_t)info->st_mtime;
}

static void kv_tally_unlink(KvPurgeTally *t, const char *path, const struct stat *info)
{
    if (unlink(path)) {
        t->result->failed_unlinks++;
        kv_tally_keep(t, info);
        return;
    }
    uint64_t sz = (uint64_t)info->st_size;
    t->result->deleted_files++;
    t->result->deleted_bytes += sz;
    t->freed_bytes += sz;
}

static uint32_t kv_age_bucket(const KvPurgeTally *t, const struct stat *info)
{
    uint64_t mt = (uint64_t)info->st_mtime;
    uint64_t age = (t->now_seconds > mt ? t->now_seconds - mt : 0u) / SPARK_KV_PURGE_BUCKET_SECONDS;
    return age >= SPARK_KV_PURGE_BUCKETS ? SPARK_KV_PURGE_BUCKETS - 1u : (uint32_t)age;
}

static void kv_visit_count(
    void *ctx, const char *path, const char *name, const struct stat *info)
{
    KvPurgeTally *t = ctx;
    if (path && !kv_is_temp_name(name))
        t->bucket_bytes[kv_age_bucket(t, info)] += (uint64_t)info->st_size;
}

static void kv_visit_cut(
    void *ctx, const char *path, const char *name, const struct stat *info)
{
    KvPurgeTally *t = ctx;
    uint32_t b = kv_is_temp_name(name) ? SPARK_KV_PURGE_BUCKETS : kv_age_bucket(t, info);
    if (b > t->cutoff_bucket) {
        kv_tally_unlink(t, path, info);
    } else if (b == t->cutoff_bucket && t->cutoff_budget > 0u) {
        uint64_t pre = t->freed_bytes;
        kv_tally_unlink(t, path, info);
        uint64_t got = t->freed_bytes - pre;
        t->cutoff_budget = got < t->cutoff_budget ? t->cutoff_budget - got : 0u;
    } else {
        kv_tally_keep(t, info);
    }
}

static uint64_t kv_wall_seconds(void)
{
    struct timespec now;
    return !clock_gettime(CLOCK_REALTIME, &now) ? (uint64_t)now.tv_sec : 0u;
}

SparkStatus SparkKvSnapshotPurgeOldest(
    SparkKvLedger *ledger, const char *dir, uint64_t needed, uint64_t *freed)
{
    uint64_t buckets[SPARK_KV_PURGE_BUCKETS] = {0}, sum = 0u;
    SparkKvSnapshotPurgeResult res = {0};
    KvPurgeTally t = {&res, kv_wall_seconds(), 0u, SPARK_KV_LEDGER_NO_OLDEST, 0u, 0u, 0u, buckets};
    uint32_t b = SPARK_KV_PURGE_BUCKETS;
    int32_t fd;
    if (!ledger || !dir || !freed)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *freed = 0u;
    SparkStatus st = kv_lock_store(dir, &fd);
    if (st != SPARK_STATUS_OK)
        return st;
    st = kv_visit_store(dir, kv_visit_count, &t);
    for (; st == SPARK_STATUS_OK && b && sum < needed; b--)
        sum += buckets[b - 1u];
    t.cutoff_bucket = b;
    if (b < SPARK_KV_PURGE_BUCKETS)
        t.cutoff_budget = needed - (sum - buckets[b]);
    if (st == SPARK_STATUS_OK)
        st = kv_visit_store(dir, kv_visit_cut, &t);
    if (st == SPARK_STATUS_OK || st == SPARK_STATUS_NOT_FOUND)
        SparkKvLedgerRecord(ledger, dir, t.remaining_bytes,
            t.remaining_bytes ? t.oldest_seconds : SPARK_KV_LEDGER_NO_OLDEST);
    if (fd >= 0)
        close(fd);
    *freed = t.freed_bytes;
    if (st == SPARK_STATUS_OK)
        fprintf(stderr, "kv snapshot purge %s: %" PRIu64 " files %" PRIu64 "/%" PRIu64 "B\n",
            dir, res.deleted_files, res.deleted_bytes, needed);
    return st;
}

SparkStatus SparkKvSnapshotPurgeDirectory(
    SparkKvLedger *ledger, const char *dir, SparkKvSnapshotPurgeResult *result)
{
    KvPurgeTally t = {result, 0u, 0u, SPARK_KV_LEDGER_NO_OLDEST, 0u, 0u, SPARK_KV_PURGE_BUCKETS - 1u, 0};
    int32_t fd;
    if (!ledger || !dir || !result)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkStatus st = kv_lock_store(dir, &fd);
    if (st == SPARK_STATUS_BUSY) {
        result->busy_stores++;
        return SPARK_STATUS_OK;
    }
    if (st != SPARK_STATUS_OK)
        SPARK_RETURN(st);
    st = kv_visit_store(dir, kv_visit_cut, &t);
    if (st == SPARK_STATUS_OK) {
        result->stores++;
        if (SparkKvLedgerRecord(ledger, dir, t.remaining_bytes, t.oldest_seconds) != SPARK_STATUS_OK)
            result->uncounted_stores++;
    }
    if (fd >= 0)
        close(fd);
    SPARK_RETURN(st);
}

static uint32_t kv_dir_has_cache(DIR *d)
{
    for (struct dirent *it = readdir(d); it; it = readdir(d)) {
        if (SparkKvIsCacheFile(it->d_name))
            return 1u;
    }
    return 0u;
}

static int32_t kv_skip_entry(const struct dirent *it, uint32_t has_cache, uint32_t depth)
{
    if (!strcmp(it->d_name, ".") || !strcmp(it->d_name, "..") || SparkKvIsCacheFile(it->d_name))
        return 1;
    if ((has_cache && SparkKvIsShardName(it->d_name)) || depth >= SPARK_KV_PURGE_DEPTH_MAX)
        return 1;
    return it->d_type != DT_DIR && it->d_type != DT_UNKNOWN;
}

static int32_t kv_child_dir(const char *dir, const char *name, dev_t dev, char *path, size_t cap)
{
    struct stat info;
    return kv_join_path(path, cap, dir, name) &&
        !lstat(path, &info) && S_ISDIR(info.st_mode) && info.st_dev == dev;
}

static SparkStatus kv_purge_walk(SparkKvLedger *ledger, const char *dir,
    dev_t dev, uint32_t depth, SparkKvSnapshotPurgeResult *result)
{
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
    struct stat info;
    SparkStatus st = SPARK_STATUS_OK;
    if (kv_join_path(path, sizeof(path), dir, SPARK_KV_SNAPSHOT_LOCK_NAME) && !lstat(path, &info))
        SPARK_RETURN(SparkKvSnapshotPurgeDirectory(ledger, dir, result));
    DIR *d = opendir(dir);
    if (!d)
        return errno == EACCES || errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    uint32_t has_cache = kv_dir_has_cache(d);
    rewinddir(d);
    for (struct dirent *it = readdir(d); it; it = readdir(d)) {
        if (!kv_skip_entry(it, has_cache, depth) &&
            kv_child_dir(dir, it->d_name, dev, path, sizeof(path)) &&
            kv_purge_walk(ledger, path, dev, depth + 1u, result) != SPARK_STATUS_OK)
            st = SPARK_STATUS_IO_ERROR;
    }
    closedir(d);
    if (has_cache && SparkKvSnapshotPurgeDirectory(ledger, dir, result) != SPARK_STATUS_OK)
        st = SPARK_STATUS_IO_ERROR;
    SPARK_RETURN(st);
}

SparkStatus SparkKvSnapshotPurgeTree(
    SparkKvLedger *ledger, const char *root, SparkKvSnapshotPurgeResult *result)
{
    struct stat info;
    if (!ledger || !root || root[0] != '/' || !result)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(result, 0, sizeof(*result));
    if (lstat(root, &info) || !S_ISDIR(info.st_mode))
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    SparkKvLedgerForgetMissing(ledger);
    SPARK_RETURN(kv_purge_walk(ledger, root, info.st_dev, 0u, result));
}
