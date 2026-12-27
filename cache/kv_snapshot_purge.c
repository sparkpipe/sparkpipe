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
    uint64_t now_seconds, remaining_bytes, oldest_seconds, freed_bytes;
    uint32_t cutoff_bucket;
    uint64_t *bucket_bytes;
} KvPurgeTally;

static uint32_t kv_ends_with(const char *name, const char *suffix)
{
    size_t len = strlen(name), tail = strlen(suffix);
    return len > tail && !strcmp(name + len - tail, suffix);
}

static uint32_t kv_is_temp_name(const char *name)
{
    return !strncmp(name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX,
        strlen(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX));
}

uint32_t SparkKvIsCacheFile(const char *name)
{
    if (!name)
        return 0u;
    return kv_ends_with(name, SPARK_KV_SNAPSHOT_SUFFIX) ||
        kv_ends_with(name, SPARK_KV_SNAPSHOT_STATE_SUFFIX) ||
        kv_is_temp_name(name);
}

uint32_t SparkKvIsShardName(const char *name)
{
    static const char digits[] = "0123456789abcdef";
    if (!name || !name[0] || !name[1] || name[2])
        return 0u;
    return strchr(digits, name[0]) && strchr(digits, name[1]);
}

static void kv_visit_dir_files(const char *dir, KvPurgeVisitor visitor, void *ctx)
{
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
    struct stat info;
    DIR *listing = opendir(dir);
    if (!listing)
        return;
    for (;;) {
        struct dirent *item = readdir(listing);
        if (!item)
            break;
        if (!SparkKvIsCacheFile(item->d_name))
            continue;
        if ((size_t)snprintf(path, sizeof(path), "%s/%s", dir, item->d_name) >= sizeof(path))
            continue;
        if (!lstat(path, &info) && S_ISREG(info.st_mode))
            visitor(ctx, path, item->d_name, &info);
    }
    closedir(listing);
}

static SparkStatus kv_visit_store(const char *dir, KvPurgeVisitor visitor, void *ctx)
{
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
    struct stat info;
    DIR *listing = opendir(dir);
    if (!listing)
        SPARK_FAIL(errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR);
    for (;;) {
        struct dirent *item = readdir(listing);
        if (!item)
            break;
        if (!SparkKvIsShardName(item->d_name))
            continue;
        if ((size_t)snprintf(path, sizeof(path), "%s/%s", dir, item->d_name) >= sizeof(path))
            continue;
        if (!lstat(path, &info) && S_ISDIR(info.st_mode))
            kv_visit_dir_files(path, visitor, ctx);
    }
    closedir(listing);
    kv_visit_dir_files(dir, visitor, ctx);
    return SPARK_STATUS_OK;
}

static SparkStatus kv_lock_store(const char *dir, int32_t *lock_out)
{
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
    int32_t fd;
    *lock_out = -1;
    if ((size_t)snprintf(path, sizeof(path), "%s/%s", dir, SPARK_KV_SNAPSHOT_LOCK_NAME) >=
        sizeof(path))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    fd = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0 && errno != ENOENT)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (fd >= 0 && flock(fd, LOCK_EX | LOCK_NB)) {
        int32_t err = errno;
        close(fd);
        if (err != EWOULDBLOCK)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        return SPARK_STATUS_BUSY;
    }
    *lock_out = fd;
    return SPARK_STATUS_OK;
}

static void kv_tally_keep(KvPurgeTally *tally, const struct stat *info)
{
    tally->remaining_bytes += (uint64_t)info->st_size;
    if ((uint64_t)info->st_mtime < tally->oldest_seconds)
        tally->oldest_seconds = (uint64_t)info->st_mtime;
}

static void kv_tally_unlink(KvPurgeTally *tally, const char *path, const struct stat *info)
{
    if (unlink(path)) {
        tally->result->failed_unlinks++;
        kv_tally_keep(tally, info);
        return;
    }
    tally->result->deleted_files++;
    tally->result->deleted_bytes += (uint64_t)info->st_size;
    tally->freed_bytes += (uint64_t)info->st_size;
}

static void kv_visit_temp(
    void *ctx, const char *path, const char *name, const struct stat *info)
{
    KvPurgeTally *tally = ctx;
    if (!kv_is_temp_name(name))
        kv_tally_keep(tally, info);
    else
        kv_tally_unlink(tally, path, info);
}

static uint32_t kv_age_bucket(const KvPurgeTally *tally, const struct stat *info)
{
    uint64_t mt = (uint64_t)info->st_mtime;
    uint64_t age = (tally->now_seconds > mt ? tally->now_seconds - mt : 0u) /
        SPARK_KV_PURGE_BUCKET_SECONDS;
    return age >= SPARK_KV_PURGE_BUCKETS ? SPARK_KV_PURGE_BUCKETS - 1u : (uint32_t)age;
}

static void kv_visit_count(
    void *ctx, const char *path, const char *name, const struct stat *info)
{
    KvPurgeTally *tally = ctx;
    if (path && !kv_is_temp_name(name))
        tally->bucket_bytes[kv_age_bucket(tally, info)] += (uint64_t)info->st_size;
}

static void kv_visit_cut(
    void *ctx, const char *path, const char *name, const struct stat *info)
{
    KvPurgeTally *tally = ctx;
    if (kv_is_temp_name(name) || kv_age_bucket(tally, info) >= tally->cutoff_bucket)
        kv_tally_unlink(tally, path, info);
    else
        kv_tally_keep(tally, info);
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
    KvPurgeTally tally = {
        &res, kv_wall_seconds(), 0u, SPARK_KV_LEDGER_NO_OLDEST, 0u, 0u, buckets
    };
    uint32_t b = SPARK_KV_PURGE_BUCKETS;
    SparkStatus st;
    int32_t fd;
    if (!ledger || !dir || !freed)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *freed = 0u;
    st = kv_lock_store(dir, &fd);
    if (st != SPARK_STATUS_OK)
        return st;
    st = kv_visit_store(dir, kv_visit_count, &tally);
    for (; st == SPARK_STATUS_OK && b && sum < needed; b--)
        sum += buckets[b - 1u];
    tally.cutoff_bucket = b;
    if (st == SPARK_STATUS_OK)
        st = kv_visit_store(dir, kv_visit_cut, &tally);
    if (st == SPARK_STATUS_OK || st == SPARK_STATUS_NOT_FOUND)
        SparkKvLedgerRecord(ledger, dir, tally.remaining_bytes,
            tally.remaining_bytes ? tally.oldest_seconds : SPARK_KV_LEDGER_NO_OLDEST);
    if (fd >= 0)
        close(fd);
    *freed = tally.freed_bytes;
    if (st == SPARK_STATUS_OK)
        fprintf(stderr,
            "kv snapshot store %s was closed and held the node's oldest KV: "
            "deleted files=%" PRIu64 " bytes=%" PRIu64 " for the %" PRIu64
            "-byte node quota shortfall\n",
            dir, res.deleted_files, res.deleted_bytes, needed);
    return st;
}

SparkStatus SparkKvSnapshotPurgeDirectory(
    SparkKvLedger *ledger, const char *dir, SparkKvSnapshotPurgeResult *result)
{
    KvPurgeTally tally = {result, 0u, 0u, SPARK_KV_LEDGER_NO_OLDEST, 0u, 0u, 0};
    SparkStatus st;
    int32_t fd;
    if (!ledger || !dir || !result)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    st = kv_lock_store(dir, &fd);
    if (st == SPARK_STATUS_BUSY) {
        result->busy_stores++;
        return SPARK_STATUS_OK;
    }
    if (st != SPARK_STATUS_OK)
        SPARK_RETURN(st);
    st = kv_visit_store(dir, kv_visit_temp, &tally);
    if (st == SPARK_STATUS_OK) {
        result->stores++;
        if (SparkKvLedgerRecord(ledger, dir, tally.remaining_bytes, tally.oldest_seconds) !=
            SPARK_STATUS_OK)
            result->uncounted_stores++;
    }
    if (fd >= 0)
        close(fd);
    SPARK_RETURN(st);
}

static uint32_t kv_dir_has_cache(DIR *listing)
{
    for (;;) {
        struct dirent *item = readdir(listing);
        if (!item)
            return 0u;
        if (SparkKvIsCacheFile(item->d_name))
            return 1u;
    }
}

static int32_t kv_skip_entry(const struct dirent *it, uint32_t has_cache, uint32_t depth)
{
    if (!strcmp(it->d_name, ".") || !strcmp(it->d_name, "..") || SparkKvIsCacheFile(it->d_name))
        return 1;
    if ((has_cache && SparkKvIsShardName(it->d_name)) || depth >= SPARK_KV_PURGE_DEPTH_MAX)
        return 1;
    return it->d_type != DT_DIR && it->d_type != DT_UNKNOWN;
}

static int32_t kv_child_dir(
    const char *dir, const char *name, dev_t dev, char *path, size_t cap)
{
    struct stat info;
    int32_t n = snprintf(path, cap, "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= cap)
        return 0;
    return !lstat(path, &info) && S_ISDIR(info.st_mode) && info.st_dev == dev;
}

static SparkStatus kv_purge_walk(SparkKvLedger *ledger, const char *dir,
    dev_t dev, uint32_t depth, SparkKvSnapshotPurgeResult *result)
{
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
    struct stat info;
    uint32_t has_cache;
    SparkStatus st = SPARK_STATUS_OK;
    DIR *listing;
    int32_t n = snprintf(path, sizeof(path), "%s/%s", dir, SPARK_KV_SNAPSHOT_LOCK_NAME);
    if (n >= 0 && (size_t)n < sizeof(path) && !lstat(path, &info))
        SPARK_RETURN(SparkKvSnapshotPurgeDirectory(ledger, dir, result));
    listing = opendir(dir);
    if (!listing)
        return errno == EACCES || errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    has_cache = kv_dir_has_cache(listing);
    rewinddir(listing);
    for (;;) {
        struct dirent *it = readdir(listing);
        if (!it)
            break;
        if (!kv_skip_entry(it, has_cache, depth) &&
            kv_child_dir(dir, it->d_name, dev, path, sizeof(path)) &&
            kv_purge_walk(ledger, path, dev, depth + 1u, result) != SPARK_STATUS_OK)
            st = SPARK_STATUS_IO_ERROR;
    }
    closedir(listing);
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
