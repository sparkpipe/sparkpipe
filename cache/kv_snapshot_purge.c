#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_error_site.h"

#define SPARK_KV_PURGE_BUCKET_SECONDS UINT64_C(60)
#define SPARK_KV_PURGE_BUCKETS 4096u

typedef void (*SparkKvSnapshotPurgeVisitor)(void *ctx, const char *path, const char *name, const struct stat *info);

typedef struct SparkKvSnapshotPurgeTally {
	SparkKvSnapshotPurgeResult *result;
	uint64_t now_seconds, remaining_bytes, oldest_seconds, freed_bytes;
	uint32_t cutoff_bucket;
	uint64_t *bucket_bytes;
} SparkKvSnapshotPurgeTally;

typedef struct PurgeWalkCtx {
	SparkKvLedger *ledger;
	dev_t device;
	SparkKvSnapshotPurgeResult *result;
} PurgeWalkCtx;

static uint32_t snapshot_purge_ends_with(const char *name, const char *suffix) {
	size_t length = strlen(name), tail = strlen(suffix);
	return length > tail && strcmp(name + length - tail, suffix) == 0 ? 1u : 0u;
}
static uint32_t snapshot_purge_is_temporary(const char *name) {
	return strncmp(name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, strlen(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX)) == 0 ? 1u : 0u;
}
uint32_t SparkKvCacheFileName(const char *name) {
	if (name == 0) return 0u;
	if (snapshot_purge_ends_with(name, SPARK_KV_SNAPSHOT_SUFFIX) != 0u ||
		snapshot_purge_ends_with(name, SPARK_KV_SNAPSHOT_STATE_SUFFIX) != 0u) return 1u;
	return snapshot_purge_is_temporary(name);
}
uint32_t SparkKvIsShardName(const char *name) {
	static const char digits[] = "0123456789abcdef";
	if (name == 0 || name[0] == '\0' || name[1] == '\0' || name[2] != '\0') return 0u;
	return strchr(digits, name[0]) != 0 && strchr(digits, name[1]) != 0 ? 1u : 0u;
}
static void snapshot_purge_visit_files(const char *directory, SparkKvSnapshotPurgeVisitor visitor, void *context) {
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat info;
	DIR *listing = opendir(directory);
	if (listing == 0) return;
	for (;;) {
		struct dirent *item = readdir(listing);
		if (item == 0) break;
		if (SparkKvCacheFileName(item->d_name) == 0u) continue;
		if ((size_t)snprintf(path, sizeof(path), "%s/%s", directory, item->d_name) >= sizeof(path)) continue;
		if (lstat(path, &info) == 0 && S_ISREG(info.st_mode)) visitor(context, path, item->d_name, &info);
	}
	(void)closedir(listing);
}
static SparkStatus SparkKvSnapshotPurgeVisit(const char *dir, SparkKvSnapshotPurgeVisitor visitor, void *context) {
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat info;
	DIR *listing = opendir(dir);
	if (listing == 0) SPARK_FAIL(errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR);
	for (;;) {
		struct dirent *item = readdir(listing);
		if (item == 0) break;
		if (SparkKvIsShardName(item->d_name) == 0u) continue;
		if ((size_t)snprintf(path, sizeof(path), "%s/%s", dir, item->d_name) >= sizeof(path)) continue;
		if (lstat(path, &info) == 0 && S_ISDIR(info.st_mode)) snapshot_purge_visit_files(path, visitor, context);
	}
	(void)closedir(listing);
	snapshot_purge_visit_files(dir, visitor, context);
	return SPARK_STATUS_OK;
}
static SparkStatus SparkKvSnapshotPurgeLock(const char *directory, int32_t *lock_out) {
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	*lock_out = -1;
	if ((size_t)snprintf(path, sizeof(path), "%s/%s", directory, SPARK_KV_SNAPSHOT_LOCK_NAME) >= sizeof(path))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	int32_t lock = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
	if (lock < 0 && errno != ENOENT) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if (lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) != 0) {
		(void)close(lock);
		if (errno != EWOULDBLOCK) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return SPARK_STATUS_BUSY;
	}
	*lock_out = lock;
	return SPARK_STATUS_OK;
}
static void SparkKvSnapshotPurgeKeep(SparkKvSnapshotPurgeTally *tally, const struct stat *info) {
	tally->remaining_bytes += (uint64_t)info->st_size;
	if ((uint64_t)info->st_mtime < tally->oldest_seconds) tally->oldest_seconds = (uint64_t)info->st_mtime;
}
static void SparkKvSnapshotPurgeUnlink(SparkKvSnapshotPurgeTally *tally, const char *path, const struct stat *info) {
	if (unlink(path) != 0) {
		tally->result->failed_unlinks++;
		SparkKvSnapshotPurgeKeep(tally, info);
		return;
	}
	tally->result->deleted_files++;
	tally->result->deleted_bytes += (uint64_t)info->st_size;
	tally->freed_bytes += (uint64_t)info->st_size;
}
static void SparkKvSnapshotPurgeTemporary(void *context, const char *path, const char *name, const struct stat *info) {
	SparkKvSnapshotPurgeTally *tally = (SparkKvSnapshotPurgeTally *)context;
	if (snapshot_purge_is_temporary(name) == 0u) SparkKvSnapshotPurgeKeep(tally, info);
	else SparkKvSnapshotPurgeUnlink(tally, path, info);
}
static uint32_t SparkKvSnapshotPurgeBucket(const SparkKvSnapshotPurgeTally *tally, const struct stat *info) {
	uint64_t mt = (uint64_t)info->st_mtime;
	uint64_t age = tally->now_seconds > mt ? (tally->now_seconds - mt) / SPARK_KV_PURGE_BUCKET_SECONDS : 0u;
	return age >= SPARK_KV_PURGE_BUCKETS ? SPARK_KV_PURGE_BUCKETS - 1u : (uint32_t)age;
}
static void SparkKvSnapshotPurgeCount(void *context, const char *path, const char *name, const struct stat *info) {
	SparkKvSnapshotPurgeTally *tally = (SparkKvSnapshotPurgeTally *)context;
	(void)path;
	if (snapshot_purge_is_temporary(name) == 0u)
		tally->bucket_bytes[SparkKvSnapshotPurgeBucket(tally, info)] += (uint64_t)info->st_size;
}
static void SparkKvSnapshotPurgeCut(void *context, const char *path, const char *name, const struct stat *info) {
	SparkKvSnapshotPurgeTally *tally = (SparkKvSnapshotPurgeTally *)context;
	if (snapshot_purge_is_temporary(name) != 0u || SparkKvSnapshotPurgeBucket(tally, info) >= tally->cutoff_bucket)
		SparkKvSnapshotPurgeUnlink(tally, path, info);
	else SparkKvSnapshotPurgeKeep(tally, info);
}
static uint64_t snapshot_purge_wall_seconds(void) {
	struct timespec now;
	return clock_gettime(CLOCK_REALTIME, &now) == 0 ? (uint64_t)now.tv_sec : 0u;
}
SparkStatus SparkKvSnapshotPurgeOldest(
	SparkKvLedger *ledger, const char *directory, uint64_t needed_bytes, uint64_t *freed_bytes) {
	SparkKvSnapshotPurgeResult result = {0};
	uint64_t bucket_bytes[SPARK_KV_PURGE_BUCKETS] = {0}, sum = 0u;
	uint32_t bucket;
	int32_t lock;
	if (ledger == 0 || directory == 0 || freed_bytes == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*freed_bytes = 0u;
	SparkStatus status = SparkKvSnapshotPurgeLock(directory, &lock);
	if (status != SPARK_STATUS_OK) return status;
	SparkKvSnapshotPurgeTally tally = {
		&result, snapshot_purge_wall_seconds(), 0u, SPARK_KV_LEDGER_NO_OLDEST, 0u, 0u, bucket_bytes
	};
	status = SparkKvSnapshotPurgeVisit(directory, SparkKvSnapshotPurgeCount, &tally);
	for (bucket = SPARK_KV_PURGE_BUCKETS; status == SPARK_STATUS_OK && bucket != 0u && sum < needed_bytes; bucket--)
		sum += tally.bucket_bytes[bucket - 1u];
	tally.cutoff_bucket = bucket;
	if (status == SPARK_STATUS_OK) status = SparkKvSnapshotPurgeVisit(directory, SparkKvSnapshotPurgeCut, &tally);
	if (status == SPARK_STATUS_OK || status == SPARK_STATUS_NOT_FOUND)
		(void)SparkKvLedgerRecord(ledger, directory, tally.remaining_bytes,
			tally.remaining_bytes != 0u ? tally.oldest_seconds : SPARK_KV_LEDGER_NO_OLDEST);
	if (lock >= 0) (void)close(lock);
	*freed_bytes = tally.freed_bytes;
	if (status == SPARK_STATUS_OK)
		fprintf(stderr, "kv snapshot store %s was closed and held the node's oldest KV: "
			"deleted files=%llu bytes=%llu for the %llu-byte node quota shortfall\n", directory,
			(uint64_t)result.deleted_files, (uint64_t)result.deleted_bytes, (uint64_t)needed_bytes);
	return status;
}
SparkStatus SparkKvSnapshotPurgeDirectory(
	SparkKvLedger *ledger, const char *directory, SparkKvSnapshotPurgeResult *result) {
	int32_t lock;
	if (ledger == 0 || directory == 0 || result == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = SparkKvSnapshotPurgeLock(directory, &lock);
	if (status == SPARK_STATUS_BUSY) {
		result->busy_stores++;
		return SPARK_STATUS_OK;
	}
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	SparkKvSnapshotPurgeTally tally = {result, 0u, 0u, SPARK_KV_LEDGER_NO_OLDEST, 0u, 0u, 0};
	status = SparkKvSnapshotPurgeVisit(directory, SparkKvSnapshotPurgeTemporary, &tally);
	if (status == SPARK_STATUS_OK) {
		result->stores++;
		if (SparkKvLedgerRecord(ledger, directory, tally.remaining_bytes, tally.oldest_seconds) != SPARK_STATUS_OK)
			result->uncounted_stores++;
	}
	if (lock >= 0) (void)close(lock);
	SPARK_RETURN(status);
}
static uint32_t snapshot_purge_has_cache(DIR *listing) {
	uint32_t holds_cache = 0u;
	for (;;) {
		struct dirent *item = readdir(listing);
		if (item == 0) break;
		if (SparkKvCacheFileName(item->d_name) != 0u) {
			holds_cache = 1u;
			break;
		}
	}
	rewinddir(listing);
	return holds_cache;
}
static SparkStatus SparkKvSnapshotPurgeWalk(const PurgeWalkCtx *ctx, const char *directory, uint32_t depth);
static SparkStatus snapshot_purge_walk_child(
	const PurgeWalkCtx *ctx, const char *directory, const struct dirent *item, uint32_t holds_cache, uint32_t depth) {
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat info;
	if (strcmp(item->d_name, ".") == 0 || strcmp(item->d_name, "..") == 0) return SPARK_STATUS_OK;
	if (SparkKvCacheFileName(item->d_name) != 0u || (holds_cache != 0u && SparkKvIsShardName(item->d_name) != 0u))
		return SPARK_STATUS_OK;
	if (depth >= SPARK_KV_PURGE_DEPTH_MAX || (item->d_type != DT_DIR && item->d_type != DT_UNKNOWN))
		return SPARK_STATUS_OK;
	if ((size_t)snprintf(path, sizeof(path), "%s/%s", directory, item->d_name) >= sizeof(path)) return SPARK_STATUS_OK;
	if (lstat(path, &info) != 0 || !S_ISDIR(info.st_mode) || info.st_dev != ctx->device) return SPARK_STATUS_OK;
	return SparkKvSnapshotPurgeWalk(ctx, path, depth + 1u);
}
static SparkStatus SparkKvSnapshotPurgeWalk(const PurgeWalkCtx *ctx, const char *directory, uint32_t depth) {
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat info;
	if ((size_t)snprintf(path, sizeof(path), "%s/%s", directory, SPARK_KV_SNAPSHOT_LOCK_NAME) < sizeof(path) &&
		lstat(path, &info) == 0)
		SPARK_RETURN(SparkKvSnapshotPurgeDirectory(ctx->ledger, directory, ctx->result));
	DIR *listing = opendir(directory);
	if (listing == 0) return errno == EACCES || errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	uint32_t holds_cache = snapshot_purge_has_cache(listing);
	SparkStatus status = SPARK_STATUS_OK;
	for (;;) {
		struct dirent *item = readdir(listing);
		if (item == 0) break;
		if (snapshot_purge_walk_child(ctx, directory, item, holds_cache, depth) != SPARK_STATUS_OK)
			status = SPARK_STATUS_IO_ERROR;
	}
	(void)closedir(listing);
	if (holds_cache != 0u && SparkKvSnapshotPurgeDirectory(ctx->ledger, directory, ctx->result) != SPARK_STATUS_OK)
		status = SPARK_STATUS_IO_ERROR;
	SPARK_RETURN(status);
}
SparkStatus SparkKvSnapshotPurgeTree(SparkKvLedger *ledger, const char *root, SparkKvSnapshotPurgeResult *result) {
	struct stat info;
	if (ledger == 0 || root == 0 || root[0] != '/' || result == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(result, 0, sizeof(*result));
	if (lstat(root, &info) != 0 || !S_ISDIR(info.st_mode)) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	SparkKvLedgerForgetMissing(ledger);
	PurgeWalkCtx ctx = {ledger, info.st_dev, result};
	SPARK_RETURN(SparkKvSnapshotPurgeWalk(&ctx, root, 0u));
}
