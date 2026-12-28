#pragma once

#include <stdint.h>

#include "sparkpipe/spark_kv_ledger.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_KV_SNAPSHOT_ABI_VERSION 8u
#define SPARK_KV_SNAPSHOT_FORMAT_VERSION 2u
#define SPARK_KV_SNAPSHOT_MAGIC 0x31504e534b565053ULL
#define SPARK_KV_SNAPSHOT_MAX_SEGMENTS 4u
#define SPARK_KV_SNAPSHOT_PATH_BYTES 1024u
#define SPARK_KV_SNAPSHOT_ALIGNMENT 4096ULL
#define SPARK_KV_SNAPSHOT_SUFFIX ".kvs"
#define SPARK_KV_SNAPSHOT_STATE_SUFFIX ".kvst"
#define SPARK_KV_SNAPSHOT_FILE_PAGES 0u
#define SPARK_KV_SNAPSHOT_FILE_STATE 1u
#define SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX ".kvs-writing-"
#define SPARK_KV_SNAPSHOT_LOCK_NAME ".kvs-lock"
#define SPARK_KV_SNAPSHOT_SHARD_COUNT 256u
#define SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY 1024u
#define SPARK_KV_SNAPSHOT_SCAN_THREADS 8u
#define SPARK_KV_SNAPSHOT_USE_STAMP_SECONDS 60ULL
#define SPARK_KV_DETACHED_POOL_SECONDS 3600ULL
#define SPARK_KV_PURGE_SECONDS 60u
#define SPARK_KV_PURGE_DEPTH_MAX 16u
#define SPARK_KV_SNAPSHOT_OPEN_WAIT_NS 30000000000ULL

typedef struct SparkKvSnapshotPurgeResult {
	uint64_t deleted_files, deleted_bytes;
	uint32_t stores, busy_stores, failed_unlinks, uncounted_stores;
} SparkKvSnapshotPurgeResult;

typedef struct SparkKvSnapshotKey {
	uint8_t layout_sha256[SPARK_SHA256_DIGEST_BYTES];
	uint8_t identity_sha256[SPARK_SHA256_DIGEST_BYTES];
	uint32_t token_count, file_kind;
} SparkKvSnapshotKey;

typedef struct SparkKvSnapshotSegment {
	uint32_t kind, reserved0;
	uint64_t bytes;
	void *data;
} SparkKvSnapshotSegment;

typedef struct SparkKvSnapshotFileSegment {
	uint32_t kind, reserved0;
	uint64_t offset, bytes;
	uint8_t sha256[SPARK_SHA256_DIGEST_BYTES];
} SparkKvSnapshotFileSegment;

typedef struct SparkKvSnapshotFileHeader {
	uint64_t magic;
	uint32_t format_version, header_bytes;
	SparkKvSnapshotKey key, parent;
	uint32_t segment_count, reserved0;
	uint64_t file_bytes;
	SparkKvSnapshotFileSegment segments[SPARK_KV_SNAPSHOT_MAX_SEGMENTS];
	uint8_t header_sha256[SPARK_SHA256_DIGEST_BYTES];
} SparkKvSnapshotFileHeader;

typedef struct SparkKvSnapshotStore {
	uint32_t abi_version, descriptor_bytes;
	char directory[SPARK_KV_SNAPSHOT_PATH_BYTES];
	SparkKvLedger *ledger;
	uint32_t ledger_slot, reserved1;
	uint64_t quota_bytes, queue_maximum_bytes, used_bytes, file_count;
	uint64_t write_count, write_bytes, write_ns, write_failure_count;
	uint64_t queued_count, queued_bytes, queue_full_count, spare_bytes, spare_maximum_bytes;
	uint64_t duplicate_count, eviction_count, evicted_bytes, quota_refusal_count, quota_honored_bytes;
	uint64_t pruned_count, read_count, read_bytes, read_ns, miss_count, checksum_failure_count;
	uint64_t removed_temporary_count, removed_legacy_count, orphan_count;
	SparkStatus failed_status;
	uint32_t reserved0;
	uint64_t failed_at_ns, failure_retry_ns, recovered_count;
	void *runtime;
} SparkKvSnapshotStore;

typedef struct SparkKvSnapshotWriteTicket {
	SparkKvSnapshotKey key, parent;
	uint32_t segment_count, reserved0;
	uint64_t file_bytes;
	SparkKvSnapshotSegment segments[SPARK_KV_SNAPSHOT_MAX_SEGMENTS];
	void *job;
} SparkKvSnapshotWriteTicket;

typedef struct SparkKvSnapshotWritePlan {
	const SparkKvSnapshotKey *key, *parent;
	const uint32_t *kinds;
	const uint64_t *bytes;
	uint32_t segment_count, reserved0;
	uint64_t used_seconds;
} SparkKvSnapshotWritePlan;

typedef struct SparkKvSnapshotSegmentRead {
	uint32_t segment_index, kind;
	void *data;
	uint64_t capacity;
	uint64_t *bytes_out;
} SparkKvSnapshotSegmentRead;

#define SPARK_KV_SNAPSHOT_STORE_BYTES ((uint32_t)sizeof(SparkKvSnapshotStore))
#define SPARK_KV_SNAPSHOT_FAILURE_RETRY_NS 10000000000ULL

SparkStatus SparkKvSnapshotStoreOpen(SparkKvSnapshotStore *, const char *, SparkKvLedger *, uint64_t);
void SparkKvSnapshotStoreClose(SparkKvSnapshotStore *);
SparkStatus SparkKvSnapshotStoreSample(SparkKvSnapshotStore *, SparkKvSnapshotStore *);
SparkStatus SparkKvSnapshotPrune(SparkKvSnapshotStore *, const uint8_t *);
SparkStatus SparkKvSnapshotCountLayout(SparkKvSnapshotStore *, const uint8_t *, uint64_t *, uint64_t *);
SparkStatus SparkKvSnapshotBinaryDigest(const void *, uint8_t *, char *, uint32_t);
SparkStatus SparkKvSnapshotPath(
    const SparkKvSnapshotStore *, const SparkKvSnapshotKey *, const SparkKvSnapshotKey *, char *, uint32_t);
SparkStatus SparkKvSnapshotWrite(
    SparkKvSnapshotStore *, const SparkKvSnapshotKey *, const SparkKvSnapshotKey *,
    const SparkKvSnapshotSegment *, uint32_t);
SparkStatus SparkKvWriteBegin(SparkKvSnapshotStore *, const SparkKvSnapshotWritePlan *, SparkKvSnapshotWriteTicket *);
SparkStatus SparkKvSnapshotParent(SparkKvSnapshotStore *, const SparkKvSnapshotKey *, SparkKvSnapshotKey *);
uint32_t SparkKvSnapshotContains(SparkKvSnapshotStore *, const SparkKvSnapshotKey *);
uint32_t SparkKvSnapshotStored(SparkKvSnapshotStore *, const SparkKvSnapshotKey *);
SparkStatus SparkKvSnapshotWriteCommit(SparkKvSnapshotStore *, SparkKvSnapshotWriteTicket *);
uint32_t SparkKvTakeFailed(SparkKvSnapshotStore *, SparkKvSnapshotKey *, SparkStatus *, uint32_t, uint32_t *);
void SparkKvSnapshotWriteCancel(SparkKvSnapshotStore *, SparkKvSnapshotWriteTicket *);
SparkStatus SparkKvSnapshotFlush(SparkKvSnapshotStore *);
SparkStatus SparkKvSnapshotSyncDisk(SparkKvSnapshotStore *);
SparkStatus SparkKvSnapshotStat(SparkKvSnapshotStore *, const SparkKvSnapshotKey *, SparkKvSnapshotFileHeader *);
SparkStatus SparkKvSnapshotRead(
    SparkKvSnapshotStore *, const SparkKvSnapshotKey *, SparkKvSnapshotSegment *, uint32_t);
SparkStatus SparkKvReadSegment(
    SparkKvSnapshotStore *, const SparkKvSnapshotKey *, const SparkKvSnapshotSegmentRead *);
SparkStatus SparkKvSnapshotRemove(SparkKvSnapshotStore *, const SparkKvSnapshotKey *);
uint32_t SparkKvIsCacheFile(const char *);
uint32_t SparkKvIsShardName(const char *);
#define SparkKvSnapshotIsCacheFileName SparkKvIsCacheFile
#define SparkKvSnapshotIsShardName SparkKvIsShardName
#define SparkKvSnapshotTakeFailedWrites SparkKvTakeFailed
#define SparkKvSnapshotWriteBegin(st_p, k_p, par_p, kd_p, by_p, sc_v, us_v, tk_p) \
    SparkKvWriteBegin((st_p), &(const SparkKvSnapshotWritePlan){ \
        (k_p), (par_p), (kd_p), (by_p), (sc_v), 0u, (us_v)}, (tk_p))
#define SparkKvSnapshotReadSegment(st_p, k_p, idx_v, kd_v, dt_p, cap_v, out_p) \
    SparkKvReadSegment((st_p), (k_p), &(const SparkKvSnapshotSegmentRead){ \
        (idx_v), (kd_v), (dt_p), (cap_v), (out_p)})
SparkStatus SparkKvSnapshotPurgeDirectory(SparkKvLedger *, const char *, SparkKvSnapshotPurgeResult *);
SparkStatus SparkKvSnapshotPurgeTree(SparkKvLedger *, const char *, SparkKvSnapshotPurgeResult *);
SparkStatus SparkKvSnapshotPurgeOldest(SparkKvLedger *, const char *, uint64_t, uint64_t *);

#ifdef __cplusplus
}
#endif
