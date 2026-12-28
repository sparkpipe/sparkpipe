#pragma once

#include "kv_snapshot_types.h"

#if defined(__linux__)
#include <sys/statvfs.h>
#endif

#define KVSNAP_DIGEST_SLOTS 8u
#define KVSNAP_DIGEST_WORDS 139u

typedef struct KvSnapStoreArgs {
	const SparkKvSnapshotKey *key;
	const SparkKvSnapshotKey *parent;
	const SparkKvSnapshotSegment *segments;
	uint32_t segment_count;
	uint32_t reserved0;
	uint64_t used_seconds;
} KvSnapStoreArgs;

typedef struct KvSnapScanWork {
	SparkKvSnapshotStore *store;
	uint64_t removed_temporary;
	uint64_t removed_misplaced;
	uint32_t first;
	SparkStatus status;
} KvSnapScanWork;

typedef struct KvSnapDigestEntry {
	uint64_t device;
	uint64_t inode;
	uint64_t size;
	int64_t mtime_sec;
	int64_t mtime_nsec;
	int64_t ctime_sec;
	int64_t ctime_nsec;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
} KvSnapDigestEntry;

typedef union KvSnapDigestPack {
	KvSnapDigestEntry entry;
	uint64_t words[KVSNAP_DIGEST_WORDS];
} KvSnapDigestPack;

typedef struct KvSnapDigestSlot {
	uint32_t seq;
	uint32_t pad;
	uint64_t words[KVSNAP_DIGEST_WORDS];
} KvSnapDigestSlot;

_Static_assert(
    sizeof(KvSnapDigestEntry) == KVSNAP_DIGEST_WORDS * sizeof(uint64_t),
    "KvSnapDigestEntry word size mismatch");

static KvSnapDigestSlot g_kvsnap_digest_slots[KVSNAP_DIGEST_SLOTS];
static uint32_t g_kvsnap_digest_next;
static uint32_t g_kvsnap_digest_busy;

static SparkStatus kvsnap_entry_path(
    const SparkKvSnapshotStore *store,
    const SparkKvSnapshotIndexEntry *entry,
    char *path,
    uint32_t path_capacity)
{
	SparkKvSnapshotKey parent;
	kvsnap_entry_parent(entry, &parent);
	return SparkKvSnapshotPath(store, &entry->key, &parent, path, path_capacity);
}

static void kvsnap_stamp_file(const char *path, uint64_t used_seconds)
{
	struct timespec stamps[2];
	stamps[0].tv_sec = (time_t)used_seconds;
	stamps[1].tv_sec = (time_t)used_seconds;
	stamps[0].tv_nsec = 0;
	stamps[1].tv_nsec = 0;
	(void)utimensat(AT_FDCWD, path, stamps, 0);
}

static void kvsnap_stamp_locked(
    SparkKvSnapshotStore *store,
    uint32_t index,
    uint64_t used_seconds)
{
	SparkKvSnapshotIndexEntry *entry = &kvsnap_rt(store)->entries[index];
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	if (used_seconds < entry->used_seconds + SPARK_KV_SNAPSHOT_USE_STAMP_SECONDS) {
		return;
	}
	entry->used_seconds = used_seconds;
	if (kvsnap_entry_path(store, entry, path, sizeof(path)) == SPARK_STATUS_OK) {
		kvsnap_stamp_file(path, used_seconds);
	}
}

static void kvsnap_idx_touch(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    uint64_t used_seconds)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	uint32_t index = kvsnap_idx_find(runtime, key);
	if (index == SPARK_KV_SNAPSHOT_NO_ENTRY) {
		return;
	}
	kvsnap_stamp_locked(store, index, used_seconds);
	runtime->recency++;
	runtime->entries[index].recency = runtime->recency;
	if (runtime->entries[index].in_lru != 0u && kvsnap_is_orphan(&runtime->entries[index]) == 0u) {
		kvsnap_lru_push(runtime, index, 0u);
	}
}

static void kvsnap_unlink_locked(SparkKvSnapshotStore *store, uint32_t index)
{
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	if (kvsnap_entry_path(store, &kvsnap_rt(store)->entries[index], path, sizeof(path)) ==
	    SPARK_STATUS_OK) {
		(void)unlink(path);
	}
	kvsnap_idx_remove(store, index);
}

static uint64_t kvsnap_oldest_locked(SparkKvSnapshotStore *store)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	uint32_t victim = runtime->lru_head;
	while (victim != SPARK_KV_SNAPSHOT_NO_ENTRY && runtime->entries[victim].pins != 0u) {
		victim = runtime->entries[victim].lru_next;
	}
	return victim == SPARK_KV_SNAPSHOT_NO_ENTRY
		? SPARK_KV_LEDGER_NO_OLDEST : runtime->entries[victim].used_seconds;
}

static uint64_t kvsnap_evict_locked(SparkKvSnapshotStore *store, uint64_t older_than_seconds)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	uint64_t bytes;
	uint32_t victim = runtime->lru_head;
	while (victim != SPARK_KV_SNAPSHOT_NO_ENTRY && runtime->entries[victim].pins != 0u) {
		victim = runtime->entries[victim].lru_next;
	}
	if (victim == SPARK_KV_SNAPSHOT_NO_ENTRY ||
	    runtime->entries[victim].used_seconds > older_than_seconds) {
		return 0u;
	}
	bytes = runtime->entries[victim].bytes;
	store->eviction_count++;
	store->evicted_bytes += bytes;
	kvsnap_unlink_locked(store, victim);
	return bytes;
}

static void kvsnap_publish_locked(SparkKvSnapshotStore *store)
{
	SparkKvLedgerPublish(
	    store->ledger, store->ledger_slot, store->used_bytes, kvsnap_oldest_locked(store));
}

static uint64_t kvsnap_own_bytes(void *context)
{
	SparkKvSnapshotStore *store = (SparkKvSnapshotStore *)context;
	uint64_t bytes;
	pthread_mutex_lock(&kvsnap_rt(store)->mutex);
	bytes = store->used_bytes;
	pthread_mutex_unlock(&kvsnap_rt(store)->mutex);
	return bytes;
}

static uint64_t kvsnap_own_oldest(void *context)
{
	SparkKvSnapshotStore *store = (SparkKvSnapshotStore *)context;
	uint64_t oldest;
	pthread_mutex_lock(&kvsnap_rt(store)->mutex);
	oldest = kvsnap_oldest_locked(store);
	pthread_mutex_unlock(&kvsnap_rt(store)->mutex);
	return oldest;
}

static uint64_t kvsnap_evict_own(void *context, uint64_t older_than_seconds)
{
	SparkKvSnapshotStore *store = (SparkKvSnapshotStore *)context;
	uint64_t bytes;
	pthread_mutex_lock(&kvsnap_rt(store)->mutex);
	bytes = kvsnap_evict_locked(store, older_than_seconds);
	pthread_mutex_unlock(&kvsnap_rt(store)->mutex);
	return bytes;
}

static SparkStatus kvsnap_quota_room(
    SparkKvSnapshotStore *store,
    uint64_t incoming_bytes,
    uint64_t wait_ns)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkKvLedgerUsage usage;
	SparkStatus status = SparkKvLedgerMakeRoom(
	    store->ledger, store->ledger_slot, incoming_bytes, wait_ns,
	    kvsnap_evict_own, store, kvsnap_own_bytes, kvsnap_own_oldest);
	if (status != SPARK_STATUS_CAPACITY_EXCEEDED) {
		SPARK_RETURN(status);
	}
	pthread_mutex_lock(&runtime->mutex);
	store->quota_refusal_count++;
	if ((store->quota_refusal_count & (store->quota_refusal_count - 1u)) == 0u &&
	    SparkKvLedgerSample(store->ledger, &usage) == SPARK_STATUS_OK) {
		fprintf(
		    stderr,
		    "kv snapshot store %s refused a %" PRIu64 "-byte file for the node KV quota: "
		    "%" PRIu64 " of %" PRIu64 " bytes used (snapshots %" PRIu64 " in %" PRIu32 " stores, "
		    "backing %" PRIu64 " in %" PRIu32 "), and the store holding the oldest files freed "
		    "nothing in %" PRIu64 " ms (refusal %" PRIu64 ")\n",
		    store->directory, incoming_bytes, usage.used_bytes, usage.quota_bytes,
		    usage.snapshot_bytes, usage.snapshot_slots, usage.backing_bytes,
		    usage.backing_slots, wait_ns / UINT64_C(1000000), store->quota_refusal_count);
	}
	pthread_mutex_unlock(&runtime->mutex);
	return SPARK_STATUS_CAPACITY_EXCEEDED;
}

static void kvsnap_honor_locked(SparkKvSnapshotStore *store)
{
	uint64_t others = SPARK_KV_LEDGER_NO_OLDEST;
	uint64_t request = SparkKvLedgerTakeRequest(store->ledger, store->ledger_slot, &others);
	uint64_t freed = 0u;
	while (freed < request) {
		uint64_t bytes = kvsnap_evict_locked(store, others);
		if (bytes == 0u) {
			break;
		}
		freed += bytes;
	}
	store->quota_honored_bytes += freed;
	if (request != 0u) {
		fprintf(
		    stderr,
		    "kv snapshot store %s freed %" PRIu64 " of the %" PRIu64
		    " bytes the node KV quota asked of its oldest files\n",
		    store->directory, freed, request);
	}
	kvsnap_publish_locked(store);
}

static uint64_t kvsnap_quota_bytes(const SparkKvSnapshotStore *store)
{
	return store->ledger->file->quota_bytes;
}

static SparkStatus kvsnap_xfer_err(ssize_t done, int32_t err, uint32_t is_write)
{
	if (is_write != 0u && done < 0 && err == ENOSPC) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (is_write == 0u && done == 0) {
		return SPARK_STATUS_HASH_MISMATCH;
	}
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus kvsnap_xfer_exact(
    int32_t descriptor,
    void *data,
    uint64_t bytes,
    uint64_t offset,
    uint32_t is_write)
{
	uint8_t *cursor = (uint8_t *)data;
	while (bytes != 0u) {
		size_t chunk = (size_t)SparkMinU64(bytes, UINT64_C(1) << 30u);
		ssize_t done;
		if (offset > (uint64_t)INT64_MAX - (uint64_t)chunk) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		done = is_write != 0u
			? pwrite(descriptor, cursor, chunk, (off_t)offset)
			: pread(descriptor, cursor, chunk, (off_t)offset);
		if (done < 0 && errno == EINTR) {
			continue;
		}
		if (done <= 0) {
			return kvsnap_xfer_err(done, errno, is_write);
		}
		cursor += (uint64_t)done;
		offset += (uint64_t)done;
		bytes -= (uint64_t)done;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_write_exact(
    int32_t descriptor,
    const void *data,
    uint64_t bytes,
    uint64_t offset)
{
	return kvsnap_xfer_exact(descriptor, (void *)(uintptr_t)data, bytes, offset, 1u);
}

static SparkStatus kvsnap_read_exact(
    int32_t descriptor,
    void *data,
    uint64_t bytes,
    uint64_t offset)
{
	return kvsnap_xfer_exact(descriptor, data, bytes, offset, 0u);
}

static SparkStatus kvsnap_file_bytes(
    const uint64_t *bytes,
    uint32_t segment_count,
    uint64_t *file_bytes)
{
	const uint64_t limit = (uint64_t)INT64_MAX - SPARK_KV_SNAPSHOT_ALIGNMENT;
	uint64_t cursor = kvsnap_align(sizeof(SparkKvSnapshotFileHeader));
	uint32_t index;
	for (index = 0u; index < segment_count; index++) {
		if (cursor > limit || bytes[index] > limit - cursor) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		cursor = kvsnap_align(cursor + bytes[index]);
	}
	*file_bytes = cursor;
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_build_header(
    const SparkKvSnapshotKey *key,
    const SparkKvSnapshotKey *parent,
    const SparkKvSnapshotSegment *segments,
    uint32_t segment_count,
    SparkKvSnapshotFileHeader *header)
{
	uint64_t cursor;
	uint32_t index;
	memset(header, 0, sizeof(*header));
	header->magic = SPARK_KV_SNAPSHOT_MAGIC;
	header->format_version = SPARK_KV_SNAPSHOT_FORMAT_VERSION;
	header->header_bytes = sizeof(*header);
	header->key = *key;
	if (kvsnap_has_parent(key, parent) != 0u) {
		header->parent = *parent;
	}
	header->segment_count = segment_count;
	const uint64_t limit = (uint64_t)INT64_MAX - SPARK_KV_SNAPSHOT_ALIGNMENT;
	cursor = kvsnap_align(sizeof(*header));
	for (index = 0u; index < segment_count; index++) {
		const SparkKvSnapshotSegment *seg = &segments[index];
		if (seg->kind == 0u || seg->reserved0 != 0u) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		if (cursor > limit || seg->bytes > limit - cursor) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		if (seg->bytes != 0u && seg->data == 0) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		header->segments[index].kind = seg->kind;
		header->segments[index].offset = cursor;
		header->segments[index].bytes = seg->bytes;
		kvsnap_buf_digest(seg->data, seg->bytes, header->segments[index].sha256);
		cursor = kvsnap_align(cursor + seg->bytes);
	}
	header->file_bytes = cursor;
	kvsnap_hdr_digest(header, header->header_sha256);
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_write_payload(
    int32_t descriptor,
    const SparkKvSnapshotFileHeader *header,
    const SparkKvSnapshotSegment *segments,
    uint32_t segment_count,
    const char **step_out)
{
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t index;
	for (index = 0u; status == SPARK_STATUS_OK && index < segment_count; index++) {
		status = kvsnap_write_exact(
		    descriptor, segments[index].data,
		    segments[index].bytes, header->segments[index].offset);
	}
	if (status == SPARK_STATUS_OK) {
		status = kvsnap_write_exact(descriptor, header, sizeof(*header), 0u);
	}
	if (status != SPARK_STATUS_OK) {
		*step_out = "write";
		return status;
	}
	if (ftruncate(descriptor, (off_t)header->file_bytes) != 0) {
		*step_out = "truncate";
		return errno == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_write_file(
    SparkKvSnapshotStore *store,
    const char *path,
    const SparkKvSnapshotFileHeader *header,
    const SparkKvSnapshotSegment *segments,
    uint32_t segment_count)
{
	char temporary[SPARK_KV_SNAPSHOT_PATH_BYTES];
	const char *step = 0;
	SparkStatus status;
	uint64_t seq = __atomic_add_fetch(&kvsnap_rt(store)->sequence, 1u, __ATOMIC_RELAXED);
	int32_t written = snprintf(
	    temporary, sizeof(temporary), "%s/%02" PRIx32 "/%s%" PRId64 "-%" PRIu64,
	    store->directory, (uint32_t)header->key.identity_sha256[0],
	    SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, (int64_t)getpid(), seq);
	int32_t descriptor;
	int32_t failure = 0;
	if (written < 0 || (size_t)written >= sizeof(temporary)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	descriptor = open(temporary, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (descriptor < 0) {
		failure = errno;
		fprintf(stderr, "KV-SNAPSHOT write %s failed at open errno=%" PRId32 " (%s)\n",
		    temporary, failure, strerror(failure));
		SPARK_FAIL(failure == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR);
	}
	status = kvsnap_write_payload(descriptor, header, segments, segment_count, &step);
	if (status != SPARK_STATUS_OK) {
		failure = errno;
	}
	if (close(descriptor) != 0 && status == SPARK_STATUS_OK) {
		failure = errno;
		status = SPARK_STATUS_IO_ERROR;
		step = "close";
	}
	if (status == SPARK_STATUS_OK && rename(temporary, path) != 0) {
		failure = errno;
		status = SPARK_STATUS_IO_ERROR;
		step = "rename";
	}
	if (status != SPARK_STATUS_OK) {
		fprintf(stderr, "KV-SNAPSHOT write %s failed at %s errno=%" PRId32 " (%s)\n",
		    path, step != 0 ? step : "io", failure, strerror(failure));
		(void)unlink(temporary);
		SPARK_RETURN(status);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_fail_gate(const SparkKvSnapshotStore *store)
{
	if (store->failed_status != SPARK_STATUS_OK &&
	    SparkMonotonicNs() - store->failed_at_ns < store->failure_retry_ns) {
		return store->failed_status;
	}
	return SPARK_STATUS_OK;
}

static void kvsnap_pin_locked(
    SparkKvSnapshotRuntime *runtime,
    const SparkKvSnapshotKey *key,
    int32_t delta)
{
	uint32_t index = kvsnap_idx_find(runtime, key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY && (delta > 0 || runtime->entries[index].pins != 0u)) {
		runtime->entries[index].pins = (uint32_t)((int32_t)runtime->entries[index].pins + delta);
	}
}

static SparkStatus kvsnap_replace_index(
    SparkKvSnapshotStore *store,
    const KvSnapStoreArgs *args,
    const char *path,
    uint64_t file_bytes)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	uint32_t existing = kvsnap_idx_find(runtime, args->key);
	uint32_t pins = 0u;
	SparkStatus status;
	KvSnapInsertSpec spec;
	if (existing != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		char old_path[SPARK_KV_SNAPSHOT_PATH_BYTES];
		pins = runtime->entries[existing].pins;
		if (kvsnap_entry_path(store, &runtime->entries[existing], old_path, sizeof(old_path)) ==
		        SPARK_STATUS_OK &&
		    strcmp(old_path, path) != 0) {
			(void)unlink(old_path);
		}
		kvsnap_idx_remove(store, existing);
	}
	if (runtime->free_head == SPARK_KV_SNAPSHOT_NO_ENTRY) {
		uint32_t parented = kvsnap_has_parent(args->key, args->parent);
		if (parented != 0u) {
			kvsnap_pin_locked(runtime, args->parent, 1);
		}
		(void)kvsnap_evict_locked(store, UINT64_MAX);
		if (parented != 0u) {
			kvsnap_pin_locked(runtime, args->parent, -1);
		}
		if (runtime->free_head == SPARK_KV_SNAPSHOT_NO_ENTRY) {
			(void)kvsnap_evict_locked(store, UINT64_MAX);
		}
	}
	runtime->recency++;
	spec = (KvSnapInsertSpec){
	    .key = args->key,
	    .parent = args->parent,
	    .bytes = file_bytes,
	    .recency = runtime->recency,
	    .used_seconds = args->used_seconds,
	    .link_edges = 1u,
	};
	status = kvsnap_idx_insert(store, &spec);
	if (status != SPARK_STATUS_OK) {
		(void)unlink(path);
		return status;
	}
	if (pins != 0u) {
		uint32_t inserted = kvsnap_idx_find(runtime, args->key);
		if (inserted != SPARK_KV_SNAPSHOT_NO_ENTRY) {
			runtime->entries[inserted].pins = pins;
		}
	}
	return SPARK_STATUS_OK;
}

static void kvsnap_note_outcome(
    SparkKvSnapshotStore *store,
    SparkStatus status,
    uint64_t file_bytes,
    uint64_t start_ns)
{
	if (status == SPARK_STATUS_OK) {
		store->write_count++;
		store->write_bytes += file_bytes;
		store->write_ns += SparkMonotonicNs() - start_ns;
		if (store->failed_status != SPARK_STATUS_OK) {
			fprintf(stderr, "kv snapshot store %s writes again after status %" PRIu32 "\n",
			    store->directory, (uint32_t)store->failed_status);
			store->failed_status = SPARK_STATUS_OK;
			store->recovered_count++;
		}
		return;
	}
	store->write_failure_count++;
	if (status == SPARK_STATUS_IO_ERROR || status == SPARK_STATUS_CAPACITY_EXCEEDED) {
		store->failed_status = status;
		store->failed_at_ns = SparkMonotonicNs();
		fprintf(
		    stderr,
		    "kv snapshot store %s write failed status=%" PRIu32
		    "; writes are refused for %" PRIu64 " ms, then one probes the store\n",
		    store->directory, (uint32_t)status,
		    store->failure_retry_ns / UINT64_C(1000000));
	}
}

static SparkStatus kvsnap_reserve_write(
    SparkKvSnapshotStore *store,
    const KvSnapStoreArgs *args,
    uint32_t parented,
    uint64_t file_bytes)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkStatus status;
	pthread_mutex_lock(&runtime->mutex);
	if (parented != 0u) {
		uint32_t p_idx;
		kvsnap_pin_locked(runtime, args->parent, 1);
		p_idx = kvsnap_idx_find(runtime, args->parent);
		if (p_idx != SPARK_KV_SNAPSHOT_NO_ENTRY) {
			kvsnap_stamp_locked(store, p_idx, args->used_seconds);
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	pthread_mutex_lock(&runtime->quota_mutex);
	status = kvsnap_quota_room(store, file_bytes, SPARK_KV_LEDGER_WAIT_NS);
	pthread_mutex_lock(&runtime->mutex);
	if (status == SPARK_STATUS_OK) {
		store->used_bytes += file_bytes;
	} else {
		if (parented != 0u) {
			kvsnap_pin_locked(runtime, args->parent, -1);
		}
		kvsnap_publish_locked(store);
	}
	pthread_mutex_unlock(&runtime->mutex);
	pthread_mutex_unlock(&runtime->quota_mutex);
	return status;
}

static SparkStatus kvsnap_store_file(SparkKvSnapshotStore *store, const KvSnapStoreArgs *args)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkKvSnapshotFileHeader header;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint64_t start_ns = SparkMonotonicNs();
	uint32_t parented = kvsnap_has_parent(args->key, args->parent);
	SparkStatus status = SparkKvSnapshotPath(store, args->key, args->parent, path, sizeof(path));
	if (status == SPARK_STATUS_OK) {
		status = kvsnap_build_header(
		    args->key, args->parent, args->segments, args->segment_count, &header);
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvsnap_reserve_write(store, args, parented, header.file_bytes);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvsnap_write_file(store, path, &header, args->segments, args->segment_count);
	if (status == SPARK_STATUS_OK &&
	    args->used_seconds + SPARK_KV_SNAPSHOT_USE_STAMP_SECONDS <= kvsnap_wall_sec()) {
		kvsnap_stamp_file(path, args->used_seconds);
	}
	pthread_mutex_lock(&runtime->mutex);
	store->used_bytes -= header.file_bytes;
	if (parented != 0u) {
		kvsnap_pin_locked(runtime, args->parent, -1);
	}
	if (status == SPARK_STATUS_OK) {
		status = kvsnap_replace_index(store, args, path, header.file_bytes);
	}
	kvsnap_note_outcome(store, status, header.file_bytes, start_ns);
	kvsnap_publish_locked(store);
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}

#define SparkKvSnapshotStoreFile(st_p, k_p, p_p, seg_p, sc_v, us_v) \
    kvsnap_store_file((st_p), &(const KvSnapStoreArgs){ \
        .key = (k_p), .parent = (p_p), .segments = (seg_p), \
        .segment_count = (sc_v), .reserved0 = 0u, .used_seconds = (us_v)})

static SparkStatus kvsnap_commit_file(SparkKvSnapshotStore *store, const KvSnapStoreArgs *args)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkStatus status = kvsnap_store_file(store, args);
	if (status == SPARK_STATUS_OK) {
		return SPARK_STATUS_OK;
	}
	pthread_mutex_lock(&runtime->mutex);
	if (runtime->failed_key_count < SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY) {
		runtime->failed_keys[runtime->failed_key_count] = *args->key;
		runtime->failed_key_status[runtime->failed_key_count] = status;
		runtime->failed_key_count++;
	} else {
		runtime->failed_keys_lost++;
	}
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}

static KvSnapJob *kvsnap_next_ready(SparkKvSnapshotRuntime *runtime)
{
	KvSnapJob *job;
	for (job = runtime->jobs; job != 0; job = job->next) {
		if (job->ready != 0u) {
			return job;
		}
	}
	return 0;
}

static void kvsnap_unlink_job(SparkKvSnapshotStore *store, KvSnapJob *target)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	KvSnapJob **link;
	for (link = &runtime->jobs; *link != 0; link = &(*link)->next) {
		if (*link == target) {
			*link = target->next;
			store->queued_count--;
			store->queued_bytes -= target->file_bytes;
			return;
		}
	}
}

static void kvsnap_wait_wake(SparkKvSnapshotRuntime *runtime)
{
	struct timespec deadline;
#if defined(__APPLE__)
	if (clock_gettime(CLOCK_REALTIME, &deadline) != 0) {
		pthread_cond_wait(&runtime->wake, &runtime->mutex);
		return;
	}
#else
	if (clock_gettime(CLOCK_MONOTONIC, &deadline) != 0) {
		pthread_cond_wait(&runtime->wake, &runtime->mutex);
		return;
	}
#endif
	deadline.tv_sec += (time_t)SPARK_KV_LEDGER_POLL_SECONDS;
	(void)pthread_cond_timedwait(&runtime->wake, &runtime->mutex, &deadline);
}

static void *kvsnap_writer_main(void *context)
{
	SparkKvSnapshotStore *store = (SparkKvSnapshotStore *)context;
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	for (;;) {
		uint64_t now = kvsnap_wall_sec();
		KvSnapJob *job;
		KvSnapStoreArgs args;
		SparkStatus status;
		if (now != runtime->ledger_seconds) {
			runtime->ledger_seconds = now;
			kvsnap_honor_locked(store);
		}
		job = kvsnap_next_ready(runtime);
		if (job == 0) {
			runtime->writing = 0u;
			pthread_cond_broadcast(&runtime->idle);
			if (runtime->stopping != 0u) {
				break;
			}
			kvsnap_wait_wake(runtime);
			continue;
		}
		runtime->writing = 1u;
		pthread_mutex_unlock(&runtime->mutex);
		args = (KvSnapStoreArgs){
		    .key = &job->key,
		    .parent = &job->parent,
		    .segments = job->segments,
		    .segment_count = job->segment_count,
		    .used_seconds = job->used_seconds,
		};
		status = kvsnap_commit_file(store, &args);
		if (status != SPARK_STATUS_OK) {
			fprintf(
			    stderr,
			    "KV-SNAPSHOT write status=%" PRId32 " tokens=%" PRIu32 " bytes=%" PRIu64
			    "; the file is not stored and its cache entry is saved again\n",
			    (int32_t)status, job->key.token_count, job->file_bytes);
		}
		pthread_mutex_lock(&runtime->mutex);
		kvsnap_unlink_job(store, job);
		kvsnap_recycle_job(store, job);
	}
	pthread_mutex_unlock(&runtime->mutex);
	return 0;
}
