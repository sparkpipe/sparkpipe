#pragma once

#include "kv_snapshot_io.h"

static DIR *kvsnap_open_shard_dir(const char *directory, SparkStatus *status_out)
{
	int32_t dir_fd = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	DIR *listing;
	if (dir_fd < 0 && errno == ENOENT) {
		if (mkdir(directory, 0700) != 0 && errno != EEXIST) {
			*status_out = errno == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR;
			return 0;
		}
		dir_fd = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	}
	if (dir_fd < 0) {
		*status_out = SPARK_STATUS_IO_ERROR;
		return 0;
	}
	listing = fdopendir(dir_fd);
	if (listing == 0) {
		(void)close(dir_fd);
		*status_out = SPARK_STATUS_IO_ERROR;
		return 0;
	}
	return listing;
}

static void kvsnap_open_shard_item(
    KvSnapScanWork *work,
    uint32_t shard,
    int32_t descriptor,
    const char *name)
{
	SparkKvSnapshotStore *store = work->store;
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	const size_t tmp_len = sizeof(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX) - 1u;
	SparkKvSnapshotKey key;
	SparkKvSnapshotKey parent;
	struct stat info;
	uint32_t dup_idx;
	KvSnapInsertSpec spec;
	if (strncmp(name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, tmp_len) == 0) {
		if (unlinkat(descriptor, name, 0) == 0) {
			work->removed_temporary++;
		}
		return;
	}
	if (kvsnap_parse_name(name, &key, &parent) == 0u) {
		return;
	}
	if (key.identity_sha256[0] != shard) {
		if (unlinkat(descriptor, name, 0) == 0) {
			work->removed_misplaced++;
		}
		return;
	}
	if (fstatat(descriptor, name, &info, AT_SYMLINK_NOFOLLOW) != 0 ||
	    !S_ISREG(info.st_mode) || info.st_size < 0) {
		return;
	}
	pthread_mutex_lock(&runtime->mutex);
	dup_idx = kvsnap_idx_find(runtime, &key);
	if (dup_idx != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if ((uint64_t)info.st_mtime < runtime->entries[dup_idx].recency) {
			(void)unlinkat(descriptor, name, 0);
			pthread_mutex_unlock(&runtime->mutex);
			return;
		}
		kvsnap_unlink_locked(store, dup_idx);
	}
	if (runtime->free_head == SPARK_KV_SNAPSHOT_NO_ENTRY ||
	    runtime->free_head >= runtime->entry_capacity) {
		work->status = kvsnap_open_grow(runtime, 0u);
	}
	if (work->status == SPARK_STATUS_OK) {
		spec = (KvSnapInsertSpec){
		    .key = &key,
		    .parent = &parent,
		    .bytes = (uint64_t)info.st_size,
		    .recency = (uint64_t)info.st_mtime,
		    .used_seconds = (uint64_t)info.st_mtime,
		    .link_edges = 0u,
		};
		work->status = kvsnap_idx_insert(store, &spec);
	}
	pthread_mutex_unlock(&runtime->mutex);
}

static void kvsnap_scan_shard(KvSnapScanWork *work, uint32_t shard)
{
	char directory[SPARK_KV_SNAPSHOT_PATH_BYTES];
	int32_t written = snprintf(
	    directory, sizeof(directory), "%s/%02" PRIx32, work->store->directory, shard);
	DIR *listing;
	int32_t descriptor;
	if (written < 0 || (size_t)written >= sizeof(directory)) {
		work->status = SPARK_STATUS_CAPACITY_EXCEEDED;
		return;
	}
	listing = kvsnap_open_shard_dir(directory, &work->status);
	if (listing == 0) {
		return;
	}
	descriptor = dirfd(listing);
	while (work->status == SPARK_STATUS_OK) {
		struct dirent *item = readdir(listing);
		if (item == 0) {
			break;
		}
		kvsnap_open_shard_item(work, shard, descriptor, item->d_name);
	}
	(void)closedir(listing);
}

static void *kvsnap_scan_worker(void *context)
{
	KvSnapScanWork *work = (KvSnapScanWork *)context;
	uint32_t shard;
	for (shard = work->first;
	     work->status == SPARK_STATUS_OK && shard < SPARK_KV_SNAPSHOT_SHARD_COUNT;
	     shard += SPARK_KV_SNAPSHOT_SCAN_THREADS) {
		kvsnap_scan_shard(work, shard);
	}
	return 0;
}

static void kvsnap_sift_down(SparkKvSnapshotIndexEntry **arr, uint32_t start, uint32_t end)
{
	uint32_t root = start;
	for (;;) {
		uint32_t child = root + root + 1u;
		uint32_t swap_idx = root;
		SparkKvSnapshotIndexEntry *tmp;
		if (child > end) {
			break;
		}
		if (arr[swap_idx]->recency < arr[child]->recency) {
			swap_idx = child;
		}
		if (child + 1u <= end && arr[swap_idx]->recency < arr[child + 1u]->recency) {
			swap_idx = child + 1u;
		}
		if (swap_idx == root) {
			break;
		}
		tmp = arr[root];
		arr[root] = arr[swap_idx];
		arr[swap_idx] = tmp;
		root = swap_idx;
	}
}

static void kvsnap_sort_entries(SparkKvSnapshotIndexEntry **order, uint32_t count)
{
	uint32_t idx;
	uint32_t end;
	if (count < 2u) {
		return;
	}
	idx = count / 2u;
	while (idx > 0u) {
		idx--;
		kvsnap_sift_down(order, idx, count - 1u);
	}
	end = count - 1u;
	while (end > 0u) {
		SparkKvSnapshotIndexEntry *tmp = order[end];
		order[end] = order[0];
		order[0] = tmp;
		end--;
		kvsnap_sift_down(order, 0u, end);
	}
}

static void kvsnap_clean_root_item(SparkKvSnapshotStore *store, const char *name)
{
	const size_t tmp_len = sizeof(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX) - 1u;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	SparkKvSnapshotKey key;
	SparkKvSnapshotKey parent;
	int32_t written = snprintf(path, sizeof(path), "%s/%s", store->directory, name);
	if (written < 0 || (size_t)written >= sizeof(path)) {
		return;
	}
	if (strncmp(name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, tmp_len) == 0) {
		if (unlink(path) == 0) {
			store->removed_temporary_count++;
		}
		return;
	}
	if (kvsnap_parse_name(name, &key, &parent) != 0u || kvsnap_legacy_name(name) != 0u) {
		if (unlink(path) == 0) {
			store->removed_legacy_count++;
		}
	}
}

static SparkStatus kvsnap_clean_root(SparkKvSnapshotStore *store)
{
	DIR *listing = opendir(store->directory);
	if (listing == 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	for (;;) {
		struct dirent *item = readdir(listing);
		if (item == 0) {
			break;
		}
		kvsnap_clean_root_item(store, item->d_name);
	}
	(void)closedir(listing);
	return SPARK_STATUS_OK;
}

static void kvsnap_apply_order(
    SparkKvSnapshotRuntime *runtime,
    SparkKvSnapshotIndexEntry **order,
    uint32_t count)
{
	uint32_t index;
	for (index = 0u; index < count; index++) {
		uint32_t slot = (uint32_t)(order[index] - runtime->entries);
		order[index]->recency = index + 1u;
		if (order[index]->key.file_kind == SPARK_KV_SNAPSHOT_FILE_STATE ||
		    order[index]->children == 0u) {
			kvsnap_lru_push(runtime, slot, 0u);
		}
	}
	for (index = 0u; index < count; index++) {
		if (kvsnap_is_orphan(order[index]) != 0u && order[index]->in_lru != 0u) {
			kvsnap_lru_push(runtime, (uint32_t)(order[index] - runtime->entries), 1u);
		}
	}
	runtime->recency = count;
}

static SparkStatus kvsnap_open_order(SparkKvSnapshotStore *store)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkKvSnapshotIndexEntry **order;
	uint32_t alloc_cnt = runtime->entry_count != 0u ? runtime->entry_count : 1u;
	uint32_t index;
	uint32_t count = 0u;
	for (index = 0u; index < runtime->entry_capacity; index++) {
		if (runtime->entries[index].live != 0u) {
			kvsnap_link_parent(store, index);
		}
	}
	order = (SparkKvSnapshotIndexEntry **)malloc((size_t)alloc_cnt * sizeof(*order));
	if (order == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (index = 0u; index < runtime->entry_capacity; index++) {
		if (runtime->entries[index].live != 0u) {
			order[count] = &runtime->entries[index];
			count++;
		}
	}
	kvsnap_sort_entries(order, count);
	kvsnap_apply_order(runtime, order, count);
	free(order);
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_open_scan(SparkKvSnapshotStore *store)
{
	KvSnapScanWork work[SPARK_KV_SNAPSHOT_SCAN_THREADS];
	pthread_t threads[SPARK_KV_SNAPSHOT_SCAN_THREADS];
	uint32_t started[SPARK_KV_SNAPSHOT_SCAN_THREADS];
	SparkStatus status = kvsnap_clean_root(store);
	uint32_t index;
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	for (index = 0u; index < SPARK_KV_SNAPSHOT_SCAN_THREADS; index++) {
		memset(&work[index], 0, sizeof(work[index]));
		work[index].store = store;
		work[index].first = index;
		work[index].status = SPARK_STATUS_OK;
		started[index] = pthread_create(&threads[index], 0, kvsnap_scan_worker, &work[index]) == 0
			? 1u : 0u;
	}
	for (index = 0u; index < SPARK_KV_SNAPSHOT_SCAN_THREADS; index++) {
		if (started[index] != 0u) {
			(void)pthread_join(threads[index], 0);
		} else {
			(void)kvsnap_scan_worker(&work[index]);
		}
		if (status == SPARK_STATUS_OK) {
			status = work[index].status;
		}
		store->removed_temporary_count += work[index].removed_temporary;
		store->removed_legacy_count += work[index].removed_misplaced;
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	return kvsnap_open_order(store);
}

static SparkStatus kvsnap_open_reserve(SparkKvSnapshotStore *store)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	uint64_t quota_slots = store->quota_bytes / SPARK_KV_SNAPSHOT_ALIGNMENT;
	uint32_t want;
	if (quota_slots > KVSNAP_MAX_PRE_SLOTS) {
		quota_slots = KVSNAP_MAX_PRE_SLOTS;
	}
	want = (uint32_t)quota_slots + KVSNAP_EXTRA_SLOTS;
	if (runtime->entry_count + KVSNAP_EXTRA_SLOTS > want) {
		want = runtime->entry_count + KVSNAP_EXTRA_SLOTS;
	}
	if (runtime->entry_capacity >= want) {
		return SPARK_STATUS_OK;
	}
	return kvsnap_open_grow(runtime, want);
}

static void kvsnap_stat_meta(const struct stat *info, KvSnapDigestEntry *meta)
{
	meta->device = (uint64_t)info->st_dev;
	meta->inode = (uint64_t)info->st_ino;
	meta->size = (uint64_t)info->st_size;
#if defined(__APPLE__)
	meta->mtime_sec = (int64_t)info->st_mtimespec.tv_sec;
	meta->mtime_nsec = (int64_t)info->st_mtimespec.tv_nsec;
	meta->ctime_sec = (int64_t)info->st_ctimespec.tv_sec;
	meta->ctime_nsec = (int64_t)info->st_ctimespec.tv_nsec;
#else
	meta->mtime_sec = (int64_t)info->st_mtim.tv_sec;
	meta->mtime_nsec = (int64_t)info->st_mtim.tv_nsec;
	meta->ctime_sec = (int64_t)info->st_ctim.tv_sec;
	meta->ctime_nsec = (int64_t)info->st_ctim.tv_nsec;
#endif
}

static uint32_t kvsnap_meta_same(const KvSnapDigestEntry *left, const KvSnapDigestEntry *right)
{
	if (left->device != right->device || left->inode != right->inode || left->size != right->size) {
		return 0u;
	}
	if (left->mtime_sec != right->mtime_sec || left->mtime_nsec != right->mtime_nsec) {
		return 0u;
	}
	return (left->ctime_sec == right->ctime_sec && left->ctime_nsec == right->ctime_nsec)
		? 1u : 0u;
}

static uint32_t kvsnap_digest_lookup(
    const char *path,
    const KvSnapDigestEntry *meta,
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	KvSnapDigestPack snap;
	uint32_t idx;
	uint32_t wd;
	for (idx = 0u; idx < KVSNAP_DIGEST_SLOTS; idx++) {
		const KvSnapDigestSlot *slot = &g_kvsnap_digest_slots[idx];
		uint32_t s1 = __atomic_load_n(&slot->seq, __ATOMIC_ACQUIRE);
		if (s1 == 0u || (s1 & 1u) != 0u) {
			continue;
		}
		for (wd = 0u; wd < KVSNAP_DIGEST_WORDS; wd++) {
			snap.words[wd] = __atomic_load_n(&slot->words[wd], __ATOMIC_RELAXED);
		}
		__atomic_thread_fence(__ATOMIC_ACQUIRE);
		if (__atomic_load_n(&slot->seq, __ATOMIC_RELAXED) != s1) {
			continue;
		}
		snap.entry.path[SPARK_KV_SNAPSHOT_PATH_BYTES - 1u] = '\0';
		if (strcmp(snap.entry.path, path) == 0 && kvsnap_meta_same(&snap.entry, meta) != 0u) {
			memcpy(digest, snap.entry.digest, SPARK_SHA256_DIGEST_BYTES);
			return 1u;
		}
	}
	return 0u;
}

static void kvsnap_digest_store(
    const KvSnapDigestEntry *meta,
    const char *path,
    size_t length,
    const uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	KvSnapDigestPack pack;
	KvSnapDigestSlot *slot;
	uint32_t seq0;
	uint32_t wd;
	if (__atomic_exchange_n(&g_kvsnap_digest_busy, 1u, __ATOMIC_ACQUIRE) != 0u) {
		return;
	}
	memset(&pack, 0, sizeof(pack));
	pack.entry = *meta;
	memcpy(pack.entry.digest, digest, SPARK_SHA256_DIGEST_BYTES);
	memcpy(pack.entry.path, path, length + 1u);
	slot = &g_kvsnap_digest_slots[g_kvsnap_digest_next % KVSNAP_DIGEST_SLOTS];
	g_kvsnap_digest_next++;
	seq0 = __atomic_load_n(&slot->seq, __ATOMIC_RELAXED);
	__atomic_store_n(&slot->seq, seq0 + 1u, __ATOMIC_RELAXED);
	__atomic_thread_fence(__ATOMIC_RELEASE);
	for (wd = 0u; wd < KVSNAP_DIGEST_WORDS; wd++) {
		__atomic_store_n(&slot->words[wd], pack.words[wd], __ATOMIC_RELAXED);
	}
	__atomic_store_n(&slot->seq, seq0 + 2u, __ATOMIC_RELEASE);
	__atomic_store_n(&g_kvsnap_digest_busy, 0u, __ATOMIC_RELEASE);
}

static void kvsnap_discard(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint64_t failures;
	uint32_t index;
	pthread_mutex_lock(&runtime->mutex);
	store->checksum_failure_count++;
	failures = store->checksum_failure_count;
	index = kvsnap_idx_find(runtime, key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (runtime->entries[index].pins == 0u) {
			kvsnap_unlink_locked(store, index);
			kvsnap_publish_locked(store);
		}
	} else if (key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE &&
	           SparkKvSnapshotPath(store, key, 0, path, sizeof(path)) == SPARK_STATUS_OK) {
		(void)unlink(path);
	}
	pthread_mutex_unlock(&runtime->mutex);
	fprintf(stderr, "KV-SNAPSHOT discarded corrupt file tokens=%" PRIu32 " checksum_failures=%" PRIu64 "\n",
	    key->token_count, failures);
}

#define SparkKvSnapshotDiscard kvsnap_discard

static SparkStatus kvsnap_valid_segs(const SparkKvSnapshotFileHeader *header, uint64_t file_bytes)
{
	uint64_t floor = kvsnap_align(sizeof(*header));
	uint32_t index;
	for (index = 0u; index < header->segment_count; index++) {
		const SparkKvSnapshotFileSegment *seg = &header->segments[index];
		if (seg->kind == 0u || seg->reserved0 != 0u || seg->offset < floor) {
			return SPARK_STATUS_HASH_MISMATCH;
		}
		if (seg->offset % SPARK_KV_SNAPSHOT_ALIGNMENT != 0u || seg->bytes > file_bytes) {
			return SPARK_STATUS_HASH_MISMATCH;
		}
		if (seg->offset > file_bytes - seg->bytes) {
			return SPARK_STATUS_HASH_MISMATCH;
		}
		floor = seg->offset + seg->bytes;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_valid_header(
    const SparkKvSnapshotFileHeader *header,
    const SparkKvSnapshotKey *key,
    const SparkKvSnapshotKey *parent,
    uint64_t file_bytes)
{
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	SparkKvSnapshotKey expected;
	memset(&expected, 0, sizeof(expected));
	if (kvsnap_has_parent(key, parent) != 0u) {
		expected = *parent;
	}
	if (header->magic != SPARK_KV_SNAPSHOT_MAGIC ||
	    header->format_version != SPARK_KV_SNAPSHOT_FORMAT_VERSION) {
		return SPARK_STATUS_HASH_MISMATCH;
	}
	if (header->header_bytes != sizeof(*header) || header->reserved0 != 0u) {
		return SPARK_STATUS_HASH_MISMATCH;
	}
	kvsnap_hdr_digest(header, digest);
	if (memcmp(digest, header->header_sha256, sizeof(digest)) != 0 ||
	    memcmp(&header->key, key, sizeof(*key)) != 0 ||
	    memcmp(&header->parent, &expected, sizeof(expected)) != 0) {
		return SPARK_STATUS_HASH_MISMATCH;
	}
	if (header->segment_count == 0u || header->segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS ||
	    header->file_bytes != file_bytes) {
		return SPARK_STATUS_HASH_MISMATCH;
	}
	return kvsnap_valid_segs(header, file_bytes);
}

static SparkStatus kvsnap_lookup_path(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    SparkKvSnapshotKey *parent_out,
    char path[SPARK_KV_SNAPSHOT_PATH_BYTES],
    uint32_t record_miss)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkStatus status;
	uint32_t index;
	pthread_mutex_lock(&runtime->mutex);
	index = kvsnap_idx_find(runtime, key);
	status = index == SPARK_KV_SNAPSHOT_NO_ENTRY
		? SPARK_STATUS_NOT_FOUND
		: kvsnap_entry_path(store, &runtime->entries[index], path, SPARK_KV_SNAPSHOT_PATH_BYTES);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		kvsnap_entry_parent(&runtime->entries[index], parent_out);
	} else {
		store->miss_count += record_miss;
	}
	pthread_mutex_unlock(&runtime->mutex);
	return status;
}

static SparkStatus kvsnap_open_reg(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    const char *path,
    uint32_t record_miss,
    int32_t *fd_out)
{
	int32_t fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
	if (fd >= 0) {
		*fd_out = fd;
		return SPARK_STATUS_OK;
	}
	if (errno == ENOENT) {
		SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
		pthread_mutex_lock(&runtime->mutex);
		store->miss_count += record_miss;
		kvsnap_idx_forget(store, key);
		pthread_mutex_unlock(&runtime->mutex);
		return SPARK_STATUS_NOT_FOUND;
	}
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus kvsnap_open_valid(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    SparkKvSnapshotFileHeader *header,
    int32_t *descriptor_out,
    uint32_t record_miss)
{
	SparkKvSnapshotKey parent;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat info;
	SparkStatus status;
	int32_t descriptor = -1;
	memset(&parent, 0, sizeof(parent));
	*descriptor_out = -1;
	if (kvsnap_store_valid(store) == 0u || key == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvsnap_lookup_path(store, key, &parent, path, record_miss);
	if (status == SPARK_STATUS_NOT_FOUND) {
		return status;
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvsnap_open_reg(store, key, path, record_miss, &descriptor);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0) {
		(void)close(descriptor);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	status = (uint64_t)info.st_size < sizeof(*header)
		? SPARK_STATUS_HASH_MISMATCH
		: kvsnap_read_exact(descriptor, header, sizeof(*header), 0u);
	if (status == SPARK_STATUS_OK) {
		status = kvsnap_valid_header(header, key, &parent, (uint64_t)info.st_size);
	}
	if (status != SPARK_STATUS_OK) {
		(void)close(descriptor);
		if (status == SPARK_STATUS_HASH_MISMATCH) {
			kvsnap_discard(store, key);
		}
		return status;
	}
	*descriptor_out = descriptor;
	return SPARK_STATUS_OK;
}

static void kvsnap_record_read(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    uint64_t bytes,
    uint64_t start_ns)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	kvsnap_idx_touch(store, key, kvsnap_wall_sec());
	store->read_count++;
	store->read_bytes += bytes;
	store->read_ns += SparkMonotonicNs() - start_ns;
	pthread_mutex_unlock(&runtime->mutex);
}
