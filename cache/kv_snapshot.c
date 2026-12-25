#include "kv_snapshot_helpers.h"
static void snapshot_rehash_entries(SparkKvSnapshotIndexEntry *grown, uint32_t old_cap,
	uint32_t *heads, uint32_t *child_heads, uint32_t buckets) {
	uint32_t index, bucket;
	for (index = 0u; index < old_cap; index++) {
		if (grown[index].live == 0u) continue;
		bucket = SparkKvSnapshotHashKey(&grown[index].key, buckets);
		grown[index].hash_next = heads[bucket];
		heads[bucket] = index;
		grown[index].child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
		if (grown[index].parent_tokens != 0u) {
			bucket = SparkKvSnapshotChildBucket(&grown[index], buckets);
			grown[index].child_next = child_heads[bucket];
			child_heads[bucket] = index;
		}
	}
}
static SparkStatus SparkKvSnapshotIndexGrow(SparkKvSnapshotRuntime *runtime) {
	SparkKvSnapshotIndexEntry *grown;
	uint32_t capacity, buckets, *heads, *child_heads, index;
	if (runtime->entry_capacity >= UINT32_MAX / 3u * 2u - 1024u) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	capacity = runtime->entry_capacity == 0u ? 1024u : runtime->entry_capacity + runtime->entry_capacity / 2u;
	buckets = SparkKvSnapshotBucketCount(capacity);
	grown = (SparkKvSnapshotIndexEntry *)realloc(runtime->entries, (size_t)capacity * sizeof(*grown));
	if (grown == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	runtime->entries = grown;
	heads = (uint32_t *)malloc((size_t)buckets * sizeof(*heads));
	child_heads = (uint32_t *)malloc((size_t)buckets * sizeof(*child_heads));
	if (heads == 0 || child_heads == 0) {
		free(heads);
		free(child_heads);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (index = 0u; index < buckets; index++)
		heads[index] = child_heads[index] = SPARK_KV_SNAPSHOT_NO_ENTRY;
	for (index = runtime->entry_capacity; index < capacity; index++) {
		memset(&grown[index], 0, sizeof(grown[index]));
		grown[index].hash_next = index + 1u < capacity ? index + 1u : runtime->free_head;
	}
	if (runtime->entry_capacity < capacity) runtime->free_head = runtime->entry_capacity;
	snapshot_rehash_entries(grown, runtime->entry_capacity, heads, child_heads, buckets);
	free(runtime->buckets);
	free(runtime->child_buckets);
	runtime->buckets = heads;
	runtime->child_buckets = child_heads;
	runtime->bucket_count = buckets;
	runtime->entry_capacity = capacity;
	return SPARK_STATUS_OK;
}
static SparkStatus SparkKvSnapshotIndexInsert(SparkKvSnapshotStore *store, const SparkKvSnapshotInsertSpec *spec) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotIndexEntry *entry;
	uint32_t index, bucket;
	SparkStatus status;
	if (runtime->free_head == SPARK_KV_SNAPSHOT_NO_ENTRY || runtime->free_head >= runtime->entry_capacity) {
		status = SparkKvSnapshotIndexGrow(runtime);
		if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	}
	index = runtime->free_head;
	entry = &runtime->entries[index];
	runtime->free_head = entry->hash_next;
	memset(entry, 0, sizeof(*entry));
	entry->key = *spec->key;
	if (SparkKvSnapshotHasParent(spec->key, spec->parent) != 0u) {
		memcpy(entry->parent_identity, spec->parent->identity_sha256, sizeof(entry->parent_identity));
		entry->parent_tokens = spec->parent->token_count;
	}
	entry->bytes = spec->bytes;
	entry->recency = spec->recency;
	entry->used_seconds = spec->used_seconds;
	entry->parent = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->lru_prev = entry->lru_next = entry->child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->live = 1u;
	bucket = SparkKvSnapshotHashKey(spec->key, runtime->bucket_count);
	entry->hash_next = runtime->buckets[bucket];
	runtime->buckets[bucket] = index;
	if (entry->parent_tokens != 0u) {
		bucket = SparkKvSnapshotChildBucket(entry, runtime->bucket_count);
		entry->child_next = runtime->child_buckets[bucket];
		runtime->child_buckets[bucket] = index;
	}
	runtime->entry_count++;
	store->used_bytes += spec->bytes;
	store->file_count++;
	if (SparkKvSnapshotIsOrphan(entry) != 0u) store->orphan_count++;
	if (spec->link == 0u) return SPARK_STATUS_OK;
	SparkKvSnapshotLinkParent(store, index);
	snapshot_link_orphans(store, spec->key);
	if (spec->key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE || entry->children == 0u)
		SparkKvSnapshotLruPush(runtime, index, SparkKvSnapshotIsOrphan(entry));
	return SPARK_STATUS_OK;
}
SparkStatus SparkKvSnapshotPath(const SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	const SparkKvSnapshotKey *parent, char *path, uint32_t path_capacity) {
	char layout[SPARK_SHA256_HEX_BYTES], identity[SPARK_SHA256_HEX_BYTES], parent_hex[SPARK_SHA256_HEX_BYTES];
	SparkKvSnapshotKey root;
	int32_t written;
	if (store == 0 || store->directory[0] == '\0' || key == 0 || path == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (key->token_count == 0u ||
		(key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES && key->file_kind != SPARK_KV_SNAPSHOT_FILE_STATE))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkSha256DigestToHex(key->layout_sha256, layout);
	SparkSha256DigestToHex(key->identity_sha256, identity);
	if (key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) {
		written = snprintf(path, path_capacity, "%s/%02x/%s-%s-%u%s", store->directory,
			(uint32_t)key->identity_sha256[0], layout, identity, key->token_count, SPARK_KV_SNAPSHOT_STATE_SUFFIX);
	} else {
		memset(&root, 0, sizeof(root));
		if (SparkKvSnapshotHasParent(key, parent) == 0u) {
			parent = &root;
		} else if (parent->token_count >= key->token_count || parent->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES ||
			memcmp(parent->layout_sha256, key->layout_sha256, sizeof(parent->layout_sha256)) != 0) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		SparkSha256DigestToHex(parent->identity_sha256, parent_hex);
		written = snprintf(path, path_capacity, "%s/%02x/%s-%s-%u-%s-%u%s", store->directory,
			(uint32_t)key->identity_sha256[0], layout, identity, key->token_count,
			parent_hex, parent->token_count, SPARK_KV_SNAPSHOT_SUFFIX);
	}
	if (written < 0 || (uint32_t)written >= path_capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}
static SparkStatus snapshot_reserve_for_write(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *parent,
	uint32_t parented, uint64_t file_bytes, uint64_t used_seconds) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkStatus status;
	pthread_mutex_lock(&runtime->mutex);
	if (parented != 0u) {
		uint32_t parent_idx = SparkKvSnapshotIndexFind(runtime, parent);
		SparkKvSnapshotPinLocked(runtime, parent, 1);
		if (parent_idx != SPARK_KV_SNAPSHOT_NO_ENTRY) snapshot_stamp_use_locked(store, parent_idx, used_seconds);
	}
	pthread_mutex_unlock(&runtime->mutex);
	pthread_mutex_lock(&runtime->quota_mutex);
	status = SparkKvSnapshotQuota(store, file_bytes, SPARK_KV_LEDGER_WAIT_NS);
	pthread_mutex_lock(&runtime->mutex);
	if (status == SPARK_STATUS_OK) {
		store->used_bytes += file_bytes;
	} else {
		if (parented != 0u) SparkKvSnapshotPinLocked(runtime, parent, -1);
		SparkKvSnapshotPublishLocked(store);
	}
	pthread_mutex_unlock(&runtime->mutex);
	pthread_mutex_unlock(&runtime->quota_mutex);
	SPARK_RETURN(status);
}
static SparkStatus snapshot_replace_entry_locked(SparkKvSnapshotStore *store,
	const SparkKvSnapshotInsertSpec *spec, const char *path) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	uint32_t existing = SparkKvSnapshotIndexFind(runtime, spec->key), pins = 0u, inserted;
	SparkStatus status;
	if (existing != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		char old_path[SPARK_KV_SNAPSHOT_PATH_BYTES];
		pins = runtime->entries[existing].pins;
		if (SparkKvSnapshotEntryPath(store, &runtime->entries[existing], old_path, sizeof(old_path)) ==
			SPARK_STATUS_OK && strcmp(old_path, path) != 0)
			(void)unlink(old_path);
		snapshot_index_remove_at(store, existing);
	}
	status = SparkKvSnapshotIndexInsert(store, spec);
	if (status != SPARK_STATUS_OK) {
		(void)unlink(path);
		return status;
	}
	if (pins != 0u) {
		inserted = SparkKvSnapshotIndexFind(runtime, spec->key);
		if (inserted != SPARK_KV_SNAPSHOT_NO_ENTRY) runtime->entries[inserted].pins = pins;
	}
	return SPARK_STATUS_OK;
}
static void snapshot_record_write_result_locked(SparkKvSnapshotStore *store, SparkStatus status,
	uint64_t file_bytes, uint64_t start_ns) {
	if (status == SPARK_STATUS_OK) {
		store->write_count++;
		store->write_bytes += file_bytes;
		store->write_ns += SparkMonotonicNs() - start_ns;
		if (store->failed_status != SPARK_STATUS_OK) {
			fprintf(stderr, "kv snapshot store %s writes again after status %u\n",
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
		fprintf(stderr, "kv snapshot store %s write failed status=%u; writes are refused for %" PRIu64
			" ms, then one probes the store\n", store->directory, (uint32_t)status, store->failure_retry_ns / 1000000u);
	}
}
static SparkStatus SparkKvSnapshotStoreFile(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	const SparkKvSnapshotKey *parent, const SparkKvSnapshotSegment *segments,
	uint32_t segment_count, uint64_t used_seconds) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotFileHeader header;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint64_t start_ns = SparkMonotonicNs();
	uint32_t parented = SparkKvSnapshotHasParent(key, parent);
	SparkStatus status = SparkKvSnapshotPath(store, key, parent, path, sizeof(path));
	if (status == SPARK_STATUS_OK) status = SparkKvSnapshotBuildHeader(key, parent, segments, segment_count, &header);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	status = snapshot_reserve_for_write(store, parent, parented, header.file_bytes, used_seconds);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	status = SparkKvSnapshotWriteFile(store, path, &header, segments, segment_count);
	if (status == SPARK_STATUS_OK && used_seconds + SPARK_KV_SNAPSHOT_USE_STAMP_SECONDS <= SparkKvSnapshotWallSeconds())
		SparkKvSnapshotStampFile(path, used_seconds);
	pthread_mutex_lock(&runtime->mutex);
	store->used_bytes -= header.file_bytes;
	if (parented != 0u) SparkKvSnapshotPinLocked(runtime, parent, -1);
	if (status == SPARK_STATUS_OK) {
		SparkKvSnapshotInsertSpec spec = {key, parent, header.file_bytes, ++runtime->recency, used_seconds, 1u};
		status = snapshot_replace_entry_locked(store, &spec, path);
	}
	snapshot_record_write_result_locked(store, status, header.file_bytes, start_ns);
	SparkKvSnapshotPublishLocked(store);
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}
static SparkStatus SparkKvSnapshotCommitFile(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	const SparkKvSnapshotKey *parent, const SparkKvSnapshotSegment *segments,
	uint32_t segment_count, uint64_t used_seconds) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkStatus status = SparkKvSnapshotStoreFile(store, key, parent, segments, segment_count, used_seconds);
	if (status == SPARK_STATUS_OK) return SPARK_STATUS_OK;
	pthread_mutex_lock(&runtime->mutex);
	if (runtime->failed_key_count < SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY) {
		runtime->failed_keys[runtime->failed_key_count] = *key;
		runtime->failed_key_status[runtime->failed_key_count++] = status;
	} else {
		runtime->failed_keys_lost++;
	}
	pthread_mutex_unlock(&runtime->mutex);
	SPARK_RETURN(status);
}
static void SparkKvSnapshotRecycleJob(SparkKvSnapshotStore *store, SparkKvSnapshotJob *job) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	if (runtime->spare_bytes > store->spare_maximum_bytes ||
		job->capacity > store->spare_maximum_bytes - runtime->spare_bytes) {
		free(job);
		return;
	}
	job->next = runtime->spare_jobs;
	runtime->spare_jobs = job;
	runtime->spare_bytes += job->capacity;
	store->spare_bytes = runtime->spare_bytes;
}
static void *SparkKvSnapshotWriterMain(void *context) {
	SparkKvSnapshotStore *store = (SparkKvSnapshotStore *)context;
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotJob *job;
	struct timespec deadline;
	SparkStatus status;
	uint64_t now;
	pthread_mutex_lock(&runtime->mutex);
	for (;;) {
		now = SparkKvSnapshotWallSeconds();
		if (now != runtime->ledger_seconds) {
			runtime->ledger_seconds = now;
			SparkKvSnapshotHonorLocked(store);
		}
		job = snapshot_next_ready_job(runtime);
		if (job == 0) {
			runtime->writing = 0u;
			pthread_cond_broadcast(&runtime->idle);
			if (runtime->stopping != 0u) break;
			if (now == 0u) {
				pthread_cond_wait(&runtime->wake, &runtime->mutex);
				continue;
			}
			deadline.tv_sec = (time_t)(now + SPARK_KV_LEDGER_POLL_SECONDS);
			deadline.tv_nsec = 0;
			(void)pthread_cond_timedwait(&runtime->wake, &runtime->mutex, &deadline);
			continue;
		}
		runtime->writing = 1u;
		pthread_mutex_unlock(&runtime->mutex);
		status = SparkKvSnapshotCommitFile(store, &job->key, &job->parent,
			job->segments, job->segment_count, job->used_seconds);
		if (status != SPARK_STATUS_OK)
			fprintf(stderr, "KV-SNAPSHOT write status=%" PRId32 " tokens=%u bytes=%" PRIu64
				"; the file is not stored and its cache entry is saved again\n",
				(int32_t)status, job->key.token_count, job->file_bytes);
		pthread_mutex_lock(&runtime->mutex);
		SparkKvSnapshotUnlinkJob(store, job);
		SparkKvSnapshotRecycleJob(store, job);
	}
	pthread_mutex_unlock(&runtime->mutex);
	return 0;
}
static void snapshot_scan_item(SparkKvSnapshotScanWork *work, uint32_t shard, int32_t descriptor, const char *name) {
	SparkKvSnapshotStore *store = work->store;
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotKey key, parent;
	struct stat info;
	uint32_t dup_idx;
	if (strncmp(name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, strlen(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX)) == 0) {
		if (unlinkat(descriptor, name, 0) == 0) work->removed_temporary++;
		return;
	}
	if (SparkKvSnapshotParseName(name, &key, &parent) == 0u) return;
	if (key.identity_sha256[0] != shard) {
		if (unlinkat(descriptor, name, 0) == 0) work->removed_misplaced++;
		return;
	}
	if (fstatat(descriptor, name, &info, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(info.st_mode)) return;
	pthread_mutex_lock(&runtime->mutex);
	dup_idx = SparkKvSnapshotIndexFind(runtime, &key);
	if (dup_idx != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if ((uint64_t)info.st_mtime < runtime->entries[dup_idx].recency) {
			(void)unlinkat(descriptor, name, 0);
			pthread_mutex_unlock(&runtime->mutex);
			return;
		}
		snapshot_unlink_entry_locked(store, dup_idx);
	}
	{
		SparkKvSnapshotInsertSpec spec = {&key, &parent, (uint64_t)info.st_size,
			(uint64_t)info.st_mtime, (uint64_t)info.st_mtime, 0u};
		work->status = SparkKvSnapshotIndexInsert(store, &spec);
	}
	pthread_mutex_unlock(&runtime->mutex);
}
static void SparkKvSnapshotScanShard(SparkKvSnapshotScanWork *work, uint32_t shard) {
	DIR *listing = snapshot_open_shard_dir(work, shard);
	struct dirent *item;
	int32_t descriptor;
	if (listing == 0) return;
	descriptor = dirfd(listing);
	while (work->status == SPARK_STATUS_OK) {
		item = readdir(listing);
		if (item == 0) break;
		snapshot_scan_item(work, shard, descriptor, item->d_name);
	}
	(void)closedir(listing);
}
static void *SparkKvSnapshotScanShards(void *context) {
	SparkKvSnapshotScanWork *work = (SparkKvSnapshotScanWork *)context;
	uint32_t shard;
	for (shard = work->first; work->status == SPARK_STATUS_OK && shard < SPARK_KV_SNAPSHOT_SHARD_COUNT;
		shard += SPARK_KV_SNAPSHOT_SCAN_THREADS)
		SparkKvSnapshotScanShard(work, shard);
	return 0;
}
static SparkStatus snapshot_rebuild_lru(SparkKvSnapshotStore *store) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotIndexEntry **order;
	uint32_t index, count = 0u;
	size_t alloc_count = runtime->entry_count != 0u ? runtime->entry_count : 1u;
	for (index = 0u; index < runtime->entry_capacity; index++)
		if (runtime->entries[index].live != 0u) SparkKvSnapshotLinkParent(store, index);
	order = (SparkKvSnapshotIndexEntry **)malloc(alloc_count * sizeof(*order));
	if (order == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (index = 0u; index < runtime->entry_capacity; index++)
		if (runtime->entries[index].live != 0u) order[count++] = &runtime->entries[index];
	qsort(order, count, sizeof(order[0]), SparkKvSnapshotCompareRecency);
	for (index = 0u; index < count; index++) {
		uint32_t slot = (uint32_t)(order[index] - runtime->entries);
		order[index]->recency = index + 1u;
		if (order[index]->key.file_kind == SPARK_KV_SNAPSHOT_FILE_STATE || order[index]->children == 0u)
			SparkKvSnapshotLruPush(runtime, slot, 0u);
	}
	for (index = 0u; index < count; index++)
		if (SparkKvSnapshotIsOrphan(order[index]) != 0u && order[index]->in_lru != 0u)
			SparkKvSnapshotLruPush(runtime, (uint32_t)(order[index] - runtime->entries), 1u);
	free(order);
	runtime->recency = count;
	return SPARK_STATUS_OK;
}
static SparkStatus SparkKvSnapshotScan(SparkKvSnapshotStore *store) {
	SparkKvSnapshotScanWork work[SPARK_KV_SNAPSHOT_SCAN_THREADS];
	pthread_t threads[SPARK_KV_SNAPSHOT_SCAN_THREADS];
	uint32_t started[SPARK_KV_SNAPSHOT_SCAN_THREADS], index;
	SparkStatus status = snapshot_clean_root_dir(store);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	for (index = 0u; index < SPARK_KV_SNAPSHOT_SCAN_THREADS; index++) {
		memset(&work[index], 0, sizeof(work[index]));
		work[index].store = store;
		work[index].first = index;
		work[index].status = SPARK_STATUS_OK;
		started[index] = pthread_create(&threads[index], 0, SparkKvSnapshotScanShards, &work[index]) == 0 ? 1u : 0u;
	}
	for (index = 0u; index < SPARK_KV_SNAPSHOT_SCAN_THREADS; index++) {
		if (started[index] != 0u) (void)pthread_join(threads[index], 0);
		else (void)SparkKvSnapshotScanShards(&work[index]);
		if (status == SPARK_STATUS_OK) status = work[index].status;
		store->removed_temporary_count += work[index].removed_temporary;
		store->removed_legacy_count += work[index].removed_misplaced;
	}
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	return snapshot_rebuild_lru(store);
}
static void SparkKvSnapshotRuntimeFree(SparkKvSnapshotRuntime *runtime) {
	if (runtime->lock_descriptor >= 0) (void)close(runtime->lock_descriptor);
	free(runtime->entries);
	free(runtime->buckets);
	free(runtime->child_buckets);
	free(runtime);
}
static SparkStatus snapshot_open_start_services(SparkKvSnapshotStore *store, SparkKvSnapshotRuntime *runtime,
	SparkKvLedger *ledger, const char *directory) {
	SparkStatus status = SPARK_STATUS_INTERNAL_ERROR;
	if (pthread_mutex_init(&runtime->mutex, 0) == 0 && pthread_mutex_init(&runtime->quota_mutex, 0) == 0)
		status = SparkKvSnapshotScan(store);
	if (status == SPARK_STATUS_OK)
		status = SparkKvLedgerJoin(ledger, SPARK_KV_LEDGER_KIND_SNAPSHOT, directory, &store->ledger_slot);
	if (status == SPARK_STATUS_OK) {
		pthread_mutex_lock(&runtime->mutex);
		SparkKvSnapshotPublishLocked(store);
		pthread_mutex_unlock(&runtime->mutex);
		(void)SparkKvLedgerMakeRoom(ledger, store->ledger_slot, 0u, 0u, SparkKvSnapshotEvictOwn, store,
			SparkKvSnapshotOwnBytes, SparkKvSnapshotOwnOldest);
	}
	if (status == SPARK_STATUS_OK && (pthread_cond_init(&runtime->wake, 0) != 0 ||
		pthread_cond_init(&runtime->idle, 0) != 0 ||
		pthread_create(&runtime->writer, 0, SparkKvSnapshotWriterMain, store) != 0))
		status = SPARK_STATUS_INTERNAL_ERROR;
	SPARK_RETURN(status);
}
SparkStatus SparkKvSnapshotStoreOpen(SparkKvSnapshotStore *store, const char *directory,
	SparkKvLedger *ledger, uint64_t queue_maximum_bytes) {
	SparkKvSnapshotRuntime *runtime;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat info;
	SparkStatus status;
	if (store == 0 || directory == 0 || directory[0] != '/' ||
		strlen(directory) >= SPARK_KV_SNAPSHOT_PATH_BYTES / 2u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ledger == 0 || ledger->open == 0u || queue_maximum_bytes == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (stat(directory, &info) != 0 || !S_ISDIR(info.st_mode)) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	memset(store, 0, sizeof(*store));
	runtime = (SparkKvSnapshotRuntime *)calloc(1u, sizeof(*runtime));
	if (runtime == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	runtime->lock_descriptor = -1;
	runtime->free_head = runtime->lru_head = runtime->lru_tail = SPARK_KV_SNAPSHOT_NO_ENTRY;
	(void)snprintf(path, sizeof(path), "%s/%s", directory, SPARK_KV_SNAPSHOT_LOCK_NAME);
	runtime->lock_descriptor = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
	if (runtime->lock_descriptor < 0) {
		SparkKvSnapshotRuntimeFree(runtime);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (SparkKvSnapshotLockWithin(runtime->lock_descriptor, SPARK_KV_SNAPSHOT_OPEN_WAIT_NS) != 0u) {
		SparkKvSnapshotRuntimeFree(runtime);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	store->abi_version = SPARK_KV_SNAPSHOT_ABI_VERSION;
	store->descriptor_bytes = SPARK_KV_SNAPSHOT_STORE_BYTES;
	store->ledger = ledger;
	store->ledger_slot = SPARK_KV_LEDGER_NO_SLOT;
	store->quota_bytes = ledger->file->quota_bytes;
	store->queue_maximum_bytes = queue_maximum_bytes;
	store->spare_maximum_bytes = queue_maximum_bytes / SPARK_KV_SNAPSHOT_SPARE_SHARE;
	store->failure_retry_ns = SPARK_KV_SNAPSHOT_FAILURE_RETRY_NS;
	memcpy(store->directory, directory, strlen(directory) + 1u);
	store->runtime = runtime;
	status = snapshot_open_start_services(store, runtime, ledger, directory);
	if (status != SPARK_STATUS_OK) {
		SparkKvLedgerLeave(ledger, store->ledger_slot);
		SparkKvSnapshotRuntimeFree(runtime);
		memset(store, 0, sizeof(*store));
		SPARK_RETURN(status);
	}
	return SPARK_STATUS_OK;
}
void SparkKvSnapshotStoreClose(SparkKvSnapshotStore *store) {
	SparkKvSnapshotRuntime *runtime;
	SparkKvSnapshotJob *job;
	if (store == 0 || store->runtime == 0) return;
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	runtime->stopping = 1u;
	pthread_cond_broadcast(&runtime->wake);
	pthread_mutex_unlock(&runtime->mutex);
	(void)pthread_join(runtime->writer, 0);
	while (runtime->jobs != 0) {
		job = runtime->jobs;
		runtime->jobs = job->next;
		free(job);
	}
	while (runtime->spare_jobs != 0) {
		job = runtime->spare_jobs;
		runtime->spare_jobs = job->next;
		free(job);
	}
	pthread_mutex_lock(&runtime->mutex);
	SparkKvSnapshotPublishLocked(store);
	pthread_mutex_unlock(&runtime->mutex);
	SparkKvLedgerLeave(store->ledger, store->ledger_slot);
	pthread_cond_destroy(&runtime->wake);
	pthread_cond_destroy(&runtime->idle);
	pthread_mutex_destroy(&runtime->mutex);
	pthread_mutex_destroy(&runtime->quota_mutex);
	SparkKvSnapshotRuntimeFree(runtime);
	memset(store, 0, sizeof(*store));
}
SparkStatus SparkKvSnapshotStoreSample(SparkKvSnapshotStore *store, SparkKvSnapshotStore *sample) {
	SparkKvSnapshotRuntime *runtime;
	if (snapshot_store_is_valid(store) == 0u || sample == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	*sample = *store;
	pthread_mutex_unlock(&runtime->mutex);
	sample->runtime = 0;
	return SPARK_STATUS_OK;
}
SparkStatus SparkKvSnapshotPrune(SparkKvSnapshotStore *store, const uint8_t layout_sha256[SPARK_SHA256_DIGEST_BYTES]) {
	SparkKvSnapshotRuntime *runtime;
	uint32_t index, pruned = 0u;
	if (snapshot_store_is_valid(store) == 0u || layout_sha256 == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	for (index = 0u; index < runtime->entry_capacity; index++) {
		if (runtime->entries[index].live == 0u || runtime->entries[index].pins != 0u ||
			memcmp(runtime->entries[index].key.layout_sha256, layout_sha256, SPARK_SHA256_DIGEST_BYTES) == 0)
			continue;
		store->pruned_count++;
		pruned++;
		snapshot_unlink_entry_locked(store, index);
	}
	if (pruned != 0u) SparkKvSnapshotPublishLocked(store);
	pthread_mutex_unlock(&runtime->mutex);
	return SPARK_STATUS_OK;
}
SparkStatus SparkKvSnapshotCountLayout(SparkKvSnapshotStore *store,
	const uint8_t layout_sha256[SPARK_SHA256_DIGEST_BYTES], uint64_t *matching_files, uint64_t *foreign_files) {
	SparkKvSnapshotRuntime *runtime;
	uint64_t matching = 0u, foreign = 0u;
	uint32_t index;
	if (snapshot_store_is_valid(store) == 0u || layout_sha256 == 0 || matching_files == 0 || foreign_files == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	for (index = 0u; index < runtime->entry_capacity; index++) {
		if (runtime->entries[index].live == 0u) continue;
		if (memcmp(runtime->entries[index].key.layout_sha256, layout_sha256, SPARK_SHA256_DIGEST_BYTES) == 0)
			matching++;
		else
			foreign++;
	}
	pthread_mutex_unlock(&runtime->mutex);
	*matching_files = matching;
	*foreign_files = foreign;
	return SPARK_STATUS_OK;
}
static pthread_mutex_t SparkKvSnapshotBinaryDigestMutex = PTHREAD_MUTEX_INITIALIZER;
static SparkKvSnapshotBinaryDigestCacheEntry SparkKvSnapshotBinaryDigestCache[8];
static uint32_t SparkKvSnapshotBinaryDigestNextSlot;
static uint32_t snapshot_digest_cache_lookup(const char *path, const SparkKvSnapshotBinaryDigestCacheEntry *meta,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	uint32_t index, cap = (uint32_t)(sizeof(SparkKvSnapshotBinaryDigestCache) /
		sizeof(SparkKvSnapshotBinaryDigestCache[0]));
	pthread_mutex_lock(&SparkKvSnapshotBinaryDigestMutex);
	for (index = 0u; index < cap; index++) {
		const SparkKvSnapshotBinaryDigestCacheEntry *slot = &SparkKvSnapshotBinaryDigestCache[index];
		if (slot->valid != 0u && strcmp(slot->path, path) == 0 && SparkKvSnapshotMetaSame(slot, meta) != 0u) {
			memcpy(digest, slot->digest, SPARK_SHA256_DIGEST_BYTES);
			pthread_mutex_unlock(&SparkKvSnapshotBinaryDigestMutex);
			return 1u;
		}
	}
	pthread_mutex_unlock(&SparkKvSnapshotBinaryDigestMutex);
	return 0u;
}
static void snapshot_digest_cache_store(const char *path, size_t length,
	const SparkKvSnapshotBinaryDigestCacheEntry *meta, const uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	uint32_t cap = (uint32_t)(sizeof(SparkKvSnapshotBinaryDigestCache) /
		sizeof(SparkKvSnapshotBinaryDigestCache[0]));
	uint32_t index;
	pthread_mutex_lock(&SparkKvSnapshotBinaryDigestMutex);
	index = SparkKvSnapshotBinaryDigestNextSlot++ % cap;
	SparkKvSnapshotBinaryDigestCache[index] = *meta;
	SparkKvSnapshotBinaryDigestCache[index].valid = 1u;
	memcpy(SparkKvSnapshotBinaryDigestCache[index].digest, digest, SPARK_SHA256_DIGEST_BYTES);
	memcpy(SparkKvSnapshotBinaryDigestCache[index].path, path, length + 1u);
	pthread_mutex_unlock(&SparkKvSnapshotBinaryDigestMutex);
}
SparkStatus SparkKvSnapshotBinaryDigest(const void *symbol, uint8_t digest[SPARK_SHA256_DIGEST_BYTES],
	char *path, uint32_t path_capacity) {
	char hex[SPARK_SHA256_HEX_BYTES];
	Dl_info info;
	struct stat before, after;
	SparkKvSnapshotBinaryDigestCacheEntry meta, after_meta;
	size_t length;
	uint32_t have_stat;
	SparkStatus status;
	if (symbol == 0 || digest == 0 || path == 0 || path_capacity == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(&info, 0, sizeof(info));
	if (dladdr(symbol, &info) == 0 || info.dli_fname == 0 || info.dli_fname[0] == '\0')
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	length = strlen(info.dli_fname);
	if (length >= path_capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(path, info.dli_fname, length + 1u);
	have_stat = length < sizeof(meta.path) && stat(path, &before) == 0 && S_ISREG(before.st_mode) ? 1u : 0u;
	if (have_stat != 0u) {
		SparkKvSnapshotStatMeta(&before, &meta);
		if (snapshot_digest_cache_lookup(path, &meta, digest) != 0u) return SPARK_STATUS_OK;
	}
	status = SparkSha256File(path, hex);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	status = ShaShaHexDigest(hex, digest);
	if (status == SPARK_STATUS_OK && have_stat != 0u && stat(path, &after) == 0 && S_ISREG(after.st_mode)) {
		SparkKvSnapshotStatMeta(&after, &after_meta);
		if (SparkKvSnapshotMetaSame(&meta, &after_meta) != 0u)
			snapshot_digest_cache_store(path, length, &meta, digest);
	}
	SPARK_RETURN(status);
}
static void SparkKvSnapshotDiscard(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint64_t failures;
	uint32_t index;
	pthread_mutex_lock(&runtime->mutex);
	failures = ++store->checksum_failure_count;
	index = SparkKvSnapshotIndexFind(runtime, key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (runtime->entries[index].pins == 0u) {
			snapshot_unlink_entry_locked(store, index);
			SparkKvSnapshotPublishLocked(store);
		}
	} else if (key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE &&
		SparkKvSnapshotPath(store, key, 0, path, sizeof(path)) == SPARK_STATUS_OK) {
		(void)unlink(path);
	}
	pthread_mutex_unlock(&runtime->mutex);
	fprintf(stderr, "KV-SNAPSHOT discarded corrupt file tokens=%u checksum_failures=%" PRIu64 "\n",
		key->token_count, failures);
}
static SparkStatus SparkKvSnapshotOpenValidated(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	SparkKvSnapshotFileHeader *header, int32_t *descriptor_out, uint32_t record_miss) {
	SparkKvSnapshotRuntime *runtime;
	SparkKvSnapshotKey parent;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat info;
	SparkStatus status;
	uint32_t index;
	int32_t descriptor;
	memset(&parent, 0, sizeof(parent));
	*descriptor_out = -1;
	if (snapshot_store_is_valid(store) == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	index = SparkKvSnapshotIndexFind(runtime, key);
	if (index == SPARK_KV_SNAPSHOT_NO_ENTRY) {
		store->miss_count += record_miss;
		status = SPARK_STATUS_NOT_FOUND;
	} else {
		status = SparkKvSnapshotEntryPath(store, &runtime->entries[index], path, sizeof(path));
		SparkKvSnapshotEntryParent(&runtime->entries[index], &parent);
	}
	pthread_mutex_unlock(&runtime->mutex);
	if (status == SPARK_STATUS_NOT_FOUND) return status;
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	descriptor = open(path, O_RDONLY | O_CLOEXEC);
	if (descriptor < 0) {
		if (errno == ENOENT) {
			pthread_mutex_lock(&runtime->mutex);
			store->miss_count += record_miss;
			SparkKvSnapshotIndexForget(store, key);
			pthread_mutex_unlock(&runtime->mutex);
			return SPARK_STATUS_NOT_FOUND;
		}
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	status = fstat(descriptor, &info) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	if (status == SPARK_STATUS_OK && (uint64_t)info.st_size < sizeof(*header)) status = SPARK_STATUS_HASH_MISMATCH;
	if (status == SPARK_STATUS_OK) status = SparkKvSnapshotReadExact(descriptor, header, sizeof(*header), 0u);
	if (status == SPARK_STATUS_OK) status = SparkKvSnapshotValidateHeader(header, key, &parent, (uint64_t)info.st_size);
	if (status != SPARK_STATUS_OK) {
		(void)close(descriptor);
		if (status == SPARK_STATUS_HASH_MISMATCH) SparkKvSnapshotDiscard(store, key);
		return status;
	}
	*descriptor_out = descriptor;
	return SPARK_STATUS_OK;
}
SparkStatus SparkKvSnapshotStat(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	SparkKvSnapshotFileHeader *header) {
	SparkStatus status;
	int32_t descriptor;
	if (header == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkKvSnapshotOpenValidated(store, key, header, &descriptor, 1u);
	if (status == SPARK_STATUS_OK) (void)close(descriptor);
	return status;
}
SparkStatus SparkKvSnapshotParent(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	SparkKvSnapshotKey *parent_out) {
	SparkKvSnapshotRuntime *runtime;
	uint32_t index;
	if (snapshot_store_is_valid(store) == 0u || key == 0 || parent_out == 0 ||
		key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	index = SparkKvSnapshotIndexFind(runtime, key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) SparkKvSnapshotEntryParent(&runtime->entries[index], parent_out);
	pthread_mutex_unlock(&runtime->mutex);
	return index != SPARK_KV_SNAPSHOT_NO_ENTRY ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
}
uint32_t SparkKvSnapshotContains(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key) {
	SparkKvSnapshotRuntime *runtime;
	SparkKvSnapshotJob *job;
	uint32_t found;
	if (snapshot_store_is_valid(store) == 0u || key == 0) return 0u;
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	found = SparkKvSnapshotIndexFind(runtime, key) != SPARK_KV_SNAPSHOT_NO_ENTRY ? 1u : 0u;
	for (job = runtime->jobs; found == 0u && job != 0; job = job->next)
		found = memcmp(&job->key, key, sizeof(*key)) == 0 ? 1u : 0u;
	pthread_mutex_unlock(&runtime->mutex);
	return found;
}
uint32_t SparkKvSnapshotStored(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key) {
	SparkKvSnapshotRuntime *runtime;
	uint32_t found;
	if (snapshot_store_is_valid(store) == 0u || key == 0) return 0u;
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	found = SparkKvSnapshotIndexFind(runtime, key) != SPARK_KV_SNAPSHOT_NO_ENTRY ? 1u : 0u;
	pthread_mutex_unlock(&runtime->mutex);
	return found;
}
SparkStatus SparkKvSnapshotRemove(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key) {
	SparkKvSnapshotRuntime *runtime;
	SparkStatus status = SPARK_STATUS_NOT_FOUND;
	uint32_t index;
	if (snapshot_store_is_valid(store) == 0u || key == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	index = SparkKvSnapshotIndexFind(runtime, key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (runtime->entries[index].pins != 0u) {
			status = SPARK_STATUS_BUSY;
		} else {
			snapshot_unlink_entry_locked(store, index);
			SparkKvSnapshotPublishLocked(store);
			status = SPARK_STATUS_OK;
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	return status;
}
SparkStatus SparkKvSnapshotWrite(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	const SparkKvSnapshotKey *parent, const SparkKvSnapshotSegment *segments, uint32_t segment_count) {
	SparkKvSnapshotRuntime *runtime;
	uint64_t bytes[SPARK_KV_SNAPSHOT_MAX_SEGMENTS], file_bytes;
	SparkStatus status;
	uint32_t index;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	if (snapshot_store_is_valid(store) == 0u || segments == 0 ||
		segment_count == 0u || segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkKvSnapshotPath(store, key, parent, path, sizeof(path));
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	for (index = 0u; index < segment_count; index++) bytes[index] = segments[index].bytes;
	status = SparkKvSnapshotFileBytes(bytes, segment_count, &file_bytes);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	status = snapshot_check_write_locked(store, key, file_bytes, SparkKvSnapshotWallSeconds(), 0u);
	pthread_mutex_unlock(&runtime->mutex);
	if (status == SPARK_STATUS_DUPLICATE) return SPARK_STATUS_OK;
	if (status == SPARK_STATUS_PENDING) return status;
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	return SparkKvSnapshotCommitFile(store, key, parent, segments, segment_count, SparkKvSnapshotWallSeconds());
}
static SparkKvSnapshotJob *snapshot_alloc_job_locked(SparkKvSnapshotStore *store, uint64_t payload) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotJob *job = snapshot_take_spare_job(store, runtime, payload);
	if (job != 0) return job;
	job = (SparkKvSnapshotJob *)malloc(sizeof(*job) + (size_t)payload);
	if (job != 0) job->capacity = payload;
	return job;
}
static SparkStatus snapshot_validate_write_begin(const SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	const SparkKvSnapshotKey *parent, const uint32_t *kinds, const uint64_t *bytes, uint32_t segment_count,
	uint64_t *file_bytes_out, uint64_t *payload_out) {
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	SparkStatus status;
	uint32_t index;
	uint64_t payload = 0u;
	if (snapshot_store_is_valid(store) == 0u || kinds == 0 || bytes == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (segment_count == 0u || segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkKvSnapshotPath(store, key, parent, path, sizeof(path));
	if (status == SPARK_STATUS_OK) status = SparkKvSnapshotFileBytes(bytes, segment_count, file_bytes_out);
	for (index = 0u; status == SPARK_STATUS_OK && index < segment_count; index++) {
		if (kinds[index] == 0u) status = SPARK_STATUS_INVALID_ARGUMENT;
		payload += bytes[index];
	}
	*payload_out = payload;
	SPARK_RETURN(status);
}
SparkStatus SparkKvSnapshotWriteBegin(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	const SparkKvSnapshotKey *parent, const uint32_t *kinds, const uint64_t *bytes, uint32_t segment_count,
	uint64_t used_seconds, SparkKvSnapshotWriteTicket *ticket) {
	SparkKvSnapshotRuntime *runtime;
	SparkKvSnapshotJob *job = 0;
	uint64_t file_bytes = 0u, payload = 0u;
	SparkStatus status;
	if (ticket != 0) memset(ticket, 0, sizeof(*ticket));
	if (ticket == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = snapshot_validate_write_begin(store, key, parent, kinds, bytes, segment_count, &file_bytes, &payload);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	if (used_seconds == 0u || used_seconds > SparkKvSnapshotWallSeconds()) used_seconds = SparkKvSnapshotWallSeconds();
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	status = snapshot_check_write_locked(store, key, file_bytes, used_seconds, 1u);
	if (status == SPARK_STATUS_OK) {
		job = snapshot_alloc_job_locked(store, payload);
		if (job == 0) status = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if (status == SPARK_STATUS_OK) {
		job->ready = 0u;
		memset(job->segments, 0, sizeof(job->segments));
		job->key = *key;
		memset(&job->parent, 0, sizeof(job->parent));
		if (SparkKvSnapshotHasParent(key, parent) != 0u) job->parent = *parent;
		job->segment_count = segment_count;
		job->file_bytes = file_bytes;
		job->used_seconds = used_seconds;
		snapshot_enqueue_job_locked(store, job, kinds, bytes);
	}
	pthread_mutex_unlock(&runtime->mutex);
	if (status != SPARK_STATUS_OK) return status;
	ticket->key = *key;
	ticket->parent = job->parent;
	ticket->segment_count = segment_count;
	ticket->file_bytes = file_bytes;
	memcpy(ticket->segments, job->segments, sizeof(job->segments));
	ticket->job = job;
	return SPARK_STATUS_OK;
}
SparkStatus SparkKvSnapshotWriteCommit(SparkKvSnapshotStore *store, SparkKvSnapshotWriteTicket *ticket) {
	SparkKvSnapshotRuntime *runtime;
	SparkKvSnapshotJob *job;
	if (snapshot_store_is_valid(store) == 0u || ticket == 0 || ticket->job == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	runtime = SparkKvSnapshotRuntimeOf(store);
	job = (SparkKvSnapshotJob *)ticket->job;
	pthread_mutex_lock(&runtime->mutex);
	job->ready = 1u;
	pthread_cond_signal(&runtime->wake);
	pthread_mutex_unlock(&runtime->mutex);
	memset(ticket, 0, sizeof(*ticket));
	return SPARK_STATUS_OK;
}
uint32_t SparkKvTakeFailedWrites(SparkKvSnapshotStore *store, SparkKvSnapshotKey *keys,
	SparkStatus *statuses, uint32_t capacity, uint32_t *lost_out) {
	SparkKvSnapshotRuntime *runtime;
	uint32_t count = 0u;
	if (lost_out != 0) *lost_out = 0u;
	if (snapshot_store_is_valid(store) == 0u || keys == 0 || statuses == 0 || capacity == 0u) return 0u;
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	if (snapshot_failure_gate_locked(store) == SPARK_STATUS_OK) {
		count = runtime->failed_key_count < capacity ? runtime->failed_key_count : capacity;
		memcpy(keys, runtime->failed_keys, (size_t)count * sizeof(*keys));
		memcpy(statuses, runtime->failed_key_status, (size_t)count * sizeof(*statuses));
		memmove(runtime->failed_keys, runtime->failed_keys + count,
			(size_t)(runtime->failed_key_count - count) * sizeof(*keys));
		memmove(runtime->failed_key_status, runtime->failed_key_status + count,
			(size_t)(runtime->failed_key_count - count) * sizeof(*statuses));
		runtime->failed_key_count -= count;
		if (lost_out != 0 && runtime->failed_key_count == 0u) {
			*lost_out = runtime->failed_keys_lost;
			runtime->failed_keys_lost = 0u;
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	return count;
}
void SparkKvSnapshotWriteCancel(SparkKvSnapshotStore *store, SparkKvSnapshotWriteTicket *ticket) {
	SparkKvSnapshotRuntime *runtime;
	if (snapshot_store_is_valid(store) == 0u || ticket == 0 || ticket->job == 0) return;
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	SparkKvSnapshotUnlinkJob(store, (SparkKvSnapshotJob *)ticket->job);
	SparkKvSnapshotRecycleJob(store, (SparkKvSnapshotJob *)ticket->job);
	pthread_mutex_unlock(&runtime->mutex);
	memset(ticket, 0, sizeof(*ticket));
}
SparkStatus SparkKvSnapshotFlush(SparkKvSnapshotStore *store) {
	SparkKvSnapshotRuntime *runtime;
	if (snapshot_store_is_valid(store) == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	while (runtime->writing != 0u || snapshot_next_ready_job(runtime) != 0)
		pthread_cond_wait(&runtime->idle, &runtime->mutex);
	pthread_mutex_unlock(&runtime->mutex);
	return SPARK_STATUS_OK;
}
SparkStatus SparkKvSnapshotSyncDisk(SparkKvSnapshotStore *store) {
	SparkStatus status = SPARK_STATUS_OK;
	int32_t descriptor;
	if (snapshot_store_is_valid(store) == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	descriptor = open(store->directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (descriptor < 0) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
#if defined(__linux__)
	if (syncfs(descriptor) != 0) {
		fprintf(stderr, "KV-SNAPSHOT disk sync of %s failed errno=%d (%s)\n", store->directory, errno, strerror(errno));
		status = SPARK_STATUS_IO_ERROR;
	}
#else
	sync();
#endif
	(void)close(descriptor);
	SPARK_RETURN(status);
}
static SparkStatus snapshot_read_segment_fd(int32_t descriptor, const SparkKvSnapshotFileSegment *fseg,
	uint32_t kind, void *data, uint64_t capacity) {
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	SparkStatus status;
	if (fseg->kind != kind) return SPARK_STATUS_VALIDATION_FAILED;
	if (capacity < fseg->bytes || (fseg->bytes != 0u && data == 0)) return SPARK_STATUS_CAPACITY_EXCEEDED;
	status = SparkKvSnapshotReadExact(descriptor, data, fseg->bytes, fseg->offset);
	if (status != SPARK_STATUS_OK) return status;
	SparkKvSnapshotDigest(data, fseg->bytes, digest);
	return memcmp(digest, fseg->sha256, sizeof(digest)) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_HASH_MISMATCH;
}
SparkStatus SparkKvSnapshotRead(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	SparkKvSnapshotSegment *segments, uint32_t segment_count) {
	SparkKvSnapshotFileHeader header;
	uint64_t start_ns = SparkMonotonicNs(), bytes = 0u;
	SparkStatus status;
	uint32_t index;
	int32_t descriptor;
	if (segments == 0 || segment_count == 0u || segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkKvSnapshotOpenValidated(store, key, &header, &descriptor, 1u);
	if (status != SPARK_STATUS_OK) return status;
	if (header.segment_count != segment_count) status = SPARK_STATUS_VALIDATION_FAILED;
	for (index = 0u; status == SPARK_STATUS_OK && index < segment_count; index++) {
		status = snapshot_read_segment_fd(descriptor, &header.segments[index],
			segments[index].kind, segments[index].data, segments[index].bytes);
		if (status != SPARK_STATUS_OK) break;
		segments[index].bytes = header.segments[index].bytes;
		bytes += header.segments[index].bytes;
	}
	(void)close(descriptor);
	if (status == SPARK_STATUS_HASH_MISMATCH) SparkKvSnapshotDiscard(store, key);
	if (status != SPARK_STATUS_OK) return status;
	SparkKvSnapshotRecordRead(store, key, bytes, start_ns);
	return SPARK_STATUS_OK;
}
SparkStatus SparkKvSnapshotReadSegment(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	uint32_t segment_index, uint32_t kind, void *data, uint64_t capacity, uint64_t *bytes_out) {
	SparkKvSnapshotFileHeader header;
	uint64_t start_ns = SparkMonotonicNs();
	SparkStatus status;
	int32_t descriptor;
	if (bytes_out == 0 || segment_index >= SPARK_KV_SNAPSHOT_MAX_SEGMENTS) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*bytes_out = 0u;
	status = SparkKvSnapshotOpenValidated(store, key, &header, &descriptor, 1u);
	if (status != SPARK_STATUS_OK) return status;
	status = segment_index >= header.segment_count ? SPARK_STATUS_NOT_FOUND
		: snapshot_read_segment_fd(descriptor, &header.segments[segment_index], kind, data, capacity);
	(void)close(descriptor);
	if (status == SPARK_STATUS_HASH_MISMATCH) SparkKvSnapshotDiscard(store, key);
	if (status != SPARK_STATUS_OK) return status;
	*bytes_out = header.segments[segment_index].bytes;
	SparkKvSnapshotRecordRead(store, key, header.segments[segment_index].bytes, start_ns);
	return SPARK_STATUS_OK;
}
