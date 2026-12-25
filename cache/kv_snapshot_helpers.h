#ifndef SPARKPIPE_CACHE_KV_SNAPSHOT_HELPERS_H
#define SPARKPIPE_CACHE_KV_SNAPSHOT_HELPERS_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_core_util.h"
#include "sparkpipe/spark_error_site.h"
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#define SPARK_KV_SNAPSHOT_NO_ENTRY UINT32_MAX
#define SPARK_KV_SNAPSHOT_SPARE_SHARE 4u
typedef struct SparkKvSnapshotIndexEntry {
	SparkKvSnapshotKey key;
	uint8_t parent_identity[SPARK_SHA256_DIGEST_BYTES];
	uint64_t bytes;
	uint64_t recency;
	uint64_t used_seconds;
	uint32_t parent_tokens;
	uint32_t parent;
	uint32_t children;
	uint32_t hash_next;
	uint32_t child_next;
	uint32_t lru_prev;
	uint32_t lru_next;
	uint32_t pins;
	uint8_t live;
	uint8_t in_lru;
} SparkKvSnapshotIndexEntry;
typedef struct SparkKvSnapshotJob {
	struct SparkKvSnapshotJob *next;
	uint32_t ready;
	uint32_t segment_count;
	uint64_t capacity;
	uint64_t file_bytes;
	uint64_t used_seconds;
	SparkKvSnapshotKey key;
	SparkKvSnapshotKey parent;
	SparkKvSnapshotSegment segments[SPARK_KV_SNAPSHOT_MAX_SEGMENTS];
} SparkKvSnapshotJob;
typedef struct SparkKvSnapshotRuntime {
	pthread_mutex_t mutex;
	pthread_cond_t wake;
	pthread_cond_t idle;
	pthread_t writer;
	uint32_t stopping;
	uint32_t writing;
	int32_t lock_descriptor;
	uint64_t ledger_seconds;
	pthread_mutex_t quota_mutex;
	uint64_t recency;
	uint64_t sequence;
	SparkKvSnapshotIndexEntry *entries;
	uint32_t entry_count;
	uint32_t entry_capacity;
	uint32_t free_head;
	uint32_t *buckets;
	uint32_t *child_buckets;
	uint32_t bucket_count;
	uint32_t lru_head;
	uint32_t lru_tail;
	SparkKvSnapshotJob *jobs;
	SparkKvSnapshotJob *spare_jobs;
	uint64_t spare_bytes;
	SparkKvSnapshotKey failed_keys[SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY];
	SparkStatus failed_key_status[SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY];
	uint32_t failed_key_count;
	uint32_t failed_keys_lost;
} SparkKvSnapshotRuntime;
typedef struct SparkKvSnapshotScanWork {
	SparkKvSnapshotStore *store;
	uint64_t removed_temporary;
	uint64_t removed_misplaced;
	uint32_t first;
	SparkStatus status;
} SparkKvSnapshotScanWork;
typedef struct SparkKvSnapshotBinaryDigestCacheEntry {
	uint64_t device;
	uint64_t inode;
	uint64_t size;
	int64_t mtime_sec;
	int64_t mtime_nsec;
	int64_t ctime_sec;
	int64_t ctime_nsec;
	uint32_t valid;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
} SparkKvSnapshotBinaryDigestCacheEntry;
typedef struct SparkKvSnapshotInsertSpec {
	const SparkKvSnapshotKey *key;
	const SparkKvSnapshotKey *parent;
	uint64_t bytes;
	uint64_t recency;
	uint64_t used_seconds;
	uint32_t link;
} SparkKvSnapshotInsertSpec;
static uint64_t SparkKvSnapshotWallSeconds(void) {
	struct timespec now;
	if (clock_gettime(CLOCK_REALTIME, &now) != 0) return 0u;
	return (uint64_t)now.tv_sec;
}
static uint32_t snapshot_store_is_valid(const SparkKvSnapshotStore *store) {
	if (store == 0 || store->directory[0] == '\0') return 0u;
	if (store->abi_version != SPARK_KV_SNAPSHOT_ABI_VERSION ||
		store->descriptor_bytes != SPARK_KV_SNAPSHOT_STORE_BYTES) return 0u;
	return store->ledger != 0 && store->runtime != 0 ? 1u : 0u;
}
static SparkKvSnapshotRuntime *SparkKvSnapshotRuntimeOf(SparkKvSnapshotStore *store) {
	return (SparkKvSnapshotRuntime *)store->runtime;
}
static uint64_t SparkKvSnapshotAlign(uint64_t bytes) {
	uint64_t align = SPARK_KV_SNAPSHOT_ALIGNMENT;
	return (bytes + align - 1u) / align * align;
}
static void SparkKvSnapshotHeaderDigest(const SparkKvSnapshotFileHeader *header,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	SparkSha256Context context;
	SparkSha256Initialize(&context);
	SparkSha256Update(&context, header, offsetof(SparkKvSnapshotFileHeader, header_sha256));
	SparkSha256Finalize(&context, digest);
}
static void SparkKvSnapshotDigest(const void *data, uint64_t bytes, uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	SparkSha256Context context;
	SparkSha256Initialize(&context);
	SparkSha256Update(&context, data, (size_t)bytes);
	SparkSha256Finalize(&context, digest);
}
static uint32_t SparkKvSnapshotHasParent(const SparkKvSnapshotKey *key, const SparkKvSnapshotKey *parent) {
	if (key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || parent == 0) return 0u;
	return parent->token_count != 0u ? 1u : 0u;
}
static uint32_t SparkKvSnapshotParseCount(const char *text, size_t length, uint32_t *value) {
	uint64_t count = 0u;
	size_t cursor;
	if (length == 0u) return 0u;
	for (cursor = 0u; cursor < length; cursor++) {
		if (text[cursor] < '0' || text[cursor] > '9') return 0u;
		count = count * 10u + (uint64_t)(text[cursor] - '0');
		if (count > UINT32_MAX) return 0u;
	}
	*value = (uint32_t)count;
	return 1u;
}
static uint32_t snapshot_parse_suffix(const char *name, size_t length, uint32_t *kind, size_t *body_out) {
	size_t state_len = strlen(SPARK_KV_SNAPSHOT_STATE_SUFFIX);
	size_t page_len = strlen(SPARK_KV_SNAPSHOT_SUFFIX);
	if (length > state_len && strcmp(name + length - state_len, SPARK_KV_SNAPSHOT_STATE_SUFFIX) == 0) {
		*kind = SPARK_KV_SNAPSHOT_FILE_STATE;
		*body_out = length - state_len;
		return 1u;
	}
	if (length > page_len && strcmp(name + length - page_len, SPARK_KV_SNAPSHOT_SUFFIX) == 0) {
		*kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
		*body_out = length - page_len;
		return 1u;
	}
	return 0u;
}
static uint32_t snapshot_parse_parent_part(const char *part, size_t len, const SparkKvSnapshotKey *key,
	SparkKvSnapshotKey *parent) {
	const size_t hex = 2u * SPARK_SHA256_DIGEST_BYTES;
	if (len < hex + 2u || part[hex] != '-') return 0u;
	memcpy(parent->layout_sha256, key->layout_sha256, sizeof(parent->layout_sha256));
	parent->file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
	if (ShaShaHexDigest(part, parent->identity_sha256) != SPARK_STATUS_OK) return 0u;
	if (SparkKvSnapshotParseCount(part + hex + 1u, len - hex - 1u, &parent->token_count) == 0u) return 0u;
	if (parent->token_count >= key->token_count) return 0u;
	if (parent->token_count == 0u) memset(parent, 0, sizeof(*parent));
	return 1u;
}
static uint32_t SparkKvSnapshotParseName(const char *name, SparkKvSnapshotKey *key, SparkKvSnapshotKey *parent) {
	const size_t hex = 2u * SPARK_SHA256_DIGEST_BYTES;
	size_t body = 0u, cursor = 2u * hex + 2u;
	const char *dash;
	memset(key, 0, sizeof(*key));
	memset(parent, 0, sizeof(*parent));
	if (snapshot_parse_suffix(name, strlen(name), &key->file_kind, &body) == 0u) return 0u;
	if (body <= cursor || name[hex] != '-' || name[2u * hex + 1u] != '-') return 0u;
	if (ShaShaHexDigest(name, key->layout_sha256) != SPARK_STATUS_OK ||
		ShaShaHexDigest(name + hex + 1u, key->identity_sha256) != SPARK_STATUS_OK) return 0u;
	dash = memchr(name + cursor, '-', body - cursor);
	if (key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) {
		if (dash != 0 || SparkKvSnapshotParseCount(name + cursor, body - cursor, &key->token_count) == 0u) return 0u;
		return key->token_count != 0u ? 1u : 0u;
	}
	if (dash == 0 || SparkKvSnapshotParseCount(name + cursor, (size_t)(dash - name) - cursor, &key->token_count) == 0u)
		return 0u;
	if (key->token_count == 0u) return 0u;
	cursor = (size_t)(dash - name) + 1u;
	return snapshot_parse_parent_part(name + cursor, body - cursor, key, parent);
}
static uint32_t snapshot_is_legacy_name(const char *name) {
	const size_t hex = 2u * SPARK_SHA256_DIGEST_BYTES, suffix = strlen(SPARK_KV_SNAPSHOT_SUFFIX);
	size_t length = strlen(name);
	if (length <= 2u * hex + 2u + suffix) return 0u;
	if (strcmp(name + length - suffix, SPARK_KV_SNAPSHOT_SUFFIX) != 0) return 0u;
	if (name[hex] != '-' || name[2u * hex + 1u] != '-') return 0u;
	return memchr(name + 2u * hex + 2u, '-', length - suffix - 2u * hex - 2u) == 0 ? 1u : 0u;
}
static uint32_t SparkKvSnapshotHashKey(const SparkKvSnapshotKey *key, uint32_t bucket_count) {
	uint64_t hash = SparkFnvHashBytes(SparkFnvInitWide(), key->identity_sha256, 8u);
	hash = SparkFnvHashBytes(hash, key->layout_sha256, 4u);
	hash = SparkFnvHashWide(SparkFnvHashWide(hash, key->token_count), key->file_kind);
	return (uint32_t)(hash ^ (hash >> 32u)) & (bucket_count - 1u);
}
static uint32_t SparkKvSnapshotIndexFind(const SparkKvSnapshotRuntime *runtime, const SparkKvSnapshotKey *key) {
	uint32_t index;
	if (runtime->bucket_count == 0u) return SPARK_KV_SNAPSHOT_NO_ENTRY;
	index = runtime->buckets[SparkKvSnapshotHashKey(key, runtime->bucket_count)];
	while (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (memcmp(&runtime->entries[index].key, key, sizeof(*key)) == 0) return index;
		index = runtime->entries[index].hash_next;
	}
	return SPARK_KV_SNAPSHOT_NO_ENTRY;
}
static void SparkKvSnapshotLruUnlink(SparkKvSnapshotRuntime *runtime, uint32_t index) {
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	if (entry->in_lru == 0u) return;
	if (entry->lru_prev != SPARK_KV_SNAPSHOT_NO_ENTRY)
		runtime->entries[entry->lru_prev].lru_next = entry->lru_next;
	else
		runtime->lru_head = entry->lru_next;
	if (entry->lru_next != SPARK_KV_SNAPSHOT_NO_ENTRY)
		runtime->entries[entry->lru_next].lru_prev = entry->lru_prev;
	else
		runtime->lru_tail = entry->lru_prev;
	entry->lru_prev = entry->lru_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->in_lru = 0u;
}
static void SparkKvSnapshotLruPush(SparkKvSnapshotRuntime *runtime, uint32_t index, uint32_t at_head) {
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	SparkKvSnapshotLruUnlink(runtime, index);
	if (at_head != 0u) {
		entry->lru_next = runtime->lru_head;
		if (runtime->lru_head != SPARK_KV_SNAPSHOT_NO_ENTRY)
			runtime->entries[runtime->lru_head].lru_prev = index;
		else
			runtime->lru_tail = index;
		runtime->lru_head = index;
	} else {
		entry->lru_prev = runtime->lru_tail;
		if (runtime->lru_tail != SPARK_KV_SNAPSHOT_NO_ENTRY)
			runtime->entries[runtime->lru_tail].lru_next = index;
		else
			runtime->lru_head = index;
		runtime->lru_tail = index;
	}
	entry->in_lru = 1u;
}
static uint32_t SparkKvSnapshotIsOrphan(const SparkKvSnapshotIndexEntry *entry) {
	if (entry->key.file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES) return 0u;
	return entry->parent_tokens != 0u && entry->parent == SPARK_KV_SNAPSHOT_NO_ENTRY ? 1u : 0u;
}
static void SparkKvSnapshotEntryParent(const SparkKvSnapshotIndexEntry *entry, SparkKvSnapshotKey *parent) {
	memset(parent, 0, sizeof(*parent));
	if (entry->parent_tokens == 0u) return;
	memcpy(parent->layout_sha256, entry->key.layout_sha256, sizeof(parent->layout_sha256));
	memcpy(parent->identity_sha256, entry->parent_identity, sizeof(parent->identity_sha256));
	parent->token_count = entry->parent_tokens;
	parent->file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
}
static uint32_t snapshot_is_child_of(const SparkKvSnapshotIndexEntry *entry, const SparkKvSnapshotKey *key) {
	if (entry->live == 0u || entry->parent_tokens == 0u) return 0u;
	if (key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || entry->parent_tokens != key->token_count) return 0u;
	if (memcmp(entry->parent_identity, key->identity_sha256, sizeof(entry->parent_identity)) != 0) return 0u;
	return memcmp(entry->key.layout_sha256, key->layout_sha256, sizeof(key->layout_sha256)) == 0 ? 1u : 0u;
}
static uint32_t SparkKvSnapshotChildBucket(const SparkKvSnapshotIndexEntry *entry, uint32_t bucket_count) {
	SparkKvSnapshotKey parent;
	SparkKvSnapshotEntryParent(entry, &parent);
	return SparkKvSnapshotHashKey(&parent, bucket_count);
}
static void snapshot_child_chain_unlink(SparkKvSnapshotRuntime *runtime, uint32_t index) {
	uint32_t *link, bucket;
	if (runtime->entries[index].parent_tokens == 0u) return;
	bucket = SparkKvSnapshotChildBucket(&runtime->entries[index], runtime->bucket_count);
	for (link = &runtime->child_buckets[bucket]; *link != SPARK_KV_SNAPSHOT_NO_ENTRY;
		link = &runtime->entries[*link].child_next) {
		if (*link == index) {
			*link = runtime->entries[index].child_next;
			break;
		}
	}
	runtime->entries[index].child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
}
static uint32_t SparkKvSnapshotBucketCount(uint32_t capacity) {
	uint32_t buckets = 1024u;
	while (buckets < capacity && buckets <= UINT32_MAX / 2u) buckets *= 2u;
	return buckets;
}
static void SparkKvSnapshotLinkParent(SparkKvSnapshotStore *store, uint32_t index) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	SparkKvSnapshotKey parent_key;
	uint32_t parent;
	if (entry->key.file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || entry->parent_tokens == 0u ||
		entry->parent != SPARK_KV_SNAPSHOT_NO_ENTRY) return;
	SparkKvSnapshotEntryParent(entry, &parent_key);
	parent = SparkKvSnapshotIndexFind(runtime, &parent_key);
	if (parent == SPARK_KV_SNAPSHOT_NO_ENTRY) return;
	entry->parent = parent;
	runtime->entries[parent].children++;
	SparkKvSnapshotLruUnlink(runtime, parent);
	store->orphan_count--;
}
static void snapshot_link_orphans(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	uint32_t bucket, other;
	if (key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || store->orphan_count == 0u) return;
	bucket = SparkKvSnapshotHashKey(key, runtime->bucket_count);
	for (other = runtime->child_buckets[bucket]; other != SPARK_KV_SNAPSHOT_NO_ENTRY;
		other = runtime->entries[other].child_next) {
		if (runtime->entries[other].parent == SPARK_KV_SNAPSHOT_NO_ENTRY &&
			snapshot_is_child_of(&runtime->entries[other], key) != 0u)
			SparkKvSnapshotLinkParent(store, other);
	}
}
static void snapshot_orphan_children(SparkKvSnapshotStore *store, uint32_t index) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	uint32_t bucket, other;
	if (entry->children == 0u) return;
	bucket = SparkKvSnapshotHashKey(&entry->key, runtime->bucket_count);
	for (other = runtime->child_buckets[bucket]; other != SPARK_KV_SNAPSHOT_NO_ENTRY;
		other = runtime->entries[other].child_next) {
		if (runtime->entries[other].live == 0u || runtime->entries[other].parent != index) continue;
		runtime->entries[other].parent = SPARK_KV_SNAPSHOT_NO_ENTRY;
		store->orphan_count++;
		if (runtime->entries[other].children == 0u) SparkKvSnapshotLruPush(runtime, other, 1u);
	}
}
static void snapshot_index_remove_at(SparkKvSnapshotStore *store, uint32_t index) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	uint32_t *link, bucket, parent = entry->parent;
	if (SparkKvSnapshotIsOrphan(entry) != 0u) store->orphan_count--;
	if (parent != SPARK_KV_SNAPSHOT_NO_ENTRY && --runtime->entries[parent].children == 0u)
		SparkKvSnapshotLruPush(runtime, parent, 1u);
	snapshot_orphan_children(store, index);
	SparkKvSnapshotLruUnlink(runtime, index);
	snapshot_child_chain_unlink(runtime, index);
	bucket = SparkKvSnapshotHashKey(&entry->key, runtime->bucket_count);
	for (link = &runtime->buckets[bucket]; *link != SPARK_KV_SNAPSHOT_NO_ENTRY;
		link = &runtime->entries[*link].hash_next) {
		if (*link == index) {
			*link = entry->hash_next;
			break;
		}
	}
	store->used_bytes -= entry->bytes;
	store->file_count--;
	runtime->entry_count--;
	memset(entry, 0, sizeof(*entry));
	entry->hash_next = runtime->free_head;
	runtime->free_head = index;
}
static void SparkKvSnapshotIndexForget(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key) {
	uint32_t index = SparkKvSnapshotIndexFind(SparkKvSnapshotRuntimeOf(store), key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) snapshot_index_remove_at(store, index);
}
static SparkStatus SparkKvSnapshotEntryPath(const SparkKvSnapshotStore *store,
	const SparkKvSnapshotIndexEntry *entry, char *path, uint32_t path_capacity) {
	SparkKvSnapshotKey parent;
	SparkKvSnapshotEntryParent(entry, &parent);
	return SparkKvSnapshotPath(store, &entry->key, &parent, path, path_capacity);
}
static void SparkKvSnapshotStampFile(const char *path, uint64_t used_seconds) {
	struct timespec stamps[2];
	stamps[0].tv_sec = stamps[1].tv_sec = (time_t)used_seconds;
	stamps[0].tv_nsec = stamps[1].tv_nsec = 0;
	(void)utimensat(AT_FDCWD, path, stamps, 0);
}
static void snapshot_stamp_use_locked(SparkKvSnapshotStore *store, uint32_t index, uint64_t used_seconds) {
	SparkKvSnapshotIndexEntry *entry = &SparkKvSnapshotRuntimeOf(store)->entries[index];
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	if (used_seconds < entry->used_seconds + SPARK_KV_SNAPSHOT_USE_STAMP_SECONDS) return;
	entry->used_seconds = used_seconds;
	if (SparkKvSnapshotEntryPath(store, entry, path, sizeof(path)) == SPARK_STATUS_OK)
		SparkKvSnapshotStampFile(path, used_seconds);
}
static void SparkKvSnapshotIndexTouch(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	uint64_t used_seconds) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	uint32_t index = SparkKvSnapshotIndexFind(runtime, key);
	if (index == SPARK_KV_SNAPSHOT_NO_ENTRY) return;
	snapshot_stamp_use_locked(store, index, used_seconds);
	runtime->entries[index].recency = ++runtime->recency;
	if (runtime->entries[index].in_lru != 0u && SparkKvSnapshotIsOrphan(&runtime->entries[index]) == 0u)
		SparkKvSnapshotLruPush(runtime, index, 0u);
}
static int32_t SparkKvSnapshotCompareRecency(const void *left, const void *right) {
	const SparkKvSnapshotIndexEntry *a = *(const SparkKvSnapshotIndexEntry *const *)left;
	const SparkKvSnapshotIndexEntry *b = *(const SparkKvSnapshotIndexEntry *const *)right;
	if (a->recency < b->recency) return -1;
	return a->recency > b->recency ? 1 : 0;
}
static void snapshot_unlink_entry_locked(SparkKvSnapshotStore *store, uint32_t index) {
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	SparkKvSnapshotIndexEntry *entry = &SparkKvSnapshotRuntimeOf(store)->entries[index];
	if (SparkKvSnapshotEntryPath(store, entry, path, sizeof(path)) == SPARK_STATUS_OK) (void)unlink(path);
	snapshot_index_remove_at(store, index);
}
static uint64_t SparkKvSnapshotOldestLocked(SparkKvSnapshotStore *store) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	uint32_t victim = runtime->lru_head;
	while (victim != SPARK_KV_SNAPSHOT_NO_ENTRY && runtime->entries[victim].pins != 0u)
		victim = runtime->entries[victim].lru_next;
	if (victim == SPARK_KV_SNAPSHOT_NO_ENTRY) return SPARK_KV_LEDGER_NO_OLDEST;
	return runtime->entries[victim].used_seconds;
}
static uint64_t snapshot_evict_one_locked(SparkKvSnapshotStore *store, uint64_t older_than_seconds) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	uint64_t bytes;
	uint32_t victim = runtime->lru_head;
	while (victim != SPARK_KV_SNAPSHOT_NO_ENTRY && runtime->entries[victim].pins != 0u)
		victim = runtime->entries[victim].lru_next;
	if (victim == SPARK_KV_SNAPSHOT_NO_ENTRY || runtime->entries[victim].used_seconds > older_than_seconds)
		return 0u;
	bytes = runtime->entries[victim].bytes;
	store->eviction_count++;
	store->evicted_bytes += bytes;
	snapshot_unlink_entry_locked(store, victim);
	return bytes;
}
static void SparkKvSnapshotPublishLocked(SparkKvSnapshotStore *store) {
	SparkKvLedgerPublish(store->ledger, store->ledger_slot, store->used_bytes, SparkKvSnapshotOldestLocked(store));
}
static uint64_t SparkKvSnapshotOwnBytes(void *context) {
	SparkKvSnapshotStore *store = (SparkKvSnapshotStore *)context;
	uint64_t bytes;
	pthread_mutex_lock(&SparkKvSnapshotRuntimeOf(store)->mutex);
	bytes = store->used_bytes;
	pthread_mutex_unlock(&SparkKvSnapshotRuntimeOf(store)->mutex);
	return bytes;
}
static uint64_t SparkKvSnapshotOwnOldest(void *context) {
	SparkKvSnapshotStore *store = (SparkKvSnapshotStore *)context;
	uint64_t oldest;
	pthread_mutex_lock(&SparkKvSnapshotRuntimeOf(store)->mutex);
	oldest = SparkKvSnapshotOldestLocked(store);
	pthread_mutex_unlock(&SparkKvSnapshotRuntimeOf(store)->mutex);
	return oldest;
}
static uint64_t SparkKvSnapshotEvictOwn(void *context, uint64_t older_than_seconds) {
	SparkKvSnapshotStore *store = (SparkKvSnapshotStore *)context;
	uint64_t bytes;
	pthread_mutex_lock(&SparkKvSnapshotRuntimeOf(store)->mutex);
	bytes = snapshot_evict_one_locked(store, older_than_seconds);
	pthread_mutex_unlock(&SparkKvSnapshotRuntimeOf(store)->mutex);
	return bytes;
}
static SparkStatus SparkKvSnapshotQuota(SparkKvSnapshotStore *store, uint64_t incoming_bytes, uint64_t wait_ns) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvLedgerUsage usage;
	SparkStatus status = SparkKvLedgerMakeRoom(store->ledger, store->ledger_slot, incoming_bytes, wait_ns,
		SparkKvSnapshotEvictOwn, store, SparkKvSnapshotOwnBytes, SparkKvSnapshotOwnOldest);
	if (status != SPARK_STATUS_CAPACITY_EXCEEDED) SPARK_RETURN(status);
	pthread_mutex_lock(&runtime->mutex);
	store->quota_refusal_count++;
	if ((store->quota_refusal_count & (store->quota_refusal_count - 1u)) == 0u &&
		SparkKvLedgerSample(store->ledger, &usage) == SPARK_STATUS_OK) {
		fprintf(stderr, "kv snapshot store %s refused a %" PRIu64 "-byte file for the node KV quota: "
			"%" PRIu64 " of %" PRIu64 " bytes used (snapshots %" PRIu64 " in %u stores, backing %" PRIu64
			" in %u), and the store holding the oldest files freed nothing in %" PRIu64 " ms (refusal %" PRIu64 ")\n",
			store->directory, incoming_bytes, usage.used_bytes, usage.quota_bytes, usage.snapshot_bytes,
			usage.snapshot_slots, usage.backing_bytes, usage.backing_slots, wait_ns / 1000000u, store->quota_refusal_count);
	}
	pthread_mutex_unlock(&runtime->mutex);
	return SPARK_STATUS_CAPACITY_EXCEEDED;
}
static void SparkKvSnapshotHonorLocked(SparkKvSnapshotStore *store) {
	uint64_t others = SPARK_KV_LEDGER_NO_OLDEST, freed = 0u, bytes;
	uint64_t request = SparkKvLedgerTakeRequest(store->ledger, store->ledger_slot, &others);
	while (freed < request) {
		bytes = snapshot_evict_one_locked(store, others);
		if (bytes == 0u) break;
		freed += bytes;
	}
	store->quota_honored_bytes += freed;
	if (request != 0u)
		fprintf(stderr, "kv snapshot store %s freed %" PRIu64 " of the %" PRIu64
			" bytes the node KV quota asked of its oldest files\n", store->directory, freed, request);
	SparkKvSnapshotPublishLocked(store);
}
static uint64_t SparkKvSnapshotQuotaBytes(const SparkKvSnapshotStore *store) {
	return store->ledger->file->quota_bytes;
}
static SparkStatus SparkKvSnapshotTransferExact(int32_t descriptor, void *data, uint64_t bytes,
	uint64_t offset, uint32_t is_write) {
	uint8_t *cursor = (uint8_t *)data;
	while (bytes != 0u) {
		size_t chunk = (size_t)SparkMinWide(bytes, UINT64_C(1) << 30u);
		ssize_t done = is_write != 0u ? pwrite(descriptor, cursor, chunk, (off_t)offset)
			: pread(descriptor, cursor, chunk, (off_t)offset);
		if (done < 0 && errno == EINTR) continue;
		if (is_write != 0u && done < 0 && errno == ENOSPC) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if (is_write == 0u && done == 0) return SPARK_STATUS_HASH_MISMATCH;
		if (done <= 0) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		cursor += (uint64_t)done;
		offset += (uint64_t)done;
		bytes -= (uint64_t)done;
	}
	return SPARK_STATUS_OK;
}
static SparkStatus SparkKvSnapshotWriteExact(int32_t descriptor, const void *data, uint64_t bytes, uint64_t offset) {
	return SparkKvSnapshotTransferExact(descriptor, (void *)(uintptr_t)data, bytes, offset, 1u);
}
static SparkStatus SparkKvSnapshotReadExact(int32_t descriptor, void *data, uint64_t bytes, uint64_t offset) {
	return SparkKvSnapshotTransferExact(descriptor, data, bytes, offset, 0u);
}
static SparkStatus SparkKvSnapshotFileBytes(const uint64_t *bytes, uint32_t segment_count, uint64_t *file_bytes) {
	uint64_t cursor = SparkKvSnapshotAlign(sizeof(SparkKvSnapshotFileHeader));
	uint32_t index;
	for (index = 0u; index < segment_count; index++) {
		if (bytes[index] > UINT64_MAX / 2u - cursor) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		cursor = SparkKvSnapshotAlign(cursor + bytes[index]);
	}
	*file_bytes = cursor;
	return SPARK_STATUS_OK;
}
static uint32_t snapshot_segment_valid(const SparkKvSnapshotSegment *seg, uint64_t cursor) {
	if (seg->kind == 0u || seg->reserved0 != 0u) return 0u;
	if (seg->bytes != 0u && seg->data == 0) return 0u;
	return seg->bytes <= UINT64_MAX / 2u - cursor ? 1u : 0u;
}
static SparkStatus SparkKvSnapshotBuildHeader(const SparkKvSnapshotKey *key, const SparkKvSnapshotKey *parent,
	const SparkKvSnapshotSegment *segments, uint32_t segment_count, SparkKvSnapshotFileHeader *header) {
	uint64_t cursor = SparkKvSnapshotAlign(sizeof(*header));
	uint32_t index;
	memset(header, 0, sizeof(*header));
	header->magic = SPARK_KV_SNAPSHOT_MAGIC;
	header->format_version = SPARK_KV_SNAPSHOT_FORMAT_VERSION;
	header->header_bytes = sizeof(*header);
	header->key = *key;
	if (SparkKvSnapshotHasParent(key, parent) != 0u) header->parent = *parent;
	header->segment_count = segment_count;
	for (index = 0u; index < segment_count; index++) {
		if (snapshot_segment_valid(&segments[index], cursor) == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		header->segments[index].kind = segments[index].kind;
		header->segments[index].offset = cursor;
		header->segments[index].bytes = segments[index].bytes;
		SparkKvSnapshotDigest(segments[index].data, segments[index].bytes, header->segments[index].sha256);
		cursor = SparkKvSnapshotAlign(cursor + segments[index].bytes);
	}
	header->file_bytes = cursor;
	SparkKvSnapshotHeaderDigest(header, header->header_sha256);
	return SPARK_STATUS_OK;
}
static SparkStatus snapshot_write_payload_fd(int32_t descriptor, const SparkKvSnapshotFileHeader *header,
	const SparkKvSnapshotSegment *segments, uint32_t segment_count, int32_t *failure_out) {
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t index;
	for (index = 0u; status == SPARK_STATUS_OK && index < segment_count; index++)
		status = SparkKvSnapshotWriteExact(descriptor, segments[index].data,
			segments[index].bytes, header->segments[index].offset);
	if (status == SPARK_STATUS_OK)
		status = SparkKvSnapshotWriteExact(descriptor, header, sizeof(*header), 0u);
	if (status != SPARK_STATUS_OK) *failure_out = errno;
	return status;
}
static SparkStatus SparkKvSnapshotWriteFile(SparkKvSnapshotStore *store, const char *path,
	const SparkKvSnapshotFileHeader *header, const SparkKvSnapshotSegment *segments, uint32_t segment_count) {
	char temporary[SPARK_KV_SNAPSHOT_PATH_BYTES];
	const char *step = "write";
	SparkStatus status;
	int32_t descriptor, failure = 0;
	uint64_t seq = __atomic_add_fetch(&SparkKvSnapshotRuntimeOf(store)->sequence, 1u, __ATOMIC_RELAXED);
	if ((size_t)snprintf(temporary, sizeof(temporary), "%s/%02x/%s%" PRId64 "-%" PRIu64, store->directory,
		(uint32_t)header->key.identity_sha256[0], SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX,
		(int64_t)getpid(), seq) >= sizeof(temporary)) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	descriptor = open(temporary, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
	if (descriptor < 0) {
		failure = errno;
		fprintf(stderr, "KV-SNAPSHOT write %s failed at open errno=%d (%s)\n", temporary, failure, strerror(failure));
		SPARK_FAIL(failure == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR);
	}
	status = snapshot_write_payload_fd(descriptor, header, segments, segment_count, &failure);
	if (status == SPARK_STATUS_OK && ftruncate(descriptor, (off_t)header->file_bytes) != 0) {
		failure = errno;
		status = failure == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR;
		step = "truncate";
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
		fprintf(stderr, "KV-SNAPSHOT write %s failed at %s errno=%d (%s)\n", path, step, failure, strerror(failure));
		(void)unlink(temporary);
		SPARK_RETURN(status);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus snapshot_failure_gate_locked(const SparkKvSnapshotStore *store) {
	if (store->failed_status != SPARK_STATUS_OK && SparkMonotonicNs() - store->failed_at_ns < store->failure_retry_ns)
		return store->failed_status;
	return SPARK_STATUS_OK;
}
static void SparkKvSnapshotPinLocked(SparkKvSnapshotRuntime *runtime, const SparkKvSnapshotKey *key, int32_t delta) {
	uint32_t index = SparkKvSnapshotIndexFind(runtime, key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY && (delta > 0 || runtime->entries[index].pins != 0u))
		runtime->entries[index].pins += (uint32_t)delta;
}
static SparkKvSnapshotJob *snapshot_next_ready_job(SparkKvSnapshotRuntime *runtime) {
	SparkKvSnapshotJob *job;
	for (job = runtime->jobs; job != 0; job = job->next)
		if (job->ready != 0u) return job;
	return 0;
}
static void SparkKvSnapshotUnlinkJob(SparkKvSnapshotStore *store, SparkKvSnapshotJob *target) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotJob **link;
	for (link = &runtime->jobs; *link != 0; link = &(*link)->next) {
		if (*link == target) {
			*link = target->next;
			store->queued_count--;
			store->queued_bytes -= target->file_bytes;
			return;
		}
	}
}
static SparkKvSnapshotJob *snapshot_take_spare_job(SparkKvSnapshotStore *store,
	SparkKvSnapshotRuntime *runtime, uint64_t payload) {
	SparkKvSnapshotJob **link, **best = 0, *job;
	for (link = &runtime->spare_jobs; *link != 0; link = &(*link)->next)
		if ((*link)->capacity >= payload && (best == 0 || (*link)->capacity < (*best)->capacity)) best = link;
	if (best == 0) return 0;
	job = *best;
	*best = job->next;
	runtime->spare_bytes -= job->capacity;
	store->spare_bytes = runtime->spare_bytes;
	return job;
}
static uint32_t SparkKvSnapshotLockWithin(int32_t descriptor, uint64_t wait_ns) {
	const struct timespec pause = {0, 5000000L};
	uint64_t deadline = SparkMonotonicNs() + wait_ns;
	while (flock(descriptor, LOCK_EX | LOCK_NB) != 0) {
		if (errno != EWOULDBLOCK || SparkMonotonicNs() >= deadline) return 1u;
		(void)nanosleep(&pause, 0);
	}
	return 0u;
}
static void SparkKvSnapshotStatMeta(const struct stat *info, SparkKvSnapshotBinaryDigestCacheEntry *meta) {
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
static uint32_t SparkKvSnapshotMetaSame(const SparkKvSnapshotBinaryDigestCacheEntry *left,
	const SparkKvSnapshotBinaryDigestCacheEntry *right) {
	if (left->device != right->device || left->inode != right->inode || left->size != right->size) return 0u;
	if (left->mtime_sec != right->mtime_sec || left->mtime_nsec != right->mtime_nsec) return 0u;
	return left->ctime_sec == right->ctime_sec && left->ctime_nsec == right->ctime_nsec ? 1u : 0u;
}
static uint32_t snapshot_validate_file_seg(const SparkKvSnapshotFileSegment *seg, uint64_t floor, uint64_t file_bytes) {
	if (seg->kind == 0u || seg->reserved0 != 0u) return 0u;
	if (seg->offset < floor || seg->offset % SPARK_KV_SNAPSHOT_ALIGNMENT != 0u) return 0u;
	return seg->bytes <= file_bytes && seg->offset <= file_bytes - seg->bytes ? 1u : 0u;
}
static SparkStatus SparkKvSnapshotValidateHeader(const SparkKvSnapshotFileHeader *header,
	const SparkKvSnapshotKey *key, const SparkKvSnapshotKey *parent, uint64_t file_bytes) {
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	SparkKvSnapshotKey expected;
	uint64_t floor = SparkKvSnapshotAlign(sizeof(*header));
	uint32_t index;
	memset(&expected, 0, sizeof(expected));
	if (SparkKvSnapshotHasParent(key, parent) != 0u) expected = *parent;
	if (header->magic != SPARK_KV_SNAPSHOT_MAGIC || header->format_version != SPARK_KV_SNAPSHOT_FORMAT_VERSION)
		return SPARK_STATUS_HASH_MISMATCH;
	if (header->header_bytes != sizeof(*header) || header->reserved0 != 0u) return SPARK_STATUS_HASH_MISMATCH;
	SparkKvSnapshotHeaderDigest(header, digest);
	if (memcmp(digest, header->header_sha256, sizeof(digest)) != 0 || memcmp(&header->key, key, sizeof(*key)) != 0 ||
		memcmp(&header->parent, &expected, sizeof(expected)) != 0) return SPARK_STATUS_HASH_MISMATCH;
	if (header->segment_count == 0u || header->segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS ||
		header->file_bytes != file_bytes) return SPARK_STATUS_HASH_MISMATCH;
	for (index = 0u; index < header->segment_count; index++) {
		if (snapshot_validate_file_seg(&header->segments[index], floor, file_bytes) == 0u)
			return SPARK_STATUS_HASH_MISMATCH;
		floor = header->segments[index].offset + header->segments[index].bytes;
	}
	return SPARK_STATUS_OK;
}
static void SparkKvSnapshotRecordRead(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	uint64_t bytes, uint64_t start_ns) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	pthread_mutex_lock(&runtime->mutex);
	SparkKvSnapshotIndexTouch(store, key, SparkKvSnapshotWallSeconds());
	store->read_count++;
	store->read_bytes += bytes;
	store->read_ns += SparkMonotonicNs() - start_ns;
	pthread_mutex_unlock(&runtime->mutex);
}
static DIR *snapshot_open_shard_dir(SparkKvSnapshotScanWork *work, uint32_t shard) {
	char directory[SPARK_KV_SNAPSHOT_PATH_BYTES];
	int32_t dir_fd;
	DIR *listing;
	if ((size_t)snprintf(directory, sizeof(directory), "%s/%02x", work->store->directory, shard) >= sizeof(directory)) {
		work->status = SPARK_STATUS_CAPACITY_EXCEEDED;
		return 0;
	}
	dir_fd = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	if (dir_fd < 0 && errno == ENOENT) {
		if (mkdir(directory, 0700) != 0 && errno != EEXIST) {
			work->status = errno == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR;
			return 0;
		}
		dir_fd = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	}
	if (dir_fd < 0) {
		work->status = SPARK_STATUS_IO_ERROR;
		return 0;
	}
	listing = fdopendir(dir_fd);
	if (listing == 0) {
		(void)close(dir_fd);
		work->status = SPARK_STATUS_IO_ERROR;
	}
	return listing;
}
static SparkStatus snapshot_clean_root_dir(SparkKvSnapshotStore *store) {
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	SparkKvSnapshotKey key, parent;
	struct dirent *item;
	DIR *listing = opendir(store->directory);
	if (listing == 0) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for (;;) {
		item = readdir(listing);
		if (item == 0) break;
		if ((size_t)snprintf(path, sizeof(path), "%s/%s", store->directory, item->d_name) >= sizeof(path)) continue;
		if (strncmp(item->d_name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, strlen(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX)) == 0) {
			if (unlink(path) == 0) store->removed_temporary_count++;
			continue;
		}
		if ((SparkKvSnapshotParseName(item->d_name, &key, &parent) != 0u ||
			snapshot_is_legacy_name(item->d_name) != 0u) && unlink(path) == 0)
			store->removed_legacy_count++;
	}
	(void)closedir(listing);
	return SPARK_STATUS_OK;
}
static SparkStatus snapshot_check_write_locked(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key,
	uint64_t file_bytes, uint64_t used_seconds, uint32_t check_queue) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotJob *job = runtime->jobs;
	while (job != 0 && memcmp(&job->key, key, sizeof(*key)) != 0) job = job->next;
	if (snapshot_failure_gate_locked(store) != SPARK_STATUS_OK) return store->failed_status;
	if (job != 0) return SPARK_STATUS_PENDING;
	if (SparkKvSnapshotIndexFind(runtime, key) != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		store->duplicate_count++;
		SparkKvSnapshotIndexTouch(store, key, used_seconds);
		return SPARK_STATUS_DUPLICATE;
	}
	if (file_bytes > SparkKvSnapshotQuotaBytes(store)) return SPARK_STATUS_CAPACITY_EXCEEDED;
	if (check_queue != 0u && (store->queued_bytes > store->queue_maximum_bytes ||
		file_bytes > store->queue_maximum_bytes - store->queued_bytes)) {
		store->queue_full_count++;
		return SPARK_STATUS_BUSY;
	}
	return SPARK_STATUS_OK;
}
static void snapshot_enqueue_job_locked(SparkKvSnapshotStore *store, SparkKvSnapshotJob *job,
	const uint32_t *kinds, const uint64_t *bytes) {
	SparkKvSnapshotRuntime *runtime = SparkKvSnapshotRuntimeOf(store);
	SparkKvSnapshotJob **tail = &runtime->jobs;
	uint8_t *cursor = (uint8_t *)(job + 1);
	uint32_t index;
	for (index = 0u; index < job->segment_count; index++) {
		job->segments[index] = (SparkKvSnapshotSegment){
			.kind = kinds[index], .bytes = bytes[index], .data = cursor
		};
		cursor += bytes[index];
	}
	job->next = 0;
	while (*tail != 0) tail = &(*tail)->next;
	*tail = job;
	store->queued_count++;
	store->queued_bytes += job->file_bytes;
}
#endif
