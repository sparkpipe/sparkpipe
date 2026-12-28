#pragma once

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
#include <limits.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define SPARK_KV_SNAPSHOT_NO_ENTRY UINT32_MAX
#define KVSNAP_SPARE_SHARE 4u
#define KVSNAP_HASH_ID_BYTES 8u
#define KVSNAP_HASH_LAY_BYTES 4u
#define KVSNAP_SLAB_ALIGN UINT64_C(64)
#define KVSNAP_SLAB_SLACK UINT64_C(65536)
#define KVSNAP_MAX_QUEUE_BYTES (UINT64_C(1) << 31)
#define KVSNAP_MAX_SLAB_BYTES (UINT64_C(1) << 28)
#define KVSNAP_MAX_PRE_SLOTS 65536u
#define KVSNAP_EXTRA_SLOTS 2048u
#define KVSNAP_MIN_JOBS 256u
#define KVSNAP_MAX_JOBS 16384u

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

typedef struct KvSnapExtent {
	uint64_t offset;
	uint64_t bytes;
} KvSnapExtent;

typedef struct KvSnapJob {
	struct KvSnapJob *next;
	uint32_t ready;
	uint32_t segment_count;
	uint64_t capacity;
	uint64_t slab_offset;
	uint64_t slab_bytes;
	uint64_t file_bytes;
	uint64_t used_seconds;
	SparkKvSnapshotKey key;
	SparkKvSnapshotKey parent;
	SparkKvSnapshotSegment segments[SPARK_KV_SNAPSHOT_MAX_SEGMENTS];
} KvSnapJob;

typedef struct SparkKvSnapshotRuntime {
	pthread_mutex_t mutex;
	pthread_mutex_t quota_mutex;
	pthread_cond_t wake;
	pthread_cond_t idle;
	pthread_t writer;
	uint32_t mutex_ready;
	uint32_t quota_ready;
	uint32_t wake_ready;
	uint32_t idle_ready;
	uint32_t stopping;
	uint32_t writing;
	int32_t lock_descriptor;
	uint64_t ledger_seconds;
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
	uint8_t *slab_base;
	uint64_t slab_capacity;
	KvSnapExtent *extents;
	uint32_t extent_count;
	uint32_t extent_capacity;
	KvSnapJob *job_pool;
	uint32_t job_capacity;
	KvSnapJob *free_jobs;
	KvSnapJob *jobs;
	KvSnapJob *spare_jobs;
	uint64_t spare_bytes;
	SparkKvSnapshotKey failed_keys[SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY];
	SparkStatus failed_key_status[SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY];
	uint32_t failed_key_count;
	uint32_t failed_keys_lost;
} SparkKvSnapshotRuntime;

typedef struct KvSnapInsertSpec {
	const SparkKvSnapshotKey *key;
	const SparkKvSnapshotKey *parent;
	uint64_t bytes;
	uint64_t recency;
	uint64_t used_seconds;
	uint32_t link_edges;
} KvSnapInsertSpec;

static uint64_t kvsnap_wall_sec(void)
{
	struct timespec now;
	if (clock_gettime(CLOCK_REALTIME, &now) != 0 || now.tv_sec < 0) {
		return 0u;
	}
	return (uint64_t)now.tv_sec;
}

static uint32_t kvsnap_store_valid(const SparkKvSnapshotStore *store)
{
	if (store == 0 || store->abi_version != SPARK_KV_SNAPSHOT_ABI_VERSION) {
		return 0u;
	}
	if (store->descriptor_bytes != SPARK_KV_SNAPSHOT_STORE_BYTES || store->directory[0] == '\0') {
		return 0u;
	}
	return (store->ledger != 0 && store->runtime != 0) ? 1u : 0u;
}

static SparkKvSnapshotRuntime *kvsnap_rt(SparkKvSnapshotStore *store)
{
	return (SparkKvSnapshotRuntime *)store->runtime;
}

#define SparkKvSnapshotRuntimeOf kvsnap_rt

static uint64_t kvsnap_align(uint64_t bytes)
{
	return (bytes + SPARK_KV_SNAPSHOT_ALIGNMENT - 1u)
		/ SPARK_KV_SNAPSHOT_ALIGNMENT * SPARK_KV_SNAPSHOT_ALIGNMENT;
}

static uint64_t kvsnap_align_slab(uint64_t bytes)
{
	uint64_t need = bytes == 0u ? KVSNAP_SLAB_ALIGN : bytes;
	if (need > UINT64_MAX - KVSNAP_SLAB_ALIGN) {
		return UINT64_MAX;
	}
	return (need + KVSNAP_SLAB_ALIGN - 1u) / KVSNAP_SLAB_ALIGN * KVSNAP_SLAB_ALIGN;
}

static void kvsnap_hdr_digest(
    const SparkKvSnapshotFileHeader *header,
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkSha256Context context;
	const size_t body_bytes = offsetof(SparkKvSnapshotFileHeader, header_sha256);
	SparkSha256Initialize(&context);
	SparkSha256Update(&context, header, body_bytes);
	SparkSha256Finalize(&context, digest);
}

static void kvsnap_buf_digest(
    const void *data,
    uint64_t bytes,
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkSha256Context context;
	const size_t span = (size_t)bytes;
	SparkSha256Initialize(&context);
	SparkSha256Update(&context, data, span);
	SparkSha256Finalize(&context, digest);
}

static uint32_t kvsnap_has_parent(const SparkKvSnapshotKey *key, const SparkKvSnapshotKey *parent)
{
	if (key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || parent == 0) {
		return 0u;
	}
	return parent->token_count != 0u ? 1u : 0u;
}

static uint32_t kvsnap_parse_count(const char *text, size_t length, uint32_t *value)
{
	uint64_t count = 0u;
	size_t cursor;
	if (length == 0u) {
		return 0u;
	}
	for (cursor = 0u; cursor < length; cursor++) {
		if (text[cursor] < '0' || text[cursor] > '9') {
			return 0u;
		}
		count = count * 10u + (uint64_t)(text[cursor] - '0');
		if (count > UINT32_MAX) {
			return 0u;
		}
	}
	*value = (uint32_t)count;
	return 1u;
}

static uint32_t kvsnap_name_suffix(const char *name, size_t length, uint32_t *kind, size_t *suffix)
{
	const size_t st_len = sizeof(SPARK_KV_SNAPSHOT_STATE_SUFFIX) - 1u;
	const size_t pg_len = sizeof(SPARK_KV_SNAPSHOT_SUFFIX) - 1u;
	if (length > st_len && strcmp(name + length - st_len, SPARK_KV_SNAPSHOT_STATE_SUFFIX) == 0) {
		*kind = SPARK_KV_SNAPSHOT_FILE_STATE;
		*suffix = st_len;
		return 1u;
	}
	if (length > pg_len && strcmp(name + length - pg_len, SPARK_KV_SNAPSHOT_SUFFIX) == 0) {
		*kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
		*suffix = pg_len;
		return 1u;
	}
	return 0u;
}

static uint32_t kvsnap_parse_parent(
    const char * tail,
    size_t tail_len,
    SparkKvSnapshotKey *key,
    SparkKvSnapshotKey *parent)
{
	const size_t hex = SPARK_SHA256_HEX_BYTES - 1u;
	if (tail_len < hex + 2u || tail[hex] != '-') {
		return 0u;
	}
	memcpy(parent->layout_sha256, key->layout_sha256, sizeof(parent->layout_sha256));
	parent->file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
	if (SparkSha256HexToDigest(tail, parent->identity_sha256) != SPARK_STATUS_OK) {
		return 0u;
	}
	if (kvsnap_parse_count(tail + hex + 1u, tail_len - hex - 1u, &parent->token_count) == 0u) {
		return 0u;
	}
	if (parent->token_count >= key->token_count) {
		return 0u;
	}
	if (parent->token_count == 0u) {
		memset(parent, 0, sizeof(*parent));
	}
	return 1u;
}

static uint32_t kvsnap_parse_name(
    const char *name,
    SparkKvSnapshotKey *key,
    SparkKvSnapshotKey *parent)
{
	const size_t hex = SPARK_SHA256_HEX_BYTES - 1u;
	const size_t length = strlen(name);
	size_t suffix = 0u;
	size_t body;
	size_t cursor;
	const char *dash;
	memset(key, 0, sizeof(*key));
	memset(parent, 0, sizeof(*parent));
	if (kvsnap_name_suffix(name, length, &key->file_kind, &suffix) == 0u) {
		return 0u;
	}
	body = length - suffix;
	if (body <= hex + hex + 2u || name[hex] != '-' || name[hex + hex + 1u] != '-') {
		return 0u;
	}
	if (SparkSha256HexToDigest(name, key->layout_sha256) != SPARK_STATUS_OK ||
	    SparkSha256HexToDigest(name + hex + 1u, key->identity_sha256) != SPARK_STATUS_OK) {
		return 0u;
	}
	cursor = hex + hex + 2u;
	dash = (const char *)memchr(name + cursor, '-', body - cursor);
	if (key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) {
		if (dash != 0 || kvsnap_parse_count(name + cursor, body - cursor, &key->token_count) == 0u) {
			return 0u;
		}
		return key->token_count != 0u ? 1u : 0u;
	}
	if (dash == 0 ||
	    kvsnap_parse_count(name + cursor, (size_t)(dash - name) - cursor, &key->token_count) == 0u ||
	    key->token_count == 0u) {
		return 0u;
	}
	cursor = (size_t)(dash - name) + 1u;
	return kvsnap_parse_parent(name + cursor, body - cursor, key, parent);
}

static uint32_t kvsnap_legacy_name(const char *name)
{
	const size_t hex = SPARK_SHA256_HEX_BYTES - 1u;
	const size_t suffix = sizeof(SPARK_KV_SNAPSHOT_SUFFIX) - 1u;
	const size_t length = strlen(name);
	const size_t prefix = hex + hex + 2u;
	if (length <= prefix + suffix || strcmp(name + length - suffix, SPARK_KV_SNAPSHOT_SUFFIX) != 0) {
		return 0u;
	}
	if (name[hex] != '-' || name[hex + hex + 1u] != '-') {
		return 0u;
	}
	return memchr(name + prefix, '-', length - suffix - prefix) == 0 ? 1u : 0u;
}

static uint32_t kvsnap_hash_key(const SparkKvSnapshotKey *key, uint32_t bucket_count)
{
	uint64_t hash = SparkFnv1a64Bytes(SparkFnv1a64Init(), key->identity_sha256, KVSNAP_HASH_ID_BYTES);
	hash = SparkFnv1a64Bytes(hash, key->layout_sha256, KVSNAP_HASH_LAY_BYTES);
	hash = SparkFnv1a64U64(SparkFnv1a64U64(hash, key->token_count), key->file_kind);
	return (uint32_t)(hash ^ (hash >> 32u)) & (bucket_count - 1u);
}

static uint32_t kvsnap_idx_find(const SparkKvSnapshotRuntime *runtime, const SparkKvSnapshotKey *key)
{
	uint32_t index;
	if (runtime->bucket_count == 0u) {
		return SPARK_KV_SNAPSHOT_NO_ENTRY;
	}
	index = runtime->buckets[kvsnap_hash_key(key, runtime->bucket_count)];
	while (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (memcmp(&runtime->entries[index].key, key, sizeof(*key)) == 0) {
			return index;
		}
		index = runtime->entries[index].hash_next;
	}
	return SPARK_KV_SNAPSHOT_NO_ENTRY;
}

#define SparkKvSnapshotIndexFind kvsnap_idx_find

static void kvsnap_lru_unlink(SparkKvSnapshotRuntime *runtime, uint32_t index)
{
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	if (entry->in_lru == 0u) {
		return;
	}
	if (entry->lru_prev != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		runtime->entries[entry->lru_prev].lru_next = entry->lru_next;
	} else {
		runtime->lru_head = entry->lru_next;
	}
	if (entry->lru_next != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		runtime->entries[entry->lru_next].lru_prev = entry->lru_prev;
	} else {
		runtime->lru_tail = entry->lru_prev;
	}
	entry->lru_prev = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->lru_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->in_lru = 0u;
}

static void kvsnap_lru_push(SparkKvSnapshotRuntime *runtime, uint32_t index, uint32_t at_head)
{
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	kvsnap_lru_unlink(runtime, index);
	if (at_head != 0u) {
		entry->lru_next = runtime->lru_head;
		if (runtime->lru_head != SPARK_KV_SNAPSHOT_NO_ENTRY) {
			runtime->entries[runtime->lru_head].lru_prev = index;
		} else {
			runtime->lru_tail = index;
		}
		runtime->lru_head = index;
	} else {
		entry->lru_prev = runtime->lru_tail;
		if (runtime->lru_tail != SPARK_KV_SNAPSHOT_NO_ENTRY) {
			runtime->entries[runtime->lru_tail].lru_next = index;
		} else {
			runtime->lru_head = index;
		}
		runtime->lru_tail = index;
	}
	entry->in_lru = 1u;
}

static uint32_t kvsnap_is_orphan(const SparkKvSnapshotIndexEntry *entry)
{
	if (entry->key.file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || entry->parent_tokens == 0u) {
		return 0u;
	}
	return entry->parent == SPARK_KV_SNAPSHOT_NO_ENTRY ? 1u : 0u;
}

static void kvsnap_entry_parent(
    const SparkKvSnapshotIndexEntry *entry,
    SparkKvSnapshotKey *parent)
{
	memset(parent, 0, sizeof(*parent));
	if (entry->parent_tokens == 0u) {
		return;
	}
	memcpy(parent->layout_sha256, entry->key.layout_sha256, sizeof(parent->layout_sha256));
	memcpy(parent->identity_sha256, entry->parent_identity, sizeof(parent->identity_sha256));
	parent->token_count = entry->parent_tokens;
	parent->file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
}

static uint32_t kvsnap_is_child(
    const SparkKvSnapshotIndexEntry *entry,
    const SparkKvSnapshotKey *key)
{
	if (entry->live == 0u || entry->parent_tokens == 0u) {
		return 0u;
	}
	if (key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || entry->parent_tokens != key->token_count) {
		return 0u;
	}
	if (memcmp(entry->parent_identity, key->identity_sha256, sizeof(entry->parent_identity)) != 0) {
		return 0u;
	}
	return memcmp(entry->key.layout_sha256, key->layout_sha256, sizeof(key->layout_sha256)) == 0
		? 1u : 0u;
}

static uint32_t kvsnap_child_bucket(const SparkKvSnapshotIndexEntry *entry, uint32_t bucket_count)
{
	SparkKvSnapshotKey parent;
	kvsnap_entry_parent(entry, &parent);
	return kvsnap_hash_key(&parent, bucket_count);
}

static void kvsnap_child_unlink(SparkKvSnapshotRuntime *runtime, uint32_t index)
{
	uint32_t *link;
	if (runtime->entries[index].parent_tokens == 0u) {
		return;
	}
	link = &runtime->child_buckets[kvsnap_child_bucket(&runtime->entries[index], runtime->bucket_count)];
	while (*link != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (*link == index) {
			*link = runtime->entries[index].child_next;
			break;
		}
		link = &runtime->entries[*link].child_next;
	}
	runtime->entries[index].child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
}

static uint32_t kvsnap_bucket_count(uint32_t capacity)
{
	uint32_t buckets = 1024u;
	while (buckets < capacity && buckets <= UINT32_MAX / 2u) {
		buckets += buckets;
	}
	return buckets;
}

static void kvsnap_rehash_live(
    SparkKvSnapshotIndexEntry *entries,
    uint32_t old_cap,
    uint32_t buckets,
    uint32_t *heads,
    uint32_t *child_heads)
{
	uint32_t idx;
	for (idx = 0u; idx < old_cap; idx++) {
		uint32_t bkt;
		if (entries[idx].live == 0u) {
			continue;
		}
		bkt = kvsnap_hash_key(&entries[idx].key, buckets);
		entries[idx].hash_next = heads[bkt];
		heads[bkt] = idx;
		entries[idx].child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
		if (entries[idx].parent_tokens != 0u) {
			bkt = kvsnap_child_bucket(&entries[idx], buckets);
			entries[idx].child_next = child_heads[bkt];
			child_heads[bkt] = idx;
		}
	}
}

static SparkStatus kvsnap_open_grow(SparkKvSnapshotRuntime *runtime, uint32_t target_cap)
{
	SparkKvSnapshotIndexEntry *grown;
	uint32_t capacity;
	uint32_t buckets;
	uint32_t *heads;
	uint32_t *child_heads;
	uint32_t idx;
	if (runtime->entry_capacity >= UINT32_MAX / 3u * 2u - 1024u) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	capacity = runtime->entry_capacity == 0u
		? 1024u : runtime->entry_capacity + runtime->entry_capacity / 2u;
	if (target_cap > capacity) {
		capacity = target_cap;
	}
	buckets = kvsnap_bucket_count(capacity);
	grown = (SparkKvSnapshotIndexEntry *)realloc(
	    runtime->entries, (size_t)capacity * sizeof(*grown));
	if (grown == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	runtime->entries = grown;
	heads = (uint32_t *)malloc((size_t)buckets * sizeof(*heads));
	child_heads = (uint32_t *)malloc((size_t)buckets * sizeof(*child_heads));
	if (heads == 0 || child_heads == 0) {
		free(heads);
		free(child_heads);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (idx = 0u; idx < buckets; idx++) {
		heads[idx] = SPARK_KV_SNAPSHOT_NO_ENTRY;
		child_heads[idx] = SPARK_KV_SNAPSHOT_NO_ENTRY;
	}
	for (idx = runtime->entry_capacity; idx < capacity; idx++) {
		memset(&grown[idx], 0, sizeof(grown[idx]));
		grown[idx].hash_next = idx + 1u < capacity ? idx + 1u : runtime->free_head;
	}
	if (runtime->entry_capacity < capacity) {
		runtime->free_head = runtime->entry_capacity;
	}
	kvsnap_rehash_live(grown, runtime->entry_capacity, buckets, heads, child_heads);
	free(runtime->buckets);
	free(runtime->child_buckets);
	runtime->buckets = heads;
	runtime->child_buckets = child_heads;
	runtime->bucket_count = buckets;
	runtime->entry_capacity = capacity;
	return SPARK_STATUS_OK;
}

static void kvsnap_link_parent(SparkKvSnapshotStore *store, uint32_t index)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	SparkKvSnapshotKey parent_key;
	uint32_t parent;
	if (entry->key.file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || entry->parent_tokens == 0u) {
		return;
	}
	if (entry->parent != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		return;
	}
	kvsnap_entry_parent(entry, &parent_key);
	parent = kvsnap_idx_find(runtime, &parent_key);
	if (parent == SPARK_KV_SNAPSHOT_NO_ENTRY) {
		return;
	}
	entry->parent = parent;
	runtime->entries[parent].children++;
	kvsnap_lru_unlink(runtime, parent);
	store->orphan_count--;
}

static void kvsnap_adopt_orphans(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	uint32_t other;
	if (key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || store->orphan_count == 0u) {
		return;
	}
	other = runtime->child_buckets[kvsnap_hash_key(key, runtime->bucket_count)];
	while (other != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (runtime->entries[other].parent == SPARK_KV_SNAPSHOT_NO_ENTRY &&
		    kvsnap_is_child(&runtime->entries[other], key) != 0u) {
			kvsnap_link_parent(store, other);
		}
		other = runtime->entries[other].child_next;
	}
}

static SparkStatus kvsnap_idx_insert(SparkKvSnapshotStore *store, const KvSnapInsertSpec *spec)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkKvSnapshotIndexEntry *entry;
	uint32_t index;
	uint32_t bucket;
	if (runtime->free_head == SPARK_KV_SNAPSHOT_NO_ENTRY ||
	    runtime->free_head >= runtime->entry_capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	index = runtime->free_head;
	entry = &runtime->entries[index];
	runtime->free_head = entry->hash_next;
	memset(entry, 0, sizeof(*entry));
	entry->key = *spec->key;
	if (kvsnap_has_parent(spec->key, spec->parent) != 0u) {
		memcpy(entry->parent_identity, spec->parent->identity_sha256, sizeof(entry->parent_identity));
		entry->parent_tokens = spec->parent->token_count;
	}
	entry->bytes = spec->bytes;
	entry->recency = spec->recency;
	entry->used_seconds = spec->used_seconds;
	entry->parent = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->lru_prev = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->lru_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
	entry->live = 1u;
	bucket = kvsnap_hash_key(spec->key, runtime->bucket_count);
	entry->hash_next = runtime->buckets[bucket];
	runtime->buckets[bucket] = index;
	if (entry->parent_tokens != 0u) {
		bucket = kvsnap_child_bucket(entry, runtime->bucket_count);
		entry->child_next = runtime->child_buckets[bucket];
		runtime->child_buckets[bucket] = index;
	}
	runtime->entry_count++;
	store->used_bytes += spec->bytes;
	store->file_count++;
	if (kvsnap_is_orphan(entry) != 0u) {
		store->orphan_count++;
	}
	if (spec->link_edges == 0u) {
		return SPARK_STATUS_OK;
	}
	kvsnap_link_parent(store, index);
	kvsnap_adopt_orphans(store, spec->key);
	if (spec->key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE || entry->children == 0u) {
		kvsnap_lru_push(runtime, index, kvsnap_is_orphan(entry));
	}
	return SPARK_STATUS_OK;
}

static void kvsnap_detach_children(SparkKvSnapshotStore *store, uint32_t index)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	uint32_t other;
	if (entry->children == 0u) {
		return;
	}
	other = runtime->child_buckets[kvsnap_hash_key(&entry->key, runtime->bucket_count)];
	while (other != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (runtime->entries[other].live != 0u && runtime->entries[other].parent == index) {
			runtime->entries[other].parent = SPARK_KV_SNAPSHOT_NO_ENTRY;
			store->orphan_count++;
			if (runtime->entries[other].children == 0u) {
				kvsnap_lru_push(runtime, other, 1u);
			}
		}
		other = runtime->entries[other].child_next;
	}
}

static void kvsnap_idx_remove(SparkKvSnapshotStore *store, uint32_t index)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	SparkKvSnapshotIndexEntry *entry = &runtime->entries[index];
	uint32_t *link;
	uint32_t parent = entry->parent;
	if (kvsnap_is_orphan(entry) != 0u) {
		store->orphan_count--;
	}
	if (parent != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		runtime->entries[parent].children--;
		if (runtime->entries[parent].children == 0u) {
			kvsnap_lru_push(runtime, parent, 1u);
		}
	}
	kvsnap_detach_children(store, index);
	kvsnap_lru_unlink(runtime, index);
	kvsnap_child_unlink(runtime, index);
	link = &runtime->buckets[kvsnap_hash_key(&entry->key, runtime->bucket_count)];
	while (*link != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (*link == index) {
			*link = entry->hash_next;
			break;
		}
		link = &runtime->entries[*link].hash_next;
	}
	store->used_bytes -= entry->bytes;
	store->file_count--;
	runtime->entry_count--;
	memset(entry, 0, sizeof(*entry));
	entry->hash_next = runtime->free_head;
	runtime->free_head = index;
}

static void kvsnap_idx_forget(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key)
{
	uint32_t index = kvsnap_idx_find(kvsnap_rt(store), key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		kvsnap_idx_remove(store, index);
	}
}

static uint32_t kvsnap_slab_take(SparkKvSnapshotRuntime *rt, uint64_t need, uint64_t *off_out)
{
	uint32_t idx;
	for (idx = 0u; idx < rt->extent_count; idx++) {
		if (rt->extents[idx].bytes < need) {
			continue;
		}
		*off_out = rt->extents[idx].offset;
		if (rt->extents[idx].bytes > need) {
			rt->extents[idx].offset += need;
			rt->extents[idx].bytes -= need;
		} else {
			size_t tail = (size_t)(rt->extent_count - idx - 1u) * sizeof(rt->extents[0]);
			if (tail != 0u) {
				memmove(&rt->extents[idx], &rt->extents[idx + 1u], tail);
			}
			rt->extent_count--;
		}
		return 1u;
	}
	return 0u;
}

static void kvsnap_slab_give(SparkKvSnapshotRuntime *rt, uint64_t off, uint64_t bytes)
{
	uint32_t pos = 0u;
	uint32_t merge_left;
	uint32_t merge_right;
	while (pos < rt->extent_count && rt->extents[pos].offset < off) {
		pos++;
	}
	merge_left = (pos > 0u && rt->extents[pos - 1u].offset + rt->extents[pos - 1u].bytes == off)
		? 1u : 0u;
	merge_right = (pos < rt->extent_count && off + bytes == rt->extents[pos].offset) ? 1u : 0u;
	if (merge_left != 0u && merge_right != 0u) {
		size_t tail = (size_t)(rt->extent_count - pos - 1u) * sizeof(rt->extents[0]);
		rt->extents[pos - 1u].bytes += bytes + rt->extents[pos].bytes;
		if (tail != 0u) {
			memmove(&rt->extents[pos], &rt->extents[pos + 1u], tail);
		}
		rt->extent_count--;
		return;
	}
	if (merge_left != 0u) {
		rt->extents[pos - 1u].bytes += bytes;
		return;
	}
	if (merge_right != 0u) {
		rt->extents[pos].offset = off;
		rt->extents[pos].bytes += bytes;
		return;
	}
	if (rt->extent_count < rt->extent_capacity) {
		size_t tail = (size_t)(rt->extent_count - pos) * sizeof(rt->extents[0]);
		if (tail != 0u) {
			memmove(&rt->extents[pos + 1u], &rt->extents[pos], tail);
		}
		rt->extents[pos].offset = off;
		rt->extents[pos].bytes = bytes;
		rt->extent_count++;
	}
}

static void kvsnap_job_return(SparkKvSnapshotRuntime *rt, KvSnapJob *job)
{
	kvsnap_slab_give(rt, job->slab_offset, job->slab_bytes);
	job->slab_offset = 0u;
	job->slab_bytes = 0u;
	job->capacity = 0u;
	job->next = rt->free_jobs;
	rt->free_jobs = job;
}

static uint32_t kvsnap_evict_spare(SparkKvSnapshotStore *store, SparkKvSnapshotRuntime *rt)
{
	KvSnapJob **link;
	KvSnapJob *victim;
	if (rt->spare_jobs == 0) {
		return 0u;
	}
	link = &rt->spare_jobs;
	while ((*link)->next != 0) {
		link = &(*link)->next;
	}
	victim = *link;
	*link = 0;
	rt->spare_bytes -= victim->capacity;
	store->spare_bytes = rt->spare_bytes;
	kvsnap_job_return(rt, victim);
	return 1u;
}

static KvSnapJob *kvsnap_take_spare(
    SparkKvSnapshotStore *store,
    SparkKvSnapshotRuntime *rt,
    uint64_t payload)
{
	KvSnapJob **link;
	KvSnapJob **best = 0;
	KvSnapJob *job;
	for (link = &rt->spare_jobs; *link != 0; link = &(*link)->next) {
		if ((*link)->capacity >= payload && (best == 0 || (*link)->capacity < (*best)->capacity)) {
			best = link;
		}
	}
	if (best == 0) {
		return 0;
	}
	job = *best;
	*best = job->next;
	rt->spare_bytes -= job->capacity;
	store->spare_bytes = rt->spare_bytes;
	return job;
}

static KvSnapJob *kvsnap_job_take(
    SparkKvSnapshotStore *store,
    SparkKvSnapshotRuntime *rt,
    uint64_t payload)
{
	KvSnapJob *job;
	uint64_t need;
	uint64_t off = 0u;
	if (payload > rt->slab_capacity) {
		return 0;
	}
	job = kvsnap_take_spare(store, rt, payload);
	if (job != 0) {
		return job;
	}
	need = kvsnap_align_slab(payload);
	if (need > rt->slab_capacity) {
		return 0;
	}
	while (rt->free_jobs == 0) {
		if (kvsnap_evict_spare(store, rt) == 0u) {
			return 0;
		}
	}
	while (kvsnap_slab_take(rt, need, &off) == 0u) {
		if (kvsnap_evict_spare(store, rt) == 0u) {
			return 0;
		}
	}
	job = rt->free_jobs;
	rt->free_jobs = job->next;
	job->capacity = payload;
	job->slab_offset = off;
	job->slab_bytes = need;
	return job;
}

static void kvsnap_recycle_job(SparkKvSnapshotStore *store, KvSnapJob *job)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(store);
	if (rt->spare_bytes > store->spare_maximum_bytes ||
	    job->capacity > store->spare_maximum_bytes - rt->spare_bytes) {
		kvsnap_job_return(rt, job);
		return;
	}
	job->next = rt->spare_jobs;
	rt->spare_jobs = job;
	rt->spare_bytes += job->capacity;
	store->spare_bytes = rt->spare_bytes;
}

static void kvsnap_close_runtime(SparkKvSnapshotRuntime *runtime)
{
	if (runtime == 0) {
		return;
	}
	if (runtime->wake_ready != 0u) {
		pthread_cond_destroy(&runtime->wake);
	}
	if (runtime->idle_ready != 0u) {
		pthread_cond_destroy(&runtime->idle);
	}
	if (runtime->mutex_ready != 0u) {
		pthread_mutex_destroy(&runtime->mutex);
	}
	if (runtime->quota_ready != 0u) {
		pthread_mutex_destroy(&runtime->quota_mutex);
	}
	if (runtime->lock_descriptor >= 0) {
		(void)close(runtime->lock_descriptor);
	}
	free(runtime->slab_base);
	free(runtime->extents);
	free(runtime->job_pool);
	free(runtime->entries);
	free(runtime->buckets);
	free(runtime->child_buckets);
	free(runtime);
}

static SparkStatus kvsnap_open_sync(SparkKvSnapshotRuntime *rt)
{
	pthread_condattr_t attr;
	if (pthread_mutex_init(&rt->mutex, 0) != 0) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	rt->mutex_ready = 1u;
	if (pthread_mutex_init(&rt->quota_mutex, 0) != 0) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	rt->quota_ready = 1u;
	if (pthread_condattr_init(&attr) != 0) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
#if !defined(__APPLE__)
	if (pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) != 0) {
		(void)pthread_condattr_destroy(&attr);
		return SPARK_STATUS_INTERNAL_ERROR;
	}
#endif
	if (pthread_cond_init(&rt->wake, &attr) != 0) {
		(void)pthread_condattr_destroy(&attr);
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	(void)pthread_condattr_destroy(&attr);
	rt->wake_ready = 1u;
	if (pthread_cond_init(&rt->idle, 0) != 0) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	rt->idle_ready = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_open_pool(SparkKvSnapshotRuntime *rt, uint64_t queue_bytes)
{
	uint64_t arena = queue_bytes + queue_bytes + queue_bytes + KVSNAP_SLAB_SLACK;
	uint64_t q_slots = queue_bytes / SPARK_KV_SNAPSHOT_ALIGNMENT;
	uint64_t wanted_jobs = q_slots + q_slots + 128u;
	uint32_t job_cap;
	uint32_t idx;
	if (queue_bytes > KVSNAP_MAX_QUEUE_BYTES) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (arena > KVSNAP_MAX_SLAB_BYTES && queue_bytes <= KVSNAP_MAX_SLAB_BYTES / 2u) {
		arena = KVSNAP_MAX_SLAB_BYTES;
	}
	job_cap = wanted_jobs < KVSNAP_MIN_JOBS
		? KVSNAP_MIN_JOBS
		: (wanted_jobs > KVSNAP_MAX_JOBS ? KVSNAP_MAX_JOBS : (uint32_t)wanted_jobs);
	rt->slab_base = (uint8_t *)malloc((size_t)arena);
	rt->job_pool = (KvSnapJob *)calloc(job_cap, sizeof(*rt->job_pool));
	rt->extent_capacity = job_cap + 4u;
	rt->extents = (KvSnapExtent *)calloc(rt->extent_capacity, sizeof(*rt->extents));
	if (rt->slab_base == 0 || rt->job_pool == 0 || rt->extents == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	rt->slab_capacity = arena;
	rt->job_capacity = job_cap;
	rt->extents[0].offset = 0u;
	rt->extents[0].bytes = arena;
	rt->extent_count = 1u;
	for (idx = 0u; idx < job_cap; idx++) {
		rt->job_pool[idx].next = rt->free_jobs;
		rt->free_jobs = &rt->job_pool[idx];
	}
	return SPARK_STATUS_OK;
}
