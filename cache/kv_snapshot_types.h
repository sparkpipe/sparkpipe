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
#include <time.h>
#include <unistd.h>

#define SPARK_KV_SNAPSHOT_NO_ENTRY UINT32_MAX
#define KVSNAP_SPARE_SHARE 4u
#define KVSNAP_HASH_ID_BYTES 8u
#define KVSNAP_HASH_LAY_BYTES 4u
#define KVSNAP_SLAB_ALIGN 64ULL
#define KVSNAP_SLAB_SLACK 65536ULL
#define KVSNAP_MAX_QUEUE_BYTES 0x80000000ULL
#define KVSNAP_MAX_SLAB_BYTES 0x10000000ULL
#define KVSNAP_MAX_PRE_SLOTS 65536u
#define KVSNAP_EXTRA_SLOTS 2048u
#define KVSNAP_MIN_JOBS 256u
#define KVSNAP_MAX_JOBS 16384u

typedef struct SparkKvSnapshotIndexEntry {
	SparkKvSnapshotKey key;
	uint8_t parent_identity[SPARK_SHA256_DIGEST_BYTES];
	uint64_t bytes, recency, used_seconds;
	uint32_t parent_tokens, parent, children, hash_next, child_next, lru_prev, lru_next, pins;
	uint8_t live, in_lru;
} SparkKvSnapshotIndexEntry;

typedef struct KvSnapExtent {
	uint64_t offset, bytes;
} KvSnapExtent;

typedef struct KvSnapJob {
	struct KvSnapJob *next;
	uint32_t ready, segment_count;
	uint64_t capacity, slab_offset, slab_bytes, file_bytes, used_seconds;
	SparkKvSnapshotKey key, parent;
	SparkKvSnapshotSegment segments[SPARK_KV_SNAPSHOT_MAX_SEGMENTS];
} KvSnapJob;

typedef struct SparkKvSnapshotRuntime {
	pthread_mutex_t mutex, quota_mutex;
	pthread_cond_t wake, idle;
	pthread_t writer;
	uint32_t sync_mask, stopping, writing;
	int32_t lock_descriptor;
	uint64_t ledger_seconds, recency, sequence;
	SparkKvSnapshotIndexEntry *entries;
	uint32_t entry_count, entry_capacity, free_head, bucket_count, lru_head, lru_tail;
	uint32_t *buckets, *child_buckets;
	uint8_t *slab_base;
	uint64_t slab_capacity, spare_bytes;
	KvSnapExtent *extents;
	uint32_t extent_count, extent_capacity, job_capacity, failed_key_count, failed_keys_lost;
	KvSnapJob *job_pool, *free_jobs, *jobs, *spare_jobs;
	SparkKvSnapshotKey failed_keys[SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY];
	SparkStatus failed_key_status[SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY];
} SparkKvSnapshotRuntime;

typedef struct KvSnapInsertSpec {
	const SparkKvSnapshotKey *key, *parent;
	uint64_t bytes, recency, used_seconds;
	uint32_t link_edges;
} KvSnapInsertSpec;

static uint64_t kvsnap_wall_sec(void)
{
	struct timespec now;
	return (!clock_gettime(CLOCK_REALTIME, &now) && now.tv_sec >= 0) ? (uint64_t)now.tv_sec : 0u;
}

static SparkKvSnapshotRuntime *kvsnap_rt(SparkKvSnapshotStore *s)
{
	return s->runtime;
}

#define SparkKvSnapshotRuntimeOf kvsnap_rt

static SparkKvSnapshotRuntime *kvsnap_valid_rt(SparkKvSnapshotStore *s)
{
	return (s && s->abi_version == SPARK_KV_SNAPSHOT_ABI_VERSION &&
	        s->descriptor_bytes == SPARK_KV_SNAPSHOT_STORE_BYTES &&
	        s->directory[0] && s->ledger) ? s->runtime : 0;
}

static uint64_t kvsnap_align(uint64_t bytes)
{
	return (bytes + SPARK_KV_SNAPSHOT_ALIGNMENT - 1u) & ~(SPARK_KV_SNAPSHOT_ALIGNMENT - 1u);
}

static uint64_t kvsnap_align_slab(uint64_t bytes)
{
	uint64_t need = bytes ? bytes : KVSNAP_SLAB_ALIGN;
	return need > UINT64_MAX - KVSNAP_SLAB_ALIGN
		? UINT64_MAX : ((need + KVSNAP_SLAB_ALIGN - 1u) & ~(KVSNAP_SLAB_ALIGN - 1u));
}

static void kvsnap_buf_digest(const void *data, uint64_t bytes, uint8_t *digest)
{
	SparkSha256Context ctx;
	size_t span = (size_t)bytes;
	SparkSha256Initialize(&ctx);
	SparkSha256Update(&ctx, data, span);
	SparkSha256Finalize(&ctx, digest);
}

static uint32_t kvsnap_has_parent(const SparkKvSnapshotKey *k, const SparkKvSnapshotKey *p)
{
	return k->file_kind == SPARK_KV_SNAPSHOT_FILE_PAGES && p && p->token_count;
}

static uint32_t kvsnap_parse_count(const char *text, size_t len, uint32_t *val)
{
	uint64_t cnt = 0u;
	size_t i;
	if (!len)
		return 0u;
	for (i = 0u; i < len; i++) {
		if (text[i] < '0' || text[i] > '9')
			return 0u;
		cnt = cnt * 10u + (uint64_t)(text[i] - '0');
		if (cnt > UINT32_MAX)
			return 0u;
	}
	*val = (uint32_t)cnt;
	return 1u;
}

static uint32_t kvsnap_parse_parent(const char *t, size_t n, SparkKvSnapshotKey *k, SparkKvSnapshotKey *p)
{
	const size_t hex = SPARK_SHA256_HEX_BYTES - 1u;
	if (n < hex + 2u || t[hex] != '-')
		return 0u;
	memcpy(p->layout_sha256, k->layout_sha256, sizeof(p->layout_sha256));
	p->file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
	if (SparkSha256HexToDigest(t, p->identity_sha256) != SPARK_STATUS_OK ||
	    !kvsnap_parse_count(t + hex + 1u, n - hex - 1u, &p->token_count) ||
	    p->token_count >= k->token_count)
		return 0u;
	if (!p->token_count)
		memset(p, 0, sizeof(*p));
	return 1u;
}

static uint32_t kvsnap_parse_name(const char *name, SparkKvSnapshotKey *k, SparkKvSnapshotKey *p)
{
	const size_t hex = SPARK_SHA256_HEX_BYTES - 1u, len = strlen(name);
	const size_t sl = sizeof(SPARK_KV_SNAPSHOT_STATE_SUFFIX) - 1u;
	const size_t pl = sizeof(SPARK_KV_SNAPSHOT_SUFFIX) - 1u;
	size_t suf, body, cur = hex + hex + 2u;
	const char *dash;
	memset(k, 0, sizeof(*k));
	memset(p, 0, sizeof(*p));
	if (len > sl && !strcmp(name + len - sl, SPARK_KV_SNAPSHOT_STATE_SUFFIX)) {
		k->file_kind = SPARK_KV_SNAPSHOT_FILE_STATE;
		suf = sl;
	} else if (len > pl && !strcmp(name + len - pl, SPARK_KV_SNAPSHOT_SUFFIX)) {
		suf = pl;
	} else {
		return 0u;
	}
	body = len - suf;
	if (body <= cur || name[hex] != '-' || name[cur - 1u] != '-')
		return 0u;
	if (SparkSha256HexToDigest(name, k->layout_sha256) != SPARK_STATUS_OK ||
	    SparkSha256HexToDigest(name + hex + 1u, k->identity_sha256) != SPARK_STATUS_OK)
		return 0u;
	dash = memchr(name + cur, '-', body - cur);
	if (k->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE)
		return !dash && kvsnap_parse_count(name + cur, body - cur, &k->token_count) && k->token_count;
	if (!dash || !kvsnap_parse_count(name + cur, (size_t)(dash - name) - cur, &k->token_count) || !k->token_count)
		return 0u;
	cur = (size_t)(dash - name) + 1u;
	return kvsnap_parse_parent(name + cur, body - cur, k, p);
}

static uint32_t kvsnap_legacy_name(const char *name)
{
	const size_t hex = SPARK_SHA256_HEX_BYTES - 1u, suf = sizeof(SPARK_KV_SNAPSHOT_SUFFIX) - 1u;
	const size_t len = strlen(name), pfx = hex + hex + 2u;
	return len > pfx + suf && !strcmp(name + len - suf, SPARK_KV_SNAPSHOT_SUFFIX) &&
		name[hex] == '-' && name[pfx - 1u] == '-' && !memchr(name + pfx, '-', len - suf - pfx);
}

static uint32_t kvsnap_hash_key(const SparkKvSnapshotKey *k, uint32_t bkts)
{
	uint64_t h = SparkFnv1a64Bytes(SparkFnv1a64Init(), k->identity_sha256, KVSNAP_HASH_ID_BYTES);
	h = SparkFnv1a64Bytes(h, k->layout_sha256, KVSNAP_HASH_LAY_BYTES);
	h = SparkFnv1a64U64(SparkFnv1a64U64(h, k->token_count), k->file_kind);
	return (uint32_t)(h ^ (h >> 32u)) & (bkts - 1u);
}

static uint32_t kvsnap_idx_find(const SparkKvSnapshotRuntime *rt, const SparkKvSnapshotKey *k)
{
	uint32_t i;
	if (!rt->bucket_count)
		return SPARK_KV_SNAPSHOT_NO_ENTRY;
	for (i = rt->buckets[kvsnap_hash_key(k, rt->bucket_count)];
	     i != SPARK_KV_SNAPSHOT_NO_ENTRY;
	     i = rt->entries[i].hash_next) {
		if (!memcmp(&rt->entries[i].key, k, sizeof(*k)))
			return i;
	}
	return SPARK_KV_SNAPSHOT_NO_ENTRY;
}

#define SparkKvSnapshotIndexFind kvsnap_idx_find

static void kvsnap_lru_unlink(SparkKvSnapshotRuntime *rt, uint32_t idx)
{
	SparkKvSnapshotIndexEntry *e = &rt->entries[idx];
	if (!e->in_lru)
		return;
	if (e->lru_prev != SPARK_KV_SNAPSHOT_NO_ENTRY)
		rt->entries[e->lru_prev].lru_next = e->lru_next;
	else
		rt->lru_head = e->lru_next;
	if (e->lru_next != SPARK_KV_SNAPSHOT_NO_ENTRY)
		rt->entries[e->lru_next].lru_prev = e->lru_prev;
	else
		rt->lru_tail = e->lru_prev;
	e->lru_prev = e->lru_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
	e->in_lru = 0u;
}

static void kvsnap_lru_push(SparkKvSnapshotRuntime *rt, uint32_t idx, uint32_t at_head)
{
	SparkKvSnapshotIndexEntry *e = &rt->entries[idx];
	kvsnap_lru_unlink(rt, idx);
	if (at_head) {
		e->lru_next = rt->lru_head;
		*(rt->lru_head != SPARK_KV_SNAPSHOT_NO_ENTRY ? &rt->entries[rt->lru_head].lru_prev : &rt->lru_tail) = idx;
		rt->lru_head = idx;
	} else {
		e->lru_prev = rt->lru_tail;
		*(rt->lru_tail != SPARK_KV_SNAPSHOT_NO_ENTRY ? &rt->entries[rt->lru_tail].lru_next : &rt->lru_head) = idx;
		rt->lru_tail = idx;
	}
	e->in_lru = 1u;
}

static uint32_t kvsnap_is_orphan(const SparkKvSnapshotIndexEntry *e)
{
	return e->key.file_kind == SPARK_KV_SNAPSHOT_FILE_PAGES && e->parent_tokens &&
		e->parent == SPARK_KV_SNAPSHOT_NO_ENTRY;
}

static void kvsnap_entry_parent(const SparkKvSnapshotIndexEntry *e, SparkKvSnapshotKey *p)
{
	memset(p, 0, sizeof(*p));
	if (!e->parent_tokens)
		return;
	memcpy(p->layout_sha256, e->key.layout_sha256, sizeof(p->layout_sha256));
	memcpy(p->identity_sha256, e->parent_identity, sizeof(p->identity_sha256));
	p->token_count = e->parent_tokens;
}

static uint32_t kvsnap_is_child(const SparkKvSnapshotIndexEntry *e, const SparkKvSnapshotKey *k)
{
	return e->live && e->parent_tokens && k->file_kind == SPARK_KV_SNAPSHOT_FILE_PAGES &&
		e->parent_tokens == k->token_count &&
		!memcmp(e->parent_identity, k->identity_sha256, sizeof(e->parent_identity)) &&
		!memcmp(e->key.layout_sha256, k->layout_sha256, sizeof(k->layout_sha256));
}

static void kvsnap_child_unlink(SparkKvSnapshotRuntime *rt, uint32_t idx)
{
	SparkKvSnapshotIndexEntry *e = &rt->entries[idx];
	SparkKvSnapshotKey pk;
	uint32_t *lk;
	if (!e->parent_tokens)
		return;
	kvsnap_entry_parent(e, &pk);
	for (lk = &rt->child_buckets[kvsnap_hash_key(&pk, rt->bucket_count)];
	     *lk != SPARK_KV_SNAPSHOT_NO_ENTRY;
	     lk = &rt->entries[*lk].child_next) {
		if (*lk == idx) {
			*lk = e->child_next;
			break;
		}
	}
	e->child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
}

static void kvsnap_rehash_live(
    SparkKvSnapshotIndexEntry *ents,
    uint32_t old_cap,
    uint32_t bkts,
    uint32_t *heads,
    uint32_t *cheads)
{
	uint32_t i, b;
	for (i = 0u; i < old_cap; i++) {
		SparkKvSnapshotIndexEntry *e = &ents[i];
		SparkKvSnapshotKey pk;
		if (!e->live)
			continue;
		b = kvsnap_hash_key(&e->key, bkts);
		e->hash_next = heads[b];
		heads[b] = i;
		e->child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
		if (e->parent_tokens) {
			kvsnap_entry_parent(e, &pk);
			b = kvsnap_hash_key(&pk, bkts);
			e->child_next = cheads[b];
			cheads[b] = i;
		}
	}
}

static SparkStatus kvsnap_open_grow(SparkKvSnapshotRuntime *rt, uint32_t target_cap)
{
	SparkKvSnapshotIndexEntry *grown;
	uint32_t cap, bkts = 1024u, i, *heads, *cheads;
	if (rt->entry_capacity >= UINT32_MAX / 3u * 2u - 1024u)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	cap = rt->entry_capacity ? rt->entry_capacity + rt->entry_capacity / 2u : 1024u;
	if (target_cap > cap)
		cap = target_cap;
	while (bkts < cap && bkts <= UINT32_MAX / 2u)
		bkts += bkts;
	grown = realloc(rt->entries, cap * sizeof(*grown));
	if (!grown)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	rt->entries = grown;
	heads = malloc(bkts * sizeof(*heads));
	cheads = malloc(bkts * sizeof(*cheads));
	if (!heads || !cheads) {
		free(heads);
		free(cheads);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (i = 0u; i < bkts; i++)
		heads[i] = cheads[i] = SPARK_KV_SNAPSHOT_NO_ENTRY;
	for (i = rt->entry_capacity; i < cap; i++) {
		memset(&grown[i], 0, sizeof(grown[i]));
		grown[i].hash_next = i + 1u < cap ? i + 1u : rt->free_head;
	}
	if (rt->entry_capacity < cap)
		rt->free_head = rt->entry_capacity;
	kvsnap_rehash_live(grown, rt->entry_capacity, bkts, heads, cheads);
	free(rt->buckets);
	free(rt->child_buckets);
	rt->buckets = heads;
	rt->child_buckets = cheads;
	rt->bucket_count = bkts;
	rt->entry_capacity = cap;
	return SPARK_STATUS_OK;
}

static void kvsnap_link_parent(SparkKvSnapshotStore *s, uint32_t idx)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	SparkKvSnapshotIndexEntry *e = &rt->entries[idx];
	SparkKvSnapshotKey pk;
	uint32_t p;
	if (e->key.file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || !e->parent_tokens ||
	    e->parent != SPARK_KV_SNAPSHOT_NO_ENTRY)
		return;
	kvsnap_entry_parent(e, &pk);
	p = kvsnap_idx_find(rt, &pk);
	if (p == SPARK_KV_SNAPSHOT_NO_ENTRY)
		return;
	e->parent = p;
	rt->entries[p].children++;
	kvsnap_lru_unlink(rt, p);
	s->orphan_count--;
}

static void kvsnap_adopt_orphans(SparkKvSnapshotStore *s, const SparkKvSnapshotKey *k)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	uint32_t i;
	if (k->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES || !s->orphan_count)
		return;
	for (i = rt->child_buckets[kvsnap_hash_key(k, rt->bucket_count)];
	     i != SPARK_KV_SNAPSHOT_NO_ENTRY;
	     i = rt->entries[i].child_next) {
		if (rt->entries[i].parent == SPARK_KV_SNAPSHOT_NO_ENTRY && kvsnap_is_child(&rt->entries[i], k))
			kvsnap_link_parent(s, i);
	}
}

static SparkStatus kvsnap_idx_insert(SparkKvSnapshotStore *s, const KvSnapInsertSpec *sp)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	SparkKvSnapshotIndexEntry *e;
	SparkKvSnapshotKey pk;
	uint32_t idx = rt->free_head, b;
	if (idx == SPARK_KV_SNAPSHOT_NO_ENTRY || idx >= rt->entry_capacity)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	e = &rt->entries[idx];
	rt->free_head = e->hash_next;
	memset(e, 0, sizeof(*e));
	e->key = *sp->key;
	if (kvsnap_has_parent(sp->key, sp->parent)) {
		memcpy(e->parent_identity, sp->parent->identity_sha256, sizeof(e->parent_identity));
		e->parent_tokens = sp->parent->token_count;
	}
	e->bytes = sp->bytes;
	e->recency = sp->recency;
	e->used_seconds = sp->used_seconds;
	e->parent = e->lru_prev = e->lru_next = e->child_next = SPARK_KV_SNAPSHOT_NO_ENTRY;
	e->live = 1u;
	b = kvsnap_hash_key(sp->key, rt->bucket_count);
	e->hash_next = rt->buckets[b];
	rt->buckets[b] = idx;
	if (e->parent_tokens) {
		kvsnap_entry_parent(e, &pk);
		b = kvsnap_hash_key(&pk, rt->bucket_count);
		e->child_next = rt->child_buckets[b];
		rt->child_buckets[b] = idx;
	}
	rt->entry_count++;
	s->used_bytes += sp->bytes;
	s->file_count++;
	if (kvsnap_is_orphan(e))
		s->orphan_count++;
	if (!sp->link_edges)
		return SPARK_STATUS_OK;
	kvsnap_link_parent(s, idx);
	kvsnap_adopt_orphans(s, sp->key);
	if (sp->key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE || !e->children)
		kvsnap_lru_push(rt, idx, kvsnap_is_orphan(e));
	return SPARK_STATUS_OK;
}

static void kvsnap_idx_remove(SparkKvSnapshotStore *s, uint32_t idx)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	SparkKvSnapshotIndexEntry *e = &rt->entries[idx], *c;
	uint32_t *lk, p = e->parent, i;
	if (kvsnap_is_orphan(e))
		s->orphan_count--;
	if (p != SPARK_KV_SNAPSHOT_NO_ENTRY && !--rt->entries[p].children)
		kvsnap_lru_push(rt, p, 1u);
	for (i = e->children ? rt->child_buckets[kvsnap_hash_key(&e->key, rt->bucket_count)] : SPARK_KV_SNAPSHOT_NO_ENTRY;
	     i != SPARK_KV_SNAPSHOT_NO_ENTRY;
	     i = c->child_next) {
		c = &rt->entries[i];
		if (c->live && c->parent == idx) {
			c->parent = SPARK_KV_SNAPSHOT_NO_ENTRY;
			s->orphan_count++;
			if (!c->children)
				kvsnap_lru_push(rt, i, 1u);
		}
	}
	kvsnap_lru_unlink(rt, idx);
	kvsnap_child_unlink(rt, idx);
	for (lk = &rt->buckets[kvsnap_hash_key(&e->key, rt->bucket_count)];
	     *lk != SPARK_KV_SNAPSHOT_NO_ENTRY;
	     lk = &rt->entries[*lk].hash_next) {
		if (*lk == idx) {
			*lk = e->hash_next;
			break;
		}
	}
	s->used_bytes -= e->bytes;
	s->file_count--;
	rt->entry_count--;
	memset(e, 0, sizeof(*e));
	e->hash_next = rt->free_head;
	rt->free_head = idx;
}

static uint32_t kvsnap_slab_take(SparkKvSnapshotRuntime *rt, uint64_t need, uint64_t *off_out)
{
	uint32_t i;
	for (i = 0u; i < rt->extent_count; i++) {
		KvSnapExtent *ex = &rt->extents[i];
		if (ex->bytes < need)
			continue;
		*off_out = ex->offset;
		if (ex->bytes > need) {
			ex->offset += need;
			ex->bytes -= need;
		} else {
			memmove(ex, ex + 1u, (--rt->extent_count - i) * sizeof(*ex));
		}
		return 1u;
	}
	return 0u;
}

static void kvsnap_slab_give(SparkKvSnapshotRuntime *rt, uint64_t off, uint64_t bytes)
{
	KvSnapExtent *ex = rt->extents;
	uint32_t i = 0u;
	if (rt->extent_count >= rt->extent_capacity)
		return;
	while (i < rt->extent_count && ex[i].offset < off)
		i++;
	memmove(&ex[i + 1u], &ex[i], (rt->extent_count++ - i) * sizeof(*ex));
	ex[i] = (KvSnapExtent){off, bytes};
	for (i = 0u; i + 1u < rt->extent_count;) {
		if (ex[i].offset + ex[i].bytes == ex[i + 1u].offset) {
			ex[i].bytes += ex[i + 1u].bytes;
			memmove(&ex[i + 1u], &ex[i + 2u], (--rt->extent_count - i - 1u) * sizeof(*ex));
		} else {
			i++;
		}
	}
}

static void kvsnap_job_return(SparkKvSnapshotRuntime *rt, KvSnapJob *job)
{
	kvsnap_slab_give(rt, job->slab_offset, job->slab_bytes);
	job->slab_offset = job->slab_bytes = job->capacity = 0u;
	job->next = rt->free_jobs;
	rt->free_jobs = job;
}

static uint32_t kvsnap_evict_spare(SparkKvSnapshotStore *s, SparkKvSnapshotRuntime *rt)
{
	KvSnapJob **lk = &rt->spare_jobs, *v;
	if (!*lk)
		return 0u;
	while ((*lk)->next)
		lk = &(*lk)->next;
	v = *lk;
	*lk = 0;
	s->spare_bytes = rt->spare_bytes -= v->capacity;
	kvsnap_job_return(rt, v);
	return 1u;
}

static KvSnapJob *kvsnap_job_take(SparkKvSnapshotStore *s, SparkKvSnapshotRuntime *rt, uint64_t payload)
{
	KvSnapJob **lk, **best = 0, *job;
	uint64_t need, off = 0u;
	if (payload > rt->slab_capacity)
		return 0;
	for (lk = &rt->spare_jobs; *lk; lk = &(*lk)->next) {
		if ((*lk)->capacity >= payload && (!best || (*lk)->capacity < (*best)->capacity))
			best = lk;
	}
	if (best) {
		job = *best;
		*best = job->next;
		s->spare_bytes = rt->spare_bytes -= job->capacity;
		return job;
	}
	need = kvsnap_align_slab(payload);
	if (need > rt->slab_capacity)
		return 0;
	while (!rt->free_jobs || !kvsnap_slab_take(rt, need, &off)) {
		if (!kvsnap_evict_spare(s, rt))
			return 0;
	}
	job = rt->free_jobs;
	rt->free_jobs = job->next;
	job->capacity = payload;
	job->slab_offset = off;
	job->slab_bytes = need;
	return job;
}

static void kvsnap_recycle_job(SparkKvSnapshotStore *s, KvSnapJob *job)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	if (rt->spare_bytes > s->spare_maximum_bytes ||
	    job->capacity > s->spare_maximum_bytes - rt->spare_bytes) {
		kvsnap_job_return(rt, job);
		return;
	}
	job->next = rt->spare_jobs;
	rt->spare_jobs = job;
	s->spare_bytes = rt->spare_bytes += job->capacity;
}

static void kvsnap_close_runtime(SparkKvSnapshotRuntime *rt)
{
	if (!rt)
		return;
	if (rt->sync_mask & 4u)
		pthread_cond_destroy(&rt->wake);
	if (rt->sync_mask & 8u)
		pthread_cond_destroy(&rt->idle);
	if (rt->sync_mask & 1u)
		pthread_mutex_destroy(&rt->mutex);
	if (rt->sync_mask & 2u)
		pthread_mutex_destroy(&rt->quota_mutex);
	if (rt->lock_descriptor >= 0)
		close(rt->lock_descriptor);
	free(rt->slab_base);
	free(rt->extents);
	free(rt->job_pool);
	free(rt->entries);
	free(rt->buckets);
	free(rt->child_buckets);
	free(rt);
}

static SparkStatus kvsnap_open_sync(SparkKvSnapshotRuntime *rt)
{
	pthread_condattr_t attr;
	int32_t rc;
	if (pthread_mutex_init(&rt->mutex, 0))
		return SPARK_STATUS_INTERNAL_ERROR;
	rt->sync_mask |= 1u;
	if (pthread_mutex_init(&rt->quota_mutex, 0))
		return SPARK_STATUS_INTERNAL_ERROR;
	rt->sync_mask |= 2u;
	if (pthread_condattr_init(&attr))
		return SPARK_STATUS_INTERNAL_ERROR;
#if !defined(__APPLE__)
	rc = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
	if (!rc)
#endif
		rc = pthread_cond_init(&rt->wake, &attr);
	pthread_condattr_destroy(&attr);
	if (rc)
		return SPARK_STATUS_INTERNAL_ERROR;
	rt->sync_mask |= 4u;
	if (pthread_cond_init(&rt->idle, 0))
		return SPARK_STATUS_INTERNAL_ERROR;
	rt->sync_mask |= 8u;
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_open_pool(SparkKvSnapshotRuntime *rt, uint64_t qbytes)
{
	uint64_t arena = qbytes * 3u + KVSNAP_SLAB_SLACK;
	uint64_t qslots = qbytes / SPARK_KV_SNAPSHOT_ALIGNMENT, wjobs = qslots + qslots + 128u;
	uint32_t jcap, i;
	if (qbytes > KVSNAP_MAX_QUEUE_BYTES)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (arena > KVSNAP_MAX_SLAB_BYTES && qbytes <= KVSNAP_MAX_SLAB_BYTES / 2u)
		arena = KVSNAP_MAX_SLAB_BYTES;
	jcap = wjobs < KVSNAP_MIN_JOBS ? KVSNAP_MIN_JOBS
		: (wjobs > KVSNAP_MAX_JOBS ? KVSNAP_MAX_JOBS : (uint32_t)wjobs);
	rt->slab_base = malloc((size_t)arena);
	rt->job_pool = calloc(jcap, sizeof(*rt->job_pool));
	rt->extent_capacity = jcap + 4u;
	rt->extents = calloc(rt->extent_capacity, sizeof(*rt->extents));
	if (!rt->slab_base || !rt->job_pool || !rt->extents)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	rt->slab_capacity = arena;
	rt->job_capacity = jcap;
	rt->extents[0] = (KvSnapExtent){0u, arena};
	rt->extent_count = 1u;
	for (i = 0u; i < jcap; i++) {
		rt->job_pool[i].next = rt->free_jobs;
		rt->free_jobs = &rt->job_pool[i];
	}
	return SPARK_STATUS_OK;
}
