#pragma once

#include "kv_snapshot_types.h"

#define KVSNAP_DIGEST_SLOTS 8u
#define KVSNAP_DIGEST_WORDS 139u

typedef struct KvSnapStoreArgs {
	const SparkKvSnapshotKey *key, *parent;
	const SparkKvSnapshotSegment *segments;
	uint32_t segment_count, reserved0;
	uint64_t used_seconds;
} KvSnapStoreArgs;

typedef struct KvSnapScanWork {
	SparkKvSnapshotStore *store;
	uint64_t removed_temporary, removed_misplaced;
	uint32_t first;
	SparkStatus status;
} KvSnapScanWork;

typedef struct KvSnapStatKey {
	uint64_t device, inode, size;
	int64_t msec, mnsec, csec, cnsec;
} KvSnapStatKey;

typedef struct KvSnapDigestEntry {
	KvSnapStatKey key;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
} KvSnapDigestEntry;

typedef union KvSnapDigestPack {
	KvSnapDigestEntry entry;
	uint64_t words[KVSNAP_DIGEST_WORDS];
} KvSnapDigestPack;

typedef struct KvSnapDigestSlot {
	uint32_t seq, pad;
	uint64_t words[KVSNAP_DIGEST_WORDS];
} KvSnapDigestSlot;

_Static_assert(
    sizeof(KvSnapDigestEntry) == KVSNAP_DIGEST_WORDS * sizeof(uint64_t),
    "KvSnapDigestEntry word size mismatch");

static KvSnapDigestSlot g_kvsnap_digest_slots[KVSNAP_DIGEST_SLOTS];
static uint32_t g_kvsnap_digest_next, g_kvsnap_digest_busy;

static SparkStatus kvsnap_entry_path(
    const SparkKvSnapshotStore *s,
    const SparkKvSnapshotIndexEntry *e,
    char *path,
    uint32_t cap)
{
	SparkKvSnapshotKey p;
	kvsnap_entry_parent(e, &p);
	return SparkKvSnapshotPath(s, &e->key, &p, path, cap);
}

static void kvsnap_stamp_file(const char *path, uint64_t sec)
{
	struct timespec ts[2] = {{(time_t)sec, 0}, {(time_t)sec, 0}};
	utimensat(AT_FDCWD, path, ts, 0);
}

static void kvsnap_stamp_locked(SparkKvSnapshotStore *s, uint32_t idx, uint64_t sec)
{
	SparkKvSnapshotIndexEntry *e = &kvsnap_rt(s)->entries[idx];
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	if (sec < e->used_seconds + SPARK_KV_SNAPSHOT_USE_STAMP_SECONDS)
		return;
	e->used_seconds = sec;
	if (kvsnap_entry_path(s, e, path, sizeof(path)) == SPARK_STATUS_OK)
		kvsnap_stamp_file(path, sec);
}

static void kvsnap_idx_touch(SparkKvSnapshotStore *s, const SparkKvSnapshotKey *k, uint64_t sec)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	uint32_t idx = kvsnap_idx_find(rt, k);
	if (idx == SPARK_KV_SNAPSHOT_NO_ENTRY)
		return;
	kvsnap_stamp_locked(s, idx, sec);
	rt->entries[idx].recency = ++rt->recency;
	if (rt->entries[idx].in_lru && !kvsnap_is_orphan(&rt->entries[idx]))
		kvsnap_lru_push(rt, idx, 0u);
}

static void kvsnap_unlink_locked(SparkKvSnapshotStore *s, uint32_t idx)
{
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	if (kvsnap_entry_path(s, &kvsnap_rt(s)->entries[idx], path, sizeof(path)) == SPARK_STATUS_OK)
		unlink(path);
	kvsnap_idx_remove(s, idx);
}

static uint64_t kvsnap_oldest_locked(SparkKvSnapshotStore *s)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	uint32_t v = rt->lru_head;
	while (v != SPARK_KV_SNAPSHOT_NO_ENTRY && rt->entries[v].pins)
		v = rt->entries[v].lru_next;
	return v == SPARK_KV_SNAPSHOT_NO_ENTRY ? SPARK_KV_LEDGER_NO_OLDEST : rt->entries[v].used_seconds;
}

static uint64_t kvsnap_evict_locked(SparkKvSnapshotStore *s, uint64_t older_than)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	uint32_t v = rt->lru_head;
	uint64_t bytes;
	while (v != SPARK_KV_SNAPSHOT_NO_ENTRY && rt->entries[v].pins)
		v = rt->entries[v].lru_next;
	if (v == SPARK_KV_SNAPSHOT_NO_ENTRY || rt->entries[v].used_seconds > older_than)
		return 0u;
	bytes = rt->entries[v].bytes;
	s->eviction_count++;
	s->evicted_bytes += bytes;
	kvsnap_unlink_locked(s, v);
	return bytes;
}

static void kvsnap_publish_locked(SparkKvSnapshotStore *s)
{
	SparkKvLedgerPublish(s->ledger, s->ledger_slot, s->used_bytes, kvsnap_oldest_locked(s));
}

static uint64_t kvsnap_ledger_cb(void *ctx, uint64_t arg, uint32_t op)
{
	SparkKvSnapshotStore *s = ctx;
	pthread_mutex_t *m = &kvsnap_rt(s)->mutex;
	uint64_t r;
	pthread_mutex_lock(m);
	r = !op ? s->used_bytes : (op == 1u ? kvsnap_oldest_locked(s) : kvsnap_evict_locked(s, arg));
	pthread_mutex_unlock(m);
	return r;
}

static uint64_t kvsnap_own_bytes(void *ctx) { return kvsnap_ledger_cb(ctx, 0u, 0u); }
static uint64_t kvsnap_own_oldest(void *ctx) { return kvsnap_ledger_cb(ctx, 0u, 1u); }
static uint64_t kvsnap_evict_own(void *ctx, uint64_t t) { return kvsnap_ledger_cb(ctx, t, 2u); }

static SparkStatus kvsnap_quota_room(SparkKvSnapshotStore *s, uint64_t incoming, uint64_t wait_ns)
{
	SparkStatus st = SparkKvLedgerMakeRoom(
	    s->ledger, s->ledger_slot, incoming, wait_ns,
	    kvsnap_evict_own, s, kvsnap_own_bytes, kvsnap_own_oldest);
	if (st == SPARK_STATUS_CAPACITY_EXCEEDED) {
		pthread_mutex_lock(&kvsnap_rt(s)->mutex);
		s->quota_refusal_count++;
		pthread_mutex_unlock(&kvsnap_rt(s)->mutex);
	}
	SPARK_RETURN(st);
}

static void kvsnap_honor_locked(SparkKvSnapshotStore *s)
{
	uint64_t others = SPARK_KV_LEDGER_NO_OLDEST, freed = 0u, b;
	uint64_t req = SparkKvLedgerTakeRequest(s->ledger, s->ledger_slot, &others);
	while (freed < req) {
		b = kvsnap_evict_locked(s, others);
		if (!b)
			break;
		freed += b;
	}
	s->quota_honored_bytes += freed;
	kvsnap_publish_locked(s);
}

static SparkStatus kvsnap_xfer_err(ssize_t done, uint32_t is_write)
{
	if (!is_write && !done)
		return SPARK_STATUS_HASH_MISMATCH;
	SPARK_FAIL((is_write && errno == ENOSPC) ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR);
}

static SparkStatus kvsnap_xfer_exact(
    int32_t fd,
    const void *data,
    uint64_t bytes,
    uint64_t off,
    uint32_t is_write)
{
	uint8_t *cur = (uint8_t *)(uintptr_t)data;
	while (bytes) {
		size_t chunk = (size_t)SparkMinU64(bytes, 0x40000000ULL);
		ssize_t done;
		if (off > (uint64_t)INT64_MAX - chunk)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		done = is_write ? pwrite(fd, cur, chunk, (off_t)off) : pread(fd, cur, chunk, (off_t)off);
		if (done < 0 && errno == EINTR)
			continue;
		if (done <= 0)
			return kvsnap_xfer_err(done, is_write);
		cur += done;
		off += (uint64_t)done;
		bytes -= (uint64_t)done;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_file_bytes(const uint64_t *bytes, uint32_t count, uint64_t *out)
{
	const uint64_t lim = (uint64_t)INT64_MAX - SPARK_KV_SNAPSHOT_ALIGNMENT;
	uint64_t cur = kvsnap_align(sizeof(SparkKvSnapshotFileHeader));
	uint32_t i;
	for (i = 0u; i < count; i++) {
		if (cur > lim || bytes[i] > lim - cur)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		cur = kvsnap_align(cur + bytes[i]);
	}
	*out = cur;
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_build_header(
    const SparkKvSnapshotKey *key,
    const SparkKvSnapshotKey *parent,
    const SparkKvSnapshotSegment *segs,
    uint32_t count,
    SparkKvSnapshotFileHeader *hdr)
{
	const uint64_t lim = (uint64_t)INT64_MAX - SPARK_KV_SNAPSHOT_ALIGNMENT;
	uint64_t cur = kvsnap_align(sizeof(*hdr));
	uint32_t i;
	memset(hdr, 0, sizeof(*hdr));
	hdr->magic = SPARK_KV_SNAPSHOT_MAGIC;
	hdr->format_version = SPARK_KV_SNAPSHOT_FORMAT_VERSION;
	hdr->header_bytes = sizeof(*hdr);
	hdr->key = *key;
	if (kvsnap_has_parent(key, parent))
		hdr->parent = *parent;
	hdr->segment_count = count;
	for (i = 0u; i < count; i++) {
		const SparkKvSnapshotSegment *sg = &segs[i];
		SparkKvSnapshotFileSegment *hs = &hdr->segments[i];
		if (!sg->kind || sg->reserved0 || (sg->bytes && !sg->data))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (cur > lim || sg->bytes > lim - cur)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		hs->kind = sg->kind;
		hs->offset = cur;
		hs->bytes = sg->bytes;
		kvsnap_buf_digest(sg->data, sg->bytes, hs->sha256);
		cur = kvsnap_align(cur + sg->bytes);
	}
	hdr->file_bytes = cur;
	kvsnap_buf_digest(hdr, offsetof(SparkKvSnapshotFileHeader, header_sha256), hdr->header_sha256);
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_write_file(
    SparkKvSnapshotStore *s,
    const char *path,
    const SparkKvSnapshotFileHeader *hdr,
    const SparkKvSnapshotSegment *segs,
    uint32_t count)
{
	char tmp[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint64_t seq = __atomic_add_fetch(&kvsnap_rt(s)->sequence, 1u, __ATOMIC_RELAXED);
	int32_t n = snprintf(tmp, sizeof(tmp), "%s/%02" PRIx32 "/%s%" PRId64 "-%" PRIu64,
	    s->directory, (uint32_t)hdr->key.identity_sha256[0],
	    SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, (int64_t)getpid(), seq);
	int32_t fd;
	uint32_t i;
	SparkStatus st = SPARK_STATUS_OK;
	if (n < 0 || (size_t)n >= sizeof(tmp))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (fd < 0)
		SPARK_FAIL(errno == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR);
	for (i = 0u; st == SPARK_STATUS_OK && i < count; i++)
		st = kvsnap_xfer_exact(fd, segs[i].data, segs[i].bytes, hdr->segments[i].offset, 1u);
	if (st == SPARK_STATUS_OK)
		st = kvsnap_xfer_exact(fd, hdr, sizeof(*hdr), 0u, 1u);
	if (st == SPARK_STATUS_OK && ftruncate(fd, (off_t)hdr->file_bytes))
		st = errno == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR;
	if (close(fd) && st == SPARK_STATUS_OK)
		st = SPARK_STATUS_IO_ERROR;
	if (st == SPARK_STATUS_OK && rename(tmp, path))
		st = SPARK_STATUS_IO_ERROR;
	if (st != SPARK_STATUS_OK)
		unlink(tmp);
	SPARK_RETURN(st);
}

static uint32_t kvsnap_in_backoff(const SparkKvSnapshotStore *s)
{
	return s->failed_status != SPARK_STATUS_OK &&
		SparkMonotonicNs() - s->failed_at_ns < s->failure_retry_ns;
}

static void kvsnap_pin_locked(SparkKvSnapshotRuntime *rt, const SparkKvSnapshotKey *k, int32_t delta)
{
	uint32_t idx = kvsnap_idx_find(rt, k);
	if (idx != SPARK_KV_SNAPSHOT_NO_ENTRY && (delta > 0 || rt->entries[idx].pins))
		rt->entries[idx].pins = (uint32_t)((int32_t)rt->entries[idx].pins + delta);
}

static SparkStatus kvsnap_replace_index(
    SparkKvSnapshotStore *s,
    const KvSnapStoreArgs *args,
    const char *path,
    uint64_t fbytes)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	uint32_t ex = kvsnap_idx_find(rt, args->key), pins = 0u, ins;
	SparkStatus st;
	if (ex != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		char old_path[SPARK_KV_SNAPSHOT_PATH_BYTES];
		pins = rt->entries[ex].pins;
		if (kvsnap_entry_path(s, &rt->entries[ex], old_path, sizeof(old_path)) == SPARK_STATUS_OK &&
		    strcmp(old_path, path))
			unlink(old_path);
		kvsnap_idx_remove(s, ex);
	}
	if (rt->free_head == SPARK_KV_SNAPSHOT_NO_ENTRY) {
		uint32_t hp = kvsnap_has_parent(args->key, args->parent);
		if (hp)
			kvsnap_pin_locked(rt, args->parent, 1);
		kvsnap_evict_locked(s, UINT64_MAX);
		if (hp)
			kvsnap_pin_locked(rt, args->parent, -1);
		if (rt->free_head == SPARK_KV_SNAPSHOT_NO_ENTRY)
			kvsnap_evict_locked(s, UINT64_MAX);
	}
	KvSnapInsertSpec sp = {args->key, args->parent, fbytes, ++rt->recency, args->used_seconds, 1u};
	st = kvsnap_idx_insert(s, &sp);
	if (st != SPARK_STATUS_OK) {
		unlink(path);
		return st;
	}
	if (pins) {
		ins = kvsnap_idx_find(rt, args->key);
		if (ins != SPARK_KV_SNAPSHOT_NO_ENTRY)
			rt->entries[ins].pins = pins;
	}
	return SPARK_STATUS_OK;
}

static void kvsnap_note_outcome(SparkKvSnapshotStore *s, SparkStatus st, uint64_t fbytes, uint64_t t0)
{
	if (st == SPARK_STATUS_OK) {
		s->write_count++;
		s->write_bytes += fbytes;
		s->write_ns += SparkMonotonicNs() - t0;
		if (s->failed_status != SPARK_STATUS_OK) {
			s->failed_status = SPARK_STATUS_OK;
			s->recovered_count++;
		}
		return;
	}
	s->write_failure_count++;
	if (st == SPARK_STATUS_IO_ERROR || st == SPARK_STATUS_CAPACITY_EXCEEDED) {
		s->failed_status = st;
		s->failed_at_ns = SparkMonotonicNs();
	}
}

static SparkStatus kvsnap_reserve_write(
    SparkKvSnapshotStore *s,
    const KvSnapStoreArgs *args,
    uint32_t hp,
    uint64_t fbytes)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	SparkStatus st;
	uint32_t pi;
	pthread_mutex_lock(&rt->mutex);
	if (hp) {
		kvsnap_pin_locked(rt, args->parent, 1);
		pi = kvsnap_idx_find(rt, args->parent);
		if (pi != SPARK_KV_SNAPSHOT_NO_ENTRY)
			kvsnap_stamp_locked(s, pi, args->used_seconds);
	}
	pthread_mutex_unlock(&rt->mutex);
	pthread_mutex_lock(&rt->quota_mutex);
	st = kvsnap_quota_room(s, fbytes, SPARK_KV_LEDGER_WAIT_NS);
	pthread_mutex_lock(&rt->mutex);
	if (st == SPARK_STATUS_OK) {
		s->used_bytes += fbytes;
	} else {
		if (hp)
			kvsnap_pin_locked(rt, args->parent, -1);
		kvsnap_publish_locked(s);
	}
	pthread_mutex_unlock(&rt->mutex);
	pthread_mutex_unlock(&rt->quota_mutex);
	return st;
}

static SparkStatus kvsnap_store_file(SparkKvSnapshotStore *s, const KvSnapStoreArgs *args)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	SparkKvSnapshotFileHeader hdr;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint64_t t0 = SparkMonotonicNs();
	uint32_t hp = kvsnap_has_parent(args->key, args->parent);
	SparkStatus st = SparkKvSnapshotPath(s, args->key, args->parent, path, sizeof(path));
	if (st == SPARK_STATUS_OK)
		st = kvsnap_build_header(args->key, args->parent, args->segments, args->segment_count, &hdr);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	st = kvsnap_reserve_write(s, args, hp, hdr.file_bytes);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	st = kvsnap_write_file(s, path, &hdr, args->segments, args->segment_count);
	if (st == SPARK_STATUS_OK &&
	    args->used_seconds + SPARK_KV_SNAPSHOT_USE_STAMP_SECONDS <= kvsnap_wall_sec())
		kvsnap_stamp_file(path, args->used_seconds);
	pthread_mutex_lock(&rt->mutex);
	s->used_bytes -= hdr.file_bytes;
	if (hp)
		kvsnap_pin_locked(rt, args->parent, -1);
	if (st == SPARK_STATUS_OK)
		st = kvsnap_replace_index(s, args, path, hdr.file_bytes);
	kvsnap_note_outcome(s, st, hdr.file_bytes, t0);
	kvsnap_publish_locked(s);
	pthread_mutex_unlock(&rt->mutex);
	SPARK_RETURN(st);
}

#define SparkKvSnapshotStoreFile(st_p, k_p, p_p, seg_p, sc_v, us_v) \
    kvsnap_store_file((st_p), &(const KvSnapStoreArgs){(k_p), (p_p), (seg_p), (sc_v), 0u, (us_v)})

static SparkStatus kvsnap_commit_file(SparkKvSnapshotStore *s, const KvSnapStoreArgs *args)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	SparkStatus st = kvsnap_store_file(s, args);
	if (st == SPARK_STATUS_OK)
		return SPARK_STATUS_OK;
	pthread_mutex_lock(&rt->mutex);
	if (rt->failed_key_count < SPARK_KV_SNAPSHOT_FAILED_KEY_CAPACITY) {
		rt->failed_keys[rt->failed_key_count] = *args->key;
		rt->failed_key_status[rt->failed_key_count++] = st;
	} else {
		rt->failed_keys_lost++;
	}
	pthread_mutex_unlock(&rt->mutex);
	SPARK_RETURN(st);
}

static KvSnapJob *kvsnap_next_ready(SparkKvSnapshotRuntime *rt)
{
	KvSnapJob *job;
	for (job = rt->jobs; job; job = job->next) {
		if (job->ready)
			return job;
	}
	return 0;
}

static void kvsnap_unlink_job(SparkKvSnapshotStore *s, KvSnapJob *target)
{
	KvSnapJob **lk;
	for (lk = &kvsnap_rt(s)->jobs; *lk; lk = &(*lk)->next) {
		if (*lk == target) {
			*lk = target->next;
			s->queued_count--;
			s->queued_bytes -= target->file_bytes;
			return;
		}
	}
}

static void *kvsnap_writer_main(void *ctx)
{
	SparkKvSnapshotStore *s = ctx;
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
#if defined(__APPLE__)
	const clockid_t cid = CLOCK_REALTIME;
#else
	const clockid_t cid = CLOCK_MONOTONIC;
#endif
	pthread_mutex_lock(&rt->mutex);
	for (;;) {
		uint64_t now = kvsnap_wall_sec();
		KvSnapJob *job;
		struct timespec dl;
		if (now != rt->ledger_seconds) {
			rt->ledger_seconds = now;
			kvsnap_honor_locked(s);
		}
		job = kvsnap_next_ready(rt);
		if (!job) {
			rt->writing = 0u;
			pthread_cond_broadcast(&rt->idle);
			if (rt->stopping)
				break;
			if (clock_gettime(cid, &dl)) {
				pthread_cond_wait(&rt->wake, &rt->mutex);
			} else {
				dl.tv_sec += (time_t)SPARK_KV_LEDGER_POLL_SECONDS;
				pthread_cond_timedwait(&rt->wake, &rt->mutex, &dl);
			}
			continue;
		}
		rt->writing = 1u;
		pthread_mutex_unlock(&rt->mutex);
		KvSnapStoreArgs args = {
		    &job->key, &job->parent, job->segments, job->segment_count, 0u, job->used_seconds};
		kvsnap_commit_file(s, &args);
		pthread_mutex_lock(&rt->mutex);
		kvsnap_unlink_job(s, job);
		kvsnap_recycle_job(s, job);
	}
	pthread_mutex_unlock(&rt->mutex);
	return 0;
}
