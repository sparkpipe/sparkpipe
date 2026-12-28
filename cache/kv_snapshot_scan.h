#pragma once

#include "kv_snapshot_io.h"

static DIR *kvsnap_open_shard_dir(const char *dir, SparkStatus *st_out)
{
	int32_t fd = open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	DIR *d;
	if (fd < 0 && errno == ENOENT) {
		if (mkdir(dir, 0700) && errno != EEXIST) {
			*st_out = errno == ENOSPC ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR;
			return 0;
		}
		fd = open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	}
	if (fd < 0) {
		*st_out = SPARK_STATUS_IO_ERROR;
		return 0;
	}
	d = fdopendir(fd);
	if (!d) {
		close(fd);
		*st_out = SPARK_STATUS_IO_ERROR;
	}
	return d;
}

static void kvsnap_open_shard_item(KvSnapScanWork *w, uint32_t shard, int32_t fd, const char *name)
{
	SparkKvSnapshotStore *s = w->store;
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	const size_t tmp_len = sizeof(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX) - 1u;
	SparkKvSnapshotKey k, p;
	struct stat st;
	uint32_t dup_idx;
	if (!strncmp(name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, tmp_len)) {
		if (!unlinkat(fd, name, 0))
			w->removed_temporary++;
		return;
	}
	if (!kvsnap_parse_name(name, &k, &p))
		return;
	if (k.identity_sha256[0] != shard) {
		if (!unlinkat(fd, name, 0))
			w->removed_misplaced++;
		return;
	}
	if (fstatat(fd, name, &st, AT_SYMLINK_NOFOLLOW) || !S_ISREG(st.st_mode) || st.st_size < 0)
		return;
	pthread_mutex_lock(&rt->mutex);
	dup_idx = kvsnap_idx_find(rt, &k);
	if (dup_idx != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if ((uint64_t)st.st_mtime < rt->entries[dup_idx].recency) {
			unlinkat(fd, name, 0);
			pthread_mutex_unlock(&rt->mutex);
			return;
		}
		kvsnap_unlink_locked(s, dup_idx);
	}
	if (rt->free_head == SPARK_KV_SNAPSHOT_NO_ENTRY || rt->free_head >= rt->entry_capacity)
		w->status = kvsnap_open_grow(rt, 0u);
	if (w->status == SPARK_STATUS_OK) {
		uint64_t msec = (uint64_t)st.st_mtime;
		KvSnapInsertSpec sp = {&k, &p, (uint64_t)st.st_size, msec, msec, 0u};
		w->status = kvsnap_idx_insert(s, &sp);
	}
	pthread_mutex_unlock(&rt->mutex);
}

static void *kvsnap_scan_worker(void *ctx)
{
	KvSnapScanWork *w = ctx;
	uint32_t sh;
	for (sh = w->first;
	     w->status == SPARK_STATUS_OK && sh < SPARK_KV_SNAPSHOT_SHARD_COUNT;
	     sh += SPARK_KV_SNAPSHOT_SCAN_THREADS) {
		char dir[SPARK_KV_SNAPSHOT_PATH_BYTES];
		int32_t n = snprintf(dir, sizeof(dir), "%s/%02" PRIx32, w->store->directory, sh);
		DIR *d;
		struct dirent *it;
		if (n < 0 || (size_t)n >= sizeof(dir)) {
			w->status = SPARK_STATUS_CAPACITY_EXCEEDED;
			break;
		}
		d = kvsnap_open_shard_dir(dir, &w->status);
		if (!d)
			continue;
		while (w->status == SPARK_STATUS_OK) {
			it = readdir(d);
			if (!it)
				break;
			kvsnap_open_shard_item(w, sh, dirfd(d), it->d_name);
		}
		closedir(d);
	}
	return 0;
}

static int32_t kvsnap_cmp_rec(const void *a, const void *b)
{
	uint64_t x = (*(SparkKvSnapshotIndexEntry *const *)a)->recency;
	uint64_t y = (*(SparkKvSnapshotIndexEntry *const *)b)->recency;
	return (x > y) - (x < y);
}

static void kvsnap_clean_root_item(SparkKvSnapshotStore *s, const char *name)
{
	const size_t tmp_len = sizeof(SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX) - 1u;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	SparkKvSnapshotKey k, p;
	int32_t n = snprintf(path, sizeof(path), "%s/%s", s->directory, name);
	if (n < 0 || (size_t)n >= sizeof(path))
		return;
	if (!strncmp(name, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX, tmp_len)) {
		if (!unlink(path))
			s->removed_temporary_count++;
	} else if (kvsnap_parse_name(name, &k, &p) || kvsnap_legacy_name(name)) {
		if (!unlink(path))
			s->removed_legacy_count++;
	}
}

static SparkStatus kvsnap_clean_root(SparkKvSnapshotStore *s)
{
	DIR *d = opendir(s->directory);
	struct dirent *it;
	if (!d)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for (;;) {
		it = readdir(d);
		if (!it)
			break;
		kvsnap_clean_root_item(s, it->d_name);
	}
	closedir(d);
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_open_order(SparkKvSnapshotStore *s)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	uint32_t ac = rt->entry_count ? rt->entry_count : 1u, i, cnt = 0u;
	SparkKvSnapshotIndexEntry **ord = malloc(ac * sizeof(*ord));
	if (!ord)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (i = 0u; i < rt->entry_capacity; i++) {
		if (rt->entries[i].live) {
			kvsnap_link_parent(s, i);
			ord[cnt++] = &rt->entries[i];
		}
	}
	if (cnt > 1u)
		qsort(ord, cnt, sizeof(*ord), kvsnap_cmp_rec);
	for (i = 0u; i < cnt; i++) {
		SparkKvSnapshotIndexEntry *e = ord[i];
		e->recency = i + 1u;
		if (e->key.file_kind == SPARK_KV_SNAPSHOT_FILE_STATE || !e->children)
			kvsnap_lru_push(rt, (uint32_t)(e - rt->entries), 0u);
	}
	for (i = 0u; i < cnt; i++) {
		if (kvsnap_is_orphan(ord[i]) && ord[i]->in_lru)
			kvsnap_lru_push(rt, (uint32_t)(ord[i] - rt->entries), 1u);
	}
	rt->recency = cnt;
	free(ord);
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_open_scan(SparkKvSnapshotStore *s)
{
	KvSnapScanWork w[SPARK_KV_SNAPSHOT_SCAN_THREADS];
	pthread_t th[SPARK_KV_SNAPSHOT_SCAN_THREADS];
	uint32_t ok[SPARK_KV_SNAPSHOT_SCAN_THREADS], i;
	SparkStatus st = kvsnap_clean_root(s);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	for (i = 0u; i < SPARK_KV_SNAPSHOT_SCAN_THREADS; i++) {
		w[i] = (KvSnapScanWork){s, 0u, 0u, i, SPARK_STATUS_OK};
		ok[i] = !pthread_create(&th[i], 0, kvsnap_scan_worker, &w[i]);
	}
	for (i = 0u; i < SPARK_KV_SNAPSHOT_SCAN_THREADS; i++) {
		if (ok[i])
			pthread_join(th[i], 0);
		else
			kvsnap_scan_worker(&w[i]);
		if (st == SPARK_STATUS_OK)
			st = w[i].status;
		s->removed_temporary_count += w[i].removed_temporary;
		s->removed_legacy_count += w[i].removed_misplaced;
	}
	return st != SPARK_STATUS_OK ? st : kvsnap_open_order(s);
}

static KvSnapStatKey kvsnap_stat_key(const struct stat *st)
{
#if defined(__APPLE__)
	return (KvSnapStatKey){(uint64_t)st->st_dev, (uint64_t)st->st_ino, (uint64_t)st->st_size,
	    st->st_mtimespec.tv_sec, st->st_mtimespec.tv_nsec,
	    st->st_ctimespec.tv_sec, st->st_ctimespec.tv_nsec};
#else
	return (KvSnapStatKey){(uint64_t)st->st_dev, (uint64_t)st->st_ino, (uint64_t)st->st_size,
	    st->st_mtim.tv_sec, st->st_mtim.tv_nsec, st->st_ctim.tv_sec, st->st_ctim.tv_nsec};
#endif
}

static uint32_t kvsnap_digest_lookup(const char *path, const KvSnapStatKey *k, uint8_t *digest)
{
	KvSnapDigestPack snap;
	uint32_t i, w;
	for (i = 0u; i < KVSNAP_DIGEST_SLOTS; i++) {
		const KvSnapDigestSlot *sl = &g_kvsnap_digest_slots[i];
		uint32_t s1 = __atomic_load_n(&sl->seq, __ATOMIC_ACQUIRE);
		if (!s1 || (s1 & 1u))
			continue;
		for (w = 0u; w < KVSNAP_DIGEST_WORDS; w++)
			snap.words[w] = __atomic_load_n(&sl->words[w], __ATOMIC_RELAXED);
		__atomic_thread_fence(__ATOMIC_ACQUIRE);
		if (__atomic_load_n(&sl->seq, __ATOMIC_RELAXED) != s1)
			continue;
		snap.entry.path[SPARK_KV_SNAPSHOT_PATH_BYTES - 1u] = '\0';
		if (!strcmp(snap.entry.path, path) && !memcmp(&snap.entry.key, k, sizeof(*k))) {
			memcpy(digest, snap.entry.digest, SPARK_SHA256_DIGEST_BYTES);
			return 1u;
		}
	}
	return 0u;
}

static void kvsnap_digest_store(const KvSnapStatKey *k, const char *path, size_t len, const uint8_t *digest)
{
	KvSnapDigestPack pack;
	KvSnapDigestSlot *sl;
	uint32_t seq0, w;
	if (__atomic_exchange_n(&g_kvsnap_digest_busy, 1u, __ATOMIC_ACQUIRE))
		return;
	memset(&pack, 0, sizeof(pack));
	pack.entry.key = *k;
	memcpy(pack.entry.digest, digest, SPARK_SHA256_DIGEST_BYTES);
	memcpy(pack.entry.path, path, len + 1u);
	sl = &g_kvsnap_digest_slots[g_kvsnap_digest_next++ % KVSNAP_DIGEST_SLOTS];
	seq0 = __atomic_load_n(&sl->seq, __ATOMIC_RELAXED);
	__atomic_store_n(&sl->seq, seq0 + 1u, __ATOMIC_RELAXED);
	__atomic_thread_fence(__ATOMIC_RELEASE);
	for (w = 0u; w < KVSNAP_DIGEST_WORDS; w++)
		__atomic_store_n(&sl->words[w], pack.words[w], __ATOMIC_RELAXED);
	__atomic_store_n(&sl->seq, seq0 + 2u, __ATOMIC_RELEASE);
	__atomic_store_n(&g_kvsnap_digest_busy, 0u, __ATOMIC_RELEASE);
}

static void kvsnap_discard(SparkKvSnapshotStore *s, const SparkKvSnapshotKey *k)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint32_t idx;
	pthread_mutex_lock(&rt->mutex);
	s->checksum_failure_count++;
	idx = kvsnap_idx_find(rt, k);
	if (idx != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (!rt->entries[idx].pins) {
			kvsnap_unlink_locked(s, idx);
			kvsnap_publish_locked(s);
		}
	} else if (k->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE &&
	           SparkKvSnapshotPath(s, k, 0, path, sizeof(path)) == SPARK_STATUS_OK) {
		unlink(path);
	}
	pthread_mutex_unlock(&rt->mutex);
}

#define SparkKvSnapshotDiscard kvsnap_discard

static SparkStatus kvsnap_valid_header(
    const SparkKvSnapshotFileHeader *hdr,
    const SparkKvSnapshotKey *k,
    const SparkKvSnapshotKey *p,
    uint64_t fbytes)
{
	uint8_t dig[SPARK_SHA256_DIGEST_BYTES];
	SparkKvSnapshotKey exp;
	uint64_t fl = kvsnap_align(sizeof(*hdr));
	uint32_t i;
	memset(&exp, 0, sizeof(exp));
	if (kvsnap_has_parent(k, p))
		exp = *p;
	if (hdr->magic != SPARK_KV_SNAPSHOT_MAGIC || hdr->format_version != SPARK_KV_SNAPSHOT_FORMAT_VERSION ||
	    hdr->header_bytes != sizeof(*hdr) || hdr->reserved0)
		return SPARK_STATUS_HASH_MISMATCH;
	kvsnap_buf_digest(hdr, offsetof(SparkKvSnapshotFileHeader, header_sha256), dig);
	if (memcmp(dig, hdr->header_sha256, sizeof(dig)) ||
	    memcmp(&hdr->key, k, sizeof(*k)) || memcmp(&hdr->parent, &exp, sizeof(exp)))
		return SPARK_STATUS_HASH_MISMATCH;
	if (!hdr->segment_count || hdr->segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS || hdr->file_bytes != fbytes)
		return SPARK_STATUS_HASH_MISMATCH;
	for (i = 0u; i < hdr->segment_count; i++) {
		const SparkKvSnapshotFileSegment *sg = &hdr->segments[i];
		if (!sg->kind || sg->reserved0 || sg->offset < fl)
			return SPARK_STATUS_HASH_MISMATCH;
		if (sg->offset % SPARK_KV_SNAPSHOT_ALIGNMENT || sg->bytes > fbytes || sg->offset > fbytes - sg->bytes)
			return SPARK_STATUS_HASH_MISMATCH;
		fl = sg->offset + sg->bytes;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_open_indexed(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    SparkKvSnapshotKey *p_out,
    int32_t *fd_out)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint32_t idx;
	int32_t fd;
	SparkStatus rc = SPARK_STATUS_NOT_FOUND;
	pthread_mutex_lock(&rt->mutex);
	idx = kvsnap_idx_find(rt, k);
	if (idx != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		kvsnap_entry_parent(&rt->entries[idx], p_out);
		rc = kvsnap_entry_path(s, &rt->entries[idx], path, sizeof(path));
	} else {
		s->miss_count++;
	}
	pthread_mutex_unlock(&rt->mutex);
	if (rc != SPARK_STATUS_OK)
		return rc;
	fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
	if (fd >= 0) {
		*fd_out = fd;
		return SPARK_STATUS_OK;
	}
	if (errno != ENOENT)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	pthread_mutex_lock(&rt->mutex);
	s->miss_count++;
	idx = kvsnap_idx_find(rt, k);
	if (idx != SPARK_KV_SNAPSHOT_NO_ENTRY)
		kvsnap_idx_remove(s, idx);
	pthread_mutex_unlock(&rt->mutex);
	return SPARK_STATUS_NOT_FOUND;
}

static SparkStatus kvsnap_open_valid(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    SparkKvSnapshotFileHeader *hdr,
    int32_t *fd_out)
{
	SparkKvSnapshotKey p;
	struct stat st;
	SparkStatus rc;
	int32_t fd = -1;
	memset(&p, 0, sizeof(p));
	*fd_out = -1;
	if (!kvsnap_valid_rt(s) || !k)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rc = kvsnap_open_indexed(s, k, &p, &fd);
	if (rc != SPARK_STATUS_OK)
		return rc;
	if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0) {
		close(fd);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	rc = (uint64_t)st.st_size < sizeof(*hdr)
		? SPARK_STATUS_HASH_MISMATCH
		: kvsnap_xfer_exact(fd, hdr, sizeof(*hdr), 0u, 0u);
	if (rc == SPARK_STATUS_OK)
		rc = kvsnap_valid_header(hdr, k, &p, (uint64_t)st.st_size);
	if (rc != SPARK_STATUS_OK) {
		close(fd);
		if (rc == SPARK_STATUS_HASH_MISMATCH)
			kvsnap_discard(s, k);
		return rc;
	}
	*fd_out = fd;
	return SPARK_STATUS_OK;
}

static void kvsnap_record_read(SparkKvSnapshotStore *s, const SparkKvSnapshotKey *k, uint64_t bytes, uint64_t t0)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	pthread_mutex_lock(&rt->mutex);
	kvsnap_idx_touch(s, k, kvsnap_wall_sec());
	s->read_count++;
	s->read_bytes += bytes;
	s->read_ns += SparkMonotonicNs() - t0;
	pthread_mutex_unlock(&rt->mutex);
}
