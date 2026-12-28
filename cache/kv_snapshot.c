#include "kv_snapshot_scan.h"

static SparkStatus kvsnap_open_runtime(const char *dir, uint64_t qmax, SparkKvSnapshotRuntime **out)
{
	const struct timespec pause = {0, 5000000};
	SparkKvSnapshotRuntime *rt = calloc(1u, sizeof(*rt));
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat st;
	uint64_t dl;
	SparkStatus rc;
	*out = 0;
	if (!rt)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	rt->free_head = rt->lru_head = rt->lru_tail = SPARK_KV_SNAPSHOT_NO_ENTRY;
	snprintf(path, sizeof(path), "%s/%s", dir, SPARK_KV_SNAPSHOT_LOCK_NAME);
	rt->lock_descriptor = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
	if (rt->lock_descriptor < 0 || fstat(rt->lock_descriptor, &st) || !S_ISREG(st.st_mode)) {
		kvsnap_close_runtime(rt);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	dl = SparkMonotonicNs() + SPARK_KV_SNAPSHOT_OPEN_WAIT_NS;
	while (flock(rt->lock_descriptor, LOCK_EX | LOCK_NB)) {
		if (errno != EWOULDBLOCK || SparkMonotonicNs() >= dl) {
			kvsnap_close_runtime(rt);
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		nanosleep(&pause, 0);
	}
	rc = kvsnap_open_pool(rt, qmax);
	if (rc == SPARK_STATUS_OK)
		rc = kvsnap_open_sync(rt);
	if (rc != SPARK_STATUS_OK) {
		kvsnap_close_runtime(rt);
		SPARK_RETURN(rc);
	}
	*out = rt;
	return SPARK_STATUS_OK;
}

static SparkStatus kvsnap_open_finish(SparkKvSnapshotStore *s, SparkKvSnapshotRuntime *rt)
{
	uint64_t qs = s->quota_bytes / SPARK_KV_SNAPSHOT_ALIGNMENT;
	uint32_t want = (uint32_t)(qs > KVSNAP_MAX_PRE_SLOTS ? KVSNAP_MAX_PRE_SLOTS : qs) + KVSNAP_EXTRA_SLOTS;
	SparkStatus rc = kvsnap_open_scan(s);
	if (rt->entry_count + KVSNAP_EXTRA_SLOTS > want)
		want = rt->entry_count + KVSNAP_EXTRA_SLOTS;
	if (rc == SPARK_STATUS_OK && rt->entry_capacity < want)
		rc = kvsnap_open_grow(rt, want);
	if (rc == SPARK_STATUS_OK)
		rc = SparkKvLedgerJoin(s->ledger, SPARK_KV_LEDGER_KIND_SNAPSHOT, s->directory, &s->ledger_slot);
	if (rc != SPARK_STATUS_OK)
		return rc;
	pthread_mutex_lock(&rt->mutex);
	kvsnap_publish_locked(s);
	pthread_mutex_unlock(&rt->mutex);
	SparkKvLedgerMakeRoom(s->ledger, s->ledger_slot, 0u, 0u,
	    kvsnap_evict_own, s, kvsnap_own_bytes, kvsnap_own_oldest);
	return pthread_create(&rt->writer, 0, kvsnap_writer_main, s)
		? SPARK_STATUS_INTERNAL_ERROR : SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotStoreOpen(
    SparkKvSnapshotStore *s,
    const char *dir,
    SparkKvLedger *lg,
    uint64_t qmax)
{
	SparkKvSnapshotRuntime *rt = 0;
	struct stat st;
	SparkStatus rc;
	if (!s || !dir || dir[0] != '/' || strlen(dir) >= SPARK_KV_SNAPSHOT_PATH_BYTES / 2u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!lg || !lg->open || !qmax)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (stat(dir, &st) || !S_ISDIR(st.st_mode))
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	memset(s, 0, sizeof(*s));
	rc = kvsnap_open_runtime(dir, qmax, &rt);
	if (rc != SPARK_STATUS_OK)
		SPARK_RETURN(rc);
	s->abi_version = SPARK_KV_SNAPSHOT_ABI_VERSION;
	s->descriptor_bytes = SPARK_KV_SNAPSHOT_STORE_BYTES;
	s->ledger = lg;
	s->ledger_slot = SPARK_KV_LEDGER_NO_SLOT;
	s->quota_bytes = lg->file->quota_bytes;
	s->queue_maximum_bytes = qmax;
	s->spare_maximum_bytes = qmax / KVSNAP_SPARE_SHARE;
	s->failure_retry_ns = SPARK_KV_SNAPSHOT_FAILURE_RETRY_NS;
	memcpy(s->directory, dir, strlen(dir) + 1u);
	s->runtime = rt;
	rc = kvsnap_open_finish(s, rt);
	if (rc != SPARK_STATUS_OK) {
		SparkKvLedgerLeave(lg, s->ledger_slot);
		kvsnap_close_runtime(rt);
		memset(s, 0, sizeof(*s));
		SPARK_RETURN(rc);
	}
	return SPARK_STATUS_OK;
}

void SparkKvSnapshotStoreClose(SparkKvSnapshotStore *s)
{
	SparkKvSnapshotRuntime *rt = s ? s->runtime : 0;
	if (!rt)
		return;
	pthread_mutex_lock(&rt->mutex);
	rt->stopping = 1u;
	pthread_cond_broadcast(&rt->wake);
	pthread_mutex_unlock(&rt->mutex);
	pthread_join(rt->writer, 0);
	pthread_mutex_lock(&rt->mutex);
	rt->jobs = rt->spare_jobs = 0;
	s->spare_bytes = rt->spare_bytes = 0u;
	kvsnap_publish_locked(s);
	pthread_mutex_unlock(&rt->mutex);
	SparkKvLedgerLeave(s->ledger, s->ledger_slot);
	kvsnap_close_runtime(rt);
	memset(s, 0, sizeof(*s));
}

SparkStatus SparkKvSnapshotStoreSample(SparkKvSnapshotStore *s, SparkKvSnapshotStore *out)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	if (!rt || !out)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&rt->mutex);
	*out = *s;
	pthread_mutex_unlock(&rt->mutex);
	out->runtime = 0;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotPrune(
    SparkKvSnapshotStore *s,
    const uint8_t *layout)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	uint32_t i, pruned = 0u;
	if (!rt || !layout)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&rt->mutex);
	for (i = 0u; i < rt->entry_capacity; i++) {
		SparkKvSnapshotIndexEntry *e = &rt->entries[i];
		if (!e->live || e->pins || !memcmp(e->key.layout_sha256, layout, SPARK_SHA256_DIGEST_BYTES))
			continue;
		s->pruned_count++;
		pruned = 1u;
		kvsnap_unlink_locked(s, i);
	}
	if (pruned)
		kvsnap_publish_locked(s);
	pthread_mutex_unlock(&rt->mutex);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotCountLayout(
    SparkKvSnapshotStore *s,
    const uint8_t *layout,
    uint64_t *match_out,
    uint64_t *foreign_out)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	uint64_t m = 0u, f = 0u;
	uint32_t i;
	if (!rt || !layout || !match_out || !foreign_out)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&rt->mutex);
	for (i = 0u; i < rt->entry_capacity; i++) {
		if (!rt->entries[i].live)
			continue;
		if (!memcmp(rt->entries[i].key.layout_sha256, layout, SPARK_SHA256_DIGEST_BYTES))
			m++;
		else
			f++;
	}
	pthread_mutex_unlock(&rt->mutex);
	*match_out = m;
	*foreign_out = f;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotBinaryDigest(
    const void *sym,
    uint8_t *digest,
    char *path,
    uint32_t cap)
{
	char hex[SPARK_SHA256_HEX_BYTES];
	Dl_info info;
	struct stat st0, st1;
	KvSnapStatKey k0, k1;
	size_t len;
	uint32_t has_st;
	SparkStatus rc;
	if (!sym || !digest || !path || !cap)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(&info, 0, sizeof(info));
	if (!dladdr(sym, &info) || !info.dli_fname || !info.dli_fname[0])
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	len = strlen(info.dli_fname);
	if (len >= cap)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(path, info.dli_fname, len + 1u);
	has_st = len < SPARK_KV_SNAPSHOT_PATH_BYTES && !stat(path, &st0) && S_ISREG(st0.st_mode);
	if (has_st) {
		k0 = kvsnap_stat_key(&st0);
		if (kvsnap_digest_lookup(path, &k0, digest))
			return SPARK_STATUS_OK;
	}
	rc = SparkSha256File(path, hex);
	if (rc != SPARK_STATUS_OK)
		SPARK_RETURN(rc);
	rc = SparkSha256HexToDigest(hex, digest);
	if (rc == SPARK_STATUS_OK && has_st && !stat(path, &st1)) {
		k1 = kvsnap_stat_key(&st1);
		if (S_ISREG(st1.st_mode) && !memcmp(&k0, &k1, sizeof(k0)))
			kvsnap_digest_store(&k0, path, len, digest);
	}
	SPARK_RETURN(rc);
}

SparkStatus SparkKvSnapshotPath(
    const SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    const SparkKvSnapshotKey *p,
    char *path,
    uint32_t cap)
{
	char lay[SPARK_SHA256_HEX_BYTES], id[SPARK_SHA256_HEX_BYTES], pid[SPARK_SHA256_HEX_BYTES];
	SparkKvSnapshotKey root;
	int32_t n;
	if (!s || !s->directory[0] || !k || !path)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!k->token_count ||
	    (k->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES && k->file_kind != SPARK_KV_SNAPSHOT_FILE_STATE))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkSha256DigestToHex(k->layout_sha256, lay);
	SparkSha256DigestToHex(k->identity_sha256, id);
	if (k->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) {
		n = snprintf(path, cap, "%s/%02" PRIx32 "/%s-%s-%" PRIu32 "%s",
		    s->directory, (uint32_t)k->identity_sha256[0], lay, id, k->token_count,
		    SPARK_KV_SNAPSHOT_STATE_SUFFIX);
	} else {
		memset(&root, 0, sizeof(root));
		if (!kvsnap_has_parent(k, p)) {
			p = &root;
		} else if (p->token_count >= k->token_count || p->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES ||
		           memcmp(p->layout_sha256, k->layout_sha256, sizeof(p->layout_sha256))) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		SparkSha256DigestToHex(p->identity_sha256, pid);
		n = snprintf(path, cap, "%s/%02" PRIx32 "/%s-%s-%" PRIu32 "-%s-%" PRIu32 "%s",
		    s->directory, (uint32_t)k->identity_sha256[0], lay, id, k->token_count,
		    pid, p->token_count, SPARK_KV_SNAPSHOT_SUFFIX);
	}
	if (n < 0 || (uint32_t)n >= cap)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotStat(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    SparkKvSnapshotFileHeader *hdr)
{
	int32_t fd;
	SparkStatus rc;
	if (!hdr)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rc = kvsnap_open_valid(s, k, hdr, &fd);
	if (rc == SPARK_STATUS_OK)
		close(fd);
	return rc;
}

SparkStatus SparkKvSnapshotParent(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    SparkKvSnapshotKey *p_out)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	uint32_t idx;
	if (!rt || !k || !p_out || k->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&rt->mutex);
	idx = kvsnap_idx_find(rt, k);
	if (idx != SPARK_KV_SNAPSHOT_NO_ENTRY)
		kvsnap_entry_parent(&rt->entries[idx], p_out);
	pthread_mutex_unlock(&rt->mutex);
	return idx != SPARK_KV_SNAPSHOT_NO_ENTRY ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
}

static uint32_t kvsnap_find_any(SparkKvSnapshotStore *s, const SparkKvSnapshotKey *k, uint32_t inc_jobs)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	KvSnapJob *job;
	uint32_t ok;
	if (!rt || !k)
		return 0u;
	pthread_mutex_lock(&rt->mutex);
	ok = kvsnap_idx_find(rt, k) != SPARK_KV_SNAPSHOT_NO_ENTRY;
	for (job = inc_jobs ? rt->jobs : 0; !ok && job; job = job->next)
		ok = !memcmp(&job->key, k, sizeof(*k));
	pthread_mutex_unlock(&rt->mutex);
	return ok;
}

uint32_t SparkKvSnapshotContains(SparkKvSnapshotStore *s, const SparkKvSnapshotKey *k)
{
	return kvsnap_find_any(s, k, 1u);
}

uint32_t SparkKvSnapshotStored(SparkKvSnapshotStore *s, const SparkKvSnapshotKey *k)
{
	return kvsnap_find_any(s, k, 0u);
}

SparkStatus SparkKvSnapshotRemove(SparkKvSnapshotStore *s, const SparkKvSnapshotKey *k)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	SparkStatus rc = SPARK_STATUS_NOT_FOUND;
	uint32_t idx;
	if (!rt || !k)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&rt->mutex);
	idx = kvsnap_idx_find(rt, k);
	if (idx != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (rt->entries[idx].pins) {
			rc = SPARK_STATUS_BUSY;
		} else {
			kvsnap_unlink_locked(s, idx);
			kvsnap_publish_locked(s);
			rc = SPARK_STATUS_OK;
		}
	}
	pthread_mutex_unlock(&rt->mutex);
	return rc;
}

static SparkStatus kvsnap_gate_key_locked(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    uint64_t fbytes,
    uint64_t sec,
    uint32_t chk_q)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	KvSnapJob *job = rt->jobs;
	while (job && memcmp(&job->key, k, sizeof(*k)))
		job = job->next;
	if (kvsnap_in_backoff(s))
		return s->failed_status;
	if (job)
		return SPARK_STATUS_PENDING;
	if (kvsnap_idx_find(rt, k) != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		s->duplicate_count++;
		kvsnap_idx_touch(s, k, sec);
		return SPARK_STATUS_DUPLICATE;
	}
	if (fbytes > s->ledger->file->quota_bytes)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	if (chk_q && (s->queued_bytes > s->queue_maximum_bytes ||
	              fbytes > s->queue_maximum_bytes - s->queued_bytes)) {
		s->queue_full_count++;
		return SPARK_STATUS_BUSY;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotWrite(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    const SparkKvSnapshotKey *p,
    const SparkKvSnapshotSegment *segs,
    uint32_t count)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	uint64_t bytes[SPARK_KV_SNAPSHOT_MAX_SEGMENTS], fbytes = 0u, now;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	SparkStatus rc;
	uint32_t i;
	if (!rt || !segs || !count || count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rc = SparkKvSnapshotPath(s, k, p, path, sizeof(path));
	if (rc != SPARK_STATUS_OK)
		SPARK_RETURN(rc);
	for (i = 0u; i < count; i++)
		bytes[i] = segs[i].bytes;
	rc = kvsnap_file_bytes(bytes, count, &fbytes);
	if (rc != SPARK_STATUS_OK)
		SPARK_RETURN(rc);
	now = kvsnap_wall_sec();
	pthread_mutex_lock(&rt->mutex);
	rc = kvsnap_gate_key_locked(s, k, fbytes, now, 0u);
	pthread_mutex_unlock(&rt->mutex);
	if (rc == SPARK_STATUS_DUPLICATE)
		return SPARK_STATUS_OK;
	if (rc == SPARK_STATUS_PENDING)
		return rc;
	if (rc != SPARK_STATUS_OK)
		SPARK_RETURN(rc);
	KvSnapStoreArgs args = {k, p, segs, count, 0u, now};
	return kvsnap_commit_file(s, &args);
}

static SparkStatus kvsnap_plan_totals(
    const SparkKvSnapshotStore *s,
    const SparkKvSnapshotWritePlan *pl,
    uint64_t *fb_out,
    uint64_t *pay_out)
{
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint64_t pay = 0u;
	uint32_t i;
	SparkStatus rc;
	if (!pl || !pl->kinds || !pl->bytes)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!pl->segment_count || pl->segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rc = SparkKvSnapshotPath(s, pl->key, pl->parent, path, sizeof(path));
	if (rc == SPARK_STATUS_OK)
		rc = kvsnap_file_bytes(pl->bytes, pl->segment_count, fb_out);
	if (rc != SPARK_STATUS_OK)
		SPARK_RETURN(rc);
	for (i = 0u; i < pl->segment_count; i++) {
		if (!pl->kinds[i] || pl->bytes[i] > UINT64_MAX - pay)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		pay += pl->bytes[i];
	}
	*pay_out = pay;
	return SPARK_STATUS_OK;
}

static void kvsnap_fill_job(
    SparkKvSnapshotStore *s,
    KvSnapJob *job,
    const SparkKvSnapshotWritePlan *pl,
    uint64_t fbytes,
    uint64_t sec)
{
	SparkKvSnapshotRuntime *rt = kvsnap_rt(s);
	KvSnapJob **tail = &rt->jobs;
	uint8_t *cur = rt->slab_base + job->slab_offset;
	uint32_t i;
	job->ready = 0u;
	memset(job->segments, 0, sizeof(job->segments));
	job->key = *pl->key;
	memset(&job->parent, 0, sizeof(job->parent));
	if (kvsnap_has_parent(pl->key, pl->parent))
		job->parent = *pl->parent;
	job->segment_count = pl->segment_count;
	job->file_bytes = fbytes;
	job->used_seconds = sec;
	for (i = 0u; i < pl->segment_count; i++) {
		job->segments[i] = (SparkKvSnapshotSegment){pl->kinds[i], 0u, pl->bytes[i], cur};
		cur += pl->bytes[i];
	}
	job->next = 0;
	while (*tail)
		tail = &(*tail)->next;
	*tail = job;
	s->queued_count++;
	s->queued_bytes += fbytes;
}

SparkStatus SparkKvWriteBegin(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotWritePlan *pl,
    SparkKvSnapshotWriteTicket *tk)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	KvSnapJob *job = 0;
	uint64_t fbytes = 0u, pay = 0u, now, sec;
	SparkStatus rc;
	if (tk)
		memset(tk, 0, sizeof(*tk));
	if (!rt || !tk)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rc = kvsnap_plan_totals(s, pl, &fbytes, &pay);
	if (rc != SPARK_STATUS_OK)
		SPARK_RETURN(rc);
	now = kvsnap_wall_sec();
	sec = (!pl->used_seconds || pl->used_seconds > now) ? now : pl->used_seconds;
	pthread_mutex_lock(&rt->mutex);
	rc = kvsnap_gate_key_locked(s, pl->key, fbytes, sec, 1u);
	if (rc == SPARK_STATUS_OK) {
		job = kvsnap_job_take(s, rt, pay);
		if (!job)
			rc = SPARK_STATUS_CAPACITY_EXCEEDED;
		else
			kvsnap_fill_job(s, job, pl, fbytes, sec);
	}
	pthread_mutex_unlock(&rt->mutex);
	if (rc != SPARK_STATUS_OK)
		return rc;
	tk->key = *pl->key;
	tk->parent = job->parent;
	tk->segment_count = pl->segment_count;
	tk->file_bytes = fbytes;
	memcpy(tk->segments, job->segments, sizeof(job->segments));
	tk->job = job;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotWriteCommit(SparkKvSnapshotStore *s, SparkKvSnapshotWriteTicket *tk)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	if (!rt || !tk || !tk->job)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&rt->mutex);
	((KvSnapJob *)tk->job)->ready = 1u;
	pthread_cond_signal(&rt->wake);
	pthread_mutex_unlock(&rt->mutex);
	memset(tk, 0, sizeof(*tk));
	return SPARK_STATUS_OK;
}

uint32_t SparkKvTakeFailed(
    SparkKvSnapshotStore *s,
    SparkKvSnapshotKey *keys,
    SparkStatus *sts,
    uint32_t cap,
    uint32_t *lost_out)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	uint32_t cnt = 0u;
	if (lost_out)
		*lost_out = 0u;
	if (!rt || !keys || !sts || !cap)
		return 0u;
	pthread_mutex_lock(&rt->mutex);
	if (!kvsnap_in_backoff(s)) {
		size_t rem;
		cnt = rt->failed_key_count < cap ? rt->failed_key_count : cap;
		rem = (size_t)(rt->failed_key_count - cnt);
		memcpy(keys, rt->failed_keys, cnt * sizeof(*keys));
		memcpy(sts, rt->failed_key_status, cnt * sizeof(*sts));
		memmove(rt->failed_keys, rt->failed_keys + cnt, rem * sizeof(*keys));
		memmove(rt->failed_key_status, rt->failed_key_status + cnt, rem * sizeof(*sts));
		rt->failed_key_count -= cnt;
		if (lost_out && !rt->failed_key_count) {
			*lost_out = rt->failed_keys_lost;
			rt->failed_keys_lost = 0u;
		}
	}
	pthread_mutex_unlock(&rt->mutex);
	return cnt;
}

void SparkKvSnapshotWriteCancel(SparkKvSnapshotStore *s, SparkKvSnapshotWriteTicket *tk)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	if (!rt || !tk || !tk->job)
		return;
	pthread_mutex_lock(&rt->mutex);
	kvsnap_unlink_job(s, tk->job);
	kvsnap_recycle_job(s, tk->job);
	pthread_mutex_unlock(&rt->mutex);
	memset(tk, 0, sizeof(*tk));
}

SparkStatus SparkKvSnapshotFlush(SparkKvSnapshotStore *s)
{
	SparkKvSnapshotRuntime *rt = kvsnap_valid_rt(s);
	if (!rt)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&rt->mutex);
	while (rt->writing || kvsnap_next_ready(rt))
		pthread_cond_wait(&rt->idle, &rt->mutex);
	pthread_mutex_unlock(&rt->mutex);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotSyncDisk(SparkKvSnapshotStore *s)
{
	SparkStatus rc = SPARK_STATUS_OK;
	int32_t fd;
	if (!kvsnap_valid_rt(s))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	fd = open(s->directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (fd < 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
#if defined(__linux__)
	if (syncfs(fd))
		rc = SPARK_STATUS_IO_ERROR;
#else
	sync();
#endif
	close(fd);
	SPARK_RETURN(rc);
}

static SparkStatus kvsnap_read_one(
    int32_t fd,
    const SparkKvSnapshotFileSegment *fs,
    SparkKvSnapshotSegment *out)
{
	uint8_t dig[SPARK_SHA256_DIGEST_BYTES];
	SparkStatus rc;
	if (out->kind != fs->kind)
		return SPARK_STATUS_VALIDATION_FAILED;
	if (out->bytes < fs->bytes || (fs->bytes && !out->data))
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	rc = kvsnap_xfer_exact(fd, out->data, fs->bytes, fs->offset, 0u);
	if (rc != SPARK_STATUS_OK)
		return rc;
	kvsnap_buf_digest(out->data, fs->bytes, dig);
	if (memcmp(dig, fs->sha256, sizeof(dig)))
		return SPARK_STATUS_HASH_MISMATCH;
	out->bytes = fs->bytes;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotRead(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    SparkKvSnapshotSegment *segs,
    uint32_t count)
{
	SparkKvSnapshotFileHeader hdr;
	uint64_t t0 = SparkMonotonicNs(), bytes = 0u;
	SparkStatus rc;
	uint32_t i;
	int32_t fd;
	if (!segs || !count || count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rc = kvsnap_open_valid(s, k, &hdr, &fd);
	if (rc != SPARK_STATUS_OK)
		return rc;
	if (hdr.segment_count != count)
		rc = SPARK_STATUS_VALIDATION_FAILED;
	for (i = 0u; rc == SPARK_STATUS_OK && i < count; i++) {
		rc = kvsnap_read_one(fd, &hdr.segments[i], &segs[i]);
		if (rc == SPARK_STATUS_OK)
			bytes += segs[i].bytes;
	}
	close(fd);
	if (rc == SPARK_STATUS_HASH_MISMATCH)
		kvsnap_discard(s, k);
	if (rc != SPARK_STATUS_OK)
		return rc;
	kvsnap_record_read(s, k, bytes, t0);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvReadSegment(
    SparkKvSnapshotStore *s,
    const SparkKvSnapshotKey *k,
    const SparkKvSnapshotSegmentRead *req)
{
	SparkKvSnapshotFileHeader hdr;
	uint64_t t0 = SparkMonotonicNs();
	SparkStatus rc;
	int32_t fd;
	if (!req || !req->bytes_out || req->segment_index >= SPARK_KV_SNAPSHOT_MAX_SEGMENTS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*req->bytes_out = 0u;
	rc = kvsnap_open_valid(s, k, &hdr, &fd);
	if (rc != SPARK_STATUS_OK)
		return rc;
	if (req->segment_index >= hdr.segment_count) {
		close(fd);
		return SPARK_STATUS_NOT_FOUND;
	}
	SparkKvSnapshotSegment seg = {req->kind, 0u, req->capacity, req->data};
	rc = kvsnap_read_one(fd, &hdr.segments[req->segment_index], &seg);
	close(fd);
	if (rc == SPARK_STATUS_HASH_MISMATCH)
		kvsnap_discard(s, k);
	if (rc != SPARK_STATUS_OK)
		return rc;
	*req->bytes_out = seg.bytes;
	kvsnap_record_read(s, k, seg.bytes, t0);
	return SPARK_STATUS_OK;
}
