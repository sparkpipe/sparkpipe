#include "kv_snapshot_scan.h"

static uint32_t kvsnap_lock_within(int32_t descriptor, uint64_t wait_ns)
{
	const struct timespec pause = {0, 5000000};
	uint64_t deadline = SparkMonotonicNs() + wait_ns;
	while (flock(descriptor, LOCK_EX | LOCK_NB) != 0) {
		if (errno != EWOULDBLOCK || SparkMonotonicNs() >= deadline) {
			return 1u;
		}
		(void)nanosleep(&pause, 0);
	}
	return 0u;
}

static SparkStatus kvsnap_open_runtime(
    const char *directory,
    uint64_t queue_maximum_bytes,
    SparkKvSnapshotRuntime **runtime_out)
{
	SparkKvSnapshotRuntime *runtime;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	struct stat lock_info;
	SparkStatus status;
	*runtime_out = 0;
	runtime = (SparkKvSnapshotRuntime *)calloc(1u, sizeof(*runtime));
	if (runtime == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	runtime->lock_descriptor = -1;
	runtime->free_head = SPARK_KV_SNAPSHOT_NO_ENTRY;
	runtime->lru_head = SPARK_KV_SNAPSHOT_NO_ENTRY;
	runtime->lru_tail = SPARK_KV_SNAPSHOT_NO_ENTRY;
	(void)snprintf(path, sizeof(path), "%s/%s", directory, SPARK_KV_SNAPSHOT_LOCK_NAME);
	runtime->lock_descriptor = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
	if (runtime->lock_descriptor < 0 ||
	    fstat(runtime->lock_descriptor, &lock_info) != 0 ||
	    !S_ISREG(lock_info.st_mode)) {
		kvsnap_close_runtime(runtime);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (kvsnap_lock_within(runtime->lock_descriptor, SPARK_KV_SNAPSHOT_OPEN_WAIT_NS) != 0u) {
		kvsnap_close_runtime(runtime);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	status = kvsnap_open_pool(runtime, queue_maximum_bytes);
	if (status == SPARK_STATUS_OK) {
		status = kvsnap_open_sync(runtime);
	}
	if (status != SPARK_STATUS_OK) {
		kvsnap_close_runtime(runtime);
		SPARK_RETURN(status);
	}
	*runtime_out = runtime;
	return SPARK_STATUS_OK;
}

static uint32_t kvsnap_valid_open_args(
    const SparkKvSnapshotStore *store,
    const char *directory,
    const SparkKvLedger *ledger,
    uint64_t queue_maximum_bytes)
{
	if (store == 0 || directory == 0 || directory[0] != '/') {
		return 0u;
	}
	if (ledger == 0 || ledger->open == 0u || queue_maximum_bytes == 0u) {
		return 0u;
	}
	return strlen(directory) < SPARK_KV_SNAPSHOT_PATH_BYTES / 2u ? 1u : 0u;
}

SparkStatus SparkKvSnapshotStoreOpen(
    SparkKvSnapshotStore *store,
    const char *directory,
    SparkKvLedger *ledger,
    uint64_t queue_maximum_bytes)
{
	SparkKvSnapshotRuntime *runtime = 0;
	struct stat info;
	SparkStatus status;
	if (kvsnap_valid_open_args(store, directory, ledger, queue_maximum_bytes) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (stat(directory, &info) != 0 || !S_ISDIR(info.st_mode)) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	memset(store, 0, sizeof(*store));
	status = kvsnap_open_runtime(directory, queue_maximum_bytes, &runtime);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	store->abi_version = SPARK_KV_SNAPSHOT_ABI_VERSION;
	store->descriptor_bytes = SPARK_KV_SNAPSHOT_STORE_BYTES;
	store->ledger = ledger;
	store->ledger_slot = SPARK_KV_LEDGER_NO_SLOT;
	store->quota_bytes = ledger->file->quota_bytes;
	store->queue_maximum_bytes = queue_maximum_bytes;
	store->spare_maximum_bytes = queue_maximum_bytes / KVSNAP_SPARE_SHARE;
	store->failure_retry_ns = SPARK_KV_SNAPSHOT_FAILURE_RETRY_NS;
	memcpy(store->directory, directory, strlen(directory) + 1u);
	store->runtime = runtime;
	status = kvsnap_open_scan(store);
	if (status == SPARK_STATUS_OK) {
		status = kvsnap_open_reserve(store);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkKvLedgerJoin(
		    ledger, SPARK_KV_LEDGER_KIND_SNAPSHOT, directory, &store->ledger_slot);
	}
	if (status == SPARK_STATUS_OK) {
		pthread_mutex_lock(&runtime->mutex);
		kvsnap_publish_locked(store);
		pthread_mutex_unlock(&runtime->mutex);
		(void)SparkKvLedgerMakeRoom(
		    ledger, store->ledger_slot, 0u, 0u,
		    kvsnap_evict_own, store, kvsnap_own_bytes, kvsnap_own_oldest);
		if (pthread_create(&runtime->writer, 0, kvsnap_writer_main, store) != 0) {
			status = SPARK_STATUS_INTERNAL_ERROR;
		}
	}
	if (status != SPARK_STATUS_OK) {
		SparkKvLedgerLeave(ledger, store->ledger_slot);
		kvsnap_close_runtime(runtime);
		memset(store, 0, sizeof(*store));
		SPARK_RETURN(status);
	}
	return SPARK_STATUS_OK;
}

void SparkKvSnapshotStoreClose(SparkKvSnapshotStore *store)
{
	SparkKvSnapshotRuntime *runtime;
	if (store == 0 || store->runtime == 0) {
		return;
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	runtime->stopping = 1u;
	pthread_cond_broadcast(&runtime->wake);
	pthread_mutex_unlock(&runtime->mutex);
	(void)pthread_join(runtime->writer, 0);
	pthread_mutex_lock(&runtime->mutex);
	runtime->jobs = 0;
	runtime->spare_jobs = 0;
	runtime->spare_bytes = 0u;
	store->spare_bytes = 0u;
	kvsnap_publish_locked(store);
	pthread_mutex_unlock(&runtime->mutex);
	SparkKvLedgerLeave(store->ledger, store->ledger_slot);
	kvsnap_close_runtime(runtime);
	memset(store, 0, sizeof(*store));
}

SparkStatus SparkKvSnapshotStoreSample(SparkKvSnapshotStore *store, SparkKvSnapshotStore *sample)
{
	SparkKvSnapshotRuntime *runtime;
	if (kvsnap_store_valid(store) == 0u || sample == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	*sample = *store;
	pthread_mutex_unlock(&runtime->mutex);
	sample->runtime = 0;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotPrune(
    SparkKvSnapshotStore *store,
    const uint8_t layout_sha256[SPARK_SHA256_DIGEST_BYTES])
{
	SparkKvSnapshotRuntime *runtime;
	uint32_t index;
	uint32_t pruned = 0u;
	if (kvsnap_store_valid(store) == 0u || layout_sha256 == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	for (index = 0u; index < runtime->entry_capacity; index++) {
		if (runtime->entries[index].live == 0u || runtime->entries[index].pins != 0u) {
			continue;
		}
		if (memcmp(runtime->entries[index].key.layout_sha256,
		           layout_sha256, SPARK_SHA256_DIGEST_BYTES) == 0) {
			continue;
		}
		store->pruned_count++;
		pruned++;
		kvsnap_unlink_locked(store, index);
	}
	if (pruned != 0u) {
		kvsnap_publish_locked(store);
	}
	pthread_mutex_unlock(&runtime->mutex);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotCountLayout(
    SparkKvSnapshotStore *store,
    const uint8_t layout_sha256[SPARK_SHA256_DIGEST_BYTES],
    uint64_t *matching_files,
    uint64_t *foreign_files)
{
	SparkKvSnapshotRuntime *runtime;
	uint64_t matching = 0u;
	uint64_t foreign = 0u;
	uint32_t index;
	if (kvsnap_store_valid(store) == 0u || layout_sha256 == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (matching_files == 0 || foreign_files == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	for (index = 0u; index < runtime->entry_capacity; index++) {
		if (runtime->entries[index].live == 0u) {
			continue;
		}
		if (memcmp(runtime->entries[index].key.layout_sha256,
		           layout_sha256, SPARK_SHA256_DIGEST_BYTES) == 0) {
			matching++;
		} else {
			foreign++;
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	*matching_files = matching;
	*foreign_files = foreign;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotBinaryDigest(
    const void *symbol,
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES],
    char *path,
    uint32_t path_capacity)
{
	char hex[SPARK_SHA256_HEX_BYTES];
	Dl_info info;
	struct stat before;
	struct stat after;
	KvSnapDigestEntry meta;
	KvSnapDigestEntry after_meta;
	size_t length;
	uint32_t have_stat;
	SparkStatus status;
	if (symbol == 0 || digest == 0 || path == 0 || path_capacity == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(&info, 0, sizeof(info));
	if (dladdr(symbol, &info) == 0 || info.dli_fname == 0 || info.dli_fname[0] == '\0') {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	length = strlen(info.dli_fname);
	if (length >= path_capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	memcpy(path, info.dli_fname, length + 1u);
	memset(&meta, 0, sizeof(meta));
	have_stat = (length < sizeof(meta.path) && stat(path, &before) == 0 && S_ISREG(before.st_mode))
		? 1u : 0u;
	if (have_stat != 0u) {
		kvsnap_stat_meta(&before, &meta);
		if (kvsnap_digest_lookup(path, &meta, digest) != 0u) {
			return SPARK_STATUS_OK;
		}
	}
	status = SparkSha256File(path, hex);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = SparkSha256HexToDigest(hex, digest);
	if (status == SPARK_STATUS_OK && have_stat != 0u &&
	    stat(path, &after) == 0 && S_ISREG(after.st_mode)) {
		memset(&after_meta, 0, sizeof(after_meta));
		kvsnap_stat_meta(&after, &after_meta);
		if (kvsnap_meta_same(&meta, &after_meta) != 0u) {
			kvsnap_digest_store(&meta, path, length, digest);
		}
	}
	SPARK_RETURN(status);
}

static uint32_t kvsnap_valid_path_args(
    const SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    const char *path)
{
	if (store == 0 || store->directory[0] == '\0' || key == 0 || path == 0) {
		return 0u;
	}
	if (key->token_count == 0u) {
		return 0u;
	}
	return (key->file_kind == SPARK_KV_SNAPSHOT_FILE_PAGES ||
	        key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) ? 1u : 0u;
}

SparkStatus SparkKvSnapshotPath(
    const SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    const SparkKvSnapshotKey *parent,
    char *path,
    uint32_t path_capacity)
{
	char layout[SPARK_SHA256_HEX_BYTES];
	char identity[SPARK_SHA256_HEX_BYTES];
	char parent_identity[SPARK_SHA256_HEX_BYTES];
	SparkKvSnapshotKey root;
	int32_t written;
	if (kvsnap_valid_path_args(store, key, path) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkSha256DigestToHex(key->layout_sha256, layout);
	SparkSha256DigestToHex(key->identity_sha256, identity);
	if (key->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) {
		written = snprintf(
		    path, path_capacity, "%s/%02" PRIx32 "/%s-%s-%" PRIu32 "%s",
		    store->directory, (uint32_t)key->identity_sha256[0],
		    layout, identity, key->token_count, SPARK_KV_SNAPSHOT_STATE_SUFFIX);
	} else {
		memset(&root, 0, sizeof(root));
		if (kvsnap_has_parent(key, parent) == 0u) {
			parent = &root;
		} else if (parent->token_count >= key->token_count ||
		           parent->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES ||
		           memcmp(parent->layout_sha256, key->layout_sha256,
		                  sizeof(parent->layout_sha256)) != 0) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		SparkSha256DigestToHex(parent->identity_sha256, parent_identity);
		written = snprintf(
		    path, path_capacity, "%s/%02" PRIx32 "/%s-%s-%" PRIu32 "-%s-%" PRIu32 "%s",
		    store->directory, (uint32_t)key->identity_sha256[0],
		    layout, identity, key->token_count, parent_identity,
		    parent->token_count, SPARK_KV_SNAPSHOT_SUFFIX);
	}
	if (written < 0 || (uint32_t)written >= path_capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotStat(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    SparkKvSnapshotFileHeader *header)
{
	SparkStatus status;
	int32_t descriptor;
	if (header == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvsnap_open_valid(store, key, header, &descriptor, 1u);
	if (status == SPARK_STATUS_OK) {
		(void)close(descriptor);
	}
	return status;
}

SparkStatus SparkKvSnapshotParent(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    SparkKvSnapshotKey *parent_out)
{
	SparkKvSnapshotRuntime *runtime;
	uint32_t index;
	if (kvsnap_store_valid(store) == 0u || key == 0 || parent_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (key->file_kind != SPARK_KV_SNAPSHOT_FILE_PAGES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	index = kvsnap_idx_find(runtime, key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		kvsnap_entry_parent(&runtime->entries[index], parent_out);
	}
	pthread_mutex_unlock(&runtime->mutex);
	return index != SPARK_KV_SNAPSHOT_NO_ENTRY ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
}

uint32_t SparkKvSnapshotContains(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key)
{
	SparkKvSnapshotRuntime *runtime;
	KvSnapJob *job;
	uint32_t found;
	if (kvsnap_store_valid(store) == 0u || key == 0) {
		return 0u;
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	found = kvsnap_idx_find(runtime, key) != SPARK_KV_SNAPSHOT_NO_ENTRY ? 1u : 0u;
	for (job = runtime->jobs; found == 0u && job != 0; job = job->next) {
		found = memcmp(&job->key, key, sizeof(*key)) == 0 ? 1u : 0u;
	}
	pthread_mutex_unlock(&runtime->mutex);
	return found;
}

uint32_t SparkKvSnapshotStored(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key)
{
	SparkKvSnapshotRuntime *runtime;
	uint32_t found;
	if (kvsnap_store_valid(store) == 0u || key == 0) {
		return 0u;
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	found = kvsnap_idx_find(runtime, key) != SPARK_KV_SNAPSHOT_NO_ENTRY ? 1u : 0u;
	pthread_mutex_unlock(&runtime->mutex);
	return found;
}

SparkStatus SparkKvSnapshotRemove(SparkKvSnapshotStore *store, const SparkKvSnapshotKey *key)
{
	SparkKvSnapshotRuntime *runtime;
	SparkStatus status = SPARK_STATUS_NOT_FOUND;
	uint32_t index;
	if (kvsnap_store_valid(store) == 0u || key == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	index = kvsnap_idx_find(runtime, key);
	if (index != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		if (runtime->entries[index].pins != 0u) {
			status = SPARK_STATUS_BUSY;
		} else {
			kvsnap_unlink_locked(store, index);
			kvsnap_publish_locked(store);
			status = SPARK_STATUS_OK;
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	return status;
}

static SparkStatus kvsnap_gate_key_locked(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    uint64_t file_bytes,
    uint64_t used_seconds,
    uint32_t check_queue)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	KvSnapJob *job = runtime->jobs;
	while (job != 0 && memcmp(&job->key, key, sizeof(*key)) != 0) {
		job = job->next;
	}
	if (kvsnap_fail_gate(store) != SPARK_STATUS_OK) {
		return store->failed_status;
	}
	if (job != 0) {
		return SPARK_STATUS_PENDING;
	}
	if (kvsnap_idx_find(runtime, key) != SPARK_KV_SNAPSHOT_NO_ENTRY) {
		store->duplicate_count++;
		kvsnap_idx_touch(store, key, used_seconds);
		return SPARK_STATUS_DUPLICATE;
	}
	if (file_bytes > kvsnap_quota_bytes(store)) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if (check_queue != 0u &&
	    (store->queued_bytes > store->queue_maximum_bytes ||
	     file_bytes > store->queue_maximum_bytes - store->queued_bytes)) {
		store->queue_full_count++;
		return SPARK_STATUS_BUSY;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotWrite(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    const SparkKvSnapshotKey *parent,
    const SparkKvSnapshotSegment *segments,
    uint32_t segment_count)
{
	SparkKvSnapshotRuntime *runtime;
	uint64_t bytes[SPARK_KV_SNAPSHOT_MAX_SEGMENTS];
	uint64_t file_bytes = 0u;
	uint64_t now_sec;
	SparkStatus status;
	uint32_t index;
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	KvSnapStoreArgs args;
	if (kvsnap_store_valid(store) == 0u || segments == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (segment_count == 0u || segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = SparkKvSnapshotPath(store, key, parent, path, sizeof(path));
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	for (index = 0u; index < segment_count; index++) {
		bytes[index] = segments[index].bytes;
	}
	status = kvsnap_file_bytes(bytes, segment_count, &file_bytes);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	now_sec = kvsnap_wall_sec();
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	status = kvsnap_gate_key_locked(store, key, file_bytes, now_sec, 0u);
	pthread_mutex_unlock(&runtime->mutex);
	if (status == SPARK_STATUS_DUPLICATE) {
		return SPARK_STATUS_OK;
	}
	if (status == SPARK_STATUS_PENDING) {
		return status;
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	args = (KvSnapStoreArgs){
	    .key = key,
	    .parent = parent,
	    .segments = segments,
	    .segment_count = segment_count,
	    .used_seconds = now_sec,
	};
	return kvsnap_commit_file(store, &args);
}

static SparkStatus kvsnap_plan_totals(
    const SparkKvSnapshotStore *store,
    const SparkKvSnapshotWritePlan *plan,
    uint64_t *file_bytes_out,
    uint64_t *payload_out)
{
	char path[SPARK_KV_SNAPSHOT_PATH_BYTES];
	uint64_t payload = 0u;
	uint32_t index;
	SparkStatus status;
	if (plan == 0 || plan->kinds == 0 || plan->bytes == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (plan->segment_count == 0u || plan->segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = SparkKvSnapshotPath(store, plan->key, plan->parent, path, sizeof(path));
	if (status == SPARK_STATUS_OK) {
		status = kvsnap_file_bytes(plan->bytes, plan->segment_count, file_bytes_out);
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	for (index = 0u; index < plan->segment_count; index++) {
		if (plan->kinds[index] == 0u || plan->bytes[index] > UINT64_MAX - payload) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		payload += plan->bytes[index];
	}
	*payload_out = payload;
	return SPARK_STATUS_OK;
}

static void kvsnap_fill_job(
    SparkKvSnapshotStore *store,
    KvSnapJob *job,
    const SparkKvSnapshotWritePlan *plan,
    uint64_t file_bytes,
    uint64_t used_seconds)
{
	SparkKvSnapshotRuntime *runtime = kvsnap_rt(store);
	KvSnapJob **tail = &runtime->jobs;
	uint8_t *cursor = runtime->slab_base + job->slab_offset;
	uint32_t index;
	job->ready = 0u;
	memset(job->segments, 0, sizeof(job->segments));
	job->key = *plan->key;
	memset(&job->parent, 0, sizeof(job->parent));
	if (kvsnap_has_parent(plan->key, plan->parent) != 0u) {
		job->parent = *plan->parent;
	}
	job->segment_count = plan->segment_count;
	job->file_bytes = file_bytes;
	job->used_seconds = used_seconds;
	for (index = 0u; index < plan->segment_count; index++) {
		job->segments[index] = (SparkKvSnapshotSegment){
		    .kind = plan->kinds[index],
		    .bytes = plan->bytes[index],
		    .data = cursor,
		};
		cursor += plan->bytes[index];
	}
	job->next = 0;
	while (*tail != 0) {
		tail = &(*tail)->next;
	}
	*tail = job;
	store->queued_count++;
	store->queued_bytes += file_bytes;
}

SparkStatus SparkKvWriteBegin(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotWritePlan *plan,
    SparkKvSnapshotWriteTicket *ticket)
{
	SparkKvSnapshotRuntime *runtime;
	KvSnapJob *job = 0;
	uint64_t file_bytes = 0u;
	uint64_t payload = 0u;
	uint64_t now_sec;
	uint64_t used_sec;
	SparkStatus status;
	if (ticket != 0) {
		memset(ticket, 0, sizeof(*ticket));
	}
	if (kvsnap_store_valid(store) == 0u || ticket == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvsnap_plan_totals(store, plan, &file_bytes, &payload);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	now_sec = kvsnap_wall_sec();
	used_sec = (plan->used_seconds == 0u || plan->used_seconds > now_sec)
		? now_sec : plan->used_seconds;
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	status = kvsnap_gate_key_locked(store, plan->key, file_bytes, used_sec, 1u);
	if (status == SPARK_STATUS_OK) {
		job = kvsnap_job_take(store, runtime, payload);
		if (job == 0) {
			status = SPARK_STATUS_CAPACITY_EXCEEDED;
		} else {
			kvsnap_fill_job(store, job, plan, file_bytes, used_sec);
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	ticket->key = *plan->key;
	ticket->parent = job->parent;
	ticket->segment_count = plan->segment_count;
	ticket->file_bytes = file_bytes;
	memcpy(ticket->segments, job->segments, sizeof(job->segments));
	ticket->job = job;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotWriteCommit(
    SparkKvSnapshotStore *store,
    SparkKvSnapshotWriteTicket *ticket)
{
	SparkKvSnapshotRuntime *runtime;
	KvSnapJob *job;
	if (kvsnap_store_valid(store) == 0u || ticket == 0 || ticket->job == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	runtime = kvsnap_rt(store);
	job = (KvSnapJob *)ticket->job;
	pthread_mutex_lock(&runtime->mutex);
	job->ready = 1u;
	pthread_cond_signal(&runtime->wake);
	pthread_mutex_unlock(&runtime->mutex);
	memset(ticket, 0, sizeof(*ticket));
	return SPARK_STATUS_OK;
}

uint32_t SparkKvTakeFailed(
    SparkKvSnapshotStore *store,
    SparkKvSnapshotKey *keys,
    SparkStatus *statuses,
    uint32_t capacity,
    uint32_t *lost_out)
{
	SparkKvSnapshotRuntime *runtime;
	uint32_t count = 0u;
	if (lost_out != 0) {
		*lost_out = 0u;
	}
	if (kvsnap_store_valid(store) == 0u || keys == 0 || statuses == 0 || capacity == 0u) {
		return 0u;
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	if (kvsnap_fail_gate(store) == SPARK_STATUS_OK) {
		size_t rem;
		count = runtime->failed_key_count < capacity ? runtime->failed_key_count : capacity;
		rem = (size_t)(runtime->failed_key_count - count);
		memcpy(keys, runtime->failed_keys, (size_t)count * sizeof(*keys));
		memcpy(statuses, runtime->failed_key_status, (size_t)count * sizeof(*statuses));
		memmove(runtime->failed_keys, runtime->failed_keys + count, rem * sizeof(*keys));
		memmove(
		    runtime->failed_key_status,
		    runtime->failed_key_status + count,
		    rem * sizeof(*statuses));
		runtime->failed_key_count -= count;
		if (lost_out != 0 && runtime->failed_key_count == 0u) {
			*lost_out = runtime->failed_keys_lost;
			runtime->failed_keys_lost = 0u;
		}
	}
	pthread_mutex_unlock(&runtime->mutex);
	return count;
}

void SparkKvSnapshotWriteCancel(SparkKvSnapshotStore *store, SparkKvSnapshotWriteTicket *ticket)
{
	SparkKvSnapshotRuntime *runtime;
	if (kvsnap_store_valid(store) == 0u || ticket == 0 || ticket->job == 0) {
		return;
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	kvsnap_unlink_job(store, (KvSnapJob *)ticket->job);
	kvsnap_recycle_job(store, (KvSnapJob *)ticket->job);
	pthread_mutex_unlock(&runtime->mutex);
	memset(ticket, 0, sizeof(*ticket));
}

SparkStatus SparkKvSnapshotFlush(SparkKvSnapshotStore *store)
{
	SparkKvSnapshotRuntime *runtime;
	if (kvsnap_store_valid(store) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	runtime = kvsnap_rt(store);
	pthread_mutex_lock(&runtime->mutex);
	while (runtime->writing != 0u || kvsnap_next_ready(runtime) != 0) {
		pthread_cond_wait(&runtime->idle, &runtime->mutex);
	}
	pthread_mutex_unlock(&runtime->mutex);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotSyncDisk(SparkKvSnapshotStore *store)
{
	SparkStatus status = SPARK_STATUS_OK;
	int32_t descriptor;
	if (kvsnap_store_valid(store) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	descriptor = open(store->directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (descriptor < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
#if defined(__linux__)
	if (syncfs(descriptor) != 0) {
		fprintf(stderr, "KV-SNAPSHOT disk sync of %s failed errno=%" PRId32 " (%s)\n",
		    store->directory, (int32_t)errno, strerror(errno));
		status = SPARK_STATUS_IO_ERROR;
	}
#else
	sync();
#endif
	(void)close(descriptor);
	SPARK_RETURN(status);
}

static SparkStatus kvsnap_read_one(
    int32_t descriptor,
    const SparkKvSnapshotFileSegment *file_seg,
    SparkKvSnapshotSegment *out_seg)
{
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	SparkStatus status;
	if (out_seg->kind != file_seg->kind) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	if (out_seg->bytes < file_seg->bytes || (file_seg->bytes != 0u && out_seg->data == 0)) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	status = kvsnap_read_exact(descriptor, out_seg->data, file_seg->bytes, file_seg->offset);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	kvsnap_buf_digest(out_seg->data, file_seg->bytes, digest);
	if (memcmp(digest, file_seg->sha256, sizeof(digest)) != 0) {
		return SPARK_STATUS_HASH_MISMATCH;
	}
	out_seg->bytes = file_seg->bytes;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvSnapshotRead(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    SparkKvSnapshotSegment *segments,
    uint32_t segment_count)
{
	SparkKvSnapshotFileHeader header;
	uint64_t start_ns = SparkMonotonicNs();
	uint64_t bytes = 0u;
	SparkStatus status;
	uint32_t index;
	int32_t descriptor;
	if (segments == 0 || segment_count == 0u || segment_count > SPARK_KV_SNAPSHOT_MAX_SEGMENTS) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvsnap_open_valid(store, key, &header, &descriptor, 1u);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	if (header.segment_count != segment_count) {
		status = SPARK_STATUS_VALIDATION_FAILED;
	}
	for (index = 0u; status == SPARK_STATUS_OK && index < segment_count; index++) {
		status = kvsnap_read_one(descriptor, &header.segments[index], &segments[index]);
		if (status == SPARK_STATUS_OK) {
			bytes += segments[index].bytes;
		}
	}
	(void)close(descriptor);
	if (status == SPARK_STATUS_HASH_MISMATCH) {
		kvsnap_discard(store, key);
	}
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	kvsnap_record_read(store, key, bytes, start_ns);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvReadSegment(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    const SparkKvSnapshotSegmentRead *request)
{
	SparkKvSnapshotFileHeader header;
	SparkKvSnapshotSegment seg;
	uint64_t start_ns = SparkMonotonicNs();
	SparkStatus status;
	int32_t descriptor;
	if (request == 0 || request->bytes_out == 0 ||
	    request->segment_index >= SPARK_KV_SNAPSHOT_MAX_SEGMENTS) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*request->bytes_out = 0u;
	status = kvsnap_open_valid(store, key, &header, &descriptor, 1u);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	if (request->segment_index >= header.segment_count) {
		(void)close(descriptor);
		return SPARK_STATUS_NOT_FOUND;
	}
	seg = (SparkKvSnapshotSegment){
	    .kind = request->kind,
	    .bytes = request->capacity,
	    .data = request->data,
	};
	status = kvsnap_read_one(descriptor, &header.segments[request->segment_index], &seg);
	(void)close(descriptor);
	if (status == SPARK_STATUS_HASH_MISMATCH) {
		kvsnap_discard(store, key);
	}
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	*request->bytes_out = seg.bytes;
	kvsnap_record_read(store, key, seg.bytes, start_ns);
	return SPARK_STATUS_OK;
}
