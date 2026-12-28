#include "sparkpipe/spark_prefix_index_file.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_kv_ledger.h"
#include "sparkpipe/spark_io.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void PrefixDigestText(SparkSha256Context *ctx, const char *text)
{
	uint32_t len = text ? (uint32_t)strlen(text) : 0u;
	SparkSha256Update(ctx, &len, sizeof(len));
	if (len)
		SparkSha256Update(ctx, text, len);
}

void SparkPrefixIndexModelDigest(
	const char *adapter_id,
	const char *model_id,
	const char *model_revision,
	const char *artifact_sha256,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkSha256Context ctx;
	SparkSha256Initialize(&ctx);
	PrefixDigestText(&ctx, adapter_id);
	PrefixDigestText(&ctx, model_id);
	PrefixDigestText(&ctx, model_revision);
	PrefixDigestText(&ctx, artifact_sha256);
	SparkSha256Finalize(&ctx, digest);
}

static void PrefixHeaderDigest(
	const SparkPrefixIndexFileHeader *hdr,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkPrefixIndexFileHeader copy = *hdr;
	SparkSha256Context ctx;
	memset(copy.header_sha256, 0, sizeof(copy.header_sha256));
	SparkSha256Initialize(&ctx);
	SparkSha256Update(&ctx, &copy, sizeof(copy));
	SparkSha256Finalize(&ctx, digest);
}

static const char *PrefixCheckShape(
	const SparkPrefixIndexFileHeader *hdr,
	uint32_t cap,
	uint64_t file_bytes)
{
	if (hdr->magic != SPARK_PREFIX_INDEX_FILE_MAGIC)
		return "magic";
	if (hdr->version != SPARK_PREFIX_INDEX_FILE_VERSION || hdr->header_bytes != sizeof(*hdr))
		return "version";
	if (hdr->record_bytes != sizeof(SparkPrefixCacheCommittedRecord) || hdr->reserved0)
		return "version";
	if (hdr->record_count > cap ||
		file_bytes != sizeof(*hdr) + (uint64_t)hdr->record_count * sizeof(SparkPrefixCacheCommittedRecord))
		return "size";
	return 0;
}

static const char *PrefixCheckHeader(
	const SparkPrefixIndexFileHeader *hdr,
	const SparkPrefixIndexReadReq *req,
	uint64_t file_bytes)
{
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	const char *rsn = PrefixCheckShape(hdr, req->record_capacity, file_bytes);
	if (rsn && strcmp(rsn, "size"))
		return rsn;
	PrefixHeaderDigest(hdr, digest);
	if (memcmp(digest, hdr->header_sha256, sizeof(digest)))
		return "digest";
	if (hdr->block_token_count != req->block_token_count)
		return "block_tokens";
	if (memcmp(hdr->model_sha256, req->model_sha256, SPARK_SHA256_DIGEST_BYTES))
		return "model";
	return rsn;
}

static const char *PrefixVerifyRecords(
	int32_t fd,
	const SparkPrefixIndexFileHeader *hdr,
	SparkPrefixCacheCommittedRecord *records)
{
	SparkSha256Context ctx;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	size_t bytes = (size_t)hdr->record_count * sizeof(records[0]);
	if (hdr->record_count && SparkIoReadAll(fd, records, bytes))
		return "io";
	SparkSha256Initialize(&ctx);
	SparkSha256Update(&ctx, records, bytes);
	SparkSha256Finalize(&ctx, digest);
	return !memcmp(digest, hdr->records_sha256, sizeof(digest)) ? 0 : "digest";
}

static int32_t PrefixReadReqValid(const SparkPrefixIndexReadReq *req)
{
	if (!req || !req->path || !req->model_sha256)
		return 0;
	if (!req->record_count_out || !req->reason_out)
		return 0;
	return !req->record_capacity || req->records;
}

SparkStatus SparkPrefixIndexRead(const SparkPrefixIndexReadReq *req)
{
	SparkPrefixIndexFileHeader hdr;
	struct stat info;
	const char *rsn = 0;
	int32_t fd;
	if (!PrefixReadReqValid(req))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*req->record_count_out = 0u;
	*req->reason_out = 0;
	fd = open(req->path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		if (errno == ENOENT)
			return SPARK_STATUS_NOT_FOUND;
		*req->reason_out = "io";
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (fstat(fd, &info))
		rsn = "io";
	else if ((uint64_t)info.st_size < sizeof(hdr))
		rsn = "size";
	else if (SparkIoReadAll(fd, &hdr, sizeof(hdr)))
		rsn = "io";
	else
		rsn = PrefixCheckHeader(&hdr, req, (uint64_t)info.st_size);
	if (!rsn)
		rsn = PrefixVerifyRecords(fd, &hdr, req->records);
	close(fd);
	if (rsn) {
		*req->reason_out = rsn;
		SPARK_FAIL(!strcmp(rsn, "io") ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_HASH_MISMATCH);
	}
	*req->record_count_out = hdr.record_count;
	return SPARK_STATUS_OK;
}

static uint32_t PrefixSplitPath(
	const char *path, char dir_out[SPARK_PREFIX_INDEX_FILE_PATH_BYTES], const char **base_out)
{
	if (!path || !path[0] || strlen(path) >= SPARK_PREFIX_INDEX_FILE_PATH_BYTES)
		return 0u;
	const char *slash = strrchr(path, '/');
	if (!slash) {
		dir_out[0] = '.';
		dir_out[1] = '\0';
		*base_out = path;
	} else if (slash == path) {
		dir_out[0] = '/';
		dir_out[1] = '\0';
		*base_out = slash + 1;
	} else {
		size_t dlen = (size_t)(slash - path);
		memcpy(dir_out, path, dlen);
		dir_out[dlen] = '\0';
		*base_out = slash + 1;
	}
	return (*base_out)[0] != '\0' ? 1u : 0u;
}

static SparkStatus PrefixSyncDir(const char *path)
{
	char dir_path[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	const char *base = 0;
	if (!PrefixSplitPath(path, dir_path, &base))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	int32_t fd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (fd < 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	SparkStatus st = fsync(fd) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	close(fd);
	SPARK_RETURN(st);
}

static uint32_t PrefixPidStartMismatch(uint32_t pid, const char *rest)
{
	if (*rest != '-')
		return 0u;
	char *end2 = 0;
	errno = 0;
	uint64_t fstart = (uint64_t)strtoull(rest + 1, &end2, 10);
	if (end2 == rest + 1 || errno)
		return 0u;
	if (*end2 != '-' || !fstart)
		return 0u;
	uint64_t lstart = SparkKvLedgerProcessStart(pid);
	return (lstart && lstart != fstart) ? 1u : 0u;
}

static uint32_t PrefixStalePidRemovable(const char *suffix)
{
	char *end = 0;
	errno = 0;
	int64_t pid = strtoll(suffix, &end, 10);
	if (end == suffix || pid <= 0 || errno)
		return 0u;
	if (*end != '\0' && *end != '-')
		return 0u;
	if ((int64_t)(pid_t)pid != pid || pid > (int64_t)UINT32_MAX)
		return 1u;
	if (pid == (int64_t)getpid())
		return 0u;
	if (kill((pid_t)pid, 0) && errno != EPERM)
		return 1u;
	return PrefixPidStartMismatch((uint32_t)pid, end);
}

SparkStatus SparkPrefixPurgeStale(const char *path, uint32_t *removed_out)
{
	char dir_path[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	char prefix[SPARK_PREFIX_INDEX_FILE_PATH_BYTES + 8u];
	const char *base = 0;
	if (!removed_out || !PrefixSplitPath(path, dir_path, &base))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*removed_out = 0u;
	snprintf(prefix, sizeof(prefix), "%s.tmp-", base);
	size_t pfx_len = strlen(prefix);
	DIR *dir = opendir(dir_path);
	if (!dir)
		return errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	for (struct dirent *ent = readdir(dir); ent; ent = readdir(dir)) {
		if (strncmp(ent->d_name, prefix, pfx_len) == 0 &&
			PrefixStalePidRemovable(ent->d_name + pfx_len) &&
			unlinkat(dirfd(dir), ent->d_name, 0) == 0)
			(*removed_out)++;
	}
	closedir(dir);
	return SPARK_STATUS_OK;
}

static void PrefixBuildHeader(
	SparkPrefixIndexFileHeader *hdr,
	const uint8_t model_sha256[SPARK_SHA256_DIGEST_BYTES],
	uint32_t block_token_count,
	const SparkPrefixCacheCommittedRecord *records,
	uint32_t record_count)
{
	SparkSha256Context ctx;
	memset(hdr, 0, sizeof(*hdr));
	hdr->magic = SPARK_PREFIX_INDEX_FILE_MAGIC;
	hdr->version = SPARK_PREFIX_INDEX_FILE_VERSION;
	hdr->header_bytes = sizeof(*hdr);
	hdr->block_token_count = block_token_count;
	hdr->record_count = record_count;
	hdr->record_bytes = sizeof(SparkPrefixCacheCommittedRecord);
	memcpy(hdr->model_sha256, model_sha256, SPARK_SHA256_DIGEST_BYTES);
	SparkSha256Initialize(&ctx);
	SparkSha256Update(&ctx, records, (size_t)record_count * sizeof(records[0]));
	SparkSha256Finalize(&ctx, hdr->records_sha256);
	PrefixHeaderDigest(hdr, hdr->header_sha256);
}

static SparkStatus PrefixWriteTempFile(
	const char *tmp,
	const SparkPrefixIndexFileHeader *hdr,
	const SparkPrefixCacheCommittedRecord *records,
	uint32_t count)
{
	int32_t fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
	SparkStatus st;
	if (fd < 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	st = SparkIoWriteAll(fd, hdr, sizeof(*hdr));
	if (!st && count)
		st = SparkIoWriteAll(fd, records, (size_t)count * sizeof(records[0]));
	if (!st && fsync(fd))
		st = SPARK_STATUS_IO_ERROR;
	if (close(fd) && !st)
		st = SPARK_STATUS_IO_ERROR;
	SPARK_RETURN(st);
}

SparkStatus SparkPrefixIndexFileWrite(
	const char *path,
	const uint8_t model_sha256[SPARK_SHA256_DIGEST_BYTES],
	uint32_t block_token_count,
	const SparkPrefixCacheCommittedRecord *records,
	uint32_t record_count)
{
	static uint64_t temp_seq;
	SparkPrefixIndexFileHeader hdr;
	char tmp[SPARK_PREFIX_INDEX_FILE_PATH_BYTES + 80u];
	SparkStatus st;
	int32_t n;
	if (!path || !model_sha256 || (record_count && !records))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	n = snprintf(
		tmp, sizeof(tmp), "%s.tmp-%" PRId64 "-%" PRIu64 "-%" PRIu64,
		path, (int64_t)getpid(), SparkKvLedgerProcessStart((uint32_t)getpid()),
		__atomic_add_fetch(&temp_seq, 1u, __ATOMIC_RELAXED));
	if (n < 0 || (size_t)n >= sizeof(tmp))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	PrefixBuildHeader(&hdr, model_sha256, block_token_count, records, record_count);
	st = PrefixWriteTempFile(tmp, &hdr, records, record_count);
	if (!st && rename(tmp, path))
		st = SPARK_STATUS_IO_ERROR;
	if (st) {
		unlink(tmp);
		SPARK_RETURN(st);
	}
	return PrefixSyncDir(path);
}

static void PrefixAccountWrite(SparkPrefixIndexWriter *w, SparkStatus st, uint64_t dt)
{
	if (!st)
		w->save_count++;
	else
		w->save_failure_count++;
	w->write_ns_total += dt;
	if (dt > w->write_ns_maximum)
		w->write_ns_maximum = dt;
	w->busy = 0u;
	pthread_cond_broadcast(&w->condition);
}

static void *PrefixWriterMain(void *context)
{
	SparkPrefixIndexWriter *w = context;
	pthread_mutex_lock(&w->mutex);
	for (;;) {
		uint64_t t0;
		uint64_t dt;
		uint32_t cnt;
		SparkStatus st;
		while (!w->pending && !w->stop)
			pthread_cond_wait(&w->condition, &w->mutex);
		if (!w->pending)
			break;
		cnt = w->record_count;
		w->pending = 0u;
		w->busy = 1u;
		pthread_mutex_unlock(&w->mutex);
		t0 = SparkMonotonicNs();
		st = SparkPrefixIndexFileWrite(w->path, w->model_sha256, w->block_token_count, w->records, cnt);
		dt = SparkMonotonicNs() - t0;
		if (st)
			fprintf(stderr, "batch engine prefix index save path=%s status=%s\n", w->path, SparkStatusToString(st));
		pthread_mutex_lock(&w->mutex);
		PrefixAccountWrite(w, st, dt);
	}
	pthread_mutex_unlock(&w->mutex);
	return 0;
}

static void PrefixReleaseSlab(SparkPrefixIndexWriter *w)
{
	if (w->records && w->slab_bytes)
		munmap(w->records, w->slab_bytes);
	w->records = 0;
	w->slab_bytes = 0u;
}

static void PrefixResetFailedStart(SparkPrefixIndexWriter *w, uint32_t stage)
{
	if (stage >= 2u)
		pthread_cond_destroy(&w->condition);
	if (stage >= 1u)
		pthread_mutex_destroy(&w->mutex);
	PrefixReleaseSlab(w);
}

SparkStatus SparkPrefixIndexWriterStart(
	SparkPrefixIndexWriter *w,
	const char *path,
	const uint8_t model_sha256[SPARK_SHA256_DIGEST_BYTES],
	uint32_t block_token_count,
	uint32_t cap)
{
	size_t slab;
	void *mem;
	if (!w || !path || !model_sha256)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!cap || strlen(path) >= sizeof(w->path))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(w, 0, sizeof(*w));
	strcpy(w->path, path);
	memcpy(w->model_sha256, model_sha256, SPARK_SHA256_DIGEST_BYTES);
	w->block_token_count = block_token_count;
	w->record_capacity = cap;
	slab = ((size_t)cap * sizeof(w->records[0]) + 4095u) & ~(size_t)4095u;
	mem = mmap(0, slab, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (mem == MAP_FAILED)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	w->records = mem;
	w->slab_bytes = slab;
	if (pthread_mutex_init(&w->mutex, 0)) {
		PrefixResetFailedStart(w, 0u);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (pthread_cond_init(&w->condition, 0)) {
		PrefixResetFailedStart(w, 1u);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (pthread_create(&w->thread, 0, PrefixWriterMain, w)) {
		PrefixResetFailedStart(w, 2u);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	w->started = 1u;
	return SPARK_STATUS_OK;
}

uint32_t SparkPrefixIndexWriterIdle(SparkPrefixIndexWriter *w)
{
	uint32_t idle;
	if (!w || !w->started)
		return 0u;
	pthread_mutex_lock(&w->mutex);
	idle = (!w->pending && !w->busy) ? 1u : 0u;
	pthread_mutex_unlock(&w->mutex);
	return idle;
}

void SparkPrefixWriterWait(SparkPrefixIndexWriter *w)
{
	if (!w || !w->started)
		return;
	pthread_mutex_lock(&w->mutex);
	while (w->pending || w->busy)
		pthread_cond_wait(&w->condition, &w->mutex);
	pthread_mutex_unlock(&w->mutex);
}

SparkPrefixCacheCommittedRecord *SparkPrefixIndexWriterBuffer(SparkPrefixIndexWriter *w)
{
	return w ? w->records : 0;
}

void SparkPrefixIndexWriterSubmit(SparkPrefixIndexWriter *w, uint32_t count)
{
	if (!w || !w->started)
		return;
	pthread_mutex_lock(&w->mutex);
	if (!w->pending && !w->busy && count <= w->record_capacity) {
		w->record_count = count;
		w->pending = 1u;
		pthread_cond_broadcast(&w->condition);
	}
	pthread_mutex_unlock(&w->mutex);
}

void SparkPrefixIndexWriterStop(SparkPrefixIndexWriter *w)
{
	if (!w || !w->started)
		return;
	pthread_mutex_lock(&w->mutex);
	w->stop = 1u;
	pthread_cond_broadcast(&w->condition);
	pthread_mutex_unlock(&w->mutex);
	pthread_join(w->thread, 0);
	pthread_cond_destroy(&w->condition);
	pthread_mutex_destroy(&w->mutex);
	PrefixReleaseSlab(w);
	w->started = 0u;
}

void SparkPrefixIndexWriterSample(
	SparkPrefixIndexWriter *w,
	uint64_t *saves,
	uint64_t *fails,
	uint64_t *ns_total,
	uint64_t *ns_max)
{
	if (!w || !w->started) {
		*saves = 0u;
		*fails = 0u;
		*ns_total = 0u;
		*ns_max = 0u;
		return;
	}
	pthread_mutex_lock(&w->mutex);
	*saves = w->save_count;
	*fails = w->save_failure_count;
	*ns_total = w->write_ns_total;
	*ns_max = w->write_ns_maximum;
	pthread_mutex_unlock(&w->mutex);
}
