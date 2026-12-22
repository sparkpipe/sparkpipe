#include "sparkpipe/spark_prefix_index_file.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <libgen.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void PrefixDigestText(SparkSha256Context *context, const char *text)
{
	uint32_t length = text != 0 ? (uint32_t)strlen(text) : 0u;
	SparkSha256Update(context, &length, sizeof(length));
	if (length != 0u) {
		SparkSha256Update(context, text, length);
	}
}

void SparkPrefixIndexModelDigest(
	const char *adapter_id,
	const char *model_id,
	const char *model_revision,
	const char *artifact_sha256,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkSha256Context context;
	SparkSha256Initialize(&context);
	PrefixDigestText(&context, adapter_id);
	PrefixDigestText(&context, model_id);
	PrefixDigestText(&context, model_revision);
	PrefixDigestText(&context, artifact_sha256);
	SparkSha256Finalize(&context, digest);
}

static void PrefixHeaderDigest(
	const SparkPrefixIndexFileHeader *header,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkPrefixIndexFileHeader copy = *header;
	SparkSha256Context context;
	memset(copy.header_sha256, 0, sizeof(copy.header_sha256));
	SparkSha256Initialize(&context);
	SparkSha256Update(&context, &copy, sizeof(copy));
	SparkSha256Finalize(&context, digest);
}

static const char *PrefixCheckShape(
	const SparkPrefixIndexFileHeader *header,
	uint32_t record_capacity,
	uint64_t file_bytes)
{
	uint64_t expected_bytes;
	if (header->magic != SPARK_PREFIX_INDEX_FILE_MAGIC) {
		return "magic";
	}
	if (header->version != SPARK_PREFIX_INDEX_FILE_VERSION ||
		header->header_bytes != sizeof(*header)) {
		return "version";
	}
	if (header->record_bytes != sizeof(SparkPrefixCacheCommittedRecord) ||
		header->reserved0 != 0u) {
		return "version";
	}
	expected_bytes = sizeof(*header) +
		(uint64_t)header->record_count * sizeof(SparkPrefixCacheCommittedRecord);
	if (header->record_count > record_capacity || file_bytes != expected_bytes) {
		return "size";
	}
	return 0;
}

static const char *PrefixCheckHeader(
	const SparkPrefixIndexFileHeader *header,
	const uint8_t model_sha256[SPARK_SHA256_DIGEST_BYTES],
	uint32_t block_token_count,
	uint32_t record_capacity,
	uint64_t file_bytes)
{
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	const char *shape_reason;
	if (header->magic != SPARK_PREFIX_INDEX_FILE_MAGIC) {
		return "magic";
	}
	if (header->version != SPARK_PREFIX_INDEX_FILE_VERSION ||
		header->header_bytes != sizeof(*header) ||
		header->record_bytes != sizeof(SparkPrefixCacheCommittedRecord) ||
		header->reserved0 != 0u) {
		return "version";
	}
	PrefixHeaderDigest(header, digest);
	if (memcmp(digest, header->header_sha256, sizeof(digest)) != 0) {
		return "digest";
	}
	if (header->block_token_count != block_token_count) {
		return "block_tokens";
	}
	if (memcmp(header->model_sha256, model_sha256, SPARK_SHA256_DIGEST_BYTES) != 0) {
		return "model";
	}
	shape_reason = PrefixCheckShape(header, record_capacity, file_bytes);
	return shape_reason;
}

static const char *PrefixVerifyRecords(
	int32_t fd,
	const SparkPrefixIndexFileHeader *header,
	SparkPrefixCacheCommittedRecord *records)
{
	SparkSha256Context context;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	size_t payload_bytes = (size_t)header->record_count * sizeof(records[0]);
	if (header->record_count != 0u) {
		if (SparkIoReadAll(fd, records, payload_bytes) != SPARK_STATUS_OK) {
			return "io";
		}
	}
	SparkSha256Initialize(&context);
	SparkSha256Update(&context, records, payload_bytes);
	SparkSha256Finalize(&context, digest);
	if (memcmp(digest, header->records_sha256, sizeof(digest)) != 0) {
		return "digest";
	}
	return 0;
}

SparkStatus SparkPrefixIndexFileRead(
	const char *path,
	const uint8_t model_sha256[SPARK_SHA256_DIGEST_BYTES],
	uint32_t block_token_count,
	SparkPrefixCacheCommittedRecord *records,
	uint32_t record_capacity,
	uint32_t *record_count_out,
	const char **reason_out)
{
	SparkPrefixIndexFileHeader header;
	struct stat info;
	const char *reason = 0;
	int32_t fd;
	if (path == 0 || model_sha256 == 0 || record_count_out == 0 || reason_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (record_capacity != 0u && records == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*record_count_out = 0u;
	*reason_out = 0;
	fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		if (errno == ENOENT) {
			return SPARK_STATUS_NOT_FOUND;
		}
		*reason_out = "io";
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (fstat(fd, &info) != 0) {
		reason = "io";
	} else if ((uint64_t)info.st_size < sizeof(header)) {
		reason = "size";
	} else if (SparkIoReadAll(fd, &header, sizeof(header)) != SPARK_STATUS_OK) {
		reason = "io";
	} else {
		reason = PrefixCheckHeader(
			&header, model_sha256, block_token_count, record_capacity, (uint64_t)info.st_size);
	}
	if (reason == 0) {
		reason = PrefixVerifyRecords(fd, &header, records);
	}
	(void)close(fd);
	if (reason != 0) {
		*reason_out = reason;
		SPARK_FAIL(strcmp(reason, "io") == 0 ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_HASH_MISMATCH);
	}
	*record_count_out = header.record_count;
	return SPARK_STATUS_OK;
}

static SparkStatus PrefixSyncDir(const char *path)
{
	char copy[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	int32_t fd;
	SparkStatus status;
	if (strlen(path) >= sizeof(copy)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	strcpy(copy, path);
	fd = open(dirname(copy), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (fd < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	status = fsync(fd) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	(void)close(fd);
	SPARK_RETURN(status);
}

static uint32_t PrefixStalePidRemovable(const char *suffix)
{
	char *end = 0;
	int64_t pid;
	errno = 0;
	pid = (int64_t)strtoll(suffix, &end, 10);
	if (end == suffix || (*end != '\0' && *end != '-') || pid <= 0 || errno != 0) {
		return 0u;
	}
	if ((int64_t)(pid_t)pid != pid) {
		return 1u;
	}
	if (pid == (int64_t)getpid()) {
		return 0u;
	}
	if (kill((pid_t)pid, 0) == 0 || errno == EPERM) {
		return 0u;
	}
	return 1u;
}

SparkStatus SparkPrefixIndexFileRemoveStale(const char *path, uint32_t *removed_out)
{
	char dir_copy[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	char base_copy[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	char prefix[SPARK_PREFIX_INDEX_FILE_PATH_BYTES + 8u];
	struct dirent *entry;
	DIR *directory;
	size_t prefix_bytes;
	if (path == 0 || removed_out == 0 || strlen(path) >= sizeof(dir_copy)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*removed_out = 0u;
	strcpy(dir_copy, path);
	strcpy(base_copy, path);
	(void)snprintf(prefix, sizeof(prefix), "%s.tmp-", basename(base_copy));
	prefix_bytes = strlen(prefix);
	directory = opendir(dirname(dir_copy));
	if (directory == 0) {
		return errno == ENOENT ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	}
	while ((entry = readdir(directory)) != 0) {
		if (strncmp(entry->d_name, prefix, prefix_bytes) != 0) {
			continue;
		}
		if (PrefixStalePidRemovable(entry->d_name + prefix_bytes) == 0u) {
			continue;
		}
		if (unlinkat(dirfd(directory), entry->d_name, 0) == 0) {
			(*removed_out)++;
		}
	}
	(void)closedir(directory);
	return SPARK_STATUS_OK;
}

static void PrefixBuildHeader(
	SparkPrefixIndexFileHeader *header,
	const uint8_t model_sha256[SPARK_SHA256_DIGEST_BYTES],
	uint32_t block_token_count,
	const SparkPrefixCacheCommittedRecord *records,
	uint32_t record_count)
{
	SparkSha256Context context;
	memset(header, 0, sizeof(*header));
	header->magic = SPARK_PREFIX_INDEX_FILE_MAGIC;
	header->version = SPARK_PREFIX_INDEX_FILE_VERSION;
	header->header_bytes = sizeof(*header);
	header->block_token_count = block_token_count;
	header->record_count = record_count;
	header->record_bytes = sizeof(SparkPrefixCacheCommittedRecord);
	memcpy(header->model_sha256, model_sha256, SPARK_SHA256_DIGEST_BYTES);
	SparkSha256Initialize(&context);
	SparkSha256Update(&context, records, (size_t)record_count * sizeof(records[0]));
	SparkSha256Finalize(&context, header->records_sha256);
	PrefixHeaderDigest(header, header->header_sha256);
}

static SparkStatus PrefixWriteTempFile(
	const char *temporary,
	const SparkPrefixIndexFileHeader *header,
	const SparkPrefixCacheCommittedRecord *records,
	uint32_t record_count)
{
	int32_t fd = open(temporary, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
	SparkStatus status;
	if (fd < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	status = SparkIoWriteAll(fd, header, sizeof(*header));
	if (status == SPARK_STATUS_OK && record_count != 0u) {
		status = SparkIoWriteAll(fd, records, (size_t)record_count * sizeof(records[0]));
	}
	if (status == SPARK_STATUS_OK && fsync(fd) != 0) {
		status = SPARK_STATUS_IO_ERROR;
	}
	if (close(fd) != 0 && status == SPARK_STATUS_OK) {
		status = SPARK_STATUS_IO_ERROR;
	}
	SPARK_RETURN(status);
}

SparkStatus SparkPrefixIndexFileWrite(
	const char *path,
	const uint8_t model_sha256[SPARK_SHA256_DIGEST_BYTES],
	uint32_t block_token_count,
	const SparkPrefixCacheCommittedRecord *records,
	uint32_t record_count)
{
	static uint64_t temp_sequence;
	SparkPrefixIndexFileHeader header;
	char temporary[SPARK_PREFIX_INDEX_FILE_PATH_BYTES + 48u];
	uint64_t seq;
	SparkStatus status;
	int32_t written;
	if (path == 0 || model_sha256 == 0 || (record_count != 0u && records == 0)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	seq = __atomic_add_fetch(&temp_sequence, 1u, __ATOMIC_RELAXED);
	written = snprintf(
		temporary,
		sizeof(temporary),
		"%s.tmp-%" PRId64 "-%" PRIu64,
		path,
		(int64_t)getpid(),
		seq);
	if (written < 0 || (size_t)written >= sizeof(temporary)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	PrefixBuildHeader(&header, model_sha256, block_token_count, records, record_count);
	status = PrefixWriteTempFile(temporary, &header, records, record_count);
	if (status == SPARK_STATUS_OK && rename(temporary, path) != 0) {
		status = SPARK_STATUS_IO_ERROR;
	}
	if (status != SPARK_STATUS_OK) {
		(void)unlink(temporary);
		SPARK_RETURN(status);
	}
	return PrefixSyncDir(path);
}

static void PrefixAccountWrite(
	SparkPrefixIndexWriter *writer,
	SparkStatus status,
	uint64_t elapsed)
{
	if (status == SPARK_STATUS_OK) {
		writer->save_count++;
	} else {
		writer->save_failure_count++;
	}
	writer->write_ns_total += elapsed;
	if (elapsed > writer->write_ns_maximum) {
		writer->write_ns_maximum = elapsed;
	}
	writer->busy = 0u;
	(void)pthread_cond_broadcast(&writer->condition);
}

static void *PrefixWriterMain(void *context)
{
	SparkPrefixIndexWriter *writer = (SparkPrefixIndexWriter *)context;
	uint64_t start;
	uint64_t elapsed;
	uint32_t record_count;
	SparkStatus status;
	(void)pthread_mutex_lock(&writer->mutex);
	for (;;) {
		while (writer->pending == 0u && writer->stop == 0u) {
			(void)pthread_cond_wait(&writer->condition, &writer->mutex);
		}
		if (writer->pending == 0u) {
			break;
		}
		record_count = writer->record_count;
		writer->pending = 0u;
		writer->busy = 1u;
		(void)pthread_mutex_unlock(&writer->mutex);
		start = SparkMonotonicNs();
		status = SparkPrefixIndexFileWrite(
			writer->path,
			writer->model_sha256,
			writer->block_token_count,
			writer->records,
			record_count);
		elapsed = SparkMonotonicNs() - start;
		if (status != SPARK_STATUS_OK) {
			fprintf(
				stderr,
				"batch engine prefix index save path=%s status=%s\n",
				writer->path,
				SparkStatusToString(status));
		}
		(void)pthread_mutex_lock(&writer->mutex);
		PrefixAccountWrite(writer, status, elapsed);
	}
	(void)pthread_mutex_unlock(&writer->mutex);
	return 0;
}

static void PrefixResetFailedStart(SparkPrefixIndexWriter *writer, uint32_t stage)
{
	if (stage >= 2u) {
		(void)pthread_cond_destroy(&writer->condition);
	}
	if (stage >= 1u) {
		(void)pthread_mutex_destroy(&writer->mutex);
	}
	free(writer->records);
	writer->records = 0;
}

SparkStatus SparkPrefixIndexWriterStart(
	SparkPrefixIndexWriter *writer,
	const char *path,
	const uint8_t model_sha256[SPARK_SHA256_DIGEST_BYTES],
	uint32_t block_token_count,
	uint32_t record_capacity)
{
	if (writer == 0 || path == 0 || model_sha256 == 0 || record_capacity == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (strlen(path) >= sizeof(writer->path)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(writer, 0, sizeof(*writer));
	strcpy(writer->path, path);
	memcpy(writer->model_sha256, model_sha256, SPARK_SHA256_DIGEST_BYTES);
	writer->block_token_count = block_token_count;
	writer->record_capacity = record_capacity;
	writer->records = (SparkPrefixCacheCommittedRecord *)calloc(
		record_capacity, sizeof(writer->records[0]));
	if (writer->records == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (pthread_mutex_init(&writer->mutex, 0) != 0) {
		PrefixResetFailedStart(writer, 0u);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (pthread_cond_init(&writer->condition, 0) != 0) {
		PrefixResetFailedStart(writer, 1u);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (pthread_create(&writer->thread, 0, PrefixWriterMain, writer) != 0) {
		PrefixResetFailedStart(writer, 2u);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	writer->started = 1u;
	return SPARK_STATUS_OK;
}

uint32_t SparkPrefixIndexWriterIdle(SparkPrefixIndexWriter *writer)
{
	uint32_t idle;
	if (writer == 0 || writer->started == 0u) {
		return 0u;
	}
	(void)pthread_mutex_lock(&writer->mutex);
	idle = (writer->pending == 0u && writer->busy == 0u) ? 1u : 0u;
	(void)pthread_mutex_unlock(&writer->mutex);
	return idle;
}

void SparkPrefixIndexWriterWaitIdle(SparkPrefixIndexWriter *writer)
{
	if (writer == 0 || writer->started == 0u) {
		return;
	}
	(void)pthread_mutex_lock(&writer->mutex);
	while (writer->pending != 0u || writer->busy != 0u) {
		(void)pthread_cond_wait(&writer->condition, &writer->mutex);
	}
	(void)pthread_mutex_unlock(&writer->mutex);
}

SparkPrefixCacheCommittedRecord *SparkPrefixIndexWriterBuffer(SparkPrefixIndexWriter *writer)
{
	return writer != 0 ? writer->records : 0;
}

void SparkPrefixIndexWriterSubmit(SparkPrefixIndexWriter *writer, uint32_t record_count)
{
	if (writer == 0 || writer->started == 0u) {
		return;
	}
	(void)pthread_mutex_lock(&writer->mutex);
	if (writer->pending == 0u && writer->busy == 0u &&
		record_count <= writer->record_capacity) {
		writer->record_count = record_count;
		writer->pending = 1u;
		(void)pthread_cond_broadcast(&writer->condition);
	}
	(void)pthread_mutex_unlock(&writer->mutex);
}

void SparkPrefixIndexWriterStop(SparkPrefixIndexWriter *writer)
{
	if (writer == 0 || writer->started == 0u) {
		return;
	}
	(void)pthread_mutex_lock(&writer->mutex);
	writer->stop = 1u;
	(void)pthread_cond_broadcast(&writer->condition);
	(void)pthread_mutex_unlock(&writer->mutex);
	(void)pthread_join(writer->thread, 0);
	(void)pthread_cond_destroy(&writer->condition);
	(void)pthread_mutex_destroy(&writer->mutex);
	free(writer->records);
	writer->records = 0;
	writer->started = 0u;
}

void SparkPrefixIndexWriterSample(
	SparkPrefixIndexWriter *writer,
	uint64_t *save_count,
	uint64_t *save_failure_count,
	uint64_t *write_ns_total,
	uint64_t *write_ns_maximum)
{
	if (writer == 0 || writer->started == 0u) {
		*save_count = 0u;
		*save_failure_count = 0u;
		*write_ns_total = 0u;
		*write_ns_maximum = 0u;
		return;
	}
	(void)pthread_mutex_lock(&writer->mutex);
	*save_count = writer->save_count;
	*save_failure_count = writer->save_failure_count;
	*write_ns_total = writer->write_ns_total;
	*write_ns_maximum = writer->write_ns_maximum;
	(void)pthread_mutex_unlock(&writer->mutex);
}
