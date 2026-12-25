#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#include "sparkpipe/spark_weightd_receipt.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define RECEIPT_HEADER "sparkpipe-pack-receipt 1\n"
#define RECEIPT_SEAL "seal "
#define STREAM_SLOT_EMPTY 0u
#define STREAM_SLOT_FULL 1u

uint64_t SparkWeightdPackMtimeNs(const struct stat *status)
{
#if defined(__APPLE__)
	return (uint64_t)status->st_mtimespec.tv_sec * UINT64_C(1000000000) +
		(uint64_t)status->st_mtimespec.tv_nsec;
#else
	return (uint64_t)status->st_mtim.tv_sec * UINT64_C(1000000000) +
		(uint64_t)status->st_mtim.tv_nsec;
#endif
}

uint64_t SparkWeightdPackCtimeNs(const struct stat *status)
{
#if defined(__APPLE__)
	return (uint64_t)status->st_ctimespec.tv_sec * UINT64_C(1000000000) +
		(uint64_t)status->st_ctimespec.tv_nsec;
#else
	return (uint64_t)status->st_ctim.tv_sec * UINT64_C(1000000000) +
		(uint64_t)status->st_ctim.tv_nsec;
#endif
}

int32_t SparkWeightdPackStatSame(const struct stat *before, const struct stat *after)
{
	if (before->st_dev != after->st_dev || before->st_ino != after->st_ino ||
		before->st_size != after->st_size) {
		return 0;
	}
	return (SparkWeightdPackMtimeNs(before) == SparkWeightdPackMtimeNs(after) &&
		SparkWeightdPackCtimeNs(before) == SparkWeightdPackCtimeNs(after)) ? 1 : 0;
}

static uint64_t receipt_now(clockid_t clock)
{
	struct timespec now;
	if (clock_gettime(clock, &now) != 0) {
		return 0u;
	}
	return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static int32_t receipt_hex_valid(const char *hex, size_t length)
{
	if (hex == 0 || strlen(hex) != length) {
		return 0;
	}
	for (size_t i = 0u; i < length; i++) {
		if ((hex[i] < '0' || hex[i] > '9') && (hex[i] < 'a' || hex[i] > 'f')) {
			return 0;
		}
	}
	return 1;
}

static int32_t receipt_digest_field(const char *field, size_t length)
{
	return (strcmp(field, "-") == 0 || receipt_hex_valid(field, length) != 0) ? 1 : 0;
}

static SparkStatus receipt_state_dir(char *out, size_t bytes)
{
	const char *state = getenv("XDG_STATE_HOME");
	const char *home = getenv("HOME");
	int32_t written;
	if (state != 0 && state[0] == '/') {
		written = (int32_t)snprintf(out, bytes, "%s/sparkpipe/verified", state);
	} else if (home != 0 && home[0] == '/') {
		written = (int32_t)snprintf(out, bytes, "%s/.local/state/sparkpipe/verified", home);
	} else {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	if (written <= 0 || (size_t)written >= bytes) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static int32_t digest_sep_ok(char ch)
{
	return (ch == ' ' || ch == '\t' || ch == '\n') ? 1 : 0;
}

SparkStatus SparkWeightdPackDigestRead(const char *pack_path, char hex[65])
{
	char path[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
	char text[SPARK_SHA256_HEX_BYTES];
	if (pack_path == 0 || hex == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	int32_t written = (int32_t)snprintf(path, sizeof(path), "%s.sha256", pack_path);
	if (written <= 0 || (size_t)written >= sizeof(path)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	FILE *file = fopen(path, "rb");
	if (file == 0) {
		return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
	}
	size_t count = fread(text, 1u, sizeof(text), file);
	(void)fclose(file);
	if (count < sizeof(text) - 1u ||
		(count == sizeof(text) && !digest_sep_ok(text[64]))) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	text[64] = 0;
	if (receipt_hex_valid(text, 64u) == 0) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	memcpy(hex, text, sizeof(text));
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdReceiptLocate(const char *pack_path, const struct stat *pack,
	char primary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES],
	char fallback[SPARK_WEIGHTD_RECEIPT_PATH_BYTES])
{
	char resolved[PATH_MAX];
	char state[SPARK_WEIGHTD_RECEIPT_PATH_BYTES - 64u];
	if (pack_path == 0 || pack == 0 || primary == 0 || fallback == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	primary[0] = 0;
	fallback[0] = 0;
	if (realpath(pack_path, resolved) == 0) {
		return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
	}
	int32_t written = (int32_t)snprintf(primary, SPARK_WEIGHTD_RECEIPT_PATH_BYTES,
		"%s%s", resolved, SPARK_WEIGHTD_RECEIPT_SUFFIX);
	if (written <= 0 || (size_t)written >= SPARK_WEIGHTD_RECEIPT_PATH_BYTES) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (receipt_state_dir(state, sizeof(state)) == SPARK_STATUS_OK) {
		(void)snprintf(fallback, SPARK_WEIGHTD_RECEIPT_PATH_BYTES,
			"%s/%" PRIu64 "-%" PRIu64 "%s", state,
			(uint64_t)pack->st_dev, (uint64_t)pack->st_ino,
			SPARK_WEIGHTD_RECEIPT_SUFFIX);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus receipt_render(const SparkWeightdReceipt *receipt, char *text,
	size_t capacity, size_t *bytes)
{
	char seal[SPARK_SHA256_HEX_BYTES];
	const char *sha = receipt->sha256[0] != 0 ? receipt->sha256 : "-";
	const char *ck = receipt->ck128[0] != 0 ? receipt->ck128 : "-";
	int32_t body = (int32_t)snprintf(text, capacity,
		RECEIPT_HEADER "device %" PRIu64 "\ninode %" PRIu64 "\nsize %" PRIu64
		"\nmtime_ns %" PRIu64 "\nctime_ns %" PRIu64 "\nsha256 %s\nck128 %s\n"
		"verifier %s\nverified_unix_ns %" PRIu64 "\n",
		receipt->device, receipt->inode, receipt->size,
		receipt->mtime_ns, receipt->ctime_ns,
		sha, ck, receipt->verifier, receipt->verified_unix_ns);
	if (body <= 0 || (size_t)body >= capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (SparkSha256Bytes(text, (size_t)body, seal) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	int32_t sealed = (int32_t)snprintf(text + body, capacity - (size_t)body,
		RECEIPT_SEAL "%s\n", seal);
	if (sealed <= 0 || (size_t)sealed >= capacity - (size_t)body) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	*bytes = (size_t)body + (size_t)sealed;
	return SPARK_STATUS_OK;
}

static SparkStatus receipt_parse(const char *text, size_t bytes, SparkWeightdReceipt *out)
{
	char canonical[SPARK_WEIGHTD_RECEIPT_BYTES_MAX + 1u];
	char sha[80];
	char ck[80];
	size_t rendered = 0u;
	int32_t consumed = 0;
	memset(out, 0, sizeof(*out));
	if (bytes == 0u || bytes > SPARK_WEIGHTD_RECEIPT_BYTES_MAX ||
		memchr(text, 0, bytes) != 0) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	int32_t matched = (int32_t)sscanf(text,
		RECEIPT_HEADER "device %" SCNu64 "\ninode %" SCNu64 "\nsize %" SCNu64
		"\nmtime_ns %" SCNu64 "\nctime_ns %" SCNu64
		"\nsha256 %79s\nck128 %79s\nverifier %95[^\n]\nverified_unix_ns %" SCNu64 "\n%" SCNd32,
		&out->device, &out->inode, &out->size, &out->mtime_ns, &out->ctime_ns,
		sha, ck, out->verifier, &out->verified_unix_ns, &consumed);
	if (matched != 9 || consumed <= 0) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (!receipt_digest_field(sha, 64u) || !receipt_digest_field(ck, 32u) ||
		(sha[0] == '-' && ck[0] == '-')) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (sha[0] != '-') {
		memcpy(out->sha256, sha, sizeof(out->sha256));
	}
	if (ck[0] != '-') {
		memcpy(out->ck128, ck, sizeof(out->ck128));
	}
	if (receipt_render(out, canonical, sizeof(canonical), &rendered) != SPARK_STATUS_OK ||
		rendered != bytes || memcmp(canonical, text, bytes) != 0) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	return SPARK_STATUS_OK;
}

static int32_t receipt_file_trusted(const struct stat *info)
{
	if (!S_ISREG(info->st_mode)) {
		return 0;
	}
	if (info->st_uid != geteuid() && info->st_uid != 0) {
		return 0;
	}
	return (info->st_mode & (S_IWGRP | S_IWOTH)) == 0 ? 1 : 0;
}

static size_t receipt_read_all(int32_t fd, char *text, size_t capacity)
{
	size_t done = 0u;
	while (done < capacity) {
		ssize_t count = read(fd, text + done, capacity - done);
		if (count > 0) {
			done += (size_t)count;
		} else if (count == 0 || errno != EINTR) {
			break;
		}
	}
	return done;
}

SparkStatus SparkWeightdReceiptLoad(const char *receipt_path, SparkWeightdReceipt *out)
{
	char text[SPARK_WEIGHTD_RECEIPT_BYTES_MAX + 1u];
	struct stat info;
	if (receipt_path == 0 || receipt_path[0] == 0 || out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	int32_t fd = (int32_t)open(receipt_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0) {
		return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
	}
	if (fstat(fd, &info) != 0 || !receipt_file_trusted(&info)) {
		(void)close(fd);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	if (info.st_size <= 0 || (uint64_t)info.st_size > SPARK_WEIGHTD_RECEIPT_BYTES_MAX) {
		(void)close(fd);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	size_t done = receipt_read_all(fd, text, sizeof(text));
	(void)close(fd);
	if (done != (size_t)info.st_size || done >= sizeof(text)) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	text[done] = 0;
	return receipt_parse(text, done, out);
}

static int32_t receipt_matches_stat(const SparkWeightdReceipt *rec, const struct stat *pack)
{
	if (rec->device != (uint64_t)pack->st_dev || rec->inode != (uint64_t)pack->st_ino ||
		rec->size != (uint64_t)pack->st_size) {
		return 0;
	}
	return (rec->mtime_ns == SparkWeightdPackMtimeNs(pack) &&
		rec->ctime_ns == SparkWeightdPackCtimeNs(pack)) ? 1 : 0;
}

static int32_t receipt_matches_digest(const SparkWeightdReceipt *rec, const char *sha256_hex,
	const char *ck128_hex)
{
	if (sha256_hex != 0 && rec->sha256[0] != 0 && strcmp(rec->sha256, sha256_hex) == 0) {
		return 1;
	}
	return (ck128_hex != 0 && rec->ck128[0] != 0 && strcmp(rec->ck128, ck128_hex) == 0) ? 1 : 0;
}

static SparkStatus receipt_check_one(const char *path, const struct stat *pack,
	const char *sha256_hex, const char *ck128_hex, const char **reason)
{
	SparkWeightdReceipt receipt;
	SparkStatus status = SparkWeightdReceiptLoad(path, &receipt);
	if (status == SPARK_STATUS_NOT_FOUND) {
		*reason = "absent";
		return status;
	}
	if (status != SPARK_STATUS_OK) {
		*reason = status == SPARK_STATUS_VALIDATION_FAILED
			? "untrusted owner or mode" : "unreadable or malformed";
		return status;
	}
	if (!receipt_matches_stat(&receipt, pack)) {
		*reason = "stale: the pack changed since it was verified";
		return SPARK_STATUS_HASH_MISMATCH;
	}
	if (receipt_matches_digest(&receipt, sha256_hex, ck128_hex)) {
		*reason = "valid";
		return SPARK_STATUS_OK;
	}
	*reason = "digest differs from the expected digest";
	return SPARK_STATUS_HASH_MISMATCH;
}

static int32_t digests_args_valid(const char *sha256_hex, const char *ck128_hex)
{
	if (sha256_hex == 0 && ck128_hex == 0) {
		return 0;
	}
	if (sha256_hex != 0 && !receipt_hex_valid(sha256_hex, 64u)) {
		return 0;
	}
	return (ck128_hex == 0 || receipt_hex_valid(ck128_hex, 32u)) ? 1 : 0;
}

SparkStatus SparkWeightdReceiptCheck(const char *pack_path, int32_t fd,
	const char *sha256_hex, const char *ck128_hex, const char **reason)
{
	char primary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
	char fallback[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
	const char *first = "absent";
	const char *second = "absent";
	const char *ignored = 0;
	struct stat pack;
	if (reason == 0) {
		reason = &ignored;
	}
	*reason = "invalid request";
	if (pack_path == 0 || fd < 0 || !digests_args_valid(sha256_hex, ck128_hex)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*reason = "pack stat failed";
	if (fstat(fd, &pack) != 0 || S_ISREG(pack.st_mode) == 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	SparkStatus status = SparkWeightdReceiptLocate(pack_path, &pack, primary, fallback);
	if (status != SPARK_STATUS_OK) {
		*reason = "receipt path unresolved";
		return status;
	}
	status = receipt_check_one(primary, &pack, sha256_hex, ck128_hex, &first);
	if (status == SPARK_STATUS_OK || fallback[0] == 0) {
		*reason = first;
		return status;
	}
	SparkStatus other = receipt_check_one(fallback, &pack, sha256_hex, ck128_hex, &second);
	if (other == SPARK_STATUS_OK || status == SPARK_STATUS_NOT_FOUND) {
		*reason = second;
		return other;
	}
	*reason = first;
	return status;
}

static SparkStatus receipt_write_atomic(const char *path, const char *text, size_t bytes)
{
	char temporary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES + 16u];
	size_t done = 0u;
	int32_t written = (int32_t)snprintf(temporary, sizeof(temporary), "%s.tmp.XXXXXX", path);
	if (written <= 0 || (size_t)written >= sizeof(temporary)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	int32_t fd = (int32_t)mkstemp(temporary);
	if (fd < 0) {
		return SPARK_STATUS_IO_ERROR;
	}
	while (done < bytes) {
		ssize_t count = write(fd, text + done, bytes - done);
		if (count > 0) {
			done += (size_t)count;
		} else if (count == 0 || errno != EINTR) {
			break;
		}
	}
	if (done != bytes || fchmod(fd, 0644) != 0 || fsync(fd) != 0) {
		done = 0u;
	}
	if (close(fd) != 0 || done != bytes || rename(temporary, path) != 0) {
		(void)unlink(temporary);
		return SPARK_STATUS_IO_ERROR;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus receipt_make_state_dir(const char *fallback)
{
	char path[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
	size_t length = strlen(fallback);
	if (length >= sizeof(path)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	memcpy(path, fallback, length + 1u);
	char *cursor = strrchr(path, '/');
	if (cursor == 0 || cursor == path) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*cursor = 0;
	for (cursor = path + 1; *cursor != 0; cursor++) {
		if (*cursor != '/') {
			continue;
		}
		*cursor = 0;
		if (mkdir(path, 0700) != 0 && errno != EEXIST) {
			return SPARK_STATUS_IO_ERROR;
		}
		*cursor = '/';
	}
	if (mkdir(path, 0700) != 0 && errno != EEXIST) {
		return SPARK_STATUS_IO_ERROR;
	}
	return SPARK_STATUS_OK;
}

static void receipt_verifier(char *out, const char *role)
{
	char host[64];
	if (gethostname(host, sizeof(host)) != 0) {
		(void)snprintf(host, sizeof(host), "unknown");
	}
	host[sizeof(host) - 1u] = 0;
	(void)snprintf(out, SPARK_WEIGHTD_RECEIPT_VERIFIER_BYTES,
		"%s host=%s pid=%" PRId64, role, host, (int64_t)getpid());
	for (size_t i = 0u; out[i] != 0; i++) {
		if (out[i] < 0x20 || out[i] > 0x7e) {
			out[i] = '_';
		}
	}
}

static int32_t receipt_settled(const struct stat *current, uint64_t now)
{
	if (now < SPARK_WEIGHTD_RECEIPT_SETTLE_NS) {
		return 0;
	}
	uint64_t cutoff = now - SPARK_WEIGHTD_RECEIPT_SETTLE_NS;
	return (SparkWeightdPackMtimeNs(current) <= cutoff &&
		SparkWeightdPackCtimeNs(current) <= cutoff) ? 1 : 0;
}

SparkStatus SparkWeightdReceiptRecord(const char *pack_path, int32_t fd,
	const struct stat *verified, const char *sha256_hex,
	const char *ck128_hex, const char *role)
{
	char primary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
	char fallback[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
	char text[SPARK_WEIGHTD_RECEIPT_BYTES_MAX + 1u];
	struct stat current;
	size_t bytes = 0u;
	if (pack_path == 0 || fd < 0 || verified == 0 || role == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (!digests_args_valid(sha256_hex, ck128_hex)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (fstat(fd, &current) != 0 || S_ISREG(current.st_mode) == 0 ||
		SparkWeightdPackStatSame(verified, &current) == 0) {
		SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
	}
	uint64_t now = receipt_now(CLOCK_REALTIME);
	if (!receipt_settled(&current, now)) {
		return SPARK_STATUS_BUSY;
	}
	SparkWeightdReceipt receipt = {
		.device = (uint64_t)current.st_dev, .inode = (uint64_t)current.st_ino,
		.size = (uint64_t)current.st_size, .mtime_ns = SparkWeightdPackMtimeNs(&current),
		.ctime_ns = SparkWeightdPackCtimeNs(&current), .verified_unix_ns = now
	};
	if (sha256_hex != 0) {
		memcpy(receipt.sha256, sha256_hex, sizeof(receipt.sha256));
	}
	if (ck128_hex != 0) {
		memcpy(receipt.ck128, ck128_hex, sizeof(receipt.ck128));
	}
	receipt_verifier(receipt.verifier, role);
	SparkStatus status = receipt_render(&receipt, text, sizeof(text), &bytes);
	if (status == SPARK_STATUS_OK) {
		status = SparkWeightdReceiptLocate(pack_path, &current, primary, fallback);
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (receipt_write_atomic(primary, text, bytes) == SPARK_STATUS_OK) {
		return SPARK_STATUS_OK;
	}
	if (fallback[0] == 0 || receipt_make_state_dir(fallback) != SPARK_STATUS_OK) {
		return SPARK_STATUS_IO_ERROR;
	}
	return receipt_write_atomic(fallback, text, bytes);
}

typedef struct StreamSlot {
	uint8_t *buffer;
	uint64_t chunk;
	uint64_t length;
	uint32_t state;
	SparkStatus status;
} StreamSlot;

typedef struct StreamState {
	pthread_mutex_t lock;
	pthread_cond_t changed;
	StreamSlot slots[SPARK_WEIGHTD_STREAM_DEPTH];
	uint64_t bytes;
	uint64_t chunks;
	uint32_t readers;
	int32_t fd;
	int32_t direct;
	int32_t stop;
} StreamState;

typedef struct StreamReaderArg {
	StreamState *state;
	uint32_t index;
} StreamReaderArg;

static SparkStatus stream_read(StreamState *state, uint8_t *buffer, uint64_t offset,
	uint64_t want)
{
	uint64_t request = want;
	uint64_t done = 0u;
	if (state->direct != 0) {
		request = (want + SPARK_WEIGHTD_STREAM_ALIGN - 1u) &
			~(uint64_t)(SPARK_WEIGHTD_STREAM_ALIGN - 1u);
	}
	while (done < want) {
		ssize_t count = pread(state->fd, buffer + done,
			(size_t)(request - done), (off_t)(offset + done));
		if (count < 0 && errno == EINTR) {
			continue;
		}
		if (count <= 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		done += (uint64_t)count;
	}
	return SPARK_STATUS_OK;
}

static void *stream_reader(void *argument)
{
	StreamReaderArg *arg = (StreamReaderArg *)argument;
	StreamState *state = arg->state;
	for (uint64_t index = arg->index; index < state->chunks; index += state->readers) {
		StreamSlot *slot = &state->slots[index % SPARK_WEIGHTD_STREAM_DEPTH];
		(void)pthread_mutex_lock(&state->lock);
		while (state->stop == 0 && slot->state != STREAM_SLOT_EMPTY) {
			(void)pthread_cond_wait(&state->changed, &state->lock);
		}
		if (state->stop != 0) {
			(void)pthread_mutex_unlock(&state->lock);
			return 0;
		}
		(void)pthread_mutex_unlock(&state->lock);
		uint64_t offset = index * SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
		uint64_t rem = state->bytes - offset;
		uint64_t want = rem < SPARK_WEIGHTD_STREAM_CHUNK_BYTES
			? rem : SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
		SparkStatus status = stream_read(state, slot->buffer, offset, want);
		(void)pthread_mutex_lock(&state->lock);
		slot->chunk = index;
		slot->length = want;
		slot->status = status;
		slot->state = STREAM_SLOT_FULL;
		(void)pthread_cond_broadcast(&state->changed);
		(void)pthread_mutex_unlock(&state->lock);
		if (status != SPARK_STATUS_OK) {
			return 0;
		}
	}
	return 0;
}

static SparkStatus stream_consume(StreamState *state, SparkWeightdStreamSink sink,
	void *context, SparkWeightdStreamStats *stats)
{
	SparkStatus status = SPARK_STATUS_OK;
	for (uint64_t index = 0u; index < state->chunks && status == SPARK_STATUS_OK; index++) {
		StreamSlot *slot = &state->slots[index % SPARK_WEIGHTD_STREAM_DEPTH];
		uint64_t mark = receipt_now(CLOCK_MONOTONIC);
		(void)pthread_mutex_lock(&state->lock);
		while (!(slot->state == STREAM_SLOT_FULL && slot->chunk == index)) {
			(void)pthread_cond_wait(&state->changed, &state->lock);
		}
		status = slot->status;
		(void)pthread_mutex_unlock(&state->lock);
		stats->wait_ns += receipt_now(CLOCK_MONOTONIC) - mark;
		if (status == SPARK_STATUS_OK) {
			mark = receipt_now(CLOCK_MONOTONIC);
			status = sink(context, slot->buffer,
				index * SPARK_WEIGHTD_STREAM_CHUNK_BYTES, slot->length);
			stats->sink_ns += receipt_now(CLOCK_MONOTONIC) - mark;
		}
		(void)pthread_mutex_lock(&state->lock);
		if (status == SPARK_STATUS_OK) {
			stats->bytes += slot->length;
		} else {
			state->stop = 1;
		}
		slot->state = STREAM_SLOT_EMPTY;
		(void)pthread_cond_broadcast(&state->changed);
		(void)pthread_mutex_unlock(&state->lock);
	}
	(void)pthread_mutex_lock(&state->lock);
	state->stop = 1;
	(void)pthread_cond_broadcast(&state->changed);
	(void)pthread_mutex_unlock(&state->lock);
	return status;
}

static SparkStatus stream_open(StreamState *state, const char *pack_path, int32_t fd)
{
	struct stat shared;
	struct stat direct;
	state->fd = fd;
	state->direct = 0;
#if defined(O_DIRECT)
	{
		int32_t direct_fd = (int32_t)open(pack_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
		if (direct_fd < 0) {
			return errno == EINVAL ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
		}
		int32_t st_ok = (fstat(fd, &shared) == 0 && fstat(direct_fd, &direct) == 0) ? 1 : 0;
		if (!st_ok || shared.st_dev != direct.st_dev || shared.st_ino != direct.st_ino) {
			(void)close(direct_fd);
			SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
		}
		state->fd = direct_fd;
		state->direct = 1;
	}
#else
	(void)pack_path;
	(void)shared;
	(void)direct;
#endif
	return SPARK_STATUS_OK;
}

static SparkStatus stream_alloc_slots(StreamState *state, uint32_t slot_count,
	uint32_t *allocated_out)
{
	*allocated_out = 0u;
	for (uint32_t i = 0u; i < slot_count; i++) {
		if (posix_memalign((void **)&state->slots[i].buffer, SPARK_WEIGHTD_STREAM_ALIGN,
				(size_t)SPARK_WEIGHTD_STREAM_CHUNK_BYTES) != 0) {
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
		(*allocated_out)++;
	}
	if (pthread_mutex_init(&state->lock, 0) != 0 ||
		pthread_cond_init(&state->changed, 0) != 0) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus stream_run_threads(StreamState *state, SparkWeightdStreamSink sink,
	void *context, SparkWeightdStreamStats *stats)
{
	StreamReaderArg args[SPARK_WEIGHTD_STREAM_READERS];
	pthread_t readers[SPARK_WEIGHTD_STREAM_READERS];
	uint32_t launched = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	for (uint32_t i = 0u; i < state->readers; i++) {
		args[i].state = state;
		args[i].index = i;
		if (pthread_create(&readers[i], 0, stream_reader, &args[i]) != 0) {
			status = SPARK_STATUS_INTERNAL_ERROR;
			break;
		}
		launched++;
	}
	if (status == SPARK_STATUS_OK) {
		status = stream_consume(state, sink, context, stats);
	} else {
		(void)pthread_mutex_lock(&state->lock);
		state->stop = 1;
		(void)pthread_cond_broadcast(&state->changed);
		(void)pthread_mutex_unlock(&state->lock);
	}
	for (uint32_t i = 0u; i < launched; i++) {
		(void)pthread_join(readers[i], 0);
	}
	(void)pthread_cond_destroy(&state->changed);
	(void)pthread_mutex_destroy(&state->lock);
	return status;
}

SparkStatus SparkWeightdPackStream(const char *pack_path, int32_t fd, uint64_t bytes,
	SparkWeightdStreamSink sink, void *context, SparkWeightdStreamStats *stats)
{
	if (pack_path == 0 || fd < 0 || bytes == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (sink == 0 || stats == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	StreamState state;
	memset(stats, 0, sizeof(*stats));
	memset(&state, 0, sizeof(state));
	state.bytes = bytes;
	state.chunks = (bytes + SPARK_WEIGHTD_STREAM_CHUNK_BYTES - 1u) /
		SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
	state.readers = state.chunks < SPARK_WEIGHTD_STREAM_READERS
		? (uint32_t)state.chunks : SPARK_WEIGHTD_STREAM_READERS;
	uint32_t slot_count = state.chunks < SPARK_WEIGHTD_STREAM_DEPTH
		? (uint32_t)state.chunks : SPARK_WEIGHTD_STREAM_DEPTH;
	uint64_t start = receipt_now(CLOCK_MONOTONIC);
	SparkStatus status = stream_open(&state, pack_path, fd);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	stats->direct = (uint32_t)state.direct;
	uint32_t allocated = 0u;
	status = stream_alloc_slots(&state, slot_count, &allocated);
	if (status == SPARK_STATUS_OK) {
		status = stream_run_threads(&state, sink, context, stats);
	}
	for (uint32_t i = 0u; i < allocated; i++) {
		free(state.slots[i].buffer);
	}
	if (state.direct != 0) {
		(void)close(state.fd);
	}
	stats->elapsed_ns = receipt_now(CLOCK_MONOTONIC) - start;
	if (status == SPARK_STATUS_OK && stats->bytes != bytes) {
		status = SPARK_STATUS_IO_ERROR;
	}
	SPARK_RETURN(status);
}
