#define _DARWIN_C_SOURCE
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_weightd_spine.h"
#include "sparkpipe/spark_weightd_receipt.h"
#include "sparkpipe/spark_weightd_direct.h"
#include "sparkpipe/spark_weightd_device.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_ck128.h"
#include "sparkpipe/spark_gpu.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define SPINE_STREAM_BLOCK_BYTES (UINT64_C(16) << 20)
#define SPINE_STREAM_READERS 4u
#define SPINE_DIRECT_BATCH 256u

typedef struct SpineSink {
	const SparkWeightdManifest *manifest;
	const SparkWeightdDirectSpan *spans;
	uint8_t *destination;
	SparkSha256Context *hash;
	SparkCk128Context *quick;
	SparkWeightdSpinePace pace;
	void *pace_context;
	SparkWeightdSpineEnsure ensure;
	void *ensure_context;
	uint32_t pack_offsets;
	uint32_t index;
} SpineSink;

static uint32_t spine_span_valid(
	const SparkWeightdManifest *m, uint32_t idx, uint64_t pack_bytes, uint32_t pack_offsets)
{
	const SparkWeightdSpan *s = &m->spine[idx];
	if (s->bytes == 0u || s->bytes > (UINT64_MAX - s->offset) ||
		s->bytes > (UINT64_MAX - s->compact_offset))
		return 0u;
	if (pack_bytes != 0u && (s->offset + s->bytes) > pack_bytes)
		return 0u;
	if (pack_offsets == 0u && (s->compact_offset + s->bytes) > m->spine_allocation_bytes)
		return 0u;
	if (idx > 0u && s->offset < (m->spine[idx - 1u].offset + m->spine[idx - 1u].bytes))
		return 0u;
	return 1u;
}

static uint32_t spine_valid(
	const SparkWeightdManifest *m, uint64_t pack_bytes, uint32_t pack_offsets)
{
	uint32_t i;
	if (m->spine_count != 0u && m->spine == 0)
		return 0u;
	for (i = 0u; i < m->spine_count; i++)
		if (spine_span_valid(m, i, pack_bytes, pack_offsets) == 0u)
			return 0u;
	return 1u;
}

static SparkStatus spine_write_overlap(
	const SpineSink *sink,
	const SparkWeightdSpan *span,
	const uint8_t *buf,
	uint64_t off,
	uint64_t lim)
{
	uint64_t start = span->offset > off ? span->offset : off;
	uint64_t end = (span->offset + span->bytes) > lim ? lim : (span->offset + span->bytes);
	uint64_t placed = sink->pack_offsets != 0u ? span->offset : span->compact_offset;
	uint64_t dest_off;
	if (end <= start)
		return SPARK_STATUS_OK;
	if (sink->quick != 0)
		SparkCk128Update(sink->quick, buf + (start - off), (size_t)(end - start));
	dest_off = placed + (start - span->offset);
	if (sink->ensure != 0) {
		SparkStatus ready = sink->ensure(sink->ensure_context, dest_off, end - start);
		if (ready != SPARK_STATUS_OK)
			SPARK_RETURN(ready);
	}
	return SparkWeightdDeviceWrite(
		sink->destination + dest_off, buf + (start - off), end - start);
}

static SparkStatus spine_copy(SpineSink *sink, const uint8_t *buf, uint64_t off, uint32_t bytes)
{
	uint64_t lim = bytes > (UINT64_MAX - off) ? UINT64_MAX : (off + bytes);
	while (sink->index < sink->manifest->spine_count) {
		const SparkWeightdSpan *span = &sink->manifest->spine[sink->index];
		SparkStatus st;
		if (span->offset >= lim)
			break;
		st = spine_write_overlap(sink, span, buf, off, lim);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		if ((span->offset + span->bytes) > lim)
			break;
		sink->index++;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus spine_sink(
	void *ctx, uint32_t span_idx, uint64_t span_off, const uint8_t *data, uint64_t bytes)
{
	SpineSink *sink = ctx;
	if (sink->pace != 0) {
		SparkStatus paced = sink->pace(sink->pace_context, bytes);
		if (paced != SPARK_STATUS_OK)
			SPARK_RETURN(paced);
	}
	if (sink->hash != 0)
		SparkSha256Update(sink->hash, data, (size_t)bytes);
	return spine_copy(sink, data, sink->spans[span_idx].offset + span_off, (uint32_t)bytes);
}

static void spine_log_stream(const SparkWeightdDirectStats *stats, uint32_t hashed)
{
	if (stats->wall_ns == 0u)
		return;
	fprintf(stderr,
		"weightd spine-stream bytes=%" PRIu64 " seconds=%.3f gbps=%.2f direct=%" PRIu32
		" readers=%" PRIu32 " hashed=%" PRIu32 "\n",
		stats->bytes_read, (double)stats->wall_ns / 1e9,
		(double)stats->bytes_read / (double)stats->wall_ns,
		stats->direct, stats->readers, hashed);
}

static SparkStatus spine_run_batches(
	int32_t fd, SpineSink *sink, const SparkWeightdDirectSpan *single)
{
	SparkWeightdDirectSpan batch[SPINE_DIRECT_BATCH];
	const SparkWeightdManifest *m = sink->manifest;
	SparkWeightdDirect *direct = 0;
	SparkWeightdDirectStats part, total = { 0 };
	uint32_t is_direct = 0u, off = 0u, count = single != 0 ? 1u : m->spine_count;
	int32_t sfd;
	SparkStatus st;
	sink->index = 0u;
	if (count == 0u)
		return SPARK_STATUS_OK;
	sfd = SparkWeightdDirectReopen(fd, &is_direct);
	if (sfd < 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	st = SparkWeightdDirectCreate(SPINE_STREAM_BLOCK_BYTES, SPINE_STREAM_READERS, &direct);
	while (st == SPARK_STATUS_OK && off < count) {
		uint32_t n = count - off > SPINE_DIRECT_BATCH ? SPINE_DIRECT_BATCH : count - off, i;
		const SparkWeightdDirectSpan *sp = single != 0 ? single : batch;
		for (i = 0u; single == 0 && i < n; i++) {
			batch[i].offset = m->spine[off + i].offset;
			batch[i].bytes = m->spine[off + i].bytes;
		}
		sink->spans = sp;
		st = SparkWeightdDirectStream(direct, sfd, is_direct, sp, n, spine_sink, sink, &part);
		total.bytes_read += part.bytes_read;
		total.wall_ns += part.wall_ns;
		total.direct = part.direct;
		total.readers = part.readers;
		off += n;
	}
	if (st == SPARK_STATUS_OK)
		spine_log_stream(&total, (sink->hash != 0 || sink->quick != 0) ? 1u : 0u);
	SparkWeightdDirectDestroy(direct);
	(void)close(sfd);
	SPARK_RETURN(st);
}

static SparkStatus spine_stream_verified(
	const SparkWeightdSpineRequest *req, SpineSink *sink, char ck_hex[SPARK_CK128_HEX_BYTES])
{
	SparkSha256Context hash;
	SparkCk128Context quick;
	SparkWeightdDirectSpan whole = { 0u, req->pack_bytes };
	uint8_t digest[32], ck[16];
	char hex[SPARK_SHA256_HEX_BYTES];
	SparkStatus st;
	SparkCk128Initialize(&quick);
	SparkSha256Initialize(&hash);
	sink->hash = &hash;
	sink->quick = &quick;
	st = spine_run_batches(req->fd, sink, &whole);
	sink->hash = 0;
	sink->quick = 0;
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	SparkSha256Finalize(&hash, digest);
	SparkSha256DigestToHex(digest, hex);
	if (strcmp(hex, req->sha256) != 0) {
		fprintf(stderr, "weightd spine HASH MISMATCH path=%s expected=%s computed=%s\n",
			req->pack_path, req->sha256, hex);
		return SPARK_STATUS_HASH_MISMATCH;
	}
	SparkCk128Finalize(&quick, ck);
	SparkCk128DigestToHex(ck, ck_hex);
	return SPARK_STATUS_OK;
}

static uint32_t spine_receipt_has_ck(
	const SparkWeightdSpineRequest *req, const char *path, char ck_out[SPARK_CK128_HEX_BYTES])
{
	SparkWeightdReceipt rec;
	const char *reason = 0;
	if (path[0] == 0 || SparkWeightdReceiptLoad(path, &rec) != SPARK_STATUS_OK)
		return 0u;
	static const char client_tag[] = "client ";
	if (rec.ck128[0] == 0 || strncmp(rec.verifier, client_tag, sizeof(client_tag) - 1u) != 0)
		return 0u;
	if (strcmp(rec.sha256, req->sha256) != 0)
		return 0u;
	if (SparkWeightdReceiptCheck(req->pack_path, req->fd, 0, rec.ck128, &reason) != SPARK_STATUS_OK)
		return 0u;
	memcpy(ck_out, rec.ck128, sizeof(rec.ck128));
	return 1u;
}

static uint32_t spine_load_receipt_ck(
	const SparkWeightdSpineRequest *req,
	const struct stat *before,
	char ck_out[SPARK_CK128_HEX_BYTES])
{
	char primary[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
	char fallback[SPARK_WEIGHTD_RECEIPT_PATH_BYTES];
	if (SparkWeightdReceiptLocate(req->pack_path, before, primary, fallback) != SPARK_STATUS_OK)
		return 0u;
	if (spine_receipt_has_ck(req, primary, ck_out) != 0u)
		return 1u;
	return spine_receipt_has_ck(req, fallback, ck_out);
}

static SparkStatus spine_stream_quick(
	const SparkWeightdSpineRequest *req,
	SpineSink *sink,
	const char expected_ck[SPARK_CK128_HEX_BYTES])
{
	SparkCk128Context quick;
	uint8_t ck[16];
	char computed[SPARK_CK128_HEX_BYTES];
	SparkStatus st;
	SparkCk128Initialize(&quick);
	sink->quick = &quick;
	st = spine_run_batches(req->fd, sink, 0);
	sink->quick = 0;
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	SparkCk128Finalize(&quick, ck);
	SparkCk128DigestToHex(ck, computed);
	if (strcmp(computed, expected_ck) != 0) {
		fprintf(stderr, "weightd spine CK128 MISMATCH path=%s expected=%s computed=%s\n",
			req->pack_path, expected_ck, computed);
		return SPARK_STATUS_HASH_MISMATCH;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus spine_stream(
	const SparkWeightdSpineRequest *req,
	const struct stat *before,
	SpineSink *sink,
	char ck_hex[SPARK_CK128_HEX_BYTES])
{
	char expected_ck[SPARK_CK128_HEX_BYTES];
	const char *reason = "absent";
	SparkStatus st;
	ck_hex[0] = 0;
	st = SparkWeightdReceiptCheck(req->pack_path, req->fd, req->sha256, 0, &reason);
	if (st == SPARK_STATUS_OK && spine_load_receipt_ck(req, before, expected_ck) != 0u)
		return spine_stream_quick(req, sink, expected_ck);
	if (st == SPARK_STATUS_OK)
		reason = "missing spine ck128";
	fprintf(stderr, "weightd spine path=%s receipt=%s status=%s: full sha256 verification\n",
		req->pack_path, reason, SparkStatusToString(st));
	return spine_stream_verified(req, sink, ck_hex);
}

static uint32_t spine_req_valid(const SparkWeightdSpineRequest *req)
{
	if (req == 0 || req->pack_path == 0 || req->fd < 0 || req->manifest == 0)
		return 0u;
	if (req->sha256 == 0 || SparkSha256HexIsValid(req->sha256) == 0)
		return 0u;
	if (req->pack_bytes == 0u || req->pack_bytes > INT64_MAX)
		return 0u;
	return spine_valid(req->manifest, req->pack_bytes, 0u);
}

static SparkStatus spine_check_dest(
	const SparkWeightdManifest *m, const void *dst, uint64_t cap)
{
	if (m->spine_allocation_bytes > cap || cap > SIZE_MAX)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (m->spine_allocation_bytes != 0u && (dst == 0 || ((uintptr_t)dst & 255u) != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static void spine_save_receipt(
	const SparkWeightdSpineRequest *req, const struct stat *before, const char *ck_hex)
{
	SparkStatus st;
	if (ck_hex[0] == 0)
		return;
	st = SparkWeightdReceiptRecord(
		req->pack_path, req->fd, before, req->sha256, ck_hex, "client");
	if (st != SPARK_STATUS_OK)
		fprintf(stderr,
			"weightd spine path=%s receipt not written status=%s: the next load verifies again\n",
			req->pack_path, SparkStatusToString(st));
}

SparkStatus SparkWeightdSpineRun(const SparkWeightdSpineRequest *req)
{
	struct stat before, after;
	char ck_hex[SPARK_CK128_HEX_BYTES];
	SpineSink sink;
	SparkStatus st;
	if (spine_req_valid(req) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = spine_check_dest(req->manifest, req->destination, req->capacity);
	if (st != SPARK_STATUS_OK)
		return st;
	if (fstat(req->fd, &before) != 0 || S_ISREG(before.st_mode) == 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if (before.st_size < 0 || (uint64_t)before.st_size != req->pack_bytes)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	memset(&sink, 0, sizeof(sink));
	sink.manifest = req->manifest;
	sink.destination = req->destination;
	sink.ensure = req->ensure;
	sink.ensure_context = req->ensure_context;
	st = spine_stream(req, &before, &sink, ck_hex);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (fstat(req->fd, &after) != 0 || SparkWeightdPackStatSame(&before, &after) == 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	spine_save_receipt(req, &before, ck_hex);
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdSpinePreload(
	int32_t fd,
	const SparkWeightdManifest *manifest,
	void *device_base,
	SparkWeightdSpinePace pace,
	void *pace_context)
{
	SpineSink sink;
	if (fd < 0 || manifest == 0 || device_base == 0 || pace == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (spine_valid(manifest, 0u, 1u) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(&sink, 0, sizeof(sink));
	sink.manifest = manifest;
	sink.destination = device_base;
	sink.pace = pace;
	sink.pace_context = pace_context;
	sink.pack_offsets = 1u;
	SPARK_RETURN(spine_run_batches(fd, &sink, 0));
}
