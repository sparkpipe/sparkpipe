#ifndef SPARKPIPE_DSPARK_DRAFT_KERNELS_H
#define SPARKPIPE_DSPARK_DRAFT_KERNELS_H

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_draft_tree_pack.h"
#include "sparkpipe/spark_drafter_module.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "skl2_drafters_embedded.h"
#include "skl2_linear_embedded.h"
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPARK_DRAFTER_GRAPH_SLOTS 16u
#define SPARK_DRAFTER_TOPK_CHUNKS 16u
#define SPARK_DRAFTER_TOPK_BUCKETS 2048u
#define SPARK_DRAFTER_TOPK_LSB 32u
#define SPARK_DRAFTER_TOPK_THREADS 256u
#define DSPARK_PACK_MAGIC UINT32_C(0x4B505244)
#define DSPARK_PACK_VERSION 1u
#define DSPARK_PACK_ALIGNMENT 128u
#define DSPARK_PI 3.14159265358979323846
#define DSPARK_THREADS 256u
#define DSPARK_WARP 32u
#define DSPARK_WARPS (DSPARK_THREADS / DSPARK_WARP)
#define DSPARK_PICK_THREADS 1024u
#define DSPARK_SKINNY_ROWS_WIDE 16u
#define DSPARK_SKINNY_SPLIT_MAX_OUTPUTS 384u
#define DSPARK_RING_MAX_SEQ 1024u
#define DSPARK_PAGED_MAX_SEQ 64u
#define DSPARK_TREE_MAX_DRAFTS 16u

#define DSPARK_DEVICE(field, count) \
	(SparkGpuMalloc((void **)&(field), (size_t)(count) * sizeof(*(field))) == SPARK_GPU_SUCCESS)
#define DSPARK_HOST(field, count) \
	dspark_alloc_host((void **)&(field), (size_t)(count) * sizeof(*(field)))
#define DA_P(x) SG_P(x)
#define DA_U32(x) SG_U32(x)
#define DA_U64(x) SG_U64(x)
#define DA_F32(x) SG_F32(x)
#define DSPARK_DRAFTERS(id, gx, gy, bx, sh, stream, ...) \
	DRAFTERSSKL2_LAUNCH((id), (gx), (gy), 1u, (bx), 1u, (sh), (stream), __VA_ARGS__)
#define DSPARK_LAUNCH_2D(fn, id, gx, gy, bx, stream, ...) \
	fn((id), (gx), (gy), 1u, (bx), 1u, 0u, (stream), __VA_ARGS__)
#define DSPARK_LINEAR(id, gx, gy, bx, stream, ...) \
	DSPARK_LAUNCH_2D(LINEARSKL2_LAUNCH, (id), (gx), (gy), (bx), (stream), __VA_ARGS__)

typedef struct SparkDrafterGraphSlot {
	uint64_t key;
	uint64_t last_used;
	SparkGpuGraphExec exec;
	uint32_t valid;
	uint32_t warmed;
} SparkDrafterGraphSlot;

typedef struct SparkDrafterGraphCache {
	uint64_t clock;
	uint32_t disabled;
	uint32_t reserved;
	SparkDrafterGraphSlot slots[SPARK_DRAFTER_GRAPH_SLOTS];
} SparkDrafterGraphCache;

typedef SparkStatus (*SparkDrafterReplayFn)(void *ctx);

static inline void SparkDrafterGraphCacheDestroy(SparkDrafterGraphCache *cache)
{
	if (cache == 0) {
		return;
	}
	for (uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++) {
		if (cache->slots[i].valid != 0u && cache->slots[i].exec != 0) {
			(void)SparkGpuGraphExecDestroy(cache->slots[i].exec);
		}
		memset(&cache->slots[i], 0, sizeof(cache->slots[i]));
	}
}

static inline SparkDrafterGraphSlot *dspark_graph_find_key(SparkDrafterGraphCache *cache, uint64_t key)
{
	for (uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++) {
		SparkDrafterGraphSlot *s = &cache->slots[i];
		if ((s->valid != 0u || s->warmed != 0u) && s->key == key) {
			return s;
		}
	}
	return 0;
}

static inline SparkDrafterGraphSlot *dspark_graph_claim_slot(SparkDrafterGraphCache *cache, uint64_t key)
{
	SparkDrafterGraphSlot *slot = 0;
	for (uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++) {
		if (cache->slots[i].valid == 0u && cache->slots[i].warmed == 0u) {
			slot = &cache->slots[i];
			break;
		}
	}
	if (slot == 0) {
		slot = &cache->slots[0];
		for (uint32_t i = 1u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++) {
			if (cache->slots[i].last_used < slot->last_used) {
				slot = &cache->slots[i];
			}
		}
		if (slot->valid != 0u && slot->exec != 0) {
			(void)SparkGpuGraphExecDestroy(slot->exec);
		}
		memset(slot, 0, sizeof(*slot));
	}
	slot->key = key;
	slot->warmed = 1u;
	slot->last_used = ++cache->clock;
	return slot;
}

static inline SparkStatus dspark_graph_capture_launch(
	SparkDrafterGraphCache *cache, SparkDrafterGraphSlot *slot, SparkGpuStream stream,
	SparkDrafterReplayFn replay, void *ctx)
{
	SparkGpuGraph graph = 0;
	SparkGpuGraphExec exec = 0;
	if (SparkGpuStreamBeginCapture(stream, SPARK_GPU_CAPTURE_MODE_THREAD_LOCAL) != SPARK_GPU_SUCCESS) {
		cache->disabled = 1u;
		return replay(ctx);
	}
	SparkStatus status = replay(ctx);
	if (SparkGpuStreamEndCapture(stream, &graph) != SPARK_GPU_SUCCESS || status != SPARK_STATUS_OK || graph == 0) {
		if (graph != 0) {
			(void)SparkGpuGraphDestroy(graph);
		}
		cache->disabled = 1u;
		return replay(ctx);
	}
	int32_t inst_ok = (SparkGpuGraphInstantiate(&exec, graph, UINT64_C(0)) == SPARK_GPU_SUCCESS && exec != 0) ? 1 : 0;
	(void)SparkGpuGraphDestroy(graph);
	if (inst_ok == 0) {
		cache->disabled = 1u;
		return replay(ctx);
	}
	if (SparkGpuGraphUpload(exec, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuGraphLaunch(exec, stream) != SPARK_GPU_SUCCESS) {
		(void)SparkGpuGraphExecDestroy(exec);
		cache->disabled = 1u;
		return replay(ctx);
	}
	slot->exec = exec;
	slot->valid = 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkDrafterGraphRun(
	SparkDrafterGraphCache *cache, SparkGpuStream stream, uint64_t key, SparkDrafterReplayFn replay, void *ctx)
{
	if (cache == 0 || cache->disabled != 0u) {
		return replay(ctx);
	}
	SparkDrafterGraphSlot *slot = dspark_graph_find_key(cache, key);
	if (slot != 0 && slot->valid != 0u) {
		slot->last_used = ++cache->clock;
		return SparkGpuGraphLaunch(slot->exec, stream) == SPARK_GPU_SUCCESS
			? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if (slot == 0) {
		(void)dspark_graph_claim_slot(cache, key);
		return replay(ctx);
	}
	slot->last_used = ++cache->clock;
	return dspark_graph_capture_launch(cache, slot, stream, replay, ctx);
}

typedef struct SparkDrafterTopkBf16Workspace {
	uint32_t *hist;
	uint32_t *chunk_gt;
	uint32_t *chunk_lsb;
	uint32_t max_rows;
} SparkDrafterTopkBf16Workspace;

typedef enum DsparkNormMode {
	DSPARK_NORM_F32 = 0,
	DSPARK_NORM_BF16_OUT = 1,
	DSPARK_NORM_BF16_BOTH = 2
} DsparkNormMode;

static inline bool dspark_alloc_host(void **ptr, size_t bytes)
{
	return SparkGpuMallocHost(ptr, bytes) == SPARK_GPU_SUCCESS;
}
#define DsparkAllocHost dspark_alloc_host

static inline void DsparkFreeDeviceBuffers(void *const *bufs, uint32_t n)
{
	for (uint32_t i = 0u; i < n; i++) {
		(void)SparkGpuFree(bufs[i]);
	}
}

static inline void DsparkFreeHostBuffers(void *const *bufs, uint32_t n)
{
	for (uint32_t i = 0u; i < n; i++) {
		if (bufs[i] != 0) {
			(void)SparkGpuFreeHost(bufs[i]);
		}
	}
}

static inline SparkStatus dspark_topk_bf16_alloc(SparkDrafterTopkBf16Workspace *ws, uint32_t max_rows)
{
	memset(ws, 0, sizeof(*ws));
	ws->max_rows = max_rows;
	if (!DSPARK_DEVICE(ws->hist, (uint64_t)max_rows * SPARK_DRAFTER_TOPK_BUCKETS) ||
			!DSPARK_DEVICE(ws->chunk_gt, (uint64_t)max_rows * SPARK_DRAFTER_TOPK_CHUNKS) ||
			!DSPARK_DEVICE(ws->chunk_lsb, (uint64_t)max_rows * SPARK_DRAFTER_TOPK_CHUNKS * SPARK_DRAFTER_TOPK_LSB)) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	return SPARK_STATUS_OK;
}

static inline void dspark_topk_bf16_free(SparkDrafterTopkBf16Workspace *ws)
{
	if (ws == 0) {
		return;
	}
	(void)SparkGpuFree(ws->hist);
	(void)SparkGpuFree(ws->chunk_gt);
	(void)SparkGpuFree(ws->chunk_lsb);
	memset(ws, 0, sizeof(*ws));
}

#define DSPARK_TOPK_LAUNCH_PARAMS \
	const uint16_t *logits, uint32_t rows, uint32_t vocab, uint32_t k, \
	const SparkDrafterTopkBf16Workspace *ws, uint32_t *out, SparkGpuStream s

static inline SparkStatus dspark_topk_bf16_launch(DSPARK_TOPK_LAUNCH_PARAMS)
{
	if (rows == 0u || rows > ws->max_rows || k == 0u || k > vocab) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	size_t hbytes = (size_t)rows * SPARK_DRAFTER_TOPK_BUCKETS * sizeof(uint32_t);
	size_t lbytes = (size_t)rows * SPARK_DRAFTER_TOPK_CHUNKS * SPARK_DRAFTER_TOPK_LSB * sizeof(uint32_t);
	if (SparkGpuMemsetAsync(ws->hist, 0, hbytes, s) != SPARK_GPU_SUCCESS ||
			SparkGpuMemsetAsync(ws->chunk_lsb, 0, lbytes, s) != SPARK_GPU_SUCCESS) {
		return SPARK_STATUS_IO_ERROR;
	}
	SparkGpuError e1 = DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_topk_bf16_pass1_256, SPARK_DRAFTER_TOPK_CHUNKS, rows,
		SPARK_DRAFTER_TOPK_THREADS, 0u, s, DA_P(logits), DA_P(ws->hist), DA_U32(vocab));
	SparkGpuError e2 = DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_topk_bf16_pass2_256, SPARK_DRAFTER_TOPK_CHUNKS, rows,
		SPARK_DRAFTER_TOPK_THREADS, 0u, s, DA_P(logits), DA_P(ws->hist),
		DA_P(ws->chunk_gt), DA_P(ws->chunk_lsb), DA_U32(vocab), DA_U32(k));
	SparkGpuError e3 = DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_topk_bf16_pass3_256, SPARK_DRAFTER_TOPK_CHUNKS, rows,
		SPARK_DRAFTER_TOPK_THREADS, 0u, s, DA_P(logits), DA_P(ws->hist),
		DA_P(ws->chunk_gt), DA_P(ws->chunk_lsb), DA_P(out), DA_U32(vocab), DA_U32(k));
	if (e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS || e3 != SPARK_GPU_SUCCESS) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkReadback(void *host, const void *device, size_t bytes)
{
	if (SparkGpuMemcpy(host, device, bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkSettle(SparkGpuStream s, SparkStatus st)
{
	if (SparkGpuStreamSynchronize(s) != SPARK_GPU_SUCCESS && st == SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return st;
}

static inline SparkStatus DsparkRefuse(SparkDrafterModuleBind *b, SparkStatus st, const char *fmt, const char *d)
{
	if (b != 0) {
		snprintf(b->text, sizeof(b->text), fmt, d);
	}
	SPARK_FAIL(st);
}

static inline int32_t DsparkMember(const SparkJsonDocument *d, int32_t o, const char *n)
{
	return o < 0 ? -1 : SparkJsonFindObjectMember(d, o, n);
}

static inline double DsparkYarnScale(double s, double w)
{
	return (s <= 1.0 || w == 0.0) ? 1.0 : 0.1 * w * log(s) + 1.0;
}

static inline float DsparkGetFloatOpt(const SparkJsonDocument *d, int32_t o, const char *n, float fb)
{
	int32_t t = DsparkMember(d, o, n);
	float v = fb;
	if (t >= 0) {
		(void)SparkJsonGetFloat(d, t, &v);
	}
	return v;
}

static inline SparkStatus DsparkGetFloatReq(
	const SparkJsonDocument *d, int32_t o, const char *n, float *out, bool pos)
{
	int32_t t = DsparkMember(d, o, n);
	if (t < 0 || SparkJsonGetFloat(d, t, out) != SPARK_STATUS_OK || (pos && *out <= 0.0f)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkGetU32Bound(
	const SparkJsonDocument *d, int32_t o, const char *n, uint64_t lim, uint32_t *out)
{
	uint64_t v = 0u;
	int32_t t = DsparkMember(d, o, n);
	if (t < 0 || SparkJsonGetUInt64(d, t, &v) != SPARK_STATUS_OK || v >= lim) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	*out = (uint32_t)v;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkCheckStrArray(
	const SparkJsonDocument *d, int32_t arr, uint32_t n, const char *val)
{
	if (arr < 0 || SparkJsonGetArrayElementCount(d, arr) != n) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	for (uint32_t i = 0u; i < n; i++) {
		int32_t it = SparkJsonGetArrayElement(d, arr, (int32_t)i);
		if (it < 0 || !SparkJsonStringEquals(d, it, val)) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t dspark_manifest_hdr_ok(uint32_t magic, uint32_t ver, uint64_t bytes)
{
	if (magic != DSPARK_PACK_MAGIC && magic != SPARK_NAMED_PACK_MAGIC) {
		return 0u;
	}
	return (ver == DSPARK_PACK_VERSION && bytes != 0u && bytes <= (UINT64_C(64) << 20)) ? 1u : 0u;
}

static inline SparkStatus dspark_open_manifest(
	const char *path, SparkJsonDocument *doc, uint64_t *payload_base)
{
	uint8_t hdr[16];
	uint32_t magic = 0u, ver = 0u;
	uint64_t bytes = 0u;
	FILE *f = fopen(path, "rb");
	if (f == 0) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	if (fread(hdr, 1u, sizeof(hdr), f) != sizeof(hdr)) {
		(void)fclose(f);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	memcpy(&magic, hdr, sizeof(magic));
	memcpy(&ver, hdr + sizeof(magic), sizeof(ver));
	memcpy(&bytes, hdr + sizeof(magic) + sizeof(ver), sizeof(bytes));
	if (dspark_manifest_hdr_ok(magic, ver, bytes) == 0u) {
		(void)fclose(f);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	char *txt = (char *)malloc((size_t)bytes);
	size_t got = txt != 0 ? fread(txt, 1u, (size_t)bytes, f) : 0u;
	(void)fclose(f);
	if (txt == 0 || got != (size_t)bytes) {
		free(txt);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	SparkStatus st = SparkJsonParseText(txt, (size_t)bytes, doc);
	free(txt);
	*payload_base = (sizeof(hdr) + bytes + DSPARK_PACK_ALIGNMENT - 1u) /
		DSPARK_PACK_ALIGNMENT * DSPARK_PACK_ALIGNMENT;
	if (st != SPARK_STATUS_OK) {
		SPARK_FAIL(st);
	}
	return SPARK_STATUS_OK;
}
#define DsparkLoadManifest dspark_open_manifest

#define DSPARK_TENSOR_BYTES_PARAMS \
	SparkWeightdLazyPack *pack, const SparkJsonDocument *doc, uint64_t base, const char *tag, \
	const char *name, uint64_t expected_bytes, const void **ptr

static inline SparkStatus DsparkTensorBytes(DSPARK_TENSOR_BYTES_PARAMS)
{
	const int32_t tensors = SparkJsonFindObjectMember(doc, SparkJsonGetRootToken(doc), "tensors");
	const int32_t entry = DsparkMember(doc, tensors, name);
	const int32_t off_t = DsparkMember(doc, entry, "offset");
	const int32_t byt_t = DsparkMember(doc, entry, "bytes");
	uint64_t off = 0u, bytes = 0u;
	const void *slice = 0;
	int32_t ok = (off_t >= 0 && byt_t >= 0 &&
		SparkJsonGetUInt64(doc, off_t, &off) == SPARK_STATUS_OK &&
		SparkJsonGetUInt64(doc, byt_t, &bytes) == SPARK_STATUS_OK) ? 1 : 0;
	if (ok == 0 || bytes != expected_bytes || off > UINT64_MAX - base) {
		fprintf(stderr, "%s: pack tensor %s is missing or is not %" PRIu64 " bytes\n",
			tag, name, expected_bytes);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (SparkWeightdLazyPackSlice(pack, base + off, bytes, &slice) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	*ptr = slice;
	return SPARK_STATUS_OK;
}

#define DSPARK_TENSOR_BF16_PARAMS \
	SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, const char *t, \
	const char *n, uint64_t elems, const uint16_t **ptr

static inline SparkStatus DsparkTensorBf16(DSPARK_TENSOR_BF16_PARAMS)
{
	if (elems > UINT64_MAX / sizeof(uint16_t)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	const void *s = 0;
	SparkStatus st = DsparkTensorBytes(p, d, b, t, n, elems * sizeof(uint16_t), &s);
	if (st == SPARK_STATUS_OK) {
		*ptr = (const uint16_t *)s;
	}
	return st;
}

typedef struct DsparkExpectedU64 {
	int32_t object;
	const char *name;
	uint64_t value;
} DsparkExpectedU64;

typedef struct DsparkExpectedBool {
	int32_t object;
	const char *name;
	bool value;
} DsparkExpectedBool;

typedef struct DsparkBf16Spec {
	const char *name;
	uint64_t elements;
	const uint16_t **pointer;
} DsparkBf16Spec;

static inline SparkStatus DsparkCheckU64Table(
	const SparkJsonDocument *d, const char *tag, const DsparkExpectedU64 *items, uint32_t n)
{
	for (uint32_t i = 0u; i < n; i++) {
		uint64_t v = 0u;
		int32_t t = DsparkMember(d, items[i].object, items[i].name);
		if (t < 0 || SparkJsonGetUInt64(d, t, &v) != SPARK_STATUS_OK || v != items[i].value) {
			fprintf(stderr, "%s: checkpoint_config %s is not %" PRIu64 ", the shape this module is built for\n",
				tag, items[i].name, items[i].value);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkCheckBoolTable(
	const SparkJsonDocument *d, const char *tag, const DsparkExpectedBool *items, uint32_t n)
{
	for (uint32_t i = 0u; i < n; i++) {
		bool fl = false;
		int32_t t = DsparkMember(d, items[i].object, items[i].name);
		if (t < 0 || SparkJsonGetBoolean(d, t, &fl) != SPARK_STATUS_OK || fl != items[i].value) {
			fprintf(stderr, "%s: checkpoint_config %s does not match module contract\n",
				tag, items[i].name);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

#define DSPARK_LOAD_BF16_PARAMS \
	SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, const char *t, \
	const DsparkBf16Spec *sp, uint32_t n

static inline SparkStatus DsparkLoadBf16Table(DSPARK_LOAD_BF16_PARAMS)
{
	for (uint32_t i = 0u; i < n; i++) {
		SparkStatus st = DsparkTensorBf16(p, d, b, t, sp[i].name, sp[i].elements, sp[i].pointer);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

#define DSPARK_LOAD_PFX_BF16_PARAMS \
	SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, const char *t, \
	const char *fmt, uint32_t l, const DsparkBf16Spec *sp, uint32_t n

static inline SparkStatus dspark_load_pfx_bf16(DSPARK_LOAD_PFX_BF16_PARAMS)
{
	for (uint32_t i = 0u; i < n; i++) {
		char nm[128];
		snprintf(nm, sizeof(nm), fmt, l, sp[i].name);
		SparkStatus st = DsparkTensorBf16(p, d, b, t, nm, sp[i].elements, sp[i].pointer);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t dspark_gemm_shape_ok(
	const uint16_t *w, const uint16_t *in, const uint16_t *ob, const float *of, const uint32_t dims[3])
{
	if (w == 0 || in == 0 || (ob == 0) == (of == 0)) {
		return 0u;
	}
	if (dims[0] == 0u || dims[1] == 0u || dims[2] == 0u || (dims[1] & 7u) != 0u) {
		return 0u;
	}
	return ((((uintptr_t)w | (uintptr_t)in) & 15u) == 0u) ? 1u : 0u;
}

#define DSPARK_STREAM_GEMM_PARAMS \
	const uint16_t *w, const uint16_t *in, uint16_t *ob, float *of, \
	uint32_t r, uint32_t id, uint32_t od, uint32_t mps, SparkGpuStream s

static inline SparkStatus DsparkStreamGemmBf16(DSPARK_STREAM_GEMM_PARAMS)
{
	const uint32_t dims[3] = {r, id, od};
	if (mps == 0u || (od & 1u) != 0u || dspark_gemm_shape_ok(w, in, ob, of, dims) == 0u ||
			((((uintptr_t)ob | (uintptr_t)of) & 7u) != 0u)) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkGpuError err = DSPARK_LINEAR(
		LINEARSKL2_std_gemm_mma_bf16_128, (od + 63u) / 64u, (r + 63u) / 64u, 128u, s,
		DA_P(w), DA_P(in), DA_P(ob), DA_P(of), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0),
		DA_U32(((uint64_t)od * id * 2u) >> 4u), DA_U32(0u), DA_U32(0u), DA_U32(1u),
		DA_U32(0u), DA_U32(r), DA_U32(0xffffffffu), DA_U32(id), DA_U32(od), DA_U32(od), DA_U32(0u));
	if (err != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t dspark_skinny_idx(uint32_t r)
{
	if (r <= 1u) {
		return 0u;
	}
	if (r <= 4u) {
		return 1u;
	}
	return r <= 8u ? 2u : 3u;
}

static inline SparkStatus DsparkDenseBf16(DSPARK_STREAM_GEMM_PARAMS)
{
	static const uint32_t kTiles[4] = {1u, 4u, 8u, 16u};
	static const uint32_t kSp[4] = {
		LINEARSKL2_std_linear_skinny_split_bf16_r1,
		LINEARSKL2_std_linear_skinny_split_bf16_256,
		LINEARSKL2_std_linear_skinny_split_bf16_r8,
		LINEARSKL2_std_linear_skinny_split_bf16_r16
	};
	static const uint32_t kDn[4] = {
		LINEARSKL2_std_linear_skinny_dense_bf16_r1,
		LINEARSKL2_std_linear_skinny_dense_bf16,
		LINEARSKL2_std_linear_skinny_dense_bf16_r8,
		LINEARSKL2_std_linear_skinny_dense_bf16_r16
	};
	if (r > DSPARK_SKINNY_ROWS_WIDE) {
		return DsparkStreamGemmBf16(w, in, ob, of, r, id, od, mps, s);
	}
	const uint32_t dims[3] = {r, id, od};
	if (dspark_gemm_shape_ok(w, in, ob, of, dims) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint32_t ri = dspark_skinny_idx(r), gy = (r + kTiles[ri] - 1u) / kTiles[ri];
	if (od <= DSPARK_SKINNY_SPLIT_MAX_OUTPUTS && id / 8u >= DSPARK_THREADS) {
		SparkGpuError es = DSPARK_LINEAR(
			kSp[ri], od, gy, DSPARK_THREADS, s, DA_P(w), DA_P(in), DA_P(ob), DA_P(of),
			DA_P(0), DA_P(0), DA_P(0), DA_U32(0u), DA_U32(r), DA_U32(id), DA_U32(od), DA_U32(od), DA_U32(0u));
		return es == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	SparkGpuError ed = DSPARK_LINEAR(
		kDn[ri], (od + 7u) / 8u, gy, DSPARK_THREADS, s, DA_P(w), DA_P(in), DA_P(ob), DA_P(of),
		DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0),
		DA_U32(0u), DA_U32(r), DA_U32(id), DA_U32(od), DA_U32(od), DA_U32(0u), DA_U32(0u));
	return ed == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

#define DSPARK_GEMM_BF16_PARAMS \
	const uint16_t *w, const uint16_t *in, uint16_t *out, \
	uint32_t r, uint32_t id, uint32_t od, uint32_t mps, SparkGpuStream s

static inline SparkStatus DsparkGemm(DSPARK_GEMM_BF16_PARAMS)
{
	return DsparkDenseBf16(w, in, out, (float *)0, r, id, od, mps, s);
}

#define DSPARK_GEMM_F32_PARAMS \
	const uint16_t *w, const uint16_t *in, float *out, \
	uint32_t r, uint32_t id, uint32_t od, uint32_t mps, SparkGpuStream s

static inline SparkStatus DsparkGemmF32(DSPARK_GEMM_F32_PARAMS)
{
	return DsparkDenseBf16(w, in, (uint16_t *)0, out, r, id, od, mps, s);
}

#define DSPARK_SKINNY_MXFP8_PARAMS \
	const uint8_t *w, const uint8_t *sc, const uint16_t *a, uint16_t *ob, \
	uint32_t r, uint32_t id, uint32_t od, uint32_t kg, SparkGpuStream s

static inline SparkStatus DsparkSkinnyMxfp8(DSPARK_SKINNY_MXFP8_PARAMS)
{
	static const uint32_t kTiles[4] = {1u, 4u, 8u, 16u};
	static const uint32_t kMx[4] = {
		LINEARSKL2_std_linear_skinny_dense_mxfp8_r1,
		LINEARSKL2_std_linear_skinny_dense_mxfp8,
		LINEARSKL2_std_linear_skinny_dense_mxfp8_r8,
		LINEARSKL2_std_linear_skinny_dense_mxfp8_r16
	};
	if (w == 0 || sc == 0 || a == 0 || ob == 0) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (r == 0u || r > DSPARK_SKINNY_ROWS_WIDE || id == 0u || od == 0u) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ((id & 15u) != 0u || ((((uintptr_t)w | (uintptr_t)a) & 15u) != 0u)) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint32_t ri = dspark_skinny_idx(r);
	SparkGpuError err = DSPARK_LINEAR(
		kMx[ri], (od + 7u) / 8u, (r + kTiles[ri] - 1u) / kTiles[ri], DSPARK_THREADS, s,
		DA_P(w), DA_P(a), DA_P(ob), DA_P(0), DA_P(sc), DA_P(0), DA_P(0), DA_P(0), DA_P(0),
		DA_U32(0u), DA_U32(r), DA_U32(id), DA_U32(od), DA_U32(od), DA_U32(0u), DA_U32(id / kg));
	if (err != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus dspark_check_lane_vram(const SparkDrafterModuleLane *lane, SparkDrafterModuleBind *bind)
{
	size_t fb = 0u, tb = 0u;
	SparkStatus st = SparkDeviceInitialize(0);
	if ((st != SPARK_STATUS_OK && st != SPARK_STATUS_DUPLICATE) || SparkGpuMemGetInfo(&fb, &tb) != SPARK_GPU_SUCCESS) {
		return DsparkRefuse(bind, SPARK_STATUS_IO_ERROR, "lane %s cannot read the device's free memory", lane->lane_name);
	}
	bind->device_free_bytes = (uint64_t)fb;
	bind->device_total_bytes = (uint64_t)tb;
	uint32_t ovf = (lane->pack_bytes > UINT64_MAX - 255u ||
		lane->context_bytes > UINT64_MAX - (lane->pack_bytes + 255u)) ? 1u : 0u;
	uint64_t need = ovf != 0u ? UINT64_MAX : (lane->pack_bytes + 255u + lane->context_bytes);
	if (ovf != 0u || need > (uint64_t)fb) {
		snprintf(bind->text, sizeof(bind->text),
			"lane %s needs %" PRIu64 " bytes of device memory "
			"(pack %" PRIu64 " + context cap %" PRIu64 "), %" PRIu64 " of %" PRIu64 " free",
			lane->lane_name, need, lane->pack_bytes, lane->context_bytes, (uint64_t)fb, (uint64_t)tb);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

#define DSPARK_BIND_LANE_PARAMS \
	const SparkDrafterModuleLane *lane, uint64_t min_ctx, const char *below_fmt, \
	SparkDrafterModuleBind *bind, SparkWeightdLazyPack **pack_out, SparkGpuStream *stream_out, uint64_t *started_out

static inline SparkStatus dspark_bind_lane_pack(DSPARK_BIND_LANE_PARAMS)
{
	SparkWeightdLazyAttachRequest req;
	SparkWeightdLazyPackOptions opt;
	if (lane == 0 || lane->abi_version != SPARK_DRAFTER_MODULE_ABI_VERSION || lane->descriptor_bytes < sizeof(*lane)) {
		return DsparkRefuse(bind, SPARK_STATUS_ABI_MISMATCH, "the lane descriptor is not drafter ABI %s", "1");
	}
	SparkStatus st = dspark_check_lane_vram(lane, bind);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (lane->context_bytes < min_ctx) {
		return DsparkRefuse(bind, SPARK_STATUS_INVALID_ARGUMENT, below_fmt, lane->lane_name);
	}
	memset(&req, 0, sizeof(req));
	memset(&opt, 0, sizeof(opt));
	req.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	req.identity.arena_bytes = lane->pack_bytes;
	snprintf(req.identity.model, sizeof(req.identity.model), "%s", lane->model);
	snprintf(req.identity.revision, sizeof(req.identity.revision), "%s", lane->revision);
	snprintf(req.identity.pack_sha256, sizeof(req.identity.pack_sha256), "%s", lane->pack_sha256);
	snprintf(req.pack_path, sizeof(req.pack_path), "%s", lane->pack_path);
	opt.timeout_nanoseconds = lane->timeout_ns;
	*started_out = SparkMonotonicNs();
	st = SparkWeightdLazyPackCreate(lane->weightd_socket, &req, &opt, pack_out);
	if (st != SPARK_STATUS_OK) {
		snprintf(bind->text, sizeof(bind->text), "lane %s: the pack %s did not bind", lane->lane_name, lane->pack_path);
		SPARK_FAIL(st);
	}
	if (stream_out != 0 && SparkGpuStreamCreateWithFlags(stream_out, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}
#define DsparkValidateLaneAndBindPack dspark_bind_lane_pack

typedef SparkStatus (*DsparkCloseFn)(void *state);
typedef SparkStatus (*DsparkInitFn)(void *state, const SparkDrafterModuleLane *lane);
typedef uint32_t (*DsparkCapFn)(const void *state);

#define DSPARK_OPEN_PARAMS \
	const SparkDrafterModuleLane *lane, uint64_t min_ctx, const char *below_fmt, const char *bad_fmt, \
	bool show_win, void **state_out, SparkDrafterModuleBind *bind, void *state, \
	SparkWeightdLazyPack **pack_slot, SparkGpuStream *stream_slot, \
	DsparkCloseFn close_fn, DsparkInitFn init_fn, DsparkCapFn cap_fn

static inline SparkStatus DsparkDrafterOpen(DSPARK_OPEN_PARAMS)
{
	uint64_t started = 0u;
	*state_out = 0;
	if (state == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	SparkStatus st = dspark_bind_lane_pack(lane, min_ctx, below_fmt, bind, pack_slot, stream_slot, &started);
	if (st != SPARK_STATUS_OK) {
		(void)close_fn(state);
		SPARK_FAIL(st);
	}
	st = init_fn(state, lane);
	if (st != SPARK_STATUS_OK) {
		snprintf(bind->text, sizeof(bind->text), bad_fmt, lane->lane_name, lane->pack_path);
		(void)close_fn(state);
		SPARK_FAIL(st);
	}
	bind->bind_ns = SparkMonotonicNs() - started;
	bind->device_bytes = (*pack_slot)->spine_allocation_bytes;
	bind->first_hold = (*pack_slot)->attached.loaded_from_pack;
	if (show_win) {
		uint32_t wins = cap_fn != 0 ? cap_fn(state) : 0u;
		snprintf(bind->text, sizeof(bind->text), "lane %s bound %s with %u sequence windows",
			lane->lane_name, lane->pack_path, wins);
	} else {
		snprintf(bind->text, sizeof(bind->text), "lane %s bound %s", lane->lane_name, lane->pack_path);
	}
	*state_out = state;
	return SPARK_STATUS_OK;
}

#define DSPARK_RMS_BF16_PARAMS \
	bool rnd, const uint16_t *in, const uint16_t *w, uint16_t *out, \
	uint32_t r, uint32_t dim, float eps, SparkGpuStream s

static inline SparkGpuError DsparkLaunchRmsBf16(DSPARK_RMS_BF16_PARAMS)
{
	if (rnd) {
		return DSPARK_DRAFTERS(
			DRAFTERSSKL2_bf16_rmsnorm_pdl_bf16x8, r, 1u, DSPARK_THREADS, 0u, s,
			DA_P(in), DA_P(w), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps));
	}
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8, r, 1u, DSPARK_THREADS, 0u, s,
		DA_P(in), DA_P(0), DA_P(w), DA_P(0), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps));
}

#define DSPARK_RES_RMS_BF16_PARAMS \
	bool rnd, const uint16_t *base, const uint16_t *add, const uint16_t *w, \
	uint16_t *res, uint16_t *out, uint32_t r, uint32_t dim, float eps, SparkGpuStream s

static inline SparkGpuError dspark_res_rms_bf16(DSPARK_RES_RMS_BF16_PARAMS)
{
	uint32_t kid = rnd
		? DRAFTERSSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8
		: DRAFTERSSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8;
	return DSPARK_DRAFTERS(
		kid, r, 1u, DSPARK_THREADS, 0u, s,
		DA_P(base), DA_P(add), DA_P(w), DA_P(res), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps));
}

#define DSPARK_RMS_F32_PARAMS \
	const float *in, const uint16_t *add, const uint16_t *w, uint16_t *out, \
	uint32_t r, uint32_t dim, float eps, SparkGpuStream s

static inline SparkGpuError DsparkLaunchRmsF32(DSPARK_RMS_F32_PARAMS)
{
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_rms_f32_in_256, r, 1u, DSPARK_THREADS, 0u, s,
		DA_P(in), DA_P(add), DA_P(0), DA_P(w), DA_P(out), DA_P(0), DA_U32(dim), DA_F32(eps));
}

#define DSPARK_BIN_OP_PARAMS \
	const uint16_t *b, const uint16_t *a, uint16_t *o, uint32_t bl, uint32_t n, SparkGpuStream s

static inline SparkGpuError DsparkLaunchResidual(DSPARK_BIN_OP_PARAMS)
{
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_residual_out_256, bl, 1u, DSPARK_THREADS, 0u, s,
		DA_P(b), DA_P(a), DA_P(0), DA_P(o), DA_U32(0u), DA_U32(n), DA_F32(0.0f));
}

static inline SparkGpuError DsparkLaunchSwiglu(DSPARK_BIN_OP_PARAMS)
{
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_swiglu_sep_256, bl, 1u, DSPARK_THREADS, 0u, s,
		DA_P(b), DA_P(a), DA_P(0), DA_P(o), DA_U32(0u), DA_U32(n), DA_F32(0.0f));
}

#define DSPARK_EMBED_BF16_PARAMS \
	const uint16_t *e, const uint32_t *a, const uint32_t *m, uint16_t *h, \
	uint32_t r, uint32_t d, SparkGpuStream s

static inline SparkGpuError DsparkLaunchEmbedBf16(DSPARK_EMBED_BF16_PARAMS)
{
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_embed_bf16_256, r, 1u, DSPARK_THREADS, 0u, s,
		DA_P(e), DA_P(a), DA_P(m), DA_P(h), DA_U32(d));
}

#define DSPARK_EMBED_F32_PARAMS \
	const uint16_t *e, const uint32_t *a, const uint32_t *m, float *h, \
	uint32_t r, uint32_t d, SparkGpuStream s

static inline SparkGpuError DsparkLaunchEmbedF32(DSPARK_EMBED_F32_PARAMS)
{
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_embed_f32_256, r, 1u, DSPARK_THREADS, 0u, s,
		DA_P(e), DA_P(a), DA_P(m), DA_P(h), DA_U32(d));
}

#define DSPARK_HEAD_ROPE_RING_PARAMS \
	uint32_t ht, uint32_t hd, uint32_t win, uint32_t cols, DsparkNormMode mode, \
	const uint16_t *in, const uint16_t *w, const float *inv, float gain, const uint32_t *pos, \
	uint32_t r, uint32_t heads, float eps, uint16_t *out, uint16_t *ck, \
	const uint64_t *cp, const uint32_t *bp, uint64_t loff, uint32_t ring, SparkGpuStream s

static inline SparkGpuError dspark_launch_norm_rope(DSPARK_HEAD_ROPE_RING_PARAMS)
{
	uint32_t kid = ht == 64u
		? DRAFTERSSKL2_draft_head_norm_rope_ring_64
		: DRAFTERSSKL2_draft_head_norm_rope_ring_128;
	return DSPARK_DRAFTERS(
		kid, r * heads, 1u, ht, 0u, s,
		DA_P(in), DA_P(w), DA_P(inv), DA_P(pos), DA_P(out), DA_P(ck), DA_P(cp), DA_P(bp),
		DA_U64(loff), DA_U32(heads), DA_U32(hd), DA_U32(win), DA_U32(cols),
		DA_U32(mode), DA_U32(ring), DA_F32(gain), DA_F32(eps));
}
#define DsparkLaunchHeadNormRopeRing dspark_launch_norm_rope

#define DSPARK_STORE_RING_PARAMS \
	uint32_t kvw, uint32_t hd, uint32_t win, uint32_t cols, const uint16_t *v, const uint32_t *pos, \
	const uint64_t *cp, const uint32_t *bp, uint64_t loff, uint16_t *cache, uint32_t r, SparkGpuStream s

static inline SparkGpuError dspark_launch_store_ring(DSPARK_STORE_RING_PARAMS)
{
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_store_values_ring_256, r, 1u, DSPARK_THREADS, 0u, s,
		DA_P(v), DA_P(pos), DA_P(cp), DA_P(bp), DA_P(cache),
		DA_U64(loff), DA_U32(kvw), DA_U32(hd), DA_U32(win), DA_U32(cols));
}
#define DsparkLaunchStoreValuesRing dspark_launch_store_ring

#define DSPARK_ATTN_MERGE_PARAMS \
	uint32_t heads, uint32_t kvh, uint32_t blk, uint32_t cols, uint32_t hd, uint32_t spl, \
	bool causal, bool paged, bool grp, const uint16_t *q, const uint16_t *bk, const uint16_t *bv, \
	uint64_t ko, uint64_t vo, const uint64_t *cp, const uint32_t *bp, const uint32_t *sp, \
	float sc, const float *pt, uint16_t *out, SparkGpuStream s

static inline SparkGpuError DsparkLaunchAttentionMerge(DSPARK_ATTN_MERGE_PARAMS)
{
	uint32_t ring_id = hd == 64u
		? DRAFTERSSKL2_draft_attn_merge_ring_64
		: DRAFTERSSKL2_draft_attn_merge_ring_128;
	uint32_t id = paged ? DRAFTERSSKL2_draft_attn_merge_paged_128 : ring_id;
	return DSPARK_DRAFTERS(
		id, blk * heads, 1u, hd, 0u, s,
		DA_P(q), DA_P(bk), DA_P(bv), DA_P(paged ? 0 : cp), DA_P(paged ? 0 : bp),
		DA_P(sp), DA_P(pt), DA_P(out), DA_U64(ko), DA_U64(vo),
		DA_U32(heads), DA_U32(kvh), DA_U32(blk), DA_U32(cols), DA_U32(spl),
		DA_U32(causal ? 1u : 0u), DA_U32(grp ? 1u : 0u), DA_F32(sc));
}

static inline SparkStatus DsparkCheckTapFrame(const SparkTapStreamReaderFrame *fr, uint32_t taps, uint32_t hid)
{
	const uint64_t hidden = fr->hello != 0 ? fr->hello->hidden : 0u;
	if (fr->required_count != taps || hidden != hid || fr->rows == 0) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	for (uint32_t t = 0u; t < taps; t++) {
		if (((uint64_t)fr->required_index[t] + 1u) * hid > fr->row_elements) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

#define DSPARK_UPLOAD_TAP_PARAMS \
	const SparkTapStreamReaderFrame *fr, uint32_t taps, uint32_t hid, uint32_t done, uint32_t part, \
	uint16_t *htaps, uint32_t *hpos, uint16_t *dtaps, uint32_t *dpos, SparkGpuStream s

static inline SparkStatus DsparkUploadTapChunk(DSPARK_UPLOAD_TAP_PARAMS)
{
	const uint32_t tw = taps * hid;
	for (uint32_t r = 0u; r < part; r++) {
		const uint16_t *src = fr->rows + (uint64_t)(done + r) * fr->row_elements;
		for (uint32_t t = 0u; t < taps; t++) {
			memcpy(htaps + (uint64_t)r * tw + (uint64_t)t * hid,
				src + (uint64_t)fr->required_index[t] * hid,
				(size_t)hid * sizeof(uint16_t));
		}
		hpos[r] = (uint32_t)(fr->header.first_position + done + r);
	}
	if (SparkGpuMemcpyAsync(dtaps, htaps, (size_t)part * tw * sizeof(uint16_t),
			SPARK_GPU_COPY_HOST_TO_DEVICE, s) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(dpos, hpos, (size_t)part * sizeof(uint32_t),
			SPARK_GPU_COPY_HOST_TO_DEVICE, s) != SPARK_GPU_SUCCESS) {
		(void)SparkGpuStreamSynchronize(s);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}


#define SparkDrafterTopkBf16Alloc dspark_topk_bf16_alloc
#define SparkDrafterTopkBf16Free dspark_topk_bf16_free
#define SparkDrafterTopkBf16Launch dspark_topk_bf16_launch
#define DsparkLoadPrefixedBf16Table dspark_load_pfx_bf16
#define DsparkLaunchResidualRmsBf16 dspark_res_rms_bf16

#endif
