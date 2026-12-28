#ifndef SPARKPIPE_DSPARK_DRAFT_STAGE_COMMON_H
#define SPARKPIPE_DSPARK_DRAFT_STAGE_COMMON_H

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
#define DSPARK_PACK_MAGIC 0x4B505244u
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

#define DSPARK_DEVICE(field, count) (SparkGpuMalloc((void **)&(field), (size_t)(count) * sizeof(*(field))) == SPARK_GPU_SUCCESS)
#define DSPARK_HOST(field, count) DsparkAllocHost((void **)&(field), (size_t)(count) * sizeof(*(field)))
#define DA_P(x) SG_P(x)
#define DA_U32(x) SG_U32(x)
#define DA_U64(x) SG_U64(x)
#define DA_F32(x) SG_F32(x)
#define DSPARK_DRAFTERS(id, gx, gy, bx, sh, stream, ...) DRAFTERSSKL2_LAUNCH((id), (gx), (gy), 1u, (bx), 1u, (sh), (stream), __VA_ARGS__)
#define DSPARK_LINEAR(id, gx, gy, bx, stream, ...) LINEARSKL2_LAUNCH((id), (gx), (gy), 1u, (bx), 1u, 0u, (stream), __VA_ARGS__)

typedef struct SparkDrafterGraphSlot { uint64_t key, last_used; SparkGpuGraphExec exec; uint32_t valid, warmed; } SparkDrafterGraphSlot;
typedef struct SparkDrafterGraphCache { uint64_t clock; uint32_t disabled, reserved; SparkDrafterGraphSlot slots[SPARK_DRAFTER_GRAPH_SLOTS]; } SparkDrafterGraphCache;
typedef SparkStatus (*SparkDrafterReplayFn)(void *ctx);

static inline void SparkDrafterGraphCacheDestroy(SparkDrafterGraphCache *cache) {
	if ( cache == 0 ) return;
	for ( uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++ ) {
		if ( cache->slots[i].valid != 0u && cache->slots[i].exec != 0 ) (void)SparkGpuGraphExecDestroy(cache->slots[i].exec);
		memset(&cache->slots[i], 0, sizeof(cache->slots[i])); }
}
static inline SparkStatus SparkDrafterGraphRun(SparkDrafterGraphCache *cache, SparkGpuStream stream, uint64_t key, SparkDrafterReplayFn replay, void *ctx) {
	SparkDrafterGraphSlot *slot = 0; SparkGpuGraph graph = 0; SparkGpuGraphExec exec = 0;
	if ( cache == 0 || cache->disabled != 0u ) return replay(ctx);
	for ( uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++ )
		if ( (cache->slots[i].valid != 0u || cache->slots[i].warmed != 0u) && cache->slots[i].key == key ) { slot = &cache->slots[i]; break; }
	if ( slot != 0 && slot->valid != 0u ) {
		slot->last_used = ++cache->clock;
		return SparkGpuGraphLaunch(slot->exec, stream) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR; }
	if ( slot == 0 ) {
		for ( uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS && slot == 0; i++ )
			if ( cache->slots[i].valid == 0u && cache->slots[i].warmed == 0u ) slot = &cache->slots[i];
		if ( slot == 0 ) {
			slot = &cache->slots[0];
			for ( uint32_t i = 1u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++ )
				if ( cache->slots[i].last_used < slot->last_used ) slot = &cache->slots[i];
			if ( slot->valid != 0u && slot->exec != 0 ) (void)SparkGpuGraphExecDestroy(slot->exec);
			memset(slot, 0, sizeof(*slot)); }
		slot->key = key; slot->warmed = 1u; slot->last_used = ++cache->clock;
		return replay(ctx); }
	slot->last_used = ++cache->clock;
	if ( SparkGpuStreamBeginCapture(stream, SPARK_GPU_CAPTURE_MODE_THREAD_LOCAL) != SPARK_GPU_SUCCESS ) { cache->disabled = 1u; return replay(ctx); }
	SparkStatus status = replay(ctx);
	if ( SparkGpuStreamEndCapture(stream, &graph) != SPARK_GPU_SUCCESS || status != SPARK_STATUS_OK || graph == 0 )
		{ if ( graph != 0 ) (void)SparkGpuGraphDestroy(graph); cache->disabled = 1u; return replay(ctx); }
	if ( SparkGpuGraphInstantiate(&exec, graph, 0ull) != SPARK_GPU_SUCCESS || exec == 0 )
		{ (void)SparkGpuGraphDestroy(graph); cache->disabled = 1u; return replay(ctx); }
	(void)SparkGpuGraphDestroy(graph);
	if ( SparkGpuGraphUpload(exec, stream) != SPARK_GPU_SUCCESS || SparkGpuGraphLaunch(exec, stream) != SPARK_GPU_SUCCESS )
		{ (void)SparkGpuGraphExecDestroy(exec); cache->disabled = 1u; return replay(ctx); }
	slot->exec = exec; slot->valid = 1u;
	return SPARK_STATUS_OK;
}

typedef struct SparkDrafterTopkBf16Workspace { uint32_t *hist, *chunk_gt, *chunk_lsb, max_rows; } SparkDrafterTopkBf16Workspace;
typedef enum DsparkNormMode { DSPARK_NORM_F32 = 0, DSPARK_NORM_BF16_OUT = 1, DSPARK_NORM_BF16_BOTH = 2 } DsparkNormMode;

static inline bool DsparkAllocHost(void **ptr, size_t bytes) { return SparkGpuMallocHost(ptr, bytes) == SPARK_GPU_SUCCESS; }
static inline void DsparkFreeDeviceBuffers(void *const *bufs, uint32_t n) { for ( uint32_t i = 0u; i < n; i++ ) (void)SparkGpuFree(bufs[i]); }
static inline void DsparkFreeHostBuffers(void *const *bufs, uint32_t n) { for ( uint32_t i = 0u; i < n; i++ ) if ( bufs[i] != 0 ) (void)SparkGpuFreeHost(bufs[i]); }

static inline SparkStatus SparkDrafterTopkBf16Alloc(SparkDrafterTopkBf16Workspace *ws, uint32_t max_rows)
{
	memset(ws, 0, sizeof(*ws)); ws->max_rows = max_rows;
	if ( !DSPARK_DEVICE(ws->hist, (uint64_t)max_rows * SPARK_DRAFTER_TOPK_BUCKETS) ||
		!DSPARK_DEVICE(ws->chunk_gt, (uint64_t)max_rows * SPARK_DRAFTER_TOPK_CHUNKS) ||
		!DSPARK_DEVICE(ws->chunk_lsb, (uint64_t)max_rows * SPARK_DRAFTER_TOPK_CHUNKS * SPARK_DRAFTER_TOPK_LSB) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	return SPARK_STATUS_OK;
}

static inline void SparkDrafterTopkBf16Free(SparkDrafterTopkBf16Workspace *ws)
{
	if ( ws == 0 ) return;
	(void)SparkGpuFree(ws->hist); (void)SparkGpuFree(ws->chunk_gt); (void)SparkGpuFree(ws->chunk_lsb);
	memset(ws, 0, sizeof(*ws));
}

static inline SparkStatus SparkDrafterTopkBf16Launch(const uint16_t *logits, uint32_t rows, uint32_t vocab, uint32_t k,
	const SparkDrafterTopkBf16Workspace *ws, uint32_t *out, SparkGpuStream s)
{
	if ( rows == 0u || rows > ws->max_rows || k == 0u || k > vocab ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( SparkGpuMemsetAsync(ws->hist, 0, (size_t)rows * SPARK_DRAFTER_TOPK_BUCKETS * sizeof(uint32_t), s) != SPARK_GPU_SUCCESS ||
		SparkGpuMemsetAsync(ws->chunk_lsb, 0, (size_t)rows * SPARK_DRAFTER_TOPK_CHUNKS * SPARK_DRAFTER_TOPK_LSB * sizeof(uint32_t), s) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_topk_bf16_pass1_256, SPARK_DRAFTER_TOPK_CHUNKS, rows, SPARK_DRAFTER_TOPK_THREADS, 0u, s, DA_P(logits), DA_P(ws->hist), DA_U32(vocab)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_topk_bf16_pass2_256, SPARK_DRAFTER_TOPK_CHUNKS, rows, SPARK_DRAFTER_TOPK_THREADS, 0u, s, DA_P(logits), DA_P(ws->hist), DA_P(ws->chunk_gt), DA_P(ws->chunk_lsb), DA_U32(vocab), DA_U32(k)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_topk_bf16_pass3_256, SPARK_DRAFTER_TOPK_CHUNKS, rows, SPARK_DRAFTER_TOPK_THREADS, 0u, s, DA_P(logits), DA_P(ws->hist), DA_P(ws->chunk_gt), DA_P(ws->chunk_lsb), DA_P(out), DA_U32(vocab), DA_U32(k)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkReadback(void *host, const void *device, size_t bytes) { if ( SparkGpuMemcpy(host, device, bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR); return SPARK_STATUS_OK; }
static inline SparkStatus DsparkSettle(SparkGpuStream s, SparkStatus st) { if ( SparkGpuStreamSynchronize(s) != SPARK_GPU_SUCCESS && st == SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_IO_ERROR); return st; }
static inline SparkStatus DsparkRefuse(SparkDrafterModuleBind *b, SparkStatus st, const char *fmt, const char *d) { if ( b != 0 ) snprintf(b->text, sizeof(b->text), fmt, d); SPARK_FAIL(st); }

static inline int32_t DsparkMember(const SparkJsonDocument *d, int32_t o, const char *n) { return o < 0 ? -1 : SparkJsonFindObjectMember(d, o, n); }
static inline double DsparkYarnScale(double s, double w) { return s <= 1.0 || w == 0.0 ? 1.0 : 0.1 * w * log(s) + 1.0; }

static inline float DsparkGetFloatOpt(const SparkJsonDocument *d, int32_t o, const char *n, float fb)
{ int32_t t = DsparkMember(d, o, n); float v = fb; if ( t >= 0 ) (void)SparkJsonGetFloat(d, t, &v); return v; }

static inline SparkStatus DsparkGetFloatReq(const SparkJsonDocument *d, int32_t o, const char *n, float *out, bool pos)
{ int32_t t = DsparkMember(d, o, n); if ( t < 0 || SparkJsonGetFloat(d, t, out) != SPARK_STATUS_OK || (pos && *out <= 0.0f) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); return SPARK_STATUS_OK; }

static inline SparkStatus DsparkGetU32Bound(const SparkJsonDocument *d, int32_t o, const char *n, uint64_t lim, uint32_t *out)
{ uint64_t v = 0u; int32_t t = DsparkMember(d, o, n); if ( t < 0 || SparkJsonGetUInt64(d, t, &v) != SPARK_STATUS_OK || v >= lim ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); *out = (uint32_t)v; return SPARK_STATUS_OK; }

static inline SparkStatus DsparkCheckStrArray(const SparkJsonDocument *d, int32_t arr, uint32_t n, const char *val)
{
	if ( arr < 0 || SparkJsonGetArrayElementCount(d, arr) != n ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( uint32_t i = 0u; i < n; i++ )
	{
		int32_t it = SparkJsonGetArrayElement(d, arr, (int32_t)i);
		if ( it < 0 || !SparkJsonStringEquals(d, it, val) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkLoadManifest(const char *path, SparkJsonDocument *doc, uint64_t *payload_base)
{
	uint8_t hdr[16]; uint32_t magic, ver; uint64_t bytes; char *txt; SparkStatus st;
	FILE *f = fopen(path, "rb");
	if ( f == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( fread(hdr, 1u, sizeof(hdr), f) != sizeof(hdr) ) { (void)fclose(f); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	memcpy(&magic, hdr, sizeof(magic)); memcpy(&ver, hdr + sizeof(magic), sizeof(ver)); memcpy(&bytes, hdr + sizeof(magic) + sizeof(ver), sizeof(bytes));
	if ( (magic != DSPARK_PACK_MAGIC && magic != SPARK_NAMED_PACK_MAGIC) || ver != DSPARK_PACK_VERSION || bytes == 0u || bytes > (UINT64_C(64) << 20) ) { (void)fclose(f); SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED); }
	txt = (char *)malloc((size_t)bytes);
	if ( txt == 0 || fread(txt, 1u, (size_t)bytes, f) != (size_t)bytes ) { free(txt); (void)fclose(f); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	(void)fclose(f);
	st = SparkJsonParseText(txt, (size_t)bytes, doc);
	free(txt);
	*payload_base = (sizeof(hdr) + bytes + DSPARK_PACK_ALIGNMENT - 1u) / DSPARK_PACK_ALIGNMENT * DSPARK_PACK_ALIGNMENT;
	if ( st != SPARK_STATUS_OK ) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkTensorBytes(SparkWeightdLazyPack *pack, const SparkJsonDocument *doc, uint64_t base, const char *tag,
	const char *name, uint64_t expected_bytes, const void **ptr)
{
	const int32_t tensors = SparkJsonFindObjectMember(doc, SparkJsonGetRootToken(doc), "tensors");
	const int32_t entry = tensors < 0 ? -1 : SparkJsonFindObjectMember(doc, tensors, name);
	const int32_t off_t = entry < 0 ? -1 : SparkJsonFindObjectMember(doc, entry, "offset");
	const int32_t byt_t = entry < 0 ? -1 : SparkJsonFindObjectMember(doc, entry, "bytes");
	uint64_t off = 0u, bytes = 0u; const void *slice = 0;
	if ( off_t < 0 || byt_t < 0 || SparkJsonGetUInt64(doc, off_t, &off) != SPARK_STATUS_OK || SparkJsonGetUInt64(doc, byt_t, &bytes) != SPARK_STATUS_OK || bytes != expected_bytes || off > UINT64_MAX - base )
	{ fprintf(stderr, "%s: pack tensor %s is missing or is not %llu bytes\n", tag, name, (unsigned long long)expected_bytes); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }
	if ( SparkWeightdLazyPackSlice(pack, base + off, bytes, &slice) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	*ptr = slice;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkTensorBf16(SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, const char *t, const char *n, uint64_t elems, const uint16_t **ptr)
{ if ( elems > UINT64_MAX / sizeof(uint16_t) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); const void *s = 0; SparkStatus st = DsparkTensorBytes(p, d, b, t, n, elems * sizeof(uint16_t), &s); if ( st == SPARK_STATUS_OK ) *ptr = (const uint16_t *)s; return st; }

typedef struct DsparkExpectedU64 { int32_t object; const char *name; uint64_t value; } DsparkExpectedU64;
typedef struct DsparkExpectedBool { int32_t object; const char *name; bool value; } DsparkExpectedBool;
typedef struct DsparkBf16Spec { const char *name; uint64_t elements; const uint16_t **pointer; } DsparkBf16Spec;

static inline SparkStatus DsparkCheckU64Table(const SparkJsonDocument *d, const char *tag, const DsparkExpectedU64 *items, uint32_t n)
{
	for ( uint32_t i = 0u; i < n; i++ )
	{
		uint64_t v = 0u; int32_t t = DsparkMember(d, items[i].object, items[i].name);
		if ( t < 0 || SparkJsonGetUInt64(d, t, &v) != SPARK_STATUS_OK || v != items[i].value )
		{ fprintf(stderr, "%s: checkpoint_config %s is not %llu, the shape this module is built for\n", tag, items[i].name, (unsigned long long)items[i].value); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkCheckBoolTable(const SparkJsonDocument *d, const char *tag, const DsparkExpectedBool *items, uint32_t n)
{
	for ( uint32_t i = 0u; i < n; i++ )
	{
		bool fl = false; int32_t t = DsparkMember(d, items[i].object, items[i].name);
		if ( t < 0 || SparkJsonGetBoolean(d, t, &fl) != SPARK_STATUS_OK || fl != items[i].value )
		{ fprintf(stderr, "%s: checkpoint_config %s does not match module contract\n", tag, items[i].name); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkLoadBf16Table(SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, const char *t, const DsparkBf16Spec *sp, uint32_t n)
{ for ( uint32_t i = 0u; i < n; i++ ) { SparkStatus st = DsparkTensorBf16(p, d, b, t, sp[i].name, sp[i].elements, sp[i].pointer); if ( st != SPARK_STATUS_OK ) return st; } return SPARK_STATUS_OK; }

static inline SparkStatus DsparkLoadPrefixedBf16Table(SparkWeightdLazyPack *p, const SparkJsonDocument *d, uint64_t b, const char *t, const char *fmt, uint32_t l, const DsparkBf16Spec *sp, uint32_t n)
{
	for ( uint32_t i = 0u; i < n; i++ )
	{
		char nm[128]; snprintf(nm, sizeof(nm), fmt, l, sp[i].name);
		SparkStatus st = DsparkTensorBf16(p, d, b, t, nm, sp[i].elements, sp[i].pointer);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStreamGemmBf16(const uint16_t *w, const uint16_t *in, uint16_t *ob, float *of, uint32_t r, uint32_t id, uint32_t od, uint32_t mps, SparkGpuStream s)
{
	if ( w == 0 || in == 0 || (ob == 0) == (of == 0) || mps == 0u || r == 0u || id == 0u || od == 0u || (id & 7u) != 0u || (od & 1u) != 0u ||
		((((uintptr_t)w | (uintptr_t)in) & 15u) != 0u) || ((((uintptr_t)ob | (uintptr_t)of) & 7u) != 0u) ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( DSPARK_LINEAR(LINEARSKL2_std_gemm_mma_bf16_128, (od + 63u) / 64u, (r + 63u) / 64u, 128u, s, DA_P(w), DA_P(in), DA_P(ob), DA_P(of),
			DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_U32(((uint64_t)od * id * 2u) >> 4u), DA_U32(0u), DA_U32(0u), DA_U32(1u),
			DA_U32(0u), DA_U32(r), DA_U32(0xffffffffu), DA_U32(id), DA_U32(od), DA_U32(od), DA_U32(0u)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkDenseBf16(const uint16_t *w, const uint16_t *in, uint16_t *ob, float *of, uint32_t r, uint32_t id, uint32_t od, uint32_t mps, SparkGpuStream s)
{
	if ( r <= DSPARK_SKINNY_ROWS_WIDE )
	{
		if ( w == 0 || in == 0 || (ob == 0) == (of == 0) || r == 0u || id == 0u || od == 0u || (id & 7u) != 0u || ((((uintptr_t)w | (uintptr_t)in) & 15u) != 0u) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t ri = r <= 1u ? 0u : (r <= 4u ? 1u : (r <= 8u ? 2u : 3u)), tile = ri == 0u ? 1u : (ri == 1u ? 4u : (ri == 2u ? 8u : 16u)), gy = (r + tile - 1u) / tile;
		if ( od <= DSPARK_SKINNY_SPLIT_MAX_OUTPUTS && id / 8u >= DSPARK_THREADS )
		{
			static const uint32_t kSp[4] = { LINEARSKL2_std_linear_skinny_split_bf16_r1, LINEARSKL2_std_linear_skinny_split_bf16_256, LINEARSKL2_std_linear_skinny_split_bf16_r8, LINEARSKL2_std_linear_skinny_split_bf16_r16 };
			return DSPARK_LINEAR(kSp[ri], od, gy, DSPARK_THREADS, s, DA_P(w), DA_P(in), DA_P(ob), DA_P(of), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u), DA_U32(r), DA_U32(id), DA_U32(od), DA_U32(od), DA_U32(0u)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
		}
		static const uint32_t kDn[4] = { LINEARSKL2_std_linear_skinny_dense_bf16_r1, LINEARSKL2_std_linear_skinny_dense_bf16, LINEARSKL2_std_linear_skinny_dense_bf16_r8, LINEARSKL2_std_linear_skinny_dense_bf16_r16 };
		return DSPARK_LINEAR(kDn[ri], (od + 7u) / 8u, gy, DSPARK_THREADS, s, DA_P(w), DA_P(in), DA_P(ob), DA_P(of), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u), DA_U32(r), DA_U32(id), DA_U32(od), DA_U32(od), DA_U32(0u), DA_U32(0u)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	return DsparkStreamGemmBf16(w, in, ob, of, r, id, od, mps, s);
}

static inline SparkStatus DsparkGemm(const uint16_t *w, const uint16_t *in, uint16_t *out, uint32_t r, uint32_t id, uint32_t od, uint32_t mps, SparkGpuStream s) { return DsparkDenseBf16(w, in, out, (float *)0, r, id, od, mps, s); }
static inline SparkStatus DsparkGemmF32(const uint16_t *w, const uint16_t *in, float *out, uint32_t r, uint32_t id, uint32_t od, uint32_t mps, SparkGpuStream s) { return DsparkDenseBf16(w, in, (uint16_t *)0, out, r, id, od, mps, s); }

static inline SparkStatus DsparkSkinnyMxfp8(const uint8_t *w, const uint8_t *sc, const uint16_t *a, uint16_t *ob, uint32_t r, uint32_t id, uint32_t od, uint32_t kg, SparkGpuStream s)
{
	if ( w == 0 || sc == 0 || a == 0 || ob == 0 || r == 0u || r > DSPARK_SKINNY_ROWS_WIDE || id == 0u || od == 0u || (id & 15u) != 0u || ((((uintptr_t)w | (uintptr_t)a) & 15u) != 0u) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	static const uint32_t kMx[4] = { LINEARSKL2_std_linear_skinny_dense_mxfp8_r1, LINEARSKL2_std_linear_skinny_dense_mxfp8, LINEARSKL2_std_linear_skinny_dense_mxfp8_r8, LINEARSKL2_std_linear_skinny_dense_mxfp8_r16 };
	const uint32_t ri = r <= 1u ? 0u : (r <= 4u ? 1u : (r <= 8u ? 2u : 3u)), tile = ri == 0u ? 1u : (ri == 1u ? 4u : (ri == 2u ? 8u : 16u));
	if ( DSPARK_LINEAR(kMx[ri], (od + 7u) / 8u, (r + tile - 1u) / tile, DSPARK_THREADS, s, DA_P(w), DA_P(a), DA_P(ob), DA_P(0), DA_P(sc), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u), DA_U32(r), DA_U32(id), DA_U32(od), DA_U32(od), DA_U32(0u), DA_U32(id / kg)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkValidateLaneAndBindPack(const SparkDrafterModuleLane *lane, uint64_t min_ctx, const char *below_fmt,
	SparkDrafterModuleBind *bind, SparkWeightdLazyPack **pack_out, SparkGpuStream *stream_out, uint64_t *started_out)
{
	SparkWeightdLazyAttachRequest req; SparkWeightdLazyPackOptions opt;
	size_t fb = 0u, tb = 0u; uint64_t need; SparkStatus st;
	if ( lane == 0 || lane->abi_version != SPARK_DRAFTER_MODULE_ABI_VERSION || lane->descriptor_bytes < sizeof(*lane) )
		return DsparkRefuse(bind, SPARK_STATUS_ABI_MISMATCH, "the lane descriptor is not drafter ABI %s", "1");
	st = SparkDeviceInitialize(0);
	if ( (st != SPARK_STATUS_OK && st != SPARK_STATUS_DUPLICATE) || SparkGpuMemGetInfo(&fb, &tb) != SPARK_GPU_SUCCESS )
		return DsparkRefuse(bind, SPARK_STATUS_IO_ERROR, "lane %s cannot read the device's free memory", lane->lane_name);
	bind->device_free_bytes = (uint64_t)fb; bind->device_total_bytes = (uint64_t)tb;
	need = (lane->pack_bytes > UINT64_MAX - 255u || lane->context_bytes > UINT64_MAX - (lane->pack_bytes + 255u)) ? UINT64_MAX : (lane->pack_bytes + 255u + lane->context_bytes);
	if ( need > (uint64_t)fb || lane->pack_bytes > UINT64_MAX - 255u || lane->context_bytes > UINT64_MAX - (lane->pack_bytes + 255u) )
	{
		snprintf(bind->text, sizeof(bind->text), "lane %s needs %llu bytes of device memory (pack %llu + context cap %llu), %llu of %llu free",
			lane->lane_name, (unsigned long long)need, (unsigned long long)lane->pack_bytes, (unsigned long long)lane->context_bytes, (unsigned long long)fb, (unsigned long long)tb);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( lane->context_bytes < min_ctx ) return DsparkRefuse(bind, SPARK_STATUS_INVALID_ARGUMENT, below_fmt, lane->lane_name);
	memset(&req, 0, sizeof(req)); memset(&opt, 0, sizeof(opt));
	req.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION; req.identity.arena_bytes = lane->pack_bytes;
	snprintf(req.identity.model, sizeof(req.identity.model), "%s", lane->model);
	snprintf(req.identity.revision, sizeof(req.identity.revision), "%s", lane->revision);
	snprintf(req.identity.pack_sha256, sizeof(req.identity.pack_sha256), "%s", lane->pack_sha256);
	snprintf(req.pack_path, sizeof(req.pack_path), "%s", lane->pack_path);
	opt.timeout_nanoseconds = lane->timeout_ns; *started_out = SparkMonotonicNs();
	st = SparkWeightdLazyPackCreate(lane->weightd_socket, &req, &opt, pack_out);
	if ( st != SPARK_STATUS_OK ) { snprintf(bind->text, sizeof(bind->text), "lane %s: the pack %s did not bind", lane->lane_name, lane->pack_path); SPARK_FAIL(st); }
	if ( stream_out != 0 && SparkGpuStreamCreateWithFlags(stream_out, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

typedef SparkStatus (*DsparkCloseFn)(void *state);
typedef SparkStatus (*DsparkInitFn)(void *state, const SparkDrafterModuleLane *lane);
typedef uint32_t (*DsparkCapFn)(const void *state);

static inline SparkStatus DsparkDrafterOpen(const SparkDrafterModuleLane *lane, uint64_t min_ctx, const char *below_fmt, const char *bad_fmt, bool show_win,
	void **state_out, SparkDrafterModuleBind *bind, void *state, SparkWeightdLazyPack **pack_slot, SparkGpuStream *stream_slot, DsparkCloseFn close_fn, DsparkInitFn init_fn, DsparkCapFn cap_fn)
{
	uint64_t started = 0u; SparkStatus st; *state_out = 0;
	if ( state == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st = DsparkValidateLaneAndBindPack(lane, min_ctx, below_fmt, bind, pack_slot, stream_slot, &started);
	if ( st != SPARK_STATUS_OK ) { (void)close_fn(state); SPARK_FAIL(st); }
	st = init_fn(state, lane);
	if ( st != SPARK_STATUS_OK ) { snprintf(bind->text, sizeof(bind->text), bad_fmt, lane->lane_name, lane->pack_path); (void)close_fn(state); SPARK_FAIL(st); }
	bind->bind_ns = SparkMonotonicNs() - started; bind->device_bytes = (*pack_slot)->spine_allocation_bytes; bind->first_hold = (*pack_slot)->attached.loaded_from_pack;
	if ( show_win ) snprintf(bind->text, sizeof(bind->text), "lane %s bound %s with %u sequence windows", lane->lane_name, lane->pack_path, cap_fn != 0 ? cap_fn(state) : 0u);
	else snprintf(bind->text, sizeof(bind->text), "lane %s bound %s", lane->lane_name, lane->pack_path);
	*state_out = state;
	return SPARK_STATUS_OK;
}

static inline void DsparkFillYarnHost(float *host, uint32_t half, uint32_t dim, double base, double factor, double orig, double bfast, double bslow)
{
	if ( host == 0 ) return;
	if ( dim == 0u || !isfinite(base) || base <= 0.0 || base == 1.0 || !isfinite(factor) || factor <= 0.0 || !isfinite(orig) || orig <= 0.0 || !isfinite(bfast) || bfast <= 0.0 || !isfinite(bslow) || bslow <= 0.0 )
		{ for ( uint32_t p = 0u; p < half; p++ ) host[p] = 0.0f; return; }
	const double d = (double)dim;
	double lo = floor(d * log(orig / (bfast * 2.0 * DSPARK_PI)) / (2.0 * log(base))), hi = ceil(d * log(orig / (bslow * 2.0 * DSPARK_PI)) / (2.0 * log(base)));
	lo = lo < 0.0 ? 0.0 : lo > d - 1.0 ? d - 1.0 : lo; hi = hi < 0.0 ? 0.0 : hi > d - 1.0 ? d - 1.0 : hi; if ( hi <= lo ) hi = lo + 0.001;
	for ( uint32_t p = 0u; p < half; p++ )
	{
		const double inv = 1.0 / pow(base, (2.0 * (double)p) / d);
		double ramp = ((double)p - lo) / (hi - lo); ramp = ramp < 0.0 ? 0.0 : ramp > 1.0 ? 1.0 : ramp;
		host[p] = (float)(inv / factor * ramp + inv * (1.0 - ramp));
	}
}

static inline SparkStatus DsparkUploadFloatTable(float *dev, const float *host, uint32_t n, SparkGpuStream s)
{
	if ( SparkGpuMemcpyAsync(dev, host, (size_t)n * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE, s) != SPARK_GPU_SUCCESS || SparkGpuStreamSynchronize(s) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkUploadRopeTable(float *dev, uint32_t half, uint32_t dim, float theta, SparkGpuStream s)
{
	float host[64];
	if ( dev == 0 || half == 0u || half > 64u || dim < 2u * half || !isfinite(theta) || theta <= 0.0f ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t p = 0u; p < half; p++ ) host[p] = 1.0f / powf(theta, (float)(2u * p) / (float)dim);
	return DsparkUploadFloatTable(dev, host, half, s);
}

static inline SparkStatus DsparkUploadYarnTable(float *dev, uint32_t half, uint32_t dim, double base, double factor, double orig, double bfast, double bslow, SparkGpuStream s)
{
	float host[64];
	if ( dev == 0 || half == 0u || half > 64u || dim < 2u * half || !isfinite(base) || base <= 0.0 || base == 1.0 || !isfinite(factor) || factor <= 0.0 ||
		!isfinite(orig) || orig <= 0.0 || !isfinite(bfast) || bfast <= 0.0 || !isfinite(bslow) || bslow <= 0.0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	DsparkFillYarnHost(host, half, dim, base, factor, orig, bfast, bslow);
	return DsparkUploadFloatTable(dev, host, half, s);
}

static inline SparkGpuError DsparkLaunchRmsBf16(bool rnd, const uint16_t *in, const uint16_t *w, uint16_t *out, uint32_t r, uint32_t dim, float eps, SparkGpuStream s)
{
	return rnd ? DSPARK_DRAFTERS(DRAFTERSSKL2_bf16_rmsnorm_pdl_bf16x8, r, 1u, DSPARK_THREADS, 0u, s, DA_P(in), DA_P(w), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps))
		: DSPARK_DRAFTERS(DRAFTERSSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8, r, 1u, DSPARK_THREADS, 0u, s, DA_P(in), DA_P(0), DA_P(w), DA_P(0), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps));
}

static inline SparkGpuError DsparkLaunchResidualRmsBf16(bool rnd, const uint16_t *base, const uint16_t *add, const uint16_t *w, uint16_t *res, uint16_t *out, uint32_t r, uint32_t dim, float eps, SparkGpuStream s)
{ return DSPARK_DRAFTERS(rnd ? DRAFTERSSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 : DRAFTERSSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8, r, 1u, DSPARK_THREADS, 0u, s, DA_P(base), DA_P(add), DA_P(w), DA_P(res), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps)); }

static inline SparkGpuError DsparkLaunchRmsF32(const float *in, const uint16_t *add, const uint16_t *w, uint16_t *out, uint32_t r, uint32_t dim, float eps, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_rms_f32_in_256, r, 1u, DSPARK_THREADS, 0u, s, DA_P(in), DA_P(add), DA_P(0), DA_P(w), DA_P(out), DA_P(0), DA_U32(dim), DA_F32(eps)); }

static inline SparkGpuError DsparkLaunchResidual(const uint16_t *b, const uint16_t *a, uint16_t *o, uint32_t bl, uint32_t n, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_residual_out_256, bl, 1u, DSPARK_THREADS, 0u, s, DA_P(b), DA_P(a), DA_P(0), DA_P(o), DA_U32(0u), DA_U32(n), DA_F32(0.0f)); }

static inline SparkGpuError DsparkLaunchSwiglu(const uint16_t *g, const uint16_t *u, uint16_t *o, uint32_t bl, uint32_t n, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_swiglu_sep_256, bl, 1u, DSPARK_THREADS, 0u, s, DA_P(g), DA_P(u), DA_P(0), DA_P(o), DA_U32(0u), DA_U32(n), DA_F32(0.0f)); }

static inline SparkGpuError DsparkLaunchEmbedBf16(const uint16_t *e, const uint32_t *a, const uint32_t *m, uint16_t *h, uint32_t r, uint32_t d, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_embed_bf16_256, r, 1u, DSPARK_THREADS, 0u, s, DA_P(e), DA_P(a), DA_P(m), DA_P(h), DA_U32(d)); }

static inline SparkGpuError DsparkLaunchEmbedF32(const uint16_t *e, const uint32_t *a, const uint32_t *m, float *h, uint32_t r, uint32_t d, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_embed_f32_256, r, 1u, DSPARK_THREADS, 0u, s, DA_P(e), DA_P(a), DA_P(m), DA_P(h), DA_U32(d)); }

static inline SparkGpuError DsparkLaunchHeadNormRopeRing(uint32_t ht, uint32_t hd, uint32_t win, uint32_t cols, DsparkNormMode mode, const uint16_t *in, const uint16_t *w,
	const float *inv, float gain, const uint32_t *pos, uint32_t r, uint32_t heads, float eps, uint16_t *out, uint16_t *ck, const uint64_t *cp, const uint32_t *bp, uint64_t loff, uint32_t ring, SparkGpuStream s)
{
	return DSPARK_DRAFTERS(ht == 64u ? DRAFTERSSKL2_draft_head_norm_rope_ring_64 : DRAFTERSSKL2_draft_head_norm_rope_ring_128, r * heads, 1u, ht, 0u, s,
		DA_P(in), DA_P(w), DA_P(inv), DA_P(pos), DA_P(out), DA_P(ck), DA_P(cp), DA_P(bp), DA_U64(loff), DA_U32(heads), DA_U32(hd), DA_U32(win), DA_U32(cols), DA_U32(mode), DA_U32(ring), DA_F32(gain), DA_F32(eps));
}

static inline SparkGpuError DsparkLaunchStoreValuesRing(uint32_t kvw, uint32_t hd, uint32_t win, uint32_t cols, const uint16_t *v, const uint32_t *pos,
	const uint64_t *cp, const uint32_t *bp, uint64_t loff, uint16_t *cache, uint32_t r, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_store_values_ring_256, r, 1u, DSPARK_THREADS, 0u, s, DA_P(v), DA_P(pos), DA_P(cp), DA_P(bp), DA_P(cache), DA_U64(loff), DA_U32(kvw), DA_U32(hd), DA_U32(win), DA_U32(cols)); }

static inline SparkGpuError DsparkLaunchAttentionMerge(uint32_t heads, uint32_t kvh, uint32_t blk, uint32_t cols, uint32_t hd, uint32_t spl, bool causal, bool paged, bool grp,
	const uint16_t *q, const uint16_t *bk, const uint16_t *bv, uint64_t ko, uint64_t vo, const uint64_t *cp, const uint32_t *bp, const uint32_t *sp, float sc, const float *pt, uint16_t *out, SparkGpuStream s)
{
	const uint32_t id = paged ? DRAFTERSSKL2_draft_attn_merge_paged_128 : (hd == 64u ? DRAFTERSSKL2_draft_attn_merge_ring_64 : DRAFTERSSKL2_draft_attn_merge_ring_128);
	return DSPARK_DRAFTERS(id, blk * heads, 1u, hd, 0u, s, DA_P(q), DA_P(bk), DA_P(bv), DA_P(paged ? 0 : cp), DA_P(paged ? 0 : bp), DA_P(sp), DA_P(pt), DA_P(out),
		DA_U64(ko), DA_U64(vo), DA_U32(heads), DA_U32(kvh), DA_U32(blk), DA_U32(cols), DA_U32(spl), DA_U32(causal ? 1u : 0u), DA_U32(grp ? 1u : 0u), DA_F32(sc));
}

static inline SparkStatus DsparkCheckTapFrame(const SparkTapStreamReaderFrame *fr, uint32_t taps, uint32_t hid)
{
	const uint64_t hidden = fr->hello != 0 ? fr->hello->hidden : 0u;
	if ( fr->required_count != taps || hidden != hid || fr->rows == 0 ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( uint32_t t = 0u; t < taps; t++ )
		if ( ((uint64_t)fr->required_index[t] + 1u) * hid > fr->row_elements ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkUploadTapChunk(const SparkTapStreamReaderFrame *fr, uint32_t taps, uint32_t hid, uint32_t done, uint32_t part,
	uint16_t *htaps, uint32_t *hpos, uint16_t *dtaps, uint32_t *dpos, SparkGpuStream s)
{
	const uint32_t tw = taps * hid;
	for ( uint32_t r = 0u; r < part; r++ )
	{
		const uint16_t *src = fr->rows + (uint64_t)(done + r) * fr->row_elements;
		for ( uint32_t t = 0u; t < taps; t++ )
			memcpy(htaps + (uint64_t)r * tw + (uint64_t)t * hid, src + (uint64_t)fr->required_index[t] * hid, hid * sizeof(uint16_t));
		hpos[r] = (uint32_t)(fr->header.first_position + done + r);
	}
	if ( SparkGpuMemcpyAsync(dtaps, htaps, (size_t)part * tw * sizeof(uint16_t), SPARK_GPU_COPY_HOST_TO_DEVICE, s) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(dpos, hpos, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, s) != SPARK_GPU_SUCCESS )
		{ (void)SparkGpuStreamSynchronize(s); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	return SPARK_STATUS_OK;
}

typedef struct DsparkRingSequence { uint64_t id, control_generation, request_id, last_used; uint32_t live, retired; int64_t *positions; uint32_t *tokens; uint16_t *cache; } DsparkRingSequence;
typedef struct DsparkRingPool { DsparkRingSequence *sequences; int64_t *positions_slab; uint32_t *tokens_slab; uint32_t capacity, window; uint64_t clock, gaps, donor_fills; } DsparkRingPool;

static inline bool DsparkRingPoolInit(DsparkRingPool *pool, uint32_t win, uint32_t max_seq, uint64_t ctx_b, uint64_t seq_e, uint16_t **caches_out)
{
	uint64_t cap = ctx_b / (seq_e * sizeof(uint16_t));
	uint32_t lim = max_seq < DSPARK_RING_MAX_SEQ ? max_seq : DSPARK_RING_MAX_SEQ;
	cap = cap < 1u ? 1u : cap > lim ? lim : cap;
	pool->capacity = (uint32_t)cap; pool->window = win;
	pool->sequences = (DsparkRingSequence *)calloc(cap, sizeof(DsparkRingSequence));
	pool->positions_slab = (int64_t *)calloc(cap * win, sizeof(int64_t));
	pool->tokens_slab = (uint32_t *)calloc(cap * win, sizeof(uint32_t));
	if ( pool->sequences == 0 || pool->positions_slab == 0 || pool->tokens_slab == 0 || !DSPARK_DEVICE(*caches_out, cap * seq_e) ) return false;
	for ( uint32_t i = 0u; i < pool->capacity; i++ )
		{ pool->sequences[i].positions = pool->positions_slab + (uint64_t)i * win; pool->sequences[i].tokens = pool->tokens_slab + (uint64_t)i * win; pool->sequences[i].cache = *caches_out + (uint64_t)i * seq_e; }
	return true;
}

static inline void DsparkRingPoolDestroy(DsparkRingPool *p) { free(p->sequences); free(p->positions_slab); free(p->tokens_slab); p->sequences = 0; p->positions_slab = 0; p->tokens_slab = 0; }
static inline uint32_t DsparkRingHeld(uint32_t w, const DsparkRingSequence *s, uint64_t pos) { return s->positions[pos % w] == (int64_t)pos ? 1u : 0u; }
static inline void DsparkRingReset(uint32_t w, DsparkRingSequence *s) { for ( uint32_t i = 0u; i < w; i++ ) { s->positions[i] = -1; s->tokens[i] = 0u; } s->retired = 0u; }

static inline uint64_t DsparkRingCheckedFrom(uint32_t w, const DsparkRingSequence *s, uint64_t first, uint64_t pos)
{ uint64_t c = first; for ( uint64_t a = first; a < pos; a++ ) if ( DsparkRingHeld(w, s, a) == 0u ) c = a + 1u; return c; }

static inline SparkStatus DsparkRingCopyKvRange(uint32_t layers, uint32_t kvh, uint32_t cols, uint32_t hd, DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t n, SparkGpuStream s)
{
	const uint64_t lkv = (uint64_t)kvh * cols * hd; const size_t b = (size_t)n * hd * sizeof(uint16_t);
	for ( uint32_t l = 0u; l < layers; l++ )
		for ( uint32_t h = 0u; h < kvh; h++ )
		{
			const uint64_t ko = (uint64_t)(2u * l) * lkv + ((uint64_t)h * cols + slot) * hd;
			if ( SparkGpuMemcpyAsync(dst->cache + ko, src->cache + ko, b, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync(dst->cache + ko + lkv, src->cache + ko + lkv, b, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	return SPARK_STATUS_OK;
}

static inline DsparkRingSequence *DsparkRingLive(const DsparkRingPool *p, uint64_t id)
{ for ( uint32_t i = 0u; i < p->capacity; i++ ) if ( p->sequences[i].live != 0u && p->sequences[i].retired == 0u && p->sequences[i].id == id ) return &p->sequences[i]; return 0; }

static inline SparkStatus DsparkRingCacheReadback(const DsparkRingPool *p, uint32_t layers, uint64_t lkv, uint64_t seq_id, uint32_t l, uint16_t *k, uint16_t *v, int64_t *pos)
{
	const DsparkRingSequence *s = DsparkRingLive(p, seq_id); SparkStatus st;
	if ( s == 0 || l >= layers || k == 0 || v == 0 || pos == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	memcpy(pos, s->positions, (size_t)p->window * sizeof(int64_t));
	st = DsparkReadback(k, s->cache + (uint64_t)(2u * l) * lkv, (size_t)(lkv * sizeof(uint16_t)));
	return st == SPARK_STATUS_OK ? DsparkReadback(v, s->cache + (uint64_t)(2u * l + 1u) * lkv, (size_t)(lkv * sizeof(uint16_t))) : st;
}

static inline DsparkRingSequence *DsparkRingClaim(const DsparkRingPool *p)
{
	DsparkRingSequence *old = 0;
	for ( uint32_t i = 0u; i < p->capacity; i++ ) { DsparkRingSequence *s = &p->sequences[i]; if ( s->live == 0u ) return s; if ( old == 0 || s->last_used < old->last_used ) old = s; }
	return old;
}

static inline uint32_t DsparkRingUsable(uint32_t w, const DsparkRingSequence *s, const DsparkRingSequence *d, const SparkDraftServerRequest *r, uint64_t pos)
{ return DsparkRingHeld(w, s, pos) == 0u && DsparkRingHeld(w, d, pos) != 0u && pos < r->committed_token_count && d->tokens[pos % w] == r->committed_token_ids[pos] ? 1u : 0u; }

typedef SparkStatus (*DsparkRingCopySlotsFn)(DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx);

static inline SparkStatus DsparkRingFillFromDonors(DsparkRingPool *p, DsparkRingSequence *s, const SparkDraftServerRequest *req, uint64_t first, DsparkRingCopySlotsFn copy_fn, void *ctx)
{
	const uint32_t w = p->window; uint8_t tried[DSPARK_RING_MAX_SEQ]; memset(tried, 0, sizeof(tried));
	for ( ;; )
	{
		DsparkRingSequence *donor = 0; uint32_t chosen = 0u, miss = 0u; uint64_t pos = first;
		for ( uint64_t a = first; a < req->position; a++ ) miss += DsparkRingHeld(w, s, a) == 0u ? 1u : 0u;
		if ( miss == 0u ) return SPARK_STATUS_OK;
		for ( uint32_t i = 0u; i < p->capacity; i++ )
			if ( p->sequences[i].live != 0u && &p->sequences[i] != s && tried[i] == 0u && (donor == 0 || p->sequences[i].last_used > donor->last_used) ) { donor = &p->sequences[i]; chosen = i; }
		if ( donor == 0 ) return SPARK_STATUS_OK;
		tried[chosen] = 1u;
		while ( pos < req->position )
		{
			uint64_t stop = pos;
			if ( DsparkRingUsable(w, s, donor, req, pos) == 0u ) { pos++; continue; }
			while ( stop < req->position && DsparkRingUsable(w, s, donor, req, stop) != 0u && (stop == pos || stop % w != 0u) ) stop++;
			if ( copy_fn(s, donor, (uint32_t)(pos % w), (uint32_t)(stop - pos), ctx) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			for ( uint64_t a = pos; a < stop; a++ ) { s->positions[a % w] = (int64_t)a; s->tokens[a % w] = donor->tokens[a % w]; p->donor_fills++; }
			pos = stop;
		}
	}
}

static inline void DsparkRingSpan(uint32_t w, uint32_t blk, uint32_t slid, bool per_row, DsparkRingSequence *s, uint64_t chk, uint64_t pos,
	uint32_t *st_out, uint32_t *ba_out, uint32_t *mk_out, uint8_t *valid, size_t vbytes)
{
	const uint64_t cnt = pos - chk; const uint32_t first = cnt != 0u ? (uint32_t)(chk % w) : 0u, end = first + (uint32_t)cnt; uint32_t newer = 0u;
	memset(valid, 0, vbytes); *mk_out = 0u;
	if ( !per_row && cnt == w ) { *st_out = 0u; *ba_out = w; return; }
	for ( uint32_t sl = end; sl < w && sl < end + blk; sl++ ) newer |= cnt != 0u && s->positions[sl] > (int64_t)(pos - 1u) ? 1u : 0u;
	if ( (!per_row || pos <= slid - blk) && end <= w && newer == 0u )
	{ for ( uint32_t sl = end; sl < w && sl < end + blk; sl++ ) s->positions[sl] = -1; *st_out = first; *ba_out = end; return; }
	for ( uint64_t a = chk; a < pos; a++ )
		valid[a % w] = per_row ? (uint8_t)((1u << ((pos - a <= slid - blk ? blk - 1u : (uint32_t)((slid - 1u) - (pos - a))) + 1u)) - 1u) : 1u;
	*mk_out = 1u; *st_out = 0u; *ba_out = w;
}

typedef SparkStatus (*DsparkRingIngestRowsFn)(DsparkRingSequence *sequence, uint32_t part, void *ctx);

static inline SparkStatus DsparkRingIngestFrame(DsparkRingPool *p, uint32_t taps, uint32_t hid, uint32_t cap, const SparkTapStreamReaderFrame *fr,
	uint16_t *htaps, uint32_t *hpos, uint16_t *dtaps, uint32_t *dpos, SparkGpuStream stream, uint64_t *fc, uint64_t *rc, DsparkRingIngestRowsFn fn, void *ctx)
{
	const uint32_t w = p->window, rows = fr->header.row_count, skip = rows > w ? rows - w : 0u;
	DsparkRingSequence *s; SparkStatus st;
	if ( rows == 0u ) return SPARK_STATUS_OK;
	st = DsparkCheckTapFrame(fr, taps, hid); if ( st != SPARK_STATUS_OK ) return st;
	if ( fr->header.first_position > UINT32_MAX - rows ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t first = fr->header.first_position + skip;
	s = DsparkRingLive(p, fr->header.sequence_id);
	if ( s != 0 && fr->header.first_position != 0u && (s->control_generation != fr->header.control_generation || s->request_id != fr->header.request_id) )
		{ s->retired = 1u; s->last_used = ++p->clock; s = 0; }
	if ( s == 0 ) { s = DsparkRingClaim(p); DsparkRingReset(w, s); s->live = 1u; s->id = fr->header.sequence_id; }
	else if ( fr->header.first_position == 0u ) DsparkRingReset(w, s);
	s->control_generation = fr->header.control_generation; s->request_id = fr->header.request_id; s->last_used = ++p->clock;
	for ( uint32_t r = skip; r < rows; r++ ) s->positions[(fr->header.first_position + r) % w] = -1;
	for ( uint32_t done = skip; done < rows && st == SPARK_STATUS_OK; done += cap )
	{
		const uint32_t part = rows - done < cap ? rows - done : cap;
		st = DsparkUploadTapChunk(fr, taps, hid, done, part, htaps, hpos, dtaps, dpos, stream);
		if ( st == SPARK_STATUS_OK ) st = fn(s, part, ctx);
	}
	if ( st == SPARK_STATUS_OK )
	{
		for ( uint32_t sl = 0u; sl < w; sl++ ) if ( s->positions[sl] >= (int64_t)first ) s->positions[sl] = -1;
		for ( uint32_t r = skip; r < rows; r++ ) { const uint64_t pos = fr->header.first_position + r; s->positions[pos % w] = (int64_t)pos; s->tokens[pos % w] = fr->tokens != 0 ? fr->tokens[r] : 0u; }
	}
	(*fc)++; (*rc) += rows;
	return st;
}

static inline SparkStatus DsparkRingPrepareProposeContext(DsparkRingPool *p, const SparkDraftServerRequest *req, uint64_t first,
	SparkGpuStream stream, DsparkRingSequence **seq_out, uint64_t *chk_out, DsparkRingCopySlotsFn copy_fn, void *ctx)
{
	const uint32_t w = p->window; DsparkRingSequence *s = DsparkRingLive(p, req->sequence_id); uint64_t chk = first; SparkStatus st;
	if ( s == 0 || (req->position != 0u && DsparkRingHeld(w, s, req->position - 1u) == 0u) ) return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
	st = DsparkRingFillFromDonors(p, s, req, first, copy_fn, ctx);
	if ( st != SPARK_STATUS_OK ) return DsparkSettle(stream, st);
	chk = DsparkRingCheckedFrom(w, s, first, req->position);
	if ( chk != first ) p->gaps++;
	if ( req->committed_token_count < req->position ) return DsparkSettle(stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
	for ( uint64_t pos = chk; pos < req->position; pos++ )
		if ( s->tokens[pos % w] != req->committed_token_ids[pos] ) return DsparkSettle(stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
	*seq_out = s; *chk_out = chk;
	return SPARK_STATUS_OK;
}

typedef struct DsparkPagedSequence { uint64_t id, control_generation, request_id, held_end, verified, last_used; uint32_t retired, page_count; uint16_t **pages; uint8_t *held; uint32_t *tokens; } DsparkPagedSequence;
typedef struct DsparkPagedPool { uint64_t context_bytes, page_bytes, pages_used, clock; uint32_t page_positions, pages_max, sequences_max, runs_max; DsparkPagedSequence sequences[DSPARK_PAGED_MAX_SEQ]; } DsparkPagedPool;

static inline void DsparkPagedPoolConfig(DsparkPagedPool *p, uint32_t pp, uint32_t pm, uint64_t pb, uint32_t sm, uint32_t rm, uint64_t cb)
{ p->page_positions = pp; p->pages_max = pm; p->page_bytes = pb; p->sequences_max = sm < DSPARK_PAGED_MAX_SEQ ? sm : DSPARK_PAGED_MAX_SEQ; p->runs_max = rm; p->context_bytes = cb; }

static inline void DsparkPagedFree(DsparkPagedPool *p, DsparkPagedSequence *s)
{
	for ( uint32_t i = 0u; i < s->page_count; i++ ) if ( s->pages[i] != 0 ) { (void)SparkGpuFree(s->pages[i]); p->pages_used--; }
	free(s->pages); free(s->held); free(s->tokens); memset(s, 0, sizeof(*s));
}

static inline void DsparkPagedFreeAll(DsparkPagedPool *p) { for ( uint32_t i = 0u; i < p->sequences_max; i++ ) if ( p->sequences[i].pages != 0 ) DsparkPagedFree(p, &p->sequences[i]); }

static inline void DsparkPagedComputeSplits(uint32_t held, uint32_t min_rows, uint32_t max_spl, uint32_t tile, uint32_t *spl_out, uint32_t *sr_out)
{
	uint32_t spl = 0u, sr = 0u;
	if ( held != 0u && min_rows != 0u && max_spl != 0u && tile != 0u )
	{
		uint64_t s64 = ((uint64_t)held + min_rows - 1u) / min_rows;
		if ( s64 > max_spl ) s64 = max_spl;
		const uint64_t sr64 = ((((uint64_t)held + s64 - 1u) / s64 + tile - 1u) / tile) * tile;
		sr = sr64 > UINT32_MAX ? UINT32_MAX : (uint32_t)sr64;
		spl = (uint32_t)(((uint64_t)held + sr - 1u) / sr);
	}
	*spl_out = spl; *sr_out = sr;
}

static inline DsparkPagedSequence *DsparkPagedFind(DsparkPagedPool *p, uint64_t id, uint32_t create)
{
	DsparkPagedSequence *emp = 0, *old = 0;
	for ( uint32_t i = 0u; i < p->sequences_max; i++ )
	{
		DsparkPagedSequence *s = &p->sequences[i];
		if ( s->pages != 0 && s->retired == 0u && s->id == id ) { s->last_used = ++p->clock; return s; }
		if ( s->pages == 0 && emp == 0 ) emp = s;
		if ( s->pages != 0 && (old == 0 || s->last_used < old->last_used) ) old = s;
	}
	if ( create == 0u || p->pages_max == 0u || (emp == 0 && old == 0) ) return 0;
	if ( emp == 0 ) { DsparkPagedFree(p, old); emp = old; }
	emp->pages = (uint16_t **)calloc(p->pages_max, sizeof(uint16_t *));
	if ( emp->pages == 0 ) return 0;
	emp->id = id; emp->last_used = ++p->clock;
	return emp;
}

static inline SparkStatus DsparkPagedEnsurePages(DsparkPagedPool *p, DsparkPagedSequence *s, uint64_t end, const DsparkPagedSequence *donor)
{
	if ( p->page_positions == 0u || end > UINT64_MAX - (p->page_positions - 1u) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t need = (end + p->page_positions - 1u) / p->page_positions, had = (uint64_t)s->page_count * p->page_positions;
	if ( need > p->pages_max ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( need <= s->page_count ) return SPARK_STATUS_OK;
	uint8_t *held = (uint8_t *)realloc(s->held, (size_t)(need * p->page_positions));
	if ( held == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->held = held; memset(held + had, 0, (size_t)(need * p->page_positions - had));
	uint32_t *toks = (uint32_t *)realloc(s->tokens, (size_t)(need * p->page_positions) * sizeof(uint32_t));
	if ( toks == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->tokens = toks; memset(toks + had, 0, (size_t)(need * p->page_positions - had) * sizeof(uint32_t));
	for ( uint64_t pg = s->page_count; pg < need; pg++ )
	{
		while ( p->page_bytes == 0u || p->page_bytes > p->context_bytes || p->pages_used > (p->context_bytes - p->page_bytes) / p->page_bytes )
		{
			DsparkPagedSequence *old = 0;
			for ( uint32_t i = 0u; i < p->sequences_max; i++ )
				if ( p->sequences[i].pages != 0 && &p->sequences[i] != s && &p->sequences[i] != donor && (old == 0 || p->sequences[i].last_used < old->last_used) ) old = &p->sequences[i];
			if ( old == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			DsparkPagedFree(p, old);
		}
		if ( SparkGpuMalloc((void **)&s->pages[pg], (size_t)p->page_bytes) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		p->pages_used++; s->page_count = (uint32_t)pg + 1u;
	}
	return SPARK_STATUS_OK;
}

static inline void DsparkPagedForget(const DsparkPagedPool *p, DsparkPagedSequence *s, uint64_t f)
{ const uint64_t c = (uint64_t)s->page_count * p->page_positions; if ( f < c ) memset(s->held + f, 0, (size_t)(c - f)); if ( s->held_end > f ) s->held_end = f; if ( s->verified > f ) s->verified = f; }

static inline uint32_t DsparkPagedCovers(const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t pos) { return pos == 0u ? 1u : (s != 0 && pos - 1u < (uint64_t)s->page_count * p->page_positions && s->held[pos - 1u] != 0u ? 1u : 0u); }
static inline uint32_t DsparkPagedComplete(const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t pos) { return pos <= (uint64_t)s->page_count * p->page_positions && memchr(s->held, 0, (size_t)pos) == 0 ? 1u : 0u; }

static inline uint32_t DsparkPagedSpanHeld(const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t first, uint32_t cnt)
{
	if ( p == 0 || s == 0 || p->page_positions == 0u ) return 0u;
	const uint64_t cap = (uint64_t)s->page_count * p->page_positions;
	if ( first > s->held_end || cnt > s->held_end - first || first > cap || cnt > cap - first ) return 0u;
	if ( cnt == 0u ) return 1u;
	if ( s->held == 0 || s->pages == 0 || memchr(s->held + first, 0, (size_t)cnt) != 0 ) return 0u;
	for ( uint64_t pg = first / p->page_positions, last = (first + cnt - 1u) / p->page_positions; pg <= last; pg++ ) if ( s->pages[pg] == 0 ) return 0u;
	return 1u;
}

static inline uint32_t DsparkPagedTokensMatch(const DsparkPagedPool *p, DsparkPagedSequence *s, const SparkDraftServerRequest *r)
{
	const uint64_t cap = (uint64_t)s->page_count * p->page_positions, end = r->position < cap ? r->position : cap;
	uint32_t comp = end == r->position ? 1u : 0u;
	if ( (uint64_t)r->committed_token_count < r->position || (r->position != 0u && r->committed_token_ids == 0) ) return 0u;
	for ( uint64_t a = s->verified; a < end; a++ ) { if ( !s->held[a] ) comp = 0u; else if ( s->tokens[a] != r->committed_token_ids[a] ) return 0u; }
	if ( comp && end > s->verified ) s->verified = end;
	return comp;
}

static inline SparkStatus DsparkPagedBuildRunsFrom(const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t from_pos, uint64_t pos, uint32_t *runs_out, uint32_t *rf, uint32_t *rp, uint32_t *held_out)
{
	const uint64_t cap = s != 0 ? (uint64_t)s->page_count * p->page_positions : 0u, lim = pos < cap ? pos : cap;
	uint64_t at = from_pos < lim ? from_pos : lim, held = 0u; *runs_out = 0u;
	while ( at < lim )
	{
		const uint8_t *st = (const uint8_t *)memchr(s->held + at, 1, (size_t)(lim - at)), *sp;
		if ( st == 0 ) break;
		uint64_t beg = (uint64_t)(st - s->held), fin;
		sp = (const uint8_t *)memchr(st, 0, (size_t)(lim - beg));
		fin = sp != 0 ? (uint64_t)(sp - s->held) : lim;
		if ( *runs_out == p->runs_max ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		rf[*runs_out] = (uint32_t)held; rp[*runs_out] = (uint32_t)beg; (*runs_out)++; held += fin - beg; at = fin;
	}
	*held_out = (uint32_t)held;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkPagedBuildRuns(const DsparkPagedPool *p, const DsparkPagedSequence *s, uint64_t pos, uint32_t *runs_out, uint32_t *rf, uint32_t *rp, uint32_t *held_out)
{
	return DsparkPagedBuildRunsFrom(p, s, 0u, pos, runs_out, rf, rp, held_out);
}

typedef SparkStatus (*DsparkPagedCopyRowsFn)(DsparkPagedSequence *dst, const DsparkPagedSequence *src, uint64_t at, uint64_t stop, void *ctx);

static inline SparkStatus DsparkPagedFillFromDonors(DsparkPagedPool *p, DsparkPagedSequence *s, const SparkDraftServerRequest *req, DsparkPagedCopyRowsFn copy_fn, void *ctx)
{
	uint64_t tried = 0u; SparkStatus st = SPARK_STATUS_OK;
	if ( req->committed_token_ids == 0 || req->committed_token_count < req->position ) return SPARK_STATUS_OK;
	while ( st == SPARK_STATUS_OK && !DsparkPagedComplete(p, s, req->position) )
	{
		DsparkPagedSequence *d = 0; uint32_t ch = p->sequences_max;
		for ( uint32_t i = 0u; i < p->sequences_max && i < 64u; i++ )
			if ( p->sequences[i].pages != 0 && &p->sequences[i] != s && !((tried >> i) & 1u) && (d == 0 || p->sequences[i].last_used > d->last_used) ) { d = &p->sequences[i]; ch = i; }
		if ( d == 0 ) break;
		tried |= UINT64_C(1) << ch;
		const uint64_t dcap = (uint64_t)d->page_count * p->page_positions, sh = req->position < dcap ? req->position : dcap;
		uint64_t pfx = 0u, at = 0u;
		while ( pfx < sh && d->tokens[pfx] == req->committed_token_ids[pfx] ) pfx++;
		if ( pfx == 0u ) continue;
		st = DsparkPagedEnsurePages(p, s, pfx, d);
		while ( st == SPARK_STATUS_OK && at < pfx )
		{
			if ( !d->held[at] || s->held[at] ) { at++; continue; }
			uint64_t sp = at + 1u; while ( sp < pfx && d->held[sp] && !s->held[sp] ) sp++;
			st = copy_fn(s, d, at, sp, ctx);
			if ( st == SPARK_STATUS_OK ) { memset(s->held + at, 1, (size_t)(sp - at)); memcpy(s->tokens + at, d->tokens + at, (size_t)(sp - at) * sizeof(uint32_t)); if ( sp > s->held_end ) s->held_end = sp; }
			at = sp;
		}
	}
	return st;
}

typedef SparkStatus (*DsparkPagedBeforeChunksFn)(DsparkPagedSequence *sequence, void *ctx);
typedef SparkStatus (*DsparkPagedWriteChunkFn)(DsparkPagedSequence *sequence, uint64_t first, uint32_t part, void *ctx);

static inline SparkStatus DsparkPagedIngestFrame(DsparkPagedPool *p, uint32_t taps, uint32_t hid, uint32_t cap, const SparkTapStreamReaderFrame *fr,
	uint16_t *htaps, uint32_t *hpos, uint16_t *dtaps, uint32_t *dpos, SparkGpuStream stream, uint64_t *fc, uint64_t *rc, DsparkPagedBeforeChunksFn bef, DsparkPagedWriteChunkFn wr, void *ctx)
{
	const uint32_t rows = fr->header.row_count; const uint64_t first = fr->header.first_position, cap_pos = (uint64_t)p->pages_max * p->page_positions; DsparkPagedSequence *s; SparkStatus st;
	if ( rows == 0u ) return SPARK_STATUS_OK;
	st = DsparkCheckTapFrame(fr, taps, hid); if ( st != SPARK_STATUS_OK ) return st;
	if ( first > cap_pos || rows > cap_pos - first ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t end = first + rows;
	s = DsparkPagedFind(p, fr->header.sequence_id, 0u);
	if ( s != 0 && first != 0u && (s->control_generation != fr->header.control_generation || s->request_id != fr->header.request_id) ) { s->retired = 1u; s = 0; }
	if ( s == 0 ) { s = DsparkPagedFind(p, fr->header.sequence_id, 1u); if ( s == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); s->control_generation = fr->header.control_generation; s->request_id = fr->header.request_id; }
	st = DsparkPagedEnsurePages(p, s, end, 0); if ( st != SPARK_STATUS_OK ) return st;
	if ( first == 0u ) { DsparkPagedForget(p, s, 0u); s->control_generation = fr->header.control_generation; s->request_id = fr->header.request_id; }
	DsparkPagedForget(p, s, first);
	st = bef != 0 ? bef(s, ctx) : SPARK_STATUS_OK;
	for ( uint32_t done = 0u; done < rows && st == SPARK_STATUS_OK; done += cap )
	{
		const uint32_t part = rows - done < cap ? rows - done : cap;
		st = DsparkUploadTapChunk(fr, taps, hid, done, part, htaps, hpos, dtaps, dpos, stream);
		if ( st == SPARK_STATUS_OK ) st = wr(s, first + done, part, ctx);
	}
	if ( st == SPARK_STATUS_OK )
		{ memset(s->held + first, 1, rows); if ( fr->tokens != 0 ) memcpy(s->tokens + first, fr->tokens, (size_t)rows * sizeof(uint32_t)); s->held_end = end; }
	(*fc)++; (*rc) += rows;
	return st;
}

typedef struct DsparkMarkovShape { uint32_t block, hidden, vocab, draft_vocab, markov, candidates, branches, branch_stride; bool has_d2t; } DsparkMarkovShape;
typedef struct DsparkMarkovDraftView { const uint64_t *seed; const uint32_t *anchor, *position, *top_k; const float *inverse_temperature, *nucleus; const uint32_t *drafts; const float *scale; } DsparkMarkovDraftView;
typedef struct DsparkMarkovPicksView { uint32_t *tokens; float *scores; uint32_t *alt_tokens; float *alt_scores; uint32_t *branch_fork, *branch_len, *branch_tokens; float *branch_scores; void *device_base, *host_base; size_t bytes; } DsparkMarkovPicksView;

static inline SparkStatus DsparkLaunchMarkovHeads(const DsparkMarkovShape *s, const uint16_t *head, const uint16_t *y, uint16_t *logits,
	SparkDrafterTopkBf16Workspace *topk_ws, uint32_t *cands, float *mrow, const uint16_t *mprev, const uint16_t *mnext, const int64_t *d2t,
	const uint16_t *cw, const uint16_t *cb, const DsparkMarkovDraftView *dv, const DsparkMarkovPicksView *pv, uint32_t bsteps, uint32_t tree_en, uint32_t mps, SparkGpuStream stream)
{
	const int64_t *d2t_p = s->has_d2t ? d2t : (const int64_t *)0;
	SparkStatus st = DsparkGemm(head, y, logits, s->block, s->hidden, s->draft_vocab, mps, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( SparkDrafterTopkBf16Launch(logits, s->block, s->draft_vocab, s->candidates, topk_ws, cands, stream) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t step = 0u; step < s->block; step++ )
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_markov_row_256, s->candidates / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, stream, DA_P(dv->anchor), DA_P(pv->tokens), DA_P(0), DA_P(cands), DA_P(logits), DA_P(mprev), DA_P(mnext), DA_P(mrow), DA_U32(step), DA_U32(s->draft_vocab), DA_U32(s->markov), DA_U32(s->candidates), DA_U32(0u)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_markov_pick_1024, 1u, 1u, DSPARK_PICK_THREADS, 0u, stream, DA_P(dv->seed), DA_P(dv->anchor), DA_P(dv->position), DA_P(dv->top_k), DA_P(dv->inverse_temperature), DA_P(dv->nucleus), DA_P(mrow), DA_P(cands), DA_P(d2t_p), DA_P(y), DA_P(mprev), DA_P(cw), DA_P(cb), DA_P(pv->tokens), DA_P(pv->scores), DA_P(pv->alt_tokens), DA_P(pv->alt_scores), DA_U32(step), DA_U32(s->hidden), DA_U32(s->vocab), DA_U32(s->markov), DA_U32(s->candidates)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( tree_en != 0u )
	{
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_select_32, 1u, 1u, DSPARK_WARP, 0u, stream, DA_P(dv->drafts), DA_P(pv->tokens), DA_P(pv->alt_tokens), DA_P(pv->alt_scores), DA_P(pv->branch_fork), DA_P(pv->branch_len), DA_P(pv->branch_tokens), DA_P(pv->branch_scores), DA_U32(s->block), DA_U32(s->branches), DA_U32(s->branch_stride), DA_F32(SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		for ( uint32_t off = 1u; off < bsteps; off++ )
			if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_row_256, s->candidates / DSPARK_WARPS, s->branches, DSPARK_THREADS, 0u, stream, DA_P(dv->drafts), DA_P(pv->branch_fork), DA_P(pv->branch_tokens), DA_P(cands), DA_P(logits), DA_P(mprev), DA_P(mnext), DA_P(mrow), DA_U32(off), DA_U32(s->draft_vocab), DA_U32(s->markov), DA_U32(s->candidates), DA_U32(s->branch_stride)) != SPARK_GPU_SUCCESS ||
				DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_pick_1024, s->branches, 1u, DSPARK_PICK_THREADS, 0u, stream, DA_P(dv->drafts), DA_P(dv->scale), DA_P(mrow), DA_P(cands), DA_P(d2t_p), DA_P(pv->branch_fork), DA_P(pv->branch_len), DA_P(pv->branch_tokens), DA_P(pv->branch_scores), DA_U32(off), DA_U32(s->vocab), DA_U32(s->candidates), DA_U32(s->branch_stride)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( SparkGpuMemcpyAsync(pv->host_base, pv->device_base, pv->bytes, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t DsparkPackMarkovTree(uint32_t anchor, uint32_t src, const uint32_t *toks, const float *sc, const uint32_t *atoks, const float *asc,
	const uint32_t *bf, const uint32_t *bl, const uint32_t *bt, const float *bs, uint32_t bn, uint32_t bstr, uint32_t tree, uint32_t drafts, uint32_t req, uint32_t lim, SparkDraftBridgeNode *nodes)
{
	SparkDraftTreeBranch br[DSPARK_TREE_MAX_DRAFTS] = {0}; uint32_t bc = 0u;
	if ( tree != 0u )
		for ( uint32_t st = 0u; st < drafts && st < DSPARK_TREE_MAX_DRAFTS; st++ )
		{
			uint32_t m = bn; for ( uint32_t b = 0u; b < bn; b++ ) if ( bl[b] > 0u && bf[b] == st ) m = b;
			br[bc].fork_step = st;
			if ( m < bn ) { br[bc].length = bl[m]; for ( uint32_t k = 0u; k < bl[m]; k++ ) { br[bc].tokens[k] = bt[m * bstr + k]; br[bc].scores[k] = bs[m * bstr + k]; } }
			else { br[bc].length = 1u; br[bc].tokens[0] = atoks[st]; br[bc].scores[0] = asc[st]; }
			bc++;
		}
	return SparkDraftTreePackBranches(anchor, src, toks, sc, br, bc, drafts, req, lim, SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
}

static inline uint32_t DsparkPackGridTree(uint32_t anchor, uint32_t src, const uint32_t *toks, const float *sc, const uint32_t *bt, const float *bs,
	uint32_t blen, uint32_t tree, uint32_t drafts, uint32_t req, uint32_t lim, SparkDraftBridgeNode *nodes)
{
	SparkDraftTreeBranch br[DSPARK_TREE_MAX_DRAFTS] = {0}; uint32_t bc = 0u;
	if ( tree != 0u )
		for ( uint32_t st = 0u; st < drafts && st < DSPARK_TREE_MAX_DRAFTS; st++ )
		{
			const uint32_t len = drafts - st < blen ? drafts - st : blen;
			br[bc].fork_step = st; br[bc].length = len;
			for ( uint32_t k = 0u; k < len; k++ ) { br[bc].tokens[k] = bt[st * blen + k]; br[bc].scores[k] = bs[st * blen + k]; }
			bc++;
		}
	return SparkDraftTreePackBranches(anchor, src, toks, sc, br, bc, drafts, req, lim, SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
}

#endif
