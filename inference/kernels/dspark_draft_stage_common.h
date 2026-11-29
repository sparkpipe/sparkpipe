#ifndef SPARKPIPE_DSPARK_DRAFT_STAGE_COMMON_H
#define SPARKPIPE_DSPARK_DRAFT_STAGE_COMMON_H

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_draft_tree_pack.h"
#include "sparkpipe/spark_drafter_module.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_json.h"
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
#define DA_P(x) ((void *)&(const void *){ (const void *)(x) })
#define DA_U32(x) ((void *)&(uint32_t){ (uint32_t)(x) })
#define DA_U64(x) ((void *)&(uint64_t){ (uint64_t)(x) })
#define DA_F32(x) ((void *)&(float){ (float)(x) })
#define DSPARK_DRAFTERS(id, gx, gy, bx, sh, stream, ...) DsparkLaunchDrafters((id), (gx), (gy), 1u, (bx), (sh), (stream), (void *const[]){ __VA_ARGS__ })
#define DSPARK_LINEAR(id, gx, gy, bx, stream, ...) DsparkLaunchLinear((id), (gx), (gy), 1u, (bx), (stream), (void *const[]){ __VA_ARGS__ })

static inline SparkGpuError DsparkLaunchDrafters(uint32_t id, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t bx, size_t shared, SparkGpuStream stream, void *const *args)
{
	return SparkGpuLaunchEmbedded(kDraftersSkl2Cubin, kDraftersSkl2Cubin, sizeof(kDraftersSkl2Cubin),
		(const char *)kDraftersSkl2Manifest, sizeof(kDraftersSkl2Manifest) - 1u, kDraftersSkl2Names,
		(uint32_t)DRAFTERSSKL2_COUNT, id, gx, gy, gz, bx, 1u, 1u, 1u, shared, stream, args);
}

static inline SparkGpuError DsparkLaunchLinear(uint32_t id, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t bx, SparkGpuStream stream, void *const *args)
{
	return SparkGpuLaunchEmbedded(kLinearSkl2Cubin, kLinearSkl2Cubin, sizeof(kLinearSkl2Cubin),
		(const char *)kLinearSkl2Manifest, sizeof(kLinearSkl2Manifest) - 1u, kLinearSkl2Names,
		(uint32_t)LINEARSKL2_COUNT, id, gx, gy, gz, bx, 1u, 1u, 1u, 0u, stream, args);
}

typedef struct SparkDrafterGraphSlot { uint64_t key, last_used; SparkGpuGraphExec exec; uint32_t valid, warmed; } SparkDrafterGraphSlot;
typedef struct SparkDrafterGraphCache { uint64_t clock; uint32_t disabled, reserved; SparkDrafterGraphSlot slots[SPARK_DRAFTER_GRAPH_SLOTS]; } SparkDrafterGraphCache;
typedef SparkStatus (*SparkDrafterReplayFn)(void *ctx);

static inline void SparkDrafterGraphCacheDestroy(SparkDrafterGraphCache *cache)
{
	if ( cache == 0 )
		return;
	for ( uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++ )
	{
		if ( cache->slots[i].valid != 0u && cache->slots[i].exec != 0 )
			(void)SparkGpuGraphExecDestroy(cache->slots[i].exec);
		memset(&cache->slots[i], 0, sizeof(cache->slots[i]));
	}
}

static inline SparkStatus SparkDrafterGraphRun(SparkDrafterGraphCache *cache, SparkGpuStream stream, uint64_t key, SparkDrafterReplayFn replay, void *ctx)
{
	SparkDrafterGraphSlot *slot = 0;
	SparkStatus status;
	SparkGpuGraph graph = 0;
	SparkGpuGraphExec exec = 0;
	if ( cache == 0 || cache->disabled != 0u )
		return replay(ctx);
	for ( uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++ )
		if ( (cache->slots[i].valid != 0u || cache->slots[i].warmed != 0u) && cache->slots[i].key == key )
		{
			slot = &cache->slots[i];
			break;
		}
	if ( slot != 0 && slot->valid != 0u )
	{
		slot->last_used = ++cache->clock;
		return SparkGpuGraphLaunch(slot->exec, stream) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( slot == 0 )
	{
		for ( uint32_t i = 0u; i < SPARK_DRAFTER_GRAPH_SLOTS && slot == 0; i++ )
			if ( cache->slots[i].valid == 0u && cache->slots[i].warmed == 0u )
				slot = &cache->slots[i];
		if ( slot == 0 )
		{
			slot = &cache->slots[0];
			for ( uint32_t i = 1u; i < SPARK_DRAFTER_GRAPH_SLOTS; i++ )
				if ( cache->slots[i].last_used < slot->last_used )
					slot = &cache->slots[i];
			if ( slot->valid != 0u && slot->exec != 0 )
				(void)SparkGpuGraphExecDestroy(slot->exec);
			memset(slot, 0, sizeof(*slot));
		}
		slot->key = key; slot->warmed = 1u; slot->last_used = ++cache->clock;
		return replay(ctx);
	}
	slot->last_used = ++cache->clock;
	if ( SparkGpuStreamBeginCapture(stream, SPARK_GPU_CAPTURE_MODE_THREAD_LOCAL) != SPARK_GPU_SUCCESS )
		{ cache->disabled = 1u; return replay(ctx); }
	status = replay(ctx);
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

static inline SparkStatus SparkDrafterTopkBf16Alloc(SparkDrafterTopkBf16Workspace *ws, uint32_t max_rows)
{
	memset(ws, 0, sizeof(*ws));
	ws->max_rows = max_rows;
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
	const SparkDrafterTopkBf16Workspace *ws, uint32_t *out, SparkGpuStream stream)
{
	if ( rows == 0u || rows > ws->max_rows || k == 0u || k > vocab )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( SparkGpuMemsetAsync(ws->hist, 0, (size_t)rows * SPARK_DRAFTER_TOPK_BUCKETS * sizeof(uint32_t), stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemsetAsync(ws->chunk_lsb, 0, (size_t)rows * SPARK_DRAFTER_TOPK_CHUNKS * SPARK_DRAFTER_TOPK_LSB * sizeof(uint32_t), stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_topk_bf16_pass1_256, SPARK_DRAFTER_TOPK_CHUNKS, rows, SPARK_DRAFTER_TOPK_THREADS, 0u, stream,
			DA_P(logits), DA_P(ws->hist), DA_U32(vocab)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_topk_bf16_pass2_256, SPARK_DRAFTER_TOPK_CHUNKS, rows, SPARK_DRAFTER_TOPK_THREADS, 0u, stream,
			DA_P(logits), DA_P(ws->hist), DA_P(ws->chunk_gt), DA_P(ws->chunk_lsb), DA_U32(vocab), DA_U32(k)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_topk_bf16_pass3_256, SPARK_DRAFTER_TOPK_CHUNKS, rows, SPARK_DRAFTER_TOPK_THREADS, 0u, stream,
			DA_P(logits), DA_P(ws->hist), DA_P(ws->chunk_gt), DA_P(ws->chunk_lsb), DA_P(out), DA_U32(vocab), DA_U32(k)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

typedef enum DsparkNormMode { DSPARK_NORM_F32 = 0, DSPARK_NORM_BF16_OUT = 1, DSPARK_NORM_BF16_BOTH = 2 } DsparkNormMode;

static inline bool DsparkAllocHost(void **ptr, size_t bytes) { return SparkGpuMallocHost(ptr, bytes) == SPARK_GPU_SUCCESS; }
static inline void DsparkFreeDeviceBuffers(void *const *buffers, uint32_t count) { for ( uint32_t i = 0u; i < count; i++ ) (void)SparkGpuFree(buffers[i]); }
static inline void DsparkFreeHostBuffers(void *const *buffers, uint32_t count) { for ( uint32_t i = 0u; i < count; i++ ) if ( buffers[i] != 0 ) (void)SparkGpuFreeHost(buffers[i]); }

static inline SparkStatus DsparkReadback(void *host, const void *device, size_t bytes)
{
	if ( SparkGpuMemcpy(host, device, bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkSettle(SparkGpuStream stream, SparkStatus status)
{
	if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS && status == SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return status;
}

static inline SparkStatus DsparkRefuse(SparkDrafterModuleBind *bind, SparkStatus status, const char *format, const char *detail)
{
	if ( bind != 0 ) snprintf(bind->text, sizeof(bind->text), format, detail);
	SPARK_FAIL(status);
}

static inline int32_t DsparkMember(const SparkJsonDocument *document, int32_t object, const char *name) { return object < 0 ? -1 : SparkJsonFindObjectMember(document, object, name); }
static inline double DsparkYarnScale(double scale, double weight) { return scale <= 1.0 || weight == 0.0 ? 1.0 : 0.1 * weight * log(scale) + 1.0; }

static inline SparkStatus DsparkLoadManifest(const char *pack_path, SparkJsonDocument *document, uint64_t *payload_base)
{
	uint8_t header[16];
	uint32_t magic, version;
	uint64_t bytes;
	char *text;
	SparkStatus status;
	FILE *file = fopen(pack_path, "rb");
	if ( file == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( fread(header, 1u, sizeof(header), file) != sizeof(header) ) { (void)fclose(file); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	memcpy(&magic, header, sizeof(magic));
	memcpy(&version, header + sizeof(magic), sizeof(version));
	memcpy(&bytes, header + sizeof(magic) + sizeof(version), sizeof(bytes));
	if ( magic != DSPARK_PACK_MAGIC || version != DSPARK_PACK_VERSION || bytes == 0u || bytes > (UINT64_C(64) << 20) )
		{ (void)fclose(file); SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED); }
	text = (char *)malloc((size_t)bytes);
	if ( text == 0 || fread(text, 1u, (size_t)bytes, file) != (size_t)bytes )
		{ free(text); (void)fclose(file); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	(void)fclose(file);
	status = SparkJsonParseText(text, (size_t)bytes, document);
	free(text);
	*payload_base = (sizeof(header) + bytes + DSPARK_PACK_ALIGNMENT - 1u) / DSPARK_PACK_ALIGNMENT * DSPARK_PACK_ALIGNMENT;
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkTensorBytes(SparkWeightdLazyPack *pack, const SparkJsonDocument *document, uint64_t payload_base, const char *tag,
	const char *name, uint64_t expected_bytes, const void **pointer)
{
	const int32_t tensors = SparkJsonFindObjectMember(document, SparkJsonGetRootToken(document), "tensors");
	const int32_t entry = tensors < 0 ? -1 : SparkJsonFindObjectMember(document, tensors, name);
	const int32_t offset_token = entry < 0 ? -1 : SparkJsonFindObjectMember(document, entry, "offset");
	const int32_t bytes_token = entry < 0 ? -1 : SparkJsonFindObjectMember(document, entry, "bytes");
	uint64_t offset = 0u, bytes = 0u;
	const void *slice = 0;
	if ( offset_token < 0 || bytes_token < 0 || SparkJsonGetUInt64(document, offset_token, &offset) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(document, bytes_token, &bytes) != SPARK_STATUS_OK || bytes != expected_bytes )
	{
		fprintf(stderr, "%s: pack tensor %s is missing or is not %llu bytes\n", tag, name, (unsigned long long)expected_bytes);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( SparkWeightdLazyPackSlice(pack, payload_base + offset, bytes, &slice) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	*pointer = slice;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkTensorBf16(SparkWeightdLazyPack *pack, const SparkJsonDocument *document, uint64_t payload_base, const char *tag,
	const char *name, uint64_t expected_elements, const uint16_t **pointer)
{
	const void *slice = 0;
	const SparkStatus status = DsparkTensorBytes(pack, document, payload_base, tag, name, expected_elements * sizeof(uint16_t), &slice);
	if ( status == SPARK_STATUS_OK ) *pointer = (const uint16_t *)slice;
	return status;
}

typedef struct DsparkExpectedU64 { int32_t object; const char *name; uint64_t value; } DsparkExpectedU64;
typedef struct DsparkExpectedBool { int32_t object; const char *name; bool value; } DsparkExpectedBool;
typedef struct DsparkBf16Spec { const char *name; uint64_t elements; const uint16_t **pointer; } DsparkBf16Spec;

static inline SparkStatus DsparkCheckU64Table(const SparkJsonDocument *document, const char *tag, const DsparkExpectedU64 *items, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; i++ )
	{
		uint64_t value = 0u;
		const int32_t token = DsparkMember(document, items[i].object, items[i].name);
		if ( token < 0 || SparkJsonGetUInt64(document, token, &value) != SPARK_STATUS_OK || value != items[i].value )
		{
			fprintf(stderr, "%s: checkpoint_config %s is not %llu, the shape this module is built for\n", tag, items[i].name, (unsigned long long)items[i].value);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkCheckBoolTable(const SparkJsonDocument *document, const char *tag, const DsparkExpectedBool *items, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; i++ )
	{
		bool flag = false;
		const int32_t token = DsparkMember(document, items[i].object, items[i].name);
		if ( token < 0 || SparkJsonGetBoolean(document, token, &flag) != SPARK_STATUS_OK || flag != items[i].value )
		{
			fprintf(stderr, "%s: checkpoint_config %s does not match module contract\n", tag, items[i].name);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkLoadBf16Table(SparkWeightdLazyPack *pack, const SparkJsonDocument *document, uint64_t payload_base, const char *tag,
	const DsparkBf16Spec *specs, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; i++ )
	{
		const SparkStatus status = DsparkTensorBf16(pack, document, payload_base, tag, specs[i].name, specs[i].elements, specs[i].pointer);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkLoadPrefixedBf16Table(SparkWeightdLazyPack *pack, const SparkJsonDocument *document, uint64_t payload_base, const char *tag,
	const char *prefix_fmt, uint32_t layer, const DsparkBf16Spec *specs, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; i++ )
	{
		char name[128];
		snprintf(name, sizeof(name), prefix_fmt, layer, specs[i].name);
		const SparkStatus status = DsparkTensorBf16(pack, document, payload_base, tag, name, specs[i].elements, specs[i].pointer);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStreamGemmBf16(const uint16_t *weight, const uint16_t *input, uint16_t *output_bf16, float *output_f32,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t mps, SparkGpuStream stream)
{
	if ( weight == 0 || input == 0 || (output_bf16 == 0) == (output_f32 == 0) || mps == 0u || rows == 0u || in_dim == 0u || out_dim == 0u ||
		(in_dim & 7u) != 0u || (out_dim & 1u) != 0u || ((((uintptr_t)weight | (uintptr_t)input) & 15u) != 0u) ||
		((((uintptr_t)output_bf16 | (uintptr_t)output_f32) & 7u) != 0u) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( DSPARK_LINEAR(LINEARSKL2_std_gemm_mma_bf16_128, (out_dim + 63u) / 64u, (rows + 63u) / 64u, 128u, stream,
			DA_P(weight), DA_P(input), DA_P(output_bf16), DA_P(output_f32), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0),
			DA_U32(((uint64_t)out_dim * in_dim * 2u) >> 4u), DA_U32(0u), DA_U32(0u), DA_U32(1u), DA_U32(0u), DA_U32(rows),
			DA_U32(0xffffffffu), DA_U32(in_dim), DA_U32(out_dim), DA_U32(out_dim), DA_U32(0u)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkDenseBf16(const uint16_t *weight, const uint16_t *input, uint16_t *output_bf16, float *output_f32,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t mps, SparkGpuStream stream)
{
	if ( rows <= DSPARK_SKINNY_ROWS_WIDE )
	{
		if ( weight == 0 || input == 0 || (output_bf16 == 0) == (output_f32 == 0) || rows == 0u || in_dim == 0u || out_dim == 0u ||
			(in_dim & 7u) != 0u || ((((uintptr_t)weight | (uintptr_t)input) & 15u) != 0u) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( out_dim <= DSPARK_SKINNY_SPLIT_MAX_OUTPUTS && in_dim / 8u >= DSPARK_THREADS )
		{
			if ( DSPARK_LINEAR(LINEARSKL2_std_linear_skinny_split_bf16_256, out_dim, (rows + 3u) / 4u, DSPARK_THREADS, stream,
					DA_P(weight), DA_P(input), DA_P(output_bf16), DA_P(output_f32), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u),
					DA_U32(rows), DA_U32(in_dim), DA_U32(out_dim), DA_U32(out_dim), DA_U32(0u)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		if ( DSPARK_LINEAR(LINEARSKL2_std_linear_skinny_dense_bf16, (out_dim + 7u) / 8u, (rows + 3u) / 4u, DSPARK_THREADS, stream,
				DA_P(weight), DA_P(input), DA_P(output_bf16), DA_P(output_f32), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u),
				DA_U32(rows), DA_U32(in_dim), DA_U32(out_dim), DA_U32(out_dim), DA_U32(0u), DA_U32(0u)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	return DsparkStreamGemmBf16(weight, input, output_bf16, output_f32, rows, in_dim, out_dim, mps, stream);
}

static inline SparkStatus DsparkGemm(const uint16_t *w, const uint16_t *in, uint16_t *out, uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t mps, SparkGpuStream s)
{ return DsparkDenseBf16(w, in, out, (float *)0, rows, in_dim, out_dim, mps, s); }

static inline SparkStatus DsparkGemmF32(const uint16_t *w, const uint16_t *in, float *out, uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t mps, SparkGpuStream s)
{ return DsparkDenseBf16(w, in, (uint16_t *)0, out, rows, in_dim, out_dim, mps, s); }

static inline SparkStatus DsparkSkinnyMxfp8(const uint8_t *weight, const uint8_t *scale_data, const uint16_t *activation, uint16_t *output_bf16,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t k_group, SparkGpuStream stream)
{
	if ( weight == 0 || scale_data == 0 || activation == 0 || output_bf16 == 0 || rows == 0u || rows > DSPARK_SKINNY_ROWS_WIDE ||
		in_dim == 0u || out_dim == 0u || (in_dim & 15u) != 0u || ((((uintptr_t)weight | (uintptr_t)activation) & 15u) != 0u) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( DSPARK_LINEAR(LINEARSKL2_std_linear_skinny_dense_mxfp8, (out_dim + 7u) / 8u, (rows + 3u) / 4u, DSPARK_THREADS, stream,
			DA_P(weight), DA_P(activation), DA_P(output_bf16), DA_P(0), DA_P(scale_data), DA_P(0), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u),
			DA_U32(rows), DA_U32(in_dim), DA_U32(out_dim), DA_U32(out_dim), DA_U32(0u), DA_U32(in_dim / k_group)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkValidateLaneAndBindPack(const SparkDrafterModuleLane *lane, uint64_t min_context_bytes, const char *below_context_fmt,
	SparkDrafterModuleBind *bind, SparkWeightdLazyPack **pack_out, SparkGpuStream *stream_out, uint64_t *started_out)
{
	SparkWeightdLazyAttachRequest request;
	SparkWeightdLazyPackOptions options;
	size_t free_bytes = 0u, total_bytes = 0u;
	uint64_t need;
	SparkStatus status;
	if ( lane == 0 || lane->abi_version != SPARK_DRAFTER_MODULE_ABI_VERSION || lane->descriptor_bytes < sizeof(*lane) )
		return DsparkRefuse(bind, SPARK_STATUS_ABI_MISMATCH, "the lane descriptor is not drafter ABI %s", "1");
	status = SparkDeviceInitialize(0);
	if ( (status != SPARK_STATUS_OK && status != SPARK_STATUS_DUPLICATE) || SparkGpuMemGetInfo(&free_bytes, &total_bytes) != SPARK_GPU_SUCCESS )
		return DsparkRefuse(bind, SPARK_STATUS_IO_ERROR, "lane %s cannot read the device's free memory", lane->lane_name);
	bind->device_free_bytes = (uint64_t)free_bytes;
	bind->device_total_bytes = (uint64_t)total_bytes;
	need = lane->pack_bytes + 255u + lane->context_bytes;
	if ( need > (uint64_t)free_bytes )
	{
		snprintf(bind->text, sizeof(bind->text), "lane %s needs %llu bytes of device memory (pack %llu + context cap %llu), %llu of %llu free",
			lane->lane_name, (unsigned long long)need, (unsigned long long)lane->pack_bytes, (unsigned long long)lane->context_bytes,
			(unsigned long long)free_bytes, (unsigned long long)total_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( lane->context_bytes < min_context_bytes )
		return DsparkRefuse(bind, SPARK_STATUS_INVALID_ARGUMENT, below_context_fmt, lane->lane_name);
	memset(&request, 0, sizeof(request)); memset(&options, 0, sizeof(options));
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = lane->pack_bytes;
	snprintf(request.identity.model, sizeof(request.identity.model), "%s", lane->model);
	snprintf(request.identity.revision, sizeof(request.identity.revision), "%s", lane->revision);
	snprintf(request.identity.pack_sha256, sizeof(request.identity.pack_sha256), "%s", lane->pack_sha256);
	snprintf(request.pack_path, sizeof(request.pack_path), "%s", lane->pack_path);
	options.timeout_nanoseconds = lane->timeout_ns;
	*started_out = SparkMonotonicNs();
	status = SparkWeightdLazyPackCreate(lane->weightd_socket, &request, &options, pack_out);
	if ( status != SPARK_STATUS_OK )
		{ snprintf(bind->text, sizeof(bind->text), "lane %s: the pack %s did not bind", lane->lane_name, lane->pack_path); SPARK_FAIL(status); }
	if ( stream_out != 0 && SparkGpuStreamCreateWithFlags(stream_out, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

typedef SparkStatus (*DsparkCloseFn)(void *state);
typedef SparkStatus (*DsparkInitFn)(void *state, const SparkDrafterModuleLane *lane);
typedef uint32_t (*DsparkCapFn)(const void *state);

static inline SparkStatus DsparkDrafterOpen(const SparkDrafterModuleLane *lane, uint64_t min_context_bytes, const char *below_context_fmt,
	const char *bad_pack_fmt, bool show_windows, void **state_out, SparkDrafterModuleBind *bind, void *state,
	SparkWeightdLazyPack **pack_slot, SparkGpuStream *stream_slot, DsparkCloseFn close_fn, DsparkInitFn init_fn, DsparkCapFn cap_fn)
{
	uint64_t started = 0u;
	SparkStatus status;
	*state_out = 0;
	if ( state == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = DsparkValidateLaneAndBindPack(lane, min_context_bytes, below_context_fmt, bind, pack_slot, stream_slot, &started);
	if ( status != SPARK_STATUS_OK ) { (void)close_fn(state); SPARK_FAIL(status); }
	status = init_fn(state, lane);
	if ( status != SPARK_STATUS_OK )
		{ snprintf(bind->text, sizeof(bind->text), bad_pack_fmt, lane->lane_name, lane->pack_path); (void)close_fn(state); SPARK_FAIL(status); }
	bind->bind_ns = SparkMonotonicNs() - started;
	bind->device_bytes = (*pack_slot)->spine_allocation_bytes;
	bind->first_hold = (*pack_slot)->attached.loaded_from_pack;
	if ( show_windows )
		snprintf(bind->text, sizeof(bind->text), "lane %s bound %s with %u sequence windows", lane->lane_name, lane->pack_path, cap_fn != 0 ? cap_fn(state) : 0u);
	else
		snprintf(bind->text, sizeof(bind->text), "lane %s bound %s", lane->lane_name, lane->pack_path);
	*state_out = state;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkUploadRopeTable(float *device_inverse, uint32_t half, uint32_t dim, float theta, SparkGpuStream stream)
{
	float host[64];
	if ( half > 64u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t pair = 0u; pair < half; pair++ )
		host[pair] = 1.0f / powf(theta, (float)(2u * pair) / (float)dim);
	if ( SparkGpuMemcpyAsync(device_inverse, host, (size_t)half * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkUploadYarnTable(float *device_inverse, uint32_t half, uint32_t dim, double base, double factor, double original,
	double beta_fast, double beta_slow, SparkGpuStream stream)
{
	float host[64];
	const double dimension = (double)dim;
	double low = floor(dimension * log(original / (beta_fast * 2.0 * DSPARK_PI)) / (2.0 * log(base)));
	double high = ceil(dimension * log(original / (beta_slow * 2.0 * DSPARK_PI)) / (2.0 * log(base)));
	if ( half > 64u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	low = low < 0.0 ? 0.0 : low;
	high = high > dimension - 1.0 ? dimension - 1.0 : high;
	if ( low == high ) high += 0.001;
	for ( uint32_t pair = 0u; pair < half; pair++ )
	{
		const double base_inv = 1.0 / pow(base, (2.0 * (double)pair) / dimension);
		double ramp = ((double)pair - low) / (high - low);
		ramp = ramp < 0.0 ? 0.0 : ramp > 1.0 ? 1.0 : ramp;
		host[pair] = (float)(base_inv / factor * ramp + base_inv * (1.0 - ramp));
	}
	if ( SparkGpuMemcpyAsync(device_inverse, host, (size_t)half * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkGpuError DsparkLaunchRmsBf16(bool round_norm, const uint16_t *in, const uint16_t *w, uint16_t *out, uint32_t rows, uint32_t dim, float eps, SparkGpuStream s)
{
	if ( round_norm )
		return DSPARK_DRAFTERS(DRAFTERSSKL2_bf16_rmsnorm_pdl_bf16x8, rows, 1u, DSPARK_THREADS, 0u, s, DA_P(in), DA_P(w), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps));
	return DSPARK_DRAFTERS(DRAFTERSSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8, rows, 1u, DSPARK_THREADS, 0u, s, DA_P(in), DA_P(0), DA_P(w), DA_P(0), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps));
}

static inline SparkGpuError DsparkLaunchResidualRmsBf16(bool round_norm, const uint16_t *base, const uint16_t *add, const uint16_t *w, uint16_t *res, uint16_t *out, uint32_t rows, uint32_t dim, float eps, SparkGpuStream s)
{
	const uint32_t id = round_norm ? DRAFTERSSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 : DRAFTERSSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8;
	return DSPARK_DRAFTERS(id, rows, 1u, DSPARK_THREADS, 0u, s, DA_P(base), DA_P(add), DA_P(w), DA_P(res), DA_P(out), DA_U32(dim), DA_U32(dim), DA_F32(eps));
}

static inline SparkGpuError DsparkLaunchRmsF32(const float *in, const uint16_t *add, const uint16_t *w, uint16_t *out, uint32_t rows, uint32_t dim, float eps, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_rms_f32_in_256, rows, 1u, DSPARK_THREADS, 0u, s, DA_P(in), DA_P(add), DA_P(0), DA_P(w), DA_P(out), DA_P(0), DA_U32(dim), DA_F32(eps)); }

static inline SparkGpuError DsparkLaunchResidual(const uint16_t *base, const uint16_t *add, uint16_t *out, uint32_t blocks, uint32_t count, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_residual_out_256, blocks, 1u, DSPARK_THREADS, 0u, s, DA_P(base), DA_P(add), DA_P(0), DA_P(out), DA_U32(0u), DA_U32(count), DA_F32(0.0f)); }

static inline SparkGpuError DsparkLaunchSwiglu(const uint16_t *gate, const uint16_t *up, uint16_t *out, uint32_t blocks, uint32_t count, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_swiglu_sep_256, blocks, 1u, DSPARK_THREADS, 0u, s, DA_P(gate), DA_P(up), DA_P(0), DA_P(out), DA_U32(0u), DA_U32(count), DA_F32(0.0f)); }

static inline SparkGpuError DsparkLaunchEmbedBf16(const uint16_t *embed, const uint32_t *anchor, const uint32_t *mask, uint16_t *hidden, uint32_t rows, uint32_t dim, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_embed_bf16_256, rows, 1u, DSPARK_THREADS, 0u, s, DA_P(embed), DA_P(anchor), DA_P(mask), DA_P(hidden), DA_U32(dim)); }

static inline SparkGpuError DsparkLaunchEmbedF32(const uint16_t *embed, const uint32_t *anchor, const uint32_t *mask, float *hidden, uint32_t rows, uint32_t dim, SparkGpuStream s)
{ return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_embed_f32_256, rows, 1u, DSPARK_THREADS, 0u, s, DA_P(embed), DA_P(anchor), DA_P(mask), DA_P(hidden), DA_U32(dim)); }

static inline SparkGpuError DsparkLaunchHeadNormRopeRing(uint32_t head_threads, uint32_t head_dim, uint32_t window, uint32_t columns,
	DsparkNormMode mode, const uint16_t *in, const uint16_t *w, const float *inv, float gain, const uint32_t *pos, uint32_t rows,
	uint32_t heads, float eps, uint16_t *out, uint16_t *ckeys, const uint64_t *cptr, const uint32_t *bptr, uint64_t loff, uint32_t use_ring, SparkGpuStream s)
{
	const uint32_t id = head_threads == 64u ? DRAFTERSSKL2_draft_head_norm_rope_ring_64 : DRAFTERSSKL2_draft_head_norm_rope_ring_128;
	return DSPARK_DRAFTERS(id, rows * heads, 1u, head_threads, 0u, s, DA_P(in), DA_P(w), DA_P(inv), DA_P(pos), DA_P(out), DA_P(ckeys),
		DA_P(cptr), DA_P(bptr), DA_U64(loff), DA_U32(heads), DA_U32(head_dim), DA_U32(window), DA_U32(columns), DA_U32(mode), DA_U32(use_ring), DA_F32(gain), DA_F32(eps));
}

static inline SparkGpuError DsparkLaunchStoreValuesRing(uint32_t kv_width, uint32_t head_dim, uint32_t window, uint32_t columns,
	const uint16_t *values, const uint32_t *pos, const uint64_t *cptr, const uint32_t *bptr, uint64_t loff, uint16_t *cache, uint32_t rows, SparkGpuStream s)
{
	return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_store_values_ring_256, rows, 1u, DSPARK_THREADS, 0u, s, DA_P(values), DA_P(pos), DA_P(cptr),
		DA_P(bptr), DA_P(cache), DA_U64(loff), DA_U32(kv_width), DA_U32(head_dim), DA_U32(window), DA_U32(columns));
}

static inline SparkGpuError DsparkLaunchAttentionMerge(uint32_t heads, uint32_t kv_heads, uint32_t block, uint32_t columns, uint32_t head_dim,
	uint32_t splits, bool causal, bool paged, bool group_partials, const uint16_t *q, const uint16_t *bk, const uint16_t *bv,
	uint64_t koff, uint64_t voff, const uint64_t *cptr, const uint32_t *bptr, const uint32_t *sptr, float scale, const float *partials, uint16_t *out, SparkGpuStream s)
{
	const uint32_t id = paged ? DRAFTERSSKL2_draft_attn_merge_paged_128 : (head_dim == 64u ? DRAFTERSSKL2_draft_attn_merge_ring_64 : DRAFTERSSKL2_draft_attn_merge_ring_128);
	return DSPARK_DRAFTERS(id, block * heads, 1u, head_dim, 0u, s, DA_P(q), DA_P(bk), DA_P(bv), DA_P(paged ? 0 : cptr), DA_P(paged ? 0 : bptr),
		DA_P(sptr), DA_P(partials), DA_P(out), DA_U64(koff), DA_U64(voff), DA_U32(heads), DA_U32(kv_heads), DA_U32(block), DA_U32(columns),
		DA_U32(splits), DA_U32(causal ? 1u : 0u), DA_U32(group_partials ? 1u : 0u), DA_F32(scale));
}

typedef struct DsparkRingSequence
{
	uint64_t id, control_generation, request_id, last_used;
	uint32_t live, retired;
	int64_t *positions;
	uint32_t *tokens;
	uint16_t *cache;
} DsparkRingSequence;

typedef struct DsparkRingPool
{
	DsparkRingSequence *sequences;
	int64_t *positions_slab;
	uint32_t *tokens_slab;
	uint32_t capacity, window;
	uint64_t clock, gaps, donor_fills;
} DsparkRingPool;

static inline bool DsparkRingPoolInit(DsparkRingPool *pool, uint32_t window, uint32_t max_seq, uint64_t context_bytes, uint64_t seq_elements, uint16_t **caches_out)
{
	uint64_t cap = context_bytes / (seq_elements * sizeof(uint16_t));
	uint32_t limit = max_seq < DSPARK_RING_MAX_SEQ ? max_seq : DSPARK_RING_MAX_SEQ;
	cap = cap < 1u ? 1u : cap > limit ? limit : cap;
	pool->capacity = (uint32_t)cap;
	pool->window = window;
	pool->sequences = (DsparkRingSequence *)calloc(cap, sizeof(DsparkRingSequence));
	pool->positions_slab = (int64_t *)calloc(cap * window, sizeof(int64_t));
	pool->tokens_slab = (uint32_t *)calloc(cap * window, sizeof(uint32_t));
	if ( pool->sequences == 0 || pool->positions_slab == 0 || pool->tokens_slab == 0 || !DSPARK_DEVICE(*caches_out, cap * seq_elements) )
		return false;
	for ( uint32_t i = 0u; i < pool->capacity; i++ )
	{
		pool->sequences[i].positions = pool->positions_slab + (uint64_t)i * window;
		pool->sequences[i].tokens = pool->tokens_slab + (uint64_t)i * window;
		pool->sequences[i].cache = *caches_out + (uint64_t)i * seq_elements;
	}
	return true;
}

static inline void DsparkRingPoolDestroy(DsparkRingPool *pool)
{ free(pool->sequences); free(pool->positions_slab); free(pool->tokens_slab); pool->sequences = 0; pool->positions_slab = 0; pool->tokens_slab = 0; }

static inline uint32_t DsparkRingHeld(uint32_t window, const DsparkRingSequence *s, uint64_t pos) { return s->positions[pos % window] == (int64_t)pos ? 1u : 0u; }

static inline uint64_t DsparkRingCheckedFrom(uint32_t window, const DsparkRingSequence *s, uint64_t first, uint64_t pos)
{
	uint64_t checked = first;
	for ( uint64_t at = first; at < pos; at++ )
		if ( DsparkRingHeld(window, s, at) == 0u ) checked = at + 1u;
	return checked;
}

static inline SparkStatus DsparkRingCopyKvRange(uint32_t layers, uint32_t kv_heads, uint32_t columns, uint32_t head_dim, DsparkRingSequence *dst,
	const DsparkRingSequence *src, uint32_t slot, uint32_t count, SparkGpuStream stream)
{
	const uint64_t layer_kv = (uint64_t)kv_heads * columns * head_dim;
	const size_t bytes = (size_t)count * head_dim * sizeof(uint16_t);
	for ( uint32_t l = 0u; l < layers; l++ )
		for ( uint32_t h = 0u; h < kv_heads; h++ )
		{
			const uint64_t ko = (uint64_t)(2u * l) * layer_kv + ((uint64_t)h * columns + slot) * head_dim;
			if ( SparkGpuMemcpyAsync(dst->cache + ko, src->cache + ko, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync(dst->cache + ko + layer_kv, src->cache + ko + layer_kv, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	return SPARK_STATUS_OK;
}

static inline void DsparkRingReset(uint32_t window, DsparkRingSequence *s)
{ for ( uint32_t slot = 0u; slot < window; slot++ ) { s->positions[slot] = -1; s->tokens[slot] = 0u; } s->retired = 0u; }

static inline DsparkRingSequence *DsparkRingLive(const DsparkRingPool *pool, uint64_t id)
{
	for ( uint32_t i = 0u; i < pool->capacity; i++ )
		if ( pool->sequences[i].live != 0u && pool->sequences[i].retired == 0u && pool->sequences[i].id == id )
			return &pool->sequences[i];
	return 0;
}

static inline SparkStatus DsparkRingCacheReadback(const DsparkRingPool *pool, uint32_t layers, uint64_t layer_kv, uint64_t sequence_id,
	uint32_t layer, uint16_t *keys, uint16_t *values, int64_t *positions)
{
	const DsparkRingSequence *sequence = DsparkRingLive(pool, sequence_id);
	SparkStatus status;
	if ( sequence == 0 || layer >= layers || keys == 0 || values == 0 || positions == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	memcpy(positions, sequence->positions, (size_t)pool->window * sizeof(int64_t));
	status = DsparkReadback(keys, sequence->cache + (uint64_t)(2u * layer) * layer_kv, (size_t)(layer_kv * sizeof(uint16_t)));
	if ( status == SPARK_STATUS_OK )
		status = DsparkReadback(values, sequence->cache + (uint64_t)(2u * layer + 1u) * layer_kv, (size_t)(layer_kv * sizeof(uint16_t)));
	return status;
}

static inline DsparkRingSequence *DsparkRingClaim(const DsparkRingPool *pool)
{
	DsparkRingSequence *oldest = 0;
	for ( uint32_t i = 0u; i < pool->capacity; i++ )
	{
		DsparkRingSequence *s = &pool->sequences[i];
		if ( s->live == 0u ) return s;
		if ( oldest == 0 || s->last_used < oldest->last_used ) oldest = s;
	}
	return oldest;
}

static inline uint32_t DsparkRingUsable(uint32_t window, const DsparkRingSequence *s, const DsparkRingSequence *d, const SparkDraftServerRequest *r, uint64_t pos)
{ return DsparkRingHeld(window, s, pos) == 0u && DsparkRingHeld(window, d, pos) != 0u && pos < r->committed_token_count && d->tokens[pos % window] == r->committed_token_ids[pos] ? 1u : 0u; }

typedef SparkStatus (*DsparkRingCopySlotsFn)(DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx);

static inline SparkStatus DsparkRingFillFromDonors(DsparkRingPool *pool, DsparkRingSequence *sequence, const SparkDraftServerRequest *request,
	uint64_t first, DsparkRingCopySlotsFn copy_slots, void *ctx)
{
	const uint32_t window = pool->window;
	uint8_t tried[DSPARK_RING_MAX_SEQ];
	memset(tried, 0, sizeof(tried));
	for ( ;; )
	{
		DsparkRingSequence *donor = 0;
		uint32_t chosen = 0u, missing = 0u;
		uint64_t position = first;
		for ( uint64_t at = first; at < request->position; at++ )
			missing += DsparkRingHeld(window, sequence, at) == 0u ? 1u : 0u;
		if ( missing == 0u ) return SPARK_STATUS_OK;
		for ( uint32_t i = 0u; i < pool->capacity; i++ )
		{
			DsparkRingSequence *other = &pool->sequences[i];
			if ( other->live != 0u && other != sequence && tried[i] == 0u && (donor == 0 || other->last_used > donor->last_used) )
				{ donor = other; chosen = i; }
		}
		if ( donor == 0 ) return SPARK_STATUS_OK;
		tried[chosen] = 1u;
		while ( position < request->position )
		{
			uint64_t stop = position;
			if ( DsparkRingUsable(window, sequence, donor, request, position) == 0u ) { position++; continue; }
			while ( stop < request->position && DsparkRingUsable(window, sequence, donor, request, stop) != 0u && (stop == position || stop % window != 0u) )
				stop++;
			if ( copy_slots(sequence, donor, (uint32_t)(position % window), (uint32_t)(stop - position), ctx) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			for ( uint64_t at = position; at < stop; at++ )
				{ sequence->positions[at % window] = (int64_t)at; sequence->tokens[at % window] = donor->tokens[at % window]; pool->donor_fills++; }
			position = stop;
		}
	}
}

static inline void DsparkRingSpan(uint32_t window, uint32_t block, uint32_t sliding, bool per_row_mask, DsparkRingSequence *sequence,
	uint64_t checked, uint64_t position, uint32_t *start_out, uint32_t *block_at_out, uint32_t *masked_out, uint8_t *valid, size_t valid_bytes)
{
	const uint64_t count = position - checked;
	const uint32_t first = count != 0u ? (uint32_t)(checked % window) : 0u, end = first + (uint32_t)count;
	uint32_t newer = 0u;
	memset(valid, 0, valid_bytes);
	*masked_out = 0u;
	if ( !per_row_mask && count == window ) { *start_out = 0u; *block_at_out = window; return; }
	for ( uint32_t slot = end; slot < window && slot < end + block; slot++ )
		newer |= count != 0u && sequence->positions[slot] > (int64_t)(position - 1u) ? 1u : 0u;
	if ( (!per_row_mask || position <= sliding - block) && end <= window && newer == 0u )
	{
		for ( uint32_t slot = end; slot < window && slot < end + block; slot++ ) sequence->positions[slot] = -1;
		*start_out = first; *block_at_out = end;
		return;
	}
	for ( uint64_t at = checked; at < position; at++ )
		valid[at % window] = per_row_mask ? (uint8_t)((1u << ((position - at <= sliding - block ? block - 1u : (uint32_t)((sliding - 1u) - (position - at))) + 1u)) - 1u) : 1u;
	*masked_out = 1u; *start_out = 0u; *block_at_out = window;
}

typedef SparkStatus (*DsparkRingIngestRowsFn)(DsparkRingSequence *sequence, uint32_t part, void *ctx);

static inline SparkStatus DsparkRingIngestFrame(DsparkRingPool *pool, uint32_t taps_count, uint32_t hidden_dim, uint32_t ingest_rows_cap,
	const SparkTapStreamReaderFrame *frame, uint16_t *host_taps, uint32_t *host_positions, uint16_t *taps, uint32_t *positions,
	SparkGpuStream stream, uint64_t *frames_counter, uint64_t *rows_counter, DsparkRingIngestRowsFn ingest_rows, void *ctx)
{
	const uint32_t window = pool->window, tap_width = taps_count * hidden_dim, rows = frame->header.row_count;
	const uint64_t hidden = frame->hello != 0 ? frame->hello->hidden : 0u;
	const uint32_t skip = rows > window ? rows - window : 0u;
	const uint64_t first = frame->header.first_position + skip;
	DsparkRingSequence *sequence;
	SparkStatus status = SPARK_STATUS_OK;
	if ( rows == 0u ) return SPARK_STATUS_OK;
	if ( frame->required_count != taps_count || hidden != hidden_dim || frame->rows == 0 ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( uint32_t tap = 0u; tap < taps_count; tap++ )
		if ( ((uint64_t)frame->required_index[tap] + 1u) * hidden_dim > frame->row_elements ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( frame->header.first_position + rows > UINT32_MAX ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	sequence = DsparkRingLive(pool, frame->header.sequence_id);
	if ( sequence != 0 && frame->header.first_position != 0u &&
		(sequence->control_generation != frame->header.control_generation || sequence->request_id != frame->header.request_id) )
		{ sequence->retired = 1u; sequence->last_used = ++pool->clock; sequence = 0; }
	if ( sequence == 0 ) { sequence = DsparkRingClaim(pool); DsparkRingReset(window, sequence); sequence->live = 1u; sequence->id = frame->header.sequence_id; }
	else if ( frame->header.first_position == 0u ) DsparkRingReset(window, sequence);
	sequence->control_generation = frame->header.control_generation;
	sequence->request_id = frame->header.request_id;
	sequence->last_used = ++pool->clock;
	for ( uint32_t row = skip; row < rows; row++ ) sequence->positions[(frame->header.first_position + row) % window] = -1;
	for ( uint32_t done = skip; done < rows && status == SPARK_STATUS_OK; done += ingest_rows_cap )
	{
		const uint32_t part = rows - done < ingest_rows_cap ? rows - done : ingest_rows_cap;
		for ( uint32_t row = 0u; row < part; row++ )
		{
			const uint16_t *source = frame->rows + (uint64_t)(done + row) * frame->row_elements;
			for ( uint32_t tap = 0u; tap < taps_count; tap++ )
				memcpy(host_taps + (uint64_t)row * tap_width + (uint64_t)tap * hidden_dim,
					source + (uint64_t)frame->required_index[tap] * hidden_dim, hidden_dim * sizeof(uint16_t));
			host_positions[row] = (uint32_t)(frame->header.first_position + done + row);
		}
		if ( SparkGpuMemcpyAsync(taps, host_taps, (size_t)part * tap_width * sizeof(uint16_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(positions, host_positions, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			{ (void)SparkGpuStreamSynchronize(stream); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
		status = ingest_rows(sequence, part, ctx);
	}
	if ( status == SPARK_STATUS_OK )
	{
		for ( uint32_t slot = 0u; slot < window; slot++ )
			if ( sequence->positions[slot] >= (int64_t)first ) sequence->positions[slot] = -1;
		for ( uint32_t row = skip; row < rows; row++ )
		{
			const uint64_t position = frame->header.first_position + row;
			sequence->positions[position % window] = (int64_t)position;
			sequence->tokens[position % window] = frame->tokens != 0 ? frame->tokens[row] : 0u;
		}
	}
	(*frames_counter)++; (*rows_counter) += rows;
	return status;
}

static inline SparkStatus DsparkRingPrepareProposeContext(DsparkRingPool *pool, const SparkDraftServerRequest *request, uint64_t first,
	SparkGpuStream stream, DsparkRingSequence **seq_out, uint64_t *checked_out, DsparkRingCopySlotsFn copy_slots, void *ctx)
{
	const uint32_t window = pool->window;
	DsparkRingSequence *sequence = DsparkRingLive(pool, request->sequence_id);
	uint64_t checked = first;
	SparkStatus status;
	if ( sequence == 0 || (request->position != 0u && DsparkRingHeld(window, sequence, request->position - 1u) == 0u) )
		return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
	status = DsparkRingFillFromDonors(pool, sequence, request, first, copy_slots, ctx);
	if ( status != SPARK_STATUS_OK ) return DsparkSettle(stream, status);
	for ( uint64_t position = first; position < request->position; position++ )
		if ( DsparkRingHeld(window, sequence, position) == 0u ) checked = position + 1u;
	if ( checked != first ) pool->gaps++;
	if ( request->committed_token_count < request->position ) return DsparkSettle(stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
	for ( uint64_t position = checked; position < request->position; position++ )
		if ( sequence->tokens[position % window] != request->committed_token_ids[position] )
			return DsparkSettle(stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
	*seq_out = sequence; *checked_out = checked;
	return SPARK_STATUS_OK;
}

typedef struct DsparkPagedSequence
{
	uint64_t id, control_generation, request_id, held_end, verified, last_used;
	uint32_t retired, page_count;
	uint16_t **pages;
	uint8_t *held;
	uint32_t *tokens;
} DsparkPagedSequence;

typedef struct DsparkPagedPool
{
	uint64_t context_bytes, page_bytes, pages_used, clock;
	uint32_t page_positions, pages_max, sequences_max, runs_max;
	DsparkPagedSequence sequences[DSPARK_PAGED_MAX_SEQ];
} DsparkPagedPool;

static inline void DsparkPagedPoolConfig(DsparkPagedPool *pool, uint32_t page_positions, uint32_t pages_max, uint64_t page_bytes,
	uint32_t sequences_max, uint32_t runs_max, uint64_t context_bytes)
{
	pool->page_positions = page_positions; pool->pages_max = pages_max; pool->page_bytes = page_bytes;
	pool->sequences_max = sequences_max < DSPARK_PAGED_MAX_SEQ ? sequences_max : DSPARK_PAGED_MAX_SEQ;
	pool->runs_max = runs_max; pool->context_bytes = context_bytes;
}

static inline void DsparkPagedFree(DsparkPagedPool *pool, DsparkPagedSequence *s)
{
	for ( uint32_t p = 0u; p < s->page_count; p++ )
		if ( s->pages[p] != 0 ) { (void)SparkGpuFree(s->pages[p]); pool->pages_used--; }
	free(s->pages); free(s->held); free(s->tokens);
	memset(s, 0, sizeof(*s));
}

static inline void DsparkPagedFreeAll(DsparkPagedPool *pool)
{ for ( uint32_t i = 0u; i < pool->sequences_max; i++ ) if ( pool->sequences[i].pages != 0 ) DsparkPagedFree(pool, &pool->sequences[i]); }

static inline DsparkPagedSequence *DsparkPagedFind(DsparkPagedPool *pool, uint64_t id, uint32_t create)
{
	DsparkPagedSequence *empty = 0, *oldest = 0;
	for ( uint32_t i = 0u; i < pool->sequences_max; i++ )
	{
		DsparkPagedSequence *s = &pool->sequences[i];
		if ( s->pages != 0 && s->retired == 0u && s->id == id ) { s->last_used = ++pool->clock; return s; }
		if ( s->pages == 0 && empty == 0 ) empty = s;
		if ( s->pages != 0 && (oldest == 0 || s->last_used < oldest->last_used) ) oldest = s;
	}
	if ( create == 0u ) return 0;
	if ( empty == 0 ) { DsparkPagedFree(pool, oldest); empty = oldest; }
	empty->pages = (uint16_t **)calloc(pool->pages_max, sizeof(uint16_t *));
	if ( empty->pages == 0 ) return 0;
	empty->id = id; empty->last_used = ++pool->clock;
	return empty;
}

static inline SparkStatus DsparkPagedEnsurePages(DsparkPagedPool *pool, DsparkPagedSequence *s, uint64_t end, const DsparkPagedSequence *donor)
{
	const uint64_t needed = (end + pool->page_positions - 1u) / pool->page_positions, had = (uint64_t)s->page_count * pool->page_positions;
	uint8_t *held;
	uint32_t *tokens;
	if ( needed > pool->pages_max ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( needed <= s->page_count ) return SPARK_STATUS_OK;
	held = (uint8_t *)realloc(s->held, (size_t)(needed * pool->page_positions));
	if ( held == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->held = held; memset(held + had, 0, (size_t)(needed * pool->page_positions - had));
	tokens = (uint32_t *)realloc(s->tokens, (size_t)(needed * pool->page_positions) * sizeof(uint32_t));
	if ( tokens == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->tokens = tokens; memset(tokens + had, 0, (size_t)(needed * pool->page_positions - had) * sizeof(uint32_t));
	for ( uint64_t page = s->page_count; page < needed; page++ )
	{
		while ( (pool->pages_used + 1u) * pool->page_bytes > pool->context_bytes )
		{
			DsparkPagedSequence *oldest = 0;
			for ( uint32_t i = 0u; i < pool->sequences_max; i++ )
			{
				DsparkPagedSequence *cand = &pool->sequences[i];
				if ( cand->pages != 0 && cand != s && cand != donor && (oldest == 0 || cand->last_used < oldest->last_used) ) oldest = cand;
			}
			if ( oldest == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			DsparkPagedFree(pool, oldest);
		}
		if ( SparkGpuMalloc((void **)&s->pages[page], (size_t)pool->page_bytes) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		pool->pages_used++; s->page_count = (uint32_t)page + 1u;
	}
	return SPARK_STATUS_OK;
}

static inline void DsparkPagedForget(const DsparkPagedPool *pool, DsparkPagedSequence *s, uint64_t first)
{
	const uint64_t cap = (uint64_t)s->page_count * pool->page_positions;
	if ( first < cap ) memset(s->held + first, 0, (size_t)(cap - first));
	if ( s->held_end > first ) s->held_end = first;
	if ( s->verified > first ) s->verified = first;
}

static inline uint32_t DsparkPagedCovers(const DsparkPagedPool *pool, const DsparkPagedSequence *s, uint64_t pos)
{ return pos == 0u ? 1u : (s != 0 && pos - 1u < (uint64_t)s->page_count * pool->page_positions && s->held[pos - 1u] != 0u ? 1u : 0u); }

static inline uint32_t DsparkPagedComplete(const DsparkPagedPool *pool, const DsparkPagedSequence *s, uint64_t pos)
{ return pos <= (uint64_t)s->page_count * pool->page_positions && memchr(s->held, 0, (size_t)pos) == 0 ? 1u : 0u; }

static inline uint32_t DsparkPagedTokensMatch(const DsparkPagedPool *pool, DsparkPagedSequence *s, const SparkDraftServerRequest *r)
{
	const uint64_t cap = (uint64_t)s->page_count * pool->page_positions, end = r->position < cap ? r->position : cap;
	uint32_t complete = end == r->position ? 1u : 0u;
	if ( (uint64_t)r->committed_token_count < r->position ) return 0u;
	for ( uint64_t at = s->verified; at < end; at++ )
	{
		if ( s->held[at] == 0u ) complete = 0u;
		else if ( s->tokens[at] != r->committed_token_ids[at] ) return 0u;
	}
	if ( complete != 0u && end > s->verified ) s->verified = end;
	return 1u;
}

static inline SparkStatus DsparkPagedBuildRuns(const DsparkPagedPool *pool, const DsparkPagedSequence *s, uint64_t pos,
	uint32_t *runs_out, uint32_t *run_first, uint32_t *run_pos, uint32_t *held_out)
{
	const uint64_t cap = s != 0 ? (uint64_t)s->page_count * pool->page_positions : 0u, limit = pos < cap ? pos : cap;
	uint64_t at = 0u, held = 0u;
	*runs_out = 0u;
	while ( at < limit )
	{
		const uint8_t *start = (const uint8_t *)memchr(s->held + at, 1, (size_t)(limit - at)), *stop;
		uint64_t begin, finish;
		if ( start == 0 ) break;
		begin = (uint64_t)(start - s->held);
		stop = (const uint8_t *)memchr(start, 0, (size_t)(limit - begin));
		finish = stop != 0 ? (uint64_t)(stop - s->held) : limit;
		if ( *runs_out == pool->runs_max ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		run_first[*runs_out] = (uint32_t)held; run_pos[*runs_out] = (uint32_t)begin;
		(*runs_out)++; held += finish - begin; at = finish;
	}
	*held_out = (uint32_t)held;
	return SPARK_STATUS_OK;
}

typedef SparkStatus (*DsparkPagedCopyRowsFn)(DsparkPagedSequence *dst, const DsparkPagedSequence *src, uint64_t at, uint64_t stop, void *ctx);

static inline SparkStatus DsparkPagedFillFromDonors(DsparkPagedPool *pool, DsparkPagedSequence *sequence, const SparkDraftServerRequest *request,
	DsparkPagedCopyRowsFn copy_rows, void *ctx)
{
	uint64_t tried = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	while ( status == SPARK_STATUS_OK && DsparkPagedComplete(pool, sequence, request->position) == 0u )
	{
		DsparkPagedSequence *donor = 0;
		uint32_t chosen = pool->sequences_max;
		for ( uint32_t i = 0u; i < pool->sequences_max; i++ )
		{
			DsparkPagedSequence *other = &pool->sequences[i];
			if ( other->pages != 0 && other != sequence && ((tried >> i) & 1u) == 0u && (donor == 0 || other->last_used > donor->last_used) )
				{ donor = other; chosen = i; }
		}
		if ( donor == 0 ) break;
		tried |= UINT64_C(1) << chosen;
		{
			const uint64_t dcap = (uint64_t)donor->page_count * pool->page_positions, shared = request->position < dcap ? request->position : dcap;
			uint64_t prefix = 0u, at = 0u;
			while ( prefix < shared && donor->tokens[prefix] == request->committed_token_ids[prefix] ) prefix++;
			if ( prefix == 0u ) continue;
			status = DsparkPagedEnsurePages(pool, sequence, prefix, donor);
			while ( status == SPARK_STATUS_OK && at < prefix )
			{
				uint64_t stop;
				if ( donor->held[at] == 0u || sequence->held[at] != 0u ) { at++; continue; }
				stop = at + 1u;
				while ( stop < prefix && donor->held[stop] != 0u && sequence->held[stop] == 0u ) stop++;
				status = copy_rows(sequence, donor, at, stop, ctx);
				if ( status == SPARK_STATUS_OK )
					{ memset(sequence->held + at, 1, (size_t)(stop - at)); memcpy(sequence->tokens + at, donor->tokens + at, (size_t)(stop - at) * sizeof(uint32_t)); }
				at = stop;
			}
		}
	}
	return status;
}

typedef SparkStatus (*DsparkPagedBeforeChunksFn)(DsparkPagedSequence *sequence, void *ctx);
typedef SparkStatus (*DsparkPagedWriteChunkFn)(DsparkPagedSequence *sequence, uint64_t first, uint32_t part, void *ctx);

static inline SparkStatus DsparkPagedIngestFrame(DsparkPagedPool *pool, uint32_t taps_count, uint32_t hidden_dim, uint32_t ingest_rows_cap,
	const SparkTapStreamReaderFrame *frame, uint16_t *host_taps, uint32_t *host_positions, uint16_t *taps, uint32_t *positions,
	SparkGpuStream stream, uint64_t *frames_counter, uint64_t *rows_counter, DsparkPagedBeforeChunksFn before_chunks,
	DsparkPagedWriteChunkFn write_chunk, void *ctx)
{
	const uint32_t tap_width = taps_count * hidden_dim, rows = frame->header.row_count;
	const uint64_t first = frame->header.first_position, end = first + rows, hidden = frame->hello != 0 ? frame->hello->hidden : 0u;
	DsparkPagedSequence *sequence;
	SparkStatus status;
	if ( rows == 0u ) return SPARK_STATUS_OK;
	if ( frame->required_count != taps_count || hidden != hidden_dim || frame->rows == 0 ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( uint32_t tap = 0u; tap < taps_count; tap++ )
		if ( ((uint64_t)frame->required_index[tap] + 1u) * hidden_dim > frame->row_elements ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( end > (uint64_t)pool->pages_max * pool->page_positions ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	sequence = DsparkPagedFind(pool, frame->header.sequence_id, 0u);
	if ( sequence != 0 && first != 0u &&
		(sequence->control_generation != frame->header.control_generation || sequence->request_id != frame->header.request_id) )
		{ sequence->retired = 1u; sequence = 0; }
	if ( sequence == 0 )
	{
		sequence = DsparkPagedFind(pool, frame->header.sequence_id, 1u);
		if ( sequence == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		sequence->control_generation = frame->header.control_generation; sequence->request_id = frame->header.request_id;
	}
	status = DsparkPagedEnsurePages(pool, sequence, end, 0);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( first == 0u ) { DsparkPagedForget(pool, sequence, 0u); sequence->control_generation = frame->header.control_generation; sequence->request_id = frame->header.request_id; }
	DsparkPagedForget(pool, sequence, first);
	status = before_chunks != 0 ? before_chunks(sequence, ctx) : SPARK_STATUS_OK;
	for ( uint32_t done = 0u; done < rows && status == SPARK_STATUS_OK; done += ingest_rows_cap )
	{
		const uint32_t part = rows - done < ingest_rows_cap ? rows - done : ingest_rows_cap;
		for ( uint32_t row = 0u; row < part; row++ )
		{
			const uint16_t *source = frame->rows + (uint64_t)(done + row) * frame->row_elements;
			for ( uint32_t tap = 0u; tap < taps_count; tap++ )
				memcpy(host_taps + (uint64_t)row * tap_width + (uint64_t)tap * hidden_dim,
					source + (uint64_t)frame->required_index[tap] * hidden_dim, hidden_dim * sizeof(uint16_t));
			host_positions[row] = (uint32_t)(first + done + row);
		}
		if ( SparkGpuMemcpyAsync(taps, host_taps, (size_t)part * tap_width * sizeof(uint16_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(positions, host_positions, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			{ (void)SparkGpuStreamSynchronize(stream); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
		status = write_chunk(sequence, first + done, part, ctx);
	}
	if ( status == SPARK_STATUS_OK )
	{
		memset(sequence->held + first, 1, rows);
		if ( frame->tokens != 0 ) memcpy(sequence->tokens + first, frame->tokens, (size_t)rows * sizeof(uint32_t));
		sequence->held_end = end;
	}
	(*frames_counter)++; (*rows_counter) += rows;
	return status;
}

typedef struct DsparkMarkovShape { uint32_t block, hidden, vocab, draft_vocab, markov, candidates, branches, branch_stride; bool has_d2t; } DsparkMarkovShape;
typedef struct DsparkMarkovDraftView { const uint64_t *seed; const uint32_t *anchor, *position, *top_k; const float *inverse_temperature, *nucleus; const uint32_t *drafts; const float *scale; } DsparkMarkovDraftView;
typedef struct DsparkMarkovPicksView { uint32_t *tokens; float *scores; uint32_t *alt_tokens; float *alt_scores; uint32_t *branch_fork, *branch_len, *branch_tokens; float *branch_scores; void *device_base, *host_base; size_t bytes; } DsparkMarkovPicksView;

static inline SparkStatus DsparkLaunchMarkovHeads(const DsparkMarkovShape *s, const uint16_t *head, const uint16_t *y, uint16_t *logits,
	SparkDrafterTopkBf16Workspace *topk_ws, uint32_t *cands, float *mrow, const uint16_t *mprev, const uint16_t *mnext, const int64_t *d2t,
	const uint16_t *cw, const uint16_t *cb, const DsparkMarkovDraftView *dv, const DsparkMarkovPicksView *pv, uint32_t branch_steps,
	uint32_t tree_enabled, uint32_t mps, SparkGpuStream stream)
{
	const int64_t *d2t_ptr = s->has_d2t ? d2t : (const int64_t *)0;
	SparkStatus status = DsparkGemm(head, y, logits, s->block, s->hidden, s->draft_vocab, mps, stream);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( SparkDrafterTopkBf16Launch(logits, s->block, s->draft_vocab, s->candidates, topk_ws, cands, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t step = 0u; step < s->block; step++ )
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_markov_row_256, s->candidates / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, stream,
				DA_P(dv->anchor), DA_P(pv->tokens), DA_P(0), DA_P(cands), DA_P(logits), DA_P(mprev), DA_P(mnext), DA_P(mrow),
				DA_U32(step), DA_U32(s->draft_vocab), DA_U32(s->markov), DA_U32(s->candidates), DA_U32(0u)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_markov_pick_1024, 1u, 1u, DSPARK_PICK_THREADS, 0u, stream,
				DA_P(dv->seed), DA_P(dv->anchor), DA_P(dv->position), DA_P(dv->top_k), DA_P(dv->inverse_temperature), DA_P(dv->nucleus),
				DA_P(mrow), DA_P(cands), DA_P(d2t_ptr), DA_P(y), DA_P(mprev), DA_P(cw), DA_P(cb), DA_P(pv->tokens), DA_P(pv->scores),
				DA_P(pv->alt_tokens), DA_P(pv->alt_scores), DA_U32(step), DA_U32(s->hidden), DA_U32(s->vocab), DA_U32(s->markov), DA_U32(s->candidates)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( tree_enabled != 0u )
	{
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_select_32, 1u, 1u, DSPARK_WARP, 0u, stream, DA_P(dv->drafts), DA_P(pv->tokens),
				DA_P(pv->alt_tokens), DA_P(pv->alt_scores), DA_P(pv->branch_fork), DA_P(pv->branch_len), DA_P(pv->branch_tokens),
				DA_P(pv->branch_scores), DA_U32(s->block), DA_U32(s->branches), DA_U32(s->branch_stride), DA_F32(SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		for ( uint32_t offset = 1u; offset < branch_steps; offset++ )
			if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_row_256, s->candidates / DSPARK_WARPS, s->branches, DSPARK_THREADS, 0u, stream,
					DA_P(dv->drafts), DA_P(pv->branch_fork), DA_P(pv->branch_tokens), DA_P(cands), DA_P(logits), DA_P(mprev), DA_P(mnext), DA_P(mrow),
					DA_U32(offset), DA_U32(s->draft_vocab), DA_U32(s->markov), DA_U32(s->candidates), DA_U32(s->branch_stride)) != SPARK_GPU_SUCCESS ||
				DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_pick_1024, s->branches, 1u, DSPARK_PICK_THREADS, 0u, stream,
					DA_P(dv->drafts), DA_P(dv->scale), DA_P(mrow), DA_P(cands), DA_P(d2t_ptr), DA_P(pv->branch_fork), DA_P(pv->branch_len),
					DA_P(pv->branch_tokens), DA_P(pv->branch_scores), DA_U32(offset), DA_U32(s->vocab), DA_U32(s->candidates), DA_U32(s->branch_stride)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( SparkGpuMemcpyAsync(pv->host_base, pv->device_base, pv->bytes, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t DsparkPackMarkovTree(uint32_t anchor, uint32_t source, const uint32_t *tokens, const float *scores,
	const uint32_t *alt_tokens, const float *alt_scores, const uint32_t *bfork, const uint32_t *blen, const uint32_t *btoks,
	const float *bscores, uint32_t branches_n, uint32_t bstride, uint32_t tree, uint32_t drafts, uint32_t requested, uint32_t limit, SparkDraftBridgeNode *nodes)
{
	SparkDraftTreeBranch branches[DSPARK_TREE_MAX_DRAFTS];
	uint32_t branch_count = 0u;
	if ( tree != 0u )
		for ( uint32_t step = 0u; step < drafts && step < DSPARK_TREE_MAX_DRAFTS; step++ )
		{
			uint32_t matched = branches_n;
			for ( uint32_t b = 0u; b < branches_n; b++ )
				if ( blen[b] > 0u && bfork[b] == step ) matched = b;
			branches[branch_count].fork_step = step;
			if ( matched < branches_n )
			{
				const uint32_t len = blen[matched];
				branches[branch_count].length = len;
				for ( uint32_t k = 0u; k < len; k++ )
					{ branches[branch_count].tokens[k] = btoks[matched * bstride + k]; branches[branch_count].scores[k] = bscores[matched * bstride + k]; }
			}
			else
				{ branches[branch_count].length = 1u; branches[branch_count].tokens[0] = alt_tokens[step]; branches[branch_count].scores[0] = alt_scores[step]; }
			branch_count++;
		}
	return SparkDraftTreePackBranches(anchor, source, tokens, scores, branches, branch_count, drafts, requested, limit, SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
}

static inline uint32_t DsparkPackGridTree(uint32_t anchor, uint32_t source, const uint32_t *tokens, const float *scores,
	const uint32_t *btoks, const float *bscores, uint32_t branch_len, uint32_t tree, uint32_t drafts, uint32_t requested, uint32_t limit, SparkDraftBridgeNode *nodes)
{
	SparkDraftTreeBranch branches[DSPARK_TREE_MAX_DRAFTS];
	uint32_t branch_count = 0u;
	if ( tree != 0u )
		for ( uint32_t step = 0u; step < drafts && step < DSPARK_TREE_MAX_DRAFTS; step++ )
		{
			const uint32_t len = drafts - step < branch_len ? drafts - step : branch_len;
			branches[branch_count].fork_step = step;
			branches[branch_count].length = len;
			for ( uint32_t k = 0u; k < len; k++ )
				{ branches[branch_count].tokens[k] = btoks[step * branch_len + k]; branches[branch_count].scores[k] = bscores[step * branch_len + k]; }
			branch_count++;
		}
	return SparkDraftTreePackBranches(anchor, source, tokens, scores, branches, branch_count, drafts, requested, limit, SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
}

#endif
