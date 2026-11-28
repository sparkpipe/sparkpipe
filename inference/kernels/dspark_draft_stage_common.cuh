#ifndef SPARKPIPE_DSPARK_DRAFT_STAGE_COMMON_CUH
#define SPARKPIPE_DSPARK_DRAFT_STAGE_COMMON_CUH

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_draft_tree_pack.h"
#include "sparkpipe/spark_drafter_module.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "inference/kernels/dense_rows.cuh"
#include "runtime/launch.h"
#include "skl2_drafters_embedded.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>

#define SPARK_DRAFTER_GRAPH_SLOTS 16u
#define SPARK_DRAFTER_TOPK_CHUNKS 16u
#define SPARK_DRAFTER_TOPK_BUCKETS 2048u
#define SPARK_DRAFTER_TOPK_LSB 32u
#define SPARK_DRAFTER_TOPK_THREADS 256u
#define SPARK_DRAFTER_TOPK_WARPS (SPARK_DRAFTER_TOPK_THREADS / 32u)

#define DSPARK_PACK_MAGIC 0x4B505244u
#define DSPARK_PACK_VERSION 1u
#define DSPARK_PACK_ALIGNMENT 128u
#define DSPARK_PI 3.14159265358979323846
#define DSPARK_INVERSE_PI 0.31830988618379067154
#define DSPARK_THREADS 256u
#define DSPARK_WARP 32u
#define DSPARK_WARPS (DSPARK_THREADS / DSPARK_WARP)
#define DSPARK_PICK_THREADS 1024u

#define DSPARK_DEVICE(field, count) (SparkGpuMalloc((void **)&(field), (size_t)(count) * sizeof(*(field))) == SPARK_GPU_SUCCESS)

struct DraftersSkl2BundleTag {};

template<typename... Args>
static inline SparkGpuError DraftersSkl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<DraftersSkl2BundleTag>(kDraftersSkl2Cubin, sizeof(kDraftersSkl2Cubin), (const char *)kDraftersSkl2Manifest,
		sizeof(kDraftersSkl2Manifest) - 1u, kDraftersSkl2Names, (uint32_t)DRAFTERSSKL2_COUNT, id, grid, block, shared, stream, args...);
}

template<typename T, typename StructT>
static inline const T *DsparkFieldPtr(const StructT *base, size_t offset)
{
	return (const T *)((const uint8_t *)base + offset);
}

template<typename T, typename StructT>
static inline T *DsparkFieldMutPtr(StructT *base, size_t offset)
{
	return (T *)((uint8_t *)base + offset);
}

typedef struct SparkDrafterGraphSlot
{
	uint64_t key;
	uint64_t last_used;
	SparkGpuGraphExec exec;
	uint32_t valid;
	uint32_t warmed;
} SparkDrafterGraphSlot;

typedef struct SparkDrafterGraphCache
{
	uint64_t clock;
	uint32_t disabled;
	uint32_t reserved;
	SparkDrafterGraphSlot slots[SPARK_DRAFTER_GRAPH_SLOTS];
} SparkDrafterGraphCache;

static inline void SparkDrafterGraphCacheDestroy(SparkDrafterGraphCache *cache)
{
	if ( cache == 0 )
		return;
	for ( uint32_t index = 0u; index < SPARK_DRAFTER_GRAPH_SLOTS; index++ )
	{
		if ( cache->slots[index].valid != 0u && cache->slots[index].exec != 0 )
			(void)SparkGpuGraphExecDestroy(cache->slots[index].exec);
		memset(&cache->slots[index], 0, sizeof(cache->slots[index]));
	}
}

template<class ReplayFn>
static inline SparkStatus SparkDrafterGraphRun(SparkDrafterGraphCache *cache, SparkGpuStream stream, uint64_t key, ReplayFn &&replay)
{
	if ( cache == 0 || cache->disabled != 0u )
		return replay();
	SparkDrafterGraphSlot *slot = 0;
	for ( uint32_t index = 0u; index < SPARK_DRAFTER_GRAPH_SLOTS; index++ )
	{
		if ( (cache->slots[index].valid != 0u || cache->slots[index].warmed != 0u) && cache->slots[index].key == key )
		{
			slot = &cache->slots[index];
			break;
		}
	}
	if ( slot != 0 && slot->valid != 0u )
	{
		slot->last_used = ++cache->clock;
		return SparkGpuGraphLaunch(slot->exec, stream) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( slot == 0 )
	{
		for ( uint32_t index = 0u; index < SPARK_DRAFTER_GRAPH_SLOTS; index++ )
			if ( cache->slots[index].valid == 0u && cache->slots[index].warmed == 0u )
			{
				slot = &cache->slots[index];
				break;
			}
		if ( slot == 0 )
		{
			slot = &cache->slots[0];
			for ( uint32_t index = 1u; index < SPARK_DRAFTER_GRAPH_SLOTS; index++ )
				if ( cache->slots[index].last_used < slot->last_used )
					slot = &cache->slots[index];
			if ( slot->valid != 0u && slot->exec != 0 )
				(void)SparkGpuGraphExecDestroy(slot->exec);
			memset(slot, 0, sizeof(*slot));
		}
		slot->key = key;
		slot->warmed = 1u;
		slot->last_used = ++cache->clock;
		return replay();
	}
	slot->last_used = ++cache->clock;
	if ( SparkGpuStreamBeginCapture(stream, SPARK_GPU_CAPTURE_MODE_THREAD_LOCAL) != SPARK_GPU_SUCCESS )
	{
		cache->disabled = 1u;
		return replay();
	}
	SparkStatus status = replay();
	SparkGpuGraph graph = 0;
	if ( SparkGpuStreamEndCapture(stream, &graph) != SPARK_GPU_SUCCESS || status != SPARK_STATUS_OK || graph == 0 )
	{
		if ( graph != 0 )
			(void)SparkGpuGraphDestroy(graph);
		cache->disabled = 1u;
		return replay();
	}
	SparkGpuGraphExec exec = 0;
	if ( SparkGpuGraphInstantiate(&exec, graph, 0ull) != SPARK_GPU_SUCCESS || exec == 0 )
	{
		(void)SparkGpuGraphDestroy(graph);
		cache->disabled = 1u;
		return replay();
	}
	(void)SparkGpuGraphDestroy(graph);
	if ( SparkGpuGraphUpload(exec, stream) != SPARK_GPU_SUCCESS || SparkGpuGraphLaunch(exec, stream) != SPARK_GPU_SUCCESS )
	{
		(void)SparkGpuGraphExecDestroy(exec);
		cache->disabled = 1u;
		return replay();
	}
	slot->exec = exec;
	slot->valid = 1u;
	return SPARK_STATUS_OK;
}

typedef struct SparkDrafterTopkBf16Workspace
{
	uint32_t *hist;
	uint32_t *chunk_gt;
	uint32_t *chunk_lsb;
	uint32_t max_rows;
} SparkDrafterTopkBf16Workspace;

static inline SparkStatus SparkDrafterTopkBf16Alloc(SparkDrafterTopkBf16Workspace *ws, uint32_t max_rows)
{
	memset(ws, 0, sizeof(*ws));
	ws->max_rows = max_rows;
	if ( SparkGpuMalloc((void **)&ws->hist, (size_t)max_rows * SPARK_DRAFTER_TOPK_BUCKETS * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&ws->chunk_gt, (size_t)max_rows * SPARK_DRAFTER_TOPK_CHUNKS * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&ws->chunk_lsb, (size_t)max_rows * SPARK_DRAFTER_TOPK_CHUNKS * SPARK_DRAFTER_TOPK_LSB * sizeof(uint32_t)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	return SPARK_STATUS_OK;
}

static inline void SparkDrafterTopkBf16Free(SparkDrafterTopkBf16Workspace *ws)
{
	if ( ws == 0 )
		return;
	(void)SparkGpuFree(ws->hist);
	(void)SparkGpuFree(ws->chunk_gt);
	(void)SparkGpuFree(ws->chunk_lsb);
	memset(ws, 0, sizeof(*ws));
}

static inline SparkStatus SparkDrafterTopkBf16Launch(const uint16_t *logits, uint32_t rows, uint32_t vocab, uint32_t k,
	const SparkDrafterTopkBf16Workspace *ws, uint32_t *out, SparkGpuStream stream)
{
	if ( rows == 0u || rows > ws->max_rows || k == 0u || k > vocab )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( SparkGpuMemsetAsync(ws->hist, 0, (size_t)rows * SPARK_DRAFTER_TOPK_BUCKETS * sizeof(uint32_t), stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemsetAsync(ws->chunk_lsb, 0, (size_t)rows * SPARK_DRAFTER_TOPK_CHUNKS * SPARK_DRAFTER_TOPK_LSB * sizeof(uint32_t), stream) !=
			SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_topk_bf16_pass1_256, dim3(SPARK_DRAFTER_TOPK_CHUNKS, rows), SPARK_DRAFTER_TOPK_THREADS, 0u, stream,
			logits, ws->hist, (uint32_t)vocab) != SPARK_GPU_SUCCESS ||
		DraftersSkl2Launch(DRAFTERSSKL2_draft_topk_bf16_pass2_256, dim3(SPARK_DRAFTER_TOPK_CHUNKS, rows), SPARK_DRAFTER_TOPK_THREADS, 0u, stream,
			logits, ws->hist, ws->chunk_gt, ws->chunk_lsb, (uint32_t)vocab, (uint32_t)k) != SPARK_GPU_SUCCESS ||
		DraftersSkl2Launch(DRAFTERSSKL2_draft_topk_bf16_pass3_256, dim3(SPARK_DRAFTER_TOPK_CHUNKS, rows), SPARK_DRAFTER_TOPK_THREADS, 0u, stream,
			logits, ws->hist, ws->chunk_gt, ws->chunk_lsb, out, (uint32_t)vocab, (uint32_t)k) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

enum DsparkNormMode
{
	DSPARK_NORM_F32 = 0,
	DSPARK_NORM_BF16_OUT = 1,
	DSPARK_NORM_BF16_BOTH = 2,
};

template<typename T>
static inline bool DsparkAllocHost(T **ptr, size_t count)
{
	return SparkGpuMallocHost((void **)ptr, count * sizeof(T)) == SPARK_GPU_SUCCESS;
}

static inline void DsparkFreeDeviceBuffers(void *const *buffers, uint32_t count)
{
	for ( uint32_t index = 0u; index < count; index++ )
		(void)SparkGpuFree(buffers[index]);
}

static inline void DsparkFreeHostBuffers(void *const *buffers, uint32_t count)
{
	for ( uint32_t index = 0u; index < count; index++ )
		if ( buffers[index] != 0 )
			(void)SparkGpuFreeHost(buffers[index]);
}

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
	if ( bind != 0 )
		snprintf(bind->text, sizeof(bind->text), format, detail);
	SPARK_FAIL(status);
}

static inline int32_t DsparkMember(const SparkJsonDocument *document, int32_t object, const char *name)
{
	return object < 0 ? -1 : SparkJsonFindObjectMember(document, object, name);
}

static inline double DsparkYarnScale(double scale, double weight)
{
	return scale <= 1.0 || weight == 0.0 ? 1.0 : 0.1 * weight * log(scale) + 1.0;
}

static inline SparkStatus DsparkLoadManifest(const char *pack_path, SparkJsonDocument *document, uint64_t *payload_base)
{
	uint8_t header[16];
	uint32_t magic, version;
	uint64_t bytes;
	char *text;
	SparkStatus status;
	FILE *file = fopen(pack_path, "rb");
	if ( file == 0 )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( fread(header, 1u, sizeof(header), file) != sizeof(header) )
	{
		(void)fclose(file);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	memcpy(&magic, header, sizeof(magic));
	memcpy(&version, header + sizeof(magic), sizeof(version));
	memcpy(&bytes, header + sizeof(magic) + sizeof(version), sizeof(bytes));
	if ( magic != DSPARK_PACK_MAGIC || version != DSPARK_PACK_VERSION || bytes == 0u || bytes > (UINT64_C(64) << 20) )
	{
		(void)fclose(file);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	text = (char *)malloc((size_t)bytes);
	if ( text == 0 || fread(text, 1u, (size_t)bytes, file) != (size_t)bytes )
	{
		free(text);
		(void)fclose(file);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	(void)fclose(file);
	status = SparkJsonParseText(text, (size_t)bytes, document);
	free(text);
	*payload_base = (sizeof(header) + bytes + DSPARK_PACK_ALIGNMENT - 1u) / DSPARK_PACK_ALIGNMENT * DSPARK_PACK_ALIGNMENT;
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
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
	if ( status == SPARK_STATUS_OK )
		*pointer = (const uint16_t *)slice;
	return status;
}

typedef struct DsparkExpectedU64
{
	int32_t object;
	const char *name;
	uint64_t value;
} DsparkExpectedU64;

typedef struct DsparkExpectedBool
{
	int32_t object;
	const char *name;
	bool value;
} DsparkExpectedBool;

typedef struct DsparkBf16Spec
{
	const char *name;
	uint64_t elements;
	const uint16_t **pointer;
} DsparkBf16Spec;

static inline SparkStatus DsparkCheckU64Table(const SparkJsonDocument *document, const char *tag, const DsparkExpectedU64 *items, uint32_t count)
{
	for ( uint32_t index = 0u; index < count; index++ )
	{
		uint64_t value = 0u;
		const int32_t token = DsparkMember(document, items[index].object, items[index].name);
		if ( token < 0 || SparkJsonGetUInt64(document, token, &value) != SPARK_STATUS_OK || value != items[index].value )
		{
			fprintf(stderr, "%s: checkpoint_config %s is not %llu, the shape this module is built for\n", tag, items[index].name,
				(unsigned long long)items[index].value);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkCheckBoolTable(const SparkJsonDocument *document, const char *tag, const DsparkExpectedBool *items, uint32_t count)
{
	for ( uint32_t index = 0u; index < count; index++ )
	{
		bool flag = false;
		const int32_t token = DsparkMember(document, items[index].object, items[index].name);
		if ( token < 0 || SparkJsonGetBoolean(document, token, &flag) != SPARK_STATUS_OK || flag != items[index].value )
		{
			fprintf(stderr, "%s: checkpoint_config %s does not match module contract\n", tag, items[index].name);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkLoadBf16Table(SparkWeightdLazyPack *pack, const SparkJsonDocument *document, uint64_t payload_base, const char *tag,
	const DsparkBf16Spec *specs, uint32_t count)
{
	for ( uint32_t index = 0u; index < count; index++ )
	{
		const SparkStatus status = DsparkTensorBf16(pack, document, payload_base, tag, specs[index].name, specs[index].elements, specs[index].pointer);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkLoadPrefixedBf16Table(SparkWeightdLazyPack *pack, const SparkJsonDocument *document, uint64_t payload_base, const char *tag,
	const char *prefix_fmt, uint32_t layer, const DsparkBf16Spec *specs, uint32_t count)
{
	for ( uint32_t index = 0u; index < count; index++ )
	{
		char name[128];
		snprintf(name, sizeof(name), prefix_fmt, layer, specs[index].name);
		const SparkStatus status = DsparkTensorBf16(pack, document, payload_base, tag, name, specs[index].elements, specs[index].pointer);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkGemm(const uint16_t *weight, const uint16_t *input, uint16_t *output, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( LmDenseRows<LmBf16Format>(weight, LmScaleTensorNone(), input, output, (float *)0, rows, input_dimension, output_dimension, 0u,
		multiprocessors, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkGemmF32(const uint16_t *weight, const uint16_t *input, float *output, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( LmDenseRows<LmBf16Format>(weight, LmScaleTensorNone(), input, (uint16_t *)0, output, rows, input_dimension, output_dimension, 0u,
		multiprocessors, stream) != LM_LAUNCH_OK )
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
	{
		const SparkStatus device = SparkDeviceInitialize(0);
		if ( (device != SPARK_STATUS_OK && device != SPARK_STATUS_DUPLICATE) || SparkGpuMemGetInfo(&free_bytes, &total_bytes) != SPARK_GPU_SUCCESS )
			return DsparkRefuse(bind, SPARK_STATUS_IO_ERROR, "lane %s cannot read the device's free memory", lane->lane_name);
	}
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
	memset(&request, 0, sizeof(request));
	memset(&options, 0, sizeof(options));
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
	{
		snprintf(bind->text, sizeof(bind->text), "lane %s: the pack %s did not bind", lane->lane_name, lane->pack_path);
		SPARK_FAIL(status);
	}
	if ( stream_out != 0 && SparkGpuStreamCreateWithFlags(stream_out, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline void DsparkFillBindSuccess(const SparkDrafterModuleLane *lane, const SparkWeightdLazyPack *pack, uint64_t started,
	SparkDrafterModuleBind *bind, uint32_t capacity, bool show_windows)
{
	bind->bind_ns = SparkMonotonicNs() - started;
	bind->device_bytes = pack->spine_allocation_bytes;
	bind->first_hold = pack->attached.loaded_from_pack;
	if ( show_windows )
		snprintf(bind->text, sizeof(bind->text), "lane %s bound %s with %u sequence windows", lane->lane_name, lane->pack_path, capacity);
	else
		snprintf(bind->text, sizeof(bind->text), "lane %s bound %s", lane->lane_name, lane->pack_path);
}

template<typename StateT, typename CloseFn, typename InitFn, typename CapFn>
static inline SparkStatus DsparkDrafterOpen(const SparkDrafterModuleLane *lane, uint64_t min_context_bytes, const char *below_context_fmt,
	const char *bad_pack_fmt, bool show_windows, void **state_out, SparkDrafterModuleBind *bind, CloseFn close_fn, InitFn init_fn, CapFn cap_fn)
{
	StateT *state;
	uint64_t started = 0u;
	SparkStatus status;
	*state_out = 0;
	state = (StateT *)calloc(1u, sizeof(*state));
	if ( state == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = DsparkValidateLaneAndBindPack(lane, min_context_bytes, below_context_fmt, bind, &state->pack, &state->stream, &started);
	if ( status != SPARK_STATUS_OK )
	{
		(void)close_fn(state);
		SPARK_FAIL(status);
	}
	status = init_fn(state);
	if ( status != SPARK_STATUS_OK )
	{
		snprintf(bind->text, sizeof(bind->text), bad_pack_fmt, lane->lane_name, lane->pack_path);
		(void)close_fn(state);
		SPARK_FAIL(status);
	}
	DsparkFillBindSuccess(lane, state->pack, started, bind, cap_fn(state), show_windows);
	*state_out = state;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkUploadRopeTable(float *device_inverse, uint32_t half, uint32_t dim, float theta, SparkGpuStream stream)
{
	float host[64];
	if ( half > 64u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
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
	if ( half > 64u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	low = low < 0.0 ? 0.0 : low;
	high = high > dimension - 1.0 ? dimension - 1.0 : high;
	if ( low == high )
		high += 0.001;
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

static inline SparkGpuError DsparkLaunchRmsBf16(bool round_norm, const uint16_t *input, const uint16_t *weight, uint16_t *output, uint32_t rows,
	uint32_t dimension, float epsilon, SparkGpuStream stream)
{
	if ( round_norm )
		return DraftersSkl2Launch(DRAFTERSSKL2_bf16_rmsnorm_pdl_bf16x8, rows, DSPARK_THREADS, 0u, stream, input, weight, output, dimension,
			dimension, epsilon);
	return DraftersSkl2Launch(DRAFTERSSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8, rows, DSPARK_THREADS, 0u, stream, input, (const uint16_t *)0,
		weight, (uint16_t *)0, output, dimension, dimension, epsilon);
}

static inline SparkGpuError DsparkLaunchResidualRmsBf16(bool round_norm, const uint16_t *base, const uint16_t *addend, const uint16_t *weight,
	uint16_t *residual, uint16_t *output, uint32_t rows, uint32_t dimension, float epsilon, SparkGpuStream stream)
{
	const uint32_t id = round_norm ? DRAFTERSSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 : DRAFTERSSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8;
	return DraftersSkl2Launch(id, rows, DSPARK_THREADS, 0u, stream, base, addend, weight, residual, output, dimension, dimension, epsilon);
}

static inline SparkGpuError DsparkLaunchRmsF32(const float *input_f32, const uint16_t *addend, const uint16_t *weight, uint16_t *output,
	uint32_t rows, uint32_t dimension, float epsilon, SparkGpuStream stream)
{
	return DraftersSkl2Launch(DRAFTERSSKL2_draft_rms_f32_in_256, rows, DSPARK_THREADS, 0u, stream, input_f32, addend, (const uint16_t *)0, weight,
		output, (uint16_t *)0, dimension, epsilon);
}

static inline SparkGpuError DsparkLaunchResidual(const uint16_t *base, const uint16_t *addend, uint16_t *output, uint32_t blocks, uint32_t count,
	SparkGpuStream stream)
{
	return DraftersSkl2Launch(DRAFTERSSKL2_draft_residual_out_256, blocks, DSPARK_THREADS, 0u, stream, base, addend, (const uint16_t *)0, output,
		0u, count, 0.0f);
}

static inline SparkGpuError DsparkLaunchSwiglu(const uint16_t *gate, const uint16_t *up, uint16_t *output, uint32_t blocks, uint32_t count,
	SparkGpuStream stream)
{
	return DraftersSkl2Launch(DRAFTERSSKL2_draft_swiglu_sep_256, blocks, DSPARK_THREADS, 0u, stream, gate, up, (const uint16_t *)0, output,
		0u, count, 0.0f);
}

template<typename DraftT>
static inline SparkGpuError DsparkLaunchEmbedBf16(const uint16_t *embed, const DraftT *draft, uint16_t *hidden, uint32_t rows, uint32_t hidden_dim,
	SparkGpuStream stream)
{
	return DraftersSkl2Launch(DRAFTERSSKL2_draft_embed_bf16_256, rows, DSPARK_THREADS, 0u, stream, embed,
		DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, anchor)), DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, mask)), hidden, hidden_dim);
}

template<typename DraftT>
static inline SparkGpuError DsparkLaunchEmbedF32(const uint16_t *embed, const DraftT *draft, float *hidden, uint32_t rows, uint32_t hidden_dim,
	SparkGpuStream stream)
{
	return DraftersSkl2Launch(DRAFTERSSKL2_draft_embed_f32_256, rows, DSPARK_THREADS, 0u, stream, embed,
		DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, anchor)), DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, mask)), hidden, hidden_dim);
}

template<typename DraftT>
static inline SparkGpuError DsparkLaunchHeadNormRopeRing(uint32_t head_threads, uint32_t head_dim, uint32_t window, uint32_t columns,
	DsparkNormMode norm_mode, const uint16_t *input, const uint16_t *weight, const float *inverse, float rope_gain, const uint32_t *positions,
	uint32_t rows, uint32_t heads, float epsilon, uint16_t *output, uint16_t *cache_keys, const DraftT *draft, uint64_t layer_offset,
	uint32_t use_ring, SparkGpuStream stream)
{
	const uint32_t id = head_threads == 64u ? DRAFTERSSKL2_draft_head_norm_rope_ring_64 : DRAFTERSSKL2_draft_head_norm_rope_ring_128;
	const uint64_t *cache_ptr = draft != 0 ? DsparkFieldPtr<uint64_t>(draft, offsetof(DraftT, cache)) : (const uint64_t *)0;
	const uint32_t *block_at_ptr = draft != 0 ? DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, block_at)) : (const uint32_t *)0;
	return DraftersSkl2Launch(id, rows * heads, head_threads, 0u, stream, input, weight, inverse, positions, output, cache_keys, cache_ptr,
		block_at_ptr, layer_offset, heads, head_dim, window, columns, (uint32_t)norm_mode, use_ring, rope_gain, epsilon);
}

template<typename DraftT>
static inline SparkGpuError DsparkLaunchStoreValuesRing(uint32_t kv_width, uint32_t head_dim, uint32_t window, uint32_t columns,
	const uint16_t *values, const uint32_t *positions, const DraftT *draft, uint64_t layer_offset, uint16_t *cache, uint32_t rows,
	SparkGpuStream stream)
{
	const uint64_t *cache_ptr = draft != 0 ? DsparkFieldPtr<uint64_t>(draft, offsetof(DraftT, cache)) : (const uint64_t *)0;
	const uint32_t *block_at_ptr = draft != 0 ? DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, block_at)) : (const uint32_t *)0;
	return DraftersSkl2Launch(DRAFTERSSKL2_draft_store_values_ring_256, rows, DSPARK_THREADS, 0u, stream, values, positions, cache_ptr, block_at_ptr,
		cache, layer_offset, kv_width, head_dim, window, columns);
}

template<uint32_t HEADS, uint32_t KV_HEADS, uint32_t BLOCK, uint32_t COLUMNS, uint32_t HEAD_DIM, uint32_t SPLITS, bool CAUSAL, bool PAGED,
	bool GROUP_PARTIALS, typename DraftT>
static inline SparkGpuError DsparkLaunchAttentionMerge(const uint16_t *q, const uint16_t *block_k, const uint16_t *block_v, uint64_t keys_offset,
	uint64_t values_offset, const DraftT *draft, float scale, const float *partials, uint16_t *output, SparkGpuStream stream)
{
	const uint32_t id = PAGED ? DRAFTERSSKL2_draft_attn_merge_paged_128
		: (HEAD_DIM == 64u ? DRAFTERSSKL2_draft_attn_merge_ring_64 : DRAFTERSSKL2_draft_attn_merge_ring_128);
	const uint64_t *cache_ptr = (const uint64_t *)0;
	const uint32_t *block_at_ptr = (const uint32_t *)0;
	if constexpr ( !PAGED )
	{
		cache_ptr = DsparkFieldPtr<uint64_t>(draft, offsetof(DraftT, cache));
		block_at_ptr = DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, block_at));
	}
	return DraftersSkl2Launch(id, BLOCK * HEADS, HEAD_DIM, 0u, stream, q, block_k, block_v, cache_ptr, block_at_ptr,
		DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, splits)), partials, output, keys_offset, values_offset, (uint32_t)HEADS,
		(uint32_t)KV_HEADS, (uint32_t)BLOCK, (uint32_t)COLUMNS, (uint32_t)SPLITS, CAUSAL ? 1u : 0u, GROUP_PARTIALS ? 1u : 0u, scale);
}

template<uint32_t WINDOW>
struct DsparkRingSequence
{
	uint64_t id;
	uint64_t control_generation;
	uint64_t request_id;
	uint64_t last_used;
	uint32_t live;
	uint32_t retired;
	int64_t positions[WINDOW];
	uint32_t tokens[WINDOW];
	uint16_t *cache;
};

template<uint32_t WINDOW, uint32_t MAX_SEQ>
struct DsparkRingPool
{
	using Seq = DsparkRingSequence<WINDOW>;
	Seq *sequences;
	uint32_t capacity;
	uint64_t clock;
	uint64_t gaps;
	uint64_t donor_fills;

	bool Init(uint64_t context_bytes, uint64_t seq_elements, uint16_t **caches_out)
	{
		uint64_t cap = context_bytes / (seq_elements * sizeof(uint16_t));
		cap = cap < 1u ? 1u : cap > MAX_SEQ ? MAX_SEQ : cap;
		capacity = (uint32_t)cap;
		sequences = (Seq *)calloc(cap, sizeof(Seq));
		if ( sequences == 0 || !DSPARK_DEVICE(*caches_out, cap * seq_elements) )
			return false;
		for ( uint32_t index = 0u; index < capacity; index++ )
			sequences[index].cache = *caches_out + (uint64_t)index * seq_elements;
		return true;
	}

	static uint64_t CheckedFrom(const Seq *sequence, uint64_t first, uint64_t position)
	{
		uint64_t checked = first;
		for ( uint64_t at = first; at < position; at++ )
			if ( Held(sequence, at) == 0u )
				checked = at + 1u;
		return checked;
	}

	template<uint32_t LAYERS, uint32_t KV_HEADS, uint32_t COLUMNS, uint32_t HEAD_DIM>
	static SparkStatus CopyKvRange(Seq *dst, const Seq *src, uint32_t slot, uint32_t count, SparkGpuStream stream)
	{
		constexpr uint64_t LAYER_KV = (uint64_t)KV_HEADS * COLUMNS * HEAD_DIM;
		const size_t bytes = (size_t)count * HEAD_DIM * sizeof(uint16_t);
		for ( uint32_t layer = 0u; layer < LAYERS; layer++ )
		{
			const uint64_t k_off = (uint64_t)(2u * layer) * LAYER_KV;
			const uint64_t v_off = k_off + LAYER_KV;
			for ( uint32_t head = 0u; head < KV_HEADS; head++ )
			{
				const uint64_t at = ((uint64_t)head * COLUMNS + slot) * HEAD_DIM;
				if ( SparkGpuMemcpyAsync(dst->cache + k_off + at, src->cache + k_off + at, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) !=
						SPARK_GPU_SUCCESS ||
					SparkGpuMemcpyAsync(dst->cache + v_off + at, src->cache + v_off + at, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) !=
						SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
		}
		return SPARK_STATUS_OK;
	}

	template<uint32_t LAYERS, uint64_t LAYER_KV>
	SparkStatus CacheReadback(uint64_t sequence_id, uint32_t layer, uint16_t *keys, uint16_t *values, int64_t *positions) const
	{
		const Seq *sequence = Live(sequence_id);
		SparkStatus status;
		if ( sequence == 0 || layer >= LAYERS || keys == 0 || values == 0 || positions == 0 )
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		memcpy(positions, sequence->positions, sizeof(sequence->positions));
		status = DsparkReadback(keys, sequence->cache + (uint64_t)(2u * layer) * LAYER_KV, LAYER_KV * sizeof(uint16_t));
		if ( status == SPARK_STATUS_OK )
			status = DsparkReadback(values, sequence->cache + (uint64_t)(2u * layer + 1u) * LAYER_KV, LAYER_KV * sizeof(uint16_t));
		return status;
	}

	static void Reset(Seq *sequence)
	{
		for ( uint32_t slot = 0u; slot < WINDOW; slot++ )
		{
			sequence->positions[slot] = -1;
			sequence->tokens[slot] = 0u;
		}
		sequence->retired = 0u;
	}

	Seq *Live(uint64_t id) const
	{
		for ( uint32_t index = 0u; index < capacity; index++ )
			if ( sequences[index].live != 0u && sequences[index].retired == 0u && sequences[index].id == id )
				return &sequences[index];
		return 0;
	}

	Seq *Claim() const
	{
		Seq *oldest = 0;
		for ( uint32_t index = 0u; index < capacity; index++ )
		{
			Seq *sequence = &sequences[index];
			if ( sequence->live == 0u )
				return sequence;
			if ( oldest == 0 || sequence->last_used < oldest->last_used )
				oldest = sequence;
		}
		return oldest;
	}

	static uint32_t Held(const Seq *sequence, uint64_t position)
	{
		return sequence->positions[position % WINDOW] == (int64_t)position ? 1u : 0u;
	}

	static uint32_t Usable(const Seq *sequence, const Seq *donor, const SparkDraftServerRequest *request, uint64_t position)
	{
		return Held(sequence, position) == 0u && Held(donor, position) != 0u && position < request->committed_token_count &&
			donor->tokens[position % WINDOW] == request->committed_token_ids[position] ? 1u : 0u;
	}

	template<typename CopySlotsFn>
	SparkStatus FillFromDonors(Seq *sequence, const SparkDraftServerRequest *request, uint64_t first, CopySlotsFn copy_slots)
	{
		uint8_t tried[MAX_SEQ];
		memset(tried, 0, sizeof(tried));
		for ( ;; )
		{
			Seq *donor = 0;
			uint32_t chosen = 0u, missing = 0u;
			uint64_t position = first;
			for ( uint64_t at = first; at < request->position; at++ )
				missing += Held(sequence, at) == 0u ? 1u : 0u;
			if ( missing == 0u )
				return SPARK_STATUS_OK;
			for ( uint32_t index = 0u; index < capacity; index++ )
			{
				Seq *other = &sequences[index];
				if ( other->live != 0u && other != sequence && tried[index] == 0u && (donor == 0 || other->last_used > donor->last_used) )
				{
					donor = other;
					chosen = index;
				}
			}
			if ( donor == 0 )
				return SPARK_STATUS_OK;
			tried[chosen] = 1u;
			while ( position < request->position )
			{
				uint64_t stop = position;
				if ( Usable(sequence, donor, request, position) == 0u )
				{
					position++;
					continue;
				}
				while ( stop < request->position && Usable(sequence, donor, request, stop) != 0u && (stop == position || stop % WINDOW != 0u) )
					stop++;
				if ( copy_slots(sequence, donor, (uint32_t)(position % WINDOW), (uint32_t)(stop - position)) != SPARK_STATUS_OK )
					SPARK_FAIL(SPARK_STATUS_IO_ERROR);
				for ( uint64_t at = position; at < stop; at++ )
				{
					sequence->positions[at % WINDOW] = (int64_t)at;
					sequence->tokens[at % WINDOW] = donor->tokens[at % WINDOW];
					donor_fills++;
				}
				position = stop;
			}
		}
	}

	template<uint32_t BLOCK, uint32_t SLIDING, bool PER_ROW_MASK, typename DraftT>
	static void Span(Seq *sequence, uint64_t checked, uint64_t position, DraftT *draft)
	{
		const uint64_t count = position - checked;
		const uint32_t first = count != 0u ? (uint32_t)(checked % WINDOW) : 0u, end = first + (uint32_t)count;
		uint32_t newer = 0u;
		memset(draft->valid, 0, sizeof(draft->valid));
		draft->masked = 0u;
		if constexpr ( !PER_ROW_MASK )
		{
			if ( count == WINDOW )
			{
				draft->start = 0u;
				draft->block_at = WINDOW;
				return;
			}
		}
		for ( uint32_t slot = end; slot < WINDOW && slot < end + BLOCK; slot++ )
			newer |= count != 0u && sequence->positions[slot] > (int64_t)(position - 1u) ? 1u : 0u;
		if ( (!PER_ROW_MASK || position <= SLIDING - BLOCK) && end <= WINDOW && newer == 0u )
		{
			for ( uint32_t slot = end; slot < WINDOW && slot < end + BLOCK; slot++ )
				sequence->positions[slot] = -1;
			draft->start = first;
			draft->block_at = end;
			return;
		}
		for ( uint64_t at = checked; at < position; at++ )
		{
			if constexpr ( PER_ROW_MASK )
			{
				const uint64_t gap = position - at;
				const uint32_t max_row = gap <= SLIDING - BLOCK ? BLOCK - 1u : (uint32_t)((SLIDING - 1u) - gap);
				draft->valid[at % WINDOW] = (uint8_t)((1u << (max_row + 1u)) - 1u);
			}
			else
				draft->valid[at % WINDOW] = 1u;
		}
		draft->masked = 1u;
		draft->start = 0u;
		draft->block_at = WINDOW;
	}

	template<uint32_t TAPS, uint32_t HIDDEN, uint32_t INGEST_ROWS, typename IngestRowsFn>
	SparkStatus IngestFrame(const SparkTapStreamReaderFrame *frame, uint16_t *host_taps, uint32_t *host_positions, uint16_t *taps,
		uint32_t *positions, SparkGpuStream stream, uint64_t *frames_counter, uint64_t *rows_counter, IngestRowsFn ingest_rows)
	{
		constexpr uint32_t TAP_WIDTH = TAPS * HIDDEN;
		const uint32_t rows = frame->header.row_count;
		const uint64_t hidden = frame->hello != 0 ? frame->hello->hidden : 0u;
		const uint32_t skip = rows > WINDOW ? rows - WINDOW : 0u;
		const uint64_t first = frame->header.first_position + skip;
		Seq *sequence;
		SparkStatus status = SPARK_STATUS_OK;
		if ( rows == 0u )
			return SPARK_STATUS_OK;
		if ( frame->required_count != TAPS || hidden != HIDDEN || frame->rows == 0 )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		for ( uint32_t tap = 0u; tap < TAPS; tap++ )
			if ( ((uint64_t)frame->required_index[tap] + 1u) * HIDDEN > frame->row_elements )
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		if ( frame->header.first_position + rows > UINT32_MAX )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		sequence = Live(frame->header.sequence_id);
		if ( sequence != 0 && frame->header.first_position != 0u &&
			(sequence->control_generation != frame->header.control_generation || sequence->request_id != frame->header.request_id) )
		{
			sequence->retired = 1u;
			sequence->last_used = ++clock;
			sequence = 0;
		}
		if ( sequence == 0 )
		{
			sequence = Claim();
			Reset(sequence);
			sequence->live = 1u;
			sequence->id = frame->header.sequence_id;
		}
		else if ( frame->header.first_position == 0u )
			Reset(sequence);
		sequence->control_generation = frame->header.control_generation;
		sequence->request_id = frame->header.request_id;
		sequence->last_used = ++clock;
		for ( uint32_t row = skip; row < rows; row++ )
			sequence->positions[(frame->header.first_position + row) % WINDOW] = -1;
		for ( uint32_t done = skip; done < rows && status == SPARK_STATUS_OK; done += INGEST_ROWS )
		{
			const uint32_t part = rows - done < INGEST_ROWS ? rows - done : INGEST_ROWS;
			for ( uint32_t row = 0u; row < part; row++ )
			{
				const uint16_t *source = frame->rows + (uint64_t)(done + row) * frame->row_elements;
				for ( uint32_t tap = 0u; tap < TAPS; tap++ )
					memcpy(host_taps + (uint64_t)row * TAP_WIDTH + (uint64_t)tap * HIDDEN,
						source + (uint64_t)frame->required_index[tap] * HIDDEN, HIDDEN * sizeof(uint16_t));
				host_positions[row] = (uint32_t)(frame->header.first_position + done + row);
			}
			if ( SparkGpuMemcpyAsync(taps, host_taps, (size_t)part * TAP_WIDTH * sizeof(uint16_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) !=
					SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync(positions, host_positions, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) !=
					SPARK_GPU_SUCCESS )
			{
				(void)SparkGpuStreamSynchronize(stream);
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
			status = ingest_rows(sequence, part);
		}
		if ( status == SPARK_STATUS_OK )
		{
			for ( uint32_t slot = 0u; slot < WINDOW; slot++ )
				if ( sequence->positions[slot] >= (int64_t)first )
					sequence->positions[slot] = -1;
			for ( uint32_t row = skip; row < rows; row++ )
			{
				const uint64_t position = frame->header.first_position + row;
				sequence->positions[position % WINDOW] = (int64_t)position;
				sequence->tokens[position % WINDOW] = frame->tokens != 0 ? frame->tokens[row] : 0u;
			}
		}
		(*frames_counter)++;
		(*rows_counter) += rows;
		return status;
	}

	template<typename CopySlotsFn>
	SparkStatus PrepareProposeContext(const SparkDraftServerRequest *request, uint64_t first, SparkGpuStream stream, Seq **seq_out,
		uint64_t *checked_out, CopySlotsFn copy_slots)
	{
		Seq *sequence = Live(request->sequence_id);
		uint64_t checked = first;
		SparkStatus status;
		if ( sequence == 0 || (request->position != 0u && Held(sequence, request->position - 1u) == 0u) )
			return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
		status = FillFromDonors(sequence, request, first, copy_slots);
		if ( status != SPARK_STATUS_OK )
			return DsparkSettle(stream, status);
		for ( uint64_t position = first; position < request->position; position++ )
			if ( Held(sequence, position) == 0u )
				checked = position + 1u;
		if ( checked != first )
			gaps++;
		if ( request->committed_token_count < request->position )
			return DsparkSettle(stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
		for ( uint64_t position = checked; position < request->position; position++ )
			if ( sequence->tokens[position % WINDOW] != request->committed_token_ids[position] )
				return DsparkSettle(stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
		*seq_out = sequence;
		*checked_out = checked;
		return SPARK_STATUS_OK;
	}
};

struct DsparkPagedSequence
{
	uint64_t id;
	uint64_t control_generation;
	uint64_t request_id;
	uint64_t held_end;
	uint64_t verified;
	uint64_t last_used;
	uint32_t retired;
	uint32_t page_count;
	uint16_t **pages;
	uint8_t *held;
	uint32_t *tokens;
};

template<uint32_t PAGE_POSITIONS, uint32_t PAGES_MAX, uint64_t PAGE_BYTES, uint32_t SEQUENCES_MAX, uint32_t RUNS_MAX>
struct DsparkPagedPool
{
	static_assert(SEQUENCES_MAX <= 64u, "one bit per sequence marks the donors tried");
	uint64_t context_bytes;
	uint64_t pages_used;
	uint64_t clock;
	DsparkPagedSequence sequences[SEQUENCES_MAX];

	void Free(DsparkPagedSequence *sequence)
	{
		for ( uint32_t page = 0u; page < sequence->page_count; page++ )
			if ( sequence->pages[page] != 0 )
			{
				(void)SparkGpuFree(sequence->pages[page]);
				pages_used--;
			}
		free(sequence->pages);
		free(sequence->held);
		free(sequence->tokens);
		memset(sequence, 0, sizeof(*sequence));
	}

	void FreeAll()
	{
		for ( uint32_t index = 0u; index < SEQUENCES_MAX; index++ )
			if ( sequences[index].pages != 0 )
				Free(&sequences[index]);
	}

	DsparkPagedSequence *Find(uint64_t id, uint32_t create)
	{
		DsparkPagedSequence *empty = 0, *oldest = 0;
		for ( uint32_t index = 0u; index < SEQUENCES_MAX; index++ )
		{
			DsparkPagedSequence *sequence = &sequences[index];
			if ( sequence->pages != 0 && sequence->retired == 0u && sequence->id == id )
			{
				sequence->last_used = ++clock;
				return sequence;
			}
			if ( sequence->pages == 0 && empty == 0 )
				empty = sequence;
			if ( sequence->pages != 0 && (oldest == 0 || sequence->last_used < oldest->last_used) )
				oldest = sequence;
		}
		if ( create == 0u )
			return 0;
		if ( empty == 0 )
		{
			Free(oldest);
			empty = oldest;
		}
		empty->pages = (uint16_t **)calloc(PAGES_MAX, sizeof(uint16_t *));
		if ( empty->pages == 0 )
			return 0;
		empty->id = id;
		empty->last_used = ++clock;
		return empty;
	}

	DsparkPagedSequence *OldestBut(const DsparkPagedSequence *keep, const DsparkPagedSequence *donor)
	{
		DsparkPagedSequence *oldest = 0;
		for ( uint32_t index = 0u; index < SEQUENCES_MAX; index++ )
		{
			DsparkPagedSequence *sequence = &sequences[index];
			if ( sequence->pages != 0 && sequence != keep && sequence != donor && (oldest == 0 || sequence->last_used < oldest->last_used) )
				oldest = sequence;
		}
		return oldest;
	}

	SparkStatus EnsurePages(DsparkPagedSequence *sequence, uint64_t end, const DsparkPagedSequence *donor)
	{
		const uint64_t needed = (end + PAGE_POSITIONS - 1u) / PAGE_POSITIONS;
		const uint64_t had = (uint64_t)sequence->page_count * PAGE_POSITIONS;
		uint8_t *held;
		uint32_t *tokens;
		if ( needed > PAGES_MAX )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if ( needed <= sequence->page_count )
			return SPARK_STATUS_OK;
		held = (uint8_t *)realloc(sequence->held, (size_t)(needed * PAGE_POSITIONS));
		if ( held == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		sequence->held = held;
		memset(held + had, 0, (size_t)(needed * PAGE_POSITIONS - had));
		tokens = (uint32_t *)realloc(sequence->tokens, (size_t)(needed * PAGE_POSITIONS) * sizeof(uint32_t));
		if ( tokens == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		sequence->tokens = tokens;
		memset(tokens + had, 0, (size_t)(needed * PAGE_POSITIONS - had) * sizeof(uint32_t));
		for ( uint64_t page = sequence->page_count; page < needed; page++ )
		{
			while ( (pages_used + 1u) * PAGE_BYTES > context_bytes )
			{
				DsparkPagedSequence *oldest = OldestBut(sequence, donor);
				if ( oldest == 0 )
					SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
				Free(oldest);
			}
			if ( SparkGpuMalloc((void **)&sequence->pages[page], (size_t)PAGE_BYTES) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			pages_used++;
			sequence->page_count = (uint32_t)page + 1u;
		}
		return SPARK_STATUS_OK;
	}

	static void Forget(DsparkPagedSequence *sequence, uint64_t first)
	{
		const uint64_t capacity = (uint64_t)sequence->page_count * PAGE_POSITIONS;
		if ( first < capacity )
			memset(sequence->held + first, 0, (size_t)(capacity - first));
		if ( sequence->held_end > first )
			sequence->held_end = first;
		if ( sequence->verified > first )
			sequence->verified = first;
	}

	static uint32_t Covers(const DsparkPagedSequence *sequence, uint64_t position)
	{
		if ( position == 0u )
			return 1u;
		return sequence != 0 && position - 1u < (uint64_t)sequence->page_count * PAGE_POSITIONS && sequence->held[position - 1u] != 0u ? 1u : 0u;
	}

	static uint32_t Complete(const DsparkPagedSequence *sequence, uint64_t position)
	{
		return position <= (uint64_t)sequence->page_count * PAGE_POSITIONS && memchr(sequence->held, 0, (size_t)position) == 0 ? 1u : 0u;
	}

	static uint32_t TokensMatch(DsparkPagedSequence *sequence, const SparkDraftServerRequest *request)
	{
		const uint64_t capacity = (uint64_t)sequence->page_count * PAGE_POSITIONS;
		const uint64_t end = request->position < capacity ? request->position : capacity;
		uint32_t complete = end == request->position ? 1u : 0u;
		if ( (uint64_t)request->committed_token_count < request->position )
			return 0u;
		for ( uint64_t at = sequence->verified; at < end; at++ )
		{
			if ( sequence->held[at] == 0u )
				complete = 0u;
			else if ( sequence->tokens[at] != request->committed_token_ids[at] )
				return 0u;
		}
		if ( complete != 0u && end > sequence->verified )
			sequence->verified = end;
		return 1u;
	}

	template<typename DraftT>
	static SparkStatus BuildRuns(const DsparkPagedSequence *sequence, uint64_t position, DraftT *draft, uint32_t *held_out)
	{
		const uint64_t capacity = sequence != 0 ? (uint64_t)sequence->page_count * PAGE_POSITIONS : 0u;
		const uint64_t limit = position < capacity ? position : capacity;
		uint64_t at = 0u, held = 0u;
		draft->runs = 0u;
		while ( at < limit )
		{
			const uint8_t *start = (const uint8_t *)memchr(sequence->held + at, 1, (size_t)(limit - at));
			const uint8_t *stop;
			uint64_t begin, finish;
			if ( start == 0 )
				break;
			begin = (uint64_t)(start - sequence->held);
			stop = (const uint8_t *)memchr(start, 0, (size_t)(limit - begin));
			finish = stop != 0 ? (uint64_t)(stop - sequence->held) : limit;
			if ( draft->runs == RUNS_MAX )
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			draft->run_first[draft->runs] = (uint32_t)held;
			draft->run_position[draft->runs] = (uint32_t)begin;
			draft->runs++;
			held += finish - begin;
			at = finish;
		}
		*held_out = (uint32_t)held;
		return SPARK_STATUS_OK;
	}

	template<typename CopyRowsFn>
	SparkStatus CopyPrefix(DsparkPagedSequence *sequence, const DsparkPagedSequence *donor, const SparkDraftServerRequest *request,
		CopyRowsFn copy_rows)
	{
		const uint64_t donor_capacity = (uint64_t)donor->page_count * PAGE_POSITIONS;
		const uint64_t shared = request->position < donor_capacity ? request->position : donor_capacity;
		uint64_t prefix = 0u, at = 0u;
		SparkStatus status;
		while ( prefix < shared && donor->tokens[prefix] == request->committed_token_ids[prefix] )
			prefix++;
		if ( prefix == 0u )
			return SPARK_STATUS_OK;
		status = EnsurePages(sequence, prefix, donor);
		while ( status == SPARK_STATUS_OK && at < prefix )
		{
			uint64_t stop;
			if ( donor->held[at] == 0u || sequence->held[at] != 0u )
			{
				at++;
				continue;
			}
			stop = at + 1u;
			while ( stop < prefix && donor->held[stop] != 0u && sequence->held[stop] == 0u )
				stop++;
			status = copy_rows(sequence, donor, at, stop);
			if ( status == SPARK_STATUS_OK )
			{
				memset(sequence->held + at, 1, (size_t)(stop - at));
				memcpy(sequence->tokens + at, donor->tokens + at, (size_t)(stop - at) * sizeof(uint32_t));
			}
			at = stop;
		}
		return status;
	}

	template<typename CopyRowsFn>
	SparkStatus FillFromDonors(DsparkPagedSequence *sequence, const SparkDraftServerRequest *request, CopyRowsFn copy_rows)
	{
		uint64_t tried = 0u;
		SparkStatus status = SPARK_STATUS_OK;
		while ( status == SPARK_STATUS_OK && Complete(sequence, request->position) == 0u )
		{
			DsparkPagedSequence *donor = 0;
			uint32_t chosen = SEQUENCES_MAX;
			for ( uint32_t index = 0u; index < SEQUENCES_MAX; index++ )
			{
				DsparkPagedSequence *other = &sequences[index];
				if ( other->pages != 0 && other != sequence && ((tried >> index) & 1u) == 0u && (donor == 0 || other->last_used > donor->last_used) )
				{
					donor = other;
					chosen = index;
				}
			}
			if ( donor == 0 )
				break;
			tried |= UINT64_C(1) << chosen;
			status = CopyPrefix(sequence, donor, request, copy_rows);
		}
		return status;
	}

	template<uint32_t TAPS, uint32_t HIDDEN, uint32_t INGEST_ROWS, typename BeforeChunksFn, typename WriteChunkFn>
	SparkStatus IngestFrame(const SparkTapStreamReaderFrame *frame, uint16_t *host_taps, uint32_t *host_positions, uint16_t *taps,
		uint32_t *positions, SparkGpuStream stream, uint64_t *frames_counter, uint64_t *rows_counter, BeforeChunksFn before_chunks,
		WriteChunkFn write_chunk)
	{
		constexpr uint32_t TAP_WIDTH = TAPS * HIDDEN;
		const uint32_t rows = frame->header.row_count;
		const uint64_t first = frame->header.first_position, end = first + rows;
		const uint64_t hidden = frame->hello != 0 ? frame->hello->hidden : 0u;
		DsparkPagedSequence *sequence;
		SparkStatus status;
		if ( rows == 0u )
			return SPARK_STATUS_OK;
		if ( frame->required_count != TAPS || hidden != HIDDEN || frame->rows == 0 )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		for ( uint32_t tap = 0u; tap < TAPS; tap++ )
			if ( ((uint64_t)frame->required_index[tap] + 1u) * HIDDEN > frame->row_elements )
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		if ( end > (uint64_t)PAGES_MAX * PAGE_POSITIONS )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		sequence = Find(frame->header.sequence_id, 0u);
		if ( sequence != 0 && first != 0u &&
			(sequence->control_generation != frame->header.control_generation || sequence->request_id != frame->header.request_id) )
		{
			sequence->retired = 1u;
			sequence = 0;
		}
		if ( sequence == 0 )
		{
			sequence = Find(frame->header.sequence_id, 1u);
			if ( sequence == 0 )
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			sequence->control_generation = frame->header.control_generation;
			sequence->request_id = frame->header.request_id;
		}
		status = EnsurePages(sequence, end, 0);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( first == 0u )
		{
			Forget(sequence, 0u);
			sequence->control_generation = frame->header.control_generation;
			sequence->request_id = frame->header.request_id;
		}
		Forget(sequence, first);
		status = before_chunks(sequence);
		for ( uint32_t done = 0u; done < rows && status == SPARK_STATUS_OK; done += INGEST_ROWS )
		{
			const uint32_t part = rows - done < INGEST_ROWS ? rows - done : INGEST_ROWS;
			for ( uint32_t row = 0u; row < part; row++ )
			{
				const uint16_t *source = frame->rows + (uint64_t)(done + row) * frame->row_elements;
				for ( uint32_t tap = 0u; tap < TAPS; tap++ )
					memcpy(host_taps + (uint64_t)row * TAP_WIDTH + (uint64_t)tap * HIDDEN,
						source + (uint64_t)frame->required_index[tap] * HIDDEN, HIDDEN * sizeof(uint16_t));
				host_positions[row] = (uint32_t)(first + done + row);
			}
			if ( SparkGpuMemcpyAsync(taps, host_taps, (size_t)part * TAP_WIDTH * sizeof(uint16_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) !=
					SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync(positions, host_positions, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) !=
					SPARK_GPU_SUCCESS )
			{
				(void)SparkGpuStreamSynchronize(stream);
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
			status = write_chunk(sequence, first + done, part);
		}
		if ( status == SPARK_STATUS_OK )
		{
			memset(sequence->held + first, 1, rows);
			if ( frame->tokens != 0 )
				memcpy(sequence->tokens + first, frame->tokens, (size_t)rows * sizeof(uint32_t));
			sequence->held_end = end;
		}
		(*frames_counter)++;
		(*rows_counter) += rows;
		return status;
	}
};

template<uint32_t BLOCK, uint32_t BRANCHES, uint32_t BRANCH_LEN>
struct DsparkMarkovPicks
{
	uint32_t tokens[BLOCK];
	float scores[BLOCK];
	uint32_t alt_tokens[BLOCK];
	float alt_scores[BLOCK];
	uint32_t branch_fork[BRANCHES];
	uint32_t branch_len[BRANCHES];
	uint32_t branch_tokens[BRANCHES][BRANCH_LEN];
	float branch_scores[BRANCHES][BRANCH_LEN];
};

template<uint32_t BLOCK, uint32_t HIDDEN, uint32_t VOCAB, uint32_t DRAFT_VOCAB, uint32_t MARKOV, uint32_t CANDIDATES, uint32_t SAMPLED,
	uint32_t BRANCHES, bool HAS_D2T, typename DraftT, typename PicksT>
static inline SparkStatus DsparkLaunchMarkovHeads(const uint16_t *head, const uint16_t *y, uint16_t *logits, SparkDrafterTopkBf16Workspace *topk_ws,
	uint32_t *candidates, float *markov_row, const uint16_t *markov_previous, const uint16_t *markov_next, const int64_t *d2t,
	const uint16_t *confidence_weight, const uint16_t *confidence_bias, const DraftT *draft, PicksT *picks, PicksT *host_picks,
	uint32_t branch_steps, uint32_t tree_enabled, uint32_t multiprocessors, SparkGpuStream stream)
{
	static constexpr uint32_t kBranchLen = (uint32_t)(sizeof(picks->branch_tokens[0]) / sizeof(picks->branch_tokens[0][0]));
	const uint64_t *seed_ptr = DsparkFieldPtr<uint64_t>(draft, offsetof(DraftT, seed));
	const uint32_t *anchor_ptr = DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, anchor));
	const uint32_t *pos_ptr = DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, position));
	const uint32_t *topk_ptr = DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, top_k));
	const float *invt_ptr = DsparkFieldPtr<float>(draft, offsetof(DraftT, inverse_temperature));
	const float *nuc_ptr = DsparkFieldPtr<float>(draft, offsetof(DraftT, nucleus));
	const uint32_t *drafts_ptr = DsparkFieldPtr<uint32_t>(draft, offsetof(DraftT, drafts));
	const float *scale_ptr = DsparkFieldPtr<float>(draft, offsetof(DraftT, scale));
	uint32_t *toks = DsparkFieldMutPtr<uint32_t>(picks, offsetof(PicksT, tokens));
	float *scores = DsparkFieldMutPtr<float>(picks, offsetof(PicksT, scores));
	uint32_t *alt_toks = DsparkFieldMutPtr<uint32_t>(picks, offsetof(PicksT, alt_tokens));
	float *alt_scores = DsparkFieldMutPtr<float>(picks, offsetof(PicksT, alt_scores));
	uint32_t *bfork = DsparkFieldMutPtr<uint32_t>(picks, offsetof(PicksT, branch_fork));
	uint32_t *blen = DsparkFieldMutPtr<uint32_t>(picks, offsetof(PicksT, branch_len));
	uint32_t *btoks = DsparkFieldMutPtr<uint32_t>(picks, offsetof(PicksT, branch_tokens));
	float *bscores = DsparkFieldMutPtr<float>(picks, offsetof(PicksT, branch_scores));
	const int64_t *d2t_ptr = HAS_D2T ? d2t : (const int64_t *)0;
	SparkStatus status = DsparkGemm(head, y, logits, BLOCK, HIDDEN, DRAFT_VOCAB, multiprocessors, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkDrafterTopkBf16Launch(logits, BLOCK, DRAFT_VOCAB, CANDIDATES, topk_ws, candidates, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t step = 0u; step < BLOCK; step++ )
	{
		if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_markov_row_256, CANDIDATES / DSPARK_WARPS, DSPARK_THREADS, 0u, stream, anchor_ptr, toks,
				(const uint32_t *)0, candidates, logits, markov_previous, markov_next, markov_row, step, (uint32_t)DRAFT_VOCAB, (uint32_t)MARKOV,
				(uint32_t)CANDIDATES, 0u) != SPARK_GPU_SUCCESS ||
			DraftersSkl2Launch(DRAFTERSSKL2_draft_markov_pick_1024, 1u, DSPARK_PICK_THREADS, 0u, stream, seed_ptr, anchor_ptr, pos_ptr, topk_ptr,
				invt_ptr, nuc_ptr, markov_row, candidates, d2t_ptr, y, markov_previous, confidence_weight, confidence_bias, toks, scores, alt_toks,
				alt_scores, step, (uint32_t)HIDDEN, (uint32_t)VOCAB, (uint32_t)MARKOV, (uint32_t)CANDIDATES) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( tree_enabled != 0u )
	{
		if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_branch_select_32, 1u, DSPARK_WARP, 0u, stream, drafts_ptr, toks, alt_toks, alt_scores, bfork, blen,
				btoks, bscores, (uint32_t)BLOCK, (uint32_t)BRANCHES, kBranchLen, (float)SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		for ( uint32_t offset = 1u; offset < branch_steps; offset++ )
		{
			if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_branch_row_256, dim3(CANDIDATES / DSPARK_WARPS, BRANCHES), DSPARK_THREADS, 0u, stream,
					drafts_ptr, bfork, btoks, candidates, logits, markov_previous, markov_next, markov_row, offset, (uint32_t)DRAFT_VOCAB,
					(uint32_t)MARKOV, (uint32_t)CANDIDATES, kBranchLen) != SPARK_GPU_SUCCESS ||
				DraftersSkl2Launch(DRAFTERSSKL2_draft_branch_pick_1024, BRANCHES, DSPARK_PICK_THREADS, 0u, stream, drafts_ptr, scale_ptr, markov_row,
					candidates, d2t_ptr, bfork, blen, btoks, bscores, offset, (uint32_t)VOCAB, (uint32_t)CANDIDATES, kBranchLen) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	if ( SparkGpuMemcpyAsync(host_picks, picks, sizeof(PicksT), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

template<uint32_t BLOCK, uint32_t BRANCHES, typename PicksT>
static inline uint32_t DsparkPackMarkovTree(uint32_t anchor_token_id, uint32_t source, const PicksT *picks, uint32_t tree, uint32_t drafts,
	uint32_t requested, uint32_t limit, SparkDraftBridgeNode *nodes)
{
	SparkDraftTreeBranch branches[BLOCK];
	uint32_t branch_count = 0u;
	if ( tree != 0u )
		for ( uint32_t step = 0u; step < drafts; step++ )
		{
			uint32_t matched = BRANCHES;
			for ( uint32_t b = 0u; b < BRANCHES; b++ )
				if ( picks->branch_len[b] > 0u && picks->branch_fork[b] == step )
					matched = b;
			branches[branch_count].fork_step = step;
			if ( matched < BRANCHES )
			{
				const uint32_t len = picks->branch_len[matched];
				branches[branch_count].length = len;
				for ( uint32_t k = 0u; k < len; k++ )
				{
					branches[branch_count].tokens[k] = picks->branch_tokens[matched][k];
					branches[branch_count].scores[k] = picks->branch_scores[matched][k];
				}
			}
			else
			{
				branches[branch_count].length = 1u;
				branches[branch_count].tokens[0] = picks->alt_tokens[step];
				branches[branch_count].scores[0] = picks->alt_scores[step];
			}
			branch_count++;
		}
	return SparkDraftTreePackBranches(anchor_token_id, source, picks->tokens, picks->scores, branches, branch_count, drafts, requested, limit,
		SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
}

template<uint32_t DRAFTS, uint32_t BRANCH_LEN, typename PicksT>
static inline uint32_t DsparkPackGridTree(uint32_t anchor_token_id, uint32_t source, const PicksT *picks, uint32_t tree, uint32_t drafts,
	uint32_t requested, uint32_t limit, SparkDraftBridgeNode *nodes)
{
	SparkDraftTreeBranch branches[DRAFTS];
	uint32_t branch_count = 0u;
	if ( tree != 0u )
		for ( uint32_t step = 0u; step < drafts; step++ )
		{
			const uint32_t len = drafts - step < BRANCH_LEN ? drafts - step : BRANCH_LEN;
			branches[branch_count].fork_step = step;
			branches[branch_count].length = len;
			for ( uint32_t k = 0u; k < len; k++ )
			{
				branches[branch_count].tokens[k] = picks->branch_tokens[step][k];
				branches[branch_count].scores[k] = picks->branch_scores[step][k];
			}
			branch_count++;
		}
	return SparkDraftTreePackBranches(anchor_token_id, source, picks->tokens, picks->scores, branches, branch_count, drafts, requested, limit,
		SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE, nodes);
}

#endif
