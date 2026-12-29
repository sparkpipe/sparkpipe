#pragma once

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NEMOTRON_H_TP_DEGREE 4u
#include "sparkpipe/spark_nemotron_h_stage_model.h"
#include "model-families/nemotron_h/source/nemotron_h_stage.h"

#define spark_drafter_module_interface gc4m_test_interface
#include "modules/gigachat4_mtp_draft_stage/source/spark_gigachat4_mtp_module.c"
#undef spark_drafter_module_interface

#define spark_drafter_module_interface m4d_test_interface
#include "modules/mistral4_dspark_draft_stage/source/spark_mistral4_dspark_module.c"
#undef spark_drafter_module_interface

extern const SparkDrafterModuleInterface *e55d_test_interface(void);

typedef struct MockFailConfig {
	uint32_t poison_malloc;
	uint32_t fail_begin_cap;
	uint32_t fail_end_cap;
	uint32_t fail_inst;
	uint32_t fail_upload;
	uint32_t fail_launch;
} MockFailConfig;

static MockFailConfig g_fail;
static _Atomic uint32_t g_gc4_last_fused_h0;
static _Atomic uint32_t g_nem_fused_h0[4];
static _Atomic uint32_t g_nem_embed_tok[4][4];
static _Atomic uint32_t g_nem_embed_calls[4];
static _Atomic uint32_t g_nem_last_rope_pos;
static _Atomic uint32_t g_nem_last_store_pos;
static _Atomic uint32_t g_nem_last_ctx_len;

static SparkGpuError mock_gpu_alloc_bytes(void **pointer, size_t bytes)
{
	void *p = 0;
	const size_t sz = bytes > 0u ? bytes : 64u;
	if (pointer == 0) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	if (posix_memalign(&p, 64u, sz) != 0 || p == 0) {
		return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	}
	memset(p, g_fail.poison_malloc != 0u ? 0xff : 0, sz);
	*pointer = p;
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError mock_gpu_free_ptr(void *pointer)
{
	free(pointer);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMalloc(void **pointer, size_t bytes)
{
	return mock_gpu_alloc_bytes(pointer, bytes);
}

SparkGpuError SparkGpuMallocHost(void **pointer, size_t bytes)
{
	return mock_gpu_alloc_bytes(pointer, bytes);
}

SparkGpuError SparkGpuFree(void *pointer)
{
	return mock_gpu_free_ptr(pointer);
}

SparkGpuError SparkGpuFreeHost(void *pointer)
{
	return mock_gpu_free_ptr(pointer);
}

SparkGpuError SparkGpuMemcpy(void *dst, const void *src, size_t bytes, SparkGpuCopyKind kind)
{
	(void)kind;
	if (bytes > 0u) {
		memcpy(dst, src, bytes);
	}
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemcpyAsync(
	void *dst, const void *src, size_t bytes, SparkGpuCopyKind kind, SparkGpuStream stream)
{
	(void)kind;
	(void)stream;
	if (bytes > 0u) {
		memcpy(dst, src, bytes);
	}
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemset(void *dst, int32_t val, size_t bytes)
{
	if (bytes > 0u) {
		memset(dst, val, bytes);
	}
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemsetAsync(void *dst, int32_t val, size_t bytes, SparkGpuStream stream)
{
	(void)stream;
	if (bytes > 0u) {
		memset(dst, val, bytes);
	}
	return SPARK_GPU_SUCCESS;
}

SparkStatus SparkDeviceInitialize(const SparkDeviceConfiguration *cfg)
{
	(void)cfg;
	return SPARK_STATUS_OK;
}

const char *SparkGpuGetErrorString(SparkGpuError err)
{
	(void)err;
	return "mock_gpu_error";
}

SparkGpuError SparkGpuMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
	if (free_bytes != 0) {
		*free_bytes = (size_t)1u << 30u;
	}
	if (total_bytes != 0) {
		*total_bytes = (size_t)1u << 31u;
	}
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuHostAlloc(void **pointer, size_t bytes, uint32_t flags)
{
	(void)flags;
	return mock_gpu_alloc_bytes(pointer, bytes);
}

SparkGpuError SparkGpuHostGetDevicePointer(void **dev_ptr, void *host_ptr, uint32_t flags)
{
	(void)flags;
	*dev_ptr = host_ptr;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemcpy2DAsync(
	void *dst, size_t dpitch, const void *src, size_t spitch,
	size_t width, size_t height, SparkGpuCopyKind kind, SparkGpuStream stream)
{
	(void)kind;
	(void)stream;
	for (size_t r = 0u; r < height; ++r) {
		memcpy((uint8_t *)dst + r * dpitch, (const uint8_t *)src + r * spitch, width);
	}
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemset2DAsync(
	void *dst, size_t pitch, int32_t val, size_t width, size_t height, SparkGpuStream stream)
{
	(void)stream;
	for (size_t r = 0u; r < height; ++r) {
		memset((uint8_t *)dst + r * pitch, val, width);
	}
	return SPARK_GPU_SUCCESS;
}

struct SparkNvrmBundle *SparkNvrmBundleAcquireEmbedded(
	const char *prefix, const char *arch, const char *const *names, uint32_t count,
	const void **key_io, const uint8_t **cubin_io, uint64_t *cb_io,
	const char **manifest_io, uint64_t *mb_io)
{
	(void)prefix;
	(void)arch;
	(void)names;
	(void)count;
	(void)key_io;
	(void)cubin_io;
	(void)cb_io;
	(void)manifest_io;
	(void)mb_io;
	return 0;
}

void SparkNvrmBundleRelease(struct SparkNvrmBundle *bundle)
{
	(void)bundle;
}

SparkGpuError SparkGpuDeviceGetAttribute(int32_t *val, SparkGpuDeviceAttribute attr, int32_t dev)
{
	(void)attr;
	(void)dev;
	*val = 48;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGetLastError(void)
{
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuPeekAtLastError(void)
{
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamCreateWithFlags(SparkGpuStream *stream, uint32_t flags)
{
	static uint8_t dummy_s;
	(void)flags;
	*stream = (SparkGpuStream)(void *)&dummy_s;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamDestroy(SparkGpuStream stream)
{
	(void)stream;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream stream)
{
	(void)stream;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamBeginCapture(SparkGpuStream stream, SparkGpuCaptureMode mode)
{
	(void)stream;
	(void)mode;
	return g_fail.fail_begin_cap != 0u ? SPARK_GPU_ERROR_UNKNOWN : SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamEndCapture(SparkGpuStream stream, SparkGpuGraph *graph)
{
	static uint8_t dummy_g;
	(void)stream;
	if (g_fail.fail_end_cap != 0u) {
		*graph = 0;
		return SPARK_GPU_ERROR_UNKNOWN;
	}
	*graph = (SparkGpuGraph)(void *)&dummy_g;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphInstantiate(SparkGpuGraphExec *exec, SparkGpuGraph graph, uint64_t flags)
{
	static uint8_t dummy_e;
	(void)graph;
	(void)flags;
	if (g_fail.fail_inst != 0u) {
		*exec = 0;
		return SPARK_GPU_ERROR_UNKNOWN;
	}
	*exec = (SparkGpuGraphExec)(void *)&dummy_e;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphUpload(SparkGpuGraphExec exec, SparkGpuStream stream)
{
	(void)exec;
	(void)stream;
	return g_fail.fail_upload != 0u ? SPARK_GPU_ERROR_UNKNOWN : SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphLaunch(SparkGpuGraphExec exec, SparkGpuStream stream)
{
	(void)exec;
	(void)stream;
	return g_fail.fail_launch != 0u ? SPARK_GPU_ERROR_UNKNOWN : SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphExecDestroy(SparkGpuGraphExec exec)
{
	(void)exec;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphDestroy(SparkGpuGraph graph)
{
	(void)graph;
	return SPARK_GPU_SUCCESS;
}

static uint32_t float_to_ord(float fv)
{
	uint32_t sb = 0u;
	memcpy(&sb, &fv, sizeof(sb));
	if ((sb & 0x7fffffffu) > 0x7f800000u) {
		return 0u;
	}
	if (sb == 0x80000000u) {
		sb = 0u;
	}
	return (sb & 0x80000000u) != 0u ? (sb ^ 0xffffffffu) : (sb ^ 0x80000000u);
}

static float ord_to_float(uint32_t ord)
{
	uint32_t sb = (ord & 0x80000000u) != 0u ? (ord ^ 0x80000000u) : (ord ^ 0xffffffffu);
	float fv = 0.0f;
	memcpy(&fv, &sb, sizeof(fv));
	return fv;
}

static void sim_nem_argmax(const SparkGpuArg *args)
{
	const float *logits = (const float *)args[0].v.p;
	uint32_t *out_tok = (uint32_t *)args[1].v.p;
	float *out_val = (float *)args[2].v.p;
	const uint32_t vocab = args[4].v.u32;
	const uint32_t voff = args[5].v.u32;
	float best_v = -INFINITY;
	uint32_t best_t = 0xffffffffu;
	for (uint32_t i = 0u; i < vocab; ++i) {
		if (logits[i] > best_v || (logits[i] == best_v && (voff + i) < best_t)) {
			best_v = logits[i];
			best_t = voff + i;
		}
	}
	out_tok[0] = best_t;
	out_val[0] = best_v;
}

static void sim_maxloc_pack(const SparkGpuArg *args)
{
	const float *sc = (const float *)args[0].v.p;
	const uint32_t *tok = (const uint32_t *)args[1].v.p;
	uint64_t *ml = (uint64_t *)args[2].v.p;
	const uint64_t ord = float_to_ord(sc[0]);
	ml[0] = (ord << 32u) | (uint64_t)(0xffffffffu - tok[0]);
}

static void sim_maxloc_unpack(const SparkGpuArg *args)
{
	const uint64_t *ml = (const uint64_t *)args[0].v.p;
	uint32_t *tok = (uint32_t *)args[1].v.p;
	float *sc = (float *)args[2].v.p;
	tok[0] = 0xffffffffu - (uint32_t)(ml[0] & 0xffffffffu);
	sc[0] = ord_to_float((uint32_t)(ml[0] >> 32u));
}

static void sim_nem_kernels(const char *kname, const SparkGpuArg *args)
{
	if (strcmp(kname, "nem_argmax_f32_256") == 0) {
		sim_nem_argmax(args);
	} else if (strcmp(kname, "stage_maxloc_pack_pdl_f32_u32") == 0) {
		sim_maxloc_pack(args);
	} else if (strcmp(kname, "stage_maxloc_unpack_pdl_u64") == 0) {
		sim_maxloc_unpack(args);
	} else if (strcmp(kname, "nem_embed_gather_256") == 0) {
		const uint32_t *tids = (const uint32_t *)args[1].v.p;
		const uint32_t voff = args[5].v.u32;
		const uint32_t vcnt = args[6].v.u32;
		const uint32_t rk = vcnt > 0u ? (voff / vcnt) : 0u;
		if (rk < 4u) {
			const uint32_t idx = __atomic_fetch_add(&g_nem_embed_calls[rk], 1u, __ATOMIC_RELAXED);
			if (idx < 4u) {
				__atomic_store_n(&g_nem_embed_tok[rk][idx], tids[0], __ATOMIC_RELEASE);
			}
		}
	} else if (strcmp(kname, "nem_mtp_fuse_256") == 0) {
		const uint16_t *prev_h = (const uint16_t *)args[1].v.p;
		__atomic_store_n(&g_nem_fused_h0[0], prev_h[0], __ATOMIC_RELEASE);
	} else if (strcmp(kname, "nem_gqa_store_kv_128") == 0) {
		const uint32_t *rpos = (const uint32_t *)args[6].v.p;
		const uint32_t *spos = (const uint32_t *)args[7].v.p;
		__atomic_store_n(&g_nem_last_rope_pos, rpos[0], __ATOMIC_RELEASE);
		__atomic_store_n(&g_nem_last_store_pos, spos[0], __ATOMIC_RELEASE);
	} else if (strcmp(kname, "nem_gqa_attend_128") == 0) {
		const uint32_t *seq = (const uint32_t *)args[2].v.p;
		const uint32_t *clen = (const uint32_t *)args[3].v.p;
		__atomic_store_n(&g_nem_last_ctx_len, clen[seq[0]], __ATOMIC_RELEASE);
	}
}

static void sim_drafter_kernels(const char *kname, const SparkGpuArg *args)
{
	if (strcmp(kname, "gc4_gated_norm_256") == 0) {
		const uint16_t *src = (const uint16_t *)args[0].v.p;
		const uint32_t col = args[8].v.u32;
		if (col != 0u && src != 0) {
			__atomic_store_n(&g_gc4_last_fused_h0, src[0], __ATOMIC_RELEASE);
		}
	} else if (strcmp(kname, "gc4_mtp_softcap_top2_256") == 0) {
		uint32_t *toks = (uint32_t *)args[1].v.p;
		float *scs = (float *)args[2].v.p;
		toks[0] = 7u;
		toks[1] = 8u;
		scs[0] = -0.1f;
		scs[1] = -0.5f;
	} else if (strcmp(kname, "nem_fp8_tensor_linear_f32_256") == 0) {
		const float *sc = (const float *)args[1].v.p;
		float *dst = (float *)args[3].v.p;
		const uint32_t n_dim = args[6].v.u32;
		const uint32_t rk = (uint32_t)sc[0];
		for (uint32_t i = 0u; i < n_dim; ++i) {
			dst[i] = -10.0f;
		}
		if (rk == 0u) {
			dst[11] = 4.0f;
		} else if (rk == 1u) {
			dst[5] = 7.25f;
		} else if (rk == 2u) {
			dst[14] = 9.5f;
		} else if (rk == 3u) {
			dst[8] = 9.5f;
		}
	}
}

SparkGpuError SparkGpuLaunchArgs(
	const void *bundle_key, const uint8_t *cubin, uint64_t cubin_bytes,
	const char *manifest, uint64_t manifest_bytes, const char *const *names, uint32_t kernel_count,
	uint32_t kernel_index, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
	uint32_t dependent, size_t shared_bytes, SparkGpuStream stream,
	const SparkGpuArg *args, uint32_t arg_count)
{
	(void)bundle_key;
	(void)cubin;
	(void)cubin_bytes;
	(void)manifest;
	(void)manifest_bytes;
	(void)bx;
	(void)by;
	(void)bz;
	(void)dependent;
	(void)shared_bytes;
	(void)stream;
	(void)arg_count;
	assert(gx > 0u && gy > 0u && gz > 0u);
	assert(kernel_index < kernel_count);
	const char *kname = names[kernel_index];
	sim_nem_kernels(kname, args);
	sim_drafter_kernels(kname, args);
	return SPARK_GPU_SUCCESS;
}


#include "sparkpipe/spark_weightd_lazy_pack.h"

SparkStatus SparkWeightdLazyPackSlice(
	const SparkWeightdLazyPack *pack, uint64_t offset, uint64_t bytes, const void **pointer)
{
	(void)pack;
	(void)offset;
	(void)bytes;
	(void)pointer;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkWeightdLazyMutSlice(
	SparkWeightdLazyPack *pack, uint64_t offset, uint64_t bytes, void **pointer)
{
	(void)pack;
	(void)offset;
	(void)bytes;
	(void)pointer;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkWeightdLazyPackCreate(
	const char *sock,
	const SparkWeightdLazyAttachRequest *req,
	const SparkWeightdLazyPackOptions *opts,
	SparkWeightdLazyPack **out)
{
	(void)sock;
	(void)req;
	(void)opts;
	(void)out;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkWeightdLazyPackDestroy(SparkWeightdLazyPack *pack)
{
	(void)pack;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLazyPackUnmap(SparkWeightdLazyPack *pack)
{
	(void)pack;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLazyPackDetach(SparkWeightdLazyPack *pack, uint64_t timeout_ns)
{
	(void)pack;
	(void)timeout_ns;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLazyMeshTake(
	SparkWeightdLazyPack *pack, void **mapping, uint64_t *bytes)
{
	(void)pack;
	(void)mapping;
	(void)bytes;
	return SPARK_STATUS_UNSUPPORTED;
}
