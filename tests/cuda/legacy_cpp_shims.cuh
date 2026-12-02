#pragma once

#ifdef __cplusplus

#include <type_traits>

#include <stdint.h>

#include "sparkpipe/spark_gpu.h"

#if !defined(LM_LEGACY_CPP_SHIMS_MINIMAL)
#include "runtime/launch.h"

#if !defined(LM_HOST_CUDA_PRELUDE)

#include "runtime/device/nvrm/launch_nvrm.h"

#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
static inline SparkGpuError SparkGpuEventCreate(SparkGpuEvent *event, unsigned int flags) { return(SparkGpuEventCreateWithFlags(event,flags)); }
template<typename T> static inline SparkGpuError SparkGpuMalloc(T **pointer, size_t bytes) { return(SparkGpuMalloc((void **)pointer,bytes)); }
template<typename T> static inline SparkGpuError SparkGpuMallocManaged(T **pointer, size_t bytes, unsigned int flags = SPARK_GPU_MEM_ATTACH_GLOBAL) { return(SparkGpuMallocManaged((void **)pointer,bytes,flags)); }
template<typename T> static inline SparkGpuError SparkGpuMallocHost(T **pointer, size_t bytes) { return(SparkGpuMallocHost((void **)pointer,bytes)); }
template<typename T> static inline SparkGpuError SparkGpuHostAlloc(T **pointer, size_t bytes, unsigned int flags) { return(SparkGpuHostAlloc((void **)pointer,bytes,flags)); }
template<typename T> static inline SparkGpuError SparkGpuHostGetDevicePointer(T **device_pointer, void *host_pointer, unsigned int flags) { return(SparkGpuHostGetDevicePointer((void **)device_pointer,host_pointer,flags)); }
template<typename T> static inline SparkGpuError SparkGpuFuncSetAttribute(T *function, SparkGpuFunctionAttribute attribute, int value) { return(SparkGpuFuncSetAttribute((const void *)function,attribute,value)); }
template<typename T> static inline SparkGpuError SparkGpuFuncGetAttributes(SparkGpuFunctionAttributes *attributes, T *function) { return(SparkGpuFuncGetAttributes(attributes,(const void *)function)); }
template<typename T> static inline SparkGpuError SparkGpuOccupancyMaxActiveBlocksPerMultiprocessor(int *blocks, T function, int block_threads, size_t shared_bytes) { return(SparkGpuOccupancyMaxActiveBlocksPerMultiprocessor(blocks,(const void *)function,block_threads,shared_bytes)); }
#endif

template<typename... A>
static inline SparkGpuError SparkGpuLaunchPack(const void *k, const uint8_t *c, uint64_t cb, const char *m, uint64_t mb, const char *const *ns,
	uint32_t kc, uint32_t ki, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, uint32_t dep, size_t sh, SparkGpuStream s, A... a)
{ const SparkGpuArg arr[sizeof...(A)] = { a... }; return SparkGpuLaunchArgs(k, c, cb, m, mb, ns, kc, ki, gx, gy, gz, bx, by, bz, dep, sh, s, arr, (uint32_t)sizeof...(A)); }
#undef SPARK_GPU_LAUNCH
#define SPARK_GPU_LAUNCH(k, c, cb, m, mb, ns, kc, ki, gx, gy, gz, bx, by, bz, dep, sh, s, ...) \
	SparkGpuLaunchPack((k), (c), (cb), (m), (mb), (ns), (kc), (ki), (gx), (gy), (gz), (bx), (by), (bz), (dep), (sh), (s), __VA_ARGS__)

#ifndef LM_LEGACY_FORMAT_STRUCTS_DEFINED
#define LM_LEGACY_FORMAT_STRUCTS_DEFINED 1
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/formats/bf16.h"
#endif

struct LmBf16Format
{
	static constexpr uint32_t kStoredBits = 16u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 64u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = 0u;
	static constexpr float kMax = 0.0f;
	static constexpr LmWeightFormat kFormat = LM_FMT_BF16;
};

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/formats/fp8.h"
#endif

struct LmFp8
{
	static constexpr uint32_t kStoredBits = 8u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = 128u;
	static constexpr float kMax = LM_E4M3_MAX;
	static constexpr LmWeightFormat kFormat = LM_FMT_FP8;
};

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/formats/int6.h"
#endif

struct LmInt6
{
	typedef float Accumulator;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kStoredBits = 6u;
	static constexpr bool kTmaSwizzle = false;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr bool kScaleInMma = false;
	static constexpr uint32_t kScaleGroup = 32u;
	static constexpr float kMax = 31.0f;
};

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/formats/int7.h"
#endif

struct LmInt7
{
	typedef float Accumulator;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kStoredBits = 7u;
	static constexpr bool kTmaSwizzle = false;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr bool kScaleInMma = false;
	static constexpr uint32_t kScaleGroup = 32u;
	static constexpr float kMax = 63.0f;
};

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/formats/int8.h"
#endif

struct LmInt8
{
	static constexpr uint32_t kStoredBits = 8u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = 32u;
	static constexpr float kMax = 127.0f;
};

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/formats/mxfp4.h"
#endif

struct LmMxfp4
{
	static constexpr uint32_t kStoredBits = 4u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = LM_MXFP4_GROUP;
	static constexpr float kMax = LM_E2M1_MAX;
	static constexpr LmWeightFormat kFormat = LM_FMT_MXFP4;
};

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/formats/mxfp8.h"
#endif

struct LmMxfp8 : LmFp8
{
	static constexpr uint32_t kScaleGroup = LM_MXFP8_GROUP;
	static constexpr LmWeightFormat kFormat = LM_FMT_MXFP8;
};

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/formats/nvfp4.h"
#endif

struct LmNvfp4
{
	static constexpr uint32_t kStoredBits = 4u;
	static constexpr bool kTmaSwizzle = true;
	static constexpr uint32_t kTileK = 128u;
	static constexpr uint32_t kBits = 16u;
	static constexpr uint32_t kMmaM = 16u;
	static constexpr uint32_t kMmaN = 8u;
	static constexpr uint32_t kMmaK = 16u;
	static constexpr uint32_t kScaleGroup = LM_MMA4_NVFP4_GROUP;
	static constexpr float kMax = LM_E2M1_MAX;
	static constexpr LmWeightFormat kFormat = LM_FMT_NVFP4;
};
#endif

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/weight_codec.h"
#endif

template<uint32_t Codec>
struct LmWeightCodec;

#define LM_WEIGHT_CODEC(code,format,scale_encoding) \
	template<> struct LmWeightCodec<code> \
	{ \
		using Format = format; \
		static constexpr uint32_t kCodec = code; \
		static constexpr uint32_t kScaleEncoding = scale_encoding; \
	}

LM_WEIGHT_CODEC(SPARK_WEIGHT_CODEC_BF16,LmBf16Format,LM_SCALE_ENCODING_NONE);
LM_WEIGHT_CODEC(SPARK_WEIGHT_CODEC_INT6,LmInt6,LM_SCALE_ENCODING_F32);
LM_WEIGHT_CODEC(SPARK_WEIGHT_CODEC_INT7,LmInt7,LM_SCALE_ENCODING_F32);
LM_WEIGHT_CODEC(SPARK_WEIGHT_CODEC_INT8,LmInt8,LM_SCALE_ENCODING_F32);
LM_WEIGHT_CODEC(SPARK_WEIGHT_CODEC_FP8_E4M3,LmFp8,LM_SCALE_ENCODING_F32);
LM_WEIGHT_CODEC(SPARK_WEIGHT_CODEC_NVFP4_E2M1,LmNvfp4,LM_SCALE_ENCODING_UE4M3_F32_GLOBAL);
LM_WEIGHT_CODEC(SPARK_WEIGHT_CODEC_MXFP4_E2M1,LmMxfp4,LM_SCALE_ENCODING_UE8M0);

#undef LM_WEIGHT_CODEC

template<uint32_t Codec>
static LmScaleTensor LmWeightCodecScaleTensor(const void *data, uint32_t group_count, uint32_t row_count, uint32_t input_dimension)
{
	return LmWeightCodecScaleTensorC(Codec, data, group_count, row_count, input_dimension);
}

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/layout.h"
#endif

template<uint32_t THREADS>
static inline uint32_t LmVecBlocks(uint64_t elements) { return LmVecBlocksC(elements, THREADS); }

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/kv.h"
#endif

template<uint32_t SLOT_BYTES, uint32_t PAGE_SLOTS, bool GROWS>
struct LmKvGeometry
{
	static constexpr uint32_t kSlotBytes = SLOT_BYTES;
	static constexpr uint32_t kPageSlots = PAGE_SLOTS;
	static constexpr uint32_t kPageBytes = SLOT_BYTES * PAGE_SLOTS;
	static constexpr bool kGrows = GROWS;
	static_assert(PAGE_SLOTS != 0u && (PAGE_SLOTS & (PAGE_SLOTS - 1u)) == 0u, "page size must be a power of two so position/page is a shift");
	static_assert(SLOT_BYTES % 16u == 0u, "slot must be 16-byte aligned so a cache read is a vector load");
	static_assert(GROWS || PAGE_SLOTS == 1u, "a non-growing pool holds one slot per sequence; pages have no meaning");
	static constexpr uint32_t PageOf(uint32_t position) { return position / PAGE_SLOTS; }
	static constexpr uint32_t SlotInPage(uint32_t position) { return position % PAGE_SLOTS; }
	static constexpr uint64_t PagesForTokens(uint64_t tokens) { return (tokens + PAGE_SLOTS - 1u) / PAGE_SLOTS; }
	static constexpr uint64_t PoolBytes(uint64_t pages) { return pages * (uint64_t)kPageBytes; }
};

template<class Geometry>
static inline uint64_t LmKvBytesForSequence(uint32_t length) { return (uint64_t)Geometry::PagesForTokens(length) * (uint64_t)Geometry::kPageBytes; }
template<uint32_t ELEMENT_BITS, uint32_t LATENT_ELEMENTS, uint32_t ROPE_ELEMENTS, uint32_t PAGE_SLOTS>
using LmKvLatent = LmKvGeometry<(((LATENT_ELEMENTS + ROPE_ELEMENTS) * ELEMENT_BITS) / 8u), PAGE_SLOTS, true>;
template<uint32_t ELEMENT_BITS, uint32_t KV_HEADS, uint32_t HEAD_DIM, uint32_t PAGE_SLOTS>
using LmKvHeads = LmKvGeometry<((KV_HEADS * HEAD_DIM * 2u * ELEMENT_BITS) / 8u), PAGE_SLOTS, true>;
template<uint32_t STATE_BYTES>
using LmKvState = LmKvGeometry<STATE_BYTES, 1u, false>;

#if defined(LM_GPU_LAUNCH_ACTIVE) || defined(LM_HOST_CUDA_PRELUDE)
template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvStoreLaunch(LmKvView view, const uint16_t *rows_bf16, const uint32_t *sequence_of_row,
	const uint32_t *position_of_row, uint32_t row_count, uint32_t elements, SparkGpuStream stream)
{
	(void)THREADS;
	return LmKvStoreLaunchC(view, rows_bf16, sequence_of_row, position_of_row, row_count, elements,
		Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, stream);
}
#endif


#if !defined(LM_LEGACY_CPP_SHIMS_KV_ONLY)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/kv_shard.h"
#endif

template<class Pages> static inline uint32_t LmKvKeyWindowBegin(const Pages &) { return 0u; }
template<class Pages> static inline uint32_t LmKvKeyWindowEnd(const Pages &) { return LM_KV_SHARD_KEYS_ALL; }
static inline uint32_t LmKvKeyWindowBegin(const LmKvShardGatherView &v) { return v.key_begin; }
static inline uint32_t LmKvKeyWindowEnd(const LmKvShardGatherView &v) { return v.key_end; }
static inline uint32_t LmKvKeyWindowBegin(const LmKvShardGatherAllView &v) { return v.key_begin; }
static inline uint32_t LmKvKeyWindowEnd(const LmKvShardGatherAllView &v) { return v.key_end; }

template<class Geometry>
static inline int32_t LmKvShardViewInitialize(LmKvShardView *v, uint8_t *pool, const uint32_t *pt, uint32_t pts,
	uint32_t sc, uint32_t ppc, LmKvAccessError *err, SparkKvShard sh)
{ return LmKvShardViewInitC(v, Geometry::kPageSlots, Geometry::kGrows ? 1u : 0u, pool, pt, pts, sc, ppc, err, sh); }

template<class Geometry>
static inline int32_t LmKvShardReplicaViewInitialize(LmKvShardReplicaView *v, const LmKvView &p, SparkKvShard sh)
{
	if ( v == 0 || !Geometry::kGrows || SparkKvShardValid(sh, Geometry::kPageSlots) == 0u || !LmKvViewIsConfigured(p) ) return -1;
	v->pages = p; v->shard = sh; return 0;
}

template<class Geometry>
static inline int32_t LmKvShardGatherViewInitialize(LmKvShardGatherView *v, const LmKvView &p, SparkKvShard sh,
	const uint8_t *keys, const uint32_t *ko, const uint32_t *kc)
{
	if ( v == 0 || !Geometry::kGrows || SparkKvShardValid(sh, Geometry::kPageSlots) == 0u || !LmKvViewIsConfigured(p) || !keys || !ko || !kc ) return -1;
	v->pages = p; v->shard = sh; v->keys = keys; v->key_offset = ko; v->key_context = kc; v->key_begin = 0u; v->key_end = LM_KV_SHARD_KEYS_ALL; return 0;
}

template<class Geometry>
static inline int32_t LmKvShardGatherAllViewInitialize(LmKvShardGatherAllView *v, const LmKvView &p, SparkKvShard osh,
	const uint8_t *keys, uint64_t rs, const uint32_t *ko, const uint32_t *kc)
{
	if ( v == 0 || !Geometry::kGrows || SparkKvShardValid(osh, Geometry::kPageSlots) == 0u || !LmKvViewIsConfigured(p) || !keys || !ko || !kc ) return -1;
	v->pages = p; v->shard = { 1u, 0u, 1u }; v->owner_shard = osh; v->keys = keys; v->rank_stride = rs; v->key_offset = ko; v->key_context = kc; v->key_begin = 0u; v->key_end = LM_KV_SHARD_KEYS_ALL; return 0;
}

template<class Geometry>
static inline uint64_t LmKvShardPageStride(SparkKvShard shard) { return (uint64_t)Geometry::kPageBytes / shard.degree; }

static inline LmKvAnyView LmKvToAnyView(const LmKvShardView &v) { return LmKvShardToAnyView(v); }
static inline LmKvAnyView LmKvToAnyView(const LmKvShardGatherView &v) { return LmKvAnyView{ v.pages, v.shard, v.shard, 1u, v.keys, 0u, v.key_offset, v.key_context, v.key_begin, v.key_end }; }
static inline LmKvAnyView LmKvToAnyView(const LmKvShardGatherAllView &v) { return LmKvAnyView{ v.pages, v.shard, v.owner_shard, 2u, v.keys, v.rank_stride, v.key_offset, v.key_context, v.key_begin, v.key_end }; }
static inline LmKvAnyView LmKvToAnyView(const LmKvShardReplicaView &v) { return LmKvAnyView{ v.pages, v.shard, v.shard, 3u, 0, 0u, 0, 0, 0u, LM_KV_SHARD_KEYS_ALL }; }

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardStoreLaunch(LmKvShardView view, const uint16_t *rows_bf16, const uint32_t *seq, const uint32_t *pos, uint32_t n, uint32_t el, SparkGpuStream s)
{ (void)THREADS; return LmKvShardStoreLaunchC(view, rows_bf16, seq, pos, n, el, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, s); }

template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardPathMoveLaunch(LmKvShardView view, const uint32_t *seq, const uint32_t *pr, const uint32_t *pc, const uint32_t *sl, uint32_t r, uint32_t el, SparkGpuStream s)
{ (void)THREADS; return LmKvShardPathMoveLaunchC(view, seq, pr, pc, sl, r, el, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, s); }

template<uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardRemapLaunch(SparkKvShard sh, SparkKvShardSectionLayout lay, const uint32_t *ob, uint32_t cap, uint32_t *tbl, SparkGpuStream s)
{ (void)THREADS; return LmKvShardRemapLaunchC(sh, lay, ob, cap, tbl, s); }

template<uint32_t THREADS = 256u>
static inline SparkGpuError LmKvRowsRemapLaunch(const uint32_t *pos, uint32_t rc, uint32_t ts, uint32_t cap, uint32_t *tbl, LmKvAccessError *err, SparkGpuStream s)
{ (void)THREADS; return LmKvRowsRemapLaunchC(pos, rc, ts, cap, tbl, err, s); }

template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardGatherPackLaunch(LmKvShardView view, const uint32_t *seqs, const uint32_t *ko, const uint32_t *kc, uint32_t sc, uint32_t mk, uint8_t *keys, SparkGpuStream s)
{ (void)THREADS; return LmKvShardGatherPackRangeLaunchC(view, seqs, ko, kc, sc, 0u, LM_KV_SHARD_KEYS_ALL, mk, keys, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, s); }

template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardGatherPackRangeLaunch(LmKvShardView view, const uint32_t *seqs, const uint32_t *ko, const uint32_t *kc, uint32_t sc, uint32_t kb, uint32_t ke, uint8_t *keys, SparkGpuStream s)
{ (void)THREADS; if ( ke <= kb ) return SPARK_GPU_ERROR_INVALID_VALUE; return LmKvShardGatherPackRangeLaunchC(view, seqs, ko, kc, sc, kb, ke, ke - kb, keys, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, s); }
#endif


#if !defined(LM_HOST_CUDA_PRELUDE) && (__has_include("build/skl2_norm_embedded.h") && __has_include("build/skl2_linear_embedded.h") && __has_include("build/skl2_head_embedded.h") && __has_include("build/skl2_attn_shared_embedded.h") && __has_include("build/skl2_route_embedded.h"))
#if defined(ATTNSHAREDSKL2_COUNT)

struct AttnSharedSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError AttnSharedSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared_bytes, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<AttnSharedSkl2BundleTag, Dependent>(
		kAttnSharedSkl2Cubin, (uint64_t)sizeof(kAttnSharedSkl2Cubin),
		(const char *)kAttnSharedSkl2Manifest, (uint64_t)sizeof(kAttnSharedSkl2Manifest),
		kAttnSharedSkl2Names, (uint32_t)ATTNSHAREDSKL2_COUNT, id, grid, dim3(block, 1u, 1u), shared_bytes, stream, args...);
}

#endif

#if defined(HEADSKL2_COUNT)

struct HeadSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError LmHeadSkl2Launch(uint32_t id, dim3 grid, uint32_t block, size_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<HeadSkl2BundleTag, Dependent>(
		kHeadSkl2Cubin, (uint64_t)sizeof(kHeadSkl2Cubin),
		(const char *)kHeadSkl2Manifest, (uint64_t)sizeof(kHeadSkl2Manifest),
		kHeadSkl2Names, (uint32_t)HEADSKL2_COUNT, id, grid, dim3(block, 1u, 1u), shared, stream, args...);
}

#endif

#if defined(NORMSKL2_COUNT)

struct NormSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError LmNormSkl2Launch(uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<NormSkl2BundleTag, Dependent>(
		kNormSkl2Cubin, (uint64_t)sizeof(kNormSkl2Cubin),
		(const char *)kNormSkl2Manifest, (uint64_t)sizeof(kNormSkl2Manifest),
		kNormSkl2Names, (uint32_t)NORMSKL2_COUNT, id, grid, dim3(block, 1u, 1u), shared, stream, args...);
}

#endif

#if defined(ROUTESKL2_COUNT)

struct RouteSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError RouteSkl2Launch(uint32_t id, dim3 grid, uint32_t block, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<RouteSkl2BundleTag, Dependent>(
		kRouteSkl2Cubin, (uint64_t)sizeof(kRouteSkl2Cubin),
		(const char *)kRouteSkl2Manifest, (uint64_t)sizeof(kRouteSkl2Manifest),
		kRouteSkl2Names, (uint32_t)ROUTESKL2_COUNT, id, grid, dim3(block, 1u, 1u), 0u, stream, args...);
}

#endif
#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/gemm.h"
#endif

#if !defined(LM_HOST_CUDA_PRELUDE) && defined(LINEARSKL2_COUNT)
struct LmLinearSkl2BundleTag {};

template<bool Dependent = true, typename... Args>
static inline SparkGpuError LmLinearSkl2Launch(uint32_t id, dim3 grid, uint32_t block, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<LmLinearSkl2BundleTag, Dependent>(
		kLinearSkl2Cubin, (uint64_t)sizeof(kLinearSkl2Cubin),
		(const char *)kLinearSkl2Manifest, (uint64_t)sizeof(kLinearSkl2Manifest),
		kLinearSkl2Names, (uint32_t)LINEARSKL2_COUNT, id, grid, dim3(block, 1u, 1u), 0u, stream, args...);
}
#endif

template<class FormatA, class FormatB, uint32_t TILE_M, uint32_t TILE_N, uint32_t TILE_K, uint32_t STAGES, bool INTERLEAVED_B = false>
static constexpr uint32_t LmGemmSharedBytes(void)
{
	constexpr uint32_t b_bytes = INTERLEAVED_B ? (17u * (TILE_N / 16u) * (TILE_K / 2u)) : ((TILE_N * TILE_K * FormatB::kStoredBits) / 8u);
	return (STAGES * ((TILE_M * TILE_K * FormatA::kStoredBits) / 8u)) + (STAGES * b_bytes) + (STAGES * 8u);
}


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/cell_mma.h"
#endif

template<class Format> struct LmCellMmaFormat { static constexpr uint32_t kScales = 0u, kBits = 4u; };
template<> struct LmCellMmaFormat<LmMxfp4> { static constexpr uint32_t kScales = 1u, kBits = 4u, kEncoding = LM_SCALE_ENCODING_UE8M0; };
template<> struct LmCellMmaFormat<LmMxfp8> { static constexpr uint32_t kScales = 1u, kBits = 8u, kEncoding = LM_SCALE_ENCODING_UE8M0; };
template<> struct LmCellMmaFormat<LmNvfp4> { static constexpr uint32_t kScales = 2u, kBits = 4u, kEncoding = LM_SCALE_ENCODING_UE4M3_F32_GLOBAL; };
template<class Format>
static inline int32_t LmCellMmaStridedExperts(const void *w, const LmScaleTensor &sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t g, uint32_t pr, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream s)
{ return LmCellMmaStridedExpertsC(Format::kFormat, w, sc, act, ob, gro, rst, g, pr, ap, k, n, s); }


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/stream_gemm.h"
#endif

template<class Format> struct LmStreamWeight { static constexpr bool kSupported = false; };
template<> struct LmStreamWeight<LmBf16Format> { static constexpr bool kSupported = true, kScaled = false; static constexpr uint32_t kBlockK = 0u, kElementBytes = 2u; };
template<> struct LmStreamWeight<LmFp8> { static constexpr bool kSupported = true, kScaled = true; static constexpr uint32_t kScaleK = LM_STREAM_SCALE_K, kScaleEncoding = LM_SCALE_ENCODING_F32, kElementBytes = 1u; };
template<> struct LmStreamWeight<LmMxfp8> : LmStreamWeight<LmFp8> { static constexpr uint32_t kScaleK = LM_MXFP8_GROUP, kScaleEncoding = LM_SCALE_ENCODING_UE8M0; };
struct LmBf16Block32 : LmBf16Format { static constexpr LmWeightFormat kFormat = LM_FMT_BF16_B32; };
template<> struct LmStreamWeight<LmBf16Block32> : LmStreamWeight<LmBf16Format> { static constexpr uint32_t kBlockK = LM_MXFP8_GROUP; };

template<class Format>
static inline int32_t LmStreamGemmLaunch(const LmStreamGemmArguments *a, uint32_t sms, SparkGpuStream s)
{ return LmStreamGemmLaunchC(Format::kFormat, a, sms, s); }
template<class Format>
static inline int32_t LmStreamGemmGrouped(const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *out, const uint32_t *gro, const uint32_t *srm, uint32_t g, uint32_t pr, uint32_t k, uint32_t n, uint32_t sms, SparkGpuStream s)
{ return LmStreamGemmGroupedC(Format::kFormat, w, sc, act, out, gro, srm, g, pr, k, n, sms, s); }
template<class Format>
static inline int32_t LmStreamGemmDense(const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, float *of, uint32_t r, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t sms, SparkGpuStream s)
{ return LmStreamGemmDenseC(Format::kFormat, w, sc, act, ob, of, r, k, n, os, oc, sms, s); }


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/skinny.h"
#endif

template<class Format> struct LmSkinnyFormat { static constexpr bool kSupported = false; };
template<> struct LmSkinnyFormat<LmBf16Format> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_NONE, kElements = 8u; };
template<> struct LmSkinnyFormat<LmFp8> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_F32, kElements = 16u; };
template<> struct LmSkinnyFormat<LmMxfp8> : LmSkinnyFormat<LmFp8> { static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE8M0; };
template<> struct LmSkinnyFormat<LmMxfp4> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE8M0, kElements = 32u; };
template<> struct LmSkinnyFormat<LmNvfp4> { static constexpr bool kSupported = true; static constexpr uint32_t kScaleEncoding = LM_SCALE_ENCODING_UE4M3_F32_GLOBAL, kElements = 32u; };

template<class Format> static inline int32_t LmSkinnyValidate(const LmSkinnyArguments *a, uint32_t ar = 0u) { return LmSkinnyValidateC(Format::kFormat, a, ar); }
template<class Format> static inline int32_t LmSkinnyLaunch(LmSkinnyArguments *a, SparkGpuStream s, uint32_t any_rows = 0u, uint32_t allow_split = 1u)
{ if constexpr ( !LmSkinnyFormat<Format>::kSupported ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE); else return LmSkinnyLaunchC(Format::kFormat, a, s, any_rows, allow_split); }
template<class Format> static inline int32_t LmSkinnyLaunchRows(const LmSkinnyArguments *a, uint32_t c, SparkGpuStream s)
{ (void)c; LmSkinnyArguments copy = *a; return LmSkinnyLaunch<Format>(&copy, s, 1u); }
template<class Format, uint32_t LANES, uint32_t RG, uint32_t NPG> static inline int32_t LmSkinnyFrameShape(LmSkinnyMultiArguments *m, uint32_t sms, SparkGpuStream s)
{ (void)sms; for ( uint32_t i = 0u; i < m->count; i++ ) { int32_t st = LmSkinnyLaunch<Format>(&m->part[i], s, 1u); if ( st != LM_LAUNCH_OK ) return st; } return LM_LAUNCH_OK; }
template<class Format> static inline int32_t LmSkinnyDense(const void *w, const uint16_t *act, uint16_t *ob, float *of, uint32_t r, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, SparkGpuStream s, uint32_t any_rows = 0u)
{ return LmSkinnyDenseC(Format::kFormat, w, act, ob, of, r, k, n, os, oc, s, any_rows); }
template<class Format> static inline int32_t LmSkinnyDenseSplit(const void *w, const uint16_t *act, uint16_t *ob, float *of, uint32_t r, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, SparkGpuStream s, uint32_t any_rows = 0u)
{
	if constexpr ( !std::is_same<Format, LmBf16Format>::value ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	else {
		LmSkinnyArguments a; memset(&a, 0, sizeof(a));
		a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.output_f32 = of; a.scale = LmScaleTensorNone();
		a.rows = r; a.input_dimension = k; a.output_dimension = n; a.output_row_stride = os != 0u ? os : n; a.output_column_offset = oc;
		if ( k / 8u < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		int32_t st = LmSkinnyValidateC(LM_FMT_BF16, &a, any_rows); return st != LM_LAUNCH_OK ? st : LmSkinnyLaunchSplitBf16(&a, s);
	}
}
template<class Format> static inline int32_t LmSkinnyExperts(const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, const uint32_t *re, const uint32_t *rpr, uint32_t pairs, uint32_t top_k, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream s)
{
	LmSkinnyArguments a; memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.route_expert = re; a.route_packed_row = rpr; a.scale = sc;
	a.weight_group_bytes = (uint64_t)n * k * Format::kStoredBits / 8u; a.rows = 1u; a.pairs = pairs; a.top_k = top_k; a.activation_packed = ap; a.input_dimension = k; a.output_dimension = n;
	return LmSkinnyLaunch<Format>(&a, s);
}
template<class Format, uint32_t NPG> static inline int32_t LmSkinnyGroupedExpertsWith(const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t g, uint32_t p, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream s, uint32_t ar = 0u)
{ if constexpr ( !LmSkinnyFormat<Format>::kSupported ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE); else return LmSkinnyGroupedExpertsC(Format::kFormat, w, sc, act, ob, gro, rst, g, p, ap, k, n, s, ar); }
template<class Format> static inline int32_t LmSkinnyGroupedSingleRow(const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t g, uint32_t p, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream s)
{ if constexpr ( !LmSkinnyFormat<Format>::kSupported ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE); else return LmSkinnyGroupedSingleRowC(Format::kFormat, w, sc, act, ob, gro, rst, g, p, ap, k, n, s); }
template<class Format> static inline int32_t LmSkinnyGroupedExperts(const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t g, uint32_t p, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream s, uint32_t ar = 0u)
{ if constexpr ( !LmSkinnyFormat<Format>::kSupported ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE); else return LmSkinnyGroupedExpertsC(Format::kFormat, w, sc, act, ob, gro, rst, g, p, ap, k, n, s, ar); }
template<class Format> static inline int32_t LmSkinnyDenseMulti(const LmSkinnyDenseTarget *t, uint32_t c, const uint16_t *act, uint32_t r, uint32_t k, SparkGpuStream s, uint32_t ar = 0u, uint32_t as = 0u, uint32_t sp = LM_SKINNY_MULTI_MAX, const uint32_t *ss = 0, const uint32_t *sc = 0, const uint32_t *sr = 0, uint32_t sm = 0u)
{ if constexpr ( !LmSkinnyFormat<Format>::kSupported ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE); else return LmSkinnyDenseMultiC(Format::kFormat, t, c, act, r, k, s, ar, as, sp, ss, sc, sr, sm); }


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/dense_rows.h"
#endif

template<class Format>
static inline int32_t LmDenseRows(const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16, float *output_f32,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t row_exact, uint32_t multiprocessors, SparkGpuStream stream)
{ return LmDenseRowsC(Format::kFormat, weight, scale, activation, output_bf16, output_f32, rows, input_dimension, output_dimension, row_exact, multiprocessors, stream); }
#endif

#if defined(NORMSKL2_COUNT) || defined(LM_HAS_NORMSKL2)

template<class Weight, bool ROUND_FIRST = false, bool Dependent = true>
static inline SparkGpuError LmFusedResidualRmsNorm(uint32_t rows, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *residual_bf16, const Weight *weight,
	uint16_t *residual_out_bf16, uint16_t *output_bf16, uint32_t dimension, uint32_t row_stride, float epsilon)
{
	const uint32_t id = std::is_same<Weight, float>::value
		? (ROUND_FIRST ? NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 : NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8)
		: (ROUND_FIRST ? NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 : NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8);
	return LmNormSkl2Launch<Dependent>(id, dim3(rows, 1u, 1u), 256u, 0u, stream,
		input_bf16, residual_bf16, weight, residual_out_bf16, output_bf16, dimension, row_stride, epsilon);
}

template<bool Dependent = true>
static inline SparkGpuError LmBf16RmsNorm(uint32_t rows, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16,
	uint32_t dimension, uint32_t row_stride, float epsilon)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_bf16_rmsnorm_pdl_bf16x8, dim3(rows, 1u, 1u), 256u, 0u, stream,
		input_bf16, weight_bf16, output_bf16, dimension, row_stride, epsilon);
}

template<bool Dependent = true>
static inline SparkGpuError LmLayerNorm(uint32_t rows, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *weight_bf16, const uint16_t *bias_bf16,
	uint16_t *output_bf16, uint32_t dimension, uint32_t row_stride, float epsilon)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_layer_norm_bf16_pdl, dim3(rows, 1u, 1u), 256u, 0u, stream,
		input_bf16, weight_bf16, bias_bf16, output_bf16, dimension, row_stride, epsilon);
}

template<bool Dependent = true>
static inline SparkGpuError LmRmsNormSigmoidGate(uint32_t rows, uint32_t heads, SparkGpuStream stream,
	const uint16_t *input_bf16, const uint16_t *gate_bf16, const float *weight_f32,
	uint16_t *output_bf16, uint32_t dimension, float epsilon)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_rms_norm_sigmoid_gate_f32_pdl, dim3(heads, rows, 1u), 256u, 0u, stream,
		input_bf16, gate_bf16, weight_f32, output_bf16, rows, heads, dimension, epsilon);
}

template<bool Dependent = true>
static inline SparkGpuError LmClampedUpGate(uint32_t rows, SparkGpuStream stream,
	const uint16_t *up_gate_bf16, uint16_t *output_bf16, uint32_t dimension, float limit)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_clamped_up_gate_pdl, dim3(rows, 1u, 1u), 256u, 0u, stream,
		up_gate_bf16, output_bf16, dimension, limit);
}

template<bool Dependent = true>
static inline SparkGpuError LmSituMul(uint32_t blocks, SparkGpuStream stream,
	const uint16_t *gate_up_bf16, uint16_t *output_bf16, uint32_t dimension, uint64_t output_pitch,
	float beta, float linear_beta, uint32_t row_groups)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_situ_mul_pdl, dim3(blocks, 1u, 1u), 256u, 0u, stream,
		gate_up_bf16, output_bf16, dimension, output_pitch, beta, linear_beta, row_groups);
}

template<bool Dependent = true>
static inline SparkGpuError LmOutputGate(uint32_t rows, SparkGpuStream stream,
	uint16_t *output_bf16, const uint16_t *gate_bf16, uint32_t dimension)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_output_gate_pdl_exact_bf16x8, dim3(rows, 1u, 1u), 256u, 0u, stream,
		output_bf16, gate_bf16, dimension);
}

template<bool Dependent = true>
static inline SparkGpuError LmSigmoidRows(uint32_t rows, SparkGpuStream stream,
	const uint16_t *logits_bf16, float *scores, uint32_t width)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_sigmoid_rows_pdl_bf16x8, dim3(rows, 1u, 1u), 256u, 0u, stream,
		logits_bf16, scores, width);
}

template<bool Dependent = true>
static inline SparkGpuError LmMoeFinalize(dim3 grid, SparkGpuStream stream,
	const uint16_t *packed_bf16, const uint32_t *packed_row_of_token_route, const float *route_weight,
	uint16_t *output_bf16, uint32_t tokens, uint32_t top_k, uint32_t dimension)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_moe_finalize_pdl, grid, 256u, 0u, stream,
		packed_bf16, packed_row_of_token_route, route_weight, output_bf16, tokens, top_k, dimension);
}

template<bool Dependent = true>
static inline SparkGpuError LmAddRows(dim3 grid, SparkGpuStream stream,
	const uint16_t *a_bf16, const uint16_t *b_bf16, uint16_t *out_bf16, uint32_t rows, uint32_t dimension)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_add_rows_pdl_bf16x8, grid, 256u, 0u, stream,
		a_bf16, b_bf16, out_bf16, rows, dimension);
}

template<bool Dependent = true>
static inline SparkGpuError LmCopyRows(dim3 grid, SparkGpuStream stream,
	const uint16_t *source_bf16, uint16_t *destination_bf16, uint32_t rows, uint32_t dimension)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_copy_rows_pdl_bf16x8, grid, 256u, 0u, stream,
		source_bf16, destination_bf16, rows, dimension);
}

template<bool Dependent = true>
static inline SparkGpuError LmRankMajorRows(dim3 grid, SparkGpuStream stream,
	const uint16_t *gathered_bf16, uint16_t *rows_bf16, uint32_t rows, uint32_t width, uint32_t ranks, uint32_t first_rank = 0u)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_rank_major_rows_pdl_bf16x8, grid, 256u, 0u, stream,
		gathered_bf16, rows_bf16, rows, width, ranks, first_rank);
}

template<bool Dependent = true>
static inline SparkGpuError LmSliceColumns(dim3 grid, SparkGpuStream stream,
	const uint16_t *source_bf16, uint16_t *target_bf16, uint32_t source_width, uint32_t offset, uint32_t width, uint32_t target_stride = 0u)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_slice_columns_pdl_bf16x8, grid, 256u, 0u, stream,
		source_bf16, target_bf16, source_width, offset, width, target_stride);
}

template<bool Dependent = true>
static inline SparkGpuError LmCopyRowsStrided(dim3 grid, SparkGpuStream stream,
	const uint16_t *source_bf16, uint16_t *destination_bf16, uint32_t rows, uint32_t dimension, uint64_t destination_stride)
{
	return LmNormSkl2Launch<Dependent>(NORMSKL2_lm_copy_rows_strided_pdl_bf16x8, grid, 256u, 0u, stream,
		source_bf16, destination_bf16, rows, dimension, destination_stride);
}

template<class T = uint16_t, bool Dependent = true>
static inline SparkGpuError LmScaleElements(uint32_t blocks, SparkGpuStream stream, T *values, uint64_t elements, float scale)
{
	const uint32_t id = std::is_same<T, float>::value ? NORMSKL2_lm_scale_elements_f32_pdl : NORMSKL2_lm_scale_elements_bf16_pdl;
	return LmNormSkl2Launch<Dependent>(id, dim3(blocks, 1u, 1u), 256u, 0u, stream, values, elements, scale);
}

#endif

#if (defined(NORMSKL2_COUNT) || defined(LM_HAS_NORMSKL2)) && defined(LM_HC_SINKHORN_MIX)

template<uint32_t STREAMS>
struct LmHcSinkhornShape
{
	static constexpr uint32_t kMix = LM_HC_SINKHORN_MIX(STREAMS);
	static constexpr uint32_t kTasks = LM_HC_SINKHORN_TASKS(STREAMS);
	static constexpr uint32_t kPartials = LM_HC_SINKHORN_PARTIALS(STREAMS);
};

#if !defined(LM_HOST_CUDA_PRELUDE)
template<uint32_t STREAMS>
static inline int32_t LmHcSinkhornMixes(const uint16_t *streams, const float *fn, const float *scale, const float *base,
	float *partials, float *pre, float *post, float *comb, uint32_t rows, uint32_t width,
	float rms_epsilon, uint32_t iterations, float epsilon, SparkGpuStream stream)
{
	static_assert(STREAMS == 4u, "SKL2 Sinkhorn supports 4 streams");
	return LmHcSinkhornMixes4C(streams, fn, scale, base, partials, pre, post, comb, rows, width, rms_epsilon, iterations, epsilon, stream);
}

template<uint32_t STREAMS, bool Dependent = true>
static inline SparkGpuError LmHcPostBf16(uint32_t rows, uint32_t blocks_y, SparkGpuStream stream,
	const uint16_t *out_bf16, const uint16_t *snapshot_bf16, const float *post_f32, const float *comb_f32,
	uint16_t *streams_bf16, uint32_t width)
{
	static_assert(STREAMS == 4u, "SKL2 HC post BF16 supports 4 streams");
	return LmHcPostBf16_4C(Dependent ? 1u : 0u, rows, blocks_y, stream, out_bf16, snapshot_bf16, post_f32, comb_f32, streams_bf16, width);
}

template<uint32_t STREAMS, bool Dependent = true>
static inline SparkGpuError LmHcPostF32SourceMajor(uint32_t rows, SparkGpuStream stream,
	const uint16_t *sublayer, const float *post, const float *comb, uint16_t *streams, uint32_t width)
{
	static_assert(STREAMS == 4u, "SKL2 HC post F32 source-major supports 4 streams");
	return LmHcPostF32SourceMajor4C(Dependent ? 1u : 0u, rows, stream, sublayer, post, comb, streams, width);
}
#endif

#endif

#if defined(HEADSKL2_COUNT)

template<bool Dependent = true>
static inline SparkGpuError LmHeadCandidate(uint32_t tiles, uint32_t rows, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, const uint32_t *token_ids,
	float *candidate_score, uint32_t *candidate_token, uint32_t hidden, uint32_t vocabulary)
{
	return LmHeadCandidateC(Dependent ? 1u : 0u, tiles, rows, stream, normed_bf16, head_weight_bf16, token_ids, candidate_score, candidate_token, hidden, vocabulary);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadCommit(uint32_t rows, SparkGpuStream stream,
	const float *candidate_score, const uint32_t *candidate_token, uint32_t tiles,
	uint32_t *token_out, float *score_out)
{
	return LmHeadCommitC(Dependent ? 1u : 0u, rows, stream, candidate_score, candidate_token, tiles, token_out, score_out);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadLogitsRows(uint32_t rows, uint32_t vocabulary, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, float *logits,
	uint32_t hidden, uint32_t logit_stride)
{
	return LmHeadLogitsRowsC(Dependent ? 1u : 0u, rows, vocabulary, stream, normed_bf16, head_weight_bf16, logits, hidden, logit_stride);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadSoftmax(uint32_t rows, SparkGpuStream stream,
	float *logits, uint32_t vocabulary, float temperature)
{
	return LmHeadSoftmaxC(Dependent ? 1u : 0u, rows, stream, logits, vocabulary, temperature);
}

#elif defined(LM_HOST_CUDA_PRELUDE) && defined(LM_HAS_NORMSKL2)

template<bool Dependent = true>
static inline SparkGpuError LmHeadCandidate(uint32_t tiles, uint32_t rows, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, const uint32_t *token_ids,
	float *candidate_score, uint32_t *candidate_token, uint32_t hidden, uint32_t vocabulary)
{
	return NormSkl2_head_candidate_256_1024_pdl_bf16(tiles, rows, 1u, 0u, Dependent ? 1u : 0u, stream,
		normed_bf16, head_weight_bf16, token_ids, candidate_score, candidate_token, rows, hidden, vocabulary);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadCommit(uint32_t rows, SparkGpuStream stream,
	const float *candidate_score, const uint32_t *candidate_token, uint32_t tiles,
	uint32_t *token_out, float *score_out)
{
	return NormSkl2_head_commit_argmax_pdl_f32(rows, 1u, 1u, 0u, Dependent ? 1u : 0u, stream,
		candidate_score, candidate_token, tiles, token_out, score_out, rows);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadLogitsRows(uint32_t rows, uint32_t vocabulary, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, float *logits,
	uint32_t hidden, uint32_t logit_stride)
{
	return NormSkl2_head_logits_rows_pdl_bf16((vocabulary + 127u) / 128u, rows, 1u, 0u, Dependent ? 1u : 0u, stream,
		normed_bf16, head_weight_bf16, logits, rows, hidden, vocabulary, logit_stride);
}

template<bool Dependent = true>
static inline SparkGpuError LmHeadSoftmax(uint32_t rows, SparkGpuStream stream,
	float *logits, uint32_t vocabulary, float temperature)
{
	return NormSkl2_head_softmax_pdl_f32(rows, 1u, 1u, 0u, Dependent ? 1u : 0u, stream,
		logits, rows, vocabulary, temperature);
}

#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/sample.h"
#endif

static inline SparkGpuError LmSampleRowsLaunch(const LmSampleVocab &vocab, const LmSampleRows &rows, uint32_t threads, SparkGpuStream stream)
{
	return LmSampleRowsLaunchPtr(&vocab, &rows, threads, stream);
}

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/stage_head.h"
#endif

static inline int32_t LmStageHeadSlice(const LmStageHeadRows &head, uint32_t rows, SparkGpuStream stream)
{ return LmStageHeadSlicePtr(&head, rows, stream); }
#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/attn.h"
#endif

template<class Geometry, uint32_t THREADS, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmAttentionDecodeLaunch(
	const uint16_t *query_bf16, LmKvView cache, const uint32_t *sequence_of_row, const uint32_t *context_length,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t heads, float qk_scale,
	uint16_t *output_bf16, uint32_t rows, const uint32_t *row_position, const uint32_t *fork_positions,
	const uint32_t *slot_offsets, SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u, "shared decode attention serves 512+64 latent+rope");
	(void)THREADS;
	return LmAttentionDecodeLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes,
		query_bf16, cache, sequence_of_row, context_length, selected_positions, selected_count, heads, qk_scale,
		output_bf16, rows, row_position, fork_positions, slot_offsets, stream);
}


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/attn_prefill.h"
#endif

template<uint32_t DIM, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static constexpr uint32_t LmPrefillAttnSharedBytes(void)
{
	return 2u * LM_PREFILL_ATTN_TILE * DIM * 2u + 2u * QUERIES * LM_PREFILL_ATTN_PARTIAL_STRIDE * 4u
		+ QUERIES * LM_PREFILL_ATTN_WEIGHT_STRIDE * 2u + 3u * QUERIES * 4u
		+ 2u * LM_PREFILL_ATTN_TILE * 8u + 2u * LM_PREFILL_ATTN_TILE * 4u;
}

template<uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline uint64_t LmPrefillSparseUnionEntries(uint32_t table_blocks, uint32_t heads, uint32_t selected_count)
{
	return LmPrefillSparseUnionEntriesC(QUERIES, table_blocks, heads, selected_count);
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<uint32_t ROWS_PER_BLOCK, uint32_t SELECTED>
static inline SparkGpuError LmPrefillSparseUnionLaunch(uint32_t blocks, const uint32_t *selected, const uint32_t *row_position, uint32_t rows, const uint32_t *block_table, uint32_t union_capacity, uint32_t *union_positions, uint8_t *union_masks, uint32_t *union_counts, SparkGpuStream stream)
{
	return LmPrefillSparseUnionLaunchC(ROWS_PER_BLOCK, SELECTED, blocks, selected, row_position, rows, block_table, union_capacity, union_positions, union_masks, union_counts, stream);
}

template<uint32_t HEADS, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmPrefillBlockTableLaunch(LmKvView cache, const uint32_t *sequence_of_row, uint32_t rows, uint32_t *block_table, uint32_t table_blocks, uint32_t *segment_ends, uint32_t segment_capacity, SparkGpuStream stream)
{
	static_assert(QUERIES % HEADS == 0u && (QUERIES / HEADS) < (1u << (32u - LM_PREFILL_ATTN_COUNT_SHIFT)), "a block's row count fits its table entry");
	return LmPrefillBlockTableLaunchC(HEADS, QUERIES, cache, sequence_of_row, rows, block_table, table_blocks, segment_ends, segment_capacity, stream);
}

template<class Geometry, uint32_t LATENT, uint32_t ROPE, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmLatentAttentionPrefillLaunch(const uint16_t *query_latent_bf16, const uint16_t *query_rope_bf16, LmKvView cache, const uint32_t *sequence_of_row, const uint32_t *row_position, uint32_t heads, float qk_scale, uint16_t *output_bf16, uint32_t rows, const uint32_t *block_table, uint32_t table_blocks, SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u && (QUERIES == 16u || QUERIES == 32u), "shared prefill attention serves 512+64 latent+rope");
	return LmLatentAttentionPrefillLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, QUERIES,
		query_latent_bf16, query_rope_bf16, cache, sequence_of_row, row_position, heads, qk_scale, output_bf16, rows, block_table, table_blocks, stream);
}

template<class Geometry, uint32_t LATENT, uint32_t ROPE, uint32_t SELECTED, uint32_t QUERIES = LM_PREFILL_ATTN_QUERIES>
static inline SparkGpuError LmLatentAttentionSparsePrefillLaunch(const uint16_t *query_latent_bf16, const uint16_t *query_rope_bf16, LmKvView cache, const uint32_t *sequence_of_row, const uint32_t *row_position, uint32_t heads, float qk_scale, uint16_t *output_bf16, uint32_t rows, const uint32_t *block_table, uint32_t table_blocks, const uint32_t *selected_positions, uint32_t selected_count, uint32_t *union_positions, uint8_t *union_masks, uint32_t *union_counts, uint64_t union_entries, SparkGpuStream stream)
{
	static_assert(LATENT == 512u && ROPE == 64u && (QUERIES == 16u || QUERIES == 32u), "shared sparse prefill attention serves 512+64 latent+rope");
	return LmLatentAttentionSparsePrefillLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, SELECTED, QUERIES,
		query_latent_bf16, query_rope_bf16, cache, sequence_of_row, row_position, heads, qk_scale, output_bf16, rows, block_table, table_blocks,
		selected_positions, selected_count, union_positions, union_masks, union_counts, union_entries, stream);
}
#endif
#endif

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/attn_shard.h"
#endif

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardPartialHeadsLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, uint32_t total_heads, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t record_heads, uint32_t record_copies, uint32_t rows, SparkGpuStream stream, const uint32_t *split_positions = 0, const uint32_t *split_offsets = 0, uint32_t heads_per_block_limit = 4u, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	static_assert(LATENT == 512u && (ROPE == 64u || ROPE == 0u), "shared latent shard partial serves 512+(0|64)");
	return LmLatentShardPartialHeadsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, total_heads, sequence_of_row, context_length, row_position, selected_positions, selected_count,
		dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies, rows, stream, split_positions, split_offsets, heads_per_block_limit, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardPartialLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	return LmLatentShardPartialHeadsLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, query_rank_stride, heads_per_rank,
		heads_per_rank * cache.shard.degree, sequence_of_row, context_length, row_position, selected_positions, selected_count,
		dense_limit, qk_scale, partials, partial_rank_stride, heads_per_rank, 1u, rows, stream, (const uint32_t *)0, (const uint32_t *)0,
		4u, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardPartialOwnHeadsLaunch(Pages cache, const uint16_t *query_bf16, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *partials, uint32_t rows, SparkGpuStream stream)
{
	return LmLatentShardPartialHeadsLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, (uint64_t)rows * heads_per_rank * (LATENT + ROPE),
		heads_per_rank, heads_per_rank, sequence_of_row, context_length, row_position, selected_positions, selected_count, dense_limit,
		qk_scale, partials, (uint64_t)rows * heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(LATENT), heads_per_rank, 1u, rows, stream);
}

template<uint32_t LATENT>
static inline SparkGpuError LmLatentShardFoldLaunch(const float *partials, uint64_t source_stride, uint32_t sources, uint32_t heads_per_rank, float *running, uint32_t rows, uint32_t first, SparkGpuStream stream)
{
	return LmLatentShardFoldLaunchC(LATENT, partials, source_stride, sources, heads_per_rank, running, rows, first, stream);
}

template<uint32_t LATENT>
static inline SparkGpuError LmLatentShardMergeLaunch(const float *partials, uint64_t source_stride, uint32_t sources, uint32_t heads_per_rank, uint16_t *output_bf16, uint32_t rows, SparkGpuStream stream, const float *sinks = 0)
{
	return LmLatentShardMergeLaunchC(LATENT, partials, source_stride, sources, heads_per_rank, output_bf16, rows, stream, sinks);
}

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/attn_shard_prefill.h"
#endif

static inline LmLatentShardSelection LmLatentShardDense(uint32_t heads_per_rank, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	return LmLatentShardDenseC(heads_per_rank, fork_positions, slot_offsets);
}

template<uint32_t DIM>
static constexpr uint32_t LmLatentShardPrefillSharedBytes(void) { return LmLatentShardPrefillSharedBytesC(DIM); }

template<class Geometry, uint32_t LATENT, uint32_t ROPE>
static constexpr bool LmLatentShardTensorFits(void)
{
	return (LATENT + ROPE) % 64u == 0u && LATENT % (LM_PREFILL_ATTN_WARPS * 16u) == 0u && Geometry::kSlotBytes >= (LATENT + ROPE) * 2u &&
		LmLatentShardPrefillSharedBytes<LATENT + ROPE>() <= LM_PREFILL_ATTN_SHARED_LIMIT;
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE, uint32_t ROWS>
static inline SparkGpuError LmLatentShardPrefillRowsLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, uint32_t total_heads, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t rows, uint32_t split_count, uint64_t split_stride, SparkGpuStream stream, LmLatentShardSelection selection)
{
	static_assert(LATENT == 512u && (ROPE == 64u || ROPE == 0u), "shared latent shard prefill serves 512+(0|64)");
	return LmLatentShardPrefillRowsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, ROWS, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, total_heads, sequence_of_row, context_length, row_position, qk_scale, partials, partial_rank_stride, rows, split_count, split_stride, stream, selection);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardSplitLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *split_partials, uint64_t split_capacity_floats, float *partials, uint64_t partial_rank_stride, uint32_t rows, uint32_t splits, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	return LmLatentShardSplitLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale, split_partials, split_capacity_floats, partials, partial_rank_stride, rows, splits, stream, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardDecodeLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *split_partials, uint64_t split_capacity_floats, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream)
{
	return LmLatentShardDecodeLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale, split_partials, split_capacity_floats, partials, partial_rank_stride, rows, stream);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardPrefillLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream)
{
	if ( (heads_per_rank * cache.shard.degree) % LM_LATENT_SHARD_QUERIES != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return LmLatentShardPrefillRowsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, 1u, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, heads_per_rank * cache.shard.degree, sequence_of_row, context_length, row_position, qk_scale, partials, partial_rank_stride, rows, 1u, 0u, stream, LmLatentShardDenseC(heads_per_rank, 0, 0));
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentGatherPrefillLaunch(Pages cache, const uint16_t *query_bf16, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *partials, uint32_t rows, SparkGpuStream stream)
{
	return LmLatentGatherPrefillLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale, partials, rows, stream);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardAttendHeadsLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, uint32_t total_heads, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t record_heads, uint32_t record_copies, uint32_t rows, SparkGpuStream stream, const uint32_t *split_positions = 0, const uint32_t *split_offsets = 0, uint32_t heads_per_block_limit = 4u, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	static_assert(LmLatentShardTensorFits<Geometry, LATENT, ROPE>(), "shard prefill attention runs on the tensor-core kernel");
	return LmLatentShardAttendHeadsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, total_heads, sequence_of_row, context_length, row_position, selected_positions, selected_count,
		dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies, rows, stream, split_positions, split_offsets, heads_per_block_limit, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardAttendCoopLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *coop_partials, uint64_t coop_capacity_floats, uint32_t *coop_done, uint32_t coop_done_entries, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0, uint32_t coop_chunk_tiles = LM_LATENT_SHARD_COOP_CHUNK_TILES)
{
	return LmLatentShardAttendCoopLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, selected_positions, selected_count, dense_limit, qk_scale,
		coop_partials, coop_capacity_floats, coop_done, coop_done_entries, partials, partial_rank_stride, rows, stream, fork_positions, slot_offsets, coop_chunk_tiles);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardAttendLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	return LmLatentShardAttendHeadsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, heads_per_rank * cache.shard.degree, sequence_of_row, context_length, row_position, selected_positions, selected_count,
		dense_limit, qk_scale, partials, partial_rank_stride, heads_per_rank, 1u, rows, stream, 0, 0, 4u, fork_positions, slot_offsets);
}
#endif


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/gqa_shard.h"
#endif

template<uint32_t HEAD_DIM> static constexpr uint32_t LmGqaShardTiledTile(void) { return LmGqaShardTiledTileC(HEAD_DIM); }
template<uint32_t VALUE_DIM> static constexpr uint32_t LmGqaShardTiledValuePart(void) { return LmGqaShardTiledValuePartC(VALUE_DIM); }
template<uint32_t HEAD_DIM, uint32_t VALUE_DIM, uint32_t GROUP_WARPS>
static constexpr uint32_t LmGqaShardTiledSharedFor(uint32_t block_warps, bool single_row = false) { return LmGqaShardTiledSharedForC(HEAD_DIM, VALUE_DIM, GROUP_WARPS, block_warps, single_row ? 1u : 0u); }
template<uint32_t HEAD_DIM, uint32_t VALUE_DIM> static constexpr uint32_t LmGqaShardTiledValueGroups(void) { return LmGqaShardTiledValueGroupsC(HEAD_DIM, VALUE_DIM); }
template<uint32_t HEAD_DIM, uint32_t VALUE_DIM> static constexpr bool LmGqaShardTiledFits(void) { return LmGqaShardTiledFitsC(HEAD_DIM, VALUE_DIM); }
template<uint32_t HEAD_DIM, uint32_t VALUE_DIM, uint32_t BLOCK_WARPS = LM_GQA_SHARD_TILED_WARPS, bool SINGLE_ROW = false>
static constexpr uint32_t LmGqaShardTiledSharedBytes(void) { return LmGqaShardTiledSharedForC(HEAD_DIM, VALUE_DIM, LmGqaShardTiledValueGroupsC(HEAD_DIM, VALUE_DIM), BLOCK_WARPS, SINGLE_ROW ? 1u : 0u); }

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<class Geometry, class Pages, uint32_t KV_HEADS, uint32_t HEAD_DIM, uint32_t VALUE_DIM>
static inline SparkGpuError LmGqaShardPartialLaunch(Pages cache, const uint16_t *query_bf16, uint32_t heads, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *send, uint64_t destination_stride, uint32_t rows, SparkGpuStream stream, const uint32_t *block_mask = 0, uint32_t mask_words = 0u, uint32_t block_tokens = 1u, uint32_t window = 0u, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	static_assert(LmGqaShardTiledFits<HEAD_DIM, VALUE_DIM>(), "shared GQA shard partial serves (128,128), (192,128), (256,256), (512,512)");
	return LmGqaShardPartialLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, KV_HEADS, HEAD_DIM, VALUE_DIM,
		LmKvToAnyView(cache), query_bf16, heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride,
		rows, stream, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets);
}

template<uint32_t VALUE_DIM>
static inline SparkGpuError LmGqaShardMergeLaunch(const float *received, uint64_t source_stride, uint32_t sources, uint32_t heads, uint32_t rank, uint16_t *output_bf16, uint32_t rows, SparkGpuStream stream, const float *sinks = 0)
{
	return LmGqaShardMergeLaunchC(VALUE_DIM, received, source_stride, sources, heads, rank, output_bf16, rows, stream, sinks);
}
#endif


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/linear_attn.h"
#endif

#ifndef LM_CAUSAL_CONV_STREAMS_TPL_DEFINED
#define LM_CAUSAL_CONV_STREAMS_TPL_DEFINED 1
template<class Weight>
struct LmCausalConvStreams
{
	uint16_t *window[LM_CAUSAL_CONV_STREAMS];
	const uint16_t *input_bf16[LM_CAUSAL_CONV_STREAMS];
	const Weight *weight[LM_CAUSAL_CONV_STREAMS];
	uint16_t *output_bf16[LM_CAUSAL_CONV_STREAMS];
	uint32_t channels[LM_CAUSAL_CONV_STREAMS];
};
#endif

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<uint32_t REDUCE_THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float, uint32_t COL_SLICE = VALUE_DIM>
static inline SparkGpuError LmDeltaRuleChunkDispatch(uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule chunk serves 128x128 fp32 state");
	(void)REDUCE_THREADS;
	return LmDeltaRuleChunkDispatchC(VALUE_DIM, COL_SLICE, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream);
}

template<uint32_t REDUCE_THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleChunkLaunch(uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule chunk serves 128x128 fp32 state");
	(void)REDUCE_THREADS;
	return LmDeltaRuleChunkLaunchC(VALUE_DIM, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream);
}

template<uint32_t THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleColumnLaunch(uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream, const uint32_t *state_loads = 0, const uint32_t *state_saves = 0, float *snapshots = 0)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule column serves 128x128 fp32 state");
	(void)THREADS;
	return LmDeltaRuleColumnLaunchC(VALUE_DIM, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream, state_loads, state_saves, snapshots);
}

template<uint32_t THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleLaunch(uint32_t rows, uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream, const uint32_t *state_loads = 0, const uint32_t *state_saves = 0, float *snapshots = 0)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule serves 128x128 fp32 state");
	(void)THREADS;
	return LmDeltaRuleLaunchC(VALUE_DIM, rows, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream, state_loads, state_saves, snapshots);
}

template<uint32_t KERNEL, uint32_t ACTIVATION, class Weight, uint32_t DILATION = 1u>
static inline SparkGpuError LmCausalConvLaunch(uint16_t *window, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *input_bf16, const Weight *weight, uint16_t *output_bf16, uint32_t channels, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, uint32_t rows, SparkGpuStream stream, const uint32_t *parent_rows = 0)
{
	return LmCausalConvLaunchC(KERNEL, ACTIVATION, sizeof(Weight) == sizeof(float) ? 1u : 0u, DILATION, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices, rows, stream, parent_rows);
}

template<uint32_t KERNEL, uint32_t ACTIVATION, class Weight>
static inline SparkGpuError LmCausalConvStreamsLaunch(const LmCausalConvStreams<Weight> &streams, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, uint32_t rows, SparkGpuStream stream, const uint32_t *parent_rows = 0)
{
	LmCausalConvStreamsC cs;
	for ( uint32_t i = 0u; i < LM_CAUSAL_CONV_STREAMS; ++i )
	{
		cs.window[i] = streams.window[i];
		cs.input_bf16[i] = streams.input_bf16[i];
		cs.weight[i] = streams.weight[i];
		cs.output_bf16[i] = streams.output_bf16[i];
		cs.channels[i] = streams.channels[i];
	}
	return LmCausalConvStreamsLaunchC(KERNEL, ACTIVATION, sizeof(Weight) == sizeof(float) ? 1u : 0u, &cs, state_index, sequence_row_begin, sequence_row_count, sequences, commit, sequence_row_indices, rows, stream, parent_rows);
}
#endif


#endif
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH) && !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/topk.h"
#endif

template<uint32_t THREADS, uint32_t K, bool RENORMALISE = false, uint32_t GROUPS = 1u, uint32_t TOP_GROUPS = 1u, uint32_t SCORE_TRANSFORM = LM_TOPK_SCORE_IDENTITY>
static inline SparkGpuError LmTopkSmallLaunch(uint32_t rows, const float *scores, uint32_t n, uint32_t *out_indices, float *out_values, const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{ (void)THREADS; return LmTopkSmallLaunchC(rows, scores, n, K, RENORMALISE ? 1u : 0u, GROUPS, TOP_GROUPS, SCORE_TRANSFORM, out_indices, out_values, selection_bias, logits_bf16, mixture_scale, fault, stream); }
#endif

#if !defined(LM_HOST_CUDA_PRELUDE) || defined(ROUTE_HOST_SKL2_EMU_TOPK_GUARD)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/topk_exact.h"
#endif

#if defined(LM_HOST_CUDA_PRELUDE)
template<uint32_t THREADS>
static inline void LmTopkExactKernel(const float *scores, uint32_t n, uint32_t k, uint32_t *out_indices,
	const uint32_t *sequence_of_row = 0, const uint32_t *context_length = 0, const uint32_t *row_position = 0,
	uint32_t dense_limit = 0u, uint32_t pool_stride = 1u)
{
	if ( threadIdx.x == 0u )
		RouteHostTopkExactRow(scores + (uint64_t)blockIdx.x * n, n, k, out_indices + (uint64_t)blockIdx.x * k,
			sequence_of_row, context_length, row_position, dense_limit, pool_stride, blockIdx.x);
}
#endif

template<uint32_t THREADS>
static inline SparkGpuError LmTopkExactRowsLaunch(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t *out_indices, SparkGpuStream stream, const uint32_t *sequence_of_row = 0, const uint32_t *context_length = 0, const uint32_t *row_position = 0, uint32_t dense_limit = 0u, uint32_t pool_stride = 1u)
{
	(void)THREADS;
	return LmTopkExactRowsLaunchC(scores, rows, n, k, out_indices, stream, sequence_of_row, context_length, row_position, dense_limit, pool_stride);
}

template<uint32_t THREADS>
static inline SparkGpuError LmTopkExactLaunch(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t chunk, uint32_t chunked_rows, float *scratch_values, uint32_t *scratch_positions, uint64_t scratch_entries, uint32_t *out_indices, SparkGpuStream stream, const uint32_t *sequence_of_row = 0, const uint32_t *context_length = 0, const uint32_t *row_position = 0, uint32_t dense_limit = 0u, uint32_t pool_stride = 1u)
{
	(void)THREADS;
	return LmTopkExactLaunchC(scores, rows, n, k, chunk, chunked_rows, scratch_values, scratch_positions, scratch_entries, out_indices, stream, sequence_of_row, context_length, row_position, dense_limit, pool_stride);
}
#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/topk_group.h"
#endif

template<uint32_t THREADS, uint32_t EXPERTS, uint32_t GROUPS, uint32_t TOPK_GROUPS, uint32_t TOPK>
static inline SparkGpuError LmTopkGroupLimitedLaunch(uint32_t rows, const float *logits, const float *selection_bias, uint32_t *out_indices,
	float *out_values, float scale, uint32_t *fault, SparkGpuStream stream)
{
	static_assert(EXPERTS % GROUPS == 0u && EXPERTS / GROUPS >= 2u && TOPK_GROUPS <= GROUPS && TOPK <= TOPK_GROUPS * (EXPERTS / GROUPS) &&
		THREADS % 32u == 0u && GROUPS <= THREADS, "groups tile the experts and every pick has a candidate");
	return LmTopkGroupLimitedLaunchC(rows, EXPERTS, GROUPS, TOPK_GROUPS, TOPK, logits, selection_bias, out_indices, out_values, scale, fault, stream);
}
#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/topk_warp.h"
#endif

template<uint32_t THREADS, uint32_t K, bool RENORMALISE, uint32_t SCORE_TRANSFORM>
static inline SparkGpuError LmTopkRouteLaunch(uint32_t rows, const float *scores, uint32_t n, uint32_t *out_indices, float *out_values, const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{ (void)THREADS; return LmTopkRouteLaunchC(rows, K, RENORMALISE ? 1u : 0u, SCORE_TRANSFORM, scores, n, out_indices, out_values, selection_bias, logits_bf16, mixture_scale, fault, stream); }


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/index_score.h"
#endif

static inline LmKvShardView LmIndexScoreToShardView(const LmKvView &view) { LmKvShardView out = { view, { 1u, 0u, 1u } }; return out; }
static inline LmKvShardView LmIndexScoreToShardView(const LmKvShardView &view) { return view; }
static inline LmKvShardView LmIndexScoreToShardView(const LmIndexScorePackedView &view) { LmKvShardView out = { view.pages, view.shard }; return out; }

template<class Pages> static constexpr uint32_t LmIndexScoreStagedView(void) { return 0u; }
template<> constexpr uint32_t LmIndexScoreStagedView<LmIndexScorePackedView>(void) { return 1u; }

template<uint32_t INDEX_DIM>
static inline SparkGpuError LmIndexKeysFp8Launch(const uint16_t *keys_bf16, uint32_t count, uint8_t *keys_fp8, float *key_scales, SparkGpuStream stream)
{
	static_assert(INDEX_DIM % (4u * LM_WARP_LANES) == 0u, "whole four-byte groups a lane");
	return LmIndexKeysFp8LaunchC(INDEX_DIM, keys_bf16, count, keys_fp8, key_scales, stream);
}

template<uint32_t INDEX_HEADS, uint32_t INDEX_DIM>
static inline SparkGpuError LmIndexQueryFp8Launch(const uint16_t *query_bf16, const uint16_t *head_weight_bf16, uint32_t rows, float weight_scale, uint8_t *query_fp8, float *head_weight, SparkGpuStream stream)
{
	static_assert(INDEX_DIM % (4u * LM_WARP_LANES) == 0u, "whole four-byte groups a lane");
	return LmIndexQueryFp8LaunchC(INDEX_HEADS, INDEX_DIM, query_bf16, head_weight_bf16, rows, weight_scale, query_fp8, head_weight, stream);
}

template<uint32_t INDEX_HEADS, uint32_t INDEX_DIM>
static inline SparkGpuError LmWeightedSparseScoreFp8Launch(const uint8_t *query_fp8, const float *head_weight, LmIndexScoreFp8Keys keys, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t rows, uint32_t score_stride, float *scores, SparkGpuStream stream)
{
	static_assert(INDEX_HEADS % 16u == 0u && INDEX_DIM % 16u == 0u, "whole 16-wide tiles");
	return LmWeightedSparseScoreFp8LaunchC(INDEX_HEADS, INDEX_DIM, query_fp8, head_weight, keys, sequence_of_row, context_length, row_position, rows, score_stride, scores, stream);
}

template<class Geometry, uint32_t INDEX_HEADS, uint32_t INDEX_DIM, class Pages, bool ROUND_BF16 = false, class Weight = uint16_t>
static inline SparkGpuError LmWeightedSparseScoreLaunch(const uint16_t *index_query_bf16, const Weight *head_weight, Pages index_view, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t rows, uint32_t score_stride, float qk_scale, float *scores, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0, uint32_t dense_limit = 0u)
{
	static_assert(INDEX_HEADS % 16u == 0u && INDEX_DIM % 16u == 0u, "whole 16-wide tiles");
	const uint8_t *packed = 0;
	if constexpr ( LmIndexScoreStagedView<Pages>() != 0u )
		packed = index_view.keys;
	return LmWeightedSparseScoreLaunchC(Geometry::kPageSlots, Geometry::kSlotBytes, INDEX_HEADS, INDEX_DIM,
		ROUND_BF16 ? 1u : 0u, std::is_same<Weight, float>::value ? 1u : 0u, packed, LmIndexScoreToShardView(index_view),
		index_query_bf16, head_weight, sequence_of_row, context_length, row_position, rows, score_stride, qk_scale, scores,
		stream, fork_positions, slot_offsets, dense_limit);
}

#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/index_select.h"
#endif

template<uint32_t THREADS>
static inline SparkGpuError LmIndexSelectLocalLaunch(SparkKvShard shard, const float *scores, uint32_t score_stride, const uint32_t *sequence_of_row,
	const uint32_t *context_length, const uint32_t *row_position, uint32_t keep, uint32_t dense_limit, uint32_t rows, uint2 *candidates, LmFrameError *error,
	SparkGpuStream stream)
{
	(void)THREADS;
	return LmIndexSelectLocalLaunchC(shard, scores, score_stride, sequence_of_row, context_length, row_position, keep, dense_limit, rows, candidates, error, stream);
}

template<uint32_t THREADS>
static inline SparkGpuError LmIndexSelectMergeLaunch(const uint2 *gathered, uint64_t rank_stride_candidates, SparkKvShard shard, uint32_t keep,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t k, uint32_t dense_limit, uint32_t rows,
	uint32_t row_words, uint32_t *bitmaps, uint32_t *selected, LmFrameError *error, SparkGpuStream stream)
{
	(void)THREADS;
	return LmIndexSelectMergeLaunchC(gathered, rank_stride_candidates, shard, keep, sequence_of_row, context_length, row_position, k, dense_limit, rows, row_words, bitmaps, selected, error, stream);
}
#endif

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/index_shard.h"
#endif

template<uint32_t THREADS>
static inline SparkGpuError LmIndexShardCandidatePackLaunch(SparkKvShard shard, const float *local_scores, uint32_t score_stride, const uint32_t *local_selected, uint32_t keep, uint32_t rows, uint2 *candidates, SparkGpuStream stream)
{
	(void)THREADS;
	return LmIndexShardCandidatePackLaunchC(shard, local_scores, score_stride, local_selected, keep, rows, candidates, stream);
}

template<uint32_t THREADS>
static inline SparkGpuError LmIndexShardCandidateScatterLaunch(const uint2 *gathered, uint64_t rank_stride_candidates, uint32_t degree, uint32_t keep, uint32_t rows, uint32_t score_stride, float *scores, SparkGpuStream stream)
{
	(void)THREADS;
	return LmIndexShardCandidateScatterLaunchC(gathered, rank_stride_candidates, degree, keep, rows, score_stride, scores, stream);
}

template<uint32_t THREADS, uint32_t CAPACITY>
static inline SparkGpuError LmIndexShardCandidateTopkLaunch(const uint2 *gathered, uint64_t rank_stride_candidates, uint32_t degree, uint32_t keep, uint32_t rows, uint32_t positions, uint32_t k, uint32_t fill, uint32_t *selected, SparkGpuStream stream)
{
	static_assert((CAPACITY & (CAPACITY - 1u)) == 0u, "the position sort needs a power-of-two capacity");
	(void)THREADS;
	return LmIndexShardCandidateTopkLaunchC(CAPACITY, gathered, rank_stride_candidates, degree, keep, rows, positions, k, fill, selected, stream);
}
#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/route.h"
#endif

template<uint32_t THREADS, uint32_t EXPERTS>
static inline int32_t LmRouteBuild(const uint32_t *re, uint32_t rows, uint32_t pr, uint32_t top_k, uint32_t *gro, uint32_t *rpr,
	uint32_t *rst, uint32_t odu, uint32_t odd, uint32_t tnu, uint32_t tnd, uint32_t *tpu, uint32_t *tpd, SparkGpuStream s)
{ (void)THREADS; return LmRouteBuildC(EXPERTS, re, rows, pr, top_k, gro, rpr, rst, odu, odd, tnu, tnd, tpu, tpd, s); }

template<uint32_t THREADS, uint32_t EXPERTS>
static inline int32_t LmRouteBuild(const uint32_t *re, uint32_t rows, uint32_t pr, uint32_t top_k, uint32_t *gro, uint32_t *rpr,
	uint32_t *rst, uint32_t odu, uint32_t odd, uint32_t tn, uint32_t *tpu, uint32_t *tpd, SparkGpuStream s)
{ (void)THREADS; return LmRouteBuildC(EXPERTS, re, rows, pr, top_k, gro, rpr, rst, odu, odd, tn, tn, tpu, tpd, s); }


#endif
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH) && !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/moe_local.h"
#endif

template<uint32_t THREADS, uint32_t WIDTH>
static inline SparkGpuError LmRouterSoftmaxLaunch(const uint16_t *logits, float *probs, uint32_t rows, SparkGpuStream stream)
{ (void)THREADS; return LmRouterSoftmaxLaunchC(logits, probs, rows, WIDTH, stream); }
#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/moe_experts.h"
#endif

template<class Format> static inline int32_t LmLocalExpertsUp(const LmLocalExpertRoutes &r, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *out, uint32_t k, uint32_t n, SparkGpuStream s, uint32_t ex = 0u)
{ return LmLocalExpertsUpC(Format::kFormat, &r, w, sc, act, out, k, n, s, ex); }
template<class Format> static inline int32_t LmLocalExpertsDown(const LmLocalExpertRoutes &r, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *out, uint32_t k, uint32_t n, SparkGpuStream s, uint32_t ex = 0u)
{ return LmLocalExpertsDownC(Format::kFormat, &r, w, sc, act, out, k, n, s, ex); }
#endif

#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/project.h"
#endif

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u, uint32_t OUT_HEAD_STRIDE = OUT_DIM>
static inline SparkGpuError LmPerHeadProjectRowsLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	static_assert(INPUT_OFFSET + IN_DIM <= INPUT_HEAD_DIM, "per-head input slice exceeds its source head");
	(void)THREADS;
	return LmPerHeadProjectRowsLaunchC(IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_HEAD_STRIDE, input_bf16, weight_bf16, output_bf16, heads, rows, stream);
}

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u>
static inline SparkGpuError LmPerHeadProjectSplitLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	return LmPerHeadProjectRowsLaunchC(IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_DIM, input_bf16, weight_bf16, output_bf16, heads, rows, stream);
}


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "inference/kernels/project_chain.h"
#endif

template<uint32_t THREADS, uint32_t IN_DIM, uint32_t OUT_DIM, uint32_t INPUT_HEAD_DIM = IN_DIM, uint32_t INPUT_OFFSET = 0u, uint32_t OUT_HEAD_STRIDE = OUT_DIM>
static inline SparkGpuError LmPerHeadProjectChainLaunch(const uint16_t *input_bf16, const uint16_t *weight_bf16, uint16_t *output_bf16, uint32_t heads, uint32_t rows, SparkGpuStream stream,
	uint32_t row_exact = 0u, uint32_t force_mma = 0u)
{
	static_assert(INPUT_OFFSET + IN_DIM <= INPUT_HEAD_DIM, "per-head input slice exceeds its source head");
	(void)THREADS;
	return LmPerHeadProjectChainLaunchC(IN_DIM, OUT_DIM, INPUT_HEAD_DIM, INPUT_OFFSET, OUT_HEAD_STRIDE, input_bf16, weight_bf16, output_bf16, heads, rows, stream, row_exact, force_mma);
}


#endif
#if !defined(LM_HOST_CUDA_PRELUDE)
#if !defined(LM_LEGACY_CPP_SHIMS_ONLY_INCLUDED)
#include "runtime/gemm.h"
#endif

template<class FormatA, class FormatB, uint32_t TILE_N, uint32_t TILE_K, uint32_t STAGES, uint32_t WARPS, bool INDIRECT_A = false, uint32_t ACTIVATION_CODEC = SPARK_ACTIVATION_CODEC_NONE, bool INTERLEAVED_B = false>
static inline int32_t LmGemmLaunchAsymmetric(LmGemmArguments *a, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, bool grp, SparkGpuStream s)
{ (void)WARPS; return LmGemmLaunchAsymmetricC(FormatA::kFormat, FormatB::kFormat, TILE_N, TILE_K, STAGES, INDIRECT_A ? 1u : 0u, ACTIVATION_CODEC, INTERLEAVED_B ? 1u : 0u, a, act, w, pr, tok, top_k, g, k, n, sms, grp ? 1u : 0u, s); }

template<class W, uint32_t TN, uint32_t ST, uint32_t WP, uint32_t AC = SPARK_ACTIVATION_CODEC_NONE>
static inline int32_t LmGemmWeightOnlyLaunch(LmGemmArguments *a, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, bool grp, SparkGpuStream s)
{ (void)WP; return LmGemmWeightOnlyLaunchModeC(W::kFormat, TN, ST, 0u, AC, a, act, w, pr, tok, top_k, g, k, n, sms, grp ? 1u : 0u, s); }

template<class W, uint32_t TN, uint32_t ST, uint32_t WP, uint32_t AC = SPARK_ACTIVATION_CODEC_NONE>
static inline int32_t LmGemmWeightOnlyIndirectLaunch(LmGemmArguments *a, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, SparkGpuStream s)
{ (void)WP; return LmGemmWeightOnlyLaunchModeC(W::kFormat, TN, ST, 1u, AC, a, act, w, pr, tok, top_k, g, k, n, sms, 1u, s); }

template<class W, uint32_t TN, uint32_t ST, uint32_t WP, uint32_t TK = 128u>
static inline int32_t LmGemmWeightOnlyInterleavedLaunch(LmGemmArguments *a, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, bool grp, SparkGpuStream s)
{ (void)WP; return LmGemmLaunchAsymmetricC(LM_FMT_BF16, W::kFormat, TN, TK, ST, 0u, SPARK_ACTIVATION_CODEC_NONE, 1u, a, act, w, pr, tok, top_k, g, k, n, sms, grp ? 1u : 0u, s); }

template<class W, uint32_t TN, uint32_t ST, uint32_t WP, uint32_t TK = 128u>
static inline int32_t LmGemmWeightOnlyIndirectInterleavedLaunch(LmGemmArguments *a, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, SparkGpuStream s)
{ (void)WP; return LmGemmLaunchAsymmetricC(LM_FMT_BF16, W::kFormat, TN, TK, ST, 1u, SPARK_ACTIVATION_CODEC_NONE, 1u, a, act, w, pr, tok, top_k, g, k, n, sms, 1u, s); }

template<class Format, uint32_t TN, uint32_t TK, uint32_t ST, uint32_t WP>
static inline int32_t LmGemmLaunch(LmGemmArguments *a, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, bool grp, SparkGpuStream s)
{ (void)WP; return LmGemmLaunchAsymmetricC(Format::kFormat, Format::kFormat, TN, TK, ST, 0u, SPARK_ACTIVATION_CODEC_NONE, 0u, a, act, w, pr, tok, top_k, g, k, n, sms, grp ? 1u : 0u, s); }

template<class Format, uint32_t TN, uint32_t ST, uint32_t WP>
static inline int32_t LmGemmLaunchTileK(LmGemmArguments *a, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, bool grp, SparkGpuStream s)
{
	uint32_t tk = LmGemmSelectTileK(Format::kTileK, k);
	if ( tk == Format::kTileK || tk == 32u ) return LmGemmLaunchAsymmetricC(Format::kFormat, Format::kFormat, TN, tk, ST, 0u, SPARK_ACTIVATION_CODEC_NONE, 0u, a, act, w, pr, tok, top_k, g, k, n, sms, grp ? 1u : 0u, s);
	return LM_LAUNCH_ERR_SHAPE;
}

#endif
#endif
#endif

#if defined(SPARKPIPE_GLM52_ROW_SHARD_H)

template<uint32_t THREADS, bool ROUND_FIRST = false>
static inline void GlmRowShareNorm(const GlmRowShare *row, const uint16_t *reduced, uint16_t *residual, const uint16_t *weight, uint32_t keep_residual,
	uint16_t *normed, uint32_t dimension, float epsilon, SparkGpuStream stream)
{
	(void)THREADS;
	GlmRowShareNormC(ROUND_FIRST ? 1u : 0u, row, reduced, residual, weight, keep_residual, normed, dimension, epsilon, stream);
}

#endif

#if defined(SPARK_DSV41_FLASH_MODEL_LAYER_COUNT)

template<class B, class = void>
struct D41HasWaves
{
	static constexpr bool kValue = false;
};

template<class B>
struct D41HasWaves<B, decltype((void)B::kWaves)>
{
	static constexpr bool kValue = B::kWaves;
};

template<class B>
struct D41Schedule
{
	using State = typename B::State;
	using Frame = typename B::Frame;

	static SparkStatus Body(State *state, Frame &frame, uint32_t index)
	{
		const int32_t engram = D41EngramIndex(index);
		SparkStatus status = SPARK_STATUS_OK;
		if ( engram >= 0 )
			status = B::Engram(state, frame, (uint32_t)engram);
		if ( status == SPARK_STATUS_OK )
			status = B::HyperMix(state, frame, index, D41_ATTENTION_PART);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::CollapseNorm(state, frame, index, D41_ATTENTION_PART);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::Attention(state, frame, index);
		if ( status == SPARK_STATUS_OK )
			status = B::AttentionReduce(state, frame, index);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::HyperPost(state, frame, D41_ATTENTION_PART);
		if ( status == SPARK_STATUS_OK )
			status = B::HyperMix(state, frame, index, D41_FFN_PART);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::CollapseNorm(state, frame, index, D41_FFN_PART);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::Moe(state, frame, index);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::HyperPost(state, frame, D41_FFN_PART);
		if ( status == SPARK_STATUS_OK )
			status = B::Tap(state, frame, index);
		if ( status != SPARK_STATUS_OK )
			return status;
		return B::Finish(state, frame, index);
	}

	static SparkStatus Begin(State *state, const SparkStageRunnerStep *step, void *queue, Frame *frame)
	{
		return B::Begin(state, step, queue, frame);
	}

	static SparkStatus Wave(State *state, Frame &frame, uint32_t *more)
	{
		return B::Wave(state, frame, more);
	}

	static SparkStatus WaveEnd(State *state, Frame &frame)
	{
		return B::WaveEnd(state, frame);
	}

	static SparkStatus Layer(State *state, Frame &frame, uint32_t index)
	{
		SparkStatus status = B::LayerRows(state, frame, index);
		if ( status == SPARK_STATUS_OK && B::HasRows(frame) )
			status = Body(state, frame, index);
		B::LayerEnd(state, frame, index, status);
		return status;
	}

	static SparkStatus End(State *state, Frame &frame, SparkStatus status)
	{
		return B::End(state, frame, status);
	}

	static SparkStatus Step(State *state, const SparkStageRunnerStep *step, void *queue)
	{
		Frame frame;
		SparkStatus status = Begin(state, step, queue, &frame);
		if ( status != SPARK_STATUS_OK )
			return status;
		if constexpr ( D41HasWaves<B>::kValue )
		{
			uint32_t more = 1u;
			while ( status == SPARK_STATUS_OK )
			{
				status = Wave(state, frame, &more);
				if ( status != SPARK_STATUS_OK || more == 0u )
					break;
				for ( uint32_t index = 0u; index < SPARK_DSV41_FLASH_MODEL_LAYER_COUNT && status == SPARK_STATUS_OK; ++index )
					status = Layer(state, frame, index);
				if ( status == SPARK_STATUS_OK )
					status = WaveEnd(state, frame);
			}
		}
		else
		{
			for ( uint32_t index = 0u; index < SPARK_DSV41_FLASH_MODEL_LAYER_COUNT && status == SPARK_STATUS_OK; ++index )
				status = Layer(state, frame, index);
		}
		return End(state, frame, status);
	}
};

#endif

#if defined(MOTIF_LAYER_IS_WINDOW)

struct MotifLayout
{
	static constexpr bool Window(uint32_t layer) { return MOTIF_LAYER_IS_WINDOW(layer); }
	static constexpr bool Routed(uint32_t layer) { return MOTIF_LAYER_IS_ROUTED(layer); }
	static constexpr uint32_t kLayers = SPARK_MOTIF_MODEL_LAYER_COUNT;
};

template<class G, class B>
struct MotifSchedule
{
	using L = MotifLayout;
	using State = typename B::State;
	using Frame = typename B::Frame;

	static SparkStatus Begin(State *state, const SparkStageRunnerStep *step, void *queue, Frame *frame)
	{
		SparkStatus status = B::Begin(state, step, queue, frame);
		if ( status == SPARK_STATUS_OK )
			status = B::HyperBegin(state, *frame);
		return status;
	}

	static SparkStatus Layer(State *state, Frame &frame, uint32_t layer)
	{
		SparkStatus status;
		B::BindLayer(state, frame, layer);
		status = B::HyperNorm(state, frame, layer, MOTIF_ATTENTION_PART);
		if ( status == SPARK_STATUS_OK )
			status = L::Window(layer) ? B::WindowAttention(state, frame, layer) : B::FullAttention(state, frame, layer);
		if ( status == SPARK_STATUS_OK )
			status = B::AllReduce(state, frame);
		if ( status == SPARK_STATUS_OK )
			status = B::HyperPost(state, frame, layer, MOTIF_ATTENTION_PART);
		if ( status == SPARK_STATUS_OK )
			status = B::HyperNorm(state, frame, layer, MOTIF_FFN_PART);
		if ( status == SPARK_STATUS_OK )
			status = L::Routed(layer) ? B::RoutedMlp(state, frame, layer) : B::DenseMlp(state, frame, layer);
		if ( status == SPARK_STATUS_OK )
			status = B::AllReduce(state, frame);
		if ( status == SPARK_STATUS_OK )
			status = B::HyperPost(state, frame, layer, MOTIF_FFN_PART);
		return status;
	}

	static SparkStatus End(State *state, Frame &frame, SparkStatus status)
	{
		return status == SPARK_STATUS_OK ? B::HyperEnd(state, frame) : status;
	}

	static SparkStatus Step(State *state, const SparkStageRunnerStep *step, void *queue)
	{
		Frame frame;
		SparkStatus status = Begin(state, step, queue, &frame);
		if ( status != SPARK_STATUS_OK )
			return status;
		for ( uint32_t index = 0u; index < L::kLayers && status == SPARK_STATUS_OK; ++index )
			status = Layer(state, frame, index);
		return End(state, frame, status);
	}
};

#endif

#endif
