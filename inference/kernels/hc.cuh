#pragma once

#include <stdint.h>

#include "inference/kernels/norm_skl2.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define LM_HC_MIX_LANES 256u
#define LM_HC_MIX_SLICE 32u
#define LM_HC_MIX_LOADERS 128u
#define LM_HC_MIX_SPLIT_ROWS 16u
#define LM_HC_SINKHORN_THREADS 256u
#define LM_HC_SINKHORN_WARPS (LM_HC_SINKHORN_THREADS / 32u)
#define LM_HC_SINKHORN_MIX(streams) ((2u + (streams)) * (streams))
#define LM_HC_SINKHORN_TASKS(streams) (LM_HC_SINKHORN_MIX(streams) + 1u)
#define LM_HC_SINKHORN_PARTIALS(streams) (LM_HC_SINKHORN_TASKS(streams) * LM_HC_SINKHORN_WARPS)

static inline uint64_t LmHcMixPartialBytes(uint64_t rows, uint32_t mixes)
{
	return (rows < LM_HC_MIX_SPLIT_ROWS ? rows : LM_HC_MIX_SPLIT_ROWS) * (mixes + 1u) * LM_HC_MIX_LANES * sizeof(float);
}

#if !defined(LM_HOST_CUDA_PRELUDE)
static inline SparkGpuError LmHcMixC(uint32_t streams_count, uint32_t mixes, uint32_t width,
	const uint16_t *streams, const float *fn, const float *scale, const float *base,
	float *partial, float *post, uint16_t *mixed, uint32_t rows, float norm_epsilon, float hc_epsilon,
	float magnitude, SparkGpuStream stream)
{
	const uint32_t flat = streams_count * width;
	const uint32_t row_blocks = (width + LM_HC_MIX_LANES - 1u) / LM_HC_MIX_LANES;
	for ( uint32_t row0 = 0u; row0 < rows; row0 += LM_HC_MIX_SPLIT_ROWS )
	{
		const uint32_t chunk = (rows - row0) < LM_HC_MIX_SPLIT_ROWS ? (rows - row0) : LM_HC_MIX_SPLIT_ROWS;
		const uint16_t *st = streams + (uint64_t)row0 * flat;
		float *po = post != 0 ? post + (uint64_t)row0 * streams_count : (float *)0;
		uint16_t *mx = mixed + (uint64_t)row0 * width;
		SparkGpuError err = NormSkl2_hc_mix_dot_128(mixes + 1u, LM_HC_MIX_LANES / LM_HC_MIX_SLICE, chunk, 0u, 1u, stream,
			st, fn, partial, mixes + 1u, flat);
		if ( err != SPARK_GPU_SUCCESS )
			return err;
		err = NormSkl2_hc_mix_row_256(row_blocks, chunk, 1u, 0u, 1u, stream,
			st, partial, base, scale, po, mx, streams_count, mixes, width, norm_epsilon, hc_epsilon, magnitude);
		if ( err != SPARK_GPU_SUCCESS )
			return err;
	}
	return SPARK_GPU_SUCCESS;
}

static inline int32_t LmHcSinkhornMixes4C(const uint16_t *streams, const float *fn, const float *scale, const float *base,
	float *partials, float *pre, float *post, float *comb, uint32_t rows, uint32_t width,
	float rms_epsilon, uint32_t iterations, float epsilon, SparkGpuStream stream)
{
	if ( NormSkl2_hc_sinkhorn_partial_4_256(LM_HC_SINKHORN_TASKS(4u), rows, 1u, 0u, 1u, stream,
			streams, fn, partials, width) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	if ( NormSkl2_hc_sinkhorn_row_4_32(rows, 1u, 1u, 0u, 1u, stream,
			partials, scale, base, pre, post, comb, width, rms_epsilon, iterations, epsilon) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return LM_LAUNCH_OK;
}

static inline SparkGpuError LmHcCollapse4C(uint32_t dep, uint32_t blocks_x, uint32_t rows, SparkGpuStream stream,
	const uint16_t *streams, const float *pre, uint16_t *output, uint32_t width)
{
	return NormSkl2_hc_collapse_4_256(blocks_x, rows, 1u, 0u, dep, stream, streams, pre, output, width);
}

static inline SparkGpuError LmHcPostBf16_4C(uint32_t dep, uint32_t rows, uint32_t blocks_y, SparkGpuStream stream,
	const uint16_t *out_bf16, const uint16_t *snapshot_bf16, const float *post_f32, const float *comb_f32,
	uint16_t *streams_bf16, uint32_t width)
{
	return NormSkl2_hc_post_bf16_4_256(rows, blocks_y, 1u, 0u, dep, stream,
		out_bf16, snapshot_bf16, post_f32, comb_f32, streams_bf16, rows, width);
}

static inline SparkGpuError LmHcPostF32SourceMajor4C(uint32_t dep, uint32_t rows, SparkGpuStream stream,
	const uint16_t *sublayer, const float *post, const float *comb, uint16_t *streams, uint32_t width)
{
	return NormSkl2_draft_ds41_hc_post_256((width + 255u) / 256u, rows, 1u, 0u, dep, stream,
		sublayer, streams, post, comb, streams, width);
}
#endif

#ifdef __cplusplus
template<uint32_t STREAMS>
struct LmHcSinkhornShape
{
	static constexpr uint32_t kMix = LM_HC_SINKHORN_MIX(STREAMS);
	static constexpr uint32_t kTasks = LM_HC_SINKHORN_TASKS(STREAMS);
	static constexpr uint32_t kPartials = LM_HC_SINKHORN_PARTIALS(STREAMS);
};

#if !defined(LM_HOST_CUDA_PRELUDE)
template<uint32_t THREADS, uint32_t STREAMS, uint32_t MIXES, uint32_t WIDTH>
static inline SparkGpuError LmHcMix(const uint16_t *streams, const float *fn, const float *scale, const float *base,
	float *partial, float *post, uint16_t *mixed, uint32_t rows, float norm_epsilon, float hc_epsilon,
	float magnitude, SparkGpuStream stream)
{
	(void)THREADS;
	return LmHcMixC(STREAMS, MIXES, WIDTH, streams, fn, scale, base, partial, post, mixed, rows, norm_epsilon, hc_epsilon, magnitude, stream);
}

template<uint32_t STREAMS>
static inline int32_t LmHcSinkhornMixes(const uint16_t *streams, const float *fn, const float *scale, const float *base,
	float *partials, float *pre, float *post, float *comb, uint32_t rows, uint32_t width,
	float rms_epsilon, uint32_t iterations, float epsilon, SparkGpuStream stream)
{
	static_assert(STREAMS == 4u, "SKL2 Sinkhorn supports 4 streams");
	return LmHcSinkhornMixes4C(streams, fn, scale, base, partials, pre, post, comb, rows, width, rms_epsilon, iterations, epsilon, stream);
}

template<uint32_t STREAMS, bool Dependent = true>
static inline SparkGpuError LmHcCollapse(uint32_t blocks_x, uint32_t rows, SparkGpuStream stream,
	const uint16_t *streams, const float *pre, uint16_t *output, uint32_t width)
{
	static_assert(STREAMS == 4u, "SKL2 HC collapse supports 4 streams");
	return LmHcCollapse4C(Dependent ? 1u : 0u, blocks_x, rows, stream, streams, pre, output, width);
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
