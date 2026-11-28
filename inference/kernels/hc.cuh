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

template<uint32_t STREAMS>
struct LmHcSinkhornShape
{
	static constexpr uint32_t kMix = (2u + STREAMS) * STREAMS;
	static constexpr uint32_t kTasks = kMix + 1u;
	static constexpr uint32_t kPartials = kTasks * LM_HC_SINKHORN_WARPS;
};

static inline uint64_t LmHcMixPartialBytes(uint64_t rows, uint32_t mixes)
{
	return (rows < LM_HC_MIX_SPLIT_ROWS ? rows : LM_HC_MIX_SPLIT_ROWS) * (mixes + 1u) * LM_HC_MIX_LANES * sizeof(float);
}

template<uint32_t THREADS, uint32_t STREAMS, uint32_t MIXES, uint32_t WIDTH>
static inline SparkGpuError LmHcMix(const uint16_t *streams, const float *fn, const float *scale, const float *base,
	float *partial, float *post, uint16_t *mixed, uint32_t rows, float norm_epsilon, float hc_epsilon,
	float magnitude, SparkGpuStream stream)
{
	(void)THREADS;
	const uint32_t flat = STREAMS * WIDTH;
	const uint32_t row_blocks = (WIDTH + LM_HC_MIX_LANES - 1u) / LM_HC_MIX_LANES;
	for ( uint32_t row0 = 0u; row0 < rows; row0 += LM_HC_MIX_SPLIT_ROWS )
	{
		const uint32_t chunk = (rows - row0) < LM_HC_MIX_SPLIT_ROWS ? (rows - row0) : LM_HC_MIX_SPLIT_ROWS;
		const uint16_t *st = streams + (uint64_t)row0 * flat;
		float *po = post != 0 ? post + (uint64_t)row0 * STREAMS : (float *)0;
		uint16_t *mx = mixed + (uint64_t)row0 * WIDTH;
		SparkGpuError err = LmNormSkl2Launch(NORMSKL2_hc_mix_dot_128,
			dim3(MIXES + 1u, LM_HC_MIX_LANES / LM_HC_MIX_SLICE, chunk), LM_HC_MIX_LOADERS, 0u, stream,
			st, fn, partial, (uint32_t)(MIXES + 1u), flat);
		if ( err != SPARK_GPU_SUCCESS )
			return err;
		err = LmNormSkl2Launch(NORMSKL2_hc_mix_row_256, dim3(row_blocks, chunk, 1u), LM_HC_MIX_LANES, 0u, stream,
			st, partial, base, scale, po, mx, STREAMS, MIXES, WIDTH, norm_epsilon, hc_epsilon, magnitude);
		if ( err != SPARK_GPU_SUCCESS )
			return err;
	}
	return SPARK_GPU_SUCCESS;
}

template<uint32_t STREAMS>
static inline int32_t LmHcSinkhornMixes(const uint16_t *streams, const float *fn, const float *scale, const float *base,
	float *partials, float *pre, float *post, float *comb, uint32_t rows, uint32_t width,
	float rms_epsilon, uint32_t iterations, float epsilon, SparkGpuStream stream)
{
	static_assert(STREAMS == 4u, "SKL2 Sinkhorn supports 4 streams");
	if ( LmNormSkl2Launch(NORMSKL2_hc_sinkhorn_partial_4_256,
			dim3(LmHcSinkhornShape<STREAMS>::kTasks, rows, 1u), LM_HC_SINKHORN_THREADS, 0u, stream,
			streams, fn, partials, width) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	if ( LmNormSkl2Launch(NORMSKL2_hc_sinkhorn_row_4_32, dim3(rows, 1u, 1u), 32u, 0u, stream,
			partials, scale, base, pre, post, comb, width, rms_epsilon, iterations, epsilon) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return LM_LAUNCH_OK;
}

template<uint32_t STREAMS, bool Dependent = true>
static inline SparkGpuError LmHcCollapse(uint32_t blocks_x, uint32_t rows, SparkGpuStream stream,
	const uint16_t *streams, const float *pre, uint16_t *output, uint32_t width)
{
	static_assert(STREAMS == 4u, "SKL2 HC collapse supports 4 streams");
	return LmNormSkl2Launch<Dependent>(NORMSKL2_hc_collapse_4_256, dim3(blocks_x, rows, 1u), 256u, 0u, stream,
		streams, pre, output, width);
}

template<uint32_t STREAMS, bool Dependent = true>
static inline SparkGpuError LmHcPostBf16(uint32_t rows, uint32_t blocks_y, SparkGpuStream stream,
	const uint16_t *out_bf16, const uint16_t *snapshot_bf16, const float *post_f32, const float *comb_f32,
	uint16_t *streams_bf16, uint32_t width)
{
	static_assert(STREAMS == 4u, "SKL2 HC post BF16 supports 4 streams");
	return LmNormSkl2Launch<Dependent>(NORMSKL2_hc_post_bf16_4_256, dim3(rows, blocks_y, 1u), 256u, 0u, stream,
		out_bf16, snapshot_bf16, post_f32, comb_f32, streams_bf16, rows, width);
}

template<uint32_t STREAMS, bool Dependent = true>
static inline SparkGpuError LmHcPostF32SourceMajor(uint32_t rows, SparkGpuStream stream,
	const uint16_t *sublayer, const float *post, const float *comb, uint16_t *streams, uint32_t width)
{
	static_assert(STREAMS == 4u, "SKL2 HC post F32 source-major supports 4 streams");
	return LmNormSkl2Launch<Dependent>(NORMSKL2_draft_ds41_hc_post_256, dim3((width + 255u) / 256u, rows, 1u), 256u, 0u, stream,
		sublayer, streams, post, comb, streams, width);
}
