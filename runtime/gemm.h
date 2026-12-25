#pragma once
#include <stdio.h>
#include "inference/kernels/gemm.h"
#include "inference/kernels/weight_prefetch.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_weight_codec.h"
#include <stdint.h>
#include <string.h>
#include "sparkpipe/spark_gpu.h"

static inline int32_t LmGemmValidateScaleTensorC(uint32_t scale_group, const LmScaleTensor *scale,
	uint32_t required_group_count, uint32_t required_row_count, uint32_t required_input_dimension)
{
	if ( LmScaleTensorIsValid(scale) == 0u ) return LM_LAUNCH_ERR_SHAPE;
	if ( scale_group == 0u ) return scale->encoding == LM_SCALE_ENCODING_NONE ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	if ( scale->encoding == LM_SCALE_ENCODING_NONE || scale->group_count != required_group_count ||
		scale->row_count != required_row_count || scale->input_dimension != required_input_dimension || scale->k_group_size != scale_group )
		return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}

typedef struct LmGemmGridC {
	uint32_t gx, gy, gz, mode_flags, rows_or_groups;
} LmGemmGridC;

static inline int32_t LmGemmValidateShapeC(uint32_t tile_n, uint32_t tile_k, uint32_t indirect_a, uint32_t activation_codec,
	uint32_t interleaved_b, uint32_t k_tail, const LmGemmArguments *args, const void *activation_bytes, const void *weight_bytes,
	uint32_t packed_rows, uint32_t tokens, uint32_t top_k, uint32_t group_count, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t multiprocessors, uint32_t grouped)
{
	if ( args == 0 || activation_bytes == 0 || weight_bytes == 0 || packed_rows == 0u || tokens == 0u || top_k == 0u ||
		group_count == 0u || input_dimension == 0u || output_dimension == 0u || multiprocessors == 0u || (grouped != 0u && args->group_row_offset == 0) )
		return LM_LAUNCH_ERR_SHAPE;
	if ( indirect_a != 0u ? (grouped == 0u || args->source_row_map == 0 || args->source_row_count != tokens) :
		(args->source_row_map != 0 || args->source_row_count != 0u) ) return LM_LAUNCH_ERR_SHAPE;
	if ( interleaved_b != 0u && ((tile_k != 128u && tile_k != 32u) || (tile_n % 16u) != 0u || (input_dimension % tile_k) != 0u || (output_dimension % 16u) != 0u) )
		return LM_LAUNCH_ERR_SHAPE;
	if ( grouped != 0u ? (group_count <= 1u || args->group_tile_prefix == 0 || (uint64_t)tokens * top_k != packed_rows) :
		(group_count != 1u || top_k != 1u || packed_rows != tokens || args->prefix_built != 0u) ) return LM_LAUNCH_ERR_SHAPE;
	if ( k_tail == 0u && (input_dimension % tile_k) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	if ( activation_codec != SPARK_ACTIVATION_CODEC_NONE && (input_dimension % SparkActivationCodecGroupSize(activation_codec)) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}

static inline int32_t LmGemmValidateOutputAndScalesC(LmFormatMeta ma, LmFormatMeta mb, uint32_t indirect_a, uint32_t interleaved_b,
	LmGemmArguments *args, uint32_t packed_rows, uint32_t tokens, uint32_t group_count, uint32_t input_dimension, uint32_t output_dimension)
{
	int32_t status;
	if ( (args->output_bf16 == 0) == (args->output_f32 == 0) ) { fprintf(stderr, "sparkpipe_gemm: output plane unset in=%u out=%u\n", input_dimension, output_dimension); return LM_LAUNCH_ERR_OUTPUT; }
	if ( args->output_f32 != 0 && args->accumulate_bf16 != 0 ) { fprintf(stderr, "sparkpipe_gemm: f32 output with bf16 accumulate in=%u out=%u\n", input_dimension, output_dimension); return LM_LAUNCH_ERR_OUTPUT; }
	if ( args->output_row_stride == 0u ) args->output_row_stride = output_dimension;
	if ( args->output_column_offset > args->output_row_stride || output_dimension > args->output_row_stride - args->output_column_offset ) {
		fprintf(stderr, "sparkpipe_gemm: output slice out=%u offset=%u stride=%u in=%u\n", output_dimension, args->output_column_offset, args->output_row_stride, input_dimension);
		return LM_LAUNCH_ERR_OUTPUT;
	}
	status = LmGemmValidateScaleTensorC(ma.scale_group, &args->scale_a, 1u, indirect_a != 0u ? tokens : packed_rows, input_dimension);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( interleaved_b == 0u ) return LmGemmValidateScaleTensorC(mb.scale_group, &args->scale_b, group_count, output_dimension, input_dimension);
	return LM_LAUNCH_OK;
}

static inline LmGemmGridC LmGemmComputeGridC(uint32_t packed_rows, uint32_t group_count, uint32_t output_dimension, uint32_t grouped)
{
	LmGemmGridC grid = { (output_dimension + 63u) / 64u, (packed_rows + 63u) / 64u, 1u, 0u, packed_rows };
	if ( grouped != 0u ) {
		uint32_t slots = (uint32_t)(((uint64_t)packed_rows + (uint64_t)group_count * 64u - 1u) / ((uint64_t)group_count * 64u));
		if ( slots < 1u ) slots = 1u;
		if ( slots > 8u ) slots = 8u;
		grid.gy = group_count; grid.gz = slots; grid.mode_flags = 1u | (slots << 8u); grid.rows_or_groups = group_count;
	}
	return grid;
}

static inline int32_t LmNvfpTileC(
	const LmGemmArguments *a, const void *w, uint32_t rows, SparkGpuStream s)
{
	if ( a->output_bf16 == 0 || a->output_f32 != 0 || a->accumulate_bf16 != 0 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( a->output_column_offset != 0u || a->output_row_stride != a->output_dimension )
		return LM_LAUNCH_ERR_SHAPE;
	if ( a->scale_b.row_group_stride_entries != a->input_dimension / 16u || ((uintptr_t)a->scale_b.data & 3u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	struct {
		const void *w;
		const void *act;
		void *out;
		const void *sc;
		const void *gs;
		uint32_t rows;
		uint32_t in_dim;
		uint32_t out_dim;
		uint32_t sc_str;
	} d = {
		w, a->activation_bytes, a->output_bf16, a->scale_b.data, a->scale_b.global_data,
		rows, a->input_dimension, a->output_dimension, (uint32_t)a->scale_b.row_group_stride_entries
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 56u, 8u) };
	return LinearSkl2LaunchArgs(LINEARSKL2_std_gemm_nvfp_sq,
		(a->output_dimension + 31u) >> 5u, (rows + 31u) >> 5u, 1u, 128u, 1u, 0u, s, ga, 1u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmGemmSmallC(
	LmWeightFormat fmt, const LmGemmArguments *a, const void *w, const SparkGpuArg *da, SparkGpuStream s)
{
	const uint32_t rows = da[10].v.u32;
	if ( rows <= 32u )
	{
		const uint32_t bid = LmLinearSkl2GemmB32Id(fmt);
		if ( bid == UINT32_MAX )
			return LM_LAUNCH_ERR_SHAPE;
		return LinearSkl2LaunchArgs(
			bid, (a->output_dimension + 63u) / 64u, 1u, 1u, 128u, 1u, 0u, s, da, 15u) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( fmt == LM_FMT_NVFP4 )
	{
		const uint64_t nt = ((uint64_t)a->output_dimension + 127u) / 128u;
		if ( rows <= 96u || (rows <= 128u && nt < 96u) )
			return LmNvfpTileC(a, w, rows, s);
	}
	return LM_LAUNCH_ERR_SHAPE;
}

static inline int32_t LmGemmDispatchC(LmWeightFormat fmt_b, LmFormatMeta mb, uint32_t tile_k, uint32_t indirect_a, uint32_t interleaved_b,
	const LmGemmArguments *args, const void *activation_bytes, const void *weight_bytes, uint32_t input_dimension, uint32_t output_dimension,
	LmGemmGridC grid, SparkGpuStream stream)
{
	const uint32_t *src_map = indirect_a != 0u ? args->source_row_map : (const uint32_t *)0;
	uint32_t src_cnt = indirect_a != 0u ? args->source_row_count : 0u;
	if ( interleaved_b != 0u ) {
		struct { const void *p[16]; } segs;
		uint64_t grp_bytes = (uint64_t)(input_dimension / tile_k) * (output_dimension / 16u) * 17u * (tile_k / 2u);
		memset(&segs, 0, sizeof(segs)); segs.p[0] = weight_bytes;
		return LinearSkl2_std_cell_mma_128(grid.gx, grid.gy, grid.gz, 0u, 1u, stream,
			&segs, activation_bytes, args->output_bf16, args->output_f32, args->accumulate_bf16, args->group_row_offset, src_map, args->frame_error,
			grp_bytes, (uint64_t)0u, 0u, 0u, 0u, tile_k, grid.mode_flags, grid.rows_or_groups, src_cnt,
			input_dimension, output_dimension, args->output_row_stride, args->output_column_offset) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	{
		uint64_t elems = (uint64_t)output_dimension * input_dimension;
		uint32_t w_grp_chunks, rg = args->scale_b.row_group_size != 0u ? args->scale_b.row_group_size : 1u;
		if ( (grid.mode_flags & 1u) == 0u && mb.stored_bits != 0u )
			LmWeightPrefetchNote(stream, weight_bytes, (elems * mb.stored_bits) / 8u);
		if ( (mb.stored_bits != 0u && elems > ((uint64_t)UINT32_MAX * 128u + 127u) / mb.stored_bits) ||
			args->scale_b.group_stride_entries > UINT32_MAX || args->scale_b.row_group_stride_entries > UINT32_MAX )
			return LM_LAUNCH_ERR_SHAPE;
		if ( (grid.mode_flags & 1u) == 0u && indirect_a == 0u &&
			(input_dimension & 63u) == 0u && ((output_dimension | args->output_row_stride | args->output_column_offset) & 1u) == 0u &&
			(((uintptr_t)activation_bytes | (uintptr_t)weight_bytes) & 15u) == 0u &&
			(((uintptr_t)args->output_bf16 | (uintptr_t)args->output_f32 | (uintptr_t)args->accumulate_bf16) & 7u) == 0u ) {
			const SparkGpuArg da[15] = {
				SparkGpuArgP(weight_bytes), SparkGpuArgP(activation_bytes), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->output_f32), SparkGpuArgP(args->accumulate_bf16),
				SparkGpuArgP(args->scale_b.data), SparkGpuArgP(args->scale_b.global_data), SparkGpuArgP(args->group_row_offset), SparkGpuArgU32((uint32_t)args->scale_b.row_group_stride_entries), SparkGpuArgU32(rg),
				SparkGpuArgU32(grid.rows_or_groups), SparkGpuArgU32(input_dimension), SparkGpuArgU32(output_dimension), SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset)
			};
			if ( grid.rows_or_groups > 96u && (fmt_b != LM_FMT_NVFP4 || grid.rows_or_groups > 128u || (output_dimension >> 7u) >= 96u) ) {
				const uint64_t mt = ((uint64_t)grid.rows_or_groups + 127u) / 128u, nt = ((uint64_t)output_dimension + 127u) / 128u, tiles = mt * nt;
				if ( (fmt_b == LM_FMT_BF16 || fmt_b == LM_FMT_BF16_B32) && args->group_row_offset == 0 && args->output_column_offset == 0u && args->output_row_stride == output_dimension && args->accumulate_bf16 == 0 && tiles >= 24u && tiles <= 0x7FFFFFFFull ) {
					const SparkGpuArg ba[6] = { SparkGpuArgP(weight_bytes), SparkGpuArgP(activation_bytes), SparkGpuArgP(args->output_f32 != 0 ? (const void *)args->output_f32 : (const void *)args->output_bf16), SparkGpuArgU32(grid.rows_or_groups), SparkGpuArgU32(input_dimension), SparkGpuArgU32(output_dimension) };
					return LinearSkl2LaunchArgs(args->output_f32 != 0 ? LINEARSKL2_std_gemm_bf16_f32_128x128 : LINEARSKL2_std_gemm_bf16_128x128, (uint32_t)tiles, 1u, 1u, 256u, 1u, 98304u, stream, ba, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
				}
				uint32_t smem = 0u, qid = LmLinearSkl2GemmQ128Id(fmt_b, &smem);
				if ( qid != UINT32_MAX && tiles >= 24u && nt <= 65535u && mt <= 65535u && (fmt_b == LM_FMT_FP8 || fmt_b == LM_FMT_NVFP4 || (input_dimension & 127u) == 0u) )
					return LinearSkl2LaunchArgs(qid, (uint32_t)nt, (uint32_t)mt, 1u, 256u, 1u, smem, stream, da, 15u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			} else {
				const int32_t sr = LmGemmSmallC(fmt_b, args, weight_bytes, da, stream);
				if ( sr != LM_LAUNCH_ERR_SHAPE ) return sr;
			}
		}
		w_grp_chunks = (uint32_t)((elems * mb.stored_bits / 8u) >> 4u);
		{
			const SparkGpuArg ga[21] = {
				SparkGpuArgP(weight_bytes), SparkGpuArgP(activation_bytes), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->output_f32), SparkGpuArgP(args->accumulate_bf16),
				SparkGpuArgP(args->scale_b.data), SparkGpuArgP(args->scale_b.global_data), SparkGpuArgP(args->group_row_offset), SparkGpuArgP(src_map), SparkGpuArgP(args->frame_error),
				SparkGpuArgU32(w_grp_chunks), SparkGpuArgU32((uint32_t)args->scale_b.group_stride_entries), SparkGpuArgU32((uint32_t)args->scale_b.row_group_stride_entries),
				SparkGpuArgU32(rg), SparkGpuArgU32(grid.mode_flags), SparkGpuArgU32(grid.rows_or_groups), SparkGpuArgU32(src_cnt),
				SparkGpuArgU32(input_dimension), SparkGpuArgU32(output_dimension), SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset)
			};
			LmLinearSkl2CheckGemmArgs(ga, 21u); return LinearSkl2LaunchArgs(LmLinearSkl2GemmId(fmt_b), grid.gx, grid.gy, grid.gz, 128u, 1u, 0u, stream, ga, 21u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
	}
}

static inline int32_t LmGemmLaunchAsymmetricC(LmWeightFormat fmt_a, LmWeightFormat fmt_b, uint32_t tile_n, uint32_t tile_k,
	uint32_t stages, uint32_t indirect_a, uint32_t activation_codec, uint32_t interleaved_b, LmGemmArguments *args,
	const void *activation_bytes, const void *weight_bytes, uint32_t packed_rows, uint32_t tokens, uint32_t top_k,
	uint32_t group_count, uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors, uint32_t grouped, SparkGpuStream stream)
{
	LmFormatMeta ma = LmFormatInfo(fmt_a), mb = LmFormatInfo(fmt_b);
	LmLaunchShape shape; LmLaunchPlan plan;
	uint32_t k_tail = (indirect_a == 0u && activation_codec == SPARK_ACTIVATION_CODEC_NONE && interleaved_b == 0u && ma.scale_group == 0u && mb.scale_group == 0u) ? 1u : 0u;
	int32_t status = LmGemmValidateShapeC(tile_n, tile_k, indirect_a, activation_codec, interleaved_b, k_tail, args, activation_bytes, weight_bytes,
		packed_rows, tokens, top_k, group_count, input_dimension, output_dimension, multiprocessors, grouped);
	if ( status != LM_LAUNCH_OK ) return status;
	status = LmGemmValidateOutputAndScalesC(ma, mb, indirect_a, interleaved_b, args, packed_rows, tokens, group_count, input_dimension, output_dimension);
	if ( status != LM_LAUNCH_OK ) return status;
	memset(&shape, 0, sizeof(shape));
	shape.tokens = tokens; shape.top_k = top_k; shape.expert_count = group_count;
	shape.input_dimension = input_dimension; shape.output_dimension = output_dimension;
	shape.stored_bits = mb.stored_bits; shape.stored_bits_a = ma.stored_bits;
	shape.tile_n = tile_n; shape.tile_k = tile_k; shape.stages = stages;
	shape.interleaved_b = interleaved_b; shape.k_tail = k_tail;
	status = LmLaunchPlanBuild(&shape, multiprocessors, &plan);
	if ( status != LM_LAUNCH_OK ) return status;
	args->group_count = group_count; args->input_dimension = input_dimension; args->output_dimension = output_dimension; args->activation_bytes = activation_bytes;
	if ( group_count > 1u && args->prefix_built == 0u ) {
		uint32_t shift = plan.tile_m == 64u ? 6u : (plan.tile_m == 32u ? 5u : 4u);
		if ( LinearSkl2_std_gemm_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, args->group_row_offset, args->group_tile_prefix, shift, (output_dimension + tile_n - 1u) / tile_n, group_count) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	}
	return LmGemmDispatchC(fmt_b, mb, tile_k, indirect_a, interleaved_b, args, activation_bytes, weight_bytes, input_dimension, output_dimension,
		LmGemmComputeGridC(packed_rows, group_count, output_dimension, grouped), stream);
}

static inline int32_t LmGemmWeightOnlyLaunchModeC(LmWeightFormat fmt, uint32_t tile_n, uint32_t stages, uint32_t indirect_a, uint32_t act_codec,
	LmGemmArguments *args, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, uint32_t grouped, SparkGpuStream s)
{
	uint32_t sb = LmFormatInfo(fmt).stored_bits;
	uint32_t tile_k = (LmTileKIsTmaLoadable(64u, 16u, 1u) && LmTileKIsTmaLoadable(64u, sb, 1u)) ? 64u : ((LmTileKIsTmaLoadable(128u, 16u, 1u) && LmTileKIsTmaLoadable(128u, sb, 1u)) ? 128u : 256u);
	return LmGemmLaunchAsymmetricC(LM_FMT_BF16, fmt, tile_n, tile_k, stages, indirect_a, act_codec, 0u, args, act, w, pr, tok, top_k, g, k, n, sms, grouped, s);
}
