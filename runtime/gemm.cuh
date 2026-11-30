#pragma once
#include <stdio.h>
#include "inference/kernels/gemm.cuh"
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

static inline int32_t LmGemmLaunchAsymmetricC(LmWeightFormat fmt_a, LmWeightFormat fmt_b, uint32_t tile_n, uint32_t tile_k,
	uint32_t stages, uint32_t indirect_a, uint32_t activation_codec, uint32_t interleaved_b, LmGemmArguments *args,
	const void *activation_bytes, const void *weight_bytes, uint32_t packed_rows, uint32_t tokens, uint32_t top_k,
	uint32_t group_count, uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors, uint32_t grouped, SparkGpuStream stream)
{
	LmFormatMeta ma = LmFormatInfo(fmt_a), mb = LmFormatInfo(fmt_b);
	LmLaunchShape shape; LmLaunchPlan plan;
	int32_t status;
	uint32_t k_tail = (indirect_a == 0u && activation_codec == SPARK_ACTIVATION_CODEC_NONE && interleaved_b == 0u && ma.scale_group == 0u && mb.scale_group == 0u) ? 1u : 0u;
	uint32_t n_tiles, slots, gx, gy, gz, mode_flags, rows_or_groups, src_cnt;
	const uint32_t *src_map;
	if ( args == 0 || activation_bytes == 0 || weight_bytes == 0 || packed_rows == 0u || tokens == 0u || top_k == 0u ||
		group_count == 0u || input_dimension == 0u || output_dimension == 0u || multiprocessors == 0u || args->group_row_offset == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( indirect_a != 0u ) { if ( grouped == 0u || args->source_row_map == 0 || args->source_row_count != tokens ) return LM_LAUNCH_ERR_SHAPE; }
	else if ( args->source_row_map != 0 || args->source_row_count != 0u ) return LM_LAUNCH_ERR_SHAPE;
	if ( interleaved_b != 0u && ((tile_k != 128u && tile_k != 32u) || (tile_n % 16u) != 0u || (input_dimension % tile_k) != 0u || (output_dimension % 16u) != 0u) )
		return LM_LAUNCH_ERR_SHAPE;
	if ( grouped != 0u ) { if ( group_count <= 1u || args->group_tile_prefix == 0 || (uint64_t)tokens * top_k != packed_rows ) return LM_LAUNCH_ERR_SHAPE; }
	else if ( group_count != 1u || top_k != 1u || packed_rows != tokens || args->prefix_built != 0u ) return LM_LAUNCH_ERR_SHAPE;
	if ( (args->output_bf16 == 0) == (args->output_f32 == 0) ) { fprintf(stderr, "sparkpipe_gemm: output plane unset in=%u out=%u\n", input_dimension, output_dimension); return LM_LAUNCH_ERR_OUTPUT; }
	if ( args->output_f32 != 0 && args->accumulate_bf16 != 0 ) { fprintf(stderr, "sparkpipe_gemm: f32 output with bf16 accumulate in=%u out=%u\n", input_dimension, output_dimension); return LM_LAUNCH_ERR_OUTPUT; }
	if ( args->output_row_stride == 0u ) args->output_row_stride = output_dimension;
	if ( args->output_column_offset > args->output_row_stride || output_dimension > args->output_row_stride - args->output_column_offset )
	{ fprintf(stderr, "sparkpipe_gemm: output slice out=%u offset=%u stride=%u in=%u\n", output_dimension, args->output_column_offset, args->output_row_stride, input_dimension); return LM_LAUNCH_ERR_OUTPUT; }
	status = LmGemmValidateScaleTensorC(ma.scale_group, &args->scale_a, 1u, indirect_a != 0u ? tokens : packed_rows, input_dimension);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( interleaved_b == 0u ) { status = LmGemmValidateScaleTensorC(mb.scale_group, &args->scale_b, group_count, output_dimension, input_dimension); if ( status != LM_LAUNCH_OK ) return status; }
	if ( k_tail == 0u && (input_dimension % tile_k) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	if ( activation_codec != SPARK_ACTIVATION_CODEC_NONE && (input_dimension % SparkActivationCodecGroupSize(activation_codec)) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	memset(&shape, 0, sizeof(shape));
	shape.tokens = tokens; shape.top_k = top_k; shape.expert_count = group_count;
	shape.input_dimension = input_dimension; shape.output_dimension = output_dimension;
	shape.stored_bits = mb.stored_bits; shape.stored_bits_a = ma.stored_bits;
	shape.tile_n = tile_n; shape.tile_k = tile_k; shape.stages = stages;
	shape.interleaved_b = interleaved_b; shape.k_tail = k_tail;
	status = LmLaunchPlanBuild(&shape, multiprocessors, &plan);
	if ( status != LM_LAUNCH_OK ) return status;
	args->group_count = group_count; args->input_dimension = input_dimension; args->output_dimension = output_dimension; args->activation_bytes = activation_bytes;
	if ( group_count > 1u && args->prefix_built == 0u )
	{
		uint32_t shift = plan.tile_m == 64u ? 6u : (plan.tile_m == 32u ? 5u : 4u);
		if ( LinearSkl2_std_gemm_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, args->group_row_offset, args->group_tile_prefix, shift, (output_dimension + tile_n - 1u) / tile_n, group_count) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	}
	n_tiles = (output_dimension + 63u) / 64u; slots = 1u; gx = n_tiles; gy = (packed_rows + 63u) / 64u; gz = 1u;
	mode_flags = 0u; rows_or_groups = packed_rows;
	if ( grouped != 0u )
	{
		slots = (uint32_t)(((uint64_t)packed_rows + (uint64_t)group_count * 64u - 1u) / ((uint64_t)group_count * 64u));
		if ( slots < 1u ) slots = 1u;
		if ( slots > 8u ) slots = 8u;
		gy = group_count; gz = slots; mode_flags = 1u | (slots << 8u); rows_or_groups = group_count;
	}
	src_map = indirect_a != 0u ? args->source_row_map : (const uint32_t *)0;
	src_cnt = indirect_a != 0u ? args->source_row_count : 0u;
	if ( interleaved_b != 0u )
	{
		struct { const void *p[16]; } segs;
		uint64_t grp_bytes = (uint64_t)(input_dimension / tile_k) * (output_dimension / 16u) * 17u * (tile_k / 2u);
		memset(&segs, 0, sizeof(segs)); segs.p[0] = weight_bytes;
		return LinearSkl2_std_cell_mma_128(gx, gy, gz, 0u, 1u, stream,
			&segs, activation_bytes, args->output_bf16, args->output_f32, args->accumulate_bf16, args->group_row_offset, src_map, args->frame_error,
			grp_bytes, (uint64_t)0u, 0u, 0u, 0u, tile_k, mode_flags, rows_or_groups, src_cnt,
			input_dimension, output_dimension, args->output_row_stride, args->output_column_offset) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	{
		uint32_t w_grp_chunks = (uint32_t)(((uint64_t)output_dimension * input_dimension * mb.stored_bits / 8u) >> 4u);
		uint32_t rg = args->scale_b.row_group_size != 0u ? args->scale_b.row_group_size : 1u;
		const SparkGpuArg ga[21] = {
			SparkGpuArgP(weight_bytes), SparkGpuArgP(activation_bytes), SparkGpuArgP(args->output_bf16), SparkGpuArgP(args->output_f32), SparkGpuArgP(args->accumulate_bf16),
			SparkGpuArgP(args->scale_b.data), SparkGpuArgP(args->scale_b.global_data), SparkGpuArgP(args->group_row_offset), SparkGpuArgP(src_map), SparkGpuArgP(args->frame_error),
			SparkGpuArgU32(w_grp_chunks), SparkGpuArgU32((uint32_t)args->scale_b.group_stride_entries), SparkGpuArgU32((uint32_t)args->scale_b.row_group_stride_entries),
			SparkGpuArgU32(rg), SparkGpuArgU32(mode_flags), SparkGpuArgU32(rows_or_groups), SparkGpuArgU32(src_cnt),
			SparkGpuArgU32(input_dimension), SparkGpuArgU32(output_dimension), SparkGpuArgU32(args->output_row_stride), SparkGpuArgU32(args->output_column_offset)
		};
		return LinearSkl2LaunchArgs(LmLinearSkl2GemmId(fmt_b), gx, gy, gz, 128u, 1u, 0u, stream, ga, 21u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
}

static inline int32_t LmGemmWeightOnlyLaunchModeC(LmWeightFormat fmt, uint32_t tile_n, uint32_t stages, uint32_t indirect_a, uint32_t act_codec,
	LmGemmArguments *args, const void *act, const void *w, uint32_t pr, uint32_t tok, uint32_t top_k, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, uint32_t grouped, SparkGpuStream s)
{
	uint32_t sb = LmFormatInfo(fmt).stored_bits;
	uint32_t tile_k = (LmTileKIsTmaLoadable(64u, 16u, 1u) && LmTileKIsTmaLoadable(64u, sb, 1u)) ? 64u : ((LmTileKIsTmaLoadable(128u, 16u, 1u) && LmTileKIsTmaLoadable(128u, sb, 1u)) ? 128u : 256u);
	return LmGemmLaunchAsymmetricC(LM_FMT_BF16, fmt, tile_n, tile_k, stages, indirect_a, act_codec, 0u, args, act, w, pr, tok, top_k, g, k, n, sms, grouped, s);
}

#ifdef __cplusplus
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
