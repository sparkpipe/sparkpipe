#pragma once

#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/skinny.cuh"
#include "sparkpipe/spark_gpu.h"

#define LM_CELL_MMA_CELLS 2u
#define LM_CELL_MMA_FRAGS (LM_CELL_MMA_CELLS * 2u)
#define LM_CELL_MMA_WARPS 4u
#define LM_CELL_MMA_THREADS (LM_CELL_MMA_WARPS * LM_WARP_LANES)
#define LM_CELL_MMA_CHUNKS 8u
#define LM_CELL_MMA_ROWS (LM_CELL_MMA_CHUNKS * 16u)
#define LM_CELL_MMA_STAGES 4u
#define LM_CELL_MMA_ROW_SLOTS 8u
#define LM_CELL_MMA_SLOT_MIN_K_TILES 32u
#define LM_CELL_MMA_MAX_SEGMENTS 16u
#define LM_CELL_MMA_STAGE_K LM_SKINNY_CELL_TILE_K
#define LM_CELL_MMA_STAGE_PITCH LM_CELL_MMA_STAGE_K
#define LM_CELL_MMA_STAGE_ELEMENTS (LM_CELL_MMA_ROWS * LM_CELL_MMA_STAGE_PITCH)
#define LM_CELL_MMA_STAGE_VECTORS (LM_CELL_MMA_STAGE_K / 8u)
#define LM_CELL_MMA_STAGE_ROW_STEP (LM_CELL_MMA_THREADS / LM_CELL_MMA_STAGE_VECTORS)
#define LM_CELL_MMA_CELL_BYTES (LM_SKINNY_CELL_ROWS * LM_SKINNY_CHUNK_BYTES)
#define LM_CELL_MMA_CELL_VECTORS (LM_CELL_MMA_CELL_BYTES / 16u)
#define LM_CELL_MMA_BLOCK_CELLS (LM_CELL_MMA_WARPS * LM_CELL_MMA_CELLS)
#define LM_CELL_MMA_WEIGHT_TILE_VECTORS (LM_CELL_MMA_BLOCK_CELLS * LM_CELL_MMA_CELL_VECTORS)
#define LM_CELL_MMA_WEIGHT_TILE_BYTES (LM_CELL_MMA_WEIGHT_TILE_VECTORS * 16u)
#define LM_CELL_MMA_WIDE_ROW_BYTES 32u
#define LM_CELL_MMA_WIDE_TILE_BYTES (LM_CELL_MMA_THREADS * LM_CELL_MMA_WIDE_ROW_BYTES)
#define LM_CELL_MMA_TILE_BYTES(BITS) ((BITS) == 8u ? LM_CELL_MMA_WIDE_TILE_BYTES : LM_CELL_MMA_WEIGHT_TILE_BYTES)

typedef struct LmCellMmaSegments
{
	const uint8_t *weight[LM_CELL_MMA_MAX_SEGMENTS];
	uint64_t group_bytes;
	uint64_t upper_offset;
	uint32_t tiles;
	uint32_t column_cells;
	uint32_t split;
}
LmCellMmaSegments;

typedef struct LmCellMmaStride
{
	const uint8_t *scale;
	const float *global;
	uint64_t payload_pitch;
	uint64_t scale_group_entries;
	uint64_t scale_row_entries;
}
LmCellMmaStride;

static inline int32_t LmCellMmaLaunchSegmentsC(LmSkinnyCellArguments *args, LmCellMmaSegments *segments, const void *const *weight, uint32_t segment_count,
	const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups,
	uint32_t packed_rows, uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k)
{
	uint32_t segment;
	if ( tile_k != LM_SKINNY_CELL_TILE_K || weight == 0 || segment_count == 0u || segment_count > LM_CELL_MMA_MAX_SEGMENTS || activation == 0 || output_bf16 == 0 ||
		group_row_offset == 0 || (activation_packed == 0u && route_source_token == 0) || groups == 0u || packed_rows == 0u ||
		input_dimension == 0u || (input_dimension % LM_SKINNY_CELL_TILE_K) != 0u ||
		output_dimension == 0u || (output_dimension % (LM_SKINNY_CELL_NEURONS * LM_CELL_MMA_CELLS)) != 0u || LmSkinnyAligned(activation) == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	memset(segments, 0, sizeof(*segments));
	for ( segment = 0u; segment < segment_count; segment++ )
	{
		if ( weight[segment] == 0 || LmSkinnyAligned(weight[segment]) == 0u ) return LM_LAUNCH_ERR_SHAPE;
		segments->weight[segment] = (const uint8_t *)weight[segment];
	}
	memset(args, 0, sizeof(*args));
	args->weight = segments->weight[0]; args->activation = activation; args->output_bf16 = output_bf16;
	args->group_row_offset = group_row_offset; args->route_source_token = route_source_token;
	args->groups = groups; args->packed_rows = packed_rows; args->activation_packed = activation_packed;
	args->input_dimension = input_dimension; args->output_dimension = output_dimension;
	args->k_tiles = input_dimension / LM_SKINNY_CELL_TILE_K; args->cells = output_dimension / LM_SKINNY_CELL_NEURONS;
	return LM_LAUNCH_OK;
}

static inline uint32_t LmCellMmaRowSlots(uint32_t packed_rows, uint32_t groups)
{
	uint32_t slots = (uint32_t)(((uint64_t)packed_rows + (uint64_t)groups * 64u - 1u) / ((uint64_t)groups * 64u));
	return slots < 1u ? 1u : (slots > 8u ? 8u : slots);
}

static inline int32_t LmCellMmaDispatchC(const LmSkinnyCellArguments *args, const LmCellMmaSegments *segments, SparkGpuStream stream)
{
	struct { const uint8_t *p[LM_CELL_MMA_MAX_SEGMENTS]; } seg_ptrs;
	uint32_t slots = LmCellMmaRowSlots(args->packed_rows, args->groups), n_tiles = (args->output_dimension + 63u) / 64u;
	const uint32_t *src_map = args->activation_packed != 0u ? (const uint32_t *)0 : args->route_source_token;
	memcpy(seg_ptrs.p, segments->weight, sizeof(seg_ptrs.p));
	return LinearSkl2_std_cell_mma_128(n_tiles, args->groups, slots, 0u, 1u, stream,
		&seg_ptrs, args->activation, args->output_bf16, 0, 0, args->group_row_offset, src_map, 0,
		segments->group_bytes, segments->upper_offset, segments->split, segments->tiles, segments->column_cells, LM_SKINNY_CELL_TILE_K,
		1u | (slots << 8u), args->groups, 0xffffffffu, args->input_dimension, args->output_dimension, args->output_dimension, 0u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmCellMmaExpertsSegmented(const void *const *weight, uint32_t segment_count, const uint16_t *activation, uint16_t *output_bf16,
	const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t activation_packed,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{
	LmSkinnyCellArguments args; LmCellMmaSegments segments;
	int32_t status = LmCellMmaLaunchSegmentsC(&args, &segments, weight, segment_count, activation, output_bf16, group_row_offset, route_source_token, groups, packed_rows, activation_packed, input_dimension, output_dimension, tile_k);
	if ( status != LM_LAUNCH_OK || (args.k_tiles % segment_count) != 0u ) return status != LM_LAUNCH_OK ? status : LM_LAUNCH_ERR_SHAPE;
	segments.tiles = args.k_tiles / segment_count;
	segments.group_bytes = (uint64_t)segments.tiles * args.cells * LM_CELL_MMA_CELL_BYTES;
	return LmCellMmaDispatchC(&args, &segments, stream);
}

static inline int32_t LmCellMmaExpertsColumns(const void *const *weight, uint32_t segment_count, const uint16_t *activation, uint16_t *output_bf16,
	const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t activation_packed,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{
	LmSkinnyCellArguments args; LmCellMmaSegments segments;
	int32_t status = LmCellMmaLaunchSegmentsC(&args, &segments, weight, segment_count, activation, output_bf16, group_row_offset, route_source_token, groups, packed_rows, activation_packed, input_dimension, output_dimension, tile_k);
	if ( status != LM_LAUNCH_OK || (args.cells % (segment_count * LM_CELL_MMA_BLOCK_CELLS)) != 0u ) return status != LM_LAUNCH_OK ? status : LM_LAUNCH_ERR_SHAPE;
	segments.tiles = args.k_tiles; segments.column_cells = args.cells / segment_count;
	segments.group_bytes = (uint64_t)args.k_tiles * segments.column_cells * LM_CELL_MMA_CELL_BYTES;
	return LmCellMmaDispatchC(&args, &segments, stream);
}

static inline int32_t LmCellMmaExperts(const void *weight, const uint16_t *activation, uint16_t *output_bf16, const uint32_t *group_row_offset,
	const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t activation_packed, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t tile_k, SparkGpuStream stream)
{ return LmCellMmaExpertsSegmented(&weight, 1u, activation, output_bf16, group_row_offset, route_source_token, groups, packed_rows, activation_packed, input_dimension, output_dimension, tile_k, stream); }

static inline int32_t LmCellMmaStridedExpertsC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *activation, uint16_t *output_bf16,
	const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows, uint32_t activation_packed,
	uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	LmFormatMeta m = LmFormatInfo(fmt);
	LmSkinnyCellArguments args; LmCellMmaSegments segments;
	int32_t status; uint32_t slots, n_tiles, w_grp_chunks;
	const uint32_t *src_map;
	if ( m.cell_scales == 0u ) return LM_LAUNCH_ERR_SHAPE;
	status = LmCellMmaLaunchSegmentsC(&args, &segments, &weight, 1u, activation, output_bf16, group_row_offset, route_source_token, groups, packed_rows, activation_packed, input_dimension, output_dimension, LM_SKINNY_CELL_TILE_K);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( scale.encoding != m.scale_encoding || scale.data == 0 || ((uintptr_t)scale.data % 4u) != 0u ||
		(scale.group_stride_entries % 4u) != 0u || (scale.row_group_stride_entries % 4u) != 0u || (m.cell_scales == 2u && scale.global_data == 0) )
		return LM_LAUNCH_ERR_SHAPE;
	slots = LmCellMmaRowSlots(packed_rows, groups); n_tiles = (output_dimension + 63u) / 64u;
	w_grp_chunks = (uint32_t)(((uint64_t)output_dimension * input_dimension * m.cell_bits / 8u) >> 4u);
	src_map = activation_packed != 0u ? (const uint32_t *)0 : route_source_token;
	{
		const SparkGpuArg ga[21] = {
			SparkGpuArgP(weight), SparkGpuArgP(activation), SparkGpuArgP(output_bf16), SparkGpuArgP(0), SparkGpuArgP(0),
			SparkGpuArgP(scale.data), SparkGpuArgP(scale.global_data), SparkGpuArgP(group_row_offset), SparkGpuArgP(src_map), SparkGpuArgP(0),
			SparkGpuArgU32(w_grp_chunks), SparkGpuArgU32((uint32_t)scale.group_stride_entries), SparkGpuArgU32((uint32_t)scale.row_group_stride_entries),
			SparkGpuArgU32(1u), SparkGpuArgU32(1u | (slots << 8u)), SparkGpuArgU32(groups), SparkGpuArgU32(0xffffffffu),
			SparkGpuArgU32(input_dimension), SparkGpuArgU32(output_dimension), SparkGpuArgU32(output_dimension), SparkGpuArgU32(0u)
		};
		return LinearSkl2LaunchArgs(LmLinearSkl2GemmId(fmt), n_tiles, groups, slots, 128u, 1u, 0u, stream, ga, 21u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
}

#ifdef __cplusplus
template<class Format> struct LmCellMmaFormat { static constexpr uint32_t kScales = 0u, kBits = 4u; };
template<> struct LmCellMmaFormat<LmMxfp4> { static constexpr uint32_t kScales = 1u, kBits = 4u, kEncoding = LM_SCALE_ENCODING_UE8M0; };
template<> struct LmCellMmaFormat<LmMxfp8> { static constexpr uint32_t kScales = 1u, kBits = 8u, kEncoding = LM_SCALE_ENCODING_UE8M0; };
template<> struct LmCellMmaFormat<LmNvfp4> { static constexpr uint32_t kScales = 2u, kBits = 4u, kEncoding = LM_SCALE_ENCODING_UE4M3_F32_GLOBAL; };
template<class Format>
static inline int32_t LmCellMmaStridedExperts(const void *w, const LmScaleTensor &sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t g, uint32_t pr, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream s)
{ return LmCellMmaStridedExpertsC(Format::kFormat, w, sc, act, ob, gro, rst, g, pr, ap, k, n, s); }
#endif
