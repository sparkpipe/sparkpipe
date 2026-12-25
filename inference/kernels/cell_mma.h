#pragma once
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/skinny.h"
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

typedef struct LmCellMmaSegments { const uint8_t *weight[LM_CELL_MMA_MAX_SEGMENTS]; uint64_t group_bytes, upper_offset; uint32_t tiles, column_cells, split; } LmCellMmaSegments;
typedef struct LmCellMmaStride { const uint8_t *scale; const float *global; uint64_t payload_pitch, scale_group_entries, scale_row_entries; } LmCellMmaStride;

static inline uint32_t LmCellMmaRowSlots(uint32_t pr, uint32_t gr) { uint32_t s = (uint32_t)(((uint64_t)pr + (uint64_t)gr * 64u - 1u) / ((uint64_t)gr * 64u)); return s < 1u ? 1u : s > 8u ? 8u : s; }

static inline int32_t LmCellMmaLaunchSegmentsC(LmSkinnyCellArguments *a, LmCellMmaSegments *sg, const void *const *w, uint32_t sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pr, uint32_t ap, uint32_t k, uint32_t n, uint32_t tk)
{
	if ( tk != LM_SKINNY_CELL_TILE_K || w == 0 || sc == 0u || sc > LM_CELL_MMA_MAX_SEGMENTS || act == 0 || ob == 0 || gro == 0 || (ap == 0u && rst == 0) || gr == 0u || pr == 0u ||
		k == 0u || (k % LM_SKINNY_CELL_TILE_K) != 0u || n == 0u || (n % (LM_SKINNY_CELL_NEURONS * LM_CELL_MMA_CELLS)) != 0u || LmSkinnyAligned(act) == 0u ) return LM_LAUNCH_ERR_SHAPE;
	memset(sg, 0, sizeof(*sg));
	for ( uint32_t i = 0u; i < sc; i++ ) { if ( w[i] == 0 || LmSkinnyAligned(w[i]) == 0u ) return LM_LAUNCH_ERR_SHAPE; sg->weight[i] = (const uint8_t *)w[i]; }
	memset(a, 0, sizeof(*a)); a->weight = sg->weight[0]; a->activation = act; a->output_bf16 = ob; a->group_row_offset = gro; a->route_source_token = rst;
	a->groups = gr; a->packed_rows = pr; a->activation_packed = ap; a->input_dimension = k; a->output_dimension = n; a->k_tiles = k / LM_SKINNY_CELL_TILE_K; a->cells = n / LM_SKINNY_CELL_NEURONS;
	return LM_LAUNCH_OK;
}

static inline int32_t LmCellMmaDispatchC(const LmSkinnyCellArguments *a, const LmCellMmaSegments *sg, SparkGpuStream sm)
{
	struct { const uint8_t *p[LM_CELL_MMA_MAX_SEGMENTS]; } sp; uint32_t sl = LmCellMmaRowSlots(a->packed_rows, a->groups);
	memcpy(sp.p, sg->weight, sizeof(sp.p));
	return LinearSkl2_std_cell_mma_128((a->output_dimension + 63u) / 64u, a->groups, sl, 0u, 1u, sm, &sp, a->activation, a->output_bf16, 0, 0, a->group_row_offset, a->activation_packed != 0u ? (const uint32_t *)0 : a->route_source_token, 0, sg->group_bytes, sg->upper_offset, sg->split, sg->tiles, sg->column_cells, LM_SKINNY_CELL_TILE_K, 1u | (sl << 8u), a->groups, 0xffffffffu, a->input_dimension, a->output_dimension, a->output_dimension, 0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmCellMmaExpertsSegmented(const void *const *w, uint32_t sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pr, uint32_t ap, uint32_t k, uint32_t n, uint32_t tk, SparkGpuStream sm)
{
	LmSkinnyCellArguments a; LmCellMmaSegments sg; int32_t st = LmCellMmaLaunchSegmentsC(&a, &sg, w, sc, act, ob, gro, rst, gr, pr, ap, k, n, tk);
	if ( st != LM_LAUNCH_OK || (a.k_tiles % sc) != 0u ) return st != LM_LAUNCH_OK ? st : LM_LAUNCH_ERR_SHAPE;
	sg.tiles = a.k_tiles / sc; sg.group_bytes = (uint64_t)sg.tiles * a.cells * LM_CELL_MMA_CELL_BYTES;
	return LmCellMmaDispatchC(&a, &sg, sm);
}

static inline int32_t LmCellMmaExpertsColumns(const void *const *w, uint32_t sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pr, uint32_t ap, uint32_t k, uint32_t n, uint32_t tk, SparkGpuStream sm)
{
	LmSkinnyCellArguments a; LmCellMmaSegments sg; int32_t st = LmCellMmaLaunchSegmentsC(&a, &sg, w, sc, act, ob, gro, rst, gr, pr, ap, k, n, tk);
	if ( st != LM_LAUNCH_OK || (a.cells % (sc * LM_CELL_MMA_BLOCK_CELLS)) != 0u ) return st != LM_LAUNCH_OK ? st : LM_LAUNCH_ERR_SHAPE;
	sg.tiles = a.k_tiles; sg.column_cells = a.cells / sc; sg.group_bytes = (uint64_t)a.k_tiles * sg.column_cells * LM_CELL_MMA_CELL_BYTES;
	return LmCellMmaDispatchC(&a, &sg, sm);
}

static inline int32_t LmCellMmaExperts(const void *w, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pr, uint32_t ap, uint32_t k, uint32_t n, uint32_t tk, SparkGpuStream sm)
{ return LmCellMmaExpertsSegmented(&w, 1u, act, ob, gro, rst, gr, pr, ap, k, n, tk, sm); }

static inline int32_t LmCellMmaStridedExpertsC(LmWeightFormat fmt, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, const uint32_t *gro, const uint32_t *rst, uint32_t gr, uint32_t pr, uint32_t ap, uint32_t k, uint32_t n, SparkGpuStream sm)
{
	LmFormatMeta m = LmFormatInfo(fmt); LmSkinnyCellArguments a; LmCellMmaSegments sg;
	if ( m.cell_scales == 0u ) return LM_LAUNCH_ERR_SHAPE;
	int32_t st = LmCellMmaLaunchSegmentsC(&a, &sg, &w, 1u, act, ob, gro, rst, gr, pr, ap, k, n, LM_SKINNY_CELL_TILE_K);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( sc.encoding != m.scale_encoding || sc.data == 0 || ((uintptr_t)sc.data % 4u) != 0u || (sc.group_stride_entries % 4u) != 0u || (sc.row_group_stride_entries % 4u) != 0u || (m.cell_scales == 2u && sc.global_data == 0) ) return LM_LAUNCH_ERR_SHAPE;
	uint32_t sl = LmCellMmaRowSlots(pr, gr), wc = (uint32_t)(((uint64_t)n * k * m.cell_bits / 8u) >> 4u);
	const SparkGpuArg ga[21] = {
		SparkGpuArgP(w), SparkGpuArgP(act), SparkGpuArgP(ob), SparkGpuArgP(0), SparkGpuArgP(0), SparkGpuArgP(sc.data), SparkGpuArgP(sc.global_data), SparkGpuArgP(gro), SparkGpuArgP(ap != 0u ? (const uint32_t *)0 : rst), SparkGpuArgP(0),
		SparkGpuArgU32(wc), SparkGpuArgU32((uint32_t)sc.group_stride_entries), SparkGpuArgU32((uint32_t)sc.row_group_stride_entries), SparkGpuArgU32(1u), SparkGpuArgU32(1u | (sl << 8u)), SparkGpuArgU32(gr), SparkGpuArgU32(0xffffffffu), SparkGpuArgU32(k), SparkGpuArgU32(n), SparkGpuArgU32(n), SparkGpuArgU32(0u)
	};
	LmLinearSkl2CheckGemmArgs(ga, 21u); return LinearSkl2LaunchArgs(LmLinearSkl2GemmId(fmt), (n + 63u) / 64u, gr, sl, 128u, 1u, 0u, sm, ga, 21u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
