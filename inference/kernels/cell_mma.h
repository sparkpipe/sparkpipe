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

typedef struct LmCellMmaSegments
{
	const uint8_t *weight[LM_CELL_MMA_MAX_SEGMENTS];
	uint64_t group_bytes, upper_offset;
	uint32_t tiles, column_cells, split;
} LmCellMmaSegments;

typedef struct LmCellMmaStride
{
	const uint8_t *scale;
	const float *global;
	uint64_t payload_pitch, scale_group_entries, scale_row_entries;
} LmCellMmaStride;

typedef struct LmCellMmaReq
{
	LmWeightFormat fmt;
	LmScaleTensor scale;
	const void *const *weights;
	const void *single_weight;
	const uint16_t *act;
	uint16_t *out_bf16;
	const uint32_t *gro, *rst;
	uint32_t seg_count, groups, packed_rows, act_packed, k, n, tk;
} LmCellMmaReq;

typedef struct LmCellWeightPtrs
{
	const uint8_t *p[LM_CELL_MMA_MAX_SEGMENTS];
} LmCellWeightPtrs;

static inline uint32_t LmCellMmaRowSlots(uint32_t pr, uint32_t gr)
{
	const uint64_t denom = (uint64_t)gr * 64u;
	const uint32_t s = (uint32_t)(((uint64_t)pr + denom - 1u) / denom);
	if (s < 1u) {
		return 1u;
	}
	return s > 8u ? 8u : s;
}

static inline uint32_t LmCellPtrsBad(const LmCellMmaReq *r)
{
	if (r->weights == 0 || r->act == 0 || r->out_bf16 == 0 || r->gro == 0) {
		return 1u;
	}
	if (r->act_packed == 0u && r->rst == 0) {
		return 1u;
	}
	return LmSkinnyAligned(r->act) == 0u ? 1u : 0u;
}

static inline uint32_t LmCellDimsBad(const LmCellMmaReq *r)
{
	const uint32_t n_step = LM_SKINNY_CELL_NEURONS * LM_CELL_MMA_CELLS;
	if (r->tk != LM_SKINNY_CELL_TILE_K || r->seg_count == 0u || r->seg_count > LM_CELL_MMA_MAX_SEGMENTS) {
		return 1u;
	}
	if (r->groups == 0u || r->packed_rows == 0u || r->k == 0u || r->n == 0u) {
		return 1u;
	}
	return ((r->k % LM_SKINNY_CELL_TILE_K) != 0u || (r->n % n_step) != 0u) ? 1u : 0u;
}

static inline int32_t LmCellInitSegs(
	LmSkinnyCellArguments *a,
	LmCellMmaSegments *sg,
	const LmCellMmaReq *r)
{
	if (LmCellPtrsBad(r) != 0u || LmCellDimsBad(r) != 0u) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	memset(sg, 0, sizeof(*sg));
	for (uint32_t i = 0u; i < r->seg_count; i++) {
		if (r->weights[i] == 0 || LmSkinnyAligned(r->weights[i]) == 0u) {
			return LM_LAUNCH_ERR_SHAPE;
		}
		sg->weight[i] = (const uint8_t *)r->weights[i];
	}
	memset(a, 0, sizeof(*a));
	a->weight = sg->weight[0];
	a->activation = r->act;
	a->output_bf16 = r->out_bf16;
	a->group_row_offset = r->gro;
	a->route_source_token = r->rst;
	a->groups = r->groups;
	a->packed_rows = r->packed_rows;
	a->activation_packed = r->act_packed;
	a->input_dimension = r->k;
	a->output_dimension = r->n;
	a->k_tiles = r->k / LM_SKINNY_CELL_TILE_K;
	a->cells = r->n / LM_SKINNY_CELL_NEURONS;
	return LM_LAUNCH_OK;
}

static inline int32_t LmCellMmaDispatchC(
	const LmSkinnyCellArguments *a,
	const LmCellMmaSegments *sg,
	SparkGpuStream sm)
{
	LmCellWeightPtrs sp;
	const uint32_t sl = LmCellMmaRowSlots(a->packed_rows, a->groups);
	const uint32_t *rst = a->activation_packed != 0u ? (const uint32_t *)0 : a->route_source_token;
	SparkGpuError err;
	memcpy(sp.p, sg->weight, sizeof(sp.p));
	err = LinearSkl2_std_cell_mma_128(
		(a->output_dimension + 63u) / 64u, a->groups, sl, 0u, 1u, sm,
		&sp, a->activation, a->output_bf16, 0, 0, a->group_row_offset, rst, 0,
		sg->group_bytes, sg->upper_offset, sg->split, sg->tiles, sg->column_cells,
		LM_SKINNY_CELL_TILE_K, 1u | (sl << 8u), a->groups, 0xffffffffu,
		a->input_dimension, a->output_dimension, a->output_dimension, 0u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LmCellSegmented(const LmCellMmaReq *r, SparkGpuStream sm)
{
	LmSkinnyCellArguments a;
	LmCellMmaSegments sg;
	const int32_t st = LmCellInitSegs(&a, &sg, r);
	if (st != LM_LAUNCH_OK) {
		return st;
	}
	if ((a.k_tiles % r->seg_count) != 0u) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	sg.tiles = a.k_tiles / r->seg_count;
	sg.group_bytes = (uint64_t)sg.tiles * a.cells * LM_CELL_MMA_CELL_BYTES;
	return LmCellMmaDispatchC(&a, &sg, sm);
}

static inline int32_t LmCellColumns(const LmCellMmaReq *r, SparkGpuStream sm)
{
	LmSkinnyCellArguments a;
	LmCellMmaSegments sg;
	const int32_t st = LmCellInitSegs(&a, &sg, r);
	if (st != LM_LAUNCH_OK) {
		return st;
	}
	if ((a.cells % (r->seg_count * LM_CELL_MMA_BLOCK_CELLS)) != 0u) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	sg.tiles = a.k_tiles;
	sg.column_cells = a.cells / r->seg_count;
	sg.group_bytes = (uint64_t)a.k_tiles * sg.column_cells * LM_CELL_MMA_CELL_BYTES;
	return LmCellMmaDispatchC(&a, &sg, sm);
}

static inline uint32_t LmCellScaleBad(LmFormatMeta m, LmScaleTensor sc)
{
	if (sc.encoding != m.scale_encoding || sc.data == 0 || ((uintptr_t)sc.data % 4u) != 0u) {
		return 1u;
	}
	if ((sc.group_stride_entries % 4u) != 0u || (sc.row_group_stride_entries % 4u) != 0u) {
		return 1u;
	}
	return (m.cell_scales == 2u && sc.global_data == 0) ? 1u : 0u;
}

static inline int32_t LmCellStrided(const LmCellMmaReq *r, SparkGpuStream sm)
{
	const LmFormatMeta m = LmFormatInfo(r->fmt);
	LmSkinnyCellArguments a;
	LmCellMmaSegments sg;
	LmCellMmaReq sub = *r;
	if (m.cell_scales == 0u) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	sub.weights = &r->single_weight;
	sub.seg_count = 1u;
	sub.tk = LM_SKINNY_CELL_TILE_K;
	const int32_t st = LmCellInitSegs(&a, &sg, &sub);
	if (st != LM_LAUNCH_OK) {
		return st;
	}
	if (LmCellScaleBad(m, r->scale) != 0u) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	const uint32_t sl = LmCellMmaRowSlots(r->packed_rows, r->groups);
	const uint32_t wc = (uint32_t)(((uint64_t)r->n * r->k * m.cell_bits / 8u) >> 4u);
	const uint32_t *rst = r->act_packed != 0u ? (const uint32_t *)0 : r->rst;
	const SparkGpuArg ga[21] = {
		SparkGpuArgP(r->single_weight), SparkGpuArgP(r->act), SparkGpuArgP(r->out_bf16),
		SparkGpuArgP(0), SparkGpuArgP(0), SparkGpuArgP(r->scale.data), SparkGpuArgP(r->scale.global_data),
		SparkGpuArgP(r->gro), SparkGpuArgP(rst), SparkGpuArgP(0),
		SparkGpuArgU32(wc), SparkGpuArgU32((uint32_t)r->scale.group_stride_entries),
		SparkGpuArgU32((uint32_t)r->scale.row_group_stride_entries), SparkGpuArgU32(1u),
		SparkGpuArgU32(1u | (sl << 8u)), SparkGpuArgU32(r->groups), SparkGpuArgU32(0xffffffffu),
		SparkGpuArgU32(r->k), SparkGpuArgU32(r->n), SparkGpuArgU32(r->n), SparkGpuArgU32(0u)
	};
	LmLinearSkl2CheckGemmArgs(ga, 21u);
	const SparkGpuError err = LinearSkl2LaunchArgs(
		LmLinearSkl2GemmId(r->fmt), (r->n + 63u) / 64u, r->groups, sl, 128u, 1u, 0u, sm, ga, 21u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define LmCellMmaLaunchSegmentsC(a, sg, w, sc, act, ob, gro, rst, gr, pr, ap, k, n, tk) \
	LmCellInitSegs((a), (sg), &(const LmCellMmaReq){ \
		LM_FMT_BF16, { 0 }, (w), 0, (act), (ob), (gro), (rst), (sc), (gr), (pr), (ap), (k), (n), (tk) })

#define LmCellMmaExpertsSegmented(w, sc, act, ob, gro, rst, gr, pr, ap, k, n, tk, sm) \
	LmCellSegmented(&(const LmCellMmaReq){ \
		LM_FMT_BF16, { 0 }, (w), 0, (act), (ob), (gro), (rst), \
		(sc), (gr), (pr), (ap), (k), (n), (tk) }, (sm))

#define LmCellMmaExpertsColumns(w, sc, act, ob, gro, rst, gr, pr, ap, k, n, tk, sm) \
	LmCellColumns(&(const LmCellMmaReq){ \
		LM_FMT_BF16, { 0 }, (w), 0, (act), (ob), (gro), (rst), \
		(sc), (gr), (pr), (ap), (k), (n), (tk) }, (sm))

#define LmCellMmaExperts(w, act, ob, gro, rst, gr, pr, ap, k, n, tk, sm) \
	LmCellSegmented(&(const LmCellMmaReq){ \
		LM_FMT_BF16, { 0 }, &(const void *){ (w) }, (w), (act), (ob), (gro), (rst), \
		1u, (gr), (pr), (ap), (k), (n), (tk) }, (sm))

#define LmCellMmaStridedExpertsC(fmt, w, sc, act, ob, gro, rst, gr, pr, ap, k, n, sm) \
	LmCellStrided(&(const LmCellMmaReq){ \
		(fmt), (sc), 0, (w), (act), (ob), (gro), (rst), \
		1u, (gr), (pr), (ap), (k), (n), LM_SKINNY_CELL_TILE_K }, (sm))
