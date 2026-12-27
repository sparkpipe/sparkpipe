#ifndef LM_TENSOR_MAP_H
#define LM_TENSOR_MAP_H

#include <stdint.h>
#include <string.h>

#define LM_TM_SWIZZLE_CHUNKS 8u
#define LM_TM_CHUNK_BYTES 16u
#define LM_TM_SWIZZLE_BYTES 128u
#define LM_TM_ALIGNMENT 16u
#define LM_TM_MAX_RANK 3u
#define LM_TM_BITS_BF16 16u
#define LM_TM_BITS_FP8 8u
#define LM_TM_BITS_INT7 7u
#define LM_TM_BITS_INT6 6u
#define LM_TM_BITS_NVFP4 4u

#define LM_TM_OK 0
#define LM_TM_ERR_NULL (-1)
#define LM_TM_ERR_BITS (-2)
#define LM_TM_ERR_RANK (-3)
#define LM_TM_ERR_ODD_COLUMNS (-4)
#define LM_TM_ERR_BOX_ODD (-5)
#define LM_TM_ERR_ROW_SWIZZLE (-6)
#define LM_TM_ERR_BOX_ALIGN (-7)
#define LM_TM_ERR_BOX_EXCEEDS (-8)
#define LM_TM_ERR_ADDRESS_ALIGN (-9)
#define LM_TM_ERR_OVERFLOW (-10)

typedef struct LmTensorMaprequest
{
	const void *global_address;
	uint64_t rows,columns,groups;
	uint32_t box_rows,box_columns,element_bits;
} LmTensorMapRequest;

typedef struct LmTensorMapplan
{
	uint32_t rank;
	uint64_t global_dimension[LM_TM_MAX_RANK],global_stride_bytes[LM_TM_MAX_RANK];
	uint32_t box_dimension[LM_TM_MAX_RANK],element_stride[LM_TM_MAX_RANK];
	uint32_t swizzle_bytes;
	uint64_t row_bytes,box_bytes;
} LmTensorMapPlan;

static inline uint64_t LmTensorMapBytes(uint64_t n, uint32_t bits)
{
	uint64_t total = 0u;
	return __builtin_mul_overflow(n, bits, &total) ? 0u : (total / 8u);
}

static inline int32_t LmTensorMapGeom(const LmTensorMapRequest *r, uint64_t *col_out,
	uint32_t *box_out, uint32_t *swz_out)
{
	uint64_t cb = 0u, bb = 0u, col, box;
	uint32_t b = r->element_bits, raw, swz;
	if ( !r->groups || !r->rows || !r->columns )
		return LM_TM_ERR_RANK;
	if ( !r->box_rows || !r->box_columns )
		return LM_TM_ERR_RANK;
	if ( __builtin_mul_overflow(r->columns, b, &cb) || __builtin_mul_overflow(r->box_columns, b, &bb) )
		return LM_TM_ERR_OVERFLOW;
	if ( cb & 7u )
		return LM_TM_ERR_ODD_COLUMNS;
	if ( bb & 7u )
		return LM_TM_ERR_BOX_ODD;
	col = cb >> 3u;
	box = bb >> 3u;
	if ( col % LM_TM_ALIGNMENT )
		return LM_TM_ERR_ROW_SWIZZLE;
	if ( box > col || box > UINT32_MAX )
		return LM_TM_ERR_BOX_EXCEEDS;
	raw = ((b | 1u) == 7u);
	swz = (!raw && (box == 32u || box == 64u || box == 128u)) ? (uint32_t)box : 0u;
	if ( !raw && !swz && box != 16u )
		return LM_TM_ERR_BOX_ALIGN;
	*col_out = col;
	*box_out = (uint32_t)box;
	*swz_out = swz;
	return LM_TM_OK;
}

static inline int32_t LmTensorMapPlanBuild(const LmTensorMapRequest *r, LmTensorMapPlan *plan)
{
	uint64_t col = 0u, stride1 = 0u, box_bytes = 0u;
	uint32_t box = 0u, swz = 0u;
	int32_t rc;
	if ( !r || !plan || !r->global_address )
		return LM_TM_ERR_NULL;
	if ( r->element_bits > 16u || !((0x101D0u >> r->element_bits) & 1u) )
		return LM_TM_ERR_BITS;
	rc = LmTensorMapGeom(r, &col, &box, &swz);
	if ( rc != LM_TM_OK )
		return rc;
	if ( ((uintptr_t)r->global_address) % LM_TM_ALIGNMENT )
		return LM_TM_ERR_ADDRESS_ALIGN;
	if ( __builtin_mul_overflow(col, r->rows, &stride1) ||
		__builtin_mul_overflow(box, r->box_rows, &box_bytes) )
		return LM_TM_ERR_OVERFLOW;
	memset(plan, 0, sizeof(*plan));
	plan->rank = r->groups > 1u ? 3u : 2u;
	plan->global_dimension[0] = col;
	plan->global_dimension[1] = r->rows;
	plan->global_dimension[2] = r->groups;
	plan->global_stride_bytes[0] = col;
	plan->global_stride_bytes[1] = stride1;
	plan->box_dimension[0] = box;
	plan->box_dimension[1] = r->box_rows;
	plan->box_dimension[2] = 1u;
	plan->element_stride[0] = 1u;
	plan->element_stride[1] = 1u;
	plan->element_stride[2] = 1u;
	plan->swizzle_bytes = swz;
	plan->row_bytes = col;
	plan->box_bytes = box_bytes;
	return LM_TM_OK;
}

#endif
