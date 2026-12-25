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

static inline uint64_t LmTensorMapBytes(uint64_t elements,
	uint32_t element_bits) { return (elements * (uint64_t)element_bits) / 8u; }

static inline uint32_t LmTensorMapBoxSwizzleBytes(uint32_t b) { return (b == 128u || b == 64u || b == 32u) ? b : 0u; }

static inline int32_t LmTensorMapPlanBuild(const LmTensorMapRequest *r, LmTensorMapPlan *plan)
{
	uint64_t col_bytes;
	uint32_t box_col_bytes, swizzle;
	if ( r == 0 || plan == 0 || r->global_address == 0 ) return LM_TM_ERR_NULL;
	if ( r->element_bits != LM_TM_BITS_BF16 && r->element_bits != LM_TM_BITS_FP8 && r->element_bits != LM_TM_BITS_INT7 &&
		r->element_bits != LM_TM_BITS_INT6 && r->element_bits != LM_TM_BITS_NVFP4 ) return LM_TM_ERR_BITS;
	if ( r->groups == 0u || r->rows == 0u || r->columns == 0u ) return LM_TM_ERR_RANK;
	if ( ((r->columns * (uint64_t)r->element_bits) % 8u) != 0u ) return LM_TM_ERR_ODD_COLUMNS;
	if ( ((r->box_columns * r->element_bits) % 8u) != 0u ) return LM_TM_ERR_BOX_ODD;
	col_bytes = LmTensorMapBytes(r->columns, r->element_bits);
	box_col_bytes = (uint32_t)LmTensorMapBytes(r->box_columns, r->element_bits);
	swizzle = (r->element_bits == LM_TM_BITS_INT6 ||
		r->element_bits == LM_TM_BITS_INT7) ? 0u : LmTensorMapBoxSwizzleBytes(box_col_bytes);
	if ( (col_bytes % LM_TM_ALIGNMENT) != 0u ) return LM_TM_ERR_ROW_SWIZZLE;
	if ( swizzle == 0u && r->element_bits != LM_TM_BITS_INT6 && r->element_bits != LM_TM_BITS_INT7 &&
		box_col_bytes != 16u ) return LM_TM_ERR_BOX_ALIGN;
	if ( (uint64_t)box_col_bytes > col_bytes ) return LM_TM_ERR_BOX_EXCEEDS;
	if ( (((uintptr_t)r->global_address) % LM_TM_ALIGNMENT) != 0u ) return LM_TM_ERR_ADDRESS_ALIGN;
	memset(plan, 0, sizeof(*plan));
	plan->rank = r->groups > 1u ? 3u : 2u;
	plan->global_dimension[0] = col_bytes;
	plan->global_dimension[1] = r->rows;
	plan->global_dimension[2] = r->groups;
	plan->global_stride_bytes[0] = col_bytes;
	plan->global_stride_bytes[1] = col_bytes * r->rows;
	plan->box_dimension[0] = box_col_bytes;
	plan->box_dimension[1] = r->box_rows;
	plan->box_dimension[2] = 1u;
	plan->element_stride[0] = 1u;
	plan->element_stride[1] = 1u;
	plan->element_stride[2] = 1u;
	plan->swizzle_bytes = swizzle;
	plan->row_bytes = col_bytes;
	plan->box_bytes = (uint64_t)box_col_bytes * r->box_rows;
	return LM_TM_OK;
}

#endif
