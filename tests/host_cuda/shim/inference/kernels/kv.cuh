#pragma once
#include_next "inference/kernels/kv.cuh"

template<class Geometry, uint32_t THREADS>
static inline void LmKvStoreKernel(LmKvView view, const uint16_t *rows_bf16, const uint32_t *sequence_of_row, const uint32_t *position_of_row, uint32_t row_count, uint32_t elements)
{
	const uint32_t row = blockIdx.x;
	if ( row >= row_count || threadIdx.x != 0u )
		return;
	uint8_t *slot = LmKvSlotMutableRequired<Geometry>(view, sequence_of_row[row], position_of_row[row], row);
	if ( slot == 0 )
		return;
	memcpy(slot, rows_bf16 + (uint64_t)row * elements, (size_t)elements * sizeof(uint16_t));
}
