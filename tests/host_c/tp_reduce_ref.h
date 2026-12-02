#ifndef SPARKPIPE_TESTS_HOST_C_TP_REDUCE_REF_H
#define SPARKPIPE_TESTS_HOST_C_TP_REDUCE_REF_H

#include "tests/host_c/lm_host_c.h"

#define LM_TP_MAX_RANKS 16u

typedef struct LmTpF32Contributions
{
	const float *rank[LM_TP_MAX_RANKS];
} LmTpF32Contributions;

typedef struct LmTpBf16Contributions
{
	const uint16_t *rank[LM_TP_MAX_RANKS];
} LmTpBf16Contributions;

static inline void LmTpBf16ToF32Step(float *destination, const uint16_t *source, uint32_t elements, uint32_t index)
{
	if ( index < elements )
		destination[index] = LmBf16ToFloat(source[index]);
}

static inline void LmTpF32ToBf16Step(uint16_t *destination, const float *source, uint32_t elements, uint32_t index)
{
	if ( index < elements )
		destination[index] = LmFloatToBf16(source[index]);
}

static inline void LmTpAccumulateBf16Step(float *accumulator, const uint16_t *value, uint64_t elements, uint32_t first, uint64_t index)
{
	if ( index < elements )
		accumulator[index] = (first != 0u ? 0.0f : accumulator[index]) + LmBf16ToFloat(value[index]);
}

static inline void LmTpF32SumStep(float *destination, LmTpF32Contributions inputs, uint32_t elements, uint32_t index)
{
	uint32_t rank;
	float value = 0.0f;
	if ( index >= elements )
		return;
	for ( rank = 0u; rank < LM_TP_MAX_RANKS; rank++ )
		if ( inputs.rank[rank] != 0 )
			value = value + inputs.rank[rank][index];
	destination[index] = value;
}

static inline void LmTpBf16SumStep(uint16_t *destination, LmTpBf16Contributions inputs, uint32_t rows, uint32_t width, uint32_t row, uint32_t thread_x, uint32_t block_x)
{
	uint32_t element, rank;
	uint64_t offset;
	float value;
	if ( row >= rows )
		return;
	for ( element = thread_x; element < width; element += block_x )
	{
		offset = ((uint64_t)row * width) + element;
		value = 0.0f;
		for ( rank = 0u; rank < LM_TP_MAX_RANKS; rank++ )
			if ( inputs.rank[rank] != 0 )
				value = value + LmBf16ToFloat(inputs.rank[rank][offset]);
		destination[offset] = LmFloatToBf16(value);
	}
}

#endif
