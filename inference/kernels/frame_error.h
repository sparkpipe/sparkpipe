#pragma once

#include <stdint.h>

typedef enum LmFrameErrorCode
{
	LM_FRAME_ERROR_NONE = 0u,
	LM_FRAME_ERROR_INVALID_VIEW = 1u,
	LM_FRAME_ERROR_SEQUENCE_OUT_OF_RANGE = 2u,
	LM_FRAME_ERROR_PAGE_TABLE_OUT_OF_RANGE = 3u,
	LM_FRAME_ERROR_PAGE_UNMAPPED = 4u,
	LM_FRAME_ERROR_POOL_PAGE_OUT_OF_RANGE = 5u,
	LM_FRAME_ERROR_INVALID_GQA_GEOMETRY = 6u,
	LM_FRAME_ERROR_ROUTE_MAP_OUT_OF_RANGE = 7u,
	LM_FRAME_ERROR_SPARSE_INDEX_OUT_OF_RANGE = 8u,
	LM_FRAME_ERROR_PAYLOAD_WINDOW_OUT_OF_RANGE = 9u,
	LM_FRAME_ERROR_SHARD_NOT_OWNED = 10u,
	LM_FRAME_ERROR_ROW_DIGEST_MISMATCH = 11u
}
LmFrameErrorCode;

#define LM_FRAME_ERROR_RECORDING 0xffffffffu
#define LM_FRAME_ERROR_WORDS 6u

typedef uint32_t LmFrameErrorWord;

typedef struct LmFrameError
{
	LmFrameErrorWord error_code;
	uint32_t access_kind;
	uint32_t row;
	uint32_t sequence;
	uint32_t position;
	uint32_t page;
}
LmFrameError;

_Static_assert(sizeof(LmFrameError) == LM_FRAME_ERROR_WORDS * sizeof(uint32_t), "LmFrameError size");

static inline void LmFrameErrorReset(LmFrameError *error)
{
	if ( error == 0 )
		return;
	error->error_code = LM_FRAME_ERROR_NONE;
	error->access_kind = 0u;
	error->row = 0xffffffffu;
	error->sequence = 0xffffffffu;
	error->position = 0xffffffffu;
	error->page = 0xffffffffu;
}
