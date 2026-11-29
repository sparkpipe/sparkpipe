#pragma once

#include_next "inference/kernels/frame_error.h"

#ifndef LM_FRAME_ERROR_REPORT_DEFINED
#define LM_FRAME_ERROR_REPORT_DEFINED 1
static inline void LmFrameErrorReport(LmFrameError *error, uint32_t error_code, uint32_t access_kind, uint32_t row, uint32_t sequence, uint32_t position, uint32_t page)
{
	if ( error == 0 || error->error_code != LM_FRAME_ERROR_NONE ) return;
	error->access_kind = access_kind;
	error->row = row;
	error->sequence = sequence;
	error->position = position;
	error->page = page;
	error->error_code = error_code;
}
#endif
