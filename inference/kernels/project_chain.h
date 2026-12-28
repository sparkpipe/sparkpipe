#pragma once

#include "inference/kernels/project.h"
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

#define LM_PROJECT_CHAIN_THREADS 256u
#define LM_PROJECT_CHAIN_OUTPUTS 8u
#define LM_PROJECT_CHAIN_ROWS 8u
#define LM_PROJECT_MMA_THREADS 128u
#define LM_PROJECT_MMA_ROWS 64u
#define LM_PROJECT_MMA_OUTPUTS 64u
#define LM_PROJECT_MMA_K 64u
#define LM_PROJECT_MMA_PITCH (LM_PROJECT_MMA_K + 8u)

typedef struct LmProjChainReq
{
	const uint16_t *input_bf16, *weight_bf16;
	uint16_t *output_bf16;
	uint32_t in_dim, out_dim, input_head_dim, input_offset, out_head_stride;
	uint32_t heads, rows, row_exact, force_mma;
} LmProjChainReq;

static inline uint32_t LmProjChainMmaOk(const LmProjChainReq *r)
{
	if ((r->rows <= LM_PROJECT_CHAIN_ROWS && r->force_mma == 0u) || r->row_exact != 0u) {
		return 0u;
	}
	if ((r->in_dim % LM_PROJECT_MMA_K) != 0u || (r->out_dim % LM_PROJECT_MMA_OUTPUTS) != 0u) {
		return 0u;
	}
	if ((r->input_offset % 8u) != 0u || (r->input_head_dim % 8u) != 0u) {
		return 0u;
	}
	return (((uintptr_t)r->input_bf16 | (uintptr_t)r->weight_bf16) & 15u) == 0u ? 1u : 0u;
}

static inline SparkGpuError LmProjChainRun(const LmProjChainReq *r, SparkGpuStream stream)
{
	if (r->rows == 0u || r->heads == 0u) {
		return SPARK_GPU_SUCCESS;
	}
	if (LmProjChainMmaOk(r) != 0u) {
		const uint32_t row_blks = (r->rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS;
		return LinearSkl2_std_proj_head_mma_128(
			r->out_dim / LM_PROJECT_MMA_OUTPUTS, r->heads, row_blks, 0u, 1u, stream,
			r->input_bf16, r->weight_bf16, r->output_bf16, r->heads, r->rows,
			r->in_dim, r->out_dim, r->input_head_dim, r->input_offset, r->out_head_stride);
	}
	return LmPerHeadProjectRowsLaunchC(
		r->in_dim, r->out_dim, r->input_head_dim, r->input_offset, r->out_head_stride,
		r->input_bf16, r->weight_bf16, r->output_bf16, r->heads, r->rows, stream);
}

#define LmPerHeadProjectChainLaunchC(idim, odim, ihd, ioff, ohs, ibf, wbf, obf, hds, rws, sm, rex, fmma) \
	LmProjChainRun(&(const LmProjChainReq){ \
		(ibf), (wbf), (obf), (idim), (odim), (ihd), (ioff), (ohs), (hds), (rws), (rex), (fmma) }, (sm))
