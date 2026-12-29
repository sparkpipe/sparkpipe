#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "inference/kernels/head_skl2.h"
#include "inference/kernels/moe_local.h"
#include "inference/runner/stage_model_gpu.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

typedef struct SgsTensorSpec
{
	const char *name, *dtype;
	uint64_t bytes;
	const void **dst;
} SgsTensorSpec;

typedef struct SgsMxfpWeight
{
	const uint8_t *w;
	const uint8_t *s;
} SgsMxfpWeight;

typedef struct SgsMxfpSpec
{
	SgsMxfpWeight *dst;
	const char *name;
	uint64_t rows, cols;
} SgsMxfpSpec;

typedef struct SgsGemm
{
	uint32_t rows, k, n, exact, sms;
} SgsGemm;

typedef struct SgsMxfpCall
{
	const uint16_t *src;
	uint16_t *dst;
	uint32_t rows, in_dim, out_dim, exact, sms, layer;
	const char *site;
} SgsMxfpCall;

typedef struct SgsHeadCfg
{
	bool untied_only;
	float softcap, scale;
	uint32_t tp, vocab, hidden, slot_grain;
} SgsHeadCfg;

#define SGS_T(NAME, DTYPE, BYTES, DST) { (NAME), (DTYPE), (uint64_t)(BYTES), (const void **)&(DST) }
#define SGS_MX(NAME, ROWS, COLS, DST) { &(DST), (NAME), (uint64_t)(ROWS), (uint64_t)(COLS) }
#define SGS_S(DST, BYTES) { (void **)&(DST), (uint64_t)(BYTES) }
#define SGS_ADD_TENSORS(T, ARR) SgsAddTensors((T), (ARR), (uint32_t)CUDA_STAGE_ARRAY_LEN(ARR))
#define SGS_ADD_MXFP(T, ARR) SgsAddMxfp((T), (ARR), (uint32_t)CUDA_STAGE_ARRAY_LEN(ARR))
#define SGS_PLACE_AT(ARR, BASE, CUR) SgsPlaceAt((ARR), CUDA_STAGE_ARRAY_LEN(ARR), (BASE), (CUR))

static inline void SgsFillOnes64(float out[64])
{
	for ( uint32_t i = 0u; i < 64u; ++i )
		out[i] = 1.0f;
}

static inline SparkStatus SgsUploadOnesAsync(float *dst_dev, uint64_t count, SparkGpuStream stream)
{
	float chunk[64];
	SgsFillOnes64(chunk);
	for ( uint64_t off = 0u; off < count; off += 64u )
	{
		const uint64_t n = (count - off) > 64u ? 64u : (count - off);
		if ( SparkGpuMemcpyAsync(dst_dev + off, chunk, (size_t)(n * sizeof(float)),
				SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline void SgsAddTensors(CudaStageTensors *t, const SgsTensorSpec *items, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
		CudaStageTensorsAdd(t, items[i].name, items[i].dtype, items[i].bytes, items[i].dst, 0u);
}

static inline void SgsAddMxfp(CudaStageTensors *t, const SgsMxfpSpec *items, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
	{
		const SgsMxfpSpec *it = &items[i];
		CudaStageTensorsAdd(t, it->name, "fp8_e4m3", it->rows * it->cols, (const void **)&it->dst->w, 0u);
		CudaStageTensorsAddScaled(t, it->name, ".scale", "u8", it->rows * (it->cols / 32u),
			(const void **)&it->dst->s, 0u);
	}
}

static inline void SgsAddNvfp(
	CudaStageTensors *t, const char *dtype, const uint64_t d[3], const char * const nm[6], const uint8_t ** const p[6])
{
	const uint64_t b13 = d[0] * d[2] * (d[1] / 2u), s13 = d[0] * (sizeof(float) + d[2] * (d[1] / 16u));
	const uint64_t b2 = d[0] * d[1] * (d[2] / 2u), s2 = d[0] * (sizeof(float) + d[1] * (d[2] / 16u));
	const SgsTensorSpec ts[] = {
		{ nm[0], dtype, b13, (const void **)p[0] }, { nm[1], "u8", s13, (const void **)p[1] },
		{ nm[2], dtype, b13, (const void **)p[2] }, { nm[3], "u8", s13, (const void **)p[3] },
		{ nm[4], dtype, b2, (const void **)p[4] }, { nm[5], "u8", s2, (const void **)p[5] }
	};
	SGS_ADD_TENSORS(t, ts);
}

static inline SparkStatus SgsLinear(
	const uint16_t *w, const uint16_t *src, uint16_t *dst, const SgsGemm *g, SparkGpuStream stream)
{
	const bool can_stream = (g->exact == 0u) && (g->rows > 8u);
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, (float *)0,
		g->rows, g->k, g->n, can_stream, g->exact, g->sms, stream) == LM_LAUNCH_OK
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus SgsLinearOut(
	const uint16_t *w, const uint16_t *src, float *dst, const SgsGemm *g, SparkGpuStream stream)
{
	const bool can_stream = (g->exact == 0u) && (g->rows > 8u);
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, (uint16_t *)0, dst,
		g->rows, g->k, g->n, can_stream, g->exact, g->sms, stream) == LM_LAUNCH_OK
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus SgsMxfpLinear(
	const char *tag, const SgsMxfpWeight *m, const SgsMxfpCall *c, SparkGpuStream stream)
{
	const LmScaleTensor sc = LmScaleTensorBlockUe8m0(m->s, 1u, c->out_dim, c->in_dim, 1u, 32u);
	const bool aligned = (c->in_dim % 128u) == 0u;
	const bool can_stream = (c->exact == 0u) && aligned && (c->rows > LM_SKINNY_ROWS_WIDE);
	const uint32_t row_exact = (c->exact != 0u || !aligned) ? 1u : 0u;
	const int32_t st = LmLinearDispatchC(LM_FMT_MXFP8, m->w, sc, c->src, c->dst, 0,
		c->rows, c->in_dim, c->out_dim, can_stream, row_exact, c->sms, stream);
	return CudaStageCheckLaunch(tag, st, c->site, c->layer, false);
}

static inline uint64_t SgsPlaceAt(
	const CudaStageSlice *slices, size_t count, uint8_t *base, uint64_t cursor)
{
	const uint64_t mask = (uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
	for ( size_t i = 0u; i < count; ++i )
	{
		cursor = (cursor + mask) & ~mask;
		if ( base != 0 )
			*slices[i].target = slices[i].bytes != 0u ? base + cursor : 0;
		cursor += slices[i].bytes;
	}
	return cursor;
}

static inline void SgsFillInvFreq(
	float *out, uint32_t half_dim, uint32_t full_dim, double theta, double factor)
{
	const double pi2 = 6.283185307179586476925286766559, low_wl = 1048576.0, high_wl = 32768.0;
	for ( uint32_t i = 0u; i < half_dim; ++i )
	{
		double f = 1.0 / pow(theta, (double)(2u * i) / (double)full_dim);
		if ( factor > 0.0 )
		{
			const double wl = pi2 / f;
			if ( wl > low_wl )
				f /= factor;
			else if ( wl >= high_wl )
			{
				const double sm = (low_wl / wl - 1.0) / 31.0;
				f = (1.0 - sm) * (f / factor) + sm * f;
			}
		}
		out[i] = (float)f;
	}
}

static inline SparkStatus SgsPrenormedHead(
	const char *tag, CudaStagePackStateC *ps, const SgsHeadCfg *cfg, SparkStageRunnerModelGeometry *g)
{
	g->tree_verify = 1u;
	if ( cfg->slot_grain != 0u )
		g->tree_slot_grain = cfg->slot_grain;
	g->head_prenormed = 1u;
	g->logit_softcap = cfg->softcap;
	g->logit_scale = cfg->scale;
	g->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	return CudaStageHeadCheckC(tag, &ps->pack, cfg->tp, cfg->vocab, cfg->hidden, g, false, cfg->untied_only, true);
}

static inline bool SgsValidStep(
	const CudaStageState *b, const SparkStageRunnerStep *step, bool check_ptrs, bool check_seqs)
{
	if ( !b || !step || b->kv_attached == 0u )
		return false;
	if ( step->rows == 0u || step->rows > b->max_rows )
		return false;
	if ( check_seqs && (step->sequences == 0u || step->sequences > b->slots) )
		return false;
	if ( !check_ptrs )
		return true;
	return step->hidden_bf16 != 0 && step->positions != 0 && step->context_length != 0 && step->sequence_of_row != 0;
}

static inline SparkStatus SgsZeroRingLayers(
	uint8_t *slot_base, uint64_t layer_bytes, size_t fill_bytes, uint32_t layers, SparkGpuStream stream)
{
	for ( uint32_t m = 0u; m < layers; ++m )
		if ( SparkGpuMemsetAsync(slot_base + (uint64_t)m * layer_bytes, 0, fill_bytes, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus SgsMaxlocAllReduce(
	const CudaStageState *b, float *val_f32, uint32_t *tok_u32, uint64_t *maxloc_u64, SparkGpuStream stream)
{
	if ( HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_maxloc_pack_pdl_f32_u32, 1u, 1u, 256u, 0u, stream,
			SG_P(val_f32), SG_P(tok_u32), SG_P(maxloc_u64), SG_U32(1u)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	const SparkStatus st = CudaStageRound(b, stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64, 1u, 0u, maxloc_u64, maxloc_u64);
	if ( st != SPARK_STATUS_OK )
		return st;
	return HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_maxloc_unpack_pdl_u64, 1u, 1u, 256u, 0u, stream,
		SG_P(maxloc_u64), SG_P(tok_u32), SG_P(val_f32), SG_U32(1u)) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline bool SgsCopyH2D(void *dst, const void *src, size_t bytes, SparkGpuStream stream)
{
	return SparkGpuMemcpyAsync(dst, src, bytes, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) == SPARK_GPU_SUCCESS;
}

static inline bool SgsCopyD2H(void *dst, const void *src, size_t bytes, SparkGpuStream stream)
{
	return SparkGpuMemcpyAsync(dst, src, bytes, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) == SPARK_GPU_SUCCESS;
}

static inline bool SgsCopyD2D(void *dst, const void *src, size_t bytes, SparkGpuStream stream)
{
	return SparkGpuMemcpyAsync(dst, src, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) == SPARK_GPU_SUCCESS;
}

static inline SparkStatus SgsBindLayerIndex(
	const char *tag, CudaStagePackStateC *ps, SparkWeightdLazyPack *lp, uint32_t idx, CudaStageTensors *t)
{
	char prefix[32];
	snprintf(prefix, sizeof(prefix), "layers.%u.", idx);
	return CudaStageBindTensorsC(tag, &ps->pack, lp, prefix, t);
}

static inline uint32_t SgsGreedyAccept(
	const uint32_t *draft_toks, const uint32_t *target_toks, uint32_t count, uint32_t *bonus_out)
{
	uint32_t acc = 0u;
	while ( acc < count && draft_toks[acc] == target_toks[acc] )
		++acc;
	*bonus_out = target_toks[acc];
	return acc;
}
