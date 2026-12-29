#pragma once

#include "sparkpipe/spark_cuda_stage_common.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/topk_group.h"
#include "inference/kernels/topk_warp.h"

#define SGP(x) SparkGpuArgP(x)
#define SGU(x) SparkGpuArgU32(x)
#define SGF(x) SparkGpuArgF32(x)
#define SGB SparkGpuArgBuf
#define S1D(gx, st) (gx), 1u, 1u, 0u, 1u, (st)
#define S2D(gx, gy, st) (gx), (gy), 1u, 0u, 1u, (st)
#define SLA1(gx, th, st, a, n) (gx), 1u, 1u, (th), 1u, 0u, (st), (a), (n)
#define SLA2(gx, gy, th, st, a, n) (gx), (gy), 1u, (th), 1u, 0u, (st), (a), (n)

#define STG_REQ(cond, code) do { if ( !(cond) ) SPARK_FAIL(code); } while ( 0 )
#define STG_GPU(expr) STG_REQ((expr) == SPARK_GPU_SUCCESS, SPARK_STATUS_INTERNAL_ERROR)
#define STG_LM(e) STG_REQ((e) == LM_LAUNCH_OK, SPARK_STATUS_INTERNAL_ERROR)
#define STG_OK(expr) do { SparkStatus s_ = (expr); if ( s_ ) return s_; } while ( 0 )
#define StageBaseC(s) ((const CudaStageState *)&(s)->pack.base)
#define StageCfg(T, s) ((const T *)(s)->pack.base.spec->cfg)
#define StageIsPeriod(c, i) (((i) % (c)->period) == (c)->phase)
#define StageNonPeriod(c, n) ((c)->layers - (n))
#define StageAlignCursor(c) (((uint64_t)(c) + 255u) & ~255ULL)

typedef CudaStageFrame StageStepFrame;
typedef struct StageBf16LinReq
{
	const uint16_t *w, *src;
	uint16_t *dst;
	uint32_t rows, k, n;
} StageBf16LinReq;
typedef struct StageNamedSpan
{
	const char *name;
	uint64_t elems;
	void *field;
} StageNamedSpan;
typedef struct StagePrefillRun
{
	uint32_t index, seq_id, row0, len, old_ctx;
} StagePrefillRun;
typedef void (*StagePrefillVisitFn)(void *ctx, const StagePrefillRun *run);

typedef struct StageDenseGuNvfpBlob
{
	const void *w1, *w3, *sc1, *sc3, *gs1, *gs3, *act, *wt, *gro, *rsrc;
	void *out;
	uint32_t rows, k_dim, n_dim, slots, mode;
	float limit;
} StageDenseGuNvfpBlob;
static_assert(sizeof(StageDenseGuNvfpBlob) == 112u, "StageDenseGuNvfpBlob ABI");

typedef struct StageFp8GuMmaBlob
{
	const void *weight, *scale;
	const uint16_t *act;
	uint16_t *out_inter;
	uint32_t rows, k_dim, ffn_rows, act_mode;
	float limit;
	uint32_t pad;
} StageFp8GuMmaBlob;
static_assert(sizeof(StageFp8GuMmaBlob) == 56u, "StageFp8GuMmaBlob ABI");

static inline uint64_t StagePlaceSpan(void *state, size_t off, const uint64_t *sz, size_t n, uint8_t *base)
{
	uint64_t cur = 0u;
	uint8_t *dst = (uint8_t *)state + off;
	for ( size_t i = 0u; i < n; ++i )
	{
		cur = StageAlignCursor(cur);
		if ( base )
		{
			void *p = sz[i] ? (void *)(base + cur) : 0;
			memcpy(dst + i * sizeof(void *), &p, sizeof(p));
		}
		cur += sz[i];
	}
	return cur;
}

static inline bool StageScanPrefill(
	const SparkStageRunnerStep *step, uint32_t max_seqs, uint32_t *cnt, StagePrefillVisitFn visit, void *ctx)
{
	if ( !step->sequences || step->sequences > max_seqs ) return false;
	if ( step->sequences == 1u && (!step->host_positions || !step->host_sequence_of_row) )
	{
		if ( step->gather_context < step->rows ) return false;
		visit(ctx, &(StagePrefillRun){ 0u, 0u, 0u, step->rows, step->gather_context - step->rows });
		*cnt = 1u;
		return true;
	}
	if ( !step->host_positions || !step->host_sequence_of_row ) return false;
	uint32_t r = 0u, s = 0u;
	while ( r < step->rows && s < step->sequences )
	{
		uint32_t seq = step->host_sequence_of_row[r], old = step->host_positions[r], r0 = r++;
		while ( r < step->rows && step->host_sequence_of_row[r] == seq && step->host_positions[r] == old + r - r0 ) ++r;
		visit(ctx, &(StagePrefillRun){ s++, seq, r0, r - r0, old });
	}
	*cnt = s;
	return r == step->rows && s == step->sequences;
}

static inline void StagePackPtrs(SparkGpuArg *d, const void *const *p, uint32_t n)
{
	for ( uint32_t i = 0u; i < n; ++i ) d[i] = SGP(p[i]);
}
static inline void StagePackU32s(SparkGpuArg *d, const uint32_t *v, uint32_t n)
{
	for ( uint32_t i = 0u; i < n; ++i ) d[i] = SGU(v[i]);
}

#define StageAddBf16(t, nm, el, fp) CudaStageTensorsAdd((t), (nm), "bf16", (uint64_t)(el) * 2u, (const void **)(fp), 0u)
#define StageAddF32(t, nm, el, fp) CudaStageTensorsAdd((t), (nm), "f32", (uint64_t)(el) * 4u, (const void **)(fp), 0u)
#define StageAddI64(t, nm, el, fp) CudaStageTensorsAdd((t), (nm), "i64", (uint64_t)(el) * 8u, (const void **)(fp), 0u)
#define StageBf16Tgt(w, dst, dim) ((LmSkinnyDenseTarget){ (w), (dst), 0, (dim), 0u, 0u, LmScaleTensorNone() })
#define StageBf16TgtStride(w, dst, dim) ((LmSkinnyDenseTarget){ (w), (dst), 0, (dim), (dim), 0u, LmScaleTensorNone() })
#define StageScaledTgt(w, dst, dim, sc) ((LmSkinnyDenseTarget){ (w), (dst), 0, (dim), (dim), 0u, (sc) })

static inline void StageAddF32Table(CudaStageTensors *t, const StageNamedSpan *it, size_t n)
{
	for ( size_t i = 0u; i < n; ++i ) StageAddF32(t, it[i].name, it[i].elems, it[i].field);
}
static inline void StageAddBf16Table(CudaStageTensors *t, const StageNamedSpan *it, size_t n)
{
	for ( size_t i = 0u; i < n; ++i ) StageAddBf16(t, it[i].name, it[i].elems, it[i].field);
}

static inline SparkStatus StageCheckBasePack(
	const char *tag, const SparkNamedPack *p, const SparkStageRunnerConfiguration *cf, const uint32_t d[3])
{
	STG_REQ(p && cf && cf->tp_degree && cf->tp_rank < cf->tp_degree &&
		!(d[2] % cf->tp_degree), SPARK_STATUS_INVALID_ARGUMENT);
	CudaStagePackCheck b[5] = {
		{ "tp_degree", cf->tp_degree }, { "tp_rank", cf->tp_rank },
		{ "hidden", d[0] }, { "layers", d[1] }, { "vocab_rows", d[2] / cf->tp_degree }
	};
	return CUDA_STAGE_PACK_EXPECT(tag, p, b);
}

static inline SparkStatus StageCheckMoePack(
	const char *tag, const SparkNamedPack *p, uint32_t rk, const uint32_t md[3], uint32_t *ef_out)
{
	uint32_t ef = md[1] == md[0] ? 0u : rk * md[1];
	CudaStagePackCheck m[4] = {
		{ "experts", md[0] }, { "local_experts", md[1] }, { "expert_first", ef }, { "top_k", md[2] }
	};
	STG_OK(CUDA_STAGE_PACK_EXPECT(tag, p, m));
	*ef_out = ef;
	return SPARK_STATUS_OK;
}

#define StageExpertRoutes(s, rows, tk, le, sms) \
	((LmLocalExpertRoutes){ (s)->group_row_offset, (s)->route_source_token, (s)->tile_prefix_up, \
		(s)->tile_prefix_down, (rows), (rows) * (tk), (tk), (le), (sms) })

#define STAGE_DEFINE_HYBRID_ARRANGE(Fn, StateT, CfgT, CfgFn, IsAttnFn) \
static inline SparkStatus Fn(void *model) \
{\
	StateT *s = (StateT *)model; \
	const CfgT *c = CfgFn(s); \
	uint32_t attn = 0u, rec = 0u; \
	for ( uint32_t i = 0u; i < c->layers; ++i ) \
	{\
		if ( IsAttnFn(c, i) ) s->layers[i].kv_index = attn++; \
		else s->layers[i].recurrent_index = rec++; \
	}\
	return SPARK_STATUS_OK; \
}
