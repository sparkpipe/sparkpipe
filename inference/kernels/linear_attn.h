#pragma once
#include "inference/kernels/norm.h"
#include "runtime/launch.h"
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

#define LM_DELTA_SNAPSHOT_MAX 8u
#define LM_DELTA_COLUMN_WARPS 4u
#define LM_DELTA_COLUMN_THREADS (LM_DELTA_COLUMN_WARPS * LM_WARP_LANES)
#define LM_DELTA_COLUMN_RING 3u
#define LM_DELTA_CHUNK 16u
#define LM_DELTA_CHUNK_THREADS 256u
#define LM_DELTA_CHUNK_SPLIT 4u
#define LM_CAUSAL_CONV_STREAMS 3u
#define LM_CAUSAL_CONV_TILE_THREADS 256u
#define LM_CAUSAL_CONV_TILE_CHANNELS 32u
#define LM_CAUSAL_CONV_TILE_ROWS 64u
#define LM_CAUSAL_CONV_SERIAL_ROWS 4u

typedef enum LmConvActivation {
	LM_CONV_NONE = 0,
	LM_CONV_SWISH = 1,
	LM_CONV_SWISH_ONCE = 2
} LmConvActivation;

typedef struct LmCausalConvStreamsC {
	uint16_t *window[LM_CAUSAL_CONV_STREAMS];
	const uint16_t *input_bf16[LM_CAUSAL_CONV_STREAMS];
	const void *weight[LM_CAUSAL_CONV_STREAMS];
	uint16_t *output_bf16[LM_CAUSAL_CONV_STREAMS];
	uint32_t channels[LM_CAUSAL_CONV_STREAMS];
} LmCausalConvStreamsC;
_Static_assert(sizeof(LmCausalConvStreamsC) == 112u && _Alignof(LmCausalConvStreamsC) == 8u,
	"LmCausalConvStreamsC blob ABI");

static inline uint64_t LmDeltaRuleSnapshotBytes(uint32_t kh, uint32_t kd, uint32_t vd)
{
	return (uint64_t)LM_DELTA_SNAPSHOT_MAX * kh * kd * vd * sizeof(float);
}

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"

typedef struct LmDeltaReq {
	uint8_t *sp;
	const uint32_t *si, *srb, *src, *sri, *sl, *ss;
	const uint16_t *q, *k, *v;
	const float *fg, *wg;
	uint16_t *o;
	float *sn;
	uint32_t vd, cs, rows, sb, kh, vhk, seq, cmt;
	SparkGpuStream sm;
} LmDeltaReq;

static inline uint32_t LmDeltaChunkSizeOk(uint32_t cs)
{
	return cs == 16u || cs == 32u || cs == 64u || cs == 128u;
}

static inline uint32_t LmDeltaChunkValid(const LmDeltaReq *r)
{
	if ( r->seq == 0u || r->kh == 0u || r->vd == 0u || r->vd > 128u )
		return 0u;
	return LmDeltaChunkSizeOk(r->cs) && r->vd >= r->cs && (r->vd % r->cs) == 0u;
}

static inline SparkGpuError LmDeltaChunkRun(const LmDeltaReq *r)
{
	if ( !LmDeltaChunkValid(r) ) return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t vg = r->cs / 16u, ks = 8u / vg;
	const uint32_t sh = (12432u + 2u * vg * (ks - 1u) * 256u) * 4u, gz = r->vd / r->cs;
	if ( r->cs == 16u )
		return AttnSharedSkl2_sh_delta_rule_chunk_16(r->seq, r->kh, gz, sh, 1u, r->sm,
			r->sp, r->sb, r->si, r->srb, r->src, r->q, r->k, r->v, r->fg, r->wg, r->o, r->kh, r->vhk, r->seq, r->cmt, r->sri);
	if ( r->cs == 32u )
		return AttnSharedSkl2_sh_delta_rule_chunk_32(r->seq, r->kh, gz, sh, 1u, r->sm,
			r->sp, r->sb, r->si, r->srb, r->src, r->q, r->k, r->v, r->fg, r->wg, r->o, r->kh, r->vhk, r->seq, r->cmt, r->sri);
	if ( r->cs == 64u )
		return AttnSharedSkl2_sh_delta_rule_chunk_64(r->seq, r->kh, gz, sh, 1u, r->sm,
			r->sp, r->sb, r->si, r->srb, r->src, r->q, r->k, r->v, r->fg, r->wg, r->o, r->kh, r->vhk, r->seq, r->cmt, r->sri);
	return AttnSharedSkl2_sh_delta_rule_chunk_128(r->seq, r->kh, gz, sh, 1u, r->sm,
		r->sp, r->sb, r->si, r->srb, r->src, r->q, r->k, r->v, r->fg, r->wg, r->o, r->kh, r->vhk, r->seq, r->cmt, r->sri);
}

static inline uint32_t LmDeltaPickChunk(uint32_t kh)
{
	if ( kh <= 8u ) return 16u;
	if ( kh <= 12u ) return 32u;
	return kh <= 24u ? 64u : 128u;
}

static inline SparkGpuError LmDeltaChunk(LmDeltaReq r)
{
	r.cs = LmDeltaPickChunk(r.kh);
	while ( r.cs > 16u && (r.vd < r.cs || (r.vd % r.cs) != 0u) )
		r.cs >>= 1u;
	return LmDeltaChunkRun(&r);
}

static inline SparkGpuError LmDeltaCol(const LmDeltaReq *r)
{
	if ( r->seq == 0u || r->kh == 0u || r->vd == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( r->vd > 128u || (r->vd % LM_WARP_LANES) != 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_delta_rule_column_128(
		r->seq, r->kh, r->vd / LM_WARP_LANES, 0u, 1u, r->sm,
		r->sp, r->sb, r->si, r->srb, r->src, r->q, r->k, r->v,
		r->fg, r->wg, r->o, r->kh, r->vhk, r->seq, r->cmt, r->sri,
		r->sl, r->ss, r->sn);
}

static inline uint32_t LmDeltaUseChunk(const LmDeltaReq *r)
{
	if ( r->cmt == 0u || r->src != 0 || r->sl != 0 || r->ss != 0 )
		return 0u;
	return (uint64_t)r->rows >= (uint64_t)r->seq * (LM_DELTA_CHUNK * 8u);
}

static inline SparkGpuError LmDeltaReg128(const LmDeltaReq *r)
{
	struct {
		uint8_t *sp;
		const uint32_t *si, *srb, *src;
		const uint16_t *q, *k, *v;
		const float *fg, *wg;
		uint16_t *o;
		const uint32_t *sri;
		uint32_t sb, pad0, kh, vhk, seq, cmt, pad1, pad2;
	} d = {
		r->sp, r->si, r->srb, r->src, r->q, r->k, r->v, r->fg, r->wg,
		r->o, r->sri, r->sb, 0u, r->kh, r->vhk, r->seq, r->cmt, 0u, 0u
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 128u, 8u) };
	return AttnSharedSkl2LaunchArgs(
		ATTNSHAREDSKL2_sh_delta_reg_128, r->seq, r->kh, 8u, 128u, 1u, 0u, r->sm, ga, 1u);
}

static inline SparkGpuError LmDeltaRun(LmDeltaReq r)
{
	if ( r.seq == 0u || r.kh == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( LmDeltaUseChunk(&r) ) return LmDeltaChunk(r);
	if ( r.sl == 0 && r.ss == 0 && r.vd == 4u * LM_WARP_LANES ) return LmDeltaReg128(&r);
	return LmDeltaCol(&r);
}
#define LmDeltaRuleChunkDispatchC(vd, cs, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sm) \
	LmDeltaChunkRun(&(const LmDeltaReq){(sp), (si), (srb), (src), (sri), 0, 0, (q), (k), (v), \
		(fg), (wg), (o), 0, (vd), (cs), 0u, (sb), (kh), (vhk), (seq), (cmt), (sm)})
#define LmDeltaRuleChunkLaunchC(vd, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sm) \
	LmDeltaChunk((LmDeltaReq){(sp), (si), (srb), (src), (sri), 0, 0, (q), (k), (v), \
		(fg), (wg), (o), 0, (vd), 0u, 0u, (sb), (kh), (vhk), (seq), (cmt), (sm)})
#define LmDeltaRuleColumnLaunchC(vd, sp, sb, si, srb, src, q, k, v, fg, wg, o, \
	kh, vhk, seq, cmt, sri, sm, sl, ss, sn) \
	LmDeltaCol(&(const LmDeltaReq){(sp), (si), (srb), (src), (sri), (sl), (ss), (q), (k), (v), \
		(fg), (wg), (o), (sn), (vd), 0u, 0u, (sb), (kh), (vhk), (seq), (cmt), (sm)})
#define LmDeltaRuleLaunchC(vd, rw, sp, sb, si, srb, src, q, k, v, fg, wg, o, \
	kh, vhk, seq, cmt, sri, sm, sl, ss, sn) \
	LmDeltaRun((LmDeltaReq){(sp), (si), (srb), (src), (sri), (sl), (ss), (q), (k), (v), \
		(fg), (wg), (o), (sn), (vd), 0u, (rw), (sb), (kh), (vhk), (seq), (cmt), (sm)})

typedef struct LmConvReq {
	uint16_t *win, *o;
	const uint32_t *si, *srb, *src, *sri, *pr;
	const uint16_t *in;
	const void *w;
	const LmCausalConvStreamsC *st;
	uint32_t k, act, wf32, dil, ch, seq, cmt, rows;
	SparkGpuStream sm;
} LmConvReq;

static inline SparkGpuError LmConvTiled(const LmConvReq *r)
{
	const uint32_t gt = (r->ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
	if ( r->wf32 != 0u )
		return AttnSharedSkl2_sh_causal_conv_tiled_4_swish_f32(r->seq, gt, 1u, 0u, 1u, r->sm,
			r->win, r->si, r->srb, r->src, r->in, r->w, r->o, r->ch, r->seq, r->cmt, r->sri);
	if ( r->dil == 3u )
		return AttnSharedSkl2_sh_causal_conv_tiled_4_d3_swish_bf16(r->seq, gt, 1u, 0u, 1u, r->sm,
			r->win, r->si, r->srb, r->src, r->in, r->w, r->o, r->ch, r->seq, r->cmt, r->sri);
	return AttnSharedSkl2_causal_conv_tiled_4_swish_bf16_pdl(r->seq, gt, 1u, 0u, 1u, r->sm,
		r->win, r->si, r->srb, r->src, r->in, r->w, r->o, r->ch, r->seq, r->cmt, r->sri);
}

static inline SparkGpuError LmConvRun(const LmConvReq *r)
{
	if ( r->k != 4u || r->act != LM_CONV_SWISH || (r->dil != 1u && r->dil != 3u) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( r->pr == 0 && r->rows > LM_CAUSAL_CONV_SERIAL_ROWS * r->seq )
		return LmConvTiled(r);
	const uint32_t gs = (r->ch + LM_CAUSAL_CONV_TILE_THREADS - 1u) / LM_CAUSAL_CONV_TILE_THREADS;
	if ( r->wf32 != 0u )
		return AttnSharedSkl2_sh_causal_conv_serial_4_swish_f32(r->seq, gs, 1u, 0u, 1u, r->sm,
			r->win, r->si, r->srb, r->src, r->in, r->w, r->o, r->ch, r->seq, r->cmt, r->sri, r->pr);
	if ( r->dil == 3u )
		return AttnSharedSkl2_sh_causal_conv_serial_4_d3_swish_bf16(r->seq, gs, 1u, 0u, 1u, r->sm,
			r->win, r->si, r->srb, r->src, r->in, r->w, r->o, r->ch, r->seq, r->cmt, r->sri, r->pr);
	return AttnSharedSkl2_causal_conv_serial_256_4_swish_bf16_pdl(r->seq, gs, 1u, 0u, 1u, r->sm,
		r->win, r->si, r->srb, r->src, r->in, r->w, r->o, r->ch, r->seq, r->cmt, r->sri, r->pr);
}

static inline uint32_t LmConvFastOk(const LmConvReq *r, uint32_t gs)
{
	if ( r->k != 4u || r->act != LM_CONV_SWISH || r->seq == 0u ) return 0u;
	if ( r->st->channels[0] == 0u || r->st->channels[1] == 0u || r->st->channels[2] == 0u ) return 0u;
	if ( r->pr == 0 && r->rows > LM_CAUSAL_CONV_SERIAL_ROWS * r->seq ) return 0u;
	return (uint64_t)r->seq * gs * LM_CAUSAL_CONV_STREAMS <= 20u && (r->wf32 != 0u || r->pr == 0);
}

static inline SparkGpuError LmConvStreams(const LmConvReq *r)
{
	const uint32_t c01 = r->st->channels[0] > r->st->channels[1] ? r->st->channels[0] : r->st->channels[1];
	const uint32_t cm = c01 > r->st->channels[2] ? c01 : r->st->channels[2];
	const uint32_t gs = (cm + LM_CAUSAL_CONV_TILE_THREADS - 1u) / LM_CAUSAL_CONV_TILE_THREADS;
	if ( LmConvFastOk(r, gs) )
		return r->wf32 != 0u
			? AttnSharedSkl2_sh_causal_conv_3s_serial_4_swish_f32(
				r->seq, gs, LM_CAUSAL_CONV_STREAMS, 0u, 1u, r->sm, r->st, r->si, r->srb, r->src, r->seq, r->cmt, r->sri, r->pr)
			: AttnSharedSkl2_sh_causal_conv_3s_serial_4_swish_bf16(
				r->seq, gs, LM_CAUSAL_CONV_STREAMS, 0u, 1u, r->sm, r->st, r->si, r->srb, r->src, r->seq, r->cmt, r->sri, r->pr);
	for ( uint32_t i = 0u; i < LM_CAUSAL_CONV_STREAMS; ++i ) {
		LmConvReq one = *r;
		one.dil = 1u;
		one.win = r->st->window[i];
		one.in = r->st->input_bf16[i];
		one.w = r->st->weight[i];
		one.o = r->st->output_bf16[i];
		one.ch = r->st->channels[i];
		SparkGpuError e = LmConvRun(&one);
		if ( e != SPARK_GPU_SUCCESS ) return e;
	}
	return SPARK_GPU_SUCCESS;
}
#define LmCausalConvLaunchC(k, ac, wf, dl, wn, si, rb, rc, in, w, o, ch, sq, cm, ri, rw, sm, pr) \
	LmConvRun(&(const LmConvReq){(wn), (o), (si), (rb), (rc), (ri), (pr), (in), (w), 0, \
		(k), (ac), (wf), (dl), (ch), (sq), (cm), (rw), (sm)})
#define LmCausalConvStreamsLaunchC(k, ac, wf, st, si, rb, rc, sq, cm, ri, rw, sm, pr) \
	LmConvStreams(&(const LmConvReq){0, 0, (si), (rb), (rc), (ri), (pr), 0, 0, (st), \
		(k), (ac), (wf), 1u, 0u, (sq), (cm), (rw), (sm)})
#endif
