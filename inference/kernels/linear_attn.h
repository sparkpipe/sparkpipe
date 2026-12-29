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

typedef enum LmConvActivation { LM_CONV_NONE = 0, LM_CONV_SWISH = 1, LM_CONV_SWISH_ONCE = 2 } LmConvActivation;
typedef struct LmCausalConvStreamsC {
	uint16_t *window[LM_CAUSAL_CONV_STREAMS];
	const uint16_t *input_bf16[LM_CAUSAL_CONV_STREAMS];
	const void *weight[LM_CAUSAL_CONV_STREAMS];
	uint16_t *output_bf16[LM_CAUSAL_CONV_STREAMS];
	uint32_t channels[LM_CAUSAL_CONV_STREAMS];
} LmCausalConvStreamsC;
_Static_assert(sizeof(LmCausalConvStreamsC) == 112u && _Alignof(LmCausalConvStreamsC) == 8u,
	"LmCausalConvStreamsC blob ABI");
static inline uint64_t LmDeltaRuleSnapshotBytes(uint32_t kh, uint32_t kd,
	uint32_t vd) { return (uint64_t)LM_DELTA_SNAPSHOT_MAX * kh * kd * vd * sizeof(float); }

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmDeltaRuleChunkDispatchC(uint32_t vd, uint32_t cs, uint8_t *sp, uint32_t sb,
	const uint32_t *si, const uint32_t *srb, const uint32_t *src, const uint16_t *q, const uint16_t *k,
		const uint16_t *v, const float *fg, const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq,
			uint32_t cmt, const uint32_t *sri, SparkGpuStream sm)
{
	if ( seq == 0u || kh == 0u || vd == 0u || vd > 128u || (cs != 16u && cs != 32u && cs != 64u && cs != 128u) ||
		 vd < cs || (vd % cs) != 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t vg = cs / 16u, ks = 8u / vg, sh = (12432u + 2u * vg * (ks - 1u) * 256u) * 4u, gz = vd / cs;
	if ( cs == 16u ) return AttnSharedSkl2_sh_delta_rule_chunk_16(seq, kh, gz, sh, 1u, sm, sp, sb, si, srb, src, q,
		k, v, fg, wg, o, kh, vhk, seq, cmt, sri);
	if ( cs == 32u ) return AttnSharedSkl2_sh_delta_rule_chunk_32(seq, kh, gz, sh, 1u, sm, sp, sb, si, srb, src, q,
		k, v, fg, wg, o, kh, vhk, seq, cmt, sri);
	if ( cs == 64u ) return AttnSharedSkl2_sh_delta_rule_chunk_64(seq, kh, gz, sh, 1u, sm, sp, sb, si, srb, src, q,
		k, v, fg, wg, o, kh, vhk, seq, cmt, sri);
	return AttnSharedSkl2_sh_delta_rule_chunk_128(seq, kh, gz, sh, 1u, sm, sp, sb, si, srb, src, q, k, v, fg, wg, o,
		kh, vhk, seq, cmt, sri);
}

static inline SparkGpuError LmDeltaRuleChunkLaunchC(uint32_t vd, uint8_t *sp, uint32_t sb, const uint32_t *si,
	const uint32_t *srb, const uint32_t *src, const uint16_t *q, const uint16_t *k, const uint16_t *v,
		const float *fg, const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq, uint32_t cmt,
			const uint32_t *sri, SparkGpuStream sm)
{
	uint32_t cs = kh <= 8u ? 16u : kh <= 12u ? 32u : kh <= 24u ? 64u : 128u;
	while ( cs > 16u && (vd < cs || (vd % cs) != 0u) ) cs >>= 1u;
	return LmDeltaRuleChunkDispatchC(vd, cs, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sm);
}

static inline SparkGpuError LmDeltaRuleColumnLaunchC(uint32_t vd, uint8_t *sp, uint32_t sb, const uint32_t *si,
	const uint32_t *srb, const uint32_t *src, const uint16_t *q, const uint16_t *k, const uint16_t *v,
		const float *fg, const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq, uint32_t cmt,
			const uint32_t *sri, SparkGpuStream sm, const uint32_t *sl, const uint32_t *ss, float *sn)
{ return (seq == 0u || kh == 0u || vd == 0u || vd > 128u || (vd % LM_WARP_LANES) != 0u)
	? SPARK_GPU_ERROR_INVALID_VALUE : AttnSharedSkl2_sh_delta_rule_column_128(seq, kh, vd / LM_WARP_LANES, 0u, 1u,
		sm, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sl, ss, sn); }

static inline SparkGpuError LmDeltaRuleLaunchC(uint32_t vd, uint32_t rows, uint8_t *sp, uint32_t sb,
	const uint32_t *si, const uint32_t *srb, const uint32_t *src, const uint16_t *q, const uint16_t *k,
		const uint16_t *v, const float *fg, const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq,
			uint32_t cmt, const uint32_t *sri, SparkGpuStream sm, const uint32_t *sl, const uint32_t *ss, float *sn)
{
	if ( seq == 0u || kh == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( cmt != 0u && src == 0 && (uint64_t)rows >= (uint64_t)seq * (LM_DELTA_CHUNK * 8u) && sl == 0 &&
		 ss == 0 ) return LmDeltaRuleChunkLaunchC(vd, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt,
			sri, sm);
	if ( sl == 0 && ss == 0 && vd == 4u * LM_WARP_LANES ) {
		struct {
			uint8_t *sp;
			const uint32_t *si;
			const uint32_t *srb;
			const uint32_t *src;
			const uint16_t *q;
			const uint16_t *k;
			const uint16_t *v;
			const float *fg;
			const float *wg;
			uint16_t *o;
			const uint32_t *sri;
			uint32_t sb;
			uint32_t pad0;
			uint32_t kh;
			uint32_t vhk;
			uint32_t seq;
			uint32_t cmt;
			uint32_t pad1;
			uint32_t pad2;
		} d = { sp, si, srb, src, q, k, v, fg, wg, o, sri, sb, 0u, kh, vhk, seq, cmt, 0u, 0u };
		const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 128u, 8u) };
		return AttnSharedSkl2LaunchArgs(ATTNSHAREDSKL2_sh_delta_reg_128, seq, kh, 8u, 128u, 1u, 0u, sm, ga, 1u);
	}
	return LmDeltaRuleColumnLaunchC(vd, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sm, sl,
		ss, sn);
}

static inline SparkGpuError LmCausalConvLaunchC(uint32_t k, uint32_t act, uint32_t wf32, uint32_t dil,
	uint16_t *win, const uint32_t *si, const uint32_t *srb, const uint32_t *src, const uint16_t *in, const void *w,
		uint16_t *o, uint32_t ch, uint32_t seq, uint32_t cmt, const uint32_t *sri, uint32_t rows, SparkGpuStream sm,
			const uint32_t *pr)
{
	if ( k != 4u || act != LM_CONV_SWISH || (dil != 1u && dil != 3u) ) return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t gs = (ch + LM_CAUSAL_CONV_TILE_THREADS - 1u) / LM_CAUSAL_CONV_TILE_THREADS,
		gt = (ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
	if ( pr != 0 || rows <= LM_CAUSAL_CONV_SERIAL_ROWS * seq )
		return wf32 != 0u ? AttnSharedSkl2_sh_causal_conv_serial_4_swish_f32(seq, gs, 1u, 0u, 1u, sm, win, si, srb,
			src, in, w, o, ch, seq, cmt, sri, pr)
			: dil == 3u ? AttnSharedSkl2_sh_causal_conv_serial_4_d3_swish_bf16(seq, gs, 1u, 0u, 1u, sm, win, si,
				srb, src, in, w, o, ch, seq, cmt, sri, pr)
			: AttnSharedSkl2_causal_conv_serial_256_4_swish_bf16_pdl(seq, gs, 1u, 0u, 1u, sm, win, si, srb, src, in,
				w, o, ch, seq, cmt, sri, pr);
	return wf32 != 0u ? AttnSharedSkl2_sh_causal_conv_tiled_4_swish_f32(seq, gt, 1u, 0u, 1u, sm, win, si, srb, src,
		in, w, o, ch, seq, cmt, sri)
		: dil == 3u ? AttnSharedSkl2_sh_causal_conv_tiled_4_d3_swish_bf16(seq, gt, 1u, 0u, 1u, sm, win, si, srb,
			src, in, w, o, ch, seq, cmt, sri)
		: AttnSharedSkl2_causal_conv_tiled_4_swish_bf16_pdl(seq, gt, 1u, 0u, 1u, sm, win, si, srb, src, in, w, o,
			ch, seq, cmt, sri);
}

static inline SparkGpuError LmCausalConvStreamsLaunchC(uint32_t k, uint32_t act, uint32_t wf32,
	const LmCausalConvStreamsC *st, const uint32_t *si, const uint32_t *srb, const uint32_t *src, uint32_t seq,
		uint32_t cmt, const uint32_t *sri, uint32_t rows, SparkGpuStream sm, const uint32_t *pr)
{
	const uint32_t c01 = st->channels[0] > st->channels[1] ? st->channels[0] : st->channels[1],
		cm = c01 > st->channels[2] ? c01 : st->channels[2],
			gs = (cm + LM_CAUSAL_CONV_TILE_THREADS - 1u) / LM_CAUSAL_CONV_TILE_THREADS;
	if ( k == 4u && act == LM_CONV_SWISH && seq != 0u && st->channels[0] != 0u && st->channels[1] != 0u &&
		 st->channels[2] != 0u && (pr != 0 || rows <= LM_CAUSAL_CONV_SERIAL_ROWS * seq) &&
			 (uint64_t)seq * gs * LM_CAUSAL_CONV_STREAMS <= 20u && (wf32 != 0u || pr == 0) )
		return wf32 != 0u ? AttnSharedSkl2_sh_causal_conv_3s_serial_4_swish_f32(seq, gs, LM_CAUSAL_CONV_STREAMS, 0u,
			1u, sm, st, si, srb, src, seq, cmt, sri, pr) : AttnSharedSkl2_sh_causal_conv_3s_serial_4_swish_bf16(seq,
				gs, LM_CAUSAL_CONV_STREAMS, 0u, 1u, sm, st, si, srb, src, seq, cmt, sri, pr);
	for ( uint32_t i = 0u; i < LM_CAUSAL_CONV_STREAMS; ++i )
	{ SparkGpuError e = LmCausalConvLaunchC(k, act, wf32, 1u, st->window[i], si, srb, src, st->input_bf16[i],
		st->weight[i], st->output_bf16[i], st->channels[i], seq, cmt, sri, rows, sm, pr);
		if ( e != SPARK_GPU_SUCCESS ) return e;
	}
	return SPARK_GPU_SUCCESS;
}
#endif
