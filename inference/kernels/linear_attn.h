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
_Static_assert(sizeof(LmCausalConvStreamsC) == 112u && _Alignof(LmCausalConvStreamsC) == 8u, "LmCausalConvStreamsC");
static inline uint64_t LmDeltaRuleSnapshotBytes(uint32_t kh, uint32_t kd, uint32_t vd)
{
	return (uint64_t)LM_DELTA_SNAPSHOT_MAX * kh * kd * vd * sizeof(float);
}
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"
#define LM_DCD_P uint32_t vd, uint32_t cs, uint8_t *sp, uint32_t sb, const uint32_t *si, \
	const uint32_t *srb, const uint32_t *src, const uint16_t *q, const uint16_t *k, const uint16_t *v, \
	const float *fg, const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq, \
	uint32_t cmt, const uint32_t *sri, SparkGpuStream sm
static inline SparkGpuError lm_delta_chunk_disp(LM_DCD_P)
{
	if (!seq || !kh || !vd || vd > 128u)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ((cs != 16u && cs != 32u && cs != 64u && cs != 128u))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (vd < cs || (vd % cs))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	uint32_t vg = cs / 16u, sh = (12432u + 2u * vg * (8u / vg - 1u) * 256u) * 4u, gz = vd / cs;
	if (cs == 16u)
		return AttnSharedSkl2_sh_delta_rule_chunk_16(seq, kh, gz, sh, 1u, sm,
			sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri);
	if (cs == 32u)
		return AttnSharedSkl2_sh_delta_rule_chunk_32(seq, kh, gz, sh, 1u, sm,
			sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri);
	if (cs == 64u)
		return AttnSharedSkl2_sh_delta_rule_chunk_64(seq, kh, gz, sh, 1u, sm,
			sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri);
	return AttnSharedSkl2_sh_delta_rule_chunk_128(seq, kh, gz, sh, 1u, sm,
		sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri);
}
#define LmDeltaRuleChunkDispatchC lm_delta_chunk_disp
#define LM_DCL_P uint32_t vd, uint8_t *sp, uint32_t sb, const uint32_t *si, const uint32_t *srb, \
	const uint32_t *src, const uint16_t *q, const uint16_t *k, const uint16_t *v, const float *fg, \
	const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq, uint32_t cmt, \
	const uint32_t *sri, SparkGpuStream sm
static inline SparkGpuError lm_delta_chunk_run(LM_DCL_P)
{
	uint32_t cs = kh <= 24u ? 64u : 128u;
	if (kh <= 12u)
		cs = kh <= 8u ? 16u : 32u;
	while (cs > 16u && (vd < cs || (vd % cs)))
		cs >>= 1u;
	return lm_delta_chunk_disp(vd, cs, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sm);
}
#define LmDeltaRuleChunkLaunchC lm_delta_chunk_run
#define LM_DCO_P LM_DCL_P, const uint32_t *sl, const uint32_t *ss, float *sn
static inline SparkGpuError lm_delta_col_run(LM_DCO_P)
{
	if (!seq || !kh || !vd)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (vd > 128u || (vd % LM_WARP_LANES))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_delta_rule_column_128(seq, kh, vd / LM_WARP_LANES, 0u, 1u, sm,
		sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sl, ss, sn);
}
#define LmDeltaRuleColumnLaunchC lm_delta_col_run
#define LM_DRL_P uint32_t vd, uint32_t rw, uint8_t *sp, uint32_t sb, const uint32_t *si, \
	const uint32_t *srb, const uint32_t *src, const uint16_t *q, const uint16_t *k, const uint16_t *v, \
	const float *fg, const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq, uint32_t cmt, \
	const uint32_t *sri, SparkGpuStream sm, const uint32_t *sl, const uint32_t *ss, float *sn
static inline SparkGpuError lm_delta_run(LM_DRL_P)
{
	if (!seq || !kh)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (cmt && !src && !sl && !ss) {
		if ((uint64_t)rw >= (uint64_t)seq * (LM_DELTA_CHUNK * 8u))
			return lm_delta_chunk_run(vd, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sm);
	}
	if (!sl && !ss && vd == 4u * LM_WARP_LANES) {
		struct {
			uint8_t *sp;
			const uint32_t *si, *srb, *src;
			const uint16_t *q, *k, *v;
			const float *fg, *wg;
			uint16_t *o;
			const uint32_t *sri;
			uint32_t sb, p0, kh, vhk, seq, cmt, p1, p2;
		} d = {sp, si, srb, src, q, k, v, fg, wg, o, sri, sb, 0u, kh, vhk, seq, cmt, 0u, 0u};
		const SparkGpuArg ga[1] = {SparkGpuArgBuf(&d, 128u, 8u)};
		return AttnSharedSkl2LaunchArgs(ATTNSHAREDSKL2_sh_delta_reg_128, seq, kh, 8u, 128u, 1u, 0u, sm, ga, 1u);
	}
	return lm_delta_col_run(vd, sp, sb, si, srb, src, q, k, v, fg, wg, o, kh, vhk, seq, cmt, sri, sm, sl, ss, sn);
}
#define LmDeltaRuleLaunchC lm_delta_run
#define LM_CVT_P uint32_t wf, uint32_t dl, uint16_t *wn, const uint32_t *si, const uint32_t *rb, \
	const uint32_t *rc, const uint16_t *in, const void *w, uint16_t *o, uint32_t ch, uint32_t sq, \
	uint32_t cm, const uint32_t *ri, SparkGpuStream sm
static inline SparkGpuError lm_conv_tiled(LM_CVT_P)
{
	uint32_t gt = (ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
	if (wf)
		return AttnSharedSkl2_sh_causal_conv_tiled_4_swish_f32(sq, gt, 1u, 0u, 1u, sm,
			wn, si, rb, rc, in, w, o, ch, sq, cm, ri);
	if (dl == 3u)
		return AttnSharedSkl2_sh_causal_conv_tiled_4_d3_swish_bf16(sq, gt, 1u, 0u, 1u, sm,
			wn, si, rb, rc, in, w, o, ch, sq, cm, ri);
	return AttnSharedSkl2_causal_conv_tiled_4_swish_bf16_pdl(sq, gt, 1u, 0u, 1u, sm,
		wn, si, rb, rc, in, w, o, ch, sq, cm, ri);
}
#define LM_CVL_P uint32_t k, uint32_t ac, uint32_t wf, uint32_t dl, uint16_t *wn, const uint32_t *si, \
	const uint32_t *rb, const uint32_t *rc, const uint16_t *in, const void *w, uint16_t *o, uint32_t ch, \
	uint32_t sq, uint32_t cm, const uint32_t *ri, uint32_t rw, SparkGpuStream sm, const uint32_t *pr
static inline SparkGpuError lm_conv_run(LM_CVL_P)
{
	if (k != 4u || ac != LM_CONV_SWISH || (dl != 1u && dl != 3u))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (!pr && rw > LM_CAUSAL_CONV_SERIAL_ROWS * sq)
		return lm_conv_tiled(wf, dl, wn, si, rb, rc, in, w, o, ch, sq, cm, ri, sm);
	uint32_t gs = (ch + LM_CAUSAL_CONV_TILE_THREADS - 1u) / LM_CAUSAL_CONV_TILE_THREADS;
	if (wf)
		return AttnSharedSkl2_sh_causal_conv_serial_4_swish_f32(sq, gs, 1u, 0u, 1u, sm,
			wn, si, rb, rc, in, w, o, ch, sq, cm, ri, pr);
	if (dl == 3u)
		return AttnSharedSkl2_sh_causal_conv_serial_4_d3_swish_bf16(sq, gs, 1u, 0u, 1u, sm,
			wn, si, rb, rc, in, w, o, ch, sq, cm, ri, pr);
	return AttnSharedSkl2_causal_conv_serial_256_4_swish_bf16_pdl(sq, gs, 1u, 0u, 1u, sm,
		wn, si, rb, rc, in, w, o, ch, sq, cm, ri, pr);
}
#define LmCausalConvLaunchC lm_conv_run
#define LM_CVS_P uint32_t k, uint32_t ac, uint32_t wf, const LmCausalConvStreamsC *st, const uint32_t *si, \
	const uint32_t *rb, const uint32_t *rc, uint32_t sq, uint32_t cm, const uint32_t *ri, uint32_t rw, \
	SparkGpuStream sm, const uint32_t *pr
#define LM_CFO_P uint32_t k, uint32_t ac, uint32_t wf, const LmCausalConvStreamsC *st, uint32_t sq, \
	uint32_t rw, uint32_t gs, const uint32_t *pr
static inline uint32_t lm_conv_fast_ok(LM_CFO_P)
{
	if (k != 4u || ac != LM_CONV_SWISH || !sq)
		return 0u;
	if (!st->channels[0] || !st->channels[1] || !st->channels[2])
		return 0u;
	if (!pr && rw > LM_CAUSAL_CONV_SERIAL_ROWS * sq)
		return 0u;
	return (uint64_t)sq * gs * LM_CAUSAL_CONV_STREAMS <= 20u && (wf || !pr);
}
static inline SparkGpuError lm_conv_streams(LM_CVS_P)
{
	uint32_t c0 = st->channels[0] > st->channels[1] ? st->channels[0] : st->channels[1];
	uint32_t cx = c0 > st->channels[2] ? c0 : st->channels[2];
	uint32_t gs = (cx + LM_CAUSAL_CONV_TILE_THREADS - 1u) / LM_CAUSAL_CONV_TILE_THREADS;
	if (lm_conv_fast_ok(k, ac, wf, st, sq, rw, gs, pr))
		return wf
			? AttnSharedSkl2_sh_causal_conv_3s_serial_4_swish_f32(
				sq, gs, 3u, 0u, 1u, sm, st, si, rb, rc, sq, cm, ri, pr)
			: AttnSharedSkl2_sh_causal_conv_3s_serial_4_swish_bf16(
				sq, gs, 3u, 0u, 1u, sm, st, si, rb, rc, sq, cm, ri, pr);
	for (uint32_t i = 0u; i < LM_CAUSAL_CONV_STREAMS; ++i) {
		SparkGpuError e = lm_conv_run(k, ac, wf, 1u, st->window[i], si, rb, rc, st->input_bf16[i],
			st->weight[i], st->output_bf16[i], st->channels[i], sq, cm, ri, rw, sm, pr);
		if (e != SPARK_GPU_SUCCESS)
			return e;
	}
	return SPARK_GPU_SUCCESS;
}
#define LmCausalConvStreamsLaunchC lm_conv_streams
#endif
