#pragma once
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "inference/kernels/gemm.h"
#include "inference/kernels/weight_prefetch.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weight_codec.h"

typedef struct LmGemmGridC {
	uint32_t gx, gy, gz, mode_flags, rows_or_groups;
} LmGemmGridC;
typedef struct LmGemmReq {
	LmWeightFormat fmt_a, fmt_b;
	uint32_t tile_n, tile_k, stages, indirect_a, act_codec, inter_b;
	LmGemmArguments *args;
	const void *act, *weight;
	uint32_t packed_rows, tokens, top_k, groups, in_dim, out_dim, sms, grouped;
	SparkGpuStream stream;
} LmGemmReq;

static inline int32_t LmGemmCheckScale(uint32_t sg, const LmScaleTensor *sc, uint32_t g, uint32_t r, uint32_t k)
{
	if ( LmScaleTensorIsValid(sc) == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( !sg )
		return sc->encoding == LM_SCALE_ENCODING_NONE ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	if ( sc->encoding == LM_SCALE_ENCODING_NONE || sc->group_count != g || sc->row_count != r )
		return LM_LAUNCH_ERR_SHAPE;
	return (sc->input_dimension == k && sc->k_group_size == sg) ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
}
#define LmGemmValidateScaleTensorC LmGemmCheckScale
static inline int32_t LmGemmCheckDims(const LmGemmReq *r, uint32_t k_tail)
{
	const bool bad0 = (!r->args || !r->act || !r->weight || !r->packed_rows);
	const bool bad1 = (!r->tokens || !r->top_k || !r->groups || !r->sms);
	if ( bad0 || bad1 || !r->in_dim || !r->out_dim )
		return LM_LAUNCH_ERR_SHAPE;
	if ( r->inter_b && ((r->tile_k != 128u && r->tile_k != 32u) || (r->tile_n % 16u) != 0u) )
		return LM_LAUNCH_ERR_SHAPE;
	if ( r->inter_b && ((r->in_dim % r->tile_k) != 0u || (r->out_dim % 16u) != 0u) )
		return LM_LAUNCH_ERR_SHAPE;
	if ( !k_tail && (r->in_dim % r->tile_k) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( r->act_codec != SPARK_ACTIVATION_CODEC_NONE &&
		(r->in_dim % SparkActivationCodecGroupSize(r->act_codec)) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}
static inline int32_t LmGemmCheckGroup(const LmGemmReq *r)
{
	const LmGemmArguments *a = r->args;
	const bool ind_bad = r->indirect_a != 0u
		? (!r->grouped || !a->source_row_map || a->source_row_count != r->tokens)
		: (a->source_row_map || a->source_row_count);
	if ( ind_bad || (r->grouped && !a->group_row_offset) )
		return LM_LAUNCH_ERR_SHAPE;
	if ( r->grouped )
		return (r->groups > 1u && a->group_tile_prefix &&
			(uint64_t)r->tokens * r->top_k == r->packed_rows) ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	if ( r->groups != 1u || r->top_k != 1u || r->packed_rows != r->tokens || a->prefix_built )
		return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}
static inline int32_t LmGemmCheckOut(const LmGemmReq *r, LmFormatMeta ma, LmFormatMeta mb)
{
	LmGemmArguments *args = r->args, *a = args;
	if ( (args->output_bf16 == 0) == (args->output_f32 == 0) || (a->output_f32 && a->accumulate_bf16) )
		return LM_LAUNCH_ERR_OUTPUT;
	if ( !a->output_row_stride )
		a->output_row_stride = r->out_dim;
	if ( a->output_column_offset > a->output_row_stride ||
		r->out_dim > a->output_row_stride - a->output_column_offset )
		return LM_LAUNCH_ERR_OUTPUT;
	const uint32_t rows_a = r->indirect_a != 0u ? r->tokens : r->packed_rows;
	const int32_t st = LmGemmValidateScaleTensorC(ma.scale_group, &a->scale_a, 1u, rows_a, r->in_dim);
	if ( st != LM_LAUNCH_OK || r->inter_b )
		return st;
	return LmGemmValidateScaleTensorC(mb.scale_group, &a->scale_b, r->groups, r->out_dim, r->in_dim);
}
static inline int32_t LmGemmCheckShape(const LmGemmReq *r, uint32_t kt)
{
	int32_t st = LmGemmCheckDims(r, kt);
	if ( st == LM_LAUNCH_OK )
		st = LmGemmCheckGroup(r);
	return st == LM_LAUNCH_OK ? LmGemmCheckOut(r, LmFormatInfo(r->fmt_a), LmFormatInfo(r->fmt_b)) : st;
}
static inline LmGemmGridC LmGemmGrid(const LmGemmReq *r)
{
	LmGemmGridC g = { (r->out_dim + 63u) / 64u, (r->packed_rows + 63u) / 64u, 1u, 0u, r->packed_rows };
	if ( !r->grouped )
		return g;
	const uint64_t den = (uint64_t)r->groups * 64u;
	uint32_t sl = (uint32_t)(((uint64_t)r->packed_rows + den - 1u) / den);
	if ( sl < 1u )
		sl = 1u;
	if ( sl > 8u )
		sl = 8u;
	g.gy = r->groups;
	g.gz = sl;
	g.mode_flags = 1u | (sl << 8u);
	g.rows_or_groups = r->groups;
	return g;
}
static inline int32_t LmNvfpTile(const LmGemmArguments *a, const void *w, uint32_t rows, SparkGpuStream s)
{
	if ( !a->output_bf16 || a->output_f32 || a->accumulate_bf16 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( a->output_column_offset || a->output_row_stride != a->output_dimension )
		return LM_LAUNCH_ERR_SHAPE;
	if ( a->scale_b.row_group_stride_entries != a->input_dimension / 16u || ((uintptr_t)a->scale_b.data & 3u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	struct {
		const void *w, *act;
		void *out;
		const void *sc, *gs;
		uint32_t rows, in_dim, out_dim, sc_str;
	} d = {
		w, a->activation_bytes, a->output_bf16, a->scale_b.data, a->scale_b.global_data,
		rows, a->input_dimension, a->output_dimension, (uint32_t)a->scale_b.row_group_stride_entries
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 56u, 8u) };
	const SparkGpuError e = LinearSkl2LaunchArgs(LINEARSKL2_std_gemm_nvfp_sq,
		(a->output_dimension + 31u) >> 5u, (rows + 31u) >> 5u, 1u, 128u, 1u, 0u, s, ga, 1u);
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
static inline int32_t LmGemmSmall(const LmGemmReq *r, const SparkGpuArg *da, uint32_t rows)
{
	if ( rows <= 32u ) {
		const uint32_t bid = LmLinearSkl2GemmB32Id(r->fmt_b);
		if ( bid == UINT32_MAX )
			return LM_LAUNCH_ERR_SHAPE;
		return LinearSkl2LaunchArgs(bid, (r->out_dim + 63u) / 64u, 1u, 1u, 128u, 1u, 0u, r->stream, da, 15u)
			== SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	const uint64_t nt = ((uint64_t)r->out_dim + 127u) / 128u;
	if ( r->fmt_b == LM_FMT_NVFP4 && (rows <= 96u || (rows <= 128u && nt < 96u)) )
		return LmNvfpTile(r->args, r->weight, rows, r->stream);
	return LM_LAUNCH_ERR_SHAPE;
}
static inline int32_t LmGemmLarge(const LmGemmReq *r, const SparkGpuArg *da, uint32_t rows)
{
	const LmGemmArguments *a = r->args;
	const uint64_t mt = ((uint64_t)rows + 127u) / 128u, nt = ((uint64_t)r->out_dim + 127u) / 128u, tl = mt * nt;
	const bool bf = (r->fmt_b == LM_FMT_BF16 || r->fmt_b == LM_FMT_BF16_B32) && a->group_row_offset == 0;
	const bool contig = (!a->output_column_offset && a->output_row_stride == r->out_dim && !a->accumulate_bf16);
	if ( bf && contig && tl >= 24u && tl <= 0x7FFFFFFFull ) {
		const void *out_p = a->output_f32 != 0 ? (const void *)a->output_f32 : (const void *)a->output_bf16;
		const uint32_t kid = a->output_f32 != 0 ? LINEARSKL2_std_gemm_bf16_f32_128x128 : LINEARSKL2_std_gemm_bf16_128x128;
		const SparkGpuArg ba[6] = {
			SparkGpuArgP(r->weight), SparkGpuArgP(r->act), SparkGpuArgP(out_p),
			SparkGpuArgU32(rows), SparkGpuArgU32(r->in_dim), SparkGpuArgU32(r->out_dim)
		};
		return LinearSkl2LaunchArgs(kid, (uint32_t)tl, 1u, 1u, 256u, 1u, 98304u, r->stream, ba, 6u)
			== SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	uint32_t smem = 0u, qid = LmLinearSkl2GemmQ128Id(r->fmt_b, &smem);
	const bool q_ok = (r->fmt_b == LM_FMT_FP8 || r->fmt_b == LM_FMT_NVFP4 || (r->in_dim & 127u) == 0u);
	if ( qid != UINT32_MAX && tl >= 24u && (nt | mt) <= 65535u && q_ok )
		return LinearSkl2LaunchArgs(qid, (uint32_t)nt, (uint32_t)mt, 1u, 256u, 1u, smem, r->stream, da, 15u)
			== SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	return LM_LAUNCH_ERR_SHAPE;
}
static inline int32_t LmGemmFast(const LmGemmReq *r, LmGemmGridC g, uint32_t rg)
{
	const LmGemmArguments *a = r->args;
	const uintptr_t p_aw = (uintptr_t)r->act | (uintptr_t)r->weight;
	const uintptr_t p_out = (uintptr_t)a->output_bf16 | (uintptr_t)a->output_f32 | (uintptr_t)a->accumulate_bf16;
	if ( (g.mode_flags & 1u) != 0u || r->indirect_a || (r->in_dim & 63u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( ((r->out_dim | a->output_row_stride | a->output_column_offset) & 1u) != 0u ||
		(p_aw & 15u) != 0u || (p_out & 7u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const SparkGpuArg da[15] = {
		SparkGpuArgP(r->weight), SparkGpuArgP(r->act), SparkGpuArgP(a->output_bf16),
		SparkGpuArgP(a->output_f32), SparkGpuArgP(a->accumulate_bf16), SparkGpuArgP(a->scale_b.data),
		SparkGpuArgP(a->scale_b.global_data), SparkGpuArgP(a->group_row_offset),
		SparkGpuArgU32((uint32_t)a->scale_b.row_group_stride_entries), SparkGpuArgU32(rg),
		SparkGpuArgU32(g.rows_or_groups), SparkGpuArgU32(r->in_dim), SparkGpuArgU32(r->out_dim),
		SparkGpuArgU32(a->output_row_stride), SparkGpuArgU32(a->output_column_offset)
	};
	const uint32_t rows = g.rows_or_groups;
	if ( rows > 96u && (r->fmt_b != LM_FMT_NVFP4 || rows > 128u || (r->out_dim >> 7u) >= 96u) )
		return LmGemmLarge(r, da, rows);
	return LmGemmSmall(r, da, rows);
}
static inline int32_t LmGemmCellMma(const LmGemmReq *r, LmGemmGridC g, const uint32_t *sm, uint32_t sc)
{
	const LmGemmArguments *a = r->args;
	struct {
		const void *p[16];
	} segs;
	const uint64_t gb = (uint64_t)(r->in_dim / r->tile_k) * (r->out_dim / 16u) * 17u * (r->tile_k / 2u);
	memset(&segs, 0, sizeof(segs));
	segs.p[0] = r->weight;
	const SparkGpuError e = LinearSkl2_std_cell_mma_128(g.gx, g.gy, g.gz, 0u, 1u, r->stream,
		&segs, r->act, a->output_bf16, a->output_f32, a->accumulate_bf16, a->group_row_offset, sm, a->frame_error,
		gb, (uint64_t)0u, 0u, 0u, 0u, r->tile_k, g.mode_flags, g.rows_or_groups, sc,
		r->in_dim, r->out_dim, a->output_row_stride, a->output_column_offset);
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
static inline int32_t LmGemmDispatch(const LmGemmReq *r, LmFormatMeta mb, LmGemmGridC g)
{
	const LmGemmArguments *args = r->args, *a = args;
	const uint32_t indirect_a = r->indirect_a;
	const uint32_t *src_map = indirect_a != 0u ? args->source_row_map : (const uint32_t *)0;
	const uint32_t *sm = src_map;
	const uint32_t sc = r->indirect_a != 0u ? a->source_row_count : 0u;
	if ( r->inter_b )
		return LmGemmCellMma(r, g, sm, sc);
	const uint64_t elems = (uint64_t)r->out_dim * r->in_dim;
	const uint32_t rg = a->scale_b.row_group_size != 0u ? a->scale_b.row_group_size : 1u;
	if ( (g.mode_flags & 1u) == 0u && mb.stored_bits )
		LmWeightPrefetchNote(r->stream, r->weight, (elems * mb.stored_bits) / 8u);
	if ( (mb.stored_bits && elems > ((uint64_t)UINT32_MAX * 128u + 127u) / mb.stored_bits) ||
		a->scale_b.group_stride_entries > UINT32_MAX || a->scale_b.row_group_stride_entries > UINT32_MAX )
		return LM_LAUNCH_ERR_SHAPE;
	const int32_t fr = LmGemmFast(r, g, rg);
	if ( fr != LM_LAUNCH_ERR_SHAPE )
		return fr;
	const uint32_t wc = (uint32_t)((elems * mb.stored_bits / 8u) >> 4u);
	const SparkGpuArg ga[21] = {
		SparkGpuArgP(r->weight), SparkGpuArgP(r->act), SparkGpuArgP(a->output_bf16),
		SparkGpuArgP(a->output_f32), SparkGpuArgP(a->accumulate_bf16), SparkGpuArgP(a->scale_b.data),
		SparkGpuArgP(a->scale_b.global_data), SparkGpuArgP(a->group_row_offset), SparkGpuArgP(sm),
		SparkGpuArgP(a->frame_error), SparkGpuArgU32(wc), SparkGpuArgU32((uint32_t)a->scale_b.group_stride_entries),
		SparkGpuArgU32((uint32_t)a->scale_b.row_group_stride_entries), SparkGpuArgU32(rg),
		SparkGpuArgU32(g.mode_flags), SparkGpuArgU32(g.rows_or_groups), SparkGpuArgU32(sc),
		SparkGpuArgU32(r->in_dim), SparkGpuArgU32(r->out_dim), SparkGpuArgU32(a->output_row_stride),
		SparkGpuArgU32(a->output_column_offset)
	};
	LmLinearSkl2CheckGemmArgs(ga, 21u);
	return LinearSkl2LaunchArgs(LmLinearSkl2GemmId(r->fmt_b), g.gx, g.gy, g.gz, 128u, 1u, 0u, r->stream, ga, 21u)
		== SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
static inline int32_t LmGemmRun(const LmGemmReq *r)
{
	const LmFormatMeta ma = LmFormatInfo(r->fmt_a), mb = LmFormatInfo(r->fmt_b);
	const bool no_sc = (!ma.scale_group && !mb.scale_group);
	const uint32_t kt = (!r->indirect_a && r->act_codec == SPARK_ACTIVATION_CODEC_NONE &&
		!r->inter_b && no_sc) ? 1u : 0u;
	int32_t st = LmGemmCheckShape(r, kt);
	if ( st != LM_LAUNCH_OK )
		return st;
	LmLaunchShape sh = {
		.tokens = r->tokens, .top_k = r->top_k, .expert_count = r->groups, .input_dimension = r->in_dim,
		.output_dimension = r->out_dim, .stored_bits = mb.stored_bits, .stored_bits_a = ma.stored_bits,
		.tile_n = r->tile_n, .tile_k = r->tile_k, .stages = r->stages, .interleaved_b = r->inter_b, .k_tail = kt
	};
	LmLaunchPlan pl;
	st = LmLaunchPlanBuild(&sh, r->sms, &pl);
	if ( st != LM_LAUNCH_OK )
		return st;
	LmGemmArguments *a = r->args;
	a->group_count = r->groups;
	a->input_dimension = r->in_dim;
	a->output_dimension = r->out_dim;
	a->activation_bytes = r->act;
	if ( r->groups > 1u && !a->prefix_built ) {
		uint32_t shf = pl.tile_m == 32u ? 5u : 4u;
		if ( pl.tile_m == 64u )
			shf = 6u;
		if ( LinearSkl2_std_gemm_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, r->stream, a->group_row_offset,
			a->group_tile_prefix, shf, (r->out_dim + r->tile_n - 1u) / r->tile_n, r->groups) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	}
	return LmGemmDispatch(r, mb, LmGemmGrid(r));
}
static inline uint32_t LmGemmTileK(LmWeightFormat fmt)
{
	const uint32_t sb = LmFormatInfo(fmt).stored_bits;
	if ( LmTileKIsTmaLoadable(64u, 16u, 1u) && LmTileKIsTmaLoadable(64u, sb, 1u) )
		return 64u;
	return (LmTileKIsTmaLoadable(128u, 16u, 1u) && LmTileKIsTmaLoadable(128u, sb, 1u)) ? 128u : 256u;
}
#define LmGemmLaunchAsymmetricC(fa, fb, tn, tk, stg, ia, ac, ib, ar, a, w, pr, t, tk2, g, k, n, sm, gr, s) \
	LmGemmRun(&(const LmGemmReq){ (fa), (fb), (tn), (tk), (stg), (ia), (ac), (ib), (ar), (a), (w), \
		(pr), (t), (tk2), (g), (k), (n), (sm), (gr), (s) })
#define LmGemmWeightOnlyLaunchModeC(fb, tn, stg, ia, ac, ar, a, w, pr, t, tk2, g, k, n, sm, gr, s) \
	LmGemmLaunchAsymmetricC(LM_FMT_BF16, (fb), (tn), LmGemmTileK(fb), (stg), (ia), (ac), 0u, (ar), (a), (w), \
		(pr), (t), (tk2), (g), (k), (n), (sm), (gr), (s))
