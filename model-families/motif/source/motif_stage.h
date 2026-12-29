#pragma once

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_stage_family_dry.h"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/hc.h"
#include "inference/kernels/project.h"
#include "sparkpipe/spark_motif_family.h"
#include "sparkpipe/spark_rope_plan.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_motif_embedded.h"

#define MO_HIDDEN SPARK_MOTIF_MODEL_HIDDEN_DIMENSION
#define MO_LAYERS SPARK_MOTIF_MODEL_LAYER_COUNT
#define MO_VOCAB SPARK_MOTIF_MODEL_VOCABULARY_SIZE
#define MO_EPS SPARK_MOTIF_MODEL_RMS_NORM_EPSILON
#define MO_GROUPS SPARK_MOTIF_MODEL_NOISE_HEAD_COUNT
#define MO_GROUP SPARK_MOTIF_MODEL_HEAD_GROUP_SIZE
#define MO_SIGNAL (MO_GROUP - 1u)
#define MO_HEAD SPARK_MOTIF_MODEL_HEAD_DIMENSION
#define MO_ROPE SPARK_MOTIF_MODEL_ROPE_DIMENSION
#define MO_NOPE SPARK_MOTIF_MODEL_NOPE_DIMENSION
#define MO_VALUE SPARK_MOTIF_MODEL_VALUE_DIMENSION
#define MO_QA SPARK_MOTIF_MODEL_QUERY_LORA_RANK
#define MO_LATENT SPARK_MOTIF_MODEL_KV_LORA_RANK
#define MO_SLOT SPARK_MOTIF_MODEL_LATENT_ROW_DIMENSION
#define MO_WINDOW SPARK_MOTIF_MODEL_WINDOW_TOKENS
#define MO_EXPERTS SPARK_MOTIF_MODEL_MOE_EXPERT_COUNT
#define MO_TOP_K SPARK_MOTIF_MODEL_MOE_TOP_K
#define MO_EXPERT_INTER SPARK_MOTIF_MODEL_MOE_EXPERT_INTERMEDIATE
#define MO_DENSE_INTER SPARK_MOTIF_MODEL_DENSE_INTERMEDIATE
#define MO_THREADS 256u
#define MO_RECORD LM_LATENT_SHARD_RECORD_FLOATS(MO_LATENT)
#define MO_PREFILL_Q_TILE 16u
#define MO_PREFILL_KV_TILE 32u
#define MO_PREFILL_SHMEM (4u * MO_PREFILL_KV_TILE * MO_SLOT + \
	MO_PREFILL_Q_TILE * (MO_PREFILL_KV_TILE + 8u) * 10u + 8u * MO_PREFILL_Q_TILE)
#define MO_POLY_ARGS \
	(float)SPARK_MOTIF_MODEL_HIDDEN_CLAMP, (float)SPARK_MOTIF_MODEL_POLYNORM_ROUTED_BIAS_CLAMP, \
	(float)SPARK_MOTIF_MODEL_POLYNORM_OUTPUT_SCALE, (float)SPARK_MOTIF_MODEL_POLYNORM_EPSILON
#define MO_KV_SLOT_BYTES SPARK_MOTIF_MODEL_LATENT_ROW_BYTES
#define MO_KV_PAGE_SLOTS SPARK_MOTIF_MODEL_KV_PAGE_SLOTS
#define MO_KV_PAGE_BYTES (MO_KV_SLOT_BYTES * MO_KV_PAGE_SLOTS)
#define MO_TP_DEGREE MOTIF3_TP_DEGREE
#define MO_LOCAL_GROUPS (MO_GROUPS / MO_TP_DEGREE)
#define MO_LOCAL_HEADS (MO_LOCAL_GROUPS * MO_GROUP)
#define MO_LOCAL_SIGNAL (MO_LOCAL_GROUPS * MO_SIGNAL)
#define MO_LOCAL_EXPERTS (MO_EXPERTS / MO_TP_DEGREE)
#define MO_TAG "sparkpipe_motif3"
#define MO_REPORT_TAG "MOTIF3-STATE"

typedef struct MotifLayer {
	const float *attn_norm, *ffn_norm, *q_norm, *kv_norm, *ffn_poly, *expert_bias, *moe_poly, *shared_poly;
	const float *hc_attn_fn, *hc_attn_scale, *hc_attn_base, *hc_ffn_fn, *hc_ffn_scale, *hc_ffn_base;
	const uint16_t *q_a, *kv_a, *lambda, *q_b, *gate, *out, *uk, *uv;
	const uint16_t *ffn_gate_up, *ffn_down, *router, *moe_w13, *moe_w2, *shared_gate_up, *shared_down;
	uint32_t window, owner;
} MotifLayer;

typedef struct MotifState {
	CudaStagePackStateC pack;
	uint32_t expert_first, collective_capacity;
	uint64_t steps, prefill_rows;
	MotifLayer layers[MO_LAYERS];
	LmKvShardView views[MO_LAYERS];
	uint16_t *streams, *snapshot, *collapsed, *normed;
	float *hc_mixes, *hc_pre, *hc_post, *hc_comb;
	uint16_t *q_c, *q, *q_latent, *query, *gathered, *slot;
	uint32_t *windows;
	float *partials, *received;
	uint16_t *merged, *values, *lambda, *gate, *diff, *partial;
	float *router_logits;
	uint32_t *route_expert, *route_global;
	float *route_weight;
	uint32_t *group_row_offset, *route_packed_row, *route_source_token;
	uint32_t *tile_prefix_up, *tile_prefix_down, *param_of_row;
	uint16_t *expert_gate_up, *expert_act, *expert_out;
	uint16_t *mlp_gate_up, *mlp_act, *shared_out;
	float *full_inv_freq;
} MotifState;

typedef struct MotifFrame {
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const MotifLayer *layer;
	uint32_t index;
} MotifFrame;

typedef struct MotifLinSpec {
	const uint16_t *w, *src;
	uint16_t *bf16;
	float *f32;
	uint32_t k, n;
} MotifLinSpec;

typedef struct MotifMlpSpec {
	const uint16_t *gu, *dn;
	const float *poly;
	uint32_t inter;
} MotifMlpSpec;

static inline CudaStageState *MotifBase(MotifState *s) { return (CudaStageState *)&s->pack; }
static inline const CudaStageState *MotifBaseC(const MotifState *s) { return (const CudaStageState *)&s->pack; }

static inline uint32_t MotifQuerySequences(uint32_t rows)
{
	return (uint32_t)(((uint64_t)rows * MO_LOCAL_HEADS * MO_SLOT + MO_HIDDEN - 1u) / MO_HIDDEN);
}

static inline uint32_t MotifRecordSequences(uint32_t rows)
{
	return (uint32_t)(((uint64_t)rows * MO_LOCAL_HEADS * MO_RECORD * 2u + MO_HIDDEN - 1u) / MO_HIDDEN);
}

static inline SparkStatus MotifCheck(int32_t st, const char *site, uint32_t layer)
{
	return CudaStageCheckLaunch(MO_TAG, st, site, layer, true);
}

static inline SparkStatus MotifGpuOk(SparkGpuError e, const char *site, uint32_t layer)
{
	return MotifCheck(e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH, site, layer);
}

static inline SparkStatus MotifLin(const MotifFrame *f, const MotifLinSpec *m, const char *site)
{
	const SparkStageRunnerStep *step = f->step;
	const int32_t rc = LmLinearDispatchC(LM_FMT_BF16, m->w, LmScaleTensorNone(), m->src,
		m->bf16, m->f32, step->rows, m->k, m->n, CudaStagePrefillUnified(step),
		CudaStageExact(step), step->multiprocessors, f->stream);
	return MotifCheck(rc, site, f->index);
}

static inline uint32_t MotifRowTiles(uint32_t rows)
{
	if ( rows >= 16u ) return 6u;
	if ( rows >= 8u ) return 4u;
	return rows >= 4u ? 2u : rows;
}

static inline SparkStatus MotifHyperNorm(MotifState *s, const MotifFrame *f, uint32_t part)
{
	const MotifLayer *w = f->layer;
	const uint32_t rows = f->step->rows, layer = f->index;
	const bool attn = part == MOTIF_ATTENTION_PART;
	const float *fn = attn ? w->hc_attn_fn : w->hc_ffn_fn;
	const float *nw = attn ? w->attn_norm : w->ffn_norm;
	float *partials = (float *)s->snapshot;
	if ( !fn || !nw || !LmIsAligned16(fn) || !LmIsAligned32(nw) )
		return MotifCheck(LM_LAUNCH_ERR_SHAPE, "hc finish norm", layer);
	if ( !LmIsAligned16(s->streams) || !LmIsAligned16(partials) || !LmIsAligned16(s->normed) )
		return MotifCheck(LM_LAUNCH_ERR_SHAPE, "hc finish norm", layer);
	if ( MotifSkl2_g5n_hc_multi_dot24_plain(S2D(24u, MotifRowTiles(rows), f->stream),
			s->streams, 0, 0, 0, 0, fn, partials, rows) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "hc dot", layer);
	return MotifGpuOk(MotifSkl2_motif_hc_finish_norm_256(S1D(rows, f->stream),
		partials, s->streams, attn ? w->hc_attn_scale : w->hc_ffn_scale,
		attn ? w->hc_attn_base : w->hc_ffn_base, s->hc_post, s->hc_comb,
		nw, s->normed, rows), "hc finish norm", layer);
}

static inline SparkGpuError MotifAttendChunks(
	MotifState *s, const MotifFrame *f, bool win, uint64_t q_str, uint64_t r_str)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t deg = MotifBaseC(s)->tp_degree;
	const uint32_t max_r = (LM_LATENT_SHARD_QUERIES - 1u) / MO_LOCAL_HEADS;
	const float sc = win ? SPARK_MOTIF_MODEL_WINDOW_SOFTMAX_SCALE : SPARK_MOTIF_MODEL_FULL_SOFTMAX_SCALE;
	const uint32_t *sel = win ? s->windows : 0;
	const uint32_t cnt = win ? MO_WINDOW : 0u;
	const LmKvAnyView av = LmKvShardToAnyView(s->views[f->index]);
	for ( uint32_t r0 = 0u; r0 < deg; r0 += max_r )
	{
		const uint32_t ch = deg - r0 < max_r ? deg - r0 : max_r;
		const SparkGpuError e = LmLatentShardAttendHeadsLaunchC(
			MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES, MO_KV_SLOT_BYTES, MO_LATENT, MO_ROPE, av,
			s->gathered + (uint64_t)r0 * q_str, q_str, MO_LOCAL_HEADS, ch * MO_LOCAL_HEADS,
			step->sequence_of_row, step->context_length, step->positions, sel, cnt, cnt, sc,
			s->partials + (uint64_t)r0 * r_str, r_str, MO_LOCAL_HEADS, 1u, step->rows,
			f->stream, 0, 0, 4u, 0, 0);
		if ( e != SPARK_GPU_SUCCESS ) return e;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError MotifAttend(
	MotifState *s, const MotifFrame *f, bool win, uint64_t q_str, uint64_t r_str)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows, th = MotifBaseC(s)->tp_degree * MO_LOCAL_HEADS;
	const float sc = win ? SPARK_MOTIF_MODEL_WINDOW_SOFTMAX_SCALE : SPARK_MOTIF_MODEL_FULL_SOFTMAX_SCALE;
	const uint32_t *sel = win ? s->windows : 0;
	const uint32_t cnt = win ? MO_WINDOW : 0u;
	const LmKvAnyView av = LmKvShardToAnyView(s->views[f->index]);
	if ( rows > LM_SKINNY_ROWS_WIDE && step->commit != 0u )
	{
		if ( !win && step->sequences == 1u && (th % (LM_LATENT_SHARD_QUERIES / 2u)) == 0u )
			return LmLatentShardPrefillRowsLaunchC(MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES,
				MO_KV_SLOT_BYTES, MO_LATENT, MO_ROPE, 2u, av, s->gathered, q_str,
				MO_LOCAL_HEADS, th, step->sequence_of_row, step->context_length,
				step->positions, sc, s->partials, r_str, rows, 1u, 0u, f->stream,
				LmLatentShardDenseC(MO_LOCAL_HEADS, 0, 0));
		if ( (th % LM_LATENT_SHARD_QUERIES) == 0u || th < LM_LATENT_SHARD_QUERIES )
			return LmLatentShardAttendHeadsLaunchC(MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES,
				MO_KV_SLOT_BYTES, MO_LATENT, MO_ROPE, av, s->gathered, q_str,
				MO_LOCAL_HEADS, th, step->sequence_of_row, step->context_length,
				step->positions, sel, cnt, cnt, sc, s->partials, r_str,
				MO_LOCAL_HEADS, 1u, rows, f->stream, 0, 0, 4u, 0, 0);
		if ( (LM_LATENT_SHARD_QUERIES - 1u) / MO_LOCAL_HEADS != 0u )
			return MotifAttendChunks(s, f, win, q_str, r_str);
	}
	return LmLatentShardPartialHeadsLaunchC(MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES,
		MO_KV_SLOT_BYTES, MO_LATENT, MO_ROPE, av, s->gathered, q_str, MO_LOCAL_HEADS,
		MO_LOCAL_HEADS * s->views[f->index].shard.degree, step->sequence_of_row,
		step->context_length, step->positions, sel, cnt, cnt, sc, s->partials, r_str,
		MO_LOCAL_HEADS, 1u, rows, f->stream, 0, 0, 4u,
		step->tree != 0u ? step->fork_positions : 0,
		step->tree != 0u ? step->slot_offsets : 0);
}

static inline SparkStatus MotifMultiProj(
	const MotifFrame *f, const LmSkinnyDenseTarget *t, uint32_t cnt, const uint16_t *src, uint32_t k)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows, ex = CudaStageExact(step);
	if ( !CudaStagePrefillUnified(step) && (rows <= LM_SKINNY_ROWS_WIDE || ex != 0u) &&
		LmSkinnyDenseMultiC(LM_FMT_BF16, t, cnt, src, rows, k, f->stream,
			ex, 0u, 0u, 0, 0, 0, 0u) == LM_LAUNCH_OK )
		return SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < cnt; ++i )
		STG_OK(MotifLin(f, &(const MotifLinSpec){
			(const uint16_t *)t[i].weight, src, t[i].output_bf16, 0,
			k, t[i].output_dimension }, "attn proj"));
	return SPARK_STATUS_OK;
}

static inline SparkStatus MotifAttnProj(MotifState *s, const MotifFrame *f, bool win)
{
	const MotifLayer *w = f->layer;
	const SparkStageRunnerStep *step = f->step;
	const CudaStageState *base = MotifBaseC(s);
	const uint32_t rows = step->rows, layer = f->index;
	const float *inv = win ? 0 : s->full_inv_freq;
	const float l2t = log2f(win ? SPARK_MOTIF_MODEL_WINDOW_ROPE_THETA : SPARK_MOTIF_MODEL_ROPE_THETA);
	CudaStageRowState(base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const LmSkinnyDenseTarget in_t[3] = {
		StageBf16TgtStride(w->q_a, s->q_c, MO_QA),
		StageBf16TgtStride(w->lambda, s->lambda, MO_GROUPS * MO_SIGNAL),
		StageBf16TgtStride(w->kv_a, s->slot, MO_SLOT)
	};
	STG_OK(MotifMultiProj(f, in_t, 3u, s->normed, MO_HIDDEN));
	STG_OK(MotifGpuOk(MotifSkl2_motif_rms_norm_vec_128(S1D(rows, f->stream),
		s->q_c, w->q_norm, rows, (uint32_t)MO_QA, (float)MO_EPS), "q norm", layer));
	const LmSkinnyDenseTarget q_t[2] = {
		StageBf16TgtStride(w->q_b, s->q, MO_LOCAL_HEADS * MO_HEAD),
		StageBf16TgtStride(w->gate, s->gate, MO_LOCAL_SIGNAL * MO_VALUE)
	};
	STG_OK(MotifMultiProj(f, q_t, 2u, s->q_c, MO_QA));
	STG_OK(MotifGpuOk(MotifSkl2_motif_kv_norm_rope_store_128(S1D(rows, f->stream), s->slot,
		w->kv_norm, step->positions, step->tree != 0u ? step->slots : step->positions,
		step->sequence_of_row, inv, l2t, &s->views[layer], rows), "kv store", layer));
	STG_OK(MotifGpuOk(LmPerHeadProjectChainLaunchC(MO_NOPE, MO_LATENT, MO_HEAD, 0u, MO_SLOT,
		s->q, w->uk, s->query, MO_LOCAL_HEADS, rows, f->stream, CudaStageExact(step),
		CudaStagePrefillUnified(step) ? 1u : 0u), "query absorb", layer));
	STG_OK(MotifGpuOk(MotifSkl2_motif_query_rope_store_32(S2D(rows, MO_LOCAL_HEADS, f->stream),
		s->q, step->positions, inv, l2t, s->query, (uint32_t)MO_LOCAL_HEADS, rows), "query rope", layer));
	CudaStageRowState(base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return SPARK_STATUS_OK;
}

typedef struct MotifPriorPlan {
	uint32_t wb, old, pk, b0, mpk, agu, wlen;
	uint64_t ags;
} MotifPriorPlan;

static inline SparkStatus MotifGatherPrior(MotifState *s, const MotifFrame *f, const MotifPriorPlan *p)
{
	uint16_t *kvp = (uint16_t *)s->partials;
	const uint32_t layer = f->index, deg = MotifBaseC(s)->tp_degree;
	if ( p->pk == 0u ) return SPARK_STATUS_OK;
	if ( deg <= 1u )
		return MotifGpuOk(MotifSkl2_motif_prior_kv_direct_128(S1D(p->pk, f->stream),
			&s->views[layer], f->step->sequence_of_row, p->wb, p->pk, kvp), "prior kv direct", layer);
	const uint32_t sdeg = s->views[layer].shard.degree, gr = s->views[layer].shard.grain;
	STG_OK(MotifGpuOk(MotifSkl2_motif_prior_kv_pack_128(S1D(p->mpk, f->stream),
		&s->views[layer], f->step->sequence_of_row, p->wb, p->old, p->b0, p->mpk, kvp), "prior kv pack", layer));
	STG_OK(CudaStageRoundNoWire(MotifBaseC(s), f->stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, p->agu, 0u, s->partials, s->received));
	return MotifGpuOk(MotifSkl2_motif_prior_kv_unpack_128(S2D(p->mpk, sdeg, f->stream),
		sdeg, gr, (const uint8_t *)s->received, p->ags, p->wb, p->old, p->b0, p->mpk, kvp), "prior kv unpack", layer);
}

static inline bool MotifTryLocalPrefill(MotifState *s, const MotifFrame *f, bool win, SparkStatus *out_st)
{
	const SparkStageRunnerStep *step = f->step;
	const CudaStageState *base = MotifBaseC(s);
	const uint32_t rows = step->rows, deg = base->tp_degree, t_ctx = step->gather_context;
	if ( !CudaStagePrefillUnified(step) || t_ctx < rows ) return false;
	const uint32_t old = t_ctx - rows, wlen = win ? MO_WINDOW : 0u;
	const uint32_t wb = ((wlen != 0u && old + 1u > wlen) ? (old + 1u - wlen) : 0u) & ~(MO_PREFILL_KV_TILE - 1u);
	const uint32_t pk = old > wb ? old - wb : 0u, gr = s->views[f->index].shard.grain;
	const uint32_t b0 = wb / gr, mpk = pk != 0u ? ((((old + gr - 1u) / gr - b0 + deg - 1u) / deg) * gr) : 0u;
	const uint64_t sb = (uint64_t)MO_SLOT * 2u, ub = (uint64_t)MO_HIDDEN * 2u;
	const uint32_t agu = (deg > 1u && pk != 0u) ? (uint32_t)(((uint64_t)mpk * sb + ub - 1u) / ub) : 0u;
	const uint64_t ags = (uint64_t)agu * ub, cap = (uint64_t)deg * MotifRecordSequences(base->max_rows) * ub;
	if ( (s->collective_capacity != 0u && agu > s->collective_capacity) ||
		(uint64_t)deg * ags > cap || (uint64_t)pk * sb > cap )
		return false;
	const MotifPriorPlan pp = { wb, old, pk, b0, mpk, agu, wlen, ags };
	*out_st = MotifGatherPrior(s, f, &pp);
	if ( *out_st != SPARK_STATUS_OK ) return true;
	const float sc = win ? SPARK_MOTIF_MODEL_WINDOW_SOFTMAX_SCALE : SPARK_MOTIF_MODEL_FULL_SOFTMAX_SCALE;
	*out_st = MotifGpuOk(MotifSkl2_motif_mla_local_prefill_256(MO_LOCAL_HEADS,
		(rows + MO_PREFILL_Q_TILE - 1u) / MO_PREFILL_Q_TILE, 1u, MO_PREFILL_SHMEM, 1u, f->stream,
		s->query, (uint16_t *)s->partials, s->slot, step->positions, rows,
		(uint32_t)MO_LOCAL_HEADS, wb, pk, wlen, sc, s->merged), "local prefill attn", f->index);
	return true;
}

static inline SparkStatus MotifAttention(MotifState *s, const MotifFrame *f, bool win)
{
	const MotifLayer *w = f->layer;
	const SparkStageRunnerStep *step = f->step;
	const CudaStageState *base = MotifBaseC(s);
	const uint32_t rows = step->rows, layer = f->index;
	STG_OK(MotifAttnProj(s, f, win));
	SparkStatus lst = SPARK_STATUS_OK;
	if ( MotifTryLocalPrefill(s, f, win, &lst) )
	{
		STG_OK(lst);
	}
	else
	{
		const uint64_t qs = (uint64_t)MotifQuerySequences(rows) * MO_HIDDEN;
		const uint64_t rs = (uint64_t)MotifRecordSequences(rows) * MO_HIDDEN / 2u;
		if ( win )
			STG_OK(MotifGpuOk(MotifSkl2_motif_window_list_256(S1D(rows, f->stream),
				step->positions, s->windows, rows), "window list", layer));
		STG_OK(CudaStageRound(base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			MotifQuerySequences(rows), 0u, s->query, s->gathered));
		STG_OK(MotifGpuOk(MotifAttend(s, f, win, qs, rs), "attention partial", layer));
		STG_OK(CudaStageRound(base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
			MotifRecordSequences(rows), 0u, s->partials, s->received));
		STG_OK(MotifGpuOk(LmLatentShardMergeLaunchC(MO_LATENT, s->received, rs,
			base->tp_degree, MO_LOCAL_HEADS, s->merged, rows, f->stream, 0), "attention merge", layer));
	}
	if ( LmPerHeadProjectChainLaunchC(MO_LATENT, MO_VALUE, MO_LATENT, 0u, MO_VALUE, s->merged,
			w->uv, s->values, MO_LOCAL_HEADS, rows, f->stream, CudaStageExact(step),
			CudaStagePrefillUnified(step) ? 1u : 0u) != SPARK_GPU_SUCCESS ||
		MotifSkl2_motif_diff_gate_64(S2D((MO_LOCAL_GROUPS * MO_SIGNAL * (MO_VALUE >> 3u) + 63u) / 64u,
			rows, f->stream), s->values, s->lambda + (uint64_t)base->tp_rank * MO_LOCAL_SIGNAL,
			(uint32_t)(MO_GROUPS * MO_SIGNAL), s->gate, s->diff, rows,
			(uint32_t)MO_LOCAL_GROUPS, (uint32_t)MO_SIGNAL, (uint32_t)MO_VALUE) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "attention out prep", layer);
	return MotifLin(f, &(const MotifLinSpec){
		w->out, s->diff, s->partial, 0, MO_LOCAL_SIGNAL * MO_VALUE, MO_HIDDEN }, "attention out");
}

static inline SparkStatus MotifHyperPost(MotifState *s, const MotifFrame *f)
{
	return MotifGpuOk(MotifSkl2_motif_hc_post_inplace_256(S1D(f->step->rows, f->stream),
		s->partial, s->hc_post, s->hc_comb, s->streams, f->step->rows), "hc post", f->index);
}

static inline SparkStatus MotifOwnedMlp(
	MotifState *s, const MotifFrame *f, const MotifMlpSpec *m, uint16_t *out)
{
	const uint32_t rows = f->step->rows;
	STG_OK(MotifLin(f, &(const MotifLinSpec){
		m->gu, s->normed, s->mlp_gate_up, 0, MO_HIDDEN, 2u * m->inter }, "mlp gate_up"));
	STG_OK(MotifGpuOk(MotifSkl2_motif_polynorm_dense_256(S1D(rows, f->stream),
		s->mlp_gate_up, m->poly, 0, 0, rows, s->mlp_act, m->inter,
		MO_POLY_ARGS), "mlp polynorm", f->index));
	return MotifLin(f, &(const MotifLinSpec){
		m->dn, s->mlp_act, out, 0, m->inter, MO_HIDDEN }, "mlp down");
}

static inline SparkStatus MotifRoutePrep(MotifState *s, const MotifFrame *f)
{
	const MotifLayer *w = f->layer;
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows, routes = rows * MO_TOP_K, layer = f->index;
	STG_OK(MotifLin(f, &(const MotifLinSpec){
		w->router, s->normed, 0, s->router_logits, MO_HIDDEN, MO_EXPERTS }, "router"));
	STG_OK(MotifGpuOk(LmTopkGroupLimitedLaunchC(rows, MO_EXPERTS, 1u, 1u, MO_TOP_K,
		s->router_logits, w->expert_bias, s->route_expert, s->route_weight,
		SPARK_MOTIF_MODEL_MOE_ROUTED_SCALE, step->route_fault, f->stream), "router top-k", layer));
	const uint32_t tm = LmLaunchGroupedTileM(rows, MO_TOP_K, MO_LOCAL_EXPERTS + 1u);
	const uint32_t nu = (2u * MO_EXPERT_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t nd = (MO_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	return MotifGpuOk(MotifSkl2_motif_route_prepare_256(S1D(1u, f->stream),
		s->route_expert, s->route_weight, s->route_global, routes, (uint32_t)MO_TOP_K,
		s->expert_first, (uint32_t)MO_LOCAL_EXPERTS, s->group_row_offset,
		s->route_packed_row, s->route_source_token, s->param_of_row,
		tm, nu, s->tile_prefix_up, nd, s->tile_prefix_down), "route prepare", layer);
}

static inline SparkStatus MotifRoutedMlp(MotifState *s, const MotifFrame *f)
{
	const MotifLayer *w = f->layer;
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows, sms = step->multiprocessors, layer = f->index;
	const uint32_t routes = rows * MO_TOP_K, ex = CudaStageExact(step);
	const bool pu = CudaStagePrefillUnified(step);
	STG_OK(MotifRoutePrep(s, f));
	const LmLocalExpertRoutes er = StageExpertRoutes(s, rows, MO_TOP_K, MO_LOCAL_EXPERTS, sms);
	STG_OK(MotifCheck(pu
		? LmStreamGemmGroupedC(LM_FMT_BF16, w->moe_w13, LmScaleTensorNone(), s->normed,
			s->expert_gate_up, s->group_row_offset, s->route_source_token,
			MO_LOCAL_EXPERTS, routes, MO_HIDDEN, 2u * MO_EXPERT_INTER, sms, f->stream)
		: LmLocalExpertsUpC(LM_FMT_BF16, &er, w->moe_w13, LmScaleTensorNone(), s->normed,
			s->expert_gate_up, MO_HIDDEN, 2u * MO_EXPERT_INTER, f->stream, ex), "experts up", layer));
	STG_OK(MotifGpuOk(MotifSkl2_motif_polynorm_active_256(S1D(routes, f->stream),
		s->expert_gate_up, w->moe_poly, s->param_of_row, s->group_row_offset,
		(uint32_t)MO_LOCAL_EXPERTS, s->expert_act, (uint32_t)MO_EXPERT_INTER,
		MO_POLY_ARGS), "experts polynorm", layer));
	STG_OK(MotifCheck(pu
		? LmStreamGemmGroupedC(LM_FMT_BF16, w->moe_w2, LmScaleTensorNone(), s->expert_act,
			s->expert_out, s->group_row_offset, 0, MO_LOCAL_EXPERTS, routes,
			MO_EXPERT_INTER, MO_HIDDEN, sms, f->stream)
		: LmLocalExpertsDownC(LM_FMT_BF16, &er, w->moe_w2, LmScaleTensorNone(), s->expert_act,
			s->expert_out, MO_EXPERT_INTER, MO_HIDDEN, f->stream, ex), "experts down", layer));
	if ( w->owner != 0u )
		STG_OK(MotifOwnedMlp(s, f, &(const MotifMlpSpec){
			w->shared_gate_up, w->shared_down, w->shared_poly, MO_EXPERT_INTER }, s->shared_out));
	STG_OK(MotifGpuOk(LmMoeLocalWeightedFinalizeLaunch(s->expert_out, s->route_packed_row,
		s->route_expert, s->route_weight, w->owner != 0u ? s->shared_out : 0, s->partial,
		rows, MO_TOP_K, MO_LOCAL_EXPERTS, MO_HIDDEN, f->stream), "experts finalize", layer));
	CudaStageLayerDone(MotifBaseC(s), layer);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MotifStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	MotifState *s = (MotifState *)model;
	MotifFrame *f = (MotifFrame *)frame_void;
	const CudaStageState *base = MotifBaseC(s);
	const bool bad_r = step->rows == 0u || step->rows > base->max_rows;
	const bool bad_s = step->sequences == 0u || step->sequences > base->slots;
	if ( base->kv_attached == 0u || bad_r || bad_s )
	{
		fprintf(stderr, "%s: step refused rows=%u sequences=%u kv_attached=%u\n",
			MO_TAG, step->rows, step->sequences, base->kv_attached);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	STG_OK(CudaStageCheckTreeBeginC(step, false, 0));
	f->step = step;
	f->stream = (SparkGpuStream)queue;
	f->layer = 0;
	f->index = 0u;
	STG_GPU(MotifSkl2_hc_expand_streams_256(
		S2D(((MO_HIDDEN >> 3u) + MO_THREADS - 1u) / MO_THREADS, step->rows, f->stream),
		step->hidden_bf16, s->streams, (uint32_t)SPARK_MOTIF_MODEL_HC_STREAMS,
		(uint32_t)MO_HIDDEN, step->rows));
	return CudaStageLaunched();
}

static inline SparkStatus MotifStepLayer(void *model, void *frame_void, uint32_t layer, void *queue)
{
	MotifState *s = (MotifState *)model;
	MotifFrame *f = (MotifFrame *)frame_void;
	(void)queue;
	f->layer = &s->layers[layer];
	f->index = layer;
	STG_OK(MotifHyperNorm(s, f, MOTIF_ATTENTION_PART));
	STG_OK(MotifAttention(s, f, MOTIF_LAYER_IS_WINDOW(layer)));
	STG_OK(CudaStageAllReduceSum(MotifBaseC(s), f->stream, s->partial, f->step->rows));
	STG_OK(MotifHyperPost(s, f));
	STG_OK(MotifHyperNorm(s, f, MOTIF_FFN_PART));
	if ( MOTIF_LAYER_IS_ROUTED(layer) )
		STG_OK(MotifRoutedMlp(s, f));
	else
	{
		if ( f->layer->owner != 0u )
			STG_OK(MotifOwnedMlp(s, f, &(const MotifMlpSpec){
				f->layer->ffn_gate_up, f->layer->ffn_down,
				f->layer->ffn_poly, MO_DENSE_INTER }, s->partial));
		else
			STG_OK(MotifGpuOk(SparkGpuMemsetAsync(s->partial, 0,
				(uint64_t)f->step->rows * MO_HIDDEN * sizeof(uint16_t), f->stream),
				"dense mlp clear", layer));
		CudaStageLayerDone(MotifBaseC(s), layer);
	}
	STG_OK(CudaStageAllReduceSum(MotifBaseC(s), f->stream, s->partial, f->step->rows));
	return MotifHyperPost(s, f);
}

static inline SparkStatus MotifStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	MotifState *s = (MotifState *)model;
	const MotifFrame *f = (const MotifFrame *)frame_void;
	(void)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	const uint32_t rows = f->step->rows;
	STG_GPU(MotifSkl2_hc_streams_mean_256(S1D(rows, f->stream),
		s->streams, f->step->hidden_bf16, (uint32_t)MO_HIDDEN, rows));
	s->steps++;
	if ( rows > f->step->sequences ) s->prefill_rows += rows;
	return SPARK_STATUS_OK;
}

CUDA_STAGE_DEFINE_STEP(MotifStep, MotifStepBegin, MotifStepLayer, MotifStepEnd, MotifFrame, MO_LAYERS)

static inline SparkStatus MotifKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	MotifState *s = (MotifState *)model;
	return CudaStageKeepMoveTwoViewsC(MO_KV_PAGE_SLOTS, MO_KV_SLOT_BYTES, s->views, MO_LAYERS,
		MO_SLOT, 0u, 0, 0u, 0u, MotifBaseC(s), step, kept, stream_void, true);
}

static inline uint64_t MotifPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	MotifState *s = (MotifState *)model;
	const CudaStageState *st = MotifBaseC(s);
	const uint64_t r = st->max_rows, rt = r * MO_TOP_K, grp = MO_LOCAL_EXPERTS + 2u;
	const uint64_t deg = st->tp_degree, b2 = sizeof(uint16_t), b4 = sizeof(float);
	const uint64_t qs = (uint64_t)MotifQuerySequences(st->max_rows) * MO_HIDDEN * b2;
	const uint64_t rs = deg * MotifRecordSequences(st->max_rows) * MO_HIDDEN * b2;
	const uint64_t hcs = SPARK_MOTIF_MODEL_HC_STREAMS;
	const uint64_t sz[] = {
		r * hcs * MO_HIDDEN * b2, r * hcs * MO_HIDDEN * b2, r * MO_HIDDEN * b2, r * MO_HIDDEN * b2,
		r * SPARK_MOTIF_MODEL_HC_MIX_DIMENSION * b4, r * hcs * b4, r * hcs * b4, r * hcs * hcs * b4,
		r * MO_QA * b2, r * MO_LOCAL_HEADS * MO_HEAD * b2, r * MO_LOCAL_HEADS * MO_LATENT * b2,
		qs, deg * qs, r * MO_SLOT * b2, r * MO_WINDOW * 4u, rs, rs,
		r * MO_LOCAL_HEADS * MO_LATENT * b2, r * MO_LOCAL_HEADS * MO_VALUE * b2,
		r * MO_GROUPS * MO_SIGNAL * b2, r * MO_LOCAL_SIGNAL * MO_VALUE * b2,
		r * MO_LOCAL_SIGNAL * MO_VALUE * b2, r * MO_HIDDEN * b2,
		r * MO_EXPERTS * b4, rt * 4u, rt * 4u, rt * b4, grp * 4u, rt * 4u, rt * 4u,
		grp * 4u, grp * 4u, rt * 4u, rt * 2u * MO_EXPERT_INTER * b2, rt * MO_EXPERT_INTER * b2,
		rt * MO_HIDDEN * b2, r * 2u * MO_DENSE_INTER * b2, r * MO_DENSE_INTER * b2,
		r * MO_HIDDEN * b2, lane == 0u ? (MO_ROPE / 2u) * b4 : 0u
	};
	static_assert(offsetof(MotifState, full_inv_freq) - offsetof(MotifState, streams) ==
		(CUDA_STAGE_ARRAY_LEN(sz) - 1u) * sizeof(void *), "motif plan span");
	return StagePlaceSpan(s, offsetof(MotifState, streams), sz, CUDA_STAGE_ARRAY_LEN(sz), base_ptr);
}

static inline uint32_t MotifAccepts(const SparkStageRunnerConfiguration *conf)
{
	return conf->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus MotifConfig(void *model, const SparkStageRunnerConfiguration *conf)
{
	MotifState *s = (MotifState *)model;
	STG_REQ(s != 0, SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t base_d[3] = { MO_HIDDEN, MO_LAYERS, MO_VOCAB };
	STG_OK(StageCheckBasePack(MO_TAG, &s->pack.pack, conf, base_d));
	const uint32_t ef = conf->tp_rank * MO_LOCAL_EXPERTS;
	const CudaStagePackCheck ex[] = {
		{ "head_groups", MO_LOCAL_GROUPS }, { "head_group_first", conf->tp_rank * MO_LOCAL_GROUPS },
		{ "experts", MO_EXPERTS }, { "local_experts", MO_LOCAL_EXPERTS }, { "expert_first", ef }
	};
	STG_OK(CUDA_STAGE_PACK_EXPECT(MO_TAG, &s->pack.pack, ex));
	s->expert_first = ef;
	s->collective_capacity = conf->device_collective != 0
		? conf->device_collective->max_active_sequence_count : 0u;
	const uint32_t mr = MotifBaseC(s)->max_rows;
	if ( mr > s->collective_capacity || MotifQuerySequences(mr) > s->collective_capacity ||
		MotifRecordSequences(mr) > s->collective_capacity )
	{
		fprintf(stderr, "%s: %u rows need collectives of %u query and %u record sequences; the collective carries %u\n",
			MO_TAG, mr, MotifQuerySequences(mr), MotifRecordSequences(mr), s->collective_capacity);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MotifHead(void *model, SparkStageRunnerModelGeometry *g)
{
	MotifState *s = (MotifState *)model;
	g->tree_verify = 1u;
	g->head_norm_round_first = 1u;
	return CudaStageHeadCheckC(MO_TAG, &s->pack.pack, MotifBaseC(s)->tp_degree,
		MO_VOCAB, MO_HIDDEN, g, false, false, false);
}

static inline void MotifLayerFfnTensors(MotifLayer *w, uint32_t index, CudaStageTensors *t)
{
	const uint64_t h = MO_HIDDEN;
	if ( !MOTIF_LAYER_IS_ROUTED(index) )
	{
		if ( w->owner == 0u ) return;
		StageAddBf16(t, "ffn_gate_up", 2ull * MO_DENSE_INTER * h, &w->ffn_gate_up);
		StageAddBf16(t, "ffn_down", h * MO_DENSE_INTER, &w->ffn_down);
		StageAddF32(t, "ffn_poly", 4u, &w->ffn_poly);
		return;
	}
	StageAddBf16(t, "router_proj", (uint64_t)MO_EXPERTS * h, &w->router);
	StageAddF32(t, "expert_bias", MO_EXPERTS, &w->expert_bias);
	StageAddBf16(t, "moe_w13", (uint64_t)MO_LOCAL_EXPERTS * 2u * MO_EXPERT_INTER * h, &w->moe_w13);
	StageAddBf16(t, "moe_w2", (uint64_t)MO_LOCAL_EXPERTS * h * MO_EXPERT_INTER, &w->moe_w2);
	StageAddF32(t, "moe_poly", (uint64_t)MO_LOCAL_EXPERTS * 4u, &w->moe_poly);
	if ( w->owner != 0u )
	{
		StageAddBf16(t, "shared_gate_up", 2ull * MO_EXPERT_INTER * h, &w->shared_gate_up);
		StageAddBf16(t, "shared_down", h * MO_EXPERT_INTER, &w->shared_down);
		StageAddF32(t, "shared_poly", 4u, &w->shared_poly);
	}
}

static inline SparkStatus MotifLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	MotifState *s = (MotifState *)model;
	const CudaStageState *st = MotifBaseC(s);
	const uint64_t h = MO_HIDDEN, md = SPARK_MOTIF_MODEL_HC_MIX_DIMENSION;
	const uint64_t mix = md * SPARK_MOTIF_MODEL_HC_STREAMS * h;
	MotifLayer *w = &s->layers[index];
	w->window = MOTIF_LAYER_IS_WINDOW(index) ? 1u : 0u;
	w->owner = index % st->tp_degree == st->tp_rank ? 1u : 0u;
	const StageNamedSpan f32s[] = {
		{ "attn_norm", h, &w->attn_norm }, { "ffn_norm", h, &w->ffn_norm },
		{ "hc_attn_fn", mix, &w->hc_attn_fn }, { "hc_attn_scale", 3u, &w->hc_attn_scale },
		{ "hc_attn_base", md, &w->hc_attn_base }, { "hc_ffn_fn", mix, &w->hc_ffn_fn },
		{ "hc_ffn_scale", 3u, &w->hc_ffn_scale }, { "hc_ffn_base", md, &w->hc_ffn_base },
		{ "attn_q_norm", MO_QA, &w->q_norm }, { "attn_kv_norm", MO_LATENT, &w->kv_norm }
	};
	const StageNamedSpan bf16s[] = {
		{ "attn_q_a", (uint64_t)MO_QA * h, &w->q_a },
		{ "attn_kv_a", (uint64_t)MO_SLOT * h, &w->kv_a },
		{ "attn_lambda", (uint64_t)MO_GROUPS * MO_SIGNAL * h, &w->lambda },
		{ "attn_q_b", (uint64_t)MO_LOCAL_HEADS * MO_HEAD * MO_QA, &w->q_b },
		{ "attn_gate", (uint64_t)MO_LOCAL_SIGNAL * MO_VALUE * MO_QA, &w->gate },
		{ "attn_out", h * MO_LOCAL_SIGNAL * MO_VALUE, &w->out },
		{ "attn_uk", (uint64_t)MO_LOCAL_HEADS * MO_LATENT * MO_NOPE, &w->uk },
		{ "attn_uv", (uint64_t)MO_LOCAL_HEADS * MO_VALUE * MO_LATENT, &w->uv }
	};
	StageAddF32Table(t, f32s, CUDA_STAGE_ARRAY_LEN(f32s));
	StageAddBf16Table(t, bf16s, CUDA_STAGE_ARRAY_LEN(bf16s));
	MotifLayerFfnTensors(w, index, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MotifUpload(void *model)
{
	MotifState *s = (MotifState *)model;
	float inv_freq[MO_ROPE / 2u];
	SparkRopeYarnRampTable(inv_freq, MO_ROPE, SPARK_MOTIF_MODEL_ROPE_THETA,
		SPARK_MOTIF_MODEL_YARN_FACTOR, SPARK_MOTIF_MODEL_YARN_BETA_FAST,
		SPARK_MOTIF_MODEL_YARN_BETA_SLOW, SPARK_MOTIF_MODEL_YARN_ORIGINAL_CONTEXT);
	STG_REQ(SparkGpuMemcpy(s->full_inv_freq, inv_freq, sizeof(inv_freq),
		SPARK_GPU_COPY_HOST_TO_DEVICE) == SPARK_GPU_SUCCESS, SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t MotifReportFields(const void *model, CudaStageReportField *fields)
{
	const MotifState *s = (const MotifState *)model;
	const CudaStageState *st = MotifBaseC(s);
	const CudaStageReportField ex[] = {
		{ "lane_bytes", st->lane_bytes }, { "expert_first", s->expert_first },
		{ "steps", s->steps }, { "prefill_rows", s->prefill_rows }
	};
	return CudaStageReportExtra(st, fields, ex, 4u);
}

static inline void MotifLaneSharedCopy(void *to_void, const void *from_void)
{
	MotifState *to = (MotifState *)to_void;
	const MotifState *from = (const MotifState *)from_void;
	to->full_inv_freq = from->full_inv_freq;
	MotifBase(to)->kv_error = MotifBaseC(from)->kv_error;
}

static const CudaStageKvViewDesc kMotifKv[] = {
	{ 0u, MO_LAYERS, 0u, MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES, MO_KV_SLOT_BYTES, 0u, offsetof(MotifState, views), 0 }
};

static const SparkGpuStageSpec kMotifSpec = {
	MO_TAG, MO_REPORT_TAG, 0, MO_TP_DEGREE, MO_HIDDEN, MO_VOCAB, MO_LAYERS, MO_EPS, 128u, 1u, 1u,
	(uint32_t)sizeof(MotifState), SPARK_STATUS_UNSUPPORTED, kMotifKv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kMotifKv),
	MotifAccepts, 0, MotifConfig, 0, MotifPlan, MotifHead, 0, MotifLayerTensors,
	0, 0, 0, MotifUpload, 0, 0, MotifReportFields, 0, 0, MotifLaneSharedCopy, 0, 0
};

static inline SparkStatus MotifOpen(
	const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	return SparkGpuStageOpen(&kMotifSpec, req, model, geom);
}
