#pragma once

#include "inference/kernels/linear_attn.h"
#include "sparkpipe/spark_cuda_stage_common.h"
#include "sparkpipe/spark_gigachat4_model.h"
#include "skl2_gigachat4_embedded.h"

#define GC4_TP 16u
#define GC4_VOCAB SPARK_GIGACHAT4_MODEL_VOCAB
#define GC4_Q_LORA SPARK_GIGACHAT4_MODEL_Q_LORA
#define GC4_KV_LORA SPARK_GIGACHAT4_MODEL_KV_LORA
#define GC4_QK_NOPE SPARK_GIGACHAT4_MODEL_QK_NOPE
#define GC4_QK_ROPE SPARK_GIGACHAT4_MODEL_QK_ROPE
#define GC4_QK_DIM SPARK_GIGACHAT4_MODEL_QK_DIM
#define GC4_V_DIM SPARK_GIGACHAT4_MODEL_V_DIM
#define GC4_SLOT SPARK_GIGACHAT4_MODEL_SLOT
#define GC4_IDX_HEADS SPARK_GIGACHAT4_MODEL_INDEX_HEADS
#define GC4_IDX_DIM SPARK_GIGACHAT4_MODEL_INDEX_DIM
#define GC4_IDX_WIDTH SPARK_GIGACHAT4_MODEL_INDEX_WIDTH
#define GC4_IDX_TOPK SPARK_GIGACHAT4_MODEL_INDEX_TOPK
#define GC4_GDN_K_DIM SPARK_GIGACHAT4_MODEL_GDN_KEY_DIM
#define GC4_GDN_V_DIM SPARK_GIGACHAT4_MODEL_GDN_VAL_DIM
#define GC4_GDN_CONV SPARK_GIGACHAT4_MODEL_GDN_CONV
#define GC4_NORM_RANK SPARK_GIGACHAT4_MODEL_NORM_RANK
#define GC4_TOP_K SPARK_GIGACHAT4_MODEL_TOP_K
#define GC4_PAGE_SLOTS SPARK_GIGACHAT4_MODEL_PAGE_SLOTS
#define GC4_KV_SLOT_BYTES SPARK_GIGACHAT4_MODEL_KV_SLOT_BYTES
#define GC4_KV_PAGE_BYTES (GC4_KV_SLOT_BYTES * GC4_PAGE_SLOTS)
#define GC4_IDX_SLOT_BYTES SPARK_GIGACHAT4_MODEL_INDEX_SLOT_BYTES
#define GC4_IDX_PAGE_BYTES (GC4_IDX_SLOT_BYTES * GC4_PAGE_SLOTS)
#define GC4_FP8_BLOCK 128u
#define GC4_VERIFY_ROWS 256u
#define GC4_THREADS 256u
#define GC4_EPS SPARK_GIGACHAT4_MODEL_RMS_EPS
#define GC4_NORM_GATE SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT
#define GC4_ROUTED_SCALE SPARK_GIGACHAT4_MODEL_ROUTED_SCALE
#define GC4_SWIGLU_LIMIT SPARK_GIGACHAT4_MODEL_SWIGLU_LIMIT
#define GC4_MLA_SCALE SPARK_GIGACHAT4_MODEL_MLA_QK_SCALE
#define GC4_IDX_WSCALE SPARK_GIGACHAT4_MODEL_IDX_WSCALE
#define GC4_IDX_QK_SCALE SPARK_GIGACHAT4_MODEL_IDX_QK_SCALE
#define Gc4BindRefusal CudaStageBindRefusal

typedef CudaStageFrame Gc4Frame;

typedef struct Gc4Variant
{
	uint32_t hidden, layers, full_layers, gdn_layers, dense_layers;
	uint32_t dense_inter, moe_inter, experts, heads, gdn_k_heads, gdn_v_heads;
	float alpha_q, alpha_kv;
	const char *tag, *report_tag;
} Gc4Variant;

typedef struct Gc4Norm
{
	const uint16_t *w, *gu, *gd;
} Gc4Norm;

typedef struct Gc4Layer
{
	Gc4Norm in_norm, post_attn_norm, pre_mlp_norm, post_mlp_norm, q_a_norm, kv_a_norm;
	CudaStageWeight gdn_qkvz, gdn_out, q_a, q_b, kv_a, o_proj, idx_q, moe_w1, moe_w3, moe_w2;
	const uint16_t *gdn_ba, *gdn_conv, *gdn_norm, *uk, *uv, *o_gate;
	const uint16_t *idx_k, *idx_k_norm, *idx_weights, *ffn_gate_up, *ffn_down, *router, *shared_gu, *shared_down;
	const float *gdn_a_log, *gdn_dt_bias, *router_bias;
	uint32_t is_full, full_slot, gdn_slot;
} Gc4Layer;

typedef struct Gc4State
{
	CudaStagePackStateC pack;
	uint32_t is_fp8, expert_codec, local_heads, local_experts, expert_first, dense_rows, shared_rows;
	uint32_t gdn_heads, gdn_qk, gdn_v, gdn_channels;
	uint32_t context_capacity, local_capacity, bitmap_words, indexing_units_max, collective_capacity;
	uint64_t gdn_state_bytes, gdn_window_bytes, partial_stride, tap_stride;
	const float *inv_freq;
	Gc4Norm final_norm;
	Gc4Layer layers[SPARK_GIGACHAT4_MODEL_MAX_LAYERS];
	int16_t tap_output[SPARK_GIGACHAT4_MODEL_MAX_LAYERS];
	uint8_t *gdn_state;
	uint16_t *gdn_window, *replay_qkv, *replay_ba, *tap_slab;
	uint16_t *gdn_qkvz, *gdn_qkv, *gdn_z, *gdn_ba, *gdn_qh, *gdn_kh, *gdn_val, *gdn_mixed;
	float *gdn_ret, *gdn_beta, *gdn_snapshots;
	CudaStageMlaBuf mla;
	CudaStageMoeBuf moe;
	LmKvShardView kv_views[SPARK_GIGACHAT4_MODEL_MAX_FULL_LAYERS], idx_views[SPARK_GIGACHAT4_MODEL_MAX_FULL_LAYERS];
} Gc4State;

typedef struct Gc4GdnArg
{
	const uint16_t *qkv, *ba;
	const uint32_t *kept;
	uint16_t *replay_out;
	uint32_t commit, qkv_stride;
} Gc4GdnArg;

static inline CudaStageState *Gc4Base(Gc4State *s)
{
	return &s->pack.base;
}

static inline const CudaStageState *Gc4BaseC(const Gc4State *s)
{
	return &s->pack.base;
}

static inline const Gc4Variant *Gc4Var(const Gc4State *s)
{
	return (const Gc4Variant *)s->pack.base.spec->cfg;
}

typedef struct Gc4NormSpec
{
	const uint16_t *src;
	uint16_t *dst;
	uint32_t dim;
	float scale;
} Gc4NormSpec;

static inline SparkStatus Gc4NormApply(const Gc4Frame *f, const Gc4Norm *n, const Gc4NormSpec *sp)
{
	if ( GigaChat4Skl2_gc4_gated_norm_256(
			f->step->rows, 1u, 1u, 0u, 1u, f->stream, sp->src, n->w, n->gu, n->gd,
			sp->dst, f->step->rows, sp->dim, sp->dim, 0u, GC4_EPS, sp->scale) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4NormRun(
	const Gc4Frame *f, const Gc4Norm *n, const uint16_t *src, uint16_t *dst, uint32_t dim)
{
	return Gc4NormApply(f, n, &(const Gc4NormSpec){ src, dst, dim, GC4_NORM_GATE });
}

static inline SparkStatus Gc4NormAdd(
	const Gc4Frame *f, const Gc4Norm *n, const uint16_t *src, uint16_t *res, uint32_t dim)
{
	if ( GigaChat4Skl2_gc4_gated_norm_res_add_256(
			f->step->rows, 1u, 1u, 0u, 1u, f->stream, src, res, n->w, n->gu, n->gd,
			res, f->step->rows, dim, dim, 0u, GC4_EPS, GC4_NORM_GATE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

#include "gigachat4_b1_helpers.h"

static inline SparkStatus Gc4GdnEdges(
	Gc4State *s, const Gc4Frame *f, const Gc4Layer *L, const Gc4GdnArg *a, uint8_t *pool)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t seqs = step->sequences;
	const uint32_t heads = s->gdn_heads;
	const uint32_t kh = s->gdn_qk / GC4_GDN_K_DIM;
	if ( step->positions != 0 &&
			GigaChat4Skl2_qwen_gdn_exact_edge_pre_128_128_pdl(
				seqs, heads, GC4_GDN_V_DIM / LM_WARP_LANES, 0u, 1u, f->stream, pool,
				(uint32_t)s->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin,
				a->kept, step->positions, s->gdn_qh, s->gdn_kh, s->gdn_val, a->ba, L->gdn_a_log,
				L->gdn_dt_bias, s->gdn_mixed, kh, heads, seqs, a->commit,
				step->sequence_row_indices) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Gc4GdnChunk(s, f, L, pool) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( step->positions != 0 &&
			GigaChat4Skl2_qwen_gdn_exact_edge_post_128_128_pdl(
				seqs, heads, GC4_GDN_V_DIM / LM_WARP_LANES, 0u, 1u, f->stream, pool,
				(uint32_t)s->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin,
				a->kept, step->positions, s->gdn_qh, s->gdn_kh, s->gdn_val, a->ba, L->gdn_a_log,
				L->gdn_dt_bias, s->gdn_mixed, kh, heads, seqs, a->commit,
				step->sequence_row_indices) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GdnWave(
	Gc4State *s, const Gc4Frame *f, const Gc4Layer *L, const Gc4GdnArg *a, uint8_t *pool)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t seqs = step->sequences;
	const uint32_t istride = a->qkv_stride != 0u ? a->qkv_stride : s->gdn_channels;
	const uint32_t rt = (step->rows + LM_CAUSAL_CONV_TILE_ROWS - 1u) / LM_CAUSAL_CONV_TILE_ROWS;
	const uint32_t ct = (s->gdn_channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
	uint16_t *win = s->gdn_window + (uint64_t)L->gdn_slot * Gc4BaseC(s)->slots * (s->gdn_window_bytes / 2u);
	if ( GigaChat4Skl2_qwen_gdn_conv_prefill_2d_4_128_pdl(
			seqs, ct, rt, 0u, 1u, f->stream, win, step->recurrent_index, step->sequence_row_begin,
			a->kept, a->qkv, L->gdn_conv, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_qk, s->gdn_v,
			istride, seqs, rt == 1u ? 1u : 0u, step->sequence_row_indices) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rt > 1u &&
			GigaChat4Skl2_qwen_gdn_conv_window_commit_4_pdl(
				seqs, (s->gdn_channels + GC4_THREADS - 1u) / GC4_THREADS, 1u, 0u, 1u, f->stream, win,
				step->recurrent_index, step->sequence_row_begin, a->kept, a->qkv, s->gdn_channels,
				istride, seqs, step->sequence_row_indices) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Gc4GdnEdges(s, f, L, a, pool);
}

static inline SparkStatus Gc4GdnConv(
	Gc4State *s, const Gc4Frame *f, const Gc4Layer *L, const Gc4GdnArg *a, uint16_t *win)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t seqs = step->sequences;
	const uint32_t heads = s->gdn_heads;
	const uint32_t istride = a->qkv_stride != 0u ? a->qkv_stride : s->gdn_channels;
	const uint32_t gb = (heads + (GC4_THREADS / LM_WARP_LANES) - 1u) / (GC4_THREADS / LM_WARP_LANES);
	const uint32_t cb = (s->gdn_channels + GC4_THREADS - 1u) / GC4_THREADS;
	if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * seqs )
	{
		if ( GigaChat4Skl2_qwen_gdn_conv_split_serial_4_128_pdl(
				seqs, cb + gb, 1u, 0u, 1u, f->stream, win, step->recurrent_index,
				step->sequence_row_begin, a->kept, a->qkv, L->gdn_conv, a->ba, L->gdn_a_log,
				L->gdn_dt_bias, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ret, s->gdn_beta,
				a->replay_out, s->gdn_qk, s->gdn_v, heads, istride, cb, seqs, a->commit,
				step->sequence_row_indices) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( GigaChat4Skl2_gdn_conv_split_tiled_4_128_pdl(
				seqs, (s->gdn_channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS,
				1u, 0u, 1u, f->stream, win, step->recurrent_index, step->sequence_row_begin,
				a->kept, a->qkv, L->gdn_conv, s->gdn_qh, s->gdn_kh, s->gdn_val, a->replay_out,
				s->gdn_qk, s->gdn_v, heads, istride, seqs, a->commit,
				step->sequence_row_indices) != SPARK_GPU_SUCCESS ||
			GigaChat4Skl2_qwen_gdn_gate_only_128_pdl(
				gb, rows, 1u, 0u, 1u, f->stream, a->ba, L->gdn_a_log, L->gdn_dt_bias,
				s->gdn_ret, s->gdn_beta, heads, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GdnTree(
	Gc4State *s, const Gc4Frame *f, const Gc4Layer *L, const Gc4GdnArg *a, uint16_t *win)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	if ( LmCausalConvLaunchC(
				GC4_GDN_CONV, LM_CONV_SWISH, 0u, 1u, win, step->recurrent_index, step->sequence_row_begin,
				a->kept, a->qkv, L->gdn_conv, s->gdn_qkv, s->gdn_channels, step->sequences, a->commit,
				step->sequence_row_indices, rows, f->stream, step->parent_rows) != SPARK_GPU_SUCCESS ||
			GigaChat4Skl2_qwen_gdn_split_expand_gate_256_128_pdl(
				rows, 1u, 1u, 0u, 1u, f->stream, s->gdn_qkv, a->ba, L->gdn_a_log, L->gdn_dt_bias,
				s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ret, s->gdn_beta, s->gdn_qk, s->gdn_v,
				s->gdn_heads, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GdnRecur(
	Gc4State *s, const Gc4Frame *f, const Gc4Layer *L, const Gc4GdnArg *a)
{
	const CudaStageState *base = Gc4BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t seqs = step->sequences;
	const uint32_t heads = s->gdn_heads;
	const bool tree = step->tree != 0u && a->commit == 0u;
	uint8_t *pool = s->gdn_state + (uint64_t)L->gdn_slot * base->slots * s->gdn_state_bytes;
	uint16_t *win = s->gdn_window + (uint64_t)L->gdn_slot * base->slots * (s->gdn_window_bytes / 2u);
	if ( !tree && a->commit != 0u && a->kept == 0 && CudaStagePrefillWave(step) )
		return Gc4GdnWave(s, f, L, a, pool);
	const SparkStatus cst = tree ? Gc4GdnTree(s, f, L, a, win) : Gc4GdnConv(s, f, L, a, win);
	if ( cst != SPARK_STATUS_OK )
		return cst;
	const SparkGpuError de = (a->commit != 0u && a->kept == 0 && CudaStagePrefillWave(step))
		? LmDeltaRuleChunkLaunchC(
			GC4_GDN_V_DIM, pool, (uint32_t)s->gdn_state_bytes, step->recurrent_index,
			step->sequence_row_begin, a->kept, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ret,
			s->gdn_beta, s->gdn_mixed, heads, 1u, seqs, a->commit, step->sequence_row_indices, f->stream)
		: LmDeltaRuleLaunchC(
			GC4_GDN_V_DIM, rows, pool, (uint32_t)s->gdn_state_bytes, step->recurrent_index,
			step->sequence_row_begin, a->kept, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ret,
			s->gdn_beta, s->gdn_mixed, heads, 1u, seqs, a->commit, step->sequence_row_indices,
			f->stream, tree ? step->state_loads : 0, tree ? step->state_saves : 0,
			tree ? s->gdn_snapshots : 0);
	if ( de != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GdnSave(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L, bool fused)
{
	const uint32_t rows = f->step->rows;
	const uint32_t ba_cols = s->gdn_heads + s->gdn_heads;
	const uint64_t replay = (uint64_t)L->gdn_slot * GC4_VERIFY_ROWS;
	uint16_t *rep_qkv = s->replay_qkv + replay * s->gdn_channels;
	if ( (!fused && SparkGpuMemcpyAsync(
				rep_qkv, s->gdn_qkv, (uint64_t)rows * s->gdn_channels * sizeof(uint16_t),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream) != SPARK_GPU_SUCCESS) ||
			SparkGpuMemcpyAsync(
				s->replay_ba + replay * ba_cols, s->gdn_ba, (uint64_t)rows * ba_cols * sizeof(uint16_t),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GdnProj(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t heads = s->gdn_heads;
	const uint32_t ba_cols = heads + heads;
	const bool fused = step->tree == 0u;
	if ( step->commit == 0u && rows > GC4_VERIFY_ROWS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( fused )
	{
		const uint32_t qw = s->gdn_channels + s->gdn_v;
		if ( CUDA_STAGE_LIN(f, &L->gdn_qkvz, s->mla.normed, s->gdn_qkvz, rows, v->hidden, qw) != LM_LAUNCH_OK ||
				CUDA_STAGE_BF16(f, L->gdn_ba, s->mla.normed, s->gdn_ba, 0, rows, v->hidden, ba_cols) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint64_t eb = s->is_fp8 != 0u ? 1u : 2u;
		const uint64_t sc_off = (uint64_t)s->gdn_channels * (v->hidden / GC4_FP8_BLOCK);
		const CudaStageWeight w_z = {
			(const uint8_t *)L->gdn_qkvz.weight + (uint64_t)s->gdn_channels * v->hidden * eb,
			L->gdn_qkvz.scale != 0 ? (const float *)L->gdn_qkvz.scale + sc_off : 0
		};
		if ( CUDA_STAGE_LIN(f, &L->gdn_qkvz, s->mla.normed, s->gdn_qkv, rows, v->hidden, s->gdn_channels) != LM_LAUNCH_OK ||
				CUDA_STAGE_LIN(f, &w_z, s->mla.normed, s->gdn_z, rows, v->hidden, s->gdn_v) != LM_LAUNCH_OK ||
				CUDA_STAGE_BF16(f, L->gdn_ba, s->mla.normed, s->gdn_ba, 0, rows, v->hidden, ba_cols) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return step->commit == 0u ? Gc4GdnSave(s, f, L, fused) : SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GdnAttn(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const SparkStatus pst = Gc4GdnProj(s, f, L);
	if ( pst != SPARK_STATUS_OK )
		return pst;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *base = Gc4BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t heads = s->gdn_heads;
	const uint32_t qkvz_w = s->gdn_channels + s->gdn_v;
	const bool fused = step->tree == 0u;
	uint16_t *rep_qkv = s->replay_qkv + (uint64_t)L->gdn_slot * GC4_VERIFY_ROWS * s->gdn_channels;
	const uint16_t *qkv_in = fused ? s->gdn_qkvz : rep_qkv;
	const Gc4GdnArg ga = {
		qkv_in, s->gdn_ba, 0, (fused && step->commit == 0u) ? rep_qkv : 0, step->commit, fused ? qkvz_w : 0u
	};
	CudaStageRowState(base, L->gdn_slot, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkStatus st = Gc4GdnRecur(s, f, L, &ga);
	CudaStageRowState(base, L->gdn_slot, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( GigaChat4Skl2_head_rmsnorm_sigmoid_gate_pdl_exact_128_bf16(
			(heads + 7u) >> 3u, rows, 1u, 0u, 1u, f->stream, s->gdn_mixed,
			fused ? s->gdn_qkvz : s->gdn_z, L->gdn_norm, s->gdn_mixed, rows, heads,
			fused ? qkvz_w : s->gdn_v, fused ? s->gdn_channels : 0u) != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->gdn_out, s->gdn_mixed, s->mla.partial, rows, s->gdn_v, v->hidden) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

#include "gigachat4_stage_attn_helpers.h"

static inline SparkStatus Gc4FullAttn(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	Gc4AttnCtx c;
	memset(&c, 0, sizeof(c));
	SparkStatus status = Gc4InitCtx(&c, s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = Gc4PrepQkv(&c);
	if ( status == SPARK_STATUS_OK )
		status = Gc4PrepIdx(&c);
	if ( status == SPARK_STATUS_OK )
		status = Gc4PrepQuery(&c);
	if ( status == SPARK_STATUS_OK )
		status = c.use_kv_gather ? Gc4RunGather(&c) : Gc4RunStd(&c);
	return status == SPARK_STATUS_OK ? Gc4OutProj(&c) : status;
}

#include "gigachat4_fast_helpers.h"

static inline SparkStatus Gc4MoeRoute(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes_n = rows * GC4_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, GC4_TOP_K, s->local_experts + 1u);
	const uint32_t n_up = (v->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (v->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( CUDA_STAGE_BF16(f, L->router, s->mla.normed, 0, m->router_f32, rows, v->hidden, v->experts) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rows <= 4u )
	{
		if ( GigaChat4Skl2_hy4_sigmoid_route_small_256(
				1u, 1u, 1u, 0u, 1u, f->stream, m->router_f32, L->router_bias, rows, v->experts,
				s->expert_first, s->local_experts, GC4_ROUTED_SCALE, step->route_fault,
				m->route_expert, m->route_weight, m->packed_expert, m->group_row_offset,
				m->route_packed_row, m->route_source_token, m->packed_weight,
				tile_m, n_up, m->tile_prefix_up, n_down, m->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( GigaChat4Skl2_ling_group_topk_256(
			(rows + 7u) / 8u, 1u, 1u, 0u, 1u, f->stream, m->router_f32, L->router_bias, rows, v->experts,
			1u, 1u, s->expert_first, s->local_experts, GC4_ROUTED_SCALE, step->route_fault,
			m->route_expert, m->route_weight) != SPARK_GPU_SUCCESS ||
			GigaChat4Skl2_moe_route_build_packed_256(
				1u, 1u, 1u, 0u, 1u, f->stream, m->route_expert, m->route_weight, routes_n, GC4_TOP_K,
				s->local_experts + 1u, m->group_row_offset, m->route_packed_row, m->route_source_token,
				m->packed_expert, m->packed_weight, tile_m, n_up, m->tile_prefix_up, n_down,
				m->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4SharedMlp(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	const uint32_t rows = f->step->rows;
	CudaStageMoeBuf *m = &s->moe;
	if ( CUDA_STAGE_BF16(f, L->shared_gu, s->mla.normed, m->shared_gu, 0, rows, v->hidden, 2u * s->shared_rows) !=
				LM_LAUNCH_OK ||
			GigaChat4Skl2_ling_silu_mul_limit_256(
				rows, 1u, 1u, 0u, 1u, f->stream, m->shared_gu, m->shared_act, s->shared_rows,
				4u, GC4_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_BF16(f, L->shared_down, m->shared_act, m->shared_out, 0, rows, s->shared_rows, v->hidden) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4MoeFfn(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const int32_t fast = Gc4MoeFast(s, f, L);
	if ( fast > 0 )
		return SPARK_STATUS_OK;
	if ( fast == 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus rst = Gc4MoeRoute(s, f, L);
	if ( rst == SPARK_STATUS_OK )
		rst = Gc4SharedMlp(s, f, L);
	if ( rst != SPARK_STATUS_OK )
		return rst;
	const Gc4Variant *v = Gc4Var(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes_n = rows * GC4_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	const int32_t nv_up = Gc4MoeFused(s, f, L, routes_n);
	if ( nv_up == 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const LmLocalExpertRoutes routes = CudaStageMoeRoutes(m, rows, GC4_TOP_K, s->local_experts, step->multiprocessors);
	const CudaStageExpPairSpec pair = {
		&L->moe_w1, &L->moe_w3, &L->moe_w2, s->mla.normed, s->expert_codec,
		v->experts, v->hidden, v->moe_inter, CudaStageExact(step), CudaStagePrefillWave(step)
	};
	if ( nv_up < 0 &&
			(!CudaStageMoeUpPair(&routes, m, &pair, f->stream) ||
			GigaChat4Skl2_ling_silu_clamp_packed_256(
				LmVecBlocksC(v->moe_inter, GC4_THREADS), routes_n, 1u, 0u, 1u, f->stream,
				m->expert_gate, m->expert_up, m->packed_weight, m->group_row_offset,
				s->local_experts, m->expert_act, v->moe_inter, 4u, GC4_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !CudaStageMoeDown(&routes, m, &pair, f->stream) ||
			GigaChat4Skl2_ling_moe_local_finalize_256(
				LmVecBlocksC(v->hidden, GC4_THREADS), rows, 1u, 0u, 1u, f->stream, m->expert_out,
				m->route_packed_row, m->route_expert, m->route_weight, m->shared_out,
				s->mla.partial, GC4_TOP_K, s->local_experts, v->hidden, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4StepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	Gc4State *s = (Gc4State *)model;
	return CudaStageStepInit(Gc4BaseC(s), step, (Gc4Frame *)frame_void, queue, CUDA_STEP_RECURRENT);
}

static inline SparkStatus Gc4TapOut(const Gc4State *s, const Gc4Frame *f, uint32_t index)
{
	if ( s->tap_slab == 0 || s->tap_output[index] < 0 )
		return SPARK_STATUS_OK;
	const uint32_t hid = Gc4Var(s)->hidden;
	const SparkStageRunnerStep *step = f->step;
	uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride +
		(uint64_t)s->tap_output[index] * hid;
	if ( GigaChat4Skl2_m4_tap_copy_bf16_256(
			((hid >> 3u) + GC4_THREADS - 1u) / GC4_THREADS, step->rows, 1u, 0u, 1u, f->stream,
			step->hidden_bf16, dst, step->rows, hid, s->tap_stride) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4StepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const Gc4Frame *f = (const Gc4Frame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	const Gc4Layer *L = &s->layers[index];
	(void)queue;
	if ( index >= v->layers )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const Gc4Norm *next_n = index + 1u < v->layers ? &s->layers[index + 1u].in_norm : &s->final_norm;
	SparkStatus status = SPARK_STATUS_OK;
	if ( v->hidden > 2560u || index == 0u )
		status = Gc4NormRun(f, &L->in_norm, step->hidden_bf16, s->mla.normed, v->hidden);
	if ( status == SPARK_STATUS_OK )
		status = L->is_full != 0u ? Gc4FullAttn(s, f, L) : Gc4GdnAttn(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(Gc4BaseC(s), f->stream, s->mla.partial, step->rows);
	if ( status == SPARK_STATUS_OK )
		status = Gc4PostPair(s, f, &L->post_attn_norm, &L->pre_mlp_norm, s->mla.normed);
	if ( status == SPARK_STATUS_OK )
		status = index < v->dense_layers ? Gc4DenseFfn(s, f, L) : Gc4MoeFfn(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(Gc4BaseC(s), f->stream, s->mla.partial, step->rows);
	if ( status == SPARK_STATUS_OK )
		status = Gc4PostPair(s, f, &L->post_mlp_norm, next_n, v->hidden <= 2560u ? s->mla.normed : 0);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( Gc4TapOut(s, f, index) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageLayerDone(Gc4BaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus Gc4StepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const Gc4Frame *f = (const Gc4Frame *)frame_void;
	SparkGpuStream stream = (SparkGpuStream)queue;
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( v->hidden > 2560u )
	{
		status = Gc4NormRun(f, &s->final_norm, f->step->hidden_bf16, s->mla.normed, v->hidden);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	if ( SparkGpuMemcpyAsync(
			f->step->hidden_bf16, s->mla.normed, (uint64_t)f->step->rows * v->hidden * sizeof(uint16_t),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(
	Gc4StepRun, Gc4StepBegin, Gc4StepLayer, Gc4StepEnd, Gc4Frame, Gc4Var((const Gc4State *)model)->layers)

static inline SparkStatus Gc4KeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *base = Gc4BaseC(s);
	const Gc4Frame f = { step, (SparkGpuStream)stream_void };
	SparkStatus status = CudaStageKeepRowsCheck(base, step, kept);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( step->tree != 0u )
	{
		status = CudaStageKeepMoveTwoViewsC(
			GC4_PAGE_SLOTS, GC4_KV_SLOT_BYTES, s->kv_views, v->full_layers, GC4_SLOT,
			GC4_IDX_SLOT_BYTES, s->idx_views, v->full_layers, GC4_IDX_DIM, base, step, kept, stream_void, true);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	for ( uint32_t i = 0u; i < v->layers; ++i )
	{
		const Gc4Layer *L = &s->layers[i];
		if ( L->is_full != 0u )
			continue;
		const uint64_t rep = (uint64_t)L->gdn_slot * GC4_VERIFY_ROWS;
		const Gc4GdnArg ga = {
			s->replay_qkv + rep * s->gdn_channels, s->replay_ba + rep * 2u * s->gdn_heads, kept, 0, 1u, 0u
		};
		status = Gc4GdnRecur(s, &f, L, &ga);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	return CudaStageLaunched();
}

static inline SparkStatus Gc4TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	return CudaStageTapPlanApplyC(
		v->tag, "a layer output is its bf16 residual before final GatedNorm", plan,
		s->tap_output, v->layers, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t Gc4Accepts(const SparkStageRunnerConfiguration *cfg)
{
	const uint32_t lc = cfg->linear_weight_codec;
	const uint32_t ec = cfg->expert_weight_codec != 0u ? cfg->expert_weight_codec : lc;
	const bool lin_ok = lc == SPARK_WEIGHT_CODEC_FP8_E4M3 || lc == SPARK_WEIGHT_CODEC_BF16;
	const bool exp_ok = ec == SPARK_WEIGHT_CODEC_BF16 || ec == SPARK_WEIGHT_CODEC_FP8_E4M3 ||
		ec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	return (lin_ok && exp_ok) ? 1u : 0u;
}

static inline SparkStatus Gc4Prepare(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Gc4State *s = (Gc4State *)model;
	s->is_fp8 = cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	s->expert_codec = cfg->expert_weight_codec != 0u ? cfg->expert_weight_codec : cfg->linear_weight_codec;
	s->context_capacity = cfg->kv_pages_per_sequence * GC4_PAGE_SLOTS;
	s->collective_capacity = cfg->device_collective != 0 ? cfg->device_collective->max_active_sequence_count : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4ConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const uint32_t tp = cfg != 0 ? cfg->tp_degree : 0u;
	const bool bad_p = tp == 0u || cfg->tp_rank >= tp || (GC4_VOCAB % tp) != 0u || (v->heads % tp) != 0u;
	const bool bad_m = tp == 0u || (v->experts % tp) != 0u || (v->dense_inter % tp) != 0u || (v->moe_inter % tp) != 0u;
	const bool bad_g = tp == 0u || (v->gdn_k_heads % tp) != 0u || (v->gdn_v_heads % tp) != 0u;
	if ( bad_p || bad_m || bad_g )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t le = v->experts / tp;
	const uint32_t ef = cfg->tp_rank * le;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", tp }, { "tp_rank", cfg->tp_rank }, { "hidden", v->hidden }, { "layers", v->layers },
		{ "full_layers", v->full_layers }, { "gdn_layers", v->gdn_layers }, { "dense_layers", v->dense_layers },
		{ "vocab_rows", GC4_VOCAB / tp }, { "dense_rows", v->dense_inter / tp }, { "shared_rows", v->moe_inter / tp },
		{ "experts", v->experts }, { "local_experts", le }, { "expert_first", ef }, { "top_k", GC4_TOP_K },
		{ "moe_intermediate", v->moe_inter }, { "is_fp8", s->is_fp8 }
	};
	const SparkStatus st = CUDA_STAGE_PACK_EXPECT(v->tag, &s->pack.pack, checks);
	if ( st != SPARK_STATUS_OK )
		return st;
	s->local_heads = v->heads / tp;
	s->local_experts = le;
	s->expert_first = ef;
	s->dense_rows = v->dense_inter / tp;
	s->shared_rows = v->moe_inter / tp;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4ShapeFn(void *model)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *st = Gc4BaseC(s);
	s->gdn_heads = v->gdn_v_heads / st->tp_degree;
	s->gdn_qk = (v->gdn_k_heads / st->tp_degree) * GC4_GDN_K_DIM;
	s->gdn_v = s->gdn_heads * GC4_GDN_V_DIM;
	s->gdn_channels = 2u * s->gdn_qk + s->gdn_v;
	s->gdn_state_bytes = (uint64_t)s->gdn_heads * GC4_GDN_K_DIM * GC4_GDN_V_DIM * sizeof(float);
	s->gdn_window_bytes = (uint64_t)s->gdn_channels * GC4_GDN_CONV * sizeof(uint16_t);
	CudaStageIdxCap(&s->context_capacity, &s->local_capacity, &s->bitmap_words, st->tp_degree, GC4_IDX_TOPK);
	s->indexing_units_max = CudaStageIdxUnits(st->max_rows, v->hidden, s->local_heads * GC4_SLOT, GC4_IDX_TOPK);
	s->partial_stride = CudaStageLatentStride(st->max_rows, s->local_heads, GC4_KV_LORA, v->hidden);
	return SPARK_STATUS_OK;
}

static inline uint64_t Gc4PlaceGdn(Gc4State *s, uint8_t *base_ptr, uint32_t lane)
{
	const CudaStageState *st = Gc4BaseC(s);
	const uint64_t rows = st->max_rows;
	const uint64_t gdn_l = Gc4Var(s)->gdn_layers;
	const CudaStageSlice gdn[] = {
		CUDA_STAGE_SLICE(s->gdn_state, lane == 0u ? gdn_l * st->slots * s->gdn_state_bytes : 0u),
		CUDA_STAGE_SLICE(s->gdn_window, lane == 0u ? gdn_l * st->slots * s->gdn_window_bytes : 0u),
		CUDA_STAGE_SLICE(s->replay_qkv, gdn_l * GC4_VERIFY_ROWS * s->gdn_channels * 2u),
		CUDA_STAGE_SLICE(s->replay_ba, gdn_l * GC4_VERIFY_ROWS * 4u * s->gdn_heads),
		CUDA_STAGE_SLICE(s->gdn_qkvz, rows * (s->gdn_channels + s->gdn_v) * 2u),
		CUDA_STAGE_SLICE(s->gdn_qkv, rows * s->gdn_channels * 2u),
		CUDA_STAGE_SLICE(s->gdn_z, rows * s->gdn_v * 2u),
		CUDA_STAGE_SLICE(s->gdn_ba, rows * 4u * s->gdn_heads),
		CUDA_STAGE_SLICE(s->gdn_qh, rows * s->gdn_v * 2u),
		CUDA_STAGE_SLICE(s->gdn_kh, rows * s->gdn_v * 2u),
		CUDA_STAGE_SLICE(s->gdn_val, rows * s->gdn_v * 2u),
		CUDA_STAGE_SLICE(s->gdn_mixed, rows * s->gdn_v * 2u),
		CUDA_STAGE_SLICE(s->gdn_ret, rows * s->gdn_v * 4u),
		CUDA_STAGE_SLICE(s->gdn_beta, rows * s->gdn_heads * 4u),
		CUDA_STAGE_SLICE(s->gdn_snapshots, LmDeltaRuleSnapshotBytes(s->gdn_heads, GC4_GDN_K_DIM, GC4_GDN_V_DIM)),
	};
	return CUDA_STAGE_PLACE(gdn, base_ptr);
}

static inline uint64_t Gc4Plan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *st = Gc4BaseC(s);
	const uint64_t rows = st->max_rows;
	const uint64_t deg = st->tp_degree;
	const uint64_t qb = rows * (s->local_heads * GC4_SLOT * 2u + GC4_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES);
	const uint32_t sel_e = (uint32_t)(((rows + deg - 1u) / deg) * deg * GC4_IDX_TOPK);
	const CudaStageMlaSpec mla = {
		.rows = rows, .q_bytes = qb,
		.gathered_bytes = CudaStageMaxU64(deg * qb, (uint64_t)s->indexing_units_max * v->hidden * 2u),
		.comm_bytes = CudaStageIdxCommBytes(rows, deg, s->partial_stride, GC4_IDX_TOPK),
		.slots = st->slots, .degree = st->tp_degree, .hidden = v->hidden, .q_lora = GC4_Q_LORA,
		.q_dim = GC4_QK_DIM, .kv_slot = GC4_SLOT, .latent_dim = GC4_KV_LORA, .val_dim = GC4_V_DIM,
		.local_heads = s->local_heads, .idx_width = GC4_IDX_WIDTH, .idx_dim = GC4_IDX_DIM,
		.idx_heads = GC4_IDX_HEADS, .local_cap = s->local_capacity, .bitmap_words = s->bitmap_words,
		.sel_elems = sel_e, .split_elems = sel_e,
		.flags = CUDA_MLA_QLORA | CUDA_MLA_OGATE | CUDA_MLA_IDX
	};
	const CudaStageMoeSpec moe = {
		.rows = rows, .hidden = v->hidden, .dense_rows = s->dense_rows, .shared_rows = s->shared_rows,
		.experts = v->experts, .local_experts = s->local_experts, .top_k = GC4_TOP_K, .moe_inter = v->moe_inter,
		.flags = CUDA_MOE_ROUTE_GLOBAL | CUDA_MOE_PACKED | CUDA_MOE_GATE_UP | CUDA_MOE_SHARED
	};
	const uint64_t off = CudaStagePlaceMla(Gc4PlaceGdn(s, base_ptr, lane), &s->mla, &mla, base_ptr);
	return CudaStagePlaceMoe(off, &s->moe, &moe, base_ptr);
}

static inline SparkStatus Gc4Head(void *model, SparkStageRunnerModelGeometry *geometry)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	geometry->tree_verify = 1u;
	geometry->head_prenormed = 1u;
	geometry->logit_softcap = SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(
		v->tag, &s->pack.pack, Gc4BaseC(s)->tp_degree, GC4_VOCAB, v->hidden, geometry, false, true, true);
}

static inline void Gc4AddNorm(CudaStageTensors *t, const char *pfx, uint32_t dim, Gc4Norm *n)
{
	const uint64_t wb = (uint64_t)dim * sizeof(uint16_t);
	const CudaStagePlainTensor items[3] = {
		{ ".weight", wb, (const void **)&n->w },
		{ ".gate_up", GC4_NORM_RANK * wb, (const void **)&n->gu },
		{ ".gate_down", GC4_NORM_RANK * wb, (const void **)&n->gd }
	};
	CudaStageAddPlain3(t, pfx, "bf16", items);
}

static inline SparkStatus Gc4GlobalTensors(void *model, CudaStageTensors *t)
{
	Gc4State *s = (Gc4State *)model;
	CudaStageTensorsAdd(t, "yarn_inv_freq", "f32", (uint64_t)(GC4_QK_ROPE / 2u) * 4u, (const void **)&s->inv_freq, 0u);
	Gc4AddNorm(t, "final_norm", Gc4Var(s)->hidden, &s->final_norm);
	return SPARK_STATUS_OK;
}

static inline void Gc4FullTensors(Gc4State *s, Gc4Layer *L, CudaStageTensors *t)
{
	const uint32_t H = Gc4Var(s)->hidden;
	const uint32_t fp = s->is_fp8;
	const uint32_t lh = s->local_heads;
	CudaStageAddLin(t, "attn_q_a", &L->q_a, (const uint32_t[4]){ GC4_Q_LORA, H, fp, 0u });
	Gc4AddNorm(t, "attn_q_a_norm", GC4_Q_LORA, &L->q_a_norm);
	CudaStageAddLin(t, "attn_q_b", &L->q_b, (const uint32_t[4]){ lh * GC4_QK_DIM, GC4_Q_LORA, fp, 0u });
	CudaStageAddLin(t, "attn_kv_a", &L->kv_a, (const uint32_t[4]){ GC4_SLOT, H, fp, 0u });
	Gc4AddNorm(t, "attn_kv_a_norm", GC4_KV_LORA, &L->kv_a_norm);
	CudaStageTensorsAdd(t, "attn_uk", "bf16", (uint64_t)lh * GC4_KV_LORA * GC4_QK_NOPE * 2u, (const void **)&L->uk, 0u);
	CudaStageTensorsAdd(t, "attn_uv", "bf16", (uint64_t)lh * GC4_V_DIM * GC4_KV_LORA * 2u, (const void **)&L->uv, 0u);
	CudaStageTensorsAdd(t, "attn_gate", "bf16", (uint64_t)lh * GC4_V_DIM * H * 2u, (const void **)&L->o_gate, 0u);
	CudaStageAddLin(t, "attn_out", &L->o_proj, (const uint32_t[4]){ H, lh * GC4_V_DIM, fp, 0u });
	CudaStageAddLin(t, "index_q", &L->idx_q, (const uint32_t[4]){ GC4_IDX_WIDTH, GC4_Q_LORA, fp, 0u });
	CudaStageTensorsAdd(t, "index_k", "bf16", (uint64_t)GC4_IDX_DIM * H * 2u, (const void **)&L->idx_k, 0u);
	CudaStageTensorsAdd(t, "index_k_norm", "bf16", (uint64_t)GC4_IDX_DIM * 2u, (const void **)&L->idx_k_norm, 0u);
	CudaStageTensorsAdd(t, "index_weights", "bf16", (uint64_t)GC4_IDX_HEADS * H * 2u, (const void **)&L->idx_weights, 0u);
}

static inline void Gc4GdnTensors(const Gc4State *s, Gc4Layer *L, CudaStageTensors *t)
{
	const uint32_t H = Gc4Var(s)->hidden;
	const uint32_t fp = s->is_fp8;
	const uint64_t conv_b = (uint64_t)s->gdn_channels * GC4_GDN_CONV * 2u;
	CudaStageAddLin(t, "gdn_qkvz", &L->gdn_qkvz, (const uint32_t[4]){ s->gdn_channels + s->gdn_v, H, fp, 0u });
	CudaStageTensorsAdd(t, "gdn_ba", "bf16", 4ULL * s->gdn_heads * H, (const void **)&L->gdn_ba, 0u);
	CudaStageTensorsAdd(t, "gdn_conv", "bf16", conv_b, (const void **)&L->gdn_conv, 0u);
	CudaStageTensorsAdd(t, "gdn_a_log", "f32", (uint64_t)s->gdn_heads * 4u, (const void **)&L->gdn_a_log, 0u);
	CudaStageTensorsAdd(t, "gdn_dt_bias", "f32", (uint64_t)s->gdn_heads * 4u, (const void **)&L->gdn_dt_bias, 0u);
	CudaStageTensorsAdd(t, "gdn_norm", "bf16", (uint64_t)GC4_GDN_V_DIM * 2u, (const void **)&L->gdn_norm, 0u);
	CudaStageAddLin(t, "gdn_out", &L->gdn_out, (const uint32_t[4]){ H, s->gdn_v, fp, 0u });
}

static inline void Gc4FfnTensors(const Gc4State *s, Gc4Layer *L, uint32_t index, CudaStageTensors *t)
{
	const Gc4Variant *v = Gc4Var(s);
	const uint64_t H = v->hidden;
	if ( index < v->dense_layers )
	{
		CudaStageTensorsAdd(t, "ffn_gate_up", "bf16", 4ULL * s->dense_rows * H, (const void **)&L->ffn_gate_up, 0u);
		CudaStageTensorsAdd(t, "ffn_down", "bf16", H * s->dense_rows * 2u, (const void **)&L->ffn_down, 0u);
		return;
	}
	CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)v->experts * H * 2u, (const void **)&L->router, 0u);
	CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)v->experts * 4u, (const void **)&L->router_bias, 0u);
	CudaStageTensorsAdd(t, "shared_gate_up", "bf16", 4ULL * s->shared_rows * H, (const void **)&L->shared_gu, 0u);
	CudaStageTensorsAdd(t, "shared_down", "bf16", H * s->shared_rows * 2u, (const void **)&L->shared_down, 0u);
	CudaStageAddMoeTriplet(
		t, &L->moe_w1, &L->moe_w3, &L->moe_w2,
		(const uint32_t[5]){ s->expert_codec, s->local_experts, v->moe_inter, v->hidden, 0u });
}

static inline SparkStatus Gc4LayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	Gc4Layer *L = &s->layers[index];
	Gc4AddNorm(t, "input_norm", v->hidden, &L->in_norm);
	Gc4AddNorm(t, "post_attn_norm", v->hidden, &L->post_attn_norm);
	Gc4AddNorm(t, "pre_mlp_norm", v->hidden, &L->pre_mlp_norm);
	Gc4AddNorm(t, "post_mlp_norm", v->hidden, &L->post_mlp_norm);
	if ( SparkGigaChat4IsFullAttn(index) != 0u )
		Gc4FullTensors(s, L, t);
	else
		Gc4GdnTensors(s, L, t);
	Gc4FfnTensors(s, L, index, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4Arrange(void *model)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	uint32_t fn = 0u;
	uint32_t gn = 0u;
	for ( uint32_t i = 0u; i < v->layers; ++i )
	{
		Gc4Layer *L = &s->layers[i];
		L->is_full = SparkGigaChat4IsFullAttn(i);
		L->full_slot = L->is_full != 0u ? fn++ : 0u;
		L->gdn_slot = L->is_full == 0u ? gn++ : 0u;
		s->tap_output[i] = -1;
	}
	if ( fn != v->full_layers || gn != v->gdn_layers )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline uint32_t Gc4RecurrentParts(const void *model, CudaStageRecurrent *parts)
{
	const Gc4State *s = (const Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	parts[0] = (CudaStageRecurrent){ s->gdn_state, s->gdn_state_bytes, v->gdn_layers };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->gdn_window, s->gdn_window_bytes, v->gdn_layers };
	return 2u;
}

static inline uint32_t Gc4ReportFields(const void *model, CudaStageReportField *fields)
{
	const Gc4State *s = (const Gc4State *)model;
	return CudaStageReportTriple(Gc4BaseC(s), fields,
		(CudaStageReportField){ "is_fp8", s->is_fp8 },
		(CudaStageReportField){ "expert_first", s->expert_first },
		(CudaStageReportField){ "partial_stride", s->partial_stride });
}

static inline void Gc4LaneSharedCopy(void *to_void, const void *from_void)
{
	Gc4State *to = (Gc4State *)to_void;
	const Gc4State *from = (const Gc4State *)from_void;
	to->gdn_state = from->gdn_state;
	to->gdn_window = from->gdn_window;
	CUDA_STAGE_COPY_TAP(to, from);
}
