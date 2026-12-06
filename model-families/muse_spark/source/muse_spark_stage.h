#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/route.h"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_muse_spark_embedded.h"

#define MS_TP SPARK_MUSE_SPARK_TP16_STAGE_TP_DEGREE
#define MS_HIDDEN SPARK_MUSE_SPARK_TP16_STAGE_HIDDEN
#define MS_LAYERS SPARK_MUSE_SPARK_TP16_STAGE_LAYERS
#define MS_VOCAB SPARK_MUSE_SPARK_TP16_STAGE_VOCAB
#define MS_HEADS SPARK_MUSE_SPARK_TP16_STAGE_HEADS
#define MS_KV_HEADS SPARK_MUSE_SPARK_TP16_STAGE_KV_HEADS
#define MS_LOCAL_HEADS SPARK_MUSE_SPARK_TP16_STAGE_LOCAL_HEADS
#define MS_LOCAL_KV_HEADS SPARK_MUSE_SPARK_TP16_STAGE_LOCAL_KV_HEADS
#define MS_HEAD_DIM SPARK_MUSE_SPARK_TP16_STAGE_HEAD_DIM
#define MS_LOCAL_Q_WIDTH (MS_LOCAL_HEADS * MS_HEAD_DIM)
#define MS_LOCAL_KV_WIDTH (MS_LOCAL_KV_HEADS * MS_HEAD_DIM)
#define MS_LOCAL_QKVG_WIDTH (2u * MS_LOCAL_Q_WIDTH + 2u * MS_LOCAL_KV_WIDTH)
#define MS_SLIDING_WINDOW SPARK_MUSE_SPARK_TP16_STAGE_SLIDING_WINDOW
#define MS_SLIDING_LAYERS SPARK_MUSE_SPARK_TP16_STAGE_SLIDING_LAYERS
#define MS_FULL_LAYERS SPARK_MUSE_SPARK_TP16_STAGE_FULL_LAYERS
#define MS_MOE_HIDDEN SPARK_MUSE_SPARK_TP16_STAGE_MOE_HIDDEN
#define MS_MOE_INTER SPARK_MUSE_SPARK_TP16_STAGE_MOE_INTER
#define MS_LOCAL_PRE_EXP (MS_MOE_HIDDEN / MS_TP)
#define MS_LOCAL_POST_EXP (MS_HIDDEN / MS_TP)
#define MS_EXPERTS SPARK_MUSE_SPARK_TP16_STAGE_EXPERTS
#define MS_LOCAL_EXPERTS SPARK_MUSE_SPARK_TP16_STAGE_LOCAL_EXPERTS
#define MS_TOP_K SPARK_MUSE_SPARK_TP16_STAGE_TOP_K
#define MS_PAGE_SLOTS SPARK_MUSE_SPARK_TP16_STAGE_PAGE_SLOTS
#define MS_KV_SLOT_BYTES SPARK_MUSE_SPARK_TP16_STAGE_SLOT_BYTES
#define MS_KV_PAGE_BYTES (MS_KV_SLOT_BYTES * MS_PAGE_SLOTS)
#define MS_SPLITK_MAX 32u
#define MS_SPLITK_MAX_ROWS 32u
#define MS_ROPE_THETA 500000.0
#define MS_RMS_EPS 1.0e-5f
#define MS_POST_EPS 1.0e-8f
#define MS_ATTN_SCALE 0.6841258107984375f
#define MS_LOGIT_SOFTCAP 20.0f
#define MS_LOGIT_SCALE 0.17677669529663687f
#define MS_TAG "sparkpipe_muse_spark"
#define MS_NAME "muse-spark-open-816b"
#define MS_REPORT_TAG "MUSE_SPARK-STATE"

static inline bool MsIsFullAttention(uint32_t layer) { return (layer % 4u) == 1u; }
static inline bool MsIsBf16ExpertLayer(uint32_t layer) { return layer == 0u || layer == MS_LAYERS - 1u; }

typedef struct MuseSparkLayer
{
	const float *input_norm, *pre_ffn_norm, *pre_expert_norm, *post_expert_norm, *post_ffn_norm, *attn_res_ab, *ffn_res_ab;
	const uint16_t *qkv_gate_proj, *o_proj, *pre_expert_proj, *post_expert_proj;
	const float *router_w, *router_bias;
	const uint8_t *moe_w1, *moe_w1_scale, *moe_w3, *moe_w3_scale, *moe_w2, *moe_w2_scale;
	uint32_t kv_index, is_full, is_bf16_experts;
} MuseSparkLayer;

typedef struct MuseSparkState
{
	CudaStagePackState pack_state;
	const float *head_norm;
	float *inv_freq, *ones_f32;
	float inv_freq_host[MS_HEAD_DIM / 2u];
	uint32_t tables_uploaded;
	MuseSparkLayer layers[MS_LAYERS];
	LmKvShardView sliding_views[MS_SLIDING_LAYERS];
	LmKvShardView full_views[MS_FULL_LAYERS];
	uint32_t expert_first;
	int16_t tap_output[MS_LAYERS];
	uint16_t *tap_slab;
	uint64_t tap_stride;
	float *stream_f32, *router_in_f32, *router_logits_f32, *route_wt, *packed_weight, *attn_split_buf;
	uint16_t *normed_bf16, *qkvg_bf16, *q_bf16, *attn_out_bf16, *proj_bf16;
	uint16_t *pre_exp_local_bf16, *pre_exp_gathered_bf16, *moe_in_bf16;
	uint16_t *expert_act_bf16, *expert_out_bf16, *moe_acc_bf16;
	uint16_t *post_exp_local_bf16, *post_exp_gathered_bf16;
	uint32_t *route_expert, *group_row_offset, *route_packed_row, *route_source_token, *packed_expert;
	uint32_t *tile_prefix_up, *tile_prefix_down;
} MuseSparkState;

typedef struct MuseSparkFrame { const SparkStageRunnerStep *step; } MuseSparkFrame;

static inline const CudaStageState *MsBaseC(const MuseSparkState *s) { return &s->pack_state.base; }
static inline uint32_t MsRowExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline SparkStatus MsLinear(const uint16_t *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = MsRowExact(step);
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, exact == 0u && rows > 8u, exact, step->multiprocessors, stream) == LM_LAUNCH_OK
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline uint32_t MsLaneBucket(uint32_t chunks)
{
	return chunks >= 64u && (chunks % 32u) == 0u ? 2u : (chunks >= 16u && (chunks % 16u) == 0u ? 1u : 0u);
}

static inline SparkStatus MsRunAttention(MuseSparkState *s, const MuseSparkLayer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, exact = MsRowExact(step), win = L->is_full != 0u ? 0u : MS_SLIDING_WINDOW;
	const LmKvShardView *kv = L->is_full != 0u ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index];
	SparkStatus st = MsLinear(L->qkv_gate_proj, s->normed_bf16, s->qkvg_bf16, rows, MS_HIDDEN, MS_LOCAL_QKVG_WIDTH, step, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	CudaStageRowState(MsBaseC(s), L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( MuseSparkSkl2_ms_attn_prep_store_64(rows, MS_LOCAL_HEADS + MS_LOCAL_KV_HEADS, 1u, 0u, 1u, stream,
		kv, s->qkvg_bf16, s->inv_freq, step->sequence_of_row, step->positions, store_pos, s->q_bf16,
		rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, L->is_full == 0u ? 1u : 0u, MS_RMS_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(MsBaseC(s), L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( step->tree != 0u )
	{
		if ( exact != 0u && rows <= MS_SPLITK_MAX_ROWS )
		{
			if ( MuseSparkSkl2_ms_gqa64_tree_splitk(rows, MS_LOCAL_KV_HEADS, 16u, 0u, 1u, stream,
				kv, s->q_bf16, step->sequence_of_row, step->context_length, step->positions,
				step->fork_positions, step->slot_offsets, s->attn_split_buf,
				rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, 16u, win, MS_ATTN_SCALE) != SPARK_GPU_SUCCESS ||
				MuseSparkSkl2_ms_gqa64_reduce_onorm_gate(rows, MS_LOCAL_HEADS, 1u, 0u, 1u, stream,
				s->attn_split_buf, s->qkvg_bf16, s->attn_out_bf16,
				rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, 16u, MS_RMS_EPS) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( MuseSparkSkl2_ms_gqa64_tree(rows, MS_LOCAL_KV_HEADS, 1u, 0u, 1u, stream,
			kv, s->q_bf16, s->qkvg_bf16, step->sequence_of_row, step->context_length, step->positions,
			step->fork_positions, step->slot_offsets, s->attn_out_bf16,
			rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, win, MS_ATTN_SCALE, MS_RMS_EPS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( (exact != 0u && rows <= MS_SPLITK_MAX_ROWS) || rows <= 8u )
	{
		const uint32_t splits = (exact != 0u || rows <= 2u) ? 16u : (rows <= 4u ? 8u : 4u);
		if ( MuseSparkSkl2_ms_gqa64_splitk(rows, MS_LOCAL_KV_HEADS, splits, 0u, 1u, stream,
			kv, s->q_bf16, step->sequence_of_row, step->context_length, step->positions, s->attn_split_buf,
			rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, splits, win, MS_ATTN_SCALE) != SPARK_GPU_SUCCESS ||
			MuseSparkSkl2_ms_gqa64_reduce_onorm_gate(rows, MS_LOCAL_HEADS, 1u, 0u, 1u, stream,
			s->attn_split_buf, s->qkvg_bf16, s->attn_out_bf16,
			rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, splits, MS_RMS_EPS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( MuseSparkSkl2_ms_gqa64_direct(rows, MS_LOCAL_KV_HEADS, 1u, 0u, 1u, stream,
		kv, s->q_bf16, s->qkvg_bf16, step->sequence_of_row, step->context_length, step->positions, s->attn_out_bf16,
		rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, win, MS_ATTN_SCALE, MS_RMS_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (st = MsLinear(L->o_proj, s->attn_out_bf16, s->proj_bf16, rows, MS_LOCAL_Q_WIDTH, MS_HIDDEN, step, stream)) != SPARK_STATUS_OK )
		return st;
	if ( MsBaseC(s)->tp_degree > 1u && (st = CudaStageAllReduceSum(MsBaseC(s), stream, s->proj_bf16, rows)) != SPARK_STATUS_OK )
		return st;
	if ( MuseSparkSkl2_ms_post_attn_res_pre_ffn_256(rows, 1u, 1u, 0u, 1u, stream,
		s->proj_bf16, L->attn_res_ab, s->stream_f32, L->pre_ffn_norm, s->normed_bf16, s->router_in_f32,
		rows, MS_HIDDEN, MS_POST_EPS, MS_RMS_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsRunNvfp4Experts(MuseSparkState *s, const MuseSparkLayer *L, uint32_t rows, uint32_t routes, uint32_t exact, SparkGpuStream stream)
{
	const uint32_t mean = (routes + MS_EXPERTS - 1u) / MS_EXPERTS;
	if ( exact == 0u && (rows > LM_SKINNY_ROWS_WIDE || mean > 2u) )
	{
		static const uint32_t kU[3] = { MUSESPARKSKL2_moe_nvfp4_w1w3_m16, MUSESPARKSKL2_moe_nvfp4_w1w3_m32, MUSESPARKSKL2_moe_nvfp4_w1w3_m48 };
		static const uint32_t kD[3] = { MUSESPARKSKL2_moe_nvfp4_w2_m16, MUSESPARKSKL2_moe_nvfp4_w2_m32, MUSESPARKSKL2_moe_nvfp4_w2_m48 };
		const uint32_t mi = rows <= 128u ? 0u : (rows < 512u ? 1u : 2u);
		const SparkGpuArg ua[12] = { SparkGpuArgP(L->moe_w1), SparkGpuArgP(L->moe_w1_scale), SparkGpuArgP(L->moe_w3), SparkGpuArgP(L->moe_w3_scale), SparkGpuArgP(s->moe_in_bf16), SparkGpuArgP(s->ones_f32), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->route_source_token), SparkGpuArgU32(MS_LOCAL_EXPERTS), SparkGpuArgU32(MS_MOE_HIDDEN), SparkGpuArgU32(MS_MOE_INTER) };
		const SparkGpuArg da[12] = { SparkGpuArgP(L->moe_w2), SparkGpuArgP(L->moe_w2_scale), SparkGpuArgP(0), SparkGpuArgP(0), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgP(0), SparkGpuArgP(s->expert_out_bf16), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(0), SparkGpuArgU32(MS_LOCAL_EXPERTS), SparkGpuArgU32(MS_MOE_INTER), SparkGpuArgU32(MS_MOE_HIDDEN) };
		if ( MuseSparkSkl2LaunchArgs(kU[mi], MS_LOCAL_EXPERTS * (MS_MOE_INTER / 64u), 1u, 1u, 256u, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
			MuseSparkSkl2LaunchArgs(kD[mi], MS_LOCAL_EXPERTS * (MS_MOE_HIDDEN / 128u), 1u, 1u, 256u, 1u, 0u, stream, da, 12u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	static const uint32_t kU[2][3] = {
		{ MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_batched_l8, MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_batched_l16, MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_batched_l32 },
		{ MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_single_l8, MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_single_l16, MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_single_l32 }
	};
	static const uint32_t kD[2][3] = {
		{ MUSESPARKSKL2_moe_nvfp4_skinny_w2_batched_l8, MUSESPARKSKL2_moe_nvfp4_skinny_w2_batched_l16, MUSESPARKSKL2_moe_nvfp4_skinny_w2_batched_l32 },
		{ MUSESPARKSKL2_moe_nvfp4_skinny_w2_single_l8, MUSESPARKSKL2_moe_nvfp4_skinny_w2_single_l16, MUSESPARKSKL2_moe_nvfp4_skinny_w2_single_l32 }
	};
	const uint32_t ub = MsLaneBucket(MS_MOE_HIDDEN >> 5u), db = MsLaneBucket(MS_MOE_INTER >> 5u);
	const uint32_t up_pb = 256u / (8u << ub), dn_spb = (256u / (8u << db)) * 4u, sg = rows == 1u ? 1u : 0u, gy = sg ? routes : MS_LOCAL_EXPERTS;
	const SparkGpuArg ua[12] = { SparkGpuArgP(L->moe_w1), SparkGpuArgP(L->moe_w1_scale), SparkGpuArgP(L->moe_w3), SparkGpuArgP(L->moe_w3_scale), SparkGpuArgP(s->moe_in_bf16), SparkGpuArgP(s->ones_f32), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(sg ? s->packed_expert : s->route_source_token), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgU32(MS_MOE_HIDDEN), SparkGpuArgU32(MS_MOE_INTER), SparkGpuArgU32(MS_LOCAL_EXPERTS) };
	const SparkGpuArg ds[9] = { SparkGpuArgP(L->moe_w2), SparkGpuArgP(L->moe_w2_scale), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->packed_expert), SparkGpuArgP(s->expert_out_bf16), SparkGpuArgU32(MS_MOE_INTER), SparkGpuArgU32(MS_MOE_HIDDEN), SparkGpuArgU32(MS_LOCAL_EXPERTS) };
	const SparkGpuArg db_a[8] = { SparkGpuArgP(L->moe_w2), SparkGpuArgP(L->moe_w2_scale), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->expert_out_bf16), SparkGpuArgU32(MS_MOE_INTER), SparkGpuArgU32(MS_MOE_HIDDEN), SparkGpuArgU32(MS_LOCAL_EXPERTS) };
	if ( MuseSparkSkl2LaunchArgs(kU[sg][ub], (MS_MOE_INTER + up_pb - 1u) / up_pb, gy, 1u, 256u, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
		MuseSparkSkl2LaunchArgs(kD[sg][db], (MS_MOE_HIDDEN + dn_spb - 1u) / dn_spb, gy, 1u, 256u, 1u, 0u, stream, sg ? ds : db_a, sg ? 9u : 8u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsRunBf16Experts(MuseSparkState *s, const MuseSparkLayer *L, uint32_t rows, uint32_t routes, uint32_t exact, uint32_t sms, SparkGpuStream stream)
{
	const uint16_t *w1 = (const uint16_t *)L->moe_w1, *w3 = (const uint16_t *)L->moe_w3, *w2 = (const uint16_t *)L->moe_w2;
	const uint32_t mean = (routes + MS_EXPERTS - 1u) / MS_EXPERTS;
	if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
	{
		static const uint32_t kU[3] = { MUSESPARKSKL2_moe_bf16_mma_w1w3_16x64, MUSESPARKSKL2_moe_bf16_mma_w1w3_32x64, MUSESPARKSKL2_moe_bf16_mma_w1w3_64x64 };
		static const uint32_t kD[3] = { MUSESPARKSKL2_moe_bf16_mma_w2_16x64, MUSESPARKSKL2_moe_bf16_mma_w2_32x64, MUSESPARKSKL2_moe_bf16_mma_w2_64x128 };
		const uint32_t mi = mean <= 16u ? 0u : (mean <= 32u ? 1u : 2u), thr = mean <= 16u ? 128u : 256u;
		const SparkGpuArg ua[10] = { SparkGpuArgP(w1), SparkGpuArgP(w3), SparkGpuArgP(s->moe_in_bf16), SparkGpuArgP(s->ones_f32), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->route_source_token), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgU32(MS_LOCAL_EXPERTS), SparkGpuArgU32(MS_MOE_HIDDEN), SparkGpuArgU32(MS_MOE_INTER) };
		const SparkGpuArg da[7] = { SparkGpuArgP(w2), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->expert_out_bf16), SparkGpuArgU32(MS_LOCAL_EXPERTS), SparkGpuArgU32(MS_MOE_INTER), SparkGpuArgU32(MS_MOE_HIDDEN) };
		if ( MuseSparkSkl2LaunchArgs(kU[mi], mean <= 16u ? sms * 4u : sms * 2u, 1u, 1u, thr, 1u, 0u, stream, ua, 10u) != SPARK_GPU_SUCCESS ||
			MuseSparkSkl2LaunchArgs(kD[mi], mean <= 16u ? sms * 3u : sms * 2u, 1u, 1u, thr, 1u, 0u, stream, da, 7u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint32_t w1b = (MS_MOE_INTER + 3u) / 4u, w2c = MS_MOE_INTER >> 3u, lb = (w2c >= 32u && (w2c % 32u) == 0u) ? 2u : (w2c >= 16u ? 1u : 0u);
	const uint32_t w2b = (MS_MOE_HIDDEN + (128u / (8u << lb)) - 1u) / (128u / (8u << lb)), sg = rows == 1u ? 1u : 0u;
	static const uint32_t kW2[2][3] = {
		{ MUSESPARKSKL2_moe_bf16_skinny_w2_batched_l8, MUSESPARKSKL2_moe_bf16_skinny_w2_batched_l16, MUSESPARKSKL2_moe_bf16_skinny_w2_batched_l32 },
		{ MUSESPARKSKL2_moe_bf16_skinny_w2_single_l8, MUSESPARKSKL2_moe_bf16_skinny_w2_single_l16, MUSESPARKSKL2_moe_bf16_skinny_w2_single_l32 }
	};
	const SparkGpuArg ds[8] = { SparkGpuArgP(w2), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->packed_expert), SparkGpuArgP(s->expert_out_bf16), SparkGpuArgU32(MS_MOE_INTER), SparkGpuArgU32(MS_MOE_HIDDEN), SparkGpuArgU32(MS_LOCAL_EXPERTS) };
	const SparkGpuArg db[7] = { SparkGpuArgP(w2), SparkGpuArgP(s->expert_act_bf16), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->expert_out_bf16), SparkGpuArgU32(MS_MOE_INTER), SparkGpuArgU32(MS_MOE_HIDDEN), SparkGpuArgU32(MS_LOCAL_EXPERTS) };
	const SparkGpuError e1 = sg != 0u
		? MuseSparkSkl2_moe_bf16_skinny_w1w3_single(w1b, routes, 1u, 0u, 1u, stream, w1, w3, s->moe_in_bf16, s->ones_f32, s->group_row_offset, s->packed_expert, s->expert_act_bf16, MS_MOE_HIDDEN, MS_MOE_INTER, MS_LOCAL_EXPERTS)
		: MuseSparkSkl2_moe_bf16_skinny_w1w3_batched(w1b, MS_LOCAL_EXPERTS, 1u, 0u, 1u, stream, w1, w3, s->moe_in_bf16, s->ones_f32, s->group_row_offset, s->route_source_token, s->expert_act_bf16, MS_MOE_HIDDEN, MS_MOE_INTER, MS_LOCAL_EXPERTS);
	if ( e1 != SPARK_GPU_SUCCESS || MuseSparkSkl2LaunchArgs(kW2[sg][lb], w2b, sg ? routes : MS_LOCAL_EXPERTS, 1u, 128u, 1u, 0u, stream, sg ? ds : db, sg ? 8u : 7u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsRunMoe(MuseSparkState *s, uint32_t layer_idx, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const MuseSparkLayer *L = &s->layers[layer_idx];
	const CudaStageState *b = MsBaseC(s);
	const uint32_t rows = step->rows, routes = rows * MS_TOP_K, tp = b->tp_degree;
	SparkStatus st = SPARK_STATUS_OK;
	if ( MuseSparkSkl2_ms_router_gemv_f32(rows, MS_EXPERTS / 8u, 1u, 0u, 1u, stream, s->router_in_f32, L->router_w, s->router_logits_f32, rows, MS_HIDDEN, MS_EXPERTS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rows <= 8u )
	{
		if ( MuseSparkSkl2_g4_moe_sigmoid_route_small_256(1u, 1u, 1u, 0u, 1u, stream, s->router_logits_f32, L->router_bias, rows, MS_EXPERTS, MS_TOP_K, s->expert_first, MS_LOCAL_EXPERTS, 1.0f, 0u, step->route_fault, s->route_expert, s->route_wt, s->packed_expert, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_weight, 16u, MS_MOE_INTER / 64u, s->tile_prefix_up, MS_MOE_HIDDEN / 64u, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( MuseSparkSkl2_g4_moe_sigmoid_topk_local_256((rows + 7u) / 8u, 1u, 1u, 0u, 1u, stream, s->router_logits_f32, L->router_bias, rows, MS_EXPERTS, MS_TOP_K, s->expert_first, MS_LOCAL_EXPERTS, 1.0f, 0u, step->route_fault, s->route_expert, s->route_wt) != SPARK_GPU_SUCCESS ||
		MuseSparkSkl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, s->route_expert, s->route_wt, routes, MS_TOP_K, MS_LOCAL_EXPERTS + 1u, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight, 16u, MS_MOE_INTER / 64u, s->tile_prefix_up, MS_MOE_HIDDEN / 64u, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t pre_cols = MS_MOE_HIDDEN / tp;
	if ( (st = MsLinear(L->pre_expert_proj, s->normed_bf16, s->pre_exp_local_bf16, rows, MS_HIDDEN, pre_cols, step, stream)) != SPARK_STATUS_OK )
		return st;
	uint16_t *pre_src = s->pre_exp_local_bf16;
	if ( tp > 1u )
	{
		if ( (st = CudaStageRound(b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, pre_cols, s->pre_exp_local_bf16, s->pre_exp_gathered_bf16)) != SPARK_STATUS_OK )
			return st;
		pre_src = s->pre_exp_gathered_bf16;
	}
	if ( MuseSparkSkl2_ms_gather_pre_expert_norm_256(rows, 1u, 1u, 0u, 1u, stream, pre_src, L->pre_expert_norm, s->moe_in_bf16, rows, tp, pre_cols, MS_RMS_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = L->is_bf16_experts != 0u
		? MsRunBf16Experts(s, L, rows, routes, MsRowExact(step), step->multiprocessors, stream)
		: MsRunNvfp4Experts(s, L, rows, routes, MsRowExact(step), stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( MuseSparkSkl2_ms_post_expert_norm_acc_256(rows, 1u, 1u, 0u, 1u, stream,
		s->expert_out_bf16, L->post_expert_norm, s->route_expert, s->route_packed_row, s->route_wt, s->moe_acc_bf16,
		rows, MS_TOP_K, MS_LOCAL_EXPERTS, MS_MOE_HIDDEN, MS_POST_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( tp > 1u && (st = CudaStageRound(b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, MS_MOE_HIDDEN, s->moe_acc_bf16, s->moe_acc_bf16)) != SPARK_STATUS_OK )
		return st;
	const uint32_t post_cols = MS_HIDDEN / tp;
	if ( (st = MsLinear(L->post_expert_proj, s->moe_acc_bf16, s->post_exp_local_bf16, rows, MS_MOE_HIDDEN, post_cols, step, stream)) != SPARK_STATUS_OK )
		return st;
	uint16_t *post_src = s->post_exp_local_bf16;
	if ( tp > 1u )
	{
		if ( (st = CudaStageRound(b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, post_cols, s->post_exp_local_bf16, s->post_exp_gathered_bf16)) != SPARK_STATUS_OK )
			return st;
		post_src = s->post_exp_gathered_bf16;
	}
	uint16_t *tap_dst = (s->tap_slab != 0 && s->tap_output[layer_idx] >= 0) ? (s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[layer_idx] * MS_HIDDEN) : (uint16_t *)0;
	const bool is_last = (layer_idx + 1u == MS_LAYERS);
	const float *next_w = is_last ? s->head_norm : s->layers[layer_idx + 1u].input_norm;
	uint16_t *next_dst = is_last ? step->hidden_bf16 : s->normed_bf16;
	const float next_center = is_last ? 0.0f : 1.0f;
	if ( MuseSparkSkl2_ms_post_ffn_gather_res_next_norm_256(rows, 1u, 1u, 0u, 1u, stream,
		post_src, L->post_ffn_norm, L->ffn_res_ab, s->stream_f32, next_w, next_dst, tap_dst,
		rows, tp, post_cols, MS_POST_EPS, MS_RMS_EPS, next_center, s->tap_stride) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsUploadTables(MuseSparkState *s, SparkGpuStream stream)
{
	if ( s->tables_uploaded != 0u ) return SPARK_STATUS_OK;
	if ( SparkGpuMemcpyAsync(s->inv_freq, s->inv_freq_host, sizeof(s->inv_freq_host), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	const uint64_t rtk = (uint64_t)MsBaseC(s)->max_rows * MS_TOP_K;
	float *ones = (float *)malloc(rtk * sizeof(float));
	if ( !ones ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint64_t i = 0u; i < rtk; ++i ) ones[i] = 1.0f;
	const SparkGpuError oe = SparkGpuMemcpyAsync(s->ones_f32, ones, rtk * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE, stream);
	const SparkGpuError se = oe == SPARK_GPU_SUCCESS ? SparkGpuStreamSynchronize(stream) : oe;
	free(ones);
	if ( se != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->tables_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_raw, void *stream_ptr)
{
	MuseSparkState *s = (MuseSparkState *)model;
	MuseSparkFrame *f = (MuseSparkFrame *)frame_raw;
	const CudaStageState *b = MsBaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !step || !f || step->rows == 0u || step->rows > b->max_rows || step->sequences == 0u || step->sequences > b->slots || b->kv_attached == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = MsUploadTables(s, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	st = CudaStageCheckTreeBeginC(step, false, 0);
	if ( st != SPARK_STATUS_OK ) return st;
	f->step = step;
	if ( MuseSparkSkl2_ms_embed_norm_pre_norm_256(step->rows, 1u, 1u, 0u, 1u, stream,
		step->hidden_bf16, s->layers[0].input_norm, s->stream_f32, s->normed_bf16, step->rows, MS_HIDDEN, MS_RMS_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsStepLayer(void *model, void *frame_raw, uint32_t index, void *stream_ptr)
{
	MuseSparkState *s = (MuseSparkState *)model;
	MuseSparkFrame *f = (MuseSparkFrame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !f || !f->step || index >= MS_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = MsRunAttention(s, &s->layers[index], f->step, stream);
	if ( st == SPARK_STATUS_OK ) st = MsRunMoe(s, index, f->step, stream);
	if ( st == SPARK_STATUS_OK ) CudaStageLayerDone(MsBaseC(s), index);
	return st;
}

static inline SparkStatus MsStepEnd(void *model, void *frame_raw, SparkStatus status, void *stream_ptr)
{
	(void)model; (void)frame_raw; (void)stream_ptr;
	return status == SPARK_STATUS_OK ? CudaStageLaunched() : status;
}

CUDA_STAGE_DEFINE_STEP(MsStep, MsStepBegin, MsStepLayer, MsStepEnd, MuseSparkFrame, MS_LAYERS)

static inline SparkStatus MsKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	MuseSparkState *s = (MuseSparkState *)model;
	const uint32_t elems = MS_LOCAL_KV_WIDTH * 2u;
	return CudaStageKeepMoveTwoViewsC(MS_PAGE_SLOTS, MS_KV_SLOT_BYTES, s->sliding_views, MS_SLIDING_LAYERS, elems,
		MS_KV_SLOT_BYTES, s->full_views, MS_FULL_LAYERS, elems, MsBaseC(s), step, kept, stream_void, false);
}

static inline SparkStatus MsTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	MuseSparkState *s = (MuseSparkState *)model;
	if ( !s ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return CudaStageTapPlanApplyC(MS_TAG, "a layer output is its residual stream after the MoE add", plan, s->tap_output, MS_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t MsAccepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus MsConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	MuseSparkState *s = (MuseSparkState *)model;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", MS_HIDDEN }, { "layers", MS_LAYERS }, { "vocab", MS_VOCAB },
		{ "heads", MS_HEADS }, { "kv_heads", MS_KV_HEADS }, { "head_dim", MS_HEAD_DIM },
		{ "sliding_window", MS_SLIDING_WINDOW }, { "moe_hidden", MS_MOE_HIDDEN },
		{ "moe_inter", MS_MOE_INTER }, { "experts", MS_EXPERTS }, { "top_k", MS_TOP_K }
	};
	return CUDA_STAGE_PACK_EXPECT(MS_TAG, &s->pack_state.pack, checks);
}

static inline SparkStatus MsHeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	MuseSparkState *s = (MuseSparkState *)model;
	geometry->tree_verify = 1u; geometry->head_prenormed = 1u; geometry->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	geometry->logit_softcap = MS_LOGIT_SOFTCAP; geometry->logit_scale = MS_LOGIT_SCALE;
	return CudaStageHeadCheckC(MS_TAG, &s->pack_state.pack, MS_TP, MS_VOCAB, MS_HIDDEN, geometry, false, false, true);
}

static inline uint64_t MsPlanFn(void *model, uint8_t *base, uint32_t lane)
{
	MuseSparkState *s = (MuseSparkState *)model;
	const uint64_t rows = MsBaseC(s)->max_rows, H = MS_HIDDEN, M = MS_MOE_HIDDEN, I = MS_MOE_INTER;
	const uint64_t b2 = sizeof(uint16_t), b4 = sizeof(float), rtk = rows * MS_TOP_K, e1 = (MS_LOCAL_EXPERTS + 1u) * sizeof(uint32_t);
	const CudaStageSlice plan[] = {
		{ (void **)&s->inv_freq, lane == 0u ? (MS_HEAD_DIM / 2u) * b4 : 0u },
		{ (void **)&s->ones_f32, lane == 0u ? rtk * b4 : 0u },
		{ (void **)&s->stream_f32, rows * H * b4 },
		{ (void **)&s->router_in_f32, rows * H * b4 },
		{ (void **)&s->router_logits_f32, rows * MS_EXPERTS * b4 },
		{ (void **)&s->normed_bf16, rows * H * b2 },
		{ (void **)&s->qkvg_bf16, rows * MS_LOCAL_QKVG_WIDTH * b2 },
		{ (void **)&s->q_bf16, rows * MS_LOCAL_Q_WIDTH * b2 },
		{ (void **)&s->attn_out_bf16, rows * MS_LOCAL_Q_WIDTH * b2 },
		{ (void **)&s->proj_bf16, rows * H * b2 },
		{ (void **)&s->pre_exp_local_bf16, rows * MS_LOCAL_PRE_EXP * b2 },
		{ (void **)&s->pre_exp_gathered_bf16, rows * M * b2 },
		{ (void **)&s->moe_in_bf16, rows * M * b2 },
		{ (void **)&s->expert_act_bf16, rtk * I * b2 },
		{ (void **)&s->expert_out_bf16, rtk * M * b2 },
		{ (void **)&s->moe_acc_bf16, rows * M * b2 },
		{ (void **)&s->post_exp_local_bf16, rows * MS_LOCAL_POST_EXP * b2 },
		{ (void **)&s->post_exp_gathered_bf16, rows * H * b2 },
		{ (void **)&s->route_expert, rtk * sizeof(uint32_t) },
		{ (void **)&s->route_wt, rtk * b4 },
		{ (void **)&s->packed_weight, rtk * b4 },
		{ (void **)&s->group_row_offset, e1 },
		{ (void **)&s->route_packed_row, rtk * sizeof(uint32_t) },
		{ (void **)&s->route_source_token, rtk * sizeof(uint32_t) },
		{ (void **)&s->packed_expert, rtk * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, e1 },
		{ (void **)&s->tile_prefix_down, e1 },
		{ (void **)&s->attn_split_buf, (uint64_t)MS_SPLITK_MAX_ROWS * MS_LOCAL_HEADS * MS_SPLITK_MAX * 66u * b4 }
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus MsGlobalTensorsFn(void *model, CudaStageTensors *t)
{
	MuseSparkState *s = (MuseSparkState *)model;
	CudaStageTensorsAdd(t, "head_norm", "f32", (uint64_t)MS_HIDDEN * sizeof(float), (const void **)&s->head_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	MuseSparkState *s = (MuseSparkState *)model;
	MuseSparkLayer *L = &s->layers[index];
	const uint64_t H = MS_HIDDEN, M = MS_MOE_HIDDEN, I = MS_MOE_INTER, b2 = sizeof(uint16_t), b4 = sizeof(float);
	const bool bf16_exp = MsIsBf16ExpertLayer(index);
	L->is_bf16_experts = bf16_exp ? 1u : 0u;
	CudaStageTensorsAdd(t, "input_layernorm", "f32", H * b4, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "pre_ffn_norm", "f32", H * b4, (const void **)&L->pre_ffn_norm, 0u);
	CudaStageTensorsAdd(t, "pre_expert_norm", "f32", M * b4, (const void **)&L->pre_expert_norm, 0u);
	CudaStageTensorsAdd(t, "post_expert_norm", "f32", M * b4, (const void **)&L->post_expert_norm, 0u);
	CudaStageTensorsAdd(t, "post_ffn_norm", "f32", H * b4, (const void **)&L->post_ffn_norm, 0u);
	CudaStageTensorsAdd(t, "attn_res_ab", "f32", 2u * H * b4, (const void **)&L->attn_res_ab, 0u);
	CudaStageTensorsAdd(t, "ffn_res_ab", "f32", 2u * H * b4, (const void **)&L->ffn_res_ab, 0u);
	CudaStageTensorsAdd(t, "self_attn.qkv_gate_proj", "bf16", (uint64_t)MS_LOCAL_QKVG_WIDTH * H * b2, (const void **)&L->qkv_gate_proj, 0u);
	CudaStageTensorsAdd(t, "self_attn.o_proj", "bf16", H * (uint64_t)MS_LOCAL_Q_WIDTH * b2, (const void **)&L->o_proj, 0u);
	CudaStageTensorsAdd(t, "mlp.router_w", "f32", (uint64_t)MS_EXPERTS * H * b4, (const void **)&L->router_w, 0u);
	CudaStageTensorsAdd(t, "mlp.router_bias", "f32", (uint64_t)MS_EXPERTS * b4, (const void **)&L->router_bias, 0u);
	CudaStageTensorsAdd(t, "mlp.pre_expert_proj", "bf16", (uint64_t)MS_LOCAL_PRE_EXP * H * b2, (const void **)&L->pre_expert_proj, 0u);
	CudaStageTensorsAdd(t, "mlp.post_expert_proj", "bf16", (uint64_t)MS_LOCAL_POST_EXP * M * b2, (const void **)&L->post_expert_proj, 0u);
	if ( bf16_exp )
	{
		CudaStageTensorsAdd(t, "mlp.w1", "bf16", (uint64_t)MS_LOCAL_EXPERTS * I * M * b2, (const void **)&L->moe_w1, 0u);
		CudaStageTensorsAdd(t, "mlp.w3", "bf16", (uint64_t)MS_LOCAL_EXPERTS * I * M * b2, (const void **)&L->moe_w3, 0u);
		CudaStageTensorsAdd(t, "mlp.w2", "bf16", (uint64_t)MS_LOCAL_EXPERTS * M * I * b2, (const void **)&L->moe_w2, 0u);
	}
	else
	{
		const uint64_t w13_b = (uint64_t)MS_LOCAL_EXPERTS * I * (M / 2u);
		const uint64_t w13_sb = (uint64_t)MS_LOCAL_EXPERTS * (b4 + I * (M / 16u));
		const uint64_t w2_b = (uint64_t)MS_LOCAL_EXPERTS * M * (I / 2u);
		const uint64_t w2_sb = (uint64_t)MS_LOCAL_EXPERTS * (b4 + M * (I / 16u));
		CudaStageTensorsAdd(t, "mlp.w1", "u8", w13_b, (const void **)&L->moe_w1, 0u);
		CudaStageTensorsAdd(t, "mlp.w1_scale", "u8", w13_sb, (const void **)&L->moe_w1_scale, 0u);
		CudaStageTensorsAdd(t, "mlp.w3", "u8", w13_b, (const void **)&L->moe_w3, 0u);
		CudaStageTensorsAdd(t, "mlp.w3_scale", "u8", w13_sb, (const void **)&L->moe_w3_scale, 0u);
		CudaStageTensorsAdd(t, "mlp.w2", "u8", w2_b, (const void **)&L->moe_w2, 0u);
		CudaStageTensorsAdd(t, "mlp.w2_scale", "u8", w2_sb, (const void **)&L->moe_w2_scale, 0u);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsArrangeFn(void *model)
{
	MuseSparkState *s = (MuseSparkState *)model;
	s->expert_first = MsBaseC(s)->tp_rank * MS_LOCAL_EXPERTS;
	uint32_t sliding = 0u, full = 0u;
	for ( uint32_t i = 0u; i < MS_LAYERS; ++i )
	{
		s->tap_output[i] = -1;
		s->layers[i].is_full = MsIsFullAttention(i) ? 1u : 0u;
		s->layers[i].kv_index = s->layers[i].is_full != 0u ? full++ : sliding++;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsUploadFn(void *model)
{
	MuseSparkState *s = (MuseSparkState *)model;
	for ( uint32_t p = 0u; p < MS_HEAD_DIM / 2u; ++p )
		s->inv_freq_host[p] = (float)(1.0 / pow(MS_ROPE_THETA, 2.0 * (double)p / (double)MS_HEAD_DIM));
	if ( SparkGpuMemcpy(s->inv_freq, s->inv_freq_host, sizeof(s->inv_freq_host), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	const uint64_t rtk = (uint64_t)MsBaseC(s)->max_rows * MS_TOP_K;
	float *ones = (float *)malloc((size_t)(rtk * sizeof(float)));
	if ( !ones ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint64_t i = 0u; i < rtk; ++i ) ones[i] = 1.0f;
	const SparkGpuError oe = SparkGpuMemcpy(s->ones_f32, ones, (size_t)(rtk * sizeof(float)), SPARK_GPU_COPY_HOST_TO_DEVICE);
	free(ones);
	if ( oe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->tables_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline void MsLaneSharedCopy(void *to, const void *from)
{
	MuseSparkState *dst = (MuseSparkState *)to;
	const MuseSparkState *src = (const MuseSparkState *)from;
	dst->inv_freq = src->inv_freq; dst->ones_f32 = src->ones_f32;
	memcpy(dst->inv_freq_host, src->inv_freq_host, sizeof(dst->inv_freq_host));
	dst->tables_uploaded = src->tables_uploaded; dst->pack_state.base.kv_error = src->pack_state.base.kv_error;
	dst->tap_slab = src->tap_slab; dst->tap_stride = src->tap_stride; memcpy(dst->tap_output, src->tap_output, sizeof(dst->tap_output));
}

static inline uint32_t MsReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const MuseSparkState *s = (const MuseSparkState *)model;
	return CudaStageStandardReport(MsBaseC(s), fields, MS_MOE_INTER, s->expert_first);
}

static const CudaStageKvViewDesc kMsKv[] = {
	{ 0u, MS_SLIDING_LAYERS, 0u, MS_PAGE_SLOTS, MS_KV_PAGE_BYTES, MS_KV_SLOT_BYTES, 0u, offsetof(MuseSparkState, sliding_views), 0 },
	{ 1u, MS_FULL_LAYERS, 0u, MS_PAGE_SLOTS, MS_KV_PAGE_BYTES, MS_KV_SLOT_BYTES, 0u, offsetof(MuseSparkState, full_views), 0 }
};

static const SparkGpuStageSpec kMsSpec = {
	.tag = MS_TAG, .report_tag = MS_REPORT_TAG, .tp_degree = MS_TP, .hidden = MS_HIDDEN, .vocab = MS_VOCAB,
	.layers = MS_LAYERS, .epsilon = MS_RMS_EPS, .pack_alignment = SPARK_NAMED_PACK_ALIGNMENT, .has_lanes = 1u, .has_pack = 1u,
	.state_bytes = (uint32_t)sizeof(MuseSparkState), .lane_refusal = SPARK_STATUS_UNSUPPORTED,
	.kv = kMsKv, .kv_count = (uint32_t)CUDA_STAGE_ARRAY_LEN(kMsKv),
	.accepts = MsAccepts, .config = MsConfigFn, .plan = MsPlanFn, .head = MsHeadFn,
	.global_tensors = MsGlobalTensorsFn, .layer_tensors = MsLayerTensorsFn,
	.arrange = MsArrangeFn, .upload = MsUploadFn,
	.report_fields = MsReportFieldsFn, .lane_shared_copy = MsLaneSharedCopy
};

static inline SparkStatus MsOpen(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{ return SparkGpuStageOpen(&kMsSpec, request, model, geometry); }
