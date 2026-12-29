#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/route.h"
#include "inference/runner/stage_model_gpu.h"
#include "runtime/launch.h"
#include "skl2_muse_spark_embedded.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_gpu_stage_ext.h"
#include "sparkpipe/spark_weight_codec.h"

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

static inline bool MsFullAttn(uint32_t layer)
{
	return (layer % 4u) == 1u;
}

static inline bool MsBf16Layer(uint32_t layer)
{
	return layer == 0u || layer == MS_LAYERS - 1u;
}

typedef struct MuseSparkLayer
{
	const float *input_norm, *pre_ffn_norm, *pre_expert_norm, *post_expert_norm;
	const float *post_ffn_norm, *attn_res_ab, *ffn_res_ab;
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

typedef struct MuseSparkFrame
{
	const SparkStageRunnerStep *step;
} MuseSparkFrame;

static inline const CudaStageState *MsBaseC(const MuseSparkState *s)
{
	return &s->pack_state.base;
}

static inline uint32_t MsRowExact(const SparkStageRunnerStep *step)
{
	return step->commit == 0u ? 1u : 0u;
}

#define MS_K(FN, GX, GY, GZ, SM, ...) \
	(MuseSparkSkl2_##FN((GX), (GY), (GZ), 0u, 1u, (SM), __VA_ARGS__) == SPARK_GPU_SUCCESS)

#define MS_LIN(W, SRC, DST, K_DIM, N_DIM, STEP, SM) \
	SgsLinear((W), (SRC), (DST), &(const SgsGemm){ (STEP)->rows, (K_DIM), (N_DIM), \
		MsRowExact(STEP), (STEP)->multiprocessors }, (SM))

static inline uint32_t MsLaneBucket(uint32_t chunks)
{
	if ( chunks >= 64u && (chunks % 32u) == 0u )
		return 2u;
	return (chunks >= 16u && (chunks % 16u) == 0u) ? 1u : 0u;
}

static inline SparkStatus MsAttnTree(
	MuseSparkState *s, const LmKvShardView *kv, uint32_t win, const SparkStageRunnerStep *step, SparkGpuStream sm)
{
	const uint32_t rows = step->rows;
	if ( MsRowExact(step) != 0u && rows <= MS_SPLITK_MAX_ROWS )
	{
		if ( !MS_K(ms_gqa64_tree_splitk, rows, MS_LOCAL_KV_HEADS, 16u, sm, kv, s->q_bf16, step->sequence_of_row,
				step->context_length, step->positions,
				step->fork_positions, step->slot_offsets, s->attn_split_buf,
				rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, 16u, win, MS_ATTN_SCALE) ||
		     !MS_K(ms_gqa64_reduce_onorm_gate, rows, MS_LOCAL_HEADS, 1u, sm, s->attn_split_buf, s->qkvg_bf16,
				s->attn_out_bf16,
				rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, 16u, MS_RMS_EPS) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( !MS_K(ms_gqa64_tree, rows, MS_LOCAL_KV_HEADS, 1u, sm, kv, s->q_bf16, s->qkvg_bf16, step->sequence_of_row,
			step->context_length, step->positions,
			step->fork_positions, step->slot_offsets, s->attn_out_bf16,
			rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, win, MS_ATTN_SCALE, MS_RMS_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsAttnFlat(
	MuseSparkState *s, const LmKvShardView *kv, uint32_t win, const SparkStageRunnerStep *step, SparkGpuStream sm)
{
	const uint32_t rows = step->rows, exact = MsRowExact(step);
	if ( (exact != 0u && rows <= MS_SPLITK_MAX_ROWS) || rows <= 8u )
	{
		uint32_t splits = 4u;
		if ( exact != 0u || rows <= 2u )
			splits = 16u;
		else if ( rows <= 4u )
			splits = 8u;
		if ( !MS_K(ms_gqa64_splitk, rows, MS_LOCAL_KV_HEADS, splits, sm, kv, s->q_bf16, step->sequence_of_row,
				step->context_length, step->positions, s->attn_split_buf,
				rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, splits, win, MS_ATTN_SCALE) ||
		     !MS_K(ms_gqa64_reduce_onorm_gate, rows, MS_LOCAL_HEADS, 1u, sm, s->attn_split_buf, s->qkvg_bf16,
				s->attn_out_bf16,
				rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, splits, MS_RMS_EPS) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( !MS_K(ms_gqa64_direct, rows, MS_LOCAL_KV_HEADS, 1u, sm, kv, s->q_bf16, s->qkvg_bf16, step->sequence_of_row,
			step->context_length, step->positions, s->attn_out_bf16,
			rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, win, MS_ATTN_SCALE, MS_RMS_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsRunAttention(
	MuseSparkState *s, const MuseSparkLayer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, win = L->is_full != 0u ? 0u : MS_SLIDING_WINDOW;
	const LmKvShardView *kv = L->is_full != 0u ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index];
	SparkStatus st = MS_LIN(L->qkv_gate_proj, s->normed_bf16, s->qkvg_bf16, MS_HIDDEN, MS_LOCAL_QKVG_WIDTH, step,
			stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	CudaStageRowState(MsBaseC(s), L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( !MS_K(ms_attn_prep_store_64, rows, MS_LOCAL_HEADS + MS_LOCAL_KV_HEADS, 1u, stream, kv, s->qkvg_bf16,
			s->inv_freq, step->sequence_of_row, step->positions, store_pos, s->q_bf16,
			rows, MS_LOCAL_HEADS, MS_LOCAL_KV_HEADS, L->is_full == 0u ? 1u : 0u, MS_RMS_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(MsBaseC(s), L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	st = step->tree != 0u ? MsAttnTree(s, kv, win, step, stream) : MsAttnFlat(s, kv, win, step, stream);
	if ( st == SPARK_STATUS_OK )
		st = MS_LIN(L->o_proj, s->attn_out_bf16, s->proj_bf16, MS_LOCAL_Q_WIDTH, MS_HIDDEN, step, stream);
	if ( st == SPARK_STATUS_OK && MsBaseC(s)->tp_degree > 1u )
		st = CudaStageAllReduceSum(MsBaseC(s), stream, s->proj_bf16, rows);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !MS_K(ms_post_attn_res_pre_ffn_256, rows, 1u, 1u, stream, s->proj_bf16, L->attn_res_ab, s->stream_f32,
			L->pre_ffn_norm, s->normed_bf16, s->router_in_f32,
			rows, MS_HIDDEN, MS_POST_EPS, MS_RMS_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsNvfpWide(MuseSparkState *s, const MuseSparkLayer *L, uint32_t rows, SparkGpuStream stream)
{
	static const uint32_t kU[3] = {
		MUSESPARKSKL2_moe_nvfp4_w1w3_m16, MUSESPARKSKL2_moe_nvfp4_w1w3_m32, MUSESPARKSKL2_moe_nvfp4_w1w3_m48
	};
	static const uint32_t kD[3] = {
		MUSESPARKSKL2_moe_nvfp4_w2_m16, MUSESPARKSKL2_moe_nvfp4_w2_m32, MUSESPARKSKL2_moe_nvfp4_w2_m48
	};
	uint32_t mi = 2u;
	if ( rows <= 128u )
		mi = 0u;
	else if ( rows < 512u )
		mi = 1u;
	const SparkGpuArg ua[12] = {
		SG_P(L->moe_w1), SG_P(L->moe_w1_scale), SG_P(L->moe_w3), SG_P(L->moe_w3_scale),
		SG_P(s->moe_in_bf16), SG_P(s->ones_f32), SG_P(s->expert_act_bf16),
		SG_P(s->group_row_offset), SG_P(s->route_source_token),
		SG_U32(MS_LOCAL_EXPERTS), SG_U32(MS_MOE_HIDDEN), SG_U32(MS_MOE_INTER)
	};
	const SparkGpuArg da[12] = {
		SG_P(L->moe_w2), SG_P(L->moe_w2_scale), SG_P(0), SG_P(0),
		SG_P(s->expert_act_bf16), SG_P(0), SG_P(s->expert_out_bf16),
		SG_P(s->group_row_offset), SG_P(0),
		SG_U32(MS_LOCAL_EXPERTS), SG_U32(MS_MOE_INTER), SG_U32(MS_MOE_HIDDEN)
	};
	if ( MuseSparkSkl2LaunchArgs(kU[mi], MS_LOCAL_EXPERTS * (MS_MOE_INTER / 64u), 1u, 1u, 256u, 1u, 0u,
			stream, ua, 12u) != SPARK_GPU_SUCCESS ||
	     MuseSparkSkl2LaunchArgs(kD[mi], MS_LOCAL_EXPERTS * (MS_MOE_HIDDEN / 128u), 1u, 1u, 256u, 1u, 0u,
			stream, da, 12u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsNvfpDown(
	MuseSparkState *s, const MuseSparkLayer *L, uint32_t sg, uint32_t gy, SparkGpuStream stream)
{
	static const uint32_t kD[2][3] = {
		{ MUSESPARKSKL2_moe_nvfp4_skinny_w2_batched_l8, MUSESPARKSKL2_moe_nvfp4_skinny_w2_batched_l16,
			MUSESPARKSKL2_moe_nvfp4_skinny_w2_batched_l32 },
		{ MUSESPARKSKL2_moe_nvfp4_skinny_w2_single_l8, MUSESPARKSKL2_moe_nvfp4_skinny_w2_single_l16,
			MUSESPARKSKL2_moe_nvfp4_skinny_w2_single_l32 }
	};
	const uint32_t db = MsLaneBucket(MS_MOE_INTER >> 5u), dn_spb = (256u / (8u << db)) * 4u;
	const uint32_t gx = (MS_MOE_HIDDEN + dn_spb - 1u) / dn_spb;
	if ( sg != 0u )
	{
		const SparkGpuArg ds[9] = {
			SG_P(L->moe_w2), SG_P(L->moe_w2_scale), SG_P(s->expert_act_bf16), SG_P(s->group_row_offset),
			SG_P(s->packed_expert), SG_P(s->expert_out_bf16),
			SG_U32(MS_MOE_INTER), SG_U32(MS_MOE_HIDDEN), SG_U32(MS_LOCAL_EXPERTS)
		};
		return MuseSparkSkl2LaunchArgs(kD[1][db], gx, gy, 1u, 256u, 1u, 0u, stream, ds, 9u) == SPARK_GPU_SUCCESS
			? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	const SparkGpuArg db_a[8] = {
		SG_P(L->moe_w2), SG_P(L->moe_w2_scale), SG_P(s->expert_act_bf16), SG_P(s->group_row_offset),
		SG_P(s->expert_out_bf16), SG_U32(MS_MOE_INTER), SG_U32(MS_MOE_HIDDEN), SG_U32(MS_LOCAL_EXPERTS)
	};
	return MuseSparkSkl2LaunchArgs(kD[0][db], gx, gy, 1u, 256u, 1u, 0u, stream, db_a, 8u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus MsNvfpSkinny(
	MuseSparkState *s, const MuseSparkLayer *L, uint32_t rows, uint32_t routes, SparkGpuStream stream)
{
	static const uint32_t kU[2][3] = {
		{ MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_batched_l8, MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_batched_l16,
			MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_batched_l32 },
		{ MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_single_l8, MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_single_l16,
			MUSESPARKSKL2_moe_nvfp4_skinny_w1w3_single_l32 }
	};
	const uint32_t ub = MsLaneBucket(MS_MOE_HIDDEN >> 5u), up_pb = 256u / (8u << ub);
	const uint32_t sg = rows == 1u ? 1u : 0u, gy = sg != 0u ? routes : MS_LOCAL_EXPERTS;
	const SparkGpuArg ua[12] = {
		SG_P(L->moe_w1), SG_P(L->moe_w1_scale), SG_P(L->moe_w3), SG_P(L->moe_w3_scale),
		SG_P(s->moe_in_bf16), SG_P(s->ones_f32), SG_P(s->group_row_offset),
		SG_P(sg != 0u ? s->packed_expert : s->route_source_token), SG_P(s->expert_act_bf16),
		SG_U32(MS_MOE_HIDDEN), SG_U32(MS_MOE_INTER), SG_U32(MS_LOCAL_EXPERTS)
	};
	if ( MuseSparkSkl2LaunchArgs(kU[sg][ub], (MS_MOE_INTER + up_pb - 1u) / up_pb, gy, 1u, 256u, 1u, 0u,
			stream, ua, 12u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return MsNvfpDown(s, L, sg, gy, stream);
}

static inline SparkStatus MsRunNvfp(
	MuseSparkState *s, const MuseSparkLayer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, routes = rows * MS_TOP_K, mean = (routes + MS_EXPERTS - 1u) / MS_EXPERTS;
	if ( MsRowExact(step) == 0u && (rows > LM_SKINNY_ROWS_WIDE || mean > 2u) )
		return MsNvfpWide(s, L, rows, stream);
	return MsNvfpSkinny(s, L, rows, routes, stream);
}

static inline SparkStatus MsBf16Wide(
	MuseSparkState *s, const MuseSparkLayer *L, uint32_t mean, uint32_t sms, SparkGpuStream stream)
{
	const uint16_t *w1 = (const uint16_t *)L->moe_w1;
	const uint16_t *w3 = (const uint16_t *)L->moe_w3;
	const uint16_t *w2 = (const uint16_t *)L->moe_w2;
	static const uint32_t kU[3] = {
		MUSESPARKSKL2_moe_bf16_mma_w1w3_16x64, MUSESPARKSKL2_moe_bf16_mma_w1w3_32x64,
		MUSESPARKSKL2_moe_bf16_mma_w1w3_64x64
	};
	static const uint32_t kD[3] = {
		MUSESPARKSKL2_moe_bf16_mma_w2_16x64, MUSESPARKSKL2_moe_bf16_mma_w2_32x64,
		MUSESPARKSKL2_moe_bf16_mma_w2_64x128
	};
	uint32_t mi = 2u;
	if ( mean <= 16u )
		mi = 0u;
	else if ( mean <= 32u )
		mi = 1u;
	const uint32_t thr = mean <= 16u ? 128u : 256u;
	const SparkGpuArg ua[10] = {
		SG_P(w1), SG_P(w3), SG_P(s->moe_in_bf16), SG_P(s->ones_f32),
		SG_P(s->group_row_offset), SG_P(s->route_source_token), SG_P(s->expert_act_bf16),
		SG_U32(MS_LOCAL_EXPERTS), SG_U32(MS_MOE_HIDDEN), SG_U32(MS_MOE_INTER)
	};
	const SparkGpuArg da[7] = {
		SG_P(w2), SG_P(s->expert_act_bf16), SG_P(s->group_row_offset),
		SG_P(s->expert_out_bf16), SG_U32(MS_LOCAL_EXPERTS),
		SG_U32(MS_MOE_INTER), SG_U32(MS_MOE_HIDDEN)
	};
	if ( MuseSparkSkl2LaunchArgs(kU[mi], mean <= 16u ? sms * 4u : sms * 2u, 1u, 1u, thr, 1u, 0u,
			stream, ua, 10u) != SPARK_GPU_SUCCESS ||
	     MuseSparkSkl2LaunchArgs(kD[mi], mean <= 16u ? sms * 3u : sms * 2u, 1u, 1u, thr, 1u, 0u,
			stream, da, 7u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsBf16Down(
	MuseSparkState *s, const uint16_t *w2, uint32_t sg, uint32_t gy, SparkGpuStream stream)
{
	static const uint32_t kW2[2][3] = {
		{ MUSESPARKSKL2_moe_bf16_skinny_w2_batched_l8, MUSESPARKSKL2_moe_bf16_skinny_w2_batched_l16,
			MUSESPARKSKL2_moe_bf16_skinny_w2_batched_l32 },
		{ MUSESPARKSKL2_moe_bf16_skinny_w2_single_l8, MUSESPARKSKL2_moe_bf16_skinny_w2_single_l16,
			MUSESPARKSKL2_moe_bf16_skinny_w2_single_l32 }
	};
	const uint32_t w2c = MS_MOE_INTER >> 3u;
	uint32_t lb = 0u;
	if ( w2c >= 32u && (w2c % 32u) == 0u )
		lb = 2u;
	else if ( w2c >= 16u )
		lb = 1u;
	const uint32_t span = 128u / (8u << lb), w2b = (MS_MOE_HIDDEN + span - 1u) / span;
	const SparkGpuArg ds[8] = {
		SG_P(w2), SG_P(s->expert_act_bf16), SG_P(s->group_row_offset), SG_P(s->packed_expert),
		SG_P(s->expert_out_bf16), SG_U32(MS_MOE_INTER), SG_U32(MS_MOE_HIDDEN), SG_U32(MS_LOCAL_EXPERTS)
	};
	const SparkGpuArg db[7] = {
		SG_P(w2), SG_P(s->expert_act_bf16), SG_P(s->group_row_offset), SG_P(s->expert_out_bf16),
		SG_U32(MS_MOE_INTER), SG_U32(MS_MOE_HIDDEN), SG_U32(MS_LOCAL_EXPERTS)
	};
	return MuseSparkSkl2LaunchArgs(kW2[sg][lb], w2b, gy, 1u, 128u, 1u, 0u,
		stream, sg != 0u ? ds : db, sg != 0u ? 8u : 7u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus MsRunBf16(
	MuseSparkState *s, const MuseSparkLayer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, routes = rows * MS_TOP_K, mean = (routes + MS_EXPERTS - 1u) / MS_EXPERTS;
	if ( MsRowExact(step) == 0u && rows > LM_SKINNY_ROWS_WIDE )
		return MsBf16Wide(s, L, mean, step->multiprocessors, stream);
	const uint16_t *w1 = (const uint16_t *)L->moe_w1;
	const uint16_t *w3 = (const uint16_t *)L->moe_w3;
	const uint16_t *w2 = (const uint16_t *)L->moe_w2;
	const uint32_t w1b = (MS_MOE_INTER + 3u) / 4u, sg = rows == 1u ? 1u : 0u;
	const bool ok1 = sg != 0u
		? MS_K(moe_bf16_skinny_w1w3_single, w1b, routes, 1u, stream, w1, w3, s->moe_in_bf16,
			s->ones_f32, s->group_row_offset, s->packed_expert, s->expert_act_bf16,
			MS_MOE_HIDDEN, MS_MOE_INTER, MS_LOCAL_EXPERTS)
		: MS_K(moe_bf16_skinny_w1w3_batched, w1b, MS_LOCAL_EXPERTS, 1u, stream, w1, w3, s->moe_in_bf16,
			s->ones_f32, s->group_row_offset, s->route_source_token, s->expert_act_bf16,
			MS_MOE_HIDDEN, MS_MOE_INTER, MS_LOCAL_EXPERTS);
	if ( !ok1 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return MsBf16Down(s, w2, sg, sg != 0u ? routes : MS_LOCAL_EXPERTS, stream);
}

static inline SparkStatus MsMoeRoute(
	MuseSparkState *s, const MuseSparkLayer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, routes = rows * MS_TOP_K;
	if ( !MS_K(ms_router_gemv_f32, rows, MS_EXPERTS / 8u, 1u, stream, s->router_in_f32, L->router_w,
			s->router_logits_f32, rows, MS_HIDDEN, MS_EXPERTS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rows <= 8u )
	{
		if ( !MS_K(g4_moe_sigmoid_route_small_256, 1u, 1u, 1u, stream, s->router_logits_f32, L->router_bias, rows,
				MS_EXPERTS, MS_TOP_K, s->expert_first, MS_LOCAL_EXPERTS,
				1.0f, 0u, step->route_fault, s->route_expert, s->route_wt, s->packed_expert, s->group_row_offset,
				s->route_packed_row, s->route_source_token, s->packed_weight, 16u, MS_MOE_INTER / 64u,
				s->tile_prefix_up, MS_MOE_HIDDEN / 64u, s->tile_prefix_down) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( !MS_K(g4_moe_sigmoid_topk_local_256, (rows + 7u) / 8u, 1u, 1u, stream, s->router_logits_f32, L->router_bias,
			rows, MS_EXPERTS, MS_TOP_K, s->expert_first, MS_LOCAL_EXPERTS,
			1.0f, 0u, step->route_fault, s->route_expert, s->route_wt) ||
	     !MS_K(moe_route_build_packed_256, 1u, 1u, 1u, stream, s->route_expert, s->route_wt, routes, MS_TOP_K,
			MS_LOCAL_EXPERTS + 1u, s->group_row_offset,
			s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight, 16u,
			MS_MOE_INTER / 64u, s->tile_prefix_up, MS_MOE_HIDDEN / 64u, s->tile_prefix_down) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsMoeFinish(
	MuseSparkState *s, uint32_t layer_idx, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const MuseSparkLayer *L = &s->layers[layer_idx];
	const CudaStageState *b = MsBaseC(s);
	const uint32_t rows = step->rows, tp = b->tp_degree, post_cols = MS_HIDDEN / tp;
	SparkStatus st = SPARK_STATUS_OK;
	if ( !MS_K(ms_post_expert_norm_acc_256, rows, 1u, 1u, stream, s->expert_out_bf16, L->post_expert_norm,
			s->route_expert, s->route_packed_row, s->route_wt, s->moe_acc_bf16,
			rows, MS_TOP_K, MS_LOCAL_EXPERTS, MS_MOE_HIDDEN, MS_POST_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( tp > 1u )
	{
		st = CudaStageRound(b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
			rows, MS_MOE_HIDDEN, s->moe_acc_bf16, s->moe_acc_bf16);
	}
	if ( st == SPARK_STATUS_OK )
		st = MS_LIN(L->post_expert_proj, s->moe_acc_bf16, s->post_exp_local_bf16, MS_MOE_HIDDEN, post_cols, step, stream);
	uint16_t *post_src = s->post_exp_local_bf16;
	if ( st == SPARK_STATUS_OK && tp > 1u )
	{
		st = CudaStageRound(b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			rows, post_cols, s->post_exp_local_bf16, s->post_exp_gathered_bf16);
		post_src = s->post_exp_gathered_bf16;
	}
	if ( st != SPARK_STATUS_OK )
		return st;
	uint16_t *tap_dst = 0;
	if ( s->tap_slab != 0 && s->tap_output[layer_idx] >= 0 )
	{
		tap_dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride +
			(uint64_t)s->tap_output[layer_idx] * MS_HIDDEN;
	}
	const bool is_last = (layer_idx + 1u == MS_LAYERS);
	const float *next_w = is_last ? s->head_norm : s->layers[layer_idx + 1u].input_norm;
	uint16_t *next_dst = is_last ? step->hidden_bf16 : s->normed_bf16;
	if ( !MS_K(ms_post_ffn_gather_res_next_norm_256, rows, 1u, 1u, stream, post_src, L->post_ffn_norm, L->ffn_res_ab,
			s->stream_f32, next_w, next_dst, tap_dst,
			rows, tp, post_cols, MS_POST_EPS, MS_RMS_EPS, is_last ? 0.0f : 1.0f, s->tap_stride) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsRunMoe(
	MuseSparkState *s, uint32_t layer_idx, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const MuseSparkLayer *L = &s->layers[layer_idx];
	const CudaStageState *b = MsBaseC(s);
	const uint32_t rows = step->rows, tp = b->tp_degree, pre_cols = MS_MOE_HIDDEN / tp;
	SparkStatus st = MsMoeRoute(s, L, step, stream);
	if ( st == SPARK_STATUS_OK )
		st = MS_LIN(L->pre_expert_proj, s->normed_bf16, s->pre_exp_local_bf16, MS_HIDDEN, pre_cols, step, stream);
	uint16_t *pre_src = s->pre_exp_local_bf16;
	if ( st == SPARK_STATUS_OK && tp > 1u )
	{
		st = CudaStageRound(b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			rows, pre_cols, s->pre_exp_local_bf16, s->pre_exp_gathered_bf16);
		pre_src = s->pre_exp_gathered_bf16;
	}
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !MS_K(ms_gather_pre_expert_norm_256, rows, 1u, 1u, stream, pre_src, L->pre_expert_norm, s->moe_in_bf16, rows,
			tp, pre_cols, MS_RMS_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = L->is_bf16_experts != 0u ? MsRunBf16(s, L, step, stream) : MsRunNvfp(s, L, step, stream);
	return st == SPARK_STATUS_OK ? MsMoeFinish(s, layer_idx, step, stream) : st;
}

static inline SparkStatus MsUploadTables(MuseSparkState *s, SparkGpuStream stream)
{
	if ( s->tables_uploaded != 0u )
		return SPARK_STATUS_OK;
	if ( SparkGpuMemcpyAsync(s->inv_freq, s->inv_freq_host, sizeof(s->inv_freq_host),
			SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	const SparkStatus st = SgsUploadOnesAsync(s->ones_f32, (uint64_t)MsBaseC(s)->max_rows * MS_TOP_K, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	s->tables_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_raw, void *stream_ptr)
{
	MuseSparkState *s = (MuseSparkState *)model;
	MuseSparkFrame *f = (MuseSparkFrame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !f || !SgsValidStep(MsBaseC(s), step, false, true) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = MsUploadTables(s, stream);
	if ( st == SPARK_STATUS_OK )
		st = CudaStageCheckTreeBeginC(step, false, 0);
	if ( st != SPARK_STATUS_OK )
		return st;
	f->step = step;
	if ( !MS_K(ms_embed_norm_pre_norm_256, step->rows, 1u, 1u, stream, step->hidden_bf16, s->layers[0].input_norm,
			s->stream_f32, s->normed_bf16,
			step->rows, MS_HIDDEN, MS_RMS_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsStepLayer(void *model, void *frame_raw, uint32_t index, void *stream_ptr)
{
	MuseSparkState *s = (MuseSparkState *)model;
	MuseSparkFrame *f = (MuseSparkFrame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !f || !f->step || index >= MS_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = MsRunAttention(s, &s->layers[index], f->step, stream);
	if ( st == SPARK_STATUS_OK )
		st = MsRunMoe(s, index, f->step, stream);
	if ( st == SPARK_STATUS_OK )
		CudaStageLayerDone(MsBaseC(s), index);
	return st;
}

static inline SparkStatus MsStepEnd(void *model, void *frame_raw, SparkStatus status, void *stream_ptr)
{
	(void)model;
	(void)frame_raw;
	(void)stream_ptr;
	return status == SPARK_STATUS_OK ? CudaStageLaunched() : status;
}

CUDA_STAGE_DEFINE_STEP(MsStep, MsStepBegin, MsStepLayer, MsStepEnd, MuseSparkFrame, MS_LAYERS)

static inline SparkStatus MsKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	MuseSparkState *s = (MuseSparkState *)model;
	const uint32_t elems = MS_LOCAL_KV_WIDTH * 2u;
	return CudaStageKeepMoveTwoViewsC(MS_PAGE_SLOTS, MS_KV_SLOT_BYTES, s->sliding_views, MS_SLIDING_LAYERS, elems,
		MS_KV_SLOT_BYTES, s->full_views, MS_FULL_LAYERS, elems, MsBaseC(s), step, kept, stream_void, false);
}

static inline SparkStatus MsTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	MuseSparkState *s = (MuseSparkState *)model;
	if ( !s )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return CudaStageTapPlanApplyC(MS_TAG, "a layer output is its residual stream after the MoE add",
		plan, s->tap_output, MS_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t MsAccepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus MsConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	MuseSparkState *s = (MuseSparkState *)model;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", MS_HIDDEN },
		{ "layers", MS_LAYERS }, { "vocab", MS_VOCAB }, { "heads", MS_HEADS },
		{ "kv_heads", MS_KV_HEADS }, { "head_dim", MS_HEAD_DIM }, { "sliding_window", MS_SLIDING_WINDOW },
		{ "moe_hidden", MS_MOE_HIDDEN }, { "moe_inter", MS_MOE_INTER },
		{ "experts", MS_EXPERTS }, { "top_k", MS_TOP_K }
	};
	return CUDA_STAGE_PACK_EXPECT(MS_TAG, &s->pack_state.pack, checks);
}

static inline SparkStatus MsHeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	MuseSparkState *s = (MuseSparkState *)model;
	const SgsHeadCfg cfg = { false, MS_LOGIT_SOFTCAP, MS_LOGIT_SCALE, MS_TP, MS_VOCAB, MS_HIDDEN, 0u };
	return SgsPrenormedHead(MS_TAG, (CudaStagePackStateC *)&s->pack_state, &cfg, geometry);
}

static inline uint64_t MsPlanFn(void *model, uint8_t *base, uint32_t lane)
{
	MuseSparkState *s = (MuseSparkState *)model;
	const uint64_t rows = MsBaseC(s)->max_rows, H = MS_HIDDEN, M = MS_MOE_HIDDEN, I = MS_MOE_INTER;
	const uint64_t b2 = sizeof(uint16_t), b4 = sizeof(float), rtk = rows * MS_TOP_K;
	const uint64_t ru = rtk * sizeof(uint32_t), e1 = (MS_LOCAL_EXPERTS + 1u) * sizeof(uint32_t);
	const CudaStageSlice plan[] = {
		SGS_S(s->inv_freq, lane == 0u ? (MS_HEAD_DIM / 2u) * b4 : 0u),
		SGS_S(s->ones_f32, lane == 0u ? rtk * b4 : 0u),
		SGS_S(s->stream_f32, rows * H * b4), SGS_S(s->router_in_f32, rows * H * b4),
		SGS_S(s->router_logits_f32, rows * MS_EXPERTS * b4), SGS_S(s->normed_bf16, rows * H * b2),
		SGS_S(s->qkvg_bf16, rows * MS_LOCAL_QKVG_WIDTH * b2), SGS_S(s->q_bf16, rows * MS_LOCAL_Q_WIDTH * b2),
		SGS_S(s->attn_out_bf16, rows * MS_LOCAL_Q_WIDTH * b2), SGS_S(s->proj_bf16, rows * H * b2),
		SGS_S(s->pre_exp_local_bf16, rows * MS_LOCAL_PRE_EXP * b2),
		SGS_S(s->pre_exp_gathered_bf16, rows * M * b2), SGS_S(s->moe_in_bf16, rows * M * b2),
		SGS_S(s->expert_act_bf16, rtk * I * b2), SGS_S(s->expert_out_bf16, rtk * M * b2),
		SGS_S(s->moe_acc_bf16, rows * M * b2), SGS_S(s->post_exp_local_bf16, rows * MS_LOCAL_POST_EXP * b2),
		SGS_S(s->post_exp_gathered_bf16, rows * H * b2), SGS_S(s->route_expert, ru),
		SGS_S(s->route_wt, rtk * b4), SGS_S(s->packed_weight, rtk * b4), SGS_S(s->group_row_offset, e1),
		SGS_S(s->route_packed_row, ru), SGS_S(s->route_source_token, ru), SGS_S(s->packed_expert, ru),
		SGS_S(s->tile_prefix_up, e1), SGS_S(s->tile_prefix_down, e1),
		SGS_S(s->attn_split_buf, (uint64_t)MS_SPLITK_MAX_ROWS * MS_LOCAL_HEADS * MS_SPLITK_MAX * 66u * b4)
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus MsGlobalTensorsFn(void *model, CudaStageTensors *t)
{
	MuseSparkState *s = (MuseSparkState *)model;
	CudaStageTensorsAdd(t, "head_norm", "f32", (uint64_t)MS_HIDDEN * sizeof(float), (const void **)&s->head_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline void MsMoeTensors(CudaStageTensors *t, MuseSparkLayer *L, bool bf16_exp)
{
	if ( bf16_exp )
	{
		const uint64_t eb = (uint64_t)MS_LOCAL_EXPERTS * MS_MOE_INTER * MS_MOE_HIDDEN * sizeof(uint16_t);
		const SgsTensorSpec bf[] = {
			SGS_T("mlp.w1", "bf16", eb, L->moe_w1),
			SGS_T("mlp.w3", "bf16", eb, L->moe_w3),
			SGS_T("mlp.w2", "bf16", eb, L->moe_w2)
		};
		SGS_ADD_TENSORS(t, bf);
		return;
	}
	const uint64_t dims[3] = { MS_LOCAL_EXPERTS, MS_MOE_HIDDEN, MS_MOE_INTER };
	static const char * const nm[6] = { "mlp.w1", "mlp.w1_scale", "mlp.w3", "mlp.w3_scale", "mlp.w2", "mlp.w2_scale" };
	const uint8_t ** const ptrs[6] = {
		&L->moe_w1, &L->moe_w1_scale, &L->moe_w3, &L->moe_w3_scale, &L->moe_w2, &L->moe_w2_scale
	};
	SgsAddNvfp(t, "u8", dims, nm, ptrs);
}

static inline SparkStatus MsLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	MuseSparkState *s = (MuseSparkState *)model;
	MuseSparkLayer *L = &s->layers[index];
	const uint64_t H = MS_HIDDEN, M = MS_MOE_HIDDEN, b2 = sizeof(uint16_t), b4 = sizeof(float);
	const bool bf16_exp = MsBf16Layer(index);
	L->is_bf16_experts = bf16_exp ? 1u : 0u;
	const SgsTensorSpec base[] = {
		SGS_T("input_layernorm", "f32", H * b4, L->input_norm),
		SGS_T("pre_ffn_norm", "f32", H * b4, L->pre_ffn_norm),
		SGS_T("pre_expert_norm", "f32", M * b4, L->pre_expert_norm),
		SGS_T("post_expert_norm", "f32", M * b4, L->post_expert_norm),
		SGS_T("post_ffn_norm", "f32", H * b4, L->post_ffn_norm),
		SGS_T("attn_res_ab", "f32", 2u * H * b4, L->attn_res_ab),
		SGS_T("ffn_res_ab", "f32", 2u * H * b4, L->ffn_res_ab),
		SGS_T("self_attn.qkv_gate_proj", "bf16", (uint64_t)MS_LOCAL_QKVG_WIDTH * H * b2, L->qkv_gate_proj),
		SGS_T("self_attn.o_proj", "bf16", H * (uint64_t)MS_LOCAL_Q_WIDTH * b2, L->o_proj),
		SGS_T("mlp.router_w", "f32", (uint64_t)MS_EXPERTS * H * b4, L->router_w),
		SGS_T("mlp.router_bias", "f32", (uint64_t)MS_EXPERTS * b4, L->router_bias),
		SGS_T("mlp.pre_expert_proj", "bf16", (uint64_t)MS_LOCAL_PRE_EXP * H * b2, L->pre_expert_proj),
		SGS_T("mlp.post_expert_proj", "bf16", (uint64_t)MS_LOCAL_POST_EXP * M * b2, L->post_expert_proj)
	};
	SGS_ADD_TENSORS(t, base);
	MsMoeTensors(t, L, bf16_exp);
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
		s->layers[i].is_full = MsFullAttn(i) ? 1u : 0u;
		s->layers[i].kv_index = s->layers[i].is_full != 0u ? full++ : sliding++;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MsUploadFn(void *model)
{
	MuseSparkState *s = (MuseSparkState *)model;
	SgsFillInvFreq(s->inv_freq_host, MS_HEAD_DIM / 2u, MS_HEAD_DIM, MS_ROPE_THETA, 0.0);
	if ( SparkGpuMemcpy(s->inv_freq, s->inv_freq_host, sizeof(s->inv_freq_host),
			SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	const uint64_t rtk = (uint64_t)MsBaseC(s)->max_rows * MS_TOP_K;
	float chunk[64];
	SgsFillOnes64(chunk);
	for ( uint64_t off = 0u; off < rtk; off += 64u )
	{
		const uint64_t n = (rtk - off) > 64u ? 64u : (rtk - off);
		if ( SparkGpuMemcpy(s->ones_f32 + off, chunk, (size_t)(n * sizeof(float)),
				SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	s->tables_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline void MsLaneSharedCopy(void *to, const void *from)
{
	MuseSparkState *dst = (MuseSparkState *)to;
	const MuseSparkState *src = (const MuseSparkState *)from;
	dst->inv_freq = src->inv_freq;
	dst->ones_f32 = src->ones_f32;
	memcpy(dst->inv_freq_host, src->inv_freq_host, sizeof(dst->inv_freq_host));
	dst->tables_uploaded = src->tables_uploaded;
	dst->pack_state.base.kv_error = src->pack_state.base.kv_error;
	dst->tap_slab = src->tap_slab;
	dst->tap_stride = src->tap_stride;
	memcpy(dst->tap_output, src->tap_output, sizeof(dst->tap_output));
}

static inline uint32_t MsReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const MuseSparkState *s = (const MuseSparkState *)model;
	return CudaStageStandardReport(MsBaseC(s), fields, MS_MOE_INTER, s->expert_first);
}

static const CudaStageKvViewDesc kMsKv[] = {
	{ 0u, MS_SLIDING_LAYERS, 0u, MS_PAGE_SLOTS, MS_KV_PAGE_BYTES, MS_KV_SLOT_BYTES, 0u,
		offsetof(MuseSparkState, sliding_views), 0 },
	{ 1u, MS_FULL_LAYERS, 0u, MS_PAGE_SLOTS, MS_KV_PAGE_BYTES, MS_KV_SLOT_BYTES, 0u,
		offsetof(MuseSparkState, full_views), 0 }
};

static const SparkGpuStageSpec kMsSpec = {
	.tag = MS_TAG, .report_tag = MS_REPORT_TAG, .tp_degree = MS_TP, .hidden = MS_HIDDEN, .vocab = MS_VOCAB,
	.layers = MS_LAYERS, .epsilon = MS_RMS_EPS, .pack_alignment = SPARK_NAMED_PACK_ALIGNMENT,
	.has_lanes = 1u, .has_pack = 1u, .state_bytes = (uint32_t)sizeof(MuseSparkState),
	.lane_refusal = SPARK_STATUS_UNSUPPORTED, .kv = kMsKv, .kv_count = (uint32_t)CUDA_STAGE_ARRAY_LEN(kMsKv),
	.accepts = MsAccepts, .config = MsConfigFn, .plan = MsPlanFn, .head = MsHeadFn,
	.global_tensors = MsGlobalTensorsFn, .layer_tensors = MsLayerTensorsFn,
	.arrange = MsArrangeFn, .upload = MsUploadFn,
	.report_fields = MsReportFieldsFn, .lane_shared_copy = MsLaneSharedCopy
};

static inline SparkStatus MsOpen(
	const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kMsSpec, request, model, geometry);
}
