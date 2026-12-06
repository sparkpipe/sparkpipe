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
#include "sparkpipe/spark_raon1_stage_model.h"
#include "skl2_raon1_embedded.h"

#define R1_TP SPARK_RAON1_STAGE_TP_DEGREE
#define R1_MAX_LAYERS 32u
#define R1_MAX_MLA_LAYERS 16u
#define R1_PAGE_SLOTS SPARK_RAON1_STAGE_PAGE_SLOTS
#define R1_KV_SLOT SPARK_RAON1_STAGE_KV_SLOT
#define R1_KV_SLOT_BYTES SPARK_RAON1_STAGE_KV_SLOT_BYTES
#define R1_KV_PAGE_BYTES SPARK_RAON1_STAGE_KV_PAGE_BYTES
#define R1_VERIFY_ROWS 256u
#define R1_SNAP_COUNT 8u
#define R1_MLA_MAX_SPLITS 16u
#define R1_MLA_SPLIT_ROWS 32u
#define R1_MLA_PART_STRIDE 514u
#define R1_SITU_BETA 4.0f
#define R1_SITU_LIN_BETA 25.0f
#define R1_TAG "sparkpipe_raon1"
#define R1_NAME "raon1"
#define R1_REPORT_TAG "RAON1-STATE"

typedef struct Raon1Config {
	uint32_t hidden, layers, vocab, local_vocab;
	uint32_t rda_layers, mla_layers, rda_heads, local_rda_heads, mla_heads, local_mla_heads;
	uint32_t q_lora, kv_lora, dense_inter, local_dense_inter;
	uint32_t moe_inter, shared_inter, local_shared_inter, experts, local_experts, top_k;
	uint32_t ple_dim, first_moe_layer, is_tied, use_situ, tap_streams;
	uint32_t rda_mask, steer_mask;
	float rms_eps, mla_eps, mhc_eps, route_scale, effort_alpha, qk_scale;
} Raon1Config;

typedef struct Raon1Layer {
	uint32_t is_rda, rec_index, kv_index, is_moe, has_steer;
	const uint16_t *in_norm, *post_norm;
	const uint16_t *attn_mhc_phi, *mlp_mhc_phi;
	const float *attn_mhc_param, *mlp_mhc_param;
	const uint16_t *rda_qkv, *rda_conv, *rda_fa, *rda_fb, *rda_bw, *rda_g, *rda_onorm, *rda_o;
	const float *rda_alog, *rda_dt;
	const uint16_t *mla_qa, *mla_qn, *mla_qb, *mla_kva, *mla_kvn, *mla_kvb_kt, *mla_kvb_v, *mla_g, *mla_o;
	const uint16_t *mlp_gate, *mlp_up, *mlp_down;
	const uint16_t *sh_gate, *sh_up, *sh_down;
	const float *router, *router_bias, *steer;
	const uint8_t *moe_w1, *moe_s1, *moe_w3, *moe_s3, *moe_w2, *moe_s2;
	const uint16_t *ple_gate, *ple_proj, *ple_norm;
} Raon1Layer;

typedef struct Raon1State {
	CudaStagePackState pack_state;
	Raon1Config cfg;
	uint32_t expert_first, tap_enabled;
	uint64_t tap_stride;
	uint16_t *tap_slab;
	int16_t tap_output[R1_MAX_LAYERS];
	const uint16_t *final_norm, *ple_table, *ple_emb_proj, *ple_proj_norm;
	Raon1Layer layers[R1_MAX_LAYERS];
	LmKvShardView kv_views[R1_MAX_MLA_LAYERS];
	uint16_t *streams, *mhc_z, *x_norm, *branch_out;
	float *mhc_post, *mhc_res;
	uint16_t *conv_state, *conv_snaps, *replay_qkv, *replay_decay, *replay_bw;
	float *rda_state, *rda_snaps;
	uint16_t *qkv_raw, *qkv_conv, *f_lat, *decay_raw, *bw_raw, *rda_g, *rda_out;
	uint16_t *q_lat, *q_raw, *kv_full, *q_abs, *o_lat, *mla_g, *mla_ctx;
	float *mla_partials;
	uint16_t *mlp_gate, *mlp_up, *mlp_act, *shared_out, *moe_inter, *moe_packed_out;
	float *router_logits, *route_wt;
	uint32_t *route_idx, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	uint16_t *ple_proj, *ple_tbl, *ple_all, *ple_h, *ple_g, *ple_gated, *ple_p;
} Raon1State;

typedef struct Raon1Frame { const SparkStageRunnerStep *step; } Raon1Frame;

static inline const CudaStageState *Raon1BaseC(const Raon1State *s) { return &s->pack_state.base; }

static inline float Raon1BitsToF32(uint32_t bits)
{
	float v = 0.0f;
	memcpy(&v, &bits, sizeof(v));
	return v;
}

static inline uint32_t Raon1CfgU32(const SparkNamedPack *p, const char *k, uint32_t d)
{
	uint32_t v = d;
	(void)SparkNamedPackConfigU32(p, k, &v);
	return v;
}

static inline float Raon1CfgF32(const SparkNamedPack *p, const char *k, float d)
{
	uint32_t bits = 0u;
	return SparkNamedPackConfigU32(p, k, &bits) == SPARK_STATUS_OK ? Raon1BitsToF32(bits) : d;
}

static inline SparkStatus Raon1AllReduce(const CudaStageState *b, uint16_t *buf, uint32_t rows, SparkGpuStream stream)
{
	return R1_TP > 1u ? CudaStageAllReduceSum(b, stream, buf, rows) : SPARK_STATUS_OK;
}

static inline SparkStatus Raon1Linear(const uint16_t *w, const uint16_t *src, uint16_t *dst,
	uint32_t rows, uint32_t K, uint32_t N, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, 0,
		rows, K, N, CudaStagePrefillWave(step), exact, step->multiprocessors, stream) == LM_LAUNCH_OK
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus Raon1BindKey(const SparkNamedPack *p, SparkWeightdLazyPack *lp, const char *fmt, uint32_t l,
	const char *kind, uint64_t bytes, const void **dst)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(key, sizeof(key), fmt, l);
	return SparkNamedPackBindSized(p, lp, R1_TAG, key, kind, bytes, dst);
}

static inline SparkStatus Raon1RunRda(Raon1State *s, const Raon1Layer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	const uint32_t rows = step->rows, lh = c->local_rda_heads, proj = lh * 128u, ch = 3u * proj;
	if ( Raon1Linear(L->rda_qkv, s->x_norm, s->qkv_raw, rows, c->hidden, ch, step, stream) != SPARK_STATUS_OK ||
		Raon1Linear(L->rda_fa, s->x_norm, s->f_lat, rows, c->hidden, 128u, step, stream) != SPARK_STATUS_OK ||
		Raon1Linear(L->rda_fb, s->f_lat, s->decay_raw, rows, 128u, proj, step, stream) != SPARK_STATUS_OK ||
		Raon1Linear(L->rda_bw, s->x_norm, s->bw_raw, rows, c->hidden, 2u * lh, step, stream) != SPARK_STATUS_OK ||
		Raon1Linear(L->rda_g, s->x_norm, s->rda_g, rows, c->hidden, proj, step, stream) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( step->commit == 0u )
	{
		if ( rows > R1_VERIFY_ROWS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const uint64_t ri = L->rec_index;
		if ( SparkGpuMemcpyAsync(s->replay_qkv + ri * R1_VERIFY_ROWS * ch, s->qkv_raw, (size_t)rows * ch * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->replay_decay + ri * R1_VERIFY_ROWS * proj, s->decay_raw, (size_t)rows * proj * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->replay_bw + ri * R1_VERIFY_ROWS * (2u * lh), s->bw_raw, (size_t)rows * (2u * lh) * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint64_t c_str = (uint64_t)b->slots * ch * 4u;
	const uint64_t s_str = (uint64_t)b->slots * lh * 128u * 128u;
	const uint32_t *sl = step->tree != 0u ? step->state_loads : 0;
	const uint32_t *ss = step->tree != 0u ? step->state_saves : 0;
	if ( Raon1Skl2_raon1_rda_conv1d_256((ch + 255u) / 256u, step->sequences, 1u, 0u, 1u, stream,
			s->qkv_raw, L->rda_conv, s->conv_state + (uint64_t)L->rec_index * c_str, s->qkv_conv,
			step->recurrent_index, step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, (const uint32_t *)0,
			sl, ss, s->conv_snaps, step->sequences, ch, step->commit) != SPARK_GPU_SUCCESS ||
		Raon1Skl2_raon1_rda_recur_256(lh, step->sequences, 1u, 0u, 1u, stream,
			s->rda_state + (uint64_t)L->rec_index * s_str, s->qkv_conv, s->decay_raw, s->bw_raw, L->rda_alog, L->rda_dt, s->rda_out,
			step->recurrent_index, step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, (const uint32_t *)0,
			sl, ss, s->rda_snaps, step->sequences, lh, step->commit) != SPARK_GPU_SUCCESS ||
		Raon1Skl2_raon1_rda_out_norm_gate_128(rows, lh, 1u, 0u, 1u, stream,
			s->rda_out, s->rda_g, L->rda_onorm, rows, lh, c->rms_eps) != SPARK_GPU_SUCCESS ||
		Raon1Linear(L->rda_o, s->rda_out, s->branch_out, rows, proj, c->hidden, step, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Raon1AllReduce(b, s->branch_out, rows, stream);
}

static inline SparkStatus Raon1RunMla(Raon1State *s, const Raon1Layer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	const uint32_t rows = step->rows, lh = c->local_mla_heads;
	const LmKvShardView *view = &s->kv_views[L->kv_index];
	if ( b->kv_attached == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( Raon1Linear(L->mla_qa, s->x_norm, s->q_lat, rows, c->hidden, c->q_lora, step, stream) != SPARK_STATUS_OK ||
		Raon1Linear(L->mla_kva, s->x_norm, s->kv_full, rows, c->hidden, R1_KV_SLOT, step, stream) != SPARK_STATUS_OK ||
		Raon1Linear(L->mla_g, s->x_norm, s->mla_g, rows, c->hidden, lh * 128u, step, stream) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	CudaStageRowState(b, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Raon1Skl2_raon1_mla_lat_norm_kv_store_256(rows, 2u, 1u, 0u, 1u, stream,
			s->q_lat, L->mla_qn, s->kv_full, L->mla_kvn, step->sequence_of_row,
			step->tree != 0u ? step->slots : step->positions, view, rows, c->q_lora, c->mla_eps) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(b, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( Raon1Linear(L->mla_qb, s->q_lat, s->q_raw, rows, c->q_lora, lh * 192u, step, stream) != SPARK_STATUS_OK ||
		Raon1Skl2_raon1_mla_q_absorb_256(rows, lh, 1u, 0u, 1u, stream, s->q_raw, L->mla_kvb_kt, s->q_abs, rows, lh) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t *fk = step->tree != 0u ? step->fork_positions : 0;
	const uint32_t *so = step->tree != 0u ? step->slot_offsets : 0;
	uint32_t splits = (rows <= R1_MLA_SPLIT_ROWS && step->context > 64u) ? ((step->context + 255u) / 256u) : 1u;
	if ( splits > R1_MLA_MAX_SPLITS ) splits = R1_MLA_MAX_SPLITS;
	if ( splits > 1u )
	{
		if ( Raon1Skl2_raon1_mla_splitk_256(rows, lh, splits, 0u, 1u, stream,
				view, s->q_abs, step->sequence_of_row, step->context_length, step->positions, fk, so,
				s->mla_partials, rows, lh, splits, c->qk_scale) != SPARK_GPU_SUCCESS ||
			Raon1Skl2_raon1_mla_reduce_256(rows, lh, 1u, 0u, 1u, stream, s->mla_partials, s->o_lat, rows, lh, splits) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( Raon1Skl2_raon1_mla_prefill_256(rows, lh, 1u, 0u, 1u, stream,
			view, s->q_abs, step->sequence_of_row, step->context_length, step->positions, fk, so,
			s->o_lat, rows, lh, c->qk_scale) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Raon1Skl2_raon1_mla_v_proj_gate_256(rows, lh, 1u, 0u, 1u, stream, s->o_lat, L->mla_kvb_v, s->mla_g, s->mla_ctx, rows, lh) != SPARK_GPU_SUCCESS ||
		Raon1Linear(L->mla_o, s->mla_ctx, s->branch_out, rows, lh * 128u, c->hidden, step, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Raon1AllReduce(b, s->branch_out, rows, stream);
}

static inline SparkStatus Raon1RunDenseMlp(Raon1State *s, const uint16_t *wg, const uint16_t *wu, const uint16_t *wd,
	uint16_t *dst, uint32_t inter, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = step->rows, elems = rows * inter, gx = ((elems >> 2u) + 255u) / 256u;
	if ( Raon1Linear(wg, s->x_norm, s->mlp_gate, rows, c->hidden, inter, step, stream) != SPARK_STATUS_OK ||
		Raon1Linear(wu, s->x_norm, s->mlp_up, rows, c->hidden, inter, step, stream) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	const SparkGpuError ae = c->use_situ != 0u
		? Raon1Skl2_raon1_situ_glu_bf16_256(gx, 1u, 1u, 0u, 1u, stream, s->mlp_gate, s->mlp_up, s->mlp_act, elems, R1_SITU_BETA, R1_SITU_LIN_BETA)
		: Raon1Skl2_raon1_silu_glu_bf16_256(gx, 1u, 1u, 0u, 1u, stream, s->mlp_gate, s->mlp_up, s->mlp_act, elems, 0.0f, 0.0f);
	if ( ae != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Raon1Linear(wd, s->mlp_act, dst, rows, inter, c->hidden, step, stream);
}

static inline SparkStatus Raon1RunMoeLarge(Raon1State *s, const Raon1Layer *L, uint32_t rows, uint32_t layer, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t packed = rows * c->top_k, le = c->local_experts;
	const uint32_t gx_up = le * ((c->moe_inter + 63u) / 64u), gx_dn = le * ((c->hidden + 127u) / 128u);
	const int32_t rst = LmRouteBuildC(le, s->route_idx, rows, packed, c->top_k,
		s->group_row_offset, s->route_packed_row, s->route_source_token,
		c->moe_inter, c->hidden, 64u, 128u, s->tile_prefix_up, s->tile_prefix_down, stream);
	const SparkStatus st = CudaStageCheckLaunch(R1_TAG, rst, "route_build", layer, false);
	if ( st != SPARK_STATUS_OK ) return st;
	const uint32_t tm = LmLaunchGroupedTileM(rows, c->top_k, le);
	SparkGpuError e1, e2;
	if ( tm <= 16u )
	{
		e1 = Raon1Skl2_raon1_moe_mxfp8_mma_w1w3_m16(gx_up, 1u, 1u, 0u, 1u, stream, L->moe_w1, L->moe_s1, L->moe_w3, L->moe_s3, s->x_norm, s->moe_inter, s->group_row_offset, s->route_source_token, le, c->hidden, c->moe_inter, R1_SITU_BETA, R1_SITU_LIN_BETA);
		e2 = Raon1Skl2_raon1_moe_mxfp8_mma_w2_m16(gx_dn, 1u, 1u, 0u, 1u, stream, L->moe_w2, L->moe_s2, L->moe_w2, L->moe_s2, s->moe_inter, s->moe_packed_out, s->group_row_offset, s->route_source_token, le, c->moe_inter, c->hidden, R1_SITU_BETA, R1_SITU_LIN_BETA);
	}
	else if ( tm <= 32u )
	{
		e1 = Raon1Skl2_raon1_moe_mxfp8_mma_w1w3_m32(gx_up, 1u, 1u, 0u, 1u, stream, L->moe_w1, L->moe_s1, L->moe_w3, L->moe_s3, s->x_norm, s->moe_inter, s->group_row_offset, s->route_source_token, le, c->hidden, c->moe_inter, R1_SITU_BETA, R1_SITU_LIN_BETA);
		e2 = Raon1Skl2_raon1_moe_mxfp8_mma_w2_m32(gx_dn, 1u, 1u, 0u, 1u, stream, L->moe_w2, L->moe_s2, L->moe_w2, L->moe_s2, s->moe_inter, s->moe_packed_out, s->group_row_offset, s->route_source_token, le, c->moe_inter, c->hidden, R1_SITU_BETA, R1_SITU_LIN_BETA);
	}
	else
	{
		e1 = Raon1Skl2_raon1_moe_mxfp8_mma_w1w3_m64(gx_up, 1u, 1u, 0u, 1u, stream, L->moe_w1, L->moe_s1, L->moe_w3, L->moe_s3, s->x_norm, s->moe_inter, s->group_row_offset, s->route_source_token, le, c->hidden, c->moe_inter, R1_SITU_BETA, R1_SITU_LIN_BETA);
		e2 = Raon1Skl2_raon1_moe_mxfp8_mma_w2_m64(gx_dn, 1u, 1u, 0u, 1u, stream, L->moe_w2, L->moe_s2, L->moe_w2, L->moe_s2, s->moe_inter, s->moe_packed_out, s->group_row_offset, s->route_source_token, le, c->moe_inter, c->hidden, R1_SITU_BETA, R1_SITU_LIN_BETA);
	}
	if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS ||
		LmMoeLocalWeightedFinalizeLaunch(s->moe_packed_out, s->route_packed_row, s->route_idx, s->route_wt, s->shared_out, s->branch_out, rows, c->top_k, le, c->hidden, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1RunMoe(Raon1State *s, const Raon1Layer *L, uint32_t layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = step->rows;
	if ( Raon1Skl2_raon1_router_f32_256((c->experts + 7u) / 8u, rows, 1u, 0u, 1u, stream, L->router, s->x_norm, s->router_logits, rows, c->hidden, c->experts) != SPARK_GPU_SUCCESS ||
		Raon1Skl2_raon1_moe_route_e128_32(rows, 1u, 1u, 0u, 1u, stream, s->router_logits, L->router_bias, s->route_idx, s->route_wt, rows, c->experts, s->expert_first, c->local_experts, c->top_k, c->route_scale) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus sh_st = Raon1RunDenseMlp(s, L->sh_gate, L->sh_up, L->sh_down, s->shared_out, c->local_shared_inter, step, stream);
	if ( sh_st != SPARK_STATUS_OK ) return sh_st;
	if ( rows <= 8u )
	{
		if ( Raon1Skl2_raon1_moe_mxfp8_w1w3_256(rows * c->top_k, (c->moe_inter + 31u) / 32u, 1u, 0u, 1u, stream,
				L->moe_w1, L->moe_s1, L->moe_w3, L->moe_s3, s->x_norm, s->route_idx, s->moe_inter,
				rows, c->local_experts, c->top_k, c->hidden, c->moe_inter, R1_SITU_BETA, R1_SITU_LIN_BETA) != SPARK_GPU_SUCCESS ||
			Raon1Skl2_raon1_moe_mxfp8_w2_acc_256(rows, (c->hidden + 15u) / 16u, 1u, 0u, 1u, stream,
				L->moe_w2, L->moe_s2, s->moe_inter, s->route_idx, s->route_wt, s->shared_out, s->branch_out,
				rows, c->local_experts, c->top_k, c->hidden, c->moe_inter) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	return Raon1RunMoeLarge(s, L, rows, layer, stream);
}

static inline SparkStatus Raon1StepBegin(void *model, const SparkStageRunnerStep *step, void *frame_ptr, void *stream_ptr)
{
	Raon1State *s = (Raon1State *)model;
	Raon1Frame *f = (Raon1Frame *)frame_ptr;
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !step || !step->hidden_bf16 || !step->positions || !step->context_length || !step->sequence_of_row ||
		(c->rda_layers > 0u && !step->sequence_row_begin) || step->rows == 0u || step->rows > b->max_rows ||
		step->sequences == 0u || step->sequences > b->slots || (c->mla_layers > 0u && b->kv_attached == 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( CudaStageCheckTreeBeginC(step, c->rda_layers > 0u, s->rda_snaps) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	f->step = step;
	const uint32_t rows = step->rows;
	if ( Raon1Skl2_raon1_stream_expand_256(((c->hidden >> 3u) + 255u) / 256u, rows, 1u, 0u, 1u, stream, step->hidden_bf16, s->streams, rows, c->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( c->ple_dim > 0u )
	{
		if ( !step->token_ids ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const uint32_t pw = c->layers * c->ple_dim, gv = ((pw >> 3u) + 255u) / 256u;
		if ( Raon1Skl2_raon1_ple_gather_256(gv, rows, 1u, 0u, 1u, stream, s->ple_table, step->token_ids, s->ple_tbl, rows, pw, b->tp_rank * c->local_vocab, c->local_vocab) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t mult = pw / c->hidden;
		const SparkStatus ar = Raon1AllReduce(b, s->ple_tbl, rows * mult, stream);
		if ( ar != SPARK_STATUS_OK ) return ar;
		if ( Raon1Linear(s->ple_emb_proj, step->hidden_bf16, s->ple_proj, rows, c->hidden, pw, step, stream) != SPARK_STATUS_OK ||
			Raon1Skl2_raon1_ple_combine_256(rows, c->layers, 1u, 0u, 1u, stream, s->ple_proj, s->ple_tbl, s->ple_proj_norm, s->ple_all, rows, c->layers, c->ple_dim, c->rms_eps, sqrtf((float)c->ple_dim)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1StepLayer(void *model, void *frame_ptr, uint32_t layer, void *stream_ptr)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Frame *f = (const Raon1Frame *)frame_ptr;
	const SparkStageRunnerStep *step = f->step;
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	const Raon1Layer *L = &s->layers[layer];
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const uint32_t rows = step->rows;
	if ( Raon1Linear(L->attn_mhc_phi, s->streams, s->mhc_z, rows, 4u * c->hidden, 18u, step, stream) != SPARK_STATUS_OK ||
		Raon1Skl2_raon1_mhc_route_agg_norm_256(rows, 1u, 1u, 0u, 1u, stream, s->streams, s->mhc_z, L->attn_mhc_param, L->in_norm, s->mhc_post, s->mhc_res, s->x_norm, rows, c->hidden, c->mhc_eps, c->rms_eps) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = L->is_rda != 0u ? Raon1RunRda(s, L, step, stream) : Raon1RunMla(s, L, step, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( Raon1Skl2_raon1_mhc_mix_256(rows, 1u, 1u, 0u, 1u, stream, s->streams, s->branch_out, s->mhc_post, s->mhc_res, (const float *)0, rows, c->hidden, 0.0f) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Raon1Linear(L->mlp_mhc_phi, s->streams, s->mhc_z, rows, 4u * c->hidden, 18u, step, stream) != SPARK_STATUS_OK ||
		Raon1Skl2_raon1_mhc_route_agg_norm_256(rows, 1u, 1u, 0u, 1u, stream, s->streams, s->mhc_z, L->mlp_mhc_param, L->post_norm, s->mhc_post, s->mhc_res, s->x_norm, rows, c->hidden, c->mhc_eps, c->rms_eps) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = L->is_moe != 0u ? Raon1RunMoe(s, L, layer, step, stream) : Raon1RunDenseMlp(s, L->mlp_gate, L->mlp_up, L->mlp_down, s->branch_out, c->local_dense_inter, step, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	st = Raon1AllReduce(b, s->branch_out, rows, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( Raon1Skl2_raon1_mhc_mix_256(rows, 1u, 1u, 0u, 1u, stream, s->streams, s->branch_out, s->mhc_post, s->mhc_res, L->steer, rows, c->hidden, L->has_steer != 0u ? c->effort_alpha : 0.0f) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( c->ple_dim > 0u )
	{
		if ( Raon1Skl2_raon1_stream_mean_norm_256(rows, 1u, 1u, 0u, 1u, stream, s->streams, (const uint16_t *)0, s->ple_h, rows, c->hidden, c->rms_eps) != SPARK_GPU_SUCCESS ||
			Raon1Linear(L->ple_gate, s->ple_h, s->ple_g, rows, c->hidden, c->ple_dim, step, stream) != SPARK_STATUS_OK ||
			Raon1Skl2_raon1_ple_gelu_mul_256(rows, 1u, 1u, 0u, 1u, stream, s->ple_g, s->ple_all, s->ple_gated, rows, c->layers, layer, c->ple_dim) != SPARK_GPU_SUCCESS ||
			Raon1Linear(L->ple_proj, s->ple_gated, s->ple_p, rows, c->ple_dim, c->hidden, step, stream) != SPARK_STATUS_OK ||
			Raon1Skl2_raon1_ple_norm_add_stream_256(rows, 1u, 1u, 0u, 1u, stream, s->ple_p, L->ple_norm, s->streams, rows, c->hidden, c->rms_eps) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( s->tap_enabled != 0u && s->tap_slab != 0 && s->tap_output[layer] >= 0 )
	{
		const uint32_t tap_w = c->tap_streams * c->hidden;
		uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[layer] * tap_w;
		if ( Raon1Skl2_raon1_tap_copy_256(((tap_w >> 3u) + 255u) / 256u, rows, 1u, 0u, 1u, stream, s->streams, dst, rows, tap_w, s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	CudaStageLayerDone(b, layer);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1StepEnd(void *model, void *frame_ptr, SparkStatus status, void *stream_ptr)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Frame *f = (const Raon1Frame *)frame_ptr;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( Raon1Skl2_raon1_stream_mean_norm_256(f->step->rows, 1u, 1u, 0u, 1u, stream, s->streams, s->final_norm, f->step->hidden_bf16, f->step->rows, s->cfg.hidden, s->cfg.rms_eps) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus Raon1Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream_ptr)
{
	Raon1Frame frame;
	const Raon1State *s = (const Raon1State *)model;
	SparkStatus st = Raon1StepBegin(model, step, &frame, stream_ptr);
	for ( uint32_t l = 0u; st == SPARK_STATUS_OK && l < s->cfg.layers; ++l ) st = Raon1StepLayer(model, &frame, l, stream_ptr);
	return Raon1StepEnd(model, &frame, st, stream_ptr);
}

static inline SparkStatus Raon1KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_ptr)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const SparkStatus st = CudaStageKeepRowsCheck(b, step, kept);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( step->rows > R1_VERIFY_ROWS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t lh = c->local_rda_heads, proj = lh * 128u, ch = 3u * proj;
	const uint64_t c_str = (uint64_t)b->slots * ch * 4u, s_str = (uint64_t)b->slots * lh * 128u * 128u;
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		const Raon1Layer *L = &s->layers[l];
		if ( L->is_rda == 0u ) continue;
		const uint64_t ri = L->rec_index;
		const uint16_t *rq = s->replay_qkv + ri * R1_VERIFY_ROWS * ch;
		const uint16_t *rd = s->replay_decay + ri * R1_VERIFY_ROWS * proj;
		const uint16_t *rb = s->replay_bw + ri * R1_VERIFY_ROWS * (2u * lh);
		if ( Raon1Skl2_raon1_rda_conv1d_256((ch + 255u) / 256u, step->sequences, 1u, 0u, 1u, stream,
				rq, L->rda_conv, s->conv_state + ri * c_str, s->qkv_conv,
				step->recurrent_index, step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, kept,
				(const uint32_t *)0, (const uint32_t *)0, (uint16_t *)0, step->sequences, ch, 1u) != SPARK_GPU_SUCCESS ||
			Raon1Skl2_raon1_rda_recur_256(lh, step->sequences, 1u, 0u, 1u, stream,
				s->rda_state + ri * s_str, s->qkv_conv, rd, rb, L->rda_alog, L->rda_dt, (uint16_t *)0,
				step->recurrent_index, step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, kept,
				(const uint32_t *)0, (const uint32_t *)0, (float *)0, step->sequences, lh, 1u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->tree != 0u && c->mla_layers > 0u )
		return CudaStageKeepMoveViewsC(R1_PAGE_SLOTS, R1_KV_PAGE_BYTES, R1_KV_SLOT_BYTES, b, s->kv_views, c->mla_layers, R1_KV_SLOT, R1_VERIFY_ROWS, step, kept, stream, false);
	return CudaStageLaunched();
}

static inline SparkStatus Raon1TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	Raon1State *s = (Raon1State *)model;
	return CudaStageTapPlanApplyC(R1_TAG, "raon1_tap_plan", plan, s->tap_output, s->cfg.layers, &s->tap_slab, &s->tap_stride, &s->tap_enabled);
}

static inline uint32_t Raon1Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus Raon1ConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Raon1State *s = (Raon1State *)model;
	Raon1Config *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	const CudaStagePackCheck checks[] = { { "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank } };
	if ( CUDA_STAGE_PACK_EXPECT(R1_TAG, p, checks) != SPARK_STATUS_OK ) return SPARK_STATUS_TARGET_MISMATCH;
	c->hidden = Raon1CfgU32(p, "hidden", SPARK_RAON1_STAGE_DEFAULT_HIDDEN);
	c->layers = Raon1CfgU32(p, "layers", SPARK_RAON1_STAGE_DEFAULT_LAYERS);
	c->vocab = Raon1CfgU32(p, "vocab", SPARK_RAON1_STAGE_DEFAULT_VOCAB);
	if ( c->hidden == 0u || (c->hidden % 32u) != 0u || c->vocab == 0u || c->layers == 0u || c->layers > R1_MAX_LAYERS || (c->vocab % R1_TP) != 0u ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	c->local_vocab = c->vocab / R1_TP;
	c->rda_heads = Raon1CfgU32(p, "rda_heads", 40u);
	c->mla_heads = Raon1CfgU32(p, "mla_heads", 40u);
	c->local_rda_heads = Raon1CfgU32(p, "local_rda_heads", (c->rda_heads + R1_TP - 1u) / R1_TP);
	c->local_mla_heads = Raon1CfgU32(p, "local_mla_heads", (c->mla_heads + R1_TP - 1u) / R1_TP);
	c->q_lora = Raon1CfgU32(p, "q_lora", 576u);
	c->kv_lora = Raon1CfgU32(p, "kv_lora", 512u);
	c->dense_inter = Raon1CfgU32(p, "dense_inter", 12032u);
	c->local_dense_inter = c->dense_inter / R1_TP;
	c->moe_inter = Raon1CfgU32(p, "moe_inter", 0u);
	c->shared_inter = Raon1CfgU32(p, "shared_inter", 0u);
	c->local_shared_inter = c->shared_inter / R1_TP;
	c->experts = Raon1CfgU32(p, "experts", 0u);
	c->local_experts = c->experts / R1_TP;
	c->top_k = Raon1CfgU32(p, "top_k", 0u);
	c->ple_dim = Raon1CfgU32(p, "ple_dim", 0u);
	c->first_moe_layer = Raon1CfgU32(p, "first_moe_layer", c->layers);
	c->is_tied = Raon1CfgU32(p, "is_tied", 0u);
	c->use_situ = Raon1CfgU32(p, "use_situ", 0u);
	c->tap_streams = Raon1CfgU32(p, "tap_streams", 4u);
	if ( (c->ple_dim > 0u && (c->ple_dim > UINT32_MAX / c->layers || ((c->layers * c->ple_dim) % c->hidden) != 0u)) || c->tap_streams > UINT32_MAX / c->hidden || (c->experts > 0u && ((c->experts % R1_TP) != 0u || (c->moe_inter % 32u) != 0u)) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	c->rda_mask = Raon1CfgU32(p, "rda_mask", 0u);
	c->steer_mask = Raon1CfgU32(p, "steer_mask", 0u);
	c->rms_eps = Raon1CfgF32(p, "rms_eps_bits", 1.0e-5f);
	c->mla_eps = Raon1CfgF32(p, "mla_eps_bits", 1.0e-6f);
	c->mhc_eps = Raon1CfgF32(p, "mhc_eps_bits", 1.0e-5f);
	c->route_scale = Raon1CfgF32(p, "route_scale_bits", 1.0f);
	c->effort_alpha = Raon1CfgF32(p, "effort_alpha_bits", 0.05f);
	c->qk_scale = 1.0f / sqrtf(192.0f);
	c->rda_layers = 0u; c->mla_layers = 0u;
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		if ( ((c->rda_mask >> l) & 1u) != 0u ) c->rda_layers += 1u;
		else c->mla_layers += 1u;
		s->tap_output[l] = -1;
	}
	if ( c->mla_layers > R1_MAX_MLA_LAYERS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->expert_first = cfg->tp_rank * c->local_experts;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1HeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	g->hidden = c->hidden; g->vocab = c->vocab; g->total_layers = c->layers; g->layer_count = c->layers; g->rms_epsilon = c->rms_eps;
	g->kv_layer_count = c->mla_layers; g->kv_layer_page_bytes = c->mla_layers > 0u ? R1_KV_PAGE_BYTES : 0u; g->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	g->tree_verify = 1u; g->tree_slot_grain = 1u; g->head_prenormed = 1u; g->logit_softcap = 0.0f; g->logit_scale = 1.0f;
	g->tap_width = c->tap_streams * c->hidden;
	const char *head_key = c->is_tied != 0u ? "embed" : "head";
	if ( SparkNamedPackTensorRange(p, R1_TAG, "embed", "bf16", &g->embed_offset, &g->embed_bytes, &g->embed_rows) != SPARK_STATUS_OK ||
		SparkNamedPackTensorRange(p, R1_TAG, head_key, "bf16", &g->head_offset, &g->head_bytes, &g->head_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( g->embed_rows != c->local_vocab || g->head_rows != c->local_vocab ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline uint32_t Raon1RecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const Raon1State *s = (const Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	if ( c->rda_layers == 0u ) return 0u;
	parts[0] = (CudaStageRecurrent){ (uint8_t *)s->conv_state, (uint64_t)c->local_rda_heads * 384u * 4u * sizeof(uint16_t), c->rda_layers };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->rda_state, (uint64_t)c->local_rda_heads * 128u * 128u * sizeof(float), c->rda_layers };
	return 2u;
}

static inline uint64_t Raon1PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	const uint64_t rows = Raon1BaseC(s)->max_rows, slots = lane == 0u ? Raon1BaseC(s)->slots : 0u;
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t), b4 = sizeof(float);
	const uint64_t proj = (uint64_t)c->local_rda_heads * 128u, ch = 3u * proj, mla_h = c->local_mla_heads;
	const uint64_t has_rda = c->rda_layers > 0u ? 1u : 0u, has_mla = c->mla_layers > 0u ? 1u : 0u;
	const uint64_t has_moe = c->experts > 0u ? 1u : 0u, has_ple = c->ple_dim > 0u ? 1u : 0u;
	const uint64_t rtk = rows * c->top_k, max_inter = c->local_dense_inter > c->local_shared_inter ? c->local_dense_inter : c->local_shared_inter;
	const uint64_t ple_tot = (uint64_t)c->layers * c->ple_dim;
	const uint64_t mla_sp_rows = rows < R1_MLA_SPLIT_ROWS ? rows : R1_MLA_SPLIT_ROWS;
	const CudaStageSlice plan[] = {
		{ (void **)&s->streams, rows * 4u * H * b2 }, { (void **)&s->mhc_z, rows * 18u * b2 },
		{ (void **)&s->mhc_post, rows * 4u * b4 }, { (void **)&s->mhc_res, rows * 16u * b4 },
		{ (void **)&s->x_norm, rows * H * b2 }, { (void **)&s->branch_out, rows * H * b2 },
		{ (void **)&s->conv_state, has_rda * c->rda_layers * slots * ch * 4u * b2 },
		{ (void **)&s->rda_state, has_rda * c->rda_layers * slots * c->local_rda_heads * 128u * 128u * b4 },
		{ (void **)&s->conv_snaps, has_rda * R1_SNAP_COUNT * ch * 4u * b2 },
		{ (void **)&s->rda_snaps, has_rda * R1_SNAP_COUNT * c->local_rda_heads * 128u * 128u * b4 },
		{ (void **)&s->replay_qkv, (lane == 0u ? has_rda : 0u) * c->rda_layers * R1_VERIFY_ROWS * ch * b2 },
		{ (void **)&s->replay_decay, (lane == 0u ? has_rda : 0u) * c->rda_layers * R1_VERIFY_ROWS * proj * b2 },
		{ (void **)&s->replay_bw, (lane == 0u ? has_rda : 0u) * c->rda_layers * R1_VERIFY_ROWS * (2u * c->local_rda_heads) * b2 },
		{ (void **)&s->qkv_raw, has_rda * rows * ch * b2 }, { (void **)&s->qkv_conv, has_rda * rows * ch * b2 },
		{ (void **)&s->f_lat, has_rda * rows * 128u * b2 }, { (void **)&s->decay_raw, has_rda * rows * proj * b2 },
		{ (void **)&s->bw_raw, has_rda * rows * (2u * c->local_rda_heads) * b2 },
		{ (void **)&s->rda_g, has_rda * rows * proj * b2 }, { (void **)&s->rda_out, has_rda * rows * proj * b2 },
		{ (void **)&s->q_lat, has_mla * rows * c->q_lora * b2 }, { (void **)&s->q_raw, has_mla * rows * mla_h * 192u * b2 },
		{ (void **)&s->kv_full, has_mla * rows * R1_KV_SLOT * b2 }, { (void **)&s->q_abs, has_mla * rows * mla_h * R1_KV_SLOT * b2 },
		{ (void **)&s->mla_partials, has_mla * mla_sp_rows * mla_h * R1_MLA_MAX_SPLITS * R1_MLA_PART_STRIDE * b4 },
		{ (void **)&s->o_lat, has_mla * rows * mla_h * 512u * b2 }, { (void **)&s->mla_g, has_mla * rows * mla_h * 128u * b2 },
		{ (void **)&s->mla_ctx, has_mla * rows * mla_h * 128u * b2 },
		{ (void **)&s->mlp_gate, rows * max_inter * b2 }, { (void **)&s->mlp_up, rows * max_inter * b2 }, { (void **)&s->mlp_act, rows * max_inter * b2 },
		{ (void **)&s->shared_out, has_moe * rows * H * b2 }, { (void **)&s->router_logits, has_moe * rows * c->experts * b4 },
		{ (void **)&s->route_idx, has_moe * rtk * sizeof(uint32_t) }, { (void **)&s->route_wt, has_moe * rtk * b4 },
		{ (void **)&s->group_row_offset, has_moe * (c->local_experts + 1u) * sizeof(uint32_t) },
		{ (void **)&s->route_packed_row, has_moe * rtk * sizeof(uint32_t) }, { (void **)&s->route_source_token, has_moe * rtk * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, has_moe * (c->local_experts + 1u) * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_down, has_moe * (c->local_experts + 1u) * sizeof(uint32_t) },
		{ (void **)&s->moe_inter, has_moe * rtk * c->moe_inter * b2 }, { (void **)&s->moe_packed_out, has_moe * rtk * H * b2 },
		{ (void **)&s->ple_proj, has_ple * rows * ple_tot * b2 }, { (void **)&s->ple_tbl, has_ple * rows * ple_tot * b2 },
		{ (void **)&s->ple_all, has_ple * rows * ple_tot * b2 }, { (void **)&s->ple_h, has_ple * rows * H * b2 },
		{ (void **)&s->ple_g, has_ple * rows * c->ple_dim * b2 }, { (void **)&s->ple_gated, has_ple * rows * c->ple_dim * b2 },
		{ (void **)&s->ple_p, has_ple * rows * H * b2 }
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus Raon1BindLayerAttn(const SparkNamedPack *p, SparkWeightdLazyPack *lp, const Raon1Config *c, uint32_t l, Raon1Layer *L)
{
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t), b4 = sizeof(float);
	if ( L->is_rda != 0u )
	{
		const uint64_t lh = c->local_rda_heads, proj = lh * 128u, ch = 3u * proj;
		if ( Raon1BindKey(p, lp, "layers.%u.rda.qkv", l, "bf16", ch * H * b2, (const void **)&L->rda_qkv) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.conv", l, "bf16", ch * 4u * b2, (const void **)&L->rda_conv) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.fa", l, "bf16", 128u * H * b2, (const void **)&L->rda_fa) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.fb", l, "bf16", proj * 128u * b2, (const void **)&L->rda_fb) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.bw", l, "bf16", 2u * lh * H * b2, (const void **)&L->rda_bw) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.g", l, "bf16", proj * H * b2, (const void **)&L->rda_g) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.alog", l, "f32", lh * b4, (const void **)&L->rda_alog) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.dt", l, "f32", proj * b4, (const void **)&L->rda_dt) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.onorm", l, "bf16", 128u * b2, (const void **)&L->rda_onorm) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.rda.o", l, "bf16", H * proj * b2, (const void **)&L->rda_o) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint64_t lh = c->local_mla_heads;
	if ( Raon1BindKey(p, lp, "layers.%u.mla.qa", l, "bf16", (uint64_t)c->q_lora * H * b2, (const void **)&L->mla_qa) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mla.qn", l, "bf16", (uint64_t)c->q_lora * b2, (const void **)&L->mla_qn) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mla.qb", l, "bf16", lh * 192u * c->q_lora * b2, (const void **)&L->mla_qb) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mla.kva", l, "bf16", (uint64_t)R1_KV_SLOT * H * b2, (const void **)&L->mla_kva) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mla.kvn", l, "bf16", 512u * b2, (const void **)&L->mla_kvn) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mla.kvb_kt", l, "bf16", lh * 512u * 128u * b2, (const void **)&L->mla_kvb_kt) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mla.kvb_v", l, "bf16", lh * 128u * 512u * b2, (const void **)&L->mla_kvb_v) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mla.g", l, "bf16", lh * 128u * H * b2, (const void **)&L->mla_g) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mla.o", l, "bf16", H * lh * 128u * b2, (const void **)&L->mla_o) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1BindLayerMlp(const SparkNamedPack *p, SparkWeightdLazyPack *lp, const Raon1Config *c, uint32_t l, Raon1Layer *L)
{
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t), b4 = sizeof(float);
	if ( L->is_moe != 0u )
	{
		const uint64_t le = c->local_experts, mi = c->moe_inter, si = c->local_shared_inter;
		if ( Raon1BindKey(p, lp, "layers.%u.moe.router", l, "f32", (uint64_t)c->experts * H * b4, (const void **)&L->router) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.bias", l, "f32", (uint64_t)c->experts * b4, (const void **)&L->router_bias) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.sh_gate", l, "bf16", si * H * b2, (const void **)&L->sh_gate) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.sh_up", l, "bf16", si * H * b2, (const void **)&L->sh_up) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.sh_down", l, "bf16", H * si * b2, (const void **)&L->sh_down) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.w1", l, "fp8_e4m3", le * mi * H, (const void **)&L->moe_w1) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.s1", l, "u8", le * mi * (H / 32u), (const void **)&L->moe_s1) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.w3", l, "fp8_e4m3", le * mi * H, (const void **)&L->moe_w3) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.s3", l, "u8", le * mi * (H / 32u), (const void **)&L->moe_s3) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.w2", l, "fp8_e4m3", le * H * mi, (const void **)&L->moe_w2) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.moe.s2", l, "u8", le * H * (mi / 32u), (const void **)&L->moe_s2) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( L->has_steer != 0u && Raon1BindKey(p, lp, "layers.%u.moe.steer", l, "f32", H * b4, (const void **)&L->steer) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint64_t di = c->local_dense_inter;
	if ( Raon1BindKey(p, lp, "layers.%u.mlp.gate", l, "bf16", di * H * b2, (const void **)&L->mlp_gate) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mlp.up", l, "bf16", di * H * b2, (const void **)&L->mlp_up) != SPARK_STATUS_OK ||
		Raon1BindKey(p, lp, "layers.%u.mlp.down", l, "bf16", H * di * b2, (const void **)&L->mlp_down) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1Bind(void *model, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *geometry)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t), b4 = sizeof(float);
	uint32_t r_i = 0u, m_i = 0u;
	(void)geometry;
	if ( SparkNamedPackBindSized(p, lp, R1_TAG, "head_norm", "bf16", H * b2, (const void **)&s->final_norm) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( c->ple_dim > 0u )
	{
		const uint64_t pw = (uint64_t)c->layers * c->ple_dim;
		if ( SparkNamedPackBindSized(p, lp, R1_TAG, "ple.table", "bf16", (uint64_t)c->local_vocab * pw * b2, (const void **)&s->ple_table) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(p, lp, R1_TAG, "ple.emb_proj", "bf16", pw * H * b2, (const void **)&s->ple_emb_proj) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(p, lp, R1_TAG, "ple.proj_norm", "bf16", (uint64_t)c->ple_dim * b2, (const void **)&s->ple_proj_norm) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		Raon1Layer *L = &s->layers[l];
		memset(L, 0, sizeof(*L));
		L->is_rda = ((c->rda_mask >> l) & 1u);
		L->rec_index = L->is_rda != 0u ? r_i++ : 0u;
		L->kv_index = L->is_rda == 0u ? m_i++ : 0u;
		L->is_moe = (c->experts > 0u && l >= c->first_moe_layer) ? 1u : 0u;
		L->has_steer = ((c->steer_mask >> l) & 1u);
		if ( Raon1BindKey(p, lp, "layers.%u.in_norm", l, "bf16", H * b2, (const void **)&L->in_norm) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.post_norm", l, "bf16", H * b2, (const void **)&L->post_norm) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.attn_mhc.phi", l, "bf16", 18u * 4u * H * b2, (const void **)&L->attn_mhc_phi) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.attn_mhc.param", l, "f32", 21u * b4, (const void **)&L->attn_mhc_param) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.mlp_mhc.phi", l, "bf16", 18u * 4u * H * b2, (const void **)&L->mlp_mhc_phi) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.mlp_mhc.param", l, "f32", 21u * b4, (const void **)&L->mlp_mhc_param) != SPARK_STATUS_OK ||
			Raon1BindLayerAttn(p, lp, c, l, L) != SPARK_STATUS_OK ||
			Raon1BindLayerMlp(p, lp, c, l, L) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( c->ple_dim > 0u && (
			Raon1BindKey(p, lp, "layers.%u.ple.gate", l, "bf16", (uint64_t)c->ple_dim * H * b2, (const void **)&L->ple_gate) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.ple.proj", l, "bf16", H * c->ple_dim * b2, (const void **)&L->ple_proj) != SPARK_STATUS_OK ||
			Raon1BindKey(p, lp, "layers.%u.ple.norm", l, "bf16", H * b2, (const void **)&L->ple_norm) != SPARK_STATUS_OK) )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	return SparkGpuStageAllocate(Raon1BaseC(s)->spec, model);
}

static inline SparkStatus Raon1AttachKv(void *model, const SparkStageRunnerKv *kv)
{
	Raon1State *s = (Raon1State *)model;
	CudaStageState *b = &s->pack_state.base;
	if ( s->cfg.mla_layers == 0u ) { b->kv_attached = 1u; return SPARK_STATUS_OK; }
	if ( !kv || kv->layer_count != s->cfg.mla_layers || kv->layer_page_bytes != R1_KV_PAGE_BYTES || kv->sequence_count > b->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t l = 0u; l < s->cfg.mla_layers; ++l )
		if ( LmKvShardViewInitC(&s->kv_views[l], R1_PAGE_SLOTS, 1u, kv->pool + (uint64_t)l * kv->layer_stride_bytes,
			kv->page_table, kv->page_table_stride, kv->sequence_count, kv->pool_page_count, b->kv_error, kv->context_shard) != 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	b->kv_attached = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t Raon1ReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const Raon1State *s = (const Raon1State *)model;
	return CudaStageStandardReport(Raon1BaseC(s), fields, s->cfg.moe_inter != 0u ? s->cfg.moe_inter : s->cfg.dense_inter, s->expert_first);
}

static const CudaStageKvViewDesc kRaon1Kv[] = {
	{ 0u, SPARK_RAON1_STAGE_DEFAULT_MLA_LAYERS, 0u, R1_PAGE_SLOTS, R1_KV_PAGE_BYTES, R1_KV_SLOT_BYTES, 0u, offsetof(Raon1State, kv_views), 0 }
};

static const SparkGpuStageSpec kRaon1Spec = {
	R1_TAG, R1_REPORT_TAG, 0, R1_TP, SPARK_RAON1_STAGE_DEFAULT_HIDDEN, SPARK_RAON1_STAGE_DEFAULT_VOCAB, SPARK_RAON1_STAGE_DEFAULT_LAYERS, 1.0e-5f, SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(Raon1State),
	SPARK_STATUS_UNSUPPORTED, kRaon1Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kRaon1Kv),
	Raon1Accepts, 0, Raon1ConfigFn, 0, Raon1PlanFn, Raon1HeadFn, 0, 0, 0, 0, 0, 0, 0, Raon1RecurrentPartsFn,
	Raon1ReportFieldsFn, 0, 0, 0, 0, 0
};

static inline SparkStatus Raon1Open(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	return SparkGpuStageOpen(&kRaon1Spec, req, model, geom);
}
