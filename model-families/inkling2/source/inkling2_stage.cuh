#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "runtime/launch.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/runner/stage_model_cuda.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "sparkpipe/spark_gpu.h"
#include "skl2_inkling2_embedded.h"

struct Inkling2Skl2BundleTag {};

template<typename... Args>
static inline SparkGpuError Inkling2Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<Inkling2Skl2BundleTag>(kInkling2Skl2Cubin, sizeof(kInkling2Skl2Cubin), (const char *)kInkling2Skl2Manifest,
		sizeof(kInkling2Skl2Manifest) - 1u, kInkling2Skl2Names, (uint32_t)INKLING2SKL2_COUNT, id, grid, block, shared, stream, args...);
}

typedef struct Inkling2CtrlWeights
{
	const uint16_t *down;
	const uint16_t *forget;
	const uint16_t *gain;
} Inkling2CtrlWeights;

typedef struct Inkling2Layer
{
	const float *attn_query;
	const float *mlp_query;
	const float *attn_norm;
	const float *q_input_norm;
	const float *k_input_norm;
	const float *v_input_norm;
	const float *mlp_norm;
	const uint16_t *q_proj;
	const uint16_t *k_proj;
	const uint16_t *v_proj;
	const uint16_t *r_proj;
	const uint16_t *gate_attn;
	const uint16_t *sink_proj;
	const uint16_t *o_proj;
	const float *q_clip_scale;
	const float *rel_clip_scale;
	const float *rel_proj_t;
	const float *k_sconv;
	const float *v_sconv;
	const uint16_t *k_sconv_proj;
	const uint16_t *v_sconv_proj;
	const float *attn_sconv;
	const float *mlp_sconv;
	Inkling2CtrlWeights ctrl_q;
	Inkling2CtrlWeights ctrl_k;
	Inkling2CtrlWeights ctrl_v;
	Inkling2CtrlWeights ctrl_mlp;
	const uint16_t *gate_weight;
	const float *gate_bias;
	const uint8_t *moe_w1;
	const uint8_t *moe_w1_scale;
	const uint8_t *moe_w3;
	const uint8_t *moe_w3_scale;
	const uint8_t *moe_w2;
	const uint8_t *moe_w2_scale;
	uint32_t is_mxfp8;
} Inkling2Layer;

template<class G>
struct Inkling2State : CudaStagePackState
{
	uint32_t mxfp8_layer_mask;
	const float *embed_norm;
	const float *head_norm;
	const float *output_query;
	const float *loop_msg_queries;
	Inkling2Layer layers[G::kLayers];
	LmKvShardView kv_views[G::kLogicalLayers];
	float *conv_k;
	float *conv_v;
	float *conv_attn;
	float *conv_mlp;
	float *block_states;
	float *prev_block_state;
	float *prev_hidden;
	float *pre_loop_hidden;
	float *hidden_f32;
	float *residual_f32;
	float *attn_res_out;
	float *msg_out;
	float *gated_f32;
	uint16_t *gate_cat_bf16;
	uint16_t *gate_low_bf16;
	uint16_t *gate_fg_bf16;
	uint16_t *gate_mg_bf16;
	uint16_t *q_in_bf16;
	uint16_t *k_in_bf16;
	uint16_t *v_in_bf16;
	uint16_t *q_bf16;
	uint16_t *k_raw_bf16;
	uint16_t *k_bf16;
	uint16_t *v_raw_bf16;
	uint16_t *v_bf16;
	uint16_t *dyn_w_bf16;
	uint16_t *rel_bf16;
	uint16_t *sink_bf16;
	uint16_t *gate_attn_bf16;
	uint16_t *attn_out_bf16;
	uint16_t *proj_bf16;
	uint16_t *sconv_out_bf16;
	uint16_t *router_logits_bf16;
	uint32_t *route_idx;
	float *route_wt;
	uint16_t *moe_inter_bf16;
	uint16_t *moe_packed_out;
	uint32_t *group_row_offset;
	uint32_t *route_packed_row;
	uint32_t *route_source_token;
	uint32_t *tile_prefix_up;
	uint32_t *tile_prefix_down;
	float *attn_split_buf;
};

template<class G>
struct Inkling2Model;

template<class G>
struct Inkling2Schedule
{
	using State = Inkling2State<G>;
	struct Frame
	{
		const SparkStageRunnerStep *step;
		SparkGpuStream stream;
	};

	static SparkStatus Linear(const uint16_t *weight, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N,
		const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const int32_t rc = rows <= 8u
			? LmDenseRows<LmBf16Format>(weight, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, 0u, step->multiprocessors, stream)
			: LmStreamGemmDense<LmBf16Format>(weight, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, 0u, 0u, step->multiprocessors, stream);
		return rc == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	static SparkStatus RunMsgGate(State *state, const Inkling2CtrlWeights &ctrl, const float *h_in, const float *msg_in, float *out_f32,
		const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t rows = step->rows;
		const uint32_t cnt = rows * G::kHidden;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_msg_gate_prep_f32, dim3(rows), dim3(256u), 0u, stream,
				h_in, msg_in, state->gate_cat_bf16, rows, G::kHidden, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		SparkStatus st = Linear(ctrl.down, state->gate_cat_bf16, state->gate_low_bf16, rows, G::kHidden * 2u, G::kGateRank, step, stream);
		if ( st != SPARK_STATUS_OK )
			return st;
		st = Linear(ctrl.forget, state->gate_low_bf16, state->gate_fg_bf16, rows, G::kGateRank, G::kHidden, step, stream);
		if ( st != SPARK_STATUS_OK )
			return st;
		st = Linear(ctrl.gain, state->gate_low_bf16, state->gate_mg_bf16, rows, G::kGateRank, G::kHidden, step, stream);
		if ( st != SPARK_STATUS_OK )
			return st;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_msg_gate_mix_f32, dim3(((cnt >> 2u) + 255u) / 256u), dim3(256u), 0u, stream,
				h_in, msg_in, state->gate_fg_bf16, state->gate_mg_bf16, out_f32, cnt) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus RunSconvStatic(const uint16_t *x_bf16, const float *weight_f32, float *conv_state, uint16_t *out_bf16,
		uint32_t width, float inv_scale, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t gx = (width + 255u) / 256u;
		if ( step->rows > 32u && step->sequences == 1u )
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_sconv_static_par, dim3(gx, (step->rows + 31u) / 32u), dim3(256u), 0u, stream,
					x_bf16, weight_f32, conv_state, step->sequence_row_begin, step->sequence_row_indices,
					step->recurrent_index, out_bf16, width, inv_scale) != SPARK_GPU_SUCCESS ||
				Inkling2Skl2Launch(INKLING2SKL2_ink2_sconv_save_state, dim3(gx), dim3(256u), 0u, stream,
					x_bf16, conv_state, step->sequence_row_begin, step->sequence_row_indices,
					step->recurrent_index, width, step->commit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_sconv_static, dim3(gx, step->sequences), dim3(256u), 0u, stream,
				x_bf16, weight_f32, conv_state, step->sequence_row_begin, step->sequence_row_indices,
				step->recurrent_index, (const uint32_t *)0, out_bf16, step->sequences, width, step->commit, inv_scale) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus RunSconvDynamic(const uint16_t *x_bf16, const float *weight_f32, const uint16_t *dyn_w_bf16, float *conv_state,
		uint16_t *out_bf16, uint32_t width, uint32_t kv_heads, uint32_t head_dim, float inv_scale,
		const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t gx = (width + 255u) / 256u;
		if ( step->rows > 32u && step->sequences == 1u )
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_sconv_dynamic_par, dim3(gx, (step->rows + 31u) / 32u), dim3(256u), 0u, stream,
					x_bf16, weight_f32, dyn_w_bf16, conv_state, step->sequence_row_begin, step->sequence_row_indices,
					step->recurrent_index, out_bf16, width, kv_heads, head_dim, inv_scale) != SPARK_GPU_SUCCESS ||
				Inkling2Skl2Launch(INKLING2SKL2_ink2_sconv_save_state, dim3(gx), dim3(256u), 0u, stream,
					x_bf16, conv_state, step->sequence_row_begin, step->sequence_row_indices,
					step->recurrent_index, width, step->commit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_sconv_dynamic, dim3(gx, step->sequences), dim3(256u), 0u, stream,
				x_bf16, weight_f32, dyn_w_bf16, conv_state, step->sequence_row_begin, step->sequence_row_indices,
				step->recurrent_index, (const uint32_t *)0, out_bf16, step->sequences, width, kv_heads, head_dim, step->commit, inv_scale) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus RunLayer(State *state, uint32_t l, uint32_t cache_l, bool has_msg, uint32_t &n_blocks,
		const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const Inkling2Layer &L = state->layers[l];
		const uint32_t rows = step->rows;
		const uint32_t H = G::kHidden;
		const uint32_t row_floats = rows * H;
		const bool is_full = G::IsFull(l);
		const bool is_boundary = (l % G::kPeriod) == 0u;
		const float inv_sqrt_h = 1.0f / sqrtf((float)H);
		const float inv_s5 = 1.0f / sqrtf((float)(G::kSconvKernel + 1u));
		const float inv_s9 = 1.0f / sqrtf((float)(2u * G::kSconvKernel + 1u));
		const float qk_scale = 1.0f / sqrtf((float)G::kHeadDim);
		const uint64_t conv_kv_stride = (uint64_t)state->slots * G::kKvWidth * G::kSconvState;
		const uint64_t conv_h_stride = (uint64_t)state->slots * H * G::kSconvState;
		const uint32_t vec_grid = ((row_floats >> 2u) + 255u) / 256u;
		SparkStatus st = SPARK_STATUS_OK;

		const float *q_res = state->hidden_f32;
		const float *k_res = state->hidden_f32;
		const float *v_res = state->hidden_f32;
		if ( l > 0u )
		{
			const uint32_t nq = is_full ? 3u : 1u;
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_attn_res_f32, dim3(rows), dim3(256u), 0u, stream,
					state->block_states, state->hidden_f32, L.attn_query, state->attn_res_out, rows, rows, H, n_blocks, nq, G::kEpsilon, inv_sqrt_h) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			q_res = state->attn_res_out;
			k_res = is_full ? state->attn_res_out + row_floats : state->attn_res_out;
			v_res = is_full ? state->attn_res_out + 2u * row_floats : state->attn_res_out;
		}

		const float *msg_q = 0;
		const float *msg_k = 0;
		const float *msg_v = 0;
		const float *msg_mlp = 0;
		if ( has_msg )
		{
			const float *mq_ptr = state->loop_msg_queries + (uint64_t)(l - G::kLoopStart) * 4u * H;
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_attn_res_f32, dim3(rows), dim3(256u), 0u, stream,
					state->prev_block_state, state->prev_hidden, mq_ptr, state->msg_out, rows, rows, H, 1u, 4u, G::kEpsilon, inv_sqrt_h) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			msg_q = state->msg_out;
			msg_k = state->msg_out + row_floats;
			msg_v = state->msg_out + 2u * row_floats;
			msg_mlp = state->msg_out + 3u * row_floats;
		}

		const uint16_t *k_in = state->q_in_bf16;
		const uint16_t *v_in = state->q_in_bf16;
		if ( has_msg )
		{
			const float *qn = is_full ? L.q_input_norm : L.attn_norm;
			const float *kn = is_full ? L.k_input_norm : L.attn_norm;
			const float *vn = is_full ? L.v_input_norm : L.attn_norm;
			if ( (st = RunMsgGate(state, L.ctrl_q, q_res, msg_q, state->gated_f32, step, stream)) != SPARK_STATUS_OK )
				return st;
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
					state->gated_f32, qn, state->q_in_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( (st = RunMsgGate(state, L.ctrl_k, k_res, msg_k, state->gated_f32, step, stream)) != SPARK_STATUS_OK )
				return st;
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
					state->gated_f32, kn, state->k_in_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( (st = RunMsgGate(state, L.ctrl_v, v_res, msg_v, state->gated_f32, step, stream)) != SPARK_STATUS_OK )
				return st;
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
					state->gated_f32, vn, state->v_in_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			k_in = state->k_in_bf16;
			v_in = state->v_in_bf16;
		}
		else if ( is_full )
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
					q_res, L.q_input_norm, state->q_in_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS ||
				Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
					k_res, L.k_input_norm, state->k_in_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS ||
				Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
					v_res, L.v_input_norm, state->v_in_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			k_in = state->k_in_bf16;
			v_in = state->v_in_bf16;
		}
		else
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
					q_res, L.attn_norm, state->q_in_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}

		if ( (st = Linear(L.q_proj, state->q_in_bf16, state->q_bf16, rows, H, G::kQWidth, step, stream)) != SPARK_STATUS_OK )
			return st;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_qkvr_norm_bf16, dim3(rows, G::kHeads), dim3(128u), 0u, stream,
				state->q_bf16, L.q_clip_scale, step->positions, rows, G::kHeads, G::kHeadDim, is_full ? 3u : 1u, G::kQkClip, G::kLogAlpha, G::kLogNFloor, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

		if ( (st = Linear(L.k_proj, k_in, state->k_raw_bf16, rows, H, G::kKvWidth, step, stream)) != SPARK_STATUS_OK )
			return st;
		float *ck_state = state->conv_k + (uint64_t)cache_l * conv_kv_stride;
		if ( is_full )
		{
			if ( (st = Linear(L.k_sconv_proj, k_in, state->dyn_w_bf16, rows, H, G::kKvHeads * G::kSconvKernel, step, stream)) != SPARK_STATUS_OK )
				return st;
			if ( (st = RunSconvDynamic(state->k_raw_bf16, L.k_sconv, state->dyn_w_bf16, ck_state, state->k_bf16, G::kKvWidth, G::kKvHeads, G::kHeadDim, inv_s9, step, stream)) != SPARK_STATUS_OK )
				return st;
		}
		else if ( (st = RunSconvStatic(state->k_raw_bf16, L.k_sconv, ck_state, state->k_bf16, G::kKvWidth, inv_s5, step, stream)) != SPARK_STATUS_OK )
			return st;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_qkvr_norm_bf16, dim3(rows, G::kKvHeads), dim3(128u), 0u, stream,
				state->k_bf16, (const float *)0, step->positions, rows, G::kKvHeads, G::kHeadDim, 0u, G::kQkClip, G::kLogAlpha, G::kLogNFloor, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

		if ( (st = Linear(L.v_proj, v_in, state->v_raw_bf16, rows, H, G::kKvWidth, step, stream)) != SPARK_STATUS_OK )
			return st;
		float *cv_state = state->conv_v + (uint64_t)cache_l * conv_kv_stride;
		if ( is_full )
		{
			if ( (st = Linear(L.v_sconv_proj, v_in, state->dyn_w_bf16, rows, H, G::kKvHeads * G::kSconvKernel, step, stream)) != SPARK_STATUS_OK )
				return st;
			if ( (st = RunSconvDynamic(state->v_raw_bf16, L.v_sconv, state->dyn_w_bf16, cv_state, state->v_bf16, G::kKvWidth, G::kKvHeads, G::kHeadDim, inv_s9, step, stream)) != SPARK_STATUS_OK )
				return st;
		}
		else if ( (st = RunSconvStatic(state->v_raw_bf16, L.v_sconv, cv_state, state->v_bf16, G::kKvWidth, inv_s5, step, stream)) != SPARK_STATUS_OK )
			return st;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_qkvr_norm_bf16, dim3(rows, G::kKvHeads), dim3(128u), 0u, stream,
				state->v_bf16, (const float *)0, step->positions, rows, G::kKvHeads, G::kHeadDim, 4u, G::kQkClip, G::kLogAlpha, G::kLogNFloor, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_kv_store_bf16, dim3(rows), dim3(256u), 0u, stream,
				state->kv_views[cache_l], state->k_bf16, state->v_bf16, step->sequence_of_row, step->positions, rows, G::kKvWidth) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

		if ( (st = Linear(L.r_proj, state->q_in_bf16, state->rel_bf16, rows, H, G::kRWidth, step, stream)) != SPARK_STATUS_OK )
			return st;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_qkvr_norm_bf16, dim3(rows, G::kHeads), dim3(128u), 0u, stream,
				state->rel_bf16, L.rel_clip_scale, step->positions, rows, G::kHeads, G::kDRel, is_full ? 3u : 1u, G::kRelClip, G::kLogAlpha, G::kLogNFloor, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

		if ( (st = Linear(L.sink_proj, state->q_in_bf16, state->sink_bf16, rows, H, G::kHeads, step, stream)) != SPARK_STATUS_OK )
			return st;
		if ( (st = Linear(L.gate_attn, state->q_in_bf16, state->gate_attn_bf16, rows, H, G::kQWidth, step, stream)) != SPARK_STATUS_OK )
			return st;

		if ( rows <= 8u )
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_gqa_rel_sink_splitk, dim3(rows, G::kKvHeads, 32u), dim3(96u), 0u, stream,
					state->kv_views[cache_l], state->q_bf16, state->rel_bf16, L.rel_proj_t,
					step->sequence_of_row, step->context_length, step->positions, state->attn_split_buf, rows,
					is_full ? 0u : G::kSlidingWindow, G::kRelExtent, qk_scale) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_gqa_rel_sink_reduce, dim3(rows, G::kHeads), dim3(32u), 0u, stream,
					state->attn_split_buf, state->sink_bf16, state->gate_attn_bf16, state->attn_out_bf16, rows) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( step->sequences == 1u )
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_fa_prefill_tc, dim3(G::kHeads, (rows + 63u) / 64u), dim3(128u), 0u, stream,
					state->kv_views[cache_l], state->q_bf16, state->rel_bf16, L.rel_proj_t, state->sink_bf16, state->gate_attn_bf16,
					step->sequence_of_row, step->context_length, step->positions, state->attn_out_bf16, rows,
					is_full ? 0u : G::kSlidingWindow, G::kRelExtent, qk_scale) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_gqa_rel_sink_prefill, dim3((rows + 3u) / 4u, G::kKvHeads), dim3(96u), 0u, stream,
					state->kv_views[cache_l], state->q_bf16, state->rel_bf16, L.rel_proj_t, state->sink_bf16, state->gate_attn_bf16,
					step->sequence_of_row, step->context_length, step->positions, state->attn_out_bf16, rows,
					is_full ? 0u : G::kSlidingWindow, G::kRelExtent, qk_scale) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}

		if ( (st = Linear(L.o_proj, state->attn_out_bf16, state->proj_bf16, rows, G::kQWidth, H, step, stream)) != SPARK_STATUS_OK )
			return st;
		if ( (st = RunSconvStatic(state->proj_bf16, L.attn_sconv, state->conv_attn + (uint64_t)cache_l * conv_h_stride, state->sconv_out_bf16, H, inv_s5, step, stream)) != SPARK_STATUS_OK )
			return st;

		if ( is_boundary )
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_copy_f32, dim3(vec_grid), dim3(256u), 0u, stream,
					state->hidden_f32, state->block_states + (uint64_t)n_blocks * row_floats, row_floats) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			n_blocks++;
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_bf16_to_f32, dim3(vec_grid), dim3(256u), 0u, stream,
					state->sconv_out_bf16, state->residual_f32, row_floats) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_add_f32_bf16, dim3(vec_grid), dim3(256u), 0u, stream,
					state->hidden_f32, state->sconv_out_bf16, state->residual_f32, row_floats) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}

		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_attn_res_f32, dim3(rows), dim3(256u), 0u, stream,
				state->block_states, state->residual_f32, L.mlp_query, state->attn_res_out, rows, rows, H, n_blocks, 1u, G::kEpsilon, inv_sqrt_h) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const float *mlp_in_f32 = state->attn_res_out;
		if ( has_msg )
		{
			if ( (st = RunMsgGate(state, L.ctrl_mlp, state->attn_res_out, msg_mlp, state->gated_f32, step, stream)) != SPARK_STATUS_OK )
				return st;
			mlp_in_f32 = state->gated_f32;
		}
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
				mlp_in_f32, L.mlp_norm, state->q_in_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

		if ( (st = Linear(L.gate_weight, state->q_in_bf16, state->router_logits_bf16, rows, H, G::kExperts, step, stream)) != SPARK_STATUS_OK )
			return st;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_moe_route_f32, dim3(rows), dim3(32u), 0u, stream,
				state->router_logits_bf16, L.gate_bias, state->route_idx, state->route_wt, rows, G::kExperts, G::kTopK, G::kRouteScale) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( rows <= 4u )
		{
			const uint32_t w1w3_k = L.is_mxfp8 != 0u ? INKLING2SKL2_ink2_moe_mxfp8_w1w3 : INKLING2SKL2_ink2_moe_nvfp4_w1w3;
			const uint32_t w2_k = L.is_mxfp8 != 0u ? INKLING2SKL2_ink2_moe_mxfp8_w2_acc : INKLING2SKL2_ink2_moe_nvfp4_w2_acc;
			if ( Inkling2Skl2Launch(w1w3_k, dim3(rows * G::kTopK, (G::kInter + 31u) / 32u), dim3(256u), 0u, stream,
					L.moe_w1, L.moe_w1_scale, L.moe_w3, L.moe_w3_scale, state->q_in_bf16, state->route_idx, state->moe_inter_bf16,
					rows, G::kLocalExperts, G::kTopK, H, G::kInter, G::kGateCap, G::kUpCap) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( Inkling2Skl2Launch(w2_k, dim3(rows, (H + 15u) / 16u), dim3(256u), 0u, stream,
					L.moe_w2, L.moe_w2_scale, state->moe_inter_bf16, state->route_idx, state->route_wt, state->proj_bf16,
					rows, G::kLocalExperts, G::kTopK, H, G::kInter) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( LmRouteBuild<256u, G::kLocalExperts>(state->route_idx, rows, rows * G::kTopK, G::kTopK,
					state->group_row_offset, state->route_packed_row, state->route_source_token,
					G::kInter, H, 64u, 128u, state->tile_prefix_up, state->tile_prefix_down, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			const uint32_t w1w3_k = L.is_mxfp8 != 0u
				? (rows >= 512u ? INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m64 : (rows >= 128u ? INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m32 : INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m16))
				: (rows >= 512u ? INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m64 : (rows >= 128u ? INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m32 : INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m16));
			const uint32_t w2_k = L.is_mxfp8 != 0u
				? (rows >= 512u ? INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m64 : (rows >= 128u ? INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m32 : INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m16))
				: (rows >= 512u ? INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m64 : (rows >= 128u ? INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m32 : INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m16));
			if ( Inkling2Skl2Launch(w1w3_k, dim3(G::kLocalExperts * ((G::kInter + 63u) / 64u)), dim3(256u), 0u, stream,
					L.moe_w1, L.moe_w1_scale, L.moe_w3, L.moe_w3_scale, state->q_in_bf16, state->moe_inter_bf16,
					state->group_row_offset, state->route_source_token, G::kLocalExperts, H, G::kInter, G::kGateCap, G::kUpCap) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( Inkling2Skl2Launch(w2_k, dim3(G::kLocalExperts * ((H + 127u) / 128u)), dim3(256u), 0u, stream,
					L.moe_w2, L.moe_w2_scale, L.moe_w2, L.moe_w2_scale, state->moe_inter_bf16, state->moe_packed_out,
					state->group_row_offset, state->route_source_token, G::kLocalExperts, G::kInter, H, 0.0f, 0.0f) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( LmMoeLocalWeightedFinalizeLaunch(state->moe_packed_out, state->route_packed_row, state->route_idx, state->route_wt,
					(const uint16_t *)0, state->proj_bf16, rows, G::kTopK, G::kLocalExperts, H, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}

		if ( (st = RunSconvStatic(state->proj_bf16, L.mlp_sconv, state->conv_mlp + (uint64_t)cache_l * conv_h_stride, state->sconv_out_bf16, H, inv_s5, step, stream)) != SPARK_STATUS_OK )
			return st;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_add_f32_bf16, dim3(vec_grid), dim3(256u), 0u, stream,
				state->residual_f32, state->sconv_out_bf16, state->hidden_f32, row_floats) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Step(State *state, const SparkStageRunnerStep *step, void *stream_ptr)
	{
		if ( state == 0 || step == 0 || step->rows == 0u || step->rows > state->max_rows || step->sequences > state->slots || state->kv_attached == 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( step->tree != 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		SparkGpuStream stream = (SparkGpuStream)stream_ptr;
		const uint32_t rows = step->rows;
		const uint32_t H = G::kHidden;
		const uint32_t row_floats = rows * H;
		const uint32_t copy_grid = ((row_floats >> 2u) + 255u) / 256u;
		const float inv_sqrt_h = 1.0f / sqrtf((float)H);
		uint32_t n_blocks = 0u;
		SparkStatus st = SPARK_STATUS_OK;

		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_bf16_to_f32, dim3(rows), dim3(256u), 0u, stream,
				step->hidden_bf16, state->embed_norm, state->hidden_f32, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

		for ( uint32_t l = 0u; l < G::kLoopStart; ++l )
			if ( (st = RunLayer(state, l, l, false, n_blocks, step, stream)) != SPARK_STATUS_OK )
				return st;

		const uint32_t pre_loop_blocks = n_blocks;
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_copy_f32, dim3(copy_grid), dim3(256u), 0u, stream,
				state->hidden_f32, state->pre_loop_hidden, row_floats) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

		for ( uint32_t l = G::kLoopStart; l < G::kLoopEnd; ++l )
			if ( (st = RunLayer(state, l, l, false, n_blocks, step, stream)) != SPARK_STATUS_OK )
				return st;

		for ( uint32_t pass = 1u; pass < G::kLoopPasses; ++pass )
		{
			const uint32_t prev_block_idx = pre_loop_blocks + 1u;
			if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_copy_f32, dim3(copy_grid), dim3(256u), 0u, stream,
					state->block_states + (uint64_t)prev_block_idx * row_floats, state->prev_block_state, row_floats) != SPARK_GPU_SUCCESS ||
				Inkling2Skl2Launch(INKLING2SKL2_ink2_copy_f32, dim3(copy_grid), dim3(256u), 0u, stream,
					state->hidden_f32, state->prev_hidden, row_floats) != SPARK_GPU_SUCCESS ||
				Inkling2Skl2Launch(INKLING2SKL2_ink2_copy_f32, dim3(copy_grid), dim3(256u), 0u, stream,
					state->pre_loop_hidden, state->hidden_f32, row_floats) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			n_blocks = pre_loop_blocks;
			const uint32_t cache_base = G::kLayers + (pass - 1u) * G::kLoopLayers;
			for ( uint32_t l = G::kLoopStart; l < G::kLoopEnd; ++l )
				if ( (st = RunLayer(state, l, cache_base + (l - G::kLoopStart), true, n_blocks, step, stream)) != SPARK_STATUS_OK )
					return st;
		}

		for ( uint32_t l = G::kLoopEnd; l < G::kLayers; ++l )
			if ( (st = RunLayer(state, l, l, false, n_blocks, step, stream)) != SPARK_STATUS_OK )
				return st;

		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_attn_res_f32, dim3(rows), dim3(256u), 0u, stream,
				state->block_states, state->hidden_f32, state->output_query, state->attn_res_out, rows, rows, H, n_blocks, 1u, G::kEpsilon, inv_sqrt_h) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( Inkling2Skl2Launch(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, dim3(rows), dim3(256u), 0u, stream,
				state->attn_res_out, state->head_norm, step->hidden_bf16, rows, H, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}

	static SparkStatus Begin(State *state, const SparkStageRunnerStep *step, void *stream, Frame *frame)
	{
		(void)state;
		frame->step = step;
		frame->stream = (SparkGpuStream)stream;
		return SPARK_STATUS_OK;
	}

	static SparkStatus Layer(State *state, Frame &frame, uint32_t index)
	{
		if ( index == 0u )
			return Step(state, frame.step, (void *)frame.stream);
		return SPARK_STATUS_OK;
	}

	static SparkStatus End(State *state, Frame &frame, SparkStatus status)
	{
		(void)state;
		(void)frame;
		return status;
	}
};

template<class G>
struct Inkling2Model : CudaStage<Inkling2Model<G>>
{
	using State = Inkling2State<G>;
	using Schedule = Inkling2Schedule<G>;
	using Frame = typename Schedule::Frame;
	using KvGeom = LmKvHeads<16u, G::kKvHeads, G::kHeadDim, G::kPageSlots>;
	using Kv = CudaStageKv<CudaStageKvViews<KvGeom, &State::kv_views, 0u, G::kLogicalLayers>>;

	static constexpr bool kLanes = false;
	static constexpr bool kKeepRows = false;
	static constexpr bool kTapPlan = false;
	static constexpr uint32_t kTpDegree = G::kTpDegree;
	static constexpr uint32_t kHidden = G::kHidden;
	static constexpr uint32_t kVocab = G::kVocab;
	static constexpr uint32_t kLayers = G::kLayers;
	static constexpr float kEpsilon = G::kEpsilon;
	static constexpr uint32_t kPackAlignment = 256u;

	static const char *Tag(void) { return G::Tag(); }
	static const char *ReportTag(void) { return G::ReportTag(); }
	static const char *WeightdModel(void) { return G::Name(); }

	static uint32_t Accepts(const SparkStageRunnerConfiguration *configuration)
	{
		return configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
	}

	static SparkStatus Config(State *state, const SparkStageRunnerConfiguration *configuration)
	{
		const CudaStagePackCheck checks[] =
		{
			{ "tp_degree", configuration->tp_degree },
			{ "tp_rank", configuration->tp_rank },
			{ "hidden", G::kHidden },
			{ "layers", G::kLayers },
			{ "vocab", G::kVocab },
			{ "experts", G::kExperts },
			{ "top_k", G::kTopK },
			{ "intermediate", G::kInter },
			{ "loop_start", G::kLoopStart },
			{ "loop_end", G::kLoopEnd },
			{ "loop_passes", G::kLoopPasses },
		};
		const SparkStatus st = CudaStagePackExpect(G::Tag(), &state->pack, checks);
		if ( st != SPARK_STATUS_OK )
			return st;
		state->mxfp8_layer_mask = 0u;
		(void)SparkNamedPackConfigU32(&state->pack, "mxfp8_layer_mask", &state->mxfp8_layer_mask);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Head(State *state, SparkStageRunnerModelGeometry *geometry)
	{
		geometry->tree_verify = 0u;
		geometry->head_prenormed = 1u;
		geometry->logit_softcap = G::kLogitSoftcap;
		geometry->logit_scale = 1.0f;
		return CudaStage<Inkling2Model>::HeadCheck(state, geometry, false, false, true);
	}

	static uint32_t RecurrentParts(const State *state, CudaStageRecurrent *parts)
	{
		const uint64_t kv_w = (uint64_t)G::kKvWidth * G::kSconvState * sizeof(float);
		const uint64_t h_w = (uint64_t)G::kHidden * G::kSconvState * sizeof(float);
		parts[0] = { (uint8_t *)state->conv_k, kv_w, G::kLogicalLayers };
		parts[1] = { (uint8_t *)state->conv_v, kv_w, G::kLogicalLayers };
		parts[2] = { (uint8_t *)state->conv_attn, h_w, G::kLogicalLayers };
		parts[3] = { (uint8_t *)state->conv_mlp, h_w, G::kLogicalLayers };
		return 4u;
	}

	static uint64_t Plan(State *state, uint8_t *base, uint32_t lane)
	{
		const uint64_t rows = state->max_rows;
		const uint64_t slots = state->slots;
		const uint64_t H = G::kHidden;
		const uint64_t rf = rows * H * sizeof(float);
		const uint64_t rb = rows * H * sizeof(uint16_t);
		const uint64_t ckv = (uint64_t)G::kLogicalLayers * slots * G::kKvWidth * G::kSconvState * sizeof(float);
		const uint64_t ch = (uint64_t)G::kLogicalLayers * slots * H * G::kSconvState * sizeof(float);
		const CudaStageSlice plan[] =
		{
			{ (void **)&state->conv_k, lane == 0u ? ckv : 0u },
			{ (void **)&state->conv_v, lane == 0u ? ckv : 0u },
			{ (void **)&state->conv_attn, lane == 0u ? ch : 0u },
			{ (void **)&state->conv_mlp, lane == 0u ? ch : 0u },
			{ (void **)&state->block_states, G::kMaxBlocks * rf },
			{ (void **)&state->prev_block_state, rf },
			{ (void **)&state->prev_hidden, rf },
			{ (void **)&state->pre_loop_hidden, rf },
			{ (void **)&state->hidden_f32, rf },
			{ (void **)&state->residual_f32, rf },
			{ (void **)&state->attn_res_out, 4u * rf },
			{ (void **)&state->msg_out, 4u * rf },
			{ (void **)&state->gated_f32, rf },
			{ (void **)&state->gate_cat_bf16, 2u * rb },
			{ (void **)&state->gate_low_bf16, rows * G::kGateRank * sizeof(uint16_t) },
			{ (void **)&state->gate_fg_bf16, rb },
			{ (void **)&state->gate_mg_bf16, rb },
			{ (void **)&state->q_in_bf16, rb },
			{ (void **)&state->k_in_bf16, rb },
			{ (void **)&state->v_in_bf16, rb },
			{ (void **)&state->q_bf16, rows * G::kQWidth * sizeof(uint16_t) },
			{ (void **)&state->k_raw_bf16, rows * G::kKvWidth * sizeof(uint16_t) },
			{ (void **)&state->k_bf16, rows * G::kKvWidth * sizeof(uint16_t) },
			{ (void **)&state->v_raw_bf16, rows * G::kKvWidth * sizeof(uint16_t) },
			{ (void **)&state->v_bf16, rows * G::kKvWidth * sizeof(uint16_t) },
			{ (void **)&state->dyn_w_bf16, rows * G::kKvHeads * G::kSconvKernel * sizeof(uint16_t) },
			{ (void **)&state->rel_bf16, rows * G::kRWidth * sizeof(uint16_t) },
			{ (void **)&state->sink_bf16, rows * G::kHeads * sizeof(uint16_t) },
			{ (void **)&state->gate_attn_bf16, rows * G::kQWidth * sizeof(uint16_t) },
			{ (void **)&state->attn_out_bf16, rows * G::kQWidth * sizeof(uint16_t) },
			{ (void **)&state->proj_bf16, rb },
			{ (void **)&state->sconv_out_bf16, rb },
			{ (void **)&state->router_logits_bf16, rows * G::kExperts * sizeof(uint16_t) },
			{ (void **)&state->route_idx, rows * G::kTopK * sizeof(uint32_t) },
			{ (void **)&state->route_wt, rows * G::kTopK * sizeof(float) },
			{ (void **)&state->moe_inter_bf16, rows * G::kTopK * G::kInter * sizeof(uint16_t) },
			{ (void **)&state->moe_packed_out, rows * G::kTopK * H * sizeof(uint16_t) },
			{ (void **)&state->group_row_offset, (G::kLocalExperts + 1u) * sizeof(uint32_t) },
			{ (void **)&state->route_packed_row, rows * G::kTopK * sizeof(uint32_t) },
			{ (void **)&state->route_source_token, rows * G::kTopK * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_up, (G::kLocalExperts + 1u) * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_down, (G::kLocalExperts + 1u) * sizeof(uint32_t) },
			{ (void **)&state->attn_split_buf, 8u * G::kHeads * 32u * 130u * sizeof(float) },
			{ (void **)&state->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
		};
		return CudaStagePlace(plan, base);
	}

	static SparkStatus GlobalTensors(State *state, CudaStageTensors *tensors)
	{
		const uint64_t hb = (uint64_t)G::kHidden * sizeof(float);
		tensors->Add("embed_norm", "f32", hb, &state->embed_norm);
		tensors->Add("head_norm", "f32", hb, &state->head_norm);
		tensors->Add("attn_res.output_query", "f32", hb, &state->output_query);
		tensors->Add("loop.message_queries", "f32", (uint64_t)G::kLoopLayers * 4u * hb, &state->loop_msg_queries);
		return SPARK_STATUS_OK;
	}

	static SparkStatus LayerTensors(State *state, uint32_t index, CudaStageTensors *tensors)
	{
		Inkling2Layer *L = &state->layers[index];
		const bool is_full = G::IsFull(index);
		const bool is_loop = index >= G::kLoopStart && index < G::kLoopEnd;
		const uint64_t H = G::kHidden;
		const uint64_t hb = H * sizeof(float);
		const uint64_t b2 = sizeof(uint16_t);
		if ( index > 0u )
			tensors->Add("attn_res.attn_query", "f32", (is_full ? 3u : 1u) * hb, &L->attn_query);
		tensors->Add("attn_res.mlp_query", "f32", hb, &L->mlp_query);
		if ( is_full )
		{
			tensors->Add("q_input_norm", "f32", hb, &L->q_input_norm);
			tensors->Add("k_input_norm", "f32", hb, &L->k_input_norm);
			tensors->Add("v_input_norm", "f32", hb, &L->v_input_norm);
		}
		else
			tensors->Add("attn_norm", "f32", hb, &L->attn_norm);
		tensors->Add("mlp_norm", "f32", hb, &L->mlp_norm);

		tensors->Add("attn.q_proj", "bf16", (uint64_t)G::kQWidth * H * b2, &L->q_proj);
		tensors->Add("attn.k_proj", "bf16", (uint64_t)G::kKvWidth * H * b2, &L->k_proj);
		tensors->Add("attn.v_proj", "bf16", (uint64_t)G::kKvWidth * H * b2, &L->v_proj);
		tensors->Add("attn.r_proj", "bf16", (uint64_t)G::kRWidth * H * b2, &L->r_proj);
		tensors->Add("attn.gate_attn", "bf16", (uint64_t)G::kQWidth * H * b2, &L->gate_attn);
		tensors->Add("attn.sink_proj", "bf16", (uint64_t)G::kHeads * H * b2, &L->sink_proj);
		tensors->Add("attn.o_proj", "bf16", H * (uint64_t)G::kQWidth * b2, &L->o_proj);
		tensors->Add("attn.q_clip_scale", "f32", (uint64_t)G::kQWidth * sizeof(float), &L->q_clip_scale);
		tensors->Add("attn.rel_clip_scale", "f32", (uint64_t)G::kRWidth * sizeof(float), &L->rel_clip_scale);
		tensors->Add("attn.rel_proj_t", "f32", (uint64_t)G::kRelExtent * G::kDRel * sizeof(float), &L->rel_proj_t);
		if ( is_full )
		{
			tensors->Add("attn.k_sconv_static", "f32", (uint64_t)G::kSconvKernel * G::kKvWidth * sizeof(float), &L->k_sconv);
			tensors->Add("attn.k_sconv_proj", "bf16", (uint64_t)G::kKvHeads * G::kSconvKernel * H * b2, &L->k_sconv_proj);
			tensors->Add("attn.v_sconv_static", "f32", (uint64_t)G::kSconvKernel * G::kKvWidth * sizeof(float), &L->v_sconv);
			tensors->Add("attn.v_sconv_proj", "bf16", (uint64_t)G::kKvHeads * G::kSconvKernel * H * b2, &L->v_sconv_proj);
		}
		else
		{
			tensors->Add("attn.k_sconv", "f32", (uint64_t)G::kKvWidth * G::kSconvKernel * sizeof(float), &L->k_sconv);
			tensors->Add("attn.v_sconv", "f32", (uint64_t)G::kKvWidth * G::kSconvKernel * sizeof(float), &L->v_sconv);
		}
		tensors->Add("attn_sconv", "f32", H * G::kSconvKernel * sizeof(float), &L->attn_sconv);
		tensors->Add("mlp_sconv", "f32", H * G::kSconvKernel * sizeof(float), &L->mlp_sconv);

		if ( is_loop )
		{
			const uint64_t dn_b = (uint64_t)G::kGateRank * 2u * H * b2;
			const uint64_t up_b = H * (uint64_t)G::kGateRank * b2;
			tensors->Add("ctrl.q.down", "bf16", dn_b, &L->ctrl_q.down);
			tensors->Add("ctrl.q.forget", "bf16", up_b, &L->ctrl_q.forget);
			tensors->Add("ctrl.q.gain", "bf16", up_b, &L->ctrl_q.gain);
			tensors->Add("ctrl.k.down", "bf16", dn_b, &L->ctrl_k.down);
			tensors->Add("ctrl.k.forget", "bf16", up_b, &L->ctrl_k.forget);
			tensors->Add("ctrl.k.gain", "bf16", up_b, &L->ctrl_k.gain);
			tensors->Add("ctrl.v.down", "bf16", dn_b, &L->ctrl_v.down);
			tensors->Add("ctrl.v.forget", "bf16", up_b, &L->ctrl_v.forget);
			tensors->Add("ctrl.v.gain", "bf16", up_b, &L->ctrl_v.gain);
			tensors->Add("ctrl.mlp.down", "bf16", dn_b, &L->ctrl_mlp.down);
			tensors->Add("ctrl.mlp.forget", "bf16", up_b, &L->ctrl_mlp.forget);
			tensors->Add("ctrl.mlp.gain", "bf16", up_b, &L->ctrl_mlp.gain);
		}

		tensors->Add("mlp.gate.weight", "bf16", (uint64_t)G::kExperts * H * b2, &L->gate_weight);
		tensors->Add("mlp.gate.bias", "f32", (uint64_t)G::kExperts * sizeof(float), &L->gate_bias);
		L->is_mxfp8 = (state->mxfp8_layer_mask & (1u << index)) != 0u ? 1u : 0u;
		const uint64_t w13_b = L->is_mxfp8 != 0u
			? (uint64_t)G::kLocalExperts * G::kInter * H
			: (uint64_t)G::kLocalExperts * G::kInter * (H / 2u);
		const uint64_t w13_sb = L->is_mxfp8 != 0u
			? (uint64_t)G::kLocalExperts * G::kInter * (H / 32u)
			: (uint64_t)G::kLocalExperts * sizeof(float) + (uint64_t)G::kLocalExperts * G::kInter * (H / 16u);
		const uint64_t w2_b = L->is_mxfp8 != 0u
			? (uint64_t)G::kLocalExperts * H * G::kInter
			: (uint64_t)G::kLocalExperts * H * (G::kInter / 2u);
		const uint64_t w2_sb = L->is_mxfp8 != 0u
			? (uint64_t)G::kLocalExperts * H * (G::kInter / 32u)
			: (uint64_t)G::kLocalExperts * sizeof(float) + (uint64_t)G::kLocalExperts * H * (G::kInter / 16u);
		tensors->Add("mlp.w1", "u8", w13_b, &L->moe_w1);
		tensors->Add("mlp.w1_scale", "u8", w13_sb, &L->moe_w1_scale);
		tensors->Add("mlp.w3", "u8", w13_b, &L->moe_w3);
		tensors->Add("mlp.w3_scale", "u8", w13_sb, &L->moe_w3_scale);
		tensors->Add("mlp.w2", "u8", w2_b, &L->moe_w2);
		tensors->Add("mlp.w2_scale", "u8", w2_sb, &L->moe_w2_scale);
		return SPARK_STATUS_OK;
	}

	static uint32_t ReportFields(const State *state, CudaStageReportField *fields)
	{
		return CudaStageStandardReport(state, fields, G::kInter, 0u);
	}
};
