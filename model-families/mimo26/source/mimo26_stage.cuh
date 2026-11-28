#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "runtime/launch.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/runner/stage_model_cuda.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/gqa_shard.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/scale.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_group.cuh"
#include "inference/kernels/weight_codec.cuh"
#include "runtime/gemm.cuh"
#include "sparkpipe/spark_mimo26_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_mimo26_embedded.h"

struct Mimo26Skl2BundleTag {};

template<typename... Args>
static inline SparkGpuError Mimo26Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<Mimo26Skl2BundleTag>(kMimo26Skl2Cubin, sizeof(kMimo26Skl2Cubin), (const char *)kMimo26Skl2Manifest,
		sizeof(kMimo26Skl2Manifest) - 1u, kMimo26Skl2Names, (uint32_t)MIMO26SKL2_COUNT, id, grid, block, shared, stream, args...);
}

#define MM_THREADS 256u
#define MM_FP8_GROUP 128u

template<class G>
struct MimoShape : MimoLayout<G>
{
	using SlidingKv = LmKvGeometry<G::kSlidingKvHeads * (G::kHeadDim + G::kValueDim) * 2u, G::kPageSlots, true>;
	using FullKv = LmKvGeometry<G::kFullKvHeads * (G::kHeadDim + G::kValueDim) * 2u, G::kPageSlots, true>;
	static_assert(MimoLayout<G>::kMaxFused / G::kTpDegree <= G::kHidden, "a rank's fused rows fit one collective row");
	static_assert(G::kHidden % MM_FP8_GROUP == 0u && MimoLayout<G>::kDenseRows % MM_FP8_GROUP == 0u, "FP8 inputs are whole 128-wide scale groups");
	static_assert(G::kHidden % 32u == 0u && G::kMoeInter % 32u == 0u, "MXFP4 inputs are whole 32-wide scale groups");
	static_assert(LM_SKINNY_ROWS_WIDE * G::kTopK <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * G::kLocalExperts,
		"a 16-row verify chunk keeps its routes within the grouped skinny expert kernel");
};

typedef struct MimoScaled
{
	const uint8_t *weight;
	const void *scale;
} MimoScaled;

typedef struct MimoLayer
{
	const uint16_t *input_norm;
	const uint16_t *post_attn_norm;
	MimoScaled qkv;
	const uint16_t *out;
	const float *sinks;
	MimoScaled ffn_gate_up;
	MimoScaled ffn_down;
	const uint16_t *router;
	const float *router_bias;
	MimoScaled moe_w1;
	MimoScaled moe_w3;
	MimoScaled moe_w2;
	uint32_t full;
	uint32_t kv_index;
} MimoLayer;

template<class G>
struct MimoState : CudaStagePackState
{
	uint32_t expert_first;
	uint64_t record_stride;
	MimoLayer layers[G::kLayers];
	uint16_t *normed;
	uint16_t *partial;
	uint16_t *attn_local;
	uint16_t *attn_gathered;
	uint16_t *query;
	float *send;
	float *received;
	uint16_t *merged;
	uint16_t *gate_up;
	uint16_t *intermediate;
	float *sliding_inv_freq;
	float *full_inv_freq;
	float *router_logits;
	uint32_t *route_expert;
	uint32_t *route_global;
	float *route_weight;
	uint32_t *group_row_offset;
	uint32_t *route_packed_row;
	uint32_t *route_source_token;
	uint32_t *tile_prefix_up;
	uint32_t *tile_prefix_down;
	uint16_t *expert_gate;
	uint16_t *expert_up;
	uint16_t *expert_act;
	uint16_t *expert_out;
	LmKvShardView sliding_views[MimoShape<G>::kSlidingLayers];
	LmKvShardView full_views[G::kFullLayers];
};

template<uint32_t MAX_M_TILES, uint32_t STAGES>
static constexpr uint32_t MimoMxfp4SharedBytes(uint32_t groups)
{
	constexpr uint32_t TILE_M = MAX_M_TILES * 16u;
	constexpr uint32_t A_BYTES = STAGES * TILE_M * 256u;
	constexpr uint32_t B_BYTES = STAGES * 128u * 64u;
	return A_BYTES + B_BYTES + (groups + 1u) * (uint32_t)sizeof(uint32_t);
}

template<class G>
struct MimoModel : CudaStage<MimoModel<G>>
{
	using S = MimoShape<G>;
	using State = MimoState<G>;
	using Layer = MimoLayer;
	using Schedule = MimoSchedule<G, MimoModel>;
	using Kv = CudaStageKv<CudaStageKvViews<typename S::SlidingKv, &State::sliding_views, 0u, S::kSlidingLayers>,
		CudaStageKvViews<typename S::FullKv, &State::full_views, 1u, G::kFullLayers>>;
	using LaneShared = CudaStageFields<&State::sliding_inv_freq, &State::full_inv_freq, &State::kv_error>;

	static constexpr bool kLanes = true;
	static constexpr bool kKeepRows = true;
	static constexpr bool kFusedResidualNorm = true;
	static constexpr uint32_t kTpDegree = G::kTpDegree;
	static constexpr uint32_t kHidden = G::kHidden;
	static constexpr uint32_t kVocab = G::kVocab;
	static constexpr uint32_t kLayers = G::kLayers;
	static constexpr float kEpsilon = G::kEpsilon;
	static constexpr uint32_t kPackAlignment = MM_PACK_ALIGNMENT;

	struct Frame
	{
		const SparkStageRunnerStep *step;
		SparkGpuStream stream;
	};

	static const char *Tag(void) { return G::Tag(); }
	static const char *ReportTag(void) { return G::ReportTag(); }
	static const char *WeightdModel(void) { return G::Name(); }
	static uint32_t RowExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }
	static bool PrefillUnified(const SparkStageRunnerStep *step) { return CudaStagePrefillUnified(step); }

	static int32_t Fp8(const MimoScaled &weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
		uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const LmScaleTensor scale = LmScaleTensorBuild(weight.scale, LM_SCALE_ENCODING_F32, 1u, output_dimension, input_dimension, 1u, MM_FP8_GROUP);
		if ( PrefillUnified(step) || (RowExact(step) == 0u && rows > 8u) )
		{
			const int32_t status = LmStreamGemmDense<LmFp8>(weight.weight, scale, source, destination, (float *)0, rows, input_dimension,
				output_dimension, 0u, 0u, step->multiprocessors, stream);
			if ( status != LM_LAUNCH_ERR_SHAPE )
				return status;
		}
		return LmDenseRows<LmFp8>(weight.weight, scale, source, destination, (float *)0, rows, input_dimension, output_dimension, RowExact(step),
			step->multiprocessors, stream);
	}

	static int32_t Bf16(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32, uint32_t rows,
		uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		if ( PrefillUnified(step) || (RowExact(step) == 0u && (rows > 16u || (destination_f32 == 0 && rows > 8u && output_dimension >= 4096u))) )
		{
			const int32_t status = LmStreamGemmDense<LmBf16Format>(weight, LmScaleTensorNone(), source, destination, destination_f32, rows,
				input_dimension, output_dimension, 0u, 0u, step->multiprocessors, stream);
			if ( status != LM_LAUNCH_ERR_SHAPE )
				return status;
		}
		return LmDenseRows<LmBf16Format>(weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension, output_dimension,
			RowExact(step), step->multiprocessors, stream);
	}

	static int32_t ExpertProjection(const LmLocalExpertRoutes &routes, const MimoScaled &weight, const uint16_t *activation, uint16_t *output, uint32_t down,
		uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const LmScaleTensor scale = LmWeightCodecScaleTensor<SPARK_WEIGHT_CODEC_MXFP4_E2M1>(weight.scale, G::kLocalExperts, output_dimension,
			input_dimension);
		const uint32_t row_exact = (RowExact(step) != 0u || PrefillUnified(step)) ? 1u : 0u;
		return down != 0u ? LmLocalExpertsDown<LmMxfp4>(routes, weight.weight, scale, activation, output, input_dimension, output_dimension, stream,
			row_exact) : LmLocalExpertsUp<LmMxfp4>(routes, weight.weight, scale, activation, output, input_dimension, output_dimension, stream,
			row_exact);
	}

	static void Norm(const uint16_t *input, const uint16_t *weight, uint16_t *output, uint32_t rows, SparkGpuStream stream)
	{
		(void)Mimo26Skl2Launch(MIMO26SKL2_bf16_rmsnorm_pdl_bf16x8, rows, MM_THREADS, 0u, stream,
			input, weight, output, (uint32_t)G::kHidden, (uint32_t)G::kHidden, (float)G::kEpsilon);
	}

	template<bool FULL>
	static SparkStatus Attention(State *state, const Frame &frame, const MimoLayer &entry)
	{
		const MimoLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		using Kv = typename std::conditional<FULL, typename S::FullKv, typename S::SlidingKv>::type;
		constexpr uint32_t KVH = FULL ? G::kFullKvHeads : G::kSlidingKvHeads;
		constexpr uint32_t FUSED = FULL ? S::kFullFused : S::kSlidingFused;
		constexpr uint32_t LOCAL_V = FUSED / (G::kTpDegree * 8u);
		constexpr uint32_t Q_V = S::kQuery >> 3u;
		constexpr uint32_t K_V = (FULL ? S::kFullKey : S::kSlidingKey) >> 3u;
		constexpr uint32_t WARPS = MM_THREADS / LM_WARP_LANES;
		constexpr uint32_t TASKS = G::kHeads + 2u * KVH;
		const uint32_t rows = step->rows, degree = state->tp_degree, local_rows = FUSED / degree;
		const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(G::kHeads, G::kValueDim, degree) * sizeof(float) + G::kHidden * sizeof(uint16_t) - 1u) /
			(G::kHidden * sizeof(uint16_t));
		const uint64_t stride = units * G::kHidden * sizeof(uint16_t) / sizeof(float);
		const LmKvShardView *view = FULL ? &state->full_views[layer->kv_index] : &state->sliding_views[layer->kv_index];
		SparkStatus status;
		if ( state->kv_attached == 0u || stride > state->record_stride )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( Fp8(layer->qkv, state->normed, state->attn_local, rows, G::kHidden, local_rows, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, local_rows, state->attn_local, state->attn_gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		const bool prefill_unified = PrefillUnified(step);
		const uint32_t rank_heads = G::kHeads / degree;
		const uint32_t group = G::kHeads / KVH;
		const bool uniform_kvh = (degree == 1u) || ((G::kHeads % degree) == 0u && ((group % rank_heads) == 0u || (rank_heads % group) == 0u));
		const uint32_t q_first = state->tp_rank * rank_heads;
		const uint32_t kv_first = q_first / group;
		const uint32_t kv_last = (q_first + rank_heads - 1u) / group;
		const uint32_t local_kvh = kv_last - kv_first + 1u;
		const uint32_t total_ctx = step->gather_context;
		const uint32_t old_ctx = total_ctx > rows ? total_ctx - rows : 0u;
		const uint32_t window = FULL ? 0u : G::kWindow;
		const uint32_t raw_win_begin = (window != 0u && old_ctx + 1u > window) ? (old_ctx + 1u - window) : 0u;
		constexpr uint32_t KV_TILE_ALIGN = 64u;
		const uint32_t win_begin = raw_win_begin & ~(KV_TILE_ALIGN - 1u);
		const uint32_t prior_keys = old_ctx > win_begin ? old_ctx - win_begin : 0u;
		const uint32_t grain = view->shard.grain;
		const uint32_t b0 = win_begin / grain;
		const uint32_t b1 = (old_ctx + grain - 1u) / grain;
		const uint32_t max_peer_keys = prior_keys != 0u ? (((b1 - b0 + degree - 1u) / degree) * grain) : 0u;
		const uint64_t unit_bytes = (uint64_t)G::kHidden * sizeof(uint16_t);
		const uint64_t slot_elems = (uint64_t)(G::kHeadDim + G::kValueDim);
		const uint64_t peer_bytes = (uint64_t)max_peer_keys * local_kvh * slot_elems * sizeof(uint16_t);
		const uint32_t a2a_units = (degree > 1u && prior_keys != 0u) ? (uint32_t)((peer_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
		const uint64_t a2a_stride_bytes = (uint64_t)a2a_units * unit_bytes;
		const uint64_t prior_bytes = (uint64_t)local_kvh * prior_keys * slot_elems * sizeof(uint16_t);
		const uint64_t buf_cap_bytes = (uint64_t)degree * state->record_stride * sizeof(float);
		const uint64_t q_local_elems = (uint64_t)rows * rank_heads * G::kHeadDim;
		const uint64_t kv_cur_elems = (uint64_t)local_kvh * rows * slot_elems;
		const uint64_t q_cap_elems = (uint64_t)state->max_rows * S::kQuery;
		const bool use_local_prefill = prefill_unified && uniform_kvh && total_ctx >= rows &&
			(G::kHeadDim % 64u) == 0u && G::kValueDim == 128u &&
			q_local_elems + kv_cur_elems <= q_cap_elems &&
			(uint64_t)degree * a2a_stride_bytes <= buf_cap_bytes && prior_bytes <= buf_cap_bytes;
		if ( use_local_prefill )
		{
			const uint32_t local_tasks = rank_heads + 2u * KVH;
			const uint32_t prep_blocks = rows >= 128u ? 2u : (local_tasks + WARPS - 1u) / WARPS;
			uint16_t *kv_cur = state->query + q_local_elems;
			uint16_t *kv_prior = (uint16_t *)state->send;
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
			if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_attn_prep_store_local_256, dim3(prep_blocks, rows), MM_THREADS, 0u, stream,
				state->attn_gathered, step->positions, step->positions, step->sequence_of_row,
				FULL ? state->full_inv_freq : state->sliding_inv_freq, *view, state->query, kv_cur, rows, rank_heads, (uint32_t)KVH,
				(uint32_t)LOCAL_V, (uint32_t)Q_V, (uint32_t)K_V, (uint32_t)Kv::kSlotBytes, (float)G::kValueScale,
				q_first, kv_first, local_kvh) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
			if ( prior_keys != 0u )
			{
				if ( degree > 1u )
				{
					const uint32_t pack_blocks = (max_peer_keys + WARPS - 1u) / WARPS;
					if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_prior_kv_pack_256, dim3(pack_blocks, degree), MM_THREADS, 0u, stream,
						*view, step->sequence_of_row, win_begin, old_ctx, b0, max_peer_keys, (uint32_t)K_V, (uint32_t)Kv::kSlotBytes,
						rank_heads, group, local_kvh, a2a_stride_bytes, (uint8_t *)state->send) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->send, state->received);
					if ( status != SPARK_STATUS_OK )
						return status;
					if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_prior_kv_unpack_256, dim3(pack_blocks, degree), MM_THREADS, 0u, stream,
						view->shard.degree, view->shard.grain, (const uint8_t *)state->received, a2a_stride_bytes, win_begin, old_ctx, b0,
						max_peer_keys, prior_keys, local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				else
				{
					const uint32_t direct_blocks = (prior_keys + WARPS - 1u) / WARPS;
					if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_prior_kv_direct_256, dim3(direct_blocks, local_kvh), MM_THREADS, 0u, stream,
						*view, step->sequence_of_row, win_begin, prior_keys, (uint32_t)K_V, (uint32_t)Kv::kSlotBytes,
						kv_first, local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
			constexpr uint32_t Q_TILE = 64u;
			const uint32_t prefill_id = FULL ? (uint32_t)MIMO26SKL2_mimo_local_prefill_attn_128 : (uint32_t)MIMO26SKL2_mimo_local_prefill_attn_sinks_128;
			if ( Mimo26Skl2Launch(prefill_id, dim3(rank_heads, (rows + Q_TILE - 1u) / Q_TILE), 128u, 0u, stream,
				state->query, kv_prior, kv_cur, step->positions, FULL ? (const float *)0 : layer->sinks, rows, rank_heads, q_first, group,
				kv_first, win_begin, prior_keys, window, (float)G::kAttentionScale, state->merged) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
			const uint32_t prep_blocks = rows >= 32u ? 2u : (rows >= 8u ? 4u : (TASKS + WARPS - 1u) / WARPS);
			if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_attn_prep_store_256, dim3(prep_blocks, rows), MM_THREADS, 0u, stream,
				state->attn_gathered, step->positions, step->tree != 0u ? step->slots : step->positions, step->sequence_of_row,
				FULL ? state->full_inv_freq : state->sliding_inv_freq, *view, state->query, rows, (uint32_t)G::kHeads, (uint32_t)KVH,
				(uint32_t)LOCAL_V, (uint32_t)Q_V, (uint32_t)K_V, (uint32_t)Kv::kSlotBytes, (float)G::kValueScale) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
			bool fast_gqa = false;
			if constexpr ( !FULL && G::kHeadDim == 192u && G::kValueDim == 128u && (G::kHeads % KVH) == 0u && (G::kHeads % G::kTpDegree) == 0u &&
				((G::kHeads / KVH) == 8u || (G::kHeads / KVH) == 16u) )
			{
				if ( degree == G::kTpDegree )
				{
					constexpr uint32_t GRP = G::kHeads / KVH;
					constexpr uint32_t DEC_THREADS = GRP * 32u;
					if ( step->tree != 0u )
					{
						const uint32_t id = (GRP == 8u) ? (uint32_t)MIMO26SKL2_mimo_gqa_decode_g8_tree_256 : (uint32_t)MIMO26SKL2_mimo_gqa_decode_g16_tree_512;
						if ( Mimo26Skl2Launch(id, dim3(rows, KVH), DEC_THREADS, 0u, stream, *view, state->query, step->sequence_of_row,
							step->context_length, step->positions, (float)G::kAttentionScale, state->send, stride, rows, window,
							(uint32_t)KVH, (uint32_t)G::kHeads, rank_heads, (uint32_t)Kv::kSlotBytes,
							step->fork_positions, step->slot_offsets) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
					else
					{
						const uint32_t id = (GRP == 8u) ? (uint32_t)MIMO26SKL2_mimo_gqa_decode_g8_256 : (uint32_t)MIMO26SKL2_mimo_gqa_decode_g16_512;
						if ( Mimo26Skl2Launch(id, dim3(rows, KVH), DEC_THREADS, 0u, stream, *view, state->query, step->sequence_of_row,
							step->context_length, step->positions, (float)G::kAttentionScale, state->send, stride, rows, window,
							(uint32_t)KVH, (uint32_t)G::kHeads, rank_heads, (uint32_t)Kv::kSlotBytes) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
					fast_gqa = true;
				}
			}
			if ( !fast_gqa &&
				LmGqaShardPartialLaunch<Kv,LmKvShardView,KVH,G::kHeadDim,G::kValueDim>(*view, state->query, G::kHeads, step->sequence_of_row,
					step->context_length, step->positions, G::kAttentionScale, state->send, stride, rows, stream, (const uint32_t *)0, 0u, 1u,
					FULL ? 0u : G::kWindow, step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
					step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, state->send, state->received);
			if ( status != SPARK_STATUS_OK )
				return status;
			if constexpr ( G::kTpDegree > 1u && (G::kHeads % G::kTpDegree) == 0u &&
				((G::kHeads / G::kTpDegree) == 4u || (G::kHeads / G::kTpDegree) == 8u) && G::kValueDim == 128u )
			{
				constexpr uint32_t RH = G::kHeads / G::kTpDegree;
				const uint32_t mid = (RH == 4u) ? (uint32_t)MIMO26SKL2_mimo_gqa_shard_merge_h4_128 : (uint32_t)MIMO26SKL2_mimo_gqa_shard_merge_h8_256;
				if ( Mimo26Skl2Launch(mid, rows, RH * 32u, 0u, stream, state->received, stride, degree,
					state->tp_rank, state->merged, FULL ? (const float *)0 : layer->sinks) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( LmGqaShardMergeLaunch<G::kValueDim>(state->received, stride, degree, G::kHeads, state->tp_rank, state->merged, rows, stream,
					FULL ? (const float *)0 : layer->sinks) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( Bf16(layer->out, state->merged, state->partial, (float *)0, rows, S::kRankWidth, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<uint32_t MAX_M_TILES, uint32_t STAGES, bool ACTIVATION_PACKED, bool FUSED_GATE_UP>
	static int32_t Mxfp4Launch(const uint8_t *w1, const uint8_t *s1, const uint8_t *w3, const uint8_t *s3, const uint16_t *activation, uint16_t *output,
		const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t routes, uint32_t input_dim, uint32_t output_dim,
		uint32_t multiprocessors, SparkGpuStream stream)
	{
		constexpr uint32_t TILE_M = MAX_M_TILES * 16u;
		constexpr uint32_t TILE_N = FUSED_GATE_UP ? 64u : 128u;
		constexpr uint32_t shared = MimoMxfp4SharedBytes<MAX_M_TILES, STAGES>(G::kLocalExperts);
		const uint32_t sms = multiprocessors != 0u ? multiprocessors : 48u;
		uint32_t blocks = shared <= 49152u ? sms * 2u : sms;
		const uint64_t tile_bound = ((uint64_t)routes / TILE_M + G::kLocalExperts) * ((output_dim + TILE_N - 1u) / TILE_N);
		if ( tile_bound < blocks )
			blocks = (uint32_t)tile_bound;
		const uint32_t id = (MAX_M_TILES == 1u)
			? (FUSED_GATE_UP ? (uint32_t)MIMO26SKL2_mimo_mxfp4_experts_m1_w13_256 : (uint32_t)MIMO26SKL2_mimo_mxfp4_experts_m1_w2_256)
			: (FUSED_GATE_UP ? (uint32_t)MIMO26SKL2_mimo_mxfp4_experts_m4_w13_256 : (uint32_t)MIMO26SKL2_mimo_mxfp4_experts_m4_w2_256);
		return Mimo26Skl2Launch(id, blocks, 256u, shared, stream,
			w1, s1, w3, s3, activation, output, group_row_offset, route_source_token, (uint32_t)G::kLocalExperts, input_dim, output_dim) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}

	template<uint32_t MAX_M_TILES>
	static int32_t Mxfp4Pair(const State *state, const MimoLayer *layer, const uint16_t *normed, uint32_t routes, uint32_t sms, SparkGpuStream stream)
	{
		const int32_t st = Mxfp4Launch<MAX_M_TILES, 2u, false, true>(layer->moe_w1.weight, (const uint8_t *)layer->moe_w1.scale, layer->moe_w3.weight,
			(const uint8_t *)layer->moe_w3.scale, normed, state->expert_act, state->group_row_offset, state->route_source_token, routes,
			G::kHidden, G::kMoeInter, sms, stream);
		return st == LM_LAUNCH_OK ? Mxfp4Launch<MAX_M_TILES, 2u, true, false>(layer->moe_w2.weight, (const uint8_t *)layer->moe_w2.scale,
			(const uint8_t *)0, (const uint8_t *)0, state->expert_act, state->expert_out, state->group_row_offset, (const uint32_t *)0,
			routes, G::kMoeInter, G::kHidden, sms, stream) : st;
	}

	static SparkStatus Dense(State *state, const Frame &frame, const MimoLayer &entry)
	{
		const MimoLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		const uint32_t rows = step->rows;
		if ( Fp8(layer->ffn_gate_up, state->normed, state->gate_up, rows, G::kHidden, 2u * S::kDenseRows, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_dense_silu_mul_256, dim3(LmVecBlocks<MM_THREADS>(S::kDenseRows), rows), MM_THREADS, 0u, stream,
			state->gate_up, state->intermediate, (uint32_t)S::kDenseRows) != SPARK_GPU_SUCCESS ||
			Fp8(layer->ffn_down, state->intermediate, state->partial, rows, S::kDenseRows, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus ExpertRows(State *state, const MimoLayer *layer, const SparkStageRunnerStep *step, uint32_t first, uint32_t rows, SparkGpuStream stream)
	{
		const uint32_t routes = rows * G::kTopK, exact = RowExact(step);
		const uint16_t *normed = state->normed + (uint64_t)first * G::kHidden;
		uint16_t *partial_out = state->partial + (uint64_t)first * G::kHidden;
		if ( Bf16(layer->router, normed, (uint16_t *)0, state->router_logits, rows, G::kHidden, G::kExperts, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t tile_m = LmLaunchGroupedTileM(rows, G::kTopK, G::kLocalExperts + 1u);
		const uint32_t n_up = (G::kMoeInter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
		const uint32_t n_down = (G::kHidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
		if ( routes <= 32u )
		{
			const uint32_t rid = (G::kExperts <= 256u) ? (uint32_t)MIMO26SKL2_mimo_sigmoid_route_small_e256_256 : (uint32_t)MIMO26SKL2_mimo_sigmoid_route_small_e384_256;
			if ( Mimo26Skl2Launch(rid, 1u, MM_THREADS, 0u, stream, state->router_logits, layer->router_bias, rows, (uint32_t)G::kExperts,
				state->expert_first, (uint32_t)G::kLocalExperts, step->route_fault, state->route_expert, state->route_weight, state->route_global,
				state->group_row_offset, state->route_packed_row, state->route_source_token, tile_m, n_up, state->tile_prefix_up, n_down,
				state->tile_prefix_down) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			constexpr uint32_t WARPS = MM_THREADS / LM_WARP_LANES;
			const uint32_t tid = (G::kExperts <= 256u) ? (uint32_t)MIMO26SKL2_mimo_sigmoid_topk_local_e256_256 : (uint32_t)MIMO26SKL2_mimo_sigmoid_topk_local_e384_256;
			if ( Mimo26Skl2Launch(tid, (rows + WARPS - 1u) / WARPS, MM_THREADS, 0u, stream, state->router_logits, layer->router_bias, rows,
				(uint32_t)G::kExperts, state->expert_first, (uint32_t)G::kLocalExperts, step->route_fault, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS ||
				Mimo26Skl2Launch(MIMO26SKL2_mimo_route_build_packed_256, 1u, MM_THREADS, 0u, stream, state->route_expert, routes, (uint32_t)G::kTopK,
				(uint32_t)G::kLocalExperts, state->group_row_offset, state->route_packed_row, state->route_source_token, state->route_global,
				tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const bool prefill_unified = PrefillUnified(step);
		const uint32_t expected_local = (uint32_t)(((uint64_t)routes * G::kLocalExperts + G::kExperts - 1u) / G::kExperts);
		if ( !prefill_unified && (exact != 0u || rows <= 64u || expected_local <= 4u * G::kLocalExperts) )
		{
			const uint32_t sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
			const uint32_t persistent_blocks = sms * 4u;
			if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_moe_fast_w1w3_silu_128, persistent_blocks, 128u, 0u, stream,
				layer->moe_w1.weight, (const uint8_t *)layer->moe_w1.scale, layer->moe_w3.weight, (const uint8_t *)layer->moe_w3.scale,
				normed, state->route_source_token, state->group_row_offset, state->expert_act, rows,
				(uint32_t)G::kHidden, (uint32_t)G::kMoeInter, (uint32_t)G::kLocalExperts) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( rows == 1u )
			{
				const uint32_t dn_blocks = (G::kHidden + 15u) / 16u;
				if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_moe_small_w2_finalize_128, dim3(dn_blocks, 1u), 128u, 0u, stream,
					layer->moe_w2.weight, (const uint8_t *)layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert,
					state->route_weight, partial_out, (uint32_t)G::kMoeInter, (uint32_t)G::kHidden, (uint32_t)G::kLocalExperts, (uint32_t)G::kTopK) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else
			{
				if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_moe_fast_w2_128, persistent_blocks, 128u, 0u, stream,
					layer->moe_w2.weight, (const uint8_t *)layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out,
					(uint32_t)G::kMoeInter, (uint32_t)G::kHidden, (uint32_t)G::kLocalExperts) != SPARK_GPU_SUCCESS ||
					Mimo26Skl2Launch(MIMO26SKL2_mimo_moe_weighted_finalize_256, dim3(LmVecBlocks<MM_THREADS>(G::kHidden), rows), MM_THREADS, 0u, stream,
					state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, partial_out, (uint32_t)G::kTopK,
					(uint32_t)G::kLocalExperts, (uint32_t)G::kHidden) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			return CudaStageLaunched();
		}
		if constexpr ( (G::kHidden % 512u) == 0u && (G::kMoeInter % 512u) == 0u )
		{
			if ( exact == 0u && (prefill_unified || rows >= 32u) )
			{
				const uint32_t mean_rows = (expected_local + G::kLocalExperts - 1u) / G::kLocalExperts;
				const int32_t st_dn = mean_rows > 40u ? Mxfp4Pair<4u>(state, layer, normed, routes, step->multiprocessors, stream) :
					Mxfp4Pair<1u>(state, layer, normed, routes, step->multiprocessors, stream);
				if ( st_dn != LM_LAUNCH_OK ||
					Mimo26Skl2Launch(MIMO26SKL2_mimo_moe_weighted_finalize_256, dim3(LmVecBlocks<MM_THREADS>(G::kHidden), rows), MM_THREADS, 0u, stream,
					state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, partial_out, (uint32_t)G::kTopK,
					(uint32_t)G::kLocalExperts, (uint32_t)G::kHidden) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				return CudaStageLaunched();
			}
		}
		const LmLocalExpertRoutes expert_routes = CudaStageBuildExpertRoutes<LmLocalExpertRoutes>(state, rows, G::kTopK, G::kLocalExperts, step->multiprocessors);
		if ( ExpertProjection(expert_routes, layer->moe_w1, normed, state->expert_gate, 0u, G::kHidden, G::kMoeInter, step, stream) != LM_LAUNCH_OK ||
			ExpertProjection(expert_routes, layer->moe_w3, normed, state->expert_up, 0u, G::kHidden, G::kMoeInter, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( Mimo26Skl2Launch(MIMO26SKL2_mimo_moe_silu_packed_256, dim3(LmVecBlocks<MM_THREADS>(G::kMoeInter), routes), MM_THREADS, 0u, stream,
			state->expert_gate, state->expert_up, state->group_row_offset, (uint32_t)G::kLocalExperts, state->expert_act, (uint32_t)G::kMoeInter) != SPARK_GPU_SUCCESS ||
			ExpertProjection(expert_routes, layer->moe_w2, state->expert_act, state->expert_out, 1u, G::kMoeInter, G::kHidden, step, stream) != LM_LAUNCH_OK ||
			Mimo26Skl2Launch(MIMO26SKL2_mimo_moe_weighted_finalize_256, dim3(LmVecBlocks<MM_THREADS>(G::kHidden), rows), MM_THREADS, 0u, stream,
			state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, partial_out, (uint32_t)G::kTopK,
			(uint32_t)G::kLocalExperts, (uint32_t)G::kHidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}

	static SparkStatus Experts(State *state, const Frame &frame, const MimoLayer &entry)
	{
		return ExpertRows(state, &entry, frame.step, 0u, frame.step->rows, frame.stream);
	}

	static SparkStatus Begin(State *state, const SparkStageRunnerStep *step, void *stream, Frame *frame)
	{
		const SparkStatus status = CudaStageCheckTreeBegin(step);
		return status != SPARK_STATUS_OK ? status : CudaStage<MimoModel>::Begin(state, step, stream, frame);
	}

	static SparkStatus KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
	{
		State *state = (State *)model;
		SparkGpuStream stream = (SparkGpuStream)stream_void;
		const SparkStatus status = CudaStageKeepRowsCheck(state, step, kept);
		if ( status != SPARK_STATUS_OK || step->tree == 0u )
			return status;
		CudaStageKeepMoveViews<typename S::SlidingKv, MM_THREADS>(state, state->sliding_views, S::kSlidingLayers, S::kSlidingKey + S::kSlidingValue, step->rows, step, kept, stream);
		CudaStageKeepMoveViews<typename S::FullKv, MM_THREADS>(state, state->full_views, G::kFullLayers, S::kFullKey + S::kFullValue, step->rows, step, kept, stream);
		return CudaStageLaunched();
	}

	static SparkStatus Residual(State *state, uint16_t *hidden, uint32_t rows, SparkGpuStream stream)
	{
		if ( Mimo26Skl2Launch(MIMO26SKL2_add_elements_pdl_exact_bf16x8, LmVecBlocks<MM_THREADS>((uint64_t)rows * G::kHidden), MM_THREADS, 0u, stream,
			hidden, state->partial, (uint64_t)rows * G::kHidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}

	static SparkStatus RmsNorm(State *state, const Frame &frame, const uint16_t *weight) { Norm(frame.step->hidden_bf16, weight, state->normed, frame.step->rows, frame.stream); return CudaStageLaunched(); }
	static SparkStatus AddRmsNorm(State *state, const Frame &frame, const uint16_t *weight)
	{
		if ( Mimo26Skl2Launch(MIMO26SKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8, frame.step->rows, MM_THREADS, 0u, frame.stream,
			frame.step->hidden_bf16, state->partial, weight, frame.step->hidden_bf16, state->normed,
			(uint32_t)G::kHidden, (uint32_t)G::kHidden, (float)G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}
	static SparkStatus AllReduce(State *state, const Frame &frame) { return CudaStageAllReduceSum(state, frame.stream, state->partial, frame.step->rows); }
	static SparkStatus AddResidual(State *state, const Frame &frame) { return Residual(state, frame.step->hidden_bf16, frame.step->rows, frame.stream); }

	static uint64_t Plan(State *state, uint8_t *base, uint32_t lane)
	{
		const uint64_t rows = state->max_rows, width = rows * G::kHidden * sizeof(uint16_t), routes = rows * G::kTopK;
		const uint64_t groups = G::kLocalExperts + 2u;
		const CudaStageSlice plan[] =
		{
			{ (void **)&state->normed, width },
			{ (void **)&state->partial, width },
			{ (void **)&state->attn_local, rows * (S::kMaxFused / state->tp_degree) * sizeof(uint16_t) },
			{ (void **)&state->attn_gathered, rows * S::kMaxFused * sizeof(uint16_t) },
			{ (void **)&state->query, rows * S::kQuery * sizeof(uint16_t) },
			{ (void **)&state->send, (uint64_t)state->tp_degree * state->record_stride * sizeof(float) },
			{ (void **)&state->received, (uint64_t)state->tp_degree * state->record_stride * sizeof(float) },
			{ (void **)&state->merged, rows * S::kRankWidth * sizeof(uint16_t) },
			{ (void **)&state->gate_up, rows * 2u * S::kDenseRows * sizeof(uint16_t) },
			{ (void **)&state->intermediate, rows * S::kDenseRows * sizeof(uint16_t) },
			{ (void **)&state->sliding_inv_freq, lane == 0u ? (G::kRopeDim / 2u) * sizeof(float) : 0u },
			{ (void **)&state->full_inv_freq, lane == 0u ? (G::kRopeDim / 2u) * sizeof(float) : 0u },
			{ (void **)&state->router_logits, rows * G::kExperts * sizeof(float) },
			{ (void **)&state->route_expert, routes * sizeof(uint32_t) },
			{ (void **)&state->route_global, routes * sizeof(uint32_t) },
			{ (void **)&state->route_weight, routes * sizeof(float) },
			{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) },
			{ (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
			{ (void **)&state->route_source_token, routes * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) },
			{ (void **)&state->expert_gate, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_up, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_act, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_out, routes * G::kHidden * sizeof(uint16_t) },
			{ (void **)&state->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
		};
		return CudaStagePlace(plan, base);
	}

	static SparkStatus Shape(State *state)
	{
		state->record_stride = CudaStageRecordStride(state->max_rows, LmGqaShardRecordFloats(G::kHeads, G::kValueDim, state->tp_degree), G::kHidden);
		return SPARK_STATUS_OK;
	}

	static uint32_t Accepts(const SparkStageRunnerConfiguration *configuration) { return configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u; }

	static SparkStatus Prepare(State *state, const SparkStageRunnerConfiguration *configuration)
	{
		uint32_t pattern_full = 0u;
		(void)state;
		(void)configuration;
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
			pattern_full += G::FullLayer(index) ? 1u : 0u;
		if ( pattern_full != G::kFullLayers || !G::FullLayer(0u) )
		{
			fprintf(stderr, "%s: the layer pattern has %u full layers, the geometry declares %u\n", G::Tag(), pattern_full, G::kFullLayers);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus Config(State *state, const SparkStageRunnerConfiguration *configuration)
	{
		const uint32_t expected_first = configuration->tp_rank * G::kLocalExperts;
		const CudaStagePackCheck checks[] =
		{
			{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", G::kHidden }, { "layers", G::kLayers },
			{ "full_layers", G::kFullLayers }, { "vocab_rows", G::kVocab / configuration->tp_degree }, { "ffn_rows", S::kDenseRows },
			{ "sliding_window", G::kWindow }, { "experts", G::kExperts }, { "local_experts", G::kLocalExperts }, { "expert_first", expected_first },
			{ "top_k", G::kTopK }
		};
		const SparkStatus status = CudaStagePackExpect(G::Tag(), &state->pack, checks);
		if ( status == SPARK_STATUS_OK )
			state->expert_first = expected_first;
		return status;
	}

	static SparkStatus Head(State *state, SparkStageRunnerModelGeometry *geometry)
	{
		geometry->tree_verify = 1u;
		return CudaStage<MimoModel>::HeadCheck(state, geometry, false, false, true);
	}

	static void AddFp8(CudaStageTensors *tensors, const char *name, uint32_t rows, uint32_t columns, MimoScaled *field)
	{
		tensors->AddFp8Block(name, rows, columns, MM_FP8_GROUP, &field->weight, &field->scale, rows);
	}

	static void AddExperts(CudaStageTensors *tensors, const char *name, MimoScaled *field, uint32_t rows, uint32_t columns)
	{
		tensors->Add(name, "mxfp4_e2m1", SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, (uint64_t)G::kLocalExperts * rows, columns), &field->weight,
			G::kLocalExperts);
		tensors->AddScaled(name, ".scale", "e8m0", SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, G::kLocalExperts, rows, columns), &field->scale,
			G::kLocalExperts);
	}

	static SparkStatus LayerTensors(State *state, uint32_t index, CudaStageTensors *tensors)
	{
		MimoLayer *layer = &state->layers[index];
		const uint32_t full = G::FullLayer(index) ? 1u : 0u;
		const uint32_t qkv_rows = (full != 0u ? S::kFullFused : S::kSlidingFused) / G::kTpDegree;
		tensors->Add("input_norm", "bf16", (uint64_t)G::kHidden * sizeof(uint16_t), &layer->input_norm);
		tensors->Add("post_attn_norm", "bf16", (uint64_t)G::kHidden * sizeof(uint16_t), &layer->post_attn_norm);
		AddFp8(tensors, "attn_qkv", qkv_rows, G::kHidden, &layer->qkv);
		tensors->Add("attn_out", "bf16", (uint64_t)G::kHidden * S::kRankWidth * sizeof(uint16_t), &layer->out, G::kHidden);
		if ( full == 0u )
			tensors->Add("sinks", "f32", (uint64_t)G::kHeads * sizeof(float), &layer->sinks, G::kHeads);
		else
		{
			char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
			SparkNamedPackEntry entry;
			snprintf(key, sizeof(key), "layers.%u.sinks", index);
			if ( SparkNamedPackEntryLoad(&state->pack, key, &entry) == SPARK_STATUS_OK )
			{
				fprintf(stderr, "%s: layer %u is a full-attention layer in the model but the pack gives it sinks\n", G::Tag(), index);
				SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
			}
		}
		if ( index < G::kDenseLayers )
		{
			AddFp8(tensors, "ffn_gate_up", 2u * S::kDenseRows, G::kHidden, &layer->ffn_gate_up);
			AddFp8(tensors, "ffn_down", G::kHidden, S::kDenseRows, &layer->ffn_down);
		}
		else
		{
			tensors->Add("router", "bf16", (uint64_t)G::kExperts * G::kHidden * sizeof(uint16_t), &layer->router, G::kExperts);
			tensors->Add("router_bias", "f32", (uint64_t)G::kExperts * sizeof(float), &layer->router_bias, G::kExperts);
			AddExperts(tensors, "moe_w1", &layer->moe_w1, G::kMoeInter, G::kHidden);
			AddExperts(tensors, "moe_w3", &layer->moe_w3, G::kMoeInter, G::kHidden);
			AddExperts(tensors, "moe_w2", &layer->moe_w2, G::kHidden, G::kMoeInter);
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus BindRefusal(SparkStatus status) { SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR); }

	static SparkStatus Arrange(State *state)
	{
		uint32_t sliding = 0u, full = 0u;
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
		{
			MimoLayer *layer = &state->layers[index];
			layer->full = G::FullLayer(index) ? 1u : 0u;
			layer->kv_index = layer->full != 0u ? full++ : sliding++;
		}
		if ( full != G::kFullLayers || sliding != S::kSlidingLayers )
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Upload(State *state)
	{
		float inv_freq[2][G::kRopeDim / 2u];
		for ( uint32_t pair = 0u; pair < G::kRopeDim / 2u; ++pair )
		{
			const float exponent = (float)(2u * pair) / (float)G::kRopeDim;
			inv_freq[0][pair] = 1.0f / (float)pow((double)G::kSlidingTheta, (double)exponent);
			inv_freq[1][pair] = 1.0f / (float)pow((double)G::kFullTheta, (double)exponent);
		}
		if ( SparkGpuMemcpy(state->sliding_inv_freq, inv_freq[0], sizeof(inv_freq[0]), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(state->full_inv_freq, inv_freq[1], sizeof(inv_freq[1]), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return SPARK_STATUS_OK;
	}

	static uint32_t ReportFields(const State *state, CudaStageReportField *fields)
	{
		const CudaStageReportField report[] =
		{
			{ "arena_bytes", state->arena_bytes }, { "slots", state->slots }, { "rows", state->max_rows }, { "expert_first", state->expert_first },
			{ "record_stride", state->record_stride }
		};
		return CudaStageReportOut(fields, report);
	}
};
