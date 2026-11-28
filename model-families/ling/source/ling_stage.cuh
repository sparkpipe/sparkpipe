#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "runtime/launch.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/runner/stage_model_cuda.cuh"
#include "inference/kernels/attn.cuh"
#include "inference/kernels/attn_shard.cuh"
#include "inference/kernels/attn_shard_prefill.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/formats/fp8.cuh"
#include "inference/kernels/gqa_shard.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/linear_attn.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/project_chain.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk.cuh"
#include "inference/kernels/topk_group.cuh"
#include "inference/kernels/weight_prefetch.cuh"
#include "runtime/gemm.cuh"

#include "sparkpipe/spark_ling_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_ling_embedded.h"

#define LG_THREADS 256u
#define LG_FP8_BLOCK 128u
#define LG_PREFILL_MAX_SEQS 64u

struct LingSkl2BundleTag {};

template<typename... Args>
static inline SparkGpuError LingSkl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<LingSkl2BundleTag>(kLingSkl2Cubin, sizeof(kLingSkl2Cubin), (const char *)kLingSkl2Manifest,
		sizeof(kLingSkl2Manifest) - 1u, kLingSkl2Names, (uint32_t)LINGSKL2_COUNT, id, grid, block, shared, stream, args...);
}

static inline uint32_t LingTileShift(uint32_t tile_m) { return tile_m == 64u ? 6u : (tile_m == 32u ? 5u : 4u); }
static inline uint32_t LingPersistentBlocks(uint32_t sms, uint32_t sh) { return sh <= 49152u ? sms * 2u : sms; }

typedef struct LingGqaPrefillSeqPlan
{
	uint32_t count;
	uint32_t total_prior;
	uint32_t total_peer;
	uint32_t seq_id[LG_PREFILL_MAX_SEQS];
	uint32_t row_begin[LG_PREFILL_MAX_SEQS];
	uint32_t row_len[LG_PREFILL_MAX_SEQS];
	uint32_t old_ctx[LG_PREFILL_MAX_SEQS];
	uint32_t prior_off[LG_PREFILL_MAX_SEQS];
	uint32_t peer_off[LG_PREFILL_MAX_SEQS];
	uint32_t peer_keys[LG_PREFILL_MAX_SEQS];
	uint32_t ctx_off[LG_PREFILL_MAX_SEQS];
} LingGqaPrefillSeqPlan;

typedef struct LingMultiDensePlan
{
	uint32_t count;
	uint32_t tile_prefix[4];
	const uint16_t *weight[3];
	uint16_t *out_bf16[3];
	float *out_f32[3];
	uint32_t out_dim[3];
} LingMultiDensePlan;

static_assert(sizeof(LingMultiDensePlan) == 112u && alignof(LingMultiDensePlan) == 8u &&
	offsetof(LingMultiDensePlan, weight) == 24u && offsetof(LingMultiDensePlan, out_bf16) == 48u &&
	offsetof(LingMultiDensePlan, out_f32) == 72u && offsetof(LingMultiDensePlan, out_dim) == 96u,
	"LingMultiDensePlan matches skl2 blob[112, 8] ABI");

template<class G>
struct LingShape : LingLayout<G>
{
	static constexpr uint32_t kRecord = LM_LATENT_SHARD_RECORD_FLOATS(G::kLatent);
	using Kv = LmKvGeometry<LingLayout<G>::kSlot * 2u, G::kPageSlots, true>;
	static_assert(LingLayout<G>::kMlaRankHeads * LingLayout<G>::kSlot <= G::kHidden, "a rank's packed queries fit one collective row");
	static_assert(!LingLayout<G>::kGqa || (G::kMlaHeads == 0u && G::kGqaHeads % G::kTpDegree == 0u && LingLayout<G>::kGqaFused % G::kTpDegree == 0u &&
		LingLayout<G>::kGqaRankFused <= G::kHidden && LingLayout<G>::kGqaRankWidth % (G::kGqaHeadDim != 0u ? G::kGqaHeadDim : 1u) == 0u),
		"a GQA rank owns whole query heads and its fused rows fit one collective row");
	static_assert(G::kKdaRank % 64u == 0u, "the low-rank decay and gate projections stream in 64-column steps");
	static_assert(G::kQLora % 64u == 0u, "the query LoRA projection aligns with streaming widths");
};

typedef struct LingWeight
{
	const void *weight;
	const float *scale;
} LingWeight;

typedef struct LingLayer
{
	const float *input_norm;
	const float *post_norm;
	LingWeight kda_qkv;
	LingWeight kda_f_a;
	LingWeight kda_f;
	LingWeight kda_g_a;
	LingWeight kda_g;
	const uint16_t *kda_beta;
	const uint16_t *kda_conv;
	const float *kda_a_log;
	const float *kda_dt_bias;
	const uint16_t *kda_norm;
	LingWeight kda_out;
	LingWeight mla_q;
	LingWeight mla_q_a;
	const float *mla_q_norm;
	LingWeight mla_q_b;
	LingWeight mla_kv_a;
	const float *mla_kv_norm;
	const uint16_t *mla_uk;
	const uint16_t *mla_uv;
	const uint16_t *mla_gate;
	LingWeight mla_out;
	const uint16_t *gqa_qkv;
	const uint16_t *gqa_gate;
	const uint16_t *gqa_out;
	LingWeight ffn_gate_up;
	LingWeight ffn_down;
	const uint16_t *router;
	const float *expert_bias;
	LingWeight moe_w1;
	LingWeight moe_w3;
	LingWeight moe_w2;
	const uint16_t *shared_gate_up;
	const uint16_t *shared_down;
	uint32_t recurrent_index;
	uint32_t kv_index;
} LingLayer;

template<class G>
struct LingState : CudaStagePackState
{
	uint32_t ffn_rows;
	uint32_t expert_first;
	uint64_t partial_stride;
	uint64_t kda_state_bytes;
	uint64_t kda_window_bytes;
	LingLayer layers[G::kLayers];
	uint16_t *normed;
	uint16_t *partial;
	uint16_t *qkv;
	uint16_t *kda_low_f;
	uint16_t *kda_low_g;
	uint16_t *decay_logit;
	uint16_t *kda_gate;
	uint16_t *beta;
	uint16_t *query;
	uint16_t *key;
	uint16_t *value;
	float *retention;
	float *write_gate;
	uint16_t *kda_mixed;
	uint16_t *replay_qkv;
	float *replay_retention;
	float *replay_write_gate;
	float *kda_snapshots;
	uint16_t *mla_q_resid;
	uint16_t *mla_q;
	uint16_t *mla_latent_query;
	uint16_t *mla_query;
	uint16_t *mla_kv;
	uint16_t *mla_gathered;
	float *attn_send;
	float *attn_received;
	uint16_t *mla_latent;
	uint16_t *mla_value;
	uint16_t *mla_gate;
	uint16_t *gqa_local;
	uint16_t *gqa_gathered;
	uint16_t *gqa_full;
	uint16_t *gqa_query;
	uint16_t *gqa_slot;
	uint16_t *gqa_gate;
	uint16_t *gqa_merged;
	uint16_t *gate_up;
	uint16_t *intermediate;
	float *router_logits;
	uint32_t *route_expert;
	uint32_t *route_global;
	float *route_weight;
	uint32_t *group_row_offset;
	uint32_t *route_packed_row;
	uint32_t *route_source_token;
	uint32_t *tile_prefix_up;
	uint32_t *tile_prefix_down;
	uint32_t *active_experts;
	float *packed_weight;
	uint16_t *expert_gate;
	uint16_t *expert_up;
	uint16_t *expert_act;
	uint16_t *expert_out;
	uint16_t *shared_gate_up;
	uint16_t *shared_act;
	uint16_t *shared_out;
	uint8_t *kda_state;
	uint16_t *kda_window;
	uint32_t *gather_seq;
	uint32_t *gather_offset;
	uint32_t *gather_prior_ctx;
	uint32_t *gather_total_ctx;
	LmKvShardView kv_views[LingShape<G>::kAttnLayers];
};

static inline SparkStatus LingLaunchStagedGateOut(const uint16_t *primary, const uint16_t *gate, const uint16_t *norm_w,
	const void *out_w, const float *out_s, uint16_t *output, uint32_t rows, uint32_t k_dim, uint32_t n_dim, uint32_t mode, float eps, SparkGpuStream stream)
{
	const bool is_fp8 = out_s != 0;
	const uint32_t chunks = is_fp8 ? (k_dim >> 4u) : (k_dim >> 3u);
	const uint32_t lanes = is_fp8 ? (chunks >= 32u ? 32u : 16u) : 32u;
	uint32_t id = LINGSKL2_ling_staged_gate_out_bf16_l32_r1;
	uint32_t rg = 1u, cpg = 2u;
	if ( is_fp8 )
	{
		rg = rows == 1u ? 1u : 4u;
		id = lanes == 16u ? (rg == 1u ? LINGSKL2_ling_staged_gate_out_fp8_l16_r1 : LINGSKL2_ling_staged_gate_out_fp8_l16_r4) :
			(rg == 1u ? LINGSKL2_ling_staged_gate_out_fp8_l32_r1 : LINGSKL2_ling_staged_gate_out_fp8_l32_r4);
	}
	else if ( rows == 1u )
		id = LINGSKL2_ling_staged_gate_out_bf16_l32_r1;
	else if ( rows <= 4u )
	{
		rg = 4u;
		id = LINGSKL2_ling_staged_gate_out_bf16_l32_r4;
	}
	else
	{
		rg = 8u;
		cpg = 1u;
		id = LINGSKL2_ling_staged_gate_out_bf16_l32_r8;
	}
	const uint32_t cols = (LG_THREADS / lanes) * cpg;
	return LingSkl2Launch(id, dim3((n_dim + cols - 1u) / cols, (rows + rg - 1u) / rg), LG_THREADS, 0u, stream,
		primary, gate, norm_w, out_w, out_s, output, rows, k_dim, n_dim, mode, eps) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

template<class G>
struct LingModel : CudaStage<LingModel<G>>
{
	using S = LingShape<G>;
	using State = LingState<G>;
	using Layer = LingLayer;
	using Schedule = LingSchedule<G, LingModel>;
	using Kv = CudaStageKv<CudaStageKvViews<typename S::Kv, &State::kv_views, 0u, S::kAttnLayers>>;
	using LaneShared = CudaStageFields<&State::kda_state, &State::kda_window, &State::kv_error>;

	static constexpr bool kLanes = true;
	static constexpr bool kKeepRows = G::kVerifyRows != 0u;
	static constexpr uint32_t kTpDegree = G::kTpDegree;
	static constexpr uint32_t kHidden = G::kHidden;
	static constexpr uint32_t kVocab = G::kVocab;
	static constexpr uint32_t kLayers = G::kLayers;
	static constexpr float kEpsilon = G::kNormEpsilon;
	static constexpr uint32_t kPackAlignment = LG_PACK_ALIGNMENT;

	struct Frame
	{
		const SparkStageRunnerStep *step;
		SparkGpuStream stream;
	};

	static const char *Tag(void) { return G::Tag(); }
	static const char *ReportTag(void) { return G::ReportTag(); }
	static const char *WeightdModel(void) { return G::Name(); }
	static bool PrefillWave(const SparkStageRunnerStep *step)
	{
		return step->commit != 0u && step->last_rows_only != 0u && step->tree == 0u;
	}
	static bool PrefillUnified(const SparkStageRunnerStep *step)
	{
		return PrefillWave(step) && step->sequences == 1u;
	}

	static LmScaleTensor ScaleOf(const LingWeight &weight, uint32_t groups, uint32_t rows, uint32_t input_dimension)
	{
		return weight.scale != 0 ? LmScaleTensorBuild(weight.scale, LM_SCALE_ENCODING_F32, groups, rows, input_dimension, 1u, LG_FP8_BLOCK) : LmScaleTensorNone();
	}

	static int32_t Linear(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32, uint32_t rows,
		uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
			LmWeightPrefetchNote(stream, weight, (uint64_t)output_dimension * input_dimension * sizeof(uint16_t));
		if ( exact == 0u && (prefill_wave || rows > LM_SKINNY_ROWS_WIDE) && output_dimension <= 8u && destination_f32 == 0 && input_dimension == G::kHidden )
		{
			return LingSkl2Launch(LINGSKL2_ling_small_n_proj_128, rows, 128u, 0u, stream,
				weight, source, destination, rows, input_dimension, output_dimension) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		if ( prefill_wave )
			return LmStreamGemmDense<LmBf16Format>(weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension,
				output_dimension, 0u, 0u, step->multiprocessors, stream);
		return LmDenseRows<LmBf16Format>(weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension, output_dimension,
			exact, step->multiprocessors, stream);
	}

	static int32_t Linear(const uint16_t *weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
		uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		return Linear(weight, source, destination, (float *)0, rows, input_dimension, output_dimension, step, stream);
	}

	static int32_t Linear(const LingWeight &weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
		uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		if ( weight.scale != 0 )
		{
			if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
				LmWeightPrefetchNote(stream, weight.weight, (uint64_t)output_dimension * input_dimension);
			if ( prefill_wave )
				return LmStreamGemmDense<LmFp8>(weight.weight, ScaleOf(weight, 1u, output_dimension, input_dimension), source, destination, (float *)0,
					rows, input_dimension, output_dimension, 0u, 0u, step->multiprocessors, stream);
			return LmDenseRows<LmFp8>(weight.weight, ScaleOf(weight, 1u, output_dimension, input_dimension), source, destination, (float *)0, rows,
				input_dimension, output_dimension, exact, step->multiprocessors, stream);
		}
		if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
			LmWeightPrefetchNote(stream, weight.weight, (uint64_t)output_dimension * input_dimension * sizeof(uint16_t));
		if ( prefill_wave )
			return LmStreamGemmDense<LmBf16Format>(weight.weight, LmScaleTensorNone(), source, destination, (float *)0, rows, input_dimension,
				output_dimension, 0u, 0u, step->multiprocessors, stream);
		return LmDenseRows<LmBf16Format>(weight.weight, LmScaleTensorNone(), source, destination, (float *)0, rows, input_dimension,
			output_dimension, exact, step->multiprocessors, stream);
	}

	template<uint32_t TM, uint32_t TN>
	static int32_t LaunchMultiDenseTile(const LingMultiDensePlan &plan, const uint16_t *source, uint32_t rows, uint32_t K, uint32_t sms, SparkGpuStream stream)
	{
		constexpr uint32_t sh = 3u * (TM + TN) * 128u;
		constexpr uint32_t id = (TM == 64u && TN == 128u) ? LINGSKL2_ling_multi_dense_mma_64x128 :
			(TM == 64u ? LINGSKL2_ling_multi_dense_mma_64x64 : LINGSKL2_ling_multi_dense_mma_32x64);
		return LingSkl2Launch(id, LingPersistentBlocks(sms, sh), 256u, sh, stream, plan, source, rows, K) == SPARK_GPU_SUCCESS ?
			LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}

	static int32_t LaunchMultiDenseBf16(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *source, uint32_t rows,
		uint32_t K, uint32_t sms, SparkGpuStream stream)
	{
		if ( count < 2u || count > 3u || (K & 63u) != 0u )
			return LM_LAUNCH_ERR_SHAPE;
		uint32_t n128 = 0u;
		for ( uint32_t i = 0u; i < count; ++i )
		{
			if ( targets[i].output_dimension <= 8u || (targets[i].output_dimension & 1u) != 0u )
				return LM_LAUNCH_ERR_SHAPE;
			n128 += (targets[i].output_dimension + 127u) / 128u;
		}
		const bool use_128 = rows >= 256u && ((rows + 63u) / 64u) * n128 >= sms;
		const uint32_t tile_n = use_128 ? 128u : 64u;
		LingMultiDensePlan plan;
		memset(&plan, 0, sizeof(plan));
		plan.count = count;
		for ( uint32_t i = 0u; i < count; ++i )
		{
			plan.weight[i] = (const uint16_t *)targets[i].weight;
			plan.out_bf16[i] = targets[i].output_bf16;
			plan.out_f32[i] = targets[i].output_f32;
			plan.out_dim[i] = targets[i].output_dimension;
			plan.tile_prefix[i + 1u] = plan.tile_prefix[i] + (targets[i].output_dimension + tile_n - 1u) / tile_n;
		}
		if ( use_128 ) return LaunchMultiDenseTile<64u, 128u>(plan, source, rows, K, sms, stream);
		return rows <= 32u ? LaunchMultiDenseTile<32u, 64u>(plan, source, rows, K, sms, stream) : LaunchMultiDenseTile<64u, 64u>(plan, source, rows, K, sms, stream);
	}

	static int32_t LinearMulti(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *source, uint32_t rows, uint32_t input_dimension,
		const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		if ( !prefill_wave && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
			return LmSkinnyDenseMulti<LmBf16Format>(targets, count, source, rows, input_dimension, stream, exact);
		if ( (prefill_wave || exact == 0u) && rows >= 32u && (input_dimension & 63u) == 0u )
		{
			LmSkinnyDenseTarget big[3];
			uint32_t small_idx[4];
			uint32_t big_count = 0u, small_count = 0u;
			bool can_fuse = true;
			for ( uint32_t i = 0u; i < count; ++i )
			{
				if ( targets[i].output_dimension <= 8u && targets[i].output_f32 == 0 && input_dimension == G::kHidden && small_count < 4u )
					small_idx[small_count++] = i;
				else if ( big_count < 3u )
					big[big_count++] = targets[i];
				else
					can_fuse = false;
			}
			if ( can_fuse && big_count >= 2u )
			{
				const int32_t st = LaunchMultiDenseBf16(big, big_count, source, rows, input_dimension, step->multiprocessors, stream);
				if ( st == LM_LAUNCH_OK )
				{
					for ( uint32_t s = 0u; s < small_count; ++s )
					{
						const LmSkinnyDenseTarget &t = targets[small_idx[s]];
						if ( Linear((const uint16_t *)t.weight, source, t.output_bf16, t.output_f32, rows, input_dimension,
								t.output_dimension, step, stream) != LM_LAUNCH_OK )
							SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
					}
					return LM_LAUNCH_OK;
				}
				if ( st != LM_LAUNCH_ERR_SHAPE )
					return st;
			}
		}
		for ( uint32_t index = 0u; index < count; ++index )
			if ( Linear((const uint16_t *)targets[index].weight, source, targets[index].output_bf16, targets[index].output_f32, rows, input_dimension,
					targets[index].output_dimension, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}

	static int32_t LinearMultiFp8(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *source, uint32_t rows, uint32_t input_dimension,
		const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		if ( !prefill_wave && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
		{
			const int32_t status = LmSkinnyDenseMulti<LmFp8>(targets, count, source, rows, input_dimension, stream, exact);
			if ( status != LM_LAUNCH_ERR_SHAPE )
				return status;
		}
		for ( uint32_t index = 0u; index < count; ++index )
		{
			if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
				LmWeightPrefetchNote(stream, targets[index].weight, (uint64_t)targets[index].output_dimension * input_dimension);
			const int32_t st = prefill_wave ?
				LmStreamGemmDense<LmFp8>(targets[index].weight, targets[index].scale, source, targets[index].output_bf16, targets[index].output_f32, rows,
					input_dimension, targets[index].output_dimension, 0u, 0u, step->multiprocessors, stream) :
				LmDenseRows<LmFp8>(targets[index].weight, targets[index].scale, source, targets[index].output_bf16, targets[index].output_f32, rows,
					input_dimension, targets[index].output_dimension, exact, step->multiprocessors, stream);
			if ( st != LM_LAUNCH_OK )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		return LM_LAUNCH_OK;
	}

	template<class Format>
	static int32_t ExpertProjectionFormat(const LmLocalExpertRoutes &routes, const LingWeight &weight, const uint16_t *source, uint16_t *destination,
		uint32_t down, uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, SparkGpuStream stream, bool force_stream = false)
	{
		const LmScaleTensor scale = ScaleOf(weight, G::kLocalExperts, output_dimension, input_dimension);
		if ( exact == 0u )
		{
			const uint32_t expected_local = (uint32_t)(((uint64_t)routes.routes * G::kLocalExperts + G::kExperts - 1u) / G::kExperts);
			const bool use_stream = force_stream || ((G::kLocalExperts == G::kExperts) ? (routes.rows >= 64u) : (routes.rows >= 32u));
			if ( use_stream )
			{
				const uint32_t stream_rows = expected_local > 0u ? expected_local : 1u;
				const int32_t launch = LmStreamGemmGrouped<Format>(weight.weight, scale, source, destination, routes.group_row_offset,
					down != 0u ? (const uint32_t *)0 : routes.route_source_token, routes.local_experts, stream_rows, input_dimension,
					output_dimension, routes.multiprocessors, stream);
				if ( launch != LM_LAUNCH_ERR_SHAPE )
					return launch;
			}
		}
		return down != 0u ? LmLocalExpertsDown<Format>(routes, weight.weight, scale, source, destination, input_dimension, output_dimension, stream, exact) :
			LmLocalExpertsUp<Format>(routes, weight.weight, scale, source, destination, input_dimension, output_dimension, stream, exact);
	}

	static int32_t ExpertUp(const LmLocalExpertRoutes &routes, const LingWeight &weight, const uint16_t *source, uint16_t *destination,
		uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, SparkGpuStream stream, bool force_stream = false)
	{
		if ( weight.scale != 0 )
			return ExpertProjectionFormat<LmFp8>(routes, weight, source, destination, 0u, input_dimension, output_dimension, exact, stream, force_stream);
		return ExpertProjectionFormat<LmBf16Format>(routes, weight, source, destination, 0u, input_dimension, output_dimension, exact, stream, force_stream);
	}

	static int32_t ExpertDown(const LmLocalExpertRoutes &routes, const LingWeight &weight, const uint16_t *source, uint16_t *destination,
		uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, SparkGpuStream stream, bool force_stream = false)
	{
		if ( weight.scale != 0 )
			return ExpertProjectionFormat<LmFp8>(routes, weight, source, destination, 1u, input_dimension, output_dimension, exact, stream, force_stream);
		return ExpertProjectionFormat<LmBf16Format>(routes, weight, source, destination, 1u, input_dimension, output_dimension, exact, stream, force_stream);
	}

	static uint16_t *ReplayQkv(State *state, const LingLayer *layer) { return state->replay_qkv + (uint64_t)layer->recurrent_index * G::kVerifyRows * S::kKdaChannels; }
	static float *ReplayRetention(State *state, const LingLayer *layer) { return state->replay_retention + (uint64_t)layer->recurrent_index * G::kVerifyRows * S::kKdaWidth; }
	static float *ReplayWriteGate(State *state, const LingLayer *layer) { return state->replay_write_gate + (uint64_t)layer->recurrent_index * G::kVerifyRows * S::kKdaRankHeads; }

	static void LaunchKdaGates(State *state, const LingLayer *layer, uint32_t rows, bool replay, bool beta_fused, SparkGpuStream stream)
	{
		(void)LingSkl2Launch(beta_fused ? LINGSKL2_ling_kda_gates_beta_256 : LINGSKL2_ling_kda_gates_64,
			rows, beta_fused ? LG_THREADS : 64u, 0u, stream, state->decay_logit, layer->kda_dt_bias, layer->kda_a_log,
			state->beta, layer->kda_beta, state->normed, state->retention, state->write_gate,
			replay ? ReplayRetention(state, layer) : (float *)0, replay ? ReplayWriteGate(state, layer) : (float *)0,
			(uint32_t)S::kKdaWidth, (uint32_t)S::kKdaRankHeads, (uint32_t)G::kHidden, rows,
			(uint32_t)(G::kKdaDoubledBeta ? 1u : 0u), G::kKdaLowerBound);
	}

	static SparkStatus Kda(State *state, const Frame &frame, const LingLayer &entry)
	{
		const LingLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		const uint32_t rows = step->rows, sequences = step->sequences;
		const bool prefill_wave = PrefillWave(step);
		const bool prefill_unified = PrefillUnified(step);
		bool beta_fused = false;
		uint8_t *state_pool = state->kda_state + (uint64_t)layer->recurrent_index * state->slots * state->kda_state_bytes;
		uint16_t *window = state->kda_window + (uint64_t)layer->recurrent_index * state->slots * (state->kda_window_bytes / sizeof(uint16_t));
		if constexpr ( G::kKdaRank != 0u )
		{
			const LmSkinnyDenseTarget targets[4] =
			{
				{ layer->kda_qkv.weight, state->qkv, (float *)0, S::kKdaChannels, 0u, 0u, LmScaleTensorNone() },
				{ layer->kda_beta, state->beta, (float *)0, S::kKdaRankHeads, 0u, 0u, LmScaleTensorNone() },
				{ layer->kda_f_a.weight, state->kda_low_f, (float *)0, G::kKdaRank, 0u, 0u, LmScaleTensorNone() },
				{ layer->kda_g_a.weight, state->kda_low_g, (float *)0, G::kKdaRank, 0u, 0u, LmScaleTensorNone() }
			};
			if ( LinearMulti(targets, 4u, state->normed, rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( !prefill_wave && rows <= 8u && G::kKdaRank == 128u && layer->kda_f.scale == 0 && layer->kda_g.scale == 0 )
			{
				const uint32_t bx = (S::kKdaWidth + 7u) / 8u;
				const SparkGpuError lr_err = rows == 1u ?
					LingSkl2Launch(LINGSKL2_ling_kda_low_rank_pair_r1, dim3(bx, 2u), 64u, 0u, stream,
						layer->kda_f.weight, state->kda_low_f, state->decay_logit,
						layer->kda_g.weight, state->kda_low_g, state->kda_gate, rows, (uint32_t)S::kKdaWidth) :
					LingSkl2Launch(LINGSKL2_ling_kda_low_rank_pair_r4, dim3(bx, (rows + 3u) / 4u, 2u), 64u, 0u, stream,
						layer->kda_f.weight, state->kda_low_f, state->decay_logit,
						layer->kda_g.weight, state->kda_low_g, state->kda_gate, rows, (uint32_t)S::kKdaWidth);
				if ( lr_err != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( Linear(layer->kda_f, state->kda_low_f, state->decay_logit, rows, G::kKdaRank, S::kKdaWidth, step, stream) != LM_LAUNCH_OK ||
				Linear(layer->kda_g, state->kda_low_g, state->kda_gate, rows, G::kKdaRank, S::kKdaWidth, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( layer->kda_qkv.scale != 0 )
		{
			const LmSkinnyDenseTarget targets[3] =
			{
				{ layer->kda_qkv.weight, state->qkv, (float *)0, S::kKdaChannels, S::kKdaChannels, 0u, ScaleOf(layer->kda_qkv, 1u, S::kKdaChannels, G::kHidden) },
				{ layer->kda_f.weight, state->decay_logit, (float *)0, S::kKdaWidth, S::kKdaWidth, 0u, ScaleOf(layer->kda_f, 1u, S::kKdaWidth, G::kHidden) },
				{ layer->kda_g.weight, state->kda_gate, (float *)0, S::kKdaWidth, S::kKdaWidth, 0u, ScaleOf(layer->kda_g, 1u, S::kKdaWidth, G::kHidden) }
			};
			if ( LinearMultiFp8(targets, 3u, state->normed, rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if constexpr ( S::kKdaRankHeads <= 8u )
				beta_fused = true;
			else if ( Linear(layer->kda_beta, state->normed, state->beta, rows, G::kHidden, S::kKdaRankHeads, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			const LmSkinnyDenseTarget targets[4] =
			{
				{ layer->kda_qkv.weight, state->qkv, (float *)0, S::kKdaChannels, 0u, 0u, LmScaleTensorNone() },
				{ layer->kda_beta, state->beta, (float *)0, S::kKdaRankHeads, 0u, 0u, LmScaleTensorNone() },
				{ layer->kda_f.weight, state->decay_logit, (float *)0, S::kKdaWidth, 0u, 0u, LmScaleTensorNone() },
				{ layer->kda_g.weight, state->kda_gate, (float *)0, S::kKdaWidth, 0u, 0u, LmScaleTensorNone() }
			};
			if ( LinearMulti(targets, 4u, state->normed, rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const bool replay = G::kVerifyRows != 0u && step->commit == 0u;
		if ( step->commit == 0u && (G::kVerifyRows == 0u || rows > G::kVerifyRows) )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		CudaStageRowState(state, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( step->tree != 0u )
		{
			if ( replay && SparkGpuMemcpyAsync(ReplayQkv(state, layer), state->qkv, (uint64_t)rows * S::kKdaChannels * sizeof(uint16_t),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			(void)LingSkl2Launch(LINGSKL2_ling_kda_conv_split_serial_256,
				dim3(sequences, (S::kKdaChannels + LG_THREADS - 1u) / LG_THREADS), LG_THREADS, 0u, stream,
				window, step->recurrent_index, step->sequence_row_begin, (const uint32_t *)0,
				ReplayQkv(state, layer), layer->kda_conv, state->query, state->key, state->value,
				(uint32_t)S::kKdaChannels, (uint32_t)S::kKdaWidth, sequences, step->commit,
				(uint32_t)(G::kKdaConvRoundedSum ? 1u : 0u), step->sequence_row_indices, step->parent_rows);
			LaunchKdaGates(state, layer, rows, replay, beta_fused, stream);
		}
		else if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences )
		{
			constexpr uint32_t CONV_BLOCKS = (S::kKdaChannels + LG_THREADS - 1u) / LG_THREADS;
			constexpr uint32_t DECAY_BLOCKS = (S::kKdaWidth + LG_THREADS - 1u) / LG_THREADS;
			const uint32_t pflags = (beta_fused ? 2u : 0u) | (G::kKdaConvRoundedSum ? 4u : 0u) | (G::kKdaDoubledBeta ? 8u : 0u);
			(void)LingSkl2Launch(LINGSKL2_ling_kda_prep_serial_256, dim3(sequences, CONV_BLOCKS + DECAY_BLOCKS), LG_THREADS, 0u, stream,
				window, step->recurrent_index, step->sequence_row_begin, step->sequence_row_indices, state->qkv, layer->kda_conv,
				state->decay_logit, layer->kda_dt_bias, layer->kda_a_log, state->beta, layer->kda_beta, state->normed,
				state->query, state->key, state->value, state->retention, state->write_gate,
				replay ? ReplayQkv(state, layer) : (uint16_t *)0, replay ? ReplayRetention(state, layer) : (float *)0,
				replay ? ReplayWriteGate(state, layer) : (float *)0, (uint32_t)S::kKdaChannels, (uint32_t)S::kKdaWidth,
				(uint32_t)S::kKdaRankHeads, (uint32_t)G::kHidden, sequences, rows, step->commit, pflags, G::kKdaLowerBound);
		}
		else if ( prefill_unified && !replay && !beta_fused && step->sequence_row_indices == 0 && rows >= 32u )
		{
			constexpr uint32_t CONV_BLKS = (S::kKdaChannels + LG_THREADS - 1u) / LG_THREADS;
			constexpr uint32_t GFLAGS = (G::kKdaConvRoundedSum ? 1u : 0u) | (G::kKdaDoubledBeta ? 2u : 0u);
			(void)LingSkl2Launch(LINGSKL2_ling_kda_conv_gates_prefill_256, dim3((rows + 31u) / 32u, CONV_BLKS + 1u), LG_THREADS, 0u, stream,
				window, step->recurrent_index, state->qkv, layer->kda_conv, state->decay_logit, layer->kda_dt_bias, layer->kda_a_log,
				state->beta, state->query, state->key, state->value, state->retention, state->write_gate,
				(uint32_t)S::kKdaChannels, (uint32_t)S::kKdaWidth, (uint32_t)S::kKdaRankHeads, rows, GFLAGS, G::kKdaLowerBound);
			(void)LingSkl2Launch(LINGSKL2_ling_kda_window_commit_256, CONV_BLKS, LG_THREADS, 0u, stream,
				window, step->recurrent_index, state->qkv, (uint32_t)S::kKdaChannels, rows);
		}
		else
		{
			(void)LingSkl2Launch(LINGSKL2_ling_kda_conv_split_tiled_256,
				dim3(sequences, (S::kKdaChannels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS),
				LM_CAUSAL_CONV_TILE_THREADS, 0u, stream, window, step->recurrent_index, step->sequence_row_begin, (const uint32_t *)0,
				state->qkv, layer->kda_conv, state->query, state->key, state->value, replay ? ReplayQkv(state, layer) : (uint16_t *)0,
				(uint32_t)S::kKdaChannels, (uint32_t)S::kKdaWidth, sequences, step->commit,
				(uint32_t)(G::kKdaConvRoundedSum ? 1u : 0u), step->sequence_row_indices);
			LaunchKdaGates(state, layer, rows, replay, beta_fused, stream);
		}
		const SparkGpuError delta_err = prefill_wave ?
			LmDeltaRuleChunkLaunch<LG_THREADS,G::kKdaDim,G::kKdaDim,float>(state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index,
				step->sequence_row_begin, (const uint32_t *)0, state->query, state->key, state->value, state->retention, state->write_gate, state->kda_mixed,
				S::kKdaRankHeads, 1u, sequences, step->commit, step->sequence_row_indices, stream) :
			LmDeltaRuleLaunch<LG_THREADS,G::kKdaDim,G::kKdaDim,float>(step->rows, state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index,
				step->sequence_row_begin, (const uint32_t *)0, state->query, state->key, state->value, state->retention, state->write_gate, state->kda_mixed,
				S::kKdaRankHeads, 1u, sequences, step->commit, step->sequence_row_indices, stream, step->tree != 0u ? step->state_loads : (const uint32_t *)0,
				step->tree != 0u ? step->state_saves : (const uint32_t *)0, step->tree != 0u ? state->kda_snapshots : (float *)0);
		if ( delta_err != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		CudaStageRowState(state, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if constexpr ( S::kKdaWidth <= 1024u )
		{
			if ( !prefill_wave && rows <= 8u && (layer->kda_out.scale == 0 || (S::kKdaWidth % LG_FP8_BLOCK) == 0u) )
			{
				return LingLaunchStagedGateOut(state->kda_mixed, state->kda_gate, layer->kda_norm, layer->kda_out.weight, layer->kda_out.scale,
					state->partial, rows, S::kKdaWidth, G::kHidden, G::kKdaNormRoundOnce ? 1u : 0u, G::kNormEpsilon, stream);
			}
		}
		const uint32_t total_heads = rows * S::kKdaRankHeads;
		if ( LingSkl2Launch(G::kKdaNormRoundOnce ? LINGSKL2_ling_kda_norm_gate_once_128 : LINGSKL2_ling_kda_norm_gate_128,
				(total_heads + 3u) / 4u, 128u, 0u, stream, state->kda_mixed, state->kda_gate, layer->kda_norm,
				(uint32_t)S::kKdaRankHeads, G::kNormEpsilon, rows) != SPARK_GPU_SUCCESS ||
			Linear(layer->kda_out, state->kda_mixed, state->partial, rows, S::kKdaWidth, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Mla(State *state, const LingLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t rows = step->rows, degree = state->tp_degree, exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		const bool prefill_unified = PrefillUnified(step);
		const uint32_t force_mma = prefill_wave ? 1u : 0u;
		const uint64_t query_stride = (uint64_t)rows * S::kMlaRankHeads * S::kSlot;
		const uint64_t unit_bytes = (uint64_t)G::kHidden * sizeof(uint16_t);
		const uint64_t record_unit = unit_bytes / sizeof(float);
		const uint64_t partial_stride = ((uint64_t)rows * S::kMlaRankHeads * S::kRecord + record_unit - 1u) / record_unit * record_unit;
		const LmKvShardView *view = &state->kv_views[layer->kv_index];
		const float scale = 1.0f / sqrtf((float)S::kQkDim);
		SparkStatus status;
		if ( state->kv_attached == 0u || partial_stride > state->partial_stride )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if constexpr ( G::kQLora != 0u )
		{
			if ( layer->mla_q_a.scale != 0 && layer->mla_kv_a.scale != 0 )
			{
				const LmSkinnyDenseTarget targets[2] =
				{
					{ layer->mla_q_a.weight, state->mla_q_resid, (float *)0, G::kQLora, G::kQLora, 0u, ScaleOf(layer->mla_q_a, 1u, G::kQLora, G::kHidden) },
					{ layer->mla_kv_a.weight, state->mla_kv, (float *)0, S::kSlot, S::kSlot, 0u, ScaleOf(layer->mla_kv_a, 1u, S::kSlot, G::kHidden) }
				};
				if ( LinearMultiFp8(targets, 2u, state->normed, rows, G::kHidden, step, stream) != LM_LAUNCH_OK ||
					Linear(layer->mla_gate, state->normed, state->mla_gate, rows, G::kHidden, S::kMlaRankHeads, step, stream) != LM_LAUNCH_OK )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( Linear(layer->mla_q_a, state->normed, state->mla_q_resid, rows, G::kHidden, G::kQLora, step, stream) != LM_LAUNCH_OK ||
				Linear(layer->mla_kv_a, state->normed, state->mla_kv, rows, G::kHidden, S::kSlot, step, stream) != LM_LAUNCH_OK ||
				Linear(layer->mla_gate, state->normed, state->mla_gate, rows, G::kHidden, S::kMlaRankHeads, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( LingSkl2Launch(G::kNormRoundFirst ? LINGSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 : LINGSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8,
					rows, LG_THREADS, 0u, stream, state->mla_q_resid, (const uint16_t *)0, layer->mla_q_norm, (uint16_t *)0, state->mla_q_resid,
					(uint32_t)G::kQLora, (uint32_t)G::kQLora, G::kNormEpsilon) != SPARK_GPU_SUCCESS ||
				Linear(layer->mla_q_b, state->mla_q_resid, state->mla_q, rows, G::kQLora, S::kMlaRankHeads * S::kQkDim, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( layer->mla_q.scale != 0 && layer->mla_kv_a.scale != 0 )
		{
			const LmSkinnyDenseTarget targets[2] =
			{
				{ layer->mla_q.weight, state->mla_q, (float *)0, S::kMlaRankHeads * S::kQkDim, S::kMlaRankHeads * S::kQkDim, 0u,
					ScaleOf(layer->mla_q, 1u, S::kMlaRankHeads * S::kQkDim, G::kHidden) },
				{ layer->mla_kv_a.weight, state->mla_kv, (float *)0, S::kSlot, S::kSlot, 0u, ScaleOf(layer->mla_kv_a, 1u, S::kSlot, G::kHidden) }
			};
			if ( LinearMultiFp8(targets, 2u, state->normed, rows, G::kHidden, step, stream) != LM_LAUNCH_OK ||
				Linear(layer->mla_gate, state->normed, state->mla_gate, rows, G::kHidden, S::kMlaRankHeads, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( layer->mla_q.scale == 0 && layer->mla_kv_a.scale == 0 )
		{
			const LmSkinnyDenseTarget targets[3] =
			{
				{ layer->mla_q.weight, state->mla_q, (float *)0, S::kMlaRankHeads * S::kQkDim, 0u, 0u, LmScaleTensorNone() },
				{ layer->mla_kv_a.weight, state->mla_kv, (float *)0, S::kSlot, 0u, 0u, LmScaleTensorNone() },
				{ layer->mla_gate, state->mla_gate, (float *)0, S::kMlaRankHeads, 0u, 0u, LmScaleTensorNone() }
			};
			if ( LinearMulti(targets, 3u, state->normed, rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( Linear(layer->mla_q, state->normed, state->mla_q, rows, G::kHidden, S::kMlaRankHeads * S::kQkDim, step, stream) != LM_LAUNCH_OK ||
			Linear(layer->mla_kv_a, state->normed, state->mla_kv, rows, G::kHidden, S::kSlot, step, stream) != LM_LAUNCH_OK ||
			Linear(layer->mla_gate, state->normed, state->mla_gate, rows, G::kHidden, S::kMlaRankHeads, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LmPerHeadProjectChainLaunch<LG_THREADS,G::kNope,G::kLatent,S::kQkDim,0u,S::kSlot>(state->mla_q, layer->mla_uk, state->mla_query, S::kMlaRankHeads,
				rows, stream, exact, force_mma) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		LingGqaPrefillSeqPlan plan;
		memset(&plan, 0, sizeof(plan));
		bool plan_ok = false;
		uint32_t max_seq_prior = 0u, max_seq_peer = 0u, total_ctx_sum = 0u;
		if ( prefill_wave )
		{
			plan_ok = CudaStageScanPrefillRuns(step, LG_PREFILL_MAX_SEQS, &plan.count,
				[&](uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
				{
					const uint32_t peer_keys = (degree > 1u && old_ctx != 0u) ? SparkKvShardGatherKeys(view->shard, old_ctx) : 0u;
					plan.seq_id[s] = seq_id;
					plan.row_begin[s] = r0;
					plan.row_len[s] = len;
					plan.old_ctx[s] = old_ctx;
					plan.prior_off[s] = plan.total_prior;
					plan.peer_off[s] = plan.total_peer;
					plan.peer_keys[s] = peer_keys;
					plan.ctx_off[s] = total_ctx_sum;
					plan.total_prior += old_ctx;
					plan.total_peer += peer_keys;
					total_ctx_sum += old_ctx + len;
					if ( old_ctx > max_seq_prior ) max_seq_prior = old_ctx;
					if ( peer_keys > max_seq_peer ) max_seq_peer = peer_keys;
				});
		}
		const uint32_t kv_pack_units = (degree > 1u && plan.total_peer != 0u) ?
			(uint32_t)(((uint64_t)plan.total_peer * S::Kv::kSlotBytes + unit_bytes - 1u) / unit_bytes) : 0u;
		const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes;
		const uint64_t kv_all_bytes = (uint64_t)total_ctx_sum * S::Kv::kSlotBytes;
		const uint64_t recv_cap_bytes = (uint64_t)degree * state->partial_stride * sizeof(float);
		const uint64_t gathered_cap_bytes = (uint64_t)degree * state->max_rows * S::kMlaRankHeads * S::kSlot * sizeof(uint16_t);
		const bool use_kv_gather = plan_ok &&
			kv_all_bytes <= recv_cap_bytes &&
			kv_rank_stride <= recv_cap_bytes &&
			(uint64_t)degree * kv_rank_stride <= gathered_cap_bytes;
		const float log2_theta = log2f(G::kRopeTheta);
		const uint32_t round_f = G::kNormRoundFirst ? 1u : 0u;
		if ( use_kv_gather )
		{
			uint16_t *kv_all = (uint16_t *)state->attn_received;
			const uint32_t use_seq_row = plan.count == 1u ? 1u : 0u;
			for ( uint32_t s = 0u; s < plan.count; ++s )
			{
				if ( LingSkl2Launch(LINGSKL2_ling_gather_meta_32, 1u, 32u, 0u, stream, step->sequence_of_row,
						plan.seq_id[s], use_seq_row, plan.ctx_off[s], plan.old_ctx[s] + plan.row_len[s],
						state->gather_offset, state->gather_total_ctx) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
			if constexpr ( S::kMlaRankHeads <= 7u && (G::kRope / 2u) <= 32u )
				(void)LingSkl2Launch(LINGSKL2_ling_mla_prep_store_local_fast_256, rows, LG_THREADS, 0u, stream,
					state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->sequence_of_row, *view, state->mla_query, kv_all,
					state->gather_offset, state->gather_total_ctx, (uint32_t)S::kMlaRankHeads, (uint32_t)S::kQkDim, (uint32_t)G::kNope,
					round_f, G::kNormEpsilon, log2_theta);
			else
				(void)LingSkl2Launch(LINGSKL2_ling_mla_prep_store_local_256, dim3(S::kMlaRankHeads + 1u, rows), LG_THREADS, 0u, stream,
					state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->sequence_of_row, *view, state->mla_query, kv_all,
					state->gather_offset, state->gather_total_ctx, (uint32_t)S::kMlaRankHeads, (uint32_t)S::kQkDim, (uint32_t)G::kNope,
					round_f, G::kNormEpsilon, log2_theta);
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
			if ( CudaStageLaunched() != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( plan.total_prior != 0u )
			{
				if ( degree > 1u )
				{
					for ( uint32_t s = 0u; s < plan.count; ++s )
					{
						if ( plan.peer_keys[s] == 0u ) continue;
						if ( LingSkl2Launch(LINGSKL2_ling_mla_pack_prior_kv_128, (plan.peer_keys[s] + 3u) / 4u, 128u, 0u, stream,
								*view, step->sequence_of_row, (uint8_t *)state->attn_send, plan.seq_id[s], use_seq_row,
								plan.old_ctx[s], plan.ctx_off[s], plan.peer_off[s], plan.peer_keys[s]) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
					status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, state->attn_send, state->mla_gathered);
					if ( status != SPARK_STATUS_OK )
						return status;
					for ( uint32_t s = 0u; s < plan.count; ++s )
					{
						if ( plan.peer_keys[s] == 0u ) continue;
						if ( LingSkl2Launch(LINGSKL2_ling_mla_unpack_prior_kv_128, dim3((plan.peer_keys[s] + 3u) / 4u, degree), 128u, 0u, stream,
								view->shard.degree, view->shard.grain, (const uint8_t *)state->mla_gathered, kv_rank_stride, (uint8_t *)kv_all,
								plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.ctx_off[s], plan.peer_off[s], plan.peer_keys[s]) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
				}
				else
				{
					for ( uint32_t s = 0u; s < plan.count; ++s )
					{
						if ( plan.old_ctx[s] == 0u ) continue;
						if ( LingSkl2Launch(LINGSKL2_ling_mla_direct_prior_kv_128, (plan.old_ctx[s] + 3u) / 4u, 128u, 0u, stream,
								*view, step->sequence_of_row, (uint8_t *)kv_all, plan.seq_id[s], use_seq_row,
								plan.old_ctx[s], plan.ctx_off[s]) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
				}
			}
			SparkKvShard flat_shard = { 1u, 0u, 1u };
			LmKvShardGatherAllView all_view;
			if ( LmKvShardGatherAllViewInitialize<typename S::Kv>(&all_view, view->pages, flat_shard, (const uint8_t *)kv_all, kv_all_bytes,
					state->gather_offset, state->gather_total_ctx) != 0 )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			const uint64_t local_partial_stride = (uint64_t)rows * S::kMlaRankHeads * S::kRecord;
			LmWeightPrefetchNote(stream, layer->mla_uv, (uint64_t)S::kMlaRankHeads * G::kValueDim * G::kLatent * sizeof(uint16_t));
			for ( uint32_t s = 0u; s < plan.count; ++s )
			{
				const uint32_t r0 = plan.row_begin[s], rlen = plan.row_len[s];
				if ( LmLatentGatherPrefillLaunch<typename S::Kv, LmKvShardGatherAllView, G::kLatent, G::kRope>(all_view,
						state->mla_query + (uint64_t)r0 * S::kMlaRankHeads * S::kSlot, S::kMlaRankHeads,
						step->sequence_of_row + r0, step->context_length, step->positions + r0, scale,
						state->attn_send + (uint64_t)r0 * S::kMlaRankHeads * S::kRecord, rlen, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			if ( LmLatentShardMergeLaunch<G::kLatent>(state->attn_send, local_partial_stride, 1u, S::kMlaRankHeads, state->mla_latent, rows, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
			(void)LingSkl2Launch(LINGSKL2_ling_mla_prep_store_256, dim3(S::kMlaRankHeads + 1u, rows), LG_THREADS, 0u, stream,
				state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->tree != 0u ? step->slots : step->positions,
				step->sequence_of_row, *view, state->mla_query, (uint32_t)S::kMlaRankHeads, (uint32_t)S::kQkDim, (uint32_t)G::kNope,
				round_f, G::kNormEpsilon, log2_theta);
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
			if ( CudaStageLaunched() != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, S::kMlaRankHeads * S::kSlot, state->mla_query,
				state->mla_gathered);
			if ( status != SPARK_STATUS_OK )
				return status;
			if ( (rows >= LM_LATENT_SHARD_PREFILL_MIN_ROWS && step->commit != 0u &&
					(S::kMlaRankHeads * degree) % LM_LATENT_SHARD_QUERIES == 0u ?
					LmLatentShardPrefillLaunch<typename S::Kv,LmKvShardView,G::kLatent,G::kRope>(*view, state->mla_gathered, query_stride, S::kMlaRankHeads,
						step->sequence_of_row, step->context_length, step->positions, scale, state->attn_send, partial_stride, rows, stream) :
					LmLatentShardAttendLaunch<typename S::Kv,LmKvShardView,G::kLatent,G::kRope>(*view, state->mla_gathered, query_stride, S::kMlaRankHeads,
						step->sequence_of_row, step->context_length, step->positions, (const uint32_t *)0, 0u, 0u, scale, state->attn_send, partial_stride,
						rows, stream, step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
						step->tree != 0u ? step->slot_offsets : (const uint32_t *)0)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->attn_send,
				state->attn_received);
			if ( status != SPARK_STATUS_OK )
				return status;
			LmWeightPrefetchNote(stream, layer->mla_uv, (uint64_t)S::kMlaRankHeads * G::kValueDim * G::kLatent * sizeof(uint16_t));
			if ( LmLatentShardMergeLaunch<G::kLatent>(state->attn_received, partial_stride, degree, S::kMlaRankHeads, state->mla_latent, rows, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( LmPerHeadProjectChainLaunch<LG_THREADS,G::kLatent,G::kValueDim>(state->mla_latent, layer->mla_uv, state->mla_value, S::kMlaRankHeads, rows,
				stream, exact, force_mma) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if constexpr ( S::kMlaRankHeads * G::kValueDim <= 1024u )
		{
			if ( !prefill_wave && rows <= 8u && (layer->mla_out.scale == 0 || ((S::kMlaRankHeads * G::kValueDim) % LG_FP8_BLOCK) == 0u) )
			{
				return LingLaunchStagedGateOut(state->mla_value, state->mla_gate, (const uint16_t *)0, layer->mla_out.weight, layer->mla_out.scale,
					state->partial, rows, S::kMlaRankHeads * G::kValueDim, G::kHidden, 2u, 0.0f, stream);
			}
		}
		const uint32_t mla_total_heads = rows * S::kMlaRankHeads;
		if ( LingSkl2Launch(LINGSKL2_ling_mla_head_gate_128, (mla_total_heads + 7u) / 8u, 128u, 0u, stream,
				state->mla_value, state->mla_gate, mla_total_heads, (uint32_t)G::kValueDim) != SPARK_GPU_SUCCESS ||
			Linear(layer->mla_out, state->mla_value, state->partial, rows, S::kMlaRankHeads * G::kValueDim, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Gqa(State *state, const LingLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t rows = step->rows, degree = state->tp_degree;
		const bool prefill_wave = PrefillWave(step);
		const uint64_t unit_bytes = (uint64_t)G::kHidden * sizeof(uint16_t);
		const uint64_t record_unit = unit_bytes / sizeof(float);
		const uint64_t partial_stride = ((uint64_t)rows * LmGqaShardRecordFloats(G::kGqaHeads, G::kGqaHeadDim, degree) + record_unit - 1u) /
			record_unit * record_unit;
		const LmKvShardView *view = &state->kv_views[layer->kv_index];
		const float scale = 1.0f / sqrtf((float)G::kGqaHeadDim);
		SparkStatus status;
		if ( state->kv_attached == 0u || partial_stride > state->partial_stride )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const LmSkinnyDenseTarget targets[2] =
		{
			{ layer->gqa_qkv, state->gqa_local, (float *)0, S::kGqaRankFused, 0u, 0u, LmScaleTensorNone() },
			{ layer->gqa_gate, state->gqa_gate, (float *)0, S::kGqaRankWidth, 0u, 0u, LmScaleTensorNone() }
		};
		if ( LinearMulti(targets, 2u, state->normed, rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, S::kGqaRankFused, state->gqa_local, state->gqa_gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		const uint32_t rank_heads = G::kGqaHeads / degree;
		const uint32_t group = G::kGqaHeads / G::kGqaKvHeads;
		const uint32_t q_first = state->tp_rank * rank_heads;
		const uint32_t kv_first = q_first / group;
		const uint32_t local_kvh = ((q_first + rank_heads - 1u) / group) - kv_first + 1u;
		LingGqaPrefillSeqPlan plan;
		memset(&plan, 0, sizeof(plan));
		bool plan_ok = false;
		uint32_t max_seq_rows = 0u, max_seq_prior = 0u, max_seq_peer = 0u, max_chunks = 1u;
		if ( prefill_wave && G::kGqaHeadDim == 128u && (group % rank_heads == 0u || rank_heads % group == 0u) )
		{
			plan_ok = CudaStageScanPrefillRuns(step, LG_PREFILL_MAX_SEQS, &plan.count,
				[&](uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
				{
					const uint32_t peer_keys = (degree > 1u && old_ctx != 0u) ? SparkKvShardGatherKeys(view->shard, old_ctx) : 0u;
					const uint32_t nc = (old_ctx + len + 511u) / 512u;
					plan.seq_id[s] = seq_id;
					plan.row_begin[s] = r0;
					plan.row_len[s] = len;
					plan.old_ctx[s] = old_ctx;
					plan.prior_off[s] = plan.total_prior;
					plan.peer_off[s] = plan.total_peer;
					plan.peer_keys[s] = peer_keys;
					plan.total_prior += old_ctx;
					plan.total_peer += peer_keys;
					if ( len > max_seq_rows ) max_seq_rows = len;
					if ( old_ctx > max_seq_prior ) max_seq_prior = old_ctx;
					if ( peer_keys > max_seq_peer ) max_seq_peer = peer_keys;
					if ( nc > max_chunks ) max_chunks = nc;
				});
		}
		const uint64_t kv_slot_bytes = (uint64_t)2u * G::kGqaHeadDim * sizeof(uint16_t);
		const uint32_t a2a_units = (degree > 1u && plan.total_peer != 0u) ?
			(uint32_t)(((uint64_t)local_kvh * plan.total_peer * kv_slot_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
		const uint64_t a2a_stride_bytes = (uint64_t)a2a_units * unit_bytes;
		const uint64_t prior_bytes = (uint64_t)local_kvh * plan.total_prior * kv_slot_bytes;
		const uint64_t send_cap_bytes = (uint64_t)degree * state->partial_stride * sizeof(float);
		const bool use_local_gqa = plan_ok && prior_bytes <= send_cap_bytes && (uint64_t)degree * a2a_stride_bytes <= send_cap_bytes;
		if constexpr ( G::kGqaHeadDim == 128u )
		{
			if ( use_local_gqa )
			{
				uint16_t *kv_prior = (uint16_t *)state->attn_send;
				const uint32_t local_total_v = rank_heads * (G::kGqaHeadDim >> 3u) + (S::kSlot >> 3u);
				const uint32_t use_seq_row = plan.count == 1u ? 1u : 0u;
				CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
				if ( LingSkl2Launch(LINGSKL2_ling_gqa_prep_store_local_256,
						dim3((local_total_v + LG_THREADS - 1u) / LG_THREADS, rows), LG_THREADS, 0u, stream,
						state->gqa_gathered, step->positions, step->sequence_of_row, *view, state->gqa_query, state->gqa_slot,
						rows, (uint32_t)(S::kGqaRankFused >> 3u), (uint32_t)(S::kGqaWidth >> 3u), (uint32_t)G::kGqaKvHeads,
						q_first, rank_heads, kv_first, local_kvh) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
				if ( plan.total_prior != 0u )
				{
					if ( degree > 1u )
					{
						for ( uint32_t s = 0u; s < plan.count; ++s )
						{
							if ( plan.peer_keys[s] == 0u ) continue;
							if ( LingSkl2Launch(LINGSKL2_ling_gqa_pack_prior_kv_128, dim3((plan.peer_keys[s] + 3u) / 4u, degree), 128u, 0u, stream,
									*view, step->sequence_of_row, (uint8_t *)state->attn_send, plan.seq_id[s], use_seq_row,
									plan.old_ctx[s], plan.prior_off[s], plan.peer_off[s], plan.peer_keys[s],
									(uint32_t)G::kGqaKvHeads, rank_heads, local_kvh, plan.total_peer, group, a2a_stride_bytes) != SPARK_GPU_SUCCESS )
								SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
						}
						status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->attn_send, state->attn_received);
						if ( status != SPARK_STATUS_OK )
							return status;
						for ( uint32_t s = 0u; s < plan.count; ++s )
						{
							if ( plan.peer_keys[s] == 0u ) continue;
							if ( LingSkl2Launch(LINGSKL2_ling_gqa_unpack_prior_kv_128, dim3((plan.peer_keys[s] + 3u) / 4u, degree), 128u, 0u, stream,
									view->shard.degree, view->shard.grain, (const uint8_t *)state->attn_received, a2a_stride_bytes, (uint8_t *)kv_prior,
									plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.prior_off[s], plan.peer_off[s], plan.peer_keys[s],
									(uint32_t)G::kGqaKvHeads, kv_first, local_kvh, plan.total_prior, plan.total_peer) != SPARK_GPU_SUCCESS )
								SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
						}
					}
					else
					{
						for ( uint32_t s = 0u; s < plan.count; ++s )
						{
							if ( plan.old_ctx[s] == 0u ) continue;
							if ( LingSkl2Launch(LINGSKL2_ling_gqa_direct_prior_kv_128, dim3((plan.old_ctx[s] + 3u) / 4u, local_kvh), 128u, 0u, stream,
									*view, step->sequence_of_row, (uint8_t *)kv_prior, plan.seq_id[s], use_seq_row,
									plan.old_ctx[s], plan.prior_off[s], (uint32_t)G::kGqaKvHeads, kv_first, local_kvh, plan.total_prior) != SPARK_GPU_SUCCESS )
								SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
						}
					}
				}
				const uint64_t chunk_bytes = (uint64_t)max_chunks * rows * rank_heads * (G::kGqaHeadDim + 2u) * sizeof(float);
				if ( max_chunks > 1u && chunk_bytes <= send_cap_bytes )
				{
					for ( uint32_t s = 0u; s < plan.count; ++s )
					{
						if ( LingSkl2Launch(LINGSKL2_ling_gqa_local_prefill_attn_chunked_64,
								dim3(rank_heads, (plan.row_len[s] + 15u) / 16u, max_chunks), 64u, 0u, stream,
								state->gqa_query, kv_prior, state->gqa_slot, step->positions, state->gqa_gate,
								plan.row_begin[s], plan.row_len[s], plan.old_ctx[s], plan.prior_off[s], plan.total_prior,
								rows, rank_heads, q_first, group, kv_first, max_chunks, scale, state->gqa_merged, state->attn_received) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
					if ( LingSkl2Launch(LINGSKL2_ling_gqa_local_prefill_merge_gate_128, dim3(rank_heads, rows), G::kGqaHeadDim, 0u, stream,
							state->attn_received, step->positions, state->gqa_gate, rows, rank_heads, max_chunks, scale, state->gqa_merged) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				else
				{
					for ( uint32_t s = 0u; s < plan.count; ++s )
					{
						if ( LingSkl2Launch(LINGSKL2_ling_gqa_local_prefill_attn_64,
								dim3(rank_heads, (plan.row_len[s] + 15u) / 16u), 64u, 0u, stream,
								state->gqa_query, kv_prior, state->gqa_slot, step->positions, state->gqa_gate,
								plan.row_begin[s], plan.row_len[s], plan.old_ctx[s], plan.prior_off[s], plan.total_prior,
								rows, rank_heads, q_first, group, kv_first, 1u, scale, state->gqa_merged, (float *)0) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
				}
				if ( Linear(layer->gqa_out, state->gqa_merged, state->partial, rows, S::kGqaRankWidth, G::kHidden, step, stream) != LM_LAUNCH_OK )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				return SPARK_STATUS_OK;
			}
		}
		CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		{
			constexpr uint32_t TOTAL_V = (S::kGqaWidth + S::kSlot) >> 3u;
			if ( LingSkl2Launch(LINGSKL2_ling_gqa_prep_store_256, dim3((TOTAL_V + LG_THREADS - 1u) / LG_THREADS, rows), LG_THREADS, 0u, stream,
					state->gqa_gathered, step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, *view, state->gqa_query,
					rows, (uint32_t)(S::kGqaRankFused >> 3u), (uint32_t)(S::kGqaWidth >> 3u), (uint32_t)G::kGqaKvHeads) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( LmGqaShardPartialLaunch<typename S::Kv,LmKvShardView,G::kGqaKvHeads,G::kGqaHeadDim,G::kGqaHeadDim>(*view, state->gqa_query, G::kGqaHeads,
				step->sequence_of_row, step->context_length, step->positions, scale, state->attn_send, partial_stride, rows,
				stream, (const uint32_t *)0, 0u, 1u, 0u, step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
				step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->attn_send,
			state->attn_received);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( LmGqaShardMergeLaunch<G::kGqaHeadDim>(state->attn_received, partial_stride, degree, G::kGqaHeads, state->tp_rank, state->gqa_merged, rows,
			stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if constexpr ( S::kGqaRankWidth <= 1024u )
		{
			if ( !prefill_wave && rows <= 8u )
				return LingLaunchStagedGateOut(state->gqa_merged, state->gqa_gate, (const uint16_t *)0, layer->gqa_out, (const float *)0,
					state->partial, rows, S::kGqaRankWidth, G::kHidden, 3u, 0.0f, stream);
		}
		if ( LingSkl2Launch(LINGSKL2_ling_output_gate_256, rows, LG_THREADS, 0u, stream,
				state->gqa_merged, state->gqa_gate, (uint32_t)S::kGqaRankWidth) != SPARK_GPU_SUCCESS ||
			Linear(layer->gqa_out, state->gqa_merged, state->partial, rows, S::kGqaRankWidth, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Attention(State *state, const Frame &frame, const LingLayer &entry)
	{
		const LingLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		if constexpr ( S::kGqa )
			return Gqa(state, layer, step, stream);
		else
			return Mla(state, layer, step, stream);
	}

	static SparkStatus Dense(State *state, const Frame &frame, const LingLayer &entry)
	{
		const LingLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		const uint32_t rows = step->rows;
		if ( Linear(layer->ffn_gate_up, state->normed, state->gate_up, rows, G::kHidden, 2u * state->ffn_rows, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LingSkl2Launch(LINGSKL2_ling_silu_mul_limit_256, rows, LG_THREADS, 0u, stream, state->gate_up, state->intermediate,
				state->ffn_rows, (uint32_t)(G::kFfnSiluRounded ? 1u : 0u), INFINITY) != SPARK_GPU_SUCCESS ||
			Linear(layer->ffn_down, state->intermediate, state->partial, rows, state->ffn_rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static void LaunchExactW1W3(State *state, const LingLayer *layer, const uint16_t *normed, uint32_t routes, float rlim, SparkGpuStream stream)
	{
		const uint32_t max_active = routes < G::kLocalExperts ? routes : G::kLocalExperts;
		constexpr uint32_t THREADS = G::kMoeInter <= 128u ? 128u : LG_THREADS;
		constexpr uint32_t FLAGS = (G::kFfnSiluRounded ? 1u : 0u) | (!G::kExpertWeightAfterDown ? 2u : 0u);
		const bool is_fp8 = layer->moe_w1.scale != 0;
		const uint32_t cpg = is_fp8 ? ((G::kMoeInter > 128u && routes <= 256u) ? 2u : 1u) : (G::kMoeInter <= 128u ? 1u : 2u);
		const uint32_t cols = (THREADS / 32u) * cpg;
		uint32_t id = LINGSKL2_ling_moe_exact_w1w3_bf16_128_c1;
		if ( is_fp8 )
			id = THREADS == 128u ? LINGSKL2_ling_moe_exact_w1w3_fp8_128_c1 : (cpg == 2u ? LINGSKL2_ling_moe_exact_w1w3_fp8_256_c2 : LINGSKL2_ling_moe_exact_w1w3_fp8_256_c1);
		else if ( THREADS == 256u )
			id = LINGSKL2_ling_moe_exact_w1w3_bf16_256_c2;
		(void)LingSkl2Launch(id, dim3((G::kMoeInter + cols - 1u) / cols, max_active), THREADS, 0u, stream,
			layer->moe_w1.weight, layer->moe_w1.scale, layer->moe_w3.weight, layer->moe_w3.scale, normed,
			state->packed_weight, state->active_experts, state->group_row_offset, state->route_source_token,
			state->expert_act, (uint32_t)G::kHidden, (uint32_t)G::kMoeInter, FLAGS, rlim);
	}

	static void LaunchExactW2(State *state, const LingLayer *layer, uint32_t routes, SparkGpuStream stream)
	{
		const uint32_t max_active = routes < G::kLocalExperts ? routes : G::kLocalExperts;
		const bool is_fp8 = layer->moe_w2.scale != 0;
		const uint32_t chunks = is_fp8 ? (G::kMoeInter / 16u) : (G::kMoeInter / 8u);
		const uint32_t lanes = chunks >= 32u ? 32u : (chunks >= 16u ? 16u : 8u);
		const uint32_t cpg = is_fp8 ? ((G::kMoeInter > 128u && routes <= 256u) ? 2u : 1u) : (G::kMoeInter <= 128u ? 1u : 2u);
		const uint32_t cols = (LG_THREADS / lanes) * cpg;
		uint32_t id = LINGSKL2_ling_moe_exact_w2_bf16_l8_c1;
		if ( is_fp8 )
			id = lanes == 8u ? LINGSKL2_ling_moe_exact_w2_fp8_l8_c1 : (cpg == 2u ? LINGSKL2_ling_moe_exact_w2_fp8_l32_c2 : LINGSKL2_ling_moe_exact_w2_fp8_l32_c1);
		else
			id = lanes == 32u ? LINGSKL2_ling_moe_exact_w2_bf16_l32_c2 : (lanes == 16u ? LINGSKL2_ling_moe_exact_w2_bf16_l16_c1 : LINGSKL2_ling_moe_exact_w2_bf16_l8_c1);
		(void)LingSkl2Launch(id, dim3((G::kHidden + cols - 1u) / cols, max_active), LG_THREADS, 0u, stream,
			layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->active_experts,
			state->group_row_offset, state->expert_out, (uint32_t)G::kMoeInter, (uint32_t)G::kHidden);
	}

	static bool LaunchMmaW1W3(State *state, const LingLayer *layer, const uint16_t *normed, uint32_t expected_local, uint32_t sms, float rlim, SparkGpuStream stream)
	{
		const uint32_t mean = (expected_local + G::kLocalExperts - 1u) / G::kLocalExperts;
		const uint32_t tile_m = mean > 32u ? 64u : (mean > 16u ? 32u : 16u);
		constexpr uint32_t FLAGS = (G::kFfnSiluRounded ? 1u : 0u) | (!G::kExpertWeightAfterDown ? 2u : 0u);
		if ( layer->moe_w1.scale != 0 )
		{
			if constexpr ( (G::kHidden % 128u) == 0u && (G::kMoeInter % 64u) == 0u && G::kMoeInter <= 768u )
			{
				const uint32_t sh = 3u * (tile_m * 256u + 16384u);
				const uint32_t id = tile_m == 64u ? LINGSKL2_ling_moe_mma_w1w3_fp8_m64 :
					(tile_m == 32u ? LINGSKL2_ling_moe_mma_w1w3_fp8_m32 : LINGSKL2_ling_moe_mma_w1w3_fp8_m16);
				return LingSkl2Launch(LINGSKL2_glm52_build_tile_prefix_32, 1u, 32u, 0u, stream,
						state->group_row_offset, state->tile_prefix_up, LingTileShift(tile_m), (uint32_t)(G::kMoeInter / 64u), (uint32_t)G::kLocalExperts) == SPARK_GPU_SUCCESS &&
					LingSkl2Launch(id, LingPersistentBlocks(sms, sh), 256u, sh, stream,
						layer->moe_w1.weight, layer->moe_w1.scale, layer->moe_w3.weight, layer->moe_w3.scale,
						normed, state->packed_weight, state->group_row_offset, state->tile_prefix_up, state->route_source_token,
						state->expert_act, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden, (uint32_t)G::kMoeInter, FLAGS, rlim) == SPARK_GPU_SUCCESS;
			}
			return false;
		}
		if constexpr ( G::kMoeInter == 80u && (G::kHidden % 64u) == 0u )
		{
			const uint32_t sh = 2u * ((tile_m + 160u) * 128u + 16u);
			const uint32_t threads = tile_m == 64u ? 320u : 160u;
			const uint32_t id = tile_m == 64u ? LINGSKL2_ling_moe_mma_w1w3_n80_m64 :
				(tile_m == 32u ? LINGSKL2_ling_moe_mma_w1w3_n80_m32 : LINGSKL2_ling_moe_mma_w1w3_n80_m16);
			return LingSkl2Launch(LINGSKL2_glm52_build_tile_prefix_32, 1u, 32u, 0u, stream,
					state->group_row_offset, state->tile_prefix_up, LingTileShift(tile_m), 1u, (uint32_t)G::kLocalExperts) == SPARK_GPU_SUCCESS &&
				LingSkl2Launch(id, LingPersistentBlocks(sms, sh), threads, sh, stream,
					layer->moe_w1.weight, layer->moe_w3.weight, normed, state->packed_weight,
					state->group_row_offset, state->tile_prefix_up, state->route_source_token,
					state->expert_act, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden, (uint32_t)G::kMoeInter, FLAGS, rlim) == SPARK_GPU_SUCCESS;
		}
		else if constexpr ( (G::kHidden % 64u) == 0u && (G::kMoeInter % 64u) == 0u )
		{
			const uint32_t sh = 3u * (tile_m + 128u) * 128u;
			const uint32_t threads = tile_m == 16u ? 128u : 256u;
			const uint32_t id = tile_m == 64u ? LINGSKL2_ling_moe_mma_w1w3_bf16_m64 :
				(tile_m == 32u ? LINGSKL2_ling_moe_mma_w1w3_bf16_m32 : LINGSKL2_ling_moe_mma_w1w3_bf16_m16);
			return LingSkl2Launch(LINGSKL2_glm52_build_tile_prefix_32, 1u, 32u, 0u, stream,
					state->group_row_offset, state->tile_prefix_up, LingTileShift(tile_m), (uint32_t)(G::kMoeInter / 64u), (uint32_t)G::kLocalExperts) == SPARK_GPU_SUCCESS &&
				LingSkl2Launch(id, LingPersistentBlocks(sms, sh), threads, sh, stream,
					layer->moe_w1.weight, layer->moe_w3.weight, normed, state->packed_weight,
					state->group_row_offset, state->tile_prefix_up, state->route_source_token,
					state->expert_act, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden, (uint32_t)G::kMoeInter, FLAGS, rlim) == SPARK_GPU_SUCCESS;
		}
		return false;
	}

	static bool LaunchSolarW2AndFinalize(State *state, const LingLayer *layer, uint32_t rows, uint32_t routes, uint32_t sms, SparkGpuStream stream)
	{
		if constexpr ( G::kMoeInter == 80u && (G::kHidden % 64u) == 0u )
		{
			const uint32_t mean = (routes + G::kLocalExperts - 1u) / G::kLocalExperts;
			const uint32_t tile_m = mean > 32u ? 64u : (mean > 16u ? 32u : 16u);
			const uint32_t sh = (tile_m + 64u) * 160u;
			const uint32_t threads = tile_m == 16u ? 128u : 256u;
			const uint32_t id = tile_m == 64u ? LINGSKL2_ling_moe_mma_w2_k80_m64 :
				(tile_m == 32u ? LINGSKL2_ling_moe_mma_w2_k80_m32 : LINGSKL2_ling_moe_mma_w2_k80_m16);
			const uint64_t full_bytes = (uint64_t)routes * G::kHidden * sizeof(uint16_t);
			uint32_t slice_cols = G::kHidden;
			if ( full_bytes > 16u * 1024u * 1024u )
			{
				uint32_t raw_cols = ((uint32_t)((10u * 1024u * 1024u) / ((uint64_t)routes * sizeof(uint16_t))) / 256u) * 256u;
				slice_cols = raw_cols < 256u ? 256u : (raw_cols > G::kHidden ? G::kHidden : raw_cols);
			}
			uint32_t prev_cur_cols = 0u;
			for ( uint32_t col_begin = 0u; col_begin < G::kHidden; col_begin += slice_cols )
			{
				const uint32_t cur_cols = G::kHidden - col_begin < slice_cols ? G::kHidden - col_begin : slice_cols;
				if ( cur_cols != prev_cur_cols )
				{
					if ( LingSkl2Launch(LINGSKL2_glm52_build_tile_prefix_32, 1u, 32u, 0u, stream,
							state->group_row_offset, state->tile_prefix_down, LingTileShift(tile_m), cur_cols / 64u, (uint32_t)G::kLocalExperts) != SPARK_GPU_SUCCESS )
						return false;
					prev_cur_cols = cur_cols;
				}
				if ( LingSkl2Launch(id, LingPersistentBlocks(sms, sh), threads, sh, stream,
						layer->moe_w2.weight, state->expert_act, state->group_row_offset, state->tile_prefix_down,
						state->expert_out, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden, col_begin, cur_cols) != SPARK_GPU_SUCCESS ||
					LingSkl2Launch(LINGSKL2_ling_moe_finalize_warp_slice_128, (rows + 3u) / 4u, 128u, 0u, stream,
						state->expert_out, state->route_packed_row, state->route_expert, state->route_weight,
						state->shared_out, state->partial, rows, (uint32_t)G::kLocalExperts, col_begin, cur_cols,
						(uint32_t)G::kHidden, (uint32_t)(G::kExpertWeightAfterDown ? 1u : 0u)) != SPARK_GPU_SUCCESS )
					return false;
			}
			return true;
		}
		return false;
	}

	static SparkStatus Experts(State *state, const Frame &frame, const LingLayer &entry, uint32_t index)
	{
		const LingLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		const uint32_t rows = step->rows, routes = rows * G::kTopK, exact = step->commit == 0u ? 1u : 0u;
		const uint16_t *normed = state->normed;
		const float routed_limit = G::RoutedLimit(index), shared_limit = G::SharedLimit(index);
		const float rlim = routed_limit > 0.0f ? routed_limit : INFINITY;
		const float slim = shared_limit > 0.0f ? shared_limit : INFINITY;
		const LmSkinnyDenseTarget targets[2] =
		{
			{ layer->router, (uint16_t *)0, state->router_logits, G::kExperts, 0u, 0u, LmScaleTensorNone() },
			{ layer->shared_gate_up, state->shared_gate_up, (float *)0, 2u * G::kSharedRows, 0u, 0u, LmScaleTensorNone() }
		};
		if ( LinearMulti(targets, 2u, normed, rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( routes <= 32u )
		{
			if ( LingSkl2Launch(LINGSKL2_ling_group_route_small_256, 1u, LG_THREADS, 0u, stream, state->router_logits, layer->expert_bias, rows,
					(uint32_t)G::kExperts, (uint32_t)G::kGroups, (uint32_t)G::kTopkGroups, state->expert_first, (uint32_t)G::kLocalExperts,
					G::kRouteScale, step->route_fault, state->route_expert, state->route_weight, state->route_global, state->group_row_offset,
					state->route_packed_row, state->route_source_token, state->packed_weight, state->active_experts) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			constexpr uint32_t WARPS = LG_THREADS / LM_WARP_LANES;
			if ( LingSkl2Launch(LINGSKL2_ling_group_topk_256, (rows + WARPS - 1u) / WARPS, LG_THREADS, 0u, stream, state->router_logits,
					layer->expert_bias, rows, (uint32_t)G::kExperts, (uint32_t)G::kGroups, (uint32_t)G::kTopkGroups, state->expert_first,
					(uint32_t)G::kLocalExperts, G::kRouteScale, step->route_fault, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS ||
				LingSkl2Launch(LINGSKL2_ling_route_build_256, 1u, LG_THREADS, 0u, stream,
					state->route_expert, state->route_weight, routes, (uint32_t)G::kLocalExperts, (uint32_t)G::kTopK,
					state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_weight,
					state->route_global, state->active_experts) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const bool prefill_wave = PrefillWave(step);
		constexpr uint32_t kFuseSharedRows = G::kLocalExperts < G::kExperts ? 8u : 4u;
		if ( !prefill_wave && rows <= kFuseSharedRows && (layer->moe_w1.scale == 0) == (layer->moe_w3.scale == 0) &&
			(layer->moe_w1.scale == 0) == (layer->moe_w2.scale == 0) )
		{
			constexpr uint32_t W2_FLAGS = (G::kFfnSiluRounded ? 1u : 0u) | (G::kExpertWeightAfterDown ? 4u : 0u);
			if ( layer->moe_w1.scale != 0 )
			{
				if constexpr ( (G::kHidden % LG_FP8_BLOCK) == 0u && (G::kMoeInter % LG_FP8_BLOCK) == 0u )
				{
					constexpr uint32_t DN_CHUNKS = G::kMoeInter / 16u;
					constexpr uint32_t DN_LANES = DN_CHUNKS >= 32u ? 32u : (DN_CHUNKS >= 16u ? 16u : 8u);
					constexpr uint32_t DN_GROUPS = LG_THREADS / DN_LANES;
					constexpr uint32_t DN_ID = DN_LANES == 32u ? LINGSKL2_ling_moe_small_w2_fin_fp8_l32 :
						(DN_LANES == 16u ? LINGSKL2_ling_moe_small_w2_fin_fp8_l16 : LINGSKL2_ling_moe_small_w2_fin_fp8_l8);
					LaunchExactW1W3(state, layer, normed, routes, rlim, stream);
					return LingSkl2Launch(DN_ID, dim3((G::kHidden + 2u * DN_GROUPS - 1u) / (2u * DN_GROUPS), rows), LG_THREADS, 0u, stream,
						layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert,
						state->route_weight, state->shared_gate_up, layer->shared_down, state->partial,
						(uint32_t)G::kMoeInter, (uint32_t)G::kHidden, (uint32_t)G::kSharedRows, (uint32_t)G::kLocalExperts, W2_FLAGS, slim) == SPARK_GPU_SUCCESS ?
						SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
				}
			}
			else
			{
				constexpr uint32_t DN_CHUNKS = G::kMoeInter / 8u;
				constexpr uint32_t DN_LANES = DN_CHUNKS >= 32u ? 32u : (DN_CHUNKS >= 16u ? 16u : 8u);
				constexpr uint32_t DN_GROUPS = LG_THREADS / DN_LANES;
				constexpr uint32_t DN_ID = DN_LANES == 32u ? LINGSKL2_ling_moe_small_w2_fin_bf16_l32 :
					(DN_LANES == 16u ? LINGSKL2_ling_moe_small_w2_fin_bf16_l16 : LINGSKL2_ling_moe_small_w2_fin_bf16_l8);
				if constexpr ( G::kLocalExperts == G::kExperts )
				{
					constexpr uint32_t UP_FLAGS = (G::kFfnSiluRounded ? 1u : 0u) | (!G::kExpertWeightAfterDown ? 2u : 0u);
					(void)LingSkl2Launch(LINGSKL2_ling_moe_packed_w1w3_bf16_256,
						dim3((G::kMoeInter + 15u) / 16u, routes), LG_THREADS, 0u, stream,
						layer->moe_w1.weight, layer->moe_w3.weight, normed, state->packed_weight,
						state->route_global, state->route_source_token, state->group_row_offset, state->expert_act,
						(uint32_t)G::kHidden, (uint32_t)G::kMoeInter, (uint32_t)G::kLocalExperts, UP_FLAGS, rlim);
				}
				else
					LaunchExactW1W3(state, layer, normed, routes, rlim, stream);
				return LingSkl2Launch(DN_ID, dim3((G::kHidden + 2u * DN_GROUPS - 1u) / (2u * DN_GROUPS), rows), LG_THREADS, 0u, stream,
					layer->moe_w2.weight, (const float *)0, state->expert_act, state->route_packed_row, state->route_expert,
					state->route_weight, state->shared_gate_up, layer->shared_down, state->partial,
					(uint32_t)G::kMoeInter, (uint32_t)G::kHidden, (uint32_t)G::kSharedRows, (uint32_t)G::kLocalExperts, W2_FLAGS, slim) == SPARK_GPU_SUCCESS ?
					SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
			}
		}
		if ( LingSkl2Launch(LINGSKL2_ling_silu_mul_limit_256, rows, LG_THREADS, 0u, stream, state->shared_gate_up,
				state->shared_act, (uint32_t)G::kSharedRows, (uint32_t)(G::kFfnSiluRounded ? 1u : 0u), slim) != SPARK_GPU_SUCCESS ||
			Linear(layer->shared_down, state->shared_act, state->shared_out, rows, G::kSharedRows, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const LmLocalExpertRoutes expert_routes = CudaStageBuildExpertRoutes<LmLocalExpertRoutes>(state, rows, G::kTopK, G::kLocalExperts, step->multiprocessors);
		const uint32_t expected_local = (uint32_t)(((uint64_t)routes * G::kLocalExperts + G::kExperts - 1u) / G::kExperts);
		const bool use_exact_moe = !prefill_wave && (exact != 0u || (G::kLocalExperts == G::kExperts ? (rows <= 64u) : (expected_local <= G::kLocalExperts)));
		const bool use_solar_mma = exact == 0u && G::kMoeInter == 80u && (prefill_wave || rows >= 256u);
		bool fused_up_done = false;
		if ( (layer->moe_w1.scale == 0) == (layer->moe_w3.scale == 0) )
		{
			if ( !use_exact_moe && (G::kMoeInter != 80u || use_solar_mma) )
				fused_up_done = LaunchMmaW1W3(state, layer, normed, expected_local, step->multiprocessors, rlim, stream);
			if ( !fused_up_done && use_exact_moe &&
				(layer->moe_w1.scale == 0 || (G::kHidden % LG_FP8_BLOCK) == 0u) )
			{
				LaunchExactW1W3(state, layer, normed, routes, rlim, stream);
				fused_up_done = true;
			}
		}
		if ( !fused_up_done )
		{
			constexpr uint32_t SFLAGS = (G::kFfnSiluRounded ? 1u : 0u) | (!G::kExpertWeightAfterDown ? 2u : 0u);
			if ( ExpertUp(expert_routes, layer->moe_w1, normed, state->expert_gate, G::kHidden, G::kMoeInter, exact, stream, prefill_wave) != LM_LAUNCH_OK ||
				ExpertUp(expert_routes, layer->moe_w3, normed, state->expert_up, G::kHidden, G::kMoeInter, exact, stream, prefill_wave) != LM_LAUNCH_OK ||
				LingSkl2Launch(LINGSKL2_ling_silu_clamp_packed_256, dim3(LmVecBlocks<LG_THREADS>(G::kMoeInter), routes), LG_THREADS, 0u, stream,
					state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, (uint32_t)G::kLocalExperts,
					state->expert_act, (uint32_t)G::kMoeInter, SFLAGS, rlim) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( use_solar_mma && layer->moe_w2.scale == 0 &&
			LaunchSolarW2AndFinalize(state, layer, rows, routes, step->multiprocessors, stream) )
			return SPARK_STATUS_OK;
		if ( use_exact_moe && (layer->moe_w2.scale == 0 || (G::kMoeInter % LG_FP8_BLOCK) == 0u) )
			LaunchExactW2(state, layer, routes, stream);
		else if ( ExpertDown(expert_routes, layer->moe_w2, state->expert_act, state->expert_out, G::kMoeInter, G::kHidden, exact, stream, prefill_wave) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return LingSkl2Launch(LINGSKL2_ling_moe_local_finalize_256, dim3(LmVecBlocks<LG_THREADS>(G::kHidden), rows), LG_THREADS, 0u, stream,
			state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, state->shared_out,
			state->partial, (uint32_t)G::kTopK, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden,
			(uint32_t)(G::kExpertWeightAfterDown ? 1u : 0u)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	static SparkStatus Begin(State *state, const SparkStageRunnerStep *step, void *stream, Frame *frame)
	{
		if ( step->tree != 0u && G::kVerifyRows == 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		const SparkStatus status = CudaStageCheckTreeBegin(step, true, state->kda_snapshots);
		return status != SPARK_STATUS_OK ? status : CudaStage<LingModel>::Begin(state, step, stream, frame);
	}

	static SparkStatus RmsNorm(State *state, const Frame &frame, const float *weight)
	{
		return LingSkl2Launch(G::kNormRoundFirst ? LINGSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 : LINGSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8,
			frame.step->rows, LG_THREADS, 0u, frame.stream, frame.step->hidden_bf16, (const uint16_t *)0, weight, (uint16_t *)0, state->normed,
			(uint32_t)G::kHidden, (uint32_t)G::kHidden, G::kNormEpsilon) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	static SparkStatus AddRmsNorm(State *state, const Frame &frame, const float *weight)
	{
		return LingSkl2Launch(G::kNormRoundFirst ? LINGSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 : LINGSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8,
			frame.step->rows, LG_THREADS, 0u, frame.stream, frame.step->hidden_bf16, state->partial, weight, frame.step->hidden_bf16, state->normed,
			(uint32_t)G::kHidden, (uint32_t)G::kHidden, G::kNormEpsilon) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	static SparkStatus AllReduce(State *state, const Frame &frame) { return CudaStageAllReduceSum(state, frame.stream, state->partial, frame.step->rows); }

	static SparkStatus AddRows(State *state, const Frame &frame)
	{
		return LingSkl2Launch(LINGSKL2_ling_add_rows_256, dim3(LmVecBlocks<LG_THREADS>(G::kHidden), frame.step->rows), LG_THREADS, 0u,
			frame.stream, frame.step->hidden_bf16, state->partial, (uint32_t)(G::kHidden >> 3u)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	static SparkStatus KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
	{
		State *state = (State *)model;
		SparkGpuStream stream = (SparkGpuStream)stream_void;
		const uint32_t rows = step->rows, sequences = step->sequences;
		if ( G::kVerifyRows == 0u || kept == 0 || rows == 0u || rows > G::kVerifyRows || sequences == 0u || sequences > state->slots )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
		{
			const LingLayer *layer = &state->layers[index];
			if ( index % G::kPeriod == G::kPhase )
				continue;
			uint8_t *state_pool = state->kda_state + (uint64_t)layer->recurrent_index * state->slots * state->kda_state_bytes;
			uint16_t *window = state->kda_window + (uint64_t)layer->recurrent_index * state->slots * (state->kda_window_bytes / sizeof(uint16_t));
			if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences )
				(void)LingSkl2Launch(LINGSKL2_ling_kda_conv_split_serial_256,
					dim3(sequences, (S::kKdaChannels + LG_THREADS - 1u) / LG_THREADS), LG_THREADS, 0u, stream,
					window, step->recurrent_index, step->sequence_row_begin, kept, ReplayQkv(state, layer), layer->kda_conv,
					state->query, state->key, state->value, (uint32_t)S::kKdaChannels, (uint32_t)S::kKdaWidth, sequences, 1u,
					(uint32_t)(G::kKdaConvRoundedSum ? 1u : 0u), step->sequence_row_indices, (const uint32_t *)0);
			else
				(void)LingSkl2Launch(LINGSKL2_ling_kda_conv_split_tiled_256,
					dim3(sequences, (S::kKdaChannels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS),
					LM_CAUSAL_CONV_TILE_THREADS, 0u, stream, window, step->recurrent_index, step->sequence_row_begin, kept, ReplayQkv(state, layer),
					layer->kda_conv, state->query, state->key, state->value, (uint16_t *)0, (uint32_t)S::kKdaChannels, (uint32_t)S::kKdaWidth,
					sequences, 1u, (uint32_t)(G::kKdaConvRoundedSum ? 1u : 0u), step->sequence_row_indices);
			LM_LAUNCH((LmDeltaRuleColumnKernel<LG_THREADS,G::kKdaDim,G::kKdaDim,float>), dim3(sequences,S::kKdaRankHeads,G::kKdaDim / LM_WARP_LANES),
				LM_DELTA_COLUMN_THREADS, 0, stream, state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index, step->sequence_row_begin,
				kept, state->query, state->key, state->value, ReplayRetention(state, layer), ReplayWriteGate(state, layer), state->kda_mixed,
				S::kKdaRankHeads, 1u, sequences, 1u, step->sequence_row_indices, 0, 0, 0);
		}
		if ( step->tree != 0u )
		{
			if ( sequences != 1u || step->slots == 0 || step->sequence_of_row == 0 || step->sequence_row_indices == 0 )
				SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
			CudaStageKeepMoveViews<typename S::Kv, LG_THREADS>(state, state->kv_views, S::kAttnLayers, S::kSlot, G::kVerifyRows, step, kept, stream);
		}
		return CudaStageLaunched();
	}

	static uint64_t Plan(State *state, uint8_t *base, uint32_t lane)
	{
		const uint64_t rows = state->max_rows, slots = lane == 0u ? state->slots : 0u, routes = rows * G::kTopK, groups = G::kLocalExperts + 2u;
		const uint64_t degree = state->tp_degree, verify_rows = lane == 0u ? G::kVerifyRows : 0u;
		const uint64_t width = rows * G::kHidden * sizeof(uint16_t);
		const CudaStageSlice plan[] =
		{
			{ (void **)&state->normed, width },
			{ (void **)&state->partial, width },
			{ (void **)&state->qkv, rows * S::kKdaChannels * sizeof(uint16_t) },
			{ (void **)&state->kda_low_f, rows * G::kKdaRank * sizeof(uint16_t) },
			{ (void **)&state->kda_low_g, rows * G::kKdaRank * sizeof(uint16_t) },
			{ (void **)&state->decay_logit, rows * S::kKdaWidth * sizeof(uint16_t) },
			{ (void **)&state->kda_gate, rows * S::kKdaWidth * sizeof(uint16_t) },
			{ (void **)&state->beta, rows * S::kKdaRankHeads * sizeof(uint16_t) },
			{ (void **)&state->query, rows * S::kKdaWidth * sizeof(uint16_t) },
			{ (void **)&state->key, rows * S::kKdaWidth * sizeof(uint16_t) },
			{ (void **)&state->value, rows * S::kKdaWidth * sizeof(uint16_t) },
			{ (void **)&state->retention, rows * S::kKdaWidth * sizeof(float) },
			{ (void **)&state->write_gate, rows * S::kKdaRankHeads * sizeof(float) },
			{ (void **)&state->kda_mixed, rows * S::kKdaWidth * sizeof(uint16_t) },
			{ (void **)&state->replay_qkv, (uint64_t)S::kKdaLayers * verify_rows * S::kKdaChannels * sizeof(uint16_t) },
			{ (void **)&state->replay_retention, (uint64_t)S::kKdaLayers * verify_rows * S::kKdaWidth * sizeof(float) },
			{ (void **)&state->replay_write_gate, (uint64_t)S::kKdaLayers * verify_rows * S::kKdaRankHeads * sizeof(float) },
			{ (void **)&state->kda_snapshots, verify_rows != 0u ? LmDeltaRuleSnapshotBytes(S::kKdaRankHeads, G::kKdaDim, G::kKdaDim) : 0u },
			{ (void **)&state->mla_q_resid, rows * G::kQLora * sizeof(uint16_t) },
			{ (void **)&state->mla_q, rows * S::kMlaRankHeads * S::kQkDim * sizeof(uint16_t) },
			{ (void **)&state->mla_latent_query, rows * S::kMlaRankHeads * G::kLatent * sizeof(uint16_t) },
			{ (void **)&state->mla_query, rows * S::kMlaRankHeads * S::kSlot * sizeof(uint16_t) },
			{ (void **)&state->mla_kv, rows * S::kSlot * sizeof(uint16_t) },
			{ (void **)&state->mla_gathered, (uint64_t)state->tp_degree * rows * S::kMlaRankHeads * S::kSlot * sizeof(uint16_t) },
			{ (void **)&state->attn_send, (uint64_t)state->tp_degree * state->partial_stride * sizeof(float) },
			{ (void **)&state->attn_received, (uint64_t)state->tp_degree * state->partial_stride * sizeof(float) },
			{ (void **)&state->gqa_local, rows * S::kGqaRankFused * sizeof(uint16_t) },
			{ (void **)&state->gqa_gathered, degree * rows * S::kGqaRankFused * sizeof(uint16_t) },
			{ (void **)&state->gqa_full, rows * S::kGqaFused * sizeof(uint16_t) },
			{ (void **)&state->gqa_query, rows * S::kGqaWidth * sizeof(uint16_t) },
			{ (void **)&state->gqa_slot, S::kGqa ? rows * S::kSlot * sizeof(uint16_t) : 0u },
			{ (void **)&state->gqa_gate, rows * S::kGqaRankWidth * sizeof(uint16_t) },
			{ (void **)&state->gqa_merged, rows * S::kGqaRankWidth * sizeof(uint16_t) },
			{ (void **)&state->mla_latent, rows * S::kMlaRankHeads * G::kLatent * sizeof(uint16_t) },
			{ (void **)&state->mla_value, rows * S::kMlaRankHeads * G::kValueDim * sizeof(uint16_t) },
			{ (void **)&state->mla_gate, rows * S::kMlaRankHeads * sizeof(uint16_t) },
			{ (void **)&state->gate_up, rows * 2u * state->ffn_rows * sizeof(uint16_t) },
			{ (void **)&state->intermediate, rows * state->ffn_rows * sizeof(uint16_t) },
			{ (void **)&state->router_logits, rows * G::kExperts * sizeof(float) },
			{ (void **)&state->route_expert, routes * sizeof(uint32_t) },
			{ (void **)&state->route_global, routes * sizeof(uint32_t) },
			{ (void **)&state->route_weight, routes * sizeof(float) },
			{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) },
			{ (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
			{ (void **)&state->route_source_token, routes * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) },
			{ (void **)&state->active_experts, (G::kLocalExperts + 1u) * sizeof(uint32_t) },
			{ (void **)&state->packed_weight, routes * sizeof(float) },
			{ (void **)&state->expert_gate, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_up, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_act, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_out, routes * G::kHidden * sizeof(uint16_t) },
			{ (void **)&state->shared_gate_up, rows * 2u * G::kSharedRows * sizeof(uint16_t) },
			{ (void **)&state->shared_act, rows * G::kSharedRows * sizeof(uint16_t) },
			{ (void **)&state->shared_out, width },
			{ (void **)&state->kda_state, (uint64_t)S::kKdaLayers * slots * state->kda_state_bytes },
			{ (void **)&state->kda_window, (uint64_t)S::kKdaLayers * slots * state->kda_window_bytes },
			{ (void **)&state->gather_seq, sizeof(uint32_t) },
			{ (void **)&state->gather_offset, (uint64_t)state->slots * sizeof(uint32_t) },
			{ (void **)&state->gather_prior_ctx, (uint64_t)state->slots * sizeof(uint32_t) },
			{ (void **)&state->gather_total_ctx, (uint64_t)state->slots * sizeof(uint32_t) },
			{ (void **)&state->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
		};
		return CudaStagePlace(plan, base);
	}

	static SparkStatus Shape(State *state)
	{
		state->kda_state_bytes = (uint64_t)S::kKdaRankHeads * G::kKdaDim * G::kKdaDim * sizeof(float);
		state->kda_window_bytes = (uint64_t)S::kKdaChannels * G::kConv * sizeof(uint16_t);
		state->partial_stride = CudaStageRecordStride(state->max_rows, S::kGqa ?
			LmGqaShardRecordFloats(G::kGqaHeads, G::kGqaHeadDim, state->tp_degree) : S::kMlaRankHeads * S::kRecord, G::kHidden);
		return SPARK_STATUS_OK;
	}

	static uint32_t Accepts(const SparkStageRunnerConfiguration *configuration)
	{
		return configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ||
			configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	}

	static SparkStatus Config(State *state, const SparkStageRunnerConfiguration *configuration)
	{
		const uint32_t expected_first = G::kLocalExperts == G::kExperts ? 0u : configuration->tp_rank * G::kLocalExperts;
		const CudaStagePackCheck checks[] =
		{
			{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", G::kHidden }, { "layers", G::kLayers },
			{ "vocab_rows", G::kVocab / configuration->tp_degree }, { "experts", G::kExperts }, { "local_experts", G::kLocalExperts },
			{ "expert_first", expected_first }, { "top_k", G::kTopK }
		};
		const SparkStatus status = CudaStagePackExpect(G::Tag(), &state->pack, checks);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( SparkNamedPackConfigU32(&state->pack, "ffn_rows", &state->ffn_rows) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( G::kDenseLayers != 0u && (state->ffn_rows == 0u || state->ffn_rows % 64u != 0u) )
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		state->expert_first = expected_first;
		if ( S::kGqa && LmGqaShardGeometryValid(G::kGqaHeads, G::kGqaKvHeads, G::kGqaHeadDim, state->tp_degree) == 0u )
		{
			fprintf(stderr, "%s: %u query heads over %u KV heads do not shard over %u ranks\n", G::Tag(), G::kGqaHeads, G::kGqaKvHeads, state->tp_degree);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus Head(State *state, SparkStageRunnerModelGeometry *geometry)
	{
		geometry->tree_verify = G::kVerifyRows != 0u ? 1u : 0u;
		geometry->head_norm_round_first = G::kNormRoundFirst ? 1u : 0u;
		return CudaStage<LingModel>::HeadCheck(state, geometry, false, false, true);
	}

	template<class T>
	static void Tensor(CudaStageTensors *tensors, const char *name, const char *kind, T **field, uint64_t bytes) { tensors->Add(name, kind, bytes, field); }

	static SparkStatus AddWeight(State *state, CudaStageTensors *tensors, uint32_t index, const char *name, LingWeight *field, uint64_t rows,
		uint32_t columns)
	{
		char full_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		SparkNamedPackEntry entry;
		snprintf(full_name, sizeof(full_name), "layers.%u.%s", index, name);
		if ( SparkNamedPackEntryLoad(&state->pack, full_name, &entry) == SPARK_STATUS_OK && strcmp(entry.kind, "fp8_e4m3") == 0 )
			return tensors->AddFp8Block(G::Tag(), index, name, rows, columns, LG_FP8_BLOCK, &field->weight, &field->scale);
		field->scale = 0;
		tensors->Add(name, "bf16", rows * columns * sizeof(uint16_t), &field->weight);
		return SPARK_STATUS_OK;
	}

	static SparkStatus LayerTensors(State *state, uint32_t index, CudaStageTensors *tensors)
	{
		LingLayer *layer = &state->layers[index];
		SparkStatus status = SPARK_STATUS_OK;
		Tensor(tensors, "input_norm", "f32", &layer->input_norm, (uint64_t)G::kHidden * sizeof(float));
		Tensor(tensors, "post_norm", "f32", &layer->post_norm, (uint64_t)G::kHidden * sizeof(float));
		if ( index % G::kPeriod == G::kPhase )
		{
			if constexpr ( S::kGqa )
			{
				Tensor(tensors, "gqa_qkv", "bf16", &layer->gqa_qkv, (uint64_t)S::kGqaRankFused * G::kHidden * sizeof(uint16_t));
				Tensor(tensors, "gqa_gate", "bf16", &layer->gqa_gate, (uint64_t)S::kGqaRankWidth * G::kHidden * sizeof(uint16_t));
				Tensor(tensors, "gqa_out", "bf16", &layer->gqa_out, (uint64_t)G::kHidden * S::kGqaRankWidth * sizeof(uint16_t));
			}
			else
			{
				if constexpr ( G::kQLora != 0u )
				{
					if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "mla_q_a", &layer->mla_q_a, G::kQLora, G::kHidden);
					Tensor(tensors, "mla_q_norm", "f32", &layer->mla_q_norm, (uint64_t)G::kQLora * sizeof(float));
					if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "mla_q_b", &layer->mla_q_b, (uint64_t)S::kMlaRankHeads * S::kQkDim, G::kQLora);
				}
				else if ( status == SPARK_STATUS_OK )
					status = AddWeight(state, tensors, index, "mla_q", &layer->mla_q, (uint64_t)S::kMlaRankHeads * S::kQkDim, G::kHidden);
				if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "mla_kv_a", &layer->mla_kv_a, S::kSlot, G::kHidden);
				Tensor(tensors, "mla_kv_norm", "f32", &layer->mla_kv_norm, (uint64_t)G::kLatent * sizeof(float));
				Tensor(tensors, "mla_uk", "bf16", &layer->mla_uk, (uint64_t)S::kMlaRankHeads * G::kLatent * G::kNope * sizeof(uint16_t));
				Tensor(tensors, "mla_uv", "bf16", &layer->mla_uv, (uint64_t)S::kMlaRankHeads * G::kValueDim * G::kLatent * sizeof(uint16_t));
				Tensor(tensors, "mla_gate", "bf16", &layer->mla_gate, (uint64_t)S::kMlaRankHeads * G::kHidden * sizeof(uint16_t));
				if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "mla_out", &layer->mla_out, G::kHidden, S::kMlaRankHeads * G::kValueDim);
			}
		}
		else
		{
			if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "kda_qkv", &layer->kda_qkv, S::kKdaChannels, G::kHidden);
			if ( G::kKdaRank != 0u && status == SPARK_STATUS_OK )
				status = AddWeight(state, tensors, index, "kda_f_a", &layer->kda_f_a, G::kKdaRank, G::kHidden);
			if ( status == SPARK_STATUS_OK )
				status = AddWeight(state, tensors, index, "kda_f", &layer->kda_f, S::kKdaWidth, G::kKdaRank != 0u ? G::kKdaRank : G::kHidden);
			if ( G::kKdaRank != 0u && status == SPARK_STATUS_OK )
				status = AddWeight(state, tensors, index, "kda_g_a", &layer->kda_g_a, G::kKdaRank, G::kHidden);
			if ( status == SPARK_STATUS_OK )
				status = AddWeight(state, tensors, index, "kda_g", &layer->kda_g, S::kKdaWidth, G::kKdaRank != 0u ? G::kKdaRank : G::kHidden);
			Tensor(tensors, "kda_beta", "bf16", &layer->kda_beta, (uint64_t)S::kKdaRankHeads * G::kHidden * sizeof(uint16_t));
			Tensor(tensors, "kda_conv", "bf16", &layer->kda_conv, (uint64_t)S::kKdaChannels * G::kConv * sizeof(uint16_t));
			Tensor(tensors, "kda_a_log", "f32", &layer->kda_a_log, (uint64_t)S::kKdaRankHeads * sizeof(float));
			Tensor(tensors, "kda_dt_bias", "f32", &layer->kda_dt_bias, (uint64_t)S::kKdaWidth * sizeof(float));
			Tensor(tensors, "kda_norm", "bf16", &layer->kda_norm, (uint64_t)G::kKdaDim * sizeof(uint16_t));
			if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "kda_out", &layer->kda_out, G::kHidden, S::kKdaWidth);
		}
		if ( index < G::kDenseLayers )
		{
			if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "ffn_gate_up", &layer->ffn_gate_up, (uint64_t)2u * state->ffn_rows, G::kHidden);
			if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "ffn_down", &layer->ffn_down, G::kHidden, state->ffn_rows);
		}
		else
		{
			Tensor(tensors, "router", "bf16", &layer->router, (uint64_t)G::kExperts * G::kHidden * sizeof(uint16_t));
			Tensor(tensors, "expert_bias", "f32", &layer->expert_bias, (uint64_t)G::kExperts * sizeof(float));
			if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "moe_w1", &layer->moe_w1, (uint64_t)G::kLocalExperts * G::kMoeInter, G::kHidden);
			if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "moe_w3", &layer->moe_w3, (uint64_t)G::kLocalExperts * G::kMoeInter, G::kHidden);
			if ( status == SPARK_STATUS_OK ) status = AddWeight(state, tensors, index, "moe_w2", &layer->moe_w2, (uint64_t)G::kLocalExperts * G::kHidden, G::kMoeInter);
			Tensor(tensors, "shared_gate_up", "bf16", &layer->shared_gate_up, (uint64_t)2u * G::kSharedRows * G::kHidden * sizeof(uint16_t));
			Tensor(tensors, "shared_down", "bf16", &layer->shared_down, (uint64_t)G::kSharedRows * G::kHidden * sizeof(uint16_t));
		}
		return status;
	}

	static SparkStatus Arrange(State *state)
	{
		uint32_t attention = 0u, kda = 0u;
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
		{
			if ( index % G::kPeriod == G::kPhase )
				state->layers[index].kv_index = attention++;
			else
				state->layers[index].recurrent_index = kda++;
		}
		return SPARK_STATUS_OK;
	}

	static uint32_t RecurrentParts(const State *state, CudaStageRecurrent *parts)
	{
		parts[0] = { state->kda_state, state->kda_state_bytes, S::kKdaLayers };
		parts[1] = { (uint8_t *)state->kda_window, state->kda_window_bytes, S::kKdaLayers };
		return 2u;
	}

	static uint32_t ReportFields(const State *state, CudaStageReportField *fields)
	{
		return CudaStageStandardReport(state, fields, state->ffn_rows, state->expert_first);
	}
};
