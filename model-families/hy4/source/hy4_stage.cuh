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
#include "inference/kernels/formats/mxfp8.cuh"
#include "inference/kernels/frame_error.cuh"
#include "inference/kernels/hc.cuh"
#include "inference/kernels/index_score.cuh"
#include "inference/kernels/index_select.cuh"
#include "inference/kernels/index_shard.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/project_chain.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/scale.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_exact.cuh"
#include "inference/kernels/topk_exact_plan.h"
#include "inference/kernels/topk_group.cuh"
#include "runtime/gemm.cuh"

#include "sparkpipe/spark_hy4_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_hy4_embedded.h"

#define HY_THREADS 256u
#define HY_SCALE_GROUP 32u
#define HY_FP8_BLOCK 128u
#define HY_SELECT_CHUNK 256u

struct Hy4Skl2BundleTag {};

template<typename... Args>
static inline SparkGpuError Hy4Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<Hy4Skl2BundleTag>(kHy4Skl2Cubin, sizeof(kHy4Skl2Cubin), (const char *)kHy4Skl2Manifest,
		sizeof(kHy4Skl2Manifest) - 1u, kHy4Skl2Names, (uint32_t)HY4SKL2_COUNT, id, grid, block, shared, stream, args...);
}

static inline uint32_t Hy4PersistentBlocks(uint32_t sms, uint32_t smem_bytes) { return smem_bytes <= 49152u ? sms * 2u : sms; }

struct HyMultiLinearSkl2Args
{
	const uint8_t *w[4];
	const void *sc[4];
	uint16_t *out[4];
	uint32_t n[4];
	uint32_t tprefix[5];
	uint32_t count;
};

static_assert(sizeof(HyMultiLinearSkl2Args) == 136u && alignof(HyMultiLinearSkl2Args) == 8u &&
	offsetof(HyMultiLinearSkl2Args, w) == 0u && offsetof(HyMultiLinearSkl2Args, sc) == 32u &&
	offsetof(HyMultiLinearSkl2Args, out) == 64u && offsetof(HyMultiLinearSkl2Args, n) == 96u &&
	offsetof(HyMultiLinearSkl2Args, tprefix) == 112u && offsetof(HyMultiLinearSkl2Args, count) == 132u,
	"HyMultiLinearSkl2Args matches skl2 blob[136, 8] ABI");

static_assert(sizeof(LmKvShardView) == 56u && alignof(LmKvShardView) == 8u,
	"LmKvShardView matches skl2 blob[56, 8] ABI");

static_assert(sizeof(LmKvShardGatherAllView) == 104u && alignof(LmKvShardGatherAllView) == 8u &&
	offsetof(LmKvShardGatherAllView, owner_shard) == 52u && offsetof(LmKvShardGatherAllView, keys) == 64u &&
	offsetof(LmKvShardGatherAllView, rank_stride) == 72u && offsetof(LmKvShardGatherAllView, key_offset) == 80u &&
	offsetof(LmKvShardGatherAllView, key_context) == 88u && offsetof(LmKvShardGatherAllView, key_begin) == 96u &&
	offsetof(LmKvShardGatherAllView, key_end) == 100u,
	"LmKvShardGatherAllView matches skl2 blob[104, 8] ABI");

enum HyWeightCodec : uint8_t
{
	HY_CODEC_MXFP8 = 0u,
	HY_CODEC_FP8_BLOCK128 = 1u,
	HY_CODEC_BF16 = 2u
};

template<class G>
struct HyShape : HyLayout<G>
{
	static constexpr uint32_t kRecord = LM_LATENT_SHARD_RECORD_FLOATS(G::kLatent);
	using Kv = LmKvGeometry<HyLayout<G>::kSlot * 2u, G::kPageSlots, true>;
	using IndexKv = LmKvGeometry<G::kIndexDim * 2u, G::kPageSlots, true>;
	static_assert(HyLayout<G>::kRankHeads * HyLayout<G>::kSlot <= G::kHidden, "a rank's packed queries fit one collective row");
};

typedef struct HyScaled
{
	const void *weight;
	const void *scale;
	uint8_t codec;
} HyScaled;

typedef struct HyLayer
{
	const float *attn_hc_fn;
	const float *attn_hc_base;
	const float *attn_hc_scale;
	const float *mlp_hc_fn;
	const float *mlp_hc_base;
	const float *mlp_hc_scale;
	const uint16_t *input_norm;
	const uint16_t *post_norm;
	HyScaled q_a;
	const uint16_t *q_norm;
	HyScaled q_b;
	HyScaled kv_a;
	const uint16_t *kv_norm;
	const uint16_t *uk;
	const uint16_t *uv;
	HyScaled gate;
	HyScaled out;
	const float *sinks;
	HyScaled index_q;
	HyScaled index_k;
	const float *index_k_norm;
	const float *index_k_bias;
	const uint16_t *index_weights;
	HyScaled ffn_gate_up;
	HyScaled ffn_down;
	const uint16_t *router;
	const float *router_bias;
	HyScaled moe_w1;
	HyScaled moe_w3;
	HyScaled moe_w2;
	HyScaled shared_gate_up;
	HyScaled shared_down;
	uint32_t index_slot;
} HyLayer;

template<class G>
struct HyState : CudaStagePackState
{
	uint32_t ffn_rows;
	uint32_t shared_rows;
	uint32_t expert_first;
	uint32_t context_capacity;
	uint32_t local_capacity;
	uint32_t bitmap_words;
	uint32_t indexing_units_max;
	uint64_t partial_stride;
	HyLayer layers[G::kLayers];
	const float *head_hc_fn;
	const float *head_hc_base;
	const float *head_hc_scale;
	uint16_t *streams;
	float *hc_post;
	float *hc_partial;
	uint16_t *normed;
	uint16_t *partial;
	uint16_t *q_resid;
	uint16_t *q;
	uint16_t *query;
	uint16_t *kv;
	uint16_t *gathered;
	float *send;
	float *received;
	uint16_t *latent;
	uint16_t *value;
	uint16_t *gate;
	uint16_t *index_q;
	uint16_t *index_k;
	float *index_weights;
	float *index_scores;
	uint32_t *index_bitmaps;
	uint32_t *selected;
	uint32_t *split_positions;
	uint32_t *split_offsets;
	uint32_t *gather_seq;
	uint32_t *gather_offset;
	uint32_t *gather_context;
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
	float *packed_weight;
	uint16_t *expert_gate;
	uint16_t *expert_up;
	uint16_t *expert_act;
	uint16_t *expert_out;
	uint16_t *shared_gate_up;
	uint16_t *shared_act;
	uint16_t *shared_out;
	LmKvShardView kv_views[G::kLayers];
	LmKvShardView index_views[G::kIndexLayers];
};


template<class G>
struct HyModel : CudaStage<HyModel<G>>
{
	using S = HyShape<G>;
	using State = HyState<G>;
	using Layer = HyLayer;
	using Schedule = HySchedule<G, HyModel>;
	using Kv = CudaStageKv<CudaStageKvViews<typename S::Kv, &State::kv_views, 0u, G::kLayers>,
		CudaStageKvViews<typename S::IndexKv, &State::index_views, 1u, G::kIndexLayers>>;
	using LaneShared = CudaStageFields<&State::kv_error>;

	static constexpr bool kLanes = true;
	static constexpr bool kKeepRows = true;
	static constexpr bool kFusedPostNorm = true;
	static constexpr uint32_t kTpDegree = G::kTpDegree;
	static constexpr uint32_t kHidden = G::kHidden;
	static constexpr uint32_t kVocab = G::kVocab;
	static constexpr uint32_t kLayers = G::kLayers;
	static constexpr float kEpsilon = G::kEpsilon;
	static constexpr uint32_t kPackAlignment = HY_PACK_ALIGNMENT;

	struct Frame
	{
		const SparkStageRunnerStep *step;
		SparkGpuStream stream;
	};

	static const char *Tag(void) { return G::Tag(); }
	static const char *ReportTag(void) { return G::ReportTag(); }
	static const char *WeightdModel(void) { return G::Name(); }
	static LmScaleTensor Scales(const HyScaled &weight, uint32_t groups, uint32_t rows, uint32_t input_dimension)
	{
		if ( weight.codec == HY_CODEC_FP8_BLOCK128 )
			return LmScaleTensorBuild(weight.scale, LM_SCALE_ENCODING_F32, groups, rows, input_dimension, 1u, HY_FP8_BLOCK);
		if ( weight.codec == HY_CODEC_MXFP8 )
			return LmScaleTensorBuild(weight.scale, LM_SCALE_ENCODING_UE8M0, groups, rows, input_dimension, 1u, HY_SCALE_GROUP);
		return LmScaleTensorNone();
	}

	template<class Fn>
	static auto DispatchFormat(uint8_t codec, Fn fn)
	{
		if ( codec == HY_CODEC_BF16 ) return fn(LmBf16Format{});
		if ( codec == HY_CODEC_FP8_BLOCK128 ) return fn(LmFp8{});
		return fn(LmMxfp8{});
	}

	static int32_t SkinnyMulti(uint8_t codec, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *source, uint32_t rows,
		uint32_t input_dimension, SparkGpuStream stream, uint32_t exact, uint32_t skip_part = LM_SKINNY_MULTI_MAX,
		const SparkStageRunnerStep *skip_step = 0, uint32_t skip_max_context = 0u)
	{
		const uint32_t *seq = skip_step != 0 ? skip_step->sequence_of_row : (const uint32_t *)0;
		const uint32_t *ctx = skip_step != 0 ? skip_step->context_length : (const uint32_t *)0;
		const uint32_t *pos = skip_step != 0 ? skip_step->positions : (const uint32_t *)0;
		return DispatchFormat(codec, [&](auto fmt)
		{
			return LmSkinnyDenseMulti<decltype(fmt)>(targets, count, source, rows, input_dimension, stream, exact, 0u, skip_part, seq, ctx, pos, skip_max_context);
		});
	}

	static bool PrefillUnified(const SparkStageRunnerStep *step) { return CudaStagePrefillUnified(step); }

	static int32_t DispatchMultiLinearMma(bool fp8_f32, const HyScaled *weights, uint16_t *const *dests, const uint32_t *dims, uint32_t count,
		const uint16_t *source, uint32_t rows, uint32_t K, SparkGpuStream stream)
	{
		uint32_t n64 = 0u, n128 = 0u;
		for ( uint32_t t = 0u; t < count; ++t )
		{
			n64 += (dims[t] + 63u) / 64u;
			n128 += (dims[t] + 127u) / 128u;
		}
		const bool use_128 = rows > 96u && n128 * ((rows + 127u) / 128u) >= 48u;
		const uint32_t tile_n = use_128 ? 128u : 64u;
		HyMultiLinearSkl2Args args = {};
		args.count = count;
		args.tprefix[0] = 0u;
		for ( uint32_t t = 0u; t < count; ++t )
		{
			args.w[t] = (const uint8_t *)weights[t].weight;
			args.sc[t] = weights[t].scale;
			args.out[t] = dests[t];
			args.n[t] = dims[t];
			args.tprefix[t + 1u] = args.tprefix[t] + (dims[t] + tile_n - 1u) / tile_n;
		}
		uint32_t tile_m = 64u, stages = 2u;
		uint32_t id = fp8_f32 ? HY4SKL2_hy4_multi_linear_fp8_64x64 : HY4SKL2_hy4_multi_linear_mxfp8_64x64;
		if ( use_128 )
		{
			tile_m = 128u;
			id = fp8_f32 ? HY4SKL2_hy4_multi_linear_fp8_128x128 : HY4SKL2_hy4_multi_linear_mxfp8_128x128;
		}
		else if ( rows <= 16u )
		{
			tile_m = 16u;
			stages = 3u;
			id = fp8_f32 ? HY4SKL2_hy4_multi_linear_fp8_16x64 : HY4SKL2_hy4_multi_linear_mxfp8_16x64;
		}
		else if ( rows <= 48u || n64 * ((rows + 63u) / 64u) < 48u )
		{
			tile_m = 32u;
			stages = 3u;
			id = fp8_f32 ? HY4SKL2_hy4_multi_linear_fp8_32x64 : HY4SKL2_hy4_multi_linear_mxfp8_32x64;
		}
		const uint32_t smem_bytes = stages * (tile_m * 256u + tile_n * 128u);
		const dim3 grid(args.tprefix[args.count], (rows + tile_m - 1u) / tile_m);
		return Hy4Skl2Launch(id, grid, 256u, smem_bytes, stream, args, source, rows, K) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}

	static int32_t Linear(const HyScaled &weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
		uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t skip_max_context = 0u)
	{
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const bool prefill = PrefillUnified(step);
		const uint32_t min_n_16 = weight.codec == HY_CODEC_BF16 ? 4096u : 2048u;
		const bool force_stream = prefill || (exact == 0u && (rows > 16u || (rows > 8u && output_dimension >= min_n_16)));
		if ( !force_stream && skip_max_context != 0u && rows == 1u )
		{
			const LmSkinnyDenseTarget target = { weight.weight, destination, (float *)0, output_dimension, output_dimension, 0u,
				Scales(weight, 1u, output_dimension, input_dimension) };
			const int32_t status = SkinnyMulti(weight.codec, &target, 1u, source, rows, input_dimension, stream, exact, 0u, step, skip_max_context);
			if ( status != LM_LAUNCH_ERR_SHAPE )
				return status;
		}
		if ( force_stream )
		{
			if ( weight.codec == HY_CODEC_MXFP8 && input_dimension >= 2048u && (input_dimension % 128u) == 0u &&
				output_dimension >= 1536u && (output_dimension & 1u) == 0u )
			{
				const HyScaled w1[1] = { weight };
				uint16_t *d1[1] = { destination };
				const uint32_t n1[1] = { output_dimension };
				return DispatchMultiLinearMma(false, w1, d1, n1, 1u, source, rows, input_dimension, stream);
			}
			const LmScaleTensor scale = Scales(weight, 1u, output_dimension, input_dimension);
			const int32_t status = DispatchFormat(weight.codec, [&](auto fmt)
			{
				return LmStreamGemmDense<decltype(fmt)>(weight.weight, scale, source, destination, (float *)0, rows, input_dimension,
					output_dimension, 0u, 0u, step->multiprocessors, stream);
			});
			if ( status != LM_LAUNCH_ERR_SHAPE )
				return status;
		}
		const LmScaleTensor scale = Scales(weight, 1u, output_dimension, input_dimension);
		return DispatchFormat(weight.codec, [&](auto fmt)
		{
			return LmDenseRows<decltype(fmt)>(weight.weight, scale, source, destination, (float *)0, rows, input_dimension, output_dimension,
				exact, step->multiprocessors, stream);
		});
	}

	static int32_t LinearPair(const HyScaled &first, const HyScaled &second, const uint16_t *source, uint16_t *first_destination,
		uint16_t *second_destination, uint32_t rows, uint32_t input_dimension, uint32_t first_dimension, uint32_t second_dimension,
		const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t row_exact = step->commit == 0u ? 1u : 0u;
		const uint32_t pair_rows = first.codec == HY_CODEC_BF16 ? 16u : 8u;
		if ( !PrefillUnified(step) && first.codec == second.codec && (rows <= pair_rows || row_exact != 0u) )
		{
			const LmSkinnyDenseTarget targets[2] = {
				{ first.weight, first_destination, (float *)0, first_dimension, first_dimension, 0u, Scales(first, 1u, first_dimension, input_dimension) },
				{ second.weight, second_destination, (float *)0, second_dimension, second_dimension, 0u, Scales(second, 1u, second_dimension, input_dimension) }
			};
			const int32_t status = SkinnyMulti(first.codec, targets, 2u, source, rows, input_dimension, stream, row_exact);
			if ( status != LM_LAUNCH_ERR_SHAPE )
				return status;
		}
		const int32_t status = Linear(first, source, first_destination, rows, input_dimension, first_dimension, step, stream);
		return status != LM_LAUNCH_OK ? status : Linear(second, source, second_destination, rows, input_dimension, second_dimension, step, stream);
	}

	static int32_t Dense16(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32, uint32_t rows,
		uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t skip_max_context = 0u)
	{
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const bool prefill = PrefillUnified(step);
		const bool force_stream = prefill || (exact == 0u && (rows > 16u || (rows > 8u && output_dimension >= 4096u)));
		if ( !force_stream && skip_max_context != 0u && rows == 1u )
		{
			LmSkinnyArguments args;
			memset(&args, 0, sizeof(args));
			args.weight = (const uint8_t *)weight;
			args.activation = source;
			args.output_bf16 = destination;
			args.output_f32 = destination_f32;
			args.scale = LmScaleTensorNone();
			args.rows = rows;
			args.input_dimension = input_dimension;
			args.output_dimension = output_dimension;
			args.skip_sequence_of_row = step->sequence_of_row;
			args.skip_context_length = step->context_length;
			args.skip_row_position = step->positions;
			args.skip_max_context = skip_max_context;
			const int32_t status = LmSkinnyLaunch<LmBf16Format>(&args, stream, exact);
			if ( status != LM_LAUNCH_ERR_SHAPE )
				return status;
		}
		if ( force_stream )
		{
			const int32_t status = LmStreamGemmDense<LmBf16Format>(weight, LmScaleTensorNone(), source, destination, destination_f32, rows,
				input_dimension, output_dimension, 0u, 0u, step->multiprocessors, stream);
			if ( status != LM_LAUNCH_ERR_SHAPE )
				return status;
		}
		return LmDenseRows<LmBf16Format>(weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension, output_dimension,
			exact, step->multiprocessors, stream);
	}

	template<class Format>
	static int32_t ExpertProjectionFormat(const LmLocalExpertRoutes &routes, const HyScaled &weight, const uint16_t *activation, uint16_t *output,
		uint32_t down, uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, SparkGpuStream stream, uint32_t force_stream = 0u)
	{
		const LmScaleTensor scale = Scales(weight, G::kLocalExperts, output_dimension, input_dimension);
		if ( exact == 0u && (routes.rows >= 16u || force_stream != 0u) )
		{
			const uint32_t expected_local = (uint32_t)(((uint64_t)routes.routes * G::kLocalExperts + G::kExperts - 1u) / G::kExperts);
			const int32_t launch = LmStreamGemmGrouped<Format>(weight.weight, scale, activation, output, routes.group_row_offset,
				down != 0u ? (const uint32_t *)0 : routes.route_source_token, routes.local_experts, expected_local, input_dimension, output_dimension,
				routes.multiprocessors, stream);
			if ( launch != LM_LAUNCH_ERR_SHAPE )
				return launch;
		}
		return down != 0u ? LmLocalExpertsDown<Format>(routes, weight.weight, scale, activation, output, input_dimension, output_dimension, stream, exact) :
			LmLocalExpertsUp<Format>(routes, weight.weight, scale, activation, output, input_dimension, output_dimension, stream, exact);
	}

	static int32_t ExpertProjection(const LmLocalExpertRoutes &routes, const HyScaled &weight, const uint16_t *activation, uint16_t *output, uint32_t down,
		uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, SparkGpuStream stream, uint32_t force_stream = 0u)
	{
		return DispatchFormat(weight.codec, [&](auto fmt)
		{
			return ExpertProjectionFormat<decltype(fmt)>(routes, weight, activation, output, down, input_dimension, output_dimension, exact, stream, force_stream);
		});
	}

	static SparkStatus MergeSelected(State *state, SparkKvShard shard, const uint2 *candidates, uint64_t rank_stride, uint32_t keep,
		const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t rows = step->rows;
		for ( uint32_t first = 0u; first < rows; first += HY_SELECT_CHUNK )
		{
			const uint32_t count = rows - first < HY_SELECT_CHUNK ? rows - first : HY_SELECT_CHUNK;
			if ( LmIndexSelectMergeLaunch<LM_INDEX_SELECT_THREADS>(candidates + (uint64_t)first * keep, rank_stride, shard, keep,
					step->sequence_of_row + first, step->context_length, step->positions + first, G::kIndexTopk, G::kIndexTopk, count,
					state->bitmap_words, state->index_bitmaps, state->selected + (uint64_t)first * G::kIndexTopk, state->kv_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( Hy4Skl2Launch(HY4SKL2_hy4_split_selected_256, rows, HY_THREADS, 0u, stream, shard.degree, shard.rank, shard.grain,
				state->selected, step->sequence_of_row, step->context_length, step->positions, (uint32_t)G::kIndexTopk,
				state->split_positions, state->split_offsets) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus ProjectAttnIn(State *state, const HyLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, bool has_idx,
		bool host_dense)
	{
		const uint32_t rows = step->rows, exact = step->commit == 0u ? 1u : 0u;
		const bool prefill = PrefillUnified(step);
		bool gate_done = false, idx_k_done = false, q_kv_done = false, kv_done = false;
		const uint32_t multi_rows = layer->q_a.codec == HY_CODEC_BF16 ? 16u : 8u;
		if ( !prefill && (rows <= multi_rows || exact != 0u) )
		{
			LmSkinnyDenseTarget targets[4];
			uint32_t count = 0u;
			if ( layer->q_a.codec == layer->kv_a.codec )
			{
				targets[count++] = { layer->q_a.weight, state->q_resid, (float *)0, G::kQLora, G::kQLora, 0u, Scales(layer->q_a, 1u, G::kQLora, G::kHidden) };
				targets[count++] = { layer->kv_a.weight, state->kv, (float *)0, S::kSlot, S::kSlot, 0u, Scales(layer->kv_a, 1u, S::kSlot, G::kHidden) };
				const bool add_gate = layer->gate.codec == layer->q_a.codec;
				if ( add_gate )
					targets[count++] = { layer->gate.weight, state->gate, (float *)0, S::kRankHeads * G::kValueDim, S::kRankHeads * G::kValueDim, 0u,
						Scales(layer->gate, 1u, S::kRankHeads * G::kValueDim, G::kHidden) };
				const bool add_ik = has_idx && layer->index_k.codec == layer->q_a.codec;
				if ( add_ik )
					targets[count++] = { layer->index_k.weight, state->index_k, (float *)0, G::kIndexDim, G::kIndexDim, 0u,
						Scales(layer->index_k, 1u, G::kIndexDim, G::kHidden) };
				if ( SkinnyMulti(layer->q_a.codec, targets, count, state->normed, rows, G::kHidden, stream, exact) == LM_LAUNCH_OK )
				{
					q_kv_done = true;
					kv_done = true;
					gate_done = add_gate;
					idx_k_done = add_ik;
				}
			}
		}
		else if ( (prefill || (exact == 0u && rows > 8u)) && layer->q_a.codec != HY_CODEC_BF16 && layer->q_a.codec == layer->kv_a.codec &&
			(G::kHidden % 128u) == 0u )
		{
			HyScaled ws[4];
			uint16_t *ds[4];
			uint32_t ns[4];
			uint32_t count = 0u;
			ws[count] = layer->q_a; ds[count] = state->q_resid; ns[count++] = G::kQLora;
			ws[count] = layer->kv_a; ds[count] = state->kv; ns[count++] = S::kSlot;
			const bool add_gate = layer->gate.codec == layer->q_a.codec;
			if ( add_gate )
			{
				ws[count] = layer->gate; ds[count] = state->gate; ns[count++] = S::kRankHeads * G::kValueDim;
			}
			const bool add_ik = has_idx && layer->index_k.codec == layer->q_a.codec;
			if ( add_ik )
			{
				ws[count] = layer->index_k; ds[count] = state->index_k; ns[count++] = G::kIndexDim;
			}
			const int32_t status = DispatchMultiLinearMma(layer->q_a.codec == HY_CODEC_FP8_BLOCK128, ws, ds, ns, count, state->normed, rows, G::kHidden, stream);
			if ( status != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			q_kv_done = true;
			kv_done = true;
			gate_done = add_gate;
			idx_k_done = add_ik;
		}
		else if ( !prefill && exact == 0u && rows <= 16u && has_idx && layer->kv_a.codec == layer->index_k.codec )
		{
			const LmSkinnyDenseTarget targets[2] = {
				{ layer->kv_a.weight, state->kv, (float *)0, S::kSlot, S::kSlot, 0u, Scales(layer->kv_a, 1u, S::kSlot, G::kHidden) },
				{ layer->index_k.weight, state->index_k, (float *)0, G::kIndexDim, G::kIndexDim, 0u, Scales(layer->index_k, 1u, G::kIndexDim, G::kHidden) }
			};
			if ( SkinnyMulti(layer->kv_a.codec, targets, 2u, state->normed, rows, G::kHidden, stream, 0u) == LM_LAUNCH_OK )
			{
				kv_done = true;
				idx_k_done = true;
			}
		}
		if ( !q_kv_done )
		{
			if ( kv_done )
			{
				if ( Linear(layer->q_a, state->normed, state->q_resid, rows, G::kHidden, G::kQLora, step, stream) != LM_LAUNCH_OK )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( LinearPair(layer->q_a, layer->kv_a, state->normed, state->q_resid, state->kv, rows, G::kHidden, G::kQLora, S::kSlot, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( !gate_done && Linear(layer->gate, state->normed, state->gate, rows, G::kHidden, S::kRankHeads * G::kValueDim, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( has_idx && !idx_k_done && Linear(layer->index_k, state->normed, state->index_k, rows, G::kHidden, G::kIndexDim, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( has_idx && !host_dense )
		{
			if ( !prefill && (rows <= 64u || exact != 0u) )
			{
				if ( Hy4Skl2Launch(HY4SKL2_glm52_index_head_skip_256, dim3(G::kIndexHeads, (rows + 7u) / 8u), HY_THREADS, 0u, stream,
						layer->index_weights, state->normed, state->index_weights, step->sequence_of_row, step->context_length, step->positions,
						rows, (uint32_t)G::kHidden, (uint32_t)G::kIndexHeads, (uint32_t)G::kIndexTopk) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( Dense16(layer->index_weights, state->normed, (uint16_t *)0, state->index_weights, rows, G::kHidden, G::kIndexHeads, step, stream,
					rows == 1u ? G::kIndexTopk : 0u) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus Attention(State *state, const Frame &frame, const HyLayer &entry, uint32_t index)
	{
		const HyLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		const uint32_t rows = step->rows, degree = state->tp_degree, exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_unified = PrefillUnified(step);
		const uint32_t force_mma = prefill_unified ? 1u : 0u;
		const uint64_t unit_bytes = (uint64_t)G::kHidden * sizeof(uint16_t);
		const uint64_t record_unit = unit_bytes / sizeof(float);
		const uint64_t partial_stride = ((uint64_t)rows * S::kRankHeads * S::kRecord + record_unit - 1u) / record_unit * record_unit;
		const LmKvShardView *view = &state->kv_views[index];
		const bool has_idx = G::IndexerLayer(index);
		const bool host_dense = step->gather_context != 0u && step->gather_context <= G::kIndexTopk;
		const bool run_idx = has_idx && !host_dense;
		SparkStatus status;
		if ( state->kv_attached == 0u || partial_stride > state->partial_stride )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		status = ProjectAttnIn(state, layer, step, stream, has_idx, host_dense);
		if ( status != SPARK_STATUS_OK )
			return status;
		const float log2_theta = log2f(G::kRopeTheta);
		if ( Hy4Skl2Launch(HY4SKL2_bf16_rmsnorm_pdl_bf16x8, rows, HY_THREADS, 0u, stream, state->q_resid, layer->q_norm, state->q_resid,
				(uint32_t)G::kQLora, (uint32_t)G::kQLora, G::kEpsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( Linear(layer->q_b, state->q_resid, state->q, rows, G::kQLora, S::kRankHeads * S::kQkDim, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( run_idx )
		{
			if ( !prefill_unified && (rows <= 8u || exact != 0u) )
			{
				const dim3 g((S::kIndexWidth + 7u) / 8u, (rows + 7u) / 8u);
				SparkGpuError err;
				if ( layer->index_q.codec == HY_CODEC_BF16 )
					err = Hy4Skl2Launch(HY4SKL2_g5n_index_q_exact_skip_128, g, 128u, 0u, stream, layer->index_q.weight, state->q_resid,
						state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, (uint32_t)G::kQLora,
						(uint32_t)S::kIndexWidth, (uint32_t)G::kIndexTopk);
				else
					err = Hy4Skl2Launch(layer->index_q.codec == HY_CODEC_FP8_BLOCK128 ? HY4SKL2_glm52_index_q_exact_skip_fp8_128 :
						HY4SKL2_hy4_index_q_exact_skip_mxfp8_128, g, 128u, 0u, stream, layer->index_q.weight, layer->index_q.scale,
						state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows,
						(uint32_t)G::kQLora, (uint32_t)S::kIndexWidth, (uint32_t)G::kIndexTopk);
				if ( err != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( !prefill_unified && exact == 0u && rows <= 64u )
			{
				const dim3 grid(S::kIndexWidth / 64u, (rows + 15u) / 16u);
				SparkGpuError err;
				if ( layer->index_q.codec == HY_CODEC_BF16 )
					err = Hy4Skl2Launch(HY4SKL2_hy4_index_q_mma_skip_bf16_256, grid, LM_STREAM_THREADS, 0u, stream, layer->index_q.weight,
						state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows,
						(uint32_t)G::kQLora, (uint32_t)S::kIndexWidth, (uint32_t)G::kIndexTopk);
				else
					err = Hy4Skl2Launch(layer->index_q.codec == HY_CODEC_FP8_BLOCK128 ? HY4SKL2_hy4_index_q_mma_skip_fp8_256 :
						HY4SKL2_hy4_index_q_mma_skip_mxfp8_256, grid, LM_STREAM_THREADS, 0u, stream, layer->index_q.weight,
						layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length,
						step->positions, rows, (uint32_t)G::kQLora, (uint32_t)S::kIndexWidth, (uint32_t)G::kIndexTopk);
				if ( err != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( Linear(layer->index_q, state->q_resid, state->index_q, rows, G::kQLora, S::kIndexWidth, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( rows == 1u && !prefill_unified )
		{
			if ( Hy4Skl2Launch(HY4SKL2_glm52_kv_b_key_rope_b1_32, dim3(G::kLatent / 16u, S::kRankHeads), 32u, 0u, stream, state->q, layer->uk,
					step->positions, (const float *)0, state->query, (uint32_t)G::kNope, (uint32_t)G::kLatent, (uint32_t)S::kQkDim,
					0u, 3u, log2_theta) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( LmPerHeadProjectChainLaunch<HY_THREADS, G::kNope, G::kLatent, S::kQkDim, 0u, S::kSlot>(state->q, layer->uk, state->query, S::kRankHeads,
					rows, stream, exact, force_mma) != SPARK_GPU_SUCCESS ||
				Hy4Skl2Launch(HY4SKL2_glm52_prefill_extract_rope_256, (rows + 1u) / 2u, HY_THREADS, 0u, stream, state->q, state->query,
					step->positions, (const float *)0, rows, (uint32_t)S::kQkDim, (uint32_t)G::kNope, (uint32_t)S::kSlot,
					(uint32_t)G::kLatent, log2_theta, 6u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const uint32_t gather_ctx = step->gather_context != 0u && step->gather_context <= state->context_capacity ? step->gather_context : 0u;
		const uint32_t old_ctx = gather_ctx > rows ? gather_ctx - rows : 0u;
		const uint64_t select_rows_max = (((uint64_t)state->max_rows + degree - 1u) / degree) * degree;
		const uint64_t comm_min = (uint64_t)degree * state->partial_stride * sizeof(float);
		const uint64_t cand_min = select_rows_max * G::kIndexTopk * sizeof(uint2);
		const uint64_t send_cap_bytes = comm_min > cand_min ? comm_min : cand_min;
		const uint32_t sparse_blocks = (rows + 3u) / 4u;
		const uint32_t union_cap = 4u * G::kIndexTopk;
		const uint64_t union_entries = (uint64_t)sparse_blocks * union_cap;
		const uint64_t pos_bytes = ((union_entries * sizeof(uint32_t) + 127u) / 128u) * 128u;
		const uint64_t mask_bytes = ((union_entries * sizeof(uint8_t) + 127u) / 128u) * 128u;
		const uint64_t cnt_bytes = (uint64_t)sparse_blocks * sizeof(uint32_t);
		const bool union_fits = pos_bytes + mask_bytes + cnt_bytes <= send_cap_bytes;
		const uint32_t prior_ctx = (!host_dense && !union_fits) ? gather_ctx : old_ctx;
		const uint32_t prior_local_keys = prior_ctx != 0u ? SparkKvShardGatherKeys(view->shard, prior_ctx) : 0u;
		const uint32_t kv_pack_units = prior_local_keys != 0u ?
			(uint32_t)(((uint64_t)prior_local_keys * S::Kv::kSlotBytes + unit_bytes - 1u) / unit_bytes) : 0u;
		const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes;
		const uint32_t select_slice = (rows + degree - 1u) / degree;
		const uint32_t idx_keep = gather_ctx != 0u ?
			(SparkKvShardGatherKeys(view->shard, gather_ctx) < G::kIndexTopk ? SparkKvShardGatherKeys(view->shard, gather_ctx) : G::kIndexTopk) : 0u;
		const bool idx_fits = host_dense || (uint64_t)degree * select_slice * idx_keep * sizeof(uint2) <= send_cap_bytes;
		const bool use_kv_gather = prefill_unified && gather_ctx >= rows && kv_pack_units <= state->indexing_units_max &&
			kv_rank_stride <= send_cap_bytes && idx_fits;
		CudaStageRowState(state, index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( Hy4Skl2Launch(HY4SKL2_hy4_kv_prep_store_256, rows, HY_THREADS, 0u, stream, state->kv, layer->kv_norm, step->positions,
				step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, *view, (uint32_t)(use_kv_gather ? 1u : 0u),
				G::kEpsilon, log2_theta) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( has_idx )
		{
			const LmKvShardView *idx_view = &state->index_views[layer->index_slot];
			const float weight_scale = (float)(1.0 / sqrt((double)G::kIndexHeads) / sqrt((double)G::kIndexDim));
			const dim3 igrid = host_dense ? dim3(rows) : dim3(G::kIndexHeads + 1u, rows);
			if ( Hy4Skl2Launch(HY4SKL2_hy4_index_prep_store_128, igrid, 128u, 0u, stream, state->index_q, state->index_k,
					layer->index_k_norm, layer->index_k_bias, state->index_weights, step->positions,
					step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, step->context_length, *idx_view,
					(uint32_t)(host_dense ? 1u : 0u), (uint32_t)G::kIndexHeads, (uint32_t)G::kIndexTopk, weight_scale,
					G::kIndexNormEpsilon, log2_theta) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		CudaStageRowState(state, index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( use_kv_gather )
		{
			if ( run_idx )
			{
				const LmKvShardView *idx_view = &state->index_views[layer->index_slot];
				const uint32_t local_keys = SparkKvShardGatherKeys(idx_view->shard, gather_ctx);
				const uint32_t score_stride = local_keys > 0u && local_keys <= state->local_capacity ? local_keys : state->local_capacity;
				const uint32_t keep = score_stride < G::kIndexTopk ? score_stride : G::kIndexTopk;
				uint2 *cand_local = (uint2 *)state->received;
				if ( LmWeightedSparseScoreLaunch<typename S::IndexKv, G::kIndexHeads, G::kIndexDim, LmKvShardView, false, float>(state->index_q,
						state->index_weights, *idx_view, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, 1.0f,
						state->index_scores, stream, (const uint32_t *)0, (const uint32_t *)0, G::kIndexTopk) != SPARK_GPU_SUCCESS ||
					LmIndexSelectLocalLaunch<LM_INDEX_SELECT_THREADS>(idx_view->shard, state->index_scores, score_stride, step->sequence_of_row,
						step->context_length, step->positions, keep, G::kIndexTopk, rows, cand_local, state->kv_error, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( degree > 1u )
				{
					const uint32_t padded_rows = select_slice * degree;
					if ( padded_rows > rows )
					{
						const uint64_t pad_elems = (uint64_t)(padded_rows - rows) * keep;
						if ( Hy4Skl2Launch(HY4SKL2_g5n_pad_candidates_256, (uint32_t)((pad_elems + HY_THREADS - 1u) / HY_THREADS), HY_THREADS, 0u,
								stream, cand_local, rows, padded_rows, keep) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
					status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, 2u * select_slice, 2u * keep,
						state->received, state->send);
					if ( status != SPARK_STATUS_OK )
						return status;
					const uint32_t own_first = state->tp_rank * select_slice;
					const uint32_t own_rows = own_first < rows ? (rows - own_first < select_slice ? rows - own_first : select_slice) : 0u;
					for ( uint32_t first = 0u; first < own_rows; first += HY_SELECT_CHUNK )
					{
						const uint32_t count = own_rows - first < HY_SELECT_CHUNK ? own_rows - first : HY_SELECT_CHUNK;
						if ( LmIndexSelectMergeLaunch<LM_INDEX_SELECT_THREADS>((const uint2 *)state->send + (uint64_t)first * keep,
								(uint64_t)select_slice * keep, idx_view->shard, keep, step->sequence_of_row + own_first + first,
								step->context_length, step->positions + own_first + first, G::kIndexTopk, G::kIndexTopk, count,
								state->bitmap_words, state->index_bitmaps, state->split_positions + (uint64_t)first * G::kIndexTopk,
								state->kv_error, stream) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
					status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, select_slice, 2u * G::kIndexTopk,
						state->split_positions, state->selected);
					if ( status != SPARK_STATUS_OK )
						return status;
				}
				else
				{
					for ( uint32_t first = 0u; first < rows; first += HY_SELECT_CHUNK )
					{
						const uint32_t count = rows - first < HY_SELECT_CHUNK ? rows - first : HY_SELECT_CHUNK;
						if ( LmIndexSelectMergeLaunch<LM_INDEX_SELECT_THREADS>(cand_local + (uint64_t)first * keep, (uint64_t)rows * keep,
								idx_view->shard, keep, step->sequence_of_row + first, step->context_length, step->positions + first, G::kIndexTopk,
								G::kIndexTopk, count, state->bitmap_words, state->index_bitmaps, state->selected + (uint64_t)first * G::kIndexTopk,
								state->kv_error, stream) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
				}
			}
			LmKvShardGatherAllView all_view = {};
			if ( prior_ctx != 0u )
			{
				if ( Hy4Skl2Launch(HY4SKL2_g5n_gather_meta_32, 1u, 32u, 0u, stream, step->sequence_of_row, prior_ctx, state->gather_seq,
						state->gather_offset, state->gather_context) != SPARK_GPU_SUCCESS ||
					LmKvShardGatherPackLaunch<typename S::Kv, HY_THREADS>(*view, state->gather_seq, state->gather_offset, state->gather_context, 1u,
						prior_local_keys, (uint8_t *)state->send, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, state->send, state->gathered);
				if ( status != SPARK_STATUS_OK )
					return status;
				if ( LmKvShardGatherAllViewInitialize<typename S::Kv>(&all_view, view->pages, view->shard, (const uint8_t *)state->gathered,
						kv_rank_stride, state->gather_offset, state->gather_context) != 0 )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			const uint64_t local_partial_stride = (uint64_t)rows * S::kRankHeads * S::kRecord;
			const float *rank_sinks = layer->sinks + (uint64_t)state->tp_rank * S::kRankHeads;
			if ( !host_dense )
			{
				if ( union_fits )
				{
					uint8_t *ubase = (uint8_t *)state->received;
					uint32_t *u_pos = (uint32_t *)ubase;
					uint8_t *u_mask = ubase + pos_bytes;
					uint32_t *u_cnt = (uint32_t *)(ubase + pos_bytes + mask_bytes);
					constexpr uint32_t sp_shared = LmPrefillAttnSharedBytes<S::kSlot, LM_PREFILL_ATTN_QUERIES>();
					if ( has_idx )
					{
						if ( Hy4Skl2Launch(HY4SKL2_k3_fill_dense_selected_256, rows, HY_THREADS, 0u, stream,
								step->sequence_of_row, step->context_length, step->positions, state->selected, (uint32_t)G::kIndexTopk) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
						(void)LM_LAUNCH_DEPENDENT((LmPrefillSparseUnionKernel<4u, G::kIndexTopk>), sparse_blocks, LM_PREFILL_UNION_THREADS, 0, stream,
							state->selected, step->positions, rows, (const uint32_t *)0, union_cap, u_pos, u_mask, u_cnt);
						if ( CudaStageLaunched() != SPARK_STATUS_OK )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
					if ( Hy4Skl2Launch(HY4SKL2_hy4_gather_prefill_sparse_256, sparse_blocks, LM_PREFILL_ATTN_THREADS, sp_shared, stream,
							state->query, all_view, state->kv, old_ctx, step->sequence_of_row, step->positions, rank_sinks,
							(float)(1.0 / sqrt((double)S::kQkDim)), state->latent, rows, u_pos, u_mask, u_cnt, union_cap) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				else
				{
					if ( Hy4Skl2Launch(HY4SKL2_hy4_split_selected_256, rows, HY_THREADS, 0u, stream, all_view.shard.degree, all_view.shard.rank,
							all_view.shard.grain, state->selected, step->sequence_of_row, step->context_length, step->positions,
							(uint32_t)G::kIndexTopk, state->split_positions, state->split_offsets) != SPARK_GPU_SUCCESS ||
						LmLatentShardAttendHeadsLaunch<typename S::Kv, LmKvShardGatherAllView, G::kLatent, G::kRope>(all_view, state->query,
							(uint64_t)rows * S::kRankHeads * S::kSlot, S::kRankHeads, S::kRankHeads, step->sequence_of_row, step->context_length,
							step->positions, state->selected, G::kIndexTopk, G::kIndexTopk, (float)(1.0 / sqrt((double)S::kQkDim)), state->send,
							local_partial_stride, S::kRankHeads, 1u, rows, stream, state->split_positions, state->split_offsets, 4u) != SPARK_GPU_SUCCESS ||
						LmLatentShardMergeLaunch<G::kLatent>(state->send, local_partial_stride, 1u, S::kRankHeads, state->latent, rows, stream,
							rank_sinks) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
			else
			{
				const uint32_t dense_blocks = (rows + 3u) / 4u;
				constexpr uint32_t dn_shared = LmPrefillAttnSharedBytes<S::kSlot, LM_PREFILL_ATTN_QUERIES>();
				if ( Hy4Skl2Launch(HY4SKL2_hy4_gather_prefill_dense_256, dense_blocks, LM_PREFILL_ATTN_THREADS, dn_shared, stream,
						state->query, all_view, state->kv, old_ctx, step->sequence_of_row, step->positions, rank_sinks,
						(float)(1.0 / sqrt((double)S::kQkDim)), state->latent, rows, (const uint32_t *)0, (const uint8_t *)0,
						(const uint32_t *)0, 0u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		else
		{
			uint64_t query_stride = (uint64_t)rows * S::kRankHeads * S::kSlot;
			if ( run_idx )
			{
				const LmKvShardView *idx_view = &state->index_views[layer->index_slot];
				const uint32_t ctx = step->gather_context != 0u && step->gather_context <= state->context_capacity ? step->gather_context : state->context_capacity;
				const uint32_t local_keys = SparkKvShardGatherKeys(idx_view->shard, ctx);
				const uint32_t score_stride = local_keys > 0u && local_keys <= state->local_capacity ? local_keys : state->local_capacity;
				const uint32_t keep = score_stride < G::kIndexTopk ? score_stride : G::kIndexTopk;
				const uint64_t cand_offset = (uint64_t)rows * S::kRankHeads * S::kSlot * sizeof(uint16_t);
				const uint32_t gather_units = (uint32_t)((cand_offset + (uint64_t)rows * keep * sizeof(uint2) + unit_bytes - 1u) / unit_bytes);
				uint2 *cand_local = (uint2 *)((uint8_t *)state->query + cand_offset);
				const uint32_t *forks = step->tree != 0u ? step->fork_positions : (const uint32_t *)0;
				const uint32_t *offs = step->tree != 0u ? step->slot_offsets : (const uint32_t *)0;
				SparkGpuError score_err;
				if ( rows <= 8u )
				{
					const uint32_t raw_bx = (score_stride + LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS - 1u) /
						(LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS);
					const uint32_t bx = raw_bx < 48u ? raw_bx : 48u;
					score_err = Hy4Skl2Launch(HY4SKL2_glm52_index_score_skip_h32_r1, dim3(bx, rows), LM_INDEX_SCORE_THREADS, 0u, stream, state->index_q,
						state->index_weights, *idx_view, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, 1.0f,
						state->index_scores, forks, offs, (uint32_t)G::kIndexTopk);
				}
				else
				{
					const uint32_t raw_bx = (score_stride + LM_INDEX_SCORE_TILE_POSITIONS - 1u) / LM_INDEX_SCORE_TILE_POSITIONS;
					const uint32_t bx = raw_bx < 48u ? raw_bx : 48u;
					const uint32_t by = (rows + LM_INDEX_SCORE_WARPS - 1u) / LM_INDEX_SCORE_WARPS;
					score_err = Hy4Skl2Launch(HY4SKL2_glm52_index_score_skip_h32_r8, dim3(bx, by), LM_INDEX_SCORE_THREADS, 0u, stream,
						state->index_q, state->index_weights, *idx_view, step->sequence_of_row, step->context_length, step->positions, rows,
						score_stride, 1.0f, state->index_scores, forks, offs, (uint32_t)G::kIndexTopk);
				}
				if ( score_err != SPARK_GPU_SUCCESS ||
					LmIndexSelectLocalLaunch<LM_INDEX_SELECT_THREADS>(idx_view->shard, state->index_scores, score_stride, step->sequence_of_row,
						step->context_length, step->positions, keep, G::kIndexTopk, rows, cand_local, state->kv_error, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, gather_units, 0u, state->query, state->gathered);
				if ( status != SPARK_STATUS_OK )
					return status;
				query_stride = (uint64_t)gather_units * G::kHidden;
				status = MergeSelected(state, idx_view->shard, (const uint2 *)((const uint8_t *)state->gathered + cand_offset),
					(uint64_t)gather_units * (unit_bytes / sizeof(uint2)), keep, step, stream);
				if ( status != SPARK_STATUS_OK )
					return status;
			}
			else
			{
				status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, S::kRankHeads * S::kSlot, state->query, state->gathered);
				if ( status != SPARK_STATUS_OK )
					return status;
			}
			if ( LmLatentShardAttendHeadsLaunch<typename S::Kv, LmKvShardView, G::kLatent, G::kRope>(*view, state->gathered, query_stride, S::kRankHeads,
					S::kRankHeads * degree, step->sequence_of_row, step->context_length, step->positions, host_dense ? (const uint32_t *)0 : state->selected,
					G::kIndexTopk, G::kIndexTopk, (float)(1.0 / sqrt((double)S::kQkDim)), state->send, partial_stride, S::kRankHeads, 1u, rows, stream,
					host_dense ? (const uint32_t *)0 : state->split_positions, host_dense ? (const uint32_t *)0 : state->split_offsets, 4u,
					step->tree != 0u ? step->fork_positions : (const uint32_t *)0, step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->send,
				state->received);
			if ( status != SPARK_STATUS_OK )
				return status;
			if ( LmLatentShardMergeLaunch<G::kLatent>(state->received, partial_stride, degree, S::kRankHeads, state->latent, rows, stream,
					layer->sinks + (uint64_t)state->tp_rank * S::kRankHeads) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		SparkGpuError uv_err = SPARK_GPU_SUCCESS;
		if ( rows == 1u && !prefill_unified )
			uv_err = Hy4Skl2Launch(HY4SKL2_glm52_kv_b_value_b1_gate_32, dim3(G::kValueDim / 16u, S::kRankHeads), 32u, 0u, stream,
				state->latent, layer->uv, state->gate, state->value, (uint32_t)G::kLatent, (uint32_t)G::kValueDim, (uint32_t)G::kValueDim, 0u, 2u);
		else if ( !prefill_unified && rows <= LM_PROJECT_CHAIN_ROWS )
		{
			const uint32_t cid = rows == 2u ? HY4SKL2_glm52_kv_b_value_chain_r2 :
				(rows <= 4u ? HY4SKL2_glm52_kv_b_value_chain_r4 : HY4SKL2_glm52_kv_b_value_chain_r8);
			const uint32_t cth = rows == 2u ? 64u : 128u;
			uv_err = Hy4Skl2Launch(cid, dim3(G::kValueDim / 16u, S::kRankHeads), cth, 0u, stream, state->latent, layer->uv, state->gate,
				state->value, (uint32_t)S::kRankHeads, rows, (uint32_t)G::kLatent, (uint32_t)G::kValueDim, (uint32_t)G::kValueDim, 0u, 2u);
		}
		else if ( exact == 0u )
			uv_err = Hy4Skl2Launch(HY4SKL2_glm52_kv_b_value_mma_gate_128, dim3(G::kValueDim / LM_PROJECT_MMA_OUTPUTS, S::kRankHeads,
				(rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS), LM_PROJECT_MMA_THREADS, 0u, stream, state->latent, layer->uv,
				state->gate, state->value, (uint32_t)S::kRankHeads, rows, (uint32_t)G::kLatent, (uint32_t)G::kValueDim, (uint32_t)G::kValueDim,
				0u, 2u);
		else
		{
			if ( LmPerHeadProjectChainLaunch<HY_THREADS, G::kLatent, G::kValueDim>(state->latent, layer->uv, state->value, S::kRankHeads, rows, stream,
					exact, force_mma) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			uv_err = Hy4Skl2Launch(HY4SKL2_ling_output_gate_256, rows, HY_THREADS, 0u, stream, state->value, state->gate,
				(uint32_t)(S::kRankHeads * G::kValueDim));
		}
		if ( uv_err != SPARK_GPU_SUCCESS ||
			Linear(layer->out, state->value, state->partial, rows, S::kRankHeads * G::kValueDim, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Dense(State *state, const Frame &frame, const HyLayer &entry)
	{
		const HyLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		const uint32_t rows = step->rows;
		if ( Linear(layer->ffn_gate_up, state->normed, state->gate_up, rows, G::kHidden, 2u * state->ffn_rows, step, stream) != LM_LAUNCH_OK ||
			Hy4Skl2Launch(HY4SKL2_ling_silu_mul_limit_256, rows, HY_THREADS, 0u, stream, state->gate_up, state->intermediate,
				state->ffn_rows, 0u, INFINITY) != SPARK_GPU_SUCCESS ||
			Linear(layer->ffn_down, state->intermediate, state->partial, rows, state->ffn_rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus LaunchFusedMoeMma(uint32_t id, uint32_t tile_m, uint32_t stages, const State *state, const HyLayer *layer,
		const uint16_t *normed, uint32_t expected_local, uint32_t sms, SparkGpuStream stream)
	{
		const uint32_t smem_bytes = stages * (tile_m * 256u + 2u * 64u * 128u) + (G::kLocalExperts + 1u) * (uint32_t)sizeof(uint32_t);
		uint32_t blocks = Hy4PersistentBlocks(sms, smem_bytes);
		const uint64_t tile_bound = ((uint64_t)expected_local / tile_m + G::kLocalExperts) * (G::kMoeInter / 64u);
		if ( tile_bound < blocks )
			blocks = (uint32_t)tile_bound;
		return Hy4Skl2Launch(id, blocks, 256u, smem_bytes, stream, layer->moe_w1.weight, layer->moe_w1.scale, layer->moe_w3.weight,
			layer->moe_w3.scale, normed, state->packed_weight, state->route_source_token, state->group_row_offset, state->expert_act,
			(uint32_t)G::kLocalExperts, (uint32_t)G::kHidden, (uint32_t)G::kMoeInter, G::kSwigluLimit) == SPARK_GPU_SUCCESS ?
			SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	static SparkStatus LaunchMoeW2Mma(uint32_t id, uint32_t tile_m, uint32_t tile_n, uint32_t stages, const State *state, const HyLayer *layer,
		uint32_t expected_local, uint32_t sms, SparkGpuStream stream)
	{
		const uint32_t smem_bytes = stages * (tile_m * 256u + tile_n * 128u) + (G::kLocalExperts + 1u) * (uint32_t)sizeof(uint32_t);
		uint32_t blocks = Hy4PersistentBlocks(sms, smem_bytes);
		const uint64_t tile_bound = ((uint64_t)expected_local / tile_m + G::kLocalExperts) * (G::kHidden / tile_n);
		if ( tile_bound < blocks )
			blocks = (uint32_t)tile_bound;
		return Hy4Skl2Launch(id, blocks, 256u, smem_bytes, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act,
			state->group_row_offset, state->expert_out, (uint32_t)G::kLocalExperts, (uint32_t)G::kMoeInter, (uint32_t)G::kHidden) == SPARK_GPU_SUCCESS ?
			SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	static SparkStatus DispatchFusedMoePair(bool fp8_f32, const State *state, const HyLayer *layer, const uint16_t *normed, uint32_t expected_local,
		uint32_t sms, SparkGpuStream stream)
	{
		const uint32_t mean_rows = (expected_local + G::kLocalExperts - 1u) / G::kLocalExperts;
		SparkStatus st;
		if ( mean_rows > 40u )
			st = LaunchFusedMoeMma(fp8_f32 ? HY4SKL2_hy4_moe_mma_w1w3_fp8_m96 : HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m96, 96u, 2u, state, layer, normed, expected_local, sms, stream);
		else if ( mean_rows > 24u )
			st = LaunchFusedMoeMma(fp8_f32 ? HY4SKL2_hy4_moe_mma_w1w3_fp8_m64 : HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m64, 64u, 3u, state, layer, normed, expected_local, sms, stream);
		else if ( mean_rows > 10u )
			st = LaunchFusedMoeMma(fp8_f32 ? HY4SKL2_hy4_moe_mma_w1w3_fp8_m32 : HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m32, 32u, 2u, state, layer, normed, expected_local, sms, stream);
		else
			st = LaunchFusedMoeMma(fp8_f32 ? HY4SKL2_hy4_moe_mma_w1w3_fp8_m16 : HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m16, 16u, 2u, state, layer, normed, expected_local, sms, stream);
		if ( st != SPARK_STATUS_OK )
			return st;
		if ( mean_rows > 40u )
			return LaunchMoeW2Mma(fp8_f32 ? HY4SKL2_hy4_moe_mma_w2_fp8_m96 : HY4SKL2_hy4_moe_mma_w2_mxfp8_m96, 96u, 64u, 3u, state, layer, expected_local, sms, stream);
		if ( mean_rows > 24u )
			return LaunchMoeW2Mma(fp8_f32 ? HY4SKL2_hy4_moe_mma_w2_fp8_m64 : HY4SKL2_hy4_moe_mma_w2_mxfp8_m64, 64u, 128u, 3u, state, layer, expected_local, sms, stream);
		if ( mean_rows > 10u )
			return LaunchMoeW2Mma(fp8_f32 ? HY4SKL2_hy4_moe_mma_w2_fp8_m32 : HY4SKL2_hy4_moe_mma_w2_mxfp8_m32, 32u, 128u, 2u, state, layer, expected_local, sms, stream);
		return LaunchMoeW2Mma(fp8_f32 ? HY4SKL2_hy4_moe_mma_w2_fp8_m16 : HY4SKL2_hy4_moe_mma_w2_mxfp8_m16, 16u, 128u, 2u, state, layer, expected_local, sms, stream);
	}

	static SparkStatus SharedFfn(State *state, const HyLayer *layer, const uint16_t *normed, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t rows = step->rows, exact = step->commit == 0u ? 1u : 0u;
		const bool prefill = PrefillUnified(step);
		if ( !prefill && (rows <= 8u || exact != 0u) )
		{
			const uint32_t blocks = (state->shared_rows + 1u) / 2u;
			SparkGpuError err;
			if ( layer->shared_gate_up.codec == HY_CODEC_BF16 )
				err = Hy4Skl2Launch(HY4SKL2_hy4_shared_gate_up_silu_bf16_64, blocks, 64u, 0u, stream, layer->shared_gate_up.weight, normed,
					state->shared_act, (uint32_t)G::kHidden, state->shared_rows, rows);
			else
				err = Hy4Skl2Launch(layer->shared_gate_up.codec == HY_CODEC_FP8_BLOCK128 ? HY4SKL2_hy4_shared_gate_up_silu_fp8_64 :
					HY4SKL2_hy4_shared_gate_up_silu_mxfp8_64, blocks, 64u, 0u, stream, layer->shared_gate_up.weight,
					layer->shared_gate_up.scale, normed, state->shared_act, (uint32_t)G::kHidden, state->shared_rows, rows);
			if ( err != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( Linear(layer->shared_gate_up, normed, state->shared_gate_up, rows, G::kHidden, 2u * state->shared_rows, step, stream) != LM_LAUNCH_OK ||
				Hy4Skl2Launch(HY4SKL2_ling_silu_mul_limit_256, rows, HY_THREADS, 0u, stream, state->shared_gate_up, state->shared_act,
					state->shared_rows, 0u, INFINITY) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( Linear(layer->shared_down, state->shared_act, state->shared_out, rows, state->shared_rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Experts(State *state, const Frame &frame, const HyLayer &entry)
	{
		const HyLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		const uint32_t rows = step->rows, routes = rows * G::kTopK, exact = step->commit == 0u ? 1u : 0u;
		const uint16_t *normed = state->normed;
		if ( Dense16(layer->router, normed, (uint16_t *)0, state->router_logits, rows, G::kHidden, G::kExperts, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t tile_m = LmLaunchGroupedTileM(rows, G::kTopK, G::kLocalExperts + 1u);
		const uint32_t n_up = (G::kMoeInter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
		const uint32_t n_down = (G::kHidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
		if ( routes <= 32u )
		{
			if ( Hy4Skl2Launch(HY4SKL2_hy4_sigmoid_route_small_256, 1u, HY_THREADS, 0u, stream, state->router_logits, layer->router_bias,
					rows, (uint32_t)G::kExperts, state->expert_first, (uint32_t)G::kLocalExperts, G::kRouteScale, step->route_fault,
					state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row,
					state->route_source_token, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_down,
					state->tile_prefix_down) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			constexpr uint32_t WARPS = HY_THREADS / LM_WARP_LANES;
			if ( Hy4Skl2Launch(HY4SKL2_ling_group_topk_256, (rows + WARPS - 1u) / WARPS, HY_THREADS, 0u, stream, state->router_logits,
					layer->router_bias, rows, (uint32_t)G::kExperts, 1u, 1u, state->expert_first, (uint32_t)G::kLocalExperts, G::kRouteScale,
					step->route_fault, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS ||
				Hy4Skl2Launch(HY4SKL2_moe_route_build_packed_256, 1u, HY_THREADS, 0u, stream, state->route_expert, state->route_weight,
					routes, (uint32_t)G::kTopK, (uint32_t)(G::kLocalExperts + 1u), state->group_row_offset, state->route_packed_row,
					state->route_source_token, state->route_global, state->packed_weight, tile_m, n_up, state->tile_prefix_up,
					n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( SharedFfn(state, layer, normed, step, stream) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t force_stream = PrefillUnified(step) ? 1u : 0u;
		const uint32_t sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
		const uint32_t expected_local = (uint32_t)(((uint64_t)routes * G::kLocalExperts + G::kExperts - 1u) / G::kExperts);
		if ( force_stream == 0u && (exact != 0u || rows <= 8u) &&
			layer->moe_w1.codec != HY_CODEC_BF16 && layer->moe_w1.codec == layer->moe_w3.codec && layer->moe_w1.codec == layer->moe_w2.codec )
		{
			const uint32_t persistent_blocks = sms * 4u;
			const bool fp8_f32 = layer->moe_w1.codec == HY_CODEC_FP8_BLOCK128;
			constexpr uint32_t DN_CHUNKS = G::kMoeInter / 16u;
			constexpr uint32_t DN_LANES = DN_CHUNKS >= 32u ? 32u : 16u;
			constexpr uint32_t DN_COLS = (128u / DN_LANES) * 4u;
			if ( Hy4Skl2Launch(fp8_f32 ? HY4SKL2_hy4_moe_fast_w1w3_fp8_128 : HY4SKL2_hy4_moe_fast_w1w3_mxfp8_128, persistent_blocks, 128u, 0u,
					stream, layer->moe_w1.weight, layer->moe_w1.scale, layer->moe_w3.weight, layer->moe_w3.scale, normed, state->packed_weight,
					state->route_source_token, state->group_row_offset, state->expert_act, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden,
					(uint32_t)G::kMoeInter, rows, G::kSwigluLimit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( rows == 1u )
			{
				const uint32_t fid = DN_LANES == 32u ?
					(fp8_f32 ? HY4SKL2_hy4_moe_small_w2_finalize_fp8_l32_128 : HY4SKL2_hy4_moe_small_w2_finalize_mxfp8_l32_128) :
					(fp8_f32 ? HY4SKL2_hy4_moe_small_w2_finalize_fp8_l16_128 : HY4SKL2_hy4_moe_small_w2_finalize_mxfp8_l16_128);
				return Hy4Skl2Launch(fid, dim3((G::kHidden + DN_COLS - 1u) / DN_COLS, 1u), 128u, 0u, stream, layer->moe_w2.weight,
					layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial,
					(uint32_t)G::kTopK, (uint32_t)G::kLocalExperts, (uint32_t)G::kMoeInter, (uint32_t)G::kHidden) == SPARK_GPU_SUCCESS ?
					SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
			}
			const uint32_t w2id = DN_LANES == 32u ?
				(fp8_f32 ? HY4SKL2_hy4_moe_fast_w2_fp8_l32_128 : HY4SKL2_hy4_moe_fast_w2_mxfp8_l32_128) :
				(fp8_f32 ? HY4SKL2_hy4_moe_fast_w2_fp8_l16_128 : HY4SKL2_hy4_moe_fast_w2_mxfp8_l16_128);
			if ( Hy4Skl2Launch(w2id, persistent_blocks, 128u, 0u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act,
					state->group_row_offset, state->expert_out, (uint32_t)G::kLocalExperts, (uint32_t)G::kMoeInter,
					(uint32_t)G::kHidden) != SPARK_GPU_SUCCESS ||
				Hy4Skl2Launch(HY4SKL2_ling_moe_local_finalize_256, dim3(LmVecBlocks<HY_THREADS>(G::kHidden), rows), HY_THREADS, 0u, stream,
					state->expert_out, state->route_packed_row, state->route_expert, (const float *)0, state->shared_out, state->partial,
					(uint32_t)G::kTopK, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden, 0u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		const LmLocalExpertRoutes expert_routes = CudaStageBuildExpertRoutes<LmLocalExpertRoutes>(state, rows, G::kTopK, G::kLocalExperts, step->multiprocessors);
		if ( exact == 0u && (force_stream != 0u || rows > 8u) && layer->moe_w1.codec != HY_CODEC_BF16 &&
			layer->moe_w1.codec == layer->moe_w3.codec && layer->moe_w1.codec == layer->moe_w2.codec )
		{
			const SparkStatus mma_status = DispatchFusedMoePair(layer->moe_w1.codec == HY_CODEC_FP8_BLOCK128, state, layer, normed, expected_local, sms, stream);
			if ( mma_status != SPARK_STATUS_OK )
				return mma_status;
			return Hy4Skl2Launch(HY4SKL2_ling_moe_local_finalize_256, dim3(LmVecBlocks<HY_THREADS>(G::kHidden), rows), HY_THREADS, 0u, stream,
				state->expert_out, state->route_packed_row, state->route_expert, (const float *)0, state->shared_out, state->partial,
				(uint32_t)G::kTopK, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden, 0u) == SPARK_GPU_SUCCESS ?
				SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
		}
		if ( ExpertProjection(expert_routes, layer->moe_w1, normed, state->expert_gate, 0u, G::kHidden, G::kMoeInter, exact, stream, force_stream) != LM_LAUNCH_OK ||
			ExpertProjection(expert_routes, layer->moe_w3, normed, state->expert_up, 0u, G::kHidden, G::kMoeInter, exact, stream, force_stream) != LM_LAUNCH_OK ||
			Hy4Skl2Launch(HY4SKL2_ling_silu_clamp_packed_256, dim3(LmVecBlocks<HY_THREADS>(G::kMoeInter), routes), HY_THREADS, 0u, stream,
				state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, (uint32_t)G::kLocalExperts,
				state->expert_act, (uint32_t)G::kMoeInter, 6u, G::kSwigluLimit) != SPARK_GPU_SUCCESS ||
			ExpertProjection(expert_routes, layer->moe_w2, state->expert_act, state->expert_out, 1u, G::kMoeInter, G::kHidden, exact, stream, force_stream) != LM_LAUNCH_OK ||
			Hy4Skl2Launch(HY4SKL2_ling_moe_local_finalize_256, dim3(LmVecBlocks<HY_THREADS>(G::kHidden), rows), HY_THREADS, 0u, stream,
				state->expert_out, state->route_packed_row, state->route_expert, (const float *)0, state->shared_out, state->partial,
				(uint32_t)G::kTopK, (uint32_t)G::kLocalExperts, (uint32_t)G::kHidden, 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus HyperBegin(State *state, const Frame &frame)
	{
		return Hy4Skl2Launch(HY4SKL2_hy4_hc_expand_256, dim3(LmVecBlocks<HY_THREADS>(G::kHidden), frame.step->rows), HY_THREADS, 0u,
			frame.stream, frame.step->hidden_bf16, state->streams, (uint32_t)G::kHidden) == SPARK_GPU_SUCCESS ?
			SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	template<bool HAS_POST>
	static SparkStatus HyperStep(State *state, const Frame &frame, const HyLayer &layer, HyHyperPart part)
	{
		static_assert((uint64_t)G::kTopK * G::kHidden * sizeof(uint16_t) >= (uint64_t)(2u * G::kStreams + 1u) * LM_HC_MIX_LANES * sizeof(float),
			"expert_out holds per-row HC dot partials when rows exceed split limit");
		const bool ffn = part == HY_FFN_PART;
		const uint32_t rows = frame.step->rows;
		const float *fn = ffn ? layer.mlp_hc_fn : layer.attn_hc_fn;
		const float *hc_scale = ffn ? layer.mlp_hc_scale : layer.attn_hc_scale;
		const float *hc_base = ffn ? layer.mlp_hc_base : layer.attn_hc_base;
		const uint16_t *norm_w = ffn ? layer.post_norm : layer.input_norm;
		if constexpr ( G::kStreams == 4u && (G::kHidden % (HY_THREADS * 8u)) == 0u )
		{
			if ( rows > 512u )
			{
				constexpr uint32_t HC_SMEM = G::kStreams * G::kHidden * (uint32_t)sizeof(uint16_t);
				SparkGpuError err;
				if constexpr ( HAS_POST )
					err = Hy4Skl2Launch(HY4SKL2_hy4_hc_fused_single_pass_p1, rows, HY_THREADS, HC_SMEM, frame.stream, state->streams,
						state->hc_post, state->partial, fn, hc_base, hc_scale, state->hc_post, norm_w, state->normed, (uint32_t)G::kHidden,
						G::kEpsilon, G::kHcEpsilon, G::kHcMagnitude);
				else
					err = Hy4Skl2Launch(HY4SKL2_hy4_hc_fused_single_pass_p0, rows, HY_THREADS, HC_SMEM, frame.stream, state->streams,
						fn, hc_base, hc_scale, state->hc_post, norm_w, state->normed, (uint32_t)G::kHidden,
						G::kEpsilon, G::kHcEpsilon, G::kHcMagnitude);
				return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
			}
		}
		float *hc_buf = rows <= LM_HC_MIX_SPLIT_ROWS ? state->hc_partial : (float *)state->expert_out;
		SparkGpuError dot_err;
		if ( rows <= 16u )
		{
			if constexpr ( HAS_POST )
				dot_err = Hy4Skl2Launch(HY4SKL2_hy4_hc_post_dot_small_p1, dim3(rows, 16u), 128u, 0u, frame.stream, state->streams,
					state->hc_post, state->partial, fn, hc_buf, (uint32_t)G::kHidden);
			else
				dot_err = Hy4Skl2Launch(HY4SKL2_hy4_hc_post_dot_small_p0, dim3(rows, 16u), 128u, 0u, frame.stream, state->streams,
					fn, hc_buf, (uint32_t)G::kHidden);
		}
		else
		{
			if constexpr ( HAS_POST )
				dot_err = Hy4Skl2Launch(HY4SKL2_hy4_hc_post_dot_tile_p1, dim3((rows + 7u) / 8u, 16u), 128u, 0u, frame.stream, state->streams,
					state->hc_post, state->partial, fn, hc_buf, (uint32_t)G::kHidden, rows);
			else
				dot_err = Hy4Skl2Launch(HY4SKL2_hy4_hc_post_dot_tile_p0, dim3((rows + 7u) / 8u, 16u), 128u, 0u, frame.stream, state->streams,
					fn, hc_buf, (uint32_t)G::kHidden, rows);
		}
		if ( dot_err != SPARK_GPU_SUCCESS ||
			Hy4Skl2Launch(HY4SKL2_hy4_hc_mix_norm_256, rows, HY_THREADS, 0u, frame.stream, state->streams, hc_buf, hc_base, hc_scale,
				state->hc_post, norm_w, state->normed, (uint32_t)G::kHidden, G::kEpsilon, G::kHcEpsilon, G::kHcMagnitude) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus HyperNorm(State *state, const Frame &frame, const HyLayer &layer, HyHyperPart part)
	{
		return HyperStep<false>(state, frame, layer, part);
	}

	static SparkStatus HyperPostNorm(State *state, const Frame &frame, const HyLayer &layer, HyHyperPart part)
	{
		return HyperStep<true>(state, frame, layer, part);
	}

	static SparkStatus HyperPost(State *state, const Frame &frame)
	{
		return Hy4Skl2Launch(HY4SKL2_hy4_hc_post_256, dim3(LmVecBlocks<HY_THREADS>(G::kHidden), frame.step->rows), HY_THREADS, 0u,
			frame.stream, state->streams, state->partial, state->hc_post, (uint32_t)G::kHidden) == SPARK_GPU_SUCCESS ?
			SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}

	static SparkStatus HyperEnd(State *state, const Frame &frame)
	{
		LmHcMix<HY_THREADS,G::kStreams,G::kStreams,G::kHidden>(state->streams, state->head_hc_fn, state->head_hc_scale, state->head_hc_base,
			state->hc_partial, (float *)0, frame.step->hidden_bf16, frame.step->rows, G::kEpsilon, G::kHcEpsilon, 0.0f, frame.stream);
		return CudaStageLaunched();
	}

	static SparkStatus Begin(State *state, const SparkStageRunnerStep *step, void *stream, Frame *frame)
	{
		const SparkStatus status = CudaStageCheckTreeBegin(step);
		return status != SPARK_STATUS_OK ? status : CudaStage<HyModel>::Begin(state, step, stream, frame);
	}

	static SparkStatus KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
	{
		State *state = (State *)model;
		SparkGpuStream stream = (SparkGpuStream)stream_void;
		const SparkStatus status = CudaStageKeepRowsCheck(state, step, kept);
		if ( status != SPARK_STATUS_OK || step->tree == 0u )
			return status;
		CudaStageKeepMoveViews<typename S::Kv, HY_THREADS>(state, state->kv_views, G::kLayers, S::kSlot, step->rows, step, kept, stream);
		CudaStageKeepMoveViews<typename S::IndexKv, HY_THREADS>(state, state->index_views, G::kIndexLayers, G::kIndexDim, step->rows, step, kept, stream);
		return CudaStageLaunched();
	}

	static SparkStatus AllReduce(State *state, const Frame &frame) { return CudaStageAllReduceSum(state, frame.stream, state->partial, frame.step->rows); }

	static uint64_t Plan(State *state, uint8_t *base, uint32_t lane)
	{
		const uint64_t rows = state->max_rows, routes = rows * G::kTopK, groups = G::kLocalExperts + 2u;
		const uint64_t unit_bytes = (uint64_t)G::kHidden * sizeof(uint16_t);
		const uint64_t width = rows * unit_bytes, chunk = rows < HY_SELECT_CHUNK ? rows : HY_SELECT_CHUNK;
		const uint64_t select_rows = ((rows + state->tp_degree - 1u) / state->tp_degree) * state->tp_degree;
		const uint64_t comm_min = (uint64_t)state->tp_degree * state->partial_stride * sizeof(float);
		const uint64_t cand_min = select_rows * G::kIndexTopk * sizeof(uint2);
		const uint64_t comm_bytes = comm_min > cand_min ? comm_min : cand_min;
		const CudaStageSlice plan[] =
		{
			{ (void **)&state->streams, rows * S::kResidual * sizeof(uint16_t) },
			{ (void **)&state->hc_post, rows * G::kStreams * sizeof(float) },
			{ (void **)&state->hc_partial, LmHcMixPartialBytes(rows, 2u * G::kStreams) },
			{ (void **)&state->normed, width },
			{ (void **)&state->partial, width },
			{ (void **)&state->q_resid, rows * G::kQLora * sizeof(uint16_t) },
			{ (void **)&state->q, rows * S::kRankHeads * S::kQkDim * sizeof(uint16_t) },
			{ (void **)&state->query, (uint64_t)state->indexing_units_max * unit_bytes },
			{ (void **)&state->kv, rows * S::kSlot * sizeof(uint16_t) },
			{ (void **)&state->gathered, (uint64_t)state->tp_degree * state->indexing_units_max * unit_bytes },
			{ (void **)&state->send, comm_bytes },
			{ (void **)&state->received, comm_bytes },
			{ (void **)&state->latent, rows * S::kRankHeads * G::kLatent * sizeof(uint16_t) },
			{ (void **)&state->value, rows * S::kRankHeads * G::kValueDim * sizeof(uint16_t) },
			{ (void **)&state->gate, rows * S::kRankHeads * G::kValueDim * sizeof(uint16_t) },
			{ (void **)&state->index_q, rows * S::kIndexWidth * sizeof(uint16_t) },
			{ (void **)&state->index_k, rows * G::kIndexDim * sizeof(uint16_t) },
			{ (void **)&state->index_weights, rows * G::kIndexHeads * sizeof(float) },
			{ (void **)&state->index_scores, rows * state->local_capacity * sizeof(float) },
			{ (void **)&state->index_bitmaps, chunk * 2u * state->bitmap_words * sizeof(uint32_t) },
			{ (void **)&state->selected, select_rows * G::kIndexTopk * sizeof(uint32_t) },
			{ (void **)&state->split_positions, select_rows * G::kIndexTopk * sizeof(uint32_t) },
			{ (void **)&state->split_offsets, rows * (state->tp_degree + 1u) * sizeof(uint32_t) },
			{ (void **)&state->gather_seq, sizeof(uint32_t) },
			{ (void **)&state->gather_offset, (uint64_t)state->slots * sizeof(uint32_t) },
			{ (void **)&state->gather_context, (uint64_t)state->slots * sizeof(uint32_t) },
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
			{ (void **)&state->packed_weight, routes * sizeof(float) },
			{ (void **)&state->expert_gate, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_up, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_act, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_out, routes * G::kHidden * sizeof(uint16_t) },
			{ (void **)&state->shared_gate_up, rows * 2u * state->shared_rows * sizeof(uint16_t) },
			{ (void **)&state->shared_act, rows * state->shared_rows * sizeof(uint16_t) },
			{ (void **)&state->shared_out, width },
			{ (void **)&state->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
		};
		return CudaStagePlace(plan, base);
	}

	static SparkStatus Shape(State *state)
	{
		const uint64_t unit_bytes = (uint64_t)G::kHidden * sizeof(uint16_t);
		const uint64_t record_unit = unit_bytes / sizeof(float);
		state->local_capacity = ((state->context_capacity + state->tp_degree - 1u) / state->tp_degree + 63u) / 64u * 64u;
		state->context_capacity = (state->context_capacity + 63u) / 64u * 64u;
		state->local_capacity = state->local_capacity > G::kIndexTopk ? state->local_capacity : G::kIndexTopk;
		state->context_capacity = state->context_capacity > G::kIndexTopk ? state->context_capacity : G::kIndexTopk;
		state->bitmap_words = LmIndexSelectBitmapWords(state->context_capacity);
		const uint64_t query_max_bytes = (uint64_t)state->max_rows * S::kRankHeads * S::kSlot * sizeof(uint16_t);
		const uint64_t cand_max_bytes = (uint64_t)state->max_rows * G::kIndexTopk * sizeof(uint2);
		state->indexing_units_max = (uint32_t)((query_max_bytes + cand_max_bytes + unit_bytes - 1u) / unit_bytes);
		state->partial_stride = ((uint64_t)state->max_rows * S::kRankHeads * S::kRecord + record_unit - 1u) / record_unit * record_unit;
		return SPARK_STATUS_OK;
	}

	static uint32_t Accepts(const SparkStageRunnerConfiguration *configuration) { return configuration->kv_pages_per_sequence != 0u ? 1u : 0u; }
	static SparkStatus Prepare(State *state, const SparkStageRunnerConfiguration *configuration) { state->context_capacity = configuration->kv_pages_per_sequence * G::kPageSlots; return SPARK_STATUS_OK; }

	static SparkStatus Config(State *state, const SparkStageRunnerConfiguration *configuration)
	{
		const uint32_t expected_first = configuration->tp_rank * G::kLocalExperts;
		const CudaStagePackCheck checks[] =
		{
			{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", G::kHidden }, { "layers", G::kLayers },
			{ "vocab_rows", G::kVocab / configuration->tp_degree }, { "experts", G::kExperts }, { "local_experts", G::kLocalExperts },
			{ "expert_first", expected_first }, { "top_k", G::kTopK }
		};
		const CudaStagePackValue widths[] = { { "ffn_rows", &state->ffn_rows }, { "shared_rows", &state->shared_rows } };
		SparkStatus status = CudaStagePackExpect(G::Tag(), &state->pack, checks);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( CudaStagePackValues(&state->pack, widths) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( state->ffn_rows % 64u != 0u || state->shared_rows % 64u != 0u )
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		state->expert_first = expected_first;
		return SPARK_STATUS_OK;
	}

	static SparkStatus Head(State *state, SparkStageRunnerModelGeometry *geometry)
	{
		geometry->tree_verify = 1u;
		return CudaStage<HyModel>::HeadCheck(state, geometry, false, false, true);
	}

	static SparkStatus GlobalTensors(State *state, CudaStageTensors *tensors)
	{
		tensors->Add("head_hc_fn", "f32", (uint64_t)G::kStreams * S::kResidual * sizeof(float), &state->head_hc_fn);
		tensors->Add("head_hc_base", "f32", (uint64_t)G::kStreams * sizeof(float), &state->head_hc_base);
		tensors->Add("head_hc_scale", "f32", (uint64_t)sizeof(float), &state->head_hc_scale);
		return SPARK_STATUS_OK;
	}

	template<class T>
	static void Add(CudaStageTensors *tensors, const char *name, const char *kind, T **field, uint64_t elements) { tensors->Add(name, kind, elements * sizeof(T), field); }

	static SparkStatus AddScaled(State *state, CudaStageTensors *tensors, uint32_t index, const char *name, HyScaled *field, uint64_t rows, uint32_t columns)
	{
		char full_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		SparkNamedPackEntry entry;
		snprintf(full_name, sizeof(full_name), "layers.%u.%s", index, name);
		if ( SparkNamedPackEntryLoad(&state->pack, full_name, &entry) == SPARK_STATUS_OK )
		{
			if ( strcmp(entry.kind, "bf16") == 0 )
			{
				field->codec = HY_CODEC_BF16;
				field->scale = 0;
				tensors->Add(name, "bf16", rows * columns * sizeof(uint16_t), &field->weight);
				return SPARK_STATUS_OK;
			}
			if ( strcmp(entry.kind, "fp8_e4m3") == 0 )
			{
				field->codec = HY_CODEC_FP8_BLOCK128;
				return tensors->AddFp8Block(G::Tag(), index, name, rows, columns, HY_FP8_BLOCK, &field->weight, &field->scale);
			}
		}
		if ( columns % HY_SCALE_GROUP != 0u )
		{
			fprintf(stderr, "%s: layer %u %s has %u columns, not whole %u-column scale groups\n", G::Tag(), index, name, columns, HY_SCALE_GROUP);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
		field->codec = HY_CODEC_MXFP8;
		tensors->Add(name, "fp8", rows * columns, &field->weight);
		tensors->AddScaled(name, "_scale", "u8", rows * (columns / HY_SCALE_GROUP), &field->scale);
		return SPARK_STATUS_OK;
	}

	static SparkStatus LayerTensors(State *state, uint32_t index, CudaStageTensors *t)
	{
		HyLayer *layer = &state->layers[index];
		SparkStatus status = SPARK_STATUS_OK;
		Add(t, "attn_hc_fn", "f32", &layer->attn_hc_fn, (uint64_t)2u * G::kStreams * S::kResidual);
		Add(t, "attn_hc_base", "f32", &layer->attn_hc_base, 2u * G::kStreams);
		Add(t, "attn_hc_scale", "f32", &layer->attn_hc_scale, 2u);
		Add(t, "mlp_hc_fn", "f32", &layer->mlp_hc_fn, (uint64_t)2u * G::kStreams * S::kResidual);
		Add(t, "mlp_hc_base", "f32", &layer->mlp_hc_base, 2u * G::kStreams);
		Add(t, "mlp_hc_scale", "f32", &layer->mlp_hc_scale, 2u);
		Add(t, "input_norm", "bf16", &layer->input_norm, G::kHidden);
		Add(t, "post_norm", "bf16", &layer->post_norm, G::kHidden);
		if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "q_a", &layer->q_a, G::kQLora, G::kHidden);
		Add(t, "q_norm", "bf16", &layer->q_norm, G::kQLora);
		if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "q_b", &layer->q_b, (uint64_t)S::kRankHeads * S::kQkDim, G::kQLora);
		if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "kv_a", &layer->kv_a, S::kSlot, G::kHidden);
		Add(t, "kv_norm", "bf16", &layer->kv_norm, G::kLatent);
		Add(t, "uk", "bf16", &layer->uk, (uint64_t)S::kRankHeads * G::kLatent * G::kNope);
		Add(t, "uv", "bf16", &layer->uv, (uint64_t)S::kRankHeads * G::kValueDim * G::kLatent);
		if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "gate", &layer->gate, (uint64_t)S::kRankHeads * G::kValueDim, G::kHidden);
		if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "out", &layer->out, G::kHidden, S::kRankHeads * G::kValueDim);
		Add(t, "sinks", "f32", &layer->sinks, G::kHeads);
		if ( G::IndexerLayer(index) )
		{
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "index_q", &layer->index_q, S::kIndexWidth, G::kQLora);
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "index_k", &layer->index_k, G::kIndexDim, G::kHidden);
			Add(t, "index_k_norm", "f32", &layer->index_k_norm, G::kIndexDim);
			Add(t, "index_k_bias", "f32", &layer->index_k_bias, G::kIndexDim);
			Add(t, "index_weights", "bf16", &layer->index_weights, (uint64_t)G::kIndexHeads * G::kHidden);
		}
		if ( index < G::kDenseLayers )
		{
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "ffn_gate_up", &layer->ffn_gate_up, 2u * (uint64_t)state->ffn_rows, G::kHidden);
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "ffn_down", &layer->ffn_down, G::kHidden, state->ffn_rows);
		}
		else
		{
			Add(t, "router", "bf16", &layer->router, (uint64_t)G::kExperts * G::kHidden);
			Add(t, "router_bias", "f32", &layer->router_bias, G::kExperts);
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "moe_w1", &layer->moe_w1, (uint64_t)G::kLocalExperts * G::kMoeInter, G::kHidden);
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "moe_w3", &layer->moe_w3, (uint64_t)G::kLocalExperts * G::kMoeInter, G::kHidden);
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "moe_w2", &layer->moe_w2, (uint64_t)G::kLocalExperts * G::kHidden, G::kMoeInter);
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "shared_gate_up", &layer->shared_gate_up, 2u * (uint64_t)state->shared_rows, G::kHidden);
			if ( status == SPARK_STATUS_OK ) status = AddScaled(state, t, index, "shared_down", &layer->shared_down, G::kHidden, state->shared_rows);
		}
		return status;
	}

	static SparkStatus Arrange(State *state)
	{
		uint32_t indexers = 0u;
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
			state->layers[index].index_slot = G::IndexerLayer(index) ? indexers++ : indexers == 0u ? 0u : indexers - 1u;
		if ( indexers != G::kIndexLayers || !G::IndexerLayer(0u) )
		{
			fprintf(stderr, "%s: %u indexer layers, the model has %u and the first layer must run one\n", G::Tag(), indexers, G::kIndexLayers);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
		return SPARK_STATUS_OK;
	}

	static uint32_t ReportFields(const State *state, CudaStageReportField *fields)
	{
		const CudaStageReportField report[] =
		{
			{ "arena_bytes", state->arena_bytes }, { "slots", state->slots }, { "rows", state->max_rows }, { "ffn_rows", state->ffn_rows },
			{ "shared_rows", state->shared_rows }, { "expert_first", state->expert_first }, { "context", state->context_capacity }
		};
		return CudaStageReportOut(fields, report);
	}
};
