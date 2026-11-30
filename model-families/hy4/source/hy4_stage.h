#pragma once

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/attn.cuh"
#include "inference/kernels/attn_shard.cuh"
#include "inference/kernels/attn_shard_prefill.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/frame_error.h"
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
#include "inference/kernels/scale.h"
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
#define HY_MAX_LAYERS 80u
#define HY_MAX_INDEX_LAYERS 24u

static inline uint32_t Hy4PersistentBlocks(uint32_t sms, uint32_t smem_bytes) { return smem_bytes <= 49152u ? sms * 2u : sms; }

typedef struct HyMultiLinearSkl2Args
{
	const uint8_t *w[4];
	const void *sc[4];
	uint16_t *out[4];
	uint32_t n[4];
	uint32_t tprefix[5];
	uint32_t count;
} HyMultiLinearSkl2Args;

typedef enum HyWeightCodec
{
	HY_CODEC_MXFP8 = 0u,
	HY_CODEC_FP8_BLOCK128 = 1u,
	HY_CODEC_BF16 = 2u
} HyWeightCodec;

typedef struct HyConfig
{
	const char *tag;
	const char *name;
	const char *report_tag;
	uint32_t tp_degree;
	uint32_t hidden;
	uint32_t layers;
	uint32_t vocab;
	uint32_t streams;
	uint32_t heads;
	uint32_t nope;
	uint32_t rope;
	uint32_t value_dim;
	uint32_t latent;
	uint32_t q_lora;
	float rope_theta;
	uint32_t index_heads;
	uint32_t index_dim;
	uint32_t index_topk;
	uint32_t index_layers;
	uint32_t dense_layers;
	uint32_t experts;
	uint32_t local_experts;
	uint32_t top_k;
	uint32_t moe_inter;
	float route_scale;
	float swiglu_limit;
	float epsilon;
	float index_norm_epsilon;
	float hc_epsilon;
	float hc_magnitude;
	uint32_t page_slots;
} HyConfig;

static inline bool HyIndexerLayer(uint32_t layer) { return layer == 0u || layer % 4u == 1u; }
static inline uint32_t HyRankHeads(const HyConfig *g) { return g->heads / g->tp_degree; }
static inline uint32_t HyQkDim(const HyConfig *g) { return g->nope + g->rope; }
static inline uint32_t HySlot(const HyConfig *g) { return g->latent + g->rope; }
static inline uint32_t HyResidual(const HyConfig *g) { return g->streams * g->hidden; }
static inline uint32_t HyIndexWidth(const HyConfig *g) { return g->index_heads * g->index_dim; }
static inline uint32_t HyRecord(const HyConfig *g) { return LM_LATENT_SHARD_RECORD_FLOATS(g->latent); }
static inline uint32_t HyKvSlotBytes(const HyConfig *g) { return HySlot(g) * 2u; }
static inline uint32_t HyIndexSlotBytes(const HyConfig *g) { return g->index_dim * 2u; }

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

typedef struct HyState
{
	CudaStagePackStateC pack;
	uint32_t ffn_rows;
	uint32_t shared_rows;
	uint32_t expert_first;
	uint32_t context_capacity;
	uint32_t local_capacity;
	uint32_t bitmap_words;
	uint32_t indexing_units_max;
	uint64_t partial_stride;
	HyLayer layers[HY_MAX_LAYERS];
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
	LmKvShardView kv_views[HY_MAX_LAYERS];
	LmKvShardView index_views[HY_MAX_INDEX_LAYERS];
} HyState;

typedef struct HyFrame
{
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
} HyFrame;

static inline CudaStageState *HyBase(HyState *s) { return (CudaStageState *)&s->pack; }
static inline const CudaStageState *HyBaseC(const HyState *s) { return (const CudaStageState *)&s->pack; }
static inline const HyConfig *HyCfg(const HyState *s) { return (const HyConfig *)HyBaseC(s)->spec->cfg; }

static inline LmWeightFormat HyToFormat(uint8_t codec)
{
	if ( codec == HY_CODEC_BF16 ) return LM_FMT_BF16;
	if ( codec == HY_CODEC_FP8_BLOCK128 ) return LM_FMT_FP8;
	return LM_FMT_MXFP8;
}

static inline LmScaleTensor HyScales(const HyScaled *weight, uint32_t groups, uint32_t rows, uint32_t input_dimension)
{
	if ( weight->codec == HY_CODEC_FP8_BLOCK128 )
		return LmScaleTensorBuild(weight->scale, LM_SCALE_ENCODING_F32, groups, rows, input_dimension, 1u, HY_FP8_BLOCK);
	if ( weight->codec == HY_CODEC_MXFP8 )
		return LmScaleTensorBuild(weight->scale, LM_SCALE_ENCODING_UE8M0, groups, rows, input_dimension, 1u, HY_SCALE_GROUP);
	return LmScaleTensorNone();
}

static inline int32_t HySkinnyMulti(uint8_t codec, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *source, uint32_t rows,
	uint32_t input_dimension, SparkGpuStream stream, uint32_t exact, uint32_t skip_part, const SparkStageRunnerStep *skip_step, uint32_t skip_max_context)
{
	const uint32_t *seq = skip_step != 0 ? skip_step->sequence_of_row : (const uint32_t *)0;
	const uint32_t *ctx = skip_step != 0 ? skip_step->context_length : (const uint32_t *)0;
	const uint32_t *pos = skip_step != 0 ? skip_step->positions : (const uint32_t *)0;
	return LmSkinnyDenseMultiC(HyToFormat(codec), targets, count, source, rows, input_dimension, stream, exact, 0u, skip_part, seq, ctx, pos, skip_max_context);
}

static inline int32_t HyDispatchMultiLinearMma(bool fp8_f32, const HyScaled *weights, uint16_t *const *dests, const uint32_t *dims, uint32_t count,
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
	HyMultiLinearSkl2Args args;
	memset(&args, 0, sizeof(args));
	args.count = count;
	for ( uint32_t t = 0u; t < count; ++t )
	{
		args.w[t] = (const uint8_t *)weights[t].weight;
		args.sc[t] = weights[t].scale;
		args.out[t] = dests[t];
		args.n[t] = dims[t];
		args.tprefix[t + 1u] = args.tprefix[t] + (dims[t] + tile_n - 1u) / tile_n;
	}
	uint32_t tile_m = 64u, stages = 2u;
	uint32_t id = fp8_f32 ? (uint32_t)HY4SKL2_hy4_multi_linear_fp8_64x64 : (uint32_t)HY4SKL2_hy4_multi_linear_mxfp8_64x64;
	if ( use_128 ) { tile_m = 128u; id = fp8_f32 ? (uint32_t)HY4SKL2_hy4_multi_linear_fp8_128x128 : (uint32_t)HY4SKL2_hy4_multi_linear_mxfp8_128x128; }
	else if ( rows <= 16u ) { tile_m = 16u; stages = 3u; id = fp8_f32 ? (uint32_t)HY4SKL2_hy4_multi_linear_fp8_16x64 : (uint32_t)HY4SKL2_hy4_multi_linear_mxfp8_16x64; }
	else if ( rows <= 48u || n64 * ((rows + 63u) / 64u) < 48u ) { tile_m = 32u; stages = 3u; id = fp8_f32 ? (uint32_t)HY4SKL2_hy4_multi_linear_fp8_32x64 : (uint32_t)HY4SKL2_hy4_multi_linear_mxfp8_32x64; }
	const uint32_t smem_bytes = stages * (tile_m * 256u + tile_n * 128u);
	const SparkGpuArg a[4] = { SparkGpuArgBuf(&args, 136u, 8u), SparkGpuArgP(source), SparkGpuArgU32(rows), SparkGpuArgU32(K) };
	return Hy4Skl2LaunchArgs(id, args.tprefix[args.count], (rows + tile_m - 1u) / tile_m, 1u, 256u, 1u, smem_bytes, stream, a, 4u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t HyLinear(const HyScaled *weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t skip_max_context)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill = CudaStagePrefillUnified(step);
	const uint32_t min_n_16 = weight->codec == HY_CODEC_BF16 ? 4096u : 2048u;
	const bool force_stream = prefill || (exact == 0u && (rows > 16u || (rows > 8u && output_dimension >= min_n_16)));
	const LmWeightFormat fmt = HyToFormat(weight->codec);
	if ( !force_stream && skip_max_context != 0u && rows == 1u )
	{
		const LmSkinnyDenseTarget target = { weight->weight, destination, (float *)0, output_dimension, output_dimension, 0u,
			HyScales(weight, 1u, output_dimension, input_dimension) };
		const int32_t status = HySkinnyMulti(weight->codec, &target, 1u, source, rows, input_dimension, stream, exact, 0u, step, skip_max_context);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	if ( force_stream )
	{
		if ( weight->codec == HY_CODEC_MXFP8 && input_dimension >= 2048u && (input_dimension % 128u) == 0u &&
			output_dimension >= 1536u && (output_dimension & 1u) == 0u )
		{
			uint16_t *d1[1] = { destination };
			const uint32_t n1[1] = { output_dimension };
			return HyDispatchMultiLinearMma(false, weight, d1, n1, 1u, source, rows, input_dimension, stream);
		}
		const int32_t status = LmStreamGemmDenseC(fmt, weight->weight, HyScales(weight, 1u, output_dimension, input_dimension), source, destination, (float *)0,
			rows, input_dimension, output_dimension, 0u, 0u, step->multiprocessors, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	return LmDenseRowsC(fmt, weight->weight, HyScales(weight, 1u, output_dimension, input_dimension), source, destination, (float *)0,
		rows, input_dimension, output_dimension, exact, step->multiprocessors, stream);
}

static inline int32_t HyLinearPair(const HyScaled *first, const HyScaled *second, const uint16_t *source, uint16_t *first_destination,
	uint16_t *second_destination, uint32_t rows, uint32_t input_dimension, uint32_t first_dimension, uint32_t second_dimension,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t row_exact = step->commit == 0u ? 1u : 0u;
	const uint32_t pair_rows = first->codec == HY_CODEC_BF16 ? 16u : 8u;
	if ( !CudaStagePrefillUnified(step) && first->codec == second->codec && (rows <= pair_rows || row_exact != 0u) )
	{
		const LmSkinnyDenseTarget targets[2] = {
			{ first->weight, first_destination, (float *)0, first_dimension, first_dimension, 0u, HyScales(first, 1u, first_dimension, input_dimension) },
			{ second->weight, second_destination, (float *)0, second_dimension, second_dimension, 0u, HyScales(second, 1u, second_dimension, input_dimension) }
		};
		const int32_t status = HySkinnyMulti(first->codec, targets, 2u, source, rows, input_dimension, stream, row_exact, LM_SKINNY_MULTI_MAX, 0, 0u);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	const int32_t status = HyLinear(first, source, first_destination, rows, input_dimension, first_dimension, step, stream, 0u);
	return status != LM_LAUNCH_OK ? status : HyLinear(second, source, second_destination, rows, input_dimension, second_dimension, step, stream, 0u);
}

static inline int32_t HyDense16(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32, uint32_t rows,
	uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t skip_max_context)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (rows > 8u && output_dimension >= 4096u)));
	if ( !force_stream && skip_max_context != 0u && rows == 1u )
	{
		LmSkinnyArguments args;
		memset(&args, 0, sizeof(args));
		args.weight = (const uint8_t *)weight; args.activation = source; args.output_bf16 = destination; args.output_f32 = destination_f32;
		args.scale = LmScaleTensorNone(); args.rows = rows; args.input_dimension = input_dimension; args.output_dimension = output_dimension;
		args.skip_sequence_of_row = step->sequence_of_row; args.skip_context_length = step->context_length;
		args.skip_row_position = step->positions; args.skip_max_context = skip_max_context;
		const int32_t status = LmSkinnyLaunchC(LM_FMT_BF16, &args, stream, exact, 0u);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	if ( force_stream )
	{
		const int32_t status = LmStreamGemmDenseC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows,
			input_dimension, output_dimension, 0u, 0u, step->multiprocessors, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	return LmDenseRowsC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension, output_dimension,
		exact, step->multiprocessors, stream);
}

static inline int32_t HyExpertProjection(const HyConfig *g, const LmLocalExpertRoutes *routes, const HyScaled *weight, const uint16_t *activation,
	uint16_t *output, uint32_t down, uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, SparkGpuStream stream, uint32_t force_stream)
{
	const LmWeightFormat fmt = HyToFormat(weight->codec);
	const LmScaleTensor scale = HyScales(weight, g->local_experts, output_dimension, input_dimension);
	if ( exact == 0u && (routes->rows >= 16u || force_stream != 0u) )
	{
		const uint32_t expected_local = (uint32_t)(((uint64_t)routes->routes * g->local_experts + g->experts - 1u) / g->experts);
		const int32_t launch = LmStreamGemmGroupedC(fmt, weight->weight, scale, activation, output, routes->group_row_offset,
			down != 0u ? (const uint32_t *)0 : routes->route_source_token, routes->local_experts, expected_local, input_dimension, output_dimension,
			routes->multiprocessors, stream);
		if ( launch != LM_LAUNCH_ERR_SHAPE )
			return launch;
	}
	return down != 0u
		? LmLocalExpertsDownC(fmt, routes, weight->weight, scale, activation, output, input_dimension, output_dimension, stream, exact)
		: LmLocalExpertsUpC(fmt, routes, weight->weight, scale, activation, output, input_dimension, output_dimension, stream, exact);
}

static inline SparkStatus HyMergeSelected(HyState *state, SparkKvShard shard, const void *candidates, uint64_t rank_stride, uint32_t keep,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const HyConfig *g = HyCfg(state);
	const uint32_t rows = step->rows;
	for ( uint32_t first = 0u; first < rows; first += HY_SELECT_CHUNK )
	{
		const uint32_t count = rows - first < HY_SELECT_CHUNK ? rows - first : HY_SELECT_CHUNK;
		if ( LmIndexSelectMergeLaunchC((const uint8_t *)candidates + (uint64_t)first * keep * LM_INDEX_SHARD_CANDIDATE_BYTES, rank_stride, shard, keep,
				step->sequence_of_row + first, step->context_length, step->positions + first, g->index_topk, g->index_topk, count,
				state->bitmap_words, state->index_bitmaps, state->selected + (uint64_t)first * g->index_topk, HyBase(state)->kv_error, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( Hy4Skl2_hy4_split_selected_256(rows, 1u, 1u, 0u, 1u, stream, shard.degree, shard.rank, shard.grain,
			state->selected, step->sequence_of_row, step->context_length, step->positions, g->index_topk,
			state->split_positions, state->split_offsets) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyProjectAttnIn(HyState *state, const HyLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, bool has_idx, bool host_dense)
{
	const HyConfig *g = HyCfg(state);
	const uint32_t rows = step->rows, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t rank_heads = HyRankHeads(g), slot = HySlot(g);
	const bool prefill = CudaStagePrefillUnified(step);
	bool gate_done = false, idx_k_done = false, q_kv_done = false, kv_done = false;
	const uint32_t multi_rows = layer->q_a.codec == HY_CODEC_BF16 ? 16u : 8u;
	if ( !prefill && (rows <= multi_rows || exact != 0u) )
	{
		LmSkinnyDenseTarget targets[4];
		uint32_t count = 0u;
		if ( layer->q_a.codec == layer->kv_a.codec )
		{
			targets[count++] = (LmSkinnyDenseTarget){ layer->q_a.weight, state->q_resid, (float *)0, g->q_lora, g->q_lora, 0u, HyScales(&layer->q_a, 1u, g->q_lora, g->hidden) };
			targets[count++] = (LmSkinnyDenseTarget){ layer->kv_a.weight, state->kv, (float *)0, slot, slot, 0u, HyScales(&layer->kv_a, 1u, slot, g->hidden) };
			const bool add_gate = layer->gate.codec == layer->q_a.codec;
			if ( add_gate )
				targets[count++] = (LmSkinnyDenseTarget){ layer->gate.weight, state->gate, (float *)0, rank_heads * g->value_dim, rank_heads * g->value_dim, 0u, HyScales(&layer->gate, 1u, rank_heads * g->value_dim, g->hidden) };
			const bool add_ik = has_idx && layer->index_k.codec == layer->q_a.codec;
			if ( add_ik )
				targets[count++] = (LmSkinnyDenseTarget){ layer->index_k.weight, state->index_k, (float *)0, g->index_dim, g->index_dim, 0u, HyScales(&layer->index_k, 1u, g->index_dim, g->hidden) };
			if ( HySkinnyMulti(layer->q_a.codec, targets, count, state->normed, rows, g->hidden, stream, exact, LM_SKINNY_MULTI_MAX, 0, 0u) == LM_LAUNCH_OK )
			{
				q_kv_done = true; kv_done = true; gate_done = add_gate; idx_k_done = add_ik;
			}
		}
	}
	else if ( (prefill || (exact == 0u && rows > 8u)) && layer->q_a.codec != HY_CODEC_BF16 && layer->q_a.codec == layer->kv_a.codec && (g->hidden % 128u) == 0u )
	{
		HyScaled ws[4];
		uint16_t *ds[4];
		uint32_t ns[4];
		uint32_t count = 0u;
		ws[count] = layer->q_a; ds[count] = state->q_resid; ns[count++] = g->q_lora;
		ws[count] = layer->kv_a; ds[count] = state->kv; ns[count++] = slot;
		const bool add_gate = layer->gate.codec == layer->q_a.codec;
		if ( add_gate ) { ws[count] = layer->gate; ds[count] = state->gate; ns[count++] = rank_heads * g->value_dim; }
		const bool add_ik = has_idx && layer->index_k.codec == layer->q_a.codec;
		if ( add_ik ) { ws[count] = layer->index_k; ds[count] = state->index_k; ns[count++] = g->index_dim; }
		if ( HyDispatchMultiLinearMma(layer->q_a.codec == HY_CODEC_FP8_BLOCK128, ws, ds, ns, count, state->normed, rows, g->hidden, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		q_kv_done = true; kv_done = true; gate_done = add_gate; idx_k_done = add_ik;
	}
	else if ( !prefill && exact == 0u && rows <= 16u && has_idx && layer->kv_a.codec == layer->index_k.codec )
	{
		const LmSkinnyDenseTarget targets[2] = {
			{ layer->kv_a.weight, state->kv, (float *)0, slot, slot, 0u, HyScales(&layer->kv_a, 1u, slot, g->hidden) },
			{ layer->index_k.weight, state->index_k, (float *)0, g->index_dim, g->index_dim, 0u, HyScales(&layer->index_k, 1u, g->index_dim, g->hidden) }
		};
		if ( HySkinnyMulti(layer->kv_a.codec, targets, 2u, state->normed, rows, g->hidden, stream, 0u, LM_SKINNY_MULTI_MAX, 0, 0u) == LM_LAUNCH_OK )
		{
			kv_done = true; idx_k_done = true;
		}
	}
	if ( !q_kv_done )
	{
		if ( kv_done )
		{
			if ( HyLinear(&layer->q_a, state->normed, state->q_resid, rows, g->hidden, g->q_lora, step, stream, 0u) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( HyLinearPair(&layer->q_a, &layer->kv_a, state->normed, state->q_resid, state->kv, rows, g->hidden, g->q_lora, slot, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( !gate_done && HyLinear(&layer->gate, state->normed, state->gate, rows, g->hidden, rank_heads * g->value_dim, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( has_idx && !idx_k_done && HyLinear(&layer->index_k, state->normed, state->index_k, rows, g->hidden, g->index_dim, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( has_idx && !host_dense )
	{
		if ( !prefill && (rows <= 64u || exact != 0u) )
		{
			if ( Hy4Skl2_glm52_index_head_skip_256(g->index_heads, (rows + 7u) / 8u, 1u, 0u, 1u, stream,
					layer->index_weights, state->normed, state->index_weights, step->sequence_of_row, step->context_length, step->positions,
					rows, g->hidden, g->index_heads, g->index_topk) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( HyDense16(layer->index_weights, state->normed, (uint16_t *)0, state->index_weights, rows, g->hidden, g->index_heads, step, stream,
				rows == 1u ? g->index_topk : 0u) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttention(HyState *state, const HyFrame *frame, const HyLayer *layer, uint32_t index)
{
	const HyConfig *g = HyCfg(state);
	const CudaStageState *base = HyBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, degree = base->tp_degree, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t rank_heads = HyRankHeads(g), qk_dim = HyQkDim(g), slot = HySlot(g), idx_w = HyIndexWidth(g);
	const uint32_t kv_slot_b = HyKvSlotBytes(g), kv_page_b = kv_slot_b * g->page_slots;
	const uint32_t idx_slot_b = HyIndexSlotBytes(g);
	const bool prefill_unified = CudaStagePrefillUnified(step);
	const uint32_t force_mma = prefill_unified ? 1u : 0u;
	const uint64_t unit_bytes = (uint64_t)g->hidden * sizeof(uint16_t);
	const uint64_t record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * rank_heads * HyRecord(g) + record_unit - 1u) / record_unit * record_unit;
	const LmKvShardView *view = &state->kv_views[index];
	const bool has_idx = HyIndexerLayer(index);
	const bool host_dense = step->gather_context != 0u && step->gather_context <= g->index_topk;
	const bool run_idx = has_idx && !host_dense;
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > state->partial_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = HyProjectAttnIn(state, layer, step, stream, has_idx, host_dense);
	if ( status != SPARK_STATUS_OK )
		return status;
	const float log2_theta = log2f(g->rope_theta);
	if ( Hy4Skl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->q_resid, layer->q_norm, state->q_resid, g->q_lora, g->q_lora, g->epsilon) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( HyLinear(&layer->q_b, state->q_resid, state->q, rows, g->q_lora, rank_heads * qk_dim, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( run_idx )
	{
		if ( !prefill_unified && (rows <= 8u || exact != 0u) )
		{
			const uint32_t gx = (idx_w + 7u) / 8u, gy = (rows + 7u) / 8u;
			SparkGpuError err;
			if ( layer->index_q.codec == HY_CODEC_BF16 )
				err = Hy4Skl2_g5n_index_q_exact_skip_128(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk);
			else if ( layer->index_q.codec == HY_CODEC_FP8_BLOCK128 )
				err = Hy4Skl2_glm52_index_q_exact_skip_fp8_128(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk);
			else
				err = Hy4Skl2_hy4_index_q_exact_skip_mxfp8_128(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk);
			if ( err != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( !prefill_unified && exact == 0u && rows <= 64u )
		{
			const uint32_t gx = idx_w / 64u, gy = (rows + 15u) / 16u;
			SparkGpuError err;
			if ( layer->index_q.codec == HY_CODEC_BF16 )
				err = Hy4Skl2_hy4_index_q_mma_skip_bf16_256(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk);
			else if ( layer->index_q.codec == HY_CODEC_FP8_BLOCK128 )
				err = Hy4Skl2_hy4_index_q_mma_skip_fp8_256(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk);
			else
				err = Hy4Skl2_hy4_index_q_mma_skip_mxfp8_256(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk);
			if ( err != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( HyLinear(&layer->index_q, state->q_resid, state->index_q, rows, g->q_lora, idx_w, step, stream, 0u) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( rows == 1u && !prefill_unified )
	{
		if ( Hy4Skl2_glm52_kv_b_key_rope_b1_32(g->latent / 16u, rank_heads, 1u, 0u, 1u, stream, state->q, layer->uk,
				step->positions, (const float *)0, state->query, g->nope, g->latent, qk_dim, 0u, 3u, log2_theta) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( LmPerHeadProjectChainLaunchC(g->nope, g->latent, qk_dim, 0u, slot, state->q, layer->uk, state->query, rank_heads, rows, stream, exact, force_mma) != SPARK_GPU_SUCCESS ||
			Hy4Skl2_glm52_prefill_extract_rope_256((rows + 1u) / 2u, 1u, 1u, 0u, 1u, stream, state->q, state->query,
				step->positions, (const float *)0, rows, qk_dim, g->nope, slot, g->latent, log2_theta, 6u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint32_t gather_ctx = step->gather_context != 0u && step->gather_context <= state->context_capacity ? step->gather_context : 0u;
	const uint32_t old_ctx = gather_ctx > rows ? gather_ctx - rows : 0u;
	const uint64_t select_rows_max = (((uint64_t)base->max_rows + degree - 1u) / degree) * degree;
	const uint64_t comm_min = (uint64_t)degree * state->partial_stride * sizeof(float);
	const uint64_t cand_min = select_rows_max * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t send_cap_bytes = comm_min > cand_min ? comm_min : cand_min;
	const uint32_t sparse_blocks = (rows + 3u) / 4u;
	const uint32_t union_cap = 4u * g->index_topk;
	const uint64_t union_entries = (uint64_t)sparse_blocks * union_cap;
	const uint64_t pos_bytes = ((union_entries * sizeof(uint32_t) + 127u) / 128u) * 128u;
	const uint64_t mask_bytes = ((union_entries * sizeof(uint8_t) + 127u) / 128u) * 128u;
	const uint64_t cnt_bytes = (uint64_t)sparse_blocks * sizeof(uint32_t);
	const bool union_fits = pos_bytes + mask_bytes + cnt_bytes <= send_cap_bytes;
	const uint32_t prior_ctx = (!host_dense && !union_fits) ? gather_ctx : old_ctx;
	const uint32_t prior_local_keys = prior_ctx != 0u ? SparkKvShardGatherKeys(view->shard, prior_ctx) : 0u;
	const uint32_t kv_pack_units = prior_local_keys != 0u ? (uint32_t)(((uint64_t)prior_local_keys * kv_slot_b + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes;
	const uint32_t select_slice = (rows + degree - 1u) / degree;
	const uint32_t idx_keep = gather_ctx != 0u ? (SparkKvShardGatherKeys(view->shard, gather_ctx) < g->index_topk ? SparkKvShardGatherKeys(view->shard, gather_ctx) : g->index_topk) : 0u;
	const bool idx_fits = host_dense || (uint64_t)degree * select_slice * idx_keep * LM_INDEX_SHARD_CANDIDATE_BYTES <= send_cap_bytes;
	const bool use_kv_gather = prefill_unified && gather_ctx >= rows && kv_pack_units <= state->indexing_units_max && kv_rank_stride <= send_cap_bytes && idx_fits;
	CudaStageRowState(base, index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Hy4Skl2_hy4_kv_prep_store_256(rows, 1u, 1u, 0u, 1u, stream, state->kv, layer->kv_norm, step->positions,
			step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, view, (uint32_t)(use_kv_gather ? 1u : 0u), g->epsilon, log2_theta) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( has_idx )
	{
		const LmKvShardView *idx_view = &state->index_views[layer->index_slot];
		const float weight_scale = (float)(1.0 / sqrt((double)g->index_heads) / sqrt((double)g->index_dim));
		const uint32_t igx = host_dense ? rows : g->index_heads + 1u, igy = host_dense ? 1u : rows;
		if ( Hy4Skl2_hy4_index_prep_store_128(igx, igy, 1u, 0u, 1u, stream, state->index_q, state->index_k,
				layer->index_k_norm, layer->index_k_bias, state->index_weights, step->positions,
				step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, step->context_length, idx_view,
				(uint32_t)(host_dense ? 1u : 0u), g->index_heads, g->index_topk, weight_scale, g->index_norm_epsilon, log2_theta) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageRowState(base, index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( use_kv_gather )
	{
		if ( run_idx )
		{
			const LmKvShardView *idx_view = &state->index_views[layer->index_slot];
			const uint32_t local_keys = SparkKvShardGatherKeys(idx_view->shard, gather_ctx);
			const uint32_t score_stride = local_keys > 0u && local_keys <= state->local_capacity ? local_keys : state->local_capacity;
			const uint32_t keep = score_stride < g->index_topk ? score_stride : g->index_topk;
			uint8_t *cand_local = (uint8_t *)state->received;
			if ( LmWeightedSparseScoreLaunchC(g->page_slots, idx_slot_b, g->index_heads, g->index_dim, 0u, 1u, 0, *idx_view, state->index_q,
					state->index_weights, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, 1.0f,
					state->index_scores, stream, 0, 0, g->index_topk) != SPARK_GPU_SUCCESS ||
				LmIndexSelectLocalLaunchC(idx_view->shard, state->index_scores, score_stride, step->sequence_of_row,
					step->context_length, step->positions, keep, g->index_topk, rows, cand_local, HyBase(state)->kv_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( degree > 1u )
			{
				const uint32_t padded_rows = select_slice * degree;
				if ( padded_rows > rows )
				{
					const uint64_t pad_elems = (uint64_t)(padded_rows - rows) * keep;
					if ( Hy4Skl2_g5n_pad_candidates_256((uint32_t)((pad_elems + HY_THREADS - 1u) / HY_THREADS), 1u, 1u, 0u, 1u,
							stream, cand_local, rows, padded_rows, keep) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, 2u * select_slice, 2u * keep, state->received, state->send);
				if ( status != SPARK_STATUS_OK )
					return status;
				const uint32_t own_first = base->tp_rank * select_slice;
				const uint32_t own_rows = own_first < rows ? (rows - own_first < select_slice ? rows - own_first : select_slice) : 0u;
				for ( uint32_t first = 0u; first < own_rows; first += HY_SELECT_CHUNK )
				{
					const uint32_t count = own_rows - first < HY_SELECT_CHUNK ? own_rows - first : HY_SELECT_CHUNK;
					if ( LmIndexSelectMergeLaunchC((const uint8_t *)state->send + (uint64_t)first * keep * LM_INDEX_SHARD_CANDIDATE_BYTES,
							(uint64_t)select_slice * keep, idx_view->shard, keep, step->sequence_of_row + own_first + first,
							step->context_length, step->positions + own_first + first, g->index_topk, g->index_topk, count,
							state->bitmap_words, state->index_bitmaps, state->split_positions + (uint64_t)first * g->index_topk,
							HyBase(state)->kv_error, stream) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, select_slice, 2u * g->index_topk, state->split_positions, state->selected);
				if ( status != SPARK_STATUS_OK )
					return status;
			}
			else
			{
				for ( uint32_t first = 0u; first < rows; first += HY_SELECT_CHUNK )
				{
					const uint32_t count = rows - first < HY_SELECT_CHUNK ? rows - first : HY_SELECT_CHUNK;
					if ( LmIndexSelectMergeLaunchC(cand_local + (uint64_t)first * keep * LM_INDEX_SHARD_CANDIDATE_BYTES, (uint64_t)rows * keep,
							idx_view->shard, keep, step->sequence_of_row + first, step->context_length, step->positions + first, g->index_topk,
							g->index_topk, count, state->bitmap_words, state->index_bitmaps, state->selected + (uint64_t)first * g->index_topk,
							HyBase(state)->kv_error, stream) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
		}
		LmKvShardGatherAllView all_view;
		memset(&all_view, 0, sizeof(all_view));
		if ( prior_ctx != 0u )
		{
			if ( Hy4Skl2_g5n_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream, step->sequence_of_row, prior_ctx, state->gather_seq, state->gather_offset, state->gather_context) != SPARK_GPU_SUCCESS ||
				LmKvShardGatherPackRangeLaunchC(*view, state->gather_seq, state->gather_offset, state->gather_context, 1u, 0u, LM_KV_SHARD_KEYS_ALL,
					prior_local_keys, (uint8_t *)state->send, g->page_slots, kv_page_b, kv_slot_b, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, state->send, state->gathered);
			if ( status != SPARK_STATUS_OK )
				return status;
			if ( LmKvShardGatherAllViewInitC(&all_view, g->page_slots, 1u, view->pages, view->shard, (const uint8_t *)state->gathered,
					kv_rank_stride, state->gather_offset, state->gather_context) != 0 )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const uint64_t local_partial_stride = (uint64_t)rows * rank_heads * HyRecord(g);
		const float *rank_sinks = layer->sinks + (uint64_t)base->tp_rank * rank_heads;
		const uint32_t prefill_shared = LmPrefillAttnSharedBytesC(slot, LM_PREFILL_ATTN_QUERIES);
		if ( !host_dense )
		{
			if ( union_fits )
			{
				uint8_t *ubase = (uint8_t *)state->received;
				uint32_t *u_pos = (uint32_t *)ubase;
				uint8_t *u_mask = ubase + pos_bytes;
				uint32_t *u_cnt = (uint32_t *)(ubase + pos_bytes + mask_bytes);
				if ( has_idx )
				{
					if ( Hy4Skl2_k3_fill_dense_selected_256(rows, 1u, 1u, 0u, 1u, stream,
							step->sequence_of_row, step->context_length, step->positions, state->selected, g->index_topk) != SPARK_GPU_SUCCESS ||
						LmPrefillSparseUnionLaunchC(4u, g->index_topk, sparse_blocks, state->selected, step->positions, rows, (const uint32_t *)0,
							union_cap, u_pos, u_mask, u_cnt, stream) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				if ( Hy4Skl2_hy4_gather_prefill_sparse_256(sparse_blocks, 1u, 1u, prefill_shared, 1u, stream,
						state->query, &all_view, state->kv, old_ctx, step->sequence_of_row, step->positions, rank_sinks,
						(float)(1.0 / sqrt((double)qk_dim)), state->latent, rows, u_pos, u_mask, u_cnt, union_cap) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else
			{
				if ( Hy4Skl2_hy4_split_selected_256(rows, 1u, 1u, 0u, 1u, stream, all_view.shard.degree, all_view.shard.rank,
						all_view.shard.grain, state->selected, step->sequence_of_row, step->context_length, step->positions,
						g->index_topk, state->split_positions, state->split_offsets) != SPARK_GPU_SUCCESS ||
					LmLatentShardAttendHeadsLaunchC(g->page_slots, kv_page_b, kv_slot_b, g->latent, g->rope, LmKvShardGatherAllToAnyView(all_view),
						state->query, (uint64_t)rows * rank_heads * slot, rank_heads, rank_heads, step->sequence_of_row, step->context_length,
						step->positions, state->selected, g->index_topk, g->index_topk, (float)(1.0 / sqrt((double)qk_dim)), state->send,
						local_partial_stride, rank_heads, 1u, rows, stream, state->split_positions, state->split_offsets, 4u, 0, 0) != SPARK_GPU_SUCCESS ||
					LmLatentShardMergeLaunchC(g->latent, state->send, local_partial_stride, 1u, rank_heads, state->latent, rows, stream, rank_sinks) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		else
		{
			if ( Hy4Skl2_hy4_gather_prefill_dense_256((rows + 3u) / 4u, 1u, 1u, prefill_shared, 1u, stream,
					state->query, &all_view, state->kv, old_ctx, step->sequence_of_row, step->positions, rank_sinks,
					(float)(1.0 / sqrt((double)qk_dim)), state->latent, rows, (const uint32_t *)0, (const uint8_t *)0, (const uint32_t *)0, 0u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else
	{
		uint64_t query_stride = (uint64_t)rows * rank_heads * slot;
		if ( run_idx )
		{
			const LmKvShardView *idx_view = &state->index_views[layer->index_slot];
			const uint32_t ctx = step->gather_context != 0u && step->gather_context <= state->context_capacity ? step->gather_context : state->context_capacity;
			const uint32_t local_keys = SparkKvShardGatherKeys(idx_view->shard, ctx);
			const uint32_t score_stride = local_keys > 0u && local_keys <= state->local_capacity ? local_keys : state->local_capacity;
			const uint32_t keep = score_stride < g->index_topk ? score_stride : g->index_topk;
			const uint64_t cand_offset = (uint64_t)rows * rank_heads * slot * sizeof(uint16_t);
			const uint32_t gather_units = (uint32_t)((cand_offset + (uint64_t)rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES + unit_bytes - 1u) / unit_bytes);
			uint8_t *cand_local = (uint8_t *)state->query + cand_offset;
			const uint32_t *forks = step->tree != 0u ? step->fork_positions : (const uint32_t *)0;
			const uint32_t *offs = step->tree != 0u ? step->slot_offsets : (const uint32_t *)0;
			SparkGpuError score_err;
			if ( rows <= 8u )
			{
				const uint32_t raw_bx = (score_stride + LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS - 1u) / (LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS);
				score_err = Hy4Skl2_glm52_index_score_skip_h32_r1(raw_bx < 48u ? raw_bx : 48u, rows, 1u, 0u, 1u, stream, state->index_q,
					state->index_weights, idx_view, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, 1.0f,
					state->index_scores, forks, offs, g->index_topk);
			}
			else
			{
				const uint32_t raw_bx = (score_stride + LM_INDEX_SCORE_TILE_POSITIONS - 1u) / LM_INDEX_SCORE_TILE_POSITIONS;
				score_err = Hy4Skl2_glm52_index_score_skip_h32_r8(raw_bx < 48u ? raw_bx : 48u, (rows + LM_INDEX_SCORE_WARPS - 1u) / LM_INDEX_SCORE_WARPS, 1u, 0u, 1u, stream,
					state->index_q, state->index_weights, idx_view, step->sequence_of_row, step->context_length, step->positions, rows,
					score_stride, 1.0f, state->index_scores, forks, offs, g->index_topk);
			}
			if ( score_err != SPARK_GPU_SUCCESS ||
				LmIndexSelectLocalLaunchC(idx_view->shard, state->index_scores, score_stride, step->sequence_of_row,
					step->context_length, step->positions, keep, g->index_topk, rows, cand_local, HyBase(state)->kv_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, gather_units, 0u, state->query, state->gathered);
			if ( status != SPARK_STATUS_OK )
				return status;
			query_stride = (uint64_t)gather_units * g->hidden;
			status = HyMergeSelected(state, idx_view->shard, (const uint8_t *)state->gathered + cand_offset,
				(uint64_t)gather_units * (unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES), keep, step, stream);
			if ( status != SPARK_STATUS_OK )
				return status;
		}
		else
		{
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, rank_heads * slot, state->query, state->gathered);
			if ( status != SPARK_STATUS_OK )
				return status;
		}
		if ( LmLatentShardAttendHeadsLaunchC(g->page_slots, kv_page_b, kv_slot_b, g->latent, g->rope, LmKvShardToAnyView(*view),
				state->gathered, query_stride, rank_heads, rank_heads * degree, step->sequence_of_row, step->context_length, step->positions,
				host_dense ? (const uint32_t *)0 : state->selected, g->index_topk, g->index_topk, (float)(1.0 / sqrt((double)qk_dim)),
				state->send, partial_stride, rank_heads, 1u, rows, stream,
				host_dense ? (const uint32_t *)0 : state->split_positions, host_dense ? (const uint32_t *)0 : state->split_offsets, 4u,
				step->tree != 0u ? step->fork_positions : (const uint32_t *)0, step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->send, state->received);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( LmLatentShardMergeLaunchC(g->latent, state->received, partial_stride, degree, rank_heads, state->latent, rows, stream,
				layer->sinks + (uint64_t)base->tp_rank * rank_heads) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkGpuError uv_err = SPARK_GPU_SUCCESS;
	if ( rows == 1u && !prefill_unified )
		uv_err = Hy4Skl2_glm52_kv_b_value_b1_gate_32(g->value_dim / 16u, rank_heads, 1u, 0u, 1u, stream,
			state->latent, layer->uv, state->gate, state->value, g->latent, g->value_dim, g->value_dim, 0u, 2u);
	else if ( !prefill_unified && rows <= LM_PROJECT_CHAIN_ROWS )
	{
		if ( rows == 2u )
			uv_err = Hy4Skl2_glm52_kv_b_value_chain_r2(g->value_dim / 16u, rank_heads, 1u, 0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, rank_heads, rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
		else if ( rows <= 4u )
			uv_err = Hy4Skl2_glm52_kv_b_value_chain_r4(g->value_dim / 16u, rank_heads, 1u, 0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, rank_heads, rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
		else
			uv_err = Hy4Skl2_glm52_kv_b_value_chain_r8(g->value_dim / 16u, rank_heads, 1u, 0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, rank_heads, rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
	}
	else if ( exact == 0u )
		uv_err = Hy4Skl2_glm52_kv_b_value_mma_gate_128(g->value_dim / LM_PROJECT_MMA_OUTPUTS, rank_heads, (rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS,
			0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, rank_heads, rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
	else
	{
		if ( LmPerHeadProjectChainLaunchC(g->latent, g->value_dim, g->latent, 0u, g->value_dim, state->latent, layer->uv, state->value, rank_heads, rows, stream, exact, force_mma) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		uv_err = Hy4Skl2_ling_output_gate_256(rows, 1u, 1u, 0u, 1u, stream, state->value, state->gate, rank_heads * g->value_dim);
	}
	if ( uv_err != SPARK_GPU_SUCCESS ||
		HyLinear(&layer->out, state->value, state->partial, rows, rank_heads * g->value_dim, g->hidden, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyDense(HyState *state, const HyFrame *frame, const HyLayer *layer)
{
	const HyConfig *g = HyCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows;
	if ( HyLinear(&layer->ffn_gate_up, state->normed, state->gate_up, rows, g->hidden, 2u * state->ffn_rows, step, stream, 0u) != LM_LAUNCH_OK ||
		Hy4Skl2_ling_silu_mul_limit_256(rows, 1u, 1u, 0u, 1u, stream, state->gate_up, state->intermediate, state->ffn_rows, 0u, INFINITY) != SPARK_GPU_SUCCESS ||
		HyLinear(&layer->ffn_down, state->intermediate, state->partial, rows, state->ffn_rows, g->hidden, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyLaunchFusedMoeMma(const HyConfig *g, uint32_t id, uint32_t tile_m, uint32_t stages, const HyState *state,
	const HyLayer *layer, const uint16_t *normed, uint32_t expected_local, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t smem_bytes = stages * (tile_m * 256u + 2u * 64u * 128u) + (g->local_experts + 1u) * (uint32_t)sizeof(uint32_t);
	uint32_t blocks = Hy4PersistentBlocks(sms, smem_bytes);
	const uint64_t tile_bound = ((uint64_t)expected_local / tile_m + g->local_experts) * (g->moe_inter / 64u);
	if ( tile_bound < blocks )
		blocks = (uint32_t)tile_bound;
	const SparkGpuArg a[13] = {
		SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w1.scale), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(layer->moe_w3.scale),
		SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(state->expert_act), SparkGpuArgU32(g->local_experts), SparkGpuArgU32(g->hidden), SparkGpuArgU32(g->moe_inter), SparkGpuArgF32(g->swiglu_limit)
	};
	return Hy4Skl2LaunchArgs(id, blocks, 1u, 1u, 256u, 1u, smem_bytes, stream, a, 13u) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus HyLaunchMoeW2Mma(const HyConfig *g, uint32_t id, uint32_t tile_m, uint32_t tile_n, uint32_t stages, const HyState *state,
	const HyLayer *layer, uint32_t expected_local, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t smem_bytes = stages * (tile_m * 256u + tile_n * 128u) + (g->local_experts + 1u) * (uint32_t)sizeof(uint32_t);
	uint32_t blocks = Hy4PersistentBlocks(sms, smem_bytes);
	const uint64_t tile_bound = ((uint64_t)expected_local / tile_m + g->local_experts) * (g->hidden / tile_n);
	if ( tile_bound < blocks )
		blocks = (uint32_t)tile_bound;
	const SparkGpuArg a[8] = {
		SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(layer->moe_w2.scale), SparkGpuArgP(state->expert_act),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out),
		SparkGpuArgU32(g->local_experts), SparkGpuArgU32(g->moe_inter), SparkGpuArgU32(g->hidden)
	};
	return Hy4Skl2LaunchArgs(id, blocks, 1u, 1u, 256u, 1u, smem_bytes, stream, a, 8u) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus HyDispatchFusedMoePair(const HyConfig *g, bool fp8_f32, const HyState *state, const HyLayer *layer, const uint16_t *normed,
	uint32_t expected_local, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t mean_rows = (expected_local + g->local_experts - 1u) / g->local_experts;
	SparkStatus st;
	if ( mean_rows > 40u )
		st = HyLaunchFusedMoeMma(g, fp8_f32 ? HY4SKL2_hy4_moe_mma_w1w3_fp8_m96 : HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m96, 96u, 2u, state, layer, normed, expected_local, sms, stream);
	else if ( mean_rows > 24u )
		st = HyLaunchFusedMoeMma(g, fp8_f32 ? HY4SKL2_hy4_moe_mma_w1w3_fp8_m64 : HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m64, 64u, 3u, state, layer, normed, expected_local, sms, stream);
	else if ( mean_rows > 10u )
		st = HyLaunchFusedMoeMma(g, fp8_f32 ? HY4SKL2_hy4_moe_mma_w1w3_fp8_m32 : HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m32, 32u, 2u, state, layer, normed, expected_local, sms, stream);
	else
		st = HyLaunchFusedMoeMma(g, fp8_f32 ? HY4SKL2_hy4_moe_mma_w1w3_fp8_m16 : HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m16, 16u, 2u, state, layer, normed, expected_local, sms, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( mean_rows > 40u )
		return HyLaunchMoeW2Mma(g, fp8_f32 ? HY4SKL2_hy4_moe_mma_w2_fp8_m96 : HY4SKL2_hy4_moe_mma_w2_mxfp8_m96, 96u, 64u, 3u, state, layer, expected_local, sms, stream);
	if ( mean_rows > 24u )
		return HyLaunchMoeW2Mma(g, fp8_f32 ? HY4SKL2_hy4_moe_mma_w2_fp8_m64 : HY4SKL2_hy4_moe_mma_w2_mxfp8_m64, 64u, 128u, 3u, state, layer, expected_local, sms, stream);
	if ( mean_rows > 10u )
		return HyLaunchMoeW2Mma(g, fp8_f32 ? HY4SKL2_hy4_moe_mma_w2_fp8_m32 : HY4SKL2_hy4_moe_mma_w2_mxfp8_m32, 32u, 128u, 2u, state, layer, expected_local, sms, stream);
	return HyLaunchMoeW2Mma(g, fp8_f32 ? HY4SKL2_hy4_moe_mma_w2_fp8_m16 : HY4SKL2_hy4_moe_mma_w2_mxfp8_m16, 16u, 128u, 2u, state, layer, expected_local, sms, stream);
}

static inline SparkStatus HySharedFfn(HyState *state, const HyLayer *layer, const uint16_t *normed, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const HyConfig *g = HyCfg(state);
	const uint32_t rows = step->rows, exact = step->commit == 0u ? 1u : 0u;
	if ( !CudaStagePrefillUnified(step) && (rows <= 8u || exact != 0u) )
	{
		const uint32_t blocks = (state->shared_rows + 1u) / 2u;
		SparkGpuError err;
		if ( layer->shared_gate_up.codec == HY_CODEC_BF16 )
			err = Hy4Skl2_hy4_shared_gate_up_silu_bf16_64(blocks, 1u, 1u, 0u, 1u, stream, layer->shared_gate_up.weight, normed, state->shared_act, g->hidden, state->shared_rows, rows);
		else if ( layer->shared_gate_up.codec == HY_CODEC_FP8_BLOCK128 )
			err = Hy4Skl2_hy4_shared_gate_up_silu_fp8_64(blocks, 1u, 1u, 0u, 1u, stream, layer->shared_gate_up.weight, layer->shared_gate_up.scale, normed, state->shared_act, g->hidden, state->shared_rows, rows);
		else
			err = Hy4Skl2_hy4_shared_gate_up_silu_mxfp8_64(blocks, 1u, 1u, 0u, 1u, stream, layer->shared_gate_up.weight, layer->shared_gate_up.scale, normed, state->shared_act, g->hidden, state->shared_rows, rows);
		if ( err != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( HyLinear(&layer->shared_gate_up, normed, state->shared_gate_up, rows, g->hidden, 2u * state->shared_rows, step, stream, 0u) != LM_LAUNCH_OK ||
		Hy4Skl2_ling_silu_mul_limit_256(rows, 1u, 1u, 0u, 1u, stream, state->shared_gate_up, state->shared_act, state->shared_rows, 0u, INFINITY) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( HyLinear(&layer->shared_down, state->shared_act, state->shared_out, rows, state->shared_rows, g->hidden, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyExperts(HyState *state, const HyFrame *frame, const HyLayer *layer)
{
	const HyConfig *g = HyCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, routes = rows * g->top_k, exact = step->commit == 0u ? 1u : 0u;
	const uint16_t *normed = state->normed;
	if ( HyDense16(layer->router, normed, (uint16_t *)0, state->router_logits, rows, g->hidden, g->experts, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, g->top_k, g->local_experts + 1u);
	const uint32_t n_up = (g->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (g->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( routes <= 32u )
	{
		if ( Hy4Skl2_hy4_sigmoid_route_small_256(1u, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias,
				rows, g->experts, state->expert_first, g->local_experts, g->route_scale, step->route_fault,
				state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row,
				state->route_source_token, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t warps = HY_THREADS / LM_WARP_LANES;
		if ( Hy4Skl2_ling_group_topk_256((rows + warps - 1u) / warps, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias,
				rows, g->experts, 1u, 1u, state->expert_first, g->local_experts, g->route_scale, step->route_fault, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS ||
			Hy4Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, state->route_weight,
				routes, g->top_k, g->local_experts + 1u, state->group_row_offset, state->route_packed_row,
				state->route_source_token, state->route_global, state->packed_weight, tile_m, n_up, state->tile_prefix_up,
				n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( HySharedFfn(state, layer, normed, step, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t force_stream = CudaStagePrefillUnified(step) ? 1u : 0u;
	const uint32_t sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
	const uint32_t expected_local = (uint32_t)(((uint64_t)routes * g->local_experts + g->experts - 1u) / g->experts);
	if ( force_stream == 0u && (exact != 0u || rows <= 8u) &&
		layer->moe_w1.codec != HY_CODEC_BF16 && layer->moe_w1.codec == layer->moe_w3.codec && layer->moe_w1.codec == layer->moe_w2.codec )
	{
		const uint32_t persistent_blocks = sms * 4u;
		const bool fp8_f32 = layer->moe_w1.codec == HY_CODEC_FP8_BLOCK128;
		const uint32_t dn_lanes = (g->moe_inter / 16u) >= 32u ? 32u : 16u;
		const uint32_t dn_cols = (128u / dn_lanes) * 4u;
		const SparkGpuError w13_err = fp8_f32
			? Hy4Skl2_hy4_moe_fast_w1w3_fp8_128(persistent_blocks, 1u, 1u, 0u, 1u, stream, layer->moe_w1.weight, layer->moe_w1.scale, layer->moe_w3.weight, layer->moe_w3.scale, normed, state->packed_weight, state->route_source_token, state->group_row_offset, state->expert_act, g->local_experts, g->hidden, g->moe_inter, rows, g->swiglu_limit)
			: Hy4Skl2_hy4_moe_fast_w1w3_mxfp8_128(persistent_blocks, 1u, 1u, 0u, 1u, stream, layer->moe_w1.weight, layer->moe_w1.scale, layer->moe_w3.weight, layer->moe_w3.scale, normed, state->packed_weight, state->route_source_token, state->group_row_offset, state->expert_act, g->local_experts, g->hidden, g->moe_inter, rows, g->swiglu_limit);
		if ( w13_err != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( rows == 1u )
		{
			const uint32_t gx = (g->hidden + dn_cols - 1u) / dn_cols;
			const SparkGpuError ferr = dn_lanes == 32u
				? (fp8_f32 ? Hy4Skl2_hy4_moe_small_w2_finalize_fp8_l32_128(gx, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial, g->top_k, g->local_experts, g->moe_inter, g->hidden)
					: Hy4Skl2_hy4_moe_small_w2_finalize_mxfp8_l32_128(gx, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial, g->top_k, g->local_experts, g->moe_inter, g->hidden))
				: (fp8_f32 ? Hy4Skl2_hy4_moe_small_w2_finalize_fp8_l16_128(gx, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial, g->top_k, g->local_experts, g->moe_inter, g->hidden)
					: Hy4Skl2_hy4_moe_small_w2_finalize_mxfp8_l16_128(gx, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial, g->top_k, g->local_experts, g->moe_inter, g->hidden));
			return ferr == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
		}
		const SparkGpuError w2_err = dn_lanes == 32u
			? (fp8_f32 ? Hy4Skl2_hy4_moe_fast_w2_fp8_l32_128(persistent_blocks, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out, g->local_experts, g->moe_inter, g->hidden)
				: Hy4Skl2_hy4_moe_fast_w2_mxfp8_l32_128(persistent_blocks, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out, g->local_experts, g->moe_inter, g->hidden))
			: (fp8_f32 ? Hy4Skl2_hy4_moe_fast_w2_fp8_l16_128(persistent_blocks, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out, g->local_experts, g->moe_inter, g->hidden)
				: Hy4Skl2_hy4_moe_fast_w2_mxfp8_l16_128(persistent_blocks, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out, g->local_experts, g->moe_inter, g->hidden));
		if ( w2_err != SPARK_GPU_SUCCESS ||
			Hy4Skl2_ling_moe_local_finalize_256(LmVecBlocksC(g->hidden, HY_THREADS), rows, 1u, 0u, 1u, stream,
				state->expert_out, state->route_packed_row, state->route_expert, (const float *)0, state->shared_out, state->partial,
				g->top_k, g->local_experts, g->hidden, 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const LmLocalExpertRoutes expert_routes = {
		state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down,
		rows, routes, g->top_k, g->local_experts, step->multiprocessors
	};
	if ( exact == 0u && (force_stream != 0u || rows > 8u) && layer->moe_w1.codec != HY_CODEC_BF16 &&
		layer->moe_w1.codec == layer->moe_w3.codec && layer->moe_w1.codec == layer->moe_w2.codec )
	{
		const SparkStatus mma_status = HyDispatchFusedMoePair(g, layer->moe_w1.codec == HY_CODEC_FP8_BLOCK128, state, layer, normed, expected_local, sms, stream);
		if ( mma_status != SPARK_STATUS_OK )
			return mma_status;
		return Hy4Skl2_ling_moe_local_finalize_256(LmVecBlocksC(g->hidden, HY_THREADS), rows, 1u, 0u, 1u, stream,
			state->expert_out, state->route_packed_row, state->route_expert, (const float *)0, state->shared_out, state->partial,
			g->top_k, g->local_experts, g->hidden, 0u) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( HyExpertProjection(g, &expert_routes, &layer->moe_w1, normed, state->expert_gate, 0u, g->hidden, g->moe_inter, exact, stream, force_stream) != LM_LAUNCH_OK ||
		HyExpertProjection(g, &expert_routes, &layer->moe_w3, normed, state->expert_up, 0u, g->hidden, g->moe_inter, exact, stream, force_stream) != LM_LAUNCH_OK ||
		Hy4Skl2_ling_silu_clamp_packed_256(LmVecBlocksC(g->moe_inter, HY_THREADS), routes, 1u, 0u, 1u, stream,
			state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, g->local_experts, state->expert_act, g->moe_inter, 6u, g->swiglu_limit) != SPARK_GPU_SUCCESS ||
		HyExpertProjection(g, &expert_routes, &layer->moe_w2, state->expert_act, state->expert_out, 1u, g->moe_inter, g->hidden, exact, stream, force_stream) != LM_LAUNCH_OK ||
		Hy4Skl2_ling_moe_local_finalize_256(LmVecBlocksC(g->hidden, HY_THREADS), rows, 1u, 0u, 1u, stream,
			state->expert_out, state->route_packed_row, state->route_expert, (const float *)0, state->shared_out, state->partial,
			g->top_k, g->local_experts, g->hidden, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyHyperStep(HyState *state, const HyFrame *frame, const HyLayer *layer, HyHyperPart part, bool has_post)
{
	const HyConfig *g = HyCfg(state);
	const bool ffn = part == HY_FFN_PART;
	const uint32_t rows = frame->step->rows;
	const float *fn = ffn ? layer->mlp_hc_fn : layer->attn_hc_fn;
	const float *hc_scale = ffn ? layer->mlp_hc_scale : layer->attn_hc_scale;
	const float *hc_base = ffn ? layer->mlp_hc_base : layer->attn_hc_base;
	const uint16_t *norm_w = ffn ? layer->post_norm : layer->input_norm;
	if ( g->streams == 4u && (g->hidden % (HY_THREADS * 8u)) == 0u && rows > 512u )
	{
		const uint32_t hc_smem = g->streams * g->hidden * (uint32_t)sizeof(uint16_t);
		const SparkGpuError err = has_post
			? Hy4Skl2_hy4_hc_fused_single_pass_p1(rows, 1u, 1u, hc_smem, 1u, frame->stream, state->streams, state->hc_post, state->partial, fn, hc_base, hc_scale, state->hc_post, norm_w, state->normed, g->hidden, g->epsilon, g->hc_epsilon, g->hc_magnitude)
			: Hy4Skl2_hy4_hc_fused_single_pass_p0(rows, 1u, 1u, hc_smem, 1u, frame->stream, state->streams, fn, hc_base, hc_scale, state->hc_post, norm_w, state->normed, g->hidden, g->epsilon, g->hc_epsilon, g->hc_magnitude);
		return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	float *hc_buf = rows <= LM_HC_MIX_SPLIT_ROWS ? state->hc_partial : (float *)state->expert_out;
	SparkGpuError dot_err;
	if ( rows <= 16u )
		dot_err = has_post
			? Hy4Skl2_hy4_hc_post_dot_small_p1(rows, 16u, 1u, 0u, 1u, frame->stream, state->streams, state->hc_post, state->partial, fn, hc_buf, g->hidden)
			: Hy4Skl2_hy4_hc_post_dot_small_p0(rows, 16u, 1u, 0u, 1u, frame->stream, state->streams, fn, hc_buf, g->hidden);
	else
		dot_err = has_post
			? Hy4Skl2_hy4_hc_post_dot_tile_p1((rows + 7u) / 8u, 16u, 1u, 0u, 1u, frame->stream, state->streams, state->hc_post, state->partial, fn, hc_buf, g->hidden, rows)
			: Hy4Skl2_hy4_hc_post_dot_tile_p0((rows + 7u) / 8u, 16u, 1u, 0u, 1u, frame->stream, state->streams, fn, hc_buf, g->hidden, rows);
	if ( dot_err != SPARK_GPU_SUCCESS ||
		Hy4Skl2_hy4_hc_mix_norm_256(rows, 1u, 1u, 0u, 1u, frame->stream, state->streams, hc_buf, hc_base, hc_scale,
			state->hc_post, norm_w, state->normed, g->hidden, g->epsilon, g->hc_epsilon, g->hc_magnitude) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	HyState *state = (HyState *)model;
	HyFrame *frame = (HyFrame *)frame_void;
	const CudaStageState *base = HyBaseC(state);
	const HyConfig *g = HyCfg(state);
	SparkStatus status = CudaStageCheckTreeBeginC(step, false, 0);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	frame->step = step;
	frame->stream = (SparkGpuStream)queue;
	if ( Hy4Skl2_hy4_hc_expand_256(LmVecBlocksC(g->hidden, HY_THREADS), step->rows, 1u, 0u, 1u, frame->stream, step->hidden_bf16, state->streams, g->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return HyHyperStep(state, frame, &state->layers[0], HY_ATTENTION_PART, false);
}

static inline SparkStatus HyStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	HyState *state = (HyState *)model;
	const HyFrame *frame = (const HyFrame *)frame_void;
	const HyConfig *g = HyCfg(state);
	const HyLayer *layer = &state->layers[index];
	(void)queue;
	SparkStatus status = HyAttention(state, frame, layer, index);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(HyBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK )
		status = HyHyperStep(state, frame, layer, HY_FFN_PART, true);
	if ( status == SPARK_STATUS_OK )
		status = index < g->dense_layers ? HyDense(state, frame, layer) : HyExperts(state, frame, layer);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(HyBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK )
	{
		if ( index + 1u < g->layers )
			status = HyHyperStep(state, frame, &state->layers[index + 1u], HY_ATTENTION_PART, true);
		else if ( Hy4Skl2_hy4_hc_post_256(LmVecBlocksC(g->hidden, HY_THREADS), frame->step->rows, 1u, 0u, 1u, frame->stream,
				state->streams, state->partial, state->hc_post, g->hidden) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( status == SPARK_STATUS_OK )
		status = CudaStageLaunched();
	if ( status == SPARK_STATUS_OK )
		CudaStageLayerDone(HyBaseC(state), index);
	return status;
}

static inline SparkStatus HyStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	HyState *state = (HyState *)model;
	const HyFrame *frame = (const HyFrame *)frame_void;
	const HyConfig *g = HyCfg(state);
	(void)queue;
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( LmHcMixC(g->streams, g->streams, g->hidden, state->streams, state->head_hc_fn, state->head_hc_scale, state->head_hc_base,
			state->hc_partial, (float *)0, frame->step->hidden_bf16, frame->step->rows, g->epsilon, g->hc_epsilon, 0.0f, frame->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus HyStep(void *model, const SparkStageRunnerStep *step, void *stream)
{
	const HyConfig *g = HyCfg((const HyState *)model);
	HyFrame frame;
	SparkStatus status = HyStepBegin(model, step, &frame, stream);
	for ( uint32_t index = 0u; index < g->layers && status == SPARK_STATUS_OK; ++index )
		status = HyStepLayer(model, &frame, index, stream);
	return HyStepEnd(model, &frame, status, stream);
}

static inline SparkStatus HyKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
{
	HyState *state = (HyState *)model;
	const CudaStageState *base = HyBaseC(state);
	const HyConfig *g = HyCfg(state);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const SparkStatus status = CudaStageKeepRowsCheck(base, step, kept);
	if ( status != SPARK_STATUS_OK || step->tree == 0u )
		return status;
	const uint32_t kv_s = HyKvSlotBytes(g), idx_s = HyIndexSlotBytes(g);
	CudaStageKeepMoveViewsC(g->page_slots, kv_s * g->page_slots, kv_s, base, state->kv_views, g->layers, HySlot(g), step->rows, step, kept, stream, true);
	CudaStageKeepMoveViewsC(g->page_slots, idx_s * g->page_slots, idx_s, base, state->index_views, g->index_layers, g->index_dim, step->rows, step, kept, stream, true);
	return CudaStageLaunched();
}

static inline uint64_t HyPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	HyState *state = (HyState *)model;
	CudaStageState *st = HyBase(state);
	const HyConfig *g = HyCfg(state);
	const uint64_t rows = st->max_rows, routes = rows * g->top_k, groups = g->local_experts + 2u;
	const uint64_t unit_bytes = (uint64_t)g->hidden * sizeof(uint16_t);
	const uint64_t width = rows * unit_bytes, chunk = rows < HY_SELECT_CHUNK ? rows : HY_SELECT_CHUNK;
	const uint64_t select_rows = ((rows + st->tp_degree - 1u) / st->tp_degree) * st->tp_degree;
	const uint64_t comm_min = (uint64_t)st->tp_degree * state->partial_stride * sizeof(float);
	const uint64_t cand_min = select_rows * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t comm_bytes = comm_min > cand_min ? comm_min : cand_min;
	const uint32_t rank_heads = HyRankHeads(g);
	const CudaStageSlice plan[] =
	{
		{ (void **)&state->streams, rows * HyResidual(g) * sizeof(uint16_t) },
		{ (void **)&state->hc_post, rows * g->streams * sizeof(float) },
		{ (void **)&state->hc_partial, LmHcMixPartialBytes(rows, 2u * g->streams) },
		{ (void **)&state->normed, width },
		{ (void **)&state->partial, width },
		{ (void **)&state->q_resid, rows * g->q_lora * sizeof(uint16_t) },
		{ (void **)&state->q, rows * rank_heads * HyQkDim(g) * sizeof(uint16_t) },
		{ (void **)&state->query, (uint64_t)state->indexing_units_max * unit_bytes },
		{ (void **)&state->kv, rows * HySlot(g) * sizeof(uint16_t) },
		{ (void **)&state->gathered, (uint64_t)st->tp_degree * state->indexing_units_max * unit_bytes },
		{ (void **)&state->send, comm_bytes },
		{ (void **)&state->received, comm_bytes },
		{ (void **)&state->latent, rows * rank_heads * g->latent * sizeof(uint16_t) },
		{ (void **)&state->value, rows * rank_heads * g->value_dim * sizeof(uint16_t) },
		{ (void **)&state->gate, rows * rank_heads * g->value_dim * sizeof(uint16_t) },
		{ (void **)&state->index_q, rows * HyIndexWidth(g) * sizeof(uint16_t) },
		{ (void **)&state->index_k, rows * g->index_dim * sizeof(uint16_t) },
		{ (void **)&state->index_weights, rows * g->index_heads * sizeof(float) },
		{ (void **)&state->index_scores, rows * state->local_capacity * sizeof(float) },
		{ (void **)&state->index_bitmaps, chunk * 2u * state->bitmap_words * sizeof(uint32_t) },
		{ (void **)&state->selected, select_rows * g->index_topk * sizeof(uint32_t) },
		{ (void **)&state->split_positions, select_rows * g->index_topk * sizeof(uint32_t) },
		{ (void **)&state->split_offsets, rows * (st->tp_degree + 1u) * sizeof(uint32_t) },
		{ (void **)&state->gather_seq, sizeof(uint32_t) },
		{ (void **)&state->gather_offset, (uint64_t)st->slots * sizeof(uint32_t) },
		{ (void **)&state->gather_context, (uint64_t)st->slots * sizeof(uint32_t) },
		{ (void **)&state->gate_up, rows * 2u * state->ffn_rows * sizeof(uint16_t) },
		{ (void **)&state->intermediate, rows * state->ffn_rows * sizeof(uint16_t) },
		{ (void **)&state->router_logits, rows * g->experts * sizeof(float) },
		{ (void **)&state->route_expert, routes * sizeof(uint32_t) },
		{ (void **)&state->route_global, routes * sizeof(uint32_t) },
		{ (void **)&state->route_weight, routes * sizeof(float) },
		{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) },
		{ (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&state->route_source_token, routes * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&state->packed_weight, routes * sizeof(float) },
		{ (void **)&state->expert_gate, routes * g->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_up, routes * g->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_act, routes * g->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_out, routes * g->hidden * sizeof(uint16_t) },
		{ (void **)&state->shared_gate_up, rows * 2u * state->shared_rows * sizeof(uint16_t) },
		{ (void **)&state->shared_act, rows * state->shared_rows * sizeof(uint16_t) },
		{ (void **)&state->shared_out, width },
		{ (void **)&st->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus HyShapeFn(void *model)
{
	HyState *state = (HyState *)model;
	const CudaStageState *st = HyBaseC(state);
	const HyConfig *g = HyCfg(state);
	const uint64_t unit_bytes = (uint64_t)g->hidden * sizeof(uint16_t);
	const uint64_t record_unit = unit_bytes / sizeof(float);
	state->local_capacity = ((state->context_capacity + st->tp_degree - 1u) / st->tp_degree + 63u) / 64u * 64u;
	state->context_capacity = (state->context_capacity + 63u) / 64u * 64u;
	state->local_capacity = state->local_capacity > g->index_topk ? state->local_capacity : g->index_topk;
	state->context_capacity = state->context_capacity > g->index_topk ? state->context_capacity : g->index_topk;
	state->bitmap_words = LmIndexSelectBitmapWords(state->context_capacity);
	const uint64_t query_max_bytes = (uint64_t)st->max_rows * HyRankHeads(g) * HySlot(g) * sizeof(uint16_t);
	const uint64_t cand_max_bytes = (uint64_t)st->max_rows * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES;
	state->indexing_units_max = (uint32_t)((query_max_bytes + cand_max_bytes + unit_bytes - 1u) / unit_bytes);
	state->partial_stride = ((uint64_t)st->max_rows * HyRankHeads(g) * HyRecord(g) + record_unit - 1u) / record_unit * record_unit;
	return SPARK_STATUS_OK;
}

static inline uint32_t HyAccepts(const SparkStageRunnerConfiguration *configuration) { return configuration->kv_pages_per_sequence != 0u ? 1u : 0u; }
static inline SparkStatus HyPrepare(void *model, const SparkStageRunnerConfiguration *configuration)
{
	HyState *state = (HyState *)model;
	state->context_capacity = configuration->kv_pages_per_sequence * HyCfg(state)->page_slots;
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyConfigCheck(void *model, const SparkStageRunnerConfiguration *configuration)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	const uint32_t expected_first = configuration->tp_rank * g->local_experts;
	const CudaStagePackCheck checks[] =
	{
		{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", g->hidden }, { "layers", g->layers },
		{ "vocab_rows", g->vocab / configuration->tp_degree }, { "experts", g->experts }, { "local_experts", g->local_experts },
		{ "expert_first", expected_first }, { "top_k", g->top_k }
	};
	const CudaStagePackValue widths[] = { { "ffn_rows", &state->ffn_rows }, { "shared_rows", &state->shared_rows } };
	SparkStatus status = CUDA_STAGE_PACK_EXPECT(g->tag, &state->pack.pack, checks);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( CUDA_STAGE_PACK_VALUES(&state->pack.pack, widths) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( state->ffn_rows % 64u != 0u || state->shared_rows % 64u != 0u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	state->expert_first = expected_first;
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	geometry->tree_verify = 1u;
	return CudaStageHeadCheckC(g->tag, &state->pack.pack, HyBaseC(state)->tp_degree, g->vocab, g->hidden, geometry, false, false, true);
}

static inline SparkStatus HyGlobalTensors(void *model, CudaStageTensors *tensors)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	CudaStageTensorsAdd(tensors, "head_hc_fn", "f32", (uint64_t)g->streams * HyResidual(g) * sizeof(float), (const void **)&state->head_hc_fn, 0u);
	CudaStageTensorsAdd(tensors, "head_hc_base", "f32", (uint64_t)g->streams * sizeof(float), (const void **)&state->head_hc_base, 0u);
	CudaStageTensorsAdd(tensors, "head_hc_scale", "f32", (uint64_t)sizeof(float), (const void **)&state->head_hc_scale, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyAddScaled(HyState *state, CudaStageTensors *tensors, uint32_t index, const char *name, HyScaled *field, uint64_t rows, uint32_t columns)
{
	const HyConfig *g = HyCfg(state);
	char full_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	snprintf(full_name, sizeof(full_name), "layers.%u.%s", index, name);
	if ( SparkNamedPackEntryLoad(&state->pack.pack, full_name, &entry) == SPARK_STATUS_OK )
	{
		if ( strcmp(entry.kind, "bf16") == 0 )
		{
			field->codec = HY_CODEC_BF16;
			field->scale = 0;
			CudaStageTensorsAdd(tensors, name, "bf16", rows * columns * sizeof(uint16_t), &field->weight, 0u);
			return SPARK_STATUS_OK;
		}
		if ( strcmp(entry.kind, "fp8_e4m3") == 0 )
		{
			field->codec = HY_CODEC_FP8_BLOCK128;
			return CudaStageTensorsAddFp8BlockChecked(tensors, g->tag, index, name, rows, columns, HY_FP8_BLOCK, &field->weight, &field->scale);
		}
	}
	if ( columns % HY_SCALE_GROUP != 0u )
	{
		fprintf(stderr, "%s: layer %u %s has %u columns, not whole %u-column scale groups\n", g->tag, index, name, columns, HY_SCALE_GROUP);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	field->codec = HY_CODEC_MXFP8;
	CudaStageTensorsAdd(tensors, name, "fp8", rows * columns, &field->weight, 0u);
	CudaStageTensorsAddScaled(tensors, name, "_scale", "u8", rows * (columns / HY_SCALE_GROUP), &field->scale, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	HyLayer *layer = &state->layers[index];
	const uint32_t rh = HyRankHeads(g), qk = HyQkDim(g), sl = HySlot(g), res = HyResidual(g);
	SparkStatus status = SPARK_STATUS_OK;
	CudaStageTensorsAdd(t, "attn_hc_fn", "f32", (uint64_t)2u * g->streams * res * sizeof(float), (const void **)&layer->attn_hc_fn, 0u);
	CudaStageTensorsAdd(t, "attn_hc_base", "f32", (uint64_t)2u * g->streams * sizeof(float), (const void **)&layer->attn_hc_base, 0u);
	CudaStageTensorsAdd(t, "attn_hc_scale", "f32", 2u * sizeof(float), (const void **)&layer->attn_hc_scale, 0u);
	CudaStageTensorsAdd(t, "mlp_hc_fn", "f32", (uint64_t)2u * g->streams * res * sizeof(float), (const void **)&layer->mlp_hc_fn, 0u);
	CudaStageTensorsAdd(t, "mlp_hc_base", "f32", (uint64_t)2u * g->streams * sizeof(float), (const void **)&layer->mlp_hc_base, 0u);
	CudaStageTensorsAdd(t, "mlp_hc_scale", "f32", 2u * sizeof(float), (const void **)&layer->mlp_hc_scale, 0u);
	CudaStageTensorsAdd(t, "input_norm", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->post_norm, 0u);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "q_a", &layer->q_a, g->q_lora, g->hidden);
	CudaStageTensorsAdd(t, "q_norm", "bf16", (uint64_t)g->q_lora * sizeof(uint16_t), (const void **)&layer->q_norm, 0u);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "q_b", &layer->q_b, (uint64_t)rh * qk, g->q_lora);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "kv_a", &layer->kv_a, sl, g->hidden);
	CudaStageTensorsAdd(t, "kv_norm", "bf16", (uint64_t)g->latent * sizeof(uint16_t), (const void **)&layer->kv_norm, 0u);
	CudaStageTensorsAdd(t, "uk", "bf16", (uint64_t)rh * g->latent * g->nope * sizeof(uint16_t), (const void **)&layer->uk, 0u);
	CudaStageTensorsAdd(t, "uv", "bf16", (uint64_t)rh * g->value_dim * g->latent * sizeof(uint16_t), (const void **)&layer->uv, 0u);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "gate", &layer->gate, (uint64_t)rh * g->value_dim, g->hidden);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "out", &layer->out, g->hidden, rh * g->value_dim);
	CudaStageTensorsAdd(t, "sinks", "f32", (uint64_t)g->heads * sizeof(float), (const void **)&layer->sinks, 0u);
	if ( HyIndexerLayer(index) )
	{
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "index_q", &layer->index_q, HyIndexWidth(g), g->q_lora);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "index_k", &layer->index_k, g->index_dim, g->hidden);
		CudaStageTensorsAdd(t, "index_k_norm", "f32", (uint64_t)g->index_dim * sizeof(float), (const void **)&layer->index_k_norm, 0u);
		CudaStageTensorsAdd(t, "index_k_bias", "f32", (uint64_t)g->index_dim * sizeof(float), (const void **)&layer->index_k_bias, 0u);
		CudaStageTensorsAdd(t, "index_weights", "bf16", (uint64_t)g->index_heads * g->hidden * sizeof(uint16_t), (const void **)&layer->index_weights, 0u);
	}
	if ( index < g->dense_layers )
	{
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "ffn_gate_up", &layer->ffn_gate_up, 2u * (uint64_t)state->ffn_rows, g->hidden);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "ffn_down", &layer->ffn_down, g->hidden, state->ffn_rows);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)g->experts * g->hidden * sizeof(uint16_t), (const void **)&layer->router, 0u);
		CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)g->experts * sizeof(float), (const void **)&layer->router_bias, 0u);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "moe_w1", &layer->moe_w1, (uint64_t)g->local_experts * g->moe_inter, g->hidden);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "moe_w3", &layer->moe_w3, (uint64_t)g->local_experts * g->moe_inter, g->hidden);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "moe_w2", &layer->moe_w2, (uint64_t)g->local_experts * g->hidden, g->moe_inter);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "shared_gate_up", &layer->shared_gate_up, 2u * (uint64_t)state->shared_rows, g->hidden);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "shared_down", &layer->shared_down, g->hidden, state->shared_rows);
	}
	return status;
}

static inline SparkStatus HyArrange(void *model)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	uint32_t indexers = 0u;
	for ( uint32_t index = 0u; index < g->layers; ++index )
		state->layers[index].index_slot = HyIndexerLayer(index) ? indexers++ : indexers == 0u ? 0u : indexers - 1u;
	if ( indexers != g->index_layers || !HyIndexerLayer(0u) )
	{
		fprintf(stderr, "%s: %u indexer layers, the model has %u and the first layer must run one\n", g->tag, indexers, g->index_layers);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t HyReportFields(const void *model, CudaStageReportField *fields)
{
	const HyState *state = (const HyState *)model;
	const CudaStageState *st = HyBaseC(state);
	const CudaStageReportField report[] =
	{
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows }, { "ffn_rows", state->ffn_rows },
		{ "shared_rows", state->shared_rows }, { "expert_first", state->expert_first }, { "context", state->context_capacity }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void HyLaneSharedCopy(void *to_void, const void *from_void)
{
	HyBase((HyState *)to_void)->kv_error = HyBaseC((const HyState *)from_void)->kv_error;
}

static inline void HyInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const HyConfig *cfg)
{
	const uint32_t kv_s = HyKvSlotBytes(cfg), idx_s = HyIndexSlotBytes(cfg);
	kv[0] = (CudaStageKvViewDesc){ 0u, cfg->layers, 0u, cfg->page_slots, kv_s * cfg->page_slots, kv_s, 0u, offsetof(HyState, kv_views), 0 };
	kv[1] = (CudaStageKvViewDesc){ 1u, cfg->index_layers, 0u, cfg->page_slots, idx_s * cfg->page_slots, idx_s, 0u, offsetof(HyState, index_views), 0 };
	*spec = (SparkGpuStageSpec){
		cfg->tag, cfg->report_tag, cfg, cfg->tp_degree, cfg->hidden, cfg->vocab, cfg->layers, cfg->epsilon,
		HY_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(HyState), SPARK_STATUS_UNSUPPORTED, kv, 2u,
		HyAccepts, HyPrepare, HyConfigCheck, HyShapeFn, HyPlan, HyHead, HyGlobalTensors, HyLayerTensors, 0, 0,
		HyArrange, 0, 0, 0, HyReportFields, 0, 0, HyLaneSharedCopy, 0, 0
	};
}
