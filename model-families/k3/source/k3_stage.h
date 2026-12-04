#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_k3_resident_decode_stage_cuda.h"
#include "sparkpipe/spark_k3_tp_sequences.h"
#include "sparkpipe/spark_k3_resident_decode_stage_module.h"
#include "sparkpipe/spark_k3_stage_model.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_weightd_lease.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_error_site.h"
#include "model-families/k3/source/layer.h"
#include "model-families/k3/source/slice.h"
#include "k3_streamed_prefill.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "inference/runner/stage_model_gpu.h"

#if !defined(SPARK_K3_SERVING_INDEXER) || (SPARK_K3_SERVING_INDEXER != 0 && SPARK_K3_SERVING_INDEXER != 1)
#error "SPARK_K3_SERVING_INDEXER must name the packs this build serves: 0 for Kimi K3, 1 for Kimi K3.1 Pro (the MLA indexer)"
#endif

#define K3_RUNNER_STAGE_ALL SPARK_STAGE_RUNNER_ROUND_ALL
#define K3_RUNNER_STAGE_BEGIN SPARK_STAGE_RUNNER_ROUND_BEGIN
#define K3_RUNNER_STAGE_FINISH SPARK_STAGE_RUNNER_ROUND_FINISH
#define K3_RUNNER_PAIR_MIN_ROWS 256u
#define K3_RUNNER_TP_CONTEXT_POOL_DEPTH (2u * K3_LAYERS)
#define K3_RUNNER_GATE_UP_WIDTH (K3_TOP_K * (K3_EXPERT_INTERMEDIATE * 2u))
#define K3_RUNNER_GATHER_SOURCES_MAX 16u
#define K3_RUNNER_PP_STAGE_COUNT 4u
#define K3_RUNNER_PP_STAGE_BASE_LAYERS (K3_LAYERS / K3_RUNNER_PP_STAGE_COUNT)
#define K3_RUNNER_PP_STAGE_REMAINDER (K3_LAYERS % K3_RUNNER_PP_STAGE_COUNT)
#define K3_RUNNER_PP_STAGE_LAYERS(i) (K3_RUNNER_PP_STAGE_BASE_LAYERS + ((i) < K3_RUNNER_PP_STAGE_REMAINDER ? 1u : 0u))
#define K3_RUNNER_PP_STAGE_FIRST(i) ((i) * K3_RUNNER_PP_STAGE_BASE_LAYERS + ((i) < K3_RUNNER_PP_STAGE_REMAINDER ? (i) : K3_RUNNER_PP_STAGE_REMAINDER))

K3_STATIC_ASSERT(K3_RUNNER_TP_CONTEXT_POOL_DEPTH >= 2u * K3_LAYERS &&
	K3_RUNNER_PP_STAGE_FIRST(K3_RUNNER_PP_STAGE_COUNT - 1u) + K3_RUNNER_PP_STAGE_LAYERS(K3_RUNNER_PP_STAGE_COUNT - 1u) == K3_LAYERS &&
	SPARK_K3_RESIDUAL_BANK_BYTES_PER_ROW == K3_ATTNRES_BANK_BYTES && K3_LAYERS == SPARK_K3_MODULE_TOTAL_LAYERS,
	"k3 stage runner invariants");

typedef struct SparkK3ModelState SparkK3ModelState;
typedef struct SparkK3RunnerLane { SparkK3ModelState *state; uint32_t index; } SparkK3RunnerLane;

typedef struct SparkK3RunnerTpContext
{
	struct SparkK3RunnerTpContext *pool_next;
	SparkK3ModelState *owner;
	K3LayerBuffers *buffers;
	uint16_t *fused;
	SparkGpuStream stream;
	uint32_t rows, boundary, phase, gate_up_elements;
} SparkK3RunnerTpContext;

struct SparkK3ModelState
{
	SparkK3ModuleState module;
	SparkK3Dispatch dispatch;
	const SparkStageRunnerServices *services;
	uint32_t has_collective, deferred, tp_degree, tp_rank, owns_embedding, owns_final_head, position_capacity;
	uint64_t kv_page_bytes, layer_w1_offset[K3_LAYERS], layer_w2_offset[K3_LAYERS];
	uint16_t *fused_device, *row_share_device;
	uint32_t fused_rows;
	SparkK3RunnerTpContext *tp_context_free_head, tp_context_pool[K3_RUNNER_TP_CONTEXT_POOL_DEPTH];
	uint32_t tp_context_overflow;
	SparkK3RunnerTpContext *pending_tp;
	SparkGpuStream load_stream, pair_stream[2], execution_stream;
	SparkGpuEvent pair_fence, load_fork, load_join;
	uint32_t rows, head_last_rows;
	uint32_t *route_expert, *route_packed_row, *route_source_token;
	float *route_weight;
	uint32_t *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2, *dense_row_offset, *dense_tile_prefix;
	float *kda_snapshots;
	SparkK3RunnerLane lanes[2];
	void (*layer_collective_override)(void *context, SparkDeviceQueue *stream, uint32_t layer, uint32_t phase);
	void *layer_collective_context;
	SparkStageRunnerStreamedPrefillConfig streamed_config;
	K3Streamed *streamed;
	SparkWeightdLazyPack *lazy_pack;
	char *rank_pack_path;
};

static void K3ModelFail(SparkK3ModelState *state) { state->services->fail(state->services->context, SPARK_STATUS_INTERNAL_ERROR); }

static SparkGpuError K3RunnerCopy(void *destination, const void *source, uint64_t bytes, SparkGpuStream stream)
{
	SparkGpuError err = SparkGpuMemcpyAsync(destination, source, (size_t)bytes, SPARK_GPU_COPY_DEFAULT, stream);
	if ( err != SPARK_GPU_SUCCESS )
		return err;
	return SparkGpuStreamSynchronize(stream);
}

static uint64_t K3ModelRecurrentBytes(const SparkK3ModelState *state)
{
	SparkK3KdaRankLayout layout;
	if ( state->dispatch.kda_count == 0u || SparkK3KdaRankLayoutFor(state->dispatch.tp_degree, &layout) == 0u ) return 0u;
	return (uint64_t)state->dispatch.kda_count * (layout.state_slot_bytes + 2u * layout.qk_window_slot_bytes + layout.v_window_slot_bytes);
}

static SparkK3RunnerTpContext *K3RunnerTpAcquire(SparkK3ModelState *st, K3LayerBuffers *b, uint16_t *fused, SparkGpuStream stream,
	uint32_t rows, uint32_t boundary, uint32_t phase, uint32_t gate_up_elems)
{
	SparkK3RunnerTpContext *ctx = st->tp_context_free_head;
	if ( ctx == 0 ) { st->tp_context_overflow = 1u; return 0; }
	st->tp_context_free_head = ctx->pool_next;
	ctx->owner = st; ctx->buffers = b; ctx->fused = fused; ctx->stream = stream;
	ctx->rows = rows; ctx->boundary = boundary; ctx->phase = phase; ctx->gate_up_elements = gate_up_elems;
	return ctx;
}

static void K3RunnerTpContextRelease(SparkK3RunnerTpContext *ctx)
{
	ctx->pool_next = ctx->owner->tp_context_free_head;
	ctx->owner->tp_context_free_head = ctx;
}

static void K3RunnerTpStepReset(SparkK3ModelState *st)
{
	if ( st->pending_tp != 0 ) { K3RunnerTpContextRelease(st->pending_tp); st->pending_tp = 0; }
	st->tp_context_overflow = 0u;
}

static void K3RunnerTpApply(SparkK3RunnerTpContext *tp)
{
	K3LayerBuffers *b = tp->buffers;
	uint16_t *fused = tp->fused;
	if ( tp->phase == 2u )
	{
		if ( SparkGpuMemcpyAsync(b->gate_up_bf16, fused, (uint64_t)tp->gate_up_elements * sizeof(*b->gate_up_bf16),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, tp->stream) != SPARK_GPU_SUCCESS )
			tp->owner->services->fail(tp->owner->services->context, SPARK_STATUS_IO_ERROR);
	}
	else if ( tp->phase == 0u && tp->boundary != 0u )
	{
		if ( fused != b->attnres_partial_bf16 && K3PartialSet(b, fused, tp->rows, tp->stream) != LM_LAUNCH_OK )
			K3ModelFail(tp->owner);
	}
	else if ( b->defer_partial_add != 0u && LmIsAligned16(b->attnres_partial_bf16) && LmIsAligned16(fused) )
		b->pending_partial_add = fused;
	else if ( K3PartialAdd(b, fused, tp->rows, tp->stream) != LM_LAUNCH_OK )
		K3ModelFail(tp->owner);
	K3RunnerTpContextRelease(tp);
}

static void K3RunnerRound(SparkK3ModelState *state, SparkGpuStream stream, uint32_t rows,
	const void *local, void *full, uint32_t row_elements, uint32_t operation, uint32_t stage)
{
	if ( state->has_collective == 0 ) { K3ModelFail(state); return; }
	(void)state->services->round(state->services->context, (void *)stream, operation, stage, rows, row_elements, local, full);
}

static void K3RunnerShardExchange(SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t rows, uint32_t phase)
{
	const uint32_t degree = b->kv_shard.degree, base = phase & ~(K3_COLLECTIVE_FINISH | K3_COLLECTIVE_BEGIN);
	const uint32_t fin = (phase & K3_COLLECTIVE_FINISH) != 0u ? K3_RUNNER_STAGE_FINISH : K3_RUNNER_STAGE_BEGIN;
	if ( degree < 2u ) { K3ModelFail(state); return; }
	if ( base == K3_COLLECTIVE_MLA_MHA_QUERY )
		{ K3RunnerRound(state, stream, rows, b->query_bf16, b->shard_query_gathered_bf16, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) * K3_MHA_QK, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, fin); return; }
	if ( base == K3_COLLECTIVE_MLA_INDEX )
	{
		const uint32_t count = K3LayerIndexChunkCount(b, rows), share = K3LayerIndexShare(b, count);
		const uint32_t stage = (phase & K3_COLLECTIVE_FINISH) != 0u ? K3_RUNNER_STAGE_FINISH : (phase & K3_COLLECTIVE_BEGIN) != 0u ? K3_RUNNER_STAGE_BEGIN : K3_RUNNER_STAGE_ALL;
		if ( b->index_active == 0u || count == 0u || b->index_keep == 0u || b->index_send == 0 || b->index_received == 0 ) { K3ModelFail(state); return; }
		const uint32_t width = b->index_keep * (uint32_t)(sizeof(K3IndexCandidate) / sizeof(uint16_t)), split = width > K3_HIDDEN ? 2u : 1u;
		K3_STATIC_ASSERT(K3_INDEX_TOPK * (sizeof(K3IndexCandidate) / sizeof(uint16_t)) / 2u <= K3_HIDDEN, "half an index candidate row fits one collective row");
		K3RunnerRound(state, stream, (share != 0u ? share : count) * split, b->index_send, b->index_received, width / split,
			share != 0u ? SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL : SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, stage);
		return;
	}
	if ( base == K3_COLLECTIVE_MLA_SELECTED )
	{
		const uint32_t count = K3LayerIndexChunkCount(b, rows), share = K3LayerIndexShare(b, count);
		K3_STATIC_ASSERT(K3_INDEX_TOPK * (sizeof(uint32_t) / sizeof(uint16_t)) <= K3_HIDDEN, "a selected index row fits one collective row");
		if ( b->index_active == 0u || count == 0u || b->index_selected == 0 || b->index_selected_own == 0 ) { K3ModelFail(state); return; }
		if ( share != 0u )
			K3RunnerRound(state, stream, share, b->index_selected_own, b->index_selected + (uint64_t)K3LayerIndexChunkFirst(b) * K3_INDEX_TOPK,
				K3_INDEX_TOPK * (uint32_t)(sizeof(uint32_t) / sizeof(uint16_t)), SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL);
		return;
	}
	if ( base == K3_COLLECTIVE_MLA_MHA_PARTIALS )
		{ K3RunnerRound(state, stream, (uint32_t)(K3LayerMhaPartialStride(b, rows) / K3_MHA_PARTIAL_UNIT_FLOATS), b->shard_partials_f32, b->shard_partials_received_f32, 0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, K3_RUNNER_STAGE_ALL); return; }
	if ( base == K3_COLLECTIVE_MLA_KEYS )
	{
		const uint64_t stride = K3LayerMlaWindowStride(b, b->shard_gather_window);
		if ( b->shard_gather == 0u || stride == 0u || stride % ((uint64_t)K3_HIDDEN * sizeof(uint16_t)) != 0u ||
			b->shard_gather_window >= (b->shard_gather_windows > 1u ? b->shard_gather_windows : 1u) ) { K3ModelFail(state); return; }
		K3RunnerRound(state, stream, (uint32_t)(stride / ((uint64_t)K3_HIDDEN * sizeof(uint16_t))),
			K3LayerMlaWindowSend(b, b->shard_gather_window), (void *)K3LayerMlaWindowLanding(b, b->shard_gather_window), 0u,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, fin);
		return;
	}
	const uint32_t partials = base == K3_COLLECTIVE_MLA_PARTIALS ? 1u : 0u;
	K3RunnerRound(state, stream, partials != 0u ? SparkK3KvShardPartialSequences(rows, degree) : SparkK3KvShardQuerySequences(rows, degree),
		partials != 0u ? (const void *)b->shard_partials_f32 : (const void *)b->query_bf16,
		partials != 0u ? (void *)b->shard_partials_received_f32 : (void *)b->shard_query_gathered_bf16, 0u,
		partials != 0u ? SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL : SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		partials != 0u ? K3_RUNNER_STAGE_ALL : fin);
}

static void K3RunnerGatherLatent(SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t rows, uint32_t with_logits, uint32_t stage)
{
	const uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN), ranks = K3_ROUTED_EXPERT_HIDDEN / slice;
	const uint32_t experts = with_logits != 0u ? K3_EXPERTS / ranks : 0u;
	uint16_t *gathered = rows == 1u && with_logits == 0u ? b->latent_full_bf16 : state->fused_device;
	if ( with_logits != 0u && experts * ranks != K3_EXPERTS ) { K3ModelFail(state); return; }
	K3RunnerRound(state, stream, rows, b->latent_bf16, gathered, slice + 2u * experts, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, stage);
	if ( stage == K3_RUNNER_STAGE_BEGIN ) return;
	if ( with_logits != 0u )
	{
		const uint32_t cols = ((slice & 7u) == 0u && (experts & 3u) == 0u && LmIsAligned16(gathered) && LmIsAligned16(b->latent_full_bf16) && LmIsAligned16(b->router_logits))
			? (K3_ROUTED_EXPERT_HIDDEN >> 3u) + (K3_EXPERTS >> 2u) : (K3_ROUTED_EXPERT_HIDDEN + K3_EXPERTS);
		if ( K3Skl2_k3_runner_latent_logits_256((cols + 255u) / 256u, rows, 1u, 0u, 1u, stream,
			gathered, b->latent_full_bf16, b->router_logits, rows, slice, experts, ranks) != SPARK_GPU_SUCCESS )
			K3ModelFail(state);
	}
	else if ( rows > 1u && NormSkl2_lm_rank_major_rows_pdl_bf16x8(LmVecBlocksC(K3_ROUTED_EXPERT_HIDDEN, 256u), rows, 1u, 0u, 1u, stream, gathered, b->latent_full_bf16, rows, slice, ranks, 0u) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
}

static void K3RunnerRowShardTap(SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream,
	uint32_t rows, uint32_t layer, uint32_t row_offset, uint32_t share, uint32_t first, uint32_t count)
{
	const K3SliceState *slice = state->dispatch.slice_state;
	if ( slice == 0 || slice->tap_active == 0u || layer >= K3_LAYERS || slice->tap_output[layer] < 0 ) return;
	if ( count != 0u && NormSkl2_lm_copy_rows_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, count, 1u, 0u, 1u, stream,
			b->attnres_partial_bf16 + (uint64_t)first * K3_HIDDEN, state->row_share_device, count, K3_HIDDEN) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
	K3RunnerRound(state, stream, share, state->row_share_device, state->fused_device, 0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL);
	if ( slice->tap_slab != 0 && NormSkl2_lm_copy_rows_strided_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, rows, 1u, 0u, 1u, stream,
			state->fused_device, slice->tap_slab + (uint64_t)row_offset * slice->tap_row_stride + (uint64_t)slice->tap_output[layer] * K3_HIDDEN, rows, K3_HIDDEN, slice->tap_row_stride) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) K3ModelFail(state);
}

static void K3RunnerRowShard(SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream,
	uint32_t rows, uint32_t layer, uint32_t base, uint32_t row_offset, const uint16_t *local)
{
	const uint32_t degree = state->tp_degree, share = (rows + degree - 1u) / degree;
	const uint32_t first = state->tp_rank * share < rows ? state->tp_rank * share : rows;
	const uint32_t count = rows - first < share ? rows - first : share;
	uint16_t *landing = share * degree == rows ? b->hidden_bf16 : state->fused_device;
	if ( state->row_share_device == 0 || base > 1u || share * degree > state->fused_rows ) { K3ModelFail(state); return; }
	K3RunnerRound(state, stream, share * degree, local, state->row_share_device, 0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_REDUCE_SCATTER_SUM_BF16, K3_RUNNER_STAGE_ALL);
	if ( count != 0u )
	{
		const void *score_weight = base == 0u ? b->attnres_mlp_weight : b->attnres_next_weight;
		uint32_t sources = (layer / K3_ATTNRES_BLOCK_SIZE) + 2u;
		const uint32_t set_partial = base == 0u && (layer % K3_ATTNRES_BLOCK_SIZE) == 0u ? 1u : 0u;
		if ( sources > K3_ATTNRES_MAX_SOURCES ) sources = K3_ATTNRES_MAX_SOURCES;
#if defined(LM_GPU_LAUNCH_ACTIVE)
		if ( score_weight != 0 && LmIsAligned16(b->attnres_bank_bf16) && LmIsAligned16(b->attnres_partial_bf16) &&
			LmIsAligned16(state->row_share_device) && LmIsAligned16(score_weight) )
		{
			if ( K3Skl2_k3_partial_add_attnres_slice_256(count, 1u, 1u, 0u, 1u, stream, b->attnres_bank_bf16, b->attnres_partial_bf16,
				state->row_share_device, score_weight, sources, rows, first, count, set_partial, (uint32_t)K3_HIDDEN, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
				K3ModelFail(state);
		}
		else
#endif
		if ( K3PartialRows(b, state->row_share_device, first, count, set_partial, stream) != LM_LAUNCH_OK ||
			K3AttnResRows(b, score_weight, sources, rows, first, count, state->row_share_device, stream) != LM_LAUNCH_OK )
			K3ModelFail(state);
	}
	K3RunnerRound(state, stream, share, state->row_share_device, landing, 0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL);
	if ( landing != b->hidden_bf16 && SparkGpuMemcpyAsync(b->hidden_bf16, landing, (size_t)rows * K3_HIDDEN * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
	if ( base == 1u ) K3RunnerRowShardTap(state, b, stream, rows, layer, row_offset, share, first, count);
}

static void K3RunnerLayerCollective(void *context, SparkDeviceQueue *stream_void, uint32_t layer, uint32_t phase)
{
	const SparkK3RunnerLane *lane = (const SparkK3RunnerLane *)context;
	SparkK3ModelState *state = lane->state;
	K3LayerBuffers *b = lane->index != 0u ? state->dispatch.pair_buffers : state->dispatch.buffers;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const uint32_t rows = state->dispatch.pair_active != 0u ? state->dispatch.pair_rows[lane->index] : state->rows;
	const uint32_t boundary = (layer % K3_ATTNRES_BLOCK_SIZE) == 0u;
	const uint32_t stage = (phase & K3_COLLECTIVE_FINISH) != 0u ? K3_RUNNER_STAGE_FINISH : (phase & K3_COLLECTIVE_BEGIN) != 0u ? K3_RUNNER_STAGE_BEGIN : K3_RUNNER_STAGE_ALL;
	const uint32_t base = phase & ~(K3_COLLECTIVE_FINISH | K3_COLLECTIVE_BEGIN | K3_COLLECTIVE_ROWS);
	uint16_t *phase0_source = (K3_LAYER_KIND(layer) == LM_LAYER_RECURRENT) ? b->hidden_bf16 : b->attention_out_bf16;
	if ( b->tp_sharded == 0u ) return;
	if ( base == K3_COLLECTIVE_MLA_QUERY || base == K3_COLLECTIVE_MLA_PARTIALS || base == K3_COLLECTIVE_MLA_KEYS ||
		base == K3_COLLECTIVE_MLA_MHA_QUERY || base == K3_COLLECTIVE_MLA_MHA_PARTIALS || base == K3_COLLECTIVE_MLA_INDEX || base == K3_COLLECTIVE_MLA_SELECTED )
		{ K3RunnerShardExchange(state, b, stream, rows, phase); return; }
	if ( base == K3_COLLECTIVE_MLA_DOWN )
	{
		const uint32_t deg = b->kv_shard.degree, qs = K3_Q_LORA_RANK / deg, ks = K3_MLA_KV_A_DIM / deg, stride = qs + ks;
		const uint32_t vec = ((qs & 7u) == 0u) && ((ks & 3u) == 0u) && ((stride & 3u) == 0u) && LmIsAligned16(b->latent_bf16) &&
			((((uintptr_t)state->fused_device) & 7u) == 0u) && ((((uintptr_t)b->kv_slot_bf16) & 7u) == 0u) ? 1u : 0u;
		const uint32_t cols = vec != 0u ? (K3_Q_LORA_RANK >> 3u) + (K3_MLA_KV_A_DIM >> 2u) : (K3_Q_LORA_RANK + K3_MLA_KV_A_DIM);
		K3RunnerRound(state, stream, rows, b->latent_bf16, state->fused_device, stride, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL);
		if ( K3Skl2_k3_runner_mla_down_rows_256((cols + 255u) / 256u, rows, 1u, 0u, 1u, stream,
			state->fused_device, b->latent_bf16, b->kv_slot_bf16, rows, qs, ks, (uint32_t)K3_Q_LORA_RANK, (uint32_t)K3_MLA_KV_A_DIM) != SPARK_GPU_SUCCESS )
			K3ModelFail(state);
		return;
	}
	if ( K3_EXPERT_CELLS(b) && base == 2u )
		{ K3RunnerGatherLatent(state, b, stream, rows, 1u, stage == K3_RUNNER_STAGE_FINISH ? K3_RUNNER_STAGE_FINISH : K3_RUNNER_STAGE_BEGIN); return; }
	if ( K3_EXPERT_CELLS(b) && base == 3u && state->dispatch.pair_active != 0u &&
		K3_ROUTED_EXPERT_HIDDEN % state->tp_degree == 0u && (uint64_t)rows * K3_ROUTED_EXPERT_HIDDEN % (4u * state->tp_degree) == 0u )
	{
		if ( stage != K3_RUNNER_STAGE_FINISH )
		{
			const uint32_t share = K3_ROUTED_EXPERT_HIDDEN / state->tp_degree;
			if ( state->row_share_device == 0 || (uint64_t)rows * share > (uint64_t)((state->dispatch.max_rows + state->tp_degree - 1u) / state->tp_degree) * K3_HIDDEN )
				{ K3ModelFail(state); return; }
			K3RunnerRound(state, stream, rows, b->latent_bf16, state->row_share_device, K3_ROUTED_EXPERT_HIDDEN, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_REDUCE_SCATTER_SUM_BF16, K3_RUNNER_STAGE_ALL);
			K3RunnerRound(state, stream, rows, state->row_share_device, b->latent_full_bf16, share, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL);
		}
		return;
	}
	if ( K3_EXPERT_CELLS(b) && base == 3u )
		{ K3RunnerRound(state, stream, rows, b->latent_bf16, b->latent_full_bf16, K3_ROUTED_EXPERT_HIDDEN, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, stage == K3_RUNNER_STAGE_FINISH ? K3_RUNNER_STAGE_FINISH : K3_RUNNER_STAGE_BEGIN); return; }
	if ( phase == 3u ) { K3RunnerGatherLatent(state, b, stream, rows, 0u, K3_RUNNER_STAGE_ALL); return; }
	if ( state->has_collective == 0 ) { K3ModelFail(state); return; }
	if ( phase == 2u )
	{
		const uint32_t ge = rows * K3_TOP_K * (K3_EXPERT_INTERMEDIATE * 2u);
		if ( K3Skl2_k3_runner_fused_pack_256(K3VecGrid2(ge, b->gate_up_bf16, state->fused_device), 1u, 1u, 0u, 1u, stream,
			0, 0, b->gate_up_bf16, b->gate_up_bf16, state->fused_device, rows, phase, 1u, ge, (uint32_t)K3_HIDDEN) != SPARK_GPU_SUCCESS )
			K3ModelFail(state);
		SparkK3RunnerTpContext *ctx = K3RunnerTpAcquire(state, b, state->fused_device, stream, rows, 0u, phase, ge);
		if ( ctx == 0 ) K3ModelFail(state);
		(void)state->services->round(state->services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
			K3_RUNNER_STAGE_ALL, SparkK3TpSequences(ge), 0u, state->fused_device, state->fused_device);
		if ( ctx != 0 ) K3RunnerTpApply(ctx);
		return;
	}
	if ( stage == K3_RUNNER_STAGE_FINISH )
	{
		SparkK3RunnerTpContext *pending = state->pending_tp;
		state->pending_tp = 0;
		if ( pending == 0 ) K3ModelFail(state);
		uint16_t *f = pending != 0 ? pending->fused : state->fused_device;
		(void)state->services->round(state->services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, K3_RUNNER_STAGE_FINISH, rows, 0u, f, f);
		if ( pending != 0 ) K3RunnerTpApply(pending);
		return;
	}
	const uint32_t segments = base == 0u || layer == 0u ? 1u : 2u, row_shard = (phase & K3_COLLECTIVE_ROWS) != 0u ? 1u : 0u;
	const uint32_t shared_fused = base != 0u && segments == 2u && K3CanFuseRoutedUpShared(b, rows) != 0u ? 1u : 0u;
	b->fuse_shared_out = 0u;
	const uint32_t pack_seg = shared_fused != 0u ? 1u : segments;
	const uint32_t need_pack = (base != 0u && pack_seg == 2u) || (row_shard != 0u && ((rows + state->tp_degree - 1u) / state->tp_degree) * state->tp_degree != rows) ? 1u : 0u;
	const uint16_t *primary = base == 0u ? phase0_source : b->hidden_bf16, *send_buf = need_pack != 0u ? state->fused_device : primary;
	if ( need_pack != 0u && K3Skl2_k3_runner_fused_pack_256(K3VecGrid3(rows * K3_HIDDEN, primary, state->fused_device, base != 0u && pack_seg == 2u ? b->shared_out_bf16 : 0),
		1u, 1u, 0u, 1u, stream, phase0_source, b->hidden_bf16, b->shared_out_bf16, b->gate_up_bf16, state->fused_device, rows, base, pack_seg, 0u, (uint32_t)K3_HIDDEN) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
	if ( row_shard != 0u ) { K3RunnerRowShard(state, b, stream, rows, layer, base, state->dispatch.pair_active != 0u && lane->index != 0u ? state->dispatch.pair_rows[0] : 0u, send_buf); return; }
	uint16_t *recv_buf = base == 0u && boundary != 0u ? b->attnres_partial_bf16 : state->fused_device;
	SparkK3RunnerTpContext *ctx = K3RunnerTpAcquire(state, b, recv_buf, stream, rows, boundary, base, 0u);
	if ( ctx == 0 )
	{
		K3ModelFail(state);
		(void)state->services->round(state->services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, stage, rows, 0u, send_buf, recv_buf);
		return;
	}
	if ( stage == K3_RUNNER_STAGE_ALL && !(base == 0u && boundary != 0u) && b->pending_partial_add == 0 && LmIsAligned16(b->attnres_partial_bf16) )
		SparkTpMeshArEpilogueArmAdd(stream, (uint64_t)rows * K3_HIDDEN, b->attnres_partial_bf16);
	(void)state->services->round(state->services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, stage, rows, 0u, send_buf, recv_buf);
	const uint32_t ep_fused = SparkTpMeshArEpilogueConsumed();
	if ( stage == K3_RUNNER_STAGE_BEGIN )
	{
		if ( state->pending_tp != 0 ) { K3ModelFail(state); K3RunnerTpContextRelease(state->pending_tp); }
		state->pending_tp = ctx;
		return;
	}
	if ( ep_fused != 0u ) K3RunnerTpContextRelease(ctx);
	else K3RunnerTpApply(ctx);
}

static SparkStatus K3ModelManifestCheck(void *model, const SparkWeightdManifest *manifest)
{
	SparkK3Pack *pack = &((SparkK3ModelState *)model)->module.pack;
	uint32_t group_index = 0u;
	if ( manifest->group_count == 0u || manifest->range_count < manifest->group_count ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	for ( uint32_t layer = pack->config.first_layer; layer < pack->config.first_layer + pack->config.layers; ++layer )
	{
		char name[SPARK_K3_PACK_MAX_NAME_BYTES];
		SparkK3PackEntry w[2];
		snprintf(name, sizeof(name), "model.layers.%u.expert_w1_weight", layer);
		const int h1 = SparkK3PackLoadEntry(pack, name, &w[0]) == SPARK_STATUS_OK;
		snprintf(name, sizeof(name), "model.layers.%u.expert_w2_weight", layer);
		const int h2 = SparkK3PackLoadEntry(pack, name, &w[1]) == SPARK_STATUS_OK;
		if ( h1 != h2 ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( !h1 ) continue;
		if ( w[0].bytes % pack->config.experts != 0u || w[1].bytes % pack->config.experts != 0u ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		for ( uint32_t e = 0u; e < pack->config.experts; ++e )
		{
			const SparkWeightdRangeGroup *g = &manifest->groups[group_index + e];
			if ( g->layer != layer || g->expert != e || g->range_count != 2u ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			for ( uint32_t r = 0u; r < 2u; ++r )
			{
				const uint64_t eb = w[r].bytes / pack->config.experts;
				const SparkWeightdRange *rng = &manifest->ranges[g->first_range + r];
				if ( rng->offset != pack->payload_base + w[r].payload_offset + (uint64_t)e * eb || rng->bytes != eb ||
					rng->kind != r || rng->layer != layer || rng->expert != e )
					SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			}
		}
		group_index += pack->config.experts;
	}
	if ( group_index != manifest->group_count ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static uint32_t K3RunnerAttentionRows(const SparkStageRunnerConfiguration *cfg)
{
	const uint32_t max_rows = cfg->max_input_row_count, deg = cfg->tp_degree > 1u ? cfg->tp_degree : 1u;
	const uint32_t unpaired = 2u * K3_RUNNER_PAIR_MIN_ROWS - 1u, half = ((max_rows + 1u) / 2u + deg - 1u) / deg * deg;
	uint32_t rows = cfg->max_shared_row_count != 0u ? cfg->max_shared_row_count : max_rows;
	if ( half > rows ) rows = half;
	if ( unpaired > rows ) rows = unpaired;
	return rows < max_rows ? rows : max_rows;
}

static SparkStatus K3RunnerCreateDispatch(SparkK3ModelState *state, const SparkStageRunnerConfiguration *cfg)
{
	const uint64_t budget = cfg->state_budget_bytes;
	SparkK3RankStateBytes sp;
	SparkK3ScratchWidths widths;
	const uint32_t att_rows = K3RunnerAttentionRows(cfg);
	memset(&sp, 0, sizeof(sp));
	if ( att_rows < cfg->max_input_row_count && (cfg->tp_degree < 2u || state->has_collective == 0u || state->deferred == 0u || state->layer_collective_override != 0) )
	{
		fprintf(stderr, "sparkpipe_k3: %u-row waves need the paired prefill (tp_degree %u, hardware-wait collective, no collective override); "
			"this lane can run at most %u rows\n", cfg->max_input_row_count, cfg->tp_degree, att_rows);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( budget == 0u )
	{
		fprintf(stderr, "sparkpipe_k3: the rank state budget is required (per-rank KDA state + windows + dispatch scratch; MLA KV lives in the weightd KV pool)\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( SparkK3RankStateBytesFor(state->module.sizing.kda_layer_count, cfg->max_active_sequence_count, cfg->tp_degree, &sp) == 0u || sp.total > budget )
	{
		fprintf(stderr, "sparkpipe_k3: rank state %llu exceeds SPARK_K3_STATE_BUDGET_BYTES %llu or tp_degree %u is invalid (refused before allocation)\n",
			(unsigned long long)sp.total, (unsigned long long)budget, cfg->tp_degree);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( SparkK3DispatchScratchWidths(&state->module.pack, state->module.sizing.first_layer, state->module.sizing.layer_count, cfg->tp_degree, &widths) != SPARK_K3_DISPATCH_OK )
		{ fprintf(stderr, "sparkpipe_k3: the pack does not give the per-rank scratch widths\n"); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); }
	state->position_capacity = cfg->kv_pages_per_sequence * K3_KV_PAGE_SLOTS;
	if ( SparkK3DispatchCreate(&state->dispatch, &state->module.sizing, cfg->max_active_sequence_count, cfg->max_input_row_count, att_rows,
		cfg->kv_pages_per_sequence, state->kv_page_bytes, cfg->tp_degree, cfg->tp_rank, &widths, 0) != SPARK_K3_DISPATCH_OK )
		{ fprintf(stderr, "sparkpipe_k3: dispatch create failed tp_degree=%u\n", cfg->tp_degree); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	if ( SparkK3DispatchEnableVerify(&state->dispatch, SPARK_K3_SERVING_VERIFY_ROWS) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	fprintf(stderr, "sparkpipe_k3: verify replay rows=%u bytes=%llu\n", state->dispatch.replay_rows, (unsigned long long)state->dispatch.replay_bytes);
	const uint64_t planned = state->dispatch.state_bytes.total + state->dispatch.scratch_bytes;
	fprintf(stderr, "sparkpipe_k3: rank state planned=%llu budget=%llu kda_state=%llu kda_windows=%llu scratch=%llu sequences=%u kda_heads_per_rank=%u\n",
		(unsigned long long)planned, (unsigned long long)budget, (unsigned long long)state->dispatch.state_bytes.kda_state,
		(unsigned long long)state->dispatch.state_bytes.kda_windows, (unsigned long long)state->dispatch.scratch_bytes,
		cfg->max_active_sequence_count, state->dispatch.kda_rank_heads);
	if ( planned > budget )
	{
		fprintf(stderr, "sparkpipe_k3: rank state %llu exceeds SPARK_K3_STATE_BUDGET_BYTES %llu (fail-closed)\n", (unsigned long long)planned, (unsigned long long)budget);
		SparkK3DispatchDestroy(&state->dispatch);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static uint32_t K3ModelPublished(void *ctx) { const SparkK3ModelState *st = ((const SparkK3RunnerLane *)ctx)->state; return st->services->published(st->services->context); }

static int32_t K3ModelLazyAcquire(void *context, uint32_t layer, void *buffers_void, void *stream)
{
	SparkK3ModelState *state = (SparkK3ModelState *)context;
	K3LayerBuffers *b = (K3LayerBuffers *)buffers_void;
	const void *w1 = 0, *w2 = 0;
	if ( state == 0 || b == 0 || layer >= K3_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = state->services->expert_weights_ahead(state->services->context, layer, state->rows * K3_TOP_K, &w1, &w2);
	if ( status == SPARK_STATUS_PENDING )
	{
		if ( SparkGpuStreamSynchronize((SparkGpuStream)stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		status = state->services->expert_weights(state->services->context, layer, b->group_row_offset, state->rows * K3_TOP_K, &w1, &w2);
	}
	if ( status != SPARK_STATUS_OK ) return status;
	b->expert_w1_weight = w1; b->expert_w2_weight = w2;
	return LM_LAUNCH_OK;
}

static void K3ModelLazyRelease(void *ctx, uint32_t layer) { SparkK3ModelState *st = (SparkK3ModelState *)ctx; st->services->layer_done(st->services->context, layer); }

static SparkStatus K3ModelEntry(SparkK3ModelState *st, const char *name, uint64_t *off, uint64_t *bytes, uint32_t *rows)
{
	SparkK3PackEntry e;
	if ( SparkK3PackLoadEntry(&st->module.pack, name, &e) != SPARK_STATUS_OK || e.shape_count < 1u ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	*off = st->module.pack.payload_base + e.payload_offset; *bytes = e.bytes;
	if ( rows != 0 ) *rows = (uint32_t)e.shape[0];
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelExpertOffsets(SparkK3ModelState *st)
{
	uint32_t count = 0u;
	for ( uint32_t l = st->module.pack.config.first_layer; l < st->module.pack.config.first_layer + st->module.pack.config.layers; ++l )
	{
		SparkK3PackEntry w1, w2;
		char name[SPARK_K3_PACK_MAX_NAME_BYTES];
		snprintf(name, sizeof(name), "model.layers.%u.expert_w1_weight", l);
		const int h1 = SparkK3PackLoadEntry(&st->module.pack, name, &w1) == SPARK_STATUS_OK;
		snprintf(name, sizeof(name), "model.layers.%u.expert_w2_weight", l);
		const int h2 = SparkK3PackLoadEntry(&st->module.pack, name, &w2) == SPARK_STATUS_OK;
		if ( h1 != h2 ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( !h1 ) continue;
		st->layer_w1_offset[l] = st->module.pack.payload_base + w1.payload_offset;
		st->layer_w2_offset[l] = st->module.pack.payload_base + w2.payload_offset;
		count++;
	}
	if ( count == 0u ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelIndexEntry(SparkK3ModelState *st, uint32_t layer, const char *field, uint32_t rows, uint32_t cols)
{
	char name[SPARK_K3_PACK_MAX_NAME_BYTES];
	SparkK3PackEntry e;
	snprintf(name, sizeof(name), "model.layers.%u.%s", layer, field);
	if ( SparkK3PackLoadEntry(&st->module.pack, name, &e) != SPARK_STATUS_OK || e.kind != SPARK_K3_PACK_KIND_BF16 ||
		e.shape_count != (cols != 0u ? 2u : 1u) || e.shape[0] != rows || (cols != 0u && e.shape[1] != cols) )
	{
		fprintf(stderr, "sparkpipe_k3: %s is not the BF16 [%u%s%u] indexer tensor\n", name, rows, cols != 0u ? "," : "", cols);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelIndexer(SparkK3ModelState *state)
{
	SparkK3Dispatch *d = &state->dispatch;
	uint32_t latent = 0u, indexed = 0u;
	for ( uint32_t i = 0u; i < d->layer_count; i++ )
	{
		const K3LayerWeights *w = &d->weights[i];
		const uint32_t layer = d->first_layer + i;
		const uint32_t fields = (uint32_t)(w->mla_index_query_weight != 0) + (uint32_t)(w->mla_index_key_weight != 0) +
			(uint32_t)(w->mla_index_head_weight != 0) + (uint32_t)(w->mla_index_norm_weight != 0) + (uint32_t)(w->mla_index_norm_bias != 0);
		if ( K3_LAYER_KIND(layer) != LM_LAYER_LATENT || fields == 0u )
		{
			if ( fields != 0u ) { fprintf(stderr, "sparkpipe_k3: KDA layer %u carries indexer tensors\n", layer); SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED); }
			latent += K3_LAYER_KIND(layer) == LM_LAYER_LATENT ? 1u : 0u;
			continue;
		}
		latent++;
		if ( fields != 5u || K3ModelIndexEntry(state, layer, "mla_index_query_weight", K3_INDEX_QUERY, K3_Q_LORA_RANK) != SPARK_STATUS_OK ||
			K3ModelIndexEntry(state, layer, "mla_index_key_weight", K3_INDEX_DIM, K3_HIDDEN) != SPARK_STATUS_OK ||
			K3ModelIndexEntry(state, layer, "mla_index_head_weight", K3_INDEX_HEADS, K3_HIDDEN) != SPARK_STATUS_OK ||
			K3ModelIndexEntry(state, layer, "mla_index_norm_weight", K3_INDEX_DIM, 0u) != SPARK_STATUS_OK ||
			K3ModelIndexEntry(state, layer, "mla_index_norm_bias", K3_INDEX_DIM, 0u) != SPARK_STATUS_OK )
		{
			fprintf(stderr, "sparkpipe_k3: MLA layer %u carries %u of the five indexer tensors or one of another shape\n", layer, fields);
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
		indexed++;
	}
	if ( indexed != 0u && indexed != latent )
	{
		fprintf(stderr, "sparkpipe_k3: %u of the slice's %u MLA layers carry an indexer; a pack has it on every MLA layer or none\n", indexed, latent);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	if ( (indexed != 0u) != (SPARK_K3_SERVING_INDEXER != 0) )
	{
		fprintf(stderr, "sparkpipe_k3: this adapter serves packs %s the MLA indexer, and this pack has %s\n",
			SPARK_K3_SERVING_INDEXER != 0 ? "with" : "without", indexed != 0u ? "one" : "none");
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	if ( indexed == 0u ) return SPARK_STATUS_OK;
	if ( SparkK3DispatchEnableIndex(d) != SPARK_K3_DISPATCH_OK )
		{ fprintf(stderr, "sparkpipe_k3: the indexer scratch could not be set up (tp_degree %u, %u MLA layers)\n", d->tp_degree, d->mla_count); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	fprintf(stderr, "sparkpipe_k3: MLA indexer on %u layers, top %u, index scratch %llu bytes\n", indexed, K3_INDEX_TOPK, (unsigned long long)d->index_scratch_bytes);
	return SPARK_STATUS_OK;
}

static void K3ModelClose(void *model)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	if ( st == 0 ) return;
	void *g[] = { st->fused_device, st->row_share_device, st->route_expert, st->route_packed_row, st->route_source_token,
		st->route_weight, st->group_row_offset, st->group_tile_prefix_w1, st->group_tile_prefix_w2,
		st->dense_row_offset, st->dense_tile_prefix, st->kda_snapshots };
	SparkGpuEvent ev[] = { st->load_join, st->load_fork, st->pair_fence };
	SparkGpuStream ss[] = { st->load_stream, st->pair_stream[0], st->pair_stream[1] };
	for ( uint32_t i = 0u; i < sizeof(g) / sizeof(g[0]); ++i ) SparkGpuFree(g[i]);
	for ( uint32_t i = 0u; i < sizeof(ev) / sizeof(ev[0]); ++i ) if ( ev[i] != 0 ) (void)SparkGpuEventDestroy(ev[i]);
	for ( uint32_t i = 0u; i < sizeof(ss) / sizeof(ss[0]); ++i ) if ( ss[i] != 0 ) (void)SparkGpuStreamDestroy(ss[i]);
	K3StreamedDestroy(st->streamed);
	free(st->rank_pack_path);
	if ( st->dispatch.buffers != 0 ) SparkK3DispatchDestroy(&st->dispatch);
	SparkK3ModuleDestroy(&st->module);
	free(st);
}

static SparkStatus K3ModelOpen(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	const SparkStageRunnerConfiguration *cfg = req->configuration;
	if ( cfg->stage_count != 1u && cfg->stage_count != 4u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkK3ModelState *st = (SparkK3ModelState *)calloc(1u, sizeof(SparkK3ModelState));
	if ( st == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*model = st;
	st->services = req->services; st->tp_degree = cfg->tp_degree; st->tp_rank = cfg->tp_rank;
	st->owns_embedding = cfg->stage_index == 0u ? 1u : 0u;
	st->owns_final_head = cfg->stage_index + 1u == cfg->stage_count ? 1u : 0u;
	st->has_collective = cfg->device_collective != 0 ? 1u : 0u;
	st->deferred = cfg->device_collective != 0 && cfg->device_collective->wait_mode == SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE ? 1u : 0u;
	st->layer_collective_override = cfg->layer_collective_override; st->layer_collective_context = cfg->layer_collective_context;
	st->streamed_config = cfg->streamed_prefill; st->execution_stream = (SparkGpuStream)req->stream;
	if ( st->streamed_config.node_rows != 0u && (cfg->rank_pack_path == 0 || (st->rank_pack_path = strdup(cfg->rank_pack_path)) == 0) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->kv_page_bytes = cfg->kv_page_bytes != 0u ? cfg->kv_page_bytes : K3_GLOBAL_KV_PAGE_BYTES / (cfg->tp_degree > 1u ? cfg->tp_degree : 1u);
	for ( uint32_t i = 0u; i < K3_RUNNER_TP_CONTEXT_POOL_DEPTH; ++i )
		{ st->tp_context_pool[i].owner = st; st->tp_context_pool[i].pool_next = st->tp_context_free_head; st->tp_context_free_head = &st->tp_context_pool[i]; }
	const uint32_t first_layer = cfg->stage_count == 4u ? SPARK_K3_PP_STAGE_FIRST(cfg->stage_index % SPARK_K3_PP_STAGE_COUNT) : SPARK_K3_MODULE_DERIVE_SLICE;
	const uint32_t layer_count = cfg->stage_count == 4u ? SPARK_K3_PP_STAGE_LAYERS(cfg->stage_index % SPARK_K3_PP_STAGE_COUNT) : SPARK_K3_MODULE_DERIVE_SLICE;
	SparkStatus status = SparkK3ModuleInitialize(&st->module, cfg->rank_pack_path, first_layer, layer_count);
	if ( status == SPARK_STATUS_OK ) status = K3RunnerCreateDispatch(st, cfg);
	if ( status != SPARK_STATUS_OK ) return status;
	memset(geom, 0, sizeof(*geom));
	geom->hidden = K3_HIDDEN; geom->vocab = st->module.pack.config.vocab; geom->total_layers = K3_LAYERS;
	geom->first_layer = st->module.sizing.first_layer; geom->layer_count = st->module.sizing.layer_count;
	geom->rms_epsilon = K3_RMS_EPSILON; geom->sideband_bytes_per_row = SPARK_K3_RESIDUAL_BANK_BYTES_PER_ROW;
	geom->pack_bytes = st->module.pack.file_bytes; geom->kv_layer_count = st->dispatch.mla_count; geom->kv_layer_page_bytes = K3_GLOBAL_KV_PAGE_BYTES;
#if SPARK_K3_SERVING_INDEXER != 0
	geom->kv_second_layer_count = st->dispatch.mla_count; geom->kv_second_layer_page_bytes = K3_INDEX_KV_PAGE_BYTES;
#endif
	geom->kv_shard = st->tp_degree > 1u ? st->dispatch.buffers->kv_shard : SparkK3KvShardContext(0u, 1u);
	geom->recurrent_bytes = K3ModelRecurrentBytes(st); geom->tree_verify = st->dispatch.replay_rows != 0u ? 1u : 0u;
	geom->experts = K3_EXPERTS; geom->top_k = K3_TOP_K;
	geom->expert_w1_offset = st->layer_w1_offset; geom->expert_w2_offset = st->layer_w2_offset;
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelCreateStreamed(SparkK3ModelState *st)
{
	uint64_t vo = 0u, vb = 0u;
	uint32_t vr = 0u;
	SparkStatus status = K3ModelEntry(st, "model.embed_tokens.weight", &vo, &vb, &vr);
	return status == SPARK_STATUS_OK ? K3StreamedCreate(&st->streamed_config, &st->dispatch, &st->module, st->rank_pack_path, st->lazy_pack, st->tp_rank, vo, vb, vr, &st->streamed) : status;
}

static SparkStatus K3ModelBind(void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geom)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	const uint32_t max_rows = st->dispatch.max_rows;
	const uint64_t routes = (uint64_t)max_rows * K3_TOP_K;
	st->dispatch.streamed_prefill = st->streamed_config.node_rows != 0u ? 1u : 0u;
	if ( SparkK3DispatchBindWeights(&st->dispatch, &st->module.pack, st->module.bound, st->module.bound_count, lazy_pack) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( K3ModelExpertOffsets(st) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( K3ModelIndexer(st) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	if ( st->owns_embedding != 0u && K3ModelEntry(st, "model.embed_tokens.weight", &geom->embed_offset, &geom->embed_bytes, &geom->embed_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( st->owns_final_head != 0u && (K3ModelEntry(st, "model.norm.weight", &geom->head_norm_offset, &geom->head_norm_bytes, 0) != SPARK_STATUS_OK ||
		K3ModelEntry(st, "lm_head.weight", &geom->head_offset, &geom->head_bytes, &geom->head_rows) != SPARK_STATUS_OK) )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	st->dispatch.buffers->tp_sharded = st->tp_degree > 1u ? 1u : 0u;
	st->dispatch.buffers->tp_rank = st->tp_rank;
	geom->lease_tensor_base = (uint32_t)(st->dispatch.buffers->routed_down_rows % K3_LAYER_TILE_N != 0u);
	K3SliceState *ss = st->dispatch.slice_state;
	st->lanes[0] = (SparkK3RunnerLane){ st, 0u }; st->lanes[1] = (SparkK3RunnerLane){ st, 1u };
	ss->layer_collective = K3RunnerLayerCollective; ss->collective_published = K3ModelPublished; ss->fuse_shared_out = 1u;
	ss->collective_context = &st->lanes[0]; ss->collective_pair_context = &st->lanes[1];
	if ( st->tp_degree > 1u &&
		(SparkGpuStreamCreateWithFlags(&st->load_stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
		 SparkGpuEventCreateWithFlags(&st->load_fork, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ||
		 SparkGpuEventCreateWithFlags(&st->load_join, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ||
		 SparkGpuStreamCreateWithFlags(&st->pair_stream[0], SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
		 SparkGpuStreamCreateWithFlags(&st->pair_stream[1], SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
		 SparkGpuEventCreateWithFlags(&st->pair_fence, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS) )
		{ fprintf(stderr, "sparkpipe_k3: the weight load stream could not be created\n"); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	ss->load_stream = st->load_stream; ss->pair_stream_a = st->pair_stream[0]; ss->pair_stream_b = st->pair_stream[1];
	ss->pair_fence = st->pair_fence; ss->load_fork = st->load_fork; ss->load_join = st->load_join;
	ss->lazy_context = st; ss->lazy_acquire = K3ModelLazyAcquire; ss->lazy_release = K3ModelLazyRelease;
	if ( st->layer_collective_override != 0 )
	{
		ss->layer_collective = st->layer_collective_override; ss->collective_context = st->layer_collective_context;
		ss->collective_pair_context = 0; ss->collective_published = 0; ss->fuse_shared_out = 0u;
	}
	if ( st->has_collective != 0u )
	{
		st->fused_rows = (st->dispatch.attention_rows + st->tp_degree - 1u) / st->tp_degree * st->tp_degree;
		const uint64_t fb = (uint64_t)SparkK3TpSequences((uint64_t)st->fused_rows * st->dispatch.widths.fused) * K3_HIDDEN * sizeof(uint16_t);
		const uint64_t sb = (uint64_t)((max_rows + st->tp_degree - 1u) / st->tp_degree) * K3_HIDDEN * sizeof(uint16_t);
		if ( SparkGpuMalloc((void **)&st->fused_device, fb) != SPARK_GPU_SUCCESS || SparkGpuMemset(st->fused_device, 0, fb) != SPARK_GPU_SUCCESS )
			{ st->fused_device = 0; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
		if ( SparkGpuMalloc((void **)&st->row_share_device, sb) != SPARK_GPU_SUCCESS || SparkGpuMemset(st->row_share_device, 0, sb) != SPARK_GPU_SUCCESS )
			{ st->row_share_device = 0; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	}
	const struct { void **dst; uint64_t bytes; } allocs[] = {
		{ (void **)&st->route_expert, routes * sizeof(*st->route_expert) },
		{ (void **)&st->route_packed_row, routes * sizeof(*st->route_packed_row) },
		{ (void **)&st->route_source_token, routes * sizeof(*st->route_source_token) },
		{ (void **)&st->route_weight, routes * sizeof(*st->route_weight) },
		{ (void **)&st->group_row_offset, (uint64_t)(K3_EXPERTS + 1u) * sizeof(*st->group_row_offset) },
		{ (void **)&st->group_tile_prefix_w1, (uint64_t)(K3_EXPERTS + 1u) * sizeof(*st->group_tile_prefix_w1) },
		{ (void **)&st->group_tile_prefix_w2, (uint64_t)(K3_EXPERTS + 1u) * sizeof(*st->group_tile_prefix_w2) },
		{ (void **)&st->dense_row_offset, 2u * sizeof(*st->dense_row_offset) },
		{ (void **)&st->dense_tile_prefix, 2u * sizeof(*st->dense_tile_prefix) },
		{ (void **)&st->kda_snapshots, st->dispatch.replay_rows != 0u ? LmDeltaRuleSnapshotBytes(st->dispatch.kda_rank_heads, K3_KDA_KEY_DIM, K3_KDA_VALUE_DIM) : 0u }
	};
	for ( uint32_t i = 0u; i < sizeof(allocs) / sizeof(allocs[0]); ++i )
		if ( allocs[i].bytes != 0u && SparkGpuMalloc(allocs[i].dst, allocs[i].bytes) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->lazy_pack = lazy_pack;
	return (st->streamed_config.node_rows != 0u && st->streamed_config.expert_pool_cap_bytes == 0u) ? K3ModelCreateStreamed(st) : SPARK_STATUS_OK;
}

static SparkStatus K3ModelRebind(void *model, SparkWeightdLazyPack *lazy_pack)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	if ( st == 0 || lazy_pack == 0 || st->streamed != 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkK3DispatchBindWeights(&st->dispatch, &st->module.pack, st->module.bound, st->module.bound_count, lazy_pack) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st->lazy_pack = lazy_pack;
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelStreamedPrefill(void *model, const SparkStageRunnerStreamedPrefill *req, const SparkStageRunnerServices *services)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	if ( st->streamed_config.node_rows == 0u )
		{ fprintf(stderr, "sparkpipe_k3: streamed prefill is not configured for this lane (stage config streamed_prefill)\n"); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	SparkStatus status = st->streamed == 0 ? K3ModelCreateStreamed(st) : SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK ) status = K3StreamedRun(st->streamed, req, services, st->execution_stream);
	if ( st->streamed_config.expert_pool_cap_bytes != 0u && st->streamed != 0 )
	{
		if ( SparkGpuStreamSynchronize(st->execution_stream) != SPARK_GPU_SUCCESS || SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		K3StreamedDestroy(st->streamed); st->streamed = 0;
	}
	return status;
}

static uint32_t K3RunnerPairRows(uint32_t rows, uint32_t deg, uint32_t att)
{
	const uint32_t half = rows / 2u, aligns[2] = { deg >= 32u && (deg & 31u) == 0u ? deg : 32u, deg >= 8u && (deg & 7u) == 0u ? deg : 8u };
	for ( uint32_t i = 0u; i < 2u; ++i )
	{
		uint32_t s = ((half + aligns[i] - 1u) / aligns[i]) * aligns[i];
		if ( s < rows && s <= att && rows - s <= att ) return s;
		s = (half / aligns[i]) * aligns[i];
		if ( s != 0u && s < rows && s <= att && rows - s <= att ) return s;
	}
	return half;
}

static uint32_t K3StepContext(const SparkK3ModelState *st, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
	uint32_t ctx = 0u;
	if ( step->host_positions == 0 || SparkGpuStreamIsCapturing(stream, &cap) != SPARK_GPU_SUCCESS || cap != SPARK_GPU_CAPTURE_STATUS_NONE )
		return st->position_capacity;
	for ( uint32_t r = 0u; r < step->rows; r++ ) if ( step->host_positions[r] + 1u > ctx ) ctx = step->host_positions[r] + 1u;
	return ctx;
}

static SparkStatus K3ModelStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream_void)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	K3LayerBuffers *b = st->dispatch.buffers_host;
	if ( CudaStageCheckTreeBeginC(step, true, st->kda_snapshots) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	b->slots = step->tree != 0u ? step->slots : 0; b->fork_positions = step->tree != 0u ? step->fork_positions : 0;
	b->slot_offsets = step->tree != 0u ? step->slot_offsets : 0; b->parent_rows = step->tree != 0u ? step->parent_rows : 0;
	b->state_loads = step->tree != 0u ? step->state_loads : 0; b->state_saves = step->tree != 0u ? step->state_saves : 0;
	b->kda_snapshots = step->tree != 0u ? st->kda_snapshots : 0;
	b->normed_ready = b->defer_partial_add = 0u; b->pending_partial_add = 0;
	K3RunnerTpStepReset(st);
	uint32_t gather_first = 0u;
	if ( step->gather_context != 0u && step->host_positions != 0 && step->rows != 0u )
	{
		gather_first = step->host_positions[0];
		for ( uint32_t r = 1u; r < step->rows; r++ ) if ( step->host_positions[r] < gather_first ) gather_first = step->host_positions[r];
	}
	SparkK3StepInput in = {
		.hidden_in = step->hidden_bf16, .positions = step->positions, .context_length = step->context_length,
		.sequence_of_row = step->sequence_of_row, .sequence_row_begin = step->sequence_row_begin, .sequence_row_indices = step->sequence_row_indices,
		.kda_state_index = step->recurrent_index, .gather_sequence = step->gather_sequence, .gather_context = step->gather_context,
		.gather_first = gather_first, .route_expert = st->route_expert, .route_fault = step->route_fault,
		.route_packed_row = st->route_packed_row, .route_source_token = st->route_source_token, .route_weight = st->route_weight,
		.group_row_offset = st->group_row_offset, .group_tile_prefix_w1 = st->group_tile_prefix_w1, .group_tile_prefix_w2 = st->group_tile_prefix_w2,
		.dense_row_offset = st->dense_row_offset, .dense_tile_prefix = st->dense_tile_prefix,
		.pair_rows = step->last_rows_only != 0u && step->sequences == 1u && step->rows >= 2u * K3_RUNNER_PAIR_MIN_ROWS &&
			st->has_collective != 0u && st->deferred != 0u ? K3RunnerPairRows(step->rows, st->tp_degree, st->dispatch.attention_rows) : 0u,
		.prefill_wave = step->last_rows_only != 0u && step->commit != 0u ? 1u : 0u
	};
	st->rows = step->rows; st->head_last_rows = step->last_rows_only;
	LmDenseRowOffsetsLaunch(st->dense_row_offset, step->rows, stream);
	const int32_t status = SparkK3DispatchStep(&st->dispatch, &in, step->rows, step->sequences, step->commit,
		step->rows * K3_TOP_K, K3StepContext(st, step, stream), step->multiprocessors, stream);
	if ( status == SPARK_K3_DISPATCH_ERR_CAPACITY ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( status != SPARK_K3_DISPATCH_OK ) { fprintf(stderr, "sparkpipe_k3: slice dispatch failed %d\n", status); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	if ( st->tp_context_overflow != 0u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelSideband(void *model, uint32_t to_buffer, const void *hidden, void *buffer, uint64_t bytes, uint32_t rows, SparkDeviceQueue *stream_void)
{
	K3LayerBuffers *b = ((SparkK3ModelState *)model)->dispatch.buffers;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	if ( to_buffer != 0u )
		return (buffer != 0 && K3RunnerCopy(buffer, b->attnres_bank_bf16, bytes, stream) == SPARK_GPU_SUCCESS) ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	if ( (buffer != 0 && K3RunnerCopy(b->attnres_bank_bf16, buffer, bytes, stream) != SPARK_GPU_SUCCESS) ||
		K3RunnerCopy(b->attnres_partial_bf16, hidden, (uint64_t)rows * K3_HIDDEN * sizeof(uint16_t), stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	if ( (kv->second_pool != 0 && (kv->second_layer_count != st->dispatch.mla_count || kv->second_layer_page_bytes != K3_INDEX_KV_PAGE_BYTES)) ||
		SparkK3DispatchAttachKv(&st->dispatch, kv->pool, kv->layer_stride_bytes, kv->second_pool, kv->second_layer_stride_bytes,
			kv->page_table, kv->page_table_stride, kv->pool_page_count, kv->sequence_count) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelRecurrentCopy(void *model, uint32_t to_buffer, uint32_t slot, void *buffer, uint64_t bytes, SparkDeviceQueue *stream)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	SparkK3KdaRankLayout l;
	if ( SparkK3KdaRankLayoutFor(st->dispatch.tp_degree, &l) == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const CudaStageRecurrent parts[SPARK_K3_SLOT_POOLS] = {
		{ st->dispatch.kda_state_pool, l.state_slot_bytes, st->dispatch.kda_count },
		{ (uint8_t *)st->dispatch.kda_q_window_pool, l.qk_window_slot_bytes, st->dispatch.kda_count },
		{ (uint8_t *)st->dispatch.kda_k_window_pool, l.qk_window_slot_bytes, st->dispatch.kda_count },
		{ (uint8_t *)st->dispatch.kda_v_window_pool, l.v_window_slot_bytes, st->dispatch.kda_count } };
	return CudaStageRecurrentCopy("sparkpipe_k3", parts, SPARK_K3_SLOT_POOLS, st->dispatch.sequences, to_buffer, slot, buffer, bytes, stream);
}

static SparkStatus K3ModelResetSlot(void *model, uint32_t slot, SparkDeviceQueue *stream)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	const int32_t s = SparkK3DispatchResetSlot(&st->dispatch, slot, st->tp_degree, (SparkGpuStream)stream);
	return s == SPARK_K3_DISPATCH_OK ? SPARK_STATUS_OK : (s == SPARK_K3_DISPATCH_ERR_ARGUMENT ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_IO_ERROR);
}

static const void *K3ModelProbeBuffers(void *model) { return ((SparkK3ModelState *)model)->dispatch.buffers; }

static void K3ModelReport(void *model, uint32_t rank)
{
	const SparkK3Dispatch *d = &((const SparkK3ModelState *)model)->dispatch;
	fprintf(stderr, "K3-STEP-TIMING rank=%u mla_gather_waves=%llu mla_scatter_waves=%llu mla_mha_waves=%llu pair_waves=%llu\n", rank,
		(unsigned long long)d->mla_gather_waves, (unsigned long long)d->mla_scatter_waves, (unsigned long long)d->mla_mha_waves, (unsigned long long)d->pair_waves);
}

static uint32_t K3ModelGraphKey(void *model, const SparkStageRunnerStep *s)
{
	(void)model;
	return s->last_rows_only == 0u && s->commit == 0u && s->sequences == 1u && s->rows > 1u && s->rows <= SPARK_STAGE_RUNNER_GRAPH_ROWS ? 2u : 1u;
}

static SparkStatus K3ModelKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	SparkGpuStream gs = (SparkGpuStream)stream;
	if ( SparkK3DispatchKeep(&st->dispatch, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
		kept, step->sequences, step->rows, step->multiprocessors, gs) != SPARK_K3_DISPATCH_OK )
		{ fprintf(stderr, "sparkpipe_k3: verify keep failed rows=%u sequences=%u\n", step->rows, step->sequences); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	if ( step->tree != 0u )
	{
		const SparkKvShard shard = st->tp_degree > 1u ? st->dispatch.buffers->kv_shard : SparkK3KvShardContext(0u, 1u);
		if ( step->sequences != 1u || step->slots == 0 || step->sequence_of_row == 0 || step->sequence_row_indices == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		for ( uint32_t l = 0u; l < st->dispatch.mla_count; ++l )
		{
			const LmKvShardView mv = { st->dispatch.mla_cache[l], shard };
			if ( LmKvShardPathMoveLaunchC(mv, step->sequence_of_row, step->sequence_row_indices, kept, step->slots, step->rows,
					K3_GLOBAL_KV_SLOT_BYTES / 2u, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, gs) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			if ( st->dispatch.indexed != 0u && st->dispatch.index_cache != 0 )
			{
				const LmKvShardView iv = { st->dispatch.index_cache[l], shard };
				if ( LmKvShardPathMoveLaunchC(iv, step->sequence_of_row, step->sequence_row_indices, kept, step->slots, step->rows,
						K3_INDEX_DIM, K3_INDEX_KV_PAGE_SLOTS, K3_INDEX_KV_PAGE_BYTES, K3_INDEX_KV_SLOT_BYTES, gs) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
		}
		if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	SparkK3ModelState *st = (SparkK3ModelState *)model;
	K3SliceState *sl = st->dispatch.slice_state;
	if ( sl == 0 || st->module.pack.config.first_layer != 0u || st->module.pack.config.layers != K3_LAYERS )
		{ fprintf(stderr, "sparkpipe_k3: taps need the whole layer stack on every rank\n"); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	return CudaStageTapPlanApplyC("sparkpipe_k3", 0, plan, sl->tap_output, K3_LAYERS, &sl->tap_slab, &sl->tap_row_stride, &sl->tap_active);
}

static SparkStatus K3ModelCheck(void *model)
{
	const SparkK3ModelState *st = (const SparkK3ModelState *)model;
	if ( st == 0 ) return SPARK_STATUS_OK;
	SparkStatus s = CudaStageCheckKvErrorN("sparkpipe_k3", st->dispatch.access_error_host, st->dispatch.mla_count != 0u ? st->dispatch.mla_count : 1u);
	if ( s == SPARK_STATUS_OK && st->dispatch.indexed != 0u ) s = CudaStageCheckKvErrorN("sparkpipe_k3_index", st->dispatch.index_access_error_host, st->dispatch.mla_count);
	return s;
}

static const SparkStageRunnerModelInterface spark_k3_stage_model = {
	SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, "sparkpipe_k3", SPARK_K3_SERVING_INDEXER != 0 ? "kimi-k3.1-pro" : "kimi-k3", "mxfp4",
	K3ModelOpen, K3ModelManifestCheck, K3ModelBind, K3ModelClose, K3ModelStep, K3ModelSideband, K3ModelAttachKv,
	K3ModelRecurrentCopy, K3ModelResetSlot, K3ModelProbeBuffers, K3ModelReport, K3ModelGraphKey, 0, K3ModelKeepRows,
	K3ModelTapPlan, 0, K3ModelCheck, K3ModelStreamedPrefill, 0, 0, 0, 0, 0, 0u, 0u, K3ModelRebind, 0
};
