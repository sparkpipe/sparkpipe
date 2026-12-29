#pragma once
#include <inttypes.h>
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
#error "SPARK_K3_SERVING_INDEXER must be 0 (Kimi K3) or 1 (Kimi K3.1 Pro)"
#endif

#define K3_RUNNER_STAGE_ALL SPARK_STAGE_RUNNER_ROUND_ALL
#define K3_RUNNER_STAGE_BEGIN SPARK_STAGE_RUNNER_ROUND_BEGIN
#define K3_RUNNER_STAGE_FINISH SPARK_STAGE_RUNNER_ROUND_FINISH
#define K3_RUNNER_PAIR_MIN_ROWS 256u
#define K3_RUNNER_TP_CONTEXT_POOL_DEPTH (2u * K3_LAYERS)
#define K3_RUNNER_GATE_UP_WIDTH (K3_TOP_K * (K3_EXPERT_INTERMEDIATE * 2u))
K3_STATIC_ASSERT(K3_RUNNER_TP_CONTEXT_POOL_DEPTH >= 2u * K3_LAYERS &&
	SPARK_K3_PP_STAGE_FIRST(SPARK_K3_PP_STAGE_COUNT - 1u) +
		SPARK_K3_PP_STAGE_LAYERS(SPARK_K3_PP_STAGE_COUNT - 1u) == K3_LAYERS &&
	SPARK_K3_RESIDUAL_BANK_BYTES_PER_ROW == K3_ATTNRES_BANK_BYTES &&
	K3_LAYERS == SPARK_K3_MODULE_TOTAL_LAYERS,
	"k3 stage runner invariants");

typedef struct SparkK3ModelState SparkK3ModelState;
typedef struct SparkK3RunnerLane {
	SparkK3ModelState *state;
	uint32_t index;
} SparkK3RunnerLane;

typedef struct SparkK3RunnerTpContext {
	struct SparkK3RunnerTpContext *pool_next;
	SparkK3ModelState *owner;
	K3LayerBuffers *buffers;
	uint16_t *fused;
	SparkGpuStream stream;
	uint32_t rows, boundary, phase, gate_up_elements;
} SparkK3RunnerTpContext;

struct SparkK3ModelState {
	SparkK3ModuleState module;
	SparkK3Dispatch dispatch;
	const SparkStageRunnerServices *services;
	uint32_t has_collective, deferred, tp_degree, tp_rank;
	uint32_t owns_embedding, owns_final_head, position_capacity;
	uint64_t kv_page_bytes, layer_w1_offset[K3_LAYERS], layer_w2_offset[K3_LAYERS];
	uint16_t *fused_device, *row_share_device;
	uint32_t fused_rows;
	SparkK3RunnerTpContext *tp_context_free_head, tp_context_pool[K3_RUNNER_TP_CONTEXT_POOL_DEPTH];
	uint32_t tp_context_overflow;
	SparkK3RunnerTpContext *pending_tp;
	SparkGpuStream pair_stream[2], execution_stream;
	SparkGpuEvent pair_fence;
	uint32_t rows, head_last_rows;
	uint32_t *route_expert, *route_packed_row, *route_source_token;
	float *route_weight;
	uint32_t *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2;
	uint32_t *dense_row_offset, *dense_tile_prefix;
	float *kda_snapshots;
	SparkK3RunnerLane lanes[2];
	void (*layer_collective_override)(void *context, SparkDeviceQueue *stream, uint32_t layer, uint32_t phase);
	void *layer_collective_context;
	SparkStageRunnerStreamedPrefillConfig streamed_config;
	K3Streamed *streamed;
	SparkWeightdLazyPack *lazy_pack;
	char *rank_pack_path;
};

typedef struct K3TpAcquire {
	uint32_t rows, boundary, phase, gate_elems;
	K3LayerBuffers *buffers;
	uint16_t *fused;
	SparkGpuStream stream;
} K3TpAcquire;

typedef struct K3TpRound {
	const void *local;
	void *full;
	uint32_t rows, elems, op, stage;
} K3TpRound;

typedef struct K3ShardSpan {
	K3LayerBuffers *buffers;
	const uint16_t *local;
	SparkGpuStream stream;
	uint32_t rows, layer, base, row_off, share, first, count;
} K3ShardSpan;

static void K3ModelFail(SparkK3ModelState *state)
{
	state->services->fail(state->services->context, SPARK_STATUS_INTERNAL_ERROR);
}

static SparkGpuError K3RunnerCopy(
	void *destination, const void *source, uint64_t bytes, SparkGpuStream stream)
{
	SparkGpuError err = SparkGpuMemcpyAsync(destination, source, (size_t)bytes, SPARK_GPU_COPY_DEFAULT, stream);
	if ( err != SPARK_GPU_SUCCESS )
		return err;
	return SparkGpuStreamSynchronize(stream);
}

static uint64_t K3ModelRecurrentBytes(const SparkK3ModelState *state)
{
	SparkK3KdaRankLayout l;
	if ( !state->dispatch.kda_count || !SparkK3KdaRankLayoutFor(state->dispatch.tp_degree, &l) )
		return 0u;
	return (uint64_t)state->dispatch.kda_count *
		(l.state_slot_bytes + 2u * l.qk_window_slot_bytes + l.v_window_slot_bytes);
}

static SparkK3RunnerTpContext *K3RunnerTpAcquire(SparkK3ModelState *st, const K3TpAcquire *req)
{
	SparkK3RunnerTpContext *ctx = st->tp_context_free_head;
	if ( !ctx )
	{
		st->tp_context_overflow = 1u;
		return 0;
	}
	st->tp_context_free_head = ctx->pool_next;
	*ctx = (SparkK3RunnerTpContext){ 0, st, req->buffers, req->fused, req->stream,
		req->rows, req->boundary, req->phase, req->gate_elems };
	return ctx;
}

static void K3TpCtxRelease(SparkK3RunnerTpContext *ctx)
{
	ctx->pool_next = ctx->owner->tp_context_free_head;
	ctx->owner->tp_context_free_head = ctx;
}

static void K3TpStepReset(SparkK3ModelState *st)
{
	if ( st->pending_tp )
	{
		K3TpCtxRelease(st->pending_tp);
		st->pending_tp = 0;
	}
	st->tp_context_overflow = 0u;
}

static void K3RunnerTpApply(SparkK3RunnerTpContext *tp)
{
	K3LayerBuffers *b = tp->buffers;
	uint16_t *fused = tp->fused;
	if ( tp->phase == 2u )
	{
		if ( SparkGpuMemcpyAsync(b->gate_up_bf16, fused,
				(uint64_t)tp->gate_up_elements * sizeof(*b->gate_up_bf16),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, tp->stream) != SPARK_GPU_SUCCESS )
			tp->owner->services->fail(tp->owner->services->context, SPARK_STATUS_IO_ERROR);
	}
	else if ( tp->phase == 0u && tp->boundary != 0u )
	{
		if ( fused != b->attnres_partial_bf16 &&
				K3PartialSet(b, fused, tp->rows, tp->stream) != LM_LAUNCH_OK )
			K3ModelFail(tp->owner);
	}
	else if ( b->defer_partial_add != 0u && LmIsAligned16(b->attnres_partial_bf16) && LmIsAligned16(fused) )
		b->pending_partial_add = fused;
	else if ( K3PartialAdd(b, fused, tp->rows, tp->stream) != LM_LAUNCH_OK )
		K3ModelFail(tp->owner);
	K3TpCtxRelease(tp);
}

static void K3RunnerRound(SparkK3ModelState *state, SparkGpuStream stream, const K3TpRound *r)
{
	if ( !state->has_collective )
	{
		K3ModelFail(state);
		return;
	}
	(void)state->services->round(
		state->services->context, (void *)stream, r->op, r->stage, r->rows, r->elems, r->local, r->full);
}

static inline uint32_t K3PhaseStage(uint32_t phase)
{
	if ( phase & K3_COLLECTIVE_FINISH )
		return K3_RUNNER_STAGE_FINISH;
	return (phase & K3_COLLECTIVE_BEGIN) ? K3_RUNNER_STAGE_BEGIN : K3_RUNNER_STAGE_ALL;
}

static void K3ExchangeIndex(
	SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t rows, uint32_t phase)
{
	uint32_t base = phase & ~(K3_COLLECTIVE_FINISH | K3_COLLECTIVE_BEGIN);
	uint32_t count = K3LayerIndexChunkCount(b, rows), share = K3LayerIndexShare(b, count);
	if ( !b->index_active || !count )
	{
		K3ModelFail(state);
		return;
	}
	if ( base != K3_COLLECTIVE_MLA_INDEX )
	{
		if ( !b->index_selected || !b->index_selected_own )
			K3ModelFail(state);
		else if ( share )
			K3RunnerRound(state, stream, &(const K3TpRound){ b->index_selected_own,
				b->index_selected + (uint64_t)K3LayerIndexChunkFirst(b) * K3_INDEX_TOPK, share,
				K3_INDEX_TOPK * 2u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
				K3_RUNNER_STAGE_ALL | SPARK_STAGE_RUNNER_ROUND_NO_WIRE });
		return;
	}
	if ( !b->index_keep || !b->index_send || !b->index_received )
	{
		K3ModelFail(state);
		return;
	}
	uint32_t w = b->index_keep * (uint32_t)(sizeof(K3IndexCandidate) / 2u), split = 1u + (w > K3_HIDDEN);
	uint32_t op = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, n = count;
	uint32_t stg = K3PhaseStage(phase) | SPARK_STAGE_RUNNER_ROUND_NO_WIRE;
	if ( share )
	{
		op = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL;
		n = share;
		stg = K3PhaseStage(phase);
	}
	K3RunnerRound(state, stream, &(const K3TpRound){ b->index_send, b->index_received, n * split, w / split, op, stg });
}

static void K3ExchangeKeys(
	SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t fin)
{
	uint64_t stride = K3LayerMlaWindowStride(b, b->shard_gather_window);
	uint32_t wins = b->shard_gather_windows > 1u ? b->shard_gather_windows : 1u;
	uint64_t row_b = (uint64_t)K3_HIDDEN * 2u;
	if ( !b->shard_gather || !stride || stride % row_b != 0u || b->shard_gather_window >= wins )
	{
		K3ModelFail(state);
		return;
	}
	K3RunnerRound(state, stream, &(const K3TpRound){ K3LayerMlaWindowSend(b, b->shard_gather_window),
		(void *)K3LayerMlaWindowLanding(b, b->shard_gather_window), (uint32_t)(stride / row_b),
		0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, fin });
}

K3_STATIC_ASSERT(K3_INDEX_TOPK * (sizeof(K3IndexCandidate) / 2u) / 2u <= K3_HIDDEN &&
	K3_INDEX_TOPK * (sizeof(uint32_t) / 2u) <= K3_HIDDEN,
	"k3 index collective row invariants");

static void K3RunnerShardExchange(
	SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t rows, uint32_t phase)
{
	uint32_t deg = b->kv_shard.degree, base = phase & ~(K3_COLLECTIVE_FINISH | K3_COLLECTIVE_BEGIN);
	uint32_t fin = (phase & K3_COLLECTIVE_FINISH) ? K3_RUNNER_STAGE_FINISH : K3_RUNNER_STAGE_BEGIN;
	if ( deg < 2u )
	{
		K3ModelFail(state);
		return;
	}
	if ( base == K3_COLLECTIVE_MLA_INDEX || base == K3_COLLECTIVE_MLA_SELECTED )
	{
		K3ExchangeIndex(state, b, stream, rows, phase);
		return;
	}
	if ( base == K3_COLLECTIVE_MLA_KEYS )
	{
		K3ExchangeKeys(state, b, stream, fin);
		return;
	}
	if ( base == K3_COLLECTIVE_MLA_PARTIALS || base == K3_COLLECTIVE_MLA_MHA_PARTIALS )
	{
		uint32_t pr = base == K3_COLLECTIVE_MLA_MHA_PARTIALS
			? (uint32_t)(K3LayerMhaPartialStride(b, rows) / K3_MHA_PARTIAL_UNIT_FLOATS)
			: SparkK3KvShardPartialSequences(rows, deg);
		K3RunnerRound(state, stream, &(const K3TpRound){ b->shard_partials_f32, b->shard_partials_received_f32,
			pr, 0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, K3_RUNNER_STAGE_ALL });
		return;
	}
	uint32_t mha = base == K3_COLLECTIVE_MLA_MHA_QUERY;
	K3RunnerRound(state, stream, &(const K3TpRound){ b->query_bf16, b->shard_query_gathered_bf16,
		mha ? rows : SparkK3KvShardQuerySequences(rows, deg),
		mha ? K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) * K3_MHA_QK : 0u,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, fin });
}

#define K3_GATHER_LOGITS 0x80000000u

static void K3RunnerGatherLatent(
	SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t rows, uint32_t mode)
{
	uint32_t wl = (mode & K3_GATHER_LOGITS) != 0u, stage = mode & ~K3_GATHER_LOGITS;
	uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	uint32_t ranks = K3_ROUTED_EXPERT_HIDDEN / slice, experts = wl ? K3_EXPERTS / ranks : 0u;
	uint16_t *gathered = rows == 1u && !wl ? b->latent_full_bf16 : state->fused_device;
	if ( wl && experts * ranks != K3_EXPERTS )
	{
		K3ModelFail(state);
		return;
	}
	K3RunnerRound(state, stream, &(const K3TpRound){ b->latent_bf16, gathered, rows,
		slice + 2u * experts, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		stage | (wl ? SPARK_STAGE_RUNNER_ROUND_NO_WIRE : 0u) });
	if ( stage == K3_RUNNER_STAGE_BEGIN )
		return;
	if ( wl )
	{
		uint32_t al = LmIsAligned16(gathered) && LmIsAligned16(b->latent_full_bf16) && LmIsAligned16(b->router_logits);
		uint32_t cols = (!(slice & 7u) && !(experts & 3u) && al)
			? (K3_ROUTED_EXPERT_HIDDEN >> 3u) + (K3_EXPERTS >> 2u) : (K3_ROUTED_EXPERT_HIDDEN + K3_EXPERTS);
		if ( K3Skl2_k3_runner_latent_logits_256((cols + 255u) / 256u, rows, 1u, 0u, 1u, stream,
				gathered, b->latent_full_bf16, b->router_logits, rows, slice, experts, ranks) != SPARK_GPU_SUCCESS )
			K3ModelFail(state);
	}
	else if ( rows > 1u && NormSkl2_lm_rank_major_rows_pdl_bf16x8(
			LmVecBlocksC(K3_ROUTED_EXPERT_HIDDEN, 256u), rows, 1u, 0u, 1u, stream,
			gathered, b->latent_full_bf16, rows, slice, ranks, 0u) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
}

static void K3RowShardTap(SparkK3ModelState *state, const K3ShardSpan *sp)
{
	const K3SliceState *sl = state->dispatch.slice_state;
	if ( !sl || !sl->tap_active || sp->layer >= K3_LAYERS || sl->tap_output[sp->layer] < 0 )
		return;
	uint32_t blk = (K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS;
	if ( sp->count && NormSkl2_lm_copy_rows_pdl_bf16x8(blk, sp->count, 1u, 0u, 1u, sp->stream,
			sp->buffers->attnres_partial_bf16 + (uint64_t)sp->first * K3_HIDDEN,
			state->row_share_device, sp->count, K3_HIDDEN) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
	K3RunnerRound(state, sp->stream, &(const K3TpRound){ state->row_share_device, state->fused_device,
		sp->share, 0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL });
	if ( sl->tap_slab && NormSkl2_lm_copy_rows_strided_pdl_bf16x8(blk, sp->rows, 1u, 0u, 1u,
			sp->stream, state->fused_device, sl->tap_slab + (uint64_t)sp->row_off * sl->tap_row_stride +
			(uint64_t)sl->tap_output[sp->layer] * K3_HIDDEN, sp->rows, K3_HIDDEN,
			sl->tap_row_stride) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
}

static void K3RowShardCompute(SparkK3ModelState *state, const K3ShardSpan *sp)
{
	K3LayerBuffers *b = sp->buffers;
	const void *sw = sp->base == 0u ? b->attnres_mlp_weight : b->attnres_next_weight;
	uint32_t src = (sp->layer / K3_ATTNRES_BLOCK_SIZE) + 2u;
	uint32_t set_p = sp->base == 0u && (sp->layer % K3_ATTNRES_BLOCK_SIZE) == 0u;
	if ( src > K3_ATTNRES_MAX_SOURCES )
		src = K3_ATTNRES_MAX_SOURCES;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t al = sw && LmIsAligned16(b->attnres_bank_bf16) && LmIsAligned16(b->attnres_partial_bf16);
	if ( al && LmIsAligned16(state->row_share_device) && LmIsAligned16(sw) )
	{
		if ( K3Skl2_k3_partial_add_attnres_slice_256(sp->count, 1u, 1u, 0u, 1u, sp->stream,
				b->attnres_bank_bf16, b->attnres_partial_bf16, state->row_share_device, sw, src,
				sp->rows, sp->first, sp->count, set_p, K3_HIDDEN, K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
			K3ModelFail(state);
		return;
	}
#endif
	if ( K3PartialRows(b, state->row_share_device, sp->first, sp->count, set_p, sp->stream) != LM_LAUNCH_OK ||
			K3AttnResRows(b, sw, src, sp->rows, sp->first, sp->count, state->row_share_device, sp->stream) != LM_LAUNCH_OK )
		K3ModelFail(state);
}

static void K3RunnerRowShard(SparkK3ModelState *state, K3ShardSpan *sp)
{
	uint32_t deg = state->tp_degree, share = (sp->rows + deg - 1u) / deg;
	uint32_t first = state->tp_rank * share < sp->rows ? state->tp_rank * share : sp->rows;
	uint32_t count = sp->rows - first < share ? sp->rows - first : share;
	K3LayerBuffers *b = sp->buffers;
	uint16_t *landing = share * deg == sp->rows ? b->hidden_bf16 : state->fused_device;
	if ( !state->row_share_device || sp->base > 1u || share * deg > state->fused_rows )
	{
		K3ModelFail(state);
		return;
	}
	sp->share = share;
	sp->first = first;
	sp->count = count;
	K3RunnerRound(state, sp->stream, &(const K3TpRound){ sp->local, state->row_share_device,
		share * deg, 0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_REDUCE_SCATTER_SUM_BF16, K3_RUNNER_STAGE_ALL });
	if ( count )
		K3RowShardCompute(state, sp);
	K3RunnerRound(state, sp->stream, &(const K3TpRound){ state->row_share_device, landing,
		share, 0u, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL });
	if ( landing != b->hidden_bf16 && SparkGpuMemcpyAsync(b->hidden_bf16, landing,
			(size_t)sp->rows * K3_HIDDEN * sizeof(uint16_t),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, sp->stream) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
	if ( sp->base == 1u )
		K3RowShardTap(state, sp);
}

static inline uint32_t K3IsShardPhase(uint32_t base)
{
	return base == K3_COLLECTIVE_MLA_QUERY || base == K3_COLLECTIVE_MLA_PARTIALS ||
		base == K3_COLLECTIVE_MLA_KEYS || base == K3_COLLECTIVE_MLA_MHA_QUERY ||
		base == K3_COLLECTIVE_MLA_MHA_PARTIALS || base == K3_COLLECTIVE_MLA_INDEX ||
		base == K3_COLLECTIVE_MLA_SELECTED;
}

static void K3CollMlaDown(
	SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t rows)
{
	uint32_t deg = b->kv_shard.degree, qs = K3_Q_LORA_RANK / deg;
	uint32_t ks = K3_MLA_KV_A_DIM / deg, stride = qs + ks;
	uint32_t al = LmIsAligned16(b->latent_bf16) &&
		!(((uintptr_t)state->fused_device | (uintptr_t)b->kv_slot_bf16) & 7u);
	uint32_t vec = !(qs & 7u) && !((ks | stride) & 3u) && al;
	uint32_t cols = vec ? (K3_Q_LORA_RANK >> 3u) + (K3_MLA_KV_A_DIM >> 2u)
		: (K3_Q_LORA_RANK + K3_MLA_KV_A_DIM);
	K3RunnerRound(state, stream, &(const K3TpRound){ b->latent_bf16, state->fused_device,
		rows, stride, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL });
	if ( K3Skl2_k3_runner_mla_down_rows_256((cols + 255u) / 256u, rows, 1u, 0u, 1u, stream,
			state->fused_device, b->latent_bf16, b->kv_slot_bf16, rows, qs, ks,
			K3_Q_LORA_RANK, K3_MLA_KV_A_DIM) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
}

static uint32_t K3CollTryExpert(
	SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t rows, uint32_t phase)
{
	uint32_t base = phase & ~(K3_COLLECTIVE_FINISH | K3_COLLECTIVE_BEGIN | K3_COLLECTIVE_ROWS);
	uint32_t stg = (K3PhaseStage(phase) == K3_RUNNER_STAGE_FINISH)
		? K3_RUNNER_STAGE_FINISH : K3_RUNNER_STAGE_BEGIN;
	if ( K3_EXPERT_CELLS(b) && base == 2u )
	{
		K3RunnerGatherLatent(state, b, stream, rows, stg | K3_GATHER_LOGITS);
		return 1u;
	}
	uint32_t deg = state->tp_degree;
	uint32_t pair_rs = state->dispatch.pair_active && K3_ROUTED_EXPERT_HIDDEN % deg == 0u &&
		(uint64_t)rows * K3_ROUTED_EXPERT_HIDDEN % (4u * deg) == 0u;
	if ( K3_EXPERT_CELLS(b) && base == 3u && pair_rs )
	{
		if ( stg != K3_RUNNER_STAGE_FINISH )
		{
			uint32_t sh = K3_ROUTED_EXPERT_HIDDEN / deg;
			uint64_t cap = (uint64_t)((state->dispatch.max_rows + deg - 1u) / deg) * K3_HIDDEN;
			if ( !state->row_share_device || (uint64_t)rows * sh > cap )
			{
				K3ModelFail(state);
				return 1u;
			}
			K3RunnerRound(state, stream, &(const K3TpRound){ b->latent_bf16, state->row_share_device,
				rows, K3_ROUTED_EXPERT_HIDDEN,
				SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_REDUCE_SCATTER_SUM_BF16, K3_RUNNER_STAGE_ALL });
			K3RunnerRound(state, stream, &(const K3TpRound){ state->row_share_device, b->latent_full_bf16,
				rows, sh, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, K3_RUNNER_STAGE_ALL });
		}
		return 1u;
	}
	if ( K3_EXPERT_CELLS(b) && base == 3u )
	{
		K3RunnerRound(state, stream, &(const K3TpRound){ b->latent_bf16, b->latent_full_bf16,
			rows, K3_ROUTED_EXPERT_HIDDEN, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, stg });
		return 1u;
	}
	if ( phase == 3u )
	{
		K3RunnerGatherLatent(state, b, stream, rows, K3_RUNNER_STAGE_ALL);
		return 1u;
	}
	return 0u;
}

static uint32_t K3CollGateUp(
	SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream, uint32_t rows)
{
	uint32_t ge = rows * K3_RUNNER_GATE_UP_WIDTH, ok = 1u;
	if ( K3Skl2_k3_runner_fused_pack_256(K3VecGrid2(ge, b->gate_up_bf16, state->fused_device),
			1u, 1u, 0u, 1u, stream, 0, 0, b->gate_up_bf16, b->gate_up_bf16, state->fused_device,
			rows, 2u, 1u, ge, K3_HIDDEN) != SPARK_GPU_SUCCESS )
		ok = 0u;
	SparkK3RunnerTpContext *ctx = K3RunnerTpAcquire(
		state, &(const K3TpAcquire){ rows, 0u, 2u, ge, b, state->fused_device, stream });
	(void)state->services->round(state->services->context, (void *)stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		K3_RUNNER_STAGE_ALL, SparkK3TpSequences(ge), 0u, state->fused_device, state->fused_device);
	if ( !ctx )
		return 0u;
	K3RunnerTpApply(ctx);
	return ok;
}

static uint32_t K3CollFinish(SparkK3ModelState *state, SparkGpuStream stream, uint32_t rows)
{
	SparkK3RunnerTpContext *pending = state->pending_tp;
	state->pending_tp = 0;
	uint16_t *f = pending ? pending->fused : state->fused_device;
	(void)state->services->round(state->services->context, (void *)stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		K3_RUNNER_STAGE_FINISH, rows, 0u, f, f);
	if ( !pending )
		return 0u;
	K3RunnerTpApply(pending);
	return 1u;
}

static const uint16_t *K3CollPackSend(
	SparkK3ModelState *state, K3LayerBuffers *b, SparkGpuStream stream,
	uint32_t rows, uint64_t layer_phase)
{
	uint32_t layer = (uint32_t)(layer_phase >> 32), phase = (uint32_t)layer_phase;
	uint32_t base = phase & ~(K3_COLLECTIVE_FINISH | K3_COLLECTIVE_BEGIN | K3_COLLECTIVE_ROWS);
	uint16_t *p0 = (K3_LAYER_KIND(layer) == LM_LAYER_RECURRENT) ? b->hidden_bf16 : b->attention_out_bf16;
	uint32_t seg = (base == 0u || layer == 0u) ? 1u : 2u, deg = state->tp_degree;
	uint32_t sf = base && seg == 2u && K3CanFuseRoutedUpShared(b, rows);
	b->fuse_shared_out = 0u;
	uint32_t pseg = sf ? 1u : seg;
	uint32_t pad_rs = (phase & K3_COLLECTIVE_ROWS) && ((rows + deg - 1u) / deg) * deg != rows;
	uint16_t *pri = base == 0u ? p0 : b->hidden_bf16;
	if ( !(base && pseg == 2u) && !pad_rs )
		return pri;
	uint16_t *sh_buf = (base && pseg == 2u) ? b->shared_out_bf16 : 0;
	if ( K3Skl2_k3_runner_fused_pack_256(K3VecGrid3(rows * K3_HIDDEN, pri, state->fused_device, sh_buf),
			1u, 1u, 0u, 1u, stream, p0, b->hidden_bf16, b->shared_out_bf16, b->gate_up_bf16,
			state->fused_device, rows, base, pseg, 0u, K3_HIDDEN) != SPARK_GPU_SUCCESS )
		K3ModelFail(state);
	return state->fused_device;
}

static uint32_t K3CollResidual(
	const SparkK3RunnerLane *lane, K3LayerBuffers *b, SparkGpuStream stream,
	uint32_t layer, uint32_t phase)
{
	SparkK3ModelState *state = lane->state;
	uint32_t rows = state->dispatch.pair_active ? state->dispatch.pair_rows[lane->index] : state->rows;
	uint32_t base = phase & ~(K3_COLLECTIVE_FINISH | K3_COLLECTIVE_BEGIN | K3_COLLECTIVE_ROWS);
	uint32_t stage = K3PhaseStage(phase), bnd = (layer % K3_ATTNRES_BLOCK_SIZE) == 0u;
	const uint16_t *send_buf = K3CollPackSend(state, b, stream, rows, ((uint64_t)layer << 32) | phase);
	if ( phase & K3_COLLECTIVE_ROWS )
	{
		uint32_t roff = (state->dispatch.pair_active && lane->index) ? state->dispatch.pair_rows[0] : 0u;
		K3ShardSpan sp = { b, send_buf, stream, rows, layer, base, roff, 0u, 0u, 0u };
		K3RunnerRowShard(state, &sp);
		return 1u;
	}
	uint16_t *recv_buf = (base == 0u && bnd) ? b->attnres_partial_bf16 : state->fused_device;
	SparkK3RunnerTpContext *ctx = K3RunnerTpAcquire(
		state, &(const K3TpAcquire){ rows, bnd, base, 0u, b, recv_buf, stream });
	if ( !ctx )
	{
		(void)state->services->round(state->services->context, (void *)stream,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, stage, rows, 0u, send_buf, recv_buf);
		return 0u;
	}
	uint32_t can_ep = stage == K3_RUNNER_STAGE_ALL && !(base == 0u && bnd) && !b->pending_partial_add;
	if ( can_ep && LmIsAligned16(b->attnres_partial_bf16) )
		SparkTpMeshArEpilogueArmAdd(stream, (uint64_t)rows * K3_HIDDEN, b->attnres_partial_bf16);
	(void)state->services->round(state->services->context, (void *)stream,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, stage, rows, 0u, send_buf, recv_buf);
	uint32_t ep_fused = SparkTpMeshArEpilogueConsumed();
	if ( stage != K3_RUNNER_STAGE_BEGIN )
	{
		if ( ep_fused )
			K3TpCtxRelease(ctx);
		else
			K3RunnerTpApply(ctx);
		return 1u;
	}
	uint32_t ok = state->pending_tp == 0;
	if ( state->pending_tp )
		K3TpCtxRelease(state->pending_tp);
	state->pending_tp = ctx;
	return ok;
}

static void K3RunnerLayerCollective(void *context, SparkDeviceQueue *stream_void, uint32_t layer, uint32_t phase)
{
	const SparkK3RunnerLane *lane = (const SparkK3RunnerLane *)context;
	SparkK3ModelState *state = lane->state;
	K3LayerBuffers *b = lane->index ? state->dispatch.pair_buffers : state->dispatch.buffers;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	uint32_t rows = state->dispatch.pair_active ? state->dispatch.pair_rows[lane->index] : state->rows;
	uint32_t base = phase & ~(K3_COLLECTIVE_FINISH | K3_COLLECTIVE_BEGIN | K3_COLLECTIVE_ROWS);
	if ( !b->tp_sharded )
		return;
	if ( K3IsShardPhase(base) )
	{
		K3RunnerShardExchange(state, b, stream, rows, phase);
		return;
	}
	if ( base == K3_COLLECTIVE_MLA_DOWN )
	{
		K3CollMlaDown(state, b, stream, rows);
		return;
	}
	if ( K3CollTryExpert(state, b, stream, rows, phase) )
		return;
	if ( !state->has_collective )
	{
		K3ModelFail(state);
		return;
	}
	if ( phase == 2u )
	{
		if ( !K3CollGateUp(state, b, stream, rows) )
			K3ModelFail(state);
		return;
	}
	if ( K3PhaseStage(phase) == K3_RUNNER_STAGE_FINISH )
	{
		if ( !K3CollFinish(state, stream, rows) )
			K3ModelFail(state);
		return;
	}
	if ( !K3CollResidual(lane, b, stream, layer, phase) )
		K3ModelFail(state);
}

#include "model-families/k3/source/k3_stage_open.h"

static SparkStatus K3BindHeadOffsets(SparkK3ModelState *st, SparkStageRunnerModelGeometry *geom)
{
	if ( st->owns_embedding && K3ModelEntry(st, "model.embed_tokens.weight",
				&geom->embed_offset, &geom->embed_bytes, &geom->embed_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( !st->owns_final_head )
		return SPARK_STATUS_OK;
	if ( K3ModelEntry(st, "model.norm.weight", &geom->head_norm_offset, &geom->head_norm_bytes, 0) != SPARK_STATUS_OK ||
			K3ModelEntry(st, "lm_head.weight", &geom->head_offset, &geom->head_bytes, &geom->head_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus K3BindSetupCollective(SparkK3ModelState *st)
{
	K3SliceState *ss = st->dispatch.slice_state;
	st->lanes[0] = (SparkK3RunnerLane){ st, 0u };
	st->lanes[1] = (SparkK3RunnerLane){ st, 1u };
	ss->layer_collective = K3RunnerLayerCollective;
	ss->fuse_shared_out = 1u;
	ss->collective_context = &st->lanes[0];
	ss->collective_pair_context = &st->lanes[1];
	if ( st->tp_degree > 1u &&
			(SparkGpuStreamCreateWithFlags(&st->pair_stream[0], SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
			 SparkGpuStreamCreateWithFlags(&st->pair_stream[1], SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
			 SparkGpuEventCreateWithFlags(&st->pair_fence, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS) )
	{
		fprintf(stderr, "sparkpipe_k3: the pair stream could not be created\n");
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	ss->pair_stream_a = st->pair_stream[0];
	ss->pair_stream_b = st->pair_stream[1];
	ss->pair_fence = st->pair_fence;
	ss->lazy_context = st;
	ss->lazy_acquire = K3ModelLazyAcquire;
	ss->lazy_release = K3ModelLazyRelease;
	if ( st->layer_collective_override )
	{
		ss->layer_collective = st->layer_collective_override;
		ss->collective_context = st->layer_collective_context;
		ss->collective_pair_context = 0;
		ss->fuse_shared_out = 0u;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus K3BindAllocScratch(SparkK3ModelState *st)
{
	uint32_t max_rows = st->dispatch.max_rows, deg = st->tp_degree;
	if ( st->has_collective )
	{
		st->fused_rows = (st->dispatch.attention_rows + deg - 1u) / deg * deg;
		uint64_t fb = (uint64_t)SparkK3TpSequences((uint64_t)st->fused_rows * st->dispatch.widths.fused) * K3_HIDDEN * 2u;
		uint64_t sb = (uint64_t)((max_rows + deg - 1u) / deg) * K3_HIDDEN * 2u;
		if ( K3GpuMalloc(&st->fused_device, fb) != SPARK_GPU_SUCCESS ||
				SparkGpuMemset(st->fused_device, 0, fb) != SPARK_GPU_SUCCESS )
		{
			st->fused_device = 0;
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		if ( K3GpuMalloc(&st->row_share_device, sb) != SPARK_GPU_SUCCESS ||
				SparkGpuMemset(st->row_share_device, 0, sb) != SPARK_GPU_SUCCESS )
		{
			st->row_share_device = 0;
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	}
	uint64_t r4 = 4ULL * max_rows * K3_TOP_K, g4 = 4ULL * (K3_EXPERTS + 1u);
	uint64_t snap = st->dispatch.replay_rows
		? LmDeltaRuleSnapshotBytes(st->dispatch.kda_rank_heads, K3_KDA_KEY_DIM, K3_KDA_VALUE_DIM) : 0u;
	void *const dsts[10] = { &st->route_expert, &st->route_packed_row, &st->route_source_token,
		&st->route_weight, &st->group_row_offset, &st->group_tile_prefix_w1,
		&st->group_tile_prefix_w2, &st->dense_row_offset, &st->dense_tile_prefix, &st->kda_snapshots };
	const uint64_t sz[10] = { r4, r4, r4, r4, g4, g4, g4, 8u, 8u, snap };
	for ( uint32_t i = 0u; i < 10u; ++i )
		if ( sz[i] && K3GpuMalloc(dsts[i], sz[i]) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus K3ModelBind(void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geom)
{
	SparkK3ModelState *st = model;
	st->dispatch.streamed_prefill = st->streamed_config.node_rows != 0u;
	if ( SparkK3DispatchBindWeights(
				&st->dispatch, &st->module.pack, st->module.bound, st->module.bound_count, lazy_pack) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( K3ModelExpertOffsets(st) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( K3ModelIndexer(st) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	SparkStatus s = K3BindHeadOffsets(st, geom);
	if ( s != SPARK_STATUS_OK )
		return s;
	st->dispatch.buffers->tp_sharded = st->tp_degree > 1u;
	st->dispatch.buffers->tp_rank = st->tp_rank;
	geom->lease_tensor_base = st->dispatch.buffers->routed_down_rows % K3_LAYER_TILE_N != 0u;
	s = K3BindSetupCollective(st);
	if ( s == SPARK_STATUS_OK )
		s = K3BindAllocScratch(st);
	if ( s != SPARK_STATUS_OK )
		return s;
	st->lazy_pack = lazy_pack;
	return (st->streamed_config.node_rows && !st->streamed_config.expert_pool_cap_bytes)
		? K3ModelCreateStreamed(st) : SPARK_STATUS_OK;
}

static SparkStatus K3ModelRebind(void *model, SparkWeightdLazyPack *lazy_pack)
{
	SparkK3ModelState *st = model;
	if ( !st || !lazy_pack || st->streamed )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkK3DispatchBindWeights(
				&st->dispatch, &st->module.pack, st->module.bound, st->module.bound_count, lazy_pack) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st->lazy_pack = lazy_pack;
	return SPARK_STATUS_OK;
}

static uint32_t K3StepBindTree(SparkK3ModelState *st, const SparkStageRunnerStep *step)
{
	K3LayerBuffers *b = st->dispatch.buffers_host;
	const SparkStageRunnerStep z = { 0 }, *t = step->tree ? step : &z;
	b->slots = t->slots;
	b->fork_positions = t->fork_positions;
	b->slot_offsets = t->slot_offsets;
	b->parent_rows = t->parent_rows;
	b->state_loads = t->state_loads;
	b->state_saves = t->state_saves;
	b->kda_snapshots = step->tree ? st->kda_snapshots : 0;
	b->normed_ready = b->defer_partial_add = 0u;
	b->pending_partial_add = 0;
	K3TpStepReset(st);
	uint32_t gf = 0u;
	if ( step->gather_context && step->host_positions && step->rows )
	{
		gf = step->host_positions[0];
		for ( uint32_t r = 1u; r < step->rows; ++r )
			if ( step->host_positions[r] < gf )
				gf = step->host_positions[r];
	}
	return gf;
}

static SparkStatus K3ModelStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream_void)
{
	SparkK3ModelState *st = model;
	SparkGpuStream gs = (SparkGpuStream)stream_void;
	if ( CudaStageCheckTreeBeginC(step, true, st->kda_snapshots) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	uint32_t gf = K3StepBindTree(st, step);
	uint32_t pair = step->last_rows_only && step->sequences == 1u &&
		step->rows >= 2u * K3_RUNNER_PAIR_MIN_ROWS && st->has_collective && st->deferred;
	SparkK3StepInput in = {
		.hidden_in = step->hidden_bf16, .positions = step->positions, .context_length = step->context_length,
		.sequence_of_row = step->sequence_of_row, .sequence_row_begin = step->sequence_row_begin,
		.sequence_row_indices = step->sequence_row_indices, .kda_state_index = step->recurrent_index,
		.gather_sequence = step->gather_sequence, .gather_context = step->gather_context, .gather_first = gf,
		.route_expert = st->route_expert, .route_fault = step->route_fault, .route_packed_row = st->route_packed_row,
		.route_source_token = st->route_source_token, .route_weight = st->route_weight,
		.group_row_offset = st->group_row_offset, .group_tile_prefix_w1 = st->group_tile_prefix_w1,
		.group_tile_prefix_w2 = st->group_tile_prefix_w2, .dense_row_offset = st->dense_row_offset,
		.dense_tile_prefix = st->dense_tile_prefix,
		.pair_rows = pair ? K3RunnerPairRows(step->rows, st->tp_degree, st->dispatch.attention_rows) : 0u,
		.prefill_wave = step->last_rows_only && step->commit
	};
	st->rows = step->rows;
	st->head_last_rows = step->last_rows_only;
	LmDenseRowOffsetsLaunch(st->dense_row_offset, step->rows, gs);
	int32_t s = SparkK3DispatchStep(&st->dispatch, &in, step->rows, step->sequences, step->commit,
		step->rows * K3_TOP_K, K3StepContext(st, step, gs), step->multiprocessors, gs);
	if ( s == SPARK_K3_DISPATCH_ERR_CAPACITY )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( s != SPARK_K3_DISPATCH_OK )
	{
		fprintf(stderr, "sparkpipe_k3: slice dispatch failed %d\n", s);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( st->tp_context_overflow )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static const SparkStageRunnerModelInterface spark_k3_stage_model = {
	SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, "sparkpipe_k3",
	SPARK_K3_SERVING_INDEXER != 0 ? "kimi-k3.1-pro" : "kimi-k3", "mxfp4",
	K3ModelOpen, K3ModelManifestCheck, K3ModelBind, K3ModelClose, K3ModelStep, K3ModelSideband, K3ModelAttachKv,
	K3ModelRecurrentCopy, K3ModelResetSlot, K3ModelProbeBuffers, K3ModelReport, K3ModelGraphKey, 0, K3ModelKeepRows,
	K3ModelTapPlan, 0, K3ModelCheck, K3ModelStreamedPrefill, 0, 0, 0, 0, 0, 0u, 0u, K3ModelRebind, 0
};
