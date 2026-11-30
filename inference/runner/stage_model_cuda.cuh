#pragma once

#include <atomic>
#include <type_traits>

#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_weightd_cxx.h"

template<size_t N>
static inline SparkStatus CudaStagePackValues(const SparkNamedPack *pack, const CudaStagePackValue (&values)[N])
{
	return CudaStagePackValuesN(pack, values, N);
}

template<size_t N>
static inline SparkStatus CudaStagePackExpect(const char *tag, const SparkNamedPack *pack, const CudaStagePackCheck (&checks)[N])
{
	return CudaStagePackExpectN(tag, pack, checks, N);
}

static inline SparkStatus CudaStageCheckTreeBegin(const SparkStageRunnerStep *step, bool needs_recurrent = false, const void *snapshots = 0)
{
	return CudaStageCheckTreeBeginC(step, needs_recurrent, snapshots);
}

static inline SparkStatus CudaStageTapPlanApply(const char *tag, const char *detail, const SparkStageRunnerTapPlan *plan, int16_t *tap_output,
	uint32_t layers, uint16_t **tap_slab, uint64_t *tap_stride, uint32_t *has_output = 0)
{
	return CudaStageTapPlanApplyC(tag, detail, plan, tap_output, layers, tap_slab, tap_stride, has_output);
}

template<class Routes, class State>
static inline Routes CudaStageBuildExpertRoutes(const State *state, uint32_t rows, uint32_t top_k, uint32_t local_experts, uint32_t sms)
{
	Routes routes;
	routes.group_row_offset = state->group_row_offset;
	routes.route_source_token = state->route_source_token;
	routes.tile_prefix_up = state->tile_prefix_up;
	routes.tile_prefix_down = state->tile_prefix_down;
	routes.rows = rows;
	routes.routes = rows * top_k;
	routes.top_k = top_k;
	routes.local_experts = local_experts;
	routes.multiprocessors = sms;
	return routes;
}

template<class OnRun>
static inline bool CudaStageScanPrefillRuns(const SparkStageRunnerStep *step, uint32_t max_seqs, uint32_t *count_out, OnRun on_run)
{
	struct Box { OnRun *fn; static void Call(void *c, uint32_t s, uint32_t sid, uint32_t r0, uint32_t cnt, uint32_t old_ctx) { (*((Box *)c)->fn)(s, sid, r0, cnt, old_ctx); } } box = { &on_run };
	return CudaStageScanPrefillRunsC(step, max_seqs, count_out, Box::Call, &box);
}

template<class Entry>
static inline SparkStatus CudaStageExpertManifestCheck(const char *tag, const struct SparkWeightdManifest *manifest, const Entry *entries,
	uint32_t entry_count, uint32_t kind_up, uint32_t kind_down)
{
	uint64_t covered = 0u;
	for ( uint32_t index = 0u; index < entry_count; ++index )
	{
		const Entry *entry = &entries[index];
		if ( entry->tensor_kind != kind_up && entry->tensor_kind != kind_down )
			continue;
		const SparkStatus status = SparkExpertPlanesCovered(manifest, entry->tensor_kind, entry->layer_index, entry->weight_codec,
			entry->scale_encoding, entry->group_count, entry->payload_offset, entry->payload_bytes, entry->scale_offset, entry->scale_bytes, &covered);
		if ( status != SPARK_STATUS_OK )
		{
			fprintf(stderr, "%s: the .experts manifest does not cover kind %u layer %u of the pack\n", tag, entry->tensor_kind, entry->layer_index);
			return status;
		}
	}
	if ( covered != manifest->range_count )
	{
		fprintf(stderr, "%s: the .experts manifest holds %u ranges, the pack's experts cover %llu\n", tag, manifest->range_count,
			(unsigned long long)covered);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

template<size_t N>
static inline uint32_t CudaStageReportOut(CudaStageReportField *out, const CudaStageReportField (&fields)[N])
{
	return CudaStageReportOutN(out, fields, N);
}

template<size_t N>
static inline uint64_t CudaStagePlace(const CudaStageSlice (&slices)[N], uint8_t *base)
{
	return CudaStagePlaceN(slices, N, base);
}

template<class Kv, uint32_t THREADS>
static inline void CudaStageKeepMoveViews(const CudaStageState *state, const LmKvShardView *views, uint32_t count, uint32_t slot_elements,
	uint32_t rows, const SparkStageRunnerStep *step, const uint32_t *kept, SparkGpuStream stream, bool track_row_state = true)
{
	(void)THREADS;
	CudaStageKeepMoveViewsC(Kv::kPageSlots, Kv::kPageBytes, Kv::kSlotBytes, state, views, count, slot_elements, rows, step, kept, stream, track_row_state);
}

template<auto... M>
struct CudaStageFields
{
	static constexpr uint32_t kCount = (uint32_t)sizeof...(M);
	template<class S> static void Copy(S *to, const S *from) { (void)to; (void)from; ((to->*M = from->*M), ...); }
	template<class S> static void Mark(const S *from, uint64_t *base)
	{
		static_assert(sizeof...(M) <= CUDA_STAGE_MAX_COUNTERS, "a lane folds at most four counters");
		uint32_t index = 0u; (void)from; (void)base; (void)index;
		((base[index++] = from->*M), ...);
	}
	template<class S> static void Fold(S *to, const S *from, uint64_t *base)
	{
		static_assert(sizeof...(M) <= CUDA_STAGE_MAX_COUNTERS, "a lane folds at most four counters");
		uint32_t index = 0u; (void)to; (void)from; (void)base; (void)index;
		((to->*M += from->*M - base[index], base[index] = from->*M, ++index), ...);
	}
};

struct CudaStageContextShard
{
	template<class S> static SparkStatus Of(const S *state, const SparkStageRunnerKv *kv, SparkKvShard *shard) { (void)state; *shard = kv->context_shard; return SPARK_STATUS_OK; }
};

template<class Geometry, auto Views, uint32_t POOL, uint32_t LAYERS, uint32_t FIRST = 0u, uint64_t OFFSET = 0u, class Shard = CudaStageContextShard>
struct CudaStageKvViews
{
	static_assert(POOL < 2u, "a stage binds the first or the second KV pool");
	static constexpr uint32_t kPool = POOL;
	static constexpr uint32_t kLayers = LAYERS;
	static constexpr uint64_t kPageBytes = Geometry::kPageBytes;
	template<class S>
	static SparkStatus Attach(S *state, const SparkStageRunnerKv *kv)
	{
		uint8_t *pool = POOL == 0u ? kv->pool : kv->second_pool;
		const uint64_t stride = POOL == 0u ? kv->layer_stride_bytes : kv->second_layer_stride_bytes;
		SparkKvShard shard;
		if ( Shard::Of(state, kv, &shard) != SPARK_STATUS_OK )
			return SPARK_STATUS_INVALID_ARGUMENT;
		for ( uint32_t layer = 0u; layer < LAYERS; ++layer )
			if ( LmKvShardViewInitialize<Geometry>(&(state->*Views)[FIRST + layer], pool + (uint64_t)layer * stride + OFFSET, kv->page_table,
				kv->page_table_stride, kv->sequence_count, kv->pool_page_count, state->kv_error, shard) != 0 )
				return SPARK_STATUS_INVALID_ARGUMENT;
		return SPARK_STATUS_OK;
	}
};

template<class... V>
struct CudaStageKv
{
	static constexpr bool Uses(uint32_t pool) { return ((V::kPool == pool) || ...); }
	static constexpr uint32_t Layers(uint32_t pool) { uint32_t l = 0u; ((l = V::kPool == pool && V::kLayers > l ? V::kLayers : l), ...); return l; }
	static constexpr uint64_t PageBytes(uint32_t pool) { uint64_t b = 0u; ((b = V::kPool == pool && b == 0u ? V::kPageBytes : b), ...); return b; }
	static constexpr bool Consistent(void) { return (((V::kPool != 0u || V::kPageBytes == PageBytes(0u)) && (V::kPool != 1u || V::kPageBytes == PageBytes(1u))) && ...); }
	static_assert(sizeof...(V) == 0u || (Uses(0u) && Consistent()), "a stage's KV views fill the first pool and agree on each pool's page");
	static void Geometry(SparkStageRunnerModelGeometry *geometry)
	{
		geometry->kv_layer_count = Layers(0u);
		geometry->kv_layer_page_bytes = PageBytes(0u);
		geometry->kv_second_layer_count = Layers(1u);
		geometry->kv_second_layer_page_bytes = PageBytes(1u);
	}
	template<class S>
	static SparkStatus Attach(const char *tag, S *state, const SparkStageRunnerKv *kv)
	{
		SparkStatus status = SPARK_STATUS_OK;
		if ( kv == 0 || kv->layer_count != Layers(0u) || kv->layer_page_bytes != PageBytes(0u) || kv->sequence_count > state->slots ||
			(Uses(1u) && (kv->second_pool == 0 || kv->second_layer_count != Layers(1u) || kv->second_layer_page_bytes != PageBytes(1u))) )
		{
			if ( kv != 0 )
				fprintf(stderr, "%s: KV attach refused: %u+%u layers of %llu+%llu-byte pages for %u sequences; the stage holds %u+%u of %llu+%llu for %u\n",
					tag, kv->layer_count, kv->second_layer_count, (unsigned long long)kv->layer_page_bytes,
					(unsigned long long)kv->second_layer_page_bytes, kv->sequence_count, Layers(0u), Layers(1u), (unsigned long long)PageBytes(0u),
					(unsigned long long)PageBytes(1u), state->slots);
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		((status = status == SPARK_STATUS_OK ? V::Attach(state, kv) : status), ...);
		if ( status != SPARK_STATUS_OK )
			SPARK_FAIL(status);
		state->kv_attached = 1u;
		return SPARK_STATUS_OK;
	}
};

template<class F>
struct CudaStage
{
	static constexpr bool kLanes = false, kKeepRows = false, kTapPlan = false, kGraphKey = false, kCheck = false, kWaves = false;
	static constexpr uint32_t kChunkRows = 0u;
	static constexpr SparkStatus kLaneRefusal = SPARK_STATUS_UNSUPPORTED;
	using Kv = CudaStageKv<>;
	using LaneShared = CudaStageFields<>;
	using LaneCounters = CudaStageFields<>;

	static const char *WeightdRevision(void) { return "official"; }
	template<class S> static const auto &LayerOf(S *state, uint32_t index) { return state->layers[index]; }
	template<class S, class Frame>
	static SparkStatus Begin(S *state, const SparkStageRunnerStep *step, void *stream, Frame *frame)
	{
		if ( step->rows == 0u || step->rows > state->max_rows || step->sequences > state->slots )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		frame->step = step; frame->stream = (SparkGpuStream)stream;
		return SPARK_STATUS_OK;
	}
	template<class S, class Frame> static SparkStatus Check(S *state, const Frame &frame) { (void)state; (void)frame; return CudaStageLaunched(); }
	template<class S, class Frame> static SparkStatus LayerDone(S *state, const Frame &frame, uint32_t index) { (void)frame; CudaStageLayerDone(state, index); return SPARK_STATUS_OK; }
	static uint32_t Accepts(const SparkStageRunnerConfiguration *configuration) { (void)configuration; return 1u; }
	template<class S> static SparkStatus Prepare(S *state, const SparkStageRunnerConfiguration *configuration) { (void)state; (void)configuration; return SPARK_STATUS_OK; }
	template<class S> static SparkStatus Shape(S *state) { (void)state; return SPARK_STATUS_OK; }
	template<class S>
	static SparkStatus Size(S *state)
	{
		const SparkStatus status = F::Shape(state);
		if ( status != SPARK_STATUS_OK ) return status;
		state->arena_bytes = F::Plan(state, 0, 0u);
		state->lane_bytes = F::kLanes ? F::Plan(state, 0, 1u) : 0u;
		return SPARK_STATUS_OK;
	}
	template<class S> static SparkStatus GlobalTensors(S *state, CudaStageTensors *tensors) { (void)state; (void)tensors; return SPARK_STATUS_OK; }
	template<class S> static SparkStatus LayerBound(S *state, uint32_t index) { (void)state; (void)index; return SPARK_STATUS_OK; }
	static SparkStatus BindRefusal(SparkStatus status) { (void)status; return SPARK_STATUS_PARSE_ERROR; }
	template<class S> static SparkStatus Arrange(S *state) { (void)state; return SPARK_STATUS_OK; }
	template<class S> static SparkStatus Upload(S *state) { (void)state; return SPARK_STATUS_OK; }
	template<class S> static void Release(S *state) { (void)state; }
	template<class S> static uint32_t RecurrentParts(const S *state, CudaStageRecurrent *parts) { (void)state; (void)parts; return 0u; }
	template<class S> static uint64_t RecurrentBytes(const S *state) { CudaStageRecurrent p[CUDA_STAGE_MAX_RECURRENT]; return CudaStageRecurrentBytes(p, F::RecurrentParts(state, p)); }
	template<class S> static uint32_t LaneReady(const S *state) { return state->lane_arena != 0 ? 1u : 0u; }
	template<class S> static SparkStatus LaneAdmit(S *state, const SparkStageRunnerStep *step) { (void)state; return step->commit == 0u ? SPARK_STATUS_UNSUPPORTED : SPARK_STATUS_OK; }
	template<class S>
	static SparkStatus LaneScratch(S *copy, const S *state, uint32_t lane)
	{
		if ( F::Plan(copy, (uint8_t *)state->lane_arena, lane) != state->lane_bytes ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		F::LaneShared::Copy(copy, state);
		return SPARK_STATUS_OK;
	}
	template<class S>
	static void LaneFold(S *state)
	{
		for ( uint32_t lane = 0u; lane < SPARK_STAGE_RUNNER_LANES; ++lane )
		{
			const S *copy = (const S *)state->lane_states[lane];
			if ( state->lane_bound[lane] == 0u || copy == 0 ) continue;
			F::LaneCounters::Fold(state, copy, state->lane_base[lane]);
		}
	}
	template<class S>
	static SparkStatus BindTensors(S *state, SparkWeightdLazyPack *lazy_pack, const char *prefix, const CudaStageTensors *tensors)
	{
		return CudaStageBindTensorsC(F::Tag(), &state->pack, lazy_pack, prefix, tensors);
	}
	template<class S>
	static SparkStatus HeadRanges(S *state, SparkStageRunnerModelGeometry *geometry, bool tied, bool prenormed)
	{
		return CudaStageHeadRangesC(F::Tag(), &state->pack, geometry, tied, prenormed);
	}
	template<class S>
	static SparkStatus HeadCheck(S *state, SparkStageRunnerModelGeometry *geometry, bool tied, bool prenormed, bool check_vocab_rows)
	{
		return CudaStageHeadCheckC(F::Tag(), &state->pack, state->tp_degree, F::kVocab, F::kHidden, geometry, tied, prenormed, check_vocab_rows);
	}
	template<class S>
	static SparkStatus Configure(S *state, const SparkStageRunnerConfiguration *configuration, SparkStageRunnerModelGeometry *geometry)
	{
		SparkStatus status = F::Prepare(state, configuration);
		if ( status != SPARK_STATUS_OK ) return status;
		status = SparkNamedPackOpen(configuration->rank_pack_path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, F::kPackAlignment, &state->pack);
		if ( status != SPARK_STATUS_OK ) return status;
		state->pack_open = 1u;
		status = F::Config(state, configuration);
		if ( status == SPARK_STATUS_OK ) status = F::Size(state);
		if ( status != SPARK_STATUS_OK ) return status;
		if ( state->arena_bytes + state->lane_bytes > configuration->state_budget_bytes )
		{
			fprintf(stderr, "%s: rank state %llu bytes (%llu for the second prefill lane) is over the %llu-byte budget (rows %u, slots %u)\n", F::Tag(),
				(unsigned long long)(state->arena_bytes + state->lane_bytes), (unsigned long long)state->lane_bytes,
				(unsigned long long)configuration->state_budget_bytes, state->max_rows, state->slots);
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		geometry->hidden = F::kHidden; geometry->vocab = F::kVocab; geometry->total_layers = F::kLayers; geometry->layer_count = F::kLayers;
		geometry->rms_epsilon = F::kEpsilon; geometry->pack_bytes = state->pack.file_bytes;
		F::Kv::Geometry(geometry);
		geometry->kv_shard.degree = state->tp_degree; geometry->kv_shard.rank = state->tp_rank; geometry->kv_shard.grain = 1u;
		geometry->recurrent_bytes = F::RecurrentBytes(state); geometry->head_norm_f32 = 1u;
		return F::Head(state, geometry);
	}
	template<class S>
	static SparkStatus Allocate(S *state)
	{
		SparkStatus status = F::Arrange(state);
		if ( status != SPARK_STATUS_OK ) return status;
		if ( SparkGpuMalloc(&state->arena, state->arena_bytes) != SPARK_GPU_SUCCESS )
		{
			state->arena = 0;
			fprintf(stderr, "%s: the %llu-byte rank state could not be allocated\n", F::Tag(), (unsigned long long)state->arena_bytes);
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		if ( SparkGpuMemset(state->arena, 0, state->arena_bytes) != SPARK_GPU_SUCCESS || F::Plan(state, (uint8_t *)state->arena, 0u) != state->arena_bytes )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		if constexpr ( F::kLanes )
		{
			if ( SparkGpuMalloc(&state->lane_arena, state->lane_bytes) != SPARK_GPU_SUCCESS )
			{
				state->lane_arena = 0;
				fprintf(stderr, "%s: the %llu-byte second lane state could not be allocated\n", F::Tag(), (unsigned long long)state->lane_bytes);
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			}
			if ( SparkGpuMemset(state->lane_arena, 0, state->lane_bytes) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			for ( uint32_t lane = 0u; lane < SPARK_STAGE_RUNNER_LANES; ++lane )
				if ( (state->lane_states[lane] = calloc(1u, sizeof(S))) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		return F::Upload(state);
	}
	static SparkStatus Open(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
	{
		using State = typename F::State;
		const SparkStageRunnerConfiguration *configuration = request->configuration;
		State *state;
		if ( F::Accepts(configuration) == 0u || configuration->stage_count != 1u || configuration->tp_degree != F::kTpDegree ||
			configuration->max_input_row_count == 0u || configuration->state_budget_bytes == 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		state = (State *)calloc(1u, sizeof(*state));
		if ( state == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		*model = state;
		state->services = request->services; state->tp_degree = configuration->tp_degree; state->tp_rank = configuration->tp_rank;
		state->max_rows = configuration->max_input_row_count;
		state->slots = configuration->resident_sequence_capacity > configuration->max_active_sequence_count ? configuration->resident_sequence_capacity : configuration->max_active_sequence_count;
		memset(geometry, 0, sizeof(*geometry));
		return F::Configure(state, configuration, geometry);
	}
	static SparkStatus ManifestCheck(void *model, const struct SparkWeightdManifest *manifest) { (void)model; return CudaStageDenseManifestCheck(F::Tag(), manifest); }
	static SparkStatus Bind(void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geometry)
	{
		using State = typename F::State;
		State *state = (State *)model;
		CudaStageTensors tensors; char prefix[32]; SparkStatus status; (void)geometry;
		memset(&tensors, 0, sizeof(tensors));
		status = F::GlobalTensors(state, &tensors);
		if ( status == SPARK_STATUS_OK ) status = F::BindTensors(state, lazy_pack, "", &tensors);
		if ( status != SPARK_STATUS_OK ) return F::BindRefusal(status);
		for ( uint32_t index = 0u; index < F::kLayers; ++index )
		{
			memset(&tensors, 0, sizeof(tensors));
			snprintf(prefix, sizeof(prefix), "layers.%u.", index);
			status = F::LayerTensors(state, index, &tensors);
			if ( status == SPARK_STATUS_OK ) status = F::BindTensors(state, lazy_pack, prefix, &tensors);
			if ( status != SPARK_STATUS_OK ) return F::BindRefusal(status);
			status = F::LayerBound(state, index);
			if ( status != SPARK_STATUS_OK ) return status;
		}
		return F::Allocate(state);
	}
	static void Close(void *model)
	{
		using State = typename F::State;
		State *state = (State *)model;
		if ( state == 0 ) return;
		F::Release(state);
		if ( state->arena != 0 ) (void)SparkGpuFree(state->arena);
		if ( state->lane_arena != 0 ) (void)SparkGpuFree(state->lane_arena);
		for ( uint32_t lane = 0u; lane < SPARK_STAGE_RUNNER_LANES; ++lane ) free(state->lane_states[lane]);
		if constexpr ( std::is_base_of<CudaStagePackState, State>::value )
			if ( state->pack_open != 0u ) SparkNamedPackClose(&state->pack);
		free(state);
	}
	static SparkStatus Step(void *model, const SparkStageRunnerStep *step, void *stream) { return F::Schedule::Step((typename F::State *)model, step, stream); }
	static SparkStatus StepBegin(void *model, const SparkStageRunnerStep *step, void *frame, void *queue) { return F::Schedule::Begin((typename F::State *)model, step, queue, (typename F::Frame *)frame); }
	static SparkStatus StepLayer(void *model, void *frame, uint32_t index, void *queue) { (void)queue; return F::Schedule::Layer((typename F::State *)model, *(typename F::Frame *)frame, index); }
	static SparkStatus StepEnd(void *model, void *frame, SparkStatus status, void *queue) { (void)queue; return F::Schedule::End((typename F::State *)model, *(typename F::Frame *)frame, status); }
	static SparkStatus StepWave(void *model, void *frame, void *queue, uint32_t *more) { (void)queue; return F::Schedule::Wave((typename F::State *)model, *(typename F::Frame *)frame, more); }
	static SparkStatus StepWaveEnd(void *model, void *frame, void *queue) { (void)queue; return F::Schedule::WaveEnd((typename F::State *)model, *(typename F::Frame *)frame); }
	static SparkStatus Sideband(void *model, uint32_t to_buffer, const void *hidden, void *buffer, uint64_t bytes, uint32_t rows, void *stream) { return SparkGpuStageUnsupportedSideband(model, to_buffer, hidden, buffer, bytes, rows, stream); }
	static SparkStatus AttachKv(void *model, const SparkStageRunnerKv *kv) { return F::Kv::Attach(F::Tag(), (typename F::State *)model, kv); }
	static SparkStatus RecurrentCopy(void *model, uint32_t to_buffer, uint32_t slot, void *buffer, uint64_t bytes, void *stream)
	{
		const typename F::State *state = (const typename F::State *)model;
		CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT];
		return CudaStageRecurrentCopy(F::Tag(), parts, F::RecurrentParts(state, parts), state->slots, to_buffer, slot, buffer, bytes, stream);
	}
	static SparkStatus ResetSlot(void *model, uint32_t slot, void *stream)
	{
		const typename F::State *state = (const typename F::State *)model;
		CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT];
		return CudaStageRecurrentReset(parts, F::RecurrentParts(state, parts), state->slots, slot, stream);
	}
	static const void *ProbeBuffers(void *model) { return model; }
	static void Report(void *model, uint32_t rank)
	{
		typename F::State *state = (typename F::State *)model;
		CudaStageReportField fields[CUDA_STAGE_MAX_REPORT];
		F::LaneFold(state);
		CudaStageReport(F::ReportTag(), rank, fields, F::ReportFields(state, fields));
	}
	static SparkStatus Lane(void *model, uint32_t lane, const SparkStageRunnerStep *step, const SparkStageRunnerServices *services, void **lane_model)
	{
		using State = typename F::State;
		State *state = (State *)model, *copy;
		SparkStatus status;
		if ( lane >= SPARK_STAGE_RUNNER_LANES || step == 0 || services == 0 || lane_model == 0 || state->lane_states[lane] == 0 || F::LaneReady(state) == 0u )
			SPARK_FAIL(F::kLaneRefusal);
		status = F::LaneAdmit(state, step);
		if ( status != SPARK_STATUS_OK ) return status;
		F::LaneFold(state);
		copy = (State *)state->lane_states[lane];
		memcpy(copy, state, sizeof(*copy));
		copy->services = services;
		if ( lane != 0u ) { status = F::LaneScratch(copy, state, lane); if ( status != SPARK_STATUS_OK ) return status; }
		state->lane_bound[lane] = 1u;
		F::LaneCounters::Mark(copy, state->lane_base[lane]);
		*lane_model = copy;
		return SPARK_STATUS_OK;
	}
	static uint32_t (*GraphKeyEntry(void))(void *, const SparkStageRunnerStep *) { if constexpr ( F::kGraphKey ) return F::GraphKey; else return 0; }
	static SparkStatus (*LaneEntry(void))(void *, uint32_t, const SparkStageRunnerStep *, const SparkStageRunnerServices *, void **) { if constexpr ( F::kLanes ) return F::Lane; else return 0; }
	static SparkStatus (*KeepRowsEntry(void))(void *, const SparkStageRunnerStep *, const uint32_t *, void *) { if constexpr ( F::kKeepRows ) return F::KeepRows; else return 0; }
	static SparkStatus (*TapPlanEntry(void))(void *, const SparkStageRunnerTapPlan *) { if constexpr ( F::kTapPlan ) return F::TapPlan; else return 0; }
	static SparkStatus (*CheckEntry(void))(void *) { if constexpr ( F::kCheck ) return F::CheckErrors; else return 0; }
	static SparkStatus (*WaveEntry(void))(void *, void *, void *, uint32_t *) { if constexpr ( F::kWaves ) return StepWave; else return 0; }
	static SparkStatus (*WaveEndEntry(void))(void *, void *, void *) { if constexpr ( F::kWaves ) return StepWaveEnd; else return 0; }
	static const SparkStageRunnerModelInterface *Interface(void)
	{
		static const SparkStageRunnerModelInterface interface_table =
		{
			SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, F::Tag(), F::WeightdModel(), F::WeightdRevision(),
			F::Open, F::ManifestCheck, F::Bind, F::Close, F::Step, F::Sideband, F::AttachKv,
			F::RecurrentCopy, F::ResetSlot, F::ProbeBuffers, F::Report,
			GraphKeyEntry(), LaneEntry(), KeepRowsEntry(), TapPlanEntry(), 0, CheckEntry(), 0,
			F::StepBegin, WaveEntry(), F::StepLayer, WaveEndEntry(), F::StepEnd,
			(uint32_t)sizeof(typename F::Frame), F::kChunkRows
		};
		return &interface_table;
	}
};
