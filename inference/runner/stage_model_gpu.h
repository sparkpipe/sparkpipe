#pragma once

#include <pthread.h>

#include "inference/runner/stage_model_gpu_pack.h"
#include "sparkpipe/spark_gpu.h"
#include "inference/kernels/dense_rows.h"

#define CUDA_STAGE_DEFINE_OPEN(PREFIX, OPEN_FN, KV_COUNT, INIT_FN, CFG) \
	static CudaStageKvViewDesc PREFIX##_kv[KV_COUNT]; \
	static SparkGpuStageSpec PREFIX##_spec; \
	static pthread_once_t PREFIX##_once = PTHREAD_ONCE_INIT; \
	static void PREFIX##InitOnce(void) { (INIT_FN)(PREFIX##_kv, &PREFIX##_spec, &(CFG)); } \
	static SparkStatus OPEN_FN( \
		const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom) \
	{ \
		pthread_once(&PREFIX##_once, PREFIX##InitOnce); \
		return SparkGpuStageOpen(&PREFIX##_spec, req, model, geom); \
	}
#define SPARK_GPU_STAGE_INTERFACE_BASE( \
	TAG_STR, NAME_STR, REV_STR, OPEN_FN, MANIFEST_FN, BIND_FN, STEP_FN, ATTACH_FN, \
	REPORT_FN, CHECK_FN, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, ...) \
	{ \
		.abi_version = SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, \
		.tag = (TAG_STR), \
		.weightd_model = (NAME_STR), \
		.weightd_revision = (REV_STR), \
		.open = (OPEN_FN), \
		.manifest_check = (MANIFEST_FN), \
		.bind = (BIND_FN), \
		.close = SparkGpuStageClose, \
		.step = (STEP_FN), \
		.sideband = SparkGpuStageUnsupportedSideband, \
		.attach_kv = (ATTACH_FN), \
		.recurrent_copy = SparkGpuStageRecurrentCopy, \
		.reset_slot = SparkGpuStageResetSlot, \
		.probe_buffers = SparkGpuStageProbeBuffers, \
		.report = (REPORT_FN), \
		.check = (CHECK_FN), \
		.begin = (BEGIN_FN), \
		.layer = (LAYER_FN), \
		.end = (END_FN), \
		.frame_bytes = (uint32_t)sizeof(FRAME_TYPE), \
		__VA_ARGS__ \
	}
#define SPARK_GPU_STAGE_INTERFACE_INIT( \
	TAG_STR, NAME_STR, REV_STR, OPEN_FN, STEP_FN, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, ...) \
	SPARK_GPU_STAGE_INTERFACE_BASE( \
		TAG_STR, NAME_STR, REV_STR, OPEN_FN, SparkGpuStageDenseManifest, SparkGpuStageBind, \
		STEP_FN, SparkGpuStageAttachKv, SparkGpuStageReport, SparkGpuStageCheckErrors, \
		BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, __VA_ARGS__)
#define SPARK_GPU_STAGE_DEFINE_INTERFACE( \
	INTERFACE_FN, TAG_STR, NAME_STR, REV_STR, OPEN_FN, STEP_FN, BEGIN_FN, LAYER_FN, END_FN, \
	FRAME_TYPE, ...) \
	const SparkStageRunnerModelInterface *INTERFACE_FN(void) \
	{ \
		static const SparkStageRunnerModelInterface kInterface = \
			SPARK_GPU_STAGE_INTERFACE_INIT( \
				TAG_STR, NAME_STR, REV_STR, OPEN_FN, STEP_FN, BEGIN_FN, LAYER_FN, END_FN, \
				FRAME_TYPE, __VA_ARGS__); \
		return &kInterface; \
	}

#define LM_LINEAR_DISPATCH_SIG \
	LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *source, \
	uint16_t *dst_bf16, float *dst_f32, uint32_t rows, uint32_t input_dim, \
	uint32_t output_dim, bool force_stream, uint32_t row_exact, uint32_t sms, \
	SparkGpuStream stream
static inline int32_t LmLinearDispatchC(LM_LINEAR_DISPATCH_SIG)
{
	if ( force_stream && LmFormatInfo(fmt).stream_supported != 0u )
	{
		const int32_t status = LmStreamGemmDenseC(
			fmt, weight, scale, source, dst_bf16, dst_f32,
			rows, input_dim, output_dim, 0u, 0u, sms, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	return LmDenseRowsC(
		fmt, weight, scale, source, dst_bf16, dst_f32,
		rows, input_dim, output_dim, row_exact, sms, stream);
}

static inline SparkStatus CudaStageCheckLaunch(
	const char *tag, int32_t status, const char *site, uint32_t layer, bool peek_gpu)
{
	const SparkGpuError err = peek_gpu ? SparkGpuPeekAtLastError() : SPARK_GPU_SUCCESS;
	if ( status == LM_LAUNCH_OK && err == SPARK_GPU_SUCCESS )
		return SPARK_STATUS_OK;
	const SparkGpuError shown = peek_gpu ? err : SparkGpuPeekAtLastError();
	fprintf(stderr, "%s: %s failed at layer %u status=%" PRId32 " cuda=%s\n",
		tag, site, layer, status, SparkGpuGetErrorString(shown));
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

#define STAGE_ROUND_SIG \
	const CudaStageState *state, SparkGpuStream stream, uint32_t operation, \
	uint32_t rows, uint32_t row_elements, const void *local, void *full
static inline SparkStatus CudaStageRound(STAGE_ROUND_SIG)
{
	return state->services->round(
		state->services->context, (void *)stream, operation,
		SPARK_STAGE_RUNNER_ROUND_ALL, rows, row_elements, local, full);
}

static inline SparkStatus CudaStageRoundNoWire(STAGE_ROUND_SIG)
{
	const uint32_t stage = SPARK_STAGE_RUNNER_ROUND_ALL | SPARK_STAGE_RUNNER_ROUND_NO_WIRE;
	return state->services->round(
		state->services->context, (void *)stream, operation,
		stage, rows, row_elements, local, full);
}

#define STAGE_ALLGATHER_SIG \
	const CudaStageState *state, SparkGpuStream stream, uint32_t rows, \
	uint32_t width, uint32_t limit, const void *local, void *full
static inline SparkStatus CudaStageAllGather(STAGE_ALLGATHER_SIG)
{
	const uint32_t parts = SparkStageGatherParts(state->tp_degree, width, limit);
	return CudaStageRound(
		state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		rows * parts, width / parts, local, full);
}

static inline SparkStatus CudaStageAllReduceSum(
	const CudaStageState *state, SparkGpuStream stream, uint16_t *rows_ptr, uint32_t rows)
{
	return CudaStageRound(
		state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		rows, 0u, rows_ptr, rows_ptr);
}

static inline SparkStatus CudaStageLaunched(void)
{
	return SparkGpuPeekAtLastError() == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

#define STAGE_KEEP_VIEWS_SIG \
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, \
	const CudaStageState *state, const LmKvShardView *views, uint32_t count, \
	uint32_t slot_elements, uint32_t rows, const SparkStageRunnerStep *step, \
	const uint32_t *kept, SparkGpuStream stream, bool track_row_state
static inline SparkStatus CudaMoveKeepViews(STAGE_KEEP_VIEWS_SIG)
{
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( track_row_state )
			CudaStageRowState(state, i, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuError err = LmKvShardPathMoveLaunchC(
			views[i], step->sequence_of_row, step->sequence_row_indices, kept,
			step->slots, rows, slot_elements, page_slots, page_bytes, slot_bytes, stream);
		if ( err != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( track_row_state )
			CudaStageRowState(state, i, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	}
	return CudaStageLaunched();
}
#define CudaStageKeepMoveViewsC CudaMoveKeepViews

#define STAGE_KEEP_TWO_SIG \
	uint32_t page_slots, uint32_t slot_a, const LmKvShardView *views_a, uint32_t count_a, \
	uint32_t elems_a, uint32_t slot_b, const LmKvShardView *views_b, uint32_t count_b, \
	uint32_t elems_b, const CudaStageState *state, const SparkStageRunnerStep *step, \
	const uint32_t *kept, void *stream_void, bool track_row_state
static inline SparkStatus CudaMoveTwoViews(STAGE_KEEP_TWO_SIG)
{
	SparkStatus status = CudaStageKeepRowsCheck(state, step, kept);
	if ( status != SPARK_STATUS_OK || step->tree == 0u )
		return status;
	status = CudaMoveKeepViews(
		page_slots, slot_a * page_slots, slot_a, state, views_a, count_a, elems_a,
		step->rows, step, kept, (SparkGpuStream)stream_void, track_row_state);
	if ( status == SPARK_STATUS_OK && count_b != 0u )
	{
		status = CudaMoveKeepViews(
			page_slots, slot_b * page_slots, slot_b, state, views_b, count_b, elems_b,
			step->rows, step, kept, (SparkGpuStream)stream_void, track_row_state);
	}
	return status;
}
#define CudaStageKeepMoveTwoViewsC CudaMoveTwoViews

#define CUDA_STAGE_DEFINE_STEP(STEP_FN, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, LAYERS_EXPR) \
	static inline SparkStatus STEP_FN( \
		void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream) \
	{ \
		FRAME_TYPE frame; \
		SparkStatus status = BEGIN_FN(model, step, &frame, stream); \
		const uint32_t layers = (LAYERS_EXPR); \
		for ( uint32_t index = 0u; status == SPARK_STATUS_OK && index < layers; ++index ) \
			status = LAYER_FN(model, &frame, index, stream); \
		return END_FN(model, &frame, status, stream); \
	}

#define STAGE_REC_COPY_SIG \
	const char *tag, const CudaStageRecurrent *parts, uint32_t count, uint32_t slots, \
	uint32_t to_buffer, uint32_t slot, void *buffer, uint64_t bytes, void *stream
static inline SparkStatus CudaStageRecurrentCopy(STAGE_REC_COPY_SIG)
{
	uint8_t *packed = (uint8_t *)buffer;
	SparkGpuError error = SPARK_GPU_SUCCESS;
	if ( count == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( slot >= slots || !buffer || bytes != CudaStageRecurrentBytes(parts, count) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t p = 0u; p < count && error == SPARK_GPU_SUCCESS; ++p )
	{
		uint8_t *pool = parts[p].pool + (uint64_t)slot * parts[p].width;
		const size_t w = (size_t)parts[p].width;
		const size_t pitch = (size_t)(parts[p].width * slots);
		error = to_buffer != 0u
			? SparkGpuMemcpy2DAsync(
				packed, w, pool, pitch, w, parts[p].layers,
				SPARK_GPU_COPY_DEFAULT, (SparkGpuStream)stream)
			: SparkGpuMemcpy2DAsync(
				pool, pitch, packed, w, w, parts[p].layers,
				SPARK_GPU_COPY_DEFAULT, (SparkGpuStream)stream);
		packed += parts[p].width * parts[p].layers;
	}
	if ( error == SPARK_GPU_SUCCESS && stream == 0 )
		error = SparkGpuStreamSynchronize(0);
	if ( error != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr, "%s: recurrent copy failed slot=%u cuda=%s\n",
			tag, slot, SparkGpuGetErrorString(error));
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageRecurrentReset(
	const CudaStageRecurrent *parts, uint32_t count, uint32_t slots, uint32_t slot, void *stream)
{
	SparkGpuError error = SPARK_GPU_SUCCESS;
	if ( count == 0u )
		return SPARK_STATUS_OK;
	if ( slot >= slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t p = 0u; p < count && error == SPARK_GPU_SUCCESS; ++p )
	{
		uint8_t *dst = parts[p].pool + (uint64_t)slot * parts[p].width;
		const size_t pitch = (size_t)(parts[p].width * slots);
		error = SparkGpuMemset2DAsync(
			dst, pitch, 0, (size_t)parts[p].width, parts[p].layers, (SparkGpuStream)stream);
	}
	if ( error != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

typedef struct SparkGpuStageSpec
{
	const char *tag;
	const char *report_tag;
	const void *cfg;
	uint32_t tp_degree;
	uint32_t hidden;
	uint32_t vocab;
	uint32_t layers;
	float epsilon;
	uint32_t pack_alignment;
	uint32_t has_lanes;
	uint32_t has_pack;
	uint32_t state_bytes;
	SparkStatus lane_refusal;
	const CudaStageKvViewDesc *kv;
	uint32_t kv_count;
	uint32_t (*accepts)(const SparkStageRunnerConfiguration *configuration);
	SparkStatus (*prepare)(void *model, const SparkStageRunnerConfiguration *configuration);
	SparkStatus (*config)(void *model, const SparkStageRunnerConfiguration *configuration);
	SparkStatus (*shape)(void *model);
	uint64_t (*plan)(void *model, uint8_t *base, uint32_t lane);
	SparkStatus (*head)(void *model, SparkStageRunnerModelGeometry *geometry);
	SparkStatus (*global_tensors)(void *model, CudaStageTensors *tensors);
	SparkStatus (*layer_tensors)(void *model, uint32_t index, CudaStageTensors *tensors);
	SparkStatus (*layer_bound)(void *model, uint32_t index);
	SparkStatus (*bind_refusal)(SparkStatus status);
	SparkStatus (*arrange)(void *model);
	SparkStatus (*upload)(void *model);
	void (*release)(void *model);
	uint32_t (*recurrent_parts)(const void *model, CudaStageRecurrent *parts);
	uint32_t (*report_fields)(const void *model, CudaStageReportField *fields);
	uint32_t (*lane_ready)(const void *model);
	SparkStatus (*lane_admit)(void *model, const SparkStageRunnerStep *step);
	void (*lane_shared_copy)(void *to, const void *from);
	void (*lane_counters_mark)(const void *from, uint64_t *base);
	void (*lane_counters_fold)(void *to, const void *from, uint64_t *base);
} SparkGpuStageSpec;

static inline SparkStatus SparkGpuStageSize(const SparkGpuStageSpec *spec, void *model)
{
	CudaStageState *state = (CudaStageState *)model;
	if ( spec->shape != 0 )
	{
		const SparkStatus st = spec->shape(model);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	state->arena_bytes = spec->plan(model, 0, 0u);
	state->lane_bytes = spec->has_lanes != 0u ? spec->plan(model, 0, 1u) : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaAllocKvErr(
	LmKvAccessError **host, LmKvAccessError **device, uint32_t count)
{
	const uint64_t bytes = (uint64_t)(count != 0u ? count : 1u) * sizeof(LmKvAccessError);
	const uint32_t flags = SPARK_GPU_HOST_ALLOC_MAPPED | SPARK_GPU_HOST_ALLOC_PORTABLE;
	if ( SparkGpuHostAlloc((void **)host, (size_t)bytes, flags) != SPARK_GPU_SUCCESS )
	{
		*host = 0;
		*device = 0;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	memset(*host, 0, (size_t)bytes);
	if ( SparkGpuHostGetDevicePointer((void **)device, *host, 0u) != SPARK_GPU_SUCCESS )
	{
		(void)SparkGpuFreeHost(*host);
		*host = 0;
		*device = 0;
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}
#define CudaStageAllocKvErrorN CudaAllocKvErr

static inline void CudaFreeKvErr(LmKvAccessError **host, LmKvAccessError **device)
{
	if ( *host != 0 )
		(void)SparkGpuFreeHost(*host);
	*host = 0;
	*device = 0;
}
#define CudaStageFreeKvErrorN CudaFreeKvErr

static inline SparkStatus CudaCheckKvErr(const char *tag, const LmKvAccessError *host, uint32_t count)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( !host )
		return SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		const volatile LmKvAccessError *e = host + i;
		if ( e->error_code == 0u )
			continue;
		fprintf(stderr,
			"%s: KV access error slot=%u code=%u kind=%u row=%u seq=%u pos=%u page=%u\n",
			tag, i, e->error_code, e->access_kind, e->row, e->sequence, e->position, e->page);
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}
#define CudaStageCheckKvErrorN CudaCheckKvErr

static inline SparkStatus SparkGpuStageCheckErrors(void *model)
{
	const CudaStageState *state = (const CudaStageState *)model;
	if ( !state )
		return SPARK_STATUS_OK;
	const char *fallback = state->spec != 0 ? state->spec->tag : "sparkpipe_gpu_stage";
	const char *tag = state->kv_error_tag != 0 ? state->kv_error_tag : fallback;
	return CudaCheckKvErr(tag, state->kv_error_host, 1u);
}

static inline SparkStatus GpuStageAllocLaneStates(
	const SparkGpuStageSpec *spec, CudaStageState *state)
{
	for ( uint32_t lane = 0u; lane < SPARK_STAGE_RUNNER_LANES; ++lane )
	{
		state->lane_states[lane] = gpu_stage_alloc_zero(spec->state_bytes);
		if ( state->lane_states[lane] == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkGpuStageAllocate(const SparkGpuStageSpec *spec, void *model)
{
	CudaStageState *state = (CudaStageState *)model;
	if ( spec->arrange != 0 )
	{
		const SparkStatus st = spec->arrange(model);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	if ( SparkGpuMalloc(&state->arena, state->arena_bytes) != SPARK_GPU_SUCCESS )
	{
		state->arena = 0;
		fprintf(stderr, "%s: the %" PRIu64 "-byte rank state could not be allocated\n",
			spec->tag, state->arena_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( SparkGpuMemset(state->arena, 0, state->arena_bytes) != SPARK_GPU_SUCCESS ||
			spec->plan(model, (uint8_t *)state->arena, 0u) != state->arena_bytes )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	state->kv_error_tag = spec->tag;
	if ( CudaAllocKvErr(&state->kv_error_host, &state->kv_error, 1u) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( spec->has_lanes != 0u )
	{
		if ( SparkGpuMalloc(&state->lane_arena, state->lane_bytes) != SPARK_GPU_SUCCESS )
		{
			state->lane_arena = 0;
			fprintf(stderr, "%s: the %" PRIu64 "-byte second lane state could not be allocated\n",
				spec->tag, state->lane_bytes);
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		if ( SparkGpuMemset(state->lane_arena, 0, state->lane_bytes) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		const SparkStatus lst = GpuStageAllocLaneStates(spec, state);
		if ( lst != SPARK_STATUS_OK )
			return lst;
	}
	return spec->upload != 0 ? spec->upload(model) : SPARK_STATUS_OK;
}

static inline SparkStatus GpuStageOpenPack(
	const SparkGpuStageSpec *spec, const SparkStageRunnerConfiguration *conf,
	CudaStageState *state, SparkStageRunnerModelGeometry *g)
{
	if ( spec->has_pack == 0u )
		return SPARK_STATUS_OK;
	CudaStagePackStateC *ps = (CudaStagePackStateC *)state;
	uint32_t alignment = 0u;
	const SparkStatus st = SparkNamedPackOpen(
		conf->rank_pack_path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION,
		spec->pack_alignment, &ps->pack);
	if ( st != SPARK_STATUS_OK )
		return st;
	ps->pack_open = 1u;
	g->pack_bytes = ps->pack.file_bytes;
	if ( SparkNamedPackFormatU32(&ps->pack, "alignment", &alignment) == SPARK_STATUS_OK &&
			alignment != spec->pack_alignment )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	return SPARK_STATUS_OK;
}

static inline void GpuStageFillGeom(
	const SparkGpuStageSpec *spec, const CudaStageState *state, SparkStageRunnerModelGeometry *g)
{
	g->hidden = spec->hidden;
	g->vocab = spec->vocab;
	g->total_layers = spec->layers;
	g->layer_count = spec->layers;
	g->rms_epsilon = spec->epsilon;
	CudaStageKvGeometryC(spec->kv, spec->kv_count, g);
	g->kv_shard.degree = state->tp_degree;
	g->kv_shard.rank = state->tp_rank;
	g->kv_shard.grain = 1u;
	if ( spec->recurrent_parts != 0 )
	{
		CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT] = {{0, 0u, 0u}};
		g->recurrent_bytes = CudaStageRecurrentBytes(parts, spec->recurrent_parts(state, parts));
	}
	g->head_norm_f32 = 1u;
}

static inline SparkStatus SparkGpuStageOpen(
	const SparkGpuStageSpec *spec, const SparkStageRunnerModelOpen *request,
	void **model, SparkStageRunnerModelGeometry *g)
{
	const SparkStageRunnerConfiguration *conf = request->configuration;
	const bool rejected = spec->accepts != 0 && spec->accepts(conf) == 0u;
	const bool shape_bad = conf->stage_count != 1u || conf->tp_degree != spec->tp_degree;
	if ( rejected || shape_bad || conf->max_input_row_count == 0u || conf->state_budget_bytes == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	CudaStageState *state = (CudaStageState *)gpu_stage_alloc_zero(spec->state_bytes);
	if ( state == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*model = state;
	state->services = request->services;
	state->spec = spec;
	state->tp_degree = conf->tp_degree;
	state->tp_rank = conf->tp_rank;
	state->max_rows = conf->max_input_row_count;
	state->slots = conf->resident_sequence_capacity > conf->max_active_sequence_count
		? conf->resident_sequence_capacity : conf->max_active_sequence_count;
	memset(g, 0, sizeof(*g));
	SparkStatus status = spec->prepare != 0 ? spec->prepare(state, conf) : SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK )
		status = GpuStageOpenPack(spec, conf, state, g);
	if ( status == SPARK_STATUS_OK && spec->config != 0 )
		status = spec->config(state, conf);
	if ( status == SPARK_STATUS_OK )
		status = SparkGpuStageSize(spec, state);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( state->arena_bytes + state->lane_bytes > conf->state_budget_bytes )
	{
		fprintf(stderr,
			"%s: rank state %" PRIu64 " bytes (%" PRIu64
			" for the second prefill lane) is over the %" PRIu64
			"-byte budget (rows %u, slots %u)\n",
			spec->tag, state->arena_bytes + state->lane_bytes, state->lane_bytes,
			conf->state_budget_bytes, state->max_rows, state->slots);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	GpuStageFillGeom(spec, state, g);
	return spec->head != 0 ? spec->head(state, g) : SPARK_STATUS_OK;
}

static inline SparkStatus SparkGpuStageDenseManifest(
	void *model, const struct SparkWeightdManifest *manifest)
{
	return CudaStageDenseManifestCheck(((const CudaStageState *)model)->spec->tag, manifest);
}

static inline SparkStatus GpuStageBindLayer(
	void *model, const SparkGpuStageSpec *spec, SparkWeightdLazyPack *lazy_pack, uint32_t index)
{
	CudaStagePackStateC *ps = (CudaStagePackStateC *)model;
	CudaStageTensors tensors;
	char prefix[32];
	memset(&tensors, 0, sizeof(tensors));
	snprintf(prefix, sizeof(prefix), "layers.%u.", index);
	SparkStatus status = spec->layer_tensors(model, index, &tensors);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageBindTensorsC(spec->tag, &ps->pack, lazy_pack, prefix, &tensors);
	if ( status != SPARK_STATUS_OK )
		return spec->bind_refusal != 0 ? spec->bind_refusal(status) : SPARK_STATUS_PARSE_ERROR;
	return spec->layer_bound != 0 ? spec->layer_bound(model, index) : SPARK_STATUS_OK;
}

static inline SparkStatus SparkGpuStageBind(
	void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geometry)
{
	CudaStagePackStateC *ps = (CudaStagePackStateC *)model;
	const SparkGpuStageSpec *spec = ((const CudaStageState *)model)->spec;
	CudaStageTensors tensors;
	(void)geometry;
	memset(&tensors, 0, sizeof(tensors));
	SparkStatus status = spec->global_tensors != 0 ? spec->global_tensors(model, &tensors) : SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK )
		status = CudaStageBindTensorsC(spec->tag, &ps->pack, lazy_pack, "", &tensors);
	if ( status != SPARK_STATUS_OK )
		return spec->bind_refusal != 0 ? spec->bind_refusal(status) : SPARK_STATUS_PARSE_ERROR;
	for ( uint32_t i = 0u; i < spec->layers; ++i )
	{
		status = GpuStageBindLayer(model, spec, lazy_pack, i);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	return SparkGpuStageAllocate(spec, model);
}

static inline void SparkGpuStageClose(void *model)
{
	CudaStageState *state = (CudaStageState *)model;
	if ( !state )
		return;
	const SparkGpuStageSpec *spec = state->spec;
	if ( spec != 0 && spec->release != 0 )
		spec->release(model);
	CudaFreeKvErr(&state->kv_error_host, &state->kv_error);
	if ( state->arena != 0 )
		(void)SparkGpuFree(state->arena);
	if ( state->lane_arena != 0 )
		(void)SparkGpuFree(state->lane_arena);
	for ( uint32_t lane = 0u; lane < SPARK_STAGE_RUNNER_LANES; ++lane )
		gpu_stage_free_mem(state->lane_states[lane]);
	if ( spec != 0 && spec->has_pack != 0u )
	{
		CudaStagePackStateC *ps = (CudaStagePackStateC *)model;
		if ( ps->pack_open != 0u )
			SparkNamedPackClose(&ps->pack);
	}
	gpu_stage_free_mem(state);
}

static inline SparkStatus SparkGpuStageAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	const SparkGpuStageSpec *spec = ((const CudaStageState *)model)->spec;
	return CudaStageKvAttachC(spec->tag, spec->kv, spec->kv_count, model, kv);
}

#define STAGE_MODEL_REC_COPY_SIG \
	void *model, uint32_t to_buffer, uint32_t slot, void *buffer, \
	uint64_t bytes, SparkDeviceQueue *stream
static inline SparkStatus SparkGpuStageRecurrentCopy(STAGE_MODEL_REC_COPY_SIG)
{
	const CudaStageState *state = (const CudaStageState *)model;
	CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT];
	const uint32_t count = state->spec->recurrent_parts != 0
		? state->spec->recurrent_parts(model, parts) : 0u;
	return CudaStageRecurrentCopy(
		state->spec->tag, parts, count, state->slots, to_buffer, slot, buffer, bytes, stream);
}

static inline SparkStatus SparkGpuStageResetSlot(
	void *model, uint32_t slot, SparkDeviceQueue *stream)
{
	const CudaStageState *state = (const CudaStageState *)model;
	CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT];
	const uint32_t count = state->spec->recurrent_parts != 0
		? state->spec->recurrent_parts(model, parts) : 0u;
	return CudaStageRecurrentReset(parts, count, state->slots, slot, stream);
}

static inline const void *SparkGpuStageProbeBuffers(void *model)
{
	return model;
}

#define STAGE_SIDEBAND_SIG \
	void *model, uint32_t to_buffer, const void *hidden, void *buffer, \
	uint64_t bytes, uint32_t rows, SparkDeviceQueue *stream
static inline SparkStatus GpuStageNoSideband(STAGE_SIDEBAND_SIG)
{
	(void)model;
	(void)to_buffer;
	(void)hidden;
	(void)buffer;
	(void)bytes;
	(void)rows;
	(void)stream;
	SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
}
#define SparkGpuStageUnsupportedSideband GpuStageNoSideband

static inline void SparkGpuStageLaneFold(void *model)
{
	CudaStageState *state = (CudaStageState *)model;
	if ( !state->spec->lane_counters_fold )
		return;
	for ( uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l )
	{
		if ( state->lane_bound[l] != 0u && state->lane_states[l] != 0 )
			state->spec->lane_counters_fold(model, state->lane_states[l], state->lane_base[l]);
	}
}

static inline void SparkGpuStageReport(void *model, uint32_t rank)
{
	const SparkGpuStageSpec *spec = ((const CudaStageState *)model)->spec;
	CudaStageReportField fields[CUDA_STAGE_MAX_REPORT];
	SparkGpuStageLaneFold(model);
	CudaStageReport(spec->report_tag, rank, fields, spec->report_fields(model, fields));
}

static inline SparkStatus SparkGpuStageLane(
	void *model, uint32_t lane, const SparkStageRunnerStep *step,
	const SparkStageRunnerServices *services, void **lane_model)
{
	CudaStageState *state = (CudaStageState *)model;
	const SparkGpuStageSpec *spec = state->spec;
	const uint32_t fallback_ready = state->lane_arena != 0 ? 1u : 0u;
	const uint32_t ready = spec->lane_ready != 0 ? spec->lane_ready(model) : fallback_ready;
	const bool args_bad = lane >= SPARK_STAGE_RUNNER_LANES || !step || !services || !lane_model;
	if ( args_bad || !state->lane_states[lane] || ready == 0u )
		SPARK_FAIL(spec->lane_refusal != SPARK_STATUS_OK ? spec->lane_refusal : SPARK_STATUS_UNSUPPORTED);
	const SparkStatus default_admit = step->commit == 0u ? SPARK_STATUS_UNSUPPORTED : SPARK_STATUS_OK;
	const SparkStatus status = spec->lane_admit != 0 ? spec->lane_admit(model, step) : default_admit;
	if ( status != SPARK_STATUS_OK )
		return status;
	SparkGpuStageLaneFold(model);
	CudaStageState *copy = (CudaStageState *)state->lane_states[lane];
	memcpy(copy, state, spec->state_bytes);
	copy->services = services;
	if ( lane != 0u )
	{
		if ( spec->plan(copy, (uint8_t *)state->lane_arena, lane) != state->lane_bytes )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		copy->kv_error = state->kv_error;
		copy->kv_error_host = state->kv_error_host;
		if ( spec->lane_shared_copy != 0 )
			spec->lane_shared_copy(copy, state);
	}
	state->lane_bound[lane] = 1u;
	if ( spec->lane_counters_mark != 0 )
		spec->lane_counters_mark(copy, state->lane_base[lane]);
	*lane_model = copy;
	return SPARK_STATUS_OK;
}
