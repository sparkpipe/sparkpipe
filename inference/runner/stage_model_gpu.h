#pragma once

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_expert_planes.h"
#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_named_pack_bind.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "sparkpipe/spark_gpu.h"
#include "inference/kernels/dense_rows.h"
#include "inference/kernels/kv_shard.h"

#define CUDA_STAGE_SLICE_ALIGNMENT 256u
#define CUDA_STAGE_MAX_TENSORS 64u
#define CUDA_STAGE_MAX_RECURRENT 8u
#define CUDA_STAGE_MAX_REPORT 12u
#define CUDA_STAGE_MAX_COUNTERS 4u
#define CUDA_STAGE_REPORT_BYTES 512u
#define CUDA_STAGE_MAX_DEVICES 64u

#define CUDA_STAGE_ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))
#define CUDA_STAGE_PLACE(plan, base) CudaStagePlaceN((plan), CUDA_STAGE_ARRAY_LEN(plan), (base))
#define CUDA_STAGE_PACK_EXPECT(tag, pack, checks) CudaStagePackExpectN((tag), (pack), (checks), CUDA_STAGE_ARRAY_LEN(checks))
#define CUDA_STAGE_PACK_VALUES(pack, vals) CudaStagePackValuesN((pack), (vals), CUDA_STAGE_ARRAY_LEN(vals))
#define CUDA_STAGE_REPORT_OUT(out, fields) CudaStageReportOutN((out), (fields), CUDA_STAGE_ARRAY_LEN(fields))
#define CUDA_STAGE_DEFINE_OPEN(PREFIX, OPEN_FN, KV_COUNT, INIT_FN, CFG) \
	static CudaStageKvViewDesc PREFIX##_kv[KV_COUNT]; \
	static SparkGpuStageSpec PREFIX##_spec; \
	static pthread_once_t PREFIX##_once = PTHREAD_ONCE_INIT; \
	static void PREFIX##InitOnce(void) { (INIT_FN)(PREFIX##_kv, &PREFIX##_spec, &(CFG)); } \
	static SparkStatus OPEN_FN(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom) \
	{ pthread_once(&PREFIX##_once, PREFIX##InitOnce); return SparkGpuStageOpen(&PREFIX##_spec, req, model, geom); }
#define SPARK_GPU_STAGE_INTERFACE_BASE(TAG_STR, NAME_STR, REV_STR, OPEN_FN, MANIFEST_FN, BIND_FN, STEP_FN, ATTACH_FN, REPORT_FN, CHECK_FN, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, ...) \
	{ .abi_version = SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, .tag = (TAG_STR), .weightd_model = (NAME_STR), .weightd_revision = (REV_STR), \
		.open = (OPEN_FN), .manifest_check = (MANIFEST_FN), .bind = (BIND_FN), .close = SparkGpuStageClose, .step = (STEP_FN), \
		.sideband = SparkGpuStageUnsupportedSideband, .attach_kv = (ATTACH_FN), .recurrent_copy = SparkGpuStageRecurrentCopy, \
		.reset_slot = SparkGpuStageResetSlot, .probe_buffers = SparkGpuStageProbeBuffers, .report = (REPORT_FN), .check = (CHECK_FN), \
		.begin = (BEGIN_FN), .layer = (LAYER_FN), .end = (END_FN), .frame_bytes = (uint32_t)sizeof(FRAME_TYPE), __VA_ARGS__ }
#define SPARK_GPU_STAGE_INTERFACE_INIT(TAG_STR, NAME_STR, REV_STR, OPEN_FN, STEP_FN, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, ...) \
	SPARK_GPU_STAGE_INTERFACE_BASE(TAG_STR, NAME_STR, REV_STR, OPEN_FN, SparkGpuStageDenseManifest, SparkGpuStageBind, STEP_FN, \
		SparkGpuStageAttachKv, SparkGpuStageReport, SparkGpuStageCheckErrors, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, __VA_ARGS__)
#define SPARK_GPU_STAGE_DEFINE_INTERFACE(INTERFACE_FN, TAG_STR, NAME_STR, REV_STR, OPEN_FN, STEP_FN, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, ...) \
	const SparkStageRunnerModelInterface *INTERFACE_FN(void) \
	{ \
		static const SparkStageRunnerModelInterface kInterface = SPARK_GPU_STAGE_INTERFACE_INIT(TAG_STR, NAME_STR, REV_STR, OPEN_FN, \
			STEP_FN, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, __VA_ARGS__); \
		return &kInterface; \
	}

struct SparkGpuStageSpec;

typedef struct CudaStageState
{
	const SparkStageRunnerServices *services;
	const struct SparkGpuStageSpec *spec;
	uint32_t tp_degree, tp_rank, max_rows, slots;
	void *arena, *lane_arena;
	uint64_t arena_bytes, lane_bytes;
	void *lane_states[SPARK_STAGE_RUNNER_LANES];
	uint32_t lane_bound[SPARK_STAGE_RUNNER_LANES];
	uint64_t lane_base[SPARK_STAGE_RUNNER_LANES][CUDA_STAGE_MAX_COUNTERS];
	LmKvAccessError *kv_error, *kv_error_host;
	const char *kv_error_tag;
	uint32_t kv_attached;
} CudaStageState;

typedef struct CudaStagePackStateC
{
	CudaStageState base;
	SparkNamedPack pack;
	uint32_t pack_open;
} CudaStagePackStateC;

typedef CudaStagePackStateC CudaStagePackState;
typedef struct CudaStageSlice { void **target; uint64_t bytes; } CudaStageSlice;
typedef struct CudaStageRecurrent { uint8_t *pool; uint64_t width; uint32_t layers; } CudaStageRecurrent;
typedef struct CudaStageReportField { const char *name; uint64_t value; } CudaStageReportField;
typedef struct CudaStagePackValue { const char *key; uint32_t *value; } CudaStagePackValue;
typedef struct CudaStagePackCheck { const char *key; uint32_t expected; } CudaStagePackCheck;

typedef struct CudaStageTensor
{
	char name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const char *kind;
	uint64_t bytes;
	const void **field;
	uint32_t rows;
} CudaStageTensor;

typedef struct CudaStageTensors
{
	CudaStageTensor entries[CUDA_STAGE_MAX_TENSORS];
	uint32_t count, overflow;
} CudaStageTensors;

static inline uint32_t CudaStageTileShift(uint32_t tile_m) { return tile_m == 128u ? 7u : (tile_m == 64u ? 6u : (tile_m == 32u ? 5u : 4u)); }
static inline uint32_t CudaStagePersistentBlocks(uint32_t sms, uint32_t smem_bytes) { return smem_bytes <= 49152u ? sms * 2u : sms; }

static inline int32_t LmLinearDispatchC(LmWeightFormat fmt, const void *weight, LmScaleTensor scale, const uint16_t *source,
	uint16_t *dst_bf16, float *dst_f32, uint32_t rows, uint32_t input_dim, uint32_t output_dim,
	bool force_stream, uint32_t row_exact, uint32_t sms, SparkGpuStream stream)
{
	if ( force_stream && LmFormatInfo(fmt).stream_supported != 0u )
	{
		const int32_t status = LmStreamGemmDenseC(fmt, weight, scale, source, dst_bf16, dst_f32, rows, input_dim, output_dim, 0u, 0u, sms, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE ) return status;
	}
	return LmDenseRowsC(fmt, weight, scale, source, dst_bf16, dst_f32, rows, input_dim, output_dim, row_exact, sms, stream);
}

static inline SparkStatus CudaStageCheckLaunch(const char *tag, int32_t status, const char *site, uint32_t layer, bool peek_gpu)
{
	const SparkGpuError err = peek_gpu ? GpuPeekLastError() : SPARK_GPU_SUCCESS;
	if ( status == LM_LAUNCH_OK && err == SPARK_GPU_SUCCESS ) return SPARK_STATUS_OK;
	fprintf(stderr, "%s: %s failed at layer %u status=%d cuda=%s\n", tag, site, layer, (int)status,
		SparkGpuGetErrorString(peek_gpu ? err : GpuPeekLastError()));
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static inline void CudaStageTensorsAdd(CudaStageTensors *t, const char *name, const char *kind, uint64_t bytes, const void **field, uint32_t rows)
{
	if ( t->count == CUDA_STAGE_MAX_TENSORS ) { t->overflow = 1u; return; }
	CudaStageTensor *e = &t->entries[t->count++];
	snprintf(e->name, sizeof(e->name), "%s", name);
	e->kind = kind; e->bytes = bytes; e->field = field; e->rows = rows;
}

static inline void CudaStageTensorsAddScaled(CudaStageTensors *t, const char *name, const char *suffix, const char *kind, uint64_t bytes, const void **field, uint32_t rows)
{
	char scaled[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(scaled, sizeof(scaled), "%s%s", name, suffix);
	CudaStageTensorsAdd(t, scaled, kind, bytes, field, rows);
}

static inline void CudaStageTensorsAddFp8Block(CudaStageTensors *t, const char *name, uint64_t rows, uint32_t columns, uint32_t block, const void **weight, const void **scale, uint32_t check_rows)
{
	if ( block == 0u ) { t->overflow = 1u; return; }
	CudaStageTensorsAdd(t, name, "fp8_e4m3", rows * columns, weight, check_rows);
	CudaStageTensorsAddScaled(t, name, ".scale", "f32", rows * (((uint64_t)columns + block - 1u) / block) * sizeof(float), scale, check_rows);
}

static inline SparkStatus CudaAddFpChecked(CudaStageTensors *t, const char *tag, uint32_t layer, const char *name, uint64_t rows, uint32_t columns, uint32_t block, const void **weight, const void **scale)
{
	if ( block == 0u || columns % block != 0u )
	{
		fprintf(stderr, "%s: layer %u %s has %u columns, not whole %u-column fp8 blocks\n", tag, layer, name, columns, block);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	CudaStageTensorsAddFp8Block(t, name, rows, columns, block, weight, scale, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStagePackValuesN(const SparkNamedPack *pack, const CudaStagePackValue *values, size_t count)
{
	for ( size_t i = 0u; i < count; ++i )
		if ( NamedNamedConfigU(pack, values[i].key, values[i].value) != SPARK_STATUS_OK ) return SPARK_STATUS_PARSE_ERROR;
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStagePackExpectN(const char *tag, const SparkNamedPack *pack, const CudaStagePackCheck *checks, size_t count)
{
	for ( size_t i = 0u; i < count; ++i )
	{
		uint32_t got = 0u;
		if ( NamedNamedConfigU(pack, checks[i].key, &got) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( got != checks[i].expected )
		{
			fprintf(stderr, "%s: pack %s=%u, expected %u\n", tag, checks[i].key, got, checks[i].expected);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
	}
	return SPARK_STATUS_OK;
}

static inline bool CudaStagePrefillWave(const SparkStageRunnerStep *step) { return step->commit != 0u && step->last_rows_only != 0u && step->tree == 0u; }
static inline bool CudaStagePrefillUnified(const SparkStageRunnerStep *step) { return CudaStagePrefillWave(step) && step->sequences == 1u; }

static inline SparkStatus CudaTreeBeginC(const SparkStageRunnerStep *step, bool needs_recurrent, const void *snapshots)
{
	if ( step->tree == 0u ) return SPARK_STATUS_OK;
	if ( step->commit != 0u || step->sequences != 1u || !step->slots || !step->fork_positions || !step->slot_offsets ||
		(needs_recurrent && (!step->parent_rows || !step->state_loads || !step->state_saves || !snapshots)) )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageKeepRowsCheck(const CudaStageState *state, const SparkStageRunnerStep *step, const uint32_t *kept)
{
	if ( !state || !step || !kept || step->rows == 0u || step->rows > state->max_rows || step->sequences == 0u || step->sequences > state->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree != 0u && (state->kv_attached == 0u || step->commit != 0u || step->sequences != 1u || !step->slots || !step->sequence_of_row || !step->sequence_row_indices) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaTapApplyC(const char *tag, const char *detail, const SparkStageRunnerTapPlan *plan, int16_t *tap_output,
	uint32_t layers, uint16_t **tap_slab, uint64_t *tap_stride, uint32_t *has_output)
{
	uint32_t active = 0u;
	if ( !plan || plan->entry_count > SPARK_STAGE_RUNNER_TAP_MAX_ENTRIES ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < plan->entry_count; ++i )
		if ( plan->entries[i].form != SPARK_STAGE_RUNNER_TAP_FORM_FINAL &&
			(plan->entries[i].form != SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT || plan->entries[i].layer >= layers) )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	for ( uint32_t l = 0u; l < layers; ++l ) tap_output[l] = -1;
	for ( uint32_t i = 0u; i < plan->entry_count; ++i )
	{
		if ( plan->entries[i].form == SPARK_STAGE_RUNNER_TAP_FORM_FINAL ) continue;
		tap_output[plan->entries[i].layer] = (int16_t)i;
		active = 1u;
	}
	*tap_slab = plan->capture != 0u ? plan->slab : 0;
	*tap_stride = plan->row_stride_elements;
	if ( has_output != 0 ) *has_output = active;
	if ( detail != 0 && detail[0] != '\0' ) fprintf(stderr, "%s: taps entries=%u capture=%u; %s\n", tag, plan->entry_count, plan->capture, detail);
	else fprintf(stderr, "%s: taps entries=%u capture=%u\n", tag, plan->entry_count, plan->capture);
	return SPARK_STATUS_OK;
}

typedef void (*CudaStagePrefillRunFn)(void *ctx, uint32_t run_index, uint32_t seq_id, uint32_t row0, uint32_t count, uint32_t old_ctx);

static inline bool CudaStageScanPrefillRunsC(const SparkStageRunnerStep *step, uint32_t max_seqs, uint32_t *count_out, CudaStagePrefillRunFn on_run, void *ctx)
{
	const uint32_t rows = step->rows;
	if ( step->sequences == 0u || step->sequences > max_seqs ) return false;
	if ( step->sequences == 1u && (!step->host_positions || !step->host_sequence_of_row) )
	{
		if ( step->gather_context < rows ) return false;
		on_run(ctx, 0u, 0u, 0u, rows, step->gather_context - rows);
		*count_out = 1u;
		return true;
	}
	if ( !step->host_positions || !step->host_sequence_of_row ) return false;
	uint32_t r = 0u, s = 0u;
	while ( r < rows && s < step->sequences )
	{
		const uint32_t seq_id = step->host_sequence_of_row[r], old_ctx = step->host_positions[r], r0 = r++;
		while ( r < rows && step->host_sequence_of_row[r] == seq_id && step->host_positions[r] == old_ctx + (r - r0) ) ++r;
		on_run(ctx, s++, seq_id, r0, r - r0, old_ctx);
	}
	*count_out = s;
	return r == rows && s == step->sequences;
}

static inline uint64_t CudaStageRecordStride(uint32_t max_rows, uint64_t record_floats, uint32_t hidden)
{
	const uint64_t unit = (uint64_t)hidden * sizeof(uint16_t) / sizeof(float);
	return ((uint64_t)max_rows * record_floats + unit - 1u) / unit * unit;
}

static inline uint32_t CudaStageReportOutN(CudaStageReportField *out, const CudaStageReportField *fields, size_t count)
{
	for ( size_t i = 0u; i < count; ++i ) out[i] = fields[i];
	return (uint32_t)count;
}

static inline uint64_t CudaStagePlaceN(const CudaStageSlice *slices, size_t count, uint8_t *base)
{
	uint64_t cursor = 0u;
	for ( size_t i = 0u; i < count; ++i )
	{
		cursor = (cursor + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
		if ( base != 0 ) *slices[i].target = slices[i].bytes != 0u ? base + cursor : 0;
		cursor += slices[i].bytes;
	}
	return cursor;
}

static inline SparkStatus CudaStageRound(const CudaStageState *state, SparkGpuStream stream, uint32_t operation, uint32_t rows, uint32_t row_elements, const void *local, void *full)
{
	return state->services->round(state->services->context, (void *)stream, operation, SPARK_STAGE_RUNNER_ROUND_ALL, rows, row_elements, local, full);
}
static inline SparkStatus CudaStageRoundNoWire(const CudaStageState *state, SparkGpuStream stream, uint32_t operation, uint32_t rows, uint32_t row_elements, const void *local, void *full) { return state->services->round(state->services->context, (void *)stream, operation, SPARK_STAGE_RUNNER_ROUND_ALL | SPARK_STAGE_RUNNER_ROUND_NO_WIRE, rows, row_elements, local, full); }
static inline SparkStatus CudaStageAllGather(const CudaStageState *state, SparkGpuStream stream, uint32_t rows, uint32_t width, uint32_t limit, const void *local, void *full)
{ const uint32_t parts = SparkStageGatherParts(state->tp_degree, width, limit); return CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows * parts, width / parts, local, full); }
static inline SparkStatus CudaStageAllReduceSum(const CudaStageState *state, SparkGpuStream stream, uint16_t *rows_ptr, uint32_t rows)
{
	return CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, rows_ptr, rows_ptr);
}

static inline uint32_t CudaStageStandardReport(const CudaStageState *state, CudaStageReportField *fields, uint32_t ffn_rows, uint32_t expert_first)
{
	const CudaStageReportField report[] = {
		{ "arena_bytes", state->arena_bytes }, { "slots", state->slots }, { "rows", state->max_rows },
		{ "ffn_rows", ffn_rows }, { "expert_first", expert_first }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline SparkStatus CudaStageLaunched(void) { return GpuPeekLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR; }
static inline void CudaStageRowState(const CudaStageState *state, uint32_t layer, uint32_t phase) { if ( state->services->row_state != 0 ) state->services->row_state(state->services->context, layer, phase); }
static inline void CudaStageLayerDone(const CudaStageState *state, uint32_t layer) { if ( state->services->layer_done != 0 ) state->services->layer_done(state->services->context, layer); }

static inline SparkStatus CudaMoveViewsC(uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes,
	const CudaStageState *state, const LmKvShardView *views, uint32_t count, uint32_t slot_elements,
	uint32_t rows, const SparkStageRunnerStep *step, const uint32_t *kept, SparkGpuStream stream, bool track_row_state)
{
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( track_row_state ) CudaStageRowState(state, i, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( LmMoveLaunchC(views[i], step->sequence_of_row, step->sequence_row_indices, kept, step->slots, rows, slot_elements, page_slots, page_bytes, slot_bytes, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( track_row_state ) CudaStageRowState(state, i, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	}
	return CudaStageLaunched();
}

static inline SparkStatus CudaTwoViewsC(uint32_t page_slots, uint32_t slot_a, const LmKvShardView *views_a, uint32_t count_a, uint32_t elems_a,
	uint32_t slot_b, const LmKvShardView *views_b, uint32_t count_b, uint32_t elems_b,
	const CudaStageState *state, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void, bool track_row_state)
{
	SparkStatus status = CudaStageKeepRowsCheck(state, step, kept);
	if ( status != SPARK_STATUS_OK || step->tree == 0u ) return status;
	status = CudaMoveViewsC(page_slots, slot_a * page_slots, slot_a, state, views_a, count_a, elems_a, step->rows, step, kept, (SparkGpuStream)stream_void, track_row_state);
	if ( status == SPARK_STATUS_OK && count_b != 0u )
		status = CudaMoveViewsC(page_slots, slot_b * page_slots, slot_b, state, views_b, count_b, elems_b, step->rows, step, kept, (SparkGpuStream)stream_void, track_row_state);
	return status;
}

#define CUDA_STAGE_DEFINE_STEP(STEP_FN, BEGIN_FN, LAYER_FN, END_FN, FRAME_TYPE, LAYERS_EXPR) \
	static inline SparkStatus STEP_FN(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream) \
	{ \
		FRAME_TYPE frame; \
		SparkStatus status = BEGIN_FN(model, step, &frame, stream); \
		const uint32_t layers = (LAYERS_EXPR); \
		for ( uint32_t index = 0u; status == SPARK_STATUS_OK && index < layers; ++index ) \
			status = LAYER_FN(model, &frame, index, stream); \
		return END_FN(model, &frame, status, stream); \
	}

static inline uint64_t CudaStageRecurrentBytes(const CudaStageRecurrent *parts, uint32_t count)
{
	uint64_t bytes = 0u;
	for ( uint32_t p = 0u; p < count; ++p ) bytes += parts[p].width * parts[p].layers;
	return bytes;
}

static inline SparkStatus CudaStageRecurrentCopy(const char *tag, const CudaStageRecurrent *parts, uint32_t count, uint32_t slots, uint32_t to_buffer,
	uint32_t slot, void *buffer, uint64_t bytes, void *stream)
{
	uint8_t *packed = (uint8_t *)buffer;
	SparkGpuError error = SPARK_GPU_SUCCESS;
	if ( count == 0u ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( slot >= slots || !buffer || bytes != CudaStageRecurrentBytes(parts, count) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t p = 0u; p < count && error == SPARK_GPU_SUCCESS; ++p )
	{
		uint8_t *pool = parts[p].pool + (uint64_t)slot * parts[p].width;
		const size_t w = (size_t)parts[p].width, pitch = (size_t)(parts[p].width * slots);
		error = to_buffer != 0u
			? SparkGpuMemcpy2DAsync(packed, w, pool, pitch, w, parts[p].layers, SPARK_GPU_COPY_DEFAULT, (SparkGpuStream)stream)
			: SparkGpuMemcpy2DAsync(pool, pitch, packed, w, w, parts[p].layers, SPARK_GPU_COPY_DEFAULT, (SparkGpuStream)stream);
		packed += parts[p].width * parts[p].layers;
	}
	if ( error == SPARK_GPU_SUCCESS && stream == 0 ) error = SparkGpuStreamSynchronize(0);
	if ( error != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr, "%s: recurrent copy failed slot=%u cuda=%s\n", tag, slot, SparkGpuGetErrorString(error));
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageRecurrentReset(const CudaStageRecurrent *parts, uint32_t count, uint32_t slots, uint32_t slot, void *stream)
{
	SparkGpuError error = SPARK_GPU_SUCCESS;
	if ( count == 0u ) return SPARK_STATUS_OK;
	if ( slot >= slots ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t p = 0u; p < count && error == SPARK_GPU_SUCCESS; ++p )
		error = GpuMemsetDAsync(parts[p].pool + (uint64_t)slot * parts[p].width, (size_t)(parts[p].width * slots), 0, (size_t)parts[p].width, parts[p].layers, (SparkGpuStream)stream);
	if ( error != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline void CudaStageReport(const char *tag, uint32_t rank, const CudaStageReportField *fields, uint32_t count)
{
	char line[CUDA_STAGE_REPORT_BYTES];
	int used = snprintf(line, sizeof(line), "%s rank=%u", tag, rank);
	for ( uint32_t i = 0u; i < count && used > 0 && (size_t)used < sizeof(line); ++i )
		used += snprintf(line + used, sizeof(line) - (size_t)used, " %s=%llu", fields[i].name, (unsigned long long)fields[i].value);
	fprintf(stderr, "%s\n", line);
}

static inline SparkStatus CudaStageBindTensorsC(const char *tag, const SparkNamedPack *pack, SparkWeightdLazyPack *lazy_pack, const char *prefix, const CudaStageTensors *tensors)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint64_t offset, bytes;
	uint32_t rows;
	if ( tensors->overflow != 0u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t i = 0u; i < tensors->count; ++i )
	{
		const CudaStageTensor *tensor = &tensors->entries[i];
		const void *bound = 0;
		snprintf(key, sizeof(key), "%s%s", prefix, tensor->name);
		if ( tensor->rows != 0u )
		{
			rows = 0u;
			if ( SparkNamedPackTensorRange(pack,
			    (SparkNamedPackKey){tag, key, tensor->kind},
			    (SparkNamedPackRange){&offset, &bytes, &rows}) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			if ( rows != tensor->rows )
			{
				fprintf(stderr, "%s: pack tensor %s has %u rows, the model needs %u\n", tag, key, rows, tensor->rows);
				SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
			}
		}
		const SparkStatus status = SparkNamedPackBindSized(pack, lazy_pack,
		    (SparkNamedPackKey){tag, key, tensor->kind},
		    tensor->bytes, &bound);
		*tensor->field = bound;
		if ( status != SPARK_STATUS_OK ) return status;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageHeadRangesC(const char *tag, const SparkNamedPack *pack, SparkStageRunnerModelGeometry *g, bool tied, bool prenormed)
{
	if ( SparkNamedPackTensorRange(pack,
	    (SparkNamedPackKey){tag, "embed", "bf16"},
	    (SparkNamedPackRange){&g->embed_offset, &g->embed_bytes, &g->embed_rows}) != SPARK_STATUS_OK ||
		(!prenormed && SparkNamedPackTensorRange(pack,
		    (SparkNamedPackKey){tag, "head_norm", "f32"},
		    (SparkNamedPackRange){&g->head_norm_offset, &g->head_norm_bytes, 0}) != SPARK_STATUS_OK) )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( tied ) { g->head_offset = g->embed_offset; g->head_bytes = g->embed_bytes; g->head_rows = g->embed_rows; }
	else if ( SparkNamedPackTensorRange(pack,
	    (SparkNamedPackKey){tag, "head", "bf16"},
	    (SparkNamedPackRange){&g->head_offset, &g->head_bytes, &g->head_rows}) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageHeadCheckC(const char *tag, const SparkNamedPack *pack, uint32_t tp_degree, uint32_t vocab, uint32_t hidden,
	SparkStageRunnerModelGeometry *g, bool tied, bool prenormed, bool check_vocab_rows)
{
	if ( tp_degree == 0u || (check_vocab_rows && (vocab % tp_degree) != 0u) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( CudaStageHeadRangesC(tag, pack, g, tied, prenormed) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	const uint32_t vocab_rows = vocab / tp_degree;
	if ( (check_vocab_rows && (g->embed_rows != vocab_rows || g->head_rows != vocab_rows)) ||
		g->embed_bytes != (uint64_t)g->embed_rows * hidden * sizeof(uint16_t) ||
		g->head_bytes != (uint64_t)g->head_rows * hidden * sizeof(uint16_t) ||
		(!prenormed && g->head_norm_bytes != (uint64_t)hidden * sizeof(float)) )
	{
		fprintf(stderr, "%s: pack embed %u rows %llu bytes, head %u rows %llu bytes, head norm %llu bytes do not match the stage geometry\n", tag,
			g->embed_rows, (unsigned long long)g->embed_bytes, g->head_rows, (unsigned long long)g->head_bytes, (unsigned long long)g->head_norm_bytes);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageDenseManifestCheck(const char *tag, const struct SparkWeightdManifest *manifest)
{
	if ( !manifest || manifest->range_count != 0u )
	{
		fprintf(stderr, "%s: a dense pack's weightd manifest carries no expert ranges\n", tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

typedef struct CudaStageKvViewDesc
{
	uint32_t pool, layers, first, page_slots, page_bytes, slot_bytes;
	uint64_t offset;
	size_t views_offset;
	SparkStatus (*shard_of)(const void *state, const SparkStageRunnerKv *kv, SparkKvShard *shard);
} CudaStageKvViewDesc;

static inline uint32_t CudaStageKvLayersC(const CudaStageKvViewDesc *descs, uint32_t count, uint32_t pool)
{
	uint32_t layers = 0u;
	for ( uint32_t i = 0u; i < count; ++i ) if ( descs[i].pool == pool && descs[i].layers > layers ) layers = descs[i].layers;
	return layers;
}

static inline uint64_t CudaPageBytesC(const CudaStageKvViewDesc *descs, uint32_t count, uint32_t pool)
{
	for ( uint32_t i = 0u; i < count; ++i ) if ( descs[i].pool == pool ) return descs[i].page_bytes;
	return 0u;
}

static inline void CudaStageKvGeometryC(const CudaStageKvViewDesc *descs, uint32_t count, SparkStageRunnerModelGeometry *g)
{
	g->kv_layer_count = CudaStageKvLayersC(descs, count, 0u);
	g->kv_layer_page_bytes = CudaPageBytesC(descs, count, 0u);
	g->kv_second_layer_count = CudaStageKvLayersC(descs, count, 1u);
	g->kv_second_layer_page_bytes = CudaPageBytesC(descs, count, 1u);
}

static inline SparkStatus CudaStageKvAttachC(const char *tag, const CudaStageKvViewDesc *descs, uint32_t count, void *model, const SparkStageRunnerKv *kv)
{
	CudaStageState *state = (CudaStageState *)model;
	const uint32_t l0 = CudaStageKvLayersC(descs, count, 0u), l1 = CudaStageKvLayersC(descs, count, 1u);
	const uint64_t p0 = CudaPageBytesC(descs, count, 0u), p1 = CudaPageBytesC(descs, count, 1u);
	if ( !kv || kv->layer_count != l0 || kv->layer_page_bytes != p0 || kv->sequence_count > state->slots ||
		(l1 != 0u && (!kv->second_pool || kv->second_layer_count != l1 || kv->second_layer_page_bytes != p1)) )
	{
		if ( kv != 0 )
			fprintf(stderr, "%s: KV attach refused: %u+%u layers of %llu+%llu-byte pages for %u sequences; the stage holds %u+%u of %llu+%llu for %u\n",
				tag, kv->layer_count, kv->second_layer_count, (unsigned long long)kv->layer_page_bytes,
				(unsigned long long)kv->second_layer_page_bytes, kv->sequence_count, l0, l1, (unsigned long long)p0, (unsigned long long)p1, state->slots);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for ( uint32_t i = 0u; i < count; ++i )
	{
		const CudaStageKvViewDesc *d = &descs[i];
		uint8_t *pool = d->pool == 0u ? kv->pool : kv->second_pool;
		const uint64_t stride = d->pool == 0u ? kv->layer_stride_bytes : kv->second_layer_stride_bytes;
		LmKvShardView *views = (LmKvShardView *)((uint8_t *)model + d->views_offset);
		SparkKvShard shard = kv->context_shard;
		if ( d->shard_of != 0 && d->shard_of(model, kv, &shard) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		for ( uint32_t l = 0u; l < d->layers; ++l )
			if ( ShardViewInitC(&views[d->first + l], d->page_slots, 1u, pool + (uint64_t)l * stride + d->offset,
				kv->page_table, kv->page_table_stride, kv->sequence_count, kv->pool_page_count, state->kv_error, shard) != 0 )
				SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	state->kv_attached = 1u;
	return SPARK_STATUS_OK;
}

typedef struct SparkGpuStageSpec
{
	const char *tag, *report_tag;
	const void *cfg;
	uint32_t tp_degree, hidden, vocab, layers;
	float epsilon;
	uint32_t pack_alignment, has_lanes, has_pack, state_bytes;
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
	if ( spec->shape != 0 ) { const SparkStatus st = spec->shape(model); if ( st != SPARK_STATUS_OK ) return st; }
	state->arena_bytes = spec->plan(model, 0, 0u);
	state->lane_bytes = spec->has_lanes != 0u ? spec->plan(model, 0, 1u) : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaKvErrorN(LmKvAccessError **host, LmKvAccessError **device, uint32_t count)
{
	const uint64_t bytes = (uint64_t)(count != 0u ? count : 1u) * sizeof(LmKvAccessError);
	if ( SparkGpuHostAlloc((void **)host, (size_t)bytes, SPARK_GPU_HOST_ALLOC_MAPPED | SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS )
	{
		*host = 0; *device = 0; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	memset(*host, 0, (size_t)bytes);
	if ( SparkGpuHostGetDevicePointer((void **)device, *host, 0u) != SPARK_GPU_SUCCESS )
	{
		(void)SparkGpuFreeHost(*host); *host = 0; *device = 0; SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline void FreeKvErrorN(LmKvAccessError **host, LmKvAccessError **device)
{
	if ( *host != 0 ) (void)SparkGpuFreeHost(*host);
	*host = 0; *device = 0;
}

static inline SparkStatus CheckKvErrorN(const char *tag, const LmKvAccessError *host, uint32_t count)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( !host ) return SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		const volatile LmKvAccessError *e = host + i;
		if ( e->error_code == 0u ) continue;
		fprintf(stderr, "%s: KV access error slot=%u code=%u kind=%u row=%u seq=%u pos=%u page=%u\n",
			tag, i, e->error_code, e->access_kind, e->row, e->sequence, e->position, e->page);
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkGpuStageCheckErrors(void *model)
{
	const CudaStageState *state = (const CudaStageState *)model;
	if ( !state ) return SPARK_STATUS_OK;
	const char *tag = state->kv_error_tag != 0 ? state->kv_error_tag : (state->spec != 0 ? state->spec->tag : "sparkpipe_gpu_stage");
	return CheckKvErrorN(tag, state->kv_error_host, 1u);
}

static inline SparkStatus SparkGpuStageAllocate(const SparkGpuStageSpec *spec, void *model)
{
	CudaStageState *state = (CudaStageState *)model;
	if ( spec->arrange != 0 ) { const SparkStatus st = spec->arrange(model); if ( st != SPARK_STATUS_OK ) return st; }
	if ( SparkGpuMalloc(&state->arena, state->arena_bytes) != SPARK_GPU_SUCCESS )
	{
		state->arena = 0;
		fprintf(stderr, "%s: the %llu-byte rank state could not be allocated\n", spec->tag, (unsigned long long)state->arena_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( SparkGpuMemset(state->arena, 0, state->arena_bytes) != SPARK_GPU_SUCCESS || spec->plan(model, (uint8_t *)state->arena, 0u) != state->arena_bytes )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	state->kv_error_tag = spec->tag;
	if ( CudaKvErrorN(&state->kv_error_host, &state->kv_error, 1u) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( spec->has_lanes != 0u )
	{
		if ( SparkGpuMalloc(&state->lane_arena, state->lane_bytes) != SPARK_GPU_SUCCESS )
		{
			state->lane_arena = 0;
			fprintf(stderr, "%s: the %llu-byte second lane state could not be allocated\n", spec->tag, (unsigned long long)state->lane_bytes);
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		if ( SparkGpuMemset(state->lane_arena, 0, state->lane_bytes) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		for ( uint32_t lane = 0u; lane < SPARK_STAGE_RUNNER_LANES; ++lane )
			if ( (state->lane_states[lane] = calloc(1u, spec->state_bytes)) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return spec->upload != 0 ? spec->upload(model) : SPARK_STATUS_OK;
}

static inline SparkStatus SparkGpuStageOpen(const SparkGpuStageSpec *spec, const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *g)
{
	const SparkStageRunnerConfiguration *conf = request->configuration;
	CudaStageState *state;
	SparkStatus status;
	if ( (spec->accepts != 0 && spec->accepts(conf) == 0u) || conf->stage_count != 1u || conf->tp_degree != spec->tp_degree ||
		conf->max_input_row_count == 0u || conf->state_budget_bytes == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (state = (CudaStageState *)calloc(1u, spec->state_bytes)) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*model = state;
	state->services = request->services; state->spec = spec;
	state->tp_degree = conf->tp_degree; state->tp_rank = conf->tp_rank; state->max_rows = conf->max_input_row_count;
	state->slots = conf->resident_sequence_capacity > conf->max_active_sequence_count ? conf->resident_sequence_capacity : conf->max_active_sequence_count;
	memset(g, 0, sizeof(*g));
	if ( spec->prepare != 0 && (status = spec->prepare(state, conf)) != SPARK_STATUS_OK ) return status;
	if ( spec->has_pack != 0u )
	{
		CudaStagePackStateC *ps = (CudaStagePackStateC *)state; uint32_t alignment = 0u;
		if ( (status = SparkNamedPackOpen(conf->rank_pack_path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, spec->pack_alignment, &ps->pack)) != SPARK_STATUS_OK ) return status;
		ps->pack_open = 1u; g->pack_bytes = ps->pack.file_bytes;
		if ( NamedNamedFormatU(&ps->pack, "alignment", &alignment) == SPARK_STATUS_OK && alignment != spec->pack_alignment ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	status = spec->config != 0 ? spec->config(state, conf) : SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK ) status = SparkGpuStageSize(spec, state);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( state->arena_bytes + state->lane_bytes > conf->state_budget_bytes )
	{
		fprintf(stderr, "%s: rank state %llu bytes (%llu for the second prefill lane) is over the %llu-byte budget (rows %u, slots %u)\n", spec->tag,
			(unsigned long long)(state->arena_bytes + state->lane_bytes), (unsigned long long)state->lane_bytes,
			(unsigned long long)conf->state_budget_bytes, state->max_rows, state->slots);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	g->hidden = spec->hidden; g->vocab = spec->vocab; g->total_layers = spec->layers; g->layer_count = spec->layers; g->rms_epsilon = spec->epsilon;
	CudaStageKvGeometryC(spec->kv, spec->kv_count, g);
	g->kv_shard.degree = state->tp_degree; g->kv_shard.rank = state->tp_rank; g->kv_shard.grain = 1u;
	if ( spec->recurrent_parts != 0 )
	{
		CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT];
		g->recurrent_bytes = CudaStageRecurrentBytes(parts, spec->recurrent_parts(state, parts));
	}
	g->head_norm_f32 = 1u;
	return spec->head != 0 ? spec->head(state, g) : SPARK_STATUS_OK;
}

static inline SparkStatus SparkGpuStageDenseManifest(void *model, const struct SparkWeightdManifest *manifest)
{
	return CudaStageDenseManifestCheck(((const CudaStageState *)model)->spec->tag, manifest);
}

static inline SparkStatus SparkGpuStageBind(void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geometry)
{
	CudaStagePackStateC *ps = (CudaStagePackStateC *)model;
	const SparkGpuStageSpec *spec = ((const CudaStageState *)model)->spec;
	CudaStageTensors tensors;
	char prefix[32];
	SparkStatus status;
	(void)geometry;
	memset(&tensors, 0, sizeof(tensors));
	status = spec->global_tensors != 0 ? spec->global_tensors(model, &tensors) : SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK ) status = CudaStageBindTensorsC(spec->tag, &ps->pack, lazy_pack, "", &tensors);
	if ( status != SPARK_STATUS_OK ) return spec->bind_refusal != 0 ? spec->bind_refusal(status) : SPARK_STATUS_PARSE_ERROR;
	for ( uint32_t i = 0u; i < spec->layers; ++i )
	{
		memset(&tensors, 0, sizeof(tensors));
		snprintf(prefix, sizeof(prefix), "layers.%u.", i);
		status = spec->layer_tensors(model, i, &tensors);
		if ( status == SPARK_STATUS_OK ) status = CudaStageBindTensorsC(spec->tag, &ps->pack, lazy_pack, prefix, &tensors);
		if ( status != SPARK_STATUS_OK ) return spec->bind_refusal != 0 ? spec->bind_refusal(status) : SPARK_STATUS_PARSE_ERROR;
		if ( spec->layer_bound != 0 && (status = spec->layer_bound(model, i)) != SPARK_STATUS_OK ) return status;
	}
	return SparkGpuStageAllocate(spec, model);
}

static inline void SparkGpuStageClose(void *model)
{
	CudaStageState *state = (CudaStageState *)model;
	if ( !state ) return;
	const SparkGpuStageSpec *spec = state->spec;
	if ( spec != 0 && spec->release != 0 ) spec->release(model);
	FreeKvErrorN(&state->kv_error_host, &state->kv_error);
	if ( state->arena != 0 ) (void)SparkGpuFree(state->arena);
	if ( state->lane_arena != 0 ) (void)SparkGpuFree(state->lane_arena);
	for ( uint32_t lane = 0u; lane < SPARK_STAGE_RUNNER_LANES; ++lane ) free(state->lane_states[lane]);
	if ( spec != 0 && spec->has_pack != 0u )
	{
		CudaStagePackStateC *ps = (CudaStagePackStateC *)model;
		if ( ps->pack_open != 0u ) SparkNamedPackClose(&ps->pack);
	}
	free(state);
}

static inline SparkStatus SparkGpuStageAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	const SparkGpuStageSpec *spec = ((const CudaStageState *)model)->spec;
	return CudaStageKvAttachC(spec->tag, spec->kv, spec->kv_count, model, kv);
}

static inline SparkStatus SparkGpuStageRecurrentCopy(void *model, uint32_t to_buffer, uint32_t slot, void *buffer, uint64_t bytes, SparkDeviceQueue *stream)
{
	const CudaStageState *state = (const CudaStageState *)model;
	CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT];
	return CudaStageRecurrentCopy(state->spec->tag, parts, state->spec->recurrent_parts != 0 ? state->spec->recurrent_parts(model, parts) : 0u, state->slots, to_buffer, slot, buffer, bytes, stream);
}

static inline SparkStatus SparkGpuStageResetSlot(void *model, uint32_t slot, SparkDeviceQueue *stream)
{
	const CudaStageState *state = (const CudaStageState *)model;
	CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT];
	return CudaStageRecurrentReset(parts, state->spec->recurrent_parts != 0 ? state->spec->recurrent_parts(model, parts) : 0u, state->slots, slot, stream);
}

static inline const void *SparkGpuStageProbeBuffers(void *model) { return model; }

static inline SparkStatus SparkGpuStageUnsupportedSideband(void *model, uint32_t to_buffer, const void *hidden, void *buffer, uint64_t bytes, uint32_t rows, SparkDeviceQueue *stream)
{
	(void)model; (void)to_buffer; (void)hidden; (void)buffer; (void)bytes; (void)rows; (void)stream;
	SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
}

static inline void SparkGpuStageLaneFold(void *model)
{
	CudaStageState *state = (CudaStageState *)model;
	if ( !state->spec->lane_counters_fold ) return;
	for ( uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l )
		if ( state->lane_bound[l] != 0u && state->lane_states[l] != 0 )
			state->spec->lane_counters_fold(model, state->lane_states[l], state->lane_base[l]);
}

static inline void SparkGpuStageReport(void *model, uint32_t rank)
{
	const SparkGpuStageSpec *spec = ((const CudaStageState *)model)->spec;
	CudaStageReportField fields[CUDA_STAGE_MAX_REPORT];
	SparkGpuStageLaneFold(model);
	CudaStageReport(spec->report_tag, rank, fields, spec->report_fields(model, fields));
}

static inline SparkStatus SparkGpuStageLane(void *model, uint32_t lane, const SparkStageRunnerStep *step, const SparkStageRunnerServices *services, void **lane_model)
{
	CudaStageState *state = (CudaStageState *)model;
	const SparkGpuStageSpec *spec = state->spec;
	const uint32_t ready = spec->lane_ready != 0 ? spec->lane_ready(model) : (state->lane_arena != 0 ? 1u : 0u);
	if ( lane >= SPARK_STAGE_RUNNER_LANES || !step || !services || !lane_model || !state->lane_states[lane] || ready == 0u )
		SPARK_FAIL(spec->lane_refusal != SPARK_STATUS_OK ? spec->lane_refusal : SPARK_STATUS_UNSUPPORTED);
	const SparkStatus status = spec->lane_admit != 0 ? spec->lane_admit(model, step) : (step->commit == 0u ? SPARK_STATUS_UNSUPPORTED : SPARK_STATUS_OK);
	if ( status != SPARK_STATUS_OK ) return status;
	SparkGpuStageLaneFold(model);
	CudaStageState *copy = (CudaStageState *)state->lane_states[lane];
	memcpy(copy, state, spec->state_bytes);
	copy->services = services;
	if ( lane != 0u )
	{
		if ( spec->plan(copy, (uint8_t *)state->lane_arena, lane) != state->lane_bytes ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		copy->kv_error = state->kv_error; copy->kv_error_host = state->kv_error_host;
		if ( spec->lane_shared_copy != 0 ) spec->lane_shared_copy(copy, state);
	}
	state->lane_bound[lane] = 1u;
	if ( spec->lane_counters_mark != 0 ) spec->lane_counters_mark(copy, state->lane_base[lane]);
	*lane_model = copy;
	return SPARK_STATUS_OK;
}
