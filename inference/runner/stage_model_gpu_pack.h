#pragma once

#include <inttypes.h>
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
#include "inference/kernels/kv_shard.h"

#define CUDA_STAGE_SLICE_ALIGNMENT 256u
#define CUDA_STAGE_MAX_TENSORS 64u
#define CUDA_STAGE_MAX_RECURRENT 8u
#define CUDA_STAGE_MAX_REPORT 12u
#define CUDA_STAGE_MAX_COUNTERS 4u
#define CUDA_STAGE_REPORT_BYTES 512u
#define CUDA_STAGE_MAX_DEVICES 64u

#define CUDA_STAGE_ARRAY_LEN(a) (sizeof(a) / sizeof(*(a)))
#define CUDA_STAGE_PLACE(plan, base) \
	CudaStagePlaceN((plan), sizeof(plan) / sizeof((plan)[0]), (base))
#define CUDA_STAGE_PACK_EXPECT(tag, pack, checks) \
	CudaStagePackExpectN((tag), (pack), (checks), sizeof(checks) / sizeof((checks)[0]))
#define CUDA_STAGE_PACK_VALUES(pack, vals) \
	CudaStagePackValuesN((pack), (vals), sizeof(vals) / sizeof((vals)[0]))
#define CUDA_STAGE_REPORT_OUT(out, fields) \
	CudaStageReportOutN((out), (fields), sizeof(fields) / sizeof((fields)[0]))

struct SparkGpuStageSpec;

typedef struct CudaStageState
{
	const SparkStageRunnerServices *services;
	const struct SparkGpuStageSpec *spec;
	uint32_t tp_degree;
	uint32_t tp_rank;
	uint32_t max_rows;
	uint32_t slots;
	void *arena;
	void *lane_arena;
	uint64_t arena_bytes;
	uint64_t lane_bytes;
	void *lane_states[SPARK_STAGE_RUNNER_LANES];
	uint32_t lane_bound[SPARK_STAGE_RUNNER_LANES];
	uint64_t lane_base[SPARK_STAGE_RUNNER_LANES][CUDA_STAGE_MAX_COUNTERS];
	LmKvAccessError *kv_error;
	LmKvAccessError *kv_error_host;
	const char *kv_error_tag;
	uint32_t kv_attached;
} CudaStageState;

typedef struct CudaStagePackStateC
{
	CudaStageState base;
	uint32_t pack_open;
	SparkNamedPack pack;
} CudaStagePackStateC;

typedef CudaStagePackStateC CudaStagePackState;

typedef struct CudaStageSlice
{
	void **target;
	uint64_t bytes;
} CudaStageSlice;

typedef struct CudaStageRecurrent
{
	uint8_t *pool;
	uint64_t width;
	uint32_t layers;
} CudaStageRecurrent;

typedef struct CudaStageReportField
{
	const char *name;
	uint64_t value;
} CudaStageReportField;

typedef struct CudaStagePackValue
{
	const char *key;
	uint32_t *value;
} CudaStagePackValue;

typedef struct CudaStagePackCheck
{
	const char *key;
	uint32_t expected;
} CudaStagePackCheck;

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
	uint32_t count;
	uint32_t overflow;
} CudaStageTensors;

static inline void *gpu_stage_alloc_zero(size_t bytes)
{
	return calloc(1u, bytes);
}

static inline void gpu_stage_free_mem(void *ptr)
{
	free(ptr);
}

static inline uint32_t CudaStageTileShift(uint32_t tile_m)
{
	if ( tile_m == 128u )
		return 7u;
	if ( tile_m == 64u )
		return 6u;
	return tile_m == 32u ? 5u : 4u;
}

static inline uint32_t CudaStagePersistentBlocks(uint32_t sms, uint32_t smem_bytes)
{
	return smem_bytes <= 49152u ? sms * 2u : sms;
}

#define STAGE_TENSORS_ADD_SIG \
	CudaStageTensors *t, const char *name, const char *kind, uint64_t bytes, \
	const void **field, uint32_t rows
static inline void CudaStageTensorsAdd(STAGE_TENSORS_ADD_SIG)
{
	if ( t->count == CUDA_STAGE_MAX_TENSORS )
	{
		t->overflow = 1u;
		return;
	}
	CudaStageTensor *e = &t->entries[t->count++];
	snprintf(e->name, sizeof(e->name), "%s", name);
	e->kind = kind;
	e->bytes = bytes;
	e->field = field;
	e->rows = rows;
}

#define STAGE_TENSORS_SCALED_SIG \
	CudaStageTensors *t, const char *name, const char *suffix, const char *kind, \
	uint64_t bytes, const void **field, uint32_t rows
static inline void CudaStageTensorsAddScaled(STAGE_TENSORS_SCALED_SIG)
{
	char scaled[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(scaled, sizeof(scaled), "%s%s", name, suffix);
	CudaStageTensorsAdd(t, scaled, kind, bytes, field, rows);
}

#define STAGE_FP8_BLOCK_SIG \
	CudaStageTensors *t, const char *name, uint64_t rows, uint32_t columns, \
	uint32_t block, const void **weight, const void **scale, uint32_t check_rows
static inline void CudaAddFp8Block(STAGE_FP8_BLOCK_SIG)
{
	if ( block == 0u )
	{
		t->overflow = 1u;
		return;
	}
	const uint64_t scale_cols = ((uint64_t)columns + block - 1u) / block;
	CudaStageTensorsAdd(t, name, "fp8_e4m3", rows * columns, weight, check_rows);
	CudaStageTensorsAddScaled(
		t, name, ".scale", "f32", rows * scale_cols * sizeof(float), scale, check_rows);
}
#define CudaStageTensorsAddFp8Block CudaAddFp8Block

#define STAGE_FP8_CHECK_SIG \
	CudaStageTensors *t, const char *tag, uint32_t layer, const char *name, \
	uint64_t rows, uint32_t columns, uint32_t block, const void **weight, const void **scale
static inline SparkStatus CudaCheckFp8Block(STAGE_FP8_CHECK_SIG)
{
	if ( block == 0u || columns % block != 0u )
	{
		fprintf(stderr, "%s: layer %u %s has %u columns, not whole %u-column fp8 blocks\n",
			tag, layer, name, columns, block);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	CudaAddFp8Block(t, name, rows, columns, block, weight, scale, 0u);
	return SPARK_STATUS_OK;
}
#define CudaStageTensorsAddFp8BlockChecked CudaCheckFp8Block

static inline SparkStatus CudaStagePackValuesN(
	const SparkNamedPack *pack, const CudaStagePackValue *values, size_t count)
{
	for ( size_t i = 0u; i < count; ++i )
	{
		if ( SparkNamedPackConfigU32(pack, values[i].key, values[i].value) != SPARK_STATUS_OK )
			return SPARK_STATUS_PARSE_ERROR;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStagePackExpectN(
	const char *tag, const SparkNamedPack *pack, const CudaStagePackCheck *checks, size_t count)
{
	for ( size_t i = 0u; i < count; ++i )
	{
		uint32_t got = 0u;
		if ( SparkNamedPackConfigU32(pack, checks[i].key, &got) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( got != checks[i].expected )
		{
			fprintf(stderr, "%s: pack %s=%u, expected %u\n",
				tag, checks[i].key, got, checks[i].expected);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
	}
	return SPARK_STATUS_OK;
}

static inline bool CudaStagePrefillWave(const SparkStageRunnerStep *step)
{
	return step->commit != 0u && step->last_rows_only != 0u && step->tree == 0u;
}

static inline bool CudaStagePrefillUnified(const SparkStageRunnerStep *step)
{
	return CudaStagePrefillWave(step) && step->sequences == 1u;
}

static inline SparkStatus CudaCheckTreeBegin(
	const SparkStageRunnerStep *step, bool needs_recurrent, const void *snapshots)
{
	if ( step->tree == 0u )
		return SPARK_STATUS_OK;
	const bool base_bad = step->commit != 0u || step->sequences != 1u || !step->slots;
	const bool fork_bad = !step->fork_positions || !step->slot_offsets;
	const bool rec_ptrs_bad = !step->parent_rows || !step->state_loads || !step->state_saves;
	const bool rec_bad = needs_recurrent && (rec_ptrs_bad || !snapshots);
	if ( base_bad || fork_bad || rec_bad )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return SPARK_STATUS_OK;
}
#define CudaStageCheckTreeBeginC CudaCheckTreeBegin

static inline SparkStatus CudaStageKeepRowsCheck(
	const CudaStageState *state, const SparkStageRunnerStep *step, const uint32_t *kept)
{
	if ( !state || !step || !kept )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const bool rows_bad = step->rows == 0u || step->rows > state->max_rows;
	const bool seqs_bad = step->sequences == 0u || step->sequences > state->slots;
	if ( rows_bad || seqs_bad )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree != 0u )
	{
		const bool tree_meta = state->kv_attached == 0u || step->commit != 0u || step->sequences != 1u;
		const bool tree_idx = !step->slots || !step->sequence_of_row || !step->sequence_row_indices;
		if ( tree_meta || tree_idx )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaCheckTapEntries(const SparkStageRunnerTapPlan *plan, uint32_t layers)
{
	if ( !plan || plan->entry_count > SPARK_STAGE_RUNNER_TAP_MAX_ENTRIES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < plan->entry_count; ++i )
	{
		const SparkStageRunnerTapEntry *ent = &plan->entries[i];
		const bool is_final = ent->form == SPARK_STAGE_RUNNER_TAP_FORM_FINAL;
		const bool is_layer = ent->form == SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT && ent->layer < layers;
		if ( !is_final && !is_layer )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

#define STAGE_TAP_APPLY_SIG \
	const char *tag, const char *detail, const SparkStageRunnerTapPlan *plan, \
	int16_t *tap_output, uint32_t layers, uint16_t **tap_slab, uint64_t *tap_stride, \
	uint32_t *has_output
static inline SparkStatus CudaApplyTapPlan(STAGE_TAP_APPLY_SIG)
{
	const SparkStatus check = CudaCheckTapEntries(plan, layers);
	if ( check != SPARK_STATUS_OK )
		return check;
	uint32_t active = 0u;
	for ( uint32_t l = 0u; l < layers; ++l )
		tap_output[l] = -1;
	for ( uint32_t i = 0u; i < plan->entry_count; ++i )
	{
		if ( plan->entries[i].form == SPARK_STAGE_RUNNER_TAP_FORM_FINAL )
			continue;
		tap_output[plan->entries[i].layer] = (int16_t)i;
		active = 1u;
	}
	*tap_slab = plan->capture != 0u ? plan->slab : 0;
	*tap_stride = plan->row_stride_elements;
	if ( has_output != 0 )
		*has_output = active;
	if ( detail != 0 && detail[0] != '\0' )
		fprintf(stderr, "%s: taps entries=%u capture=%u; %s\n",
			tag, plan->entry_count, plan->capture, detail);
	else
		fprintf(stderr, "%s: taps entries=%u capture=%u\n",
			tag, plan->entry_count, plan->capture);
	return SPARK_STATUS_OK;
}
#define CudaStageTapPlanApplyC CudaApplyTapPlan

#define STAGE_PREFILL_RUN_SIG \
	void *ctx, uint32_t run_index, uint32_t seq_id, uint32_t row0, \
	uint32_t count, uint32_t old_ctx
typedef void (*CudaStagePrefillRunFn)(STAGE_PREFILL_RUN_SIG);

static inline uint32_t CudaAdvancePrefillRun(
	const SparkStageRunnerStep *step, uint32_t r0, uint32_t seq_id, uint32_t old_ctx)
{
	uint32_t r = r0 + 1u;
	while ( r < step->rows &&
			step->host_sequence_of_row[r] == seq_id &&
			step->host_positions[r] == old_ctx + (r - r0) )
		++r;
	return r;
}

static inline bool CudaScanPrefillRuns(
	const SparkStageRunnerStep *step, uint32_t max_seqs, uint32_t *count_out,
	CudaStagePrefillRunFn on_run, void *ctx)
{
	const uint32_t rows = step->rows;
	if ( step->sequences == 0u || step->sequences > max_seqs )
		return false;
	const bool no_host = !step->host_positions || !step->host_sequence_of_row;
	if ( step->sequences == 1u && no_host )
	{
		if ( step->gather_context < rows )
			return false;
		on_run(ctx, 0u, 0u, 0u, rows, step->gather_context - rows);
		*count_out = 1u;
		return true;
	}
	if ( no_host )
		return false;
	uint32_t r = 0u;
	uint32_t s = 0u;
	while ( r < rows && s < step->sequences )
	{
		const uint32_t seq_id = step->host_sequence_of_row[r];
		const uint32_t old_ctx = step->host_positions[r];
		const uint32_t next_r = CudaAdvancePrefillRun(step, r, seq_id, old_ctx);
		on_run(ctx, s++, seq_id, r, next_r - r, old_ctx);
		r = next_r;
	}
	*count_out = s;
	return r == rows && s == step->sequences;
}
#define CudaStageScanPrefillRunsC CudaScanPrefillRuns

static inline uint64_t CudaStageRecordStride(
	uint32_t max_rows, uint64_t record_floats, uint32_t hidden)
{
	const uint64_t unit = (uint64_t)hidden * sizeof(uint16_t) / sizeof(float);
	return ((uint64_t)max_rows * record_floats + unit - 1u) / unit * unit;
}

static inline uint32_t CudaStageReportOutN(
	CudaStageReportField *out, const CudaStageReportField *fields, size_t count)
{
	for ( size_t i = 0u; i < count; ++i )
		out[i] = fields[i];
	return (uint32_t)count;
}

static inline uint64_t CudaStagePlaceN(const CudaStageSlice *slices, size_t count, uint8_t *base)
{
	uint64_t cursor = 0u;
	for ( size_t i = 0u; i < count; ++i )
	{
		const uint64_t mask = (uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
		cursor = (cursor + mask) & ~mask;
		if ( base != 0 )
			*slices[i].target = slices[i].bytes != 0u ? base + cursor : 0;
		cursor += slices[i].bytes;
	}
	return cursor;
}

static inline uint32_t CudaStageStandardReport(
	const CudaStageState *state, CudaStageReportField *fields,
	uint32_t ffn_rows, uint32_t expert_first)
{
	const CudaStageReportField report[] = {
		{ "arena_bytes", state->arena_bytes },
		{ "slots", state->slots },
		{ "rows", state->max_rows },
		{ "ffn_rows", ffn_rows },
		{ "expert_first", expert_first }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void CudaStageRowState(const CudaStageState *state, uint32_t layer, uint32_t phase)
{
	if ( state->services->row_state != 0 )
		state->services->row_state(state->services->context, layer, phase);
}

static inline void CudaStageLayerDone(const CudaStageState *state, uint32_t layer)
{
	if ( state->services->layer_done != 0 )
		state->services->layer_done(state->services->context, layer);
}

static inline uint64_t CudaStageRecurrentBytes(const CudaStageRecurrent *parts, uint32_t count)
{
	uint64_t bytes = 0u;
	for ( uint32_t p = 0u; p < count; ++p )
		bytes += parts[p].width * parts[p].layers;
	return bytes;
}

static inline void CudaStageReport(
	const char *tag, uint32_t rank, const CudaStageReportField *fields, uint32_t count)
{
	char line[CUDA_STAGE_REPORT_BYTES];
	int32_t used = (int32_t)snprintf(line, sizeof(line), "%s rank=%u", tag, rank);
	for ( uint32_t i = 0u; i < count && used > 0 && (size_t)used < sizeof(line); ++i )
	{
		used += (int32_t)snprintf(
			line + used, sizeof(line) - (size_t)used,
			" %s=%" PRIu64, fields[i].name, fields[i].value);
	}
	fprintf(stderr, "%s\n", line);
}

static inline SparkStatus CudaCheckTensorRows(
	const char *tag, const SparkNamedPack *pack, const char *key, const CudaStageTensor *tensor)
{
	if ( tensor->rows == 0u )
		return SPARK_STATUS_OK;
	uint64_t offset = 0u;
	uint64_t bytes = 0u;
	uint32_t rows = 0u;
	if ( SparkNamedPackTensorRange(pack, tag, key, tensor->kind, &offset, &bytes, &rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( rows != tensor->rows )
	{
		fprintf(stderr, "%s: pack tensor %s has %u rows, the model needs %u\n",
			tag, key, rows, tensor->rows);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageBindTensorsC(
	const char *tag, const SparkNamedPack *pack, SparkWeightdLazyPack *lazy_pack,
	const char *prefix, const CudaStageTensors *tensors)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	if ( tensors->overflow != 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t i = 0u; i < tensors->count; ++i )
	{
		const CudaStageTensor *tensor = &tensors->entries[i];
		const void *bound = 0;
		snprintf(key, sizeof(key), "%s%s", prefix, tensor->name);
		const SparkStatus row_st = CudaCheckTensorRows(tag, pack, key, tensor);
		if ( row_st != SPARK_STATUS_OK )
			return row_st;
		const SparkStatus status = SparkNamedPackBindSized(
			pack, lazy_pack, tag, key, tensor->kind, tensor->bytes, &bound);
		*tensor->field = bound;
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageHeadRangesC(
	const char *tag, const SparkNamedPack *pack, SparkStageRunnerModelGeometry *g,
	bool tied, bool prenormed)
{
	const SparkStatus emb = SparkNamedPackTensorRange(
		pack, tag, "embed", "bf16", &g->embed_offset, &g->embed_bytes, &g->embed_rows);
	if ( emb != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( !prenormed )
	{
		const SparkStatus hn = SparkNamedPackTensorRange(
			pack, tag, "head_norm", "f32", &g->head_norm_offset, &g->head_norm_bytes, 0);
		if ( hn != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if ( tied )
	{
		g->head_offset = g->embed_offset;
		g->head_bytes = g->embed_bytes;
		g->head_rows = g->embed_rows;
		return SPARK_STATUS_OK;
	}
	if ( SparkNamedPackTensorRange(
			pack, tag, "head", "bf16", &g->head_offset, &g->head_bytes, &g->head_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

#define STAGE_HEAD_CHECK_SIG \
	const char *tag, const SparkNamedPack *pack, uint32_t tp_degree, uint32_t vocab, \
	uint32_t hidden, SparkStageRunnerModelGeometry *g, bool tied, bool prenormed, \
	bool check_vocab_rows
static inline SparkStatus CudaStageHeadCheckC(STAGE_HEAD_CHECK_SIG)
{
	if ( tp_degree == 0u || (check_vocab_rows && (vocab % tp_degree) != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( CudaStageHeadRangesC(tag, pack, g, tied, prenormed) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	const uint32_t vocab_rows = vocab / tp_degree;
	const bool rows_bad = check_vocab_rows && (g->embed_rows != vocab_rows || g->head_rows != vocab_rows);
	const bool embed_bad = g->embed_bytes != (uint64_t)g->embed_rows * hidden * sizeof(uint16_t);
	const bool head_bad = g->head_bytes != (uint64_t)g->head_rows * hidden * sizeof(uint16_t);
	const bool norm_bad = !prenormed && g->head_norm_bytes != (uint64_t)hidden * sizeof(float);
	if ( rows_bad || embed_bad || head_bad || norm_bad )
	{
		fprintf(stderr,
			"%s: pack embed %u rows %" PRIu64 " bytes, head %u rows %" PRIu64
			" bytes, head norm %" PRIu64 " bytes do not match the stage geometry\n",
			tag, g->embed_rows, g->embed_bytes, g->head_rows, g->head_bytes, g->head_norm_bytes);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageDenseManifestCheck(
	const char *tag, const struct SparkWeightdManifest *manifest)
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
	uint32_t pool;
	uint32_t layers;
	uint32_t first;
	uint32_t page_slots;
	uint32_t page_bytes;
	uint32_t slot_bytes;
	uint64_t offset;
	size_t views_offset;
	SparkStatus (*shard_of)(const void *state, const SparkStageRunnerKv *kv, SparkKvShard *shard);
} CudaStageKvViewDesc;

static inline uint32_t CudaStageKvLayersC(
	const CudaStageKvViewDesc *descs, uint32_t count, uint32_t pool)
{
	uint32_t layers = 0u;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( descs[i].pool == pool && descs[i].layers > layers )
			layers = descs[i].layers;
	}
	return layers;
}

static inline uint64_t CudaKvPageBytes(
	const CudaStageKvViewDesc *descs, uint32_t count, uint32_t pool)
{
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( descs[i].pool == pool )
			return descs[i].page_bytes;
	}
	return 0u;
}
#define CudaStageKvPageBytesC CudaKvPageBytes

static inline void CudaStageKvGeometryC(
	const CudaStageKvViewDesc *descs, uint32_t count, SparkStageRunnerModelGeometry *g)
{
	g->kv_layer_count = CudaStageKvLayersC(descs, count, 0u);
	g->kv_layer_page_bytes = CudaKvPageBytes(descs, count, 0u);
	g->kv_second_layer_count = CudaStageKvLayersC(descs, count, 1u);
	g->kv_second_layer_page_bytes = CudaKvPageBytes(descs, count, 1u);
}

static inline SparkStatus CudaInitKvDescViews(
	const CudaStageKvViewDesc *d, void *model, const SparkStageRunnerKv *kv)
{
	CudaStageState *state = (CudaStageState *)model;
	uint8_t *pool = d->pool == 0u ? kv->pool : kv->second_pool;
	const uint64_t stride = d->pool == 0u ? kv->layer_stride_bytes : kv->second_layer_stride_bytes;
	LmKvShardView *views = (LmKvShardView *)((uint8_t *)model + d->views_offset);
	SparkKvShard shard = kv->context_shard;
	if ( d->shard_of != 0 && d->shard_of(model, kv, &shard) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t l = 0u; l < d->layers; ++l )
	{
		const int32_t rc = LmKvShardViewInitC(
			&views[d->first + l], d->page_slots, 1u, pool + (uint64_t)l * stride + d->offset,
			kv->page_table, kv->page_table_stride, kv->sequence_count,
			kv->pool_page_count, state->kv_error, shard);
		if ( rc != 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageKvAttachC(
	const char *tag, const CudaStageKvViewDesc *descs, uint32_t count,
	void *model, const SparkStageRunnerKv *kv)
{
	CudaStageState *state = (CudaStageState *)model;
	const uint32_t l0 = CudaStageKvLayersC(descs, count, 0u);
	const uint32_t l1 = CudaStageKvLayersC(descs, count, 1u);
	const uint64_t p0 = CudaKvPageBytes(descs, count, 0u);
	const uint64_t p1 = CudaKvPageBytes(descs, count, 1u);
	const bool p0_bad = !kv || kv->layer_count != l0 || kv->layer_page_bytes != p0;
	const bool p1_cols = !kv || !kv->second_pool || kv->second_layer_count != l1;
	const bool p1_bad = l1 != 0u && (p1_cols || kv->second_layer_page_bytes != p1);
	if ( p0_bad || kv->sequence_count > state->slots || p1_bad )
	{
		if ( kv != 0 )
		{
			fprintf(stderr,
				"%s: KV attach refused: %u+%u layers of %" PRIu64 "+%" PRIu64
				"-byte pages for %u sequences; the stage holds %u+%u of %" PRIu64 "+%" PRIu64 " for %u\n",
				tag, kv->layer_count, kv->second_layer_count, kv->layer_page_bytes,
				kv->second_layer_page_bytes, kv->sequence_count, l0, l1, p0, p1, state->slots);
		}
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for ( uint32_t i = 0u; i < count; ++i )
	{
		const SparkStatus st = CudaInitKvDescViews(&descs[i], model, kv);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	state->kv_attached = 1u;
	return SPARK_STATUS_OK;
}
