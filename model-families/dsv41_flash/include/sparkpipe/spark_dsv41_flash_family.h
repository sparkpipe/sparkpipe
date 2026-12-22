#pragma once

#include <stdint.h>

#include "sparkpipe/spark_dsv41_flash_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

typedef enum D41Part {
	D41_ATTENTION_PART = 0u,
	D41_FFN_PART = 1u
} D41Part;

static inline uint32_t D41Ratio(uint32_t layer)
{
	if (layer < 2u) {
		return 0u;
	}
	return layer < 20u ? 2u : 1u;
}

static inline uint32_t D41KvSource(uint32_t layer)
{
	return layer == 2u || layer == 8u || layer == 14u || layer == 20u;
}

static inline uint32_t D41IndexSource(uint32_t layer)
{
	if (D41KvSource(layer) != 0u) {
		return 1u;
	}
	return layer == 24u || layer == 28u || layer == 32u || layer == 36u;
}

static inline uint32_t D41Owner(uint32_t layer)
{
	if (layer < 8u) {
		return 2u;
	}
	if (layer < 14u) {
		return 8u;
	}
	return layer < 20u ? 14u : 20u;
}

static inline uint32_t D41CacheIndex(uint32_t layer)
{
	const uint32_t owner = D41Owner(layer);
	if (owner == 2u) {
		return 0u;
	}
	if (owner == 8u) {
		return 1u;
	}
	return owner == 14u ? 2u : 3u;
}

static inline int32_t D41EngramIndex(uint32_t layer)
{
	if (layer == 1u) {
		return 0;
	}
	return layer == 14u ? 1 : -1;
}

typedef struct D41ScheduleOps {
	uint32_t has_waves;
	SparkStatus (*begin)(void *state, const SparkStageRunnerStep *step, void *queue, void *frame);
	SparkStatus (*wave)(void *state, void *frame, uint32_t *more);
	SparkStatus (*wave_end)(void *state, void *frame);
	SparkStatus (*layer_rows)(void *state, void *frame, uint32_t index);
	uint32_t (*has_rows)(const void *frame);
	SparkStatus (*engram)(void *state, void *frame, uint32_t which);
	SparkStatus (*hyper_mix)(void *state, void *frame, uint32_t index, D41Part part);
	SparkStatus (*collapse_norm)(void *state, void *frame, uint32_t index, D41Part part);
	SparkStatus (*attention)(void *state, void *frame, uint32_t index);
	SparkStatus (*attention_reduce)(void *state, void *frame, uint32_t index);
	SparkStatus (*hyper_post)(void *state, void *frame, D41Part part);
	SparkStatus (*moe)(void *state, void *frame, uint32_t index);
	SparkStatus (*tap)(void *state, void *frame, uint32_t index);
	SparkStatus (*finish)(void *state, void *frame, uint32_t index);
	void (*layer_end)(void *state, void *frame, uint32_t index, SparkStatus status);
	SparkStatus (*end)(void *state, void *frame, SparkStatus status);
} D41ScheduleOps;

static inline SparkStatus d41_schedule_attn(
	const D41ScheduleOps *ops,
	void *state,
	void *frame,
	uint32_t index)
{
	const int32_t engram = D41EngramIndex(index);
	SparkStatus status = SPARK_STATUS_OK;
	if (engram >= 0) {
		status = ops->engram(state, frame, (uint32_t)engram);
	}
	if (status == SPARK_STATUS_OK) {
		status = ops->hyper_mix(state, frame, index, D41_ATTENTION_PART);
	}
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = ops->collapse_norm(state, frame, index, D41_ATTENTION_PART);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = ops->attention(state, frame, index);
	if (status == SPARK_STATUS_OK) {
		status = ops->attention_reduce(state, frame, index);
	}
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	return ops->hyper_post(state, frame, D41_ATTENTION_PART);
}

static inline SparkStatus D41ScheduleBodyC(
	const D41ScheduleOps *ops,
	void *state,
	void *frame,
	uint32_t index)
{
	SparkStatus status = d41_schedule_attn(ops, state, frame, index);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = ops->hyper_mix(state, frame, index, D41_FFN_PART);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = ops->collapse_norm(state, frame, index, D41_FFN_PART);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = ops->moe(state, frame, index);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = ops->hyper_post(state, frame, D41_FFN_PART);
	if (status == SPARK_STATUS_OK) {
		status = ops->tap(state, frame, index);
	}
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	return ops->finish(state, frame, index);
}

static inline SparkStatus D41ScheduleLayerC(
	const D41ScheduleOps *ops,
	void *state,
	void *frame,
	uint32_t index)
{
	SparkStatus status = ops->layer_rows(state, frame, index);
	if (status == SPARK_STATUS_OK && ops->has_rows(frame) != 0u) {
		status = D41ScheduleBodyC(ops, state, frame, index);
	}
	ops->layer_end(state, frame, index, status);
	return status;
}

static inline SparkStatus d41_run_layers(const D41ScheduleOps *ops, void *state, void *frame)
{
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t index;
	for (index = 0u; index < SPARK_DSV41_FLASH_MODEL_LAYER_COUNT && status == SPARK_STATUS_OK; ++index) {
		status = D41ScheduleLayerC(ops, state, frame, index);
	}
	return status;
}

static inline SparkStatus d41_run_waves(const D41ScheduleOps *ops, void *state, void *frame)
{
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t more = 1u;
	while (status == SPARK_STATUS_OK) {
		status = ops->wave(state, frame, &more);
		if (status != SPARK_STATUS_OK || more == 0u) {
			break;
		}
		status = d41_run_layers(ops, state, frame);
		if (status == SPARK_STATUS_OK) {
			status = ops->wave_end(state, frame);
		}
	}
	return status;
}

static inline SparkStatus D41ScheduleRun(
	const D41ScheduleOps *ops,
	void *state,
	const SparkStageRunnerStep *step,
	void *queue,
	void *frame)
{
	SparkStatus status = ops->begin(state, step, queue, frame);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = ops->has_waves != 0u
		? d41_run_waves(ops, state, frame)
		: d41_run_layers(ops, state, frame);
	return ops->end(state, frame, status);
}
