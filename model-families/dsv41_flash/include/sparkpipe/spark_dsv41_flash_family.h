#pragma once

#include <stdint.h>

#include "sparkpipe/spark_dsv41_flash_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

typedef enum D41Part
{
	D41_ATTENTION_PART = 0u,
	D41_FFN_PART = 1u
} D41Part;

static inline uint32_t D41Ratio(uint32_t layer)
{
	return layer < 2u ? 0u : layer < 20u ? 2u : 1u;
}

static inline uint32_t D41KvSource(uint32_t layer)
{
	return layer == 2u || layer == 8u || layer == 14u || layer == 20u;
}

static inline uint32_t D41IndexSource(uint32_t layer)
{
	return D41KvSource(layer) || layer == 24u || layer == 28u || layer == 32u || layer == 36u;
}

static inline uint32_t D41Owner(uint32_t layer)
{
	return layer < 8u ? 2u : layer < 14u ? 8u : layer < 20u ? 14u : 20u;
}

static inline uint32_t D41CacheIndex(uint32_t layer)
{
	const uint32_t owner = D41Owner(layer);
	return owner == 2u ? 0u : owner == 8u ? 1u : owner == 14u ? 2u : 3u;
}

static inline int32_t D41EngramIndex(uint32_t layer)
{
	return layer == 1u ? 0 : layer == 14u ? 1 : -1;
}

typedef struct D41ScheduleOps
{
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

static inline SparkStatus D41ScheduleBodyC(const D41ScheduleOps *ops, void *state, void *frame, uint32_t index)
{
	const int32_t engram = D41EngramIndex(index);
	SparkStatus status = SPARK_STATUS_OK;
	if ( engram >= 0 )
		status = ops->engram(state, frame, (uint32_t)engram);
	if ( status == SPARK_STATUS_OK )
		status = ops->hyper_mix(state, frame, index, D41_ATTENTION_PART);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = ops->collapse_norm(state, frame, index, D41_ATTENTION_PART);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = ops->attention(state, frame, index);
	if ( status == SPARK_STATUS_OK )
		status = ops->attention_reduce(state, frame, index);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = ops->hyper_post(state, frame, D41_ATTENTION_PART);
	if ( status == SPARK_STATUS_OK )
		status = ops->hyper_mix(state, frame, index, D41_FFN_PART);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = ops->collapse_norm(state, frame, index, D41_FFN_PART);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = ops->moe(state, frame, index);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = ops->hyper_post(state, frame, D41_FFN_PART);
	if ( status == SPARK_STATUS_OK )
		status = ops->tap(state, frame, index);
	if ( status != SPARK_STATUS_OK )
		return status;
	return ops->finish(state, frame, index);
}

static inline SparkStatus D41ScheduleLayerC(const D41ScheduleOps *ops, void *state, void *frame, uint32_t index)
{
	SparkStatus status = ops->layer_rows(state, frame, index);
	if ( status == SPARK_STATUS_OK && ops->has_rows(frame) != 0u )
		status = D41ScheduleBodyC(ops, state, frame, index);
	ops->layer_end(state, frame, index, status);
	return status;
}

static inline SparkStatus D41ScheduleRun(const D41ScheduleOps *ops, void *state, const SparkStageRunnerStep *step, void *queue, void *frame)
{
	SparkStatus status = ops->begin(state, step, queue, frame);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( ops->has_waves != 0u )
	{
		uint32_t more = 1u;
		while ( status == SPARK_STATUS_OK )
		{
			status = ops->wave(state, frame, &more);
			if ( status != SPARK_STATUS_OK || more == 0u )
				break;
			for ( uint32_t index = 0u; index < SPARK_DSV41_FLASH_MODEL_LAYER_COUNT && status == SPARK_STATUS_OK; ++index )
				status = D41ScheduleLayerC(ops, state, frame, index);
			if ( status == SPARK_STATUS_OK )
				status = ops->wave_end(state, frame);
		}
	}
	else
	{
		for ( uint32_t index = 0u; index < SPARK_DSV41_FLASH_MODEL_LAYER_COUNT && status == SPARK_STATUS_OK; ++index )
			status = D41ScheduleLayerC(ops, state, frame, index);
	}
	return ops->end(state, frame, status);
}

#ifdef __cplusplus
template<class B, class = void>
struct D41HasWaves
{
	static constexpr bool kValue = false;
};

template<class B>
struct D41HasWaves<B, decltype((void)B::kWaves)>
{
	static constexpr bool kValue = B::kWaves;
};

template<class B>
struct D41Schedule
{
	using State = typename B::State;
	using Frame = typename B::Frame;

	static SparkStatus Body(State *state, Frame &frame, uint32_t index)
	{
		const int32_t engram = D41EngramIndex(index);
		SparkStatus status = SPARK_STATUS_OK;
		if ( engram >= 0 )
			status = B::Engram(state, frame, (uint32_t)engram);
		if ( status == SPARK_STATUS_OK )
			status = B::HyperMix(state, frame, index, D41_ATTENTION_PART);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::CollapseNorm(state, frame, index, D41_ATTENTION_PART);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::Attention(state, frame, index);
		if ( status == SPARK_STATUS_OK )
			status = B::AttentionReduce(state, frame, index);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::HyperPost(state, frame, D41_ATTENTION_PART);
		if ( status == SPARK_STATUS_OK )
			status = B::HyperMix(state, frame, index, D41_FFN_PART);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::CollapseNorm(state, frame, index, D41_FFN_PART);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::Moe(state, frame, index);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = B::HyperPost(state, frame, D41_FFN_PART);
		if ( status == SPARK_STATUS_OK )
			status = B::Tap(state, frame, index);
		if ( status != SPARK_STATUS_OK )
			return status;
		return B::Finish(state, frame, index);
	}

	static SparkStatus Begin(State *state, const SparkStageRunnerStep *step, void *queue, Frame *frame)
	{
		return B::Begin(state, step, queue, frame);
	}

	static SparkStatus Wave(State *state, Frame &frame, uint32_t *more)
	{
		return B::Wave(state, frame, more);
	}

	static SparkStatus WaveEnd(State *state, Frame &frame)
	{
		return B::WaveEnd(state, frame);
	}

	static SparkStatus Layer(State *state, Frame &frame, uint32_t index)
	{
		SparkStatus status = B::LayerRows(state, frame, index);
		if ( status == SPARK_STATUS_OK && B::HasRows(frame) )
			status = Body(state, frame, index);
		B::LayerEnd(state, frame, index, status);
		return status;
	}

	static SparkStatus End(State *state, Frame &frame, SparkStatus status)
	{
		return B::End(state, frame, status);
	}

	static SparkStatus Step(State *state, const SparkStageRunnerStep *step, void *queue)
	{
		Frame frame;
		SparkStatus status = Begin(state, step, queue, &frame);
		if ( status != SPARK_STATUS_OK )
			return status;
		if constexpr ( D41HasWaves<B>::kValue )
		{
			uint32_t more = 1u;
			while ( status == SPARK_STATUS_OK )
			{
				status = Wave(state, frame, &more);
				if ( status != SPARK_STATUS_OK || more == 0u )
					break;
				for ( uint32_t index = 0u; index < SPARK_DSV41_FLASH_MODEL_LAYER_COUNT && status == SPARK_STATUS_OK; ++index )
					status = Layer(state, frame, index);
				if ( status == SPARK_STATUS_OK )
					status = WaveEnd(state, frame);
			}
		}
		else
		{
			for ( uint32_t index = 0u; index < SPARK_DSV41_FLASH_MODEL_LAYER_COUNT && status == SPARK_STATUS_OK; ++index )
				status = Layer(state, frame, index);
		}
		return End(state, frame, status);
	}
};
#endif
