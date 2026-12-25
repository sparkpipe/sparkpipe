#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

typedef SparkStatus (*SparkRowLayoutLaneOrdinalFunction)(void *context, uint32_t lane_id, uint32_t *ordinal_out);
typedef uint32_t (*SparkRowLayoutRowRegimeFunction)(void *context, uint32_t row);

typedef struct SparkRowLayoutDenseLaneContext {
	uint32_t lane_count;
} SparkRowLayoutDenseLaneContext;

typedef struct SparkRowLayoutDirectLaneContext {
	const uint32_t *ordinals;
	uint32_t capacity;
} SparkRowLayoutDirectLaneContext;

typedef struct SparkRowOrdinal {
	SparkRowLayoutLaneOrdinalFunction fn;
	void *ctx;
} SparkRowOrdinal;

typedef struct SparkRowRegime {
	SparkRowLayoutRowRegimeFunction fn;
	void *ctx;
} SparkRowRegime;

typedef struct SparkRowBatch {
	uint32_t first, count;
	const uint32_t *lanes;
} SparkRowBatch;

typedef struct SparkRowGroupOut {
	uint32_t *row_begin, *row_indices, *cursor;
} SparkRowGroupOut;

static inline SparkStatus SparkRowDenseLaneOrdinal(void *context, uint32_t lane_id, uint32_t *ordinal_out)
{
	const SparkRowLayoutDenseLaneContext *dense = (const SparkRowLayoutDenseLaneContext *)context;
	if (dense == 0 || ordinal_out == 0 || lane_id >= dense->lane_count) return SPARK_STATUS_INVALID_ARGUMENT;
	*ordinal_out = lane_id;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkRowInitDirectMap(
	SparkRowLayoutDirectLaneContext *context, uint32_t *ordinals, uint32_t capacity,
	const uint32_t *lane_ids, uint32_t lane_count)
{
	uint32_t index, lane;
	if (context == 0 || ordinals == 0 || capacity == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
	if (lane_ids == 0 || lane_count == 0u || lane_count > capacity) return SPARK_STATUS_INVALID_ARGUMENT;
	for (index = 0u; index < capacity; index++) ordinals[index] = UINT32_MAX;
	for (lane = 0u; lane < lane_count; lane++) {
		index = lane_ids[lane];
		if (index >= capacity || ordinals[index] != UINT32_MAX) return SPARK_STATUS_INVALID_ARGUMENT;
		ordinals[index] = lane;
	}
	context->ordinals = ordinals;
	context->capacity = capacity;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkRowDirectLaneOrdinal(void *context, uint32_t lane_id, uint32_t *ordinal_out)
{
	const SparkRowLayoutDirectLaneContext *direct = (const SparkRowLayoutDirectLaneContext *)context;
	if (direct == 0 || ordinal_out == 0) return SPARK_STATUS_INVALID_ARGUMENT;
	if (lane_id >= direct->capacity || direct->ordinals[lane_id] == UINT32_MAX) return SPARK_STATUS_INVALID_ARGUMENT;
	*ordinal_out = direct->ordinals[lane_id];
	return SPARK_STATUS_OK;
}

static inline uint32_t spark_row_wave_ordered(
	uint32_t row, uint32_t wave, uint32_t ordinal, uint32_t prev_wave, uint32_t prev_ordinal)
{
	if (row == 0u || wave > prev_wave) return 1u;
	return (wave == prev_wave && ordinal > prev_ordinal) ? 1u : 0u;
}

static inline SparkStatus SparkRowCheckRoundMajor(
	SparkRowBatch b, uint32_t lane_count, SparkRowOrdinal ord,
	uint32_t *occurrence_counts, uint32_t *last_rows)
{
	uint32_t lane, ordinal, previous_ordinal = 0u, previous_wave = 0u, row;
	if (b.count < lane_count || lane_count == 0u || b.lanes == 0) return SPARK_STATUS_INVALID_ARGUMENT;
	if (ord.fn == 0 || occurrence_counts == 0 || last_rows == 0) return SPARK_STATUS_INVALID_ARGUMENT;
	for (lane = 0u; lane < lane_count; lane++) {
		occurrence_counts[lane] = 0u;
		last_rows[lane] = UINT32_MAX;
		if (ord.fn(ord.ctx, b.lanes[lane], &ordinal) != SPARK_STATUS_OK || ordinal != lane)
			return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (row = 0u; row < b.count; row++) {
		uint32_t wave;
		if (ord.fn(ord.ctx, b.lanes[row], &ordinal) != SPARK_STATUS_OK || ordinal >= lane_count)
			return SPARK_STATUS_INVALID_ARGUMENT;
		wave = occurrence_counts[ordinal]++;
		if (spark_row_wave_ordered(row, wave, ordinal, previous_wave, previous_ordinal) == 0u)
			return SPARK_STATUS_INVALID_ARGUMENT;
		last_rows[ordinal] = row;
		previous_wave = wave;
		previous_ordinal = ordinal;
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t SparkRowRoundWaveRows(
	uint32_t first_row, uint32_t row_count, const uint32_t *row_lane_ids,
	SparkRowLayoutLaneOrdinalFunction ordinal_function, void *ordinal_context)
{
	uint32_t count, current, next;
	if (first_row >= row_count || row_lane_ids == 0 || ordinal_function == 0) return 0u;
	if (ordinal_function(ordinal_context, row_lane_ids[first_row], &current) != SPARK_STATUS_OK) return 0u;
	count = 1u;
	while (first_row + count < row_count) {
		if (ordinal_function(ordinal_context, row_lane_ids[first_row + count], &next) != SPARK_STATUS_OK ||
			next <= current) break;
		current = next;
		count++;
	}
	return count;
}

static inline uint32_t SparkRowLayoutRoundRegime(
	SparkRowLayoutRowRegimeFunction regime_function, void *regime_context, uint32_t first_row, uint32_t count)
{
	uint32_t index, regime = 0u;
	for (index = 0u; index < count; index++) {
		uint32_t value = regime_function(regime_context, first_row + index);
		if (value > regime) regime = value;
	}
	return regime;
}

static inline uint32_t SparkRowSpanWaveRows(
	SparkRowBatch b, SparkRowOrdinal ord, SparkRowRegime reg, uint32_t maximum_rows)
{
	uint32_t count = SparkRowRoundWaveRows(b.first, b.count, b.lanes, ord.fn, ord.ctx);
	uint32_t regime;
	if (count == 0u || reg.fn == 0) return count;
	regime = SparkRowLayoutRoundRegime(reg.fn, reg.ctx, b.first, count);
	while (b.first + count < b.count && count < maximum_rows) {
		uint32_t round = SparkRowRoundWaveRows(b.first + count, b.count, b.lanes, ord.fn, ord.ctx);
		if (round == 0u || count + round > maximum_rows) break;
		if (SparkRowLayoutRoundRegime(reg.fn, reg.ctx, b.first + count, round) != regime) break;
		count += round;
	}
	return count;
}

static inline SparkStatus SparkRowLaneMajorOrder(
	uint32_t row_count, const uint32_t *row_lane_ids, uint32_t *order)
{
	uint32_t first, row, count = 0u;
	if (row_count == 0u || row_lane_ids == 0 || order == 0) return SPARK_STATUS_INVALID_ARGUMENT;
	for (first = 0u; first < row_count; first++) {
		uint32_t lane = row_lane_ids[first];
		for (row = 0u; row < first && row_lane_ids[row] != lane; row++) {}
		if (row != first) continue;
		for (row = first; row < row_count; row++) {
			if (row_lane_ids[row] == lane) order[count++] = row;
		}
	}
	return count == row_count ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline uint32_t spark_row_same_lane_regime(
	const uint32_t *row_lane_ids, uint32_t first_row, uint32_t candidate_row,
	SparkRowRegime reg, uint32_t regime)
{
	if (row_lane_ids[candidate_row] != row_lane_ids[first_row]) return 0u;
	return (reg.fn == 0 || reg.fn(reg.ctx, candidate_row) == regime) ? 1u : 0u;
}

static inline uint32_t SparkRowLaneWaveRows(SparkRowBatch b, SparkRowRegime reg, uint32_t maximum_rows)
{
	uint32_t count, regime;
	if (b.first >= b.count || b.lanes == 0 || maximum_rows == 0u) return 0u;
	regime = reg.fn != 0 ? reg.fn(reg.ctx, b.first) : 0u;
	count = 1u;
	while (b.first + count < b.count && count < maximum_rows) {
		if (spark_row_same_lane_regime(b.lanes, b.first, b.first + count, reg, regime) == 0u) break;
		count++;
	}
	return count;
}

static inline uint32_t SparkRowPackedWaveRows(
	SparkRowBatch b, SparkRowRegime reg, uint32_t maximum_rows, uint32_t maximum_spans)
{
	uint32_t count = SparkRowLaneWaveRows(b, reg, maximum_rows), spans, regime;
	if (count == 0u || maximum_spans == 0u) return count;
	regime = reg.fn != 0 ? reg.fn(reg.ctx, b.first) : 0u;
	for (spans = 1u; spans < maximum_spans && count < maximum_rows; spans++) {
		uint32_t next = b.first + count, span;
		SparkRowBatch sub = { next, b.count, b.lanes };
		if (next >= b.count || b.lanes[next] == b.lanes[next - 1u]) break;
		if (reg.fn != 0 && reg.fn(reg.ctx, next) != regime) break;
		span = SparkRowLaneWaveRows(sub, reg, maximum_rows - count);
		if (next + span < b.count && b.lanes[next + span] == b.lanes[next]) break;
		count += span;
	}
	return count;
}

static inline SparkStatus spark_row_prefix_cursors(uint32_t lane_count, uint32_t *row_begin, uint32_t *cursor)
{
	for (uint32_t lane = 0u; lane < lane_count; lane++) {
		if (row_begin[lane + 1u] == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
		row_begin[lane + 1u] += row_begin[lane];
		cursor[lane] = row_begin[lane];
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkRowLayoutGroupRows(
	SparkRowBatch b, uint32_t lane_count, SparkRowOrdinal ord, SparkRowGroupOut out)
{
	uint32_t lane;
	if (b.count < lane_count || lane_count == 0u || b.lanes == 0) return SPARK_STATUS_INVALID_ARGUMENT;
	if (ord.fn == 0 || out.row_begin == 0 || out.row_indices == 0 || out.cursor == 0)
		return SPARK_STATUS_INVALID_ARGUMENT;
	for (lane = 0u; lane <= lane_count; lane++) out.row_begin[lane] = 0u;
	for (uint32_t row = 0u; row < b.count; row++) {
		if (ord.fn(ord.ctx, b.lanes[row], &lane) != SPARK_STATUS_OK || lane >= lane_count)
			return SPARK_STATUS_INVALID_ARGUMENT;
		out.row_begin[lane + 1u]++;
	}
	if (spark_row_prefix_cursors(lane_count, out.row_begin, out.cursor) != SPARK_STATUS_OK)
		return SPARK_STATUS_INVALID_ARGUMENT;
	for (uint32_t row = 0u; row < b.count; row++) {
		if (ord.fn(ord.ctx, b.lanes[row], &lane) != SPARK_STATUS_OK || lane >= lane_count)
			return SPARK_STATUS_INVALID_ARGUMENT;
		out.row_indices[out.cursor[lane]++] = row;
	}
	return SPARK_STATUS_OK;
}
