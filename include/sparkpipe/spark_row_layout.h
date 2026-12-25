#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

typedef SparkStatus (*SparkRowLayoutLaneOrdinalFunction)(
	void *context,
	uint32_t lane_id,
	uint32_t *ordinal_out);

typedef struct SparkRowLayoutDenseLaneContext {
	uint32_t lane_count;
} SparkRowLayoutDenseLaneContext;

typedef struct SparkRowLayoutDirectLaneContext {
	const uint32_t *ordinals;
	uint32_t capacity;
} SparkRowLayoutDirectLaneContext;

static inline SparkStatus SparkRowLayoutDenseLaneOrdinal(
	void *context,
	uint32_t lane_id,
	uint32_t *ordinal_out)
{
	const SparkRowLayoutDenseLaneContext *dense = (const SparkRowLayoutDenseLaneContext *)context;
	if (dense == 0 || ordinal_out == 0 || lane_id >= dense->lane_count) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	*ordinal_out = lane_id;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkRowLayoutDirectLaneMapInitialize(
	SparkRowLayoutDirectLaneContext *context,
	uint32_t *ordinals,
	uint32_t capacity,
	const uint32_t *lane_ids,
	uint32_t lane_count)
{
	uint32_t index;
	uint32_t lane;
	if (context == 0 || ordinals == 0 || capacity == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (lane_ids == 0 || lane_count == 0u || lane_count > capacity) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (index = 0u; index < capacity; index++) {
		ordinals[index] = UINT32_MAX;
	}
	for (lane = 0u; lane < lane_count; lane++) {
		index = lane_ids[lane];
		if (index >= capacity || ordinals[index] != UINT32_MAX) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		ordinals[index] = lane;
	}
	context->ordinals = ordinals;
	context->capacity = capacity;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkRowLayoutDirectLaneOrdinal(
	void *context,
	uint32_t lane_id,
	uint32_t *ordinal_out)
{
	const SparkRowLayoutDirectLaneContext *direct = (const SparkRowLayoutDirectLaneContext *)context;
	if (direct == 0 || ordinal_out == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (lane_id >= direct->capacity || direct->ordinals[lane_id] == UINT32_MAX) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	*ordinal_out = direct->ordinals[lane_id];
	return SPARK_STATUS_OK;
}

static inline uint32_t spark_row_wave_ordered(
	uint32_t row,
	uint32_t wave,
	uint32_t ordinal,
	uint32_t prev_wave,
	uint32_t prev_ordinal)
{
	if (row == 0u || wave > prev_wave) {
		return 1u;
	}
	return (wave == prev_wave && ordinal > prev_ordinal) ? 1u : 0u;
}

static inline SparkStatus SparkRowLayoutValidateRoundMajor(
	uint32_t row_count,
	uint32_t lane_count,
	const uint32_t *row_lane_ids,
	SparkRowLayoutLaneOrdinalFunction ordinal_function,
	void *ordinal_context,
	uint32_t *occurrence_counts,
	uint32_t *last_rows)
{
	uint32_t lane;
	uint32_t ordinal;
	uint32_t previous_ordinal = 0u;
	uint32_t previous_wave = 0u;
	uint32_t row;
	if (row_count < lane_count || lane_count == 0u || row_lane_ids == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (ordinal_function == 0 || occurrence_counts == 0 || last_rows == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (lane = 0u; lane < lane_count; lane++) {
		occurrence_counts[lane] = 0u;
		last_rows[lane] = UINT32_MAX;
		if (ordinal_function(ordinal_context, row_lane_ids[lane], &ordinal) != SPARK_STATUS_OK ||
			ordinal != lane) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
	}
	for (row = 0u; row < row_count; row++) {
		uint32_t wave;
		if (ordinal_function(ordinal_context, row_lane_ids[row], &ordinal) != SPARK_STATUS_OK ||
			ordinal >= lane_count) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		wave = occurrence_counts[ordinal]++;
		if (spark_row_wave_ordered(row, wave, ordinal, previous_wave, previous_ordinal) == 0u) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		last_rows[ordinal] = row;
		previous_wave = wave;
		previous_ordinal = ordinal;
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t SparkRowLayoutRoundMajorWaveRowCount(
	uint32_t first_row,
	uint32_t row_count,
	const uint32_t *row_lane_ids,
	SparkRowLayoutLaneOrdinalFunction ordinal_function,
	void *ordinal_context)
{
	uint32_t count;
	uint32_t current;
	uint32_t next;
	if (first_row >= row_count || row_lane_ids == 0 || ordinal_function == 0) {
		return 0u;
	}
	if (ordinal_function(ordinal_context, row_lane_ids[first_row], &current) != SPARK_STATUS_OK) {
		return 0u;
	}
	count = 1u;
	while (first_row + count < row_count) {
		if (ordinal_function(ordinal_context, row_lane_ids[first_row + count], &next) != SPARK_STATUS_OK ||
			next <= current) {
			break;
		}
		current = next;
		count++;
	}
	return count;
}

typedef uint32_t (*SparkRowLayoutRowRegimeFunction)(void *context, uint32_t row);

static inline uint32_t SparkRowLayoutRoundRegime(
	SparkRowLayoutRowRegimeFunction regime_function,
	void *regime_context,
	uint32_t first_row,
	uint32_t count)
{
	uint32_t index;
	uint32_t regime = 0u;
	for (index = 0u; index < count; index++) {
		uint32_t value = regime_function(regime_context, first_row + index);
		if (value > regime) {
			regime = value;
		}
	}
	return regime;
}

static inline uint32_t SparkRowLayoutRoundSpanWaveRowCount(
	uint32_t first_row,
	uint32_t row_count,
	const uint32_t *row_lane_ids,
	SparkRowLayoutLaneOrdinalFunction ordinal_function,
	void *ordinal_context,
	SparkRowLayoutRowRegimeFunction regime_function,
	void *regime_context,
	uint32_t maximum_rows)
{
	uint32_t count = SparkRowLayoutRoundMajorWaveRowCount(
		first_row, row_count, row_lane_ids, ordinal_function, ordinal_context);
	uint32_t regime;
	if (count == 0u || regime_function == 0) {
		return count;
	}
	regime = SparkRowLayoutRoundRegime(regime_function, regime_context, first_row, count);
	while (first_row + count < row_count && count < maximum_rows) {
		uint32_t round = SparkRowLayoutRoundMajorWaveRowCount(
			first_row + count, row_count, row_lane_ids, ordinal_function, ordinal_context);
		if (round == 0u || count + round > maximum_rows) {
			break;
		}
		if (SparkRowLayoutRoundRegime(regime_function, regime_context, first_row + count, round) != regime) {
			break;
		}
		count += round;
	}
	return count;
}

static inline SparkStatus SparkRowLayoutLaneMajorOrder(
	uint32_t row_count,
	const uint32_t *row_lane_ids,
	uint32_t *order)
{
	uint32_t first;
	uint32_t row;
	uint32_t count = 0u;
	if (row_count == 0u || row_lane_ids == 0 || order == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (first = 0u; first < row_count; first++) {
		uint32_t lane = row_lane_ids[first];
		for (row = 0u; row < first && row_lane_ids[row] != lane; row++) {
		}
		if (row != first) {
			continue;
		}
		for (row = first; row < row_count; row++) {
			if (row_lane_ids[row] == lane) {
				order[count++] = row;
			}
		}
	}
	return count == row_count ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline uint32_t spark_row_same_lane_regime(
	const uint32_t *row_lane_ids,
	uint32_t first_row,
	uint32_t candidate_row,
	SparkRowLayoutRowRegimeFunction regime_function,
	void *regime_context,
	uint32_t regime)
{
	if (row_lane_ids[candidate_row] != row_lane_ids[first_row]) {
		return 0u;
	}
	return (regime_function == 0 || regime_function(regime_context, candidate_row) == regime)
		? 1u : 0u;
}

static inline uint32_t SparkRowLayoutLaneSpanWaveRowCount(
	uint32_t first_row,
	uint32_t row_count,
	const uint32_t *row_lane_ids,
	SparkRowLayoutRowRegimeFunction regime_function,
	void *regime_context,
	uint32_t maximum_rows)
{
	uint32_t count;
	uint32_t regime;
	if (first_row >= row_count || row_lane_ids == 0 || maximum_rows == 0u) {
		return 0u;
	}
	regime = regime_function != 0 ? regime_function(regime_context, first_row) : 0u;
	count = 1u;
	while (first_row + count < row_count && count < maximum_rows) {
		if (spark_row_same_lane_regime(
				row_lane_ids, first_row, first_row + count,
				regime_function, regime_context, regime) == 0u) {
			break;
		}
		count++;
	}
	return count;
}

static inline uint32_t SparkRowLayoutPackedSpanWaveRowCount(
	uint32_t first_row,
	uint32_t row_count,
	const uint32_t *row_lane_ids,
	SparkRowLayoutRowRegimeFunction regime_function,
	void *regime_context,
	uint32_t maximum_rows,
	uint32_t maximum_spans)
{
	uint32_t count = SparkRowLayoutLaneSpanWaveRowCount(
		first_row, row_count, row_lane_ids, regime_function, regime_context, maximum_rows);
	uint32_t spans;
	uint32_t regime;
	if (count == 0u || maximum_spans == 0u) {
		return count;
	}
	regime = regime_function != 0 ? regime_function(regime_context, first_row) : 0u;
	for (spans = 1u; spans < maximum_spans && count < maximum_rows; spans++) {
		uint32_t next = first_row + count;
		uint32_t span;
		if (next >= row_count || row_lane_ids[next] == row_lane_ids[next - 1u]) {
			break;
		}
		if (regime_function != 0 && regime_function(regime_context, next) != regime) {
			break;
		}
		span = SparkRowLayoutLaneSpanWaveRowCount(
			next, row_count, row_lane_ids, regime_function, regime_context, maximum_rows - count);
		if (next + span < row_count && row_lane_ids[next + span] == row_lane_ids[next]) {
			break;
		}
		count += span;
	}
	return count;
}

static inline uint32_t spark_row_group_args_ok(
	uint32_t rc, uint32_t lc, const uint32_t *ids,
	SparkRowLayoutLaneOrdinalFunction fn, uint32_t *rb, uint32_t *ri, uint32_t *cur) {
	if (rc < lc || lc == 0u || ids == 0) { return 0u; }
	if (fn == 0 || rb == 0) { return 0u; }
	return (ri != 0 && cur != 0) ? 1u : 0u;
}
static inline SparkStatus SparkRowLayoutGroupRows(
	uint32_t row_count, uint32_t lane_count, const uint32_t *row_lane_ids,
	SparkRowLayoutLaneOrdinalFunction ordinal_function, void *ordinal_context,
	uint32_t *row_begin, uint32_t *row_indices, uint32_t *cursor) {
	uint32_t row, lane;
	if (spark_row_group_args_ok(row_count, lane_count, row_lane_ids,
		ordinal_function, row_begin, row_indices, cursor) == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (lane = 0u; lane <= lane_count; lane++) {
		row_begin[lane] = 0u;
	}
	for (row = 0u; row < row_count; row++) {
		if (ordinal_function(ordinal_context, row_lane_ids[row], &lane) != SPARK_STATUS_OK ||
			lane >= lane_count) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		row_begin[lane + 1u]++;
	}
	for (lane = 0u; lane < lane_count; lane++) {
		if (row_begin[lane + 1u] == 0u) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		row_begin[lane + 1u] += row_begin[lane];
		cursor[lane] = row_begin[lane];
	}
	for (row = 0u; row < row_count; row++) {
		if (ordinal_function(ordinal_context, row_lane_ids[row], &lane) != SPARK_STATUS_OK ||
			lane >= lane_count) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		row_indices[cursor[lane]++] = row;
	}
	return SPARK_STATUS_OK;
}
