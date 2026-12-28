#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

typedef SparkStatus (*SparkRowLayoutLaneOrdinalFunction)(
	void *context,
	uint32_t lane_id,
	uint32_t *ordinal_out);

typedef uint32_t (*SparkRowLayoutRowRegimeFunction)(void *context, uint32_t row);

typedef struct SparkRowLayoutDenseLaneContext {
	uint32_t lane_count;
} SparkRowLayoutDenseLaneContext;

typedef struct SparkRowLayoutDirectLaneContext {
	const uint32_t *ordinals;
	uint32_t capacity;
} SparkRowLayoutDirectLaneContext;

typedef struct SparkRowValidateReq {
	uint32_t row_count;
	uint32_t lane_count;
	const uint32_t *row_lane_ids;
	SparkRowLayoutLaneOrdinalFunction ordinal_function;
	void *ordinal_context;
	uint32_t *occurrence_counts;
	uint32_t *last_rows;
} SparkRowValidateReq;

typedef struct SparkRowRoundSpanReq {
	uint32_t first_row;
	uint32_t row_count;
	const uint32_t *row_lane_ids;
	SparkRowLayoutLaneOrdinalFunction ordinal_function;
	void *ordinal_context;
	SparkRowLayoutRowRegimeFunction regime_function;
	void *regime_context;
	uint32_t maximum_rows;
} SparkRowRoundSpanReq;

typedef struct SparkRowLaneSpanReq {
	uint32_t first_row;
	uint32_t row_count;
	const uint32_t *row_lane_ids;
	SparkRowLayoutRowRegimeFunction regime_function;
	void *regime_context;
	uint32_t maximum_rows;
	uint32_t maximum_spans;
} SparkRowLaneSpanReq;

typedef struct SparkRowGroupReq {
	uint32_t row_count;
	uint32_t lane_count;
	const uint32_t *row_lane_ids;
	SparkRowLayoutLaneOrdinalFunction ordinal_function;
	void *ordinal_context;
	uint32_t *row_begin;
	uint32_t *row_indices;
	uint32_t *cursor;
} SparkRowGroupReq;

static inline SparkStatus SparkRowDenseOrdinal(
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
#define SparkRowLayoutDenseLaneOrdinal SparkRowDenseOrdinal

static inline SparkStatus SparkRowDirectMapInit(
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
#define SparkRowLayoutDirectLaneMapInitialize SparkRowDirectMapInit

static inline SparkStatus SparkRowDirectOrdinal(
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
#define SparkRowLayoutDirectLaneOrdinal SparkRowDirectOrdinal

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

static inline SparkStatus SparkRowValidateRound(const SparkRowValidateReq *req)
{
	uint32_t lane;
	uint32_t ordinal;
	uint32_t previous_ordinal = 0u;
	uint32_t previous_wave = 0u;
	uint32_t row;
	if (req == 0 || req->row_count < req->lane_count || req->lane_count == 0u || req->row_lane_ids == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (req->ordinal_function == 0 || req->occurrence_counts == 0 || req->last_rows == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (lane = 0u; lane < req->lane_count; lane++) {
		req->occurrence_counts[lane] = 0u;
		req->last_rows[lane] = UINT32_MAX;
		if (req->ordinal_function(req->ordinal_context, req->row_lane_ids[lane], &ordinal) != SPARK_STATUS_OK ||
			ordinal != lane) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
	}
	for (row = 0u; row < req->row_count; row++) {
		uint32_t wave;
		if (req->ordinal_function(req->ordinal_context, req->row_lane_ids[row], &ordinal) != SPARK_STATUS_OK ||
			ordinal >= req->lane_count) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		wave = req->occurrence_counts[ordinal]++;
		if (spark_row_wave_ordered(row, wave, ordinal, previous_wave, previous_ordinal) == 0u) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		req->last_rows[ordinal] = row;
		previous_wave = wave;
		previous_ordinal = ordinal;
	}
	return SPARK_STATUS_OK;
}
#define SparkRowLayoutValidateRoundMajor(rc, lc, ids, fn, ctx, occ, last) \
	SparkRowValidateRound(&(const SparkRowValidateReq){ \
		(rc), (lc), (ids), (fn), (ctx), (occ), (last)})

static inline uint32_t SparkRowRoundWaveRows(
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
#define SparkRowLayoutRoundMajorWaveRowCount SparkRowRoundWaveRows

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

static inline uint32_t SparkRowRoundSpanRows(const SparkRowRoundSpanReq *req)
{
	uint32_t count;
	uint32_t regime;
	if (req == 0) {
		return 0u;
	}
	count = SparkRowRoundWaveRows(
		req->first_row, req->row_count, req->row_lane_ids,
		req->ordinal_function, req->ordinal_context);
	if (count == 0u || req->regime_function == 0) {
		return count;
	}
	regime = SparkRowLayoutRoundRegime(
		req->regime_function, req->regime_context, req->first_row, count);
	while (req->first_row + count < req->row_count && count < req->maximum_rows) {
		uint32_t round = SparkRowRoundWaveRows(
			req->first_row + count, req->row_count, req->row_lane_ids,
			req->ordinal_function, req->ordinal_context);
		if (round == 0u || count + round > req->maximum_rows) {
			break;
		}
		if (SparkRowLayoutRoundRegime(
				req->regime_function, req->regime_context,
				req->first_row + count, round) != regime) {
			break;
		}
		count += round;
	}
	return count;
}
#define SparkRowLayoutRoundSpanWaveRowCount(fr, rc, ids, ofn, octx, rfn, rctx, maxr) \
	SparkRowRoundSpanRows(&(const SparkRowRoundSpanReq){ \
		(fr), (rc), (ids), (ofn), (octx), (rfn), (rctx), (maxr)})

static inline SparkStatus SparkRowLaneMajorOrder(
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
#define SparkRowLayoutLaneMajorOrder SparkRowLaneMajorOrder

static inline uint32_t spark_row_same_regime(
	const SparkRowLaneSpanReq *req,
	uint32_t candidate_row,
	uint32_t regime)
{
	if (req->row_lane_ids[candidate_row] != req->row_lane_ids[req->first_row]) {
		return 0u;
	}
	return (req->regime_function == 0 ||
		req->regime_function(req->regime_context, candidate_row) == regime)
		? 1u : 0u;
}

static inline uint32_t SparkRowLaneSpanRows(const SparkRowLaneSpanReq *req)
{
	uint32_t count;
	uint32_t regime;
	if (req == 0 || req->first_row >= req->row_count || req->row_lane_ids == 0 || req->maximum_rows == 0u) {
		return 0u;
	}
	regime = req->regime_function != 0 ? req->regime_function(req->regime_context, req->first_row) : 0u;
	count = 1u;
	while (req->first_row + count < req->row_count && count < req->maximum_rows) {
		if (spark_row_same_regime(req, req->first_row + count, regime) == 0u) {
			break;
		}
		count++;
	}
	return count;
}
#define SparkRowLayoutLaneSpanWaveRowCount(fr, rc, ids, rfn, rctx, maxr) \
	SparkRowLaneSpanRows(&(const SparkRowLaneSpanReq){ \
		(fr), (rc), (ids), (rfn), (rctx), (maxr), 0u})

static inline uint32_t SparkRowPackedSpanRows(const SparkRowLaneSpanReq *req)
{
	uint32_t count = SparkRowLaneSpanRows(req);
	uint32_t spans;
	uint32_t regime;
	if (count == 0u || req->maximum_spans == 0u) {
		return count;
	}
	regime = req->regime_function != 0 ? req->regime_function(req->regime_context, req->first_row) : 0u;
	for (spans = 1u; spans < req->maximum_spans && count < req->maximum_rows; spans++) {
		uint32_t next = req->first_row + count;
		SparkRowLaneSpanReq sub;
		uint32_t span;
		if (next >= req->row_count || req->row_lane_ids[next] == req->row_lane_ids[next - 1u]) {
			break;
		}
		if (req->regime_function != 0 && req->regime_function(req->regime_context, next) != regime) {
			break;
		}
		sub = *req;
		sub.first_row = next;
		sub.maximum_rows = req->maximum_rows - count;
		span = SparkRowLaneSpanRows(&sub);
		if (next + span < req->row_count && req->row_lane_ids[next + span] == req->row_lane_ids[next]) {
			break;
		}
		count += span;
	}
	return count;
}
#define SparkRowLayoutPackedSpanWaveRowCount(fr, rc, ids, rfn, rctx, maxr, maxs) \
	SparkRowPackedSpanRows(&(const SparkRowLaneSpanReq){ \
		(fr), (rc), (ids), (rfn), (rctx), (maxr), (maxs)})

static inline uint32_t spark_row_group_ok(const SparkRowGroupReq *req)
{
	if (req == 0 || req->row_count < req->lane_count || req->lane_count == 0u || req->row_lane_ids == 0) {
		return 0u;
	}
	if (req->ordinal_function == 0 || req->row_begin == 0) {
		return 0u;
	}
	return (req->row_indices != 0 && req->cursor != 0) ? 1u : 0u;
}

static inline SparkStatus SparkRowGroup(const SparkRowGroupReq *req)
{
	uint32_t row;
	uint32_t lane;
	if (spark_row_group_ok(req) == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (lane = 0u; lane <= req->lane_count; lane++) {
		req->row_begin[lane] = 0u;
	}
	for (row = 0u; row < req->row_count; row++) {
		if (req->ordinal_function(req->ordinal_context, req->row_lane_ids[row], &lane) != SPARK_STATUS_OK ||
			lane >= req->lane_count) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		req->row_begin[lane + 1u]++;
	}
	for (lane = 0u; lane < req->lane_count; lane++) {
		if (req->row_begin[lane + 1u] == 0u) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		req->row_begin[lane + 1u] += req->row_begin[lane];
		req->cursor[lane] = req->row_begin[lane];
	}
	for (row = 0u; row < req->row_count; row++) {
		if (req->ordinal_function(req->ordinal_context, req->row_lane_ids[row], &lane) != SPARK_STATUS_OK ||
			lane >= req->lane_count) {
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
		req->row_indices[req->cursor[lane]++] = row;
	}
	return SPARK_STATUS_OK;
}
#define SparkRowLayoutGroupRows(rc, lc, ids, ofn, octx, rb, ri, cur) \
	SparkRowGroup(&(const SparkRowGroupReq){ \
		(rc), (lc), (ids), (ofn), (octx), (rb), (ri), (cur)})
