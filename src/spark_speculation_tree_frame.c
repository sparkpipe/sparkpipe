#include "sparkpipe/spark_speculation_tree_frame.h"

#include <string.h>

#include "sparkpipe/spark_error_site.h"

static uint64_t stf_round_up(uint64_t value, uint32_t grain)
{
	if (grain > 1u && value != 0u) {
		return (1ull + (value - 1ull) / grain) * (uint64_t)grain;
	}
	return value;
}

static uint32_t stf_req_valid(
	const SparkSpecTreeReq *req, const SparkSpeculationTreeLayout *layout)
{
	if (req == 0 || layout == 0 || req->parent_rows == 0 || req->token_ids == 0) {
		return 0u;
	}
	if (req->rows == 0u || req->rows > SPARK_SPECULATION_TREE_FRAME_MAX_ROWS) {
		return 0u;
	}
	return req->parent_rows[0] == SPARK_SPECULATION_TREE_FRAME_NO_ROW ? 1u : 0u;
}

static uint32_t stf_has_dup_sibling(
	const SparkSpecTreeReq *req, uint32_t parent, uint32_t row)
{
	uint32_t sib;
	for (sib = parent + 1u; sib < row; sib++) {
		if (req->parent_rows[sib] == parent &&
			req->token_ids[sib] == req->token_ids[row]) {
			return 1u;
		}
	}
	return 0u;
}

static SparkStatus stf_attach_row(
	const SparkSpecTreeReq *req,
	SparkSpeculationTreeLayout *layout,
	uint32_t *first_child,
	uint32_t row)
{
	uint32_t parent = req->parent_rows[row];
	if (parent >= row || stf_has_dup_sibling(req, parent, row) != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	layout->row[row].depth = (uint16_t)(layout->row[parent].depth + 1u);
	if (first_child[parent] == SPARK_SPECULATION_TREE_FRAME_NO_ROW) {
		if (parent != row - 1u) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		first_child[parent] = row;
		layout->row[row].branch = layout->row[parent].branch;
		layout->row[row].fork_position = layout->row[parent].fork_position;
	} else {
		if (layout->row[parent].branch != 0u ||
			layout->branches >= SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		layout->branches++;
		layout->row[row].branch = (uint16_t)layout->branches;
		layout->row[row].fork_position = req->anchor_position + layout->row[row].depth;
	}
	if (layout->row[row].depth > layout->max_depth) {
		layout->max_depth = layout->row[row].depth;
	}
	if (layout->row[row].branch == 0u) {
		layout->trunk_depth = layout->row[row].depth;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus stf_assign_slots(
	SparkSpeculationTreeLayout *layout, uint32_t slot_grain)
{
	uint64_t depth_span = (uint64_t)layout->max_depth + 1u;
	uint64_t stride64 = stf_round_up(depth_span, slot_grain);
	uint64_t max_stride = (UINT64_MAX - depth_span) / (layout->branches + 1u);
	uint32_t row, extent = 0u;
	if (stride64 > UINT32_MAX || stride64 > max_stride) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ((uint64_t)layout->anchor_position +
		(uint64_t)layout->branches * stride64 + depth_span > UINT32_MAX) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	layout->stride = (uint32_t)stride64;
	for (row = 0u; row < layout->rows; row++) {
		SparkSpeculationTreeRow *entry = &layout->row[row];
		entry->slot_offset = entry->branch * layout->stride;
		entry->slot = layout->anchor_position + entry->depth + entry->slot_offset;
		if (entry->branch == 0u) {
			entry->fork_position = layout->anchor_position + entry->depth + 1u;
		}
		if (entry->depth + entry->slot_offset > extent) {
			extent = entry->depth + entry->slot_offset;
		}
	}
	layout->context = layout->anchor_position + extent + 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkSpecTreeBuild(
	const SparkSpecTreeReq *req, SparkSpeculationTreeLayout *layout)
{
	uint32_t first_child[SPARK_SPECULATION_TREE_FRAME_MAX_ROWS];
	uint32_t row;
	if (stf_req_valid(req, layout) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(layout, 0, sizeof(*layout));
	layout->rows = req->rows;
	layout->anchor_position = req->anchor_position;
	for (row = 0u; row < req->rows; row++) {
		first_child[row] = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
	}
	for (row = 1u; row < req->rows; row++) {
		SparkStatus st = stf_attach_row(req, layout, first_child, row);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return stf_assign_slots(layout, req->slot_grain);
}

SparkStatus SparkSpeculationTreeLayoutMatches(
	const SparkSpeculationTreeLayout *layout,
	const uint64_t *positions,
	const uint32_t *slots,
	uint32_t rows)
{
	uint32_t row;
	if (layout == 0 || positions == 0 || slots == 0 || rows != layout->rows) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (row = 0u; row < rows; row++) {
		uint64_t want_pos = (uint64_t)layout->anchor_position + layout->row[row].depth;
		if (positions[row] != want_pos || slots[row] != layout->row[row].slot) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	return SPARK_STATUS_OK;
}

uint32_t SparkSpeculationTreeIsChain(const uint32_t *parent_rows, uint32_t rows)
{
	uint32_t row;
	if (parent_rows == 0 || rows == 0u ||
		parent_rows[0] != SPARK_SPECULATION_TREE_FRAME_NO_ROW) {
		return 0u;
	}
	for (row = 1u; row < rows; row++) {
		if (parent_rows[row] != row - 1u) {
			return 0u;
		}
	}
	return 1u;
}

static uint32_t stf_path_args_valid(
	const uint32_t *parents,
	const uint32_t *inputs,
	const uint32_t *outputs,
	uint32_t rows,
	const uint32_t *path_rows)
{
	if (parents == 0 || inputs == 0 || outputs == 0 || path_rows == 0) {
		return 0u;
	}
	if (rows == 0u || rows > SPARK_SPECULATION_TREE_FRAME_MAX_ROWS) {
		return 0u;
	}
	return parents[0] == SPARK_SPECULATION_TREE_FRAME_NO_ROW ? 1u : 0u;
}

uint32_t SparkSpeculationTreeResolvePath(
	const uint32_t *parent_rows,
	const uint32_t *input_token_ids,
	const uint32_t *output_token_ids,
	uint32_t rows,
	uint32_t *path_rows)
{
	uint32_t depth[SPARK_SPECULATION_TREE_FRAME_MAX_ROWS];
	uint8_t accepted[SPARK_SPECULATION_TREE_FRAME_MAX_ROWS];
	uint32_t row, deepest = 0u, length;
	if (stf_path_args_valid(parent_rows, input_token_ids, output_token_ids, rows, path_rows) == 0u) {
		return 0u;
	}
	depth[0] = 0u;
	accepted[0] = 1u;
	for (row = 1u; row < rows; row++) {
		uint32_t parent = parent_rows[row];
		if (parent >= row) {
			return 0u;
		}
		depth[row] = depth[parent] + 1u;
		accepted[row] = (accepted[parent] != 0u &&
			output_token_ids[parent] == input_token_ids[row]) ? 1u : 0u;
		if (accepted[row] != 0u && depth[row] > depth[deepest]) {
			deepest = row;
		}
	}
	length = depth[deepest] + 1u;
	for (row = deepest; length != 0u; row = parent_rows[row]) {
		path_rows[--length] = row;
	}
	return depth[deepest] + 1u;
}
