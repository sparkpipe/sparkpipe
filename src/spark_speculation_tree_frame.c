#include "sparkpipe/spark_speculation_tree_frame.h"

#include <string.h>

#include "sparkpipe/spark_error_site.h"

static uint64_t TreeRoundUp(uint64_t value, uint32_t grain)
{
	return (grain > 1u && value != 0u ? (1ull + (value - 1ull) / grain) * (uint64_t)grain : value);
}

static int32_t TreeHasDup(const uint32_t *parents, const uint32_t *tokens, uint32_t parent, uint32_t row)
{
	uint32_t sib;
	for (sib = parent + 1u; sib < row; sib++)
		if (parents[sib] == parent && tokens[sib] == tokens[row])
			return 1;
	return 0;
}

static SparkStatus TreeAddRow(SparkSpeculationTreeLayout *layout, uint32_t *first_child, uint32_t parent, uint32_t row)
{
	SparkSpeculationTreeRow *cur = &layout->row[row];
	const SparkSpeculationTreeRow *par = &layout->row[parent];
	cur->depth = par->depth + 1u;
	if (first_child[parent] == SPARK_SPECULATION_TREE_FRAME_NO_ROW) {
		if (parent != row - 1u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		first_child[parent] = row;
		cur->branch = par->branch;
		cur->fork_position = par->fork_position;
	} else {
		if (par->branch != 0u || layout->branches >= SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		layout->branches++;
		cur->branch = layout->branches;
		cur->fork_position = layout->anchor_position + cur->depth;
	}
	if (cur->depth > layout->max_depth) layout->max_depth = cur->depth;
	if (cur->branch == 0u) layout->trunk_depth = cur->depth;
	return SPARK_STATUS_OK;
}

static SparkStatus TreeAssignSlots(SparkSpeculationTreeLayout *layout, uint32_t slot_grain)
{
	uint64_t stride64 = TreeRoundUp((uint64_t)layout->max_depth + 1u, slot_grain);
	uint32_t row, extent = 0u;
	uint64_t max_stride = (UINT64_MAX - layout->max_depth - 1u) / (layout->branches + 1u);
	uint64_t max_pos;
	if (stride64 > UINT32_MAX || stride64 > max_stride)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	max_pos = (uint64_t)layout->anchor_position + (uint64_t)layout->branches * stride64 + layout->max_depth + 1u;
	if (max_pos > UINT32_MAX) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	layout->stride = (uint32_t)stride64;
	for (row = 0u; row < layout->rows; row++) {
		SparkSpeculationTreeRow *entry = &layout->row[row];
		entry->slot_offset = entry->branch * layout->stride;
		entry->slot = layout->anchor_position + entry->depth + entry->slot_offset;
		if (entry->branch == 0u) entry->fork_position = layout->anchor_position + entry->depth + 1u;
		if (entry->depth + entry->slot_offset > extent) extent = entry->depth + entry->slot_offset;
	}
	layout->context = layout->anchor_position + extent + 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkSpeculationTreeLayoutBuild(
	const uint32_t *parent_rows, const uint32_t *token_ids, uint32_t rows,
	uint32_t anchor_position, uint32_t slot_grain, SparkSpeculationTreeLayout *layout)
{
	uint32_t first_child[SPARK_SPECULATION_TREE_FRAME_MAX_ROWS];
	uint32_t row;
	if (parent_rows == 0 || token_ids == 0 || layout == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (rows == 0u || rows > SPARK_SPECULATION_TREE_FRAME_MAX_ROWS ||
		parent_rows[0] != SPARK_SPECULATION_TREE_FRAME_NO_ROW)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(layout, 0, sizeof(*layout));
	layout->rows = rows;
	layout->anchor_position = anchor_position;
	for (row = 0u; row < rows; row++)
		first_child[row] = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
	for (row = 1u; row < rows; row++) {
		uint32_t parent = parent_rows[row];
		SparkStatus status;
		if (parent >= row || TreeHasDup(parent_rows, token_ids, parent, row))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		status = TreeAddRow(layout, first_child, parent, row);
		if (status != SPARK_STATUS_OK) return status;
	}
	return TreeAssignSlots(layout, slot_grain);
}

SparkStatus SparkSpeculationTreeLayoutMatches(
	const SparkSpeculationTreeLayout *layout, const uint64_t *positions, const uint32_t *slots, uint32_t rows)
{
	uint32_t row;
	if (layout == 0 || positions == 0 || slots == 0 || rows != layout->rows)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (row = 0u; row < rows; row++) {
		uint64_t want_pos = (uint64_t)layout->anchor_position + layout->row[row].depth;
		if (positions[row] != want_pos || slots[row] != layout->row[row].slot)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

uint32_t SparkSpeculationTreeIsChain(const uint32_t *parent_rows, uint32_t rows)
{
	uint32_t row;
	if (parent_rows == 0 || rows == 0u || parent_rows[0] != SPARK_SPECULATION_TREE_FRAME_NO_ROW)
		return 0u;
	for (row = 1u; row < rows; row++)
		if (parent_rows[row] != row - 1u) return 0u;
	return 1u;
}

uint32_t SparkSpeculationTreeResolvePath(
	const uint32_t *parent_rows, const uint32_t *input_token_ids, const uint32_t *output_token_ids,
	uint32_t rows, uint32_t *path_rows)
{
	uint32_t depth[SPARK_SPECULATION_TREE_FRAME_MAX_ROWS];
	uint8_t accepted[SPARK_SPECULATION_TREE_FRAME_MAX_ROWS];
	uint32_t row, deepest = 0u, length;
	if (parent_rows == 0 || input_token_ids == 0 || output_token_ids == 0 || path_rows == 0)
		return 0u;
	if (rows == 0u || rows > SPARK_SPECULATION_TREE_FRAME_MAX_ROWS ||
		parent_rows[0] != SPARK_SPECULATION_TREE_FRAME_NO_ROW)
		return 0u;
	depth[0] = 0u;
	accepted[0] = 1u;
	for (row = 1u; row < rows; row++) {
		uint32_t parent = parent_rows[row];
		if (parent >= row) return 0u;
		depth[row] = depth[parent] + 1u;
		accepted[row] = accepted[parent] != 0u && output_token_ids[parent] == input_token_ids[row] ? 1u : 0u;
		if (accepted[row] != 0u && depth[row] > depth[deepest]) deepest = row;
	}
	length = depth[deepest] + 1u;
	for (row = deepest; length != 0u; row = parent_rows[row])
		path_rows[--length] = row;
	return depth[deepest] + 1u;
}
