#ifndef SPARKPIPE_STAGE_RUNNER_DIST_UTIL_H
#define SPARKPIPE_STAGE_RUNNER_DIST_UTIL_H

static uint32_t StageRunnerRowSeen(uint64_t *seen, uint32_t words, uint32_t row)
{
	const uint32_t word = row >> 6;
	const uint64_t bit = UINT64_C(1) << (row & 63u);
	if ( word >= words )
		return 2u;
	if ( (seen[word] & bit) != 0u )
		return 1u;
	seen[word] |= bit;
	return 0u;
}

static uint32_t StageRunnerDistRowDup(
	const uint32_t *rows,
	uint32_t entry,
	uint32_t row,
	uint64_t *seen,
	uint32_t words)
{
	if ( words <= 64u )
		return StageRunnerRowSeen(seen, words, row);
	for ( uint32_t other = 0u; other < entry; ++other )
	{
		if ( rows[other] == row )
			return 1u;
	}
	return 0u;
}

static uint32_t StageRunnerDistPrecheck(
	const SparkStageRunnerState *state,
	const SparkStageRunner *runner,
	const SparkStageRunnerDispatch *dispatch)
{
	if ( runner->owns_final_head == 0u || state->distribution_capacity == 0u )
		return 0u;
	if ( dispatch->distribution_count > dispatch->row_count )
		return 0u;
	if ( dispatch->distribution_count > state->distribution_capacity )
		return 0u;
	if ( dispatch->distribution_rows == 0 || dispatch->distribution_positions == 0 )
		return 0u;
	return dispatch->distribution_rules != 0 ? 1u : 0u;
}

static uint32_t StageRunnerDistEntryOk(
	const SparkStageRunnerDispatch *dispatch,
	uint32_t entry,
	uint64_t *seen,
	uint32_t words)
{
	const uint32_t row = dispatch->distribution_rows[entry];
	const SparkSamplingRule *rule = &dispatch->distribution_rules[entry];
	if ( row >= dispatch->row_count || SparkSamplingRuleValid(rule) == 0u )
		return 0u;
	if ( SparkSamplingRuleNeedsDistribution(rule) == 0u )
		return 0u;
	return StageRunnerDistRowDup(dispatch->distribution_rows, entry, row, seen, words) == 0u ? 1u : 0u;
}

static SparkStatus StageRunnerValidateDistribution(
	const SparkStageRunnerState *state,
	const SparkStageRunner *runner,
	const SparkStageRunnerDispatch *dispatch)
{
	uint64_t seen[64];
	uint32_t logprobs = 0u;
	const uint32_t words = (dispatch->row_count + 63u) >> 6;
	if ( dispatch->distribution_count == 0u )
		return SPARK_STATUS_OK;
	if ( StageRunnerDistPrecheck(state, runner, dispatch) == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( words <= 64u )
		memset(seen, 0, (size_t)words * sizeof(uint64_t));
	for ( uint32_t entry = 0u; entry < dispatch->distribution_count; ++entry )
	{
		if ( StageRunnerDistEntryOk(dispatch, entry, seen, words) == 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		logprobs |= dispatch->distribution_rules[entry].logprobs;
	}
	if ( logprobs != 0u && dispatch->distribution_logprobs == 0 )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SPARK_STATUS_OK;
}

#endif
