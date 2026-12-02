#ifndef SPARKPIPE_TESTS_HOST_C_H2_HEAD_SCORE_H
#define SPARKPIPE_TESTS_HOST_C_H2_HEAD_SCORE_H

#include <math.h>
#include <stdint.h>

#include "inference/kernels/kernel_math.h"
#include "include/sparkpipe/spark_score_dump.h"

static inline uint32_t H2HeadScoreBetter(float value, uint32_t id, float best_value, uint32_t best_id)
{
	return (value > best_value || (value == best_value && id < best_id)) ? 1u : 0u;
}

static inline void H2HeadScoreLogits(
	const uint16_t *hidden_bf16,
	const uint16_t *head_bf16,
	float *logits,
	uint32_t rows,
	uint32_t dimension,
	uint32_t vocabulary)
{
	uint32_t id, row, element;
	for ( id = 0u; id < vocabulary; ++id )
	{
		const uint16_t *weight = head_bf16 + (uint64_t)id * dimension;
		for ( row = 0u; row < rows; ++row )
		{
			const uint16_t *hrow = hidden_bf16 + (uint64_t)row * dimension;
			float acc = 0.0f;
			for ( element = 0u; element < dimension; ++element )
				acc = fmaf(SparkMathBf16ToFloat(hrow[element]), SparkMathBf16ToFloat(weight[element]), acc);
			logits[(uint64_t)row * vocabulary + id] = acc;
		}
	}
}

static inline void H2HeadScoreRows(
	const float *logits,
	uint32_t rows,
	uint32_t vocabulary,
	uint32_t id_base,
	const uint32_t *probe_offsets,
	const uint32_t *probe_local,
	float *probe_logits,
	SparkScoreDumpStats *stats)
{
	uint32_t row, index, rank;
	for ( row = 0u; row < rows; ++row )
	{
		const float *x = logits + (uint64_t)row * vocabulary;
		SparkScoreDumpStats *out = stats + row;
		float maximum = -INFINITY;
		uint32_t bad = 0u;
		double sum = 0.0;
		float previous_value = INFINITY;
		uint32_t previous_id = 0u;
		for ( index = 0u; index < vocabulary; ++index )
		{
			const float value = x[index];
			if ( !isfinite(value) )
				bad = 1u;
			else if ( value > maximum )
				maximum = value;
		}
		if ( bad != 0u )
		{
			for ( index = 0u; index < SPARK_SCORE_DUMP_TOP_K; ++index )
			{
				out->top_ids[index] = SPARK_SCORE_DUMP_NO_TOKEN;
				out->top_logits[index] = 0.0f;
			}
			out->local_max = 0.0f;
			out->local_sum_exp = 0.0;
			out->flags = SPARK_SCORE_DUMP_ROW_NONFINITE;
			for ( index = probe_offsets[row]; index < probe_offsets[row + 1u]; ++index )
				probe_logits[index] = 0.0f;
			continue;
		}
		for ( index = 0u; index < vocabulary; ++index )
			sum += exp((double)x[index] - (double)maximum);
		out->local_max = maximum;
		out->local_sum_exp = sum;
		out->flags = 0u;
		for ( rank = 0u; rank < SPARK_SCORE_DUMP_TOP_K; ++rank )
		{
			float best_value = -INFINITY;
			uint32_t best_id = SPARK_SCORE_DUMP_NO_TOKEN;
			for ( index = 0u; index < vocabulary; ++index )
			{
				const float value = x[index];
				const uint32_t id = id_base + index;
				if ( (value < previous_value || (value == previous_value && id > previous_id)) &&
					H2HeadScoreBetter(value, id, best_value, best_id) != 0u )
				{
					best_value = value;
					best_id = id;
				}
			}
			previous_value = best_value;
			previous_id = best_id;
			out->top_ids[rank] = previous_id;
			out->top_logits[rank] = previous_id == SPARK_SCORE_DUMP_NO_TOKEN ? 0.0f : previous_value;
		}
		for ( index = probe_offsets[row]; index < probe_offsets[row + 1u]; ++index )
			probe_logits[index] = x[probe_local[index]];
	}
}

#endif
