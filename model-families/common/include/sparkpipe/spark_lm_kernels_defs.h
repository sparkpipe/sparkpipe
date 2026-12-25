#pragma once

#include <stdint.h>
#include "sparkpipe/spark_head_screen.h"

#define SPARK_LM_WARP_LANES 32u
#define SPARK_LM_CTA_THREADS 256u
#define SPARK_LM_CTA_WARPS (SPARK_LM_CTA_THREADS / SPARK_LM_WARP_LANES)
#define SPARK_LM_SCALAR_CTA_THREADS 1024u
#define SPARK_LM_SCALAR_CTA_WARPS (SPARK_LM_SCALAR_CTA_THREADS / SPARK_LM_WARP_LANES)
#define SPARK_LM_HEAD_CERTIFIED_FP8_THREADS 1024u
#define SPARK_LM_HEAD_CERTIFIED_FP8_WARPS 32u
#define SPARK_LM_HEAD_CERTIFIED_FP8_ROWS 8u

typedef struct SparkLmHeadCertifiedFp8Scratch
{
	float *coarse_scores;
	float *bounds;
	float *hidden_norms;
	float *partial_scores;
	uint32_t *partial_candidates;
} SparkLmHeadCertifiedFp8Scratch;

static inline SparkLmHeadCertifiedFp8Scratch SlmFp8ScratchView(
	void *scratch,
	uint32_t vocabulary_count,
	uint32_t hidden_dimension)
{
	SparkLmHeadCertifiedFp8Scratch view;
	view.coarse_scores = (float *)scratch;
	view.bounds = view.coarse_scores + vocabulary_count;
	view.hidden_norms = view.bounds + vocabulary_count;
	view.partial_scores = view.hidden_norms +
		(hidden_dimension / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE);
	view.partial_candidates = (uint32_t *)(view.partial_scores +
		SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT);
	return view;
}
