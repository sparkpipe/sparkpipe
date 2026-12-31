#pragma once

#include <stdint.h>

#include "sparkpipe/spark_motif_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

typedef enum MotifPart
{
	MOTIF_ATTENTION_PART = 0u,
	MOTIF_FFN_PART = 1u
} MotifPart;

#include <stdbool.h>

static inline bool MOTIF_LAYER_IS_WINDOW(uint32_t layer)
{
	return SPARK_MOTIF_MODEL_LAYER_IS_WINDOW(layer);
}
#define MOTIF_LAYER_IS_ROUTED(layer) ((layer) >= SPARK_MOTIF_MODEL_FIRST_ROUTED_LAYER)
