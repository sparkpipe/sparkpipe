#pragma once
#define SPARKPIPE_SPARK_GEMMA4_FAMILY_H

#include <math.h>
#include <stdint.h>

#include "sparkpipe/spark_stage_runner_model.h"

#define GEMMA_PACK_ALIGNMENT 128u

typedef enum GemmaBranch
{
	GEMMA_ATTENTION_BRANCH = 0u,
	GEMMA_EXPERT_BRANCH = 1u
} GemmaBranch;
