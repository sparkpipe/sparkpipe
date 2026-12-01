#pragma once

#include <stdint.h>

#include "sparkpipe/spark_glm5_next_model.h"
#include "sparkpipe/spark_stage_runner_model.h"

typedef enum Glm5NextPart
{
	GLM5_NEXT_ATTENTION_PART = 0u,
	GLM5_NEXT_FFN_PART = 1u
} Glm5NextPart;
