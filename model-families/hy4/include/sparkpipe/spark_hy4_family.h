#pragma once
#define SPARKPIPE_SPARK_HY4_FAMILY_H

#include <stdint.h>

#include "sparkpipe/spark_stage_runner_model.h"

#define HY_PACK_ALIGNMENT 128u

typedef enum HyHyperPart
{
	HY_ATTENTION_PART = 0u,
	HY_FFN_PART = 1u
} HyHyperPart;
