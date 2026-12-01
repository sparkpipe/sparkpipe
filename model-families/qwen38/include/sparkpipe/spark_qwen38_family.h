#pragma once
#define SPARKPIPE_SPARK_QWEN38_FAMILY_H

#include <stdint.h>

#include "sparkpipe/spark_stage_runner_model.h"

#define QH_KEY_DIM 128u
#define QH_VALUE_DIM 128u
#define QH_CONV 4u
#define QH_EPSILON 1e-6f
#define QH_PACK_ALIGNMENT 128u
