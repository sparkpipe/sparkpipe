#pragma once

#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "build/skl2_norm_embedded.h"

#define NORM_SKL2_LAUNCH(dep, id, gx, gy, bx, sh, s, ...) \
	NORMSKL2_LAUNCH((id), (gx), (gy), 1u, (bx), (dep), (sh), (s), __VA_ARGS__)

