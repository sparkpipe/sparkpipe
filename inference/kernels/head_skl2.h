#pragma once

#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "build/skl2_head_embedded.h"

#define HEAD_SKL2_LAUNCH(dep, id, gx, gy, bx, sh, s, ...) \
	HEADSKL2_LAUNCH((id), (gx), (gy), 1u, (bx), (dep), (sh), (s), __VA_ARGS__)

