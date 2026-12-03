#pragma once

#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "build/skl2_attn_shared_embedded.h"

#define ATTN_SHARED_SKL2_LAUNCH(dep, id, gx, gy, bx, sh, s, ...) \
	ATTNSHAREDSKL2_LAUNCH((id), (gx), (gy), 1u, (bx), (dep), (sh), (s), __VA_ARGS__)
