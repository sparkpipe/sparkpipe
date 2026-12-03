#pragma once

#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#ifdef SKL2_ALLREDUCE_EMBEDDED_HEADER
#include SKL2_ALLREDUCE_EMBEDDED_HEADER
#else
#include "build/skl2_allreduce_embedded.h"
#endif

#define ALLREDUCE_SKL2_LAUNCH(id, dep, gx, gy, gz, bx, s, ...) \
	ALLREDUCESKL2_LAUNCH((id), (gx), (gy), (gz), (bx), (dep), 0u, (s), __VA_ARGS__)
