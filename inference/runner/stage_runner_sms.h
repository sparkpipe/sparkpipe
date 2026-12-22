#ifndef SPARKPIPE_STAGE_RUNNER_SMS_H
#define SPARKPIPE_STAGE_RUNNER_SMS_H

#include "sparkpipe/spark_gpu.h"

static inline uint32_t StageRunnerSms(uint32_t fallback)
{
	const SparkDeviceProperties *props = SparkDeviceGetProperties();
	if ( props != 0 && props->compute_units != 0u ) {
		return props->compute_units;
	}
	return fallback;
}

static inline uint32_t StageRunnerHeadCap(uint32_t head_cap, uint32_t max_rows)
{
	if ( head_cap != 0u && head_cap < max_rows ) {
		return head_cap;
	}
	return max_rows;
}

#endif
