#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_COLLECTIVE_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_COLLECTIVE_H

#include <stdint.h>

#include "sparkpipe/spark_device.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_DEVICE_COLLECTIVE_MAX_RANKS 16u

#define SPARK_COLLECTIVE_EXCHANGE_PARAMS \
	void *context, uint32_t rank, SparkDeviceQueue *queue, SparkDeviceRange local, \
	uint64_t source_stride, uint64_t bytes, SparkDeviceRange lanes

typedef struct SparkDeviceCollective {
	void *context;
	uint32_t degree;
	SparkStatus (*exchange)(SPARK_COLLECTIVE_EXCHANGE_PARAMS);
	void (*abort)(void *context);
} SparkDeviceCollective;

SparkStatus SparkDeviceCollectiveLocalCreate(SparkDeviceCollective *collective, uint32_t degree);
void SparkDeviceCollectiveLocalDestroy(SparkDeviceCollective *collective);
SparkStatus SparkDeviceCollectiveTcpCreate(SparkDeviceCollective *collective, uint32_t degree,
	uint32_t rank, const char *const *hosts, uint16_t base_port);
void SparkDeviceCollectiveTcpDestroy(SparkDeviceCollective *collective);
SparkStatus SparkTb5CollectiveCreate(SparkDeviceCollective *collective, uint32_t degree,
	uint32_t rank, const char *const *hosts, uint16_t base_port);
void SparkTb5CollectiveDestroy(SparkDeviceCollective *collective);

#define SparkDeviceCollectiveTb5Create SparkTb5CollectiveCreate
#define SparkDeviceCollectiveTb5Destroy SparkTb5CollectiveDestroy

#ifdef __cplusplus
}
#endif

#endif
