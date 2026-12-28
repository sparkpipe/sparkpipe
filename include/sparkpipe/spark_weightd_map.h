#pragma once
#include <stdint.h>
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_gpu.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SparkWeightdMap SparkWeightdMap;

typedef struct SparkWeightdMapConfig {
	const SparkWeightdLazyAttachResult *attached;
	int32_t epoch_fd;
	int32_t pool_fd;
	uint32_t read_only;
} SparkWeightdMapConfig;

SparkStatus SparkWeightdMapCreate(SparkWeightdClient *client,const SparkWeightdLazyAttachResult *attached,
    int32_t epoch_fd,int32_t pool_fd,SparkWeightdMap **out);
SparkStatus SparkWeightdMapOpen(
    SparkWeightdClient *client,const SparkWeightdMapConfig *cfg,SparkWeightdMap **out);
#define SparkWeightdMapCreateAccess(c,a,e,p,r,o) \
    SparkWeightdMapOpen((c),&(const SparkWeightdMapConfig){(a),(e),(p),(r)},(o))
uint32_t SparkWeightdMapReadOnly(const SparkWeightdMap *map);
const void *SparkWeightdMapEpochDevice(const SparkWeightdMap *map);
SparkStatus SparkWeightdMapDestroy(SparkWeightdMap *map);
SparkStatus SparkWeightdMapAcquire(
    SparkWeightdMap *map,const SparkWeightdExpertKey *keys,uint32_t count,uint64_t *identifier,uint64_t timeout);
SparkStatus SparkWeightdMapBeginUse(SparkWeightdMap *map,uint64_t identifier,void **address);
SparkStatus SparkWeightdMapBase(const SparkWeightdMap *map,void **address);
SparkStatus SparkWeightdMapRecordCompletion(SparkWeightdMap *map,uint64_t identifier,SparkGpuStream stream);
SparkStatus SparkWeightdMapRelease(SparkWeightdMap *map,uint64_t identifier,uint64_t timeout);
SparkStatus SparkWeightdMapReleaseCompleted(SparkWeightdMap *map,uint64_t identifier,uint64_t timeout);
SparkStatus SparkWeightdMapPool(const SparkWeightdMap *map,const void **address);
SparkStatus SparkWeightdMapResident(SparkWeightdMap *map,uint64_t timeout,uint32_t *resident);

#ifdef __cplusplus
}
#endif
