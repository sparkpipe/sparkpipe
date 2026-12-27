#pragma once
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_manifest.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SparkWeightdMap SparkWeightdMap;
typedef struct SparkWeightdLeaseSets SparkWeightdLeaseSets;
typedef SparkStatus (*SparkWeightdLeaseRecord)(void *context,SparkWeightdMap *map,uint64_t identifier);

typedef struct SparkWeightdLeaseTakeReq {
	SparkWeightdLeaseSets *sets;
	SparkWeightdMap *map;
	uint32_t set;
	uint32_t count;
	const SparkWeightdExpertKey *keys;
	uint64_t timeout;
} SparkWeightdLeaseTakeReq;

typedef struct SparkWeightdLeaseFitReq {
	const SparkWeightdManifest *manifest;
	const SparkWeightdLazyAttachResult *attached;
	uint32_t layers;
	uint32_t set_count;
} SparkWeightdLeaseFitReq;

SparkStatus SparkWeightdLeaseSetsCreate(
    uint32_t set_count,uint32_t keys_max,SparkWeightdLeaseRecord record,void *context,SparkWeightdLeaseSets **out);
SparkStatus SparkWeightdLeaseSetsDestroy(SparkWeightdLeaseSets *sets);
SparkStatus SparkWeightdLeaseSetTake(const SparkWeightdLeaseTakeReq *req,void **base);
SparkStatus SparkWeightdLeaseSetsRecord(SparkWeightdLeaseSets *sets,SparkWeightdMap *map,uint32_t set);
SparkStatus SparkWeightdLeaseSetsRelease(
    SparkWeightdLeaseSets *sets,SparkWeightdMap *map,uint32_t set,uint64_t timeout);
SparkStatus SparkWeightdLeaseSetsDrop(SparkWeightdLeaseSets *sets,SparkWeightdMap *map,uint64_t timeout);
uint32_t SparkWeightdLeaseSetsHeld(const SparkWeightdLeaseSets *sets,uint32_t set);
uint32_t SparkWeightdLeaseSetsCount(const SparkWeightdLeaseSets *sets);
SparkStatus SparkWeightdLeaseSetsSize(const SparkWeightdLeaseFitReq *req,uint64_t *widest,uint64_t *pool_chunks);

#define SparkWeightdLeaseSetsReleaseAll SparkWeightdLeaseSetsDrop
#define SparkWeightdLeaseSetsAcquire(s,m,i,k,n,t,b) \
    SparkWeightdLeaseSetTake(&(const SparkWeightdLeaseTakeReq){(s),(m),(i),(n),(k),(t)},(b))
#define SparkWeightdLeaseSetsFit(m,a,l,s,w,p) \
    SparkWeightdLeaseSetsSize(&(const SparkWeightdLeaseFitReq){(m),(a),(l),(s)},(w),(p))

#ifdef __cplusplus
}
#endif
