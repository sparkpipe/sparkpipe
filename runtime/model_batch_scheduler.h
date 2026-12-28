#pragma once

#include <stdint.h>

uint32_t SparkSchedCacheLanes(
    uint32_t maximum_lane_count,
    uint32_t physical_page_capacity,
    uint32_t inflight_page_count);
uint32_t SparkSchedDemandFits(
    uint32_t physical_page_capacity,
    uint32_t used_page_count,
    uint32_t additional_page_count);
uint32_t SparkSchedPageCount(
    uint32_t block_token_count,
    uint32_t prompt_token_count,
    uint32_t output_token_budget);
uint32_t SparkSchedFitsPages(
    uint32_t block_token_count,
    uint32_t physical_page_capacity,
    uint32_t prompt_token_count,
    uint32_t output_token_budget);
uint32_t SparkSchedMixedLanes(
    const uint32_t queued_by_kind[5],
    const uint32_t maximum_by_kind[5],
    const uint32_t inflight_by_kind[5],
    uint32_t selected_kind,
    uint32_t submission_capacity);
typedef struct SparkSchedWork {
	const uint32_t *queued;
	const uint32_t *minimum;
	uint32_t inflight;
	uint32_t bypass_limit;
	uint8_t admission_open;
} SparkSchedWork;

uint32_t SparkSchedPickKind(const SparkSchedWork *work, uint32_t *next_work_kind, uint32_t bypass_count_by_kind[5]);
uint32_t SparkSchedPipeDepth(
    uint32_t capability_flags,
    uint32_t stage_count,
    uint32_t parallel_group_size);
uint32_t SparkSchedWaveOpen(
    const uint32_t inflight_by_kind[5],
    uint32_t pipeline_depth);

#define SparkModelBatchSchedulerPlanCacheBoundLaneCount SparkSchedCacheLanes
#define SparkModelBatchSchedulerCacheDemandFits SparkSchedDemandFits
#define SparkModelBatchSchedulerRequestPageCount SparkSchedPageCount
#define SparkModelBatchSchedulerRequestFitsPageCapacity SparkSchedFitsPages
#define SparkModelBatchSchedulerPlanMixedLaneCount SparkSchedMixedLanes
#define SparkModelBatchSchedulerChooseWorkKind(q, m, a, i, b, n, bc) \
	SparkSchedPickKind(&(SparkSchedWork){(q), (m), (i), (b), (uint8_t)(a)}, (n), (bc))
#define SparkModelBatchSchedulerPipelineDepth SparkSchedPipeDepth
#define SparkModelBatchSchedulerDecodeWaveOpen SparkSchedWaveOpen
