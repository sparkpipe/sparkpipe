#pragma once

#include <stdatomic.h>
#include <stdint.h>

#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_weight_stream.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_PACK_WINDOW_MAX_DENSE_RANGES 4u
#define SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS 4u
#define SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS 64u
#define SPARK_PACK_WINDOW_STAGES 3u

typedef SparkStatus (*SparkPackWindowRead)(void *context, uint64_t pack_offset,
    uint64_t bytes, uint8_t *destination);

typedef struct SparkPackWindowRange {
	uint64_t offset;
	uint64_t bytes;
} SparkPackWindowRange;

typedef struct SparkPackWindowLayer {
	SparkPackWindowRange dense[SPARK_PACK_WINDOW_MAX_DENSE_RANGES];
	uint32_t dense_count;
	uint32_t reserved0;
	SparkPackWindowRange experts;
} SparkPackWindowLayer;

typedef struct SparkPackWindowConfig {
	SparkWeightStream *stream;
	uint8_t *region;
	uint64_t region_bytes;
	uint32_t rank;
	uint32_t ranks;
	uint32_t dense_buffers;
	uint32_t expert_slots;
	uint64_t dense_capacity;
	uint64_t expert_capacity;
	SparkPackWindowRead read_own;
	void *own_context;
	SparkPackWindowRead read_partner;
	void *partner_context;
} SparkPackWindowConfig;

typedef struct SparkPackWindow {
	SparkPackWindowConfig config;
	uint64_t dense_base[SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS];
	uint64_t expert_slot[SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS];
	uint64_t stage_own[SPARK_PACK_WINDOW_STAGES];
	uint64_t stage_partner[SPARK_PACK_WINDOW_STAGES];
	_Atomic uint64_t stage_cookie[SPARK_PACK_WINDOW_STAGES];
	uint64_t own_staging;
	uint64_t partner_staging;
	uint64_t staged_layer_offset;
	_Atomic uint32_t staged;
	_Atomic uint32_t active_stage;
	SparkWeightStreamBlock last_rotation;
} SparkPackWindow;

typedef struct SparkPackExpertStep {
	const SparkPackWindowLayer *layer;
	uint32_t step;
	uint32_t slot;
	uint32_t tag;
} SparkPackExpertStep;

uint64_t SparkPackWindowRegionBytes(uint32_t ranks, uint32_t dense_buffers,
    uint64_t dense_capacity, uint32_t expert_slots, uint64_t expert_capacity);
SparkStatus SparkPackWindowInitialize(SparkPackWindow *window,
    const SparkPackWindowConfig *config);
uint64_t SparkPackWindowDenseBytes(const SparkPackWindowLayer *layer);
SparkStatus SparkPackWindowDense(SparkPackWindow *window,
    const SparkPackWindowLayer *layer, uint32_t buffer,
    uint32_t tag, uint8_t **rank_base);
void SparkPackWindowMarkStage(SparkPackWindow *window,
    uint32_t stage, uint64_t layer_offset);
void SparkPackWindowClearStage(SparkPackWindow *window, uint32_t stage);
void SparkPackWindowUseStage(SparkPackWindow *window,
    const SparkPackWindowLayer *layer, uint32_t stage);
SparkStatus SparkPackWindowStep(SparkPackWindow *window,
    const SparkPackExpertStep *args, uint32_t *source,
    const uint8_t **block);

#define SparkPackWindowExpertStep(win, lay, stp, slt, tg, src, blk) \
    SparkPackWindowStep((win), \
        &(const SparkPackExpertStep){(lay), (stp), (slt), (tg)}, (src), (blk))

#ifdef __cplusplus
}
#endif
