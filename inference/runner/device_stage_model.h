#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_STAGE_MODEL_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_STAGE_MODEL_H

#include <stdint.h>

#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "inference/runner/device_ops.h"
#include "inference/runner/device_indexer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_DEVICE_STAGE_MAX_RECURRENT_POOLS 8u
#define SPARK_DEVICE_STAGE_VERIFY_ROWS SPARK_OPS_DECODE_MAX_ROWS

typedef struct SparkDeviceStageConfigValue
{
	const char *key;
	uint32_t value;
} SparkDeviceStageConfigValue;

typedef struct SparkDeviceStageSlice
{
	uint64_t bytes;
	SparkTensor *target;
} SparkDeviceStageSlice;

typedef struct SparkDeviceStageRecurrentPlan
{
	uint32_t layers;
	uint64_t width;
} SparkDeviceStageRecurrentPlan;

typedef struct SparkDeviceStageRecurrentPool
{
	SparkDeviceBuffer buffer;
	uint32_t layers;
	uint64_t width;
} SparkDeviceStageRecurrentPool;

typedef struct SparkDeviceStageShape
{
	const char *tag;
	uint32_t hidden;
	uint32_t vocab;
	uint32_t layers;
	uint32_t kv_layers;
	uint32_t kv_heads;
	uint32_t kv_head_dimension;
	uint32_t pack_alignment;
	float epsilon;
	float post_epsilon;
	uint32_t tied_head;
	float logit_softcap;
	float logit_scale;
	uint32_t embed_alias_first;
	uint32_t embed_alias_count;
	uint32_t embed_alias_row;
	uint32_t projection;
	uint32_t prenormed_head;
	uint32_t norm_round_first;
	uint32_t index_layers;
	uint64_t index_page_bytes;
} SparkDeviceStageShape;

#define SPARK_DEVICE_STAGE_KV_WINDOWS 4u

typedef struct SparkDeviceStageKvRead
{
	uint32_t window;
	uint64_t position_bytes;
} SparkDeviceStageKvRead;

typedef struct SparkDeviceWeight
{
	SparkTensor values;
	SparkTensor scale;
	uint32_t scale_group;
} SparkDeviceWeight;

typedef struct SparkDeviceStage
{
	const SparkDeviceStageShape *shape;
	const SparkStageRunnerServices *services;
	SparkDeviceQueue *queue;
	SparkNamedPack pack;
	uint32_t pack_open;
	SparkDeviceOps *ops;
	uint32_t max_rows;
	uint32_t slots;
	uint32_t pages_per_sequence;
	uint32_t max_positions;
	uint64_t pack_bytes;
	uint64_t scratch_bytes;
	SparkDeviceBuffer scratch_buffer;
	uint32_t recurrent_pool_count;
	SparkDeviceStageRecurrentPool recurrent_pools[SPARK_DEVICE_STAGE_MAX_RECURRENT_POOLS];
	SparkTensor kv_pool;
	SparkTensor page_table;
	uint64_t kv_layer_stride;
	SparkTensor index_pool;
	uint64_t index_layer_stride;
	uint32_t pool_pages;
	uint32_t kv_attached;
	uint32_t step_exact;
	uint32_t verify_rows;
	SparkDeviceBuffer keep_tables;
	SparkDeviceBuffer route_tables;
	uint64_t routed_bytes;
	uint64_t routed_bytes_per_token;
	SparkDeviceStageKvRead kv_reads[SPARK_DEVICE_STAGE_KV_WINDOWS];
	uint32_t kv_read_count;
	SparkTensor dequant;
	void *dump;
	uint32_t dump_checked;
	SparkDeviceBuffer dump_buffer;
	uint32_t tp_degree;
	uint32_t tp_rank;
} SparkDeviceStage;

typedef struct SparkDeviceStepTensors
{
	SparkTensor hidden;
	SparkTensor positions;
	SparkTensor sequence_of_row;
	SparkTensor token_ids;
	SparkOpsSequences sequences;
	const uint32_t *host_positions;
	const uint32_t *host_sequence_of_row;
	uint32_t rows;
	SparkTensor row_identity;
	SparkTensor route_override;
	uint32_t route_override_width;
	uint32_t tree;
	SparkTensor slots;
	SparkTensor fork_positions;
	SparkTensor slot_offsets;
	const uint32_t *host_slots;
	const uint32_t *host_parent_rows;
} SparkDeviceStepTensors;

typedef struct SparkDeviceKeepTensors
{
	SparkTensor kept_rows;
	SparkOpsSequences sequences;
	uint32_t rows;
	uint32_t frame_rows;
	uint32_t moves;
	SparkTensor move_sources;
	SparkTensor move_destinations;
} SparkDeviceKeepTensors;

#define DEVICE_STAGE_ENTRY_ARGS \
	SparkDeviceStage *stage, const char *name, const char *kind, \
	uint64_t *offset, uint64_t *bytes, uint32_t *rows
#define DEVICE_STAGE_TENSOR_ARGS \
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, \
	const char *name, const char *kind, uint64_t expected_bytes, SparkTensor *tensor
#define DEVICE_STAGE_LWEIGHT_ARGS \
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, \
	uint32_t layer, const char *name, uint64_t rows, uint64_t columns, SparkDeviceWeight *weight
#define DEVICE_STAGE_LTENSOR_ARGS \
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, \
	uint32_t layer, const char *name, const char *kind, uint64_t expected_bytes, SparkTensor *tensor
#define DEVICE_STAGE_GATHER_ARGS \
	SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor local, \
	SparkTensor gathered, SparkTensor rows, uint32_t count, uint32_t width
#define DEVICE_STAGE_DUMP_ARGS \
	SparkDeviceStage *stage, SparkDeviceQueue *queue, \
	const SparkDeviceStepTensors *tensors, SparkTensor rows, uint32_t width, uint32_t layer
#define DEVICE_STAGE_SIDEBAND_ARGS \
	void *model, uint32_t to_buffer, const void *hidden, void *buffer, \
	uint64_t bytes, uint32_t rows, SparkDeviceQueue *device_queue
#define DEVICE_STAGE_RECCOPY_ARGS \
	void *model, uint32_t to_buffer, uint32_t slot, void *buffer, \
	uint64_t bytes, SparkDeviceQueue *device_queue

SparkStatus SparkDeviceStageRefuse(
	const SparkDeviceStage *stage, SparkStatus status, const char *what);
SparkStatus SparkDeviceStageOpen(
	SparkDeviceStage *stage, const SparkDeviceStageShape *shape,
	const SparkStageRunnerModelOpen *request);
SparkStatus SparkDeviceStageExpectConfig(
	SparkDeviceStage *stage, const SparkDeviceStageConfigValue *values, uint32_t count);
SparkStatus SparkDeviceStageReserve(
	SparkDeviceStage *stage, uint64_t scratch_bytes,
	const SparkDeviceStageRecurrentPlan *recurrent_pools,
	uint32_t recurrent_pool_count, uint64_t state_budget_bytes);
SparkStatus SparkDeviceStageGeometry(
	SparkDeviceStage *stage, SparkStageRunnerModelGeometry *geometry);
SparkStatus SparkDeviceStageEntry(
	SparkDeviceStage *stage, const char *name, const char *kind,
	uint64_t *offset, uint64_t *bytes, uint32_t *rows);
SparkStatus SparkDeviceStageTensor(
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights,
	const char *name, const char *kind, uint64_t expected_bytes, SparkTensor *tensor);
SparkStatus SparkDeviceStageLayerWeight(
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights,
	uint32_t layer, const char *name, uint64_t rows, uint64_t columns,
	SparkDeviceWeight *weight);
SparkStatus SparkDeviceStageLayerTensor(
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights,
	uint32_t layer, const char *name, const char *kind,
	uint64_t expected_bytes, SparkTensor *tensor);
uint64_t SparkDeviceStagePlan(
	const SparkDeviceBuffer *buffer, const SparkDeviceStageSlice *slices, uint32_t count);
SparkStatus SparkDeviceStageAllocate(
	SparkDeviceStage *stage, const SparkDeviceStageSlice *slices, uint32_t count);
SparkTensor SparkDeviceStageRecurrent(
	const SparkDeviceStage *stage, uint32_t pool, uint32_t layer);
SparkTensor SparkDeviceStageUnitScale(const SparkDeviceStage *stage);
uint64_t SparkDeviceStageRecurrentBytes(const SparkDeviceStage *stage);
SparkStatus SparkStageNoteKvRead(
	SparkDeviceStage *stage, uint32_t window, uint64_t position_bytes);
uint64_t SparkDeviceStageStateBytes(const SparkDeviceStage *stage, uint32_t context);
SparkStatus SparkDeviceStageStepTables(
	SparkDeviceStage *stage, const SparkStageRunnerStep *step,
	SparkDeviceStepTensors *tensors);
SparkStatus SparkDeviceStageKeepTables(
	SparkDeviceStage *stage, const SparkStageRunnerStep *step,
	const uint32_t *kept, SparkDeviceKeepTensors *keep);
SparkStatus SparkDeviceStageKeepRelocate(
	SparkDeviceStage *stage, SparkDeviceQueue *queue,
	const SparkStageRunnerStep *step, const SparkDeviceKeepTensors *keep);
SparkOpsPaged SparkDeviceStagePaged(
	const SparkDeviceStage *stage, const SparkDeviceStepTensors *tensors, uint32_t kv_layer);
SparkIndexerCache SparkDeviceStageIndexCache(
	const SparkDeviceStage *stage, uint32_t index_layer);
void SparkDeviceStageLayerDone(const SparkDeviceStage *stage, uint32_t layer);
void SparkDeviceStageNoteRouted(
	SparkDeviceStage *stage, uint64_t bytes, uint32_t experts, uint32_t top_k);
SparkStatus SparkDeviceStageAllReduce(
	SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor rows, uint32_t count);
SparkStatus SparkStageReduceWidth(
	SparkDeviceStage *stage, SparkDeviceQueue *queue,
	SparkTensor rows, uint32_t count, uint32_t width);
SparkStatus SparkStageReduceFp(
	SparkDeviceStage *stage, SparkDeviceQueue *queue,
	SparkTensor partial, SparkTensor rows, uint32_t count);
SparkStatus SparkDeviceStageGatherRows(
	SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor local,
	SparkTensor gathered, SparkTensor rows, uint32_t count, uint32_t width);
SparkStatus SparkDeviceStageDumpRows(
	SparkDeviceStage *stage, SparkDeviceQueue *queue,
	const SparkDeviceStepTensors *tensors, SparkTensor rows,
	uint32_t width, uint32_t layer);

void SparkDeviceStageClose(void *model);
SparkStatus SparkDeviceStageManifestCheck(
	void *model, const struct SparkWeightdManifest *manifest);
SparkStatus SparkDeviceStageBindWeightd(
	void *model, struct SparkWeightdLazyPack *lazy_pack,
	SparkStageRunnerModelGeometry *geometry);
SparkStatus SparkDeviceStageSideband(
	void *model, uint32_t to_buffer, const void *hidden, void *buffer,
	uint64_t bytes, uint32_t rows, SparkDeviceQueue *device_queue);
SparkStatus SparkDeviceStageAttachKv(void *model, const SparkStageRunnerKv *kv);
SparkStatus SparkDeviceStageRecurrentCopy(
	void *model, uint32_t to_buffer, uint32_t slot, void *buffer,
	uint64_t bytes, SparkDeviceQueue *device_queue);
SparkStatus SparkDeviceStageResetSlot(
	void *model, uint32_t slot, SparkDeviceQueue *device_queue);
const void *SparkDeviceStageProbeBuffers(void *model);
void SparkDeviceStageReport(void *model, uint32_t rank);
SparkStatus SparkDeviceStageLane(
	void *model, uint32_t lane, const SparkStageRunnerStep *step,
	const SparkStageRunnerServices *services, void **lane_model);

#define SparkDeviceStageNoteKvRead SparkStageNoteKvRead
#define SparkDeviceStageAllReduceWidth SparkStageReduceWidth
#define SparkDeviceStageAllReduceF32 SparkStageReduceFp
#ifdef __cplusplus
}
#endif

#endif
