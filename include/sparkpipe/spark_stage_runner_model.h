#ifndef SPARKPIPE_SPARK_STAGE_RUNNER_MODEL_H
#define SPARKPIPE_SPARK_STAGE_RUNNER_MODEL_H

#include <stdint.h>

#include "sparkpipe/spark_kv_shard.h"
#include "sparkpipe/spark_stage_runner.h"
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_STAGE_RUNNER_MODEL_ABI_VERSION 8u
#define SPARK_STAGE_RUNNER_NO_ROW 0xffffffffu
#define SPARK_STAGE_RUNNER_ROUND_ALL 0u
#define SPARK_STAGE_RUNNER_ROUND_BEGIN 1u
#define SPARK_STAGE_RUNNER_ROUND_FINISH 2u
#define SPARK_STAGE_RUNNER_ROUND_NO_WIRE 0x80000000u
#define SPARK_STAGE_RUNNER_LANES 2u
#define SPARK_STAGE_RUNNER_GRAPH_ROWS 64u
#define SPARK_STAGE_RUNNER_ROW_STATE_READ 0u
#define SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN 1u

struct SparkWeightdLazyPack;
struct SparkWeightdManifest;

typedef struct SparkStageRunnerServices {
	void *context;
	SparkStatus (*round)(void *context, SparkDeviceQueue *stream, uint32_t operation, uint32_t stage, uint32_t rows,
		uint32_t row_elements, const void *local, void *full);
	uint32_t (*published)(void *context);
	void (*fail)(void *context, SparkStatus status);
	SparkStatus (*expert_weights)(void *context, uint32_t layer, const uint32_t *group_row_offset_device,
		uint32_t routed_rows, const void **w1, const void **w2);
	SparkStatus (*expert_weights_ahead)(void *context, uint32_t layer, uint32_t routed_rows, const void **w1,
    const void **w2);
	void (*layer_done)(void *context, uint32_t layer);
	void (*row_state)(void *context, uint32_t layer, uint32_t phase);
} SparkStageRunnerServices;

typedef struct SparkStageRunnerStep {
	uint16_t *hidden_bf16;
	const uint32_t *positions;
	const uint32_t *context_length;
	const uint32_t *sequence_of_row;
	const uint32_t *sequence_row_begin;
	const uint32_t *sequence_row_indices;
	const uint32_t *recurrent_index;
	uint32_t gather_sequence;
	uint32_t gather_context;
	uint32_t rows;
	uint32_t sequences;
	uint32_t commit;
	uint32_t context;
	uint32_t multiprocessors;
	uint32_t last_rows_only;
	uint32_t every_row_hidden;
	const uint32_t *token_ids;
	const uint32_t *host_positions;
	const uint32_t *host_sequence_of_row;
	const uint32_t *host_state_target;
	uint32_t graph_key;
	const uint32_t *route_override;
	uint32_t route_override_width;
	uint32_t *route_fault;
	uint32_t dispatch_row_offset;
	uint32_t tree;
	const uint32_t *slots;
	const uint32_t *fork_positions;
	const uint32_t *slot_offsets;
	const uint32_t *parent_rows;
	const uint32_t *state_loads;
	const uint32_t *state_saves;
	const uint32_t *host_slots;
	const uint32_t *host_parent_rows;
} SparkStageRunnerStep;

typedef struct SparkStageRunnerModelGeometry {
	uint32_t hidden;
	uint32_t vocab;
	uint32_t total_layers;
	uint32_t first_layer;
	uint32_t layer_count;
	float rms_epsilon;
	uint64_t sideband_bytes_per_row;
	uint64_t pack_bytes;
	uint64_t embed_offset;
	uint64_t embed_bytes;
	uint32_t embed_rows;
	uint64_t head_norm_offset;
	uint64_t head_norm_bytes;
	uint64_t head_offset;
	uint64_t head_bytes;
	uint32_t head_rows;
	uint32_t head_norm_f32;
	uint32_t head_norm_round_first;
	uint32_t head_prenormed;
	float logit_softcap;
	float logit_scale;
	uint32_t kv_layer_count;
	uint64_t kv_layer_page_bytes;
	uint32_t kv_second_layer_count;
	uint64_t kv_second_layer_page_bytes;
	SparkKvShard kv_shard;
	uint64_t recurrent_bytes;
	uint32_t tree_verify;
	uint32_t tree_slot_grain;
	uint32_t experts;
	uint32_t top_k;
	uint32_t lease_tensor_base;
	const uint64_t *expert_w1_offset;
	const uint64_t *expert_w2_offset;
	uint32_t embed_alias_first;
	uint32_t embed_alias_count;
	uint32_t embed_alias_row;
	uint32_t embed_gather;
	uint32_t graph_ignores_gather, sparse_context_threshold;
	uint32_t input_width;
	uint32_t tap_width;
} SparkStageRunnerModelGeometry;

typedef struct SparkStageRunnerDeviceWeights {
	uint64_t pack_address;
	uint64_t pack_bytes;
	uint8_t pack_sha256[32];
} SparkStageRunnerDeviceWeights;

typedef struct SparkStageRunnerModelOpen {
	const SparkStageRunnerConfiguration *configuration;
	const SparkStageRunnerServices *services;
	SparkDeviceQueue *stream;
} SparkStageRunnerModelOpen;

typedef struct SparkStageRunnerStreamedPrefill {
	uint64_t sequence_id;
	uint32_t first_position;
	uint32_t token_count;
	const uint32_t *token_ids;
	uint32_t sequence_slot;
	uint32_t state_target;
	uint32_t multiprocessors;
	uint32_t reserved0;
	uint32_t *route_fault;
} SparkStageRunnerStreamedPrefill;

struct SparkStageRunnerModelInterface {
	uint32_t abi_version;
	const char *tag;
	const char *weightd_model;
	const char *weightd_revision;
	SparkStatus (*open)(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry);
	SparkStatus (*manifest_check)(void *model, const struct SparkWeightdManifest *manifest);
	SparkStatus (*bind)(void *model, struct SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geometry);
	void (*close)(void *model);
	SparkStatus (*step)(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream);
	SparkStatus (*sideband)(void *model, uint32_t to_buffer, const void *hidden, void *buffer, uint64_t bytes,
    uint32_t rows, SparkDeviceQueue *stream);
	SparkStatus (*attach_kv)(void *model, const SparkStageRunnerKv *kv);
	SparkStatus (*recurrent_copy)(void *model, uint32_t to_buffer, uint32_t slot, void *buffer, uint64_t bytes,
    SparkDeviceQueue *stream);
	SparkStatus (*reset_slot)(void *model, uint32_t slot, SparkDeviceQueue *stream);
	const void *(*probe_buffers)(void *model);
	void (*report)(void *model, uint32_t rank);
	uint32_t (*graph_key)(void *model, const SparkStageRunnerStep *step);
	SparkStatus (*lane)(void *model, uint32_t lane, const SparkStageRunnerStep *step,
    const SparkStageRunnerServices *services, void **lane_model);
	SparkStatus (*keep_rows)(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
    SparkDeviceQueue *stream);
	SparkStatus (*tap_plan)(void *model, const SparkStageRunnerTapPlan *plan);
	SparkStatus (*bind_device)(void *model, const SparkStageRunnerDeviceWeights *weights,
    SparkStageRunnerModelGeometry *geometry);
	SparkStatus (*check)(void *model);
	SparkStatus (*streamed_prefill)(void *model, const SparkStageRunnerStreamedPrefill *request,
    const SparkStageRunnerServices *services);
	SparkStatus (*begin)(void *model, const SparkStageRunnerStep *step, void *frame, void *queue);
	SparkStatus (*wave)(void *model, void *frame, void *queue, uint32_t *more);
	SparkStatus (*layer)(void *model, void *frame, uint32_t index, void *queue);
	SparkStatus (*wave_end)(void *model, void *frame, void *queue);
	SparkStatus (*end)(void *model, void *frame, SparkStatus status, void *queue);
	uint32_t frame_bytes;
	uint32_t chunk_rows;
	SparkStatus (*rebind)(void *model, struct SparkWeightdLazyPack *lazy_pack);
	SparkStatus (*post_logits)(void *model, float *logits, uint64_t count, SparkDeviceQueue *stream);
};

static inline uint32_t SparkStageGatherParts(uint32_t ranks, uint32_t width, uint32_t limit)
{
	uint32_t p = (ranks <= 1u || width == 0u || limit == 0u) ? 1u : (uint32_t)(((uint64_t)width + limit - 1u) / limit);
	while ( width != 0u && width % p != 0u ) { ++p; }
	return p;
}

#ifdef __cplusplus
}
#endif

#endif
