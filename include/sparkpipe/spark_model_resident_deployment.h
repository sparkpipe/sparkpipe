#pragma once

#include <stddef.h>
#include <stdint.h>

#include "sparkpipe/spark_model_resident_endpoint.h"
#include "sparkpipe/spark_model_serving_adapter.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_MODEL_RESIDENT_DEPLOYMENT_ABI_VERSION 4u
#define SPARK_MODEL_RESIDENT_DRAFT_TARGET_BYTES 32u
#define SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH 16u
#define SPARK_MODEL_RESIDENT_DRAFT_MAX_WAIT_MS 1000u
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_EOS_TOKEN_COUNT 16u
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_TEXT_PROMPT_PREFIX_COUNT 4u
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_SCHEMA_VERSION 2u
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT \
	SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT
#define SPARK_MODEL_RESIDENT_DEPLOYMENT_PATH_BYTES 4096u
#define SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS 8u

typedef struct SparkModelResidentChatTemplate {
	uint32_t declared;
	uint32_t stop_marker_count;
	char *prefix;
	char *thinking_prefix;
	char *plain_prefix;
	char *system_suffix;
	char *system_suffix_thinking;
	char *system;
	char *system_thinking;
	char *user;
	char *observation;
	char *assistant;
	char *assistant_thinking;
	char *assistant_suffix;
	char *turn_suffix;
	char *generation;
	char *generation_thinking;
	char *stop_markers[SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS];
	uint32_t control_marker_count;
	char *control_markers[SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS];
	char *user_suffix;
	char *system_turn_suffix;
	char *observation_suffix;
} SparkModelResidentChatTemplate;

typedef struct SparkModelResidentDeploymentNode {
	uint32_t rank_index;
	uint32_t stage_index;
	char *runtime_root;
	char *node_target;
	char *transport_host;
	char *adapter_configuration_path;
	char *kv_backing_directory;
	char *kv_partition;
	uint64_t kv_backing_maximum_bytes;
	char *kv_snapshot_directory;
	SparkModelResidentEndpoint control_endpoint;
} SparkModelResidentDeploymentNode;

typedef struct SparkModelResidentDraftServer {
	char *host;
	uint32_t port;
	uint32_t depth;
	uint32_t wait_ms;
	float min_confidence, draft_rate_floor;
	char target_model[SPARK_MODEL_RESIDENT_DRAFT_TARGET_BYTES];
} SparkModelResidentDraftServer;

typedef struct SparkModelResidentDeployment {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t schema_version;
	uint32_t node_count;
	uint32_t coordinator_rank_index;
	uint32_t max_shared_input_row_count;
	uint32_t streamed_prefill_min_tokens;
	SparkModelServingRuntimeLimits runtime_limits;
	char *adapter_shared_object_path;
	char *driver_shared_object_path;
	char *driver_program_name;
	char *transport_shared_object_path;
	char *transport_mode;
	uint32_t transport_control_port_base;
	char *tokenizer_asset_path;
	uint32_t tokenizer_vocabulary_size;
	char *tokenizer_asset_sha256;
	uint32_t tokenizer_text_prompt_prefix_count;
	uint32_t tokenizer_text_prompt_prefix_ids[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_TEXT_PROMPT_PREFIX_COUNT];
	char *weightd_socket_path;
	SparkModelResidentDraftServer draft_server;
	uint32_t eos_token_count;
	uint32_t eos_token_ids[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_EOS_TOKEN_COUNT];
	uint32_t max_sequence_positions;
	uint32_t request_inflight_budget_ms;
	uint32_t reserved;
	void *string_arena;
	size_t string_arena_bytes;
	SparkModelResidentChatTemplate chat_template;
	SparkModelResidentDeploymentNode nodes[
		SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
} SparkModelResidentDeployment;

#define SPARK_MODEL_RESIDENT_DEPLOYMENT_BYTES \
	((uint32_t)sizeof(SparkModelResidentDeployment))

void SparkResidentDeployReset(SparkModelResidentDeployment *deployment);
void SparkResidentDeployDestroy(SparkModelResidentDeployment *deployment);
SparkStatus SparkResidentDeployLoad(
	const char *path,
	SparkModelResidentDeployment *deployment);
SparkStatus SparkResidentDeployCheckAdapter(
	const SparkModelResidentDeployment *deployment,
	const SparkModelServingAdapterDescriptor *descriptor);
const SparkModelResidentDeploymentNode *SparkResidentDeployFindRank(
	const SparkModelResidentDeployment *deployment,
	uint32_t rank_index);
const SparkModelResidentDeploymentNode *SparkResidentDeployFindStage(
	const SparkModelResidentDeployment *deployment,
	uint32_t stage_index);
SparkStatus SparkResidentDeployResolvePath(
	const SparkModelResidentDeploymentNode *node,
	const char *relative_path,
	char *resolved_path,
	uint32_t resolved_path_bytes);

#define SparkModelResidentDeploymentReset SparkResidentDeployReset
#define SparkModelResidentDeploymentDestroy SparkResidentDeployDestroy
#define SparkModelResidentDeploymentLoad SparkResidentDeployLoad
#define SparkModelResidentDeploymentValidateForAdapter SparkResidentDeployCheckAdapter
#define SparkModelResidentDeploymentFindRank SparkResidentDeployFindRank
#define SparkModelResidentDeploymentFindStage SparkResidentDeployFindStage
#define SparkModelResidentDeploymentResolvePath SparkResidentDeployResolvePath

#ifdef __cplusplus
}
#endif
