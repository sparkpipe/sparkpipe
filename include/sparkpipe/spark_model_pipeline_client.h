#pragma once

#include <stdint.h>

#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_model_resident_client.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_MODEL_PIPELINE_CLIENT_ABI_VERSION 11u
#define SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX UINT32_MAX
#define SPARK_MODEL_PIPELINE_STAGE_COMPLETION_FLAG_CLIENT_ELAPSED_VALID \
	UINT32_C(0x00000001)
#define SPARK_MODEL_PIPELINE_STAGE_COMPLETION_FLAG_CLIENT_COMPLETION_TIME_VALID \
	UINT32_C(0x00000002)
#define SPARK_MODEL_PIPELINE_STAGE_COMPLETION_KNOWN_FLAGS \
	(SPARK_MODEL_PIPELINE_STAGE_COMPLETION_FLAG_CLIENT_ELAPSED_VALID | \
	 SPARK_MODEL_PIPELINE_STAGE_COMPLETION_FLAG_CLIENT_COMPLETION_TIME_VALID)

typedef struct SparkModelPipelineClient SparkModelPipelineClient;

typedef struct SparkModelPipelineStageCompletion {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t stage_index;
	uint32_t work_kind;
	uint32_t active_sequence_count;
	uint32_t row_count;
	uint32_t status;
	uint32_t flags;
	uint64_t submission_id;
	uint64_t queue_delay_ns;
	uint64_t service_time_ns;
	uint64_t device_memcpy_bytes;
	uint64_t host_staging_bytes;
	uint64_t client_elapsed_ns;
	uint64_t client_completion_time_ns;
} SparkModelPipelineStageCompletion;

typedef void (*SparkModelPipelineStageCompletionFunction)(void *completion_context,
	const SparkModelPipelineStageCompletion *completion);

typedef struct SparkModelPipelineClientConfiguration {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t connect_timeout_ms;
	uint32_t reserved0;
	const SparkModelResidentDeployment *deployment;
	const char *runtime_root;
	SparkModelResidentSubmitResultFunction submit_result_function;
	void *submit_result_context;
	SparkModelServingCompletionFunction completion_function;
	void *completion_context;
	SparkModelPipelineStageCompletionFunction stage_completion_function;
	void *stage_completion_context;
} SparkModelPipelineClientConfiguration;

typedef struct SparkModelPipelineClientView {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t rank_count;
	uint32_t connected_rank_count;
	uint32_t active_transaction_count;
	uint32_t transaction_capacity;
	uint32_t failed_status;
	uint32_t failed_stage_index;
	uint32_t active_continue_lease_count;
	uint32_t first_disconnected_rank;
	uint32_t max_sequence_positions;
	uint32_t reserved0;
	uint64_t submitted_count;
	uint64_t continued_count;
	uint64_t admitted_count;
	uint64_t rejected_count;
	uint64_t completed_count;
} SparkModelPipelineClientView;

#define SPARK_MODEL_PIPELINE_CLIENT_CONFIGURATION_BYTES \
	((uint32_t)sizeof(SparkModelPipelineClientConfiguration))
#define SPARK_MODEL_PIPELINE_STAGE_COMPLETION_BYTES \
	((uint32_t)sizeof(SparkModelPipelineStageCompletion))
#define SPARK_MODEL_PIPELINE_CLIENT_VIEW_BYTES \
	((uint32_t)sizeof(SparkModelPipelineClientView))

SparkStatus SparkPipeClientConnect(const SparkModelPipelineClientConfiguration *configuration,
	SparkModelPipelineClient **pipeline_out);
void SparkPipeClientDestroy(SparkModelPipelineClient *pipeline);
SparkStatus SparkPipeClientSubmit(SparkModelPipelineClient *pipeline,
	const SparkModelServingSubmission *submission);
uint64_t SparkPipeClientCtrlGen(const SparkModelPipelineClient *pipeline);
uint32_t SparkPipeClientReady(const SparkModelPipelineClient *pipeline);
uint64_t SparkPipeClientFingerprint(const SparkModelPipelineClient *pipeline);
uint64_t SparkPipeClientFloor(const SparkModelPipelineClient *pipeline);
SparkStatus SparkPipeClientRecover(SparkModelPipelineClient *pipeline);
SparkStatus SparkPipeClientProgress(SparkModelPipelineClient *pipeline,
    uint32_t maximum_message_count_per_rank);
uint64_t SparkPipeClientNextNs(const SparkModelPipelineClient *pipeline);
SparkStatus SparkPipeClientPollFds(const SparkModelPipelineClient *pipeline,
	SparkModelResidentClientPollDescriptor *descriptors, uint32_t descriptor_capacity, uint32_t *descriptor_count_out);
SparkStatus SparkPipeClientViewGet(const SparkModelPipelineClient *pipeline,
    SparkModelPipelineClientView *view);
const SparkModelServingAdapterDescriptor *SparkPipeClientAdapter(
	const SparkModelPipelineClient *pipeline);
SparkStatus SparkPipeClientAskStatus(SparkModelPipelineClient *pipeline);
SparkStatus SparkPipeClientHint(
    SparkModelPipelineClient *pipeline,const SparkModelServingCacheIdentity *identity,uint32_t token_count);
SparkStatus SparkPipeClientProbe(
    SparkModelPipelineClient *pipeline,const SparkModelServingCacheIdentity *identity,uint32_t token_count);
SparkStatus SparkPipeClientRankProbe(
    const SparkModelPipelineClient *pipeline,uint32_t rank_index,SparkModelResidentCacheProbeReport *report);
SparkStatus SparkPipeClientRankStatus(const SparkModelPipelineClient *pipeline,
	uint32_t rank_index, SparkModelResidentStatusReport *report);

#define SparkModelPipelineClientConnect SparkPipeClientConnect
#define SparkModelPipelineClientDestroy SparkPipeClientDestroy
#define SparkModelPipelineClientSubmit SparkPipeClientSubmit
#define SparkModelPipelineClientControlGeneration SparkPipeClientCtrlGen
#define SparkModelPipelineClientAllRanksReady SparkPipeClientReady
#define SparkModelPipelineClientSessionFingerprint SparkPipeClientFingerprint
#define SparkModelPipelineClientSubmissionFloor SparkPipeClientFloor
#define SparkModelPipelineClientRecover SparkPipeClientRecover
#define SparkModelPipelineClientProgress SparkPipeClientProgress
#define SparkModelPipelineClientNextProgressNs SparkPipeClientNextNs
#define SparkModelPipelineClientGetPollDescriptors SparkPipeClientPollFds
#define SparkModelPipelineClientGetView SparkPipeClientViewGet
#define SparkModelPipelineClientGetAdapterDescriptor SparkPipeClientAdapter
#define SparkModelPipelineClientRequestStatus SparkPipeClientAskStatus
#define SparkModelPipelineClientCacheHint SparkPipeClientHint
#define SparkModelPipelineClientCacheProbe SparkPipeClientProbe
#define SparkModelPipelineClientGetRankCacheProbe SparkPipeClientRankProbe
#define SparkModelPipelineClientGetRankStatus SparkPipeClientRankStatus

#ifdef __cplusplus
}
#endif
