#pragma once

#include <stdint.h>

#include "sparkpipe/spark_poll_descriptor.h"

#include "sparkpipe/spark_model_resident_endpoint.h"
#include "sparkpipe/spark_model_resident_ipc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION 11u
#define SPARK_MODEL_RESIDENT_CLIENT_MAX_QUEUE_CAPACITY 256u
#define SPARK_MODEL_RESIDENT_CLIENT_POLL_READ UINT32_C(0x00000001)
#define SPARK_MODEL_RESIDENT_CLIENT_POLL_WRITE UINT32_C(0x00000002)

typedef struct SparkModelResidentClient SparkModelResidentClient;

typedef void (*SparkModelResidentSubmitResultFunction)(void *result_context, uint64_t submission_id,
    SparkStatus status);
typedef void (*SparkModelResidentDecisionResultFunction)(void *result_context,
	uint64_t submission_id, uint32_t decision_kind, SparkStatus status);

typedef struct SparkModelResidentClientConfiguration {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t rank_index;
	uint32_t stage_index;
	uint32_t connect_timeout_ms;
	uint32_t reserved0;
	uint64_t session_epoch;
	SparkModelServingRuntimeLimits runtime_limits;
	SparkModelResidentEndpoint endpoint;
	const SparkModelServingAdapterDescriptor *adapter_descriptor;
	SparkModelResidentSubmitResultFunction submit_result_function;
	void *submit_result_context;
	SparkModelResidentDecisionResultFunction decision_result_function;
	void *decision_result_context;
	SparkModelServingCompletionFunction completion_function;
	void *completion_context;
} SparkModelResidentClientConfiguration;

typedef SparkPollDescriptor SparkModelResidentClientPollDescriptor;

typedef struct SparkModelResidentClientView {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t connected;
	uint32_t queued_message_count;
	uint32_t pending_submission_count;
	uint32_t queue_capacity;
	uint32_t max_active_sequence_count;
	uint32_t max_input_row_count;
	uint32_t resident_sequence_capacity;
	uint32_t kv_logical_page_capacity;
	uint32_t kv_physical_page_capacity;
	uint32_t prepared_submission_count;
	uint32_t max_sequence_positions;
	uint32_t reserved0;
	uint64_t client_generation;
	uint64_t submission_id_floor;
	uint64_t submitted_count;
	uint64_t prepared_count;
	uint64_t continued_count;
	uint64_t admitted_count;
	uint64_t rejected_count;
	uint64_t aborted_count;
	uint64_t completed_count;
} SparkModelResidentClientView;

typedef struct SparkModelResidentStatusReport {
	uint64_t generation;
	uint64_t received_ns;
	uint64_t client_generation;
	uint32_t status;
	uint32_t rank_index;
	uint32_t stage_index;
	uint32_t residentd_pid;
	SparkModelServingAdapterSnapshot adapter_snapshot;
} SparkModelResidentStatusReport;

typedef struct SparkModelResidentCacheProbeReport {
	uint64_t generation;
	SparkModelServingCacheIdentity identity;
	uint32_t token_count;
	uint32_t status;
	SparkModelServingCacheProbe probe;
} SparkModelResidentCacheProbeReport;

#define SPARK_MODEL_RESIDENT_CLIENT_CONFIGURATION_BYTES \
	((uint32_t)sizeof(SparkModelResidentClientConfiguration))
#define SPARK_MODEL_RESIDENT_CLIENT_POLL_DESCRIPTOR_BYTES \
	((uint32_t)sizeof(SparkModelResidentClientPollDescriptor))
#define SPARK_MODEL_RESIDENT_CLIENT_VIEW_BYTES \
	((uint32_t)sizeof(SparkModelResidentClientView))

#define SparkModelResidentClientFailStop SparkResidentClientFailStop
#define SparkModelResidentClientCanQueueContinuation SparkResidentClientCanContinue
#define SparkModelResidentClientCanQueueEncodedContinuation SparkResidentClientCanEncoded
#define SparkModelResidentClientQueueEncoded SparkResidentClientSendEncoded
#define SparkModelResidentClientCanQueueDecision SparkResidentClientCanDecide
#define SparkModelResidentClientNextProgressNs SparkResidentClientNextNs
#define SparkModelResidentClientNeedsProgress SparkResidentClientNeedsPoll
#define SparkModelResidentClientGetPollDescriptor SparkResidentClientPollFd
#define SparkModelResidentClientGetView SparkResidentClientViewGet
#define SparkModelResidentClientRequestStatus SparkResidentClientAskStatus
#define SparkModelResidentClientCacheHint SparkResidentClientHintCache
#define SparkModelResidentClientGetStatus SparkResidentClientStatusGet
#define SparkModelResidentClientCacheProbe SparkResidentClientProbeCache
#define SparkModelResidentClientGetCacheProbe SparkResidentClientProbeGet

SparkStatus SparkModelResidentClientConnect(
	const SparkModelResidentClientConfiguration *configuration,
	SparkModelResidentClient **client_out);
void SparkModelResidentClientDestroy(SparkModelResidentClient *client);
void SparkResidentClientFailStop(SparkModelResidentClient *client);
SparkStatus SparkModelResidentClientPrepare(SparkModelResidentClient *client,
	const SparkModelServingSubmission *submission);
SparkStatus SparkResidentClientCanContinue(const SparkModelResidentClient *client,
	const SparkModelServingSubmission *submission);
SparkStatus SparkModelResidentClientContinue(SparkModelResidentClient *client,
	const SparkModelServingSubmission *submission);
SparkStatus SparkResidentClientCanEncoded(const SparkModelResidentClient *client,
	uint64_t submission_id, uint32_t message_bytes);
SparkStatus SparkResidentClientSendEncoded(SparkModelResidentClient *client,
	const SparkModelServingSubmission *submission, const void *message, uint32_t message_bytes);
SparkStatus SparkResidentClientCanDecide(const SparkModelResidentClient *client,
	uint64_t submission_id, uint32_t decision_kind);
SparkStatus SparkModelResidentClientCommit(SparkModelResidentClient *client, uint64_t submission_id);
SparkStatus SparkModelResidentClientAbort(SparkModelResidentClient *client, uint64_t submission_id);
SparkStatus SparkModelResidentClientProgress(
	SparkModelResidentClient *client, uint32_t maximum_message_count);
uint64_t SparkResidentClientNextNs(const SparkModelResidentClient *client);
uint32_t SparkResidentClientNeedsPoll(const SparkModelResidentClient *client);
SparkStatus SparkResidentClientPollFd(const SparkModelResidentClient *client,
	SparkModelResidentClientPollDescriptor *descriptor);
SparkStatus SparkResidentClientViewGet(
	const SparkModelResidentClient *client, SparkModelResidentClientView *view);
SparkStatus SparkResidentClientAskStatus(SparkModelResidentClient *client);
SparkStatus SparkResidentClientHintCache(SparkModelResidentClient *client,
	const SparkModelServingCacheIdentity *identity, uint32_t token_count);
SparkStatus SparkResidentClientStatusGet(
	const SparkModelResidentClient *client, SparkModelResidentStatusReport *report);
SparkStatus SparkResidentClientProbeCache(SparkModelResidentClient *client,
	const SparkModelServingCacheIdentity *identity, uint32_t token_count);
SparkStatus SparkResidentClientProbeGet(
	const SparkModelResidentClient *client, SparkModelResidentCacheProbeReport *report);

#ifdef __cplusplus
}
#endif
