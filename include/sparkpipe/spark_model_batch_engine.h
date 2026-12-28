#pragma once

#include <stdint.h>

#include "sparkpipe/spark_model_pipeline_client.h"
#include "sparkpipe/spark_sampling.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_MODEL_BATCH_ENGINE_ABI_VERSION 17u
#define SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX 8u
#define SPARK_MODEL_BATCH_ENGINE_MAX_STOP_TOKEN_COUNT 16u
#define SPARK_MODEL_BATCH_ENGINE_MAX_REQUEST_STOP_TOKEN_COUNT 16u
#define SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS 4u
#define SPARK_MODEL_BATCH_ENGINE_INVALID_REQUEST_HANDLE 0u
#define SPARK_MODEL_BATCH_ENGINE_STATUS_COUNTER_COUNT 32u
#define SPARK_MODEL_BATCH_PRIORITY_BACKGROUND 0u
#define SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE 2u
#define SPARK_MODEL_BATCH_ENGINE_INTERACTIVE_RESERVE_SEQUENCES 2u
#define SPARK_MODEL_BATCH_ENGINE_DEFAULT_CONCURRENT_PREFILL_ROWS 256u
#define SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS (SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT + 1u)

#define SPARK_MODEL_BATCH_EVENT_REQUEST_ACCEPTED 1u
#define SPARK_MODEL_BATCH_EVENT_TOKEN 2u
#define SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED 3u
#define SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED 4u
#define SPARK_MODEL_BATCH_EVENT_ERROR 5u

#define SPARK_MODEL_BATCH_EVENT_FLAG_STOP_TOKEN UINT32_C(0x00000001)
#define SPARK_MODEL_BATCH_EVENT_KNOWN_FLAGS \
	SPARK_MODEL_BATCH_EVENT_FLAG_STOP_TOKEN

#define SPARK_MODEL_BATCH_ENGINE_FLAG_DECODE_AFTER_PREFILL UINT32_C(0x00000001)
#ifdef DEBUG
#define SPARK_MODEL_BATCH_ENGINE_KNOWN_FLAGS \
	SPARK_MODEL_BATCH_ENGINE_FLAG_DECODE_AFTER_PREFILL
#else
#define SPARK_MODEL_BATCH_ENGINE_KNOWN_FLAGS UINT32_C(0)
#endif

typedef uint64_t SparkModelBatchRequestHandle;
typedef struct SparkModelBatchEngine SparkModelBatchEngine;

typedef struct SparkModelBatchEvent {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t kind;
	uint32_t flags;
	uint32_t status;
	uint32_t token_id;
	uint32_t token_index;
	uint32_t generated_token_count;
	uint32_t cached_prompt_token_count;
	uint64_t monotonic_ns;
	uint64_t request_id;
	uint64_t sequence_id;
	SparkModelBatchRequestHandle request_handle;
	uint32_t stale_prefix_recompute_count;
	uint64_t first_dispatch_ns;
	uint64_t restore_wait_ns;
	uint64_t background_wait_ns;
	uint32_t matched_prompt_token_count;
	uint32_t logprob_count;
	SparkSamplingLogprob logprobs[SPARK_SAMPLING_MAX_LOGPROBS];
} SparkModelBatchEvent;

typedef void (*SparkModelBatchEventFunction)(void *event_context, const SparkModelBatchEvent *event);

typedef struct SparkModelBatchEngineConfiguration {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t flags;
	uint32_t connect_timeout_ms;
	uint32_t request_capacity;
	uint32_t max_context_tokens;
	uint32_t max_prefill_rows_per_submission;
	uint32_t maximum_messages_per_rank_per_progress;
	uint32_t stop_token_count;
	uint32_t stop_token_ids[SPARK_MODEL_BATCH_ENGINE_MAX_STOP_TOKEN_COUNT];
	uint64_t inflight_budget_ns;
	const SparkModelResidentDeployment *deployment;
	const char *runtime_root;
	const char *prefix_index_path;
	const char *const *peer_prefix_index_paths;
	uint32_t peer_prefix_index_count;
	uint32_t max_concurrent_prefill_rows;
	SparkModelBatchEventFunction event_function;
	void *event_context;
	SparkModelPipelineStageCompletionFunction stage_completion_function;
	void *stage_completion_context;
} SparkModelBatchEngineConfiguration;

typedef struct SparkModelBatchSubmitRequest {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t priority;
	uint32_t output_token_budget;
	uint64_t request_id;
	uint64_t sequence_id;
	const uint32_t *prompt_token_ids;
	uint32_t prompt_token_count;
	float temperature;
	uint64_t seed;
	float top_p;
	uint32_t top_k;
	uint32_t logprobs;
	uint64_t deadline_ns;
	uint32_t drafts_disabled;
	uint32_t stop_token_count;
	const uint32_t *stop_token_ids;
	uint32_t cache_point_count;
	uint32_t cache_points[SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS];
	uint32_t cache_point_min_advance;
} SparkModelBatchSubmitRequest;

typedef struct SparkModelBatchEngineView {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t admission_open;
	uint32_t request_capacity;
	uint32_t live_request_count;
	uint32_t queued_prefill_count;
	uint32_t ready_decode_count;
	uint32_t inflight_submission_count;
	uint32_t inflight_kv_lane_count;
	uint32_t inflight_kv_page_count;
	uint32_t kv_physical_page_capacity;
	uint32_t kv_logical_page_capacity;
	uint32_t failed_status;
	uint32_t context_limit;
	uint32_t cache_block_token_count;
	uint64_t submitted_request_count;
	uint64_t completed_request_count;
	uint64_t cancelled_request_count;
	uint64_t emitted_token_count;
	uint64_t rejected_submission_count_by_status[SPARK_MODEL_BATCH_ENGINE_STATUS_COUNTER_COUNT];
	uint64_t rejected_lane_count;
	uint64_t prefix_hit_count;
	uint64_t prefix_miss_count;
	uint64_t prefix_hit_token_count;
	uint64_t stale_prefix_recompute_count;
	uint64_t stale_prefix_isolation_count;
	uint64_t first_token_count;
	uint64_t queue_ns_total;
	uint64_t prefill_ns_total;
	uint64_t ttft_ns_total;
	uint64_t ttft_ns_maximum;
	uint64_t prefix_index_save_count;
	uint64_t prefix_index_save_failure_count;
	uint64_t prefix_index_write_ns_total;
	uint64_t prefix_index_write_ns_maximum;
	uint64_t prefix_index_export_ns_maximum;
	uint64_t prefix_index_loaded_record_count;
	uint64_t prefix_index_refused_count;
	uint64_t prefix_index_reimported_record_count;
	uint64_t speculative_verify_lane_count;
	uint64_t speculative_draft_token_count;
	uint64_t speculative_accepted_token_count;
	uint64_t speculative_tree_frame_count;
	uint64_t speculative_tree_branch_frame_count;
	uint64_t speculative_tree_branch_accepted_count;
	uint64_t peer_prefix_import_count;
	uint64_t peer_prefix_imported_record_count;
	SparkModelPipelineClientView pipeline;
} SparkModelBatchEngineView;

typedef struct SparkModelBatchCacheState {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t prompt_token_count;
	uint32_t matched_token_count;
	uint32_t resume_token_count;
	uint32_t probed_token_count;
	uint32_t rank_count;
	uint32_t reported_rank_count;
	uint32_t failed_rank_count;
	uint32_t held_token_count;
	uint32_t resident_token_count;
	uint32_t saved_token_count;
	uint32_t state_token_count;
	uint32_t read_token_count;
	uint32_t cache_block_token_count;
	uint32_t cache_checkpoint_token_count;
	SparkModelServingCacheIdentity identity;
} SparkModelBatchCacheState;

#define SPARK_MODEL_BATCH_ENGINE_DEFAULT_INFLIGHT_BUDGET_NS UINT64_C(900000000000)
#define SPARK_MODEL_BATCH_ENGINE_MIN_INFLIGHT_BUDGET_NS UINT64_C(1000000000)
#define SPARK_MODEL_BATCH_ENGINE_STREAMED_INFLIGHT_NS_PER_TOKEN UINT64_C(10000000)
#define SPARK_MODEL_BATCH_EVENT_BYTES \
	((uint32_t)sizeof(SparkModelBatchEvent))
#define SPARK_MODEL_BATCH_ENGINE_CONFIGURATION_BYTES \
	((uint32_t)sizeof(SparkModelBatchEngineConfiguration))
#define SPARK_MODEL_BATCH_SUBMIT_REQUEST_BYTES \
	((uint32_t)sizeof(SparkModelBatchSubmitRequest))
#define SPARK_MODEL_BATCH_ENGINE_VIEW_BYTES \
	((uint32_t)sizeof(SparkModelBatchEngineView))

SparkStatus SparkModelBatchEngineConnect(const SparkModelBatchEngineConfiguration *configuration,
	SparkModelBatchEngine **engine_out);
SparkStatus SparkModelBatchEngineDestroy(SparkModelBatchEngine *engine);
SparkStatus SparkModelBatchEngineSubmit(SparkModelBatchEngine *engine,
	const SparkModelBatchSubmitRequest *request, SparkModelBatchRequestHandle *request_handle_out);
SparkStatus SparkModelBatchEngineCancel(SparkModelBatchEngine *engine, SparkModelBatchRequestHandle request_handle);
SparkStatus SparkModelBatchEngineProgress(SparkModelBatchEngine *engine, uint32_t maximum_new_submission_count);
SparkStatus SparkBatchCloseAdmit(SparkModelBatchEngine *engine);

SparkStatus SparkBatchReopenAdmit(SparkModelBatchEngine *engine);
SparkStatus SparkBatchShutdown(SparkModelBatchEngine *engine);
uint64_t SparkBatchNextNs(const SparkModelBatchEngine *engine);
SparkStatus SparkBatchPollFds(const SparkModelBatchEngine *engine,
	SparkModelResidentClientPollDescriptor *descriptors, uint32_t descriptor_capacity, uint32_t *descriptor_count_out);
SparkStatus SparkBatchGetView(const SparkModelBatchEngine *engine, SparkModelBatchEngineView *view);
SparkStatus SparkBatchCacheBegin(SparkModelBatchEngine *engine,
	const uint32_t *prompt_token_ids, uint32_t token_count,
	const SparkModelServingCacheIdentity *identity, SparkModelBatchCacheState *state);
SparkStatus SparkBatchCachePoll(SparkModelBatchEngine *engine, SparkModelBatchCacheState *state);
void SparkBatchCacheEnd(SparkModelBatchEngine *engine);
SparkStatus SparkBatchRankStatus(const SparkModelBatchEngine *engine,
	uint32_t rank_index, SparkModelResidentStatusReport *report);
const SparkModelServingAdapterDescriptor *SparkBatchGetAdapter(
    const SparkModelBatchEngine *engine);
void SparkBatchSeedId(SparkModelBatchEngine *engine, uint64_t next_submission_id);
uint64_t SparkBatchPeekId(const SparkModelBatchEngine *engine);
uint64_t SparkBatchSessionFp(const SparkModelBatchEngine *engine);
uint32_t SparkBatchRanksReady(const SparkModelBatchEngine *engine);
uint64_t SparkBatchFreeWords(const SparkModelBatchEngine *engine);


#define SparkModelBatchEngineCloseAdmission SparkBatchCloseAdmit
#define SparkModelBatchEngineReopenAdmission SparkBatchReopenAdmit
#define SparkModelBatchEngineBeginShutdown SparkBatchShutdown
#define SparkModelBatchEngineNextProgressNs SparkBatchNextNs
#define SparkModelBatchEngineGetPollDescriptors SparkBatchPollFds
#define SparkModelBatchEngineGetView SparkBatchGetView
#define SparkModelBatchEngineCacheStateBegin SparkBatchCacheBegin
#define SparkModelBatchEngineCacheStatePoll SparkBatchCachePoll
#define SparkModelBatchEngineCacheStateEnd SparkBatchCacheEnd
#define SparkModelBatchEngineGetRankStatus SparkBatchRankStatus
#define SparkModelBatchEngineGetAdapterDescriptor SparkBatchGetAdapter
#define SparkModelBatchEngineSeedSubmissionId SparkBatchSeedId
#define SparkModelBatchEnginePeekSubmissionId SparkBatchPeekId
#define SparkModelBatchEngineSessionFingerprint SparkBatchSessionFp
#define SparkModelBatchEngineAllRanksReady SparkBatchRanksReady
#define SparkModelBatchEngineFreeSlotTokenWords SparkBatchFreeWords

#ifdef __cplusplus
}
#endif
