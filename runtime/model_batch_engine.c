#include "sparkpipe/spark_model_batch_engine.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_error_site.h"
#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "model_batch_scheduler.h"
#include "sparkpipe/spark_draft_bridge.h"
#include "sparkpipe/spark_kv_page_cache.h"
#include "sparkpipe/spark_prefix_cache.h"
#include "sparkpipe/spark_prefix_index_file.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_speculation_frame.h"
#include "sparkpipe/spark_speculation_lookup_draft.h"
#include "sparkpipe/spark_speculation_tree_frame.h"
#define SPARK_MODEL_BATCH_VERIFY_LANES 16u
#define SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS 64u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_LANES 8u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE (2u * SPARK_MODEL_BATCH_MODEL_DRAFT_LANES)
#define SPARK_MODEL_BATCH_DRAFT_WAIT_WEIGHT 0.25f
#define SPARK_MODEL_BATCH_DEFER_POLL_NS UINT64_C(20000000)
#define SPARK_MODEL_BATCH_CHAIN_BUDGET_NS 1000000000.0f
#define SPARK_MODEL_BATCH_PREFILL_WAIT_CHAIN_STEPS 1u
#define SPARK_MODEL_BATCH_REQUEST_FREE 0u
#define SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL 1u
#define SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT 2u
#define SPARK_MODEL_BATCH_REQUEST_READY_DECODE 3u
#define SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT 4u
#define SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE 5u
#define SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT 6u
#define SPARK_MODEL_BATCH_REQUEST_COMPLETING 7u
#define SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH 8u
#define SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT 9u
#define SPARK_MODEL_BATCH_NO_SLOT UINT32_MAX
#define SPARK_MODEL_BATCH_PREFIX_INDEX_SAVE_INTERVAL_NS UINT64_C(10000000000)
#define SPARK_MODEL_BATCH_PEER_PREFIX_INTERVAL_NS UINT64_C(2000000000)
#define SPARK_MODEL_BATCH_STATUS_INTERVAL_NS UINT64_C(1000000000)
#define SPARK_MODEL_BATCH_RESTORE_POLL_MS 2u
#define SPARK_MODEL_BATCH_WARM_PROMPT_CHECKPOINT_BLOCKS 4u
#define SPARK_MODEL_BATCH_SELECT_AGED 1u
#define SPARK_MODEL_BATCH_SELECT_PRIORITY 2u
#define SPARK_MODEL_BATCH_SELECT_FILL 3u
#define SPARK_MODEL_BATCH_LOOKUP_GRAM 3u
#define SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH 64u
#define SPARK_MODEL_BATCH_LOOKUP_BUCKETS 4096u
#define SPARK_MODEL_BATCH_LOOKUP_CANDIDATES 64u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH 8u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH 4u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_SPECULATOR 2u
#define SPARK_MODEL_BATCH_TREE_BRANCHES 6u
#define SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES 16u
#define SPARK_MODEL_BATCH_TREE_MAX_EXTENT 1024u
#define SPARK_MODEL_BATCH_TREE_MIN_GAIN 0.10f
#define SPARK_MODEL_BATCH_TREE_BRANCH_MIN_CONFIDENCE 0.12f
#define SPARK_MODEL_BATCH_MODEL_DRAFT_CONNECT_MS 200u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_IO_SLACK_MS 100u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY 0.85f
#define SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_GAIN 0.3f
#define SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR 0.3f
#define SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_DECAY 0.9f
#define SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_FRAMES 4.0f
#define SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_FLOOR 0.18f
#define SPARK_MODEL_BATCH_RUN_DOUBLE_MAX_RATIO 2.5f
#define SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS 4u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_FAILURE_TOKENS 8u
#define SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_MAX_TOKENS 1024u
_Static_assert(SPARK_STATUS_MAXIMUM < SPARK_MODEL_BATCH_ENGINE_STATUS_COUNTER_COUNT,"every status must have its own rejection counter");
_Static_assert(SPARK_MODEL_BATCH_MODEL_DRAFT_LANES <= SPARK_DRAFT_BRIDGE_MAX_PIPELINE,"model draft lanes must fit bridge pipeline");
typedef struct SparkModelBatchRequestState {
	uint32_t state, generation, next_free_slot, priority, stop_token_count, stop_token_ids[SPARK_MODEL_BATCH_ENGINE_MAX_REQUEST_STOP_TOKEN_COUNT];
	uint64_t deadline_ns;
	uint32_t prompt_token_count, computed_prompt_token_count, generated_token_count, output_token_budget, cancel_pending, expired, resident_bound, busy_restore_count;
	uint64_t busy_since_ns;
	uint32_t prefill_span_limit, busy_retry_backoff_ms;
	uint64_t busy_retry_not_before_ns;
	uint32_t resident_sequence_slot, reserved_kv_page_count, reserved_shared_block_count, terminal_event_kind, terminal_status, scheduling_bypass_count;
	uint32_t cache_prefix_token_count, cache_matched_token_count, cache_published_token_count, cache_pending_token_count, cache_pending_resume, cache_pending_staged;
	uint32_t cache_staged_token_count, cache_deferred_publication, cache_decode_publication_closed;
	uint64_t cache_lookup_epoch, inflight_since_ns, accepted_ns, first_dispatch_ns, restore_since_ns, restore_wait_ns, background_wait_ns, background_wait_until_ns;
	uint32_t stale_prefix_recompute_count, prefix_outcome_recorded, prefix_isolated;
	uint64_t request_id, sequence_id;
	SparkModelServingCacheIdentity cache_prefix_identity;
	uint32_t restore_hint_sent;
	SparkModelServingCacheIdentity cache_published_identity;
	SparkSha256Context cache_published_digest_context;
	uint32_t draft_count, drafts_disabled, cache_point_count, cache_points[SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS], cache_point_min_advance, model_draft_rows;
	uint32_t draft_class, draft_match, high_prior_alpha;
	float draft_expected, draft_frame_ns, draft_path[SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	uint32_t draft_source_end, draft_run_drafts, draft_run_source, draft_proven, draft_rejected_source;
	SparkSpeculationHazard draft_hazards[SPARK_SPECULATION_FRAME_CLASSES];
	uint32_t draft_tokens[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE], draft_tree, draft_trunk_rows;
	uint32_t draft_parent_rows[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t draft_node_classes[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	float model_rate_tokens, model_rate_ns, model_rate_frames, model_wait_ns, trace_draft_wait_ns;
	uint64_t trace_completed_ns;
	uint32_t model_backoff_until, model_backoff_tokens, batch_model_backoff_until, batch_model_backoff_tokens, model_failure_tokens;
	SparkSpeculationLookupIndex lookup;
	SparkRowSampling sampling;
	SparkModelBatchRequestHandle handle;
	uint32_t defer_end, defer_decided;
} SparkModelBatchRequestState;

typedef struct SparkModelBatchCacheDemand {
	uint32_t page_count;
} SparkModelBatchCacheDemand;

typedef struct SparkModelBatchSubmissionState {
	uint32_t active, slot_index, work_kind, lane_count, result_received, admitted, result_status, verify;
	uint64_t submission_id, dispatched_ns;
	uint32_t clean, rows, steps, context;
	uint64_t trace_request_id;
	uint32_t trace_drafts, trace_trunk, tree, trace_class, trace_match;
	float trace_expected, trace_frame_ns, trace_gap_ns, trace_draft_wait_ns;
	uint64_t behind_ns, behind_until_ns;
} SparkModelBatchSubmissionState;

typedef struct SparkModelBatchDraftAsk {
	uint64_t request_id, started_ns;
	uint32_t generation, slot, position, open;
} SparkModelBatchDraftAsk;

typedef struct SparkModelBatchDraftAnswer {
	SparkDraftBridgeNode *nodes;
	uint64_t request_id, collected_ns;
	uint32_t generation, slot, position, node_count, held, usable, declined;
	float wait_ns;
} SparkModelBatchDraftAnswer;

struct SparkModelBatchEngine {
	SparkModelPipelineClient *pipeline;
	const SparkModelServingAdapterDescriptor *adapter_descriptor;
	SparkModelBatchEventFunction event_function;
	void *event_context;
	SparkModelBatchRequestState *requests;
	uint64_t *live_slots;
	SparkModelBatchSubmissionState *submissions;
	uint32_t *request_token_storage, *resident_slot_next, *submission_request_slots, *submission_prefill_counts, verify_capable, tree_capable, tree_slot_grain;
	uint32_t *lookup_heads, *lookup_chain;
	uint64_t verify_lane_count, frame_count[SPARK_SPECULATION_FRAME_ROW_BUCKETS], frame_rows[SPARK_SPECULATION_FRAME_ROW_BUCKETS];
	uint64_t frame_kept[SPARK_SPECULATION_FRAME_ROW_BUCKETS], frame_timed[SPARK_SPECULATION_FRAME_ROW_BUCKETS], frame_ns[SPARK_SPECULATION_FRAME_ROW_BUCKETS];
	uint64_t frame_logged, draft_token_count, accepted_draft_token_count;
	SparkDraftBridge *draft_bridge;
	uint32_t draft_depth, draft_wait_ms;
	float draft_min_confidence, draft_rate_floor;
	uint64_t model_draft_rounds, model_draft_failures, model_draft_declined, batch_verify_frames, batch_draft_declined, model_draft_frames, model_draft_tokens;
	uint64_t model_draft_accepted, model_extension_frames, model_extension_tokens, model_extension_accepted, model_draft_wait_us, model_draft_unavailable;
	uint64_t model_draft_backoffs, tree_frames, tree_branch_frames, tree_branch_accepted, model_draft_abandoned;
	SparkModelBatchDraftAsk draft_asks[SPARK_MODEL_BATCH_MODEL_DRAFT_LANES];
	uint32_t draft_ask_head, draft_ask_count;
	uint64_t draft_wave_started_ns, draft_wave_tick_ns;
	float batch_draft_wait_ns, batch_draft_wait_lanes;
	SparkModelBatchDraftAnswer draft_answers[SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE];
	uint32_t decode_awaits_draft, decode_held, selection_pending, selection_state, selection_count;
	SparkDraftBridgeNode *draft_node_storage;
	SparkDraftBridgeNode *draft_discard_nodes;
	const SparkDraftBridgeNode *draft_nodes;
	uint32_t draft_node_count;
	uint32_t draft_trunk_nodes[SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH + 1u];
	float model_depth_predicted[SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH], model_depth_observed[SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	SparkModelServingLane *scratch_lanes;
	uint32_t *scratch_token_ids, *scratch_row_lane_indices;
	uint64_t *scratch_row_positions, *scratch_row_sequence_ids;
	uint32_t *scratch_row_slots, *scratch_row_parent_rows;
	SparkModelServingCacheIdentity *scratch_block_identities;
	uint32_t scratch_block_identity_count, *scratch_request_slots, *scratch_request_order, scratch_request_order_count, *scratch_prefill_counts, *reserved_blocks;
	uint32_t *shared_block_users, *demand_block_marks, *scratch_shared_blocks;
	SparkPrefixCacheEntry *prefix_cache_entries;
	SparkPrefixCacheSequenceBinding *prefix_cache_bindings;
	uint32_t *prefix_entry_hash_heads, *prefix_binding_lookup_hash_heads, *prefix_binding_sequence_hash_heads;
	SparkPrefixCache prefix_cache;
	SparkSpeculationFrameModel frame_model;
	uint32_t building_verify_frame, served_priority, request_capacity, resident_sequence_capacity, max_context_tokens, context_tokens;
	uint64_t inflight_budget_ns;
	uint32_t max_prefill_rows, max_shared_prefill_rows, streamed_min_tokens, deferring_slot, deferring_generation, max_active_sequence_count, scratch_row_capacity;
	uint32_t submission_capacity, pipeline_depth, maximum_messages_per_rank, stop_token_count;
	uint32_t stop_token_ids[SPARK_MODEL_BATCH_ENGINE_MAX_STOP_TOKEN_COUNT + SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_EOS_TOKEN_COUNT];
	uint32_t free_request_head, free_resident_slot_head, free_resident_slot_count, next_request_scan, admission_open, decode_barrier_closed;
	uint64_t next_progress_ns;
	uint32_t live_request_count, inflight_submission_count, failed_status;
	uint64_t failed_session_fingerprint;
	uint32_t consecutive_pipeline_failures;
	uint64_t circuit_open_until_ns, observed_control_generation;
	char prefix_index_path[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	SparkPrefixIndexWriter prefix_index_writer;
	SparkPrefixCacheCommittedRecord *prefix_index_scratch;
	uint32_t prefix_index_dirty, prefix_index_loaded;
	uint64_t prefix_index_next_save_ns, prefix_index_export_ns_maximum, prefix_index_loaded_record_count, prefix_index_refused_count;
	uint64_t prefix_index_reimported_record_count;
	char peer_prefix_index_paths[SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX][SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	uint64_t peer_prefix_index_stamps[SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX][3];
	uint32_t peer_prefix_index_count;
	uint64_t peer_prefix_next_import_ns, peer_prefix_import_count, peer_prefix_imported_record_count, next_status_ns;
	uint32_t next_work_kind, work_kind_bypass_counts[5], cache_block_token_count, prefix_cache_entry_capacity, prefix_cache_binding_capacity, kv_logical_page_capacity;
	uint32_t kv_physical_page_capacity, reserved_block_stride, shared_block_count, demand_block_epoch, inflight_kv_page_count, reserved_kv_page_count;
	uint32_t selected_kv_page_count, max_concurrent_prefill_rows, active_prefill_budget;
	uint64_t cache_publication_epoch, next_submission_id, submitted_request_count, completed_request_count, cancelled_request_count, emitted_token_count;
	uint64_t rejected_submission_count_by_status[SPARK_MODEL_BATCH_ENGINE_STATUS_COUNTER_COUNT], rejected_lane_count, prefix_hit_count, prefix_miss_count;
	uint64_t restore_hint_count, restore_hint_dropped_count;
	uint32_t probe_active;
	SparkModelBatchCacheState probe_state;
	uint64_t probe_generations[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT], cache_resume_unmarked_count, cache_resume_superseded_count, prefix_hit_token_count;
	uint64_t stale_prefix_recompute_count, stale_prefix_isolation_count, first_token_count, queue_ns_total, prefill_ns_total, ttft_ns_total, ttft_ns_maximum;
};

static uint32_t SparkModelBatchMultiplyFits(uint32_t left,uint32_t right) {
	return(left == 0u || right <= UINT32_MAX / left ? 1u : 0u);
}

uint32_t SparkModelBatchSchedulerPlanCacheBoundLaneCount(uint32_t maximum_lane_count, uint32_t physical_page_capacity, uint32_t inflight_page_count) {
	uint32_t available;
	if ( maximum_lane_count == 0u || physical_page_capacity == 0u ) return(physical_page_capacity == 0u ? maximum_lane_count : 0u);
	available = inflight_page_count < physical_page_capacity ? physical_page_capacity - inflight_page_count : 0u;
	return(maximum_lane_count < available ? maximum_lane_count : available);
}

uint32_t SparkModelBatchSchedulerCacheDemandFits(uint32_t physical_page_capacity, uint32_t used_page_count, uint32_t additional_page_count) {
	if ( physical_page_capacity == 0u ) return(1u);
	return(used_page_count <= physical_page_capacity && additional_page_count <= physical_page_capacity - used_page_count ? 1u : 0u);
}

uint32_t SparkModelBatchSchedulerRequestPageCount(uint32_t block_token_count, uint32_t prompt_token_count, uint32_t output_token_budget) {
	uint32_t processed_token_count,required_page_count;
	if ( block_token_count == 0u || prompt_token_count == 0u || output_token_budget == 0u || output_token_budget - 1u > UINT32_MAX - prompt_token_count )
		return(UINT32_MAX);
	processed_token_count = prompt_token_count + output_token_budget - 1u;
	required_page_count = (processed_token_count / block_token_count) + (processed_token_count % block_token_count != 0u ? 1u : 0u);
	if ( output_token_budget > 1u && prompt_token_count % block_token_count != 0u && required_page_count < prompt_token_count / block_token_count + 2u )
		required_page_count = prompt_token_count / block_token_count + 2u;
	return(required_page_count);
}

uint32_t SparkModelBatchSchedulerRequestFitsPageCapacity(uint32_t block_token_count,
	uint32_t physical_page_capacity, uint32_t prompt_token_count, uint32_t output_token_budget) {
	if ( block_token_count == 0u || physical_page_capacity == 0u ) return(1u);
	return(SparkModelBatchSchedulerRequestPageCount(block_token_count,prompt_token_count,output_token_budget) <= physical_page_capacity ? 1u : 0u);
}

uint32_t SparkModelBatchSchedulerPlanMixedLaneCount(const uint32_t queued_by_kind[5], const uint32_t maximum_by_kind[5], const uint32_t inflight_by_kind[5],
	uint32_t selected_kind, uint32_t submission_capacity) {
	uint32_t inflight,kind;
	if ( queued_by_kind == 0 || maximum_by_kind == 0 || inflight_by_kind == 0 || selected_kind < SPARK_MODEL_SERVING_WORK_KIND_PREFILL || selected_kind > SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH || queued_by_kind[selected_kind] == 0u || maximum_by_kind[selected_kind] == 0u || submission_capacity == 0u )
		return(0u);
	inflight = 0u;
	for (kind=SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind<=SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH; kind++) inflight += inflight_by_kind[kind];
	if ( inflight >= submission_capacity ) return(0u);
	return(queued_by_kind[selected_kind] < maximum_by_kind[selected_kind] ? queued_by_kind[selected_kind] : maximum_by_kind[selected_kind]);
}

uint32_t SparkModelBatchSchedulerPipelineDepth(uint32_t capability_flags,uint32_t stage_count,uint32_t parallel_group_size) {
	if ( stage_count == 0u ) return(1u);
	if ( (capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u && parallel_group_size != 0u )
		return(stage_count / parallel_group_size != 0u ? stage_count / parallel_group_size : 1u);
	if ( (capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u ) return(1u);
	return(stage_count);
}

uint32_t SparkModelBatchSchedulerDecodeWaveOpen(const uint32_t inflight_by_kind[5],uint32_t pipeline_depth) {
	return(inflight_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] < pipeline_depth ? 1u : 0u);
}

uint32_t SparkModelBatchSchedulerChooseWorkKind(const uint32_t queued_by_kind[5],
	const uint32_t minimum_by_kind[5], uint32_t admission_open, uint32_t inflight_submission_count, uint32_t bypass_limit,
	uint32_t *next_work_kind, uint32_t bypass_count_by_kind[5]) {
	uint32_t kind,minimum,offset,selected,start;
	if ( queued_by_kind == 0 || minimum_by_kind == 0 || next_work_kind == 0 || bypass_count_by_kind == 0 ) return(0u);
	start = *next_work_kind;
	if ( start < SPARK_MODEL_SERVING_WORK_KIND_PREFILL || start > SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ) start = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	if ( bypass_limit == 0u ) bypass_limit = 1u;
	for (kind=SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind<=SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH; kind++) {
		minimum = minimum_by_kind[kind] != 0u ? minimum_by_kind[kind] : 1u;
		if ( queued_by_kind[kind] == 0u || queued_by_kind[kind] >= minimum || admission_open == 0u || inflight_submission_count == 0u || kind >= SPARK_MODEL_SERVING_WORK_KIND_RELEASE )
			bypass_count_by_kind[kind] = 0u;
	}
	selected = 0u;
	for (offset=0u; offset<4u; offset++) {
		kind = ((start - 1u + offset) % 4u) + 1u; minimum = minimum_by_kind[kind] != 0u ? minimum_by_kind[kind] : 1u;
		if ( queued_by_kind[kind] != 0u && (kind >= SPARK_MODEL_SERVING_WORK_KIND_RELEASE || admission_open == 0u || inflight_submission_count == 0u || queued_by_kind[kind] >= minimum || bypass_count_by_kind[kind] >= bypass_limit ) )
			selected = kind;
		if ( selected != 0u ) break;
	}
	for (kind=SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind<=SPARK_MODEL_SERVING_WORK_KIND_DECODE; kind++) {
		minimum = minimum_by_kind[kind] != 0u ? minimum_by_kind[kind] : 1u;
		if ( kind != selected && admission_open != 0u && inflight_submission_count != 0u && queued_by_kind[kind] != 0u && queued_by_kind[kind] < minimum && bypass_count_by_kind[kind] != UINT32_MAX )
			bypass_count_by_kind[kind]++;
	}
	if ( selected != 0u ) {
		bypass_count_by_kind[selected] = 0u;
		*next_work_kind = selected == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ? SPARK_MODEL_SERVING_WORK_KIND_PREFILL : selected + 1u;
	}
	return(selected);
}

static uint32_t SparkModelBatchNextLive(const SparkModelBatchEngine *engine, uint32_t from) {
	uint32_t word,words;
	uint64_t bits;
	if ( from >= engine->request_capacity ) return(engine->request_capacity);
	words = (engine->request_capacity + 63u) / 64u; word = from / 64u; bits = engine->live_slots[word] & (~UINT64_C(0) << (from % 64u));
	while ( bits == 0u ) {
		if ( ++word >= words ) return(engine->request_capacity);
		bits = engine->live_slots[word];
	}
	return(word * 64u + (uint32_t)__builtin_ctzll(bits));
}

static void SparkModelBatchMarkLive(SparkModelBatchEngine *engine, uint32_t slot, uint32_t live) {
	if ( live != 0u ) engine->live_slots[slot / 64u] |= UINT64_C(1) << (slot % 64u);
	else
		engine->live_slots[slot / 64u] &= ~(UINT64_C(1) << (slot % 64u));
}

static uint32_t *SparkModelBatchRequestTokens(SparkModelBatchEngine *engine, uint32_t request_slot) {
	return(&engine->request_token_storage[(uint64_t)request_slot * engine->max_context_tokens]);
}

static void SparkModelBatchDigestTokens(SparkSha256Context *context, const uint32_t *tokens, uint32_t token_count) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
	SparkSha256Update(context,tokens,(size_t)token_count * sizeof(tokens[0]));
#else
	uint8_t encoded[sizeof(uint32_t)];
	uint32_t index,token;
	for (index=0u; index<token_count; index++) {
		token = tokens[index]; encoded[0] = (uint8_t)token; encoded[1] = (uint8_t)(token >> 8u); encoded[2] = (uint8_t)(token >> 16u);
		encoded[3] = (uint8_t)(token >> 24u); SparkSha256Update(context,encoded,sizeof(encoded));
	}
#endif
}

static void SparkModelBatchFinalizeIdentity(const SparkSha256Context *context, SparkModelServingCacheIdentity *identity) {
	SparkSha256Context copy;
	copy = *context; SparkSha256Finalize(&copy,identity->sha256);
}

static void SparkModelBatchBeginCacheDemand(SparkModelBatchEngine *engine) {
	engine->demand_block_epoch++;
	if ( engine->demand_block_epoch != 0u ) return;
	memset(engine->demand_block_marks,0, (uint64_t)engine->prefix_cache_entry_capacity * sizeof(engine->demand_block_marks[0])); engine->demand_block_epoch = 1u;
}

static void SparkModelBatchApplyPrefixLookup(SparkModelBatchEngine *engine,
	SparkModelBatchRequestState *request, const uint32_t *tokens, const SparkPrefixCacheLookup *lookup) {
	request->computed_prompt_token_count = lookup->matched_token_count; request->cache_prefix_token_count = lookup->matched_token_count;
	request->cache_published_token_count = lookup->matched_token_count; request->cache_lookup_epoch = engine->cache_publication_epoch;
	SparkSha256Initialize(&request->cache_published_digest_context);
	if ( lookup->matched_token_count == 0u ) return;
	SparkModelBatchDigestTokens(&request->cache_published_digest_context,tokens, lookup->matched_token_count);
	SparkModelBatchFinalizeIdentity(&request->cache_published_digest_context, &request->cache_prefix_identity);
	request->cache_published_identity = request->cache_prefix_identity;
}

static uint32_t *SparkModelBatchSubmissionRequestSlots(SparkModelBatchEngine *engine, const SparkModelBatchSubmissionState *submission) {
	return(&engine->submission_request_slots[(uint64_t)submission->slot_index * engine->max_active_sequence_count]);
}

static uint32_t *SparkModelBatchSubmissionPrefillCounts(SparkModelBatchEngine *engine, const SparkModelBatchSubmissionState *submission) {
	return(&engine->submission_prefill_counts[(uint64_t)submission->slot_index * engine->max_active_sequence_count]);
}

static SparkModelBatchRequestHandle SparkModelBatchMakeHandle(uint32_t slot, uint32_t generation) {
	return(((uint64_t)generation << 32u) | ((uint64_t)slot + 1u));
}

static uint32_t SparkModelBatchHandleSlot(SparkModelBatchRequestHandle handle) {
	uint32_t encoded;
	encoded = (uint32_t)handle;
	return(encoded != 0u ? encoded - 1u : SPARK_MODEL_BATCH_NO_SLOT);
}

static SparkModelBatchRequestState *SparkModelBatchFindRequest(SparkModelBatchEngine *engine, SparkModelBatchRequestHandle handle) {
	SparkModelBatchRequestState *request;
	uint32_t slot;
	slot = SparkModelBatchHandleSlot(handle);
	if ( engine == 0 || slot >= engine->request_capacity ) return(0);
	request = &engine->requests[slot];
	return(request->state != SPARK_MODEL_BATCH_REQUEST_FREE && request->handle == handle ? request : 0);
}

static SparkModelBatchSubmissionState *SparkModelBatchFindSubmission(SparkModelBatchEngine *engine, uint64_t submission_id) {
	uint32_t index;
	for (index=0u; index<engine->submission_capacity; index++)
		if ( engine->submissions[index].active != 0u && engine->submissions[index].submission_id == submission_id ) return(&engine->submissions[index]);
	return(0);
}

static uint32_t SparkModelBatchDispatchCapacity(const SparkModelBatchEngine *engine) {
	return(engine->decode_held != 0u && engine->submission_capacity != 0u ? engine->submission_capacity - 1u : engine->submission_capacity);
}

static SparkModelBatchSubmissionState *SparkModelBatchReserveSubmission(SparkModelBatchEngine *engine, uint32_t work_kind) {
	SparkModelBatchSubmissionState *submission;
	uint32_t index;
	for (index=0u; index<engine->submission_capacity; index++) {
		submission = &engine->submissions[index];
		if ( submission->active == 0u ) {
			memset(submission,0,sizeof(*submission)); submission->active = 1u; submission->slot_index = index; submission->work_kind = work_kind;
			submission->result_status = SPARK_STATUS_PENDING;
			return(submission);
		}
	}
	return(0);
}

static void SparkModelBatchReleaseSubmission(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *submission) {
	memset(submission,0,sizeof(*submission)); engine->inflight_submission_count--;
}

static void SparkModelBatchEmit(SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request, uint32_t kind,
	SparkStatus status, uint32_t flags, uint32_t token_id, const SparkSamplingLogprob *logprobs, uint32_t logprob_count) {
	SparkModelBatchEvent event;
	struct timespec timestamp = {0,0};
	memset(&event,0,sizeof(event));
	if ( clock_gettime(CLOCK_MONOTONIC,&timestamp) == 0 ) event.monotonic_ns = (uint64_t)timestamp.tv_sec * UINT64_C(1000000000) + (uint64_t)timestamp.tv_nsec;
	event.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION; event.descriptor_bytes = SPARK_MODEL_BATCH_EVENT_BYTES; event.kind = kind; event.flags = flags;
	event.status = status; event.token_id = token_id; event.token_index = request->generated_token_count != 0u ? request->generated_token_count - 1u : 0u;
	event.generated_token_count = request->generated_token_count; event.cached_prompt_token_count = request->cache_prefix_token_count;
	event.request_id = request->request_id; event.sequence_id = request->sequence_id; event.request_handle = request->handle;
	event.stale_prefix_recompute_count = request->stale_prefix_recompute_count; event.first_dispatch_ns = request->first_dispatch_ns;
	event.restore_wait_ns = request->restore_wait_ns; event.background_wait_ns = request->background_wait_ns;
	event.matched_prompt_token_count = request->cache_matched_token_count; event.logprob_count = logprob_count;
	if ( logprob_count != 0u ) memcpy(event.logprobs,logprobs,(size_t)logprob_count * sizeof(event.logprobs[0]));
	engine->event_function(engine->event_context,&event);
}

static uint32_t *SparkModelBatchReservedBlocks(const SparkModelBatchEngine *engine, uint32_t resident_slot) {
	return(&engine->reserved_blocks[(uint64_t)resident_slot * engine->reserved_block_stride]);
}

static uint32_t SparkModelBatchCollectSharedBlocks(SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request, uint32_t *blocks) {
	uint32_t count = 0u,wanted,index;
	if ( engine->cache_block_token_count == 0u || request->cache_prefix_token_count < engine->cache_block_token_count ) return(0u);
	wanted = request->cache_prefix_token_count / engine->cache_block_token_count;
	if ( wanted > engine->reserved_block_stride ||
		SparkPrefixCacheBuildLogicalBlockTable(&engine->prefix_cache,request->sequence_id,wanted * engine->cache_block_token_count,
			blocks,engine->reserved_block_stride,&count) != SPARK_STATUS_OK || count != wanted ) return(0u);
			for (index=0u; index<count; index++)
		if ( blocks[index] >= engine->prefix_cache_entry_capacity ) return(0u);
	return(count);
}

static uint32_t SparkModelBatchReservationNeed(SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request, uint32_t *shared_out, uint32_t *fresh_out) {
	uint32_t pages,shared,index,fresh = 0u;
	pages = SparkModelBatchSchedulerRequestPageCount(engine->cache_block_token_count,request->prompt_token_count,request->output_token_budget);
	shared = pages != UINT32_MAX ? SparkModelBatchCollectSharedBlocks(engine,request,engine->scratch_shared_blocks) : 0u;
	if ( shared > pages ) shared = 0u;
	for (index=0u; index<shared; index++) fresh += engine->shared_block_users[engine->scratch_shared_blocks[index]] == 0u ? 1u : 0u;
	*shared_out = shared;
	*fresh_out = fresh;
	return(pages == UINT32_MAX ? UINT32_MAX : pages - shared);
}

static uint32_t SparkModelBatchReservationFits(const SparkModelBatchEngine *engine, uint32_t pages, uint32_t fresh) {
	uint32_t held = engine->reserved_kv_page_count + engine->shared_block_count;
	if ( pages > engine->kv_physical_page_capacity || fresh > engine->kv_physical_page_capacity - pages ) return(0u);
	return(held <= engine->kv_physical_page_capacity - pages - fresh ? 1u : 0u);
}

static void SparkModelBatchDropSharedBlocks(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	uint32_t index,*blocks;
	if ( request->reserved_shared_block_count == 0u ) return;
	blocks = SparkModelBatchReservedBlocks(engine,request->resident_sequence_slot);
	for (index=0u; index<request->reserved_shared_block_count; index++)
		if ( --engine->shared_block_users[blocks[index]] == 0u ) engine->shared_block_count--;
	request->reserved_shared_block_count = 0u;
}

static uint32_t SparkModelBatchUnshareReservation(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	uint32_t shared = request->reserved_shared_block_count;
	if ( shared == 0u ) return(1u);
	SparkModelBatchDropSharedBlocks(engine,request); request->reserved_kv_page_count += shared; engine->reserved_kv_page_count += shared;
	return(engine->reserved_kv_page_count <= engine->kv_physical_page_capacity &&
		engine->shared_block_count <= engine->kv_physical_page_capacity - engine->reserved_kv_page_count ? 1u : 0u);
}

static uint32_t SparkModelBatchPrefillFits(SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request) {
	uint32_t pages,shared,fresh;
	if ( request->state != SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL ) return(0u);
	if ( request->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ) return(1u);
	if ( engine->free_resident_slot_head == SPARK_MODEL_BATCH_NO_SLOT ) return(0u);
	if ( engine->kv_physical_page_capacity == 0u ) return(1u);
	pages = SparkModelBatchReservationNeed(engine,request,&shared,&fresh);
	return(pages != UINT32_MAX ? SparkModelBatchReservationFits(engine,pages,fresh) : 0u);
}

static uint32_t SparkModelBatchInteractive(const SparkModelBatchRequestState *request) {
	return(request->priority >= SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE ? 1u : 0u);
}

static uint32_t SparkModelBatchBackgroundRoom(const SparkModelBatchEngine *engine) {
	uint32_t bound,limit;
	bound = engine->resident_sequence_capacity - engine->free_resident_slot_count;
	limit = engine->resident_sequence_capacity > SPARK_MODEL_BATCH_ENGINE_INTERACTIVE_RESERVE_SEQUENCES ?
		engine->resident_sequence_capacity - SPARK_MODEL_BATCH_ENGINE_INTERACTIVE_RESERVE_SEQUENCES : 1u;
	return(bound < limit ? limit - bound : 0u);
}

static uint32_t SparkModelBatchBackgroundYields(SparkModelBatchEngine *engine, uint32_t work_kind) {
	const SparkModelBatchRequestState *request;
	uint32_t index,prefill = 0u,decode = 0u,ready = 0u;
	if ( work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL && work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE ) return(0u);
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		request = &engine->requests[index];
		if ( SparkModelBatchInteractive(request) == 0u ) continue;
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT || SparkModelBatchPrefillFits(engine,request) != 0u ) prefill = 1u;
		else if ( request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE || request->state == SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT ||
			request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH || request->state == SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT ) decode = 1u;
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE ) ready = 1u;
	}
	if ( prefill == 0u && decode == 0u ) return(0u);
	return(work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL || ready == 0u ? 1u : 0u);
}

static uint32_t SparkModelBatchPrefillCanStart(SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request, uint32_t background_yields) {
	if ( SparkModelBatchInteractive(request) == 0u && (background_yields != 0u ||
		(request->resident_sequence_slot == SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT && SparkModelBatchBackgroundRoom(engine) == 0u)) ) return(0u);
	return(SparkModelBatchPrefillFits(engine,request));
}

static uint32_t SparkModelBatchPrefillWaiting(SparkModelBatchEngine *engine) {
	uint32_t slot,yields;
	yields = SparkModelBatchBackgroundYields(engine,SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	for (slot=SparkModelBatchNextLive(engine,0u); slot<engine->request_capacity; slot=SparkModelBatchNextLive(engine,slot + 1u))
		if ( SparkModelBatchPrefillCanStart(engine,&engine->requests[slot],yields) != 0u ) return(1u);
	return(0u);
}

static uint32_t SparkModelBatchUnstartedPrefillWaiting(SparkModelBatchEngine *engine) {
	uint32_t slot,yields = SparkModelBatchBackgroundYields(engine,SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	for (slot=SparkModelBatchNextLive(engine,0u); slot<engine->request_capacity; slot=SparkModelBatchNextLive(engine,slot + 1u))
		if ( engine->requests[slot].first_dispatch_ns == 0u && engine->requests[slot].computed_prompt_token_count <= engine->requests[slot].cache_prefix_token_count &&
			SparkModelBatchPrefillCanStart(engine,&engine->requests[slot],yields) != 0u ) return(1u);
	return(0u);
}

static uint32_t SparkModelBatchBindResidentSlot(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	uint32_t slot,pages = 0u,shared = 0u,fresh = 0u,index,*blocks;
	if ( request->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ) return(1u);
	if ( engine->free_resident_slot_head == SPARK_MODEL_BATCH_NO_SLOT || (SparkModelBatchInteractive(request) == 0u && SparkModelBatchBackgroundRoom(engine) == 0u) )
		return(0u);
	if ( engine->kv_physical_page_capacity != 0u ) {
		pages = SparkModelBatchReservationNeed(engine,request,&shared,&fresh);
		if ( pages == UINT32_MAX || SparkModelBatchReservationFits(engine,pages,fresh) == 0u ) return(0u);
		engine->reserved_kv_page_count += pages;
	}
	request->reserved_kv_page_count = pages; slot = engine->free_resident_slot_head; engine->free_resident_slot_head = engine->resident_slot_next[slot];
	engine->resident_slot_next[slot] = SPARK_MODEL_BATCH_NO_SLOT; engine->free_resident_slot_count--; request->resident_sequence_slot = slot;
	blocks = shared != 0u ? SparkModelBatchReservedBlocks(engine,slot) : 0;
	for (index=0u; index<shared; index++) {
		blocks[index] = engine->scratch_shared_blocks[index];
		if ( engine->shared_block_users[blocks[index]]++ == 0u ) engine->shared_block_count++;
	}
	request->reserved_shared_block_count = shared;
	return(1u);
}

static void SparkModelBatchReleaseResidentSlot(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	uint32_t slot;
	slot = request->resident_sequence_slot;
	if ( slot == SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ) return;
	SparkModelBatchDropSharedBlocks(engine,request); engine->reserved_kv_page_count -= request->reserved_kv_page_count; request->reserved_kv_page_count = 0u;
	engine->resident_slot_next[slot] = engine->free_resident_slot_head; engine->free_resident_slot_head = slot; engine->free_resident_slot_count++;
	request->resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
}

static void SparkModelBatchSetFailed(SparkModelBatchEngine *engine, SparkStatus status);
static void SparkModelBatchClearRequestTokens(SparkModelBatchEngine *engine, uint32_t slot, uint32_t token_count, uint32_t lookup_length, uint32_t lookup_bound) {
	const uint32_t tokens_used = token_count < engine->max_context_tokens ? token_count : engine->max_context_tokens;
	const uint32_t chain_used = lookup_length > tokens_used ?
		(lookup_length < engine->max_context_tokens ? lookup_length : engine->max_context_tokens) : tokens_used;
	if ( tokens_used != 0u )
		memset(SparkModelBatchRequestTokens(engine,slot),0,(size_t)tokens_used * sizeof(engine->request_token_storage[0]));
	if ( engine->lookup_chain != 0 && chain_used != 0u )
		memset(&engine->lookup_chain[(uint64_t)slot * engine->max_context_tokens],0,(size_t)chain_used * sizeof(engine->lookup_chain[0]));
	if ( engine->lookup_heads != 0 && lookup_bound != 0u )
		memset(&engine->lookup_heads[(uint64_t)slot * SPARK_MODEL_BATCH_LOOKUP_BUCKETS],0,(size_t)SPARK_MODEL_BATCH_LOOKUP_BUCKETS * sizeof(engine->lookup_heads[0]));
}

static void SparkModelBatchFreeRequest(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	SparkStatus status;
	uint32_t slot,generation,used_tokens;
	slot = (uint32_t)(request - engine->requests); generation = request->generation;
	used_tokens = request->prompt_token_count + request->generated_token_count;
	SparkModelBatchClearRequestTokens(engine,slot,used_tokens,request->lookup.length,request->lookup.heads != 0 ? 1u : 0u);
	status = SparkPrefixCacheReleaseSequence(&engine->prefix_cache,request->sequence_id);
	if ( status != SPARK_STATUS_OK && status != SPARK_STATUS_NOT_FOUND ) {
		fprintf(stderr,"batch engine prefix index release failed sequence=%llu status=%d: the index no longer matches the driver caches\n",
			(unsigned long long)request->sequence_id,(int)status);
			SparkModelBatchSetFailed(engine,status);
	}
	SparkModelBatchReleaseResidentSlot(engine,request); memset(request,0,sizeof(*request)); request->generation = generation;
	request->resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT; request->next_free_slot = engine->free_request_head;
	engine->free_request_head = slot; SparkModelBatchMarkLive(engine,slot,0u); engine->live_request_count--;
}

static void SparkModelBatchEmitTerminal(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	SparkModelBatchRequestState snapshot;
	uint32_t kind;
	SparkStatus status;
	snapshot = *request; kind = request->terminal_event_kind; status = (SparkStatus)request->terminal_status; SparkModelBatchFreeRequest(engine,request);
	if ( kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED ) engine->completed_request_count++;
	else if ( kind == SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED )
		engine->cancelled_request_count++;
	if ( snapshot.expired == 0u ) SparkModelBatchEmit(engine,&snapshot,kind,status,0u,0u,0,0u);
}

static void SparkModelBatchQueueTerminal(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request, uint32_t kind, SparkStatus status) {
	request->terminal_event_kind = kind; request->terminal_status = status;
	if ( engine->failed_status == SPARK_STATUS_OK && request->resident_bound != 0u ) { request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE; return; }
	SparkModelBatchEmitTerminal(engine,request);
}

static uint32_t SparkModelBatchTokenIsStop(const SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request, uint32_t token_id) {
	uint32_t index;
	for (index=0u; index<engine->stop_token_count; index++)
		if ( engine->stop_token_ids[index] == token_id ) return(1u);
	for (index=0u; index<request->stop_token_count; index++)
		if ( request->stop_token_ids[index] == token_id ) return(1u);
	return(0u);
}

static uint64_t SparkModelBatchElapsedNs(uint64_t start_ns,uint64_t end_ns) {
	return(start_ns != 0u && end_ns >= start_ns ? end_ns - start_ns : 0u);
}

static void SparkModelBatchRecordFirstToken(SparkModelBatchEngine *engine,const SparkModelBatchRequestState *request) {
	uint64_t now_ns,ttft_ns;
	now_ns = SparkMonotonicNs(); ttft_ns = SparkModelBatchElapsedNs(request->accepted_ns,now_ns); engine->first_token_count++;
	engine->queue_ns_total += SparkModelBatchElapsedNs(request->accepted_ns,request->first_dispatch_ns);
	engine->prefill_ns_total += SparkModelBatchElapsedNs(request->first_dispatch_ns,now_ns); engine->ttft_ns_total += ttft_ns;
	if ( ttft_ns > engine->ttft_ns_maximum ) engine->ttft_ns_maximum = ttft_ns;
}

static SparkStatus SparkModelBatchAcceptToken(SparkModelBatchEngine *engine,
	SparkModelBatchRequestState *request, const SparkModelServingCompletion *completion, uint32_t token_index) {
	const SparkSamplingLogprob *logprobs = 0;
	uint32_t stop,token_id, *tokens;
	if ( request->generated_token_count >= request->output_token_budget || request->prompt_token_count + request->generated_token_count >= engine->context_tokens )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	token_id = completion->token_ids[token_index];
	if ( request->sampling.logprobs != 0u ) {
		if ( completion->logprob_stride < request->sampling.logprobs || (uint64_t)(token_index + 1u) * completion->logprob_stride > completion->logprob_entry_count ||
			completion->logprobs[(size_t)token_index * completion->logprob_stride].token != token_id ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		logprobs = &completion->logprobs[(size_t)token_index * completion->logprob_stride];
	}
	tokens = SparkModelBatchRequestTokens(engine,(uint32_t)(request - engine->requests));
	tokens[request->prompt_token_count + request->generated_token_count] = token_id; request->generated_token_count++;
	if ( engine->verify_capable != 0u ) {
		SparkStatus status = SparkSpeculationLookupIndexAppend(&request->lookup,tokens,request->prompt_token_count + request->generated_token_count);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	}
	engine->emitted_token_count++;
	if ( request->generated_token_count == 1u ) SparkModelBatchRecordFirstToken(engine,request);
	stop = SparkModelBatchTokenIsStop(engine,request,token_id); request->state = SPARK_MODEL_BATCH_REQUEST_COMPLETING;
	if ( request->expired == 0u )
		SparkModelBatchEmit(engine,request,SPARK_MODEL_BATCH_EVENT_TOKEN,SPARK_STATUS_OK,stop != 0u ? SPARK_MODEL_BATCH_EVENT_FLAG_STOP_TOKEN : 0u,token_id,logprobs,request->sampling.logprobs);
	if ( request->cancel_pending != 0u ) SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED,SPARK_STATUS_OK);
	else if ( stop != 0u || request->generated_token_count >= request->output_token_budget )
		SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED,SPARK_STATUS_OK);
	else
		request->state = SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	return SPARK_STATUS_OK;
}

static void SparkModelBatchSetFailed(SparkModelBatchEngine *engine, SparkStatus status) {
	if ( engine->failed_status == SPARK_STATUS_OK ) {
		engine->failed_status = status; engine->failed_session_fingerprint = engine->pipeline != 0 ? SparkModelPipelineClientSessionFingerprint(engine->pipeline) : 0u;
	}
	engine->admission_open = 0u;
}

static void SparkModelBatchFailRequest(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request, SparkStatus status) {
	SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_ERROR,status);
}

static void SparkModelBatchRestoreRejectedRequest(SparkModelBatchRequestState *request, uint32_t work_kind) {
	request->draft_count = 0u; request->model_draft_rows = 0u; request->draft_tree = 0u; request->draft_trunk_rows = 0u;
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL;
	else if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE )
		request->state = SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	else if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH )
		request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH;
	else
		request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE;
}

static void SparkModelBatchFailSubmissionRequests(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *submission, SparkStatus status) {
	uint32_t *request_slots, lane;
	request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission);
	for (lane=0u; lane<submission->lane_count; lane++) SparkModelBatchFailRequest(engine,&engine->requests[request_slots[lane]],status);
}

static uint32_t SparkModelBatchRequestCarriesPrefix(const SparkModelBatchRequestState *request) {
	return(request->cache_prefix_token_count != 0u && request->computed_prompt_token_count == request->cache_prefix_token_count && request->computed_prompt_token_count < request->prompt_token_count ? 1u : 0u);
}

static uint32_t SparkModelBatchWaveCarriesStalePrefix(SparkModelBatchEngine *engine,const SparkModelBatchSubmissionState *submission,SparkStatus status) {
	uint32_t lane,*request_slots;
	if ( status != SPARK_STATUS_NOT_FOUND || submission->admitted != 0u || submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) return(0u);
	request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission);
	for (lane=0u; lane<submission->lane_count; lane++)
		if ( SparkModelBatchRequestCarriesPrefix(&engine->requests[request_slots[lane]]) != 0u ) return(1u);
	return(0u);
}

static SparkStatus SparkModelBatchRecomputeStalePrefix(SparkModelBatchEngine *engine,SparkModelBatchRequestState *request) {
	SparkStatus status;
	const uint32_t *tokens = SparkModelBatchRequestTokens(engine,(uint32_t)(request - engine->requests));
	status = SparkPrefixCacheReleaseSequence(&engine->prefix_cache,request->sequence_id);
	if ( status == SPARK_STATUS_OK && engine->adapter_descriptor->cache_checkpoint_token_count != 0u ) {
		status = SparkPrefixCacheClearResume(&engine->prefix_cache,tokens,request->cache_prefix_token_count);
		fprintf(stderr,"batch_resume_cleared request=%llu tokens=%u status=%s: the ranks no longer hold this resume point, so the request resumes at an earlier one\n",
			(unsigned long long)request->request_id,request->cache_prefix_token_count,SparkStatusToString(status));
	} else if ( status == SPARK_STATUS_OK )
		status = SparkPrefixCacheTombstonePrompt(&engine->prefix_cache,tokens,request->cache_prefix_token_count);
	if ( status == SPARK_STATUS_OK ) engine->prefix_index_dirty = 1u;
	if ( status != SPARK_STATUS_OK && status != SPARK_STATUS_NOT_FOUND ) SPARK_RETURN(status);
	request->computed_prompt_token_count = 0u; request->defer_decided = 0u; request->defer_end = 0u; request->cache_prefix_token_count = 0u;
	request->cache_published_token_count = 0u; request->cache_lookup_epoch = 0u; request->prefix_outcome_recorded = 0u;
	memset(&request->cache_prefix_identity,0,sizeof(request->cache_prefix_identity));
	memset(&request->cache_published_identity,0,sizeof(request->cache_published_identity)); SparkSha256Initialize(&request->cache_published_digest_context);
	request->prefix_isolated = 0u; request->restore_hint_sent = 0u; request->stale_prefix_recompute_count++; engine->stale_prefix_recompute_count++;
	return SPARK_STATUS_OK;
}

static void SparkModelBatchRestoreOrCancel(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request, const SparkModelBatchSubmissionState *submission) {
	if ( request->cancel_pending != 0u && (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
		submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE) ) {
		SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED,SPARK_STATUS_OK);
		return;
	}
	SparkModelBatchRestoreRejectedRequest(request,submission->work_kind);
}

static void SparkModelBatchRequeueStaleWave(SparkModelBatchEngine *engine,SparkModelBatchSubmissionState *submission) {
	SparkModelBatchRequestState *request;
	uint32_t lane,*request_slots,fits, prefix_lanes = 0u;
	SparkStatus status;
	request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission);
	for (lane=0u; lane<submission->lane_count; lane++) prefix_lanes += SparkModelBatchRequestCarriesPrefix(&engine->requests[request_slots[lane]]);
	if ( prefix_lanes > 1u ) engine->stale_prefix_isolation_count++;
	for (lane=0u; lane<submission->lane_count; lane++) {
		request = &engine->requests[request_slots[lane]]; status = SPARK_STATUS_OK; fits = 1u;
		if ( SparkModelBatchRequestCarriesPrefix(request) != 0u && prefix_lanes > 1u ) request->prefix_isolated = 1u;
		else if ( SparkModelBatchRequestCarriesPrefix(request) != 0u ) {
			status = SparkModelBatchRecomputeStalePrefix(engine,request); fits = status == SPARK_STATUS_OK ? SparkModelBatchUnshareReservation(engine,request) : 1u;
		}
		request->busy_retry_not_before_ns = 0u;
		if ( fits == 0u ) {
			fprintf(stderr,"batch_shared_prefix_lost request=%llu reserved_pages=%u capacity=%u: the shared cached prefix is gone and this request's own copy does not fit beside the bound requests\n",
				(unsigned long long)request->request_id,engine->reserved_kv_page_count,engine->kv_physical_page_capacity);
			SparkModelBatchFailRequest(engine,request,SPARK_STATUS_CAPACITY_EXCEEDED);
		} else if ( status == SPARK_STATUS_OK )
			SparkModelBatchRestoreOrCancel(engine,request,submission);
		else { SparkModelBatchSetFailed(engine,status); SparkModelBatchFailRequest(engine,request,status); }
	}
	engine->next_progress_ns = 1u;
}

static void SparkModelBatchAdmittedResidency(SparkModelBatchRequestState *request, const SparkModelBatchSubmissionState *submission) {
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && submission->admitted != 0u ) request->resident_bound = 1u;
}

static void SparkModelBatchRejectedResidency(SparkModelBatchRequestState *request, const SparkModelBatchSubmissionState *submission) {
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE ) request->resident_bound = 0u;
	else if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL )
		request->resident_bound = 1u;
}

static uint32_t SparkModelBatchShrinkPrefillSpan(const SparkModelBatchEngine *engine, SparkModelBatchRequestState *request, uint32_t refused_span) {
	uint32_t block_remaining = engine->cache_block_token_count -
		(request->computed_prompt_token_count % engine->cache_block_token_count);
	if ( refused_span <= block_remaining ) return(0u);
	request->prefill_span_limit = refused_span / 2u > block_remaining ? refused_span / 2u : block_remaining;
	return(1u);
}

static void SparkModelBatchHandleRejected(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *submission, SparkStatus status) {
	uint32_t *request_slots,*prefill_counts, lane;
	request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission); prefill_counts = SparkModelBatchSubmissionPrefillCounts(engine,submission);
	if ( (uint32_t)status >= SPARK_MODEL_BATCH_ENGINE_STATUS_COUNTER_COUNT ) {
		fprintf(stderr,"batch_rejected unknown status=%u submission=%llu\n",(uint32_t)status,(unsigned long long)submission->submission_id);
		SparkModelBatchSetFailed(engine,SPARK_STATUS_SCHEMA_ERROR); SparkModelBatchFailSubmissionRequests(engine,submission,SPARK_STATUS_SCHEMA_ERROR);
		return;
	}
	engine->rejected_submission_count_by_status[(uint32_t)status]++; engine->rejected_lane_count += submission->lane_count;
	fprintf(stderr,"batch_rejected status=%u kind=%u submission=%llu request=%llu\n",
		(uint32_t)status,submission->work_kind, (unsigned long long)submission->submission_id,
		submission->lane_count != 0u ? (unsigned long long)engine->requests[request_slots[0]].request_id : 0ull);
	if ( SparkModelBatchWaveCarriesStalePrefix(engine,submission,status) != 0u ) {
		SparkModelBatchRequeueStaleWave(engine,submission);
		return;
	} {
		SparkModelPipelineClientView session_view;
		uint32_t fleet_connected = SparkModelPipelineClientGetView(engine->pipeline,&session_view) == SPARK_STATUS_OK &&
		    session_view.connected_rank_count == session_view.rank_count ? 1u : 0u;
		for (lane=0u; lane<submission->lane_count; lane++) {
		SparkModelBatchRequestState *request;
		request = &engine->requests[request_slots[lane]];
		if ( status == SPARK_STATUS_CAPACITY_EXCEEDED && submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL &&
			SparkModelBatchShrinkPrefillSpan(engine,request,prefill_counts[lane]) != 0u ) {
			fprintf(stderr,"batch_prefill_span_shrunk request=%llu span=%u limit=%u\n",(unsigned long long)request->request_id,prefill_counts[lane],request->prefill_span_limit);
			request->busy_retry_not_before_ns = 0u; SparkModelBatchAdmittedResidency(request,submission); SparkModelBatchRestoreOrCancel(engine,request,submission);
		} else if ( (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING || status == SPARK_STATUS_EVICT_DENIED || (status == SPARK_STATUS_IO_ERROR && fleet_connected == 0u)) &&
			(request->busy_since_ns == 0u || SparkMonotonicNs() - request->busy_since_ns < engine->inflight_budget_ns) ) { uint64_t now = SparkMonotonicNs();
			if ( request->busy_since_ns == 0u ) request->busy_since_ns = now;
			request->busy_restore_count++;
			if ( status == SPARK_STATUS_PENDING && request->restore_since_ns == 0u ) request->restore_since_ns = submission->dispatched_ns;
			if ( status == SPARK_STATUS_PENDING ) request->busy_retry_backoff_ms = SPARK_MODEL_BATCH_RESTORE_POLL_MS;
			else if ( request->busy_retry_backoff_ms == 0u )
				request->busy_retry_backoff_ms = 10u;
			else if ( request->busy_retry_backoff_ms < 200u )
				request->busy_retry_backoff_ms *= 2u;
			if ( now != 0u ) request->busy_retry_not_before_ns = now + (uint64_t)request->busy_retry_backoff_ms * UINT64_C(1000000);
			SparkModelBatchAdmittedResidency(request,submission); SparkModelBatchRestoreOrCancel(engine,request,submission);
		} else {
			if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING || status == SPARK_STATUS_EVICT_DENIED )
				fprintf(stderr,"batch_retry_deadline request=%llu restores=%u waited_ns=%llu budget_ns=%llu; failing\n",
					(unsigned long long)request->request_id, (unsigned)request->busy_restore_count, (unsigned long long)(SparkMonotonicNs() - request->busy_since_ns),
					(unsigned long long)engine->inflight_budget_ns);
					SparkModelBatchRejectedResidency(request,submission); SparkModelBatchFailRequest(engine,request,status);
		}
	}
	}
}

static SparkStatus SparkModelBatchMarkResume(SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request, const uint32_t *tokens, uint32_t token_count) {
	uint32_t superseded = 0u;
	SparkStatus status;
	status = SparkPrefixCacheMarkResume(&engine->prefix_cache,tokens,token_count);
	if ( status == SPARK_STATUS_OK && engine->adapter_descriptor->cache_checkpoint_token_count != 0u )
		status = SparkPrefixCacheSupersedeResume(&engine->prefix_cache,tokens,token_count,SPARK_KV_PAGE_CACHE_RECENT_STATES,
			engine->adapter_descriptor->cache_checkpoint_token_count,&superseded);
	if ( superseded != 0u ) {
		engine->cache_resume_superseded_count += superseded; engine->cache_publication_epoch++;
		if ( engine->cache_publication_epoch == 0u ) engine->cache_publication_epoch = 1u;
		fprintf(stderr,"batch_resume_superseded request=%llu tokens=%u superseded=%u total=%llu: the ranks keep only the newest %u states on a path and every checkpoint-aligned one, so older resume points on this path are no longer offered\n",
			(unsigned long long)request->request_id,token_count,superseded,(unsigned long long)engine->cache_resume_superseded_count,SPARK_KV_PAGE_CACHE_RECENT_STATES);
	}
	return(status);
}

static SparkStatus SparkModelBatchPublishCompletedPrefix(SparkModelBatchEngine *engine,
	SparkModelBatchRequestState *request, uint32_t request_slot, uint32_t completed_token_count) {
	SparkPrefixCacheLookup committed;
	SparkStatus status;
	SparkSha256Context published_context;
	uint32_t *tokens;
	if ( completed_token_count <= request->cache_published_token_count ) return(SPARK_STATUS_OK);
	tokens = SparkModelBatchRequestTokens(engine,request_slot); published_context = request->cache_published_digest_context;
	SparkModelBatchDigestTokens(&published_context, &tokens[request->cache_published_token_count], completed_token_count - request->cache_published_token_count);
	status = SparkPrefixCacheCommitPromptAfter(&engine->prefix_cache, request->sequence_id, tokens,
		request->cache_published_token_count, completed_token_count, &committed);
	if ( status == SPARK_STATUS_OK && request->cache_pending_resume != 0u && engine->adapter_descriptor->cache_checkpoint_token_count != 0u &&
		SparkModelBatchMarkResume(engine,request,tokens,completed_token_count) != SPARK_STATUS_OK ) { engine->cache_resume_unmarked_count++;
		fprintf(stderr,"batch_resume_unmarked request=%llu tokens=%u unmarked=%llu: a block of the chain is stale, so this checkpoint is not a resume point\n",
			(unsigned long long)request->request_id,completed_token_count,(unsigned long long)engine->cache_resume_unmarked_count);
	}
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( request->cache_pending_resume != 0u ) request->cache_staged_token_count = 0u;
	else if ( request->cache_pending_staged != 0u )
		request->cache_staged_token_count = committed.matched_token_count == completed_token_count ? completed_token_count : 0u;
	engine->prefix_index_dirty = 1u; request->cache_published_token_count = committed.matched_token_count; request->cache_published_digest_context = published_context;
	SparkModelBatchFinalizeIdentity(&request->cache_published_digest_context, &request->cache_published_identity); engine->cache_publication_epoch++;
	if ( engine->cache_publication_epoch == 0u ) engine->cache_publication_epoch = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelBatchHandlePrefillCompletion(SparkModelBatchEngine *engine,
	SparkModelBatchSubmissionState *submission, const SparkModelServingCompletion *completion) {
	uint32_t *request_slots,*prefill_counts, lane;
	request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission); prefill_counts = SparkModelBatchSubmissionPrefillCounts(engine,submission);
	for (lane=0u; lane<submission->lane_count; lane++) {
		SparkModelBatchRequestState *request;
		SparkStatus status;
		request = &engine->requests[request_slots[lane]]; request->computed_prompt_token_count += prefill_counts[lane]; request->resident_bound = 1u;
		status = SparkModelBatchPublishCompletedPrefix(engine,request,request_slots[lane],request->cache_pending_token_count);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		if ( request->computed_prompt_token_count < request->prompt_token_count ) {
			if ( request->cancel_pending != 0u ) SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED,SPARK_STATUS_OK);
			else
				request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL;
		} else {
			status = SparkModelBatchAcceptToken(engine,request,completion,lane);
			if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t SparkModelBatchChainCheckpoint(const SparkModelBatchEngine *engine,const SparkModelBatchRequestState *request,uint32_t generated_before,uint32_t tokens_per_sequence) {
	uint32_t before = request->prompt_token_count + generated_before - 1u,after = request->prompt_token_count + request->generated_token_count - 1u;
	if ( tokens_per_sequence < 2u ) return(0u);
	return(request->state != SPARK_MODEL_BATCH_REQUEST_READY_DECODE || after / engine->cache_block_token_count > before / engine->cache_block_token_count ? 1u : 0u);
}

static void SparkModelBatchModelBackoff(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	if ( request->model_backoff_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS ) request->model_backoff_tokens = SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS;
	request->model_backoff_until = request->generated_token_count + request->model_backoff_tokens;
	if ( request->model_backoff_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_MAX_TOKENS ) request->model_backoff_tokens *= 2u;
	engine->model_draft_backoffs++;
}

static void SparkModelBatchModelBatchBackoff(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	if ( request->batch_model_backoff_tokens < 16u ) request->batch_model_backoff_tokens = 16u;
	request->batch_model_backoff_until = request->generated_token_count + request->batch_model_backoff_tokens;
	if ( request->batch_model_backoff_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_MAX_TOKENS ) request->batch_model_backoff_tokens *= 2u;
	engine->model_draft_backoffs++;
}

static void SparkModelBatchModelDraftFailed(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	if ( request->model_failure_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_FAILURE_TOKENS ) request->model_failure_tokens = SPARK_MODEL_BATCH_MODEL_DRAFT_FAILURE_TOKENS;
	request->model_backoff_until = request->generated_token_count + request->model_failure_tokens;
	if ( request->model_failure_tokens < SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_MAX_TOKENS ) request->model_failure_tokens *= 2u;
	engine->model_draft_failures++; engine->model_draft_backoffs++;
}

static float SparkModelBatchBaselineStepCost(const SparkModelBatchEngine *engine, uint32_t lane_count, uint32_t context) {
	float token_ns = lane_count > 1u ? SparkSpeculationFrameBatchStepCost(&engine->frame_model,lane_count,context) : 0.0f;
	uint32_t distance;
	if ( token_ns > 0.0f ) return(token_ns);
	token_ns = SparkSpeculationFrameTokenCost(&engine->frame_model,context);
	if ( token_ns > 0.0f || lane_count <= 1u ) return(token_ns);
	for (distance=1u; distance<SPARK_MODEL_BATCH_VERIFY_LANES; distance++) {
		if ( lane_count + distance <= SPARK_MODEL_BATCH_VERIFY_LANES ) {
			token_ns = SparkSpeculationFrameBatchStepCost(&engine->frame_model,lane_count + distance,context);
			if ( token_ns > 0.0f ) return(token_ns);
		}
		if ( distance < lane_count && lane_count - distance >= 2u ) {
			token_ns = SparkSpeculationFrameBatchStepCost(&engine->frame_model,lane_count - distance,context);
			if ( token_ns > 0.0f ) return(token_ns);
		}
	}
	return(0.0f);
}

static void SparkModelBatchObserveModelRate(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request, float kept,
	uint64_t service_ns, uint32_t lane_count) {
	const uint32_t context = request->prompt_token_count + request->generated_token_count;
	const float token_ns = SparkModelBatchBaselineStepCost(engine,lane_count,context);
	if ( service_ns == 0u || !(token_ns > 0.0f) ) return;
	request->model_rate_tokens = request->model_rate_tokens * SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_DECAY + kept;
	request->model_rate_ns = request->model_rate_ns * SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_DECAY + ((float)service_ns + request->model_wait_ns) / token_ns;
	request->model_rate_frames = request->model_rate_frames * SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_DECAY + 1.0f;
	if ( request->model_rate_frames < SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_FRAMES ) return;
	if ( request->model_rate_tokens >= engine->draft_rate_floor * request->model_rate_ns ) {
		request->model_backoff_tokens = SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS;
		return;
	}
	SparkModelBatchModelBackoff(engine,request); request->model_rate_tokens *= 0.5f; request->model_rate_ns *= 0.5f; request->model_rate_frames *= 0.5f;
}

static void SparkModelBatchBuildAcceptChildren(const uint32_t *parent_rows, uint32_t draft_count, uint16_t *first_child, uint16_t *next_sibling) {
	uint32_t row;
	for (row=0u; row<=draft_count; row++) {
		first_child[row] = UINT16_MAX;
		next_sibling[row] = UINT16_MAX;
	}
	for (row=draft_count; row>=1u; row--) {
		const uint32_t parent = parent_rows[row];
		if ( parent <= draft_count ) {
			next_sibling[row] = first_child[parent];
			first_child[parent] = (uint16_t)row;
		}
	}
}

static SparkStatus SparkModelBatchAcceptTreeLane(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request, const SparkModelServingCompletion *completion,
	uint32_t lane, uint32_t draft_count, uint32_t lane_count) {
	uint32_t observed_class[2u * SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t observed_depth[2u * SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint16_t first_child[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint16_t next_sibling[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint8_t observed_rejected[2u * SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE], touched[SPARK_SPECULATION_FRAME_CLASSES];
	const uint32_t bucket = SparkSpeculationFrameRowBucket(draft_count + 1u);
	uint32_t base,row,kept,step,index,current = 0u,observations = 0u,trunk_accepted = 0u,model_rows,model_accepted;
	SparkStatus status;
	if ( completion->tokens_per_sequence < draft_count + 1u || draft_count != request->draft_count || draft_count >= SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	base = lane * completion->tokens_per_sequence; kept = SparkModelServingCompletionKeptRows(completion,lane);
	if ( kept == 0u || kept > draft_count + 1u ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	SparkModelBatchBuildAcceptChildren(request->draft_parent_rows,draft_count,first_child,next_sibling);
	for (step=0u; step + 1u < kept; step++) {
		uint32_t child = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
		for (uint16_t iter = first_child[current]; iter != UINT16_MAX; iter = next_sibling[iter]) {
			row = (uint32_t)iter;
			if ( request->draft_tokens[row - 1u] == completion->token_ids[base + step] ) {
				if ( child != SPARK_SPECULATION_TREE_FRAME_NO_ROW ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
				child = row;
			}
		}
		if ( child == SPARK_SPECULATION_TREE_FRAME_NO_ROW ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		observed_class[observations] = request->draft_node_classes[child]; observed_depth[observations] = step + 1u; observed_rejected[observations++] = 0u;
		if ( child > request->draft_trunk_rows )
			for (uint16_t iter = first_child[current]; iter != UINT16_MAX; iter = next_sibling[iter]) {
				row = (uint32_t)iter;
				if ( row <= request->draft_trunk_rows ) {
					observed_class[observations] = request->draft_node_classes[row]; observed_depth[observations] = step + 1u; observed_rejected[observations++] = 1u;
					break;
				}
			}
		if ( child <= request->draft_trunk_rows ) trunk_accepted++;
		current = child;
	}
	for (uint16_t iter = first_child[current]; iter != UINT16_MAX; iter = next_sibling[iter]) {
		row = (uint32_t)iter;
		if ( request->draft_tokens[row - 1u] == completion->token_ids[base + kept - 1u] ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		if ( row <= request->draft_trunk_rows || current > request->draft_trunk_rows ) {
			observed_class[observations] = request->draft_node_classes[row]; observed_depth[observations] = kept; observed_rejected[observations++] = 1u;
		}
	}
	status = SparkModelBatchAcceptToken(engine,request,completion,base);
	for (row=1u; status == SPARK_STATUS_OK && row<kept && request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE; row++)
		status = SparkModelBatchAcceptToken(engine,request,completion,base + row);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	engine->verify_lane_count++; engine->tree_frames++;
	if ( draft_count > request->draft_trunk_rows ) engine->tree_branch_frames++;
	engine->frame_count[bucket]++; engine->frame_rows[bucket] += draft_count + 1u; engine->frame_kept[bucket] += kept; engine->draft_token_count += draft_count;
	engine->accepted_draft_token_count += kept - 1u;
	if ( kept - 1u > trunk_accepted ) engine->tree_branch_accepted++;
	memset(touched,0,sizeof(touched));
	for (index=0u; index<observations; index++)
		if ( observed_class[index] < SPARK_SPECULATION_FRAME_CLASSES && touched[observed_class[index]] == 0u ) {
			touched[observed_class[index]] = 1u; SparkSpeculationHazardDecay(&engine->frame_model.classes[observed_class[index]],SPARK_SPECULATION_FRAME_ENGINE_DECAY);
			SparkSpeculationHazardDecay(&request->draft_hazards[observed_class[index]],SPARK_SPECULATION_FRAME_REQUEST_DECAY);
		}
	for (index=0u; index<observations; index++)
		if ( observed_class[index] < SPARK_SPECULATION_FRAME_CLASSES ) {
			SparkSpeculationHazardObserveNode(&engine->frame_model.classes[observed_class[index]],observed_depth[index],observed_rejected[index]);
			SparkSpeculationHazardObserveNode(&request->draft_hazards[observed_class[index]],observed_depth[index],observed_rejected[index]);
		}
	model_rows = request->model_draft_rows < request->draft_trunk_rows ? request->model_draft_rows : request->draft_trunk_rows;
	if ( model_rows != 0u ) {
		model_accepted = trunk_accepted < model_rows ? trunk_accepted : model_rows;
		if ( request->draft_trunk_rows > model_rows && trunk_accepted >= model_rows ) {
			engine->model_extension_frames++; engine->model_extension_tokens += request->draft_trunk_rows - model_rows;
			engine->model_extension_accepted += trunk_accepted - model_rows;
		}
		engine->model_draft_frames++; engine->model_draft_tokens += model_rows; engine->model_draft_accepted += model_accepted;
		for (row=0u; row<SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH; row++) {
			engine->model_depth_predicted[row] = engine->model_depth_predicted[row] * SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY + (row < model_rows ? request->draft_path[row] : 0.0f);
			engine->model_depth_observed[row] = engine->model_depth_observed[row] * SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY + (row < model_rows && trunk_accepted > row ? 1.0f : 0.0f);
		}
		request->draft_run_drafts = 0u;
		if ( model_accepted > request->draft_proven ) request->draft_proven = model_accepted;
		SparkModelBatchObserveModelRate(engine,request,(float)kept,completion->service_time_ns,lane_count);
	} else {
		if ( kept - 1u > request->draft_proven ) request->draft_proven = kept - 1u;
		request->draft_run_drafts = trunk_accepted == request->draft_trunk_rows && kept - 1u == trunk_accepted ? request->draft_trunk_rows : 0u;
		request->draft_run_source = request->draft_source_end + kept;
		if ( kept == 1u ) request->draft_rejected_source = request->draft_source_end;
	}
	request->draft_count = 0u; request->draft_tree = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelBatchAcceptVerifiedLane(SparkModelBatchEngine *engine,
	SparkModelBatchRequestState *request, const SparkModelServingCompletion *completion,
	uint32_t lane, uint32_t draft_count, uint32_t lane_count, float batch_mean_kept) {
	uint32_t base,row,accepted,kept;
	SparkStatus status;
	if ( request->draft_tree != 0u ) return(SparkModelBatchAcceptTreeLane(engine,request,completion,lane,draft_count,lane_count));
	if ( completion->tokens_per_sequence < draft_count + 1u || draft_count != request->draft_count ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	base = lane * completion->tokens_per_sequence; kept = SparkModelServingCompletionKeptRows(completion,lane); accepted = 0u;
	while ( accepted < draft_count && accepted + 1u < kept && request->draft_tokens[accepted] == completion->token_ids[base + accepted] ) accepted++;
	if ( kept == 0u || kept > draft_count + 1u || accepted + 1u != kept ||
		(kept <= draft_count && request->draft_tokens[kept - 1u] == completion->token_ids[base + kept - 1u]) ) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	status = SparkModelBatchAcceptToken(engine,request,completion,base);
	for (row=1u; status == SPARK_STATUS_OK && row<kept && request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE; row++)
		status = SparkModelBatchAcceptToken(engine,request,completion,base + row);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( draft_count != 0u ) {
		engine->verify_lane_count++; engine->frame_count[SparkSpeculationFrameRowBucket(draft_count + 1u)]++;
		engine->frame_rows[SparkSpeculationFrameRowBucket(draft_count + 1u)] += draft_count + 1u;
		engine->frame_kept[SparkSpeculationFrameRowBucket(draft_count + 1u)] += accepted + 1u; engine->draft_token_count += draft_count;
		engine->accepted_draft_token_count += accepted;
		if ( SparkSpeculationFrameClassIsModel(request->draft_class) != 0u ) {
			const uint32_t model_rows = request->model_draft_rows < draft_count ? request->model_draft_rows : draft_count;
			const uint32_t model_accepted = accepted < model_rows ? accepted : model_rows;
			SparkSpeculationHazardObserve(&engine->frame_model.classes[request->draft_class],model_rows,model_accepted,SPARK_SPECULATION_FRAME_ENGINE_DECAY);
			SparkSpeculationHazardObserve(&request->draft_hazards[request->draft_class],model_rows,model_accepted,SPARK_SPECULATION_FRAME_REQUEST_DECAY);
			if ( model_accepted > request->draft_proven ) request->draft_proven = model_accepted;
			if ( draft_count > model_rows && accepted >= model_rows ) {
				const uint32_t extension_class = SparkSpeculationFrameClass(request->draft_match,request->sampling.inverse_temperature != 0.0f ? 1u : 0u);
				SparkSpeculationHazardObserve(&engine->frame_model.classes[extension_class],draft_count - model_rows,accepted - model_rows,SPARK_SPECULATION_FRAME_ENGINE_DECAY);
				SparkSpeculationHazardObserve(&request->draft_hazards[extension_class],draft_count - model_rows,accepted - model_rows,SPARK_SPECULATION_FRAME_REQUEST_DECAY);
				engine->model_extension_frames++; engine->model_extension_tokens += draft_count - model_rows; engine->model_extension_accepted += accepted - model_rows;
			}
			engine->model_draft_frames++; engine->model_draft_tokens += model_rows; engine->model_draft_accepted += model_accepted;
			for (row=0u; row<SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH; row++) {
				engine->model_depth_predicted[row] = engine->model_depth_predicted[row] * SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY + (row < model_rows ? request->draft_path[row] : 0.0f);
				engine->model_depth_observed[row] = engine->model_depth_observed[row] * SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY + (row < model_rows && accepted > row ? 1.0f : 0.0f);
			}
			request->draft_run_drafts = 0u;
			SparkModelBatchObserveModelRate(engine,request,lane_count > 1u ? batch_mean_kept : (float)kept,completion->service_time_ns,lane_count);
		} else {
			SparkSpeculationHazardObserve(&engine->frame_model.classes[request->draft_class],draft_count,accepted,SPARK_SPECULATION_FRAME_ENGINE_DECAY);
			SparkSpeculationHazardObserve(&request->draft_hazards[request->draft_class],draft_count,accepted,SPARK_SPECULATION_FRAME_REQUEST_DECAY);
			if ( accepted > request->draft_proven ) request->draft_proven = accepted;
			if ( accepted == 0u ) request->draft_rejected_source = request->draft_source_end;
			request->draft_run_drafts = accepted == draft_count ? draft_count : 0u; request->draft_run_source = request->draft_source_end + kept;
		}
	}
	request->draft_count = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelBatchHandleDecodeCompletion(SparkModelBatchEngine *engine,
	SparkModelBatchSubmissionState *submission, const SparkModelServingCompletion *completion) {
	uint32_t *request_slots,*draft_counts, lane,step,token_index,emitted,complete,checkpoint,batch_kept_sum = 0u;
	float batch_mean_kept = 0.0f;
	request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission); draft_counts = SparkModelBatchSubmissionPrefillCounts(engine,submission);
	if ( submission->verify != 0u && submission->lane_count > 1u ) {
		for (lane=0u; lane<submission->lane_count; lane++) batch_kept_sum += SparkModelServingCompletionKeptRows(completion,lane);
		batch_mean_kept = (float)batch_kept_sum / (float)submission->lane_count;
	}
	for (lane=0u; lane<submission->lane_count; lane++) {
		SparkModelBatchRequestState *request;
		SparkStatus status;
		request = &engine->requests[request_slots[lane]]; request->resident_bound = 1u;
		if ( submission->verify == 0u && completion->tokens_per_sequence != 1u && request->cache_pending_token_count != 0u ) {
			request->cache_pending_token_count = 0u; request->cache_decode_publication_closed = 1u;
		}
		status = SparkModelBatchPublishCompletedPrefix(engine,request, request_slots[lane],request->cache_pending_token_count);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		uint32_t generated_before = request->generated_token_count;
		if ( submission->verify != 0u ) {
			status = SparkModelBatchAcceptVerifiedLane(engine,request,completion,lane,draft_counts[lane],submission->lane_count,batch_mean_kept);
			if ( status == SPARK_STATUS_OK )
				status = SparkModelBatchPublishCompletedPrefix(engine,request,request_slots[lane],
					((request->prompt_token_count + request->generated_token_count - 1u) / engine->cache_block_token_count) * engine->cache_block_token_count);
			if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		} else
			for (step=0u;
			step<completion->tokens_per_sequence; step++) {
				token_index = lane * completion->tokens_per_sequence + step; status = SparkModelBatchAcceptToken(engine,request,completion,token_index);
				if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
				if ( request->state != SPARK_MODEL_BATCH_REQUEST_READY_DECODE ) break;
			}
		emitted = request->generated_token_count - generated_before;
		complete = submission->verify != 0u ? (emitted != 0u ? 1u : 0u) : (emitted == completion->tokens_per_sequence ? 1u : 0u);
		checkpoint = submission->verify != 0u ? 0u : SparkModelBatchChainCheckpoint(engine,request,generated_before,completion->tokens_per_sequence);
		if ( complete != 0u && (checkpoint != 0u || request->cache_deferred_publication != 0u) &&
			(engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) != 0u &&
			request->prompt_token_count + request->generated_token_count - 1u > request->cache_published_token_count )
			request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH;
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE && request->terminal_event_kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED && complete != 0u &&
			request->prompt_token_count + request->generated_token_count - 1u > request->cache_published_token_count )
			request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelBatchHandlePublishCompletion(SparkModelBatchEngine *engine,SparkModelBatchSubmissionState *submission) {
	uint32_t lane,*request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission);
	for (lane=0u; lane<submission->lane_count; lane++) {
		SparkModelBatchRequestState *request = &engine->requests[request_slots[lane]];
		SparkStatus status = SparkModelBatchPublishCompletedPrefix(engine,request,request_slots[lane],request->cache_pending_token_count);
		if ( status != SPARK_STATUS_OK ) return(status);
		if ( request->cancel_pending != 0u ) SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED,SPARK_STATUS_OK);
		else
			request->state = request->terminal_event_kind != 0u ? SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE : SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	}
	return SPARK_STATUS_OK;
}

static void SparkModelBatchHandleReleaseCompletion(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *submission) {
	uint32_t *request_slots, lane;
	request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission);
	for (lane=0u; lane<submission->lane_count; lane++) {
		SparkModelBatchRequestState *request;
		request = &engine->requests[request_slots[lane]]; request->resident_bound = 0u;
		if ( request->cache_staged_token_count != 0u && request->cache_staged_token_count == request->cache_published_token_count ) {
			if ( SparkModelBatchMarkResume(engine,request,SparkModelBatchRequestTokens(engine,request_slots[lane]),request->cache_staged_token_count) == SPARK_STATUS_OK )
				engine->prefix_index_dirty = 1u;
			else {
				engine->cache_resume_unmarked_count++;
				fprintf(stderr,"batch_resume_unmarked request=%llu tokens=%u unmarked=%llu: a block of the reply chain is stale, so its last block is not a resume point\n",
					(unsigned long long)request->request_id,request->cache_staged_token_count,(unsigned long long)engine->cache_resume_unmarked_count);
			}
		}
		request->cache_staged_token_count = 0u; SparkModelBatchEmitTerminal(engine,request);
	}
}

static void SparkModelBatchSubmitResult(void *result_context, uint64_t submission_id, SparkStatus status) {
	SparkModelBatchEngine *engine;
	SparkModelBatchSubmissionState *submission;
	engine = (SparkModelBatchEngine *)result_context; submission = engine != 0 ? SparkModelBatchFindSubmission(engine,submission_id) : 0;
	if ( submission == 0 || submission->result_received != 0u ) {
		if ( engine != 0 && submission == 0 ) fprintf(stderr, "batch result for unknown submission %llu (session reset?) — ignoring\n", (unsigned long long)submission_id);
		else if ( engine != 0 ) {
			fprintf(stderr,"batch result received twice for submission %llu (first status %d, second %d): the pipeline client reports each result once, so the engine fails\n",
				(unsigned long long)submission_id,(int)submission->result_status,(int)status);
				SparkModelBatchSetFailed(engine,SPARK_STATUS_SCHEMA_ERROR);
		}
		return;
	}
	submission->result_received = 1u; submission->result_status = status; submission->admitted = status == SPARK_STATUS_OK ? 1u : 0u;
}

static SparkStatus SparkModelBatchApplyCompletion(SparkModelBatchEngine *engine,
	SparkModelBatchSubmissionState *submission, const SparkModelServingCompletion *completion) {
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) return(SparkModelBatchHandlePrefillCompletion(engine,submission,completion));
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE ) return(SparkModelBatchHandleDecodeCompletion(engine,submission,completion));
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ) return(SparkModelBatchHandlePublishCompletion(engine,submission));
	SparkModelBatchHandleReleaseCompletion(engine,submission);
	return SPARK_STATUS_OK;
}

static void SparkModelBatchRecordAdmission(SparkModelBatchEngine *engine,SparkModelBatchRequestState *request,uint32_t work_kind);
static void SparkModelBatchObserveCost(SparkModelBatchEngine *engine,const SparkModelBatchSubmissionState *submission,const SparkModelServingCompletion *completion);
static void SparkModelBatchTraceStep(SparkModelBatchEngine *engine,const SparkModelBatchSubmissionState *submission,const SparkModelServingCompletion *completion);
static void SparkModelBatchRecordAdmittedLanes(SparkModelBatchEngine *engine,const SparkModelBatchSubmissionState *submission) {
	uint32_t *request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission), lane;
	for (lane=0u; lane<submission->lane_count; lane++) {
		SparkModelBatchRequestState *request = &engine->requests[request_slots[lane]];
		request->busy_since_ns = 0u;
		if ( request->restore_since_ns != 0u && submission->dispatched_ns > request->restore_since_ns )
			request->restore_wait_ns += submission->dispatched_ns - request->restore_since_ns;
		request->restore_since_ns = 0u; SparkModelBatchRecordAdmission(engine,request,submission->work_kind);
	}
}

static uint32_t SparkModelBatchWaveKind(const SparkModelBatchSubmissionState *submission) {
	return(submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL || submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE ? 1u : 0u);
}

static uint32_t SparkModelBatchWaveInteractive(SparkModelBatchEngine *engine,const SparkModelBatchSubmissionState *submission) {
	const uint32_t *request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission);
	uint32_t lane;
	for (lane=0u; lane<submission->lane_count; lane++)
		if ( SparkModelBatchInteractive(&engine->requests[request_slots[lane]]) != 0u ) return(1u);
	return(0u);
}

static void SparkModelBatchBehindUntil(SparkModelBatchSubmissionState *submission,uint64_t now) {
	uint64_t from = submission->behind_until_ns > submission->dispatched_ns ? submission->behind_until_ns : submission->dispatched_ns;
	if ( now > from ) submission->behind_ns += now - from;
	submission->behind_until_ns = now;
}

static void SparkModelBatchCreditBehind(SparkModelBatchEngine *engine,SparkModelBatchSubmissionState *submission,const SparkModelServingCompletion *completion) {
	const uint32_t *request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission);
	uint64_t now = SparkMonotonicNs(),wall,idle;
	uint32_t lane,index;
	if ( SparkModelBatchWaveKind(submission) == 0u || SparkModelBatchWaveInteractive(engine,submission) == 0u ) return;
	for (index=0u; index<engine->submission_capacity; index++) {
		const SparkModelBatchSubmissionState *wave = &engine->submissions[index];
		if ( wave->active == 0u || wave == submission || wave->dispatched_ns > submission->dispatched_ns || SparkModelBatchWaveKind(wave) == 0u ||
			SparkModelBatchWaveInteractive(engine,wave) != 0u ) continue;
			SparkModelBatchBehindUntil(submission,now); break;
	}
	wall = now > submission->dispatched_ns ? now - submission->dispatched_ns : 0u; idle = wall > completion->service_time_ns ? wall - completion->service_time_ns : 0u;
	if ( submission->behind_ns < idle ) idle = submission->behind_ns;
	for (lane=0u; idle != 0u && lane<submission->lane_count; lane++) {
		SparkModelBatchRequestState *request = &engine->requests[request_slots[lane]];
		if ( SparkModelBatchInteractive(request) != 0u && request->generated_token_count == 0u ) request->background_wait_ns += idle;
	}
}

static void SparkModelBatchRecordBackgroundWait(SparkModelBatchEngine *engine,const SparkModelBatchSubmissionState *submission) {
	uint64_t now = SparkMonotonicNs(),from;
	uint32_t index;
	if ( SparkModelBatchWaveKind(submission) == 0u || SparkModelBatchWaveInteractive(engine,submission) != 0u ) return;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		SparkModelBatchRequestState *waiting = &engine->requests[index];
		if ( SparkModelBatchInteractive(waiting) == 0u || waiting->first_dispatch_ns != 0u || waiting->state != SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL ) continue;
		from = waiting->accepted_ns > submission->dispatched_ns ? waiting->accepted_ns : submission->dispatched_ns;
		from = waiting->background_wait_until_ns > from ? waiting->background_wait_until_ns : from;
		if ( now > from ) waiting->background_wait_ns += now - from;
		waiting->background_wait_until_ns = now;
	}
	for (index=0u; index<engine->submission_capacity; index++) {
		SparkModelBatchSubmissionState *behind = &engine->submissions[index];
		if ( behind->active != 0u && behind != submission && behind->dispatched_ns >= submission->dispatched_ns && SparkModelBatchWaveKind(behind) != 0u )
			SparkModelBatchBehindUntil(behind,now);
	}
}

static void SparkModelBatchCompletion(void *completion_context, const SparkModelServingCompletion *completion) {
	SparkModelBatchEngine *engine;
	SparkModelBatchSubmissionState *submission;
	SparkStatus status;
	engine = (SparkModelBatchEngine *)completion_context;
	submission = engine != 0 && completion != 0 ? SparkModelBatchFindSubmission(engine,completion->submission_id) : 0;
	if ( submission == 0 ) {
		if ( engine != 0 )
			fprintf(stderr, "batch completion for unknown submission %llu (session reset?) — ignoring\n",
			    completion != 0 ? (unsigned long long)completion->submission_id : 0ull);
			    return;
	}
	if ( submission->result_received == 0u ) {
		if ( engine != 0 ) SparkModelBatchSetFailed(engine,SPARK_STATUS_SCHEMA_ERROR);
		return;
	}
	status = (SparkStatus)completion->status; SparkModelBatchRecordBackgroundWait(engine,submission); SparkModelBatchCreditBehind(engine,submission,completion);
	if ( submission->admitted == 0u || status != SPARK_STATUS_OK ) {
		status = submission->admitted == 0u ? (SparkStatus)submission->result_status : status; SparkModelBatchHandleRejected(engine,submission,status);
	} else {
		SparkModelBatchRecordAdmittedLanes(engine,submission); SparkModelBatchObserveCost(engine,submission,completion);
		SparkModelBatchTraceStep(engine,submission,completion); status = SparkModelBatchApplyCompletion(engine,submission,completion);
		if ( status != SPARK_STATUS_OK ) { SparkModelBatchSetFailed(engine,status); SparkModelBatchFailSubmissionRequests(engine,submission,status); }
	}
	SparkModelBatchReleaseSubmission(engine,submission);
}

static SparkStatus SparkModelBatchValidateIndexPath(const char *path) {
	char parent[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	struct stat info;
	if ( path == 0 || path[0] != '/' || strlen(path) >= sizeof(parent) ) {
		fprintf(stderr,"batch engine refused: prefix_index_path %s is missing, relative, or has no parent directory\n",path != 0 ? path : "(null)");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	strcpy(parent,path);
	if ( stat(dirname(parent),&info) != 0 || S_ISDIR(info.st_mode) == 0 ) {
		fprintf(stderr,"batch engine refused: prefix_index_path %s is missing, relative, or has no parent directory\n",path); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelBatchValidateConfiguration(const SparkModelBatchEngineConfiguration *configuration) {
	uint32_t left,right;
	if ( configuration == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( configuration->abi_version != SPARK_MODEL_BATCH_ENGINE_ABI_VERSION || configuration->descriptor_bytes != SPARK_MODEL_BATCH_ENGINE_CONFIGURATION_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( (configuration->flags & ~SPARK_MODEL_BATCH_ENGINE_KNOWN_FLAGS) != 0u || configuration->connect_timeout_ms == 0u || configuration->request_capacity == 0u || configuration->max_context_tokens < 2u || configuration->max_prefill_rows_per_submission == 0u || configuration->maximum_messages_per_rank_per_progress == 0u || configuration->inflight_budget_ns < SPARK_MODEL_BATCH_ENGINE_MIN_INFLIGHT_BUDGET_NS || configuration->stop_token_count > SPARK_MODEL_BATCH_ENGINE_MAX_STOP_TOKEN_COUNT || configuration->deployment == 0 || configuration->runtime_root == 0 || configuration->event_function == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (left=0u; left<configuration->stop_token_count; left++)
		for (right=left + 1u;
		right<configuration->stop_token_count; right++)
			if ( configuration->stop_token_ids[left] == configuration->stop_token_ids[right] ) SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	if ( configuration->deployment->abi_version != SPARK_MODEL_RESIDENT_DEPLOYMENT_ABI_VERSION || configuration->deployment->descriptor_bytes != SPARK_MODEL_RESIDENT_DEPLOYMENT_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( configuration->deployment->eos_token_count == 0u || configuration->deployment->eos_token_count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_EOS_TOKEN_COUNT )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for (left=0u; left<configuration->deployment->eos_token_count; left++) {
		if ( (configuration->deployment->tokenizer_vocabulary_size != 0u && configuration->deployment->eos_token_ids[left] >= configuration->deployment->tokenizer_vocabulary_size) ||
			configuration->deployment->eos_token_ids[left] >= configuration->deployment->runtime_limits.output_vocabulary ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		for (right=left + 1u; right<configuration->deployment->eos_token_count; right++)
			if ( configuration->deployment->eos_token_ids[left] == configuration->deployment->eos_token_ids[right] ) SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	}
	if ( configuration->peer_prefix_index_count > SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX || (configuration->peer_prefix_index_count != 0u && configuration->peer_prefix_index_paths == 0) ||
		configuration->max_concurrent_prefill_rows > configuration->max_prefill_rows_per_submission ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		for (left=0u;
		left<configuration->peer_prefix_index_count; left++) {
		if ( SparkModelBatchValidateIndexPath(configuration->peer_prefix_index_paths[left]) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( configuration->prefix_index_path != 0 && strcmp(configuration->peer_prefix_index_paths[left],configuration->prefix_index_path) == 0 ) {
			fprintf(stderr,"batch engine refused: peer prefix index %s is this engine's own index\n",configuration->peer_prefix_index_paths[left]);
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	return(SparkModelBatchValidateIndexPath(configuration->prefix_index_path));
}

static void SparkModelBatchFreeBuffers(SparkModelBatchEngine *engine) {
	void *const ptrs[] = {
		engine->prefix_index_scratch, engine->scratch_prefill_counts, engine->scratch_request_slots,
		engine->scratch_request_order, engine->scratch_row_sequence_ids, engine->scratch_block_identities,
		engine->scratch_row_positions, engine->scratch_row_lane_indices, engine->scratch_token_ids,
		engine->scratch_row_slots, engine->scratch_row_parent_rows, engine->draft_node_storage,
		engine->scratch_lanes, engine->reserved_blocks, engine->scratch_shared_blocks,
		engine->shared_block_users, engine->demand_block_marks, engine->prefix_cache_bindings, engine->prefix_cache_entries, engine->prefix_binding_sequence_hash_heads,
		engine->prefix_binding_lookup_hash_heads, engine->prefix_entry_hash_heads,
		engine->submission_prefill_counts, engine->submission_request_slots, engine->resident_slot_next,
		engine->request_token_storage, engine->lookup_heads, engine->lookup_chain, engine->submissions, engine->live_slots, engine->requests
	};
	for (size_t i = 0u; i < sizeof(ptrs) / sizeof(ptrs[0]); ++i) free(ptrs[i]);
}

static SparkStatus SparkModelBatchAllocate(SparkModelBatchEngine *engine) {
	SparkPrefixCacheConfiguration pc = {0};
	uint32_t answer, request_tokens, submission_lanes;
	if ( SparkModelBatchMultiplyFits(engine->request_capacity,engine->max_context_tokens) == 0u || SparkModelBatchMultiplyFits(engine->submission_capacity,engine->max_active_sequence_count) == 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	request_tokens = engine->request_capacity * engine->max_context_tokens; submission_lanes = engine->submission_capacity * engine->max_active_sequence_count;
	engine->reserved_block_stride = engine->max_context_tokens / engine->cache_block_token_count + 1u;
	if ( SparkModelBatchMultiplyFits(engine->resident_sequence_capacity,engine->reserved_block_stride) == 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	{
		const struct { void **dst; size_t count; size_t elem; } allocs[] = {
			{ (void **)&engine->requests, engine->request_capacity, sizeof(engine->requests[0]) },
			{ (void **)&engine->live_slots, (engine->request_capacity + 63u) / 64u, sizeof(engine->live_slots[0]) },
			{ (void **)&engine->submissions, engine->submission_capacity, sizeof(engine->submissions[0]) },
			{ (void **)&engine->request_token_storage, request_tokens, sizeof(engine->request_token_storage[0]) },
			{ (void **)&engine->resident_slot_next, engine->resident_sequence_capacity, sizeof(engine->resident_slot_next[0]) },
			{ (void **)&engine->submission_request_slots, submission_lanes, sizeof(engine->submission_request_slots[0]) },
			{ (void **)&engine->submission_prefill_counts, submission_lanes, sizeof(engine->submission_prefill_counts[0]) },
			{ (void **)&engine->scratch_lanes, engine->max_active_sequence_count, sizeof(engine->scratch_lanes[0]) },
			{ (void **)&engine->scratch_token_ids, engine->scratch_row_capacity, sizeof(engine->scratch_token_ids[0]) },
			{ (void **)&engine->scratch_row_lane_indices, engine->scratch_row_capacity, sizeof(engine->scratch_row_lane_indices[0]) },
			{ (void **)&engine->scratch_row_positions, engine->scratch_row_capacity, sizeof(engine->scratch_row_positions[0]) },
			{ (void **)&engine->scratch_row_sequence_ids, engine->scratch_row_capacity, sizeof(engine->scratch_row_sequence_ids[0]) },
			{ (void **)&engine->scratch_row_slots, engine->scratch_row_capacity, sizeof(engine->scratch_row_slots[0]) },
			{ (void **)&engine->scratch_row_parent_rows, engine->scratch_row_capacity, sizeof(engine->scratch_row_parent_rows[0]) },
			{ (void **)&engine->draft_node_storage, (size_t)(SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE + 1u) * SPARK_SPECULATION_TREE_FRAME_MAX_ROWS, sizeof(engine->draft_node_storage[0]) },
			{ (void **)&engine->scratch_block_identities, engine->scratch_row_capacity, sizeof(engine->scratch_block_identities[0]) },
			{ (void **)&engine->scratch_request_slots, engine->max_active_sequence_count, sizeof(engine->scratch_request_slots[0]) },
			{ (void **)&engine->scratch_prefill_counts, engine->max_active_sequence_count, sizeof(engine->scratch_prefill_counts[0]) },
			{ (void **)&engine->scratch_request_order, engine->request_capacity, sizeof(engine->scratch_request_order[0]) },
			{ (void **)&engine->reserved_blocks, (size_t)engine->resident_sequence_capacity * engine->reserved_block_stride + 1u, sizeof(engine->reserved_blocks[0]) },
			{ (void **)&engine->scratch_shared_blocks, engine->reserved_block_stride, sizeof(engine->scratch_shared_blocks[0]) },
			{ (void **)&engine->shared_block_users, (size_t)engine->prefix_cache_entry_capacity + 1u, sizeof(engine->shared_block_users[0]) },
			{ (void **)&engine->demand_block_marks, (size_t)engine->prefix_cache_entry_capacity + 1u, sizeof(engine->demand_block_marks[0]) },
			{ (void **)&engine->prefix_cache_entries, engine->prefix_cache_entry_capacity, sizeof(engine->prefix_cache_entries[0]) },
			{ (void **)&engine->prefix_cache_bindings, engine->prefix_cache_binding_capacity, sizeof(engine->prefix_cache_bindings[0]) },
			{ (void **)&engine->prefix_entry_hash_heads, engine->prefix_cache_entry_capacity, sizeof(engine->prefix_entry_hash_heads[0]) },
			{ (void **)&engine->prefix_binding_lookup_hash_heads, engine->prefix_cache_binding_capacity, sizeof(engine->prefix_binding_lookup_hash_heads[0]) },
			{ (void **)&engine->prefix_binding_sequence_hash_heads, engine->prefix_cache_binding_capacity, sizeof(engine->prefix_binding_sequence_hash_heads[0]) }
		};
		for (size_t i = 0u; i < sizeof(allocs) / sizeof(allocs[0]); ++i) {
			*allocs[i].dst = calloc(allocs[i].count, allocs[i].elem);
			if ( *allocs[i].dst == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
	}
	for (answer = 0u; answer < SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; answer++)
		engine->draft_answers[answer].nodes = engine->draft_node_storage + (size_t)answer * SPARK_SPECULATION_TREE_FRAME_MAX_ROWS;
	engine->draft_discard_nodes = engine->draft_node_storage + (size_t)SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE * SPARK_SPECULATION_TREE_FRAME_MAX_ROWS;
	engine->draft_nodes = engine->draft_node_storage;
	if ( engine->verify_capable != 0u ) {
		if ( SparkModelBatchMultiplyFits(engine->request_capacity,SPARK_MODEL_BATCH_LOOKUP_BUCKETS) == 0u || engine->max_context_tokens <= SPARK_MODEL_BATCH_LOOKUP_GRAM )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		engine->lookup_heads = (uint32_t *)calloc((size_t)engine->request_capacity * SPARK_MODEL_BATCH_LOOKUP_BUCKETS,sizeof(engine->lookup_heads[0]));
		engine->lookup_chain = (uint32_t *)calloc(request_tokens,sizeof(engine->lookup_chain[0]));
		if ( engine->lookup_heads == 0 || engine->lookup_chain == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	pc.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION; pc.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	pc.block_token_count = engine->cache_block_token_count; pc.entry_count = engine->prefix_cache_entry_capacity;
	pc.logical_block_count = engine->prefix_cache_entry_capacity; pc.sequence_binding_count = engine->prefix_cache_binding_capacity;
	pc.entries = engine->prefix_cache_entries; pc.sequence_bindings = engine->prefix_cache_bindings; pc.entry_hash_bucket_count = engine->prefix_cache_entry_capacity;
	pc.binding_hash_bucket_count = engine->prefix_cache_binding_capacity; pc.entry_hash_bucket_heads = engine->prefix_entry_hash_heads;
	pc.binding_lookup_hash_bucket_heads = engine->prefix_binding_lookup_hash_heads; pc.binding_sequence_hash_bucket_heads = engine->prefix_binding_sequence_hash_heads;
	SPARK_RETURN(SparkPrefixCacheInitialize(&engine->prefix_cache,&pc));
}

static void SparkModelBatchInitializeFreeList(SparkModelBatchEngine *engine) {
	uint32_t index;
	engine->free_request_head = 0u;
	for (index=0u; index<engine->request_capacity; index++) {
		engine->requests[index].next_free_slot = index + 1u < engine->request_capacity ? index + 1u : SPARK_MODEL_BATCH_NO_SLOT;
		engine->requests[index].resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
	}
	engine->free_resident_slot_head = 0u; engine->free_resident_slot_count = engine->resident_sequence_capacity; engine->reserved_kv_page_count = 0u;
	engine->shared_block_count = 0u;
	for (index=0u; index<engine->resident_sequence_capacity; index++)
		engine->resident_slot_next[index] = index + 1u < engine->resident_sequence_capacity ? index + 1u : SPARK_MODEL_BATCH_NO_SLOT;
}

static SparkStatus SparkModelBatchConnectPipeline(const SparkModelBatchEngineConfiguration *configuration, SparkModelBatchEngine *engine) {
	SparkModelPipelineClientConfiguration pipeline_configuration;
	memset(&pipeline_configuration,0,sizeof(pipeline_configuration)); pipeline_configuration.abi_version = SPARK_MODEL_PIPELINE_CLIENT_ABI_VERSION;
	pipeline_configuration.descriptor_bytes = SPARK_MODEL_PIPELINE_CLIENT_CONFIGURATION_BYTES;
	pipeline_configuration.connect_timeout_ms = configuration->connect_timeout_ms; pipeline_configuration.deployment = configuration->deployment;
	pipeline_configuration.runtime_root = configuration->runtime_root; pipeline_configuration.submit_result_function = SparkModelBatchSubmitResult;
	pipeline_configuration.submit_result_context = engine; pipeline_configuration.completion_function = SparkModelBatchCompletion;
	pipeline_configuration.completion_context = engine; pipeline_configuration.stage_completion_function = configuration->stage_completion_function;
	pipeline_configuration.stage_completion_context = configuration->stage_completion_context;
	return(SparkModelPipelineClientConnect(&pipeline_configuration,&engine->pipeline));
}

static uint32_t SparkModelBatchContextLimit(const SparkModelBatchEngineConfiguration *configuration) {
	uint32_t positions;
	positions = configuration->deployment->max_sequence_positions;
	return(positions != 0u && positions < configuration->max_context_tokens ? positions : configuration->max_context_tokens);
}

static uint32_t SparkModelBatchDefersDecodePublication(const SparkModelBatchEngine *engine) {
	return((engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) != 0u && engine->adapter_descriptor->max_speculative_token_count != 0u &&
		engine->verify_capable == 0u ? 1u : 0u);
}

static void SparkModelBatchLogCacheMode(const SparkModelBatchEngine *engine) {
	const char *decode_mode;
	decode_mode = "inline";
	if ( SparkModelBatchDefersDecodePublication(engine) != 0u ) decode_mode = "deferred";
	fprintf(stderr,"batch engine adapter=%s decode_checkpoints=%s\n",
		engine->adapter_descriptor->adapter_id != 0 ? engine->adapter_descriptor->adapter_id : "unnamed", decode_mode);
}

static void SparkModelBatchPrefixIndexDigest(const SparkModelBatchEngine *engine,uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	const SparkModelServingAdapterDescriptor *descriptor = engine->adapter_descriptor;
	SparkPrefixIndexModelDigest(descriptor->adapter_id,descriptor->model_id,descriptor->model_revision,descriptor->artifact_sha256,digest);
}

static SparkStatus SparkModelBatchLoadPrefixIndex(SparkModelBatchEngine *engine) {
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	uint32_t count = 0u,imported = 0u,skipped = 0u,stale = 0u;
	const char *reason = 0;
	SparkStatus status;
	if ( SparkPrefixIndexFileRemoveStale(engine->prefix_index_path,&stale) != SPARK_STATUS_OK )
		fprintf(stderr,"batch engine prefix index cannot scan for stale temporaries path=%s\n",engine->prefix_index_path);
	engine->prefix_index_scratch = (SparkPrefixCacheCommittedRecord *)calloc(engine->prefix_cache_entry_capacity,sizeof(engine->prefix_index_scratch[0]));
	if ( engine->prefix_index_scratch == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkModelBatchPrefixIndexDigest(engine,digest);
	status = SparkPrefixIndexFileRead(engine->prefix_index_path,digest,engine->cache_block_token_count,engine->prefix_index_scratch,engine->prefix_cache_entry_capacity,&count,&reason);
	if ( status == SPARK_STATUS_OK ) status = SparkPrefixCacheImportCommitted(&engine->prefix_cache,engine->prefix_index_scratch,count,&imported,&skipped);
	else if ( status != SPARK_STATUS_NOT_FOUND ) {
		engine->prefix_index_refused_count++;
		fprintf(stderr,"batch engine prefix index refused path=%s reason=%s\n",engine->prefix_index_path,reason != 0 ? reason : "io");
	}
	if ( status == SPARK_STATUS_OK ) engine->prefix_index_loaded_record_count = imported;
	fprintf(stderr,"batch engine prefix index load path=%s records=%u imported=%u skipped=%u stale_temporaries_removed=%u status=%s\n",engine->prefix_index_path,count,imported,skipped,stale,SparkStatusToString(status));
	status = SparkPrefixIndexWriterStart(&engine->prefix_index_writer,engine->prefix_index_path,digest,engine->cache_block_token_count,engine->prefix_cache_entry_capacity);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	engine->prefix_index_loaded = 1u; engine->next_status_ns = SparkMonotonicNs() + SPARK_MODEL_BATCH_STATUS_INTERVAL_NS;
	return SPARK_STATUS_OK;
}

static void SparkModelBatchSavePrefixIndex(SparkModelBatchEngine *engine,uint64_t now_ns) {
	uint64_t start,elapsed;
	uint32_t count = 0u;
	if ( engine->prefix_index_loaded == 0u || engine->prefix_index_dirty == 0u || SparkPrefixIndexWriterIdle(&engine->prefix_index_writer) == 0u ) return;
	start = now_ns;
	if ( SparkPrefixCacheExportCommitted(&engine->prefix_cache,SparkPrefixIndexWriterBuffer(&engine->prefix_index_writer),engine->prefix_cache_entry_capacity,&count) != SPARK_STATUS_OK )
		return;
	elapsed = SparkMonotonicNs() - start;
	if ( elapsed > engine->prefix_index_export_ns_maximum ) engine->prefix_index_export_ns_maximum = elapsed;
	engine->prefix_index_dirty = 0u; SparkPrefixIndexWriterSubmit(&engine->prefix_index_writer,count);
}
static SparkStatus SparkModelBatchOpenDraftServer(const SparkModelResidentDeployment *deployment, SparkModelBatchEngine *engine) {
	const SparkModelResidentDraftServer *server = &deployment->draft_server;
	SparkDraftBridgeConfig config;
	SparkStatus status;
	if ( server->host == 0 ) return SPARK_STATUS_OK;
	if ( engine->verify_capable == 0u ) {
		fprintf(stderr,"batch engine: draft server %s:%u configured but the adapter cannot verify drafts\n",server->host,server->port);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	memset(&config,0,sizeof(config)); config.abi_version = SPARK_DRAFT_BRIDGE_ABI_VERSION; config.descriptor_bytes = SPARK_DRAFT_BRIDGE_CONFIG_BYTES;
	config.host = server->host; config.port = server->port; memcpy(config.target_model,server->target_model,sizeof(config.target_model));
	config.max_committed_tokens = engine->max_context_tokens; config.max_nodes = SPARK_SPECULATION_TREE_FRAME_MAX_ROWS;
	config.connect_timeout_ms = SPARK_MODEL_BATCH_MODEL_DRAFT_CONNECT_MS; config.io_timeout_ms = server->wait_ms + SPARK_MODEL_BATCH_MODEL_DRAFT_IO_SLACK_MS;
	status = SparkDraftBridgeInitialize(&config,&engine->draft_bridge);
	if ( status != SPARK_STATUS_OK ) {
		fprintf(stderr,"batch engine: draft server %s:%u refused its configuration (status %d)\n",server->host,server->port,(int)status); SPARK_RETURN(status);
	}
	engine->draft_depth = server->depth; engine->draft_wait_ms = server->wait_ms; engine->draft_min_confidence = server->min_confidence;
	engine->draft_rate_floor = server->draft_rate_floor > 0.0f ?
		server->draft_rate_floor : SPARK_MODEL_BATCH_MODEL_DRAFT_RATE_FLOOR;
	fprintf(stderr,"batch engine: model drafts from %s:%u target %s depth %u wait %u ms confidence cut %.2f; lookup matches of %u or more keep the lookup draft\n",
		server->host,server->port,server->target_model,server->depth,server->wait_ms,(double)server->min_confidence,SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH);
	return SPARK_STATUS_OK;
}
static SparkStatus SparkModelBatchInitialize(const SparkModelBatchEngineConfiguration *configuration, SparkModelBatchEngine *engine) {
	const SparkModelServingRuntimeLimits *limits;
	SparkStatus status;
	limits = &configuration->deployment->runtime_limits; engine->request_capacity = configuration->request_capacity;
	engine->resident_sequence_capacity = limits->resident_sequence_capacity; engine->kv_logical_page_capacity = limits->kv_logical_page_capacity;
	engine->kv_physical_page_capacity = limits->kv_physical_page_capacity; engine->max_context_tokens = SparkModelBatchContextLimit(configuration);
	engine->context_tokens = engine->max_context_tokens; engine->inflight_budget_ns = configuration->inflight_budget_ns;
	engine->max_prefill_rows = configuration->max_prefill_rows_per_submission; engine->streamed_min_tokens = configuration->deployment->streamed_prefill_min_tokens;
	engine->deferring_slot = UINT32_MAX;
	engine->max_shared_prefill_rows = configuration->deployment->max_shared_input_row_count != 0u &&
		configuration->deployment->max_shared_input_row_count < engine->max_prefill_rows ?
		configuration->deployment->max_shared_input_row_count : engine->max_prefill_rows;
	engine->max_active_sequence_count = limits->max_active_sequence_count;
	engine->scratch_row_capacity = engine->max_prefill_rows > engine->max_active_sequence_count ? engine->max_prefill_rows : engine->max_active_sequence_count;
	engine->submission_capacity = limits->max_inflight_submission_count; engine->maximum_messages_per_rank = configuration->maximum_messages_per_rank_per_progress;
	engine->stop_token_count = configuration->stop_token_count;
	memcpy(engine->stop_token_ids,configuration->stop_token_ids,engine->stop_token_count * sizeof(uint32_t));
	memcpy(engine->stop_token_ids + engine->stop_token_count,configuration->deployment->eos_token_ids,configuration->deployment->eos_token_count * sizeof(uint32_t));
	engine->stop_token_count += configuration->deployment->eos_token_count; engine->event_function = configuration->event_function;
	engine->event_context = configuration->event_context; engine->admission_open = 1u;
	engine->decode_barrier_closed = (configuration->flags & SPARK_MODEL_BATCH_ENGINE_FLAG_DECODE_AFTER_PREFILL) != 0u ? 1u : 0u;
	if ( engine->decode_barrier_closed != 0u )
		fprintf(stderr,"batch engine DEBUG decode-after-prefill barrier armed: decode waits until every submitted prompt has finished prefill\n");
	engine->next_work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL; engine->cache_publication_epoch = 1u;
	if ( engine->max_prefill_rows > limits->max_input_row_count ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = SparkModelBatchConnectPipeline(configuration,engine);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	engine->adapter_descriptor = SparkModelPipelineClientGetAdapterDescriptor(engine->pipeline);
	if ( engine->adapter_descriptor == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	engine->cache_block_token_count = engine->adapter_descriptor->cache_block_token_count;
	if ( engine->cache_block_token_count == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	engine->max_concurrent_prefill_rows = configuration->max_concurrent_prefill_rows != 0u ?
		configuration->max_concurrent_prefill_rows : SPARK_MODEL_BATCH_ENGINE_DEFAULT_CONCURRENT_PREFILL_ROWS;
	if ( engine->max_concurrent_prefill_rows < engine->cache_block_token_count )
		engine->max_concurrent_prefill_rows = engine->cache_block_token_count;
	if ( engine->max_concurrent_prefill_rows > engine->max_prefill_rows )
		engine->max_concurrent_prefill_rows = engine->max_prefill_rows;
	engine->active_prefill_budget = engine->max_prefill_rows;
	engine->verify_capable = (engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) != 0u ? 1u : 0u;
	engine->tree_capable = engine->verify_capable != 0u && (engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) != 0u &&
		engine->adapter_descriptor->tree_slot_grain != 0u ? 1u : 0u;
	engine->tree_slot_grain = engine->tree_capable != 0u ? engine->adapter_descriptor->tree_slot_grain : 0u;
	if ( engine->tree_capable != 0u )
		fprintf(stderr,"batch engine: tree verify frames with up to %u branches, slot grain %u\n",SPARK_MODEL_BATCH_TREE_BRANCHES,engine->tree_slot_grain);
	SparkModelBatchLogCacheMode(engine); status = SparkModelBatchOpenDraftServer(configuration->deployment,engine);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	engine->pipeline_depth = SparkModelBatchSchedulerPipelineDepth(engine->adapter_descriptor->capability_flags,engine->adapter_descriptor->stage_count,engine->adapter_descriptor->parallel_group_size);
	if ( engine->cache_block_token_count == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	engine->prefix_cache_entry_capacity = engine->kv_logical_page_capacity; engine->prefix_cache_binding_capacity = engine->kv_logical_page_capacity;
	status = SparkModelBatchAllocate(engine);
	if ( engine->requests != 0 && engine->resident_slot_next != 0 ) SparkModelBatchInitializeFreeList(engine);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	strcpy(engine->prefix_index_path,configuration->prefix_index_path);
	for (engine->peer_prefix_index_count=0u; engine->peer_prefix_index_count<configuration->peer_prefix_index_count; engine->peer_prefix_index_count++)
		strcpy(engine->peer_prefix_index_paths[engine->peer_prefix_index_count],configuration->peer_prefix_index_paths[engine->peer_prefix_index_count]);
	return(SparkModelBatchLoadPrefixIndex(engine));
}

SparkStatus SparkModelBatchEngineConnect(const SparkModelBatchEngineConfiguration *configuration, SparkModelBatchEngine **engine_out) {
	SparkModelBatchEngine *engine;
	SparkStatus status;
	if ( engine_out == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*engine_out = 0;
	status = SparkModelBatchValidateConfiguration(configuration);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	engine = (SparkModelBatchEngine *)calloc(1u,sizeof(*engine));
	if ( engine == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = SparkModelBatchInitialize(configuration,engine);
	if ( status != SPARK_STATUS_OK ) { (void)SparkModelBatchEngineDestroy(engine); SPARK_RETURN(status); }
	*engine_out = engine;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineDestroy(SparkModelBatchEngine *engine) {
	SparkModelPipelineClientView pipeline_view;
	SparkStatus status;
	if ( engine == 0 ) return(SPARK_STATUS_OK);
	if ( engine->live_request_count != 0u || engine->inflight_submission_count != 0u ) SPARK_FAIL(SPARK_STATUS_BUSY);
	if ( engine->requests != 0 && engine->resident_slot_next != 0 && engine->free_resident_slot_count != engine->resident_sequence_capacity )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( engine->pipeline != 0 ) {
		status = SparkModelPipelineClientGetView(engine->pipeline,&pipeline_view);
		if ( status != SPARK_STATUS_OK || pipeline_view.active_transaction_count != 0u ) return(status != SPARK_STATUS_OK ? status : SPARK_STATUS_BUSY);
	}
	if ( engine->prefix_index_loaded != 0u ) {
		SparkPrefixIndexWriterWaitIdle(&engine->prefix_index_writer); engine->prefix_index_dirty = 1u; SparkModelBatchSavePrefixIndex(engine,SparkMonotonicNs());
		SparkPrefixIndexWriterStop(&engine->prefix_index_writer); engine->prefix_index_loaded = 0u;
	}
	SparkDraftBridgeDestroy(engine->draft_bridge); engine->draft_bridge = 0; SparkModelPipelineClientDestroy(engine->pipeline); SparkModelBatchFreeBuffers(engine);
	free(engine);
	return SPARK_STATUS_OK;
}

static uint32_t SparkModelBatchRequestIdExists(const SparkModelBatchEngine *engine, uint64_t request_id, uint64_t sequence_id) {
	uint32_t index;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u))
		if ( engine->requests[index].state != SPARK_MODEL_BATCH_REQUEST_FREE && (engine->requests[index].request_id == request_id || engine->requests[index].sequence_id == sequence_id) )
			return(1u);
	return(0u);
}

static SparkStatus SparkModelBatchValidateSubmit(const SparkModelBatchEngine *engine, const SparkModelBatchSubmitRequest *request) {
	if ( engine == 0 || request == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( request->abi_version != SPARK_MODEL_BATCH_ENGINE_ABI_VERSION || request->descriptor_bytes != SPARK_MODEL_BATCH_SUBMIT_REQUEST_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( SparkSamplingTemperatureValid(request->temperature) == 0u || (request->temperature == 0.0f && request->seed != 0u) || request->request_id == 0u || request->sequence_id == 0u || request->prompt_token_ids == 0 || request->prompt_token_count == 0u || request->output_token_budget == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( request->stop_token_count > SPARK_MODEL_BATCH_ENGINE_MAX_REQUEST_STOP_TOKEN_COUNT || (request->stop_token_count != 0u && request->stop_token_ids == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( request->cache_point_count > SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t point=0u; point<request->cache_point_count; point++)
		if ( request->cache_points[point] == 0u || (point != 0u && request->cache_points[point] <= request->cache_points[point - 1u]) )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkSamplingTopPValid(request->top_p) == 0u || request->top_k > SPARK_SAMPLING_MAX_TOP_K || request->logprobs > SPARK_SAMPLING_MAX_LOGPROBS ||
		(request->temperature == 0.0f && (request->top_p != 1.0f || request->top_k != 0u)) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( request->temperature != 0.0f && (engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING) == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( (request->top_p != 1.0f || request->top_k != 0u) && (engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION) == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( request->logprobs != 0u && (engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS) == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( request->prompt_token_count > engine->context_tokens || request->output_token_budget > engine->context_tokens - request->prompt_token_count )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkModelBatchSchedulerRequestFitsPageCapacity(engine->cache_block_token_count,engine->kv_physical_page_capacity,
		request->prompt_token_count,request->output_token_budget) == 0u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkModelBatchRequestIdExists(engine,request->request_id,request->sequence_id) != 0u ) SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineSubmit(SparkModelBatchEngine *engine, const SparkModelBatchSubmitRequest *request, SparkModelBatchRequestHandle *request_handle_out) {
	SparkModelBatchRequestState *state;
	SparkStatus status;
	uint32_t slot;
	if ( request_handle_out == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*request_handle_out = SPARK_MODEL_BATCH_ENGINE_INVALID_REQUEST_HANDLE;
	status = SparkModelBatchValidateSubmit(engine,request);
	if ( status != SPARK_STATUS_OK || engine->admission_open == 0u || engine->failed_status != SPARK_STATUS_OK || engine->free_request_head == SPARK_MODEL_BATCH_NO_SLOT )
		return(status != SPARK_STATUS_OK ? status : engine->failed_status != SPARK_STATUS_OK ? (SparkStatus)engine->failed_status : SPARK_STATUS_BUSY);
	if ( engine->decode_barrier_closed != 0u && engine->live_request_count >= engine->resident_sequence_capacity ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	slot = engine->free_request_head; state = &engine->requests[slot]; engine->free_request_head = state->next_free_slot; state->generation++;
	if ( state->generation == 0u ) state->generation = 1u;
	state->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL; state->priority = request->priority;
	if ( request->priority > engine->served_priority ) engine->served_priority = request->priority;
	state->deadline_ns = request->deadline_ns;
	state->sampling = SparkSamplingRuleWith(request->temperature,request->seed,request->top_p,request->top_k,request->logprobs);
	state->drafts_disabled = request->drafts_disabled != 0u ? 1u : 0u; state->cache_point_count = 0u; state->cache_point_min_advance = request->cache_point_min_advance;
	for (uint32_t point=0u; point<request->cache_point_count && engine->adapter_descriptor->cache_checkpoint_token_count != 0u &&
		request->cache_points[point] < request->prompt_token_count;
		point++) { uint32_t aligned = request->cache_point_min_advance != 0u ?
			(request->cache_points[point] >= engine->cache_block_token_count ? request->cache_points[point] : 0u) :
			request->cache_points[point] / engine->cache_block_token_count * engine->cache_block_token_count;
		if ( aligned != 0u && (state->cache_point_count == 0u || aligned > state->cache_points[state->cache_point_count - 1u]) )
			state->cache_points[state->cache_point_count++] = aligned;
	}
	state->stop_token_count = request->stop_token_count;
	if ( request->stop_token_count != 0u ) memcpy(state->stop_token_ids,request->stop_token_ids,(size_t)request->stop_token_count * sizeof(uint32_t));
	state->prompt_token_count = request->prompt_token_count; state->output_token_budget = request->output_token_budget; state->request_id = request->request_id;
	state->sequence_id = request->sequence_id; state->handle = SparkModelBatchMakeHandle(slot,state->generation); state->accepted_ns = SparkMonotonicNs();
	memcpy(SparkModelBatchRequestTokens(engine,slot),request->prompt_token_ids,(size_t)request->prompt_token_count * sizeof(uint32_t)); state->draft_count = 0u;
	state->draft_tree = 0u; state->draft_trunk_rows = 0u; state->draft_class = 0u; state->draft_run_drafts = 0u; state->draft_proven = 0u; state->draft_rejected_source = UINT32_MAX;
	state->model_rate_tokens = 0.0f; state->model_rate_ns = 0.0f; state->model_rate_frames = 0.0f; state->model_wait_ns = 0.0f; state->trace_draft_wait_ns = 0.0f;
	state->trace_completed_ns = 0u; state->model_backoff_until = 0u; state->model_backoff_tokens = SPARK_MODEL_BATCH_MODEL_DRAFT_BACKOFF_TOKENS;
	state->batch_model_backoff_until = 0u; state->batch_model_backoff_tokens = 0u; memset(state->draft_hazards,0,sizeof(state->draft_hazards));
	state->high_prior_alpha = engine->verify_lane_count >= 8u && engine->accepted_draft_token_count * 20u >= 43u * engine->verify_lane_count ?
		(engine->accepted_draft_token_count >= 3u * engine->verify_lane_count ? 5u : 7u) : 0u;
	if ( engine->verify_capable != 0u ) {
		status = SparkSpeculationLookupIndexBind(&state->lookup,&engine->lookup_heads[(uint64_t)slot * SPARK_MODEL_BATCH_LOOKUP_BUCKETS],SPARK_MODEL_BATCH_LOOKUP_BUCKETS,
			&engine->lookup_chain[(uint64_t)slot * engine->max_context_tokens],engine->max_context_tokens,SPARK_MODEL_BATCH_LOOKUP_GRAM);
			if ( status == SPARK_STATUS_OK )
			status = SparkSpeculationLookupIndexAppend(&state->lookup,SparkModelBatchRequestTokens(engine,slot),request->prompt_token_count);
		if ( status != SPARK_STATUS_OK ) {
			uint32_t generation = state->generation;
			SparkModelBatchClearRequestTokens(engine,slot,request->prompt_token_count,state->lookup.length,state->lookup.heads != 0 ? 1u : 0u);
			memset(state,0,sizeof(*state)); state->generation = generation; state->resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
			state->next_free_slot = engine->free_request_head; engine->free_request_head = slot; SPARK_RETURN(status);
		}
	}
	SparkSha256Initialize(&state->cache_published_digest_context); SparkModelBatchMarkLive(engine,slot,1u); engine->live_request_count++;
	engine->submitted_request_count++; engine->next_progress_ns = 1u;
	*request_handle_out = state->handle;
	SparkModelBatchEmit(engine,state,SPARK_MODEL_BATCH_EVENT_REQUEST_ACCEPTED,SPARK_STATUS_OK,0u,0u,0,0u);
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineCancel(SparkModelBatchEngine *engine, SparkModelBatchRequestHandle request_handle) {
	SparkModelBatchRequestState *request;
	request = SparkModelBatchFindRequest(engine,request_handle);
	if ( request == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( request->state == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_COMPLETING ) {
		request->cancel_pending = 1u; SPARK_FAIL(SPARK_STATUS_PENDING);
	}
	if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE ) {
		request->terminal_event_kind = SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED; request->terminal_status = SPARK_STATUS_OK;
		return SPARK_STATUS_OK;
	}
	SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED,SPARK_STATUS_OK);
	return SPARK_STATUS_OK;
}

static uint32_t SparkModelBatchStateForWork(uint32_t work_kind) {
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) return(SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL);
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE ) return(SPARK_MODEL_BATCH_REQUEST_READY_DECODE);
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ) return(SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH);
	return(SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE);
}

static uint32_t SparkModelBatchInflightStateForWork(uint32_t work_kind) {
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) return(SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT);
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE ) return(SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT);
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ) return(SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT);
	return(SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT);
}

static void SparkModelBatchInsertCachePoint(SparkModelBatchRequestState *request, uint32_t point) {
	uint32_t index,shift;
	if ( point == 0u || request->cache_point_count >= SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS ) return;
	for (index=0u; index<request->cache_point_count; index++) {
		if ( request->cache_points[index] == point ) return;
		if ( request->cache_points[index] > point ) break;
	}
	for (shift=request->cache_point_count; shift>index; shift--) request->cache_points[shift] = request->cache_points[shift - 1u];
	request->cache_points[index] = point; request->cache_point_count++;
}

static void SparkModelBatchRefreshQueuedPrefix(SparkModelBatchEngine *engine, SparkModelBatchRequestState *request) {
	SparkPrefixCacheLookup lookup;
	SparkStatus status;
	uint32_t aligned,slot = (uint32_t)(request - engine->requests),resume,branch_inserted = 0u;
	if ( request->resident_sequence_slot == SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT && request->first_dispatch_ns == 0u &&
		request->computed_prompt_token_count == request->cache_prefix_token_count && request->cache_prefix_token_count != 0u &&
		engine->adapter_descriptor->cache_checkpoint_token_count != 0u && request->cache_lookup_epoch != engine->cache_publication_epoch &&
		SparkPrefixCacheResumeTokenCount(&engine->prefix_cache,SparkModelBatchRequestTokens(engine,slot),request->cache_prefix_token_count) != request->cache_prefix_token_count ) {
		(void)SparkPrefixCacheReleaseSequence(&engine->prefix_cache,request->sequence_id);
		request->computed_prompt_token_count = 0u; request->cache_prefix_token_count = 0u; request->cache_published_token_count = 0u;
		memset(&request->cache_prefix_identity,0,sizeof(request->cache_prefix_identity)); memset(&request->cache_published_identity,0,sizeof(request->cache_published_identity));
		SparkSha256Initialize(&request->cache_published_digest_context); request->restore_hint_sent = 0u;
	}
	if ( request->computed_prompt_token_count != 0u || request->cache_lookup_epoch == engine->cache_publication_epoch ) return;
	memset(&lookup,0,sizeof(lookup));
	status = SparkPrefixCacheLookupPrompt(&engine->prefix_cache, request->sequence_id,SparkModelBatchRequestTokens(engine,slot), request->prompt_token_count,&lookup);
	if ( status == SPARK_STATUS_OK && lookup.matched_token_count > request->cache_matched_token_count ) request->cache_matched_token_count = lookup.matched_token_count;
	while ( status == SPARK_STATUS_OK && lookup.matched_token_count % engine->cache_block_token_count != 0u &&
		lookup.matched_token_count / engine->cache_block_token_count + 2u > engine->kv_physical_page_capacity ) {
		aligned = lookup.matched_token_count - lookup.matched_token_count % engine->cache_block_token_count; memset(&lookup,0,sizeof(lookup));
		if ( aligned != 0u ) status = SparkPrefixCacheLookupPrompt(&engine->prefix_cache, request->sequence_id,SparkModelBatchRequestTokens(engine,slot),aligned,&lookup);
	}
	if ( status == SPARK_STATUS_OK && engine->adapter_descriptor->cache_checkpoint_token_count != 0u && lookup.matched_token_count != 0u ) {
		resume = SparkPrefixCacheResumeTokenCount(&engine->prefix_cache,SparkModelBatchRequestTokens(engine,slot),lookup.matched_token_count);
		if ( resume != lookup.matched_token_count ) {
			uint32_t branch = lookup.matched_token_count / engine->cache_block_token_count * engine->cache_block_token_count;
			if ( request->stale_prefix_recompute_count == 0u && lookup.matched_token_count + 1u < request->prompt_token_count &&
				branch > resume && branch + 1u < request->prompt_token_count && branch % engine->adapter_descriptor->cache_checkpoint_token_count != 0u ) {
				SparkModelBatchInsertCachePoint(request,branch); branch_inserted = 1u;
			}
			status = SparkPrefixCacheReleaseSequence(&engine->prefix_cache,request->sequence_id); memset(&lookup,0,sizeof(lookup));
			if ( status == SPARK_STATUS_OK && resume != 0u )
				status = SparkPrefixCacheLookupPrompt(&engine->prefix_cache, request->sequence_id,SparkModelBatchRequestTokens(engine,slot),resume + 1u,&lookup);
			if ( status == SPARK_STATUS_OK && lookup.matched_token_count != resume ) {
				status = SparkPrefixCacheReleaseSequence(&engine->prefix_cache,request->sequence_id); memset(&lookup,0,sizeof(lookup));
			}
		}
	}
	if ( status == SPARK_STATUS_OK ) {
		SparkModelBatchApplyPrefixLookup(engine,request, SparkModelBatchRequestTokens(engine,slot),&lookup);
		if ( branch_inserted == 0u && request->cache_point_min_advance != 0u && request->cache_prefix_token_count != 0u ) {
			uint32_t kept = 0u;
			for (uint32_t point=0u; point<request->cache_point_count; point++)
				if ( request->cache_points[point] > request->cache_prefix_token_count &&
					request->cache_points[point] - request->cache_prefix_token_count >= request->cache_point_min_advance )
					request->cache_points[kept++] = request->cache_points[point];
			request->cache_point_count = kept; request->cache_point_min_advance = 0u;
		}
		if ( request->cache_prefix_token_count != 0u && request->restore_hint_sent == 0u ) {
			request->restore_hint_sent = 1u; engine->restore_hint_count++;
			if ( SparkModelPipelineClientCacheHint(engine->pipeline,&request->cache_prefix_identity,request->cache_prefix_token_count) != SPARK_STATUS_OK )
				engine->restore_hint_dropped_count++;
		}
	} else
		SparkModelBatchFailRequest(engine,request,status);
}

static uint32_t SparkModelBatchPromptCheckpoint(const SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request) {
	uint32_t checkpoint;
	if ( engine->adapter_descriptor->cache_checkpoint_token_count == 0u || request->prompt_token_count < 2u ||
		request->prompt_token_count - 1u < engine->cache_block_token_count ) return(0u);
		checkpoint = request->prompt_token_count - 1u;
	if ( request->cache_prefix_token_count != 0u && checkpoint > request->cache_prefix_token_count &&
		checkpoint - request->cache_prefix_token_count < SPARK_MODEL_BATCH_WARM_PROMPT_CHECKPOINT_BLOCKS * engine->cache_block_token_count ) return(0u);
	return(checkpoint);
}

static uint32_t SparkModelBatchNextCachePoint(const SparkModelBatchRequestState *request,uint32_t after) {
	for (uint32_t point=0u; point<request->cache_point_count; point++)
		if ( request->cache_points[point] > after ) return(request->cache_points[point]);
	return(0u);
}

static uint32_t SparkModelBatchIsCachePoint(const SparkModelBatchRequestState *request,uint32_t token_count) {
	for (uint32_t point=0u; point<request->cache_point_count; point++)
		if ( request->cache_points[point] == token_count ) return(1u);
	return(0u);
}

static uint32_t SparkModelBatchPublishKeepsState(const SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t publish_token_count, uint32_t work_kind) {
	uint32_t checkpoint = engine->adapter_descriptor->cache_checkpoint_token_count;
	if ( checkpoint == 0u || publish_token_count % checkpoint == 0u ) return(1u);
	return(work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL &&
		(publish_token_count == SparkModelBatchPromptCheckpoint(engine,request) || SparkModelBatchIsCachePoint(request,publish_token_count) != 0u) ? 1u : 0u);
}

static uint32_t SparkModelBatchDeferring(const SparkModelBatchRequestState *request) {
	return(request->defer_end > request->computed_prompt_token_count ? 1u : 0u);
}

static uint32_t SparkModelBatchHasActiveDecode(const SparkModelBatchEngine *engine) {
	uint32_t index,state;
	if ( engine->decode_barrier_closed != 0u )
		return(0u);
	for (index=0u; index<engine->request_capacity; index++) {
		state = engine->requests[index].state;
		if ( state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE ||
			state == SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT ||
			state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH ||
			state == SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT )
			return(1u);
	}
	return(0u);
}

static uint32_t SparkModelBatchEffectivePrefillRows(const SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request) {
	if ( (request == 0 || SparkModelBatchDeferring(request) == 0u) &&
		SparkModelBatchHasActiveDecode(engine) != 0u )
		return(engine->max_concurrent_prefill_rows);
	return(engine->max_prefill_rows);
}

static uint32_t SparkModelBatchPrefillSpan(const SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request) {
	uint32_t block_remaining,limit,max_rows,remaining,span;
	remaining = request->prompt_token_count - request->computed_prompt_token_count;
	block_remaining = engine->cache_block_token_count -
		(request->computed_prompt_token_count % engine->cache_block_token_count);
	max_rows = SparkModelBatchEffectivePrefillRows(engine,request);
	limit = request->prefill_span_limit != 0u && request->prefill_span_limit < max_rows ? request->prefill_span_limit : max_rows;
	span = block_remaining;
	if ( limit > block_remaining ) span += (limit - block_remaining) / engine->cache_block_token_count * engine->cache_block_token_count;
	span = remaining < span ? remaining : span;
	if ( engine->adapter_descriptor->cache_checkpoint_token_count != 0u ) {
		uint32_t computed = request->computed_prompt_token_count,checkpoint = engine->adapter_descriptor->cache_checkpoint_token_count;
		uint32_t prompt_checkpoint = SparkModelBatchPromptCheckpoint(engine,request),next = (computed / checkpoint + 1u) * checkpoint;
		uint32_t declared = SparkModelBatchNextCachePoint(request,computed);
		if ( prompt_checkpoint > computed && prompt_checkpoint < computed + span ) span = prompt_checkpoint - computed;
		if ( declared != 0u && declared < computed + span ) span = declared - computed;
		if ( next < computed + span ) span = next - computed;
	}
	if ( SparkModelBatchDeferring(request) != 0u && span > request->defer_end - request->computed_prompt_token_count )
		span = request->defer_end - request->computed_prompt_token_count;
	return(span);
}

static uint32_t SparkModelBatchCanonicalPrefillSpan(const SparkModelBatchEngine *engine,const SparkModelBatchRequestState *request) {
	uint32_t span;
	span = SparkModelBatchPrefillSpan(engine,request);
	return(span < engine->max_prefill_rows ? span : engine->max_prefill_rows);
}

static uint32_t SparkModelBatchRequestContextTokenCount(const SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t work_kind, uint32_t prefill_count) {
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL )
		return(request->computed_prompt_token_count + (prefill_count != 0u ? prefill_count : SparkModelBatchCanonicalPrefillSpan(engine,request)));
	return(request->prompt_token_count + request->generated_token_count - (work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ? 1u : 0u));
}

static uint32_t SparkModelBatchCacheDemandAdditional(SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t context_token_count, uint32_t insert) {
	uint32_t additional,block_tokens,index,pages,shared,*blocks;
	block_tokens = engine->cache_block_token_count;
	if ( block_tokens == 0u ) return(UINT32_MAX);
	pages = context_token_count / block_tokens + (context_token_count % block_tokens != 0u);
	shared = request->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ? request->reserved_shared_block_count : 0u;
	if ( shared > pages ) return(UINT32_MAX);
	additional = pages - shared; blocks = shared != 0u ? SparkModelBatchReservedBlocks(engine,request->resident_sequence_slot) : 0;
	for (index=0u; index<shared; index++)
		if ( engine->demand_block_marks[blocks[index]] != engine->demand_block_epoch ) {
			additional++;
			if ( insert != 0u ) engine->demand_block_marks[blocks[index]] = engine->demand_block_epoch;
		}
	return(additional);
}

static uint32_t SparkModelBatchCacheDemandTryAdd(SparkModelBatchEngine *engine, SparkModelBatchCacheDemand *demand, const SparkModelBatchRequestState *request,
	uint32_t context_token_count, uint32_t page_capacity) {
	uint32_t additional,committed;
	additional = SparkModelBatchCacheDemandAdditional(engine,request, context_token_count,0u);
	if ( additional == UINT32_MAX || SparkModelBatchSchedulerCacheDemandFits(page_capacity, demand->page_count,additional) == 0u ) return(0u);
	committed = SparkModelBatchCacheDemandAdditional(engine,request, context_token_count,1u);
	if ( committed != additional ) return(0u);
	demand->page_count += additional;
	return(1u);
}

static uint32_t SparkModelBatchBuildInflightCacheDemand(SparkModelBatchEngine *engine, SparkModelBatchCacheDemand *demand) {
	SparkModelBatchRequestState *request;
	SparkModelBatchSubmissionState *submission;
	uint32_t context,index,lane,*prefill_counts,*request_slots;
	memset(demand,0,sizeof(*demand));
	for (index=0u; index<engine->submission_capacity; index++) {
		submission = &engine->submissions[index];
		if ( submission->active == 0u || submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE ) continue;
		request_slots = SparkModelBatchSubmissionRequestSlots(engine,submission); prefill_counts = SparkModelBatchSubmissionPrefillCounts(engine,submission);
		for (lane=0u; lane<submission->lane_count; lane++) {
			request = &engine->requests[request_slots[lane]]; context = SparkModelBatchRequestContextTokenCount(engine,request, submission->work_kind,prefill_counts[lane]);
			if ( SparkModelBatchCacheDemandTryAdd(engine,demand,request,context, UINT32_MAX) == 0u ) return(0u);
		}
	}
	return(1u);
}

static void SparkModelBatchRefreshInflightKvPageCount(SparkModelBatchEngine *engine) {
	SparkModelBatchCacheDemand demand;
	if ( engine->kv_physical_page_capacity == 0u ) { engine->inflight_kv_page_count = 0u; return; }
	SparkModelBatchBeginCacheDemand(engine);
	engine->inflight_kv_page_count = SparkModelBatchBuildInflightCacheDemand(engine,&demand) != 0u ? demand.page_count : UINT32_MAX;
}

static uint32_t SparkModelBatchMaximumLaneCount(const SparkModelBatchEngine *engine, uint32_t work_kind) {
	uint32_t maximum;
	maximum = engine->max_active_sequence_count;
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && maximum > engine->max_prefill_rows ) maximum = engine->max_prefill_rows;
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE || engine->kv_physical_page_capacity == 0u ) return(maximum);
	return(SparkModelBatchSchedulerPlanCacheBoundLaneCount(maximum, engine->kv_physical_page_capacity,engine->inflight_kv_page_count));
}

static void SparkModelBatchCountDispatchableRequests(SparkModelBatchEngine *engine, uint32_t queued_by_kind[5]) {
	const SparkModelBatchRequestState *request;
	uint32_t index,unbound_prefill,unbound_background,background_room,prefill_yields,decode_yields;
	memset(queued_by_kind,0,5u * sizeof(queued_by_kind[0])); unbound_prefill = 0u; unbound_background = 0u;
	prefill_yields = SparkModelBatchBackgroundYields(engine,SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	decode_yields = SparkModelBatchBackgroundYields(engine,SPARK_MODEL_SERVING_WORK_KIND_DECODE);
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		request = &engine->requests[index];
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL ) {
			if ( SparkModelBatchInteractive(request) == 0u && prefill_yields != 0u ) continue;
			if ( request->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ) queued_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL]++;
			else if ( SparkModelBatchInteractive(request) != 0u )
				unbound_prefill++;
			else
				unbound_background++;
		} else if ( request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE ) {
			if ( SparkModelBatchInteractive(request) != 0u || decode_yields == 0u ) queued_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE]++;
		} else if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE )
			queued_by_kind[SPARK_MODEL_SERVING_WORK_KIND_RELEASE]++;
		else if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH )
			queued_by_kind[SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH]++;
	}
	background_room = SparkModelBatchBackgroundRoom(engine); unbound_prefill += unbound_background < background_room ? unbound_background : background_room;
	queued_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] += unbound_prefill < engine->free_resident_slot_count ? unbound_prefill : engine->free_resident_slot_count;
}

static void SparkModelBatchCountInflightSubmissions(const SparkModelBatchEngine *engine, uint32_t inflight_by_kind[5]) {
	uint32_t index,kind;
	memset(inflight_by_kind,0,5u * sizeof(inflight_by_kind[0]));
	for (index=0u; index<engine->submission_capacity; index++) {
		kind = engine->submissions[index].work_kind;
		if ( engine->submissions[index].active != 0u && engine->submissions[index].submission_id != 0u && kind >= SPARK_MODEL_SERVING_WORK_KIND_PREFILL && kind <= SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH )
			inflight_by_kind[kind]++;
	}
}

static uint32_t SparkModelBatchRequestIsIsolated(const SparkModelBatchRequestState *request,uint32_t work_kind) {
	return(work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && ((request->prefix_isolated != 0u && SparkModelBatchRequestCarriesPrefix(request) != 0u) ||
		SparkModelBatchDeferring(request) != 0u) ? 1u : 0u);
}

static uint32_t SparkModelBatchDeferHolds(SparkModelBatchEngine *engine,uint32_t slot) {
	const SparkModelBatchRequestState *holder;
	if ( engine->deferring_slot == UINT32_MAX ) return(0u);
	holder = &engine->requests[engine->deferring_slot];
	if ( holder->generation != engine->deferring_generation ||
		(holder->state != SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL && holder->state != SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT) ) { engine->deferring_slot = UINT32_MAX;
		return(0u);
	}
	return(slot != engine->deferring_slot ? 1u : 0u);
}

static void SparkModelBatchDecideDefer(SparkModelBatchEngine *engine,SparkModelBatchRequestState *request,uint32_t slot) {
	uint32_t remaining,end;
	if ( request->defer_decided != 0u || engine->streamed_min_tokens == 0u || SparkModelBatchInteractive(request) == 0u ) return;
	request->defer_decided = 1u; remaining = request->prompt_token_count - request->computed_prompt_token_count;
	if ( remaining < engine->streamed_min_tokens ) return;
	end = SparkModelBatchPromptCheckpoint(engine,request) != 0u ? SparkModelBatchPromptCheckpoint(engine,request) - 1u : request->prompt_token_count - 1u;
	if ( request->cache_point_count != 0u ) {
		uint32_t declared = SparkModelBatchNextCachePoint(request,request->computed_prompt_token_count);
		if ( declared != 0u && declared - 1u < end ) end = declared - 1u;
	}
	if ( end <= request->computed_prompt_token_count ) return;
	request->defer_end = end; engine->deferring_slot = slot; engine->deferring_generation = request->generation;
	fprintf(stderr,"batch_streamed_prefill request=%llu positions %u..%u of %u go to the streamed prefill, the rest as waves\n",
		(unsigned long long)request->request_id,request->computed_prompt_token_count,request->defer_end,request->prompt_token_count);
}

static uint32_t SparkModelBatchLogprobStride(const SparkModelBatchEngine *engine, uint32_t selected) {
	uint32_t lane,stride = 0u;
	for (lane=0u; lane<selected; lane++)
		if ( engine->requests[engine->scratch_request_slots[lane]].sampling.logprobs > stride )
			stride = engine->requests[engine->scratch_request_slots[lane]].sampling.logprobs;
	return(stride);
}

static uint32_t SparkModelBatchNeedsSingleStep(const SparkModelBatchEngine *engine, uint32_t selected) {
	uint32_t lane;
	for (lane=0u; lane<selected; lane++)
		if ( engine->requests[engine->scratch_request_slots[lane]].sampling.logprobs != 0u ) return(1u);
	return(0u);
}

static uint32_t SparkModelBatchSelectRequestPass(SparkModelBatchEngine *engine,
	SparkModelBatchCacheDemand *cache_demand, uint32_t state, uint32_t work_kind, uint32_t lane_limit,
	uint32_t selection, uint32_t interactive, uint32_t maximum_priority, uint32_t selected, uint32_t *prefill_span_budget) {
	SparkModelBatchRequestState *request;
	uint64_t now_ns;
	uint32_t aged,context,index,resident_bound,slot,stride;
	now_ns = SparkMonotonicNs(); stride = SparkModelBatchLogprobStride(engine,selected);
	for (index=0u; index<engine->scratch_request_order_count && selected<lane_limit; index++) {
		slot = engine->scratch_request_order[index]; request = &engine->requests[slot];
		if ( request->state != state || SparkModelBatchInteractive(request) != interactive ) continue;
		if ( SparkModelBatchDeferHolds(engine,slot) != 0u ) {
			if ( now_ns != 0u && (engine->next_progress_ns == 0u || engine->next_progress_ns > now_ns + SPARK_MODEL_BATCH_DEFER_POLL_NS) )
				engine->next_progress_ns = now_ns + SPARK_MODEL_BATCH_DEFER_POLL_NS;
			continue;
		}
		if ( request->busy_retry_not_before_ns != 0u && now_ns != 0u && now_ns < request->busy_retry_not_before_ns ) {
			if ( engine->next_progress_ns == 0u || request->busy_retry_not_before_ns < engine->next_progress_ns )
				engine->next_progress_ns = request->busy_retry_not_before_ns;
			continue;
		}
		aged = request->scheduling_bypass_count >= engine->submission_capacity;
		if ( (selection == SPARK_MODEL_BATCH_SELECT_AGED && aged == 0u) || (selection == SPARK_MODEL_BATCH_SELECT_PRIORITY && (aged != 0u || request->priority != maximum_priority)) || (selection == SPARK_MODEL_BATCH_SELECT_FILL && (aged != 0u || request->priority == maximum_priority)) )
			continue;
		if ( selected != 0u && SparkModelBatchRequestIsIsolated(&engine->requests[engine->scratch_request_slots[0]],work_kind) != 0u ) break;
		if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) SparkModelBatchRefreshQueuedPrefix(engine,request);
		if ( request->state != state ) continue;
		if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && selected == 0u ) SparkModelBatchDecideDefer(engine,request,slot);
		if ( selected != 0u && SparkModelBatchRequestIsIsolated(request,work_kind) != 0u ) continue;
		if ( prefill_span_budget != 0 && SparkModelBatchCanonicalPrefillSpan(engine,request) > *prefill_span_budget ) continue;
		if ( prefill_span_budget != 0 && selected != 0u &&
			engine->active_prefill_budget - *prefill_span_budget + SparkModelBatchCanonicalPrefillSpan(engine,request) > engine->max_shared_prefill_rows ) continue;
		if ( (uint64_t)(selected + 1u) * (request->sampling.logprobs > stride ? request->sampling.logprobs : stride) > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES )
			continue;
		resident_bound = request->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ? 1u : 0u;
		if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && SparkModelBatchBindResidentSlot(engine,request) == 0u ) continue;
		if ( cache_demand != 0 ) {
			context = SparkModelBatchRequestContextTokenCount(engine,request, work_kind,0u);
			if ( SparkModelBatchCacheDemandTryAdd(engine,cache_demand,request, context,engine->kv_physical_page_capacity) == 0u ) {
				if ( resident_bound == 0u ) SparkModelBatchReleaseResidentSlot(engine,request);
				continue;
			}
		}
		engine->scratch_request_slots[selected++] = slot;
		if ( request->sampling.logprobs > stride ) stride = request->sampling.logprobs;
		if ( prefill_span_budget != 0 ) {
			*prefill_span_budget -= SparkModelBatchCanonicalPrefillSpan(engine,request);
			if ( *prefill_span_budget == 0u ) break;
		}
	}
	return(selected);
}

static void SparkModelBatchUpdateRequestAges(SparkModelBatchEngine *engine, uint32_t state, uint32_t selected) {
	uint32_t index,lane;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u))
		if ( engine->requests[index].state == state && engine->requests[index].scheduling_bypass_count != UINT32_MAX ) engine->requests[index].scheduling_bypass_count++;
	for (lane=0u; lane<selected; lane++) engine->requests[engine->scratch_request_slots[lane]].scheduling_bypass_count = 0u;
}

static uint64_t SparkModelBatchDeadlineKey(const SparkModelBatchRequestState *request) {
	return(request->deadline_ns != 0u ? request->deadline_ns : UINT64_MAX);
}

static void SparkModelBatchStableMergeSortByDeadline(const SparkModelBatchEngine *engine, uint32_t *order, uint32_t count) {
	uint32_t stack_buf[256];
	uint32_t *aux = count <= 256u ? stack_buf : (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
	uint32_t *src = order, *dst = aux, width;
	if ( aux == 0 ) {
		for (uint32_t i = 1u; i < count; i++) {
			const uint32_t slot = order[i];
			const uint64_t key = SparkModelBatchDeadlineKey(&engine->requests[slot]);
			uint32_t cursor = i;
			while ( cursor != 0u && SparkModelBatchDeadlineKey(&engine->requests[order[cursor - 1u]]) > key ) {
				order[cursor] = order[cursor - 1u];
				cursor--;
			}
			order[cursor] = slot;
		}
		return;
	}
	for (width = 1u; width < count; width <<= 1u) {
		for (uint32_t left = 0u; left < count; left += width << 1u) {
			const uint32_t mid = left + width < count ? left + width : count;
			const uint32_t right = left + (width << 1u) < count ? left + (width << 1u) : count;
			uint32_t a = left, b = mid, out = left;
			while ( a < mid && b < right ) {
				if ( SparkModelBatchDeadlineKey(&engine->requests[src[a]]) <= SparkModelBatchDeadlineKey(&engine->requests[src[b]]) )
					dst[out++] = src[a++];
				else
					dst[out++] = src[b++];
			}
			while ( a < mid ) dst[out++] = src[a++];
			while ( b < right ) dst[out++] = src[b++];
		}
		{
			uint32_t *swap = src;
			src = dst;
			dst = swap;
		}
	}
	if ( src != order )
		memcpy(order,src,(size_t)count * sizeof(uint32_t));
	if ( aux != stack_buf )
		free(aux);
}

static void SparkModelBatchOrderRequests(SparkModelBatchEngine *engine, uint32_t state) {
	uint32_t pass,slot,end,count = 0u,out_of_order = 0u;
	uint64_t prev_key = 0u;
	for (pass=0u; pass<2u; pass++) {
		end = pass == 0u ? engine->request_capacity : engine->next_request_scan;
		for (slot=SparkModelBatchNextLive(engine,pass == 0u ? engine->next_request_scan : 0u); slot<end; slot=SparkModelBatchNextLive(engine,slot + 1u)) {
			uint64_t key;
			if ( engine->requests[slot].state != state ) continue;
			key = SparkModelBatchDeadlineKey(&engine->requests[slot]);
			if ( count != 0u && key < prev_key ) out_of_order = 1u;
			prev_key = key;
			engine->scratch_request_order[count++] = slot;
		}
	}
	if ( out_of_order != 0u )
		SparkModelBatchStableMergeSortByDeadline(engine,engine->scratch_request_order,count);
	engine->scratch_request_order_count = count;
}

static uint32_t SparkModelBatchSelectClass(SparkModelBatchEngine *engine,
	SparkModelBatchCacheDemand *cache_demand, uint32_t state, uint32_t work_kind, uint32_t lane_limit,
	uint32_t interactive, uint32_t selected, uint32_t *prefill_span_budget) {
	const SparkModelBatchRequestState *request;
	uint32_t index,maximum_priority = 0u;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		request = &engine->requests[index];
		if ( request->state == state && SparkModelBatchInteractive(request) == interactive &&
			request->scheduling_bypass_count < engine->submission_capacity && request->priority > maximum_priority ) maximum_priority = request->priority;
	}
	selected = SparkModelBatchSelectRequestPass(engine,cache_demand,state,work_kind,lane_limit,SPARK_MODEL_BATCH_SELECT_AGED,interactive,maximum_priority,selected,prefill_span_budget);
	selected = SparkModelBatchSelectRequestPass(engine,cache_demand,state,work_kind,lane_limit,SPARK_MODEL_BATCH_SELECT_PRIORITY,interactive,maximum_priority,selected,prefill_span_budget);
	return(SparkModelBatchSelectRequestPass(engine,cache_demand,state,work_kind,lane_limit,SPARK_MODEL_BATCH_SELECT_FILL,interactive,maximum_priority,selected,prefill_span_budget));
}

static uint32_t SparkModelBatchSelectRequests(SparkModelBatchEngine *engine, uint32_t work_kind) {
	SparkModelBatchCacheDemand cache_demand;
	SparkModelBatchCacheDemand *cache_demand_pointer;
	uint32_t inflight_by_kind[5],lane_limit,maximum_by_kind[5],queued_by_kind[5],selected,state, prefill_span_budget;
	state = SparkModelBatchStateForWork(work_kind); SparkModelBatchCountDispatchableRequests(engine,queued_by_kind);
	SparkModelBatchCountInflightSubmissions(engine,inflight_by_kind);
	if ( queued_by_kind[work_kind] == 0u || engine->inflight_submission_count >= SparkModelBatchDispatchCapacity(engine) ) return(0u);
	cache_demand_pointer = 0;
	if ( work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE && engine->kv_physical_page_capacity != 0u ) {
		SparkModelBatchBeginCacheDemand(engine);
		if ( SparkModelBatchBuildInflightCacheDemand(engine,&cache_demand) == 0u ) return(0u);
		cache_demand_pointer = &cache_demand;
	}
	memset(maximum_by_kind,0,sizeof(maximum_by_kind));
	maximum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] = SparkModelBatchMaximumLaneCount(engine,SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	maximum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = SparkModelBatchMaximumLaneCount(engine,SPARK_MODEL_SERVING_WORK_KIND_DECODE);
	maximum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_RELEASE] = SparkModelBatchMaximumLaneCount(engine,SPARK_MODEL_SERVING_WORK_KIND_RELEASE);
	maximum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH] = SparkModelBatchMaximumLaneCount(engine,SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH);
	lane_limit = SparkModelBatchSchedulerPlanMixedLaneCount(queued_by_kind,maximum_by_kind,inflight_by_kind,work_kind,SparkModelBatchDispatchCapacity(engine));
	prefill_span_budget = SparkModelBatchEffectivePrefillRows(engine,0);
	engine->active_prefill_budget = prefill_span_budget;
	SparkModelBatchOrderRequests(engine,state);
	selected = SparkModelBatchSelectClass(engine,cache_demand_pointer,state,work_kind,lane_limit,1u,0u,
		work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ? &prefill_span_budget : 0);
		if ( SparkModelBatchBackgroundYields(engine,work_kind) == 0u )
		selected = SparkModelBatchSelectClass(engine,cache_demand_pointer,state,work_kind,lane_limit,0u,selected,
			work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ? &prefill_span_budget : 0);
			engine->selection_pending = 1u; engine->selection_state = state;
	engine->selection_count = selected; engine->selected_kv_page_count = cache_demand_pointer != 0 ? cache_demand.page_count : engine->inflight_kv_page_count;
	return(selected);
}

static void SparkModelBatchCommitSelection(SparkModelBatchEngine *engine) {
	if ( engine->selection_pending == 0u ) return;
	engine->selection_pending = 0u; SparkModelBatchUpdateRequestAges(engine,engine->selection_state,engine->selection_count);
	if ( engine->selection_count != 0u ) engine->next_request_scan = (engine->scratch_request_slots[engine->selection_count - 1u] + 1u) % engine->request_capacity;
}

static uint32_t SparkModelBatchAssignPrefillCounts(SparkModelBatchEngine *engine,uint32_t lane_count) {
	uint32_t lane,total;
	total = 0u;
	for (lane=0u; lane<lane_count; lane++) {
		engine->scratch_prefill_counts[lane] = SparkModelBatchCanonicalPrefillSpan(engine,&engine->requests[engine->scratch_request_slots[lane]]);
		total += engine->scratch_prefill_counts[lane];
	}
	return(total);
}

static void SparkModelBatchInitializeSubmission(SparkModelBatchEngine *engine, SparkModelServingSubmission *submission, uint32_t work_kind, uint32_t lane_count) {
	memset(submission,0,sizeof(*submission)); submission->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission->descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES; submission->work_kind = work_kind; submission->submission_id = engine->next_submission_id;
	submission->request_id = engine->next_submission_id; submission->sequence_id = engine->next_submission_id;
	submission->control_generation = SparkModelPipelineClientControlGeneration(engine->pipeline); submission->transaction_id = engine->next_submission_id;
	submission->dispatch_generation = engine->next_submission_id; submission->request_generation = 1u; submission->step_generation = engine->next_submission_id;
	submission->residency.word0 = engine->next_submission_id; submission->residency.word1 = engine->next_submission_id ^ UINT64_C(0x535041524b504950);
	submission->residency.generation = engine->next_submission_id; submission->residency.owner = 1u; submission->active_sequence_count = lane_count;
	submission->lane_count = lane_count; submission->lanes = engine->scratch_lanes; engine->scratch_block_identity_count = 0u;
	submission->tokens_per_sequence = work_kind >= SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 0u : 1u;
}

static void SparkModelBatchDigestFrame(SparkSha256Context *context,const uint32_t *tokens,uint32_t position,const uint32_t *drafts,uint32_t first,uint32_t end) {
	if ( first <= position && first < end ) {
		const uint32_t committed_end = end < position + 1u ? end : position + 1u;
		SparkModelBatchDigestTokens(context,&tokens[first],committed_end - first); first = committed_end;
	}
	if ( first < end ) SparkModelBatchDigestTokens(context,&drafts[first - position - 1u],end - first);
}

static void SparkModelBatchVerifyIdentities(SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t request_slot, SparkModelServingLane *lane) {
	SparkSha256Context context = request->cache_published_digest_context;
	const uint32_t *tokens = SparkModelBatchRequestTokens(engine,request_slot);
	const uint32_t block = engine->cache_block_token_count,position = (uint32_t)lane->sequence_position;
	const uint32_t trunk_end = request->draft_tree != 0u ? position + 1u + request->draft_trunk_rows : lane->context_token_count;
	uint32_t digested = request->cache_published_token_count,boundary;
	for (boundary=(position / block + 1u) * block; boundary<=lane->context_token_count; boundary+=block) {
		const uint32_t end = boundary < trunk_end ? boundary : trunk_end;
		if ( end > digested ) { SparkModelBatchDigestFrame(&context,tokens,position,request->draft_tokens,digested,end); digested = end; }
		if ( boundary > trunk_end ) SparkModelBatchDigestTokens(&context,&boundary,1u);
		SparkModelBatchFinalizeIdentity(&context,&engine->scratch_block_identities[engine->scratch_block_identity_count++]); lane->cache_block_identity_count++;
	}
}

static uint32_t SparkModelBatchStateTarget(const SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t context_token_count, uint32_t work_kind) {
	uint32_t checkpoint = engine->adapter_descriptor->cache_checkpoint_token_count,target = request->prompt_token_count,next,prompt;
	if ( work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL || context_token_count >= target ) return(context_token_count);
	if ( checkpoint != 0u ) { next = (context_token_count + checkpoint - 1u) / checkpoint * checkpoint; target = next < target ? next : target; }
	prompt = SparkModelBatchPromptCheckpoint(engine,request);
	if ( prompt >= context_token_count && prompt < target ) target = prompt;
	next = context_token_count != 0u ? SparkModelBatchNextCachePoint(request,context_token_count - 1u) : SparkModelBatchNextCachePoint(request,0u);
	if ( next != 0u && next < target ) target = next;
	return(target);
}

static void SparkModelBatchInitializeLane(SparkModelBatchEngine *engine, SparkModelServingLane *lane, uint32_t request_slot,
	uint64_t sequence_position, uint32_t context_token_count, uint32_t input_token_id, uint32_t flags, uint32_t work_kind) {
	SparkModelBatchRequestState *request;
	SparkSha256Context publish_context;
	uint32_t publish_token_count,digested,boundary, *tokens;
	request = &engine->requests[request_slot]; memset(lane,0,sizeof(*lane)); lane->request_id = request->request_id; lane->request_generation = request->generation;
	lane->step_generation = engine->next_submission_id; lane->sequence_id = request->sequence_id; lane->sequence_position = sequence_position;
	lane->resident_sequence_slot = request->resident_sequence_slot; lane->context_token_count = context_token_count;
	lane->state_target_token_count = SparkModelBatchStateTarget(engine,request,context_token_count,work_kind); lane->input_token_id = input_token_id;
	lane->flags = flags; lane->cache_block_identity_first = engine->scratch_block_identity_count;
	if ( SparkModelServingWorkKindUsesRows(work_kind) != 0u ) lane->sampling = request->sampling;
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE ) return;
	if ( SparkModelBatchRequestCarriesPrefix(request) != 0u ) {
		lane->flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX; lane->cache_prefix_token_count = request->cache_prefix_token_count;
		lane->cache_prefix_identity = request->cache_prefix_identity;
	}
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && (context_token_count > sequence_position + 1u || engine->building_verify_frame != 0u) ) {
		SparkModelBatchVerifyIdentities(engine,request,request_slot,lane);
		return;
	}
	if ( work_kind != SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH && context_token_count % engine->cache_block_token_count != 0u &&
		!(work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && (context_token_count == request->prompt_token_count ||
			context_token_count == SparkModelBatchPromptCheckpoint(engine,request) ||
			SparkModelBatchIsCachePoint(request,context_token_count) != 0u || context_token_count == request->defer_end)) &&
		!(work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && request->generated_token_count + 1u == request->output_token_budget) ) return;
	publish_token_count = context_token_count;
	if ( publish_token_count <= request->cache_published_token_count ) return;
	publish_context = request->cache_published_digest_context; tokens = SparkModelBatchRequestTokens(engine,request_slot);
	digested = request->cache_published_token_count;
	for (boundary=((uint32_t)sequence_position / engine->cache_block_token_count + 1u) * engine->cache_block_token_count; boundary<publish_token_count; boundary+=engine->cache_block_token_count) {
		SparkModelBatchDigestTokens(&publish_context,&tokens[digested],boundary - digested); digested = boundary;
		SparkModelBatchFinalizeIdentity(&publish_context,&engine->scratch_block_identities[engine->scratch_block_identity_count++]); lane->cache_block_identity_count++;
	}
	SparkModelBatchDigestTokens(&publish_context,&tokens[digested],publish_token_count - digested); lane->flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	if ( SparkModelBatchPublishKeepsState(engine,request,publish_token_count,work_kind) == 0u ||
		(work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && sequence_position < request->defer_end) ) lane->flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS |
			(work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL ? SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED : 0u);
	lane->cache_publish_token_count = publish_token_count; SparkModelBatchFinalizeIdentity(&publish_context,&lane->cache_publish_identity);
}

static void SparkModelBatchBuildPrefillRows(SparkModelBatchEngine *engine, SparkModelServingSubmission *submission, uint32_t lane_count) {
	uint32_t lane,row,source,slot,wave,maximum;
	maximum = 0u;
	for (lane=0u; lane<lane_count; lane++) {
		SparkModelBatchRequestState *request;
		uint32_t *tokens;
		slot = engine->scratch_request_slots[lane]; request = &engine->requests[slot]; tokens = SparkModelBatchRequestTokens(engine,slot);
		SparkModelBatchInitializeLane(engine,&engine->scratch_lanes[lane],slot,request->computed_prompt_token_count,request->computed_prompt_token_count + engine->scratch_prefill_counts[lane],tokens[request->computed_prompt_token_count],request->computed_prompt_token_count + engine->scratch_prefill_counts[lane] == request->prompt_token_count ? SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN : 0u,SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
		if ( engine->scratch_prefill_counts[lane] > maximum ) maximum = engine->scratch_prefill_counts[lane];
	}
	row = 0u;
	for (lane=0u; lane<lane_count; lane++)
		for (wave=0u;
		wave<engine->scratch_prefill_counts[lane]; wave++) {
			SparkModelBatchRequestState *request;
			uint32_t *tokens;
			slot = engine->scratch_request_slots[lane]; request = &engine->requests[slot]; tokens = SparkModelBatchRequestTokens(engine,slot);
			source = request->computed_prompt_token_count + wave; engine->scratch_token_ids[row] = tokens[source]; engine->scratch_row_lane_indices[row] = lane;
			engine->scratch_row_positions[row] = source; engine->scratch_row_sequence_ids[row] = request->sequence_id; row++;
		}
	submission->row_count = row; submission->token_count = row; submission->new_token_count = row;
}

typedef struct SparkModelBatchPlan {
	uint32_t lanes, draftable_lanes, base_rows, context, allow_model_drafts;
	float base_tokens, base_wait_ns, wave_wait_ns, cost_cap_ns;
} SparkModelBatchPlan;

static float SparkModelBatchPlanFrameCost(const SparkModelBatchEngine *engine,const SparkModelBatchPlan *plan,uint32_t rows,uint32_t context,float token_ns,float wait_ns) {
	const float cost = SparkSpeculationFrameBatchCost(&engine->frame_model,plan->lanes,plan->base_rows + rows,context);
	return((cost > token_ns ? cost : token_ns) + wait_ns);
}

static uint32_t SparkModelBatchPlanOverCap(const SparkModelBatchEngine *engine,const SparkModelBatchPlan *plan,uint32_t rows,uint32_t context) {
	return(plan->cost_cap_ns != 0.0f && SparkSpeculationFrameBatchCost(&engine->frame_model,plan->lanes,plan->base_rows + rows,context) > plan->cost_cap_ns ? 1u : 0u);
}

static uint32_t SparkModelBatchPlanLimits(const SparkModelBatchEngine *engine,uint32_t lane_count,uint32_t *rows_left,uint32_t *draft_limit) {
	const uint32_t rows = engine->scratch_row_capacity < engine->adapter_descriptor->max_verify_row_count ? engine->scratch_row_capacity :
		engine->adapter_descriptor->max_verify_row_count;
	if ( rows <= lane_count ) return(0u);
	*rows_left = rows - lane_count;
	*draft_limit = SparkModelServingAdapterCompletionTokenCapacity(engine->adapter_descriptor) / lane_count - 1u;
	if ( engine->adapter_descriptor->max_speculative_token_count < *draft_limit )
		*draft_limit = engine->adapter_descriptor->max_speculative_token_count;
	return(1u);
}

static uint32_t SparkModelBatchExtendModelDraft(SparkModelBatchEngine *engine,
	const SparkModelBatchPlan *plan, SparkModelBatchRequestState *request, const uint32_t *tokens, uint32_t position,
	uint32_t drafts, uint32_t limit, float all_accepted, float wait_ns) {
	SparkSpeculationLookupMatch match;
	const SparkSpeculationHazard *engine_hazard,*request_hazard;
	const uint32_t context = position + 1u > plan->context ? position + 1u : plan->context;
	const float token_ns = SparkSpeculationFrameTokenCost(&engine->frame_model,context);
	const uint32_t sampled = request->sampling.inverse_temperature != 0.0f ? 1u : 0u;
	uint32_t available,distance,index,extension = 0u,match_class;
	float survival = 1.0f,gain = 0.0f,best_gain = 0.0f,best_rate,cost;
	if ( drafts >= limit || drafts >= SPARK_SPECULATION_FRAME_MAX_DRAFTS ||
		SparkSpeculationLookupIndexFindTail(&request->lookup,tokens,request->draft_tokens,drafts,SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH,
			SPARK_MODEL_BATCH_LOOKUP_CANDIDATES,&match) != SPARK_STATUS_OK || match.match_length < SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH ) return(0u);
	distance = position + drafts - match.source_end;
	if ( distance == 0u ) return(0u);
	available = limit - drafts;
	if ( SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 1u > drafts && SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 1u - drafts < available )
		available = SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 1u - drafts;
	if ( SPARK_SPECULATION_FRAME_MAX_DRAFTS - drafts < available ) available = SPARK_SPECULATION_FRAME_MAX_DRAFTS - drafts;
	for (index=0u; index<available; index++) {
		const uint32_t src = match.source_end + 1u + (index % distance);
		const uint32_t tok = src <= position ? tokens[src] : request->draft_tokens[src - (position + 1u)];
		if ( SparkModelBatchTokenIsStop(engine,request,tok) != 0u ) { available = index; break; }
	}
	match_class = SparkSpeculationFrameClass(match.match_length,sampled); engine_hazard = &engine->frame_model.classes[match_class];
	request_hazard = &request->draft_hazards[match_class]; cost = SparkModelBatchPlanFrameCost(engine,plan,drafts + 1u,context,token_ns,wait_ns);
	best_rate = cost > 0.0f ? (plan->base_tokens + request->draft_expected) / cost : 0.0f;
	for (index=1u; index<=available; index++) {
		float rate;
		if ( SparkModelBatchPlanOverCap(engine,plan,drafts + index + 1u,context) != 0u ) break;
		survival *= 1.0f - SparkSpeculationHazardAt(engine_hazard,request_hazard,SparkSpeculationFrameDepthBucket(index)); gain += survival;
		cost = SparkModelBatchPlanFrameCost(engine,plan,drafts + index + 1u,context,token_ns,wait_ns);
		rate = cost > 0.0f ? (plan->base_tokens + request->draft_expected + all_accepted * gain) / cost : 0.0f;
		if ( rate > best_rate ) {
			best_rate = rate; best_gain = gain; extension = index;
		}
	}
	if ( extension == 0u ) return(0u);
	for (index=0u; index<extension; index++) {
		const uint32_t src = match.source_end + 1u + (index % distance);
		request->draft_tokens[drafts + index] = src <= position ? tokens[src] : request->draft_tokens[src - (position + 1u)];
	}
	request->draft_count = drafts + extension; request->draft_match = match.match_length; request->draft_expected += all_accepted * best_gain;
	request->draft_frame_ns = SparkSpeculationFrameCost(&engine->frame_model,drafts + extension + 1u,context);
	return(extension);
}

static uint32_t SparkModelBatchDraftCurrent(const SparkModelBatchEngine *engine,uint32_t slot,uint64_t request_id,uint32_t generation,uint32_t position) {
	const SparkModelBatchRequestState *request = &engine->requests[slot];
	return(request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE && request->request_id == request_id && request->generation == generation &&
		request->prompt_token_count + request->generated_token_count == position + 1u ? 1u : 0u);
}

static SparkModelBatchDraftAnswer *SparkModelBatchFindDraftAnswer(SparkModelBatchEngine *engine,const SparkModelBatchRequestState *request,uint32_t slot,uint32_t position) {
	uint32_t index;
	for (index=0u; index<SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; index++) {
		SparkModelBatchDraftAnswer *answer = &engine->draft_answers[index];
		if ( answer->held != 0u && answer->slot == slot && answer->request_id == request->request_id && answer->generation == request->generation && answer->position == position )
			return(answer);
	}
	return(0);
}

static SparkModelBatchDraftAnswer *SparkModelBatchClaimDraftAnswer(SparkModelBatchEngine *engine,uint32_t slot) {
	SparkModelBatchDraftAnswer *chosen = 0;
	uint32_t index,rank,best = 0u;
	for (index=0u; index<SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; index++) {
		SparkModelBatchDraftAnswer *answer = &engine->draft_answers[index];
		rank = answer->held == 0u ? 3u : answer->slot == slot ? 4u :
			SparkModelBatchDraftCurrent(engine,answer->slot,answer->request_id,answer->generation,answer->position) == 0u ? 2u : 1u;
		if ( rank > best || (rank == best && answer->collected_ns < chosen->collected_ns) ) { best = rank; chosen = answer; }
	}
	return(chosen);
}

static void SparkModelBatchReleaseDraftAnswers(SparkModelBatchEngine *engine,uint32_t slot) {
	uint32_t index;
	for (index=0u; index<SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; index++)
		if ( engine->draft_answers[index].slot == slot ) engine->draft_answers[index].held = 0u;
}

static SparkModelBatchDraftAsk *SparkModelBatchDraftAskAt(SparkModelBatchEngine *engine,uint32_t offset) {
	return(&engine->draft_asks[(engine->draft_ask_head + offset) % SPARK_MODEL_BATCH_MODEL_DRAFT_LANES]);
}

static uint32_t SparkModelBatchHasDraftAsk(const SparkModelBatchEngine *engine,const SparkModelBatchRequestState *request,uint32_t slot,uint32_t position) {
	uint32_t offset;
	for (offset=0u; offset<engine->draft_ask_count; offset++) {
		const SparkModelBatchDraftAsk *ask = &engine->draft_asks[(engine->draft_ask_head + offset) % SPARK_MODEL_BATCH_MODEL_DRAFT_LANES];
		if ( ask->slot == slot && ask->request_id == request->request_id && ask->generation == request->generation && ask->position == position ) return(1u);
	}
	return(0u);
}

static uint32_t SparkModelBatchAnyDraftAskCurrent(const SparkModelBatchEngine *engine) {
	uint32_t offset;
	for (offset=0u; offset<engine->draft_ask_count; offset++) {
		const SparkModelBatchDraftAsk *ask = &engine->draft_asks[(engine->draft_ask_head + offset) % SPARK_MODEL_BATCH_MODEL_DRAFT_LANES];
		if ( SparkModelBatchDraftCurrent(engine,ask->slot,ask->request_id,ask->generation,ask->position) != 0u ) return(1u);
	}
	return(0u);
}

static void SparkModelBatchPopDraftAsk(SparkModelBatchEngine *engine) {
	engine->draft_asks[engine->draft_ask_head].open = 0u; engine->draft_ask_head = (engine->draft_ask_head + 1u) % SPARK_MODEL_BATCH_MODEL_DRAFT_LANES;
	engine->draft_ask_count--;
}

static void SparkModelBatchSettleDraft(SparkModelBatchEngine *engine,
	const SparkModelBatchDraftAsk *ask, SparkModelBatchDraftAnswer *answer, SparkStatus status, uint32_t server_status, uint32_t node_count) {
	const uint64_t now = SparkMonotonicNs();
	const uint64_t tick = engine->draft_wave_tick_ns != 0u && now >= engine->draft_wave_tick_ns ? engine->draft_wave_tick_ns : ask->started_ns;
	const uint64_t wave_start = engine->draft_wave_started_ns != 0u && engine->draft_wave_started_ns <= ask->started_ns ? engine->draft_wave_started_ns : ask->started_ns;
	const uint64_t step_ns = now > tick ? now - tick : 0u;
	SparkModelBatchRequestState *request;
	engine->draft_wave_tick_ns = now;
	if ( SparkModelBatchDraftCurrent(engine,ask->slot,ask->request_id,ask->generation,ask->position) == 0u ) { engine->model_draft_abandoned++; return; }
	request = &engine->requests[ask->slot]; engine->model_draft_rounds++; engine->model_draft_wait_us += step_ns / 1000u;
	request->model_wait_ns = (float)(now > wave_start ? now - wave_start : 0u); answer->held = 1u; answer->slot = ask->slot; answer->request_id = ask->request_id;
	answer->generation = ask->generation; answer->position = ask->position; answer->collected_ns = now;
	answer->node_count = status == SPARK_STATUS_OK ? node_count : 0u; answer->usable = status == SPARK_STATUS_OK ? 1u : 0u; answer->declined = 0u;
	answer->wait_ns = request->model_wait_ns;
	if ( status == SPARK_STATUS_OK ) { request->model_failure_tokens = 0u; return; }
	if ( server_status == SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE ) {
		engine->model_draft_unavailable++; SparkModelBatchModelBackoff(engine,request);
		return;
	}
	SparkModelBatchModelDraftFailed(engine,request);
	fprintf(stderr,"batch_model_draft_failed status=%d server_status=%u request=%llu next_tokens=%u failures=%llu\n",(int)status,server_status,
		(unsigned long long)request->request_id,request->model_failure_tokens,(unsigned long long)engine->model_draft_failures);
}

static void SparkModelBatchCollectDraft(SparkModelBatchEngine *engine) {
	while ( engine->draft_ask_count != 0u ) {
		SparkModelBatchDraftAsk ask;
		SparkModelBatchDraftAnswer *answer = 0;
		SparkDraftBridgeNode *destination;
		SparkDraftBridgeProposalInfo info;
		SparkStatus status;
		uint32_t count = 0u,current;
		if ( SparkModelBatchAnyDraftAskCurrent(engine) == 0u ) {
			SparkDraftBridgeCancel(engine->draft_bridge); engine->model_draft_abandoned += engine->draft_ask_count; engine->draft_ask_count = 0u; engine->draft_ask_head = 0u;
			engine->draft_wave_started_ns = 0u; engine->draft_wave_tick_ns = 0u;
			return;
		}
		ask = *SparkModelBatchDraftAskAt(engine,0u); current = SparkModelBatchDraftCurrent(engine,ask.slot,ask.request_id,ask.generation,ask.position);
		if ( current != 0u ) {
			answer = SparkModelBatchClaimDraftAnswer(engine,ask.slot); destination = answer->nodes;
		} else
			destination = engine->draft_discard_nodes;
		memset(&info,0,sizeof(info)); status = SparkDraftBridgeReply(engine->draft_bridge,destination,&count,&info);
		if ( status == SPARK_STATUS_PENDING ) return;
		SparkModelBatchPopDraftAsk(engine); SparkModelBatchSettleDraft(engine,&ask,answer,status,info.server_status,count);
		if ( engine->draft_ask_count != 0u && SparkDraftBridgePoll(engine->draft_bridge,0,0,0) == 0u ) {
			while ( engine->draft_ask_count != 0u ) {
				SparkModelBatchDraftAsk dropped = *SparkModelBatchDraftAskAt(engine,0u);
				SparkModelBatchPopDraftAsk(engine); SparkModelBatchSettleDraft(engine,&dropped,SparkModelBatchClaimDraftAnswer(engine,dropped.slot),status,0u,0u);
			}
		}
	}
	engine->draft_wave_started_ns = 0u; engine->draft_wave_tick_ns = 0u;
}

static void SparkModelBatchAskDraft(SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t slot, const uint32_t *tokens, uint32_t position, uint32_t depth, uint32_t node_capacity) {
	SparkModelBatchDraftAsk ask;
	SparkStatus status;
	const uint64_t now = SparkMonotonicNs();
	ask.slot = slot; ask.request_id = request->request_id; ask.generation = request->generation; ask.position = position; ask.started_ns = now; ask.open = 1u;
	if ( engine->draft_ask_count >= SPARK_MODEL_BATCH_MODEL_DRAFT_LANES ) return;
	status = SparkDraftBridgeEnqueueTree(engine->draft_bridge,SPARK_MODEL_BATCH_MODEL_DRAFT_SPECULATOR,request->sequence_id,request->generation,position,
		tokens[position],tokens,position + 1u,0,0u,depth,engine->draft_wait_ms,depth,
		request->sampling.inverse_temperature != 0.0f ? &request->sampling : 0,node_capacity);
		if ( status != SPARK_STATUS_OK ) {
		SparkModelBatchSettleDraft(engine,&ask,SparkModelBatchClaimDraftAnswer(engine,slot),status,0u,0u);
		return;
	}
	if ( engine->draft_ask_count == 0u ) { engine->draft_wave_started_ns = now; engine->draft_wave_tick_ns = now; }
	*SparkModelBatchDraftAskAt(engine,engine->draft_ask_count) = ask;
	engine->draft_ask_count++;
}

static SparkModelBatchDraftAnswer *SparkModelBatchObtainDraft(SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t slot, const uint32_t *tokens, uint32_t position, uint32_t depth, uint32_t node_capacity) {
	SparkModelBatchCollectDraft(engine);
	if ( SparkModelBatchFindDraftAnswer(engine,request,slot,position) == 0 && SparkModelBatchHasDraftAsk(engine,request,slot,position) == 0u &&
		engine->draft_ask_count < SPARK_MODEL_BATCH_MODEL_DRAFT_LANES ) { SparkModelBatchAskDraft(engine,request,slot,tokens,position,depth,node_capacity);
		SparkModelBatchCollectDraft(engine);
	}
	return(SparkModelBatchFindDraftAnswer(engine,request,slot,position));
}

static uint32_t SparkModelBatchBuildDraftFirstChild(const SparkDraftBridgeNode *nodes, uint32_t count, uint16_t *first_child, uint32_t capacity) {
	uint32_t idx;
	if ( count == 0u || count > capacity || nodes[0].depth != 0u ) return(0u);
	for (idx=0u; idx<count; idx++) first_child[idx] = UINT16_MAX;
	for (idx=count; idx-- > 1u;) {
		const uint32_t parent = nodes[idx].parent_index;
		if ( parent < idx && nodes[idx].depth == nodes[parent].depth + 1u )
			first_child[parent] = (uint16_t)idx;
	}
	return(1u);
}

static uint32_t SparkModelBatchFindDraftFirstChild(const SparkDraftBridgeNode *nodes, uint32_t count, const uint16_t *first_child, uint32_t indexed, uint32_t parent, uint32_t depth) {
	uint32_t child;
	if ( indexed != 0u && parent < count && nodes[parent].depth + 1u == depth )
		return(first_child[parent] != UINT16_MAX ? (uint32_t)first_child[parent] : count);
	for (child=parent + 1u; child<count && (nodes[child].parent_index != parent || nodes[child].depth != depth); child++)
		;
	return(child);
}

static uint32_t SparkModelBatchPlanModelDraft(SparkModelBatchEngine *engine,
	const SparkModelBatchPlan *plan, SparkModelBatchRequestState *request, uint32_t slot, const uint32_t *tokens, uint32_t position, uint32_t limit) {
	SparkModelBatchDraftAnswer *answer;
	const SparkDraftBridgeNode *nodes;
	const uint32_t depth = engine->draft_depth < limit ? engine->draft_depth : limit;
	const uint32_t node_capacity = engine->tree_capable != 0u ? SPARK_SPECULATION_TREE_FRAME_MAX_ROWS : depth + 1u;
	uint32_t count, drafts = 0u, index, node = 0u, over_cap = 0u;
	float expected = 1.0f, path = 1.0f, all_accepted = 0.0f, wait_ns = 0.0f;
	engine->draft_node_count = 0u; engine->draft_trunk_nodes[0] = 0u; answer = SparkModelBatchFindDraftAnswer(engine,request,slot,position);
	if ( answer == 0 ) {
		if ( depth == 0u || request->generated_token_count < request->model_backoff_until ||
			!(SparkModelBatchBaselineStepCost(engine,plan->lanes,position + 1u > plan->context ? position + 1u : plan->context) > 0.0f) ) return(0u);
		answer = SparkModelBatchObtainDraft(engine,request,slot,tokens,position,depth,node_capacity);
		if ( answer == 0 ) { engine->decode_awaits_draft = 1u; return(0u); }
	}
	request->trace_draft_wait_ns = answer->wait_ns;
	if ( answer->usable == 0u || depth == 0u ) return(0u);
	nodes = answer->nodes; count = answer->node_count; engine->draft_nodes = nodes;
	engine->draft_node_count = count; {
		uint16_t first_child[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
		const uint32_t indexed = SparkModelBatchBuildDraftFirstChild(nodes,count,first_child,SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE);
		const uint32_t context = position + 1u > plan->context ? position + 1u : plan->context;
		const uint32_t batch_lanes = plan->lanes > 1u && plan->draftable_lanes > 1u ? plan->draftable_lanes : 0u;
		const float token_ns = SparkModelBatchBaselineStepCost(engine,plan->lanes,context);
		float best_rate = 0.0f, best_score = 0.0f, best_gain = 0.0f, drafted = 0.0f, reach = 1.0f, batch_wait;
		wait_ns = engine->model_draft_rounds != 0u ? (float)engine->model_draft_wait_us * 1000.0f / (float)engine->model_draft_rounds : 0.0f;
		batch_wait = plan->wave_wait_ns > 0.0f ? plan->wave_wait_ns : (float)batch_lanes * wait_ns;
		for (index=1u; index<=depth; index++) {
			float cost,rate;
			uint32_t child = SparkModelBatchFindDraftFirstChild(nodes,count,first_child,indexed,node,index);
			if ( child >= count || !(nodes[child].score >= engine->draft_min_confidence) ||
				SparkModelBatchTokenIsStop(engine,request,nodes[child].token_id) != 0u ) break;
			if ( batch_lanes != 0u ? (plan->cost_cap_ns != 0.0f && SparkSpeculationFrameBatchCost(&engine->frame_model,plan->lanes,plan->lanes + batch_lanes * index,context) > plan->cost_cap_ns) :
				SparkModelBatchPlanOverCap(engine,plan,index + 1u,context) != 0u ) { over_cap = 1u; break; }
			node = child; engine->draft_trunk_nodes[index] = child;
			path *= nodes[child].score < 1.0f ? nodes[child].score : 1.0f; request->draft_path[index - 1u] = path;
			reach = SparkSpeculationFrameReach(reach,path,engine->model_depth_observed[index - 1u],engine->model_depth_predicted[index - 1u],SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR);
			drafted += reach; request->draft_tokens[index - 1u] = nodes[child].token_id;
			if ( batch_lanes != 0u ) {
				cost = SparkSpeculationFrameBatchCost(&engine->frame_model,plan->lanes,plan->lanes + batch_lanes * index,context);
				cost = (cost > token_ns ? cost : token_ns) + batch_wait;
				rate = cost > 0.0f ? ((float)(plan->lanes - batch_lanes) + (float)batch_lanes * (1.0f + drafted)) / cost : 0.0f;
			} else {
				cost = SparkModelBatchPlanFrameCost(engine,plan,index + 1u,context,token_ns,plan->base_wait_ns + wait_ns);
				rate = cost > 0.0f ? (plan->base_tokens + 1.0f + drafted) / cost : 0.0f;
			}
			if ( SparkSpeculationFrameScore(rate,cost,token_ns,plan->lanes) > best_score ) {
				best_score = SparkSpeculationFrameScore(rate,cost,token_ns,plan->lanes); best_rate = rate; best_gain = drafted; drafts = index; expected = 1.0f + drafted; all_accepted = reach;
			}
		}
		if ( best_gain < SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_GAIN ) drafts = 0u;
		if ( batch_lanes != 0u ) {
			const float plain_ns = token_ns > 0.0f ? token_ns : SparkSpeculationFrameBatchCost(&engine->frame_model,plan->lanes,plan->lanes,context);
			if ( plain_ns > 0.0f && best_rate * plain_ns <= (float)plan->lanes ) drafts = 0u;
		} else if ( plan->base_rows != 0u && best_rate * SparkModelBatchPlanFrameCost(engine,plan,1u,context,token_ns,plan->base_wait_ns) <= plan->base_tokens + 1.0f )
			drafts = 0u;
	}
	if ( drafts == 0u ) {
		if ( over_cap != 0u || answer->declined != 0u ) return(0u);
		answer->declined = 1u;
		for (index=0u; index<SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH; index++) {
			engine->model_depth_predicted[index] *= SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY;
			engine->model_depth_observed[index] *= SPARK_MODEL_BATCH_MODEL_DRAFT_CALIBRATION_DECAY;
		}
		engine->model_draft_declined++;
		return(0u);
	}
	request->draft_count = drafts; request->model_draft_rows = drafts;
	request->draft_class = SparkSpeculationFrameModelClass(request->sampling.inverse_temperature != 0.0f ? 1u : 0u); request->draft_source_end = position;
	request->draft_match = 0u; request->draft_expected = expected; request->draft_frame_ns = SparkSpeculationFrameCost(&engine->frame_model,drafts + 1u,position + 1u);
	return(drafts + SparkModelBatchExtendModelDraft(engine,plan,request,tokens,position,drafts,limit,all_accepted,plan->base_wait_ns + wait_ns));
}

static SparkStatus SparkModelBatchTreeLayout(const SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request, const uint32_t *tokens,
	uint32_t position, SparkSpeculationTreeLayout *layout) {
	uint32_t node_tokens[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE],row;
	if ( request->draft_count >= SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	node_tokens[0] = tokens[position];
	for (row=1u; row<=request->draft_count; row++) node_tokens[row] = request->draft_tokens[row - 1u];
	return(SparkSpeculationTreeLayoutBuild(request->draft_parent_rows,node_tokens,request->draft_count + 1u,position,engine->tree_slot_grain,layout));
}

static uint32_t SparkModelBatchTreeFits(const SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request, const uint32_t *tokens, uint32_t position) {
	SparkSpeculationTreeLayout layout;
	if ( SparkModelBatchTreeLayout(engine,request,tokens,position,&layout) != SPARK_STATUS_OK ) return(0u);
	return(layout.context <= engine->context_tokens && layout.context - position - 1u <= SPARK_MODEL_BATCH_TREE_MAX_EXTENT ? 1u : 0u);
}

static uint32_t SparkModelBatchTreeHasChildToken(const SparkModelBatchRequestState *request,uint32_t parent,uint32_t token) {
	uint32_t row;
	for (row=1u; row<=request->draft_count; row++)
		if ( request->draft_parent_rows[row] == parent && request->draft_tokens[row - 1u] == token ) return(1u);
	return(0u);
}

static uint32_t SparkModelBatchTreeAddBranch(SparkModelBatchEngine *engine,
	const SparkModelBatchPlan *plan, SparkModelBatchRequestState *request, const uint32_t *tokens, uint32_t position,
	uint32_t parent_row, uint32_t fork_depth, uint32_t depth_cap, uint32_t node_budget,
	const uint32_t *branch_tokens, const float *survival, uint32_t available, uint32_t frame_class, float token_ns, float wait_ns) {
	const uint32_t context = position + 1u > plan->context ? position + 1u : plan->context;
	const uint32_t saved_count = request->draft_count;
	uint32_t index,chosen = 0u;
	float gain = 0.0f,best_gain = 0.0f,best_rate,cost;
	if ( available == 0u || saved_count >= node_budget || fork_depth > depth_cap || SparkModelBatchTreeHasChildToken(request,parent_row,branch_tokens[0]) != 0u )
		return(0u);
	if ( node_budget - saved_count < available ) available = node_budget - saved_count;
	if ( depth_cap - fork_depth + 1u < available ) available = depth_cap - fork_depth + 1u;
	cost = SparkModelBatchPlanFrameCost(engine,plan,saved_count + 1u,context,token_ns,wait_ns);
	best_rate = cost > 0.0f ? SparkSpeculationFrameScore((plan->base_tokens + request->draft_expected) / cost,cost,token_ns,plan->lanes) : 0.0f;
	for (index=1u; index<=available; index++) {
		float score;
		if ( SparkModelBatchPlanOverCap(engine,plan,saved_count + index + 1u,context) != 0u ) break;
		gain += survival[index - 1u]; cost = SparkModelBatchPlanFrameCost(engine,plan,saved_count + index + 1u,context,token_ns,wait_ns);
		score = cost > 0.0f ? SparkSpeculationFrameScore((plan->base_tokens + request->draft_expected + gain) / cost,cost,token_ns,plan->lanes) : 0.0f;
		if ( score > best_rate ) {
			best_rate = score; best_gain = gain; chosen = index;
		}
	}
	if ( chosen == 0u || best_gain < SPARK_MODEL_BATCH_TREE_MIN_GAIN ) return(0u);
	for (index=0u; index<chosen; index++) {
		const uint32_t row = saved_count + 1u + index;
		request->draft_tokens[row - 1u] = branch_tokens[index]; request->draft_parent_rows[row] = index == 0u ? parent_row : row - 1u;
		request->draft_node_classes[row] = frame_class;
	}
	request->draft_count = saved_count + chosen;
	if ( SparkModelBatchTreeFits(engine,request,tokens,position) == 0u ) { request->draft_count = saved_count; return(0u); }
	request->draft_expected += best_gain; request->draft_frame_ns = SparkSpeculationFrameCost(&engine->frame_model,request->draft_count + 1u,context);
	return(chosen);
}

static uint32_t SparkModelBatchPlanModelBranches(SparkModelBatchEngine *engine,
	const SparkModelBatchPlan *plan, SparkModelBatchRequestState *request, const uint32_t *tokens, uint32_t position,
	uint32_t model_rows, uint32_t sampled, uint32_t branch_cap, uint32_t node_budget, float branch_min,
	const float *trunk_survival, float token_ns, float wait_ns, uint32_t branches) {
	float survival[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t branch_tokens[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint16_t first_child[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	const uint32_t indexed = SparkModelBatchBuildDraftFirstChild(engine->draft_nodes,engine->draft_node_count,first_child,SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE);
	for (uint32_t node = 1u; node < engine->draft_node_count && branches < SPARK_MODEL_BATCH_TREE_BRANCHES; node++) {
		const uint32_t node_depth = engine->draft_nodes[node].depth;
		uint32_t depth, trunk_node, trunk_child, current = node, usable = 0u;
		float raw_path, reach;
		if ( node_depth == 0u || node_depth > model_rows ) continue;
		depth = node_depth - 1u; trunk_node = engine->draft_trunk_nodes[depth]; trunk_child = engine->draft_trunk_nodes[depth + 1u];
		if ( engine->draft_nodes[node].parent_index != trunk_node || node == trunk_child ||
			!(engine->draft_nodes[node].score >= branch_min) || SparkModelBatchTokenIsStop(engine,request,engine->draft_nodes[node].token_id) != 0u ) continue;
		raw_path = depth == 0u ? 1.0f : request->draft_path[depth - 1u]; reach = trunk_survival[depth];
		while ( usable < SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE - 1u && depth + 1u + usable <= branch_cap ) {
			const uint32_t d = depth + 1u + usable;
			const float score = engine->draft_nodes[current].score < 1.0f ? engine->draft_nodes[current].score : 1.0f;
			uint32_t child;
			branch_tokens[usable] = engine->draft_nodes[current].token_id; raw_path *= score;
			reach = d <= SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH ?
				SparkSpeculationFrameReach(reach,raw_path,engine->model_depth_observed[d - 1u],engine->model_depth_predicted[d - 1u],SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR) :
				reach * score;
			survival[usable++] = reach;
			child = SparkModelBatchFindDraftFirstChild(engine->draft_nodes,engine->draft_node_count,first_child,indexed,current,depth + 1u + usable);
			if ( child >= engine->draft_node_count || !(engine->draft_nodes[child].score >= branch_min) ||
				SparkModelBatchTokenIsStop(engine,request,engine->draft_nodes[child].token_id) != 0u ) break;
				current = child;
		}
		if ( SparkModelBatchTreeAddBranch(engine,plan,request,tokens,position,depth,depth + 1u,branch_cap,node_budget,branch_tokens,survival,usable,
				SparkSpeculationFrameModelClass(sampled),token_ns,wait_ns) != 0u ) branches++;
	}
	return branches;
}

static uint32_t SparkModelBatchPlanBranches(SparkModelBatchEngine *engine,
	const SparkModelBatchPlan *plan, SparkModelBatchRequestState *request, const uint32_t *tokens, uint32_t position,
	uint32_t depth_cap, uint32_t node_budget, const SparkSpeculationLookupMatch *ranked_matches, uint32_t ranked_count, uint32_t ranked_valid) {
	SparkSpeculationLookupMatch matches[SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES + 1u];
	float trunk_survival[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE + 1u];
	float survival[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t branch_tokens[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	const uint32_t trunk = request->draft_count;
	const uint32_t sampled = request->sampling.inverse_temperature != 0.0f ? 1u : 0u;
	const uint32_t model_rows = request->model_draft_rows < trunk ? request->model_draft_rows : trunk;
	const uint32_t block = engine->cache_block_token_count;
	const uint32_t block_remaining = block != 0u ? block - position % block : 0u;
	const uint32_t context = position + 1u > plan->context ? position + 1u : plan->context;
	const float branch_min = engine->draft_min_confidence < SPARK_MODEL_BATCH_TREE_BRANCH_MIN_CONFIDENCE ?
		engine->draft_min_confidence : SPARK_MODEL_BATCH_TREE_BRANCH_MIN_CONFIDENCE;
	const SparkSpeculationLookupMatch *active_matches = matches;
	uint32_t row, match_count = 0u, candidate, branches = 0u, branch_cap;
	float token_ns, wait_ns;
	request->draft_tree = 0u; request->draft_trunk_rows = trunk;
	if ( trunk == 0u ) return 0u;
	request->draft_parent_rows[0] = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
	for (row = 1u; row <= trunk; row++) {
		request->draft_parent_rows[row] = row - 1u;
		request->draft_node_classes[row] = row <= model_rows ? SparkSpeculationFrameModelClass(sampled) :
			(model_rows != 0u ? SparkSpeculationFrameClass(request->draft_match,sampled) : request->draft_class);
	}
	token_ns = SparkSpeculationFrameTokenCost(&engine->frame_model,context);
	if ( node_budget > SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS - 1u ) node_budget = SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS - 1u;
	if ( token_ns >= 8000000.0f && node_budget > SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 1u ) node_budget = SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 1u;
	if ( engine->tree_capable == 0u || plan->lanes != 1u || request->sampling.logprobs != 0u || block_remaining < 3u || node_budget <= trunk ) return 0u;
	branch_cap = block_remaining - 2u < depth_cap ? block_remaining - 2u : depth_cap;
	wait_ns = model_rows != 0u && engine->model_draft_rounds != 0u ? (float)engine->model_draft_wait_us * 1000.0f / (float)engine->model_draft_rounds : 0.0f;
	trunk_survival[0] = 1.0f;
	for (row = 1u; row <= trunk; row++) {
		if ( row <= model_rows )
			trunk_survival[row] = SparkSpeculationFrameReach(trunk_survival[row - 1u],request->draft_path[row - 1u],
				engine->model_depth_observed[row - 1u],engine->model_depth_predicted[row - 1u],SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR);
				else {
			const uint32_t frame_class = request->draft_node_classes[row];
			const uint32_t depth_index = model_rows != 0u ? row - model_rows : row;
			const float factor = 1.0f - SparkSpeculationHazardAt(&engine->frame_model.classes[frame_class],&request->draft_hazards[frame_class],SparkSpeculationFrameDepthBucket(depth_index));
			trunk_survival[row] = trunk_survival[row - 1u] * (factor < 1.0f ? factor : 1.0f);
		}
	}
	if ( ranked_valid != 0u ) {
		active_matches = ranked_matches; match_count = ranked_count;
	} else if ( SparkSpeculationLookupIndexFindRanked(&request->lookup,tokens,SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH,SPARK_MODEL_BATCH_LOOKUP_CANDIDATES,matches,
			SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES + 1u,&match_count) != SPARK_STATUS_OK ) match_count = 0u;
	for (candidate = 0u; candidate < match_count && branches < SPARK_MODEL_BATCH_TREE_BRANCHES; candidate++) {
		const SparkSpeculationLookupMatch *match = &active_matches[candidate];
		const uint32_t frame_class = SparkSpeculationFrameClass(match->match_length,sampled);
		const uint32_t distance = position - match->source_end;
		uint32_t fork, usable, index;
		float s_fork, path;
		if ( distance == 0u || match->match_length < 4u || (model_rows == 0u && match->source_end == request->draft_source_end) ) continue;
		for (fork = 0u; fork < trunk && tokens[match->source_end + 1u + (fork % distance)] == request->draft_tokens[fork]; fork++)
			;
		if ( fork >= trunk || fork + 1u > branch_cap ) continue;
		usable = branch_cap - fork;
		for (index = 0u; index < usable; index++) {
			const uint32_t tok = tokens[match->source_end + 1u + ((fork + index) % distance)];
			if ( SparkModelBatchTokenIsStop(engine,request,tok) != 0u ) { usable = index; break; }
			branch_tokens[index] = tok;
		}
		if ( usable == 0u ) continue;
		s_fork = 1.0f - SparkSpeculationHazardAt(&engine->frame_model.classes[frame_class],&request->draft_hazards[frame_class],SparkSpeculationFrameDepthBucket(fork + 1u));
		path = (trunk_survival[fork] - trunk_survival[fork + 1u]) * s_fork;
		if ( model_rows == 0u && request->draft_match != 0u && engine->frame_model.classes[frame_class].frames != 0u ) {
			const float weight = (float)match->match_length / (float)(request->draft_match + match->match_length);
			const float alt_floor = trunk_survival[fork] * weight * s_fork * 0.5f / (float)(branches + 1u);
			if ( alt_floor > path ) path = alt_floor;
			if ( path > trunk_survival[fork] * 0.5f ) path = trunk_survival[fork] * 0.5f;
		}
		survival[0] = path;
		for (index = 1u; index < usable; index++) {
			path *= 1.0f - SparkSpeculationHazardAt(&engine->frame_model.classes[frame_class],&request->draft_hazards[frame_class],SparkSpeculationFrameDepthBucket(fork + 1u + index));
			survival[index] = path;
		}
		if ( SparkModelBatchTreeAddBranch(engine,plan,request,tokens,position,fork,fork + 1u,branch_cap,node_budget,branch_tokens,survival,usable,frame_class,token_ns,wait_ns) != 0u )
			branches++;
	}
	branches = SparkModelBatchPlanModelBranches(engine,plan,request,tokens,position,model_rows,sampled,branch_cap,node_budget,branch_min,trunk_survival,token_ns,wait_ns,branches);
	if ( branches != 0u ) request->draft_tree = 1u;
	return request->draft_count - trunk;
}

static uint32_t SparkModelBatchLaneDraftLimit(const SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t draft_limit, uint32_t *position_out) {
	uint32_t position,limit,checkpoint_remaining;
	if ( engine->verify_capable == 0u || request->sampling.logprobs != 0u || request->drafts_disabled != 0u || draft_limit == 0u ) return(0u);
	position = request->prompt_token_count + request->generated_token_count - 1u; limit = draft_limit;
	if ( request->output_token_budget - request->generated_token_count - 1u < limit ) limit = request->output_token_budget - request->generated_token_count - 1u;
	if ( engine->context_tokens < position + 2u ) return(0u);
	if ( engine->context_tokens - position - 2u < limit ) limit = engine->context_tokens - position - 2u;
	if ( engine->adapter_descriptor->cache_checkpoint_token_count != 0u ) {
		checkpoint_remaining = engine->adapter_descriptor->cache_checkpoint_token_count - position % engine->adapter_descriptor->cache_checkpoint_token_count;
		if ( checkpoint_remaining < 2u ) return(0u);
		if ( checkpoint_remaining - 2u < limit ) limit = checkpoint_remaining - 2u;
	}
	if ( position_out != 0 )
		*position_out = position;
	return(limit);
}

static uint32_t SparkModelBatchLookupFind(const SparkModelBatchRequestState *request, const uint32_t *tokens,
	SparkSpeculationLookupMatch *match_out, SparkSpeculationLookupMatch *ranked, uint32_t *ranked_count, uint32_t need_ranked) {
	SparkSpeculationLookupMatch local[2], *buf = need_ranked != 0u ? ranked : local;
	uint32_t cap = need_ranked != 0u ? SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES + 1u : 2u, cnt = 0u, i;
	if ( need_ranked == 0u && request->draft_rejected_source == UINT32_MAX )
		return(SparkSpeculationLookupIndexFind(&request->lookup,tokens,SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH,SPARK_MODEL_BATCH_LOOKUP_CANDIDATES,match_out) == SPARK_STATUS_OK ? 1u : 0u);
	if ( SparkSpeculationLookupIndexFindRanked(&request->lookup,tokens,SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH,SPARK_MODEL_BATCH_LOOKUP_CANDIDATES,buf,cap,&cnt) != SPARK_STATUS_OK || cnt == 0u )
		return(0u);
	if ( ranked_count != 0 ) *ranked_count = cnt;
	for (i=0u; i<cnt; i++) if ( buf[i].source_end != request->draft_rejected_source ) { *match_out = buf[i]; return(1u); }
	return(0u);
}

static uint32_t SparkModelBatchPlanDraft(SparkModelBatchEngine *engine,
	const SparkModelBatchPlan *shared, SparkModelBatchRequestState *request, uint32_t slot, uint32_t draft_limit) {
	SparkSpeculationLookupMatch match,ranked[SPARK_MODEL_BATCH_TREE_LOOKUP_ALTERNATES + 1u];
	SparkSpeculationFrameRequest frame;
	SparkSpeculationFrameChoice choice;
	SparkModelBatchPlan plan = *shared;
	uint32_t position = 0u,limit,distance,index,depth_cap,ranked_count = 0u,ranked_valid = 0u,found = 0u;
	const uint32_t *tokens = SparkModelBatchRequestTokens(engine,slot);
	request->draft_count = 0u; request->draft_tree = 0u; request->trace_draft_wait_ns = 0.0f;
	limit = SparkModelBatchLaneDraftLimit(engine,request,draft_limit,&position);
	if ( limit == 0u ) return(0u);
	depth_cap = limit;
	if ( request->priority < engine->served_priority ) {
		const float chain = 8.0f * SparkSpeculationFrameTokenCost(&engine->frame_model,position + 1u > plan.context ? position + 1u : plan.context);
		if ( chain != 0.0f && (plan.cost_cap_ns == 0.0f || chain < plan.cost_cap_ns) ) plan.cost_cap_ns = chain;
	}
	ranked_valid = engine->tree_capable != 0u && plan.lanes == 1u && request->sampling.logprobs == 0u ? 1u : 0u;
	found = SparkModelBatchLookupFind(request,tokens,&match,ranked,&ranked_count,ranked_valid);
	if ( found == 0u && engine->draft_bridge == 0 && plan.lanes == 1u && position >= 3u &&
		SparkSpeculationFrameTokenCost(&engine->frame_model,position + 1u) >= 50.0e6f ) { const uint32_t floor_pos = position > 4096u ? position - 4096u : 1u;
		const uint32_t t_last = tokens[position];
		const uint32_t t_prev = tokens[position - 1u];
		uint32_t scan;
		for (scan = position - 1u; scan >= floor_pos; scan--) {
			if ( tokens[scan] == t_last && tokens[scan - 1u] == t_prev ) {
				match.source_end = scan; match.match_length = 2u; found = 1u;
				if ( limit > 4u ) limit = 4u;
				break;
			}
			if ( scan == floor_pos ) break;
		}
		if ( found == 0u && SparkSpeculationFrameTokenCost(&engine->frame_model,position + 1u) >= 100.0e6f ) {
			const uint32_t single_floor = position > 512u ? position - 512u : 0u;
			for (scan = position - 1u; ; scan--) {
				if ( tokens[scan] == t_last ) {
					match.source_end = scan; match.match_length = 1u; found = 1u;
					if ( limit > 1u ) limit = 1u;
					break;
				}
				if ( scan == single_floor ) break;
			}
		}
	}
	if ( found == 0u || (engine->draft_bridge != 0 && match.match_length < SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH) ) {
		const uint32_t count = engine->draft_bridge != 0 && plan.allow_model_drafts != 0u && plan.lanes <= SPARK_MODEL_BATCH_MODEL_DRAFT_LANES ?
			SparkModelBatchPlanModelDraft(engine,&plan,request,slot,tokens,position,limit) : 0u;
		return(count != 0u ? count + SparkModelBatchPlanBranches(engine,&plan,request,tokens,position,depth_cap,draft_limit,ranked,ranked_count,ranked_valid) : 0u);
	}
	if ( plan.lanes == 1u && request->high_prior_alpha != 0u && SparkSpeculationFrameTokenCost(&engine->frame_model,position + 1u) >= 10.0e6f ) {
		const uint32_t cap = request->high_prior_alpha;
		limit = limit > cap ? cap : limit; depth_cap = depth_cap > cap ? cap : depth_cap; draft_limit = draft_limit > cap ? cap : draft_limit;
	}
	distance = position - match.source_end;
	if ( distance == 0u ) return(0u);
	for (index=0u; index<limit; index++)
		if ( SparkModelBatchTokenIsStop(engine,request,tokens[match.source_end + 1u + (index % distance)]) != 0u ) { limit = index; break; }
	if ( limit == 0u ) return(0u);
	memset(&frame,0,sizeof(frame)); frame.feasible = limit; frame.lanes = plan.lanes; frame.base_rows = plan.base_rows; frame.base_tokens = plan.base_tokens;
	frame.proven_drafts = request->draft_proven; frame.context = position + 1u > plan.context ? position + 1u : plan.context;
	if ( request->draft_run_drafts != 0u && match.source_end == request->draft_run_source ) {
		const uint32_t run_cap = limit < 16u ? limit : 16u, doubled = 2u * request->draft_run_drafts < run_cap ? 2u * request->draft_run_drafts : run_cap;
		const float chain_ns = SparkSpeculationFrameTokenCost(&engine->frame_model,frame.context), doubled_ns = SparkSpeculationFrameCost(&engine->frame_model,doubled + 1u,frame.context);
		if ( doubled != 0u && (chain_ns == 0.0f || doubled_ns == 0.0f || doubled_ns <= (request->draft_run_drafts <= (engine->model_draft_frames == 0u ? 8u : 4u) ? 3.2f : SPARK_MODEL_BATCH_RUN_DOUBLE_MAX_RATIO) * chain_ns) )
			frame.minimum = doubled;
	}
	frame.match_length = match.match_length; frame.sampled = request->sampling.inverse_temperature != 0.0f ? 1u : 0u; frame.cost_cap_ns = plan.cost_cap_ns;
	request->draft_class = SparkSpeculationFrameClass(frame.match_length,frame.sampled);
	SparkSpeculationFrameChoose(&engine->frame_model,&request->draft_hazards[request->draft_class],&frame,&choice);
	if ( choice.drafts == 0u ) return(0u);
	for (index=0u; index<choice.drafts; index++) request->draft_tokens[index] = tokens[match.source_end + 1u + (index % distance)];
	request->draft_count = choice.drafts; request->draft_source_end = match.source_end; request->draft_match = match.match_length;
	request->draft_expected = choice.expected_tokens; request->draft_frame_ns = choice.frame_ns;
	return(choice.drafts + SparkModelBatchPlanBranches(engine,&plan,request,tokens,position,depth_cap,draft_limit,ranked,ranked_count,ranked_valid));
}

static uint32_t SparkModelBatchVerifyRowBucketAligned(uint32_t lane_count, uint32_t total_rows) {
	static const uint16_t buckets[] = { 4u, 6u, 8u, 12u, 16u, 24u, 32u, 48u, 64u };
	uint32_t index;
	if ( lane_count >= 4u && total_rows < 2u * lane_count ) return(0u);
	for (index=0u; index<sizeof(buckets) / sizeof(buckets[0]); index++)
		if ( buckets[index] == total_rows ) return(1u);
	return(0u);
}

static float SparkModelBatchEstimateBatchDraftWaitNs(const SparkModelBatchEngine *engine, uint32_t eligible) {
	if ( engine->batch_draft_wait_ns > 0.0f && engine->batch_draft_wait_lanes > 0.0f ) {
		float scale = (float)eligible / engine->batch_draft_wait_lanes;
		if ( scale < 0.5f ) scale = 0.5f;
		else if ( scale > 2.0f )
			scale = 2.0f;
		return(engine->batch_draft_wait_ns * scale);
	}
	if ( engine->model_draft_rounds != 0u ) return((float)engine->model_draft_wait_us * 1000.0f / (float)engine->model_draft_rounds);
	return(0.0f);
}

static void SparkModelBatchObserveBatchDraftWait(SparkModelBatchEngine *engine, float wave_wait_ns, uint32_t fetched) {
	if ( !(wave_wait_ns > 0.0f) || fetched == 0u ) return;
	if ( engine->batch_draft_wait_ns == 0.0f ) {
		engine->batch_draft_wait_ns = wave_wait_ns; engine->batch_draft_wait_lanes = (float)fetched;
		return;
	}
	engine->batch_draft_wait_ns += SPARK_MODEL_BATCH_DRAFT_WAIT_WEIGHT * (wave_wait_ns - engine->batch_draft_wait_ns);
	engine->batch_draft_wait_lanes += SPARK_MODEL_BATCH_DRAFT_WAIT_WEIGHT * ((float)fetched - engine->batch_draft_wait_lanes);
}

typedef struct SparkModelBatchDraftPlanState {
	uint8_t lane_kind[SPARK_MODEL_BATCH_VERIFY_LANES], lane_model[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint8_t lane_lookup_checked[SPARK_MODEL_BATCH_VERIFY_LANES], lane_lookup_found[SPARK_MODEL_BATCH_VERIFY_LANES];
	SparkSpeculationLookupMatch lane_lookup[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_cap[SPARK_MODEL_BATCH_VERIFY_LANES], lane_model_rows[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_position[SPARK_MODEL_BATCH_VERIFY_LANES], lane_source_end[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_distance[SPARK_MODEL_BATCH_VERIFY_LANES], lane_match[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_class[SPARK_MODEL_BATCH_VERIFY_LANES], alloc[SPARK_MODEL_BATCH_VERIFY_LANES], best_alloc[SPARK_MODEL_BATCH_VERIFY_LANES], fetched_model;
	uint32_t model_tokens[SPARK_MODEL_BATCH_VERIFY_LANES][SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	float model_path[SPARK_MODEL_BATCH_VERIFY_LANES][SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	float model_survival[SPARK_MODEL_BATCH_VERIFY_LANES][SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	float lane_hazard[SPARK_MODEL_BATCH_VERIFY_LANES][SPARK_SPECULATION_FRAME_DEPTH_BUCKETS];
	float lane_cost_cap[SPARK_MODEL_BATCH_VERIFY_LANES], next_survival[SPARK_MODEL_BATCH_VERIFY_LANES];
	float lane_expected[SPARK_MODEL_BATCH_VERIFY_LANES], best_lane_expected[SPARK_MODEL_BATCH_VERIFY_LANES], wave_wait_ns;
} SparkModelBatchDraftPlanState;

static uint32_t SparkModelBatchPrefetchBatchDrafts(SparkModelBatchEngine *engine,
	SparkModelBatchDraftPlanState *st, uint32_t lane_count, uint32_t context, uint32_t draft_limit, uint32_t rows_left, uint32_t *allow_model_drafts_out) {
	uint32_t lane,eligible = 0u,lookup_ready = 0u,enqueued = 0u,waiting = 0u,open_asks = 0u, lane_depth[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_position[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint8_t needs_model[SPARK_MODEL_BATCH_VERIFY_LANES];
	*allow_model_drafts_out = 0u;
	if ( engine->draft_bridge == 0 || lane_count > SPARK_MODEL_BATCH_MODEL_DRAFT_LANES || engine->draft_depth == 0u || rows_left == 0u ||
		(lane_count >= 8u && SparkModelBatchBaselineStepCost(engine,lane_count,context) >= 10.0e6f) ) return(1u);
	SparkModelBatchCollectDraft(engine); memset(needs_model,0,sizeof(needs_model));
	for (lane=0u; lane<lane_count; lane++) {
		const uint32_t slot = engine->scratch_request_slots[lane];
		const SparkModelBatchRequestState *request = &engine->requests[slot];
		const uint32_t *tokens = SparkModelBatchRequestTokens(engine,slot);
		uint32_t position = 0u,limit,depth;
		limit = SparkModelBatchLaneDraftLimit(engine,request,draft_limit < rows_left ? draft_limit : rows_left,&position);
		if ( limit == 0u || request->generated_token_count < request->model_backoff_until || request->generated_token_count < request->batch_model_backoff_until )
			continue;
		if ( SparkModelBatchHasDraftAsk(engine,request,slot,position) != 0u ) open_asks = 1u;
		if ( !(SparkModelBatchBaselineStepCost(engine,lane_count,position + 1u > context ? position + 1u : context) > 0.0f) ) continue;
		st->lane_lookup_checked[lane] = 1u;
		st->lane_lookup_found[lane] = (uint8_t)SparkModelBatchLookupFind(request,tokens,&st->lane_lookup[lane],0,0,0u);
		if ( st->lane_lookup_found[lane] != 0u && st->lane_lookup[lane].match_length >= (lane_count >= 8u ? SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH : SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH) ) { lookup_ready++; continue; }
		depth = engine->draft_depth < limit ? engine->draft_depth : limit;
		if ( depth == 0u ) continue;
		needs_model[lane] = 1u; lane_depth[lane] = depth; lane_position[lane] = position; eligible++;
	}
	if ( eligible == 0u || (open_asks == 0u && lookup_ready != 0u) ) {
		if ( open_asks != 0u ) { engine->decode_awaits_draft = 1u; return(0u); }
		return(1u);
	}
	if ( open_asks == 0u && engine->draft_ask_count == 0u && engine->batch_draft_wait_ns > 0.0f ) {
		const float wave_wait_ns = SparkModelBatchEstimateBatchDraftWaitNs(engine,eligible);
		const uint32_t dmax = lane_count >= 8u && engine->draft_depth > 2u ? 2u : engine->draft_depth;
		float step_ns = SparkModelBatchBaselineStepCost(engine,lane_count,context), reach = 1.0f, gain = 0.0f;
		uint32_t d,profitable = 0u;
		if ( step_ns == 0.0f ) step_ns = SparkSpeculationFrameCost(&engine->frame_model,lane_count,context);
		for (d=1u; step_ns > 0.0f && d<=dmax && profitable == 0u; d++) {
			const uint32_t rows = lane_count + eligible * d < SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS ? lane_count + eligible * d : SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS;
			const float frame_ns = SparkSpeculationFrameBatchCost(&engine->frame_model,lane_count,rows,context), eff_ns = (frame_ns > step_ns ? frame_ns : step_ns) + wave_wait_ns;
			reach = SparkSpeculationFrameReach(reach,1.0f,engine->model_depth_observed[d - 1u],engine->model_depth_predicted[d - 1u],SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR); gain += reach;
			const float exp_tok = (float)lane_count + (float)eligible * gain, rate = lane_count >= 8u ? SparkSpeculationFrameScore(exp_tok / eff_ns,eff_ns,step_ns,lane_count) : exp_tok / eff_ns;
			if ( frame_ns > 0.0f && rate * step_ns >= SPARK_SPECULATION_FRAME_MARGIN * (float)lane_count ) profitable = 1u;
		}
		if ( step_ns > 0.0f && profitable == 0u ) return(1u);
	}
	*allow_model_drafts_out = 1u;
	SparkDraftBridgeBeginBatch(engine->draft_bridge);
	for (lane=0u; lane<lane_count; lane++) {
		const uint32_t slot = engine->scratch_request_slots[lane];
		const SparkModelBatchRequestState *request = &engine->requests[slot];
		if ( needs_model[lane] == 0u ) continue;
		if ( SparkModelBatchFindDraftAnswer(engine,request,slot,lane_position[lane]) != 0 ) continue;
		if ( SparkModelBatchHasDraftAsk(engine,request,slot,lane_position[lane]) == 0u && engine->draft_ask_count < SPARK_MODEL_BATCH_MODEL_DRAFT_LANES ) {
			const uint32_t node_capacity = engine->tree_capable != 0u ? SPARK_SPECULATION_TREE_FRAME_MAX_ROWS : lane_depth[lane] + 1u;
			SparkModelBatchAskDraft(engine,request,slot,SparkModelBatchRequestTokens(engine,slot),lane_position[lane],lane_depth[lane],node_capacity); enqueued = 1u;
		}
	}
	(void)SparkDraftBridgeFlushBatch(engine->draft_bridge);
	if ( enqueued != 0u ) SparkModelBatchCollectDraft(engine);
	for (lane=0u; lane<lane_count; lane++) {
		const uint32_t slot = engine->scratch_request_slots[lane];
		if ( needs_model[lane] != 0u && SparkModelBatchFindDraftAnswer(engine,&engine->requests[slot],slot,lane_position[lane]) == 0 ) waiting = 1u;
	}
	if ( waiting != 0u ) { engine->decode_awaits_draft = 1u; return(0u); }
	return(1u);
}

static void SparkModelBatchPrepLookupLane(SparkModelBatchEngine *engine, SparkModelBatchDraftPlanState *st,
	uint32_t lane, SparkModelBatchRequestState *request, const uint32_t *tokens_ptr,
	const SparkSpeculationLookupMatch *match, uint32_t position, uint32_t sampled, uint32_t limit) {
	const uint32_t distance = position - match->source_end;
	const uint32_t frame_class = SparkSpeculationFrameClass(match->match_length,sampled);
	const SparkSpeculationHazard *engine_hazard = SparkSpeculationFrameClassHazard(&engine->frame_model,frame_class,match->match_length >= 8u ? 1u : 0u);
	const SparkSpeculationHazard *request_hazard = &request->draft_hazards[frame_class];
	uint32_t index,cap,bucket;
	if ( distance == 0u ) return;
	for (index=0u; index<limit; index++)
		if ( SparkModelBatchTokenIsStop(engine,request,tokens_ptr[match->source_end + 1u + (index % distance)]) != 0u ) { limit = index; break; }
	if ( request->draft_proven != 0u ) cap = SPARK_SPECULATION_FRAME_GROWTH * request->draft_proven;
	else
		cap = engine_hazard->frames != 0u ? (2u * match->match_length > 16u ? 2u * match->match_length : 16u) :
			(match->match_length >= SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH ? 16u : 4u);
	if ( cap < limit ) limit = cap;
	if ( limit == 0u ) return;
	const uint32_t fresh_probe = request_hazard->frames == 0u && (match->match_length >= 8u || engine_hazard->frames < 4u) &&
		SparkSpeculationHazardAt(engine_hazard,request_hazard,0u) > SPARK_SPECULATION_FRAME_HAZARD_PRIOR ? 1u : 0u;
	if ( fresh_probe != 0u && limit > 4u ) limit = 4u;
	for (bucket=0u; bucket<SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; bucket++)
		st->lane_hazard[lane][bucket] = SparkSpeculationHazardAt(fresh_probe != 0u ? 0 : engine_hazard,request_hazard,bucket);
	st->lane_kind[lane] = 1u; st->lane_cap[lane] = limit; st->lane_source_end[lane] = match->source_end; st->lane_distance[lane] = distance;
	st->lane_match[lane] = match->match_length; st->lane_class[lane] = frame_class; st->next_survival[lane] = 1.0f - st->lane_hazard[lane][0];
}

static void SparkModelBatchPrepModelLane(SparkModelBatchEngine *engine, SparkModelBatchDraftPlanState *st,
	uint32_t lane, uint32_t slot, SparkModelBatchRequestState *request, const uint32_t *tokens_ptr, uint32_t position, uint32_t sampled, uint32_t limit) {
	const SparkModelBatchDraftAnswer *answer = SparkModelBatchFindDraftAnswer(engine,request,slot,position);
	const uint32_t depth = engine->draft_depth < limit ? engine->draft_depth : limit;
	uint32_t node = 0u,model_count = 0u,index,bucket;
	float path = 1.0f,reach = 1.0f;
	SparkSpeculationLookupMatch match;
	if ( answer == 0 || answer->usable == 0u || depth == 0u ) return;
	st->lane_model[lane] = 1u; st->fetched_model++; request->trace_draft_wait_ns = answer->wait_ns;
	if ( answer->wait_ns > st->wave_wait_ns ) st->wave_wait_ns = answer->wait_ns;
	for (index=1u; index<=depth; index++) {
		uint32_t child;
		for (child=node + 1u; child<answer->node_count && (answer->nodes[child].parent_index != node || answer->nodes[child].depth != index); child++)
			;
		if ( child >= answer->node_count || !(answer->nodes[child].score >= engine->draft_min_confidence) ||
			SparkModelBatchTokenIsStop(engine,request,answer->nodes[child].token_id) != 0u ) break;
			node = child;
		path *= answer->nodes[child].score < 1.0f ? answer->nodes[child].score : 1.0f;
		reach = SparkSpeculationFrameReach(reach,path,engine->model_depth_observed[index - 1u],engine->model_depth_predicted[index - 1u],SPARK_MODEL_BATCH_MODEL_DRAFT_PRIOR);
		st->model_tokens[lane][model_count] = answer->nodes[child].token_id; st->model_path[lane][model_count] = path; st->model_survival[lane][model_count] = reach;
		model_count++;
	}
	if ( model_count == 0u ) return;
	st->lane_kind[lane] = 2u; st->lane_model_rows[lane] = model_count; st->lane_cap[lane] = model_count;
	st->lane_class[lane] = SparkSpeculationFrameModelClass(sampled); st->next_survival[lane] = st->model_survival[lane][0];
	if ( model_count < limit && SparkSpeculationLookupIndexFindTail(&request->lookup,tokens_ptr,st->model_tokens[lane],model_count,SPARK_MODEL_BATCH_LOOKUP_MAX_MATCH,
			SPARK_MODEL_BATCH_LOOKUP_CANDIDATES,&match) == SPARK_STATUS_OK && match.match_length >= SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH ) {
		const uint32_t ext_distance = position + model_count - match.source_end;
		uint32_t ext_limit = limit - model_count;
		if ( ext_distance != 0u ) {
			const uint32_t ext_class = SparkSpeculationFrameClass(match.match_length,sampled);
			for (index=0u; index<ext_limit; index++) {
				const uint32_t src = match.source_end + 1u + (index % ext_distance);
				const uint32_t tok = src <= position ? tokens_ptr[src] : st->model_tokens[lane][src - (position + 1u)];
				if ( SparkModelBatchTokenIsStop(engine,request,tok) != 0u ) { ext_limit = index; break; }
			}
			if ( ext_limit != 0u ) {
				for (bucket=0u; bucket<SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; bucket++)
					st->lane_hazard[lane][bucket] = SparkSpeculationHazardAt(&engine->frame_model.classes[ext_class],&request->draft_hazards[ext_class],bucket);
				st->lane_source_end[lane] = match.source_end; st->lane_distance[lane] = ext_distance; st->lane_match[lane] = match.match_length;
				st->lane_cap[lane] = model_count + ext_limit;
			}
		}
	}
}

static uint32_t SparkModelBatchCommitBatchDrafts(SparkModelBatchEngine *engine,
	const SparkModelBatchDraftPlanState *st, uint32_t lane_count, uint32_t best_used_model, float frame_ns) {
	uint32_t lane,stride = 1u;
	for (lane=0u; lane<lane_count; lane++) {
		const uint32_t count = st->best_alloc[lane];
		const uint32_t slot = engine->scratch_request_slots[lane];
		SparkModelBatchRequestState *request = &engine->requests[slot];
		const uint32_t *tokens_ptr = SparkModelBatchRequestTokens(engine,slot);
		uint32_t index;
		engine->scratch_prefill_counts[lane] = count;
		if ( count == 0u ) {
			if ( best_used_model == 0u && st->lane_model[lane] != 0u && st->wave_wait_ns > 0.0f ) SparkModelBatchModelBatchBackoff(engine,request);
			continue;
		}
		if ( st->lane_kind[lane] == 1u ) {
			for (index=0u; index<count; index++) request->draft_tokens[index] = tokens_ptr[st->lane_source_end[lane] + 1u + (index % st->lane_distance[lane])];
			request->draft_count = count; request->model_draft_rows = 0u; request->draft_class = st->lane_class[lane]; request->draft_source_end = st->lane_source_end[lane];
			request->draft_match = st->lane_match[lane]; request->draft_expected = 1.0f + st->best_lane_expected[lane]; request->draft_frame_ns = frame_ns;
		} else {
			const uint32_t m = count < st->lane_model_rows[lane] ? count : st->lane_model_rows[lane];
			for (index=0u; index<m; index++) {
				request->draft_tokens[index] = st->model_tokens[lane][index]; request->draft_path[index] = st->model_path[lane][index];
			}
			for (index=m; index<count; index++) {
				const uint32_t src = st->lane_source_end[lane] + 1u + ((index - m) % st->lane_distance[lane]);
				request->draft_tokens[index] = src <= st->lane_position[lane] ? tokens_ptr[src] : st->model_tokens[lane][src - (st->lane_position[lane] + 1u)];
			}
			request->draft_count = count; request->model_draft_rows = m; request->draft_class = st->lane_class[lane]; request->draft_source_end = st->lane_position[lane];
			request->draft_match = count > m ? st->lane_match[lane] : 0u; request->draft_expected = 1.0f + st->best_lane_expected[lane];
			request->draft_frame_ns = frame_ns; request->batch_model_backoff_tokens = 0u;
			if ( st->wave_wait_ns > 0.0f ) request->model_wait_ns = st->wave_wait_ns;
		}
		if ( count + 1u > stride ) stride = count + 1u;
	}
	engine->batch_verify_frames++;
	return(stride);
}

static uint32_t SparkModelBatchPickBatchLane(SparkModelBatchDraftPlanState *st, uint32_t lane_count, float raw_cost, float *expected_io, uint32_t *used_model_io) {
	float best_s = 0.0f;
	uint32_t lane,best_lane = lane_count;
	for (lane=0u; lane<lane_count; lane++)
		if ( st->alloc[lane] < st->lane_cap[lane] && st->next_survival[lane] > 0.0f && (st->lane_cost_cap[lane] == 0.0f || raw_cost <= st->lane_cost_cap[lane]) &&
			(st->next_survival[lane] > best_s || (st->next_survival[lane] == best_s && best_lane < lane_count && st->alloc[lane] < st->alloc[best_lane])) ) {
			best_s = st->next_survival[lane]; best_lane = lane;
		}
	if ( best_lane >= lane_count ) return(0u);
	st->alloc[best_lane]++;
	*expected_io += best_s;
	st->lane_expected[best_lane] += best_s;
	if ( st->lane_kind[best_lane] == 2u && st->alloc[best_lane] == 1u ) (*used_model_io)++;
	if ( st->alloc[best_lane] >= st->lane_cap[best_lane] ) st->next_survival[best_lane] = 0.0f;
	else if ( st->lane_kind[best_lane] == 1u )
		st->next_survival[best_lane] *= 1.0f - st->lane_hazard[best_lane][SparkSpeculationFrameDepthBucket(st->alloc[best_lane] + 1u)];
	else if ( st->alloc[best_lane] < st->lane_model_rows[best_lane] )
		st->next_survival[best_lane] = st->model_survival[best_lane][st->alloc[best_lane]];
	else
		st->next_survival[best_lane] *= 1.0f - st->lane_hazard[best_lane][SparkSpeculationFrameDepthBucket(st->alloc[best_lane] - st->lane_model_rows[best_lane] + 1u)];
	return(1u);
}

static uint32_t SparkModelBatchPlanBatchDrafts(SparkModelBatchEngine *engine, uint32_t lane_count) {
	SparkModelBatchDraftPlanState st;
	uint32_t lane,rows_left,draft_limit,context = 0u,allow_model_drafts = 0u;
	uint32_t step,avail_drafts = 0u,last_step = 0u,best_total = 0u,used_model = 0u,best_used_model = 0u;
	float expected,frame_ns,step_ns,cost_cap_ns = 0.0f,best_score = 0.0f,best_rate = 0.0f;
	if ( SparkModelBatchPlanLimits(engine,lane_count,&rows_left,&draft_limit) == 0u ) return(1u);
	if ( lane_count < SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS && rows_left > SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS - lane_count )
		rows_left = SPARK_MODEL_BATCH_VERIFY_GRAPH_ROWS - lane_count;
	if ( draft_limit > SPARK_SPECULATION_FRAME_PROBE_DRAFTS ) draft_limit = SPARK_SPECULATION_FRAME_PROBE_DRAFTS;
	memset(&st,0,sizeof(st));
	for (lane=0u; lane<lane_count; lane++) {
		const SparkModelBatchRequestState *request = &engine->requests[engine->scratch_request_slots[lane]];
		if ( request->prompt_token_count + request->generated_token_count > context ) context = request->prompt_token_count + request->generated_token_count;
	}
	if ( SparkModelBatchPrefetchBatchDrafts(engine,&st,lane_count,context,draft_limit,rows_left,&allow_model_drafts) == 0u ) return(1u);
	step_ns = SparkModelBatchBaselineStepCost(engine,lane_count,context);
	if ( step_ns == 0.0f ) step_ns = SparkSpeculationFrameBatchCost(&engine->frame_model,lane_count,lane_count,context);
	if ( !(step_ns > 0.0f) ) return(1u);
	if ( SparkModelBatchUnstartedPrefillWaiting(engine) != 0u ) cost_cap_ns = 2.0f * SparkSpeculationFrameBatchCost(&engine->frame_model,lane_count,lane_count,context);
	for (lane=0u; lane<lane_count; lane++) {
		const uint32_t slot = engine->scratch_request_slots[lane];
		SparkModelBatchRequestState *request = &engine->requests[slot];
		const uint32_t *tokens_ptr = SparkModelBatchRequestTokens(engine,slot);
		const uint32_t sampled = request->sampling.inverse_temperature != 0.0f ? 1u : 0u;
		SparkSpeculationLookupMatch match;
		uint32_t position = 0u,limit,has_match;
		request->draft_count = 0u; request->draft_tree = 0u; request->model_draft_rows = 0u; request->trace_draft_wait_ns = 0.0f;
		limit = SparkModelBatchLaneDraftLimit(engine,request,draft_limit < rows_left ? draft_limit : rows_left,&position);
		if ( limit == 0u ) continue;
		if ( limit > SPARK_SPECULATION_FRAME_MAX_DRAFTS ) limit = SPARK_SPECULATION_FRAME_MAX_DRAFTS;
		st.lane_position[lane] = position;
		if ( request->priority < engine->served_priority ) {
			const float chain = 8.0f * SparkSpeculationFrameTokenCost(&engine->frame_model,position + 1u > context ? position + 1u : context);
			if ( chain != 0.0f && (cost_cap_ns == 0.0f || chain < cost_cap_ns) ) st.lane_cost_cap[lane] = chain;
		}
		if ( st.lane_lookup_checked[lane] != 0u ) {
			has_match = st.lane_lookup_found[lane]; match = st.lane_lookup[lane];
		} else
			has_match = SparkModelBatchLookupFind(request,tokens_ptr,&match,0,0,0u);
		if ( has_match != 0u && (engine->draft_bridge == 0 || allow_model_drafts == 0u || match.match_length >= (lane_count >= 8u ? SPARK_MODEL_BATCH_MODEL_DRAFT_EXT_MIN_LOOKUP_MATCH : SPARK_MODEL_BATCH_MODEL_DRAFT_MIN_LOOKUP_MATCH)) )
			SparkModelBatchPrepLookupLane(engine,&st,lane,request,tokens_ptr,&match,position,sampled,limit);
		else if ( engine->draft_bridge != 0 && allow_model_drafts != 0u && lane_count <= SPARK_MODEL_BATCH_MODEL_DRAFT_LANES )
			SparkModelBatchPrepModelLane(engine,&st,lane,slot,request,tokens_ptr,position,sampled,limit);
		avail_drafts += st.lane_cap[lane];
	}
	if ( st.fetched_model != 0u && st.wave_wait_ns > 0.0f ) SparkModelBatchObserveBatchDraftWait(engine,st.wave_wait_ns,st.fetched_model);
	if ( lane_count >= 8u && engine->draft_bridge != 0 && step_ns >= 10.0e6f && rows_left > lane_count ) rows_left = lane_count;
	if ( avail_drafts > rows_left ) avail_drafts = rows_left;
	if ( SparkSpeculationFrameBatchObserved(&engine->frame_model,lane_count,context) == 0u && avail_drafts > 3u * lane_count ) avail_drafts = 3u * lane_count;
	expected = (float)lane_count;
	for (step=1u; step<=avail_drafts; step++) {
		const uint32_t total_rows = lane_count + step;
		const float raw_cost = SparkSpeculationFrameBatchCost(&engine->frame_model,lane_count,total_rows,context);
		float cost,wait_ns,rate,score;
		if ( !(raw_cost > 0.0f) || (cost_cap_ns != 0.0f && raw_cost > cost_cap_ns) || SparkModelBatchPickBatchLane(&st,lane_count,raw_cost,&expected,&used_model) == 0u )
			break;
		last_step = step;
		if ( SparkModelBatchVerifyRowBucketAligned(lane_count,total_rows) == 0u ) continue;
		cost = raw_cost < step_ns ? step_ns : raw_cost;
		wait_ns = used_model != 0u ? (st.wave_wait_ns > 0.0f ? st.wave_wait_ns : SparkModelBatchEstimateBatchDraftWaitNs(engine,used_model)) : 0.0f;
		rate = expected / (cost + wait_ns);
		if ( rate * step_ns < SPARK_SPECULATION_FRAME_MARGIN * (float)lane_count ) continue;
		score = SparkSpeculationFrameScore(rate,cost + wait_ns,step_ns,lane_count);
		if ( score > best_score ) {
			best_score = score; best_rate = rate; best_total = step; best_used_model = used_model; memcpy(st.best_alloc,st.alloc,sizeof(st.best_alloc));
			memcpy(st.best_lane_expected,st.lane_expected,sizeof(st.best_lane_expected));
		}
	}
	if ( best_total == 0u && last_step != 0u && last_step < lane_count ) {
		const float raw_cost = SparkSpeculationFrameBatchCost(&engine->frame_model,lane_count,lane_count + last_step,context);
		const float cost = raw_cost < step_ns ? step_ns : raw_cost;
		const float wait_ns = used_model != 0u ? (st.wave_wait_ns > 0.0f ? st.wave_wait_ns : SparkModelBatchEstimateBatchDraftWaitNs(engine,used_model)) : 0.0f;
		if ( raw_cost > 0.0f && cost + wait_ns > 0.0f ) {
			best_rate = expected / (cost + wait_ns); best_total = last_step; best_used_model = used_model; memcpy(st.best_alloc,st.alloc,sizeof(st.best_alloc));
			memcpy(st.best_lane_expected,st.lane_expected,sizeof(st.best_lane_expected));
		}
	}
	if ( best_total == 0u || best_rate * step_ns < SPARK_SPECULATION_FRAME_MARGIN * (float)lane_count ) {
		if ( st.fetched_model != 0u )
			for (lane=0u;
			lane<lane_count; lane++)
				if ( st.lane_model[lane] != 0u ) SparkModelBatchModelBatchBackoff(engine,&engine->requests[engine->scratch_request_slots[lane]]);
		if ( best_total != 0u ) engine->batch_draft_declined++;
		return(1u);
	}
	frame_ns = SparkSpeculationFrameBatchCost(&engine->frame_model,lane_count,lane_count + best_total,context);
	return(SparkModelBatchCommitBatchDrafts(engine,&st,lane_count,best_used_model,frame_ns));
}

static uint32_t SparkModelBatchPlanDrafts(SparkModelBatchEngine *engine, uint32_t lane_count) {
	SparkModelBatchPlan plan;
	uint32_t lane,rows_left,draft_limit,slot,count;
	for (lane=0u; lane<lane_count; lane++) {
		engine->scratch_prefill_counts[lane] = 0u; engine->requests[engine->scratch_request_slots[lane]].draft_count = 0u;
		engine->requests[engine->scratch_request_slots[lane]].model_draft_rows = 0u;
	}
	if ( engine->verify_capable == 0u || lane_count > SPARK_MODEL_BATCH_VERIFY_LANES || engine->scratch_row_capacity < lane_count || SparkModelBatchNeedsSingleStep(engine,lane_count) != 0u )
		return(1u);
	if ( lane_count > 1u ) return(SparkModelBatchPlanBatchDrafts(engine,lane_count));
	if ( SparkModelBatchPlanLimits(engine,1u,&rows_left,&draft_limit) == 0u ) return(1u);
	slot = engine->scratch_request_slots[0]; memset(&plan,0,sizeof(plan)); plan.lanes = 1u; plan.allow_model_drafts = 1u;
	if ( SparkModelBatchUnstartedPrefillWaiting(engine) != 0u )
		plan.cost_cap_ns = 2.0f * SparkSpeculationFrameSingleCost(&engine->frame_model,
			engine->requests[slot].prompt_token_count + engine->requests[slot].generated_token_count);
	count = SparkModelBatchPlanDraft(engine,&plan,&engine->requests[slot],slot,draft_limit < rows_left ? draft_limit : rows_left);
	if ( engine->decode_awaits_draft != 0u ) return(1u);
	engine->scratch_prefill_counts[0] = count;
	return(count + 1u);
}

static void SparkModelBatchBuildDecodeRows(SparkModelBatchEngine *engine, SparkModelServingSubmission *submission, uint32_t lane_count) {
	uint32_t block_remaining,chain_tokens,lane,remaining,row,slot,position,stride,wave,context = 0u,tree = 0u;
	float step_ns;
	SparkSpeculationTreeLayout layout;
	chain_tokens = 1u; stride = SparkModelBatchPlanDrafts(engine,lane_count);
	if ( engine->decode_awaits_draft != 0u ) return;
	engine->building_verify_frame = stride > 1u ? 1u : 0u;
	if ( stride > 1u && lane_count == 1u && engine->requests[engine->scratch_request_slots[0]].draft_tree != 0u ) {
		SparkModelBatchRequestState *request = &engine->requests[engine->scratch_request_slots[0]];
		if ( SparkModelBatchTreeLayout(engine,request,SparkModelBatchRequestTokens(engine,engine->scratch_request_slots[0]),
				request->prompt_token_count + request->generated_token_count - 1u,&layout) == SPARK_STATUS_OK ) tree = 1u;
				else request->draft_tree = 0u;
	}
	if ( stride == 1u && (engine->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN) != 0u &&
		SparkModelBatchNeedsSingleStep(engine,lane_count) == 0u ) { chain_tokens = engine->adapter_descriptor->max_output_token_count / lane_count;
		if ( chain_tokens == 0u ) chain_tokens = 1u;
		if ( chain_tokens > SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE ) chain_tokens = SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE;
	}
	for (lane=0u; lane<lane_count; lane++) {
		SparkModelBatchRequestState *request;
		uint32_t *tokens;
		slot = engine->scratch_request_slots[lane]; request = &engine->requests[slot]; tokens = SparkModelBatchRequestTokens(engine,slot);
		position = request->prompt_token_count + request->generated_token_count - 1u;
		if ( position + 1u > context ) context = position + 1u;
		remaining = request->output_token_budget - request->generated_token_count;
		if ( remaining < chain_tokens ) chain_tokens = remaining;
		remaining = engine->context_tokens - (request->prompt_token_count + request->generated_token_count);
		if ( remaining < chain_tokens ) chain_tokens = remaining;
		block_remaining = engine->cache_block_token_count - (position % engine->cache_block_token_count);
		if ( block_remaining < chain_tokens ) chain_tokens = block_remaining;
		SparkModelBatchInitializeLane(engine,&engine->scratch_lanes[lane],slot,position,tree != 0u ? layout.context : position + 1u + engine->scratch_prefill_counts[lane],tokens[position],SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN,SPARK_MODEL_SERVING_WORK_KIND_DECODE);
		request->cache_deferred_publication = 0u;
		if ( (engine->scratch_lanes[lane].flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u && (request->cache_decode_publication_closed != 0u || stride > 1u || SparkModelBatchDefersDecodePublication(engine) != 0u) ) {
			request->cache_deferred_publication = request->cache_decode_publication_closed == 0u ? 1u : 0u;
			engine->scratch_lanes[lane].flags &= ~(SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED);
			engine->scratch_lanes[lane].cache_publish_token_count = 0u;
			memset(&engine->scratch_lanes[lane].cache_publish_identity,0,sizeof(engine->scratch_lanes[lane].cache_publish_identity));
		} else if ( (engine->scratch_lanes[lane].flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u && engine->adapter_descriptor->cache_checkpoint_token_count != 0u && lane_count > 8u ) {
			engine->scratch_lanes[lane].flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS;
			engine->scratch_lanes[lane].flags &= ~SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED;
		}
	}
	step_ns = chain_tokens > 1u ? (lane_count > 1u ? SparkSpeculationFrameBatchStepCost(&engine->frame_model,lane_count,context) :
		SparkSpeculationFrameTokenCost(&engine->frame_model,context)) : 0.0f; if ( step_ns > 0.0f && (float)chain_tokens * step_ns > SPARK_MODEL_BATCH_CHAIN_BUDGET_NS )
		chain_tokens = step_ns >= SPARK_MODEL_BATCH_CHAIN_BUDGET_NS ? 1u : (uint32_t)(SPARK_MODEL_BATCH_CHAIN_BUDGET_NS / step_ns);
	if ( chain_tokens > 1u && engine->verify_capable != 0u && lane_count == 1u && step_ns >= 50000000.0f ) {
		const SparkModelBatchRequestState *req = &engine->requests[engine->scratch_request_slots[0]];
		if ( req->drafts_disabled == 0u && req->lookup.length >= 16u ) chain_tokens = 1u;
	}
	if ( chain_tokens > 1u && lane_count > 1u && engine->pipeline_depth == 1u && step_ns >= 100000000.0f ) chain_tokens = 1u;
	if ( chain_tokens > SPARK_MODEL_BATCH_PREFILL_WAIT_CHAIN_STEPS && SparkModelBatchPrefillWaiting(engine) != 0u )
		chain_tokens = SPARK_MODEL_BATCH_PREFILL_WAIT_CHAIN_STEPS;
	row = 0u;
	if ( tree != 0u ) {
		SparkModelBatchRequestState *request = &engine->requests[engine->scratch_request_slots[0]];
		const uint32_t *tokens = SparkModelBatchRequestTokens(engine,engine->scratch_request_slots[0]);
		position = request->prompt_token_count + request->generated_token_count - 1u;
		for (row=0u; row<=request->draft_count; row++) {
			engine->scratch_token_ids[row] = row == 0u ? tokens[position] : request->draft_tokens[row - 1u]; engine->scratch_row_lane_indices[row] = 0u;
			engine->scratch_row_positions[row] = position + layout.row[row].depth; engine->scratch_row_sequence_ids[row] = request->sequence_id;
			engine->scratch_row_slots[row] = layout.row[row].slot; engine->scratch_row_parent_rows[row] = request->draft_parent_rows[row];
		}
		submission->flags |= SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE;
	} else
	for (wave=0u;
	wave<stride; wave++)
		for (lane=0u;
		lane<lane_count; lane++) {
			SparkModelBatchRequestState *request;
			uint32_t *tokens;
			if ( wave > engine->scratch_prefill_counts[lane] ) continue;
			slot = engine->scratch_request_slots[lane]; request = &engine->requests[slot]; tokens = SparkModelBatchRequestTokens(engine,slot);
			position = request->prompt_token_count + request->generated_token_count - 1u;
			engine->scratch_token_ids[row] = wave == 0u ? tokens[position] : request->draft_tokens[wave - 1u]; engine->scratch_row_lane_indices[row] = lane;
			engine->scratch_row_positions[row] = position + wave; engine->scratch_row_sequence_ids[row] = request->sequence_id; row++;
		}
	engine->building_verify_frame = 0u; submission->row_count = row; submission->token_count = row; submission->new_token_count = row;
	submission->tokens_per_sequence = stride > 1u ? stride : chain_tokens;
	if ( stride > 1u ) submission->flags |= SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY;
}

static void SparkModelBatchBuildControlLanes(SparkModelBatchEngine *engine, uint32_t lane_count,uint32_t work_kind) {
	uint32_t lane,slot,position;
	for (lane=0u; lane<lane_count; lane++) {
		SparkModelBatchRequestState *request;
		slot = engine->scratch_request_slots[lane]; request = &engine->requests[slot]; position = SparkModelBatchRequestContextTokenCount(engine,request,work_kind,0u);
		SparkModelBatchInitializeLane(engine,&engine->scratch_lanes[lane],slot,position,position,0u,0u,work_kind);
	}
}

static void SparkModelBatchFinishSubmissionShape(SparkModelBatchEngine *engine, SparkModelServingSubmission *submission) {
	uint64_t latest = 0u;
	uint32_t lane,every;
	submission->token_ids = submission->row_count != 0u ? engine->scratch_token_ids : 0;
	submission->row_lane_indices = submission->row_count != 0u ? engine->scratch_row_lane_indices : 0;
	submission->row_positions = submission->row_count != 0u ? engine->scratch_row_positions : 0;
	submission->row_sequence_ids = submission->row_count != 0u ? engine->scratch_row_sequence_ids : 0;
	submission->row_slots = submission->row_count != 0u && (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? engine->scratch_row_slots : 0;
	submission->row_parent_rows = submission->row_count != 0u && (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? engine->scratch_row_parent_rows : 0;
	submission->cache_block_identity_count = engine->scratch_block_identity_count;
	submission->cache_block_identities = engine->scratch_block_identity_count != 0u ? engine->scratch_block_identities : 0;
	every = submission->lane_count != 0u && (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL || submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE) ? 1u : 0u;
	for (lane=0u; lane<submission->lane_count; lane++) {
		const SparkModelBatchRequestState *request = &engine->requests[engine->scratch_request_slots[lane]];
		if ( request->priority > submission->priority ) submission->priority = request->priority;
		if ( request->deadline_ns == 0u ) every = 0u;
		else if ( request->deadline_ns > latest )
			latest = request->deadline_ns;
	}
	submission->deadline_time_ns = every != 0u ? latest : 0u;
}

static uint32_t SparkModelBatchBuildSubmission(SparkModelBatchEngine *engine, uint32_t work_kind, SparkModelServingSubmission *submission) {
	uint32_t lane_count;
	lane_count = SparkModelBatchSelectRequests(engine,work_kind);
	if ( lane_count == 0u ) return(0u);
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) (void)SparkModelBatchAssignPrefillCounts(engine,lane_count);
	SparkModelBatchInitializeSubmission(engine,submission,work_kind,lane_count);
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) {
		SparkModelBatchBuildPrefillRows(engine,submission,lane_count);
		if ( lane_count == 1u && SparkModelBatchDeferring(&engine->requests[engine->scratch_request_slots[0]]) != 0u )
			submission->flags |= SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER;
	} else if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE )
		SparkModelBatchBuildDecodeRows(engine,submission,lane_count);
	else
		SparkModelBatchBuildControlLanes(engine,lane_count,work_kind);
	SparkModelBatchFinishSubmissionShape(engine,submission);
	return(lane_count);
}

static void SparkModelBatchRecordAdmission(SparkModelBatchEngine *engine,SparkModelBatchRequestState *request,uint32_t work_kind) {
	request->prefix_isolated = 0u;
	if ( request->first_dispatch_ns == 0u ) request->first_dispatch_ns = request->inflight_since_ns;
	if ( work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL || request->prefix_outcome_recorded != 0u || request->computed_prompt_token_count != request->cache_prefix_token_count )
		return;
	request->prefix_outcome_recorded = 1u;
	if ( request->cache_prefix_token_count == 0u ) { engine->prefix_miss_count++; return; }
	engine->prefix_hit_count++; engine->prefix_hit_token_count += request->cache_prefix_token_count;
}

static void SparkModelBatchRecordTiming(SparkModelBatchSubmissionState *state, const SparkModelServingSubmission *submission, uint64_t dispatch_ns) {
	uint32_t lane;
	state->dispatched_ns = dispatch_ns; state->rows = submission->row_count; state->steps = submission->tokens_per_sequence; state->context = 0u;
	state->clean = submission->lane_count != 0u ? 1u : 0u;
	for (lane=0u; lane<submission->lane_count; lane++) {
		if ( submission->lanes[lane].context_token_count > state->context ) state->context = submission->lanes[lane].context_token_count;
		if ( (submission->lanes[lane].flags & (SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH)) != 0u ) state->clean = 0u;
	}
}

static void SparkModelBatchObserveCost(SparkModelBatchEngine *engine,
	const SparkModelBatchSubmissionState *submission, const SparkModelServingCompletion *completion) {
	const uint64_t ns = completion->service_time_ns;
	const float token_ns = SparkSpeculationFrameTokenCost(&engine->frame_model,submission->context);
	if ( ns == 0u ) return;
	if ( submission->lane_count != 1u ) {
		if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && submission->verify == 0u && submission->rows == submission->lane_count )
			SparkSpeculationFrameObserveBatchStep(&engine->frame_model,submission->lane_count,submission->steps,submission->context,ns);
		else if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && submission->verify != 0u )
			SparkSpeculationFrameObserveBatchFrame(&engine->frame_model,submission->lane_count,submission->rows,submission->context,ns);
		return;
	}
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && submission->verify != 0u ) {
		engine->frame_timed[SparkSpeculationFrameRowBucket(submission->rows)]++; engine->frame_ns[SparkSpeculationFrameRowBucket(submission->rows)] += ns;
		SparkSpeculationFrameObserveFrame(&engine->frame_model,submission->rows,submission->context,ns);
	} else if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && submission->rows == 1u )
		SparkSpeculationFrameObserveChain(&engine->frame_model,submission->steps,submission->context,ns);
	else if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && submission->clean != 0u &&
		engine->frame_timed[SparkSpeculationFrameRowBucket(submission->rows)] == 0u && token_ns > 0.0f && (float)ns <= 2.0f * (float)submission->rows * token_ns )
		SparkSpeculationFrameObserveFrame(&engine->frame_model,submission->rows,submission->context,ns);
}

static void SparkModelBatchTraceStep(SparkModelBatchEngine *engine, const SparkModelBatchSubmissionState *submission, const SparkModelServingCompletion *completion) {
	const char *kind;
	uint32_t kept;
	if ( engine->verify_capable == 0u || submission->lane_count != 1u ||
		(submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE && submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL) ) return;
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ) {
		kind = "prefill"; kept = submission->rows;
	} else if ( submission->verify != 0u ) {
		kind = "verify"; kept = SparkModelServingCompletionKeptRows(completion,0u);
	} else { kind = submission->steps > 1u ? "chain" : "single"; kept = submission->steps; }
	fprintf(stderr,"batch_step kind=%s request=%llu rows=%u steps=%u drafts=%u trunk=%u tree=%u kept=%u match=%u class=%u expect=%.2f predict_ms=%.2f service_ms=%.2f wall_ms=%.2f context=%u gap_ms=%.2f draft_wait_ms=%.2f\n",
		kind,(unsigned long long)submission->trace_request_id,submission->rows,submission->steps,submission->trace_drafts,submission->trace_trunk,submission->tree,kept,submission->trace_match,submission->trace_class,
		(double)submission->trace_expected,(double)submission->trace_frame_ns / 1e6,(double)completion->service_time_ns / 1e6,
		(double)(SparkMonotonicNs() - submission->dispatched_ns) / 1e6,submission->context,(double)submission->trace_gap_ns / 1e6,
		(double)submission->trace_draft_wait_ns / 1e6);
	engine->requests[SparkModelBatchSubmissionRequestSlots(engine,submission)[0]].trace_completed_ns = SparkMonotonicNs();
}

static void SparkModelBatchRecordSubmission(SparkModelBatchEngine *engine, SparkModelBatchSubmissionState *state, uint32_t lane_count) {
	uint32_t *request_slots,*prefill_counts, lane,inflight_state;
	uint64_t now_ns = SparkMonotonicNs();
	request_slots = SparkModelBatchSubmissionRequestSlots(engine,state); prefill_counts = SparkModelBatchSubmissionPrefillCounts(engine,state);
	state->lane_count = lane_count; state->submission_id = engine->next_submission_id;
	state->trace_request_id = engine->requests[engine->scratch_request_slots[0]].request_id;
	state->trace_drafts = state->verify != 0u ? engine->scratch_prefill_counts[0] : 0u;
	state->tree = state->verify != 0u ? engine->requests[engine->scratch_request_slots[0]].draft_tree : 0u;
	state->trace_trunk = state->tree != 0u ? engine->requests[engine->scratch_request_slots[0]].draft_trunk_rows : state->trace_drafts;
	state->trace_class = state->verify != 0u ? engine->requests[engine->scratch_request_slots[0]].draft_class : 0u;
	state->trace_match = state->verify != 0u ? engine->requests[engine->scratch_request_slots[0]].draft_match : 0u;
	state->trace_expected = state->verify != 0u ? engine->requests[engine->scratch_request_slots[0]].draft_expected : 0.0f;
	state->trace_frame_ns = state->verify != 0u ? engine->requests[engine->scratch_request_slots[0]].draft_frame_ns : 0.0f; {
		const SparkModelBatchRequestState *traced = &engine->requests[engine->scratch_request_slots[0]];
		state->trace_gap_ns = traced->trace_completed_ns != 0u && now_ns > traced->trace_completed_ns ? (float)(now_ns - traced->trace_completed_ns) : 0.0f;
		state->trace_draft_wait_ns = traced->trace_draft_wait_ns;
	}
	inflight_state = SparkModelBatchInflightStateForWork(state->work_kind);
	for (lane=0u; lane<lane_count; lane++) {
		request_slots[lane] = engine->scratch_request_slots[lane];
		if ( state->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE ) SparkModelBatchReleaseDraftAnswers(engine,request_slots[lane]);
		prefill_counts[lane] = state->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL || state->verify != 0u ? engine->scratch_prefill_counts[lane] : 0u;
		engine->requests[request_slots[lane]].state = inflight_state;
		engine->requests[request_slots[lane]].cache_pending_token_count = engine->scratch_lanes[lane].cache_publish_token_count;
		engine->requests[request_slots[lane]].cache_pending_resume = (engine->scratch_lanes[lane].flags &
			(SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS)) == SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH ? 1u : 0u;
		engine->requests[request_slots[lane]].cache_pending_staged = (engine->scratch_lanes[lane].flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED) != 0u ? 1u : 0u;
		engine->requests[request_slots[lane]].busy_retry_backoff_ms = 0u; engine->requests[request_slots[lane]].busy_retry_not_before_ns = 0u;
		engine->requests[request_slots[lane]].inflight_since_ns = now_ns;
	}
	engine->inflight_submission_count++; engine->inflight_kv_page_count = engine->selected_kv_page_count;
}

static SparkStatus SparkModelBatchDispatchKind(SparkModelBatchEngine *engine, uint32_t work_kind, uint32_t *dispatched_out) {
	SparkModelBatchSubmissionState *state;
	SparkModelServingSubmission submission;
	SparkStatus status;
	uint32_t lane_count;
	uint64_t now_ns,dispatch_ns,floor;
	*dispatched_out = 0u;
	now_ns = SparkMonotonicNs();
	if ( engine->circuit_open_until_ns != 0u && now_ns < engine->circuit_open_until_ns ) {
		engine->next_progress_ns = engine->circuit_open_until_ns; SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if ( SparkModelPipelineClientAllRanksReady(engine->pipeline) == 0u ) SPARK_FAIL(SPARK_STATUS_BUSY);
	state = SparkModelBatchReserveSubmission(engine,work_kind);
	if ( state == 0 ) SPARK_FAIL(SPARK_STATUS_BUSY);
	floor = SparkModelPipelineClientSubmissionFloor(engine->pipeline);
	if ( engine->next_submission_id < floor ) engine->next_submission_id = floor;
	engine->next_submission_id++;
	if ( engine->next_submission_id == 0u ) {
		state->active = 0u; engine->next_submission_id--; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	engine->selection_pending = 0u; engine->decode_awaits_draft = 0u; lane_count = SparkModelBatchBuildSubmission(engine,work_kind,&submission);
	if ( engine->decode_awaits_draft != 0u ) {
		engine->selection_pending = 0u; state->active = 0u; engine->next_submission_id--;
		return(SPARK_STATUS_PENDING);
	}
	SparkModelBatchCommitSelection(engine);
	if ( lane_count == 0u ) {
		state->active = 0u; engine->next_submission_id--; SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	dispatch_ns = SparkMonotonicNs(); status = SparkModelPipelineClientSubmit(engine->pipeline,&submission);
	if ( status != SPARK_STATUS_OK ) {
		state->active = 0u; engine->next_submission_id--;
		if ( status != SPARK_STATUS_BUSY ) engine->consecutive_pipeline_failures++;
		if ( engine->consecutive_pipeline_failures >= 8u ) {
			fprintf(stderr,"batch circuit open: %u consecutive pipeline failures; dispatch suspended 15s\n", (unsigned)engine->consecutive_pipeline_failures);
			engine->circuit_open_until_ns = SparkMonotonicNs() + UINT64_C(15000000000); engine->consecutive_pipeline_failures = 0u;
		}
		SPARK_RETURN(status);
	}
	if ( engine->circuit_open_until_ns != 0u ) engine->circuit_open_until_ns = 0u;
	engine->consecutive_pipeline_failures = 0u; state->verify = (submission.flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u ? 1u : 0u;
	SparkModelBatchRecordTiming(state,&submission,dispatch_ns); SparkModelBatchRecordSubmission(engine,state,lane_count);
	*dispatched_out = 1u;
	return SPARK_STATUS_OK;
}

static uint32_t SparkModelBatchChooseWorkKind(SparkModelBatchEngine *engine) {
	SparkModelBatchRequestState *request;
	uint32_t available_by_kind[5],available_unbound_prefill,available_unbound_background,decode_yields,index,inflight_by_kind[5],kind,maximum_by_kind[5],minimum_by_kind[5],pending_prefill,prefill_yields,queued_by_kind[5],remaining_prompt;
	memset(available_by_kind,0,sizeof(available_by_kind)); available_unbound_prefill = engine->free_resident_slot_count;
	available_unbound_background = SparkModelBatchBackgroundRoom(engine);
	prefill_yields = SparkModelBatchBackgroundYields(engine,SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	decode_yields = SparkModelBatchBackgroundYields(engine,SPARK_MODEL_SERVING_WORK_KIND_DECODE); pending_prefill = 0u;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		request = &engine->requests[index];
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL || request->state == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT ) pending_prefill++;
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL ) {
			if ( SparkModelBatchInteractive(request) == 0u && prefill_yields != 0u ) continue;
			if ( request->resident_sequence_slot == SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ) {
				if ( available_unbound_prefill == 0u || (SparkModelBatchInteractive(request) == 0u && available_unbound_background == 0u) ) continue;
				available_unbound_prefill--;
				if ( SparkModelBatchInteractive(request) == 0u ) available_unbound_background--;
			}
			remaining_prompt = request->prompt_token_count - request->computed_prompt_token_count;
			available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] = remaining_prompt <= UINT32_MAX - available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] ? available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] + remaining_prompt : UINT32_MAX;
		} else if ( request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE ) {
			if ( SparkModelBatchInteractive(request) != 0u || decode_yields == 0u ) available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE]++;
		} else if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE )
			available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_RELEASE]++;
		else if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH )
			available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH]++;
	}
	if ( engine->decode_barrier_closed != 0u && pending_prefill == 0u && available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] != 0u ) {
		engine->decode_barrier_closed = 0u;
		fprintf(stderr,"batch engine DEBUG decode-after-prefill barrier open: ready_decode=%u monotonic_ns=%llu\n",available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE],(unsigned long long)SparkMonotonicNs());
	}
	if ( engine->decode_barrier_closed != 0u ) available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = 0u;
	memset(minimum_by_kind,0,sizeof(minimum_by_kind)); minimum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] = 1u;
	minimum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = 1u; minimum_by_kind[SPARK_MODEL_SERVING_WORK_KIND_RELEASE] = 1u;
	SparkModelBatchCountDispatchableRequests(engine,queued_by_kind); SparkModelBatchCountInflightSubmissions(engine,inflight_by_kind);
	memset(maximum_by_kind,0,sizeof(maximum_by_kind));
	for (kind=SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind<=SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH; kind++)
		maximum_by_kind[kind] = SparkModelBatchMaximumLaneCount(engine,kind);
	for (kind=SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind<=SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH; kind++) {
		if ( SparkModelBatchSchedulerPlanMixedLaneCount(queued_by_kind,maximum_by_kind,inflight_by_kind,kind,SparkModelBatchDispatchCapacity(engine)) == 0u )
			available_by_kind[kind] = 0u;
	}
	if ( engine->pipeline_depth == 1u ) {
		if ( inflight_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] != 0u ) available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_PREFILL] = 0u;
		if ( inflight_by_kind[SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH] != 0u ) available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = 0u;
	}
	if ( engine->decode_held != 0u || SparkModelBatchSchedulerDecodeWaveOpen(inflight_by_kind,engine->pipeline_depth) == 0u )
		available_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] = 0u;
	return(SparkModelBatchSchedulerChooseWorkKind(available_by_kind,minimum_by_kind,engine->admission_open,engine->inflight_submission_count,engine->submission_capacity,&engine->next_work_kind,engine->work_kind_bypass_counts));
}

static uint64_t SparkModelBatchInflightBudget(const SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request) {
	if ( request->defer_end == 0u || request->computed_prompt_token_count > request->defer_end ) return(engine->inflight_budget_ns);
	return(engine->inflight_budget_ns + (uint64_t)request->defer_end * SPARK_MODEL_BATCH_ENGINE_STREAMED_INFLIGHT_NS_PER_TOKEN);
}

static void SparkModelBatchExpireStalledRequests(SparkModelBatchEngine *engine) {
	struct timespec timestamp = {0,0};
	uint64_t now = 0ull;
	uint32_t index,state;
	if ( clock_gettime(CLOCK_MONOTONIC,&timestamp) == 0 ) now = (uint64_t)timestamp.tv_sec * UINT64_C(1000000000) + (uint64_t)timestamp.tv_nsec;
	if ( now == 0ull ) return;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		state = engine->requests[index].state;
		if ( state != SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT && state != SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT ) continue;
		if ( engine->requests[index].inflight_since_ns == 0ull ) engine->requests[index].inflight_since_ns = now;
		else if ( engine->requests[index].expired == 0u && now - engine->requests[index].inflight_since_ns >
		          SparkModelBatchInflightBudget(engine,&engine->requests[index]) ) { fprintf(stderr,
			    "batch request expired id=%llu state=%u; the client gets BUSY now, the slot is released when its in-flight submission completes\n",
			    (unsigned long long)engine->requests[index].request_id, state);
			    engine->requests[index].expired = 1u; engine->requests[index].cancel_pending = 1u;
			SparkModelBatchEmit(engine,&engine->requests[index], SPARK_MODEL_BATCH_EVENT_ERROR,SPARK_STATUS_BUSY,0u,0u,0,0u);
		}
	}
}

static void SparkModelBatchFailIdleRequests(SparkModelBatchEngine *engine, SparkStatus status) {
	uint32_t index,state;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		state = engine->requests[index].state;
		if ( state != SPARK_MODEL_BATCH_REQUEST_FREE && state != SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT && state != SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT && state != SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT && state != SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT )
			SparkModelBatchFailRequest(engine,&engine->requests[index],status);
	}
}

static void SparkModelBatchRefreshContextLimit(SparkModelBatchEngine *engine) {
	SparkModelPipelineClientView view;
	SparkModelBatchRequestState *request;
	uint32_t index,limit;
	memset(&view,0,sizeof(view));
	if ( SparkModelPipelineClientGetView(engine->pipeline,&view) != SPARK_STATUS_OK || view.max_sequence_positions == 0u ) return;
	limit = view.max_sequence_positions < engine->max_context_tokens ? view.max_sequence_positions : engine->max_context_tokens;
	if ( limit == engine->context_tokens ) return;
	engine->context_tokens = limit;
	fprintf(stderr,"batch engine context limit %u positions (smallest adapter limit %u, configured %u)\n",limit,view.max_sequence_positions,engine->max_context_tokens);
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		request = &engine->requests[index];
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_FREE || request->state == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT )
			continue;
		if ( request->prompt_token_count > limit || request->output_token_budget > limit - request->prompt_token_count )
			SparkModelBatchFailRequest(engine,request,SPARK_STATUS_CAPACITY_EXCEEDED);
	}
}

static SparkStatus SparkModelBatchKeepPrefixIndex(SparkModelBatchEngine *engine) {
	uint32_t count = 0u,imported = 0u,skipped = 0u;
	SparkStatus status;
	if ( engine->prefix_index_scratch != 0 && SparkPrefixCacheExportCommitted(&engine->prefix_cache,engine->prefix_index_scratch,engine->prefix_cache_entry_capacity,&count) != SPARK_STATUS_OK )
		count = 0u;
	status = SparkPrefixCacheReset(&engine->prefix_cache);
	if ( status == SPARK_STATUS_OK && count != 0u )
		status = SparkPrefixCacheImportCommitted(&engine->prefix_cache,engine->prefix_index_scratch,count,&imported,&skipped);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	engine->prefix_index_reimported_record_count += imported; fprintf(stderr,"batch engine prefix index kept records=%u reimported=%u\n",count,imported);
	return SPARK_STATUS_OK;
}

static SparkStatus SparkModelBatchInvalidateEngineSession(SparkModelBatchEngine *engine) {
	uint32_t index;
	if ( engine->inflight_submission_count != 0u ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		SparkModelBatchRequestState *request = &engine->requests[index];
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_FREE ) continue;
		SparkModelBatchReleaseResidentSlot(engine,request); request->resident_bound = 0u;
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE ) { SparkModelBatchEmitTerminal(engine,request); continue; }
		if ( request->cancel_pending != 0u ) { SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED,SPARK_STATUS_OK); continue; }
		if ( request->generated_token_count != 0u ) { SparkModelBatchFailRequest(engine,request,SPARK_STATUS_IO_ERROR); continue; }
		request->computed_prompt_token_count = 0u; request->defer_decided = 0u; request->defer_end = 0u; request->cache_prefix_token_count = 0u;
		request->cache_published_token_count = 0u; request->cache_lookup_epoch = 0u; request->prefix_outcome_recorded = 0u;
		SparkSha256Initialize(&request->cache_published_digest_context); request->busy_restore_count = 0u; request->inflight_since_ns = 0ull;
		request->state = SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL;
	}
	return(SparkModelBatchKeepPrefixIndex(engine));
}

static void SparkModelBatchImportPeerPrefixes(SparkModelBatchEngine *engine) {
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	struct stat info;
	uint32_t peer,count,imported,skipped;
	const char *reason;
	SparkStatus status;
	if ( engine->prefix_index_loaded == 0u || engine->prefix_index_scratch == 0 ) return;
	SparkModelBatchPrefixIndexDigest(engine,digest);
	for (peer=0u; peer<engine->peer_prefix_index_count; peer++) {
		if ( stat(engine->peer_prefix_index_paths[peer],&info) != 0 ||
			(engine->peer_prefix_index_stamps[peer][0] == (uint64_t)info.st_ino && engine->peer_prefix_index_stamps[peer][1] == (uint64_t)info.st_mtime &&
			 engine->peer_prefix_index_stamps[peer][2] == (uint64_t)info.st_size) ) continue;
			 count = imported = skipped = 0u; reason = 0;
		status = SparkPrefixIndexFileRead(engine->peer_prefix_index_paths[peer],digest,engine->cache_block_token_count,engine->prefix_index_scratch,engine->prefix_cache_entry_capacity,&count,&reason);
		if ( status == SPARK_STATUS_OK ) status = SparkPrefixCacheImportCommitted(&engine->prefix_cache,engine->prefix_index_scratch,count,&imported,&skipped);
		if ( status != SPARK_STATUS_OK ) {
			fprintf(stderr,"batch engine peer prefix index refused path=%s reason=%s status=%s\n",engine->peer_prefix_index_paths[peer],reason != 0 ? reason : "io",SparkStatusToString(status));
			continue;
		}
		engine->peer_prefix_index_stamps[peer][0] = (uint64_t)info.st_ino; engine->peer_prefix_index_stamps[peer][1] = (uint64_t)info.st_mtime;
		engine->peer_prefix_index_stamps[peer][2] = (uint64_t)info.st_size; engine->peer_prefix_import_count++; engine->peer_prefix_imported_record_count += imported;
		if ( imported != 0u ) {
			engine->prefix_index_dirty = 1u;
			fprintf(stderr,"batch engine peer prefix index path=%s records=%u imported=%u skipped=%u\n",engine->peer_prefix_index_paths[peer],count,imported,skipped);
		}
	}
}

static void SparkModelBatchLogFrames(SparkModelBatchEngine *engine) {
	char line[1536];
	size_t used;
	uint32_t bucket;
	engine->frame_logged = engine->verify_lane_count;
	used = (size_t)snprintf(line,sizeof(line),"batch_speculation frames=%llu drafted=%llu kept_drafts=%llu tree_frames=%llu tree_branch_frames=%llu tree_branch_kept=%llu batch_frames=%llu batch_declined=%llu chain_token_ms=%.1f single_ms=%.1f buckets",
		(unsigned long long)engine->verify_lane_count,(unsigned long long)engine->draft_token_count,(unsigned long long)engine->accepted_draft_token_count,
		(unsigned long long)engine->tree_frames,(unsigned long long)engine->tree_branch_frames,(unsigned long long)engine->tree_branch_accepted,
		(unsigned long long)engine->batch_verify_frames,(unsigned long long)engine->batch_draft_declined,
		SparkSpeculationFrameTokenCost(&engine->frame_model,2048u) / 1e6,SparkSpeculationFrameSingleCost(&engine->frame_model,2048u) / 1e6);
	for (bucket=0u; bucket<SPARK_SPECULATION_FRAME_ROW_BUCKETS && used < sizeof(line); bucket++)
		if ( engine->frame_count[bucket] != 0u )
			used += (size_t)snprintf(line + used,sizeof(line) - used," r%u:n=%llu,rows=%.1f,kept=%.1f,ms=%.1f",SparkSpeculationFrameRowBucketLimit(bucket),
				(unsigned long long)engine->frame_count[bucket],(double)engine->frame_rows[bucket] / (double)engine->frame_count[bucket],
				(double)engine->frame_kept[bucket] / (double)engine->frame_count[bucket],
				engine->frame_timed[bucket] != 0u ? (double)engine->frame_ns[bucket] / (double)engine->frame_timed[bucket] / 1e6 : 0.0);
	if ( engine->draft_bridge != 0 && used < sizeof(line) )
		used += (size_t)snprintf(line + used,sizeof(line) - used," model rounds=%llu frames=%llu drafted=%llu kept_drafts=%llu extended=%llu extension_drafts=%llu extension_kept=%llu declined=%llu unavailable=%llu backoffs=%llu failed=%llu abandoned=%llu wait_ms=%.2f",
			(unsigned long long)engine->model_draft_rounds,(unsigned long long)engine->model_draft_frames,(unsigned long long)engine->model_draft_tokens,
			(unsigned long long)engine->model_draft_accepted,(unsigned long long)engine->model_extension_frames,(unsigned long long)engine->model_extension_tokens,
			(unsigned long long)engine->model_extension_accepted,(unsigned long long)engine->model_draft_declined,(unsigned long long)engine->model_draft_unavailable,
			(unsigned long long)engine->model_draft_backoffs,(unsigned long long)engine->model_draft_failures,(unsigned long long)engine->model_draft_abandoned,
			engine->model_draft_rounds != 0u ? (double)engine->model_draft_wait_us / (double)engine->model_draft_rounds / 1e3 : 0.0);
			fprintf(stderr,"%s\n",line);
}

static void SparkModelBatchPeriodicWork(SparkModelBatchEngine *engine) {
	uint64_t now = SparkMonotonicNs();
	if ( engine->peer_prefix_index_count != 0u && now >= engine->peer_prefix_next_import_ns ) {
		SparkModelBatchImportPeerPrefixes(engine); engine->peer_prefix_next_import_ns = now + SPARK_MODEL_BATCH_PEER_PREFIX_INTERVAL_NS;
	}
	if ( now >= engine->next_status_ns && (engine->live_request_count == 0u || engine->context_tokens == 0u || now >= engine->next_status_ns + 15u * SPARK_MODEL_BATCH_STATUS_INTERVAL_NS) ) {
		if ( engine->verify_lane_count >= engine->frame_logged + 64u ) SparkModelBatchLogFrames(engine);
		(void)SparkModelPipelineClientRequestStatus(engine->pipeline); engine->next_status_ns = now + SPARK_MODEL_BATCH_STATUS_INTERVAL_NS;
	}
	if ( now >= engine->prefix_index_next_save_ns && engine->prefix_index_dirty != 0u &&
		(engine->live_request_count == 0u || now >= engine->prefix_index_next_save_ns + 6u * SPARK_MODEL_BATCH_PREFIX_INDEX_SAVE_INTERVAL_NS) ) {
		SparkModelBatchSavePrefixIndex(engine,now); engine->prefix_index_next_save_ns = now + SPARK_MODEL_BATCH_PREFIX_INDEX_SAVE_INTERVAL_NS;
	}
}

static void SparkModelBatchObserveSession(SparkModelBatchEngine *engine) {
	const uint64_t session_fingerprint = SparkModelPipelineClientSessionFingerprint(engine->pipeline);
	SparkStatus status;
	if ( engine->observed_control_generation == 0u ) engine->observed_control_generation = session_fingerprint;
	if ( session_fingerprint == engine->observed_control_generation ) return;
	status = SparkModelBatchInvalidateEngineSession(engine);
	if ( status != SPARK_STATUS_OK ) {
		if ( engine->failed_status == SPARK_STATUS_OK )
			fprintf(stderr,"batch engine session changed %llu -> %llu with %u submissions in flight; the engine fails\n",
				(unsigned long long)engine->observed_control_generation, (unsigned long long)session_fingerprint, engine->inflight_submission_count);
		SparkModelBatchSetFailed(engine,status);
		return;
	}
	fprintf(stderr,"batch engine session changed %llu -> %llu; resident bindings and pipeline transactions invalidated\n",
		(unsigned long long)engine->observed_control_generation, (unsigned long long)session_fingerprint);
		engine->observed_control_generation = session_fingerprint;
}

SparkStatus SparkModelBatchEngineProgress(SparkModelBatchEngine *engine, uint32_t maximum_new_submission_count) {
	SparkStatus status;
	uint32_t bypass_counts[5],dispatched,kind,misses,rotation,step;
	if ( engine == 0 || maximum_new_submission_count == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	engine->next_progress_ns = 0u; engine->decode_held = 0u; SparkModelBatchCollectDraft(engine); (void)SparkModelPipelineClientRecover(engine->pipeline);
	SparkModelBatchObserveSession(engine); status = SparkModelPipelineClientProgress(engine->pipeline,engine->maximum_messages_per_rank);
	if ( status != SPARK_STATUS_OK ) {
		if ( status != SPARK_STATUS_IO_ERROR ) { SparkModelBatchSetFailed(engine,status); SparkModelBatchFailIdleRequests(engine,status); }
		SPARK_RETURN(status);
	}
	SparkModelBatchObserveSession(engine);
	if ( engine->failed_status != SPARK_STATUS_OK ) {
		if ( engine->failed_status != SPARK_STATUS_IO_ERROR ) SparkModelBatchFailIdleRequests(engine,(SparkStatus)engine->failed_status);
		return((SparkStatus)engine->failed_status);
	}
	SparkModelBatchRefreshContextLimit(engine); SparkModelBatchExpireStalledRequests(engine); SparkModelBatchRefreshInflightKvPageCount(engine);
	SparkModelBatchPeriodicWork(engine); step = 0u; misses = 0u;
	while ( step < maximum_new_submission_count && engine->inflight_submission_count < SparkModelBatchDispatchCapacity(engine) && misses < 3u ) {
		rotation = engine->next_work_kind; memcpy(bypass_counts,engine->work_kind_bypass_counts,sizeof(bypass_counts)); kind = SparkModelBatchChooseWorkKind(engine);
		if ( kind == 0u ) break;
		status = SparkModelBatchDispatchKind(engine,kind,&dispatched);
		if ( status == SPARK_STATUS_PENDING ) {
			engine->next_work_kind = rotation; memcpy(engine->work_kind_bypass_counts,bypass_counts,sizeof(bypass_counts)); engine->decode_held = 1u;
			continue;
		}
		if ( status == SPARK_STATUS_BUSY ) break;
		if ( status == SPARK_STATUS_NOT_FOUND ) { misses++; continue; }
		if ( status != SPARK_STATUS_OK ) {
			if ( status == SPARK_STATUS_IO_ERROR ) break;
			SparkModelBatchSetFailed(engine,status); SparkModelBatchFailIdleRequests(engine,status); SPARK_RETURN(status);
		}
		step++; misses = 0u;
	}
	if ( step == maximum_new_submission_count && engine->inflight_submission_count < SparkModelBatchDispatchCapacity(engine) ) engine->next_progress_ns = 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineCloseAdmission(SparkModelBatchEngine *engine) {
	if ( engine == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	engine->admission_open = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineReopenAdmission(SparkModelBatchEngine *engine) {
	if ( engine == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( engine->failed_status != SPARK_STATUS_OK && engine->failed_status != SPARK_STATUS_IO_ERROR && engine->pipeline != 0 &&
		SparkModelPipelineClientSessionFingerprint(engine->pipeline) == engine->failed_session_fingerprint ) return((SparkStatus)engine->failed_status);
	engine->admission_open = 1u; engine->failed_status = SPARK_STATUS_OK;
	if ( engine->pipeline != 0 ) (void)SparkModelPipelineClientRecover(engine->pipeline);
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelBatchEngineBeginShutdown(SparkModelBatchEngine *engine) {
	SparkModelBatchRequestState *request;
	uint32_t index;
	if ( engine == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	engine->admission_open = 0u;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		request = &engine->requests[index];
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_FREE ) continue;
		if ( request->state == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_RELEASE_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT || request->state == SPARK_MODEL_BATCH_REQUEST_COMPLETING )
			request->cancel_pending = 1u;
		else if ( request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_RELEASE ) {
			request->terminal_event_kind = SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED; request->terminal_status = SPARK_STATUS_OK;
		} else
			SparkModelBatchQueueTerminal(engine,request,SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED,SPARK_STATUS_OK);
	}
	return(engine->live_request_count == 0u ? SPARK_STATUS_OK : SPARK_STATUS_PENDING);
}

SparkStatus SparkModelBatchEngineGetPollDescriptors(const SparkModelBatchEngine *engine,
	SparkModelResidentClientPollDescriptor *descriptors, uint32_t descriptor_capacity, uint32_t *descriptor_count_out) {
	SparkStatus status;
	uint32_t events = 0u;
	int fd = -1;
	if ( engine == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkModelPipelineClientGetPollDescriptors(engine->pipeline,descriptors,descriptor_capacity,descriptor_count_out);
	if ( status != SPARK_STATUS_OK || engine->draft_ask_count == 0u || SparkDraftBridgePoll(engine->draft_bridge,&fd,&events,0) == 0u || fd < 0 ) SPARK_RETURN(status);
	if ( *descriptor_count_out >= descriptor_capacity ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(&descriptors[*descriptor_count_out],0,sizeof(descriptors[0])); descriptors[*descriptor_count_out].abi_version = SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION;
	descriptors[*descriptor_count_out].descriptor_bytes = SPARK_MODEL_RESIDENT_CLIENT_POLL_DESCRIPTOR_BYTES; descriptors[*descriptor_count_out].fd = fd;
	descriptors[*descriptor_count_out].events = ((events & SPARK_DRAFT_BRIDGE_POLL_READ) != 0u ? SPARK_MODEL_RESIDENT_CLIENT_POLL_READ : 0u) |
		((events & SPARK_DRAFT_BRIDGE_POLL_WRITE) != 0u ? SPARK_MODEL_RESIDENT_CLIENT_POLL_WRITE : 0u);
	(*descriptor_count_out)++;
	return SPARK_STATUS_OK;
}

static void SparkModelBatchCountStates(const SparkModelBatchEngine *engine, SparkModelBatchEngineView *view) {
	uint32_t index;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		if ( engine->requests[index].state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL ) view->queued_prefill_count++;
		if ( engine->requests[index].state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE ) view->ready_decode_count++;
	}
}

static void SparkModelBatchCopyMeasurements(const SparkModelBatchEngine *engine, SparkModelBatchEngineView *view) {
	memcpy(view->rejected_submission_count_by_status,engine->rejected_submission_count_by_status,sizeof(view->rejected_submission_count_by_status));
	view->rejected_lane_count = engine->rejected_lane_count; view->prefix_hit_count = engine->prefix_hit_count; view->prefix_miss_count = engine->prefix_miss_count;
	view->prefix_hit_token_count = engine->prefix_hit_token_count; view->stale_prefix_recompute_count = engine->stale_prefix_recompute_count;
	view->stale_prefix_isolation_count = engine->stale_prefix_isolation_count; view->first_token_count = engine->first_token_count;
	view->queue_ns_total = engine->queue_ns_total; view->prefill_ns_total = engine->prefill_ns_total; view->ttft_ns_total = engine->ttft_ns_total;
	view->ttft_ns_maximum = engine->ttft_ns_maximum;
}

void SparkModelBatchEngineSeedSubmissionId(SparkModelBatchEngine *engine, uint64_t next_submission_id) {
	uint64_t floor;
	if ( engine == 0 || next_submission_id == 0u ) return;
	if ( next_submission_id > engine->next_submission_id ) engine->next_submission_id = next_submission_id;
	floor = SparkModelPipelineClientSubmissionFloor(engine->pipeline);
	if ( engine->next_submission_id < floor ) engine->next_submission_id = floor;
}

uint64_t SparkModelBatchEnginePeekSubmissionId(const SparkModelBatchEngine *engine) {
	return(engine == 0 ? 0u : engine->next_submission_id);
}

uint64_t SparkModelBatchEngineSessionFingerprint(const SparkModelBatchEngine *engine) {
	return(engine == 0 ? 1u : SparkModelPipelineClientSessionFingerprint(engine->pipeline));
}

uint64_t SparkModelBatchEngineFreeSlotTokenWords(const SparkModelBatchEngine *engine) {
	uint64_t held = 0u,index;
	uint32_t slot;
	if ( engine == 0 ) return(0u);
	for (slot=engine->free_request_head; slot != SPARK_MODEL_BATCH_NO_SLOT && slot < engine->request_capacity; slot=engine->requests[slot].next_free_slot) {
		const uint32_t *tokens = &engine->request_token_storage[(uint64_t)slot * engine->max_context_tokens];
		for (index=0u; index<engine->max_context_tokens; index++) held += tokens[index] != 0u ? 1u : 0u;
		for (index=0u; engine->lookup_chain != 0 && index<engine->max_context_tokens; index++)
			held += engine->lookup_chain[(uint64_t)slot * engine->max_context_tokens + index] != 0u ? 1u : 0u;
		for (index=0u; engine->lookup_heads != 0 && index<SPARK_MODEL_BATCH_LOOKUP_BUCKETS; index++)
			held += engine->lookup_heads[(uint64_t)slot * SPARK_MODEL_BATCH_LOOKUP_BUCKETS + index] != 0u ? 1u : 0u;
	}
	return(held);
}

uint32_t SparkModelBatchEngineAllRanksReady(const SparkModelBatchEngine *engine) {
	return(engine == 0 ? 0u : SparkModelPipelineClientAllRanksReady(engine->pipeline));
}

SparkStatus SparkModelBatchEngineGetView(const SparkModelBatchEngine *engine, SparkModelBatchEngineView *view) {
	SparkStatus status;
	uint32_t index;
	if ( engine == 0 || view == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(view,0,sizeof(*view)); view->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION; view->descriptor_bytes = SPARK_MODEL_BATCH_ENGINE_VIEW_BYTES;
	view->admission_open = engine->admission_open; view->request_capacity = engine->request_capacity; view->live_request_count = engine->live_request_count;
	view->inflight_submission_count = engine->inflight_submission_count; view->inflight_kv_lane_count = 0u;
	for (index=0u; index<engine->submission_capacity; index++)
		if ( engine->submissions[index].active != 0u && engine->submissions[index].work_kind != SPARK_MODEL_SERVING_WORK_KIND_RELEASE )
			view->inflight_kv_lane_count += engine->submissions[index].lane_count;
	view->inflight_kv_page_count = engine->inflight_kv_page_count; view->kv_physical_page_capacity = engine->kv_physical_page_capacity;
	view->kv_logical_page_capacity = engine->kv_logical_page_capacity; view->failed_status = engine->failed_status; view->context_limit = engine->context_tokens;
	view->cache_block_token_count = engine->cache_block_token_count; view->submitted_request_count = engine->submitted_request_count;
	view->completed_request_count = engine->completed_request_count; view->cancelled_request_count = engine->cancelled_request_count;
	view->emitted_token_count = engine->emitted_token_count; SparkModelBatchCopyMeasurements(engine,view); SparkModelBatchCountStates(engine,view);
	SparkPrefixIndexWriterSample((SparkPrefixIndexWriter *)&engine->prefix_index_writer,&view->prefix_index_save_count,&view->prefix_index_save_failure_count,&view->prefix_index_write_ns_total,&view->prefix_index_write_ns_maximum);
	view->prefix_index_export_ns_maximum = engine->prefix_index_export_ns_maximum; view->prefix_index_loaded_record_count = engine->prefix_index_loaded_record_count;
	view->prefix_index_refused_count = engine->prefix_index_refused_count; view->prefix_index_reimported_record_count = engine->prefix_index_reimported_record_count;
	view->peer_prefix_import_count = engine->peer_prefix_import_count; view->peer_prefix_imported_record_count = engine->peer_prefix_imported_record_count;
	view->speculative_verify_lane_count = engine->verify_lane_count; view->speculative_draft_token_count = engine->draft_token_count;
	view->speculative_accepted_token_count = engine->accepted_draft_token_count; view->speculative_tree_frame_count = engine->tree_frames;
	view->speculative_tree_branch_frame_count = engine->tree_branch_frames; view->speculative_tree_branch_accepted_count = engine->tree_branch_accepted;
	status = SparkModelPipelineClientGetView(engine->pipeline,&view->pipeline); SPARK_RETURN(status);
}

SparkStatus SparkModelBatchEngineCacheStateBegin(SparkModelBatchEngine *engine, const uint32_t *prompt_token_ids, uint32_t token_count,
	const SparkModelServingCacheIdentity *identity, SparkModelBatchCacheState *state) {
	SparkModelResidentCacheProbeReport report;
	SparkModelPipelineClientView view;
	SparkPrefixCacheLookup lookup;
	SparkSha256Context context;
	SparkStatus status;
	uint32_t rank;
	if ( engine == 0 || state == 0 || token_count == 0u || (prompt_token_ids == 0) == (identity == 0) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( engine->probe_active != 0u ) SPARK_FAIL(SPARK_STATUS_BUSY);
	memset(state,0,sizeof(*state)); state->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION; state->descriptor_bytes = (uint32_t)sizeof(*state);
	state->cache_block_token_count = engine->cache_block_token_count; state->cache_checkpoint_token_count = engine->adapter_descriptor->cache_checkpoint_token_count;
	if ( prompt_token_ids != 0 ) {
		state->prompt_token_count = token_count; memset(&lookup,0,sizeof(lookup));
		status = SparkPrefixCacheProbePrompt(&engine->prefix_cache,UINT64_MAX,prompt_token_ids,token_count,&lookup);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		state->matched_token_count = lookup.matched_token_count;
		state->resume_token_count = state->cache_checkpoint_token_count != 0u && lookup.matched_token_count != 0u ?
			SparkPrefixCacheResumeTokenCount(&engine->prefix_cache,prompt_token_ids,lookup.matched_token_count) : lookup.matched_token_count;
		if ( lookup.matched_token_count == 0u ) return(SPARK_STATUS_OK);
		SparkSha256Initialize(&context); SparkModelBatchDigestTokens(&context,prompt_token_ids,lookup.matched_token_count);
		SparkModelBatchFinalizeIdentity(&context,&state->identity); state->probed_token_count = lookup.matched_token_count;
	} else { state->identity = *identity; state->probed_token_count = token_count; }
	status = SparkModelPipelineClientGetView(engine->pipeline,&view);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	state->rank_count = view.rank_count;
	for (rank=0u; rank<view.rank_count && rank<SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT; rank++)
		engine->probe_generations[rank] = SparkModelPipelineClientGetRankCacheProbe(engine->pipeline,rank,&report) == SPARK_STATUS_OK ? report.generation : 0u;
	if ( SparkModelPipelineClientCacheProbe(engine->pipeline,&state->identity,state->probed_token_count) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_BUSY);
	engine->probe_state = *state; engine->probe_active = 1u;
	return(SPARK_STATUS_PENDING);
}

SparkStatus SparkModelBatchEngineCacheStatePoll(SparkModelBatchEngine *engine, SparkModelBatchCacheState *state) {
	SparkModelResidentCacheProbeReport report;
	SparkModelBatchCacheState *probe;
	uint32_t rank,reported = 0u,failed = 0u,held = UINT32_MAX,resident = UINT32_MAX,saved = UINT32_MAX,resume = UINT32_MAX,reread = UINT32_MAX;
	if ( engine == 0 || state == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( engine->probe_active == 0u ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	probe = &engine->probe_state;
	for (rank=0u; rank<probe->rank_count && rank<SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT; rank++) {
		if ( SparkModelPipelineClientGetRankCacheProbe(engine->pipeline,rank,&report) != SPARK_STATUS_OK || report.generation == engine->probe_generations[rank] ||
			report.token_count != probe->probed_token_count || memcmp(&report.identity,&probe->identity,sizeof(report.identity)) != 0 ) continue;
			reported++;
		failed += report.status != (uint32_t)SPARK_STATUS_OK ? 1u : 0u; held = report.probe.held_token_count < held ? report.probe.held_token_count : held;
		resident = report.probe.resident_token_count < resident ? report.probe.resident_token_count : resident;
		saved = report.probe.saved_token_count < saved ? report.probe.saved_token_count : saved;
		resume = report.probe.state_token_count < resume ? report.probe.state_token_count : resume;
		reread = report.probe.read_token_count < reread ? report.probe.read_token_count : reread;
	}
	probe->reported_rank_count = reported; probe->failed_rank_count = failed; probe->held_token_count = reported != 0u ? held : 0u;
	probe->resident_token_count = reported != 0u ? resident : 0u; probe->saved_token_count = reported != 0u ? saved : 0u;
	probe->state_token_count = reported != 0u ? resume : 0u; probe->read_token_count = reported != 0u ? reread : 0u;
	*state = *probe;
	if ( reported < probe->rank_count ) return(SPARK_STATUS_PENDING);
	engine->probe_active = 0u;
	return SPARK_STATUS_OK;
}

void SparkModelBatchEngineCacheStateEnd(SparkModelBatchEngine *engine) {
	if ( engine != 0 ) engine->probe_active = 0u;
}

SparkStatus SparkModelBatchEngineGetRankStatus(const SparkModelBatchEngine *engine, uint32_t rank_index, SparkModelResidentStatusReport *report) {
	if ( engine == 0 || report == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SparkModelPipelineClientGetRankStatus(engine->pipeline,rank_index,report));
}

const SparkModelServingAdapterDescriptor *SparkModelBatchEngineGetAdapterDescriptor(const SparkModelBatchEngine *engine) {
	return(engine != 0 ? engine->adapter_descriptor : 0);
}

static uint64_t SparkModelBatchWorkDeadlineNs(const SparkModelBatchEngine *engine) {
	uint64_t deadline,candidate,budget;
	uint32_t index;
	deadline = SparkModelPipelineClientNextProgressNs(engine->pipeline);
	if ( deadline != 0u ) return(deadline);
	if ( engine->failed_status != SPARK_STATUS_OK ) return(0u);
	deadline = engine->next_progress_ns;
	for (index=SparkModelBatchNextLive(engine,0u); index<engine->request_capacity; index=SparkModelBatchNextLive(engine,index + 1u)) {
		const SparkModelBatchRequestState *request = &engine->requests[index];
		if ( request->state != SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT && request->state != SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT ) continue;
		budget = SparkModelBatchInflightBudget(engine,request);
		candidate = budget < UINT64_MAX - request->inflight_since_ns ? request->inflight_since_ns + budget + 1u : UINT64_MAX;
		if ( deadline == 0u || candidate < deadline ) deadline = candidate;
	}
	return(deadline);
}

uint64_t SparkModelBatchEngineNextProgressNs(const SparkModelBatchEngine *engine) {
	uint64_t deadline,draft = 0u;
	if ( engine == 0 ) return(0u);
	deadline = SparkModelBatchWorkDeadlineNs(engine);
	if ( engine->draft_ask_count == 0u || SparkDraftBridgePoll(engine->draft_bridge,0,0,&draft) == 0u ) return(deadline);
	if ( draft == 0u ) draft = 1u;
	return(deadline == 0u || draft < deadline ? draft : deadline);
}
