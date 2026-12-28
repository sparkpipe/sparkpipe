#pragma once

#include "sparkpipe/spark_model_batch_engine.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_error_site.h"
#include <inttypes.h>
#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "model_batch_scheduler.h"
#define SparkModelBatchCacheDemandAdditional mbe_kv_dmd_add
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
_Static_assert(SPARK_STATUS_MAXIMUM < SPARK_MODEL_BATCH_ENGINE_STATUS_COUNTER_COUNT,
	"every status must have its own rejection counter");
_Static_assert(SPARK_MODEL_BATCH_MODEL_DRAFT_LANES <= SPARK_DRAFT_BRIDGE_MAX_PIPELINE,
	"model draft lanes must fit bridge pipeline");
typedef struct SparkModelBatchRequestState {
	uint32_t state, generation, next_free_slot, priority, stop_token_count, stop_token_ids[
		SPARK_MODEL_BATCH_ENGINE_MAX_REQUEST_STOP_TOKEN_COUNT];
	uint64_t deadline_ns;
	uint32_t prompt_token_count, computed_prompt_token_count, generated_token_count, output_token_budget,
		cancel_pending, expired, resident_bound, busy_restore_count;
	uint64_t busy_since_ns;
	uint32_t prefill_span_limit, busy_retry_backoff_ms;
	uint64_t busy_retry_not_before_ns;
	uint32_t resident_sequence_slot, reserved_kv_page_count, reserved_shared_block_count, terminal_event_kind,
		terminal_status, scheduling_bypass_count;
	uint32_t cache_prefix_token_count, cache_matched_token_count, cache_published_token_count,
		cache_pending_token_count, cache_pending_resume, cache_pending_staged;
	uint32_t cache_staged_token_count, cache_deferred_publication, cache_decode_publication_closed;
	uint64_t cache_lookup_epoch, inflight_since_ns, accepted_ns, first_dispatch_ns, restore_since_ns, restore_wait_ns,
		background_wait_ns, background_wait_until_ns;
	uint32_t stale_prefix_recompute_count, prefix_outcome_recorded, prefix_isolated;
	uint64_t request_id, sequence_id;
	SparkModelServingCacheIdentity cache_prefix_identity;
	uint32_t restore_hint_sent;
	SparkModelServingCacheIdentity cache_published_identity;
	SparkSha256Context cache_published_digest_context;
	uint32_t draft_count, drafts_disabled, cache_point_count, cache_points[SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS],
		cache_point_min_advance, model_draft_rows;
	uint32_t draft_class, draft_match, high_prior_alpha;
	float draft_expected, draft_frame_ns, draft_path[SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	uint32_t draft_source_end, draft_run_drafts, draft_run_source, draft_proven, draft_rejected_source;
	SparkSpeculationHazard draft_hazards[SPARK_SPECULATION_FRAME_CLASSES];
	uint32_t draft_tokens[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE], draft_tree, draft_trunk_rows;
	uint32_t draft_parent_rows[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	uint32_t draft_node_classes[SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE];
	float model_rate_tokens, model_rate_ns, model_rate_frames, model_wait_ns, trace_draft_wait_ns;
	uint64_t trace_completed_ns;
	uint32_t model_backoff_until, model_backoff_tokens, batch_model_backoff_until, batch_model_backoff_tokens,
		model_failure_tokens;
	SparkSpeculationLookupIndex lookup;
	SparkRowSampling sampling;
	SparkModelBatchRequestHandle handle;
	uint32_t defer_end, defer_decided;
}
SparkModelBatchRequestState;

typedef struct SparkModelBatchCacheDemand {
	uint32_t page_count;
}
SparkModelBatchCacheDemand;

typedef struct SparkModelBatchSubmissionState {
	uint32_t active, slot_index, work_kind, lane_count, result_received, admitted, result_status, verify;
	uint64_t submission_id, dispatched_ns;
	uint32_t clean, rows, steps, context;
	uint64_t trace_request_id;
	uint32_t trace_drafts, trace_trunk, tree, trace_class, trace_match;
	float trace_expected, trace_frame_ns, trace_gap_ns, trace_draft_wait_ns;
	uint64_t behind_ns, behind_until_ns;
}
SparkModelBatchSubmissionState;

typedef struct SparkModelBatchDraftAsk {
	uint64_t request_id, started_ns;
	uint32_t generation, slot, position, open;
}
SparkModelBatchDraftAsk;

typedef struct SparkModelBatchDraftAnswer {
	SparkDraftBridgeNode * nodes;
	uint64_t request_id, collected_ns;
	uint32_t generation, slot, position, node_count, held, usable, declined;
	float wait_ns;
}
SparkModelBatchDraftAnswer;

typedef struct SparkModelBatchDraftPlanState {
	uint8_t lane_kind[SPARK_MODEL_BATCH_VERIFY_LANES], lane_model[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint8_t lane_lookup_checked[SPARK_MODEL_BATCH_VERIFY_LANES], lane_lookup_found[SPARK_MODEL_BATCH_VERIFY_LANES];
	SparkSpeculationLookupMatch lane_lookup[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_cap[SPARK_MODEL_BATCH_VERIFY_LANES], lane_model_rows[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_position[SPARK_MODEL_BATCH_VERIFY_LANES], lane_source_end[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_distance[SPARK_MODEL_BATCH_VERIFY_LANES], lane_match[SPARK_MODEL_BATCH_VERIFY_LANES];
	uint32_t lane_class[SPARK_MODEL_BATCH_VERIFY_LANES], alloc[SPARK_MODEL_BATCH_VERIFY_LANES], best_alloc[
		SPARK_MODEL_BATCH_VERIFY_LANES], fetched_model;
	uint32_t model_tokens[SPARK_MODEL_BATCH_VERIFY_LANES][SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	float model_path[SPARK_MODEL_BATCH_VERIFY_LANES][SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	float model_survival[SPARK_MODEL_BATCH_VERIFY_LANES][SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	float lane_hazard[SPARK_MODEL_BATCH_VERIFY_LANES][SPARK_SPECULATION_FRAME_DEPTH_BUCKETS];
	float lane_cost_cap[SPARK_MODEL_BATCH_VERIFY_LANES], next_survival[SPARK_MODEL_BATCH_VERIFY_LANES];
	float lane_expected[SPARK_MODEL_BATCH_VERIFY_LANES], best_lane_expected[SPARK_MODEL_BATCH_VERIFY_LANES],
		wave_wait_ns;
}
SparkModelBatchDraftPlanState;

struct SparkModelBatchEngine {
	SparkModelPipelineClient * pipeline;
	const SparkModelServingAdapterDescriptor * adapter_descriptor;
	SparkModelBatchEventFunction event_function;
	void * event_context;
	SparkModelBatchRequestState * requests;
	uint64_t * live_slots;
	SparkModelBatchSubmissionState * submissions;
	uint32_t * request_token_storage, *resident_slot_next, *submission_request_slots, *submission_prefill_counts,
		verify_capable, tree_capable, tree_slot_grain;
	uint32_t * lookup_heads, *lookup_chain;
	uint64_t verify_lane_count, frame_count[SPARK_SPECULATION_FRAME_ROW_BUCKETS], frame_rows[
		SPARK_SPECULATION_FRAME_ROW_BUCKETS];
	uint64_t frame_kept[SPARK_SPECULATION_FRAME_ROW_BUCKETS], frame_timed[SPARK_SPECULATION_FRAME_ROW_BUCKETS],
		frame_ns[SPARK_SPECULATION_FRAME_ROW_BUCKETS];
	uint64_t frame_logged, draft_token_count, accepted_draft_token_count;
	SparkDraftBridge * draft_bridge;
	uint32_t draft_depth, draft_wait_ms;
	float draft_min_confidence, draft_rate_floor;
	uint64_t model_draft_rounds, model_draft_failures, model_draft_declined, batch_verify_frames,
		batch_draft_declined, model_draft_frames, model_draft_tokens;
	uint64_t model_draft_accepted, model_extension_frames, model_extension_tokens, model_extension_accepted,
		model_draft_wait_us, model_draft_unavailable;
	uint64_t model_draft_backoffs, tree_frames, tree_branch_frames, tree_branch_accepted, model_draft_abandoned;
	SparkModelBatchDraftAsk draft_asks[SPARK_MODEL_BATCH_MODEL_DRAFT_LANES];
	uint32_t draft_ask_head, draft_ask_count;
	uint64_t draft_wave_started_ns, draft_wave_tick_ns;
	float batch_draft_wait_ns, batch_draft_wait_lanes;
	SparkModelBatchDraftAnswer draft_answers[SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE];
	uint32_t decode_awaits_draft, decode_held, selection_pending, selection_state, selection_count;
	SparkDraftBridgeNode * draft_node_storage;
	SparkDraftBridgeNode * draft_discard_nodes;
	SparkModelBatchDraftPlanState *draft_plan_scratch;
	const SparkDraftBridgeNode * draft_nodes;
	uint32_t draft_node_count;
	uint32_t draft_trunk_nodes[SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH + 1u];
	float model_depth_predicted[SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH], model_depth_observed[
		SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH];
	SparkModelServingLane * scratch_lanes;
	uint32_t * scratch_token_ids, *scratch_row_lane_indices;
	uint64_t * scratch_row_positions, *scratch_row_sequence_ids;
	uint32_t * scratch_row_slots, *scratch_row_parent_rows;
	SparkModelServingCacheIdentity * scratch_block_identities;
	uint32_t scratch_block_identity_capacity, max_ipc_block_identities;
	uint32_t scratch_block_identity_count, *scratch_request_slots, *scratch_request_order,
		scratch_request_order_count, *scratch_prefill_counts, *reserved_blocks;
	uint32_t * shared_block_users, *demand_block_marks, *scratch_shared_blocks;
	SparkPrefixCacheEntry * prefix_cache_entries;
	SparkPrefixCacheSequenceBinding * prefix_cache_bindings;
	uint32_t * prefix_entry_hash_heads, *prefix_binding_lookup_hash_heads, *prefix_binding_sequence_hash_heads;
	SparkPrefixCache prefix_cache;
	SparkSpeculationFrameModel frame_model;
	uint32_t building_verify_frame, served_priority, request_capacity, resident_sequence_capacity, max_context_tokens,
		context_tokens;
	uint64_t inflight_budget_ns;
	uint32_t max_prefill_rows, max_shared_prefill_rows, streamed_min_tokens, deferring_slot, deferring_generation,
		max_active_sequence_count, scratch_row_capacity;
	uint32_t submission_capacity, pipeline_depth, maximum_messages_per_rank, stop_token_count;
	uint32_t stop_token_ids[SPARK_MODEL_BATCH_ENGINE_MAX_STOP_TOKEN_COUNT +
		SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_EOS_TOKEN_COUNT];
	uint32_t free_request_head, free_resident_slot_head, free_resident_slot_count, next_request_scan, admission_open,
		decode_barrier_closed;
	uint64_t next_progress_ns;
	uint32_t live_request_count, inflight_submission_count, failed_status;
	uint64_t failed_session_fingerprint;
	uint32_t consecutive_pipeline_failures;
	uint64_t circuit_open_until_ns, observed_control_generation;
	char prefix_index_path[SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	SparkPrefixIndexWriter prefix_index_writer;
	SparkPrefixCacheCommittedRecord * prefix_index_scratch;
	uint32_t prefix_index_dirty, prefix_index_loaded;
	uint64_t prefix_index_next_save_ns, prefix_index_export_ns_maximum, prefix_index_loaded_record_count,
		prefix_index_refused_count;
	uint64_t prefix_index_reimported_record_count;
	char peer_prefix_index_paths[SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX][SPARK_PREFIX_INDEX_FILE_PATH_BYTES];
	uint64_t peer_prefix_index_stamps[SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX][3];
	uint32_t peer_prefix_index_count;
	uint64_t peer_prefix_next_import_ns, peer_prefix_import_count, peer_prefix_imported_record_count, next_status_ns;
	uint32_t next_work_kind, work_kind_bypass_counts[5], cache_block_token_count, prefix_cache_entry_capacity,
		prefix_cache_binding_capacity, kv_logical_page_capacity;
	uint32_t kv_physical_page_capacity, reserved_block_stride, shared_block_count, demand_block_epoch,
		inflight_kv_page_count, reserved_kv_page_count;
	uint32_t selected_kv_page_count, max_concurrent_prefill_rows, active_prefill_budget;
	uint64_t cache_publication_epoch, next_submission_id, submitted_request_count, completed_request_count,
		cancelled_request_count, emitted_token_count;
	uint64_t rejected_submission_count_by_status[SPARK_MODEL_BATCH_ENGINE_STATUS_COUNTER_COUNT], rejected_lane_count,
		prefix_hit_count, prefix_miss_count;
	uint64_t restore_hint_count, restore_hint_dropped_count;
	uint32_t probe_active;
	SparkModelBatchCacheState probe_state;
	uint64_t probe_generations[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT], cache_resume_unmarked_count,
		cache_resume_superseded_count, prefix_hit_token_count;
	uint64_t stale_prefix_recompute_count, stale_prefix_isolation_count, first_token_count, queue_ns_total,
		prefill_ns_total, ttft_ns_total, ttft_ns_maximum;
};

static uint32_t SparkModelBatchMultiplyFits(uint32_t left, uint32_t right) {
	return (left == 0u || right <= UINT32_MAX / left ? 1u : 0u);
}

uint32_t SparkSchedCacheLanes(uint32_t maximum_lane_count, uint32_t physical_page_capacity, uint32_t
	inflight_page_count) {
	uint32_t available;
	if (maximum_lane_count == 0u || physical_page_capacity == 0u) return (physical_page_capacity == 0u ?
		maximum_lane_count : 0u);
	available = inflight_page_count < physical_page_capacity ? physical_page_capacity - inflight_page_count : 0u;
	return (maximum_lane_count < available ? maximum_lane_count : available);
}

uint32_t SparkSchedDemandFits(uint32_t physical_page_capacity, uint32_t used_page_count, uint32_t
	additional_page_count) {
	if (physical_page_capacity == 0u) return (1u);
	return (used_page_count <= physical_page_capacity && additional_page_count <= physical_page_capacity -
		used_page_count ? 1u : 0u);
}

uint32_t SparkSchedPageCount(uint32_t block_token_count, uint32_t prompt_token_count, uint32_t output_token_budget)
	{
	uint32_t processed_token_count, required_page_count;
	if (block_token_count == 0u || prompt_token_count == 0u || output_token_budget == 0u || output_token_budget - 1u
		> UINT32_MAX - prompt_token_count)
	return (UINT32_MAX);
	processed_token_count = prompt_token_count + output_token_budget - 1u;
	required_page_count = (processed_token_count / block_token_count) + (processed_token_count % block_token_count !=
		0u ? 1u : 0u);
	if (output_token_budget > 1u && prompt_token_count % block_token_count != 0u && required_page_count <
		prompt_token_count / block_token_count + 2u)
	required_page_count = prompt_token_count / block_token_count + 2u;
	return (required_page_count);
}

uint32_t SparkSchedFitsPages(uint32_t block_token_count,
uint32_t physical_page_capacity, uint32_t prompt_token_count, uint32_t output_token_budget) {
	if (block_token_count == 0u || physical_page_capacity == 0u) return (1u);
	return (SparkModelBatchSchedulerRequestPageCount(block_token_count, prompt_token_count, output_token_budget) <=
		physical_page_capacity ? 1u : 0u);
}

uint32_t SparkSchedMixedLanes(const uint32_t queued_by_kind[5], const uint32_t maximum_by_kind[5],
	const uint32_t inflight_by_kind[5], uint32_t selected_kind, uint32_t submission_capacity)
{
	uint32_t inflight = 0u;
	uint32_t kind;
	if (!queued_by_kind || !maximum_by_kind || !inflight_by_kind || !submission_capacity)
		return 0u;
	if (selected_kind < SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
		selected_kind > SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH)
		return 0u;
	if (!queued_by_kind[selected_kind] || !maximum_by_kind[selected_kind])
		return 0u;
	for (kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind <= SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH; kind++)
		inflight += inflight_by_kind[kind];
	if (inflight >= submission_capacity)
		return 0u;
	return queued_by_kind[selected_kind] < maximum_by_kind[selected_kind]
		? queued_by_kind[selected_kind] : maximum_by_kind[selected_kind];
}

uint32_t SparkSchedPipeDepth(uint32_t capability_flags, uint32_t stage_count, uint32_t parallel_group_size) {
	if (stage_count == 0u) return (1u);
	if ((capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u && parallel_group_size != 0u)
	return (stage_count / parallel_group_size != 0u ? stage_count / parallel_group_size : 1u);
	if ((capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u) return (1u);
	return (stage_count);
}

uint32_t SparkSchedWaveOpen(const uint32_t inflight_by_kind[5], uint32_t pipeline_depth) {
	return (inflight_by_kind[SPARK_MODEL_SERVING_WORK_KIND_DECODE] < pipeline_depth ? 1u : 0u);
}

static uint32_t mbe_sched_min_for(const SparkSchedWork *work, uint32_t kind)
{
	return work->minimum[kind] != 0u ? work->minimum[kind] : 1u;
}

static uint32_t mbe_sched_kind_ready(const SparkSchedWork *work, uint32_t kind, uint32_t bypass_cnt, uint32_t lim)
{
	const uint32_t minimum = mbe_sched_min_for(work, kind);
	if (work->queued[kind] == 0u)
		return 0u;
	if (kind >= SPARK_MODEL_SERVING_WORK_KIND_RELEASE || !work->admission_open || !work->inflight)
		return 1u;
	return work->queued[kind] >= minimum || bypass_cnt >= lim ? 1u : 0u;
}

static void mbe_sched_reset_bypass(const SparkSchedWork *work, uint32_t bypass[5])
{
	uint32_t kind;
	for (kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind <= SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH; kind++) {
		const uint32_t min_k = mbe_sched_min_for(work, kind);
		const uint32_t clear = !work->queued[kind] || work->queued[kind] >= min_k || !work->admission_open;
		if (clear || !work->inflight || kind >= SPARK_MODEL_SERVING_WORK_KIND_RELEASE)
			bypass[kind] = 0u;
	}
}

static void mbe_sched_inc_bypass(const SparkSchedWork *work, uint32_t selected, uint32_t bypass[5])
{
	uint32_t kind;
	if (!work->admission_open || !work->inflight)
		return;
	for (kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL; kind <= SPARK_MODEL_SERVING_WORK_KIND_DECODE; kind++) {
		const uint32_t min_k = mbe_sched_min_for(work, kind);
		if (kind != selected && work->queued[kind] != 0u && work->queued[kind] < min_k && bypass[kind] != UINT32_MAX)
			bypass[kind]++;
	}
}

uint32_t SparkSchedPickKind(const SparkSchedWork *work, uint32_t *next_work_kind, uint32_t bypass_count_by_kind[5])
{
	uint32_t offset;
	uint32_t selected = 0u;
	uint32_t start;
	uint32_t lim;
	if (!work || !work->queued || !work->minimum)
		return 0u;
	if (!next_work_kind || !bypass_count_by_kind)
		return 0u;
	start = *next_work_kind;
	if (start < SPARK_MODEL_SERVING_WORK_KIND_PREFILL || start > SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH)
		start = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	lim = work->bypass_limit != 0u ? work->bypass_limit : 1u;
	mbe_sched_reset_bypass(work, bypass_count_by_kind);
	for (offset = 0u; offset < 4u && selected == 0u; offset++) {
		const uint32_t kind = ((start - 1u + offset) % 4u) + 1u;
		if (mbe_sched_kind_ready(work, kind, bypass_count_by_kind[kind], lim) != 0u)
			selected = kind;
	}
	mbe_sched_inc_bypass(work, selected, bypass_count_by_kind);
	if (selected != 0u) {
		bypass_count_by_kind[selected] = 0u;
		*next_work_kind = selected == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH
			? SPARK_MODEL_SERVING_WORK_KIND_PREFILL : selected + 1u;
	}
	return selected;
}

static uint32_t SparkModelBatchNextLive(const SparkModelBatchEngine * engine, uint32_t from) {
	uint32_t word, words;
	uint64_t bits;
	if (from >= engine->request_capacity) return (engine->request_capacity);
	words = (engine->request_capacity + 63u) / 64u;
	word = from / 64u;
	bits = engine->live_slots[word] & (~UINT64_C(0) << (from % 64u));
	while (bits == 0u) {
		if (++ word >= words) return (engine->request_capacity);
		bits = engine->live_slots[word];
	}
	return (word * 64u + (uint32_t) __builtin_ctzll(bits));
}

static void SparkModelBatchMarkLive(SparkModelBatchEngine * engine, uint32_t slot, uint32_t live) {
	if (live != 0u) engine->live_slots[slot / 64u] |= UINT64_C(1) << (slot % 64u);
	else
	engine->live_slots[slot / 64u] &= ~(UINT64_C(1) << (slot % 64u));
}

static uint32_t * SparkModelBatchRequestTokens(SparkModelBatchEngine * engine, uint32_t request_slot) {
	return (&engine->request_token_storage[(uint64_t) request_slot * engine->max_context_tokens]);
}

static void SparkModelBatchDigestTokens(SparkSha256Context * context, const uint32_t * tokens, uint32_t
	token_count) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
	SparkSha256Update(context, tokens, (size_t) token_count * sizeof (tokens[0]));
#else
	uint8_t encoded[sizeof (uint32_t)];
	uint32_t index, token;
	for (index = 0u; index < token_count; index++) {
		token = tokens[index];
		encoded[0] = (uint8_t) token;
		encoded[1] = (uint8_t) (token >> 8u);
		encoded[2] = (uint8_t) (token >> 16u);
		encoded[3] = (uint8_t) (token >> 24u);
		SparkSha256Update(context, encoded, sizeof (encoded));
	}
#endif
}

static void SparkModelBatchFinalizeIdentity(const SparkSha256Context * context, SparkModelServingCacheIdentity *
	identity) {
	SparkSha256Context copy;
	copy = *context;
	SparkSha256Finalize(&copy, identity->sha256);
}

static void mbe_begin_kv_dmd(SparkModelBatchEngine * engine) {
	engine->demand_block_epoch++;
	if (engine->demand_block_epoch != 0u) return;
	memset(engine->demand_block_marks, 0, (uint64_t) engine->prefix_cache_entry_capacity * sizeof (engine->
		demand_block_marks[0]));
	engine->demand_block_epoch = 1u;
}

static void mbe_apply_pfx_lkp(SparkModelBatchEngine * engine,
SparkModelBatchRequestState * request, const uint32_t * tokens, const SparkPrefixCacheLookup * lookup) {
	request->computed_prompt_token_count = lookup->matched_token_count;
	request->cache_prefix_token_count = lookup->matched_token_count;
	request->cache_published_token_count = lookup->matched_token_count;
	request->cache_lookup_epoch = engine->cache_publication_epoch;
	SparkSha256Initialize(&request->cache_published_digest_context);
	if (lookup->matched_token_count == 0u) return;
	SparkModelBatchDigestTokens(&request->cache_published_digest_context, tokens, lookup->matched_token_count);
	SparkModelBatchFinalizeIdentity(&request->cache_published_digest_context, &request->cache_prefix_identity);
	request->cache_published_identity = request->cache_prefix_identity;
}

static uint32_t * mbe_sub_req_slots(SparkModelBatchEngine * engine, const SparkModelBatchSubmissionState *
	submission) {
	return (&engine->submission_request_slots[(uint64_t) submission->slot_index * engine->max_active_sequence_count]);
}

static uint32_t * mbe_sub_pre_cnts(SparkModelBatchEngine * engine, const SparkModelBatchSubmissionState *
	submission) {
	return (&engine->submission_prefill_counts[(uint64_t) submission->slot_index * engine->max_active_sequence_count]);
}

static SparkModelBatchRequestHandle SparkModelBatchMakeHandle(uint32_t slot, uint32_t generation) {
	return (((uint64_t) generation << 32u) | ((uint64_t) slot + 1u));
}

static uint32_t SparkModelBatchHandleSlot(SparkModelBatchRequestHandle handle) {
	uint32_t encoded;
	encoded = (uint32_t) handle;
	return (encoded != 0u ? encoded - 1u : SPARK_MODEL_BATCH_NO_SLOT);
}

static SparkModelBatchRequestState * SparkModelBatchFindRequest(SparkModelBatchEngine * engine,
	SparkModelBatchRequestHandle handle) {
	SparkModelBatchRequestState * request;
	uint32_t slot;
	slot = SparkModelBatchHandleSlot(handle);
	if (engine == 0 || slot >= engine->request_capacity) return (0);
	request = &engine->requests[slot];
	return (request->state != SPARK_MODEL_BATCH_REQUEST_FREE && request->handle == handle ? request : 0);
}

static SparkModelBatchSubmissionState * SparkModelBatchFindSubmission(SparkModelBatchEngine * engine, uint64_t
	submission_id) {
	uint32_t index;
	for (index = 0u; index < engine->submission_capacity; index++)
	if (engine->submissions[index].active != 0u && engine->submissions[index].submission_id == submission_id) return
		(&engine->submissions[index]);
	return (0);
}

static uint32_t SparkModelBatchDispatchCapacity(const SparkModelBatchEngine * engine) {
	return (engine->decode_held != 0u && engine->submission_capacity != 0u ? engine->submission_capacity - 1u :
		engine->submission_capacity);
}

static SparkModelBatchSubmissionState * SparkModelBatchReserveSubmission(SparkModelBatchEngine * engine, uint32_t
	work_kind) {
	SparkModelBatchSubmissionState * submission;
	uint32_t index;
	for (index = 0u; index < engine->submission_capacity; index++) {
		submission = &engine->submissions[index];
		if (submission->active == 0u) {
			memset(submission, 0, sizeof (*submission));
			submission->active = 1u;
			submission->slot_index = index;
			submission->work_kind = work_kind;
			submission->result_status = SPARK_STATUS_PENDING;
			return (submission);
		}
	}
	return (0);
}

static void SparkModelBatchReleaseSubmission(SparkModelBatchEngine * engine, SparkModelBatchSubmissionState *
	submission) {
	memset(submission, 0, sizeof (*submission));
	engine->inflight_submission_count--;
}

typedef struct MbeEmitArg {
	uint32_t kind;
	SparkStatus status;
	uint32_t flags;
	uint32_t token_id;
	const SparkSamplingLogprob *logprobs;
	uint32_t logprob_count;
} MbeEmitArg;

static void mbe_emit_ev(SparkModelBatchEngine *engine, const SparkModelBatchRequestState *request,
	const MbeEmitArg *arg)
{
	SparkModelBatchEvent event;
	struct timespec ts = { 0, 0 };
	memset(&event, 0, sizeof(event));
	if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
		event.monotonic_ns = (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
	event.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	event.descriptor_bytes = SPARK_MODEL_BATCH_EVENT_BYTES;
	event.kind = arg->kind;
	event.flags = arg->flags;
	event.status = arg->status;
	event.token_id = arg->token_id;
	event.token_index = request->generated_token_count != 0u ? request->generated_token_count - 1u : 0u;
	event.generated_token_count = request->generated_token_count;
	event.cached_prompt_token_count = request->cache_prefix_token_count;
	event.request_id = request->request_id;
	event.sequence_id = request->sequence_id;
	event.request_handle = request->handle;
	event.stale_prefix_recompute_count = request->stale_prefix_recompute_count;
	event.first_dispatch_ns = request->first_dispatch_ns;
	event.restore_wait_ns = request->restore_wait_ns;
	event.background_wait_ns = request->background_wait_ns;
	event.matched_prompt_token_count = request->cache_matched_token_count;
	event.logprob_count = arg->logprob_count;
	if (arg->logprob_count != 0u)
		memcpy(event.logprobs, arg->logprobs, (size_t)arg->logprob_count * sizeof(event.logprobs[0]));
	engine->event_function(engine->event_context, &event);
}

#define SparkModelBatchEmit(eng, req, k, st, fl, tok, lp, lpc) \
	mbe_emit_ev((eng), (req), &(MbeEmitArg){(k), (st), (fl), (tok), (lp), (lpc)})

static uint32_t * SparkModelBatchReservedBlocks(const SparkModelBatchEngine * engine, uint32_t resident_slot) {
	return (&engine->reserved_blocks[(uint64_t) resident_slot * engine->reserved_block_stride]);
}

static uint32_t mbe_collect_shr_blks(SparkModelBatchEngine * engine, const SparkModelBatchRequestState * request,
	uint32_t * blocks) {
	uint32_t count = 0u, wanted, index;
	if (engine->cache_block_token_count == 0u || request->cache_prefix_token_count < engine->cache_block_token_count)
		return (0u);
	wanted = request->cache_prefix_token_count / engine->cache_block_token_count;
	if (wanted > engine->reserved_block_stride ||
	SparkPrefixCacheBuildLogicalBlockTable(&engine->prefix_cache, request->sequence_id, wanted * engine->
		cache_block_token_count,
	blocks, engine->reserved_block_stride, &count) != SPARK_STATUS_OK || count != wanted) return (0u);
	for (index = 0u; index < count; index++)
	if (blocks[index] >= engine->prefix_cache_entry_capacity) return (0u);
	return (count);
}

static uint32_t SparkModelBatchReservationNeed(SparkModelBatchEngine * engine, const SparkModelBatchRequestState *
	request, uint32_t * shared_out, uint32_t * fresh_out) {
	uint32_t pages, shared, index, fresh = 0u;
	pages = SparkModelBatchSchedulerRequestPageCount(engine->cache_block_token_count, request->prompt_token_count,
		request->output_token_budget);
	shared = pages != UINT32_MAX ? mbe_collect_shr_blks(engine, request, engine->scratch_shared_blocks) : 0u;
	if (shared > pages) shared = 0u;
	for (index = 0u;
		 index < shared;
		 index++) fresh += engine->shared_block_users[engine->scratch_shared_blocks[index]] == 0u ? 1u : 0u;
		
	*shared_out = shared;
	*fresh_out = fresh;
	return (pages == UINT32_MAX ? UINT32_MAX : pages - shared);
}

static uint32_t SparkModelBatchReservationFits(const SparkModelBatchEngine * engine, uint32_t pages, uint32_t
	fresh) {
	uint32_t held = engine->reserved_kv_page_count + engine->shared_block_count;
	if (pages > engine->kv_physical_page_capacity || fresh > engine->kv_physical_page_capacity - pages) return (0u);
	return (held <= engine->kv_physical_page_capacity - pages - fresh ? 1u : 0u);
}

static void mbe_drop_shr_blks(SparkModelBatchEngine * engine, SparkModelBatchRequestState * request) {
	uint32_t index, *blocks;
	if (request->reserved_shared_block_count == 0u) return;
	blocks = SparkModelBatchReservedBlocks(engine, request->resident_sequence_slot);
	for (index = 0u; index < request->reserved_shared_block_count; index++)
	if (-- engine->shared_block_users[blocks[index]] == 0u) engine->shared_block_count--;
	request->reserved_shared_block_count = 0u;
}

static uint32_t SparkModelBatchUnshareReservation(SparkModelBatchEngine * engine, SparkModelBatchRequestState *
	request) {
	uint32_t shared = request->reserved_shared_block_count;
	if (shared == 0u) return (1u);
	mbe_drop_shr_blks(engine, request);
	request->reserved_kv_page_count += shared;
	engine->reserved_kv_page_count += shared;
	return (engine->reserved_kv_page_count <= engine->kv_physical_page_capacity &&
	engine->shared_block_count <= engine->kv_physical_page_capacity - engine->reserved_kv_page_count ? 1u : 0u);
}

static uint32_t SparkModelBatchPrefillFits(SparkModelBatchEngine * engine, const SparkModelBatchRequestState *
	request) {
	uint32_t pages, shared, fresh;
	if (request->state != SPARK_MODEL_BATCH_REQUEST_QUEUED_PREFILL) return (0u);
	if (request->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT) return (1u);
	if (engine->free_resident_slot_head == SPARK_MODEL_BATCH_NO_SLOT) return (0u);
	if (engine->kv_physical_page_capacity == 0u) return (1u);
	pages = SparkModelBatchReservationNeed(engine, request, &shared, &fresh);
	return (pages != UINT32_MAX ? SparkModelBatchReservationFits(engine, pages, fresh) : 0u);
}

static uint32_t SparkModelBatchInteractive(const SparkModelBatchRequestState * request) {
	return (request->priority >= SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE ? 1u : 0u);
}

static uint32_t SparkModelBatchBackgroundRoom(const SparkModelBatchEngine * engine) {
	uint32_t bound, limit;
	bound = engine->resident_sequence_capacity - engine->free_resident_slot_count;
	limit = engine->resident_sequence_capacity > SPARK_MODEL_BATCH_ENGINE_INTERACTIVE_RESERVE_SEQUENCES ?
	engine->resident_sequence_capacity - SPARK_MODEL_BATCH_ENGINE_INTERACTIVE_RESERVE_SEQUENCES : 1u;
	return (bound < limit ? limit - bound : 0u);
}

static uint32_t SparkModelBatchBackgroundYields(SparkModelBatchEngine * engine, uint32_t work_kind) {
	const SparkModelBatchRequestState * request;
	uint32_t index, prefill = 0u, decode = 0u, ready = 0u;
	if (work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL && work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE)
		return (0u);
	for (index = SparkModelBatchNextLive(engine, 0u);
		 index < engine->request_capacity;
		 index = SparkModelBatchNextLive(engine, index + 1u)) {
		request = &engine->requests[index];
		if (SparkModelBatchInteractive(request) == 0u) continue;
		if (request->state == SPARK_MODEL_BATCH_REQUEST_PREFILL_INFLIGHT || SparkModelBatchPrefillFits(engine, request)
			!= 0u) prefill = 1u;
		else if (request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE || request->state ==
			SPARK_MODEL_BATCH_REQUEST_DECODE_INFLIGHT ||
		request->state == SPARK_MODEL_BATCH_REQUEST_QUEUED_PUBLISH || request->state ==
			SPARK_MODEL_BATCH_REQUEST_PUBLISH_INFLIGHT) decode = 1u;
		if (request->state == SPARK_MODEL_BATCH_REQUEST_READY_DECODE) ready = 1u;
	}
	if (prefill == 0u && decode == 0u) return (0u);
	return (work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL || ready == 0u ? 1u : 0u);
}

static uint32_t mbe_pre_can_start(SparkModelBatchEngine * engine, const SparkModelBatchRequestState * request,
	uint32_t background_yields) {
	if (SparkModelBatchInteractive(request) == 0u && (background_yields != 0u ||
	(request->resident_sequence_slot == SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT &&
		SparkModelBatchBackgroundRoom(engine) == 0u))) return (0u);
	return (SparkModelBatchPrefillFits(engine, request));
}

static uint32_t SparkModelBatchPrefillWaiting(SparkModelBatchEngine * engine) {
	uint32_t slot, yields;
	yields = SparkModelBatchBackgroundYields(engine, SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	for (slot = SparkModelBatchNextLive(engine, 0u);
		 slot < engine->request_capacity;
		 slot = SparkModelBatchNextLive(engine, slot + 1u))
	if (mbe_pre_can_start(engine, &engine->requests[slot], yields) != 0u) return (1u);
	return (0u);
}

static uint32_t mbe_unst_pre_wait(SparkModelBatchEngine * engine) {
	uint32_t slot, yields = SparkModelBatchBackgroundYields(engine, SPARK_MODEL_SERVING_WORK_KIND_PREFILL);
	for (slot = SparkModelBatchNextLive(engine, 0u);
		 slot < engine->request_capacity;
		 slot = SparkModelBatchNextLive(engine, slot + 1u))
	if (engine->requests[slot].first_dispatch_ns == 0u && engine->requests[slot].computed_prompt_token_count <=
		engine->requests[slot].cache_prefix_token_count &&
	mbe_pre_can_start(engine, &engine->requests[slot], yields) != 0u) return (1u);
	return (0u);
}

static uint32_t mbe_kv_dmd_add(SparkModelBatchEngine *engine,
	const SparkModelBatchRequestState *request, uint32_t context_token_count, uint32_t insert);
static uint32_t mbe_kv_dmd_try_add(SparkModelBatchEngine *engine, SparkModelBatchCacheDemand *demand,
	const SparkModelBatchRequestState *request, uint32_t context_token_count, uint32_t page_capacity);
static void mbe_sync_fly_kv_pagecnt(SparkModelBatchEngine *engine);
static uint32_t mbe_maximum_lane_cnt(const SparkModelBatchEngine *engine, uint32_t work_kind);
static uint32_t mbe_build_fly_kv_dmd(SparkModelBatchEngine *engine, SparkModelBatchCacheDemand *demand);

static inline uint32_t mbe_eff_id_cap(const SparkModelBatchEngine *eng)
{
	uint32_t lim = eng->scratch_block_identity_capacity;
	if (eng->max_ipc_block_identities != 0u && eng->max_ipc_block_identities < lim)
		lim = eng->max_ipc_block_identities;
	return lim;
}
