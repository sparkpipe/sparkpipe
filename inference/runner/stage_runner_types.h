#pragma once

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_head_screen.h"
#include "sparkpipe/spark_stage_runner.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_tp_mesh_kernels.h"
#include "sparkpipe/spark_tp_mesh_register.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_lease.h"
#include "sparkpipe/spark_weightd_lease_sets.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "sparkpipe/spark_weightd_map.h"
#include "inference/kernels/sample.h"
#include "inference/kernels/stage_head.h"
#include "inference/kernels/weight_prefetch.h"
#include "inference/runner/mesh_fast_kernels.h"
#include "inference/runner/stage_runner_sms.h"
#include "runtime/launch.h"

#define STAGE_RUNNER_SAMPLE_THREADS 1024u
#define STAGE_RUNNER_DISTRIBUTION_HEAD_ROWS 4u
#define STAGE_RUNNER_DISTRIBUTION_HEAD_TILE 128u
#define STAGE_RUNNER_GRAPH_ROWS SPARK_STAGE_RUNNER_GRAPH_ROWS
#define STAGE_RUNNER_SPLIT_SUM_ROWS 256u
#define STAGE_RUNNER_SPLIT_SUM_MIN_DEGREE 4u
#define STAGE_RUNNER_GRAPH_VERIFY_LANES 16u
#define STAGE_RUNNER_GRAPH_KEYS (2u + STAGE_RUNNER_GRAPH_VERIFY_LANES)
#define STAGE_RUNNER_GRAPH_SLOTS (4u * STAGE_RUNNER_GRAPH_KEYS * STAGE_RUNNER_GRAPH_ROWS)
#define STAGE_RUNNER_GRAPH_MEM_FLOOR_DIV SKL2_ALLREDUCE_GRAPH_MEM_FLOOR_DIV
#define STAGE_RUNNER_KEEP_GRAPH_SLOTS (STAGE_RUNNER_GRAPH_KEYS * STAGE_RUNNER_GRAPH_ROWS)
#define STAGE_RUNNER_KEEP_GRAPH_MAX_ACTIVE 8u
#define STAGE_RUNNER_WIDE_ROWS STAGE_RUNNER_GRAPH_ROWS
#define STAGE_RUNNER_LEASE_AHEAD_ROUTES 4u
#define STAGE_RUNNER_LEASE_SETS 2u
#define STAGE_RUNNER_ROUND_MARKS 512u
#define STAGE_RUNNER_SWITCH_RENDEZVOUS_MILLI 120000u
#define STAGE_RUNNER_SWITCH_TOKEN_WORDS 16u
#define STAGE_RUNNER_LANE_MIN_ROWS 256u
#define STAGE_RUNNER_LANE_ALIGN 128u
#define STAGE_RUNNER_LANE_EPOCH_EVENTS 8u
#define STAGE_RUNNER_GATHER_SOURCES_MAX 16u
#define STAGE_RUNNER_DEFERRED_MIN_CAP 65536u

typedef struct SparkStageRunnerState SparkStageRunnerState;

typedef struct StageRunnerLane
{
	SparkStageRunnerState *state;
	SparkGpuStream stream;
	SparkGpuEvent ready;
	SparkGpuEvent landed;
	SparkGpuEvent epoch_event[STAGE_RUNNER_LANE_EPOCH_EVENTS];
	SparkStageRunnerServices services;
	void *model;
	void *frame;
	SparkStageRunnerStep step;
	uint32_t *row_begin;
	uint32_t *context_length;
	uint32_t index;
	uint32_t rounds;
	uint32_t epoch;
	uint32_t group_rounds;
	uint32_t holding;
	uint32_t finished;
	uint32_t sum_flags;
	SparkStatus status;
} StageRunnerLane;

typedef struct StageRunnerLanes
{
	uint32_t created;
	uint32_t worker_started;
	uint32_t stop;
	uint32_t failed;
	uint32_t context_entries;
	int32_t device;
	pthread_t worker;
	pthread_mutex_t lock;
	pthread_cond_t wake;
	uint64_t job;
	uint64_t job_done;
	uint64_t turn;
	uint64_t waves;
	uint64_t whole;
	SparkGpuEvent fork;
	uint32_t *host_stage;
	StageRunnerLane lane[SPARK_STAGE_RUNNER_LANES];
} StageRunnerLanes;

typedef struct StageRunnerRankSources
{
	const uint16_t *rank[STAGE_RUNNER_GATHER_SOURCES_MAX];
} StageRunnerRankSources;

typedef char StageRunnerRankSourcesAbiCheck[
	(sizeof(StageRunnerRankSources) == 128u && __alignof__(StageRunnerRankSources) == 8u) ? 1 : -1];

typedef struct StageRunnerGpuAllocSpec
{
	void **ptr;
	uint64_t bytes;
} StageRunnerGpuAllocSpec;

typedef struct StageRunnerHeadSlices
{
	const uint16_t *embed_weight;
	const uint16_t *head_norm_weight;
	const uint16_t *head_weight;
} StageRunnerHeadSlices;

typedef struct StageRunnerCaptureSnap
{
	uint64_t ordinals[2];
	uint32_t sums[2];
	uint8_t fault_flags[2];
} StageRunnerCaptureSnap;

typedef struct SparkStageRunnerState
{
	const SparkStageRunnerModelInterface *model_interface;
	uint64_t memory_mark_available;
	uint64_t sum_share_elements;
	uint64_t lease_ns;
	uint64_t lease_wait_ns;
	uint64_t pass_pool_cap_bytes;
	uint64_t active_pool_cap_bytes;
	uint64_t mesh_mapping_bytes;
	uint64_t switch_count;
	uint64_t tp_next_ordinal;
	uint64_t capture_ordinal;
	uint64_t timing_pair_sums;
	uint64_t timing_plain_sums;
	uint64_t stray_selections;
	uint64_t stray_count;
	uint64_t stray_bit_bytes;
	uint64_t kv_page_bytes;
	void *model;
	void *step_frame;
	void *lease_address;
	void *kv_pool_context;
	void *mesh_mapping;
	void *head_certified_scratch;
	const void *resident_base;
	SparkStageRunnerModelGeometry geometry;
	SparkStageRunnerServices services;
	SparkTpDeviceCollective device_collective;
	int32_t device_collective_created;
	uint16_t *sum_share;
	uint16_t *embed_table;
	uint16_t *hidden;
	uint16_t *head_normed;
	uint16_t *head_hidden;
	uint16_t *distribution_hidden;
	uint16_t *distribution_normed;
	uint16_t *tap_slab_host;
	uint16_t *tap_slab_device;
	uint16_t *tap_chain_host;
	uint16_t *tap_chain_device;
	const uint16_t *embed_weight;
	const uint16_t *head_norm_weight;
	const uint16_t *head_weight;
	uint8_t *head_certified_fp8_payload;
	uint8_t *stray_head_bits;
	uint8_t *stray_seen_bits;
	float *head_certified_fp8_scale_f32;
	float *head_certified_fp8_norm_f32;
	float *head_score;
	float *head_candidate_score;
	float *output_score;
	float *output_score_host;
	float *distribution_logits;
	float *distribution_gathered;
	float *graph_score_out[STAGE_RUNNER_GRAPH_SLOTS];
	SparkWeightdLazyPack *lazy_pack;
	SparkWeightdLeaseSets *lease_sets;
	SparkWeightdExpertKey *lease_keys;
	SparkStageRunnerWeights weights;
	const char *rank_pack_path;
	SparkStatus (*kv_pool_hold)(void *context, uint32_t hold);
	SparkStatus streamed_failure;
	uint64_t *switch_tokens;
	uint64_t *head_maxloc;
	uint64_t *layer_host_ns;
	uint32_t *group_offset_host;
	uint32_t *head_certified_candidates;
	uint32_t *head_screened_count;
	uint32_t *verify_kept;
	uint32_t *verify_path_rows;
	uint32_t *verify_path_begin;
	uint32_t *verify_kept_host;
	uint32_t *verify_path_rows_host;
	uint32_t *verify_path_begin_host;
	uint32_t *route_fault_host;
	uint32_t *route_fault;
	uint32_t *head_token;
	uint32_t *head_candidate_token;
	uint32_t *output_token;
	uint32_t *output_token_host;
	uint32_t *token_ids_host;
	uint32_t *chain_step_device;
	uint32_t *distribution_rows_host;
	uint32_t *distribution_positions_host;
	uint32_t *positions;
	uint32_t *token_ids_device;
	uint32_t *deferred_tokens;
	uint32_t *context_length;
	uint32_t *sequence_of_row;
	uint32_t *recurrent_index;
	uint32_t *distribution_rows;
	uint32_t *distribution_positions;
	uint32_t *graph_token_out[STAGE_RUNNER_GRAPH_SLOTS];
	SparkRowSampling *distribution_rules_host;
	SparkRowSampling *distribution_rules;
	SparkSamplingLogprob *distribution_logprobs;
	const SparkStageRunnerDispatch *step_dispatch;
	SparkStageRunnerStep verify_step;
	SparkStageRunnerStep graph_input[STAGE_RUNNER_GRAPH_SLOTS];
	SparkStageRunnerStep keep_graph_input[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	LmWeightPrefetchPlan graph_prefetch[STAGE_RUNNER_GRAPH_SLOTS];
	LmWeightPrefetchGroup *prefetch_host_pool;
	uint8_t *prefetch_pool_used;
	uint32_t prefetch_pool_slots;
	uint32_t prefetch_slot_index[STAGE_RUNNER_GRAPH_SLOTS];
	SparkDeviceProgram *graph_program[STAGE_RUNNER_GRAPH_SLOTS];
	SparkDeviceProgram *keep_graph_program[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	uint64_t graph_last_use[STAGE_RUNNER_GRAPH_SLOTS];
	uint64_t graph_bytes[STAGE_RUNNER_GRAPH_SLOTS];
	uint64_t keep_graph_last_use[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	uint64_t keep_graph_bytes[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	uint8_t graph_disabled[STAGE_RUNNER_GRAPH_SLOTS];
	uint8_t graph_verify[STAGE_RUNNER_GRAPH_SLOTS];
	uint8_t keep_graph_disabled[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	uint8_t keep_graph_noop[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	uint64_t graph_use_tick;
	uint64_t graph_total_bytes;
	uint64_t graph_max_bytes;
	uint64_t graph_mem_floor_bytes;
	uint64_t keep_graph_use_tick;
	uint64_t keep_graph_total_bytes;
	uint64_t capture_ns;
	uint64_t graph_launches;
	uint64_t timing_steps;
	uint64_t timing_graph_steps;
	uint64_t timing_submit_ns;
	uint64_t phase_ns[4];
	uint64_t round_unmarked;
	uint64_t timing_graph_ns;
	uint32_t device_collective_deferred;
	uint32_t lease_ahead;
	uint32_t lease_calls;
	uint32_t lease_ahead_layers;
	uint32_t resident;
	uint32_t tp_rank;
	uint32_t tp_degree;
	uint32_t sum_flags;
	uint32_t wave_pair_sums;
	uint32_t wave_plain_sums;
	uint32_t tp_collective_failed;
	uint32_t copy_failed;
	uint32_t dispatch_queued;
	uint32_t rows;
	uint32_t logical_sequence_count;
	uint32_t embed_gather;
	uint32_t head_capacity;
	uint32_t head_scratch_capacity;
	uint32_t vocab;
	uint32_t vocab_slice_rows;
	uint32_t output_vocab;
	uint32_t head_output_rows;
	uint32_t head_last_rows;
	uint32_t head_tiles;
	uint32_t verify_path_capacity;
	uint32_t verify_kept_capacity;
	uint32_t verify_pending;
	uint32_t chain_step_dirty;
	uint32_t graph_launched;
	uint32_t graph_capturing;
	uint32_t graph_distribution_count[STAGE_RUNNER_GRAPH_SLOTS];
	uint32_t deferred_capacity;
	uint32_t deferred_count;
	uint32_t deferred_first;
	uint32_t deferred_slot;
	uint32_t deferred_active;
	uint32_t deferred_flags;
	uint32_t stray_head_keys;
	uint32_t max_rows;
	uint32_t max_context;
	uint32_t multiprocessors;
	uint32_t distribution_capacity;
	uint32_t distribution_sub_rows;
	uint32_t distribution_chunk_rows;
	uint32_t graph_active_count;
	uint32_t graph_max_active;
	uint32_t programs;
	uint32_t keep_graph_active_count;
	uint32_t tap_final_entry;
	uint32_t tap_last_steps;
	uint32_t tap_last_rows;
	uint32_t tap_first_row;
	uint32_t phase_waves;
	uint32_t mark_count;
	uint32_t kv_attached;
	uint32_t layer_events_created;
	uint32_t layer_marks;
	uint32_t layer_mark_last;
	uint32_t layer_waves;
	uint32_t round_marks;
	uint32_t round_events_created;
	uint32_t round_layer[STAGE_RUNNER_ROUND_MARKS];
	uint32_t timing_arrival_marked;
	uint32_t sequence_capacity;
	SparkGpuStream stream;
	SparkDeviceQueue *queue;
	SparkStageRunnerTapPlan tap_plan;
	SparkGpuEvent *layer_event;
	SparkGpuEvent round_event[2u * STAGE_RUNNER_ROUND_MARKS];
	double *layer_gpu_ms;
	double *layer_enqueue_ms;
	double *layer_lag_ms;
	double *layer_round_ms;
	double layer_span_ms[2];
	SparkTpDeviceCollectiveHardwareTiming timing_wait;
	SparkTpDeviceCollectiveHardwareTiming timing_arrival_mark;
	StageRunnerLanes lanes;
} SparkStageRunnerState;

static inline void *sr_alloc_zero(size_t count, size_t bytes)
{
	return calloc(count, bytes);
}

static inline void sr_free_mem(void *ptr)
{
	free(ptr);
}

static inline int32_t StageRunnerGpuAllocList(const StageRunnerGpuAllocSpec *specs, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( specs[i].bytes != 0u &&
				SparkGpuMalloc(specs[i].ptr, (size_t)specs[i].bytes) != SPARK_GPU_SUCCESS )
			return 0;
	}
	return 1;
}

static inline uint32_t StageRunnerGrid256(uint32_t n)
{
	const uint64_t b = ((uint64_t)n + 255u) >> 8u;
	return b > 65535u ? 65535u : (uint32_t)b;
}

static inline SparkStatus StageRunnerCheckHealthy(const SparkStageRunnerState *state)
{
	if ( state->streamed_failure != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint64_t StageRunnerNextOrdinal(SparkStageRunnerState *state)
{
	uint64_t *counter = state->graph_capturing != 0u
		? &state->capture_ordinal : &state->tp_next_ordinal;
	const uint64_t ord = *counter;
	*counter = (ord + 1u == UINT64_MAX) ? 0u : (ord + 1u);
	return ord;
}

static inline uint64_t StageRunnerStrayBit(
	const SparkStageRunnerState *state, uint32_t layer, uint32_t expert)
{
	return (uint64_t)layer * state->geometry.experts + (uint64_t)expert;
}

static inline void SrStrayAccount(
	SparkStageRunnerState *state, const SparkWeightdExpertKey *keys, uint32_t count)
{
	if ( state == 0 || state->stray_head_bits == 0 || keys == 0 )
		return;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( keys[i].layer >= state->geometry.total_layers ||
				keys[i].expert >= state->geometry.experts )
			continue;
		const uint64_t bit = StageRunnerStrayBit(state, keys[i].layer, keys[i].expert);
		const uint8_t mask = (uint8_t)(1u << (bit & 7u));
		state->stray_selections++;
		if ( (state->stray_head_bits[bit >> 3] & mask) == 0u )
		{
			state->stray_count++;
			state->stray_seen_bits[bit >> 3] |= mask;
		}
	}
}
#define SparkStageRunnerStrayAccount SrStrayAccount

static inline SparkStatus sr_init_stray_load(SparkStageRunnerState *state, const char *path)
{
	uint32_t pair[2];
	uint32_t loaded = 0u;
	if ( path == 0 || path[0] == '\0' )
		return SPARK_STATUS_OK;
	if ( state->geometry.experts == 0u )
	{
		fprintf(stderr, "sparkpipe_stage_runner: a stray working set needs a routed-expert model\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	state->stray_bit_bytes = (StageRunnerStrayBit(state, state->geometry.total_layers, 0u) + 7u) / 8u;
	state->stray_head_bits = (uint8_t *)sr_alloc_zero((size_t)state->stray_bit_bytes, 1u);
	state->stray_seen_bits = (uint8_t *)sr_alloc_zero((size_t)state->stray_bit_bytes, 1u);
	FILE *input = (state->stray_head_bits != 0 && state->stray_seen_bits != 0) ? fopen(path, "rb") : 0;
	if ( input == 0 )
	{
		fprintf(stderr, "sparkpipe_stage_runner: stray working set %s cannot be loaded\n", path);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	while ( fread(pair, 1u, sizeof(pair), input) == sizeof(pair) )
	{
		if ( pair[0] >= state->geometry.total_layers || pair[1] >= state->geometry.experts )
			continue;
		const uint64_t bit = StageRunnerStrayBit(state, pair[0], pair[1]);
		state->stray_head_bits[bit >> 3] |= (uint8_t)(1u << (bit & 7u));
		loaded++;
	}
	(void)fclose(input);
	state->stray_head_keys = loaded;
	fprintf(stderr, "sparkpipe_stage_runner: stray accounting armed head_keys=%u wset=%s\n",
		loaded, path);
	return SPARK_STATUS_OK;
}
#define SparkStageRunnerStrayLoad sr_init_stray_load

static inline void SrStrayReport(const SparkStageRunnerState *state)
{
	uint64_t unique = 0u;
	if ( state == 0 || state->stray_head_bits == 0 )
		return;
	if ( state->stray_seen_bits != 0 )
	{
		for ( uint32_t i = 0u; i < state->stray_bit_bytes; ++i )
			unique += (uint64_t)__builtin_popcount((uint32_t)state->stray_seen_bits[i]);
	}
	const double rate = state->stray_selections != 0u
		? (double)state->stray_count / (double)state->stray_selections : 0.0;
	fprintf(stderr,
		"STAGE-STRAY-RECEIPT selections=%" PRIu64 " strays=%" PRIu64
		" stray_rate=%.4f unique_stray_pairs=%" PRIu64 " head_keys=%u\n",
		state->stray_selections, state->stray_count, rate, unique, state->stray_head_keys);
}
#define SparkStageRunnerStrayReport SrStrayReport

static inline uint64_t StageRunnerMemInfo(uint64_t *total_out)
{
	FILE *file = fopen("/proc/meminfo", "r");
	char line[128];
	uint64_t avail_kib = 0u;
	uint64_t total_kib = 0u;
	if ( total_out != 0 )
		*total_out = 0u;
	if ( file == 0 )
		return 0u;
	while ( fgets(line, sizeof(line), file) != 0 )
	{
		if ( avail_kib == 0u )
			(void)sscanf(line, "MemAvailable: %" SCNu64 " kB", &avail_kib);
		if ( total_out != 0 && total_kib == 0u )
			(void)sscanf(line, "MemTotal: %" SCNu64 " kB", &total_kib);
		if ( avail_kib != 0u && (total_out == 0 || total_kib != 0u) )
			break;
	}
	(void)fclose(file);
	if ( total_out != 0 )
		*total_out = total_kib * 1024u;
	return avail_kib * 1024u;
}

static inline void StageRunnerMemoryMark(
	SparkStageRunnerState *state, const char *phase, uint32_t rows)
{
	const uint64_t available = StageRunnerMemInfo(0);
	size_t device_free = 0u;
	size_t device_total = 0u;
	if ( available == 0u )
		return;
	if ( SparkGpuMemGetInfo(&device_free, &device_total) != SPARK_GPU_SUCCESS )
	{
		(void)SparkGpuGetLastError();
		device_free = 0u;
	}
	const int64_t delta = state->memory_mark_available == 0u
		? 0 : (int64_t)state->memory_mark_available - (int64_t)available;
	fprintf(stderr,
		"STAGE-MEMORY rank=%u phase=%s rows=%u mem_available=%" PRIu64
		" used_since_last=%" PRId64 " cuda_free=%" PRIu64 " active_graphs=%u graph_bytes=%" PRIu64
		" keep_graphs=%u keep_graph_bytes=%" PRIu64 "\n",
		state->tp_rank, phase, rows, available, delta, (uint64_t)device_free,
		state->graph_active_count, state->graph_total_bytes,
		state->keep_graph_active_count, state->keep_graph_total_bytes);
	state->memory_mark_available = available;
}
